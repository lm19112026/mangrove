//! What a render pass, a compute encoder and a blit encoder cost the GPU on
//! their own: a measurement, not a check (ignored; run alone with
//! `--ignored --nocapture --test-threads=1`).
//!
//! Draws as small as a draw gets (one triangle of a few pixels writing six
//! colour targets and depth, as a G-buffer pass's targets are) on targets
//! the size of GTA VI's (853x480), `N` of them in one list, with different
//! work between them: nothing (one render pass), a dispatch (the pass ends
//! and opens again on the same targets behind a compute encoder), the same
//! dispatches all before the draws (one compute encoder, one pass), a clear
//! of every target, a buffer copy. The GPU's time for the list, from our
//! command buffers' own start and end times, divided by `N`, says what each
//! of those boundaries costs beyond the work itself.

#![cfg(windows)]

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

/// The targets' size: GTA VI's 853x480 by default, `MANGROVE_BENCH_SIZE`
/// (`WxH`, such as 2560x1440, the 4K set's render size) otherwise.
fn size() -> (u32, u32) {
    std::env::var("MANGROVE_BENCH_SIZE")
        .ok()
        .and_then(|v| {
            let (w, h) = v.split_once('x')?;
            Some((w.parse().ok()?, h.parse().ok()?))
        })
        .unwrap_or((853, 480))
}
const TARGETS: usize = 6;
const N: u32 = 200;

fn device() -> Option<ID3D12Device> {
    let mut out = std::ptr::null_mut();
    // SAFETY: our own D3D12CreateDevice with a valid out-pointer.
    let hr = unsafe {
        mangrove_d3d12::D3D12CreateDevice(
            std::ptr::null_mut(),
            D3D_FEATURE_LEVEL_12_0,
            &ID3D12Device::IID,
            &mut out,
        )
    };
    // SAFETY: on success `out` is an ID3D12Device we own.
    (hr.is_ok() && !out.is_null()).then(|| unsafe { ID3D12Device::from_raw(out) })
}

fn compile(source: &str, profile: PCSTR) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("passes"),
            None,
            None,
            s!("main"),
            profile,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = made {
        // SAFETY: the blob's own bytes.
        let text = errors.map(|b| unsafe {
            String::from_utf8_lossy(std::slice::from_raw_parts(
                b.GetBufferPointer().cast::<u8>(),
                b.GetBufferSize(),
            ))
            .into_owned()
        });
        panic!("{e}: {text:?}");
    }
    code.expect("code")
}

const VS: &str = r#"
float4 main(uint id : SV_VertexID) : SV_Position {
    // A triangle of a few pixels in the middle.
    float2 at = float2(id == 1 ? 0.01 : 0.0, id == 2 ? 0.01 : 0.0);
    return float4(at, 0.5, 1);
}
"#;
const PS: &str = r#"
struct O { float4 a : SV_Target0; float4 b : SV_Target1; float4 c : SV_Target2; float4 d : SV_Target3; float4 e : SV_Target4; float4 f : SV_Target5; };
O main() { O o; o.a = o.b = o.c = o.d = o.e = o.f = float4(0.25, 0.5, 0.75, 1); return o; }
"#;
/// A triangle over every pixel, whose pixel shader keeps none: every tile
/// has geometry (so the pass loads and stores all of its attachments' tiles)
/// and no target changes.
const VS_FULL: &str = r#"
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0.5, 1);
}
"#;
const PS_NONE: &str = r#"
struct O { float4 a : SV_Target0; float4 b : SV_Target1; float4 c : SV_Target2; float4 d : SV_Target3; float4 e : SV_Target4; float4 f : SV_Target5; };
O main(float4 at : SV_Position) { if (at.x >= 0) discard; O o; o.a = o.b = o.c = o.d = o.e = o.f = float4(0, 0, 0, 0); return o; }
"#;
/// Every pixel of every target written (as a full-screen pass writes them).
const PS_ALL: &str = r#"
struct O { float4 a : SV_Target0; float4 b : SV_Target1; float4 c : SV_Target2; float4 d : SV_Target3; float4 e : SV_Target4; float4 f : SV_Target5; };
O main(float4 at : SV_Position) { O o; o.a = o.b = o.c = o.d = o.e = o.f = float4(frac(at.x * 0.01), 0.5, 0.25, 1); return o; }
"#;
/// Work that takes a while: 1,024 threads of 2,000 steps each.
const CS_WORK: &str = r#"
RWByteAddressBuffer marks : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint h = id.x;
    for (uint k = 0; k < 2000; k++) { h = h * 1664525u + 1013904223u; }
    marks.Store((id.x & 63) * 4, h);
}
"#;
const CS: &str = r#"
RWByteAddressBuffer marks : register(u0);
[numthreads(1, 1, 1)]
void main() { marks.Store(0, 1); }
"#;

fn transition(
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer the barrier does not release.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn resource(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    desc: &D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain D3D12 calls with descriptions that outlive them.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: kind,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                desc,
                state,
                None,
                &mut r,
            )
            .expect("a resource");
    }
    r.expect("a resource")
}

fn buffer_desc(len: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

fn texture_desc(format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size().0),
        Height: size().1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    }
}

/// What a list records between its draws.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Between {
    Nothing,
    /// A dispatch before each draw.
    Dispatch,
    /// The same dispatches, all before the first draw.
    DispatchesFirst,
    /// Every target and the depth cleared before each draw.
    Clears,
    /// The depth alone cleared before each draw.
    DepthClear,
    /// A 16-byte buffer copy (each of bytes of its own) before each draw.
    Copy,
    /// The same copies, all before the first draw.
    CopiesFirst,
    /// No draws: the dispatches alone.
    OnlyDispatches,
    /// No draws: the dispatches, a barrier of every unordered access before
    /// each (as the host layer records a title barrier on a buffer).
    DispatchesBehindBarriers,
    /// No draws: dispatches of real work (16 groups of 64 threads, 2,000
    /// steps a thread), nothing between them.
    Work,
    /// The same, a barrier of every unordered access before each.
    WorkBehindBarriers,
    /// The same, a transition of a buffer none of them touches, out of a
    /// state no shader writes through, before each.
    WorkBehindOtherBarriers,
    /// The same, an unordered-access barrier naming a buffer none of them
    /// binds before each (`MANGROVE_D3D12_NAMED_BARRIERS=1` lets them
    /// overlap).
    WorkBehindNamedBarriers,
    /// The same, an unordered-access barrier naming the buffer they all
    /// write before each: one after the other, with the switch as without.
    WorkBehindTheirOwnBarriers,
    /// A dispatch before each draw, as `Dispatch`, and every target and the
    /// depth discarded after it: its pass need not store them
    /// (`MANGROVE_D3D12_DISCARD_STORES=1`) nor the next load them
    /// (`MANGROVE_D3D12_DISCARDS=1`).
    DispatchDiscarded,
}

struct Bench {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    done: u64,
    graphics_root: ID3D12RootSignature,
    compute_root: ID3D12RootSignature,
    draw: ID3D12PipelineState,
    draw_full: ID3D12PipelineState,
    draw_all: ID3D12PipelineState,
    compute: ID3D12PipelineState,
    work: ID3D12PipelineState,
    _targets: Vec<ID3D12Resource>,
    _depth: ID3D12Resource,
    _heaps: (ID3D12DescriptorHeap, ID3D12DescriptorHeap),
    rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
    marks: ID3D12Resource,
    from: ID3D12Resource,
    to: ID3D12Resource,
}

fn root(device: &ID3D12Device, params: &[D3D12_ROOT_PARAMETER1]) -> ID3D12RootSignature {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: if params.is_empty() {
                    std::ptr::null()
                } else {
                    params.as_ptr()
                },
                ..Default::default()
            },
        },
    };
    let mut blob: Option<ID3DBlob> = None;
    // SAFETY: plain calls; the description outlives them.
    unsafe {
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(
            &desc,
            &mut blob,
            std::ptr::null_mut(),
        )
        .ok()
        .expect("a root signature");
        let blob = blob.expect("a root signature");
        device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                ),
            )
            .expect("a root signature")
    }
}

impl Bench {
    fn new() -> Option<Bench> {
        let device = device()?;
        // SAFETY: plain D3D12 calls; everything outlives the calls and the
        // work that uses it (held by the bench).
        unsafe {
            let graphics_root = root(&device, &[]);
            let compute_root = root(
                &device,
                &[D3D12_ROOT_PARAMETER1 {
                    ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
                    Anonymous: D3D12_ROOT_PARAMETER1_0 {
                        Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                            ShaderRegister: 0,
                            RegisterSpace: 0,
                            Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                        },
                    },
                    ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
                }],
            );
            let code = |b: &ID3DBlob| D3D12_SHADER_BYTECODE {
                pShaderBytecode: b.GetBufferPointer(),
                BytecodeLength: b.GetBufferSize(),
            };
            let (vs, ps, cs) = (
                compile(VS, s!("vs_5_1")),
                compile(PS, s!("ps_5_1")),
                compile(CS, s!("cs_5_1")),
            );
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&graphics_root),
                VS: code(&vs),
                PS: code(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: TARGETS as u32,
                DSVFormat: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            for i in 0..TARGETS {
                desc.RTVFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;
                desc.BlendState.RenderTarget[i].RenderTargetWriteMask =
                    D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            }
            let draw: ID3D12PipelineState = device
                .CreateGraphicsPipelineState(&desc)
                .expect("a pipeline");
            let (vs_full, ps_none) = (
                compile(VS_FULL, s!("vs_5_1")),
                compile(PS_NONE, s!("ps_5_1")),
            );
            desc.VS = code(&vs_full);
            desc.PS = code(&ps_none);
            let draw_full: ID3D12PipelineState = device
                .CreateGraphicsPipelineState(&desc)
                .expect("a pipeline");
            let ps_all = compile(PS_ALL, s!("ps_5_1"));
            desc.PS = code(&ps_all);
            let draw_all: ID3D12PipelineState = device
                .CreateGraphicsPipelineState(&desc)
                .expect("a pipeline");
            let compute: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&compute_root),
                    CS: code(&cs),
                    ..Default::default()
                })
                .expect("a compute pipeline");
            let cs_work = compile(CS_WORK, s!("cs_5_1"));
            let work: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&compute_root),
                    CS: code(&cs_work),
                    ..Default::default()
                })
                .expect("a compute pipeline");
            let targets: Vec<ID3D12Resource> = (0..TARGETS)
                .map(|_| {
                    resource(
                        &device,
                        D3D12_HEAP_TYPE_DEFAULT,
                        &texture_desc(
                            DXGI_FORMAT_R8G8B8A8_UNORM,
                            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ),
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                    )
                })
                .collect();
            let depth = resource(
                &device,
                D3D12_HEAP_TYPE_DEFAULT,
                &texture_desc(
                    DXGI_FORMAT_R32G8X24_TYPELESS,
                    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                ),
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
            );
            let heap = |kind, n| -> ID3D12DescriptorHeap {
                device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: n,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                        NodeMask: 0,
                    })
                    .expect("a descriptor heap")
            };
            let heaps = (
                heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGETS as u32),
                heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
            );
            let step =
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let first = heaps.0.GetCPUDescriptorHandleForHeapStart();
            let rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = (0..TARGETS)
                .map(|i| D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: first.ptr + i * step,
                })
                .collect();
            for (t, h) in targets.iter().zip(&rtvs) {
                device.CreateRenderTargetView(t, None, *h);
            }
            let dsv = heaps.1.GetCPUDescriptorHandleForHeapStart();
            device.CreateDepthStencilView(
                &depth,
                Some(&D3D12_DEPTH_STENCIL_VIEW_DESC {
                    Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                    ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
                dsv,
            );
            let marks = resource(
                &device,
                D3D12_HEAP_TYPE_DEFAULT,
                &buffer_desc(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let from = resource(
                &device,
                D3D12_HEAP_TYPE_UPLOAD,
                &buffer_desc(16 * u64::from(N), D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let to = resource(
                &device,
                D3D12_HEAP_TYPE_DEFAULT,
                &buffer_desc(16 * u64::from(N), D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                .expect("a queue");
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("a fence");
            Some(Bench {
                device,
                queue,
                fence,
                done: 0,
                graphics_root,
                compute_root,
                draw,
                draw_full,
                draw_all,
                compute,
                work,
                _targets: targets,
                _depth: depth,
                _heaps: heaps,
                rtvs,
                dsv,
                marks,
                from,
                to,
            })
        }
    }

    /// The GPU's microseconds for one list of `N` draws with `between`:
    /// draws of a few pixels (`full` 0), over every tile keeping no pixel
    /// (1), writing every pixel (2).
    fn run(&mut self, between: Between, full: u8) -> f64 {
        let (w, h) = size();
        // SAFETY: plain D3D12 calls on objects the bench holds.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("an allocator");
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .expect("a list");
            list.SetGraphicsRootSignature(&self.graphics_root);
            list.SetComputeRootSignature(&self.compute_root);
            list.SetComputeRootUnorderedAccessView(0, self.marks.GetGPUVirtualAddress());
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                Width: w as f32,
                Height: h as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            list.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: w as i32,
                bottom: h as i32,
            }]);
            list.OMSetRenderTargets(
                TARGETS as u32,
                Some(self.rtvs.as_ptr()),
                false,
                Some(&self.dsv),
            );
            let dispatch = |list: &ID3D12GraphicsCommandList| {
                list.SetPipelineState(&self.compute);
                list.Dispatch(1, 1, 1);
            };
            // Each its own 16 bytes: copies that share one blit encoder where
            // nothing stands between them (the same bytes again would start
            // a new encoder each).
            let copy = |list: &ID3D12GraphicsCommandList, i: u32| {
                list.CopyBufferRegion(
                    &self.to,
                    16 * u64::from(i),
                    &self.from,
                    16 * u64::from(i),
                    16,
                )
            };
            if between == Between::DispatchesFirst || between == Between::OnlyDispatches {
                (0..N).for_each(|_| dispatch(&list));
            }
            if matches!(
                between,
                Between::Work
                    | Between::WorkBehindBarriers
                    | Between::WorkBehindOtherBarriers
                    | Between::WorkBehindNamedBarriers
                    | Between::WorkBehindTheirOwnBarriers
            ) {
                list.SetPipelineState(&self.work);
                for i in 0..N {
                    if between == Between::WorkBehindBarriers {
                        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    pResource: std::mem::ManuallyDrop::new(None),
                                }),
                            },
                        }]);
                    }
                    if matches!(
                        between,
                        Between::WorkBehindNamedBarriers | Between::WorkBehindTheirOwnBarriers
                    ) {
                        let named = if between == Between::WorkBehindNamedBarriers {
                            &self.to
                        } else {
                            &self.marks
                        };
                        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    // SAFETY: a borrowed pointer the barrier does not release.
                                    pResource: std::mem::transmute_copy(named),
                                }),
                            },
                        }]);
                    }
                    if between == Between::WorkBehindOtherBarriers {
                        let (a, b) = (
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        );
                        let (before, after) = if i % 2 == 0 { (a, b) } else { (b, a) };
                        list.ResourceBarrier(&[transition(&self.to, before, after)]);
                    }
                    list.Dispatch(16, 1, 1);
                }
            }
            if between == Between::DispatchesBehindBarriers {
                for _ in 0..N {
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    dispatch(&list);
                }
            }
            if between == Between::CopiesFirst {
                (0..N).for_each(|i| copy(&list, i));
            }
            for i in 0..N {
                match between {
                    Between::Dispatch | Between::DispatchDiscarded => dispatch(&list),
                    Between::Clears => {
                        for h in &self.rtvs {
                            list.ClearRenderTargetView(*h, &[0.0; 4], None);
                        }
                        list.ClearDepthStencilView(
                            self.dsv,
                            D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                            1.0,
                            0,
                            None,
                        );
                    }
                    Between::DepthClear => {
                        list.ClearDepthStencilView(self.dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                    }
                    Between::Copy => copy(&list, i),
                    _ => {}
                }
                if matches!(
                    between,
                    Between::Nothing
                        | Between::Dispatch
                        | Between::DispatchesFirst
                        | Between::Clears
                        | Between::DepthClear
                        | Between::Copy
                        | Between::CopiesFirst
                        | Between::DispatchDiscarded
                ) {
                    list.SetPipelineState(match full {
                        0 => &self.draw,
                        1 => &self.draw_full,
                        _ => &self.draw_all,
                    });
                    list.DrawInstanced(3, 1, 0, 0);
                }
                if between == Between::DispatchDiscarded {
                    for t in self._targets.iter().chain([&self._depth]) {
                        list.DiscardResource(t, None);
                    }
                }
            }
            list.Close().expect("closed");
            // Everything before is done: the list's GPU time alone.
            let before = mangrove_d3d12::test_gpu_busy_ns();
            self.queue
                .ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
            self.done += 1;
            self.queue
                .Signal(&self.fence, self.done)
                .expect("signalled");
            let began = std::time::Instant::now();
            while self.fence.GetCompletedValue() < self.done {
                assert!(began.elapsed().as_secs() < 30, "the work is done");
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            // The completion thread adds a command buffer's time as it sees it done.
            std::thread::sleep(std::time::Duration::from_millis(20));
            (mangrove_d3d12::test_gpu_busy_ns() - before) as f64 / 1e3
        }
    }
}

#[test]
#[ignore = "a measurement: run alone"]
fn what_pass_and_encoder_boundaries_cost_the_gpu() {
    let Some(mut bench) = Bench::new() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let cases = [
        Between::Nothing,
        Between::Dispatch,
        Between::DispatchesFirst,
        Between::OnlyDispatches,
        Between::Clears,
        Between::DepthClear,
        Between::Copy,
        Between::CopiesFirst,
        Between::DispatchesBehindBarriers,
        Between::Work,
        Between::WorkBehindBarriers,
        Between::WorkBehindOtherBarriers,
        Between::WorkBehindNamedBarriers,
        Between::WorkBehindTheirOwnBarriers,
        Between::DispatchDiscarded,
    ];
    // Warm: pipelines made, textures touched.
    for c in cases {
        bench.run(c, 0);
        bench.run(c, 1);
        bench.run(c, 2);
    }
    let mut best = [f64::MAX; 15];
    let mut full = [f64::MAX; 15];
    let mut all = [f64::MAX; 15];
    for _ in 0..7 {
        for (i, c) in cases.iter().enumerate() {
            best[i] = best[i].min(bench.run(*c, 0));
            full[i] = full[i].min(bench.run(*c, 1));
            all[i] = all[i].min(bench.run(*c, 2));
        }
    }
    let (w, h) = size();
    let env = |n: &str| std::env::var(n).unwrap_or_else(|_| "unset".into());
    eprintln!(
        "passes: {N} draws on {TARGETS} targets + depth of {w}x{h}; GROUPS_AHEAD={} CLEARS_AHEAD={} ENCODER_ORDER={} COPY_ENCODERS={}",
        env("MANGROVE_D3D12_GROUPS_AHEAD"),
        env("MANGROVE_D3D12_CLEARS_AHEAD"),
        env("MANGROVE_D3D12_ENCODER_ORDER"),
        env("MANGROVE_D3D12_COPY_ENCODERS"),
    );
    for (i, c) in cases.iter().enumerate() {
        eprintln!(
            "passes: {c:?}: a few pixels a draw {:.0} us for the list ({:.1} us a draw); every tile a draw {:.0} us ({:.1} us a draw); every pixel written a draw {:.0} us ({:.1} us a draw)",
            best[i],
            best[i] / f64::from(N),
            full[i],
            full[i] / f64::from(N),
            all[i],
            all[i] / f64::from(N),
        );
    }
    eprintln!(
        "passes: a dispatch behind a barrier {:.1} us, against {:.1} us in a run with no barrier",
        best[8] / f64::from(N),
        best[3] / f64::from(N),
    );
    eprintln!(
        "passes: {N} dispatches of real work: {:.0} us with nothing between them, {:.0} us each behind a barrier of \
         every unordered access, {:.0} us each behind a transition of another buffer, {:.0} us \
         each behind a barrier naming a buffer none binds, {:.0} us each behind one naming the buffer they write \
         (NAMED_BARRIERS={}, DISPATCH_BARRIERS={})",
        best[9],
        best[10],
        best[11],
        best[12],
        best[13],
        env("MANGROVE_D3D12_NAMED_BARRIERS"),
        env("MANGROVE_D3D12_DISPATCH_BARRIERS"),
    );
    for (what, v) in [
        ("draws of a few pixels (few tiles touched)", best),
        ("draws over every tile, keeping no pixel", full),
        ("draws writing every pixel", all),
    ] {
        let per = |i: usize| v[i] / f64::from(N);
        eprintln!(
            "passes, {what}: a pass opened again behind a dispatch whose targets and depth are discarded after its \
             draw {:.1} us a draw against {:.1} us without the discards (DISCARD_STORES={}, DISCARDS={})",
            per(14),
            per(1),
            env("MANGROVE_D3D12_DISCARD_STORES"),
            env("MANGROVE_D3D12_DISCARDS"),
        );
        eprintln!(
            "passes, {what}: a draw in an open pass {:.1} us; a pass opened again behind a dispatch {:.1} us more \
             than the dispatches first and one pass (a dispatch alone {:.1} us); a clear of every target before a \
             draw {:.1} us more; of the depth alone {:.1} us more; a copy before a draw {:.1} us more than the \
             copies first",
            per(0),
            per(1) - per(2),
            per(3),
            per(4) - per(0),
            per(5) - per(0),
            per(6) - per(7),
        );
    }
}
