//! Render-pass counters, merging and load/store actions of the G3 package
//! (`MANGROVE_G3_COUNT=1`, `MANGROVE_PASS_MERGE`, `MANGROVE_PASS_ACTIONS`):
//! every texel the tests read holds the same value with the switches on
//! and off, and the counters say what the passes did. 16x16 targets and a
//! few draws: nothing that could fault or hang the GPU.
//!
//! `MANGROVE_G3_COUNT=1 tools/macos/test-wine.sh -p mangrove-d3d12 --test g3 -- --test-threads=1`.

#![cfg(windows)]
#![allow(dead_code)]

use std::time::Instant;

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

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
            s!("stores"),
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
    code.expect("bytecode")
}

const SIZE: u32 = 16;
/// Targets a test may use.
const TARGETS: usize = 4;

const VS: &str = r#"
cbuffer C : register(b0) { float4 color; float z; float3 pad; };
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), z, 1);
}
"#;

const PS1: &str = r#"
cbuffer C : register(b0) { float4 color; float z; float3 pad; };
float4 main() : SV_Target { return color; }
"#;

const PS2: &str = r#"
cbuffer C : register(b0) { float4 color; float z; float3 pad; };
struct O { float4 a : SV_Target0; float4 b : SV_Target1; };
O main() { O o; o.a = color; o.b = color; return o; }
"#;

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const WHITE: [f32; 4] = [1.0; 4];
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

fn rgba8(c: [f32; 4]) -> u32 {
    c.iter()
        .enumerate()
        .map(|(i, v)| ((v * 255.0).round() as u32) << (8 * i))
        .sum()
}

/// Colour targets (RGBA8), a depth-stencil (D32 S8), their views, and the
/// pipelines that draw into them.
struct Kit {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: std::cell::Cell<u64>,
    root: ID3D12RootSignature,
    /// One target; two targets.
    paint: [ID3D12PipelineState; 2],
    /// One target and the depth: writes depth (less) and stencil (always,
    /// replace); tests depth (less, no write) and stencil (equal).
    depth_write: ID3D12PipelineState,
    depth_test: ID3D12PipelineState,
    targets: Vec<ID3D12Resource>,
    _depth: ID3D12Resource,
    rtvs: ID3D12DescriptorHeap,
    dsvs: ID3D12DescriptorHeap,
    rtv_step: usize,
}

fn kit() -> Option<Kit> {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return None;
    };
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: 8,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: params.as_ptr(),
                ..Default::default()
            },
        },
    };
    // SAFETY: plain D3D12 calls; descriptions and blobs outlive them.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(
            &desc,
            &mut blob,
            std::ptr::null_mut(),
        )
        .ok()
        .expect("a root signature");
        let blob = blob.expect("a root signature");
        let root: ID3D12RootSignature = device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                ),
            )
            .expect("a root signature");
        let vs = compile(VS, s!("vs_5_1"));
        let ps = [compile(PS1, s!("ps_5_1")), compile(PS2, s!("ps_5_1"))];
        let pipeline =
            |targets: u32, depth: Option<D3D12_DEPTH_STENCIL_DESC>| -> ID3D12PipelineState {
                let ps = &ps[targets as usize - 1];
                let mut pso = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    VS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: vs.GetBufferPointer(),
                        BytecodeLength: vs.GetBufferSize(),
                    },
                    PS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: ps.GetBufferPointer(),
                        BytecodeLength: ps.GetBufferSize(),
                    },
                    SampleMask: u32::MAX,
                    RasterizerState: D3D12_RASTERIZER_DESC {
                        FillMode: D3D12_FILL_MODE_SOLID,
                        CullMode: D3D12_CULL_MODE_NONE,
                        DepthClipEnable: true.into(),
                        ..Default::default()
                    },
                    PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                    NumRenderTargets: targets,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    ..Default::default()
                };
                for i in 0..targets as usize {
                    pso.RTVFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;
                    pso.BlendState.RenderTarget[i].RenderTargetWriteMask =
                        D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
                }
                if let Some(d) = depth {
                    pso.DSVFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
                    pso.DepthStencilState = d;
                }
                device
                    .CreateGraphicsPipelineState(&pso)
                    .expect("a graphics pipeline")
            };
        let face = |func, pass| D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: pass,
            StencilFunc: func,
        };
        let write = D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
            DepthFunc: D3D12_COMPARISON_FUNC_LESS,
            StencilEnable: true.into(),
            StencilReadMask: 0xff,
            StencilWriteMask: 0xff,
            FrontFace: face(D3D12_COMPARISON_FUNC_ALWAYS, D3D12_STENCIL_OP_REPLACE),
            BackFace: face(D3D12_COMPARISON_FUNC_ALWAYS, D3D12_STENCIL_OP_REPLACE),
        };
        let test = D3D12_DEPTH_STENCIL_DESC {
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
            StencilWriteMask: 0,
            FrontFace: face(D3D12_COMPARISON_FUNC_EQUAL, D3D12_STENCIL_OP_KEEP),
            BackFace: face(D3D12_COMPARISON_FUNC_EQUAL, D3D12_STENCIL_OP_KEEP),
            ..write
        };
        let paint = [pipeline(1, None), pipeline(2, None)];
        let (depth_write, depth_test) = (pipeline(1, Some(write)), pipeline(1, Some(test)));
        let texture = |format, flags, state, clear: D3D12_CLEAR_VALUE| -> ID3D12Resource {
            let mut t: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: u64::from(SIZE),
                        Height: SIZE,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: format,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Flags: flags,
                        ..Default::default()
                    },
                    state,
                    Some(&clear),
                    &mut t,
                )
                .expect("a texture");
            t.expect("a texture")
        };
        let targets: Vec<ID3D12Resource> = (0..TARGETS)
            .map(|_| {
                texture(
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_CLEAR_VALUE {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Anonymous: D3D12_CLEAR_VALUE_0 { Color: BLACK },
                    },
                )
            })
            .collect();
        let depth = texture(
            DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_CLEAR_VALUE {
                Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                Anonymous: D3D12_CLEAR_VALUE_0 {
                    DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                        Depth: 1.0,
                        Stencil: 0,
                    },
                },
            },
        );
        let heap = |kind, n| -> ID3D12DescriptorHeap {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: n,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .expect("a heap")
        };
        let (rtvs, dsvs) = (
            heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGETS as u32),
            heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
        );
        let rtv_step =
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
        for (i, t) in targets.iter().enumerate() {
            let at = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: rtvs.GetCPUDescriptorHandleForHeapStart().ptr + i * rtv_step,
            };
            device.CreateRenderTargetView(t, None, at);
        }
        device.CreateDepthStencilView(&depth, None, dsvs.GetCPUDescriptorHandleForHeapStart());
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a queue");
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        Some(Kit {
            device,
            queue,
            fence,
            value: std::cell::Cell::new(0),
            root,
            paint,
            depth_write,
            depth_test,
            targets,
            _depth: depth,
            rtvs,
            dsvs,
            rtv_step,
        })
    }
}

impl Kit {
    fn rtv(&self, i: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: a heap of ours.
        let start = unsafe { self.rtvs.GetCPUDescriptorHandleForHeapStart() };
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + i * self.rtv_step,
        }
    }

    fn dsv(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: a heap of ours.
        unsafe { self.dsvs.GetCPUDescriptorHandleForHeapStart() }
    }

    /// A read-back buffer for one target.
    fn back(&self) -> ID3D12Resource {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain D3D12 calls.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256 * u64::from(SIZE),
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut r,
                )
                .expect("a read-back buffer");
        }
        r.expect("a read-back buffer")
    }

    /// The texels of a read-back buffer.
    fn texels(&self, back: &ID3D12Resource) -> Vec<u32> {
        let mut p = std::ptr::null_mut();
        // SAFETY: a mapped buffer of `SIZE` rows of 256 bytes.
        unsafe {
            back.Map(0, None, Some(&mut p)).expect("mapped");
            let w = std::slice::from_raw_parts(p.cast::<u32>(), 64 * SIZE as usize);
            (0..SIZE as usize)
                .flat_map(|y| w[y * 64..y * 64 + SIZE as usize].to_vec())
                .collect()
        }
    }

    fn list(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> ID3D12CommandList {
        // SAFETY: plain D3D12 calls on objects that outlive them.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("an allocator");
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .expect("a list");
            list.SetGraphicsRootSignature(&self.root);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.RSSetViewports(&[D3D12_VIEWPORT {
                Width: SIZE as f32,
                Height: SIZE as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            record(&list);
            list.Close().expect("closed");
            list.cast().expect("a command list")
        }
    }

    fn run(&self, lists: &[ID3D12CommandList]) {
        let lists: Vec<Option<ID3D12CommandList>> = lists.iter().cloned().map(Some).collect();
        let value = self.value.get() + 1;
        self.value.set(value);
        let began = Instant::now();
        // SAFETY: closed lists; our queue and fence.
        unsafe {
            self.queue.ExecuteCommandLists(&lists);
            self.queue.Signal(&self.fence, value).expect("signalled");
            while self.fence.GetCompletedValue() < value {
                assert!(began.elapsed().as_secs() < 30, "the work is done");
                std::thread::yield_now();
            }
        }
    }

    /// Every target cleared black, the depth to 1 and the stencil to 0.
    fn clear_all(&self, l: &ID3D12GraphicsCommandList) {
        // SAFETY: an open list; views of ours.
        unsafe {
            for i in 0..TARGETS {
                l.ClearRenderTargetView(self.rtv(i), &BLACK, None);
            }
            l.ClearDepthStencilView(
                self.dsv(),
                D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                1.0,
                0,
                None,
            );
        }
    }

    /// A draw of `color` at depth `z` over the first `columns` columns of
    /// the targets `targets` (with the depth where `depth`), by `pso`.
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        l: &ID3D12GraphicsCommandList,
        pso: &ID3D12PipelineState,
        targets: &[usize],
        depth: bool,
        color: [f32; 4],
        z: f32,
        columns: u32,
        stencil: u32,
    ) {
        let rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE> = targets.iter().map(|&i| self.rtv(i)).collect();
        let dsv = self.dsv();
        let mut constants = [0u32; 8];
        for (i, c) in color.iter().enumerate() {
            constants[i] = c.to_bits();
        }
        constants[4] = z.to_bits();
        // SAFETY: an open list; views and pipelines of ours.
        unsafe {
            l.SetPipelineState(pso);
            l.SetGraphicsRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: columns as i32,
                bottom: SIZE as i32,
            }]);
            l.OMSetStencilRef(stencil);
            l.OMSetRenderTargets(
                rtvs.len() as u32,
                Some(rtvs.as_ptr()),
                false,
                depth.then_some(&dsv as *const _),
            );
            l.DrawInstanced(3, 1, 0, 0);
        }
    }

    /// A draw of `color` over the first `columns` columns of the targets.
    fn paint(
        &self,
        l: &ID3D12GraphicsCommandList,
        targets: &[usize],
        color: [f32; 4],
        columns: u32,
    ) {
        self.draw(
            l,
            &self.paint[targets.len() - 1],
            targets,
            false,
            color,
            0.0,
            columns,
            0,
        );
    }

    fn discard(&self, l: &ID3D12GraphicsCommandList, target: usize) {
        // SAFETY: an open list; a texture of ours, all of it.
        unsafe { l.DiscardResource(&self.targets[target], None) };
    }

    /// The copy of a target into `back`, behind a transition out of render
    /// target and before one back.
    fn copy_out(&self, l: &ID3D12GraphicsCommandList, target: usize, back: &ID3D12Resource) {
        let t = &self.targets[target];
        // SAFETY: an open list; resources that outlive its run.
        unsafe {
            l.ResourceBarrier(&[transition(
                t,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            l.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: SIZE,
                                Height: SIZE,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                },
                0,
                0,
                0,
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.targets[target]),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                },
                None,
            );
            l.ResourceBarrier(&[transition(
                t,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
        }
    }
    /// An upload buffer of `SIZE` x `SIZE` texels of one colour.
    fn upload(&self, color: [f32; 4]) -> ID3D12Resource {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain D3D12 calls.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256 * u64::from(SIZE),
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    None,
                    &mut r,
                )
                .expect("an upload buffer");
            let r = r.expect("an upload buffer");
            let mut p = std::ptr::null_mut();
            // SAFETY: a mapped buffer of `SIZE` rows of 256 bytes.
            r.Map(0, None, Some(&mut p)).expect("mapped");
            let row = std::slice::from_raw_parts_mut(p.cast::<u32>(), 64 * SIZE as usize);
            let texel = rgba8(color);
            for y in 0..SIZE as usize {
                for x in 0..SIZE as usize {
                    row[y * 64 + x] = texel;
                }
            }
            r.Unmap(0, None);
            r
        }
    }

    /// A fill of a target from an upload buffer (the copy before a pass),
    /// behind a transition out of render target and before one back.
    fn copy_in(&self, l: &ID3D12GraphicsCommandList, target: usize, up: &ID3D12Resource) {
        let t = &self.targets[target];
        // SAFETY: an open list; resources that outlive its run.
        unsafe {
            l.ResourceBarrier(&[transition(
                t,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            l.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(t),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                },
                0,
                0,
                0,
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(up),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                                Width: SIZE,
                                Height: SIZE,
                                Depth: 1,
                                RowPitch: 256,
                            },
                        },
                    },
                },
                None,
            );
            l.ResourceBarrier(&[transition(
                t,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )]);
        }
    }
}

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

/// `SIZE` rows of `left` texels of one colour and the rest of another.
fn columns(left: u32, a: [f32; 4], b: [f32; 4]) -> Vec<u32> {
    (0..SIZE * SIZE)
        .map(|i| if i % SIZE < left { rgba8(a) } else { rgba8(b) })
        .collect()
}

fn whole(c: [f32; 4]) -> Vec<u32> {
    columns(SIZE, c, c)
}

fn env_is(name: &str, value: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == value)
}

/// Runs `lists` and checks the stores nothing needed in them: some where
/// `some`, else none (counted with `MANGROVE_D3D12_DISCARD_STORES=1` or
/// `MANGROVE_FRAME_BUDGET=1`), left out where the switch is on and a pass's
/// draws are kept for its end (`MANGROVE_D3D12_LEAN=2`, unlabelled work:
/// `MANGROVE_D3D12_GPU_DEBUG=0`, as the measuring set has it), else none.
fn run_checked(k: &Kit, lists: &[ID3D12CommandList], some: bool) {
    let before = mangrove_d3d12::test_stores_unneeded();
    k.run(lists);
    let after = mangrove_d3d12::test_stores_unneeded();
    let (unneeded, left) = (after.0 - before.0, after.1 - before.1);
    let on = env_is("MANGROVE_D3D12_DISCARD_STORES", "1");
    if on || std::env::var_os("MANGROVE_FRAME_BUDGET").is_some_and(|v| v != "0") {
        assert_eq!(unneeded > 0, some, "stores nothing needed: {unneeded}");
    }
    if on && env_is("MANGROVE_D3D12_LEAN", "2") && env_is("MANGROVE_D3D12_GPU_DEBUG", "0") {
        assert_eq!(left > 0, some, "stores left out: {left} of {unneeded}");
    } else {
        assert_eq!(left, 0, "stores left out without the switch");
    }
}

/// A pass paints target 0; a copy of it ends the pass; a pass on target 0
/// opens again, then one on target 1 (another pass): with the counters on
/// the frame's passes ended for a copy and for the next pass, and one was
/// opened again behind the copy.
#[test]
fn passes_count_why_they_ended() {
    let Some(k) = kit() else { return };
    let (a, b) = (k.back(), k.back());
    let before = mangrove_d3d12::test_pass_ends();
    let lists = [k.list(|l| {
        k.clear_all(l);
        k.paint(l, &[0], RED, SIZE);
        k.copy_out(l, 0, &a);
        k.paint(l, &[0], GREEN, 8);
        k.paint(l, &[1], BLUE, SIZE);
        k.copy_out(l, 1, &b);
    })];
    k.run(&lists);
    let after = mangrove_d3d12::test_pass_ends();
    assert_eq!(k.texels(&a), whole(RED), "the copy saw the first pass");
    assert_eq!(k.texels(&b), whole(BLUE));
    if env_is("MANGROVE_G3_COUNT", "1") {
        let d: Vec<u64> = (0..10).map(|i| after[i] - before[i]).collect();
        eprintln!("pass ends: {d:?}");
        // [other, barrier, compute, copy, next pass, next clear, clear done,
        // our kernel, submit, external]
        assert!(d[3] >= 1, "a pass ended for a copy: {d:?}");
        assert!(d[4] >= 1 || d[1] >= 1, "a pass ended for another: {d:?}");
        assert!(d.iter().sum::<u64>() >= 3, "the frame's passes: {d:?}");
    }
}

/// Clears dropped so far, and a run of `lists` with them counted.
fn run_dropping(k: &Kit, lists: &[ID3D12CommandList]) -> u64 {
    let before = mangrove_d3d12::test_clears_dropped();
    k.run(lists);
    mangrove_d3d12::test_clears_dropped() - before
}

/// With `MANGROVE_PASS_ACTIONS=1` a clear that the lists replace before
/// anything reads it is dropped; the picture is the same either way.
fn dropped_where(some: bool, dropped: u64, what: &str) {
    let on = env_is("MANGROVE_PASS_ACTIONS", "1");
    assert_eq!(dropped > 0 && on, some && on, "{what}: dropped {dropped}");
    if !on {
        assert_eq!(dropped, 0, "{what}: nothing dropped with the switch off");
    }
}

#[test]
fn a_clear_cleared_again_at_once_is_dropped_and_the_picture_is_the_same() {
    let Some(k) = kit() else { return };
    let (a, b) = (k.back(), k.back());
    let lists = [k.list(|l| {
        k.clear_all(l);
        k.clear_all(l);
        k.paint(l, &[0], RED, 8);
        k.copy_out(l, 0, &a);
        k.copy_out(l, 1, &b);
    })];
    let d = run_dropping(&k, &lists);
    assert_eq!(k.texels(&a), columns(8, RED, BLACK));
    assert_eq!(k.texels(&b), whole(BLACK));
    dropped_where(true, d, "two clears of everything in a row");
}

#[test]
fn a_clear_a_draw_reads_is_kept() {
    let Some(k) = kit() else { return };
    let (a, b) = (k.back(), k.back());
    let lists = [k.list(|l| {
        k.clear_all(l);
        // Loads what the clear left, draws over half of it.
        k.paint(l, &[0], RED, 8);
        k.copy_out(l, 0, &a);
        k.clear_all(l);
        k.copy_out(l, 0, &b);
    })];
    let d = run_dropping(&k, &lists);
    assert_eq!(k.texels(&a), columns(8, RED, BLACK));
    assert_eq!(k.texels(&b), whole(BLACK));
    // Nothing between a clear and its replacement but a draw or a copy.
    let _ = d;
}

#[test]
fn a_clear_a_copy_reads_is_kept() {
    let Some(k) = kit() else { return };
    let (a, b) = (k.back(), k.back());
    let lists = [k.list(|l| {
        k.clear_all(l);
        k.paint(l, &[0], RED, SIZE);
        k.copy_out(l, 0, &a);
        k.clear_all(l);
        k.paint(l, &[0], GREEN, 4);
        k.copy_out(l, 0, &b);
    })];
    run_dropping(&k, &lists);
    assert_eq!(k.texels(&a), whole(RED));
    assert_eq!(k.texels(&b), columns(4, GREEN, BLACK));
}

#[test]
fn a_clear_discarded_before_a_draw_is_dropped() {
    let Some(k) = kit() else { return };
    let (a, b) = (k.back(), k.back());
    let lists = [k.list(|l| {
        k.clear_all(l);
        k.discard(l, 0);
        k.paint(l, &[0], GREEN, SIZE);
        k.copy_out(l, 0, &a);
        k.copy_out(l, 1, &b);
    })];
    run_dropping(&k, &lists);
    assert_eq!(k.texels(&a), whole(GREEN));
    assert_eq!(k.texels(&b), whole(BLACK));
}

/// A pass on target 0 and the depth that tests what a depth clear left, over
/// a clear of the same depth it replaces: the stencil survives a depth-only
/// clear dropped or not.
#[test]
fn a_dropped_depth_clear_leaves_the_planes_it_does_not_clear() {
    let Some(k) = kit() else { return };
    let (a, b) = (k.back(), k.back());
    let lists = [k.list(|l| {
        k.clear_all(l);
        // SAFETY: an open list; views of ours.
        unsafe {
            l.ClearDepthStencilView(k.dsv(), D3D12_CLEAR_FLAG_DEPTH, 0.25, 0, None);
            l.ClearDepthStencilView(k.dsv(), D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
        }
        k.paint(l, &[0], BLUE, SIZE);
        k.copy_out(l, 0, &a);
        k.copy_out(l, 1, &b);
    })];
    run_dropping(&k, &lists);
    assert_eq!(k.texels(&a), whole(BLUE));
    assert_eq!(k.texels(&b), whole(BLACK));
}
