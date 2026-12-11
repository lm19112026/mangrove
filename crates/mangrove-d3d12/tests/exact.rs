//! Transitions of textures between a state only passes and copies reach and
//! one any shader may (`MANGROVE_D3D12_ENCODER_ORDER=exact`, `order::exact`):
//! what reads a texture after a transition out of a render target sees
//! what the pass drew, even with slow work beside the pass that the reader
//! no longer waits for; a copy into a texture after a transition out of a
//! shader-read state comes after the slow shader that read it. Both hold in
//! every order (`chain`, `d3d12`, `exact`); `none` makes them fail.
//!
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test exact -- --test-threads=1`.

#![cfg(windows)]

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
            s!("exact"),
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

/// The texture's side.
const SIZE: u32 = 16;
/// Its texels.
const TEXELS: u32 = SIZE * SIZE;
/// A slow shader's loop per thread: milliseconds of GPU time.
const ITERATIONS: u32 = 200_000;

/// Writes `value + i` at `i` of u0 after `iterations` steps (work beside).
const SLOW: &str = r#"
RWByteAddressBuffer dst : register(u0);
cbuffer Args : register(b0) { uint iterations; uint zero; uint value; uint n; };
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    uint h = i;
    for (uint k = 0; k < iterations; k++) { h = h * 1664525u + 1013904223u; }
    if (i < n) { dst.Store(i * 4, value + i + (h & zero)); }
}
"#;

/// Copies t0's texels (RGBA8 as one word) into u0, after `iterations` steps
/// (0: a quick reader; else a slow one, still reading when what follows it
/// may start).
const READ: &str = r#"
Texture2D<uint4> t : register(t0);
RWByteAddressBuffer dst : register(u0);
cbuffer Args : register(b0) { uint iterations; uint zero; uint value; uint n; };
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    uint h = i;
    for (uint k = 0; k < iterations; k++) { h = h * 1664525u + 1013904223u; }
    if (i < n) {
        uint4 c = t.Load(int3(i % 16, i / 16, 0));
        dst.Store(i * 4, (c.r | (c.g << 8) | (c.b << 16) | (c.a << 24)) + (h & zero));
    }
}
"#;

const VS: &str = r#"
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
"#;

const PS: &str = r#"
float4 main() : SV_Target { return float4(1, 0.5, 0, 1); }
"#;

struct Kit {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: std::cell::Cell<u64>,
    root: ID3D12RootSignature,
    slow: ID3D12PipelineState,
    read: ID3D12PipelineState,
    draw: ID3D12PipelineState,
}

fn kit() -> Option<Kit> {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return None;
    };
    let range = D3D12_DESCRIPTOR_RANGE1 {
        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        NumDescriptors: 1,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        Flags: D3D12_DESCRIPTOR_RANGE_FLAG_NONE,
        OffsetInDescriptorsFromTableStart: 0,
    };
    let params = [
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: 0,
                    RegisterSpace: 0,
                    Num32BitValues: 4,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
        D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 1,
                    pDescriptorRanges: &range,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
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
        let compute = |source: &str| -> ID3D12PipelineState {
            let code = compile(source, s!("cs_5_1"));
            device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.GetBufferPointer(),
                        BytecodeLength: code.GetBufferSize(),
                    },
                    ..Default::default()
                })
                .expect("a compute pipeline")
        };
        let (slow, read) = (compute(SLOW), compute(READ));
        let (vs, ps) = (compile(VS, s!("vs_5_1")), compile(PS, s!("ps_5_1")));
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
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        // Drawn through an sRGB view of a typeless texture: the pass's
        // attachment is a view, the barriers name the texture.
        pso.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let draw: ID3D12PipelineState = device
            .CreateGraphicsPipelineState(&pso)
            .expect("a graphics pipeline");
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
            slow,
            read,
            draw,
        })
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

/// A texture of `SIZE` squared (typeless RGBA8), its sRGB RTV, its UINT
/// SRV in a shader-visible heap, and a buffer of `TEXELS` words it is read
/// into.
struct Texture {
    texture: ID3D12Resource,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    srv: D3D12_GPU_DESCRIPTOR_HANDLE,
    heap: ID3D12DescriptorHeap,
    _rtvs: ID3D12DescriptorHeap,
}

impl Kit {
    fn buffer(
        &self,
        words: u32,
        fill: u32,
        kind: D3D12_HEAP_TYPE,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain D3D12 calls; our buffers are shared memory, mappable.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: kind,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: u64::from(words) * 4,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: if kind == D3D12_HEAP_TYPE_DEFAULT {
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                        } else {
                            D3D12_RESOURCE_FLAG_NONE
                        },
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut r,
                )
                .expect("a buffer");
            let r = r.expect("a buffer");
            let mut p = std::ptr::null_mut();
            r.Map(0, None, Some(&mut p)).expect("mapped");
            std::slice::from_raw_parts_mut(p.cast::<u32>(), words as usize).fill(fill);
            r
        }
    }

    fn words(&self, r: &ID3D12Resource, n: u32) -> Vec<u32> {
        let mut p = std::ptr::null_mut();
        // SAFETY: a mapped buffer of at least `n` words.
        unsafe {
            r.Map(0, None, Some(&mut p)).expect("mapped");
            std::slice::from_raw_parts(p.cast::<u32>(), n as usize).to_vec()
        }
    }

    fn texture(&self, state: D3D12_RESOURCE_STATES) -> Texture {
        // SAFETY: plain D3D12 calls with descriptions that outlive them.
        unsafe {
            let mut texture: Option<ID3D12Resource> = None;
            self.device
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
                        Format: DXGI_FORMAT_R8G8B8A8_TYPELESS,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut texture,
                )
                .expect("a texture");
            let texture = texture.expect("a texture");
            let rtvs: ID3D12DescriptorHeap = self
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .expect("an RTV heap");
            let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
            self.device.CreateRenderTargetView(
                &texture,
                Some(&D3D12_RENDER_TARGET_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                    ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
                rtv,
            );
            let heap: ID3D12DescriptorHeap = self
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("a heap");
            self.device.CreateShaderResourceView(
                &texture,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R8G8B8A8_UINT,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MipLevels: 1,
                            ..Default::default()
                        },
                    },
                }),
                heap.GetCPUDescriptorHandleForHeapStart(),
            );
            let srv = heap.GetGPUDescriptorHandleForHeapStart();
            Texture {
                texture,
                rtv,
                srv,
                heap,
                _rtvs: rtvs,
            }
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
            list.SetComputeRootSignature(&self.root);
            list.SetGraphicsRootSignature(&self.root);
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

    /// Records `slow` over `TEXELS * 16` words of `dst` (work beside).
    fn slow(&self, l: &ID3D12GraphicsCommandList, dst: &ID3D12Resource) {
        let n = TEXELS * 16;
        // SAFETY: an open list; resources that outlive its run.
        unsafe {
            l.SetPipelineState(&self.slow);
            l.SetComputeRootUnorderedAccessView(0, dst.GetGPUVirtualAddress());
            l.SetComputeRoot32BitConstants(1, 4, [ITERATIONS, 0, 1, n].as_ptr().cast(), 0);
            l.Dispatch(n / 64, 1, 1);
        }
    }

    /// Records the read of `t`'s texels into `dst` after `iterations` steps.
    fn read(
        &self,
        l: &ID3D12GraphicsCommandList,
        t: &Texture,
        dst: &ID3D12Resource,
        iterations: u32,
    ) {
        // SAFETY: an open list; resources that outlive its run.
        unsafe {
            l.SetDescriptorHeaps(&[Some(t.heap.clone())]);
            l.SetPipelineState(&self.read);
            l.SetComputeRootUnorderedAccessView(0, dst.GetGPUVirtualAddress());
            l.SetComputeRoot32BitConstants(1, 4, [iterations, 0, 0, TEXELS].as_ptr().cast(), 0);
            l.SetComputeRootDescriptorTable(2, t.srv);
            l.Dispatch(TEXELS / 64, 1, 1);
        }
    }

    /// Records a full-screen draw into `t` (orange).
    fn draw(&self, l: &ID3D12GraphicsCommandList, t: &Texture) {
        self.draw_columns(l, t, SIZE);
    }

    /// Records a draw into `t` (orange) of its first `columns` columns.
    fn draw_columns(&self, l: &ID3D12GraphicsCommandList, t: &Texture, columns: u32) {
        // SAFETY: an open list; resources that outlive its run.
        unsafe {
            l.SetPipelineState(&self.draw);
            l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            l.RSSetViewports(&[D3D12_VIEWPORT {
                Width: SIZE as f32,
                Height: SIZE as f32,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            l.RSSetScissorRects(&[RECT {
                left: 0,
                top: 0,
                right: columns as i32,
                bottom: SIZE as i32,
            }]);
            l.OMSetRenderTargets(1, Some(&t.rtv), false, None);
            l.DrawInstanced(3, 1, 0, 0);
        }
    }

    /// Records the copy of `t` into `back` (`SIZE` rows of 256 bytes).
    fn copy_out(&self, l: &ID3D12GraphicsCommandList, t: &Texture, back: &ID3D12Resource) {
        // SAFETY: an open list; resources that outlive its run.
        unsafe {
            l.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: footprint(),
                    },
                },
                0,
                0,
                0,
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&t.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                },
                None,
            );
        }
    }

    /// Records the copy of `from` (`SIZE` rows of 256 bytes) into `t`.
    fn copy_in(&self, l: &ID3D12GraphicsCommandList, t: &Texture, from: &ID3D12Resource) {
        // SAFETY: an open list; resources that outlive its run.
        unsafe {
            l.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&t.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                },
                0,
                0,
                0,
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(from),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: footprint(),
                    },
                },
                None,
            );
        }
    }
}

fn footprint() -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_R8G8B8A8_TYPELESS,
            Width: SIZE,
            Height: SIZE,
            Depth: 1,
            RowPitch: 256,
        },
    }
}

fn barrier(l: &ID3D12GraphicsCommandList, b: &[D3D12_RESOURCE_BARRIER]) {
    // SAFETY: an open list; barriers of live resources.
    unsafe { l.ResourceBarrier(b) };
}

/// The texels of a read-back buffer of `SIZE` rows of 256 bytes.
fn texels(k: &Kit, back: &ID3D12Resource) -> Vec<u32> {
    let w = k.words(back, 64 * SIZE);
    (0..SIZE as usize)
        .flat_map(|y| w[y * 64..y * 64 + SIZE as usize].to_vec())
        .collect()
}

/// Blue, as the texture first holds it.
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];

/// A pass draws into a texture beside slow work it does not wait for (no
/// barrier between them); a transition out of render target; a quick
/// shader read of the texture: it reads what the pass drew, not what was
/// there before.
#[test]
fn a_shader_after_a_transition_out_of_a_render_target_reads_what_the_pass_drew() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let t = k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET);
        // Blue first, done before the test's list.
        // SAFETY: an open list; the texture's view.
        k.run(&[k.list(|l| unsafe { l.ClearRenderTargetView(t.rtv, &BLUE, None) })]);
        let beside = k.buffer(
            TEXELS * 16,
            0,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let got = k.buffer(
            TEXELS,
            0,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let back = k.buffer(
            64 * SIZE,
            0,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let list = k.list(|l| {
            k.slow(l, &beside);
            k.draw(l, &t);
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )],
            );
            k.read(l, &t, &got, 0);
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )],
            );
            k.copy_out(l, &t, &back);
        });
        k.run(&[list]);
        let drawn = texels(&k, &back);
        let read = k.words(&got, TEXELS);
        let blue = 0xffff_0000u32;
        assert!(
            drawn.iter().all(|&p| p == drawn[0] && p != blue),
            "round {round}: the pass drew {:#x}",
            drawn[0]
        );
        let wrong = read.iter().filter(|&&p| p != drawn[0]).count();
        assert_eq!(
            wrong, 0,
            "round {round}: {wrong} of {TEXELS} texels read not the pass's {:#x} (first {:#x})",
            drawn[0], read[0]
        );
    }
}

/// A slow shader reads a texture; a transition into copy destination; a
/// copy over it: the shader read what was there before the copy.
#[test]
fn a_copy_after_a_transition_out_of_a_shader_read_comes_after_the_reader() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let t = k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET);
        // SAFETY: an open list; the texture's view.
        k.run(&[k.list(|l| unsafe {
            l.ClearRenderTargetView(t.rtv, &BLUE, None);
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )],
            );
        })]);
        let green = 0xff00_ff00u32;
        let from = k.buffer(
            64 * SIZE,
            green,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let got = k.buffer(
            TEXELS,
            0,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let back = k.buffer(
            64 * SIZE,
            0,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let list = k.list(|l| {
            k.read(l, &t, &got, ITERATIONS);
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )],
            );
            k.copy_in(l, &t, &from);
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )],
            );
            k.copy_out(l, &t, &back);
        });
        k.run(&[list]);
        let after = texels(&k, &back);
        assert!(
            after.iter().all(|&p| p == green),
            "round {round}: the copy left {:#x}",
            after[0]
        );
        let read = k.words(&got, TEXELS);
        let blue = 0xffff_0000u32;
        let wrong = read.iter().filter(|&&p| p != blue).count();
        assert_eq!(
            wrong, 0,
            "round {round}: {wrong} of {TEXELS} texels read not the blue before the copy (first {:#x})",
            read[0]
        );
    }
}

/// Draws into a texture, a dispatch among them with no barrier between
/// (its root constants set after the first draw), more draws on the same
/// texture: the texture holds the draws' colour and the dispatch wrote what
/// its constants say (`MANGROVE_D3D12_DISPATCHES_AHEAD=1` encodes it ahead of
/// the pass, with the state it was recorded with).
#[test]
fn a_dispatch_among_draws_on_one_target_writes_what_its_state_says() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let t = k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET);
        let y = k.buffer(
            TEXELS * 16,
            0,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let back = k.buffer(
            64 * SIZE,
            0,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let n = TEXELS * 16;
        let value = 0x7000_0000 + round;
        let list = k.list(|l| {
            // SAFETY: an open list; the texture's view.
            unsafe { l.ClearRenderTargetView(t.rtv, &BLUE, None) };
            k.draw(l, &t);
            // SAFETY: an open list; resources that outlive its run.
            unsafe {
                l.SetPipelineState(&k.slow);
                l.SetComputeRootUnorderedAccessView(0, y.GetGPUVirtualAddress());
                l.SetComputeRoot32BitConstants(1, 4, [1000u32, 0, value, n].as_ptr().cast(), 0);
                l.Dispatch(n / 64, 1, 1);
            }
            k.draw(l, &t);
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )],
            );
            k.copy_out(l, &t, &back);
        });
        k.run(&[list]);
        let drawn = texels(&k, &back);
        let blue = 0xffff_0000u32;
        assert!(
            drawn.iter().all(|&p| p == drawn[0] && p != blue),
            "round {round}: the draws left {:#x}",
            drawn[0]
        );
        let w = k.words(&y, n);
        let wrong = (0..n).filter(|&i| w[i as usize] != value + i).count();
        assert_eq!(
            wrong, 0,
            "round {round}: {wrong} of {n} words not the dispatch's (first {:#x})",
            w[0]
        );
    }
}

/// A texture discarded whole, then written by a copy, then half drawn
/// over: the pass loads what the copy wrote (a discard is taken only up to
/// the next work that could write the texture, `MANGROVE_D3D12_DISCARDS=1`);
/// a texture discarded and then drawn over whole holds the draw.
#[test]
fn a_discarded_texture_written_before_its_pass_is_loaded() {
    let Some(k) = kit() else { return };
    let green = 0xff00_ff00u32;
    for round in 0..3 {
        let t = k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET);
        // SAFETY: an open list; the texture's view.
        k.run(&[k.list(|l| unsafe { l.ClearRenderTargetView(t.rtv, &BLUE, None) })]);
        let from = k.buffer(
            64 * SIZE,
            green,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let back = k.buffer(
            64 * SIZE,
            0,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let list = k.list(|l| {
            // SAFETY: an open list; a live texture.
            unsafe { l.DiscardResource(&t.texture, None) };
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )],
            );
            k.copy_in(l, &t, &from);
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )],
            );
            k.draw_columns(l, &t, SIZE / 2);
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )],
            );
            k.copy_out(l, &t, &back);
        });
        k.run(&[list]);
        let px = texels(&k, &back);
        let drawn = px[0];
        assert_ne!(drawn, green, "round {round}: the draw left nothing");
        for y in 0..SIZE as usize {
            for x in 0..SIZE as usize {
                let want = if x < SIZE as usize / 2 { drawn } else { green };
                assert_eq!(
                    px[y * SIZE as usize + x],
                    want,
                    "round {round}: texel ({x}, {y})"
                );
            }
        }
        // Discarded, then drawn over whole: the draw everywhere.
        let t = k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET);
        let back = k.buffer(
            64 * SIZE,
            0,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let list = k.list(|l| {
            // SAFETY: an open list; a live texture.
            unsafe { l.DiscardResource(&t.texture, None) };
            k.draw(l, &t);
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )],
            );
            k.copy_out(l, &t, &back);
        });
        k.run(&[list]);
        let px = texels(&k, &back);
        assert!(
            px.iter().all(|&p| p == drawn),
            "round {round}: a whole draw over a discard left {:#x}",
            px[0]
        );
    }
}

/// A pass on one texture, then draws on a second with a transition of the
/// first out of render target among them, a dispatch reading the first and
/// more draws on the second: the dispatch reads what the first pass drew
/// and the second holds its draws (`MANGROVE_D3D12_DISPATCHES_AHEAD=2`
/// encodes the dispatch ahead of the second pass, past that transition).
#[test]
fn a_dispatch_past_a_transition_of_another_texture_reads_what_its_pass_drew() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let (t1, t2) = (
            k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET),
            k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET),
        );
        // SAFETY: an open list; the textures' views.
        k.run(&[k.list(|l| unsafe {
            l.ClearRenderTargetView(t1.rtv, &BLUE, None);
            l.ClearRenderTargetView(t2.rtv, &BLUE, None);
        })]);
        let got = k.buffer(
            TEXELS,
            0,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let back = k.buffer(
            64 * SIZE,
            0,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let list = k.list(|l| {
            k.draw(l, &t2);
            k.draw_columns(l, &t1, SIZE / 2);
            barrier(
                l,
                &[transition(
                    &t2.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )],
            );
            k.read(l, &t2, &got, 0);
            k.draw(l, &t1);
            barrier(
                l,
                &[transition(
                    &t1.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )],
            );
            k.copy_out(l, &t1, &back);
        });
        k.run(&[list]);
        let drawn = texels(&k, &back);
        let blue = 0xffff_0000u32;
        assert!(
            drawn.iter().all(|&p| p == drawn[0] && p != blue),
            "round {round}: the second texture holds {:#x}",
            drawn[0]
        );
        let read = k.words(&got, TEXELS);
        let wrong = read.iter().filter(|&&p| p != drawn[0]).count();
        assert_eq!(
            wrong, 0,
            "round {round}: {wrong} of {TEXELS} texels read not what the first pass drew (first {:#x})",
            read[0]
        );
    }
}

/// Three textures of one size cleared to three colours, then copied out
/// (a copy makes the kept clears passes; `MANGROVE_D3D12_CLEARS_AHEAD=2`
/// makes them one pass): each holds its own colour.
#[test]
fn clears_of_several_textures_made_one_pass_keep_their_colours() {
    let Some(k) = kit() else { return };
    let colours = [
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0],
    ];
    let want = [0xffff_0000u32, 0xff00_ff00, 0xff00_00ff];
    for round in 0..3 {
        let ts: Vec<Texture> = (0..3)
            .map(|_| k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET))
            .collect();
        let backs: Vec<ID3D12Resource> = (0..3)
            .map(|_| {
                k.buffer(
                    64 * SIZE,
                    0,
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )
            })
            .collect();
        let list = k.list(|l| {
            for (t, c) in ts.iter().zip(&colours) {
                // SAFETY: an open list; the texture's view.
                unsafe { l.ClearRenderTargetView(t.rtv, c, None) };
            }
            for t in &ts {
                barrier(
                    l,
                    &[transition(
                        &t.texture,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )],
                );
            }
            for (t, b) in ts.iter().zip(&backs) {
                k.copy_out(l, t, b);
            }
        });
        k.run(&[list]);
        for (i, b) in backs.iter().enumerate() {
            let px = texels(&k, b);
            assert!(
                px.iter().all(|&p| p == want[i]),
                "round {round}: texture {i} holds {:#x}, not {:#x}",
                px[0],
                want[i]
            );
        }
    }
}

/// A buffer copy between a texture's clear and the copy of the texture out
/// (`MANGROVE_D3D12_CLEARS_RUNS=1` leaves the clear kept across the buffer
/// copy, which touches neither): the texture holds its colour and the
/// buffers their words, with the switch off, on and in `check`.
#[test]
fn a_buffer_copy_between_a_clear_and_its_readback_leaves_both_exact() {
    let Some(k) = kit() else { return };
    let want = 0xff00_00ffu32;
    for round in 0..3 {
        let t = k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET);
        let from = k.buffer(
            64,
            0x1234_5678,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let to = k.buffer(
            64,
            0,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let back = k.buffer(
            64 * SIZE,
            0,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let list = k.list(|l| {
            // SAFETY: an open list; resources that outlive its run.
            unsafe {
                l.ClearRenderTargetView(t.rtv, &[1.0, 0.0, 0.0, 1.0], None);
                l.CopyBufferRegion(&to, 0, &from, 0, 256);
            }
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )],
            );
            k.copy_out(l, &t, &back);
        });
        k.run(&[list]);
        assert!(
            k.words(&to, 64).iter().all(|&w| w == 0x1234_5678),
            "round {round}: the buffer copy"
        );
        let px = texels(&k, &back);
        assert!(
            px.iter().all(|&p| p == want),
            "round {round}: the texture holds {:#x}, not {want:#x}",
            px[0]
        );
    }
}

/// A dispatch between a texture's clear and its readback, which writes a
/// buffer of its own through a root view and reaches no texture
/// (`MANGROVE_D3D12_CLEARS_RUNS=1` leaves the clear kept across it): the
/// texture holds its colour and the buffer what the dispatch wrote.
#[test]
fn a_dispatch_beside_a_kept_clear_leaves_both_exact() {
    let Some(k) = kit() else { return };
    let n = TEXELS * 16;
    for round in 0..3 {
        let t = k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET);
        let got = k.buffer(n, 0, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
        let back = k.buffer(
            64 * SIZE,
            0,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let list = k.list(|l| {
            // SAFETY: an open list; the texture's view.
            unsafe { l.ClearRenderTargetView(t.rtv, &[1.0, 0.0, 0.0, 1.0], None) };
            k.slow(l, &got);
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )],
            );
            k.copy_out(l, &t, &back);
        });
        k.run(&[list]);
        let px = texels(&k, &back);
        assert!(
            px.iter().all(|&p| p == 0xff00_00ff),
            "round {round}: the texture holds {:#x}",
            px[0]
        );
        let w = k.words(&got, n);
        let wrong = w
            .iter()
            .enumerate()
            .filter(|&(i, &v)| v != 1 + i as u32)
            .count();
        assert_eq!(
            wrong, 0,
            "round {round}: {wrong} words of the dispatch differ"
        );
    }
}

/// A dispatch that reads the texture through a descriptor table sees the
/// clear made before it, with the switch on as off: the clear is not left
/// kept across a dispatch that reaches it.
#[test]
fn a_dispatch_that_reads_a_kept_clear_sees_it() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let t = k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET);
        let got = k.buffer(
            TEXELS,
            0,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        let list = k.list(|l| {
            // SAFETY: an open list; the texture's view.
            unsafe { l.ClearRenderTargetView(t.rtv, &BLUE, None) };
            barrier(
                l,
                &[transition(
                    &t.texture,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )],
            );
            k.read(l, &t, &got, 0);
        });
        k.run(&[list]);
        let read = k.words(&got, TEXELS);
        let wrong = read.iter().filter(|&&p| p != 0xffff_0000).count();
        assert_eq!(
            wrong, 0,
            "round {round}: {wrong} of {TEXELS} texels read not the clear (first {:#x})",
            read[0]
        );
    }
}

/// An unordered-access barrier of `r`.
fn uav_barrier(r: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: a borrowed pointer the barrier does not release.
                pResource: unsafe { std::mem::transmute_copy(r) },
            }),
        },
    }
}

/// Draws into a texture; an unordered-access barrier of a buffer `x` no
/// descriptor names; a dispatch writing another buffer `y` (a root view);
/// more draws. `MANGROVE_D3D12_DISPATCHES_AHEAD=3` encodes the dispatch
/// ahead of the pass, past that barrier: the texture holds the draws' colour
/// and `y` what the dispatch's constants say, as without the switch. With
/// `into_x` the dispatch writes `x` itself (the barrier's buffer): it stays
/// where it stood, and `x` holds its words.
#[test]
fn a_dispatch_past_a_barrier_of_another_buffer_writes_what_its_state_says() {
    let Some(k) = kit() else { return };
    let level3 = std::env::var("MANGROVE_D3D12_DISPATCHES_AHEAD").is_ok_and(|v| v == "3");
    for into_x in [false, true] {
        let mut total = 0;
        for round in 0..3 {
            let t = k.texture(D3D12_RESOURCE_STATE_RENDER_TARGET);
            let n = TEXELS * 16;
            let (x, y) = (
                k.buffer(
                    n,
                    0,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
                k.buffer(
                    n,
                    0,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                ),
            );
            let back = k.buffer(
                64 * SIZE,
                0,
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let value = 0x5000_0000 + round;
            let target = if into_x { &x } else { &y };
            let scratch = k.buffer(
                TEXELS * 16,
                0,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
            );
            // The clear in a list of its own, and a dispatch first in this
            // one: no pass is open where the draw opens the one the look
            // ahead starts from.
            // SAFETY: an open list; the texture's view.
            k.run(&[k.list(|l| unsafe { l.ClearRenderTargetView(t.rtv, &BLUE, None) })]);
            let before = mangrove_d3d12::test_dispatches_hoisted();
            let list = k.list(|l| {
                k.slow(l, &scratch);
                k.draw(l, &t);
                barrier(l, &[uav_barrier(&x)]);
                // SAFETY: an open list; resources that outlive its run.
                unsafe {
                    l.SetPipelineState(&k.slow);
                    l.SetComputeRootUnorderedAccessView(0, target.GetGPUVirtualAddress());
                    l.SetComputeRoot32BitConstants(1, 4, [1000u32, 0, value, n].as_ptr().cast(), 0);
                    l.Dispatch(n / 64, 1, 1);
                }
                k.draw(l, &t);
                barrier(
                    l,
                    &[transition(
                        &t.texture,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )],
                );
                k.copy_out(l, &t, &back);
            });
            k.run(&[list]);
            let hoisted = mangrove_d3d12::test_dispatches_hoisted() - before;
            // A pass left open by the round before is continued, not opened
            // (the look ahead starts where a draw opens one): count over
            // the rounds.
            total += hoisted;
            if level3 && into_x {
                assert_eq!(hoisted, 0, "hoisted past a barrier of its own buffer");
            }
            let drawn = texels(&k, &back);
            let blue = 0xffff_0000u32;
            assert!(
                drawn.iter().all(|&p| p == drawn[0] && p != blue),
                "round {round}: the draws left {:#x}",
                drawn[0]
            );
            let w = k.words(target, n);
            let wrong = (0..n).filter(|&i| w[i as usize] != value + i).count();
            assert_eq!(
                wrong, 0,
                "round {round} (into_x {into_x}): {wrong} of {n} words not the dispatch's"
            );
        }
        if level3 && !into_x {
            assert!(total > 0, "no dispatch was encoded ahead of its pass");
        }
    }
}
