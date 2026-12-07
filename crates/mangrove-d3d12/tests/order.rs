//! The order of GPU work across encoders (`order.rs`): what a piece of work
//! wrote is there for the work after a barrier that reads it, whichever
//! encoders they land in and whether those run side by side
//! (`MANGROVE_D3D12_ENCODER_ORDER=d3d12`) or one after another (the
//! default). Each producer is slow (a long loop per thread) and each
//! reader quick, so a reader that does not wait sees the old contents.
//! `MANGROVE_D3D12_ENCODER_ORDER=none` (no fences at all) makes them fail,
//! which shows that they catch work out of order.
//!
//! Besides, `bench_small_work` (ignored; run it by name) times many small
//! dispatches, copies and passes, as GTA's frames have them: GPU time per
//! submission and the wall clock from `ExecuteCommandLists` to its fence.
//!
//! With the Metal route's Wine, once per switch set:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test order -- --test-threads=1`
//! (`-- --ignored bench_small_work --nocapture` for the bench). Skipped
//! where winemetal is not installed.

#![cfg(windows)]

use std::time::{Duration, Instant};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{
    D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, ID3DBlob,
};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

/// Our device, or `None` where Metal is not reachable.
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
            s!("order"),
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
        let text = errors.map(|b| {
            // SAFETY: the blob's own bytes.
            unsafe {
                String::from_utf8_lossy(std::slice::from_raw_parts(
                    b.GetBufferPointer().cast::<u8>(),
                    b.GetBufferSize(),
                ))
                .into_owned()
            }
        });
        panic!("{e}: {text:?}");
    }
    code.expect("bytecode")
}

/// Words a producer writes and a reader copies.
const N: u32 = 64 * 1024;
/// What the producer writes at `i`: `VALUE + i`.
const VALUE: u32 = 0x5000_0000;
/// The producer's loop per thread: a few milliseconds of GPU time.
const ITERATIONS: u32 = 60_000;

/// Writes `value + i` at `i` of u0 after `iterations` steps of a hash that
/// the compiler cannot drop (`zero` is 0 at run time).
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

/// Copies u1's first `n` words to u0.
const COPY: &str = r#"
RWByteAddressBuffer dst : register(u0);
RWStructuredBuffer<uint> src : register(u1);
cbuffer Args : register(b0) { uint iterations; uint zero; uint value; uint n; };
[numthreads(64, 1, 1)]
void main(uint i : SV_DispatchThreadID) {
    if (i < n) { dst.Store(i * 4, src[i]); }
}
"#;

/// One thread group's 64 words of u0 set to `value + i` (a tiny dispatch).
const TINY: &str = r#"
RWByteAddressBuffer dst : register(u0);
cbuffer Args : register(b0) { uint iterations; uint zero; uint value; uint n; };
[numthreads(64, 1, 1)]
void main(uint i : SV_GroupIndex) {
    dst.Store(((value & 1023u) * 64u + i) * 4, value + i);
}
"#;

const VS: &str = r#"
float4 main(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
"#;

/// Orange where u1's first word holds `VALUE`, else black (u1: a pixel
/// shader's UAVs come after its render targets for HLSL compilers that
/// still say so, such as Wine's).
const PS: &str = r#"
RWStructuredBuffer<uint> src : register(u1);
float4 main() : SV_Target {
    return src[0] == 0x50000000u ? float4(1, 0.5, 0, 1) : float4(0, 0, 0, 1);
}
"#;

const SIZE: u32 = 16;
const CLEAR: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const ORANGE: u32 = 0xff00_80ff;

fn rgba8(c: [f32; 4]) -> u32 {
    c.iter()
        .enumerate()
        .map(|(i, v)| ((v * 255.0).round() as u32) << (8 * i))
        .sum()
}

/// What every test here works with.
struct Kit {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: std::cell::Cell<u64>,
    root: ID3D12RootSignature,
    slow: ID3D12PipelineState,
    copy: ID3D12PipelineState,
    tiny: ID3D12PipelineState,
    draw: ID3D12PipelineState,
}

fn kit() -> Option<Kit> {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return None;
    };
    let uav = |register: u32| D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        uav(0),
        uav(1),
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
    ];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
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
        let (slow, copy, tiny) = (compute(SLOW), compute(COPY), compute(TINY));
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
        pso.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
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
            copy,
            tiny,
            draw,
        })
    }
}

/// A transition or UAV barrier of `r` (UAV of all where `None`).
fn transition(
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    // SAFETY: a borrowed interface pointer, never released through the
    // barrier (it is in a `ManuallyDrop`).
    let resource = unsafe { std::mem::transmute_copy(r) };
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: resource,
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

impl Kit {
    /// A default-heap buffer of `words` words that shaders may write,
    /// filled with `fill`.
    fn buffer(&self, words: u32, fill: u32) -> ID3D12Resource {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain D3D12 calls with descriptions that outlive them; our
        // buffers are shared memory, mappable.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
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
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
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

    /// A closed direct list of what `record` puts in it after binding the
    /// root signature for compute and graphics.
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

    /// Runs `lists` in one `ExecuteCommandLists` and waits for them; the
    /// wall clock from the call to the fence.
    fn run(&self, lists: &[ID3D12CommandList]) -> Duration {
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
        began.elapsed()
    }
}

/// Records a dispatch of `pso` over `groups` groups of 64, writing u0 =
/// `dst`, reading u1 = `src`.
fn dispatch(
    l: &ID3D12GraphicsCommandList,
    pso: &ID3D12PipelineState,
    dst: &ID3D12Resource,
    src: &ID3D12Resource,
    args: [u32; 4],
    groups: u32,
) {
    // SAFETY: an open list; resources that outlive its run.
    unsafe {
        l.SetPipelineState(pso);
        l.SetComputeRootUnorderedAccessView(0, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(1, src.GetGPUVirtualAddress());
        l.SetComputeRoot32BitConstants(2, 4, args.as_ptr().cast(), 0);
        l.Dispatch(groups, 1, 1);
    }
}

/// The slow producer: `VALUE + i` into `dst`'s first `N` words.
fn produce(k: &Kit, l: &ID3D12GraphicsCommandList, dst: &ID3D12Resource) {
    dispatch(l, &k.slow, dst, dst, [ITERATIONS, 0, VALUE, N], N / 64);
}

/// The quick reader: `src`'s first `N` words into `dst`.
fn read(k: &Kit, l: &ID3D12GraphicsCommandList, dst: &ID3D12Resource, src: &ID3D12Resource) {
    dispatch(l, &k.copy, dst, src, [0, 0, 0, N], N / 64);
}

fn copy(l: &ID3D12GraphicsCommandList, dst: &ID3D12Resource, src: &ID3D12Resource, words: u32) {
    // SAFETY: an open list; buffers of at least `words` words.
    unsafe { l.CopyBufferRegion(dst, 0, src, 0, u64::from(words) * 4) };
}

fn barrier(l: &ID3D12GraphicsCommandList, b: &[D3D12_RESOURCE_BARRIER]) {
    // SAFETY: an open list; barriers of live resources.
    unsafe { l.ResourceBarrier(b) };
}

/// Fails where `got`'s first `N` words are not what the producer wrote.
fn produced(k: &Kit, got: &ID3D12Resource, what: &str) {
    let w = k.words(got, N);
    let wrong = (0..N).filter(|&i| w[i as usize] != VALUE + i).count();
    let first = (0..N).find(|&i| w[i as usize] != VALUE + i);
    assert_eq!(
        wrong,
        0,
        "{what}: {wrong} of {N} words not what the producer wrote, the first at {first:?}: {:#x}",
        first.map_or(0, |i| w[i as usize])
    );
}

/// A dispatch after a barrier reads what a dispatch before it wrote, with
/// an unrelated copy between them (a blit encoder: the reader is in a
/// compute encoder of its own, behind both).
#[test]
fn a_dispatch_after_a_barrier_reads_what_one_in_another_encoder_wrote() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let (x, y) = (k.buffer(N, 0), k.buffer(N, 0));
        let (s, z) = (k.buffer(1024, 7), k.buffer(1024, 0));
        let list = k.list(|l| {
            produce(&k, l, &x);
            copy(l, &z, &s, 1024);
            barrier(l, &[uav_barrier()]);
            read(&k, l, &y, &x);
        });
        k.run(&[list]);
        produced(&k, &y, &format!("round {round}"));
        assert_eq!(k.words(&z, 1024), vec![7; 1024], "round {round}: the copy");
    }
}

/// Two dispatches either side of a UAV barrier, in one compute encoder.
#[test]
fn dispatches_either_side_of_a_uav_barrier_are_ordered() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let (x, y) = (k.buffer(N, 0), k.buffer(N, 0));
        let list = k.list(|l| {
            produce(&k, l, &x);
            barrier(l, &[uav_barrier()]);
            read(&k, l, &y, &x);
        });
        k.run(&[list]);
        produced(&k, &y, &format!("round {round}"));
    }
}

/// `MANGROVE_EXACT_BARRIERS=1`: a list's UAV barrier stands before the
/// dispatch that reads what an earlier dispatch wrote — their sets overlap
/// — and before no other, where the later dispatch reads a buffer no
/// dispatch since the last memory barrier wrote or read. With the switch
/// off, both stand behind the list's barrier, as today. The causes count
/// them (`mangrove_d3d12::dispatch_barriers_by_cause`): the overlap is
/// always the list's barrier's (cause `Barrier`); the disjoint one goes
/// behind `Every`'s only where every dispatch does. The overlap's picture:
/// the reader sees what the producer wrote either way.
#[test]
fn exact_barriers_stand_only_where_the_dispatch_overlaps_the_writes() {
    let Some(k) = kit() else { return };
    let exact = std::env::var("MANGROVE_EXACT_BARRIERS").is_ok_and(|v| v == "1");
    let every = std::env::var("MANGROVE_D3D12_DISPATCH_BARRIERS").map_or(true, |v| v != "d3d12");
    const BARRIER: usize = 1;
    const EVERY: usize = 6;
    for round in 0..3 {
        let (x, y, v, w) = (
            k.buffer(N, 0),
            k.buffer(N, 0),
            k.buffer(N, 0),
            k.buffer(N, 0),
        );
        let before = mangrove_d3d12::dispatch_barriers_by_cause();
        let list = k.list(|l| {
            produce(&k, l, &x);
            barrier(l, &[uav_barrier()]);
            read(&k, l, &y, &x);
            barrier(l, &[uav_barrier()]);
            read(&k, l, &w, &v);
        });
        k.run(&[list]);
        produced(&k, &y, &format!("round {round}: the overlap"));
        let after = mangrove_d3d12::dispatch_barriers_by_cause();
        let got = (
            after[BARRIER] - before[BARRIER],
            after[EVERY] - before[EVERY],
        );
        let want = if exact { (1, u64::from(every)) } else { (2, 0) };
        assert_eq!(
            got, want,
            "round {round}: exact={exact} every={every}: the barriers between \
             the dispatches, by cause (Barrier, Every)"
        );
    }
}

/// Two dispatches either side of a transition of what the first wrote, out
/// of unordered access, in one compute encoder: ordered as across a UAV
/// barrier (`MANGROVE_D3D12_BARRIER_SCOPE=1` keeps this barrier between
/// them), also with transitions of a buffer neither touches beside it,
/// out of states no shader writes through (those alone order nothing).
#[test]
fn dispatches_either_side_of_a_transition_out_of_unordered_access_are_ordered() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let (x, y, other) = (k.buffer(N, 0), k.buffer(N, 0), k.buffer(N, 0));
        let list = k.list(|l| {
            produce(&k, l, &x);
            barrier(
                l,
                &[transition(
                    &other,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )],
            );
            barrier(
                l,
                &[transition(
                    &x,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )],
            );
            barrier(
                l,
                &[transition(
                    &other,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )],
            );
            read(&k, l, &y, &x);
        });
        k.run(&[list]);
        produced(&k, &y, &format!("round {round}"));
    }
}

/// A copy after a barrier reads what a dispatch wrote; a dispatch after
/// the next barrier reads what the copy wrote.
#[test]
fn copies_and_dispatches_across_barriers_read_what_the_one_before_wrote() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let (x, y, z) = (k.buffer(N, 0), k.buffer(N, 0), k.buffer(N, 0));
        let list = k.list(|l| {
            produce(&k, l, &x);
            barrier(
                l,
                &[transition(
                    &x,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )],
            );
            copy(l, &y, &x, N);
            barrier(
                l,
                &[transition(
                    &y,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )],
            );
            read(&k, l, &z, &y);
        });
        k.run(&[list]);
        produced(&k, &y, &format!("round {round}: the copy"));
        produced(
            &k,
            &z,
            &format!("round {round}: the dispatch after the copy"),
        );
    }
}

/// Copies in a row, each reading what the one before wrote: with barriers
/// between them, and without (ours keeps them apart all the same).
#[test]
fn copies_in_a_row_read_what_the_copy_before_wrote() {
    let Some(k) = kit() else { return };
    for with_barriers in [true, false] {
        let (x, a, b, c) = (
            k.buffer(N, 0),
            k.buffer(N, 0),
            k.buffer(N, 0),
            k.buffer(N, 0),
        );
        let list = k.list(|l| {
            produce(&k, l, &x);
            barrier(l, &[uav_barrier()]);
            copy(l, &a, &x, N);
            if with_barriers {
                barrier(l, &[uav_barrier()]);
            }
            copy(l, &b, &a, N);
            if with_barriers {
                barrier(l, &[uav_barrier()]);
            }
            copy(l, &c, &b, N);
        });
        k.run(&[list]);
        produced(
            &k,
            &c,
            &format!("barriers between the copies: {with_barriers}"),
        );
    }
}

/// Copies into separate halves of one buffer (which may share a blit
/// encoder where copies are told apart by the bytes they touch,
/// `MANGROVE_D3D12_COPY_ENCODERS=regions`), then a copy of the first half
/// and one of a range across both: each reads what was written before it.
#[test]
fn copies_into_parts_of_a_buffer_are_read_after_them() {
    let Some(k) = kit() else { return };
    let half = u64::from(N / 2) * 4;
    let (x, s, t, y, z) = (
        k.buffer(N, 0),
        k.buffer(N, 0),
        k.buffer(N, 0),
        k.buffer(N, 0),
        k.buffer(N, 0),
    );
    let list = k.list(|l| {
        produce(&k, l, &s);
        produce(&k, l, &t);
        barrier(l, &[uav_barrier()]);
        // SAFETY: an open list; ranges inside the buffers.
        unsafe {
            l.CopyBufferRegion(&x, 0, &s, 0, half);
            l.CopyBufferRegion(&x, half, &t, half, half);
            l.CopyBufferRegion(&y, 0, &x, 0, half);
            l.CopyBufferRegion(&z, half / 2, &x, half / 2, half);
        }
    });
    k.run(&[list]);
    produced(&k, &x, "both halves");
    let (yw, zw) = (k.words(&y, N), k.words(&z, N));
    let q = (N / 4) as usize;
    let wrong_y = (0..N / 2).filter(|&i| yw[i as usize] != VALUE + i).count();
    let wrong_z = (N / 4..3 * N / 4)
        .filter(|&i| zw[i as usize] != VALUE + i)
        .count();
    assert_eq!(
        wrong_y, 0,
        "the copy of the first half: {wrong_y} words wrong"
    );
    assert_eq!(
        wrong_z, 0,
        "the copy across both halves: {wrong_z} words wrong (from {q})"
    );
}

/// A UAV clear after a dispatch that wrote the buffer, and a dispatch after
/// the clear that reads it: the clear's value, all of it.
#[test]
fn a_uav_clear_lands_between_the_dispatches_around_it() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let (x, y) = (k.buffer(N, 0), k.buffer(N, 0));
        let list = k.list(|l| {
            produce(&k, l, &x);
            barrier(l, &[uav_barrier()]);
            // SAFETY: an open list; the whole buffer (no view).
            unsafe {
                l.ClearUnorderedAccessViewUint(
                    D3D12_GPU_DESCRIPTOR_HANDLE::default(),
                    D3D12_CPU_DESCRIPTOR_HANDLE::default(),
                    &x,
                    &[0x0707_0707; 4],
                    &[],
                );
            }
            barrier(l, &[uav_barrier()]);
            read(&k, l, &y, &x);
        });
        k.run(&[list]);
        let w = k.words(&y, N);
        let wrong = w.iter().filter(|&&v| v != 0x0707_0707).count();
        assert_eq!(
            wrong, 0,
            "round {round}: {wrong} of {N} words not the clear's"
        );
    }
}

/// The next list of one `ExecuteCommandLists`, and the next submission,
/// read what the one before wrote, with no barrier between.
#[test]
fn later_lists_and_submissions_read_what_earlier_ones_wrote() {
    let Some(k) = kit() else { return };
    let (x, y) = (k.buffer(N, 0), k.buffer(N, 0));
    let first = k.list(|l| produce(&k, l, &x));
    let second = k.list(|l| read(&k, l, &y, &x));
    k.run(&[first, second]);
    produced(&k, &y, "the second list");
    let (x2, y2) = (k.buffer(N, 0), k.buffer(N, 0));
    let first = k.list(|l| produce(&k, l, &x2));
    let second = k.list(|l| read(&k, l, &y2, &x2));
    // SAFETY: a closed list on our queue; waited for by `run` after.
    unsafe { k.queue.ExecuteCommandLists(&[Some(first)]) };
    k.run(&[second]);
    produced(&k, &y2, "the next submission");
}

/// A render target of `SIZE` squared, its RTV, and a read-back buffer.
struct Target {
    texture: ID3D12Resource,
    rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    back: ID3D12Resource,
    _heap: ID3D12DescriptorHeap,
}

fn target(k: &Kit) -> Target {
    // SAFETY: plain D3D12 calls with descriptions that outlive them.
    unsafe {
        let mut texture: Option<ID3D12Resource> = None;
        k.device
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
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut texture,
            )
            .expect("a render target");
        let texture = texture.expect("a render target");
        let heap: ID3D12DescriptorHeap = k
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("an RTV heap");
        let rtv = heap.GetCPUDescriptorHandleForHeapStart();
        k.device.CreateRenderTargetView(&texture, None, rtv);
        let mut back: Option<ID3D12Resource> = None;
        k.device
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
                &mut back,
            )
            .expect("a read-back buffer");
        Target {
            texture,
            rtv,
            back: back.expect("a read-back buffer"),
            _heap: heap,
        }
    }
}

impl Target {
    /// Records a full-screen triangle into this target, its pixel shader
    /// reading `src` at u0.
    fn draw(&self, k: &Kit, l: &ID3D12GraphicsCommandList, src: &ID3D12Resource) {
        // SAFETY: an open list; resources that outlive its run.
        unsafe {
            l.SetPipelineState(&k.draw);
            l.SetGraphicsRootUnorderedAccessView(1, src.GetGPUVirtualAddress());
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
                right: SIZE as i32,
                bottom: SIZE as i32,
            }]);
            l.OMSetRenderTargets(1, Some(&self.rtv), false, None);
            l.DrawInstanced(3, 1, 0, 0);
        }
    }

    /// Records the copy of the target into the read-back buffer, behind a
    /// barrier.
    fn read_back(&self, l: &ID3D12GraphicsCommandList) {
        barrier(
            l,
            &[transition(
                &self.texture,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )],
        );
        // SAFETY: an open list; resources that outlive its run.
        unsafe {
            l.CopyTextureRegion(
                &D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&self.back),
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
                    pResource: std::mem::transmute_copy(&self.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        SubresourceIndex: 0,
                    },
                },
                None,
            );
        }
    }

    /// Every pixel, as RGBA8 words.
    fn pixels(&self) -> Vec<u32> {
        let mut p = std::ptr::null_mut();
        // SAFETY: the mapped read-back buffer, `SIZE` rows of 256 bytes.
        unsafe {
            self.back.Map(0, None, Some(&mut p)).expect("mapped");
            (0..SIZE as usize)
                .flat_map(|y| {
                    std::slice::from_raw_parts(
                        p.cast::<u8>().add(y * 256).cast::<u32>(),
                        SIZE as usize,
                    )
                    .to_vec()
                })
                .collect()
        }
    }
}

/// A clear of a target, then a draw into it with no barrier between (D3D12
/// orders work on render targets), whose pixel shader reads what a
/// dispatch before a barrier wrote; then a copy of the target after a
/// barrier: the draw's colour everywhere.
#[test]
fn a_draw_lands_on_its_clear_and_reads_what_a_dispatch_wrote() {
    let Some(k) = kit() else { return };
    for round in 0..3 {
        let t = target(&k);
        let x = k.buffer(N, 0);
        let list = k.list(|l| {
            produce(&k, l, &x);
            barrier(l, &[uav_barrier()]);
            // SAFETY: an open list; the target's view.
            unsafe { l.ClearRenderTargetView(t.rtv, &CLEAR, None) };
            t.draw(&k, l, &x);
            t.read_back(l);
        });
        k.run(&[list]);
        let px = t.pixels();
        let wrong = px.iter().filter(|&&p| p != ORANGE).count();
        assert_eq!(
            wrong,
            0,
            "round {round}: {wrong} pixels not the draw's (first {:#x}; the clear is {:#x})",
            px.iter().find(|&&p| p != ORANGE).copied().unwrap_or(0),
            rgba8(CLEAR)
        );
    }
}

/// GPU time and wall clock of `list` run `runs` times, one submission each:
/// (GPU busy ms, wall ms, command buffers) per run.
fn time(k: &Kit, list: &ID3D12CommandList, runs: u32) -> (f64, f64, f64) {
    k.run(std::slice::from_ref(list));
    // Totals are kept on the completion thread, once a command buffer is
    // done; the fence is reached behind it.
    let before = mangrove_d3d12::timeline::totals();
    let mut wall = Duration::ZERO;
    for _ in 0..runs {
        wall += k.run(std::slice::from_ref(list));
    }
    std::thread::sleep(Duration::from_millis(50));
    let after = mangrove_d3d12::timeline::totals();
    let r = f64::from(runs);
    (
        (after[0] - before[0]) as f64 / 1e6 / r,
        wall.as_secs_f64() * 1e3 / r,
        (after[3] - before[3]) as f64 / r,
    )
}

/// Many small pieces of work as GTA's frames have them; one line each.
#[test]
#[ignore = "a bench: run it by name"]
fn bench_small_work() {
    let Some(k) = kit() else { return };
    let x = k.buffer(1024 * 64, 0);
    let (src, dst) = (k.buffer(1024 * 64, 3), k.buffer(1024 * 64, 0));
    let targets: Vec<Target> = (0..2).map(|_| target(&k)).collect();
    let tiny = |l: &ID3D12GraphicsCommandList, i: u32| {
        dispatch(l, &k.tiny, &x, &x, [0, 0, i, 0], 1);
    };
    let small_copy = |l: &ID3D12GraphicsCommandList, i: u32| {
        // SAFETY: an open list; 256 bytes inside both buffers.
        unsafe {
            l.CopyBufferRegion(
                &dst,
                u64::from(i % 1024) * 256,
                &src,
                u64::from(i % 1024) * 256,
                256,
            )
        };
    };
    let patterns: Vec<(&str, ID3D12CommandList)> = vec![
        (
            "2048 dispatches, a UAV barrier after every 4",
            k.list(|l| {
                for i in 0..2048 {
                    tiny(l, i);
                    if i % 4 == 3 {
                        barrier(l, &[uav_barrier()]);
                    }
                }
            }),
        ),
        (
            "512 x (dispatch, copy, barrier)",
            k.list(|l| {
                for i in 0..512 {
                    tiny(l, i);
                    small_copy(l, i);
                    barrier(l, &[uav_barrier()]);
                }
            }),
        ),
        (
            "512 x (4 dispatches, copy, 4 dispatches, copy), a barrier after each 4",
            k.list(|l| {
                for i in 0..512 {
                    for j in 0..4 {
                        tiny(l, i * 8 + j);
                    }
                    small_copy(l, 2 * i);
                    barrier(l, &[uav_barrier()]);
                    for j in 4..8 {
                        tiny(l, i * 8 + j);
                    }
                    small_copy(l, 2 * i + 1);
                    barrier(l, &[uav_barrier()]);
                }
            }),
        ),
        (
            "1024 copies, a barrier after each",
            k.list(|l| {
                for i in 0..1024 {
                    small_copy(l, i);
                    barrier(l, &[uav_barrier()]);
                }
            }),
        ),
        (
            "256 passes of one draw, a dispatch between each two",
            k.list(|l| {
                for i in 0..256u32 {
                    targets[i as usize % 2].draw(&k, l, &x);
                    tiny(l, i);
                }
            }),
        ),
        (
            "GTA-like: 64 x (pass of 16 draws, 16 dispatches with barriers after 4, 3 copies with barriers)",
            k.list(|l| {
                for i in 0..64u32 {
                    for _ in 0..16 {
                        targets[i as usize % 2].draw(&k, l, &x);
                    }
                    for j in 0..16 {
                        tiny(l, i * 16 + j);
                        if j % 4 == 3 {
                            barrier(l, &[uav_barrier()]);
                        }
                    }
                    for j in 0..3 {
                        small_copy(l, i * 3 + j);
                        barrier(l, &[uav_barrier()]);
                    }
                }
            }),
        ),
    ];
    let order = std::env::var("MANGROVE_D3D12_ENCODER_ORDER").unwrap_or_else(|_| "chain".into());
    let dispatches =
        std::env::var("MANGROVE_D3D12_DISPATCH_BARRIERS").unwrap_or_else(|_| "all".into());
    for (what, list) in &patterns {
        let (gpu, wall, buffers) = time(&k, list, 20);
        println!(
            "bench order={order} dispatch-barriers={dispatches}: {what}: GPU {gpu:.3} ms, wall {wall:.3} ms, \
             {buffers:.1} command buffers a run"
        );
    }
}

/// Two 32-lane halves of one group meeting as `lower::meet` has them: the
/// upper half works, then publishes a group-shared word (an exchange); the
/// lower half polls it (`or` 0) at most 2^20 times, as `MEET_SPINS`. Each
/// group's lower half records its polls at `out[group]`; a half that ran
/// out (the fuse) adds one at `out[GROUPS]`.
const MEET: &str = r#"
RWByteAddressBuffer dst : register(u0);
RWStructuredBuffer<uint> fuses : register(u1);
cbuffer Args : register(b0) { uint iterations; uint zero; uint value; uint n; };
groupshared uint arrived;
[numthreads(64, 1, 1)]
void main(uint gi : SV_GroupIndex, uint3 group : SV_GroupID) {
    if (gi == 0) { arrived = 0; }
    GroupMemoryBarrierWithGroupSync();
    if (gi >= 32) {
        uint h = gi + group.x;
        for (uint k = 0; k < iterations; k++) { h = h * 1664525u + 1013904223u; }
        uint old;
        InterlockedExchange(arrived, 1u | (h & zero), old);
    } else {
        uint polls = 0;
        uint seen = 0;
        [loop] while (polls < 1048576u) {
            InterlockedOr(arrived, 0u, seen);
            if (seen != 0) { break; }
            polls++;
        }
        if (gi == 0) {
            dst.Store(group.x * 4, polls);
            if (seen == 0) { InterlockedAdd(fuses[n], 1u); }
        }
    }
}
"#;

/// Groups of the meet's dispatch.
const MEET_GROUPS: u32 = 16 * 1024;

/// A group of a meet program waits on its other half while slow dispatches
/// fill the GPU beside it (in its encoder with no barrier between, where
/// dispatches overlap, and in encoders around it, where those overlap):
/// no half runs out of polls. Both halves are host waves of one group, so
/// they are on the GPU together; work beside them only takes issue slots.
/// Prints the polls and the time with and without the work beside.
#[test]
fn a_meet_of_halves_is_not_starved_by_work_beside_it() {
    let Some(k) = kit() else { return };
    let code = compile(MEET, s!("cs_5_1"));
    // SAFETY: plain D3D12 calls; the description and blob outlive them.
    let meet: ID3D12PipelineState = unsafe {
        k.device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&k.root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline")
    };
    let fillers: Vec<ID3D12Resource> = (0..6).map(|_| k.buffer(N, 0)).collect();
    let (s, z) = (k.buffer(N, 1), k.buffer(N, 0));
    for (beside, label) in [(false, "alone"), (true, "beside slow work")] {
        let out = k.buffer(MEET_GROUPS + 1, 0);
        let list = k.list(|l| {
            if beside {
                for f in &fillers[..3] {
                    produce(&k, l, f);
                }
                copy(l, &z, &s, N);
            }
            dispatch(
                l,
                &meet,
                &out,
                &out,
                [20_000, 0, 0, MEET_GROUPS],
                MEET_GROUPS,
            );
            if beside {
                for f in &fillers[3..] {
                    produce(&k, l, f);
                }
            }
        });
        let wall = k.run(&[list]);
        let w = k.words(&out, MEET_GROUPS + 1);
        let most = w[..MEET_GROUPS as usize].iter().max().copied().unwrap_or(0);
        let mean = w[..MEET_GROUPS as usize]
            .iter()
            .map(|&p| f64::from(p))
            .sum::<f64>()
            / f64::from(MEET_GROUPS);
        println!(
            "meet {label}: {MEET_GROUPS} groups, polls {mean:.0} on average, at most {most}, \
             {} ran out; {:.1} ms on the wall clock",
            w[MEET_GROUPS as usize],
            wall.as_secs_f64() * 1e3
        );
        assert_eq!(
            w[MEET_GROUPS as usize], 0,
            "{label}: halves ran out of polls"
        );
    }
}

/// Whether dispatches of one encoder overlap but across a barrier
/// (`MANGROVE_D3D12_DISPATCH_BARRIERS=d3d12`): only then is a barrier naming
/// a buffer taken per buffer as the counters say; else a memory barrier
/// before every dispatch stands for everything before it.
fn overlap() -> bool {
    std::env::var("MANGROVE_D3D12_DISPATCH_BARRIERS").is_ok_and(|v| v == "d3d12")
}

/// An unordered-access barrier of `r` alone.
fn uav_barrier_of(r: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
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

/// A barrier naming the buffer a slow producer writes keeps a reader of it
/// behind the producer, also with a dispatch on another buffer between the
/// barrier and the reader (with `MANGROVE_D3D12_NAMED_BARRIERS=1` that one
/// does not wait, the reader does).
#[test]
fn a_barrier_naming_a_buffer_orders_the_dispatches_that_bind_it() {
    let Some(k) = kit() else { return };
    let (before, on) = mangrove_d3d12::test_named_barriers();
    for round in 0..3 {
        let (x, y, z) = (k.buffer(N, 0), k.buffer(N, 0), k.buffer(N, 0));
        let list = k.list(|l| {
            produce(&k, l, &x);
            barrier(l, &[uav_barrier_of(&x)]);
            if round > 0 {
                dispatch(l, &k.tiny, &z, &z, [0, 0, 7, N], 1);
            }
            read(&k, l, &y, &x);
        });
        k.run(&[list]);
        produced(&k, &y, &format!("round {round}"));
    }
    let (after, _) = mangrove_d3d12::test_named_barriers();
    if on && overlap() {
        assert!(
            after[0] >= before[0] + 3,
            "the barriers were taken per buffer: {before:?} {after:?}"
        );
        assert!(
            after[2] >= before[2] + 3,
            "each reader went behind a memory barrier: {before:?} {after:?}"
        );
    }
}

/// Two chains on buffers of their own, each producer and its reader either
/// side of a barrier naming the chain's buffer, the chains interleaved: each
/// reader reads what its producer wrote. With
/// `MANGROVE_D3D12_NAMED_BARRIERS=1` a barrier naming a buffer no dispatch
/// since the last memory barrier bound stands between nothing (the second
/// producer runs beside the first).
#[test]
fn barriers_naming_other_buffers_leave_dispatches_beside_each_other() {
    let Some(k) = kit() else { return };
    let (before, on) = mangrove_d3d12::test_named_barriers();
    for round in 0..3 {
        let (a, b, ya, yb) = (
            k.buffer(N, 0),
            k.buffer(N, 0),
            k.buffer(N, 0),
            k.buffer(N, 0),
        );
        let list = k.list(|l| {
            produce(&k, l, &a);
            // Of the other chain's buffer: nothing bound it yet.
            barrier(l, &[uav_barrier_of(&b)]);
            produce(&k, l, &b);
            barrier(l, &[uav_barrier_of(&a)]);
            read(&k, l, &ya, &a);
            barrier(l, &[uav_barrier_of(&b)]);
            read(&k, l, &yb, &b);
        });
        k.run(&[list]);
        produced(&k, &ya, &format!("round {round}: the first chain"));
        produced(&k, &yb, &format!("round {round}: the second chain"));
    }
    let (after, _) = mangrove_d3d12::test_named_barriers();
    if on && overlap() {
        assert!(
            after[0] >= before[0] + 9,
            "the barriers were taken per buffer: {before:?} {after:?}"
        );
        assert!(
            after[1] >= before[1] + 3,
            "the first of each list stood between nothing: {before:?} {after:?}"
        );
        assert!(
            after[2] >= before[2] + 3,
            "the first reader went behind a memory barrier: {before:?} {after:?}"
        );
    }
}

/// A barrier naming a buffer a descriptor was written over is one of
/// everything, as without `MANGROVE_D3D12_NAMED_BARRIERS`: shaders may reach
/// that buffer through a heap, which names no address at the dispatch. Here
/// the reader of what the slow producer wrote binds only other buffers by
/// address and still goes behind it.
#[test]
fn a_barrier_naming_a_viewed_buffer_is_one_of_everything() {
    let Some(k) = kit() else { return };
    // SAFETY: plain D3D12 calls with descriptions that outlive them.
    let heap: ID3D12DescriptorHeap = unsafe {
        k.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("a view heap")
    };
    for round in 0..3 {
        let (x, y, v) = (k.buffer(N, 0), k.buffer(N, 0), k.buffer(N, 0));
        // SAFETY: a live buffer and a slot of the heap.
        unsafe {
            k.device.CreateUnorderedAccessView(
                &v,
                None,
                Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_TYPELESS,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: 0,
                            NumElements: N,
                            StructureByteStride: 0,
                            CounterOffsetInBytes: 0,
                            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        },
                    },
                }),
                heap.GetCPUDescriptorHandleForHeapStart(),
            );
        }
        let list = k.list(|l| {
            produce(&k, l, &x);
            barrier(l, &[uav_barrier_of(&v)]);
            read(&k, l, &y, &x);
        });
        k.run(&[list]);
        produced(&k, &y, &format!("round {round}"));
    }
}
