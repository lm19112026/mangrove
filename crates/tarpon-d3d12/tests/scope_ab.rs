//! `TARPON_D3D12_INDIRECT_SCOPE` and `TARPON_D3D12_BARRIER_SCOPE` toggled per frame (`TARPON_AB`, here flipped
//! with `TarponAbSetPhase` between cases, as the game's phases do): what they leave out, what they keep.
//!
//! Needs the Metal route's Wine with `TARPON_D3D12_DISPATCH_BARRIERS=d3d12 TARPON_D3D12_INDIRECT_ENCODERS=0`
//! (as `tools/macos/tarpon.sh` sets them for the game); skips the barrier counts otherwise.
//!
//! Cases, each run with the switch off and on, the result identical (the marks the dispatches counted):
//! 1. a producer dispatch writes the records, the title's UAV barrier, the indirect dispatch: the barrier stays.
//! 2. the same behind a transition UAV -> INDIRECT_ARGUMENT: stays.
//! 3. a count buffer: a kernel of ours rewrites the records (`count_records`): its barrier stays (cause "ours").
//! 4. negative: nothing between the producer and the indirect dispatch: off 1 barrier (the indirect dispatch's
//!    own), on 0 and counted as left out. A title that relied on a console pipeline sync only would lose its
//!    order here; that is why the switch's exactness is decided against the title's own barriers (see the report).
//! 5. `BARRIER_SCOPE`: a transition out of a state no dispatch wrote (copy destination to indirect argument)
//!    puts a barrier before the dispatch with the switch off and none with it on, counted.
//!
//! With the Metal route's Wine: `tools/macos/test-wine.sh -p tarpon-d3d12 --test scope_ab`.

#![cfg(windows)]

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

/// Our device, or `None` where Metal is not reachable.
fn device() -> Option<ID3D12Device> {
    let mut out = std::ptr::null_mut();
    // SAFETY: our own D3D12CreateDevice with a valid out-pointer.
    let hr = unsafe {
        tarpon_d3d12::D3D12CreateDevice(
            std::ptr::null_mut(),
            D3D_FEATURE_LEVEL_12_0,
            &ID3D12Device::IID,
            &mut out,
        )
    };
    // SAFETY: on success `out` is an ID3D12Device we own.
    (hr.is_ok() && !out.is_null()).then(|| unsafe { ID3D12Device::from_raw(out) })
}

/// A default-heap buffer of `len` bytes that shaders may write.
fn buffer(device: &ID3D12Device, len: u64) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain D3D12 calls with descriptions that outlive them.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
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
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .expect("a buffer");
    }
    r.expect("a buffer")
}

/// The buffer's first `n` words (our buffers are shared memory, mappable).
fn words(r: &ID3D12Resource, n: usize) -> Vec<u32> {
    let mut p = std::ptr::null_mut();
    // SAFETY: a mapped buffer of at least `n` words.
    unsafe {
        r.Map(0, None, Some(&mut p)).expect("mapped");
        std::slice::from_raw_parts(p.cast::<u32>(), n).to_vec()
    }
}

fn fill(r: &ID3D12Resource, values: &[u32]) {
    let mut p = std::ptr::null_mut();
    // SAFETY: a mapped buffer of at least `values.len()` words.
    unsafe {
        r.Map(0, None, Some(&mut p)).expect("mapped");
        std::ptr::copy_nonoverlapping(values.as_ptr(), p.cast::<u32>(), values.len());
    }
}

/// `source`'s `main` compiled for `cs_5_1`, as Tarpon compiles its passes.
fn compile(source: &str) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("indirect"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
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

fn root_uav(register: u32) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// A compute pipeline of `source` with a root signature of `params`.
fn pipeline(
    device: &ID3D12Device,
    source: &str,
    params: &[D3D12_ROOT_PARAMETER1],
) -> (ID3D12RootSignature, ID3D12PipelineState) {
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
    let code = compile(source);
    // SAFETY: plain D3D12 calls; the descriptions and blobs outlive them.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        tarpon_d3d12::D3D12SerializeVersionedRootSignature(&desc, &mut blob, std::ptr::null_mut())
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
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline");
        (root, pso)
    }
}

/// One list at a time, so that [`run`]'s counts are its list's.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Records what `record` puts in a fresh compute list after binding
/// `root` and `pso`, runs it and waits for it. The memory barriers our
/// D3D12 put between its dispatches, by cause
/// (`tarpon_d3d12::dispatch_barriers_by_cause`).
fn run(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    pso: &ID3D12PipelineState,
    record: impl FnOnce(&ID3D12GraphicsCommandList),
) -> [u64; 7] {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let before = tarpon_d3d12::dispatch_barriers_by_cause();
    // SAFETY: plain D3D12 calls on objects that outlive them.
    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("a queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)
            .expect("a list");
        list.SetComputeRootSignature(root);
        list.SetPipelineState(pso);
        record(&list);
        list.Close().expect("closed");
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        queue.Signal(&fence, 1).expect("signalled");
        // No event: waits until the work is done.
        fence
            .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
            .expect("waited");
        assert_eq!(fence.GetCompletedValue(), 1, "the work is done");
    }
    let after = tarpon_d3d12::dispatch_barriers_by_cause();
    std::array::from_fn(|i| after[i] - before[i])
}

const COUNTER: &str = r#"
RWStructuredBuffer<uint> marks : register(u0);
[numthreads(1, 1, 1)]
void main() {
    InterlockedAdd(marks[0], 1);
}
"#;

/// Writes `record` (three words) at the start of the buffer at u1.
const WRITER: &str = r#"
RWByteAddressBuffer target : register(u1);
[numthreads(1, 1, 1)]
void main() {
    target.Store3(0, uint3(3, 1, 1));
    target.Store(12, 1);
}
"#;

fn signature(device: &ID3D12Device) -> ID3D12CommandSignature {
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        ..Default::default()
    };
    let mut s: Option<ID3D12CommandSignature> = None;
    // SAFETY: a plain D3D12 call; the description outlives it.
    unsafe {
        device
            .CreateCommandSignature(
                &D3D12_COMMAND_SIGNATURE_DESC {
                    ByteStride: 12,
                    NumArgumentDescs: 1,
                    pArgumentDescs: &argument,
                    NodeMask: 0,
                },
                None::<&ID3D12RootSignature>,
                &mut s,
            )
            .expect("a command signature");
    }
    s.expect("a command signature")
}


const OURS: usize = 0;
const BARRIER: usize = 1;
const INDIRECT: usize = 3;
const SCOPE_BITS: u32 = 0b11;

fn phase(indirect: bool, barrier: bool) {
    tarpon_d3d12::TarponAbSetPhase(u32::from(indirect) | (u32::from(barrier) << 1));
}

fn env(k: &str) -> String {
    std::env::var(k).unwrap_or_default()
}

fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed copy of the interface pointer, never released, of a resource that outlives the list.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

#[test]
fn the_scope_switches_toggle_per_frame_and_keep_every_barrier_a_dispatch_needs() {
    // SAFETY: set before anything of d3d12 reads them, in this test's own process (its only test).
    unsafe {
        std::env::set_var("TARPON_AB", "TARPON_D3D12_INDIRECT_SCOPE,TARPON_D3D12_BARRIER_SCOPE");
    }
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let shared = env("TARPON_D3D12_DISPATCH_BARRIERS") == "d3d12"
        && env("TARPON_D3D12_INDIRECT_ENCODERS") == "0"
        && !matches!(env("TARPON_D3D12_ENCODER_ORDER").as_str(), "d3d12" | "none")
        && env("TARPON_D3D12_INDIRECT") != "cpu"
        && env("TARPON_D3D12_SYNC") != "1";
    let (root, counter) = pipeline(&device, COUNTER, &[root_uav(0), root_uav(1)]);
    let (_, writer) = pipeline(&device, WRITER, &[root_uav(0), root_uav(1)]);
    let (marks, args, counts) = (buffer(&device, 256), buffer(&device, 256), buffer(&device, 256));
    let sig = signature(&device);
    let uav = D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() };
    let skipped = || tarpon_d3d12::scope_skipped();
    let _ = SCOPE_BITS;

    for round in 0..6u32 {
        for (on, label) in [(false, "off"), (true, "on")] {
            // Alternate the order so a flip is made both ways, every frame.
            let on = if round % 2 == 0 { on } else { !on };
            phase(on, on);
            let label = if on { "on" } else { label };
            let _ = label;

            // 1. UAV barrier between producer and indirect dispatch.
            fill(&marks, &[0]);
            fill(&args, &[2, 1, 1, 0]);
            // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
            let b = run(&device, &root, &writer, |l| unsafe {
                l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                l.ResourceBarrier(std::slice::from_ref(&uav));
                l.SetPipelineState(&counter);
                l.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            });
            assert_eq!(words(&marks, 1)[0], 3, "round {round} on={on}: the writer's record of three groups ran");
            if shared {
                assert_eq!(b[BARRIER], 1, "round {round} on={on}: the title's barrier stays ({b:?})");
                assert_eq!(b.iter().sum::<u64>(), 1, "{b:?}");
            }

            // 2. Behind a transition UAV -> INDIRECT_ARGUMENT.
            fill(&marks, &[0]);
            fill(&args, &[2, 1, 1, 0]);
            let t = transition(&args, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
            let b = run(&device, &root, &writer, |l| unsafe {
                l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                l.ResourceBarrier(std::slice::from_ref(&t));
                l.SetPipelineState(&counter);
                l.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            });
            assert_eq!(words(&marks, 1)[0], 3, "round {round} on={on}: behind a transition");
            if shared {
                assert_eq!(b.iter().sum::<u64>(), 1, "round {round} on={on}: one barrier, the title's ({b:?})");
            }

            // 3. A count buffer: a kernel of ours rewrites the records; the barrier before the dispatch behind it stays.
            fill(&marks, &[0]);
            fill(&args, &[9, 9, 9, 0]);
            fill(&counts, &[1]);
            // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
            let b = run(&device, &root, &writer, |l| unsafe {
                l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                l.ResourceBarrier(std::slice::from_ref(&uav));
                l.SetPipelineState(&counter);
                l.ExecuteIndirect(&sig, 1, &args, 0, Some(&args), 12);
            });
            assert_eq!(words(&marks, 1)[0], 3, "round {round} on={on}: counted records a kernel of ours copied");
            if shared {
                assert!(b[OURS] + b[BARRIER] >= 1, "round {round} on={on}: a barrier stands before the dispatch behind our kernel ({b:?})");
            }

            // 4. Negative: nothing between producer and indirect dispatch (the title would rely on something else).
            fill(&marks, &[0]);
            fill(&args, &[2, 1, 1, 0]);
            let before = skipped();
            // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
            let b = run(&device, &root, &counter, |l| unsafe {
                l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                l.SetPipelineState(&counter);
                l.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            });
            let left_out = skipped().0 - before.0;
            assert_eq!(words(&marks, 1)[0], 3, "round {round} on={on}: nothing between (the counter wrote no record)");
            if shared {
                assert_eq!(b[INDIRECT], u64::from(!on), "round {round} on={on}: the indirect dispatch's own barrier only with the switch off ({b:?})");
                assert_eq!(left_out, u64::from(on), "round {round} on={on}: counted as left out only with the switch on");
            }

            // 5. BARRIER_SCOPE: a transition out of a state no dispatch wrote.
            fill(&marks, &[0]);
            fill(&args, &[2, 1, 1, 0]);
            let t = transition(&args, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            let before = skipped();
            // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
            let b = run(&device, &root, &counter, |l| unsafe {
                l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                l.ResourceBarrier(std::slice::from_ref(&t));
                l.SetPipelineState(&counter);
                l.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            });
            let left_out = skipped().1 - before.1;
            assert_eq!(words(&marks, 1)[0], 3, "round {round} on={on}: behind a copy-destination transition");
            if shared {
                assert_eq!(left_out, u64::from(on), "round {round} on={on}: the transition's barrier is left out only with BARRIER_SCOPE ({b:?})");
            }
        }
    }
    phase(false, false);
}
