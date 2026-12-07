//! ExecuteIndirect of dispatches on our D3D12, whose groups the GPU reads
//! from the records (and with a count buffer, how many records run): from
//! records and counts the CPU wrote, and from ones a dispatch before wrote
//! in the same list. A few groups of one thread each, every one adding one
//! to a counter: nothing that could fault or hang the GPU. Skipped where
//! winemetal is not installed. Run with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test indirect`.
//!
//! `an_indirect_dispatch_waits_for_a_barrier_only_where_one_came` checks the
//! memory barriers between dispatches where indirect dispatches share the
//! encoder: run the file with `MANGROVE_D3D12_DISPATCH_BARRIERS=d3d12
//! MANGROVE_D3D12_INDIRECT_ENCODERS=0`, without and with
//! `MANGROVE_D3D12_INDIRECT_SCOPE=1`.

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

/// `source`'s `main` compiled for `cs_5_1`, as Mangrove compiles its passes.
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
/// (`mangrove_d3d12::dispatch_barriers_by_cause`).
fn run(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    pso: &ID3D12PipelineState,
    record: impl FnOnce(&ID3D12GraphicsCommandList),
) -> [u64; 7] {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let before = mangrove_d3d12::dispatch_barriers_by_cause();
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
    let after = mangrove_d3d12::dispatch_barriers_by_cause();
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

/// The groups that ran of `max` records of two groups each, under the
/// count `count` (none: every record).
fn counted(count: Option<u32>) -> Option<u32> {
    let device = device()?;
    let (root, pso) = pipeline(&device, COUNTER, &[root_uav(0), root_uav(1)]);
    let (marks, args, counts) = (
        buffer(&device, 256),
        buffer(&device, 256),
        buffer(&device, 256),
    );
    fill(&marks, &[0]);
    fill(&args, &[2, 1, 1, 2, 1, 1, 2, 1, 1, 2, 1, 1]);
    fill(&counts, &[count.unwrap_or(0)]);
    let sig = signature(&device);
    run(&device, &root, &pso, |l| {
        // SAFETY: an open list; buffers that outlive the run.
        unsafe {
            l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
            l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
            l.ExecuteIndirect(&sig, 4, &args, 0, count.map(|_| &counts), 0);
        }
    });
    Some(words(&marks, 1)[0])
}

#[test]
fn every_record_runs_without_a_count() {
    if let Some(ran) = counted(None) {
        assert_eq!(ran, 8);
    }
}

/// `MANGROVE_D3D12_ICB=1`: the records run as one indirect command buffer
/// (counted where the switch is on), and the counter the title's pipeline
/// adds to holds the same sum as with a dispatch per record.
#[test]
fn records_run_as_an_indirect_command_buffer_where_the_switch_is_on() {
    let before = mangrove_d3d12::test_icb_runs();
    let Some(ran) = counted(None) else { return };
    assert_eq!(ran, 8);
    let after = mangrove_d3d12::test_icb_runs();
    if std::env::var("MANGROVE_D3D12_ICB").is_ok_and(|v| v == "1") {
        assert_eq!(after.0 - before.0, 1, "one run");
        assert_eq!(after.1 - before.1, 4, "of four records");
    } else {
        assert_eq!(after, before, "no run without the switch");
    }
}

#[test]
fn a_count_stops_the_records() {
    let Some(ran) = counted(Some(3)) else { return };
    assert_eq!(ran, 6);
    assert_eq!(counted(Some(0)), Some(0));
    assert_eq!(
        counted(Some(9)),
        Some(8),
        "a count past the records changes nothing"
    );
}

/// A dispatch writes a record of three groups and a count of one; the
/// ExecuteIndirect after it, in the same list, runs what it wrote.
#[test]
fn records_and_counts_written_before_are_read() {
    let Some(device) = device() else { return };
    let (root, counter) = pipeline(&device, COUNTER, &[root_uav(0), root_uav(1)]);
    let (_, writer) = pipeline(&device, WRITER, &[root_uav(0), root_uav(1)]);
    let (marks, args) = (buffer(&device, 256), buffer(&device, 256));
    fill(&marks, &[0]);
    fill(&args, &[9, 9, 9, 0]);
    let sig = signature(&device);
    for count in [false, true] {
        fill(&marks, &[0]);
        fill(&args, &[9, 9, 9, 0]);
        run(&device, &root, &writer, |l| {
            // SAFETY: an open list; buffers that outlive the run.
            unsafe {
                l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                let barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                };
                l.ResourceBarrier(&[barrier]);
                l.SetPipelineState(&counter);
                // The count, one, follows the record in the same buffer.
                l.ExecuteIndirect(&sig, 1, &args, 0, count.then_some(&args), 12);
            }
        });
        assert_eq!(words(&marks, 1)[0], 3, "count buffer {count}");
    }
}

/// The same with the barrier D3D12 asks for between them in place of one
/// of every unordered access: a transition of the records' buffer out of
/// unordered access into indirect arguments. The buffer has no descriptor
/// over it, so with `MANGROVE_D3D12_NAMED_BARRIERS=1` the barrier stands
/// only before a dispatch that binds it: the ExecuteIndirect does.
#[test]
fn records_written_before_are_read_behind_a_barrier_naming_their_buffer() {
    let Some(device) = device() else { return };
    let (root, counter) = pipeline(&device, COUNTER, &[root_uav(0), root_uav(1)]);
    let (_, writer) = pipeline(&device, WRITER, &[root_uav(0), root_uav(1)]);
    let (marks, args) = (buffer(&device, 256), buffer(&device, 256));
    let sig = signature(&device);
    for round in 0..3 {
        fill(&marks, &[0]);
        fill(&args, &[9, 9, 9, 0]);
        run(&device, &root, &writer, |l| {
            // SAFETY: an open list; buffers that outlive the run.
            unsafe {
                l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                let barrier = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(
                            D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::transmute_copy(&args),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                StateAfter: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                            },
                        ),
                    },
                };
                l.ResourceBarrier(&[barrier]);
                l.SetPipelineState(&counter);
                l.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            }
        });
        assert_eq!(words(&marks, 1)[0], 3, "round {round}");
    }
}

/// Writes the record as [`WRITER`] does, after a long loop on its one
/// thread (its seed and a zero read from u0, so that nothing folds it).
const SLOW_WRITER: &str = r#"
RWStructuredBuffer<uint> marks : register(u0);
RWByteAddressBuffer target : register(u1);
[numthreads(1, 1, 1)]
void main() {
    uint h = marks[1];
    uint zero = marks[2];
    for (uint k = 0; k < 4000000u; k++) { h = h * 1664525u + 1013904223u; }
    target.Store3(0, uint3(3 + (h & zero), 1, 1));
    target.Store(12, 1);
}
"#;

/// An indirect dispatch whose records a slow dispatch writes, behind a
/// barrier naming the records' buffer (an unordered-access barrier of it,
/// then the transition D3D12 asks for), with a dispatch on another buffer
/// between: it runs from the records written, with
/// `MANGROVE_D3D12_NAMED_BARRIERS=1` and `MANGROVE_D3D12_INDIRECT_SCOPE=1` as
/// without.
#[test]
fn an_indirect_dispatch_waits_for_a_barrier_naming_its_records() {
    let Some(device) = device() else { return };
    let (root, counter) = pipeline(&device, COUNTER, &[root_uav(0), root_uav(1)]);
    let (_, writer) = pipeline(&device, SLOW_WRITER, &[root_uav(0), root_uav(1)]);
    let (marks, args, other) = (
        buffer(&device, 256),
        buffer(&device, 256),
        buffer(&device, 256),
    );
    let sig = signature(&device);
    let (before, on) = mangrove_d3d12::test_named_barriers();
    for round in 0..4 {
        fill(&marks, &[0, 12345, 0]);
        fill(&other, &[0]);
        // Stale records: nine groups, where the writer writes three.
        fill(&args, &[9, 1, 1, 0]);
        run(&device, &root, &writer, |l| {
            // SAFETY: an open list; buffers that outlive the run.
            unsafe {
                l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                let uav = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                            pResource: std::mem::transmute_copy(&args),
                        }),
                    },
                };
                let transition = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(
                            D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::transmute_copy(&args),
                                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                StateAfter: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                            },
                        ),
                    },
                };
                l.ResourceBarrier(&[if round % 2 == 0 { uav } else { transition }]);
                l.SetPipelineState(&counter);
                if round >= 2 {
                    // On another buffer: it does not wait, what follows does.
                    l.SetComputeRootUnorderedAccessView(0, other.GetGPUVirtualAddress());
                    l.SetComputeRootUnorderedAccessView(1, other.GetGPUVirtualAddress());
                    l.Dispatch(1, 1, 1);
                    l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                }
                l.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            }
        });
        assert_eq!(
            words(&marks, 1)[0],
            3,
            "round {round}: three groups, as the writer wrote"
        );
    }
    let (after, _) = mangrove_d3d12::test_named_barriers();
    if on {
        assert!(
            after[0] >= before[0] + 4,
            "the barriers were taken per buffer: {before:?} {after:?}"
        );
    }
}

/// The causes in `mangrove_d3d12::dispatch_barriers_by_cause`.
const BARRIER: usize = 1;
const INDIRECT: usize = 3;
const NAMED: usize = 5;

/// An indirect dispatch right behind a dispatch in one list: with nothing
/// between them (records the CPU wrote), behind an unordered-access
/// barrier, and behind a transition of the records' buffer from unordered
/// access to indirect arguments after a dispatch wrote them (as titles
/// order it). Every group runs, and the written record is the one read.
/// Where indirect dispatches share the open compute encoder and dispatches
/// overlap (`MANGROVE_D3D12_INDIRECT_ENCODERS=0`,
/// `MANGROVE_D3D12_DISPATCH_BARRIERS=d3d12`, encoders in a chain), the
/// indirect dispatch goes behind a memory barrier of its own with nothing
/// between only without `MANGROVE_D3D12_INDIRECT_SCOPE=1`; behind either
/// barrier it goes behind that barrier's, with or without the switch.
#[test]
fn an_indirect_dispatch_waits_for_a_barrier_only_where_one_came() {
    let Some(device) = device() else { return };
    let (root, counter) = pipeline(&device, COUNTER, &[root_uav(0), root_uav(1)]);
    let (_, writer) = pipeline(&device, WRITER, &[root_uav(0), root_uav(1)]);
    let (marks, args) = (buffer(&device, 256), buffer(&device, 256));
    let sig = signature(&device);
    let env = |k: &str| std::env::var(k).unwrap_or_default();
    let shared = env("MANGROVE_D3D12_DISPATCH_BARRIERS") == "d3d12"
        && env("MANGROVE_D3D12_INDIRECT_ENCODERS") == "0"
        && !matches!(
            env("MANGROVE_D3D12_ENCODER_ORDER").as_str(),
            "d3d12" | "none"
        )
        && env("MANGROVE_D3D12_INDIRECT") != "cpu"
        && env("MANGROVE_D3D12_SYNC") != "1";
    let scope = env("MANGROVE_D3D12_INDIRECT_SCOPE") == "1";
    // `MANGROVE_D3D12_NAMED_BARRIERS=1`: the transition of the records'
    // buffer orders the dispatch that binds it, as a barrier naming it.
    let named = mangrove_d3d12::test_named_barriers().1;
    let uav = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        ..Default::default()
    };
    // `first` runs one dispatch of one group, then `between` is recorded,
    // then one indirect record of the counter.
    let case = |first: &ID3D12PipelineState, between: Option<D3D12_RESOURCE_BARRIER>| {
        fill(&marks, &[0]);
        fill(&args, &[2, 1, 1, 0]);
        let barriers = run(&device, &root, first, |l| {
            // SAFETY: an open list; buffers that outlive the run; the
            // barrier names a live resource.
            unsafe {
                l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
                l.Dispatch(1, 1, 1);
                if let Some(b) = &between {
                    l.ResourceBarrier(std::slice::from_ref(b));
                }
                l.SetPipelineState(&counter);
                l.ExecuteIndirect(&sig, 1, &args, 0, None, 0);
            }
        });
        (words(&marks, 1)[0], barriers)
    };
    // Nothing between: the counter's own group and the record's two.
    let (ran, barriers) = case(&counter, None);
    assert_eq!(ran, 3, "nothing between");
    if shared {
        assert_eq!(
            barriers[INDIRECT],
            u64::from(!scope),
            "the indirect dispatch's own barrier, nothing between ({barriers:?})"
        );
        assert_eq!(barriers.iter().sum::<u64>(), u64::from(!scope));
    }
    // An unordered-access barrier between.
    let (ran, barriers) = case(&counter, Some(uav));
    assert_eq!(ran, 3, "an unordered-access barrier between");
    if shared {
        assert_eq!(barriers[BARRIER], 1, "a resource barrier's ({barriers:?})");
        assert_eq!(barriers.iter().sum::<u64>(), 1);
    }
    // The writer's record of three groups, read behind a transition of its
    // buffer (the writer adds nothing to the marks).
    let transition = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed copy of the interface pointer, never
                // released (`ManuallyDrop`), of a resource that outlives the
                // list.
                pResource: unsafe { std::mem::transmute_copy(&args) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                StateAfter: D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            }),
        },
    };
    let (ran, barriers) = case(&writer, Some(transition));
    assert_eq!(ran, 3, "the record the writer wrote, behind a transition");
    if shared {
        // A barrier naming the records' buffer is no resource barrier of
        // the dispatches': the indirect dispatch's own comes first where it
        // still has one.
        let cause = match (named, scope) {
            (false, _) => BARRIER,
            (true, true) => NAMED,
            (true, false) => INDIRECT,
        };
        assert_eq!(barriers[cause], 1, "the transition's ({barriers:?})");
        assert_eq!(barriers.iter().sum::<u64>(), 1);
    }
}

/// Not a check: a frame of GTA's world in dispatches, timed. 30
/// submissions, each waited for (as Mangrove waits for each), of 145
/// dispatches and 32 indirect ones (every other one counted), one group of
/// one thread each: about the 4,400 and 970 a world frame has. Prints the
/// frame's wall time; with `MANGROVE_D3D12_SYNC=1` it runs the old way.
#[test]
#[ignore = "a benchmark: run with --ignored --nocapture"]
fn a_frame_of_dispatches() {
    let Some(device) = device() else { return };
    let (root, pso) = pipeline(&device, COUNTER, &[root_uav(0), root_uav(1)]);
    let (marks, args) = (buffer(&device, 256), buffer(&device, 256));
    fill(&marks, &[0]);
    fill(&args, &[1, 1, 1, 1]);
    let sig = signature(&device);
    let frames: u32 = std::env::var("MANGROVE_BENCH_FRAMES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let started = std::time::Instant::now();
    for _ in 0..frames {
        for _ in 0..30 {
            run(&device, &root, &pso, |l| {
                // SAFETY: an open list; buffers that outlive the run.
                unsafe {
                    l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                    l.SetComputeRootUnorderedAccessView(1, args.GetGPUVirtualAddress());
                    for i in 0..145 {
                        l.Dispatch(1, 1, 1);
                        if i % 9 == 0 {
                            let counted = (i % 18 == 0).then_some(&args);
                            l.ExecuteIndirect(&sig, 1, &args, 0, counted, 12);
                        }
                    }
                }
            });
        }
    }
    let ms = started.elapsed().as_secs_f64() * 1e3 / f64::from(frames);
    let groups = words(&marks, 1)[0];
    println!("a frame of dispatches: {ms:.1} ms ({groups} groups ran in {frames} frames)");
    assert_eq!(groups, frames * 30 * (145 + 17));
}
