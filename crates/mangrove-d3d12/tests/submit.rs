//! Submissions on our D3D12 (`submit.rs`), which encodes each
//! `ExecuteCommandLists` into few command buffers committed without waiting
//! and reaches fences from a completion thread: memory a submission wrote
//! for its own GPU work, read after its first command buffer was committed;
//! fences signalled and waited for across two queues, in both orders; waits
//! for values that work submitted later signals; many small submissions
//! across the batching thresholds; and all of that while pipelines are made
//! slowly on another thread.
//!
//! Every kernel is one group of one thread that adds one to a counter (an
//! indirect dispatch's records are the CPU's, two groups at most), so
//! nothing can spin or fault on the GPU. Every wait has a deadline: a
//! deadlock fails the test instead of hanging it. Skipped where winemetal is
//! not installed. One test at a time, with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test submit -- --test-threads=1`.

#![cfg(windows)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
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
            s!("submit"),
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

/// The root signature of every kernel here: the counter at u0.
fn root(device: &ID3D12Device) -> ID3D12RootSignature {
    let params = [root_uav(0)];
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
    // SAFETY: plain D3D12 calls; the description and blob outlive them.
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

/// A one-thread kernel adding `add` to the counter at u0.
fn counter_source(add: u32) -> String {
    format!(
        "RWStructuredBuffer<uint> marks : register(u0);\n\
         [numthreads(1, 1, 1)]\n\
         void main() {{ InterlockedAdd(marks[0], {add}u); }}\n"
    )
}

/// A compute pipeline of `source` on `root`.
fn pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    source: &str,
) -> ID3D12PipelineState {
    let code = compile(source);
    // SAFETY: plain D3D12 calls; the description and blob outlive them.
    unsafe {
        device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline")
    }
}

/// What every test here works with.
struct Kit {
    device: ID3D12Device,
    root: ID3D12RootSignature,
    /// Adds one to the counter.
    one: ID3D12PipelineState,
    /// The counter.
    marks: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Kit {}
// SAFETY: as above.
unsafe impl Sync for Kit {}

fn kit() -> Option<Kit> {
    let device = device()?;
    let root = root(&device);
    let one = pipeline(&device, &root, &counter_source(1));
    let marks = buffer(&device, 256);
    fill(&marks, &[0]);
    Some(Kit {
        device,
        root,
        one,
        marks,
    })
}

impl Kit {
    fn queue(&self) -> ID3D12CommandQueue {
        // SAFETY: a plain D3D12 call.
        unsafe {
            self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
        }
        .expect("a queue")
    }

    fn fence(&self) -> ID3D12Fence {
        // SAFETY: a plain D3D12 call.
        unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("a fence")
    }

    /// A closed list of what `record` puts in it after binding the root
    /// signature, the counter and `pso`.
    fn list(
        &self,
        pso: &ID3D12PipelineState,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> ID3D12CommandList {
        // SAFETY: plain D3D12 calls on objects that outlive them.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE)
                .expect("an allocator");
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)
                .expect("a list");
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(pso);
            list.SetComputeRootUnorderedAccessView(0, self.marks.GetGPUVirtualAddress());
            record(&list);
            list.Close().expect("closed");
            list.cast().expect("a command list")
        }
    }

    /// A list of `n` dispatches of one group, after mangrove-gpu's marker of
    /// title queue type `kind` (`mangrove_d3d12::queues`).
    fn marked(&self, kind: u32, n: u32) -> ID3D12CommandList {
        self.list(&self.one, |l| {
            // SAFETY: an open list; the four bytes are copied when recorded.
            unsafe {
                l.SetMarker(
                    mangrove_d3d12::queues::MARKER,
                    Some(std::ptr::from_ref(&kind).cast()),
                    4,
                );
                for _ in 0..n {
                    l.Dispatch(1, 1, 1);
                }
            }
        })
    }

    /// A list of `n` dispatches of one group.
    fn dispatches(&self, n: u32) -> ID3D12CommandList {
        self.list(&self.one, |l| {
            for _ in 0..n {
                // SAFETY: an open list.
                unsafe { l.Dispatch(1, 1, 1) };
            }
        })
    }

    fn count(&self) -> u32 {
        words(&self.marks, 1)[0]
    }
}

/// Runs `lists` on `queue`, signalling `value` of `fence` after them.
fn submit(
    queue: &ID3D12CommandQueue,
    lists: &[ID3D12CommandList],
    fence: &ID3D12Fence,
    value: u64,
) {
    let lists: Vec<Option<ID3D12CommandList>> = lists.iter().cloned().map(Some).collect();
    // SAFETY: closed lists; our queue and fence.
    unsafe {
        queue.ExecuteCommandLists(&lists);
        queue.Signal(fence, value).expect("signalled");
    }
}

/// Whether `fence` reaches `value` within `within`, waited for through an
/// event as Mangrove waits (and the completed value checked after it).
fn reaches(fence: &ID3D12Fence, value: u64, within: Duration) -> bool {
    // SAFETY: an event of ours, closed once; our fence.
    unsafe {
        let event = CreateEventW(None, false, false, None).expect("an event");
        fence
            .SetEventOnCompletion(value, event)
            .expect("an event to set");
        let woke = WaitForSingleObject(event, within.as_millis() as u32);
        let _ = CloseHandle(event);
        let completed = fence.GetCompletedValue();
        if woke == WAIT_OBJECT_0 {
            assert!(
                completed >= value,
                "the event was set before the fence got there"
            );
        }
        completed >= value
    }
}

/// Waits for `value` of `fence`, failing the test after `secs` seconds.
fn wait(fence: &ID3D12Fence, value: u64, secs: u64, what: &str) {
    // SAFETY: a plain query.
    let completed = || unsafe { fence.GetCompletedValue() };
    assert!(
        reaches(fence, value, Duration::from_secs(secs)),
        "{what}: fence value {value} not reached within {secs} s (completed {})",
        completed()
    );
}

/// Ends the test process if it is still running after `secs` seconds: a
/// wait without a deadline (`SetEventOnCompletion` with no event) that
/// deadlocks fails the run instead of hanging it.
fn deadline(secs: u64, what: &'static str) -> Arc<AtomicBool> {
    let done = Arc::new(AtomicBool::new(false));
    let d = done.clone();
    std::thread::spawn(move || {
        let until = Instant::now() + Duration::from_secs(secs);
        while Instant::now() < until {
            if d.load(Ordering::Acquire) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        eprintln!("{what}: still waiting after {secs} s: deadlocked");
        std::process::exit(101);
    });
    done
}

/// Memory a submission takes for its own GPU work (argument buffers, a UAV
/// clear's staging) stays its own until all of the submission's command
/// buffers are done. The clear's staging was taken in the first command
/// buffer's memory, the first command buffer committed when the clear's
/// copy ended the dispatches' encoder (after 32 pieces of work), and the
/// copy ran in the second: once the first was done, its memory was handed
/// to the dispatches encoded after the clear, and the copy wrote their
/// argument buffers into the cleared buffer (GTA's world entry: the
/// same with a geometry pipeline's groups and an indirect count's records,
/// worked out into that memory before the pass that draws them).
#[test]
fn memory_of_a_submission_outlives_its_first_command_buffer() {
    let Some(k) = kit() else { return };
    let queue = k.queue();
    let fence = k.fence();
    const WORDS: usize = 4096;
    let target = buffer(&k.device, (WORDS * 4) as u64);
    let mut bad_rounds = Vec::new();
    for round in 1..=6u64 {
        fill(&k.marks, &[0]);
        fill(&target, &[0; WORDS]);
        let list = k.list(&k.one, |l| {
            // SAFETY: an open list; buffers that outlive the run.
            unsafe {
                for _ in 0..40 {
                    l.Dispatch(1, 1, 1);
                }
                l.ClearUnorderedAccessViewUint(
                    D3D12_GPU_DESCRIPTOR_HANDLE::default(),
                    D3D12_CPU_DESCRIPTOR_HANDLE::default(),
                    &target,
                    &[0x1234_5678; 4],
                    &[],
                );
                // Enough argument buffers to need the first command
                // buffer's memory again once it is done.
                for _ in 0..3000 {
                    l.Dispatch(1, 1, 1);
                }
            }
        });
        submit(&queue, &[list], &fence, round);
        wait(&fence, round, 30, "the clear between dispatches");
        assert_eq!(k.count(), 3040, "round {round}: every dispatch ran");
        let cleared = words(&target, WORDS);
        let wrong = cleared.iter().filter(|&&w| w != 0x1234_5678).count();
        if wrong > 0 {
            let first = cleared.iter().position(|&w| w != 0x1234_5678).expect("one");
            bad_rounds.push(format!(
                "round {round}: {wrong} of {WORDS} words not cleared, the first at {first}: {:#x}",
                cleared[first]
            ));
        }
    }
    assert!(bad_rounds.is_empty(), "{}", bad_rounds.join("; "));
}

/// An indirect dispatch whose records a count kernel copied into the
/// submission's memory just as its first command buffer was committed (31
/// dispatches, a copy, then the counted ExecuteIndirect: the kernel's
/// encoder ends the copy's at the 32nd piece of work), followed by enough
/// work to need that memory again: the count and records it runs are still
/// the CPU's (three of four records of two groups each).
#[test]
fn counted_records_outlive_the_first_command_buffer() {
    let Some(k) = kit() else { return };
    let queue = k.queue();
    let fence = k.fence();
    let (args, counts, scratch) = (
        buffer(&k.device, 256),
        buffer(&k.device, 256),
        buffer(&k.device, 256),
    );
    fill(&args, &[2, 1, 1, 2, 1, 1, 2, 1, 1, 2, 1, 1]);
    fill(&counts, &[3]);
    let sig = dispatch_signature(&k.device);
    for round in 1..=4u64 {
        fill(&k.marks, &[0]);
        let list = k.list(&k.one, |l| {
            // SAFETY: an open list; buffers that outlive the run.
            unsafe {
                for _ in 0..31 {
                    l.Dispatch(1, 1, 1);
                }
                l.CopyBufferRegion(&scratch, 0, &args, 0, 16);
                l.ExecuteIndirect(&sig, 4, &args, 0, &counts, 0);
                for _ in 0..3000 {
                    l.Dispatch(1, 1, 1);
                }
            }
        });
        submit(&queue, &[list], &fence, round);
        wait(&fence, round, 30, "the counted ExecuteIndirect");
        assert_eq!(k.count(), 31 + 6 + 3000, "round {round}");
    }
}

fn dispatch_signature(device: &ID3D12Device) -> ID3D12CommandSignature {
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

/// Lists marked as the title's graphics, compute and graphics queue's work
/// (`MANGROVE_QUEUE_TIMES=1`, `mangrove_d3d12::queues`) in one submission:
/// every dispatch runs, in order, and with the switch the compute queue's
/// list is timed in a command buffer of its own, its dispatches counted.
#[test]
fn work_marked_as_the_compute_queues_is_timed_apart() {
    let Some(k) = kit() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let (q, f) = (k.queue(), k.fence());
    let before = mangrove_d3d12::queues::totals();
    let start = k.count();
    submit(&q, &[k.marked(0, 3), k.marked(2, 5), k.marked(0, 2)], &f, 1);
    wait(&f, 1, 10, "the marked lists");
    assert_eq!(k.count() - start, 10, "every dispatch ran");
    // The completion thread counts a command buffer once it sees it done.
    std::thread::sleep(Duration::from_millis(50));
    let after = mangrove_d3d12::queues::totals();
    let on = std::env::var("MANGROVE_QUEUE_TIMES").is_ok_and(|v| v == "1");
    if on {
        assert!(
            after.0 > before.0,
            "a command buffer of the compute queue's work"
        );
        assert_eq!(after.1 - before.1, 5, "the compute queue's dispatches");
    } else {
        assert_eq!(after, before, "nothing timed apart without the switch");
    }
}

/// Queue B waits for a fence queue A signals: A's signal submitted first,
/// then B's wait submitted before A's signal (D3D12 holds B's work; ours
/// does not wait on the GPU, so only that neither deadlocks is checked),
/// then the two ping-ponging from two threads, each waiting for the
/// other's last value before its next submission.
#[test]
fn queues_wait_for_each_other_in_both_orders() {
    let Some(k) = kit() else { return };
    let (qa, qb) = (k.queue(), k.queue());
    let (fa, fb) = (k.fence(), k.fence());
    // The signal first.
    submit(&qa, &[k.dispatches(1)], &fa, 1);
    // SAFETY: our queue and fence.
    unsafe { qb.Wait(&fa, 1) }.expect("a wait");
    submit(&qb, &[k.dispatches(1)], &fb, 1);
    wait(&fb, 1, 20, "B behind A's signal");
    wait(&fa, 1, 20, "A");
    assert_eq!(k.count(), 2);
    // The wait first, for a value A signals after B's work and signal.
    // SAFETY: our queue and fence.
    unsafe { qb.Wait(&fa, 2) }.expect("a wait");
    submit(&qb, &[k.dispatches(1)], &fb, 2);
    submit(&qa, &[k.dispatches(1)], &fa, 2);
    wait(&fb, 2, 20, "B waiting for A's later signal");
    wait(&fa, 2, 20, "A after B's wait");
    assert_eq!(k.count(), 4);
    // Ping-pong: A's n waits for B's n - 1, B's n for A's n.
    const ROUNDS: u64 = 200;
    let k = Arc::new(k);
    let (ka, qa2, fa2, fb2) = (k.clone(), qa.clone(), fa.clone(), fb.clone());
    let a = std::thread::spawn(move || {
        let _ = &ka;
        for n in 3..3 + ROUNDS {
            // SAFETY: our queue and fence.
            unsafe { qa2.Wait(&fb2, n - 1) }.expect("a wait");
            let size = (n % 70) as u32 + 1;
            submit(&qa2, &[ka.dispatches(size)], &fa2, n);
            if n % 16 == 0 {
                wait(&fb2, n - 1, 20, "A waiting on the CPU for B");
            }
        }
    });
    let (kb, qb2, fa3, fb3) = (k.clone(), qb.clone(), fa.clone(), fb.clone());
    let b = std::thread::spawn(move || {
        for n in 3..3 + ROUNDS {
            // B's wait goes in as soon as A's signal is asked for on the CPU.
            wait(&fa3, n, 20, "B waiting on the CPU for A");
            // SAFETY: our queue and fence.
            unsafe { qb2.Wait(&fa3, n) }.expect("a wait");
            let size = (n % 33) as u32 + 1;
            submit(&qb2, &[kb.dispatches(size)], &fb3, n);
        }
    });
    a.join().expect("A ran");
    b.join().expect("B ran");
    wait(&fa, 2 + ROUNDS, 30, "A's last");
    wait(&fb, 2 + ROUNDS, 30, "B's last");
    let expected: u32 = (3..3 + ROUNDS)
        .map(|n| (n % 70) as u32 + 1 + (n % 33) as u32 + 1)
        .sum::<u32>()
        + 4;
    assert_eq!(k.count(), expected);
}

/// Waits for values that only work submitted after them signals: an event
/// for value 3 asked for before anything ran, set only by the third
/// submission's signal; a wait with no event (which blocks) for a value
/// another thread's submission signals later; and a queue waiting for a
/// value the CPU signals later, behind which more work is submitted.
#[test]
fn waits_for_values_signalled_later() {
    let Some(k) = kit() else { return };
    let queue = k.queue();
    let fence = k.fence();
    // SAFETY: an event of ours, closed at the end; our fence.
    let event = unsafe { CreateEventW(None, false, false, None) }.expect("an event");
    // SAFETY: as above.
    unsafe { fence.SetEventOnCompletion(3, event) }.expect("an event to set");
    submit(&queue, &[k.dispatches(40)], &fence, 1);
    submit(&queue, &[k.dispatches(300)], &fence, 2);
    wait(&fence, 2, 20, "the second");
    // SAFETY: our event.
    let early = unsafe { WaitForSingleObject(event, 0) };
    assert_ne!(early, WAIT_OBJECT_0, "the event for 3 was set at 2");
    submit(&queue, &[k.dispatches(5)], &fence, 3);
    // SAFETY: our event, closed once.
    unsafe {
        assert_eq!(
            WaitForSingleObject(event, 20_000),
            WAIT_OBJECT_0,
            "the event for 3"
        );
        let _ = CloseHandle(event);
    }
    assert!(k.count() >= 345);

    // No event: SetEventOnCompletion blocks until another thread's
    // submission, made after the wait started, signals the value.
    let done = deadline(60, "SetEventOnCompletion with no event");
    let (q2, f2, k2) = (queue.clone(), fence.clone(), Arc::new(k));
    let kt = k2.clone();
    let later = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        submit(&q2, &[kt.dispatches(64)], &f2, 4);
        std::thread::sleep(Duration::from_millis(100));
        submit(&q2, &[kt.dispatches(64)], &f2, 5);
    });
    // SAFETY: our fence; no event waits here.
    unsafe { fence.SetEventOnCompletion(5, HANDLE::default()) }.expect("waited");
    // SAFETY: a plain query.
    assert!(unsafe { fence.GetCompletedValue() } >= 5);
    later.join().expect("the later submissions");
    done.store(true, Ordering::Release);

    // A queue waiting for a value the CPU signals later.
    let gate = k2.fence();
    // SAFETY: our queue and fence.
    unsafe { queue.Wait(&gate, 1) }.expect("a wait");
    submit(&queue, &[k2.dispatches(10)], &fence, 6);
    let g = gate.clone();
    let opener = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        // SAFETY: our fence.
        unsafe { g.Signal(1) }.expect("the gate opens");
    });
    wait(&fence, 6, 20, "work behind a CPU-signalled wait");
    opener.join().expect("the gate opened");
    wait(&gate, 1, 5, "the gate");
}

/// Many small submissions around the batching thresholds (the first
/// command buffer is committed after 32 pieces of work, the rest every
/// 256): dispatches, a copy every 17 (a blit encoder between compute
/// ones), a counted indirect dispatch every 50, each submission signalling
/// its own value. Once a value is reached, all the work before it has run
/// (the counter is checked against it), and the fence never goes back.
#[test]
fn many_small_submissions_cross_the_batching_thresholds() {
    let Some(k) = kit() else { return };
    let queue = k.queue();
    let fence = k.fence();
    let (args, counts, scratch) = (
        buffer(&k.device, 256),
        buffer(&k.device, 256),
        buffer(&k.device, 256),
    );
    fill(&args, &[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
    fill(&counts, &[3]);
    let sig = dispatch_signature(&k.device);
    let sizes = [
        1u32, 2, 31, 32, 33, 63, 64, 65, 255, 256, 257, 300, 513, 600,
    ];
    let mut value = 0u64;
    let mut total = 0u32;
    // The counter's value once each fence value is reached.
    let mut at = Vec::new();
    for round in 0..6 {
        for &n in &sizes {
            let mut ran = 0;
            let list = k.list(&k.one, |l| {
                // SAFETY: an open list; buffers that outlive the run.
                unsafe {
                    for i in 0..n {
                        l.Dispatch(1, 1, 1);
                        ran += 1;
                        if i % 17 == 16 {
                            l.CopyBufferRegion(&scratch, 0, &args, 0, 16);
                        }
                        if i % 50 == 49 {
                            l.ExecuteIndirect(&sig, 4, &args, 0, &counts, 0);
                            ran += 3;
                        }
                    }
                }
            });
            // A submission of one list, or of it twice.
            let lists = if (round + n) % 3 == 0 {
                ran *= 2;
                vec![list.clone(), list]
            } else {
                vec![list]
            };
            value += 1;
            total += ran;
            at.push((value, total));
            submit(&queue, &lists, &fence, value);
            // SAFETY: a plain query.
            let completed = unsafe { fence.GetCompletedValue() };
            if let Some(&(_, before)) = at.iter().rev().find(|(v, _)| *v == completed) {
                assert!(
                    k.count() >= before,
                    "value {completed} reached before its work ran"
                );
            }
        }
        // Waited for now and then, the rest left in flight.
        wait(&fence, value, 30, "a round of small submissions");
        assert_eq!(k.count(), total, "round {round}");
    }
    let mut last = 0;
    for _ in 0..100 {
        // SAFETY: a plain query.
        let now = unsafe { fence.GetCompletedValue() };
        assert!(now >= last, "the fence went back from {last} to {now}");
        last = now;
    }
}

/// While another thread makes pipelines slowly (`MANGROVE_D3D12_PIPELINE_DELAY_MS`
/// holds each creation that long, as a long shader conversion would), two
/// threads submit to two queues that wait for each other and a third waits
/// for both on the CPU; the pipelines are used as they come. Nothing waits
/// longer than its deadline and every dispatch runs.
#[test]
fn fences_hold_while_pipelines_are_made_slowly() {
    let Some(k) = kit() else { return };
    // SAFETY: set before the threads below read it; tests here run one at a time.
    unsafe { std::env::set_var("MANGROVE_D3D12_PIPELINE_DELAY_MS", "400") };
    let k = Arc::new(k);
    let (made_tx, made_rx) = mpsc::channel::<(u32, ID3D12PipelineState)>();
    let maker_kit = k.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let maker_stop = stop.clone();
    let maker = std::thread::spawn(move || {
        // A shader of its own each time, so none comes from the cache.
        let salt = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.subsec_nanos() | 1);
        let mut n = 0;
        while !maker_stop.load(Ordering::Acquire) && n < 12 {
            let add = 2 + n;
            let source = format!("{}// {salt} {n}\n", counter_source(add));
            let p = pipeline(&maker_kit.device, &maker_kit.root, &source);
            if made_tx.send((add, p)).is_err() {
                break;
            }
            n += 1;
            std::thread::sleep(Duration::from_millis(50));
        }
        n
    });
    let (qa, qb) = (k.queue(), k.queue());
    let (fa, fb) = (k.fence(), k.fence());
    const ROUNDS: u64 = 150;
    // A takes the new pipelines; what it added comes back through the join.
    let (ka, qa2, fa2, fb2) = (k.clone(), qa.clone(), fa.clone(), fb.clone());
    let a = std::thread::spawn(move || {
        let mut extra = 0u64;
        let mut used = 0;
        let mut latest: Option<(u32, ID3D12PipelineState)> = None;
        for n in 1..=ROUNDS {
            while let Ok(p) = made_rx.try_recv() {
                latest = Some(p);
                used += 1;
            }
            // Paced, so the rounds span several slow creations.
            std::thread::sleep(Duration::from_millis(15));
            if n > 1 {
                // SAFETY: our queue and fence.
                unsafe { qa2.Wait(&fb2, n - 1) }.expect("a wait");
            }
            let size = (n % 40) as u32 + 1;
            let list = match &latest {
                Some((add, pso)) => {
                    extra += u64::from(*add) * u64::from(size);
                    ka.list(pso, |l| {
                        for _ in 0..size {
                            // SAFETY: an open list.
                            unsafe { l.Dispatch(1, 1, 1) };
                        }
                    })
                }
                None => {
                    extra += u64::from(size);
                    ka.dispatches(size)
                }
            };
            submit(&qa2, &[list], &fa2, n);
            if n % 10 == 0 {
                wait(&fa2, n, 30, "A on the CPU");
            }
        }
        (extra, used)
    });
    let (kb, qb2, fa3, fb3) = (k.clone(), qb.clone(), fa.clone(), fb.clone());
    let b = std::thread::spawn(move || {
        let mut added = 0u64;
        for n in 1..=ROUNDS {
            wait(&fa3, n, 30, "B on the CPU for A");
            // SAFETY: our queue and fence.
            unsafe { qb2.Wait(&fa3, n) }.expect("a wait");
            let size = (n % 7) as u32 + 33;
            added += u64::from(size);
            submit(&qb2, &[kb.dispatches(size)], &fb3, n);
        }
        added
    });
    let (fa4, fb4) = (fa.clone(), fb.clone());
    let watcher = std::thread::spawn(move || {
        let mut v = 0;
        while v < ROUNDS {
            v += 5;
            wait(&fa4, v.min(ROUNDS), 30, "the watcher for A");
            wait(&fb4, v.min(ROUNDS), 30, "the watcher for B");
        }
    });
    let (from_a, used) = a.join().expect("A ran");
    let from_b = b.join().expect("B ran");
    watcher.join().expect("the watcher");
    stop.store(true, Ordering::Release);
    let made = maker.join().expect("the maker");
    eprintln!("{made} pipelines made slowly, {used} of them used");
    // SAFETY: as above.
    unsafe { std::env::remove_var("MANGROVE_D3D12_PIPELINE_DELAY_MS") };
    wait(&fa, ROUNDS, 30, "A's last");
    wait(&fb, ROUNDS, 30, "B's last");
    assert!(used > 0, "no pipeline made on the other thread was used");
    assert_eq!(u64::from(k.count()), from_a + from_b);
}

/// Not a check: a fence waited for longer than `MANGROVE_D3D12_STALL_SECS`
/// (1 here) prints what every queue has pending (`submit::watch`). Run with
/// `--ignored --nocapture` and read the report.
#[test]
#[ignore = "prints the stall report: run with --ignored --nocapture"]
fn a_stalled_fence_is_reported() {
    let Some(k) = kit() else { return };
    // SAFETY: tests here run one at a time.
    unsafe { std::env::set_var("MANGROVE_D3D12_STALL_SECS", "1") };
    let queue = k.queue();
    let (fence, never) = (k.fence(), k.fence());
    // SAFETY: our queue and fence.
    unsafe { queue.Wait(&never, 7) }.expect("a wait");
    submit(&queue, &[k.dispatches(40)], &fence, 1);
    assert!(
        !reaches(&never, 7, Duration::from_secs(3)),
        "nothing signals 7"
    );
    wait(&fence, 1, 10, "the work");
    // SAFETY: our fence.
    unsafe { never.Signal(7) }.expect("signalled");
    // SAFETY: as above.
    unsafe { std::env::remove_var("MANGROVE_D3D12_STALL_SECS") };
}

/// A kernel that spins `data[1]` rounds, then writes `data[4]` (plus
/// `x & data[5]`, zero, so the write waits for the loop) to `data[0]`: it
/// reads the buffer through t0 and writes it through u0.
const SLOW: &str = "StructuredBuffer<uint> src : register(t0);\n\
     RWByteAddressBuffer data : register(u0);\n\
     [numthreads(1, 1, 1)]\n\
     void main() {\n\
         uint n = src[1];\n\
         uint x = src[2];\n\
         [loop] for (uint i = 0; i < n; i++) { x = x * 1664525u + 1013904223u; }\n\
         data.Store(12, x);\n\
         data.Store(0, src[4] + (x & src[5]));\n\
     }\n";

/// A kernel that copies word 0 of t0 to word 0 of u0.
const READ: &str = "StructuredBuffer<uint> src : register(t0);\n\
     RWByteAddressBuffer dst : register(u0);\n\
     [numthreads(1, 1, 1)]\n\
     void main() { dst.Store(0, src[0]); }\n";

/// Rounds of [`SLOW`] (about 50 ms on an M5 Max's GPU; `MANGROVE_TEST_SPIN`).
fn spin_rounds() -> u32 {
    std::env::var("MANGROVE_TEST_SPIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4_000_000)
}

/// Two queues, a graphics (direct) one and a compute one, and what the
/// tests between them use: a root signature of two root UAVs, the slow
/// writer and the reader.
struct Two {
    k: Kit,
    graphics: ID3D12CommandQueue,
    compute: ID3D12CommandQueue,
    root: ID3D12RootSignature,
    slow: ID3D12PipelineState,
    read: ID3D12PipelineState,
}

fn two() -> Option<Two> {
    let k = kit()?;
    let mut srv = root_uav(0);
    srv.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    let params = [root_uav(0), srv];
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
    // SAFETY: plain D3D12 calls; the description and blob outlive them.
    let (root, graphics) = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(
            &desc,
            &mut blob,
            std::ptr::null_mut(),
        )
        .ok()
        .expect("a root signature");
        let blob = blob.expect("a root signature");
        let root: ID3D12RootSignature = k
            .device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                ),
            )
            .expect("a root signature");
        let graphics: ID3D12CommandQueue = k
            .device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("a queue");
        (root, graphics)
    };
    let slow = pipeline(&k.device, &root, SLOW);
    let read = pipeline(&k.device, &root, READ);
    let compute = k.queue();
    Some(Two {
        k,
        graphics,
        compute,
        root,
        slow,
        read,
    })
}

impl Two {
    /// A closed list of type `kind` that dispatches `pso` once, writing
    /// `u0` and reading `t0`.
    fn list(
        &self,
        kind: D3D12_COMMAND_LIST_TYPE,
        pso: &ID3D12PipelineState,
        u0: &ID3D12Resource,
        t0: &ID3D12Resource,
    ) -> ID3D12CommandList {
        // SAFETY: plain D3D12 calls on objects that outlive them.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .k
                .device
                .CreateCommandAllocator(kind)
                .expect("an allocator");
            let list: ID3D12GraphicsCommandList = self
                .k
                .device
                .CreateCommandList(0, kind, &allocator, None)
                .expect("a list");
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(pso);
            list.SetComputeRootUnorderedAccessView(0, u0.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(1, t0.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.Close().expect("closed");
            list.cast().expect("a command list")
        }
    }

    /// The queue of `kind`'s type and its lists' type.
    fn queue(&self, compute: bool) -> (&ID3D12CommandQueue, D3D12_COMMAND_LIST_TYPE) {
        if compute {
            (&self.compute, D3D12_COMMAND_LIST_TYPE_COMPUTE)
        } else {
            (&self.graphics, D3D12_COMMAND_LIST_TYPE_DIRECT)
        }
    }
}

fn async_queue_on() -> bool {
    std::env::var("MANGROVE_ASYNC_QUEUE").is_ok_and(|v| v == "1")
}

/// One queue writes slowly (a kernel that spins about 50 ms, then writes a
/// value of the round) and signals a fence; the other queue waits for it
/// and reads the value back. The reader gets the round's value every time:
/// with `MANGROVE_ASYNC_QUEUE=1` the two queues are two Metal queues and
/// only the fence's wait on the GPU keeps the read behind the write (the
/// first round's signal is reached on the CPU, the fence's event made by
/// the wait after it; the later rounds' are signals of the event on the
/// GPU). Without the wait, the reader runs beside the writer (printed, not
/// checked: how far it gets is the GPU's).
fn the_reader_waits_for_the_writer(writer_compute: bool) {
    let Some(t) = two() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let (wq, wk) = t.queue(writer_compute);
    let (rq, rk) = t.queue(!writer_compute);
    let (fw, fr) = (t.k.fence(), t.k.fence());
    let data = buffer(&t.k.device, 256);
    let out = buffer(&t.k.device, 256);
    let before = mangrove_d3d12::queues::lane_totals();
    let done = deadline(120, "a reader behind a slow writer");
    const ROUNDS: u64 = 6;
    for round in 1..=ROUNDS {
        let value = 1000 + round as u32;
        fill(&data, &[0, spin_rounds(), round as u32, 0, value, 0]);
        fill(&out, &[0]);
        submit(wq, &[t.list(wk, &t.slow, &data, &data)], &fw, round);
        // SAFETY: our queue and fence.
        unsafe { rq.Wait(&fw, round) }.expect("a wait");
        submit(rq, &[t.list(rk, &t.read, &out, &data)], &fr, round);
        wait(&fr, round, 30, "the reader");
        wait(&fw, round, 30, "the writer");
        assert_eq!(
            words(&out, 1)[0],
            value,
            "round {round}: the reader read before the writer wrote"
        );
    }
    // The same without the wait: the reader is not held.
    let mut early = 0;
    for round in ROUNDS + 1..=ROUNDS + 3 {
        fill(&data, &[0, spin_rounds(), round as u32, 0, 7, 0]);
        fill(&out, &[0]);
        submit(wq, &[t.list(wk, &t.slow, &data, &data)], &fw, round);
        submit(rq, &[t.list(rk, &t.read, &out, &data)], &fr, round);
        wait(&fr, round, 30, "the reader without a wait");
        wait(&fw, round, 30, "the writer");
        early += u32::from(words(&out, 1)[0] != 7);
    }
    done.store(true, Ordering::Release);
    let after = mangrove_d3d12::queues::lane_totals();
    eprintln!(
        "reader behind a slow writer ({} writes): without the wait {early} of 3 reads came before the write; \
         GPU ms on the first Metal queue {:.1}, on the second {:.1}, both at once {:.1}",
        if writer_compute {
            "compute"
        } else {
            "graphics"
        },
        (after.0[0] - before.0[0]) as f64 / 1e6,
        (after.0[1] - before.0[1]) as f64 / 1e6,
        (after.1 - before.1) as f64 / 1e6
    );
    if async_queue_on() {
        assert!(
            after.0[1] > before.0[1],
            "the compute queue ran on the second Metal queue"
        );
    }
}

/// Compute queue waits for a graphics queue's write behind a fence.
#[test]
fn compute_waits_for_a_graphics_write_behind_a_fence() {
    the_reader_waits_for_the_writer(false);
}

/// Graphics queue waits for a compute queue's write behind a fence.
#[test]
fn graphics_waits_for_a_compute_write_behind_a_fence() {
    the_reader_waits_for_the_writer(true);
}

/// Work on a graphics and a compute queue that nothing links: with
/// `MANGROVE_ASYNC_QUEUE=1` the two run at once on the GPU (the time both
/// Metal queues were busy, from the command buffers' GPU timestamps, is
/// most of the shorter one's); without it, all of it runs on one Metal
/// queue. The wall time of each alone and of both together is printed (on
/// a loaded machine it says little).
#[test]
fn unlinked_queues_run_at_once() {
    let Some(t) = two() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let (fg, fc) = (t.k.fence(), t.k.fence());
    let (dg, dc) = (buffer(&t.k.device, 256), buffer(&t.k.device, 256));
    let done = deadline(120, "unlinked queues");
    let mut value = 0u64;
    let mut run = |graphics: bool, compute: bool| {
        value += 1;
        fill(&dg, &[0, spin_rounds(), 1, 0, 11, 0]);
        fill(&dc, &[0, spin_rounds(), 2, 0, 22, 0]);
        let started = Instant::now();
        if graphics {
            submit(
                &t.graphics,
                &[t.list(D3D12_COMMAND_LIST_TYPE_DIRECT, &t.slow, &dg, &dg)],
                &fg,
                value,
            );
        }
        if compute {
            submit(
                &t.compute,
                &[t.list(D3D12_COMMAND_LIST_TYPE_COMPUTE, &t.slow, &dc, &dc)],
                &fc,
                value,
            );
        }
        if graphics {
            wait(&fg, value, 30, "graphics");
        } else {
            // SAFETY: our fence, signalled from the CPU.
            unsafe { fg.Signal(value) }.expect("signalled");
        }
        if compute {
            wait(&fc, value, 30, "compute");
        } else {
            // SAFETY: as above.
            unsafe { fc.Signal(value) }.expect("signalled");
        }
        started.elapsed()
    };
    // Warm (pipelines, residency).
    run(true, true);
    let alone_g = run(true, false);
    let alone_c = run(false, true);
    let before = mangrove_d3d12::queues::lane_totals();
    let both = run(true, true);
    // The completion thread notes the times once it sees them done.
    std::thread::sleep(Duration::from_millis(50));
    let after = mangrove_d3d12::queues::lane_totals();
    done.store(true, Ordering::Release);
    assert_eq!(words(&dg, 1)[0], 11, "the graphics queue's work ran");
    assert_eq!(words(&dc, 1)[0], 22, "the compute queue's work ran");
    let ms = |ns: u64| ns as f64 / 1e6;
    let busy = [after.0[0] - before.0[0], after.0[1] - before.0[1]];
    let overlap = after.1 - before.1;
    eprintln!(
        "unlinked queues: alone {:.1} ms (graphics) and {:.1} ms (compute), together {:.1} ms on the wall clock; \
         GPU ms on the first Metal queue {:.1}, on the second {:.1}, both at once {:.1}",
        alone_g.as_secs_f64() * 1e3,
        alone_c.as_secs_f64() * 1e3,
        both.as_secs_f64() * 1e3,
        ms(busy[0]),
        ms(busy[1]),
        ms(overlap)
    );
    if async_queue_on() {
        let shorter = busy[0].min(busy[1]);
        assert!(shorter > 0, "both Metal queues ran work");
        assert!(
            overlap * 2 > shorter,
            "the two queues ran at once for {:.1} of {:.1} ms",
            ms(overlap),
            ms(shorter)
        );
    } else {
        assert_eq!(overlap, 0, "one Metal queue: nothing at once");
    }
}
