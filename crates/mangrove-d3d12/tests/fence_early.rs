//! Fences reached early (`fencetime`, `MANGROVE_FENCE_EARLY`) and the time
//! from the GPU's end of a fence's work to the title seeing it
//! (`MANGROVE_FENCE_LATENCY`).
//!
//! - A fence value is never reached before the work its queue submitted
//!   before the signal is done: three queues run kernels that spin a while,
//!   then write the round's number; each queue's fence is waited for in a
//!   random order, and at the wake its buffer holds the round's number.
//! - A queue's signal does not wait for another queue's work committed
//!   after its own (with `place`): a quick queue's fence is reached while a
//!   slow queue's work, committed between the quick one's work and its
//!   signal, still runs.
//! - The path from the GPU's end to the title (`gpu-end>seen`,
//!   `seen>reach`, `reach>set`, `set>wake`) on a small workload, printed,
//!   and under 0.3 ms at the median with the shorter path on.
//!
//! The switches are read once per process: the tests set
//! `MANGROVE_FENCE_EARLY=1` and `MANGROVE_FENCE_LATENCY=keep` unless they
//! are set already (`MANGROVE_FENCE_EARLY=0` or `check` runs them on the
//! old path). Skipped where winemetal is not installed. One test at a time,
//! with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test fence_early -- --test-threads=1`.

#![cfg(windows)]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, ID3DBlob};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{Interface, s};

use mangrove_d3d12::fencetime;

/// The switches, before anything reads them; the tests one at a time (the
/// samples are the process's).
fn setup() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    let g = ONE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: set before any thread of ours reads the environment.
    unsafe {
        if std::env::var_os("MANGROVE_FENCE_EARLY").is_none() {
            std::env::set_var("MANGROVE_FENCE_EARLY", "1");
        }
        if std::env::var_os("MANGROVE_FENCE_LATENCY").is_none() {
            std::env::set_var("MANGROVE_FENCE_LATENCY", "keep");
        }
    }
    g
}

fn early() -> fencetime::Early {
    fencetime::parse_early(&std::env::var("MANGROVE_FENCE_EARLY").unwrap_or_default())
}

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

/// Fails where `MANGROVE_TEST_NO_SKIP` asks that nothing be skipped.
fn skipped(why: &str) {
    assert!(
        std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
        "SKIPPED GPU TEST: {why}"
    );
    eprintln!("SKIPPED GPU TEST: {why}");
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

/// A kernel that spins `src[1]` rounds, then writes `src[4]` (plus
/// `x & src[5]`, zero, so the write waits for the loop) to `data[0]`.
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

/// Rounds of [`SLOW`] for about a millisecond (about 50 ms are 4,000,000 on
/// an M5 Max's GPU; `MANGROVE_TEST_SPIN` is those 50 ms).
fn spin_ms(ms: u32) -> u32 {
    let per_50 = std::env::var("MANGROVE_TEST_SPIN")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(4_000_000);
    (u64::from(per_50) * u64::from(ms) / 50) as u32
}

fn compile(source: &str) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("fence_early"),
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

fn root_view(register: u32, kind: D3D12_ROOT_PARAMETER_TYPE) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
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

/// The device, the root signature (u0, t0) and the slow kernel.
struct Kit {
    device: ID3D12Device,
    root: ID3D12RootSignature,
    slow: ID3D12PipelineState,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Kit {}
// SAFETY: as above.
unsafe impl Sync for Kit {}

fn kit() -> Option<Kit> {
    let Some(device) = device() else {
        skipped("no Metal device (winemetal not installed)");
        return None;
    };
    let params = [
        root_view(0, D3D12_ROOT_PARAMETER_TYPE_UAV),
        root_view(0, D3D12_ROOT_PARAMETER_TYPE_SRV),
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
    // SAFETY: plain D3D12 calls; the description and blob outlive them.
    let root: ID3D12RootSignature = unsafe {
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
    };
    let code = compile(SLOW);
    // SAFETY: plain D3D12 calls; the description and blob outlive them.
    let slow = unsafe {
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
    Some(Kit { device, root, slow })
}

impl Kit {
    fn queue(&self, kind: D3D12_COMMAND_LIST_TYPE) -> ID3D12CommandQueue {
        // SAFETY: a plain D3D12 call.
        unsafe {
            self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: kind,
                ..Default::default()
            })
        }
        .expect("a queue")
    }

    fn fence(&self) -> ID3D12Fence {
        // SAFETY: a plain D3D12 call.
        unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("a fence")
    }

    /// A closed list of type `kind` that runs the slow kernel once, reading
    /// `src` and writing `data`.
    fn slow(
        &self,
        kind: D3D12_COMMAND_LIST_TYPE,
        data: &ID3D12Resource,
        src: &ID3D12Resource,
    ) -> ID3D12CommandList {
        // SAFETY: plain D3D12 calls on objects that outlive them.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(kind)
                .expect("an allocator");
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, kind, &allocator, None)
                .expect("a list");
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.slow);
            list.SetComputeRootUnorderedAccessView(0, data.GetGPUVirtualAddress());
            list.SetComputeRootShaderResourceView(1, src.GetGPUVirtualAddress());
            list.Dispatch(1, 1, 1);
            list.Close().expect("closed");
            list.cast().expect("a command list")
        }
    }

    /// A source for the slow kernel: `ms` of spinning, then `value`.
    fn src(&self, ms: u32, value: u32) -> ID3D12Resource {
        let src = buffer(&self.device, 256);
        fill(&src, &[0, spin_ms(ms), value, 0, value, 0]);
        src
    }
}

fn execute(queue: &ID3D12CommandQueue, list: &ID3D12CommandList) {
    // SAFETY: a closed list on our queue.
    unsafe { queue.ExecuteCommandLists(&[Some(list.clone())]) };
}

fn signal(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64) {
    // SAFETY: our queue and fence.
    unsafe { queue.Signal(fence, value) }.expect("signalled");
}

fn completed(fence: &ID3D12Fence) -> u64 {
    // SAFETY: a plain query.
    unsafe { fence.GetCompletedValue() }
}

/// Waits for `value` of `fence` through an event, failing after `secs`;
/// the event set means the value is there.
fn wait(fence: &ID3D12Fence, value: u64, secs: u64, what: &str) {
    // SAFETY: an event of ours, closed once; our fence.
    unsafe {
        let event = CreateEventW(None, false, false, None).expect("an event");
        fence
            .SetEventOnCompletion(value, event)
            .expect("an event to set");
        let woke = WaitForSingleObject(event, (secs * 1000) as u32);
        let _ = CloseHandle(event);
        assert_eq!(
            woke,
            WAIT_OBJECT_0,
            "{what}: fence value {value} not reached within {secs} s (completed {})",
            completed(fence)
        );
        assert!(
            completed(fence) >= value,
            "{what}: the event was set before the fence got there"
        );
    }
}

/// Ends the test process if it still runs after `secs` seconds.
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

/// A small deterministic generator.
struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

/// Three queues (two direct, one compute), each round a slow kernel on each
/// that writes the round's number, submitted and signalled in a random
/// interleaving (a queue's signal sometimes after other queues' work,
/// sometimes right behind its own); then each fence waited for in a random
/// order: at its wake its queue's buffer holds the round's number, never
/// the round before.
#[test]
fn no_fence_is_reached_before_its_work() {
    let _one = setup();
    let Some(k) = kit() else { return };
    let kinds = [
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_COMMAND_LIST_TYPE_DIRECT,
        D3D12_COMMAND_LIST_TYPE_COMPUTE,
    ];
    let queues: Vec<ID3D12CommandQueue> = kinds.iter().map(|&t| k.queue(t)).collect();
    let fences: Vec<ID3D12Fence> = kinds.iter().map(|_| k.fence()).collect();
    let data: Vec<ID3D12Resource> = kinds.iter().map(|_| buffer(&k.device, 256)).collect();
    for d in &data {
        fill(d, &[0]);
    }
    let done = deadline(240, "fences of three queues");
    let mut rng = Rng(0x5eed_f00d_cafe_beef);
    const ROUNDS: u64 = 40;
    for round in 1..=ROUNDS {
        // Each queue's spin: 0.2 to 6 ms, so the work is still running
        // when the signals come.
        let srcs: Vec<ID3D12Resource> = (0..3)
            .map(|_| k.src(1 + rng.below(6) as u32, round as u32 * 10))
            .collect();
        let lists: Vec<ID3D12CommandList> = (0..3)
            .map(|q| k.slow(kinds[q], &data[q], &srcs[q]))
            .collect();
        // The order of the six calls: each queue's execute before its
        // signal, otherwise random.
        let mut pending: Vec<(usize, bool)> = (0..3).map(|q| (q, false)).collect();
        while !pending.is_empty() {
            let i = rng.below(pending.len() as u64) as usize;
            let (q, executed) = pending[i];
            if executed {
                signal(&queues[q], &fences[q], round);
                pending.remove(i);
            } else {
                execute(&queues[q], &lists[q]);
                pending[i].1 = true;
            }
        }
        let mut order: Vec<usize> = (0..3).collect();
        for i in (1..3).rev() {
            order.swap(i, rng.below(i as u64 + 1) as usize);
        }
        for q in order {
            wait(&fences[q], round, 30, "a queue's fence");
            assert_eq!(
                words(&data[q], 1)[0],
                round as u32 * 10,
                "round {round}: queue {q}'s fence was reached before its work wrote"
            );
        }
    }
    done.store(true, Ordering::Release);
}

/// A quick queue's work, then a slow queue's (about 40 ms), then the quick
/// queue's signal: with `place`, the quick fence is reached while the slow
/// work still runs (its buffer not written yet); without, only after it.
/// Either way the quick queue's work is done at the wake.
#[test]
fn a_signal_waits_only_for_its_own_queues_work() {
    let _one = setup();
    let Some(k) = kit() else { return };
    let quick = k.queue(D3D12_COMMAND_LIST_TYPE_COMPUTE);
    let slow = k.queue(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let (fq, fs) = (k.fence(), k.fence());
    let (dq, ds) = (buffer(&k.device, 256), buffer(&k.device, 256));
    let done = deadline(120, "a quick queue beside a slow one");
    let mut ahead = 0;
    const ROUNDS: u64 = 5;
    for round in 1..=ROUNDS {
        let (sq, ss) = (k.src(1, round as u32), k.src(40, round as u32));
        let lq = k.slow(D3D12_COMMAND_LIST_TYPE_COMPUTE, &dq, &sq);
        let ls = k.slow(D3D12_COMMAND_LIST_TYPE_DIRECT, &ds, &ss);
        execute(&quick, &lq);
        execute(&slow, &ls);
        signal(&quick, &fq, round);
        signal(&slow, &fs, round);
        wait(&fq, round, 30, "the quick queue");
        // The slow kernel writes the round's number at its end.
        let slow_ran = words(&ds, 1)[0] != round as u32;
        assert_eq!(
            words(&dq, 1)[0],
            round as u32,
            "round {round}: the quick fence was reached before its work wrote"
        );
        ahead += u32::from(slow_ran);
        wait(&fs, round, 30, "the slow queue");
        assert_eq!(words(&ds, 1)[0], round as u32);
    }
    done.store(true, Ordering::Release);
    eprintln!(
        "quick fence reached while the slow queue's work ran: {ahead} of {ROUNDS} rounds (MANGROVE_FENCE_EARLY={})",
        std::env::var("MANGROVE_FENCE_EARLY").unwrap_or_default()
    );
    if early().place {
        assert!(
            ahead >= ROUNDS as u32 - 1,
            "with place the quick fence waits for the slow queue's work ({ahead} of {ROUNDS} ahead)"
        );
    } else {
        assert_eq!(
            ahead, 0,
            "without place the quick fence waits for all work before it"
        );
    }
}

/// A short kernel (about 2 ms, so the signal waits for it), then a wait on
/// the CPU, 200 times, two ways: blocked in `SetEventOnCompletion` with no
/// event, and through an event and `WaitForSingleObject`. The stages are
/// printed; with the shorter path on, the median from the GPU's end to the
/// fence's events set is under 0.3 ms, and the woken thread runs within
/// 0.3 ms of that at the median too.
#[test]
fn the_path_from_the_gpu_to_the_title_is_short() {
    let _one = setup();
    let Some(k) = kit() else { return };
    let queue = k.queue(D3D12_COMMAND_LIST_TYPE_DIRECT);
    let fence = k.fence();
    let data = buffer(&k.device, 256);
    let src = k.src(2, 7);
    let list = k.slow(D3D12_COMMAND_LIST_TYPE_DIRECT, &data, &src);
    let done = deadline(120, "a short kernel waited for 400 times");
    // Warm up (pipelines, threads, the clocks' bounds).
    for v in 1..=20 {
        execute(&queue, &list);
        signal(&queue, &fence, v);
        wait(&fence, v, 30, "warm up");
    }
    let _ = fencetime::take();
    let mut wall = Vec::new();
    for v in 21..=420u64 {
        execute(&queue, &list);
        let t = Instant::now();
        signal(&queue, &fence, v);
        if v % 2 == 0 {
            // SAFETY: our fence; no event: blocks until the value.
            unsafe { fence.SetEventOnCompletion(v, HANDLE::default()) }.expect("waited");
        } else {
            wait(&fence, v, 30, "a short kernel");
        }
        wall.push(t.elapsed().as_micros() as u32);
        assert_eq!(words(&data, 1)[0], 7);
    }
    done.store(true, Ordering::Release);
    let (mut stages, counts) = fencetime::take();
    let wall = fencetime::summarize(&mut wall);
    let mut text = format!(
        "signal to wake on the test thread us p50/p95/max {}/{}/{}; MANGROVE_FENCE_EARLY={}:",
        wall.p50,
        wall.p95,
        wall.max,
        std::env::var("MANGROVE_FENCE_EARLY").unwrap_or_default()
    );
    let mut s = [fencetime::Summary::default(); fencetime::STAGES];
    for (i, v) in stages.iter_mut().enumerate() {
        s[i] = fencetime::summarize(v);
        if s[i].n > 0 {
            text += &format!(
                " {} {}/{}/{} ({})",
                fencetime::NAMES[i],
                s[i].p50,
                s[i].p95,
                s[i].max,
                s[i].n
            );
        }
    }
    eprintln!("{text}; counts {counts:?}");
    if std::env::var("MANGROVE_FENCE_LATENCY").as_deref() != Ok("keep") {
        return;
    }
    let st = |stage: fencetime::Stage| s[stage as usize];
    let gpu_to_set = st(fencetime::Stage::GpuEndSeen).p50
        + st(fencetime::Stage::SeenReach).p50
        + st(fencetime::Stage::ReachSet).p50;
    assert!(
        st(fencetime::Stage::ReachSet).n >= 300,
        "the reaches were measured"
    );
    assert!(
        st(fencetime::Stage::SetWake).n >= 150 && st(fencetime::Stage::SetPoll).n >= 150,
        "the title's side was measured"
    );
    let e = early();
    if e.wake && e.prio {
        assert!(
            gpu_to_set < 300,
            "GPU end to the events set at the median: {gpu_to_set} us"
        );
        assert!(
            st(fencetime::Stage::SetWake).p50 < 300,
            "the events set to the blocked thread running, at the median: {} us",
            st(fencetime::Stage::SetWake).p50
        );
    }
}
