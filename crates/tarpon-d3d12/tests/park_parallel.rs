//! `TARPON_D3D12_PARK_PARALLEL=1`: a submission under a park hold of its
//! queue is encoded in parts on several threads, its command buffers entering
//! the hold in the order of the lists. A chain of copies, list i copying what
//! list i-1 wrote, shows any reorder; the landing's staging copy writes the
//! chain's first source past the hold. A submission whose lists can drain
//! stays on one thread. Small buffers and copies only. Skipped where
//! winemetal is not installed (`TARPON_TEST_NO_SKIP=1` fails instead). Holds
//! are one for the process: the tests take turns. Run with the Metal route's
//! Wine: `tools/macos/test-wine.sh -p tarpon-d3d12 --test park_parallel`.

#![cfg(windows)]

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::S_OK;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::core::{Interface, s, w};

fn one_at_a_time() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    static ENV: std::sync::Once = std::sync::Once::new();
    // Read once by the first submission: the switch, four encoding threads,
    // parts of one command at least.
    ENV.call_once(|| {
        // SAFETY: before any thread of the test reads the environment.
        unsafe {
            for (k, v) in [
                ("TARPON_D3D12_PARK_PARALLEL", "1"),
                ("TARPON_ENCODE_PARALLEL", "4"),
                ("TARPON_D3D12_ENCODE_PART_MIN", "1"),
            ] {
                if std::env::var_os(k).is_none() {
                    std::env::set_var(k, v);
                }
            }
        }
    });
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

struct Free<T>(T);
// SAFETY: D3D12 interfaces may be used from any thread.
unsafe impl<T> Send for Free<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Free<T> {}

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

fn skipped(why: &str) {
    assert!(
        std::env::var_os("TARPON_TEST_NO_SKIP").is_none_or(|v| v == "0"),
        "SKIPPED GPU TEST: {why}"
    );
    eprintln!("SKIPPED GPU TEST: {why}");
}

const WORDS: u64 = 64;

fn buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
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
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: WORDS * 4,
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
                },
                state,
                None,
                &mut r,
            )
            .expect("a buffer");
    }
    r.expect("a buffer")
}

fn with_words<T>(r: &ID3D12Resource, f: impl FnOnce(&mut [u32]) -> T) -> T {
    let mut p = std::ptr::null_mut();
    // SAFETY: a mappable buffer of `WORDS` words, unmapped after.
    unsafe {
        r.Map(0, None, Some(&mut p)).expect("mapped");
        let out = f(std::slice::from_raw_parts_mut(p.cast::<u32>(), WORDS as usize));
        r.Unmap(0, None);
        out
    }
}

fn list(
    device: &ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE,
    record: impl FnOnce(&ID3D12GraphicsCommandList),
) -> ID3D12GraphicsCommandList {
    // SAFETY: plain D3D12 calls on live objects; ours keeps what it records.
    unsafe {
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(kind).expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, kind, &allocator, None)
            .expect("a list");
        record(&list);
        list.Close().expect("closed");
        std::mem::forget(allocator);
        list
    }
}

#[allow(dead_code)]
fn copy_list(
    device: &ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE,
    (dst, to): (&ID3D12Resource, u64),
    (src, from): (&ID3D12Resource, u64),
) -> ID3D12GraphicsCommandList {
    // SAFETY: an open list over live buffers.
    list(device, kind, |l| unsafe {
        l.CopyBufferRegion(dst, to * 4, src, from * 4, 4)
    })
}

fn execute(queue: &ID3D12CommandQueue, l: &ID3D12GraphicsCommandList) {
    // SAFETY: our queue and list.
    unsafe { queue.ExecuteCommandLists(&[l.cast().ok()]) };
}

fn fence_value(f: &ID3D12Fence) -> u64 {
    // SAFETY: our fence.
    unsafe { f.GetCompletedValue() }
}

fn until(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while !done() {
        if start.elapsed() > limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

struct Rig {
    device: ID3D12Device,
    host: ID3D12CommandQueue,
    staging: ID3D12CommandQueue,
    host_fence: ID3D12Fence,
    staging_fence: ID3D12Fence,
}

impl Rig {
    fn new() -> Option<Rig> {
        let device = device()?;
        // SAFETY: plain D3D12 calls.
        unsafe {
            let host: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .ok()?;
            let staging: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                    ..Default::default()
                })
                .ok()?;
            // How tarpon-gpu names its staging queue.
            staging.SetName(w!("texture staging queue")).ok()?;
            let host_fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let staging_fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            Some(Rig {
                device,
                host,
                staging,
                host_fence,
                staging_fence,
            })
        }
    }

    fn begin_hold(&self) -> windows::core::HRESULT {
        // SAFETY: our queue.
        unsafe { tarpon_d3d12::TarponExecuteHeldParked(self.host.as_raw()) }
    }

    fn release(&self) -> windows::core::HRESULT {
        // SAFETY: our queue.
        unsafe { tarpon_d3d12::TarponReleaseParked(self.host.as_raw()) }
    }
}


fn counts() -> [u64; 26] {
    let mut d = [0u64; 26];
    // SAFETY: 26 writable values.
    unsafe { tarpon_d3d12::TarponParkHeldCounts(d.as_mut_ptr()) };
    d
}

/// Indexes of the counters `TarponParkHeldCounts` writes that these tests read.
const CUT: usize = 9;
const CUT_PARTS: usize = 10;
const SERIAL_DRAIN: usize = 11;
const SERIAL_NOT_PARK: usize = 12;
const OUT_OF_ORDER: usize = 14;
const RELEASED_ENCODING: usize = 19;
const FOREIGN_HELD: usize = 6;
const RECOVERED: usize = 7;
const LENT_WAIT_SKIPPED: usize = 4;
/// `DRAIN_BY` + `exec::DrainWhy` as a number.
const DRAIN_BY: usize = 20;
const BY_COUNTED: usize = 1;
const BY_CPU_CLEAR: usize = 5;

/// Lists `n`: list 0 copies `first` into the chain's buffer 0, list i the
/// buffer i-1 into buffer i, the last the buffer before it into `last`. Any
/// list committed out of order leaves `last` without the first's words.
fn chain(
    device: &ID3D12Device,
    n: usize,
    first: &ID3D12Resource,
    last: &ID3D12Resource,
) -> (Vec<ID3D12GraphicsCommandList>, Vec<ID3D12Resource>) {
    let bufs: Vec<ID3D12Resource> = (0..n - 1)
        .map(|_| buffer(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE))
        .collect();
    let lists = (0..n)
        .map(|i| {
            let src = if i == 0 { first } else { &bufs[i - 1] };
            let dst = if i == n - 1 { last } else { &bufs[i] };
            // SAFETY: an open list over live buffers.
            list(device, D3D12_COMMAND_LIST_TYPE_DIRECT, |l| unsafe {
                l.CopyBufferRegion(dst, 0, src, 0, WORDS * 4)
            })
            .clone()
        })
        .collect();
    (lists, bufs)
}

fn execute_all(queue: &ID3D12CommandQueue, lists: &[ID3D12GraphicsCommandList]) {
    let all: Vec<Option<ID3D12CommandList>> = lists.iter().map(|l| l.cast().ok()).collect();
    // SAFETY: our queue and lists.
    unsafe { queue.ExecuteCommandLists(&all) };
}

/// A park hold, a chain of 12 lists encoded in parts, the staging copy of
/// its first source past the hold, the release: the chain's last word is the
/// staging copy's, nothing of the held submission ran before the release.
#[test]
fn a_submission_under_a_park_hold_is_encoded_in_parts_and_committed_in_order() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let upload = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    let first = buffer(&rig.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE);
    let out = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    let _ = counts();
    for round in 1..=20u64 {
        let sentinel = 0xA000_0000 + (round as u32) * 0x100;
        with_words(&out, |w| w.fill(0));
        let (lists, _bufs) = chain(&rig.device, 12, &first, &out);
        if rig.begin_hold() != S_OK {
            return skipped("holds do not work here (work waited for piece by piece)");
        }
        assert_eq!(tarpon_d3d12::TarponHoldState(), 1);
        let shared = Free((&rig, &lists));
        std::thread::scope(|scope| {
            let held = scope.spawn(move || {
                let s = shared;
                let (rig, lists) = s.0;
                execute_all(&rig.host, lists);
                // SAFETY: plain queue and fence calls.
                unsafe { rig.host.Signal(&rig.host_fence, round).expect("signal held") };
            });
            // The landing's staging copy, on the staging queue: it needs the
            // encoder lock the held encode keeps, and goes past the hold.
            with_words(&upload, |w| w.iter_mut().enumerate().for_each(|(i, x)| *x = sentinel + i as u32));
            execute(&rig.staging, &copy_list_all(&rig.device, &first, &upload));
            // SAFETY: plain queue and fence calls.
            unsafe { rig.staging.Signal(&rig.staging_fence, round).expect("signal copies") };
            assert!(
                until(Duration::from_secs(10), || fence_value(&rig.staging_fence) >= round),
                "the staging copy went past the hold"
            );
            held.join().expect("the held encode");
        });
        std::thread::sleep(Duration::from_millis(5));
        assert!(fence_value(&rig.host_fence) < round, "the held submission did not run before the release");
        assert_eq!(with_words(&out, |w| w[0]), 0, "no word of the held submission was written before the release");
        assert_eq!(rig.release(), S_OK);
        assert!(until(Duration::from_secs(10), || fence_value(&rig.host_fence) >= round), "the held submission ran");
        let got = with_words(&out, |w| w.to_vec());
        let want: Vec<u32> = (0..WORDS as u32).map(|i| sentinel + i).collect();
        assert_eq!(got, want, "round {round}: the chain ran in order, after the staging copy");
        assert_eq!(tarpon_d3d12::TarponHoldState(), 0);
    }
    let d = counts();
    assert!(d[CUT] >= 20, "every round was cut in parts under the hold: {}", d[CUT]);
    assert!(d[CUT_PARTS] >= 2 * d[CUT], "at least two parts each: {} in {}", d[CUT_PARTS], d[CUT]);
    assert_eq!(d[OUT_OF_ORDER], 0, "items put into the hold out of order");
    assert_eq!(d[SERIAL_DRAIN], 0);
    assert_eq!(d[SERIAL_NOT_PARK], 0);
    assert_eq!(d[FOREIGN_HELD], 0);
    assert_eq!(d[RECOVERED], 0);
    assert_eq!(d[LENT_WAIT_SKIPPED], 0);
}

fn copy_list_all(
    device: &ID3D12Device,
    dst: &ID3D12Resource,
    src: &ID3D12Resource,
) -> ID3D12GraphicsCommandList {
    // SAFETY: an open list over live buffers.
    list(device, D3D12_COMMAND_LIST_TYPE_COMPUTE, |l| unsafe {
        l.CopyBufferRegion(dst, 0, src, 0, WORDS * 4)
    })
}

/// The release (`TarponRelease`, as the watchdog's: it needs no encoder lock)
/// comes from another thread while the parts are still being encoded (the
/// staging copy is done first): the items so far commit at the release, the
/// later parts directly behind them. The chain still runs in order. Up to
/// 600 rounds, the release at delays from 0 to 4.7 ms and starting over, until
/// three of them landed inside an encode.
#[test]
fn a_release_while_the_parts_are_still_encoding_keeps_the_order() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let upload = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    let first = buffer(&rig.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE);
    let out = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    let _ = counts();
    let mut mid = 0u64;
    // Until three releases landed inside an encode, 600 rounds at most.
    for round in 1..=600u64 {
        if mid >= 3 {
            break;
        }
        let sentinel = 0xB000_0000 + (round as u32) * 0x100;
        with_words(&out, |w| w.fill(0));
        let (lists, _bufs) = chain(&rig.device, 160, &first, &out);
        if rig.begin_hold() != S_OK {
            return skipped("holds do not work here (work waited for piece by piece)");
        }
        with_words(&upload, |w| w.iter_mut().enumerate().for_each(|(i, x)| *x = sentinel + i as u32));
        execute(&rig.staging, &copy_list_all(&rig.device, &first, &upload));
        // SAFETY: plain queue and fence calls.
        unsafe { rig.staging.Signal(&rig.staging_fence, round).expect("signal copies") };
        assert!(
            until(Duration::from_secs(10), || fence_value(&rig.staging_fence) >= round),
            "the staging copy went past the hold"
        );
        let shared = Free((&rig, &lists));
        std::thread::scope(|scope| {
            let held = scope.spawn(move || {
                let s = shared;
                let (rig, lists) = s.0;
                execute_all(&rig.host, lists);
                // SAFETY: plain queue and fence calls.
                unsafe { rig.host.Signal(&rig.host_fence, round).expect("signal held") };
            });
            std::thread::sleep(Duration::from_micros((round % 60) * 80));
            // The watchdog's kind of release: `TarponReleaseParked`'s own
            // batch would wait for the encoder lock the encode keeps.
            // SAFETY: our queue.
            let _ = unsafe { tarpon_d3d12::TarponRelease(rig.host.as_raw()) };
            held.join().expect("the held encode");
        });
        // Released by the thread above, or here where it came first.
        let _ = rig.release();
        assert!(until(Duration::from_secs(10), || fence_value(&rig.host_fence) >= round), "the submission ran");
        let got = with_words(&out, |w| w.to_vec());
        let want: Vec<u32> = (0..WORDS as u32).map(|i| sentinel + i).collect();
        assert_eq!(got, want, "round {round}: the chain ran in order");
        assert_eq!(tarpon_d3d12::TarponHoldState(), 0);
        // The read drains the counters, so add it up.
        let now = counts();
        mid += now[RELEASED_ENCODING];
        assert_eq!(now[OUT_OF_ORDER], 0, "items put into the hold out of order");
        assert_eq!(now[RECOVERED], 0);
    }
    eprintln!("rounds released while the parts were encoding: {mid}");
    assert!(mid >= 1, "no release landed inside an encode: lengthen the chain or the delays");
}

/// A list whose encoding drains (a UAV clear of a buffer the CPU does) keeps
/// the submission on one thread: the waiter lends the lock to the staging
/// batch and the release, no deadlock.
#[test]
fn a_submission_whose_lists_can_drain_stays_on_one_thread_under_a_park_hold() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let upload = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    let mid = buffer(&rig.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE);
    let out = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    let target = buffer(&rig.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    with_words(&upload, |w| w.iter_mut().enumerate().for_each(|(i, x)| *x = 0x77 + i as u32));
    // SAFETY: plain D3D12 calls on live objects.
    let (_heap, view) = unsafe {
        let heap: ID3D12DescriptorHeap = rig
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .expect("a heap");
        let view = heap.GetCPUDescriptorHandleForHeapStart();
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 1,
                    NumElements: 6,
                    StructureByteStride: 2,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            },
        };
        rig.device.CreateUnorderedAccessView(&target, None, Some(&desc), view);
        (heap, view)
    };
    let (mut lists, _bufs) = chain(&rig.device, 8, &mid, &out);
    lists.insert(
        4,
        list(&rig.device, D3D12_COMMAND_LIST_TYPE_DIRECT, |l| {
            // SAFETY: an open list over live buffers and a UAV of `target`.
            unsafe {
                l.CopyBufferRegion(&target, 0, &upload, 0, 16);
                l.ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE::default(), view, &target, &[9; 4], &[]);
            }
        }),
    );
    let _ = counts();
    if rig.begin_hold() != S_OK {
        return skipped("holds do not work here (work waited for piece by piece)");
    }
    let shared = Free((&rig, &lists));
    std::thread::scope(|scope| {
        let launch = scope.spawn(move || {
            let s = shared;
            let (rig, lists) = s.0;
            execute_all(&rig.host, lists);
        });
        assert!(
            until(Duration::from_secs(2), || tarpon_d3d12::TarponHoldState() == 2),
            "the held encoding came to wait for the release (on one thread)"
        );
        execute(&rig.staging, &copy_list_all(&rig.device, &mid, &upload));
        // SAFETY: plain queue and fence calls.
        unsafe { rig.staging.Signal(&rig.staging_fence, 1).expect("signal copies") };
        assert!(
            until(Duration::from_secs(10), || fence_value(&rig.staging_fence) >= 1),
            "the staging copy ran under the lent lock"
        );
        assert_eq!(rig.release(), S_OK);
        launch.join().expect("the launch thread");
    });
    let d = counts();
    assert_eq!(d[CUT], 0, "the submission was not cut");
    assert!(d[SERIAL_DRAIN] >= 1, "kept on one thread for its drain: {}", d[SERIAL_DRAIN]);
    assert!(d[DRAIN_BY + BY_CPU_CLEAR] >= 1, "counted by its reason, the CPU UAV clear");
    assert_eq!(d[OUT_OF_ORDER], 0);
    assert_eq!(tarpon_d3d12::TarponHoldState(), 0);
}

/// Control: the chain with no hold, in parts, ends as the staging copy wrote it.
#[test]
fn the_same_chain_without_a_hold_is_in_order_in_parts() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let upload = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    let first = buffer(&rig.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE);
    let out = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    let sentinel = 0xC000_0000u32;
    with_words(&upload, |w| w.iter_mut().enumerate().for_each(|(i, x)| *x = sentinel + i as u32));
    execute(&rig.staging, &copy_list_all(&rig.device, &first, &upload));
    // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
    unsafe { rig.staging.Signal(&rig.staging_fence, 1).expect("signal copies") };
    assert!(until(Duration::from_secs(10), || fence_value(&rig.staging_fence) >= 1));
    let (lists, _bufs) = chain(&rig.device, 12, &first, &out);
    execute_all(&rig.host, &lists);
    // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
    unsafe { rig.host.Signal(&rig.host_fence, 1).expect("signal held") };
    assert!(until(Duration::from_secs(10), || fence_value(&rig.host_fence) >= 1), "ran");
    let got = with_words(&out, |w| w.to_vec());
    let want: Vec<u32> = (0..WORDS as u32).map(|i| sentinel + i).collect();
    assert_eq!(got, want);
    let d = counts();
    assert_eq!(d[CUT], 0, "no hold, so nothing counted as cut under one");
}

const COUNTER: &str = r#"
RWStructuredBuffer<uint> marks : register(u0);
[numthreads(1, 1, 1)]
void main() {
    InterlockedAdd(marks[0], 1);
}
"#;

fn compile(source: &str) -> ID3DBlob {
    let (mut code, mut errors): (Option<ID3DBlob>, Option<ID3DBlob>) = (None, None);
    // SAFETY: the source and names live through the call.
    let made = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("park_parallel"),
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
    assert!(made.is_ok(), "the shader compiles");
    code.expect("bytecode")
}

/// A compute pipeline with one root UAV at register 0.
fn counter_pipeline(device: &ID3D12Device) -> (ID3D12RootSignature, ID3D12PipelineState) {
    let param = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_UAV,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: &param,
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    let code = compile(COUNTER);
    // SAFETY: plain D3D12 calls; the descriptions and blobs outlive them.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        tarpon_d3d12::D3D12SerializeVersionedRootSignature(&desc, &mut blob, std::ptr::null_mut())
            .ok()
            .expect("a root signature");
        let blob = blob.expect("a root signature");
        let root: ID3D12RootSignature = device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()),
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

fn dispatch_signature(device: &ID3D12Device) -> ID3D12CommandSignature {
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        ..Default::default()
    };
    let mut sig: Option<ID3D12CommandSignature> = None;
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
                &mut sig,
            )
            .expect("a command signature");
    }
    sig.expect("a command signature")
}

fn uav_buffer(device: &ID3D12Device) -> ID3D12Resource {
    buffer(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
}

/// Indirect dispatches (records on the GPU) do not keep a submission under a
/// park hold on one thread: 12 lists of two records of two groups each are
/// cut in parts and every group runs (48 adds). The same lists with a count
/// buffer stay on one thread, counted by their reason, and run all the same.
#[test]
fn indirect_dispatches_are_cut_under_a_park_hold_and_counted_ones_are_not() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let (root, pso) = counter_pipeline(&rig.device);
    let sig = dispatch_signature(&rig.device);
    let (marks, args, counts) = (uav_buffer(&rig.device), uav_buffer(&rig.device), uav_buffer(&rig.device));
    with_words(&args, |w| w[..6].copy_from_slice(&[2, 1, 1, 2, 1, 1]));
    with_words(&counts, |w| w[0] = 2);
    let _ = counts_drain();
    for with_count in [false, true] {
        for round in 1..=5u64 {
            with_words(&marks, |w| w[0] = 0);
            let lists: Vec<ID3D12GraphicsCommandList> = (0..12)
                .map(|_| {
                    list(&rig.device, D3D12_COMMAND_LIST_TYPE_DIRECT, |l| {
                        // SAFETY: an open list; buffers that outlive the run.
                        unsafe {
                            l.SetComputeRootSignature(&root);
                            l.SetPipelineState(&pso);
                            l.SetComputeRootUnorderedAccessView(0, marks.GetGPUVirtualAddress());
                            l.ExecuteIndirect(&sig, 2, &args, 0, with_count.then_some(&counts), 0);
                        }
                    })
                })
                .collect();
            if rig.begin_hold() != S_OK {
                return skipped("holds do not work here (work waited for piece by piece)");
            }
            execute_all(&rig.host, &lists);
            // SAFETY: plain queue and fence calls.
            unsafe { rig.host.Signal(&rig.host_fence, round + if with_count { 100 } else { 0 }).expect("signal") };
            assert_eq!(rig.release(), S_OK);
            let want = round + if with_count { 100 } else { 0 };
            assert!(until(Duration::from_secs(10), || fence_value(&rig.host_fence) >= want), "the lists ran");
            assert_eq!(with_words(&marks, |w| w[0]), 48, "every group ran (count {with_count}, round {round})");
        }
        let d = counts_drain();
        if with_count {
            assert_eq!(d[CUT], 0, "counted records keep it on one thread");
            assert!(d[DRAIN_BY + BY_COUNTED] >= 5, "counted by its reason: {}", d[DRAIN_BY + BY_COUNTED]);
        } else {
            assert!(d[CUT] >= 5, "cut in parts: {}", d[CUT]);
            assert_eq!(d[SERIAL_DRAIN], 0, "no drain reason for indirect dispatches");
        }
        assert_eq!(d[OUT_OF_ORDER], 0);
    }
}

fn counts_drain() -> [u64; 26] {
    counts()
}
