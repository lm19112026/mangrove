//! `TARPON_PARK_HELD` (tarpon-gpu): a flight parked behind a landing is
//! encoded now under a hold (`TarponExecuteHeldParked`) and committed at the
//! landing's release (`TarponReleaseParked`). The landing's staging copies,
//! on the staging queue, go past the hold and run before the held flight;
//! an encoding that waits for the release (a drain) lends the encoder lock
//! to the staging batch and the release. Small buffers and copies only.
//! Skipped where winemetal is not installed (`TARPON_TEST_NO_SKIP=1` fails
//! instead). Holds are one for the process: the tests take turns. Run with
//! the Metal route's Wine: `tools/macos/test-wine.sh -p tarpon-d3d12 --test park_held`.

#![cfg(windows)]

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows::Win32::Foundation::S_OK;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, w};

fn one_at_a_time() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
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

/// N in the air, a parked flight encoded under a hold, the landing's staging
/// copies past the hold, the release: the held flight runs after the copies
/// and reads what they wrote; before the release it did not run.
#[test]
fn staging_copies_go_past_a_parked_hold_and_the_held_flight_reads_them() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let upload_a = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    let upload_b = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    let mid = buffer(&rig.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE);
    let dst = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    with_words(&upload_a, |w| w.iter_mut().enumerate().for_each(|(i, x)| *x = 0x1000 + i as u32));
    for round in 1..=20u64 {
        let hv = round * 4;
        // Flight N in the air.
        execute(&rig.host, &copy_list(&rig.device, D3D12_COMMAND_LIST_TYPE_DIRECT, (&dst, 0), (&upload_a, 0)));
        // SAFETY: plain queue and fence calls.
        unsafe { rig.host.Signal(&rig.host_fence, hv + 1).expect("signal N") };
        if rig.begin_hold() != S_OK {
            return skipped("holds do not work here (work waited for piece by piece)");
        }
        assert_eq!(tarpon_d3d12::TarponHoldState(), 1);
        // The parked flight, encoded now, held.
        execute(&rig.host, &copy_list(&rig.device, D3D12_COMMAND_LIST_TYPE_DIRECT, (&dst, 2), (&mid, 0)));
        // SAFETY: plain queue and fence calls.
        unsafe { rig.host.Signal(&rig.host_fence, hv + 2).expect("signal parked") };
        // The landing: CPU writes, then its staging copies on the staging queue.
        assert!(until(Duration::from_secs(10), || fence_value(&rig.host_fence) > hv), "N ran");
        with_words(&upload_b, |w| w.iter_mut().enumerate().for_each(|(i, x)| *x = 0xB000_0000 + (round as u32) * 0x100 + i as u32));
        execute(&rig.staging, &copy_list(&rig.device, D3D12_COMMAND_LIST_TYPE_COMPUTE, (&mid, 0), (&upload_b, 0)));
        // SAFETY: plain queue and fence calls.
        unsafe { rig.staging.Signal(&rig.staging_fence, round).expect("signal copies") };
        assert!(
            until(Duration::from_secs(10), || fence_value(&rig.staging_fence) >= round),
            "the staging copies went past the hold"
        );
        std::thread::sleep(Duration::from_millis(5));
        assert!(fence_value(&rig.host_fence) < hv + 2, "the held flight did not run before the release");
        assert_eq!(rig.release(), S_OK, "released by the caller");
        assert!(until(Duration::from_secs(10), || fence_value(&rig.host_fence) >= hv + 2), "the held flight ran");
        assert_eq!(with_words(&dst, |w| (w[0], w[2])), (0x1000, 0xB000_0000 + (round as u32) * 0x100), "commit order: N, the copies, the held flight");
        assert_eq!(tarpon_d3d12::TarponHoldState(), 0);
    }
}

/// A held encoding that needs a drain (a CPU UAV clear) waits for the
/// release with the encoder lock; the staging copies and the release still
/// get through (the lock is lent), no deadlock.
#[test]
fn a_waiter_in_the_hold_lends_the_lock_to_the_staging_batch_and_the_release() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    let upload = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    let mid = buffer(&rig.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_NONE);
    let dst = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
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
    let draining = list(&rig.device, D3D12_COMMAND_LIST_TYPE_DIRECT, |l| {
        // SAFETY: an open list over live buffers and a UAV of `target`.
        unsafe {
            l.CopyBufferRegion(&target, 0, &upload, 0, 16);
            l.ClearUnorderedAccessViewUint(D3D12_GPU_DESCRIPTOR_HANDLE::default(), view, &target, &[9; 4], &[]);
        }
    });
    if rig.begin_hold() != S_OK {
        return skipped("holds do not work here (work waited for piece by piece)");
    }
    let shared = Free((&rig, &draining));
    std::thread::scope(|scope| {
        let launch = scope.spawn(move || {
            let s = shared;
            let (rig, l) = s.0;
            execute(&rig.host, l);
        });
        assert!(
            until(Duration::from_secs(2), || tarpon_d3d12::TarponHoldState() == 2),
            "the held encoding came to wait for the release"
        );
        // The landing's staging copies need the encoder lock the waiter holds.
        execute(&rig.staging, &copy_list(&rig.device, D3D12_COMMAND_LIST_TYPE_COMPUTE, (&mid, 0), (&upload, 0)));
        // SAFETY: plain queue and fence calls.
        unsafe { rig.staging.Signal(&rig.staging_fence, 1).expect("signal copies") };
        assert!(
            until(Duration::from_secs(10), || fence_value(&rig.staging_fence) >= 1),
            "the staging copies ran under the lent lock"
        );
        let started = Instant::now();
        assert_eq!(rig.release(), S_OK);
        assert!(started.elapsed() < Duration::from_secs(5), "the release did not wait for the waiter");
        launch.join().expect("the launch thread");
    });
    execute(&rig.host, &copy_list(&rig.device, D3D12_COMMAND_LIST_TYPE_DIRECT, (&dst, 0), (&mid, 0)));
    // SAFETY: plain queue and fence calls.
    unsafe { rig.host.Signal(&rig.host_fence, 1).expect("signal") };
    assert!(until(Duration::from_secs(10), || fence_value(&rig.host_fence) >= 1));
    assert_eq!(with_words(&dst, |w| w[0]), 0x77, "the copies' bytes");
    assert_eq!(tarpon_d3d12::TarponHoldState(), 0);
}

/// The bug's shape: a park hold begun on the host queue A while the landing's
/// staging work comes from a queue B our D3D12 does not know as the staging
/// queue, so it is held behind A's flight. The watchdog's recover release
/// commits what other queues sent first (B's copy and signal) and the held
/// flight after, as the old flow's order was; the old release committed A
/// first. B's copy writes 2, A's writes 1 into the same word: A last gives 1.
#[test]
fn the_recover_release_commits_other_queues_work_before_the_held_flight() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    // SAFETY: plain D3D12 calls.
    let (other, other_fence) = unsafe {
        let q: ID3D12CommandQueue = rig
            .device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("a queue");
        let f: ID3D12Fence = rig.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
        (q, f)
    };
    let one = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    let two = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
    let dst = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
    with_words(&one, |w| w.fill(1));
    with_words(&two, |w| w.fill(2));
    let _ = tarpon_d3d12_counts();
    if rig.begin_hold() != S_OK {
        return skipped("holds do not work here (work waited for piece by piece)");
    }
    // The held flight on A.
    execute(&rig.host, &copy_list(&rig.device, D3D12_COMMAND_LIST_TYPE_DIRECT, (&dst, 0), (&one, 0)));
    // SAFETY: plain queue and fence calls.
    unsafe { rig.host.Signal(&rig.host_fence, 1).expect("signal A") };
    // Work of the unregistered queue B: held behind A's.
    execute(&other, &copy_list(&rig.device, D3D12_COMMAND_LIST_TYPE_COMPUTE, (&dst, 0), (&two, 0)));
    // SAFETY: plain queue and fence calls.
    unsafe { other.Signal(&other_fence, 1).expect("signal B") };
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(fence_value(&other_fence), 0, "B's signal is held behind the hold");
    assert_eq!(fence_value(&rig.host_fence), 0);
    // SAFETY: our queue.
    assert_eq!(unsafe { tarpon_d3d12::TarponReleaseParkedRecover(rig.host.as_raw()) }, S_OK);
    assert!(until(Duration::from_secs(10), || fence_value(&rig.host_fence) >= 1 && fence_value(&other_fence) >= 1));
    assert_eq!(with_words(&dst, |w| w[0]), 1, "B's copy committed first, the held flight last");
    let d = tarpon_d3d12_counts();
    assert!(d[6] >= 2, "B's batch and signal counted as foreign: {}", d[6]);
    assert_eq!(d[7], 1, "one recovered hold");
    assert_eq!(tarpon_d3d12::TarponHoldState(), 0);
}

/// `TarponSetStagingQueue` registers the queue with no `SetName`, so a hold
/// lets its work past, and `TarponParkHeldReady` no longer answers 3.
#[test]
fn set_staging_queue_registers_without_a_name() {
    let _one = one_at_a_time();
    let Some(rig) = Rig::new() else {
        return skipped("no Metal device");
    };
    // SAFETY: plain D3D12 calls and our exports.
    unsafe {
        let q: ID3D12CommandQueue = rig
            .device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("a queue");
        assert_eq!(tarpon_d3d12::TarponIsStagingQueue(q.as_raw()), 0, "not registered yet");
        assert_eq!(tarpon_d3d12::TarponSetStagingQueue(q.as_raw()), S_OK);
        assert_eq!(tarpon_d3d12::TarponIsStagingQueue(q.as_raw()), 1);
        assert_ne!(tarpon_d3d12::TarponParkHeldReady(), 3);
        // The rig's own staging queue is not the registered one now.
        assert_eq!(tarpon_d3d12::TarponIsStagingQueue(rig.staging.as_raw()), 0);
    }
}

fn tarpon_d3d12_counts() -> [u64; 26] {
    let mut d = [0u64; 26];
    // SAFETY: 26 writable values.
    unsafe { tarpon_d3d12::TarponParkHeldCounts(d.as_mut_ptr()) };
    d
}
