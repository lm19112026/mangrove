//! `TARPON_NOLANE_STAGE_PARK=1` (tarpon-gpu): without `TARPON_ASYNC_QUEUE=1`
//! the staging queue (a compute queue made at startup) and the host queue
//! share Metal lane 0 and run in the order their lists were submitted. The
//! order of a landing is then: the flights in the air, the landing's staging
//! copies (the landing waits for them on the CPU), the parked flight behind
//! the landing (committed only after it, with no GPU wait for the landing).
//! This test runs that order on our D3D12: flight N, an independent flight
//! beside it, the staging copies, then the flight that reads what the copies
//! wrote. The copies must finish while the flights before them stand (no
//! deadlock), and the parked flight must read the copied bytes.
//! Small buffers and copies only. Skipped where winemetal is not installed or
//! `TARPON_ASYNC_QUEUE=1` is set (`TARPON_TEST_NO_SKIP=1` fails instead).
//! Run with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p tarpon-d3d12 --test nolane_park`.

#![cfg(windows)]

use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

fn one_at_a_time() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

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

const WORDS: u64 = 16;

fn buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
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

/// Runs a list on `queue` copying word `from` of `src` to word `to` of `dst`.
fn copy(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    kind: D3D12_COMMAND_LIST_TYPE,
    (dst, to): (&ID3D12Resource, u64),
    (src, from): (&ID3D12Resource, u64),
) {
    // SAFETY: plain D3D12 calls on live objects; the allocator is kept by the
    // list (ours keeps what it records).
    unsafe {
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(kind).expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, kind, &allocator, None)
            .expect("a list");
        list.CopyBufferRegion(dst, to * 4, src, from * 4, 4);
        list.Close().expect("closed");
        std::mem::forget(allocator);
        queue.ExecuteCommandLists(&[list.cast().ok()]);
    }
}

fn reached(fence: &ID3D12Fence, value: u64, limit: Duration) -> bool {
    let start = Instant::now();
    // SAFETY: our fence.
    while unsafe { fence.GetCompletedValue() } < value {
        if start.elapsed() > limit {
            return false;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
    true
}

/// One landing, as `TARPON_NOLANE_STAGE_PARK=1` runs it.
fn one_landing(
    device: &ID3D12Device,
    host: &ID3D12CommandQueue,
    staging: &ID3D12CommandQueue,
    fences: (&ID3D12Fence, &ID3D12Fence),
    round: u64,
) {
    let (host_fence, staging_fence) = fences;
    let upload_a = buffer(device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let upload_b = buffer(device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    let mid = buffer(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    let dst = buffer(device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    with_words(&upload_a, |w| {
        for (i, word) in w.iter_mut().enumerate() {
            *word = 0x1000 + i as u32;
        }
    });
    let (hv, sv) = (round * 4, round);
    // SAFETY: plain queue and fence calls.
    unsafe {
        // Flight N: the flight in the air.
        copy(
            device,
            host,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            (&dst, 0),
            (&upload_a, 0),
        );
        host.Signal(host_fence, hv + 1).expect("signal N");
    }
    // The landing: the GPU is done with N; the landing's CPU writes follow.
    assert!(
        reached(host_fence, hv + 1, Duration::from_secs(10)),
        "flight N ran"
    );
    with_words(&upload_b, |w| {
        for (i, word) in w.iter_mut().enumerate() {
            *word = 0xB000_0000 + (round as u32) * 0x100 + i as u32;
        }
    });
    // A flight launched behind N that does not wait for the landing stays
    // ahead of the copies in lane 0.
    // SAFETY: plain queue and fence calls.
    unsafe {
        copy(
            device,
            host,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            (&dst, 1),
            (&upload_a, 1),
        );
        host.Signal(host_fence, hv + 2).expect("signal X");
        // The landing's staging copies, on the compute queue made at startup.
        copy(
            device,
            staging,
            D3D12_COMMAND_LIST_TYPE_COMPUTE,
            (&mid, 0),
            (&upload_b, 0),
        );
        staging.Signal(staging_fence, sv).expect("signal copies");
    }
    // The landing waits on the CPU for its copies: no GPU wait stands ahead
    // of them, so they come.
    assert!(
        reached(staging_fence, sv, Duration::from_secs(10)),
        "the staging copies finished behind the flights in the air (a GPU wait ahead of them would stall here)"
    );
    assert!(
        reached(host_fence, hv + 2, Duration::from_secs(10)),
        "the flight beside N ran"
    );
    // The landing is signalled: the parked flight is committed now, with no
    // GPU wait, and reads what the copies wrote.
    // SAFETY: plain queue and fence calls.
    unsafe {
        copy(
            device,
            host,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            (&dst, 2),
            (&mid, 0),
        );
        host.Signal(host_fence, hv + 3).expect("signal N+1");
    }
    assert!(
        reached(host_fence, hv + 3, Duration::from_secs(10)),
        "the parked flight ran"
    );
    let got = with_words(&dst, |w| (w[0], w[1], w[2]));
    assert_eq!(got.0, 0x1000, "flight N's copy");
    assert_eq!(got.1, 0x1001, "the flight beside N");
    assert_eq!(
        got.2,
        0xB000_0000 + (round as u32) * 0x100,
        "the parked flight reads the bytes the staging copies wrote"
    );
}

#[test]
fn staging_copies_between_flights_on_lane_zero_finish_and_the_parked_flight_reads_them() {
    let _one = one_at_a_time();
    if std::env::var("TARPON_ASYNC_QUEUE").is_ok_and(|v| v == "1") {
        return skipped("TARPON_ASYNC_QUEUE=1: the staging queue has a lane of its own");
    }
    let Some(device) = device() else {
        return skipped("no Metal device");
    };
    // SAFETY: plain D3D12 calls.
    let (host, staging, host_fence, staging_fence) = unsafe {
        let host: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .expect("host queue");
        // Made first, before any work is in flight, as `init_eager` does.
        let staging: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                ..Default::default()
            })
            .expect("staging queue");
        let host_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        let staging_fence: ID3D12Fence =
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
        (host, staging, host_fence, staging_fence)
    };
    for round in 1..=40 {
        one_landing(&device, &host, &staging, (&host_fence, &staging_fence), round);
    }
}
