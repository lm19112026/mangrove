//! `TarponQueueWaitCpuOwnLane` (`TARPON_STAGE_WAIT_OWN_LANE=1` in tarpon-gpu):
//! a queue of lane 0 waits on the GPU for a fence only the CPU signals, on its
//! own lane alone, with lane-wide waits on (`TARPON_D3D12_CPU_WAIT_ALL_LANES=1`).
//! The landing's staging copies run on a compute queue (lane 1, no staging
//! lane) while the wait is pending; the CPU sees them complete, then signals
//! the landing. Run one at a time (GPU) with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p tarpon-d3d12 --test own_lane`.

#![cfg(windows)]

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

fn device() -> Option<ID3D12Device> {
    // Before the first device: the lanes read the switches once.
    // SAFETY: set before any other thread of this test reads the environment.
    unsafe {
        std::env::set_var("TARPON_ASYNC_QUEUE", "1");
        std::env::set_var("TARPON_D3D12_CPU_WAIT_ALL_LANES", "1");
        std::env::set_var("TARPON_D3D12_TILES", "1");
    }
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

/// A buffer of `len` bytes in a heap of `kind`.
fn buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    len: u64,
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
                    Width: len,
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

/// A 2-D texture in the default heap, in the copy-destination state.
fn texture(
    device: &ID3D12Device,
    size: u32,
    mips: u16,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
) -> ID3D12Resource {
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
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(size),
                    Height: size,
                    DepthOrArraySize: 1,
                    MipLevels: mips,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: flags,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut r,
            )
            .expect("a texture");
    }
    r.expect("a texture")
}

/// The location of subresource `sub` of `r`.
fn sub(r: &ID3D12Resource, sub: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location does not release.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: sub,
        },
    }
}

/// The location of `footprint` in buffer `r`.
fn placed(
    r: &ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location does not release.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: footprint,
        },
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

fn queue(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE, high: bool) -> ID3D12CommandQueue {
    // SAFETY: a plain D3D12 call.
    unsafe {
        device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: kind,
                Priority: if high {
                    D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0
                } else {
                    D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0
                },
                ..Default::default()
            })
            .expect("a queue")
    }
}

/// Runs `record` on `queue` (its list kind `kind`), signals `fence` at
/// `value`, and returns without waiting.
fn submit(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
    kind: D3D12_COMMAND_LIST_TYPE,
    fence: &ID3D12Fence,
    value: u64,
    record: impl FnOnce(&ID3D12GraphicsCommandList),
) {
    // SAFETY: plain D3D12 calls on live objects; the allocator is kept by
    // the list (ours keeps what it records).
    unsafe {
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, kind, &allocator, None)
            .expect("a list");
        record(&list);
        list.Close().expect("closed");
        std::mem::forget(allocator);
        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
        queue.Signal(fence, value).expect("signalled");
    }
}

fn wait(fence: &ID3D12Fence, value: u64) {
    let began = std::time::Instant::now();
    // SAFETY: our fence.
    while unsafe { fence.GetCompletedValue() } < value {
        assert!(began.elapsed().as_secs() < 20, "the work finished (value {value})");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}


const BIG: u32 = 512;

fn footprint() -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Width: BIG,
            Height: BIG,
            Depth: 1,
            RowPitch: BIG * 4,
        },
    }
}

fn fence(device: &ID3D12Device) -> ID3D12Fence {
    // SAFETY: a plain D3D12 call.
    unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence") }
}

fn fill(up: &ID3D12Resource, pattern: impl Fn(usize) -> u32) {
    // SAFETY: a mapped upload buffer of BIG*BIG*4 bytes.
    unsafe {
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("mapped");
        let words = std::slice::from_raw_parts_mut(p.cast::<u32>(), (BIG * BIG) as usize);
        for (i, w) in words.iter_mut().enumerate() {
            *w = pattern(i);
        }
        up.Unmap(0, None);
    }
}

fn wrong(back: &ID3D12Resource, pattern: impl Fn(usize) -> u32) -> usize {
    // SAFETY: the read-back buffer is mapped for the reads, inside it.
    unsafe {
        let mut p = std::ptr::null_mut();
        back.Map(0, None, Some(&mut p)).expect("mapped");
        let got = std::slice::from_raw_parts(p.cast::<u32>(), (BIG * BIG) as usize);
        let n = got.iter().enumerate().filter(|&(i, &g)| g != pattern(i)).count();
        back.Unmap(0, None);
        n
    }
}

/// The wait on lane 0 alone, or `None` where the Metal route has none.
fn own_wait(q: &ID3D12CommandQueue, f: &ID3D12Fence, v: u64) -> bool {
    // SAFETY: our queue and fence.
    let hr = unsafe { tarpon_d3d12::TarponQueueWaitCpuOwnLane(q.as_raw(), f.as_raw(), v) };
    if hr != windows::Win32::Foundation::S_OK {
        eprintln!("SKIPPED GPU TEST: queue waits for a CPU-signalled fence do not work here");
        return false;
    }
    true
}

/// The consumer behind the wait sees every texel of the landing's staging
/// copies, which run on a compute queue (lane 1) while the wait is pending
/// and are what the CPU waits for before it signals the landing: no cycle.
#[test]
fn a_consumer_behind_an_own_lane_wait_sees_the_landings_staging_copies() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let direct = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    let staging = queue(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE, false);
    // SAFETY: a plain call; the name tarpon-gpu gives its staging queue.
    unsafe { staging.SetName(windows::core::w!("texture staging queue")).unwrap() };
    let (f_direct, f_staging, landing) = (fence(&device), fence(&device), fence(&device));
    let bytes = u64::from(BIG * BIG * 4);
    let mut value = 0;
    for round in 0..12u32 {
        let up = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
        let tex = texture(&device, BIG, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
        let pattern = |i: usize| (i as u32).wrapping_mul(2246822519).wrapping_add(round + 1);
        fill(&up, pattern);
        let landing_value = u64::from(round) + 1;
        if !own_wait(&direct, &landing, landing_value) {
            return;
        }
        value += 1;
        submit(&device, &direct, D3D12_COMMAND_LIST_TYPE_DIRECT, &f_direct, value, |l| {
            // SAFETY: recording on live resources.
            unsafe { l.CopyTextureRegion(&placed(&back, footprint()), 0, 0, 0, &sub(&tex, 0), None) };
        });
        // The staging copies, committed after the wait (lane 1).
        submit(&device, &staging, D3D12_COMMAND_LIST_TYPE_COMPUTE, &f_staging, value, |l| {
            // SAFETY: recording on live resources.
            unsafe {
                l.CopyTextureRegion(&sub(&tex, 0), 0, 0, 0, &placed(&up, footprint()), None);
                l.ResourceBarrier(&[transition(
                    &tex,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
        });
        // The consumer must not have run: the landing is not signalled.
        std::thread::sleep(std::time::Duration::from_millis(20));
        // SAFETY: our fence.
        assert!(unsafe { f_direct.GetCompletedValue() } < value, "the consumer waits");
        // The staging runs although lane 0 stands at the wait.
        wait(&f_staging, value);
        // SAFETY: our fence.
        unsafe { landing.Signal(landing_value) }.expect("landed");
        wait(&f_direct, value);
        assert_eq!(wrong(&back, pattern), 0, "round {round}: texels not as staged");
    }
}

/// Lane-1 work committed after the landing is signalled is not held by an
/// earlier own-lane wait, and work on lane 0 behind the wait runs after the
/// landing only: a lane-1 job committed after the landing sees the texture
/// the staging wrote, and the wait left no hold on lane 1 (a second
/// consumer on lane 1 runs without any further signal).
#[test]
fn lane_one_after_the_landing_is_not_held_and_lane_zero_waits() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let direct = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    let lane1 = queue(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE, false);
    // SAFETY: a plain call; the name tarpon-gpu gives its staging queue.
    unsafe { lane1.SetName(windows::core::w!("texture staging queue")).unwrap() };
    let (f_direct, f_lane1, landing) = (fence(&device), fence(&device), fence(&device));
    let bytes = u64::from(BIG * BIG * 4);
    let up = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
    let tex = texture(&device, BIG, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
    let back0 = buffer(&device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    let pattern = |i: usize| (i as u32).wrapping_mul(2654435761).wrapping_add(7);
    fill(&up, pattern);
    if !own_wait(&direct, &landing, 1) {
        return;
    }
    submit(&device, &direct, D3D12_COMMAND_LIST_TYPE_DIRECT, &f_direct, 1, |l| {
        // SAFETY: recording on live resources.
        unsafe { l.CopyTextureRegion(&placed(&back0, footprint()), 0, 0, 0, &sub(&tex, 0), None) };
    });
    submit(&device, &lane1, D3D12_COMMAND_LIST_TYPE_COMPUTE, &f_lane1, 1, |l| {
        // SAFETY: recording on live resources.
        unsafe {
            l.CopyTextureRegion(&sub(&tex, 0), 0, 0, 0, &placed(&up, footprint()), None);
            l.ResourceBarrier(&[transition(
                &tex,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
    });
    wait(&f_lane1, 1);
    std::thread::sleep(std::time::Duration::from_millis(20));
    // SAFETY: our fence.
    assert!(unsafe { f_direct.GetCompletedValue() } < 1, "lane 0 waits for the landing");
    // SAFETY: our fence.
    unsafe { landing.Signal(1) }.expect("landed");
    wait(&f_direct, 1);
    assert_eq!(wrong(&back0, pattern), 0, "the consumer saw the staged texture");
    // After the landing: lane 1 runs on its own, with nothing left to wait for.
    let back1 = buffer(&device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    submit(&device, &lane1, D3D12_COMMAND_LIST_TYPE_COMPUTE, &f_lane1, 2, |l| {
        // SAFETY: recording on live resources.
        unsafe { l.CopyTextureRegion(&placed(&back1, footprint()), 0, 0, 0, &sub(&tex, 0), None) };
    });
    wait(&f_lane1, 2);
    assert_eq!(wrong(&back1, pattern), 0, "lane 1 after the landing");
}

static LANDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// tarpon-gpu's gate as `mapwait` has it: a mapping goes once the landing a
/// GPU wait was announced for has signalled.
unsafe extern "system" fn gate_until_landed(_wait: u32) -> u32 {
    let began = std::time::Instant::now();
    while !LANDED.load(std::sync::atomic::Ordering::Acquire) {
        if began.elapsed().as_secs() > 15 {
            return 1;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    1
}

const TILE: u64 = 64 << 10;

/// A tile mapping issued while the own-lane wait is pending waits on the CPU
/// (the mapping gate) and goes after the landing: no deadlock among the
/// mapping, the wait on lane 0 and the staging copies on lane 1, and the
/// copy after the mapping lands on the new tile.
#[test]
fn a_mapping_behind_an_own_lane_wait_waits_for_the_landing_and_does_not_deadlock() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    tarpon_d3d12::TarponSetMappingGate(Some(gate_until_landed));
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 4 * TILE,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: 4 * TILE,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
        },
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        ..Default::default()
    };
    let direct = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    let lane1 = queue(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE, false);
    // SAFETY: a plain call; the name tarpon-gpu gives its staging queue.
    unsafe { lane1.SetName(windows::core::w!("texture staging queue")).unwrap() };
    let mut heap: Option<ID3D12Heap> = None;
    let mut placed_res: Option<ID3D12Resource> = None;
    let mut reserved: Option<ID3D12Resource> = None;
    let mut cpu = std::ptr::null_mut();
    // SAFETY: plain D3D12 creation with output slots on this stack.
    let ok = unsafe {
        device.CreateHeap(&heap_desc, &mut heap).is_ok()
            && device
                .CreatePlacedResource(
                    heap.as_ref().unwrap(),
                    0,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut placed_res,
                )
                .is_ok()
            && placed_res.as_ref().unwrap().Map(0, None, Some(&mut cpu)).is_ok()
            && device
                .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
                .is_ok()
    };
    if !ok || cpu.is_null() {
        eprintln!("SKIPPED GPU TEST: no tiled resources here");
        return;
    }
    let (heap, reserved) = (heap.unwrap(), reserved.unwrap());
    let (f_lane1, landing) = (fence(&device), fence(&device));
    let up = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, TILE, D3D12_RESOURCE_STATE_GENERIC_READ);
    // SAFETY: a mapped upload buffer of one tile.
    unsafe {
        let mut p = std::ptr::null_mut();
        up.Map(0, None, Some(&mut p)).expect("mapped");
        let words = std::slice::from_raw_parts_mut(p.cast::<u32>(), (TILE / 4) as usize);
        for (i, w) in words.iter_mut().enumerate() {
            *w = (i as u32).wrapping_mul(2654435761) ^ 5;
        }
        up.Unmap(0, None);
    }
    if !own_wait(&direct, &landing, 1) {
        return;
    }
    let direct2 = direct.clone();
    let (reserved2, heap2) = (reserved.clone(), heap.clone());
    // The mapping thread: blocks in the gate until the landing.
    let mapper = std::thread::spawn(move || {
        let start = D3D12_TILED_RESOURCE_COORDINATE::default();
        let size = D3D12_TILE_REGION_SIZE {
            NumTiles: 1,
            ..Default::default()
        };
        let tile = 0u32;
        // SAFETY: arrays of one on this stack; live resources.
        unsafe {
            direct2.UpdateTileMappings(
                &reserved2,
                1,
                Some(&start),
                Some(&size),
                &heap2,
                1,
                None,
                Some(&tile),
                Some(&1),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    });
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(!mapper.is_finished(), "the mapping waits at the gate for the landing");
    // The landing's staging copy on lane 1 runs although the mapping waits.
    let scratch = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, TILE, D3D12_RESOURCE_STATE_COMMON);
    submit(&device, &lane1, D3D12_COMMAND_LIST_TYPE_COMPUTE, &f_lane1, 1, |l| {
        // SAFETY: recording on live resources.
        unsafe { l.CopyBufferRegion(&scratch, 0, &up, 0, TILE) };
    });
    wait(&f_lane1, 1);
    LANDED.store(true, std::sync::atomic::Ordering::Release);
    // SAFETY: our fence.
    unsafe { landing.Signal(1) }.expect("landed");
    mapper.join().expect("the mapping went");
    // A copy after the mapping lands on the new tile.
    submit(&device, &lane1, D3D12_COMMAND_LIST_TYPE_COMPUTE, &f_lane1, 2, |l| {
        // SAFETY: recording on live resources.
        unsafe { l.CopyBufferRegion(&reserved, 0, &up, 0, TILE) };
    });
    wait(&f_lane1, 2);
    // SAFETY: the heap's CPU memory, one tile.
    let got = unsafe { std::slice::from_raw_parts(cpu.cast::<u32>(), (TILE / 4) as usize) };
    let bad = got
        .iter()
        .enumerate()
        .filter(|&(i, &g)| g != (i as u32).wrapping_mul(2654435761) ^ 5)
        .count();
    assert_eq!(bad, 0, "the tile holds the staged words");
}

/// Lane 0 stands at a wait on an unsignalled fence; 40 batches on a compute
/// queue (lane 1), each with copies and a signal, all complete (no wait
/// reachable from a lane-1 commit waits for lane 0), then the landing goes
/// and the consumer runs.
#[test]
fn forty_lane_one_batches_complete_while_lane_zero_is_blocked() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    let direct = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    let lane1 = queue(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE, false);
    // SAFETY: a plain call; the name tarpon-gpu gives its staging queue.
    unsafe { lane1.SetName(windows::core::w!("texture staging queue")).unwrap() };
    let (f_direct, f_lane1, landing) = (fence(&device), fence(&device), fence(&device));
    let a = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 1 << 20, D3D12_RESOURCE_STATE_COMMON);
    let b = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 1 << 20, D3D12_RESOURCE_STATE_COMMON);
    if !own_wait(&direct, &landing, 1) {
        return;
    }
    submit(&device, &direct, D3D12_COMMAND_LIST_TYPE_DIRECT, &f_direct, 1, |l| {
        // SAFETY: recording on live resources.
        unsafe { l.CopyBufferRegion(&b, 0, &a, 0, 1 << 20) };
    });
    for v in 1..=40u64 {
        submit(&device, &lane1, D3D12_COMMAND_LIST_TYPE_COMPUTE, &f_lane1, v, |l| {
            // SAFETY: recording on live resources.
            unsafe { l.CopyBufferRegion(&a, 0, &b, 0, 1 << 16) };
        });
        wait(&f_lane1, v);
    }
    // SAFETY: our fence.
    assert!(unsafe { f_direct.GetCompletedValue() } < 1, "lane 0 still waits");
    // SAFETY: our fence.
    unsafe { landing.Signal(1) }.expect("landed");
    wait(&f_direct, 1);
}
