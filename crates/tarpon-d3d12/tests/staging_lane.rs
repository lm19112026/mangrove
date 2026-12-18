//! The staging lane (`TARPON_STAGING_LANE=1`, `lanes::STAGING`): a third
//! Metal queue for a high-priority compute queue, next to the first and the
//! compute lane (`TARPON_ASYNC_QUEUE=1`). Its first use makes its residency
//! set from everything the first lane's set holds (thousands of allocations
//! in the title), and its copies run beside the first lane's work with no
//! GPU ordering between them. The test makes many allocations first, then
//! the three queues, copies buffers into a texture on the staging queue while
//! the first queue copies too, reads the texture back and checks every byte.
//! A hang or a fault at the lane's first use fails it. Small copies only.
//! Skipped where winemetal is not installed. Run one at a time (GPU) with the
//! Metal route's Wine, with `TARPON_ASYNC_QUEUE=1 TARPON_STAGING_LANE=1`:
//! `tools/macos/test-wine.sh -p tarpon-d3d12 --test staging_lane`.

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
        std::env::set_var("TARPON_STAGING_LANE", "1");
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

const SIZE: u32 = 64;
const TEXELS: usize = (SIZE * SIZE) as usize;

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

#[test]
fn staging_copies_on_the_third_queue_beside_the_first() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    // Many allocations first: the staging lane's set is made from them.
    let ballast: Vec<ID3D12Resource> = (0..3000)
        .map(|_| buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 4096, D3D12_RESOURCE_STATE_COMMON))
        .collect();
    let direct = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    let compute = queue(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE, false);
    let staging = queue(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    // SAFETY: plain D3D12 calls.
    let (f_direct, f_compute, f_staging): (ID3D12Fence, ID3D12Fence, ID3D12Fence) = unsafe {
        (
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence"),
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence"),
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence"),
        )
    };
    let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Width: SIZE,
            Height: SIZE,
            Depth: 1,
            RowPitch: SIZE * 4,
        },
    };
    let scratch = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 1 << 20, D3D12_RESOURCE_STATE_COMMON);
    let scratch2 = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, 1 << 20, D3D12_RESOURCE_STATE_COMMON);
    let mut value = 0;
    // Rounds: the first queue copies buffers while the staging queue
    // copies a new upload into the texture.
    for round in 0..40u32 {
        let up = buffer(
            &device,
            D3D12_HEAP_TYPE_UPLOAD,
            u64::from(SIZE * SIZE * 4),
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let tex = texture(&device, SIZE, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let back = buffer(
            &device,
            D3D12_HEAP_TYPE_READBACK,
            u64::from(SIZE * SIZE * 4),
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        // SAFETY: a mapped upload buffer of SIZE*SIZE*4 bytes.
        unsafe {
            let mut p = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p)).expect("mapped");
            let words = std::slice::from_raw_parts_mut(p.cast::<u32>(), TEXELS);
            for (i, w) in words.iter_mut().enumerate() {
                *w = (i as u32).wrapping_mul(2654435761).wrapping_add(round);
            }
            up.Unmap(0, None);
        }
        value += 1;
        // The first queue: copies inside buffers, as the world's work does.
        submit(&device, &direct, D3D12_COMMAND_LIST_TYPE_DIRECT, &f_direct, value, |l| {
            // SAFETY: recording on live resources.
            unsafe { l.CopyBufferRegion(&scratch2, 0, &scratch, 0, 1 << 20) };
        });
        // The compute lane: the same.
        submit(&device, &compute, D3D12_COMMAND_LIST_TYPE_COMPUTE, &f_compute, value, |l| {
            // SAFETY: recording on live resources.
            unsafe { l.CopyBufferRegion(&scratch, 0, &scratch2, 0, 1 << 19) };
        });
        // The staging lane: the upload into the texture, left readable.
        submit(&device, &staging, D3D12_COMMAND_LIST_TYPE_COMPUTE, &f_staging, value, |l| {
            // SAFETY: recording on live resources.
            unsafe {
                l.CopyTextureRegion(&sub(&tex, 0), 0, 0, 0, &placed(&up, footprint), None);
                l.ResourceBarrier(&[transition(
                    &tex,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
        });
        wait(&f_staging, value);
        // Read back on the first queue, behind the staging copy (its fence
        // reached on the CPU).
        value += 1;
        submit(&device, &direct, D3D12_COMMAND_LIST_TYPE_DIRECT, &f_direct, value, |l| {
            // SAFETY: recording on live resources.
            unsafe { l.CopyTextureRegion(&placed(&back, footprint), 0, 0, 0, &sub(&tex, 0), None) };
        });
        wait(&f_direct, value);
        // SAFETY: the read-back buffer is mapped for the reads, inside it.
        unsafe {
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).expect("mapped");
            let got = std::slice::from_raw_parts(p.cast::<u32>(), TEXELS);
            for (i, &g) in got.iter().enumerate() {
                assert_eq!(
                    g,
                    (i as u32).wrapping_mul(2654435761).wrapping_add(round),
                    "round {round}, texel {i}"
                );
            }
            back.Unmap(0, None);
        }
        wait(&f_compute, value - 1);
    }
    drop(ballast);
}

/// A consumer on the first queue waits on the GPU for a fence only the CPU
/// signals, every lane's later work held (`TARPON_D3D12_CPU_WAIT_ALL_LANES=1`,
/// as tarpon-gpu's flights behind a landing). The landing's staging copies
/// run on the staging queue; the CPU sees them complete (the fence the
/// staging queue signals), then signals the landing fence. The consumer
/// copies the texture out and must see all of it: nothing the consumer
/// reads is half written when the landing value is signalled.
#[test]
fn a_consumer_behind_a_landing_sees_what_the_staging_lane_wrote() {
    // SAFETY: set before the first device of this process is made.
    unsafe { std::env::set_var("TARPON_D3D12_CPU_WAIT_ALL_LANES", "1") };
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    const BIG: u32 = 1024;
    let direct = queue(&device, D3D12_COMMAND_LIST_TYPE_DIRECT, false);
    let _compute = queue(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE, false);
    let staging = queue(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    // SAFETY: plain D3D12 calls.
    let (f_direct, f_staging, landing): (ID3D12Fence, ID3D12Fence, ID3D12Fence) = unsafe {
        (
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence"),
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence"),
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence"),
        )
    };
    let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Width: BIG,
            Height: BIG,
            Depth: 1,
            RowPitch: BIG * 4,
        },
    };
    let bytes = u64::from(BIG * BIG * 4);
    let mut value = 0;
    for round in 0..12u32 {
        let up = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
        let tex = texture(&device, BIG, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE);
        let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
        let pattern = |i: usize| (i as u32).wrapping_mul(2246822519).wrapping_add(round + 1);
        // SAFETY: a mapped upload buffer of `bytes` bytes.
        unsafe {
            let mut p = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p)).expect("mapped");
            let words = std::slice::from_raw_parts_mut(p.cast::<u32>(), (BIG * BIG) as usize);
            for (i, w) in words.iter_mut().enumerate() {
                *w = pattern(i);
            }
            up.Unmap(0, None);
        }
        let landing_value = u64::from(round) + 1;
        // The consumer: waits for the landing on the GPU, then reads.
        // SAFETY: our queue and fence.
        let hr = unsafe {
            tarpon_d3d12::TarponQueueWaitCpu(direct.as_raw(), landing.as_raw(), landing_value)
        };
        if hr != windows::Win32::Foundation::S_OK {
            eprintln!("SKIPPED GPU TEST: queue waits for a CPU-signalled fence do not work here");
            return;
        }
        value += 1;
        submit(&device, &direct, D3D12_COMMAND_LIST_TYPE_DIRECT, &f_direct, value, |l| {
            // SAFETY: recording on live resources.
            unsafe { l.CopyTextureRegion(&placed(&back, footprint), 0, 0, 0, &sub(&tex, 0), None) };
        });
        // The landing's staging, on the staging lane.
        submit(&device, &staging, D3D12_COMMAND_LIST_TYPE_COMPUTE, &f_staging, value, |l| {
            // SAFETY: recording on live resources.
            unsafe {
                l.CopyTextureRegion(&sub(&tex, 0), 0, 0, 0, &placed(&up, footprint), None);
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
        // The CPU sees the staging complete, then lands.
        wait(&f_staging, value);
        // SAFETY: our fence.
        unsafe { landing.Signal(landing_value) }.expect("landed");
        wait(&f_direct, value);
        // SAFETY: the read-back buffer is mapped for the reads, inside it.
        unsafe {
            let mut p = std::ptr::null_mut();
            back.Map(0, None, Some(&mut p)).expect("mapped");
            let got = std::slice::from_raw_parts(p.cast::<u32>(), (BIG * BIG) as usize);
            let wrong = got.iter().enumerate().filter(|&(i, &g)| g != pattern(i)).count();
            assert_eq!(wrong, 0, "round {round}: texels not as staged");
            back.Unmap(0, None);
        }
    }
}

const TILE: u64 = 64 << 10;

unsafe extern "system" fn open_gate(_wait: u32) -> u32 {
    1
}

/// Tiles mapped after the staging lane exists, and written by it: a
/// reserved buffer's tile is mapped onto a heap tile on the first queue,
/// and a copy into that tile is submitted on the staging queue at once
/// (nothing waits between them on the CPU). A mapping orders the staging
/// lane (with tarpon-gpu's gate set, `TARPON_PIPELAND=mapwait`), so the copy
/// lands on the new tile: the heap's CPU memory holds the bytes.
#[test]
fn staging_copies_after_a_mapping_land_on_the_new_tile() {
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    // tarpon-gpu's gate (always open): mappings then order the staging lane.
    if std::env::var_os("TARPON_TEST_NO_GATE").is_none() {
        tarpon_d3d12::TarponSetMappingGate(Some(open_gate));
    }
    const TILES: u64 = 24;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: TILES * TILE,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: TILES * TILE,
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
    let _compute = queue(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE, false);
    let staging = queue(&device, D3D12_COMMAND_LIST_TYPE_COMPUTE, true);
    let mut heap: Option<ID3D12Heap> = None;
    let mut placed: Option<ID3D12Resource> = None;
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
                    &mut placed,
                )
                .is_ok()
            && placed.as_ref().unwrap().Map(0, None, Some(&mut cpu)).is_ok()
            && device
                .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut reserved)
                .is_ok()
    };
    if !ok || cpu.is_null() {
        eprintln!("SKIPPED GPU TEST: no tiled resources here");
        return;
    }
    let (heap, reserved) = (heap.unwrap(), reserved.unwrap());
    // SAFETY: plain D3D12 calls.
    let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence") };
    let up = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, TILE, D3D12_RESOURCE_STATE_GENERIC_READ);
    let mut value = 0;
    for tile in 0..TILES as u32 {
        let pattern = |i: usize| (i as u32).wrapping_mul(2654435761) ^ (tile + 1);
        // SAFETY: a mapped upload buffer of one tile.
        unsafe {
            let mut p = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p)).expect("mapped");
            let words = std::slice::from_raw_parts_mut(p.cast::<u32>(), (TILE / 4) as usize);
            for (i, w) in words.iter_mut().enumerate() {
                *w = pattern(i);
            }
            up.Unmap(0, None);
        }
        let start = D3D12_TILED_RESOURCE_COORDINATE {
            X: tile,
            ..Default::default()
        };
        let size = D3D12_TILE_REGION_SIZE {
            NumTiles: 1,
            ..Default::default()
        };
        // SAFETY: arrays of one on this stack; live resources.
        unsafe {
            direct.UpdateTileMappings(
                &reserved,
                1,
                Some(&start),
                Some(&size),
                &heap,
                1,
                None,
                Some(&tile),
                Some(&1),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        value += 1;
        let at = u64::from(tile) * TILE;
        submit(&device, &staging, D3D12_COMMAND_LIST_TYPE_COMPUTE, &fence, value, |l| {
            // SAFETY: recording on live resources.
            unsafe { l.CopyBufferRegion(&reserved, at, &up, 0, TILE) };
        });
        wait(&fence, value);
        // SAFETY: the heap's CPU memory, `TILES` tiles.
        let got = unsafe {
            std::slice::from_raw_parts(cpu.cast::<u32>().add((at / 4) as usize), (TILE / 4) as usize)
        };
        let wrong = got.iter().enumerate().filter(|&(i, &g)| g != pattern(i)).count();
        assert_eq!(wrong, 0, "tile {tile}: words not as staged");
    }
    drop(direct);
}
