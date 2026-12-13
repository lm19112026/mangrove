//! Tiles on our D3D12 (`MANGROVE_D3D12_TILES=1`, `src/tiles.rs`): heaps of
//! CPU-visible memory (`D3D12_HEAP_TYPE_CUSTOM`, write-back, L0) with
//! buffers placed in them and mapped, and reserved buffers whose 64 KiB
//! tiles `UpdateTileMappings` and `CopyTileMappings` map onto those heaps,
//! in queue order with `ExecuteCommandLists`. What D3D12 promises of them
//! and what Mangrove's physical tiles (`mangrove_gpu::tiled`) rely on:
//!
//! - a placed buffer's `Map` is the heap's memory at its offset, so buffers
//!   placed over the same bytes see each other's CPU writes; a new heap
//!   reads zeros;
//! - a reserved buffer reads the heap tiles it maps, in any order and from
//!   any heaps, at one GPU address for its life, and the CPU reads at the
//!   heap's address what the GPU wrote through it, and the other way round;
//! - a mapping is seen by work submitted after it, lists recorded before
//!   it included, and never by work submitted before it, even while that
//!   work still runs, and 400 remaps pipelined with reads of the same
//!   window keep their order (the ordering trap of the spike on #1013:
//!   Metal 4's mapping
//!   queue must wait for the reads before it); a NO_HAZARD mapping of
//!   tiles no work in flight reads may overlap that work but is seen by the
//!   next submission;
//! - `UpdateTileMappings` takes every form of its arguments (regions with
//!   no size, a range with no count, SKIP, REUSE_SINGLE_TILE over a range
//!   of many tiles, NULL ranges);
//! - one heap tile mapped at two offsets: a write through one is read
//!   through the other once the writer's submission is done. Within a
//!   submission Metal keeps the two GPU addresses apart (the spike's B4:
//!   stale, barriers or not), so that is printed, never asserted;
//! - tiles mapped to nothing (never mapped, or mapped NULL) read zeros, and
//!   a write there reaches no heap tile. Metal's unmap is not reliable (the
//!   spike's B5: the GPU kept the old tile), so a NULL mapping is a tile of
//!   zeros; with tier 2 a write there must also be dropped;
//! - reserved buffers of any flags and size are made (with private
//!   storage: a shared placement sparse buffer aborts the process) or
//!   refused with an error;
//! - `CopyTileMappings` copies mappings (overlapping ones as if through a
//!   temporary), and `GetResourceTiling` counts 64 KiB tiles;
//! - shaders reach reserved and placed buffers through views and root
//!   views by GPU address, and views made before a remap read the new
//!   tiles in the next submission.
//!
//! Copies only, except two dispatches of one group of 64 threads with no
//! loop, inside their buffers: nothing that could fault or spin.
//!
//! `MANGROVE_D3D12_TILES` is set to 1 for the run unless the runner sets it;
//! `MANGROVE_D3D12_TILES=0` runs only the checks that the switch off leaves
//! everything as it was. The Wine's `mangrovemsc.so` must have the tile
//! thunks (`mangrove_msc_tiles`); without them the device reports no tiled
//! resources and the tests are skipped (`MANGROVE_TEST_NO_SKIP=1` fails
//! them instead). The tests with a device run one at a time. Run with the
//! Metal route's Wine:
//! `WINE=…/target/wine-cx-metal/bin/wine tools/macos/test-wine.sh -p mangrove-d3d12 --test tiles`.

#![cfg(windows)]

use std::cell::Cell;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

/// A D3D12 tile, and the unit of `UpdateTileMappings` for buffers.
const TILE: usize = 64 << 10;
const T: u64 = TILE as u64;
/// 32-bit words in a tile.
const WORDS: usize = TILE / 4;

/// Whether this run tests the switch on: `MANGROVE_D3D12_TILES` is set to 1
/// for it unless the runner set it.
fn switch_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("MANGROVE_D3D12_TILES") {
        None => {
            // SAFETY: every test asks this first, before it makes a device
            // or anything else that reads the environment; the lock holds
            // the others back until it is set.
            unsafe { std::env::set_var("MANGROVE_D3D12_TILES", "1") };
            true
        }
        Some(v) => v != "0",
    })
}

/// A skipped test, which `MANGROVE_TEST_NO_SKIP=1` turns into a failure.
fn skip<T>(why: &str) -> Option<T> {
    if std::env::var("MANGROVE_TEST_NO_SKIP").is_ok_and(|v| v == "1") {
        panic!("skipped ({why}) with MANGROVE_TEST_NO_SKIP=1");
    }
    eprintln!("{why}: skipped");
    None
}

/// The word at `k` of a tile tagged `tag`.
fn word(tag: u32, k: usize) -> u32 {
    tag.wrapping_add(k as u32)
}

/// Tag of heap tile `t` of heap `h`.
fn tag(h: u32, t: usize) -> u32 {
    0xa000_0000 | (h << 24) | ((t as u32) << 16)
}

/// Writes tile `t` of `cpu` (a heap's memory) with words `tag + k`.
fn fill(cpu: *mut u8, t: usize, tag: u32) {
    // SAFETY: the callers' mapped heap memory, holding tile `t`.
    let words = unsafe { std::slice::from_raw_parts_mut(cpu.add(t * TILE).cast::<u32>(), WORDS) };
    for (k, w) in words.iter_mut().enumerate() {
        *w = word(tag, k);
    }
}

/// The words of `bytes` (whole words).
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// Asserts that `got` (words from word `from` of a tile) is a tile tagged `tag`.
#[track_caller]
fn expect_tile(got: &[u32], tag: u32, from: usize, what: &str) {
    for (k, &w) in got.iter().enumerate() {
        assert_eq!(
            w,
            word(tag, from + k),
            "{what}: word {} of the tile",
            from + k
        );
    }
}

/// The word at byte `byte` of `cpu` (mapped memory).
fn read_word(cpu: *const u8, byte: usize) -> u32 {
    // SAFETY: the callers' mapped memory, holding the word.
    unsafe { cpu.add(byte).cast::<u32>().read_volatile() }
}

fn write_word(cpu: *mut u8, byte: usize, w: u32) {
    // SAFETY: as above, writable.
    unsafe { cpu.add(byte).cast::<u32>().write_volatile(w) };
}

fn buffer_desc(len: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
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
    }
}

/// CPU-visible GPU memory as `mangrove_gpu::alias::PhysicalHeap` asks for it.
fn heap_desc(len: u64) -> D3D12_HEAP_DESC {
    D3D12_HEAP_DESC {
        SizeInBytes: len,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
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
                // SAFETY: a borrowed interface pointer, never released
                // through the barrier (it is in a `ManuallyDrop`).
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A recorded list and the allocator it keeps.
struct Rec {
    _allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
}

/// Our device, a queue, a fence and an event to wait on.
struct Kit {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: Cell<u64>,
    event: HANDLE,
    /// One kit at a time ([`ONE`]); dropped last.
    _one: std::sync::MutexGuard<'static, ()>,
}

/// Tests with a kit run one at a time, also under the default test
/// threads: a write into a NULL tile reaches mangrovemsc's zero page, which
/// every NULL tile of the process shows (tier 1), so one test's write
/// would show in another's NULL tiles.
static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

impl Drop for Kit {
    fn drop(&mut self) {
        // SAFETY: our event.
        unsafe {
            let _ = CloseHandle(self.event);
        }
    }
}

/// Our device, or `None` where Metal is not reachable (skipped).
fn device() -> Option<ID3D12Device> {
    switch_on();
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
    if hr.is_err() || out.is_null() {
        return skip("no Metal device (winemetal not installed)");
    }
    // SAFETY: on success `out` is an ID3D12Device we own.
    Some(unsafe { ID3D12Device::from_raw(out) })
}

/// The tiled-resources tier the device reports.
fn tier(device: &ID3D12Device) -> D3D12_TILED_RESOURCES_TIER {
    let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: the structure the feature names, of its size.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut o).cast(),
                size_of_val(&o) as u32,
            )
            .expect("D3D12_OPTIONS");
    }
    o.TiledResourcesTier
}

impl Kit {
    /// The kit, with the switch on; `None` with it off.
    fn base() -> Option<Kit> {
        if !switch_on() {
            eprintln!("MANGROVE_D3D12_TILES=0: only the switch-off check runs");
            return None;
        }
        let one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let device = device()?;
        // SAFETY: plain creation.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                .expect("a queue");
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("a fence");
            let event = CreateEventW(None, false, false, None).expect("an event");
            Some(Kit {
                device,
                queue,
                fence,
                value: Cell::new(0),
                event,
                _one: one,
            })
        }
    }

    /// The kit for heaps and placed buffers: skipped where heaps are
    /// refused and there are no tiled resources either (a mangrovemsc with
    /// no tile thunks); a failure where there are.
    fn heaps() -> Option<Kit> {
        let k = Kit::base()?;
        if let Err(e) = k.try_heap(1) {
            if k.tier() == D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED {
                return skip(&format!(
                    "no CPU-visible heaps ({e}) and no tiled resources (the Wine's mangrovemsc has no tile thunks?)"
                ));
            }
            panic!("tiled resources, but no CPU-visible heap: {e}");
        }
        Some(k)
    }

    /// The kit for reserved buffers: tiled resources (tier 1 at least) and
    /// heaps; else skipped.
    fn new() -> Option<Kit> {
        let k = Kit::heaps()?;
        if k.tier() == D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED {
            return skip("no tiled resources (reserved buffers) on this device");
        }
        Some(k)
    }

    fn tier(&self) -> D3D12_TILED_RESOURCES_TIER {
        tier(&self.device)
    }

    /// A list recorded by `record`, closed.
    fn record(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> Rec {
        // SAFETY: plain creation and recording into the new list.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("an allocator");
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None::<&ID3D12PipelineState>,
                )
                .expect("a list");
            record(&list);
            list.Close().expect("closed");
            Rec {
                _allocator: allocator,
                list,
            }
        }
    }

    /// Submits `lists` in one `ExecuteCommandLists` and signals after them:
    /// the value reached once they ran. Does not wait.
    fn submit(&self, lists: &[&Rec]) -> u64 {
        let lists: Vec<Option<ID3D12CommandList>> = lists
            .iter()
            .map(|r| Some(r.list.cast().expect("a list")))
            .collect();
        let value = self.value.get() + 1;
        self.value.set(value);
        // SAFETY: closed lists of ours.
        unsafe {
            self.queue.ExecuteCommandLists(&lists);
            self.queue.Signal(&self.fence, value).expect("signalled");
        }
        value
    }

    /// Waits (ten seconds at most) until `value` is reached.
    fn wait(&self, value: u64) {
        // SAFETY: our fence and event.
        unsafe {
            self.fence
                .SetEventOnCompletion(value, self.event)
                .expect("an event on completion");
            assert_eq!(
                WaitForSingleObject(self.event, 10_000).0,
                0,
                "the GPU ran the work within ten seconds"
            );
            assert!(self.fence.GetCompletedValue() >= value);
            self.device
                .GetDeviceRemovedReason()
                .expect("the device is still there");
        }
    }

    fn completed(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.fence.GetCompletedValue() }
    }

    fn run(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        let list = self.record(record);
        let v = self.submit(&[&list]);
        self.wait(v);
    }

    /// A committed buffer of `len` bytes in a heap of `kind`, mapped where
    /// the CPU may (upload and readback), with its CPU address.
    fn committed(&self, kind: D3D12_HEAP_TYPE, len: u64) -> (ID3D12Resource, *mut u8) {
        let mut desc = buffer_desc(len);
        let state = match kind {
            D3D12_HEAP_TYPE_UPLOAD => {
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                D3D12_RESOURCE_STATE_GENERIC_READ
            }
            D3D12_HEAP_TYPE_READBACK => {
                desc.Flags = D3D12_RESOURCE_FLAG_NONE;
                D3D12_RESOURCE_STATE_COPY_DEST
            }
            _ => D3D12_RESOURCE_STATE_COMMON,
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain creation and mapping.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: kind,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut r,
                )
                .expect("a buffer");
            let r = r.expect("a buffer");
            let mut cpu = std::ptr::null_mut();
            if kind == D3D12_HEAP_TYPE_UPLOAD || kind == D3D12_HEAP_TYPE_READBACK {
                r.Map(0, None, Some(&mut cpu)).expect("mapped");
            }
            (r, cpu.cast())
        }
    }

    /// A heap of `tiles` CPU-visible tiles.
    fn try_heap(&self, tiles: usize) -> windows::core::Result<ID3D12Heap> {
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation with an output slot on this stack.
        unsafe {
            self.device
                .CreateHeap(&heap_desc((tiles * TILE) as u64), &mut heap)?
        };
        heap.ok_or_else(windows::core::Error::empty)
    }

    fn heap(&self, tiles: usize) -> ID3D12Heap {
        self.try_heap(tiles)
            .expect("a CPU-visible heap (CUSTOM, write-back, L0)")
    }

    /// A buffer placed at `offset` of `heap`, `len` bytes.
    fn placed(&self, heap: &ID3D12Heap, offset: u64, len: u64) -> ID3D12Resource {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain creation inside the heap.
        unsafe {
            self.device
                .CreatePlacedResource(
                    heap,
                    offset,
                    &buffer_desc(len),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
                .expect("a placed buffer");
        }
        r.expect("a placed buffer")
    }

    /// A placed buffer over all of `heap` (`tiles` tiles), mapped: the
    /// heap's memory, as `PhysicalHeap` takes it.
    fn whole(&self, heap: &ID3D12Heap, tiles: usize) -> (ID3D12Resource, *mut u8) {
        let r = self.placed(heap, 0, (tiles * TILE) as u64);
        let cpu = map(&r);
        (r, cpu)
    }

    fn reserved(&self, len: u64) -> ID3D12Resource {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            self.device
                .CreateReservedResource(
                    &buffer_desc(len),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
                .expect("a reserved buffer");
        }
        r.expect("a reserved buffer")
    }

    /// Maps tiles `first..` of `r` to `heap`'s tiles `to`, one range a tile,
    /// in one region.
    fn map_tiles(&self, r: &ID3D12Resource, first: u32, heap: &ID3D12Heap, to: &[u32]) {
        let start = D3D12_TILED_RESOURCE_COORDINATE {
            X: first,
            ..Default::default()
        };
        let size = D3D12_TILE_REGION_SIZE {
            NumTiles: to.len() as u32,
            ..Default::default()
        };
        let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; to.len()];
        let counts = vec![1u32; to.len()];
        // SAFETY: the region lies in the buffer and the ranges in the heap.
        unsafe {
            self.queue.UpdateTileMappings(
                r,
                1,
                Some(&start),
                Some(&size),
                heap,
                to.len() as u32,
                Some(flags.as_ptr()),
                Some(to.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }

    /// Maps `count` tiles of `r` from `first` to nothing.
    fn map_null(&self, r: &ID3D12Resource, first: u32, count: u32) {
        let start = D3D12_TILED_RESOURCE_COORDINATE {
            X: first,
            ..Default::default()
        };
        let size = D3D12_TILE_REGION_SIZE {
            NumTiles: count,
            ..Default::default()
        };
        let flag = D3D12_TILE_RANGE_FLAG_NULL;
        // SAFETY: the region lies in the buffer; a NULL range names no heap.
        unsafe {
            self.queue.UpdateTileMappings(
                r,
                1,
                Some(&start),
                Some(&size),
                None::<&ID3D12Heap>,
                1,
                Some(&flag),
                None,
                Some(&count),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }

    /// What a GPU copy reads of `len` bytes of `r` from `offset`, run now.
    fn gpu_read(&self, r: &ID3D12Resource, offset: u64, len: usize) -> Vec<u8> {
        let (back, cpu) = self.committed(D3D12_HEAP_TYPE_READBACK, len as u64);
        // SAFETY: two live buffers, the range inside both.
        self.run(|l| unsafe { l.CopyBufferRegion(&back, 0, r, offset, len as u64) });
        // SAFETY: mapped readback memory of `len` bytes, the copy has run.
        unsafe { std::slice::from_raw_parts(cpu, len) }.to_vec()
    }

    fn gpu_words(&self, r: &ID3D12Resource, offset: u64, n: usize) -> Vec<u32> {
        words(&self.gpu_read(r, offset, 4 * n))
    }

    /// A GPU copy writes `w` at `offset` of `r` from an upload buffer, run now.
    fn gpu_write(&self, r: &ID3D12Resource, offset: u64, w: &[u32]) {
        let up = self.upload(w);
        // SAFETY: two live buffers, the range inside both.
        self.run(|l| unsafe { l.CopyBufferRegion(r, offset, &up, 0, 4 * w.len() as u64) });
    }

    /// An upload buffer holding `w`.
    fn upload(&self, w: &[u32]) -> ID3D12Resource {
        let (up, cpu) = self.committed(D3D12_HEAP_TYPE_UPLOAD, 4 * w.len() as u64);
        // SAFETY: mapped upload memory of that many words.
        unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), cpu.cast::<u32>(), w.len()) };
        up
    }
}

/// `r`'s CPU address.
fn map(r: &ID3D12Resource) -> *mut u8 {
    let mut cpu = std::ptr::null_mut();
    // SAFETY: a buffer in a CPU-visible heap.
    unsafe { r.Map(0, None, Some(&mut cpu)).expect("mapped") };
    assert!(!cpu.is_null(), "a CPU address");
    cpu.cast()
}

fn gpu_va(r: &ID3D12Resource) -> u64 {
    // SAFETY: a plain query of a live buffer.
    unsafe { r.GetGPUVirtualAddress() }
}

/// With the switch on, the device reports tiled resources (tier 1 at
/// least, which `CreateReservedResource` needs); with it off, none, as
/// before.
#[test]
fn the_device_reports_tiled_resources_with_the_switch() {
    let Some(device) = device() else { return };
    let t = tier(&device);
    eprintln!(
        "tiled resources tier {} (MANGROVE_D3D12_TILES {})",
        t.0,
        if switch_on() { "on" } else { "off" }
    );
    if switch_on() {
        if t == D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED {
            skip::<()>(
                "no tiled resources on this device (the Wine's mangrovemsc has no tile thunks?)",
            );
        }
    } else {
        assert_eq!(
            t, D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED,
            "the switch off: no tiled resources, as before"
        );
    }
}

/// With `MANGROVE_D3D12_TILES=0` nothing changes: a CPU-visible heap is
/// `memheap`'s (one shared Metal buffer, as on main) and reserved buffers
/// are refused, so `mangrove_gpu`'s physical tiles take a heap's own buffer
/// or a copy, as before. Runs only then.
#[test]
fn the_switch_off_leaves_heaps_and_reserved_buffers_as_before() {
    if switch_on() {
        eprintln!("MANGROVE_D3D12_TILES on: this check runs with MANGROVE_D3D12_TILES=0");
        return;
    }
    let Some(device) = device() else { return };
    let mut heap: Option<ID3D12Heap> = None;
    let mut reserved: Option<ID3D12Resource> = None;
    // SAFETY: plain creation with output slots on this stack.
    unsafe {
        assert!(
            device.CreateHeap(&heap_desc(T), &mut heap).is_ok(),
            "a CPU-visible heap with the switch off, as before"
        );
        assert!(
            device
                .CreateReservedResource(
                    &buffer_desc(T),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut reserved
                )
                .is_err(),
            "no reserved buffer with the switch off"
        );
    }
}

/// A buffer placed in a CPU-visible heap maps the heap's memory at its
/// offset: a new heap reads zeros; two buffers placed over the same bytes
/// see each other's CPU writes at the same addresses; the GPU reads what
/// the CPU wrote through one with no copy or unmap, and the CPU reads what
/// the GPU wrote through the other once the fence is reached; a second
/// `Map` gives the same address, and an unmap leaves the memory as it is.
#[test]
fn placed_buffers_map_the_heaps_memory_at_their_offsets() {
    let Some(k) = Kit::heaps() else { return };
    let heap = k.heap(4);
    let (whole, cpu) = k.whole(&heap, 4);
    // SAFETY: the heap's four tiles, mapped.
    let fresh = unsafe { std::slice::from_raw_parts(cpu.cast::<u64>(), 4 * TILE / 8) };
    assert!(fresh.iter().all(|&w| w == 0), "a new heap reads zeros");
    let part = k.placed(&heap, T, 2 * T);
    let at = map(&part);
    assert_eq!(
        at as usize,
        cpu as usize + TILE,
        "Map: the heap's memory at the buffer's offset"
    );
    write_word(cpu, TILE + 16, 0x1111_0001);
    assert_eq!(
        read_word(at, 16),
        0x1111_0001,
        "a CPU write through the whole buffer, read through the part"
    );
    write_word(at, TILE + 32, 0x2222_0002);
    assert_eq!(
        read_word(cpu, 2 * TILE + 32),
        0x2222_0002,
        "and the other way round"
    );

    assert_eq!(
        k.gpu_words(&part, 16, 1),
        [0x1111_0001],
        "the GPU reads the CPU's write, no copy"
    );
    assert_eq!(
        k.gpu_words(&whole, (2 * TILE + 32) as u64, 1),
        [0x2222_0002],
        "through the other buffer too"
    );
    k.gpu_write(&part, (TILE + 64) as u64, &[0x3333_0003, 0x3333_0004]);
    assert_eq!(
        read_word(cpu, 2 * TILE + 64),
        0x3333_0003,
        "the CPU reads the GPU's write at the heap's address"
    );
    assert_eq!(read_word(at, TILE + 68), 0x3333_0004, "and at the part's");
    assert_eq!(
        k.gpu_words(&whole, (2 * TILE + 64) as u64, 2),
        [0x3333_0003, 0x3333_0004],
        "the GPU through the other"
    );

    // SAFETY: plain unmap and map of a live buffer.
    unsafe { part.Unmap(0, None) };
    assert_eq!(
        map(&part) as usize,
        at as usize,
        "mapped again: the same address"
    );
    assert_eq!(read_word(at, 16), 0x1111_0001, "the memory kept");
}

/// A placed buffer keeps its heap: with the heap's interface released, its
/// memory stays the buffer's for the CPU and the GPU.
#[test]
fn a_placed_buffer_keeps_its_heap() {
    let Some(k) = Kit::heaps() else { return };
    let heap = k.heap(2);
    let r = k.placed(&heap, T, T);
    drop(heap);
    let cpu = map(&r);
    write_word(cpu, 8, 0x4444_0004);
    assert_eq!(k.gpu_words(&r, 8, 1), [0x4444_0004]);
    k.gpu_write(&r, 12, &[0x4444_0005]);
    assert_eq!(read_word(cpu, 12), 0x4444_0005);
}

/// `GetResourceTiling` of reserved buffers: 64 KiB tiles, a part tile
/// counts whole, one subresource, no packed mips.
#[test]
fn resource_tiling_counts_64k_tiles() {
    let Some(k) = Kit::new() else { return };
    for (len, tiles) in [(T, 1u32), (3 * T + 1, 4), (4, 1), (64 * T, 64)] {
        let r = k.reserved(len);
        let (mut n, mut packed, mut shape, mut subs) = (
            0u32,
            D3D12_PACKED_MIP_INFO::default(),
            D3D12_TILE_SHAPE::default(),
            1u32,
        );
        let mut sub = D3D12_SUBRESOURCE_TILING::default();
        // SAFETY: outputs on this stack, room for one subresource tiling.
        unsafe {
            k.device.GetResourceTiling(
                &r,
                Some(&mut n),
                Some(&mut packed),
                Some(&mut shape),
                Some(&mut subs),
                0,
                &mut sub,
            );
        }
        assert_eq!(n, tiles, "{len} bytes: tiles");
        assert_eq!(
            (
                shape.WidthInTexels,
                shape.HeightInTexels,
                shape.DepthInTexels
            ),
            (TILE as u32, 1, 1),
            "{len} bytes: a buffer's tile shape"
        );
        assert_eq!(
            (
                packed.NumStandardMips,
                packed.NumPackedMips,
                packed.NumTilesForPackedMips
            ),
            (0, 0, 0),
            "{len} bytes: no mips"
        );
        assert_eq!(subs, 1, "{len} bytes: one subresource");
        assert_eq!(
            (
                sub.WidthInTiles,
                sub.HeightInTiles,
                sub.DepthInTiles,
                sub.StartTileIndexInOverallResource
            ),
            (tiles, 1, 1, 0),
            "{len} bytes: its tiling"
        );
    }
}

/// A reserved buffer reads the heap tiles it maps, in the order it maps
/// them, at one GPU address through every remap; tiles of two heaps in one
/// buffer; what the GPU writes through it the CPU reads at the heap's
/// address, and what the CPU writes there the GPU reads, with no copy.
#[test]
fn a_reserved_buffer_reads_the_heap_tiles_it_maps_in_any_order() {
    let Some(k) = Kit::new() else { return };
    let (h0, h1) = (k.heap(4), k.heap(2));
    let (_w0, cpu0) = k.whole(&h0, 4);
    let (_w1, cpu1) = k.whole(&h1, 2);
    for t in 0..4 {
        fill(cpu0, t, tag(0, t));
    }
    for t in 0..2 {
        fill(cpu1, t, tag(1, t));
    }
    let r = k.reserved(4 * T);
    let va = gpu_va(&r);
    assert_ne!(va, 0, "a GPU address");
    let check = |order: [(u32, usize); 4], what: &str| {
        let got = words(&k.gpu_read(&r, 0, 4 * TILE));
        for (n, (h, t)) in order.into_iter().enumerate() {
            expect_tile(
                &got[n * WORDS..(n + 1) * WORDS],
                tag(h, t),
                0,
                &format!("{what}: buffer tile {n}"),
            );
        }
    };
    k.map_tiles(&r, 0, &h0, &[2, 0, 3, 1]);
    check([(0, 2), (0, 0), (0, 3), (0, 1)], "2 0 3 1");
    k.map_tiles(&r, 0, &h0, &[0, 3, 2, 1]);
    check([(0, 0), (0, 3), (0, 2), (0, 1)], "remapped 0 3 2 1");
    assert_eq!(gpu_va(&r), va, "the same GPU address after a remap");
    // Tiles 1 and 2 from the other heap.
    k.map_tiles(&r, 1, &h1, &[1, 0]);
    check([(0, 0), (1, 1), (1, 0), (0, 1)], "two heaps");
    assert_eq!(gpu_va(&r), va);

    // The GPU writes buffer tile 2 (heap 1's tile 0): the CPU reads it there.
    k.gpu_write(&r, 2 * T + 256, &[0x5555_0001, 0x5555_0002]);
    assert_eq!(
        [read_word(cpu1, 256), read_word(cpu1, 260)],
        [0x5555_0001, 0x5555_0002],
        "the GPU's write at the heap's address"
    );
    assert_eq!(
        read_word(cpu1, TILE + 256),
        word(tag(1, 1), 64),
        "the other tile untouched"
    );
    // The CPU writes heap 0's tile 1 (buffer tile 3): the GPU reads it.
    write_word(cpu0, TILE + 512, 0x6666_0001);
    assert_eq!(
        k.gpu_words(&r, 3 * T + 512, 1),
        [0x6666_0001],
        "the CPU's write through the reserved buffer"
    );
}

/// `UpdateTileMappings`' shorter forms, as D3D12 defines them: a region
/// with no size is one tile; one range with no count spans every region's
/// tiles; no flags are all NONE; REUSE_SINGLE_TILE maps a whole range to
/// one heap tile; SKIP leaves a range's tiles as they were.
#[test]
fn update_tile_mappings_takes_every_form_of_its_arguments() {
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(4);
    let (_w, cpu) = k.whole(&heap, 4);
    for t in 0..4 {
        fill(cpu, t, tag(0, t));
    }
    let r = k.reserved(4 * T);
    let first = |n: u64| k.gpu_words(&r, n * T, 1)[0];
    let tile_of = |n: u64| ((first(n) >> 16) & 0xff) as usize;
    // Four regions of one tile each (no sizes), one range of four from heap
    // tile 0 (no count, no flags): buffer tiles 3, 2, 1, 0 show heap 0..4.
    let starts = [3u32, 2, 1, 0].map(|x| D3D12_TILED_RESOURCE_COORDINATE {
        X: x,
        ..Default::default()
    });
    let offset = 0u32;
    // SAFETY: regions and range inside the buffer and the heap.
    unsafe {
        k.queue.UpdateTileMappings(
            &r,
            4,
            Some(starts.as_ptr()),
            None,
            &heap,
            1,
            None,
            Some(&offset),
            None,
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
    assert_eq!(
        [tile_of(0), tile_of(1), tile_of(2), tile_of(3)],
        [3, 2, 1, 0],
        "regions of one tile, one range over them"
    );
    // One region of four tiles: ranges SKIP 1, REUSE_SINGLE_TILE 2 (heap
    // tile 3), NONE 1 (heap tile 1).
    let start = D3D12_TILED_RESOURCE_COORDINATE::default();
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: 4,
        ..Default::default()
    };
    let flags = [
        D3D12_TILE_RANGE_FLAG_SKIP,
        D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE,
        D3D12_TILE_RANGE_FLAG_NONE,
    ];
    let offsets = [0u32, 3, 1];
    let counts = [1u32, 2, 1];
    // SAFETY: as above.
    unsafe {
        k.queue.UpdateTileMappings(
            &r,
            1,
            Some(&start),
            Some(&size),
            &heap,
            3,
            Some(flags.as_ptr()),
            Some(offsets.as_ptr()),
            Some(counts.as_ptr()),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
    assert_eq!(
        [tile_of(0), tile_of(1), tile_of(2), tile_of(3)],
        [3, 3, 3, 1],
        "skipped, one tile twice, one more"
    );
    let got = words(&k.gpu_read(&r, T, 2 * TILE));
    expect_tile(
        &got[..WORDS],
        tag(0, 3),
        0,
        "the reused tile at buffer tile 1",
    );
    expect_tile(&got[WORDS..], tag(0, 3), 0, "and at buffer tile 2");
}

/// The GPU busy for a while: `rounds` copies of `len` bytes back and
/// forth between two buffers of ours, then `then`.
fn busy(
    k: &Kit,
    a: &ID3D12Resource,
    b: &ID3D12Resource,
    len: u64,
    rounds: u32,
    then: impl FnOnce(&ID3D12GraphicsCommandList),
) -> Rec {
    k.record(|l| {
        for n in 0..rounds {
            let (from, to) = if n % 2 == 0 { (a, b) } else { (b, a) };
            // SAFETY: two live buffers of `len` bytes.
            unsafe {
                l.CopyBufferRegion(to, 0, from, 0, len);
                l.ResourceBarrier(&[transition(
                    to,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                l.ResourceBarrier(&[transition(
                    from,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
        }
        then(l);
    })
}

/// A remap is seen by work submitted after it and never by work submitted
/// before it, though that work still runs when the remap is asked for: the
/// race the console has no trouble with (the title remaps pages its next
/// submission reads while the GPU still runs the one before) and the one
/// `tiles_map` orders with our queue's event. A list recorded before the
/// remap and submitted after it reads the new tile.
#[test]
fn a_remap_is_seen_by_the_next_submission_not_by_one_in_flight() {
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(2);
    let (_w, cpu) = k.whole(&heap, 2);
    fill(cpu, 0, tag(0, 0));
    fill(cpu, 1, tag(0, 1));
    let r = k.reserved(T);
    const LEN: u64 = 256 << 20;
    let (a, _) = k.committed(D3D12_HEAP_TYPE_DEFAULT, LEN);
    let (b, _) = k.committed(D3D12_HEAP_TYPE_DEFAULT, LEN);
    let (out, out_cpu) = k.committed(D3D12_HEAP_TYPE_READBACK, 2 * 256);
    let mut raced = false;
    for attempt in 0..4u32 {
        k.map_tiles(&r, 0, &heap, &[0]);
        // SAFETY: mapped readback memory, nothing copies into it now.
        unsafe { out_cpu.write_bytes(0, 512) };
        // SAFETY: live buffers, ranges inside them.
        let before = busy(&k, &a, &b, LEN, 4 << attempt, |l| unsafe {
            l.CopyBufferRegion(&out, 0, &r, 0, 256)
        });
        // SAFETY: as above.
        let after = k.record(|l| unsafe { l.CopyBufferRegion(&out, 256, &r, 0, 256) });
        let v1 = k.submit(&[&before]);
        let in_flight = k.completed() < v1;
        let asked = Instant::now();
        k.map_tiles(&r, 0, &heap, &[1]);
        let took = asked.elapsed();
        let still = k.completed() < v1;
        let v2 = k.submit(&[&after]);
        k.wait(v2);
        // SAFETY: as above, both copies have run.
        let got = words(unsafe { std::slice::from_raw_parts(out_cpu, 512) });
        expect_tile(&got[..64], tag(0, 0), 0, "submitted before the remap");
        expect_tile(
            &got[64..],
            tag(0, 1),
            0,
            "recorded before, submitted after the remap",
        );
        eprintln!(
            "attempt {attempt}: the list before was {} when the remap was asked for, {} once UpdateTileMappings returned ({took:?})",
            if in_flight { "running" } else { "done" },
            if still { "running" } else { "done" },
        );
        if in_flight {
            raced = true;
            break;
        }
    }
    assert!(
        raced,
        "the GPU never still ran the list before when the remap was asked for: the race was not tried"
    );
}

/// `D3D12_TILE_MAPPING_FLAG_NO_HAZARD` on tiles no work in flight reads
/// (never mapped, or mapped to nothing): the caller promises no hazard, so
/// the mapping may overlap the GPU work submitted before it (as a mapping
/// of pages that showed nothing until then can), but work submitted after
/// it reads the new
/// tiles, as it reads them with no flag. Both kinds of tile, while the
/// work before still runs.
#[test]
fn no_hazard_mappings_are_seen_by_the_next_submission() {
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(4);
    let (_w, cpu) = k.whole(&heap, 4);
    for t in 0..4 {
        fill(cpu, t, tag(0, t));
    }
    let r = k.reserved(4 * T);
    // Tiles 0 and 1 never mapped; tile 2 mapped, then to nothing; tile 3
    // mapped, read by the work in flight, and left alone.
    k.map_tiles(&r, 2, &heap, &[2, 3]);
    k.map_null(&r, 2, 1);
    const LEN: u64 = 256 << 20;
    let (a, _) = k.committed(D3D12_HEAP_TYPE_DEFAULT, LEN);
    let (b, _) = k.committed(D3D12_HEAP_TYPE_DEFAULT, LEN);
    let (out, out_cpu) = k.committed(D3D12_HEAP_TYPE_READBACK, 5 * 256);
    // SAFETY: live buffers, ranges inside them.
    let before = busy(&k, &a, &b, LEN, 16, |l| unsafe {
        l.CopyBufferRegion(&out, 0, &r, 3 * T, 256)
    });
    // SAFETY: as above.
    let after = k.record(|l| unsafe {
        for n in 0..4u64 {
            l.CopyBufferRegion(&out, 256 * (n + 1), &r, n * T + 512, 256);
        }
    });
    let v1 = k.submit(&[&before]);
    let in_flight = k.completed() < v1;
    let start = D3D12_TILED_RESOURCE_COORDINATE::default();
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: 3,
        ..Default::default()
    };
    let offsets = [1u32, 0, 3];
    let counts = [1u32; 3];
    let asked = Instant::now();
    // SAFETY: the region lies in the buffer and the ranges in the heap; no
    // work in flight reads tiles 0 to 2 of the buffer.
    unsafe {
        k.queue.UpdateTileMappings(
            &r,
            1,
            Some(&start),
            Some(&size),
            &heap,
            3,
            None,
            Some(offsets.as_ptr()),
            Some(counts.as_ptr()),
            D3D12_TILE_MAPPING_FLAG_NO_HAZARD,
        );
    }
    let took = asked.elapsed();
    let v2 = k.submit(&[&after]);
    k.wait(v2);
    eprintln!(
        "NO_HAZARD: the work before was {} when the mapping was asked for; UpdateTileMappings took {took:?}",
        if in_flight { "running" } else { "done" }
    );
    // SAFETY: mapped readback memory, the copies have run.
    let got = words(unsafe { std::slice::from_raw_parts(out_cpu, 5 * 256) });
    expect_tile(
        &got[..64],
        tag(0, 3),
        0,
        "the work before: tile 3 as it was",
    );
    for (n, t) in [1usize, 0, 3, 3].into_iter().enumerate() {
        expect_tile(
            &got[64 * (n + 1)..64 * (n + 2)],
            tag(0, t),
            128,
            &format!("submitted after: buffer tile {n}"),
        );
    }
    assert!(
        in_flight,
        "the work before had finished when the mapping was asked for: the overlap was not tried"
    );
}

/// `D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE`: one range maps eight buffer
/// tiles onto one heap tile, and each reads it (as holes can be mapped,
/// onto one tile of zeros); then one NULL range over the eight (no heap)
/// reads zeros, and one range of a single tile of zeros of the caller's,
/// reused eight times, too.
#[test]
fn reuse_single_tile_maps_a_range_onto_one_heap_tile() {
    const N: u32 = 8;
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(3);
    let (_w, cpu) = k.whole(&heap, 3);
    for t in 0..2 {
        fill(cpu, t, tag(0, t));
    }
    let r = k.reserved(u64::from(N + 2) * T);
    k.map_tiles(&r, 0, &heap, &[0; 10]);
    let reuse = |heap_tile: u32| {
        let start = D3D12_TILED_RESOURCE_COORDINATE {
            X: 1,
            ..Default::default()
        };
        let size = D3D12_TILE_REGION_SIZE {
            NumTiles: N,
            ..Default::default()
        };
        let flag = D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE;
        // SAFETY: tiles 1 to N of the buffer, one heap tile.
        unsafe {
            k.queue.UpdateTileMappings(
                &r,
                1,
                Some(&start),
                Some(&size),
                &heap,
                1,
                Some(&flag),
                Some(&heap_tile),
                Some(&N),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    };
    let check = |what: &str, inner: &dyn Fn(&[u32], usize)| {
        let got = words(&k.gpu_read(&r, 0, (N as usize + 2) * TILE));
        expect_tile(
            &got[..WORDS],
            tag(0, 0),
            0,
            &format!("{what}: tile 0 as it was"),
        );
        for n in 1..=N as usize {
            inner(&got[n * WORDS..(n + 1) * WORDS], n);
        }
        expect_tile(
            &got[(N as usize + 1) * WORDS..],
            tag(0, 0),
            0,
            &format!("{what}: the tile after as it was"),
        );
    };
    reuse(1);
    check("one heap tile", &|got, n| {
        expect_tile(got, tag(0, 1), 0, &format!("buffer tile {n}"))
    });
    // A GPU write through one of them reaches the heap tile.
    k.gpu_write(&r, 5 * T + 64, &[0x5151_0001]);
    assert_eq!(
        read_word(cpu, TILE + 64),
        0x5151_0001,
        "a write through buffer tile 5, in heap tile 1"
    );
    write_word(cpu, TILE + 64, word(tag(0, 1), 16));
    // One NULL range over the eight.
    let start = D3D12_TILED_RESOURCE_COORDINATE {
        X: 1,
        ..Default::default()
    };
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: N,
        ..Default::default()
    };
    let null = D3D12_TILE_RANGE_FLAG_NULL;
    // SAFETY: tiles 1 to N of the buffer; a NULL range names no heap.
    unsafe {
        k.queue.UpdateTileMappings(
            &r,
            1,
            Some(&start),
            Some(&size),
            None::<&ID3D12Heap>,
            1,
            Some(&null),
            None,
            Some(&N),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
    check("one NULL range", &|got, n| {
        assert!(
            got.iter().all(|&w| w == 0),
            "buffer tile {n}: zeros, but word {} is {:#x}",
            got.iter().position(|&w| w != 0).unwrap_or(0),
            got.iter().find(|&&w| w != 0).copied().unwrap_or(0)
        )
    });
    expect_tile(
        // SAFETY: the heap's mapped memory.
        &words(unsafe { std::slice::from_raw_parts(cpu.add(TILE), TILE) }),
        tag(0, 1),
        0,
        "heap tile 1 keeps its bytes",
    );
    // The caller's own tile of zeros (heap tile 2, never written), reused.
    reuse(2);
    check("a tile of zeros, reused", &|got, n| {
        assert!(
            got.iter().all(|&w| w == 0),
            "buffer tile {n}: zeros, but word {} is {:#x}",
            got.iter().position(|&w| w != 0).unwrap_or(0),
            got.iter().find(|&&w| w != 0).copied().unwrap_or(0)
        )
    });
}

/// Remaps and copies one after another with no wait between them: each
/// copy reads the tile mapped last before it was submitted.
#[test]
fn remaps_and_copies_keep_their_queue_order() {
    let Some(k) = Kit::new() else { return };
    const N: usize = 8;
    let heap = k.heap(N);
    let (_w, cpu) = k.whole(&heap, N);
    for t in 0..N {
        fill(cpu, t, tag(0, t));
    }
    let r = k.reserved(2 * T);
    let (out, out_cpu) = k.committed(D3D12_HEAP_TYPE_READBACK, (2 * N * 256) as u64);
    let order = [5u32, 2, 7, 0, 3, 6, 1, 4];
    let mut last = 0;
    for (n, &t) in order.iter().enumerate() {
        // Tile 1 of the buffer moves; tile 0 stays on heap tile `order[0]`.
        if n == 0 {
            k.map_tiles(&r, 0, &heap, &[t, t]);
        } else {
            k.map_tiles(&r, 1, &heap, &[t]);
        }
        let at = (2 * n * 256) as u64;
        // SAFETY: live buffers, ranges inside them.
        let list = k.record(|l| unsafe {
            l.CopyBufferRegion(&out, at, &r, T + 1024, 256);
            l.CopyBufferRegion(&out, at + 256, &r, 1024, 256);
        });
        last = k.submit(&[&list]);
    }
    k.wait(last);
    // SAFETY: mapped readback memory, the copies have run.
    let got = words(unsafe { std::slice::from_raw_parts(out_cpu, 2 * N * 256) });
    for (n, &t) in order.iter().enumerate() {
        expect_tile(
            &got[128 * n..128 * n + 64],
            tag(0, t as usize),
            256,
            &format!("copy {n}: the tile mapped before it"),
        );
        expect_tile(
            &got[128 * n + 64..128 * n + 128],
            tag(0, order[0] as usize),
            256,
            &format!("copy {n}: the tile left as it was"),
        );
    }
}

/// One heap tile at two offsets of a reserved buffer. Once the submission
/// that wrote through one offset is done (the CPU waited for it), the next
/// submission reads the write through the other offset and through the
/// heap's own placed buffer, and the CPU reads it at the heap's address.
/// Within one submission Metal does not keep the two GPU addresses
/// coherent (the spike's B4: 100 % stale with barriers, fences or separate
/// command buffers, like two Metal buffers over the same pages in #221), so
/// what a read in the same list after a barrier sees is printed, not
/// asserted: our D3D12 makes no promise there, and Mangrove keeps title
/// pages the GPU writes at several addresses off one arena.
#[test]
fn one_tile_at_two_offsets_shares_writes_once_the_writer_is_done() {
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(2);
    let (whole, cpu) = k.whole(&heap, 2);
    fill(cpu, 0, tag(0, 0));
    fill(cpu, 1, tag(0, 1));
    let r = k.reserved(3 * T);
    // Buffer tiles 0 and 2 both show heap tile 1; tile 1 shows heap tile 0.
    k.map_tiles(&r, 0, &heap, &[1, 0, 1]);
    let src: Vec<u32> = (0..64).map(|n| 0x7700_0000 + n).collect();
    let up = k.upload(&src);
    let (out, out_cpu) = k.committed(D3D12_HEAP_TYPE_READBACK, 512);
    // SAFETY: live buffers, ranges inside them.
    k.run(|l| unsafe {
        l.CopyBufferRegion(&r, 1024, &up, 0, 256);
        l.ResourceBarrier(&[transition(
            &r,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        l.CopyBufferRegion(&out, 0, &r, 2 * T + 1024, 256);
    });
    // SAFETY: mapped readback memory, the copy has run.
    let same = words(unsafe { std::slice::from_raw_parts(out_cpu, 256) });
    eprintln!(
        "one tile at two offsets, written through one and read through the other in the same list: {}",
        if same == src {
            "coherent"
        } else {
            "stale (the spike's B4)"
        }
    );
    assert_eq!(
        read_word(cpu, TILE + 1024),
        src[0],
        "the CPU reads the write in heap tile 1"
    );
    assert_eq!(
        k.gpu_words(&r, 2 * T + 1024, 64),
        src,
        "the next submission reads it through the other offset"
    );
    assert_eq!(
        k.gpu_words(&whole, T + 1024, 64),
        src,
        "and through the heap's placed buffer"
    );
    expect_tile(
        &k.gpu_words(&r, T + 1024, 64),
        tag(0, 0),
        256,
        "buffer tile 1 untouched",
    );

    // Written through the heap's placed buffer: read through both offsets
    // in the next submission (and in the same list, printed).
    let src2: Vec<u32> = (0..64).map(|n| 0x8800_0000 + n).collect();
    let up2 = k.upload(&src2);
    // SAFETY: as above.
    k.run(|l| unsafe {
        l.CopyBufferRegion(&whole, T + 2048, &up2, 0, 256);
        l.ResourceBarrier(&[transition(
            &whole,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        l.CopyBufferRegion(&out, 0, &r, 2048, 256);
        l.CopyBufferRegion(&out, 256, &r, 2 * T + 2048, 256);
    });
    // SAFETY: as above.
    let same = words(unsafe { std::slice::from_raw_parts(out_cpu, 512) });
    eprintln!(
        "written through the heap's placed buffer, read through the reserved buffer in the same list: {}",
        if same[..64] == src2[..] && same[64..] == src2[..] {
            "coherent"
        } else {
            "stale"
        }
    );
    assert_eq!(
        k.gpu_words(&r, 2048, 64),
        src2,
        "the next submission reads it at buffer tile 0"
    );
    assert_eq!(
        k.gpu_words(&r, 2 * T + 2048, 64),
        src2,
        "and at buffer tile 2"
    );
}

/// Remaps of a window of 16 tiles pipelined with reads of it, 400 rounds
/// with no wait between them, as the spike's ordering test ran them: each
/// read sees exactly the tiles mapped last before it was submitted, never
/// an older mapping (a remap that overtook the reads before it: 18,832 of
/// 25,600 stale in the spike when only the mapping waited on the queue)
/// and never zeros (a replace caught half done).
#[test]
fn pipelined_remaps_never_overtake_reads() {
    const WINDOW: usize = 16;
    const TILES: usize = 32;
    const ROUNDS: usize = 400;
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(TILES);
    let (_w, cpu) = k.whole(&heap, TILES);
    for t in 0..TILES {
        fill(cpu, t, tag(0, t));
    }
    let r = k.reserved((WINDOW * TILE) as u64);
    // Four words of each tile a round.
    let (out, out_cpu) = k.committed(D3D12_HEAP_TYPE_READBACK, (ROUNDS * WINDOW * 16) as u64);
    let shown = |round: usize, i: usize| (i * 7 + round * 5 + round / 3) % TILES;
    let at = |round: usize| (round * 37) % (WORDS - 4);
    let started = Instant::now();
    let mut last = 0;
    for round in 0..ROUNDS {
        let to: Vec<u32> = (0..WINDOW).map(|i| shown(round, i) as u32).collect();
        k.map_tiles(&r, 0, &heap, &to);
        // SAFETY: live buffers, ranges inside them.
        let list = k.record(|l| unsafe {
            for i in 0..WINDOW {
                let dst = ((round * WINDOW + i) * 16) as u64;
                l.CopyBufferRegion(&out, dst, &r, (i * TILE + 4 * at(round)) as u64, 16);
            }
        });
        last = k.submit(&[&list]);
    }
    k.wait(last);
    let took = started.elapsed();
    // SAFETY: mapped readback memory, every copy has run.
    let got = words(unsafe { std::slice::from_raw_parts(out_cpu, ROUNDS * WINDOW * 16) });
    let (mut stale, mut zero, mut first) = (0, 0, None);
    for round in 0..ROUNDS {
        for i in 0..WINDOW {
            let seen = &got[4 * (round * WINDOW + i)..][..4];
            let want: Vec<u32> = (0..4)
                .map(|n| word(tag(0, shown(round, i)), at(round) + n))
                .collect();
            if seen != want.as_slice() {
                if seen.iter().all(|&w| w == 0) {
                    zero += 1;
                } else {
                    stale += 1;
                }
                first.get_or_insert((round, i, seen.to_vec(), want));
            }
        }
    }
    eprintln!(
        "{ROUNDS} remaps of {WINDOW} tiles pipelined with reads: {took:?}, {stale} stale, {zero} zero samples"
    );
    assert!(
        first.is_none(),
        "{stale} stale and {zero} zero samples of {}; the first (round, tile, seen, wanted): {first:x?}",
        ROUNDS * WINDOW
    );
}

/// Reserved buffers of any flags and size are made or refused with an
/// error, never abort the process (Metal asserts on a placement sparse
/// buffer with shared storage, so ours are private whatever is asked); one
/// made maps a tile like any other.
#[test]
fn reserved_buffers_of_any_flags_and_size_are_made_or_refused() {
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(1);
    let (_w, cpu) = k.whole(&heap, 1);
    fill(cpu, 0, tag(0, 0));
    let flags = [
        D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER,
        D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS,
    ];
    for (n, f) in flags.into_iter().enumerate() {
        for (len, must) in [
            (1u64, true),
            (T + 1, true),
            (1 << 30, true),
            (384 << 30, false),
            (1 << 40, false),
        ] {
            let mut r: Option<ID3D12Resource> = None;
            let desc = D3D12_RESOURCE_DESC {
                Flags: f,
                ..buffer_desc(len)
            };
            // SAFETY: plain creation with an output slot on this stack.
            let made = unsafe {
                k.device
                    .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r)
            };
            eprintln!(
                "flags {:#x}, {len} bytes: {}",
                f.0,
                if made.is_ok() {
                    "made".to_owned()
                } else {
                    format!("{made:?}")
                }
            );
            if must && n < 2 {
                made.as_ref().expect("a reserved buffer");
            }
            if let (Ok(()), Some(r)) = (made, r)
                && len <= 1 << 30
            {
                k.map_tiles(&r, 0, &heap, &[0]);
                let bytes = len.min(256) as usize & !3;
                if bytes > 0 {
                    expect_tile(
                        &k.gpu_words(&r, 0, bytes / 4),
                        tag(0, 0),
                        0,
                        &format!("flags {:#x}, {len} bytes", f.0),
                    );
                }
            }
        }
    }
}

/// Tiles mapped to nothing read zeros: a reserved buffer never mapped, and
/// tiles mapped and then mapped NULL, whose heap tiles keep their bytes.
/// Metal's own unmap left the GPU reading and writing the old heap tile
/// for later command buffers (the spike's B5), so this reads and writes a
/// NULL tile in the very next submissions, with no wait between the
/// mapping and them: a copy into it reaches no heap tile. With tier 2 the
/// write is also dropped (the tile and other NULL tiles still read zeros);
/// tier 1 leaves that undefined (a shared tile of zeros may take it).
#[test]
fn tiles_mapped_to_nothing_read_zeros_and_reach_no_heap_tile() {
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(2);
    let (_w, cpu) = k.whole(&heap, 2);
    fill(cpu, 0, tag(0, 0));
    fill(cpu, 1, tag(0, 1));
    let never = k.reserved(2 * T);
    assert!(
        k.gpu_read(&never, 0, 2 * TILE).iter().all(|&b| b == 0),
        "never mapped: zeros"
    );

    let r = k.reserved(4 * T);
    k.map_tiles(&r, 0, &heap, &[0, 1, 0, 1]);
    expect_tile(&k.gpu_words(&r, T, 64), tag(0, 1), 0, "mapped");
    // NULL, then a read and a write into it and a read of the write, all
    // queued at once.
    k.map_null(&r, 1, 2);
    let (out, out_cpu) = k.committed(D3D12_HEAP_TYPE_READBACK, 3 * 256);
    let up = k.upload(&[0xbad0_0001; 64]);
    // SAFETY: live buffers, ranges inside them.
    let list = k.record(|l| unsafe {
        l.CopyBufferRegion(&out, 0, &r, T, 256);
        l.CopyBufferRegion(&out, 256, &r, 2 * T + 256, 256);
        l.ResourceBarrier(&[transition(
            &r,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )]);
        l.CopyBufferRegion(&r, T + 1024, &up, 0, 256);
        l.CopyBufferRegion(&r, 2 * T + 1024, &up, 0, 256);
    });
    let v = k.submit(&[&list]);
    k.wait(v);
    // SAFETY: mapped readback memory, the copies have run.
    let got = words(unsafe { std::slice::from_raw_parts(out_cpu, 512) });
    assert!(
        got.iter().all(|&w| w == 0),
        "mapped NULL, read in the next submission: zeros, not the old tiles: {:x?}",
        &got[..4]
    );
    for t in 0..2 {
        expect_tile(
            // SAFETY: the heap's mapped memory.
            &words(unsafe { std::slice::from_raw_parts(cpu.add(t * TILE), TILE) }),
            tag(0, t),
            0,
            &format!("heap tile {t} after writes into NULL tiles"),
        );
    }
    expect_tile(
        &k.gpu_words(&r, 0, 64),
        tag(0, 0),
        0,
        "the tiles beside them as they were",
    );
    expect_tile(
        &k.gpu_words(&r, 3 * T, 64),
        tag(0, 1),
        0,
        "the tiles beside them as they were",
    );
    let back = k.gpu_words(&r, T + 1024, 16);
    let other = k.reserved(T);
    k.map_null(&other, 0, 1);
    let elsewhere = k.gpu_words(&other, 1024, 16);
    // Tier 1 leaves a write into a NULL tile undefined: the zero tile every
    // NULL tile of the process shows may take it, and then every later read
    // of a NULL tile in the process (the other tests') sees the bytes. Put
    // zeros back through the same tiles, so the test leaves the shared tile
    // as it found it (the flake this fixed: another test read 0xbad00001).
    k.gpu_write(&r, T + 1024, &[0; 64]);
    k.gpu_write(&r, 2 * T + 1024, &[0; 64]);
    assert!(
        k.gpu_words(&other, 1024, 64).iter().all(|&w| w == 0),
        "the shared zero tile is zero again"
    );
    if k.tier().0 >= D3D12_TILED_RESOURCES_TIER_2.0 {
        assert!(
            back.iter().all(|&w| w == 0),
            "tier 2: a write into a NULL tile is dropped, it reads zeros: {back:x?}"
        );
        assert!(
            elsewhere.iter().all(|&w| w == 0),
            "tier 2: another NULL tile reads zeros: {elsewhere:x?}"
        );
    } else {
        eprintln!(
            "tier 1: a NULL tile written reads {:#x}, another buffer's NULL tile {:#x} (undefined in tier 1)",
            back[0], elsewhere[0]
        );
    }
    assert!(
        k.gpu_read(&never, 0, TILE).iter().all(|&b| b == 0),
        "never-mapped tiles still read zeros"
    );

    // Mapped again: the heap tile as it was.
    k.map_tiles(&r, 1, &heap, &[1]);
    expect_tile(&k.gpu_words(&r, T, 64), tag(0, 1), 0, "mapped again");
}

/// `CopyTileMappings` copies mappings in queue order: a copy submitted
/// before reads the old ones; the destination then shows the source's
/// tiles and keeps them when the source is remapped; an overlapping copy
/// within one buffer is as if through a temporary.
#[test]
fn copy_tile_mappings_copies_them_in_queue_order() {
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(4);
    let (_w, cpu) = k.whole(&heap, 4);
    for t in 0..4 {
        fill(cpu, t, tag(0, t));
    }
    let a = k.reserved(4 * T);
    let b = k.reserved(4 * T);
    k.map_tiles(&a, 0, &heap, &[3, 2, 1, 0]);
    let (out, out_cpu) = k.committed(D3D12_HEAP_TYPE_READBACK, 4 * 256);
    // SAFETY: live buffers, ranges inside them.
    let before = k.record(|l| unsafe { l.CopyBufferRegion(&out, 0, &b, T, 256) });
    // SAFETY: as above.
    let after = k.record(|l| unsafe {
        for n in 0..3u64 {
            l.CopyBufferRegion(&out, 256 * (n + 1), &b, n * T, 256);
        }
    });
    let v = k.submit(&[&before]);
    let dst = D3D12_TILED_RESOURCE_COORDINATE {
        X: 1,
        ..Default::default()
    };
    let src = D3D12_TILED_RESOURCE_COORDINATE {
        X: 0,
        ..Default::default()
    };
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: 2,
        ..Default::default()
    };
    // SAFETY: both regions inside their buffers.
    unsafe {
        k.queue
            .CopyTileMappings(&b, &dst, &a, &src, &size, D3D12_TILE_MAPPING_FLAG_NONE)
    };
    let w = k.submit(&[&after]);
    k.wait(w.max(v));
    // SAFETY: mapped readback memory, the copies have run.
    let got = words(unsafe { std::slice::from_raw_parts(out_cpu, 4 * 256) });
    assert!(
        got[..64].iter().all(|&x| x == 0),
        "submitted before the copy: b's tile 1 unmapped, zeros"
    );
    assert!(
        got[64..128].iter().all(|&x| x == 0),
        "b's tile 0 not copied: zeros"
    );
    expect_tile(
        &got[128..192],
        tag(0, 3),
        0,
        "b's tile 1 shows a's tile 0 (heap 3)",
    );
    expect_tile(
        &got[192..],
        tag(0, 2),
        0,
        "b's tile 2 shows a's tile 1 (heap 2)",
    );

    // The source remapped: the destination keeps the tiles it was given.
    k.map_tiles(&a, 0, &heap, &[0, 0]);
    expect_tile(
        &k.gpu_words(&b, T, 64),
        tag(0, 3),
        0,
        "copied mappings stay after the source's remap",
    );

    // Within one buffer, overlapping: a = [0, 0, 1, 0] after the remap;
    // tiles 0..3 copied to 1..4 make [0, 0, 0, 1].
    let dst = D3D12_TILED_RESOURCE_COORDINATE {
        X: 1,
        ..Default::default()
    };
    let size = D3D12_TILE_REGION_SIZE {
        NumTiles: 3,
        ..Default::default()
    };
    // SAFETY: as above.
    unsafe {
        k.queue
            .CopyTileMappings(&a, &dst, &a, &src, &size, D3D12_TILE_MAPPING_FLAG_NONE)
    };
    let got = words(&k.gpu_read(&a, 0, 4 * TILE));
    for (n, t) in [0usize, 0, 0, 1].into_iter().enumerate() {
        expect_tile(
            &got[n * WORDS..n * WORDS + 64],
            tag(0, t),
            0,
            &format!("overlapping copy: tile {n}"),
        );
    }
}

/// `dst[i] = src[i] + 1` for 64 words, one group, no loop.
const ADD: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst.Store(id.x * 4, src.Load(id.x * 4) + 1); }
"#;

/// [`ADD`] through typed views (`Buffer<uint>`, `RWBuffer<uint>`), which
/// our D3D12 hands the shader as Metal texture buffers over the buffer.
const ADD_TYPED: &str = r#"
Buffer<uint> src : register(t0);
RWBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] + 1; }
"#;

/// [`ADD`] over a table of a raw view and a raw unordered view (`table`),
/// or over a root view and a root unordered view.
fn add_pipeline(device: &ID3D12Device, table: bool) -> (ID3D12RootSignature, ID3D12PipelineState) {
    pipeline(device, table, ADD)
}

/// `source`'s `main` as a compute pipeline over a table of a view and an
/// unordered view (`table`), or over a root view and a root unordered view.
fn pipeline(
    device: &ID3D12Device,
    table: bool,
    source: &str,
) -> (ID3D12RootSignature, ID3D12PipelineState) {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let ranges = [
        D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
        D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
    ]
    .map(|kind| D3D12_DESCRIPTOR_RANGE1 {
        RangeType: kind,
        NumDescriptors: 1,
        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        ..Default::default()
    });
    let root = |kind| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params: Vec<D3D12_ROOT_PARAMETER1> = if table {
        vec![D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                    NumDescriptorRanges: 2,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        }]
    } else {
        vec![
            root(D3D12_ROOT_PARAMETER_TYPE_SRV),
            root(D3D12_ROOT_PARAMETER_TYPE_UAV),
        ]
    };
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
    // SAFETY: plain D3D12 calls; the source, descriptions and blobs outlive them.
    unsafe {
        let mut code: Option<ID3DBlob> = None;
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("tiles"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )
        .expect("compiled");
        let code = code.expect("compiled");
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

/// Shaders reach reserved and placed buffers through views (a table of a
/// raw view of the reserved buffer and a raw unordered view of it) and
/// through root views by GPU address (the reserved buffer read, the
/// heap's placed buffer written); the CPU reads what they wrote at the
/// heap's address. After a remap, the table made before it reads and
/// writes the new tiles in the next submission.
#[test]
fn shaders_reach_reserved_and_placed_buffers_through_views() {
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(2);
    let (whole, cpu) = k.whole(&heap, 2);
    fill(cpu, 0, tag(0, 0));
    fill(cpu, 1, tag(0, 1));
    let r = k.reserved(2 * T);
    // Buffer tile 0 shows heap tile 1, buffer tile 1 heap tile 0.
    k.map_tiles(&r, 0, &heap, &[1, 0]);
    // SAFETY: plain D3D12 calls on live objects; every view lies inside its
    // buffer, and the dispatches are one group with no loop.
    unsafe {
        let views: ID3D12DescriptorHeap = k
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("a view heap");
        let at = views.GetCPUDescriptorHandleForHeapStart().ptr;
        let step = k
            .device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        // Reads 64 words from byte T + 256 (heap tile 0, word 64); writes
        // them from byte 512 (heap tile 1, word 128).
        k.device.CreateShaderResourceView(
            &r,
            Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        FirstElement: (T + 256) / 4,
                        NumElements: 64,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            }),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at },
        );
        k.device.CreateUnorderedAccessView(
            &r,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 512 / 4,
                        NumElements: 64,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            }),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at + step },
        );
        let (table_root, table_pso) = add_pipeline(&k.device, true);
        let dispatch_table = || {
            k.run(|l| {
                l.SetPipelineState(&table_pso);
                l.SetComputeRootSignature(&table_root);
                l.SetDescriptorHeaps(&[Some(views.clone())]);
                l.SetComputeRootDescriptorTable(0, views.GetGPUDescriptorHandleForHeapStart());
                l.Dispatch(1, 1, 1);
            });
        };
        dispatch_table();
        let got = words(std::slice::from_raw_parts(cpu.add(TILE + 512), 256));
        let want: Vec<u32> = (0..64).map(|n| word(tag(0, 0), 64 + n) + 1).collect();
        assert_eq!(
            got, want,
            "through views of the reserved buffer: heap tile 0 read, heap tile 1 written"
        );

        // Root views: the reserved buffer read from byte 1024 (heap tile 1,
        // word 256), the heap's placed buffer written at T + 2048 (heap tile
        // 1, word 512).
        let (root, pso) = add_pipeline(&k.device, false);
        k.run(|l| {
            l.SetPipelineState(&pso);
            l.SetComputeRootSignature(&root);
            l.SetComputeRootShaderResourceView(0, gpu_va(&r) + 1024);
            l.SetComputeRootUnorderedAccessView(1, gpu_va(&whole) + T + 2048);
            l.Dispatch(1, 1, 1);
        });
        let got = words(std::slice::from_raw_parts(cpu.add(TILE + 2048), 256));
        let want: Vec<u32> = (0..64).map(|n| word(tag(0, 1), 256 + n) + 1).collect();
        assert_eq!(got, want, "through root views by GPU address");

        // Remapped the other way round: the table made before reads heap
        // tile 1 and writes heap tile 0.
        k.map_tiles(&r, 0, &heap, &[0, 1]);
        dispatch_table();
        let got = words(std::slice::from_raw_parts(cpu.add(512), 256));
        let want: Vec<u32> = (0..64).map(|n| word(tag(0, 1), 64 + n) + 1).collect();
        assert_eq!(
            got, want,
            "a table made before the remap reads and writes the new tiles"
        );
    }
}

/// A reserved buffer far bigger than its tiles (8 GiB, past 32-bit
/// offsets): tiles mapped near its end read and write at their offsets.
#[test]
fn a_large_reserved_buffer_maps_tiles_far_in() {
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(2);
    let (_w, cpu) = k.whole(&heap, 2);
    fill(cpu, 0, tag(0, 0));
    fill(cpu, 1, tag(0, 1));
    let len = 8u64 << 30;
    let r = k.reserved(len);
    let tiles = (len / T) as u32;
    k.map_tiles(&r, tiles - 1, &heap, &[1]);
    k.map_tiles(&r, (4u64 << 30).div_ceil(T) as u32, &heap, &[0]);
    expect_tile(&k.gpu_words(&r, len - T, 64), tag(0, 1), 0, "the last tile");
    expect_tile(
        &k.gpu_words(&r, 4 << 30, 64),
        tag(0, 0),
        0,
        "the tile at 4 GiB",
    );
    k.gpu_write(&r, len - 4, &[0x9999_0009]);
    assert_eq!(
        read_word(cpu, 2 * TILE - 4),
        0x9999_0009,
        "the last word, written by the GPU"
    );
    let started = Instant::now();
    assert!(
        k.gpu_read(&r, 0, TILE).iter().all(|&b| b == 0),
        "an unmapped tile"
    );
    assert!(started.elapsed() < Duration::from_secs(5));
}

/// Typed views (`Buffer<uint>`, `RWBuffer<uint>`: Metal texture buffers
/// over the buffer's memory) of a buffer placed in a heap read and write
/// the heap's tiles, as raw views do, off the 256-byte boundary too, and so
/// the tiles a reserved buffer maps from that heap. A reserved buffer
/// itself has none: Metal makes no texture over a placement sparse buffer,
/// so its typed views are made without asking Metal for each (the view a
/// refused texture-buffer view gets, which reads nothing of the buffer) and
/// a caller views the heap's placed buffer or a copy instead.
#[test]
fn typed_views_reach_placed_buffers() {
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(2);
    let (whole, cpu) = k.whole(&heap, 2);
    fill(cpu, 0, tag(0, 0));
    fill(cpu, 1, tag(0, 1));
    let r = k.reserved(2 * T);
    // Buffer tile 0 shows heap tile 1, buffer tile 1 heap tile 0.
    k.map_tiles(&r, 0, &heap, &[1, 0]);
    // SAFETY: plain D3D12 calls on live objects; every view lies inside its
    // buffer, and the dispatches are one group with no loop.
    unsafe {
        let step = k
            .device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        // A table reading 64 words of `from` from word `first` and writing
        // them from word `to_first` of `to`.
        let table = |from: &ID3D12Resource, first: u64, to: &ID3D12Resource, to_first: u64| {
            let views: ID3D12DescriptorHeap = k
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("a view heap");
            let at = views.GetCPUDescriptorHandleForHeapStart().ptr;
            k.device.CreateShaderResourceView(
                from,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_UINT,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: first,
                            NumElements: 64,
                            ..Default::default()
                        },
                    },
                }),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at },
            );
            k.device.CreateUnorderedAccessView(
                to,
                None,
                Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_UINT,
                    ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                    Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_UAV {
                            FirstElement: to_first,
                            NumElements: 64,
                            ..Default::default()
                        },
                    },
                }),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at + step },
            );
            views
        };
        let (root, pso) = pipeline(&k.device, true, ADD_TYPED);
        let dispatch = |views: &ID3D12DescriptorHeap| {
            k.run(|l| {
                l.SetPipelineState(&pso);
                l.SetComputeRootSignature(&root);
                l.SetDescriptorHeaps(&[Some(views.clone())]);
                l.SetComputeRootDescriptorTable(0, views.GetGPUDescriptorHandleForHeapStart());
                l.Dispatch(1, 1, 1);
            });
        };
        let at = |byte: usize| words(std::slice::from_raw_parts(cpu.add(byte), 256));
        let want = |tag: u32, from: usize| -> Vec<u32> {
            (0..64).map(|n| word(tag, from + n) + 1).collect()
        };

        // Heap tile 0, word 64 read, heap tile 1, word 128 written.
        let placed = table(&whole, 64, &whole, T / 4 + 128);
        dispatch(&placed);
        assert_eq!(
            at(TILE + 512),
            want(tag(0, 0), 64),
            "typed views of a placed buffer"
        );
        // Off the 256-byte boundary: word 65 read, word 1025 written.
        let odd = table(&whole, 65, &whole, T / 4 + 1025);
        dispatch(&odd);
        assert_eq!(
            at(TILE + 4100),
            want(tag(0, 0), 65),
            "typed views of a placed buffer off the 256-byte boundary"
        );
        // What the GPU wrote through them, the reserved buffer shows at its
        // tile 0 (heap tile 1).
        assert_eq!(
            k.gpu_words(&r, 512, 64),
            want(tag(0, 0), 64),
            "the reserved buffer shows the typed views' writes"
        );

        // Typed views of the reserved buffer are made (as refused ones) and
        // bound; a dispatch through them neither fails nor hangs.
        let reserved = table(&r, T / 4 + 256, &r, 2048);
        let started = Instant::now();
        dispatch(&reserved);
        assert!(started.elapsed() < Duration::from_secs(5));
    }
}

/// What a view costs to make over a committed, a placed and a reserved
/// buffer: 4,096 typed views at offsets of their own (each a Metal texture
/// buffer made), the same again (each found), and as many raw ones. Run
/// by name: `-- --ignored --nocapture bench_view_creation`.
#[test]
#[ignore = "a measurement: run by name"]
fn bench_view_creation() {
    let Some(k) = Kit::new() else { return };
    const N: usize = 4096;
    let heap = k.heap(16);
    let (placed, _) = k.whole(&heap, 16);
    let reserved = k.reserved(16 * T);
    k.map_tiles(&reserved, 0, &heap, &(0..16).collect::<Vec<u32>>());
    let (committed, _) = k.committed(D3D12_HEAP_TYPE_UPLOAD, 16 * T);
    // SAFETY: plain D3D12 calls on live objects; every view lies inside its
    // buffer.
    unsafe {
        let views: ID3D12DescriptorHeap = k
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: N as u32,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("a view heap");
        let at = views.GetCPUDescriptorHandleForHeapStart().ptr;
        let step = k
            .device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let make = |r: &ID3D12Resource, raw: bool| {
            let started = Instant::now();
            for n in 0..N {
                k.device.CreateShaderResourceView(
                    r,
                    Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: if raw {
                            DXGI_FORMAT_R32_TYPELESS
                        } else {
                            DXGI_FORMAT_R32_UINT
                        },
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                FirstElement: (n * 64) as u64,
                                NumElements: 64,
                                StructureByteStride: 0,
                                Flags: if raw {
                                    D3D12_BUFFER_SRV_FLAG_RAW
                                } else {
                                    D3D12_BUFFER_SRV_FLAG_NONE
                                },
                            },
                        },
                    }),
                    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at + n * step },
                );
            }
            started.elapsed().as_secs_f64() * 1e6 / N as f64
        };
        for (name, r) in [
            ("committed", &committed),
            ("placed", &placed),
            ("reserved", &reserved),
        ] {
            let (first, again, raw) = (make(r, false), make(r, false), make(r, true));
            println!(
                "views of a {name} buffer, us each: typed, first made {first:.2}, made again {again:.2}; raw {raw:.2}"
            );
        }
    }
}

/// A tile written through one address in one submission and read through
/// another in the next, the two submitted back to back with no wait on the
/// CPU between them (what Mangrove's direct title memory does with pages a
/// title shows at two addresses): how many of `ROUNDS` reads see the write.
/// Through the heap's placed buffer then a reserved buffer's tile, and
/// through one tile of a reserved buffer then another showing the same heap
/// tile. Printed, not asserted: the spike found such reads stale without an
/// event or a CPU wait between writer and reader (B4).
#[test]
fn back_to_back_submissions_through_two_addresses_of_a_tile() {
    const ROUNDS: u32 = 200;
    let Some(k) = Kit::new() else { return };
    let heap = k.heap(2);
    let (whole, cpu) = k.whole(&heap, 2);
    fill(cpu, 0, tag(0, 0));
    fill(cpu, 1, tag(0, 1));
    let r = k.reserved(3 * T);
    // Buffer tiles 0 and 2 both show heap tile 1; tile 1 shows heap tile 0.
    k.map_tiles(&r, 0, &heap, &[1, 0, 1]);
    let (out, out_cpu) = k.committed(D3D12_HEAP_TYPE_READBACK, 256);
    // With `MANGROVE_D3D12_WAIT_BOUNDARY=1` a queue Wait between the two is an
    // event boundary on the GPU: then every read must see the write.
    let boundary = std::env::var("MANGROVE_D3D12_WAIT_BOUNDARY").is_ok_and(|v| v == "1");
    for (name, through_heap) in [
        (
            "the heap's placed buffer, then a reserved buffer's tile",
            true,
        ),
        (
            "one tile of a reserved buffer, then another showing the same heap tile",
            false,
        ),
    ] {
        let mut stale = 0;
        for round in 0..ROUNDS {
            let src: Vec<u32> = (0..64).map(|n| 0x5000_0000 + round * 64 + n).collect();
            let up = k.upload(&src);
            // SAFETY: live buffers, ranges inside them.
            let write = k.record(|l| unsafe {
                if through_heap {
                    l.CopyBufferRegion(&whole, T + 4096, &up, 0, 256);
                } else {
                    l.CopyBufferRegion(&r, 4096, &up, 0, 256);
                }
            });
            // SAFETY: as above.
            let read = k.record(|l| unsafe {
                l.CopyBufferRegion(&out, 0, &r, 2 * T + 4096, 256);
            });
            let written = k.submit(&[&write]);
            if boundary {
                // SAFETY: our queue and fence.
                unsafe { k.queue.Wait(&k.fence, written).expect("a queue wait") };
            }
            let v = k.submit(&[&read]);
            k.wait(v);
            // SAFETY: mapped readback memory, the copy has run.
            let got = words(unsafe { std::slice::from_raw_parts(out_cpu, 256) });
            stale += u32::from(got != src);
        }
        eprintln!(
            "back to back{}, written through {name}: {stale} of {ROUNDS} reads stale",
            if boundary {
                " with an event boundary between"
            } else {
                ""
            }
        );
        if boundary {
            assert_eq!(
                stale, 0,
                "behind an event boundary every read sees the write"
            );
        }
    }
}
