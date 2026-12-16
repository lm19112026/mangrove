//! Reserved buffers (`CreateReservedResource`) whose 64 KiB tiles are tiles
//! of the heaps of [`super`] (`UpdateTileMappings`, `CopyTileMappings`), and
//! their tiling (`GetResourceTiling`), behind `TARPON_D3D12_TILES=1` (after
//! lobomfz's xmem fork 37bb30f96's VA arena, by concept: a buffer whose
//! pages follow the title's mappings).
//!
//! A reserved buffer is a Metal 4 placement sparse buffer of 64 KiB pages
//! (tarponmsc's `tiles_buffer_create`). Its GPU address is the buffer's, so
//! views, root views and copies reach it by address, as they reach a
//! committed buffer ([`BUFFERS`]); the CPU has no address of it (`Map`
//! fails, as D3D12's does for reserved resources).
//!
//! # Order
//!
//! D3D12 maps tiles on a queue, in submission order: work submitted before
//! an `UpdateTileMappings` sees the old tiles, work submitted after it the
//! new ones, however long either takes on the GPU. Every queue here encodes
//! into our one `MTLCommandQueue`, in the order of the encoder lock
//! (`submit::lock`), while Metal maps a sparse buffer's pages on a
//! `MTL4CommandQueue` of tarponmsc's. So each call is a submission of its
//! own at the place the title made it: under the encoder lock, one command
//! buffer on our queue holds
//!
//! 1. an encoder behind everything before it (it waits for the fence every
//!    encoder of ours updates at its end, and every submission ends behind,
//!    `order`), after which the command buffer signals the queue's tiles
//!    event to `after`;
//! 2. a wait for the event to reach `signal`, which the MTL4 queue sets once
//!    it has mapped the pages, having waited for `after` first;
//! 3. an encoder after that wait that updates the same fence, so every
//!    encoder after it, which waits for that fence, runs on the new tiles.
//!
//! A command buffer's event wait holds back only its own later passes, and
//! its signal follows only its own earlier ones, so the two fence encoders
//! carry the order to and from the command buffers around it, as the fence
//! carries it between all our encoders. Values grow by two per call, taken
//! under the encoder lock, which is the order our command buffers reach the
//! GPU in: the event only ever rises. The command buffer goes through
//! `Batch::metal`, committed as any submission's is, after the submission
//! before it; the MTL4 queue's wait for `after` keeps the mapping behind
//! that work however long it lasts.
//!
//! With a second Metal queue (`lanes`, `TARPON_ASYNC_QUEUE=1`) a mapping
//! is ordered against both, whichever queue asked for it: it goes on the
//! first's command buffer as above, behind a marker the second sets once
//! its work so far is done, and the second's later work waits for the
//! tiles event to reach `signal`. Waited for on the CPU
//! (`TARPON_D3D12_TILES_CPU_WAIT`), every command buffer committed so far,
//! on either queue, is done first.
//!
//! `D3D12_TILE_MAPPING_FLAG_NO_HAZARD` (the caller vouches that no work
//! submitted before reads or writes the tiles it maps: pages that showed
//! nothing until then) leaves out step 1, so the mapping overlaps the work
//! before it on the GPU; the work after it still waits for it.
//!
//! Null ranges unmap (tarponmsc maps such pages onto a zero page of its
//! own: an unmapped page may still be reached on Apple's GPUs). A range
//! onto one heap tile (`D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE`) maps each
//! page onto it alone, Metal's mappings walking heap and buffer in step.
//! Several pages of one heap tile are coherent for the GPU's reads only:
//! writes through one of them can be missed through the others (as two
//! Metal buffers over the same pages, #221), which is reported once for a
//! buffer shaders may write.
//!
//! The tiles each reserved buffer shows are kept on the CPU in the same
//! order (changed only under the encoder lock), for `CopyTileMappings` and
//! so that a call maps only what it changes. A mapped tile holds its heap,
//! so a heap outlives every reserved buffer that shows its tiles; a tile
//! mapped elsewhere holds it on until the event shows the new mapping made
//! (the work before it, which may read the old tile, is done by then).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use tarpon_metal::render::Chain;
use tarpon_metal::{CmdBase, CmdFence, CmdFillBuffer, blit};

/// Pages of a reserved buffer mapped onto consecutive pages of one heap,
/// and pages unmapped (tarponmsc's).
pub(crate) use tarpon_metal::{TileOp as Op, TileUnmap as Unmap};

/// A sparse buffer: its Metal buffer, GPU address and bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sparse {
    pub buffer: Handle,
    pub gpu: u64,
    /// What tarponmsc's release takes back.
    pub len: u64,
}

/// tarponmsc's tiles calls this part makes (a stub of them in tests).
pub(crate) trait Api: Send + Sync {
    /// A sparse buffer of `len` bytes (whole tiles) with 64 KiB pages.
    fn buffer_create(&self, gpu: &Gpu, len: u64) -> Result<Sparse, String>;
    fn buffer_release(&self, gpu: &Gpu, buffer: &Sparse);
    /// Encodes into our command buffer `cmdbuf` (no encoder open) that its
    /// queue's tiles event is set to `value` once its earlier passes are done.
    fn signal(&self, cmdbuf: Handle, value: u64) -> Result<(), String>;
    /// Encodes into `cmdbuf` (no encoder open) that its later passes wait
    /// for the tiles event to reach `value`.
    fn wait(&self, cmdbuf: Handle, value: u64) -> Result<(), String>;
    /// On the MTL4 queue that goes with our `queue`: waits for its tiles
    /// event to reach `after`, unmaps `unmap` and maps `ops` of `buffer`,
    /// then sets the event to `signal`. Commits nothing on `queue` and never
    /// waits for the GPU; keeps the buffer and the heaps until it is done.
    fn map(
        &self,
        queue: Handle,
        buffer: Handle,
        ops: &[Op],
        unmap: &[Unmap],
        after: u64,
        signal: u64,
    ) -> Result<(), String>;
    /// The value our `queue`'s tiles event has reached.
    fn reached(&self, queue: Handle) -> u64;
    /// Our `queue`'s tiles event (`id<MTLSharedEvent>`), for another queue
    /// of ours to wait for (`lanes`); `None` where there is none.
    fn event(&self, queue: Handle) -> Option<Handle> {
        let _ = queue;
        None
    }
    /// Waits on the CPU, `timeout_ms` at most, until our `queue`'s tiles
    /// event has reached `value`: whether it has.
    fn wait_cpu(&self, queue: Handle, value: u64, timeout_ms: u64) -> bool;
}

/// tarponmsc's tiles calls, where it has them.
fn api() -> Option<&'static dyn Api> {
    #[cfg(test)]
    if let Some(api) = tests::TEST_API.with(std::cell::Cell::get) {
        return Some(api);
    }
    metal_api()
}

/// Whether reserved buffers are made: tarponmsc has its tiles calls.
pub(crate) fn available() -> bool {
    api().is_some()
}

/// tarponmsc's tiles calls on Metal (`tarpon_msc_tiles`), where this
/// tarponmsc has them.
fn metal_api() -> Option<&'static dyn Api> {
    static API: OnceLock<Option<Metal>> = OnceLock::new();
    API.get_or_init(|| {
        let msc = gpu()?.msc?;
        msc.has_tiles().then_some(Metal(msc))
    })
    .as_ref()
    .map(|m| m as &dyn Api)
}

/// [`Api`] through `tarpon_metal::Msc`'s tiles calls.
struct Metal(&'static tarpon_metal::Msc);

impl Api for Metal {
    fn buffer_create(&self, gpu: &Gpu, len: u64) -> Result<Sparse, String> {
        // SAFETY: our live device.
        let b = unsafe { self.0.tiles_buffer_create(gpu.device, len, TILE) }?;
        Ok(Sparse {
            buffer: b.buffer,
            gpu: b.gpu,
            len: b.len,
        })
    }
    fn buffer_release(&self, _gpu: &Gpu, buffer: &Sparse) {
        let b = tarpon_metal::TilesBuffer {
            buffer: buffer.buffer,
            gpu: buffer.gpu,
            len: buffer.len,
            page: TILE,
        };
        // SAFETY: a sparse buffer of `buffer_create`, released once.
        unsafe { self.0.tiles_buffer_release(&b) };
    }
    fn signal(&self, cmdbuf: Handle, value: u64) -> Result<(), String> {
        // SAFETY: our command buffer, uncommitted, no encoder open.
        unsafe { self.0.tiles_cmdbuf_signal(cmdbuf, value) }
    }
    fn wait(&self, cmdbuf: Handle, value: u64) -> Result<(), String> {
        tarpon_metal::quit_drain::note_tiles_wait(value);
        // SAFETY: as above.
        unsafe { self.0.tiles_cmdbuf_wait(cmdbuf, value) }
    }
    fn map(
        &self,
        queue: Handle,
        buffer: Handle,
        ops: &[Op],
        unmap: &[Unmap],
        after: u64,
        signal: u64,
    ) -> Result<(), String> {
        tarpon_metal::quit_drain::note_tiles_wait(after);
        // SAFETY: our queue, a live sparse buffer of `buffer_create` and
        // live heaps (held by the tiles that show them).
        unsafe {
            self.0
                .tiles_map_ordered(queue, buffer, ops, unmap, after, signal)
        }
    }
    fn reached(&self, queue: Handle) -> u64 {
        // SAFETY: our live queue.
        unsafe { self.0.tiles_event(queue) }.map_or(0, |(_, value)| value)
    }
    fn event(&self, queue: Handle) -> Option<Handle> {
        // SAFETY: our live queue.
        unsafe { self.0.tiles_event(queue) }
            .ok()
            .map(|(event, _)| event)
            .filter(|&e| e != 0)
    }
    fn wait_cpu(&self, queue: Handle, value: u64, timeout_ms: u64) -> bool {
        // Kicked while late, where this tarponmsc can ([`kicks`]).
        static NO_KICKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let kicks = kicks();
        if kicks != 0 && !NO_KICKS.load(Ordering::Relaxed) {
            // SAFETY: our live queue.
            match unsafe {
                self.0
                    .tiles_wait_kicked(queue, value, timeout_ms, KICK_PATIENCE_MS, kicks)
            } {
                Ok(()) => return true,
                Err(why) if why.contains("unknown tiles op") => {
                    NO_KICKS.store(true, Ordering::Relaxed);
                    eprintln!(
                        "tarpon-d3d12: this tarponmsc has no kicked wait (TARPON_D3D12_TILES_KICKS): late tile mappings are only waited for"
                    );
                }
                Err(_) => return false,
            }
        }
        // SAFETY: our live queue.
        unsafe { self.0.tiles_wait(queue, value, timeout_ms) }
    }
}

/// `TARPON_QUIT_DRAIN`: raises the tiles event of each Metal queue to the
/// largest value any wait on it named, so no command buffer stays blocked on
/// a mapping that will not come (those waits are encoded inside
/// tarponmsc, which the other shutdown signal cannot see). How many events
/// were raised.
pub(crate) fn signal_for_exit(gpu: &Gpu) -> usize {
    let max = tarpon_metal::quit_drain::tiles_wait_max();
    let (Some(msc), Some(events)) = (gpu.msc, gpu.wm.events.as_ref()) else {
        return 0;
    };
    if max == 0 || !msc.has_tiles() {
        return 0;
    }
    let mut queues = vec![gpu.queue];
    if let Some(l) = crate::lanes::second() {
        queues.push(l.queue);
    }
    if let Some(l) = crate::lanes::third() {
        queues.push(l.queue);
    }
    let mut n = 0;
    for q in queues {
        // SAFETY: our live queue; the event is its tiles event.
        let Ok((event, value)) = (unsafe { msc.tiles_event(q) }) else {
            continue;
        };
        if let (true, Some(to)) = (event != 0, tarpon_metal::quit_drain::raise_to(value, max)) {
            // SAFETY: a winemetal call on the queue's live event.
            unsafe { (events.MTLSharedEvent_signalValue)(event, to) };
            n += 1;
        }
    }
    n
}

/// How long a mapping waited for on the CPU may take before it is late and
/// kicked ([`kicks`]).
const KICK_PATIENCE_MS: u64 = 50;

/// What tarponmsc tries while a mapping waited for on the CPU is late
/// (`TARPON_D3D12_TILES_KICKS`, a sum of 1: an empty command buffer on our
/// queue, 2: an empty MTL4 command buffer on the MTL4 queue, 4: a page of
/// another sparse buffer mapped on a second MTL4 queue, 8: the late mapping
/// made again on that queue; 15 by default, 0 for none). Each is told on
/// stderr with its time, so a run shows which gets the mapping going (in two
/// GTA runs the MTL4 queue left mappings that wait for nothing
/// lying for 0.5 to 5 s).
fn kicks() -> u64 {
    static ON: OnceLock<u64> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TARPON_D3D12_TILES_KICKS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(15)
    })
}

/// The tile a reserved buffer's tile shows: of `heap`, whose Metal heap is
/// `metal`, the `index`th.
#[derive(Clone)]
struct Mapped {
    /// Held while the tile shows it.
    _heap: ID3D12Heap,
    metal: Handle,
    index: u32,
}

impl Mapped {
    fn key(&self) -> (Handle, u32) {
        (self.metal, self.index)
    }
}

/// A reserved buffer ([`Resource::tiles`]): dropped with its resource, it
/// takes the buffer out of [`BUFFERS`] and the residency set and releases it.
pub(crate) struct Reserved {
    sparse: Sparse,
    /// Its tiles.
    tiles: u32,
    /// Shaders may write it (unordered access, a render target).
    writable: bool,
    api: &'static dyn Api,
    /// The heap tile each mapped tile shows, as the mappings submitted so
    /// far leave it (changed only under the encoder lock).
    map: Mutex<BTreeMap<u32, Mapped>>,
}

impl Drop for Reserved {
    fn drop(&mut self) {
        let va = self.sparse.gpu;
        {
            let mut buffers = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
            if buffers
                .get(&va)
                .is_some_and(|&(_, b)| b == self.sparse.buffer)
            {
                buffers.remove(&va);
            }
        }
        buffers_changed();
        BUFFER_CPU
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&va);
        if let Some(g) = gpu() {
            // Out of the residency set once the work sent before is done,
            // kept alive until then (the release lets go of ours).
            residency::leave_tiles(g, self.sparse.buffer);
            self.api.buffer_release(g, &self.sparse);
        }
        super::alias::reserved_dropped(
            self.map
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .values()
                .map(Mapped::key),
        );
        // The heaps its tiles hold go after the buffer (the fields drop
        // after this).
    }
}

/// The reserved buffer behind `r`, if it is one.
fn reserved_of(r: Option<&ID3D12Resource>) -> Option<&Reserved> {
    resource::of(r)?.tiles.as_ref()?.downcast_ref::<Reserved>()
}

/// Whether `r` is a reserved buffer.
pub(crate) fn is(r: &Resource) -> bool {
    r.tiles.as_ref().is_some_and(|t| t.is::<Reserved>())
}

/// A typed view (`Buffer<T>`, `RWBuffer<T>`) was asked of a reserved
/// buffer. Shaders read typed views through a Metal texture buffer, and
/// Metal makes none over a placement sparse buffer
/// (`newTextureWithDescriptor:offset:bytesPerRow:` gives nil for shared,
/// private and untracked descriptors alike): the view is the one a refused
/// texture-buffer view gets, as it was when Metal was asked for each.
/// Asking cost a Metal call and a line on stderr a view (in a game with
/// 17,000 such views a frame, 8.4 us each against 0.44 us without tiles,
/// and a million lines), so it is told the first time and every 100,000th.
/// A caller that needs typed views of such memory makes them of a buffer
/// placed in the heap (`super::placed`), whose Metal buffer is the heap's
/// own, or of a copy.
pub(crate) fn refused_typed(format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT) {
    static REFUSED: AtomicU64 = AtomicU64::new(0);
    let n = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 {
        tracing::warn!(
            ?format,
            "tarpon-d3d12: a typed view of a reserved buffer reads nothing (Metal makes no texture buffer over a sparse buffer); view a buffer placed in the heap, or a copy"
        );
    }
    if n == 1 || n.is_multiple_of(100_000) {
        eprintln!(
            "tarpon-d3d12: no texture-buffer view of a reserved buffer as {format:?} ({n} so far): Metal makes none over a sparse buffer, typed shaders read nothing through it"
        );
    }
}

/// A tiles heap's Metal heap and its tiles.
fn heap_info(heap: &ID3D12Heap) -> Option<(Handle, u32)> {
    #[cfg(test)]
    if let Ok(h) = heap.cast_object_ref::<tests::FakeHeap>() {
        return Some((h.metal, h.tiles));
    }
    let h = super::heap_of(heap)?;
    Some((h.metal, (h.size / TILE).min(u64::from(u32::MAX)) as u32))
}

/// `CreateReservedResource` of `desc`: a buffer whose tiles show nothing
/// until mapped. Textures are not made.
pub(crate) fn create(
    gpu: &'static Gpu,
    desc: &D3D12_RESOURCE_DESC,
    device: ID3D12Device2,
) -> windows_core::Result<Resource> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        stub("ID3D12Device::CreateReservedResource of a texture");
        return Err(E_NOTIMPL.into());
    }
    let Some(api) = api() else {
        stub("ID3D12Device::CreateReservedResource (tarponmsc has no tiles)");
        return Err(E_NOTIMPL.into());
    };
    let tiles = desc.Width.div_ceil(TILE);
    if tiles == 0 || tiles > u64::from(u32::MAX) {
        return Err(E_INVALIDARG.into());
    }
    let sparse = api.buffer_create(gpu, tiles * TILE).map_err(|why| {
        eprintln!(
            "tarpon-d3d12: no sparse buffer of {} bytes ({why})",
            tiles * TILE
        );
        windows_core::Error::from(E_OUTOFMEMORY)
    })?;
    residency::add_tiles(sparse.buffer);
    crate::keeper::start();
    BUFFERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(sparse.gpu, (desc.Width, sparse.buffer));
    buffers_changed();
    BUFFER_CPU
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(sparse.gpu, 0);
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        tracing::info!(
            len = desc.Width,
            "tarpon-d3d12: first reserved buffer (TARPON_D3D12_TILES=1)"
        );
    });
    Ok(Resource {
        device,
        desc: *desc,
        buffer: sparse.buffer,
        gpu: sparse.gpu,
        cpu: std::ptr::null_mut(),
        texture: 0,
        texture_id: 0,
        mips: 1,
        slices: 1,
        format: 0,
        wrapped: 0,
        base: 0,
        tiles: Some(Box::new(Reserved {
            sparse,
            tiles: tiles as u32,
            writable: (desc.Flags
                & (D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                    | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET))
                .0
                != 0,
            api,
            map: Mutex::new(BTreeMap::new()),
        })),
        destroyed: std::sync::OnceLock::new(),
    })
}

/// `GetResourceTiling` of a reserved buffer: false for any other resource.
/// A buffer is one subresource of 64 KiB tiles in a row, with no mips.
///
/// # Safety
/// The pointers are null or the caller's, writable, `subs` for as many
/// tilings as `*count` says.
pub(crate) unsafe fn tiling(
    r: Option<&ID3D12Resource>,
    total: *mut u32,
    packed: *mut D3D12_PACKED_MIP_INFO,
    shape: *mut D3D12_TILE_SHAPE,
    count: *mut u32,
    first: u32,
    subs: *mut D3D12_SUBRESOURCE_TILING,
) -> bool {
    let Some(reserved) = reserved_of(r) else {
        return false;
    };
    // SAFETY: by the caller.
    unsafe {
        if !total.is_null() {
            total.write(reserved.tiles);
        }
        if !packed.is_null() {
            packed.write(D3D12_PACKED_MIP_INFO::default());
        }
        if !shape.is_null() {
            shape.write(D3D12_TILE_SHAPE {
                WidthInTexels: TILE as u32,
                HeightInTexels: 1,
                DepthInTexels: 1,
            });
        }
        if !count.is_null() {
            let n = u32::from(first == 0 && count.read() > 0);
            if n == 1 && !subs.is_null() {
                subs.write(D3D12_SUBRESOURCE_TILING {
                    WidthInTiles: reserved.tiles,
                    HeightInTiles: 1,
                    DepthInTiles: 1,
                    StartTileIndexInOverallResource: 0,
                });
            }
            count.write(n);
        }
    }
    true
}

/// A range of `UpdateTileMappings`, of `count` tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Range {
    /// Onto the heap's tiles from `offset` on.
    Map { offset: u32, count: u32 },
    /// Onto nothing.
    Null(u32),
    /// Left as they are.
    Skip(u32),
    /// All onto the heap's tile `offset`.
    Reuse { offset: u32, count: u32 },
}

impl Range {
    fn count(self) -> u32 {
        match self {
            Range::Map { count, .. } | Range::Reuse { count, .. } => count,
            Range::Null(count) | Range::Skip(count) => count,
        }
    }
}

/// What a call does to a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    /// Shows the heap's tile.
    Map(u32),
    /// Shows nothing.
    Null,
}

/// The regions of a buffer of `tiles` tiles that `UpdateTileMappings`
/// names: (first tile, tiles). With neither coordinates nor sizes, the
/// whole buffer; without sizes, a tile at each coordinate.
///
/// # Safety
/// `starts` and `sizes` are null or the caller's arrays of `n`.
unsafe fn regions(
    n: u32,
    starts: *const D3D12_TILED_RESOURCE_COORDINATE,
    sizes: *const D3D12_TILE_REGION_SIZE,
    tiles: u32,
) -> Vec<(u32, u32)> {
    if starts.is_null() && sizes.is_null() {
        return if n == 0 { Vec::new() } else { vec![(0, tiles)] };
    }
    (0..n as usize)
        .map(|i| {
            // SAFETY: by the caller, `n` of each where not null.
            unsafe {
                let start = if starts.is_null() {
                    0
                } else {
                    starts.add(i).read().X
                };
                let count = if sizes.is_null() {
                    1
                } else {
                    let s = sizes.add(i).read();
                    if s.NumTiles == 0 && s.UseBox.as_bool() {
                        s.Width
                            .saturating_mul(u32::from(s.Height.max(1)))
                            .saturating_mul(u32::from(s.Depth.max(1)))
                    } else {
                        s.NumTiles
                    }
                };
                (start, count)
            }
        })
        .collect()
}

/// The ranges of an `UpdateTileMappings` whose regions hold `total` tiles.
/// Without flags, each maps; without counts, one range takes them all
/// (more take a tile each); without offsets, each starts at tile 0.
///
/// # Safety
/// `flags`, `offsets` and `counts` are null or the caller's arrays of `n`.
unsafe fn ranges(
    n: u32,
    flags: *const D3D12_TILE_RANGE_FLAGS,
    offsets: *const u32,
    counts: *const u32,
    total: u32,
) -> Vec<Range> {
    (0..n as usize)
        .map(|i| {
            // SAFETY: by the caller, `n` of each where not null.
            let (flag, offset, count) = unsafe {
                (
                    if flags.is_null() {
                        0
                    } else {
                        flags.add(i).read().0
                    },
                    if offsets.is_null() {
                        0
                    } else {
                        offsets.add(i).read()
                    },
                    if counts.is_null() {
                        if n == 1 { total } else { 1 }
                    } else {
                        counts.add(i).read()
                    },
                )
            };
            if flag & D3D12_TILE_RANGE_FLAG_NULL.0 != 0 {
                Range::Null(count)
            } else if flag & D3D12_TILE_RANGE_FLAG_SKIP.0 != 0 {
                Range::Skip(count)
            } else if flag & D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE.0 != 0 {
                Range::Reuse { offset, count }
            } else {
                Range::Map { offset, count }
            }
        })
        .collect()
}

/// What `regions` of a buffer of `tiles` tiles show after the call, the
/// ranges taking their tiles in order across the regions (a later one
/// over an earlier one where regions overlap). Tiles past the buffer, and
/// heap tiles past the heap's `heap_tiles`, are left as they are (the
/// debug layer refuses such calls).
fn assign(
    regions: &[(u32, u32)],
    ranges: &[Range],
    tiles: u32,
    heap_tiles: u32,
) -> BTreeMap<u32, Change> {
    let mut out = BTreeMap::new();
    let mut ranges = ranges.iter().copied();
    let mut range = ranges.next();
    let mut used = 0u32;
    for &(start, count) in regions {
        for k in 0..count {
            while let Some(r) = range
                && used >= r.count()
            {
                range = ranges.next();
                used = 0;
            }
            let Some(r) = range else {
                return out;
            };
            let change = match r {
                Range::Map { offset, .. } => offset.checked_add(used).map(Change::Map),
                Range::Reuse { offset, .. } => Some(Change::Map(offset)),
                Range::Null(_) => Some(Change::Null),
                Range::Skip(_) => None,
            };
            used += 1;
            let Some(tile) = start.checked_add(k).filter(|&t| t < tiles) else {
                continue;
            };
            match change {
                Some(Change::Map(i)) if i >= heap_tiles => {}
                Some(c) => {
                    out.insert(tile, c);
                }
                None => {}
            }
        }
    }
    out
}

/// The Metal calls for `changed` (tile, the heap tile it shows now or none;
/// ascending): consecutive tiles onto consecutive tiles of one heap in one
/// op, consecutive tiles onto nothing in one unmap.
fn ops(changed: &[(u32, Option<(Handle, u32)>)]) -> (Vec<Op>, Vec<Unmap>) {
    let mut ops: Vec<Op> = Vec::new();
    let mut unmaps: Vec<Unmap> = Vec::new();
    for &(tile, to) in changed {
        let page = u64::from(tile);
        match to {
            Some((heap, index)) => {
                let index = u64::from(index);
                match ops.last_mut() {
                    Some(o)
                        if o.heap == heap
                            && o.buffer_page + o.count == page
                            && o.heap_page + o.count == index =>
                    {
                        o.count += 1;
                    }
                    _ => ops.push(Op {
                        buffer_page: page,
                        heap,
                        heap_page: index,
                        count: 1,
                    }),
                }
            }
            None => match unmaps.last_mut() {
                Some(u) if u.buffer_page + u.count == page => u.count += 1,
                _ => unmaps.push(Unmap {
                    buffer_page: page,
                    count: 1,
                }),
            },
        }
    }
    (ops, unmaps)
}

/// `ID3D12CommandQueue::UpdateTileMappings` on the queue at `queue` (its
/// address, which names it in the stall report), for a reserved buffer of
/// ours; anything else is reported and left.
///
/// # Safety
/// The pointers are null or the caller's arrays, as D3D12 says.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn update(
    queue: usize,
    resource: Option<&ID3D12Resource>,
    n_regions: u32,
    starts: *const D3D12_TILED_RESOURCE_COORDINATE,
    sizes: *const D3D12_TILE_REGION_SIZE,
    heap: Option<&ID3D12Heap>,
    n_ranges: u32,
    flags: *const D3D12_TILE_RANGE_FLAGS,
    offsets: *const u32,
    counts: *const u32,
    flags_of_call: D3D12_TILE_MAPPING_FLAGS,
) {
    let Some(r) = reserved_of(resource) else {
        stub("ID3D12CommandQueue::UpdateTileMappings of a resource not reserved here");
        return;
    };
    // SAFETY: by the caller.
    let regions = unsafe { regions(n_regions, starts, sizes, r.tiles) };
    let total = regions
        .iter()
        .fold(0u32, |sum, &(_, n)| sum.saturating_add(n));
    // SAFETY: by the caller.
    let ranges = unsafe { ranges(n_ranges, flags, offsets, counts, total) };
    let target = heap.and_then(|h| {
        let info = heap_info(h);
        if info.is_none() {
            stub("ID3D12CommandQueue::UpdateTileMappings onto a heap not made by CreateHeap with TARPON_D3D12_TILES=1");
        }
        info.map(|(metal, tiles)| (h, metal, tiles))
    });
    if r.writable
        && target.is_some()
        && ranges
            .iter()
            .any(|g| matches!(g, Range::Reuse { count, .. } if *count > 1))
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!("tarpon-d3d12: a heap tile at several tiles of a buffer shaders may write: their writes through one are not seen through the others");
            eprintln!("tarpon-d3d12: UpdateTileMappings maps one heap tile at several tiles of a writable reserved buffer: GPU writes through one are not seen through the others");
        });
    }
    let assigned = assign(&regions, &ranges, r.tiles, target.map_or(0, |t| t.2));
    let changes: Vec<(u32, Option<Mapped>)> = assigned
        .into_iter()
        .filter_map(|(tile, change)| match change {
            Change::Null => Some((tile, None)),
            Change::Map(index) => target.map(|(heap, metal, _)| {
                (
                    tile,
                    Some(Mapped {
                        _heap: heap.clone(),
                        metal,
                        index,
                    }),
                )
            }),
        })
        .collect();
    if changes.is_empty() {
        return;
    }
    mapped(queue, r, no_hazard(flags_of_call), || changes);
}

/// `ID3D12CommandQueue::CopyTileMappings`: `size`'s tiles of `dst` from
/// `dst_start` on show what those of `src` from `src_start` on show, as the
/// mappings submitted before leave them (the same buffer too, as if through
/// a copy).
///
/// # Safety
/// The pointers are null or the caller's, as D3D12 says.
pub(crate) unsafe fn copy(
    queue: usize,
    dst: Option<&ID3D12Resource>,
    dst_start: *const D3D12_TILED_RESOURCE_COORDINATE,
    src: Option<&ID3D12Resource>,
    src_start: *const D3D12_TILED_RESOURCE_COORDINATE,
    size: *const D3D12_TILE_REGION_SIZE,
    flags: D3D12_TILE_MAPPING_FLAGS,
) {
    let (Some(d), Some(s)) = (reserved_of(dst), reserved_of(src)) else {
        stub("ID3D12CommandQueue::CopyTileMappings of resources not reserved here");
        return;
    };
    // SAFETY: by the caller.
    let (to, from, n) = unsafe {
        let one = regions(1, dst_start, size, d.tiles);
        (
            one.first().map_or(0, |r| r.0),
            src_start.as_ref().map_or(0, |c| c.X),
            one.first().map_or(0, |r| r.1),
        )
    };
    let n = n
        .min(d.tiles.saturating_sub(to))
        .min(s.tiles.saturating_sub(from));
    if n == 0 {
        return;
    }
    mapped(queue, d, no_hazard(flags), || {
        let table = s.map.lock().unwrap_or_else(|e| e.into_inner());
        (0..n)
            .map(|k| (to + k, table.get(&(from + k)).cloned()))
            .collect()
    });
}

/// Whether the caller vouches that no work submitted before reaches the
/// tiles mapped (`D3D12_TILE_MAPPING_FLAG_NO_HAZARD`).
fn no_hazard(flags: D3D12_TILE_MAPPING_FLAGS) -> bool {
    // `TARPON_GPU_RELEASE_EXACT=1`: the vouching is not taken on trust. A
    // mapping that overlaps the work before it remaps pages that work may
    // still read (a page the caller saw as never mapped may be read as
    // zeros by a flight in the air), so every mapping waits for it.
    flags.0 & D3D12_TILE_MAPPING_FLAG_NO_HAZARD.0 != 0 && !epochs::lists_enabled()
}

/// The event values a mapping waits for and sets: two more each time,
/// taken under the encoder lock.
static VALUES: AtomicU64 = AtomicU64::new(0);

/// Four bytes the fence encoders fill: an encoder with nothing in it may
/// not run its fence commands.
fn scratch(gpu: &Gpu) -> Option<Handle> {
    static SCRATCH: OnceLock<Option<Handle>> = OnceLock::new();
    *SCRATCH.get_or_init(|| {
        let b = gpu
            .wm
            .new_buffer(gpu.device, 16, tarpon_metal::STORAGE_PRIVATE)
            .map(|(b, _, _)| b);
        if let Some(b) = b {
            residency::add(b);
        }
        b
    })
}

/// A blit encoder in `cmdbuf` that waits for `fence` and updates it.
fn fence_encoder(gpu: &Gpu, cmdbuf: Handle, fence: Handle) {
    if fence == 0 {
        // Work is waited for piece by piece: what came before is done.
        return;
    }
    let wm = gpu.wm;
    // SAFETY: winemetal calls on our command buffer and its new encoder;
    // the chain lives until `encodeCommands` returns.
    unsafe {
        let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
        let mut c = Chain::default();
        c.push(CmdFence {
            base: CmdBase::new(blit::WAIT_FOR_FENCE),
            fence,
        });
        if let Some(scratch) = scratch(gpu) {
            c.push(CmdFillBuffer {
                base: CmdBase::new(blit::FILL_BUFFER),
                buffer: scratch,
                offset: 0,
                length: 4,
                value: 0,
            });
        }
        c.push(CmdFence {
            base: CmdBase::new(blit::UPDATE_FENCE),
            fence,
        });
        if let Some(head) = c.link() {
            (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head);
        }
        (wm.MTLCommandEncoder_endEncoding)(encoder);
    }
}

/// The heaps tiles showed before a mapping, held until the tiles event
/// reaches its value: (value, heaps).
static RETIRED: Mutex<std::collections::VecDeque<(u64, Vec<ID3D12Heap>)>> =
    Mutex::new(std::collections::VecDeque::new());

/// Lets go of the heaps of mappings the tiles event shows done.
fn let_go(api: &dyn Api, queue: Handle) {
    let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
    if retired.is_empty() {
        return;
    }
    let reached = api.reached(queue);
    let mut gone = Vec::new();
    while retired.front().is_some_and(|(value, _)| *value <= reached) {
        gone.extend(retired.pop_front().map(|(_, heaps)| heaps));
    }
    // Released without the lock: a heap's release goes to tarponmsc.
    drop(retired);
    drop(gone);
}

/// How long a mapping is waited for on the CPU ([`cpu_wait`]) at most: the
/// work after it goes on without it then, as it would behind a command
/// buffer the GPU gave up after 5 s.
const CPU_WAIT_MS: u64 = 60_000;

/// Which mappings are waited for on the CPU, under the encoder lock, in
/// place of a command buffer of ours that waits for the tiles event
/// (`TARPON_D3D12_TILES_CPU_WAIT`, 0 by default): 1, those that wait for no
/// work before them (`NO_HAZARD`); 2, all: a mapping that waits for the work
/// before it first waits here until every command buffer committed so far
/// is done (nothing else is committed meanwhile: the encoder lock), then
/// maps as one that waits for nothing. The work after it is encoded and
/// committed once the MTL4 queue has mapped, so it is ordered as before;
/// what changes is who waits when the MTL4 queue is slow (in two GTA
/// runs, 0.2 to 5 s for a few tiles): the submitting thread, where a
/// command buffer waiting for the event that long is failed by the GPU's
/// timeout (`kIOGPUCommandBufferCallbackErrorTimeout` after 5 s) and holds
/// our queue's place on the GPU meanwhile. With 2 no command buffer of
/// ours ever waits for the tiles event, and none signals it. Work held
/// back uncommitted (`TarponExecuteHeld`) is before it too: such a
/// mapping waits for the hold's release first (`submit::wait_for_release`).
fn cpu_wait() -> u8 {
    #[cfg(test)]
    if let Some(mode) = tests::TEST_CPU_WAIT.with(std::cell::Cell::get) {
        return mode;
    }
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = match std::env::var("TARPON_D3D12_TILES_CPU_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            _ => 0,
        };
        if mode != 0 {
            let which = if mode == 1 {
                "NO_HAZARD tile mappings are"
            } else {
                "every tile mapping is"
            };
            tracing::info!(
                "tarpon-d3d12: {which} waited for on the CPU (TARPON_D3D12_TILES_CPU_WAIT={mode})"
            );
            eprintln!(
                "tarpon-d3d12: {which} waited for on the CPU (TARPON_D3D12_TILES_CPU_WAIT={mode})"
            );
        }
        mode
    })
}

/// Whether a mapping waited for on the CPU ([`cpu_wait`]) keeps the
/// residency set from being committed until the MTL4 queue has made it
/// (`TARPON_D3D12_TILES_RESIDENCY_HOLD`, on unless 0): `residency::hold`.
/// A mapping in a command buffer of ours cannot: nothing tells when the
/// MTL4 queue is done with it but the GPU.
fn residency_hold() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_D3D12_TILES_RESIDENCY_HOLD").map_or(true, |v| v != "0");
        eprintln!(
            "tarpon-d3d12: the residency set is {} while a tile mapping waited for on the CPU is in flight (TARPON_D3D12_TILES_RESIDENCY_HOLD)",
            if on { "not committed" } else { "committed as ever" }
        );
        on
    })
}

/// Mappings so far: calls that changed tiles, tiles changed, and calls
/// that did not wait for the work before them (`NO_HAZARD`).
pub(crate) static MAPPINGS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// tarpon-gpu's gate for tile mappings (`TARPON_PIPELAND=mapwait`,
/// its `host::mapwait`): 0 none, else an `extern "system" fn(u32) -> u32`.
static GATE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `TarponSetMappingGate` sets it (none takes it back).
pub(crate) fn set_gate(gate: Option<unsafe extern "system" fn(u32) -> u32>) {
    GATE.store(gate.map_or(0, |g| g as usize), Ordering::Release);
}

/// Asks tarpon-gpu's gate whether a mapping may be committed: with
/// `wait`, before the encoder lock is taken, it returns once it may (it
/// waits on the CPU for the landings of the flights in the air that a
/// flight waits for on the GPU); without, under the encoder lock, it only
/// looks. True without a gate.
fn gate(wait: bool) -> bool {
    let g = GATE.load(Ordering::Acquire);
    if g == 0 {
        return true;
    }
    // SAFETY: set by `TarponSetMappingGate` to a function of that type,
    // which lives as long as the process.
    let gate = unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(u32) -> u32>(g) };
    // SAFETY: the gate takes any value.
    unsafe { gate(u32::from(wait)) != 0 }
}

/// Submits the tiles of `r` that `changes` names (computed under the
/// encoder lock, from the tiles of reserved buffers as the mappings before
/// left them) as a submission of its own on `queue` (module docs): behind
/// the work before it unless `no_hazard`.
///
/// With tarpon-gpu's gate ([`gate`], `TARPON_PIPELAND=mapwait`), a
/// mapping behind the work before it first waits, holding none of our
/// locks, until no committed work waits on the GPU for a landing still to
/// come, and looks again under the encoder lock: a mapping ordered behind
/// such work would wait for that landing, which may need this lock or run
/// copies on the second lane behind the mapping (a cycle). A `NO_HAZARD`
/// mapping waits for nothing before it and does not ask.
fn mapped(
    queue: usize,
    r: &Reserved,
    no_hazard: bool,
    changes: impl FnOnce() -> Vec<(u32, Option<Mapped>)>,
) {
    let Some(gpu) = gpu() else { return };
    let (_one, mut batch) = loop {
        if !no_hazard {
            gate(true);
        }
        let one = debug::serial();
        residency::flush(gpu);
        let_go(r.api, gpu.queue);
        let batch = submit::Batch::new(gpu, queue, 0);
        if no_hazard || gate(false) {
            break (one, batch);
        }
        // A launch announced a wait meanwhile: nothing was encoded; the
        // lock goes with the batch.
        drop(batch);
        drop(one);
    };
    // The encoder lock is held from here on: the tables, the values and
    // the command buffer go in the order of submissions.
    let changes = changes();
    let mut table = r.map.lock().unwrap_or_else(|e| e.into_inner());
    let mut last: BTreeMap<u32, Option<Mapped>> = BTreeMap::new();
    for (tile, to) in changes {
        last.insert(tile, to);
    }
    let changed: Vec<(u32, Option<Mapped>)> = last
        .into_iter()
        .filter(|(tile, to)| table.get(tile).map(Mapped::key) != to.as_ref().map(Mapped::key))
        .collect();
    if changed.is_empty() {
        return;
    }
    let keys: Vec<(u32, Option<(Handle, u32)>)> = changed
        .iter()
        .map(|(tile, to)| (*tile, to.as_ref().map(Mapped::key)))
        .collect();
    let (ops, unmaps) = ops(&keys);
    let after = VALUES.fetch_add(2, Ordering::Relaxed) + 1;
    let signal = after + 1;
    let api = r.api;
    let buffer = r.sparse.buffer;
    let mut mapped = false;
    let mut failed = None;
    static LABEL: OnceLock<Arc<str>> = OnceLock::new();
    let label = LABEL.get_or_init(|| Arc::from("tile mappings"));
    let before = submit::flight();
    let event = api.reached(gpu.queue);
    let mut traced = 0;
    // A mapping that waits for nothing, waited for here on the CPU
    // ([`cpu_wait`]): no command buffer of ours waits for the event. The
    // encoder lock is held, so the work after it is committed after it.
    let mode = cpu_wait();
    let on_cpu = mode == 2 || (no_hazard && mode == 1);
    if on_cpu {
        let mut behind = std::time::Duration::ZERO;
        if !no_hazard {
            // Behind everything before it, what is held too
            // (`TarponExecuteHeld`): done before the pages change.
            let started = std::time::Instant::now();
            submit::wait_for_release_mapping();
            // Bounded: work that waits on the GPU for a landing that waits
            // for this encoder lock must not stall the machine (a GPU wait
            // held a presentable surface until WindowServer's watchdog,
            // 2026-12-15). Not a normal run: told loudly.
            let left = submit::wait_idle_for(std::time::Duration::from_secs(5));
            if left != 0 {
                eprintln!(
                    "tarpon-d3d12: a tile mapping waited 5 s on the CPU for the work before it ({left} command buffers still in flight): it goes on (a landing that the work waits for is stuck)"
                );
            }
            behind = started.elapsed();
        }
        // An event boundary's signal of an earlier value comes first
        // ([`LAST_BOUNDARY`]).
        let last = LAST_BOUNDARY.load(Ordering::Acquire);
        if last != 0 && api.reached(gpu.queue) < last {
            api.wait_cpu(gpu.queue, last, CPU_WAIT_MS);
        }
        // No commit of the residency set while the mapping is in flight
        // ([`residency_hold`]).
        let _resident = residency_hold().then(residency::hold);
        crate::mtl4::mapping_after_runs(gpu);
        match api.map(gpu.queue, buffer, &ops, &unmaps, 0, signal) {
            Ok(()) => {
                mapped = true;
                let started = std::time::Instant::now();
                let reached = api.wait_cpu(gpu.queue, signal, CPU_WAIT_MS);
                trace::waited_on_cpu(
                    started.elapsed(),
                    reached,
                    &format!(
                        "sparse buffer {buffer:#x}: {} tiles in {} runs onto heap tiles and {} unmapped, {}; the MTL4 queue sets the tiles event to {signal}, it was at {event}; before it: {before}",
                        changed.len(),
                        ops.len(),
                        unmaps.len(),
                        if no_hazard {
                            "NO_HAZARD".to_string()
                        } else {
                            format!(
                                "after {:.1} ms waiting here for the work before it",
                                behind.as_secs_f64() * 1e3
                            )
                        }
                    ),
                );
            }
            Err(why) => failed = Some(why),
        }
    }
    // With a second lane (`lanes`), the mapping is in the order of both:
    // behind the other lane's work so far (a marker it sets once that is
    // done, waited for here before `after`), and the other lane's later work
    // behind the mapping (it waits for the tiles event to reach `signal`).
    let others = if !on_cpu && !no_hazard && crate::lanes::active() {
        crate::lanes::mark_for_mapping(gpu, 0, GATE.load(Ordering::Acquire) != 0)
    } else {
        Vec::new()
    };
    if !on_cpu {
        batch.metal(Some(label), |cmdbuf, fence| {
            traced = cmdbuf;
            // Behind everything before it, then the event set to `after`.
            if !no_hazard {
                if let Some(events) = gpu.wm.events.as_ref() {
                    for m in &others {
                        // SAFETY: a winemetal call on our open command
                        // buffer, no encoder open; the lane's live event.
                        unsafe { events.encode_wait(cmdbuf, m.event, m.value) };
                    }
                }
                fence_encoder(gpu, cmdbuf, fence);
                if let Err(why) = api.signal(cmdbuf, after) {
                    failed = Some(why);
                    return;
                }
            }
            let wait_for = if no_hazard { 0 } else { after };
            crate::mtl4::mapping_after_runs(gpu);
            if let Err(why) = api.map(gpu.queue, buffer, &ops, &unmaps, wait_for, signal) {
                failed = Some(why);
                return;
            }
            mapped = true;
            // Everything after it behind the mapping.
            if let Err(why) = api.wait(cmdbuf, signal) {
                failed = Some(why);
            }
            fence_encoder(gpu, cmdbuf, fence);
        });
    }
    if let Some(why) = failed {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::error!(%why, "tarpon-d3d12: tile mappings failed");
            eprintln!("tarpon-d3d12: tile mappings failed ({why})");
        });
    }
    if !mapped {
        return;
    }
    LAST_MAPPED.fetch_max(signal, Ordering::AcqRel);
    // The other lane's later work behind the mapping (`lanes`); waited for
    // on the CPU, it was made before anything after it is committed.
    if !on_cpu
        && crate::lanes::active()
        && let Some(event) = api.event(gpu.queue)
    {
        crate::lanes::wait_for_mapping(
            gpu,
            0,
            GATE.load(Ordering::Acquire) != 0,
            event,
            signal,
        );
    }
    let number = MAPPINGS[0].fetch_add(1, Ordering::Relaxed) + 1;
    MAPPINGS[1].fetch_add(changed.len() as u64, Ordering::Relaxed);
    trace::begin(trace::Trace {
        number,
        cmdbuf: traced,
        d3d12_queue: queue,
        queue: gpu.queue,
        api,
        buffer,
        tiles: changed.len(),
        ops: ops.len(),
        single: ops.iter().filter(|o| o.count == 1).count(),
        unmaps: unmaps.len(),
        no_hazard,
        after,
        signal,
        event,
        before,
        committed: std::time::Instant::now(),
        reached_after: None,
        reached_signal: None,
        // Committed in `Batch::metal`, under the encoder lock: the last.
        seq: submit::committed_seq(),
        head: None,
        told: false,
    });
    MAPPINGS[2].fetch_add(u64::from(no_hazard), Ordering::Relaxed);
    let mut old = Vec::new();
    for (tile, to) in changed {
        let now = to.as_ref().map(Mapped::key);
        let was = match to {
            Some(m) => table.insert(tile, m),
            None => table.remove(&tile),
        };
        super::alias::map_changed(was.as_ref().map(Mapped::key), now);
        old.extend(was.map(|m| m._heap));
    }
    drop(table);
    if !old.is_empty() {
        RETIRED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push_back((signal, old));
    }
    // Committed with the encoder lock let go.
    drop(batch);
}

/// A Metal queue of ours that maps nothing itself (the second lane's,
/// `lanes`) reads the zero tiles that holes are mapped onto as well, so it
/// needs their residency set too: tarponmsc adds that set to a queue at its
/// first mapping that unmaps anything. So one page of a sparse buffer of
/// this call's own is unmapped on `queue` once, waited for on the CPU.
pub(crate) fn prime_zeros(gpu: &'static Gpu, queue: Handle) {
    if !super::on() {
        return;
    }
    let Some(api) = api() else { return };
    let sparse = match api.buffer_create(gpu, TILE) {
        Ok(s) => s,
        Err(why) => {
            eprintln!(
                "tarpon-d3d12: no sparse buffer to give the second Metal queue the zero tiles ({why})"
            );
            return;
        }
    };
    let signal = VALUES.fetch_add(2, Ordering::Relaxed) + 2;
    let unmap = [Unmap {
        buffer_page: 0,
        count: 1,
    }];
    match api.map(queue, sparse.buffer, &[], &unmap, 0, signal) {
        Ok(()) => {
            if !api.wait_cpu(queue, signal, 10_000) {
                eprintln!(
                    "tarpon-d3d12: the second Metal queue's first unmapping not done in 10 s"
                );
            }
        }
        Err(why) => {
            eprintln!("tarpon-d3d12: the zero tiles not resident on the second Metal queue ({why})")
        }
    }
    // A mapping in flight keeps the buffer until it is done.
    api.buffer_release(gpu, &sparse);
}

/// What `TARPON_D3D12_WAIT_BOUNDARY` says.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum BoundaryMode {
    Off,
    /// `1`: at every `Wait`.
    Always,
    /// `cond`: at a `Wait` of the title's only while some heap tile has two
    /// addresses ([`super::alias`]) and work was submitted since the last
    /// boundary on that lane. The direct memory's waits for writers of pages
    /// shown twice (`TARPON_DIRECT_ALIASES`) do not call `Wait` in this mode:
    /// they stay CPU waits (`tarpon-gpu`'s `direct::apply`).
    Cond,
}

pub(crate) fn boundary_mode() -> BoundaryMode {
    static ON: OnceLock<BoundaryMode> = OnceLock::new();
    *ON.get_or_init(|| {
        let mode = match std::env::var("TARPON_D3D12_WAIT_BOUNDARY").as_deref() {
            Ok("1") => BoundaryMode::Always,
            Ok("cond") => BoundaryMode::Cond,
            _ => BoundaryMode::Off,
        };
        match mode {
            BoundaryMode::Always => eprintln!("tarpon-d3d12: a queue's Wait puts an event boundary between the work before and after it (TARPON_D3D12_WAIT_BOUNDARY=1)"),
            BoundaryMode::Cond => eprintln!("tarpon-d3d12: a queue's Wait puts an event boundary only while a heap tile has two addresses and work came since the last one (TARPON_D3D12_WAIT_BOUNDARY=cond)"),
            BoundaryMode::Off => {}
        }
        mode
    })
}

/// Whether `ID3D12CommandQueue::Wait` puts an event boundary on the GPU
/// (`TARPON_D3D12_WAIT_BOUNDARY=1` or `cond`, off by default;
/// [`boundary_for_wait`]).
pub(crate) fn wait_boundary() -> bool {
    boundary_mode() != BoundaryMode::Off
}

/// Boundaries by what became of the `Wait`s: put in, left out because no
/// tile had two addresses, left out because no work came since the last.
static BOUNDARY_COUNTS: [AtomicU64; 3] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
/// The command buffer count after each lane's last boundary.
static LAST_BOUNDARY_SEQ: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// What a `Wait` on `queue`'s `lane` does about the event boundary: the
/// boundary where the mode says (see [`BoundaryMode`]). Left out only when
/// nothing can read stale: no tile has two addresses (a tile with one has no
/// other address to read through, and a mapping that ended an alias was an
/// event of its own), or no command buffer was committed since this lane's
/// last boundary (nothing was written between the two).
pub(crate) fn boundary_for_wait(queue: usize, lane: usize) -> bool {
    match boundary_mode() {
        BoundaryMode::Off => false,
        BoundaryMode::Always => {
            BOUNDARY_COUNTS[0].fetch_add(1, Ordering::Relaxed);
            boundary(queue, lane)
        }
        BoundaryMode::Cond => {
            let slot = &LAST_BOUNDARY_SEQ[lane.min(LAST_BOUNDARY_SEQ.len() - 1)];
            if super::alias::aliased() == 0 {
                BOUNDARY_COUNTS[1].fetch_add(1, Ordering::Relaxed);
                return false;
            }
            if submit::committed_seq() == slot.load(Ordering::Acquire) {
                BOUNDARY_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                return false;
            }
            BOUNDARY_COUNTS[0].fetch_add(1, Ordering::Relaxed);
            let ok = boundary(queue, lane);
            slot.store(submit::committed_seq(), Ordering::Release);
            ok
        }
    }
}

/// The line of the once-a-frame report: boundaries per frame by what became
/// of them, and the tiles at two addresses now. `None` while off.
pub(crate) fn boundary_report(per: f64) -> Option<String> {
    if boundary_mode() == BoundaryMode::Off {
        return None;
    }
    let n = |i: usize| BOUNDARY_COUNTS[i].swap(0, Ordering::Relaxed) as f64 / per;
    let (aliased, twice) = super::alias::counts();
    Some(format!(
        "tarpon-d3d12: event boundaries per frame: {:.1} put in, {:.1} left out (no heap tile at two addresses), {:.1} left out (no work since the last) (TARPON_D3D12_WAIT_BOUNDARY {:?}); heap tiles at two addresses now: {aliased} ({twice} mapped twice or more, the rest mapped and placed)",
        n(0),
        n(1),
        n(2),
        boundary_mode()
    ))
}

/// The value the last mapping signals on the tiles event (0: none).
static LAST_MAPPED: AtomicU64 = AtomicU64::new(0);

/// The tiles event value the work recorded from now on is behind (0: none
/// yet): the last mapping's or event boundary's signal. A Metal 4 run
/// ([`crate::mtl4`]) commits on an MTL4 queue of its own, which no mapping
/// is in the order of: the run waits for this value on that queue.
pub(crate) fn last_signal() -> u64 {
    LAST_MAPPED
        .load(Ordering::Acquire)
        .max(LAST_BOUNDARY.load(Ordering::Acquire))
}

/// The value the last [`boundary`] signals on the tiles event (0: none):
/// a mapping waited for on the CPU first waits for it, so that the MTL4
/// queue's signal of a later value is not followed by this earlier one.
static LAST_BOUNDARY: AtomicU64 = AtomicU64::new(0);

/// An event boundary on `queue` (the address that names it in the stall
/// report), at the place in submission order where it is asked for: a
/// command buffer of its own whose first encoder is behind everything
/// before it, which then signals the tiles event and waits for that value,
/// and whose second encoder everything after it is behind. On Metal a tile
/// written through one address (a heap's own buffer, or one tile of a
/// sparse buffer) is read stale through another by work submitted right
/// after (`tests/tiles.rs`: 199 of 200 reads back to back), unless the
/// reader is behind an event the writer signals or the CPU waited for the
/// writer between them. This is the event, with nobody waiting on the CPU.
/// False if it could not be put in.
pub(crate) fn boundary(queue: usize, lane: usize) -> bool {
    let (Some(gpu), Some(api)) = (gpu(), api()) else {
        return false;
    };
    let _one = debug::serial();
    // On the waiting queue's lane (`lanes`): its own tiles event.
    let mut batch = submit::Batch::on_lane(gpu, queue, 0, lane);
    let value = VALUES.fetch_add(2, Ordering::Relaxed) + 1;
    let mut ok = true;
    static LABEL: OnceLock<Arc<str>> = OnceLock::new();
    let label = LABEL.get_or_init(|| Arc::from("event boundary"));
    batch.metal(Some(label), |cmdbuf, fence| {
        fence_encoder(gpu, cmdbuf, fence);
        ok = api.signal(cmdbuf, value).is_ok() && api.wait(cmdbuf, value).is_ok();
        fence_encoder(gpu, cmdbuf, fence);
    });
    // Only the first lane's tiles event is the mappings' (`mapped`).
    if ok && lane == 0 {
        LAST_BOUNDARY.fetch_max(value, Ordering::AcqRel);
    }
    drop(batch);
    ok
}

/// A keeper (`crate::keeper`): a command buffer of its own on
/// our queue, in submission order, whose one blit encoder copies four bytes
/// of a scratch buffer of ours within it, behind everything before it (the
/// fence every encoder of ours waits for and updates). Real work on the
/// queue that holds the residency sets, nothing of the title's touched.
/// False if it could not be put in.
pub(crate) fn keep() -> bool {
    let Some(gpu) = gpu() else { return false };
    let Some(scratch) = scratch(gpu) else {
        return false;
    };
    let _one = debug::serial();
    let mut batch = submit::Batch::new(gpu, 0, 0);
    static LABEL: OnceLock<Arc<str>> = OnceLock::new();
    let label = LABEL.get_or_init(|| Arc::from("keeper"));
    batch.metal(Some(label), |cmdbuf, fence| {
        let wm = gpu.wm;
        // SAFETY: winemetal calls on our command buffer and its new encoder;
        // the chain lives until `encodeCommands` returns.
        unsafe {
            let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
            let mut c = Chain::default();
            if fence != 0 {
                c.push(CmdFence {
                    base: CmdBase::new(blit::WAIT_FOR_FENCE),
                    fence,
                });
            }
            c.push(tarpon_metal::CmdCopyBuffer {
                base: CmdBase::new(blit::COPY_BUFFER_TO_BUFFER),
                src: scratch,
                src_offset: 0,
                dst: scratch,
                dst_offset: 8,
                length: 4,
            });
            if fence != 0 {
                c.push(CmdFence {
                    base: CmdBase::new(blit::UPDATE_FENCE),
                    fence,
                });
            }
            if let Some(head) = c.link() {
                (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head);
            }
            (wm.MTLCommandEncoder_endEncoding)(encoder);
        }
    });
    drop(batch);
    true
}

pub(crate) mod trace;

#[cfg(test)]
mod tests;
