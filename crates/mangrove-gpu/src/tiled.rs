//! Host copies that read the title's physical pages in place
//! (`MANGROVE_PHYSICAL_TILES=1`, off by default).
//!
//! The title maps its physical pages (`XMemAllocatePhysicalPages`,
//! `XMemMapPhysicalPages`) into its buffers page by page. With the switch,
//! each section of those pages is a CPU-visible GPU heap
//! ([`crate::alias::PhysicalHeap`]) and the title's views of it are remapped
//! onto the heap, so the title's CPU writes land in GPU memory. A title
//! buffer whose pages all lie on such heaps then needs no copy: its host
//! copy is a reserved buffer whose 64 KiB tiles are those pages
//! (`UpdateTileMappings`), in the title's order, wherever they lie in the
//! heaps. The copy is zero-copy ([`Shadow::new_aliased`]): nothing is
//! refreshed into it, nothing copied back, and what shaders write the
//! title reads at once, as on the console.
//!
//! When the title maps other pages there, or unmaps them, the runtime
//! passes the new tiles ([`physical_retiled`]) and the copy's tiles follow
//! at once, on the host queue: work the GPU runs from then on reads the new
//! pages, as the console's GPU reads its page tables when it runs (a title
//! does not remap pages work in flight reads).
//!
//! The run on D3DMetal is the inplace probe's `remap_cpu_visible_tiles`:
//! reserved buffers over CPU-visible heap tiles in any order, remapped,
//! both ways coherent.

use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::alias::Tile;
use crate::shadow::Shadow;
use crate::watch::PAGE;

/// The runtime's lookup of the tiles showing title memory `[at, at + len)`
/// (page aligned), one per 64 KiB page in order, `None` where a page is not
/// on a GPU heap; `false` if it cannot tell.
pub type TileLookup = fn(usize, usize, &mut Vec<Option<Tile>>) -> bool;

static LOOKUP: OnceLock<TileLookup> = OnceLock::new();

/// Sets the runtime's [`TileLookup`].
pub fn on_physical_tiles(lookup: TileLookup) {
    let _ = LOOKUP.set(lookup);
}

/// A tiled copy: its first title page (page number), its reserved buffer,
/// and the tiles its pages show now (held, so their heaps outlive the
/// mapping).
struct Tiled {
    first: usize,
    copy: Weak<Shadow>,
    buffer: ID3D12Resource,
    tiles: Vec<Option<Tile>>,
    /// The copy reads one run of a heap's own buffer ([`physical_runs`]):
    /// its pages cannot follow a remap, so a remap under it takes the copy
    /// out instead, made again at its next use.
    direct: bool,
}

/// `MANGROVE_PHYSICAL_RUNS=1` (off by default; with `MANGROVE_PHYSICAL_TILES=1`):
/// a title buffer whose pages are one run of consecutive pages of a GPU
/// heap reads the heap's own placed buffer there, with no reserved buffer
/// over tiles. Shaders read reserved buffers slower: on an M5 Pro, reading
/// more title memory through them took the GPU from 118 to 195 ms a frame.
pub(crate) fn physical_runs() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PHYSICAL_RUNS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_PHYSICAL_RUNS"))
}

#[cfg(test)]
thread_local! {
    /// [`physical_runs`] on this test's thread.
    pub(crate) static TEST_PHYSICAL_RUNS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Copies made over physical pages since the last report: on one run of a
/// heap's buffer, over tiles, and ones on a run a remap took out.
static MADE: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The frame report's line for copies over physical pages, per frame over
/// `frames` (none while there are none).
pub(crate) fn log_made(frames: f64) {
    let m = MADE
        .each_ref()
        .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    if m.iter().any(|&n| n > 0.0) {
        tracing::info!(
            "copies over physical pages made per frame: on one run of a heap's buffer {:.2}, over tiles {:.2}; on a run a remap took out {:.2}",
            m[0],
            m[1],
            m[2]
        );
    }
}

/// The heap byte offset of `tiles` if they are one run of consecutive tiles
/// of a single heap, whose placed buffer then holds them in order.
fn one_run(tiles: &[Option<Tile>]) -> Option<(&Tile, u64)> {
    let first = tiles.first()?.as_ref()?;
    tiles
        .iter()
        .enumerate()
        .all(|(n, t)| {
            t.as_ref()
                .is_some_and(|t| t.heap == first.heap && t.index == first.index + n as u32)
        })
        .then(|| (first, u64::from(first.index) * PAGE as u64))
}

/// Finds a live `direct` tiled copy whose pages contain `tiles` in the same
/// order, returning `(canonical_shadow, canonical_start)` so virtual aliases of
/// the same multi-run physical pages share one host GPU buffer.
fn find_matching_direct(
    list: &[Tiled],
    tiles: &[Option<Tile>],
    sub_page_offset: u64,
    len: u64,
) -> Option<(Arc<Shadow>, u64)> {
    let need = tiles.len();
    let head = tiles.first()?.as_ref()?;
    for t in list {
        if !t.direct || t.tiles.len() < need {
            continue;
        }
        let Some(existing) = t.copy.upgrade() else {
            continue;
        };
        for sub in 0..=t.tiles.len() - need {
            let first_matches = t.tiles[sub]
                .as_ref()
                .is_some_and(|a| a.index == head.index && a.heap == head.heap);
            if !first_matches {
                continue;
            }
            let all_match = t.tiles[sub..sub + need]
                .iter()
                .zip(tiles)
                .all(|(a, b)| match (a, b) {
                    (Some(a), Some(b)) => a.index == b.index && a.heap == b.heap,
                    _ => false,
                });
            if all_match {
                let (existing_start, existing_len) = existing.range();
                let canonical_start = ((t.first + sub) * PAGE) as u64 + sub_page_offset;
                if canonical_start >= existing_start
                    && canonical_start
                        .checked_add(len)
                        .is_some_and(|end| end <= existing_start + existing_len)
                {
                    return Some((existing, canonical_start));
                }
            }
        }
    }
    None
}

static TILED: Mutex<Vec<Tiled>> = Mutex::new(Vec::new());

fn tiled() -> std::sync::MutexGuard<'static, Vec<Tiled>> {
    TILED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Remembers once `CreateReservedResource` returns an error (e.g. `E_NOTIMPL`
/// on `mangrove-d3d12`), avoiding repeated calls before falling back to
/// `OpenExistingHeapFromAddress`.
static RESERVED_UNSUPPORTED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// A zero-copy host copy of title buffer `[start, start + len)` over its
/// physical pages, if every page of it is on a GPU heap; `None` otherwise
/// (it is copied as before). Call without the buffers' lock: the lookup
/// takes the runtime's.
pub(crate) fn make(start: u64, len: u64) -> Option<Arc<Shadow>> {
    if len == 0 || !crate::alias::physical_tiles() {
        return None;
    }
    let lookup = LOOKUP.get()?;
    let first = start as usize / PAGE;
    let pages = (start.checked_add(len)? as usize).div_ceil(PAGE) - first;
    let mut tiles = Vec::with_capacity(pages);
    if !lookup(first * PAGE, pages * PAGE, &mut tiles)
        || tiles.len() != pages
        || tiles.iter().any(Option::is_none)
    {
        return None;
    }
    make_with_tiles(start, len, first, tiles)
}

/// A zero-copy host copy for a loose window `[window_start, window_start + window_len)`
/// covering `[need_start, need_end)` over physical GPU heap pages.
///
/// If every page covering `[need_start, need_end)` is backed by a GPU physical
/// heap, expands to the maximal contiguous run of physical pages inside the
/// window and wraps that sub-range in place, returning `(phys_start, phys_len, copy)`.
/// Call without holding `LOOSE` or `BUFFERS`.
pub(crate) fn make_loose(
    window_start: u64,
    window_len: u64,
    need_start: u64,
    need_end: u64,
) -> Option<(u64, u64, Arc<Shadow>)> {
    if window_len == 0 || need_start >= need_end || !crate::alias::physical_tiles() {
        return None;
    }
    let lookup = LOOKUP.get()?;
    let win_first = window_start as usize / PAGE;
    let win_end = window_start.checked_add(window_len)? as usize;
    let win_pages = win_end.div_ceil(PAGE).checked_sub(win_first)?;
    let need_first = need_start as usize / PAGE;
    let need_last = (need_end as usize).div_ceil(PAGE);
    if need_first < win_first || need_last > win_first + win_pages {
        return None;
    }
    let mut tiles = Vec::with_capacity(win_pages);
    if !lookup(win_first * PAGE, win_pages * PAGE, &mut tiles) || tiles.len() != win_pages {
        return None;
    }
    let req_lo = need_first - win_first;
    let req_hi = need_last - win_first;
    if tiles[req_lo..req_hi].iter().any(Option::is_none) {
        return None;
    }
    let mut lo = req_lo;
    while lo > 0 && tiles[lo - 1].is_some() {
        lo -= 1;
    }
    let mut hi = req_hi;
    while hi < win_pages && tiles[hi].is_some() {
        hi += 1;
    }
    let phys_first = win_first + lo;
    let phys_start = (phys_first * PAGE) as u64;
    let phys_len = ((hi - lo) * PAGE) as u64;
    let phys_tiles = tiles.drain(lo..hi).collect();
    let copy = make_with_tiles(phys_start, phys_len, phys_first, phys_tiles)?;
    Some((phys_start, phys_len, copy))
}

fn make_with_tiles(
    start: u64,
    len: u64,
    first: usize,
    tiles: Vec<Option<Tile>>,
) -> Option<Arc<Shadow>> {
    let pages = tiles.len();
    if physical_runs()
        && let Some((tile, at)) = one_run(&tiles)
    {
        let backing = tile.backing.clone();
        let base = at + (start - (first * PAGE) as u64);
        // SAFETY: a live buffer.
        let gpu = unsafe { backing.GetGPUVirtualAddress() };
        let copy = Shadow::new_aliased(
            backing.clone(),
            start as *mut u8,
            gpu + base,
            start,
            len,
            base,
        );
        let mut list = tiled();
        list.retain(|t| t.copy.strong_count() > 0);
        list.push(Tiled {
            first,
            copy: Arc::downgrade(&copy),
            buffer: backing,
            tiles,
            direct: true,
        });
        drop(list);
        MADE[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        static DIRECT: std::sync::Once = std::sync::Once::new();
        DIRECT.call_once(|| {
            tracing::info!(
                start = format_args!("{start:#x}"),
                len,
                "first title buffer read on one run of a physical heap's own buffer (MANGROVE_PHYSICAL_RUNS=1)"
            );
        });
        return Some(copy);
    }
    let host = crate::host::host()?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: (pages * PAGE) as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    let reserved = if RESERVED_UNSUPPORTED.load(std::sync::atomic::Ordering::Relaxed) {
        Err(windows::core::Error::from(
            windows::Win32::Foundation::E_NOTIMPL,
        ))
    } else {
        // SAFETY: plain creation with an output slot on this stack.
        unsafe {
            host.device.CreateReservedResource(
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        }
    };
    if let Err(error) = reserved {
        if error.code() == windows::Win32::Foundation::E_NOTIMPL {
            RESERVED_UNSUPPORTED.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        // Hosts without `CreateReservedResource` (such as `mangrove-d3d12`) can
        // wrap the title's already-contiguous virtual view of the physical
        // runs directly via `OpenExistingHeapFromAddress` (`direct: true`:
        // dropped and remade if `physical_retiled` changes a page).
        let base = start - (first * PAGE) as u64;
        let reused = {
            let mut list = tiled();
            list.retain(|t| t.copy.strong_count() > 0);
            find_matching_direct(&list, &tiles, base, len)
        };
        if let Some((canonical, canonical_start)) = reused {
            let copy = Shadow::new_aliased_view(&canonical, start, canonical_start, len);
            let buffer = canonical.buffer.clone();
            let mut list = tiled();
            list.retain(|t| t.copy.strong_count() > 0);
            list.push(Tiled {
                first,
                copy: Arc::downgrade(&copy),
                buffer,
                tiles,
                direct: true,
            });
            drop(list);
            MADE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Some(copy);
        }
        // Temporarily open any watch guards around buffer creation so hosts
        // without writable-alias wrapping never map a guarded page read-only.
        let _open = crate::watch::writing(first * PAGE, pages * PAGE);
        let opened = host.open_existing_buffer(first * PAGE, pages * PAGE);
        drop(_open);
        if let Some(mut tb) = opened {
            tb.cpu = start as *mut u8;
            tb.gpu += base;
            tb.offset += base;
            let buffer = tb.buffer.clone();
            crate::host::name(&buffer, || {
                format!("title buffer {start:#x}+{len:#x} on multi-run physical pages")
            });
            let copy = Shadow::new_in_place(tb, start, len);
            let mut list = tiled();
            list.retain(|t| t.copy.strong_count() > 0);
            list.push(Tiled {
                first,
                copy: Arc::downgrade(&copy),
                buffer,
                tiles,
                direct: true,
            });
            drop(list);
            MADE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            static FIRST_OPEN: std::sync::Once = std::sync::Once::new();
            FIRST_OPEN.call_once(|| {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    len,
                    "first multi-run physical title buffer wrapped in place (OpenExistingHeapFromAddress)"
                );
            });
            return Some(copy);
        }
        static WARNED_RESERVED: std::sync::Once = std::sync::Once::new();
        WARNED_RESERVED.call_once(|| {
            tracing::warn!(%error, len, "no reserved buffer over physical pages; copying multi-run buffers");
        });
        return None;
    }
    let buffer = buffer?;
    map(&host.queue(), &buffer, 0, &tiles);
    crate::host::name(&buffer, || {
        format!("title buffer {start:#x}+{len:#x} on physical pages")
    });
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let base = start - (first * PAGE) as u64;
    let copy = Shadow::new_aliased(
        buffer.clone(),
        start as *mut u8,
        gpu + base,
        start,
        len,
        base,
    );
    // A reserved buffer: on our D3D12 a Metal sparse buffer, of which Metal
    // makes no texture buffer, so typed views of it read copies of their
    // own (`shadow::for_view_of`).
    copy.set_sparse();
    {
        let mut list = tiled();
        list.retain(|t| t.copy.strong_count() > 0);
        list.push(Tiled {
            first,
            copy: Arc::downgrade(&copy),
            buffer,
            tiles,
            direct: false,
        });
    }
    MADE[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| {
        tracing::info!(
            start = format_args!("{start:#x}"),
            len,
            "first title buffer read on its physical pages in place"
        )
    });
    Some(copy)
}

/// The title's memory `[at, at + len)` now shows `tiles` (one per page; `None`
/// unmapped, or not on a GPU heap): copies over it map them at once.
pub fn physical_retiled(at: usize, len: usize, tiles: &[Option<Tile>]) {
    // Direct title memory: the arena maps them at the next submission.
    crate::direct::retiled(at, len, tiles);
    let mut list = tiled();
    list.retain(|t| t.copy.strong_count() > 0);
    if list.is_empty() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let (from, to) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let queue = host.queue();
    let mut moved = Vec::new();
    for t in list.iter_mut() {
        let (a, b) = (from.max(t.first), to.min(t.first + t.tiles.len()));
        if a >= b {
            continue;
        }
        if t.direct {
            let changed = (a..b).any(|page| {
                match (
                    &t.tiles[page - t.first],
                    tiles.get(page - from).and_then(Option::as_ref),
                ) {
                    (Some(was), Some(now)) => was.heap != now.heap || was.index != now.index,
                    _ => true,
                }
            });
            // Kept listed (its tiles hold the heaps) until the copy goes.
            if changed && let Some(copy) = t.copy.upgrade() {
                moved.push(copy);
            }
            continue;
        }
        for page in a..b {
            t.tiles[page - t.first] = tiles.get(page - from).cloned().flatten();
        }
        if t.tiles[a - t.first..b - t.first]
            .iter()
            .any(Option::is_none)
        {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    len,
                    "a title buffer read in place lost pages of a GPU heap: they read zeros"
                );
            });
        }
        map(
            &queue,
            &t.buffer,
            (a - t.first) as u32,
            &t.tiles[a - t.first..b - t.first],
        );
    }
    drop(list);
    for copy in moved {
        if crate::shadow::drop_copy(&copy) {
            MADE[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// A tile of zeros that unmapped pages show (one heap, made once).
fn zero_tile() -> Option<Tile> {
    static ZERO: OnceLock<Option<crate::alias::PhysicalHeap>> = OnceLock::new();
    ZERO.get_or_init(|| {
        let heap = crate::alias::PhysicalHeap::new(&crate::host::host()?.device, PAGE).ok()?;
        // SAFETY: the heap's own CPU view of one page.
        unsafe { (heap.cpu_address() as *mut u8).write_bytes(0, PAGE) };
        Some(heap)
    })
    .as_ref()?
    .tile(0)
}

/// Maps `buffer`'s tiles from `first` on to `tiles` (zeros where `None`), in
/// runs of one heap's consecutive tiles, one `UpdateTileMappings` a heap
/// with a region and range a run (our D3D12 turns each call into a
/// mapping of its own on the GPU).
fn map(queue: &ID3D12CommandQueue, buffer: &ID3D12Resource, first: u32, tiles: &[Option<Tile>]) {
    // D3DMetal leaves a tile mapped as it was when asked to map it null
    // (`a_buffer_on_gpu_physical_pages_is_read_and_written_in_place`): each
    // goes to a tile of zeros of our own instead, as D3D12 reads a null
    // tile. Shaders writing there (a title bug, as the memory is unmapped)
    // can leave other bytes in it.
    let zero = if tiles.iter().any(Option::is_none) {
        zero_tile()
    } else {
        None
    };
    // Per heap: its runs (buffer tile, heap tile, count).
    type Runs = Vec<(u32, u32, u32)>;
    let mut heaps: Vec<(ID3D12Heap, Runs)> = Vec::new();
    let mut k = 0;
    while k < tiles.len() {
        let Some(tile) = tiles[k].as_ref().or(zero.as_ref()) else {
            k += 1;
            continue;
        };
        let mut n = 1;
        if tiles[k].is_some() {
            while tiles.get(k + n).is_some_and(|next| {
                next.as_ref().is_some_and(|next| {
                    next.heap == tile.heap && next.index == tile.index + n as u32
                })
            }) {
                n += 1;
            }
        }
        let run = (first + k as u32, tile.index, n as u32);
        match heaps.iter_mut().find(|(h, _)| *h == tile.heap) {
            Some((_, runs)) => runs.push(run),
            None => heaps.push((tile.heap.clone(), vec![run])),
        }
        k += n;
    }
    for (heap, runs) in heaps {
        let starts: Vec<D3D12_TILED_RESOURCE_COORDINATE> = runs
            .iter()
            .map(|r| D3D12_TILED_RESOURCE_COORDINATE {
                X: r.0,
                ..Default::default()
            })
            .collect();
        let sizes: Vec<D3D12_TILE_REGION_SIZE> = runs
            .iter()
            .map(|r| D3D12_TILE_REGION_SIZE {
                NumTiles: r.2,
                ..Default::default()
            })
            .collect();
        let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; runs.len()];
        let offsets: Vec<u32> = runs.iter().map(|r| r.1).collect();
        let counts: Vec<u32> = runs.iter().map(|r| r.2).collect();
        let n = runs.len() as u32;
        // SAFETY: regions of our reserved buffer onto a live heap's tiles,
        // a range a region, the arrays `n` long.
        unsafe {
            queue.UpdateTileMappings(
                buffer,
                n,
                Some(starts.as_ptr()),
                Some(sizes.as_ptr()),
                &heap,
                n,
                Some(flags.as_ptr()),
                Some(offsets.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }
}
