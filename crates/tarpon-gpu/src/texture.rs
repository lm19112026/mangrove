//! Texture contents the title writes itself (decision 0007, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory changed since the last detiling
//! ([`crate::watch`], which follows writes through every mapping of the
//! same physical pages) in the runtime's memory; elsewhere, the whole memory
//! compared with the bytes last detiled at every submission that samples it.
//!
//! Both refresh paths detile only the subresources whose bytes changed: the
//! tracked one those whose bytes hash differently from the bytes last
//! detiled (or, for a subresource that owns a changed page, only the rows
//! whose tiled bytes changed, copied through a `D3D12_BOX`), the compared
//! one those that a differing run touches. A change inside one mip does not
//! detile the others.
//!
//! shortcut: a change to an untracked texture, or to a page the subresource
//! shares with other data, detiles the whole subresource.
//!
//! Textures read through descriptor tables are brought up to date, and for
//! shaders that index the heap themselves every texture with a resource
//! object the heap views (`crate::bindless`); textures the title placed in
//! memory itself are not made for the heap (see `descriptor::host`). Plane
//! 0 is uploaded (every mip and array slice), depth and stencil planes are
//! not.

use std::sync::{Arc, Mutex, OnceLock};

use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use windows::Win32::Graphics::Direct3D12::*;

use crate::backend::{
    BufferState, HostCommands, HostMemory, HostTextures, TextureBox, TextureCopyLocation,
    TextureFootprint, TextureState,
};
#[cfg(feature = "diagnostics")]
use crate::copystat::{C, add, time_texture_upload};
use crate::host::{HostList, host};
use crate::object::This;
use windows::core::Interface;

mod bytes;
#[cfg(target_arch = "x86_64")]
pub(crate) mod direct_read;
mod span_hash;

pub(crate) use bytes::log as log_bytes;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: how a staging buffer lays out the host
/// texture's subresources, and what was last detiled. The buffer itself is
/// taken for each upload from a small pool shared by all textures
/// ([`staging_buffer`]; kept for each texture's life, the buffers took its
/// size again in system memory: 2.6-2.8 GB with placed textures made on
/// read, run integ2).
pub(crate) struct Staging {
    /// A staging buffer's bytes.
    size: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: tarpon_formats::texture::Layout,
    /// Mips per array slice.
    mips: u32,
    memory: *const u8,
    /// The memory's pages changed since detiled (none: not the runtime's
    /// memory, compared instead).
    tracked: Option<crate::watch::Tracked>,
    /// Untracked, over title memory read in place (direct title memory):
    /// counted apart by `TARPON_TEXTURE_BYTES` ([`bytes`]); false unless
    /// that switch is on.
    in_place: bool,
    /// True once real readable title memory has been uploaded at least once.
    uploaded_once: std::sync::atomic::AtomicBool,
    /// Whether the last upload of a plane-like texture (`crate::blank_probe`)
    /// read all zeros (`TARPON_BLANK_PROBE=1`; false otherwise).
    blank: std::sync::atomic::AtomicBool,
    /// Forces a refresh on the next pass even when a tracker reports clean
    /// (e.g. a pre-staged worker upload was discarded before reaching the GPU).
    /// Shared with the heaps' cached walk ([`Staging::clean_marks`]), which
    /// reads it without holding the staging.
    force_refresh: Arc<std::sync::atomic::AtomicBool>,
    /// Last `crate::queue::presented()` frame on which an untracked check ran.
    checked_frame: std::sync::atomic::AtomicU64,
    /// Per subresource, the bytes of the texture's memory it lies in (from
    /// its start, whole layout blocks); empty where the layout gives none.
    spans: Vec<(usize, usize)>,
    last: Mutex<Last>,
    /// Uploads [`record_upload`] recorded, and the subresources they
    /// copied.
    uploads: std::sync::atomic::AtomicU64,
    copied: std::sync::atomic::AtomicU64,
}

/// What was last detiled for one subresource of tracked memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum TrackedSubresource {
    /// Never uploaded, or last upload failed, or uploaded via the whole-page
    /// bypass without a content digest.
    #[default]
    Unknown,
    /// Last successfully uploaded bytes had this BLAKE3 digest.
    Hashed(blake3::Hash),
    /// Last successfully uploaded bytes were all zeros (including unmapped
    /// pages), so an all-unmapped or all-zero refresh needs no detile.
    AllZero,
}

/// What was last detiled. Memory not tracked keeps the bytes (compared to
/// tell a change: hashing them ran at 0.45 GB/s under Wine on Rosetta, where
/// no memory is tracked); tracked memory tells from its pages that it
/// changed, keeps nothing (`read` stays empty), and hashes each
/// subresource's bytes.
#[derive(Default)]
struct Last {
    /// Untracked memory: the bytes last detiled; `valid` while they are the
    /// memory's (not before the first read, nor after a read that failed
    /// part way).
    read: Vec<u8>,
    valid: bool,
    /// The host permanently owns the texture. A compare that took `read`
    /// out before the write must not put its snapshot back.
    snapshot_retired: bool,
    /// A refresh compares `read` (taken out) with the memory on several
    /// workers, the lock let go meanwhile: a refresh that finds this set
    /// leaves the texture to it (it would have waited for it, then found
    /// nothing new).
    comparing: bool,
    /// Something was detiled (bytes or zeros), so the staging buffer holds
    /// the memory as it was then.
    uploaded: bool,
    /// Tracked memory: per-subresource content state last detiled.
    states: Vec<TrackedSubresource>,
    /// Tracked memory: 64 KiB page numbers known to be unmapped from earlier
    /// `take_split` calls, cleared when a later `take_split` reports them
    /// mapped.
    unmapped: std::collections::BTreeSet<usize>,
}

impl Last {
    fn retire_snapshot(&mut self) -> Vec<u8> {
        self.snapshot_retired = true;
        self.valid = false;
        std::mem::take(&mut self.read)
    }
}

#[cfg(test)]
thread_local! {
    static SPAN_HASHES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Deduplicates byte-span reads and state classification across subresources
/// that share the same byte range (such as packed mip tails). Consecutive
/// repeats hit `last` with zero allocation; non-adjacent repeats fall back to
/// `seen`.
struct SpanSeen {
    last: Option<(usize, usize)>,
    seen: std::collections::HashSet<(usize, usize)>,
}

impl SpanSeen {
    fn new() -> Self {
        Self {
            last: None,
            seen: std::collections::HashSet::new(),
        }
    }

    fn insert(&mut self, span: (usize, usize)) -> bool {
        if self.last == Some(span) {
            return false;
        }
        if let Some(prev) = self.last.replace(span) {
            self.seen.insert(prev);
        } else {
            return true;
        }
        self.seen.insert(span)
    }
}

/// Caches `TrackedSubresource` digests by byte span so shared-block tail mips
/// only scan zeros and compute `blake3` once per unique `(a, b)` range.
struct SpanClassifier {
    last: Option<((usize, usize), TrackedSubresource)>,
    cache: std::collections::HashMap<(usize, usize), TrackedSubresource>,
}

impl SpanClassifier {
    fn new() -> Self {
        Self {
            last: None,
            cache: std::collections::HashMap::new(),
        }
    }

    fn classify(
        &mut self,
        start: usize,
        read: &[u8],
        unmapped: &std::collections::BTreeSet<usize>,
        span: (usize, usize),
    ) -> TrackedSubresource {
        if let Some((cached_span, state)) = self.last
            && cached_span == span
        {
            return state;
        }
        if let Some(&state) = self.cache.get(&span) {
            self.last = Some((span, state));
            return state;
        }
        let (a, b) = span;
        let state = if all_pages_unmapped(unmapped, start + a, start + b)
            || read[a..b].iter().all(|&x| x == 0)
        {
            TrackedSubresource::AllZero
        } else {
            #[cfg(test)]
            SPAN_HASHES.with(|c| c.set(c.get() + 1));
            let _t = bytes::time(bytes::Part::Hash);
            TrackedSubresource::Hashed(span_hash::hash(&read[a..b]))
        };
        if let Some((prev_span, prev_state)) = self.last.replace((span, state)) {
            self.cache.insert(prev_span, prev_state);
            self.cache.insert(span, state);
        }
        state
    }
}

fn update_unmapped(
    unmapped: &mut std::collections::BTreeSet<usize>,
    copy: &[(usize, usize)],
    zero: &[(usize, usize)],
) {
    let page = crate::watch::PAGE;
    for &(f, e) in copy {
        for p in f / page..e.div_ceil(page) {
            unmapped.remove(&p);
        }
    }
    for &(f, e) in zero {
        for p in f / page..e.div_ceil(page) {
            unmapped.insert(p);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn touched_subresources(
    n: usize,
    spans: &[(usize, usize)],
    size: usize,
    start: usize,
    copy: &[(usize, usize)],
    zero: &[(usize, usize)],
    untracked: &[(usize, usize)],
    last: &mut Last,
) -> Vec<usize> {
    last.states.resize(n, TrackedSubresource::Unknown);
    let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
        runs.iter().any(|&(f, e)| f - start < b && a < e - start)
    };
    (0..n)
        .filter(|&i| {
            let (a, b) = spans.get(i).copied().unwrap_or((0, size));
            let dirty_untracked = overlaps(untracked, a, b);
            if !overlaps(copy, a, b) && !overlaps(zero, a, b) && !dirty_untracked {
                return false;
            }
            dirty_untracked
                || !(last.states[i] == TrackedSubresource::AllZero
                    && all_pages_unmapped(&last.unmapped, start + a, start + b))
        })
        .collect()
}

/// Per subresource of `layout` (`mips` per array slice; a 3D texture's
/// are its mips), the bytes of the texture's memory it lies in, rounded out
/// to the layout's blocks; empty if the layout cannot say.
fn spans(layout: &tarpon_formats::texture::Layout, count: u32, mips: u32) -> Vec<(usize, usize)> {
    use tarpon_formats::texture::Dimension;
    let d = &layout.desc;
    let block = layout.alignment.max(256);
    (0..count)
        .map(|i| {
            let (mip, slice) = (i % mips, i / mips);
            let m = layout.mips.get(mip as usize)?;
            let (z0, z1) = if d.dimension == Dimension::Tex3d {
                (0, m.depth.max(1) - 1)
            } else {
                (slice, slice)
            };
            let first = layout.offset(mip, 0, 0, z0).ok()?;
            let last = layout
                .offset(mip, m.width.max(1) - 1, m.height.max(1) - 1, z1)
                .ok()?
                + u64::from(d.element_bytes);
            let (from, to) = (first / block * block, last.div_ceil(block) * block);
            Some((from as usize, (to.min(layout.size)) as usize))
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

/// Staging buffers for detiles to reuse, by size: the menu movie rewrites
/// the same textures every frame, and a fresh 12.7 MB of upload buffers a
/// frame cost ~5 ms (run textures8). Uploads run only inside
/// `Host::execute`, which waits for each submission, so the buffers of one
/// submission are free from the next on.
struct Buffers {
    /// (bytes, buffer, mapping), oldest first — shared across all flight slots.
    free: std::collections::VecDeque<(u64, ID3D12Resource, usize)>,
    free_bytes: u64,
    /// Taken by each flight slot while its submission is in flight.
    in_use: [Vec<(u64, ID3D12Resource, usize)>; crate::host::MAX_FLIGHTS_CAP],
    /// The bytes of buffers submissions needed lately.
    lately: crate::recent::Peak,
}

// SAFETY: the mappings are persistent mappings of the upload buffers.
unsafe impl Send for Buffers {}

static ACTIVE_SLOT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

static BUFFERS: Mutex<Buffers> = Mutex::new(Buffers {
    free: std::collections::VecDeque::new(),
    free_bytes: 0,
    in_use: [const { Vec::new() }; crate::host::MAX_FLIGHTS_CAP],
    lately: crate::recent::Peak::new(),
});

/// Free staging buffers kept at least, and at most: between them, what any
/// submission needed lately. A big texture that changes again has its
/// buffer back, not a new committed one (~50 ms per 128 MiB if the 5 ms per
/// 12.7 MB above is linear); a peak does not stay for good.
const KEPT_BYTES: u64 = 64 << 20;
const KEPT_BYTES_MAX: u64 = 256 << 20;

/// Called before a submission's uploads: the buffers of the last one are
/// free again (the oldest dropped past what any submission needed lately,
/// `KEPT_BYTES` to `KEPT_BYTES_MAX`), and so are its chunks, of which the
/// pool keeps what any submission needed lately, at most `CHUNKS_KEPT` (a
/// peak of 16 held 512 MB for good). Dropping a chunk from the pool frees it
/// only when the lists using it are done: each keeps its own reference
/// (`record_upload`). The big textures' read buffers that no refresh used
/// lately go too, one a call.
#[cfg(test)]
pub(crate) fn recycle() {
    recycle_slot(0);
}

/// [`recycle`] for flight slot `slot % MAX_FLIGHTS_CAP` (`TARPON_PREP_AHEAD` /
/// `TARPON_MAX_FLIGHTS` keep up to `N` upload staging slots isolated while
/// earlier flights are still in flight, while sharing one `free` pool so idle
/// VRAM stays bounded by `KEPT_BYTES_MAX` / `CHUNKS_KEPT`).
pub(crate) fn recycle_slot(slot: usize) {
    let slot = slot % crate::host::MAX_FLIGHTS_CAP;
    let prev =
        ACTIVE_SLOT.swap(slot, std::sync::atomic::Ordering::AcqRel) % crate::host::MAX_FLIGHTS_CAP;
    let now = std::time::Instant::now();
    let mut big = SCRATCH_BIG.lock().unwrap_or_else(|e| e.into_inner());
    let freed = big.trim(now);
    drop(big);
    drop(freed);
    {
        let mut c = CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        let c = &mut *c;
        if let Some(cur) = c.current.take() {
            c.in_use[prev].push(cur);
            c.used = 0;
        }
        let needed = c.in_use[slot].len();
        let kept = c.lately.begin(now, needed).min(CHUNKS_KEPT);
        c.free.append(&mut c.in_use[slot]);
        c.free.truncate(kept);
    }
    let mut b = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let b = &mut *b;
    let needed: u64 = b.in_use[slot].iter().map(|e| e.0).sum();
    let kept = (b.lately.begin(now, needed as usize) as u64).clamp(KEPT_BYTES, KEPT_BYTES_MAX);
    for e in b.in_use[slot].drain(..) {
        b.free_bytes += e.0;
        b.free.push_back(e);
    }
    while b.free_bytes > kept
        && let Some((n, ..)) = b.free.pop_front()
    {
        b.free_bytes -= n;
    }
}

/// A free staging buffer of `size` bytes, or a new one.
/// Sizes are taken in powers of two (at least 64 KiB), so a buffer serves
/// textures of other sizes too: a new shot's textures came in new sizes and
/// made buffers 10 % of the submitting thread (run evict5).
fn staging_buffer(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let slot =
        ACTIVE_SLOT.load(std::sync::atomic::Ordering::Acquire) % crate::host::MAX_FLIGHTS_CAP;
    let class = size.max(1 << 16).next_power_of_two();
    let taken = {
        let mut b = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
        let i = b.free.iter().position(|e| e.0 == class);
        i.and_then(|i| b.free.remove(i))
            .inspect(|_| b.free_bytes -= class)
    };
    // Made without the pool's lock (refreshes run on several threads).
    let e = match taken {
        Some(e) => e,
        None => {
            let (buffer, data) = host()?.upload_buffer(class)?;
            crate::host::name(&buffer, || "texture staging".into());
            (class, buffer, data as usize)
        }
    };
    let made = (e.1.clone(), e.2 as *mut u8);
    BUFFERS.lock().unwrap_or_else(|e| e.into_inner()).in_use[slot].push(e);
    Some(made)
}

/// Staging space carved from large upload buffers, front to back: most
/// textures take a part of one instead of a buffer of their own (making
/// upload buffers was 10 % of the submitting thread in a new shot, run
/// evict5). Rewound at each submission ([`recycle`]): the last one has run.
struct Chunks {
    /// Free `(buffer, mapping)` chunks ([`CHUNK`] bytes each), shared across all flight slots.
    free: Vec<(ID3D12Resource, usize)>,
    /// Chunks held by each flight slot while its submission is in flight.
    in_use: [Vec<(ID3D12Resource, usize)>; crate::host::MAX_FLIGHTS_CAP],
    /// The chunk currently being carved for `ACTIVE_SLOT`, and bytes taken from it.
    current: Option<(ID3D12Resource, usize)>,
    used: u64,
    /// The chunks submissions needed lately.
    lately: crate::recent::Peak,
}

// SAFETY: the mappings are persistent mappings of the upload buffers.
unsafe impl Send for Chunks {}

static CHUNKS: Mutex<Chunks> = Mutex::new(Chunks {
    free: Vec::new(),
    in_use: [const { Vec::new() }; crate::host::MAX_FLIGHTS_CAP],
    current: None,
    used: 0,
    lately: crate::recent::Peak::new(),
});

const CHUNK: u64 = 32 << 20;
/// Chunks kept between submissions at most (more are made while one needs
/// them).
const CHUNKS_KEPT: usize = 16;

/// `size` bytes of staging space: a buffer, the offset of the space in it
/// (a multiple of 512, as texture copies need) and its mapping there.
/// Space larger than a chunk is a buffer of its own ([`staging_buffer`]).
fn staging_space(size: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
    if size > CHUNK {
        let _own = crate::refresh_cost::time_sub(crate::refresh_cost::Sub::BigBuffer);
        return staging_buffer(size).map(|(b, data)| (b, 0, data));
    }
    let slot =
        ACTIVE_SLOT.load(std::sync::atomic::Ordering::Acquire) % crate::host::MAX_FLIGHTS_CAP;
    let mut c = crate::refresh_cost::lock_chunks(&CHUNKS);
    loop {
        if let Some((ref buffer, data)) = c.current {
            let at = c.used.next_multiple_of(512);
            if at + size <= CHUNK {
                let made = (buffer.clone(), at, (data + at as usize) as *mut u8);
                c.used = at + size;
                return Some(made);
            }
            let full = c.current.take().expect("checked");
            c.in_use[slot].push(full);
            c.used = 0;
            continue;
        }
        let next = match c.free.pop() {
            Some(chunk) => chunk,
            None => {
                let _new = crate::refresh_cost::time_sub(crate::refresh_cost::Sub::NewChunk);
                let (buffer, data) = host()?.upload_buffer(CHUNK)?;
                crate::host::name(&buffer, || "texture staging chunk".into());
                (buffer, data as usize)
            }
        };
        c.current = Some(next);
        c.used = 0;
    }
}

// SAFETY: the title memory is only read, under `last`'s lock.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

/// A host copy or resolve that `list` records writes `resource`: from the
/// submission that runs `list` on, its host texture's contents are the
/// host's, not title memory's, which stays as it was. Marked when that
/// submission is made, not when `list` is recorded: a list recorded before
/// it but run after it must not upload title memory over the host's texels
/// (submissions run in the order they are made, which need not be the
/// order their lists were recorded in), and one run before it must still
/// get its upload.
pub(crate) fn host_writes(list: &HostList, resource: This) {
    if let Some(copy) = crate::resource::host_copy(resource) {
        // Touches the CPU's bookkeeping of the texture's staging only.
        list.defer_host_touching(crate::host::Touch::Nothing, move || {
            if copy
                .host_written
                .swap(true, std::sync::atomic::Ordering::Relaxed)
            {
                return;
            }
            let staging = copy
                .staging
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(staging) = staging.filter(|s| s.tracked.is_none()) {
                // Keep the staging object for worker descriptor publication.
                let last_bytes = staging
                    .last
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .retire_snapshot();
                drop(last_bytes);
            }
        });
    }
}

fn is_host_written(list: &HostList, resource: This) -> bool {
    list.host_copy(resource)
        .is_some_and(|c| c.host_written.load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    // SAFETY: a live resource.
    flags_title_written(unsafe { texture.GetDesc() }.Flags.0 as u32)
}

/// [`title_written`] for a texture with resource flags `flags`.
pub(crate) fn flags_title_written(flags: u32) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    flags & TARGET_DEPTH_UNORDERED == 0
}

/// Copies [`alias_copy`] recorded since the last frame-rate line.
pub(crate) static ALIAS_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `TARPON_ALIAS_SHARE_WHY=1` (diagnostics, off by default): why each alias
/// copy had to be made, counted by reason (the [`MemoryKey`] fields that
/// differ), said once per reason with the values of its first pair and again
/// as its count passes a power of two.
fn alias_census(from: This, to: This, width: u64, height: u32, subresources: u32) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| crate::switch::on("TARPON_ALIAS_SHARE_WHY")) {
        return;
    }
    static SEEN: Mutex<Vec<(String, u64)>> = Mutex::new(Vec::new());
    let (why, values) = crate::resource::alias_why(from, to);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let count = match seen.iter_mut().find(|(w, _)| *w == why) {
        Some(e) => {
            e.1 += 1;
            e.1
        }
        None => {
            seen.push((why.clone(), 1));
            1
        }
    };
    if count.is_power_of_two() {
        tracing::info!(count, size = format_args!("{width}x{height}"), subresources, "alias copy census: {why} [{values}]");
    }
}

/// Records, once per list, the copy of `from`'s host texture into `to`'s:
/// two title textures at one memory that cannot share a host texture
/// (`resource::alias_source`: block-compressed against plain formats of
/// the same bytes, or a cast the host refused), `to` (a placed view's)
/// reading what the GPU wrote through `from`. Through a buffer, each
/// subresource with its own format, as many as have the same bytes per
/// row and rows in both; `to` no longer takes its contents from title
/// memory.
pub(crate) fn alias_copy(list: &HostList, from: This, to: This) -> bool {
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(a), Some(b), Some(host)) = (
        crate::resource::host_resource(from),
        crate::resource::host_resource(to),
        host(),
    ) else {
        return false;
    };
    // An upload from title memory can have already used this view; only a
    // copy from the same GPU source with no intervening state change on the
    // source can satisfy this read.
    list.first_use(to as usize | 1);
    let new_source = list.alias_source_changed(&b, &a);
    let before = list.transition(from, COPY_SOURCE).map(|(texture, before)| {
        let state = crate::host::legal_state(&texture, COPY_SOURCE);
        list.texture_barrier(&texture, TextureState(before), TextureState(state));
        before
    });
    if !new_source && before.is_none() {
        return true;
    }
    // SAFETY: live resources.
    let (da, db) = unsafe { (a.GetDesc(), b.GetDesc()) };
    let count = |d: &D3D12_RESOURCE_DESC| {
        if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            u32::from(d.MipLevels)
        } else {
            u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize).max(1)
        }
    };
    let footprints = |d: &D3D12_RESOURCE_DESC, n: u32| {
        let mut f = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n as usize];
        let mut rows = vec![0u32; n as usize];
        let mut total = 0;
        // SAFETY: outputs sized for `n` subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                d,
                0,
                n,
                0,
                Some(f.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                None,
                Some(&mut total),
            );
        }
        (f, rows, total)
    };
    let (fa, ra, total) = footprints(&da, count(&da));
    let (fb, rb, _) = footprints(&db, count(&db));
    // Subresources in order while both have the same bytes there (mips of
    // a block-compressed texture past its last whole block do not).
    let n = (0..fa.len().min(fb.len()))
        .take_while(|&i| {
            let (x, y) = (fa[i], fb[i]);
            x.Offset == y.Offset
                && x.Footprint.RowPitch == y.Footprint.RowPitch
                && ra[i] == rb[i]
                && x.Footprint.Depth == y.Footprint.Depth
        })
        .count() as u32;
    if n == 0 {
        once!(
            ?da,
            ?db,
            "an aliased texture not copied: its layouts differ on the host"
        );
        return false;
    }
    let Some(buffer) = host.default_buffer(total) else {
        return false;
    };
    list.keep(&buffer);
    crate::texture::host_writes(list, to);
    crate::list::ensure_state(list, to, COPY_DEST);
    fn place(
        r: &ID3D12Resource,
        f: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    ) -> TextureCopyLocation<'_, ID3D12Resource> {
        TextureCopyLocation::PlacedFootprint {
            resource: r,
            footprint: host_footprint(f),
        }
    }
    fn sub(r: &ID3D12Resource, i: u32) -> TextureCopyLocation<'_, ID3D12Resource> {
        TextureCopyLocation::Subresource {
            resource: r,
            index: i,
        }
    }
    for i in 0..n {
        list.copy_texture_region(&place(&buffer, fa[i as usize]), 0, 0, 0, &sub(&a, i), None);
    }
    list.buffer_barrier(&buffer, BufferState::CopyDest, BufferState::CopySource);
    for i in 0..n {
        list.copy_texture_region(&sub(&b, i), 0, 0, 0, &place(&buffer, fb[i as usize]), None);
    }
    ALIAS_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    alias_census(from, to, da.Width, da.Height, n);
    static LOGGED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    let mut logged = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
    if logged.len() < 64 && !logged.contains(&(from as usize, to as usize)) {
        logged.push((from as usize, to as usize));
        tracing::info!(from = ?from, to = ?to, a = da.Format.0, b = db.Format.0, w = da.Width, h = da.Height, subresources = n, "aliased texture copied");
    }
    true
}

/// Has `resource`'s host copy brought up to date at the submission that
/// runs `list`: its staging buffer detiled again if the memory changed, and
/// then copied into the host texture by the submission's own upload list,
/// once for all its lists (`crate::bindless::uploads`). The submission's
/// leading title copies run before this texture's staging reads.
pub(crate) fn upload(list: &HostList, resource: This, texture: &ID3D12Resource) {
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    // Once per list for each host texture, however many title textures of
    // its memory the list samples.
    if is_host_written(list, resource) {
        #[cfg(feature = "diagnostics")]
        {
            static SEEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
            if SEEN
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_default()
                .insert(resource as usize)
            {
                let memory = crate::resource::texture_memory(resource).map(|(m, _)| m);
                // SAFETY: a live resource.
                let desc = unsafe { texture.GetDesc() };
                tracing::debug!(
                    ?resource,
                    ?memory,
                    ?desc,
                    "a sampled texture keeps what the host copied into it: not uploaded from title memory"
                );
            }
        }
        return;
    }
    if !list.first_use(texture.as_raw() as usize) {
        return;
    }
    let (Some(staging), Some(copy)) = (
        staging(resource, texture),
        crate::resource::host_copy(resource),
    ) else {
        return;
    };
    // Each list recorded the copy before (run perf7: 149 textures uploaded
    // 3,195 times in a frame, 17 ms of GPU time), changed or not.
    list.defer_texture(staging, copy);
}

/// Records into `list` the copy of `buffer` (laid out as `staging` says)
/// into host texture `copy`. Returns the barrier that leaves it readable by
/// shaders, for the caller to record with the others after every copy: one
/// barrier per texture between the copies kept the GPU from overlapping
/// them (new shots copy hundreds of textures, run evict6).
#[must_use]
pub(crate) fn record_upload(
    list: &HostList,
    copy: &Arc<crate::resource::HostTexture>,
    staging: &Staging,
    (buffer, at, subresources): &Upload,
) -> Option<(ID3D12Resource, TextureState, TextureState)> {
    if let Some((before, after)) = list.move_texture_states(copy, TextureState::COPY_DEST) {
        list.texture_barrier(&copy.texture, before, after);
    }
    copies(list, &copy.texture, staging, (buffer, *at), subresources);
    list.keep(buffer);
    staging
        .uploads
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    staging.copied.fetch_add(
        subresources.len() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    list.move_texture_states(copy, TextureState::SHADER_RESOURCE)
        .map(|(before, after)| (copy.texture.clone(), before, after))
}

/// Records into `list` the copy of `upload` (laid out as `staging` says)
/// into host texture `copy`, which the caller has moved to the copy
/// destination state and moves back (`TARPON_STAGING_BEHIND`: the landing's
/// own list, which leaves every texture in the state it found it in).
pub(crate) fn record_late_copy(
    list: &HostList,
    copy: &Arc<crate::resource::HostTexture>,
    staging: &Staging,
    (buffer, at, subresources): &Upload,
) {
    copies(list, &copy.texture, staging, (buffer, *at), subresources);
    list.keep(buffer);
    staging
        .uploads
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    staging.copied.fetch_add(
        subresources.len() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

fn host_footprint(footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> TextureFootprint {
    let f = footprint.Footprint;
    TextureFootprint {
        offset: footprint.Offset,
        format: f.Format.0 as u32,
        width: f.Width,
        height: f.Height,
        depth: f.Depth,
        row_pitch: f.RowPitch,
    }
}

/// The uploads [`record_upload`] recorded into `resource`'s host texture
/// (tests: counts of their own texture, whatever other tests upload
/// meanwhile).
#[cfg(test)]
pub(crate) fn uploads(resource: This) -> u64 {
    let staging = crate::resource::host_copy(resource)
        .and_then(|c| c.staging.lock().unwrap_or_else(|e| e.into_inner()).clone());
    staging.map_or(0, |s| s.uploads.load(std::sync::atomic::Ordering::Relaxed))
}

/// The subresources those uploads copied (tests, as [`uploads`]).
#[cfg(test)]
pub(crate) fn copied(resource: This) -> u64 {
    let staging = crate::resource::host_copy(resource)
        .and_then(|c| c.staging.lock().unwrap_or_else(|e| e.into_inner()).clone());
    staging.map_or(0, |s| s.copied.load(std::sync::atomic::Ordering::Relaxed))
}

/// Records the copy of `subresources` of `buffer` (laid out as `staging`
/// says) into `texture` (in the copy destination state).
fn copies(
    list: &HostList,
    texture: &ID3D12Resource,
    staging: &Staging,
    (buffer, at): (&ID3D12Resource, u64),
    subresources: &[Sub],
) {
    let _t = bytes::time(bytes::Part::Copies);
    let place = staging.placement(subresources);
    let packed = place.band();
    for (k, (i, band)) in subresources.iter().enumerate() {
        let i = *i as usize;
        let mut footprint = place.footprint(staging, k, i);
        footprint.Offset += at;
        let footprint = &footprint;
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (buffer.GetGPUVirtualAddress(), texture.GetDesc()) };
            let rows = place.rows(staging, i);
            let len = u64::from(f.RowPitch) * u64::from(rows) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + footprint.Offset, len),
            );
        }
        let to = TextureCopyLocation::Subresource {
            resource: texture,
            index: i as u32,
        };
        let from = TextureCopyLocation::PlacedFootprint {
            resource: buffer,
            footprint: host_footprint(*footprint),
        };
        // Only the rows detiled: the staging buffer's other rows hold whatever
        // its last user left.
        let f = footprint.Footprint;
        let block = staging.layout.desc.block.max(1);
        match (packed, band) {
            (Some(band), _) => list.copy_texture_region(&to, 0, band.top, 0, &from, None),
            (None, Some(r)) if *r != (0..staging.rows[i]) => {
                let (top, bottom) = (r.start * block, (r.end * block).min(f.Height));
                if top >= bottom {
                    continue;
                }
                let rows = TextureBox {
                    left: 0,
                    top,
                    front: 0,
                    right: f.Width,
                    bottom,
                    back: f.Depth,
                };
                list.copy_texture_region(&to, 0, top, 0, &from, Some(&rows));
            }
            _ => list.copy_texture_region(&to, 0, 0, 0, &from, None),
        }
    }
}

/// What a refresh gives: a staging buffer, where its space starts in it,
/// and the subresources detiled into it with the rows (in elements) if only
/// those were.
pub(crate) type Upload = (ID3D12Resource, u64, Vec<Sub>);

/// A subresource a refresh detiled, and its rows (in elements, every depth
/// slice) if only those were.
pub(crate) type Sub = (u32, Option<std::ops::Range<u32>>);

/// Where an upload's subresources lie in its staging space
/// ([`Staging::placement`]).
enum Placement {
    /// One 2D band, staged from row zero ([`Staging::packed_band`]).
    Band(PackedBand),
    /// At the texture's copyable footprints' offsets: space for the whole
    /// texture.
    Footprints,
    /// One after another, each at the offset given (by its place in the
    /// upload's list), in that many bytes.
    Compact(Vec<u64>, u64),
}

impl Placement {
    fn band(&self) -> Option<&PackedBand> {
        match self {
            Placement::Band(band) => Some(band),
            _ => None,
        }
    }

    /// The staging space it takes, of a texture whose whole staging is
    /// `whole` bytes.
    fn bytes(&self, whole: u64) -> u64 {
        match self {
            Placement::Band(band) => band.bytes(),
            Placement::Footprints => whole,
            Placement::Compact(_, bytes) => *bytes,
        }
    }

    /// The footprint of the `k`th subresource of the upload, subresource
    /// `i` of `staging`, from the space's start.
    fn footprint(
        &self,
        staging: &Staging,
        k: usize,
        i: usize,
    ) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        match self {
            Placement::Band(band) => band.footprint,
            Placement::Footprints => staging.footprints[i],
            Placement::Compact(offsets, _) => {
                let mut f = staging.footprints[i];
                f.Offset = offsets[k];
                f
            }
        }
    }

    /// Rows of the `k`th subresource of the upload, subresource `i`.
    fn rows(&self, staging: &Staging, i: usize) -> u32 {
        match self {
            Placement::Band(band) => band.rows,
            _ => staging.rows[i],
        }
    }
}

/// `TARPON_STAGING_COMPACT=1` (off by default): a texture refresh that
/// detiles only some of the texture's subresources takes staging space for
/// those only, one after another ([`Staging::placement`]), not for the whole
/// texture at its copyable footprints' offsets. Constant for the process
/// (the detile and the copy recording both ask).
fn staging_compact() -> bool {
    #[cfg(test)]
    match TEST_COMPACT.with(std::cell::Cell::get) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_STAGING_COMPACT");
        if on {
            tracing::info!(
                "texture refreshes take staging space for the subresources they detile only (TARPON_STAGING_COMPACT=1)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// Tests, for the thread: 1 off, 2 on, 0 the switch.
    pub(crate) static TEST_COMPACT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

/// A partial 2D subresource staged starting at row zero.
struct PackedBand {
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    top: u32,
    rows: u32,
}

impl PackedBand {
    fn bytes(&self) -> u64 {
        u64::from(self.footprint.Footprint.RowPitch) * u64::from(self.rows)
    }
}

/// The texture workers: up to a quarter of the CPUs (four at most), none
/// where that is fewer than two.
fn workers() -> Option<&'static rayon::ThreadPool> {
    static WORKERS: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let threads = std::thread::available_parallelism()
                .map_or(4, |n| n.get() / 4)
                .clamp(1, 4);
            if threads < 2 {
                return None;
            }
            match rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("texture worker {i}"))
                .build()
            {
                Ok(pool) => Some(pool),
                Err(error) => {
                    tracing::warn!(%error, "could not start texture workers");
                    None
                }
            }
        })
        .as_ref()
}

/// `TARPON_HITCH_FIX=2`: the texture workers of a large refresh batch
/// ([`crate::hitch::BURST_THREADS`]), started on first use.
fn burst_workers() -> Option<&'static rayon::ThreadPool> {
    static WORKERS: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            match rayon::ThreadPoolBuilder::new()
                .num_threads(crate::hitch::BURST_THREADS)
                .thread_name(|i| format!("texture burst worker {i}"))
                .build()
            {
                Ok(pool) => Some(pool),
                Err(error) => {
                    tracing::warn!(%error, "could not start the texture burst workers");
                    None
                }
            }
        })
        .as_ref()
}

thread_local! {
    /// Whether this thread is already executing inside [`in_parallel`]. Nested
    /// `in_parallel` calls run inline instead of re-entering Rayon's
    /// work-stealing scheduler (`pool.install`), preventing single-thread
    /// re-entrant self-deadlock when a worker holds a non-recursive `Mutex`.
    static IN_PARALLEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct ParallelDepthGuard(bool);

impl ParallelDepthGuard {
    #[inline]
    fn enter() -> Self {
        Self(IN_PARALLEL.with(|flag| flag.replace(true)))
    }
}

impl Drop for ParallelDepthGuard {
    #[inline]
    fn drop(&mut self) {
        IN_PARALLEL.with(|flag| flag.set(self.0));
    }
}

#[inline]
fn in_parallel_active() -> bool {
    IN_PARALLEL.with(std::cell::Cell::get)
}

/// Runs `f(i)` for each `i` below `n` on up to a quarter of the CPUs (four
/// at most: the title's own threads need the rest). Reuse the workers and
/// their thread-local scratch across submissions.
///
/// Nested calls while already inside `in_parallel` execute inline on the
/// current thread so Rayon cannot steal an unrelated outer job onto a thread
/// holding a non-recursive `Mutex`.
pub(crate) fn in_parallel(n: usize, f: impl Fn(usize) + Sync) {
    in_parallel_on(workers(), n, f);
}

/// [`in_parallel`] on `pool` (`None`: on this thread).
fn in_parallel_on(pool: Option<&'static rayon::ThreadPool>, n: usize, f: impl Fn(usize) + Sync) {
    if n == 0 {
        return;
    }
    if n == 1 || in_parallel_active() {
        let _depth = ParallelDepthGuard::enter();
        (0..n).for_each(f);
        return;
    }
    if let Some(pool) = pool {
        pool.install(|| {
            (0..n).into_par_iter().for_each(|i| {
                let _depth = ParallelDepthGuard::enter();
                f(i);
            });
        });
    } else {
        let _depth = ParallelDepthGuard::enter();
        (0..n).for_each(f);
    }
}

/// [`Staging::refresh`] of each of `work`, those whose memory may have
/// changed on several threads at once (reading title memory and detiling
/// cost ~6 ms of frame a MB on one thread in a new shot, run evict5).
pub(crate) fn refresh_all(
    work: &[(Arc<Staging>, Arc<crate::resource::HostTexture>)],
) -> Vec<Option<Upload>> {
    refresh_all_spaced(work)
        .into_iter()
        .map(|r| r.map(|(upload, _)| upload))
        .collect()
}

/// [`refresh_all`], each upload with where its staging space starts in the
/// mapped staging buffer ([`Staging::refresh`]).
pub(crate) fn refresh_all_spaced(
    work: &[(Arc<Staging>, Arc<crate::resource::HostTexture>)],
) -> Vec<Option<(Upload, usize)>> {
    refresh_all_spaced_timed(work, None)
}

/// [`refresh_all`] that also gives the microseconds each refresh took on its
/// thread (0 for one not run), for `TARPON_STAGING_DIRTY_WHY`.
pub(crate) fn refresh_all_timed(
    work: &[(Arc<Staging>, Arc<crate::resource::HostTexture>)],
) -> (Vec<Option<Upload>>, Vec<u64>) {
    let times: Vec<std::sync::atomic::AtomicU64> = work
        .iter()
        .map(|_| std::sync::atomic::AtomicU64::new(0))
        .collect();
    let out = refresh_all_spaced_timed(work, Some(&times))
        .into_iter()
        .map(|r| r.map(|(upload, _)| upload))
        .collect();
    let us = times
        .iter()
        .map(|t| t.load(std::sync::atomic::Ordering::Relaxed))
        .collect();
    (out, us)
}

fn refresh_all_spaced_timed(
    work: &[(Arc<Staging>, Arc<crate::resource::HostTexture>)],
    times: Option<&[std::sync::atomic::AtomicU64]>,
) -> Vec<Option<(Upload, usize)>> {
    // Most find nothing changed (their trackers' clean bits say so): those
    // are not handed to threads.
    let changed: Vec<usize> = (0..work.len())
        .filter(|&i| work[i].0.maybe_changed())
        .collect();
    let results: Vec<Mutex<Option<(Upload, usize)>>> =
        changed.iter().map(|_| Mutex::new(None)).collect();
    // `TARPON_HITCH_FIX`: the batch's changed pages guarded in one pass
    // first; each refresh's take then commits them without a system call.
    // (Levels 1 and 2 only: level 3 guards nothing ahead.)
    if crate::hitch::guard_ahead_on() && changed.len() >= 2 {
        let mut pages = Vec::new();
        for &i in &changed {
            work[i].0.whole_changed(&mut pages);
        }
        crate::watch::guard_ahead(&crate::hitch::union_pages(pages));
    }
    let pool = if crate::hitch::burst_on() && changed.len() >= crate::hitch::BURST {
        burst_workers().or_else(workers)
    } else {
        workers()
    };
    let dispatch = crate::refresh_cost::dispatched(changed.len());
    in_parallel_on(pool, changed.len(), |k| {
        dispatch.job_started();
        let began = times.map(|_| std::time::Instant::now());
        *results[k].lock().unwrap_or_else(|e| e.into_inner()) = work[changed[k]].0.refresh();
        if let (Some(times), Some(began)) = (times, began) {
            times[changed[k]].store(
                began.elapsed().as_micros() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    });
    drop(dispatch);
    let mut out: Vec<Option<(Upload, usize)>> = vec![None; work.len()];
    for (k, r) in results.into_iter().enumerate() {
        out[changed[k]] = r.into_inner().unwrap_or_else(|e| e.into_inner());
    }
    out
}

/// Outcome of a background-worker texture refresh ([`Staging::refresh_for_worker`]).
pub(crate) enum WorkerRefresh {
    /// Title memory changed and was detiled into worker-owned staging space.
    Uploaded(Upload),
    /// Title memory is readable and unchanged since the last detile.
    Unchanged,
    /// Title memory is currently unmapped/unreadable or staging allocation failed.
    Unreadable,
}

impl Staging {
    /// `TARPON_HITCH_FIX`: the changed pages its next refresh's tracker
    /// take would guard, appended to `out` (none while DirectStorage bytes are
    /// coming into its memory: that refresh waits, `TARPON_COMING_WAITS`).
    pub(crate) fn whole_changed(&self, out: &mut Vec<usize>) {
        let Some(t) = &self.tracked else {
            return;
        };
        let start = self.memory as usize;
        let end = start.saturating_add(self.layout.size as usize);
        if crate::soft::coming_waits() && crate::soft::coming(start, end) {
            return;
        }
        t.whole_changed(start, end, out);
    }

    /// `TARPON_STAGING_DIRTY_WHY`: what marked its tracker since it was last
    /// clean (cleared by the read; an untracked texture: unknown).
    pub(crate) fn dirty_why(&self) -> crate::watch::Why {
        self.tracked
            .as_ref()
            .map_or(crate::watch::Why::Unknown, |t| t.why_take())
    }

    /// The title memory read to prepare this texture, before detiling.
    pub(crate) fn memory_range(&self) -> (usize, usize) {
        (self.memory as usize, self.layout.size as usize)
    }

    /// Tests: how many subresources it has.
    #[cfg(test)]
    pub(crate) fn subresource_count(&self) -> usize {
        self.footprints.len()
    }

    /// Tests: the placed footprint of subresource `i` in a staging buffer.
    #[cfg(test)]
    pub(crate) fn footprint(&self, i: usize) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        self.footprints[i]
    }

    /// Tests: the rows of subresource `i`.
    #[cfg(test)]
    pub(crate) fn rows_of(&self, i: usize) -> u32 {
        self.rows[i]
    }

    /// `TARPON_GPUSTAGE_CENSUS`: storage (0 tracked pages, 1 untracked read in
    /// place, 2 untracked other), swizzle mode, element bytes.
    pub(crate) fn census_facts(&self) -> (u8, u32, u32) {
        let storage = if self.tracked.is_some() {
            0
        } else if crate::shadow::in_place_covers(
            self.memory as u64,
            self.memory as u64 + self.layout.size,
        ) {
            1
        } else {
            2
        };
        (
            storage,
            self.layout.desc.swizzle.0,
            self.layout.desc.element_bytes,
        )
    }

    /// What kind of texture this is, for reports: 1, 2 or 3 for its
    /// dimension, and its DXGI format.
    pub(crate) fn kind(&self) -> (u8, u32) {
        use tarpon_formats::texture::Dimension;
        let dimension = match self.layout.desc.dimension {
            Dimension::Tex1d => 1,
            Dimension::Tex2d => 2,
            Dimension::Tex3d => 3,
        };
        let format = self
            .footprints
            .first()
            .map_or(0, |f| f.Footprint.Format.0 as u32);
        (dimension, format)
    }

    /// The bytes of the staging buffer `upload` fills (rows of a band only
    /// where it is one).
    pub(crate) fn upload_bytes(&self, upload: &Upload) -> u64 {
        upload
            .2
            .iter()
            .map(|(i, band)| {
                let f = self.footprints[*i as usize].Footprint;
                let rows = band
                    .as_ref()
                    .map_or(self.rows[*i as usize], |r| r.end.saturating_sub(r.start));
                u64::from(f.RowPitch) * u64::from(rows) * u64::from(f.Depth)
            })
            .sum()
    }

    /// Bytes required in a staging buffer for this texture.
    pub(crate) fn size_bytes(&self) -> u64 {
        self.size
    }

    /// Marks that real readable title memory reached a submitted GPU upload.
    pub(crate) fn mark_uploaded_once(&self) {
        self.uploaded_once
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Marks staging state dirty again when a pre-staged worker upload was
    /// discarded before reaching the GPU.
    pub(crate) fn invalidate(&self) {
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        last.valid = false;
        last.uploaded = false;
        last.states.clear();
        self.force_refresh
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// What tells, without the staging, that its memory has not changed
    /// since it was last detiled ([`Staging::maybe_changed`] false): its
    /// tracker's bit (`crate::watch::clean_bit`) and its forced-refresh
    /// flag. `None` for untracked memory, which always may have changed, or
    /// a tracker without a bit of its own.
    pub(crate) fn clean_marks(&self) -> Option<(u32, Arc<std::sync::atomic::AtomicBool>)> {
        let bit = self.tracked.as_ref()?.bit()?;
        Some((bit, self.force_refresh.clone()))
    }

    /// Whether its memory may have changed since it was last detiled (an
    /// untracked texture always may).
    pub(crate) fn maybe_changed(&self) -> bool {
        self.force_refresh
            .load(std::sync::atomic::Ordering::Acquire)
            || self.tracked.as_ref().is_none_or(|t| !t.clean())
    }

    /// Whether readable title memory has already been uploaded and no tracked
    /// pages have changed since.
    pub(crate) fn is_ready(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.tracked.is_some() {
            self.uploads.load(Relaxed) > 0 && !self.maybe_changed()
        } else {
            self.uploaded_once.load(Relaxed)
        }
    }

    /// A staging buffer with the texture memory detiled into it if it
    /// changed since the last time (and is mapped at all), and the
    /// subresources that changed (only those are detiled and to be copied);
    /// with the address its staging space starts at in the mapped staging
    /// buffer (`TARPON_STAGING_WRITTEN`: a landing may detile the same
    /// subresources there again, [`Staging::redetile`]).
    pub(crate) fn refresh(&self) -> Option<(Upload, usize)> {
        let started = std::time::Instant::now();
        let cost = crate::refresh_cost::start();
        let space = std::cell::Cell::new(0usize);
        let (read, buffer) = self.refresh_now(|s: &Self, tiled: &[u8], subs: &[Sub]| {
            s.detile_into(tiled, subs, &mut |size| {
                let made = staging_space(size)?;
                space.set(made.2 as usize);
                Some(made)
            })
        });
        cost.end(
            match (&buffer, read) {
                (Some(_), _) => crate::refresh_cost::Outcome::Upload,
                (None, 0) => crate::refresh_cost::Outcome::Empty,
                (None, _) => crate::refresh_cost::Outcome::ReadOnly,
            },
            read,
        );
        drop(cost);
        crate::host::note_preparing(2, started.elapsed().as_micros() as u64);
        crate::host::note_preparing(3, read as u64);
        if crate::hitch::prof_on() {
            crate::hitch::add(crate::hitch::C::Refreshes, 1);
            crate::hitch::add(crate::hitch::C::RefreshBytes, read as u64);
            crate::hitch::add(
                crate::hitch::C::RefreshNs,
                started.elapsed().as_nanos() as u64,
            );
        }
        buffer.map(|upload| (upload, space.get()))
    }

    /// `TARPON_STAGING_WRITTEN`: detiles `upload`'s subresources from the
    /// memory as it is now into the very staging space an earlier refresh
    /// detiled them into (`data`: where that space starts, from
    /// [`Staging::refresh`]), so a copy recorded from it before, which
    /// has not run yet, copies these bytes. The same subresources give the
    /// same placement, so every byte lands where that copy reads it. False
    /// where it could not be done (a subresource not detiled, or bytes coming
    /// in from DirectStorage: what is read now may hold half of them).
    pub(crate) fn redetile(&self, upload: &Upload, data: usize) -> bool {
        let (buffer, at, subs) = upload;
        if data == 0 || subs.is_empty() {
            return false;
        }
        let size = self.layout.size as usize;
        let start = self.memory as usize;
        let guard = crate::refresh_cost::lock_last(&self.last);
        if guard.snapshot_retired {
            return false;
        }
        let end = start.saturating_add(size);
        if crate::soft::coming_waits() && crate::soft::coming(start, end) {
            return false;
        }
        let coming_before = crate::soft::coming_seq();
        let mut scratch = Scratch::take(size);
        let read = &mut scratch.0[..size];
        let span = |i: usize| self.spans.get(i).copied().unwrap_or((0, size));
        // Every byte of each subresource: a band's rows lie inside its span.
        let mut spans: Vec<(usize, usize)> = subs
            .iter()
            .map(|&(i, _)| span(i as usize))
            .map(|(a, b)| (a.min(size), b.min(size)))
            .filter(|&(a, b)| a < b)
            .collect();
        spans.sort_unstable();
        spans.dedup();
        if self.tracked.is_some() {
            let _ = read_tracked_spans(
                read,
                start,
                spans.iter().copied(),
                &guard.unmapped,
                coalesce_reads(),
                |off, dst| {
                    let src = self.memory.wrapping_add(off);
                    #[cfg(target_arch = "x86_64")]
                    direct_read::copy(dst, src);
                    #[cfg(not(target_arch = "x86_64"))]
                    crate::host::copy_tracked_texture(dst, src);
                },
            );
        } else {
            for &(a, b) in &spans {
                if !crate::host::read_into(self.memory.wrapping_add(a), &mut read[a..b]) {
                    return false;
                }
            }
        }
        if crate::soft::coming_waits() && crate::soft::coming_since(start, end, coming_before) {
            return false;
        }
        let mut given = false;
        let done = self.detile_into(read, subs, &mut |_| {
            // One space only: the one the copy reads.
            if given {
                return None;
            }
            given = true;
            Some((buffer.clone(), *at, data as *mut u8))
        });
        drop(guard);
        done.is_some()
    }

    /// Refreshes title memory on the background heap worker without touching
    /// `CHUNKS`/`BUFFERS` (allocates exclusively through `alloc`) and without
    /// entering `workers()` (no rayon work-stealing contention or deadlock).
    pub(crate) fn refresh_for_worker(
        &self,
        alloc: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, u64, *mut u8)>,
    ) -> WorkerRefresh {
        let size = self.layout.size as usize;
        let start = self.memory as usize;
        let mut guard = self.last.lock().unwrap_or_else(|e| e.into_inner());
        if guard.snapshot_retired {
            return WorkerRefresh::Unchanged;
        }
        // A texture whose memory bytes are coming in from DirectStorage
        // waits for them (TARPON_COMING_WAITS): a read now could hold
        // half of them.
        let end = start.saturating_add(size);
        if crate::soft::coming_waits() && crate::soft::coming(start, end) {
            crate::soft::COMING_READ[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return WorkerRefresh::Unchanged;
        }
        crate::soft::read_coming(start, size);
        let coming_before = crate::soft::coming_seq();
        let forced = self
            .force_refresh
            .swap(false, std::sync::atomic::Ordering::AcqRel);
        if let Some(t) = &self.tracked {
            let last = &mut *guard;
            let whole = forced || !last.uploaded;
            let (copy, zero) = if whole {
                let _ = t.take_split(start, start + size);
                (vec![(start, start + size)], Vec::new())
            } else {
                if t.clean() {
                    return WorkerRefresh::Unchanged;
                }
                let (copy, zero) = t.take_split(start, start + size);
                (copy, zero)
            };
            let untracked = t.untracked(start, start + size);
            if copy.is_empty() && zero.is_empty() && untracked.is_empty() {
                return WorkerRefresh::Unchanged;
            }
            let page = crate::watch::PAGE;
            update_unmapped(&mut last.unmapped, &copy, &zero);
            let n = self.footprints.len();
            let span = |i: usize| self.spans.get(i).copied().unwrap_or((0, size));
            let touched =
                touched_subresources(n, &self.spans, size, start, &copy, &zero, &untracked, last);
            if touched.is_empty() {
                return WorkerRefresh::Unchanged;
            }
            let mut scratch = Scratch::take(size);
            let read = &mut scratch.0[..size];
            let mut seen = SpanSeen::new();
            for &i in &touched {
                let (a, b) = span(i);
                if seen.insert((a, b)) {
                    read_span_skipping_unmapped(read, start, a, b, &last.unmapped, |off, dst| {
                        crate::host::copy_mapped(
                            dst.as_mut_ptr(),
                            self.memory.wrapping_add(off),
                            dst.len(),
                            false,
                        );
                    });
                }
            }
            // Bytes started coming in while the read ran: what was read
            // may hold half of them; the write's telling marks the pages
            // again, and the next refresh uploads them.
            if crate::soft::coming_waits() && crate::soft::coming_since(start, end, coming_before) {
                crate::soft::COMING_READ[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return WorkerRefresh::Unchanged;
            }
            let mut classifier = SpanClassifier::new();
            let fresh: Vec<Sub> = touched
                .into_iter()
                .filter(|&i| {
                    let (a, b) = span(i);
                    let (a0, b0) = (start + a, start + b);
                    if !untracked.iter().any(|&(f, e)| f < b0 && a0 < e)
                        && copy
                            .iter()
                            .any(|&(f, e)| f.max(a0).next_multiple_of(page) + page <= e.min(b0))
                    {
                        last.states[i] = TrackedSubresource::Unknown;
                        return true;
                    }
                    let state = classifier.classify(start, read, &last.unmapped, (a, b));
                    let prev = std::mem::replace(&mut last.states[i], state);
                    forced || prev != state
                })
                .map(|i| (i as u32, None))
                .collect::<Vec<Sub>>();
            if fresh.is_empty() {
                return WorkerRefresh::Unchanged;
            }
            let buffer = self.detile_into(read, &fresh, alloc);
            let Some((b, at)) = buffer else {
                for &(i, _) in &fresh {
                    last.states[i as usize] = TrackedSubresource::Unknown;
                }
                self.force_refresh
                    .store(true, std::sync::atomic::Ordering::Release);
                return WorkerRefresh::Unreadable;
            };
            last.uploaded = true;
            return WorkerRefresh::Uploaded((b, at, fresh));
        }
        if guard.comparing {
            return WorkerRefresh::Unchanged;
        }
        let memory = self.memory.expose_provenance();
        let read = move |at: usize, to: &mut [u8]| {
            crate::host::read_into(
                std::ptr::with_exposed_provenance(memory.wrapping_add(at)),
                to,
            )
        };
        let runs = COMPARE_SCRATCH.with_borrow_mut(|scratch| {
            scratch.resize(COMPARE_CHUNK, 0);
            read_changed(&mut guard, size, scratch, read)
        });
        let last = &mut *guard;
        let Some(runs) = runs else {
            return WorkerRefresh::Unreadable;
        };
        // Bytes started coming in while the read ran (as above): the next
        // refresh uploads them.
        if crate::soft::coming_waits() && crate::soft::coming_since(start, end, coming_before) {
            crate::soft::COMING_READ[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return WorkerRefresh::Unchanged;
        }
        if runs.is_empty() {
            return WorkerRefresh::Unchanged;
        }
        let n = self.footprints.len();
        let span = |i: usize| self.spans.get(i).copied().unwrap_or((0, size));
        let fresh: Vec<Sub> = (0..n)
            .filter(|&i| {
                let (a, b) = span(i);
                touches(&runs, a, b)
            })
            .map(|i| (i as u32, None))
            .collect::<Vec<Sub>>();
        if fresh.is_empty() {
            return WorkerRefresh::Unchanged;
        }
        let Some((b, at)) = self.detile_into(&last.read, &fresh, alloc) else {
            last.valid = false;
            return WorkerRefresh::Unreadable;
        };
        last.uploaded = true;
        WorkerRefresh::Uploaded((b, at, fresh))
    }

    /// Returns the bytes of title memory read, and the buffer it detiled
    /// into with the subresources detiled.
    fn refresh_now(
        &self,
        detile: impl FnOnce(&Self, &[u8], &[Sub]) -> Option<(ID3D12Resource, u64)>,
    ) -> (usize, Option<Upload>) {
        if self.tracked.is_none()
            && once_per_frame()
            && skip_same_frame(
                &self.uploaded_once,
                &self.checked_frame,
                crate::queue::presented(),
            )
        {
            return (0, None);
        }
        let all = || {
            (0..self.footprints.len() as u32)
                .map(|i| (i, None))
                .collect::<Vec<Sub>>()
        };
        let size = self.layout.size as usize;
        let start = self.memory as usize;
        let mut guard = crate::refresh_cost::lock_last(&self.last);
        if guard.snapshot_retired {
            return (0, None);
        }
        let coming_t = crate::refresh_cost::time(crate::refresh_cost::Phase::Coming);
        // A texture whose memory bytes are coming in from DirectStorage
        // waits for them (TARPON_COMING_WAITS): a read now could hold
        // half of them.
        let end = start.saturating_add(size);
        if crate::soft::coming_waits() && crate::soft::coming(start, end) {
            crate::soft::COMING_READ[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return (0, None);
        }
        crate::soft::read_coming(start, size);
        let coming_before = crate::soft::coming_seq();
        let forced = self
            .force_refresh
            .swap(false, std::sync::atomic::Ordering::AcqRel);
        drop(coming_t);
        // `TARPON_BLANK_PROBE=1`: a plane that was blank at its last upload
        // is looked at though its tracker is clean.
        let forced = forced || self.blank_has_content(start);
        if let Some(t) = &self.tracked {
            let last = &mut *guard;
            let take_t = crate::refresh_cost::time(crate::refresh_cost::Phase::Take);
            let take_h = crate::hitch::timed(crate::hitch::C::RefreshTake);
            // Most refreshes find nothing: the tracker's dense bit says so
            // without its lock (123,000 refreshes a frame, run evict3).
            #[cfg(feature = "diagnostics")]
            let planning = time_texture_upload(C::TexturePlanUs);
            let (copy, zero) = if forced {
                let _ = t.take_split(start, start + size);
                (vec![(start, start + size)], Vec::new())
            } else {
                if t.clean() {
                    return (0, None);
                }
                t.take_split(start, start + size)
            };
            let untracked = t.untracked(start, start + size);
            if copy.is_empty() && zero.is_empty() && untracked.is_empty() {
                return (0, None);
            }
            let page = crate::watch::PAGE;
            update_unmapped(&mut last.unmapped, &copy, &zero);
            drop(take_t);
            drop(take_h);
            let plan_t = crate::refresh_cost::time(crate::refresh_cost::Phase::Plan);
            // Only the subresources in the pages that changed (streamed
            // textures change page by page; a whole re-read and detile of
            // each cost up to 430 MB a frame, run integ2).
            let n = self.footprints.len();
            let span = |i: usize| self.spans.get(i).copied().unwrap_or((0, size));
            let touched =
                touched_subresources(n, &self.spans, size, start, &copy, &zero, &untracked, last);
            if touched.is_empty() {
                #[cfg(feature = "diagnostics")]
                {
                    let unmapped_bytes: u64 = zero.iter().map(|&(f, e)| (e - f) as u64).sum();
                    if unmapped_bytes > 0 {
                        crate::copystat::add(crate::copystat::C::Unmapped, unmapped_bytes);
                    }
                }
                return (0, None);
            }
            // A changed mapped page that holds only the subresource's bytes
            // says it changed (never bypassed for unmapped `zero` runs): of
            // it, only the rows whose tiled bytes the change touches are read
            // and detiled (one page written into mip 0 of a 4K texture re-read
            // and detiled all 16 MiB of it). Pages it shares with other data
            // the title writes (small textures): its own bytes decide, and it
            // is detiled whole. (Hashing a movie frame cost 8 ms a frame.)
            let own = |i: usize| {
                let (a, b) = span(i);
                let (a0, b0) = (start + a, start + b);
                // A mip spanning ordinary title memory must consider those
                // bytes even when no tracked page was written.
                !untracked.iter().any(|&(f, e)| f < b0 && a0 < e)
                    && copy
                        .iter()
                        .any(|&(f, e)| f.max(a0).next_multiple_of(page) + page <= e.min(b0))
            };
            // Every changed byte (mapped or newly unmapped) as offsets into
            // the memory, for the layout.
            let mut changed: Vec<(usize, usize)> = copy
                .iter()
                .chain(&zero)
                .map(|&(f, e)| (f.max(start) - start, e.min(start + size) - start))
                .filter(|r| r.0 < r.1)
                .collect();
            changed.sort_unstable();
            let use_rows = dirty_rows_enabled();
            type Band = Option<(std::ops::Range<u32>, std::ops::Range<usize>)>;
            let plan: Vec<(usize, Band)> = touched
                .into_iter()
                .map(|i| {
                    let s = i as u32;
                    let band = if use_rows && own(i) {
                        self.layout
                            .touched_rows(s % self.mips, s / self.mips, &changed)
                    } else {
                        None
                    };
                    (i, band)
                })
                .collect();
            if plan
                .iter()
                .all(|(_, band)| matches!(band, Some((rows, _)) if rows.is_empty()))
            {
                return (0, None);
            }
            #[cfg(feature = "diagnostics")]
            drop(planning);
            drop(plan_t);
            // Read only mapped spans through `copy_mapped`; pages known to be
            // unmapped from `take_split` are zeroed directly so `copy_mapped`
            // never enters its per-region `VirtualQuery` fallback on streamed
            // holes. Only the bytes detiled are written, and only they are
            // hashed and detiled.
            let scratch_t = crate::refresh_cost::time(crate::refresh_cost::Phase::Scratch);
            let mut scratch = Scratch::take(size);
            drop(scratch_t);
            let read = &mut scratch.0[..size];
            #[cfg(feature = "diagnostics")]
            let reading = time_texture_upload(C::TextureReadUs);
            #[cfg(feature = "diagnostics")]
            let (mut ranges, mut calls) = (0u64, 0u64);
            let source = plan.iter().filter_map(|(i, band)| match band {
                Some((rows, _)) if rows.is_empty() => None,
                Some((_, tiled)) => Some((tiled.start, tiled.end.min(size))),
                None => Some(span(*i)),
            });
            #[cfg(feature = "diagnostics")]
            let source = source.inspect(|&(a, b)| {
                if reading.is_some() && a < b {
                    ranges += 1;
                }
            });
            let reading_time = bytes::time(bytes::Part::Read);
            let read_t = crate::refresh_cost::time(crate::refresh_cost::Phase::Read);
            let (bytes, zeroed_bytes) = read_tracked_spans(
                read,
                start,
                source,
                &last.unmapped,
                coalesce_reads(),
                |off, dst| {
                    #[cfg(feature = "diagnostics")]
                    if reading.is_some() {
                        calls += 1;
                    }
                    let src = self.memory.wrapping_add(off);
                    #[cfg(target_arch = "x86_64")]
                    direct_read::copy(dst, src);
                    #[cfg(not(target_arch = "x86_64"))]
                    crate::host::copy_tracked_texture(dst, src);
                },
            );
            drop(reading_time);
            drop(read_t);
            bytes::tracked_read(bytes);
            #[cfg(feature = "diagnostics")]
            if reading.is_some() {
                drop(reading);
                add(C::TextureReadRanges, ranges);
                add(C::TextureReadCalls, calls);
            }
            #[cfg(feature = "diagnostics")]
            if zeroed_bytes > 0 {
                crate::copystat::add(crate::copystat::C::Unmapped, zeroed_bytes as u64);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = zeroed_bytes;
            // Bytes started coming in while the read ran: what was read may
            // hold half of them; the write's telling marks the pages again,
            // and the next refresh uploads them.
            if crate::soft::coming_waits() && crate::soft::coming_since(start, end, coming_before) {
                crate::soft::COMING_READ[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                return (bytes, None);
            }
            #[cfg(feature = "diagnostics")]
            let classifying = time_texture_upload(C::TextureClassifyUs);
            let classify_t = crate::refresh_cost::time(crate::refresh_cost::Phase::Classify);
            let mut classifier = SpanClassifier::new();
            let fresh: Vec<Sub> = plan
                .into_iter()
                .filter_map(|(i, band)| match band {
                    // None of its rows read the bytes changed.
                    Some((rows, _)) if rows.is_empty() => None,
                    Some((rows, _)) => {
                        last.states[i] = TrackedSubresource::Unknown;
                        Some((i as u32, Some(rows)))
                    }
                    None if own(i) => {
                        last.states[i] = TrackedSubresource::Unknown;
                        Some((i as u32, None))
                    }
                    None => {
                        let state = classifier.classify(start, read, &last.unmapped, span(i));
                        let prev = std::mem::replace(&mut last.states[i], state);
                        (prev != state).then_some((i as u32, None))
                    }
                })
                .collect();
            #[cfg(feature = "diagnostics")]
            drop(classifying);
            drop(classify_t);
            if fresh.is_empty() {
                return (bytes, None);
            }
            self.note_blank(read, &fresh);
            let buffer = detile(self, read, &fresh);
            if buffer.is_none() {
                let taken: Vec<(usize, usize)> = copy.iter().chain(&zero).copied().collect();
                t.retry(&taken);
                for &(i, _) in &fresh {
                    last.states[i as usize] = TrackedSubresource::Unknown;
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, bytes as u64);
            return (bytes, buffer.map(|(b, at)| (b, at, fresh)));
        }
        // Compared with the bytes last detiled, which tracked memory does
        // not keep. Hashing them instead ran at 0.45 GB/s under Wine on
        // Rosetta (blake3's AVX2 code, emulated), where no memory is
        // tracked: 30-250 ms per frame; the comparison runs at memory speed.
        // Read through the kernel, which refuses an unmapped page (streamed
        // textures may be unmapped until their pages arrive) instead of
        // faulting: asking `VirtualQuery` first cost about 2 ms in the
        // title's big pools (see `crate::host::copy_mapped`).
        if guard.comparing {
            return (0, None);
        }
        let memory = self.memory.expose_provenance();
        let read = move |at: usize, to: &mut [u8]| {
            crate::host::read_into(
                std::ptr::with_exposed_provenance(memory.wrapping_add(at)),
                to,
            )
        };
        // A large memory on the workers, a part each: one thread reads and
        // compares at about 14 GB/s under Wine on Rosetta, so a 90 MiB
        // texture held a refresh 6.5 ms on one worker, 2.8 ms on three.
        #[cfg(feature = "diagnostics")]
        let comparing = time_texture_upload(C::TextureCompareUs);
        let read_t = crate::refresh_cost::time(crate::refresh_cost::Phase::Read);
        let runs;
        (guard, runs) = if guard.valid
            && size > COMPARE_PART
            && let Some(pool) = workers()
        {
            read_changed_in_parts(&self.last, guard, size, pool, read)
        } else {
            let runs = COMPARE_SCRATCH.with_borrow_mut(|scratch| {
                scratch.resize(COMPARE_CHUNK, 0);
                read_changed(&mut guard, size, scratch, read)
            });
            (guard, runs)
        };
        #[cfg(feature = "diagnostics")]
        drop(comparing);
        drop(read_t);
        let last = &mut *guard;
        let Some(runs) = runs else {
            #[cfg(feature = "diagnostics")]
            tracing::debug!(
                memory = ?self.memory,
                size,
                desc = ?self.layout.desc,
                "a sampled texture's memory is not readable"
            );
            // Never uploaded: zeros, as a committed texture starts (one in
            // a heap of textures starts with whatever the range held).
            if last.uploaded {
                return (0, None);
            }
            let zeros = vec![0u8; size];
            let every = all();
            let buffer = detile(self, &zeros, &every);
            last.uploaded = buffer.is_some();
            return (0, buffer.map(|(b, at)| (b, at, every)));
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        bytes::compared(size, self.in_place, !runs.is_empty());
        // Bytes started coming in while the read ran (as above): the next
        // refresh uploads them.
        if crate::soft::coming_waits() && crate::soft::coming_since(start, end, coming_before) {
            crate::soft::COMING_READ[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return (size, None);
        }
        if runs.is_empty() {
            return (size, None);
        }
        // Only the subresources the changed runs touch, as the tracked path
        // above does from the tracker's pages: the others would detile and
        // upload the bytes their host texture already holds. (Runs in bytes
        // no subresource lies in touch nothing, and detile nothing.)
        let n = self.footprints.len();
        let span = |i: usize| self.spans.get(i).copied().unwrap_or((0, size));
        let fresh: Vec<Sub> = (0..n)
            .filter(|&i| {
                let (a, b) = span(i);
                touches(&runs, a, b)
            })
            .map(|i| (i as u32, None))
            .collect();
        if fresh.is_empty() {
            return (size, None);
        }
        let buffer = detile(self, &last.read, &fresh);
        if buffer.is_some() {
            self.uploaded_once
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        last.uploaded = last.uploaded || buffer.is_some();
        if buffer.is_none() {
            // Read again (and detiled) at the next refresh.
            last.valid = false;
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        (size, buffer.map(|(b, at)| (b, at, fresh)))
    }

    /// Where the subresources of an upload lie in its staging space: one 2D
    /// band from row zero ([`Staging::packed_band`]); else, with
    /// [`staging_compact`], only they, one after another (512-byte aligned,
    /// as placed footprints must be), each with its footprint's pitch and
    /// rows, if that takes less than the whole texture; else at the
    /// texture's copyable footprints, space for the whole texture.
    ///
    /// The whole texture's space was taken for any detile but a single band:
    /// one mip of a 4096x4096 BC7 texture took 22 MB, a staging chunk of its
    /// own (made new, about 4 ms under Wine), a texture over 32 MB a buffer of
    /// its own (old line, run mt167: the "detiling" of 0.7 MB of rows cost
    /// 21 ms a frame, where the detile itself runs at about 20 GB/s).
    /// Whether this texture may be a video plane at all (and the probe is
    /// on): one byte an element, big enough, tracked.
    fn plane_like(&self) -> bool {
        crate::blank_probe::on()
            && self.tracked.is_some()
            && crate::blank_probe::candidate(
                self.layout.desc.element_bytes,
                self.layout.desc.block,
                self.layout.size,
            )
    }

    /// Notes whether what `read` holds of the subresources `fresh` (about
    /// to be uploaded) is all zeros, for [`Staging::blank_has_content`].
    fn note_blank(&self, read: &[u8], fresh: &[Sub]) {
        if !self.plane_like() {
            return;
        }
        let size = self.layout.size as usize;
        let blank = fresh.iter().all(|&(i, _)| {
            let (a, b) = self.spans.get(i as usize).copied().unwrap_or((0, size));
            crate::blank_probe::all_zero(&read[a.min(size)..b.min(size)])
        });
        // A part that is not zero ends it; a blank part keeps a blank whole
        // blank only when every subresource was uploaded now.
        let whole = fresh.len() == self.footprints.len();
        let was = self.blank.load(std::sync::atomic::Ordering::Relaxed);
        self.blank.store(
            blank && (whole || was),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// Whether this plane, blank at its last upload, now holds a non-zero
    /// piece in memory its tracker did not report (`TARPON_BLANK_PROBE=1`).
    /// Logged, with the first few of them.
    fn blank_has_content(&self, start: usize) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.plane_like() || !self.blank.load(Relaxed) {
            return false;
        }
        if !self.tracked.as_ref().is_some_and(|t| t.clean()) {
            return false;
        }
        let size = self.layout.size as usize;
        let mut piece = [0u8; crate::blank_probe::PIECE];
        let found = crate::blank_probe::points(0, size).into_iter().any(|at| {
            crate::host::read_into(start.wrapping_add(at) as *const u8, &mut piece)
                && !crate::blank_probe::all_zero(&piece)
        });
        if found {
            self.blank.store(false, Relaxed);
            static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SEEN.fetch_add(1, Relaxed) < 32 {
                tracing::warn!(
                    memory = ?self.memory,
                    width = self.layout.desc.width,
                    height = self.layout.desc.height,
                    "TARPON_BLANK_PROBE: a plane blank at its upload holds content its tracker did not report; refreshing it"
                );
            }
        }
        found
    }

    fn placement(&self, subresources: &[Sub]) -> Placement {
        if let Some(band) = self.packed_band(subresources) {
            return Placement::Band(band);
        }
        if !staging_compact() {
            return Placement::Footprints;
        }
        let mut at = 0u64;
        let offsets: Vec<u64> = subresources
            .iter()
            .map(|(i, _)| {
                let i = *i as usize;
                let offset = at.next_multiple_of(512);
                let f = self.footprints[i].Footprint;
                at = offset + u64::from(f.RowPitch) * u64::from(self.rows[i]) * u64::from(f.Depth);
                offset
            })
            .collect();
        if at.max(1) >= self.size {
            return Placement::Footprints;
        }
        Placement::Compact(offsets, at.max(1))
    }

    /// A single partial 2D band can use a short placed footprint. Other
    /// uploads keep the staging layout returned by GetCopyableFootprints.
    fn packed_band(&self, subresources: &[Sub]) -> Option<PackedBand> {
        let [(subresource, Some(rows))] = subresources else {
            return None;
        };
        let index = *subresource as usize;
        let mut footprint = self.footprints[index];
        if self.layout.desc.dimension != tarpon_formats::texture::Dimension::Tex2d
            || footprint.Footprint.Depth != 1
            || rows.is_empty()
            || rows.end > self.rows[index]
            || *rows == (0..self.rows[index])
        {
            return None;
        }
        let block = self.layout.desc.block.max(1);
        let top = rows.start * block;
        let bottom = (rows.end * block).min(footprint.Footprint.Height);
        if bottom <= top {
            return None;
        }
        footprint.Offset = 0;
        footprint.Footprint.Height = bottom - top;
        Some(PackedBand {
            footprint,
            top,
            rows: rows.end - rows.start,
        })
    }

    /// Detiles `subresources` of `tiled` (the texture's memory) into a
    /// staging buffer (`None` if none could be had or a subresource could
    #[cfg(test)]
    /// not be read).
    fn detile(&self, tiled: &[u8], subresources: &[Sub]) -> Option<(ID3D12Resource, u64)> {
        self.detile_into(tiled, subresources, &mut staging_space)
    }

    /// Detiles `subresources` of `tiled` into staging space returned by
    /// `alloc`.
    fn detile_into(
        &self,
        tiled: &[u8],
        subresources: &[Sub],
        alloc: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, u64, *mut u8)>,
    ) -> Option<(ID3D12Resource, u64)> {
        let place = self.placement(subresources);
        let packed = place.band();
        let size = place.bytes(self.size);
        #[cfg(feature = "diagnostics")]
        let allocating = time_texture_upload(C::TextureAllocUs);
        let space = bytes::time(bytes::Part::Space);
        let space_t = crate::refresh_cost::time(crate::refresh_cost::Phase::Space);
        let (buffer, at, data) = alloc(size)?;
        drop(space_t);
        drop(space);
        let _detiling = bytes::time(bytes::Part::Detile);
        let _detile_t = crate::refresh_cost::time(crate::refresh_cost::Phase::Detile);
        #[cfg(feature = "diagnostics")]
        drop(allocating);
        #[cfg(feature = "diagnostics")]
        // Scanned only when its message is wanted: a pass over every
        // texture read, in timing runs too.
        if tracing::enabled!(tracing::Level::DEBUG) {
            if tiled.iter().all(|&b| b == 0) {
                tracing::debug!(
                    memory = ?self.memory,
                    desc = ?self.layout.desc,
                    "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
                );
            } else {
                tracing::debug!(memory = ?self.memory, desc = ?self.layout.desc, "a sampled texture detiled");
            }
        }
        #[cfg(feature = "diagnostics")]
        let _detiling = time_texture_upload(C::TextureDetileUs);
        for (k, (i, band)) in subresources.iter().enumerate() {
            let i = *i;
            let (mip, slice) = (i % self.mips, i / self.mips);
            let footprint = place.footprint(self, k, i as usize);
            let rows = place.rows(self, i as usize);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = subresource_len(footprint.Offset, pitch, rows, f.Depth, size);
            // SAFETY: `subresource_len` clamps `len` to `size - footprint.Offset`,
            // keeping the slice strictly inside the mapped staging buffer even when
            // GetCopyableFootprints does not pad the final row of the last subresource.
            let linear =
                unsafe { std::slice::from_raw_parts_mut(data.add(footprint.Offset as usize), len) };
            let done = match (packed, band) {
                (Some(_), Some(r)) => {
                    self.layout
                        .detile_packed_rows(tiled, mip, slice, linear, pitch, r.clone())
                }
                (_, Some(r)) => self.layout.detile_rows(
                    tiled,
                    mip,
                    slice,
                    linear,
                    pitch,
                    pitch * rows as usize,
                    r.clone(),
                ),
                (_, None) => {
                    self.layout
                        .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize)
                }
            };
            if let Err(e) = done {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return None;
            }
            let rows_done = band
                .as_ref()
                .map_or(rows, |r| r.end.saturating_sub(r.start));
            bytes::staged(pitch as u64 * u64::from(rows_done) * u64::from(f.Depth));
        }
        Some((buffer, at))
    }
}

/// A buffer for the title memory a refresh reads, kept by the thread for
/// its next refresh: a fresh one for each texture cost a zero-fill and a
/// page fault per 4 KiB (129,000 faults in a frame, run placed1).
struct Scratch(Vec<u8>);

thread_local! {
    static SCRATCH: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
}

/// The read buffers of textures over [`Scratch::KEEP`], shared by the
/// threads: each refresh of such a texture allocated and zeroed its whole
/// size again (a page fault per 4 KiB and the fill) though it reads only
/// the spans that changed. Kept while refreshes of that size are lately
/// (`recycle` trims), and then without a fill: only growth is zeroed.
static SCRATCH_BIG: Mutex<crate::recent::Pool> = Mutex::new(crate::recent::Pool::new());

/// [`SCRATCH_BIG`]'s bytes at most (the buffers of several workers' big
/// textures at once).
const SCRATCH_BIG_BYTES: usize = 256 << 20;

impl Scratch {
    const KEEP: usize = 32 << 20;

    /// The thread's buffer, at least `size` bytes.
    fn take(size: usize) -> Self {
        if size > Self::KEEP {
            let taken = crate::refresh_cost::lock_scratch(&SCRATCH_BIG).take(size);
            // Filled without the lock: several workers refresh big textures.
            return Scratch(crate::recent::Pool::filled(taken, size));
        }
        let mut v = SCRATCH.take();
        if v.len() < size {
            // Vec can double across the retention limit on an otherwise cacheable request.
            if size <= Self::KEEP && v.capacity() > Self::KEEP / 2 {
                v.reserve_exact(size - v.len());
            }
            v.resize(size, 0);
        }
        Scratch(v)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // The largest textures' buffers go to the shared pool, which keeps
        // those lately used.
        if self.0.capacity() <= Self::KEEP {
            SCRATCH.set(std::mem::take(&mut self.0));
        } else {
            let now = std::time::Instant::now();
            let mut pool = SCRATCH_BIG.lock().unwrap_or_else(|e| e.into_inner());
            pool.keep(std::mem::take(&mut self.0), now, SCRATCH_BIG_BYTES);
        }
    }
}

/// Bytes of title memory read at a time to compare it: small enough to stay
/// in the cache between the read and the comparison, large enough that a
/// texture takes few kernel calls.
const COMPARE_CHUNK: usize = 1 << 20;

thread_local! {
    /// Where [`read_changed`] reads a chunk (`COMPARE_CHUNK` bytes).
    static COMPARE_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Reads the `size` bytes of title memory behind `read` (`read(at, to)` fills
/// `to` with the bytes from `at` on, false if a page of them is not
/// readable) into `last.read`, the bytes last detiled, if they differ from
/// them: whether they did, or none if a page was not readable (the texture
/// then keeps what it was last given).
///
/// The memory is read a `scratch` at a time and compared with `last.read`
/// there, so memory that did not change is read once, as comparing it alone
/// reads it, and not copied. The compare itself is
/// `tarpon_formats::texture::changed_runs`: a chunk that compares
/// slice-equal is answered so without a walk — the byte walk runs only
/// in the chunks that differ, almost every chunk of almost every
/// refresh comparing equal. The answer is the runs of bytes that differ
/// (they need not be maximal across the chunks), kept up to date in
/// `last.read`; a memory not read whole yet is one run of everything. A
/// read that fails part way leaves `last.read` half new: it stays invalid
/// until all of the memory has been read, which then counts as a change
/// however the bytes compare.
fn read_changed(
    last: &mut Last,
    size: usize,
    scratch: &mut [u8],
    read: impl Fn(usize, &mut [u8]) -> bool,
) -> Option<Vec<(usize, usize)>> {
    let _t = bytes::time(bytes::Part::Read);
    last.read.resize(size, 0);
    if !last.valid {
        // Not the memory's yet (never read, or a read failed part way):
        // read it all, which counts as a change however the bytes compare.
        if !read(0, &mut last.read) {
            return None;
        }
        last.valid = true;
        return Some(vec![(0, size)]);
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    if !compare_range(0, &mut last.read, scratch, &read, &mut runs) {
        // Where no differing byte was kept, `last.read` is still the
        // memory's; where one was, it is half new, and not trusted.
        last.valid = runs.is_empty();
        return None;
    }
    Some(runs)
}

/// Memory a worker reads and compares at a time when a large memory is
/// split (whole compare chunks, so the runs are those one thread finds).
/// Smaller memories, most textures, stay on the refresh's own thread.
const COMPARE_PART: usize = 8 * COMPARE_CHUNK;

/// [`read_changed`] of a memory larger than `COMPARE_PART` whose
/// `last.read` is valid, on the workers a part each, with the same answer.
/// `last`'s lock is let go meanwhile, `comparing` set and `read` taken
/// out: a worker waiting for the parts may run another refresh of this
/// texture (from another submission), which would wait on the lock it
/// holds. A part that fails to read fails the answer; `last.read` stays
/// valid only if no part kept a differing byte, as one thread's would.
fn read_changed_in_parts<'a>(
    lock: &'a Mutex<Last>,
    mut guard: std::sync::MutexGuard<'a, Last>,
    size: usize,
    pool: &rayon::ThreadPool,
    read: impl Fn(usize, &mut [u8]) -> bool + Sync,
) -> (std::sync::MutexGuard<'a, Last>, Option<Vec<(usize, usize)>>) {
    /// On a panic in a part: the bytes are gone, so the memory is read
    /// whole at the next refresh.
    struct Reset<'a>(&'a Mutex<Last>);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                let mut last = self.0.lock().unwrap_or_else(|e| e.into_inner());
                (last.comparing, last.valid) = (false, false);
            }
        }
    }
    guard.read.resize(size, 0);
    let mut kept = std::mem::take(&mut guard.read);
    guard.comparing = true;
    drop(guard);
    let reset = Reset(lock);
    let parts: Vec<(bool, Vec<(usize, usize)>)> = pool.install(|| {
        kept.par_chunks_mut(COMPARE_PART)
            .enumerate()
            .map(|(k, kept)| {
                // Borrowed only inside the part: a worker runs other work
                // (another refresh, which borrows it too) only between parts.
                COMPARE_SCRATCH.with_borrow_mut(|scratch| {
                    scratch.resize(COMPARE_CHUNK, 0);
                    let mut runs = Vec::new();
                    let whole = compare_range(k * COMPARE_PART, kept, scratch, &read, &mut runs);
                    (whole, runs)
                })
            })
            .collect()
    });
    drop(reset);
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    guard.comparing = false;
    if guard.snapshot_retired {
        return (guard, Some(Vec::new()));
    }
    guard.read = kept;
    let whole = parts.iter().all(|&(whole, _)| whole);
    let runs: Vec<(usize, usize)> = parts.into_iter().flat_map(|(_, runs)| runs).collect();
    if !whole {
        guard.valid = runs.is_empty();
        return (guard, None);
    }
    (guard, Some(runs))
}

/// Reads the memory behind `read` from `at` on, a `scratch` at a time, and
/// compares it with `kept`, the bytes last read there, adding the runs that
/// differ (and keeping their bytes): false at the first chunk with a page
/// that is not readable (the chunks after it are not read).
fn compare_range(
    at: usize,
    kept: &mut [u8],
    scratch: &mut [u8],
    read: &impl Fn(usize, &mut [u8]) -> bool,
    runs: &mut Vec<(usize, usize)>,
) -> bool {
    let mut done = 0;
    while done < kept.len() {
        let n = scratch.len().min(kept.len() - done);
        let chunk = &mut scratch[..n];
        if !read(at + done, chunk) {
            return false;
        }
        tarpon_formats::texture::changed_runs(at + done, &mut kept[done..done + n], chunk, runs);
        done += n;
    }
    true
}

/// Whether every 64 KiB page overlapping `[a0, b0)` is currently known
/// unmapped.
fn all_pages_unmapped(unmapped: &std::collections::BTreeSet<usize>, a0: usize, b0: usize) -> bool {
    if a0 >= b0 {
        return true;
    }
    if unmapped.is_empty() {
        return false;
    }
    let page = crate::watch::PAGE;
    let pages = a0 / page..b0.div_ceil(page);
    unmapped.range(pages.clone()).copied().eq(pages)
}

fn coalesce_reads() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::switch::on("TARPON_TEXTURE_READ_COALESCE"))
}

/// Reads the tiled bytes needed by selected subresources, optionally joining
/// touching and overlapping ranges before splitting around unmapped pages.
fn read_tracked_spans(
    read: &mut [u8],
    start: usize,
    spans: impl IntoIterator<Item = (usize, usize)>,
    unmapped: &std::collections::BTreeSet<usize>,
    coalesce: bool,
    mut read_mapped: impl FnMut(usize, &mut [u8]),
) -> (usize, usize) {
    let (mut mapped, mut zeroed) = (0, 0);
    let mut read_span = |a, b| {
        let (bytes, zeros) =
            read_span_skipping_unmapped(read, start, a, b, unmapped, &mut read_mapped);
        mapped += bytes;
        zeroed += zeros;
    };
    if coalesce {
        let mut merged = crate::ranges::Ranges::new();
        for (a, b) in spans {
            merged.insert(a, b, 0);
        }
        for (a, b) in merged.iter() {
            read_span(a, b);
        }
    } else {
        let mut done = Vec::new();
        for (a, b) in spans {
            if a < b && !done.contains(&(a, b)) {
                read_span(a, b);
                done.push((a, b));
            }
        }
    }
    (mapped, zeroed)
}

/// Reads `[a, b)` of a texture starting at `start` into `read[a..b]`, filling
/// pages in `unmapped` with zeros directly and invoking `read_mapped` only for
/// contiguous spans outside `unmapped`. Returns `(mapped_bytes, zeroed_bytes)`.
fn read_span_skipping_unmapped(
    read: &mut [u8],
    start: usize,
    a: usize,
    b: usize,
    unmapped: &std::collections::BTreeSet<usize>,
    mut read_mapped: impl FnMut(usize, &mut [u8]),
) -> (usize, usize) {
    if a >= b {
        return (0, 0);
    }
    let page = crate::watch::PAGE;
    let (a0, b0) = (start + a, start + b);
    if unmapped.is_empty() {
        read_mapped(a, &mut read[a..b]);
        return (b - a, 0);
    }
    // Walk only holes. Everything between consecutive zeroed spans can
    // be read together without looking up each mapped page in the tree.
    let mut holes = unmapped.range(a0 / page..b0.div_ceil(page)).peekable();
    let mut cursor = a;
    let mut zeroed_bytes = 0;
    while let Some(&first) = holes.next() {
        let hole = (first * page).max(a0) - start;
        if cursor < hole {
            read_mapped(cursor, &mut read[cursor..hole]);
        }
        let mut last = first;
        while holes.next_if(|&&p| p == last + 1).is_some() {
            last += 1;
        }
        let end = (last + 1).saturating_mul(page).min(b0) - start;
        read[hole..end].fill(0);
        zeroed_bytes += end - hole;
        cursor = end;
    }
    if cursor < b {
        read_mapped(cursor, &mut read[cursor..b]);
    }
    (b - a - zeroed_bytes, zeroed_bytes)
}

/// Whether any changed run of a texture's memory (offset, length) touches
/// the subresource's bytes `[a, b)`.
fn touches(runs: &[(usize, usize)], a: usize, b: usize) -> bool {
    runs.iter().any(|&(at, len)| at < b && a < at + len)
}

/// Bytes available in the staging buffer for a subresource at `offset`.
/// D3D12's `GetCopyableFootprints` omits trailing row-pitch padding on the
/// final row of the final subresource, so `pitch * rows * depth` can exceed
/// `total - offset`.
fn subresource_len(offset: u64, pitch: usize, rows: u32, depth: u32, total: u64) -> usize {
    let padded = pitch
        .saturating_mul(rows as usize)
        .saturating_mul(depth as usize);
    let remaining = usize::try_from(total.saturating_sub(offset)).unwrap_or(usize::MAX);
    padded.min(remaining)
}

/// Whether `[at, at + len)` is committed, readable memory (streamed textures
/// may be unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    matches!(check_committed(at, len), CommittedCheck::Committed)
}

/// What [`check_committed`] found of `[at, at + len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CommittedCheck {
    /// Every page is `MEM_COMMIT` and readable.
    Committed,
    /// The region `[start, end)` `VirtualQuery` reported is not. `cacheable`
    /// only for a private `MEM_RESERVE` region: never `MEM_FREE` (a fresh
    /// `VirtualAlloc(null, ...)` or heap allocation lands in free space
    /// without our hooks hearing of it), nor `PAGE_GUARD` or `MEM_COMMIT`
    /// with `PAGE_NOACCESS` (which `VirtualProtect` makes readable without a
    /// commit). Ported from Agy's commits via Zebeast (6ff8be575, 2f9e629b6).
    Uncommitted {
        start: u64,
        end: u64,
        cacheable: bool,
    },
    /// The address overflowed, or `VirtualQuery` gave no region.
    Invalid,
}

/// Whether `[at, at + len)` is committed, readable memory, and if not, the
/// region `VirtualQuery` reported where it is not ([`CommittedCheck`]).
pub(crate) fn check_committed(at: *const u8, len: usize) -> CommittedCheck {
    // A page the runtime's table shows (TARPON_SOFT_PAGES) has its bytes
    // (the section's own view reads them, a touch maps them there).
    if crate::soft::any(at as usize, (at as usize).saturating_add(len)) {
        return CommittedCheck::Committed;
    }
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_PRIVATE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS,
        VirtualQuery,
    };
    let mut p = at as usize;
    let Some(end) = p.checked_add(len) else {
        return CommittedCheck::Invalid;
    };
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return CommittedCheck::Invalid;
        }
        let region_start = info.BaseAddress as usize;
        let next = region_start.saturating_add(info.RegionSize);
        let unreadable = info.Protect == 0 || info.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0;
        if info.State != MEM_COMMIT || unreadable {
            if region_start > p || next <= p {
                return CommittedCheck::Invalid;
            }
            let cacheable = info.State == MEM_RESERVE && info.Type == MEM_PRIVATE;
            return CommittedCheck::Uncommitted {
                start: region_start as u64,
                end: next as u64,
                cacheable,
            };
        }
        if next <= p {
            return CommittedCheck::Invalid;
        }
        p = next;
    }
    CommittedCheck::Committed
}

/// The staging state of a title texture's host texture, made on first use
/// (one for all title textures of its memory).
pub(crate) fn staging(resource: This, texture: &ID3D12Resource) -> Option<Arc<Staging>> {
    let copy = crate::resource::host_copy(resource)?;
    let mut held = copy.staging.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = held.as_ref() {
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() && !(xor_uploads() && layout.addressable()) {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(d.MipLevels)
    } else {
        u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    let layout_size = layout.size as usize;
    let spans = spans(&layout, count, u32::from(d.MipLevels));
    let tracking = crate::hitch::timed(crate::hitch::C::StagingTrackNs);
    let tracked = crate::watch::track_texture(memory as usize, layout_size);
    drop(tracking);
    crate::hitch::add(crate::hitch::C::StagingsMade, 1);
    // For the byte counts (`TARPON_TEXTURE_BYTES`): an untracked texture
    // whose memory is read in place, which the guards could track.
    let in_place = tracked.is_none()
        && bytes::on()
        && crate::shadow::in_place_covers(memory as u64, memory as u64 + layout_size as u64);
    bytes::made(tracked.is_some(), in_place);
    // Use the staging lock from `host_writes` to cover a first stage made
    // after host ownership changed, including worker-only publication.
    let snapshot_retired =
        tracked.is_none() && copy.host_written.load(std::sync::atomic::Ordering::Relaxed);
    let s = Arc::new(Staging {
        size: total,
        footprints,
        rows,
        layout,
        mips: u32::from(d.MipLevels),
        memory,
        tracked,
        in_place,
        uploaded_once: std::sync::atomic::AtomicBool::new(false),
        blank: std::sync::atomic::AtomicBool::new(false),
        force_refresh: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        checked_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
        spans,
        last: Mutex::new(Last {
            snapshot_retired,
            ..Last::default()
        }),
        uploads: Default::default(),
        copied: Default::default(),
    });
    *held = Some(s.clone());
    Some(s)
}

/// Whether tracked writes into a subresource that owns a changed page detile
/// and upload only the touched rows (`TARPON_DIRTY_ROWS=0` falls back to
/// detiling the whole subresource).
/// Opt-in (`TARPON_TEXTURE_XOR=1`): title textures in the pipe and bank XOR modes (`_X`, `_T`)
/// are detiled from title memory and uploaded like the others, by the equations of
/// `tarpon_formats::texture` (`SW_4KB_R_X` and multisampled ones still are not). Off, they are
/// not uploaded, as before the modes had addresses: their host textures hold only what the host
/// renders into them. Off by default because the addresses rest on an assumed pipe configuration
/// and a pipe-bank XOR of 0, and because textures that showed nothing would then show the title's
/// memory.
fn xor_uploads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_TEXTURE_XOR").is_some_and(|v| v == "1"))
}

fn dirty_rows_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| dirty_rows_from_env(std::env::var_os("TARPON_DIRTY_ROWS").as_deref()))
}

fn dirty_rows_from_env(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// Opt-in (`TARPON_TEXTURE_ONCE_PER_FRAME=1`): check already-uploaded
/// untracked textures at most once per presented frame instead of on every
/// command-list submission (~35x/frame in GTA VI under Rosetta/Wine where
/// watch tracking is off). Newly created or not-yet-readable textures are
/// still checked on every submission until their first real upload lands.
fn once_per_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_TEXTURE_ONCE_PER_FRAME"))
}

fn skip_same_frame(
    uploaded_once: &std::sync::atomic::AtomicBool,
    checked_frame: &std::sync::atomic::AtomicU64,
    frame: u64,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    uploaded_once.load(Relaxed) && checked_frame.swap(frame, Relaxed) == frame
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    mod compact_placement;
    mod compact_upload;
    mod direct_tracked;

    pub(crate) fn untracked_bytes(staging: &Staging) -> Vec<(usize, usize)> {
        let start = staging.memory as usize;
        staging
            .tracked
            .as_ref()
            .unwrap()
            .untracked(start, start + staging.layout.size as usize)
    }

    /// Simulates unavailable staging space after the texture took its pages.
    pub(crate) fn defer_one_upload(staging: &Staging) {
        let mut attempted = false;
        let (read, upload) = staging.refresh_now(|_, _, _| {
            attempted = true;
            None
        });
        assert!(attempted && read > 0 && upload.is_none());
    }

    /// Per-slot staging (D3 step 3): the staging space a flight slot's
    /// preparation took is not handed out again while that slot's flight may
    /// still run: recycling the next slots (the preparation behind it) never
    /// frees or rewinds it; only the slot's own recycle does.
    #[test]
    fn staging_space_of_a_slot_is_not_rewound_by_the_next_slots() {
        let Some(_host) = host() else {
            return; // no host GPU here
        };
        let _serial = STAGING_TEST.lock().unwrap_or_else(|e| e.into_inner());
        let at = |(_, offset, data): (ID3D12Resource, u64, *mut u8)| (data as usize, offset);
        recycle_slot(0);
        recycle_slot(1);
        recycle_slot(0);
        let first = at(staging_space(4096).expect("slot 0 staging"));
        // The next slot's preparation: it must not be given slot 0's bytes.
        recycle_slot(1);
        let second = at(staging_space(4096).expect("slot 1 staging"));
        recycle_slot(2);
        let third = at(staging_space(4096).expect("slot 2 staging"));
        let end = |(data, _): (usize, u64)| data..data + 4096;
        for other in [second, third] {
            let (a, b) = (end(first), end(other));
            assert!(a.end <= b.start || b.end <= a.start, "{first:?} {other:?}");
        }
        let (a, b) = (end(second), end(third));
        assert!(a.end <= b.start || b.end <= a.start);
        // Slot 0's own recycle frees its chunk again: its space is reusable.
        recycle_slot(0);
        let chunk_of = |(data, offset): (usize, u64)| data - offset as usize;
        let free = CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        let held = |chunk: usize| {
            free.free.iter().any(|(_, data)| *data == chunk)
                || free.in_use.iter().flatten().any(|(_, data)| *data == chunk)
                || free
                    .current
                    .as_ref()
                    .is_some_and(|(_, data)| *data == chunk)
        };
        assert!(held(chunk_of(first)), "the chunk is kept, not lost");
        assert!(held(chunk_of(second)) && held(chunk_of(third)));
    }

    static STAGING_TEST: Mutex<()> = Mutex::new(());

    #[test]
    fn dirty_rows_switch_defaults_on_and_honors_zero() {
        use std::ffi::OsStr;
        assert!(dirty_rows_from_env(None));
        assert!(dirty_rows_from_env(Some(OsStr::new("1"))));
        assert!(!dirty_rows_from_env(Some(OsStr::new("0"))));
    }

    #[test]
    fn single_page_write_in_bc7_mip_uploads_only_touched_block_rows() {
        let Some(_host) = host() else {
            return; // no host GPU here
        };
        let page = crate::watch::PAGE;
        // 512x512 BC7 (format 98, 16 bytes/4x4 block = 128x128 block rows,
        // 256 KiB = 4 pages in SW_64KB_S layout = 0x109).
        let address = crate::watch::tests::pool(8);
        let words: [u32; 14] = [
            3,
            0,
            0,
            0,
            512,
            0,
            512,
            1 | (1 << 16),
            98, // DXGI_FORMAT_BC7_UNORM
            1,
            0,
            0x109, // SW_64KB_S
            0,
            0,
        ];
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out = std::ptr::null();
        let hr = crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(hr, 0);
        let tex = crate::resource::host_resource(out).expect("host texture");
        let s = staging(out, &tex).expect("staging");
        assert!(s.tracked.is_some());
        assert_eq!(s.layout.size as usize, 4 * page);
        assert_eq!(s.rows[0], 128, "512 px / 4 px per BC7 block");

        // Initial refresh uploads the entire mip.
        let (read0, upload0) = s.refresh_now(Staging::detile);
        assert_eq!(read0, 4 * page);
        let (_, _, subs0) = upload0.expect("initial upload");
        assert_eq!(subs0, vec![(0, Some(0..128))]);

        // Writing one 64 KiB page (page 2 of 4) touches only half the block rows
        // (64 of 128) and reads only the 2 pages covering that row band (128 KiB),
        // rather than all 256 KiB.
        // SAFETY: page 2 of our 8-page pool.
        unsafe { ((address + 2 * page) as *mut u8).write_bytes(0x5a, page) };
        let (read1, upload1) = s.refresh_now(Staging::detile);
        let (_, _, subs1) = upload1.expect("partial upload");
        assert_eq!(subs1.len(), 1);
        let (sub, band) = &subs1[0];
        assert_eq!(*sub, 0);
        let band = band.as_ref().expect("partial row band");
        assert!(
            !band.is_empty() && band.len() < s.rows[0] as usize,
            "expected partial block-row band, got {band:?} of {}",
            s.rows[0]
        );
        assert!(
            read1 < 4 * page,
            "expected fewer tiled bytes read ({read1}) than full mip ({})",
            4 * page
        );

        // Clean up tracker reference.
        if let Some(copy) = crate::resource::host_copy(out) {
            copy.staging
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            crate::resource::GIVE_UPS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        drop(s);
        crate::object::release(out);
    }

    #[test]
    fn texture_scratch_reuses_growing_buffers_within_the_retained_capacity() {
        let mib = 1 << 20;
        SCRATCH.set(Vec::new());
        drop(Scratch::take(31 * mib));
        drop(Scratch::take(32 * mib));
        let kept = SCRATCH.take();
        assert_eq!(kept.len(), 32 * mib);
        assert!(
            kept.capacity() <= 32 * mib,
            "kept {} bytes",
            kept.capacity()
        );
        drop(kept);
        drop(Scratch::take(33 * mib));
        assert_eq!(SCRATCH.take().capacity(), 0);
    }

    #[test]
    fn parallel_texture_work_reuses_workers_and_finishes_before_returning() {
        use std::collections::HashSet;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        let workers = Mutex::new(HashSet::new());
        let visits = [const { AtomicUsize::new(0) }; 16];
        for pass in 1..=8 {
            in_parallel(visits.len(), |i| {
                let _ = workers.lock().unwrap().insert(std::thread::current().id());
                visits[i].fetch_add(1, Relaxed);
            });
            assert!(visits.iter().all(|count| count.load(Relaxed) == pass));
        }
        assert!(workers.into_inner().unwrap().len() <= 4);
    }

    /// Nested `in_parallel` called while holding a non-recursive `Mutex` must
    /// execute inline via `IN_PARALLEL` instead of re-entering Rayon
    /// work-stealing and self-deadlocking on an unrelated outer job.
    #[test]
    fn nested_in_parallel_under_non_recursive_mutex_never_self_deadlocks() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let shared_lock = Mutex::new(0usize);
        let completed = AtomicUsize::new(0);

        for _round in 0..64 {
            in_parallel(8, |_outer| {
                let mut guard = shared_lock.lock().expect("outer non-recursive lock");
                *guard += 1;
                let inner_sum = AtomicUsize::new(0);
                in_parallel(16, |inner| {
                    inner_sum.fetch_add(inner + 1, Ordering::Relaxed);
                });
                assert_eq!(inner_sum.load(Ordering::Relaxed), (1..=16).sum::<usize>());
                completed.fetch_add(1, Ordering::Relaxed);
            });
        }

        assert_eq!(completed.load(Ordering::Relaxed), 64 * 8);
        assert_eq!(*shared_lock.lock().unwrap(), 64 * 8);
    }

    #[test]
    fn subresource_len_stays_inside_staging_total() {
        // A 4x4 RGBA8 texture has RowPitch=256, rows=4, last_row=16 -> total=784.
        // Padded size (1024) must be clamped to 784 so from_raw_parts_mut stays in bounds.
        assert_eq!(subresource_len(0, 256, 4, 1, 784), 784);
        assert_eq!(subresource_len(512, 256, 4, 1, 784), 272);
        assert_eq!(subresource_len(0, 256, 4, 1, 2048), 1024);
    }

    /// `read_changed` over `memory` in chunks of 1000 bytes, the bytes from
    /// `hole` on unreadable (a read of them copies what comes before it and
    /// fails, as the kernel's does): whether the memory changed (any run),
    /// and the bytes read.
    fn changed(last: &mut Last, memory: &[u8], hole: usize) -> (Option<bool>, usize) {
        let read_bytes = std::cell::Cell::new(0);
        let answer = read_changed(last, memory.len(), &mut [0u8; 1000], |at, to| {
            let n = hole.saturating_sub(at).min(to.len());
            to[..n].copy_from_slice(&memory[at..at + n]);
            read_bytes.set(read_bytes.get() + n);
            n == to.len()
        });
        (answer.map(|runs| !runs.is_empty()), read_bytes.get())
    }

    #[test]
    fn untracked_memory_reads_as_changed_once_per_change() {
        let mut last = Last::default();
        let mut memory: Vec<u8> = (0..4500).map(|i| i as u8).collect();
        let all = usize::MAX;
        assert_eq!(
            changed(&mut last, &memory, all),
            (Some(true), 4500),
            "never detiled"
        );
        assert_eq!(last.read, memory);
        // Read once either way, whether or not it changed and wherever: first
        // chunk, last byte of one, first of the next, middle, tail.
        assert_eq!(changed(&mut last, &memory, all), (Some(false), 4500));
        for at in [0, 999, 1000, 2500, 4499] {
            memory[at] ^= 0xff;
            assert_eq!(
                changed(&mut last, &memory, all),
                (Some(true), 4500),
                "at {at}"
            );
            assert_eq!(last.read, memory);
            assert_eq!(changed(&mut last, &memory, all), (Some(false), 4500));
        }
    }

    /// A large memory compared on the workers a part each answers as one
    /// thread does: the same runs, the same bytes kept, and on a page that
    /// is not readable the same verdict on whether `last.read` stays valid.
    #[test]
    fn parts_on_the_workers_answer_as_one_thread_does() {
        let Some(pool) = workers() else {
            return;
        };
        let size = 3 * COMPARE_PART + 12_345;
        let memory: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let read_of = |memory: &[u8], hole: usize| {
            let memory = memory.to_vec();
            move |at: usize, to: &mut [u8]| {
                let n = hole.saturating_sub(at).min(to.len());
                to[..n].copy_from_slice(&memory[at..at + n]);
                n == to.len()
            }
        };
        let fresh = || Last {
            read: memory.clone(),
            valid: true,
            ..Last::default()
        };
        // Changes in the first byte, across a chunk and a part boundary,
        // in the middle of a part, and in the tail.
        let mut changed = memory.clone();
        for at in [
            0,
            COMPARE_CHUNK - 1,
            COMPARE_PART - 2,
            COMPARE_PART + 1,
            2 * COMPARE_PART + 77_777,
            size - 1,
        ] {
            changed[at] ^= 0x5a;
        }
        for (now, hole) in [
            (&memory, usize::MAX),
            (&changed, usize::MAX),
            (&changed, 2 * COMPARE_PART + 5),
            (&memory, COMPARE_PART + 5),
        ] {
            let mut one = fresh();
            let mut scratch = vec![0; COMPARE_CHUNK];
            let expected = read_changed(&mut one, size, &mut scratch, read_of(now, hole));
            let lock = Mutex::new(fresh());
            let guard = lock.lock().unwrap();
            let (guard, answer) =
                read_changed_in_parts(&lock, guard, size, pool, read_of(now, hole));
            assert_eq!(answer, expected, "hole at {hole}");
            assert_eq!(guard.valid, one.valid, "hole at {hole}");
            assert!(!guard.comparing);
            if hole == usize::MAX {
                assert_eq!(guard.read, *now);
            }
        }
    }

    mod host_owned_snapshot;

    /// While a refresh compares a texture's memory on the workers, another
    /// refresh of it finds `comparing` set (with the lock let go) and leaves
    /// the texture to it.
    #[test]
    fn a_refresh_meanwhile_sees_the_texture_being_compared() {
        let Some(pool) = workers() else {
            return;
        };
        let size = COMPARE_PART + 1;
        let lock = Mutex::new(Last {
            read: vec![0; size],
            valid: true,
            ..Last::default()
        });
        let seen = std::sync::atomic::AtomicBool::new(false);
        let guard = lock.lock().unwrap();
        let read = |_, to: &mut [u8]| {
            // The other part may hold it a moment; the refresh's own hold
            // would last until the parts are done.
            let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
            let last = loop {
                if let Ok(last) = lock.try_lock() {
                    break last;
                }
                let now = std::time::Instant::now();
                assert!(now < until, "let go while the parts run");
                std::thread::yield_now();
            };
            let being_compared = last.comparing && last.read.is_empty();
            seen.store(being_compared, std::sync::atomic::Ordering::Relaxed);
            to.fill(0);
            true
        };
        let (guard, answer) = read_changed_in_parts(&lock, guard, size, pool, read);
        assert!(seen.into_inner());
        assert_eq!(answer, Some(Vec::new()));
        assert_eq!(guard.read.len(), size);
        assert!(!guard.comparing);
    }

    #[test]
    fn untracked_memory_reports_the_runs_that_changed() {
        fn read(last: &mut Last, memory: &[u8]) -> Vec<(usize, usize)> {
            let mut scratch = [0u8; 1000];
            read_changed(last, memory.len(), &mut scratch, |at, to| {
                to.copy_from_slice(&memory[at..at + to.len()]);
                true
            })
            .unwrap()
        }
        let mut last = Last::default();
        let mut memory = vec![0u8; 4500];
        // Memory not read whole yet: everything counts as changed, once.
        assert_eq!(read(&mut last, &memory), vec![(0, 4500)]);
        assert_eq!(read(&mut last, &memory), Vec::<(usize, usize)>::new());
        // A run of two bytes, and a lone one at the end of the memory.
        memory[1] = 1;
        memory[2] = 2;
        memory[4499] = 3;
        assert_eq!(read(&mut last, &memory), vec![(1, 2), (4499, 1)]);
        assert_eq!(last.read, memory);
        // A run stops at the scratch's edge; the intersection does not
        // need runs maximal.
        memory[999] = 9;
        memory[1000] = 10;
        assert_eq!(read(&mut last, &memory), vec![(999, 1), (1000, 1)]);
        assert_eq!(last.read, memory);
        // Only the runs' bytes are kept from the read; the rest keep theirs.
        assert_eq!(read(&mut last, &memory), Vec::<(usize, usize)>::new());
    }

    #[test]
    fn changed_runs_touch_only_the_subresources_they_overlap() {
        let runs = [(10usize, 5usize), (100, 1)];
        assert!(touches(&runs, 0, 16));
        assert!(touches(&runs, 14, 20));
        assert!(!touches(&runs, 15, 20));
        assert!(touches(&runs, 0, 200));
        assert!(!touches(&runs, 101, 500));
        assert!(!touches(&runs, 99, 100));
        assert!(!touches(&[], 0, 500));
    }

    #[test]
    fn a_page_that_cannot_be_read_keeps_the_last_bytes_unless_it_overwrote_them() {
        let mut last = Last::default();
        let mut memory = vec![7u8; 4500];
        // Never read: nothing to keep, and nothing detiled.
        assert_eq!(changed(&mut last, &memory, 3000).0, None);
        assert!(!last.valid);
        assert_eq!(changed(&mut last, &memory, 4500).0, Some(true));
        // Unchanged up to the page: what was detiled is still there.
        assert_eq!(changed(&mut last, &memory, 3000).0, None);
        assert!(last.valid);
        assert_eq!(last.read, memory);
        // Changed before the page: `last.read` is half new, and not trusted.
        memory[10] = 8;
        assert_eq!(changed(&mut last, &memory, 3000).0, None);
        assert!(!last.valid);
        // Readable again, the memory as it was then: detiled whatever the
        // bytes of `last.read` say, and once.
        assert_eq!(changed(&mut last, &memory, 4500), (Some(true), 4500));
        assert_eq!(last.read, memory);
        assert_eq!(changed(&mut last, &memory, 4500).0, Some(false));
    }

    #[test]
    fn kernel_reads_refuse_the_pages_committed_refuses() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        const PAGE: usize = 4096;
        // SAFETY: reserving and committing three private pages for the test,
        // freed below.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                3 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!base.is_null());
        // SAFETY: the three pages are ours.
        unsafe { base.write_bytes(7, 3 * PAGE) };
        let protect = |protection| {
            let mut old = 0;
            // SAFETY: the middle page of the allocation above.
            let done = unsafe { VirtualProtect(base.add(PAGE).cast(), PAGE, protection, &mut old) };
            assert_ne!(done, 0);
        };
        let read = |at, to: &mut [u8]| crate::host::read_into(base.wrapping_add(at), to);
        let mut last = Last::default();
        let mut scratch = [0u8; PAGE];
        protect(PAGE_NOACCESS);
        assert!(!committed(base, 3 * PAGE));
        assert_eq!(read_changed(&mut last, 3 * PAGE, &mut scratch, read), None);
        protect(PAGE_READWRITE);
        assert!(committed(base, 3 * PAGE));
        assert_eq!(
            read_changed(&mut last, 3 * PAGE, &mut scratch, read),
            Some(vec![(0, 3 * PAGE)])
        );
        assert_eq!(
            read_changed(&mut last, 3 * PAGE, &mut scratch, read),
            Some(Vec::new())
        );
        // Out of reach again: unchanged as far as can be told.
        protect(PAGE_NOACCESS);
        assert_eq!(read_changed(&mut last, 3 * PAGE, &mut scratch, read), None);
        assert!(last.valid);
        // SAFETY: freeing the allocation above.
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn committed_rejects_overflow_and_noaccess_pages() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };
        assert!(!committed(usize::MAX as *const u8, 16));
        // SAFETY: reserving and committing one private page for the test, freed below.
        let noaccess = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_NOACCESS,
            )
        };
        assert!(!noaccess.is_null());
        assert!(!committed(noaccess.cast::<u8>(), 4096));
        // SAFETY: freeing the allocation above.
        unsafe { VirtualFree(noaccess, 0, MEM_RELEASE) };

        // Negative control: a readable committed page still passes.
        // SAFETY: reserving and committing one private page for the test, freed below.
        let rw = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4096,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!rw.is_null());
        assert!(committed(rw.cast::<u8>(), 4096));
        // SAFETY: freeing the allocation above.
        unsafe { VirtualFree(rw, 0, MEM_RELEASE) };
    }

    #[test]
    fn once_per_frame_skips_repeat_checks_only_after_first_upload() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
        let uploaded = AtomicBool::new(false);
        let checked = AtomicU64::new(u64::MAX);
        // Before the first real upload, every submission checks.
        assert!(!skip_same_frame(&uploaded, &checked, 10));
        assert!(!skip_same_frame(&uploaded, &checked, 10));
        // After the first real upload, check once on frame 10, skip repeats,
        // and check again once frame advances to 11.
        uploaded.store(true, Relaxed);
        assert!(!skip_same_frame(&uploaded, &checked, 10));
        assert!(skip_same_frame(&uploaded, &checked, 10));
        assert!(skip_same_frame(&uploaded, &checked, 10));
        assert!(!skip_same_frame(&uploaded, &checked, 11));
        assert!(skip_same_frame(&uploaded, &checked, 11));
    }

    #[test]
    fn coalesced_texture_reads_preserve_gaps_and_unmapped_pages() {
        let page = crate::watch::PAGE;
        let base = 64 * page;
        let unmapped = std::collections::BTreeSet::from([base / page + 1]);
        let spans = [
            (page - 16, page + 16),
            (2 * page, 2 * page + 8),
            (page - 32, page - 16),
            (page + 16, 2 * page + 16),
            (2 * page + 64, 2 * page + 80),
            (page - 32, page - 16),
            (page / 2, page / 2),
        ];
        let backing: Vec<u8> = (0..3 * page).map(|i| (i % 251 + 1) as u8).collect();
        let read = |coalesce| {
            let mut out = vec![0xee; backing.len()];
            let mut calls = Vec::new();
            let bytes =
                read_tracked_spans(&mut out, base, spans, &unmapped, coalesce, |off, dst| {
                    calls.push((off, dst.len()));
                    dst.copy_from_slice(&backing[off..off + dst.len()]);
                });
            (out, calls, bytes)
        };
        let (separate, separate_calls, separate_bytes) = read(false);
        let (merged, merged_calls, merged_bytes) = read(true);
        assert_eq!(merged, separate);
        assert_eq!(separate_calls.len(), 5);
        assert_eq!(
            merged_calls,
            [(page - 32, 32), (2 * page, 16), (2 * page + 64, 16)]
        );
        assert_eq!(separate_bytes, (72, page));
        assert_eq!(merged_bytes, (64, page));
        assert!(merged[page..2 * page].iter().all(|&b| b == 0));
        assert!(
            merged[2 * page + 16..2 * page + 64]
                .iter()
                .all(|&b| b == 0xee)
        );
    }

    #[test]
    fn read_span_skipping_unmapped_splits_mapped_and_unmapped_pages() {
        let page = crate::watch::PAGE;
        let base = 100 * page;
        let backing: Vec<u8> = (0..4 * page).map(|i| ((i % 251) + 1) as u8).collect();
        let mut unmapped = std::collections::BTreeSet::new();

        // Empty unmapped set: single mapped read over the entire span.
        let mut out = vec![0xee; 4 * page];
        let mut calls = Vec::new();
        let (mapped, zeroed) = read_span_skipping_unmapped(
            &mut out,
            base,
            1000,
            3 * page + 500,
            &unmapped,
            |off, dst| {
                calls.push((off, dst.len()));
                dst.copy_from_slice(&backing[off..off + dst.len()]);
            },
        );
        assert_eq!((mapped, zeroed), (3 * page - 500, 0));
        assert_eq!(calls, vec![(1000, 3 * page - 500)]);
        assert_eq!(&out[1000..3 * page + 500], &backing[1000..3 * page + 500]);

        // Unmapped hole in page 101 and page 103: unaligned start in 100, end in 103.
        unmapped.insert(101);
        unmapped.insert(103);
        out.fill(0xee);
        calls.clear();
        let (mapped, zeroed) = read_span_skipping_unmapped(
            &mut out,
            base,
            1000,
            3 * page + 500,
            &unmapped,
            |off, dst| {
                calls.push((off, dst.len()));
                dst.copy_from_slice(&backing[off..off + dst.len()]);
            },
        );
        assert_eq!(calls, vec![(1000, page - 1000), (2 * page, page)]);
        assert_eq!(mapped, (page - 1000) + page);
        assert_eq!(zeroed, page + 500);
        assert_eq!(&out[1000..page], &backing[1000..page]);
        assert!(out[page..2 * page].iter().all(|&b| b == 0));
        assert_eq!(&out[2 * page..3 * page], &backing[2 * page..3 * page]);
        assert!(out[3 * page..3 * page + 500].iter().all(|&b| b == 0));

        // All pages in span unmapped: zero mapped reads.
        unmapped.insert(100);
        unmapped.insert(102);
        out.fill(0xee);
        calls.clear();
        let (mapped, zeroed) = read_span_skipping_unmapped(
            &mut out,
            base,
            1000,
            3 * page + 500,
            &unmapped,
            |off, dst| {
                calls.push((off, dst.len()));
                dst.copy_from_slice(&backing[off..off + dst.len()]);
            },
        );
        assert_eq!((mapped, zeroed), (0, 3 * page - 500));
        assert!(calls.is_empty());
        assert!(out[1000..3 * page + 500].iter().all(|&b| b == 0));

        // An unaligned texture starts in a hole. Holes outside the
        // requested pages must not affect the read or the all-zero test.
        let start = base + page / 2;
        let end = 3 * page + 500;
        let unmapped = [99, 100, 102, 103, 105].into_iter().collect();
        assert!(all_pages_unmapped(
            &unmapped,
            base + 2 * page + 1,
            base + 4 * page
        ));
        assert!(!all_pages_unmapped(&unmapped, start + 1000, start + end));
        out.fill(0xee);
        let (mapped, zeroed) =
            read_span_skipping_unmapped(&mut out, start, 1000, end, &unmapped, |off, dst| {
                calls.push((off, dst.len()));
                dst.copy_from_slice(&backing[off..off + dst.len()]);
            });
        let (first, last) = (page / 2, 3 * page / 2);
        assert_eq!(calls, [(first, page)]);
        assert_eq!((mapped, zeroed), (page, end - 1000 - page));
        assert!(out[..1000].iter().all(|&b| b == 0xee));
        assert!(out[1000..first].iter().all(|&b| b == 0));
        assert_eq!(&out[first..last], &backing[first..last]);
        assert!(out[last..end].iter().all(|&b| b == 0));
        assert!(out[end..].iter().all(|&b| b == 0xee));
    }

    /// A reservation split into single-page placeholders backed by one section,
    /// mirroring `xmem`'s physical-page views so `Staging::refresh_now` can be
    /// tested directly against mapped and unmapped 64 KiB pages.
    struct PlaceholderPages {
        base: usize,
        pages: usize,
        section: windows_sys::Win32::Foundation::HANDLE,
        mapped: Vec<bool>,
    }

    impl PlaceholderPages {
        fn new(pages: usize) -> Self {
            use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
            use windows_sys::Win32::System::Memory::{
                CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE,
                MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT, VirtualAlloc2,
                VirtualFree,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            let total = pages * page;
            // SAFETY: reserves a fresh placeholder region for this test.
            let base = unsafe {
                VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null(),
                    total,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                )
            } as usize;
            assert!(base != 0 && base.is_multiple_of(page));
            for k in 0..pages.saturating_sub(1) {
                // SAFETY: splits each 64 KiB page off the placeholder.
                let ok = unsafe {
                    VirtualFree(
                        (base + k * page) as *mut _,
                        page,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    )
                };
                assert_ne!(ok, 0);
            }
            // SAFETY: creates a private pagefile-backed section for this test.
            let section = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE | SEC_COMMIT,
                    (total as u64 >> 32) as u32,
                    total as u32,
                    std::ptr::null(),
                )
            };
            assert!(!section.is_null());
            // An earlier test's copies and guards over this reused address are not ours.
            crate::shadow::drop_copies_over_for_test(base, base + total);
            crate::watch::forget_stale_pages_for_test(base / page, (base + total).div_ceil(page));
            Self {
                base,
                pages,
                section,
                mapped: vec![false; pages],
            }
        }

        fn map(&mut self, index: usize, fill: u8) {
            use windows_sys::Win32::System::Memory::{
                MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_READWRITE,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            let at = self.base + index * page;
            assert!(!self.mapped[index]);
            // SAFETY: replaces the `index`-th single-page placeholder with the
            // matching slice of `self.section`.
            let view = unsafe {
                MapViewOfFile3(
                    self.section,
                    GetCurrentProcess(),
                    at as *const _,
                    (index * page) as u64,
                    page,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, at);
            // SAFETY: freshly mapped writable 64 KiB page.
            unsafe { (at as *mut u8).write_bytes(fill, page) };
            self.mapped[index] = true;
            crate::watch::title_memory_remapped(at, page);
        }

        fn unmap(&mut self, index: usize) {
            use windows_sys::Win32::System::Memory::{
                MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile2,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            let at = self.base + index * page;
            assert!(self.mapped[index]);
            crate::watch::title_memory_remapped(at, page);
            // SAFETY: unmaps our view back to a single-page placeholder.
            let ok = unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: at as *mut _,
                    },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            };
            assert_ne!(ok, 0);
            self.mapped[index] = false;
        }
    }

    impl Drop for PlaceholderPages {
        fn drop(&mut self) {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Memory::{
                MEM_RELEASE, MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile2, VirtualFree,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            for index in 0..self.pages {
                let at = self.base + index * page;
                if self.mapped[index] {
                    // SAFETY: releases our mapped view without preserving it.
                    unsafe {
                        UnmapViewOfFile2(
                            GetCurrentProcess(),
                            MEMORY_MAPPED_VIEW_ADDRESS {
                                Value: at as *mut _,
                            },
                            0,
                        );
                    }
                } else {
                    // SAFETY: releases our split single-page placeholder.
                    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
                }
            }
            // SAFETY: closes our section handle.
            unsafe { CloseHandle(self.section) };
        }
    }

    fn linear_rgba8_staging(
        address: usize,
        width: u32,
        height: u32,
        slices: u32,
    ) -> Option<(This, Arc<Staging>)> {
        linear_staging(address, width, height, slices, 28)
    }

    fn linear_staging(
        address: usize,
        width: u32,
        height: u32,
        slices: u32,
        format: u32,
    ) -> Option<(This, Arc<Staging>)> {
        linear_staging_dimension(address, 3, width, height, slices, format)
    }

    /// [`linear_staging`] of a texture of resource dimension `dimension` (the
    /// D3D12 value: 2 one-dimensional, 3 two-dimensional, 4 three-dimensional;
    /// `slices` are the array size or the depth).
    pub(crate) fn linear_staging_dimension(
        address: usize,
        dimension: u32,
        width: u32,
        height: u32,
        slices: u32,
        format: u32,
    ) -> Option<(This, Arc<Staging>)> {
        let _host = host()?;
        let words: [u32; 14] = [
            dimension,
            0,
            0,
            0,
            width,
            0,
            height,
            slices | (1 << 16),
            format,
            1,
            0,
            0x100, // linear
            0,
            0,
        ];
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out = std::ptr::null();
        let hr = crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(hr, 0);
        let tex = crate::resource::host_resource(out).expect("host texture created");
        let s = staging(out, &tex).expect("staging created");
        Some((out, s))
    }

    pub(crate) fn release_staging(object: This, s: Arc<Staging>) {
        if let Some(copy) = crate::resource::host_copy(object) {
            copy.staging
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            crate::resource::GIVE_UPS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        }
        drop(s);
    }

    fn staging_byte(upload: &Upload, staging: &Staging, sub: usize, offset: usize) -> u8 {
        let (buffer, at, subresources) = upload;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: persistently mappable upload buffer owned by `upload`.
        unsafe {
            buffer
                .Map(0, None, Some(&mut ptr))
                .expect("map upload buffer")
        };
        let place = staging.placement(subresources);
        let byte_off = match place.band() {
            Some(band) => {
                let first = band.top / staging.layout.desc.block.max(1);
                let first = first as usize * band.footprint.Footprint.RowPitch as usize;
                *at as usize
                    + offset
                        .checked_sub(first)
                        .expect("row is in the packed band")
            }
            None => {
                let k = subresources
                    .iter()
                    .position(|s| s.0 as usize == sub)
                    .expect("the subresource was uploaded");
                (*at + place.footprint(staging, k, sub).Offset) as usize + offset
            }
        };
        // SAFETY: `byte_off` is inside the mapped staging buffer.
        let value = unsafe { ptr.cast::<u8>().add(byte_off).read() };
        // SAFETY: pairs with `Map` above.
        unsafe { buffer.Unmap(0, None) };
        value
    }

    /// Tracked refreshes split mapped and unmapped pages via `take_split`:
    /// unmapped subresources initialize to zeros with zero `copy_mapped`
    /// fallbacks, repeat unmaps of already-zero subresources skip detiling,
    /// unmapping a previously non-zero subresource zeroes it once, and
    /// remapping a subresource reads and uploads the new bytes.
    #[test]
    fn tracked_refresh_skips_fallbacks_and_redundant_zero_uploads() {
        let page = crate::watch::PAGE;
        let mut mem = PlaceholderPages::new(2);
        mem.map(0, 0x42);
        let Some((obj, s)) = linear_rgba8_staging(mem.base, 128, 128, 2) else {
            return; // no host GPU here
        };
        assert!(s.tracked.is_some(), "placeholder views must be tracked");
        assert_eq!(s.spans, vec![(0, page), (page, 2 * page)]);

        // First refresh: slice 0 is mapped (0x42), slice 1 is unmapped (zeros).
        let fb0 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(
            crate::host::copy_mapped_fallbacks(),
            fb0,
            "no copy_mapped fallback on unmapped slice"
        );
        assert_eq!(bytes, page, "only mapped slice read via copy_mapped");
        let upload = upload.expect("first upload initializes both slices");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x42);
        assert_eq!(staging_byte(&upload, &s, 1, 0), 0x00);

        // Redundant remap notification on still-unmapped slice 1: skipped completely.
        crate::watch::title_memory_remapped(mem.base + page, page);
        let fb1 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb1);
        assert_eq!(bytes, 0);
        assert!(
            upload.is_none(),
            "already-zero unmapped slice must not re-upload"
        );

        // Unmap previously non-zero slice 0: must upload zeros once without fallback.
        mem.unmap(0);
        let fb2 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb2);
        assert_eq!(
            bytes, 0,
            "unmapped slice zeroed directly without copy_mapped"
        );
        let upload = upload.expect("unmapping non-zero slice must clear host texture");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x00);

        // A second remap notification on now-zero slice 0 is skipped.
        crate::watch::title_memory_remapped(mem.base, page);
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(bytes, 0);
        assert!(upload.is_none());

        // Map slice 1 with non-zero bytes: reads and uploads slice 1 cleanly.
        mem.map(1, 0x99);
        let fb3 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb3);
        assert_eq!(bytes, page);
        let upload = upload.expect("newly mapped slice must upload");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![1]);
        assert_eq!(staging_byte(&upload, &s, 1, 0), 0x99);

        release_staging(obj, s);
    }

    /// A single subresource spanning a mapped prefix and an unmapped tail reads
    /// only the mapped prefix and zeroes the tail with zero fallbacks—both on
    /// first refresh and on later writes to the prefix while the tail remains
    /// unmapped—then reads both pages once the tail is mapped.
    #[test]
    fn tracked_refresh_partial_subresource_reads_mapped_prefix_and_zeroes_tail() {
        let page = crate::watch::PAGE;
        let mut mem = PlaceholderPages::new(2);
        mem.map(0, 0x33);
        let Some((obj, s)) = linear_rgba8_staging(mem.base, 128, 256, 1) else {
            return; // no host GPU here
        };
        assert!(s.tracked.is_some());
        assert_eq!(s.spans, vec![(0, 2 * page)]);

        // First refresh: page 0 mapped (0x33), page 1 unmapped (zeros).
        let fb0 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb0);
        assert_eq!(bytes, page);
        let upload = upload.expect("initial partial upload");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x33);
        assert_eq!(staging_byte(&upload, &s, 0, page), 0x00);

        // Mutate mapped page 0 while page 1 is still unmapped: `last.unmapped`
        // remembers page 1 so `copy_mapped` still avoids any fallback.
        // SAFETY: page 0 is mapped and writable (write fault opens guard).
        unsafe { (mem.base as *mut u8).write_bytes(0x55, page) };
        let fb1 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb1);
        assert_eq!(bytes, page);
        let upload = upload.expect("prefix write re-uploads subresource");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x55);
        // (Page 1's rows are not detiled: the host texture keeps its zeros.)

        // Map page 1 with 0x77: only the rows in page 1 are read and uploaded
        // (page 0's rows keep what the host texture holds).
        mem.map(1, 0x77);
        let fb2 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb2);
        assert_eq!(bytes, page);
        let upload = upload.expect("mapping tail re-uploads subresource");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, page), 0x77);

        release_staging(obj, s);
    }

    /// Where the first refresh of a fresh tracked texture goes (a streamed
    /// texture made, or made again after eviction): run by name under Wine,
    /// `--ignored --nocapture`.
    #[test]
    #[ignore = "a measurement: run by name"]
    fn probe_first_refresh_phases() {
        let Some(_host) = host() else {
            return;
        };
        let page = crate::watch::PAGE;
        let n = 16;
        let pages = 64; // 2048x2048 BC7, one mip: 4 MiB
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
        let (mut make, mut stage, mut first, mut fill, mut again) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut kept = None;
        for k in 0..n {
            let address = crate::watch::tests::pool(pages);
            // SAFETY: our pool.
            unsafe { (address as *mut u8).write_bytes(k as u8 + 1, pages * page) };
            // 2048 wide, a height no other texture has, BC7, SW_64KB_S.
            let height = 2048 - 4 * k as u32;
            let words: [u32; 14] = [
                3,
                0,
                0,
                0,
                2048,
                0,
                height,
                1 | (1 << 16),
                98,
                1,
                0,
                0x109,
                0,
                0,
            ];
            let t = std::time::Instant::now();
            let mut out = std::ptr::null();
            let hr = crate::resource::create_at_address(
                std::ptr::null(),
                address as u64,
                words.as_ptr().cast(),
                0,
                std::ptr::null(),
                &iid,
                &mut out,
            );
            assert_eq!(hr, 0);
            let tex = crate::resource::host_resource(out).expect("host texture");
            make += ms(t);
            let t = std::time::Instant::now();
            let s = staging(out, &tex).expect("staging");
            stage += ms(t);
            kept = Some(s.layout.clone());
            let t = std::time::Instant::now();
            let (_, up) = s.refresh_now(Staging::detile);
            assert!(up.is_some());
            first += ms(t);
            let t = std::time::Instant::now();
            for p in 0..pages {
                // SAFETY: our pool.
                unsafe { ((address + p * page) as *mut u8).write(0x40) };
            }
            fill += ms(t);
            let t = std::time::Instant::now();
            let _ = s.refresh_now(Staging::detile);
            again += ms(t);
            recycle();
        }
        // The parts on a pool of the same size, without a texture.
        let (mut track, mut take, mut read, mut detile) = (0.0, 0.0, 0.0, 0.0);
        let layout = kept.expect("a layout");
        let mut buf = vec![0u8; pages * page];
        let mut lin = vec![0u8; pages * page];
        for _ in 0..n {
            let address = crate::watch::tests::pool(pages);
            let t = std::time::Instant::now();
            let tr = crate::watch::track(address, pages * page, true).expect("tracked");
            track += ms(t);
            let t = std::time::Instant::now();
            let _ = tr.take_split(address, address + pages * page);
            take += ms(t);
            let t = std::time::Instant::now();
            crate::host::copy_mapped(buf.as_mut_ptr(), address as *const u8, pages * page, false);
            read += ms(t);
            {
                let t = std::time::Instant::now();
                let _ = layout.detile(&buf, 0, 0, &mut lin, 512 * 16, pages * page);
                detile += ms(t);
            }
            std::mem::forget(tr);
        }
        let n = n as f64;
        eprintln!(
            "per 4 MiB texture, ms: make {:.2}, staging {:.2}, first refresh {:.2}, \
             fill every page {:.2}, refresh after {:.2}; parts: track {:.2}, take_split {:.2}, \
             kernel read {:.2}, detile {:.2}",
            make / n,
            stage / n,
            first / n,
            fill / n,
            again / n,
            track / n,
            take / n,
            read / n,
            detile / n
        );
    }

    /// Shared byte spans hash and scan once per unique range across both
    /// consecutive packed tail mips and non-adjacent repeated spans.
    #[test]
    fn span_classifier_and_seen_deduplicate_shared_spans() {
        let unmapped = std::collections::BTreeSet::new();
        let data = vec![0x5a_u8; 4096];

        let mut seen = SpanSeen::new();
        assert!(seen.insert((0, 2048)));
        assert!(!seen.insert((0, 2048)));
        assert!(seen.insert((2048, 4096)));
        assert!(!seen.insert((0, 2048)));

        let before = SPAN_HASHES.with(std::cell::Cell::get);
        let mut classifier = SpanClassifier::new();
        let a0 = classifier.classify(0, &data, &unmapped, (0, 2048));
        let a1 = classifier.classify(0, &data, &unmapped, (0, 2048));
        let b0 = classifier.classify(0, &data, &unmapped, (2048, 4096));
        let a2 = classifier.classify(0, &data, &unmapped, (0, 2048));
        let after = SPAN_HASHES.with(std::cell::Cell::get);
        assert_eq!(a0, a1);
        assert_eq!(a0, a2);
        assert_ne!(a0, TrackedSubresource::AllZero);
        assert_eq!(a0, b0);
        assert_eq!(
            after - before,
            2,
            "two unique non-zero spans hash exactly twice"
        );
    }

    /// Mips sharing one memory span in a tracked texture are hashed once on
    /// sync refresh and once on worker refresh instead of once per subresource.
    #[test]
    fn tracked_refresh_hashes_shared_span_mips_once() {
        let Some(_host) = host() else {
            return; // no host GPU here
        };
        let mut mem = PlaceholderPages::new(2);
        mem.map(0, 0x77);
        mem.map(1, 0x77);
        let words: [u32; 14] = [
            3,
            0,
            0,
            0,
            16,
            0,
            16,
            1 | (4 << 16), // 4 tiled mips packed into one 64 KiB block
            28,
            1,
            0,
            0, // tiled
            0,
            0,
        ];
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out = std::ptr::null();
        let address = (mem.base + 4096) as u64;
        let hr = crate::resource::create_at_address(
            std::ptr::null(),
            address,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(hr, 0);
        let tex = crate::resource::host_resource(out).expect("host texture");
        let s = staging(out, &tex).expect("staging");
        assert_eq!(s.footprints.len(), 4);
        assert!(
            s.spans.windows(2).all(|w| w[0] == w[1]),
            "expected shared span across tiled tail mips, got {:?}",
            s.spans
        );

        let before_sync = SPAN_HASHES.with(std::cell::Cell::get);
        let (_, upload) = s.refresh_now(Staging::detile);
        let after_sync = SPAN_HASHES.with(std::cell::Cell::get);
        let upload = upload.expect("initial mipped upload");
        assert_eq!(
            upload.2.iter().map(|u| u.0).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            after_sync - before_sync,
            1,
            "all 4 shared-span mips should hash once during sync refresh"
        );

        let (_, second) = s.refresh_now(Staging::detile);
        assert!(second.is_none());

        // Worker path on shared-span subresources hashes once as well.
        mem.unmap(0);
        mem.unmap(1);
        mem.map(0, 0x88);
        mem.map(1, 0x88);
        let mut kept_uploads = Vec::new();
        let before_worker = SPAN_HASHES.with(std::cell::Cell::get);
        let worker_up = match s.refresh_for_worker(&mut |bytes| {
            let host = host()?;
            let (buf, ptr) = host.upload_buffer(bytes)?;
            kept_uploads.push(buf.clone());
            Some((buf, 0, ptr))
        }) {
            WorkerRefresh::Uploaded(up) => up,
            WorkerRefresh::Unchanged | WorkerRefresh::Unreadable => {
                panic!("worker refresh should upload updated shared-span mips")
            }
        };
        let after_worker = SPAN_HASHES.with(std::cell::Cell::get);
        assert_eq!(
            worker_up.2.iter().map(|u| u.0).collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            after_worker - before_worker,
            1,
            "all 4 shared-span mips should hash once during worker refresh"
        );

        release_staging(out, s);
    }

    mod mip_padding;

    /// What `check_committed` tells apart: a private reservation (the one
    /// kind the negative lookups may keep), committed memory without access
    /// and free memory (never kept), readable committed memory, and an
    /// overflowing range.
    #[test]
    fn check_committed_tells_reserved_no_access_free_and_committed_apart() {
        use super::{CommittedCheck, check_committed, committed};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };
        assert_eq!(
            check_committed(usize::MAX as *const u8, 16),
            CommittedCheck::Invalid
        );
        // SAFETY: fresh allocations of ours, released at the end.
        unsafe {
            let reserved = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_READWRITE);
            let no_access = VirtualAlloc(
                std::ptr::null(),
                1 << 16,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_NOACCESS,
            );
            let rw = VirtualAlloc(
                std::ptr::null(),
                1 << 16,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            );
            assert!(!reserved.is_null() && !no_access.is_null() && !rw.is_null());
            match check_committed(reserved.cast::<u8>().add(0x40), 1) {
                CommittedCheck::Uncommitted {
                    start,
                    end,
                    cacheable,
                } => {
                    assert!(cacheable, "a private reservation may be kept");
                    assert!(start <= reserved as u64 && end >= reserved as u64 + (1 << 16));
                }
                other => panic!("{other:?}"),
            }
            assert!(matches!(
                check_committed(no_access.cast(), 1),
                CommittedCheck::Uncommitted {
                    cacheable: false,
                    ..
                }
            ));
            assert_eq!(check_committed(rw.cast(), 4096), CommittedCheck::Committed);
            assert!(committed(rw.cast(), 4096) && !committed(reserved.cast(), 1));
            VirtualFree(no_access, 0, MEM_RELEASE);
            // Free memory now: never kept.
            assert!(!matches!(
                check_committed(no_access.cast(), 1),
                CommittedCheck::Uncommitted {
                    cacheable: true,
                    ..
                }
            ));
            VirtualFree(reserved, 0, MEM_RELEASE);
            VirtualFree(rw, 0, MEM_RELEASE);
        }
    }
}
