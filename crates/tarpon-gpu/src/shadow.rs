//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: read-only
//! guards and the runtime's reports), all of it where the memory is not the
//! runtime's. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! The ranges brought up to date are those draws are known to read (vertex
//! and index buffer views, constant buffers in tables, root descriptors,
//! buffer views in tables) and, for shaders that index the heap
//! themselves, every buffer range the heap's views reach
//! (`crate::bindless`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::backend::HostMemory;
use crate::host::{HostList, host};
use crate::watch::PAGE;

/// Granularity at which [`Shadow`] tracks the last title-memory bytes copied
/// into the host copy: 256 bytes (8 bytes of hash per 256 bytes = 3.125%).
const KEEP_PIECE: usize = 256;

/// Chunk size (in pieces) read per `copy_mapped` call when diffing a shadow
/// against its baseline hashes (256 pieces = 64 KiB = one console page).
const KEEP_CHUNK_PIECES: usize = PAGE / KEEP_PIECE;

fn shadow_keep_enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

#[cfg(test)]
thread_local! {
    static KEEP_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Scoped test guard to enable `TARPON_SHADOW_KEEP` on the current thread
/// without mutating process-wide environment state or racing parallel tests.
#[cfg(test)]
pub(crate) struct KeepGuard(Option<bool>);

#[cfg(test)]
impl KeepGuard {
    pub(crate) fn enable() -> Self {
        Self(KEEP_OVERRIDE.with(|c| c.replace(Some(true))))
    }
}

#[cfg(test)]
impl Drop for KeepGuard {
    fn drop(&mut self) {
        KEEP_OVERRIDE.with(|c| c.set(self.0));
    }
}

pub(crate) fn shadow_keep_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = KEEP_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| shadow_keep_enabled_value(std::env::var_os("TARPON_SHADOW_KEEP").as_deref()))
}

/// Non-zero 64-bit hash of a shadow piece (`0` means "unknown / forgotten").
/// Processes 32-byte blocks across four independent lanes for ILP.
fn piece_hash(bytes: &[u8]) -> u64 {
    const K0: u64 = 0x9e37_79b9_7f4a_7c15;
    const K1: u64 = 0xbf58_476d_1ce4_e5b9;
    const K2: u64 = 0x94d0_49bb_1331_11eb;
    const K3: u64 = 0xd6e8_feb8_6659_fd93;

    let mut a = K0 ^ (bytes.len() as u64);
    let mut b = K1;
    let mut c = K2;
    let mut d = K3;

    let (chunks, rem) = bytes.as_chunks::<32>();
    for chunk in chunks {
        let w0 = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(chunk[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(chunk[24..32].try_into().unwrap());
        a = (a ^ w0).wrapping_mul(K0).rotate_left(31);
        b = (b ^ w1).wrapping_mul(K1).rotate_left(29);
        c = (c ^ w2).wrapping_mul(K2).rotate_left(37);
        d = (d ^ w3).wrapping_mul(K3).rotate_left(41);
    }

    let (rem8, tail) = rem.as_chunks::<8>();
    for word in rem8 {
        let w = u64::from_le_bytes(*word);
        a = (a ^ w).wrapping_mul(K0).rotate_left(27);
    }
    if !tail.is_empty() {
        let mut last = 0u64;
        for (i, &byte) in tail.iter().enumerate() {
            last |= u64::from(byte) << (i * 8);
        }
        b = (b ^ last).wrapping_mul(K1).rotate_left(23);
    }

    let mut h = a ^ b.rotate_left(13) ^ c.rotate_left(29) ^ d.rotate_left(47);
    h ^= h >> 30;
    h = h.wrapping_mul(K1);
    h ^= h >> 27;
    h = h.wrapping_mul(K2);
    h ^= h >> 31;
    h | 1
}
mod negative;
mod snapshot;
#[cfg(test)]
use crate::pipeland::owners::ALL;
use crate::pipeland::owners::{Pending, owner};
use snapshot::Befores;

/// Merges GPU writes (`host` != `old`) into `title` and pulls non-GPU title
/// updates into `host`, returning the tight `[first, last)` byte span where
/// `title` changed (or `None` when `title` already had the merged bytes).
fn merge_writeback_span(title: &mut [u8], host: &mut [u8], old: &[u8]) -> Option<(usize, usize)> {
    let n = title.len().min(host.len()).min(old.len());
    let mut first = usize::MAX;
    let mut last = 0usize;
    let mut off = 0usize;
    while off + 8 <= n {
        let h = u64::from_ne_bytes(host[off..off + 8].try_into().unwrap());
        let o = u64::from_ne_bytes(old[off..off + 8].try_into().unwrap());
        if h == o {
            let t = u64::from_ne_bytes(title[off..off + 8].try_into().unwrap());
            if h != t {
                host[off..off + 8].copy_from_slice(&title[off..off + 8]);
            }
            off += 8;
            continue;
        }
        for i in off..off + 8 {
            if host[i] != old[i] {
                if title[i] != host[i] {
                    title[i] = host[i];
                    first = first.min(i);
                    last = i + 1;
                }
            } else {
                host[i] = title[i];
            }
        }
        off += 8;
    }
    for i in off..n {
        if host[i] != old[i] {
            if title[i] != host[i] {
                title[i] = host[i];
                first = first.min(i);
                last = i + 1;
            }
        } else {
            host[i] = title[i];
        }
    }
    (first < last).then_some((first, last))
}

#[cfg(test)]
fn merge_writeback(title: &mut [u8], host: &mut [u8], old: &[u8]) -> bool {
    merge_writeback_span(title, host, old).is_some()
}

/// Returns the tight `[first, last)` byte span where `a` and `b` differ.
/// Skip equal blocks before locating the first and last changed bytes.
fn diff_span(a: &[u8], b: &[u8]) -> Option<(usize, usize)> {
    const BLOCK: usize = 32;
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let prefix = a
        .as_chunks::<BLOCK>()
        .0
        .iter()
        .zip(b.as_chunks::<BLOCK>().0)
        .take_while(|(a, b)| a == b)
        .count()
        * BLOCK;
    let first = prefix
        + a[prefix..]
            .iter()
            .zip(&b[prefix..])
            .position(|(a, b)| a != b)?;
    let suffix = a[first..]
        .as_rchunks::<BLOCK>()
        .1
        .iter()
        .zip(b[first..].as_rchunks::<BLOCK>().1)
        .rev()
        .take_while(|(a, b)| a == b)
        .count()
        * BLOCK;
    let end = n - suffix;
    let last = a[first..end]
        .iter()
        .zip(&b[first..end])
        .rposition(|(a, b)| a != b)
        .expect("first changed byte is in the span");
    Some((first, first + last + 1))
}

#[test]
fn writeback_diff_spans_cross_block_boundaries() {
    let original = [0; 130];
    for len in [31, 32, 33, 63, 64, 65, 129] {
        let mut changed = original;
        changed[len] = 1;
        assert_eq!(diff_span(&original[..len], &changed), None);
        for first in [0, len / 2, len - 1] {
            changed[first] = 1;
            assert_eq!(
                diff_span(&changed, &original[..len]),
                Some((first, first + 1))
            );
            changed[len - 1] = 1;
            assert_eq!(diff_span(&original[..len], &changed), Some((first, len)));
            changed[first] = 0;
            changed[len - 1] = 0;
        }
    }
}

/// Copies coalesced changed spans `[span_from, span_to)` from `data` back into
/// title memory, holding one `watch::writing` guard per contiguous 64 KiB page run.
///
/// # Safety
/// Every `(span_from, span_to)` must lie within `[start, start + shadow_len)`,
/// and `data` must point to the live mapped host shadow starting at `start`.
unsafe fn flush_writeback_spans(start: usize, data: *const u8, writes: &[(usize, usize)]) {
    let mut idx = 0;
    while idx < writes.len() {
        let run_first_page = writes[idx].0 / PAGE;
        let mut run_last_page = writes[idx].1.div_ceil(PAGE);
        let mut end_idx = idx + 1;
        while end_idx < writes.len() && writes[end_idx].0 / PAGE <= run_last_page {
            run_last_page = run_last_page.max(writes[end_idx].1.div_ceil(PAGE));
            end_idx += 1;
        }
        let guard_from = run_first_page * PAGE;
        let guard_len = (run_last_page - run_first_page) * PAGE;
        let _own = crate::watch::own_write(crate::watch::Own::CopyBack);
        let writing = {
            let _timed = crate::back_split::time(crate::back_split::Part::Guard);
            crate::watch::writing(guard_from, guard_len)
        };
        for &(span_from, span_to) in &writes[idx..end_idx] {
            // SAFETY: caller guarantees `[span_from, span_to)` is inside the shadow.
            let src = unsafe { data.add(span_from - start) };
            let _timed = crate::back_split::time(crate::back_split::Part::Write);
            crate::back_split::count(crate::back_split::Count::WriteCalls, 1);
            crate::host::write_mapped(span_from as *mut u8, src, span_to - span_from);
        }
        {
            let _timed = crate::back_split::time(crate::back_split::Part::Guard);
            drop(writing);
        }
        idx = end_idx;
    }
}

#[test]
fn writeback_merge_matches_bytewise_oracle() {
    for len in [0, 1, 7, 8, 9, 63, 64, 65, 193, 65_536] {
        let old = vec![0x11; len];
        for stride in [1, 5, 67, len + 1] {
            let mut title = old.clone();
            let mut host = old.clone();
            for index in (0..len).step_by(3) {
                title[index] = 0x22;
            }
            for index in (0..len).step_by(stride) {
                host[index] = if index % 2 == 0 { 0x22 } else { 0x33 };
            }
            let expected: Vec<_> = host
                .iter()
                .zip(&old)
                .zip(&title)
                .map(|((&gpu, &previous), &cpu)| if gpu == previous { cpu } else { gpu })
                .collect();
            let first_diff = expected.iter().zip(&title).position(|(a, b)| a != b);
            let last_diff = expected
                .iter()
                .zip(&title)
                .rposition(|(a, b)| a != b)
                .map(|i| i + 1);
            let expected_span = first_diff.zip(last_diff);
            assert_eq!(diff_span(&expected, &title), expected_span);
            let got_span = merge_writeback_span(&mut title, &mut host, &old);
            assert_eq!(got_span, expected_span);
            assert!(!merge_writeback(&mut title, &mut host, &old));
            assert_eq!(title, expected);
            assert_eq!(host, expected);
        }
    }
}

/// A list's hold on a host copy its landing writes on the CPU
/// ([`Shadow::hold_for_landing`]): the copy and its tracker's bit, let go
/// when dropped (the list reset).
pub(crate) struct LandingHold(Arc<Shadow>, u32);

impl LandingHold {
    /// Whether it holds `copy`.
    pub(crate) fn holds(&self, copy: &Arc<Shadow>) -> bool {
        Arc::ptr_eq(&self.0, copy)
    }
}

impl Drop for LandingHold {
    fn drop(&mut self) {
        crate::watch::landing_writes(self.1, false);
    }
}

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// The pages changed since the copy took them (none: the memory is not
    /// the runtime's, copied whole each time).
    tracked: Option<crate::watch::Tracked>,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy. Each with its owner
    /// (`crate::pipeland::owners`: one unless `TARPON_PIPELAND=owners`).
    pending: Mutex<Pending>,
    /// The copy's bytes before the submission ran where its shaders write:
    /// what the GPU wrote differs. Overlapping declarations of one owner
    /// share their captured bytes; each owner has its own.
    before: Mutex<Befores>,
    /// Its first bit in the buffer views' written-pages bitmap, one per
    /// 64 KiB title page it touches (tracked memory only): writes through
    /// views of it are marked there ([`Shadow::mark_entry`]).
    marks: Option<u32>,
    /// Widened three-channel views reading this copy, refreshed when their
    /// source bytes change. The fourth component is part of the key: float
    /// views need the bits of 1.0, integer views need the integer 1.
    widened: Mutex<WidenedViews>,
    /// Serializes source mutations with widened-cache construction and refresh.
    ///
    /// Lock order, outermost first: `widened_source`, then `before` and
    /// `pending`, then `widened`. `Shadow::widened` holds `widened_source`
    /// across `upload_buffer`, which takes no lock of ours (a plain D3D12
    /// resource creation), and takes `widened` only for short lookups
    /// inside it. Every path that writes the copy's bytes (`update`,
    /// `copy_back_or_not`, `copy_back_marked`, `copy_back_page`) takes
    /// `widened_source` first and then calls `refresh_widened`, which takes
    /// only `widened`; none of them calls another that takes it again, as
    /// the mutex is not reentrant.
    widened_source: Mutex<()>,
    has_widened: AtomicBool,
    /// Where it starts in `buffer` (0 but for copies sharing a buffer), and
    /// the run of the shared buffer it holds ([`Arena`]), given back when it
    /// goes.
    base: u64,
    slice: Option<Slice>,
    /// True when the title's virtual range `[start, start + len)` is
    /// backed in place (`TitleBuffer`, zero-copy) or shares a canonical
    /// in-place buffer via physical page aliasing.
    aliased: bool,
    /// Keeps an in-place title buffer's host heap/residency alive while this
    /// shadow lives. Declared after `buffer` so `buffer` drops first.
    residency: Option<Arc<crate::host::HostResidency>>,
    /// Per-256-byte-piece 64-bit hashes of the last title-memory bytes copied
    /// into this shadow (lazy-allocated on first copy; leaf lock; unused when
    /// `aliased`). `0` marks an uncopied or invalidated piece.
    sums: Mutex<Vec<u64>>,
    has_sums: AtomicBool,
    /// The last presented frame a view or a list asked for it
    /// ([`Shadow::touch`]), for [`release_idle`], and the time then
    /// ([`NOW_MS`]), for [`release_stale`].
    used: AtomicU64,
    used_ms: AtomicU64,
    /// Its host buffer is a reserved buffer over tiles, of which the host
    /// makes no typed views ([`Shadow::set_sparse`]).
    sparse: AtomicBool,
}

/// A 16-byte-element host copy of a three-channel 32-bit buffer view. D3DMetal
/// reads R32G32B32 typed SRVs as R32G32; an R32G32B32A32 view over this copy
/// keeps the title's 12-byte stride and supplies `w` in the source format.
pub(crate) struct Widened {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    pub(crate) start: u64,
    pub(crate) len: u64,
    pub(crate) w: u32,
    source: Arc<Shadow>,
}

// SAFETY: the resource is free-threaded; `data` is a persistent mapping
// written only by the submitting thread.
unsafe impl Send for Widened {}
// SAFETY: as above.
unsafe impl Sync for Widened {}

/// Widened views by source range and fourth-component bits.
type WidenedViews = Vec<(u64, u64, u32, std::sync::Weak<Widened>)>;

/// Widened views by title range, including views whose exact shadow differs
/// from the parent shadow a raw UAV writes.
static WIDENED_RANGES: Mutex<Vec<(u64, u64, std::sync::Weak<Widened>)>> = Mutex::new(Vec::new());
/// Whether any widened view has been made. Writes are retained from the start
/// of a list, so the first view made after a write can still consume them.
pub(crate) static WIDENED_ANY: AtomicBool = AtomicBool::new(false);

fn live_widened() -> Vec<Arc<Widened>> {
    let mut ranges = WIDENED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    if ranges.len().is_power_of_two() {
        ranges.retain(|(_, _, view)| view.strong_count() > 0);
    }
    ranges
        .iter()
        .filter_map(|(_, _, view)| view.upgrade())
        .collect()
}

/// Every live widened view, for lists tracking which ones caught up with writes.
pub(crate) fn widened_all() -> Vec<Arc<Widened>> {
    live_widened()
}

/// Live widened views overlapping a title-memory range, across shadows.
pub(crate) fn widened_in(from: usize, to: usize) -> Vec<Arc<Widened>> {
    if from >= to {
        return Vec::new();
    }
    live_widened()
        .into_iter()
        .filter(|view| {
            let end = view.start.saturating_add(view.len);
            view.start < to as u64 && (from as u64) < end
        })
        .collect()
}

#[cfg(test)]
type WidenedPause = (Arc<std::sync::Barrier>, Arc<std::sync::Barrier>);
#[cfg(test)]
static WIDENED_AFTER_REFRESH: Mutex<Vec<(u64, WidenedPause)>> = Mutex::new(Vec::new());

impl Widened {
    /// The normal shadow this cache was expanded from.
    pub(crate) fn source(&self) -> Arc<Shadow> {
        self.source.clone()
    }

    /// The whole elements of this view touched by `[from, to)`, as indices
    /// into the widened buffer. Raw UAV writes can touch part of an element.
    pub(crate) fn overlap(&self, from: usize, to: usize) -> Option<(usize, usize)> {
        let start = self.start as usize;
        let end = start.saturating_add(self.len as usize);
        let from = from.max(start);
        let to = to.min(end);
        (from < to).then(|| ((from - start) / 12, (to - start).div_ceil(12)))
    }

    fn refresh(&self, shadow: &Shadow, from: usize, to: usize) {
        let start = self.start as usize;
        let end = start + self.len as usize;
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return;
        }
        let first = (from - start) / 12;
        let last = (to - start).div_ceil(12);
        // SAFETY: the source range is inside the shadow and the destination
        // has one 16-byte element for each 12 source bytes.
        unsafe {
            let source = shadow.data.add(start - shadow.start as usize);
            for i in first..last {
                let at = source.add(i * 12);
                let to = self.data.add(i * 16);
                std::ptr::copy_nonoverlapping(at, to, 12);
                to.add(12).cast::<u32>().write_volatile(self.w);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn read_host(&self, n: usize) -> Vec<u32> {
        assert!(4 * n <= (self.len / 12 * 16) as usize);
        // SAFETY: inside the mapped widened buffer; the GPU is done with it.
        unsafe { std::slice::from_raw_parts(self.data.cast::<u32>(), n).to_vec() }
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<crate::recent::Pool> = Mutex::new(crate::recent::Pool::new());

/// Prefer a warm buffer that leaves room to grow, then any that fits. The
/// pool is already sorted by capacity, and holds only emptied snapshots.
fn pooled(required: usize, preferred: usize) -> Option<Vec<u8>> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.take(preferred).or_else(|| pool.take(required))
}

/// Returns a snapshot buffer to the pool, which keeps the largest up to
/// [`POOL_BYTES`] in all: a world submission snapshots several copies, and
/// fresh buffers cost a page fault per 4 KiB touched (millions per frame).
/// What no snapshot used for a while goes at the present ([`trim_pools`]).
fn give_back(v: Vec<u8>) {
    let now = std::time::Instant::now();
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.give(v, now, POOL_BYTES);
}

/// At each present, release at most one cold buffer from the snapshot
/// pool and at most one from the exact-view arena.
pub(crate) fn trim_pools() {
    trim_pools_at(Instant::now());
}

fn trim_pools_at(now: Instant) {
    let freed = POOL.lock().unwrap_or_else(|e| e.into_inner()).trim(now);
    drop(freed);
    negative::prune_expired();

    // A recording thread may be making a D3D12 buffer under this lock.
    // A later present can retry instead of waiting for it.
    let mut arena = match ARENA.try_lock() {
        Ok(arena) => arena,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    let freed = arena.take_cold_chunk(now);
    drop(arena);
    if let Some(chunk) = freed {
        tracing::debug!(
            bytes = chunk.size,
            "released a cold exact-view arena buffer"
        );
        crate::host::release_later(Box::new(chunk.buffer));
    }
}

/// Snapshot memory kept for reuse at most.
const POOL_BYTES: usize = 512 << 20;

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// `n` dwords of the copy at title address `address` (tests).
    #[cfg(test)]
    pub(crate) fn read_host(&self, address: u64, n: usize) -> Vec<u32> {
        let at = (address - self.start) as usize;
        assert!(at + 4 * n <= self.len as usize);
        // SAFETY: inside the mapping (checked); the GPU is done with it.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast::<u32>(), n).to_vec() }
    }

    /// Writes `bytes` into the copy at title address `address`, as shaders
    /// do (tests).
    #[cfg(test)]
    pub(crate) fn write_host(&self, address: u64, bytes: &[u8]) {
        let _source = self
            .widened_source
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let at = (address - self.start) as usize;
        assert!(at + bytes.len() <= self.len as usize);
        // SAFETY: inside the mapping (checked); the GPU is done with it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(at), bytes.len()) };
        if self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(address as usize, address as usize + bytes.len());
        }
    }

    /// Up to 64 bytes of the copy at title address `address`, as floats, and
    /// which copy it is (diagnostics: what shaders see there).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn peek(&self, address: u64, len: u64) -> String {
        let at = address.saturating_sub(self.start) as usize;
        let n = (len.min(64) as usize).min((self.len as usize).saturating_sub(at)) / 4;
        // SAFETY: inside the mapping (checked); a racing GPU write only makes
        // the logged value stale.
        let v = unsafe { std::slice::from_raw_parts(self.data.add(at).cast::<f32>(), n) };
        format!("copy {:#x}+{:#x} {v:?}", self.start, self.len)
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.base
    }

    /// Where the title memory it copies starts, and its length.
    pub(crate) fn range(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The GPU address of the copy's first byte.
    pub(crate) fn rt_gpu(&self) -> u64 {
        self.gpu
    }

    /// The D3D12 buffer the copy lives in.
    pub(crate) fn rt_buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }

    /// A widened copy of `len` bytes at `address` for a three-channel
    /// 32-bit typed SRV. The source stays in its normal 12-byte layout;
    /// this copy has 16-byte elements with the requested `w` bits.
    pub(crate) fn widened(
        self: &Arc<Self>,
        address: u64,
        len: u64,
        w: u32,
    ) -> Option<Arc<Widened>> {
        if len == 0 || !len.is_multiple_of(12) {
            return None;
        }
        let _source = self
            .widened_source
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let found = || {
            self.widened
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .find(|&&(start, size, fourth, _)| start == address && size == len && fourth == w)
                .and_then(|(_, _, _, view)| view.upgrade())
        };
        if let Some(view) = found() {
            return Some(view);
        }
        let count = len / 12;
        let (buffer, data) = host()?.shared_buffer(count * 16)?;
        let widened = Arc::new(Widened {
            buffer,
            data,
            start: address,
            len,
            w,
            source: self.clone(),
        });
        widened.refresh(self, address as usize, (address + len) as usize);
        #[cfg(test)]
        if let Some((ready, resume)) = WIDENED_AFTER_REFRESH
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(start, _)| *start == self.start)
            .map(|(_, barriers)| barriers.clone())
        {
            ready.wait();
            resume.wait();
        }
        let mut views = self.widened.lock().unwrap_or_else(|e| e.into_inner());
        // Another thread may have made the same view while this one was
        // being allocated.
        if let Some(view) = views
            .iter()
            .find(|&&(start, size, fourth, _)| start == address && size == len && fourth == w)
            .and_then(|(_, _, _, view)| view.upgrade())
        {
            return Some(view);
        }
        if views.len().is_power_of_two() {
            views.retain(|(_, _, _, view)| view.strong_count() > 0);
        }
        views.push((address, len, w, Arc::downgrade(&widened)));
        self.has_widened.store(true, Ordering::Release);
        drop(views);
        let mut ranges = WIDENED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if ranges.len().is_power_of_two() {
            ranges.retain(|(_, _, view)| view.strong_count() > 0);
        }
        ranges.push((address, len, Arc::downgrade(&widened)));
        WIDENED_ANY.store(true, Ordering::Release);
        Some(widened)
    }

    /// Live `(start, len)` title-memory ranges of widened SRVs backed by this
    /// shadow, pruning expired weak references and clearing `has_widened` once
    /// none remain.
    pub(crate) fn widened_ranges(&self) -> Vec<(u64, u64)> {
        if !self.has_widened.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut views = self.widened.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        views.retain(|&(start, len, _, ref view)| {
            if view.strong_count() > 0 {
                out.push((start, len));
                true
            } else {
                false
            }
        });
        if views.is_empty() {
            self.has_widened.store(false, Ordering::Release);
        }
        out
    }

    fn live_widened(&self) -> Vec<Arc<Widened>> {
        let mut views = self.widened.lock().unwrap_or_else(|e| e.into_inner());
        let mut live = Vec::new();
        views.retain(|(_, _, _, view)| {
            if let Some(upgraded) = view.upgrade() {
                live.push(upgraded);
                true
            } else {
                false
            }
        });
        if views.is_empty() {
            self.has_widened.store(false, Ordering::Release);
        }
        live
    }

    /// The live widened views, to keep them alive (none without any).
    pub(crate) fn widened_arcs(&self) -> Vec<Arc<Widened>> {
        if !self.has_widened.load(Ordering::Acquire) {
            return Vec::new();
        }
        self.live_widened()
    }

    /// Refreshes the widened views over `[address, address + len)` from the
    /// copy (`TARPON_INPLACE_KEEP_EXACT=2`).
    pub(crate) fn refresh_widened_range(&self, address: usize, len: usize) {
        if !self.has_widened.load(Ordering::Acquire) {
            return;
        }
        let _source = self
            .widened_source
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.refresh_widened(address, address + len);
    }

    fn refresh_widened(&self, from: usize, to: usize) {
        for view in self.live_widened() {
            view.refresh(self, from, to);
        }
    }

    /// After a submission whose shaders wrote title memory at addresses they
    /// computed (`crate::memory`), somewhere in the 64 KiB page at `page`:
    /// the bytes of the page (cut to the copy) that differ from title memory
    /// go back into it, when the title has not written the page since the
    /// copy took it (then title memory is the copy as it was before the
    /// submission, and what differs is what the GPU wrote). Returns the
    /// bytes written; a page the title wrote meanwhile keeps the title's
    /// bytes (logged once).
    // shortcut: a page the copy holds only in part (at its ends) has no
    // "copied" mark and is compared without the title-write check.
    pub(crate) fn copy_back_page(&self, page: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (page.max(start), (page + PAGE).min(end));
        if from >= to {
            return 0;
        }
        if self.aliased {
            if self.has_widened.load(Ordering::Acquire) {
                let _source = self
                    .widened_source
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                self.refresh_widened(from, to);
            }
            let _own = crate::watch::own_write(crate::watch::Own::CopyBack);
            crate::watch::notify_written(from, to - from);
            return 0;
        }
        let _source = self
            .widened_source
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // The normal shadow holds the GPU's bytes even when title memory
        // already matches or cannot be written; widened views still need them.
        if self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(from, to);
        }
        if let Some(t) = &self.tracked
            && (t.changed(page / PAGE) || t.is_untracked(page / PAGE))
        {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    page = format_args!("{page:#x}"),
                    "the title and translated shaders both wrote a page of title memory in one submission: the title's bytes kept (logged once)"
                )
            });
            return 0;
        }
        let n = to - from;
        // SAFETY: inside the mapping; only the submitting thread writes it.
        let host = unsafe { std::slice::from_raw_parts(self.data.add(from - start), n) };
        let mut title = vec![0u8; n];
        let read = {
            let _timed = crate::back_split::time(crate::back_split::Part::Read);
            crate::back_split::read(from, n);
            crate::host::read_into(from as *const u8, &mut title)
        };
        if !read {
            return 0;
        }
        crate::back_split::count(crate::back_split::Count::Compared, 1);
        crate::back_split::count(crate::back_split::Count::BytesCompared, n as u64);
        let same = {
            let _timed = crate::back_split::time(crate::back_split::Part::Compare);
            title == host
        };
        if same {
            return 0;
        }
        crate::back_split::count(crate::back_split::Count::GpuChanged, 1);
        crate::back_split::count(crate::back_split::Count::Written, 1);
        crate::back_split::count(crate::back_split::Count::BytesWritten, n as u64);
        {
            let _own = crate::watch::own_write(crate::watch::Own::CopyBack);
            let writing = {
                let _timed = crate::back_split::time(crate::back_split::Part::Guard);
                crate::watch::writing(from, n)
            };
            {
                let _timed = crate::back_split::time(crate::back_split::Part::Write);
                crate::back_split::count(crate::back_split::Count::WriteCalls, 1);
                crate::host::write_mapped(from as *mut u8, host.as_ptr(), n);
            }
            let _timed = crate::back_split::time(crate::back_split::Part::Guard);
            drop(writing);
        }
        self.sync_sums_from_host(from, to);
        // Our write is not the title's: the copy holds the page as it is.
        if let Some(t) = &self.tracked {
            let _timed = crate::back_split::time(crate::back_split::Part::Guard);
            t.taken(&[page / PAGE]);
        }
        n
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset. Whether the list
    /// had not asked for them since its last title copy.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) -> bool {
        self.touch();
        let len = len.min(self.start + self.len - address);
        // A copy over direct memory (`crate::direct`) that shaders wrote
        // directly not long ago: refreshed on the CPU at the preparation,
        // before those writes ran, so the bytes they wrote are copied from
        // the span on the GPU here, before the command asking for them.
        if !self.aliased
            && crate::direct::active()
            && let Some((a, b)) = crate::direct::written_recently(address as usize, len as usize)
        {
            list.copy_from_span(self, a, b - a);
        }
        list.defer_refresh(self, address as usize, len as usize)
    }

    /// A view or a list asks for the copy in this frame. The refresh of
    /// every copy a page table names does not count: it would keep them all.
    fn touch(&self) {
        let frame = crate::queue::presented();
        if self.used.load(Ordering::Relaxed) != frame {
            self.used.store(frame, Ordering::Relaxed);
            self.used_ms
                .store(NOW_MS.load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }

    /// When a view or a list last asked for it.
    fn asked(&self) -> Stamp {
        (
            self.used_ms.load(Ordering::Relaxed),
            self.used.load(Ordering::Relaxed),
        )
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Arc<Shadow> {
        Shadow::new_at(buffer, data, gpu, start, len, None)
    }

    /// [`Shadow::new`] of a copy in a run of a shared buffer (`data` and
    /// `gpu` are the run's).
    fn new_at(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
        slice: Option<Slice>,
    ) -> Arc<Shadow> {
        let tracked = crate::watch::track_copy(start as usize, len as usize, true);
        let marks = tracked
            .as_ref()
            .and_then(|_| marks().take(pages(start, len)));
        let shadow = Arc::new(Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            tracked,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base: slice.map_or(0, |s| s.offset),
            slice,
            aliased: false,
            residency: None,
            sums: Mutex::default(),
            has_sums: AtomicBool::new(false),
            used: AtomicU64::new(crate::queue::presented()),
            sparse: AtomicBool::new(false),
            used_ms: AtomicU64::new(NOW_MS.load(Ordering::Relaxed)),
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }

    /// A zero-copy shadow whose title range `[start, start + len)` shares
    /// physical pages with `buffer` from `base` on (`mach_vm_remap`).
    pub(crate) fn new_aliased(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
        base: u64,
    ) -> Arc<Shadow> {
        let marks = marks().take(pages(start, len));
        let shadow = Arc::new(Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            tracked: None,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base,
            slice: None,
            aliased: true,
            residency: None,
            sums: Mutex::default(),
            has_sums: AtomicBool::new(false),
            used: AtomicU64::new(crate::queue::presented()),
            sparse: AtomicBool::new(false),
            used_ms: AtomicU64::new(NOW_MS.load(Ordering::Relaxed)),
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }

    /// A zero-copy shadow created from a backend [`TitleBuffer`].
    pub(crate) fn new_in_place(
        tb: crate::backend::TitleBuffer<ID3D12Resource, crate::host::HostResidency>,
        start: u64,
        len: u64,
    ) -> Arc<Shadow> {
        let marks = marks().take(pages(start, len));
        let shadow = Arc::new(Shadow {
            buffer: tb.buffer,
            data: tb.cpu,
            gpu: tb.gpu,
            start,
            len,
            tracked: None,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base: tb.offset,
            slice: None,
            aliased: true,
            residency: Some(Arc::new(tb.residency)),
            sums: Mutex::default(),
            has_sums: AtomicBool::new(false),
            used: AtomicU64::new(crate::queue::presented()),
            sparse: AtomicBool::new(false),
            used_ms: AtomicU64::new(NOW_MS.load(Ordering::Relaxed)),
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }

    /// Another virtual view `[start, start + len)` over the exact same physical
    /// pages as `[canonical_start, canonical_start + len)` of `canonical`,
    /// reusing `canonical`'s GPU buffer so only one buffer backs a physical page.
    pub(crate) fn new_aliased_view(
        canonical: &Arc<Shadow>,
        start: u64,
        canonical_start: u64,
        len: u64,
    ) -> Arc<Shadow> {
        let delta = canonical_start - canonical.start;
        // SAFETY: `canonical_start..canonical_start + len` lies inside `canonical`.
        let data = unsafe { canonical.data.add(delta as usize) };
        let marks = marks().take(pages(start, len));
        let shadow = Arc::new(Shadow {
            buffer: canonical.buffer.clone(),
            data,
            gpu: canonical.gpu(canonical_start),
            start,
            len,
            tracked: None,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base: canonical.offset(canonical_start),
            slice: None,
            aliased: true,
            residency: canonical.residency.clone(),
            sums: Mutex::default(),
            has_sums: AtomicBool::new(false),
            used: AtomicU64::new(crate::queue::presented()),
            sparse: AtomicBool::new(false),
            used_ms: AtomicU64::new(NOW_MS.load(Ordering::Relaxed)),
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }

    /// Its host buffer is a reserved buffer over tiles (`crate::tiled`,
    /// `crate::direct`).
    pub(crate) fn set_sparse(&self) {
        self.sparse.store(true, Ordering::Relaxed);
    }

    /// Whether the host makes no typed view of this copy's buffer: a
    /// reserved buffer over tiles on our D3D12 is a Metal placement sparse
    /// buffer, of which Metal makes no texture buffer. A typed view of it
    /// reads a copy of its own bytes ([`for_view_of`]).
    pub(crate) fn no_typed_views(&self) -> bool {
        self.sparse.load(Ordering::Relaxed)
    }

    pub(crate) fn is_aliased(&self) -> bool {
        self.aliased
    }

    pub(crate) fn has_widened(&self) -> bool {
        self.has_widened.load(Ordering::Acquire)
    }

    /// The view-mark entry (`tarpon_shader::emit`, "Write marks") of a
    /// view of this copy whose first byte is at title address `start`: the
    /// bit of that byte's page and its offset in the page. None where
    /// writes through it are not marked (memory not tracked, or no bits
    /// left): such views declare what they write ([`Shadow::gpu_writes`]).
    pub(crate) fn mark_entry(&self, start: u64) -> Option<(u32, u32)> {
        let base = self.marks?;
        let page = (start >> 16).checked_sub(self.start >> 16)?;
        Some((base + u32::try_from(page).ok()?, (start & 0xFFFF) as u32))
    }

    /// Whether writes through views of this copy are marked.
    pub(crate) fn marked(&self) -> bool {
        self.marks.is_some()
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    ///
    /// `marked`: the shaders mark the pages they write through this copy's
    /// views (`tarpon_shader::emit`, "Write marks"): no snapshot then, only
    /// the pages they marked are compared ([`Shadow::copy_back_marked`]).
    pub(crate) fn gpu_writes(
        self: &Arc<Self>,
        list: &HostList,
        address: u64,
        len: u64,
        marked: bool,
    ) {
        let len = len.min(self.left(address));
        // A direct write (the span itself, `TARPON_DIRECT_MIRROR`): copies
        // over these bytes asked after it read them from the span on the GPU
        // ([`Shadow::refresh`]).
        if self.aliased
            && crate::direct::active()
            && crate::direct::covers(address as usize, len as usize)
        {
            crate::direct::note_direct_write(address as usize, len as usize);
        }
        // A host copy over direct title memory (`crate::direct`): what
        // shaders write here reaches the memory direct readers see only at
        // its copy-back (counted for the frame report).
        if !self.aliased
            && crate::direct::active()
            && crate::direct::covers(address as usize, len as usize)
        {
            crate::direct::note_copy_write_over(address as usize, len, self.slice.is_some());
            if crate::direct::copy_sync() {
                list.note_direct_back(self, address as usize, len as usize);
            }
        }
        // Marked copy-back relies on write-fault guards to detect CPU writes;
        // if `[address, address + len)` touches untracked pages (never
        // guarded), fall back to a declared snapshot so 3-way merge preserves
        // both GPU and CPU writes.
        let has_untracked = self.tracked.as_ref().is_some_and(|t| {
            let (from, to) = self.inside(address as usize, len as usize);
            let start = self.start as usize;
            !t.untracked(start + from, start + to).is_empty()
        });
        list.defer_gpu_write(
            self,
            address as usize,
            len as usize,
            marked && self.marked() && !has_untracked,
        );
        list.mark_widened_write(self, address as usize, len as usize);
    }

    /// Arms the pages of `[address, address + len)` (tracked memory only)
    pub(crate) fn is_tracked(&self) -> bool {
        self.tracked.is_some()
    }

    /// Arms pages of `[address, address + len)` (clamped to this copy's span)
    /// for shaders that may write them through views no list declared (a
    /// flight's heaps and title-memory programs, `crate::host::flight`): a
    /// title write there before the copy-back saves the page's bytes from
    /// before it, so that [`Shadow::copy_back_marked`] keeps both writers'
    /// bytes, as for a declared marked write ([`Shadow::writing`]), instead
    /// of the title's page whole. Returns `true` when tracked pages were armed.
    ///
    /// `flight`: the fence value of the flight whose shaders write them (its
    /// owner, `crate::pipeland::owners`).
    pub(crate) fn arm_undeclared(&self, address: usize, len: usize, flight: u64) -> bool {
        if let Some(t) = &self.tracked {
            t.arm_for(address, address.saturating_add(len), owner(flight));
            true
        } else {
            false
        }
    }

    /// The flight of fence value `flight` that armed the copy
    /// ([`Shadow::arm_undeclared`]) has been copied back: nothing it or a
    /// flight before it armed stays armed or saved, unless a submitted list
    /// of theirs still declares writes there (its own copy-back disarms it
    /// then). What flights after it armed stays (with
    /// `TARPON_PIPELAND=owners`; without it, one owner: nothing stays).
    pub(crate) fn disarm_undeclared(&self, flight: u64) {
        let upto = owner(flight);
        if let Some(t) = &self.tracked
            && self
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .none_upto(upto)
        {
            t.disarm_upto(upto);
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// per copy and submission, segments covering the ranges the submission
    /// declares (the world declares overlapping views of its 174 MB heap
    /// dozens of times; one segment over all of them copied most of the
    /// heap), in reused memory (fresh snapshots cost ~2.3 million page
    /// faults per world frame).
    ///
    /// With `marked`, nothing is kept: the pages are armed instead, so that
    /// a title write there before the copy-back keeps the page's bytes from
    /// before it ([`crate::watch::Tracked::arm`]).
    #[cfg(test)]
    pub(crate) fn writing(&self, address: usize, len: usize, marked: bool) {
        self.writing_for(address, len, marked, ALL);
    }

    /// [`Shadow::writing`] by the flight of fence value `flight` (or a value
    /// above every flight launched before it and at most its own): its
    /// owner (`crate::pipeland::owners`).
    pub(crate) fn writing_for(&self, address: usize, len: usize, marked: bool, flight: u64) {
        if self.aliased {
            return;
        }
        let o = owner(flight);
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(address, address + len, o);
        if marked && let Some(t) = &self.tracked {
            t.arm_for(address, address + len, o);
            return;
        }
        let (from, to) = self.inside(address, len);
        if from >= to {
            return;
        }
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::SnapshotUs);
        // SAFETY: inside the mapping.
        let host = unsafe { std::slice::from_raw_parts(self.data.add(from), to - from) };
        let copied = before.of(o).capture(from, host);
        #[cfg(feature = "diagnostics")]
        if copied != 0 {
            crate::copystat::add(crate::copystat::C::SnapshotBytes, copied as u64);
            crate::copystat::snapshot(self.start, self.len, copied as u64);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = copied;
    }

    /// `[address, address + len)` expanded outward to 64 KiB page
    /// boundaries and cut to the copy (`[start, start + len)`): whole pages
    /// so [`crate::watch::Tracked::take`] guards them for
    /// [`Shadow::copy_back_marked`].
    pub(crate) fn page_range(&self, address: u64, len: u64) -> (u64, u64) {
        let end = self.start.saturating_add(self.len);
        let from = address.clamp(self.start, end);
        let to = address.saturating_add(len).clamp(from, end);
        if from >= to {
            return (from, 0);
        }
        let page = PAGE as u64;
        let from = (from & !(page - 1)).max(self.start);
        let to = to.checked_next_multiple_of(page).unwrap_or(end).min(end);
        (from, to - from)
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written.
    #[cfg(test)]
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_or_not(address, len, true, ALL)
    }

    /// [`Shadow::copy_back`] at the landing of the flight of fence value
    /// `flight`: the range it declared ([`Shadow::writing_for`]).
    pub(crate) fn copy_back_for(&self, address: usize, len: usize, flight: u64) -> usize {
        self.copy_back_or_not(address, len, true, owner(flight))
    }

    /// After the submission ran: what its shaders wrote in the range stays
    /// in the copy and does not go into title memory (they computed it
    /// from memory with no copy, `crate::memory`).
    #[cfg(test)]
    pub(crate) fn keep_writes(&self, address: usize, len: usize) {
        self.copy_back_or_not(address, len, false, ALL);
    }

    /// [`Shadow::keep_writes`] at the landing of the flight of fence value
    /// `flight`.
    pub(crate) fn keep_writes_for(&self, address: usize, len: usize, flight: u64) {
        self.copy_back_or_not(address, len, false, owner(flight));
    }

    /// `o`: the landing's fence value as an owner
    /// (`crate::pipeland::owners::owner`): the range is its own declaration,
    /// made under an owner `<= o` (`crate::host::preparing_owner`).
    fn copy_back_or_not(&self, address: usize, len: usize, back: bool, o: u64) -> usize {
        if self.aliased {
            let (from, to) = self.inside(address, len);
            if from < to {
                let start = self.start as usize;
                if self.has_widened.load(Ordering::Acquire) {
                    let _source = self
                        .widened_source
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    self.refresh_widened(start + from, start + to);
                }
                let _own = crate::watch::own_write(crate::watch::Own::CopyBack);
                crate::watch::notify_written(start + from, to - from);
            }
            return 0;
        }
        let _source = self
            .widened_source
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut befores = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        if back && from < to && befores.covering(o, from, to).is_some() {
            #[cfg(feature = "diagnostics")]
            let _timed =
                crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::CompareUs);
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission, title memory read only where the GPU wrote.
            const PIECE: usize = 64 << 10;
            let mut title = vec![0u8; PIECE];
            let mut scratch = Vec::new();
            let mut writes: crate::watch::Runs = Vec::new();
            let mut synced = Vec::new();
            let mut at = from;
            while at < to {
                let n = (PIECE - (start + at) % PIECE).min(to - at);
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let title = &mut title[..n];
                // A whole piece is compared once per submission, whichever
                // declared ranges overlap it: then what the GPU wrote there
                // went back.
                let snapshot = befores.covering(o, from, to).expect("covered above");
                if n == PIECE && !snapshot.compared.insert(start + at) {
                    at += n;
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::CompareBytes, n as u64);
                crate::back_split::count(crate::back_split::Count::Compared, 1);
                crate::back_split::count(crate::back_split::Count::BytesCompared, n as u64);
                let old = {
                    let _timed = crate::back_split::time(crate::back_split::Part::Compare);
                    snapshot.changed_piece(at, host, &mut scratch)
                };
                if old.is_some() {
                    crate::back_split::count(crate::back_split::Count::GpuChanged, 1);
                }
                if let Some(old) = old
                    && {
                        let _timed = crate::back_split::time(crate::back_split::Part::Read);
                        crate::back_split::read(start + at, n);
                        crate::host::read_into((start + at) as *const u8, title)
                    }
                {
                    // Title memory with the GPU's bytes put in; the copy
                    // takes the title's bytes in turn.
                    let merged = {
                        let _timed = crate::back_split::time(crate::back_split::Part::Compare);
                        merge_writeback_span(title, host, old)
                    };
                    if let Some((lo, hi)) = merged {
                        crate::back_split::count(crate::back_split::Count::Written, 1);
                        crate::back_split::count(
                            crate::back_split::Count::BytesWritten,
                            (hi - lo) as u64,
                        );
                        let (span_from, span_to) = (start + at + lo, start + at + hi);
                        match writes.last_mut() {
                            Some((_, end)) if *end == span_from => *end = span_to,
                            _ => writes.push((span_from, span_to)),
                        }
                        written += n;
                    }
                    self.sync_sums_from_host(start + at, start + at + n);
                    // The copy took the title's other bytes too, even when no
                    // write was needed. A later partial overlap must not take
                    // those merged bytes for new GPU writes (of any owner).
                    befores.refresh(at, host);
                    synced.push((start + at) / PAGE);
                }
                if self.has_widened.load(Ordering::Acquire) {
                    self.refresh_widened(start + at, start + at + n);
                }
                at += n;
            }
            if !writes.is_empty()
                && crate::alias_write::enabled()
                    && let Some(t) = &self.tracked
                {
                    writes = self.write_aside(t, start, &writes);
                }
            if !writes.is_empty() {
                // SAFETY: every span lies inside `[start, start + len)`.
                unsafe { flush_writeback_spans(start, self.data, &writes) };
            }
            // Pages made equal to title memory are current in the copy, so
            // our own write is not taken for the title's; others keep what
            // they had (a title write there shows at the next refresh).
            let (first, last) = ((start + from).div_ceil(PAGE), (start + to) / PAGE);
            if let Some(t) = &self.tracked {
                let whole: Vec<usize> = synced
                    .into_iter()
                    .filter(|p| (first..last).contains(p))
                    .collect();
                let _timed = crate::back_split::time(crate::back_split::Part::Guard);
                t.taken(&whole);
            }
        }
        // Kept GPU writes stay in the normal shadow for later submissions;
        // their widened readers must follow even though nothing goes back.
        if !back && from < to && self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(start + from, start + to);
        }
        // Every submitted step of this landing that declared the range is
        // done with it, and the landing's snapshots and armed pages with its
        // last range (with one owner: the copy's last range, as ever).
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.remove(address, address + len, o) {
            befores.clear_upto(o);
            if let Some(t) = &self.tracked {
                t.disarm_upto(o);
            }
        }
        written
    }

    /// After a submission whose shaders marked the 64 KiB title page at
    /// `page` as written through views of this copy: the bytes they changed
    /// go into title memory, and the copy takes the title's others. What
    /// they changed is what differs from the copy's bytes before the
    /// submission: title memory where the title has not written the page
    /// since the copy took it, else what the page held when the title first
    /// wrote it ([`crate::watch::Tracked::saved`], if the page was armed).
    /// Returns the bytes written.
    // shortcut: a page the title wrote that was not armed (a write through
    // the heap's views no list declared) keeps the title's bytes, losing
    // the shaders' there (counted).
    fn collect_aliased_marked_runs(&self, pages: &[usize], runs: &mut Vec<(usize, usize)>) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let start_len = runs.len();
        let mut run: Option<(usize, usize)> = None;
        for &page in pages {
            let (from, to) = (page.max(start), (page + PAGE).min(end));
            if from >= to {
                continue;
            }
            match run {
                Some((r_from, r_to)) if r_to == from => run = Some((r_from, to)),
                Some((r_from, r_to)) => {
                    runs.push((r_from, r_to - r_from));
                    run = Some((from, to));
                }
                None => run = Some((from, to)),
            }
        }
        if let Some((from, to)) = run {
            runs.push((from, to - from));
        }
        if runs.len() > start_len && self.has_widened.load(Ordering::Acquire) {
            let _source = self
                .widened_source
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for &(from, len) in &runs[start_len..] {
                self.refresh_widened(from, from + len);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn copy_back_marked(&self, pages: &[usize]) -> usize {
        self.copy_back_marked_upto(pages, ALL)
    }

    /// `TARPON_COPY_BACK_ALIAS=1`: writes the spans `[from, to)` (ascending,
    /// inside the copy, bytes of the copy's memory) from the host copy into
    /// title memory through a second, read-write view of its pages. The
    /// title's view keeps its guard: no opening, no re-guarding. The other
    /// trackers holding the pages are told ([`Tracked::written_aside`]),
    /// before the write (armed ones keep the bytes) and after it. Returns the
    /// spans the runtime has no second view for: the caller writes those the
    /// opening way.
    fn write_aside(&self, t: &crate::watch::Tracked, start: usize, spans: &[(usize, usize)]) -> Vec<(usize, usize)> {
        {
            let _timed = crate::back_split::time(crate::back_split::Part::Guard);
            let runs: Vec<(usize, usize)> = spans.iter().map(|&(a, b)| (a, b - a)).collect();
            t.written_aside(&runs, true);
        }
        let mut done: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
        let mut failed = Vec::new();
        {
            let _own = crate::watch::own_write(crate::watch::Own::CopyBack);
            let _timed = crate::back_split::time(crate::back_split::Part::Write);
            for &(span_from, span_to) in spans {
                // SAFETY: the span lies inside the copy, which `start` begins.
                let src = unsafe { self.data.add(span_from - start) };
                crate::back_split::count(crate::back_split::Count::WriteCalls, 1);
                if crate::alias_write::write(span_from, src, span_to - span_from) {
                    crate::back_split::count(crate::back_split::Count::AliasSpans, 1);
                    done.push((span_from, span_to - span_from));
                } else {
                    crate::back_split::count(crate::back_split::Count::AliasFallbacks, 1);
                    failed.push((span_from, span_to));
                }
            }
        }
        let _timed = crate::back_split::time(crate::back_split::Part::Guard);
        t.written_aside(&done, false);
        failed
    }

    /// [`Shadow::copy_back_marked`] at the landing of fence value `landing`,
    /// which takes the marks of every flight up to it: their armed pages
    /// are unarmed, a later flight's stay armed.
    pub(crate) fn copy_back_marked_upto(&self, pages: &[usize], landing: u64) -> usize {
        let upto = owner(landing);
        if self.aliased {
            let mut runs = Vec::new();
            self.collect_aliased_marked_runs(pages, &mut runs);
            if !runs.is_empty() {
                let _own = crate::watch::own_write(crate::watch::Own::CopyBack);
                crate::watch::notify_written_runs(&runs);
            }
            return 0;
        }
        let _source = self
            .widened_source
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let Some(t) = &self.tracked else {
            return 0;
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        // What goes back (address ranges), and the pages equal to title
        // memory once it has: written, then guarded, all at once (each
        // opening and guarding is a Wine call and a guard-lock round trip,
        // ~1,000 pages a frame in #50's world).
        let mut writes: crate::watch::Runs = Vec::new();
        // The spans of pages the title wrote none of since the copy took
        // them (nothing saved): through the second view first, if on.
        let aside_on = crate::alias_write::enabled();
        let mut aside: crate::watch::Runs = Vec::new();
        let mut taken_aside = Vec::new();
        let mut taken = Vec::new();
        let mut title = Vec::new();
        let mut written = 0usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        for &page in pages {
            let (from, to) = (page.max(start), (page + PAGE).min(end));
            if from >= to {
                continue;
            }
            // Our own write below must not save the page for this copy again.
            let book = crate::back_split::time(crate::back_split::Part::MarkedBook);
            t.unarm_for(page / PAGE, upto);
            let saved = t.saved(page / PAGE);
            drop(book);
            if saved.is_none() && (t.changed(page / PAGE) || t.is_untracked(page / PAGE)) {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::MarkedKept, 1);
                continue;
            }
            let n = to - from;
            // SAFETY: inside the mapping; only the submitting thread writes it.
            let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(from - start), n) };
            title.resize(n, 0);
            let read = {
                let _timed = crate::back_split::time(crate::back_split::Part::Read);
                crate::back_split::read(from, n);
                crate::host::read_into(from as *const u8, &mut title)
            };
            if !read {
                continue;
            }
            crate::back_split::count(crate::back_split::Count::Compared, 1);
            crate::back_split::count(crate::back_split::Count::BytesCompared, n as u64);
            let changed_span = {
                let _timed = crate::back_split::time(crate::back_split::Part::Compare);
                match &saved {
                    // The title's bytes are the copy's from before: what differs
                    // is the shaders'.
                    None => diff_span(host, &title),
                    Some(before) => {
                        let before = &before[from - page..to - page];
                        merge_writeback_span(&mut title, host, before)
                    }
                }
            };
            if let Some((lo, hi)) = changed_span {
                // Marked pages have no "before" of the copy apart from the
                // title's: what differs is what the GPU changed.
                crate::back_split::count(crate::back_split::Count::GpuChanged, 1);
                crate::back_split::count(crate::back_split::Count::Written, 1);
                crate::back_split::count(crate::back_split::Count::BytesWritten, (hi - lo) as u64);
                let (span_from, span_to) = (from + lo, from + hi);
                let into = if aside_on && saved.is_none() {
                    &mut aside
                } else {
                    &mut writes
                };
                match into.last_mut() {
                    Some((_, end)) if *end == span_from => *end = span_to,
                    _ => into.push((span_from, span_to)),
                }
                let _sums = crate::back_split::time(crate::back_split::Part::MarkedSums);
                self.sync_sums_from_host(from, to);
                written += n;
            } else if saved.is_some() {
                let _sums = crate::back_split::time(crate::back_split::Part::MarkedSums);
                self.sync_sums_from_host(from, to);
            }
            if self.has_widened.load(Ordering::Acquire) {
                let _widened = crate::back_split::time(crate::back_split::Part::MarkedWidened);
                self.refresh_widened(from, to);
            }
            // The declared copy-backs follow this marked one. They must compare
            // with the merged bytes, or replay them over a newer title write.
            // A title-only change updates the shadow even when nothing goes back.
            let snapshot = crate::back_split::time(crate::back_split::Part::MarkedSnapshot);
            self.sync_snapshot_in(&mut before, from, to);
            drop(snapshot);
            // Equal to title memory now: taken, unless it holds the page in part.
            if from == page && to == page + PAGE {
                if aside_on && saved.is_none() {
                    taken_aside.push(page / PAGE);
                } else {
                    taken.push(page / PAGE);
                }
            }
        }
        drop(before);
        if !aside.is_empty() {
            let failed = self.write_aside(t, start, &aside);
            if !failed.is_empty() {
                // No second view there: written the opening way, and its
                // pages taken as before.
                let mut pages: std::collections::HashSet<usize> = std::collections::HashSet::new();
                for &(a, b) in &failed {
                    pages.extend(a / PAGE..=(b - 1) / PAGE);
                }
                taken.extend(taken_aside.iter().copied().filter(|p| pages.contains(p)));
                writes.extend(failed);
                writes.sort_unstable();
            }
        }
        // A clean, guarded page the title did not write stays so: what was
        // written through the second view needs no taking.
        if !writes.is_empty() {
            // SAFETY: every span lies inside `[start, end)`.
            unsafe { flush_writeback_spans(start, self.data, &writes) };
        }
        if !taken.is_empty() {
            let _timed = crate::back_split::time(crate::back_split::Part::Guard);
            t.taken(&taken);
        }
        written
    }

    /// Whether the title wrote none of the copy's memory since the copy took
    /// it (tracked memory only): [`Shadow::update`] would copy nothing.
    pub(crate) fn clean(&self) -> bool {
        if self.aliased {
            return !self.has_widened.load(Ordering::Acquire);
        }
        self.tracked
            .as_ref()
            .is_some_and(crate::watch::Tracked::clean)
    }

    /// Its tracker's bit: `crate::watch::clean_bit` of it is
    /// [`Shadow::clean`] (none for memory that is not tracked: never clean).
    pub(crate) fn dirty_bit(&self) -> Option<u32> {
        self.tracked.as_ref().and_then(crate::watch::Tracked::bit)
    }

    /// The copy held as written for a write a landing makes into its memory
    /// on the CPU (`crate::watch::landing_writes`) until what comes back is
    /// dropped; none for memory that is not tracked, which is never clean.
    pub(crate) fn hold_for_landing(self: &Arc<Self>) -> Option<LandingHold> {
        let bit = self.dirty_bit()?;
        crate::watch::landing_writes(bit, true);
        Some(LandingHold(self.clone(), bit))
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied. The host copies a range
    /// list as one batch ([`Shadow::update_ranges`]); one range asks it.
    #[cfg(test)]
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        let mut copied = [0; 1];
        self.update_ranges_into(&[(address, address.saturating_add(len))], &mut copied);
        copied[0]
    }

    /// [`Shadow::update`] of several ranges at once: the same bytes, in the
    /// same order, using `[from, to)` endpoints and one copied-byte count per
    /// range (in order). What a range took a lock for — the widened source,
    /// and under it the process's
    /// guard lock — is taken once for all of them.
    pub(crate) fn update_ranges(&self, ranges: &[(usize, usize)]) -> Vec<usize> {
        let mut copied = vec![0; ranges.len()];
        self.update_ranges_into(ranges, &mut copied);
        copied
    }

    /// `TARPON_REFRESH_VERIFY=1`: compares `ranges` of the host copy with title
    /// memory, page by page: `(bytes compared, bytes that differ in pages
    /// the write tracking says changed since the copy took them (a title
    /// thread wrote meanwhile: explained), bytes that differ in pages it
    /// says are unchanged (nothing explains them: a lost write or a copy
    /// that did not happen), the first of those)`. Ranges shaders are
    /// writing (pending) and copies read in place or widened are left out.
    pub(crate) fn verify_ranges(
        &self,
        ranges: &[(usize, usize)],
    ) -> (usize, usize, usize, Option<usize>) {
        if self.aliased || self.has_widened.load(Ordering::Acquire) {
            return (0, 0, 0, None);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let page = crate::watch::PAGE;
        let (mut checked, mut explained, mut unexplained, mut first) = (0usize, 0usize, 0usize, None);
        for &(from, to) in ranges {
            let (from, to) = (from.max(start), to.min(end));
            if from >= to {
                continue;
            }
            if self
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .overlaps(from, to)
            {
                continue;
            }
            let mut at = from;
            while at < to {
                let next = ((at / page + 1) * page).min(to);
                // SAFETY: inside the mapping of the copy.
                let host =
                    unsafe { std::slice::from_raw_parts(self.data.add(at - start), next - at) };
                // Title memory is read as the copies read it (`copy_mapped`:
                // the kernel reports an unmapped page, and the soft page
                // table is looked at): a plain read of a page reserved and
                // never committed, or a soft page not mapped, faults. The
                // scratch starts as the host bytes, so a page that cannot
                // be read compares equal.
                let mut title = host.to_vec();
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, next - at, false);
                let (n, rel) = crate::refresh_verify::differences(host, &title);
                checked += next - at;
                if n > 0 {
                    let changed = self
                        .tracked
                        .as_ref()
                        .is_some_and(|t| t.changed(at / page));
                    if changed {
                        explained += n;
                    } else {
                        unexplained += n;
                        if first.is_none() {
                            first = rel.map(|i| at + i);
                        }
                    }
                }
                at = next;
            }
        }
        (checked, explained, unexplained, first)
    }

    /// [`Shadow::update_ranges`], the counts left in `copied` (one a range,
    /// in order) instead of returned: a copy of one range asks with one on
    /// the stack.
    fn update_ranges_into(&self, ranges: &[(usize, usize)], copied: &mut [usize]) {
        if ranges.is_empty() {
            return;
        }
        // One copy's refresh (TARPON_REFRESH_SPLIT): its own time, and the
        // parts below count only inside it.
        let _refreshing = crate::refresh_split::refreshing(ranges.len());
        use crate::refresh_split::{Count, Part, count_in_refresh, time_in_refresh};
        if self.aliased {
            if self.has_widened.load(Ordering::Acquire) {
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                let _source = self
                    .widened_source
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let views = self.live_widened();
                for &(from, to) in ranges {
                    let (from, to) = (from.max(start), to.min(end));
                    if from < to {
                        for view in &views {
                            view.refresh(self, from, to);
                        }
                    }
                }
            }
            return;
        }
        // Most copies are clean; the lock is only for the ones that are not.
        if self.clean() {
            count_in_refresh(Count::Clean, 1);
            return;
        }
        let _source = {
            let _t = time_in_refresh(Part::SourceLock);
            self.widened_source
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let clipped: Vec<(usize, usize)> = ranges
            .iter()
            .map(|&(from, to)| (from.max(start), to.min(end)))
            .collect();
        if self.tracked.is_some() {
            let busy: Vec<bool> = clipped
                .iter()
                .map(|&(from, to)| {
                    from < to
                        && self
                            .pending
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .overlaps(from, to)
                })
                .collect();
            return self.update_tracked_ranges(&clipped, &busy, copied);
        }
        for (i, &(from, to)) in clipped.iter().enumerate() {
            if from >= to {
                continue;
            }
            let busy: Vec<(usize, usize)> = self
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .overlapping(from, to);
            copied[i] = if busy.is_empty() {
                let _t = time_in_refresh(Part::Copy);
                count_in_refresh(Count::Runs, 1);
                let n = self.update_untracked(from, to);
                count_in_refresh(Count::Bytes, n as u64);
                n
            } else {
                // Around ranges shaders are writing: the gaps, each as below
                // (in the world most submissions have such ranges; copying the
                // gaps whole cost ~1 s per frame). Under them, the title's bytes
                // as well, as nothing says what it wrote since: a submission
                // waits for the one before it, so none of this submission's
                // shaders has run yet, and a constant the title wrote there
                // would stay stale for the whole submission. The same bytes go
                // into the snapshot `writing` took, so copy-back tells the
                // shader's write from them.
                let mut busy = busy;
                busy.sort_unstable();
                let (mut at, mut bytes) = (from, 0);
                for (a, e) in busy {
                    let (a, e) = (a.max(from), e.min(to));
                    if a > at {
                        bytes += self.update_untracked(at, a);
                    }
                    if e > a.max(at) {
                        let (a, e) = (a.max(at), e);
                        bytes += self.update_untracked(a, e);
                        self.sync_snapshot(a, e);
                    }
                    at = at.max(e);
                }
                if at < to {
                    bytes += self.update_untracked(at, to);
                }
                bytes
            };
        }
    }

    /// [`Shadow::update_ranges`] where the memory is tracked: the pages the
    /// title wrote since they were taken, in one
    /// [`crate::watch::Tracked::take_split_many`], so that a page wholly in
    /// a range is guarded even where shaders write part of it (split at
    /// those ranges it stayed changed, and [`Shadow::copy_back_marked`]
    /// dropped what they wrote).
    ///
    /// `busy`: per range, whether a list submitted earlier declared that
    /// shaders write there. A submission waits for the one before it, so
    /// none of this submission's shaders has run yet: the pages the title
    /// wrote are copied as anywhere else. Skipped, the title's constants
    /// there stayed stale for the whole submission (a dispatch read its
    /// sizes as zeros and looped until the device was removed). The same
    /// bytes go into the snapshot `writing` took, so copy-back neither takes
    /// them for the GPU's nor puts them back over a later title write.
    fn update_tracked_ranges(
        &self,
        ranges: &[(usize, usize)],
        busy: &[bool],
        copied: &mut [usize],
    ) {
        let Some(t) = &self.tracked else {
            return;
        };
        use crate::refresh_split::{Count, Part, count_in_refresh, time_in_refresh};
        {
            let _t = time_in_refresh(Part::Retaken);
            for &(from, to) in ranges {
                if from >= to {
                    continue;
                }
                for (a, b) in t.take_retaken(from, to) {
                    self.forget_sums(a, b);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // What this refresh commits without the guard lock, for the check below.
        let _ = crate::watch::take_fast_committed();
        let splits = {
            let _t = time_in_refresh(Part::Split);
            t.take_split_many(ranges)
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::WatchUs,
            started.elapsed().as_micros() as u64,
        );
        let start = self.start as usize;
        let mut before = busy
            .iter()
            .any(|busy| *busy)
            .then(|| self.before.lock().unwrap_or_else(|e| e.into_inner()));
        for (i, ((from, to), (runs, unmapped))) in ranges.iter().copied().zip(splits).enumerate() {
            if from >= to {
                continue;
            }
            // Only a range shaders may write in goes into the snapshot, as
            // one range asked for itself.
            let busy = busy[i];
            let mut sync_before = |a: usize, b: usize| {
                let before = if busy { before.as_mut() } else { None };
                if let Some(before) = before {
                    let _t = time_in_refresh(Part::Snapshot);
                    self.sync_snapshot_in(before, a, b);
                }
            };
            let mut bytes = 0;
            for (a, b) in runs {
                let n = {
                    let _t = time_in_refresh(Part::Copy);
                    self.copy(a, b)
                };
                count_in_refresh(Count::Runs, 1);
                count_in_refresh(Count::Bytes, n as u64);
                bytes += n;
                sync_before(a, b);
            }
            for (a, b) in unmapped {
                // SAFETY: inside the mapping (`take_split_many` cuts to the buffer).
                unsafe { self.data.add(a - start).write_bytes(0, b - a) };
                self.forget_sums(a, b);
                if self.has_widened.load(Ordering::Acquire) {
                    self.refresh_widened(a, b);
                }
                sync_before(a, b);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::Unmapped, (b - a) as u64);
            }
            // Parts on memory that is not the runtime's: whole, as below.
            for (a, b) in t.untracked(from, to) {
                #[cfg(feature = "diagnostics")]
                let started = std::time::Instant::now();
                let n = {
                    let _t = time_in_refresh(Part::Copy);
                    self.copy(a, b)
                };
                count_in_refresh(Count::Runs, 1);
                count_in_refresh(Count::Bytes, n as u64);
                bytes += n;
                sync_before(a, b);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::WholeBytes, (b - a) as u64);
                    add(C::WholeUs, started.elapsed().as_micros() as u64);
                }
            }
            copied[i] = bytes;
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::Watches, 1);
                add(C::Checked, (to - from) as u64);
                add(C::Unchanged, (to - from).saturating_sub(bytes) as u64);
            }
        }
        if crate::guard_fast::check_on() {
            self.check_fast(t, ranges, busy, &crate::watch::take_fast_committed());
        }
    }

    /// `TARPON_GUARD_FAST_CHECK`: each page this refresh committed without
    /// the guard lock that is still guarded and clean in the copy is compared
    /// with title memory, under the guard lock, in the ranges no shader
    /// writes (`busy` false). The copy holds what the title holds there, or
    /// the commit was wrong.
    fn check_fast(
        &self,
        t: &crate::watch::Tracked,
        ranges: &[(usize, usize)],
        busy: &[bool],
        committed: &[usize],
    ) {
        let quiet: Vec<(usize, usize)> = ranges
            .iter()
            .zip(busy)
            .filter(|&(&(from, to), &busy)| !busy && from < to)
            .map(|(&r, _)| r)
            .collect();
        let mut pages: Vec<usize> = committed
            .iter()
            .copied()
            .filter(|&p| {
                quiet
                    .iter()
                    .any(|&(from, to)| from < (p + 1) * PAGE && p * PAGE < to)
            })
            .collect();
        pages.sort_unstable();
        pages.dedup();
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        t.for_guarded_clean(&pages, |p| {
            crate::guard_fast::count(crate::guard_fast::Count::Compared, 1);
            let (a, b) = ((p * PAGE).max(start), ((p + 1) * PAGE).min(end));
            for &(from, to) in &quiet {
                let (a, b) = (a.max(from), b.min(to));
                if a >= b {
                    continue;
                }
                let mut title = vec![0u8; b - a];
                // A page with nothing to read is not compared.
                if !crate::host::read_into(a as *const u8, &mut title) {
                    continue;
                }
                // SAFETY: `[a, b)` lies inside this copy's mapping (cut to it above).
                let copy = unsafe { std::slice::from_raw_parts(self.data.add(a - start), b - a) };
                if let Some(k) = title.iter().zip(copy).position(|(x, y)| x != y) {
                    crate::guard_fast::mismatch(p * PAGE, a + k);
                    break;
                }
            }
        });
    }

    /// Puts the copy's bytes of `[a, b)` (title addresses), just updated,
    /// into the snapshot a submission that is writing took.
    fn sync_snapshot(&self, a: usize, b: usize) {
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_snapshot_in(&mut before, a, b);
    }

    fn sync_snapshot_in(&self, before: &mut Befores, a: usize, b: usize) {
        let start = self.start as usize;
        let (a, b) = (a - start, b - start);
        // SAFETY: the caller refreshed these bytes inside the mapped shadow.
        let host = unsafe { std::slice::from_raw_parts(self.data.add(a), b - a) };
        before.refresh(a, host);
    }

    /// [`Shadow::update`] of untracked `[from, to)` (inside the buffer).
    fn update_untracked(&self, from: usize, to: usize) -> usize {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let copied = self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WholeBytes, copied as u64);
            add(C::WholeUs, started.elapsed().as_micros() as u64);
        }
        copied
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    /// When `TARPON_SHADOW_KEEP=1` is enabled (opt-in), compares 256-byte
    /// pieces against the last title-memory baseline so unchanged pieces keep
    /// any GPU shader writes already in the host copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        if !shadow_keep_enabled() {
            return self.copy_direct(from, to);
        }
        self.copy_keep(from, to)
    }

    fn copy_direct(&self, from: usize, to: usize) -> usize {
        let start = self.start as usize;
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        if self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(from, to);
        }
        if let Some(t) = &self.tracked {
            // SAFETY: `to - from` bytes inside the mapping, just copied.
            t.refreshed(from, unsafe { std::slice::from_raw_parts(at, to - from) });
        }
        to - from
    }

    fn copy_keep(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let len = end - start;
        let total_pieces = len.div_ceil(KEEP_PIECE);
        let first_piece = (from - start) / KEEP_PIECE;
        let last_piece = (to - start).div_ceil(KEEP_PIECE);
        let aligned_full = from == start + first_piece * KEEP_PIECE
            && to == (start + last_piece * KEEP_PIECE).min(end);

        // Fast path when every piece in `[first_piece, last_piece)` is unknown
        // (e.g. initial load of a buffer): copy straight into `self.data` once
        // and hash in-place instead of staging through a scratch buffer.
        let all_unknown = {
            let mut sums = self.sums.lock().unwrap_or_else(|e| e.into_inner());
            if sums.is_empty() {
                sums.resize(total_pieces, 0);
                self.has_sums.store(true, Ordering::Release);
                true
            } else {
                sums[first_piece..last_piece].iter().all(|&s| s == 0)
            }
        };
        if all_unknown && aligned_full {
            let copied = self.copy_direct(from, to);
            let mut sums = self.sums.lock().unwrap_or_else(|e| e.into_inner());
            for (k, slot) in sums
                .iter_mut()
                .enumerate()
                .take(last_piece)
                .skip(first_piece)
            {
                let p_start = start + k * KEEP_PIECE;
                let p_end = (p_start + KEEP_PIECE).min(end);
                // SAFETY: `[p_start, p_end)` is inside the mapping and was just copied.
                let slice = unsafe {
                    std::slice::from_raw_parts(self.data.add(p_start - start), p_end - p_start)
                };
                *slot = piece_hash(slice);
            }
            return copied;
        }

        let mut copied = 0usize;
        let mut changed_runs: Vec<(usize, usize)> = Vec::new();
        SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let mut chunk_first = first_piece;
            while chunk_first < last_piece {
                let chunk_last = (chunk_first + KEEP_CHUNK_PIECES).min(last_piece);
                let read_from = start + chunk_first * KEEP_PIECE;
                let read_to = (start + chunk_last * KEEP_PIECE).min(end);
                let read_len = read_to - read_from;
                if scratch.len() < read_len {
                    scratch.resize(read_len, 0);
                }
                let buf = &mut scratch[..read_len];
                crate::host::copy_mapped(buf.as_mut_ptr(), read_from as *const u8, read_len, false);

                changed_runs.clear();
                {
                    let mut sums = self.sums.lock().unwrap_or_else(|e| e.into_inner());
                    for (k, slot) in sums
                        .iter_mut()
                        .enumerate()
                        .take(chunk_last)
                        .skip(chunk_first)
                    {
                        let p_start = start + k * KEEP_PIECE;
                        let p_end = (p_start + KEEP_PIECE).min(end);
                        let piece = &buf[p_start - read_from..p_end - read_from];
                        let h = piece_hash(piece);
                        if *slot == h {
                            continue;
                        }
                        let a = p_start.max(from);
                        let b = p_end.min(to);
                        if a == p_start && b == p_end {
                            *slot = h;
                        } else {
                            // Partial piece refresh: keep the piece invalidated so a
                            // later full refresh picks up bytes outside `[a, b)`.
                            *slot = 0;
                        }
                        match changed_runs.last_mut() {
                            Some((_, run_end)) if *run_end == a => *run_end = b,
                            _ => changed_runs.push((a, b)),
                        }
                    }
                }

                for &(run_from, run_to) in &changed_runs {
                    let n = run_to - run_from;
                    let src = &buf[run_from - read_from..run_to - read_from];
                    // SAFETY: `[run_from, run_to)` is inside `[start, end)`.
                    let dst = unsafe { self.data.add(run_from - start) };
                    // SAFETY: non-overlapping scratch buffer and mapped shadow.
                    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, n) };
                    if self.has_widened.load(Ordering::Acquire) {
                        self.refresh_widened(run_from, run_to);
                    }
                    if let Some(t) = &self.tracked {
                        t.refreshed(run_from, src);
                    }
                    copied += n;
                }
                chunk_first = chunk_last;
            }
        });
        copied
    }

    /// Updates baseline hashes for pieces in `[from, to)` whose host bytes now
    /// match title memory after a GPU copy-back. Complete pieces inside
    /// `[from, to)` take the hash of `self.data`; partial edge pieces are
    /// cleared to `0` so a later refresh re-checks them safely.
    fn sync_sums_from_host(&self, from: usize, to: usize) {
        if !self.has_sums.load(Ordering::Acquire) {
            return;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return;
        }
        let first_piece = (from - start) / KEEP_PIECE;
        let last_piece = (to - start).div_ceil(KEEP_PIECE);
        let mut sums = self.sums.lock().unwrap_or_else(|e| e.into_inner());
        if sums.is_empty() {
            return;
        }
        for (k, slot) in sums
            .iter_mut()
            .enumerate()
            .take(last_piece)
            .skip(first_piece)
        {
            let p_start = start + k * KEEP_PIECE;
            let p_end = (p_start + KEEP_PIECE).min(end);
            if p_start >= from && p_end <= to {
                // SAFETY: `[p_start, p_end)` is inside the mapping and the
                // caller holds `widened_source` after GPU completion.
                let slice = unsafe {
                    std::slice::from_raw_parts(self.data.add(p_start - start), p_end - p_start)
                };
                *slot = piece_hash(slice);
            } else {
                *slot = 0;
            }
        }
    }

    /// Clears baseline hashes for every 256-byte piece overlapping `[from, to)`
    /// so the next refresh copies title memory unconditionally there.
    fn forget_sums(&self, from: usize, to: usize) {
        if !self.has_sums.load(Ordering::Acquire) {
            return;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return;
        }
        let first_piece = (from - start) / KEEP_PIECE;
        let last_piece = (to - start).div_ceil(KEEP_PIECE);
        let mut sums = self.sums.lock().unwrap_or_else(|e| e.into_inner());
        if sums.is_empty() {
            return;
        }
        let hi = last_piece.min(sums.len());
        if first_piece < hi {
            sums[first_piece..hi].fill(0);
        }
    }
}

impl Drop for Shadow {
    fn drop(&mut self) {
        if crate::release_exact::enabled() {
            // `TARPON_GPU_RELEASE_EXACT=1`: the run of the shared buffer
            // and the mark bits go back only once the work that may still
            // read or write them is done (`crate::host::retire_any`), not
            // while a submission prepared or in the air has them in its
            // tables, so no copy made next is written over them.
            if let Some(base) = self.marks {
                marks().owners.remove(&base);
            }
            if self.slice.is_none() {
                crate::host::retire(self.buffer.clone());
            }
            if self.slice.is_some() || self.marks.is_some() {
                crate::host::retire_any(GivenBack {
                    slice: self.slice,
                    marks: self.marks.map(|base| (base, pages(self.start, self.len))),
                });
            }
            return;
        }
        if let Some(slice) = self.slice {
            arena().give_back(slice);
        } else {
            crate::host::retire(self.buffer.clone());
        }
        if let Some(base) = self.marks {
            let mut m = marks();
            m.owners.remove(&base);
            m.give_back(base, pages(self.start, self.len));
        }
    }
}

/// What a dropped copy gives back, after the work that may still use it
/// (`TARPON_GPU_RELEASE_EXACT=1`): its run of the shared buffer and its
/// mark bits.
struct GivenBack {
    slice: Option<Slice>,
    marks: Option<(u32, u32)>,
}

impl Drop for GivenBack {
    fn drop(&mut self) {
        if let Some(slice) = self.slice {
            arena().give_back(slice);
        }
        if let Some((base, pages)) = self.marks {
            marks().give_back(base, pages);
        }
    }
}

impl Drop for Widened {
    fn drop(&mut self) {
        // A widened view has no run of its own and was released the instant
        // its last owner went, with no `bury_lag` as a copy has
        // (`TARPON_GPU_RELEASE_EXACT=1`, and `TARPON_INPLACE_KEEP_EXACT`
        // for in-place copies left to their marks, whose views flights in
        // the air may still read): its buffer now waits like theirs.
        if crate::release_exact::enabled() || crate::host::inplace_keep_exact() > 0 {
            crate::host::retire(self.buffer.clone());
        }
    }
}

/// The 64 KiB title pages `[start, start + len)` touches.
fn pages(start: u64, len: u64) -> u32 {
    ((start + len.max(1) - 1) >> 16).saturating_sub(start >> 16) as u32 + 1
}

/// The bits of the buffer views' written-pages bitmap (`tarpon_shader::
/// emit`, "Write marks"): a run per tracked copy, a bit per title page it
/// touches, for as long as it lives.
#[derive(Default)]
struct Marks {
    /// Free runs below `end`, by first bit: their length.
    free: BTreeMap<u32, u32>,
    /// Bits handed out at some time: those past it are clear.
    end: u32,
    /// The copy holding each run, by its first bit.
    owners: BTreeMap<u32, std::sync::Weak<Shadow>>,
}

static MARKS: Mutex<Marks> = Mutex::new(Marks {
    free: BTreeMap::new(),
    end: 0,
    owners: BTreeMap::new(),
});

/// The copies owning write-mark bits, as weak references taken under the
/// marks' lock and handed out after it is let go: a copy upgraded from one
/// whose last other reference goes meanwhile is dropped by the caller, and
/// its drop takes the marks' lock again (`Shadow::drop`), which is not
/// reentrant.
fn owner_refs() -> Vec<std::sync::Weak<Shadow>> {
    marks().owners.values().cloned().collect()
}

/// The host copies that own write-mark bits: what shaders writing through
/// views can reach at all (the `TARPON_PREP_AHEAD` probe).
pub(crate) fn mark_owners() -> std::collections::HashSet<usize> {
    owner_refs()
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .map(|s| Arc::as_ptr(&s) as usize)
        .collect()
}

/// [`mark_owners`], each with its memory (start, bytes):
/// `TARPON_PREP_AHEAD=ranges` keeps a preparation off all of it while a
/// flight marking its writes is in the air.
pub(crate) fn mark_owner_extents() -> Vec<(usize, usize, usize, bool)> {
    let mut seen = std::collections::HashSet::new();
    // As in `mark_owners`: upgraded after the lock is let go.
    owner_refs()
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
        .map(|s| {
            (
                Arc::as_ptr(&s) as usize,
                s.start as usize,
                s.len as usize,
                s.is_aliased() && !s.has_widened(),
            )
        })
        .collect()
}

fn marks() -> std::sync::MutexGuard<'static, Marks> {
    MARKS.lock().unwrap_or_else(|e| e.into_inner())
}

impl Marks {
    /// A run of `n` bits: its first. None when the bitmap is full (the last
    /// bit takes the marks of offsets past it, so it is never handed out).
    fn take(&mut self, n: u32) -> Option<u32> {
        if let Some((&at, &len)) = self.free.iter().find(|&(_, &len)| len >= n) {
            self.free.remove(&at);
            if len > n {
                self.free.insert(at + n, len - n);
            }
            return Some(at);
        }
        if self.end + n < tarpon_shader::emit::VIEW_WRITE_BITS {
            self.end += n;
            return Some(self.end - n);
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no bits left in the views' written-pages bitmap: copies made now declare their shaders' writes"));
        None
    }

    /// The run of `n` bits at `at` is free again (joined to its neighbours).
    fn give_back(&mut self, mut at: u32, mut n: u32) {
        if let Some((&before, &len)) = self.free.range(..at).next_back()
            && before + len == at
        {
            self.free.remove(&before);
            (at, n) = (before, n + len);
        }
        if let Some(len) = self.free.remove(&(at + n)) {
            n += len;
        }
        self.free.insert(at, n);
    }
}

/// The buffer views' written-pages bitmap: the buffer, its mapping (bits
/// as dwords) and host GPU address.
struct Bitmap {
    _buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: D3D12 resources are free-threaded; the mapping is read and cleared
// only between submissions, which run one at a time.
unsafe impl Send for Bitmap {}
// SAFETY: as above.
unsafe impl Sync for Bitmap {}

/// The two bitmaps of [`bitmap`], each made when first asked for.
static BITMAPS: [std::sync::OnceLock<Option<Bitmap>>; 2] =
    [const { std::sync::OnceLock::new() }; 2];

/// The bitmap of other shaders, or (`memory`) of shaders that use title
/// memory, whose marks go back only while it is not withheld
/// (`crate::memory::withholding`).
fn bitmap(memory: bool) -> Option<&'static Bitmap> {
    BITMAPS[usize::from(memory)]
        .get_or_init(|| {
            // Written pages, then one read mark per heap index, then the lock
            // words of emulated 64-bit atomics.
            let bytes = u64::from(tarpon_shader::emit::VIEW_WRITES_BYTES);
            let (buffer, data) = host()?.shared_buffer(bytes)?;
            crate::host::name(&buffer, || "views' written pages and read slots".into());
            // SAFETY: our mapped buffer of `bytes` bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some(Bitmap {
                _buffer: buffer,
                data: data as usize,
                gpu,
            })
        })
        .as_ref()
}

/// The host GPU address of the buffer views' written-pages bitmap, for the
/// root UAV of shaders that mark their writes (`memory`: shaders that use
/// title memory, see [`bitmap`]).
pub(crate) fn view_writes(memory: bool) -> Option<u64> {
    bitmap(memory).map(|b| b.gpu)
}

/// Frees the lock words of emulated 64-bit atomics (`tarpon_shader::emit`,
/// "Atomic locks") in the bitmaps made so far, after a submission the host
/// GPU ended: a lane that held a lock when its shader was cut short never
/// frees it, and every later atomic on that lock would wait out its bound
/// and go on without it (#240). Returns how many were taken. No submission
/// runs then, so no lane holds one.
pub(crate) fn free_atomic_locks() -> usize {
    let dwords = (tarpon_shader::emit::VIEW_WRITES_BYTES / 4) as usize;
    BITMAPS
        .iter()
        .filter_map(|b| b.get()?.as_ref())
        .map(|b| {
            // SAFETY: the mapped buffer of `dwords` dwords; the GPU is done
            // with it (one submission runs at a time, and none runs now).
            let words = unsafe { std::slice::from_raw_parts_mut(b.data as *mut u32, dwords) };
            free_locks(words)
        })
        .sum()
}

/// Clears the lock words in `words`, a bitmap buffer's dwords, leaving the
/// written pages and read marks before them and the give-up count after
/// them. Returns how many were taken.
fn free_locks(words: &mut [u32]) -> usize {
    let first = (tarpon_shader::emit::ATOMIC_LOCKS_AT / 4) as usize;
    let locks = &mut words[first..first + tarpon_shader::emit::ATOMIC_LOCKS as usize];
    let taken = locks.iter().filter(|&&w| w != 0).count();
    locks.fill(0);
    taken
}

/// After a submission: how many lanes gave up waiting for a 64-bit
/// atomic's lock since the last call and went on without it, so that their
/// updates may be lost (`tarpon_shader::emit`, "Atomic locks"; #240). The
/// counts are cleared.
pub(crate) fn take_gave_up() -> u64 {
    let dwords = (tarpon_shader::emit::VIEW_WRITES_BYTES / 4) as usize;
    BITMAPS
        .iter()
        .filter_map(|b| b.get()?.as_ref())
        .map(|b| {
            // SAFETY: the mapped buffer of `dwords` dwords; the GPU is done
            // with it (one submission runs at a time, and none runs now).
            let words = unsafe { std::slice::from_raw_parts_mut(b.data as *mut u32, dwords) };
            take_count(words)
        })
        .sum()
}

/// Takes the give-up count from `words`, a bitmap buffer's dwords.
fn take_count(words: &mut [u32]) -> u64 {
    u64::from(std::mem::take(
        &mut words[(tarpon_shader::emit::ATOMIC_LOCKS_GAVE_UP_AT / 4) as usize],
    ))
}

/// Returns an already-initialized bitmap without lazily allocating one.
fn existing_bitmap(memory: bool) -> Option<&'static Bitmap> {
    BITMAPS[usize::from(memory)].get()?.as_ref()
}

/// Heap slots whose texture views shaders read: the marks seen so far (a
/// slot's stays set in the bitmap until [`forget_read`]), and the slots to
/// clear at the next [`take_reads`].
static READS: Mutex<(Vec<u64>, Vec<u32>)> = Mutex::new((Vec::new(), Vec::new()));

/// Extracts set bits from `fresh` starting at bit `base` into `out`.
#[inline]
fn push_set_bits64(mut fresh: u64, base: u32, out: &mut Vec<u32>) {
    while fresh != 0 {
        out.push(base + fresh.trailing_zeros());
        fresh &= fresh - 1;
    }
}

/// After a submission: the heap slots its shaders first read texture views
/// at (`tarpon_shader::emit`, "Read marks"), each once until
/// [`forget_read`]. Clears the slots forgotten since first.
#[cfg(test)]
pub(crate) fn take_reads() -> Vec<u32> {
    take_reads_for(tarpon_shader::emit::HEAP_VIEWS, true)
}

/// Like [`take_reads`], bounded to `[0, max_slots)` and scanning the
/// title-memory bitmap only when `scan_memory` is set (forgotten slots are
/// always cleared from both bitmaps).
pub(crate) fn take_reads_for(max_slots: u32, scan_memory: bool) -> Vec<u32> {
    const {
        assert!(cfg!(target_endian = "little"));
        assert!(tarpon_shader::emit::HEAP_VIEWS.is_multiple_of(64));
        assert!(tarpon_shader::emit::VIEW_READS.is_multiple_of(64));
    }
    let total_words64 = (tarpon_shader::emit::HEAP_VIEWS / 64) as usize;
    let first64 = (tarpon_shader::emit::VIEW_READS / 64) as usize;
    let b0 = existing_bitmap(false);
    let b1 = existing_bitmap(true);
    if b0.is_none() && b1.is_none() {
        return Vec::new();
    }
    let mut slice0 = b0.map(|b| {
        debug_assert_eq!(b.data % align_of::<u64>(), 0);
        // SAFETY: `b.data` is page-aligned (`shared_buffer`), `VIEW_READS` and
        // `HEAP_VIEWS` are multiples of 64 bits, and the GPU is idle between
        // submissions while `Host::submitted` is held.
        unsafe { std::slice::from_raw_parts_mut((b.data as *mut u64).add(first64), total_words64) }
    });
    let mut slice1 = b1.map(|b| {
        debug_assert_eq!(b.data % align_of::<u64>(), 0);
        // SAFETY: as above for the title-memory bitmap.
        unsafe { std::slice::from_raw_parts_mut((b.data as *mut u64).add(first64), total_words64) }
    });
    let clamped_slots = max_slots.min(tarpon_shader::emit::HEAP_VIEWS);
    let scan_words = (clamped_slots as usize).div_ceil(64);
    let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
    let (seen, forgotten) = &mut *reads;
    if seen.len() < scan_words {
        seen.resize(scan_words, 0);
    }
    for slot in forgotten.drain(..) {
        let w = (slot / 64) as usize;
        let bit = 1u64 << (slot % 64);
        if w < total_words64 {
            if let Some(m) = slice0.as_deref_mut() {
                m[w] &= !bit;
            }
            if let Some(m) = slice1.as_deref_mut() {
                m[w] &= !bit;
            }
            if w < seen.len() {
                seen[w] &= !bit;
            }
        }
    }
    if scan_words == 0 {
        return Vec::new();
    }
    let tail_rem = clamped_slots % 64;
    let last_mask = if tail_rem == 0 {
        u64::MAX
    } else {
        (1u64 << tail_rem) - 1
    };
    let seen_scan = &mut seen[..scan_words];
    let mut new = Vec::new();
    match (
        slice0.as_deref(),
        if scan_memory { slice1.as_deref() } else { None },
    ) {
        (Some(m0), Some(m1)) => {
            let full_words = if tail_rem == 0 {
                scan_words
            } else {
                scan_words - 1
            };
            let (s_chunks, s_rem) = seen_scan[..full_words].as_chunks_mut::<4>();
            let (m0_chunks, m0_rem) = m0[..full_words].as_chunks::<4>();
            let (m1_chunks, m1_rem) = m1[..full_words].as_chunks::<4>();
            for (ci, ((sc, c0), c1)) in s_chunks
                .iter_mut()
                .zip(m0_chunks)
                .zip(m1_chunks)
                .enumerate()
            {
                let d0 = (c0[0] | c1[0]) & !sc[0];
                let d1 = (c0[1] | c1[1]) & !sc[1];
                let d2 = (c0[2] | c1[2]) & !sc[2];
                let d3 = (c0[3] | c1[3]) & !sc[3];
                if (d0 | d1 | d2 | d3) != 0 {
                    let base = (ci * 4) as u32 * 64;
                    if d0 != 0 {
                        sc[0] |= d0;
                        push_set_bits64(d0, base, &mut new);
                    }
                    if d1 != 0 {
                        sc[1] |= d1;
                        push_set_bits64(d1, base + 64, &mut new);
                    }
                    if d2 != 0 {
                        sc[2] |= d2;
                        push_set_bits64(d2, base + 128, &mut new);
                    }
                    if d3 != 0 {
                        sc[3] |= d3;
                        push_set_bits64(d3, base + 192, &mut new);
                    }
                }
            }
            let rem_base = s_chunks.len() * 4;
            for (i, ((s, &a), &b)) in s_rem.iter_mut().zip(m0_rem).zip(m1_rem).enumerate() {
                let d = (a | b) & !*s;
                if d != 0 {
                    *s |= d;
                    push_set_bits64(d, (rem_base + i) as u32 * 64, &mut new);
                }
            }
            if tail_rem != 0 {
                let w = scan_words - 1;
                let d = (m0[w] | m1[w]) & last_mask & !seen_scan[w];
                if d != 0 {
                    seen_scan[w] |= d;
                    push_set_bits64(d, w as u32 * 64, &mut new);
                }
            }
        }
        (Some(m), None) | (None, Some(m)) => {
            let full_words = if tail_rem == 0 {
                scan_words
            } else {
                scan_words - 1
            };
            let (s_chunks, s_rem) = seen_scan[..full_words].as_chunks_mut::<4>();
            let (m_chunks, m_rem) = m[..full_words].as_chunks::<4>();
            for (ci, (sc, cm)) in s_chunks.iter_mut().zip(m_chunks).enumerate() {
                let d0 = cm[0] & !sc[0];
                let d1 = cm[1] & !sc[1];
                let d2 = cm[2] & !sc[2];
                let d3 = cm[3] & !sc[3];
                if (d0 | d1 | d2 | d3) != 0 {
                    let base = (ci * 4) as u32 * 64;
                    if d0 != 0 {
                        sc[0] |= d0;
                        push_set_bits64(d0, base, &mut new);
                    }
                    if d1 != 0 {
                        sc[1] |= d1;
                        push_set_bits64(d1, base + 64, &mut new);
                    }
                    if d2 != 0 {
                        sc[2] |= d2;
                        push_set_bits64(d2, base + 128, &mut new);
                    }
                    if d3 != 0 {
                        sc[3] |= d3;
                        push_set_bits64(d3, base + 192, &mut new);
                    }
                }
            }
            let rem_base = s_chunks.len() * 4;
            for (i, (s, &a)) in s_rem.iter_mut().zip(m_rem).enumerate() {
                let d = a & !*s;
                if d != 0 {
                    *s |= d;
                    push_set_bits64(d, (rem_base + i) as u32 * 64, &mut new);
                }
            }
            if tail_rem != 0 {
                let w = scan_words - 1;
                let d = m[w] & last_mask & !seen_scan[w];
                if d != 0 {
                    seen_scan[w] |= d;
                    push_set_bits64(d, w as u32 * 64, &mut new);
                }
            }
        }
        (None, None) => {}
    }
    new
}

/// The heap slots shaders read texture views at since the last call (both
/// bitmaps), whose marks are cleared: what the title used (eviction stamps,
/// `crate::resource::evict`). Between submissions, after [`take_reads`]
/// has seen every mark: its own record of slots seen keeps a slot read
/// again from being reported as new.
pub(crate) fn reads_since() -> Vec<u32> {
    const {
        assert!(cfg!(target_endian = "little"));
        assert!(tarpon_shader::emit::HEAP_VIEWS.is_multiple_of(64));
        assert!(tarpon_shader::emit::VIEW_READS.is_multiple_of(64));
    }
    let words64 = (tarpon_shader::emit::HEAP_VIEWS / 64) as usize;
    let first64 = (tarpon_shader::emit::VIEW_READS / 64) as usize;
    let mut slots = Vec::new();
    for b in [false, true].into_iter().filter_map(existing_bitmap) {
        debug_assert_eq!(b.data % align_of::<u64>(), 0);
        // SAFETY: the mapped bitmap's read marks (8-byte aligned); no submission runs.
        let bits =
            unsafe { std::slice::from_raw_parts_mut((b.data as *mut u64).add(first64), words64) };
        let (chunks, rem) = bits.as_chunks_mut::<4>();
        for (ci, chunk) in chunks.iter_mut().enumerate() {
            if (chunk[0] | chunk[1] | chunk[2] | chunk[3]) == 0 {
                continue;
            }
            let base = (ci * 4) as u32 * 64;
            for (off, word) in chunk.iter_mut().enumerate() {
                if *word != 0 {
                    let x = std::mem::take(word);
                    push_set_bits64(x, base + off as u32 * 64, &mut slots);
                }
            }
        }
        let rem_base = chunks.len() * 4;
        for (off, word) in rem.iter_mut().enumerate() {
            if *word != 0 {
                let x = std::mem::take(word);
                push_set_bits64(x, (rem_base + off) as u32 * 64, &mut slots);
            }
        }
    }
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// Heap slot `slot` now holds a texture view left null: its next read is
/// marked again.
pub(crate) fn forget_read(slot: u32) {
    READS.lock().unwrap_or_else(|e| e.into_inner()).1.push(slot);
}

/// Whether a slot was left null since the read marks were last taken
/// ([`forget_read`]; its mark is cleared at the next [`take_reads_for`]).
/// `TARPON_MARKS_BEHIND` launches no marking flight behind one in the air
/// then: the take after both would clear the later one's read of it too,
/// which the take at the earlier one's landing leaves to its own. Not
/// while no bitmap was made: no shader marks a read then, and no take
/// clears anything.
pub(crate) fn forgets_pending() -> bool {
    (existing_bitmap(false).is_some() || existing_bitmap(true).is_some())
        && !READS.lock().unwrap_or_else(|e| e.into_inner()).1.is_empty()
}

/// Batched [`forget_read`] under one hold of the read-marks lock.
pub(crate) fn forget_reads(slots: &[u32]) {
    if slots.is_empty() {
        return;
    }
    READS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .1
        .extend_from_slice(slots);
}

/// After a submission: every page its shaders marked as written through
/// views goes back ([`Shadow::copy_back_marked`]), but for pages in
/// `withheld` (ranges of copies that lists whose writes stay out of title
/// memory declared) and, with `memory_withheld`, pages that shaders using
/// title memory marked; the bitmaps are cleared. Before the copy-backs of
/// declared ranges, which disarm the copies.
// shortcut: marks do not tell lists apart: a page that a withheld list and
// another both wrote through views goes back unless the withheld list
// declared it.
pub(crate) const PARALLEL_REFRESH_MIN_BYTES: usize = 512 << 10;

/// `TARPON_REFRESH_PARALLEL_MIN_KB=<n>` (default 512): the bytes a refresh
/// batch needs before its copies run on several threads. Smaller values
/// parallelise the many small batches too (same code path, same bytes).
pub(crate) fn parallel_refresh_min_bytes() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("TARPON_REFRESH_PARALLEL_MIN_KB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(PARALLEL_REFRESH_MIN_BYTES, |kb| (kb << 10).max(1))
    })
}
pub(crate) const PARALLEL_COPY_BACK_MIN_BYTES: usize = 64 << 10;

fn parallel_copies_enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

pub(crate) fn parallel_copies_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        parallel_copies_enabled_value(std::env::var_os("TARPON_PARALLEL_COPIES").as_deref())
    })
}

/// Whether `(start, len)` ranges are pairwise disjoint.
#[cfg(test)]
pub(crate) fn ranges_disjoint(ranges: &[(u64, u64)]) -> bool {
    spans_disjoint(
        ranges
            .iter()
            .map(|&(start, len)| (start, start.saturating_add(len)))
            .collect(),
    )
}

fn spans_disjoint(mut spans: Vec<(u64, u64)>) -> bool {
    spans.sort_unstable();
    spans.windows(2).all(|w| w[0].1 <= w[1].0)
}

/// Copy-back workers must own different watch pages. Distinct virtual pages
/// may still share backing memory, so ranges with a reported alias stay serial.
pub(crate) fn copy_back_ranges_disjoint(ranges: &[(u64, u64)]) -> bool {
    let page = PAGE as u64;
    let spans = ranges
        .iter()
        .filter(|&&(_, len)| len != 0)
        .map(|&(start, len)| (start / page, start.saturating_add(len).div_ceil(page)));
    spans_disjoint(spans.collect())
        && !ranges
            .iter()
            .any(|&(start, len)| len != 0 && crate::watch::aliased(start as usize, len as usize))
}

#[cfg(test)]
thread_local! {
    static MARKED_COPY_BACK_PARALLEL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Marks the page of title address `address` of `copy` written, as a
/// shader's store through a view of the copy does (tests): its bit in the
/// bitmap of other shaders, read by [`copy_back_marks`] at the landing.
/// False where writes through the copy are not marked.
#[cfg(test)]
pub(crate) fn mark_written_for_test(copy: &Shadow, address: u64) -> bool {
    let (Some((bit, _)), Some(b)) = (copy.mark_entry(address), bitmap(false)) else {
        return false;
    };
    let bits = b.data as *mut u32;
    // SAFETY: a dword of the mapped bitmap (`mark_entry` gives bits inside it).
    unsafe { *bits.add(bit as usize / 32) |= 1 << (bit % 32) };
    true
}

/// Records into `list` the GPU store that marks the page of title address
/// `address` of `copy` written, as a shader's store through a view of the
/// copy does (tests: the mark is set when the list runs, not before). The
/// dword it stores holds this bit only, so no other bit of its word may be
/// set when it runs. False where writes through the copy are not marked.
#[cfg(test)]
pub(crate) fn mark_written_on_gpu_for_test(
    host: &crate::host::Host,
    list: &HostList,
    copy: &Shadow,
    address: u64,
) -> bool {
    let (Some((bit, _)), Some(b)) = (copy.mark_entry(address), bitmap(false)) else {
        return false;
    };
    let Some((src, ptr)) = host.upload_buffer(64) else {
        return false;
    };
    // SAFETY: a mapped 64-byte upload buffer.
    unsafe { ptr.cast::<u32>().write_volatile(1 << (bit % 32)) };
    crate::backend::HostCommands::copy_buffer(
        list,
        &b._buffer,
        u64::from(bit / 32) * 4,
        &src,
        0,
        4,
    );
    list.keep(&src);
    true
}

/// The owners of the mark bits `ns`, each with its first bit and the bits
/// of `ns` it owns (a run per owner as `ns` comes): weak references taken
/// under the marks' lock, upgraded after it is let go. Whatever the caller
/// does with the copies then (`memory::drop_withheld`, which after a missed
/// submission reaches `watch::retake` and so `forget_range` and `LOOSE`,
/// and the copies' drops) happens outside it: a thread making a loose
/// window holds `LOOSE` and asks for the marks' lock (`loose` ->
/// `Shadow::new`), and a copy's last drop takes it again (`Shadow::drop`),
/// which is not reentrant. Under it, the submission worker and a title
/// thread waited for each other for good.
fn owner_runs(ns: &[u32]) -> Vec<(Arc<Shadow>, u32, Vec<u32>)> {
    type Run = (u32, std::sync::Weak<Shadow>, Vec<u32>);
    let runs: Vec<Run> = {
        let m = marks();
        let mut runs: Vec<Run> = Vec::new();
        // The bits of the run being filled: its owner's first bit up to the
        // next owner's.
        let mut bounds: Option<std::ops::Range<u32>> = None;
        for &n in ns {
            if bounds.as_ref().is_some_and(|b| b.contains(&n))
                && let Some(run) = runs.last_mut()
            {
                run.2.push(n);
                continue;
            }
            bounds = None;
            let Some((&base, weak)) = m.owners.range(..=n).next_back() else {
                continue;
            };
            let next = m
                .owners
                .range(n.saturating_add(1)..)
                .next()
                .map_or(u32::MAX, |(&k, _)| k);
            bounds = Some(base..next);
            runs.push((base, weak.clone(), vec![n]));
        }
        runs
    };
    runs.into_iter()
        .filter_map(|(base, weak, ns)| Some((weak.upgrade()?, base, ns)))
        .collect()
}

/// The title pages of `copy`, whose mark bits start at `base`, that the
/// bits `ns` name (bits past its pages name none).
fn copy_pages(copy: &Shadow, base: u32, ns: Vec<u32>) -> impl Iterator<Item = usize> + use<> {
    let (count, first) = (pages(copy.start, copy.len), copy.start >> 16);
    ns.into_iter()
        .filter(move |&n| n - base < count)
        .map(move |n| ((first + u64::from(n - base)) << 16) as usize)
}

#[cfg(test)]
pub(crate) fn copy_back_marks(withheld: &[(Arc<Shadow>, usize, usize)], memory_withheld: bool) {
    copy_back_marks_for(withheld, memory_withheld, true);
}

/// `TARPON_MARKS_BEHIND`: a landing with a marking flight launched after
/// it still in the air reads the view-write bits without taking them (the
/// GPU may be setting the later flight's bits in the same words) and tells
/// the trackers of the pages set of memory read in place with no widened
/// views, the only memory the flights then in the air mark (no bytes move
/// for those). A host copy's page is left to the landing that takes the
/// bits ([`copy_back_marks_upto`]), which tells every page again and counts
/// each mark once. What a peek tells is a superset of what its flight
/// wrote: its own bits, all set once the GPU was done with it, and what
/// the later flight marked so far. Returns the pages told.
pub(crate) fn peek_marks() -> Vec<usize> {
    let words64 = (tarpon_shader::emit::VIEW_WRITE_BITS / 64) as usize;
    let used64 = (marks().end as usize).div_ceil(64).min(words64);
    let mut set = Vec::new();
    for b in [false, true].into_iter().filter_map(existing_bitmap) {
        // SAFETY: the mapped bitmap (8-byte aligned), read only: the GPU may
        // set bits meanwhile, which the take sees.
        let bits = unsafe { std::slice::from_raw_parts(b.data as *const u64, used64) };
        for (w, &word) in bits.iter().enumerate() {
            if word != 0 {
                // A bit set while this reads it is seen by the take.
                push_set_bits64(word, w as u32 * 64, &mut set);
            }
        }
    }
    if set.is_empty() {
        return Vec::new();
    }
    set.sort_unstable();
    set.dedup();
    let mut by_copy: Vec<(Arc<Shadow>, Vec<usize>)> = Vec::new();
    {
        let m = marks();
        for n in set {
            let Some((&base, copy)) = m.owners.range(..=n).next_back() else {
                continue;
            };
            let Some(copy) = copy.upgrade() else {
                continue;
            };
            let k = n - base;
            if k >= pages(copy.start, copy.len) || !copy.aliased || copy.has_widened() {
                continue;
            }
            let page = (((copy.start >> 16) + u64::from(k)) << 16) as usize;
            match by_copy.last_mut() {
                Some((last, list)) if Arc::ptr_eq(last, &copy) => list.push(page),
                _ => by_copy.push((copy, vec![page])),
            }
        }
    }
    let mut runs = Vec::new();
    let mut told = Vec::new();
    for (copy, list) in &by_copy {
        copy.collect_aliased_marked_runs(list, &mut runs);
        told.extend_from_slice(list);
    }
    if !runs.is_empty() {
        let _own = crate::watch::own_write(crate::watch::Own::CopyBack);
        crate::watch::notify_written_runs(&runs);
    }
    told
}

/// Tests: the pages every take of the view-write marks found marked
/// ([`copy_back_marks_upto`]), in order.
#[cfg(test)]
pub(crate) static TAKEN_MARKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

#[cfg(test)]
pub(crate) fn copy_back_marks_for(
    withheld: &[(Arc<Shadow>, usize, usize)],
    memory_withheld: bool,
    scan_memory: bool,
) {
    copy_back_marks_upto(withheld, memory_withheld, scan_memory, ALL);
}

/// [`copy_back_marks_for`] at the landing of fence value `landing` (the last
/// lander of the flights whose marks these are): what later flights armed
/// stays armed (`crate::pipeland::owners`).
pub(crate) fn copy_back_marks_upto(
    withheld: &[(Arc<Shadow>, usize, usize)],
    memory_withheld: bool,
    scan_memory: bool,
    landing: u64,
) {
    const {
        assert!(cfg!(target_endian = "little"));
        assert!(tarpon_shader::emit::VIEW_WRITE_BITS.is_multiple_of(64));
    }
    let (mut marked, mut held) = (Vec::new(), Vec::new());
    let words64 = (tarpon_shader::emit::VIEW_WRITE_BITS / 64) as usize;
    let used64 = (marks().end as usize).div_ceil(64).min(words64);
    for memory in [false, true] {
        if memory && !scan_memory {
            continue;
        }
        let Some(b) = existing_bitmap(memory) else {
            continue;
        };
        debug_assert_eq!(b.data % align_of::<u64>(), 0);
        // SAFETY: the mapped bitmap (8-byte aligned); the GPU is done with it
        // (one submission runs at a time).
        let bits = unsafe { std::slice::from_raw_parts_mut(b.data as *mut u64, words64) };
        // Marks of offsets past the bitmap land in its last bit, no copy's.
        if (bits[words64 - 1] & (1u64 << 63)) != 0 {
            bits[words64 - 1] &= !(1u64 << 63);
        }
        let into = if memory && memory_withheld {
            &mut held
        } else {
            &mut marked
        };
        let (chunks, rem) = bits[..used64].as_chunks_mut::<4>();
        for (ci, chunk) in chunks.iter_mut().enumerate() {
            if (chunk[0] | chunk[1] | chunk[2] | chunk[3]) == 0 {
                continue;
            }
            let base = (ci * 4) as u32 * 64;
            for (off, word) in chunk.iter_mut().enumerate() {
                if *word != 0 {
                    let x = std::mem::take(word);
                    push_set_bits64(x, base + off as u32 * 64, into);
                }
            }
        }
        let rem_base = chunks.len() * 4;
        for (off, word) in rem.iter_mut().enumerate() {
            if *word != 0 {
                let x = std::mem::take(word);
                push_set_bits64(x, (rem_base + off) as u32 * 64, into);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::MarkedUs);
    // Held back: dropped from the copies (`crate::memory::drop_withheld`),
    // after the marks' lock is let go (`owner_runs`).
    if !held.is_empty() {
        for (copy, base, ns) in owner_runs(&held) {
            for page in copy_pages(&copy, base, ns) {
                crate::memory::drop_withheld(page, PAGE);
            }
        }
    }
    if marked.is_empty() {
        return;
    }
    if scan_memory {
        marked.sort_unstable();
        marked.dedup();
    }
    // Group strictly-ascending mark bits by owner with a single `BTreeMap`
    // lookup and `Weak::upgrade` per shadow copy instead of per page
    // ([`owner_runs`], outside the marks' lock), splitting
    // non-aliased copies from aliased ones so non-aliased write-backs can run
    // in parallel without being serialized by an enclosing aliased heap and
    // aliased notifications coalesce into one `watch::GUARDS` batch.
    let mut shadow_by_copy: Vec<(Arc<Shadow>, Vec<usize>)> = Vec::new();
    let mut aliased_by_copy: Vec<(Arc<Shadow>, Vec<usize>)> = Vec::new();
    for (copy, base, ns) in owner_runs(&marked) {
        for page in copy_pages(&copy, base, ns) {
            crate::host::probe_marked(page, PAGE);
            #[cfg(test)]
            TAKEN_MARKS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(page);
            if withheld
                .iter()
                .any(|(c, a, len)| Arc::ptr_eq(c, &copy) && *a < page + PAGE && page < a + len)
            {
                continue;
            }
            let target = if copy.aliased {
                &mut aliased_by_copy
            } else {
                &mut shadow_by_copy
            };
            match target.last_mut() {
                Some((last, list)) if Arc::ptr_eq(last, &copy) => list.push(page),
                _ => target.push((copy.clone(), vec![page])),
            }
        }
    }
    // Notify trackers for aliased copies first (matching startup mark-bit order
    // where enclosing aliased heaps precede enclosed exact shadow copies): any
    // non-aliased shadow page also written through an enclosing aliased heap is
    // marked changed before `copy_back_marked` runs, so stale shadow bytes do
    // not overwrite aliased GPU writes or get dirtied immediately after `taken`.
    if !aliased_by_copy.is_empty() {
        let mut aliased_runs = Vec::new();
        #[cfg(feature = "diagnostics")]
        let mut aliased_pages = 0usize;
        for (copy, list) in aliased_by_copy {
            #[cfg(feature = "diagnostics")]
            {
                aliased_pages += list.len();
            }
            copy.collect_aliased_marked_runs(&list, &mut aliased_runs);
        }
        if !aliased_runs.is_empty() {
            let _own = crate::watch::own_write(crate::watch::Own::CopyBack);
            crate::watch::notify_written_runs(&aliased_runs);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::MarkedPages, aliased_pages as u64);
    }
    if !shadow_by_copy.is_empty() {
        let total_bytes: usize = shadow_by_copy
            .iter()
            .map(|(_, list)| list.len() * PAGE)
            .sum();
        let shadow_ranges: Vec<(u64, u64)> = shadow_by_copy
            .iter()
            .map(|(copy, _)| copy.range())
            .collect();
        let parallel = parallel_copies_enabled()
            && shadow_by_copy.len() >= 2
            && total_bytes >= PARALLEL_COPY_BACK_MIN_BYTES
            && copy_back_ranges_disjoint(&shadow_ranges);
        #[cfg(test)]
        MARKED_COPY_BACK_PARALLEL.with(|taken| taken.set(Some(parallel)));
        if parallel {
            let total_pages: usize = shadow_by_copy.iter().map(|(_, list)| list.len()).sum();
            let total_written = std::sync::atomic::AtomicUsize::new(0);
            crate::texture::in_parallel(shadow_by_copy.len(), |i| {
                let (copy, list) = &shadow_by_copy[i];
                let written = copy.copy_back_marked_upto(list, landing);
                total_written.fetch_add(written, Ordering::Relaxed);
            });
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::MarkedPages, total_pages as u64);
                crate::copystat::add(
                    crate::copystat::C::MarkedBytes,
                    total_written.into_inner() as u64,
                );
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (total_pages, total_written);
        } else {
            for (copy, list) in shadow_by_copy {
                let written = copy.copy_back_marked_upto(&list, landing);
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::MarkedPages, list.len() as u64);
                    crate::copystat::add(crate::copystat::C::MarkedBytes, written as u64);
                }
                #[cfg(not(feature = "diagnostics"))]
                let _ = written;
            }
        }
    } else {
        #[cfg(test)]
        MARKED_COPY_BACK_PARALLEL.with(|taken| taken.set(Some(false)));
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// Read by every draw's views (`find`) on the title's threads, at once.
static BUFFERS: RwLock<BTreeMap<(u64, usize), Entry>> = RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// Counts copies made and title buffers released: [`all`] may differ when
/// it changed.
static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The generation of [`all`]: read it before calling that.
pub(crate) fn generation() -> u64 {
    GENERATION.load(std::sync::atomic::Ordering::Acquire)
}

/// `TARPON_RT_PREENCODE`'s guard: what the encoding of a piece of
/// ray-tracing work reads of title memory (`external::rt_memory`: the copies,
/// by [`generation`]) and of how addresses resolve (the lookup epoch). The
/// piece's early command buffer stands only if this is the same at the launch.
pub(crate) fn rt_guard() -> u64 {
    generation().wrapping_mul(0x1_0000_0001) ^ LOOKUP_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

/// Epoch for [`find`]'s per-thread lookup cache; bumped on every change to
/// `BUFFERS`, `ALIASED`, or `LOOSE` (while holding that table's write lock).
static LOOKUP_EPOCH: AtomicU64 = AtomicU64::new(1);

/// Lookups made before are made again: what direct title memory shows at
/// two addresses, or which of it is direct, changed (`crate::direct`).
pub(crate) fn lookups_moved() {
    lookup_changed();
}

/// Validate a pre-resolved view against the same topology as the lookup cache.
pub(crate) fn lookup_epoch() -> u64 {
    LOOKUP_EPOCH.load(Ordering::Acquire)
}

fn lookup_changed() {
    LOOKUP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn changed() {
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
    lookup_changed();
}

/// The longest title buffer registered so far (it stays after the buffer is
/// released): a buffer starting further below an address than this cannot
/// hold it. Changed under `BUFFERS`' lock.
static MAX_SPAN: AtomicU64 = AtomicU64::new(0);

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let end = start.saturating_add(len);
    {
        let mut map = buffers();
        MAX_SPAN.fetch_max(len, Ordering::Relaxed);
        map.insert((start, resource), Entry { end, shadow: None });
        lookup_changed();
    }
    negative::punch_covered(start, end);
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let removed = {
        let mut map = buffers();
        let removed = map.remove(&(start, resource));
        match &removed {
            Some(Entry {
                shadow: Some(_), ..
            }) => changed(),
            Some(_) => lookup_changed(),
            None => {}
        }
        removed
    };
    if let Some(shadow) = removed.and_then(|entry| entry.shadow) {
        crate::bindless::forget_shadow(Arc::as_ptr(&shadow) as usize);
    }
}

/// The innermost entry holding `[address, end)`: the one starting closest
/// below `address` that reaches `end`, among those starting at most `span`
/// (the longest entry's length) below `end`. Big buffers hold many smaller
/// ones (a heap's placed buffers), so the one holding an address past
/// those can be any number of entries back.
///
/// The cost is the entries starting within `span` below `end`, which a
/// single very long buffer makes many: the lookup walks back until one
/// reaches `end`, where the old search stopped after 64 entries. It runs
/// under the buffers' lock on every lookup.
fn enclosing(
    map: &BTreeMap<(u64, usize), Entry>,
    span: u64,
    address: u64,
    end: u64,
) -> Option<(u64, usize)> {
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    map.range((lowest, 0)..=(address, usize::MAX))
        .rev()
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k)
}

/// Zero-copy title regions aliased onto host buffers (`crate::alias`), by start address.
static ALIASED: RwLock<BTreeMap<u64, Arc<Shadow>>> = RwLock::new(BTreeMap::new());
static ALIASED_SPAN: AtomicU64 = AtomicU64::new(0);
static ALIASED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn has_aliased_overlap(start: u64, end: u64) -> bool {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    let span = ALIASED_SPAN.load(Ordering::Relaxed);
    let lowest = start.saturating_sub(span);
    if map
        .range(lowest..=start)
        .rev()
        .any(|(&s, sh)| s + sh.len > start)
    {
        return true;
    }
    map.range(start..end).next().is_some()
}

/// The aliased zero-copy [`Shadow`] wholly covering `[start, end)`, if any.
pub(crate) fn find_aliased_covering(start: u64, end: u64) -> Option<Arc<Shadow>> {
    if end <= start || ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    find_covering_in_map(&map, ALIASED_SPAN.load(Ordering::Relaxed), start, end).cloned()
}

/// Whether title memory read in place ([`ALIASED`]) holds every byte of
/// `[start, end)`, in one buffer or in several side by side (direct title
/// memory registers a span's parts window by window, `crate::direct`):
/// what `crate::watch` guards for textures' trackers
/// (`TARPON_DIRECT_TEXTURES_TRACKED`). The regions do not overlap, so the
/// one holding an address is the last starting at or below it.
pub(crate) fn in_place_covers(start: u64, end: u64) -> bool {
    if end <= start || ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    let mut at = start;
    while at < end {
        match map.range(..=at).next_back() {
            Some((&s, sh)) if s.saturating_add(sh.len) > at => at = s.saturating_add(sh.len),
            _ => return false,
        }
    }
    true
}

/// Sorted, disjoint `(start, end, gpu)` tuples for every live zero-copy
/// `ALIASED` region, ready for `TarponTranslateHeapAhead` (`HeapRange`).
pub(crate) fn aliased_heap_ranges() -> Vec<(u64, u64, u64)> {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    let mut out: Vec<(u64, u64, u64)> = Vec::with_capacity(map.len());
    for (&start, sh) in map.iter() {
        let end = start.saturating_add(sh.len);
        if end <= start || sh.gpu == 0 {
            continue;
        }
        // `ALIASED` regions are non-overlapping; skip any unexpected overlap so
        // binary search in `heap_translate` stays strictly ordered and disjoint.
        if let Some(&(_, prev_end, _)) = out.last()
            && start < prev_end
        {
            continue;
        }
        out.push((start, end, sh.gpu));
    }
    out
}

/// Sorted, disjoint `(start, end, gpu)` tuples for every live copy of title
/// memory: the in-place buffers over the `ALIASED` regions and the host
/// copies of the title's buffers (their GPU addresses). Tuples are sorted by
/// `(start, end)` and a range starting inside an earlier one is dropped, so
/// the binary search in the translation kernels stays strictly ordered and
/// disjoint; an in-place buffer over a watched region wins over a host copy
/// of the same title range wherever they overlap.
pub(crate) fn copy_ranges() -> Vec<(u64, u64, u64)> {
    // `(start, in place first, end, gpu)`: sorted, an in-place buffer comes
    // before a host copy of the same title range.
    let mut tuples: Vec<(u64, u8, u64, u64)> = Vec::new();
    for (start, end, gpu) in aliased_heap_ranges() {
        tuples.push((start, 0, end, gpu));
    }
    let map = buffers_read();
    for entry in map.values() {
        let Some(shadow) = entry.shadow.as_ref() else {
            continue;
        };
        if shadow.gpu == 0 || shadow.len == 0 {
            continue;
        }
        tuples.push((shadow.start, 1, shadow.start + shadow.len, shadow.gpu));
    }
    drop(map);
    tuples.sort_unstable();
    let mut out: Vec<(u64, u64, u64)> = Vec::with_capacity(tuples.len());
    let mut prev_end = 0u64;
    for (start, _, end, gpu) in tuples {
        if start < prev_end {
            continue;
        }
        out.push((start, end, gpu));
        prev_end = end;
    }
    out
}
pub(crate) fn register_aliased(shadow: Arc<Shadow>) {
    let (start, end) = (shadow.start, shadow.start.saturating_add(shadow.len));
    {
        ALIASED_SPAN.fetch_max(shadow.len, Ordering::Relaxed);
        let mut map = ALIASED.write().unwrap_or_else(|e| e.into_inner());
        if map.insert(shadow.start, shadow).is_none() {
            ALIASED_COUNT.fetch_add(1, Ordering::Release);
        }
        changed();
    }
    negative::punch_covered(start, end);
}

pub(crate) fn unregister_aliased(start: u64) -> bool {
    let removed = {
        let mut map = ALIASED.write().unwrap_or_else(|e| e.into_inner());
        let removed = map.remove(&start);
        if removed.is_some() {
            ALIASED_COUNT.fetch_sub(1, Ordering::Release);
            changed();
        }
        removed
    };
    if let Some(shadow) = removed {
        crate::bindless::forget_shadow(Arc::as_ptr(&shadow) as usize);
        true
    } else {
        false
    }
}

pub(crate) enum CanonicalAlias {
    /// No physical alias page overlaps an existing in-place buffer.
    None,
    /// Every page of `[start, start + len)` maps contiguously onto
    /// `[canonical_start, canonical_start + len)` of `canonical`.
    Reuse(Arc<Shadow>, u64),
    /// At least one physical alias page overlaps an existing in-place buffer,
    /// but not contiguously within one canonical buffer: refuse to create a
    /// second GPU buffer over the same physical page (#221).
    Conflict,
}

fn find_covering_in_map(
    map: &BTreeMap<u64, Arc<Shadow>>,
    span: u64,
    address: u64,
    end: u64,
) -> Option<&Arc<Shadow>> {
    if map.is_empty() {
        return None;
    }
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    map.range(lowest..=address)
        .rev()
        .find(|(_, s)| s.start + s.len >= end)
        .map(|(_, s)| s)
}

fn has_overlap_in_map(map: &BTreeMap<u64, Arc<Shadow>>, span: u64, start: u64, end: u64) -> bool {
    let lowest = start.saturating_sub(span);
    if map
        .range(lowest..=start)
        .rev()
        .any(|(&s, sh)| s + sh.len > start)
    {
        return true;
    }
    map.range(start..end).next().is_some()
}

pub(crate) fn canonical_aliased(start: u64, len: u64) -> CanonicalAlias {
    let page = crate::watch::PAGE;
    if len == 0
        || ALIASED_COUNT.load(Ordering::Acquire) == 0
        || !crate::watch::aliased(start as usize, len as usize)
    {
        return CanonicalAlias::None;
    }
    let links = crate::watch::alias_links(start as usize, len as usize);
    if links.is_empty() {
        return CanonicalAlias::None;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    let span = ALIASED_SPAN.load(Ordering::Relaxed);
    let any_overlap = links.iter().any(|(_, others)| {
        others.iter().any(|&p| {
            let p_start = (p * page) as u64;
            has_overlap_in_map(&map, span, p_start, p_start + page as u64)
        })
    });
    if !any_overlap {
        return CanonicalAlias::None;
    }
    let page_count = (len as usize) / page;
    let first_page = (start as usize) / page;
    if links.len() == page_count
        && links
            .iter()
            .enumerate()
            .all(|(k, (p, _))| *p == first_page + k)
    {
        for &target0 in &links[0].1 {
            let canonical_start = (target0 * page) as u64;
            let Some(canonical) =
                find_covering_in_map(&map, span, canonical_start, canonical_start + len)
            else {
                continue;
            };
            if (1..page_count).all(|k| links[k].1.contains(&(target0 + k))) {
                return CanonicalAlias::Reuse(canonical.clone(), canonical_start);
            }
        }
    }
    CanonicalAlias::Conflict
}

fn find_aliased(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    find_covering_in_map(&map, ALIASED_SPAN.load(Ordering::Relaxed), address, end).cloned()
}

/// Number of sets in the per-thread 2-way lookup cache (power of two).
const LOOKUP_SETS: usize = 2048;

#[derive(Default)]
struct LookupSlot {
    address: u64,
    end: u64,
    shadow: std::sync::Weak<Shadow>,
}

struct LookupCache {
    epoch: u64,
    dirty: bool,
    slots: Box<[[LookupSlot; 2]]>,
}

impl LookupCache {
    fn new(epoch: u64) -> Self {
        let slots = std::iter::repeat_with(|| [LookupSlot::default(), LookupSlot::default()])
            .take(LOOKUP_SETS)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            epoch,
            dirty: false,
            slots,
        }
    }

    fn clear_if_stale(&mut self, epoch: u64) {
        if self.epoch != epoch {
            if self.dirty {
                for pair in &mut self.slots {
                    *pair = [LookupSlot::default(), LookupSlot::default()];
                }
                self.dirty = false;
            }
            self.epoch = epoch;
        }
    }

    fn get(&mut self, epoch: u64, address: u64, end: u64) -> Option<Arc<Shadow>> {
        if self.epoch != epoch {
            self.clear_if_stale(epoch);
            return None;
        }
        let pair = &mut self.slots[lookup_set(address, end)];
        for way in 0..2 {
            if pair[way].address == address && pair[way].end == end {
                if let Some(shadow) = pair[way].shadow.upgrade() {
                    if way == 1 {
                        pair.swap(0, 1);
                    }
                    return Some(shadow);
                }
                pair[way] = LookupSlot::default();
            }
        }
        None
    }

    fn insert(&mut self, epoch: u64, address: u64, end: u64, shadow: &Arc<Shadow>) {
        self.clear_if_stale(epoch);
        let pair = &mut self.slots[lookup_set(address, end)];
        let entry = LookupSlot {
            address,
            end,
            shadow: Arc::downgrade(shadow),
        };
        if pair[0].address == address && pair[0].end == end {
            pair[0] = entry;
        } else {
            pair[1] = std::mem::replace(&mut pair[0], entry);
        }
        self.dirty = true;
    }
}

fn lookup_set(address: u64, end: u64) -> usize {
    let mut h = address ^ end.rotate_left(29);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    (h as usize) & (LOOKUP_SETS - 1)
}

fn lookup_cache_enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

fn lookup_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        lookup_cache_enabled_value(std::env::var_os("TARPON_LOOKUP_CACHE").as_deref())
    })
}

std::thread_local! {
    static LOOKUP_CACHE: std::cell::RefCell<Option<LookupCache>> = const { std::cell::RefCell::new(None) };
}

/// Hits and misses of [`find`]'s per-thread lookup cache (diagnostics).
#[cfg(feature = "diagnostics")]
static LOOKUP_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Logs [`LOOKUP_STATS`] per frame over `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_lookups(frames: f64) {
    let hits = LOOKUP_STATS[0].swap(0, Ordering::Relaxed);
    let misses = LOOKUP_STATS[1].swap(0, Ordering::Relaxed);
    let total = hits + misses;
    if total > 0 {
        tracing::info!(
            "shadow lookup cache: {:.0} hits/frame, {:.0} misses/frame ({:.1}% hit)",
            hits as f64 / frames,
            misses as f64 / frames,
            hits as f64 * 100.0 / total as f64
        );
    }
}

#[cfg(feature = "diagnostics")]
mod physical_census;
#[cfg(feature = "diagnostics")]
pub use physical_census::{PhysicalCopyExtent, on_physical_copy_extents};

/// Live sizes of registries no other report line covers (`TARPON_MEM_CENSUS`):
/// (what, count, bytes).
#[cfg(windows)]
pub(crate) fn census_live() -> Vec<(&'static str, u64, u64)> {
    // SAFETY: live buffers.
    let size = |b: &ID3D12Resource| unsafe { b.GetDesc() }.Width;
    let mut out = Vec::new();
    {
        let arena = ARENA.lock().unwrap_or_else(|e| e.into_inner());
        out.push((
            "views' arena chunks",
            arena.chunks.len() as u64,
            arena.chunks.values().map(|c| c.size).sum(),
        ));
    }
    let bitmaps: Vec<u64> = BITMAPS
        .iter()
        .filter_map(|b| b.get().and_then(|b| b.as_ref()))
        .map(|b| size(&b._buffer))
        .collect();
    out.push(("view bitmaps", bitmaps.len() as u64, bitmaps.iter().sum()));
    let widened: Vec<u64> = WIDENED_RANGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(|(_, _, w)| w.upgrade())
        .map(|w| size(&w.buffer))
        .collect();
    out.push(("widened copies", widened.len() as u64, widened.iter().sum()));
    let exact: Vec<u64> = EXACT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .1
        .values()
        .filter_map(std::sync::Weak::upgrade)
        .map(|s| size(&s.buffer))
        .collect();
    out.push((
        "exact copies (may share arena chunks)",
        exact.len() as u64,
        exact.iter().sum(),
    ));
    out
}

/// Logs the host buffers the copies of title memory hold, once per report:
/// one per title buffer and one per window of loose memory, and the
/// zero-copy aliases, whose host buffers are the title's own memory
/// (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_held() {
    // SAFETY: live buffers.
    let size = |s: &Arc<Shadow>| unsafe { s.buffer.GetDesc() }.Width;
    let held = |sizes: Vec<u64>| (sizes.len(), sizes.iter().sum::<u64>() as f64 / 1e6);
    let buffers = held(
        buffers_read()
            .values()
            .filter_map(|e| e.shadow.as_ref().map(size))
            .collect(),
    );
    let loose = held(loose_read().values().map(size).collect());
    let aliased = held(
        ALIASED
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(size)
            .collect(),
    );
    tracing::info!(
        "host buffer copies held: {:.0} MB in all: title buffers {} ({:.0} MB), loose windows {} ({:.0} MB); \
         aliased regions {} ({:.0} MB, the title's own memory, not extra)",
        buffers.1 + loose.1,
        buffers.0,
        buffers.1,
        loose.0,
        loose.1,
        aliased.0,
        aliased.1,
    );
    physical_census::log();
}

/// User virtual space ends at 2^47 on x86_64 Windows; pages below
/// [`LOWEST_MAPPED`] are the unmapped null guard region.
const USER_SPACE_END: u64 = 1 << 47;

/// The negative lookups' line (`TARPON_NEGATIVE_LOOKUP`), per frame over
/// `frames`; nothing while off.
pub(crate) fn log_negative(frames: f64) {
    let [exact, region, queries, invalidations] = negative::take_stats();
    if negative::ttl_ms().is_some() && exact + region + queries + invalidations > 0 {
        tracing::info!(
            "negative lookups (TARPON_NEGATIVE_LOOKUP) per frame: {:.0} exact misses and {:.0} reserved regions \
             answered without VirtualQuery, {:.0} VirtualQuery calls, {:.0} invalidations",
            exact as f64 / frames,
            region as f64 / frames,
            queries as f64 / frames,
            invalidations as f64 / frames,
        );
    }
}

/// The title committed `[at, at + len)` (`XMemVirtualAlloc` with
/// `MEM_COMMIT`): no uncommitted region known there stays known
/// (`TARPON_NEGATIVE_LOOKUP`, `negative`).
pub fn title_memory_committed(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    negative::invalidate_memory(at as u64, (at as u64).saturating_add(len as u64));
    // Trackers that took the pages as unmapped see them mapped (`TARPON_COMMIT_SEEN`).
    crate::watch::title_memory_committed_seen(at, len);
    // Plain memory now: no view of the runtime's (`TARPON_HITCH_FIX=3`).
    crate::views::title_view_gone(at, len);
}

/// Why [`find_uncached_checked`] found nothing.
enum FindMiss {
    /// The address lies in a private reservation not committed, known so
    /// until `expires_ms` (`negative`).
    Cacheable { expires_ms: u64 },
    /// Anything else (free memory, a guard or no-access page, a buffer the
    /// host would not make, an invalidation meanwhile, the cache off).
    Uncacheable,
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use.
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if address < LOWEST_MAPPED {
        return None;
    }
    let end = address.checked_add(len.max(1))?;
    if end > USER_SPACE_END {
        return None;
    }
    if !lookup_cache_enabled() {
        let shadow = find_uncached_checked(address, end).ok()?;
        shadow.touch();
        return Some(shadow);
    }
    let epoch = lookup_epoch();
    let hit = LOOKUP_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard
            .as_mut()
            .and_then(|cache| cache.get(epoch, address, end))
    });
    if let Some(shadow) = hit {
        #[cfg(feature = "diagnostics")]
        LOOKUP_STATS[0].fetch_add(1, Ordering::Relaxed);
        shadow.touch();
        return Some(shadow);
    }
    // This thread asked the same and found an uncommitted reservation
    // there, with nothing registered since (`negative`).
    if negative::exact_get(epoch, address, end) {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    LOOKUP_STATS[1].fetch_add(1, Ordering::Relaxed);
    let neg_epoch = negative::epoch();
    let shadow = match find_uncached_checked(address, end) {
        Ok(shadow) => shadow,
        Err(FindMiss::Cacheable { expires_ms }) => {
            negative::exact_insert(epoch, neg_epoch, address, end, expires_ms);
            return None;
        }
        Err(FindMiss::Uncacheable) => return None,
    };
    shadow.touch();
    LOOKUP_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let cache = guard.get_or_insert_with(|| LookupCache::new(epoch));
        cache.insert(epoch, address, end, &shadow);
    });
    Some(shadow)
}

fn find_uncached_checked(address: u64, end: u64) -> Result<Arc<Shadow>, FindMiss> {
    // Direct title memory over pages shown at two addresses keeps its
    // copies (`crate::direct::refuses`).
    if let Some(shadow) = find_aliased(address, end)
        && !crate::direct::refuses(address, end)
    {
        return Ok(shadow);
    }
    // Direct title memory in windows (`TARPON_DIRECT_WINDOWS=1`): a range
    // over spans side by side in one window reads the window's buffer.
    if let Some(window) = crate::direct::window_over(address, end)
        && !crate::direct::refuses(address, end)
    {
        return Ok(window);
    }
    let found = {
        let map = buffers_read();
        let Some(key) = enclosing(&map, MAX_SPAN.load(Ordering::Relaxed), address, end) else {
            drop(map);
            return loose_checked(address, end);
        };
        match map.get(&key) {
            Some(entry) => match &entry.shadow {
                Some(shadow) => return Ok(shadow.clone()),
                None => Some((key, entry.end - key.0)),
            },
            None => None,
        }
    };
    // `TARPON_PHYSICAL_TILES=1`: a buffer on the title's physical pages
    // reads them in place. Asked without the buffers' lock: the runtime's
    // lookup takes its own, which it holds while it tells the trackers of
    // a mapping (and they may read the buffers).
    let mut tiled = found.and_then(|(key, len)| Some((key, crate::tiled::make(key.0, len)?)));
    let mut map = buffers();
    let key = enclosing(&map, MAX_SPAN.load(Ordering::Relaxed), address, end);
    let Some(key) = key else {
        drop(map);
        return loose_checked(address, end);
    };
    let entry = map.get_mut(&key).ok_or(FindMiss::Uncacheable)?;
    if entry.shadow.is_none()
        && let Some((_, copy)) = tiled.take().filter(|(k, _)| *k == key)
    {
        entry.shadow = Some(copy);
        released().remade(key.0);
        changed();
    }
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let (buffer, data) = host()
            .ok_or(FindMiss::Uncacheable)?
            .shared_buffer(len.next_multiple_of(1 << 16))
            .ok_or(FindMiss::Uncacheable)?;
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        entry.shadow = Some(Shadow::new(buffer, data, gpu, key.0, len));
        released().remade(key.0);
        changed();
        // All of it in direct title memory, yet no one buffer of the arena
        // holds it (a window line across it): said in the log.
        crate::direct::copied_over_spans(key.0, len);
    }
    entry.shadow.clone().ok_or(FindMiss::Uncacheable)
}

/// Titles also use memory outside any buffer object as GPU memory (Grand
/// Theft Auto VI's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches. Smaller windows retain
/// fewer unused bytes and require more host buffers and page-table entries.
fn loose_window_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        let asked = std::env::var_os("TARPON_SMALL_LOOSE_WINDOWS")
            .map(|v| crate::switch::value_is_on(Some(&v)));
        let ram = crate::alias::total_ram_bytes();
        let bytes = loose_window_size(asked, crate::watch::rosetta(), ram);
        tracing::debug!(bytes, "loose window size");
        bytes
    })
}

/// Loose windows of 256 KiB and of 4 MiB.
const SMALL_WINDOW: u64 = 256 << 10;
const LARGE_WINDOW: u64 = 4 << 20;

/// The most memory with which a Mac takes [`SMALL_WINDOW`]s unasked. Where
/// it was measured, the small windows held far less: 4.0 GB of host copies
/// instead of 7.1 GB and a working set of 17.9 GB instead of 22.2 GB (#165,
/// M5 Max), and 2.9 GB of loose windows instead of 5.6 to 6.1 GB, with 20
/// to 26 % of a 24 GB Mac free instead of 14 % (#454). The frame rate was
/// within the noise both times; there were about 2.4 times as many copies.
/// A Mac with this much memory or less runs out of it first.
const SMALL_WINDOWS_MAX_RAM: u64 = 32 << 30;

/// The loose window size: [`SMALL_WINDOW`] if `asked` (`TARPON_SMALL_LOOSE_WINDOWS`
/// set and not `0`), [`LARGE_WINDOW`] if asked not to; unasked, small on a
/// Mac (`rosetta`) with [`SMALL_WINDOWS_MAX_RAM`] or less, else large.
fn loose_window_size(asked: Option<bool>, rosetta: bool, total_ram: Option<u64>) -> u64 {
    let small = asked
        .unwrap_or_else(|| rosetta && total_ram.is_some_and(|ram| ram <= SMALL_WINDOWS_MAX_RAM));
    if small { SMALL_WINDOW } else { LARGE_WINDOW }
}

/// Opt-in (`TARPON_ALIAS_LOOSE=1`): a window of title memory outside any
/// buffer is aliased onto its host buffer (zero copy, `crate::alias`)
/// instead of being copied every submission, where every page of it is
/// committed.
///
/// Off by default. A window is not an allocation of the title's: it is cut
/// around whatever address a draw referenced, so nothing tells us when the
/// title frees or reuses the memory under it, as `XMemFree` does for the
/// buffers aliased at allocation. The remap also takes the window whole,
/// so it claims the title's other data sharing those pages.
fn alias_loose() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_ALIAS_LOOSE"))
}

/// Copies of title memory outside buffers, by (start, length).
///
/// A read-write lock (Agy's 2e88a3206, via Zebeast): every lookup reads it
/// and only a new window or a release writes it. As a mutex, held across
/// `texture::committed` (VirtualQuery, dear under Wine), it held every other
/// lookup behind it: on an M1 Max, Metal route, the submit worker spent 15 %
/// and the heap sync 18 % of their samples waiting for it.
static LOOSE: RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = RwLock::new(BTreeMap::new());

fn loose_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, u64), Arc<Shadow>>> {
    LOOSE.read().unwrap_or_else(|e| e.into_inner())
}

fn loose_write() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, u64), Arc<Shadow>>> {
    LOOSE.write().unwrap_or_else(|e| e.into_inner())
}

/// The window made already that holds `[address, end)`, under the read lock.
fn loose_made(address: u64, end: u64) -> Option<Arc<Shadow>> {
    enclosing_window(
        &loose_read(),
        LOOSE_SPAN.load(Ordering::Relaxed),
        address,
        end,
    )
    .cloned()
}

/// The longest window in `LOOSE`. Changed under its lock.
static LOOSE_SPAN: AtomicU64 = AtomicU64::new(0);

/// Below this nothing is ever mapped (the null page and its guard area).
const LOWEST_MAPPED: u64 = 0x10000;

/// The window copy holding `[address, end)` among `windows` (by start and
/// length, none longer than `span`), the innermost if several do.
fn enclosing_window<V>(
    windows: &BTreeMap<(u64, u64), V>,
    span: u64,
    address: u64,
    end: u64,
) -> Option<&V> {
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    windows
        .range((lowest, 0)..=(address, u64::MAX))
        .rev()
        .find(|&(&(s, l), _)| s.saturating_add(l) >= end)
        .map(|(_, v)| v)
}

/// The window copy for `[address, end)` outside buffers: one already made
/// that holds it (a range spanning two windows has one of its own, which
/// later ranges in it share), else a new one. None for memory that is not
/// committed (a stale or null address): 4 MiB of zeros would not help.
/// [`loose_checked`], as an option (the tests').
#[cfg(test)]
fn loose(address: u64, end: u64) -> Option<Arc<Shadow>> {
    loose_checked(address, end).ok()
}

fn loose_checked(address: u64, end: u64) -> Result<Arc<Shadow>, FindMiss> {
    if address < LOWEST_MAPPED {
        return Err(FindMiss::Uncacheable);
    }
    let window = loose_window_bytes();
    let start = address & !(window - 1);
    let rounded_end = end
        .checked_next_multiple_of(window)
        .ok_or(FindMiss::Uncacheable)?;
    if rounded_end > USER_SPACE_END {
        return Err(FindMiss::Uncacheable);
    }
    let len = rounded_end - start;
    if let Some(shadow) = loose_made(address, end) {
        return Ok(shadow);
    }
    // Asked with no lock held: other lookups go on meanwhile. A private
    // reservation known to be uncommitted is answered without asking again
    // (`TARPON_NEGATIVE_LOOKUP`, `negative`; after BUFFERS, ALIASED and
    // LOOSE missed, so a registered copy over such memory always wins).
    match negative::check_loose_committed(address) {
        negative::LooseCommit::Committed => {}
        negative::LooseCommit::UncommittedCacheable { expires_ms } => {
            return Err(FindMiss::Cacheable { expires_ms });
        }
        negative::LooseCommit::UncommittedUncacheable => return Err(FindMiss::Uncacheable),
    }
    // `TARPON_PHYSICAL_TILES=1`: loose windows over physical GPU heap pages
    // read and write those pages in place without remapping title memory (and
    // `physical_retiled` -> `drop_copy` removes the `LOOSE` entry if the title
    // unmaps or remaps any page). No `LOOSE` lock is held while the runtime
    // lookup runs, to keep the lock order (`xmem` -> `LOOSE`).
    if crate::alias::physical_tiles() {
        if let Some((phys_start, phys_len, shadow)) =
            crate::tiled::make_loose(start, len, address, end)
        {
            let mut map = loose_write();
            if let Some(existing) =
                enclosing_window(&map, LOOSE_SPAN.load(Ordering::Relaxed), address, end)
            {
                return Ok(existing.clone());
            }
            released().remade(phys_start);
            LOOSE_SPAN.fetch_max(phys_len, Ordering::Relaxed);
            map.insert((phys_start, phys_len), shadow.clone());
            changed();
            drop(map);
            negative::punch_covered(phys_start, phys_start.saturating_add(phys_len));
            return Ok(shadow);
        }
        if let Some(shadow) = loose_made(address, end) {
            return Ok(shadow);
        }
    }
    // Zero-copy instead of a copy per submission, where the whole window is
    // committed: the remap preserves the window's contents by reading every
    // page of it first, so one uncommitted page would fault. The check above
    // only vouches for the address asked about.
    if alias_loose() && crate::texture::committed(start as *const u8, len as usize) {
        if crate::alias::alias_region(start as usize, len as usize, true) {
            tracing::debug!(
                start = format_args!("{start:#x}"),
                len,
                "loose memory aliased zero-copy"
            );
            return find_aliased(address, end).ok_or(FindMiss::Uncacheable);
        }
        // Refused: another window aliased over it first, or the remap failed.
        if let Some(shadow) = find_aliased(address, end) {
            return Ok(shadow);
        }
    }
    // Made under the write lock, after a second look: another thread may
    // have made it since the first.
    let mut map = loose_write();
    if let Some(shadow) = enclosing_window(&map, LOOSE_SPAN.load(Ordering::Relaxed), address, end) {
        return Ok(shadow.clone());
    }
    let (buffer, data) = host()
        .ok_or(FindMiss::Uncacheable)?
        .shared_buffer(len)
        .ok_or(FindMiss::Uncacheable)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let shadow = Shadow::new(buffer, data, gpu, start, len);
    released().remade(start);
    LOOSE_SPAN.fetch_max(len, Ordering::Relaxed);
    map.insert((start, len), shadow.clone());
    changed();
    drop(map);
    negative::punch_covered(start, start.saturating_add(len));
    Ok(shadow)
}

/// The copy a buffer view of `len` bytes at `address`, whose elements are
/// `element` bytes, reads: the innermost title buffer's ([`find`]), unless
/// the view does not start on an element of that copy. A host view counts
/// its first element from its buffer's start; a console view starts at any
/// address, and the title places structured views at ring positions inside
/// its big GPU heap (the meshlet culling's 456-byte constants, the colour
/// bakes' parameter blocks: refused, their slots read zeros, every meshlet
/// culled). Such a view gets a copy of its own bytes, starting at its
/// address (`true` with it), which lives while a heap slot made from the
/// view or a list holds it.
///
/// What it found is remembered per thread ([`view_copy_cache_on`]).
pub(crate) fn for_view(address: u64, len: u64, element: u64) -> Option<(Arc<Shadow>, bool)> {
    for_view_of(address, len, element, false)
}

/// [`for_view`] for a view that is typed or not (`typed`). A typed view of
/// a copy the host makes no typed view of ([`Shadow::no_typed_views`]: a
/// reserved buffer over tiles) gets a copy of its own bytes, as a view off
/// its buffer's elements does.
pub(crate) fn for_view_of(
    address: u64,
    len: u64,
    element: u64,
    typed: bool,
) -> Option<(Arc<Shadow>, bool)> {
    let cached = view_copy_cache_on();
    let epoch = if cached { lookup_epoch() } else { 0 };
    let refused = |copy: &Shadow| typed && copy.no_typed_views();
    if cached
        && let Some(hit) =
            VIEW_COPIES.with(|c| c.borrow_mut().as_mut()?.get(epoch, address, len, element))
        && !refused(&hit.0)
    {
        return Some(hit);
    }
    let mut shadow = find(address, len)?;
    // Direct title memory (`crate::direct`): a range a typed view reads or
    // writes is not direct from now on, so that every reader and writer of
    // it shares one host copy, as without direct memory, instead of the
    // typed view's own copy going out of step with direct readers. Asked
    // again, the lookup gives that host copy.
    if refused(&shadow) && crate::direct::typed_view(address as usize, len as usize) {
        shadow = find(address, len)?;
    }
    if refused(&shadow) {
        return Some((exact(address, len, element)?, true));
    }
    if element == 0 || shadow.offset(address).is_multiple_of(element) {
        if cached {
            remember_view_copy(epoch, address, len, element, &shadow, None);
        }
        return Some((shadow, false));
    }
    #[cfg(feature = "diagnostics")]
    VIEWS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let copy = exact(address, len, element)?;
    if cached {
        remember_view_copy(epoch, address, len, element, &copy, Some(&shadow));
    }
    Some((copy, true))
}

/// Whether [`for_view`] remembers what it found per thread
/// (`TARPON_VIEW_COPY_CACHE=0` turns it off): a view's copy is the same
/// while no title buffer came or went ([`lookup_epoch`]) and the copy
/// lives, and finding it again takes the buffer lookup and, for a view off
/// its buffer's elements, the lock of the views' own copies ([`EXACT`]),
/// which every thread translating lists takes for every buffer view a
/// draw's tables read (`descriptor::host::view_copy`).
fn view_copy_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on_by_default("TARPON_VIEW_COPY_CACHE"))
}

/// A view's copy found by [`for_view`]: its bytes and element, the copy, and
/// the title buffer's copy the lookup found (and marked used) for one off
/// its elements, marked used again once a frame ([`Shadow::touch`]).
#[derive(Default)]
struct ViewCopySlot {
    address: u64,
    len: u64,
    element: u64,
    copy: std::sync::Weak<Shadow>,
    /// Off its buffer's elements: the copy is its own, true for the caller.
    own: bool,
    base: std::sync::Weak<Shadow>,
    /// The frame `base` was last marked used in.
    touched: u64,
}

/// [`for_view`]'s finds on this thread: sets of two ways, by view.
struct ViewCopies {
    epoch: u64,
    /// Something was remembered since the slots were last cleared.
    dirty: bool,
    slots: Box<[[ViewCopySlot; 2]]>,
    /// Asks and hits since they were last added to [`VIEW_COPY_COUNTS`].
    asks: u64,
    hits: u64,
}

const VIEW_COPY_SETS: usize = 2048;

/// Asks of [`for_view`]'s per-thread cache and its hits (the bench).
static VIEW_COPY_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

std::thread_local! {
    static VIEW_COPIES: std::cell::RefCell<Option<ViewCopies>> = const { std::cell::RefCell::new(None) };
}

impl ViewCopies {
    fn new(epoch: u64) -> Self {
        let slots = std::iter::repeat_with(Default::default)
            .take(VIEW_COPY_SETS)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            epoch,
            dirty: false,
            slots,
            asks: 0,
            hits: 0,
        }
    }

    fn count(&mut self, hit: bool) {
        self.asks += 1;
        self.hits += u64::from(hit);
        // Added up now and then: a counter every translating thread adds to
        // at every view would be a line they fight over.
        if self.asks >= 1024 {
            VIEW_COPY_COUNTS[0].fetch_add(self.asks, Ordering::Relaxed);
            VIEW_COPY_COUNTS[1].fetch_add(self.hits, Ordering::Relaxed);
            (self.asks, self.hits) = (0, 0);
        }
    }

    fn get(
        &mut self,
        epoch: u64,
        address: u64,
        len: u64,
        element: u64,
    ) -> Option<(Arc<Shadow>, bool)> {
        if self.epoch != epoch {
            // Title buffers came or went: all found again.
            if self.dirty {
                for pair in self.slots.iter_mut() {
                    *pair = Default::default();
                }
                self.dirty = false;
            }
            self.epoch = epoch;
            self.count(false);
            return None;
        }
        let set = view_copy_set(address, len, element);
        let found = (0..2).find_map(|way| {
            let slot = &mut self.slots[set][way];
            if (slot.address, slot.len, slot.element) != (address, len, element) {
                return None;
            }
            let found = slot.copy.upgrade().and_then(|copy| {
                if !slot.own {
                    // As `find` marks what it finds.
                    copy.touch();
                    return Some((copy, false));
                }
                let frame = crate::queue::presented();
                if slot.touched != frame {
                    slot.base.upgrade()?.touch();
                    slot.touched = frame;
                }
                Some((copy, true))
            });
            if found.is_none() {
                *slot = ViewCopySlot::default();
            }
            found.map(|f| (f, way))
        });
        if let Some((_, 1)) = found {
            self.slots[set].swap(0, 1);
        }
        self.count(found.is_some());
        found.map(|(f, _)| f)
    }
}

fn view_copy_set(address: u64, len: u64, element: u64) -> usize {
    let mut h = address ^ len.rotate_left(23) ^ element.rotate_left(47);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    (h as usize) & (VIEW_COPY_SETS - 1)
}

/// Remembers `copy` as what [`for_view`] found for the view in this thread's
/// cache; `base`: the title buffer's copy, for one off its elements.
fn remember_view_copy(
    epoch: u64,
    address: u64,
    len: u64,
    element: u64,
    copy: &Arc<Shadow>,
    base: Option<&Arc<Shadow>>,
) {
    VIEW_COPIES.with(|c| {
        let mut c = c.borrow_mut();
        let cache = c.get_or_insert_with(|| ViewCopies::new(epoch));
        if cache.epoch != epoch {
            // Found under another epoch than the cache's: not kept.
            return;
        }
        let slot = ViewCopySlot {
            address,
            len,
            element,
            copy: Arc::downgrade(copy),
            own: base.is_some(),
            base: base.map(Arc::downgrade).unwrap_or_default(),
            touched: crate::queue::presented(),
        };
        let pair = &mut cache.slots[view_copy_set(address, len, element)];
        if (pair[0].address, pair[0].len, pair[0].element) == (address, len, element) {
            pair[0] = slot;
        } else {
            pair[1] = std::mem::replace(&mut pair[0], slot);
        }
        cache.dirty = true;
    });
}

/// [`for_view`]'s per-thread cache since the last call: hits and asks
/// (counted in batches of a thousand a thread).
#[cfg(test)]
fn take_view_copy_cache() -> (u64, u64) {
    let asks = VIEW_COPY_COUNTS[0].swap(0, Ordering::Relaxed);
    let hits = VIEW_COPY_COUNTS[1].swap(0, Ordering::Relaxed);
    (hits, asks)
}

/// Asks for, and copies made of, views off their copy's elements, the
/// copies' bytes and the largest (diagnostics).
#[cfg(feature = "diagnostics")]
static VIEWS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Logs [`VIEWS`] per frame over `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_views(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [asks, made, bytes, largest] = [0, 1, 2, 3].map(|i| VIEWS[i].swap(0, Relaxed));
    let live = EXACT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .1
        .values()
        .filter(|w| w.strong_count() > 0)
        .count();
    let (chunks, held) = {
        let a = arena();
        let held: u64 = a
            .chunks
            .values()
            .map(|chunk| chunk.size - chunk.free.values().sum::<u64>())
            .sum();
        (a.chunks.len(), held)
    };
    if asks > 0 {
        tracing::info!(
            "buffer views off their copy's elements: {:.0} asked for/frame, {:.0} copies made/frame ({:.1} KB), largest {largest} bytes, {live} live in {chunks} shared buffers ({:.1} MB held)",
            asks as f64 / frames,
            made as f64 / frames,
            bytes as f64 / frames / 1e3,
            held as f64 / 1e6
        );
    }
}

/// Copies of single views' bytes ([`for_view`]), by (start, length), held
/// by the heap slots made from them and the lists that use them: a copy is
/// found again for as long as a slot shows it, so draws refresh the copy
/// the GPU reads (a capped cache dropped copies slots still showed, and a
/// new copy of the same bytes took the refreshes). With the size the map
/// is next pruned of dead entries at.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(usize, BTreeMap<(u64, u64, u64), std::sync::Weak<Shadow>>)> =
    Mutex::new((0, BTreeMap::new()));
static EXACT_SPAN: AtomicU64 = AtomicU64::new(0);

fn exact(address: u64, len: u64, element: u64) -> Option<Arc<Shadow>> {
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (prune_at, map) = &mut *guard;
    if let Some(shadow) = map
        .get(&(address, len, element))
        .and_then(std::sync::Weak::upgrade)
    {
        return Some(shadow);
    }
    // Ring positions change every frame: entries die by the hundred.
    if map.len() >= *prune_at {
        map.retain(|_, w| w.strong_count() > 0);
        *prune_at = (2 * map.len()).max(1024);
    }
    // A run of a shared buffer, its start a whole number of elements in.
    let (buffer, data, gpu, slice) = arena().take(len, element)?;
    let shadow = Shadow::new_at(buffer, data, gpu, address, len, Some(slice));
    EXACT_SPAN.fetch_max(len, Ordering::Relaxed);
    map.insert((address, len, element), Arc::downgrade(&shadow));
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        VIEWS[1].fetch_add(1, Relaxed);
        VIEWS[2].fetch_add(len, Relaxed);
        VIEWS[3].fetch_max(len, Relaxed);
    }
    Some(shadow)
}

/// A run of an [`Arena`] buffer: the buffer, where the run starts, its
/// bytes.
#[derive(Clone, Copy)]
struct Slice {
    chunk: usize,
    offset: u64,
    len: u64,
}

/// Shared buffers for the copies of single views ([`exact`]): they are
/// small (~2 KB on average) and come and go by the hundred a frame, and a
/// buffer of their own each cost a kernel call to make and one to free on
/// the title's threads and the submitting one (300-820 a frame), and 64 KiB
/// of memory each (~5,000 live).
#[derive(Default)]
struct Arena {
    /// Chunk IDs never move when another chunk gives up its buffer.
    chunks: BTreeMap<usize, ArenaChunk>,
    next_chunk: usize,
}

struct ArenaChunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    size: u64,
    /// Free runs, offset to length in bytes.
    free: BTreeMap<u64, u64>,
    /// Time of the last slice's return, for reclamation after a view spike.
    empty_since: Option<Instant>,
}

/// Bytes of each arena buffer (a larger copy gets one of its size).
const CHUNK: u64 = 16 << 20;

static ARENA: Mutex<Arena> = Mutex::new(Arena {
    chunks: BTreeMap::new(),
    next_chunk: 0,
});

fn arena() -> std::sync::MutexGuard<'static, Arena> {
    ARENA.lock().unwrap_or_else(|e| e.into_inner())
}

impl Arena {
    /// A run of `len` bytes starting at a multiple of `element` (and of 256)
    /// in a shared buffer: the buffer, the run's mapping and host address.
    fn take(&mut self, len: u64, element: u64) -> Option<(ID3D12Resource, *mut u8, u64, Slice)> {
        let gcd = |mut a: u64, mut b: u64| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let align = 256 / gcd(256, element.max(1)) * element.max(1);
        let len = len.max(1).next_multiple_of(4);
        let fits = |free: &BTreeMap<u64, u64>| {
            free.iter().find_map(|(&at, &n)| {
                let start = at.next_multiple_of(align);
                (start + len <= at + n).then_some((at, n, start))
            })
        };
        let found = self
            .chunks
            .iter()
            .find_map(|(&id, chunk)| fits(&chunk.free).map(|run| (id, run)));
        let (chunk, (at, n, start)) = match found {
            Some(found) => found,
            None => {
                let size = CHUNK.max((len + align).next_multiple_of(1 << 16));
                let (buffer, data) = host()?.shared_buffer(size)?;
                crate::host::name(&buffer, || format!("title views {size:#x}"));
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                let id = self.next_chunk;
                self.next_chunk += 1;
                self.chunks.insert(
                    id,
                    ArenaChunk {
                        buffer,
                        data: data as usize,
                        gpu,
                        size,
                        free: BTreeMap::from([(0, size)]),
                        empty_since: None,
                    },
                );
                (id, (0, size, 0))
            }
        };
        let entry = self
            .chunks
            .get_mut(&chunk)
            .expect("arena chunk selected above");
        entry.empty_since = None;
        entry.free.remove(&at);
        if start > at {
            entry.free.insert(at, start - at);
        }
        if at + n > start + len {
            entry.free.insert(start + len, at + n - start - len);
        }
        let slice = Slice {
            chunk,
            offset: start,
            len,
        };
        Some((
            entry.buffer.clone(),
            (entry.data + start as usize) as *mut u8,
            entry.gpu + start,
            slice,
        ))
    }

    /// A run goes back, joined to its free neighbours.
    fn give_back(&mut self, slice: Slice) {
        let chunk = self
            .chunks
            .get_mut(&slice.chunk)
            .expect("live slice keeps its chunk");
        let free = &mut chunk.free;
        let (mut at, mut n) = (slice.offset, slice.len);
        if let Some((&before, &m)) = free.range(..at).next_back()
            && before + m == at
        {
            free.remove(&before);
            (at, n) = (before, n + m);
        }
        if let Some(m) = free.remove(&(at + n)) {
            n += m;
        }
        free.insert(at, n);
        if at == 0 && n == chunk.size {
            chunk.empty_since = Some(Instant::now());
        }
    }

    /// Remove an empty chunk only after the reuse window. Its slices came
    /// back when their last Shadow owners (lists and descriptor slots, also
    /// while retired) disappeared, so no GPU work can still use its buffer.
    fn take_cold_chunk(&mut self, now: Instant) -> Option<ArenaChunk> {
        let (&id, _) = self
            .chunks
            .iter()
            .filter(|(_, chunk)| {
                chunk
                    .empty_since
                    .is_some_and(|at| now.saturating_duration_since(at) > crate::recent::WINDOW)
            })
            .max_by_key(|(_, chunk)| chunk.size)?;
        self.chunks.remove(&id)
    }
}

/// Clears baseline hashes in every registered non-aliased host copy
/// overlapping `[at, at + len)` so the next refresh copies title memory
/// unconditionally there (used on remap, explicit title copies, and
/// withheld-write retakes).
pub(crate) fn forget_range(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let from = at as u64;
    let to = from.saturating_add(len as u64);
    // Unmapped, remapped or freed: no uncommitted region known there stays
    // known (`negative`).
    negative::invalidate_memory(from, to);
    if !shadow_keep_enabled() {
        return;
    }
    let mut targets: Vec<Arc<Shadow>> = Vec::new();
    {
        let map = buffers_read();
        let lowest = from.saturating_sub(MAX_SPAN.load(Ordering::Relaxed));
        for (_, entry) in map.range((lowest, 0)..(to, 0)) {
            if entry.end > from
                && let Some(shadow) = &entry.shadow
                && shadow.has_sums.load(Ordering::Acquire)
            {
                targets.push(shadow.clone());
            }
        }
    }
    {
        let map = loose_read();
        let lowest = from.saturating_sub(LOOSE_SPAN.load(Ordering::Relaxed));
        for (&(start, slen), shadow) in map.range((lowest, 0)..(to, 0)) {
            if start.saturating_add(slen) > from && shadow.has_sums.load(Ordering::Acquire) {
                targets.push(shadow.clone());
            }
        }
    }
    {
        let guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
        let lowest = from.saturating_sub(EXACT_SPAN.load(Ordering::Relaxed));
        for (&(start, slen, _), weak) in guard.1.range((lowest, 0, 0)..(to, 0, 0)) {
            if start.saturating_add(slen) > from
                && let Some(shadow) = weak.upgrade()
                && shadow.has_sums.load(Ordering::Acquire)
            {
                targets.push(shadow);
            }
        }
    }
    for shadow in targets {
        shadow.forget_sums(at, at.saturating_add(len));
    }
}

/// Bytes and microseconds each host copy's refreshes took since the last
/// frame report, by copy: where it is, how long, whether its memory is
/// tracked (else copied whole each time).
type RefreshedBy = std::collections::HashMap<usize, (u64, u64, bool, u64, u64)>;
static REFRESHED: Mutex<Option<RefreshedBy>> = Mutex::new(None);

/// These counters only feed the INFO report, except in tests that read
/// them directly to verify which refreshes copied bytes.
pub(crate) fn refresh_report_enabled() -> bool {
    cfg!(test) || tracing::event_enabled!(tracing::Level::INFO)
}

/// A refresh of `copy` copied `bytes` in `us` microseconds.
pub(crate) fn note_refreshed(copy: &Arc<Shadow>, bytes: usize, us: u64) {
    if bytes == 0 {
        return;
    }
    let mut map = REFRESHED.lock().unwrap_or_else(|e| e.into_inner());
    let entry = map
        .get_or_insert_with(Default::default)
        .entry(Arc::as_ptr(copy) as usize)
        .or_insert((copy.start, copy.len, copy.tracked.is_some(), 0, 0));
    entry.3 += bytes as u64;
    entry.4 += us;
}

/// The bytes [`note_refreshed`] counted for `copy` since the last report.
#[cfg(test)]
pub(crate) fn refreshed_bytes(copy: &Arc<Shadow>) -> u64 {
    REFRESHED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&(Arc::as_ptr(copy) as usize)))
        .map_or(0, |e| e.3)
}

/// The runtime's lookup of how title memory lies on its physical pages
/// (pages, runs, sections; [`on_physical_runs`]).
type PhysicalRuns = fn(usize, usize) -> Option<(usize, usize, usize)>;
static PHYSICAL_RUNS: std::sync::OnceLock<PhysicalRuns> = std::sync::OnceLock::new();

/// Sets the runtime's lookup of how title memory lies on its physical
/// pages, for the refreshed-copies line: a host copy over memory in few
/// runs of physical pages could be read by the GPU in place, if those
/// pages were the GPU's memory.
pub fn on_physical_runs(lookup: PhysicalRuns) {
    let _ = PHYSICAL_RUNS.set(lookup);
}

/// `at`'s copy of `len` bytes on physical pages, for the line.
fn physical_layout(at: usize, len: usize) -> String {
    match PHYSICAL_RUNS.get().and_then(|lookup| lookup(at, len)) {
        Some((pages, runs, sections)) => {
            format!(", physical pages {pages} in {runs} runs over {sections} sections")
        }
        None => String::new(),
    }
}

/// What memory title address `at` is, for the refreshed-copies line: its
/// type (private: `XMemVirtualAlloc`, which zero-copy aliasing remaps;
/// mapped: a section view, as physical pages are shown), protection, and
/// the region of its allocation it lies in.
pub(crate) fn memory_kind(at: usize) -> String {
    use windows_sys::Win32::System::Memory::{
        MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: a plain query into a local.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is valid for writes of its size.
    if unsafe {
        VirtualQuery(
            at as *const _,
            &mut info,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    } == 0
    {
        return "unknown".to_owned();
    }
    let kind = match info.Type {
        MEM_PRIVATE => "private",
        MEM_MAPPED => "mapped",
        MEM_IMAGE => "image",
        _ => "other",
    };
    format!(
        "{kind}, protect {:#x}, allocation {:#x}, region {:.1} MB",
        info.Protect,
        info.AllocationBase as usize,
        info.RegionSize as f64 / 1e6
    )
}

#[cfg(test)]
#[test]
fn memory_kind_names_private_memory() {
    let mut v = vec![0u8; 1 << 16];
    let at = v.as_mut_ptr() as usize;
    assert!(
        memory_kind(at).starts_with("private, protect 0x4"),
        "{}",
        memory_kind(at)
    );
}

/// The frame report's line: how many copies were refreshed, the bytes of
/// tracked and untracked ones, and the five that took most, per frame.
pub(crate) fn log_refreshed(frames: f64) {
    let Some(map) = REFRESHED.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let mb = |b: u64| b as f64 / 1e6 / frames;
    let (mut tracked, mut whole) = (0, 0);
    for e in map.values() {
        if e.2 { tracked += e.3 } else { whole += e.3 }
    }
    let mut top: Vec<_> = map.values().copied().collect();
    top.sort_unstable_by_key(|e| std::cmp::Reverse(e.3));
    let top: Vec<String> = top
        .iter()
        .take(5)
        .map(|&(start, len, t, bytes, us)| {
            // Memory shown at several addresses: physical pages the title
            // maps more than once (`XMemMapPhysicalPages`), which zero-copy
            // aliasing does not reach (it remaps `XMemVirtualAlloc` commits).
            let shown = crate::watch::aliased(start as usize, len as usize);
            format!(
                "{start:#x}+{:.1} MB{}{} [{}{}] {:.1} MB {:.1} ms",
                len as f64 / 1e6,
                if t { "" } else { " (untracked)" },
                if shown {
                    " (shown at several addresses)"
                } else {
                    ""
                },
                memory_kind(start as usize),
                physical_layout(start as usize, len as usize),
                mb(bytes),
                us as f64 / 1e3 / frames
            )
        })
        .collect();
    tracing::info!(
        "host copies refreshed per frame: {:.0} copies, tracked {:.1} MB, untracked (whole) {:.1} MB; most: {}",
        map.len() as f64 / frames,
        mb(tracked),
        mb(whole),
        top.join(", ")
    );
}

/// Every host copy holding any of title memory `[from, to)`: buffers, loose
/// windows and exact copies (`crate::host::same_copy`).
pub(crate) fn over(from: usize, to: usize) -> Vec<Arc<Shadow>> {
    let (from, to) = (from as u64, to as u64);
    let mut found: Vec<Arc<Shadow>> = Vec::new();
    {
        let map = buffers_read();
        let lowest = from.saturating_sub(MAX_SPAN.load(Ordering::Relaxed));
        for (_, entry) in map.range((lowest, 0)..(to, 0)) {
            if entry.end > from
                && let Some(shadow) = &entry.shadow
            {
                found.push(shadow.clone());
            }
        }
    }
    {
        let map = loose_read();
        let lowest = from.saturating_sub(LOOSE_SPAN.load(Ordering::Relaxed));
        for (&(start, slen), shadow) in map.range((lowest, 0)..(to, 0)) {
            if start.saturating_add(slen) > from {
                found.push(shadow.clone());
            }
        }
    }
    {
        let guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
        let lowest = from.saturating_sub(EXACT_SPAN.load(Ordering::Relaxed));
        for (&(start, slen, _), weak) in guard.1.range((lowest, 0, 0)..(to, 0, 0)) {
            if start.saturating_add(slen) > from
                && let Some(shadow) = weak.upgrade()
            {
                found.push(shadow);
            }
        }
    }
    found
}

/// Every host copy holding any byte of the sorted, merged `spans`, each with
/// the first span it meets, in one pass over the copies under each lock
/// once ([`over`] per span takes the locks and walks a map for every one:
/// too much for thousands of spans).
pub(crate) fn over_spans(spans: &[(usize, usize)]) -> Vec<(Arc<Shadow>, usize, usize)> {
    let mut found: Vec<(Arc<Shadow>, usize, usize)> = Vec::new();
    let meet = |start: u64, end: u64| -> Option<(usize, usize)> {
        let (start, end) = (start as usize, end as usize);
        let i = spans.partition_point(|&(_, e)| e <= start);
        spans.get(i).copied().filter(|&(s, _)| s < end)
    };
    {
        let map = buffers_read();
        for (&(start, _), entry) in map.iter() {
            if let Some(shadow) = &entry.shadow
                && let Some((a, b)) = meet(start, entry.end)
            {
                found.push((shadow.clone(), a, b));
            }
        }
    }
    {
        let map = loose_read();
        for (&(start, slen), shadow) in map.iter() {
            if let Some((a, b)) = meet(start, start.saturating_add(slen)) {
                found.push((shadow.clone(), a, b));
            }
        }
    }
    {
        let guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
        for (&(start, slen, _), weak) in guard.1.iter() {
            if let Some((a, b)) = meet(start, start.saturating_add(slen))
                && let Some(shadow) = weak.upgrade()
            {
                found.push((shadow, a, b));
            }
        }
    }
    found.sort_by_key(|f| f.1);
    found
}

impl Shadow {
    /// Whether the copy's bytes of title memory `[address, address +
    /// bytes.len())`, where it holds them, are `bytes` (a zero-copy alias
    /// is the title's memory itself).
    pub(crate) fn holds(&self, address: usize, bytes: &[u8]) -> bool {
        if self.aliased {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (
            address.max(start),
            address.saturating_add(bytes.len()).min(end),
        );
        if from >= to {
            return true;
        }
        // SAFETY: inside the copy's mapping.
        let host = unsafe { std::slice::from_raw_parts(self.data.add(from - start), to - from) };
        host == &bytes[from - address..to - address]
    }
}

/// Every host copy of title memory made so far (buffers, aliases, and windows).
/// Presented frames a copy goes unasked for before [`release_idle`] may
/// give it up.
const IDLE_FRAMES: u64 = 60;

/// Title addresses of copies [`release_idle`] gave up, to count those made
/// again (bounded: cleared when it grows past [`Released::CAP`]).
#[derive(Default)]
struct Released {
    starts: std::collections::HashSet<u64>,
    remade: u64,
}

impl Released {
    const CAP: usize = 1 << 16;

    fn remade(&mut self, start: u64) {
        if self.starts.remove(&start) {
            self.remade += 1;
            crate::slow_frames::remade();
        }
    }
}

static RELEASED: std::sync::LazyLock<Mutex<Released>> = std::sync::LazyLock::new(Mutex::default);

fn released() -> std::sync::MutexGuard<'static, Released> {
    RELEASED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether [`release_idle`] runs: `TARPON_RELEASE_COPIES=0` turns it off.
fn release_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_RELEASE_COPIES").is_none_or(|v| v != "0"))
}

/// Whether `copy`, one of the copies of `[start, start + len)`, could go
/// now: nothing but the table that found it and the page tables' own
/// layouts (`tables` of them) holds it, and no submission's writes to it
/// are still to go back. A list that holds it, a heap slot made from it, a
/// widened view of it or a list still reading an older layout all hold it
/// too, so it stays.
fn settled(copy: &Arc<Shadow>, tables: usize) -> bool {
    !copy.aliased
        && Arc::strong_count(copy) <= 1 + tables
        && copy
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
}

/// Whether `copy` can go while memory runs low: [`settled`], and no view
/// or list asked for it in [`IDLE_FRAMES`] frames.
fn idle(copy: &Arc<Shadow>, tables: usize, frame: u64) -> bool {
    frame.saturating_sub(copy.used.load(Ordering::Relaxed)) >= IDLE_FRAMES && settled(copy, tables)
}

/// When a copy was last asked for, or the time now: milliseconds
/// ([`crate::resource::now_ms`]) and presented frames.
type Stamp = (u64, u64);

/// The time of the last [`release_stale`] pass, which copies asked for are
/// stamped with ([`Shadow::touch`]): read once a frame, not once a copy.
static NOW_MS: AtomicU64 = AtomicU64::new(0);

/// A copy nothing asked for in this many seconds, and as many presented
/// frames (never fewer than [`IDLE_FRAMES`]), goes even while memory is
/// plentiful ([`release_stale`]). Two minutes, as host textures
/// ([`crate::resource::IDLE_MS`]); frames as well, as there, so that a run
/// slower than a frame a second does not cycle what a scene comes back to.
const STALE_S: u64 = 120;

/// The idle time in seconds from `TARPON_IDLE_RELEASE` (`0`: nothing goes
/// for its age) and `TARPON_IDLE_RELEASE_S` (a whole number above zero,
/// else [`STALE_S`]); none when off.
fn stale_setting(release: Option<&str>, seconds: Option<&str>) -> Option<u64> {
    if release.is_some_and(|v| v.trim() == "0") {
        return None;
    }
    let seconds = seconds
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&s| s > 0);
    Some(seconds.unwrap_or(STALE_S))
}

/// [`stale_setting`] of the environment, logged once; none in tests, which
/// give up only the copies they made ([`release_stale_at`]), and none with
/// `TARPON_RELEASE_COPIES=0`.
fn stale_seconds() -> Option<u64> {
    static SECONDS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *SECONDS.get_or_init(|| {
        if cfg!(test) || !release_enabled() {
            return None;
        }
        let var = |name: &str| std::env::var(name).ok();
        let seconds = stale_setting(
            var("TARPON_IDLE_RELEASE").as_deref(),
            var("TARPON_IDLE_RELEASE_S").as_deref(),
        );
        match seconds {
            Some(seconds) if seconds != STALE_S => tracing::info!(
                seconds,
                "host copies of title memory nothing asked for in this many seconds (and frames) are given up"
            ),
            Some(_) => {}
            None => tracing::info!(
                "host copies of title memory are given up only while memory is low (TARPON_IDLE_RELEASE=0)"
            ),
        }
        seconds
    })
}

/// Whether what was last asked for at `asked` is stale at `now`: for
/// `seconds` seconds, and as many presented frames but at least
/// [`IDLE_FRAMES`].
fn stale(asked: Stamp, now: Stamp, seconds: u64) -> bool {
    now.0.saturating_sub(asked.0) >= seconds.saturating_mul(1000)
        && now.1.saturating_sub(asked.1) >= seconds.max(IDLE_FRAMES)
}

/// Takes the copies `idle` picks, given `tables` page tables, out of the
/// title buffers' entries and the loose windows, the longest unasked first,
/// until about `want` bytes went (all of them if fewer). Their tables stop
/// naming them (the generation changes); the caller drops them.
fn take_idle(
    want: u64,
    tables: usize,
    idle: impl Fn(&Arc<Shadow>, usize) -> bool,
) -> Vec<Arc<Shadow>> {
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    let mut map = buffers();
    let mut loose = loose_write();
    /// Where a candidate is kept: a title buffer's entry or a loose window.
    enum Held {
        Buffer((u64, usize)),
        Loose((u64, u64)),
    }
    let mut candidates: Vec<(u64, u64, Held)> = map
        .iter()
        .filter_map(|(&key, e)| e.shadow.as_ref().map(|c| (Held::Buffer(key), c)))
        .chain(loose.iter().map(|(&key, c)| (Held::Loose(key), c)))
        .filter(|(_, c)| idle(c, tables))
        .map(|(held, c)| (c.used.load(Ordering::Relaxed), c.len, held))
        .collect();
    candidates.sort_unstable_by_key(|&(used, ..)| used);
    let mut taken = 0;
    for (_, len, held) in candidates {
        if taken >= want {
            break;
        }
        let copy = match held {
            Held::Loose(key) => loose.remove(&key),
            Held::Buffer(key) => map.get_mut(&key).and_then(|e| e.shadow.take()),
        };
        if let Some(copy) = copy {
            taken += len;
            gone.push(copy);
        }
    }
    if !gone.is_empty() {
        changed();
    }
    gone
}

/// Takes `copy` out of the tables, as an eviction does: the next view or
/// list asking for its memory makes a copy again (lists holding it keep
/// it). `false` if it was in none (already gone).
pub(crate) fn drop_copy(copy: &Arc<Shadow>) -> bool {
    let mut gone = false;
    {
        let mut map = buffers();
        for (_, entry) in map.range_mut((copy.start, 0)..=(copy.start, usize::MAX)) {
            if entry.shadow.as_ref().is_some_and(|s| Arc::ptr_eq(s, copy)) {
                entry.shadow = None;
                gone = true;
            }
        }
    }
    if !gone {
        let mut loose = loose_write();
        let key = (copy.start, copy.len);
        if loose.get(&key).is_some_and(|s| Arc::ptr_eq(s, copy)) {
            loose.remove(&key);
            gone = true;
        }
    }
    if gone {
        changed();
    }
    gone
}

/// Tests: gives up every copy of title memory over `[from, to)`. A test
/// that frees its allocation leaves the copies a lookup made of it (a loose
/// window, a buffer's copy) registered, and the next test that is given
/// the same address (Windows reuses freed ranges at once) would find them
/// over its fresh memory: a loose window of 4 MiB found instead of the
/// aliased one the test asked for.
#[cfg(test)]
pub(crate) fn drop_copies_over_for_test(from: usize, to: usize) {
    for copy in over(from, to) {
        drop_copy(&copy);
    }
}

/// Remembers where the copies `gone` were, to count those made again, and
/// returns how many there are and their bytes.
fn note_released(gone: &[Arc<Shadow>]) -> (usize, u64, u64) {
    let bytes = gone.iter().map(|c| c.len).sum::<u64>();
    let mut r = released();
    if !gone.is_empty() {
        if r.starts.len() > Released::CAP {
            r.starts.clear();
        }
        r.starts.extend(gone.iter().map(|c| c.start));
    }
    (gone.len(), bytes, r.remade)
}

/// While the computer's memory runs low: gives up copies of title memory
/// no view or list asked for lately, the longest unasked first, until about
/// `want` bytes went (all such copies if fewer). A copy is made again, from
/// title memory, the next time a view or a list asks for it; until then
/// page tables stop naming it (the generation changes), and its memory goes
/// once the last layout naming it is rewritten. Host copies of title memory
/// grew to 7.6 GB in 20 minutes of the world on a 16 GB Mac, and none ever
/// went while the title kept its buffers. Returns the copies and bytes.
pub(crate) fn release_idle(frame: u64, want: u64) -> (usize, u64) {
    if want == 0 || !release_enabled() {
        return (0, 0);
    }
    let gone = take_idle(want, crate::memory::tables(), |c, tables| {
        idle(c, tables, frame)
    });
    let (count, bytes, remade) = note_released(&gone);
    if count > 0 {
        tracing::info!(
            copies = count,
            mb = bytes / (1 << 20),
            made_again = remade,
            "host copies of title memory given up under memory pressure"
        );
    }
    // The copies' buffers go with the last layout naming them, on the
    // thread that rewrites it; these references go now.
    drop(gone);
    (count, bytes)
}

/// Once per presented frame, between submissions (`evict_unused`): the
/// stamps' time moves on, and once a second the copies nothing asked for in
/// [`stale_seconds`] (and as many frames) go as [`release_idle`]'s do, with
/// the same conditions ([`settled`]) but whatever memory is free. The title
/// keeps most of its memory mapped, so copies of what a scene left were
/// otherwise kept until memory ran low, and the system compressed and
/// swapped them first. Returns the copies and bytes.
pub(crate) fn release_stale(frame: u64) -> (usize, u64) {
    let Some(seconds) = stale_seconds() else {
        return (0, 0);
    };
    let now = (crate::resource::now_ms(), frame);
    NOW_MS.store(now.0, Ordering::Relaxed);
    static LAST: AtomicU64 = AtomicU64::new(0);
    if now.0.saturating_sub(LAST.load(Ordering::Relaxed)) < 1000 {
        return (0, 0);
    }
    LAST.store(now.0, Ordering::Relaxed);
    release_stale_at(now, seconds, crate::memory::tables(), |_| true)
}

/// [`release_stale`] at `now`, with `tables` page tables, of the copies
/// `within` picks (tests).
fn release_stale_at(
    now: Stamp,
    seconds: u64,
    tables: usize,
    within: impl Fn(&Shadow) -> bool,
) -> (usize, u64) {
    let pick = |c: &Arc<Shadow>| within(c) && stale(c.asked(), now, seconds);
    // Most passes find nothing: look under the readers' lock first.
    let any = buffers_read()
        .values()
        .filter_map(|e| e.shadow.as_ref())
        .any(&pick);
    let any = any || loose_read().values().any(&pick);
    if !any {
        return (0, 0);
    }
    let gone = take_idle(u64::MAX, tables, |c, tables| pick(c) && settled(c, tables));
    let (count, bytes, remade) = note_released(&gone);
    if count > 0 {
        tracing::debug!(
            copies = count,
            mb = bytes / (1 << 20),
            made_again = remade,
            "host copies of title memory nothing asked for lately given up"
        );
    }
    drop(gone);
    (count, bytes)
}

pub(crate) fn all() -> Vec<Arc<Shadow>> {
    let mut all: Vec<Arc<Shadow>> = ALIASED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .cloned()
        .collect();
    all.extend(buffers_read().values().filter_map(|e| e.shadow.clone()));
    all.extend(loose_read().values().cloned());
    all
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = ALIASED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .map(|s| (s.gpu, s.start, s.len))
        .collect();
    all.extend(
        buffers_read()
            .values()
            .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len))),
    );
    all.extend(loose_read().values().map(|s| (s.gpu, s.start, s.len)));
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

/// A refresh batch of `work`'s copies is about to run (`flush_work_now`):
/// counted by kind (`TARPON_REFRESH_KINDS`, `crate::refresh_kinds`).
pub(crate) fn note_refresh_batch(work: &[(Arc<Shadow>, crate::ranges::Ranges)]) {
    use crate::refresh_kinds::{Kind, Refresh};
    if !crate::refresh_kinds::on() {
        return;
    }
    let items: Vec<Refresh> = {
        let windows = loose_read();
        work.iter()
            .map(|(s, ranges)| {
                let loose = windows
                    .get(&(s.start, s.len))
                    .is_some_and(|w| Arc::ptr_eq(w, s));
                Refresh {
                    kind: if s.aliased {
                        Kind::Aliased
                    } else if loose {
                        Kind::Loose
                    } else {
                        Kind::Buffer
                    },
                    start: s.start,
                    end: s.start + s.len,
                    bytes: ranges.iter().map(|(from, to)| (to - from) as u64).sum(),
                }
            })
            .collect()
    };
    crate::refresh_kinds::record(&items);
}

#[cfg(test)]
mod arena_tests;
#[cfg(test)]
mod parallel_copy_tests;
#[cfg(test)]
mod refresh_bench;
#[cfg(test)]
mod snapshot_bench;
#[cfg(test)]
mod view_copy_tests;
#[cfg(test)]
mod widened_bench;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::backend::{HostCommands, HostCompute, HostGpu};

    /// A shader's read mark of heap slot `slot` in the bitmap of shaders
    /// that use title memory (`memory`) or of the others.
    pub(crate) fn mark_read(memory: bool, slot: u32) {
        let b = bitmap(memory).expect("a host GPU");
        let bit = tarpon_shader::emit::VIEW_READS + slot;
        // SAFETY: a bit of the mapped bitmap; no submission runs (the caller
        // holds the submission lock).
        unsafe { *(b.data as *mut u32).add((bit / 32) as usize) |= 1 << (bit % 32) };
    }

    /// After a submission the host GPU ended, every lock word of the
    /// emulated 64-bit atomics is free again, and the written pages and read
    /// marks before them and the give-up count after them stay as they were
    /// (#240). The count is taken once.
    #[test]
    fn freeing_atomic_locks_keeps_pages_and_read_marks() {
        let dwords = (tarpon_shader::emit::VIEW_WRITES_BYTES / 4) as usize;
        let first = (tarpon_shader::emit::ATOMIC_LOCKS_AT / 4) as usize;
        let end = first + tarpon_shader::emit::ATOMIC_LOCKS as usize;
        let mut words = vec![0xA5A5_A5A5u32; dwords];
        assert_eq!(
            free_locks(&mut words),
            tarpon_shader::emit::ATOMIC_LOCKS as usize,
            "every lock word counted as taken"
        );
        assert!(
            words[..first].iter().all(|&w| w == 0xA5A5_A5A5),
            "pages and read marks kept"
        );
        assert!(words[first..end].iter().all(|&w| w == 0), "every lock free");
        assert_eq!(words[end..], [0xA5A5_A5A5], "the give-up count kept");
        words[first + 7] = 1;
        assert_eq!(free_locks(&mut words), 1, "one lock left taken");
        assert_eq!(free_locks(&mut words), 0, "none the second time");
        assert_eq!(take_count(&mut words), 0xA5A5_A5A5, "the give-up count");
        assert_eq!(take_count(&mut words), 0, "taken once");
    }

    #[test]
    fn batched_refresh_uses_endpoints_and_preserves_gaps() {
        let p = crate::watch::tests::pool(3);
        let len = 3 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return;
        };
        copy.update(p, len);
        // SAFETY: writes within our three-page pool.
        unsafe { (p as *mut u8).write_bytes(0x5a, len) };
        assert_eq!(
            copy.update_ranges(&[(p, p + PAGE), (p + 2 * PAGE, p + len)]),
            [PAGE, PAGE]
        );
        assert_eq!(copy.read_host(p as u64, 1), [0x5a5a5a5a]);
        assert_eq!(
            copy.read_host((p + PAGE) as u64, 1),
            [0],
            "gap is not refreshed"
        );
        assert_eq!(copy.read_host((p + 2 * PAGE) as u64, 1), [0x5a5a5a5a]);
        assert_eq!(copy.update(p + PAGE, PAGE), PAGE, "gap stays dirty");
        unregister(p, p as u64);
    }

    /// The title writes a constant under a range an earlier list of the
    /// submission declared as written by shaders: the refresh before the
    /// submission runs still brings it to the copy, a shader's write still
    /// goes back, and a title write made after the refresh is not undone.
    #[test]
    fn title_writes_under_a_busy_range_are_copied() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let title = |at: usize| (p + at) as *mut u8;
        let host = |at: usize| copy.read_host((p + at) as u64 & !3, 1)[0].to_le_bytes()[at % 4];
        copy.update(p, len);
        // An earlier list declares all of it as written by shaders.
        copy.writing(p, len, false);
        // SAFETY: (all title reads and writes below) bytes of our pool.
        unsafe { title(PAGE + 20).write_volatile(0x55) };
        assert!(
            copy.update(p + PAGE + 16, 16) > 0,
            "the title's write is copied"
        );
        assert_eq!(
            host(PAGE + 20),
            0x55,
            "the title's constant reaches the copy"
        );
        // The shaders run: one byte written. The title writes meanwhile.
        copy.write_host((p + 10) as u64, &[0xaa]);
        // SAFETY: a byte of our pool.
        unsafe { title(PAGE + 20).write_volatile(0x66) };
        copy.copy_back(p, len);
        // SAFETY: bytes of our pool.
        unsafe {
            assert_eq!(
                title(10).read_volatile(),
                0xaa,
                "the shader's write goes back"
            );
            assert_eq!(
                title(PAGE + 20).read_volatile(),
                0x66,
                "the title's later write stays"
            );
        }
        unregister(p, p as u64);
    }

    /// `TARPON_PIPELAND=owners` (step 1a.2): two flights declare the same
    /// range of one copy, the later one before the earlier has landed. The
    /// earlier landing's copy-back ends only its own range and snapshot:
    /// the later flight's shader write still goes back at its landing (with
    /// one owner the two declarations were one pending entry, and the first
    /// copy-back cleared the snapshot the second needed), and the title's
    /// writes between them stay.
    #[test]
    fn pipeland_owners_a_landing_ends_only_its_own_declarations() {
        let _on = crate::pipeland::owners::OwnersOn::new();
        let p = crate::watch::tests::pool(1);
        let len = PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let title = |at: usize| (p + at) as *mut u8;
        copy.update(p, len);
        copy.writing_for(p, len, false, 5);
        // Flight 5's shaders run.
        copy.write_host((p + 10) as u64, &[0xaa]);
        // Flight 6 is prepared behind it, over the same range.
        copy.writing_for(p, len, false, 6);
        assert_eq!(
            copy.copy_back_for(p, len, 5),
            PAGE,
            "flight 5's write goes back"
        );
        // SAFETY: (all title reads and writes below) bytes of our pool.
        unsafe { title(30).write_volatile(0x33) };
        // Flight 6's shaders run.
        copy.write_host((p + 20) as u64, &[0xbb]);
        assert!(
            copy.copy_back_for(p, len, 6) > 0,
            "flight 6's write goes back"
        );
        // SAFETY: bytes of our pool.
        unsafe {
            assert_eq!(title(10).read_volatile(), 0xaa);
            assert_eq!(title(20).read_volatile(), 0xbb, "the later flight's write");
            assert_eq!(title(30).read_volatile(), 0x33, "the title's write stays");
        }
        assert!(copy.pending.lock().unwrap().is_empty());
        assert_eq!(
            copy.before.lock().unwrap().len(),
            0,
            "both snapshots cleared"
        );
        unregister(p, p as u64);
    }

    /// `TARPON_PIPELAND=owners`: two flights arm the same page for writes
    /// no list declared. The earlier one's landing disarms only what it
    /// armed: a title write after it still saves the page's bytes for the
    /// later flight's marked copy-back, until that one lands too.
    #[test]
    fn pipeland_owners_a_landing_leaves_a_later_flights_arming() {
        let _on = crate::pipeland::owners::OwnersOn::new();
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let Some(t) = copy.tracked.as_ref() else {
            unregister(p, p as u64);
            return; // not tracked here
        };
        let page = (p + PAGE) / PAGE;
        copy.update(p, len);
        assert!(copy.arm_undeclared(p + PAGE, PAGE, 5));
        assert!(copy.arm_undeclared(p + PAGE, PAGE, 6));
        copy.disarm_undeclared(5);
        // SAFETY: a byte of our pool; the guarded page faults and is saved.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(0x44) };
        assert!(t.saved(page).is_some(), "still armed for flight 6");
        copy.update(p, len);
        copy.disarm_undeclared(6);
        // SAFETY: as above.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(0x45) };
        assert!(t.saved(page).is_none(), "disarmed at flight 6's landing");
        unregister(p, p as u64);
    }

    /// A copy may go only when nothing else holds it, no submission's writes
    /// to it wait to go back, and no view or list asked for it lately. (The
    /// local reference here stands in for one page table's layout.)
    #[test]
    fn only_an_unheld_settled_unasked_copy_is_idle() {
        let p = crate::watch::tests::pool(1);
        register(p, p as u64, PAGE as u64);
        let Some(copy) = find(p as u64, PAGE as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let asked = copy.used.load(Ordering::Relaxed);
        let later = asked + IDLE_FRAMES;
        assert!(!idle(&copy, 1, later - 1), "asked for lately");
        assert!(idle(&copy, 1, later), "unasked, unheld and settled");
        assert!(!idle(&copy, 0, later), "held by more than the tables");
        let held = copy.clone();
        assert!(!idle(&copy, 1, later), "a list holds it");
        drop(held);
        copy.writing(p, PAGE, false);
        assert!(
            !idle(&copy, 1, later),
            "a submission's writes are still to go back"
        );
        copy.copy_back(p, PAGE);
        assert!(idle(&copy, 1, later), "settled again");
        copy.used.store(later, Ordering::Relaxed);
        assert!(!idle(&copy, 1, later), "asked for again");
        unregister(p, p as u64);
    }

    /// `TARPON_IDLE_RELEASE=0` turns the age limit off and
    /// `TARPON_IDLE_RELEASE_S` sets it; anything else keeps two minutes.
    #[test]
    fn the_variables_turn_the_age_limit_off_and_set_it() {
        assert_eq!(stale_setting(None, None), Some(STALE_S), "on by default");
        assert_eq!(stale_setting(Some("0"), Some("30")), None);
        assert_eq!(stale_setting(Some(" 0 "), None), None);
        assert_eq!(stale_setting(Some("1"), Some(" 45 ")), Some(45));
        assert_eq!(
            stale_setting(Some(""), Some("45")),
            Some(45),
            "only 0 is off"
        );
        assert_eq!(
            stale_setting(None, Some("0")),
            Some(STALE_S),
            "no limit of zero"
        );
        assert_eq!(stale_setting(None, Some("-5")), Some(STALE_S));
        assert_eq!(stale_setting(None, Some("1.5")), Some(STALE_S));
        assert_eq!(stale_setting(None, Some("soon")), Some(STALE_S));
    }

    /// Stale only once both the seconds and as many frames (at least
    /// [`IDLE_FRAMES`]) have passed.
    #[test]
    fn stale_takes_the_time_and_the_frames() {
        let asked = (10_000, 50);
        assert!(!stale(asked, (129_999, 1_000), 120), "a millisecond short");
        assert!(
            !stale(asked, (1 << 40, 169), 120),
            "a frame short (a slow run)"
        );
        assert!(stale(asked, (130_000, 170), 120));
        assert!(
            !stale(asked, (40_000, 109), 30),
            "30 s, but fewer than IDLE_FRAMES frames"
        );
        assert!(stale(asked, (40_000, 50 + IDLE_FRAMES), 30));
        assert!(
            !stale(asked, (5_000, 20), 30),
            "asked for after `now` was read"
        );
        assert!(stale((0, 0), (u64::MAX, u64::MAX), u64::MAX), "no overflow");
    }

    /// The age pass gives up a copy unasked past the limit, whatever memory
    /// is free, and keeps one asked for lately (by time or by frames) and
    /// one a list still holds.
    #[test]
    fn a_copy_unasked_past_the_limit_goes_and_a_recent_one_stays() {
        let p = crate::watch::tests::pool(4);
        let at = |i: usize| p + i * PAGE;
        for i in 0..4 {
            register(at(i), at(i) as u64, PAGE as u64);
        }
        let done = || (0..4).for_each(|i| unregister(at(i), at(i) as u64));
        let copies: Vec<_> = (0..4)
            .filter_map(|i| find(at(i) as u64, PAGE as u64))
            .collect();
        let Ok([old, lately, few_frames, held]) = <[_; 4]>::try_from(copies) else {
            done();
            return; // no host GPU here
        };
        let now: Stamp = (1 << 30, 1 << 20);
        let stamp = |c: &Shadow, ms: u64, frames: u64| {
            c.used_ms.store(now.0 - ms, Ordering::Relaxed);
            c.used.store(now.1 - frames, Ordering::Relaxed);
        };
        stamp(&old, 30_000, IDLE_FRAMES);
        stamp(&lately, 29_999, 1_000);
        stamp(&few_frames, 1_000_000, IDLE_FRAMES - 1);
        stamp(&held, 1_000_000, 1_000);
        let mine = |c: &Shadow| (p as u64..at(4) as u64).contains(&c.start);
        // Nothing but their entries holds the first three (a lookup's cache
        // holds weak references), and no page table names them.
        drop((old, lately, few_frames));
        assert_eq!(
            release_stale_at(now, 30, 0, mine),
            (1, PAGE as u64),
            "only the old one"
        );
        let kept = |i: usize| buffers_read()[&(at(i) as u64, at(i))].shadow.is_some();
        assert_eq!([0, 1, 2, 3].map(kept), [false, true, true, true]);
        assert_eq!(release_stale_at(now, 30, 0, mine), (0, 0), "the rest stay");
        drop(held);
        assert_eq!(
            release_stale_at(now, 30, 0, mine),
            (1, PAGE as u64),
            "a list let go of it"
        );
        assert!(!kept(3));
        // Asked for again: made again from title memory.
        assert!(find(at(0) as u64, PAGE as u64).is_some());
        assert!(kept(0));
        done();
    }

    /// The same where title memory is not tracked (what Rosetta gets for
    /// all of it): the title's constant under the busy range still reaches
    /// the copy, and copy-back still tells the shader's write from it.
    #[test]
    fn untracked_title_writes_under_a_busy_range_are_copied() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let len = 2 * PAGE;
        // Private memory without write watching is not the runtime's.
        // SAFETY: a fresh allocation, freed by the test.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(p != 0);
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            crate::watch::tests::free(p);
            return; // no host GPU here
        };
        assert!(
            copy.tracked.is_none(),
            "plain private memory is not tracked"
        );
        let title = |at: usize| (p + at) as *mut u8;
        let host = |at: usize| copy.read_host((p + at) as u64 & !3, 1)[0].to_le_bytes()[at % 4];
        copy.update(p, len);
        // The refresh below crosses an earlier snapshot fragment. Both busy
        // declarations must use the refreshed bytes as their baseline.
        copy.writing(p + PAGE + 18, 4, false);
        copy.writing(p, len, false);
        // SAFETY: (all title reads and writes below) bytes of our allocation.
        unsafe { title(PAGE + 20).write_volatile(0x55) };
        assert_eq!(
            copy.update(p + PAGE + 16, 16),
            16,
            "the busy range is copied"
        );
        assert_eq!(
            host(PAGE + 20),
            0x55,
            "the title's constant reaches the copy"
        );
        copy.write_host((p + 10) as u64, &[0xaa]);
        // SAFETY: our allocation; the CPU writes again after the refresh.
        unsafe { title(PAGE + 20).write_volatile(0x66) };
        assert_eq!(copy.copy_back(p, len), PAGE, "the shader's page goes back");
        assert_eq!(copy.copy_back(p + PAGE + 18, 4), 0, "no GPU write here");
        // SAFETY: bytes of our allocation.
        unsafe {
            assert_eq!(
                title(10).read_volatile(),
                0xaa,
                "the shader's write goes back"
            );
            assert_eq!(
                title(PAGE + 20).read_volatile(),
                0x66,
                "the later title write stays"
            );
        }
        drop(copy);
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A title buffer over a pool and, after it, a plain allocation (memory
    /// that is not the runtime's): the pool is tracked and guarded; the
    /// plain allocation's bytes are copied at each use and never guarded,
    /// so a value the title keeps there reaches the copy, and again after
    /// the title changes it.
    #[test]
    fn bytes_off_the_runtimes_memory_are_copied_at_each_use() {
        use crate::watch::tests::{MEM_WRITE_WATCH, free};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY,
            PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualQuery,
        };
        // A pool page and a plain one right after it, in two pages found free
        // (other tests allocate meanwhile: tried again if taken).
        let (pool, plain) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations where it was, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE)
                        as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let at = |q: usize, kind: u32| {
                        VirtualAlloc(
                            q as *const _,
                            PAGE,
                            MEM_RESERVE | MEM_COMMIT | kind,
                            PAGE_READWRITE,
                        ) as usize
                    };
                    let (pool, plain) = (at(p, MEM_WRITE_WATCH), at(p + PAGE, 0));
                    if p != 0 && pool == p && plain == p + PAGE {
                        return Some((pool, plain));
                    }
                    [pool, plain].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("two free pages");
        let len = 2 * PAGE;
        register(pool, pool as u64, len as u64);
        let Some(copy) = find(pool as u64, len as u64) else {
            unregister(pool, pool as u64);
            [pool, plain].into_iter().for_each(free);
            return; // no host GPU here
        };
        let word = (plain + 64) as *mut u32;
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        // SAFETY: a word of our plain allocation.
        unsafe { word.write_volatile(0x1234) };
        copy.update(pool, len);
        assert_eq!(copy.read_host(word as u64, 1), [0x1234]);
        assert!(!copy.clean(), "never clean: part of it is not tracked");
        // SAFETY: as above.
        unsafe { word.write_volatile(0x5678) };
        copy.update(pool, len);
        assert_eq!(
            copy.read_host(word as u64, 1),
            [0x5678],
            "the title's change reaches the copy"
        );
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(
            protection(plain),
            PAGE_READWRITE,
            "the plain allocation is not"
        );
        unregister(pool, pool as u64);
        // The pages stay allocated (as the other tests' pools): a copy some
        // page table still holds must not name memory reused meanwhile.
    }

    /// A busy range over a tracked pool page and the plain allocation after
    /// it still takes the title's changes on the plain page. The refresh is
    /// asked for both one changed dword and a view wider than the copy.
    #[test]
    fn untracked_title_writes_under_a_mixed_busy_range_are_copied() {
        use crate::watch::tests::{MEM_WRITE_WATCH, free};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // A pool page and a plain one right after it, in two pages found free
        // (other tests allocate meanwhile: tried again if taken).
        let (pool, plain) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations where it was, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE)
                        as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let at = |q: usize, kind: u32| {
                        VirtualAlloc(
                            q as *const _,
                            PAGE,
                            MEM_RESERVE | MEM_COMMIT | kind,
                            PAGE_READWRITE,
                        ) as usize
                    };
                    let (pool, plain) = (at(p, MEM_WRITE_WATCH), at(p + PAGE, 0));
                    if p != 0 && pool == p && plain == p + PAGE {
                        return Some((pool, plain));
                    }
                    [pool, plain].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("two free pages");
        let len = 2 * PAGE;
        register(pool, pool as u64, len as u64);
        let Some(copy) = find(pool as u64, len as u64) else {
            unregister(pool, pool as u64);
            [pool, plain].into_iter().for_each(free);
            return; // no host GPU here
        };
        let tracked = copy.tracked.as_ref().expect("the pool page is tracked");
        assert_eq!(tracked.untracked(pool, pool + len), [(plain, plain + PAGE)]);
        assert!(!copy.clean(), "the plain page is always refreshed");
        let word = (plain + 64) as *mut u32;
        // SAFETY: (all title reads and writes below) bytes of our allocation.
        unsafe { word.write_volatile(0x1234_5678) };
        assert_eq!(
            copy.update(pool, len),
            len,
            "the initial contents reach the copy"
        );
        assert_eq!(copy.read_host(word as u64, 1), [0x1234_5678]);
        // An earlier list declares the whole mixed range as written by shaders.
        copy.writing(pool, len, false);
        // SAFETY: a dword of our plain allocation.
        unsafe { word.write_volatile(0x90ab_cdef) };
        assert_eq!(copy.update(word as usize, 4), 4, "the busy dword is copied");
        assert_eq!(
            copy.read_host(word as u64, 1),
            [0x90ab_cdef],
            "the title's dword reaches the copy"
        );
        // SAFETY: as above.
        unsafe { word.write_volatile(0xfedc_ba09) };
        let expected_widened = if shadow_keep_enabled() {
            KEEP_PIECE
        } else {
            PAGE
        };
        assert_eq!(
            copy.update(pool - 16, len + 32),
            expected_widened,
            "a widened busy view takes the plain page"
        );
        assert_eq!(
            copy.read_host(word as u64, 1),
            [0xfedc_ba09],
            "the later dword reaches the copy too"
        );
        assert_eq!(
            copy.copy_back(pool, len),
            0,
            "the refreshed copy holds no shader write"
        );
        unregister(pool, pool as u64);
        // The pages stay allocated (as the other tests' pools): a copy some
        // page table still holds must not name memory reused meanwhile.
    }

    /// On a shadow spanning a tracked pool page and an untracked plain
    /// committed page, CPU writes on the untracked page right before
    /// `copy_back_marked`, `copy_back_page`, or `copy_back` must never be
    /// clobbered, and the plain page must never be guarded read-only.
    #[test]
    fn mixed_shadow_copy_back_preserves_cpu_writes_and_untracked_writability() {
        use crate::watch::tests::{MEM_WRITE_WATCH, free};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualQuery,
        };
        let (pool, plain) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then two
                // adjacent allocations where it was.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE)
                        as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let at = |q: usize, kind: u32| {
                        VirtualAlloc(
                            q as *const _,
                            PAGE,
                            MEM_RESERVE | MEM_COMMIT | kind,
                            PAGE_READWRITE,
                        ) as usize
                    };
                    let (pool, plain) = (at(p, MEM_WRITE_WATCH), at(p + PAGE, 0));
                    if p != 0 && pool == p && plain == p + PAGE {
                        return Some((pool, plain));
                    }
                    [pool, plain].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("two free pages");
        let len = 2 * PAGE;
        register(pool, pool as u64, len as u64);
        let Some(copy) = find(pool as u64, len as u64) else {
            unregister(pool, pool as u64);
            [pool, plain].into_iter().for_each(free);
            return;
        };
        let protect_of = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: valid out pointer.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        let gpu_word = plain as *mut u32;
        let cpu_word = (plain + 16) as *mut u32;

        // 1) `copy_back_marked` on the untracked plain page must not clobber a
        //    CPU write made before copy-back, nor guard the plain page.
        // SAFETY: bytes inside our plain allocation.
        unsafe {
            gpu_word.write_volatile(0x1111_1111);
            cpu_word.write_volatile(0x2222_2222);
        }
        copy.update(pool, len);
        // Simulate a GPU write to `[0..4)` of `plain` in the shadow buffer.
        // SAFETY: inside the shadow mapping (`plain` is at offset `PAGE`).
        unsafe { (copy.data.add(PAGE) as *mut u32).write(0xDEAD_BEEF) };
        // CPU writes `[16..20)` right before `copy_back_marked`.
        // SAFETY: bytes inside our plain allocation.
        unsafe { cpu_word.write_volatile(0xCAFE_BABE) };
        copy.copy_back_marked(&[plain]);
        // SAFETY: reading back our plain allocation.
        let cpu_after = unsafe { cpu_word.read_volatile() };
        assert_eq!(
            cpu_after, 0xCAFE_BABE,
            "copy_back_marked must not clobber CPU write on untracked page"
        );
        assert_eq!(
            protect_of(plain),
            PAGE_READWRITE,
            "copy_back_marked must not guard untracked plain memory"
        );

        // 2) `copy_back_page` on the untracked plain page must not clobber a
        //    CPU write made before copy-back, nor guard the plain page.
        // SAFETY: bytes inside our plain allocation.
        unsafe {
            gpu_word.write_volatile(0x1111_1111);
            cpu_word.write_volatile(0x2222_2222);
        }
        copy.update(pool, len);
        // SAFETY: inside the shadow mapping.
        unsafe { (copy.data.add(PAGE) as *mut u32).write(0xDEAD_BEEF) };
        // SAFETY: bytes inside our plain allocation.
        unsafe { cpu_word.write_volatile(0xCAFE_BABE) };
        copy.copy_back_page(plain);
        // SAFETY: reading back our plain allocation.
        let cpu_after = unsafe { cpu_word.read_volatile() };
        assert_eq!(
            cpu_after, 0xCAFE_BABE,
            "copy_back_page must not clobber CPU write on untracked page"
        );
        assert_eq!(
            protect_of(plain),
            PAGE_READWRITE,
            "copy_back_page must not guard untracked plain memory"
        );

        // 3) Declared `copy_back` 3-way merges GPU + CPU writes and leaves the
        //    plain page writable.
        // SAFETY: bytes inside our plain allocation.
        unsafe {
            gpu_word.write_volatile(0x1111_1111);
            cpu_word.write_volatile(0x2222_2222);
        }
        copy.update(pool, len);
        copy.writing(plain, PAGE, false);
        // SAFETY: inside the shadow mapping.
        unsafe { (copy.data.add(PAGE) as *mut u32).write(0xDEAD_BEEF) };
        // SAFETY: bytes inside our plain allocation.
        unsafe { cpu_word.write_volatile(0xCAFE_BABE) };
        copy.copy_back(plain, PAGE);
        // SAFETY: reading back our plain allocation.
        unsafe {
            assert_eq!(gpu_word.read_volatile(), 0xDEAD_BEEF, "GPU write merged");
            assert_eq!(cpu_word.read_volatile(), 0xCAFE_BABE, "CPU write preserved");
        }
        assert_eq!(
            protect_of(plain),
            PAGE_READWRITE,
            "declared copy_back must not guard untracked plain memory"
        );

        unregister(pool, pool as u64);
    }

    /// Runs of the shared buffers start a whole number of elements (and of
    /// 256 bytes) in, do not overlap, and join again when given back.
    #[test]
    fn arena_runs_are_aligned_to_their_elements_and_join_again() {
        if host().is_none() {
            return; // no host GPU here
        }
        let mut arena = Arena::default();
        let (_, _, _, a) = arena.take(100, 456).unwrap();
        let (_, _, _, b) = arena.take(5000, 16).unwrap();
        let (_, _, _, c) = arena.take(4, 4).unwrap();
        assert!(a.offset % 456 == 0 && a.offset % 256 == 0 && b.offset % 256 == 0);
        let mut runs = [a, b, c].map(|s| (s.offset, s.offset + s.len));
        runs.sort_unstable();
        assert!(runs.windows(2).all(|w| w[0].1 <= w[1].0), "{runs:?}");
        for s in [b, a, c] {
            arena.give_back(s);
        }
        assert_eq!(arena.chunks.len(), 1);
        assert_eq!(arena.chunks[&0].free.len(), 1, "one free run again");
        // Larger than a buffer: one of its own.
        let (_, _, _, d) = arena.take(CHUNK + 1, 4).unwrap();
        assert_eq!((arena.chunks.len(), d.chunk), (2, 1));
    }

    /// Ranges shaders write far apart are kept apart (not the copy between
    /// them); what the GPU wrote goes back once, whichever overlapping
    /// ranges declared it, and nothing else does.
    #[test]
    fn snapshots_cover_the_declared_ranges_and_writes_go_back_once() {
        let p = crate::watch::tests::pool(4);
        let len = 4 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        copy.update(p, len);
        let bytes = |s: &Shadow| s.before.lock().unwrap().len();
        copy.writing(p + 16, 64, false);
        copy.writing(p + 3 * PAGE, 100, false);
        assert_eq!(bytes(&copy), 164, "two segments");
        copy.writing(p + PAGE + 4, 4, false);
        copy.writing(p + PAGE, 2 * PAGE, false);
        copy.writing(p + PAGE, PAGE, false);
        copy.writing(p + 80, 8, false);
        assert_eq!(bytes(&copy), 72 + 2 * PAGE + 100, "no bytes captured twice");
        // The GPU writes inside two ranges.
        copy.write_host((p + 20) as u64, &[1, 2, 3]);
        copy.write_host((p + PAGE + 5) as u64, &[9]);
        assert_eq!(
            copy.copy_back(p + 16, 64),
            64,
            "the range's part of the piece"
        );
        assert_eq!(
            copy.copy_back(p + PAGE, 2 * PAGE),
            PAGE,
            "the piece written"
        );
        assert_eq!(copy.copy_back(p + PAGE, PAGE), 0, "compared once");
        assert_eq!(copy.copy_back(p + PAGE + 4, 4), 0, "the copied bytes agree");
        assert_eq!(copy.copy_back(p + 3 * PAGE, 100), 0);
        assert_eq!(copy.copy_back(p + 80, 8), 0);
        // SAFETY: our pool.
        let title = |at: usize| unsafe { (at as *const u8).read_volatile() };
        assert_eq!(
            [
                title(p + 20),
                title(p + 21),
                title(p + 22),
                title(p + PAGE + 5)
            ],
            [1, 2, 3, 9]
        );
        assert_eq!(bytes(&copy), 0, "the snapshot goes with the last range");
        unregister(p, p as u64);
    }

    #[test]
    fn copy_back_batches_multi_page_writes_and_preserves_untouched_bytes() {
        let p = crate::watch::tests::pool(4);
        let len = 4 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            crate::watch::tests::free(p);
            return;
        };
        copy.update(p, len);
        copy.writing(p, len, false);
        for page in 0..4 {
            copy.write_host((p + page * PAGE + 128) as u64, &[0xA0 + page as u8, 0xB0]);
            // SAFETY: distinct offset inside our pool page.
            unsafe { ((p + page * PAGE + 4096) as *mut u8).write_volatile(0x50 + page as u8) };
        }
        assert_eq!(copy.copy_back(p, len), len);
        for page in 0..4 {
            // SAFETY: inside our pool page.
            unsafe {
                assert_eq!(
                    ((p + page * PAGE + 128) as *const u8).read_volatile(),
                    0xA0 + page as u8
                );
                assert_eq!(((p + page * PAGE + 129) as *const u8).read_volatile(), 0xB0);
                assert_eq!(
                    ((p + page * PAGE + 4096) as *const u8).read_volatile(),
                    0x50 + page as u8
                );
            }
        }
        unregister(p, p as u64);
        drop(copy);
        crate::watch::tests::free(p);
    }

    /// Publishing a widened view cannot miss a source update that runs while
    /// its first copy is being made.
    #[test]
    fn widened_publication_serializes_with_source_updates() {
        if host().is_none() {
            return; // no host GPU here
        }
        let p = crate::watch::tests::pool(1);
        let len = 4 * 12;
        let first = [
            1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009,
        ];
        // SAFETY: 48 bytes of our pool page.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr().cast::<u8>(), p as *mut u8, len) };
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            crate::watch::tests::free(p);
            return;
        };
        copy.update(p, len);

        let ready = Arc::new(std::sync::Barrier::new(3));
        let resume = Arc::new(std::sync::Barrier::new(2));
        WIDENED_AFTER_REFRESH
            .lock()
            .unwrap()
            .push((p as u64, (ready.clone(), resume.clone())));
        let started = Arc::new(AtomicBool::new(false));
        let making = copy.clone();
        let constructor = std::thread::spawn(move || making.widened(p as u64, len as u64, 1));
        let updating = copy.clone();
        let update_started = started.clone();
        let updater = {
            let ready = ready.clone();
            std::thread::spawn(move || {
                ready.wait();
                update_started.store(true, Ordering::Release);
                let changed = [0x1111_1111, 0x2222_2222, 0x3333_3333];
                // SAFETY: one 12-byte element of our pool page.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        changed.as_ptr().cast::<u8>(),
                        (p + 12) as *mut u8,
                        12,
                    )
                };
                updating.update(p, len)
            })
        };
        ready.wait();
        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // Without the source lock the update finishes here; with it, the
        // updater waits until construction publishes and releases the lock.
        std::thread::sleep(std::time::Duration::from_millis(20));
        resume.wait();
        let widened = constructor.join().unwrap().expect("a widened view");
        assert!(updater.join().unwrap() > 0, "the source update runs");
        WIDENED_AFTER_REFRESH
            .lock()
            .unwrap()
            .retain(|(start, _)| *start != p as u64);
        assert_eq!(
            widened.read_host(16),
            [
                1000,
                2000,
                3000,
                1,
                0x1111_1111,
                0x2222_2222,
                0x3333_3333,
                1,
                1006,
                2006,
                3006,
                1,
                1009,
                2009,
                3009,
                1,
            ]
        );
        drop((widened, copy));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A widened view follows GPU-written bytes when the computed-memory
    /// copy-back path puts the normal shadow's page into title memory.
    #[test]
    fn widened_views_follow_computed_copy_back_pages() {
        if host().is_none() {
            return; // no host GPU here
        }
        let p = crate::watch::tests::pool(1);
        let len = 4 * 12;
        let first = [
            1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009,
        ];
        // SAFETY: 48 bytes of our pool page.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr().cast::<u8>(), p as *mut u8, len) };
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            crate::watch::tests::free(p);
            return;
        };
        copy.update(p, len);
        let widened = copy
            .widened(p as u64, len as u64, 1)
            .expect("a widened view");
        let changed = [0x1111_1111, 0x2222_2222, 0x3333_3333];
        // SAFETY: one 12-byte element of the mapped shadow, as a GPU write.
        unsafe {
            std::ptr::copy_nonoverlapping(changed.as_ptr().cast::<u8>(), copy.data.add(12), 12)
        };
        assert!(copy.copy_back_page(p) > 0, "the GPU-written page goes back");
        assert_eq!(
            widened.read_host(16),
            [
                1000,
                2000,
                3000,
                1,
                0x1111_1111,
                0x2222_2222,
                0x3333_3333,
                1,
                1006,
                2006,
                3006,
                1,
                1009,
                2009,
                3009,
                1,
            ]
        );
        let same = [0x4444_4444, 0x5555_5555, 0x6666_6666];
        // SAFETY: title memory and its mapped shadow already hold the same
        // GPU-written element, so copy-back takes its zero-write early return.
        unsafe {
            std::ptr::copy_nonoverlapping(same.as_ptr().cast::<u8>(), (p + 24) as *mut u8, 12);
            std::ptr::copy_nonoverlapping(same.as_ptr().cast::<u8>(), copy.data.add(24), 12);
        }
        assert_eq!(copy.copy_back_page(p), 0, "title memory already matches");
        assert_eq!(
            widened.read_host(16),
            [
                1000,
                2000,
                3000,
                1,
                0x1111_1111,
                0x2222_2222,
                0x3333_3333,
                1,
                0x4444_4444,
                0x5555_5555,
                0x6666_6666,
                1,
                1009,
                2009,
                3009,
                1,
            ]
        );
        drop((widened, copy));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A widened view follows GPU-written bytes that stay in the normal
    /// shadow for the next submission instead of going back to title memory.
    #[test]
    fn widened_views_follow_kept_gpu_writes() {
        if host().is_none() {
            return; // no host GPU here
        }
        let p = crate::watch::tests::pool(1);
        let len = 4 * 12;
        let first = [
            1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009,
        ];
        // SAFETY: 48 bytes of our pool page.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr().cast::<u8>(), p as *mut u8, len) };
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            crate::watch::tests::free(p);
            return;
        };
        copy.update(p, len);
        let widened = copy
            .widened(p as u64, len as u64, 1)
            .expect("a widened view");
        copy.writing(p, len, false);
        let changed = [0x1111_1111, 0x2222_2222, 0x3333_3333];
        // SAFETY: one 12-byte element of the mapped shadow, as a GPU write.
        unsafe {
            std::ptr::copy_nonoverlapping(changed.as_ptr().cast::<u8>(), copy.data.add(12), 12)
        };
        copy.keep_writes(p, len);
        assert_eq!(
            widened.read_host(16),
            [
                1000,
                2000,
                3000,
                1,
                0x1111_1111,
                0x2222_2222,
                0x3333_3333,
                1,
                1006,
                2006,
                3006,
                1,
                1009,
                2009,
                3009,
                1,
            ]
        );
        drop((widened, copy));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A write through a distinct exact shadow patches the touched bytes of
    /// a widened element even when that shadow does not hold all 12 bytes.
    #[test]
    fn widened_views_patch_partial_elements_from_another_shadow() {
        if host().is_none() {
            return; // no host GPU here
        }
        let host = host().unwrap();
        // A title range no other test uses: `widened::sync` patches every
        // live widened view a write overlaps, other tests' views as well
        // (tests run at the same time). Nothing is mapped this low.
        let start = 0x1000u64;
        let (parent_buffer, parent_data) = host.shared_buffer(48).unwrap();
        // SAFETY: a live buffer.
        let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
        let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, 48);
        // SAFETY: the parent shadow's 48 bytes.
        unsafe { std::ptr::write_bytes(parent_data, 0, 48) };

        let (writer_buffer, writer_data) = host.shared_buffer(16).unwrap();
        // SAFETY: a live buffer.
        let writer_gpu = unsafe { writer_buffer.GetGPUVirtualAddress() };
        let writer = Shadow::new(writer_buffer, writer_data, writer_gpu, start + 9, 15);
        let changed: [u8; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        // SAFETY: the exact shadow's bytes, standing in for an unaligned UAV write.
        unsafe { std::ptr::copy_nonoverlapping(changed.as_ptr(), writer_data, 15) };
        let (overlap_buffer, overlap_data) = host.shared_buffer(12).unwrap();
        // SAFETY: a live buffer.
        let overlap_gpu = unsafe { overlap_buffer.GetGPUVirtualAddress() };
        let overlap = Shadow::new(overlap_buffer, overlap_data, overlap_gpu, start + 10, 10);
        let overlaid: [u8; 10] = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110];
        // SAFETY: the second exact shadow's bytes.
        unsafe { std::ptr::copy_nonoverlapping(overlaid.as_ptr(), overlap_data, 10) };

        let widened = parent.widened(start, 48, 1).expect("a widened view");
        let list = host.new_list().unwrap();
        let writes = [
            (writer, start as usize + 9, 15),
            (overlap, start as usize + 10, 10),
        ];
        assert!(
            crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new()).is_some()
        );
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            widened.read_host(8),
            [
                0,
                0,
                0x6665_0100,
                1,
                0x6a69_6867,
                0x6e6d_6c6b,
                0x0f0e_0d0c,
                1
            ]
        );
    }

    /// Partial patches through different exact shadows compose across
    /// barriers instead of resetting earlier widened-only bytes.
    #[test]
    fn widened_views_compose_patches_across_barriers() {
        use windows::core::Interface;

        if host().is_none() {
            return;
        }
        let host = host().unwrap();
        // A title range of its own, as in
        // `widened_views_patch_partial_elements_from_another_shadow`.
        let start = 0x2000u64;
        let (parent_buffer, parent_data) = host.shared_buffer(12).unwrap();
        // SAFETY: a live buffer.
        let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
        let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, 12);
        // SAFETY: the parent shadow's 12 bytes.
        unsafe { std::ptr::write_bytes(parent_data, 0, 12) };
        let widened = parent.widened(start, 12, 1).expect("a widened view");

        let (first_buffer, first_data) = host.shared_buffer(8).unwrap();
        // SAFETY: a live buffer.
        let first_gpu = unsafe { first_buffer.GetGPUVirtualAddress() };
        let first = Shadow::new(first_buffer, first_data, first_gpu, start + 2, 4);
        let first_bytes = [1u8, 2, 3, 4];
        // SAFETY: the first exact shadow's four bytes.
        unsafe { std::ptr::copy_nonoverlapping(first_bytes.as_ptr(), first_data, 4) };
        let list = host.new_list().unwrap();
        let writes = [(first.clone(), start as usize + 2, 4)];
        assert!(
            crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new()).is_some()
        );
        list.close();
        host.execute(&[&list]);
        assert_eq!(widened.read_host(4), [0x0201_0000, 0x0000_0403, 0, 1]);

        let (second_buffer, second_data) = host.shared_buffer(8).unwrap();
        // SAFETY: a live buffer.
        let second_gpu = unsafe { second_buffer.GetGPUVirtualAddress() };
        let second = Shadow::new(second_buffer, second_data, second_gpu, start + 6, 4);
        let second_bytes = [5u8, 6, 7, 8];
        // SAFETY: the second exact shadow's four bytes.
        unsafe { std::ptr::copy_nonoverlapping(second_bytes.as_ptr(), second_data, 4) };
        let list = host.new_list().unwrap();
        let writes = [
            (first, start as usize + 2, 4),
            (second, start as usize + 6, 4),
        ];
        let ready = std::collections::HashSet::from([widened.buffer.as_raw() as usize]);
        assert!(crate::widened::sync(&list, &writes[..1], &writes[1..], &ready).is_some());
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            widened.read_host(4),
            [0x0201_0000, 0x0605_0403, 0x0000_0807, 1]
        );
    }

    /// A shadow of `len` bytes at title address `start`, on a buffer of its
    /// own (no title memory behind it).
    fn loose_shadow(start: u64, len: u64) -> Arc<Shadow> {
        let (buffer, data) = host().unwrap().shared_buffer(len).unwrap();
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        Shadow::new(buffer, data, gpu, start, len)
    }

    /// The world's lists keep tens of thousands of widened writes and meet
    /// hundreds of barriers a frame: each barrier takes the writes since the
    /// last one into the list's history without copying the history (it
    /// made a 2 MB copy and grew it, ~55 times a frame), and the buffers stay
    /// with the list from barrier to barrier and from one use to the next,
    /// so a list used again the same way grows none of them.
    #[test]
    fn widened_writes_keep_their_buffers_across_barriers_and_uses() {
        if host().is_none() {
            return; // no host GPU here
        }
        let host = host().unwrap();
        // A widened view (so barriers widen), and a copy UAVs write that it
        // does not overlap (no widening work, only the bookkeeping).
        let parent = loose_shadow(0x1000, 48);
        let _widened = parent.widened(0x1000, 48, 1).expect("a widened view");
        let written = loose_shadow(0x10_0000, 0x1000);
        let list = host.new_list().unwrap();
        const WRITES: usize = 20_000;
        let mut kept = None;
        for round in 0..2 {
            let mut pointers = Vec::new();
            for barrier in 1..=3 {
                for i in 0..WRITES {
                    list.mark_widened_write(&written, 0x10_0000 + (i * 8) % 0x1000, 8);
                }
                list.sync_widened();
                let (history, at, writes, waiting) = list.widened_state();
                if history.is_empty() {
                    return; // the widening pass cannot run on this adapter
                }
                assert_eq!(
                    history.len(),
                    barrier * WRITES,
                    "every write in the history"
                );
                assert!(!waiting, "nothing left for the next barrier");
                pointers.push((at, writes));
            }
            // The writes' buffer serves every barrier.
            assert!(
                pointers.iter().all(|p| p.1 == pointers[0].1),
                "round {round}"
            );
            if let Some(kept) = kept {
                assert!(
                    pointers.iter().all(|&p| p == kept),
                    "the second use grows nothing"
                );
            }
            kept = Some(pointers[2]);
            list.close();
            list.reset();
        }
    }

    /// A heap named by several heap-writing draws before one barrier counts
    /// at its last place, once: of two equal writes the later decides what
    /// a widened view takes, and each takes the copies as they are at the
    /// barrier.
    #[test]
    fn a_heap_written_twice_before_a_barrier_is_expanded_once_at_its_last_place() {
        if host().is_none() {
            return; // no host GPU here
        }
        let host = host().unwrap();
        let written = loose_shadow(0x20_0000, 0x1000);
        let viewed = Arc::new(crate::bindless::Viewed::default());
        viewed.add_unordered(&written, 0x20_0000, 0x100);
        viewed.add_unordered(&written, 0x20_0800, 0x100);
        let list = host.new_list().unwrap();
        list.mark_widened_heap(&viewed);
        list.mark_widened_write(&written, 0x20_0400, 16);
        list.mark_widened_heap(&viewed);
        list.sync_widened();
        let (history, ..) = list.widened_state();
        if history.is_empty() {
            return; // the widening pass cannot run on this adapter
        }
        assert_eq!(
            history,
            [(0x20_0400, 16), (0x20_0000, 0x100), (0x20_0800, 0x100)]
        );
        list.close();
    }

    /// A shader writes the copy a widened view is patched from earlier in
    /// the same list, a UAV barrier between: the patch's copy out of that
    /// copy takes what the shader wrote. A UAV barrier orders UAV accesses
    /// only, and D3DMetal ran the copy before the shader's writes landed.
    #[test]
    fn a_widened_patch_takes_what_a_shader_wrote_before_it_in_the_list() {
        use crate::compute::{Param, pipeline};
        const SHADER: &str = r#"
cbuffer C : register(b0) { uint count; uint seed; };
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x < count) {
        uint v = id.x;
        [loop] for (uint k = 0; k < 256; ++k) {
            v = v * 1664525u + 1013904223u;
        }
        dst.Store(id.x * 4, id.x + seed + (v & 0u));
    }
}
"#;
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Ok((root, pso)) = pipeline(
            SHADER,
            windows::core::s!("widen_after_uav_writes"),
            0,
            &[
                Param::Constants {
                    register: 0,
                    count: 2,
                },
                Param::Uav { register: 0 },
            ],
        ) else {
            return; // no shader compiler here
        };
        // A title range of its own, as in
        // `widened_views_patch_partial_elements_from_another_shadow`.
        const ELEMENTS: u64 = 8192;
        let start = 0x10_0000u64;
        let bytes = ELEMENTS * 12;
        let (parent_buffer, parent_data) = host.shared_buffer(bytes).unwrap();
        // SAFETY: a live buffer.
        let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
        let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, bytes);
        // SAFETY: the parent shadow's bytes.
        unsafe { std::ptr::write_bytes(parent_data, 0, bytes as usize) };
        // A distinct shadow one dword in: its writes patch the view.
        let len = bytes - 4;
        let (writer_buffer, writer_data) = host.shared_buffer(len).unwrap();
        // SAFETY: a live buffer.
        let writer_gpu = unsafe { writer_buffer.GetGPUVirtualAddress() };
        // SAFETY: the writer's bytes, stale until the shader writes them.
        unsafe { std::ptr::write_bytes(writer_data, 0xee, len as usize) };
        let writer = Shadow::new(writer_buffer, writer_data, writer_gpu, start + 4, len);
        let widened = parent.widened(start, bytes, 1).expect("a widened view");
        let seed = 0x5000_0000u32;
        let dwords = (len / 4) as u32;
        let list = host.new_list().unwrap();
        let constants = [dwords, seed];
        HostCompute::set_compute_root_signature(&list, &root);
        HostCompute::set_pipeline_state(&list, &pso);
        HostCompute::set_compute_constants(&list, 0, &constants, 0);
        HostCompute::set_compute_uav(&list, 1, writer_gpu);
        HostCompute::dispatch(&list, dwords.div_ceil(64), 1, 1);
        HostCommands::uav_barrier(&list);
        list.keep(&root);
        list.keep(&pso);
        let writes = [(writer.clone(), start as usize + 4, len as usize)];
        assert!(
            crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new()).is_some()
        );
        list.close();
        host.execute(&[&list]);
        let got = widened.read_host(ELEMENTS as usize * 4);
        // Title dword k (from 1) is the writer's dword k - 1; dword 0 the
        // parent's 0; each element's fourth dword the view's 1.
        let want = |i: usize| match (i / 4 * 3 + i % 4, i % 4) {
            (_, 3) => 1,
            (0, _) => 0,
            (k, _) => seed + k as u32 - 1,
        };
        let stale = (0..got.len()).filter(|&i| got[i] != want(i)).count();
        assert_eq!(
            stale,
            0,
            "{stale} of {} widened dwords miss the shader's writes",
            got.len()
        );
        drop((widened, writer, parent));
    }

    /// An element-aligned shadow that starts after the widened view cannot
    /// back the direct source root SRV; it must use the composed patch path.
    #[test]
    fn widened_views_patch_an_aligned_later_shadow() {
        if host().is_none() {
            return;
        }
        let host = host().unwrap();
        // A title range of its own, as in
        // `widened_views_patch_partial_elements_from_another_shadow`.
        let start = 0x3000u64;
        let (parent_buffer, parent_data) = host.shared_buffer(24).unwrap();
        // SAFETY: a live buffer.
        let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
        let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, 24);
        // SAFETY: the parent shadow's 24 bytes.
        unsafe { std::ptr::write_bytes(parent_data, 0, 24) };
        let widened = parent.widened(start, 24, 1).expect("a widened view");

        let (later_buffer, later_data) = host.shared_buffer(12).unwrap();
        // SAFETY: a live buffer.
        let later_gpu = unsafe { later_buffer.GetGPUVirtualAddress() };
        let later = Shadow::new(later_buffer, later_data, later_gpu, start + 12, 12);
        let changed: [u8; 12] = [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];
        // SAFETY: the later shadow's one element.
        unsafe { std::ptr::copy_nonoverlapping(changed.as_ptr(), later_data, 12) };
        let list = host.new_list().unwrap();
        let writes = [(later, start as usize + 12, 12)];
        assert!(
            crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new()).is_some()
        );
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            widened.read_host(8),
            [0, 0, 0, 1, 0x1817_1615, 0x1c1b_1a19, 0x201f_1e1d, 1]
        );
    }

    /// Pages shaders marked (`copy_back_marks`, `tarpon_shader::emit`
    /// "Write marks") go back by the bytes the GPU changed. The title writes
    /// a marked page after the copy took it (the guard saves its bytes from
    /// before) and a page nobody marked: the shader's byte and the title's
    /// both stay in the first; the second keeps the title's, and the copy's
    /// byte there (no mark) is not put back. The bits are cleared.
    #[test]
    fn marked_pages_go_back_by_the_bytes_the_gpu_changed() {
        let p = crate::watch::tests::pool(3);
        let len = 3 * PAGE;
        register(p, p as u64, len as u64);
        let (Some(copy), Some(b)) = (find(p as u64, len as u64), bitmap(false)) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let base = copy.marks.expect("tracked memory gets mark bits") as usize;
        assert_eq!(
            copy.mark_entry(p as u64 + PAGE as u64 + 8),
            Some((base as u32 + 1, 8))
        );
        // Held as a submission holds it, from the copy taking the pages to
        // their copy-back: the bitmap is shared, and another test's
        // submission refreshes every dirty copy its page tables reach,
        // this one too, which put the title's bytes over the shader's in
        // page 1 between the title's writes and the copy-back. A real
        // submission ahead lands first (`flight::before_refresh`); this one
        // has no flight to land.
        let quiet = host().and_then(|h| h.quiet());
        copy.update(p, len);
        copy.writing(p, len, true);
        assert_eq!(copy.before.lock().unwrap().len(), 0, "no snapshot");
        // The shaders write a byte in each page; the title writes pages 1
        // and 2 meanwhile.
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + PAGE + 20) as u64, &[0xbb]);
        copy.write_host((p + 2 * PAGE + 30) as u64, &[0xcc]);
        let title = |at: usize| (p + at) as *mut u8;
        // SAFETY: (title writes and reads below) bytes of our pool.
        unsafe {
            title(PAGE + 40).write_volatile(0x11);
            title(2 * PAGE + 50).write_volatile(0x22);
        }
        // The shaders marked pages 0 and 1.
        let bits = b.data as *mut u32;
        for n in [base, base + 1] {
            // SAFETY: a dword of the mapped bitmap.
            unsafe { *bits.add(n / 32) |= 1 << (n % 32) };
        }
        copy_back_marks(&[], false);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { title(at).read_volatile() };
        assert_eq!(read(10), 0xaa, "the shader's byte, page 0");
        assert_eq!(
            (read(PAGE + 20), read(PAGE + 40)),
            (0xbb, 0x11),
            "both writers' bytes, page 1"
        );
        assert_eq!(
            (read(2 * PAGE + 30), read(2 * PAGE + 50)),
            (0, 0x22),
            "page 2 not marked"
        );
        // SAFETY: dwords of the mapped bitmap.
        let left: u32 = (base / 32..=(base + 1) / 32)
            .map(|w| unsafe { *bits.add(w) })
            .fold(0, |a, w| a | w);
        assert_eq!(left, 0, "bits cleared");
        drop(quiet);
        assert_eq!(copy.copy_back(p, len), 0, "nothing kept to compare");
        unregister(p, p as u64);
    }

    #[test]
    fn marked_writeback_copies_adjacent_pages_and_keeps_gaps_and_edges() {
        let Some(host) = host() else {
            return;
        };
        let base = crate::watch::tests::pool(4);
        let start = base + 32;
        let end = base + 4 * PAGE - 32;
        let len = end - start;
        let (buffer, data) = host.shared_buffer(len as u64).unwrap();
        // SAFETY: a live D3D12 buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let copy = Shadow::new(buffer, data, gpu, start as u64, len as u64);
        assert!(copy.marked(), "the title allocation is tracked");
        // SAFETY: a private allocation of four pages, untouched by the GPU.
        unsafe { (base as *mut u8).write_bytes(0x11, 4 * PAGE) };
        copy.update(start, len);
        let changed = [(start, 0xaa), (base + PAGE, 0xbb), (end - 1, 0xcc)];
        for (at, byte) in changed {
            copy.write_host(at as u64, &[byte]);
        }

        let pages = [base, base + PAGE, base + 2 * PAGE, base + 3 * PAGE];
        assert_eq!(copy.copy_back_marked(&pages), len - PAGE);
        // SAFETY: all sampled addresses lie inside our allocation.
        let read = |at: usize| unsafe { (at as *const u8).read_volatile() };
        for (at, byte) in changed {
            assert_eq!(read(at), byte);
        }
        for at in [start - 1, base + 2 * PAGE, end] {
            assert_eq!(read(at), 0x11);
        }
        assert_eq!(copy.copy_back_marked(&pages), 0);
        drop(copy);
        crate::watch::tests::free(base);
    }

    /// Marks of shaders using title memory stay out of title memory while
    /// their results are held back, and are cleared; the other shaders'
    /// marks of the same submission go back.
    #[test]
    fn marks_of_shaders_using_title_memory_are_held_back() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let (Some(copy), Some(others), Some(memory)) =
            (find(p as u64, len as u64), bitmap(false), bitmap(true))
        else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let base = copy.marks.expect("tracked memory gets mark bits") as usize;
        copy.update(p, len);
        copy.writing(p, len, true);
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + PAGE + 10) as u64, &[0xbb]);
        // Page 0 marked by another shader, page 1 by one using title memory.
        // Held as a submission holds the bitmaps (as in the test above).
        let quiet = host().and_then(|h| h.quiet());
        for (b, n) in [(others, base), (memory, base + 1)] {
            // SAFETY: a dword of the mapped bitmap.
            unsafe { *(b.data as *mut u32).add(n / 32) |= 1 << (n % 32) };
        }
        copy_back_marks(&[], true);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { ((p + at) as *const u8).read_volatile() };
        assert_eq!((read(10), read(PAGE + 10)), (0xaa, 0), "page 1 held back");
        assert_eq!(
            // SAFETY: a dword of the mapped bitmap.
            unsafe { *(memory.data as *const u32).add((base + 1) / 32) } & 1 << ((base + 1) % 32),
            0,
            "cleared"
        );
        drop(quiet);
        unregister(p, p as u64);
    }

    /// What a frame withheld leaves every host copy of its memory at the
    /// frame's end (run textures9's shape): in frame N a program using title
    /// memory writes a record into the copies and the frame misses, so it
    /// stays out of title memory but in the copies for the GPU; in frame
    /// N+1, which misses nothing, a program reading the record must see
    /// title memory's bytes, not frame N's, in a title buffer's copy and in
    /// an inner buffer's copy of the same pages alike.
    #[test]
    fn what_a_frame_withholds_leaves_the_copies_at_its_end() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        // SAFETY: a byte of our pool.
        unsafe { ((p + 16) as *mut u8).write_volatile(0x11) };
        register(p, p as u64, len as u64);
        register(p + 1, p as u64, PAGE as u64);
        let (Some(outer), Some(inner)) = (find(p as u64, len as u64), find(p as u64 + 16, 16))
        else {
            unregister(p + 1, p as u64);
            unregister(p, p as u64);
            return; // no host GPU here
        };
        assert!(!Arc::ptr_eq(&outer, &inner));
        let byte = |c: &Shadow| c.read_host(p as u64 + 16, 1)[0] & 0xff;
        for c in [&outer, &inner] {
            let (start, n) = c.range();
            c.update(start as usize, n as usize);
            c.writing(start as usize, n as usize, false);
            c.write_host(p as u64 + 16, &[0x22]);
            c.keep_writes(start as usize, n as usize);
        }
        crate::memory::drop_withheld(p + 16, 4);
        assert_eq!(
            (byte(&outer), byte(&inner)),
            (0x22, 0x22),
            "frame N: the GPU's copies keep it"
        );
        crate::memory::log_frame();
        for c in [&outer, &inner] {
            let (start, n) = c.range();
            c.update(start as usize, n as usize);
        }
        assert_eq!(
            (byte(&outer), byte(&inner)),
            (0x11, 0x11),
            "frame N+1: title memory's bytes"
        );
        assert_eq!(
            // SAFETY: as above.
            unsafe { ((p + 16) as *const u8).read_volatile() },
            0x11,
            "title memory untouched"
        );
        unregister(p + 1, p as u64);
        unregister(p, p as u64);
    }

    /// A partial refresh of an armed page updates its saved bytes too (both
    /// under and beside a pending marked range): copy-back neither puts the
    /// refreshed byte back over a later title write nor drops a shader write
    /// back to the pre-fault value.
    #[test]
    fn partial_refresh_under_marked_range_updates_saved_bytes() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let write = |at: usize, v: u8| {
            // SAFETY: a byte of our pool.
            unsafe { ((p + at) as *mut u8).write_volatile(v) };
        };
        copy.update(p, len);
        // Arms both pages: page 0 is wholly busy; page 1 past +16 is free.
        copy.writing(p, PAGE + 16, true);
        for (at, v) in [(20, 0x55), (24, 0x44), (40, 0x11), (PAGE + 20, 0x55)] {
            write(at, v);
        }
        assert!(copy.update(p + 16, 16) > 0 && copy.update(p + PAGE + 16, 16) > 0);
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + 24) as u64, &[0x00]);
        copy.write_host((p + PAGE + 10) as u64, &[0xbb]);
        write(20, 0x66);
        write(PAGE + 20, 0x77);
        copy.copy_back_marked(&[p]);
        copy.copy_back_marked(&[p + PAGE]);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { ((p + at) as *const u8).read_volatile() };
        assert_eq!(
            [read(10), read(20), read(24), read(40)],
            [0xaa, 0x66, 0x00, 0x11]
        );
        assert_eq!([read(PAGE + 10), read(PAGE + 20)], [0xbb, 0x77]);
        copy.copy_back(p, PAGE + 16);
        unregister(p, p as u64);
    }

    /// A partial overlap is not covered by the whole-page comparison set.
    /// Its second copy-back must leave bytes the title wrote after the first.
    #[test]
    fn overlapping_copy_backs_do_not_clobber_newer_cpu_writes() {
        let cases = [
            ("partial_then_wider", (0, 0x1000), (0, 0x2000), 0),
            ("partial_then_whole", (0x1000, 0x1000), (0, PAGE), 0x1000),
            ("whole_then_partial", (0, PAGE), (0x1000, 0x1000), 0x1000),
            (
                "across_page_boundary",
                (PAGE - 16, 32),
                (PAGE - 32, 64),
                PAGE - 8,
            ),
        ];
        let mut actual = Vec::new();
        let mut expected = Vec::new();
        for (label, (off1, len1), (off2, len2), probe) in cases {
            for already_published in [false, true] {
                let p = crate::watch::tests::pool(2);
                let len = 2 * PAGE;
                let write_title = |at: usize, v: u8| {
                    // SAFETY: bytes inside this test's live allocation.
                    unsafe { ((p + at) as *mut u8).write_volatile(v) };
                };
                let read_title = |at: usize| {
                    // SAFETY: the allocation stays live until after these reads.
                    unsafe { ((p + at) as *const u8).read_volatile() }
                };
                write_title(probe, 0x11);
                write_title(probe + 1, 0x11);
                register(p, p as u64, len as u64);
                let Some(copy) = find(p as u64, len as u64) else {
                    unregister(p, p as u64);
                    crate::watch::tests::free(p);
                    return; // no host GPU here
                };
                copy.update(p, len);
                copy.writing(p + off1, len1, false);
                copy.writing(p + off2, len2, false);
                copy.write_host((p + probe) as u64, &[0xaa]);
                // A GPU write outside the first range must still go back later.
                // In the whole-then-partial case it already goes back with the first.
                let tail = off2 + len2 - 1;
                copy.write_host((p + tail) as u64, &[0xbb]);
                write_title(probe + 1, 0x22);
                if already_published {
                    write_title(probe, 0xaa);
                    if (off1..off1 + len1).contains(&tail) {
                        write_title(tail, 0xbb);
                    }
                }
                let first = copy.copy_back(p + off1, len1);
                assert_eq!([read_title(probe), read_title(probe + 1)], [0xaa, 0x22]);
                if already_published {
                    assert_eq!(first, 0, "{label}: merge without a title write");
                }
                write_title(probe, 0x66);
                write_title(probe + 1, 0x33);
                copy.copy_back(p + off2, len2);
                actual.push((
                    label,
                    already_published,
                    [read_title(probe), read_title(probe + 1), read_title(tail)],
                ));
                expected.push((label, already_published, [0x66, 0x33, 0xbb]));
                unregister(p, p as u64);
                drop(copy);
                crate::watch::tests::free(p);
            }
        }
        assert_eq!(actual, expected);
        eprintln!("checked {} overlapping copy-back cases", actual.len());
    }

    /// Marked pages retire before the declared ranges in one submission.
    #[test]
    fn declared_writeback_preserves_title_writes_after_marked_pages() {
        let p = crate::watch::tests::pool(3);
        let start = p + 16;
        let len = 3 * PAGE - 32;
        register(p, start as u64, len as u64);
        let Some(copy) = find(start as u64, len as u64) else {
            unregister(p, start as u64);
            crate::watch::tests::free(p);
            return; // no host GPU
        };
        copy.update(start, len);
        copy.writing(start, len, true);
        copy.writing(start, len, false);
        // The first and last pages are marked. The first had a shader write;
        // on the last only the title changed a byte. The middle page has a
        // shader write still to publish through the declared range.
        copy.write_host((start + 8) as u64, &[0xa1]);
        copy.write_host((p + PAGE + 8) as u64, &[0xb2]);
        // SAFETY: bytes in this test's allocation, freed after the copy.
        let put = |addr: usize, value: u8| unsafe { (addr as *mut u8).write_volatile(value) };
        // SAFETY: the same live allocation; both copy-back calls are synchronous.
        let get = |addr: usize| unsafe { (addr as *const u8).read_volatile() };
        put(start + 40, 0x11);
        put(p + 2 * PAGE + 40, 0x22);
        let marked = copy.copy_back_marked(&[p, p + 2 * PAGE]);
        assert_eq!(get(start + 8), 0xa1);
        assert_eq!(get(p + PAGE + 8), 0, "middle page is not marked");
        put(start + 8, 0x33);
        put(start + 40, 0x44);
        put(p + 2 * PAGE + 40, 0x55);
        let declared = copy.copy_back(start, len);
        let actual = [
            get(start + 8),
            get(start + 40),
            get(p + PAGE + 8),
            get(p + 2 * PAGE + 40),
        ];
        unregister(p, start as u64);
        drop(copy);
        crate::watch::tests::free(p);
        assert_eq!(actual, [0x33, 0x44, 0xb2, 0x55]);
        assert_eq!(marked, PAGE - 16, "only the first marked page wrote back");
        assert_eq!(declared, PAGE, "only the unmarked middle page wrote back");
    }

    /// Mark bits are handed out in runs and come back joined.
    #[test]
    fn mark_runs_are_reused_and_joined() {
        let mut m = Marks::default();
        assert_eq!((m.take(3), m.take(2)), (Some(0), Some(3)));
        m.give_back(0, 3);
        assert_eq!(m.take(1), Some(0), "first fit");
        m.give_back(3, 2);
        assert_eq!(
            m.free.iter().collect::<Vec<_>>(),
            [(&1, &4)],
            "3-4 joins the free 1-2"
        );
        m.give_back(0, 1);
        assert_eq!(
            m.free.iter().collect::<Vec<_>>(),
            [(&0, &5)],
            "and 0 joins them"
        );
        assert_eq!(m.take(5), Some(0));
        assert_eq!(pages(0x1_fff0, 0x20), 2, "a range across a page boundary");
        assert_eq!(pages(0x2_0000, 0x1_0000), 1);
    }

    const MIB: u64 = 1 << 20;

    fn entry(start: u64, len: u64) -> Entry {
        Entry {
            end: start + len,
            shadow: None,
        }
    }

    /// A 256 MiB parent with `children` 64 KiB buffers placed in its first
    /// part, as a heap's placed buffers.
    fn heap(base: u64, children: u64) -> BTreeMap<(u64, usize), Entry> {
        let mut map = BTreeMap::new();
        map.insert((base, 1), entry(base, 256 * MIB));
        for i in 0..children {
            map.insert(
                (base + i * 0x10000, 100 + i as usize),
                entry(base + i * 0x10000, 0x10000),
            );
        }
        map
    }

    #[test]
    fn a_parent_is_found_past_many_children() {
        let base = 0x10_0000_0000;
        let map = heap(base, 200);
        let span = 256 * MIB;
        // Past all 200 children (and the 64 entries looked at before).
        let at = base + 200 * 0x10000 + 0x100;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        let first_64 = map
            .range(..=(at, usize::MAX))
            .rev()
            .take(64)
            .find(|(_, e)| e.end >= at + 16);
        assert!(
            first_64.is_none(),
            "the parent is more than 64 entries back"
        );
        // Near the parent's end.
        let at = base + 256 * MIB - 16;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        // Inside a child: the child, the innermost.
        let at = base + 150 * 0x10000 + 8;
        assert_eq!(
            enclosing(&map, span, at, at + 8),
            Some((base + 150 * 0x10000, 250))
        );
        // Across two children: only the parent holds it.
        let at = base + 151 * 0x10000 - 8;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        // Past the parent, and before it.
        let at = base + 256 * MIB;
        assert_eq!(enclosing(&map, span, at, at + 1), None);
        assert_eq!(enclosing(&map, span, base - 16, base + 16), None);
        // Longer than any buffer: none, without looking.
        assert_eq!(enclosing(&map, span, base, base + span + 1), None);
        assert_eq!(enclosing(&map, 0, base, base + 1), None);
    }

    #[test]
    fn registered_buffers_widen_the_search() {
        // High above anything a test maps; resource numbers no live
        // resource has.
        let base = 0x7f00_0000_0000;
        let len = 512 * MIB;
        register(1, base, len);
        for i in 0..100u64 {
            register(2 + i as usize, base + i * 0x1000, 0x1000);
        }
        assert!(MAX_SPAN.load(Ordering::Relaxed) >= len);
        let at = base + len - 64;
        let found = enclosing(&buffers(), MAX_SPAN.load(Ordering::Relaxed), at, at + 64);
        for i in 0..100u64 {
            unregister(2 + i as usize, base + i * 0x1000);
        }
        unregister(1, base);
        assert_eq!(found, Some((base, 1)));
        assert!(
            buffers()
                .range((base, 0)..=(base + len, usize::MAX))
                .next()
                .is_none()
        );
    }

    #[test]
    fn loose_windows_are_small_on_macs_with_up_to_32_gib_unless_asked() {
        let gib = 1u64 << 30;
        // Unasked: by the Mac's memory.
        for ram in [8, 16, 18, 24, 32] {
            assert_eq!(
                loose_window_size(None, true, Some(ram * gib)),
                SMALL_WINDOW,
                "{ram} GiB"
            );
        }
        for ram in [36, 48, 64, 128] {
            assert_eq!(
                loose_window_size(None, true, Some(ram * gib)),
                LARGE_WINDOW,
                "{ram} GiB"
            );
        }
        assert_eq!(
            loose_window_size(None, true, None),
            LARGE_WINDOW,
            "memory unknown"
        );
        assert_eq!(
            loose_window_size(None, false, Some(16 * gib)),
            LARGE_WINDOW,
            "not a Mac"
        );
        // Asked: as asked, whatever the memory.
        assert_eq!(
            loose_window_size(Some(false), true, Some(16 * gib)),
            LARGE_WINDOW
        );
        assert_eq!(
            loose_window_size(Some(true), false, Some(128 * gib)),
            SMALL_WINDOW
        );
        assert_eq!(loose_window_size(Some(true), true, None), SMALL_WINDOW);
    }

    #[test]
    fn loose_windows_are_reused_for_ranges_inside_them() {
        let w = loose_window_bytes();
        let base = 0x20_0000_0000;
        let mut windows = BTreeMap::new();
        windows.insert((base, w), "first");
        // A range across the next two windows got one of its own.
        windows.insert((base + w, 2 * w), "spanning");
        let span = 2 * w;
        let find = |address: u64, len: u64| {
            enclosing_window(&windows, span, address, address + len).copied()
        };
        assert_eq!(find(base, 1), Some("first"));
        assert_eq!(find(base + w - 16, 16), Some("first"));
        // Inside the spanning window, also in its second half.
        assert_eq!(find(base + w + 8, 64), Some("spanning"));
        assert_eq!(find(base + 2 * w + 8, 64), Some("spanning"));
        assert_eq!(find(base + 3 * w - 8, 8), Some("spanning"));
        // Across the first window's end: none holds it whole.
        assert_eq!(find(base + w - 8, 16), None);
        // Past every window, before them, longer than any.
        assert_eq!(find(base + 3 * w, 1), None);
        assert_eq!(find(base - 8, 4), None);
        assert_eq!(find(base, 3 * w), None);
    }

    /// A range in one window, then a range across that window's end, which
    /// gets a window of its own over both (the first inside it): what the
    /// title writes reaches both copies, and what the GPU writes through
    /// the spanning one goes back to title memory and from there into the
    /// first at its next refresh. (Within one submission the two copies are
    /// apart, as any two copies of the same bytes are.)
    #[test]
    fn overlapping_windows_agree_through_title_memory() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(h) = host() else {
            return;
        };
        // Held as a submission holds it (as in the mark tests above): writing
        // and copy_back share the bitmaps and the snapshots with every other
        // test's submission, which would otherwise interleave with them.
        let _quiet = h.quiet();
        let w = loose_window_bytes() as usize;
        // SAFETY: a fresh allocation, released below.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * w,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let b = p.next_multiple_of(w);
        let title = |at: usize| (b + at) as *mut u8;
        // SAFETY: (all title reads and writes below) bytes of our allocation.
        unsafe { title(w - 40).write_volatile(0x11) };
        let first = loose((b + w - 64) as u64, (b + w - 32) as u64).expect("a window");
        let spanning =
            loose((b + w - 16) as u64, (b + w + 16) as u64).expect("a window across the boundary");
        assert!(!Arc::ptr_eq(&first, &spanning));
        assert_eq!((first.start, first.len), (b as u64, w as u64));
        assert_eq!(
            (spanning.start, spanning.len),
            (b as u64, 2 * w as u64),
            "the first lies inside it"
        );
        let byte = |s: &Shadow, at: usize| {
            s.read_host(((b + at) & !3) as u64, 1)[0].to_le_bytes()[(b + at) % 4]
        };
        // The title writes: both copies take it at their refresh.
        // SAFETY: a byte of our allocation.
        unsafe { title(w - 40).write_volatile(0x22) };
        first.update(b + w - 64, 64);
        spanning.update(b + w - 64, 64);
        assert_eq!(
            (byte(&first, w - 40), byte(&spanning, w - 40)),
            (0x22, 0x22)
        );
        // A shader writes through the spanning copy; it goes back to title
        // memory, and the first copy takes it at its next refresh.
        spanning.writing(b + w - 64, 64, false);
        spanning.write_host((b + w - 40) as u64, &[0x33]);
        spanning.copy_back(b + w - 64, 64);
        // SAFETY: a byte of our allocation.
        let back = unsafe { title(w - 40).read_volatile() };
        assert_eq!(back, 0x33, "back in title memory");
        first.update(b + w - 64, 64);
        assert_eq!(byte(&first, w - 40), 0x33, "and in the first copy");
        {
            let mut loose = loose_write();
            loose.retain(|&(s, _), _| s != b as u64);
            lookup_changed();
        }
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn loose_memory_must_be_committed() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // The null page and its guard area.
        assert!(loose(0, 16).is_none());
        assert!(loose(0x1000, 0x1010).is_none());
        assert!(loose(LOWEST_MAPPED - 1, LOWEST_MAPPED + 1).is_none());
        // Reserved, not committed. Memory another test gave back may still
        // have a copy registered over it (that one is found, as it should
        // be): such a reservation is held, and another taken.
        let window = loose_window_bytes() as usize;
        let mut held = Vec::new();
        let p = loop {
            // SAFETY: a fresh reservation, released below.
            let p = unsafe { VirtualAlloc(std::ptr::null(), window, MEM_RESERVE, PAGE_READWRITE) }
                as u64;
            assert_ne!(p, 0);
            if over(p as usize, p as usize + window).is_empty() {
                break p;
            }
            assert!(held.len() < 8, "no reservation without a copy over it");
            held.push(p);
        };
        assert!(loose(p + 64, p + 128).is_none());
        for p in held.into_iter().chain([p]) {
            // SAFETY: our reservation.
            unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        }
        // Too close to the top to round up to a window.
        assert!(loose(u64::MAX - 8, u64::MAX).is_none());
    }

    /// A `MEM_RESERVE` allocation over which no buffer, alias, loose window
    /// or cached miss of an earlier test lies, invalidated and released on
    /// drop (from Agy's 07be33b8e via Zebeast).
    struct UnshadowedReserve {
        base: u64,
        len: usize,
        held: Vec<u64>,
    }

    impl UnshadowedReserve {
        fn new(len: usize) -> Self {
            use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            let mut held = Vec::new();
            let base = loop {
                // SAFETY: a fresh reservation, released in Drop.
                let p = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) }
                    as u64;
                assert_ne!(p, 0);
                let end = p + len as u64;
                let buffers_clear = {
                    let map = buffers_read();
                    let lowest = p.saturating_sub(MAX_SPAN.load(Ordering::Relaxed));
                    !map.range((lowest, 0)..(end, 0)).any(|(_, e)| e.end > p)
                };
                if buffers_clear
                    && over(p as usize, p as usize + len).is_empty()
                    && !has_aliased_overlap(p, end)
                {
                    break p;
                }
                // Other tests' 4 MiB loose windows may cover fresh reservations.
                assert!(held.len() < 64, "no reservation without a copy over it");
                held.push(p);
            };
            forget_range(base as usize, len);
            Self { base, len, held }
        }
    }

    impl Drop for UnshadowedReserve {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            for p in self.held.iter().copied().chain([self.base]) {
                forget_range(p as usize, self.len);
                // SAFETY: reservations of this guard.
                unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
            }
        }
    }

    /// A title buffer registered over an uncommitted reservation is found
    /// whether it was registered before the reservation's miss was cached
    /// or after: the negative cache never shadows a registered copy.
    #[test]
    fn a_registered_buffer_over_a_cached_uncommitted_reserve_is_found() {
        let _ttl = negative::TtlGuard::set(Some(5_000));
        let len = 2 * PAGE;
        let res = UnshadowedReserve::new(len);
        let base = res.base;
        let (pre_id, post_id) = ((base + PAGE as u64) as usize, base as usize);
        register(pre_id, base + PAGE as u64, PAGE as u64);
        assert!(find(base + 0x100, 64).is_none());
        if host().is_some() {
            let found =
                find(base + PAGE as u64 + 0x40, 64).expect("a registered buffer is never shadowed");
            assert_eq!(found.range(), (base + PAGE as u64, PAGE as u64));
            register(post_id, base, PAGE as u64);
            let found =
                find(base + 0x100, 64).expect("a buffer registered after the miss overrides it");
            assert_eq!(found.range(), (base, PAGE as u64));
            unregister(post_id, base);
        }
        unregister(pre_id, base + PAGE as u64);
    }

    /// Repeated misses in an uncommitted reservation are answered without
    /// VirtualQuery, sibling addresses too, and lookups and invalidations on
    /// several threads at once neither deadlock nor panic.
    #[test]
    fn misses_in_an_uncommitted_reserve_are_cached_and_scale_across_threads() {
        let _ttl = negative::TtlGuard::set(Some(5_000));
        let len = 4 * PAGE;
        let res = UnshadowedReserve::new(len);
        let base = res.base;
        let mut warmed = false;
        for _ in 0..8 {
            assert!(find(base + 0x100, 64).is_none());
            let q = negative::test_queries();
            assert!(find(base + 0x100, 64).is_none());
            if negative::test_queries() == q {
                warmed = true;
                break;
            }
        }
        assert!(
            warmed,
            "a repeated miss in a reservation is answered from the cache"
        );
        let after = negative::test_queries();
        for offset in [0x100u64, 0x200, PAGE as u64 + 0x40, 3 * PAGE as u64 + 0x80] {
            assert!(find(base + offset, 64).is_none());
        }
        assert_eq!(
            negative::test_queries(),
            after,
            "sibling addresses ask VirtualQuery no more"
        );
        let workers: Vec<_> = (0..4)
            .map(|tid| {
                std::thread::spawn(move || {
                    for iter in 0..64u64 {
                        let off = ((tid as u64 * 64 + iter) % (len as u64 - 64)) & !15;
                        assert!(find(base + off, 64).is_none());
                    }
                })
            })
            .collect();
        for i in 0..16 {
            title_memory_committed(base as usize + (i % 4) * PAGE, PAGE);
        }
        for w in workers {
            w.join().expect("a worker");
        }
    }

    /// The per-thread exact-miss cache answers a repeated failing lookup,
    /// warms for a sibling address without VirtualQuery, and a title commit
    /// there invalidates it.
    #[test]
    fn the_exact_miss_cache_hits_and_a_commit_invalidates_it() {
        let _ttl = negative::TtlGuard::set(Some(5_000));
        let len = 2 * PAGE;
        let res = UnshadowedReserve::new(len);
        let base = res.base;
        let mut hit = false;
        for _ in 0..8 {
            assert!(find(base + 0x100, 64).is_none());
            let (hits, queries) = (negative::test_exact_hits(), negative::test_queries());
            assert!(find(base + 0x100, 64).is_none());
            if negative::test_exact_hits() == hits + 1 && negative::test_queries() == queries {
                hit = true;
                break;
            }
        }
        assert!(hit, "a repeated failing lookup hits the exact-miss cache");
        let queries = negative::test_queries();
        let mut sibling = false;
        for _ in 0..8 {
            assert!(find(base + PAGE as u64 + 0x20, 64).is_none());
            let hits = negative::test_exact_hits();
            assert!(find(base + PAGE as u64 + 0x20, 64).is_none());
            if negative::test_exact_hits() == hits + 1 {
                sibling = true;
                break;
            }
        }
        assert!(sibling, "a sibling address warms and hits too");
        assert_eq!(negative::test_queries(), queries, "with no VirtualQuery");
        title_memory_committed(base as usize, PAGE);
        let hits = negative::test_exact_hits();
        assert!(find(base + 0x100, 64).is_none());
        assert_eq!(
            negative::test_exact_hits(),
            hits,
            "a commit invalidates the exact misses"
        );
    }

    /// Off unless asked for: without `TARPON_NEGATIVE_LOOKUP=1` every miss
    /// asks VirtualQuery.
    #[test]
    fn negative_lookups_are_off_unless_asked_for() {
        let _ttl = negative::TtlGuard::set(None);
        let res = UnshadowedReserve::new(PAGE);
        let q = negative::test_queries();
        assert!(find(res.base + 0x100, 64).is_none());
        assert!(find(res.base + 0x100, 64).is_none());
        assert!(negative::test_queries() >= q + 2, "each miss asks again");
    }

    #[test]
    fn lookup_cache_switch_defaults_on_and_disables_with_zero() {
        use std::ffi::OsStr;
        assert!(lookup_cache_enabled_value(None));
        assert!(lookup_cache_enabled_value(Some(OsStr::new("1"))));
        assert!(lookup_cache_enabled_value(Some(OsStr::new(""))));
        assert!(!lookup_cache_enabled_value(Some(OsStr::new("0"))));
    }

    #[test]
    fn lookup_cache_hits_and_invalidates_on_register_and_unregister() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let len = 0x20000usize;
        // SAFETY: fresh committed range, freed below.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as u64;
        assert_ne!(base, 0);
        let outer_id = 0x7001usize;
        let inner_id = 0x7002usize;
        register(outer_id, base, len as u64);
        let Some(outer) = find(base + 0x1000, 256) else {
            unregister(outer_id, base);
            // SAFETY: our allocation.
            unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
            return;
        };
        let outer_hit = find(base + 0x1000, 256).expect("outer cache hit");
        assert!(Arc::ptr_eq(&outer, &outer_hit));

        // Registering an overlapping inner buffer without a shadow must invalidate
        // the cached outer hit on this thread.
        register(inner_id, base + 0x1000, 0x10000);
        let inner = find(base + 0x1000, 256).expect("inner shadow");
        assert!(!Arc::ptr_eq(&outer, &inner));

        // Unregistering the inner buffer restores the outer shadow.
        unregister(inner_id, base + 0x1000);
        let restored = find(base + 0x1000, 256).expect("restored outer shadow");
        assert!(Arc::ptr_eq(&outer, &restored));

        unregister(outer_id, base);
        // SAFETY: our allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn lookup_cache_invalidates_on_aliased_register_and_unregister() {
        let Some(h) = host() else { return };
        let Some((buffer, data)) = h.shared_buffer(0x10000) else {
            return;
        };
        // SAFETY: live host buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let base = 0x7000_1000_0000u64;
        let outer_id = 0x7003usize;
        register(outer_id, base, 0x10000);
        let outer = find(base + 0x100, 64).expect("outer shadow");
        assert!(!outer.is_aliased());

        let aliased = Shadow::new_aliased(buffer, data, gpu, base, 0x10000, 0);
        register_aliased(aliased.clone());
        let hit = find(base + 0x100, 64).expect("aliased shadow");
        assert!(hit.is_aliased());
        assert!(Arc::ptr_eq(&aliased, &hit));

        assert!(unregister_aliased(base));
        let restored = find(base + 0x100, 64).expect("restored outer shadow");
        assert!(!restored.is_aliased());
        assert!(Arc::ptr_eq(&outer, &restored));

        unregister(outer_id, base);
    }

    #[test]
    fn lookup_cache_does_not_keep_released_shadow_alive() {
        let base = 0x7000_2000_0000u64;
        let id = 0x7004usize;
        register(id, base, 0x10000);
        let Some(shadow) = find(base + 64, 64) else {
            unregister(id, base);
            return;
        };
        let weak = Arc::downgrade(&shadow);
        drop(shadow);
        unregister(id, base);
        assert_eq!(
            weak.strong_count(),
            0,
            "TLS cache must not keep released shadow alive"
        );
    }

    #[test]
    fn lookup_cache_concurrent_register_stays_coherent() {
        let base = 0x7000_3000_0000u64;
        let outer_id = 0x7005usize;
        let inner_id = 0x7006usize;
        register(outer_id, base, 0x20000);
        let Some(outer) = find(base + 0x1000, 64) else {
            unregister(outer_id, base);
            return;
        };
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let done = done.clone();
                std::thread::spawn(move || {
                    while !done.load(Ordering::Relaxed) {
                        let _ = find(base + 0x1000, 64);
                    }
                    find(base + 0x1000, 64)
                })
            })
            .collect();

        for _ in 0..50 {
            register(inner_id, base + 0x1000, 0x10000);
            let _ = find(base + 0x1000, 64);
            unregister(inner_id, base + 0x1000);
        }
        // Leave inner registered as the final state and verify every reader converges to it.
        register(inner_id, base + 0x1000, 0x10000);
        let expected = find(base + 0x1000, 64).expect("final inner shadow");
        assert!(!Arc::ptr_eq(&outer, &expected));
        done.store(true, Ordering::Release);

        for r in readers {
            let seen = r.join().expect("reader thread").expect("final shadow");
            assert!(
                Arc::ptr_eq(&expected, &seen),
                "reader must not hold stale TLS entry"
            );
        }
        unregister(inner_id, base + 0x1000);
        unregister(outer_id, base);
    }

    #[test]
    fn parallel_copies_switch_defaults_on_and_disables_with_zero() {
        use std::ffi::OsStr;
        assert!(parallel_copies_enabled_value(None));
        assert!(parallel_copies_enabled_value(Some(OsStr::new("1"))));
        assert!(!parallel_copies_enabled_value(Some(OsStr::new("0"))));
    }

    #[test]
    fn ranges_disjoint_detects_overlap_and_allows_adjacent() {
        assert!(ranges_disjoint(&[(0x1000, 0x1000), (0x2000, 0x1000)]));
        assert!(ranges_disjoint(&[(0x2000, 0x1000), (0x1000, 0x1000)]));
        assert!(!ranges_disjoint(&[(0x1000, 0x1500), (0x2000, 0x1000)]));
    }

    #[test]
    fn null_and_out_of_range_addresses_never_create_loose_copies() {
        for bad in [
            0,
            0x80,
            0xfffc,
            USER_SPACE_END - 8,
            USER_SPACE_END,
            0u64.wrapping_sub(0x80),
            u64::MAX,
        ] {
            assert!(find(bad, 16).is_none(), "address {bad:#x} must be rejected");
        }
    }

    #[test]
    fn shadow_keep_switch_defaults_off_and_enables_with_one() {
        use std::ffi::OsStr;
        assert!(!shadow_keep_enabled_value(None));
        assert!(!shadow_keep_enabled_value(Some(OsStr::new("0"))));
        assert!(!shadow_keep_enabled_value(Some(OsStr::new(""))));
        assert!(shadow_keep_enabled_value(Some(OsStr::new("1"))));
    }

    #[test]
    fn piece_hash_is_nonzero_and_sensitive_to_every_byte_and_length() {
        assert_ne!(piece_hash(&[]), 0);
        let zeros = [0u8; KEEP_PIECE];
        let base = piece_hash(&zeros);
        assert_ne!(base, 0);
        assert_ne!(base, piece_hash(&zeros[..KEEP_PIECE - 1]));
        for i in 0..KEEP_PIECE {
            let mut mutated = zeros;
            mutated[i] = 1;
            assert_ne!(piece_hash(&mutated), base, "byte {i} must affect hash");
        }
        // High-bit cancellation check across consecutive 32-byte blocks.
        let mut two_high = zeros;
        two_high[7] = 0x80;
        two_high[39] = 0x80;
        assert_ne!(piece_hash(&two_high), base);
    }

    /// After GPU copy-back updates title memory, a subsequent CPU write that
    /// restores the pre-GPU value must be copied into the shadow (not skipped
    /// as matching the stale pre-GPU baseline).
    #[test]
    fn shadow_keep_resets_after_copy_back_allow_cpu_to_restore_old_value() {
        let _keep = KeepGuard::enable();
        let p = crate::watch::tests::pool(1);
        let len = PAGE;
        // SAFETY: committed pool page.
        unsafe { (p as *mut u32).write_volatile(0x1111_1111) };
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return;
        };
        assert_eq!(copy.update(p, len), len);
        copy.writing(p, len, false);
        copy.write_host(p as u64, &0xDEAD_BEEFu32.to_le_bytes());
        assert!(copy.copy_back(p, len) > 0);
        // SAFETY: committed pool page.
        assert_eq!(unsafe { (p as *const u32).read_volatile() }, 0xDEAD_BEEF);

        // CPU resets word 0 back to the original 0x1111_1111.
        // SAFETY: committed pool page.
        unsafe { (p as *mut u32).write_volatile(0x1111_1111) };
        assert!(
            copy.update(p, len) > 0,
            "CPU reset after copy-back must copy"
        );
        assert_eq!(copy.read_host(p as u64, 1), [0x1111_1111]);
        unregister(p, p as u64);
    }

    /// Overlapping shadows maintain independent baselines: creating a second
    /// shadow while title memory holds a transient value (`1 -> 2 -> 1`) must
    /// not leave the second shadow stale when the title restores `1`.
    #[test]
    fn shadow_keep_overlapping_shadows_do_not_go_stale_on_refill() {
        let _keep = KeepGuard::enable();
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        // SAFETY: committed pool pages.
        unsafe { (p as *mut u32).write_volatile(1) };
        register(p, p as u64, len as u64);
        let Some(outer) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return;
        };
        assert_eq!(outer.update(p, len), len);

        // Title writes transient value 2 and an overlapping inner shadow is created.
        // SAFETY: committed pool pages.
        unsafe { (p as *mut u32).write_volatile(2) };
        register(p + 1, p as u64, PAGE as u64);
        let inner = find(p as u64, PAGE as u64).expect("inner shadow");
        assert!(!Arc::ptr_eq(&outer, &inner));
        assert_eq!(inner.update(p, PAGE), PAGE);
        assert_eq!(inner.read_host(p as u64, 1), [2]);

        // Title restores 1: `inner` must pick up 1 even though `outer`'s baseline was 1.
        // SAFETY: committed pool pages.
        unsafe { (p as *mut u32).write_volatile(1) };
        assert!(inner.update(p, PAGE) > 0);
        assert_eq!(inner.read_host(p as u64, 1), [1]);
        unregister(p + 1, p as u64);
        unregister(p, p as u64);
    }

    /// `copy_back_marks_for` notifies trackers for aliased copies and writes
    /// back non-aliased copies, and skips the title-memory bitmap when
    /// `scan_memory` is false.
    #[test]
    fn copy_back_marks_for_separates_aliased_from_shadow_and_skips_unused_memory_bitmap() {
        let Some(host) = host() else { return };
        let p_shadow = crate::watch::tests::pool(1);
        let p_mem = crate::watch::tests::pool(1);
        let p_alias = crate::watch::tests::pool(1);
        // SAFETY: committed pool pages.
        unsafe {
            (p_shadow as *mut u32).write_volatile(0x1111_1111);
            (p_mem as *mut u32).write_volatile(0x2222_2222);
            (p_alias as *mut u32).write_volatile(0x3333_3333);
        }
        let (buf_s, data_s) = host.shared_buffer(PAGE as u64).expect("shadow buffer");
        // SAFETY: live buffer.
        let gpu_s = unsafe { buf_s.GetGPUVirtualAddress() };
        let shadow = Shadow::new(buf_s, data_s, gpu_s, p_shadow as u64, PAGE as u64);
        assert_eq!(shadow.update(p_shadow, PAGE), PAGE);
        shadow.write_host(p_shadow as u64, &0xAAAA_BBBBu32.to_le_bytes());

        let (buf_m, data_m) = host.shared_buffer(PAGE as u64).expect("mem shadow buffer");
        // SAFETY: live buffer.
        let gpu_m = unsafe { buf_m.GetGPUVirtualAddress() };
        let mem_shadow = Shadow::new(buf_m, data_m, gpu_m, p_mem as u64, PAGE as u64);
        assert_eq!(mem_shadow.update(p_mem, PAGE), PAGE);
        mem_shadow.write_host(p_mem as u64, &0xCCCC_DDDDu32.to_le_bytes());

        let (buf_a, data_a) = host
            .shared_buffer(PAGE as u64)
            .expect("aliased test buffer");
        // SAFETY: live buffer.
        let gpu_a = unsafe { buf_a.GetGPUVirtualAddress() };
        let aliased = Shadow::new_aliased(buf_a, data_a, gpu_a, p_alias as u64, PAGE as u64, 0);
        let tracker = crate::watch::track_copy(p_alias, PAGE, true).expect("tracked");
        assert_eq!(
            tracker.take(p_alias, p_alias + PAGE),
            [(p_alias, p_alias + PAGE)]
        );

        // Held as a submission holds the bitmaps (as the marks tests above):
        // another test's landing takes every mark set (with
        // `TARPON_PIPELAND=landlock` one on `tarpon-flight` too, which
        // `Host::quiet` keeps out by holding `Host::land`).
        let _quiet = host.quiet();
        assert!(mark_written_for_test(&shadow, p_shadow as u64));
        assert!(mark_written_for_test(&aliased, p_alias as u64));
        let (mem_bit, _) = mem_shadow.mark_entry(p_mem as u64).expect("mem mark bit");
        let mem_bm = bitmap(true).expect("memory bitmap");
        // SAFETY: mapped bitmap word inside `VIEW_WRITE_BITS`.
        unsafe { *(mem_bm.data as *mut u32).add(mem_bit as usize / 32) |= 1 << (mem_bit % 32) };

        // scan_memory = false: processes plain bitmap (shadow + aliased), leaves
        // memory bitmap untouched.
        copy_back_marks_for(&[], false, false);
        assert_eq!(
            // SAFETY: committed pool pages.
            unsafe { (p_shadow as *const u32).read_volatile() },
            0xAAAA_BBBB
        );
        assert!(
            tracker.changed(p_alias / PAGE),
            "aliased mark notified tracker"
        );
        assert_eq!(
            // SAFETY: committed pool page.
            unsafe { (p_mem as *const u32).read_volatile() },
            0x2222_2222,
            "memory bitmap skipped when scan_memory=false"
        );

        // scan_memory = true: picks up the pending memory bitmap write-back.
        copy_back_marks_for(&[], false, true);
        assert_eq!(
            // SAFETY: committed pool page.
            unsafe { (p_mem as *const u32).read_volatile() },
            0xCCCC_DDDD
        );
    }

    /// `copy_back_marks` drops the pages it held back
    /// (`memory::drop_withheld`, which after a missed submission reaches
    /// `forget_range` and so `LOOSE`) with the marks' lock let go: a title
    /// thread holding `LOOSE` while it makes a loose window asks for the
    /// marks (`Shadow::new`), and the two waited for each other for good.
    #[test]
    fn withheld_pages_are_dropped_outside_the_marks_lock() {
        let Some(host) = host() else { return };
        let p = crate::watch::tests::pool(1);
        let (buf, data) = host.shared_buffer(PAGE as u64).expect("a buffer");
        // SAFETY: a live buffer.
        let gpu = unsafe { buf.GetGPUVirtualAddress() };
        let copy = Shadow::new(buf, data, gpu, p as u64, PAGE as u64);
        let (bit, _) = copy.mark_entry(p as u64).expect("a mark bit");
        let bm = bitmap(true).expect("the memory bitmap");
        // SAFETY: a mapped bitmap word inside `VIEW_WRITE_BITS`.
        unsafe { *(bm.data as *mut u32).add(bit as usize / 32) |= 1 << (bit % 32) };
        // A missed submission (`memory::drop_withheld` retakes at once), the
        // frame not noted: later tests do not withhold.
        let missed = crate::memory::set_submission_missed(true);
        let loose = loose_write();
        let worker = std::thread::spawn(|| {
            let _keep = KeepGuard::enable();
            copy_back_marks(&[], true);
        });
        // The worker gets to `forget_range` and waits there for `LOOSE`;
        // the marks' lock must be free meanwhile.
        std::thread::sleep(std::time::Duration::from_millis(500));
        let began = std::time::Instant::now();
        let free = loop {
            if !matches!(MARKS.try_lock(), Err(std::sync::TryLockError::WouldBlock)) {
                break true;
            }
            if began.elapsed() > std::time::Duration::from_secs(2) {
                break false;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        drop(loose);
        worker.join().expect("the worker ends");
        crate::memory::set_submission_missed(missed);
        assert!(
            free,
            "the marks' lock was held while a withheld page waited for LOOSE"
        );
        drop(copy);
    }

    /// When an aliased copy and an overlapping non-aliased shadow both mark
    /// the same page in one submission, the aliased notification runs first so
    /// the non-aliased copy sees the page as changed (keeping the aliased GPU
    /// write in title memory instead of clobbering it with stale shadow bytes,
    /// and staying dirty for the next submission's refresh).
    #[test]
    fn copy_back_marks_for_notifies_aliased_before_overlapping_shadow() {
        let Some(host) = host() else { return };
        let page = crate::watch::tests::pool(1);
        // SAFETY: committed pool page.
        unsafe { (page as *mut u32).write_volatile(0x1111_1111) };

        let (buf_s, data_s) = host.shared_buffer(PAGE as u64).expect("shadow buffer");
        // SAFETY: live buffer.
        let gpu_s = unsafe { buf_s.GetGPUVirtualAddress() };
        // Create the non-aliased shadow BEFORE the aliased copy so it gets a
        // lower mark bit; aliased-first ordering must still hold.
        let shadow = Shadow::new(buf_s, data_s, gpu_s, page as u64, PAGE as u64);
        assert_eq!(shadow.update(page, PAGE), PAGE);

        let (buf_a, data_a) = host
            .shared_buffer(PAGE as u64)
            .expect("aliased test buffer");
        // SAFETY: live buffer.
        let gpu_a = unsafe { buf_a.GetGPUVirtualAddress() };
        let aliased = Shadow::new_aliased(buf_a, data_a, gpu_a, page as u64, PAGE as u64, 0);

        // Simulate an aliased GPU write directly into title memory (without
        // triggering a title write fault on the shadow's tracker).
        {
            let _own = crate::watch::own_write(crate::watch::Own::CopyBack);
            let _w = crate::watch::writing(page, 4);
            let new_val = 0x2222_3333u32.to_le_bytes();
            crate::host::write_mapped(page as *mut u8, new_val.as_ptr(), new_val.len());
        }
        // Reset shadow tracker clean as if the GPU wrote through the aliased
        // heap directly into physical memory (no CPU write fault).
        shadow
            .tracked
            .as_ref()
            .expect("tracked")
            .taken(&[page / PAGE]);
        assert!(
            shadow.clean(),
            "shadow starts clean before copy_back_marks_for"
        );

        assert!(mark_written_for_test(&shadow, page as u64));
        assert!(mark_written_for_test(&aliased, page as u64));

        copy_back_marks_for(&[], false, false);

        // Aliased write in title memory must survive intact, and the
        // overlapping shadow must remain dirty so the next submission refreshes it.
        // SAFETY: committed pool page.
        let word = unsafe { (page as *const u32).read_volatile() };
        assert_eq!(
            word, 0x2222_3333,
            "stale non-aliased shadow bytes must not clobber aliased GPU write"
        );
        assert!(
            !shadow.clean(),
            "overlapping shadow must stay dirty for the next submission's refresh"
        );
    }
}
