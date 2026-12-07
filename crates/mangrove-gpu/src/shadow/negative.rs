//! Negative cache for uncommitted private `MEM_RESERVE` virtual-memory regions
//! probed by [`super::loose_checked`]. Ported from Agy's commits via Zebeast
//! (6ff8be575, 07be33b8e, with the fix 2f9e629b6): on an M1 Max, Metal route,
//! the submit worker spent 28 % and the heap sync 32 % of their samples in
//! `VirtualQuery` here, all from loose lookups probing the same failing
//! descriptor addresses inside large reservations. Opt-in on this line
//! (`MANGROVE_NEGATIVE_LOOKUP=1`) until a run shows the picture keeps: before
//! the fix, the cache lost the prison cell's walls.
//!
//! When descriptor heaps or draws reference addresses outside registered
//! `BUFFERS`, `ALIASED`, and `LOOSE` windows, [`super::loose_checked`] asks the
//! OS whether the address is committed before creating a loose window copy.
//! Without caching, repeated failing lookups against large `MEM_RESERVE`
//! spans invoke `VirtualQuery` on every lookup across every heap sync.
//!
//! # Soundness invariants
//! 1. **Precedence:** This cache is queried only inside [`super::loose_checked`]
//!    *after* `ALIASED`, `BUFFERS`, and `LOOSE` have all missed. A registered
//!    buffer, alias, or loose window over `MEM_RESERVE` memory is therefore
//!    never shadowed by a cached negative region.
//! 2. **Cacheable states only:** Only private `MEM_RESERVE` spans are recorded
//!    — never `MEM_FREE` (fresh allocations from free address space land there
//!    without calling `title_memory_committed`), and never `PAGE_GUARD` or
//!    `MEM_COMMIT + PAGE_NOACCESS` (which `VirtualProtect` could make readable
//!    without committing memory).
//! 3. **Exact invalidation:** [`invalidate_memory`] is called unconditionally
//!    from [`super::title_memory_committed`] and [`super::forget_range`]
//!    (covering `XMemVirtualAlloc` commits, `XMemMapPhysicalPages` remaps, and
//!    unmaps/frees), rounds outward to 4 KiB OS page boundaries, and
//!    [`punch_covered`] removes any overlapping negative span when `BUFFERS`,
//!    `ALIASED`, or `LOOSE` grows.
//! 4. **Linearizable concurrent queries:** Every `VirtualQuery` captures
//!    [`INVALIDATION_SEQ`] beforehand and verifies it is unchanged under
//!    `REGIONS.write()` before inserting, so a racing commit/remap can never be
//!    overwritten by a stale negative entry.
//! 5. **Bounded TTL fallback:** Every entry expires after a short monotonic TTL
//!    (default 4 ms, configurable via `MANGROVE_NEGATIVE_LOOKUP_MS`; the cache
//!    is on only with `MANGROVE_NEGATIVE_LOOKUP=1`), bounding any unhooked
//!    Win32 commit (e.g., direct `VirtualAlloc`) and capping memory usage.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

/// Default lifetime (ms) of a cached private `MEM_RESERVE` negative region.
const DEFAULT_TTL_MS: u64 = 4;

/// OS virtual-memory page size (4 KiB): `VirtualAlloc`/`VirtualAlloc2` rounds
/// base down and length up to whole 4 KiB pages.
const OS_PAGE: u64 = 4096;

/// Hard upper bound on entries in [`REGIONS`] so fragmented address spaces
/// cannot grow unboundedly.
const MAX_REGIONS: usize = 4096;

/// Number of MRU region entries kept per thread for lock-free hits.
const TLS_REGION_CAP: usize = 16;

/// Number of sets in the lazily-allocated per-thread 2-way exact-miss cache
/// (power of two: 256 sets x 2 ways = 512 slots, ~12 KiB per active thread).
const EXACT_SETS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RegionEntry {
    end: u64,
    expires_ms: u64,
}

/// Non-overlapping, non-empty intervals `[start, entry.end)` keyed by `start`.
#[derive(Default)]
struct RegionMap {
    regions: BTreeMap<u64, RegionEntry>,
}

impl RegionMap {
    fn contains(&self, address: u64, now_ms: u64) -> Option<(u64, u64, u64)> {
        let (&start, &entry) = self.regions.range(..=address).next_back()?;
        if address < entry.end && now_ms < entry.expires_ms {
            Some((start, entry.end, entry.expires_ms))
        } else {
            None
        }
    }

    fn overlaps(&self, from: u64, to: u64) -> bool {
        if from >= to || self.regions.is_empty() {
            return false;
        }
        if let Some((_, prev)) = self.regions.range(..from).next_back()
            && prev.end > from
        {
            return true;
        }
        self.regions.range(from..to).next().is_some()
    }

    /// Removes `[from, to)` from all overlapping intervals, splitting any
    /// interval that extends below `from` or above `to`. Returns `true` if any
    /// entry overlapped `[from, to)`.
    fn remove_range(&mut self, from: u64, to: u64) -> bool {
        if from >= to || self.regions.is_empty() {
            return false;
        }
        let mut removed_any = false;
        let mut split_right: Option<(u64, RegionEntry)> = None;
        if let Some((_, prev_entry)) = self.regions.range_mut(..from).next_back()
            && prev_entry.end > from
        {
            removed_any = true;
            let old_end = prev_entry.end;
            let old_exp = prev_entry.expires_ms;
            prev_entry.end = from;
            if old_end > to {
                split_right = Some((
                    to,
                    RegionEntry {
                        end: old_end,
                        expires_ms: old_exp,
                    },
                ));
            }
        }
        if let Some((k, v)) = split_right {
            self.regions.insert(k, v);
            return true;
        }
        let overlapping: Vec<(u64, RegionEntry)> = self
            .regions
            .range(from..to)
            .map(|(&s, &e)| (s, e))
            .collect();
        if overlapping.is_empty() {
            return removed_any;
        }
        removed_any = true;
        for (s, _) in &overlapping {
            self.regions.remove(s);
        }
        if let Some(&(_, last)) = overlapping.last()
            && last.end > to
        {
            self.regions.insert(
                to,
                RegionEntry {
                    end: last.end,
                    expires_ms: last.expires_ms,
                },
            );
        }
        removed_any
    }

    fn prune_expired(&mut self, now_ms: u64) -> bool {
        let before = self.regions.len();
        self.regions.retain(|_, entry| now_ms < entry.expires_ms);
        self.regions.len() != before
    }

    /// Inserts `[start, end)` with expiry `now_ms + ttl_ms`, replacing any
    /// overlapping sub-ranges without extending the expiry of unverified bytes.
    /// Returns `((inserted_start, inserted_end, expires_ms), cleared_cap)`.
    fn insert(
        &mut self,
        mut start: u64,
        mut end: u64,
        now_ms: u64,
        ttl_ms: u64,
    ) -> ((u64, u64, u64), bool) {
        let mut cleared = false;
        if self.regions.len() >= MAX_REGIONS {
            self.prune_expired(now_ms);
            if self.regions.len() >= MAX_REGIONS {
                self.regions.clear();
                cleared = true;
            }
        }
        let expires_ms = now_ms.saturating_add(ttl_ms);
        let _ = self.remove_range(start, end);
        let merge_prev = self
            .regions
            .range(..start)
            .next_back()
            .and_then(|(&s, &e)| (e.end == start && e.expires_ms == expires_ms).then_some(s));
        if let Some(prev_start) = merge_prev {
            self.regions.remove(&prev_start);
            start = prev_start;
        }
        let merge_next = self
            .regions
            .get(&end)
            .copied()
            .filter(|e| e.expires_ms == expires_ms);
        if let Some(next) = merge_next {
            self.regions.remove(&end);
            end = next.end;
        }
        self.regions.insert(start, RegionEntry { end, expires_ms });
        ((start, end, expires_ms), cleared)
    }
}

#[derive(Clone, Copy, Default)]
struct TlsRegion {
    start: u64,
    end: u64,
    expires_ms: u64,
}

struct TlsRegionCache {
    epoch: u64,
    len: usize,
    entries: [TlsRegion; TLS_REGION_CAP],
}

impl TlsRegionCache {
    const fn new() -> Self {
        Self {
            epoch: 0,
            len: 0,
            entries: [TlsRegion {
                start: 0,
                end: 0,
                expires_ms: 0,
            }; TLS_REGION_CAP],
        }
    }

    fn contains(&mut self, epoch: u64, address: u64, now_ms: u64) -> Option<u64> {
        if self.epoch != epoch {
            self.len = 0;
            self.epoch = epoch;
            return None;
        }
        for i in 0..self.len {
            let e = self.entries[i];
            if (e.start..e.end).contains(&address) {
                if now_ms < e.expires_ms {
                    if i > 0 {
                        self.entries.copy_within(0..i, 1);
                        self.entries[0] = e;
                    }
                    return Some(e.expires_ms);
                }
                self.len -= 1;
                self.entries[i] = self.entries[self.len];
                return None;
            }
        }
        None
    }

    fn insert(&mut self, epoch: u64, start: u64, end: u64, expires_ms: u64) {
        if self.epoch != epoch {
            self.len = 0;
            self.epoch = epoch;
        }
        let entry = TlsRegion {
            start,
            end,
            expires_ms,
        };
        for i in 0..self.len {
            let cur = self.entries[i];
            if start <= cur.start && cur.end <= end {
                self.entries.copy_within(0..i, 1);
                self.entries[0] = entry;
                return;
            }
        }
        let keep = self.len.min(TLS_REGION_CAP - 1);
        self.entries.copy_within(0..keep, 1);
        self.entries[0] = entry;
        if self.len < TLS_REGION_CAP {
            self.len += 1;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct ExactMissSlot {
    address: u64,
    end: u64,
    expires_ms: u64,
}

/// Separate per-thread exact-miss cache keyed on `(lookup_epoch, neg_epoch)` so
/// repeat failing `(address, end)` lookups return `None` without touching
/// `ALIASED`, `BUFFERS`, `LOOSE`, or `REGIONS`, and without evicting positive
/// hits from `LookupCache`.
struct ExactMissCache {
    lookup_epoch: u64,
    neg_epoch: u64,
    dirty: bool,
    slots: Box<[[ExactMissSlot; 2]]>,
}

impl ExactMissCache {
    fn new(lookup_epoch: u64, neg_epoch: u64) -> Self {
        let slots = std::iter::repeat_with(|| [ExactMissSlot::default(), ExactMissSlot::default()])
            .take(EXACT_SETS)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            lookup_epoch,
            neg_epoch,
            dirty: false,
            slots,
        }
    }

    fn clear_if_stale(&mut self, lookup_epoch: u64, neg_epoch: u64) {
        if self.lookup_epoch != lookup_epoch || self.neg_epoch != neg_epoch {
            if self.dirty {
                for pair in &mut self.slots {
                    *pair = [ExactMissSlot::default(), ExactMissSlot::default()];
                }
                self.dirty = false;
            }
            self.lookup_epoch = lookup_epoch;
            self.neg_epoch = neg_epoch;
        }
    }

    fn get(
        &mut self,
        lookup_epoch: u64,
        neg_epoch: u64,
        address: u64,
        end: u64,
        clock: impl FnOnce() -> u64,
    ) -> bool {
        if self.lookup_epoch != lookup_epoch || self.neg_epoch != neg_epoch {
            self.clear_if_stale(lookup_epoch, neg_epoch);
            return false;
        }
        if !self.dirty {
            return false;
        }
        let pair = &mut self.slots[exact_set(address, end)];
        for way in 0..2 {
            if pair[way].address == address && pair[way].end == end {
                if clock() < pair[way].expires_ms {
                    if way == 1 {
                        pair.swap(0, 1);
                    }
                    return true;
                }
                pair[way] = ExactMissSlot::default();
                return false;
            }
        }
        false
    }

    fn insert(
        &mut self,
        lookup_epoch: u64,
        neg_epoch: u64,
        address: u64,
        end: u64,
        expires_ms: u64,
    ) {
        self.clear_if_stale(lookup_epoch, neg_epoch);
        let pair = &mut self.slots[exact_set(address, end)];
        let entry = ExactMissSlot {
            address,
            end,
            expires_ms,
        };
        if pair[0].address == address && pair[0].end == end {
            pair[0] = entry;
        } else {
            pair[1] = std::mem::replace(&mut pair[0], entry);
        }
        self.dirty = true;
    }
}

fn exact_set(address: u64, end: u64) -> usize {
    let mut h = address ^ end.rotate_left(29);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    (h as usize) & (EXACT_SETS - 1)
}

/// Shared uncommitted-region table. Leaf lock: never acquired while holding
/// `BUFFERS`, `ALIASED`, `LOOSE`, `MARKS`, or `GUARDS`, and never acquires any
/// other lock while held.
static REGIONS: RwLock<RegionMap> = RwLock::new(RegionMap {
    regions: BTreeMap::new(),
});

/// True once any thread has entered the slow `VirtualQuery` path. Keeps
/// invalidation calls on workloads with no uncommitted loose lookups (such as
/// steady-state D3DMetal) to a single clean atomic load.
static EVER_QUERIED: AtomicBool = AtomicBool::new(false);

/// Bumped under `REGIONS.write()` on every invalidation. Checked against a
/// pre-`VirtualQuery` snapshot before inserting so a racing commit/remap can
/// never be clobbered by a stale `VirtualQuery` result.
static INVALIDATION_SEQ: AtomicU64 = AtomicU64::new(1);

/// Bumped whenever thread-local negative caches must drop entries. Separate
/// from [`super::LOOKUP_EPOCH`] so negative invalidations never disturb warm
/// positive hits in `LookupCache` or `quick::ResolvedBuffer`.
static NEG_EPOCH: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static TLS_REGIONS: RefCell<TlsRegionCache> = const { RefCell::new(TlsRegionCache::new()) };
    static TLS_EXACT: RefCell<Option<ExactMissCache>> = const { RefCell::new(None) };
}

/// Diagnostics counters: `[exact_hits, region_hits, queries, invalidations]`.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(super) fn take_stats() -> [u64; 4] {
    [
        STATS[0].swap(0, Ordering::Relaxed),
        STATS[1].swap(0, Ordering::Relaxed),
        STATS[2].swap(0, Ordering::Relaxed),
        STATS[3].swap(0, Ordering::Relaxed),
    ]
}

#[cfg(test)]
thread_local! {
    static TTL_OVERRIDE: std::cell::Cell<Option<Option<u64>>> = const { std::cell::Cell::new(None) };
    static TEST_QUERIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static TEST_EXACT_HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Scoped test guard to override the negative-cache TTL on the current thread
/// (`None` disables negative caching).
#[cfg(test)]
pub(super) struct TtlGuard(Option<Option<u64>>);

#[cfg(test)]
impl TtlGuard {
    pub(super) fn set(ttl_ms: Option<u64>) -> Self {
        Self(TTL_OVERRIDE.with(|c| c.replace(Some(ttl_ms))))
    }
}

#[cfg(test)]
impl Drop for TtlGuard {
    fn drop(&mut self) {
        TTL_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
pub(super) fn test_queries() -> u64 {
    TEST_QUERIES.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(super) fn test_exact_hits() -> u64 {
    TEST_EXACT_HITS.with(std::cell::Cell::get)
}

fn ttl_ms_from_env(enabled: Option<&OsStr>, ms: Option<&OsStr>) -> Option<u64> {
    // Opt-in on this line: only `MANGROVE_NEGATIVE_LOOKUP=1` turns it on.
    if enabled != Some(OsStr::new("1")) {
        return None;
    }
    match ms.and_then(|v| v.to_str()).map(str::trim) {
        Some("0") => None,
        Some(s) => Some(
            s.parse::<u64>()
                .ok()
                .filter(|&n| n > 0)
                .unwrap_or(DEFAULT_TTL_MS),
        ),
        None => Some(DEFAULT_TTL_MS),
    }
}

pub(super) fn ttl_ms() -> Option<u64> {
    #[cfg(test)]
    if let Some(v) = TTL_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static TTL: OnceLock<Option<u64>> = OnceLock::new();
    *TTL.get_or_init(|| {
        ttl_ms_from_env(
            std::env::var_os("MANGROVE_NEGATIVE_LOOKUP").as_deref(),
            std::env::var_os("MANGROVE_NEGATIVE_LOOKUP_MS").as_deref(),
        )
    })
}

pub(super) fn epoch() -> u64 {
    NEG_EPOCH.load(Ordering::Acquire)
}

/// Result of checking whether `address` is committed for [`super::loose_checked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LooseCommit {
    /// Address is committed and readable; caller may build a loose window.
    Committed,
    /// Address is uncommitted and the miss may be cached until `expires_ms`.
    UncommittedCacheable { expires_ms: u64 },
    /// Address is uncommitted or invalid, but must not be cached.
    UncommittedUncacheable,
}

/// Checks the lazily-allocated per-thread exact-miss cache for `(address, end)`
/// at `lookup_epoch`. Returns `false` with zero atomics/allocations on threads
/// that have never recorded a cacheable miss.
pub(super) fn exact_get(lookup_epoch: u64, address: u64, end: u64) -> bool {
    let hit = TLS_EXACT.with(|cell| {
        let mut guard = cell.borrow_mut();
        let Some(cache) = guard.as_mut() else {
            return false;
        };
        if ttl_ms().is_none() {
            return false;
        }
        cache.get(lookup_epoch, epoch(), address, end, crate::resource::now_ms)
    });
    if hit {
        STATS[0].fetch_add(1, Ordering::Relaxed);
        #[cfg(test)]
        TEST_EXACT_HITS.with(|c| c.set(c.get() + 1));
    }
    hit
}

/// Records a cacheable miss `(address, end)` in the per-thread exact-miss cache
/// only if neither `lookup_epoch` nor `neg_epoch` moved while the lookup ran.
pub(super) fn exact_insert(
    lookup_epoch_before: u64,
    neg_epoch_before: u64,
    address: u64,
    end: u64,
    expires_ms: u64,
) {
    if ttl_ms().is_none() {
        return;
    }
    if super::lookup_epoch() != lookup_epoch_before || epoch() != neg_epoch_before {
        return;
    }
    TLS_EXACT.with(|cell| {
        let mut guard = cell.borrow_mut();
        let cache =
            guard.get_or_insert_with(|| ExactMissCache::new(lookup_epoch_before, neg_epoch_before));
        cache.insert(
            lookup_epoch_before,
            neg_epoch_before,
            address,
            end,
            expires_ms,
        );
    });
}

fn record_uncommitted(
    start: u64,
    end: u64,
    seq_before: u64,
    now_ms: u64,
    ttl_ms: u64,
) -> Option<(u64, u64, u64, u64)> {
    let mut map = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    if INVALIDATION_SEQ.load(Ordering::Acquire) != seq_before {
        return None;
    }
    let ((r_start, r_end, expires_ms), cleared) = map.insert(start, end, now_ms, ttl_ms);
    let epoch_at_insert = if cleared {
        NEG_EPOCH.fetch_add(1, Ordering::AcqRel) + 1
    } else {
        NEG_EPOCH.load(Ordering::Acquire)
    };
    Some((r_start, r_end, expires_ms, epoch_at_insert))
}

/// Checks whether `address` is committed for [`super::loose_checked`], serving known
/// uncommitted `MEM_RESERVE`/`MEM_FREE` spans from the TLS MRU or shared
/// interval table before falling back to `VirtualQuery`.
pub(super) fn check_loose_committed(address: u64) -> LooseCommit {
    let Some(ttl) = ttl_ms() else {
        #[cfg(test)]
        TEST_QUERIES.with(|c| c.set(c.get() + 1));
        return if crate::texture::committed(address as *const u8, 1) {
            LooseCommit::Committed
        } else {
            LooseCommit::UncommittedUncacheable
        };
    };

    let cur_epoch = epoch();
    let now = crate::resource::now_ms();
    if let Some(expires_ms) =
        TLS_REGIONS.with(|cell| cell.borrow_mut().contains(cur_epoch, address, now))
    {
        STATS[1].fetch_add(1, Ordering::Relaxed);
        return LooseCommit::UncommittedCacheable { expires_ms };
    }

    let global_hit = if EVER_QUERIED.load(Ordering::Acquire) {
        let map = REGIONS.read().unwrap_or_else(|e| e.into_inner());
        map.contains(address, now)
    } else {
        None
    };
    if let Some((start, end, expires_ms)) = global_hit {
        STATS[1].fetch_add(1, Ordering::Relaxed);
        TLS_REGIONS.with(|cell| {
            cell.borrow_mut().insert(cur_epoch, start, end, expires_ms);
        });
        return LooseCommit::UncommittedCacheable { expires_ms };
    }

    // Mark queried before capturing `INVALIDATION_SEQ` with `SeqCst` so any
    // concurrent `invalidate_memory` observes `EVER_QUERIED == true` and bumps
    // `INVALIDATION_SEQ`.
    if !EVER_QUERIED.load(Ordering::Relaxed) {
        EVER_QUERIED.store(true, Ordering::SeqCst);
    }
    let seq_before = INVALIDATION_SEQ.load(Ordering::SeqCst);
    STATS[2].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    TEST_QUERIES.with(|c| c.set(c.get() + 1));

    match crate::texture::check_committed(address as *const u8, 1) {
        crate::texture::CommittedCheck::Committed => LooseCommit::Committed,
        crate::texture::CommittedCheck::Invalid => LooseCommit::UncommittedUncacheable,
        crate::texture::CommittedCheck::Uncommitted {
            start,
            end,
            cacheable,
        } => {
            if !cacheable || start >= end {
                return LooseCommit::UncommittedUncacheable;
            }
            let insert_now = crate::resource::now_ms();
            match record_uncommitted(start, end, seq_before, insert_now, ttl) {
                Some((r_start, r_end, expires_ms, epoch_at_insert)) => {
                    TLS_REGIONS.with(|cell| {
                        cell.borrow_mut()
                            .insert(epoch_at_insert, r_start, r_end, expires_ms);
                    });
                    LooseCommit::UncommittedCacheable { expires_ms }
                }
                None => LooseCommit::UncommittedUncacheable,
            }
        }
    }
}

fn align_out_pages(from: u64, to: u64) -> (u64, u64) {
    let start = from & !(OS_PAGE - 1);
    let end = to.checked_next_multiple_of(OS_PAGE).unwrap_or(u64::MAX);
    (start, end)
}

/// Invalidates any cached uncommitted spans overlapping `[from, to)` (rounded
/// outward to 4 KiB OS page boundaries) and bumps [`INVALIDATION_SEQ`] and
/// [`NEG_EPOCH`]. Called on title memory commits, physical-page remaps, and
/// unmaps/frees.
pub(super) fn invalidate_memory(from: u64, to: u64) {
    if from >= to || !EVER_QUERIED.load(Ordering::SeqCst) {
        return;
    }
    let (from, to) = align_out_pages(from, to);
    let mut map = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    INVALIDATION_SEQ.fetch_add(1, Ordering::SeqCst);
    let _ = map.remove_range(from, to);
    NEG_EPOCH.fetch_add(1, Ordering::Release);
    STATS[3].fetch_add(1, Ordering::Relaxed);
}

/// Punches `[from, to)` out of [`REGIONS`] when a buffer, alias, or loose
/// window is registered over it. Fast-paths out under a read lock when no
/// cached negative region overlaps `[from, to)`.
pub(super) fn punch_covered(from: u64, to: u64) {
    if from >= to || !EVER_QUERIED.load(Ordering::Acquire) {
        return;
    }
    let overlaps = {
        let map = REGIONS.read().unwrap_or_else(|e| e.into_inner());
        map.overlaps(from, to)
    };
    if !overlaps {
        return;
    }
    let mut map = REGIONS.write().unwrap_or_else(|e| e.into_inner());
    INVALIDATION_SEQ.fetch_add(1, Ordering::SeqCst);
    if map.remove_range(from, to) {
        NEG_EPOCH.fetch_add(1, Ordering::Release);
        STATS[3].fetch_add(1, Ordering::Relaxed);
    }
}

/// Best-effort sweep of expired entries called once per presented frame from
/// [`super::trim_pools_at`]. Uses `try_write` so presentation never stalls.
pub(super) fn prune_expired() {
    if !EVER_QUERIED.load(Ordering::Acquire) {
        return;
    }
    let mut map = match REGIONS.try_write() {
        Ok(map) => map,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return,
    };
    if map.prune_expired(crate::resource::now_ms()) {
        NEG_EPOCH.fetch_add(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_out_pages_rounds_outward_to_4k_boundaries() {
        assert_eq!(align_out_pages(0x1000, 0x2000), (0x1000, 0x2000));
        assert_eq!(align_out_pages(0x1001, 0x1002), (0x1000, 0x2000));
        assert_eq!(align_out_pages(0x1fff, 0x2001), (0x1000, 0x3000));
        assert_eq!(
            align_out_pages(u64::MAX - 10, u64::MAX),
            ((u64::MAX - 10) & !(OS_PAGE - 1), u64::MAX)
        );
    }

    #[test]
    fn ttl_env_switch_is_opt_in_and_parses_overrides() {
        let on = Some(OsStr::new("1"));
        assert_eq!(ttl_ms_from_env(None, None), None, "off unless asked for");
        assert_eq!(ttl_ms_from_env(None, Some(OsStr::new("25"))), None);
        assert_eq!(ttl_ms_from_env(Some(OsStr::new("0")), None), None);
        assert_eq!(ttl_ms_from_env(Some(OsStr::new("yes")), None), None);
        assert_eq!(ttl_ms_from_env(on, None), Some(DEFAULT_TTL_MS));
        assert_eq!(ttl_ms_from_env(on, Some(OsStr::new("0"))), None);
        assert_eq!(ttl_ms_from_env(on, Some(OsStr::new("25"))), Some(25));
        assert_eq!(ttl_ms_from_env(on, Some(OsStr::new(" 32 "))), Some(32));
        assert_eq!(
            ttl_ms_from_env(on, Some(OsStr::new("bogus"))),
            Some(DEFAULT_TTL_MS)
        );
    }

    #[test]
    fn region_map_subsumes_splits_and_preserves_unverified_expiry() {
        let mut map = RegionMap::default();
        // Query 1 in the middle of a reservation: [0x2000, 0x5000) expires at t=116.
        let (r1, cleared) = map.insert(0x2000, 0x5000, 100, 16);
        assert!(!cleared);
        assert_eq!(r1, (0x2000, 0x5000, 116));
        assert!(map.contains(0x2000, 100).is_some());
        assert!(map.contains(0x4fff, 115).is_some());
        assert!(map.contains(0x2000, 116).is_none(), "expired at boundary");

        // Query 2 at a lower address in the same reservation subsumes r1: [0x1000, 0x5000).
        let (r2, _) = map.insert(0x1000, 0x5000, 105, 16);
        assert_eq!(r2, (0x1000, 0x5000, 121));
        assert_eq!(map.regions.len(), 1);
        assert!(map.contains(0x1234, 120).is_some());

        // Partial overlap at [0x3000, 0x6000) later must NOT extend [0x1000, 0x3000)'s expiry!
        let _ = map.insert(0x3000, 0x6000, 115, 16);
        assert_eq!(map.regions.len(), 2);
        assert_eq!(map.contains(0x2000, 120), Some((0x1000, 0x3000, 121)));
        assert_eq!(
            map.contains(0x2000, 121),
            None,
            "unverified left tail expired on time"
        );
        assert_eq!(map.contains(0x3000, 121), Some((0x3000, 0x6000, 131)));

        // Splitting the middle out of [0x3000, 0x6000) leaves [0x3000, 0x4000) and [0x5000, 0x6000).
        assert!(map.remove_range(0x4000, 0x5000));
        assert_eq!(map.contains(0x3fff, 125), Some((0x3000, 0x4000, 131)));
        assert_eq!(map.contains(0x4000, 125), None);
        assert_eq!(map.contains(0x4fff, 125), None);
        assert_eq!(map.contains(0x5000, 125), Some((0x5000, 0x6000, 131)));

        // Removing a range spanning multiple entries trims both ends cleanly.
        assert!(map.remove_range(0x3800, 0x5800));
        assert_eq!(map.contains(0x37ff, 125), Some((0x3000, 0x3800, 131)));
        assert_eq!(map.contains(0x3800, 125), None);
        assert_eq!(map.contains(0x57ff, 125), None);
        assert_eq!(map.contains(0x5800, 125), Some((0x5800, 0x6000, 131)));
        assert!(!map.overlaps(0x3800, 0x5800));
        assert!(map.overlaps(0x57ff, 0x5801));
    }

    #[test]
    fn region_map_coalesces_same_expiry_adjacent_and_enforces_cap() {
        let mut map = RegionMap::default();
        let _ = map.insert(0x1000, 0x2000, 50, 16);
        let (merged, _) = map.insert(0x2000, 0x3000, 50, 16);
        assert_eq!(merged, (0x1000, 0x3000, 66));
        assert_eq!(map.regions.len(), 1);

        // Fill to cap with disjoint intervals at t=100, then trigger clear on overflow.
        let mut big = RegionMap::default();
        for i in 0..MAX_REGIONS {
            let base = ((i as u64) + 1) * 0x2000;
            let (_, cleared) = big.insert(base, base + 0x1000, 100, 16);
            assert!(!cleared);
        }
        assert_eq!(big.regions.len(), MAX_REGIONS);
        let (_, cleared) = big.insert(0x1_0000_0000, 0x1_0000_1000, 100, 16);
        assert!(
            cleared,
            "live map at MAX_REGIONS must clear before inserting"
        );
        assert_eq!(big.regions.len(), 1);
    }

    #[test]
    fn tls_region_cache_hits_promotes_mru_expires_and_drops_on_epoch() {
        let mut tls = TlsRegionCache::new();
        tls.insert(1, 0x10_0000, 0x20_0000, 116);
        tls.insert(1, 0x30_0000, 0x40_0000, 116);
        assert_eq!(tls.contains(1, 0x15_0000, 110), Some(116));
        assert_eq!(
            tls.entries[0].start, 0x10_0000,
            "hit promoted to MRU slot 0"
        );
        assert_eq!(
            tls.contains(1, 0x15_0000, 116),
            None,
            "expired entry evicted"
        );
        assert_eq!(
            tls.contains(2, 0x35_0000, 110),
            None,
            "epoch bump clears TLS cache"
        );
    }

    #[test]
    fn record_uncommitted_aborts_when_invalidation_races() {
        let _ttl = TtlGuard::set(Some(60_000));
        if !EVER_QUERIED.load(Ordering::Relaxed) {
            EVER_QUERIED.store(true, Ordering::SeqCst);
        }
        let seq_before = INVALIDATION_SEQ.load(Ordering::SeqCst);
        // Simulate a concurrent commit/remap invalidating while VirtualQuery ran.
        invalidate_memory(0x5000_0000_0000, 0x5000_0001_0000);
        let now = crate::resource::now_ms();
        assert!(
            record_uncommitted(0x5000_0000_0000, 0x5000_0001_0000, seq_before, now, 60_000)
                .is_none(),
            "stale VirtualQuery result must not be published after a concurrent invalidation"
        );
    }

    #[test]
    fn negative_region_cache_caches_reserve_invalidates_and_expires() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let _ttl = TtlGuard::set(Some(5_000));
        let len = 4 * crate::watch::PAGE;
        // SAFETY: fresh reservation freed before returning.
        let base =
            unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        // Clear any prior test's cached `MEM_FREE` span covering this address.
        invalidate_memory(base, base + len as u64);

        let before = test_queries();
        // Warm the negative cache (retry briefly if a parallel test bumped
        // `INVALIDATION_SEQ` while `VirtualQuery` was in flight).
        let mut warmed = false;
        for _ in 0..8 {
            if matches!(
                check_loose_committed(base + 0x100),
                LooseCommit::UncommittedCacheable { .. }
            ) {
                warmed = true;
                break;
            }
        }
        assert!(warmed, "MEM_RESERVE lookup must populate negative cache");
        let after_warm = test_queries();
        assert!(after_warm > before, "first lookup must query OS");

        // Repeat at same address AND at a different offset in the same reservation: 0 queries.
        assert!(matches!(
            check_loose_committed(base + 0x100),
            LooseCommit::UncommittedCacheable { .. }
        ));
        assert!(matches!(
            check_loose_committed(base + 2 * crate::watch::PAGE as u64 + 0x40),
            LooseCommit::UncommittedCacheable { .. }
        ));
        assert_eq!(
            test_queries(),
            after_warm,
            "same and sibling offsets in MEM_RESERVE must hit negative cache"
        );

        // Commit page 2 and invalidate via title_memory_committed: page 2 becomes Committed,
        // while page 3 remains cached without another VirtualQuery.
        let page2 = base + 2 * crate::watch::PAGE as u64;
        // SAFETY: committing one page inside our reservation.
        let committed = unsafe {
            VirtualAlloc(
                page2 as *const _,
                crate::watch::PAGE,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert_eq!(committed as u64, page2);
        super::super::title_memory_committed(page2 as usize, crate::watch::PAGE);

        assert_eq!(check_loose_committed(page2 + 0x40), LooseCommit::Committed);
        let after_page2 = test_queries();
        assert_eq!(
            after_page2,
            after_warm + 1,
            "invalidated page re-queries and sees commit"
        );

        // Page 3 was outside the committed range and still lives in the global split region.
        assert!(matches!(
            check_loose_committed(base + 3 * crate::watch::PAGE as u64 + 0x40),
            LooseCommit::UncommittedCacheable { .. }
        ));
        assert_eq!(
            test_queries(),
            after_page2,
            "untouched sibling page stays cached across split invalidation"
        );

        // Commit page 1 and invalidate via forget_range (works even when shadow_keep is off).
        let page1 = base + crate::watch::PAGE as u64;
        // SAFETY: committing one page inside our reservation.
        let committed1 = unsafe {
            VirtualAlloc(
                page1 as *const _,
                crate::watch::PAGE,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert_eq!(committed1 as u64, page1);
        super::super::forget_range(page1 as usize, crate::watch::PAGE);
        assert_eq!(check_loose_committed(page1 + 0x20), LooseCommit::Committed);

        // Unhooked commit on page 0 becomes visible once a short TTL expires.
        drop(_ttl);
        let _short_ttl = TtlGuard::set(Some(5));
        invalidate_memory(base, base + crate::watch::PAGE as u64);
        let mut short_warmed = false;
        for _ in 0..8 {
            if matches!(
                check_loose_committed(base + 0x10),
                LooseCommit::UncommittedCacheable { .. }
            ) {
                short_warmed = true;
                break;
            }
        }
        assert!(short_warmed, "page 0 should cache with short TTL");
        // SAFETY: committing page 0 without calling any invalidation hook.
        let committed0 = unsafe {
            VirtualAlloc(
                base as *const _,
                crate::watch::PAGE,
                MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert_eq!(committed0 as u64, base);
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert_eq!(
            check_loose_committed(base + 0x10),
            LooseCommit::Committed,
            "unhooked commit must become visible after TTL expires"
        );

        invalidate_memory(base, base + len as u64);
        // SAFETY: freeing our reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn exact_miss_cache_hits_expires_and_invalidates_on_either_epoch() {
        let mut cache = ExactMissCache::new(10, 1);
        cache.insert(10, 1, 0x8_0000_1000, 0x8_0000_1040, 116);
        assert!(cache.get(10, 1, 0x8_0000_1000, 0x8_0000_1040, || 100));
        assert!(
            !cache.get(10, 1, 0x8_0000_1000, 0x8_0000_1080, || 100),
            "different end misses"
        );
        assert!(
            !cache.get(10, 1, 0x8_0000_1000, 0x8_0000_1040, || 116),
            "expired slot misses and clears"
        );

        // Re-insert and verify lookup_epoch bump invalidates.
        cache.insert(10, 1, 0x8_0000_1000, 0x8_0000_1040, 200);
        assert!(!cache.get(11, 1, 0x8_0000_1000, 0x8_0000_1040, || 100));

        // Re-insert at (11, 1) and verify neg_epoch bump invalidates.
        cache.insert(11, 1, 0x8_0000_1000, 0x8_0000_1040, 200);
        assert!(cache.get(11, 1, 0x8_0000_1000, 0x8_0000_1040, || 100));
        assert!(!cache.get(11, 2, 0x8_0000_1000, 0x8_0000_1040, || 100));
    }

    #[test]
    fn negative_cache_disabled_with_zero_queries_every_time() {
        use windows_sys::Win32::System::Memory::{
            MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let _off = TtlGuard::set(None);
        let len = crate::watch::PAGE;
        // SAFETY: fresh reservation freed below.
        let base =
            unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let before = test_queries();
        assert_eq!(
            check_loose_committed(base + 0x10),
            LooseCommit::UncommittedUncacheable
        );
        assert_eq!(
            check_loose_committed(base + 0x10),
            LooseCommit::UncommittedUncacheable
        );
        assert_eq!(test_queries(), before + 2);
        // SAFETY: freeing our reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }
}
