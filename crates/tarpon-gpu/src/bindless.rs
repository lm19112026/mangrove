//! Views shaders reach through the resource heap itself (decision 0007,
//! "Heap-indexed views"). Grand Theft Auto VI is largely bindless: its
//! shaders load descriptors at indices they take from root constants or
//! memory (`HostShader::heap`), so no draw names the views it reads. Every
//! view the title writes into a shader-visible heap gets its host view when
//! it is written (`descriptor::host`), and each heap keeps here what its
//! slots view that title memory feeds: ranges of host buffer copies, and
//! textures whose contents the title writes. A submission whose lists run
//! such shaders first brings all of them up to date (what changed since,
//! `crate::watch`).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex};

use crate::backend::{HostGpu, HostTextures};
use crate::census_fast::{Snapshot, SnapshotCache, UnorderedIndex};
use crate::census_maps::{Hashing, RangesMap};
use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::shadow::Shadow;
use crate::slot_set::{SlotBits, SlotSet};

/// What a title heap slot views that title memory feeds.
#[derive(Clone)]
pub(crate) enum Seen {
    /// `len` bytes at `address` of a buffer's host copy; unordered access.
    Buffer(Arc<Shadow>, u64, u64, bool),
    /// A title texture (resource object) whose contents the title writes.
    Texture(usize),
    /// A view left without a host view (textures the title placed itself),
    /// by kind (diagnostics: `KINDS`), with a placed texture's address and
    /// console bytes.
    Left(#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))] (usize, u64, u64)),
}

#[cfg(windows)]
impl Seen {
    /// Constructs a shader-resource (non-UAV) buffer entry matching [`seen`],
    /// clamping `len` to the bytes remaining in `shadow` from `address`.
    pub(crate) fn shader_buffer(shadow: Arc<Shadow>, address: u64, len: u64) -> Option<Self> {
        if len == 0 {
            return None;
        }
        let len = len.min(shadow.left(address));
        Some(Self::Buffer(shadow, address, len, false))
    }
}

/// One slot update submitted to [`Viewed::set_batch_resolved`].
#[cfg(windows)]
pub(crate) enum BatchUpdate<'a> {
    /// Clear a slot's previous entry.
    Clear,
    /// Prepared buffer view, which must still name the current shadow.
    Quick(&'a Option<Seen>, u64),
    #[cfg(test)]
    TestResolved(&'a Option<Seen>),
    /// View to resolve via [`seen`] or [`left_kind`] outside the registry lock.
    View(&'a View, bool),
}

/// Kinds of views left without a host view, for the census.
#[cfg(feature = "diagnostics")]
const KINDS: [&str; 4] = ["buffer", "unordered buffer", "placed texture", "other"];

/// A heap's slots that view title memory, and the distinct buffer ranges
/// and textures among them (with how many slots view each).
pub(crate) struct Viewed {
    inner: Mutex<Inner>,
    /// Generation-cached widening snapshot when `TARPON_CENSUS_FAST=1`.
    fast: Option<SnapshotCache<Shadow>>,
    /// Monotonic generation bumped whenever `inner.hulls` changes, so
    /// submission batching can skip repeat `refresh` walks of an unchanged heap.
    hull_generation: AtomicU64,
    /// Whether fast multiply-and-fold hashing is active (`TARPON_QUICK_SYNC`).
    quick_maps: bool,
    /// The heap's slots holding a texture view left for its first read
    /// ([`Viewed::owe`]): a submission reading one through the heap reads
    /// null until a landing has seen the read mark and made the view.
    owed: Mutex<std::collections::HashSet<u32>>,
    /// Whether `owed` holds any (one load per flight indexing the heap).
    owes: AtomicBool,
}

/// Slots owed over all heaps ([`Viewed::owe`]), for the frame report.
static OWED_TOTAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// How many heap slots hold a view left for its first read, all heaps.
pub(crate) fn owed_total() -> usize {
    OWED_TOTAL.load(Relaxed)
}

impl Drop for Viewed {
    fn drop(&mut self) {
        let n = self.owed.get_mut().map_or(0, |o| o.len());
        if n != 0 {
            OWED_TOTAL.fetch_sub(n, Relaxed);
        }
    }
}

impl Default for Viewed {
    fn default() -> Self {
        Self::with_options(
            crate::census_fast::on(),
            crate::census_maps::quick_maps(),
            crate::ranges::disjoint_spans_enabled(),
        )
    }
}

impl Viewed {
    #[cfg(test)]
    pub(crate) fn new(fast: bool) -> Self {
        Self::with_disjoint_spans(fast, crate::ranges::disjoint_spans_enabled())
    }

    /// Creates a test registry with explicit census and disjoint-span settings.
    #[cfg(test)]
    pub(crate) fn with_disjoint_spans(fast: bool, disjoint_spans: bool) -> Self {
        Self::with_options(fast, crate::census_maps::quick_maps(), disjoint_spans)
    }

    /// Map selection changes how slots and ranges are indexed. Each copy's
    /// ordered endpoint and page indexes still determine its refresh spans.
    pub(crate) fn with_options(fast: bool, quick_maps: bool, disjoint_spans: bool) -> Self {
        Viewed {
            inner: Mutex::new(Inner::new(fast, quick_maps, disjoint_spans)),
            fast: fast.then(SnapshotCache::default),
            hull_generation: AtomicU64::new(0),
            quick_maps,
            owed: Mutex::default(),
            owes: AtomicBool::new(false),
        }
    }

    /// Slot `slot` of the heap holds a texture view left for its first read
    /// (a texture the title placed itself, one given up): made once a
    /// landing has seen a shader read it (`crate::descriptor::make_read`).
    pub(crate) fn owe(&self, slot: u32) {
        let mut owed = self.owed.lock().unwrap_or_else(|e| e.into_inner());
        if owed.insert(slot) {
            OWED_TOTAL.fetch_add(1, Relaxed);
            self.owes.store(true, Release);
        }
    }

    /// Slot `slot` holds a view again, or a landing saw its read and makes
    /// the view.
    pub(crate) fn owed_made(&self, slot: u32) {
        if !self.owes_any() {
            return;
        }
        let mut owed = self.owed.lock().unwrap_or_else(|e| e.into_inner());
        if owed.remove(&slot) {
            OWED_TOTAL.fetch_sub(1, Relaxed);
            if owed.is_empty() {
                self.owes.store(false, Release);
            }
        }
    }

    /// Whether a slot of the heap holds a view left for its first read
    /// (`TARPON_MARKS_BEHIND`: a flight whose programs index the heap may
    /// read null where the landing of a flight ahead would have made it).
    pub(crate) fn owes_any(&self) -> bool {
        self.owes.load(Acquire)
    }

    /// Monotonic generation bumped whenever `inner.hulls` changes.
    pub(crate) fn hull_generation(&self) -> u64 {
        self.hull_generation.load(Acquire)
    }

    /// Slot `index` views the texture of title object `resource` (tests,
    /// without a live title descriptor record).
    #[cfg(test)]
    pub(crate) fn set_texture_slot(&self, index: u32, resource: usize) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.apply_slot(index, Some(Cow::Owned(Seen::Texture(resource))), None);
    }

    /// Sets or clears a buffer slot directly for unit tests without needing a
    /// live title descriptor record.
    #[cfg(test)]
    pub(crate) fn set_buffer_slot(
        &self,
        index: u32,
        entry: Option<(&Arc<Shadow>, u64, u64, bool)>,
    ) {
        let seen = entry.map(|(shadow, address, len, uav)| {
            let len = len.min(shadow.left(address));
            Seen::Buffer(shadow.clone(), address, len, uav)
        });
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let (unordered_changed, hulls_changed) =
            inner.apply_slot(index, seen.map(Cow::Owned), None);
        if hulls_changed {
            self.hull_generation.fetch_add(1, Release);
        }
        if unordered_changed && let Some(fast) = &self.fast {
            fast.invalidate();
        }
    }
    /// Keeps the walk of its textures between submissions, or stops
    /// (tests and benchmarks: `TARPON_HEAP_WALK_CACHE` decides for the
    /// heaps the title makes).
    #[cfg(test)]
    pub(crate) fn cache_walk(&self, on: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !on {
            inner.walk = None;
        } else if inner.walk.is_none() {
            let mut walk = Walk::default();
            for &r in inner.textures.keys() {
                walk.add(r);
            }
            inner.walk = Some(walk);
        }
    }

    /// The textures its cached walk holds (tests).
    #[cfg(test)]
    fn walked(&self) -> Option<Vec<usize>> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.walk.as_ref().map(|w| {
            let mut r: Vec<usize> = w.entries.iter().map(|e| e.resource).collect();
            r.sort_unstable();
            r
        })
    }
}

pub(crate) type Range = (usize, u64, u64, bool);

/// A coalesced refresh span: copy, start, bytes, unordered access, the copy's
/// bit in the change tracker (`crate::watch::clean_bit`).
#[cfg(test)]
type Hull = (Arc<Shadow>, u64, u64, bool, Option<u32>);

/// Bucket granularity for [`CopySpans`] (`64 KiB`, matching `watch`'s guard
/// page size). Tracking occupancy per 64 KiB page rather than per distinct
/// buffer-view range keeps intra-page slot churn O(1) without setting `dirty`,
/// and caps `recompute` work to O(occupied 64 KiB pages) instead of O(views).
const CHUNK_SHIFT: u32 = 16;
/// Maximum number of 64 KiB pages a range covers before it is stored directly
/// in `CopySpans::large` instead of per-page buckets (`<= 512 KiB` stays
/// bucketed, which covers >99.9% of heap buffer views).
const MAX_SMALL_CHUNKS: u64 = 8;

/// Ref-counted active range bounds within one 64 KiB page of a host copy.
#[derive(Clone, Copy)]
struct PageBucket {
    count: u32,
    min_lo: u64,
    max_hi: u64,
}

/// Zero-allocation merge of two ascending `(from, to)` interval iterators.
struct MergeIntervals<A: Iterator<Item = (u64, u64)>, B: Iterator<Item = (u64, u64)>> {
    a: std::iter::Peekable<A>,
    b: std::iter::Peekable<B>,
}

impl<A: Iterator<Item = (u64, u64)>, B: Iterator<Item = (u64, u64)>> Iterator
    for MergeIntervals<A, B>
{
    type Item = (u64, u64);
    fn next(&mut self) -> Option<Self::Item> {
        match (self.a.peek(), self.b.peek()) {
            (Some(&x), Some(&y)) => {
                if x <= y {
                    self.a.next()
                } else {
                    self.b.next()
                }
            }
            (Some(_), None) => self.a.next(),
            (None, Some(_)) => self.b.next(),
            (None, None) => None,
        }
    }
}

/// The least (or with `most`, the greatest) of a multiset of addresses, as
/// a copy's range starts and ends keep it ([`CopySpans`]): counted in a hash
/// map, with a heap of them from which those no longer counted are taken
/// lazily. Ordered maps of every start and end were most of the time of a
/// heap sync's noting what its slots view: each range entered or left took
/// two lookups down trees of tens of thousands of addresses, where only the
/// least start and greatest end are ever asked for.
struct Extreme {
    counts: HashMap<u64, u32, Hashing>,
    /// Addresses counted, as heap keys ([`Extreme::key`]): some no longer
    /// counted, some more than once (counted again after they went).
    heap: std::collections::BinaryHeap<u64>,
    /// Current least/greatest counted address, cached so non-boundary updates
    /// report no change in O(1) without probing `heap` and `counts`.
    cached: Option<u64>,
    most: bool,
}

impl Extreme {
    fn new(most: bool) -> Self {
        Self {
            counts: HashMap::with_hasher(Hashing::Fold),
            heap: std::collections::BinaryHeap::new(),
            cached: None,
            most,
        }
    }

    /// `at` as a key of the (greatest-first) heap.
    fn key(&self, at: u64) -> u64 {
        if self.most { at } else { u64::MAX - at }
    }

    fn beats(&self, candidate: u64, current: u64) -> bool {
        if self.most {
            candidate > current
        } else {
            candidate < current
        }
    }

    /// One more (`add`) or one fewer of `at`. Returns whether the extreme
    /// address changed.
    fn tally(&mut self, at: u64, add: bool) -> bool {
        if add {
            let n = self.counts.entry(at).or_insert(0);
            *n += 1;
            if *n == 1 {
                let key = self.key(at);
                self.heap.push(key);
                // Those gone, taken out at once when they outnumber the rest.
                if self.heap.len() > 2 * self.counts.len() + 64 {
                    let keys: Vec<u64> = self.counts.keys().map(|&a| self.key(a)).collect();
                    self.heap = keys.into();
                }
                if self.cached.is_none_or(|cur| self.beats(at, cur)) {
                    self.cached = Some(at);
                    return true;
                }
            }
            false
        } else if let Some(n) = self.counts.get_mut(&at) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                self.counts.remove(&at);
                if self.cached == Some(at) {
                    self.cached = None;
                    self.recompute_first();
                    return true;
                }
            }
            false
        } else {
            false
        }
    }

    fn recompute_first(&mut self) -> Option<u64> {
        while let Some(&key) = self.heap.peek() {
            let at = self.key(key);
            if self.counts.contains_key(&at) {
                self.cached = Some(at);
                return Some(at);
            }
            self.heap.pop();
        }
        self.cached = None;
        None
    }

    /// The least (greatest) address counted.
    fn first(&mut self) -> Option<u64> {
        if self.cached.is_some() {
            self.cached
        } else {
            self.recompute_first()
        }
    }
}

/// Active range contributions and lazily coalesced disjoint sub-intervals for
/// one `(Shadow, uav)` pair.
struct CopySpans {
    shadow: Arc<Shadow>,
    uav: bool,
    bit: Option<u32>,
    /// Whether `starts`/`ends`/`chunks`/`large` are maintained incrementally.
    ///
    /// Zero-copy aliased read-only shadows (`shadow.is_aliased() && !uav`)
    /// never copy their own bytes on [`refresh`]: when `!shadow.has_widened()`,
    /// `refresh` skips them entirely; when `shadow.has_widened()`, `refresh`
    /// only needs to emit `shadow.widened_ranges()` (the live widened SRVs
    /// backed by the aliased memory). Skipping per-page B-trees and min/max
    /// heaps for these multi-gigabyte aliased buffers keeps every slot
    /// transition O(1) (a bit flip in `slots`) and avoids recomputing thousands
    /// of 64 KiB page buckets during heap scans.
    track_spans: bool,
    /// Exact ref-counted range starts/ends so global `(min, max)` stays
    /// byte-exact in O(log R) without iterating all ranges, and removing a
    /// boundary range tightens the outer span even within a single 64 KiB page.
    starts: Extreme,
    ends: Extreme,
    /// Per-64 KiB page refcounts and tightest observed sub-page bounds for
    /// ranges spanning `<= MAX_SMALL_CHUNKS` pages. Keys are `addr >> 16`, so
    /// iterating `values()` yields intervals strictly ascending by `min_lo`.
    chunks: BTreeMap<u64, PageBucket>,
    /// Exact ref-counted ranges spanning `> MAX_SMALL_CHUNKS` pages (>512 KiB).
    large: BTreeMap<(u64, u64), u32>,
    /// Active ranges, including any zero-length ranges, so emptiness is
    /// O(1): of unordered views each distinct range once (from
    /// `Inner::ranges` `was == 0 <-> now == 0`), of the others each slot's
    /// ([`Inner::count`]).
    active_ranges: u32,
    /// Heap slot indices currently referencing this `(shadow, uav)` in
    /// `Inner::slots`, so evicting a dead copy touches only its `k` slots
    /// instead of scanning the entire heap. A bit a slot ([`SlotBits`]): an
    /// entry and a release of one is a heap sync's every slot made again or
    /// null.
    slots: SlotBits,
    /// Coalesced disjoint `[from, to)` sub-intervals (recomputed lazily when `dirty`).
    spans: Vec<(u64, u64)>,
    /// Bytes excluded as holes relative to this copy's single `(min, max)` envelope.
    #[cfg_attr(not(any(feature = "diagnostics", test)), allow(dead_code))]
    hole_bytes: u64,
    dirty: bool,
}

impl CopySpans {
    fn new(shadow: Arc<Shadow>, uav: bool, track_spans: bool) -> Self {
        let bit = shadow.dirty_bit();
        Self {
            shadow,
            uav,
            bit,
            track_spans,
            starts: Extreme::new(false),
            ends: Extreme::new(true),
            chunks: BTreeMap::new(),
            large: BTreeMap::new(),
            active_ranges: 0,
            slots: SlotBits::default(),
            spans: Vec::new(),
            hole_bytes: 0,
            dirty: true,
        }
    }

    fn covers(&self, from: u64, to: u64) -> bool {
        self.spans.iter().any(|&(a, b)| a <= from && to <= b)
    }

    /// Computes coalesced spans and hole bytes for an untracked-spans entry
    /// without permanently enabling incremental tracking (tests and
    /// diagnostics).
    #[cfg(any(test, feature = "diagnostics"))]
    fn snapshot_spans(
        &self,
        slots: &crate::slot_table::SlotTable<Seen>,
        disjoint_spans: bool,
    ) -> (Vec<(u64, u64)>, u64) {
        let mut temp = CopySpans::new(self.shadow.clone(), self.uav, true);
        let copy_ptr = Arc::as_ptr(&self.shadow) as usize;
        for index in self.slots.iter() {
            if let Some(Seen::Buffer(shadow, address, len, uav)) = slots.get(&index)
                && Arc::as_ptr(shadow) as usize == copy_ptr
                && *uav == self.uav
            {
                temp.add_range(*address, address + len, disjoint_spans);
            }
        }
        temp.recompute(disjoint_spans);
        (temp.spans, temp.hole_bytes)
    }

    /// Records a newly active distinct range `[from, to)`. Returns `true` only
    /// if the coalesced refresh spans can change (keeping interior edits within
    /// existing spans/buckets generation-neutral per #613).
    fn add_range(&mut self, from: u64, to: u64, disjoint_spans: bool) -> bool {
        let was_empty = self.active_ranges == 0;
        if !self.track_spans {
            self.active_ranges += 1;
            if was_empty {
                self.dirty = true;
            }
            return was_empty;
        }
        self.active_ranges += 1;
        let outer_changed = self.starts.tally(from, true) | self.ends.tally(to, true);
        if from >= to {
            if was_empty {
                self.dirty = true;
            }
            return was_empty;
        }
        let p0 = from >> CHUNK_SHIFT;
        let p1 = (to - 1) >> CHUNK_SHIFT;
        let span_grew = if p1 - p0 < MAX_SMALL_CHUNKS {
            let mut grew = false;
            for p in p0..=p1 {
                let page_lo = p << CHUNK_SHIFT;
                let page_hi = (p + 1) << CHUNK_SHIFT;
                let lo = from.max(page_lo);
                let hi = to.min(page_hi);
                match self.chunks.get_mut(&p) {
                    Some(b) => {
                        b.count += 1;
                        if lo < b.min_lo {
                            b.min_lo = lo;
                            grew = true;
                        }
                        if hi > b.max_hi {
                            b.max_hi = hi;
                            grew = true;
                        }
                    }
                    None => {
                        self.chunks.insert(
                            p,
                            PageBucket {
                                count: 1,
                                min_lo: lo,
                                max_hi: hi,
                            },
                        );
                        grew = true;
                    }
                }
            }
            grew
        } else {
            let cnt = self.large.entry((from, to)).or_insert(0);
            let inserted = *cnt == 0;
            *cnt += 1;
            inserted
        };
        let changed = if !disjoint_spans {
            was_empty || outer_changed
        } else {
            // Page bounds never tighten while a range reaches the page, but
            // spans are clamped to the copy's first start and last end, so a
            // range can sit inside the page bounds ("nothing grew") yet outside
            // every span. Re-make the spans whenever none holds the new range.
            was_empty || (span_grew && self.dirty) || !self.covers(from, to)
        };
        if changed {
            self.dirty = true;
        }
        changed
    }

    /// Removes a distinct range `[from, to)` whose refcount hit zero. Returns
    /// `(remove_copy, spans_changed)` so interior edits within occupied page
    /// buckets keep `hull_generation` steady (#613).
    fn remove_range(&mut self, from: u64, to: u64, disjoint_spans: bool) -> (bool, bool) {
        self.active_ranges = self.active_ranges.saturating_sub(1);
        let empty = self.active_ranges == 0;
        if !self.track_spans {
            if empty {
                self.dirty = true;
            }
            return (empty, empty);
        }
        let outer_changed = self.starts.tally(from, false) | self.ends.tally(to, false);
        let mut bucket_changed = false;
        if from < to {
            let p0 = from >> CHUNK_SHIFT;
            let p1 = (to - 1) >> CHUNK_SHIFT;
            if p1 - p0 < MAX_SMALL_CHUNKS {
                for p in p0..=p1 {
                    let remove_page = if let Some(b) = self.chunks.get_mut(&p) {
                        b.count = b.count.saturating_sub(1);
                        b.count == 0
                    } else {
                        false
                    };
                    if remove_page {
                        self.chunks.remove(&p);
                        bucket_changed = true;
                    }
                }
            } else if let Some(cnt) = self.large.get_mut(&(from, to)) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    self.large.remove(&(from, to));
                    bucket_changed = true;
                }
            }
        }
        let changed = if !disjoint_spans {
            empty || outer_changed
        } else {
            empty || outer_changed || bucket_changed
        };
        if changed {
            self.dirty = true;
        }
        (empty, changed)
    }

    fn recompute(&mut self, disjoint_spans: bool) {
        let Some((min_lo, max_hi)) = self.starts.first().zip(self.ends.first()) else {
            self.spans.clear();
            self.hole_bytes = 0;
            self.dirty = false;
            return;
        };
        if !disjoint_spans {
            self.spans.clear();
            if min_lo < max_hi {
                self.spans.push((min_lo, max_hi));
            }
            self.hole_bytes = 0;
            self.dirty = false;
            return;
        }
        let merged = MergeIntervals {
            a: self
                .chunks
                .values()
                .map(|b| (b.min_lo.max(min_lo), b.max_hi.min(max_hi)))
                .filter(|&(a, b)| a < b)
                .peekable(),
            b: self.large.keys().copied().peekable(),
        };
        self.spans = crate::ranges::coalesce_intervals(
            merged,
            crate::ranges::MERGE_GAP_BYTES,
            crate::ranges::MAX_INTERVALS_PER_COPY,
        );
        let covered: u64 = self.spans.iter().map(|&(a, b)| b - a).sum();
        let envelope = match (self.spans.first(), self.spans.last()) {
            (Some(&(lo, _)), Some(&(_, hi))) => hi.saturating_sub(lo),
            _ => 0,
        };
        self.hole_bytes = envelope.saturating_sub(covered);
        self.dirty = false;
    }
}

/// One non-empty 64-tracker word of `watch::DIRTY` referenced by `Inner::hulls`,
/// holding the bitmask of active tracker bits and the sorted `(bit_offset, hull_idx)`
/// entries indexing directly into `Inner::hulls`.
struct ActiveWord {
    word: u32,
    mask: u64,
    entries: Vec<(u8, u32)>,
}

impl ActiveWord {
    fn start(&self, off: u8) -> usize {
        self.entries.partition_point(|&(o, _)| o < off)
    }

    fn insert(&mut self, off: u8, hull_idx: u32) {
        self.mask |= 1u64 << off;
        let pos = self.start(off);
        self.entries.insert(pos, (off, hull_idx));
    }

    fn remove(&mut self, off: u8, hull_idx: u32) {
        let start = self.start(off);
        let Some(rel) = self.entries[start..]
            .iter()
            .take_while(|&&(o, _)| o == off)
            .position(|&(_, idx)| idx == hull_idx)
        else {
            return;
        };
        self.entries.remove(start + rel);
        if !self.entries.get(start).is_some_and(|&(o, _)| o == off) {
            self.mask &= !(1u64 << off);
        }
    }

    fn rename(&mut self, off: u8, old_idx: u32, new_idx: u32) {
        let start = self.start(off);
        for entry in &mut self.entries[start..] {
            if entry.0 != off {
                break;
            }
            if entry.1 == old_idx {
                entry.1 = new_idx;
                break;
            }
        }
    }

    fn entries_at(&self, off: u8) -> &[(u8, u32)] {
        let start = self.start(off);
        let len = self.entries[start..]
            .iter()
            .take_while(|&&(o, _)| o == off)
            .count();
        &self.entries[start..start + len]
    }
}

struct Inner {
    /// What each slot views, by slot index (pages of neighbouring slots: a
    /// sync updates them side by side, see [`crate::slot_table`]).
    slots: crate::slot_table::SlotTable<Seen>,
    /// The distinct ranges unordered views reach, each with how many slots
    /// view it ([`Inner::count`]; [`widened_writes_into`] lists them).
    ranges: RangesMap<Range, (u32, Arc<Shadow>)>,
    /// Per title texture, the slots viewing it: an entry names its slots, so
    /// releasing the texture ([`Inner::forget`]) does not search the heap.
    textures: HashMap<usize, SlotSet, Hashing>,
    /// Per `(copy, uav)` disjoint refresh sub-intervals (`CopySpans`), kept
    /// incrementally and coalesced lazily only when read. Stored densely so
    /// `refresh` indexes directly without hashing.
    hulls: Vec<CopySpans>,
    /// Maps `(copy_ptr, uav)` to its dense index in `hulls`.
    hull_pos: HashMap<(usize, bool), u32, Hashing>,
    /// Sorted by `word`; lets `refresh` test 64 copies per atomic word load
    /// and index `hulls` directly with zero hash lookups.
    active_words: Vec<ActiveWord>,
    /// Indices into `hulls` whose `Shadow` has no `watch::DIRTY` bit
    /// (`bit == None`: untracked buffers and zero-copy aliased/tiled shadows).
    untracked_hulls: Vec<u32>,
    /// Secondary index of active UAV ranges only (`TARPON_CENSUS_FAST=1`).
    unordered: Option<UnorderedIndex<Shadow>>,
    /// Whether >256 KiB gaps stay split (`TARPON_DISJOINT_SPANS`).
    disjoint_spans: bool,
    /// `textures`, flat, with what each submission's walk found of them
    /// (`TARPON_HEAP_WALK_CACHE=1`, [`Walk`]).
    walk: Option<Walk>,
    /// With `TARPON_SLOT_GROUP=check` only (`crate::slot_group`): per slot,
    /// its changes by who made them: the title's views ([`Viewed::set`] from
    /// `HostHeap::mirror`), the host's ([`Viewed::set_by_host`]: `make_null`,
    /// `evict`), and releases ([`Inner::forget`], [`Inner::forget_copy`]).
    /// Read under this lock, so a slot rewritten between two reads is told
    /// exactly from an error.
    slot_writes: Option<HashMap<u32, [u64; 3], Hashing>>,
}

/// Whether the heaps keep their textures' walk between submissions
/// (`TARPON_HEAP_WALK_CACHE=1`; off).
fn walk_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_HEAP_WALK_CACHE"))
}

/// The textures a heap views, for [`uploads`] to walk at each submission
/// without the work of finding each again (`TARPON_HEAP_WALK_CACHE=1`).
///
/// Without it, every submission (13-23 a frame) took, for every texture a
/// heap views, its resource's host lock and its staging's lock, two `Arc`s
/// and two set inserts, to find that almost all of them had not changed:
/// 9.4 ms of `heap texture uploads` a frame in a cell of the prologue with
/// 0.7 MB of textures changed (#505), 27.8 ms on an M5 Max (#417). Here a
/// texture whose tracker says clean costs two atomic loads, and the rest
/// is done only for those that may have changed.
///
/// It holds no texture: weak references, since a host texture still held
/// is found again for its memory (`resource::shared_texture`) and would
/// keep its heap space after eviction.
struct Walk {
    entries: Vec<Walked>,
    /// Each texture's place in `entries`.
    at: HashMap<usize, u32, Hashing>,
    /// [`crate::resource::GIVE_UPS`] when the entries were last looked at:
    /// once it moves, an entry's tracker may be gone and its bit taken by
    /// another tracker, so each is checked again.
    give_ups: u64,
}

impl Default for Walk {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            at: HashMap::with_hasher(Hashing::Fold),
            give_ups: 0,
        }
    }
}

/// A texture of a [`Walk`], and what the walk found of it: its host
/// texture, its staging, its clean marks
/// ([`crate::texture::Staging::clean_marks`]), and its title memory range
/// (`Staging::memory_range`, cached so [`Walk::collect_checked`] can verify
/// clean entries without upgrading weak references).
struct Walked {
    resource: usize,
    copy: Option<std::sync::Weak<crate::resource::HostTexture>>,
    staging: Option<std::sync::Weak<crate::texture::Staging>>,
    clean: Option<(u32, Arc<AtomicBool>)>,
    range: Option<(usize, usize)>,
}

impl Walked {
    /// Its host texture went: found again when next asked.
    fn forget_made(&mut self) {
        (self.copy, self.staging, self.clean, self.range) = (None, None, None, None);
    }
}

impl Walk {
    fn add(&mut self, resource: usize) {
        if let std::collections::hash_map::Entry::Vacant(v) = self.at.entry(resource) {
            v.insert(self.entries.len() as u32);
            self.entries.push(Walked {
                resource,
                copy: None,
                staging: None,
                clean: None,
                range: None,
            });
        }
    }

    fn remove(&mut self, resource: usize) {
        if let Some(i) = self.at.remove(&resource) {
            let i = i as usize;
            self.entries.swap_remove(i);
            if let Some(moved) = self.entries.get(i) {
                self.at.insert(moved.resource, i as u32);
            }
        }
    }

    /// Adds to `work` the textures [`uploads`] brings up whose memory may
    /// have changed, as the walk without the cache does (it adds the
    /// others too, which `crate::texture::refresh_all` then passes by).
    /// Called under the heap's lock, as that walk: a released texture
    /// leaves the heap ([`Inner::forget`]) before its resource goes.
    fn collect(
        &mut self,
        staged: &mut PtrSet<*const crate::texture::Staging>,
        work: &mut Vec<(
            Arc<crate::texture::Staging>,
            Arc<crate::resource::HostTexture>,
        )>,
    ) {
        let give_ups = crate::resource::GIVE_UPS.load(Acquire);
        if give_ups != self.give_ups {
            self.give_ups = give_ups;
            for e in &mut self.entries {
                if e.copy
                    .as_ref()
                    .is_some_and(|w| w.upgrade().is_none_or(|t| t.is_given_up()))
                {
                    e.forget_made();
                }
            }
        }
        for e in &mut self.entries {
            // Not changed since detiled: nothing to bring up.
            if let Some((bit, force)) = &e.clean
                && crate::watch::clean_bit(Some(*bit))
                && !force.load(Acquire)
            {
                continue;
            }
            let texture = match e.copy.as_ref().and_then(std::sync::Weak::upgrade) {
                Some(t) if !t.is_given_up() => t,
                _ => {
                    e.forget_made();
                    // Not made (given up, or never read): nothing to bring up.
                    let Some(t) = crate::resource::made_copy(e.resource as This) else {
                        continue;
                    };
                    e.copy = Some(Arc::downgrade(&t));
                    t
                }
            };
            // As the walk without the cache: only what shaders read lately,
            // and not what a host copy wrote.
            if !texture.used_recently() || texture.host_written.load(Relaxed) {
                continue;
            }
            let staging = match e.staging.as_ref().and_then(std::sync::Weak::upgrade) {
                Some(s) => s,
                None => {
                    let made = crate::texture::staging(e.resource as This, &texture.texture);
                    let Some(s) = made else {
                        continue;
                    };
                    e.staging = Some(Arc::downgrade(&s));
                    e.clean = s.clean_marks();
                    e.range = Some(s.memory_range());
                    s
                }
            };
            if staging.maybe_changed() && staged.insert(Arc::as_ptr(&staging)) {
                work.push((staging, texture));
            }
        }
    }

    /// Like [`Self::collect`], but checks every active texture source's title
    /// memory range against `conflicts` — including textures whose clean
    /// tracker currently says clean, because an in-flight submission's
    /// copy-back can dirty them when it lands.
    fn collect_checked(
        &mut self,
        checked: &mut PtrSet<*const crate::texture::Staging>,
        staged: &mut PtrSet<*const crate::texture::Staging>,
        work: &mut Vec<(
            Arc<crate::texture::Staging>,
            Arc<crate::resource::HostTexture>,
        )>,
        conflicts: &mut impl FnMut(usize, usize) -> bool,
        mut late: Option<&mut Vec<UploadItem>>,
    ) -> Result<(), ()> {
        let give_ups = crate::resource::GIVE_UPS.load(Acquire);
        if give_ups != self.give_ups {
            self.give_ups = give_ups;
            for e in &mut self.entries {
                if e.copy
                    .as_ref()
                    .is_some_and(|w| w.upgrade().is_none_or(|t| t.is_given_up()))
                {
                    e.forget_made();
                }
            }
        }
        for e in &mut self.entries {
            // Fast path for warm, currently-clean entries: verify their cached
            // title range with zero Weak::upgrade / Arc refcount traffic when
            // disjoint from the in-flight writes.
            if let (Some((bit, force)), Some((address, len))) = (&e.clean, e.range)
                && crate::watch::clean_bit(Some(*bit))
                && !force.load(Acquire)
            {
                if !conflicts(address, len) {
                    continue;
                }
                if let Some(t) = e.copy.as_ref().and_then(std::sync::Weak::upgrade)
                    && !t.is_given_up()
                {
                    if t.used_recently() && !t.host_written.load(Relaxed) {
                        // Queued for the landing (`late`): found below,
                        // where its staging is at hand.
                        if late.is_none() {
                            return Err(());
                        }
                    } else {
                        continue;
                    }
                } else {
                    e.forget_made();
                }
            }
            let texture = match e.copy.as_ref().and_then(std::sync::Weak::upgrade) {
                Some(t) if !t.is_given_up() => t,
                _ => {
                    e.forget_made();
                    let Some(t) = crate::resource::made_copy(e.resource as This) else {
                        continue;
                    };
                    e.copy = Some(Arc::downgrade(&t));
                    t
                }
            };
            if !texture.used_recently() || texture.host_written.load(Relaxed) {
                continue;
            }
            let staging = match e.staging.as_ref().and_then(std::sync::Weak::upgrade) {
                Some(s) => s,
                None => {
                    let Some(s) = crate::texture::staging(e.resource as This, &texture.texture)
                    else {
                        continue;
                    };
                    e.staging = Some(Arc::downgrade(&s));
                    e.clean = s.clean_marks();
                    e.range = Some(s.memory_range());
                    s
                }
            };
            let ptr = Arc::as_ptr(&staging);
            if checked.insert(ptr) {
                let (address, len) = staging.memory_range();
                if conflicts(address, len) {
                    let Some(late) = late.as_deref_mut() else {
                        return Err(());
                    };
                    // Staged by the landing of the flight it meets, not now.
                    staged.insert(ptr);
                    late.push((staging, texture));
                    continue;
                }
            }
            let is_clean = e.clean.as_ref().is_some_and(|(bit, force)| {
                crate::watch::clean_bit(Some(*bit)) && !force.load(Acquire)
            });
            if !is_clean && staging.maybe_changed() && staged.insert(ptr) {
                work.push((staging, texture));
            }
        }
        Ok(())
    }
}

impl Default for Inner {
    fn default() -> Self {
        Self::new(false, false, crate::ranges::disjoint_spans_enabled())
    }
}

impl Inner {
    fn new(fast: bool, quick_maps: bool, disjoint_spans: bool) -> Self {
        Inner {
            slots: crate::slot_table::SlotTable::new(quick_maps),
            ranges: RangesMap::new(quick_maps),
            textures: HashMap::with_hasher(Hashing::Fold),
            hulls: Vec::new(),
            hull_pos: HashMap::with_hasher(Hashing::new(quick_maps)),
            active_words: Vec::new(),
            untracked_hulls: Vec::new(),
            unordered: fast.then(UnorderedIndex::new),
            disjoint_spans,
            walk: walk_cache_on().then(Walk::default),
            slot_writes: crate::slot_group::check()
                .then(|| HashMap::with_hasher(Hashing::new(quick_maps))),
        }
    }
}

/// Single-entry cache of `(copy_ptr, uav) -> hull_idx` kept on the stack for
/// the duration of one `Viewed::set_batch_resolved` or `clear_batch` call
/// under `Inner`'s lock. Invalidated whenever `hulls.swap_remove` runs.
#[derive(Default)]
struct HullCache(Option<((usize, bool), u32)>);

impl HullCache {
    #[inline]
    fn get(&self, key: (usize, bool)) -> Option<u32> {
        self.0.and_then(|(k, idx)| (k == key).then_some(idx))
    }

    #[inline]
    fn set(&mut self, key: (usize, bool), idx: u32) {
        self.0 = Some((key, idx));
    }

    #[inline]
    fn clear(&mut self) {
        self.0 = None;
    }
}

impl Inner {
    /// Slot `index` changed, by `who` ([`Inner::slot_writes`]).
    fn wrote(&mut self, index: u32, who: usize) {
        if let Some(writes) = &mut self.slot_writes {
            writes.entry(index).or_default()[who] += 1;
        }
    }

    /// Slot `index`'s changes so far ([`Inner::slot_writes`]).
    fn writes(&self, index: u32) -> [u64; 3] {
        self.slot_writes
            .as_ref()
            .and_then(|w| w.get(&index).copied())
            .unwrap_or_default()
    }

    /// Applies one slot transition (clear or set), updating same-shadow
    /// read-only buffer entries in place when possible to avoid `SlotTable`
    /// remove/insert, `Arc` refcount traffic, and bitset/span churn.
    fn apply_slot(
        &mut self,
        index: u32,
        entry: Option<Cow<'_, Seen>>,
        who: Option<usize>,
    ) -> (bool, bool) {
        let mut cache = HullCache::default();
        self.apply_slot_cached(index, entry, who, &mut cache)
    }

    fn apply_slot_cached(
        &mut self,
        index: u32,
        entry: Option<Cow<'_, Seen>>,
        who: Option<usize>,
        hull_cache: &mut HullCache,
    ) -> (bool, bool) {
        let Some(entry) = entry else {
            let Some(old) = self.slots.remove(&index) else {
                return (false, false);
            };
            if let Some(who) = who {
                self.wrote(index, who);
            }
            return self.count_cached(Some(index), &old, false, hull_cache);
        };
        let disjoint = self.disjoint_spans;
        enum FastPath {
            Unchanged,
            SameNonBuffer,
            SameBufferInPlace {
                copy_ptr: usize,
                prev_from: u64,
                prev_to: u64,
                new_from: u64,
                new_to: u64,
            },
            Replaced {
                old: Option<Seen>,
            },
            ReplaceOwned {
                old: Option<Seen>,
                new_entry: Seen,
            },
        }
        let borrowed = match &entry {
            Cow::Borrowed(seen) => Some(*seen),
            Cow::Owned(_) => None,
        };
        let fast = self
            .slots
            .update(index, |slot| match (slot.as_mut(), entry.as_ref()) {
                (
                    Some(Seen::Buffer(old_s, old_a, old_l, old_u)),
                    Seen::Buffer(new_s, new_a, new_l, new_u),
                ) if Arc::ptr_eq(old_s, new_s) && old_u == new_u => {
                    if old_a == new_a && old_l == new_l {
                        FastPath::Unchanged
                    } else if !*old_u {
                        let prev_from = *old_a;
                        let prev_to = *old_a + *old_l;
                        *old_a = *new_a;
                        *old_l = *new_l;
                        FastPath::SameBufferInPlace {
                            copy_ptr: Arc::as_ptr(new_s) as usize,
                            prev_from,
                            prev_to,
                            new_from: *new_a,
                            new_to: *new_a + *new_l,
                        }
                    } else {
                        match entry {
                            Cow::Borrowed(new_ref) => FastPath::Replaced {
                                old: slot.replace(new_ref.clone()),
                            },
                            Cow::Owned(new_entry) => FastPath::ReplaceOwned {
                                old: slot.take(),
                                new_entry,
                            },
                        }
                    }
                }
                (Some(Seen::Texture(old_r)), Seen::Texture(new_r)) if old_r == new_r => {
                    FastPath::SameNonBuffer
                }
                (Some(Seen::Left(old_k)), Seen::Left(new_k)) if old_k == new_k => {
                    FastPath::SameNonBuffer
                }
                _ => match entry {
                    Cow::Borrowed(new_ref) => FastPath::Replaced {
                        old: slot.replace(new_ref.clone()),
                    },
                    Cow::Owned(new_entry) => FastPath::ReplaceOwned {
                        old: slot.take(),
                        new_entry,
                    },
                },
            });
        match fast {
            FastPath::Unchanged => (false, false),
            FastPath::SameNonBuffer => {
                if let Some(who) = who {
                    self.wrote(index, who);
                }
                (false, false)
            }
            FastPath::SameBufferInPlace {
                copy_ptr,
                prev_from,
                prev_to,
                new_from,
                new_to,
            } => {
                if let Some(who) = who {
                    self.wrote(index, who);
                }
                let mut hulls_changed = false;
                let hull_key = (copy_ptr, false);
                let hull_idx = hull_cache.get(hull_key).or_else(|| {
                    let &idx = self.hull_pos.get(&hull_key)?;
                    hull_cache.set(hull_key, idx);
                    Some(idx)
                });
                if let Some(hull_idx) = hull_idx {
                    let hull = &mut self.hulls[hull_idx as usize];
                    if hull.track_spans {
                        hulls_changed |= hull.remove_range(prev_from, prev_to, disjoint).1;
                        hulls_changed |= hull.add_range(new_from, new_to, disjoint);
                    }
                }
                (false, hulls_changed)
            }
            FastPath::Replaced { old } => {
                if let Some(who) = who {
                    self.wrote(index, who);
                }
                let (mut unordered_changed, mut hulls_changed) = (false, false);
                if let Some(old) = old {
                    let (u, h) = self.count_cached(Some(index), &old, false, hull_cache);
                    unordered_changed |= u;
                    hulls_changed |= h;
                }
                let new_ref = borrowed.expect("Replaced only returned for borrowed entries");
                let (u, h) = self.count_cached(Some(index), new_ref, true, hull_cache);
                unordered_changed |= u;
                hulls_changed |= h;
                (unordered_changed, hulls_changed)
            }
            FastPath::ReplaceOwned { old, new_entry } => {
                if let Some(who) = who {
                    self.wrote(index, who);
                }
                let (mut unordered_changed, mut hulls_changed) = (false, false);
                if let Some(old) = old {
                    let (u, h) = self.count_cached(Some(index), &old, false, hull_cache);
                    unordered_changed |= u;
                    hulls_changed |= h;
                }
                let (u, h) = self.count_cached(Some(index), &new_entry, true, hull_cache);
                unordered_changed |= u;
                hulls_changed |= h;
                self.slots.insert(index, new_entry);
                (unordered_changed, hulls_changed)
            }
        }
    }
}

impl Inner {
    fn insert_hull_index(&mut self, hull_idx: u32, bit: Option<u32>) {
        match bit {
            Some(bit) => {
                let word = bit / 64;
                let off = (bit % 64) as u8;
                match self.active_words.binary_search_by_key(&word, |w| w.word) {
                    Ok(i) => self.active_words[i].insert(off, hull_idx),
                    Err(i) => {
                        self.active_words.insert(
                            i,
                            ActiveWord {
                                word,
                                mask: 1u64 << off,
                                entries: vec![(off, hull_idx)],
                            },
                        );
                    }
                }
            }
            None => self.untracked_hulls.push(hull_idx),
        }
    }

    fn remove_hull_index(&mut self, hull_idx: u32, bit: Option<u32>) {
        match bit {
            Some(bit) => {
                let word = bit / 64;
                let off = (bit % 64) as u8;
                if let Ok(i) = self.active_words.binary_search_by_key(&word, |w| w.word) {
                    let aw = &mut self.active_words[i];
                    aw.remove(off, hull_idx);
                    if aw.entries.is_empty() {
                        self.active_words.remove(i);
                    }
                }
            }
            None => {
                if let Some(pos) = self.untracked_hulls.iter().position(|&idx| idx == hull_idx) {
                    self.untracked_hulls.swap_remove(pos);
                }
            }
        }
    }

    fn move_hull_index(&mut self, bit: Option<u32>, old_idx: u32, new_idx: u32) {
        match bit {
            Some(bit) => {
                let word = bit / 64;
                let off = (bit % 64) as u8;
                if let Ok(i) = self.active_words.binary_search_by_key(&word, |w| w.word) {
                    self.active_words[i].rename(off, old_idx, new_idx);
                }
            }
            None => {
                if let Some(slot) = self
                    .untracked_hulls
                    .iter_mut()
                    .find(|&&mut idx| idx == old_idx)
                {
                    *slot = new_idx;
                }
            }
        }
    }

    /// Updates range, hull, texture, and (when enabled) UAV-index counts for
    /// one slot transition. Returns `(unordered_changed, hulls_changed)`.
    fn count(&mut self, slot: Option<u32>, seen: &Seen, add: bool) -> (bool, bool) {
        let mut cache = HullCache::default();
        self.count_cached(slot, seen, add, &mut cache)
    }

    fn count_cached(
        &mut self,
        slot: Option<u32>,
        seen: &Seen,
        add: bool,
        hull_cache: &mut HullCache,
    ) -> (bool, bool) {
        let step = |n: &mut u32| {
            if add {
                *n += 1
            } else {
                *n = n.saturating_sub(1)
            }
        };
        let mut unordered_changed = false;
        let mut hulls_changed = false;
        match seen {
            Seen::Buffer(shadow, address, len, uav) => {
                let key = (Arc::as_ptr(shadow) as usize, *address, address + len, *uav);
                // Only unordered views' ranges are counted apart
                // (`Inner::ranges`): the others' each slot enters and leaves
                // its copy's spans itself, which come out the same (their
                // starts, ends and pages are counted, not told apart), without
                // a lookup in a table of every range the heap's slots view.
                let (was, now) = if key.3 {
                    let e = self.ranges.entry_or(key, || (0, shadow.clone()));
                    let was = e.0;
                    step(&mut e.0);
                    let now = e.0;
                    if now == 0 {
                        self.ranges.remove(&key);
                    }
                    (was, now)
                } else if add {
                    (0, 1)
                } else {
                    (1, 0)
                };
                if (was == 0) != (now == 0)
                    && key.3
                    && let Some(unordered) = &mut self.unordered
                {
                    if now > 0 {
                        unordered.insert(key, shadow);
                    } else {
                        unordered.remove(&key);
                    }
                    unordered_changed = true;
                }
                let hull_key = (key.0, key.3);
                let disjoint = self.disjoint_spans;
                if add {
                    let idx = match hull_cache.get(hull_key) {
                        Some(idx) => idx,
                        None => {
                            let idx = match self.hull_pos.get(&hull_key) {
                                Some(&idx) => idx,
                                None => {
                                    let track_spans =
                                        !(slot.is_some() && shadow.is_aliased() && !key.3);
                                    let entry = CopySpans::new(shadow.clone(), key.3, track_spans);
                                    let bit = entry.bit;
                                    let idx = self.hulls.len() as u32;
                                    self.hulls.push(entry);
                                    self.hull_pos.insert(hull_key, idx);
                                    self.insert_hull_index(idx, bit);
                                    idx
                                }
                            };
                            hull_cache.set(hull_key, idx);
                            idx
                        }
                    };
                    let entry = &mut self.hulls[idx as usize];
                    if let Some(index) = slot {
                        entry.slots.insert(index);
                    }
                    if was == 0 && now > 0 {
                        hulls_changed |= entry.add_range(key.1, key.2, disjoint);
                    }
                } else {
                    let idx = match hull_cache.get(hull_key) {
                        Some(idx) => Some(idx),
                        None => self.hull_pos.get(&hull_key).copied().inspect(|&idx| {
                            hull_cache.set(hull_key, idx);
                        }),
                    };
                    if let Some(idx) = idx {
                        let mut remove_copy = false;
                        {
                            let entry = &mut self.hulls[idx as usize];
                            if let Some(index) = slot {
                                entry.slots.remove(index);
                            }
                            if was > 0 && now == 0 {
                                let (empty, changed) = entry.remove_range(key.1, key.2, disjoint);
                                remove_copy = empty;
                                hulls_changed |= changed;
                            }
                        }
                        if remove_copy {
                            hull_cache.clear();
                            self.hull_pos.remove(&hull_key);
                            let last_idx = (self.hulls.len() - 1) as u32;
                            let removed = self.hulls.swap_remove(idx as usize);
                            self.remove_hull_index(idx, removed.bit);
                            if idx != last_idx {
                                let moved = &self.hulls[idx as usize];
                                let moved_key = (Arc::as_ptr(&moved.shadow) as usize, moved.uav);
                                let moved_bit = moved.bit;
                                self.hull_pos.insert(moved_key, idx);
                                self.move_hull_index(moved_bit, last_idx, idx);
                            }
                        }
                    }
                }
            }
            Seen::Texture(r) => {
                if let Some(index) = slot {
                    if add {
                        let slots = self.textures.entry(*r).or_default();
                        let new = slots.is_empty();
                        slots.insert(index);
                        if new && let Some(walk) = &mut self.walk {
                            walk.add(*r);
                        }
                    } else if let std::collections::hash_map::Entry::Occupied(mut e) =
                        self.textures.entry(*r)
                    {
                        e.get_mut().remove(index);
                        if e.get().is_empty() {
                            e.remove();
                            if let Some(walk) = &mut self.walk {
                                walk.remove(*r);
                            }
                        }
                    }
                }
            }
            Seen::Left(_) => {}
        }
        (unordered_changed, hulls_changed)
    }

    /// Evicts all heap slots referencing `copy_ptr` in O(k) using
    /// `CopySpans::slots` without scanning `self.slots`.
    fn forget_copy(&mut self, copy_ptr: usize) -> (bool, bool) {
        let mut stale = Vec::new();
        for uav in [false, true] {
            if let Some(&idx) = self.hull_pos.get(&(copy_ptr, uav)) {
                stale.extend(self.hulls[idx as usize].slots.iter());
            }
        }
        if stale.is_empty() {
            return (false, false);
        }
        let (mut unordered_changed, mut hulls_changed) = (false, false);
        for slot in stale {
            if let Some(old) = self.slots.remove(&slot) {
                self.wrote(slot, 2);
                let (u, h) = self.count(Some(slot), &old, false);
                unordered_changed |= u;
                hulls_changed |= h;
            }
        }
        (unordered_changed, hulls_changed)
    }

    /// The title released the texture `resource`: the slots viewing it go.
    fn forget(&mut self, resource: usize) {
        if let Some(walk) = &mut self.walk {
            walk.remove(resource);
        }
        if let Some(slots) = self.textures.remove(&resource) {
            #[cfg(feature = "diagnostics")]
            {
                FORGOTTEN[0].fetch_add(1, Relaxed);
                FORGOTTEN[1].fetch_add(slots.len() as u64, Relaxed);
            }
            for index in slots.iter() {
                if self.slots.remove(&index).is_some() {
                    self.wrote(index, 2);
                }
            }
        }
    }
}

impl Viewed {
    /// Title slot `index` now holds `view` (none: no view), made on the
    /// host (`made`) or left without a host view.
    pub(crate) fn set(&self, index: u32, view: Option<&View>, made: bool) {
        self.set_from(index, view, made, 0);
    }

    /// [`Viewed::set`] by the host itself (`make_null`, `evict`), counted
    /// apart from the title's views (`Inner::slot_writes`).
    pub(crate) fn set_by_host(&self, index: u32, view: Option<&View>, made: bool) {
        self.set_from(index, view, made, 1);
    }

    fn set_from(&self, index: u32, view: Option<&View>, made: bool, who: usize) {
        let seen = view.and_then(|v| {
            if made {
                seen(v)
            } else {
                Some(Seen::Left(left_kind(v)))
            }
        });
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        // Counted only when the slot changes: an unchanged set must not
        // explain a difference `TARPON_SLOT_GROUP=check` finds.
        let (unordered_changed, hulls_changed) =
            inner.apply_slot(index, seen.map(Cow::Owned), Some(who));
        if hulls_changed {
            self.hull_generation.fetch_add(1, Release);
        }
        if unordered_changed && let Some(fast) = &self.fast {
            fast.invalidate();
        }
    }

    /// Batched [`Viewed::set`]: computes each unique view's entry outside the
    /// lock (deduplicating repeated view pointers) and applies all slot
    /// updates under one hold of `self.inner`.
    #[cfg(all(windows, test))]
    pub(crate) fn set_batch(&self, updates: &[(u32, Option<&View>, bool)]) {
        let converted: Vec<(u32, BatchUpdate<'_>)> = updates
            .iter()
            .map(|&(index, view, made)| match view {
                Some(v) => (index, BatchUpdate::View(v, made)),
                None => (index, BatchUpdate::Clear),
            })
            .collect();
        self.set_batch_resolved::<false>(&converted, &mut Vec::new());
    }

    /// Batched slot update accepting pre-resolved entries and view references.
    /// Resolves the latter once per unique view, then applies all transitions
    /// under one hold of `self.inner`.
    #[cfg(windows)]
    pub(crate) fn set_batch_resolved<const QUICK: bool>(
        &self,
        updates: &[(u32, BatchUpdate<'_>)],
        retry: &mut Vec<u32>,
    ) {
        if updates.is_empty() {
            return;
        }

        let resolved = if updates
            .iter()
            .any(|(_, update)| matches!(update, BatchUpdate::View(..)))
        {
            if self.quick_maps {
                resolve_views(updates, Hashing::Fold)
            } else {
                resolve_views(updates, std::hash::RandomState::new())
            }
        } else {
            Vec::new()
        };
        let mut views = resolved.iter();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut hull_cache = HullCache::default();
        let (mut unordered_changed, mut hulls_changed) = (false, false);
        for (index, update) in updates {
            let index = *index;
            // Unregister changes the epoch before acquiring this lock to evict
            // the old copy. Do not reinsert an entry after its eviction.
            if QUICK
                && let BatchUpdate::Quick(_, epoch) = update
                && *epoch != crate::shadow::lookup_epoch()
            {
                retry.push(index);
                continue;
            }
            let entry = match update {
                BatchUpdate::Clear => None,
                BatchUpdate::Quick(entry, _) => entry.as_ref().map(Cow::Borrowed),
                #[cfg(test)]
                BatchUpdate::TestResolved(entry) => entry.as_ref().map(Cow::Borrowed),
                BatchUpdate::View(..) => views
                    .next()
                    .expect("resolved view")
                    .as_ref()
                    .map(Cow::Borrowed),
            };
            // `TARPON_SLOT_GROUP=check`: a heap sync's change counts as the
            // host's, like `set_by_host` (`Inner::slot_writes`).
            let (u, h) = inner.apply_slot_cached(index, entry, Some(1), &mut hull_cache);
            unordered_changed |= u;
            hulls_changed |= h;
        }
        if hulls_changed {
            self.hull_generation.fetch_add(1, Release);
        }
        if unordered_changed && let Some(fast) = &self.fast {
            fast.invalidate();
        }
    }

    /// Removes any previous bindless tracking for `slots` without resolving
    /// views or allocating. Used when GPU heap translation takes over aliased
    /// constant buffer views that never need CPU-side shadow refreshes.
    #[cfg(windows)]
    pub(crate) fn clear_batch(&self, slots: &[u32]) {
        if slots.is_empty() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.slots.is_empty() {
            return;
        }
        let mut hull_cache = HullCache::default();
        let (mut unordered_changed, mut hulls_changed) = (false, false);
        for &index in slots {
            if let Some(old) = inner.slots.remove(&index) {
                inner.wrote(index, 1);
                let (u, h) = inner.count_cached(Some(index), &old, false, &mut hull_cache);
                unordered_changed |= u;
                hulls_changed |= h;
            }
        }
        if hulls_changed {
            self.hull_generation.fetch_add(1, Release);
        }
        if unordered_changed && let Some(fast) = &self.fast {
            fast.invalidate();
        }
    }

    /// Active buffer range `(copy_ptr, address, len, uav)` recorded for slot
    /// `index`, if it currently holds a buffer view (tests).
    #[cfg(test)]
    pub(crate) fn range_at(&self, index: u32) -> Option<Range> {
        match self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slots
            .get(&index)?
        {
            Seen::Buffer(shadow, address, len, uav) => {
                Some((Arc::as_ptr(shadow) as usize, *address, *len, *uav))
            }
            _ => None,
        }
    }

    /// A slot whose unordered view reaches `len` bytes of `shadow` at
    /// `address` (tests: no view or resource needed).
    #[cfg(test)]
    pub(crate) fn add_unordered(&self, shadow: &Arc<Shadow>, address: u64, len: u64) {
        let seen = Seen::Buffer(shadow.clone(), address, len, true);
        let (unordered_changed, hulls_changed) = self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .count(None, &seen, true);
        if hulls_changed {
            self.hull_generation.fetch_add(1, Release);
        }
        if unordered_changed && let Some(fast) = &self.fast {
            fast.invalidate();
        }
    }

    /// The buffer ranges views reach, coalesced per host copy and kind
    /// (shader resource, unordered access) with >256 KiB holes kept disjoint:
    /// copy, start, bytes, uav, dirty bit.
    #[cfg(test)]
    fn ranges(&self) -> Vec<Hull> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Inner {
            slots,
            hulls,
            disjoint_spans,
            ..
        } = &mut *inner;
        let disjoint = *disjoint_spans;
        let mut out = Vec::with_capacity(hulls.len());
        for entry in hulls.iter_mut() {
            if !entry.track_spans {
                let (spans, _) = entry.snapshot_spans(slots, disjoint);
                for (from, to) in spans {
                    out.push((entry.shadow.clone(), from, to - from, entry.uav, entry.bit));
                }
                continue;
            }
            if entry.dirty {
                entry.recompute(disjoint);
            }
            for &(from, to) in &entry.spans {
                out.push((entry.shadow.clone(), from, to - from, entry.uav, entry.bit));
            }
        }
        out
    }

    /// Snapshot of distinct title texture resources currently viewed by this
    /// heap, for the background heap worker.
    pub(crate) fn texture_resources(&self) -> Vec<usize> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .textures
            .keys()
            .copied()
            .collect()
    }

    /// Whether any title-written texture is currently viewed by this heap.
    pub(crate) fn has_textures(&self) -> bool {
        !self
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .textures
            .is_empty()
    }
}

/// Pre-resolves `view` for caching across batches (`TARPON_GPU_VIEWS`).
#[cfg(windows)]
pub(crate) fn resolve_view_entry(view: &View, made: bool) -> (Option<Seen>, u64) {
    let epoch = crate::shadow::lookup_epoch();
    let entry = if made {
        seen(view)
    } else {
        Some(Seen::Left(left_kind(view)))
    };
    (entry, epoch)
}

/// Prepare only the unresolved views, in update order. Clears and quick
/// entries need no storage between preparation and application.
fn resolve_views(
    updates: &[(u32, BatchUpdate<'_>)],
    hasher: impl std::hash::BuildHasher,
) -> Vec<Option<Seen>> {
    let mut cache = HashMap::with_hasher(hasher);
    updates
        .iter()
        .filter_map(|(_, update)| match update {
            BatchUpdate::View(v, made) => {
                let key = (std::ptr::from_ref(*v) as usize, *made);
                let entry = cache.entry(key).or_insert_with(|| {
                    if *made {
                        seen(v)
                    } else {
                        Some(Seen::Left(left_kind(v)))
                    }
                });
                Some(entry.clone())
            }
            _ => None,
        })
        .collect()
}

/// What a made view reads that title memory feeds.
pub(crate) fn seen(view: &View) -> Option<Seen> {
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    if let View::Shader(resource, _) = view
        && let Some(title_written) = made_title_written(*resource as This)
    {
        return title_written.then_some(Seen::Texture(*resource));
    }
    // The copy the host view reads.
    let (shadow, address, len) = match *view {
        View::Constant(address, size) => {
            let len = u64::from(size);
            (
                (len > 0)
                    .then(|| crate::shadow::find(address, len))
                    .flatten()?,
                address,
                len,
            )
        }
        _ => crate::descriptor::host::view_copy(view)?,
    };
    let uav = matches!(view, View::Unordered(..) | View::Placed(true, ..));
    if len == 0 {
        return None;
    }
    let len = len.min(shadow.left(address));
    Some(Seen::Buffer(shadow, address, len, uav))
}

/// Whether `resource`'s host texture, if made, takes its contents from
/// title memory ([`crate::resource::made_copy`], `title_written`). Asked
/// for every slot a draw makes: each thread keeps the answers while the
/// resource's host texture generation stands (`TARPON_LIST_FAST`), so the
/// resource's lock and a reference on its host texture are not taken each
/// time (it makes nothing either way).
fn made_title_written(resource: This) -> Option<bool> {
    type Seen = std::collections::HashMap<
        usize,
        (u64, Option<bool>),
        std::hash::BuildHasherDefault<crate::list_copies::PtrHasher>,
    >;
    thread_local! {
        static SEEN: std::cell::RefCell<Seen> = std::cell::RefCell::default();
    }
    if !crate::list_copies::on() {
        return crate::resource::made_copy(resource).map(|t| t.title_written());
    }
    let generation = crate::resource::host_gen(resource);
    if let Some(answer) = SEEN.with_borrow(|m| {
        m.get(&(resource as usize))
            .filter(|(g, _)| *g == generation)
            .map(|&(_, a)| a)
    }) {
        return answer;
    }
    let answer = crate::resource::made_copy(resource).map(|t| t.title_written());
    SEEN.with_borrow_mut(|m| {
        if m.len() >= 16384 {
            m.clear();
        }
        m.insert(resource as usize, (generation, answer));
    });
    answer
}

fn left_kind(view: &View) -> (usize, u64, u64) {
    match view {
        View::Placed(_, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            (
                2,
                address,
                crate::resource::placed_size(resource).unwrap_or(0),
            )
        }
        View::Unordered(..) | View::Placed(true, ..) => (1, 0, 0),
        View::Shader(..) | View::Placed(false, ..) | View::Constant(..) => (0, 0, 0),
        _ => (3, 0, 0),
    }
}

/// A set of addresses or resource keys hashed with
/// [`crate::list_copies::PtrHasher`]: [`uploads_for_slot`] makes three at each
/// submission and fills them with up to thousands of a heap's textures, where
/// the standard library's SipHash, and growing from empty, showed in a profile
/// of the submitting thread (`Sip13Rounds`, `reserve`).
type PtrSet<T> =
    std::collections::HashSet<T, std::hash::BuildHasherDefault<crate::list_copies::PtrHasher>>;

/// At submission, after its leading title copies: the textures the heaps of its
/// heap-indexing lists view, and `textures` (staging and host texture of
/// those its lists read through tables, `crate::texture::upload`), are
/// brought up to date, those whose title memory changed copied into their
/// host textures by a list of ours, which the submission runs first (and
/// leaves them readable by shaders): each at most once.
#[cfg(test)]
pub(crate) fn uploads(
    heaps: &[Arc<Viewed>],
    textures: &[(
        Arc<crate::texture::Staging>,
        Arc<crate::resource::HostTexture>,
    )],
) -> Option<Uploads> {
    uploads_for_slot(0, heaps, textures)
}

/// A texture upload candidate: its staging state and host texture copy.
pub(crate) type UploadItem = (
    Arc<crate::texture::Staging>,
    Arc<crate::resource::HostTexture>,
);

/// Checks every potential texture upload source in `heaps` (including
/// currently-clean textures, since an in-flight copy-back can dirty their
/// title memory) against `conflicts`, collecting the verified upload work in
/// the same pass.
///
/// Returns `Err(())` when any active heap texture source overlaps `conflicts`
/// (the caller must land the in-flight submission and then run the normal
/// upload walk), unless `late` is given: those sources are then collected
/// into it, not into the work (`TARPON_STAGING_BEHIND=1`: the landing of
/// the flight they meet stages them). Returns `Ok(work)` with the exact verified [`UploadItem`]
/// pairs to refresh when all heap sources are disjoint from the in-flight
/// writes.
pub(crate) fn collect_checked_work(
    heaps: &[Arc<Viewed>],
    textures: &[UploadItem],
    mut conflicts: impl FnMut(usize, usize) -> bool,
    mut late: Option<&mut Vec<UploadItem>>,
) -> Result<Vec<UploadItem>, ()> {
    let mut work: Vec<UploadItem> = Vec::new();
    let mut staged = PtrSet::with_capacity_and_hasher(textures.len(), Default::default());
    for (staging, copy) in textures {
        if copy.host_written.load(Relaxed) {
            continue;
        }
        if staged.insert(Arc::as_ptr(staging)) {
            work.push((staging.clone(), copy.clone()));
        }
    }
    let mut checked = PtrSet::default();
    let mut done = PtrSet::default();
    let mut walked = PtrSet::default();
    for viewed in heaps {
        if !walked.insert(Arc::as_ptr(viewed)) {
            continue;
        }
        let mut inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(walk) = inner.walk.as_mut() {
            walk.collect_checked(
                &mut checked,
                &mut staged,
                &mut work,
                &mut conflicts,
                late.as_deref_mut(),
            )?;
            continue;
        }
        for &r in inner.textures.keys() {
            if !done.insert(r) {
                continue;
            }
            let Some(texture) = crate::resource::made_copy(r as This) else {
                continue;
            };
            if !texture.used_recently() || texture.host_written.load(Relaxed) {
                continue;
            }
            let Some(staging) = crate::texture::staging(r as This, &texture.texture) else {
                continue;
            };
            let ptr = Arc::as_ptr(&staging);
            if checked.insert(ptr) {
                let (address, len) = staging.memory_range();
                if conflicts(address, len) {
                    let Some(late) = late.as_deref_mut() else {
                        return Err(());
                    };
                    staged.insert(ptr);
                    late.push((staging, texture));
                    continue;
                }
            }
            if staged.insert(ptr) {
                work.push((staging, texture));
            }
        }
    }
    Ok(work)
}

/// [`uploads`] using upload slot `slot % MAX_FLIGHTS_CAP` so
/// `TARPON_PREP_AHEAD` / `TARPON_MAX_FLIGHTS` keeps each in-flight
/// submission's upload command list and staging buffers isolated while earlier
/// flights are still executing on the GPU.
#[cfg(test)]
pub(crate) fn uploads_for_slot(
    slot: usize,
    heaps: &[Arc<Viewed>],
    textures: &[(
        Arc<crate::texture::Staging>,
        Arc<crate::resource::HostTexture>,
    )],
) -> Option<Uploads> {
    uploads_for_slot_with_work(slot, heaps, textures, None)
}

/// [`uploads_for_slot`], optionally reusing pre-verified `precollected` upload
/// work collected under `heaps`' locks by [`collect_checked_work`] so a
/// `TARPON_PREP_AHEAD=ranges` preparation refreshes only the sources it
/// already checked against the in-flight submission's writes.
#[cfg(test)]
pub(crate) fn uploads_for_slot_with_work(
    slot: usize,
    heaps: &[Arc<Viewed>],
    textures: &[UploadItem],
    precollected: Option<Vec<UploadItem>>,
) -> Option<Uploads> {
    uploads_for_slot_staged(slot, heaps, textures, precollected, &[])
}

/// A texture the preparation stages although it is queued on the landing of
/// the flight in the air too (`TARPON_STAGING_WRITTEN`), and where its
/// upload is told.
pub(crate) type PrepStagedItem = (Arc<crate::texture::Staging>, Arc<crate::host::PrepStaged>);

/// The upload list of slot `slot % MAX_FLIGHTS_CAP` (as `uploads_for_slot`),
/// optionally reusing pre-verified `precollected` upload work collected under
/// `heaps`' locks by [`collect_checked_work`] so a `TARPON_PREP_AHEAD=ranges`
/// preparation refreshes only the sources it already checked against the
/// in-flight submission's writes. The upload each of `prep_staged` gets is
/// told to its record, for the landing it is queued on
/// (`TARPON_STAGING_WRITTEN`).
pub(crate) fn uploads_for_slot_staged(
    slot: usize,
    heaps: &[Arc<Viewed>],
    textures: &[UploadItem],
    precollected: Option<Vec<UploadItem>>,
    prep_staged: &[PrepStagedItem],
) -> Option<Uploads> {
    #[cfg(feature = "diagnostics")]
    use crate::copystat::{C, time_texture_upload};
    static LIST: [Mutex<Holder>; crate::host::MAX_FLIGHTS_CAP] =
        [const { Mutex::new(Holder(None, false)) }; crate::host::MAX_FLIGHTS_CAP];
    #[cfg(feature = "diagnostics")]
    let setup = time_texture_upload(C::UploadSetupUs);
    let slot = slot % crate::host::MAX_FLIGHTS_CAP;
    let pool = &LIST[slot];
    let list = {
        let mut guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        crate::texture::recycle_slot(slot);
        // Nothing to bring up, and the list holds nothing of the last
        // submission to let go of: it stays as it is.
        let nothing_queued = precollected
            .as_ref()
            .map_or(heaps.is_empty() && textures.is_empty(), Vec::is_empty);
        if nothing_queued && !guard.1 && !crate::heap_worker::has_ready() {
            return None;
        }
        let list = match guard.0.take() {
            // Closed by the last submission, which has run.
            Some(list) => {
                list.reset();
                list
            }
            // Made open.
            None => {
                let list = crate::host::host()?.new_list().ok()?;
                list.set_ours();
                list
            }
        };
        guard.1 = false;
        list
    };
    let mut uploads = Uploads {
        list: Some(list),
        dirty: true,
        pool,
        worker: Mutex::new(None),
    };
    let list = uploads.list();
    #[cfg(feature = "diagnostics")]
    drop(setup);
    #[cfg(feature = "diagnostics")]
    let selecting = time_texture_upload(C::UploadSelectUs);
    let choosing = crate::hitch::timed(crate::hitch::C::UploadSelect);
    let worker_on = crate::heap_worker::on();
    let (work, mut staged) = if let Some(work) = precollected {
        let mut staged = PtrSet::with_capacity_and_hasher(work.len(), Default::default());
        for (staging, _) in &work {
            staged.insert(Arc::as_ptr(staging));
        }
        (work, staged)
    } else {
        // What to bring up: the textures lists read through tables, and those
        // the heaps view that shaders read lately. Collected under the heaps'
        // locks and brought up without them, several at a time: reading title
        // memory, detiling and making staging buffers took half the submitting
        // thread in a new shot, and title threads setting views waited on the
        // lock meanwhile (run evict5).
        let mut work: Vec<(
            Arc<crate::texture::Staging>,
            Arc<crate::resource::HostTexture>,
        )> = Vec::new();
        let mut staged = PtrSet::with_capacity_and_hasher(textures.len(), Default::default());
        for (staging, copy) in textures {
            // A host copy wrote it in a submission made before this one (it
            // was not when the list was recorded).
            if copy.host_written.load(Relaxed) {
                continue;
            }
            if staged.insert(Arc::as_ptr(staging)) {
                work.push((staging.clone(), copy.clone()));
            }
        }
        let mut done = PtrSet::default();
        let mut walked = PtrSet::default();
        if !worker_on {
            for viewed in heaps {
                let mut inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(walk) = inner.walk.as_mut() {
                    // A heap several lists of the submission ran: walked once.
                    if walked.insert(Arc::as_ptr(viewed)) {
                        walk.collect(&mut staged, &mut work);
                    }
                    continue;
                }
                for &r in inner.textures.keys() {
                    if !done.insert(r) {
                        continue;
                    }
                    // Not made (given up, or never read): nothing to bring up.
                    let Some(texture) = crate::resource::made_copy(r as This) else {
                        continue;
                    };
                    // Only what shaders read lately (the eviction pass's stamps):
                    // the heaps view thousands of textures a frame never reads, and
                    // bringing each up whenever its pages change re-uploaded about
                    // 4 GB in 30-46 world frames (runs evict2, noevict1).
                    // shortcut: a texture read again after a gap is brought up after
                    // the submission that read it, which can see bytes one refresh
                    // old (a slot the title rewrites is made fresh anyway); upload on
                    // the mark itself if that shows.
                    if !texture.used_recently() {
                        continue;
                    }
                    // Its contents are the host's since a host copy wrote it.
                    if texture.host_written.load(Relaxed) {
                        continue;
                    }
                    if let Some(staging) = crate::texture::staging(r as This, &texture.texture)
                        && staged.insert(Arc::as_ptr(&staging))
                    {
                        work.push((staging, texture));
                    }
                }
            }
        }
        (work, staged)
    };
    let mut recorded = false;
    // The textures copied into stay alive in `work` until recorded.
    let mut readable = Vec::new();
    #[cfg(feature = "diagnostics")]
    drop(selecting);
    drop(choosing);
    #[cfg(feature = "diagnostics")]
    let refreshing = time_texture_upload(C::UploadRefreshUs);
    let refreshed = {
        let _t = crate::hitch::timed(crate::hitch::C::UploadRefreshAll);
        crate::texture::refresh_all_spaced(&work)
    };
    // `TARPON_STAGING_WRITTEN`: each recorded below, in this list, which
    // runs only after the landing those textures are queued on.
    if !prep_staged.is_empty() {
        let records: std::collections::HashMap<*const crate::texture::Staging, _> = prep_staged
            .iter()
            .map(|(staging, record)| (Arc::as_ptr(staging), record))
            .collect();
        for ((staging, _), upload) in work.iter().zip(&refreshed) {
            if let (Some((upload, data)), Some(record)) =
                (upload, records.get(&Arc::as_ptr(staging)))
            {
                record.fill(upload.clone(), *data);
            }
        }
    }
    let refreshed = refreshed.into_iter().map(|r| r.map(|(upload, _)| upload));
    #[cfg(feature = "diagnostics")]
    drop(refreshing);
    #[cfg(feature = "diagnostics")]
    let _recording = time_texture_upload(C::UploadRecordUs);
    let _recording_hitch = crate::hitch::timed(crate::hitch::C::UploadRecord);
    for ((staging, copy), upload) in work.iter().zip(refreshed) {
        if let Some(upload) = upload {
            readable.extend(crate::texture::record_upload(list, copy, staging, &upload));
            recorded = true;
            #[cfg(feature = "diagnostics")]
            UPLOADED.fetch_add(1, Relaxed);
        }
    }
    let ready = if worker_on {
        let ready = crate::heap_worker::take_ready();
        for item in ready.iter_uploads() {
            let still_made = crate::resource::made_copy(item.resource as This)
                .is_some_and(|c| Arc::ptr_eq(&c, &item.copy));
            if !still_made {
                crate::heap_worker::STATS[5].fetch_add(1, Relaxed);
                continue;
            }
            if let Some(p) = &item.publish {
                let key_matches =
                    crate::descriptor::view_and_key(p.handle).is_some_and(|(_, k)| k == p.key);
                if !key_matches {
                    crate::heap_worker::STATS[4].fetch_add(1, Relaxed);
                    if item.upload.is_some()
                        && !item.copy.host_written.load(Relaxed)
                        && !item.copy.is_gpu_written()
                    {
                        item.staging.invalidate();
                    }
                    continue;
                }
            }
            if let Some(upload) = &item.upload {
                if item.copy.host_written.load(Relaxed) || item.copy.is_gpu_written() {
                    crate::heap_worker::STATS[5].fetch_add(1, Relaxed);
                } else if staged.insert(Arc::as_ptr(&item.staging)) {
                    readable.extend(crate::texture::record_upload(
                        list,
                        &item.copy,
                        &item.staging,
                        upload,
                    ));
                    item.staging.mark_uploaded_once();
                    recorded = true;
                    #[cfg(feature = "diagnostics")]
                    UPLOADED.fetch_add(1, Relaxed);
                }
            }
            if let Some(p) = &item.publish
                && let Some(host) = crate::descriptor::heap(p.heap as This).made_host()
            {
                let shown = host.publish(p.index, p.handle, p.key);
                crate::heap_worker::STATS[if shown { 3 } else { 4 }].fetch_add(1, Relaxed);
            }
        }
        if !heaps.is_empty() {
            crate::descriptor::kick_worker_heaps();
        }
        (!ready.is_empty() && recorded).then_some(ready)
    } else {
        None
    };
    if !readable.is_empty() {
        let barriers: Vec<_> = readable
            .iter()
            .map(|(resource, before, after)| (resource, *before, *after))
            .collect();
        list.texture_barriers(&barriers);
    }
    list.close();
    uploads.dirty = recorded;
    *uploads.worker.get_mut().unwrap_or_else(|e| e.into_inner()) = ready;
    // A list recording nothing is not run (dropping `uploads` returns it to
    // `LIST` with `dirty = false` for the next submission).
    recorded.then_some(uploads)
}

/// The upload list, reused across submissions, and whether it holds what it
/// recorded (the staging it names) until the next reset.
pub(crate) struct Holder(Option<HostList>, bool);
// SAFETY: D3D12 objects are free-threaded; the list is used by one
// submission at a time, checked out under `Host::submitted`.
unsafe impl Send for Holder {}

/// The upload list and worker staging drain of a submission, owned until the
/// submission's GPU fence completes (so Flight-1 overlap can move it to the
/// background finisher without holding a `MutexGuard` across threads or a GPU
/// wait); dropping returns the upload list to its reuse slot.
pub(crate) struct Uploads {
    list: Option<HostList>,
    dirty: bool,
    pool: &'static Mutex<Holder>,
    worker: Mutex<Option<crate::heap_worker::ReadyDrain>>,
}

impl Uploads {
    pub(crate) fn list(&self) -> &HostList {
        self.list.as_ref().expect("made before it is handed out")
    }

    /// Returns worker-owned staging chunks immediately once the submission's
    /// GPU fence has completed.
    pub(crate) fn release_worker(&self) {
        drop(self.worker.lock().unwrap_or_else(|e| e.into_inner()).take());
    }
}

impl Drop for Uploads {
    fn drop(&mut self) {
        self.release_worker();
        if let Some(list) = self.list.take() {
            let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            if guard.0.is_none() {
                guard.0 = Some(list);
                guard.1 = self.dirty;
            }
        }
    }
}

type Span = (Arc<Shadow>, usize, usize);

thread_local! {
    /// Spans `refresh`/`refresh_slots_recording` collect under the heap lock
    /// and hand to `add` after releasing it (reused, no allocation per call).
    static SPAN_BUF: std::cell::RefCell<Vec<Span>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Set while this thread holds a `Viewed::inner` guard inside `refresh` or
    /// `refresh_slots_recording`; `flight::land_ahead` asserts it is clear,
    /// because a landing can call `Viewed::set` (non-reentrant lock).
    static IN_VIEWED_LOCK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread is inside a refresh that holds a `Viewed` lock.
pub(crate) fn in_viewed_lock() -> bool {
    IN_VIEWED_LOCK.with(|f| f.get())
}

/// Sets `IN_VIEWED_LOCK` for its lifetime.
struct ViewedLockFlag;

impl ViewedLockFlag {
    fn new() -> Self {
        IN_VIEWED_LOCK.with(|f| f.set(true));
        Self
    }
}

impl Drop for ViewedLockFlag {
    fn drop(&mut self) {
        IN_VIEWED_LOCK.with(|f| f.set(false));
    }
}

/// Runs `collect` (which holds the heap lock and pushes spans), then calls
/// `add` for each span in order with no lock held. `add` may land a flight,
/// which may `Viewed::set` on this same heap.
fn collect_then_add(
    collect: impl FnOnce(&mut Vec<Span>),
    add: &mut dyn FnMut(&Arc<Shadow>, usize, usize),
) {
    // Taken out of the thread-local so a nested refresh (from inside `add`)
    // finds an empty buffer instead of a borrowed one.
    let mut buf = SPAN_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()));
    buf.clear();
    {
        let _flag = ViewedLockFlag::new();
        collect(&mut buf);
    }
    for (shadow, address, len) in buf.iter() {
        add(shadow, *address, *len);
    }
    buf.clear();
    SPAN_BUF.with(|b| {
        let mut slot = b.borrow_mut();
        if slot.capacity() < buf.capacity() {
            *slot = buf;
        }
    });
}

/// Per submission: brings the buffer ranges a heap's views reach up to date
/// (in the submission's batch of refreshes): the pages the title changed
/// since their copies took them.
///
/// shortcut: what shaders write through the heap's unordered access views
/// stays in the host copies (later draws read it there) and does not go
/// back to title memory, so the CPU does not see it, and a page the title
/// also writes is copied over from title memory, losing the GPU's bytes
/// there. Copying back the whole unordered ranges after every submission
/// (about 1 GB of them in the world) cost seconds per frame; the upgrade
/// is shaders marking the pages they write (as `crate::memory` does).
///
/// Copies the title has not written since they took it are passed by: a
/// world submission's heaps reach ~9,000 copies, a few of them written.
pub(crate) fn refresh(viewed: &Viewed, mut add: impl FnMut(&Arc<Shadow>, usize, usize)) {
    collect_then_add(|out| refresh_collect(viewed, out), &mut add);
}

/// The locked half of [`refresh`]: pushes what `add` would get, in order.
fn refresh_collect(viewed: &Viewed, out: &mut Vec<Span>) {
    let mut add = |s: &Arc<Shadow>, a: usize, l: usize| out.push((s.clone(), a, l));
    let emit =
        |entry: &mut CopySpans, disjoint: bool, add: &mut dyn FnMut(&Arc<Shadow>, usize, usize)| {
            // Aliased/tiled zero-copy shadows have `dirty_bit() == None` and live in
            // `untracked_hulls`, yet report `clean() == true` unless widened:
            // skip coalescing, `page_range`, and `Batch::add` for clean shadows.
            if entry.shadow.clean() {
                return;
            }
            if !entry.track_spans {
                // Zero-copy aliased read-only shadows never copy their own bytes on
                // refresh; only live widened SRVs backed by this shadow need
                // refreshing from the aliased title memory.
                for (address, len) in entry.shadow.widened_ranges() {
                    add(&entry.shadow, address as usize, len as usize);
                }
                return;
            }
            if entry.dirty {
                entry.recompute(disjoint);
            }
            for &(from, to) in &entry.spans {
                let len = to - from;
                let (address, len) = if entry.uav && entry.shadow.marked() {
                    entry.shadow.page_range(from, len)
                } else {
                    (from, len)
                };
                add(&entry.shadow, address as usize, len as usize);
            }
        };
    let mut inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
    let Inner {
        active_words,
        untracked_hulls,
        hulls,
        disjoint_spans,
        ..
    } = &mut *inner;
    let disjoint = *disjoint_spans;
    for aw in active_words.iter() {
        let mut dirty = crate::watch::dirty_word(aw.word as usize) & aw.mask;
        if dirty == 0 {
            continue;
        }
        if dirty == aw.mask {
            for &(_, idx) in &aw.entries {
                emit(&mut hulls[idx as usize], disjoint, &mut add);
            }
            continue;
        }
        if dirty.count_ones() <= 4 {
            while dirty != 0 {
                let off = dirty.trailing_zeros() as u8;
                dirty &= dirty - 1;
                for &(_, idx) in aw.entries_at(off) {
                    emit(&mut hulls[idx as usize], disjoint, &mut add);
                }
            }
        } else {
            for &(off, idx) in &aw.entries {
                if dirty & (1u64 << off) != 0 {
                    emit(&mut hulls[idx as usize], disjoint, &mut add);
                }
            }
        }
    }
    for &idx in untracked_hulls.iter() {
        emit(&mut hulls[idx as usize], disjoint, &mut add);
    }
}

/// Per submission: the buffer ranges of the views currently in `indices`
/// (`add` each one not clean), in their order, under one take of the heap's
/// lock. A table draw may have been recorded with another view in a slot.
pub(crate) fn refresh_slots(
    viewed: &Viewed,
    indices: &[u32],
    add: impl FnMut(&Arc<Shadow>, usize, usize),
) {
    refresh_slots_recording(viewed, indices, add, None);
}

/// What a slot holds for a lookup: its buffer view's copy, address and
/// bytes, or `None` (no buffer view).
pub(crate) type SlotKey = Option<(usize, u64, u64)>;

fn slot_key(seen: Option<&Seen>) -> SlotKey {
    match seen {
        Some(Seen::Buffer(shadow, address, len, _)) => {
            Some((Arc::as_ptr(shadow) as usize, *address, *len))
        }
        _ => None,
    }
}

/// Summary of which `CopySpans` shadows in a heap may currently need a refresh.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DirtyHullFilter {
    /// Every buffer shadow referenced by the heap is clean: no slot can emit.
    None,
    /// Exactly one distinct `Shadow` (`Arc::as_ptr` as `usize`) may be dirty.
    Single(usize),
    /// Two or more distinct `Shadow`s may be dirty.
    Multiple,
}

impl DirtyHullFilter {
    #[inline]
    fn record(&mut self, ptr: usize) -> bool {
        match *self {
            Self::None => {
                *self = Self::Single(ptr);
                false
            }
            Self::Single(existing) if existing == ptr => false,
            Self::Single(_) | Self::Multiple => {
                *self = Self::Multiple;
                true
            }
        }
    }
}

impl Inner {
    /// Scans `active_words` and `untracked_hulls` to determine whether zero,
    /// one, or multiple distinct shadows in this heap are currently dirty.
    ///
    /// Every `Seen::Buffer` entry in `self.slots` owns a `CopySpans` in
    /// `self.hulls` indexed in either `active_words` (tracked) or
    /// `untracked_hulls` (aliased/untracked), so `DirtyHullFilter::None` proves
    /// no slot in the heap can need a refresh, and `Single(ptr)` lets large
    /// slot batches skip per-slot atomic `clean()` / `clean_bit()` loads for
    /// all other shadows.
    fn dirty_hull_filter(&self) -> DirtyHullFilter {
        let mut filter = DirtyHullFilter::None;
        for aw in &self.active_words {
            let mut dirty = crate::watch::dirty_word(aw.word as usize) & aw.mask;
            if dirty == 0 {
                continue;
            }
            if dirty.count_ones() <= 4 {
                while dirty != 0 {
                    let off = dirty.trailing_zeros() as u8;
                    dirty &= dirty - 1;
                    for &(_, idx) in aw.entries_at(off) {
                        let shadow = &self.hulls[idx as usize].shadow;
                        if !shadow.clean() && filter.record(Arc::as_ptr(shadow) as usize) {
                            return DirtyHullFilter::Multiple;
                        }
                    }
                }
            } else {
                for &(off, idx) in &aw.entries {
                    if dirty & (1u64 << off) != 0 {
                        let shadow = &self.hulls[idx as usize].shadow;
                        if !shadow.clean() && filter.record(Arc::as_ptr(shadow) as usize) {
                            return DirtyHullFilter::Multiple;
                        }
                    }
                }
            }
        }
        for &idx in &self.untracked_hulls {
            let shadow = &self.hulls[idx as usize].shadow;
            if !shadow.clean() && filter.record(Arc::as_ptr(shadow) as usize) {
                return DirtyHullFilter::Multiple;
            }
        }
        filter
    }
}

/// [`refresh_slots`], also recording into `record` each slot's
/// [`SlotKey`] and its changes so far ([`Inner::slot_writes`]), read under
/// the same take of the lock (`TARPON_SLOT_GROUP=check`).
pub(crate) fn refresh_slots_recording(
    viewed: &Viewed,
    indices: &[u32],
    mut add: impl FnMut(&Arc<Shadow>, usize, usize),
    record: Option<&mut Vec<(u32, SlotKey, [u64; 3])>>,
) {
    collect_then_add(|out| refresh_slots_collect(viewed, indices, record, out), &mut add);
}

/// The locked half of [`refresh_slots_recording`]: records (if asked) and
/// pushes what `add` would get, in order.
fn refresh_slots_collect(
    viewed: &Viewed,
    indices: &[u32],
    record: Option<&mut Vec<(u32, SlotKey, [u64; 3])>>,
    out: &mut Vec<Span>,
) {
    let mut add = |s: &Arc<Shadow>, a: usize, l: usize| out.push((s.clone(), a, l));
    if let Some(record) = record {
        let inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut last_page = None;
        for &index in indices {
            let seen = inner.slots.get_cached(index, &mut last_page);
            record.push((index, slot_key(seen), inner.writes(index)));
            let Some(Seen::Buffer(shadow, address, len, _)) = seen else {
                continue;
            };
            if !shadow.clean() && !crate::watch::clean_bit(shadow.dirty_bit()) {
                add(shadow, *address as usize, *len as usize);
            }
        }
        return;
    }
    let inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
    let mut last_page = None;
    if indices.len() >= 8 {
        match inner.dirty_hull_filter() {
            DirtyHullFilter::None => return,
            DirtyHullFilter::Single(dirty_ptr) => {
                for &index in indices {
                    let Some(Seen::Buffer(shadow, address, len, _)) =
                        inner.slots.get_cached(index, &mut last_page)
                    else {
                        continue;
                    };
                    if Arc::as_ptr(shadow) as usize == dirty_ptr
                        && !shadow.clean()
                        && !crate::watch::clean_bit(shadow.dirty_bit())
                    {
                        add(shadow, *address as usize, *len as usize);
                    }
                }
                return;
            }
            DirtyHullFilter::Multiple => {}
        }
    }
    for &index in indices {
        let Some(Seen::Buffer(shadow, address, len, _)) =
            inner.slots.get_cached(index, &mut last_page)
        else {
            continue;
        };
        if !shadow.clean() && !crate::watch::clean_bit(shadow.dirty_bit()) {
            add(shadow, *address as usize, *len as usize);
        }
    }
}

/// `TARPON_SLOT_GROUP=check`: the slots of `recorded` read again under
/// one take, each compared with what its earlier read saw. For each slot,
/// `seen` gets whether it differs and the slot's changes
/// ([`Inner::slot_writes`]) then and now.
pub(crate) fn compare_slots(
    viewed: &Viewed,
    recorded: &[(u32, SlotKey, [u64; 3])],
    mut seen: impl FnMut(bool, [u64; 3], [u64; 3]),
) {
    let inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
    for &(index, then, writes) in recorded {
        seen(
            slot_key(inner.slots.get(&index)) != then,
            writes,
            inner.writes(index),
        );
    }
}

/// Each copy the heap views for unordered access, with the ranges of it
/// its views reach (address, bytes): what the heap's shaders may write with
/// no list declaring it.
pub(crate) fn written_ranges(viewed: &Viewed, mut each: impl FnMut(&Arc<Shadow>, usize, usize)) {
    let mut inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
    let disjoint = inner.disjoint_spans;
    for entry in &mut inner.hulls {
        if entry.uav {
            if entry.dirty {
                entry.recompute(disjoint);
            }
            for &(from, to) in &entry.spans {
                each(&entry.shadow, from as usize, (to - from) as usize);
            }
        }
    }
}

/// Heap UAV ranges that may need to refresh a widened SRV after a later
/// buffer barrier, added to `out` (the caller's buffer, kept from barrier to
/// barrier: the world's heaps have tens of thousands). Computed heap indices
/// do not name ordinary write steps.
pub(crate) fn widened_writes_into(viewed: &Viewed, out: &mut Vec<(Arc<Shadow>, usize, usize)>) {
    if !crate::under_wine() {
        return;
    }
    let start = out.len();
    let inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
    out.extend(
        inner
            .ranges
            .iter()
            .filter(|((_, address, end, uav), _)| *uav && address < end)
            .map(|((_, address, end, _), (_, shadow))| {
                (shadow.clone(), *address as usize, (end - address) as usize)
            }),
    );
    let hashed = inner.ranges.is_hashed();
    drop(inner);
    if hashed {
        out[start..]
            .sort_unstable_by_key(|(s, address, len)| (Arc::as_ptr(s) as usize, *address, *len));
    }
}

/// Cached UAV buffer ranges for widening (`TARPON_CENSUS_FAST=1`). Returns
/// `None` when the fast cache is disabled on `viewed`, letting callers fall
/// back to [`widened_writes`].
pub(crate) fn unordered_writes(viewed: &Viewed) -> Option<Snapshot<Shadow>> {
    let fast = viewed.fast.as_ref()?;
    if !crate::under_wine() {
        return Some(Arc::from([]));
    }
    if let Some(cached) = fast.get_cached() {
        return Some(cached);
    }
    let inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
    inner
        .unordered
        .as_ref()
        .map(|unordered| fast.get_or_build(unordered))
}

/// Draws and dispatches run with heap-indexing shaders, those of them
/// writing through the heap, textures uploaded for heaps, released textures
/// a heap viewed and the slots taken with them (diagnostics).
static HEAP_DRAWS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
#[cfg(feature = "diagnostics")]
static UPLOADED: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static FORGOTTEN: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// A draw or dispatch runs a shader that indexes the heap (and writes
/// through it).
pub(crate) fn note_draw(writes: bool) {
    HEAP_DRAWS[0].fetch_add(1, Relaxed);
    if writes {
        HEAP_DRAWS[1].fetch_add(1, Relaxed);
        if !HEAP_WRITTEN.swap(true, Relaxed) {
            REMAKE.store(true, Relaxed);
        }
    }
}

/// A shader wrote through a heap's views (ever): textures viewed for
/// unordered access there may hold what the GPU wrote, which no state move
/// shows (`crate::resource::evictable`).
static HEAP_WRITTEN: AtomicBool = AtomicBool::new(false);
/// The unordered views left null are to be made again before the next
/// submission ([`take_remake`]).
static REMAKE: AtomicBool = AtomicBool::new(false);

/// Whether any shader wrote through a heap yet.
pub(crate) fn heap_written() -> bool {
    HEAP_WRITTEN.load(Relaxed)
}

/// Whether the null unordered views are to be made again now (once).
pub(crate) fn take_remake() -> bool {
    REMAKE.swap(false, Relaxed)
}

/// Every view heap's registry.
static HEAPS: Mutex<Vec<std::sync::Weak<Viewed>>> = Mutex::new(Vec::new());

pub(crate) fn register(viewed: &Arc<Viewed>) {
    let mut heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    heaps.retain(|h| h.strong_count() > 0);
    heaps.push(Arc::downgrade(viewed));
}

/// The title released `resource`: slots viewing it as a texture view
/// nothing to upload any more (its memory may be gone).
pub(crate) fn forget(resource: usize) {
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for viewed in heaps.iter().filter_map(std::sync::Weak::upgrade) {
        let mut inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.forget(resource);
    }
}

/// A buffer's host copy (`copy_ptr = Arc::as_ptr(&shadow) as usize`) was
/// unregistered: evict only its `k` referencing slots in O(k) from every live
/// view heap so dead shadows are never retained or refreshed.
pub(crate) fn forget_shadow(copy_ptr: usize) {
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for viewed in heaps.iter().filter_map(std::sync::Weak::upgrade) {
        let (unordered_changed, hulls_changed) = {
            let mut inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.forget_copy(copy_ptr)
        };
        if hulls_changed {
            viewed.hull_generation.fetch_add(1, Release);
        }
        if unordered_changed && let Some(fast) = &viewed.fast {
            fast.invalidate();
        }
    }
}

/// Logs, per frame over `frames`, the heap-indexed draws, and what the
/// view heaps' slots view (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log(frames: f64) {
    let [draws, writes] = [0, 1].map(|i| HEAP_DRAWS[i].swap(0, Relaxed) as f64 / frames);
    let uploaded = UPLOADED.swap(0, Relaxed) as f64 / frames;
    let [forgotten, taken] = [0, 1].map(|i| FORGOTTEN[i].swap(0, Relaxed) as f64 / frames);
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for viewed in heaps.iter().filter_map(std::sync::Weak::upgrade) {
        let mut inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut left = [0u32; KINDS.len()];
        let (mut buffers, mut textures) = (0u32, 0u32);
        // Placed textures left null: the largest at each address.
        let mut placed = HashMap::new();
        for seen in inner.slots.values() {
            match seen {
                Seen::Buffer(..) => buffers += 1,
                Seen::Texture(_) => textures += 1,
                Seen::Left((k, address, bytes)) => {
                    left[*k] += 1;
                    if *k == 2 {
                        let b = placed.entry(*address).or_insert(0u64);
                        *b = (*b).max(*bytes);
                    }
                }
            }
        }
        let placed_mb = placed.values().sum::<u64>() as f64 / 1e6;
        let bytes: u64 = inner.ranges.keys().map(|&(_, a, b, _)| b - a).sum();
        let disjoint = inner.disjoint_spans;
        let (mut all_hulls, mut uav_hulls, mut hole_bytes, mut span_count) =
            (0u64, 0u64, 0u64, 0usize);
        let Inner { slots, hulls, .. } = &mut *inner;
        for entry in hulls.iter_mut() {
            let (entry_bytes, entry_spans, entry_holes) = if !entry.track_spans {
                let (spans, holes) = entry.snapshot_spans(slots, disjoint);
                let bytes: u64 = spans.iter().map(|&(a, b)| b - a).sum();
                (bytes, spans.len(), holes)
            } else {
                if entry.dirty {
                    entry.recompute(disjoint);
                }
                let bytes: u64 = entry.spans.iter().map(|&(a, b)| b - a).sum();
                (bytes, entry.spans.len(), entry.hole_bytes)
            };
            hole_bytes = hole_bytes.saturating_add(entry_holes);
            span_count += entry_spans;
            all_hulls = all_hulls.saturating_add(entry_bytes);
            if entry.uav {
                uav_hulls = uav_hulls.saturating_add(entry_bytes);
            }
        }
        let copies = {
            let mut c: Vec<usize> = inner
                .hulls
                .iter()
                .map(|h| Arc::as_ptr(&h.shadow) as usize)
                .collect();
            c.sort_unstable();
            c.dedup();
            c.len()
        };
        let left: Vec<String> = KINDS
            .iter()
            .zip(left)
            .map(|(k, n)| format!("{k} {n}"))
            .collect();
        let all = crate::shadow::all();
        let all_bytes: u64 = all.iter().map(|s| s.range().1).sum();
        tracing::info!(
            "heap views: {draws:.0} draws/frame index the heap ({writes:.0} writing through it), \
             {uploaded:.0} textures uploaded/frame, {forgotten:.1} released textures/frame viewed in a heap \
             ({taken:.1} slots); slots: {buffers} buffer views ({} unordered ranges, \
             {:.1} MB, {copies} copies), {textures} title-written textures ({} distinct); \
             left null: {} (placed textures at {} addresses, {placed_mb:.0} MB); \
             host copies of title memory: {} ({:.1} MB); hulls {:.1} MB ({span_count} spans, holes {:.1} MB), unordered {:.1} MB",
            inner.ranges.len(),
            bytes as f64 / 1e6,
            inner.textures.len(),
            left.join(", "),
            placed.len(),
            all.len(),
            all_bytes as f64 / 1e6,
            all_hulls as f64 / 1e6,
            hole_bytes as f64 / 1e6,
            uav_hulls as f64 / 1e6
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{HostCompute, HostExecution, HostGraphicsBindings};
    use crate::object::{HRESULT, S_OK};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::s;

    /// Binds one resource descriptor heap, sets compute root table 0, and
    /// dispatches four thread groups through the backend traits.
    fn dispatch_with_heap_table(
        list: &crate::host::HostList,
        heap: &ID3D12DescriptorHeap,
        table: D3D12_GPU_DESCRIPTOR_HANDLE,
        root: &ID3D12RootSignature,
        pso: &ID3D12PipelineState,
    ) {
        HostExecution::set_descriptor_heaps(list, &[heap]);
        HostCompute::set_compute_root_signature(list, root);
        HostGraphicsBindings::set_compute_descriptor_table(list, 0, &table);
        HostCompute::set_pipeline_state(list, pso);
        HostCompute::dispatch(list, 4, 1, 1);
    }

    mod worker_width;

    /// Reads slots 0 (raw buffer) and 2 (texture) of the heap and writes
    /// slot 1 (raw unordered buffer): through a table over the heap's
    /// start, the same slots a shader indexing the heap reads.
    const SOURCE: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
Texture2D<float4> tex : register(t1);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint texel = (uint)round(tex.Load(int3(id.x % 4, 0, 0)).x * 255.0);
    dst.Store(id.x * 4, src.Load(id.x * 4) + texel);
}
"#;

    fn compile() -> (ID3D12RootSignature, ID3D12PipelineState) {
        use crate::compute::{Param, srv, uav};
        let params = &[Param::Table(&[srv(0, 1), uav(0, 1), srv(1, 1)])];
        crate::compute::pipeline(SOURCE, s!("heap"), 0, params).unwrap()
    }

    /// A title resource from a description in the console's layout (56
    /// bytes: dimension, alignment, width, height, depth and mips, format,
    /// samples, layout, flags).
    fn resource(dimension: u32, width: u64, height: u32, format: u32, layout: u32) -> This {
        let desc: [u32; 14] = [
            dimension,
            0,
            0,
            0,
            width as u32,
            (width >> 32) as u32,
            height,
            1 | 1 << 16,
            format,
            1,
            0,
            layout,
            0,
            0,
        ];
        let properties = [1u32, 0, 0, 0, 0];
        let mut out = std::ptr::null();
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let made: HRESULT = crate::resource::create_committed(
            std::ptr::null(),
            properties.as_ptr().cast(),
            0,
            desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, S_OK);
        out
    }

    /// A title resource at `address` (title memory of its own), as the
    /// title places buffers and textures in its heaps.
    fn resource_at(
        address: usize,
        dimension: u32,
        width: u64,
        height: u32,
        format: u32,
        layout: u32,
    ) -> This {
        let desc: [u32; 14] = [
            dimension,
            0,
            0,
            0,
            width as u32,
            (width >> 32) as u32,
            height,
            1 | 1 << 16,
            format,
            1,
            0,
            layout,
            0,
            0,
        ];
        let mut out = std::ptr::null();
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let made = crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, S_OK);
        out
    }

    const LINEAR: u32 = 0x100;

    /// A copy's hull is its live ranges' first start to last end, kept as
    /// slots come and go; a copy no slot views any more has none.
    /// What noting a heap sync's slots costs (`set_batch_resolved`, the
    /// frame report's "noting it"), as a world frame of Grand Theft Auto VI
    /// has them: a heap whose 600,000 slots view constant buffers in one
    /// large copy, each its own 256 bytes, and batches of 2,048 updates of
    /// which two in three clear a slot and one in three gives one a view of
    /// other constants. Prints the time an update. `tools/macos/test-wine.sh
    /// -p tarpon-gpu --release --lib bench_noting -- --ignored --nocapture`
    /// with `TARPON_QUICK_SYNC=1 TARPON_CENSUS_FAST=1
    /// TARPON_DISJOINT_SPANS=1` (the m5pro set's).
    #[test]
    #[ignore = "times noting what heap slots view"]
    fn bench_noting() {
        const SLOTS: u32 = 600_000;
        const LEN: u64 = 64 << 20;
        let memory = vec![0u8; LEN as usize];
        let at = memory.as_ptr() as u64;
        crate::shadow::register(at as usize, at, LEN);
        let Some(copy) = crate::shadow::find(at, LEN) else {
            crate::shadow::unregister(at as usize, at);
            return; // no host GPU here
        };
        let viewed = Viewed::default();
        let seen = |n: u64| {
            Some(Seen::Buffer(
                copy.clone(),
                at + (n % (LEN / 256)) * 256,
                256,
                false,
            ))
        };
        let fill: Vec<Option<Seen>> = (0..u64::from(SLOTS)).map(seen).collect();
        let updates: Vec<(u32, BatchUpdate<'_>)> = fill
            .iter()
            .enumerate()
            .map(|(i, e)| {
                (
                    i as u32,
                    BatchUpdate::Quick(e, crate::shadow::lookup_epoch()),
                )
            })
            .collect();
        viewed.set_batch_resolved::<true>(&updates, &mut Vec::new());
        let mut seed = 0x2545_f491_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let rounds = 200;
        let batch = 2_048;
        let mut took = std::time::Duration::ZERO;
        let mut views = Vec::with_capacity(batch);
        for _ in 0..rounds {
            let mut slots: Vec<u32> = (0..batch)
                .map(|_| (next() % u64::from(SLOTS)) as u32)
                .collect();
            slots.sort_unstable();
            slots.dedup();
            views.clear();
            views.extend(
                slots
                    .iter()
                    .map(|_| if next() % 3 == 0 { seen(next()) } else { None }),
            );
            let updates: Vec<(u32, BatchUpdate<'_>)> = slots
                .iter()
                .zip(&views)
                .map(|(&i, v)| match v {
                    Some(_) => (i, BatchUpdate::Quick(v, crate::shadow::lookup_epoch())),
                    None => (i, BatchUpdate::Clear),
                })
                .collect();
            let started = std::time::Instant::now();
            viewed.set_batch_resolved::<true>(&updates, &mut Vec::new());
            took += started.elapsed();
        }
        let each = took.as_secs_f64() * 1e9 / (rounds * batch) as f64;
        eprintln!(
            "noting a heap slot: {each:.0} ns ({} slots viewing, batches of {batch})",
            viewed.inner.lock().unwrap().slots.len()
        );
        drop(viewed);
        crate::shadow::unregister(at as usize, at);
    }

    /// A copy's least range start and greatest range end
    /// ([`Extreme`]) follow those of the ranges entered and left, as the
    /// ordered maps of every start and end they replace had them: over
    /// addresses entered several times, left more often than entered, and
    /// enough gone to take the heap's stale keys out.
    #[test]
    fn extremes_follow_the_ranges_entered_and_left() {
        let mut seed = 0x1234_5678_9abc_def1_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for most in [false, true] {
            let mut extreme = Extreme::new(most);
            let mut reference: BTreeMap<u64, u32> = BTreeMap::new();
            let mut prev_want = None;
            for _ in 0..20_000 {
                let at = next() % 512 * 64;
                let add = next() % 5 < 3;
                let changed = extreme.tally(at, add);
                let n = reference.entry(at).or_insert(0);
                *n = if add { *n + 1 } else { n.saturating_sub(1) };
                if *n == 0 {
                    reference.remove(&at);
                }
                let want = if most {
                    reference.last_key_value().map(|(&k, _)| k)
                } else {
                    reference.first_key_value().map(|(&k, _)| k)
                };
                assert_eq!(changed, want != prev_want, "most {most} changed flag");
                assert_eq!(extreme.first(), want, "most {most}");
                prev_want = want;
            }
            // All gone, then others entered: the stale keys are taken out.
            for (&at, &n) in &reference {
                for _ in 0..n {
                    extreme.tally(at, false);
                }
            }
            assert_eq!(extreme.first(), None);
            for at in 0..100 {
                extreme.tally(1 << 40 | at, true);
            }
            assert!(
                extreme.heap.len() <= 2 * extreme.counts.len() + 64,
                "stale keys taken out"
            );
            assert_eq!(
                extreme.first(),
                Some(if most { 1 << 40 | 99 } else { 1 << 40 })
            );
        }
    }

    #[test]
    fn hulls_follow_the_ranges() {
        let memory = vec![0u8; 0x1000];
        let at = memory.as_ptr() as u64;
        crate::shadow::register(at as usize, at, 0x1000);
        let Some(copy) = crate::shadow::find(at, 0x1000) else {
            crate::shadow::unregister(at as usize, at);
            return; // no host GPU here
        };
        let viewed = Viewed::default();
        let set = |slot: u32, range: Option<(u64, u64)>| {
            let mut inner = viewed.inner.lock().unwrap();
            if let Some(old) = inner.slots.remove(&slot) {
                inner.count(Some(slot), &old, false);
            }
            if let Some((from, len)) = range {
                let seen = Seen::Buffer(copy.clone(), at + from, len, false);
                inner.count(Some(slot), &seen, true);
                inner.slots.insert(slot, seen);
            }
        };
        let hull = || {
            viewed
                .ranges()
                .iter()
                .map(|h| (h.1 - at, h.2))
                .collect::<Vec<_>>()
        };
        set(0, Some((0x100, 0x100)));
        set(1, Some((0x800, 0x200)));
        set(2, Some((0x100, 0x100)));
        assert_eq!(hull(), [(0x100, 0x900)]);
        set(1, None);
        assert_eq!(hull(), [(0x100, 0x100)], "the far range gone");
        set(0, None);
        assert_eq!(hull(), [(0x100, 0x100)], "one slot still views it");
        set(2, None);
        assert!(hull().is_empty());
        crate::shadow::unregister(at as usize, at);
    }

    /// Only unordered views' ranges are counted apart (`Inner::ranges`); the
    /// others' slots enter their copy's spans each, and a copy's slots are
    /// found again from its bits when it goes.
    #[test]
    fn only_unordered_ranges_are_told_apart() {
        let memory = vec![0u8; 0x1000];
        let at = memory.as_ptr() as u64;
        crate::shadow::register(at as usize, at, 0x1000);
        let Some(copy) = crate::shadow::find(at, 0x1000) else {
            crate::shadow::unregister(at as usize, at);
            return; // no host GPU here
        };
        let viewed = Viewed::default();
        let set = |slot: u32, range: Option<(u64, u64, bool)>| {
            let mut inner = viewed.inner.lock().unwrap();
            if let Some(old) = inner.slots.remove(&slot) {
                inner.count(Some(slot), &old, false);
            }
            if let Some((from, len, uav)) = range {
                let seen = Seen::Buffer(copy.clone(), at + from, len, uav);
                inner.count(Some(slot), &seen, true);
                inner.slots.insert(slot, seen);
            }
        };
        let hull = |uav: bool| {
            viewed
                .ranges()
                .iter()
                .filter(|h| h.3 == uav)
                .map(|h| (h.1 - at, h.2))
                .collect::<Vec<_>>()
        };
        for slot in [3, 70_000, 4_100] {
            set(slot, Some((0x200, 0x100, false)));
        }
        set(9, Some((0x400, 0x100, true)));
        set(10, Some((0x400, 0x100, true)));
        {
            let inner = viewed.inner.lock().unwrap();
            assert_eq!(inner.ranges.len(), 1, "the unordered range, once");
            let srv = &inner.hulls[inner.hull_pos[&(Arc::as_ptr(&copy) as usize, false)] as usize];
            assert_eq!(srv.active_ranges, 3, "a shader resource range a slot");
            assert_eq!(srv.slots.iter().collect::<Vec<_>>(), [3, 4_100, 70_000]);
        }
        assert_eq!(hull(false), [(0x200, 0x100)]);
        assert_eq!(hull(true), [(0x400, 0x100)]);
        set(70_000, None);
        set(3, None);
        assert_eq!(hull(false), [(0x200, 0x100)], "one slot still views it");
        set(9, None);
        assert_eq!(hull(true), [(0x400, 0x100)], "one slot still views it");
        // The copy going takes its slots from the heap, found from its bits.
        viewed
            .inner
            .lock()
            .unwrap()
            .forget_copy(Arc::as_ptr(&copy) as usize);
        {
            let inner = viewed.inner.lock().unwrap();
            assert!(inner.slots.get(&4_100).is_none() && inner.slots.get(&10).is_none());
            assert!(inner.hulls.is_empty() && inner.ranges.len() == 0);
        }
        assert!(viewed.ranges().is_empty());
        crate::shadow::unregister(at as usize, at);
    }

    /// A copy's slot bits: entered and left in any order, listed ascending,
    /// a page let go once none of its slots is left.
    #[test]
    fn slot_bits_enter_and_leave() {
        let mut bits = SlotBits::default();
        let slots = [0u32, 63, 64, 4_095, 4_096, 1_000_000, 12_345];
        for &slot in &slots {
            bits.insert(slot);
            bits.insert(slot);
        }
        let mut sorted = slots.to_vec();
        sorted.sort_unstable();
        assert_eq!(bits.iter().collect::<Vec<_>>(), sorted);
        bits.remove(7); // never entered
        bits.remove(1_000_000);
        bits.remove(1_000_000);
        assert!(
            bits.pages[1_000_000 / SlotBits::PAGE].is_none(),
            "its page let go"
        );
        for slot in [0, 63, 64, 4_095] {
            bits.remove(slot);
        }
        assert!(bits.pages[0].is_none());
        assert_eq!(bits.iter().collect::<Vec<_>>(), [4_096, 12_345]);
        assert_eq!(bits.pages[1].as_ref().map(|p| p.set), Some(1));
    }

    /// `refresh` scans `watch::DIRTY` words for tracked hulls (covering SRV and
    /// UAV hulls sharing one copy bit), emits dirty untracked hulls while
    /// skipping clean aliased shadows (`dirty_bit() == None`), cleans up its
    /// word index on removal, and bumps `hull_generation` in `set`,
    /// `set_batch`, and `add_unordered`.
    #[test]
    fn refresh_word_scan_covers_dirty_srv_uav_untracked_aliased_and_generations() {
        use crate::backend::HostMemory;
        let Some(host) = crate::host::host() else {
            return;
        };
        let p1 = crate::watch::tests::pool(1);
        let p2 = crate::watch::tests::pool(1);
        let untracked_mem = vec![0u8; 0x1000];
        let u_at = untracked_mem.as_ptr() as u64;
        crate::shadow::register(p1, p1 as u64, PAGE_BYTES as u64);
        crate::shadow::register(p2, p2 as u64, PAGE_BYTES as u64);
        crate::shadow::register(u_at as usize, u_at, 0x1000);
        let (Some(c1), Some(c2), Some(cu)) = (
            crate::shadow::find(p1 as u64, PAGE_BYTES as u64),
            crate::shadow::find(p2 as u64, PAGE_BYTES as u64),
            crate::shadow::find(u_at, 0x1000),
        ) else {
            crate::shadow::unregister(p1, p1 as u64);
            crate::shadow::unregister(p2, p2 as u64);
            crate::shadow::unregister(u_at as usize, u_at);
            crate::watch::tests::free(p1);
            crate::watch::tests::free(p2);
            return;
        };
        assert!(c1.dirty_bit().is_some() && c2.dirty_bit().is_some());
        assert!(cu.dirty_bit().is_none(), "plain heap buffer is untracked");
        // Make c2 clean before adding it.
        c2.update(p2, PAGE_BYTES);
        assert!(c2.clean());

        // Clean aliased shadow: `dirty_bit() == None` (lives in `untracked_hulls`)
        // yet `clean() == true`, so `refresh` must skip it.
        let (alias_buf, alias_data) = host.shared_buffer(0x1000).unwrap();
        // SAFETY: live D3D12 buffer.
        let alias_gpu = unsafe { alias_buf.GetGPUVirtualAddress() };
        let alias_base = 0x7000_0000_0000u64;
        let ca = Arc::new(Shadow::new_aliased(
            alias_buf, alias_data, alias_gpu, alias_base, 0x1000, 0,
        ));
        assert!(ca.dirty_bit().is_none());
        assert!(
            ca.clean(),
            "fresh aliased shadow without widened SRVs is clean"
        );

        let viewed = Viewed::default();
        let set_buf = |slot: u32, entry: Option<(&Arc<Shadow>, u64, u64, bool)>| {
            let mut inner = viewed.inner.lock().unwrap();
            let mut hulls_changed = false;
            if let Some(old) = inner.slots.remove(&slot) {
                hulls_changed |= inner.count(Some(slot), &old, false).1;
            }
            if let Some((copy, addr, len, uav)) = entry {
                let seen = Seen::Buffer(copy.clone(), addr, len, uav);
                hulls_changed |= inner.count(Some(slot), &seen, true).1;
                inner.slots.insert(slot, seen);
            }
            if hulls_changed {
                viewed.hull_generation.fetch_add(1, Release);
            }
        };
        let collect_dirty = || {
            let mut out = Vec::new();
            refresh(&viewed, |s, a, l| out.push((Arc::as_ptr(s) as usize, a, l)));
            out.sort_unstable();
            out
        };

        let g0 = viewed.hull_generation();
        set_buf(0, Some((&c1, p1 as u64 + 64, 128, false)));
        let g1 = viewed.hull_generation();
        assert!(g1 > g0, "first hull insert bumps generation");
        // Duplicate exact range keeps generation steady.
        set_buf(1, Some((&c1, p1 as u64 + 64, 128, false)));
        assert_eq!(
            viewed.hull_generation(),
            g1,
            "duplicate range keeps generation"
        );
        // UAV hull on the same copy shares c1's dirty bit.
        set_buf(2, Some((&c1, p1 as u64 + 256, 128, true)));
        set_buf(3, Some((&c2, p2 as u64, 128, false)));
        set_buf(4, Some((&cu, u_at, 128, false)));
        set_buf(5, Some((&ca, alias_base, 128, false)));
        let g2 = viewed.hull_generation();
        assert!(g2 > g1);

        let p1_ptr = Arc::as_ptr(&c1) as usize;
        let cu_ptr = Arc::as_ptr(&cu) as usize;
        let mut expected = vec![
            (p1_ptr, p1 + 64, 128),
            (p1_ptr, p1, PAGE_BYTES), // UAV marked copy expands to page_range
            (cu_ptr, u_at as usize, 128),
        ];
        expected.sort_unstable();
        assert_eq!(
            collect_dirty(),
            expected,
            "dirty SRV+UAV and untracked emitted; clean c2 and clean aliased ca skipped"
        );

        // Taking c1 makes it clean: only untracked non-aliased copy remains.
        c1.update(p1, PAGE_BYTES);
        assert!(c1.clean());
        assert_eq!(collect_dirty(), [(cu_ptr, u_at as usize, 128)]);

        // Writing to c1 faults it dirty again: both SRV and UAV hulls reappear.
        // SAFETY: committed pool page of ours.
        unsafe { (p1 as *mut u32).write_volatile(0x1234_5678) };
        assert!(!c1.clean());
        assert_eq!(collect_dirty(), expected);

        // Remove both SRV slots of c1; UAV slot still keeps c1's bit indexed.
        set_buf(0, None);
        set_buf(1, None);
        let mut expected_uav = vec![(p1_ptr, p1, PAGE_BYTES), (cu_ptr, u_at as usize, 128)];
        expected_uav.sort_unstable();
        assert_eq!(collect_dirty(), expected_uav);

        // Remove all slots: word index and untracked list clean up completely.
        for slot in [2, 3, 4, 5] {
            set_buf(slot, None);
        }
        assert!(collect_dirty().is_empty());
        {
            let inner = viewed.inner.lock().unwrap();
            assert!(inner.hulls.is_empty());
            assert!(inner.hull_pos.is_empty());
            assert!(inner.active_words.is_empty());
            assert!(inner.untracked_hulls.is_empty());
        }

        // Verify `Viewed::set`, `Viewed::set_batch`, and `Viewed::add_unordered`
        // all bump `hull_generation`.
        let buf_res = resource(1, 0x1000, 1, 0, 1);
        let (buf_ptr, buf_size) = crate::resource::buffer_bytes(buf_res).unwrap();
        assert!(crate::shadow::find(buf_ptr as u64, buf_size).is_some());
        let srv_view = View::Shader(
            buf_res as usize,
            Some([39, 1, 0x1688, 0, 0, 0, 64, 0, 1, 0]),
        );
        let uav_view = View::Unordered(buf_res as usize, 0, Some([39, 1, 0, 0, 64, 0, 0, 0, 1, 0]));
        let v_gen = Viewed::new(true);
        let before_set = v_gen.hull_generation();
        v_gen.set(0, Some(&srv_view), true);
        let after_set = v_gen.hull_generation();
        assert!(
            after_set > before_set,
            "Viewed::set must bump hull_generation"
        );
        v_gen.set_batch(&[(1, Some(&uav_view), true)]);
        let after_batch = v_gen.hull_generation();
        assert!(
            after_batch > after_set,
            "Viewed::set_batch must bump hull_generation"
        );
        v_gen.set_batch(&[(2, Some(&uav_view), true)]);
        assert_eq!(
            v_gen.hull_generation(),
            after_batch,
            "duplicate range in set_batch keeps hull_generation"
        );
        v_gen.add_unordered(&c1, p1 as u64, 64);
        assert!(
            v_gen.hull_generation() > after_batch,
            "Viewed::add_unordered must bump hull_generation"
        );

        drop((v_gen, viewed));
        crate::object::release_ref(buf_res);
        crate::shadow::unregister(p1, p1 as u64);
        crate::shadow::unregister(p2, p2 as u64);
        crate::shadow::unregister(u_at as usize, u_at);
        drop((c1, c2, cu, ca));
        crate::watch::tests::free(p1);
        crate::watch::tests::free(p2);
    }

    /// Removing hull entries updates `ActiveWord::mask` via partition-point
    /// bounds without full linear scans, including shared bit offsets, missing
    /// entries, renames, and full word retirement.
    #[test]
    fn active_word_remove_updates_mask_and_entries_via_partition() {
        let mut inner = Inner::default();
        let bit_a = Some(64 + 5);
        let bit_b = Some(64 + 12);
        inner.insert_hull_index(10, bit_a);
        inner.insert_hull_index(20, bit_a);
        inner.insert_hull_index(30, bit_b);
        assert_eq!(inner.active_words.len(), 1);
        assert_eq!(inner.active_words[0].mask, (1u64 << 5) | (1u64 << 12));
        assert_eq!(inner.active_words[0].entries_at(5), &[(5, 20), (5, 10)]);

        // Removing a non-existent hull at a live bit leaves mask/entries unchanged.
        inner.remove_hull_index(999, bit_a);
        assert_eq!(inner.active_words[0].mask, (1u64 << 5) | (1u64 << 12));

        // Rename and remove one of two shared-offset hulls: bit 5 stays active.
        inner.move_hull_index(bit_a, 20, 21);
        inner.remove_hull_index(10, bit_a);
        assert_eq!(inner.active_words[0].mask, (1u64 << 5) | (1u64 << 12));
        assert_eq!(inner.active_words[0].entries_at(5), &[(5, 21)]);

        // Removing the last entry at bit 5 clears bit 5 while keeping bit 12.
        inner.remove_hull_index(21, bit_a);
        assert_eq!(inner.active_words[0].mask, 1u64 << 12);
        assert!(inner.active_words[0].entries_at(5).is_empty());

        // Removing the final entry retires the ActiveWord completely.
        inner.remove_hull_index(30, bit_b);
        assert!(inner.active_words.is_empty());
    }

    /// A released texture takes the slots viewing it, and only those; a
    /// texture no slot views has nothing to take.
    #[test]
    fn forget_takes_the_texture_slots_only() {
        let mut inner = Inner::default();
        for (slot, seen) in [
            (0, Seen::Texture(0x10)),
            (1, Seen::Texture(0x20)),
            (2, Seen::Texture(0x10)),
            (3, Seen::Left((0, 0, 0))),
        ] {
            inner.count(Some(slot), &seen, true);
            inner.slots.insert(slot, seen);
        }
        inner.forget(0x10);
        assert_eq!(inner.slots.len(), 2);
        assert!(matches!(inner.slots.get(&1), Some(Seen::Texture(0x20))));
        assert!(matches!(inner.slots.get(&3), Some(Seen::Left(_))));
        assert_eq!(inner.textures.keys().copied().collect::<Vec<_>>(), [0x20]);
        inner.forget(0x30);
        assert_eq!(inner.slots.len(), 2);
    }

    /// With `TARPON_CENSUS_FAST=1`, `unordered_writes` matches the standard
    /// `widened_writes` full-map scan across added, replaced, cleared,
    /// unmade, batched (`set_batch`), and high/out-of-bounds slot indices,
    /// while hitting the lock-free snapshot cache when UAV ranges are unchanged.
    #[test]
    fn fast_census_matches_standard_across_added_replaced_cleared_and_batched_slots() {
        let Some(_host) = crate::host::host() else {
            return; // no host GPU here
        };
        let bufs = [
            resource(1, 0x1000, 1, 0, 1),
            resource(1, 0x1000, 1, 0, 1),
            resource(1, 0x1000, 1, 0, 1),
        ];
        // Ensure each buffer has a registered shadow copy.
        for &buf in &bufs {
            let (ptr, size) = crate::resource::buffer_bytes(buf).unwrap();
            assert!(crate::shadow::find(ptr as u64, size).is_some());
        }
        let uav_view = |buf: This, first_dw: u32, count_dw: u32| {
            View::Unordered(
                buf as usize,
                0,
                Some([39, 1, first_dw, 0, count_dw, 0, 0, 0, 1, 0]),
            )
        };
        let srv_view = |buf: This, first_dw: u32, count_dw: u32| {
            View::Shader(
                buf as usize,
                Some([39, 1, 0x1688, first_dw, 0, 0, count_dw, 0, 1, 0]),
            )
        };
        let normalize_writes = |writes: &[(Arc<Shadow>, usize, usize)]| {
            let mut out: Vec<_> = writes
                .iter()
                .map(|(s, a, l)| (Arc::as_ptr(s) as usize, *a, *l))
                .collect();
            out.sort_unstable();
            out
        };
        let normalize_hulls = |viewed: &Viewed| {
            let mut out: Vec<_> = viewed
                .ranges()
                .iter()
                .map(|h| (Arc::as_ptr(&h.0) as usize, h.1, h.2, h.3))
                .collect();
            out.sort_unstable();
            out
        };

        let standard = Viewed::new(false);
        let fast = Viewed::new(true);
        assert!(unordered_writes(&standard).is_none());

        let check_eq = |label: &str| {
            let got = unordered_writes(&fast).expect("fast cache enabled");
            let mut want = Vec::new();
            widened_writes_into(&standard, &mut want);
            assert_eq!(
                normalize_writes(&got),
                normalize_writes(&want),
                "{label}: widened writes mismatch"
            );
            assert_eq!(
                normalize_hulls(&fast),
                normalize_hulls(&standard),
                "{label}: hulls mismatch"
            );
            got
        };

        let u0 = uav_view(bufs[0], 0, 64);
        let u1 = uav_view(bufs[1], 16, 32);
        let u2 = uav_view(bufs[2], 32, 48);
        let s0 = srv_view(bufs[0], 0, 64);
        let s1 = srv_view(bufs[1], 0, 64);

        // 1. Added slots (UAV + SRV + high/out-of-bounds slot index).
        for viewed in [&standard, &fast] {
            viewed.set(0, Some(&u0), true);
            viewed.set(1, Some(&s0), true);
            viewed.set(u32::MAX, Some(&u1), true);
        }
        let first = check_eq("after adds");
        // Adding a non-UAV SRV must keep the cached snapshot intact under Wine.
        for viewed in [&standard, &fast] {
            viewed.set(2, Some(&s1), true);
        }
        if crate::under_wine() {
            assert!(
                fast.fast.as_ref().unwrap().get_cached().is_some(),
                "non-UAV SRV write must not invalidate UAV snapshot cache"
            );
            let cached = check_eq("after SRV-only add");
            assert!(Arc::ptr_eq(&first, &cached));
        }

        // A UAV range inside the first buffer's existing hull still
        // changes the snapshot of individual writes.
        let inner_a = uav_view(bufs[0], 8, 8);
        let inner_b = uav_view(bufs[0], 24, 8);
        let hull_generation = fast.hull_generation();
        for viewed in [&standard, &fast] {
            viewed.set(4, Some(&inner_a), true);
        }
        assert_eq!(fast.hull_generation(), hull_generation);
        let inner_snapshot = check_eq("after adding an interior UAV");
        for viewed in [&standard, &fast] {
            viewed.set_batch(&[(4, Some(&inner_b), true)]);
        }
        assert_eq!(fast.hull_generation(), hull_generation);
        let moved_snapshot = check_eq("after moving an interior UAV");
        if crate::under_wine() {
            assert_ne!(
                normalize_writes(&inner_snapshot),
                normalize_writes(&moved_snapshot)
            );
        }
        for viewed in [&standard, &fast] {
            viewed.set(4, None, false);
        }
        assert_eq!(fast.hull_generation(), hull_generation);
        check_eq("after removing an interior UAV");

        // 2. Replaced slots: UAV -> UAV, UAV -> SRV, SRV -> UAV, made=false.
        for viewed in [&standard, &fast] {
            viewed.set(0, Some(&u2), true);
            viewed.set(u32::MAX, Some(&s1), true);
            viewed.set(1, Some(&u0), true);
            viewed.set(3, Some(&u1), false); // unmade: Left, not a live UAV
        }
        check_eq("after replacements");

        // 3. Batched updates (`set_batch`) mixing adds, duplicates, replacements,
        //    clears, unmade views, and high slot indices.
        let batch: &[(u32, Option<&View>, bool)] = &[
            (10, Some(&u0), true),
            (11, Some(&u1), true),
            (12, Some(&u1), true), // duplicate UAV range
            (13, Some(&s0), true),
            (14, Some(&u2), false),
            (0, None, false), // clear existing UAV
            (2_000_000, Some(&u2), true),
            (2_000_001, None, false), // clear nonexistent high slot
        ];
        standard.set_batch(batch);
        fast.set_batch(batch);
        check_eq("after set_batch");

        // 4. Clearing one duplicate keeps range; clearing the second drops it.
        for viewed in [&standard, &fast] {
            viewed.set(11, None, false);
        }
        check_eq("after clearing first duplicate");
        for viewed in [&standard, &fast] {
            viewed.set(12, None, false);
        }
        check_eq("after clearing second duplicate");

        // 5. Randomized mix of single `set` and `set_batch` calls.
        let pool_views = [u0, u1, u2, s0, s1];
        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut cache_hits = 0usize;
        for step in 0..500usize {
            if step.is_multiple_of(4) {
                let mut ops: Vec<(u32, Option<usize>, bool)> = Vec::new();
                for _ in 0..8 {
                    let slot = if next().is_multiple_of(11) {
                        1_500_000 + (next() % 8) as u32
                    } else {
                        (next() % 64) as u32
                    };
                    let view_idx = (!next().is_multiple_of(5)).then(|| (next() % 5) as usize);
                    let made = !next().is_multiple_of(6);
                    ops.push((slot, view_idx, made));
                }
                let refs: Vec<(u32, Option<&View>, bool)> = ops
                    .iter()
                    .map(|&(s, vi, m)| (s, vi.map(|i| &pool_views[i]), m))
                    .collect();
                standard.set_batch(&refs);
                fast.set_batch(&refs);
            } else {
                let slot = (next() % 64) as u32;
                let view = (!next().is_multiple_of(5)).then(|| &pool_views[(next() % 5) as usize]);
                let made = !next().is_multiple_of(6);
                standard.set(slot, view, made);
                fast.set(slot, view, made);
            }
            if step.is_multiple_of(2) {
                if fast.fast.as_ref().unwrap().get_cached().is_some() {
                    cache_hits += 1;
                }
                check_eq("randomized step");
            }
        }
        assert!(
            !crate::under_wine() || cache_hits > 20,
            "expected fast cache hits under Wine, saw {cache_hits}"
        );

        drop((standard, fast));
        for buf in bufs {
            crate::object::release_ref(buf);
        }
    }

    /// All four `(TARPON_CENSUS_FAST, TARPON_QUICK_SYNC=maps)` combinations
    /// produce identical `widened_writes_into`, `unordered_writes`, hulls,
    /// `hull_generation` invariance across interior edits, and per-slot ranges
    /// across single sets, `set_batch_resolved` (mixing pre-resolved
    /// `Seen::shader_buffer` and `BatchUpdate::View`), clears, and randomized
    /// updates.
    #[test]
    fn quick_maps_matches_standard_with_and_without_fast_census() {
        let Some(_host) = crate::host::host() else {
            return; // no host GPU here
        };
        let bufs = [resource(1, 0x1000, 1, 0, 1), resource(1, 0x1000, 1, 0, 1)];
        let mut shadows = Vec::new();
        for &buf in &bufs {
            let (ptr, size) = crate::resource::buffer_bytes(buf).unwrap();
            shadows.push((
                ptr as u64,
                crate::shadow::find(ptr as u64, size).expect("shadow"),
            ));
        }
        let uav0 = View::Unordered(bufs[0] as usize, 0, Some([39, 1, 0, 0, 64, 0, 0, 0, 1, 0]));
        let uav1 = View::Unordered(bufs[1] as usize, 0, Some([39, 1, 16, 0, 32, 0, 0, 0, 1, 0]));
        let srv0 = View::Shader(
            bufs[0] as usize,
            Some([39, 1, 0x1688, 0, 0, 0, 64, 0, 1, 0]),
        );
        let srv1 = View::Shader(
            bufs[1] as usize,
            Some([39, 1, 0x1688, 0, 8, 0, 48, 0, 1, 0]),
        );
        let resolved_srv0 = Seen::shader_buffer(shadows[0].1.clone(), shadows[0].0, 64 * 4);
        let resolved_srv1 = Seen::shader_buffer(shadows[1].1.clone(), shadows[1].0 + 32, 48 * 4);

        let variants = [
            Viewed::with_options(false, false, crate::ranges::disjoint_spans_enabled()),
            Viewed::with_options(false, true, crate::ranges::disjoint_spans_enabled()),
            Viewed::with_options(true, false, crate::ranges::disjoint_spans_enabled()),
            Viewed::with_options(true, true, crate::ranges::disjoint_spans_enabled()),
        ];
        let raw_writes = |writes: &[(Arc<Shadow>, usize, usize)]| -> Vec<(usize, usize, usize)> {
            writes
                .iter()
                .map(|(s, a, l)| (Arc::as_ptr(s) as usize, *a, *l))
                .collect()
        };
        let normalize_writes = |writes: &[(Arc<Shadow>, usize, usize)]| {
            let mut out = raw_writes(writes);
            out.sort_unstable();
            out
        };
        let normalize_hulls = |viewed: &Viewed| {
            let mut out: Vec<_> = viewed
                .ranges()
                .iter()
                .map(|h| (Arc::as_ptr(&h.0) as usize, h.1, h.2, h.3))
                .collect();
            out.sort_unstable();
            out
        };
        let assert_all_equal = |label: &str| {
            let mut base_writes = Vec::new();
            widened_writes_into(&variants[0], &mut base_writes);
            let base_raw = raw_writes(&base_writes);
            let base_norm = normalize_writes(&base_writes);
            let base_hulls = normalize_hulls(&variants[0]);
            for (idx, v) in variants.iter().enumerate() {
                let mut got_writes = Vec::new();
                widened_writes_into(v, &mut got_writes);
                assert_eq!(
                    raw_writes(&got_writes),
                    base_raw,
                    "{label}: variant {idx} widened_writes_into order"
                );
                if let Some(fast_writes) = unordered_writes(v) {
                    assert_eq!(
                        normalize_writes(&fast_writes),
                        base_norm,
                        "{label}: variant {idx} unordered_writes"
                    );
                }
                assert_eq!(
                    normalize_hulls(v),
                    base_hulls,
                    "{label}: variant {idx} hulls"
                );
                for slot in 0..32u32 {
                    assert_eq!(
                        v.range_at(slot),
                        variants[0].range_at(slot),
                        "{label}: variant {idx} slot {slot}"
                    );
                }
            }
        };

        // Mix pre-resolved SRVs, unresolved views, duplicates, and clears.
        let missing = View::Constant(0, 0);
        for (idx, v) in variants.iter().enumerate() {
            if idx % 2 == 1 {
                v.set_batch_resolved::<false>(
                    &[
                        (0, BatchUpdate::TestResolved(&resolved_srv0)),
                        (1, BatchUpdate::View(&uav0, true)),
                        (1, BatchUpdate::Clear),
                        (2, BatchUpdate::TestResolved(&resolved_srv1)),
                        (2, BatchUpdate::View(&missing, true)),
                        (2, BatchUpdate::TestResolved(&resolved_srv1)),
                        (3, BatchUpdate::View(&uav0, true)),
                        (1, BatchUpdate::TestResolved(&resolved_srv0)),
                        (4, BatchUpdate::View(&uav1, true)),
                        (5, BatchUpdate::View(&uav1, false)),
                    ],
                    &mut Vec::new(),
                );
            } else {
                v.set_batch(&[
                    (0, Some(&srv0), true),
                    (1, Some(&uav0), true),
                    (1, None, false),
                    (2, Some(&srv1), true),
                    (2, Some(&missing), true),
                    (2, Some(&srv1), true),
                    (3, Some(&uav0), true),
                    (1, Some(&srv0), true),
                    (4, Some(&uav1), true),
                    (5, Some(&uav1), false),
                ]);
            }
        }
        assert_all_equal("initial batch");

        // Interior view edits via `set_batch_resolved` must leave `hull_generation` unchanged.
        let inner_srv = Seen::shader_buffer(shadows[0].1.clone(), shadows[0].0 + 16, 32);
        let inner_uav =
            View::Unordered(bufs[0] as usize, 0, Some([39, 1, 8, 0, 16, 0, 0, 0, 1, 0]));
        let gens_before: Vec<u64> = variants.iter().map(Viewed::hull_generation).collect();
        for v in &variants {
            v.set_batch_resolved::<false>(
                &[
                    (6, BatchUpdate::TestResolved(&inner_srv)),
                    (7, BatchUpdate::View(&inner_uav, true)),
                ],
                &mut Vec::new(),
            );
        }
        for (idx, v) in variants.iter().enumerate() {
            assert_eq!(
                v.hull_generation(),
                gens_before[idx],
                "variant {idx} interior edit via set_batch_resolved must not bump hull_generation"
            );
        }
        assert_all_equal("after interior set_batch_resolved");
        for v in &variants {
            v.set_batch_resolved::<false>(
                &[(6, BatchUpdate::Clear), (7, BatchUpdate::Clear)],
                &mut Vec::new(),
            );
        }
        for (idx, v) in variants.iter().enumerate() {
            assert_eq!(
                v.hull_generation(),
                gens_before[idx],
                "variant {idx} interior clear via set_batch_resolved must not bump hull_generation"
            );
        }
        assert_all_equal("after interior clear");

        let views = [&srv0, &srv1, &uav0, &uav1];
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for step in 0..300usize {
            let slot = (next() % 32) as u32;
            let pick = (next() % 5) as usize;
            let made = !next().is_multiple_of(7);
            for v in &variants {
                if pick == 4 {
                    v.set(slot, None, false);
                } else {
                    v.set(slot, Some(views[pick]), made);
                }
            }
            if step % 25 == 0 {
                assert_all_equal("randomized step");
            }
        }
        assert_all_equal("final");

        drop(variants);
        for buf in bufs {
            crate::object::release_ref(buf);
        }
    }

    /// `widened_writes_into` must produce the exact same deterministic order
    /// with `quick_maps = true` as with `quick_maps = false`, while preserving
    /// any entries already in `out` before the call.
    #[test]
    fn widened_writes_into_order_matches_tree_when_quick_maps_enabled() {
        let Some(_host) = crate::host::host() else {
            return; // no host GPU here
        };
        let bufs = [
            resource(1, 0x2000, 1, 0, 1),
            resource(1, 0x2000, 1, 0, 1),
            resource(1, 0x2000, 1, 0, 1),
        ];
        let mut shadows = Vec::new();
        for &buf in &bufs {
            let (ptr, size) = crate::resource::buffer_bytes(buf).unwrap();
            shadows.push((
                ptr as u64,
                crate::shadow::find(ptr as u64, size).expect("shadow"),
            ));
        }

        let tree = Viewed::with_options(false, false, crate::ranges::disjoint_spans_enabled());
        let hash = Viewed::with_options(false, true, crate::ranges::disjoint_spans_enabled());
        // Insert ranges across several shadows in deliberately scrambled order
        // (including distinct lengths at the same address and reverse offsets).
        let specs: &[(usize, u64, u64)] = &[
            (2, 0x800, 0x100),
            (0, 0x400, 0x200),
            (1, 0x100, 0x80),
            (0, 0x400, 0x40),
            (2, 0x0, 0x100),
            (1, 0x900, 0x100),
            (0, 0x0, 0x100),
            (0, 0x800, 0x100),
            (2, 0x200, 0x180),
            (1, 0x100, 0x200),
        ];
        for &(bi, off, len) in specs {
            let (base, ref shadow) = shadows[bi];
            tree.add_unordered(shadow, base + off, len);
            hash.add_unordered(shadow, base + off, len);
        }

        // Seed `out` with a sentinel entry to confirm only the newly appended
        // slice is sorted, leaving prior entries in place.
        let sentinel = (shadows[2].1.clone(), usize::MAX - 16, 16usize);
        let mut tree_out = vec![sentinel.clone()];
        let mut hash_out = vec![sentinel];
        widened_writes_into(&tree, &mut tree_out);
        widened_writes_into(&hash, &mut hash_out);

        let keys = |v: &[(Arc<Shadow>, usize, usize)]| -> Vec<(usize, usize, usize)> {
            v.iter()
                .map(|(s, a, l)| (Arc::as_ptr(s) as usize, *a, *l))
                .collect()
        };
        assert_eq!(
            keys(&hash_out),
            keys(&tree_out),
            "quick_maps=true must match BTreeMap order without caller sorting"
        );
        if crate::under_wine() {
            assert_eq!(hash_out.len(), 1 + specs.len());
            assert_eq!(hash_out[0].1, usize::MAX - 16, "sentinel stays first");
        }

        drop((tree_out, hash_out, tree, hash, shadows));
        for buf in bufs {
            crate::object::release_ref(buf);
        }
    }

    /// The title writes a buffer and a texture, and views of them and of an
    /// output buffer into its heap; a shader reaching them only through the
    /// heap (no table entry names them) reads what the title wrote at
    /// submission, every round (the title rewrites both each time, as Bink
    /// rewrites its planes every frame). The output buffer is not read back
    /// into title memory (`refresh`'s shortcut): it is read from its host
    /// copy.
    #[test]
    fn heap_views_are_current() {
        let (src, dst) = (resource(1, 256, 1, 0, 1), resource(1, 256, 1, 0, 1));
        let tex = resource(3, 4, 1, 28, LINEAR);
        let write = |base: u32, texel: u8| {
            let (src_bytes, _) = crate::resource::buffer_bytes(src).unwrap();
            let (tex_bytes, tex_desc) = crate::resource::texture_memory(tex).unwrap();
            let size = crate::resource::texture_layout(&tex_desc).unwrap().planes[0]
                .layout
                .size as usize;
            // SAFETY: the resources' own memory, 256 bytes and the texture's.
            unsafe {
                let words = std::slice::from_raw_parts_mut(src_bytes.cast::<u32>(), 64);
                for (i, w) in words.iter_mut().enumerate() {
                    *w = base + i as u32;
                }
                std::ptr::write_bytes(tex_bytes.cast_mut(), texel, size);
            }
        };
        rounds(src, dst, tex, write, false);
    }

    /// [`heap_views_are_current`] with the cached walk of the heap's
    /// textures (`TARPON_HEAP_WALK_CACHE=1`): every round reaches the
    /// shader, and the walk holds the texture the heap views.
    #[test]
    fn heap_views_are_current_with_the_cached_walk() {
        let (src, dst) = (resource(1, 256, 1, 0, 1), resource(1, 256, 1, 0, 1));
        // A size no other test makes.
        let tex = resource(3, 12, 1, 28, LINEAR);
        let write = |base: u32, texel: u8| {
            let (src_bytes, _) = crate::resource::buffer_bytes(src).unwrap();
            let (tex_bytes, tex_desc) = crate::resource::texture_memory(tex).unwrap();
            let size = crate::resource::texture_layout(&tex_desc).unwrap().planes[0]
                .layout
                .size as usize;
            // SAFETY: the resources' own memory, 256 bytes and the texture's.
            unsafe {
                let words = std::slice::from_raw_parts_mut(src_bytes.cast::<u32>(), 64);
                for (i, w) in words.iter_mut().enumerate() {
                    *w = base + i as u32;
                }
                std::ptr::write_bytes(tex_bytes.cast_mut(), texel, size);
            }
        };
        rounds(src, dst, tex, write, true);
    }

    /// The same with the buffer and the texture in one view of physical
    /// pages and the title writing them through another (the title fills its
    /// heaps through a pool view): every round must reach the shader.
    #[test]
    fn heap_views_follow_writes_through_another_mapping() {
        let (a, b) = crate::watch::tests::twin_views(2);
        let src = resource_at(a, 1, 256, 1, 0, 1);
        let tex = resource_at(a + PAGE_BYTES, 3, 4, 1, 28, LINEAR);
        let dst = resource(1, 256, 1, 0, 1);
        let (_, tex_desc) = crate::resource::texture_memory(tex).unwrap();
        let size = crate::resource::texture_layout(&tex_desc).unwrap().planes[0]
            .layout
            .size as usize;
        let write = |base: u32, texel: u8| {
            // SAFETY: the second view of the buffer's and the texture's pages.
            unsafe {
                let words = std::slice::from_raw_parts_mut(b as *mut u32, 64);
                for (i, w) in words.iter_mut().enumerate() {
                    *w = base + i as u32;
                }
                std::ptr::write_bytes((b + PAGE_BYTES) as *mut u8, texel, size);
            }
        };
        rounds(src, dst, tex, write, false);
    }

    const PAGE_BYTES: usize = crate::watch::PAGE;

    /// Three rounds of: record a dispatch reading slots 0 and 2 and writing
    /// slot 1, let the title `write` (after recording, before submitting),
    /// submit, check the output's host copy. `cached`: with the heap's walk
    /// of its textures kept ([`Viewed::cache_walk`]).
    fn rounds(src: This, dst: This, tex: This, write: impl Fn(u32, u8), cached: bool) {
        let _serial = crate::heap_worker::serial();
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        // A shader-visible view heap of 8 slots, in memory of its own.
        let heap_desc: [u32; 8] = [0, 8, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
            S_OK
        );
        let title_heap = crate::descriptor::heap(heap);
        let slot = |i: u64| title_heap.start + 32 * i;
        // Raw views of 64 dwords: format R32_TYPELESS, buffer dimension,
        // the default mapping, then first element, count, stride, flags.
        let srv: [u32; 10] = [39, 1, 0x1688, 0, 0, 0, 64, 0, 1, 0];
        let uav: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        crate::descriptor::create_srv(null, src, &srv, slot(0));
        crate::descriptor::create_uav(null, dst, null, &uav, slot(1));
        crate::descriptor::create_srv(null, tex, std::ptr::null(), slot(2));
        let heap_host = title_heap.host().expect("a host view heap");
        if cached {
            heap_host.viewed.cache_walk(true);
            let walked = heap_host.viewed.walked();
            assert_eq!(
                walked,
                Some(vec![tex as usize]),
                "the walk holds the texture viewed"
            );
        }
        let (root, pso) = compile();
        let list = host.new_list().unwrap();
        let (dst_bytes, _) = crate::resource::buffer_bytes(dst).unwrap();
        let out = crate::shadow::find(dst_bytes as u64, 256).expect("the output's host copy");
        for (round, (base, texel)) in [(1000u32, 0x40u8), (5000, 0x10), (9000, 0x22)]
            .into_iter()
            .enumerate()
        {
            if round > 0 {
                list.reset();
            }
            dispatch_with_heap_table(&list, &heap_host.heap, heap_host.gpu(0), &root, &pso);
            list.defer_heap(&heap_host.viewed);
            list.close();
            // The title writes after recording, before submitting.
            write(base, texel);
            host.execute(&[&list]);
            let words = out.read_host(dst_bytes as u64, 64);
            for (i, &v) in words.iter().enumerate() {
                assert_eq!(
                    v,
                    base + i as u32 + u32::from(texel),
                    "round {round}, dword {i}"
                );
            }
        }
    }

    /// With `TARPON_HEAP_WORKER=1`:
    /// - a placed bindless texture `A` stays null until the worker stages it
    ///   and `Host::execute` publishes it atomically ahead of the dispatch;
    /// - a bindless texture `B` whose `host_written` flips before submission
    ///   has its staged CPU upload skipped so host-written contents are kept;
    /// - a table-bound texture `C` (`Step::Texture`) uploads synchronously in
    ///   the very first submission without waiting for the worker.
    #[test]
    fn worker_upload_publishes_atomically_and_skips_host_written() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let _worker = crate::heap_worker::EnableForTest::new();
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 16, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let heap_iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &heap_iid, &mut heap),
            S_OK
        );
        let title_heap = crate::descriptor::heap(heap);
        let slot = |i: u64| title_heap.start + 32 * i;
        let heap_host = title_heap.host().expect("host view heap");

        let pool = crate::watch::tests::pool(2);
        let addr_a = pool as u64;
        let addr_b = (pool + PAGE_BYTES) as u64;
        // SAFETY: two dedicated pool pages.
        unsafe {
            std::ptr::write_bytes(addr_a as *mut u8, 0x33, PAGE_BYTES);
            std::ptr::write_bytes(addr_b as *mut u8, 0x77, PAGE_BYTES);
        }
        let placed_res = [3u32, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, LINEAR, 0, 0];
        let mut desc_a = [0u32; 16];
        (desc_a[0], desc_a[1], desc_a[2], desc_a[5]) = (28, 4, 0x1688, 1);
        (desc_a[10], desc_a[11]) = (addr_a as u32, (addr_a >> 32) as u32);
        let mut desc_b = desc_a;
        (desc_b[10], desc_b[11]) = (addr_b as u32, (addr_b >> 32) as u32);

        let src = resource(1, 256, 1, 0, 1);
        let dst = resource(1, 256, 1, 0, 1);
        let tex_c = resource(3, 4, 1, 28, LINEAR);
        let (src_bytes, _) = crate::resource::buffer_bytes(src).unwrap();
        let (dst_bytes, _) = crate::resource::buffer_bytes(dst).unwrap();
        let (c_bytes, c_desc) = crate::resource::texture_memory(tex_c).unwrap();
        let c_size = crate::resource::texture_layout(&c_desc).unwrap().planes[0]
            .layout
            .size as usize;
        // SAFETY: owned buffers/texture memory.
        unsafe {
            std::ptr::write_bytes(src_bytes, 0, 256);
            std::ptr::write_bytes(c_bytes.cast_mut(), 0x55, c_size);
        }

        let srv: [u32; 10] = [39, 1, 0x1688, 0, 0, 0, 64, 0, 1, 0];
        let uav: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        crate::descriptor::create_srv(null, src, &srv, slot(0));
        crate::descriptor::create_uav(null, dst, null, &uav, slot(1));
        crate::descriptor::create_placed_srv(null, &placed_res, &desc_a, slot(2));
        crate::descriptor::create_placed_srv(null, &placed_res, &desc_b, slot(3));
        assert!(
            !heap_host.kept(2) && !heap_host.kept(3),
            "placed views stay null before worker"
        );

        // Stage A and B on the worker pass, then flip B to `host_written` before submission.
        _worker.step_heap(title_heap);
        assert!(crate::heap_worker::has_ready());
        assert!(!heap_host.kept(2), "not published until Host::execute");
        let res_b = crate::resource::texture_at(addr_b, &placed_res).unwrap();
        let copy_b = crate::resource::made_copy(res_b).unwrap();
        let uploads_b_before = crate::texture::uploads(res_b);
        copy_b.host_written.store(true, Relaxed);

        // Also attach table-bound texture C synchronously on this list.
        let copy_c = crate::resource::host_copy(tex_c).unwrap();
        let (root, pso) = compile();
        let list = host.new_list().unwrap();
        crate::texture::upload(&list, tex_c, &copy_c.texture);
        dispatch_with_heap_table(&list, &heap_host.heap, heap_host.gpu(0), &root, &pso);
        list.defer_heap(&heap_host.viewed);
        list.close();
        host.execute(&[&list]);

        // A was published and read 0x33 in that exact submission.
        assert!(heap_host.kept(2), "slot 2 published at submission");
        let out = crate::shadow::find(dst_bytes as u64, 256).unwrap();
        let words = out.read_host(dst_bytes as u64, 4);
        assert_eq!(
            words,
            [0x33, 0x33, 0x33, 0x33],
            "shader saw A's uploaded texels"
        );
        // B's CPU upload was skipped because `host_written` flipped before submission.
        assert_eq!(
            crate::texture::uploads(res_b),
            uploads_b_before,
            "host_written texture upload was skipped"
        );
        // Table-bound texture C uploaded synchronously in the first submission.
        assert_eq!(
            crate::texture::uploads(tex_c),
            1,
            "table-bound texture uploaded synchronously"
        );

        crate::object::release_ref(heap);
        crate::object::release_ref(src);
        crate::object::release_ref(dst);
        crate::object::release_ref(tex_c);
        crate::watch::tests::free(pool);
    }

    /// Endpoint views separated by >256 KiB on a large buffer stay disjoint,
    /// preserve `hull_generation` across interior view edits (#613) while
    /// bumping it on hole fills or tail removals, shrink cleanly when the tail
    /// slot is cleared, and collapse to a single `(min, max)` envelope when
    /// `TARPON_DISJOINT_SPANS=0`.
    #[test]
    fn disjoint_intervals_skip_large_hole_preserve_interior_generation_and_gate() {
        const SIZE: usize = 2 << 20; // 2 MiB (> 256 KiB merge gap)
        let memory = vec![0u8; SIZE];
        let at = memory.as_ptr() as u64;
        crate::shadow::register(at as usize, at, SIZE as u64);
        let Some(copy) = crate::shadow::find(at, SIZE as u64) else {
            crate::shadow::unregister(at as usize, at);
            return; // no host GPU here
        };

        for (label, viewed) in [
            (
                "standard+disjoint",
                Viewed::with_options(false, false, true),
            ),
            (
                "census_fast+disjoint",
                Viewed::with_options(true, false, true),
            ),
            (
                "quick_maps+disjoint",
                Viewed::with_options(false, true, true),
            ),
            (
                "quick_maps+census_fast+disjoint",
                Viewed::with_options(true, true, true),
            ),
        ] {
            viewed.set_buffer_slot(1, Some((&copy, at, 4096, false)));
            viewed.set_buffer_slot(2, Some((&copy, at + 32 * 1024, 4096, false)));
            viewed.set_buffer_slot(3, Some((&copy, at + SIZE as u64 - 4096, 4096, false)));

            let mut emitted = Vec::new();
            refresh(&viewed, |_, a, l| emitted.push((a as u64 - at, l as u64)));
            emitted.sort_unstable();
            assert_eq!(
                emitted,
                vec![(0, 36 * 1024), (SIZE as u64 - 4096, 4096)],
                "{label}: middle hole must stay excluded"
            );
            {
                let inner = viewed.inner.lock().unwrap();
                assert_eq!(inner.hulls.len(), 1);
                assert_eq!(inner.hulls[0].hole_bytes, SIZE as u64 - 40 * 1024);
            }

            // Interior edit inside an existing span keeps hull_generation steady (#613).
            let gen_before_interior = viewed.hull_generation();
            viewed.set_buffer_slot(4, Some((&copy, at + 512, 1024, false)));
            assert_eq!(
                viewed.hull_generation(),
                gen_before_interior,
                "{label}: interior add must not bump hull_generation"
            );
            viewed.set_buffer_slot(4, None);
            assert_eq!(
                viewed.hull_generation(),
                gen_before_interior,
                "{label}: interior remove must not bump hull_generation"
            );

            // Adding a range inside the >256 KiB middle hole must bump hull_generation.
            viewed.set_buffer_slot(5, Some((&copy, at + (1 << 20), 4096, false)));
            assert!(
                viewed.hull_generation() > gen_before_interior,
                "{label}: range inside hole must bump hull_generation"
            );
            viewed.set_buffer_slot(5, None);

            // Clearing the tail slot shrinks back to just the head sub-interval.
            viewed.set_buffer_slot(3, None);
            let mut after = Vec::new();
            refresh(&viewed, |_, a, l| after.push((a as u64 - at, l as u64)));
            assert_eq!(
                after,
                vec![(0, 36 * 1024)],
                "{label}: shrinks on tail clear"
            );
            assert_eq!(viewed.inner.lock().unwrap().hulls[0].hole_bytes, 0);
        }

        // `TARPON_DISJOINT_SPANS=0` falls back to a single `(min, max)` envelope
        // and keeps interior edits generation-neutral.
        let flat = Viewed::with_disjoint_spans(true, false);
        flat.set_buffer_slot(1, Some((&copy, at, 4096, false)));
        flat.set_buffer_slot(2, Some((&copy, at + 32 * 1024, 4096, false)));
        flat.set_buffer_slot(3, Some((&copy, at + SIZE as u64 - 4096, 4096, false)));
        let flat_gen = flat.hull_generation();
        flat.set_buffer_slot(4, Some((&copy, at + (1 << 20), 4096, false)));
        assert_eq!(
            flat.hull_generation(),
            flat_gen,
            "single-envelope interior edit must keep hull_generation steady"
        );
        flat.set_buffer_slot(4, None);
        assert_eq!(flat.hull_generation(), flat_gen);
        let mut flat_emitted = Vec::new();
        refresh(&flat, |_, a, l| {
            flat_emitted.push((a as u64 - at, l as u64))
        });
        assert_eq!(
            flat_emitted,
            vec![(0, SIZE as u64)],
            "TARPON_DISJOINT_SPANS=0 must preserve single (min, max) envelope"
        );

        drop(flat);
        drop(copy);
        crate::shadow::unregister(at as usize, at);
    }

    /// A range added below the copy's first start but inside an already
    /// occupied 64 KiB page must still get a refresh span. Page buckets keep
    /// their widest bounds while any range touches the page, but spans are
    /// clamped to the copy's `(min, max)`, so after the low range leaves, the
    /// bucket can reach below the first start without any span holding it.
    #[test]
    fn disjoint_range_below_first_start_inside_old_page_bounds_is_covered() {
        const SIZE: usize = 1 << 20;
        let memory = vec![0u8; SIZE];
        let at = memory.as_ptr() as u64;
        crate::shadow::register(at as usize, at, SIZE as u64);
        let Some(copy) = crate::shadow::find(at, SIZE as u64) else {
            crate::shadow::unregister(at as usize, at);
            return; // no host GPU here
        };
        // First 64 KiB-aligned address inside the buffer, so all ranges share a page.
        let o = at.next_multiple_of(1 << CHUNK_SHIFT) - at;

        for disjoint in [true, false] {
            let viewed = Viewed::with_disjoint_spans(false, disjoint);
            viewed.set_buffer_slot(1, Some((&copy, at + o, 4096, false)));
            viewed.set_buffer_slot(2, Some((&copy, at + o + 32 * 1024, 4096, false)));
            let mut seen = Vec::new();
            refresh(&viewed, |_, a, l| seen.push((a as u64 - at, l as u64)));
            // The low range leaves: the first start moves up to the second range.
            viewed.set_buffer_slot(1, None);
            seen.clear();
            refresh(&viewed, |_, a, l| seen.push((a as u64 - at, l as u64)));
            assert_eq!(seen, vec![(o + 32 * 1024, 4096)], "disjoint={disjoint}");
            // A new range below the new first start, inside the old page bounds.
            viewed.set_buffer_slot(3, Some((&copy, at + o + 16 * 1024, 4096, false)));
            seen.clear();
            refresh(&viewed, |_, a, l| seen.push((a as u64 - at, l as u64)));
            let (from, to) = (o + 16 * 1024, o + 20 * 1024);
            assert!(
                seen.iter().any(|&(a, l)| a <= from && to <= a + l),
                "disjoint={disjoint}: new range {from:#x}..{to:#x} not refreshed, got {seen:x?}"
            );
        }

        drop(copy);
        crate::shadow::unregister(at as usize, at);
    }

    /// Evicting an unregistered shadow removes only its `k` associated slots in
    /// O(k) via `CopySpans::slots`, tracks slot reassignments without stale
    /// entries, and keeps live copies' slots and spans intact.
    #[test]
    fn dead_copy_eviction_targets_only_associated_slots() {
        let mem_live = vec![0u8; 0x10_000];
        let mem_dead = vec![0u8; 0x10_000];
        let at_live = mem_live.as_ptr() as u64;
        let at_dead = mem_dead.as_ptr() as u64;
        crate::shadow::register(at_live as usize, at_live, 0x10_000);
        crate::shadow::register(at_dead as usize, at_dead, 0x10_000);
        let (Some(live), Some(dead)) = (
            crate::shadow::find(at_live, 0x10_000),
            crate::shadow::find(at_dead, 0x10_000),
        ) else {
            crate::shadow::unregister(at_live as usize, at_live);
            crate::shadow::unregister(at_dead as usize, at_dead);
            return;
        };

        let viewed = Arc::new(Viewed::with_disjoint_spans(true, true));
        register(&viewed);

        // Place slots across a wide sparse index space.
        viewed.set_buffer_slot(10, Some((&live, at_live + 0x1000, 0x1000, false)));
        viewed.set_buffer_slot(500_000, Some((&dead, at_dead + 0x3000, 0x1000, false)));
        viewed.set_buffer_slot(900_000, Some((&dead, at_dead + 0x5000, 0x1000, false)));
        // Reassign slot 900_000 from `dead` to `live`: `dead` must keep only slot 500_000.
        viewed.set_buffer_slot(900_000, Some((&live, at_live + 0x7000, 0x1000, false)));

        let gen_before = viewed.hull_generation();
        let dead_ptr = Arc::as_ptr(&dead) as usize;
        drop(dead);
        // Unregistering `dead` invokes `bindless::forget_shadow(dead_ptr)` in O(k).
        crate::shadow::unregister(at_dead as usize, at_dead);

        assert!(
            viewed.hull_generation() > gen_before,
            "evicting a dead copy must bump hull_generation"
        );
        {
            let inner = viewed.inner.lock().unwrap();
            assert!(!inner.slots.contains_key(&500_000), "dead slot evicted");
            assert!(inner.slots.contains_key(&10), "live slot 10 preserved");
            assert!(
                inner.slots.contains_key(&900_000),
                "reassigned slot 900_000 preserved"
            );
            assert_eq!(inner.hulls.len(), 1);
            assert!(!inner.hull_pos.contains_key(&(dead_ptr, false)));
            let mut live_slots: Vec<u32> = inner.hulls[0].slots.iter().collect();
            live_slots.sort_unstable();
            assert_eq!(live_slots, vec![10, 900_000]);
        }

        drop(viewed);
        drop(live);
        crate::shadow::unregister(at_live as usize, at_live);
    }

    /// The cached walk keeps one entry per texture the heap views, whatever
    /// the number of slots viewing it, and drops it with its last slot or
    /// when the title releases it.
    #[test]
    fn the_cached_walk_follows_the_textures_viewed() {
        let mut inner = Inner::new(false, false, false);
        inner.walk = Some(Walk::default());
        let walked = |inner: &Inner| {
            let w = inner.walk.as_ref().unwrap();
            for (i, e) in w.entries.iter().enumerate() {
                assert_eq!(
                    w.at[&e.resource], i as u32,
                    "the index names each entry's place"
                );
            }
            assert_eq!(w.at.len(), w.entries.len());
            let mut r: Vec<usize> = w.entries.iter().map(|e| e.resource).collect();
            r.sort_unstable();
            r
        };
        let (a, b, c) = (0x1000usize, 0x2000usize, 0x3000usize);
        inner.count(Some(0), &Seen::Texture(a), true);
        inner.count(Some(1), &Seen::Texture(a), true);
        inner.count(Some(2), &Seen::Texture(b), true);
        inner.count(Some(3), &Seen::Texture(c), true);
        assert_eq!(walked(&inner), vec![a, b, c]);
        // One of two slots viewing `a` goes: `a` stays.
        inner.count(Some(0), &Seen::Texture(a), false);
        assert_eq!(walked(&inner), vec![a, b, c]);
        // Its last slot goes: so does `a` (an entry moves into its place).
        inner.count(Some(1), &Seen::Texture(a), false);
        assert_eq!(walked(&inner), vec![b, c]);
        // The title releases `b`.
        inner.forget(b);
        assert_eq!(walked(&inner), vec![c]);
        assert_eq!(inner.textures.keys().copied().collect::<Vec<_>>(), vec![c]);
        // Viewed again after it went: walked again.
        inner.count(Some(4), &Seen::Texture(a), true);
        assert_eq!(walked(&inner), vec![a, c]);
    }

    /// A shader-visible view heap of `slots` slots (tests).
    fn view_heap(slots: u32) -> This {
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, slots, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
            S_OK
        );
        heap
    }

    /// The cached walk brings a texture up once, passes it by while clean,
    /// brings it up again when the title writes it, and keeps nothing of it
    /// once eviction gave it up (its views go with it, `descriptor::evict`;
    /// the walk holds no texture alive).
    #[test]
    fn the_cached_walk_uploads_changed_textures_and_lets_given_up_ones_go() {
        let _serial = crate::heap_worker::serial();
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        let heap = view_heap(4);
        let title_heap = crate::descriptor::heap(heap);
        // In write-watched memory, as the title's textures are (tracked),
        // left allocated (`resource::texture_at` keeps a texture per
        // address for the process), of a size no other test makes.
        let tex = resource_at(crate::watch::tests::pool(1), 3, 20, 1, 28, LINEAR);
        let (bytes, desc) = crate::resource::texture_memory(tex).unwrap();
        let size = crate::resource::texture_layout(&desc).unwrap().planes[0]
            .layout
            .size as usize;
        // SAFETY: the texture's own memory.
        unsafe { std::ptr::write_bytes(bytes.cast_mut(), 0x21, size) };
        crate::descriptor::create_srv(std::ptr::null(), tex, std::ptr::null(), title_heap.start);
        let heap_host = title_heap.host().expect("a host view heap");
        let viewed = heap_host.viewed.clone();
        viewed.cache_walk(true);
        let walk = || uploads(std::slice::from_ref(&viewed), &[]).is_some();
        let first = crate::resource::made_copy(tex).expect("made for its view");
        first.stamp();
        // The first walk brings it up; the next finds nothing changed.
        assert!(walk(), "first upload");
        assert_eq!(crate::texture::uploads(tex), 1);
        assert!(!walk(), "clean: nothing to bring up");
        // The title writes it: brought up again.
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(bytes.cast_mut(), 0x42, size) };
        first.stamp();
        assert!(walk(), "written: brought up");
        assert_eq!(crate::texture::uploads(tex), 2);
        {
            let inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
            let e = &inner.walk.as_ref().unwrap().entries[0];
            assert!(
                e.clean.is_some(),
                "a tracked texture's clean marks are kept"
            );
            assert!(e.copy.is_some() && e.staging.is_some());
        }
        // Given up: its views go with it (`descriptor::evict`), and the walk
        // with them; what it found of the texture is let go either way.
        drop(first);
        if !crate::resource::give_up_now(tex) {
            return; // eviction keeps it on this host
        }
        assert!(crate::resource::made_copy(tex).is_none());
        assert!(!walk(), "nothing made: nothing to bring up");
        {
            let inner = viewed.inner.lock().unwrap_or_else(|e| e.into_inner());
            let walk = inner.walk.as_ref().unwrap();
            assert!(
                walk.entries
                    .iter()
                    .all(|e| e.copy.is_none() && e.staging.is_none() && e.clean.is_none()),
                "nothing of the texture given up is kept"
            );
        }
        crate::object::release_ref(tex);
        crate::object::release_ref(heap);
    }

    /// Time of one submission's walk over a heap viewing 2,048 textures
    /// that have not changed, with and without the cached walk: run by
    /// name under Wine, `--release --ignored --nocapture`.
    #[test]
    #[ignore = "a measurement: run by name"]
    fn bench_heap_texture_walk() {
        let _serial = crate::heap_worker::serial();
        if crate::host::host().is_none() {
            return;
        }
        const N: u32 = 2048;
        const CALLS: u32 = 200;
        let heap = view_heap(N);
        let title_heap = crate::descriptor::heap(heap);
        // Tracked, as the title's textures in its pools: 64 a page (left
        // allocated, as `resource::texture_at` keeps them).
        let pool = crate::watch::tests::pool(N as usize / 64);
        let textures: Vec<This> = (0..N)
            .map(|i| {
                let tex = resource_at(pool + 1024 * i as usize, 3, 28, 1, 28, LINEAR);
                let slot = title_heap.start + 32 * u64::from(i);
                crate::descriptor::create_srv(std::ptr::null(), tex, std::ptr::null(), slot);
                tex
            })
            .collect();
        let heap_host = title_heap.host().expect("a host view heap");
        let viewed = heap_host.viewed.clone();
        let time = |label: &str| {
            for &t in &textures {
                crate::resource::made_copy(t)
                    .expect("made for its view")
                    .stamp();
            }
            // The first walk brings every texture up (and fills the walk's
            // entries); the rest find them unchanged.
            drop(uploads(std::slice::from_ref(&viewed), &[]));
            let t = std::time::Instant::now();
            for _ in 0..CALLS {
                assert!(uploads(std::slice::from_ref(&viewed), &[]).is_none());
            }
            let us = t.elapsed().as_secs_f64() * 1e6 / f64::from(CALLS);
            let ns = us * 1e3 / f64::from(N);
            eprintln!("{label}: {us:.1} us a submission, {ns:.1} ns a texture");
            us
        };
        viewed.cache_walk(false);
        let plain = time("walk without the cache");
        viewed.cache_walk(true);
        let cached = time("cached walk");
        eprintln!("cached walk {:.1}x faster", plain / cached);
    }

    /// Aliased read-only shadows skip incremental span bookkeeping
    /// (`track_spans = false`), update same-shadow slots in place, report
    /// exact spans to `ranges()`, evict cleanly via `forget_copy`, and emit
    /// only live widened SRV ranges in `refresh()` (pruning dropped widened
    /// views back to `clean() == true`).
    #[test]
    fn aliased_readonly_spans_stay_lazy_update_in_place_and_refresh_widened_only() {
        use crate::backend::HostMemory;

        let Some(host) = crate::host::host() else {
            return;
        };
        const SIZE: usize = 1 << 20; // 1 MiB (> 256 KiB merge gap)
        let backing = vec![0u8; SIZE];
        let base = backing.as_ptr() as u64;
        let (buf, data) = host.shared_buffer(SIZE as u64).unwrap();
        // SAFETY: live D3D12 buffer owned by `buf`.
        let gpu = unsafe { buf.GetGPUVirtualAddress() };
        let shadow = Shadow::new_aliased(buf, data, gpu, base, SIZE as u64, 0);
        assert!(shadow.is_aliased() && shadow.clean());

        let viewed = Viewed::with_options(true, true, true);
        let e0 = Some(Seen::Buffer(shadow.clone(), base + 0x1000, 0x1000, false));
        let e1 = Some(Seen::Buffer(shadow.clone(), base + 0x8_0000, 0x1000, false));
        let mut retry = Vec::new();
        viewed.set_batch_resolved::<false>(
            &[
                (10, BatchUpdate::TestResolved(&e0)),
                (20, BatchUpdate::TestResolved(&e1)),
            ],
            &mut retry,
        );
        assert!(retry.is_empty());

        // Overwrite slot 20 in place with a different offset on the same shadow.
        let e1_moved = Some(Seen::Buffer(shadow.clone(), base + 0xA_0000, 0x2000, false));
        viewed
            .set_batch_resolved::<false>(&[(20, BatchUpdate::TestResolved(&e1_moved))], &mut retry);
        {
            let inner = viewed.inner.lock().unwrap();
            assert_eq!(inner.hulls.len(), 1);
            assert!(
                !inner.hulls[0].track_spans,
                "aliased read-only shadow must stay lazy"
            );
            assert!(inner.hulls[0].chunks.is_empty());
        }

        // `ranges()` computes exact disjoint spans without turning off laziness.
        let mut got_ranges: Vec<(u64, u64)> = viewed
            .ranges()
            .into_iter()
            .map(|(_, a, l, _, _)| (a - base, l))
            .collect();
        got_ranges.sort_unstable();
        assert_eq!(got_ranges, vec![(0x1000, 0x1000), (0xA_0000, 0x2000)]);
        assert!(
            !viewed.inner.lock().unwrap().hulls[0].track_spans,
            "snapshot_spans must preserve lazy mode"
        );

        // Clean aliased shadow emits nothing in `refresh()`.
        let mut refreshed = Vec::new();
        refresh(&viewed, |_, a, l| {
            refreshed.push((a as u64 - base, l as u64))
        });
        assert!(refreshed.is_empty());

        // Creating a widened SRV makes `shadow.clean()` false: `refresh()` must
        // emit only the live widened range while keeping `track_spans == false`.
        let widened = shadow.widened(base + 0x1000, 120, 0).expect("widened SRV");
        assert!(!shadow.clean());
        refresh(&viewed, |_, a, l| {
            refreshed.push((a as u64 - base, l as u64))
        });
        assert_eq!(refreshed, vec![(0x1000, 120)]);
        assert!(
            !viewed.inner.lock().unwrap().hulls[0].track_spans,
            "widened aliased shadow must still skip per-slot span B-trees"
        );

        // Dropping the last widened view prunes it and restores `clean() == true`.
        drop(widened);
        refreshed.clear();
        refresh(&viewed, |_, a, l| {
            refreshed.push((a as u64 - base, l as u64))
        });
        assert!(refreshed.is_empty());
        assert!(
            shadow.clean(),
            "dropping last widened view restores clean()"
        );

        // Also verify `forget_copy` evicts all slots of a lazy aliased shadow.
        let (buf2, data2) = host.shared_buffer(0x10000).unwrap();
        // SAFETY: live D3D12 buffer owned by `buf2`.
        let gpu2 = unsafe { buf2.GetGPUVirtualAddress() };
        let lazy_shadow = Shadow::new_aliased(buf2, data2, gpu2, base, 0x10000, 0);
        let viewed2 = Viewed::with_options(true, true, true);
        viewed2.set_buffer_slot(5, Some((&lazy_shadow, base, 0x1000, false)));
        viewed2.set_buffer_slot(9000, Some((&lazy_shadow, base + 0x2000, 0x1000, false)));
        {
            let mut inner = viewed2.inner.lock().unwrap();
            assert!(!inner.hulls[0].track_spans);
            let (_, hulls_changed) = inner.forget_copy(Arc::as_ptr(&lazy_shadow) as usize);
            assert!(hulls_changed);
            assert!(inner.hulls.is_empty());
            assert!(!inner.slots.contains_key(&5));
            assert!(!inner.slots.contains_key(&9000));
        }
    }

    /// Texture slot tracking promotes from inline `SmallVec` to paged `SlotBits`
    /// above `SlotSet::INLINE` and clears every slot when `forget` runs.
    #[test]
    fn texture_slot_set_promotes_and_forgets_all_slots() {
        let mut inner = Inner::new(false, true, true);
        inner.walk = Some(Walk::default());
        let tex = 0xDEAD_BEEF_usize;
        let count = (SlotSet::INLINE + 16) as u32;
        for i in 0..count {
            let slot = i * 513 + 7;
            inner.apply_slot(slot, Some(Cow::Owned(Seen::Texture(tex))), None);
        }
        assert_eq!(inner.textures[&tex].len(), count as usize);
        assert!(matches!(inner.textures[&tex], SlotSet::Many(_)));
        // Overwriting an existing texture slot with the same texture stays intact.
        inner.apply_slot(7, Some(Cow::Owned(Seen::Texture(tex))), None);
        assert_eq!(inner.textures[&tex].len(), count as usize);
        // Clearing a couple slots leaves the texture active.
        inner.apply_slot(7, None, None);
        assert_eq!(inner.textures[&tex].len(), (count - 1) as usize);
        // Releasing the texture forgets every remaining slot.
        inner.forget(tex);
        assert!(!inner.textures.contains_key(&tex));
        assert!(inner.walk.as_ref().unwrap().entries.is_empty());
        for i in 0..count {
            let slot = i * 513 + 7;
            assert!(!inner.slots.contains_key(&slot));
        }
    }

    #[cfg(windows)]
    #[test]
    fn refresh_slots_dirty_hull_filter_matches_none_single_and_multiple_dirty_shadows() {
        use crate::backend::HostMemory;
        let Some(host) = crate::host::host() else {
            return;
        };
        let (buf_a, data_a) = host.shared_buffer(0x10000).unwrap();
        let (buf_b, data_b) = host.shared_buffer(0x10000).unwrap();
        // SAFETY: live D3D12 buffers owned by `buf_a` and `buf_b`.
        let (gpu_a, gpu_b) =
            unsafe { (buf_a.GetGPUVirtualAddress(), buf_b.GetGPUVirtualAddress()) };
        let clean_a = Shadow::new_aliased(buf_a, data_a, gpu_a, 0x3000_0000, 0x10000, 0);
        let clean_b = Shadow::new_aliased(buf_b, data_b, gpu_b, 0x4000_0000, 0x10000, 0);
        let viewed = Viewed::with_options(true, true, true);
        for i in 0..10u32 {
            viewed.set_buffer_slot(
                i,
                Some((&clean_a, 0x3000_0000 + u64::from(i) * 256, 256, false)),
            );
        }
        viewed.set_buffer_slot(10, Some((&clean_b, 0x4000_0000, 256, false)));

        // All shadows clean -> DirtyHullFilter::None and zero refreshes emitted.
        assert_eq!(
            viewed.inner.lock().unwrap().dirty_hull_filter(),
            DirtyHullFilter::None
        );
        let indices: Vec<u32> = (0..12).collect();
        let mut emitted = Vec::new();
        refresh_slots(&viewed, &indices, |s, a, l| {
            emitted.push((Arc::as_ptr(s) as usize, a, l));
        });
        assert!(emitted.is_empty());

        // Make `clean_a` dirty via a widened SRV -> DirtyHullFilter::Single(clean_a).
        let w_a = clean_a
            .widened(0x3000_0000, 12 * 16, 0x3f80_0000)
            .expect("widened view on clean_a");
        assert_eq!(
            viewed.inner.lock().unwrap().dirty_hull_filter(),
            DirtyHullFilter::Single(Arc::as_ptr(&clean_a) as usize)
        );
        refresh_slots(&viewed, &indices, |s, a, l| {
            emitted.push((Arc::as_ptr(s) as usize, a, l));
        });
        assert_eq!(emitted.len(), 10);
        assert!(
            emitted
                .iter()
                .all(|&(p, _, _)| p == Arc::as_ptr(&clean_a) as usize)
        );

        // Make `clean_b` dirty too -> DirtyHullFilter::Multiple, both emitted.
        let w_b = clean_b
            .widened(0x4000_0000, 12 * 16, 0x3f80_0000)
            .expect("widened view on clean_b");
        assert_eq!(
            viewed.inner.lock().unwrap().dirty_hull_filter(),
            DirtyHullFilter::Multiple
        );
        emitted.clear();
        refresh_slots(&viewed, &indices, |s, a, l| {
            emitted.push((Arc::as_ptr(s) as usize, a, l));
        });
        assert_eq!(emitted.len(), 11);
        drop((w_a, w_b));
    }

    #[cfg(windows)]
    #[test]
    fn set_batch_resolved_handles_clear_quick_and_hull_eviction_with_cache() {
        use crate::backend::HostMemory;
        let Some(host) = crate::host::host() else {
            return;
        };
        let (buf_a, data_a) = host.shared_buffer(0x10000).unwrap();
        let (buf_b, data_b) = host.shared_buffer(0x10000).unwrap();
        // SAFETY: live D3D12 buffers owned by `buf_a` and `buf_b`.
        let (gpu_a, gpu_b) =
            unsafe { (buf_a.GetGPUVirtualAddress(), buf_b.GetGPUVirtualAddress()) };
        let a = Shadow::new_aliased(buf_a, data_a, gpu_a, 0x1000_0000, 0x10000, 0);
        let b = Shadow::new_aliased(buf_b, data_b, gpu_b, 0x2000_0000, 0x10000, 0);
        let viewed = Viewed::with_options(true, true, true);
        let seen_a = Some(Seen::Buffer(a.clone(), 0x1000_0000, 0x1000, false));
        let seen_b1 = Some(Seen::Buffer(b.clone(), 0x2000_0000, 0x1000, false));
        let seen_b2 = Some(Seen::Buffer(b.clone(), 0x2000_2000, 0x1000, false));
        // These entries are already resolved. Other tests can advance the
        // global lookup epoch while this test exercises the hull cache.
        let mut retry = Vec::new();
        viewed.set_batch_resolved::<true>(
            &[
                (0, BatchUpdate::TestResolved(&seen_a)),
                (1, BatchUpdate::TestResolved(&seen_b1)),
                (2, BatchUpdate::TestResolved(&seen_b1)),
            ],
            &mut retry,
        );
        assert!(retry.is_empty());

        // Clear slot 0 (removes hull 0 via swap_remove, moving `b` to index 0),
        // then mutate slot 1 in place on `b`, clear slot 2 on `b`, and replace
        // slot 1 with `a` — all inside one batch sharing `HullCache`.
        viewed.set_batch_resolved::<true>(
            &[
                (0, BatchUpdate::Clear),
                (1, BatchUpdate::TestResolved(&seen_b2)),
                (2, BatchUpdate::Clear),
                (1, BatchUpdate::TestResolved(&seen_a)),
            ],
            &mut retry,
        );
        assert!(retry.is_empty());
        assert_eq!(viewed.range_at(0), None);
        assert_eq!(
            viewed.range_at(1),
            Some((Arc::as_ptr(&a) as usize, 0x1000_0000, 0x1000, false))
        );
        assert_eq!(viewed.range_at(2), None);
        let inner = viewed.inner.lock().unwrap();
        assert_eq!(inner.hulls.len(), 1);
        assert!(Arc::ptr_eq(&inner.hulls[0].shadow, &a));
    }

    /// An untracked plain-memory shadow (never clean), viewed by slot 0.
    /// Registers it as the heap-buffer tests do; `None` when the process has no
    /// shadow table for it.
    fn untracked_viewed() -> Option<(Arc<Viewed>, usize, u64)> {
        let mem = vec![0u8; 0x1000].leak();
        let at = mem.as_ptr() as u64;
        crate::shadow::register(at as usize, at, 0x1000);
        let shadow = crate::shadow::find(at, 0x1000)?;
        let viewed = Arc::new(Viewed::default());
        viewed.set_buffer_slot(0, Some((&shadow, at, 128, false)));
        Some((viewed, at as usize, at))
    }

    /// Runs `f` on a thread and fails if it does not return within 5 s (a
    /// hung thread is left behind: the test then fails).
    fn returns_within_5s(f: impl FnOnce() + Send + 'static) {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            f();
            let _ = tx.send(());
        });
        rx.recv_timeout(std::time::Duration::from_secs(5))
            .expect("refresh deadlocked on the Viewed lock");
    }

    /// `add` may land a flight, which calls `Viewed::set` on the heap being
    /// refreshed: `refresh` must not hold the heap lock while it calls `add`.
    #[test]
    fn refresh_calls_add_without_the_heap_lock() {
        let Some((viewed, _, at)) = untracked_viewed() else {
            return;
        };
        returns_within_5s(move || {
            let mut seen = Vec::new();
            let v = viewed.clone();
            refresh(&viewed, |_, a, l| {
                assert!(!in_viewed_lock());
                seen.push((a, l));
                v.set(0, None, false);
            });
            assert_eq!(seen, [(at as usize, 128)]);
            // The `set` cleared the slot: the next refresh adds nothing.
            let mut again = 0;
            refresh(&viewed, |_, _, _| again += 1);
            assert_eq!(again, 0);
        });
    }

    /// The same for `refresh_slots` (and its recording form).
    #[test]
    fn refresh_slots_calls_add_without_the_heap_lock() {
        let Some((viewed, _, at)) = untracked_viewed() else {
            return;
        };
        returns_within_5s(move || {
            let mut seen = Vec::new();
            let v = viewed.clone();
            refresh_slots(&viewed, &[0], |_, a, l| {
                assert!(!in_viewed_lock());
                seen.push((a, l));
                v.set(0, None, false);
            });
            assert_eq!(seen, [(at as usize, 128)]);
        });
        let Some((viewed, _, at)) = untracked_viewed() else {
            return;
        };
        returns_within_5s(move || {
            let mut seen = Vec::new();
            let mut record = Vec::new();
            let v = viewed.clone();
            refresh_slots_recording(
                &viewed,
                &[0],
                |_, a, l| {
                    seen.push((a, l));
                    v.set(0, None, false);
                },
                Some(&mut record),
            );
            assert_eq!(seen, [(at as usize, 128)]);
            assert_eq!(record.len(), 1);
        });
    }
}
