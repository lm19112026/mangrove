//! Host descriptors carried across heap syncs (`MANGROVE_VIEW_CACHE=1`, off
//! by default; `design-view-cache-2026-12-05.md` in the notes).
//!
//! A title slot's record names one entry of the views table, which holds
//! every distinct view once (constant and placed views inline in the
//! record), and the entry's generation changes when the title releases what
//! it views. So a record key (`generation << 32 | view`) stands for one full
//! description: resource or memory range, format, dimension, mips and
//! slices. In the world the title writes the same records into other slots
//! from one sync to the next (55,000 slots a frame were created or copied
//! within a sync on the prison bench, mt627), and each sync made them again
//! from their description: the views looked up and prepared (61 ms a frame
//! summed over the sync threads) and 18,000 descriptors created (12 ms).
//!
//! Here a descriptor made for a record key is kept in a CPU-only heap of
//! ours, with what the slot holds beside it (`Kept`), its mark, view stride
//! and whether it views a texture. A later sync with the same record key
//! copies it instead of preparing and creating, if its stamp still holds:
//! - a view of buffer memory (constant buffers, buffer views, placed
//!   buffers): the shadow lookup epoch when it was made
//!   (`crate::shadow::lookup_epoch`, the rule quick syncs' resolved buffers
//!   follow): any buffer, alias or loose window registered or released, or
//!   direct memory moved, and it is made again;
//! - a view of a texture: the very host texture it was made from
//!   (`crate::resource::host_copy`, compared by identity): a texture given
//!   up and made again is another one;
//! - a sampler: nothing (a description only).
//!
//! Placed textures (left null for draws, made on first read) and fresh
//! textures held for `MANGROVE_SHOW_AFTER` are never kept, nor a view whose
//! make failed. The record key's generation is checked by the sync itself
//! (`view_gen_current`); keys whose generation went stale are dropped once a
//! frame, so the cache never keeps a released resource alive past a frame.
//!
//! With `MANGROVE_VIEW_CACHE_REVALIDATE=1` a kept buffer view whose epoch
//! moved is not dropped at once: the view is resolved again
//! (`quick::resolve`, what made it) and if it comes out on the same shadow
//! buffer, widened copy and descriptor as the kept one's [`Proof`], the
//! kept descriptor is exact still and its stamp moves to the new epoch. Any
//! buffer registered or released elsewhere moves the epoch; only what the
//! view's own address range resolves to decides here.
//!
//! A hit is copied into the batch's own staging slot at once, under the
//! cache's lock: another sync part may evict and reuse the cache slot before
//! the batch's queued copies run.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

use super::{Kept, is_placed_texture, is_sampler, quick};
use crate::backend::{DescriptorHeapKind, HostDescriptors};
use crate::descriptor::View;

/// Slots a cache holds when `MANGROVE_VIEW_CACHE=1` names no number.
const DEFAULT_SLOTS: u32 = 16_384;

/// `MANGROVE_VIEW_CACHE`: `1` (or `on`) is [`DEFAULT_SLOTS`] slots per heap
/// kind, a number above 0 that many (at most 1 << 20); anything else off.
pub(super) fn slots_from(value: Option<&str>) -> u32 {
    match value.map(str::trim) {
        Some("1") | Some("on") => DEFAULT_SLOTS,
        Some(n) => n
            .parse::<u32>()
            .ok()
            .filter(|&n| n > 1)
            .map_or(0, |n| n.min(1 << 20)),
        None => 0,
    }
}

/// The slots per heap kind, 0 while off. Read once.
pub(super) fn slots() -> u32 {
    #[cfg(test)]
    if let Some(n) = TEST_SLOTS.with(std::cell::Cell::get) {
        return n;
    }
    static SLOTS: OnceLock<u32> = OnceLock::new();
    *SLOTS.get_or_init(|| {
        let n = slots_from(std::env::var("MANGROVE_VIEW_CACHE").ok().as_deref());
        if n != 0 {
            tracing::info!(
                slots = n,
                "heap syncs carry descriptors across syncs by record (MANGROVE_VIEW_CACHE)"
            );
        }
        n
    })
}

#[cfg(test)]
thread_local! {
    static TEST_SLOTS: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Sets this thread's cache size for a test (`None`: the switch).
#[cfg(test)]
pub(super) fn set_test_slots(n: Option<u32>) {
    TEST_SLOTS.with(|c| c.set(n));
}

/// Whether the cache is on.
pub(super) fn on() -> bool {
    slots() != 0
}

/// What a kept descriptor was made from, and must still be, to be copied.
#[derive(Clone)]
pub(super) enum Stamp {
    /// The shadow lookup epoch it was made under.
    Epoch(u64),
    /// The host texture it was made from.
    Texture(Arc<crate::resource::HostTexture>),
    /// Nothing: a sampler.
    None,
}

impl Stamp {
    fn holds(&self, now: &Stamp) -> bool {
        match (self, now) {
            (Stamp::Epoch(a), Stamp::Epoch(b)) => a == b,
            (Stamp::Texture(a), Stamp::Texture(b)) => Arc::ptr_eq(a, b),
            (Stamp::None, Stamp::None) => true,
            _ => false,
        }
    }
}

/// The resource a view of a title resource views, if it is one.
fn resource_of(view: &View) -> Option<usize> {
    match view {
        View::Shader(r, _) | View::Unordered(r, _, _) => Some(*r),
        _ => None,
    }
}

/// The stamp `view` has now, or `None` where a view of it is never kept
/// (placed textures, fresh textures held for `MANGROVE_SHOW_AFTER`).
pub(super) fn stamp_now(view: &View) -> Option<Stamp> {
    if is_sampler(view) {
        return Some(Stamp::None);
    }
    if is_placed_texture(view) {
        return None;
    }
    if let Some(r) = resource_of(view)
        && let Some(copy) = crate::resource::host_copy(r as crate::object::This)
    {
        if super::show_after() && copy.fresh() {
            return None;
        }
        return Some(Stamp::Texture(copy));
    }
    if let Some(r) = resource_of(view)
        && crate::resource::texture_memory(r as crate::object::This).is_some()
    {
        // A texture whose host copy is not made yet: made by the sync's
        // preparation, kept from the next sync on.
        return None;
    }
    Some(Stamp::Epoch(crate::shadow::lookup_epoch()))
}

/// What a buffer view's descriptor was made from beyond its record: the
/// shadow found for its range, whether it is the view's own, the widened
/// copy and the host buffer ([`quick::ResolvedBuffer::proof`]). The same
/// resolution again gives the same descriptor.
#[derive(Clone)]
pub(super) struct Proof {
    pub(super) shadow: Arc<crate::shadow::Shadow>,
    pub(super) own: bool,
    pub(super) widened: Option<Arc<crate::shadow::Widened>>,
    pub(super) buffer: ID3D12Resource,
}

/// `MANGROVE_VIEW_CACHE_REVALIDATE=1` (with the cache on): see the module
/// documentation.
pub(super) fn revalidate() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_REVALIDATE.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on()
            && matches!(
                std::env::var("MANGROVE_VIEW_CACHE_REVALIDATE").as_deref(),
                Ok("1" | "on")
            );
        if on {
            tracing::info!(
                "kept buffer views whose epoch moved are resolved again, kept if the same (MANGROVE_VIEW_CACHE_REVALIDATE)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    static TEST_REVALIDATE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Sets this thread's revalidation for a test (`None`: the switch).
#[cfg(test)]
pub(super) fn set_test_revalidate(on: Option<bool>) {
    TEST_REVALIDATE.with(|c| c.set(on));
}

/// `MANGROVE_VIEW_CACHE_EVICT=clock` (off by default: oldest kept first): a
/// full cache gives a key that was copied since it was kept a second chance
/// (its mark is cleared and it goes to the back) before it lets it go, so
/// the keys the title writes again from one sync to the next stay and the
/// ones written once go. (A 1 << 20 slot cache holds 32 MiB of CPU
/// descriptors beside about 100 bytes of table a key.)
pub(super) fn evict_clock() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_CLOCK.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on()
            && matches!(
                std::env::var("MANGROVE_VIEW_CACHE_EVICT").as_deref(),
                Ok("clock")
            );
        if on {
            tracing::info!("the view cache gives kept keys that were copied a second chance (MANGROVE_VIEW_CACHE_EVICT=clock)");
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    static TEST_CLOCK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Sets this thread's eviction for a test (`None`: the switch).
#[cfg(test)]
pub(super) fn set_test_clock(on: Option<bool>) {
    TEST_CLOCK.with(|c| c.set(on));
}

/// What a hit gives the batch.
pub(super) struct Hit {
    pub(super) kept: Option<Kept>,
    pub(super) mark: Option<(u32, u32)>,
    pub(super) stride: u32,
    pub(super) is_tex: bool,
}

struct Entry {
    slot: u32,
    kept: Option<Kept>,
    mark: Option<(u32, u32)>,
    stride: u32,
    is_tex: bool,
    stamp: Stamp,
    proof: Option<Proof>,
    /// Copied since it was kept or last given its second chance.
    touched: bool,
}

struct Table {
    entries: HashMap<u64, Entry>,
    /// Keys in the order they were kept: the oldest goes first when full.
    order: VecDeque<u64>,
    free: Vec<u32>,
    /// The frame (`crate::frame::current`) stale keys were last dropped in.
    swept: u64,
}

/// One heap kind's cache: its CPU-only heap and its table.
pub(super) struct Cache {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: u32,
    kind: DescriptorHeapKind,
    table: Mutex<Table>,
}

// SAFETY: D3D12 descriptor heaps are free-threaded; the table is behind its lock.
unsafe impl Send for Cache {}
// SAFETY: as above.
unsafe impl Sync for Cache {}

/// Counters for the frame line, since the last one: unique record keys
/// copied from the cache, kept, missed (absent, stale stamp), dropped as
/// released, and slots the hits served.
pub(super) static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(super) const HITS: usize = 0;
pub(super) const KEPT: usize = 1;
pub(super) const ABSENT: usize = 2;
pub(super) const STALE: usize = 3;
pub(super) const RELEASED: usize = 4;
pub(super) const SERVED: usize = 5;
/// Kept buffer views whose epoch moved and that resolved the same again.
pub(super) const REVALIDATED: usize = 6;
/// Absent keys that were kept before and evicted since (the rest of the
/// absent ones were never kept: a record seen the first time).
pub(super) const EVICTED: usize = 7;

/// Record keys ever kept, as a Bloom filter (two hashes over 4 Mibit; stats
/// only: it says whether an absent key is new or was evicted).
static SEEN: OnceLock<Box<[AtomicU64]>> = OnceLock::new();

fn seen_bits(key: u64) -> [(usize, u64); 2] {
    let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let a = (h >> 40) as usize & ((1 << 22) - 1);
    let b = (h.rotate_left(21) >> 40) as usize & ((1 << 22) - 1);
    [(a / 64, 1 << (a % 64)), (b / 64, 1 << (b % 64))]
}

fn seen_set(key: u64) {
    let words = SEEN.get_or_init(|| (0..1 << 16).map(|_| AtomicU64::new(0)).collect());
    for (w, m) in seen_bits(key) {
        words[w].fetch_or(m, Ordering::Relaxed);
    }
}

fn seen_before(key: u64) -> bool {
    SEEN.get().is_some_and(|words| {
        seen_bits(key)
            .iter()
            .all(|&(w, m)| words[w].load(Ordering::Relaxed) & m != 0)
    })
}

pub(super) fn stat(i: usize, n: u64) {
    STATS[i].fetch_add(n, Ordering::Relaxed);
}

impl Cache {
    /// The cache of the sampler heaps' kind (`sampler`) or the views', made
    /// on first use; `None` while off or if its heap cannot be made.
    pub(super) fn of(sampler: bool) -> Option<&'static Cache> {
        static VIEWS: OnceLock<Option<Cache>> = OnceLock::new();
        static SAMPLERS: OnceLock<Option<Cache>> = OnceLock::new();
        if !on() {
            return None;
        }
        let cell = if sampler { &SAMPLERS } else { &VIEWS };
        cell.get_or_init(|| Cache::new(sampler, slots())).as_ref()
    }

    pub(super) fn new(sampler: bool, slots: u32) -> Option<Cache> {
        let host = crate::host::host()?;
        let kind = if sampler {
            DescriptorHeapKind::Sampler
        } else {
            DescriptorHeapKind::Resource
        };
        // Sampler heaps hold at most 2048 descriptors.
        let slots = if sampler { slots.min(2048) } else { slots };
        let heap = host.create_descriptor_heap(kind, slots, false).ok()?;
        // SAFETY: a live heap.
        let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        Some(Cache {
            _heap: heap,
            start,
            step: host.descriptor_increment(kind),
            kind,
            table: Mutex::new(Table {
                entries: HashMap::new(),
                order: VecDeque::new(),
                free: (0..slots).rev().collect(),
                // Nothing to drop yet: the first sweep comes with the next frame.
                swept: crate::frame::current(),
            }),
        })
    }

    fn cpu(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + slot as usize * self.step as usize,
        }
    }

    fn table(&self) -> std::sync::MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Once a frame: drops the keys whose views the title released.
    fn sweep(&self, t: &mut Table) {
        let frame = crate::frame::current();
        if t.swept == frame {
            return;
        }
        t.swept = frame;
        let released: Vec<u64> = t
            .entries
            .keys()
            .copied()
            .filter(|&key| !crate::descriptor::view_gen_current(key as u32, (key >> 32) as u32))
            .collect();
        for key in &released {
            if let Some(e) = t.entries.remove(key) {
                t.free.push(e.slot);
            }
        }
        if !released.is_empty() {
            t.order.retain(|k| t.entries.contains_key(k));
            stat(RELEASED, released.len() as u64);
        }
    }

    /// The descriptor kept for record `key`, if its stamp still holds for
    /// `view`, copied into `to` (a staging slot of the batch's) under the
    /// cache's lock; what the slot holds beside it.
    pub(super) fn take(
        &self,
        key: u64,
        view: &View,
        to: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Option<Hit> {
        let now = stamp_now(view);
        let mut t = self.table();
        self.sweep(&mut t);
        let Some(entry) = t.entries.get(&key) else {
            stat(ABSENT, 1);
            if seen_before(key) {
                stat(EVICTED, 1);
            }
            return None;
        };
        if !now.as_ref().is_some_and(|now| entry.stamp.holds(now)) {
            let slot = entry.slot;
            // A kept buffer view whose epoch moved: resolved again with
            // no lock held (it may register a shadow), and kept if it
            // comes out as it was made.
            let proof = (revalidate()
                && matches!(
                    (&entry.stamp, &now),
                    (Stamp::Epoch(_), Some(Stamp::Epoch(_)))
                ))
            .then(|| entry.proof.clone())
            .flatten();
            let mut again = None;
            if let Some(proof) = proof {
                drop(t);
                let resolved = quick::resolve(view).filter(|r| r.proves(&proof));
                t = self.table();
                again = resolved.map(|r| r.epoch);
            }
            let still = t.entries.get(&key).is_some_and(|e| e.slot == slot);
            match again {
                Some(epoch) if still => {
                    if let Some(e) = t.entries.get_mut(&key) {
                        e.stamp = Stamp::Epoch(epoch);
                    }
                    stat(REVALIDATED, 1);
                }
                _ => {
                    stat(STALE, 1);
                    if still {
                        t.entries.remove(&key);
                        t.free.push(slot);
                    }
                    return None;
                }
            }
        }
        if let Some(e) = t.entries.get_mut(&key) {
            e.touched = true;
        }
        let entry = t.entries.get(&key)?;
        let host = crate::host::host()?;
        host.copy_descriptors_simple(self.kind, 1, to, self.cpu(entry.slot));
        stat(HITS, 1);
        Some(Hit {
            kept: entry.kept.clone(),
            mark: entry.mark,
            stride: entry.stride,
            is_tex: entry.is_tex,
        })
    }

    /// Keeps the descriptor at `from` (a staging slot) as record `key`'s,
    /// made from `view` under `stamp` (taken before it was made); nothing if
    /// the stamp no longer holds (what it was made from changed meanwhile).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn keep(
        &self,
        key: u64,
        view: &View,
        stamp: &Stamp,
        from: D3D12_CPU_DESCRIPTOR_HANDLE,
        kept: Option<Kept>,
        mark: Option<(u32, u32)>,
        stride: u32,
        is_tex: bool,
        proof: Option<Proof>,
    ) {
        if !stamp_now(view).is_some_and(|now| stamp.holds(&now)) {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let mut t = self.table();
        if let Some(old) = t.entries.remove(&key) {
            t.free.push(old.slot);
        }
        let slot = match t.free.pop() {
            Some(slot) => slot,
            None => {
                // Full: the oldest kept goes.
                let mut slot = None;
                let clock = evict_clock();
                while let Some(old) = t.order.pop_front() {
                    if clock
                        && let Some(e) = t.entries.get_mut(&old)
                        && e.touched
                    {
                        e.touched = false;
                        t.order.push_back(old);
                        continue;
                    }
                    if let Some(e) = t.entries.remove(&old) {
                        slot = Some(e.slot);
                        break;
                    }
                }
                let Some(slot) = slot else { return };
                slot
            }
        };
        host.copy_descriptors_simple(self.kind, 1, self.cpu(slot), from);
        t.entries.insert(
            key,
            Entry {
                slot,
                kept,
                mark,
                stride,
                is_tex,
                stamp: stamp.clone(),
                proof,
                touched: false,
            },
        );
        t.order.push_back(key);
        seen_set(key);
        stat(KEPT, 1);
    }

    /// Drops key `key`'s entry (for tests).
    #[cfg(test)]
    pub(super) fn drop_key(&self, key: u64) {
        let mut t = self.table();
        if let Some(e) = t.entries.remove(&key) {
            t.free.push(e.slot);
        }
        t.order.retain(|k| *k != key);
    }

    /// Kept descriptors now.
    pub(super) fn len(&self) -> usize {
        self.table().entries.len()
    }

    /// Sweeps as the next frame would (for tests).
    #[cfg(test)]
    pub(super) fn sweep_now(&self) {
        let mut t = self.table();
        t.swept = u64::MAX;
        self.sweep(&mut t);
    }
}

/// The frame line's part for the cache, per frame over `frames`; `None`
/// while off.
pub(crate) fn frame_line(frames: f64) -> Option<String> {
    if !on() {
        return None;
    }
    let s = STATS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let per = |n: u64| n as f64 / frames.max(1.0);
    let held = [false, true]
        .iter()
        .filter_map(|&sampler| Cache::of(sampler).map(Cache::len))
        .sum::<usize>();
    Some(format!(
        "view cache (MANGROVE_VIEW_CACHE) per frame: {:.0} records copied from it ({:.0} slots), {:.0} kept, \
         {:.0} missed ({:.0} absent of which {:.0} kept before and evicted, {:.0} stale: buffer memory moved or texture made again), {:.0} dropped as \
         released; {:.0} buffer views found the same after their epoch moved (MANGROVE_VIEW_CACHE_REVALIDATE); {held} descriptors kept",
        per(s[HITS]),
        per(s[SERVED]),
        per(s[KEPT]),
        per(s[ABSENT] + s[STALE]),
        per(s[ABSENT]),
        per(s[EVICTED]),
        per(s[STALE]),
        per(s[RELEASED]),
        per(s[REVALIDATED]),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_sizes_the_cache() {
        assert_eq!(slots_from(None), 0);
        assert_eq!(slots_from(Some("0")), 0);
        assert_eq!(slots_from(Some("off")), 0);
        assert_eq!(slots_from(Some("1")), DEFAULT_SLOTS);
        assert_eq!(slots_from(Some(" on ")), DEFAULT_SLOTS);
        assert_eq!(slots_from(Some("4096")), 4096);
        assert_eq!(slots_from(Some("99999999")), 1 << 20);
    }

    #[test]
    fn stamps_hold_only_for_what_they_were_made_from() {
        assert!(Stamp::Epoch(3).holds(&Stamp::Epoch(3)));
        assert!(!Stamp::Epoch(3).holds(&Stamp::Epoch(4)));
        assert!(Stamp::None.holds(&Stamp::None));
        assert!(!Stamp::None.holds(&Stamp::Epoch(3)));
    }
}
