//! A table by heap slot index ([`SlotTable`]): what each slot of a title
//! heap views (`bindless::Inner::slots`), kept in pages of slots side by
//! side instead of in a hash map.
//!
//! A heap's views are written and synced page by page, so the slots one
//! sync updates lie next to each other. A hash map scattered them over
//! megabytes: each update's remove and insert was a cache miss somewhere
//! else, and these lookups were most of what the submit worker spent in the
//! heap sync (outside samples of Grand Theft Auto VI's world on an M5 Max:
//! the map's insert alone 22 % of the worker's samples, about 30 ms a
//! frame).

use std::collections::HashMap;

use crate::census_maps::Hashing;

/// Slots in a page (`1 << PAGE_BITS`).
const PAGE_BITS: u32 = 8;
const PAGE: usize = 1 << PAGE_BITS;
/// Slots from here on (more than any heap holds) go to a map instead of
/// pages, so a stray index cannot make the page list huge.
const DENSE_LIMIT: u32 = 1 << 22;

/// Entries by `u32` slot index: the operations of a `HashMap<u32, T>` that
/// the heap census uses, in pages made as slots are first set and kept
/// until the table goes.
pub(crate) struct SlotTable<T> {
    pages: Vec<Option<Box<[Option<T>]>>>,
    len: usize,
    far: HashMap<u32, T, Hashing>,
}

impl<T> SlotTable<T> {
    pub(crate) fn new(quick_maps: bool) -> Self {
        SlotTable {
            pages: Vec::new(),
            len: 0,
            far: HashMap::with_hasher(Hashing::new(quick_maps)),
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len + self.far.len()
    }

    #[cfg(windows)]
    pub(crate) fn is_empty(&self) -> bool {
        self.len == 0 && self.far.is_empty()
    }

    pub(crate) fn get(&self, index: &u32) -> Option<&T> {
        let index = *index;
        if index >= DENSE_LIMIT {
            return self.far.get(&index);
        }
        self.pages.get((index >> PAGE_BITS) as usize)?.as_ref()?[index as usize & (PAGE - 1)]
            .as_ref()
    }

    /// Like [`SlotTable::get`], caching the last dense page slice across
    /// batched lookups to skip repeated page-directory indexing for slots
    /// sharing a 256-slot page.
    #[cfg_attr(not(windows), allow(dead_code))]
    #[inline]
    pub(crate) fn get_cached<'a>(
        &'a self,
        index: u32,
        last: &mut Option<(usize, &'a [Option<T>])>,
    ) -> Option<&'a T> {
        if index >= DENSE_LIMIT {
            return self.far.get(&index);
        }
        let page = (index >> PAGE_BITS) as usize;
        let offset = index as usize & (PAGE - 1);
        if let Some((cached_page, entries)) = *last
            && cached_page == page
        {
            return entries[offset].as_ref();
        }
        let entries = self.pages.get(page)?.as_deref()?;
        *last = Some((page, entries));
        entries[offset].as_ref()
    }

    #[cfg(test)]
    pub(crate) fn get_mut(&mut self, index: &u32) -> Option<&mut T> {
        let index = *index;
        if index >= DENSE_LIMIT {
            return self.far.get_mut(&index);
        }
        self.pages
            .get_mut((index >> PAGE_BITS) as usize)?
            .as_mut()?[index as usize & (PAGE - 1)]
            .as_mut()
    }

    #[cfg(test)]
    pub(crate) fn contains_key(&self, index: &u32) -> bool {
        self.get(index).is_some()
    }

    pub(crate) fn remove(&mut self, index: &u32) -> Option<T> {
        let index = *index;
        if index >= DENSE_LIMIT {
            return self.far.remove(&index);
        }
        let old = self
            .pages
            .get_mut((index >> PAGE_BITS) as usize)?
            .as_mut()?[index as usize & (PAGE - 1)]
            .take();
        self.len -= usize::from(old.is_some());
        old
    }

    pub(crate) fn insert(&mut self, index: u32, value: T) -> Option<T> {
        if index >= DENSE_LIMIT {
            return self.far.insert(index, value);
        }
        let page = (index >> PAGE_BITS) as usize;
        if self.pages.len() <= page {
            self.pages.resize_with(page + 1, || None);
        }
        let entries = self.pages[page]
            .get_or_insert_with(|| std::iter::repeat_with(|| None).take(PAGE).collect());
        let old = entries[index as usize & (PAGE - 1)].replace(value);
        self.len += usize::from(old.is_none());
        old
    }

    /// Updates slot `index` in a single page lookup, keeping `len` accurate
    /// across inserts, in-place edits, replacements, and removals without
    /// allocating a dense page unless `f` leaves a `Some` value.
    pub(crate) fn update<R>(&mut self, index: u32, f: impl FnOnce(&mut Option<T>) -> R) -> R {
        if index >= DENSE_LIMIT {
            let mut slot = self.far.remove(&index);
            let out = f(&mut slot);
            if let Some(value) = slot {
                self.far.insert(index, value);
            }
            return out;
        }
        let page = (index >> PAGE_BITS) as usize;
        let offset = index as usize & (PAGE - 1);
        if let Some(Some(entries)) = self.pages.get_mut(page) {
            let slot = &mut entries[offset];
            let was_some = slot.is_some();
            let out = f(slot);
            let is_some = slot.is_some();
            self.len = self.len + usize::from(is_some) - usize::from(was_some);
            return out;
        }
        let mut slot = None;
        let out = f(&mut slot);
        if let Some(value) = slot {
            if self.pages.len() <= page {
                self.pages.resize_with(page + 1, || None);
            }
            let entries = self.pages[page]
                .get_or_insert_with(|| std::iter::repeat_with(|| None).take(PAGE).collect());
            entries[offset] = Some(value);
            self.len += 1;
        }
        out
    }

    /// Every entry, in no particular order (the census line of the
    /// diagnostics).
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) fn values(&self) -> impl Iterator<Item = &T> {
        self.pages
            .iter()
            .flatten()
            .flat_map(|p| p.iter().flatten())
            .chain(self.far.values())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table answers as a hash map does, over random inserts, removes,
    /// gets and changes in place, near and far slots alike.
    #[test]
    fn the_table_answers_as_a_map() {
        let mut table: SlotTable<u64> = SlotTable::new(true);
        let mut map: HashMap<u32, u64> = HashMap::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..200_000u64 {
            let r = next();
            let index = match r % 10 {
                0 => DENSE_LIMIT + (r >> 8) as u32 % 1000,
                1 => u32::MAX - (r >> 8) as u32 % 4,
                _ => (r >> 8) as u32 % 20_000,
            };
            match (r >> 40) % 5 {
                0 | 1 => assert_eq!(table.insert(index, round), map.insert(index, round)),
                2 => assert_eq!(table.remove(&index), map.remove(&index)),
                3 => {
                    if let Some(v) = table.get_mut(&index) {
                        *v += 1;
                    }
                    if let Some(v) = map.get_mut(&index) {
                        *v += 1;
                    }
                }
                _ => assert_eq!(table.get(&index), map.get(&index)),
            }
            assert_eq!(table.len(), map.len());
        }
        let mut a: Vec<u64> = table.values().copied().collect();
        let mut b: Vec<u64> = map.values().copied().collect();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b);
        for index in map.keys() {
            assert!(table.contains_key(index));
        }
        assert!(!table.contains_key(&(DENSE_LIMIT - 1)) || map.contains_key(&(DENSE_LIMIT - 1)));
    }

    /// An entry's drop runs once, when it is replaced, removed or the table
    /// goes (entries hold `Arc`s of host copies).
    #[test]
    fn entries_are_dropped_once() {
        let counted = std::sync::Arc::new(());
        let mut table = SlotTable::new(true);
        for i in 0..1000u32 {
            table.insert(i * 7, counted.clone());
            table.insert(DENSE_LIMIT + i, counted.clone());
        }
        assert_eq!(std::sync::Arc::strong_count(&counted), 2001);
        for i in 0..500u32 {
            drop(table.remove(&(i * 7)));
            drop(table.insert(i * 7 + 1, counted.clone()));
        }
        assert_eq!(std::sync::Arc::strong_count(&counted), 2001);
        drop(table);
        assert_eq!(std::sync::Arc::strong_count(&counted), 1);
    }

    #[test]
    fn update_handles_in_place_replace_remove_and_far_without_spurious_pages() {
        let mut table: SlotTable<u64> = SlotTable::new(true);
        // No-op on a missing page does not allocate the page.
        assert_eq!(table.update(513, |slot| slot.take()), None);
        assert!(table.pages.is_empty());
        assert_eq!(table.len(), 0);

        // Insert, mutate in place, replace, and remove on a dense slot.
        table.update(513, |slot| *slot = Some(10));
        assert_eq!(table.len(), 1);
        assert_eq!(table.get(&513), Some(&10));
        table.update(513, |slot| *slot.as_mut().unwrap() += 5);
        assert_eq!(table.len(), 1);
        assert_eq!(table.get(&513), Some(&15));
        let old = table.update(513, |slot| slot.replace(42));
        assert_eq!(old, Some(15));
        assert_eq!(table.len(), 1);
        assert_eq!(table.get(&513), Some(&42));
        let removed = table.update(513, Option::take);
        assert_eq!(removed, Some(42));
        assert_eq!(table.len(), 0);
        assert_eq!(table.get(&513), None);

        // Far slot (>= DENSE_LIMIT) follows the exact same semantics.
        let far = DENSE_LIMIT + 7;
        assert_eq!(table.update(far, Option::take), None);
        assert_eq!(table.len(), 0);
        table.update(far, |slot| *slot = Some(99));
        assert_eq!(table.len(), 1);
        assert_eq!(table.get(&far), Some(&99));
        let old_far = table.update(far, |slot| slot.replace(100));
        assert_eq!(old_far, Some(99));
        assert_eq!(table.len(), 1);
        assert_eq!(table.update(far, Option::take), Some(100));
        assert_eq!(table.len(), 0);
    }

    /// The heap sync's pattern (a table of 600,000 slots; batches of 2,048
    /// slots from a few pages, each removed and set again) against the hash
    /// map it replaces. `tools/macos/test-wine.sh -p mangrove-gpu --release
    /// --lib bench_slot_table -- --ignored --nocapture`.
    #[test]
    #[ignore = "times the slot table against a hash map"]
    fn bench_slot_table() {
        type Entry = (std::sync::Arc<u64>, u64, u64, bool);
        const SLOTS: u32 = 600_000;
        let shared = std::sync::Arc::new(0u64);
        let entry = |n: u32| -> Entry { (shared.clone(), u64::from(n) * 256, 256, false) };
        let mut seed = 0x2545_f491_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Batches as a sync makes them: a few runs of neighbouring slots.
        let batches: Vec<Vec<u32>> = (0..300)
            .map(|_| {
                let mut slots = Vec::with_capacity(2048);
                for _ in 0..8 {
                    let start = (next() % u64::from(SLOTS - 256)) as u32;
                    slots.extend(start..start + 256);
                }
                slots
            })
            .collect();
        let time = |label: &str, mut update: Box<dyn FnMut(u32) + '_>| {
            let started = std::time::Instant::now();
            let mut n = 0u64;
            for batch in &batches {
                for &slot in batch {
                    update(slot);
                    n += 1;
                }
            }
            let each = started.elapsed().as_secs_f64() * 1e9 / n as f64;
            eprintln!("{label}: {each:.0} ns a slot updated (remove and insert)");
            each
        };
        let mut map: HashMap<u32, Entry, Hashing> = HashMap::with_hasher(Hashing::new(true));
        for i in 0..SLOTS {
            map.insert(i, entry(i));
        }
        let mapped = time(
            "hash map",
            Box::new(|slot| {
                let old = map.remove(&slot);
                drop(old);
                map.insert(slot, entry(slot ^ 1));
            }),
        );
        let mut table: SlotTable<Entry> = SlotTable::new(true);
        for i in 0..SLOTS {
            table.insert(i, entry(i));
        }
        let paged = time(
            "slot table",
            Box::new(|slot| {
                let old = table.remove(&slot);
                drop(old);
                table.insert(slot, entry(slot ^ 1));
            }),
        );
        eprintln!(
            "the table takes {:.0} % of the map's time",
            100.0 * paged / mapped
        );
    }
}
