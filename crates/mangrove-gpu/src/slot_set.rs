//! Compact, allocation-light sets of descriptor-heap slot indices
//! ([`SlotBits`] and [`SlotSet`]).
//!
//! Most resources (especially textures) are viewed by one or a few heap slots,
//! while large arena/aliased buffers can be viewed by tens or hundreds of
//! thousands of slots across a world scene. [`SlotSet`] keeps small sets inline
//! in a [`SmallVec`] (zero heap allocation, single cache line) and promotes to
//! paged bitsets ([`SlotBits`]) once a resource exceeds [`SlotSet::INLINE`]
//! slots, turning every slot transition into an O(1) bit flip in a 512-byte
//! page with zero hashing and strong spatial locality across synced heap pages.
//!
//! Pure `std` + `smallvec` so unit tests run on every host as well as under
//! Windows/Wine.

#![cfg_attr(not(windows), allow(dead_code))]

use smallvec::SmallVec;

/// A set of heap slot indices stored as bits in lazily allocated pages of
/// [`SlotBits::PAGE`] slots, reclaimed as soon as a page becomes empty.
#[derive(Default)]
pub(crate) struct SlotBits {
    /// Per page of slots, its bits and how many are set.
    pub(crate) pages: Vec<Option<Box<SlotPage>>>,
    /// Total set bits across all pages, for O(1) `is_empty()` / `len()`.
    count: usize,
}

pub(crate) struct SlotPage {
    bits: [u64; SlotBits::PAGE / 64],
    pub(crate) set: u32,
}

impl SlotBits {
    pub(crate) const PAGE: usize = 4096;

    /// Inserts `index`. Returns `true` if the slot was not already present.
    #[inline]
    pub(crate) fn insert(&mut self, index: u32) -> bool {
        let (page_idx, bit) = (index as usize / Self::PAGE, index as usize % Self::PAGE);
        if page_idx >= self.pages.len() {
            self.pages.resize_with(page_idx + 1, || None);
        }
        let page = self.pages[page_idx].get_or_insert_with(|| {
            Box::new(SlotPage {
                bits: [0; Self::PAGE / 64],
                set: 0,
            })
        });
        let (word, mask) = (bit / 64, 1u64 << (bit % 64));
        if page.bits[word] & mask == 0 {
            page.bits[word] |= mask;
            page.set += 1;
            self.count += 1;
            true
        } else {
            false
        }
    }

    /// Removes `index`. Returns `true` if the slot was present.
    #[inline]
    pub(crate) fn remove(&mut self, index: u32) -> bool {
        let (page_idx, bit) = (index as usize / Self::PAGE, index as usize % Self::PAGE);
        let Some(Some(page)) = self.pages.get_mut(page_idx) else {
            return false;
        };
        let (word, mask) = (bit / 64, 1u64 << (bit % 64));
        if page.bits[word] & mask != 0 {
            page.bits[word] &= !mask;
            page.set -= 1;
            self.count -= 1;
            if page.set == 0 {
                self.pages[page_idx] = None;
            }
            true
        } else {
            false
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[cfg(any(test, feature = "diagnostics"))]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.count
    }

    /// The slots entered, ascending.
    pub(crate) fn iter(&self) -> SlotBitsIter<'_> {
        SlotBitsIter {
            pages: &self.pages,
            page_idx: 0,
            word_idx: 0,
            bits: 0,
            base: 0,
        }
    }
}

/// Ascending iterator over set slot indices in a [`SlotBits`].
pub(crate) struct SlotBitsIter<'a> {
    pages: &'a [Option<Box<SlotPage>>],
    page_idx: usize,
    word_idx: usize,
    bits: u64,
    base: u32,
}

impl Iterator for SlotBitsIter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        if self.bits != 0 {
            let tz = self.bits.trailing_zeros();
            self.bits &= self.bits - 1;
            return Some(self.base + tz);
        }
        while self.page_idx < self.pages.len() {
            let Some(page) = self.pages[self.page_idx].as_deref() else {
                self.page_idx += 1;
                self.word_idx = 0;
                continue;
            };
            while self.word_idx < page.bits.len() {
                let word = page.bits[self.word_idx];
                let w = self.word_idx;
                self.word_idx += 1;
                if word != 0 {
                    self.bits = word;
                    self.base = (self.page_idx * SlotBits::PAGE + w * 64) as u32;
                    let tz = self.bits.trailing_zeros();
                    self.bits &= self.bits - 1;
                    return Some(self.base + tz);
                }
            }
            self.page_idx += 1;
            self.word_idx = 0;
        }
        None
    }
}

/// Slot set that stays inline in a `SmallVec` up to [`SlotSet::INLINE`] entries
/// and promotes to a paged [`SlotBits`] bitset beyond that.
pub(crate) enum SlotSet {
    Few(SmallVec<[u32; Self::INLINE]>),
    Many(SlotBits),
}

impl Default for SlotSet {
    #[inline]
    fn default() -> Self {
        Self::Few(SmallVec::new())
    }
}

impl SlotSet {
    /// Maximum number of slots stored inline before promoting to [`SlotBits`].
    pub(crate) const INLINE: usize = 8;

    /// Inserts `index`. Returns `true` if the slot was not already present.
    #[inline]
    pub(crate) fn insert(&mut self, index: u32) -> bool {
        match self {
            Self::Few(list) => {
                if list.contains(&index) {
                    return false;
                }
                if list.len() < Self::INLINE {
                    list.push(index);
                    return true;
                }
                let mut bits = SlotBits::default();
                for &existing in list.iter() {
                    bits.insert(existing);
                }
                bits.insert(index);
                *self = Self::Many(bits);
                true
            }
            Self::Many(bits) => bits.insert(index),
        }
    }

    /// Removes `index`. Returns `true` if the slot was present.
    #[inline]
    pub(crate) fn remove(&mut self, index: u32) -> bool {
        match self {
            Self::Few(list) => {
                if let Some(pos) = list.iter().position(|&s| s == index) {
                    list.swap_remove(pos);
                    true
                } else {
                    false
                }
            }
            Self::Many(bits) => bits.remove(index),
        }
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        match self {
            Self::Few(list) => list.is_empty(),
            Self::Many(bits) => bits.is_empty(),
        }
    }

    #[cfg(any(test, feature = "diagnostics"))]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Few(list) => list.len(),
            Self::Many(bits) => bits.len(),
        }
    }

    /// Iterates every slot in the set (order unspecified for `Few`, ascending
    /// for `Many`).
    pub(crate) fn iter(&self) -> SlotSetIter<'_> {
        match self {
            Self::Few(list) => SlotSetIter::Few(list.iter().copied()),
            Self::Many(bits) => SlotSetIter::Many(bits.iter()),
        }
    }
}

/// Iterator returned by [`SlotSet::iter`].
pub(crate) enum SlotSetIter<'a> {
    Few(std::iter::Copied<std::slice::Iter<'a, u32>>),
    Many(SlotBitsIter<'a>),
}

impl Iterator for SlotSetIter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        match self {
            Self::Few(it) => it.next(),
            Self::Many(it) => it.next(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn slot_bits_tracks_count_order_and_reclaims_empty_pages() {
        let mut bits = SlotBits::default();
        assert!(bits.is_empty());
        assert_eq!(bits.len(), 0);
        assert_eq!(bits.iter().collect::<Vec<_>>(), Vec::<u32>::new());

        assert!(bits.insert(900_000));
        assert!(!bits.insert(900_000));
        assert!(bits.insert(0));
        assert!(bits.insert(4095));
        assert!(bits.insert(4096));
        assert!(bits.insert(63));
        assert!(bits.insert(64));
        assert_eq!(bits.len(), 6);
        assert_eq!(
            bits.iter().collect::<Vec<_>>(),
            vec![0, 63, 64, 4095, 4096, 900_000]
        );

        assert!(!bits.remove(123_456));
        assert!(bits.remove(900_000));
        assert!(!bits.remove(900_000));
        assert!(
            bits.pages[900_000 / SlotBits::PAGE].is_none(),
            "empty page box must be reclaimed"
        );
        assert_eq!(bits.len(), 5);

        for s in [0, 63, 64, 4095, 4096] {
            assert!(bits.remove(s));
        }
        assert!(bits.is_empty());
        assert_eq!(bits.len(), 0);
        assert!(bits.pages.iter().all(Option::is_none));
    }

    #[test]
    fn slot_set_promotes_and_matches_btree_set() {
        let mut set = SlotSet::default();
        let mut reference = BTreeSet::new();
        assert!(matches!(set, SlotSet::Few(_)));

        // Stay inline through INLINE distinct slots.
        for i in 0..SlotSet::INLINE as u32 {
            let slot = i * 5000 + 3;
            assert_eq!(set.insert(slot), reference.insert(slot));
            assert_eq!(set.insert(slot), reference.insert(slot));
        }
        assert!(matches!(set, SlotSet::Few(_)));
        assert_eq!(set.len(), SlotSet::INLINE);

        // One more promotes to Many(SlotBits) preserving all entries.
        let extra = 200_000u32;
        assert_eq!(set.insert(extra), reference.insert(extra));
        assert!(matches!(set, SlotSet::Many(_)));

        let sorted = |s: &SlotSet| {
            let mut v: Vec<u32> = s.iter().collect();
            v.sort_unstable();
            v
        };
        assert_eq!(sorted(&set), reference.iter().copied().collect::<Vec<_>>());

        // Randomized insert/remove workload across sparse pages.
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..50_000 {
            let r = next();
            let slot = ((r >> 16) % 300_000) as u32;
            if r & 1 == 0 {
                assert_eq!(set.insert(slot), reference.insert(slot));
            } else {
                assert_eq!(set.remove(slot), reference.remove(&slot));
            }
            assert_eq!(set.len(), reference.len());
            assert_eq!(set.is_empty(), reference.is_empty());
        }
        assert_eq!(sorted(&set), reference.iter().copied().collect::<Vec<_>>());

        // Drain completely.
        for slot in reference {
            assert!(set.remove(slot));
        }
        assert!(set.is_empty());
        assert_eq!(set.len(), 0);
        assert_eq!(set.iter().count(), 0);
    }
}
