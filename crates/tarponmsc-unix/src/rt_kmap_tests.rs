//! Tests of the persistent kept map (`TARPON_RT_TOP_KEPT_MAP`) that need no GPU; the ones on a Metal device (identical
//! rays old against new, leaks, timing) are in `rt_residency_tests`, which owns the scripted frames.

use crate::objc::Id;
use crate::rt_gather::instance_map_words;
use crate::rt_journal::{Kept, Ledger};
use crate::rt_kmap::{Entry, KeptMap, SKIP_BUMP_ON_REPLACE};

fn id(n: usize) -> Id {
    n as Id
}

fn rebuild(m: &KeptMap) -> Vec<u32> {
    let pairs: Vec<(u64, u64)> = m.entries().iter().map(|e| (e.va, e.id)).collect();
    instance_map_words(&pairs)
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n.max(1)
    }
}

#[test]
fn the_generation_bumps_on_insert_replace_and_remove_and_the_words_are_the_sorted_pairs() {
    let mut m = KeptMap::default();
    let g0 = m.generation();
    m.set(0x300, Some((3, id(0x3000))));
    m.set(0x100, Some((1, id(0x1000))));
    m.set(0x200, Some((2, id(0x2000))));
    assert!(m.generation() >= g0 + 3, "three inserts, three bumps");
    assert_eq!(m.words(), instance_map_words(&[(0x300, 3), (0x100, 1), (0x200, 2)]).as_slice());
    assert_eq!(m.structures(), &[id(0x1000), id(0x2000), id(0x3000)]);
    let g = m.generation();
    m.set(0x200, Some((2, id(0x2000))));
    assert_eq!(m.generation(), g, "the same content: nothing changed");
    m.set(0x200, Some((22, id(0x2200))));
    assert_eq!(m.generation(), g + 1, "a replace bumps");
    assert_eq!(m.words(), rebuild(&m).as_slice());
    m.set(0x100, None);
    assert_eq!(m.generation(), g + 2, "a remove bumps");
    m.set(0x100, None);
    assert_eq!(m.generation(), g + 2, "removing what is not there changes nothing");
    assert_eq!(m.words(), instance_map_words(&[(0x300, 3), (0x200, 22)]).as_slice());
    assert_eq!(m.len(), 2);
}

/// What a cache of the words does with the generation: reuse them while it is the same.
fn stale(m: &KeptMap, cached_generation: u64, cached_words: &[u32]) -> bool {
    m.generation() == cached_generation && m.words() != cached_words
}

#[test]
fn a_map_that_forgets_to_bump_on_replace_is_seen_as_stale() {
    let mut m = KeptMap::default();
    m.set(0x100, Some((1, id(0x1000))));
    m.set(0x200, Some((2, id(0x2000))));
    let (g, w) = (m.generation(), m.words().to_vec());
    m.set(0x200, Some((9, id(0x9000))));
    assert!(!stale(&m, g, &w), "with the bump the cached words are known to be old");
    // The negative case: the replace does not bump, a cache of the words would answer with the old id.
    let mut broken = KeptMap::default();
    broken.set(0x100, Some((1, id(0x1000))));
    broken.set(0x200, Some((2, id(0x2000))));
    let (g, w) = (broken.generation(), broken.words().to_vec());
    SKIP_BUMP_ON_REPLACE.with(|c| c.set(true));
    broken.set(0x200, Some((9, id(0x9000))));
    SKIP_BUMP_ON_REPLACE.with(|c| c.set(false));
    assert!(stale(&broken, g, &w), "the test notices the stale words (the replace was not counted)");
}

fn kept(structure: usize, resource_id: u64) -> Kept {
    Kept { structure: id(structure), resource_id, signature: vec![1], size: 100 }
}

fn ledger_map_equals_rebuild(l: &Ledger, when: &str) {
    let m = l.kmap().expect("a kept map");
    let mut e: Vec<Entry> = l
        .kept()
        .iter()
        .map(|(va, k)| Entry { va: *va, id: k.resource_id, structure: k.structure })
        .collect();
    e.sort_unstable_by_key(|e| e.va);
    assert_eq!(m.entries(), e.as_slice(), "{when}: entries");
    let pairs: Vec<(u64, u64)> = e.iter().map(|e| (e.va, e.id)).collect();
    assert_eq!(m.words(), instance_map_words(&pairs).as_slice(), "{when}: words");
    assert_eq!(m.structures(), e.iter().map(|e| e.structure).collect::<Vec<_>>().as_slice(), "{when}: structures");
}

/// The kept map follows the ledger through add, replace, abort (undo) and adopt (the records dropped), and made
/// late it is the same as one that followed from the start.
#[test]
fn the_map_equals_a_rebuild_after_every_ledger_change() {
    let mut rng = Rng(0x6b6d6170);
    let mut l = Ledger::default();
    // Some entries before the map exists: it is made from them.
    for k in 0..30u64 {
        l.kept_insert(0x1000 + k * 0x40 * (1 + k % 3), kept(0x10_0000 + k as usize * 16, 0x7000 + k));
    }
    l.kmap_enable();
    ledger_map_equals_rebuild(&l, "made late");
    let mut next = 100u64;
    for round in 0..400 {
        let recording = round % 3 == 1;
        if recording {
            l.begin();
        }
        for _ in 0..1 + rng.below(4) {
            let va = if rng.below(2) == 0 {
                0x1000 + rng.below(60) * 0x40
            } else {
                next += 1;
                0x9000 + next * 0x40
            };
            next += 1;
            l.kept_insert(va, kept(0x20_0000 + next as usize * 16, 0x8000 + next));
            ledger_map_equals_rebuild(&l, &format!("round {round}: after an insert"));
        }
        if recording {
            let undos = l.end();
            if rng.below(2) == 0 {
                // An aborted pre-encode: everything it changed comes back.
                let _ = l.undo(undos);
                ledger_map_equals_rebuild(&l, &format!("round {round}: after an abort"));
            } else {
                // Adopted: the records are dropped, the changes stay.
                drop(undos);
                ledger_map_equals_rebuild(&l, &format!("round {round}: after an adopt"));
            }
        }
    }
    // A second ledger that never had a map until the end agrees with the one that followed all along.
    let mut late = Ledger::default();
    for (va, k) in l.kept() {
        late.kept_insert(*va, kept(k.structure as usize, k.resource_id));
    }
    late.kmap_enable();
    assert_eq!(late.kmap().unwrap().words(), l.kmap().unwrap().words());
}

#[test]
fn the_flag_bits_are_distinct_and_unused_before() {
    use crate::rt_call::*;
    let used = [1u32, 2, 4, 8, 16, TOP_DEFER, TOP_FLAT, RESIDENCY_SET, TLAS_REUSE];
    for bit in [KEPT_MAP, SIZE_CACHE] {
        assert!(bit.is_power_of_two() && !used.contains(&bit), "bit {bit} is free");
    }
    assert_ne!(KEPT_MAP, SIZE_CACHE);
    assert_eq!((KEPT_MAP, SIZE_CACHE), (512, 1024), "the host (tarpon-hle) sets these bits");
}

// ---- the leaf directory map (`TARPON_RT_LEAF_KEPT_MAP`) ----

fn dir_rebuild(book: &crate::rt_journal::LeafBook) -> Vec<u32> {
    let mut e: Vec<(u64, u32)> = book.dirs().iter().map(|(va, (d, _))| (*va, *d)).collect();
    e.sort_unstable();
    e.iter().flat_map(|&(va, d)| [va as u32, (va >> 32) as u32, d]).collect()
}

/// The directory map follows insert, replace (a bottom level whose directory changes size moves), abort and adopt.
#[test]
fn the_leaf_map_equals_a_rebuild_after_every_book_change() {
    let mut rng = Rng(0x6c656166);
    let mut book = crate::rt_journal::LeafBook::new(100, 8);
    let limit = 1 << 20;
    for k in 0..20u64 {
        book.directory(0x1000 + k * 0x100, 3 + (k % 2) as u32, limit);
    }
    book.dmap_enable();
    assert_eq!(book.dmap().unwrap().words(), dir_rebuild(&book).as_slice(), "made late");
    for round in 0..400 {
        let recording = round % 3 == 1;
        if recording {
            book.begin();
        }
        for _ in 0..1 + rng.below(4) {
            let va = 0x1000 + rng.below(40) * 0x100;
            book.directory(va, 2 + rng.below(4) as u32, limit);
            assert_eq!(book.dmap().unwrap().words(), dir_rebuild(&book).as_slice(), "round {round}: after a directory");
        }
        if recording {
            let undos = book.end();
            if rng.below(2) == 0 {
                book.undo(undos);
                assert_eq!(book.dmap().unwrap().words(), dir_rebuild(&book).as_slice(), "round {round}: after an abort");
            } else {
                drop(undos);
            }
        }
    }
    let m = book.dmap().unwrap();
    assert!(m.generation() > 100, "directories came, moved and went back ({})", m.generation());
}

/// Negative: a replace that does not bump leaves a cache of the words stale (the generation test sees it).
#[test]
fn a_leaf_map_that_forgets_to_bump_on_replace_is_seen_as_stale() {
    use crate::rt_kmap::DirMap;
    let mut m = DirMap::from_entries(vec![(0x100, 10), (0x200, 20)]);
    let (g, w) = (m.generation(), m.words().to_vec());
    m.set(0x200, Some(30));
    assert!(m.generation() != g && m.words() != w.as_slice(), "with the bump the cached words are known to be old");
    let mut broken = DirMap::from_entries(vec![(0x100, 10), (0x200, 20)]);
    let (g, w) = (broken.generation(), broken.words().to_vec());
    SKIP_BUMP_ON_REPLACE.with(|c| c.set(true));
    broken.set(0x200, Some(30));
    SKIP_BUMP_ON_REPLACE.with(|c| c.set(false));
    assert!(broken.generation() == g && broken.words() != w.as_slice(), "the test notices the stale words");
}

#[test]
fn the_throttle_lets_one_line_out_per_period_and_a_zero_period_is_the_old_flood() {
    use crate::rt_split::Throttle;
    let t = Throttle::new();
    let printed = (0..3000u64).filter(|&ms| t.due(ms, 1000)).count();
    assert_eq!(printed, 3, "3 s of calls, one line per second (at 0, 1000, 2000 ms)");
    // The negative case: no period prints every call (what report() did).
    let flood = Throttle::new();
    assert_eq!((0..3000u64).filter(|&ms| flood.due(ms, 0)).count(), 3000);
}

#[test]
fn the_new_flag_bits_are_free_and_distinct() {
    use crate::rt_call::*;
    let used = [1u32, 2, 4, 8, 16, TOP_DEFER, TOP_FLAT, RESIDENCY_SET, TLAS_REUSE, KEPT_MAP, SIZE_CACHE];
    for bit in [SWEEP_ONCE, LEAF_KEPT_MAP] {
        assert!(bit.is_power_of_two() && !used.contains(&bit));
    }
    assert_eq!((SWEEP_ONCE, LEAF_KEPT_MAP), (2048, 4096), "the host (tarpon-hle) sets these bits");
}
