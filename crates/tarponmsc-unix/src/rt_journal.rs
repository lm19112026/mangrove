//! The undo journal of `TARPON_RT_PREENCODE=2`.
//!
//! A piece of ray-tracing work may be encoded into a command buffer of its own ahead of its launch
//! (`PRE_BEGIN` .. `PRE_END`) and then adopted (`PRE_ADOPT`: it stands, the launch commits it) or aborted
//! (`PRE_ABORT`: the command buffer is dropped, never committed). Every encode changes state that outlives
//! the call (the kept structures a refit starts from, the top levels, the leaf arena's directories and key
//! words, the exact BVH's sidecars, ...). While a journal is recording, each such change appends an undo
//! record; an abort applies them newest first, so the state is exactly the one from before the piece.
//!
//! This module holds the pure bookkeeping (no Metal calls, so it runs as plain unit tests):
//!
//! - [`Ledger`]: the maps `rt_call` keeps (kept structures and their bytes, top levels and their meta, the
//!   refit hash slots, the exact-seen set).
//! - [`LeafBook`]: the leaf arena's directory allocation and key table.
//! - [`Tx`]: one outstanding pre-encode (the undo list, the statistics it added, whether it left work open).
//! - [`overdue`]: the timeout rule, which does not count a flight that was not adopted yet.
//!
//! What objects an encode made (structures, headers, buffers) is not tracked here: each undo that
//! replaces a map entry hands the new entry's objects back to the caller to release; the objects an
//! undone entry replaced are live again and are never handed back.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::objc::Id;

/// The command buffer (its handle) of the pre-encode being recorded, 0 when none: the flights `rt_call`,
/// `rt_exact` and `rt_leafmap` push in between are speculative (see [`overdue`]). Written under `rt_call`'s
/// lock only.
static RECORDING: AtomicU64 = AtomicU64::new(0);

/// The pre-encode being recorded (0: none).
pub(crate) fn recording() -> u64 {
    RECORDING.load(Ordering::Acquire)
}

pub(crate) fn set_recording(id: u64) {
    RECORDING.store(id, Ordering::Release);
}

/// A structure kept for refits, by the title's destination address.
#[derive(Clone)]
pub(crate) struct Kept {
    pub structure: Id,
    pub resource_id: u64,
    /// Triangles per geometry of the build: a refit must have the same.
    pub signature: Vec<u32>,
    pub size: u64,
}

/// A top-level structure kept by destination: structure, its size, its header buffer.
pub(crate) type Top = (Id, u64, Id);

/// One undo record of the [`Ledger`].
enum Undo {
    /// `kept[dest]` held `old` (and `kept_bytes` was `old_bytes`).
    Kept { dest: u64, old: Option<Kept>, old_bytes: u64 },
    Top { dest: u64, old: Option<Top> },
    TopMeta { dest: u64, old: Option<(u32, u32)> },
    HashSlot { dest: u64 },
    ExactSeen { dest: u64 },
}

/// The destination-keyed state `rt_call` keeps across calls.
#[derive(Default)]
pub(crate) struct Ledger {
    kept: HashMap<u64, Kept>,
    kept_bytes: u64,
    tops: HashMap<u64, Top>,
    top_meta: HashMap<u64, (u32, u32)>,
    hash_slots: HashMap<u64, u32>,
    exact_seen: HashSet<u64>,
    /// `TARPON_RT_TOP_KEPT_MAP`: the sorted map of `kept` (made at the first request that asks for it, then it
    /// follows every change of `kept`, whatever the flag).
    kmap: Option<crate::rt_kmap::KeptMap>,
    rec: Option<Vec<Undo>>,
}

/// What an undo list (an aborted pre-encode) gives back to its caller to release: the objects that
/// pre-encode made and a map entry held. Never what it replaced.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Dropped {
    pub structures: Vec<usize>,
    pub headers: Vec<usize>,
}

/// An undo list, kept by an outstanding pre-encode.
pub(crate) struct Undos(Vec<Undo>);

impl Undos {
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

impl Ledger {
    pub fn kept(&self) -> &HashMap<u64, Kept> {
        &self.kept
    }

    /// Makes the kept map (once) from the kept set and returns it.
    pub fn kmap_enable(&mut self) -> &mut crate::rt_kmap::KeptMap {
        let kept = &self.kept;
        self.kmap.get_or_insert_with(|| {
            crate::rt_kmap::KeptMap::from_entries(
                kept.iter()
                    .map(|(va, k)| crate::rt_kmap::Entry { va: *va, id: k.resource_id, structure: k.structure })
                    .collect(),
            )
        })
    }

    pub fn kmap(&self) -> Option<&crate::rt_kmap::KeptMap> {
        self.kmap.as_ref()
    }

    /// The kept map follows `kept[dest]`.
    fn kmap_sync(&mut self, dest: u64) {
        if let Some(m) = self.kmap.as_mut() {
            m.set(dest, self.kept.get(&dest).map(|k| (k.resource_id, k.structure)));
        }
    }

    pub fn kept_bytes(&self) -> u64 {
        self.kept_bytes
    }

    pub fn tops(&self) -> &HashMap<u64, Top> {
        &self.tops
    }

    pub fn top_meta(&self) -> &HashMap<u64, (u32, u32)> {
        &self.top_meta
    }

    pub fn recording(&self) -> bool {
        self.rec.is_some()
    }

    /// Starts recording undo records.
    pub fn begin(&mut self) {
        self.rec = Some(Vec::new());
    }

    /// Stops recording; the records so far.
    pub fn end(&mut self) -> Undos {
        Undos(self.rec.take().unwrap_or_default())
    }

    fn note(&mut self, u: impl FnOnce(&Ledger) -> Undo) {
        if self.rec.is_some() {
            let u = u(self);
            if let Some(r) = self.rec.as_mut() {
                r.push(u);
            }
        }
    }

    /// Keeps `k` for `dest` (a build whose structure stays for refits); the one it replaces.
    pub fn kept_insert(&mut self, dest: u64, k: Kept) -> Option<Kept> {
        self.note(|l| Undo::Kept { dest, old: l.kept.get(&dest).cloned(), old_bytes: l.kept_bytes });
        self.kept_bytes += k.size;
        let old = self.kept.insert(dest, k);
        if let Some(o) = &old {
            self.kept_bytes -= o.size;
        }
        self.kmap_sync(dest);
        old
    }

    /// The top level at `dest` (structure, size, header); the one it replaces.
    pub fn top_insert(&mut self, dest: u64, t: Top) -> Option<Top> {
        self.note(|l| Undo::Top { dest, old: l.tops.get(&dest).copied() });
        self.tops.insert(dest, t)
    }

    /// The instance count and refit streak of the top level at `dest`.
    pub fn top_meta_insert(&mut self, dest: u64, meta: (u32, u32)) {
        self.note(|l| Undo::TopMeta { dest, old: l.top_meta.get(&dest).copied() });
        self.top_meta.insert(dest, meta);
    }

    /// The hash slot of `dest` (the next free one at its first request).
    pub fn hash_slot(&mut self, dest: u64) -> u32 {
        if let Some(&s) = self.hash_slots.get(&dest) {
            return s;
        }
        let next = self.hash_slots.len() as u32;
        self.note(|_| Undo::HashSlot { dest });
        self.hash_slots.insert(dest, next);
        next
    }

    /// `exact_seen.insert`: whether `dest` was new.
    pub fn exact_seen_insert(&mut self, dest: u64) -> bool {
        let new = !self.exact_seen.contains(&dest);
        if new {
            self.note(|_| Undo::ExactSeen { dest });
            self.exact_seen.insert(dest);
        }
        new
    }

    /// Undoes `undos` (newest first), which must be the newest records not undone.
    pub fn undo(&mut self, undos: Undos) -> Dropped {
        let mut out = Dropped::default();
        for u in undos.0.into_iter().rev() {
            match u {
                Undo::Kept { dest, old, old_bytes } => {
                    let new = match old {
                        Some(o) => self.kept.insert(dest, o),
                        None => self.kept.remove(&dest),
                    };
                    if let Some(n) = new {
                        out.structures.push(n.structure as usize);
                    }
                    self.kept_bytes = old_bytes;
                    self.kmap_sync(dest);
                }
                Undo::Top { dest, old } => {
                    let new = match old {
                        Some(o) => self.tops.insert(dest, o),
                        None => self.tops.remove(&dest),
                    };
                    if let Some((s, _, h)) = new {
                        // A top level built into its destination's structure and header
                        // (`TARPON_RT_TLAS_REUSE`) shares them with the entry that comes back: those live on.
                        if old.map(|o| o.0) != Some(s) {
                            out.structures.push(s as usize);
                        }
                        if old.map(|o| o.2) != Some(h) {
                            out.headers.push(h as usize);
                        }
                    }
                }
                Undo::TopMeta { dest, old } => {
                    match old {
                        Some(o) => self.top_meta.insert(dest, o),
                        None => self.top_meta.remove(&dest),
                    };
                }
                Undo::HashSlot { dest } => {
                    self.hash_slots.remove(&dest);
                }
                Undo::ExactSeen { dest } => {
                    self.exact_seen.remove(&dest);
                }
            }
        }
        out
    }
}

/// One undo record of the [`LeafBook`].
enum LeafUndo {
    Dir { va: u64, old: Option<(u32, u32)>, old_next: u32 },
    Key { slot: u32, old: u32 },
}

/// The leaf arena's host-side book: the bump allocation of directories, the directory of each bottom level,
/// and the key table (slot -> key). All three change in an encode and are journaled.
pub(crate) struct LeafBook {
    next: u32,
    dirs: HashMap<u64, (u32, u32)>,
    keys: Vec<u32>,
    /// `TARPON_RT_LEAF_KEPT_MAP`: the sorted table of `dirs` (made at the first request that asks for it, then it
    /// follows every change of `dirs`, whatever the flag).
    dmap: Option<crate::rt_kmap::DirMap>,
    rec: Option<Vec<LeafUndo>>,
}

/// An undo list of the [`LeafBook`].
pub(crate) struct LeafUndos(Vec<LeafUndo>);

impl LeafBook {
    pub fn new(first: u32, slots: usize) -> Self {
        Self { next: first, dirs: HashMap::new(), keys: vec![0; slots], dmap: None, rec: None }
    }

    pub fn next(&self) -> u32 {
        self.next
    }

    pub fn dirs(&self) -> &HashMap<u64, (u32, u32)> {
        &self.dirs
    }

    /// Makes the kept map (once) from the directories and returns it.
    pub fn dmap_enable(&mut self) -> &mut crate::rt_kmap::DirMap {
        let dirs = &self.dirs;
        self.dmap.get_or_insert_with(|| {
            crate::rt_kmap::DirMap::from_entries(dirs.iter().map(|(va, (d, _))| (*va, *d)).collect())
        })
    }

    pub fn dmap(&self) -> Option<&crate::rt_kmap::DirMap> {
        self.dmap.as_ref()
    }

    fn dmap_sync(&mut self, va: u64) {
        if let Some(m) = self.dmap.as_mut() {
            m.set(va, self.dirs.get(&va).map(|(d, _)| *d));
        }
    }

    pub fn key(&self, slot: u32) -> u32 {
        self.keys[slot as usize]
    }

    pub fn slot_of_key(&self, key: u32) -> Option<u32> {
        self.keys.iter().position(|&k| k == key && k != 0).map(|s| s as u32)
    }

    pub fn begin(&mut self) {
        self.rec = Some(Vec::new());
    }

    pub fn end(&mut self) -> LeafUndos {
        LeafUndos(self.rec.take().unwrap_or_default())
    }

    /// The directory of the bottom level at `va` of `words` words: where it was, or a new bump allocation
    /// (None: the arena of `limit` words is full).
    pub fn directory(&mut self, va: u64, words: u32, limit: u32) -> Option<u32> {
        match self.dirs.get(&va) {
            Some(&(d, w)) if w == words => Some(d),
            _ => {
                let d = self.next;
                if u64::from(d) + u64::from(words) > u64::from(limit) {
                    return None;
                }
                if let Some(r) = self.rec.as_mut() {
                    r.push(LeafUndo::Dir { va, old: self.dirs.get(&va).copied(), old_next: self.next });
                }
                self.next = d + words;
                self.dirs.insert(va, (d, words));
                self.dmap_sync(va);
                Some(d)
            }
        }
    }

    /// The key written for `slot`; the one it replaces.
    pub fn set_key(&mut self, slot: u32, key: u32) -> u32 {
        let old = self.keys[slot as usize];
        if old != key
            && let Some(r) = self.rec.as_mut()
        {
            r.push(LeafUndo::Key { slot, old });
        }
        self.keys[slot as usize] = key;
        old
    }

    /// Undoes `undos` (newest first); the key words the buffer must be given back: `(slot, key)`.
    pub fn undo(&mut self, undos: LeafUndos) -> Vec<(u32, u32)> {
        let mut words = Vec::new();
        for u in undos.0.into_iter().rev() {
            match u {
                LeafUndo::Dir { va, old, old_next } => {
                    match old {
                        Some(o) => self.dirs.insert(va, o),
                        None => self.dirs.remove(&va),
                    };
                    self.next = old_next;
                    self.dmap_sync(va);
                }
                LeafUndo::Key { slot, old } => {
                    self.keys[slot as usize] = old;
                    words.push((slot, old));
                }
            }
        }
        words
    }
}

/// The statistics an encode adds (`rt_call`'s counters, in the order of `State::counters`).
pub(crate) const COUNTERS: usize = 14;
pub(crate) type Counters = [u64; COUNTERS];

/// One outstanding pre-encode (ended, neither adopted nor aborted).
pub(crate) struct Tx {
    /// The command buffer's handle.
    pub id: u64,
    pub undos: Undos,
    /// What the piece added to the statistics.
    pub delta: Counters,
    /// The piece left work open (a deferred group or leaf directories): it cannot stand.
    pub dirty: bool,
}

/// The outstanding pre-encodes, oldest first: they are adopted from the front and aborted from the back, so
/// the state is always the one of a plain encode of the pieces that stand, in order.
#[derive(Default)]
pub(crate) struct TxQueue(Vec<Tx>);

impl TxQueue {
    pub fn push(&mut self, tx: Tx) {
        self.0.push(tx);
    }

    pub fn contains(&self, id: u64) -> bool {
        self.0.iter().any(|t| t.id == id)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// The oldest, if it is `id` and can stand.
    pub fn adopt(&mut self, id: u64) -> Result<Tx, &'static str> {
        match self.0.first() {
            Some(t) if t.id == id && !t.dirty => Ok(self.0.remove(0)),
            Some(t) if t.id == id => Err("a pre-encode that left work open cannot stand"),
            _ => Err("only the oldest outstanding pre-encode can be adopted"),
        }
    }

    /// The newest, if it is `id`.
    pub fn abort(&mut self, id: u64) -> Result<Tx, &'static str> {
        match self.0.last() {
            Some(t) if t.id == id => Ok(self.0.pop().expect("one")),
            _ => Err("only the newest outstanding pre-encode can be aborted"),
        }
    }
}

/// `after - before`, per counter.
pub(crate) fn delta(before: &Counters, after: &Counters) -> Counters {
    std::array::from_fn(|i| after[i].wrapping_sub(before[i]))
}

/// `now - delta`, per counter.
pub(crate) fn subtract(now: &mut Counters, d: &Counters) {
    for i in 0..COUNTERS {
        now[i] = now[i].wrapping_sub(d[i]);
    }
}

/// Whether a flight that began at `since` has been in the air too long. A flight that was not adopted yet
/// (`speculative`) is never overdue: its command buffer is not committed, so it cannot run.
pub(crate) fn overdue(speculative: bool, since: Instant, limit: Duration) -> bool {
    !speculative && since.elapsed() > limit
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id(n: usize) -> Id {
        n as Id
    }

    fn kept(structure: usize, size: u64) -> Kept {
        Kept { structure: id(structure), resource_id: structure as u64, signature: vec![1, 2], size }
    }

    #[test]
    fn a_kept_replacement_aborts_to_the_old_entry_and_bytes() {
        let mut l = Ledger::default();
        l.kept_insert(7, kept(0x10, 100));
        l.begin();
        let old = l.kept_insert(7, kept(0x20, 300)).expect("replaced");
        assert_eq!(old.structure, id(0x10));
        assert_eq!((l.kept_bytes(), l.kept()[&7].structure), (300, id(0x20)));
        let undos = l.end();
        let dropped = l.undo(undos);
        assert_eq!((l.kept_bytes(), l.kept()[&7].structure), (100, id(0x10)));
        assert_eq!(dropped, Dropped { structures: vec![0x20], headers: vec![] });
    }

    #[test]
    fn a_new_kept_entry_aborts_to_none() {
        let mut l = Ledger::default();
        l.begin();
        l.kept_insert(7, kept(0x20, 300));
        let undos = l.end();
        let d = l.undo(undos);
        assert!(l.kept().is_empty());
        assert_eq!(l.kept_bytes(), 0);
        assert_eq!(d.structures, vec![0x20]);
    }

    #[test]
    fn adopting_keeps_everything() {
        let mut l = Ledger::default();
        l.begin();
        l.kept_insert(7, kept(0x20, 300));
        l.top_insert(9, (id(0x30), 64, id(0x31)));
        l.top_meta_insert(9, (5, 0));
        let undos = l.end();
        assert_eq!(undos.len(), 3);
        drop(undos); // adopt: the records are dropped
        assert_eq!((l.kept_bytes(), l.kept().len(), l.tops().len(), l.top_meta()[&9]), (300, 1, 1, (5, 0)));
    }

    #[test]
    fn an_aborted_top_level_leaves_the_refit_source_of_the_next_one_as_before() {
        let mut l = Ledger::default();
        l.top_insert(9, (id(0x30), 64, id(0x31)));
        l.top_meta_insert(9, (5, 2));
        l.begin();
        let old = l.top_insert(9, (id(0x40), 64, id(0x41))).expect("replaced");
        l.top_meta_insert(9, (5, 3));
        assert_eq!(old.0, id(0x30));
        let undos = l.end();
        let d = l.undo(undos);
        // The refit source of the next TLAS is the structure from before the aborted one.
        assert_eq!((l.tops()[&9].0, l.top_meta()[&9]), (id(0x30), (5, 2)));
        // The aborted one's objects go back; the old one is live again and is never handed back.
        assert_eq!(d, Dropped { structures: vec![0x40], headers: vec![0x41] });
    }

    /// `TARPON_RT_TLAS_REUSE`: a top level built into the structure (and header) its destination already had
    /// replaces the entry with an equal one; aborting it hands back nothing that the entry that returns holds.
    #[test]
    fn an_aborted_reused_top_level_hands_back_only_what_it_made() {
        let mut l = Ledger::default();
        l.top_insert(9, (id(0x30), 4096, id(0x31)));
        l.begin();
        // Same structure and header, built again in place.
        l.top_insert(9, (id(0x30), 4096, id(0x31)));
        // Same structure, a new header (cannot happen today; the rule is per object).
        l.top_insert(9, (id(0x30), 4096, id(0x32)));
        // A bigger one: new structure and header.
        l.top_insert(9, (id(0x40), 8192, id(0x41)));
        let u = l.end();
        let d = l.undo(u);
        assert_eq!(l.tops()[&9], (id(0x30), 4096, id(0x31)));
        // Newest first: 0x40/0x41 made by the third, 0x32 by the second, nothing by the first.
        assert_eq!(d, Dropped { structures: vec![0x40], headers: vec![0x41, 0x32] });
        // A reused top level on its own: nothing at all is handed back.
        l.begin();
        l.top_insert(9, (id(0x30), 4096, id(0x31)));
        let u = l.end();
        assert_eq!(l.undo(u), Dropped::default());
        assert_eq!(l.tops()[&9], (id(0x30), 4096, id(0x31)));
    }

    #[test]
    fn a_new_top_level_aborts_to_none() {
        let mut l = Ledger::default();
        l.begin();
        l.top_insert(9, (id(0x40), 64, id(0x41)));
        l.top_meta_insert(9, (5, 0));
        let u = l.end();
        l.undo(u);
        assert!(l.tops().is_empty() && l.top_meta().is_empty());
    }

    #[test]
    fn three_outstanding_aborted_newest_first_with_the_first_adopted_equal_the_first_alone() {
        let mut l = Ledger::default();
        let mut alone = Ledger::default();
        // Piece 1: a build at 7, a top at 9.
        let piece = |l: &mut Ledger| {
            l.kept_insert(7, kept(0x10, 100));
            l.top_insert(9, (id(0x30), 64, id(0x31)));
            l.top_meta_insert(9, (5, 0));
        };
        l.begin();
        piece(&mut l);
        let first = l.end();
        piece(&mut alone);
        // Pieces 2 and 3 replace and add.
        l.begin();
        l.kept_insert(7, kept(0x20, 200));
        l.kept_insert(8, kept(0x21, 50));
        l.exact_seen_insert(7);
        let second = l.end();
        l.begin();
        l.top_insert(9, (id(0x40), 64, id(0x41)));
        l.top_meta_insert(9, (5, 1));
        l.kept_insert(7, kept(0x22, 10));
        l.hash_slot(7);
        let third = l.end();
        // Piece 1 is adopted (its records dropped); the rest abort, newest first.
        drop(first);
        let d3 = l.undo(third);
        let d2 = l.undo(second);
        assert_eq!(d3.structures, vec![0x22, 0x40]);
        assert_eq!(d2.structures, vec![0x21, 0x20]);
        assert_eq!(l.kept_bytes(), alone.kept_bytes());
        assert_eq!(l.kept().keys().collect::<std::collections::BTreeSet<_>>(), alone.kept().keys().collect());
        assert_eq!(l.kept()[&7].structure, alone.kept()[&7].structure);
        assert_eq!(l.tops()[&9], alone.tops()[&9]);
        assert_eq!(l.top_meta()[&9], alone.top_meta()[&9]);
        assert!(l.hash_slots.is_empty() && l.exact_seen.is_empty());
    }

    #[test]
    fn nothing_is_recorded_without_a_journal() {
        let mut l = Ledger::default();
        l.kept_insert(7, kept(0x10, 100));
        assert!(!l.recording());
        l.begin();
        let u = l.end();
        assert_eq!(u.len(), 0);
    }

    #[test]
    fn the_hash_slot_and_the_seen_set_are_restored() {
        let mut l = Ledger::default();
        assert_eq!(l.hash_slot(1), 0);
        l.begin();
        assert_eq!(l.hash_slot(1), 0, "an existing slot is no change");
        assert_eq!(l.hash_slot(2), 1);
        assert!(l.exact_seen_insert(5));
        assert!(!l.exact_seen_insert(5));
        let u = l.end();
        l.undo(u);
        // The next request for 2 gets the slot it would have had.
        assert_eq!(l.hash_slot(2), 1);
        assert!(l.exact_seen_insert(5));
    }

    #[test]
    fn the_leaf_book_restores_directories_next_and_keys() {
        let mut b = LeafBook::new(100, 8);
        assert_eq!(b.directory(0xA, 10, 1000), Some(100));
        assert_eq!(b.set_key(3, 0x77), 0);
        b.begin();
        // A rebuild with the same shape reuses its place; a new shape and a new bottom level allocate.
        assert_eq!(b.directory(0xA, 10, 1000), Some(100));
        assert_eq!(b.directory(0xA, 12, 1000), Some(110));
        assert_eq!(b.directory(0xB, 5, 1000), Some(122));
        assert_eq!(b.set_key(3, 0x77), 0x77, "the same key again is no change");
        assert_eq!(b.set_key(4, 0x88), 0);
        let u = b.end();
        assert_eq!((b.next(), b.dirs()[&0xA]), (127, (110, 12)));
        let words = b.undo(u);
        assert_eq!((b.next(), b.dirs()[&0xA], b.dirs().contains_key(&0xB)), (110, (100, 10), false));
        assert_eq!((b.key(3), b.key(4)), (0x77, 0));
        assert_eq!(words, vec![(4, 0)]);
        // Exactly the allocation a plain world gives next.
        assert_eq!(b.directory(0xB, 5, 1000), Some(110));
    }

    #[test]
    fn a_full_arena_changes_nothing() {
        let mut b = LeafBook::new(100, 2);
        b.begin();
        assert_eq!(b.directory(1, 50, 160), Some(100));
        assert_eq!(b.directory(2, 50, 160), None);
        assert_eq!(b.directory(3, 5, 160), Some(150));
        assert_eq!(b.next(), 155);
        let u = b.end();
        b.undo(u);
        assert_eq!(b.next(), 100);
    }

    #[test]
    fn a_flight_that_was_not_adopted_never_times_out() {
        let long_ago = Instant::now() - Duration::from_secs(60);
        let limit = Duration::from_secs(5);
        assert!(!overdue(true, long_ago, limit));
        assert!(overdue(false, long_ago, limit));
        assert!(!overdue(false, Instant::now(), limit));
    }

    fn tx(id: u64, dirty: bool) -> Tx {
        Tx { id, undos: Undos(Vec::new()), delta: [0; COUNTERS], dirty }
    }

    #[test]
    fn pre_encodes_are_adopted_oldest_first_and_aborted_newest_first() {
        let mut q = TxQueue::default();
        for id in [1, 2, 3] {
            q.push(tx(id, false));
        }
        assert!(q.adopt(2).is_err(), "not the oldest");
        assert!(q.abort(2).is_err(), "not the newest");
        assert!(q.adopt(1).is_ok());
        assert!(q.abort(3).is_ok());
        assert!(q.abort(3).is_err(), "gone");
        assert_eq!(q.len(), 1);
        assert!(q.contains(2) && !q.contains(3));
        assert!(q.adopt(2).is_ok());
    }

    #[test]
    fn a_piece_that_left_work_open_cannot_be_adopted() {
        let mut q = TxQueue::default();
        q.push(tx(1, true));
        assert!(q.adopt(1).is_err());
        assert!(q.abort(1).is_ok());
    }

    #[test]
    fn counters_subtract_exactly() {
        let before: Counters = std::array::from_fn(|i| i as u64 * 10);
        let mut now = before;
        now[2] += 5;
        now[13] += 1;
        let d = delta(&before, &now);
        assert_eq!((d[2], d[13], d[0]), (5, 1, 0));
        let mut again = now;
        subtract(&mut again, &d);
        assert_eq!(again, before);
    }
}
