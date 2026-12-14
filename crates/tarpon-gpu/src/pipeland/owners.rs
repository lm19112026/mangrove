//! Step 1a.2 (`TARPON_PIPELAND=owners`): what a host copy keeps for the
//! flights whose shaders write it belongs to a flight, not to the copy.
//!
//! A host copy (`crate::shadow::Shadow`) keeps, while shaders of a
//! submission may write it:
//!
//! - its tracker's armed pages (`crate::watch::Tracked::arm`): a title
//!   write there first saves the page's bytes, so the copy-back keeps both
//!   writers' bytes;
//! - the ranges declared written and not yet copied back (`pending`);
//! - the bytes of those ranges before the GPU ran (a snapshot), with the
//!   64 KiB pieces already compared.
//!
//! Until now these were per copy: the last copy-back of a copy cleared the
//! snapshot and disarmed every page, and a landing disarmed every page its
//! flight armed (`Shadow::disarm_undeclared`). That is right while one
//! submission at a time owns a copy. With a landing running beside a
//! preparation (step 1a.4), or a flight arming at launch while the one
//! ahead of it is in the air, the landing would disarm what the later
//! flight armed (a title write there then keeps the title's page whole and
//! drops the shaders' bytes), and could clear its snapshot.
//!
//! With the part on, each of them carries its owner: the fence value of
//! the flight (the value its preparation will be launched with, or less:
//! any value above every flight launched before it and at most its own).
//! Flights land in fence order, so a landing of value `v` ends what every
//! owner `<= v` kept, and nothing of a later one. With the part off every
//! owner is [`ALL`]: one owner, which is exactly the behaviour before.
//!
//! The arming runs and the pending set are plain std, so their tests run
//! natively.

use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};

/// Since the last frame line: disarms by a landing that left a later
/// flight's armed pages, and declarations of a range another flight still
/// had pending. Both are where one owner a copy (the part off) would have
/// dropped what the later flight kept.
static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frame line of step 1a.2, or `None` with it off; the counters start
/// again.
pub(crate) fn line(frames: f64) -> Option<String> {
    let k = KEPT.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if !super::config().owners {
        return None;
    }
    let f = frames.max(f64::MIN_POSITIVE);
    Some(format!(
        "pipelined landing (TARPON_PIPELAND=owners): per frame, landings' disarms that left a later flight's \
         armed pages {:.2}, declarations of a range another flight still had pending {:.2} (each kept what one \
         owner per copy dropped)",
        k[0] as f64 / f,
        k[1] as f64 / f,
    ))
}

/// The owner of everything with `TARPON_PIPELAND=owners` off: a landing
/// of [`ALL`] ends all of it, as before the part.
pub(crate) const ALL: u64 = u64::MAX;

/// The owner a fence value stands for: itself with the part on, else
/// [`ALL`].
pub(crate) fn owner(value: u64) -> u64 {
    #[cfg(test)]
    if let Some(on) = TEST_OWNERS.with(std::cell::Cell::get) {
        return if on { value } else { ALL };
    }
    if super::config().owners { value } else { ALL }
}

#[cfg(test)]
thread_local! {
    /// Tests: the part on or off for this thread alone (`None`: as
    /// [`super::config`] says), so a test of it runs beside the others.
    static TEST_OWNERS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests: the part on for this thread until dropped.
#[cfg(test)]
pub(crate) struct OwnersOn(Option<bool>);

#[cfg(test)]
impl OwnersOn {
    pub(crate) fn new() -> Self {
        OwnersOn(TEST_OWNERS.with(|c| c.replace(Some(true))))
    }
}

#[cfg(test)]
impl Drop for OwnersOn {
    fn drop(&mut self) {
        TEST_OWNERS.with(|c| c.set(self.0));
    }
}

/// One owner's armed pages, as runs `[first, last)`, sorted, apart and not
/// touching (runs armed that meet merge): a root view declares its copy
/// from its address to the end, the world's 174 MB heap many times a
/// submission, and a set entry per page cost 30 microseconds a
/// declaration; descriptor tables arm many sub-ranges end to end, and the
/// write handler checks a page under the guards' lock.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub(crate) struct Runs {
    pub(crate) armed: Vec<(usize, usize)>,
    /// Pages of those runs that are not armed any more.
    pub(crate) unarmed: BTreeSet<usize>,
}

impl Runs {
    /// Whether page `page` is armed.
    pub(crate) fn armed(&self, page: usize) -> bool {
        // The first run ending after `page` is the only one that can hold it.
        let i = self.armed.partition_point(|&(_, last)| last <= page);
        self.armed.get(i).is_some_and(|&(first, _)| first <= page) && !self.unarmed.contains(&page)
    }

    /// Arms pages `[first, last)`.
    pub(crate) fn arm(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        if !self.unarmed.is_empty() {
            let pages: Vec<usize> = self.unarmed.range(first..last).copied().collect();
            for page in pages {
                self.unarmed.remove(&page);
            }
        }
        // Runs `[lo, hi)` overlap or touch the new one: it replaces them.
        let lo = self.armed.partition_point(|&(_, b)| b < first);
        let hi = self.armed.partition_point(|&(a, _)| a <= last);
        if lo + 1 == hi && self.armed[lo].0 <= first && last <= self.armed[lo].1 {
            return;
        }
        let run = if lo < hi {
            (self.armed[lo].0.min(first), self.armed[hi - 1].1.max(last))
        } else {
            (first, last)
        };
        self.armed.splice(lo..hi, [run]);
    }
}

/// The armed pages of a tracker, by owner. Few owners at a time (the
/// flights in the air and the one landing), so a page's check is a search
/// in each.
#[derive(Default, Debug)]
pub(crate) struct Arming {
    owners: Vec<(u64, Runs)>,
}

impl Arming {
    /// Whether some owner has page `page` armed.
    pub(crate) fn armed(&self, page: usize) -> bool {
        self.owners.iter().any(|(_, r)| r.armed(page))
    }

    /// `owner` arms pages `[first, last)`.
    pub(crate) fn arm(&mut self, owner: u64, first: usize, last: usize) {
        if first >= last {
            return;
        }
        match self.owners.iter_mut().find(|(o, _)| *o == owner) {
            Some((_, r)) => r.arm(first, last),
            None => {
                let mut r = Runs::default();
                r.arm(first, last);
                self.owners.push((owner, r));
            }
        }
    }

    /// Page `page` needs no saving any more for owners `<= upto` (their
    /// copy-back of it is under way): unarmed in each that has it armed.
    /// Whether some owner still has it armed.
    pub(crate) fn unarm(&mut self, page: usize, upto: u64) -> bool {
        for (o, r) in &mut self.owners {
            if *o <= upto && r.armed(page) {
                r.unarmed.insert(page);
            }
        }
        self.armed(page)
    }

    /// Owners `<= upto` are done (landed): nothing of theirs stays armed.
    pub(crate) fn disarm(&mut self, upto: u64) {
        let before = self.owners.len();
        self.owners.retain(|(o, _)| *o > upto);
        if !self.owners.is_empty() && self.owners.len() < before {
            KEPT[0].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Whether no owner has anything armed (or unarmed) left.
    pub(crate) fn is_empty(&self) -> bool {
        self.owners.is_empty()
    }

    /// The owners with runs, in the order they first armed.
    #[cfg(test)]
    pub(crate) fn owners(&self) -> Vec<u64> {
        self.owners.iter().map(|(o, _)| *o).collect()
    }

    /// One owner's runs.
    #[cfg(test)]
    pub(crate) fn runs(&self, owner: u64) -> Option<&Runs> {
        self.owners
            .iter()
            .find_map(|(o, r)| (*o == owner).then_some(r))
    }
}

/// The ranges `[from, to)` of a host copy declared written by shaders and
/// not yet copied back, each with its owner.
#[derive(Default, Debug)]
pub(crate) struct Pending {
    set: HashSet<(usize, usize, u64)>,
}

impl Pending {
    /// `owner`'s shaders may write `[from, to)` until its copy-back.
    pub(crate) fn insert(&mut self, from: usize, to: usize, owner: u64) {
        if self.set.insert((from, to, owner))
            && owner != ALL
            && self
                .set
                .iter()
                .any(|&(a, e, o)| a == from && e == to && o != owner)
        {
            KEPT[1].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The landing of `upto` copied `[from, to)` back: the range is done
    /// for every owner `<= upto` (its own: a preparation's owner may be
    /// below its fence value, and a flight may have declared under two).
    /// Whether no owner `<= upto` has a range left: their snapshots and
    /// armed pages end then.
    pub(crate) fn remove(&mut self, from: usize, to: usize, upto: u64) -> bool {
        self.set
            .retain(|&(a, e, o)| !(a == from && e == to && o <= upto));
        self.none_upto(upto)
    }

    /// Whether no owner `<= upto` has a range left (a landing of `upto` may
    /// disarm what they armed).
    pub(crate) fn none_upto(&self, upto: u64) -> bool {
        self.set.iter().all(|&(_, _, o)| o > upto)
    }

    /// Whether some owner's range meets `[from, to)`.
    pub(crate) fn overlaps(&self, from: usize, to: usize) -> bool {
        self.set.iter().any(|&(a, e, _)| a < to && e > from)
    }

    /// The ranges meeting `[from, to)`, whoever owns them (a range two
    /// owners declared comes twice).
    pub(crate) fn overlapping(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.set
            .iter()
            .filter(|&&(a, e, _)| a < to && e > from)
            .map(|&(a, e, _)| (a, e))
            .collect()
    }

    /// Whether no range of any owner is pending.
    pub(crate) fn is_empty(&self) -> bool {
        self.set.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator (no crate for tests).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % n
        }
    }

    /// With the part off every owner is `ALL`: arming, unarming and
    /// disarming are those of one set of runs (the code before the part),
    /// page by page, over random sequences.
    #[test]
    fn pipeland_owners_all_is_the_single_owner_of_before() {
        let mut rng = Lcg(7);
        for _ in 0..200 {
            let (mut one, mut many) = (Runs::default(), Arming::default());
            for _ in 0..60 {
                match rng.next(10) {
                    0..=5 => {
                        let a = rng.next(64) as usize;
                        let b = a + rng.next(12) as usize;
                        one.arm(a, b);
                        many.arm(ALL, a, b);
                    }
                    6..=8 => {
                        let p = rng.next(80) as usize;
                        if one.armed(p) {
                            one.unarmed.insert(p);
                        }
                        many.unarm(p, ALL);
                    }
                    _ => {
                        one = Runs::default();
                        many.disarm(ALL);
                    }
                }
                for p in 0..80 {
                    assert_eq!(one.armed(p), many.armed(p), "page {p}");
                }
            }
        }
    }

    /// Flights land in fence order: a landing of `v` disarms owners `<= v`
    /// and leaves every later owner's pages armed as that owner armed
    /// them, whatever pages they share and in whatever order the arming
    /// and landings interleave (a landing beside a preparation, a flight
    /// arming at launch while the one ahead is in the air).
    #[test]
    fn pipeland_owners_a_landing_disarms_only_its_own_and_older() {
        let mut rng = Lcg(11);
        for _ in 0..300 {
            let mut arming = Arming::default();
            // The model: per owner, its pages armed and not unarmed.
            let mut model: Vec<(u64, BTreeSet<usize>)> = Vec::new();
            let (mut landed, mut newest) = (0u64, 1u64);
            for _ in 0..80 {
                match rng.next(10) {
                    0..=4 => {
                        if newest == landed {
                            newest += 1;
                        }
                        // An owner not landed arms (the newest, or one
                        // still in the air).
                        let o = landed + 1 + rng.next(newest - landed);
                        let a = rng.next(48) as usize;
                        let b = a + rng.next(10) as usize;
                        arming.arm(o, a, b);
                        match model.iter_mut().find(|(m, _)| *m == o) {
                            Some((_, s)) => s.extend(a..b),
                            None if a < b => model.push((o, (a..b).collect())),
                            None => {}
                        }
                    }
                    5 => newest += 1,
                    6..=7 if landed < newest => {
                        // The oldest in the air lands: its copy-back
                        // unarms its pages first, then it disarms.
                        let v = landed + 1;
                        let p = rng.next(60) as usize;
                        arming.unarm(p, v);
                        for (o, s) in &mut model {
                            if *o <= v {
                                s.remove(&p);
                            }
                        }
                        arming.disarm(v);
                        model.retain(|(o, _)| *o > v);
                        landed = v;
                    }
                    _ => {}
                }
                for p in 0..60 {
                    let want = model.iter().any(|(_, s)| s.contains(&p));
                    assert_eq!(arming.armed(p), want, "page {p} after landing {landed}");
                }
                assert!(arming.owners().iter().all(|&o| o > landed));
            }
        }
    }

    /// A copy-back unarms a page for its own owner only: a later owner that
    /// armed the same page keeps it armed (its own copy-back is still to
    /// come).
    #[test]
    fn pipeland_owners_unarm_keeps_later_owners_armed() {
        let mut a = Arming::default();
        a.arm(5, 0, 4);
        a.arm(6, 2, 8);
        assert!(a.unarm(3, 5), "owner 6 still has page 3 armed");
        assert!(!a.unarm(1, 5), "page 1 was owner 5's alone");
        a.disarm(5);
        assert_eq!(a.owners(), [6]);
        assert!(a.armed(3) && a.armed(2) && !a.armed(1));
        assert_eq!(a.runs(6).map(|r| r.armed.clone()), Some(vec![(2, 8)]));
        a.disarm(6);
        assert!(a.is_empty());
    }

    /// The part on for the thread: owners are fence values; off: `ALL`.
    #[test]
    fn pipeland_owners_switch_maps_values() {
        let before = owner(9);
        {
            let _on = OwnersOn::new();
            assert_eq!(owner(9), 9);
        }
        assert_eq!(owner(9), before);
    }

    /// The pending set: an owner's last copy-back is told, another owner's
    /// range on the same bytes does not keep it pending, and a landing may
    /// disarm only when no owner up to it has a range left.
    #[test]
    fn pipeland_owners_pending_is_per_owner() {
        let mut p = Pending::default();
        p.insert(0, 100, 5);
        p.insert(0, 100, 6);
        p.insert(200, 300, 5);
        assert!(p.overlaps(50, 60) && !p.overlaps(100, 200));
        assert_eq!(p.overlapping(0, 1).len(), 2, "both owners' range");
        assert!(!p.none_upto(5));
        assert!(!p.remove(0, 100, 5), "owner 5 still has [200, 300)");
        assert_eq!(p.overlapping(0, 1).len(), 1, "owner 6's range stays");
        assert!(p.remove(200, 300, 5), "owner 5's last");
        assert!(p.none_upto(5) && !p.none_upto(6));
        assert!(p.remove(0, 100, 6));
        assert!(p.is_empty());
        // One owner (the part off): the last removal is the set's last.
        let mut q = Pending::default();
        q.insert(0, 10, ALL);
        q.insert(5, 20, ALL);
        assert!(!q.remove(0, 10, ALL));
        assert!(!q.none_upto(ALL));
        assert!(q.remove(5, 20, ALL) && q.is_empty() && q.none_upto(ALL));
        // A preparation's owner below its fence value (a lost mark's probe
        // took a value meanwhile): its landing still ends the range.
        let mut r = Pending::default();
        r.insert(0, 10, 10);
        r.insert(0, 10, 12);
        assert!(r.remove(0, 10, 11), "owner 10's range ends at landing 11");
        assert!(!r.none_upto(12) && r.overlaps(0, 10), "owner 12's stays");
    }
}
