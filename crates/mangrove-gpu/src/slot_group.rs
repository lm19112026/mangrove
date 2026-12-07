//! One take of a view heap's lock per heap per list for table slots
//! (`MANGROVE_SLOT_GROUP=1`, off by default; `=check` to verify).
//!
//! Today (#796) a list's consecutive table slots of one heap are looked up
//! under one take of `Viewed.inner`; any other step ends the run. In a world
//! frame that is ~20,500 takes for ~51,000 slots, almost all of them repeats
//! of a heap within the same list (`MANGROVE_SLOT_RUNS=1`).
//!
//! With the switch set, a list keeps one pending index list per heap and
//! looks them all up before a step that needs today's order ([`barrier`])
//! and at its end. A slot's lookup only queues the ranges it views
//! (`Batch::add`); the copy is done at the batch's next flush, so the steps
//! crossed (other heaps' slots, refreshes, constants, fills and snapshots,
//! textures, heaps, page tables) only queue more or read title memory. The
//! barriers are those that flush the batch or change slots: a shader write
//! (it snapshots the host copy for the copy-back), a title copy or move, host
//! work, and a table remade.
//!
//! A later lookup reads the slot as it is then, which the title may have
//! rewritten since: `Step::Slot` already brings "the current buffer view"
//! up to date, and what the title's threads write meanwhile is for later
//! submissions.
//!
//! `=check` runs today's lookups (they do the work) and, at each barrier,
//! reads the same slots again under one take: a slot whose view differs is a
//! race if the slot was changed in between (by the title, the host, or a
//! release, counted per slot under the same lock), and an error otherwise.

use std::sync::atomic::{AtomicU64, Ordering};

/// The switch's setting.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// One take per heap per list.
    On,
    /// Today's lookups, checked against one take per heap per list.
    Check,
}

/// `MANGROVE_SLOT_GROUP`: unset or `0` off, `check` checks, else on.
pub(crate) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("MANGROVE_SLOT_GROUP").as_deref() {
            Err(_) | Ok("") | Ok("0") => Mode::Off,
            Ok("check") => Mode::Check,
            Ok(_) => Mode::On,
        };
        if mode != Mode::Off {
            tracing::info!(
                ?mode,
                "table slots looked up once per heap per list (MANGROVE_SLOT_GROUP)"
            );
        }
        mode
    })
}

/// Whether `=check` is set.
pub(crate) fn check() -> bool {
    mode() == Mode::Check
}

/// A list step's kind, as far as the rule needs it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Copy,
    Move,
    Fill,
    Snapshot,
    Constant,
    Refresh,
    Slot,
    Table,
    Host,
    /// Unmarked GPU write (flushes pending refreshes before taking its snapshot).
    GpuWrite,
    /// Marked GPU write (or aliased write under prep-ranges overlap): does not
    /// flush the batch or modify heap slots, so grouped slot lookups can cross it.
    GpuWriteMarked,
    Texture,
    Heap,
    Memory,
}

/// Whether pending slot lookups must be done before a step of `kind`: it
/// flushes the batch or changes slots, so it needs today's order.
pub(crate) fn barrier(kind: Kind) -> bool {
    matches!(
        kind,
        Kind::GpuWrite | Kind::Copy | Kind::Move | Kind::Host | Kind::Table
    )
}

/// A list's pending lookups: per heap (keyed by `K`), its slot indices in
/// the order asked, heaps in first-seen order.
pub(crate) struct Groups<K> {
    heaps: Vec<(K, Vec<u32>)>,
    spare: Vec<Vec<u32>>,
}

impl<K: PartialEq> Default for Groups<K> {
    fn default() -> Self {
        Self {
            heaps: Vec::new(),
            spare: Vec::new(),
        }
    }
}

impl<K: PartialEq> Groups<K> {
    /// Starts with recycled index buffers carried across lists of a submission.
    pub(crate) fn with_spare(spare: Vec<Vec<u32>>) -> Self {
        Self {
            heaps: Vec::new(),
            spare,
        }
    }

    /// Returns recycled index buffers (any remaining groups are cleared first).
    pub(crate) fn into_spare(mut self) -> Vec<Vec<u32>> {
        for (_, mut indices) in self.heaps.drain(..) {
            indices.clear();
            self.spare.push(indices);
        }
        self.spare
    }
    pub(crate) fn push(&mut self, heap: K, index: u32) {
        if let Some((k, indices)) = self.heaps.last_mut()
            && *k == heap
        {
            indices.push(index);
            return;
        }
        match self.heaps.iter_mut().find(|(k, _)| *k == heap) {
            Some((_, indices)) => indices.push(index),
            None => {
                let mut indices = self.spare.pop().unwrap_or_default();
                indices.push(index);
                self.heaps.push((heap, indices));
            }
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.heaps.is_empty()
    }

    /// Calls `f` with each `(heap, indices)` pair in first-seen order and
    /// recycles cleared index vectors for later barriers in the same list.
    pub(crate) fn drain_with(&mut self, mut f: impl FnMut(K, &[u32])) {
        for (heap, mut indices) in self.heaps.drain(..) {
            f(heap, &indices);
            indices.clear();
            self.spare.push(indices);
        }
    }

    /// The pending lookups, heaps in first-seen order; none are left.
    #[cfg(test)]
    pub(crate) fn drain(&mut self) -> std::vec::Drain<'_, (K, Vec<u32>)> {
        self.heaps.drain(..)
    }
}

/// What a `=check` comparison found for one slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Outcome {
    Same,
    /// Differs, and the title changed the slot in between.
    TitleRace,
    /// Differs, and the host changed it in between (`make_null`, `evict`).
    HostRace,
    /// Differs, and a release removed it in between.
    Released,
    /// Differs with no change of the slot in between.
    Error,
}

/// One slot's comparison: whether its view differs, and its changes (title,
/// host, release) at the earlier read and now.
pub(crate) fn classify(differs: bool, then: [u64; 3], now: [u64; 3]) -> Outcome {
    if !differs {
        Outcome::Same
    } else if now[0] != then[0] {
        Outcome::TitleRace
    } else if now[1] != then[1] {
        Outcome::HostRace
    } else if now[2] != then[2] {
        Outcome::Released
    } else {
        Outcome::Error
    }
}

#[derive(Clone, Copy)]
enum N {
    /// Takes made by one-per-heap lookups, and their slots.
    Takes,
    Slots,
    /// `=check`: slots compared, by outcome.
    Same,
    TitleRace,
    HostRace,
    Released,
    Error,
}
const COUNT: usize = N::Error as usize + 1;
static C: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];

/// A one-per-heap lookup of `slots` slots.
pub(crate) fn took(slots: usize) {
    C[N::Takes as usize].fetch_add(1, Ordering::Relaxed);
    C[N::Slots as usize].fetch_add(slots as u64, Ordering::Relaxed);
}

pub(crate) fn compared(outcome: Outcome) {
    let n = match outcome {
        Outcome::Same => N::Same,
        Outcome::TitleRace => N::TitleRace,
        Outcome::HostRace => N::HostRace,
        Outcome::Released => N::Released,
        Outcome::Error => N::Error,
    };
    C[n as usize].fetch_add(1, Ordering::Relaxed);
}

/// The frame report's line, per frame over `frames` frames.
pub(crate) fn log(frames: f64) {
    if mode() == Mode::Off || frames <= 0.0 {
        return;
    }
    let c = C.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let per = |n: N| c[n as usize] as f64 / frames;
    let compared: u64 = [N::Same, N::TitleRace, N::HostRace, N::Released, N::Error]
        .iter()
        .map(|&n| c[n as usize])
        .sum();
    let per_mille = |n: N| {
        if compared == 0 {
            0.0
        } else {
            1000.0 * c[n as usize] as f64 / compared as f64
        }
    };
    tracing::info!(
        "slot groups per frame: takes {:.0} for {:.0} slots ({:.2} a take); checked {:.0} slots: same {:.0}, \
         rewritten in between by the title {:.0} ({:.2} per thousand), by the host {:.0} ({:.2} per thousand), \
         released {:.0} ({:.2} per thousand), errors {:.0} (MANGROVE_SLOT_GROUP={:?})",
        per(N::Takes),
        per(N::Slots),
        if c[N::Takes as usize] == 0 {
            0.0
        } else {
            c[N::Slots as usize] as f64 / c[N::Takes as usize] as f64
        },
        compared as f64 / frames,
        per(N::Same),
        per(N::TitleRace),
        per_mille(N::TitleRace),
        per(N::HostRace),
        per_mille(N::HostRace),
        per(N::Released),
        per_mille(N::Released),
        per(N::Error),
        mode(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_barrier_kind_needs_todays_order() {
        for kind in [
            Kind::GpuWrite,
            Kind::Copy,
            Kind::Move,
            Kind::Host,
            Kind::Table,
        ] {
            assert!(barrier(kind), "{kind:?} flushes the batch or changes slots");
        }
    }

    #[test]
    fn steps_that_only_queue_or_read_are_crossed() {
        for kind in [
            Kind::Slot,
            Kind::Refresh,
            Kind::Constant,
            Kind::Fill,
            Kind::Snapshot,
            Kind::GpuWriteMarked,
            Kind::Texture,
            Kind::Heap,
            Kind::Memory,
        ] {
            assert!(
                !barrier(kind),
                "{kind:?} only queues ranges or reads title memory"
            );
        }
    }

    #[test]
    fn a_heap_asked_again_after_other_heaps_joins_its_first_group() {
        let mut groups = Groups::default();
        groups.push('a', 1);
        groups.push('b', 7);
        groups.push('a', 2);
        let got: Vec<_> = groups.drain().collect();
        assert_eq!(
            got,
            vec![('a', vec![1, 2]), ('b', vec![7])],
            "heaps in first-seen order"
        );
        assert!(groups.is_empty());
    }

    #[test]
    fn duplicate_indices_are_kept_in_order() {
        let mut groups = Groups::default();
        for index in [3, 3, 5, 3] {
            groups.push(0usize, index);
        }
        assert_eq!(
            groups.drain().collect::<Vec<_>>(),
            vec![(0, vec![3, 3, 5, 3])]
        );
    }

    #[test]
    fn a_list_that_ends_with_pending_lookups_hands_them_all_over() {
        let mut groups = Groups::default();
        groups.push(1u8, 10);
        groups.push(2u8, 20);
        assert!(!groups.is_empty());
        assert_eq!(groups.drain().count(), 2);
        assert!(groups.is_empty(), "nothing is left after the list's end");
    }

    #[test]
    fn a_difference_is_an_error_unless_the_slot_changed_in_between() {
        let then = [4, 1, 0];
        assert_eq!(classify(false, then, [9, 9, 9]), Outcome::Same);
        assert_eq!(classify(true, then, [5, 1, 0]), Outcome::TitleRace);
        assert_eq!(classify(true, then, [4, 2, 0]), Outcome::HostRace);
        assert_eq!(classify(true, then, [4, 1, 1]), Outcome::Released);
        assert_eq!(classify(true, then, then), Outcome::Error);
    }

    #[test]
    fn drain_with_recycles_buffers_and_preserves_order() {
        let mut groups = Groups::default();
        groups.push('a', 1);
        groups.push('a', 2);
        groups.push('b', 7);
        groups.push('a', 3);

        let mut seen = Vec::new();
        groups.drain_with(|k, idxs| seen.push((k, idxs.to_vec())));
        assert_eq!(seen, vec![('a', vec![1, 2, 3]), ('b', vec![7])]);
        assert!(groups.is_empty());
        assert_eq!(groups.spare.len(), 2);

        groups.push('c', 9);
        groups.drain_with(|k, idxs| seen.push((k, idxs.to_vec())));
        assert_eq!(seen.last(), Some(&('c', vec![9])));
        assert_eq!(groups.spare.len(), 2);

        let spare = groups.into_spare();
        assert_eq!(spare.len(), 2);
        let mut reused = Groups::with_spare(spare);
        reused.push('d', 42);
        let mut out = Vec::new();
        reused.drain_with(|k, idxs| out.push((k, idxs.to_vec())));
        assert_eq!(out, vec![('d', vec![42])]);
        assert_eq!(reused.into_spare().len(), 2);
    }
}
