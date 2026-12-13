//! Exact dependency barriers between dispatches (`MANGROVE_EXACT_BARRIERS`,
//! D2 step 2 of `plan-four-developments-2026-12-06.md`).
//!
//! A list's buffer barriers stand between dispatches as unordered-access
//! barriers of everything today (~433 a frame of GTA's line, where the
//! indirect dispatches' own are already scoped away,
//! `MANGROVE_D3D12_INDIRECT_SCOPE`). With the switch, each dispatch's
//! accesses — the buffers its root views name and the resources its tables'
//! slots name — decide whether one stands before it: a memory barrier
//! before dispatch D if and only if D's reads or writes overlap what a
//! dispatch since the last memory barrier wrote. Where nothing says what a
//! dispatch reaches (a root view no buffer of ours holds), its set is
//! everything and the barrier stands, as D3D12 asks.
//!
//! The title's barrier positions remain the upper bound: a dispatch with no
//! list barrier since the last memory barrier stands before no barrier, as
//! D3D12 orders it. A new list starts behind everything before it
//! (`exec::State::reset`) and a new compute encoder behind everything
//! before it (`exec::dispatch`); both clear the kept writes, as
//! [`crate::submit::Named::clear`] does for the named barriers.

use std::sync::OnceLock;

use super::*;

/// `MANGROVE_EXACT_BARRIERS=1` (off by default): a list's everything
/// barriers between dispatches stand only where the next dispatch reads or
/// writes what a dispatch since the last memory barrier wrote.
pub(crate) fn barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MANGROVE_EXACT_BARRIERS").is_ok_and(|v| v == "1");
        if on {
            tracing::info!(
                "a list's everything barriers between dispatches stand only where the next dispatch \
                 reads or writes what a dispatch since the last memory barrier wrote \
                 (MANGROVE_EXACT_BARRIERS=1)"
            );
        }
        on
    })
}

/// What one dispatch reads or writes, for the rule: the buffers and
/// textures it reaches — their [`order::Span`]s, whole — or everything,
/// where nothing says what it reaches.
#[derive(Clone, Debug, Default)]
pub(crate) struct AccessSet {
    /// The resources reached. Two sets overlap where either names the same
    /// Metal object (a byte range of one buffer apart only with
    /// [`crate::order::copy_regions`], as copies are told apart by it).
    spans: Vec<order::Span>,
    /// Everything: a dispatch whose accesses nothing names (a dynamic heap
    /// index without a declaration) reads and writes everything.
    unknown: bool,
}

impl AccessSet {
    /// Adds a resource the dispatch reaches.
    pub(crate) fn add(&mut self, span: order::Span) {
        if !self.spans.iter().any(|s| s.overlaps(&span)) {
            self.spans.push(span);
        }
    }

    /// Makes the set everything: a dispatch whose accesses nothing names
    /// (a dynamic heap index without a declaration) reads and writes
    /// everything.
    pub(crate) fn set_unknown(&mut self) {
        self.unknown = true;
    }

    /// Folds another set in: a dispatch's own accesses into the union of
    /// the dispatches since the last memory barrier.
    pub(crate) fn merge(&mut self, other: &AccessSet) {
        self.unknown |= other.unknown;
        for span in &other.spans {
            self.add(*span);
        }
    }

    /// Whether this set's reads or writes overlap `written`, the union of
    /// what the dispatches since the last memory barrier wrote: unknown
    /// overlaps everything, and so does everything overlapping unknown.
    pub(crate) fn overlaps(&self, written: &AccessSet) -> bool {
        self.unknown
            || written.unknown
            || self
                .spans
                .iter()
                .any(|s| written.spans.iter().any(|w| s.overlaps(w)))
    }
}

/// The exact barriers' state of one list (`exec::State`): the union of the
/// accesses of the dispatches since the last memory barrier, and a list
/// barrier awaiting the next dispatch's set.
#[derive(Clone, Debug, Default)]
pub(crate) struct Exact {
    /// The union of the dispatches' access sets since the last memory
    /// barrier.
    pub(crate) written: AccessSet,
    /// A list barrier came since the last decision: the next dispatch's set
    /// decides whether one stands before it.
    pub(crate) pending: bool,
}

impl Exact {
    /// A dispatch's decision (`exec::dispatch`), before it is encoded:
    /// whether a memory barrier stands before it. `barrier_stood_else`:
    /// another barrier stands before this dispatch beside the exact one (a
    /// named one, the list's start, an indirect dispatch's, one before
    /// every dispatch) — then everything before is behind it, and nothing
    /// kept from before matters. The dispatch's own accesses join the union
    /// either way: they stand for the dispatches after it, past its barrier
    /// or not.
    pub(crate) fn dispatch(&mut self, set: &AccessSet, barrier_stood_else: bool) -> bool {
        let mut need = false;
        if self.pending {
            need = set.overlaps(&self.written);
            self.pending = false;
        }
        if need || barrier_stood_else {
            self.written = AccessSet::default();
        }
        self.written.merge(set);
        need
    }

    /// A new list or a new encoder starts behind everything before it:
    /// nothing kept matters.
    pub(crate) fn clear(&mut self) {
        self.written = AccessSet::default();
        self.pending = false;
    }

    /// Any other command of the list writes memory — a draw, a clear, a
    /// copy, indirect work, a heap rewrite, external work — and what it
    /// writes is unknown here: it overlaps everything, as an unknown
    /// dispatch's set does.
    pub(crate) fn note_other_work(&mut self) {
        self.written.set_unknown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dispatch that writes buffer X and a later one that reads X get a
    /// barrier; disjoint ones get none.
    #[test]
    fn a_dispatch_overlapping_what_earlier_ones_wrote_gets_a_barrier() {
        let x = order::Span::whole(7);
        let y = order::Span::whole(9);
        let mut write_x = AccessSet::default();
        write_x.add(x);

        // A dispatch writes X (its accesses join the union of the writes
        // since the last memory barrier), then a list's barrier came, and a
        // later dispatch reads X: it is behind a memory barrier.
        let mut exact = Exact::default();
        assert!(!exact.dispatch(&write_x, false), "the first dispatch");
        exact.pending = true;
        let mut read_x = AccessSet::default();
        read_x.add(x);
        assert!(exact.dispatch(&read_x, false), "reading what was written");
        // And another over X, past that barrier: the union holds X again
        // (both dispatches wrote or read it), so a barrier stands before it
        // too, as the title's barrier asked.
        exact.pending = true;
        assert!(exact.dispatch(&read_x, false));

        // A dispatch over Y only: disjoint from the union, no barrier.
        let mut exact2 = Exact::default();
        exact2.dispatch(&write_x, false);
        exact2.pending = true;
        let mut read_y = AccessSet::default();
        read_y.add(y);
        assert!(!exact2.dispatch(&read_y, false), "a disjoint dispatch");
        // And its own accesses join the union, so a later one over Y is
        // behind a barrier too: a read counts as an access tonight — the
        // read and write sets apart come with the shaders' declared usage
        // (the plan's refinement), and read-read is ordered as well.
        exact2.pending = true;
        assert!(exact2.dispatch(&read_y, false));
    }

    /// Unknown sets always get one: everything overlaps everything.
    #[test]
    fn an_unknown_set_always_gets_a_barrier() {
        let unknown = AccessSet {
            spans: vec![],
            unknown: true,
        };
        let known = AccessSet::default();
        assert!(unknown.overlaps(&known));
        assert!(known.overlaps(&unknown));
        let mut exact = Exact {
            pending: true,
            ..Default::default()
        };
        assert!(exact.dispatch(&unknown, false), "unknown reads everything");
        exact.pending = true;
        assert!(exact.dispatch(&known, false), "everything was written");
    }

    /// Textures by identity: the same texture overlaps, another does not.
    #[test]
    fn textures_overlap_by_identity() {
        let tex = order::Span::whole(3);
        let other = order::Span::whole(4);
        let mut set = AccessSet::default();
        set.add(tex);
        let mut same = AccessSet::default();
        same.add(tex);
        let mut different = AccessSet::default();
        different.add(other);
        assert!(set.overlaps(&same), "the same texture");
        assert!(!set.overlaps(&different), "another texture");
    }

    /// The state machine: a barrier stands before the overlapping dispatch
    /// only; another barrier beside it clears what it puts behind; and a
    /// new list or encoder clears everything kept.
    #[test]
    fn the_decision_clears_only_what_the_barrier_puts_behind_it() {
        let x = order::Span::whole(7);
        let y = order::Span::whole(9);
        let mut set_x = AccessSet::default();
        set_x.add(x);

        let mut exact = Exact::default();
        exact.dispatch(&set_x, false);
        // A list barrier came; the next dispatch over X is behind one.
        exact.pending = true;
        assert!(exact.dispatch(&set_x, false));
        // A new list starts behind everything before it.
        exact.clear();
        assert!(!exact.pending);
        exact.pending = true;
        // With nothing written since, an overlapping dispatch… the union
        // is empty, so nothing overlaps it: no barrier.
        let mut fresh = AccessSet::default();
        fresh.add(x);
        assert!(
            !exact.dispatch(&fresh, false),
            "nothing written since the clear"
        );
        // A barrier of another cause stands before the next dispatch: what
        // was written since the last one is behind it, whatever the exact
        // rule would say — and the dispatch's own accesses join the union
        // after the clear.
        exact.pending = true;
        let mut set_y = AccessSet::default();
        set_y.add(y);
        assert!(!exact.dispatch(&set_y, true), "the other barrier decides");
        // …and the union holds nothing of before it: only set_y.
        exact.pending = true;
        let mut over_x = AccessSet::default();
        over_x.add(x);
        assert!(
            !exact.dispatch(&over_x, false),
            "x is behind the other barrier"
        );
    }
}
