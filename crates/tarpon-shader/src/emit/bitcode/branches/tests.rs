//! The guarded-runs pass on hand-built modules, run by the group
//! interpreter before and after: what lanes store must not change.

use super::super::eval::{Env, Group, GroupRun, run_group};
use super::super::{Attr, Bin, Module, Op, Term, V, pred};
use super::Report;

/// A module with `main`, the thread's flat id and a raw store of one dword.
struct T {
    m: Module,
    tid: V,
    store: V,
    entry: usize,
}

impl T {
    fn new() -> T {
        let mut m = Module::default();
        let (i32t, void) = (m.int(32), m.void());
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t]);
        let tid_f = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );
        let i8t = m.int(8);
        let st_ty = m.func_ty(
            void,
            vec![i32t, i32t, i32t, i32t, i32t, i32t, i32t, i32t, i8t],
        );
        let store = m.function(
            "dx.op.rawBufferStore.i32",
            st_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let entry = m.new_block();
        let op = m.i32(96);
        let tid = m.call(entry, tid_f, vec![op]);
        T {
            m,
            tid,
            store,
            entry,
        }
    }

    /// Stores `v` at the thread's dword `slot` (of 4), in block `b`.
    fn out(&mut self, b: usize, slot: u32, v: V) {
        let four = self.m.i32(16);
        let at = self.m.bin(b, Bin::Mul, self.tid, four);
        let off = self.m.i32(4 * slot);
        let at = self.m.bin(b, Bin::Add, at, off);
        let i8t = self.m.int(8);
        let (op, z, mask) = (self.m.i32(140), self.m.i32(0), self.m.int_const(i8t, 1));
        let _ = self
            .m
            .call(b, self.store, vec![op, z, at, z, v, z, z, z, mask]);
    }

    fn lt(&mut self, b: usize, k: u32) -> V {
        let k = self.m.i32(k);
        self.m.cmp(b, pred::IULT, self.tid, k)
    }

    fn bit(&mut self, b: usize, k: u32) -> V {
        let (m, z) = (self.m.i32(1 << k), self.m.i32(0));
        let x = self.m.bin(b, Bin::And, self.tid, m);
        self.m.cmp(b, pred::NE, x, z)
    }

    fn arith(&mut self, b: usize, v: V, k: u32) -> V {
        let (mul, add) = (self.m.i32(2 * k + 3), self.m.i32(k * 977 + 1));
        let x = self.m.bin(b, Bin::Mul, v, mul);
        self.m.bin(b, Bin::Add, x, add)
    }
}

fn runs(m: &Module) -> Vec<GroupRun> {
    [(1u64, 32u32), (7, 32), (3, 16), (11, 8)]
        .iter()
        .map(|&(seed, wave)| {
            let g = Group {
                threads: [64, 1, 1],
                wave,
                seed,
                skip_barriers: false,
            };
            run_group(m, &Env::default(), &g).expect("runs")
        })
        .collect()
}

/// The pass with `min`; the outputs of every group order must stay the
/// same, and the module must still write.
fn check(m: &Module, min: usize) -> (Module, Report) {
    let before = runs(m);
    let mut after = m.clone();
    let report = after.guard_branches(min);
    let now = runs(&after);
    for (b, a) in before.iter().zip(&now) {
        assert_eq!(
            b.out, a.out,
            "the pass changes what lanes store ({report:?})"
        );
    }
    let _ = after.write();
    (after, report)
}

fn count(m: &Module, f: impl Fn(&Op) -> bool) -> usize {
    let live = m.live();
    (0..m.insts.len())
        .filter(|&i| live[i] && f(&m.insts[i].op))
        .count()
}

fn selects(m: &Module) -> usize {
    count(m, |op| matches!(op, Op::Select(..)))
}

fn phis(m: &Module) -> usize {
    count(m, |op| matches!(op, Op::Phi(..)))
}

/// Three writes under one guard, each reading the one before: one branch,
/// three phis, the arithmetic moved.
#[test]
fn a_chain_of_writes_under_one_guard_becomes_a_branch() {
    let mut t = T::new();
    let e = t.entry;
    let g = t.lt(e, 40);
    let a = t.arith(e, t.tid, 1);
    let b = t.arith(e, t.tid, 2);
    let n1 = t.arith(e, a, 3);
    let s1 = t.m.select(e, g, n1, a);
    let n2 = t.arith(e, s1, 4);
    let s2 = t.m.select(e, g, n2, b);
    let n3 = t.arith(e, s2, 5);
    let s3 = t.m.select(e, g, n3, s1);
    t.out(e, 0, s1);
    t.out(e, 1, s2);
    t.out(e, 2, s3);
    t.m.terminate(e, Term::Ret);
    let (after, r) = check(&t.m, 1);
    assert_eq!(r.runs, 1, "{r:?}");
    assert_eq!(r.selects, 3, "{r:?}");
    assert_eq!(selects(&after), 0);
    assert_eq!(phis(&after), 3);
    assert!(r.moved >= 6, "{r:?}");
}

/// A run under a guard that is itself a select of lane bits, the old values
/// on the taken side of nothing: the lanes that skip keep the old value.
#[test]
fn lanes_outside_the_guard_keep_the_old_value() {
    let mut t = T::new();
    let e = t.entry;
    let b0 = t.bit(e, 0);
    let b3 = t.bit(e, 3);
    let g = t.m.bin(e, Bin::And, b0, b3);
    let old = t.arith(e, t.tid, 7);
    let n = t.arith(e, old, 8);
    let s = t.m.select(e, g, n, old);
    t.out(e, 0, s);
    t.out(e, 1, old);
    t.m.terminate(e, Term::Ret);
    let (after, r) = check(&t.m, 1);
    assert_eq!(r.runs, 1, "{r:?}");
    assert_eq!(phis(&after), 1);
}

/// A new value also read outside the run stays where it is; with nothing
/// else to move the run is not worth a branch and stays a select.
#[test]
fn a_value_read_elsewhere_does_not_move() {
    let mut t = T::new();
    let e = t.entry;
    let g = t.lt(e, 20);
    let old = t.arith(e, t.tid, 1);
    let n = t.arith(e, t.tid, 2);
    let s = t.m.select(e, g, n, old);
    t.out(e, 0, s);
    t.out(e, 1, n);
    t.m.terminate(e, Term::Ret);
    let (after, r) = check(&t.m, 1);
    assert_eq!(r.runs, 0, "{r:?}");
    assert_eq!(selects(&after), 1);
}

/// The condition side and the not-taken side never move: a value read as
/// both the taken and the other side of a run select stays.
#[test]
fn a_value_on_both_sides_stays() {
    let mut t = T::new();
    let e = t.entry;
    let g = t.lt(e, 33);
    let n = t.arith(e, t.tid, 2);
    let s = t.m.select(e, g, n, n);
    let m2 = t.arith(e, t.tid, 3);
    let s2 = t.m.select(e, g, m2, s);
    t.out(e, 0, s2);
    t.m.terminate(e, Term::Ret);
    let (_, r) = check(&t.m, 1);
    assert_eq!(
        r.moved, 2,
        "only the second write's arithmetic moves: {r:?}"
    );
}

/// A store reading a run select ends the run there; the writes after it
/// under the same guard form a second run.
#[test]
fn a_store_between_writes_splits_the_run() {
    let mut t = T::new();
    let e = t.entry;
    let g = t.bit(e, 1);
    let a = t.arith(e, t.tid, 1);
    let n1 = t.arith(e, a, 2);
    let s1 = t.m.select(e, g, n1, a);
    t.out(e, 0, s1);
    let n2 = t.arith(e, s1, 3);
    let s2 = t.m.select(e, g, n2, s1);
    t.out(e, 1, s2);
    t.m.terminate(e, Term::Ret);
    let (after, r) = check(&t.m, 1);
    assert_eq!(r.runs, 2, "{r:?}");
    assert_eq!(selects(&after), 0);
}

/// A run in a block that already branches: the successor's phi now comes
/// from the join block.
#[test]
fn successor_phis_follow_the_join() {
    let mut t = T::new();
    let e = t.entry;
    let i32t = t.m.int(32);
    let left = t.m.new_block();
    let right = t.m.new_block();
    let end = t.m.new_block();
    let d = t.lt(e, 48);
    t.m.terminate(e, Term::CondBr(d, left, right));
    let g = t.bit(left, 2);
    let old = t.arith(left, t.tid, 4);
    let n = t.arith(left, old, 5);
    let s = t.m.select(left, g, n, old);
    t.m.terminate(left, Term::Br(end));
    let r0 = t.arith(right, t.tid, 6);
    t.m.terminate(right, Term::Br(end));
    let p = t.m.phi(end, i32t);
    t.m.set_phi(p, vec![(s, left), (r0, right)]);
    t.out(end, 0, p);
    t.m.terminate(end, Term::Ret);
    let (after, r) = check(&t.m, 1);
    assert_eq!(r.runs, 1, "{r:?}");
    assert_eq!(phis(&after), 2);
}

/// Below the minimum the run stays as it is.
#[test]
fn a_run_below_the_minimum_stays() {
    let mut t = T::new();
    let e = t.entry;
    let g = t.lt(e, 40);
    let old = t.arith(e, t.tid, 1);
    let n = t.arith(e, old, 2);
    let s = t.m.select(e, g, n, old);
    t.out(e, 0, s);
    t.m.terminate(e, Term::Ret);
    let (after, r) = check(&t.m, 3);
    assert_eq!(r, Report::default());
    assert_eq!(selects(&after), 1);
    let (_, r) = check(&t.m, 2);
    assert_eq!(r.runs, 1, "{r:?}");
}

/// `TARPON_SHADER_GUARDS`: a run size, anything else off.
#[test]
fn the_switch_parses_a_run_size() {
    use super::super::super::parse_guards;
    assert_eq!(parse_guards(None), 0);
    assert_eq!(parse_guards(Some("1")), 1);
    assert_eq!(parse_guards(Some(" 4 ")), 4);
    assert_eq!(parse_guards(Some("0")), 0);
    assert_eq!(parse_guards(Some("on")), 0);
    assert_eq!(parse_guards(Some("99999")), 0);
    let min = super::super::super::with_guards(3, super::super::super::shader_guards);
    assert_eq!(min, 3);
}
