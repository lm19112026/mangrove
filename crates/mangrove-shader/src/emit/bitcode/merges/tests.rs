//! The redundant-merge pass on hand-built modules, run by the group
//! interpreter before and after: what lanes store must not change.

use super::super::eval::{Env, Group, GroupRun, run_group};
use super::super::{Attr, Bin, Cast, Module, Op, Term, V, pred};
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

/// The pass at `level`; the outputs of every group order must stay the
/// same, and the module must still write.
fn check(m: &Module, level: u8) -> (Module, Report) {
    let before = runs(m);
    let mut after = m.clone();
    let report = after.redundant_merges(level);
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

fn live_selects(m: &Module) -> usize {
    let live = m.live();
    (0..m.insts.len())
        .filter(|&i| live[i] && matches!(m.insts[i].op, Op::Select(..)))
        .count()
}

/// `select(c, chain, old)` where every guard of the chain is `c & more`:
/// the join select goes, `old` no longer reaches it.
#[test]
fn a_join_merge_whose_chain_only_writes_inside_goes() {
    let mut t = T::new();
    let e = t.entry;
    let c = t.lt(e, 40);
    let old = t.arith(e, t.tid, 1);
    let b0 = t.bit(e, 0);
    let g1 = t.m.bin(e, Bin::And, c, b0);
    let n1 = t.arith(e, t.tid, 2);
    let x1 = t.m.select(e, g1, n1, old);
    // A float view in between: the chain is seen through bitcasts.
    let f32t = t.m.float();
    let i32t = t.m.int(32);
    let xf = t.m.cast(e, Cast::Bitcast, x1, f32t);
    let b2 = t.bit(e, 2);
    let g2 = t.m.bin(e, Bin::And, b2, c);
    let n2f = t.m.cast(e, Cast::Bitcast, n1, f32t);
    let x2f = t.m.select(e, g2, n2f, xf);
    let x2 = t.m.cast(e, Cast::Bitcast, x2f, i32t);
    let j = t.m.select(e, c, x2, old);
    t.out(e, 0, j);
    t.out(e, 1, old);
    t.m.terminate(e, Term::Ret);
    assert_eq!(live_selects(&t.m), 3);
    let (after, r) = check(&t.m, 1);
    assert_eq!(r.joins, 1, "{r:?}");
    assert_eq!(live_selects(&after), 2);
}

/// A guard that does not imply the join's condition keeps the select.
#[test]
fn a_chain_writing_outside_the_join_keeps_it() {
    let mut t = T::new();
    let e = t.entry;
    let c = t.lt(e, 40);
    let old = t.arith(e, t.tid, 1);
    let g = t.bit(e, 0);
    let n = t.arith(e, t.tid, 2);
    let x = t.m.select(e, g, n, old);
    let j = t.m.select(e, c, x, old);
    t.out(e, 0, j);
    t.m.terminate(e, Term::Ret);
    let (after, r) = check(&t.m, 2);
    assert_eq!(r.joins, 0, "{r:?}");
    assert_eq!(live_selects(&after), 2);
}

/// The other side: `select(c, old, chain)` with guards implying `!c`, and
/// a negated condition (`xor true`) and complemented compare.
#[test]
fn a_join_merge_on_the_false_side_goes() {
    let mut t = T::new();
    let e = t.entry;
    let c = t.lt(e, 24);
    let k = t.m.i32(24);
    let notc = t.m.cmp(e, pred::IUGE, t.tid, k);
    let tr = t.m.bool(true);
    let notc2 = t.m.bin(e, Bin::Xor, c, tr);
    let old = t.arith(e, t.tid, 5);
    let b1 = t.bit(e, 1);
    let g1 = t.m.bin(e, Bin::And, notc, b1);
    let n1 = t.arith(e, t.tid, 6);
    let x1 = t.m.select(e, g1, n1, old);
    let n2 = t.arith(e, x1, 7);
    let x2 = t.m.select(e, notc2, n2, x1);
    let j = t.m.select(e, c, old, x2);
    t.out(e, 0, j);
    t.m.terminate(e, Term::Ret);
    let (_, r) = check(&t.m, 1);
    assert_eq!(r.joins, 1, "{r:?}");
}

/// Early out: lanes that left store nothing, so the merge with 0 they keep
/// is never observed and goes at level 2 (not at level 1).
#[test]
fn a_merge_only_unobserved_lanes_need_goes_at_level_2() {
    let mut t = T::new();
    let e = t.entry;
    let act = t.lt(e, 50);
    let z = t.m.i32(0);
    let n = t.arith(e, t.tid, 3);
    let v = t.m.select(e, act, n, z);
    let w = t.arith(e, v, 4);
    let body = t.m.new_block();
    let end = t.m.new_block();
    t.m.terminate(e, Term::CondBr(act, body, end));
    t.out(body, 0, w);
    t.m.terminate(body, Term::Br(end));
    t.m.terminate(end, Term::Ret);
    let (_, r1) = check(&t.m, 1);
    assert_eq!(r1.demanded, 0);
    let (after, r2) = check(&t.m, 2);
    assert_eq!(r2.demanded, 1, "{r2:?}");
    assert_eq!(live_selects(&after), 0);
}

/// The same merge read by another lane (a wave read) is observed on every
/// lane and stays.
#[test]
fn a_merge_another_lane_reads_stays() {
    let mut t = T::new();
    let e = t.entry;
    let i32t = t.m.int(32);
    let act = t.lt(e, 50);
    let z = t.m.i32(0);
    let n = t.arith(e, t.tid, 3);
    let v = t.m.select(e, act, n, z);
    let rd_ty = t.m.func_ty(i32t, vec![i32t, i32t, i32t]);
    let rd = t.m.function(
        "dx.op.waveReadLaneAt.i32",
        rd_ty,
        Some(Attr::NoUnwind),
        false,
    );
    let (op, lane) = (t.m.i32(117), t.m.i32(31));
    let other = t.m.call(e, rd, vec![op, v, lane]);
    let body = t.m.new_block();
    let end = t.m.new_block();
    t.m.terminate(e, Term::CondBr(act, body, end));
    t.out(body, 0, other);
    t.m.terminate(body, Term::Br(end));
    t.m.terminate(end, Term::Ret);
    let (after, r) = check(&t.m, 2);
    assert_eq!(r.demanded, 0, "{r:?}");
    assert_eq!(live_selects(&after), 1);
}

/// A merge stored on every lane stays; a merge feeding a branch condition
/// stays; a divisor stays.
#[test]
fn observed_merges_stay() {
    let mut t = T::new();
    let e = t.entry;
    let act = t.lt(e, 50);
    let one = t.m.i32(1);
    let n = t.arith(e, t.tid, 3);
    let v = t.m.select(e, act, n, one);
    t.out(e, 0, v);
    let n2 = t.arith(e, t.tid, 8);
    let v2 = t.m.select(e, act, n2, one);
    let big = t.m.i32(77);
    let q = t.m.bin(e, Bin::UDiv, big, v2);
    let n3 = t.arith(e, t.tid, 9);
    let v3 = t.m.select(e, act, n3, one);
    let k = t.m.i32(100);
    let c = t.m.cmp(e, pred::IULT, v3, k);
    let body = t.m.new_block();
    let end = t.m.new_block();
    t.m.terminate(e, Term::CondBr(c, body, end));
    t.out(body, 1, q);
    t.m.terminate(body, Term::Br(end));
    t.m.terminate(end, Term::Ret);
    let (after, r) = check(&t.m, 2);
    assert_eq!(r.demanded, 0, "{r:?}");
    assert_eq!(live_selects(&after), 3);
}

/// Random guarded chains over a few lane conditions with joins, early
/// outs, nested blocks and wave reads: the stores never change.
#[test]
fn random_merge_programs_keep_their_stores() {
    let mut seed = 0x5eed_u64;
    let mut rnd = |n: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % n
    };
    let (mut joins, mut demanded) = (0, 0);
    for _ in 0..160 {
        let mut t = T::new();
        let e = t.entry;
        let i32t = t.m.int(32);
        let rd_ty = t.m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let rd = t.m.function(
            "dx.op.waveReadLaneAt.i32",
            rd_ty,
            Some(Attr::NoUnwind),
            false,
        );
        let mut conds: Vec<V> = Vec::new();
        for _ in 0..4 {
            let c = if rnd(2) == 0 {
                t.lt(e, 8 + rnd(50) as u32)
            } else {
                t.bit(e, rnd(5) as u32)
            };
            conds.push(c);
        }
        for _ in 0..4 {
            let (a, b) = (
                conds[rnd(conds.len() as u64) as usize],
                conds[rnd(conds.len() as u64) as usize],
            );
            let op = match rnd(3) {
                0 => Bin::And,
                1 => Bin::Or,
                _ => Bin::Xor,
            };
            let x = if op == Bin::Xor {
                let tr = t.m.bool(true);
                t.m.bin(e, Bin::Xor, a, tr)
            } else {
                t.m.bin(e, op, a, b)
            };
            conds.push(x);
        }
        let mut vals: Vec<V> = vec![t.tid, t.m.i32(0)];
        for k in 0..24u32 {
            let c = conds[rnd(conds.len() as u64) as usize];
            let old = vals[rnd(vals.len() as u64) as usize];
            let v = match rnd(4) {
                0 => {
                    let src = vals[rnd(vals.len() as u64) as usize];
                    let n = t.arith(e, src, k);
                    t.m.select(e, c, n, old)
                }
                1 => {
                    // A join over a chain guarded by c & something.
                    let inner = conds[rnd(conds.len() as u64) as usize];
                    let g = t.m.bin(e, Bin::And, c, inner);
                    let n = t.arith(e, old, k);
                    let x = t.m.select(e, g, n, old);
                    t.m.select(e, c, x, old)
                }
                2 => {
                    let src = vals[rnd(vals.len() as u64) as usize];
                    let (op, lane) = (t.m.i32(117), t.m.i32(rnd(32) as u32));
                    t.m.call(e, rd, vec![op, src, lane])
                }
                _ => {
                    let n = t.arith(e, old, k + 50);
                    t.m.select(e, c, old, n)
                }
            };
            vals.push(v);
        }
        // Outputs: some unconditional, some behind a lane branch.
        let gate = conds[rnd(conds.len() as u64) as usize];
        let body = t.m.new_block();
        let end = t.m.new_block();
        let v0 = vals[vals.len() - 1];
        t.out(e, 0, v0);
        t.m.terminate(e, Term::CondBr(gate, body, end));
        let v1 = vals[2 + rnd(vals.len() as u64 - 2) as usize];
        let v2 = vals[2 + rnd(vals.len() as u64 - 2) as usize];
        t.out(body, 1, v1);
        t.out(body, 2, v2);
        t.m.terminate(body, Term::Br(end));
        t.m.terminate(end, Term::Ret);
        let (_, r) = check(&t.m, 2);
        joins += r.joins;
        demanded += r.demanded;
    }
    assert!(
        joins > 20 && demanded > 20,
        "the random programs exercise the pass: {joins} {demanded}"
    );
}

#[test]
fn the_switch_parses() {
    use super::super::super::parse_spill;
    assert_eq!(parse_spill(None), 0);
    assert_eq!(parse_spill(Some("1")), 1);
    assert_eq!(parse_spill(Some(" 2 ")), 2);
    assert_eq!(parse_spill(Some("3")), 0);
    assert_eq!(parse_spill(Some("off")), 0);
    let level = super::super::super::with_spill(2, super::super::super::shader_spill);
    assert_eq!(level, 2);
}
