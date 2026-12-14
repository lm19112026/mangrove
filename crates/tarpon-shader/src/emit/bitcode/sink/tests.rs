//! Scalar-read sinking on hand-built modules: where the copies go, where
//! they must not, and the group interpreter's outputs before and after.

use super::super::eval::{Env, Group, GroupRun, run_group};
use super::super::{Attr, Bin, Module, Op, Term, V, pred};
use super::{MAX_CLONE, Report};

/// A module with `main`, the thread's flat id, a heap handle, a raw load
/// (tagged as a scalar read when made with [`T::read`]) and a raw store.
struct T {
    m: Module,
    tid: V,
    store: V,
    load: V,
    heap: V,
    entry: usize,
}

impl T {
    fn new() -> T {
        let mut m = Module::default();
        let (i32t, i1t, i8t, void) = (m.int(32), m.int(1), m.int(8), m.void());
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let tid_ty = m.func_ty(i32t, vec![i32t]);
        let tid_f = m.function(
            "dx.op.flattenedThreadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );
        let p8 = m.ptr(i8t);
        let handle = m.named_struct("dx.types.Handle", vec![p8]);
        let heap_ty = m.func_ty(handle, vec![i32t, i32t, i1t, i1t]);
        let heap = m.function(
            "dx.op.createHandleFromHeap",
            heap_ty,
            Some(Attr::ReadNone),
            false,
        );
        let ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);
        let load_ty = m.func_ty(ret, vec![i32t, handle, i32t, i32t, i8t, i32t]);
        let load = m.function(
            "dx.op.rawBufferLoad.i32",
            load_ty,
            Some(Attr::ReadOnly),
            false,
        );
        let st_ty = m.func_ty(
            void,
            vec![i32t, handle, i32t, i32t, i32t, i32t, i32t, i32t, i8t],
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
            load,
            heap,
            entry,
        }
    }

    /// A heap handle made in block `b`.
    fn handle(&mut self, b: usize, index: u32) -> V {
        let (op, i, f) = (self.m.i32(218), self.m.i32(index), self.m.bool(false));
        self.m.call(b, self.heap, vec![op, i, f, f])
    }

    /// A raw load of one dword at `at` in block `b`, tagged as a scalar read
    /// when `scalar`; its first field.
    fn read(&mut self, b: usize, h: V, at: u32, scalar: bool) -> V {
        let (op, a, u) = (self.m.i32(139), self.m.i32(at), self.m.i32(0));
        let (i8t, four) = (self.m.int(8), self.m.i32(4));
        let mask = self.m.int_const(i8t, 1);
        let r = self.m.call(b, self.load, vec![op, h, a, u, mask, four]);
        if scalar {
            let V::Inst(i) = r else { unreachable!() };
            self.m.scalar_reads.insert(i);
        }
        self.m.extract(b, r, 0)
    }

    /// Stores `v` at the thread's dword `slot` (of 4) through `h`, in block `b`.
    fn out(&mut self, b: usize, h: V, slot: u32, v: V) {
        let four = self.m.i32(16);
        let at = self.m.bin(b, Bin::Mul, self.tid, four);
        let off = self.m.i32(4 * slot);
        let at = self.m.bin(b, Bin::Add, at, off);
        let i8t = self.m.int(8);
        let (op, z, mask) = (self.m.i32(140), self.m.i32(0), self.m.int_const(i8t, 1));
        let _ = self
            .m
            .call(b, self.store, vec![op, h, at, z, v, z, z, z, mask]);
    }

    fn lt(&mut self, b: usize, k: u32) -> V {
        let k = self.m.i32(k);
        self.m.cmp(b, pred::IULT, self.tid, k)
    }

    fn arith(&mut self, b: usize, v: V, k: u32) -> V {
        let (mul, add) = (self.m.i32(2 * k + 3), self.m.i32(k * 977 + 1));
        let x = self.m.bin(b, Bin::Mul, v, mul);
        self.m.bin(b, Bin::Add, x, add)
    }
}

fn runs(m: &Module) -> Vec<GroupRun> {
    [(1u64, 32u32), (7, 32), (3, 16)]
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

/// The pass with `private` handles: the outputs must stay the same, and the
/// module must still write.
fn check(m: &Module, private: &[V]) -> (Module, Report) {
    let before = runs(m);
    let mut after = m.clone();
    let report = after.sink_scalar_reads(private, MAX_CLONE, false, true);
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

/// The live loads in block `b`.
fn loads_in(m: &Module, b: usize) -> usize {
    let live = m.live();
    m.blocks[b]
        .body
        .iter()
        .filter(|&&i| live[i as usize] && matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad")))
        .count()
}

/// entry -> (then | else) -> join: a read in the entry block used in `then`
/// and in `join` gets a copy in each; the original is no longer written.
#[test]
fn a_read_moves_to_each_block_that_uses_it() {
    let mut t = T::new();
    let e = t.entry;
    let h = t.handle(e, 3);
    let c = t.read(e, h, 16, true);
    let g = t.lt(e, 20);
    let (then, other, join) = (t.m.new_block(), t.m.new_block(), t.m.new_block());
    t.m.terminate(e, Term::CondBr(g, then, other));
    let x = t.arith(then, c, 1);
    t.m.terminate(then, Term::Br(join));
    t.m.terminate(other, Term::Br(join));
    let i32t = t.m.int(32);
    let p = t.m.phi(join, i32t);
    t.m.set_phi(p, vec![(x, then), (t.tid, other)]);
    let y = t.arith(join, c, 2);
    t.out(join, h, 0, p);
    t.out(join, h, 1, y);
    t.m.terminate(join, Term::Ret);
    let (after, r) = check(&t.m, &[]);
    assert_eq!(r.values, 2, "{r:?}");
    assert_eq!(r.refused_write, 0, "{r:?}");
    assert_eq!(loads_in(&after, e), 0);
    assert_eq!(loads_in(&after, then), 1);
    assert_eq!(loads_in(&after, join), 1);
}

/// A store between the read and the use (here in `then`, on a path to
/// `join`) keeps the read where it is.
#[test]
fn a_write_on_a_path_keeps_the_read() {
    let mut t = T::new();
    let e = t.entry;
    let h = t.handle(e, 3);
    let c = t.read(e, h, 16, true);
    let g = t.lt(e, 20);
    let (then, join) = (t.m.new_block(), t.m.new_block());
    t.m.terminate(e, Term::CondBr(g, then, join));
    t.out(then, h, 0, t.tid);
    t.m.terminate(then, Term::Br(join));
    let y = t.arith(join, c, 2);
    t.out(join, h, 1, y);
    t.m.terminate(join, Term::Ret);
    let (after, r) = check(&t.m, &[]);
    assert_eq!(r.values, 0, "{r:?}");
    assert_eq!(r.refused_write, 1, "{r:?}");
    assert_eq!(loads_in(&after, e), 1);
}

/// The same store through a private bitmap handle does not keep it.
#[test]
fn a_private_write_does_not_keep_the_read() {
    let mut t = T::new();
    let e = t.entry;
    let h = t.handle(e, 3);
    let bitmap = t.handle(e, 9);
    let c = t.read(e, h, 16, true);
    let g = t.lt(e, 20);
    let (then, join) = (t.m.new_block(), t.m.new_block());
    t.m.terminate(e, Term::CondBr(g, then, join));
    t.out(then, bitmap, 0, t.tid);
    t.m.terminate(then, Term::Br(join));
    let y = t.arith(join, c, 2);
    t.out(join, h, 1, y);
    t.m.terminate(join, Term::Ret);
    let (after, r) = check(&t.m, &[bitmap]);
    assert_eq!(r.values, 1, "{r:?}");
    assert_eq!(loads_in(&after, e), 0);
    assert_eq!(loads_in(&after, join), 1);
}

/// A store in the read's own block after it, or in the use block before the
/// use, keeps it too; one after the use does not.
#[test]
fn writes_in_the_end_blocks_count_by_position() {
    for (early, late) in [(true, false), (false, true), (false, false)] {
        let mut t = T::new();
        let e = t.entry;
        let h = t.handle(e, 3);
        let c = t.read(e, h, 16, true);
        if early {
            t.out(e, h, 2, t.tid);
        }
        let b = t.m.new_block();
        t.m.terminate(e, Term::Br(b));
        if late {
            t.out(b, h, 2, t.tid);
        }
        let y = t.arith(b, c, 2);
        t.out(b, h, 1, y);
        t.m.terminate(b, Term::Ret);
        let (_, r) = check(&t.m, &[]);
        let moved = !early && !late;
        assert_eq!(
            r.values,
            usize::from(moved),
            "early {early} late {late}: {r:?}"
        );
    }
}

/// An untagged load (a vector memory read) stays.
#[test]
fn untagged_loads_stay() {
    let mut t = T::new();
    let e = t.entry;
    let h = t.handle(e, 3);
    let c = t.read(e, h, 16, false);
    let b = t.m.new_block();
    t.m.terminate(e, Term::Br(b));
    let y = t.arith(b, c, 2);
    t.out(b, h, 1, y);
    t.m.terminate(b, Term::Ret);
    let (_, r) = check(&t.m, &[]);
    assert_eq!(
        r,
        Report {
            diagnose: true,
            ..Report::default()
        }
    );
}

/// A use in a loop the read is not in keeps the read outside.
#[test]
fn reads_do_not_move_into_loops() {
    let mut t = T::new();
    let e = t.entry;
    let h = t.handle(e, 3);
    let c = t.read(e, h, 16, true);
    let (head, exit) = (t.m.new_block(), t.m.new_block());
    t.m.terminate(e, Term::Br(head));
    let i32t = t.m.int(32);
    let i = t.m.phi(head, i32t);
    let one = t.m.i32(1);
    let next = t.m.bin(head, Bin::Add, i, one);
    let x = t.arith(head, c, 3);
    t.out(head, h, 0, x);
    let four = t.m.i32(4);
    let again = t.m.cmp(head, pred::IULT, next, four);
    t.m.terminate(head, Term::CondBr(again, head, exit));
    let zero = t.m.i32(0);
    t.m.set_phi(i, vec![(zero, e), (next, head)]);
    t.m.terminate(exit, Term::Ret);
    let (_, r) = check(&t.m, &[]);
    assert_eq!(r.values, 0, "{r:?}");
    assert!(r.refused_cycle + r.refused_write >= 1, "{r:?}");
}

/// A phi entry is a use at the end of its predecessor: the copy goes there.
#[test]
fn phi_entries_take_a_copy_in_their_predecessor() {
    let mut t = T::new();
    let e = t.entry;
    let h = t.handle(e, 3);
    let c = t.read(e, h, 16, true);
    let g = t.lt(e, 20);
    let (then, other, join) = (t.m.new_block(), t.m.new_block(), t.m.new_block());
    t.m.terminate(e, Term::CondBr(g, then, other));
    let x = t.arith(then, t.tid, 1);
    t.m.terminate(then, Term::Br(join));
    t.m.terminate(other, Term::Br(join));
    let i32t = t.m.int(32);
    let p = t.m.phi(join, i32t);
    t.m.set_phi(p, vec![(x, then), (c, other)]);
    t.out(join, h, 1, p);
    t.m.terminate(join, Term::Ret);
    let (after, r) = check(&t.m, &[]);
    assert_eq!(r.values, 1, "{r:?}");
    assert_eq!(loads_in(&after, other), 1);
    assert_eq!(loads_in(&after, e), 0);
}

/// A phi of one value is taken out first, so its uses see the read.
#[test]
fn single_value_phis_go_first() {
    let mut t = T::new();
    let e = t.entry;
    let h = t.handle(e, 3);
    let c = t.read(e, h, 16, true);
    let g = t.lt(e, 20);
    let (then, other, join) = (t.m.new_block(), t.m.new_block(), t.m.new_block());
    t.m.terminate(e, Term::CondBr(g, then, other));
    t.m.terminate(then, Term::Br(join));
    t.m.terminate(other, Term::Br(join));
    let i32t = t.m.int(32);
    let p = t.m.phi(join, i32t);
    t.m.set_phi(p, vec![(c, then), (c, other)]);
    let y = t.arith(join, p, 4);
    t.out(join, h, 1, y);
    t.m.terminate(join, Term::Ret);
    let (after, r) = check(&t.m, &[]);
    assert_eq!(r.phis, 1, "{r:?}");
    assert_eq!(r.values, 1, "{r:?}");
    assert_eq!(loads_in(&after, join), 1);
}

#[test]
fn the_switch_parses() {
    use super::super::super::parse_regpress;
    assert_eq!(parse_regpress(None), 0);
    assert_eq!(parse_regpress(Some("1")), 1);
    assert_eq!(parse_regpress(Some(" 3 ")), 3);
    assert_eq!(parse_regpress(Some("0x2")), 2);
    assert_eq!(parse_regpress(Some("on")), 0);
    assert_eq!(parse_regpress(Some("999")), 0);
}

#[test]
fn the_test_override_sets_the_mask() {
    use super::super::super::{REGPRESS_SINK, shader_regpress, with_regpress};
    assert_eq!(with_regpress(REGPRESS_SINK, shader_regpress), REGPRESS_SINK);
}

/// With loops allowed, the read is copied into the loop.
#[test]
fn reads_move_into_loops_when_allowed() {
    let mut t = T::new();
    let e = t.entry;
    let h = t.handle(e, 3);
    let c = t.read(e, h, 16, true);
    let (head, exit) = (t.m.new_block(), t.m.new_block());
    t.m.terminate(e, Term::Br(head));
    let i32t = t.m.int(32);
    let i = t.m.phi(head, i32t);
    let acc = t.m.phi(head, i32t);
    let one = t.m.i32(1);
    let next = t.m.bin(head, Bin::Add, i, one);
    let x = t.arith(head, c, 3);
    let sum = t.m.bin(head, Bin::Add, acc, x);
    let four = t.m.i32(4);
    let again = t.m.cmp(head, pred::IULT, next, four);
    t.m.terminate(head, Term::CondBr(again, head, exit));
    let zero = t.m.i32(0);
    t.m.set_phi(i, vec![(zero, e), (next, head)]);
    t.m.set_phi(acc, vec![(t.tid, e), (sum, head)]);
    t.out(exit, h, 0, sum);
    t.m.terminate(exit, Term::Ret);
    let before = runs(&t.m);
    let mut after = t.m.clone();
    let r = after.sink_scalar_reads(&[], MAX_CLONE, true, true);
    assert_eq!(r.values, 1, "{r:?}");
    assert_eq!(loads_in(&after, head), 1);
    assert_eq!(loads_in(&after, e), 0);
    for (b, a) in before.iter().zip(&runs(&after)) {
        assert_eq!(b.out, a.out);
    }
}

/// A texture store between the read and its use keeps the read in place
/// unless bit 4 says texture stores write no buffer a read sees.
#[test]
fn texture_stores_count_unless_told_not_to() {
    for textures in [true, false] {
        let mut t = T::new();
        let e = t.entry;
        let h = t.handle(e, 3);
        let c = t.read(e, h, 16, true);
        let (i32t, f32t, i8t, void) = (t.m.int(32), t.m.float(), t.m.int(8), t.m.void());
        let handle = t.m.type_of(h);
        let ty = t.m.func_ty(
            void,
            vec![i32t, handle, i32t, i32t, i32t, f32t, f32t, f32t, f32t, i8t],
        );
        let store =
            t.m.function("dx.op.textureStore.f32", ty, Some(Attr::NoUnwind), false);
        let b = t.m.new_block();
        let (op, z, f, mask) = (t.m.i32(67), t.m.i32(0), t.m.f32(0), t.m.int_const(i8t, 15));
        let _ = t.m.call(e, store, vec![op, h, z, z, z, f, f, f, f, mask]);
        t.m.terminate(e, Term::Br(b));
        let y = t.arith(b, c, 2);
        t.out(b, h, 1, y);
        t.m.terminate(b, Term::Ret);
        let r = t.m.sink_scalar_reads(&[], MAX_CLONE, false, textures);
        assert_eq!(
            r.values,
            usize::from(!textures),
            "textures {textures}: {r:?}"
        );
    }
}
