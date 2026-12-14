//! Guarded runs as branches (`TARPON_SHADER_GUARDS`): the lane merges of
//! a run of vector instructions under one narrowed EXEC become one real
//! branch, so the card's compiler keeps one register per console register
//! there instead of the new and the old value side by side.
//!
//! The lowering writes a VGPR under a lane guard as `select(g, new, old)`,
//! with `new` computed on every lane (`Lower::write_placed`). A run of such
//! writes under the same `g` in one block (the console's straight-line code
//! under `s_and_saveexec` without a skip branch, and in whole-wave halves
//! every instruction under the console's EXEC) keeps, for each register,
//! the computation of `new` and the old value live together, and costs a
//! select per write. This pass moves the computation into a block only the
//! lanes where `g` holds enter, and the selects become phis at the join:
//!
//! ```text
//! b: ...                      b: ...           ; br g, T, J
//!    x1 = f(a)                T: x1 = f(a)
//!    s1 = select g, x1, y1       x2 = h(x1, s)  ; br J
//!    x2 = h(x1, s)            J: s1 = phi [x1, T], [y1, b]
//!    s2 = select g, x2, s1       s2 = phi [x2, T], [y1, b]
//!    use(s2)                     use(s2)
//! ```
//!
//! Exact by construction:
//! * Only pure lane-local instructions move (arithmetic, casts, compares,
//!   selects, extracts, and the `dx.op` classes of `merges::LANE_LOCAL`):
//!   no memory, no wave or quad operation, no derivative. Each one moved is
//!   read only by moved instructions or as the taken side of a select of the
//!   run, so the lanes that skip `T` never observed it.
//! * A select of the run is `x` where `g` holds (the phi from `T`) and `y`
//!   where it does not (the phi from `b`); a `y` that is itself a select of
//!   the run is followed to its own `y`, an `x` that is one to its own `x`.
//! * A movable instruction that reads a select of the run moves too and
//!   reads the select's taken side in `T` (where `g` holds). The run ends
//!   before the first instruction that reads one of its selects and does
//!   not move, so every other read of a select comes after the join.

use super::{Module, Op, Term, TypeDef, V, for_each_operand};
use crate::structure::Set;

/// What the pass did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Report {
    /// Runs turned into branches.
    pub runs: usize,
    /// Selects that became phis.
    pub selects: usize,
    /// Instructions moved into the branches.
    pub moved: usize,
}

fn inst(v: V) -> Option<usize> {
    match v {
        V::Inst(i) => Some(i as usize),
        _ => None,
    }
}

impl Module {
    /// Turns each run of at least `min_moved` movable instructions under one
    /// guard into a branch (see the module notes).
    pub(crate) fn guard_branches(&mut self, min_moved: usize) -> Report {
        let mut report = Report::default();
        let live = self.live();
        // Readers of each instruction (live ones, terminators apart).
        let mut readers: Vec<Vec<u32>> = vec![Vec::new(); self.insts.len()];
        let mut in_term: Vec<bool> = vec![false; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if !live[i as usize] {
                    continue;
                }
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let Some(o) = inst(v) {
                        readers[o].push(i);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                in_term[c as usize] = true;
            }
        }
        let mut rejected: Set<u32> = Set::default();
        let mut b = 0;
        while b < self.blocks.len() {
            if !self.split_run(
                b,
                &live,
                &mut readers,
                &mut in_term,
                &mut rejected,
                min_moved,
                &mut report,
            ) {
                b += 1;
            }
        }
        report
    }

    /// Whether `i` computes from its operands alone, on its lane.
    fn movable(&self, i: usize) -> bool {
        match &self.insts[i].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => {
                !self.chosen.contains_key(&V::Inst(i as u32))
                    && !self.tails.contains_key(&V::Inst(i as u32))
                    && !self.zeroed.contains_key(&V::Inst(i as u32))
            }
            Op::Call(f, args) => self.lane_local_call(*f, args),
            _ => false,
        }
    }

    /// Whether instruction `i` reads one of `set`.
    fn reads_any(&self, i: usize, set: &Set<u32>) -> bool {
        let mut reads = false;
        for_each_operand(&self.insts[i].op, |v| {
            if inst(v).is_some_and(|o| set.contains(&(o as u32))) {
                reads = true;
            }
        });
        reads
    }

    /// A select merging a scalar (integer or float) value under a
    /// non-constant condition.
    fn run_select(&self, i: usize) -> Option<(V, V, V)> {
        let Op::Select(c, x, y) = self.insts[i].op else {
            return None;
        };
        if !matches!(c, V::Inst(_)) {
            return None;
        }
        match self.types[self.insts[i].ty.0 as usize] {
            TypeDef::Int(1) => None,
            TypeDef::Int(_) | TypeDef::Float | TypeDef::Half => Some((c, x, y)),
            _ => None,
        }
    }

    /// Splits the first run of block `b` it can; false when none is left.
    #[allow(clippy::too_many_arguments)]
    fn split_run(
        &mut self,
        b: usize,
        live: &[bool],
        readers: &mut [Vec<u32>],
        in_term: &mut [bool],
        rejected: &mut Set<u32>,
        min_moved: usize,
        report: &mut Report,
    ) -> bool {
        let body = self.blocks[b].body.clone();
        // The first select of a run not yet tried.
        let Some((p0, c)) = body.iter().enumerate().find_map(|(n, &i)| {
            let i = i as usize;
            (live[i] && !rejected.contains(&(i as u32)))
                .then(|| self.run_select(i))
                .flatten()
                .map(|(c, ..)| (n, c))
        }) else {
            return false;
        };
        // The run: its selects with condition `c` from `p0` on, up to the
        // first reader of one of them that cannot move into the branch.
        let mut end = body.len();
        let (run, in_run, moved) = loop {
            let mut run: Vec<usize> = Vec::new();
            let mut in_run: Set<u32> = Set::default();
            let mut scan_end = end;
            for (n, &i) in body.iter().enumerate().take(end).skip(p0) {
                let iu = i as usize;
                if !live[iu] {
                    continue;
                }
                if let Some((ci, xi, _)) = self.run_select(iu)
                    && ci == c
                    && !rejected.contains(&i)
                    && inst(xi).is_none_or(|x| !in_run.contains(&(x as u32)))
                {
                    run.push(iu);
                    in_run.insert(i);
                    continue;
                }
                if self.reads_any(iu, &in_run) && (in_term[iu] || !self.movable(iu)) {
                    scan_end = n;
                    break;
                }
            }
            end = scan_end;
            // What moves: before `end`, movable, read only by what moves or
            // as the taken side of a select of the run (never its condition
            // or other side, never a terminator).
            let mut moved: Set<u32> = Set::default();
            for &i in body[..end].iter().rev() {
                let iu = i as usize;
                if !live[iu] || in_run.contains(&i) || in_term[iu] || !self.movable(iu) {
                    continue;
                }
                let ok = !readers[iu].is_empty()
                    && readers[iu].iter().all(|&r| {
                        if moved.contains(&r) {
                            return true;
                        }
                        if !in_run.contains(&r) {
                            return false;
                        }
                        let Op::Select(rc, rx, ry) = self.insts[r as usize].op else {
                            return false;
                        };
                        rx == V::Inst(i) && rc != V::Inst(i) && ry != V::Inst(i)
                    });
                if ok {
                    moved.insert(i);
                }
            }
            // A reader of the run that stays would read a select before its
            // phi: the run ends there instead.
            let stays = body[..end].iter().position(|&i| {
                let iu = i as usize;
                live[iu]
                    && !in_run.contains(&i)
                    && !moved.contains(&i)
                    && self.reads_any(iu, &in_run)
            });
            match stays {
                Some(n) => end = n,
                None => break (run, in_run, moved),
            }
        };
        let first_select = body[p0];
        if moved.len() < min_moved {
            for &s in &run {
                rejected.insert(s as u32);
            }
            rejected.insert(first_select);
            return true;
        }
        // The branch: `b` keeps what stays before the run and branches on
        // `c`; `t` computes what moved; `j` takes the phis and the rest.
        let t = self.new_block();
        let j = self.new_block();
        let (head, tail) = body.split_at(end);
        let stay: Vec<u32> = head
            .iter()
            .copied()
            .filter(|i| !moved.contains(i) && !in_run.contains(i))
            .collect();
        let go: Vec<u32> = head.iter().copied().filter(|i| moved.contains(i)).collect();
        let old_term = self.blocks[b].term.take();
        // Successor phis now come from `j`.
        for s in super::successors(old_term).iter().copied() {
            for &p in &self.blocks[s].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut().filter(|x| x.1 == b) {
                        x.1 = j;
                    }
                }
            }
        }
        // Each select's value where `c` holds / does not, through the run.
        let side = |m: &Module, v: V, taken: bool| -> V {
            let mut v = v;
            while let Some(i) = inst(v).filter(|i| in_run.contains(&(*i as u32))) {
                let Op::Select(_, x, y) = m.insts[i].op else {
                    break;
                };
                v = if taken { x } else { y };
            }
            v
        };
        // What moved reads of the run is its taken side there.
        for &i in &go {
            let mut op = self.insts[i as usize].op.clone();
            super::merges::for_each_operand_mut(&mut op, |v| {
                if inst(*v).is_some_and(|o| in_run.contains(&(o as u32))) {
                    *v = side(self, *v, true);
                    if let Some(o) = inst(*v) {
                        readers[o].push(i);
                    }
                }
            });
            self.insts[i as usize].op = op;
        }
        // Every side first: a select later in the run reads earlier ones.
        let sides: Vec<(V, V)> = run
            .iter()
            .map(|&s| {
                let Op::Select(_, x, y) = self.insts[s].op else {
                    unreachable!()
                };
                (side(self, x, true), side(self, y, false))
            })
            .collect();
        let mut phis = Vec::new();
        for (&s, &(x, y)) in run.iter().zip(&sides) {
            self.insts[s].op = Op::Phi(vec![(x, t), (y, b)]);
            phis.push(s as u32);
        }
        self.blocks[b].body = stay;
        self.blocks[b].term = Some(Term::CondBr(c, t, j));
        if let Some(ci) = inst(c) {
            in_term[ci] = true;
        }
        self.blocks[t].body = go;
        self.blocks[t].term = Some(Term::Br(j));
        self.blocks[j].phis = phis;
        self.blocks[j].body = tail.to_vec();
        self.blocks[j].term = old_term;
        // The phis read their incoming values instead of the selects.
        for &s in &run {
            let Op::Phi(inc) = &self.insts[s].op else {
                unreachable!()
            };
            for &(v, _) in inc {
                if let Some(o) = inst(v) {
                    readers[o].push(s as u32);
                }
            }
        }
        report.runs += 1;
        report.selects += run.len();
        report.moved += moved.len();
        true
    }
}

#[cfg(test)]
mod tests;
