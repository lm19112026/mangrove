//! Redundant merges (`MANGROVE_SHADER_SPILL`): fewer values held live across
//! a translated program, so the card's compiler spills less.
//!
//! The lowering merges per lane: a VGPR written under a narrowed EXEC
//! becomes `select(guard, new, old)`, a predicated region's join
//! `select(active, region_value, value_before)`, an early-out keeps
//! `select(active, new, 0)`. Two cases of these keep a value alive for
//! nothing, and on the title's long straight-line bodies they are a large
//! part of the live set (`spill-2026-12-12.md`):
//!
//! * **Join merges** (level 1): `select(c, x, y)` where `x` is a chain of
//!   selects (seen through bitcasts) that ends at `y` and whose guards each
//!   imply `c`: on a lane where `c` is false every guard of the chain is
//!   false, so the chain gives `y` there, and `x` is the select's value on
//!   every lane. Likewise from `y` under guards implying `!c`. The uses take
//!   `x` and `y` no longer lives until the join.
//! * **Unobserved lanes** (level 2): a lane-demand analysis finds, for every
//!   value, the lanes on which anything observable can depend on it. A
//!   select whose demanded lanes all satisfy `c` is `x` on every lane that
//!   matters (likewise `!c` and `y`).
//!
//! Exact on every lane anything observes, by construction:
//! * Observed everywhere (roots): branch conditions, select conditions and
//!   everything they are made of, phi arguments, load addresses, operands of
//!   atomics, of integer division and remainder (no trap on a lane that
//!   would not have divided by zero), and of every call that is not a pure
//!   lane-local `dx.op` (wave, quad, derivative, sample, load, ...: they read
//!   other lanes or memory). Calls returning nothing (stores, outputs,
//!   discard, barriers) and group-shared stores are observed on the lanes
//!   that reach their block: the block's path condition when it is reached
//!   through one chain of edges, else every lane.
//! * A select demanded on `D` passes `D & c` to its true operand and
//!   `D & !c` to its false one; pure operations pass `D`.
//! * Conditions are proven with syntax only: `and`/`or` (also as selects of
//!   `i1`), `xor true`, compares and their complements as literals, a
//!   disjunctive normal form of at most [`MAX_TERMS`] terms, anything else an
//!   opaque atom (the same value is the same truth on a lane). `D => c` when
//!   every term of `D` contains a term of `c`.
//! * The join merges are value-equal on every lane, so they are applied
//!   first; the demand is then computed on the rewritten module and its
//!   rewrites keep every value on its demanded lanes (by induction from the
//!   roots, which keep their operands everywhere).

use super::{Bin, Cast, Module, Op, Term, TypeDef, V, pred};
use crate::structure::Map;

/// A disjunctive normal form larger than this is "every lane" (demand) or
/// an opaque atom (conditions).
pub(crate) const MAX_TERMS: usize = 48;

/// What the pass did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Report {
    /// Selects of non-`i1` values considered.
    pub selects: usize,
    /// Join merges taken out (level 1).
    pub joins: usize,
    /// Selects whose demanded lanes all take one side (level 2).
    pub demanded: usize,
    /// The demand did not settle (then nothing was rewritten by it).
    pub unsettled: bool,
}

/// A literal: an atom and whether it holds.
type Lit = (u32, bool);
/// A conjunction of literals, sorted, no atom twice.
type Conj = Vec<Lit>;
/// A disjunction of conjunctions; empty: false; one empty conjunction: true.
type Dnf = Vec<Conj>;
/// A block's predecessor and, for a conditional branch, the condition and
/// the side taken.
type Edge = (usize, Option<(V, bool)>);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Atom {
    Val(V),
    Cmp(u8, V, V),
}

fn true_dnf() -> Dnf {
    vec![Vec::new()]
}

/// The complement of a compare predicate (floats: ordered and unordered).
fn complement(p: u8) -> Option<u8> {
    Some(match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        pred::SLT => pred::SGE,
        _ => return None,
    })
}

fn and_terms(a: &Conj, b: &Conj) -> Option<Conj> {
    let mut out: Conj = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        let next = match (a.get(i), b.get(j)) {
            (Some(x), Some(y)) if x.0 == y.0 => {
                if x.1 != y.1 {
                    return None;
                }
                i += 1;
                j += 1;
                *x
            }
            (Some(x), Some(y)) if x.0 < y.0 => {
                i += 1;
                *x
            }
            (Some(x), None) => {
                i += 1;
                *x
            }
            (_, Some(y)) => {
                j += 1;
                *y
            }
            (None, None) => unreachable!(),
        };
        out.push(next);
    }
    Some(out)
}

fn subset(t: &Conj, x: &Conj) -> bool {
    let mut j = 0;
    for l in t {
        while j < x.len() && x[j].0 < l.0 {
            j += 1;
        }
        if j == x.len() || x[j] != *l {
            return false;
        }
        j += 1;
    }
    true
}

/// Drops terms another term contains; `None` past [`MAX_TERMS`].
fn absorb(mut terms: Dnf) -> Option<Dnf> {
    terms.sort_by_key(Vec::len);
    terms.dedup();
    let mut out: Dnf = Vec::new();
    for t in terms {
        if out.iter().any(|o| subset(o, &t)) {
            continue;
        }
        out.push(t);
        if out.len() > MAX_TERMS {
            return None;
        }
    }
    Some(out)
}

fn conj(a: &Dnf, b: &Dnf) -> Option<Dnf> {
    let mut out = Vec::new();
    for x in a {
        for y in b {
            if let Some(t) = and_terms(x, y) {
                out.push(t);
            }
        }
        if out.len() > 8 * MAX_TERMS {
            return None;
        }
    }
    absorb(out)
}

/// `a | b`; too large: every lane.
fn disj(a: &Dnf, b: &Dnf) -> Dnf {
    let mut v = a.clone();
    v.extend(b.iter().cloned());
    absorb(v).unwrap_or_else(true_dnf)
}

/// `d => c`.
fn implies(d: &Dnf, c: &Dnf) -> bool {
    d.iter().all(|x| c.iter().any(|t| subset(t, x)))
}

/// `d => !c`: every term of `d` contradicts every term of `c`.
fn implies_not(d: &Dnf, c: &Dnf) -> bool {
    d.iter().all(|x| {
        c.iter()
            .all(|t| t.iter().any(|&(a, p)| x.binary_search(&(a, !p)).is_ok()))
    })
}

struct Logic<'m> {
    m: &'m Module,
    atoms: Map<Atom, u32>,
    dnfs: Map<V, Dnf>,
}

impl<'m> Logic<'m> {
    fn new(m: &'m Module) -> Self {
        Logic {
            m,
            atoms: Map::default(),
            dnfs: Map::default(),
        }
    }

    fn atom(&mut self, a: Atom) -> u32 {
        let n = self.atoms.len() as u32;
        *self.atoms.entry(a).or_insert(n)
    }

    fn op(&self, v: V) -> Option<&'m Op> {
        match v {
            V::Inst(i) => Some(&self.m.insts[i as usize].op),
            _ => None,
        }
    }

    fn is_i1(&self, v: V) -> bool {
        self.m.types[self.m.type_of(v).0 as usize] == TypeDef::Int(1)
    }

    fn constant(&self, v: V) -> Option<bool> {
        self.m.int_value(v).map(|x| x != 0)
    }

    /// The literal an `i1` value that is no `and`/`or` stands for.
    fn lit(&mut self, v: V) -> Lit {
        match self.op(v) {
            Some(&Op::Bin(Bin::Xor, a, b)) if self.constant(b) == Some(true) => {
                let (x, p) = self.lit(a);
                (x, !p)
            }
            Some(&Op::Bin(Bin::Xor, a, b)) if self.constant(a) == Some(true) => {
                let (x, p) = self.lit(b);
                (x, !p)
            }
            Some(&Op::Cmp(p, a, b)) => match complement(p) {
                Some(q) if q < p => (self.atom(Atom::Cmp(q, a, b)), false),
                _ => (self.atom(Atom::Cmp(p, a, b)), true),
            },
            _ => (self.atom(Atom::Val(v)), true),
        }
    }

    /// `v` (an `i1`) as a disjunctive normal form.
    fn dnf(&mut self, v: V) -> Dnf {
        self.dnf_at(v, 0)
    }

    fn dnf_at(&mut self, v: V, depth: usize) -> Dnf {
        if let Some(c) = self.constant(v) {
            return if c { true_dnf() } else { Vec::new() };
        }
        if let Some(d) = self.dnfs.get(&v) {
            return d.clone();
        }
        let shape = match self.op(v) {
            Some(&Op::Bin(Bin::And, a, b)) if self.is_i1(v) => Some((true, a, b)),
            Some(&Op::Bin(Bin::Or, a, b)) if self.is_i1(v) => Some((false, a, b)),
            Some(&Op::Select(c, t, f)) if self.is_i1(v) && self.constant(f) == Some(false) => {
                Some((true, c, t))
            }
            Some(&Op::Select(c, t, f)) if self.is_i1(v) && self.constant(t) == Some(true) => {
                Some((false, c, f))
            }
            _ => None,
        };
        let made = match shape {
            Some((and, a, b)) if depth < 200 => {
                let (da, db) = (self.dnf_at(a, depth + 1), self.dnf_at(b, depth + 1));
                if and {
                    conj(&da, &db)
                } else {
                    let mut u = da;
                    u.extend(db);
                    absorb(u)
                }
            }
            _ => None,
        };
        let d = made.unwrap_or_else(|| vec![vec![self.lit(v)]]);
        self.dnfs.insert(v, d.clone());
        d
    }

    /// `!v`: exact for one conjunction (or a constant), else an opaque
    /// negated atom of `v` itself.
    fn neg(&mut self, v: V) -> Dnf {
        let d = self.dnf(v);
        match d.len() {
            0 => true_dnf(),
            1 => {
                let mut out: Dnf = d[0].iter().map(|&(a, p)| vec![(a, !p)]).collect();
                if out.is_empty() {
                    out.clear(); // !true = false
                }
                absorb(out).unwrap_or_else(|| vec![vec![(self.atom(Atom::Val(v)), false)]])
            }
            _ => vec![vec![(self.atom(Atom::Val(v)), false)]],
        }
    }
}

/// Calls every operand slot of `op` (mutable).
pub(super) fn for_each_operand_mut(op: &mut Op, mut f: impl FnMut(&mut V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(a);
            f(b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(f),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| f(&mut x.0)),
        Op::Gep(_, p, idx) => {
            f(p);
            idx.iter_mut().for_each(f);
        }
    }
}

fn inst(v: V) -> Option<usize> {
    match v {
        V::Inst(i) => Some(i as usize),
        _ => None,
    }
}

/// `dx.op` classes that compute from their operands alone on the lane.
const LANE_LOCAL: [&str; 13] = [
    "dx.op.unary.",
    "dx.op.unaryBits.",
    "dx.op.binary.",
    "dx.op.tertiary.",
    "dx.op.quaternary.",
    "dx.op.dot2.",
    "dx.op.dot3.",
    "dx.op.dot4.",
    "dx.op.dot4AddPacked.",
    "dx.op.isSpecialFloat.",
    "dx.op.legacyF32ToF16.",
    "dx.op.legacyF16ToF32.",
    "dx.op.binaryWithCarry.",
];

impl Module {
    /// Takes out the redundant merges: level 1 the join merges, level 2
    /// also the selects whose observed lanes take one side.
    pub(crate) fn redundant_merges(&mut self, level: u8) -> Report {
        let mut report = Report::default();
        if level == 0 {
            return report;
        }
        let live = self.live();
        let selects: Vec<usize> = (0..self.insts.len())
            .filter(|&i| live[i] && matches!(self.insts[i].op, Op::Select(..)))
            .filter(|&i| self.types[self.insts[i].ty.0 as usize] != TypeDef::Int(1))
            .collect();
        report.selects = selects.len();
        // Level 1: join merges, value-equal on every lane.
        let mut repl: Map<usize, V> = Map::default();
        {
            let mut lg = Logic::new(self);
            for &i in &selects {
                let Op::Select(c, x, y) = self.insts[i].op else {
                    continue;
                };
                if lg.constant(c).is_some() {
                    continue;
                }
                if self.chain_reaches(&mut lg, x, y, c, false) {
                    repl.insert(i, x);
                } else if self.chain_reaches(&mut lg, y, x, c, true) {
                    repl.insert(i, y);
                }
            }
        }
        report.joins = repl.len();
        self.replace_uses(&repl);
        if level < 2 {
            return report;
        }
        // Level 2: demand on the rewritten module.
        let live = self.live();
        let mut repl: Map<usize, V> = Map::default();
        {
            // One atom numbering for the demand and the conditions.
            let mut lg = Logic::new(self);
            let Some(demand) = self.demand(&live, &mut lg) else {
                report.unsettled = true;
                return report;
            };
            for &i in &selects {
                if !live[i] {
                    continue;
                }
                let Op::Select(c, x, y) = self.insts[i].op else {
                    continue;
                };
                let Some(d) = &demand[i] else { continue };
                if d.is_empty() || lg.constant(c).is_some() {
                    continue;
                }
                let dc = lg.dnf(c);
                if implies(d, &dc) {
                    repl.insert(i, x);
                } else if implies_not(d, &dc) {
                    repl.insert(i, y);
                }
            }
        }
        report.demanded = repl.len();
        self.replace_uses(&repl);
        report
    }

    fn strip_bitcasts(&self, mut v: V) -> V {
        while let Some(i) = inst(v) {
            match self.insts[i].op {
                Op::Cast(Cast::Bitcast, a) => v = a,
                _ => break,
            }
        }
        v
    }

    /// Whether `x` equals `y` on every lane where `c` is false (`on_c`:
    /// where it is true), following the chain of selects from `x`.
    fn chain_reaches(&self, lg: &mut Logic<'_>, x: V, y: V, c: V, on_c: bool) -> bool {
        let (mut x, y) = (self.strip_bitcasts(x), self.strip_bitcasts(y));
        let dc = lg.dnf(c);
        for _ in 0..512 {
            if x == y {
                return true;
            }
            let Some(i) = inst(x) else { return false };
            let Op::Select(g, a, b) = self.insts[i].op else {
                return false;
            };
            let next = if let Some(k) = lg.constant(g) {
                if k { a } else { b }
            } else {
                let dg = lg.dnf(g);
                let ng = lg.neg(g);
                // The lanes in question: !c (or c). There `g` is false if
                // g => c (g => !c), true if !g => c (!g => !c).
                let (false_there, true_there) = if on_c {
                    (implies_not(&dg, &dc), implies_not(&ng, &dc))
                } else {
                    (implies(&dg, &dc), implies(&ng, &dc))
                };
                if false_there {
                    b
                } else if true_there {
                    a
                } else {
                    return false;
                }
            };
            x = self.strip_bitcasts(next);
        }
        false
    }

    pub(super) fn replace_uses(&mut self, repl: &Map<usize, V>) {
        if repl.is_empty() {
            return;
        }
        let resolve = |mut v: V| {
            for _ in 0..4096 {
                match inst(v).and_then(|i| repl.get(&i)) {
                    Some(&w) => v = w,
                    None => break,
                }
            }
            v
        };
        for inst in &mut self.insts {
            for_each_operand_mut(&mut inst.op, |v| *v = resolve(*v));
        }
        for b in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = b.term {
                b.term = Some(Term::CondBr(resolve(c), t, f));
            }
        }
    }

    /// Whether a call computes from its operands alone, on its lane.
    pub(super) fn lane_local_call(&self, f: u32, args: &[V]) -> bool {
        let func = &self.funcs[f as usize];
        if func.attr != Some(super::Attr::ReadNone) {
            return false;
        }
        if !LANE_LOCAL.iter().any(|p| func.name.starts_with(p)) {
            return false;
        }
        // `dx.op.unary` also carries the derivatives (DerivCoarseX 83 ..
        // DerivFineY 86), which read the quad.
        !(func.name.starts_with("dx.op.unary.")
            && args
                .first()
                .and_then(|&a| self.int_value(a))
                .is_some_and(|op| (83..=86).contains(&op)))
    }

    /// Per instruction, the lanes on which something observable depends on
    /// its value (`None`: none). `None` overall if it does not settle.
    fn demand(&self, live: &[bool], lg: &mut Logic<'_>) -> Option<Vec<Option<Dnf>>> {
        let n = self.insts.len();
        // Block path conditions.
        let nb = self.blocks.len();
        let mut preds: Vec<Vec<Edge>> = vec![Vec::new(); nb];
        for (b, blk) in self.blocks.iter().enumerate() {
            match blk.term {
                Some(Term::Br(t)) => preds[t].push((b, None)),
                Some(Term::CondBr(c, t, f)) if t != f => {
                    preds[t].push((b, Some((c, true))));
                    preds[f].push((b, Some((c, false))));
                }
                Some(Term::CondBr(_, t, _)) => preds[t].push((b, None)),
                Some(Term::Ret) | None => {}
            }
        }
        let mut path: Vec<Option<Dnf>> = vec![None; nb];
        for b in 0..nb {
            // Walk up single-predecessor chains (iteratively, cycle-safe).
            let mut chain = Vec::new();
            let mut at = b;
            let base = loop {
                if let Some(p) = &path[at] {
                    break p.clone();
                }
                if at == 0 || preds[at].len() != 1 || chain.contains(&at) || chain.len() > nb {
                    break true_dnf();
                }
                chain.push(at);
                at = preds[at][0].0;
            };
            let mut cur = base;
            if !chain.contains(&at) && path[at].is_none() {
                path[at] = Some(cur.clone());
            }
            for &blk in chain.iter().rev() {
                if let (p, Some((c, on))) = preds[blk][0] {
                    let _ = p;
                    let cd = if on { lg.dnf(c) } else { lg.neg(c) };
                    cur = conj(&cur, &cd).unwrap_or_else(true_dnf);
                }
                path[blk] = Some(cur.clone());
            }
        }
        let block_of = {
            let mut v = vec![usize::MAX; n];
            for (b, blk) in self.blocks.iter().enumerate() {
                for &i in blk.phis.iter().chain(&blk.body) {
                    v[i as usize] = b;
                }
            }
            v
        };
        let mut d: Vec<Option<Dnf>> = vec![None; n];
        let add = |d: &mut Vec<Option<Dnf>>, v: V, what: &Dnf| -> bool {
            let Some(i) = inst(v) else { return false };
            if what.is_empty() {
                return false;
            }
            match &d[i] {
                None => {
                    d[i] = Some(what.clone());
                    true
                }
                Some(old) => {
                    if implies(what, old) {
                        return false;
                    }
                    let new = disj(old, what);
                    let changed = new != *old;
                    d[i] = Some(new);
                    changed
                }
            }
        };
        let all = true_dnf();
        // Order: blocks back to front, each body back to front.
        let order: Vec<usize> = self
            .blocks
            .iter()
            .rev()
            .flat_map(|blk| {
                blk.body
                    .iter()
                    .rev()
                    .chain(blk.phis.iter().rev())
                    .map(|&i| i as usize)
            })
            .filter(|&i| live[i])
            .collect();
        for _round in 0..12 {
            let mut changed = false;
            for blk in &self.blocks {
                if let Some(Term::CondBr(c, _, _)) = blk.term {
                    changed |= add(&mut d, c, &all);
                }
            }
            for &i in &order {
                let mine = d[i].clone();
                match &self.insts[i].op {
                    Op::Phi(inc) => {
                        for &(v, _) in inc {
                            changed |= add(&mut d, v, &all);
                        }
                    }
                    &Op::Select(c, x, y) => {
                        changed |= add(&mut d, c, &all);
                        if let Some(dd) = &mine {
                            if lg.constant(c).is_some() {
                                changed |= add(&mut d, x, dd);
                                changed |= add(&mut d, y, dd);
                            } else {
                                let (cd, nd) = (lg.dnf(c), lg.neg(c));
                                let dx = conj(dd, &cd).unwrap_or_else(true_dnf);
                                let dy = conj(dd, &nd).unwrap_or_else(true_dnf);
                                changed |= add(&mut d, x, &dx);
                                changed |= add(&mut d, y, &dy);
                            }
                        }
                    }
                    &Op::Bin(op, a, b) => {
                        if matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem) {
                            changed |= add(&mut d, a, &all);
                            changed |= add(&mut d, b, &all);
                        } else if let Some(dd) = &mine {
                            changed |= add(&mut d, a, dd);
                            changed |= add(&mut d, b, dd);
                        }
                    }
                    &Op::Cast(_, a) | &Op::Extract(a, _) => {
                        if let Some(dd) = &mine {
                            changed |= add(&mut d, a, dd);
                        }
                    }
                    &Op::Cmp(_, a, b) => {
                        if let Some(dd) = &mine {
                            changed |= add(&mut d, a, dd);
                            changed |= add(&mut d, b, dd);
                        }
                    }
                    Op::Gep(_, p, idx) => {
                        if let Some(dd) = &mine {
                            changed |= add(&mut d, *p, dd);
                            for &x in idx {
                                changed |= add(&mut d, x, dd);
                            }
                        }
                    }
                    &Op::Load(p) => changed |= add(&mut d, p, &all),
                    &Op::Store(p, v) => {
                        let at = path
                            .get(block_of[i])
                            .cloned()
                            .flatten()
                            .unwrap_or_else(true_dnf);
                        changed |= add(&mut d, p, &at);
                        changed |= add(&mut d, v, &at);
                    }
                    &Op::AtomicRmw(_, a, b) => {
                        changed |= add(&mut d, a, &all);
                        changed |= add(&mut d, b, &all);
                    }
                    &Op::CmpXchg(a, b, c) => {
                        changed |= add(&mut d, a, &all);
                        changed |= add(&mut d, b, &all);
                        changed |= add(&mut d, c, &all);
                    }
                    Op::Call(f, args) => {
                        if self.lane_local_call(*f, args) {
                            if let Some(dd) = &mine {
                                for &a in args {
                                    changed |= add(&mut d, a, dd);
                                }
                            }
                        } else {
                            let returns_nothing =
                                self.types[self.insts[i].ty.0 as usize] == TypeDef::Void;
                            let at = if returns_nothing {
                                path.get(block_of[i])
                                    .cloned()
                                    .flatten()
                                    .unwrap_or_else(true_dnf)
                            } else {
                                true_dnf()
                            };
                            for &a in args {
                                changed |= add(&mut d, a, &at);
                            }
                        }
                    }
                }
            }
            if !changed {
                return Some(d);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests;
