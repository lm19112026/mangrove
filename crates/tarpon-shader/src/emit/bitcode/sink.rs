//! Scalar memory reads sunk to their uses (`TARPON_SHADER_REGPRESS` bit
//! 1): the console's compiler hoists `s_buffer_load` and `s_load` (constants
//! and descriptor words, wave-uniform in scalar registers) to the program's
//! start, and the lowering keeps that placement. The card has no scalar
//! registers for them: each read value is a per-lane register live from the
//! start to its last use, and long programs spill them.
//!
//! This pass gives each block that uses such a value its own copy of the
//! value's computation, placed before the block's first use:
//!
//! ```text
//! b0: c = rawBufferLoad(h, 16)        b0: ...
//!     ...                             ...
//! b7: x = fmul(c, y)                  b7: c' = rawBufferLoad(h, 16)
//!                                         x = fmul(c', y)
//! ```
//!
//! Exact by construction:
//! * A copy reads the same memory as the original: only values computed
//!   from the reads the lowering tagged ([`Module::scalar_reads`]),
//!   constant buffer rows (user data, root constants) and constants,
//!   through pure lane-local instructions (arithmetic, casts, compares,
//!   selects, extracts, handle creation, the `dx.op` classes of
//!   `merges::LANE_LOCAL`), are copied, whole; the reads' own handles and
//!   addresses may be any value, read as it is (it dominates the use as
//!   the original read did). A value that also reads another lane value
//!   stays: its copy would keep that value live instead.
//! * No path from an original read to the copy's place writes memory the
//!   read could see: no store or atomic other than the groupshared ones
//!   and those to the private bitmaps (`private`, never title memory), and
//!   no barrier in a program that writes buffers, in the read's block
//!   after it, in the blocks in between, or in the use block before the
//!   copy. With bit 4 ([`super::super::REGPRESS_TEXTURES`]) texture stores
//!   do not count either: they write host textures, not the buffers the
//!   reads read, unless the title places a texture over a constant buffer
//!   it reads in the same dispatch. Other waves' writes without a barrier race with
//!   the console's read wherever it stands.
//! * A copy only goes to a block that is in no cycle, or in the read's own
//!   cycle, so it runs at most as often as the read did; with bit 2
//!   ([`super::super::REGPRESS_LOOPS`]) also into loops (each iteration
//!   reads the same memory again: exact, no write is on any path).

use super::merges::for_each_operand_mut;
use super::{Attr, Module, Op, Term, TypeDef, V, for_each_operand, successors};
use crate::structure::{Map, Set};

/// The most instructions one used value's copy may take.
pub(crate) const MAX_CLONE: usize = 48;

/// Effects that write no memory a read can see (wave and quad operations
/// are kept in place as convergent calls, but write nothing).
const NO_MEMORY: [&str; 10] = [
    "dx.op.wave",
    "dx.op.quad",
    "dx.op.storeOutput",
    "dx.op.storePatchConstant",
    "dx.op.storeVertexOutput",
    "dx.op.storePrimitiveOutput",
    "dx.op.setMeshOutputCounts",
    "dx.op.emitIndices",
    "dx.op.discard",
    "dx.op.outputComplete",
];

/// What the pass did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Report {
    /// Phis whose every entry is one value, taken out first.
    pub phis: usize,
    /// Used values given a copy in a block of their uses.
    pub values: usize,
    /// Instructions copied.
    pub copies: usize,
    /// Scalar reads among them.
    pub reads: usize,
    /// Used values left: a write on a path from a read.
    pub refused_write: usize,
    /// Used values left: the use block is in a cycle the read is not.
    pub refused_cycle: usize,
    /// Used values left: their copy would take more than the limit.
    pub refused_size: usize,
    /// Live scalar reads before the pass.
    pub tagged: usize,
    /// Whether the two diagnostics below are filled (they cost a string per
    /// entry: only the offline translation tests ask).
    pub diagnose: bool,
    /// Of the used values computed from scalar reads that also read
    /// something else: what that is, by kind (a diagnostic).
    pub blockers: std::collections::BTreeMap<String, usize>,
    /// The memory writes that keep reads in place, by operation (a
    /// diagnostic).
    pub writes: std::collections::BTreeMap<String, usize>,
}

fn inst(v: V) -> Option<usize> {
    match v {
        V::Inst(i) => Some(i as usize),
        _ => None,
    }
}

/// Per block, its strongly connected component, and whether that
/// component is a cycle (more than one block, or a block branching to
/// itself).
fn components(succ: &[Vec<usize>]) -> (Vec<usize>, Vec<bool>) {
    let n = succ.len();
    let mut pred: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, ss) in succ.iter().enumerate() {
        for &s in ss {
            pred[s].push(b);
        }
    }
    // Kosaraju: finish order on the graph, then components on the reverse.
    let mut seen = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for start in 0..n {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let mut stack = vec![(start, 0usize)];
        while let Some((b, k)) = stack.pop() {
            if k < succ[b].len() {
                stack.push((b, k + 1));
                let s = succ[b][k];
                if !seen[s] {
                    seen[s] = true;
                    stack.push((s, 0));
                }
            } else {
                order.push(b);
            }
        }
    }
    let mut comp = vec![usize::MAX; n];
    let mut count = 0;
    for &root in order.iter().rev() {
        if comp[root] != usize::MAX {
            continue;
        }
        comp[root] = count;
        let mut stack = vec![root];
        while let Some(b) = stack.pop() {
            for &p in &pred[b] {
                if comp[p] == usize::MAX {
                    comp[p] = count;
                    stack.push(p);
                }
            }
        }
        count += 1;
    }
    let mut size = vec![0usize; count];
    for &c in &comp {
        size[c] += 1;
    }
    let mut cyclic: Vec<bool> = size.iter().map(|&s| s > 1).collect();
    for (b, ss) in succ.iter().enumerate() {
        if ss.contains(&b) {
            cyclic[comp[b]] = true;
        }
    }
    (comp, cyclic)
}

/// The blocks reachable from `from` along `edges` (`from` itself only if a
/// cycle returns to it).
fn reach(edges: &[Vec<usize>], from: &[usize]) -> Vec<bool> {
    let mut r = vec![false; edges.len()];
    let mut work: Vec<usize> = Vec::new();
    for &s in from {
        if !r[s] {
            r[s] = true;
            work.push(s);
        }
    }
    while let Some(b) = work.pop() {
        for &s in &edges[b] {
            if !r[s] {
                r[s] = true;
                work.push(s);
            }
        }
    }
    r
}

/// Whether a path from read `r` to index `q` of block `c` writes memory:
/// after `r` in its block, in a block between, or in `c` before `q`.
#[allow(clippy::too_many_arguments)]
fn path_writes(
    r: usize,
    c: usize,
    q: usize,
    at: &[Option<(usize, usize)>],
    writes: &[Vec<usize>],
    write_blocks: &[usize],
    succ: &[Vec<usize>],
    pred: &[Vec<usize>],
    after: &mut Map<usize, Vec<bool>>,
    before: &mut Map<usize, Vec<bool>>,
) -> bool {
    let Some((b, p)) = at.get(r).copied().flatten() else {
        return true;
    };
    if writes[b].iter().any(|&k| k > p) || writes[c].iter().any(|&k| k < q) {
        return true;
    }
    let fwd = after.entry(b).or_insert_with(|| reach(succ, &succ[b]));
    let mids: Vec<usize> = write_blocks.iter().copied().filter(|&m| fwd[m]).collect();
    if mids.is_empty() {
        return false;
    }
    let bwd = before.entry(c).or_insert_with(|| reach(pred, &pred[c]));
    mids.iter().any(|&m| bwd[m])
}

impl Module {
    /// Sinks the scalar memory reads (see the module notes); `private` are
    /// the handles of buffers no read can see (the written-pages bitmaps),
    /// `max_copy` the most instructions one used value's copy may take;
    /// `into_cycles` also copies into loops the read is outside of (the copy
    /// then runs once per iteration: still exact, as no write is on any
    /// path, but more loads); `textures`: texture stores keep reads in place
    /// (off: they do not, see [`super::super::REGPRESS_TEXTURES`]).
    pub(crate) fn sink_scalar_reads(
        &mut self,
        private: &[V],
        max_copy: usize,
        into_cycles: bool,
        textures: bool,
    ) -> Report {
        let mut report = Report {
            diagnose: cfg!(test),
            ..Report::default()
        };
        if self.scalar_reads.is_empty()
            && !self
                .funcs
                .iter()
                .any(|f| f.name.starts_with("dx.op.cbufferLoadLegacy"))
        {
            return report;
        }
        report.phis = self.drop_single_value_phis();
        let live = self.live();
        // Barriers only matter where some thread writes buffers.
        let barriers = (0..self.insts.len())
            .any(|i| live[i] && self.writes_memory(i, private, false, textures));
        report.tagged = (0..self.insts.len())
            .filter(|&i| live[i] && self.is_scalar_read(i))
            .count();
        let n = self.blocks.len();
        let succ: Vec<Vec<usize>> = (0..n)
            .map(|b| {
                let mut s = successors(self.blocks[b].term).to_vec();
                s.dedup();
                s
            })
            .collect();
        let mut pred: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (b, ss) in succ.iter().enumerate() {
            for &s in ss {
                pred[s].push(b);
            }
        }
        let reachable = reach(&succ, &[0]);
        let (comp, cyclic) = components(&succ);
        // Where each instruction stands: block, body index (phis: none).
        let mut at: Vec<Option<(usize, usize)>> = vec![None; self.insts.len()];
        let mut phi_block: Vec<Option<usize>> = vec![None; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for (k, &i) in blk.body.iter().enumerate() {
                at[i as usize] = Some((b, k));
            }
            for &i in &blk.phis {
                phi_block[i as usize] = Some(b);
            }
        }
        // Memory writes per block (body indices).
        let mut writes: Vec<Vec<usize>> = (0..n)
            .map(|b| {
                self.blocks[b]
                    .body
                    .iter()
                    .enumerate()
                    .filter(|&(_, &i)| {
                        live[i as usize]
                            && self.writes_memory(i as usize, private, barriers, textures)
                    })
                    .map(|(k, _)| k)
                    .collect()
            })
            .collect();
        for blk in self.blocks.iter().filter(|_| report.diagnose) {
            for &i in &blk.body {
                if live[i as usize] && self.writes_memory(i as usize, private, barriers, textures) {
                    let k = match &self.insts[i as usize].op {
                        Op::Call(f, args) => {
                            let h = args.get(1).copied();
                            let via = h
                                .and_then(|h| self.call_parts(h))
                                .map_or(String::new(), |(n, _)| format!(" via {n}"));
                            format!("{}{via}", self.funcs[*f as usize].name)
                        }
                        op => format!("{op:?}").chars().take(16).collect(),
                    };
                    *report.writes.entry(k).or_default() += 1;
                }
            }
        }
        let mut write_blocks: Vec<usize> = (0..n).filter(|&b| !writes[b].is_empty()).collect();
        let mut after: Map<usize, Vec<bool>> = Map::default();
        let mut before: Map<usize, Vec<bool>> = Map::default();
        for c in 0..n {
            if !reachable[c] {
                continue;
            }
            // The used values defined in other blocks, with their first
            // use here (a phi entry from here or the branch: the end).
            let body = self.blocks[c].body.clone();
            let end = body.len();
            let mut first: Map<V, usize> = Map::default();
            let mut order: Vec<V> = Vec::new();
            let mut note = |v: V, q: usize, first: &mut Map<V, usize>| {
                if let Some(i) = inst(v)
                    && phi_block.get(i).is_some_and(Option::is_none)
                    && at.get(i).copied().flatten().is_some_and(|(b, _)| b != c)
                {
                    let e = first.entry(v).or_insert_with(|| {
                        order.push(v);
                        q
                    });
                    *e = (*e).min(q);
                }
            };
            for (k, &i) in body.iter().enumerate() {
                if live.get(i as usize).copied().unwrap_or(true) {
                    for_each_operand(&self.insts[i as usize].op, |v| note(v, k, &mut first));
                }
            }
            if let Some(Term::CondBr(v, ..)) = self.blocks[c].term {
                note(v, end, &mut first);
            }
            for &s in &succ[c] {
                for &p in &self.blocks[s].phis {
                    if !live.get(p as usize).copied().unwrap_or(true) {
                        continue;
                    }
                    if let Op::Phi(inc) = &self.insts[p as usize].op {
                        for &(v, from) in inc {
                            if from == c {
                                note(v, end, &mut first);
                            }
                        }
                    }
                }
            }
            // The values whose copy qualifies.
            let mut chosen: Vec<(V, Vec<usize>)> = Vec::new();
            for &v in &order {
                let in_c = |i: usize| at.get(i).copied().flatten().is_some_and(|(b, _)| b == c);
                let nodes = match self.sink_closure(v, &in_c, max_copy) {
                    Ok(nodes) => nodes,
                    Err(too_big) => {
                        report.refused_size += usize::from(too_big);
                        if !too_big
                            && report.diagnose
                            && let Some(k) = self.sink_blocker(v)
                        {
                            *report.blockers.entry(k).or_default() += 1;
                        }
                        continue;
                    }
                };
                let reads: Vec<usize> = nodes
                    .iter()
                    .copied()
                    .filter(|&i| self.is_scalar_read(i))
                    .collect();
                if reads.is_empty() {
                    continue;
                }
                if !into_cycles
                    && cyclic[comp[c]]
                    && reads.iter().any(|&r| {
                        at.get(r)
                            .copied()
                            .flatten()
                            .is_none_or(|(b, _)| comp[b] != comp[c])
                    })
                {
                    report.refused_cycle += 1;
                    continue;
                }
                let q = first[&v];
                if reads.iter().any(|&r| {
                    path_writes(
                        r,
                        c,
                        q,
                        &at,
                        &writes,
                        &write_blocks,
                        &succ,
                        &pred,
                        &mut after,
                        &mut before,
                    )
                }) {
                    report.refused_write += 1;
                    continue;
                }
                chosen.push((v, nodes));
            }
            if chosen.is_empty() {
                continue;
            }
            let q = chosen.iter().map(|(v, _)| first[v]).min().expect("a value");
            // The copies, in operand order, appended and then moved to `q`.
            let start = self.blocks[c].body.len();
            let mut memo: Map<V, V> = Map::default();
            for (v, nodes) in &chosen {
                let set: Set<usize> = nodes.iter().copied().collect();
                self.copy_tree(*v, c, &set, &mut memo);
                report.values += 1;
            }
            let made: Vec<u32> = self.blocks[c].body.split_off(start);
            report.copies += made.len();
            report.reads += made
                .iter()
                .filter(|&&i| {
                    matches!(self.insts[i as usize].op, Op::Call(..))
                        && self.reads_memory(i as usize)
                })
                .count();
            // Copies of scalar reads are scalar reads.
            for (&orig, &copy) in &memo {
                if let (Some(o), Some(k)) = (inst(orig), inst(copy))
                    && self.scalar_reads.contains(&(o as u32))
                {
                    self.scalar_reads.insert(k as u32);
                }
            }
            self.blocks[c].body.splice(q..q, made.iter().copied());
            at.resize(self.insts.len(), None);
            phi_block.resize(self.insts.len(), None);
            for (k, &i) in self.blocks[c].body.iter().enumerate() {
                at[i as usize] = Some((c, k));
            }
            writes[c] = self.blocks[c]
                .body
                .iter()
                .enumerate()
                .filter(|&(_, &i)| {
                    live.get(i as usize).copied().unwrap_or(true)
                        && self.writes_memory(i as usize, private, barriers, textures)
                })
                .map(|(k, _)| k)
                .collect();
            if !writes[c].is_empty() && !write_blocks.contains(&c) {
                write_blocks.push(c);
            }
            // Reads at and after `q` take the copies.
            let swap = |v: &mut V| {
                if let Some(&w) = memo.get(v) {
                    *v = w;
                }
            };
            let made_set: Set<u32> = made.iter().copied().collect();
            for &i in &self.blocks[c].body[q..] {
                if !made_set.contains(&i) {
                    for_each_operand_mut(&mut self.insts[i as usize].op, swap);
                }
            }
            if let Some(Term::CondBr(v, t, f)) = self.blocks[c].term {
                let mut v = v;
                swap(&mut v);
                self.blocks[c].term = Some(Term::CondBr(v, t, f));
            }
            for &s in &succ[c] {
                let phis = self.blocks[s].phis.clone();
                for p in phis {
                    if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                        for (v, from) in inc.iter_mut() {
                            if *from == c {
                                swap(v);
                            }
                        }
                    }
                }
            }
        }
        report
    }

    /// The instructions a copy of `v` in a block takes: `v` must compute from
    /// scalar reads and constants alone (the reads' handles and addresses
    /// read as they are), through copyable instructions none of which is in
    /// the block (`in_c`); `Err(true)` past `max`, `Err(false)` when `v` has
    /// no such copy.
    fn sink_closure(
        &self,
        v: V,
        in_c: &dyn Fn(usize) -> bool,
        max: usize,
    ) -> Result<Vec<usize>, bool> {
        let mut nodes: Vec<usize> = Vec::new();
        let mut seen: Set<usize> = Set::default();
        let mut work = vec![inst(v).ok_or(false)?];
        if !self.sink_copyable(work[0]) {
            return Err(false);
        }
        seen.insert(work[0]);
        while let Some(i) = work.pop() {
            nodes.push(i);
            if nodes.len() > max {
                return Err(true);
            }
            let mut next = Vec::new();
            let mut lane = false;
            let read = self.is_scalar_read(i);
            for_each_operand(&self.insts[i].op, |x| {
                if let Some(o) = inst(x)
                    && !seen.contains(&o)
                {
                    if self.sink_copyable(o) {
                        next.push(o);
                    } else if !read {
                        lane = true;
                    }
                }
            });
            // Only computations of scalar reads and constants move: a copy
            // that read a lane value would keep that value live instead. A
            // read's own handle and address may be anything (they stay
            // where they are, one value for all the reads through them).
            if lane {
                return Err(false);
            }
            for o in next {
                if in_c(o) {
                    return Err(false);
                }
                seen.insert(o);
                work.push(o);
            }
        }
        Ok(nodes)
    }

    /// For a value computed from a scalar read through copyable
    /// instructions that also reads something else: the first such thing's
    /// kind (`None` when no scalar read is under it).
    fn sink_blocker(&self, v: V) -> Option<String> {
        let mut work = vec![inst(v)?];
        let mut seen: Set<usize> = Set::default();
        let mut first: Option<String> = None;
        let mut read = false;
        while let Some(i) = work.pop() {
            if !seen.insert(i) || seen.len() > 256 {
                continue;
            }
            if self.is_scalar_read(i) {
                read = true;
            }
            if !self.sink_copyable(i) {
                if first.is_none() {
                    first = Some(match &self.insts[i].op {
                        Op::Call(f, _) => self.funcs[*f as usize].name.clone(),
                        Op::Phi(_) => "phi".into(),
                        Op::Load(_) => "load".into(),
                        Op::Gep(..) => "gep".into(),
                        op => format!("{op:?}").chars().take(12).collect(),
                    });
                }
                continue;
            }
            for_each_operand(&self.insts[i].op, |x| {
                if let Some(o) = inst(x) {
                    work.push(o);
                }
            });
        }
        if read { first } else { None }
    }

    /// Whether instruction `i` reads what scalar memory loads read: a tagged
    /// read, or a constant buffer row (`cbufferLoadLegacy`: the user data and
    /// root constant buffers, which the program never writes).
    fn is_scalar_read(&self, i: usize) -> bool {
        self.scalar_reads.contains(&(i as u32))
            || matches!(&self.insts[i].op, Op::Call(f, _)
                if self.funcs[*f as usize].attr == Some(Attr::ReadOnly)
                    && self.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy"))
    }

    /// Whether instruction `i` may be copied: a tagged scalar read or a
    /// pure lane-local instruction.
    fn sink_copyable(&self, i: usize) -> bool {
        let v = V::Inst(i as u32);
        let keyed = |x: &V| {
            self.chosen.contains_key(x) || self.tails.contains_key(x) || self.zeroed.contains_key(x)
        };
        if keyed(&v) {
            return false;
        }
        match &self.insts[i].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => true,
            Op::Extract(a, _) => !keyed(a),
            Op::Call(f, args) => {
                if self.is_scalar_read(i) {
                    return true;
                }
                let func = &self.funcs[*f as usize];
                self.lane_local_call(*f, args)
                    || (func.attr == Some(Attr::ReadNone)
                        && (func.name.starts_with("dx.op.createHandle")
                            || func.name.starts_with("dx.op.annotateHandle")))
            }
            _ => false,
        }
    }

    /// Appends to block `c` a copy of `v`'s computation over `nodes` (the
    /// other operands read as they are), once per instruction (`memo`).
    fn copy_tree(&mut self, v: V, c: usize, nodes: &Set<usize>, memo: &mut Map<V, V>) -> V {
        let Some(i) = inst(v).filter(|i| nodes.contains(i)) else {
            return v;
        };
        if let Some(&done) = memo.get(&v) {
            return done;
        }
        let mut op = self.insts[i].op.clone();
        let ty = self.insts[i].ty;
        let mut ops: Vec<V> = Vec::new();
        for_each_operand(&op, |x| ops.push(x));
        let copies: Vec<V> = ops
            .into_iter()
            .map(|x| self.copy_tree(x, c, nodes, memo))
            .collect();
        let mut k = 0;
        for_each_operand_mut(&mut op, |x| {
            *x = copies[k];
            k += 1;
        });
        let made = self.push(c, ty, op);
        if let Some(&f) = self.fmf.get(&(i as u32)) {
            let V::Inst(m) = made else { unreachable!() };
            self.fmf.insert(m, f);
        }
        memo.insert(v, made);
        made
    }

    /// Whether instruction `i` writes memory a read could see (see the
    /// module notes).
    /// `barriers`: whether a barrier counts (the program writes buffers
    /// somewhere, so another thread's write may land before one);
    /// `textures`: whether texture stores count.
    fn writes_memory(&self, i: usize, private: &[V], barriers: bool, textures: bool) -> bool {
        match &self.insts[i].op {
            Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, ..) => {
                self.pointer_space(*p) != Some(3)
            }
            Op::Call(f, args) => {
                let func = &self.funcs[*f as usize];
                if matches!(func.attr, Some(Attr::ReadNone | Attr::ReadOnly)) {
                    return false;
                }
                if NO_MEMORY.iter().any(|n| func.name.starts_with(n)) {
                    return false;
                }
                // Texture stores write the host's textures, not the
                // buffers the scalar reads read (the heap's raw and
                // constant views), unless a title places a texture over a
                // constant buffer it reads in the same dispatch
                // (`textures`: assume it does not).
                if !textures && func.name.starts_with("dx.op.textureStore") {
                    return false;
                }
                if func.name.starts_with("dx.op.barrier") {
                    return barriers;
                }
                !args.get(1).is_some_and(|h| private.contains(h))
            }
            _ => false,
        }
    }

    /// Whether instruction `i` is a read-only call.
    fn reads_memory(&self, i: usize) -> bool {
        matches!(&self.insts[i].op, Op::Call(f, _) if self.funcs[*f as usize].attr == Some(Attr::ReadOnly))
    }

    /// The address space of pointer `p`.
    fn pointer_space(&self, p: V) -> Option<u32> {
        match self.types[self.type_of(p).0 as usize] {
            TypeDef::Ptr(_, space) => Some(space),
            _ => None,
        }
    }

    /// Replaces each phi whose entries are all one value (or the phi
    /// itself) by that value; returns how many.
    fn drop_single_value_phis(&mut self) -> usize {
        let mut repl: Map<usize, V> = Map::default();
        loop {
            let before = repl.len();
            for b in 0..self.blocks.len() {
                for &p in &self.blocks[b].phis {
                    let p = p as usize;
                    if repl.contains_key(&p) {
                        continue;
                    }
                    let Op::Phi(inc) = &self.insts[p].op else {
                        continue;
                    };
                    let resolve = |mut v: V| {
                        while let Some(&w) = inst(v).and_then(|i| repl.get(&i)) {
                            v = w;
                        }
                        v
                    };
                    let mut one: Option<V> = None;
                    let mut single = !inc.is_empty();
                    for &(v, _) in inc {
                        let v = resolve(v);
                        if v == V::Inst(p as u32) {
                            continue;
                        }
                        match one {
                            None => one = Some(v),
                            Some(o) if o == v => {}
                            Some(_) => {
                                single = false;
                                break;
                            }
                        }
                    }
                    if single && let Some(v) = one {
                        repl.insert(p, v);
                    }
                }
            }
            if repl.len() == before {
                break;
            }
        }
        let n = repl.len();
        self.replace_uses(&repl);
        for blk in &mut self.blocks {
            blk.phis.retain(|p| !repl.contains_key(&(*p as usize)));
        }
        n
    }
}

#[cfg(test)]
mod tests;
