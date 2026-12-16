//! `v_readfirstlane_b32` reads a console wave64's 32-lane host halves can
//! make each by itself, with no value passed between them.
//!
//! The console reads the first lane EXEC has across the wave's 64 lanes; a
//! host half, the first it has of its own 32. The two agree, and nothing
//! needs to cross the halves, where:
//!
//! 1. **The value is the same in every lane EXEC has at the read.** Every
//!    instruction that made it ran under the read's EXEC, or before the
//!    chain of `s_and_saveexec_b64` instructions that narrowed it in the
//!    same block. Plain VALU operations compute it from constants and
//!    scalar registers alone, so every active
//!    lane holds the same function of the same scalars. The scalars are
//!    root parameters and what scalar ALU operations make of them: what each host half computes for itself in every halves
//!    translation, none of them made from a lane mask or a lane's value
//!    (scalar loads from memory are not among them, see `scalar_ok_of`). A
//!    multiply-accumulate (`v_mac_f32`, `v_fmac_f32`) adds to its old
//!    destination, which is held to the same as its operands.
//! 2. **Only lanes EXEC has at the read see the result.** A half with no
//!    active lane reads a lane of its own that does not hold the value; that
//!    is harmless only if no lane outside the read's EXEC ever sees what it
//!    read. So every instruction that reads the result, or a scalar made from
//!    it, is a scalar ALU operation (whose results are held to the same) or
//!    a vector instruction that writes no scalar register and runs under an
//!    EXEC no wider than the read's: one made from it by compares into EXEC,
//!    ANDs and copies of such masks (`s_and_saveexec`, `s_and_b64`,
//!    `s_andn2_b64` of one, `s_mov_b64` of one, phis of them). No branch,
//!    scalar memory access, EXEC, VCC or M0 write takes it.
//!
//! With both, a half with an active lane reads the console's value and a
//! half without one reads something no lane of the result's readers can
//! see. Where EXEC is empty in the whole console wave, no reader runs at
//! all. The read must be in no cycle, so its EXEC value is one mask.
//!
//! Before #522 such reads were made each by its own host half without these
//! checks; #522 refused every read of a value that may differ between the
//! lanes of the console wave in code the halves cannot meet in, which left
//! out GTA VI's `8bb272e763f76148` (a division by a constant-buffer value
//! whose reciprocal the console compiler reads from the first lane).

use std::collections::{HashMap, HashSet};

use super::Parts;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Inst, Reg, VCC, Value};
use crate::structure::Atom;

/// The results (the SGPR value written) of the `v_readfirstlane_b32` reads
/// of a wave64 program each host half can make by itself (module notes).
pub(super) fn read_alone(x: &Parts) -> HashSet<Value> {
    let p = x.p;
    if !x.native.wave64 {
        return HashSet::new();
    }
    let mut def: HashMap<Value, (usize, usize)> = HashMap::new();
    let mut phi_def: HashMap<Value, (usize, usize)> = HashMap::new();
    let mut uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (k, phi) in block.phis.iter().enumerate() {
            phi_def.insert(phi.value, (b, k));
            for &a in &phi.args {
                phi_uses.entry(a).or_default().push((b, k));
            }
        }
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                def.insert(v, (b, i));
            }
            for &(_, v) in &inst.reads {
                uses.entry(v).or_default().push((b, i));
            }
        }
    }
    let a = Analysis {
        x,
        def,
        phi_def,
        uses,
        phi_uses,
        params: x
            .res
            .params
            .iter()
            .map(|&(v, _, _)| v)
            .chain(group_inputs(x))
            .collect(),
        memory_stable: !p
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(writes_buffer_memory)),
    };
    let mut out = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() != "v_readfirstlane_b32" {
                continue;
            }
            let Some(&(_, result)) = inst.writes.first() else {
                continue;
            };
            if a.alone(b, i, inst) {
                out.insert(result);
            }
        }
    }
    out
}

/// Values decided (`Some`), and being decided (`None`).
type Memo = HashMap<Value, Option<bool>>;

struct Analysis<'a, 'p> {
    x: &'a Parts<'p>,
    /// Where each value is written: (block, instruction).
    def: HashMap<Value, (usize, usize)>,
    /// Where each phi value is: (block, phi).
    phi_def: HashMap<Value, (usize, usize)>,
    /// The instructions reading each value.
    uses: HashMap<Value, Vec<(usize, usize)>>,
    /// The phis taking each value.
    phi_uses: HashMap<Value, Vec<(usize, usize)>>,
    params: HashSet<Value>,
    /// The program writes no buffer memory (see [`writes_buffer_memory`]):
    /// the bytes a scalar load reads cannot change during the dispatch.
    memory_stable: bool,
}

/// The system SGPRs a compute program starts with that are one value in
/// the whole group (its group ids): each host half gets the same. Not the
/// thread-group size register, whose wave id differs between waves.
fn group_inputs(x: &Parts) -> Vec<Value> {
    let crate::native::StageIo::Cs(cs) = &x.native.io else {
        return Vec::new();
    };
    // COMPUTE_PGM_RSRC2.TG_SIZE_EN.
    if cs.rsrc2 >> 10 & 1 != 0 {
        return Vec::new();
    }
    x.p.inputs
        .iter()
        .filter(|(r, _)| matches!(r, Reg::S(k) if *k < 100))
        .map(|&(_, v)| v)
        .collect()
}

/// Whether `inst` may write buffer memory: any store or atomic of the
/// buffer, flat/global/scratch and scalar memory classes, and every GDS or
/// ordered-count form (anything unknown counts as a write: a memory
/// instruction without a name too).
///
/// Not counted, and why:
/// - Image stores and atomics (`image_store*`, `image_atomic*`): a title
///   texture is a Metal texture of its own in our translation, never the
///   bytes of a buffer. A texture the GPU writes keeps its texels in the
///   host copy; they go back to title memory only after the host GPU fence
///   (`tarpon-gpu`'s `texback`), outside the dispatch. Typed buffers are
///   `buffer_*_format` (MTBUF) forms, which count as buffer stores here.
/// - LDS (`ds_*` without `gds`): group-shared on-chip memory a scalar load
///   cannot address.
/// - Exports (`exp`): they leave through the pipeline, not memory.
fn writes_buffer_memory(inst: &Inst) -> bool {
    let name = inst.name();
    let write = name.contains("store") || name.contains("atomic");
    match &inst.fields {
        Fields::Buffer { .. } | Fields::Flat { .. } | Fields::Smem { .. } => {
            name.is_empty() || write
        }
        // GDS counters (`ds_append`, `ds_consume`, `ds_ordered_count`,
        // `ds_gws_*`, any `gds` access) are not LDS: leave them out of the
        // proof rather than reason about what a GDS address can alias.
        Fields::Ds { gds, .. } => {
            *gds
                || name.is_empty()
                || name.starts_with("ds_gws")
                || matches!(name, "ds_append" | "ds_consume" | "ds_ordered_count")
        }
        Fields::Image { .. }
        | Fields::Sop { .. }
        | Fields::Sopp { .. }
        | Fields::Valu(_)
        | Fields::Vintrp { .. }
        | Fields::Exp { .. } => false,
    }
}

/// Lane masks and other registers a value of the first condition may not be
/// made from or go to: VCC, M0, EXEC (and what lies past them).
fn special(code: u8) -> bool {
    code >= VCC
}

impl Analysis<'_, '_> {
    fn inst(&self, at: (usize, usize)) -> &Inst {
        &self.x.p.blocks[at.0].insts[at.1]
    }

    fn alone(&self, b: usize, i: usize, read: &Inst) -> bool {
        let Fields::Valu(v) = &read.fields else {
            return false;
        };
        let Some(&Operand::Vector { reg, .. }) = v.src.first() else {
            return false;
        };
        let (Some(src), Some(exec)) = (read.read(Reg::V(reg)), self.exec(read)) else {
            return false;
        };
        let Some(&(_, result)) = read.writes.first() else {
            return false;
        };
        self.scalar_copy(src, exec)
            || self.single_thread(b, i)
            || !self.on_cycle(b)
                && self.active_alike(src, exec, &mut HashMap::new())
                && self.seen_only_inside(result, exec)
    }

    /// Condition 3 (whole, no other): the vector `src` holds, in every lane,
    /// a scalar each host half computes alike, or a constant: a copy
    /// (`v_mov_b32 v, s`) made under the read's own EXEC, or one of several
    /// such copies chosen by branches on scalar tests alone (a phi where
    /// no lane-dependent branch splits the lanes, [`Analysis::uniform_join`]).
    /// The read gives that scalar whichever lane it reads, in a host wave
    /// that runs it at all, so there is no value for a lane outside EXEC to
    /// see wrong and nothing to check of the result's readers. (The console
    /// compiler moves a scalar through a VGPR and back to keep it out of a
    /// register it needs, and selects between such copies.)
    fn scalar_copy(&self, src: Value, exec: (Value, Value)) -> bool {
        self.scalar_valued(src, exec, &mut HashMap::new())
    }

    fn scalar_valued(&self, v: Value, exec: (Value, Value), memo: &mut Memo) -> bool {
        match memo.get(&v) {
            Some(&r) => return r.unwrap_or(false),
            None => memo.insert(v, None),
        };
        let r = self.scalar_valued_of(v, exec, memo);
        memo.insert(v, Some(r));
        r
    }

    fn scalar_valued_of(&self, v: Value, exec: (Value, Value), memo: &mut Memo) -> bool {
        if let Some(&(b, k)) = self.phi_def.get(&v) {
            let phi = &self.x.p.blocks[b].phis[k];
            return matches!(phi.reg, Reg::V(_))
                && self.uniform_join(b)
                && phi.args.iter().all(|&a| self.scalar_valued(a, exec, memo));
        }
        let Some(&at) = self.def.get(&v) else {
            return false;
        };
        let inst = self.inst(at);
        let Fields::Valu(f) = &inst.fields else {
            return false;
        };
        if inst.name() != "v_mov_b32"
            || f.dpp.is_some()
            || f.sdwa.is_some()
            || f.opsel != 0
            || f.src.len() != 1
            || !self.producer_covers_exec(at, exec)
        {
            return false;
        }
        match f.src[0] {
            Operand::Const(c) => crate::resource::inline(c).is_some(),
            Operand::Literal(_) => true,
            Operand::Scalar { code, dwords: 1 } => {
                code != NULL
                    && !special(code)
                    && inst
                        .read(Reg::S(code))
                        .is_some_and(|s| self.scalar_ok(s, &mut HashMap::new()))
            }
            // A copy of another such vector.
            Operand::Vector { reg, dwords: 1 } => inst
                .read(Reg::V(reg))
                .is_some_and(|y| self.scalar_valued(y, exec, memo)),
            _ => false,
        }
    }

    /// Whether every lane that reaches the join block `j` came along the
    /// same edge: no branch whose condition is not made of scalar tests of
    /// scalars each host half computes alike splits the lanes among `j`'s
    /// predecessors (one the lanes reach by a back edge counts as split).
    fn uniform_join(&self, j: usize) -> bool {
        let (p, st) = (self.x.p, self.x.st);
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut rpo = vec![usize::MAX; p.blocks.len()];
        for (r, &b) in order.iter().enumerate() {
            rpo[b] = r;
        }
        if p.blocks[j].preds.iter().any(|&q| rpo[q] >= rpo[j]) {
            return false;
        }
        let Some(regions) = super::halves::branch_regions(p, st) else {
            return false;
        };
        regions.iter().all(|(d, region)| {
            if region[j] || !p.blocks[j].preds.iter().any(|&q| region[q]) {
                return true;
            }
            let crate::structure::LaneExit::Branch { when, .. } = st.exits[*d] else {
                return true;
            };
            st.bools.support(when).iter().all(|a| match *a {
                Atom::Uniform(scc) => self.def.get(&scc).is_some_and(|&at| {
                    self.inst(at).reads.iter().all(|&(r, rv)| match r {
                        Reg::S(code) => !special(code) && self.scalar_ok(rv, &mut HashMap::new()),
                        Reg::V(_) | Reg::Scc => false,
                    })
                }),
                _ => false,
            })
        })
    }

    /// Condition 4 (whole, no other): the instruction runs in at most one
    /// thread of the group: its lanes' conditions (the block's, and its
    /// own guard) hold only where the thread id of a one-row group (`v0`)
    /// equals a constant. Only the host wave that holds that thread runs
    /// the block at all, and reads the first lane it has: that thread's.
    fn single_thread(&self, b: usize, i: usize) -> bool {
        let st = self.x.st;
        let crate::native::StageIo::Cs(cs) = &self.x.native.io else {
            return false;
        };
        if cs.threads[1] != 1 || cs.threads[2] != 1 {
            return false;
        }
        let Some(&(_, tid)) = self.x.p.inputs.iter().find(|(r, _)| *r == Reg::V(0)) else {
            return false;
        };
        let (Some(&reach), Some(guard)) = (
            st.reach.get(b),
            st.guards.get(b).and_then(|g| g.get(i)).copied(),
        ) else {
            return false;
        };
        let mut facts = vec![(reach, true)];
        let mut atoms = st.bools.support(reach);
        if let Some(g) = guard {
            facts.push((g, true));
            atoms.extend(st.bools.support(g));
        }
        atoms.into_iter().any(|a| {
            matches!(a, Atom::Lane(w) if self.compares_thread_id(w, tid))
                && st.bools.decides(&facts, a) == Some(true)
        })
    }

    /// Whether the lane mask `w` is `v_cmp_eq` of the thread id `tid` and a
    /// constant.
    fn compares_thread_id(&self, w: Value, tid: Value) -> bool {
        let Some(&at) = self.def.get(&w) else {
            return false;
        };
        let inst = self.inst(at);
        let Fields::Valu(f) = &inst.fields else {
            return false;
        };
        let name = inst.name();
        if !(name.starts_with("v_cmp_eq_") || name.starts_with("v_cmpx_eq_"))
            || !(name.ends_with("_u32") || name.ends_with("_i32"))
            || f.dpp.is_some()
            || f.sdwa.is_some()
            || f.opsel != 0
        {
            return false;
        }
        let constant = |op: &Operand| match *op {
            Operand::Const(c) => crate::resource::inline(c).is_some(),
            Operand::Literal(_) => true,
            _ => false,
        };
        let id = |op: &Operand| match *op {
            Operand::Vector { reg, dwords: 1 } => inst.read(Reg::V(reg)) == Some(tid),
            _ => false,
        };
        match f.src.as_slice() {
            [a, b] => constant(a) && id(b) || id(a) && constant(b),
            _ => false,
        }
    }

    /// The EXEC value (both dwords) a vector instruction runs under.
    fn exec(&self, inst: &Inst) -> Option<(Value, Value)> {
        Some((inst.read(Reg::S(EXEC))?, inst.read(Reg::S(EXEC + 1))?))
    }

    /// The producer ran in every lane the read may select. Match the same
    /// EXEC pair or a chain of narrowings after the producer in its own block.
    fn producer_covers_exec(&self, producer: (usize, usize), mut read: (Value, Value)) -> bool {
        let Some(written_under) = self.exec(self.inst(producer)) else {
            return false;
        };
        let mut before = usize::MAX;
        while written_under != read {
            let Some(&site) = self.def.get(&read.0) else {
                return false;
            };
            if self.def.get(&read.1) != Some(&site)
                || producer.0 != site.0
                || !(producer.1 < site.1 && site.1 < before)
            {
                return false;
            }
            let narrow = self.inst(site);
            if narrow.name() != "s_and_saveexec_b64" {
                return false;
            }
            let Some(parent) = self.exec(narrow) else {
                return false;
            };
            before = site.1;
            read = parent;
        }
        true
    }

    fn on_cycle(&self, b: usize) -> bool {
        let blocks = &self.x.p.blocks;
        let mut seen = vec![false; blocks.len()];
        let mut stack = blocks[b].exit.successors();
        while let Some(q) = stack.pop() {
            if q == b {
                return true;
            }
            if !std::mem::replace(&mut seen[q], true) {
                stack.extend(blocks[q].exit.successors());
            }
        }
        false
    }

    /// Condition 1: `v` is the same in every lane active under `exec`.
    /// `memo`: values decided, and those being decided (`None`: a value
    /// that needs itself is not proven).
    fn active_alike(&self, v: Value, exec: (Value, Value), memo: &mut Memo) -> bool {
        match memo.get(&v) {
            Some(&r) => return r.unwrap_or(false),
            None => memo.insert(v, None),
        };
        let r = self.active_alike_of(v, exec, memo);
        memo.insert(v, Some(r));
        r
    }

    fn active_alike_of(&self, v: Value, exec: (Value, Value), memo: &mut Memo) -> bool {
        let Some(&at) = self.def.get(&v) else {
            return false;
        };
        let inst = self.inst(at);
        let Fields::Valu(f) = &inst.fields else {
            return false;
        };
        let name = inst.name();
        let plain = f.dpp.is_none()
            && f.sdwa.is_none()
            && f.carry.is_none()
            && f.opsel == 0
            && ![
                "lane", "cndmask", "mbcnt", "_co_", "interp", "dot", "cmp", "16", "mix", "perm",
                "sad", "msad", "qsad",
            ]
            .iter()
            .any(|n| name.contains(n));
        if !plain
            || !matches!(f.dst, Some(Operand::Vector { .. }))
            || !self.producer_covers_exec(at, exec)
        {
            return false;
        }
        // A multiply-accumulate adds to its old destination: an operand too.
        if name.contains("mac") {
            let Some(Operand::Vector { reg, .. }) = f.dst else {
                return false;
            };
            if !inst
                .read(Reg::V(reg))
                .is_some_and(|old| self.active_alike(old, exec, memo))
            {
                return false;
            }
        }
        f.src.iter().all(|op| match *op {
            Operand::Const(c) => c < 251,
            Operand::Literal(_) => true,
            Operand::Scalar { code, dwords } => {
                !special(code)
                    && (0..dwords).all(|k| {
                        inst.read(Reg::S(code + k))
                            .is_some_and(|s| self.scalar_ok(s, &mut HashMap::new()))
                    })
            }
            Operand::Vector { reg, dwords } => (0..dwords).all(|k| {
                inst.read(Reg::V(reg + k))
                    .is_some_and(|s| self.active_alike(s, exec, memo))
            }),
            Operand::Attr { .. } => false,
        })
    }

    /// A scalar value each host half computes alike: a root parameter, or
    /// what scalar loads and scalar ALU operations make of them.
    fn scalar_ok(&self, v: Value, memo: &mut Memo) -> bool {
        if self.params.contains(&v) {
            return true;
        }
        match memo.get(&v) {
            Some(&r) => return r.unwrap_or(false),
            None => memo.insert(v, None),
        };
        let r = self.scalar_ok_of(v, memo);
        memo.insert(v, Some(r));
        r
    }

    fn scalar_ok_of(&self, v: Value, memo: &mut Memo) -> bool {
        if let Some(&(b, k)) = self.phi_def.get(&v) {
            // Only a phi of one value (and itself, around a loop).
            let phi = &self.x.p.blocks[b].phis[k];
            let mut others = phi.args.iter().filter(|&&a| a != v);
            let Some(&first) = others.next() else {
                return false;
            };
            return others.all(|&a| a == first) && self.scalar_ok(first, memo);
        }
        let Some(&at) = self.def.get(&v) else {
            return false;
        };
        let inst = self.inst(at);
        let name = inst.name();
        let reads_ok = |memo: &mut Memo| {
            inst.reads.iter().all(|&(r, rv)| match r {
                Reg::S(code) => !special(code) && self.scalar_ok(rv, memo),
                Reg::Scc | Reg::V(_) => false,
            })
        };
        match &inst.fields {
            Fields::Sop { .. } => {
                // Counts and finds of a 32-bit number are plain arithmetic;
                // the 64-bit forms count lanes of a mask.
                let banned = [
                    "exec",
                    "pc",
                    "getreg",
                    "setreg",
                    "movrel",
                    "cbranch",
                    "sendmsg",
                    "memtime",
                    "memrealtime",
                    "ttrace",
                ];
                let mask_forms = ["bcnt", "ff0", "ff1", "flbit", "wqm", "quadmask"];
                !mask_forms
                    .iter()
                    .any(|n| name.contains(n) && !name.ends_with("_b32"))
                    && !banned.iter().any(|n| name.contains(n))
                    && reads_ok(memo)
            }
            // A scalar load reads memory, which the console's wave reads
            // once and each host half reads for itself. The two agree only
            // if the bytes cannot change between the halves' reads, so a
            // load counts as alike in both halves only in a program that
            // writes no buffer memory at all (`memory_stable`): nothing in
            // the dispatch can then change what the halves read. Memory
            // that another dispatch writes is ordered against this one by
            // the title's barriers, as for every other read. Anything else
            // (a program that stores to or atomically updates a buffer, even
            // one the load does not read) goes through the halves' exchange.
            Fields::Smem { .. } => {
                self.memory_stable
                    && (name.starts_with("s_load_") || name.starts_with("s_buffer_load_"))
                    && reads_ok(memo)
            }
            _ => false,
        }
    }

    /// Condition 2: only instructions running under an EXEC no wider than
    /// `exec` see `result`, or scalars made from it.
    fn seen_only_inside(&self, result: Value, exec: (Value, Value)) -> bool {
        let inside = self.masks_inside(exec);
        let mut tainted = vec![result];
        let mut done: HashSet<Value> = HashSet::new();
        while let Some(t) = tainted.pop() {
            if !done.insert(t) {
                continue;
            }
            for &(b, k) in self.phi_uses.get(&t).into_iter().flatten() {
                let phi = &self.x.p.blocks[b].phis[k];
                if !matches!(phi.reg, Reg::S(c) if !special(c)) {
                    return false;
                }
                tainted.push(phi.value);
            }
            for &at in self.uses.get(&t).into_iter().flatten() {
                let inst = self.inst(at);
                if let Some((lo, hi)) = self.exec(inst) {
                    // A vector instruction: only under a mask inside the
                    // read's, and writing no scalar (nor a lane by index).
                    let writes_scalar = inst.writes.iter().any(|w| !matches!(w.0, Reg::V(_)));
                    if !inside.contains(&lo)
                        || !inside.contains(&hi)
                        || writes_scalar
                        || inst.name().contains("lane")
                    {
                        return false;
                    }
                    continue;
                }
                let Fields::Sop { .. } = &inst.fields else {
                    return false;
                };
                let name = inst.name();
                let to_special = inst
                    .writes
                    .iter()
                    .any(|w| matches!(w.0, Reg::S(c) if special(c)));
                if to_special
                    || ["exec", "pc", "cbranch", "setreg", "sendmsg", "movrel"]
                        .iter()
                        .any(|n| name.contains(n))
                {
                    return false;
                }
                tainted.extend(inst.writes.iter().map(|w| w.1));
            }
        }
        true
    }

    /// The EXEC-like mask dwords no wider than `exec`'s: `exec` itself, and
    /// what compares into EXEC, `s_and_saveexec`, ANDs, `s_andn2` and copies
    /// make of them, and phis of them (the greatest such set: around a loop a
    /// phi of masks no wider stays so).
    fn masks_inside(&self, exec: (Value, Value)) -> HashSet<Value> {
        let p = self.x.p;
        // Every SGPR dword value an operation of those kinds writes, by the
        // rule that keeps it inside.
        let mut rules: HashMap<Value, Vec<Value>> = HashMap::new();
        let mut any: HashMap<Value, Vec<Value>> = HashMap::new();
        for block in &p.blocks {
            for phi in &block.phis {
                if matches!(phi.reg, Reg::S(_)) {
                    rules.insert(phi.value, phi.args.clone());
                }
            }
            for inst in &block.insts {
                let name = inst.name();
                let read = |code: u8| inst.read(Reg::S(code));
                let src = |k: usize| match &inst.fields {
                    Fields::Sop { src, .. } => src.get(k).copied(),
                    _ => None,
                };
                let dword = |op: Option<Operand>, d: u8| match op {
                    Some(Operand::Scalar { code, .. }) => read(code + d),
                    _ => None,
                };
                for &(r, w) in &inst.writes {
                    let Reg::S(code) = r else { continue };
                    let d = code & 1;
                    let exec_in = read(EXEC + d);
                    if (code == EXEC || code == EXEC + 1)
                        && (name.starts_with("v_cmpx_") || name == "s_and_saveexec_b64")
                    {
                        if let Some(e) = exec_in {
                            rules.insert(w, vec![e]);
                        }
                        continue;
                    }
                    match name {
                        "s_and_saveexec_b64" => {
                            // The saved copy of the old EXEC.
                            if let Some(e) = exec_in {
                                rules.insert(w, vec![e]);
                            }
                        }
                        "s_mov_b64" => {
                            if let Some(s) = dword(src(0), d) {
                                rules.insert(w, vec![s]);
                            }
                        }
                        "s_andn2_b64" => {
                            if let Some(s) = dword(src(0), d) {
                                rules.insert(w, vec![s]);
                            }
                        }
                        "s_and_b64" => {
                            let both: Vec<Value> = [dword(src(0), d), dword(src(1), d)]
                                .into_iter()
                                .flatten()
                                .collect();
                            any.insert(w, both);
                        }
                        _ => {}
                    }
                }
            }
        }
        let mut inside: HashSet<Value> = rules.keys().chain(any.keys()).copied().collect();
        inside.insert(exec.0);
        inside.insert(exec.1);
        loop {
            let before = inside.len();
            let keep: Vec<Value> = inside
                .iter()
                .copied()
                .filter(|v| {
                    *v == exec.0
                        || *v == exec.1
                        || rules.get(v).is_some_and(|args| {
                            !args.is_empty() && args.iter().all(|a| inside.contains(a))
                        })
                        || any
                            .get(v)
                            .is_some_and(|args| args.iter().any(|a| inside.contains(a)))
                })
                .collect();
            inside = keep.into_iter().collect();
            if inside.len() == before {
                return inside;
            }
        }
    }
}

/// M0, the register-index base `v_movrels_b32` and `v_movreld_b32` add.
const M0: u8 = 124;

/// The results of the `v_readfirstlane_b32` reads of a wave64 program that
/// open a register-index waterfall: a loop of one block that runs a lane
/// index's `v_movrels_b32` or `v_movreld_b32` once for each value the index
/// takes among the lanes left:
///
/// ```text
/// loop: v_readfirstlane_b32 s, v        ; an index one lane left holds
///       v_cmp_eq_u32 c, s, v            ; the lanes holding it (VCC or a pair)
///       s_and_saveexec_b64 m, c         ; run just those
///       s_mov_b32 m0, s
///       v_movrels_b32 / v_movreld_b32 … ; register moves by m0
///       s_xor_b64 exec, exec, m         ; drop them
///       s_cbranch_execnz loop
/// ```
///
/// Each host half makes such a read by itself, exactly: the half's loop
/// visits each of its lanes once, with `m0` that lane's own index, and the
/// body only moves and computes that lane's registers (vector ALU
/// operations that write no scalar register and read no other lane), so
/// every lane ends with the console's registers whichever lanes share its
/// iteration. The read's result, `m0`, the compare and the saved EXEC are
/// seen nowhere outside the loop, so the order and number of iterations,
/// which differ between the console and the halves, are never seen.
pub(super) fn index_waterfalls(x: &Parts) -> HashSet<Value> {
    let p = x.p;
    let mut out = HashSet::new();
    if !x.native.wave64 {
        return out;
    }
    let mut uses: HashMap<Value, Vec<usize>> = HashMap::new();
    let mut phi_read: HashSet<Value> = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            phi_read.extend(phi.args.iter().copied());
        }
        for inst in &block.insts {
            for &(_, v) in &inst.reads {
                uses.entry(v).or_default().push(b);
            }
        }
    }
    // Read only by instructions of block `b`, and by no phi.
    let only_in = |v: Value, b: usize| {
        !phi_read.contains(&v) && uses.get(&v).is_none_or(|u| u.iter().all(|&ub| ub == b))
    };
    for (b, block) in p.blocks.iter().enumerate() {
        let insts = &block.insts;
        let crate::ir::Exit::Branch { taken, .. } = block.exit else {
            continue;
        };
        if taken != b || insts.len() < 6 || insts[insts.len() - 1].name() != "s_cbranch_execnz" {
            continue;
        }
        let last = insts.len() - 1;
        let (read, cmp, save, drop) = (&insts[0], &insts[1], &insts[2], &insts[last - 1]);
        if read.name() != "v_readfirstlane_b32" {
            continue;
        }
        let (Some(&(_, s)), Some(v)) = (
            read.writes.first(),
            read.reads
                .iter()
                .find(|(r, _)| matches!(r, Reg::V(_)))
                .map(|r| r.1),
        ) else {
            continue;
        };
        // The lanes whose index is the one read, into a lane mask (VCC or an
        // SGPR pair); EXEC narrowed to them, the old saved; and the old less
        // them back in EXEC.
        let compares = cmp.name() == "v_cmp_eq_u32"
            && cmp.reads.iter().any(|&(_, r)| r == s)
            && cmp.reads.iter().any(|&(_, r)| r == v)
            && !cmp.writes.is_empty()
            && cmp
                .writes
                .iter()
                .all(|w| matches!(w.0, Reg::S(c) if c <= VCC + 1));
        let saved: Vec<Value> = save
            .writes
            .iter()
            .filter(|w| matches!(w.0, Reg::S(c) if c < VCC))
            .map(|w| w.1)
            .collect();
        let saves = save.name() == "s_and_saveexec_b64"
            && cmp
                .writes
                .iter()
                .all(|&(_, w)| save.reads.iter().any(|&(_, r)| r == w));
        let drops = drop.name() == "s_xor_b64"
            && drop.writes.iter().any(|w| w.0 == Reg::S(EXEC))
            && saved.len() == 2
            && saved
                .iter()
                .all(|&m| drop.reads.iter().any(|&(_, r)| r == m));
        if !(compares && saves && drops) {
            continue;
        }
        // The body: `s_mov_b32 m0, s`, and vector operations on each lane's
        // own registers.
        let mut m0s = Vec::new();
        let body_ok = insts[3..last - 1].iter().all(|i| {
            let name = i.name();
            if name == "s_mov_b32"
                && i.writes.iter().all(|w| w.0 == Reg::S(M0))
                && i.reads.iter().all(|&(_, r)| r == s)
            {
                m0s.extend(i.writes.iter().map(|w| w.1));
                return true;
            }
            if matches!(name, "s_nop" | "s_waitcnt") {
                return true;
            }
            let Fields::Valu(f) = &i.fields else {
                return false;
            };
            f.dpp.is_none()
                && f.sdwa.is_none()
                && i.writes.iter().all(|w| matches!(w.0, Reg::V(_)))
                && !["lane", "mbcnt", "permlane", "interp", "cmp"]
                    .iter()
                    .any(|n| name.contains(n))
        });
        let seen_inside = only_in(s, b)
            && m0s.iter().all(|&m| only_in(m, b))
            && cmp.writes.iter().all(|w| only_in(w.1, b))
            && saved.iter().all(|&m| only_in(m, b));
        if body_ok && !m0s.is_empty() && seen_inside {
            out.insert(s);
        }
    }
    out
}
