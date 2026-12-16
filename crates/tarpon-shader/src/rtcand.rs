//! The candidate loop: replacing GPURT's traversal by Metal ray-query candidates while the title's OWN leaf code
//! (alpha tests, instance flags, culling, hit bookkeeping, wave-cooperative stack) keeps running unchanged on the
//! exact BVH that `rt_gpubuild` wrote into title memory. Interface for the families that lower onto it (shadows:
//! `rtlower` refuses the region today with "an output that is neither ..."; reflections `rtrefl`, GI).
//!
//! # Idea: a virtual tree per candidate
//! The title's walk asks `image_bvh_intersect_ray` for one node at a time and decodes the answer. For one Metal
//! candidate `(instance, geometry, primitive)` the walk can be fed a tree that holds only the path to that triangle:
//!
//! ```text
//!   TLAS root --box result [inst_ptr]--> instance node (real bytes) --BLAS root--box result [leaf_ptr]--> leaf
//!   leaf --triangle result (t, den, u, v)--> title's leaf code (opacity, alpha, culling, hit record)
//! ```
//! Nothing else of the walk changes: its masks, LDS stack, instance entry, alpha test and hit bookkeeping run as
//! compiled, so alpha handling, ray masks and instance flags are the title's. A region (the walk's loop) becomes
//!
//! ```text
//!   E: ...walk init (unchanged)...; rt_q_begin
//!   Hd (phis: hit state + every join register): rt_q_next; s_cbranch_scc0 -> J      (no lane has a candidate)
//!   [walk body, b110.., unchanged except its sites are rt_q_node and its exits go back to Hd]
//!   after the body, where the hit state changed: rt_q_commit
//!   J: the region's original join
//! ```
//! The loop is wave-wide (the branch tests the ANY of the lanes' candidates, written to SCC), so wave-cooperative
//! walk code never sees a lane leave early; lanes without a candidate in a round are simply not in the walk's mask.
//!
//! # Pseudo-instructions
//! Pseudo-instructions are ordinary [`crate::ir::Inst`]s whose machine instruction is renamed
//! (`rtlower::query_name` style: static names, parameters after colons). Registers the pseudo-instructions use but
//! the program never names are the HIDDEN registers below (`V(250..=255)`, one per lane, one new SSA value per
//! round). Values flow between the pseudo-instructions only through them.
//!
//! * [`BEGIN`] (`rt_q_begin`): reads the ray (extent, origin xyz, direction xyz, in the order of an
//!   `image_bvh_intersect_ray` address list after the node dwords), writes `HANDLE`. Allocates the DXIL ray query
//!   (flags `FORCE_NON_OPAQUE` so every triangle is a candidate; the title decides opacity), traces it against the
//!   top level bound at `TLAS_VIEW`, tmin 0. Guard: the lane's EXEC (lanes outside never get candidates).
//! * [`NEXT`] (`rt_q_next`): reads `HANDLE`, the round-seed mask (S reg named after the colon), writes `CAND_INST`,
//!   `CAND_LEAF`, `CAND_T`, `CAND_UV` (u in the low half-pair `CAND_U`, v in `CAND_V`), `CAND_DEN`, the lane
//!   mask of lanes holding a candidate (to the S registers the walk reads as its lane masks, named after the
//!   colon: `rt_q_next:<s_mask>:<s_mask2>`), and SCC = any lane holds one. Pointers are from [`crate::rtrefl`]'s
//!   mapping: `CAND_INST` = instance pointer relative to the TLAS base (type 6), `CAND_LEAF` = leaf pointer
//!   relative to the BLAS base (type 0, or 1 for the second triangle of a pair node).
//! * [`NODE`] (`rt_q_node:<top|bottom>`): replaces an `image_bvh_intersect_ray`/`image_bvh64_intersect_ray` site;
//!   same reads as the instruction plus the `CAND_*` registers; writes its four result dwords as the hardware would:
//!   a box node (type 4/5): `[child, -1, -1, -1]` with `child` = `CAND_INST` for `top`, `CAND_LEAF` for `bottom`; a
//!   triangle node (type 0..3): `[t*den, den, u*den, v*den]` as f32 bits with `den` = +1.0 for a front face (the
//!   walk's cull test multiplies its sign), -1.0 for a back face. Node types 6 and 7 return `[-1; 4]`.
//! * [`COMMIT`] (`rt_q_commit`): reads `HANDLE`, the hit extent before and after the leaf code; when the extent
//!   shrank (the title accepted the candidate) calls `CommitNonOpaqueTriangleHit`, which also shrinks Metal's tmax
//!   so later candidates are only closer ones.
//! * [`COMMITTED`] (`rt_q_committed`): after the loop, for consumers that want Metal's own answer instead of the
//!   title's hit record: writes `CAND_*`-shaped fields of the committed hit (t, instance pointer, leaf pointer,
//!   u, v, front face) and the hit flag. Used by families without a title leaf code (reflections, GI).
//!
//! # Describing a region
//! [`describe`] turns an `rtlower::TraceRegion` into a [`CandidateRegion`]: where the loop is, which registers are
//! hit state (carried across rounds) and which are re-seeded each round. [`lower_candidates`] applies it.

use crate::ir::{Block, Exit, Inst, Phi, Program, Reg, Value};
use crate::rtlower::{Refusal, TraceRegion};

/// Hidden per-lane registers (above any register a program uses; one new SSA value per round).
pub const HANDLE: Reg = Reg::V(250);
pub const CAND_INST: Reg = Reg::V(251);
pub const CAND_LEAF: Reg = Reg::V(252);
pub const CAND_T: Reg = Reg::V(253);
pub const CAND_U: Reg = Reg::V(254);
pub const CAND_V: Reg = Reg::V(255);
/// Front-face sign as f32 bits (+1.0 front, -1.0 back); an SGPR-free 7th field kept in the scratch pair below.
pub const CAND_DEN: Reg = Reg::V(249);

/// Pseudo-instruction names ([`NODE`] and [`NEXT`] carry parameters after colons).
pub const BEGIN: &str = "rt_q_begin";
/// [`BEGIN`] of an alpha-exact translation (`TARPON_RT_ALPHA`, [`lower_candidates_alpha`]): the query is allocated with
/// `FORCE_NON_OPAQUE` (D3D12 `RAY_FLAG_FORCE_NON_OPAQUE`, 0x2), so every triangle is a candidate whatever the Metal
/// structure says about its geometry or instance, and the title's own leaf code decides.
pub const BEGIN_ALPHA: &str = "rt_q_begin:alpha";
pub const NEXT: &str = "rt_q_next";
pub const NODE: &str = "rt_q_node";
pub const COMMIT: &str = "rt_q_commit";
pub const COMMITTED: &str = "rt_q_committed";
pub const NODE_TOP: &str = "rt_q_node:top";
pub const NODE_BOTTOM: &str = "rt_q_node:bottom";
/// A single site for both levels (the 64-bit form): the level is decided at run time from the walk's current base.
pub const NODE_DYN: &str = "rt_q_node:dyn";
/// Extra reads of [`NODE_DYN`]: the walk's current structure base (`va >> 8`, low 32 bits) and the top level's.
pub const NODE_BASE: Reg = Reg::V(247);
pub const NODE_KEY: Reg = Reg::V(248);

/// Whether `name` is one of the candidate-loop pseudo-instructions.
pub fn is_candidate_op(name: &str) -> bool {
    [BEGIN, NEXT, NODE, COMMIT, COMMITTED]
        .iter()
        .any(|p| name.starts_with(p))
}

/// Which level of the walk a [`NODE`] site stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Top,
    Bottom,
}

/// A walk region as the candidate loop sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateRegion {
    /// The walk's loop header (the first block of the body) and its entry block.
    pub header: usize,
    pub entry: usize,
    /// Blocks inside the loop with an edge leaving it (`leave`), and the blocks outside those edges lead to (`exits`).
    /// With trivial exit blocks (empty or branches only) `exits` are those blocks and they jump to `join`; for a
    /// `direct` region the exit block is the join itself (it holds code and has one predecessor).
    pub leave: Vec<usize>,
    pub exits: Vec<usize>,
    pub join: usize,
    pub direct: bool,
    /// Intersection sites: the first in code order (the top-level one when there are two) and the second, if any.
    /// A single site serves both levels and decides at run time (`rt_q_node:dyn`).
    pub top: usize,
    pub bottom: Option<usize>,
    /// Registers the walk carries from round to round (the title's hit record and extent).
    pub hit_state: Vec<Reg>,
    /// Registers the walk starts every round with (root pointer, stack pointer, lane masks): re-seeded.
    pub per_round: Vec<Reg>,
}

/// Fresh SSA values: the next unused number.
fn next_value(p: &Program) -> u32 {
    let mut m = 0u32;
    for b in &p.blocks {
        for ph in &b.phis {
            m = m
                .max(ph.value.0)
                .max(ph.args.iter().map(|a| a.0).max().unwrap_or(0));
        }
        for i in &b.insts {
            for (_, v) in i.reads.iter().chain(i.writes.iter()) {
                m = m.max(v.0);
            }
        }
    }
    m + 1
}

fn is_trivial(p: &Program, b: usize) -> bool {
    p.blocks[b].insts.is_empty() || p.blocks[b].insts.iter().all(|i| i.name() == "s_branch")
}

/// The registers `block`'s instructions set to zero (`v_mov_b32 vD, 0` or from such a register).
fn zeroed_in(p: &Program, block: usize) -> Vec<Reg> {
    let mut zero: Vec<u8> = Vec::new();
    for i in &p.blocks[block].insts {
        let t = i.machine.text(p.wave64);
        let Some(rest) = t.strip_prefix("v_mov_b32 v") else {
            continue;
        };
        let Some((d, src)) = rest.split_once(", ") else {
            continue;
        };
        let Ok(d) = d.parse::<u8>() else { continue };
        let is_zero = src == "0"
            || src
                .strip_prefix('v')
                .and_then(|x| x.parse::<u8>().ok())
                .is_some_and(|x| zero.contains(&x));
        if is_zero && !zero.contains(&d) {
            zero.push(d);
        }
    }
    zero.into_iter().map(Reg::V).collect()
}

/// Describes `r` of `p` for the candidate loop, or says why it does not fit.
pub fn describe(p: &Program, r: &TraceRegion) -> Result<CandidateRegion, Refusal> {
    let entry = r.entry;
    if p.blocks[entry].exit != Exit::Jump(r.header) {
        return Err("candidate loop: the entry does not jump to the header");
    }
    if !r.exits.iter().all(|e| is_trivial(p, e.1)) {
        return Err("candidate loop: an exit block with code (split the edges first)");
    }
    let mut joins = Vec::new();
    for &(_, to) in &r.exits {
        let Exit::Jump(j) = p.blocks[to].exit else {
            return Err("candidate loop: an exit that does not jump");
        };
        joins.push(j);
    }
    let leave: Vec<usize> = r
        .exits
        .iter()
        .map(|&(_, to)| p.blocks[to].preds.first().copied().unwrap_or(0))
        .collect();
    let exits: Vec<usize> = r.exits.iter().map(|e| e.1).collect();
    let join = *joins.first().ok_or("candidate loop: no exit")?;
    let direct = false;
    let mut sites = r.sites.clone();
    sites.sort_unstable();
    let (top, bottom) = match sites[..] {
        [a] => (a, None),
        [a, b] => (a, Some(b)),
        _ => return Err("candidate loop: a walk without one or two intersection sites"),
    };
    // Hit state: what the walk zeroes on entry and carries, and what the code after it reads; everything else
    // the walk starts every round with.
    let header = &p.blocks[r.header];
    let carried: Vec<Reg> = header.phis.iter().map(|ph| ph.reg).collect();
    let mut hit_state: Vec<Reg> = zeroed_in(p, entry)
        .into_iter()
        .filter(|x| carried.contains(x))
        .collect();
    let mut needed: Vec<Reg> = Vec::new();
    for &j in &joins {
        for x in r.needed_outputs(p, j) {
            if !needed.contains(&x) {
                needed.push(x);
            }
        }
    }
    for x in needed {
        if !matches!(x, Reg::S(_)) && !hit_state.contains(&x) {
            hit_state.push(x);
        }
    }
    // The ray's extent register is hit state too.
    let site = p.blocks[top]
        .insts
        .iter()
        .find(|i| i.name().starts_with("image_bvh"))
        .ok_or("candidate loop: no site")?;
    let crate::gfx10::Fields::Image { addr, .. } = &site.fields else {
        return Err("candidate loop: a site without its address");
    };
    let mut regs = Vec::new();
    for a in addr {
        if let crate::gfx10::Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    let extent = regs
        .len()
        .checked_sub(10)
        .and_then(|k| regs.get(k))
        .copied()
        .map(Reg::V)
        .ok_or("candidate loop: no extent register")?;
    if !hit_state.contains(&extent) {
        hit_state.push(extent);
    }
    hit_state.retain(|x| carried.contains(x));
    let per_round: Vec<Reg> = carried
        .iter()
        .copied()
        .filter(|x| !hit_state.contains(x))
        .collect();
    Ok(CandidateRegion {
        header: r.header,
        entry,
        leave,
        exits,
        join,
        direct,
        top,
        bottom,
        hit_state,
        per_round,
    })
}

/// [`lower_candidates`], with every [`BEGIN`] named [`BEGIN_ALPHA`] (the alpha-exact form: `TARPON_RT_ALPHA`).
pub fn lower_candidates_alpha(p: &Program) -> Result<Program, Refusal> {
    let mut out = lower_candidates(p)?;
    for b in &mut out.blocks {
        for i in &mut b.insts {
            if i.name() == BEGIN {
                i.machine = i.machine.clone().renamed(BEGIN_ALPHA);
            }
        }
    }
    Ok(out)
}

/// Rewrites every traversal region of `p` into a candidate loop (module documentation); refused when one does not
/// fit. Regions are handled one after the other; a region lowered stops being a traversal region (its sites are
/// [`NODE`] instructions).
pub fn lower_candidates(p: &Program) -> Result<Program, Refusal> {
    let mut out = p.clone();
    let mut done = 0;
    loop {
        if std::env::var("TARPON_RT_REGION_LIMIT")
            .is_ok_and(|v| v.parse::<usize>().is_ok_and(|n| done >= n))
        {
            return Ok(out);
        }
        let Some(r) = crate::rtlower::trace_regions(&out).into_iter().next() else {
            return if done > 0 {
                Ok(out)
            } else {
                Err("no traversal region")
            };
        };
        // Every way out of the loop leads through a block of its own (empty), so that a round can end there.
        let attempt = |r: TraceRegion| -> Result<Program, Refusal> {
            let (split, r) = split_exits(&out, r)?;
            let c = describe(&split, &r)?;
            lower_region(&split, &r, &c)
        };
        out = match attempt(r.clone()) {
            Ok(q) => q,
            // A walk inside a loop of the program's own (rays one after the other): the walk's loop is the region.
            Err(first) => match inner_region(&out, &r) {
                Some(inner) => attempt(inner).map_err(|_| first)?,
                None => return Err(first),
            },
        };
        done += 1;
    }
}

/// The innermost loop of `r` that holds all its sites, as a region of its own (`None`: the region is that loop already).
fn inner_region(p: &Program, r: &TraceRegion) -> Option<TraceRegion> {
    let n = p.blocks.len();
    // Dominator sets, as `immediate_dominators` computes them.
    let all: std::collections::HashSet<usize> = (0..n).collect();
    let mut dom: Vec<std::collections::HashSet<usize>> = (0..n)
        .map(|b| {
            if b == 0 {
                std::collections::HashSet::from([0])
            } else {
                all.clone()
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let mut it = p.blocks[b].preds.iter();
            let Some(&first) = it.next() else { continue };
            let mut d = dom[first].clone();
            for &q in it {
                d = d.intersection(&dom[q]).copied().collect();
            }
            d.insert(b);
            if d != dom[b] {
                dom[b] = d;
                changed = true;
            }
        }
    }
    // Natural loops by header.
    let mut loops: std::collections::BTreeMap<usize, std::collections::BTreeSet<usize>> =
        Default::default();
    for (a, b) in p.blocks.iter().enumerate() {
        for h in b.exit.successors() {
            if dom[a].contains(&h) {
                let body = loops
                    .entry(h)
                    .or_insert_with(|| std::collections::BTreeSet::from([h]));
                let mut stack = vec![a];
                while let Some(x) = stack.pop() {
                    if body.insert(x) {
                        stack.extend(p.blocks[x].preds.iter().copied());
                    }
                }
            }
        }
    }
    let (header, body) = loops
        .into_iter()
        .filter(|(h, body)| {
            *h != r.header && r.blocks.contains(h) && r.sites.iter().all(|s| body.contains(s))
        })
        .min_by_key(|(_, body)| body.len())?;
    let outside: Vec<usize> = p.blocks[header]
        .preds
        .iter()
        .copied()
        .filter(|x| !body.contains(x))
        .collect();
    let [entry] = outside[..] else { return None };
    let exits: Vec<(usize, usize)> = body
        .iter()
        .flat_map(|&b| {
            p.blocks[b]
                .exit
                .successors()
                .into_iter()
                .filter(|s| !body.contains(s))
                .map(move |s| (b, s))
        })
        .collect();
    let sites: Vec<usize> = r
        .sites
        .iter()
        .copied()
        .filter(|s| body.contains(s))
        .collect();
    Some(TraceRegion {
        header,
        blocks: body,
        entry,
        exits,
        sites,
        live_in: Vec::new(),
        live_out: Vec::new(),
    })
}

/// `p` with an empty block on every exit edge of `r` that leads to a block with code (or a loop block): the
/// edge `from -> to` becomes `from -> t -> to`. The region is found again in the result.
fn split_exits(p: &Program, r: TraceRegion) -> Result<(Program, TraceRegion), Refusal> {
    let mut out = p.clone();
    let mut header = r.header;
    let mut region = r;
    loop {
        let Some(&(from, to)) = region.exits.iter().find(|e| !is_trivial(&out, e.1)) else {
            return Ok((out, region));
        };
        let t = out.blocks.len();
        out.blocks.push(Block {
            offset: out.blocks[to].offset,
            preds: vec![from],
            phis: Vec::new(),
            insts: Vec::new(),
            exit: Exit::Jump(to),
        });
        let fix = |x: usize| if x == to { t } else { x };
        out.blocks[from].exit = match out.blocks[from].exit {
            Exit::Jump(x) => Exit::Jump(fix(x)),
            Exit::Branch { taken, not_taken } => Exit::Branch {
                taken: fix(taken),
                not_taken: fix(not_taken),
            },
            e => e,
        };
        for q in &mut out.blocks[to].preds {
            if *q == from {
                *q = t;
            }
        }
        out = insert_before(out, t, to);
        if to <= header {
            header += 1;
        }
        region = crate::rtlower::trace_regions(&out)
            .into_iter()
            .find(|x| x.header == header)
            .ok_or("candidate loop: the region vanished while its exits were split")?;
    }
}

fn pseudo(
    site: &Inst,
    name: &'static str,
    reads: Vec<(Reg, Value)>,
    writes: Vec<(Reg, Value)>,
) -> Inst {
    Inst {
        machine: site.machine.clone().renamed(name),
        fields: site.fields.clone(),
        reads,
        writes,
    }
}

/// `s_cbranch_scc0`/`scc1` reading `scc`.
fn scc_branch(zero: bool, scc: Value, wave64: bool) -> Result<Inst, Refusal> {
    let word: u32 = if zero { 0xBF84_0000 } else { 0xBF85_0000 };
    let bytes: Vec<u8> = [word, 0xBF81_0000]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    let m = crate::gfx10::decode(&bytes)
        .map_err(|_| "candidate loop: cannot decode the branch")?
        .into_iter()
        .next()
        .ok_or("candidate loop: no branch")?;
    let fields = m.fields(wave64);
    Ok(Inst {
        machine: m,
        fields,
        reads: vec![(Reg::Scc, scc)],
        writes: vec![],
    })
}

/// Immediate dominators of every block (`None` for the entry and unreachable blocks).
fn immediate_dominators(p: &Program) -> Vec<Option<usize>> {
    let n = p.blocks.len();
    let all: std::collections::HashSet<usize> = (0..n).collect();
    let mut dom: Vec<std::collections::HashSet<usize>> = (0..n)
        .map(|b| {
            if b == 0 {
                std::collections::HashSet::from([0])
            } else {
                all.clone()
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in 1..n {
            let mut it = p.blocks[b].preds.iter();
            let Some(&first) = it.next() else { continue };
            let mut d = dom[first].clone();
            for &q in it {
                d = d.intersection(&dom[q]).copied().collect();
            }
            d.insert(b);
            if d != dom[b] {
                dom[b] = d;
                changed = true;
            }
        }
    }
    (0..n)
        .map(|b| {
            dom[b]
                .iter()
                .copied()
                .filter(|&d| d != b)
                .max_by_key(|&d| dom[d].len())
        })
        .collect()
}

/// The value register `reg` holds at the end of `block`: the last write in the block, a phi of it, else its
/// immediate dominator's.
fn value_at_end(p: &Program, idom: &[Option<usize>], block: usize, reg: Reg) -> Option<Value> {
    let mut b = block;
    loop {
        let blk = &p.blocks[b];
        for i in blk.insts.iter().rev() {
            if let Some(w) = i.writes.iter().find(|w| w.0 == reg) {
                return Some(w.1);
            }
        }
        if let Some(ph) = blk.phis.iter().find(|ph| ph.reg == reg) {
            return Some(ph.value);
        }
        b = idom[b]?;
    }
}

fn lower_region(p: &Program, r: &TraceRegion, c: &CandidateRegion) -> Result<Program, Refusal> {
    let mut out = p.clone();
    let mut next = next_value(p);
    let mut fresh = || {
        let v = Value(next);
        next += 1;
        v
    };
    let idom = immediate_dominators(p);
    let header = p.blocks[c.header].clone();
    let at_in = |blk: &Block, pred: usize| blk.preds.iter().position(|q| *q == pred);
    let entry_at = at_in(&header, c.entry).ok_or("candidate loop: no entry edge")?;

    // ---- the sites
    let find_site = |block: usize| -> Result<Inst, Refusal> {
        p.blocks[block]
            .insts
            .iter()
            .find(|i| i.name().starts_with("image_bvh"))
            .cloned()
            .ok_or("candidate loop: a site vanished")
    };
    let site_top = find_site(c.top)?;
    let site_bottom = c.bottom.map(find_site).transpose()?;
    let wide = site_top.name() == "image_bvh64_intersect_ray";
    if site_bottom.is_none() && !wide {
        return Err("candidate loop: a single site of the 32-bit form");
    }

    // ---- the ray, as the walk was entered with it
    let entry_of: std::collections::HashMap<Value, Value> = header
        .phis
        .iter()
        .map(|ph| (ph.value, ph.args[entry_at]))
        .collect();
    let crate::gfx10::Fields::Image { addr, .. } = &site_top.fields else {
        return Err("candidate loop: a site without its address");
    };
    let mut regs = Vec::new();
    for a in addr {
        if let crate::gfx10::Operand::Vector { reg, dwords } = *a {
            regs.extend((0..dwords).map(|k| reg + k));
        }
    }
    let first_ray = regs
        .len()
        .checked_sub(10)
        .ok_or("candidate loop: a site without a ray")?;
    let region_defined: std::collections::HashMap<Value, Reg> = {
        let mut m = std::collections::HashMap::new();
        for &b in &r.blocks {
            for ph in &p.blocks[b].phis {
                m.insert(ph.value, ph.reg);
            }
            for i in &p.blocks[b].insts {
                for w in &i.writes {
                    m.insert(w.1, w.0);
                }
            }
        }
        m
    };
    let mut ray: Vec<(Reg, Value)> = Vec::new();
    for &(reg, v) in &site_top.reads {
        let Reg::V(n) = reg else { continue };
        if !regs[first_ray..].contains(&n) {
            continue;
        }
        let mut v = entry_of.get(&v).copied().unwrap_or(v);
        // A ray register the walk selects just before the site (`v_cndmask_b32 v, v, restore, cond`: its restore
        // of the world ray when it leaves an instance): on the first step, its value as the region was entered.
        for _ in 0..3 {
            if !region_defined.contains_key(&v) {
                break;
            }
            let def = r.blocks.iter().find_map(|&b| {
                p.blocks[b]
                    .insts
                    .iter()
                    .find(|i| i.writes.iter().any(|w| w.1 == v))
            });
            let Some(def) = def else { break };
            let text = def.machine.text(p.wave64);
            if text.starts_with("v_mov_b32 ")
                && let Some(src) = def
                    .reads
                    .iter()
                    .find(|q| !matches!(q.0, Reg::S(126) | Reg::S(127)))
            {
                // A copy of a scalar or another register: what it copies.
                v = entry_of.get(&src.1).copied().unwrap_or(src.1);
                continue;
            }
            if !text.starts_with("v_cndmask_b32 ") {
                break;
            }
            match def.reads.iter().find(|q| q.0 == reg) {
                Some(q) => v = entry_of.get(&q.1).copied().unwrap_or(q.1),
                None => break,
            }
        }
        if region_defined.contains_key(&v) {
            // The inverse direction a walk makes itself is not needed; anything else must come from outside.
            if regs[first_ray + 7..].contains(&n) {
                continue;
            }
            if std::env::var_os("TARPON_RT_DEBUG").is_some() {
                let def = r.blocks.iter().find_map(|&b| {
                    p.blocks[b]
                        .insts
                        .iter()
                        .find(|i| i.writes.iter().any(|w| w.1 == v))
                        .map(|i| (b, i.machine.text(p.wave64)))
                        .or_else(|| {
                            p.blocks[b].phis.iter().find(|ph| ph.value == v).map(|ph| {
                                (
                                    b,
                                    format!(
                                        "phi {:?} args {:?} preds {:?}",
                                        ph.reg, ph.args, p.blocks[b].preds
                                    ),
                                )
                            })
                        })
                });
                eprintln!(
                    "ray operand {reg:?} = {v:?} made in the walk: {def:?}; entry_of {:?}",
                    entry_of.get(&v)
                );
            }
            return Err("candidate loop: a ray operand made inside the walk");
        }
        ray.push((reg, v));
    }
    let extent_reg = Reg::V(regs[first_ray]);
    let key = crate::rtlower::tlas_key_read(p, r);
    if let Some((reg, value)) = key
        && !ray.iter().any(|x| x.0 == reg)
    {
        ray.push((reg, value));
    }

    // ---- hidden values
    let handle = fresh();
    let quad =
        |fresh: &mut dyn FnMut() -> Value| [fresh(), fresh(), fresh(), fresh(), fresh(), fresh()];
    let c1 = quad(&mut fresh); // the first round's candidate
    let scc0 = fresh();
    // The candidate the walk runs on, merged at its header.
    let hv = quad(&mut fresh);
    let (h_inst, h_leaf, h_t, h_u, h_v, h_den) = (hv[0], hv[1], hv[2], hv[3], hv[4], hv[5]);
    let hidden = [CAND_INST, CAND_LEAF, CAND_T, CAND_U, CAND_V, CAND_DEN];
    if !c.hit_state.contains(&extent_reg) {
        return Err("candidate loop: the extent is not hit state");
    }

    // ---- where the walk ends a round: each exit asks for the next candidate (the loop's way out is unchanged)
    let _at_exit = |k: usize| if c.direct { c.leave[k] } else { c.exits[k] };
    let join_k = |k: usize| -> usize {
        match p.blocks[c.exits[k]].exit {
            Exit::Jump(j) => j,
            _ => c.join,
        }
    };
    let exit_value = |reg: Reg, k: usize| -> Result<Value, Refusal> {
        let join = &p.blocks[join_k(k)];
        if let Some(ph) = join.phis.iter().find(|ph| ph.reg == reg) {
            return Ok(ph.args[at_in(join, c.exits[k]).ok_or("candidate loop: join pred")?]);
        }
        value_at_end(p, &idom, c.leave[k], reg).ok_or("candidate loop: a value at the exit")
    };
    let n_exits = c.exits.len();
    let mut round_end: Vec<(usize, [Value; 6])> = Vec::new(); // (block asking, its candidate)
    let mut x_block = None;
    let ask_block: Vec<usize> = if c.direct {
        // The loop block leaves for the join and more: its way out goes through a new block.
        let x = out.blocks.len();
        out.blocks.push(Block {
            offset: p.blocks[c.leave[0]].offset,
            preds: c.leave.clone(),
            phis: Vec::new(),
            insts: Vec::new(),
            exit: Exit::Jump(c.join),
        });
        x_block = Some(x);
        vec![x; n_exits]
    } else {
        c.exits.clone()
    };
    #[allow(clippy::needless_range_loop)]
    for k in 0..n_exits {
        let blk = ask_block[k];
        let cand_k = quad(&mut fresh);
        let scc = fresh();
        let commit = pseudo(
            &site_top,
            COMMIT,
            vec![
                (HANDLE, handle),
                (extent_reg, exit_value(extent_reg, k)?),
                (CAND_T, h_t),
            ],
            vec![],
        );
        let mut writes: Vec<(Reg, Value)> =
            hidden.iter().copied().zip(cand_k.iter().copied()).collect();
        writes.push((Reg::Scc, scc));
        let mut next_reads = vec![(HANDLE, handle)];
        next_reads.extend(key.map(|(_, v)| (NODE_KEY, v)));
        let next = pseudo(&site_top, NEXT, next_reads, writes);
        let branch = scc_branch(true, scc, p.wave64)?;
        let target = out.blocks.get_mut(blk).unwrap();
        target.insts = vec![commit, next, branch];
        target.exit = Exit::Branch {
            taken: join_k(k),
            not_taken: c.header,
        };
        round_end.push((blk, cand_k));
    }

    // ---- the entry begins the query and asks for the first candidate; the walk runs at least one round
    let begin = pseudo(&site_top, BEGIN, ray, vec![(HANDLE, handle)]);
    let mut writes: Vec<(Reg, Value)> = hidden.iter().copied().zip(c1.iter().copied()).collect();
    writes.push((Reg::Scc, scc0));
    let mut first_reads = vec![(HANDLE, handle)];
    first_reads.extend(key.map(|(_, v)| (NODE_KEY, v)));
    let first = pseudo(&site_top, NEXT, first_reads, writes);
    out.blocks[c.entry].insts.push(begin);
    out.blocks[c.entry].insts.push(first);

    // ---- the walk's header: ways in from the rounds' ends, the candidate merged, hit state carried over
    {
        let h = &mut out.blocks[c.header];
        let first_back = h.preds.len();
        let ends: Vec<usize> = if c.direct {
            vec![x_block.unwrap()]
        } else {
            c.exits.clone()
        };
        for (k, &e) in ends.iter().enumerate() {
            h.preds.push(e);
            for ph in &mut h.phis {
                let arg = if c.hit_state.contains(&ph.reg) {
                    exit_value(ph.reg, k)?
                } else {
                    ph.args[entry_at] // the walk starts every round as it started the first
                };
                ph.args.push(arg);
            }
        }
        let n = h.preds.len();
        for (idx, (reg, value)) in [
            (CAND_INST, h_inst),
            (CAND_LEAF, h_leaf),
            (CAND_T, h_t),
            (CAND_U, h_u),
            (CAND_V, h_v),
            (CAND_DEN, h_den),
        ]
        .into_iter()
        .enumerate()
        {
            // The walk's own back edges carry the candidate round after round.
            let mut a = vec![value; n];
            a[entry_at] = c1[idx];
            for (k, _) in ends.iter().enumerate() {
                a[first_back + k] = round_end[k.min(round_end.len() - 1)].1[idx];
            }
            h.phis.push(Phi {
                reg,
                value,
                args: a,
            });
        }
    }
    if c.direct {
        // The loop blocks that left for the join now leave for the round's end.
        let x = x_block.unwrap();
        for &a in &c.leave {
            let fix = |t: usize| if t == c.join { x } else { t };
            out.blocks[a].exit = match out.blocks[a].exit {
                Exit::Jump(t) => Exit::Jump(fix(t)),
                Exit::Branch { taken, not_taken } => Exit::Branch {
                    taken: fix(taken),
                    not_taken: fix(not_taken),
                },
                e => e,
            };
        }
        out.blocks[c.join].preds = vec![x];
    }
    // ---- the sites ask for the candidate's pointers and answer as the hardware would
    let mut cand = vec![
        (CAND_INST, h_inst),
        (CAND_LEAF, h_leaf),
        (CAND_T, h_t),
        (CAND_U, h_u),
        (CAND_V, h_v),
        (CAND_DEN, h_den),
    ];
    let mut sites: Vec<(usize, &'static str, Inst)> = vec![(
        c.top,
        if site_bottom.is_some() {
            NODE_TOP
        } else {
            NODE_DYN
        },
        site_top.clone(),
    )];
    if let (Some(b), Some(s)) = (c.bottom, &site_bottom) {
        sites.push((b, NODE_BOTTOM, s.clone()));
    }
    if site_bottom.is_none() {
        // One site for both levels: it needs the walk's current base and the top level's, to tell them apart.
        let (key_reg, key_value) =
            key.ok_or("candidate loop: a dynamic site without the base register")?;
        let Reg::V(kr) = key_reg else {
            return Err("candidate loop: the base register is not a VGPR");
        };
        let at = out.blocks[c.top]
            .insts
            .iter()
            .position(|i| i.name().starts_with("image_bvh"))
            .ok_or("candidate loop: a site vanished")?;
        let base_now = out.blocks[c.top].insts[..at]
            .iter()
            .rev()
            .flat_map(|i| i.reads.iter())
            .find(|x| x.0 == Reg::V(kr))
            .map(|x| x.1)
            .or_else(|| {
                out.blocks[c.top]
                    .phis
                    .iter()
                    .find(|ph| ph.reg == Reg::V(kr))
                    .map(|ph| ph.value)
            })
            .ok_or("candidate loop: the walk's base value at the site")?;
        cand.push((NODE_BASE, base_now));
        cand.push((NODE_KEY, key_value));
    }
    for (block, name, site) in sites {
        let blk = &mut out.blocks[block];
        let at = blk
            .insts
            .iter()
            .position(|i| i.name().starts_with("image_bvh"))
            .ok_or("candidate loop: a site vanished")?;
        let mut reads = site.reads.clone();
        reads.extend(cand.iter().copied());
        blk.insts[at] = pseudo(&site, name, reads, site.writes.clone());
    }
    let _ = &region_defined;
    // The round's end block (direct joins) sits after the loop's last block, before the join.
    match x_block {
        Some(x) => {
            let after = c.leave.iter().copied().max().unwrap_or(c.header) + 1;
            Ok(insert_before(out, x, after.min(x)))
        }
        None => Ok(sort_preds(out)),
    }
}

/// Predecessors in ascending block order, as `ir::link` makes them (the structuriser pairs them with the edges it
/// finds in that order): phi arguments follow.
fn sort_preds(mut p: Program) -> Program {
    for blk in &mut p.blocks {
        let mut order: Vec<usize> = (0..blk.preds.len()).collect();
        order.sort_by_key(|&k| blk.preds[k]);
        if order.iter().enumerate().any(|(i, &k)| i != k) {
            blk.preds = order.iter().map(|&k| blk.preds[k]).collect();
            for ph in &mut blk.phis {
                ph.args = order.iter().map(|&k| ph.args[k]).collect();
            }
        }
    }
    p
}

/// Moves the last block (`hd`) to position `at`, renumbering every edge (blocks are in code order).
fn insert_before(mut p: Program, hd: usize, at: usize) -> Program {
    let map = |b: usize| -> usize {
        if b == hd {
            at
        } else if b >= at {
            b + 1
        } else {
            b
        }
    };
    let last = p.blocks.pop().expect("the new block");
    p.blocks.insert(at, last);
    for blk in &mut p.blocks {
        blk.preds = blk.preds.iter().map(|&b| map(b)).collect();
        blk.exit = match blk.exit {
            Exit::Jump(t) => Exit::Jump(map(t)),
            Exit::Branch { taken, not_taken } => Exit::Branch {
                taken: map(taken),
                not_taken: map(not_taken),
            },
            e => e,
        };
        // Predecessors in ascending block order, as `ir::link` makes them (the structuriser pairs them with the
        // edges it finds in that order): phi arguments follow.
        let mut order: Vec<usize> = (0..blk.preds.len()).collect();
        order.sort_by_key(|&k| blk.preds[k]);
        if order.iter().enumerate().any(|(i, &k)| i != k) {
            blk.preds = order.iter().map(|&k| blk.preds[k]).collect();
            for ph in &mut blk.phis {
                ph.args = order.iter().map(|&k| ph.args[k]).collect();
            }
        }
    }
    p
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_hidden_registers_are_distinct() {
        let regs = [
            super::HANDLE,
            super::CAND_INST,
            super::CAND_LEAF,
            super::CAND_T,
            super::CAND_U,
            super::CAND_V,
            super::CAND_DEN,
        ];
        for (i, a) in regs.iter().enumerate() {
            for b in &regs[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert!(super::is_candidate_op("rt_q_node:top"));
        assert!(!super::is_candidate_op("image_bvh_intersect_ray"));
    }
}
