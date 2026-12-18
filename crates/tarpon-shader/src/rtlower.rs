//! Replacing GPURT's traversal loops by ray queries (decision for "the best
//! graphics": Metal's hardware ray tracing in place of the emulated
//! `image_bvh_intersect_ray` walk). This module is the analysis half: where
//! a trace's region of an IR program lies, what it reads and what it leaves
//! behind.
//!
//! What the sun-shadow program (`CS_TraceShadowRays_Checkerboard`) does with
//! the result, read from its ISA (offset 0x20b8) and checked by
//! `needed_outputs`: `v11 = ((v17 & 4) == 0) ? 1 : 2` if `v17 != 0`, else 0;
//! `hit = (0xfffe < v24) | (v11 != 0)`; `s1 |= hit`; `v32 = hit ? v15 : -1000.0`;
//! `v27 = s1 ? 0 : 1.0` (the shadow factor). V17 is the hit record the loop
//! sets in its leaf test (`v_cndmask v17, v17, leaf`), V15 the hit distance,
//! V24 the number of loop iterations. So a ray query replaces the region by:
//! `hit ? (v17 = 1, v15 = t) : (v17, v15 unchanged)`, V24 unchanged, EXEC
//! unchanged.

use std::collections::{BTreeSet, HashSet};

use crate::ir::{Program, Value};

/// A traversal region: the outermost loop around the ray-intersection
/// instructions of a program, with how control enters and leaves it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceRegion {
    /// The loop header (the block the loop is entered at).
    pub header: usize,
    /// Every block of the loop.
    pub blocks: BTreeSet<usize>,
    /// The one predecessor of the header outside the loop.
    pub entry: usize,
    /// Edges leaving the loop: (block inside, block outside).
    pub exits: Vec<(usize, usize)>,
    /// Blocks holding `image_bvh*_intersect_ray`.
    pub sites: Vec<usize>,
    /// Values defined before the loop that the loop reads (phi arguments from
    /// the entry included).
    pub live_in: Vec<Value>,
    /// Values defined in the loop that code after it reads (phi arguments
    /// of the blocks it exits to included).
    pub live_out: Vec<Value>,
}

/// Dominator sets (programs are small enough for the plain iterative form).
fn dominators(p: &Program) -> Vec<HashSet<usize>> {
    let n = p.blocks.len();
    let all: HashSet<usize> = (0..n).collect();
    let mut dom: Vec<HashSet<usize>> = (0..n)
        .map(|b| {
            if b == 0 {
                HashSet::from([0])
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
    dom
}

/// The traversal regions of `p`: each loop header whose natural loop (all
/// its back edges merged) holds an `image_bvh*` instruction and is not inside
/// another such loop. A loop without exactly one entry edge is not a region.
pub fn trace_regions(p: &Program) -> Vec<TraceRegion> {
    let dom = dominators(p);
    let mut loops: std::collections::BTreeMap<usize, BTreeSet<usize>> = Default::default();
    for (a, b) in p.blocks.iter().enumerate() {
        for h in b.exit.successors() {
            if dom[a].contains(&h) {
                let body = loops.entry(h).or_insert_with(|| BTreeSet::from([h]));
                let mut stack = vec![a];
                while let Some(x) = stack.pop() {
                    if body.insert(x) {
                        stack.extend(p.blocks[x].preds.iter().copied());
                    }
                }
            }
        }
    }
    let is_site = |b: usize| {
        p.blocks[b]
            .insts
            .iter()
            .any(|i| i.name().starts_with("image_bvh"))
    };
    let with_sites: Vec<(usize, BTreeSet<usize>)> = loops
        .into_iter()
        .filter(|(_, body)| body.iter().any(|&b| is_site(b)))
        .collect();
    let mut out = Vec::new();
    for (header, body) in &with_sites {
        if with_sites
            .iter()
            .any(|(h, b)| h != header && b.contains(header) && b.len() > body.len())
        {
            continue;
        }
        let outside: Vec<usize> = p.blocks[*header]
            .preds
            .iter()
            .copied()
            .filter(|x| !body.contains(x))
            .collect();
        let [entry] = outside[..] else { continue };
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
        let sites: Vec<usize> = body.iter().copied().filter(|&b| is_site(b)).collect();
        let mut defined: HashSet<Value> = HashSet::new();
        for &b in body {
            for ph in &p.blocks[b].phis {
                defined.insert(ph.value);
            }
            for i in &p.blocks[b].insts {
                defined.extend(i.writes.iter().map(|w| w.1));
            }
        }
        let mut live_in: BTreeSet<Value> = BTreeSet::new();
        for &b in body {
            let blk = &p.blocks[b];
            for ph in &blk.phis {
                for (k, a) in ph.args.iter().enumerate() {
                    if !body.contains(&blk.preds[k]) && !defined.contains(a) {
                        live_in.insert(*a);
                    }
                }
            }
            for i in &blk.insts {
                for (_, v) in &i.reads {
                    if !defined.contains(v) {
                        live_in.insert(*v);
                    }
                }
            }
        }
        let mut live_out: BTreeSet<Value> = BTreeSet::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            if body.contains(&b) {
                continue;
            }
            for ph in &blk.phis {
                for a in ph.args.iter() {
                    if defined.contains(a) {
                        live_out.insert(*a);
                    }
                }
            }
            for i in &blk.insts {
                for (_, v) in &i.reads {
                    if defined.contains(v) {
                        live_out.insert(*v);
                    }
                }
            }
        }
        out.push(TraceRegion {
            header: *header,
            blocks: body.clone(),
            entry,
            exits,
            sites,
            live_in: live_in.into_iter().collect(),
            live_out: live_out.into_iter().collect(),
        });
    }
    out
}

impl TraceRegion {
    /// The registers whose value after the region some instruction outside
    /// it really reads: the phis of the block the region exits to, followed
    /// through phis to an instruction that reads the value and does not
    /// merely write the same register again (a write keeps the old value
    /// for the lanes EXEC leaves out: not a use of what the region made).
    /// `join` is the block the exits meet in (their common successor's
    /// successor: the one with the result phis).
    pub fn needed_outputs(&self, p: &Program, join: usize) -> Vec<crate::ir::Reg> {
        let mut out = Vec::new();
        for ph in &p.blocks[join].phis {
            let mut seen: HashSet<u32> = HashSet::new();
            let mut queue = vec![ph.value.0];
            let mut used = false;
            while let Some(v) = queue.pop() {
                if !seen.insert(v) {
                    continue;
                }
                for (bi, b) in p.blocks.iter().enumerate() {
                    if self.blocks.contains(&bi) {
                        continue;
                    }
                    for q in &b.phis {
                        if q.args.iter().any(|a| a.0 == v) {
                            queue.push(q.value.0);
                        }
                    }
                    used |= b.insts.iter().any(|i| {
                        i.reads
                            .iter()
                            .any(|r| r.1.0 == v && !i.writes.iter().any(|w| w.0 == r.0))
                    });
                }
            }
            if used {
                out.push(ph.reg);
            }
        }
        out
    }

    /// [`TraceRegion::needed_outputs`] for a region whose single exit block holds code and is the join
    /// itself (no result phis there): the registers whose values the region defines and the code after it reads,
    /// directly or through phis.
    pub fn needed_direct(&self, p: &Program) -> Vec<crate::ir::Reg> {
        let mut defined: Vec<(u32, crate::ir::Reg)> = Vec::new();
        for &b in &self.blocks {
            for ph in &p.blocks[b].phis {
                defined.push((ph.value.0, ph.reg));
            }
            for i in &p.blocks[b].insts {
                defined.extend(i.writes.iter().map(|w| (w.1.0, w.0)));
            }
        }
        let mut out: Vec<crate::ir::Reg> = Vec::new();
        for (v0, reg) in defined {
            if out.contains(&reg) {
                continue;
            }
            let mut seen: HashSet<u32> = HashSet::new();
            let mut queue = vec![v0];
            let mut used = false;
            while let Some(v) = queue.pop() {
                if !seen.insert(v) {
                    continue;
                }
                for (bi, b) in p.blocks.iter().enumerate() {
                    if self.blocks.contains(&bi) {
                        continue;
                    }
                    for q in &b.phis {
                        if q.args.iter().any(|a| a.0 == v) {
                            queue.push(q.value.0);
                        }
                    }
                    used |= b.insts.iter().any(|i| {
                        i.reads
                            .iter()
                            .any(|r| r.1.0 == v && !i.writes.iter().any(|w| w.0 == r.0))
                    });
                }
            }
            if used {
                out.push(reg);
            }
        }
        out
    }
}

/// The name of the pseudo-instruction that stands for a whole traversal: an
/// any-hit ray query over the ray an `image_bvh64_intersect_ray` of the
/// region carried. It reads the ray (as the `image_bvh*` instruction does:
/// address VGPRs node, extent, origin, direction, inverse direction) and the
/// top-level base address in the descriptor's first SGPR, and writes the
/// hit distance (V15) and the hit record (V17).
pub const QUERY: &str = "image_bvh64_query_any_hit";
/// The same for a closest hit (programs whose use of the hit distance may need the nearest one).
pub const QUERY_CLOSEST: &str = "image_bvh64_query_closest";

/// Whether `name` is one of the pseudo-instructions that stand for a traversal.
pub fn is_query(name: &str) -> bool {
    name.starts_with(QUERY) || name.starts_with(QUERY_CLOSEST)
}

/// The pseudo-instruction's name for a query with this first-hit-or-closest choice and instance mask
/// (the mask the program's own instance test accepts; `0xFF` where it has none). The mask rides in the name
/// after a colon (`image_bvh64_query_any_hit:c0`): names are static, so each variant is made once.
#[allow(clippy::type_complexity)]
pub fn query_name(any_hit: bool, mask: u8, cull: u8) -> &'static str {
    use std::sync::{Mutex, OnceLock};
    static NAMES: OnceLock<Mutex<std::collections::HashMap<(bool, u8, u8), &'static str>>> =
        OnceLock::new();
    let mut names = NAMES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    names.entry((any_hit, mask, cull)).or_insert_with(|| {
        let base = if any_hit { QUERY } else { QUERY_CLOSEST };
        Box::leak(format!("{base}:{mask:02x}:{cull}").into_boxed_str())
    })
}

/// The face culling a pseudo-instruction's name carries: 0 none, 1 back faces, 2 front faces.
pub fn query_cull(name: &str) -> u8 {
    name.rsplit(':')
        .next()
        .and_then(|c| c.parse().ok())
        .unwrap_or(0)
}

/// Whether the pseudo-instruction asks for the first hit only.
pub fn query_any_hit(name: &str) -> bool {
    name.starts_with(QUERY)
}

/// The instance mask a pseudo-instruction's name carries (`0xFF` without one).
pub fn query_mask(name: &str) -> u8 {
    name.split(':')
        .nth(1)
        .and_then(|m| u8::from_str_radix(m, 16).ok())
        .unwrap_or(0xFF)
}

/// What the code after a region takes from it: the registers of the hit record (a leaf pointer: zero is
/// a miss, bit 2 of its low bits picks the non-opaque code) and of the hit distance, and whether the
/// first hit is enough.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Roles {
    pub record: crate::ir::Reg,
    pub distance: crate::ir::Reg,
    pub any_hit: bool,
    /// Registers the code after the region only compares (an iteration count against its cap): the query has
    /// no cap, they leave the region as 0. Only for a region whose exit block holds code ([`Direct`]).
    pub extras: Vec<crate::ir::Reg>,
    /// The instance mask the program's own instance test lets through (`0xFF`: none found).
    pub mask: u8,
    /// Face culling the program's walk applies to every ray: 0 none, 1 back faces, 2 front faces (its cull
    /// multiplier 0, 1, -1).
    pub cull: u8,
}

/// Why a region cannot be replaced.
pub type Refusal = &'static str;

/// `p` with the traversal region `r` replaced by one block holding the
/// pseudo-instruction [`QUERY`], between the region's entry block and the
/// block `join` its exits meet in. The region's results the program uses
/// (V15 the hit distance, V17 the hit record: `needed_outputs`) come from
/// the query; every other register leaves the region as it entered it.
/// Refused when the region's shape or reads are not the ones known.
pub fn replace_region(
    p: &Program,
    r: &TraceRegion,
    join: usize,
    roles: Roles,
) -> Result<Program, Refusal> {
    replace_region_as(p, r, join, roles, false)
}

/// [`replace_region`]; `direct`: the region's one exit leads straight to `join`, a block with code and no
/// result phis (the code after the region reads the region's registers itself). Every use of a value the region
/// defined, after it, then names what the query gives (the hit distance and record, 0 for the compared counts)
/// or what the region was entered with.
pub fn replace_region_as(
    p: &Program,
    r: &TraceRegion,
    join: usize,
    roles: Roles,
    direct: bool,
) -> Result<Program, Refusal> {
    use crate::gfx10::{Fields, Operand};
    use crate::ir::{Block, Exit, Inst, Reg};
    // The first (top-level) site carries the ray.
    let site_block = *r.sites.first().ok_or("no site")?;
    let site = p.blocks[site_block]
        .insts
        .iter()
        .find(|i| i.name().starts_with("image_bvh"))
        .ok_or("no site instruction")?
        .clone();
    if site.name() != "image_bvh_intersect_ray" && site.name() != "image_bvh64_intersect_ray" {
        return Err("a site that is not a BVH intersection");
    }
    // The values the region was entered with, by the header's phi registers.
    let header = &p.blocks[r.header];
    let entry_at = header
        .preds
        .iter()
        .position(|x| *x == r.entry)
        .ok_or("no entry edge")?;
    let entry_of: std::collections::HashMap<Value, Value> = header
        .phis
        .iter()
        .map(|ph| (ph.value, ph.args[entry_at]))
        .collect();
    let by_reg: std::collections::HashMap<crate::ir::Reg, Value> = header
        .phis
        .iter()
        .map(|ph| (ph.reg, ph.args[entry_at]))
        .collect();
    let mut defined: HashSet<Value> = HashSet::new();
    for &b in &r.blocks {
        for ph in &p.blocks[b].phis {
            defined.insert(ph.value);
        }
        for i in &p.blocks[b].insts {
            defined.extend(i.writes.iter().map(|w| w.1));
        }
    }
    // The ray's reads, from where the region was entered. Value a header phi names: its entry value.
    let mut reads = Vec::new();
    for &(reg, v) in &site.reads {
        let v = if let Some(e) = entry_of.get(&v) {
            *e
        } else if defined.contains(&v) {
            // Defined in the region before the site (the node pointer, the descriptor words, the
            // walk's own state): the query does not need them, except the base address.
            match reg {
                // (a walk that makes its descriptor itself has no base to name: the query binds its own structure)
                Reg::S(4) => match by_reg.get(&Reg::S(8)) {
                    Some(v) => *v,
                    None => continue,
                },
                // A ray register the walk selects just before the site (`v_cndmask_b32 v, v, restore, cond`: the
                // walk's restore of the world ray when it leaves an instance): on the first step, the register's
                // value as the region was entered with it.
                Reg::V(_) => {
                    let mut x = v;
                    let mut found = None;
                    for _ in 0..3 {
                        if let Some(e) = entry_of.get(&x) {
                            found = Some(*e);
                            break;
                        }
                        let def = r.blocks.iter().find_map(|&b| {
                            p.blocks[b]
                                .insts
                                .iter()
                                .find(|i| i.writes.iter().any(|w| w.1 == x))
                        });
                        let Some(def) = def else { break };
                        if def.machine.text(p.wave64).starts_with("v_cndmask_b32 ") {
                            match def.reads.iter().find(|q| q.0 == reg) {
                                Some(q) => x = q.1,
                                None => break,
                            }
                        } else {
                            break;
                        }
                    }
                    match found {
                        Some(e) => e,
                        None => continue,
                    }
                }
                _ => continue,
            }
        } else {
            v
        };
        reads.push((reg, v));
    }
    // The walk's base address (`va >> 8`) picks which of the bound top levels the query reads.
    if let Some((reg, v)) = tlas_key(p, r, &site, &entry_of, &defined)
        && !reads.iter().any(|x| x.0 == reg) {
            reads.push((reg, v));
        }
    // The hit distance register is the ray's extent: a miss leaves the extent as it was.
    {
        let Fields::Image { addr, .. } = &site.fields else {
            return Err("a site without its address");
        };
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let extent = regs
            .len()
            .checked_sub(10)
            .and_then(|k| regs.get(k))
            .copied();
        if extent.map(Reg::V) != Some(roles.distance) {
            return Err("the hit distance is not the ray's extent register");
        }
    }
    let next = {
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
    };
    let (out_d, out_r) = (Value(next), Value(next + 1));
    let out_x: Vec<Value> = (0..roles.extras.len() as u32)
        .map(|k| Value(next + 2 + k))
        .collect();
    let mut pseudo = site.clone();
    pseudo.machine = pseudo
        .machine
        .renamed(query_name(roles.any_hit, roles.mask, roles.cull));
    // The hit record's old value (a miss leaves it as it was).
    if !reads.iter().any(|r| r.0 == roles.record) {
        reads.push((
            roles.record,
            *by_reg.get(&roles.record).ok_or("no hit record on entry")?,
        ));
    }
    pseudo.reads = reads;
    pseudo.writes = vec![(roles.distance, out_d), (roles.record, out_r)];
    pseudo
        .writes
        .extend(roles.extras.iter().copied().zip(out_x.iter().copied()));

    // New block numbers: those before the header stay, the region is one block, the rest move up.
    let first = r.header;
    let last = *r.blocks.iter().max().ok_or("empty region")?;
    // The exit edges go through trivial blocks to `join`.
    let mut through: HashSet<usize> = HashSet::new();
    if direct {
        if r.exits.len() != 1 || r.exits[0].1 != join || p.blocks[join].preds.len() != 1 {
            return Err("a direct join must have the region's one exit as its one predecessor");
        }
        if !p.blocks[join].phis.is_empty() {
            return Err("a direct join with phis");
        }
    } else {
        for &(_, to) in &r.exits {
            // An exit may also lead straight to the join (a join with result phis reached from inside the
            // region and, through trivial blocks, from its other exits).
            if to == join {
                continue;
            }
            through.insert(to);
            if !(p.blocks[to].insts.is_empty()
                || p.blocks[to].insts.iter().all(|i| i.name() == "s_branch"))
                || p.blocks[to].exit != Exit::Jump(join)
            {
                return Err("an exit that is not a plain jump to the join");
            }
        }
    }
    let gone = |b: usize| r.blocks.contains(&b) || through.contains(&b);
    let map: Vec<Option<usize>> = {
        let mut m = Vec::with_capacity(p.blocks.len());
        let mut at = 0usize;
        for b in 0..p.blocks.len() {
            if b == first {
                m.push(Some(at));
                at += 1;
            } else if gone(b) {
                m.push(None);
            } else {
                m.push(Some(at));
                at += 1;
            }
        }
        m
    };
    let new_r = map[first].ok_or("lost")?;
    let to_new = |b: usize| -> usize { if gone(b) { new_r } else { map[b].unwrap() } };
    let _ = last;
    let mut blocks: Vec<Block> = Vec::new();
    for (b, blk) in p.blocks.iter().enumerate() {
        if b == first {
            blocks.push(Block {
                offset: blk.offset,
                preds: vec![to_new(r.entry)],
                phis: vec![],
                insts: vec![pseudo.clone()],
                exit: Exit::Jump(map[join].ok_or("join lost")?),
            });
            continue;
        }
        if gone(b) {
            continue;
        }
        let mut nb = blk.clone();
        nb.exit = match blk.exit {
            Exit::Jump(t) => Exit::Jump(to_new(t)),
            Exit::Branch { taken, not_taken } => Exit::Branch {
                taken: to_new(taken),
                not_taken: to_new(not_taken),
            },
            e => e,
        };
        if b == join {
            // The two exit edges become one edge from the region's block.
            let mut preds = Vec::new();
            let mut keep: Vec<usize> = Vec::new();
            let mut from_region = false;
            for (k, q) in blk.preds.iter().enumerate() {
                if through.contains(q) || r.blocks.contains(q) {
                    if !from_region {
                        from_region = true;
                        preds.push(new_r);
                        keep.push(k);
                    }
                } else {
                    preds.push(to_new(*q));
                    keep.push(k);
                }
            }
            for ph in &mut nb.phis {
                let args: Vec<Value> = keep
                    .iter()
                    .map(|&k| {
                        let q = blk.preds[k];
                        let a = ph.args[k];
                        if through.contains(&q) || r.blocks.contains(&q) {
                            match ph.reg {
                                reg if reg == roles.distance => out_d,
                                reg if reg == roles.record => out_r,
                                reg => {
                                    // What the region was given for it, if the region changes it; else as it is.
                                    if defined.contains(&a) {
                                        *by_reg.get(&reg).unwrap_or(&a)
                                    } else {
                                        a
                                    }
                                }
                            }
                        } else {
                            a
                        }
                    })
                    .collect();
                ph.args = args;
            }
            nb.preds = preds;
        } else {
            nb.preds = blk.preds.iter().map(|&q| to_new(q)).collect();
        }
        blocks.push(nb);
    }
    if direct {
        // Uses after the region of values it defined: by register, what the query gives or what the region got.
        let mut reg_of: std::collections::HashMap<Value, Reg> = std::collections::HashMap::new();
        for &b in &r.blocks {
            for ph in &p.blocks[b].phis {
                reg_of.insert(ph.value, ph.reg);
            }
            for i in &p.blocks[b].insts {
                for w in &i.writes {
                    reg_of.insert(w.1, w.0);
                }
            }
        }
        let fix = |v: Value| -> Value {
            let Some(&reg) = reg_of.get(&v) else { return v };
            if reg == roles.distance {
                out_d
            } else if reg == roles.record {
                out_r
            } else if let Some(k) = roles.extras.iter().position(|x| *x == reg) {
                out_x[k]
            } else {
                *by_reg.get(&reg).unwrap_or(&v)
            }
        };
        for (k, b) in blocks.iter_mut().enumerate() {
            if k == new_r {
                continue;
            }
            for ph in &mut b.phis {
                for a in &mut ph.args {
                    *a = fix(*a);
                }
            }
            for i in &mut b.insts {
                for rd in &mut i.reads {
                    rd.1 = fix(rd.1);
                }
            }
        }
    }
    // The region's entry predecessor keeps its jump to the (now single) block.
    let prog = Program {
        wave64: p.wave64,
        blocks,
        inputs: p.inputs.clone(),
    };
    // A value the program still reads must not have been defined in the region (other than by the query).
    let mut still: HashSet<Value> = HashSet::new();
    for b in &prog.blocks {
        for ph in &b.phis {
            still.insert(ph.value);
        }
        for i in &b.insts {
            still.extend(i.writes.iter().map(|w| w.1));
        }
    }
    for b in &prog.blocks {
        for ph in &b.phis {
            if ph
                .args
                .iter()
                .any(|a| defined.contains(a) && !still.contains(a))
            {
                return Err("a region value is still read");
            }
        }
        for i in &b.insts {
            if i.reads
                .iter()
                .any(|r| defined.contains(&r.1) && !still.contains(&r.1))
            {
                return Err("a region value is still read");
            }
        }
    }
    let _ = Inst::name;
    Ok(prog)
}

/// The register a region's walk takes its top-level base address from and the value it was entered with
/// (`va >> 8`, low 32 bits): what a lowering that traces against the bound top level gives its begin/query
/// operation so the translation picks the slot of the walk's own structure (`emit::tlas_slot_index_of_base`).
pub fn tlas_key_read(p: &Program, r: &TraceRegion) -> Option<(crate::ir::Reg, Value)> {
    let site = p.blocks[*r.sites.first()?]
        .insts
        .iter()
        .find(|i| i.name().starts_with("image_bvh"))?;
    let header = &p.blocks[r.header];
    let entry_at = header.preds.iter().position(|x| *x == r.entry)?;
    let entry_of: std::collections::HashMap<Value, Value> = header
        .phis
        .iter()
        .map(|ph| (ph.value, ph.args[entry_at]))
        .collect();
    let mut defined: HashSet<Value> = HashSet::new();
    for &b in &r.blocks {
        for ph in &p.blocks[b].phis {
            defined.insert(ph.value);
        }
        for i in &p.blocks[b].insts {
            defined.extend(i.writes.iter().map(|w| w.1));
        }
    }
    tlas_key(p, r, site, &entry_of, &defined)
}

/// The register a region's walk takes its top-level base address from, and the value it was entered with:
/// the site's node address is built from `v_lshlrev_b64 v[x:x+1], 5, v[B:B+1]` (B the structure's address
/// `>> 8`, low 32 bits) plus a node pointer. `None` when the walk makes it another way (the query then reads
/// the first slot, as before).
fn tlas_key(
    p: &Program,
    r: &TraceRegion,
    site: &crate::ir::Inst,
    entry_of: &std::collections::HashMap<Value, Value>,
    defined: &HashSet<Value>,
) -> Option<(crate::ir::Reg, Value)> {
    
    let _ = site;
    for &b in &r.blocks {
        for i in &p.blocks[b].insts {
            let t = i.machine.text(p.wave64);
            // `v_lshlrev_b64 v[x:x+1], 5, v[B:B+1]`: the base address in 8-byte units, which the walk adds
            // its node pointer to (the first such shift of the region).
            let Some(rest) = t.strip_prefix("v_lshlrev_b64 v[") else {
                continue;
            };
            let Some((_, rest)) = rest.split_once("], 5, v[") else {
                continue;
            };
            let base: u8 = rest.split(':').next()?.parse().ok()?;
            let reg = crate::ir::Reg::V(base);
            let v = i.read(reg)?;
            // A value the walk selects just before (`v_cndmask_b32 v, v, restore, cond`: the world base it goes
            // back to when it leaves an instance): on the first step, what the register was entered with.
            let mut x = v;
            for _ in 0..4 {
                if !defined.contains(&x) {
                    return Some((reg, x));
                }
                if let Some(e) = entry_of.get(&x) {
                    return Some((reg, *e));
                }
                let def = r.blocks.iter().find_map(|&b| {
                    p.blocks[b]
                        .insts
                        .iter()
                        .find(|i| i.writes.iter().any(|w| w.1 == x))
                })?;
                if !def.machine.text(p.wave64).starts_with("v_cndmask_b32 ") {
                    return None;
                }
                x = def.reads.iter().find(|q| q.0 == reg)?.1;
            }
            return None;
        }
    }
    None
}

/// The roles of the registers a region leaves behind, from the code after it (`join`): the hit record is
/// the one the consumer decodes with `v_and_b32 _, 4, record`, the hit distance the ray's extent register
/// (one of the other outputs); anything else the code reads may only be compared (an iteration count).
/// The one program known to need only the first hit is the checkerboard shadow (its outputs are V15, V17
/// and the count V24): any hit there, the closest everywhere else.
pub fn roles_of(p: &Program, r: &TraceRegion, join: usize) -> Result<Roles, Refusal> {
    roles_for(p, r, join, false)
}

/// The instance mask the region's own instance test accepts. The test the programs have is a compare of the
/// instance node's first dword (loaded with `global_load_dwordx4` at node + 48, mask in its top byte) against a
/// constant `(m << 24) | 0xFFFFFF`: `v_cmp_lt_u32 _, lit(K), v` is true for mask bytes of at least `m + 1`, which
/// is a plain bit test (some bit at or above it) when `m + 1` is a power of two. No such test: every instance
/// (`0xFF`). A test of another shape is refused rather than guessed.
pub fn instance_mask(p: &Program, r: &TraceRegion) -> Result<u8, Refusal> {
    let mut mask: Option<u8> = None;
    // The registers a dwordx4 load fills (its first dword), anywhere in the region.
    let mut node_words: Vec<u32> = Vec::new();
    for &b in &r.blocks {
        for i in &p.blocks[b].insts {
            let t = i.machine.text(p.wave64);
            if let Some(n) = t
                .strip_prefix("global_load_dwordx4 v[")
                .and_then(|x| x.split(':').next())
                .and_then(|x| x.parse::<u32>().ok())
            {
                node_words.push(n);
            }
        }
    }
    for &b in &r.blocks {
        for i in &p.blocks[b].insts {
            let t = i.machine.text(p.wave64);
            let Some(rest) = t.strip_prefix("v_cmp_lt_u32 s[") else {
                continue;
            };
            let Some(lit) = rest.split("lit(0x").nth(1) else {
                continue;
            };
            let Some((hex, tail)) = lit.split_once("), v") else {
                continue;
            };
            let (Ok(k), Ok(reg)) = (u32::from_str_radix(hex, 16), tail.trim().parse::<u32>())
            else {
                continue;
            };
            if !node_words.contains(&reg) {
                continue;
            }
            if k & 0xFF_FFFF != 0xFF_FFFF {
                return Err("an instance mask test that is not a bit test");
            }
            let threshold = (k >> 24) + 1;
            if !threshold.is_power_of_two() || threshold > 0x80 {
                return Err("an instance mask test that is not a bit test");
            }
            let m = (0x100 - threshold) as u8;
            if mask.is_some_and(|x| x != m) {
                return Err("two different instance mask tests");
            }
            mask = Some(m);
        }
    }
    Ok(mask.unwrap_or(0xFF))
}

/// The face culling the walk applies: its triangle test multiplies the orientation by a compile-time cull
/// multiplier, `v_mul_i32_i24 v, K, v` with K = 1 (cull back faces) or -1 (front faces); a multiplier of 0 is
/// folded away (no culling).
pub fn cull_of(p: &Program, r: &TraceRegion) -> u8 {
    for &b in &r.blocks {
        for i in &p.blocks[b].insts {
            let t = i.machine.text(p.wave64);
            let Some(rest) = t.strip_prefix("v_mul_i32_i24 v") else {
                continue;
            };
            let parts: Vec<&str> = rest.split(", ").collect();
            if parts.len() == 3 && parts[2] == format!("v{}", parts[0]) {
                match parts[1] {
                    "1" => return 1,
                    "-1" => return 2,
                    _ => {}
                }
            }
        }
    }
    0
}

/// [`roles_of`] for a region whose exit block holds code and is the join (`direct`).
pub fn roles_for(
    p: &Program,
    r: &TraceRegion,
    join: usize,
    direct: bool,
) -> Result<Roles, Refusal> {
    use crate::ir::Reg;
    let needed: Vec<Reg> = if direct {
        r.needed_direct(p)
    } else {
        r.needed_outputs(p, join)
    };
    let vgprs: Vec<Reg> = needed
        .iter()
        .copied()
        .filter(|x| matches!(x, Reg::V(_)))
        .collect();
    let exec_ok = |x: &Reg| matches!(x, Reg::S(126)) || (direct && matches!(x, Reg::S(127)));
    if needed
        .iter()
        .any(|x| !matches!(x, Reg::V(_)) && !exec_ok(x))
    {
        return Err("a scalar register leaves the region");
    }
    // The consumer's decode of the record.
    let record = vgprs
        .iter()
        .copied()
        .find(|reg| {
            let Reg::V(n) = reg else { return false };
            p.blocks[join].insts.iter().any(|i| {
                let t = i.machine.text(p.wave64);
                t.starts_with("v_and_b32 ") && t.contains(&format!(", 4, v{n}"))
            })
        })
        .ok_or("no decode of a hit record after the region")?;
    // The extent register the site passes.
    let site = r.sites.first().and_then(|&b| {
        p.blocks[b]
            .insts
            .iter()
            .find(|i| i.name().starts_with("image_bvh") && !is_query(i.name()))
    });
    let extent = site.and_then(|i| {
        let crate::gfx10::Fields::Image { addr, .. } = &i.fields else {
            return None;
        };
        let mut regs = Vec::new();
        for a in addr {
            if let crate::gfx10::Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        regs.len()
            .checked_sub(10)
            .and_then(|k| regs.get(k))
            .copied()
    });
    let distance = extent
        .map(Reg::V)
        .filter(|d| vgprs.contains(d))
        .ok_or("the ray's extent is not an output")?;
    let extras: Vec<Reg> = vgprs
        .iter()
        .copied()
        .filter(|x| *x != record && *x != distance)
        .collect();
    // An extra output may only be a count that the code compares.
    for e in &extras {
        let Reg::V(n) = e else { continue };
        let compared = p.blocks[join].insts.iter().any(|i| {
            let t = i.machine.text(p.wave64);
            t.starts_with("v_cmp_") && t.ends_with(&format!(", v{n}"))
        });
        if !compared {
            return Err(
                "an output that is neither the hit record, its distance nor a compared count",
            );
        }
    }
    Ok(Roles {
        record,
        distance,
        any_hit: extras.len() == 1,
        extras: if direct { extras } else { Vec::new() },
        mask: instance_mask(p, r)?,
        cull: cull_of(p, r),
    })
}

/// Replaces every traversal region of `p` whose shape is known; the join
/// block is the one the exits' (trivial) targets jump to. Programs without a
/// region come back unchanged; a region that cannot be replaced is an error
/// (the caller keeps the program as it is).
pub fn replace_traces(p: &Program) -> Result<Program, Refusal> {
    let mut out = p.clone();
    let mut done = 0;
    loop {
        let regions = trace_regions(&out);
        let Some(r) = regions.into_iter().next() else {
            return if done > 0 {
                Ok(out)
            } else {
                Err("no traversal region")
            };
        };
        // Exits through trivial blocks to one join; else one exit to a block that holds code (the join itself).
        let trivial = |b: usize| {
            out.blocks[b].insts.is_empty()
                || out.blocks[b].insts.iter().all(|i| i.name() == "s_branch")
        };
        // Exits that lead to a trivial block jump to its target; one that leads to a block with code and
        // phis, which the others jump to as well, is that join itself (a mixed exit set).
        let mixed_join = {
            let t: Vec<usize> = r.exits.iter().map(|e| e.1).collect();
            t.iter().copied().find(|&j| {
                !trivial(j)
                    && !out.blocks[j].phis.is_empty()
                    && t.iter().all(|&x| {
                        x == j || (trivial(x) && out.blocks[x].exit == crate::ir::Exit::Jump(j))
                    })
            })
        };
        let (join, direct) = if let Some(j) = mixed_join.filter(|_| r.exits.len() > 1) {
            (j, false)
        } else if r.exits.iter().all(|e| trivial(e.1)) {
            let mut targets = r.exits.iter().map(|e| match out.blocks[e.1].exit {
                crate::ir::Exit::Jump(j) => Some(j),
                _ => None,
            });
            let first = targets
                .next()
                .flatten()
                .ok_or("an exit that does not jump")?;
            if targets.any(|t| t != Some(first)) {
                return Err("exits to different joins");
            }
            (first, false)
        } else if r.exits.len() == 1 {
            (r.exits[0].1, true)
        } else {
            return Err("several exits, one with code");
        };
        let roles = roles_for(&out, &r, join, direct)
            .or_else(|e| crate::rtgi::roles_visibility(&out, &r, join, direct).map_err(|_| e))?;
        out = replace_region_as(&out, &r, join, roles, direct)?;
        done += 1;
    }
}

#[cfg(test)]
mod shadow_tests;

#[cfg(test)]
pub(crate) mod tests {
    use crate::ir::{self, Reg};

    fn program(hash: &str) -> Option<ir::Program> {
        let dir = std::env::var("TARPON_RT_CONTAINERS").unwrap_or_else(|_| {
            format!(
                "{}/Library/Caches/tarpon-captures/rtcap1/containers",
                std::env::var("HOME").unwrap_or_default()
            )
        });
        let bytes = std::fs::read(format!("{dir}/{hash}.cdxil")).ok()?;
        let c = crate::Container::parse(&bytes).ok()?;
        let part = c
            .part(crate::FourCC::DXIL)
            .or(c.part(crate::FourCC::ACCC))?;
        let n = crate::native_programs(part.data).ok()?.into_iter().next()?;
        ir::build(&n.code, n.wave64, n.vgprs).ok()
    }

    #[test]
    fn the_shadow_program_has_one_traversal_region_with_known_edges() {
        let Some(p) = program("559d9f0184e15fe3") else {
            eprintln!("no container: skipped");
            return;
        };
        let regions = super::trace_regions(&p);
        assert_eq!(regions.len(), 1, "{regions:?}");
        let r = &regions[0];
        assert_eq!(r.header, 77);
        assert_eq!(r.entry, 76);
        // Both walks (top level and bottom level) are inside; the loop leaves through blocks 119 and 126 only.
        assert_eq!(r.sites, vec![78, 98]);
        assert_eq!(
            r.exits.iter().map(|e| e.0).collect::<Vec<_>>(),
            vec![119, 126]
        );
        assert_eq!(
            r.exits.iter().map(|e| e.1).collect::<Vec<_>>(),
            vec![120, 127]
        );
        eprintln!(
            "live in {} values, live out {} values: {:?}",
            r.live_in.len(),
            r.live_out.len(),
            r.live_out.iter().map(|v| v.0).collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_shadow_traversal_is_replaced_by_one_query() {
        let Some(p) = program("559d9f0184e15fe3") else {
            return;
        };
        use super::trace_regions;
        let q = super::replace_traces(&p).expect("replaced");
        let region = &trace_regions(&p)[0];
        assert_eq!(
            q.blocks.len(),
            p.blocks.len() - (region.blocks.len() + region.exits.len() - 1),
            "the region is one block; its exit blocks are gone"
        );
        let queries: Vec<_> = q
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| super::query_any_hit(i.name()))
            .collect();
        assert_eq!(queries.len(), 1);
        assert!(
            !q.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| i.name().starts_with("image_bvh") && !super::is_query(i.name()))
        );
        // The structure of the new program is recoverable.
        crate::structure::structure(&q).expect("structured");
        // Every block's predecessors agree with the exits.
        for (b, blk) in q.blocks.iter().enumerate() {
            for &pr in &blk.preds {
                assert!(
                    q.blocks[pr].exit.successors().contains(&b),
                    "b{pr} does not lead to b{b}"
                );
            }
            for s in blk.exit.successors() {
                assert!(q.blocks[s].preds.contains(&b), "b{s} lacks pred b{b}");
            }
            for ph in &blk.phis {
                assert_eq!(ph.args.len(), blk.preds.len());
            }
        }
    }

    #[cfg(target_os = "macos")]
    /// The program translates with the traversal replaced, and its DXIL holds the ray query and no walk.
    #[test]
    fn the_shadow_programs_translate_with_a_ray_query() {
        for hash in ["559d9f0184e15fe3", "4e816e1ef600ddcf"] {
            translates_with_a_ray_query(hash);
        }
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn translates_with_a_ray_query(hash: &str) {
        let dir = std::env::var("TARPON_RT_CONTAINERS").unwrap_or_else(|_| {
            format!(
                "{}/Library/Caches/tarpon-captures/rtcap1/containers",
                std::env::var("HOME").unwrap_or_default()
            )
        });
        let Ok(bytes) = std::fs::read(format!("{dir}/{hash}.cdxil")) else {
            return;
        };
        // As D3DMetal hosts them: waves of 32 lanes, so a console wave64 program runs as two halves.
        let base = crate::emit::Options {
            host_wave32: true,
            narrow_waves: true,
            ..Default::default()
        };
        let plain = crate::emit::translate_with(&bytes, base).expect("translates as before");
        let opts = crate::emit::Options {
            rt_query: true,
            ..base
        };
        let host = crate::emit::translate_with(&bytes, opts).expect("translates with the query");
        if std::env::var_os("TARPON_RT_HOST_INFO").is_some() {
            eprintln!(
                "{hash}: user_data {:?} root_cbvs {:?} root_srvs {:?} root_uavs {:?} memory {}",
                host.user_data, host.root_cbvs, host.root_srvs, host.root_uavs, host.memory
            );
        }
        // Through Apple's converter (an x86-64 process): a Metal library whose code has the query.
        let Ok(converter) = crate::msc::Converter::load(&crate::msc::Converter::default_path())
        else {
            eprintln!("Metal Shader Converter not loaded: only the translation was checked");
            return;
        };
        eprintln!(
            "{hash}: the walk through the converter: {:?}",
            converter
                .convert(&plain.dxil, "main")
                .map(|o| o.metallib.len())
        );
        let out = converter
            .convert(&host.dxil, "main")
            .expect("the converter takes the ray query");
        if let Some(path) = std::env::var_os("TARPON_DUMP_METALLIB") {
            let _ = std::fs::write(format!("{}-{hash}", path.to_string_lossy()), &out.metallib);
        }
        let has = |s: &[u8]| out.metallib.windows(s.len()).any(|w| w == s);
        eprintln!(
            "{hash}: metallib {} bytes; reflection: {}",
            out.metallib.len(),
            out.reflection.chars().take(300).collect::<String>()
        );
        assert!(
            has(b"air.reset_intersection_query") || has(b"intersection_query"),
            "the library holds an intersection query"
        );
        eprintln!(
            "{hash}: dxil {} bytes with the walk, {} with the query",
            plain.dxil.len(),
            host.dxil.len()
        );
    }

    /// Every program with a BVH walk in the captured containers (the list named by `TARPON_RT_PROGRAM_LIST`
    /// names them): how many have the one-region shape `replace_traces` knows. Prints the others' reasons.
    #[test]
    fn the_other_programs_with_a_walk() {
        let list = std::env::var("TARPON_RT_PROGRAM_LIST").unwrap_or_default();
        let Ok(text) = std::fs::read_to_string(list) else {
            return;
        };
        let (mut ok, mut total) = (0, 0);
        let mut why: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        for line in text.lines() {
            let mut w = line.split_whitespace();
            let (Some(hash), Some(name)) = (w.next(), line.split("name=").nth(1)) else {
                continue;
            };
            let Some(p) = program(hash) else { continue };
            total += 1;
            let regions = super::trace_regions(&p);
            match super::replace_traces(&p) {
                Ok(_) => ok += 1,
                Err(e) => why
                    .entry(format!("{e} ({} regions)", regions.len()))
                    .or_default()
                    .push(name.split_whitespace().next().unwrap_or("").to_owned()),
            }
        }
        eprintln!("{ok} of {total} programs with a walk are replaced");
        for (reason, names) in &why {
            eprintln!(
                "  {reason}: {} e.g. {:?}",
                names.len(),
                names.iter().take(3).collect::<Vec<_>>()
            );
        }
    }

    /// For each program with a walk: the shape of every region's exits and the registers the code after it
    /// takes from it (the contract each family of programs would need).
    #[test]
    fn survey_outputs_per_program() {
        let list = std::env::var("TARPON_RT_PROGRAM_LIST").unwrap_or_default();
        let Ok(text) = std::fs::read_to_string(list) else {
            return;
        };
        let mut groups: std::collections::BTreeMap<String, Vec<String>> = Default::default();
        for line in text.lines() {
            let (Some(hash), Some(name)) =
                (line.split_whitespace().next(), line.split("name=").nth(1))
            else {
                continue;
            };
            let Some(p) = program(hash) else { continue };
            let name = name.split_whitespace().next().unwrap_or("").to_owned();
            let mut shapes = Vec::new();
            for r in super::trace_regions(&p) {
                // The block the exits lead to, if they lead to one block through trivial blocks or directly.
                let targets: std::collections::BTreeSet<usize> =
                    r.exits.iter().map(|e| e.1).collect();
                let join = match targets
                    .iter()
                    .map(|&t| match p.blocks[t].exit {
                        crate::ir::Exit::Jump(j)
                            if p.blocks[t].insts.iter().all(|i| i.name() == "s_branch") =>
                        {
                            j
                        }
                        _ => t,
                    })
                    .collect::<std::collections::BTreeSet<_>>()
                    .into_iter()
                    .collect::<Vec<_>>()[..]
                {
                    [j] => Some(j),
                    _ => None,
                };
                let outs = join
                    .map(|j| {
                        r.needed_outputs(&p, j)
                            .iter()
                            .map(|x| format!("{x:?}"))
                            .collect::<Vec<_>>()
                            .join(",")
                    })
                    .unwrap_or_else(|| "several joins".into());
                shapes.push(format!(
                    "sites {} exits {} -> {outs}",
                    r.sites.len(),
                    r.exits.len()
                ));
            }
            shapes.sort();
            shapes.dedup();
            groups.entry(shapes.join(" | ")).or_default().push(name);
        }
        for (shape, names) in &groups {
            eprintln!(
                "{} programs: {shape}\n    e.g. {:?}",
                names.len(),
                names.iter().take(2).collect::<Vec<_>>()
            );
        }
    }

    /// Prints the ISA text (offset, instruction) of the blocks after each region of a program: `TARPON_RT_DUMP=<hash>`.
    #[test]
    fn dump_after_regions() {
        let Ok(hash) = std::env::var("TARPON_RT_DUMP") else {
            return;
        };
        let Some(p) = program(&hash) else { return };
        for r in super::trace_regions(&p) {
            eprintln!(
                "== region header b{} blocks {}..={} exits {:?} sites {:?}",
                r.header,
                r.blocks.iter().next().unwrap(),
                r.blocks.iter().last().unwrap(),
                r.exits,
                r.sites
            );
            let targets: std::collections::BTreeSet<usize> = r.exits.iter().map(|e| e.1).collect();
            let joins: std::collections::BTreeSet<usize> = targets
                .iter()
                .filter_map(|&t| match p.blocks[t].exit {
                    crate::ir::Exit::Jump(j) => Some(j),
                    _ => None,
                })
                .collect();
            for &j in &joins {
                let b = &p.blocks[j];
                eprintln!(
                    "-- JOIN b{j} off {:#x} preds {:?} phis {:?} exit {:?}",
                    b.offset,
                    b.preds,
                    b.phis.iter().map(|x| x.reg).collect::<Vec<_>>(),
                    b.exit
                );
                for i in b.insts.iter().take(30) {
                    eprintln!("   {}", i.machine.text(p.wave64));
                }
                // The next blocks in program order: what the code does with the result.
                let more: usize = std::env::var("TARPON_RT_DUMP_BLOCKS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1);
                for n in j + 1..(j + 1 + more).min(p.blocks.len()) {
                    eprintln!(
                        "   >> b{n} off {:#x} preds {:?} exit {:?}",
                        p.blocks[n].offset, p.blocks[n].preds, p.blocks[n].exit
                    );
                    for i in p.blocks[n].insts.iter().take(60) {
                        eprintln!("   >> {}", i.machine.text(p.wave64));
                    }
                }
            }
            for t in targets {
                let b = &p.blocks[t];
                eprintln!("-- exit target b{t} off {:#x} exit {:?}", b.offset, b.exit);
                for ph in &b.phis {
                    eprintln!("   phi {:?}", ph.reg);
                }
                for i in b.insts.iter().take(40) {
                    eprintln!("   {}", i.machine.text(p.wave64));
                }
            }
        }
    }

    /// Prints a region's needed outputs and the instructions of the region that write each (`TARPON_RT_DUMP`).
    #[test]
    fn dump_region_outputs() {
        let Ok(hash) = std::env::var("TARPON_RT_DUMP") else {
            return;
        };
        let Some(p) = program(&hash) else { return };
        for r in super::trace_regions(&p) {
            let join = match p.blocks[r.exits[0].1].exit {
                crate::ir::Exit::Jump(j) => j,
                _ => r.exits[0].1,
            };
            let needed = r.needed_outputs(&p, join);
            eprintln!("== region b{} join b{join} needed {needed:?}", r.header);
            for reg in &needed {
                let mut writers = Vec::new();
                for &b in &r.blocks {
                    for i in &p.blocks[b].insts {
                        if i.writes.iter().any(|w| w.0 == *reg) {
                            writers.push(format!("b{b}: {}", i.machine.text(p.wave64)));
                        }
                    }
                }
                eprintln!("  {reg:?}: {} writers", writers.len());
                for w in writers.iter().take(6) {
                    eprintln!("     {w}");
                }
            }
        }
    }

    /// Prints every instruction of a region's blocks (`TARPON_RT_DUMP`, `TARPON_RT_REGION=<n>`).
    #[test]
    fn dump_region_code() {
        let Ok(hash) = std::env::var("TARPON_RT_DUMP") else {
            return;
        };
        let Some(p) = program(&hash) else { return };
        let n: usize = std::env::var("TARPON_RT_REGION")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let Some(r) = super::trace_regions(&p).into_iter().nth(n) else {
            return;
        };
        for &b in &r.blocks {
            let blk = &p.blocks[b];
            eprintln!(
                "## b{b} off {:#x} preds {:?} exit {:?}",
                blk.offset, blk.preds, blk.exit
            );
            for i in &blk.insts {
                eprintln!("   {}", i.machine.text(p.wave64));
            }
        }
    }

    /// Which node-relative offsets the programs read: `v_or_b32 _, N, _` (N a multiple of 4 below 128) that feeds a
    /// load, and `global_load_* inst_offset:N`, over every program with a walk. A format survey for the builder.
    #[test]
    fn survey_node_offsets() {
        let list = std::env::var("TARPON_RT_PROGRAM_LIST").unwrap_or_default();
        let Ok(text) = std::fs::read_to_string(list) else {
            return;
        };
        let mut ors: std::collections::BTreeMap<u32, u32> = Default::default();
        let mut offs: std::collections::BTreeMap<u32, u32> = Default::default();
        let mut n = 0;
        for line in text.lines() {
            let Some(hash) = line.split_whitespace().next() else {
                continue;
            };
            let Some(p) = program(hash) else { continue };
            n += 1;
            let mut seen_or = std::collections::BTreeSet::new();
            let mut seen_off = std::collections::BTreeSet::new();
            for b in &p.blocks {
                for i in &b.insts {
                    let t = i.machine.text(p.wave64);
                    if let Some(rest) = t.strip_prefix("v_or_b32 ") {
                        let ops: Vec<&str> = rest.split(", ").collect();
                        if let Some(Ok(v)) = ops.get(1).map(|x| x.parse::<u32>())
                            && v % 4 == 0 && (4..128).contains(&v) {
                                seen_or.insert(v);
                            }
                    }
                    if t.starts_with("global_load")
                        && let Some(k) = t.split("inst_offset:").nth(1)
                            && let Ok(v) = k.trim().parse::<u32>() {
                                seen_off.insert(v);
                            }
                }
            }
            for v in seen_or {
                *ors.entry(v).or_default() += 1;
            }
            for v in seen_off {
                *offs.entry(v).or_default() += 1;
            }
        }
        eprintln!("{n} programs; v_or with a node offset: {ors:?}");
        eprintln!("global_load inst_offset: {offs:?}");
    }

    #[test]
    fn explore_outputs() {
        let Some(p) = program("559d9f0184e15fe3") else {
            return;
        };
        let find = |v: u32| {
            for (bi, b) in p.blocks.iter().enumerate() {
                for ph in &b.phis {
                    if ph.value.0 == v {
                        return format!(
                            "b{bi} phi {:?} <- {:?}",
                            ph.reg,
                            ph.args.iter().map(|a| a.0).collect::<Vec<_>>()
                        );
                    }
                }
                for i in &b.insts {
                    if i.writes.iter().any(|w| w.1.0 == v) {
                        return format!(
                            "b{bi} {} reads {:?}",
                            i.name(),
                            i.reads.iter().map(|r| (r.0, r.1.0)).collect::<Vec<_>>()
                        );
                    }
                }
            }
            "?".into()
        };
        // Which values code outside the region really needs (read by an instruction, directly or through phis).
        let mut needed: std::collections::HashSet<u32> = Default::default();
        for (bi, b) in p.blocks.iter().enumerate() {
            if (77..=127).contains(&bi) {
                continue;
            }
            for i in &b.insts {
                needed.extend(i.reads.iter().map(|r| r.1.0));
            }
        }
        loop {
            let before = needed.len();
            for b in &p.blocks {
                for ph in &b.phis {
                    if needed.contains(&ph.value.0) {
                        needed.extend(ph.args.iter().map(|a| a.0));
                    }
                }
            }
            if needed.len() == before {
                break;
            }
        }
        for ph in &p.blocks[129].phis {
            // Instruction readers reached through phis, breadth first.
            let mut seen: std::collections::HashSet<u32> = Default::default();
            let mut queue = vec![ph.value.0];
            let mut readers = Vec::new();
            while let Some(v) = queue.pop() {
                if !seen.insert(v) {
                    continue;
                }
                for (bi, b) in p.blocks.iter().enumerate() {
                    if (77..=127).contains(&bi) {
                        continue;
                    }
                    for q in &b.phis {
                        if q.args.iter().any(|a| a.0 == v) {
                            queue.push(q.value.0);
                        }
                    }
                    for i in &b.insts {
                        // A write to the same register reads its old value for the lanes EXEC leaves out:
                        // not a use of what the region produced.
                        if i.reads
                            .iter()
                            .any(|r| r.1.0 == v && !i.writes.iter().any(|w| w.0 == r.0))
                        {
                            readers.push(format!("b{bi}:{}", i.name()));
                        }
                    }
                }
            }
            readers.sort();
            readers.dedup();
            eprintln!(
                "needed after the region: {:?} readers {:?}",
                ph.reg,
                readers.iter().take(8).collect::<Vec<_>>()
            );
        }
        // Where the values of b129's phis are used afterwards.
        let b129: Vec<(Reg, u32)> = p.blocks[129]
            .phis
            .iter()
            .map(|ph| (ph.reg, ph.value.0))
            .collect();
        for (reg, v) in &b129 {
            let mut uses = Vec::new();
            for (bi, b) in p.blocks.iter().enumerate().filter(|(bi, _)| *bi >= 129) {
                for ph in &b.phis {
                    if ph.args.iter().any(|a| a.0 == *v) {
                        uses.push(format!("phi in b{bi}"));
                    }
                }
                for i in &b.insts {
                    if i.reads.iter().any(|r| r.1.0 == *v) {
                        uses.push(format!("b{bi} {}", i.name()));
                    }
                }
            }
            eprintln!(
                "b129 {reg:?} v{v}: {} uses {:?}",
                uses.len(),
                uses.iter().take(6).collect::<Vec<_>>()
            );
        }
        for v in [
            6085u32, 6092, 6098, 6325, 6120, 6093, 6095, 6075, 6083, 6088, 6068,
        ] {
            eprintln!("v{v}: {}", find(v));
        }
        // And the writers of V17/V24 in the loop blocks.
        for b in 77usize..=127 {
            for i in &p.blocks[b].insts {
                for w in &i.writes {
                    if matches!(
                        w.0,
                        Reg::V(17)
                            | Reg::V(24)
                            | Reg::V(55)
                            | Reg::V(25)
                            | Reg::V(27)
                            | Reg::V(15)
                            | Reg::V(6)
                            | Reg::V(20)
                    ) {
                        eprintln!(
                            "b{b}: {} writes {:?} v{} reads {:?}",
                            i.name(),
                            w.0,
                            w.1.0,
                            i.reads.iter().map(|r| (r.0, r.1.0)).collect::<Vec<_>>()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn explore_shadow_program() {
        let Some(p) = program("559d9f0184e15fe3") else {
            eprintln!("no container: skipped");
            return;
        };
        eprintln!("blocks {}", p.blocks.len());
        for (i, b) in p.blocks.iter().enumerate() {
            let bvh = b
                .insts
                .iter()
                .filter(|x| x.name().starts_with("image_bvh"))
                .count();
            eprintln!(
                "b{i} off {:#x} preds {:?} insts {} phis {} exit {:?}{}",
                b.offset,
                b.preds,
                b.insts.len(),
                b.phis.len(),
                b.exit,
                if bvh > 0 {
                    format!("  BVH x{bvh}")
                } else {
                    String::new()
                }
            );
        }
        let _ = Reg::Scc;
        let show = |i: usize| {
            let b = &p.blocks[i];
            eprintln!("--- b{i} preds {:?} exit {:?}", b.preds, b.exit);
            for ph in &b.phis {
                eprintln!(
                    "  phi {:?} v{} <- {:?}",
                    ph.reg,
                    ph.value.0,
                    ph.args.iter().map(|a| a.0).collect::<Vec<_>>()
                );
            }
            for x in &b.insts {
                eprintln!(
                    "  {} writes {:?} reads {:?}",
                    x.name(),
                    x.writes.iter().map(|w| (w.0, w.1.0)).collect::<Vec<_>>(),
                    x.reads.iter().map(|w| (w.0, w.1.0)).collect::<Vec<_>>()
                );
            }
        };
        for i in [75, 76, 77, 78, 120, 127, 128, 129, 130] {
            show(i);
        }
    }
    /// The shadow program the scene runs (`CS_TraceShadowRays_Fullres`, wave64, one walk for both levels, an
    /// exit block with code after it) is replaced by one query with the instance mask its own test names.
    #[test]
    fn the_fullres_shadow_is_replaced_by_one_any_hit_query() {
        let Some(p) = program("4e816e1ef600ddcf") else {
            eprintln!("no container: skipped");
            return;
        };
        let regions = super::trace_regions(&p);
        assert_eq!(regions.len(), 1);
        let r = &regions[0];
        let roles = super::roles_for(&p, r, r.exits[0].1, true).expect("roles");
        eprintln!("roles {roles:?}");
        assert!(roles.any_hit);
        assert_eq!(roles.mask, 0xC0);
        let q = super::replace_traces(&p).expect("replaced");
        assert!(super::trace_regions(&q).is_empty());
        let queries = q
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| super::is_query(i.name()))
            .count();
        assert_eq!(queries, 1);
    }
}
