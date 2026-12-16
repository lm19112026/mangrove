//! Ray-traced reflections: the mapping from what Metal's ray query reports for a committed hit
//! (instance index, geometry index, primitive index, and for a pair node which triangle) to the pointers
//! the title's own code takes from its walk (a leaf pointer inside the bottom level, an instance pointer
//! inside the top level), so that everything the title reads after the walk (`global_load` at
//! `base + (ptr >> 3) * 64 + offset`: geometry index, primitive index, instance contribution, the leaf's own
//! vertices, the id nibbles, the instance matrix) reads GENUINE bytes of the exact BVH that
//! `rt_gpubuild` writes into title memory. The title's walk never runs over those structures; they are
//! only read at hit decode.
//!
//! # Pointers (see `rtbvh`)
//! A node pointer is `offset / 8 | type`. A hit record holds
//! * a leaf pointer relative to the BLAS base: type 0, or type 1 when the second triangle of a pair node
//!   was hit (the consumers pick the id nibble and the triple `(V1, V3, V2)` by that type);
//! * an instance pointer relative to the TLAS base: type 6.
//!
//! # Directories
//! * Bottom level: leaves are sorted by the builder, so the leaf of `(geometry, primitive)` is found by
//!   reading the leaf region (`header +12` leaves of 64 bytes from `header +52`; +48 `geometry << 8 | flags`,
//!   +52 primitive of the type-0 triangle, +56 of the type-1 triangle, -1 when single). [`LeafDirectory`]
//!   is that scan; [`LeafDirectory::flat`] is the GPU table a shader indexes by
//!   `prim_base[geometry] + primitive` (entry `0xFFFF_FFFF` = no leaf: a degenerate triangle the builder
//!   made type 7, which Metal never reports either).
//! * Top level: instance nodes sit in instance order from header byte 64, 128 bytes each (`LoadInstances`),
//!   so the instance pointer is a formula ([`instance_pointer`]); [`scan_instances`] checks it against the
//!   node's own +112 index.
//!
//! Metal's geometry index and primitive index count in the order of the descriptor the BLAS was built from,
//! which is the title's own order (the same descriptor feeds `rt_gpubuild`), so they equal the title's
//! `GeometryIndex` and primitive index.

use std::collections::HashMap;

use crate::rtbvh::{
    HEADER, INSTANCE, NODE, PAIR_FLAG, TYPE_INSTANCE, TYPE_TRIANGLE, TYPE_TRIANGLE1, pointer,
    rd_u32,
};

/// "No leaf" in a flat table.
pub const NO_LEAF: u32 = u32::MAX;

/// Why a structure cannot be read as a bottom level.
pub type Refusal = &'static str;

/// The leaf pointer of every `(geometry, primitive)` of one bottom-level structure.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LeafDirectory {
    map: HashMap<(u32, u32), u32>,
}

impl LeafDirectory {
    /// Reads the leaf region of a bottom-level structure's bytes. Refused when the header does not describe
    /// 64-byte triangle leaves inside `bytes`.
    pub fn scan(bytes: &[u8]) -> Result<Self, Refusal> {
        if bytes.len() < HEADER {
            return Err("no header");
        }
        if rd_u32(bytes, 0) & 0x8000_0000 == 0 {
            return Err("not a triangle structure (header +0 bit 31 clear)");
        }
        let leaves = rd_u32(bytes, 12) as usize;
        let first = rd_u32(bytes, 52) as usize;
        if first != HEADER {
            return Err("leaves do not start at 64");
        }
        if leaves
            .checked_mul(NODE)
            .and_then(|n| n.checked_add(first))
            .is_none_or(|end| end > bytes.len())
        {
            return Err("leaf region outside the structure");
        }
        let mut map = HashMap::new();
        for k in 0..leaves {
            let at = first + k * NODE;
            let word = rd_u32(bytes, at + 48);
            let (p0, p1) = (rd_u32(bytes, at + 52), rd_u32(bytes, at + 56));
            // A node that is not a triangle (id word 0) or an empty slot a pair left behind.
            if rd_u32(bytes, at + 60) == 0 || p0 == u32::MAX {
                continue;
            }
            let geometry = word >> 8;
            map.insert((geometry, p0), pointer(at, TYPE_TRIANGLE));
            if word & PAIR_FLAG != 0 && p1 != u32::MAX {
                map.insert((geometry, p1), pointer(at, TYPE_TRIANGLE1));
            }
        }
        Ok(Self { map })
    }

    /// The leaf pointer (relative to the structure's base) of a hit, `None` when no leaf holds it.
    pub fn leaf(&self, geometry: u32, primitive: u32) -> Option<u32> {
        self.map.get(&(geometry, primitive)).copied()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// The table a shader indexes: `prim_counts[g]` primitives for geometry `g`; entry
    /// `prim_base[g] + primitive` is the leaf pointer or [`NO_LEAF`]. Returns the table and each geometry's
    /// base. A leaf for a geometry or primitive outside the counts is a contradiction between the descriptor
    /// and the structure: refused.
    pub fn flat(&self, prim_counts: &[u32]) -> Result<(Vec<u32>, Vec<u32>), Refusal> {
        let mut base = Vec::with_capacity(prim_counts.len());
        let mut total = 0u32;
        for c in prim_counts {
            base.push(total);
            total = total.checked_add(*c).ok_or("table too large")?;
        }
        let mut table = vec![NO_LEAF; total as usize];
        for (&(g, p), &ptr) in &self.map {
            let g = g as usize;
            if g >= prim_counts.len() || p >= prim_counts[g] {
                return Err("a leaf names a geometry or primitive the descriptor does not have");
            }
            table[(base[g] + p) as usize] = ptr;
        }
        Ok((table, base))
    }
}

/// The instance pointer (relative to the top level's base) of instance `index`.
pub fn instance_pointer(index: u32) -> u32 {
    pointer(HEADER + index as usize * INSTANCE, TYPE_INSTANCE)
}

/// Checks a top-level structure's instance nodes against [`instance_pointer`]: node `k` must carry index
/// `k` at +112. Returns the number of instance nodes.
pub fn scan_instances(bytes: &[u8]) -> Result<usize, Refusal> {
    if bytes.len() < HEADER {
        return Err("no header");
    }
    if rd_u32(bytes, 0) & 0x8000_0000 != 0 {
        return Err("not an instance structure (header +0 bit 31 set)");
    }
    let n = rd_u32(bytes, 12) as usize;
    if n.checked_mul(INSTANCE)
        .and_then(|b| b.checked_add(HEADER))
        .is_none_or(|end| end > bytes.len())
    {
        return Err("instance region outside the structure");
    }
    for k in 0..n {
        if rd_u32(bytes, HEADER + k * INSTANCE + 112) != k as u32 {
            return Err("instance node out of order");
        }
    }
    Ok(n)
}

/// What the consumers need from a committed hit, as the title's walk would have left it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitPointers {
    /// Leaf pointer relative to the bottom level's base (type 0 or 1).
    pub leaf: u32,
    /// Instance pointer relative to the top level's base (type 6).
    pub instance: u32,
}

/// The pointers for Metal's committed hit.
pub fn hit_pointers(
    leaves: &LeafDirectory,
    instance_index: u32,
    geometry: u32,
    primitive: u32,
) -> Option<HitPointers> {
    Some(HitPointers {
        leaf: leaves.leaf(geometry, primitive)?,
        instance: instance_pointer(instance_index),
    })
}

// ------------------------------------------------------------------ region contracts

use crate::ir::{Exit, Program, Reg};
use crate::rtlower::TraceRegion;

/// What the reflection (and hit-point shadow) programs take from one traversal region, read from the code
/// around it: the family-specific half of the candidate loop (`rtcand`), which holds the generic emitter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionContract {
    /// The block the exits meet in, and whether it is the region's single exit target itself (no result phis).
    pub join: usize,
    pub direct: bool,
    /// Traversal sites in the region (2: top and bottom level; 1: the 64-bit walk's single site).
    pub sites: usize,
    /// The ray's extent register (the site's address list, ten dwords from its end): the hit distance.
    pub extent: Reg,
    /// Whether the code after the region reads the extent (a shadow-style consumer may only need the hit flag).
    pub extent_is_output: bool,
    /// The register the consumer decodes with `v_and_b32 _, 4, <reg>` (the title's hit record), if it has one.
    pub record: Option<Reg>,
    /// Every vector register the code after the region reads from it (EXEC left out).
    pub outputs: Vec<Reg>,
    /// Outputs that are phis of the loop header: carried from round to round (the title's hit state).
    pub carried: Vec<Reg>,
    /// Outputs the region fills from memory (`global_load*`): counters the title keeps next to the walk.
    pub from_memory: Vec<Reg>,
}

fn trivial(p: &Program, b: usize) -> bool {
    p.blocks[b].insts.iter().all(|i| i.name() == "s_branch")
}

/// The join of a region's exits (same cases as `rtlower::replace_traces` plus the mixed one), `direct` when the
/// single exit target is the join itself.
pub fn join_of(p: &Program, r: &TraceRegion) -> Result<(usize, bool), Refusal> {
    let targets: Vec<usize> = r.exits.iter().map(|e| e.1).collect();
    if targets.len() == 1 && !trivial(p, targets[0]) {
        return Ok((targets[0], true));
    }
    let mut joins = std::collections::BTreeSet::new();
    for &t in &targets {
        if trivial(p, t) {
            match p.blocks[t].exit {
                Exit::Jump(j) => joins.insert(j),
                _ => return Err("an exit that does not jump"),
            };
        } else {
            joins.insert(t);
        }
    }
    match joins.len() {
        1 => Ok((*joins.iter().next().unwrap(), false)),
        _ => Err("exits to different joins"),
    }
}

/// The contract of region `r` of `p`.
pub fn contract(p: &Program, r: &TraceRegion) -> Result<RegionContract, Refusal> {
    let (join, direct) = join_of(p, r)?;
    let needed = if direct {
        r.needed_direct(p)
    } else {
        r.needed_outputs(p, join)
    };
    let outputs: Vec<Reg> = needed
        .into_iter()
        .filter(|x| matches!(x, Reg::V(_)))
        .collect();
    let site = r
        .sites
        .first()
        .and_then(|&b| {
            p.blocks[b]
                .insts
                .iter()
                .find(|i| i.name().starts_with("image_bvh"))
        })
        .ok_or("no site")?;
    let crate::gfx10::Fields::Image { addr, .. } = &site.fields else {
        return Err("a site without its address");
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
        .ok_or("no extent in the site's address")?;
    let extent_is_output = outputs.contains(&extent);
    let record = outputs.iter().copied().find(|reg| {
        let Reg::V(n) = reg else { return false };
        // The decode sits in the join or a few blocks after it (program order).
        let blocks: Vec<usize> = (join..(join + 12).min(p.blocks.len())).collect();
        blocks.iter().any(|&b| {
            p.blocks[b].insts.iter().any(|i| {
                let t = i.machine.text(p.wave64);
                t.starts_with("v_and_b32 ") && t.contains(&format!(", 4, v{n}"))
            })
        })
    });
    let header = &p.blocks[r.header];
    let carried: Vec<Reg> = outputs
        .iter()
        .copied()
        .filter(|o| header.phis.iter().any(|ph| ph.reg == *o))
        .collect();
    let from_memory: Vec<Reg> = outputs
        .iter()
        .copied()
        .filter(|o| {
            r.blocks.iter().any(|&b| {
                p.blocks[b].insts.iter().any(|i| {
                    i.name().starts_with("global_load") && i.writes.iter().any(|w| w.0 == *o)
                })
            })
        })
        .collect();
    Ok(RegionContract {
        join,
        direct,
        sites: r.sites.len(),
        extent,
        extent_is_output,
        record,
        outputs,
        carried,
        from_memory,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rtbvh::{
        self, Format, Instance, Ray, TYPE_INSTANCE, Triangle, build_bottom, build_top, rd_f32,
    };

    /// Deterministic generator (no dependencies).
    fn rng(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32) / (1u64 << 24) as f32
    }

    /// Two geometries: a grid of quads (adjacent triangles that pair) and a soup.
    fn scene() -> (Vec<Triangle>, Vec<u32>) {
        let mut tris = Vec::new();
        let n = 12;
        let mut prim = 0;
        for y in 0..n {
            for x in 0..n {
                let (x0, y0) = (x as f32, y as f32);
                let (a, b, c, d) = (
                    [x0, y0, 0.0],
                    [x0 + 1.0, y0, 0.0],
                    [x0 + 1.0, y0 + 1.0, 0.0],
                    [x0, y0 + 1.0, 0.0],
                );
                for v in [[a, b, c], [a, c, d]] {
                    tris.push(Triangle {
                        v,
                        geometry: 0,
                        primitive: prim,
                    });
                    prim += 1;
                }
            }
        }
        let mut s = 7u64;
        for p in 0..200 {
            let o = [rng(&mut s) * 12.0, rng(&mut s) * 12.0, 1.0 + rng(&mut s)];
            let v = std::array::from_fn(|_| {
                [
                    o[0] + rng(&mut s) - 0.5,
                    o[1] + rng(&mut s) - 0.5,
                    o[2] + rng(&mut s) * 0.2,
                ]
            });
            tris.push(Triangle {
                v,
                geometry: 1 << 8 | 1,
                primitive: p,
            });
        }
        (tris, vec![(n * n * 2) as u32, 200])
    }

    #[test]
    fn every_triangle_has_a_leaf_that_holds_it_with_and_without_pairs() {
        let (tris, counts) = scene();
        for pairs in [false, true] {
            let built = build_bottom(
                Format {
                    box16: false,
                    pairs,
                },
                &tris,
            );
            let dir = LeafDirectory::scan(&built.bytes).unwrap();
            assert_eq!(dir.len(), tris.len(), "pairs {pairs}");
            let (table, base) = dir.flat(&counts).unwrap();
            assert_eq!(table.len(), (counts[0] + counts[1]) as usize);
            assert!(table.iter().all(|&e| e != NO_LEAF));
            let mut seconds = 0;
            for t in &tris {
                let g = t.geometry >> 8;
                let ptr = dir.leaf(g, t.primitive).unwrap();
                assert_eq!(table[(base[g as usize] + t.primitive) as usize], ptr);
                let at = (ptr & !7) as usize * 8;
                let second = ptr & 7 == TYPE_TRIANGLE1;
                seconds += usize::from(second);
                assert_eq!(rd_u32(&built.bytes, at + 48) >> 8, g);
                assert_eq!(
                    rd_u32(&built.bytes, at + if second { 56 } else { 52 }),
                    t.primitive
                );
                // The tested triple of the pointer's type is the triangle's own vertices (as a set).
                let v = |k: usize| -> [f32; 3] {
                    std::array::from_fn(|a| rd_f32(&built.bytes, at + k * 12 + a * 4))
                };
                let triple = if second {
                    [v(1), v(3), v(2)]
                } else {
                    [v(0), v(1), v(2)]
                };
                for corner in &t.v {
                    assert!(
                        triple.contains(corner),
                        "pairs {pairs} prim {}",
                        t.primitive
                    );
                }
            }
            assert_eq!(
                pairs,
                seconds > 0,
                "pairs {pairs}: second triangles {seconds}"
            );
        }
    }

    #[test]
    fn a_degenerate_triangle_has_no_leaf() {
        let mut tris = scene().0;
        tris[5].v = [[0.0; 3], [f32::NAN, 0.0, 0.0], [1.0; 3]];
        let built = build_bottom(Format::default(), &tris);
        let dir = LeafDirectory::scan(&built.bytes).unwrap();
        assert_eq!(dir.len(), tris.len() - 1);
        assert_eq!(dir.leaf(0, 5), None);
    }

    #[test]
    fn the_model_trace_agrees_with_the_mapping_through_a_top_level() {
        let (tris, counts) = scene();
        let fmt = Format {
            box16: false,
            pairs: true,
        };
        let bottom = build_bottom(fmt, &tris);
        let dir = LeafDirectory::scan(&bottom.bytes).unwrap();
        let base = 0x10_0000u64;
        let bounds = [0.0, 0.0, 0.0, 12.0, 12.0, 2.0];
        let mk = |tx: f32, id: u32, contribution: u32, mask: u8| Instance {
            object_to_world: [1.0, 0.0, 0.0, tx, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            id,
            mask,
            contribution,
            flags: 0,
            blas_base: base,
            blas_root: bottom.root(),
            blas_bounds: bounds,
        };
        let instances = [
            mk(0.0, 10, 100, 0xff),
            mk(20.0, 11, 200, 0xff),
            mk(40.0, 12, 300, 0x01),
        ];
        let top = build_top(fmt, &instances);
        assert_eq!(scan_instances(&top.bytes), Ok(3));
        let bottoms: HashMap<u64, &[u8]> = HashMap::from([(base, bottom.bytes.as_slice())]);
        let mut s = 99u64;
        let (mut hits, mut agree) = (0, 0);
        for _ in 0..3000 {
            let inst = (rng(&mut s) * 3.0) as usize % 3;
            let (x, y) = (
                instances[inst].object_to_world[3] + rng(&mut s) * 12.0,
                rng(&mut s) * 12.0,
            );
            let ray = Ray {
                origin: [x, y, 5.0],
                dir: [0.0, 0.0, -1.0],
                tmax: 100.0,
            };
            let Some(h) = rtbvh::trace(&top.bytes, &bottoms, &ray, 0xff, false).unwrap() else {
                continue;
            };
            hits += 1;
            // `Hit.instance` is the instance id; recover the index from it (10 + index).
            let index = h.instance - 10;
            let p = hit_pointers(&dir, index, h.geometry, h.primitive).unwrap();
            assert_eq!(p.instance & 7, TYPE_INSTANCE);
            let at = (p.instance & !7) as usize * 8;
            assert_eq!(rd_u32(&top.bytes, at + 48) & 0xff_ffff, h.instance);
            assert_eq!(rd_u32(&top.bytes, at + 52) & 0xff_ffff, 100 * (index + 1));
            assert_eq!(rd_u32(&top.bytes, at + 112), index);
            let lat = (p.leaf & !7) as usize * 8;
            let second = p.leaf & 7 == TYPE_TRIANGLE1;
            assert_eq!(rd_u32(&bottom.bytes, lat + 48) >> 8, h.geometry);
            assert_eq!(
                rd_u32(&bottom.bytes, lat + if second { 56 } else { 52 }),
                h.primitive
            );
            assert!(h.primitive < counts[h.geometry as usize]);
            agree += 1;
        }
        assert!(hits > 1000, "{hits}");
        assert_eq!(hits, agree);
    }

    #[test]
    fn refuses_what_is_not_a_bottom_level() {
        let (tris, _) = scene();
        let bottom = build_bottom(Format::default(), &tris);
        assert!(scan_instances(&bottom.bytes).is_err());
        assert!(LeafDirectory::scan(&bottom.bytes[..100]).is_err());
        let top = build_top(Format::default(), &[]);
        assert!(LeafDirectory::scan(&top.bytes).is_err());
        // A table smaller than the structure's geometries is a contradiction.
        let dir = LeafDirectory::scan(&bottom.bytes).unwrap();
        assert!(dir.flat(&[10, 10]).is_err());
    }

    fn program(hash: &str) -> Option<crate::ir::Program> {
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
        crate::ir::build(&n.code, n.wave64, n.vgprs).ok()
    }

    /// The eight reflection trace programs: every region has a contract.
    #[test]
    fn every_reflection_region_has_a_contract() {
        let programs = [
            ("0fa0a1fcb90a8d21", "VBuffer_ShaderBinning", 3),
            ("381ef16494cc782d", "VBuffer_ShaderBinning_WithFar", 7),
            ("08e50a381bf0a55d", "VBuffer_RayBinning_Shared", 3),
            ("8e5d070d8d4793ea", "VBuffer_RayBinning_Shared_WithFar", 7),
            ("41d9434155880e8a", "VBuffer_RayBinning_Mixed", 3),
            ("6d7fe7745ab9c6d8", "VBuffer_RayBinning_Mixed_WithFar", 7),
            ("51ada146938b49a2", "RaytraceShadows_Shared", 3),
            ("0873f80dd84a3c5c", "RaytraceShadows_Mixed", 3),
        ];
        let mut report = String::new();
        let mut seen = 0;
        let mut recordless = 0;
        for (hash, name, regions) in programs {
            let Some(p) = program(hash) else {
                eprintln!("no container for {name}: skipped");
                continue;
            };
            seen += 1;
            let found = crate::rtlower::trace_regions(&p);
            assert_eq!(found.len(), regions, "{name}");
            for (k, r) in found.iter().enumerate() {
                let c = contract(&p, r).unwrap_or_else(|e| panic!("{name} region {k}: {e}"));
                // A region without the `v_and 4` decode is reported (the far variants' sphere region): the
                // contract's `record` is then `None` and the emitter must name the record another way.
                recordless += usize::from(c.record.is_none());
                assert!(c.sites == 1 || c.sites == 2, "{name} region {k}");
                report += &format!(
                    "{name} region {k}: sites {} join b{}{} extent {:?} (output {}) record {:?} outputs {:?} carried {:?} from_memory {:?}\n",
                    c.sites,
                    c.join,
                    if c.direct { " direct" } else { "" },
                    c.extent,
                    c.extent_is_output,
                    c.record,
                    c.outputs,
                    c.carried,
                    c.from_memory
                );
            }
        }
        eprintln!("{report}");
        if let Ok(path) = std::env::var("TARPON_RT_REPORT") {
            std::fs::write(path, report).unwrap();
        }
        assert!(
            seen == 0 || recordless <= 8,
            "{recordless} regions without a record decode"
        );
    }

    /// Prints a whole program's ISA by block (`TARPON_RT_DUMP=<hash>`, containers as in the rtlower tests).
    #[test]
    fn dump_program() {
        let Ok(hash) = std::env::var("TARPON_RT_DUMP") else {
            return;
        };
        let dir = std::env::var("TARPON_RT_CONTAINERS").unwrap_or_else(|_| {
            format!(
                "{}/Library/Caches/tarpon-captures/rtcap1/containers",
                std::env::var("HOME").unwrap_or_default()
            )
        });
        let Ok(bytes) = std::fs::read(format!("{dir}/{hash}.cdxil")) else {
            return;
        };
        let c = crate::Container::parse(&bytes).unwrap();
        let part = c
            .part(crate::FourCC::DXIL)
            .or(c.part(crate::FourCC::ACCC))
            .unwrap();
        let n = crate::native_programs(part.data)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let p = crate::ir::build(&n.code, n.wave64, n.vgprs).unwrap();
        for (b, blk) in p.blocks.iter().enumerate() {
            eprintln!(
                "## b{b} off {:#x} preds {:?} exit {:?}",
                blk.offset, blk.preds, blk.exit
            );
            for i in &blk.insts {
                eprintln!("   {}", i.machine.text(p.wave64));
            }
        }
    }
}
