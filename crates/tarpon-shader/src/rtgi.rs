//! Ray-traced global illumination and probe traces: analysis of the title's GI programs
//! (screen probes, irradiance cache, deferred gather, PPR) and their lowering onto ray queries.
//! Kept apart from `rtlower` (shadows) so the families can be merged independently.

use crate::ir::{Program, Reg};
use crate::rtlower::{Refusal, Roles, TraceRegion, cull_of, instance_mask};

/// Roles for a traversal whose result the code after it only tests for zero: the probe visibility trace
/// (`CS_IrradianceCache_ShadowTrace`) keeps the nearest hit's leaf pointer in one register and then asks
/// `v == 0` (lit or not). Nothing else leaves the region (not even the hit distance), so the first hit is as
/// good as the nearest one: an any-hit query that sets the record non-zero on a hit. Refused when the region
/// does an alpha test of its own (texture samples or buffer loads in the walk) or anything else leaves it.
pub fn roles_visibility(
    p: &Program,
    r: &TraceRegion,
    join: usize,
    direct: bool,
) -> Result<Roles, Refusal> {
    let needed: Vec<Reg> = if direct {
        r.needed_direct(p)
    } else {
        r.needed_outputs(p, join)
    };
    let exec_ok = |x: &Reg| matches!(x, Reg::S(126)) || (direct && matches!(x, Reg::S(127)));
    if needed
        .iter()
        .any(|x| !matches!(x, Reg::V(_)) && !exec_ok(x))
    {
        return Err("a scalar register leaves the region");
    }
    let walk = |pre: &str| {
        r.blocks
            .iter()
            .flat_map(|&b| &p.blocks[b].insts)
            .any(|i| i.name().starts_with(pre))
    };
    if walk("image_sample") || walk("buffer_load") || walk("s_buffer_load") {
        return Err("a walk that reads textures or buffers (an alpha test of its own)");
    }
    let vgprs: Vec<Reg> = needed
        .iter()
        .copied()
        .filter(|x| matches!(x, Reg::V(_)))
        .collect();
    let [Reg::V(n)] = vgprs[..] else {
        return Err("more or fewer than one register leaves the region");
    };
    let record = Reg::V(n);
    // The consumer only compares the record with zero.
    let zero_test = p.blocks[join].insts.iter().any(|i| {
        let t = i.machine.text(p.wave64);
        (t.starts_with("v_cmp_eq_u32 ") || t.starts_with("v_cmp_ne_u32 "))
            && t.ends_with(&format!(", 0, v{n}"))
    });
    if !zero_test {
        return Err("the code after the region does more than test the record for zero");
    }
    // The ray's extent register the site passes (the query writes it, nothing reads it).
    let site = r.sites.first().and_then(|&b| {
        p.blocks[b]
            .insts
            .iter()
            .find(|i| i.name().starts_with("image_bvh") && !crate::rtlower::is_query(i.name()))
    });
    let extent = site
        .and_then(|i| {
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
        })
        .map(Reg::V)
        .ok_or("no extent register")?;
    if extent == record {
        return Err("the record is the extent");
    }
    Ok(Roles {
        record,
        distance: extent,
        any_hit: true,
        extras: Vec::new(),
        mask: instance_mask(p, r)?,
        cull: cull_of(p, r),
    })
}

// ---------------------------------------------------------------- single-site node answers

/// What a candidate-loop node query answers for one Metal candidate (`rtcand::NODE`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Answer {
    /// A box node whose only child is this pointer (an instance pointer relative to the top level's base, or a
    /// leaf pointer relative to the bottom level's).
    Box(u32),
    /// A triangle node: `t * den, den, u * den, v * den` with `den` +1.0 front, -1.0 back (the walk's cull test
    /// multiplies the sign).
    Triangle { t: f32, den: f32, u: f32, v: f32 },
    /// Anything else the walk asks about: nothing there.
    Nothing,
}

/// A Metal candidate with the pointers `rtrefl` maps it to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub front: bool,
    pub instance_ptr: u32,
    pub leaf_ptr: u32,
}

/// The addresses the walk asks nodes by: base plus `(ptr & !7) * 8` (the site's address operands are
/// `(base >> 8) << 5` plus the pointer, in 8-byte units).
pub fn node_address(base: u64, ptr: u32) -> u64 {
    base + u64::from(ptr & !7) * 8
}

/// The answer of ONE intersection site that serves both levels: the walk keeps no level flag the site could
/// read, but the address it asks about is unambiguous (a structure's root sits at its own base, and the two
/// bases differ): the top level's root gives the box holding the candidate's instance, the candidate's bottom
/// root the box holding its leaf, the leaf itself the triangle. `tlas_root`, `blas_root` and `leaf` are the
/// addresses of those nodes ([`node_address`]).
pub fn single_site_answer(
    asked: u64,
    tlas_root: u64,
    blas_root: u64,
    leaf: u64,
    c: &Candidate,
) -> Answer {
    if asked == tlas_root {
        Answer::Box(c.instance_ptr)
    } else if asked == blas_root {
        Answer::Box(c.leaf_ptr)
    } else if asked == leaf {
        let den = if c.front { 1.0 } else { -1.0 };
        Answer::Triangle {
            t: c.t * den,
            den,
            u: c.u * den,
            v: c.v * den,
        }
    } else {
        Answer::Nothing
    }
}

/// The barycentrics a triangle node's result carries for Metal's candidate: Metal reports the weights `(w1, w2)`
/// of the ORIGINAL triangle's vertices 1 and 2; the title's leaf code reads the weights `(u, v)` of the second
/// and third vertex of the TESTED triple (V0 V1 V2 for type 0, V1 V3 V2 for the second triangle of a pair) and
/// maps them back through the leaf's id nibble (`I | J << 2`: which triple weight is the original's vertex 1
/// and vertex 2). So the node answer has to be the inverse: put `w1` at triple index `I`, `w2` at `J` and the
/// rest at the third; the result is the weights at indices 1 and 2. A plain triangle (nibble 9: I = 1, J = 2)
/// maps to itself.
pub fn triple_barycentrics(nibble: u32, w1: f32, w2: f32) -> (f32, f32) {
    let (i, j) = ((nibble & 3) as usize, ((nibble >> 2) & 3) as usize);
    let mut x = [0.0f32; 3];
    let k = 3 - i - j;
    x[i] = w1;
    x[j] = w2;
    x[k] = 1.0 - w1 - w2;
    (x[1], x[2])
}

/// The id nibble of a triangle node's leaf pointer type (`ptr & 7`: 0 first triangle, 1 second) read from the
/// node's id word (+60).
pub fn leaf_nibble(id_word: u32, pointer_type: u32) -> u32 {
    (id_word >> (8 * pointer_type)) & 0xf
}

#[cfg(test)]
mod tests {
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

    /// The probe shadow trace is replaced by one any-hit query (nothing but "was anything hit" leaves it).
    #[test]
    fn the_probe_shadow_trace_is_replaced_by_one_any_hit_query() {
        for (hash, regions) in [("5f13c9550dc4ab39", 1usize)] {
            let Some(p) = program(hash) else {
                eprintln!("no container: skipped");
                return;
            };
            assert_eq!(crate::rtlower::trace_regions(&p).len(), regions);
            let q = crate::rtlower::replace_traces(&p).expect("replaced");
            assert!(crate::rtlower::trace_regions(&q).is_empty());
            let queries: Vec<_> = q
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| crate::rtlower::is_query(i.name()))
                .collect();
            assert_eq!(queries.len(), regions);
            assert!(
                queries
                    .iter()
                    .all(|i| crate::rtlower::query_any_hit(i.name()))
            );
            assert!(
                !q.blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| i.name().starts_with("image_bvh")
                        && !crate::rtlower::is_query(i.name()))
            );
            crate::structure::structure(&q).expect("structured");
            for (b, blk) in q.blocks.iter().enumerate() {
                for &pr in &blk.preds {
                    assert!(q.blocks[pr].exit.successors().contains(&b));
                }
                for s in blk.exit.successors() {
                    assert!(q.blocks[s].preds.contains(&b));
                }
                for ph in &blk.phis {
                    assert_eq!(ph.args.len(), blk.preds.len());
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    /// The probe shadow program translates with the query, through Apple's converter when it loads.
    #[test]
    fn the_probe_shadow_program_translates_with_a_ray_query() {
        crate::rtlower::tests::translates_with_a_ray_query("5f13c9550dc4ab39");
    }

    /// The query carries the register the walk's base address is in, so the translation can pick the bound top level.
    #[test]
    fn the_query_carries_the_walks_base_address() {
        let Some(p) = program("5f13c9550dc4ab39") else {
            return;
        };
        let q = crate::rtlower::replace_traces(&p).expect("replaced");
        let query = q
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| crate::rtlower::is_query(i.name()))
            .expect("a query");
        eprintln!(
            "query reads {:?}",
            query.reads.iter().map(|r| r.0).collect::<Vec<_>>()
        );
        // v25: `v_lshlrev_b64 v[38:39], 5, v[25:26]` is the walk's node address.
        assert!(
            query.reads.iter().any(|r| r.0 == Reg::V(25)),
            "the base register is read"
        );
    }

    #[test]
    fn the_slot_index_is_one_function_of_the_address() {
        use crate::emit::{TLAS_VIEW_COUNT, tlas_slot_index, tlas_slot_index_of_base};
        for va in [
            0x1_0000_0000u64,
            0xf_2e30_0000,
            0x76_2000_0000,
            0xff_ffff_ff00,
            0x123_4567_8900,
        ] {
            let va = va & !0xff;
            assert_eq!(
                tlas_slot_index(va & 0xff_ffff_ffff),
                tlas_slot_index_of_base((va >> 8) as u32)
            );
            assert!(tlas_slot_index(va) < TLAS_VIEW_COUNT);
        }
    }

    /// Every GI program lowers through the candidate loop (`rtcand::lower_candidates`) once it exists: the title's
    /// own walk then runs on the virtual tree of each Metal candidate. Until its emitter lands the test only reports.
    #[test]
    fn every_gi_program_lowers_through_the_candidate_loop() {
        let Ok(text) = std::fs::read_to_string(std::env::var("TARPON_RT_PROGRAM_LIST").unwrap_or_default()) else {
            return;
        };
        let list: String = text
            .lines()
            .filter(|l| l.contains("name=indirect"))
            .filter_map(|l| l.split_whitespace().next())
            .collect::<Vec<_>>()
            .join(" ");
        let (mut ok, mut skipped) = (0, 0);
        let mut refused: std::collections::BTreeMap<&str, usize> = Default::default();
        for hash in list.split_whitespace() {
            let Some(p) = program(hash) else { continue };
            let regions = crate::rtlower::trace_regions(&p).len();
            let q = match crate::rtcand::lower_candidates(&p) {
                Ok(q) => q,
                Err(e) if e.contains("not implemented") => {
                    skipped += 1;
                    continue;
                }
                Err(e) => {
                    if std::env::var_os("TARPON_RT_GI_STRICT").is_some() {
                        panic!("{hash}: {e}");
                    }
                    *refused.entry(e).or_default() += 1;
                    continue;
                }
            };
            assert!(
                crate::rtlower::trace_regions(&q).is_empty(),
                "{hash}: a walk is left"
            );
            let begins = q
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .filter(|i| i.name().starts_with(crate::rtcand::BEGIN))
                .count();
            assert_eq!(begins, regions, "{hash}: one begin per walk");
            crate::structure::structure(&q).unwrap_or_else(|e| panic!("{hash}: {e:?}"));
            for (b, blk) in q.blocks.iter().enumerate() {
                for &pr in &blk.preds {
                    assert!(
                        q.blocks[pr].exit.successors().contains(&b),
                        "{hash}: b{pr} -> b{b}"
                    );
                }
                for s in blk.exit.successors() {
                    assert!(
                        q.blocks[s].preds.contains(&b),
                        "{hash}: b{s} lacks pred b{b}"
                    );
                }
                for ph in &blk.phis {
                    assert_eq!(ph.args.len(), blk.preds.len(), "{hash}: phi arity");
                }
            }
            ok += 1;
        }
        eprintln!(
            "candidate loop: {ok} GI programs lowered, {skipped} waiting for the emitter, refused: {refused:?}"
        );
    }

    /// The single-site answers reproduce the title's hit decode: for every candidate of a scene (in any order,
    /// with an alpha test deciding which are accepted) the walk's reads of REAL node bytes give the geometry,
    /// primitive, instance id and contribution Metal reported, and the nearest accepted candidate is the
    /// brute-force result. This is the contract the candidate loop's NODE op has to meet.
    #[test]
    fn single_site_answers_reproduce_the_title_walks_decode() {
        use super::{Answer, Candidate, node_address, single_site_answer};
        use crate::rtbvh::{
            self, Format, Instance, Triangle, build_bottom, build_top, rd_f32, rd_u32,
        };
        use crate::rtrefl::{LeafDirectory, hit_pointers};
        use std::collections::HashMap;
        // One alpha-tested layer grid (2 geometries: a grid and a soup), three instances.
        let mut tris = Vec::new();
        let mut prim = 0;
        for z in 0..6 {
            for x in 0..6 {
                let (x0, z0) = (x as f32, z as f32);
                let (a, b, c, d) = (
                    [x0, 0.0, z0],
                    [x0 + 1.0, 0.0, z0],
                    [x0, 0.0, z0 + 1.0],
                    [x0 + 1.0, 0.0, z0 + 1.0],
                );
                for v in [[a, b, c], [b, d, c]] {
                    tris.push(Triangle {
                        v,
                        geometry: 0,
                        primitive: prim,
                    });
                    prim += 1;
                }
            }
        }
        for p in 0..40u32 {
            let (cx, cz) = ((p * 7 % 11) as f32 * 0.5, (p * 5 % 11) as f32 * 0.5);
            tris.push(Triangle {
                v: [[cx, 0.4, cz], [cx + 0.4, 0.4, cz], [cx, 0.4, cz + 0.4]],
                geometry: 1 << 8 | 1,
                primitive: p,
            });
        }
        let fmt = Format {
            box16: false,
            pairs: true,
        };
        let bottom = build_bottom(fmt, &tris);
        let leaves = LeafDirectory::scan(&bottom.bytes).unwrap();
        let (blas_base, top_base) = (0x10_0000u64, 0x80_0000u64);
        let bounds: rtbvh::Box3 = std::array::from_fn(|k| rd_f32(&bottom.bytes, 16 + k * 4));
        let ys = [3.0f32, 2.0, 1.0];
        let insts: Vec<Instance> = ys
            .iter()
            .enumerate()
            .map(|(k, &y)| Instance {
                object_to_world: [
                    1.0,
                    0.0,
                    0.0,
                    0.17 * k as f32,
                    0.0,
                    1.0,
                    0.0,
                    y,
                    0.0,
                    0.0,
                    1.0,
                    0.0,
                ],
                id: 1 + k as u32,
                mask: 0xff,
                contribution: 100 * (k as u32 + 1),
                flags: 0,
                blas_base,
                blas_root: bottom.root(),
                blas_bounds: bounds,
            })
            .collect();
        let top = build_top(fmt, &insts);
        let bottoms: HashMap<u64, &[u8]> = HashMap::from([(blas_base, bottom.bytes.as_slice())]);
        let alpha = |p: [f32; 3]| (p[0] * 2.71 + p[2] * 1.93 + 0.37 * p[1]).fract().abs();
        let (mut rays, mut rejected_first, mut checked) = (0, 0, 0);
        let mut seed = 5u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / (1u64 << 24) as f32
        };
        for _ in 0..600 {
            let o = [0.2 + next() * 5.6, 10.0, 0.2 + next() * 5.6];
            let d = [0.0f32, -1.0, 0.0];
            // Every candidate: each instance's triangles the ray crosses (brute force), with the pointers.
            let mut cands: Vec<(Candidate, u32, u32, u32, u32)> = Vec::new();
            let mut ambiguous = false;
            for (k, i) in insts.iter().enumerate() {
                for t in &tris {
                    let w = t.v.map(|p| {
                        [
                            p[0] + i.object_to_world[3],
                            p[1] + i.object_to_world[7],
                            p[2],
                        ]
                    });
                    // Vertical ray: barycentric in xz, t from y.
                    let (e1, e2) = (
                        [w[1][0] - w[0][0], w[1][2] - w[0][2]],
                        [w[2][0] - w[0][0], w[2][2] - w[0][2]],
                    );
                    let det = e1[0] * e2[1] - e1[1] * e2[0];
                    if det.abs() < 1e-9 {
                        continue;
                    }
                    let s = [o[0] - w[0][0], o[2] - w[0][2]];
                    let u = (s[0] * e2[1] - s[1] * e2[0]) / det;
                    let v = (e1[0] * s[1] - e1[1] * s[0]) / det;
                    let margin = u.min(v).min(1.0 - u - v);
                    if margin.abs() < 0.01 {
                        ambiguous = true;
                    }
                    if margin <= 0.0 {
                        continue;
                    }
                    let y = w[0][1] + u * (w[1][1] - w[0][1]) + v * (w[2][1] - w[0][1]);
                    let tt = o[1] - y;
                    let p = hit_pointers(&leaves, k as u32, t.geometry >> 8, t.primitive).unwrap();
                    cands.push((
                        Candidate {
                            t: tt,
                            u,
                            v,
                            front: det < 0.0,
                            instance_ptr: p.instance,
                            leaf_ptr: p.leaf,
                        },
                        k as u32,
                        t.geometry >> 8,
                        t.primitive,
                        0,
                    ));
                }
            }
            if cands.is_empty() || ambiguous {
                continue;
            }
            // Metal's order is not the distance order: shuffle.
            for i in (1..cands.len()).rev() {
                let j = (next() * (i + 1) as f32) as usize % (i + 1);
                cands.swap(i, j);
            }
            // The walk fed by the single-site answers, a candidate at a time; nearer accepted hits shrink the extent.
            let tlas_root = node_address(top_base, rd_u32(&top.bytes, 48));
            let mut best: Option<(f32, u32, u32, u32, u32)> = None;
            let mut first_rejected = false;
            let mut order = 0;
            for (c, inst, geom, prim, _) in &cands {
                if best.is_some_and(|b| c.t >= b.0) {
                    continue;
                }
                // 1. the walk asks the top level's root
                let blas_root_ptr_at = |ip: u32| node_address(top_base, ip);
                let Answer::Box(ip) = single_site_answer(tlas_root, tlas_root, 0, 0, c) else {
                    panic!("top box")
                };
                // The instance node's real bytes.
                let at = (blas_root_ptr_at(ip) - top_base) as usize;
                assert_eq!(rd_u32(&top.bytes, at + 112), *inst);
                let id = rd_u32(&top.bytes, at + 48) & 0xff_ffff;
                let contribution = rd_u32(&top.bytes, at + 52) & 0xff_ffff;
                let blas_root = node_address(blas_base, rd_u32(&top.bytes, at + 56) & 0x3fff_ffff);
                // 2. the bottom level's root
                let leaf_ptr = match single_site_answer(blas_root, tlas_root, blas_root, 0, c) {
                    Answer::Box(l) => l,
                    other => panic!("bottom box {other:?}"),
                };
                // 3. the leaf
                let leaf = node_address(blas_base, leaf_ptr);
                let Answer::Triangle { t, den, .. } =
                    single_site_answer(leaf, tlas_root, blas_root, leaf, c)
                else {
                    panic!("leaf")
                };
                assert_eq!(den > 0.0, c.front);
                assert!((t / den - c.t).abs() < 1e-6);
                // The title's decode of the leaf.
                let lat = (leaf - blas_base) as usize;
                let g = rd_u32(&bottom.bytes, lat + 48) >> 8;
                let second = leaf_ptr & 7 == rtbvh::TYPE_TRIANGLE1;
                let p = rd_u32(&bottom.bytes, lat + if second { 56 } else { 52 });
                assert_eq!(
                    (g, p, id),
                    (*geom, *prim, 1 + *inst),
                    "decoded from real bytes"
                );
                assert_eq!(contribution, 100 * (inst + 1));
                checked += 1;
                // The alpha test of the (instance-dependent) leaf code: the first two layers are alpha tested.
                let pos = [o[0], o[1] - c.t, o[2]];
                let accepted = *inst >= 2 || alpha(pos) >= 0.125;
                if !accepted {
                    if best.is_none() {
                        first_rejected = true;
                    }
                    continue;
                }
                order += 1;
                if best.is_none_or(|b| c.t < b.0) {
                    best = Some((c.t, id, g, p, contribution));
                }
            }
            let _ = order;
            // Brute force: nearest accepted candidate.
            let want = cands
                .iter()
                .filter(|(c, inst, ..)| *inst >= 2 || alpha([o[0], o[1] - c.t, o[2]]) >= 0.125)
                .min_by(|a, b| a.0.t.total_cmp(&b.0.t));
            match (best, want) {
                (None, None) => {}
                (Some(b), Some(w)) => {
                    assert!((b.0 - w.0.t).abs() < 1e-5, "{b:?} vs {:?}", w.0);
                    assert_eq!((b.2, b.3), (w.2, w.3));
                }
                (b, w) => panic!("walk {b:?} brute force {w:?}"),
            }
            rays += 1;
            rejected_first += usize::from(first_rejected);
            // The title's own model agrees on the OPAQUE scene (no alpha): same nearest hit.
            let model = rtbvh::trace(
                &top.bytes,
                &bottoms,
                &rtbvh::Ray {
                    origin: o,
                    dir: d,
                    tmax: 100.0,
                },
                0xff,
                false,
            )
            .unwrap();
            let nearest = cands.iter().min_by(|a, b| a.0.t.total_cmp(&b.0.t));
            assert_eq!(model.is_some(), nearest.is_some());
            if let (Some(m), Some(n)) = (model, nearest) {
                assert!(
                    (m.t - n.0.t).abs() < 1e-4,
                    "model {m:?} brute {:?} ray {o:?} cands {:?}",
                    n.0,
                    cands
                        .iter()
                        .map(|c| (c.0.t, c.1, c.2, c.3))
                        .collect::<Vec<_>>()
                );
            }
        }
        eprintln!(
            "{rays} rays, {checked} candidates decoded from real bytes, {rejected_first} rays whose nearest candidate the alpha test rejected"
        );
        assert!(rays > 500 && rejected_first > 20);
    }

    /// `emit::rt_query_check` (what the host asks) for every GI container: the verdict by program.
    #[test]
    fn the_host_check_of_every_gi_program() {
        let Ok(text) = std::fs::read_to_string(std::env::var("TARPON_RT_PROGRAM_LIST").unwrap_or_default()) else {
            return;
        };
        let dir = format!(
            "{}/Library/Caches/tarpon-captures/rtcap1/containers",
            std::env::var("HOME").unwrap_or_default()
        );
        let (mut ok, mut total) = (0, 0);
        for l in text.lines().filter(|l| l.contains("name=indirect")) {
            let hash = l.split_whitespace().next().unwrap();
            let Ok(bytes) = std::fs::read(format!("{dir}/{hash}.cdxil")) else {
                continue;
            };
            total += 1;
            match crate::emit::rt_query_check(&bytes) {
                Ok(()) => ok += 1,
                Err(e) => eprintln!("{hash}: refused: {e}"),
            }
        }
        eprintln!("host check: {ok} of {total} GI programs");
    }

    /// Pair nodes: for both triangles of every pair (and the unpaired ones), a point of the original triangle with
    /// known weights `(w1, w2)` has, in the node's tested triple (read from the node's real vertices), exactly the
    /// weights `triple_barycentrics` gives from the leaf's nibble. Also: the title's pair rules (type 1 tests
    /// (V1, V3, V2)) hold on rtbvh's bytes, so Metal's candidate maps to the right leaf pointer type.
    #[test]
    fn pair_nodes_map_metals_barycentrics_into_the_tested_triple() {
        use super::{leaf_nibble, triple_barycentrics};
        use crate::rtbvh::{Format, TYPE_TRIANGLE1, Triangle, build_bottom, rd_f32, rd_u32};
        use crate::rtrefl::LeafDirectory;
        let mut tris = Vec::new();
        let mut prim = 0;
        for z in 0..5 {
            for x in 0..5 {
                let (x0, z0) = (x as f32, z as f32);
                let (a, b, c, d) = (
                    [x0, 0.0, z0],
                    [x0 + 1.0, 0.0, z0],
                    [x0, 0.0, z0 + 1.0],
                    [x0 + 1.0, 0.0, z0 + 1.0],
                );
                // Two windings of the quad split, so rotations other than 0 occur.
                let pair = if (x + z) % 2 == 0 {
                    [[a, b, c], [b, d, c]]
                } else {
                    [[a, b, d], [a, d, c]]
                };
                for v in pair {
                    tris.push(Triangle {
                        v,
                        geometry: 0,
                        primitive: prim,
                    });
                    prim += 1;
                }
            }
        }
        let built = build_bottom(
            Format {
                box16: false,
                pairs: true,
            },
            &tris,
        );
        let dir = LeafDirectory::scan(&built.bytes).unwrap();
        let (mut checked, mut seconds, mut rotated) = (0, 0, 0);
        let mut seed = 3u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / (1u64 << 24) as f32
        };
        for t in &tris {
            let ptr = dir.leaf(t.geometry >> 8, t.primitive).unwrap();
            let at = (ptr & !7) as usize * 8;
            let ty = ptr & 7;
            let v = |k: usize| -> [f32; 3] {
                [
                    rd_f32(&built.bytes, at + k * 12),
                    rd_f32(&built.bytes, at + k * 12 + 4),
                    rd_f32(&built.bytes, at + k * 12 + 8),
                ]
            };
            let triple = if ty == TYPE_TRIANGLE1 {
                [v(1), v(3), v(2)]
            } else {
                [v(0), v(1), v(2)]
            };
            seconds += usize::from(ty == TYPE_TRIANGLE1);
            // The triple is the original triangle's vertices in some rotation.
            let rot = (0..3)
                .find(|r| (0..3).all(|k| triple[k] == t.v[(r + k) % 3]))
                .expect("a rotation of the original");
            rotated += usize::from(rot != 0);
            let nib = leaf_nibble(rd_u32(&built.bytes, at + 60), ty);
            for _ in 0..8 {
                let (w1, w2) = (next() * 0.5, next() * 0.5);
                let p: [f32; 3] = std::array::from_fn(|a| {
                    t.v[0][a] + w1 * (t.v[1][a] - t.v[0][a]) + w2 * (t.v[2][a] - t.v[0][a])
                });
                // Weights of `p` in the triple: p = T0 + u (T1 - T0) + v (T2 - T0), solved in the xz plane
                // (the triangles lie in y = 0).
                let (e1, e2) = (
                    [triple[1][0] - triple[0][0], triple[1][2] - triple[0][2]],
                    [triple[2][0] - triple[0][0], triple[2][2] - triple[0][2]],
                );
                let det = e1[0] * e2[1] - e1[1] * e2[0];
                let s = [p[0] - triple[0][0], p[2] - triple[0][2]];
                let u = (s[0] * e2[1] - s[1] * e2[0]) / det;
                let vv = (e1[0] * s[1] - e1[1] * s[0]) / det;
                let (gu, gv) = triple_barycentrics(nib, w1, w2);
                assert!(
                    (gu - u).abs() < 1e-4 && (gv - vv).abs() < 1e-4,
                    "prim {} type {ty} rot {rot} nibble {nib:#x}: ({gu}, {gv}) vs ({u}, {vv})",
                    t.primitive
                );
                checked += 1;
            }
        }
        eprintln!("pairs: {checked} points, {seconds} second triangles, {rotated} rotated triples");
        assert!(seconds > 20 && rotated > 10);
        assert_eq!(
            triple_barycentrics(9, 0.2, 0.3),
            (0.2, 0.3),
            "a plain triangle maps to itself"
        );
    }

    /// Per program and region: block count, instance mask, cull, sites (`TARPON_RT_LIST=<file of hashes>`).
    #[test]
    fn survey_regions() {
        let Ok(list) = std::env::var("TARPON_RT_LIST") else {
            return;
        };
        for hash in std::fs::read_to_string(list).unwrap().split_whitespace() {
            let Some(p) = program(hash) else { continue };
            let mut line = format!("{hash}:");
            for r in crate::rtlower::trace_regions(&p) {
                let count = |pre: &str| {
                    r.blocks
                        .iter()
                        .flat_map(|&b| &p.blocks[b].insts)
                        .filter(|i| i.name().starts_with(pre))
                        .count()
                };
                line += &format!(
                    " [samp {} bufld {} gld {} gst {} bst {}]",
                    count("image_sample"),
                    count("buffer_load"),
                    count("global_load"),
                    count("global_store"),
                    count("buffer_store")
                );
                line += &format!(
                    " [{} blk, {} sites, {} exits, mask {:?}, cull {}]",
                    r.blocks.len(),
                    r.sites.len(),
                    r.exits.len(),
                    crate::rtlower::instance_mask(&p, &r),
                    crate::rtlower::cull_of(&p, &r)
                );
            }
            eprintln!("{line}");
        }
    }

    /// Writes a whole program's blocks (ISA text, edges) to `TARPON_RT_GI_OUT`: `TARPON_RT_DUMP=<hash>`.
    #[test]
    fn dump_program() {
        let (Ok(hash), Ok(out)) = (
            std::env::var("TARPON_RT_DUMP"),
            std::env::var("TARPON_RT_GI_OUT"),
        ) else {
            return;
        };
        let Some(p) = program(&hash) else { return };
        let mut s = String::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            s += &format!(
                "## b{b} off {:#x} preds {:?} exit {:?} phis {:?}\n",
                blk.offset,
                blk.preds,
                blk.exit,
                blk.phis.iter().map(|x| x.reg).collect::<Vec<_>>()
            );
            for i in &blk.insts {
                s += &format!("   {}\n", i.machine.text(p.wave64));
            }
        }
        std::fs::write(out, s).unwrap();
    }
}
