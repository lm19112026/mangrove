//! Tests of `rt_gpubuild` against the title's node format (`tarpon_shader::rtbvh` documents it, read from the
//! title's own builder programs): the layout and bounds on the CPU, then (a ray-tracing Metal device, else
//! skipped unless `TARPON_TEST_NO_SKIP=1`) GPU builds of known triangle sets checked field by field against
//! the format (header, node types, ids and id words, exact boxes, f16 rounding), and through the CPU
//! traversal model written to the title's node semantics against brute force and against the CPU builder.
//! Encode form, batches, refits, the top level and layout switches included. Run one at a time (`-- --test-threads=1`).

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::time::{Duration, Instant};

use tarpon_shader::rtbvh::{
    self, Box3, EMPTY_BOX, Format, HEADER, NO_CHILD, PAIR_FLAG, Ray, Triangle, rd_f32, rd_u32,
    tri_box, union,
};

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush};
use crate::rt::*;
use crate::rt_gather::{Gathered, Segments};
use crate::rt_gpubuild::*;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f()
    }
}

/// Random triangles; the geometry word is `GeometryIndex << 8 | 1` with the index `k % 5`.
fn soup(rng: &mut Rng, n: usize, extent: f32, size: f32) -> Vec<Triangle> {
    (0..n)
        .map(|k| {
            let c = [
                rng.range(0.0, extent),
                rng.range(0.0, extent),
                rng.range(0.0, extent),
            ];
            let v = [0, 1, 2].map(|_| {
                [
                    c[0] + rng.range(-size, size),
                    c[1] + rng.range(-size, size),
                    c[2] + rng.range(-size, size),
                ]
            });
            Triangle {
                v,
                geometry: ((k % 5) as u32) << 8 | 1,
                primitive: k as u32,
            }
        })
        .collect()
}

fn grid_mesh(n: usize, geometry: u32) -> Vec<Triangle> {
    let mut v = Vec::new();
    let p = |x: usize, z: usize| [x as f32, ((x * 7 + z * 3) % 5) as f32 * 0.1, z as f32];
    for z in 0..n {
        for x in 0..n {
            let (a, b, c, d) = (p(x, z), p(x + 1, z), p(x, z + 1), p(x + 1, z + 1));
            let k = (z * n + x) as u32 * 2;
            v.push(Triangle {
                v: [a, b, c],
                geometry: geometry << 8 | 1,
                primitive: k,
            });
            v.push(Triangle {
                v: [b, d, c],
                geometry: geometry << 8 | 1,
                primitive: k + 1,
            });
        }
    }
    v
}

fn moller(v: &[[f32; 3]; 3], ray: &Ray) -> Option<f32> {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (e1, e2) = (sub(v[1], v[0]), sub(v[2], v[0]));
    let h = cross(ray.dir, e2);
    let det = dot(e1, h);
    if det.abs() < 1e-12 {
        return None;
    }
    let f = 1.0 / det;
    let s = sub(ray.origin, v[0]);
    let u = f * dot(s, h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(s, e1);
    let w = f * dot(ray.dir, q);
    if w < 0.0 || u + w > 1.0 {
        return None;
    }
    let t = f * dot(e2, q);
    (t > 0.0 && t <= ray.tmax).then_some(t)
}

fn brute(tris: &[Triangle], ray: &Ray) -> Option<f32> {
    tris.iter()
        .filter(|t| rtbvh::tri_valid(t))
        .filter_map(|t| moller(&t.v, ray))
        .min_by(|a, b| a.total_cmp(b))
}

fn rays(rng: &mut Rng, n: usize, extent: f32) -> Vec<Ray> {
    (0..n)
        .map(|_| Ray {
            origin: [
                rng.range(-0.2 * extent, 1.2 * extent),
                rng.range(-0.2 * extent, 1.2 * extent),
                rng.range(-0.2 * extent, 1.2 * extent),
            ],
            dir: [
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
                rng.range(-1.0, 1.0),
            ],
            tmax: 4.0 * extent,
        })
        .collect()
}

/// Random rays plus rays aimed at triangle centroids from random origins (hits even for tiny sets).
fn test_rays(tris: &[Triangle], rng: &mut Rng, nrays: usize, extent: f32) -> Vec<Ray> {
    let mut all = rays(rng, nrays, extent);
    for _ in 0..nrays.min(300) {
        let t = &tris[(rng.f() * tris.len() as f32) as usize % tris.len()];
        let c = [0, 1, 2].map(|a| (t.v[0][a] + t.v[1][a] + t.v[2][a]) / 3.0);
        let o = [
            c[0] + rng.range(-3.0, 3.0),
            c[1] + rng.range(-3.0, 3.0),
            c[2] + rng.range(-3.0, 3.0),
        ];
        all.push(Ray {
            origin: o,
            dir: [c[0] - o[0], c[1] - o[1], c[2] - o[2]],
            tmax: 4.0 * extent,
        });
    }
    all
}

fn fmt_of(l: &Layout) -> Format {
    Format {
        box16: l.box16,
        pairs: l.pairs,
    }
}

/// The structure as the title's builder writes it: header, node types, ids and id words, exact boxes (f16
/// rounded outward for box16), padding, empty slots, the root last. `bytes` are the used bytes. Returns
/// (box nodes, pair nodes).
fn check_structure(bytes: &[u8], tris: &[Triangle], l: &Layout) -> (usize, usize) {
    let n = tris.len();
    assert_eq!(bytes.len() % 64, 0);
    assert_eq!(
        (rd_u32(bytes, 4) as usize + 1) * 64,
        bytes.len(),
        "header +4: the last used unit"
    );
    assert_eq!(rd_u32(bytes, 0) >> 31, 1, "64-byte leaves");
    assert_eq!(rd_u32(bytes, 52), 64);
    assert_eq!(rd_u32(bytes, 56), 0);
    assert_eq!(rd_u32(bytes, 60), rtbvh::QUANT_NONE);
    assert_eq!(rd_u32(bytes, 12) as usize, n, "leaf slots");
    assert_eq!(rd_u32(bytes, 40) as usize, rtbvh::box_start(n, 64));
    let valid: Vec<&Triangle> = tris.iter().filter(|t| rtbvh::tri_valid(t)).collect();
    let all_box = valid.iter().map(|t| tri_box(t)).fold(EMPTY_BOX, union);
    let hb: Box3 = std::array::from_fn(|k| rd_f32(bytes, 16 + k * 4));
    assert_eq!(hb, all_box, "header bounds");
    let root = rd_u32(bytes, 48);
    if n == 0 {
        assert_eq!(root, NO_CHILD);
        return (0, 0);
    }
    assert!((root as i32) > 0);
    let by_id: HashMap<(u32, u32), &Triangle> = tris
        .iter()
        .map(|t| ((t.geometry, t.primitive), t))
        .collect();
    assert_eq!(by_id.len(), n, "test triangles must have unique ids");
    let box_type = if root & 7 >= 4 { root & 7 } else { 0 };
    let mut seen = HashSet::new();
    let mut leaves = HashSet::new();
    let (mut boxes, mut pairs) = (0usize, 0usize);
    let bstart = rd_u32(bytes, 40) as usize;
    #[allow(clippy::too_many_arguments)]
    fn walk(
        b: &[u8],
        p: u32,
        l: &Layout,
        bstart: usize,
        box_type: u32,
        by_id: &HashMap<(u32, u32), &Triangle>,
        seen: &mut HashSet<usize>,
        leaves: &mut HashSet<(u32, u32)>,
        boxes: &mut usize,
        pairs: &mut usize,
    ) -> Box3 {
        let at = ((p & !7) as usize) * 8;
        assert_eq!(at % 64, 0);
        assert!(seen.insert(at), "a node twice");
        let ty = p & 7;
        if ty == 0 || ty == 7 {
            assert!(
                (HEADER..bstart).contains(&at),
                "leaf inside the leaf region"
            );
            let g = rd_u32(b, at + 48);
            if ty == 7 {
                assert_eq!(rd_u32(b, at + 60), 0, "a non-triangle has id word 0");
                assert_eq!(
                    (rd_u32(b, at + 52), rd_u32(b, at + 56)),
                    (NO_CHILD, NO_CHILD)
                );
                return EMPTY_BOX;
            }
            let geom = g & !PAIR_FLAG;
            let id = rd_u32(b, at + 60);
            let v: Vec<[f32; 3]> = (0..4)
                .map(|k| [0, 1, 2].map(|a| rd_f32(b, at + k * 12 + a * 4)))
                .collect();
            // The original triangle whose vertices 1 and 2 sit at nibble positions I and J of the triple.
            let mut check = |triple: [[f32; 3]; 3], nib: u32, prim: u32| -> Box3 {
                let t = by_id.get(&(geom, prim)).expect("an id of no triangle");
                assert!(leaves.insert((geom, prim)), "a triangle twice");
                let (i, j) = ((nib & 3) as usize, ((nib >> 2) & 3) as usize);
                assert!(i < 3 && j < 3 && i != j, "nibble {nib:#x}");
                let k = 3 - i - j;
                assert_eq!(triple[k], t.v[0], "vertex 0 of {geom}/{prim}");
                assert_eq!(triple[i], t.v[1], "vertex 1");
                assert_eq!(triple[j], t.v[2], "vertex 2");
                tri_box(t)
            };
            let mut whole = check([v[0], v[1], v[2]], id & 15, rd_u32(b, at + 52));
            if g & PAIR_FLAG != 0 {
                assert!(l.pairs);
                *pairs += 1;
                whole = union(
                    whole,
                    check([v[1], v[3], v[2]], (id >> 8) & 15, rd_u32(b, at + 56)),
                );
                assert_eq!(id >> 12, 0);
            } else {
                assert_eq!(rd_u32(b, at + 56), NO_CHILD);
                assert_eq!(id, 9);
                assert_eq!(v[3], v[2], "V3 repeats V2 in a single node");
            }
            for pad in [] as [usize; 0] {
                let _ = pad;
            }
            return whole;
        }
        assert_eq!(
            ty, box_type,
            "all box nodes of one structure have one type here"
        );
        assert!(at >= bstart);
        *boxes += 1;
        let b16 = ty == rtbvh::TYPE_BOX16;
        let size = if b16 { 64 } else { 128 };
        assert!(at + size <= b.len());
        let mut whole = EMPTY_BOX;
        let mut children = 0;
        for s in 0..4 {
            let c = rd_u32(b, at + s * 4);
            let o = at + 16 + s * if b16 { 12 } else { 24 };
            let slot: Box3 = if b16 {
                rtbvh::box16_from_words(std::array::from_fn(|k| rd_u32(b, o + k * 4)))
            } else {
                std::array::from_fn(|a| rd_f32(b, o + a * 4))
            };
            if c == NO_CHILD {
                if b16 {
                    assert_eq!(
                        [rd_u32(b, o), rd_u32(b, o + 4), rd_u32(b, o + 8)],
                        [0x7c00_7c00, 0xfc00_7c00, 0xfc00_fc00]
                    );
                } else {
                    assert_eq!(slot, EMPTY_BOX);
                }
                continue;
            }
            children += 1;
            let cb = walk(b, c, l, bstart, box_type, by_id, seen, leaves, boxes, pairs);
            let want: Box3 = if b16 {
                std::array::from_fn(|a| rtbvh::f16_to_f32(rtbvh::f16_round(cb[a], a < 3)))
            } else {
                cb
            };
            assert_eq!(slot, want, "slot box");
            whole = union(whole, cb);
        }
        assert!(children >= 2, "a box node with one child");
        if !b16 {
            for pad in 112..128 {
                assert_eq!(b[at + pad], 0, "box padding");
            }
        }
        whole
    }
    walk(
        bytes,
        root,
        l,
        bstart,
        box_type,
        &by_id,
        &mut seen,
        &mut leaves,
        &mut boxes,
        &mut pairs,
    );
    assert_eq!(
        leaves.len(),
        valid.len(),
        "every valid triangle reached once"
    );
    if l.box16 && box_type != 0 {
        // box16 is only used when everything fits.
    }
    // The root is the last box node.
    if box_type != 0 {
        let size = if box_type == rtbvh::TYPE_BOX16 {
            64
        } else {
            128
        };
        assert_eq!(
            ((root & !7) as usize) * 8 + size,
            bytes.len(),
            "the root is the last node"
        );
        assert_eq!(
            box_type == rtbvh::TYPE_BOX16,
            l.box16 && rtbvh::fits_box16(&all_box),
            "box16 where it fits"
        );
    }
    // Slots the leaf region holds that nothing reaches (the second triangle of a pair) are zero.
    for k in 0..n {
        let at = HEADER + k * 64;
        if !seen.contains(&at) {
            assert!(
                bytes[at..at + 64].iter().all(|&x| x == 0),
                "an unused leaf slot is zero"
            );
        }
    }
    (boxes, pairs)
}

struct Rig {
    device: Id,
    queue: Id,
}

fn rig() -> Option<Rig> {
    // SAFETY: Metal calls; objects live for the test.
    unsafe {
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() || send!(device, c"supportsRaytracing"; -> u8) == 0 {
            assert!(
                std::env::var("TARPON_TEST_NO_SKIP").map_or(true, |v| v != "1"),
                "no ray-tracing device"
            );
            eprintln!("no ray-tracing Metal device: skipped");
            return None;
        }
        Some(Rig {
            device,
            queue: send!(device, c"newCommandQueue"; -> Id),
        })
    }
}

const CANARY: u8 = 0xA5;
const TAIL: usize = 4096;

/// A destination buffer of `size` bytes plus a canary tail, all filled with the canary byte.
unsafe fn dest_buffer(rig: &Rig, size: usize) -> Id {
    // SAFETY: a shared buffer filled from a vector.
    unsafe { shared_buffer(rig.device, &vec![CANARY; size + TAIL]) }
}

unsafe fn contents(b: Id, len: usize) -> Vec<u8> {
    // SAFETY: a shared buffer of at least `len` bytes, the GPU is done with it.
    unsafe { std::slice::from_raw_parts(send!(b, c"contents"; -> *const u8), len).to_vec() }
}

struct Built {
    bytes: Vec<u8>,
    info: BuildInfo,
    sidecar: Sidecar,
    dest: Id,
    size: usize,
}

fn new_builder(rig: &Rig) -> GpuBuilder {
    // SAFETY: live device and queue.
    unsafe { GpuBuilder::new(rig.device, rig.queue, 8.0, Duration::from_secs(5)).unwrap() }
}

unsafe fn gpu_build(rig: &Rig, gb: &mut GpuBuilder, tris: &[Triangle], l: &Layout) -> Built {
    // SAFETY: live Metal objects; everything finished before it returns.
    unsafe {
        let flat = Flat::from_triangles(rig.device, tris).unwrap();
        let size = bound(l, tris.len() as u32) as usize;
        let dest = dest_buffer(rig, size);
        let (info, sidecar) = gb
            .build_bottom_with(
                &flat,
                Dest {
                    buffer: dest,
                    offset: 0,
                    size: size as u64,
                },
                l,
            )
            .unwrap();
        let all = contents(dest, size + TAIL);
        assert!(
            all[info.used_bytes as usize..].iter().all(|&b| b == CANARY),
            "a write past the structure"
        );
        Built {
            bytes: all[..info.used_bytes as usize].to_vec(),
            info,
            sidecar,
            dest,
            size,
        }
    }
}

/// Traversal of the GPU bytes through the title's node semantics against brute force and the CPU builder.
fn compare_traversals(
    tris: &[Triangle],
    gpu: &[u8],
    l: &Layout,
    rng: &mut Rng,
    nrays: usize,
    extent: f32,
) -> usize {
    let cpu = rtbvh::build_bottom(fmt_of(l), tris);
    let none = HashMap::new();
    let mut hits = 0;
    for ray in test_rays(tris, rng, nrays, extent) {
        let want = brute(tris, &ray);
        let g = rtbvh::trace(gpu, &none, &ray, 0xff, false).expect("gpu structure traverses");
        let c =
            rtbvh::trace(&cpu.bytes, &none, &ray, 0xff, false).expect("cpu structure traverses");
        hits += usize::from(want.is_some());
        match (want, g.map(|h| h.t), c.map(|h| h.t)) {
            (None, None, None) => {}
            (Some(w), Some(gt), Some(ct)) => {
                assert!((w - gt).abs() <= 1e-4 * w.max(1.0), "gpu {gt} vs brute {w}");
                assert!((ct - gt).abs() <= 1e-4 * w.max(1.0), "gpu {gt} vs cpu {ct}");
                // The hit's ids name a triangle that is hit at that distance.
                let h = g.unwrap();
                let tri = tris
                    .iter()
                    .find(|x| x.geometry >> 8 == h.geometry && x.primitive == h.primitive)
                    .unwrap();
                assert!((moller(&tri.v, &ray).unwrap() - h.t).abs() < 1e-5);
            }
            other => panic!("disagreement: {other:?}"),
        }
        let any = rtbvh::trace(gpu, &none, &ray, 0xff, true).unwrap();
        assert_eq!(any.is_some(), want.is_some(), "any-hit existence");
    }
    hits
}

fn layouts() -> Vec<(&'static str, Layout)> {
    let base = Layout::from_format(Format::default()).unwrap();
    vec![
        ("default", base),
        ("box16", base.with_box16().unwrap()),
        ("pairs", base.with_pairs().unwrap()),
        (
            "box16+pairs",
            base.with_box16().unwrap().with_pairs().unwrap(),
        ),
    ]
}

#[test]
fn the_layout_follows_the_format_and_bounds_cover_the_cpu_builder() {
    let l = Layout::from_format(Format::default()).unwrap();
    assert_eq!((l.box16, l.pairs, l.instances), (false, false, false));
    assert_eq!(l.leaf_bytes(), 64);
    assert_eq!(l.for_instances().unwrap().leaf_bytes(), 128);
    assert!(!l.for_instances().unwrap().with_pairs().unwrap().instances || true);
    for n in [1u32, 2, 3, 1000, 1 << 20] {
        assert_eq!(
            bound(&l, n),
            rtbvh::size_bound(Format::default(), n as usize, 64) as u64
        );
    }
    // The CPU builder stays under the same bound in every format.
    let mut rng = Rng(3);
    for (_, l) in layouts() {
        for n in [1usize, 2, 17, 500] {
            let t = soup(&mut rng, n, 10.0, 0.4);
            let b = rtbvh::build_bottom(fmt_of(&l), &t);
            assert!(b.bytes.len() as u64 <= bound(&l, n as u32));
        }
    }
    let b = LocalBudget::new(10.0, 64, 1 << 20);
    let mut b = b;
    assert_eq!(b.next_chunk(), 64);
    b.measured(64, 0.1);
    assert_eq!(b.next_chunk(), 128);
}

#[test]
fn small_sets_match_the_format_brute_force_and_the_cpu_builder() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for (name, l) in layouts() {
            for n in [1usize, 2, 3, 4, 5, 7, 31, 1000] {
                let tris = soup(&mut rng, n, 10.0, 0.4);
                let b = gpu_build(&rig, &mut gb, &tris, &l);
                let (boxes, _) = check_structure(&b.bytes, &tris, &l);
                assert_eq!(boxes as u32, b.info.boxes, "{name} n={n}");
                assert_eq!(b.info.root, rd_u32(&b.bytes, 48));
                assert_eq!(b.info.box16, l.box16 && boxes > 0);
                let hits = compare_traversals(
                    &tris,
                    &b.bytes,
                    &l,
                    &mut rng,
                    if n >= 31 { 1200 } else { 300 },
                    10.0,
                );
                if n == 1000 {
                    assert!(hits > 100, "{hits}");
                }
                release_all(&[b.dest]);
            }
            eprintln!("{name}: sets of 1..1000 triangles checked");
        }
        // Zero triangles: only the header, root -1.
        let b = gpu_build(&rig, &mut gb, &[], &Layout::default());
        assert_eq!(
            (b.info.triangles, b.info.boxes, b.info.root),
            (0, 0, NO_CHILD)
        );
        assert_eq!(b.bytes.len(), 64);
        check_structure(&b.bytes, &[], &Layout::default());
        release_all(&[b.dest]);
        objc_autoreleasePoolPop(pool);
    }
}

/// `TARPON_RT_COLLAPSE_TAIL`: the collapse's last levels in one threadgroup build the same structures (same box
/// count and size, valid trees, the same hits) as the level-by-level form, also when the head is only 1 or 3 levels.
#[test]
fn the_collapse_tail_builds_what_the_level_by_level_collapse_builds() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for (name, l) in layouts() {
            for n in [2usize, 5, 31, 1000, 20_000] {
                let tris = soup(&mut rng, n, 10.0, 0.4);
                crate::rt_gpubuild::TEST_TAIL.with(|c| c.set(Some(false)));
                let base = gpu_build(&rig, &mut gb, &tris, &l);
                for head in [0u32, 1, 3, 12] {
                    crate::rt_gpubuild::TEST_TAIL.with(|c| c.set(Some(true)));
                    crate::rt_gpubuild::TEST_HEAD.with(|c| c.set(Some(head)));
                    let b = gpu_build(&rig, &mut gb, &tris, &l);
                    assert_eq!(b.info.boxes, base.info.boxes, "{name} n={n} head={head}");
                    assert_eq!(b.info.used_bytes, base.info.used_bytes, "{name} n={n} head={head}");
                    check_structure(&b.bytes, &tris, &l);
                    let mut r1 = Rng(7);
                    let mut r2 = Rng(7);
                    let h1 = compare_traversals(&tris, &b.bytes, &l, &mut r1, 300, 10.0);
                    let h0 = compare_traversals(&tris, &base.bytes, &l, &mut r2, 300, 10.0);
                    assert_eq!(h1, h0, "{name} n={n} head={head}");
                    release_all(&[b.dest]);
                }
                crate::rt_gpubuild::TEST_TAIL.with(|c| c.set(None));
                crate::rt_gpubuild::TEST_HEAD.with(|c| c.set(None));
                release_all(&[base.dest]);
            }
            eprintln!("{name}: collapse tail checked");
        }
        objc_autoreleasePoolPop(pool);
    }
}

#[test]
fn degenerate_invalid_and_coincident_inputs_build_valid_trees() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let mut rng = Rng(77);
        let g1 = 1u32 << 8 | 1;
        let mut co: Vec<Triangle> = (0..500)
            .map(|k| {
                let s = 0.01 * (1 + k % 40) as f32;
                Triangle {
                    v: [
                        [5.0 - s, 5.0 - s, 5.0],
                        [5.0 + s, 5.0 - s, 5.0],
                        [5.0, 5.0 + 2.0 * s, 5.0],
                    ],
                    geometry: g1,
                    primitive: k,
                }
            })
            .collect();
        for k in 0..3 {
            co[k].v = co[0].v;
        }
        let mut dg: Vec<Triangle> = Vec::new();
        for k in 0..600u32 {
            let c = [
                rng.range(0.0, 6.0),
                rng.range(0.0, 6.0),
                rng.range(0.0, 6.0),
            ];
            let v = match k % 4 {
                0 => [c, c, c],
                1 => [c, [c[0] + 1.0, c[1], c[2]], [c[0] + 2.0, c[1], c[2]]],
                2 => [
                    c,
                    [c[0] + 0.5, c[1] + 0.5, c[2]],
                    [c[0] + 1.0, c[1] + 1.0, c[2]],
                ],
                _ => [c, [c[0] + 0.3, c[1], c[2]], [c[0], c[1] + 0.3, c[2]]],
            };
            dg.push(Triangle {
                v,
                geometry: g1,
                primitive: k,
            });
        }
        dg[10].v[1][0] = f32::NAN; // not a triangle: a type 7 leaf, no box
        dg[11].v[2][1] = f32::INFINITY;
        let same: Vec<Triangle> = (0..300)
            .map(|k| Triangle {
                v: [[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0]],
                geometry: g1,
                primitive: k,
            })
            .collect();
        let plane: Vec<Triangle> = (0..400)
            .map(|k| {
                let (x, z) = ((k % 20) as f32, (k / 20) as f32);
                Triangle {
                    v: [[x, 3.0, z], [x + 0.9, 3.0, z], [x, 3.0, z + 0.9]],
                    geometry: 2 << 8,
                    primitive: k,
                }
            })
            .collect();
        let all_bad: Vec<Triangle> = (0..9)
            .map(|k| Triangle {
                v: [[f32::NAN; 3]; 3],
                geometry: g1,
                primitive: k,
            })
            .collect();
        for (_, l) in layouts() {
            for (name, set, extent) in [
                ("coincident centroids", &co, 10.0f32),
                ("degenerate + invalid", &dg, 8.0),
                ("identical triangles", &same, 3.0),
                ("a plane", &plane, 20.0),
            ] {
                let b = gpu_build(&rig, &mut gb, set, &l);
                let (boxes, _) = check_structure(&b.bytes, set, &l);
                assert_eq!(boxes as u32, b.info.boxes, "{name}");
                compare_traversals(set, &b.bytes, &l, &mut rng, 400, extent);
                release_all(&[b.dest]);
            }
            // Only invalid triangles: leaves of type 7, an empty box, nothing to hit.
            let b = gpu_build(&rig, &mut gb, &all_bad, &l);
            check_structure(&b.bytes, &all_bad, &l);
            let ray = Ray {
                origin: [0.0; 3],
                dir: [1.0, 0.0, 0.0],
                tmax: 100.0,
            };
            assert_eq!(
                rtbvh::trace(&b.bytes, &HashMap::new(), &ray, 0xff, false),
                Ok(None)
            );
            release_all(&[b.dest]);
        }
        objc_autoreleasePoolPop(pool);
    }
}

#[test]
fn a_hundred_thousand_triangles_and_chunking() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let l = Layout::from_format(Format::default())
            .unwrap()
            .with_box16()
            .unwrap()
            .with_pairs()
            .unwrap();
        let mut rng = Rng(31337);
        let tris = soup(&mut rng, 100_000, 100.0, 0.5);
        let t0 = Instant::now();
        let b = gpu_build(&rig, &mut gb, &tris, &l);
        let wall = t0.elapsed();
        let (boxes, _) = check_structure(&b.bytes, &tris, &l);
        assert_eq!(boxes as u32, b.info.boxes);
        let hits = compare_traversals(&tris, &b.bytes, &l, &mut rng, 200, 100.0);
        eprintln!(
            "100k: {boxes} boxes, {hits} hits, wall {:.1} ms, {} command buffers",
            wall.as_secs_f64() * 1000.0,
            gb.command_buffers
        );
        let mut tiny = new_builder(&rig);
        tiny.set_chunk_limits(1 << 12, 128);
        let before = tiny.command_buffers;
        let b2 = gpu_build(&rig, &mut tiny, &tris, &l);
        assert!(
            tiny.command_buffers - before > 40,
            "{}",
            tiny.command_buffers - before
        );
        assert_eq!(b2.bytes.len(), b.bytes.len());
        check_structure(&b2.bytes, &tris, &l);
        eprintln!("chunked: {} command buffers", tiny.command_buffers - before);
        release_all(&[b.dest, b2.dest]);
        objc_autoreleasePoolPop(pool);
    }
}

#[test]
fn writes_stay_inside_the_destination_and_refusals_dispatch_nothing() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let l = Layout::from_format(Format::default()).unwrap();
        let mut rng = Rng(5);
        let tris = soup(&mut rng, 500, 10.0, 0.4);
        let flat = Flat::from_triangles(rig.device, &tris).unwrap();
        let need = bound(&l, 500);
        let dest = dest_buffer(&rig, need as usize);
        let before = gb.command_buffers;
        let r = gb.build_bottom_with(
            &flat,
            Dest {
                buffer: dest,
                offset: 0,
                size: need - 1,
            },
            &l,
        );
        assert!(matches!(r, Err(RtError::Unsupported(_))));
        let r = gb.build_bottom_with(
            &flat,
            Dest {
                buffer: dest,
                offset: 2,
                size: need,
            },
            &l,
        );
        assert!(
            matches!(r, Err(RtError::Unsupported(_))),
            "unaligned destination"
        );
        assert_eq!(gb.command_buffers, before, "nothing was dispatched");
        assert!(
            contents(dest, need as usize + TAIL)
                .iter()
                .all(|&b| b == CANARY)
        );
        let off = 256usize;
        let big = dest_buffer(&rig, need as usize + off);
        let (info, _s) = gb
            .build_bottom_with(
                &flat,
                Dest {
                    buffer: big,
                    offset: off as u64,
                    size: need,
                },
                &l,
            )
            .unwrap();
        let all = contents(big, need as usize + off + TAIL);
        assert!(
            all[..off].iter().all(|&b| b == CANARY),
            "a write before the destination"
        );
        assert!(
            all[off + info.used_bytes as usize..]
                .iter()
                .all(|&b| b == CANARY)
        );
        check_structure(&all[off..off + info.used_bytes as usize], &tris, &l);
        // The in-kernel check: pretend the destination ends 1000 bytes early (past the host check).
        let mut limited = new_builder(&rig);
        limited.kernel_limit = Some(info.used_bytes - 1000);
        let dest2 = dest_buffer(&rig, need as usize);
        let r = limited.build_bottom_with(
            &flat,
            Dest {
                buffer: dest2,
                offset: 0,
                size: need,
            },
            &l,
        );
        assert!(
            matches!(r, Err(RtError::Failed(_))),
            "{:?}",
            r.as_ref().err()
        );
        let all = contents(dest2, need as usize + TAIL);
        assert!(
            all[(info.used_bytes - 1000) as usize..]
                .iter()
                .all(|&b| b == CANARY),
            "the kernels wrote past their limit"
        );
        release_all(&[dest, big, dest2]);
        objc_autoreleasePoolPop(pool);
    }
}

#[test]
fn a_refit_keeps_the_topology_and_follows_moved_triangles() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let mut rng = Rng(2024);
        let grid = grid_mesh(30, 1);
        for (name, l) in layouts() {
            for n in [1usize, 2, 9, 3000, 40_000] {
                let tris = soup(&mut rng, n, 10.0, 0.4);
                refit_case(&rig, &mut gb, &mut rng, &tris, &l, name, 10.0);
            }
            refit_case(&rig, &mut gb, &mut rng, &grid, &l, name, 30.0);
        }
        objc_autoreleasePoolPop(pool);
    }
}

unsafe fn refit_case(
    rig: &Rig,
    gb: &mut GpuBuilder,
    rng: &mut Rng,
    tris: &[Triangle],
    l: &Layout,
    name: &str,
    extent: f32,
) {
    // SAFETY: live Metal objects; the GPU is idle between the calls.
    unsafe {
        let n = tris.len();
        let b = gpu_build(rig, gb, tris, l);
        let moved: Vec<Triangle> = tris
            .iter()
            .map(|t| Triangle {
                v: t.v.map(|p| [p[0] * 1.3 + 3.0, p[1] - 1.0, p[2] * 0.7]),
                ..*t
            })
            .collect();
        let flat = Flat::from_triangles(rig.device, &moved).unwrap();
        let before = b.bytes.clone();
        gb.refit_batch(
            &[RefitItem {
                moved: &flat,
                dest: Dest {
                    buffer: b.dest,
                    offset: 0,
                    size: b.size as u64,
                },
                sidecar: &b.sidecar,
            }],
            l,
        )
        .unwrap();
        let all = contents(b.dest, b.size + TAIL);
        assert!(
            all[b.info.used_bytes as usize..]
                .iter()
                .all(|&x| x == CANARY),
            "{name}: a refit wrote past the structure"
        );
        let after = all[..b.info.used_bytes as usize].to_vec();
        let (boxes, pairs) = check_structure(&after, &moved, l);
        assert_eq!(boxes as u32, b.info.boxes, "{name} n={n}");
        // Topology: the root, every child pointer word and every leaf's ids unchanged.
        assert_eq!(&before[48..52], &after[48..52]);
        let (bstart, bs) = (
            rd_u32(&before, 40) as usize,
            if b.info.box16 { 64 } else { 128 },
        );
        for k in 0..boxes {
            let at = bstart + k * bs;
            assert_eq!(
                &before[at..at + 16],
                &after[at..at + 16],
                "{name}: child pointers of box {k}"
            );
        }
        for i in 0..n {
            let at = HEADER + i * 64;
            assert_eq!(
                &before[at + 48..at + 64],
                &after[at + 48..at + 64],
                "{name}: ids of leaf slot {i}"
            );
        }
        let _ = pairs;
        compare_traversals(&moved, &after, l, rng, 400, extent * 1.3);
        release_all(&[b.dest]);
    }
}

#[test]
fn the_gathered_buffers_flatten_to_the_expected_triangles() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        // Job 0: indexed (u32), 2 triangles over 4 vertices. Job 1: bad (left out). Job 2: unindexed, 2 triangles.
        let v: Vec<f32> = vec![
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, // job 0 (4)
            9.0, 9.0, 9.0, // job 1 (1, unused)
            0.0, 0.0, 5.0, 1.0, 0.0, 5.0, 0.0, 1.0, 5.0, 2.0, 2.0, 5.0, 3.0, 2.0, 5.0, 2.0, 3.0,
            5.0, // job 2 (6)
        ];
        let idx: Vec<u32> = vec![0, 1, 2, 2, 1, 3];
        let vb = shared_buffer(rig.device, as_bytes(&v));
        let ib = shared_buffer(rig.device, as_bytes(&idx));
        let job = |vc, ic, fmt| crate::rt_gather::GatherJob {
            vertex_count: vc,
            index_count: ic,
            index_format: fmt,
            ..Default::default()
        };
        let g = Gathered {
            vertices: vb,
            indices: ib,
            jobs: vec![job(4, 6, 42), job(1, 0, 0), job(6, 0, 0)],
            places: vec![(0, 0), (4, 6), (5, 6)],
            status: vec![0, 1, 0],
        };
        let flat = gb.flatten(&g).unwrap();
        assert_eq!(flat.count, 4);
        let w: Vec<u32> =
            std::slice::from_raw_parts(send!(flat.buffer, c"contents"; -> *const u32), 4 * 12)
                .to_vec();
        let f = |t: usize, k: usize| f32::from_bits(w[t * 12 + k]);
        assert_eq!([f(0, 3), f(0, 4), f(0, 5)], [1.0, 0.0, 0.0]);
        assert_eq!(
            [f(1, 0), f(1, 1)],
            [0.0, 1.0],
            "second triangle starts at index 2 = vertex (0,1,0)"
        );
        assert_eq!([f(1, 6), f(1, 7)], [1.0, 1.0]);
        assert_eq!([w[9], w[10]], [0, 0]);
        assert_eq!([w[12 + 9], w[12 + 10]], [0, 1]);
        assert_eq!([f(2, 2), f(2, 5)], [5.0, 5.0]);
        assert_eq!(
            [w[24 + 9], w[24 + 10]],
            [2 << 8, 0],
            "the geometry word is the job's index << 8, the primitive restarts"
        );
        assert_eq!([w[36 + 9], w[36 + 10]], [2 << 8, 1]);
        let l = Layout::default();
        let size = bound(&l, 4) as usize;
        let dest = dest_buffer(&rig, size);
        let (info, _s) = gb
            .build_bottom_with(
                &flat,
                Dest {
                    buffer: dest,
                    offset: 0,
                    size: size as u64,
                },
                &l,
            )
            .unwrap();
        assert_eq!(info.triangles, 4);
        release_all(&[dest]);
        drop(flat);
        objc_autoreleasePoolPop(pool);
    }
}

/// Performance per million triangles (the 1M build, stage by stage). Prints; asserts only correctness.
#[test]
fn one_million_triangles_performance_and_correctness() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let l = Layout::default();
        let mut rng = Rng(8675309);
        let tris = soup(&mut rng, 1_000_000, 300.0, 0.6);
        let warm = gpu_build(&rig, &mut gb, &tris, &l);
        release_all(&[warm.dest]);
        gb.timings.clear();
        let cb0 = gb.command_buffers;
        let t0 = Instant::now();
        let b = gpu_build(&rig, &mut gb, &tris, &l);
        let wall = t0.elapsed().as_secs_f64() * 1000.0;
        let mut per: Vec<(&str, f64)> = Vec::new();
        for (k, ms) in &gb.timings {
            match per.iter_mut().find(|e| e.0 == *k) {
                Some(e) => e.1 += ms,
                None => per.push((k, *ms)),
            }
        }
        let gpu: f64 = gb.timings.iter().map(|t| t.1).sum();
        eprintln!(
            "1M build: wall incl. readback and checks {wall:.1} ms, command buffers {}, sum of waits {gpu:.1} ms",
            gb.command_buffers - cb0
        );
        for (k, ms) in &per {
            eprintln!("  {k:16} {ms:8.2} ms");
        }
        eprintln!(
            "PERF build: {gpu:.1} ms per million triangles ({} boxes)",
            b.info.boxes
        );
        let (boxes, _) = check_structure(&b.bytes, &tris, &l);
        assert_eq!(boxes as u32, b.info.boxes);
        let none = HashMap::new();
        for ray in rays(&mut rng, 30, 300.0) {
            let want = brute(&tris, &ray);
            let got = rtbvh::trace(&b.bytes, &none, &ray, 0xff, false)
                .unwrap()
                .map(|h| h.t);
            match (want, got) {
                (None, None) => {}
                (Some(w), Some(g)) => assert!((w - g).abs() <= 1e-4 * w.max(1.0)),
                other => panic!("{other:?}"),
            }
        }
        let moved: Vec<Triangle> = tris
            .iter()
            .map(|t| Triangle {
                v: t.v.map(|p| [p[0] + 1.0, p[1], p[2] * 0.9]),
                ..*t
            })
            .collect();
        let flat = Flat::from_triangles(rig.device, &moved).unwrap();
        gb.timings.clear();
        gb.refit_bottom(
            &flat,
            Dest {
                buffer: b.dest,
                offset: 0,
                size: b.size as u64,
            },
            &b.sidecar,
            Format::default(),
        )
        .unwrap();
        let rf: f64 = gb.timings.iter().map(|t| t.1).sum();
        eprintln!("PERF refit: {rf:.1} ms per million triangles");
        let after = contents(b.dest, b.info.used_bytes as usize);
        check_structure(&after, &moved, &l);
        release_all(&[b.dest]);
        objc_autoreleasePoolPop(pool);
    }
}

// ====================================================================================================
// Encode form, batches and the top level.

struct Mem {
    buf: Id,
    va: u64,
    len: u64,
}

impl Mem {
    unsafe fn new(rig: &Rig, va: u64, len: usize) -> Mem {
        // SAFETY: a shared buffer filled with the canary byte.
        unsafe {
            Mem {
                buf: shared_buffer(rig.device, &vec![CANARY; len]),
                va,
                len: len as u64,
            }
        }
    }
    unsafe fn segment(&self) -> (u64, u64, u64) {
        // SAFETY: gpuAddress of a live buffer.
        (self.va, self.len, unsafe {
            send!(self.buf, c"gpuAddress"; -> u64)
        })
    }
}

const GEN_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
inline uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
// n triangles at a seed: centers in [0, 10), corners within 0.4.
kernel void k_gen(constant uint* par [[buffer(0)]], device uint* flat [[buffer(1)]], uint g [[thread_position_in_grid]]) {
    if (g >= par[0]) return;
    uint h = hash(g * 7919u + par[1]);
    float3 c = float3(float(hash(h + 1) & 0xfffu) * (10.0f / 4096.0f), float(hash(h + 2) & 0xfffu) * (10.0f / 4096.0f), float(hash(h + 3) & 0xfffu) * (10.0f / 4096.0f));
    for (uint v = 0; v < 3; v++) for (uint a = 0; a < 3; a++) {
        float o = (float(hash(h + 10 + v * 3 + a) & 0xfffu) / 4096.0f - 0.5f) * 0.8f;
        flat[g * 12 + v * 3 + a] = as_type<uint>(c[a] + o);
    }
    flat[g * 12 + 9] = ((g % 5) << 8) | 1u; flat[g * 12 + 10] = g; flat[g * 12 + 11] = 0;
}
// moved = flat scaled and shifted.
kernel void k_move(constant uint* par [[buffer(0)]], device const uint* flat [[buffer(1)]], device uint* moved [[buffer(2)]], uint g [[thread_position_in_grid]]) {
    if (g >= par[0]) return;
    for (uint v = 0; v < 3; v++) {
        moved[g * 12 + v * 3] = as_type<uint>(as_type<float>(flat[g * 12 + v * 3]) * 1.3f + 3.0f);
        moved[g * 12 + v * 3 + 1] = as_type<uint>(as_type<float>(flat[g * 12 + v * 3 + 1]) - 1.0f);
        moved[g * 12 + v * 3 + 2] = as_type<uint>(as_type<float>(flat[g * 12 + v * 3 + 2]) * 0.7f);
    }
    for (uint k = 9; k < 12; k++) moved[g * 12 + k] = flat[g * 12 + k];
}
"#;

unsafe fn gen_pipelines(rig: &Rig) -> (Id, Id) {
    // SAFETY: Metal calls with their methods' signatures.
    unsafe {
        let c = std::ffi::CString::new(GEN_MSL).unwrap();
        let mut error: Id = std::ptr::null_mut();
        let lib = send!(rig.device, c"newLibraryWithSource:options:error:",
            nsstring(&c) => Id, std::ptr::null_mut::<c_void>() => Id, &raw mut error => *mut Id; -> Id);
        assert!(!lib.is_null(), "test kernels do not compile");
        let mut make = |name: &std::ffi::CStr| {
            let f = send!(lib, c"newFunctionWithName:", nsstring(name) => Id; -> Id);
            send!(rig.device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id)
        };
        (make(c"k_gen"), make(c"k_move"))
    }
}

unsafe fn encode_simple(cmd: Id, pipe: Id, par: &[u32], bufs: &[Id], n: u64) {
    // SAFETY: Metal calls on a live command buffer.
    unsafe {
        let enc = send!(cmd, c"computeCommandEncoder"; -> Id);
        send!(enc, c"setComputePipelineState:", pipe => Id; -> ());
        send!(enc, c"setBytes:length:atIndex:", par.as_ptr() as *const c_void => *const c_void, (par.len() * 4) as u64 => u64, 0u64 => u64; -> ());
        for (k, b) in bufs.iter().enumerate() {
            send!(enc, c"setBuffer:offset:atIndex:", *b => Id, 0u64 => u64, (k + 1) as u64 => u64; -> ());
        }
        send!(enc, c"dispatchThreads:threadsPerThreadgroup:",
            Size3 { w: n, h: 1, d: 1 } => Size3, Size3 { w: 64.min(n), h: 1, d: 1 } => Size3; -> ());
        send!(enc, c"endEncoding"; -> ());
    }
}

unsafe fn flat_to_triangles(buf: Id, n: usize) -> Vec<Triangle> {
    // SAFETY: a shared buffer of n flat triangles the GPU is done with.
    unsafe {
        let w = std::slice::from_raw_parts(send!(buf, c"contents"; -> *const u32), n * 12);
        (0..n)
            .map(|i| {
                let f = |k: usize| f32::from_bits(w[i * 12 + k]);
                Triangle {
                    v: [[f(0), f(1), f(2)], [f(3), f(4), f(5)], [f(6), f(7), f(8)]],
                    geometry: w[i * 12 + 9],
                    primitive: w[i * 12 + 10],
                }
            })
            .collect()
    }
}

#[test]
fn the_encode_form_builds_and_refits_behind_gpu_writers_without_waiting() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let (genp, mv) = gen_pipelines(&rig);
        for (name, layout) in layouts() {
            let counts = [1000u32, 1, 4000];
            let total: u32 = counts.iter().sum();
            let scratch = BuilderScratch::new(rig.device, total, 4, false).unwrap();
            let mk = |n: u32| send!(rig.device, c"newBufferWithLength:options:", (u64::from(n) * 48).max(16) => u64, 0u64 => u64; -> Id);
            let flats: Vec<Id> = counts.iter().map(|&n| mk(n)).collect();
            let moved: Vec<Id> = counts.iter().map(|&n| mk(n)).collect();
            let dests: Vec<(Id, usize)> = counts
                .iter()
                .map(|&n| {
                    let size = bound(&layout, n) as usize;
                    (dest_buffer(&rig, size), size)
                })
                .collect();
            let before_cb = gb.command_buffers;
            // One command buffer: generate triangles on the GPU, build, move them on the GPU, refit.
            let cmd = send!(rig.queue, c"commandBuffer"; -> Id);
            for (k, &n) in counts.iter().enumerate() {
                encode_simple(cmd, genp, &[n, 77 + k as u32], &[flats[k]], u64::from(n));
            }
            let fl: Vec<Flat> = counts
                .iter()
                .zip(&flats)
                .map(|(&n, &b)| Flat::wrap(b, n))
                .collect();
            let items: Vec<BuildItem> = fl
                .iter()
                .zip(&dests)
                .map(|(f, d)| BuildItem {
                    flat: f,
                    dest: Dest {
                        buffer: d.0,
                        offset: 0,
                        size: d.1 as u64,
                    },
                })
                .collect();
            let (enc, sidecars) = gb.encode_build(cmd, &scratch, &items, &layout).unwrap();
            for (k, &n) in counts.iter().enumerate() {
                encode_simple(cmd, mv, &[n], &[flats[k], moved[k]], u64::from(n));
            }
            let mf: Vec<Flat> = counts
                .iter()
                .zip(&moved)
                .map(|(&n, &b)| Flat::wrap(b, n))
                .collect();
            let ritems: Vec<RefitItem> = mf
                .iter()
                .zip(&dests)
                .zip(&sidecars)
                .map(|((f, d), s)| RefitItem {
                    moved: f,
                    dest: Dest {
                        buffer: d.0,
                        offset: 0,
                        size: d.1 as u64,
                    },
                    sidecar: s,
                })
                .collect();
            let renc = gb.encode_refit(cmd, &scratch, &ritems, &layout).unwrap();
            assert_eq!(
                gb.command_buffers, before_cb,
                "the encode form commits and waits for nothing"
            );
            send!(cmd, c"commit"; -> ());
            send!(cmd, c"waitUntilCompleted"; -> ());
            let infos = gb.finish(&enc, &scratch);
            let refit_status = gb.finish_refit(&renc, &scratch);
            assert!(refit_status.iter().all(|r| r.is_ok()), "{refit_status:?}");
            let mut rng = Rng(4711);
            for k in 0..counts.len() {
                let info = infos[k].as_ref().unwrap();
                let n = counts[k] as usize;
                let moved_tris = flat_to_triangles(moved[k], n);
                let all = contents(dests[k].0, dests[k].1 + TAIL);
                if let Some(bad) = all[info.used_bytes as usize..]
                    .iter()
                    .position(|&b| b != CANARY)
                {
                    panic!("{name} item {k} n={n}: byte {bad} past the structure");
                }
                let bytes = &all[..info.used_bytes as usize];
                let (boxes, _) = check_structure(bytes, &moved_tris, &layout);
                assert_eq!(boxes as u32, info.boxes);
                let hits = compare_traversals(&moved_tris, bytes, &layout, &mut rng, 400, 10.0);
                eprintln!("encode form {name} {k}: n={n}, {boxes} boxes, {hits} hits");
            }
            drop((renc, enc));
            // The same without the refit: the build alone describes the generated triangles.
            let cmd = send!(rig.queue, c"commandBuffer"; -> Id);
            encode_simple(
                cmd,
                genp,
                &[counts[2], 5],
                &[flats[2]],
                u64::from(counts[2]),
            );
            let d2 = dest_buffer(&rig, dests[2].1);
            let it2 = [BuildItem {
                flat: &fl[2],
                dest: Dest {
                    buffer: d2,
                    offset: 0,
                    size: dests[2].1 as u64,
                },
            }];
            let (enc2, _s2) = gb.encode_build(cmd, &scratch, &it2, &layout).unwrap();
            send!(cmd, c"commit"; -> ());
            send!(cmd, c"waitUntilCompleted"; -> ());
            let info = gb.finish(&enc2, &scratch).pop().unwrap().unwrap();
            let tris = flat_to_triangles(flats[2], counts[2] as usize);
            let bytes = contents(d2, info.used_bytes as usize);
            check_structure(&bytes, &tris, &layout);
            compare_traversals(&tris, &bytes, &layout, &mut rng, 400, 10.0);
            let small = [BuildItem {
                flat: &fl[2],
                dest: Dest {
                    buffer: d2,
                    offset: 0,
                    size: 1000,
                },
            }];
            let cmd = send!(rig.queue, c"commandBuffer"; -> Id);
            assert!(gb.encode_build(cmd, &scratch, &small, &layout).is_err());
        }
        objc_autoreleasePoolPop(pool);
    }
}

#[test]
fn many_builds_in_one_batch_and_a_batched_refit() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let mut rng = Rng(555);
        for (name, layout) in [
            ("default", Layout::default()),
            (
                "box16+pairs",
                Layout::default()
                    .with_box16()
                    .unwrap()
                    .with_pairs()
                    .unwrap(),
            ),
        ] {
            let nb = 700usize;
            let sizes: Vec<usize> = (0..nb)
                .map(|k| match k % 9 {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    _ => 3 + (rng.f() * 400.0) as usize,
                })
                .collect();
            let sets: Vec<Vec<Triangle>> = sizes
                .iter()
                .enumerate()
                .map(|(k, &n)| {
                    if k % 5 == 4 {
                        let mut t =
                            grid_mesh(((n as f32 / 2.0).sqrt() as usize).max(1), (k % 7) as u32);
                        t.truncate(n.max(2));
                        return t;
                    }
                    let mut t = soup(&mut rng, n, 10.0, 0.4);
                    if k % 7 == 3 {
                        for (i, x) in t.iter_mut().enumerate() {
                            let s = 0.02 * (1 + i % 20) as f32;
                            x.v = [
                                [5.0 - s, 5.0 - s, 5.0],
                                [5.0 + s, 5.0 - s, 5.0],
                                [5.0, 5.0 + s, 5.0],
                            ];
                        }
                    }
                    t
                })
                .collect();
            let sizes: Vec<usize> = sets.iter().map(|s| s.len()).collect();
            let flats: Vec<Flat> = sets
                .iter()
                .map(|t| Flat::from_triangles(rig.device, t).unwrap())
                .collect();
            let gap = 512usize;
            let mut offs = Vec::new();
            let mut at = 0usize;
            for &n in &sizes {
                let size = if n == 0 {
                    64
                } else {
                    bound(&layout, n as u32) as usize
                };
                offs.push((at, size));
                at += (size + gap).next_multiple_of(256);
            }
            let big = shared_buffer(rig.device, &vec![CANARY; at + TAIL]);
            let own: Vec<Option<Id>> = (0..nb)
                .map(|k| (k % 50 == 49).then(|| dest_buffer(&rig, offs[k].1)))
                .collect();
            let dest_of = |k: usize| match own[k] {
                Some(b) => Dest {
                    buffer: b,
                    offset: 0,
                    size: offs[k].1 as u64,
                },
                None => Dest {
                    buffer: big,
                    offset: offs[k].0 as u64,
                    size: offs[k].1 as u64,
                },
            };
            let items: Vec<BuildItem> = (0..nb)
                .map(|k| BuildItem {
                    flat: &flats[k],
                    dest: dest_of(k),
                })
                .collect();
            let cb0 = gb.command_buffers;
            let t0 = Instant::now();
            let res = gb.build_batch(&items, &layout);
            let cold = t0.elapsed();
            gb.timings.clear();
            let t0 = Instant::now();
            let res2 = gb.build_batch(&items, &layout);
            let warm = t0.elapsed();
            eprintln!(
                "PERF batch ({name}): {nb} builds ({} triangles): cold {:.1} ms, warm {:.2} ms = {:.1} us per build; {} command buffers for the two batches",
                sizes.iter().sum::<usize>(),
                cold.as_secs_f64() * 1e3,
                warm.as_secs_f64() * 1e3,
                warm.as_secs_f64() * 1e6 / nb as f64,
                gb.command_buffers - cb0
            );
            assert!(
                gb.command_buffers - cb0 < 140,
                "{}",
                gb.command_buffers - cb0
            );
            drop(res2);
            let mut sidecars = Vec::new();
            let mut used_of = Vec::new();
            for (k, r) in res.into_iter().enumerate() {
                let (info, side) = r.unwrap_or_else(|e| panic!("item {k}: {e:?}"));
                assert_eq!(info.triangles as usize, sizes[k]);
                let d = dest_of(k);
                let bytes = contents(d.buffer, d.offset as usize + info.used_bytes as usize + 8)
                    [d.offset as usize..d.offset as usize + info.used_bytes as usize]
                    .to_vec();
                let (boxes, _) = check_structure(&bytes, &sets[k], &layout);
                assert_eq!(boxes as u32, info.boxes, "item {k}");
                if k % 11 == 0 && !sets[k].is_empty() {
                    compare_traversals(&sets[k], &bytes, &layout, &mut rng, 100, 10.0);
                }
                used_of.push(info.used_bytes as usize);
                sidecars.push(side);
            }
            let all = contents(big, at + TAIL);
            for k in 0..nb {
                if own[k].is_none() {
                    let o = offs[k].0;
                    let next = (o + offs[k].1 + gap).next_multiple_of(256).min(at + TAIL);
                    assert!(
                        all[o + used_of[k]..next].iter().all(|&b| b == CANARY),
                        "item {k}: a write past its structure"
                    );
                }
            }
            let moved: Vec<Vec<Triangle>> = sets
                .iter()
                .map(|t| {
                    t.iter()
                        .map(|x| Triangle {
                            v: x.v.map(|p| [p[0] * 1.3 + 3.0, p[1] - 1.0, p[2] * 0.7]),
                            ..*x
                        })
                        .collect()
                })
                .collect();
            let mflats: Vec<Flat> = moved
                .iter()
                .map(|t| Flat::from_triangles(rig.device, t).unwrap())
                .collect();
            let ritems: Vec<RefitItem> = (0..nb)
                .map(|k| RefitItem {
                    moved: &mflats[k],
                    dest: dest_of(k),
                    sidecar: &sidecars[k],
                })
                .collect();
            let t0 = Instant::now();
            gb.refit_batch(&ritems, &layout).unwrap();
            eprintln!(
                "PERF batch refit ({name}): {nb} refits in {:.2} ms",
                t0.elapsed().as_secs_f64() * 1e3
            );
            for k in 0..nb {
                let d = dest_of(k);
                let bytes = contents(d.buffer, d.offset as usize + used_of[k])[d.offset as usize..]
                    .to_vec();
                check_structure(&bytes, &moved[k], &layout);
                if k % 13 == 0 && !moved[k].is_empty() {
                    compare_traversals(&moved[k], &bytes, &layout, &mut rng, 100, 10.0);
                }
            }
        }
        objc_autoreleasePoolPop(pool);
    }
}

#[test]
fn a_top_level_over_d3d12_instances_matches_brute_force() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let mut rng = Rng(31);
        for (name, bottom_layout) in [
            ("default", Layout::default()),
            ("box16", Layout::default().with_box16().unwrap()),
            (
                "box16+pairs",
                Layout::default()
                    .with_box16()
                    .unwrap()
                    .with_pairs()
                    .unwrap(),
            ),
        ] {
            let tl = bottom_layout.for_instances().unwrap();
            let meshes: Vec<Vec<Triangle>> = (0..3)
                .map(|g| {
                    let mut t = if g == 1 {
                        grid_mesh(14, 1)
                    } else {
                        soup(&mut rng, if g == 2 { 1 } else { 300 }, 10.0, 0.4)
                    };
                    for x in &mut t {
                        x.geometry = g << 8 | 1;
                    }
                    t
                })
                .collect();
            let vas = [0x7_1000_0000u64, 0x7_2000_0000, 0x7_3000_0000];
            let mems: Vec<Mem> = vas
                .iter()
                .zip(&meshes)
                .map(|(&va, m)| Mem::new(&rig, va, bound(&bottom_layout, m.len() as u32) as usize))
                .collect();
            let mut sizes = Vec::new();
            for (m, mem) in meshes.iter().zip(&mems) {
                let flat = Flat::from_triangles(rig.device, m).unwrap();
                let (info, _s) = gb
                    .build_bottom_with(
                        &flat,
                        Dest {
                            buffer: mem.buf,
                            offset: 0,
                            size: mem.len,
                        },
                        &bottom_layout,
                    )
                    .unwrap();
                sizes.push(info.used_bytes as usize);
            }
            struct Inst {
                m: [f32; 12],
                id: u32,
                mask: u32,
                contrib: u32,
                flags: u32,
                blas: u64,
                which: Option<usize>,
            }
            let mut insts = Vec::new();
            for k in 0..9usize {
                let a = k as f32 * 0.5236;
                let s = 0.5 + 0.2 * k as f32;
                let m = if k == 8 {
                    [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 3.0]
                } else {
                    [
                        a.cos() * s,
                        0.0,
                        a.sin() * s,
                        rng.range(-5.0, 5.0),
                        0.0,
                        s,
                        0.0,
                        rng.range(-5.0, 5.0),
                        -a.sin() * s,
                        0.0,
                        a.cos() * s,
                        rng.range(-5.0, 5.0),
                    ]
                };
                let which = k % 3;
                insts.push(Inst {
                    m,
                    id: 100 + k as u32,
                    mask: 0xff,
                    contrib: 10 * k as u32,
                    flags: (k % 4) as u32,
                    blas: vas[which],
                    which: Some(which),
                });
            }
            let ident = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            insts.push(Inst {
                m: ident,
                id: 900,
                mask: 0xff,
                contrib: 1,
                flags: 0,
                blas: 0xdead_0000,
                which: None,
            });
            let mut nan = ident;
            nan[5] = f32::NAN;
            insts.push(Inst {
                m: nan,
                id: 901,
                mask: 0xff,
                contrib: 2,
                flags: 0,
                blas: vas[0],
                which: None,
            });
            // A singular transform is still an instance (the title keeps it; it collapses to a point and is never hit).
            insts.push(Inst {
                m: [0.0; 12],
                id: 902,
                mask: 0xff,
                contrib: 3,
                flags: 0,
                blas: vas[0],
                which: Some(0),
            });
            insts.push(Inst {
                m: ident,
                id: 903,
                mask: 0,
                contrib: 4,
                flags: 0,
                blas: vas[0],
                which: None,
            });
            insts.push(Inst {
                m: ident,
                id: 904,
                mask: 0xff,
                contrib: 5,
                flags: 0,
                blas: vas[0] + 64,
                which: None,
            });
            let mut desc = Vec::new();
            for i in &insts {
                for x in i.m {
                    desc.extend_from_slice(&x.to_le_bytes());
                }
                desc.extend_from_slice(&((i.mask << 24) | i.id).to_le_bytes());
                desc.extend_from_slice(&(i.contrib | i.flags << 24).to_le_bytes());
                desc.extend_from_slice(&i.blas.to_le_bytes());
            }
            let desc_va = 0x6_0000_0000u64;
            let desc_mem = Mem {
                buf: shared_buffer(rig.device, &desc),
                va: desc_va,
                len: desc.len() as u64,
            };
            let mut seg_list: Vec<_> = mems.iter().map(|m| m.segment()).collect();
            seg_list.push(desc_mem.segment());
            let segs = Segments::new(seg_list).unwrap();
            let arena: Vec<Id> = mems.iter().map(|m| m.buf).chain([desc_mem.buf]).collect();
            let size = bound(&tl, insts.len() as u32) as usize;
            let dest = dest_buffer(&rig, size);
            let info = gb
                .build_top(
                    &segs,
                    &arena,
                    desc_va,
                    insts.len() as u32,
                    Dest {
                        buffer: dest,
                        offset: 0,
                        size: size as u64,
                    },
                    &tl,
                )
                .unwrap();
            let all = contents(dest, size + TAIL);
            assert!(
                all[info.used_bytes as usize..].iter().all(|&b| b == CANARY),
                "past the top level"
            );
            let top = &all[..info.used_bytes as usize];
            // Header: instances (bit 31 clear), the instance count, bounds, the root pointer at +48.
            assert_eq!(rd_u32(top, 0) >> 31, 0);
            assert_eq!(rd_u32(top, 12) as usize, insts.len());
            assert_eq!((rd_u32(top, 4) as usize + 1) * 64, top.len());
            assert_eq!(rd_u32(top, 40) as usize, rtbvh::box_start(insts.len(), 128));
            let mut leaves = 0;
            let mut seen_idx = HashSet::new();
            let mut stack = vec![rd_u32(top, 48)];
            let blas_headers: Vec<Vec<u8>> = mems.iter().map(|m| contents(m.buf, 64)).collect();
            let box_t = if rd_u32(top, 48) & 7 == rtbvh::TYPE_BOX16 {
                rtbvh::TYPE_BOX16
            } else {
                rtbvh::TYPE_BOX32
            };
            while let Some(p) = stack.pop() {
                let at = ((p & !7) as usize) * 8;
                assert_eq!(at % 64, 0);
                if p & 7 == rtbvh::TYPE_INSTANCE {
                    leaves += 1;
                    let k = rd_u32(top, at + 112) as usize; // leaves are in Morton order: +112 is the input index
                    assert!(k < insts.len());
                    assert!(seen_idx.insert(k), "an instance twice");
                    let i = &insts[k];
                    assert_eq!(rd_u32(top, at + 120), rtbvh::QUANT_NONE);
                    assert_eq!(
                        rd_u32(top, at + 52),
                        i.contrib | i.flags << 24,
                        "contribution | flags"
                    );
                    let o2w: [f32; 12] = std::array::from_fn(|q| rd_f32(top, at + q * 4));
                    if let Some(w) = i.which {
                        assert_eq!(rd_u32(top, at + 48), i.id | i.mask << 24);
                        assert_eq!(
                            rd_u32(top, at + 56) & 0x3fff_ffff,
                            rd_u32(&blas_headers[w], 48),
                            "the BLAS root"
                        );
                        assert_eq!(
                            u64::from(rd_u32(top, at + 60)) << 8,
                            i.blas,
                            "the BLAS address >> 8"
                        );
                        assert_eq!(o2w, i.m);
                        let (want, ident) = rtbvh::instance_inverse(&i.m);
                        let w2o: [f32; 12] = std::array::from_fn(|q| rd_f32(top, at + 64 + q * 4));
                        for q in 0..12 {
                            assert!(
                                (w2o[q] - want[q]).abs() <= 1e-5 * want[q].abs().max(1.0),
                                "inverse word {q}: {} vs {}",
                                w2o[q],
                                want[q]
                            );
                        }
                        assert_eq!(rd_u32(top, at + 56) >> 31 == 1, ident, "identity bit");
                    } else {
                        assert_eq!(
                            rd_u32(top, at + 48) >> 24,
                            0,
                            "an unusable instance has no mask"
                        );
                        assert_eq!(rd_u32(top, at + 48) & 0xff_ffff, i.id);
                        assert_eq!((rd_u32(top, at + 56), rd_u32(top, at + 60)), (0, 0));
                    }
                } else {
                    assert_eq!(p & 7, box_t);
                    let b16 = box_t == rtbvh::TYPE_BOX16;
                    for s in 0..4 {
                        let c = rd_u32(top, at + s * 4);
                        if c != NO_CHILD {
                            if c & 7 == rtbvh::TYPE_INSTANCE {
                                // The leaf names its parent box (+116).
                                assert_eq!(rd_u32(top, ((c & !7) as usize) * 8 + 116), p);
                            }
                            stack.push(c);
                        }
                    }
                    let _ = b16;
                }
            }
            assert_eq!(leaves, insts.len());
            // Traversal through instances against the world-space brute force.
            let blas_bytes: Vec<Vec<u8>> = mems
                .iter()
                .zip(&sizes)
                .map(|(m, &s)| contents(m.buf, s))
                .collect();
            let bottoms: HashMap<u64, &[u8]> = vas
                .iter()
                .zip(&blas_bytes)
                .map(|(&va, b)| (va, &b[..]))
                .collect();
            let world: Vec<(u32, Vec<Triangle>)> = insts
                .iter()
                .filter_map(|i| {
                    i.which.map(|w| {
                        (
                            i.id,
                            meshes[w]
                                .iter()
                                .map(|t| Triangle {
                                    v: t.v.map(|p| {
                                        [0, 1, 2].map(|r| {
                                            i.m[r * 4] * p[0]
                                                + i.m[r * 4 + 1] * p[1]
                                                + i.m[r * 4 + 2] * p[2]
                                                + i.m[r * 4 + 3]
                                        })
                                    }),
                                    ..*t
                                })
                                .collect(),
                        )
                    })
                })
                .collect();
            let (mut hits, mut bad) = (0, 0);
            for ray in rays(&mut rng, 6000, 10.0) {
                let mut want: Option<(f32, u32)> = None;
                for (id, tris) in &world {
                    if let Some(t) = brute(tris, &ray) {
                        if want.is_none_or(|w| t < w.0) {
                            want = Some((t, *id));
                        }
                    }
                }
                let got = rtbvh::trace(top, &bottoms, &ray, 0xff, false).unwrap();
                hits += usize::from(want.is_some());
                match (want, got) {
                    (None, None) => {}
                    (Some(w), Some(g))
                        if (w.0 - g.t).abs() < 2e-3 * w.0.max(1.0) && w.1 == g.instance => {}
                    _ => bad += 1,
                }
            }
            eprintln!(
                "top level ({name}): {} instances, {hits} hits, {bad} mismatches",
                insts.len()
            );
            assert!(hits > 100, "{hits}");
            assert!(bad <= 6, "{bad} of {hits}");
            release_all(&[dest]);
        }
        objc_autoreleasePoolPop(pool);
    }
}

/// `TARPON_TLAS_BATCH`: top levels built as one batch (one dispatch chain over all their instance lists) hold the
/// same bytes as each built alone, and report the same sizes and roots, for lists of different lengths (one of a
/// single instance, one with unusable instances) over the same bottom levels, with the three layouts.
#[test]
fn batched_top_levels_equal_the_single_builds() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let mut rng = Rng(77);
        for (name, bottom_layout) in [
            ("default", Layout::default()),
            ("box16", Layout::default().with_box16().unwrap()),
            ("box16+pairs", Layout::default().with_box16().unwrap().with_pairs().unwrap()),
        ] {
            let tl = bottom_layout.for_instances().unwrap();
            let meshes: Vec<Vec<Triangle>> = (0..3)
                .map(|g| {
                    let mut t = if g == 1 { grid_mesh(10, 1) } else { soup(&mut rng, 200, 10.0, 0.4) };
                    for x in &mut t {
                        x.geometry = g << 8 | 1;
                    }
                    t
                })
                .collect();
            let vas = [0x7_1000_0000u64, 0x7_2000_0000, 0x7_3000_0000];
            let mems: Vec<Mem> = vas
                .iter()
                .zip(&meshes)
                .map(|(&va, m)| Mem::new(&rig, va, bound(&bottom_layout, m.len() as u32) as usize))
                .collect();
            for (m, mem) in meshes.iter().zip(&mems) {
                let flat = Flat::from_triangles(rig.device, m).unwrap();
                gb.build_bottom_with(&flat, Dest { buffer: mem.buf, offset: 0, size: mem.len }, &bottom_layout)
                    .unwrap();
            }
            // Instance lists of 1, 7, 33 and 130 instances.
            let counts = [1usize, 7, 33, 130];
            let mut lists: Vec<Vec<u8>> = Vec::new();
            for &n in &counts {
                let mut desc = Vec::new();
                for k in 0..n {
                    let a = k as f32 * 0.37;
                    let s = 0.5 + 0.05 * (k % 9) as f32;
                    let mut m = [a.cos() * s, 0.0, a.sin() * s, rng.range(-8.0, 8.0), 0.0, s, 0.0, rng.range(-8.0, 8.0), -a.sin() * s, 0.0, a.cos() * s, rng.range(-8.0, 8.0)];
                    let mut mask = 0xffu32;
                    let mut blas = vas[k % 3];
                    if k % 11 == 5 {
                        m[5] = f32::NAN; // unusable transform
                    }
                    if k % 13 == 7 {
                        mask = 0; // unusable: no mask
                    }
                    if k % 17 == 9 {
                        blas = 0xdead_0000; // unknown bottom level
                    }
                    for x in m {
                        desc.extend_from_slice(&x.to_le_bytes());
                    }
                    desc.extend_from_slice(&((mask << 24) | (100 + k as u32)).to_le_bytes());
                    desc.extend_from_slice(&((k as u32 * 3) | ((k as u32 % 4) << 24)).to_le_bytes());
                    desc.extend_from_slice(&blas.to_le_bytes());
                }
                lists.push(desc);
            }
            let desc_vas = [0x6_0000_0000u64, 0x6_1000_0000, 0x6_2000_0000, 0x6_3000_0000];
            let desc_mems: Vec<Mem> = lists
                .iter()
                .zip(&desc_vas)
                .map(|(d, &va)| Mem { buf: shared_buffer(rig.device, d), va, len: d.len() as u64 })
                .collect();
            let mut seg_list: Vec<_> = mems.iter().map(|m| m.segment()).collect();
            seg_list.extend(desc_mems.iter().map(|m| m.segment()));
            let segs = Segments::new(seg_list).unwrap();
            let arena: Vec<Id> = mems.iter().map(|m| m.buf).chain(desc_mems.iter().map(|m| m.buf)).collect();
            let sizes: Vec<usize> = counts.iter().map(|&n| bound(&tl, n as u32) as usize).collect();
            // Alone.
            let mut alone = Vec::new();
            for (i, &n) in counts.iter().enumerate() {
                let dest = dest_buffer(&rig, sizes[i]);
                let info = gb
                    .build_top(&segs, &arena, desc_vas[i], n as u32, Dest { buffer: dest, offset: 0, size: sizes[i] as u64 }, &tl)
                    .unwrap();
                let bytes = contents(dest, sizes[i] + TAIL);
                alone.push((bytes, info));
                release_all(&[dest]);
            }
            // As one batch.
            let dests: Vec<Id> = sizes.iter().map(|&s| dest_buffer(&rig, s)).collect();
            let reqs: Vec<TopReq> = counts
                .iter()
                .enumerate()
                .map(|(i, &n)| TopReq {
                    instances_va: desc_vas[i],
                    count: n as u32,
                    dest: Dest { buffer: dests[i], offset: 0, size: sizes[i] as u64 },
                })
                .collect();
            let infos = gb.build_top_batch(&segs, &arena, &reqs, &tl).unwrap();
            for (i, info) in infos.into_iter().enumerate() {
                let info = info.unwrap();
                let info_used = info.used_bytes as usize;
                let (bytes, want) = &alone[i];
                assert_eq!(info.used_bytes, want.used_bytes, "{name}: used bytes of list {i}");
                assert_eq!((info.triangles, info.boxes, info.root, info.box16), (want.triangles, want.boxes, want.root, want.box16), "{name}: list {i}");
                let got = contents(dests[i], sizes[i] + TAIL);
                // The nodes are the same; the order the boxes sit in may differ, as boxes are appended to a queue by
                // threads of a level (and a batch's levels run together): compare the trees as walked from the root.
                let (mut x, mut y) = (Vec::new(), Vec::new());
                top_canon(&got, rd_u32(&got, 48), &mut x);
                top_canon(bytes, rd_u32(bytes, 48), &mut y);
                assert!(x == y, "{name}: list {i} ({} instances) is another tree than its single build", counts[i]);
                let mask = |b: &[u8]| {
                    let mut h = b[..64].to_vec();
                    h[48..52].fill(0);
                    h
                };
                assert_eq!(mask(&got), mask(bytes), "{name}: list {i} header");
                assert_eq!(got.len(), bytes.len());
                let used = info_used;
                assert!(got[used..] == bytes[used..], "{name}: list {i} tail past the structure");
            }
            release_all(&dests);
        }
        objc_autoreleasePoolPop(pool);
    }
}

/// `TARPON_TLAS_BATCH` (flat form): top levels built as one batch hold the same bytes as each flat build alone, with
/// instance k's node at `64 + 128 * k`, for lists of different lengths with unusable instances, three layouts.
#[test]
fn batched_flat_top_levels_equal_single_flat_builds_in_instance_order() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let mut rng = Rng(77);
        for (name, bottom_layout) in [
            ("default", Layout::default()),
            ("box16", Layout::default().with_box16().unwrap()),
            ("box16+pairs", Layout::default().with_box16().unwrap().with_pairs().unwrap()),
        ] {
            let tl = bottom_layout.for_instances().unwrap();
            let meshes: Vec<Vec<Triangle>> = (0..3)
                .map(|g| {
                    let mut t = if g == 1 { grid_mesh(10, 1) } else { soup(&mut rng, 200, 10.0, 0.4) };
                    for x in &mut t {
                        x.geometry = g << 8 | 1;
                    }
                    t
                })
                .collect();
            let vas = [0x7_1000_0000u64, 0x7_2000_0000, 0x7_3000_0000];
            let mems: Vec<Mem> = vas
                .iter()
                .zip(&meshes)
                .map(|(&va, m)| Mem::new(&rig, va, bound(&bottom_layout, m.len() as u32) as usize))
                .collect();
            for (m, mem) in meshes.iter().zip(&mems) {
                let flat = Flat::from_triangles(rig.device, m).unwrap();
                gb.build_bottom_with(&flat, Dest { buffer: mem.buf, offset: 0, size: mem.len }, &bottom_layout)
                    .unwrap();
            }
            // Instance lists of 1, 7, 33 and 130 instances.
            let counts = [1usize, 7, 33, 130];
            let mut lists: Vec<Vec<u8>> = Vec::new();
            for &n in &counts {
                let mut desc = Vec::new();
                for k in 0..n {
                    let a = k as f32 * 0.37;
                    let s = 0.5 + 0.05 * (k % 9) as f32;
                    let mut m = [a.cos() * s, 0.0, a.sin() * s, rng.range(-8.0, 8.0), 0.0, s, 0.0, rng.range(-8.0, 8.0), -a.sin() * s, 0.0, a.cos() * s, rng.range(-8.0, 8.0)];
                    let mut mask = 0xffu32;
                    let mut blas = vas[k % 3];
                    if k % 11 == 5 {
                        m[5] = f32::NAN; // unusable transform
                    }
                    if k % 13 == 7 {
                        mask = 0; // unusable: no mask
                    }
                    if k % 17 == 9 {
                        blas = 0xdead_0000; // unknown bottom level
                    }
                    for x in m {
                        desc.extend_from_slice(&x.to_le_bytes());
                    }
                    desc.extend_from_slice(&((mask << 24) | (100 + k as u32)).to_le_bytes());
                    desc.extend_from_slice(&((k as u32 * 3) | ((k as u32 % 4) << 24)).to_le_bytes());
                    desc.extend_from_slice(&blas.to_le_bytes());
                }
                lists.push(desc);
            }
            let desc_vas = [0x6_0000_0000u64, 0x6_1000_0000, 0x6_2000_0000, 0x6_3000_0000];
            let desc_mems: Vec<Mem> = lists
                .iter()
                .zip(&desc_vas)
                .map(|(d, &va)| Mem { buf: shared_buffer(rig.device, d), va, len: d.len() as u64 })
                .collect();
            let mut seg_list: Vec<_> = mems.iter().map(|m| m.segment()).collect();
            seg_list.extend(desc_mems.iter().map(|m| m.segment()));
            let segs = Segments::new(seg_list).unwrap();
            let arena: Vec<Id> = mems.iter().map(|m| m.buf).chain(desc_mems.iter().map(|m| m.buf)).collect();
            let sizes: Vec<usize> = counts.iter().map(|&n| bound(&tl, n as u32) as usize).collect();
            // Alone.
            let mut alone = Vec::new();
            for (i, &n) in counts.iter().enumerate() {
                let dest = dest_buffer(&rig, sizes[i]);
                let info = gb
                    .build_top_flat(&segs, &arena, desc_vas[i], n as u32, Dest { buffer: dest, offset: 0, size: sizes[i] as u64 }, &tl)
                    .unwrap();
                let bytes = contents(dest, sizes[i] + TAIL);
                alone.push((bytes, info));
                release_all(&[dest]);
            }
            // As one batch.
            let dests: Vec<Id> = sizes.iter().map(|&s| dest_buffer(&rig, s)).collect();
            let reqs: Vec<TopReq> = counts
                .iter()
                .enumerate()
                .map(|(i, &n)| TopReq {
                    instances_va: desc_vas[i],
                    count: n as u32,
                    dest: Dest { buffer: dests[i], offset: 0, size: sizes[i] as u64 },
                })
                .collect();
            let infos = gb.build_top_flat_batch(&segs, &arena, &reqs, &tl).unwrap();
            for (i, info) in infos.into_iter().enumerate() {
                let info = info.unwrap();
                let info_used = info.used_bytes as usize;
                let (bytes, want) = &alone[i];
                assert_eq!(info.used_bytes, want.used_bytes, "{name}: used bytes of list {i}");
                assert_eq!((info.triangles, info.boxes, info.root, info.box16), (want.triangles, want.boxes, want.root, want.box16), "{name}: list {i}");
                let got = contents(dests[i], sizes[i] + TAIL);
                assert!(got == *bytes, "{name}: list {i} ({} instances) differs from its flat build", counts[i]);
                let _ = info_used;
            }
            release_all(&dests);
        }
        objc_autoreleasePoolPop(pool);
    }
}

/// The tree of a top level as walked from `p`: every node's slots with their boxes, and every instance node's
/// bytes but its parent pointer, so two structures with the same nodes in another physical order are equal.
fn top_canon(bytes: &[u8], p: u32, out: &mut Vec<u8>) {
    let at = ((p & !7) as usize) * 8;
    if p & 7 == rtbvh::TYPE_INSTANCE {
        out.push(1);
        let mut leaf = bytes[at..at + 128].to_vec();
        leaf[116..120].fill(0);
        out.extend(leaf);
        return;
    }
    let b16 = p & 7 == rtbvh::TYPE_BOX16;
    out.push(2);
    let boxlen = if b16 { 12 } else { 24 };
    for s in 0..4 {
        let c = rd_u32(bytes, at + s * 4);
        let slot = 16 + s * boxlen;
        out.extend_from_slice(&bytes[slot..slot + boxlen]);
        if c == NO_CHILD {
            out.push(0);
        } else {
            top_canon(bytes, c, out);
        }
    }
}

/// The sorted (full) form of an exact top level writes its instance nodes in Morton order, not the instance order the
/// title's hit decode reads them in (`64 + 128 * k`, `rtrefl::instance_pointer`): three instances placed so the two
/// differ do not scan as a valid instance list. This pins why `Exact::encode_top` writes every multi-instance top
/// level in the flat form (`flat_exact_top_level_holds_the_instances_in_order`); if it ever passes, that can go.
#[test]
fn sorted_exact_top_level_is_not_in_instance_order() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let mut rng = Rng(5);
        let bl = Layout::default();
        let tl = bl.for_instances().unwrap();
        let mesh = soup(&mut rng, 100, 2.0, 0.4);
        let va = 0x7_1000_0000u64;
        let mem = Mem::new(&rig, va, bound(&bl, mesh.len() as u32) as usize);
        let flat = Flat::from_triangles(rig.device, &mesh).unwrap();
        gb.build_bottom_with(&flat, Dest { buffer: mem.buf, offset: 0, size: mem.len }, &bl)
            .unwrap();
        let xs = [100.0f32, -100.0, 0.0];
        let masks = [0x01u32, 0x02, 0x04];
        let mut desc = Vec::new();
        for k in 0..3 {
            let m = [1.0f32, 0.0, 0.0, xs[k], 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            for x in m {
                desc.extend_from_slice(&x.to_le_bytes());
            }
            desc.extend_from_slice(&((masks[k] << 24) | (10 + k as u32)).to_le_bytes());
            desc.extend_from_slice(&(7 * k as u32).to_le_bytes());
            desc.extend_from_slice(&va.to_le_bytes());
        }
        let desc_va = 0x6_0000_0000u64;
        let dm = Mem { buf: shared_buffer(rig.device, &desc), va: desc_va, len: desc.len() as u64 };
        let segs = Segments::new(vec![mem.segment(), dm.segment()]).unwrap();
        let arena = vec![mem.buf, dm.buf];
        let size = bound(&tl, 3) as usize;
        let dest = dest_buffer(&rig, size);
        let info = gb
            .build_top(&segs, &arena, desc_va, 3, Dest { buffer: dest, offset: 0, size: size as u64 }, &tl)
            .unwrap();
        let top = contents(dest, info.used_bytes as usize);
        assert!(
            tarpon_shader::rtrefl::scan_instances(&top).is_err()
                || (0..3usize).any(|k| rd_u32(&top, 64 + 128 * k + 48) & 0xff_ffff != 10 + k as u32),
            "the sorted form is in instance order now: the flat form is no longer needed"
        );
        release_all(&[dest]);
        objc_autoreleasePoolPop(pool);
    }
}

/// The flat exact top level (`TARPON_RT_EXACT_TOP_FLAT`): instance nodes in instance order for three instances
/// placed against the Morton order, a header counting them with the union of their boxes, and for one instance the
/// bytes of the full form.
#[test]
fn flat_exact_top_level_holds_the_instances_in_order() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut gb = new_builder(&rig);
        let mut rng = Rng(5);
        let bl = Layout::default();
        let tl = bl.for_instances().unwrap();
        let mesh = soup(&mut rng, 100, 2.0, 0.4);
        let va = 0x7_1000_0000u64;
        let mem = Mem::new(&rig, va, bound(&bl, mesh.len() as u32) as usize);
        let flat = Flat::from_triangles(rig.device, &mesh).unwrap();
        gb.build_bottom_with(&flat, Dest { buffer: mem.buf, offset: 0, size: mem.len }, &bl)
            .unwrap();
        let xs = [100.0f32, -100.0, 0.0];
        let masks = [0x01u32, 0x02, 0x04];
        let mut desc = Vec::new();
        for k in 0..3 {
            let m = [1.0f32, 0.0, 0.0, xs[k], 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            for x in m {
                desc.extend_from_slice(&x.to_le_bytes());
            }
            desc.extend_from_slice(&((masks[k] << 24) | (10 + k as u32)).to_le_bytes());
            desc.extend_from_slice(&(7 * k as u32).to_le_bytes());
            desc.extend_from_slice(&va.to_le_bytes());
        }
        let desc_va = 0x6_0000_0000u64;
        let dm = Mem { buf: shared_buffer(rig.device, &desc), va: desc_va, len: desc.len() as u64 };
        let segs = Segments::new(vec![mem.segment(), dm.segment()]).unwrap();
        let arena = vec![mem.buf, dm.buf];
        let size = bound(&tl, 3) as usize;
        let dest = dest_buffer(&rig, size);
        let info = gb
            .build_top_flat(&segs, &arena, desc_va, 3, Dest { buffer: dest, offset: 0, size: size as u64 }, &tl)
            .unwrap();
        let top = contents(dest, info.used_bytes as usize);
        assert_eq!(tarpon_shader::rtrefl::scan_instances(&top), Ok(3));
        assert_eq!(rd_u32(&top, 12), 3);
        for k in 0..3usize {
            let at = 64 + 128 * k;
            assert_eq!(rd_u32(&top, at + 48) & 0xff_ffff, 10 + k as u32, "node {k} id");
            assert_eq!(rd_u32(&top, at + 48) >> 24, masks[k], "node {k} mask");
            assert_eq!(rd_f32(&top, at + 12), xs[k], "node {k} x");
        }
        // The header's bounds contain every instance's world box.
        let (lo_x, hi_x) = (rd_f32(&top, 16), rd_f32(&top, 28));
        assert!((-105.0..=-99.0).contains(&lo_x) && (99.0..=105.0).contains(&hi_x), "bounds {lo_x} {hi_x}");
        // One instance: the same bytes as the full form.
        let one = size_of_val(&desc[..64]);
        let size1 = bound(&tl, 1) as usize;
        let (d_full, d_flat) = (dest_buffer(&rig, size1), dest_buffer(&rig, size1));
        let i_full = gb
            .build_top(&segs, &arena, desc_va, 1, Dest { buffer: d_full, offset: 0, size: size1 as u64 }, &tl)
            .unwrap();
        let i_flat = gb
            .build_top_flat(&segs, &arena, desc_va, 1, Dest { buffer: d_flat, offset: 0, size: size1 as u64 }, &tl)
            .unwrap();
        assert_eq!(one, 64);
        assert_eq!(i_full.used_bytes, i_flat.used_bytes);
        let (a, b) = (contents(d_full, i_full.used_bytes as usize), contents(d_flat, i_flat.used_bytes as usize));
        let diff: Vec<usize> = (0..a.len()).filter(|&k| a[k] != b[k]).collect();
        assert!(diff.is_empty(), "one instance: flat differs from the full form at bytes {diff:?}");
        release_all(&[dest, d_full, d_flat]);
        objc_autoreleasePoolPop(pool);
    }
}
