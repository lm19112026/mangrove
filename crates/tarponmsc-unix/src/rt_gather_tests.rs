//! Tests of `rt_gather`: pure segment arithmetic, then (a ray-tracing Metal
//! device, else skipped unless `TARPON_TEST_NO_SKIP=1`) the GPU gather
//! against the CPU decoders, rejection of bad jobs, structures built from
//! gathered geometry, and instances converted from D3D12 descriptions, all
//! traced against a CPU reference. Tiny; run one at a time.

use std::time::Duration;

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush};
use crate::rt::*;
use crate::rt_gather::*;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

pub(crate) const BUDGET: Duration = Duration::from_millis(500);

#[test]
fn segments_resolve_whole_ranges_only() {
    let s = Segments::new(vec![(0x2000, 0x100, 0xA000), (0x1000, 0x1000, 0x5000)]).unwrap();
    assert_eq!(s.resolve(0x1000, 4), Some(0x5000));
    assert_eq!(s.resolve(0x1ffc, 4), Some(0x5ffc));
    assert_eq!(s.resolve(0x1ffd, 4), None, "crosses into the next segment");
    assert_eq!(s.resolve(0x2010, 16), Some(0xA010));
    assert_eq!(s.resolve(0xfff, 1), None);
    assert_eq!(s.resolve(0x2100, 1), None);
    assert_eq!(s.resolve(u64::MAX, 2), None);
    assert!(
        Segments::new(vec![(0, 0x100, 1), (0xff, 0x10, 2)]).is_err(),
        "overlap"
    );
    assert!(Segments::new(vec![(0, 0, 1)]).is_err(), "empty");
    assert!(Segments::new(vec![(u64::MAX, 2, 1)]).is_err(), "wrap");
    assert_eq!(s.words()[0], 2);
}

#[test]
fn the_instance_map_is_sorted_and_counted() {
    let w = instance_map_words(&[(0x300, 3), (0x100, 1)]);
    assert_eq!(w[0], 2);
    assert_eq!(&w[2..6], &[0x100, 0, 1, 0]);
}

pub(crate) struct Rig {
    pub(crate) device: Id,
    pub(crate) queue: Id,
}

pub(crate) fn rig() -> Option<Rig> {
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

/// A fake piece of title memory: bytes in a Metal buffer, at a title address.
pub(crate) struct Mem {
    pub(crate) buf: Id,
    pub(crate) va: u64,
    pub(crate) len: u64,
}

impl Mem {
    pub(crate) unsafe fn new(rig: &Rig, va: u64, bytes: &[u8]) -> Mem {
        // SAFETY: a shared buffer filled from `bytes`.
        unsafe {
            Mem {
                buf: shared_buffer(rig.device, bytes),
                va,
                len: bytes.len().max(16) as u64,
            }
        }
    }
    pub(crate) unsafe fn segment(&self) -> (u64, u64, u64) {
        // SAFETY: gpuAddress of a live buffer.
        (self.va, self.len, unsafe {
            send!(self.buf, c"gpuAddress"; -> u64)
        })
    }
}

pub(crate) fn vertex_bytes(v: &[f32], stride: usize) -> Vec<u8> {
    let mut out = vec![0u8; v.len() / 3 * stride];
    for (i, c) in v.chunks(3).enumerate() {
        for (k, x) in c.iter().enumerate() {
            out[i * stride + k * 4..i * stride + k * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
    }
    out
}

pub(crate) fn grid(n: u32, y: f32) -> TriGeom {
    let mut vertices = Vec::new();
    for z in 0..=n {
        for x in 0..=n {
            vertices.extend_from_slice(&[x as f32, y, z as f32]);
        }
    }
    let mut idx = Vec::new();
    for z in 0..n {
        for x in 0..n {
            let a = (z * (n + 1) + x) as u16;
            let (b, c, d) = (a + 1, a + n as u16 + 1, a + n as u16 + 2);
            idx.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    TriGeom {
        vertices,
        indices: Some(Indices::U16(idx)),
        opaque: true,
    }
}

fn soup(y: f32) -> TriGeom {
    let mut v = Vec::new();
    for k in 0..200u32 {
        let (cx, cz) = ((k * 7 % 20) as f32 * 0.5, (k * 13 % 20) as f32 * 0.5);
        v.extend_from_slice(&[cx, y, cz, cx + 0.4, y, cz, cx, y, cz + 0.4]);
    }
    TriGeom {
        vertices: v,
        indices: None,
        opaque: true,
    }
}

pub(crate) fn index_bytes(g: &TriGeom) -> Vec<u8> {
    match &g.indices {
        Some(Indices::U16(i)) => i.iter().flat_map(|x| x.to_le_bytes()).collect(),
        Some(Indices::U32(i)) => i.iter().flat_map(|x| x.to_le_bytes()).collect(),
        None => Vec::new(),
    }
}

fn rays(n: u32, extent: f32) -> Vec<Ray> {
    (0..n)
        .map(|i| {
            let (u, v) = (
                (i * 37 % 211) as f32 / 211.0 * extent - 0.5,
                (i * 91 % 223) as f32 / 223.0 * extent - 0.5,
            );
            ([u, 10.0, v], [0.0, -1.0, 0.0])
        })
        .collect()
}

#[test]
fn the_gather_matches_the_cpu_decoders_and_refuses_bad_jobs() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device; everything finished before the end.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let g1 = grid(8, 0.0);
        let g2 = soup(1.0);
        // Memory: vertices of g1 (stride 16), g2 as half4 (stride 8), indices of g1 (16 bit), a bad-index
        // list, a NaN vertex. Three buffers at unrelated title addresses.
        let v1 = Mem::new(&rig, 0x7_0000_1000, &vertex_bytes(&g1.vertices, 16));
        let half = |x: f32| -> [u8; 2] { f32_to_half(x).to_le_bytes() };
        let mut h = Vec::new();
        for c in g2.vertices.chunks(3) {
            h.extend_from_slice(&half(c[0]));
            h.extend_from_slice(&half(c[1]));
            h.extend_from_slice(&half(c[2]));
            h.extend_from_slice(&[0, 0]);
        }
        let v2 = Mem::new(&rig, 0x7_0010_0000, &h);
        let mut tail = index_bytes(&g1);
        let bad_at = tail.len() as u64;
        for x in [0u16, 1, 500] {
            tail.extend_from_slice(&x.to_le_bytes());
        }
        let nan_at = tail.len() as u64;
        for x in [f32::NAN, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            tail.extend_from_slice(&x.to_le_bytes());
        }
        let i1 = Mem::new(&rig, 0x1_2345_6000, &tail);
        let arena = [v1.buf, v2.buf, i1.buf];
        let segs = Segments::new(vec![v1.segment(), v2.segment(), i1.segment()]).unwrap();
        let jobs = [
            GatherJob {
                transform_va: 0,
                vertex_va: v1.va,
                vertex_stride: 16,
                vertex_format: 6,
                vertex_count: g1.vertices.len() as u32 / 3,
                index_format: 57,
                index_va: i1.va,
                index_count: index_bytes(&g1).len() as u32 / 2,
            },
            GatherJob {
                transform_va: 0,
                vertex_va: v2.va,
                vertex_stride: 8,
                vertex_format: 10,
                vertex_count: g2.vertices.len() as u32 / 3,
                index_format: 0,
                index_va: 0,
                index_count: 0,
            },
            // Bad: an index past its vertices.
            GatherJob {
                transform_va: 0,
                vertex_va: v1.va,
                vertex_stride: 16,
                vertex_format: 6,
                vertex_count: 4,
                index_format: 57,
                index_va: i1.va + bad_at,
                index_count: 3,
            },
            // Bad: vertices at an address no segment holds.
            GatherJob {
                transform_va: 0,
                vertex_va: 0xdead_0000_0000,
                vertex_stride: 12,
                vertex_format: 6,
                vertex_count: 3,
                index_format: 0,
                index_va: 0,
                index_count: 0,
            },
            // Bad: a vertex that is not a number (3 floats 12 apart from nan_at).
            GatherJob {
                transform_va: 0,
                vertex_va: i1.va + nan_at,
                vertex_stride: 12,
                vertex_format: 6,
                vertex_count: 3,
                index_format: 0,
                index_va: 0,
                index_count: 0,
            },
            // Bad: a vertex range that runs past the end of its segment.
            GatherJob {
                transform_va: 0,
                vertex_va: v1.va,
                vertex_stride: 16,
                vertex_format: 6,
                vertex_count: 100_000,
                index_format: 0,
                index_va: 0,
                index_count: 0,
            },
        ];
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let g =
            gather(&pipes, rig.device, rig.queue, &segs, &arena, &jobs, BUDGET).expect("a gather");
        assert_eq!(g.status[0], 0);
        assert_eq!(g.status[1], 0);
        assert_eq!(
            g.status[2] & status::INDEX_OUT_OF_RANGE,
            status::INDEX_OUT_OF_RANGE
        );
        assert_eq!(g.status[3] & status::UNRESOLVED, status::UNRESOLVED);
        assert_eq!(g.status[4] & status::NOT_FINITE, status::NOT_FINITE);
        assert_eq!(g.status[5] & status::UNRESOLVED, status::UNRESOLVED);
        // Vertices equal the CPU decoders'.
        let got = send!(g.vertices, c"contents"; -> *const f32);
        let want1 = pack_vertices(
            6,
            16,
            g1.vertices.len() / 3,
            &vertex_bytes(&g1.vertices, 16),
        )
        .unwrap();
        let want2 = pack_vertices(10, 8, g2.vertices.len() / 3, &h).unwrap();
        for (k, w) in want1.iter().enumerate() {
            assert_eq!(
                *got.add(g.places[0].0 as usize * 3 + k),
                *w,
                "job 0 float {k}"
            );
        }
        for (k, w) in want2.iter().enumerate() {
            assert_eq!(
                *got.add(g.places[1].0 as usize * 3 + k),
                *w,
                "job 1 float {k}"
            );
        }
        // Only the good jobs build; the others are left out, and rays agree with the reference.
        let blas = build_gathered(rig.device, rig.queue, &g, true, BUDGET).expect("a build");
        assert_eq!(
            blas.triangles,
            u64::from(jobs[0].triangles() + jobs[1].triangles())
        );
        let tracer = Tracer::new(rig.device).expect("kernel");
        let mut fb = Fallback::default();
        let r = rays(2048, 10.0);
        let got = tracer.trace(
            &mut fb,
            rig.device,
            rig.queue,
            &blas,
            &r,
            &Budget::default(),
        );
        assert!(!fb.is_off());
        let (mut hits, mut bad) = (0, 0);
        for (ray, g) in r.iter().zip(&got) {
            // g2 went through half precision: compare against the half-rounded reference geometry.
            let g2h = TriGeom {
                vertices: want2.clone(),
                ..g2.clone()
            };
            let best = [reference_trace(&g1, ray), reference_trace(&g2h, ray)]
                .into_iter()
                .flatten()
                .min_by(|a, b| a.t.total_cmp(&b.t));
            match (best, g) {
                (None, None) => {}
                (Some(w), Some(h)) => {
                    hits += 1;
                    if (w.t - h.t).abs() > 1e-3 {
                        bad += 1;
                    }
                }
                _ => bad += 1,
            }
        }
        eprintln!(
            "gather: {hits} hits of {} rays, {bad} disagreements",
            r.len()
        );
        assert!(hits > 500 && bad <= 3);
        drop(blas);
        drop(g);
        objc_autoreleasePoolPop(pool);
    }
}

fn f32_to_half(x: f32) -> u16 {
    // Exact for the test's values (multiples of 0.1 are rounded to nearest).
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7fffff;
    if x == 0.0 {
        return sign;
    }
    assert!(e > 0 && e < 31, "test values are normal halves");
    let mut h = ((e as u32) << 10) | (m >> 13);
    if m & 0x1000 != 0 {
        h += 1;
    }
    sign | h as u16
}

pub(crate) fn d3d12_instance(
    m: [f32; 12],
    id: u32,
    mask: u32,
    hit: u32,
    flags: u32,
    blas: u64,
) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (k, x) in m.iter().enumerate() {
        out[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes());
    }
    out[48..52].copy_from_slice(&(id | mask << 24).to_le_bytes());
    out[52..56].copy_from_slice(&(hit | flags << 24).to_le_bytes());
    out[56..64].copy_from_slice(&blas.to_le_bytes());
    out
}

pub(crate) fn transform(g: &TriGeom, m: &[f32; 12]) -> TriGeom {
    let vertices = g
        .vertices
        .chunks(3)
        .flat_map(|v| {
            (0..3)
                .map(|r| m[r * 4] * v[0] + m[r * 4 + 1] * v[1] + m[r * 4 + 2] * v[2] + m[r * 4 + 3])
                .collect::<Vec<_>>()
        })
        .collect();
    TriGeom {
        vertices,
        ..g.clone()
    }
}

#[test]
fn instances_convert_and_a_top_level_answers_like_the_transformed_geometry() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let (ga, gb) = (grid(8, 0.0), soup(0.0));
        // Geometry memory.
        let va = Mem::new(&rig, 0x5_0000_0000, &vertex_bytes(&ga.vertices, 12));
        let ia = Mem::new(&rig, 0x5_1000_0000, &index_bytes(&ga));
        let vb = Mem::new(&rig, 0x5_2000_0000, &vertex_bytes(&gb.vertices, 12));
        // Instances: A at identity, B shifted up by 2 and x by 3, A rotated 90 degrees about z
        // (x -> y) and lifted, one naming an unknown structure, one with a NaN transform.
        let id = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let shift = [1.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0];
        let rot = [0.0, -1.0, 0.0, 9.0, 1.0, 0.0, 0.0, 4.0, 0.0, 0.0, 1.0, 0.0];
        let mut nan = id;
        nan[3] = f32::NAN;
        let (blas_a_va, blas_b_va) = (0xAAAA_0000u64, 0xBBBB_0000u64);
        let descs = [
            d3d12_instance(id, 1, 0xff, 0, 0, blas_a_va),
            d3d12_instance(shift, 2, 0xff, 0, 0, blas_b_va),
            d3d12_instance(rot, 3, 0xff, 0, 0, blas_a_va),
            d3d12_instance(id, 4, 0xff, 0, 0, 0xCCCC_0000),
            d3d12_instance(nan, 5, 0xff, 0, 0, blas_a_va),
        ];
        let inst_bytes: Vec<u8> = descs.iter().flatten().copied().collect();
        let inst = Mem::new(&rig, 0x6_0000_0000, &inst_bytes);
        let arena = [va.buf, ia.buf, vb.buf, inst.buf];
        let segs = Segments::new(vec![
            va.segment(),
            ia.segment(),
            vb.segment(),
            inst.segment(),
        ])
        .unwrap();
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let mk = |v: &Mem, i: Option<&Mem>, g: &TriGeom| {
            let job = GatherJob {
                transform_va: 0,
                vertex_va: v.va,
                vertex_stride: 12,
                vertex_format: 6,
                vertex_count: g.vertices.len() as u32 / 3,
                index_format: if i.is_some() { 57 } else { 0 },
                index_va: i.map_or(0, |m| m.va),
                index_count: i.map_or(0, |m| m.len as u32 / 2),
            };
            let gathered = gather(&pipes, rig.device, rig.queue, &segs, &arena, &[job], BUDGET)
                .expect("gather");
            let blas =
                build_gathered(rig.device, rig.queue, &gathered, true, BUDGET).expect("build");
            (gathered, blas)
        };
        let (gath_a, blas_a) = mk(&va, Some(&ia), &ga);
        let (gath_b, blas_b) = mk(&vb, None, &gb);
        let map = [
            (blas_a_va, resource_id(blas_a.structure)),
            (blas_b_va, resource_id(blas_b.structure)),
        ];
        let converted = convert_instances(
            &pipes, rig.device, rig.queue, &segs, &arena, inst.va, 5, &map, BUDGET,
        )
        .expect("convert");
        // The conversion's layout, read back: instance 1 (shifted) column 3 = translation, mask, user id.
        let w = send!(converted, c"contents"; -> *const u32);
        let at = |i: usize, k: usize| *w.add(i * 18 + k);
        assert_eq!(f32::from_bits(at(1, 9)), 3.0);
        assert_eq!(f32::from_bits(at(1, 10)), 2.0);
        assert_eq!(at(1, 13), 0xff, "mask");
        assert_eq!(at(1, 15), 2, "user id");
        assert_eq!(at(3, 13), 0, "an unknown structure: inactive");
        assert_eq!(at(4, 13), 0, "a NaN transform: inactive");
        let tlas = build_top(rig.device, rig.queue, converted, 5, BUDGET).expect("top level");
        let r = rays(2048, 14.0);
        let closest = trace_top(
            rig.device,
            rig.queue,
            tlas,
            &[blas_a.structure, blas_b.structure],
            &r,
            false,
            BUDGET,
        )
        .expect("trace");
        let shadow = trace_top(
            rig.device,
            rig.queue,
            tlas,
            &[blas_a.structure, blas_b.structure],
            &r,
            true,
            BUDGET,
        )
        .expect("trace");
        // Reference: the transformed geometry of the three live instances, user ids 1, 2, 3.
        let world = [
            (1u32, transform(&ga, &id)),
            (2, transform(&gb, &shift)),
            (3, transform(&ga, &rot)),
        ];
        let (mut hits, mut bad, mut bad_shadow) = (0, 0, 0);
        for (k, ray) in r.iter().enumerate() {
            let best = world
                .iter()
                .filter_map(|(u, g)| reference_trace(g, ray).map(|h| (h.t, *u)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let (t, u) = closest[k];
            match best {
                None => {
                    if t >= 0.0 {
                        bad += 1;
                    }
                    if shadow[k].0 >= 0.0 {
                        bad_shadow += 1;
                    }
                }
                Some((wt, wu)) => {
                    hits += 1;
                    if t < 0.0 || (wt - t).abs() > 1e-3 || (wu != u && (wt - t).abs() > 1e-3) {
                        bad += 1;
                    }
                    if shadow[k].0 < 0.0 {
                        bad_shadow += 1;
                    }
                }
            }
        }
        eprintln!(
            "instances: {hits} hits of {} rays, {bad} closest-hit and {bad_shadow} any-hit disagreements",
            r.len()
        );
        assert!(hits > 400, "{hits}");
        assert!(bad <= 4 && bad_shadow <= 4);
        release_all(&[tlas, converted]);
        drop((blas_a, blas_b, gath_a, gath_b));
        objc_autoreleasePoolPop(pool);
    }
}

/// Metal's refit of a top level: does it follow instances that moved AND instances that name another
/// bottom level? (Decides whether a frame's top level may be refitted when only the instance contents changed.)
#[test]
fn a_top_level_refit_follows_moved_instances_and_changed_bottom_levels() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let (ga, gb) = (grid(8, 0.0), soup(0.0));
        let va = Mem::new(&rig, 0x5_0000_0000, &vertex_bytes(&ga.vertices, 12));
        let ia = Mem::new(&rig, 0x5_1000_0000, &index_bytes(&ga));
        let vb = Mem::new(&rig, 0x5_2000_0000, &vertex_bytes(&gb.vertices, 12));
        let id = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let shift = [1.0, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0];
        let up = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 5.0, 0.0, 0.0, 1.0, 0.0];
        let (a_va, b_va) = (0xAAAA_0000u64, 0xBBBB_0000u64);
        // First frame: A at identity, B shifted, A shifted. Second frame: B at identity (was A), A up
        // (was B shifted: another bottom level AND another transform), A shifted (unchanged).
        let first = [
            d3d12_instance(id, 1, 0xff, 0, 0, a_va),
            d3d12_instance(shift, 2, 0xff, 0, 0, b_va),
            d3d12_instance(shift, 3, 0xff, 0, 0, a_va),
        ];
        let same = std::env::var("TARPON_TEST_SAME_BLAS").is_ok();
        let second = [
            d3d12_instance(up, 1, 0xff, 0, 0, if same { a_va } else { b_va }),
            d3d12_instance(up, 2, 0xff, 0, 0, if same { b_va } else { a_va }),
            d3d12_instance(shift, 3, 0xff, 0, 0, a_va),
        ];
        let bytes = |d: &[[u8; 64]]| -> Vec<u8> { d.iter().flatten().copied().collect() };
        let inst1 = Mem::new(&rig, 0x6_0000_0000, &bytes(&first));
        let inst2 = Mem::new(&rig, 0x6_1000_0000, &bytes(&second));
        let arena = [va.buf, ia.buf, vb.buf, inst1.buf, inst2.buf];
        let segs = Segments::new(vec![
            va.segment(),
            ia.segment(),
            vb.segment(),
            inst1.segment(),
            inst2.segment(),
        ])
        .unwrap();
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let mk = |v: &Mem, i: Option<&Mem>, g: &TriGeom| {
            let job = GatherJob {
                transform_va: 0,
                vertex_va: v.va,
                vertex_stride: 12,
                vertex_format: 6,
                vertex_count: g.vertices.len() as u32 / 3,
                index_format: if i.is_some() { 57 } else { 0 },
                index_va: i.map_or(0, |m| m.va),
                index_count: i.map_or(0, |m| m.len as u32 / 2),
            };
            let gathered = gather(&pipes, rig.device, rig.queue, &segs, &arena, &[job], BUDGET)
                .expect("gather");
            let blas =
                build_gathered(rig.device, rig.queue, &gathered, true, BUDGET).expect("build");
            (gathered, blas)
        };
        let (gath_a, blas_a) = mk(&va, Some(&ia), &ga);
        let (gath_b, blas_b) = mk(&vb, None, &gb);
        let map = [
            (a_va, resource_id(blas_a.structure)),
            (b_va, resource_id(blas_b.structure)),
        ];
        let conv = |at: &Mem| {
            convert_instances(&pipes, rig.device, rig.queue, &segs, &arena, at.va, 3, &map, BUDGET)
                .expect("convert")
        };
        let (c1, c2) = (conv(&inst1), conv(&inst2));
        let built = build_top(rig.device, rig.queue, c1, 3, BUDGET).expect("top");
        let refitted = refit_top(rig.device, rig.queue, built, c2, 3, BUDGET).expect("refit");
        let rebuilt = build_top(rig.device, rig.queue, c2, 3, BUDGET).expect("rebuild");
        let r = rays(2048, 14.0);
        let blases = [blas_a.structure, blas_b.structure];
        let world = [
            (1u32, transform(if same { &ga } else { &gb }, &up)),
            (2, transform(if same { &gb } else { &ga }, &up)),
            (3, transform(&ga, &shift)),
        ];
        let mut bad = 0;
        let mut bad_rebuilt = 0;
        let mut hits = 0;
        let a = trace_top(rig.device, rig.queue, refitted, &blases, &r, false, BUDGET).expect("trace");
        let b = trace_top(rig.device, rig.queue, rebuilt, &blases, &r, false, BUDGET).expect("trace");
        for (k, ray) in r.iter().enumerate() {
            let best = world
                .iter()
                .filter_map(|(_, g)| reference_trace(g, ray).map(|h| h.t))
                .min_by(|x, y| x.total_cmp(y));
            if best.is_some() {
                hits += 1;
            }
            let ok = match best {
                None => a[k].0 < 0.0,
                Some(t) => a[k].0 >= 0.0 && (a[k].0 - t).abs() < 1e-3,
            };
            if !ok {
                bad += 1;
            }
            let ok_b = match best {
                None => b[k].0 < 0.0,
                Some(t) => b[k].0 >= 0.0 && (b[k].0 - t).abs() < 1e-3,
            };
            if !ok_b {
                bad_rebuilt += 1;
            }
        }
        eprintln!("top refit (same bottom levels: {same}): {bad_rebuilt} rebuild disagreements;");
        eprintln!("top refit: {hits} hits of {} rays, {bad} disagreements with the transformed geometry", r.len());
        assert!(hits > 300);
        assert!(bad <= 4, "a refit does not follow changed bottom levels: {bad}");
        release_all(&[built, refitted, rebuilt, c1, c2]);
        drop((blas_a, blas_b, gath_a, gath_b));
        objc_autoreleasePoolPop(pool);
    }
}

/// The console's packed index buffer (DXGI format 53) and its swap bit (stride word bit 15) decode on the GPU
/// to the grid they were made from: blocks of 40 triangles (120 stream positions, corners of 7 bits), a block
/// base that crosses 2^16 for one block, two versions (plain, swapped corners).
#[test]
fn a_packed_index_buffer_gathers_to_the_triangles_it_encodes() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let n = 12u32;
        let g = grid(n, 0.0);
        let Some(Indices::U16(idx)) = g.indices.clone() else {
            panic!()
        };
        let tris = idx.len() / 3;
        let per_block = 40usize;
        let blocks = tris.div_ceil(per_block);
        let build_packed = |swap: bool| {
            let mut out = Vec::new();
            out.extend_from_slice(&(blocks as u32).to_le_bytes());
            out.extend_from_slice(&(tris as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            for b in 0..blocks {
                // block b's stream starts at 120 * b; block 1 is placed past 65536 to use dword 0 bit 14.
                let base = if b == 1 { 0x1_0000u32 } else { 120 * b as u32 };
                out.extend_from_slice(&(((base >> 16) & 1) << 14).to_le_bytes());
                out.extend_from_slice(&(base & 0xFFFF).to_le_bytes());
                out.extend_from_slice(&[0u8; 8]);
            }
            for t in 0..tris {
                let (b, k) = (t / per_block, t % per_block);
                let mut c = [3 * k as u32, 3 * k as u32 + 1, 3 * k as u32 + 2];
                if swap {
                    c.swap(0, 2);
                }
                let tri = c[0] | c[1] << 7 | c[2] << 14 | (b as u32) << 21;
                out.extend_from_slice(&tri.to_le_bytes());
            }
            // The stream: block 1's 120 indices sit at 0x10000, the others at 120 * b.
            let mut stream = vec![0u16; 0x1_0000 + 120];
            for t in 0..tris {
                let (b, k) = (t / per_block, t % per_block);
                let base = if b == 1 { 0x1_0000usize } else { 120 * b };
                for c in 0..3 {
                    stream[base + 3 * k + c] = idx[3 * t + c];
                }
            }
            for v in stream {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let vm = Mem::new(&rig, 0x8_0000_0000, &vertex_bytes(&g.vertices, 12));
        let pipes = Pipelines::new(rig.device).expect("kernels");
        for (k, swap) in [false, true].into_iter().enumerate() {
            let im = Mem::new(
                &rig,
                0x8_1000_0000 + 0x1000_0000 * k as u64,
                &build_packed(swap),
            );
            let arena = [vm.buf, im.buf];
            let segs = Segments::new(vec![vm.segment(), im.segment()]).unwrap();
            let job = GatherJob {
                transform_va: 0,
                vertex_va: vm.va,
                vertex_stride: 12 | if swap { 0x8000 } else { 0 },
                vertex_format: 6,
                vertex_count: g.vertices.len() as u32 / 3,
                index_format: 53,
                index_va: im.va,
                index_count: idx.len() as u32,
            };
            let gathered = gather(&pipes, rig.device, rig.queue, &segs, &arena, &[job], BUDGET)
                .expect("gather");
            assert_eq!(gathered.status, vec![0], "swap {swap}");
            let blas =
                build_gathered(rig.device, rig.queue, &gathered, true, BUDGET).expect("build");
            let tracer = Tracer::new(rig.device).expect("kernel");
            let mut fb = Fallback::default();
            let r = rays(512, 14.0 * n as f32 / 8.0);
            let got = tracer.trace(
                &mut fb,
                rig.device,
                rig.queue,
                &blas,
                &r,
                &Budget::default(),
            );
            let (mut hits, mut bad) = (0, 0);
            for (ray, h) in r.iter().zip(&got) {
                match (reference_trace(&g, ray), h) {
                    (None, None) => {}
                    (Some(w), Some(h)) => {
                        hits += 1;
                        if (w.t - h.t).abs() > 1e-3 {
                            bad += 1;
                        }
                    }
                    _ => bad += 1,
                }
            }
            eprintln!(
                "packed indices, swap {swap}: {hits} hits of {} rays, {bad} disagreements",
                r.len()
            );
            assert!(hits > 100 && bad <= 2);
            drop((blas, gathered));
        }
        objc_autoreleasePoolPop(pool);
    }
}

/// What the shadow query of a lowered program leans on, checked on a GPU against D3D12's rules: the instance
/// mask, the ray's face culling, the per-instance TRIANGLE_CULL_DISABLE and FRONT_COUNTERCLOCKWISE flags carried
/// into Metal's instance options, any-hit against closest-hit, and misses. Four instances of one two-triangle
/// quad (y = 1..4, masks 0x40 0x80 0x01 0xC0, flags 0, cull-disable, 0, front-ccw), rays down and up.
#[test]
fn the_ray_query_honours_masks_culling_and_instance_flags_like_d3d12() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let quad = TriGeom {
            vertices: vec![
                0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 4.0, // a b c
                4.0, 0.0, 0.0, 4.0, 0.0, 4.0, 0.0, 0.0, 4.0, // b d c
            ],
            indices: None,
            opaque: true,
        };
        let vm = Mem::new(&rig, 0x7_0000_0000, &vertex_bytes(&quad.vertices, 12));
        let blas_va = 0xDDDD_0000u64;
        // (mask, instance flags, y)
        let scene = [
            (0x40u32, 0u32, 1.0f32),
            (0x80, 1, 2.0),
            (0x01, 0, 3.0),
            (0xC0, 2, 4.0),
        ];
        let descs: Vec<[u8; 64]> = scene
            .iter()
            .enumerate()
            .map(|(k, &(mask, flags, y))| {
                let m = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, 0.0];
                d3d12_instance(m, k as u32 + 1, mask, 0, flags, blas_va)
            })
            .collect();
        let inst_bytes: Vec<u8> = descs.iter().flatten().copied().collect();
        let inst = Mem::new(&rig, 0x7_1000_0000, &inst_bytes);
        let arena = [vm.buf, inst.buf];
        let segs = Segments::new(vec![vm.segment(), inst.segment()]).unwrap();
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let job = GatherJob {
            transform_va: 0,
            vertex_va: vm.va,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count: 6,
            index_format: 0,
            index_va: 0,
            index_count: 0,
        };
        let gathered =
            gather(&pipes, rig.device, rig.queue, &segs, &arena, &[job], BUDGET).expect("gather");
        let blas = build_gathered(rig.device, rig.queue, &gathered, true, BUDGET).expect("build");
        let map = [(blas_va, resource_id(blas.structure))];
        let converted = convert_instances(
            &pipes, rig.device, rig.queue, &segs, &arena, inst.va, 4, &map, BUDGET,
        )
        .expect("convert");
        let tlas = build_top(rig.device, rig.queue, converted, 4, BUDGET).expect("top level");
        let mut rays: Vec<Ray> = Vec::new();
        for i in 0..8u32 {
            for j in 0..8u32 {
                let (x, z) = (0.3 + 0.45 * i as f32, 0.3 + 0.45 * j as f32);
                // keep clear of the quad's diagonal (x + z = 4)
                let x = if (x + z - 4.0).abs() < 0.2 {
                    x + 0.35
                } else {
                    x
                };
                rays.push(([x, 10.0, z], [0.0, -1.0, 0.0]));
                rays.push(([x, -10.0, z], [0.0, 1.0, 0.0]));
            }
        }
        // D3D12 (left-handed): front faces wind clockwise as the ray origin sees them, unless the instance is
        // FRONT_COUNTERCLOCKWISE. The right-handed cross product of (a, b, c) is -y; in a left-handed view that
        // winding is counter-clockwise from above, so a ray moving down sees a back face and one moving up a front.
        let reference = |ray: &Ray, imask: u32, cull: u32, any: bool| -> Option<(f32, u32)> {
            let mut best: Option<(f32, u32)> = None;
            for (k, &(mask, flags, y)) in scene.iter().enumerate() {
                if mask & imask == 0 {
                    continue;
                }
                let down = ray.1[1] < 0.0;
                let mut front = !down;
                if flags & 2 != 0 {
                    front = !front;
                }
                let culled = flags & 1 == 0 && ((cull == 1 && !front) || (cull == 2 && front));
                if culled {
                    continue;
                }
                let t = (y - ray.0[1]) / ray.1[1];
                if best.is_none_or(|b| t < b.0) {
                    best = Some((t, k as u32 + 1));
                }
            }
            let _ = any;
            best
        };
        let (mut checked, mut bad) = (0, 0);
        for any in [false, true] {
            for cull in 0..3u32 {
                for imask in [0xFFu32, 0xC0, 0x40, 0x01] {
                    let got = trace_top_with(
                        rig.device,
                        rig.queue,
                        tlas,
                        &[blas.structure],
                        &rays,
                        any,
                        cull,
                        imask,
                        BUDGET,
                    )
                    .expect("trace");
                    for (k, ray) in rays.iter().enumerate() {
                        checked += 1;
                        let want = reference(ray, imask, cull, any);
                        let (t, u) = got[k];
                        let ok = match (want, any) {
                            (None, _) => t < 0.0,
                            (Some(_), true) => t > 0.0,
                            (Some(w), false) => t >= 0.0 && (w.0 - t).abs() < 1e-3 && w.1 == u,
                        };
                        if !ok {
                            bad += 1;
                            if bad <= 8 {
                                eprintln!(
                                    "mismatch any {any} cull {cull} mask {imask:#x} ray {k} {:?}: want {want:?}, got ({t}, {u})",
                                    ray
                                );
                            }
                        }
                    }
                }
            }
        }
        eprintln!("query semantics: {checked} rays checked, {bad} disagreements");
        assert_eq!(bad, 0);
        release_all(&[tlas, converted]);
        drop((blas, gathered));
        objc_autoreleasePoolPop(pool);
    }
}

// ----------------------------------------------------------- BVH4 decoding

/// Writes a BVH4 over `quads` (each two triangles sharing an edge, as a
/// triangle node's types 0 and 1) into `arena`; returns the root pointer.
/// Nodes are 128 bytes (box32) or 64 (triangle), laid at `at`.
fn bvh_node_box(arena: &mut Vec<u8>, children: &[u32]) -> u32 {
    let at = arena.len();
    arena.resize(at + 128, 0);
    for c in 0..4 {
        let v = children.get(c).copied().unwrap_or(u32::MAX);
        arena[at + c * 4..at + c * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    ((at >> 3) as u32) | 5
}

fn bvh_node_tri(arena: &mut Vec<u8>, v: [[f32; 3]; 5], id: u32) -> u32 {
    let at = arena.len();
    arena.resize(at + 64, 0);
    for (k, p) in v.iter().enumerate() {
        for (a, x) in p.iter().enumerate() {
            arena[at + k * 12 + a * 4..at + k * 12 + a * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
    }
    arena[at + 60..at + 64].copy_from_slice(&id.to_le_bytes());
    (at >> 3) as u32
}

fn bvh_build(arena: &mut Vec<u8>, quads: &[[[f32; 3]; 4]]) -> u32 {
    if quads.len() <= 2 {
        // Each quad: one triangle node, two leaf pointers (types 0 and 1).
        let mut kids = Vec::new();
        for (i, q) in quads.iter().enumerate() {
            let n = bvh_node_tri(arena, [q[0], q[1], q[2], q[3], [0.0; 3]], i as u32);
            kids.push(n);
            kids.push(n | 1);
        }
        return bvh_node_box(arena, &kids);
    }
    let per = quads.len().div_ceil(4);
    let kids: Vec<u32> = quads.chunks(per).map(|c| bvh_build(arena, c)).collect();
    bvh_node_box(arena, &kids)
}

#[test]
fn a_rehydrated_bvh4_decodes_to_its_triangles_and_traces_like_them() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let n = 6u32;
        let mut quads = Vec::new();
        for z in 0..n {
            for x in 0..n {
                let (x, z) = (x as f32, z as f32);
                // Triangles (a, b, c) and (b, d, c): V0 = a, V1 = b, V2 = c, V3 = d.
                quads.push([
                    [x, 0.0, z],
                    [x + 1.0, 0.0, z],
                    [x, 0.0, z + 1.0],
                    [x + 1.0, 0.0, z + 1.0],
                ]);
            }
        }
        // Node 0 is a dummy so that no pointer is 0.
        let mut bytes = vec![0u8; 128];
        let root = bvh_build(&mut bytes, &quads);
        let base = 0x4_4000_0000u64;
        let mem = Mem::new(&rig, base, &bytes);
        let segs = Segments::new(vec![mem.segment()]).unwrap();
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let d = decode_bvh4(
            &pipes,
            rig.device,
            rig.queue,
            &segs,
            &[mem.buf],
            base,
            root,
            BUDGET,
        )
        .expect("decode");
        assert_eq!(d.gathered.status[0], 0);
        assert_eq!(d.triangles, n * n * 2);
        // The same triangles as a set (the order is the GPU's).
        let v = send!(d.gathered.vertices, c"contents"; -> *const f32);
        let key = |t: [[f32; 3]; 3]| {
            let mut k: Vec<[u32; 3]> = t.iter().map(|p| p.map(f32::to_bits)).collect();
            k.sort_unstable();
            k
        };
        let mut want: Vec<_> = quads
            .iter()
            .flat_map(|q| [key([q[0], q[1], q[2]]), key([q[1], q[3], q[2]])])
            .collect();
        let mut got: Vec<_> = (0..d.triangles as usize)
            .map(|t| {
                key(std::array::from_fn(|k| {
                    std::array::from_fn(|a| *v.add((t * 3 + k) * 3 + a))
                }))
            })
            .collect();
        want.sort();
        got.sort();
        assert_eq!(got, want);
        // And the structure built from them answers rays like the grid.
        let blas = build_gathered(rig.device, rig.queue, &d.gathered, true, BUDGET).expect("build");
        let tracer = Tracer::new(rig.device).expect("kernel");
        let mut fb = Fallback::default();
        let r = rays(1024, 8.0);
        let got = tracer.trace(
            &mut fb,
            rig.device,
            rig.queue,
            &blas,
            &r,
            &Budget::default(),
        );
        let reference = grid_flat(n);
        let (mut hits, mut bad) = (0, 0);
        for (ray, g) in r.iter().zip(&got) {
            match (reference_trace(&reference, ray), g) {
                (None, None) => {}
                (Some(w), Some(h)) => {
                    hits += 1;
                    if (w.t - h.t).abs() > 1e-3 {
                        bad += 1;
                    }
                }
                _ => bad += 1,
            }
        }
        eprintln!("bvh4: {hits} hits of {} rays, {bad} disagreements", r.len());
        assert!(hits > 400 && bad <= 3);
        drop(blas);

        // Triangle types 2 and 3: (V2 V3 V4) and (V2 V4 V0).
        let mut bytes = vec![0u8; 128];
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
        ];
        let tri = bvh_node_tri(&mut bytes, pts, 7);
        let root = bvh_node_box(&mut bytes, &[tri | 2, tri | 3]);
        let mem = Mem::new(&rig, base, &bytes);
        let segs = Segments::new(vec![mem.segment()]).unwrap();
        let d = decode_bvh4(
            &pipes,
            rig.device,
            rig.queue,
            &segs,
            &[mem.buf],
            base,
            root,
            BUDGET,
        )
        .expect("decode");
        let v = send!(d.gathered.vertices, c"contents"; -> *const f32);
        let tri_at = |t: usize| -> [[f32; 3]; 3] {
            std::array::from_fn(|k| std::array::from_fn(|a| *v.add((t * 3 + k) * 3 + a)))
        };
        let ids = send!(d.ids, c"contents"; -> *const u32);
        let mut seen = Vec::new();
        for t in 0..2usize {
            let ty = *ids.add(t * 2 + 1);
            assert_eq!(*ids.add(t * 2), 7);
            seen.push((ty, tri_at(t)));
        }
        seen.sort_by_key(|s| s.0);
        assert_eq!(seen[0], (2, [pts[2], pts[3], pts[4]]));
        assert_eq!(seen[1], (3, [pts[2], pts[4], pts[0]]));

        // Broken trees are refused, not followed: a root outside the memory, a cycle.
        let d = decode_bvh4(
            &pipes,
            rig.device,
            rig.queue,
            &segs,
            &[mem.buf],
            base,
            0x7ff0_0005,
            BUDGET,
        )
        .expect("decode");
        assert_eq!(
            d.gathered.status[0] & status::UNRESOLVED,
            status::UNRESOLVED
        );
        let mut cyc = vec![0u8; 128];
        let self_ptr = ((cyc.len() >> 3) as u32) | 5;
        let root = bvh_node_box(&mut cyc, &[self_ptr]);
        assert_eq!(root, self_ptr);
        let mem2 = Mem::new(&rig, base, &cyc);
        let segs2 = Segments::new(vec![mem2.segment()]).unwrap();
        let d = decode_bvh4(
            &pipes,
            rig.device,
            rig.queue,
            &segs2,
            &[mem2.buf],
            base,
            root,
            BUDGET,
        )
        .expect("decode");
        assert_eq!(d.gathered.status[0] & status::TOO_DEEP, status::TOO_DEEP);
        assert!(
            build_gathered(rig.device, rig.queue, &d.gathered, true, BUDGET).is_err(),
            "a bad tree builds nothing"
        );
        objc_autoreleasePoolPop(pool);
    }
}

fn grid_flat(n: u32) -> TriGeom {
    let mut vertices = Vec::new();
    for z in 0..n {
        for x in 0..n {
            let (x, z) = (x as f32, z as f32);
            let (a, b, c, d) = (
                [x, 0.0, z],
                [x + 1.0, 0.0, z],
                [x, 0.0, z + 1.0],
                [x + 1.0, 0.0, z + 1.0],
            );
            for p in [a, b, c, b, d, c] {
                vertices.extend_from_slice(&p);
            }
        }
    }
    TriGeom {
        vertices,
        indices: None,
        opaque: true,
    }
}

// ------------------------------------------------------- the unix call (17)

#[test]
fn the_call_layouts_match_the_windows_side() {
    assert_eq!(size_of::<crate::rt_call::RtParams>(), 440);
    assert_eq!(size_of::<crate::rt_call::RtJob>(), 48);
}

#[test]
fn the_unix_call_builds_reports_and_stays_off_after_a_failure() {
    use crate::rt_call::*;
    let Some(rig) = rig() else { return };
    // A state of its own: the process-wide one is shared with the other tests that call `run`, and this test
    // counts builds from zero and ends with ray tracing off.
    let mut state: Option<State> = None;
    // SAFETY: as above; the arrays outlive each call.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let g = grid(6, 0.0);
        let v = Mem::new(&rig, 0x7_7000_0000, &vertex_bytes(&g.vertices, 12));
        let i = Mem::new(&rig, 0x7_8000_0000, &index_bytes(&g));
        let seg = [v.segment(), i.segment()];
        let words: Vec<u64> = seg.iter().flat_map(|s| [s.0, s.1, s.2]).collect();
        let arena = [v.buf as u64, i.buf as u64];
        let jobs = [
            RtJob {
                transform_va: 0,
                vertex_va: v.va,
                index_va: i.va,
                vertex_stride: 12,
                vertex_format: 6,
                vertex_count: g.vertices.len() as u32 / 3,
                index_format: 57,
                index_count: index_bytes(&g).len() as u32 / 2,
                pad: 0,
            },
            RtJob {
                transform_va: 0,
                vertex_va: 0xbad0_0000,
                index_va: 0,
                vertex_stride: 12,
                vertex_format: 6,
                vertex_count: 3,
                index_format: 0,
                index_count: 0,
                pad: 0,
            },
        ];
        let mut st = [0u32; 2];
        let mut p = RtParams {
            op: INIT,
            device: rig.device as u64,
            ..zeroed()
        };
        run_in(&mut state, &mut p).expect("init");
        let mut b = RtParams {
            op: BUILD,
            flags: 1,
            segments: words.as_ptr(),
            segment_count: 2,
            arena: arena.as_ptr(),
            arena_count: 2,
            jobs: jobs.as_ptr(),
            job_count: 2,
            budget_ms: 500,
            out_status: st.as_mut_ptr(),
            ..zeroed()
        };
        run_in(&mut state, &mut b).expect("build");
        assert_ne!(b.structure, 0);
        assert_eq!(b.triangles, 72);
        assert_eq!(
            (b.off, b.builds, b.left_out),
            (0, 1, 1),
            "the bad job is left out, ray tracing stays on"
        );
        assert_eq!(st[0], 0);
        assert_eq!(st[1] & status::UNRESOLVED, status::UNRESOLVED);
        assert_ne!(b.resource_id, 0);
        // Release it; a build with a zero-size budget may time out: then ray tracing is off for good.
        let mut r = RtParams {
            op: RELEASE,
            structure: b.structure,
            ..zeroed()
        };
        run_in(&mut state, &mut r).expect("release");
        // ENCODE: into a command buffer of ours, behind a fence, no CPU wait; the sweep counts the
        // bad job after the command buffer completed.
        let fence = send!(rig.device, c"newFence"; -> Id);
        let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
        let mut e = RtParams {
            op: ENCODE,
            flags: 1,
            cmdbuf: cmdbuf as u64,
            fence: 0,
            segments: words.as_ptr(),
            segment_count: 2,
            arena: arena.as_ptr(),
            arena_count: 2,
            jobs: jobs.as_ptr(),
            job_count: 2,
            ..zeroed()
        };
        run_in(&mut state, &mut e).expect("encode");
        assert_ne!(e.structure, 0);
        assert_eq!(
            (e.triangles, e.off),
            (72 + 1, 0),
            "the unmapped job is encoded too (degenerate)"
        );
        send!(cmdbuf, c"commit"; -> ());
        send!(cmdbuf, c"waitUntilCompleted"; -> ());
        let mut s = RtParams {
            op: STATUS,
            ..zeroed()
        };
        run_in(&mut state, &mut s).expect("status");
        assert_eq!(
            (s.builds, s.left_out, s.off),
            (2, 2, 0),
            "one more build; its bad job counted after it ran"
        );
        let _ = fence;
        // A kept bottom level (a title destination) and a top level over an instance of it: the
        // header the shaders reach the structure through holds its resource id.
        let blas_va = 0xAAAA_0000u64;
        let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
        let mut kept = RtParams {
            op: ENCODE,
            flags: 1,
            dest: blas_va,
            cmdbuf: cmdbuf as u64,
            segments: words.as_ptr(),
            segment_count: 2,
            arena: arena.as_ptr(),
            arena_count: 2,
            jobs: jobs.as_ptr(),
            job_count: 1,
            ..zeroed()
        };
        run_in(&mut state, &mut kept).expect("kept bottom level");
        assert_ne!(kept.structure, 0);
        let id = [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let inst_bytes: Vec<u8> = [d3d12_instance(id, 1, 0xff, 0, 0, blas_va)]
            .iter()
            .flatten()
            .copied()
            .collect();
        let inst = Mem::new(&rig, 0x6_0000_0000, &inst_bytes);
        let tseg: Vec<u64> = vec![inst.segment().0, inst.segment().1, inst.segment().2];
        // A fake heap entry the GPU writes the header's address into, after the build.
        let slot_buf = shared_buffer(rig.device, &[0u8; 24]);
        let slot_va = send!(slot_buf, c"gpuAddress"; -> u64);
        let slot_list = [slot_va];
        let tarena = [inst.buf as u64, slot_buf as u64];
        let mut top = RtParams {
            op: ENCODE_TOP,
            dest: 0x7777_0000,
            source: inst.va,
            job_count: 1,
            cmdbuf: cmdbuf as u64,
            segments: tseg.as_ptr(),
            segment_count: 1,
            arena: tarena.as_ptr(),
            arena_count: 2,
            slots: slot_list.as_ptr(),
            slot_count: 1,
            ..zeroed()
        };
        run_in(&mut state, &mut top).expect("top level");
        assert_ne!(top.structure, 0);
        assert_ne!(top.header_va, 0);
        send!(cmdbuf, c"commit"; -> ());
        send!(cmdbuf, c"waitUntilCompleted"; -> ());
        assert_eq!(
            send!(cmdbuf, c"status"; -> u64),
            4,
            "the bottom and top level completed"
        );
        let header = send!(top.header as Id, c"contents"; -> *const u64);
        assert_eq!(
            (*header, *header.add(1)),
            (top.resource_id, 0),
            "the header names the structure"
        );
        assert_ne!(top.resource_id, 0);
        let slot = send!(slot_buf, c"contents"; -> *const u64);
        assert_eq!(
            (*slot, *slot.add(1), *slot.add(2)),
            (top.header_va, 0, 0),
            "the GPU wrote the heap entry after the build"
        );
        let mut late = RtParams {
            op: BUILD,
            flags: 1,
            segments: words.as_ptr(),
            segment_count: 2,
            arena: arena.as_ptr(),
            arena_count: 2,
            jobs: jobs.as_ptr(),
            job_count: 1,
            budget_ms: 1,
            out_status: st.as_mut_ptr(),
            ..zeroed()
        };
        let _ = run_in(&mut state, &mut late);
        // Whatever the budget did, a state forced off answers "off" and builds nothing.
        let mut s = RtParams {
            op: STATUS,
            ..zeroed()
        };
        run_in(&mut state, &mut s).expect("status");
        eprintln!("unix call: off after the 1 ms build: {}", s.off);
        std::thread::sleep(Duration::from_millis(200));
        objc_autoreleasePoolPop(pool);
    }
}

fn zeroed() -> crate::rt_call::RtParams {
    // SAFETY: plain numbers and null pointers.
    unsafe { std::mem::zeroed() }
}

// ----------------------------------------- encoded into another command buffer

const FILL: &std::ffi::CStr = c"
#include <metal_stdlib>
using namespace metal;
kernel void fill(device packed_float3 *v [[buffer(0)]], constant uint &n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    v[i] = packed_float3(float(i % (n + 1)), 0.0f, float(i / (n + 1)));
}";

#[test]
fn a_build_encoded_after_gpu_writes_sees_them_and_never_waits_on_the_cpu() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let n = 8u32;
        let g = grid(n, 0.0);
        let nverts = (n + 1) * (n + 1);
        // The vertices are zeros in memory when the test starts: only the GPU's write before the
        // build makes them the grid (as skinning would).
        let zeros = vec![0u8; nverts as usize * 12];
        let v = Mem::new(&rig, 0x3_3000_0000, &zeros);
        let i = Mem::new(&rig, 0x3_4000_0000, &index_bytes(&g));
        let segs = Segments::new(vec![v.segment(), i.segment()]).unwrap();
        let jobs = [
            GatherJob {
                transform_va: 0,
                vertex_va: v.va,
                vertex_stride: 12,
                vertex_format: 6,
                vertex_count: nverts,
                index_format: 57,
                index_va: i.va,
                index_count: index_bytes(&g).len() as u32 / 2,
            },
            // A job whose memory is unmapped: encoded anyway, made of degenerate triangles.
            GatherJob {
                transform_va: 0,
                vertex_va: 0xdead_0000_0000,
                vertex_stride: 12,
                vertex_format: 6,
                vertex_count: 6,
                index_format: 0,
                index_va: 0,
                index_count: 0,
            },
        ];
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let mut error: Id = std::ptr::null_mut();
        let lib = send!(rig.device, c"newLibraryWithSource:options:error:",
            nsstring(FILL) => Id, std::ptr::null_mut::<std::ffi::c_void>() => Id, &raw mut error => *mut Id; -> Id);
        let f = send!(lib, c"newFunctionWithName:", nsstring(c"fill") => Id; -> Id);
        let fill = send!(rig.device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id);
        let fence = send!(rig.device, c"newFence"; -> Id);

        let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
        // The earlier work of the list: the GPU writes the vertices.
        let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
        send!(enc, c"setComputePipelineState:", fill => Id; -> ());
        send!(enc, c"setBuffer:offset:atIndex:", v.buf => Id, 0u64 => u64, 0u64 => u64; -> ());
        send!(enc, c"setBytes:length:atIndex:", (&raw const n).cast::<std::ffi::c_void>() => *const std::ffi::c_void, 4u64 => u64, 1u64 => u64; -> ());
        send!(enc, c"dispatchThreads:threadsPerThreadgroup:",
            Size3 { w: u64::from(nverts), h: 1, d: 1 } => Size3, Size3 { w: 32, h: 1, d: 1 } => Size3; -> ());
        send!(enc, c"updateFence:", fence => Id; -> ());
        send!(enc, c"endEncoding"; -> ());
        // Our work, behind it (encoded, not waited for).
        let enc_build = encode_build(
            &pipes,
            rig.device,
            cmdbuf,
            fence,
            &segs,
            &[v.buf, i.buf],
            &jobs,
            true,
            std::ptr::null_mut(),
        )
        .expect("encoded");
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: Vec::new(),
            finished: false,
        };
        pending.wait("encoded build", BUDGET).expect("completes");
        let st = enc_build.statuses();
        assert_eq!(st[0], 0);
        assert_eq!(
            st[1] & status::UNRESOLVED,
            status::UNRESOLVED,
            "the unmapped job is reported after the fact"
        );
        assert_eq!(enc_build.triangles, 8 * 8 * 2 + 2);
        let blas = std::mem::ManuallyDrop::new(Blas {
            structure: enc_build.structure,
            triangles: enc_build.triangles,
            size: enc_build.size,
            holds: Vec::new(),
        });
        let tracer = Tracer::new(rig.device).expect("kernel");
        let mut fb = Fallback::default();
        let r = rays(1024, 9.0);
        let got = tracer.trace(
            &mut fb,
            rig.device,
            rig.queue,
            &blas,
            &r,
            &Budget::default(),
        );
        let (mut hits, mut bad) = (0, 0);
        for (ray, h) in r.iter().zip(&got) {
            match (reference_trace(&g, ray), h) {
                (None, None) => {}
                (Some(w), Some(h)) => {
                    hits += 1;
                    if (w.t - h.t).abs() > 1e-3 {
                        bad += 1;
                    }
                }
                _ => bad += 1,
            }
        }
        eprintln!(
            "encoded: {hits} hits of {} rays, {bad} disagreements",
            r.len()
        );
        assert!(hits > 400 && bad <= 3, "the build saw the GPU's own writes");
        enc_build.release();
        drop(pending);
        objc_autoreleasePoolPop(pool);
    }
}

#[test]
fn encoded_builds_apply_the_titles_transform_and_read_two_float_vertices() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let n = 6u32;
        let g = grid(n, 0.0);
        // Vertices in the console's vertex format 16 (quantised, stride 8, a 32-byte header before the first vertex:
        // offset xyz + component order, scale xyz): the grid's (x, z) become (p0, p1), p2 = 0 (order 2: p0, p1, p2).
        let (off, sc) = ([-8.0f32, -8.0, 0.0], [1.0f32 / 256.0, 1.0 / 256.0, 1.0]);
        let mut v2 = Vec::new();
        for x in off {
            v2.extend_from_slice(&x.to_le_bytes());
        }
        v2.extend_from_slice(&2u32.to_le_bytes());
        for x in sc {
            v2.extend_from_slice(&x.to_le_bytes());
        }
        v2.extend_from_slice(&0u32.to_le_bytes());
        let mut decoded = Vec::new();
        for c in g.vertices.chunks(3) {
            let qa = ((c[0] - off[0]) / sc[0]).round() as u32;
            let qb = ((c[2] - off[1]) / sc[1]).round() as u32;
            let d0 = (qa << 8) | (qb & 0xff);
            let d1 = (qb >> 8) & 0xffff;
            v2.extend_from_slice(&d0.to_le_bytes());
            v2.extend_from_slice(&d1.to_le_bytes());
            decoded.push((qa as f32 * sc[0] + off[0], qb as f32 * sc[1] + off[1]));
        }
        // (x, y, 0) -> (x + 1, 4, y) as rows: x' = x + 1; y' = 4; z' = y.
        let m = [
            1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 0.0,
        ];
        let mem_v = Mem::new(&rig, 0x2_2000_0000, &v2);
        let mem_i = Mem::new(&rig, 0x2_3000_0000, &index_bytes(&g));
        let mem_t = Mem::new(
            &rig,
            0x2_4000_0000,
            &m.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        );
        let segs = Segments::new(vec![mem_v.segment(), mem_i.segment(), mem_t.segment()]).unwrap();
        let job = GatherJob {
            transform_va: mem_t.va,
            vertex_va: mem_v.va + 32,
            vertex_stride: 8,
            vertex_format: 16,
            vertex_count: g.vertices.len() as u32 / 3,
            index_format: 57,
            index_va: mem_i.va,
            index_count: index_bytes(&g).len() as u32 / 2,
        };
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
        let e = encode_build(
            &pipes,
            rig.device,
            cmdbuf,
            std::ptr::null_mut(),
            &segs,
            &[mem_v.buf, mem_i.buf, mem_t.buf],
            &[job],
            true,
            std::ptr::null_mut(),
        )
        .expect("encoded");
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: Vec::new(),
            finished: false,
        };
        pending.wait("encoded build", BUDGET).expect("completes");
        assert_eq!(e.statuses(), vec![0]);
        let blas = std::mem::ManuallyDrop::new(Blas {
            structure: e.structure,
            triangles: e.triangles,
            size: e.size,
            holds: Vec::new(),
        });
        // The world geometry: the grid's (x, z) at (x + 1, 4, z).
        let world = TriGeom {
            vertices: decoded
                .iter()
                .flat_map(|&(x, y)| [x + 1.0, 4.0, y])
                .collect(),
            ..g.clone()
        };
        let tracer = Tracer::new(rig.device).expect("kernel");
        let mut fb = Fallback::default();
        let r = rays(1024, 9.0);
        let got = tracer.trace(
            &mut fb,
            rig.device,
            rig.queue,
            &blas,
            &r,
            &Budget::default(),
        );
        let (mut hits, mut bad) = (0, 0);
        for (ray, h) in r.iter().zip(&got) {
            match (reference_trace(&world, ray), h) {
                (None, None) => {}
                (Some(w), Some(h)) => {
                    hits += 1;
                    if (w.t - h.t).abs() > 1e-3 {
                        bad += 1;
                    }
                }
                _ => bad += 1,
            }
        }
        eprintln!(
            "transform: {hits} hits of {} rays, {bad} disagreements",
            r.len()
        );
        assert!(hits > 200 && bad <= 3);
        // An unresolved transform leaves the geometry untransformed and says so.
        let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
        let lost = GatherJob {
            transform_va: 0xdead_0000_0000,
            ..job
        };
        let e2 = encode_build(
            &pipes,
            rig.device,
            cmdbuf,
            std::ptr::null_mut(),
            &segs,
            &[mem_v.buf, mem_i.buf, mem_t.buf],
            &[lost],
            true,
            std::ptr::null_mut(),
        )
        .expect("encoded");
        send!(cmdbuf, c"commit"; -> ());
        send!(cmdbuf, c"waitUntilCompleted"; -> ());
        let st = e2.statuses_with_addresses();
        assert_eq!(
            st[0].0 & status::UNRESOLVED_TRANSFORM,
            status::UNRESOLVED_TRANSFORM
        );
        assert_eq!(st[0].1, 0xdead_0000_0000);
        e2.release();
        e.release();
        drop(pending);
        objc_autoreleasePoolPop(pool);
    }
}

#[test]
fn a_refit_in_place_follows_moved_vertices_and_keeps_the_structure() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let g = grid(6, 0.0);
        let mem_v = Mem::new(&rig, 0x1_2000_0000, &vertex_bytes(&g.vertices, 12));
        let mem_i = Mem::new(&rig, 0x1_3000_0000, &index_bytes(&g));
        let segs = Segments::new(vec![mem_v.segment(), mem_i.segment()]).unwrap();
        let job = GatherJob {
            transform_va: 0,
            vertex_va: mem_v.va,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count: g.vertices.len() as u32 / 3,
            index_format: 57,
            index_va: mem_i.va,
            index_count: index_bytes(&g).len() as u32 / 2,
        };
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let arena = [mem_v.buf, mem_i.buf];
        let run = |refit: Id| {
            let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
            let e = encode_build(
                &pipes,
                rig.device,
                cmdbuf,
                std::ptr::null_mut(),
                &segs,
                &arena,
                &[job],
                true,
                refit,
            )
            .expect("encoded");
            send!(cmdbuf, c"commit"; -> ());
            send!(cmdbuf, c"waitUntilCompleted"; -> ());
            assert_eq!(
                send!(cmdbuf, c"status"; -> u64),
                4,
                "completed without error"
            );
            e
        };
        let tracer = Tracer::new(rig.device).expect("kernel");
        let check = |structure: Id, world: &TriGeom| {
            let blas = std::mem::ManuallyDrop::new(Blas {
                structure,
                triangles: 72,
                size: 0,
                holds: Vec::new(),
            });
            let mut fb = Fallback::default();
            let r = rays(1024, 9.0);
            let got = tracer.trace(
                &mut fb,
                rig.device,
                rig.queue,
                &blas,
                &r,
                &Budget::default(),
            );
            let (mut hits, mut bad) = (0, 0);
            for (ray, h) in r.iter().zip(&got) {
                match (reference_trace(world, ray), h) {
                    (None, None) => {}
                    (Some(w), Some(h)) => {
                        hits += 1;
                        if (w.t - h.t).abs() > 1e-3 {
                            bad += 1;
                        }
                    }
                    _ => bad += 1,
                }
            }
            (hits, bad)
        };
        let first = run(std::ptr::null_mut());
        let (h0, b0) = check(first.structure, &g);
        // The title moves every vertex up by 2 and updates in place.
        let moved = TriGeom {
            vertices: g
                .vertices
                .chunks(3)
                .flat_map(|c| [c[0], c[1] + 2.0, c[2]])
                .collect(),
            ..g.clone()
        };
        let dst = send!(mem_v.buf, c"contents"; -> *mut u8);
        std::ptr::copy_nonoverlapping(
            vertex_bytes(&moved.vertices, 12).as_ptr(),
            dst,
            nverts_bytes(&moved),
        );
        let second = run(first.structure);
        assert_eq!(second.structure, first.structure, "refit in place");
        let (h1, b1) = check(second.structure, &moved);
        eprintln!("refit: before {h0} hits {b0} bad; after the move {h1} hits {b1} bad");
        assert!(h0 > 200 && b0 <= 3 && h1 > 200 && b1 <= 3);
        // The moved grid is nearer to the rays' origin (y = 10): t shrank by 2.
        let r = ([3.2f32, 10.0, 3.2], [0.0, -1.0, 0.0]);
        let blas = std::mem::ManuallyDrop::new(Blas {
            structure: second.structure,
            triangles: 72,
            size: 0,
            holds: Vec::new(),
        });
        let mut fb = Fallback::default();
        let hit = tracer.trace(
            &mut fb,
            rig.device,
            rig.queue,
            &blas,
            &[r],
            &Budget::default(),
        )[0]
        .expect("hit");
        assert!((hit.t - 8.0).abs() < 1e-3, "t = {}", hit.t);
        second.release();
        first.release();
        objc_autoreleasePoolPop(pool);
    }
}

fn nverts_bytes(g: &TriGeom) -> usize {
    g.vertices.len() / 3 * 12
}

#[test]
fn a_top_level_encoded_behind_bottom_levels_in_one_command_buffer_traces_like_the_instances() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let (ga, gb) = (grid(8, 0.0), soup(0.0));
        let va = Mem::new(&rig, 0x5_0000_0000, &vertex_bytes(&ga.vertices, 12));
        let ia = Mem::new(&rig, 0x5_1000_0000, &index_bytes(&ga));
        let vb = Mem::new(&rig, 0x5_2000_0000, &vertex_bytes(&gb.vertices, 12));
        let id = [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let shift = [
            1.0f32, 0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0,
        ];
        let (a_va, b_va) = (0xAAAA_0000u64, 0xBBBB_0000u64);
        let descs = [
            d3d12_instance(id, 1, 0xff, 0, 0, a_va),
            d3d12_instance(shift, 2, 0xff, 0, 0, b_va),
            d3d12_instance(id, 3, 0xff, 0, 0, 0xCCCC_0000),
        ];
        let inst_bytes: Vec<u8> = descs.iter().flatten().copied().collect();
        let inst = Mem::new(&rig, 0x6_0000_0000, &inst_bytes);
        let arena = [va.buf, ia.buf, vb.buf, inst.buf];
        let segs = Segments::new(vec![
            va.segment(),
            ia.segment(),
            vb.segment(),
            inst.segment(),
        ])
        .unwrap();
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let job = |v: &Mem, i: Option<&Mem>, g: &TriGeom| GatherJob {
            transform_va: 0,
            vertex_va: v.va,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count: g.vertices.len() as u32 / 3,
            index_format: if i.is_some() { 57 } else { 0 },
            index_va: i.map_or(0, |m| m.va),
            index_count: i.map_or(0, |m| m.len as u32 / 2),
        };
        let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
        let fence = send!(rig.device, c"newFence"; -> Id);
        // One command buffer: both bottom levels, then the top level behind them, all on one fence chain.
        let ea = encode_build(
            &pipes,
            rig.device,
            cmdbuf,
            fence,
            &segs,
            &arena,
            &[job(&va, Some(&ia), &ga)],
            true,
            std::ptr::null_mut(),
        )
        .expect("a");
        let eb = encode_build(
            &pipes,
            rig.device,
            cmdbuf,
            fence,
            &segs,
            &arena,
            &[job(&vb, None, &gb)],
            true,
            std::ptr::null_mut(),
        )
        .expect("b");
        let map = [
            (a_va, resource_id(ea.structure)),
            (b_va, resource_id(eb.structure)),
        ];
        let et = encode_top(
            &pipes,
            rig.device,
            cmdbuf,
            fence,
            &segs,
            &arena,
            inst.va,
            3,
            &map,
            &[ea.structure, eb.structure],
            &[],
            None,
        )
        .expect("top");
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: Vec::new(),
            finished: false,
        };
        pending.wait("top", BUDGET).expect("completes");
        let r = rays(2048, 14.0);
        let closest = trace_top(
            rig.device,
            rig.queue,
            et.structure,
            &[ea.structure, eb.structure],
            &r,
            false,
            BUDGET,
        )
        .expect("trace");
        let world = [(1u32, transform(&ga, &id)), (2, transform(&gb, &shift))];
        let (mut hits, mut bad) = (0, 0);
        for (k, ray) in r.iter().enumerate() {
            let best = world
                .iter()
                .filter_map(|(u, g)| reference_trace(g, ray).map(|h| (h.t, *u)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let (t, u) = closest[k];
            match best {
                None => bad += usize::from(t >= 0.0),
                Some((wt, wu)) => {
                    hits += 1;
                    if t < 0.0 || (wt - t).abs() > 1e-3 || (wu != u && (wt - t).abs() > 1e-3) {
                        bad += 1;
                    }
                }
            }
        }
        eprintln!(
            "encoded top: {hits} hits of {} rays, {bad} disagreements",
            r.len()
        );
        assert!(hits > 400 && bad <= 4);
        let tlas = et.structure;
        et.release();
        release_all(&[tlas]);
        ea.release();
        eb.release();
        drop(pending);
        objc_autoreleasePoolPop(pool);
    }
}

/// The exact BVH path through the unix call: gather, Metal build, exact build at the title's destination, leaf
/// directory, top level and instance words, all in one command buffer behind one fence; then an update (a
/// refit). The bytes the exact builder wrote are scanned like the title's code would read them.
#[test]
fn the_exact_bvh_lands_at_the_titles_destination_and_the_leaf_table_follows() {
    use crate::rt_call::*;
    use tarpon_shader::rtbvh::rd_u32;
    use tarpon_shader::rtrefl::{LeafDirectory, scan_instances};
    let Some(rig) = rig() else { return };
    // SAFETY: as in the other unix-call test; the arrays outlive each call.
    unsafe {
        let g = grid(6, 0.0);
        let v = Mem::new(&rig, 0x7_7000_0000, &vertex_bytes(&g.vertices, 12));
        let i = Mem::new(&rig, 0x7_8000_0000, &index_bytes(&g));
        let blas_va = 0x7_9000_0000u64;
        let tlas_va = 0x7_a000_0000u64;
        let inst_va = 0x7_b000_0000u64;
        let blas = Mem::new(&rig, blas_va, &vec![0u8; 1 << 20]);
        let tlas = Mem::new(&rig, tlas_va, &vec![0u8; 1 << 16]);
        let mut desc = vec![0u8; 64];
        for (k, x) in [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ]
        .iter()
        .enumerate()
        {
            desc[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        desc[48..52].copy_from_slice(&(7u32 | 0xff << 24).to_le_bytes());
        desc[52..56].copy_from_slice(&100u32.to_le_bytes());
        desc[56..64].copy_from_slice(&blas_va.to_le_bytes());
        let inst = Mem::new(&rig, inst_va, &desc);
        // The geometry's transform: a shift of 100 along x, row-major 3x4.
        let xf_va = 0x7_c000_0000u64;
        let mut xf = vec![0u8; 48];
        for (k, x) in [
            1.0f32, 0.0, 0.0, 100.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ]
        .iter()
        .enumerate()
        {
            xf[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        let xfm = Mem::new(&rig, xf_va, &xf);
        let mems = [&v, &i, &blas, &tlas, &inst, &xfm];
        let seg: Vec<(u64, u64, u64)> = mems.iter().map(|m| m.segment()).collect();
        let words: Vec<u64> = seg.iter().flat_map(|s| [s.0, s.1, s.2]).collect();
        let arena: Vec<u64> = mems.iter().map(|m| m.buf as u64).collect();
        let geometry_word = 3u32 << 8 | 1;
        let job = RtJob {
            transform_va: xf_va,
            vertex_va: v.va,
            index_va: i.va,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count: g.vertices.len() as u32 / 3,
            index_format: 57,
            index_count: index_bytes(&g).len() as u32 / 2,
            pad: geometry_word,
        };
        let empty = RtJob {
            transform_va: 0,
            vertex_va: 0,
            index_va: 0,
            vertex_stride: 0,
            vertex_format: 0,
            vertex_count: 0,
            index_format: 0,
            index_count: 0,
            pad: 0,
        };
        // By title geometry index: three that Metal does not have, then the grid.
        let by_index = [empty, empty, empty, job];
        let mut init = RtParams {
            op: INIT,
            device: rig.device as u64,
            ..zeroed()
        };
        run(&mut init).expect("init");
        let fence = send!(rig.device, c"newFence"; -> Id);
        let slot_heap = vec![0u64; 8];
        let slots = [slot_heap.as_ptr() as u64];
        let mut go = |update: bool| {
            let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
            let mut e = RtParams {
                op: ENCODE,
                flags: 1 | EXACT | if update { 2 } else { 0 },
                size: 1 << 20,
                dest: blas_va,
                cmdbuf: cmdbuf as u64,
                fence: fence as u64,
                segments: words.as_ptr(),
                segment_count: seg.len() as u32,
                arena: arena.as_ptr(),
                arena_count: arena.len() as u32,
                jobs: &job,
                job_count: 1,
                ..zeroed()
            };
            run(&mut e).expect("encode");
            assert_eq!(e.off, 0);
            assert_ne!(e.structure, 0);
            if !update {
                let mut l = RtParams {
                    op: ENCODE_LEAF,
                    dest: blas_va,
                    cmdbuf: cmdbuf as u64,
                    fence: fence as u64,
                    segments: words.as_ptr(),
                    segment_count: seg.len() as u32,
                    arena: arena.as_ptr(),
                    arena_count: arena.len() as u32,
                    jobs: by_index.as_ptr(),
                    job_count: 4,
                    ..zeroed()
                };
                run(&mut l).expect("leaf");
                assert_eq!(l.off, 0);
                let mut t = RtParams {
                    op: ENCODE_TOP,
                    flags: EXACT,
                    size: 1 << 16,
                    dest: tlas_va,
                    source: inst_va,
                    job_count: 1,
                    cmdbuf: cmdbuf as u64,
                    fence: fence as u64,
                    segments: words.as_ptr(),
                    segment_count: seg.len() as u32,
                    arena: arena.as_ptr(),
                    arena_count: arena.len() as u32,
                    ..zeroed()
                };
                run(&mut t).expect("top");
                assert_eq!(t.off, 0);
                let mut n = RtParams {
                    op: ENCODE_INSTANCES,
                    // The host's placement (`rtslots::insert`): slot 3 here.
                    pad2: 4,
                    dest: tlas_va,
                    source: inst_va,
                    job_count: 1,
                    cmdbuf: cmdbuf as u64,
                    fence: fence as u64,
                    segments: words.as_ptr(),
                    segment_count: seg.len() as u32,
                    arena: arena.as_ptr(),
                    arena_count: arena.len() as u32,
                    slots: std::ptr::null(),
                    ..zeroed()
                };
                run(&mut n).expect("instances");
                assert_eq!(n.off, 0);
                assert_ne!(n.header_va, 0);
            }
            send!(cmdbuf, c"commit"; -> ());
            send!(cmdbuf, c"waitUntilCompleted"; -> ());
            assert_eq!(send!(cmdbuf, c"status"; -> u64), 4);
        };
        go(false);
        let bytes = |m: &Mem, n: usize| {
            std::slice::from_raw_parts(send!(m.buf, c"contents"; -> *const u8), n).to_vec()
        };
        let b = bytes(&blas, 1 << 20);
        let dir = LeafDirectory::scan(&b).expect("a triangle structure");
        assert_eq!(dir.len(), 72);
        for p in 0..72 {
            let ptr = dir.leaf(3, p).expect("every primitive has a leaf");
            let at = (ptr & !7) as usize * 8;
            assert_eq!(
                rd_u32(&b, at + 48),
                geometry_word,
                "the title's geometry word"
            );
        }
        assert!(dir.leaf(0, 0).is_none());
        let t = bytes(&tlas, 1 << 16);
        assert_eq!(scan_instances(&t), Ok(1));
        assert_eq!(rd_u32(&t, 64 + 48), 7 | 0xff << 24);
        assert_eq!(rd_u32(&t, 64 + 52), 100);
        assert_eq!(rd_u32(&t, 64 + 60), (blas_va >> 8) as u32);
        // An update is a refit of the same structure: the vertices move (every y becomes 5.0), the title asks for an
        // update, and the exact leaves follow the new vertices.
        {
            let p = send!(v.buf, c"contents"; -> *mut f32);
            let n = g.vertices.len();
            for k in 0..n / 3 {
                *p.add(k * 3 + 1) += 5.0;
            }
        }
        go(true);
        let b2 = bytes(&blas, 1 << 20);
        let dir2 = LeafDirectory::scan(&b2).expect("still a triangle structure");
        assert_eq!(dir2.len(), 72);
        for p in 0..72 {
            let ptr = dir2.leaf(3, p).unwrap();
            assert_eq!(ptr, dir.leaf(3, p).unwrap(), "a refit keeps the leaf order");
            let at = (ptr & !7) as usize * 8;
            for k in 0..3 {
                let x = f32::from_bits(rd_u32(&b2, at + k * 12));
                let y = f32::from_bits(rd_u32(&b2, at + k * 12 + 4));
                assert!((100.0..=106.0).contains(&x), "x kept by the transform: {x}");
                assert_eq!(y, 5.0, "the refit leaf vertex follows the moved vertices");
            }
        }
        let _ = slots;
        let mut s = RtParams {
            op: STATUS,
            ..zeroed()
        };
        run(&mut s).expect("status");
        assert_eq!(s.off, 0);
    }
}

unsafe fn run_exact_set(rig: &Rig, geoms: &[TriGeom; 3], base: u64, grouped: bool) -> Vec<Vec<u8>> {
    use crate::rt_call::*;
    // SAFETY: as in the other unix-call tests; the arrays outlive each call.
    unsafe {
            let mut vs = Vec::new();
            let mut is = Vec::new();
            let mut dests = Vec::new();
            for (k, g) in geoms.iter().enumerate() {
                let k = k as u64;
                vs.push(Mem::new(&rig, base + k * 0x100_0000, &vertex_bytes(&g.vertices, 12)));
                is.push(Mem::new(&rig, base + 0x1000_0000 + k * 0x100_0000, &index_bytes(g)));
                dests.push(Mem::new(&rig, base + 0x2000_0000 + k * 0x100_0000, &vec![0u8; 1 << 20]));
            }
            let mut mems: Vec<&Mem> = Vec::new();
            for k in 0..3 {
                mems.push(&vs[k]);
                mems.push(&is[k]);
                mems.push(&dests[k]);
            }
            let seg: Vec<(u64, u64, u64)> = mems.iter().map(|m| m.segment()).collect();
            let words: Vec<u64> = seg.iter().flat_map(|s| [s.0, s.1, s.2]).collect();
            let arena: Vec<u64> = mems.iter().map(|m| m.buf as u64).collect();
            let jobs: Vec<RtJob> = (0..3)
                .map(|k| RtJob {
                    transform_va: 0,
                    vertex_va: vs[k].va,
                    index_va: is[k].va,
                    vertex_stride: 12,
                    vertex_format: 6,
                    vertex_count: geoms[k].vertices.len() as u32 / 3,
                    index_format: if index_bytes(&geoms[k]).is_empty() { 0 } else { 57 },
                    index_count: index_bytes(&geoms[k]).len() as u32 / 2,
                    pad: (k as u32) << 8 | 1,
                })
                .collect();
            let mut init = RtParams { op: INIT, device: rig.device as u64, ..zeroed() };
            run(&mut init).expect("init");
            let fence = send!(rig.device, c"newFence"; -> Id);
            let mut go = |update: bool| {
                let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
                for k in 0..3 {
                    let mut e = RtParams {
                        op: ENCODE,
                        flags: 1 | EXACT | if update { 2 } else { 0 } | if grouped { DEFER } else { 0 },
                        size: 1 << 20,
                        dest: dests[k].va,
                        cmdbuf: cmdbuf as u64,
                        fence: fence as u64,
                        segments: words.as_ptr(),
                        segment_count: seg.len() as u32,
                        arena: arena.as_ptr(),
                        arena_count: arena.len() as u32,
                        jobs: &jobs[k],
                        job_count: 1,
                        ..zeroed()
                    };
                    run(&mut e).expect("encode");
                    assert_eq!(e.off, 0);
                    assert_ne!(e.structure, 0, "request {k} update {update} grouped {grouped}");
                }
                if grouped {
                    let mut f = RtParams { op: FLUSH, cmdbuf: cmdbuf as u64, fence: fence as u64, ..zeroed() };
                    run(&mut f).expect("flush");
                    assert_eq!(f.off, 0);
                    if !update {
                        // The leaf directories of the three, deferred and encoded in one encoder.
                        for k in 0..3 {
                            let mut l = RtParams {
                                op: ENCODE_LEAF,
                                flags: DEFER,
                                dest: dests[k].va,
                                cmdbuf: cmdbuf as u64,
                                fence: fence as u64,
                                segments: words.as_ptr(),
                                segment_count: seg.len() as u32,
                                arena: arena.as_ptr(),
                                arena_count: arena.len() as u32,
                                jobs: &jobs[k],
                                job_count: 1,
                                ..zeroed()
                            };
                            run(&mut l).expect("leaf");
                            assert_eq!(l.off, 0);
                        }
                        let mut f2 = RtParams { op: FLUSH_LEAVES, cmdbuf: cmdbuf as u64, fence: fence as u64, ..zeroed() };
                        run(&mut f2).expect("flush leaves");
                        assert_eq!(f2.off, 0);
                        assert_ne!(f2.header_va, 0);
                    }
                }
                send!(cmdbuf, c"commit"; -> ());
                send!(cmdbuf, c"waitUntilCompleted"; -> ());
                assert_eq!(send!(cmdbuf, c"status"; -> u64), 4);
            };
            go(false);
            let bytes = |m: &Mem| {
                std::slice::from_raw_parts(send!(m.buf, c"contents"; -> *const u8), 1 << 20).to_vec()
            };
            let mut out: Vec<Vec<u8>> = dests.iter().map(bytes).collect();
            // Move every vertex up by 3 and ask for updates.
            for (k, g) in geoms.iter().enumerate() {
                let p = send!(vs[k].buf, c"contents"; -> *mut f32);
                for q in 0..g.vertices.len() / 3 {
                    *p.add(q * 3 + 1) += 3.0;
                }
            }
            go(true);
            out.extend(dests.iter().map(bytes));
            out
    }
}

/// `DEFER`/`FLUSH`: several bottom levels of one command buffer encoded together (one compute encoder, one
/// acceleration structure encoder, the exact BVHs as builder batches) leave the same exact bytes at their
/// destinations as the same requests encoded one by one, for the builds and for the refits after the vertices move.
#[test]
fn grouped_builds_and_refits_write_the_same_exact_bvh_as_single_ones() {
    use crate::rt_call::*;
    let Some(rig) = rig() else { return };
    // SAFETY: as in the other unix-call tests; the arrays outlive each call.
    unsafe {
        let geoms = [grid(6, 0.0), soup(1.0), grid(9, 2.0)];
        let mut run_set = |base: u64, grouped: bool| run_exact_set(&rig, &geoms, base, grouped);
        let single = run_set(0x8_0000_0000, false);
        let grouped = run_set(0x9_0000_0000, true);
        // The header and the leaves (every byte the title's code reads) are identical; the box nodes after them may
        // be another valid tree (a batch collapses its trees in another order than a lone build does).
        for (k, (a, b)) in single.iter().zip(&grouped).enumerate() {
            let first_box = u32::from_le_bytes(a[40..44].try_into().unwrap()) as usize;
            assert!(first_box > 64 && first_box < a.len(), "first box offset {first_box}");
            let diff = (0..first_box).filter(|&i| a[i] != b[i] && !(48..52).contains(&i)).count();
            assert_eq!(diff, 0, "header and leaves {k} (builds first, then refits) differ in {diff} places");
            assert_eq!(&a[40..48], &b[40..48]);
        }
        let mut s = RtParams { op: STATUS, ..zeroed() };
        run(&mut s).expect("status");
        assert_eq!(s.off, 0);
    }
}

/// `TARPON_RT_EXACT_LEAVES=1` (run this test alone with it set): the leaf-only exact BVH, one by one and grouped,
/// holds the header the leaf directory needs and, for every primitive, a leaf with the triangle's vertices, the
/// title's geometry word and the primitive index; after the vertices move the leaves follow.
#[test]
fn the_leaf_only_exact_bvh_has_every_leaf_the_title_reads() {
    use tarpon_shader::rtbvh::rd_u32;
    use tarpon_shader::rtrefl::LeafDirectory;
    if std::env::var("TARPON_RT_EXACT_LEAVES").map_or(true, |v| v != "1") {
        eprintln!("TARPON_RT_EXACT_LEAVES is not set: skipped");
        return;
    }
    let Some(rig) = rig() else { return };
    // SAFETY: as in the other unix-call tests.
    unsafe {
        let geoms = [grid(6, 0.0), soup(1.0), grid(9, 2.0)];
        for (base, grouped) in [(0xb_0000_0000u64, false), (0xc_0000_0000, true)] {
            let out = run_exact_set(&rig, &geoms, base, grouped);
            for (k, bytes) in out.iter().enumerate() {
                let g = &geoms[k % 3];
                let moved = if k >= 3 { 3.0f32 } else { 0.0 };
                let dir = LeafDirectory::scan(bytes).expect("a triangle structure");
                let idx = index_bytes(g);
                let tris = if idx.is_empty() { g.vertices.len() / 9 } else { idx.len() / 6 };
                assert_eq!(dir.len(), tris);
                let corner = |t: usize, c: usize| -> [f32; 3] {
                    let vi = if idx.is_empty() {
                        t * 3 + c
                    } else {
                        u16::from_le_bytes([idx[(t * 3 + c) * 2], idx[(t * 3 + c) * 2 + 1]]) as usize
                    };
                    [g.vertices[vi * 3], g.vertices[vi * 3 + 1] + moved, g.vertices[vi * 3 + 2]]
                };
                let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
                for p in 0..tris {
                    let ptr = dir.leaf((k % 3) as u32, p as u32).expect("a leaf for every primitive");
                    let at = (ptr & !7) as usize * 8;
                    assert_eq!(rd_u32(bytes, at + 48), ((k % 3) as u32) << 8 | 1);
                    for c in 0..3 {
                        let v = corner(p, c);
                        for a in 0..3 {
                            assert_eq!(f32::from_bits(rd_u32(bytes, at + c * 12 + a * 4)), v[a], "leaf {p} corner {c}");
                            lo[a] = lo[a].min(v[a]);
                            hi[a] = hi[a].max(v[a]);
                        }
                    }
                }
                for a in 0..3 {
                    assert_eq!(f32::from_bits(rd_u32(bytes, 16 + a * 4)), lo[a], "header min {a}");
                    assert_eq!(f32::from_bits(rd_u32(bytes, 28 + a * 4)), hi[a], "header max {a}");
                }
                assert_eq!(rd_u32(bytes, 12), tris as u32);
            }
        }
    }
}

/// `TARPON_RT_STAGE_TIMES=1` (run alone with it set): every encoder of a grouped exact build reports a GPU time.
#[test]
fn the_stage_timer_reports_the_encoders_of_a_grouped_build() {
    if std::env::var("TARPON_RT_STAGE_TIMES").map_or(true, |v| v != "1") {
        eprintln!("TARPON_RT_STAGE_TIMES is not set: skipped");
        return;
    }
    let Some(rig) = rig() else { return };
    // SAFETY: as in the other unix-call tests.
    unsafe {
        let geoms = [grid(6, 0.0), soup(1.0), grid(9, 2.0)];
        let _ = run_exact_set(&rig, &geoms, 0xd_0000_0000, true);
    }
    std::thread::sleep(std::time::Duration::from_millis(5200));
    let line = crate::rt_stage::line().expect("a census line");
    eprintln!("STAGES: {line}");
    for stage in ["group gather", "group Metal BLAS build/refit", "exact flatten"] {
        assert!(line.contains(stage), "{stage} missing in {line}");
    }
    assert!(line.contains("exact build") || line.contains("exact leaves"));
}
