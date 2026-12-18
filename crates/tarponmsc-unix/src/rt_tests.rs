//! Tests of `rt`: the pure parts, then (a Metal device with ray tracing
//! required, else skipped unless `TARPON_TEST_NO_SKIP=1`) a structure built
//! from recorded triangles with rays compared against a CPU reference, and
//! the fallback. Tiny and bounded; GPU tests run one process at a time:
//! `cargo test -p tarponmsc-unix rt:: -- --test-threads=1`.

use std::time::Duration;

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush};
use crate::rt::*;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

#[test]
fn chunks_cover_the_range_exactly() {
    let all: Vec<_> = chunks(10, 4).collect();
    assert_eq!(all, vec![(0, 4), (4, 4), (8, 2)]);
    assert_eq!(chunks(0, 4).count(), 0);
    assert_eq!(chunks(5, 0).count(), 5, "a zero chunk size is one");
    assert_eq!(
        chunks(u32::MAX, 1 << 20)
            .map(|c| u64::from(c.1))
            .sum::<u64>(),
        u64::from(u32::MAX)
    );
}

#[test]
fn vertex_formats_are_read_and_short_buffers_refused() {
    let mut b = Vec::new();
    for v in [1.0f32, 2.0, 3.0, 9.0, 4.0, 5.0, 6.0, 9.0] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    // R32G32B32_FLOAT, stride 16.
    assert_eq!(
        pack_vertices(6, 16, 2, &b[..28]),
        Some(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    );
    assert_eq!(pack_vertices(6, 16, 2, &b[..27]), None, "short");
    assert_eq!(pack_vertices(6, 8, 2, &b), None, "stride below the vertex");
    assert_eq!(pack_vertices(99, 16, 2, &b), None, "unknown format");
    assert_eq!(pack_vertices(6, 16, 0, &b), None);
    assert_eq!(pack_vertices(6, usize::MAX, 3, &b), None, "overflow");
    // R16G16B16A16_FLOAT: 1.0 = 0x3c00, -2.0 = 0xc000, 0.5 = 0x3800.
    let h = [0x00, 0x3c, 0x00, 0xc0, 0x00, 0x38, 0, 0];
    assert_eq!(pack_vertices(10, 8, 1, &h), Some(vec![1.0, -2.0, 0.5]));
}

#[test]
fn half_floats_cover_subnormals_and_specials() {
    let one = |h: u16| pack_vertices(34, 4, 1, &[h as u8, (h >> 8) as u8, 0, 0]).unwrap()[0];
    assert_eq!(one(0x0000), 0.0);
    assert_eq!(one(0x0001), 2f32.powi(-24));
    assert_eq!(one(0x03ff), 1023.0 * 2f32.powi(-24));
    assert!(one(0x7c00).is_infinite());
    assert!(one(0x7e00).is_nan());
}

#[test]
fn indices_are_read_and_the_check_catches_garbage() {
    assert_eq!(
        pack_indices(57, 3, &[1, 0, 2, 0, 3, 0]),
        Some(Indices::U16(vec![1, 2, 3]))
    );
    assert_eq!(
        pack_indices(53, 3, &[1, 0, 2, 0, 3, 0]),
        Some(Indices::U16(vec![1, 2, 3]))
    );
    assert_eq!(
        pack_indices(42, 1, &[7, 0, 0, 0]),
        Some(Indices::U32(vec![7]))
    );
    assert_eq!(pack_indices(42, 2, &[7, 0, 0, 0]), None);
    assert_eq!(pack_indices(0, 1, &[0; 8]), None);
    let ok = TriGeom {
        vertices: vec![0.0; 9],
        indices: Some(Indices::U16(vec![0, 1, 2])),
        opaque: true,
    };
    assert!(ok.check().is_ok());
    let past = TriGeom {
        indices: Some(Indices::U16(vec![0, 1, 3])),
        ..ok.clone()
    };
    assert!(
        matches!(past.check(), Err(RtError::Unsupported(_))),
        "index past the vertices"
    );
    let nan = TriGeom {
        vertices: vec![f32::NAN; 9],
        ..ok.clone()
    };
    assert!(nan.check().is_err());
    let empty = TriGeom {
        vertices: vec![],
        indices: None,
        opaque: true,
    };
    assert!(empty.check().is_err());
    let ragged = TriGeom {
        vertices: vec![0.0; 12],
        indices: None,
        opaque: true,
    };
    assert!(
        ragged.check().is_err(),
        "four vertices are not whole triangles"
    );
}

#[test]
fn the_fallback_turns_off_once_and_stays_off() {
    let mut fb = Fallback::default();
    assert_eq!(fb.guard::<u8>(Ok(1)), Some(1));
    assert!(!fb.is_off());
    assert_eq!(fb.guard::<u8>(Err(RtError::Unsupported("x".into()))), None);
    assert!(!fb.is_off(), "an unsupported structure only stays empty");
    assert_eq!(fb.guard::<u8>(Err(RtError::Timeout("build"))), None);
    assert_eq!(fb.reason(), Some(&RtError::Timeout("build")));
    fb.turn_off(RtError::Failed("later".into()));
    assert_eq!(
        fb.reason(),
        Some(&RtError::Timeout("build")),
        "the first reason stays"
    );
}

#[test]
fn the_reference_hits_the_nearest_triangle() {
    let g = quad_grid(2, 0.0);
    let hit = reference_trace(&g, &([0.25, 5.0, 0.25], [0.0, -1.0, 0.0])).unwrap();
    assert!((hit.t - 5.0).abs() < 1e-5);
    assert!(reference_trace(&g, &([9.0, 5.0, 9.0], [0.0, -1.0, 0.0])).is_none());
    assert!(
        reference_trace(&g, &([0.25, 5.0, 0.25], [0.0, 1.0, 0.0])).is_none(),
        "behind the ray"
    );
}

/// An n x n grid of unit quads in the y = `y` plane, indexed 16-bit.
fn quad_grid(n: u32, y: f32) -> TriGeom {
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
            let (b, c, d) = (a + 1, a + (n as u16 + 1), a + n as u16 + 2);
            idx.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }
    TriGeom {
        vertices,
        indices: Some(Indices::U16(idx)),
        opaque: true,
    }
}

/// A soup of triangles over a 12 x 12 area at height `y`, unindexed.
fn soup(y: f32) -> TriGeom {
    let mut v = Vec::new();
    for k in 0..300u32 {
        let (cx, cz) = ((k * 7 % 24) as f32 * 0.5, (k * 13 % 24) as f32 * 0.5);
        v.extend_from_slice(&[cx, y, cz, cx + 0.4, y, cz, cx, y, cz + 0.4]);
    }
    TriGeom {
        vertices: v,
        indices: None,
        opaque: true,
    }
}

fn rays(n: u32) -> Vec<Ray> {
    (0..n)
        .map(|i| {
            let (u, v) = (
                (i * 37 % 211) as f32 / 211.0 * 13.0 - 0.5,
                (i * 91 % 223) as f32 / 223.0 * 13.0 - 0.5,
            );
            ([u, 10.0, v], [0.0, -1.0, 0.0])
        })
        .collect()
}

struct Rig {
    device: Id,
    queue: Id,
}

fn rig() -> Option<Rig> {
    // SAFETY: Metal calls; objects live for the test.
    unsafe {
        let device = MTLCreateSystemDefaultDevice();
        let ok = !device.is_null() && send!(device, c"supportsRaytracing"; -> u8) != 0;
        if !ok {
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

#[test]
fn a_structure_built_from_recorded_triangles_answers_rays_like_the_reference() {
    let Some(rig) = rig() else { return };
    // SAFETY: live Metal objects on one device; everything finished before the end.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        // Two geometries in one structure: an indexed grid at y = 0 and a soup at y = 1.
        let geoms = vec![quad_grid(12, 0.0), soup(1.0)];
        let budget = Budget::default();
        let blas = build_blas(rig.device, rig.queue, &geoms, budget.build).expect("a build");
        assert_eq!(blas.triangles, 12 * 12 * 2 + 300);
        let tracer = Tracer::new(rig.device).expect("the trace kernel");
        let mut fb = Fallback::default();
        let r = rays(4096);
        // 700 rays a chunk: six chunks, each its own command buffer.
        let small = Budget {
            rays_per_chunk: 700,
            ..budget
        };
        let got = tracer.trace(&mut fb, rig.device, rig.queue, &blas, &r, &small);
        assert!(!fb.is_off());
        assert_eq!(fb.chunks, 6);
        let (mut hits, mut bad) = (0, 0);
        for (ray, g) in r.iter().zip(&got) {
            let best = geoms
                .iter()
                .enumerate()
                .filter_map(|(gi, geom)| reference_trace(geom, ray).map(|h| (gi, h)))
                .min_by(|a, b| a.1.t.total_cmp(&b.1.t));
            match (best, g) {
                (None, None) => {}
                (Some((_, want)), Some(h)) => {
                    hits += 1;
                    // Edge cases (a ray exactly on a shared edge) may pick the neighbour:
                    // distance must match, the primitive may differ only there.
                    if (want.t - h.t).abs() > 1e-3 {
                        bad += 1;
                    }
                }
                _ => bad += 1,
            }
        }
        eprintln!("rt: {hits} hits of {} rays, {bad} disagreements", r.len());
        assert!(hits > 1000, "the rays hit something ({hits})");
        assert!(bad <= 4, "{bad} rays disagree with the reference");
        drop(blas);
        objc_autoreleasePoolPop(pool);
    }
}

#[test]
fn a_bad_structure_is_refused_before_the_gpu_and_a_failed_job_turns_rays_off() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let bad = TriGeom {
            vertices: vec![0.0; 9],
            indices: Some(Indices::U32(vec![0, 1, 99])),
            opaque: true,
        };
        assert!(matches!(
            build_blas(rig.device, rig.queue, &[bad], Duration::from_millis(100)),
            Err(RtError::Unsupported(_))
        ));
        // A real structure, then a zero budget for the rays: the chunk may
        // finish before the first poll (then nothing fails); when it does
        // not, ray tracing turns off, later rays all miss and submit nothing.
        let blas = build_blas(
            rig.device,
            rig.queue,
            &[quad_grid(4, 0.0)],
            Duration::from_millis(250),
        )
        .expect("a build");
        let tracer = Tracer::new(rig.device).expect("kernel");
        let mut fb = Fallback::default();
        let r = rays(512);
        let tight = Budget {
            trace: Duration::ZERO,
            ..Budget::default()
        };
        let first = tracer.trace(&mut fb, rig.device, rig.queue, &blas, &r, &tight);
        assert_eq!(first.len(), r.len());
        fb.turn_off(RtError::Timeout("forced by the test")); // either way: off now
        let chunks_before = fb.chunks;
        let after = tracer.trace(
            &mut fb,
            rig.device,
            rig.queue,
            &blas,
            &r,
            &Budget::default(),
        );
        assert!(
            after.iter().all(Option::is_none),
            "off: every ray is a miss"
        );
        assert_eq!(fb.chunks, chunks_before, "off: nothing was submitted");
        assert_eq!(fb.rays_missed_while_off, r.len() as u64);
        // Let anything still running finish before the pool and structure go.
        std::thread::sleep(Duration::from_millis(300));
        std::mem::forget(blas); // a stuck job could still read it
        objc_autoreleasePoolPop(pool);
    }
}
