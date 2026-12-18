//! GPU test of `rt_leafmap`: the leaf table the kernel fills from a built structure's bytes equals the CPU
//! reference (`tarpon_shader::rtrefl::LeafDirectory`) entry for entry, with and without paired leaves, and
//! bad inputs set status bits without writing. Run one at a time (`-- --test-threads=1`).

use std::time::Duration;

use tarpon_shader::rtbvh::{Format, Triangle, build_bottom};
use tarpon_shader::rtrefl::LeafDirectory;

use crate::objc::Id;
use crate::rt::*;
use crate::rt_gather::Segments;
use crate::rt_leafmap::*;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

const BUDGET: Duration = Duration::from_millis(500);

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 40) as f32) / (1u64 << 24) as f32
}

/// A quad grid (pairs) as geometry 0, a soup as geometry 2 (geometry 1 empty).
fn scene() -> (Vec<Triangle>, Vec<u32>) {
    let mut tris = Vec::new();
    let n = 20;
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
    let mut s = 5u64;
    for p in 0..500 {
        let o = [lcg(&mut s) * 20.0, lcg(&mut s) * 20.0, 1.0 + lcg(&mut s)];
        let v = std::array::from_fn(|_| {
            [
                o[0] + lcg(&mut s) - 0.5,
                o[1] + lcg(&mut s) - 0.5,
                o[2] + lcg(&mut s) * 0.2,
            ]
        });
        tris.push(Triangle {
            v,
            geometry: 2 << 8 | 1,
            primitive: p,
        });
    }
    (tris, vec![(n * n * 2) as u32, 0, 500])
}

#[test]
fn the_gpu_leaf_table_equals_the_cpu_directory() {
    // SAFETY: Metal calls; objects live for the test.
    unsafe {
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() || send!(device, c"supportsRaytracing"; -> u8) == 0 {
            assert!(
                std::env::var("TARPON_TEST_NO_SKIP").map_or(true, |v| v != "1"),
                "no ray-tracing device"
            );
            eprintln!("no ray-tracing Metal device: skipped");
            return;
        }
        let queue = send!(device, c"newCommandQueue"; -> Id);
        let pipes = LeafPipelines::new(device).unwrap();
        let (tris, counts) = scene();
        for pairs in [false, true] {
            let built = build_bottom(
                Format {
                    box16: false,
                    pairs,
                },
                &tris,
            );
            let va = 0x4000_0000u64;
            let buf = shared_buffer(device, &built.bytes);
            let gpu = send!(buf, c"gpuAddress"; -> u64);
            let segs = Segments::new(vec![(va, built.bytes.len() as u64, gpu)]).unwrap();
            let max_leaves = built.bytes.len() as u32 / 64;
            let map = leaf_table(
                &pipes,
                device,
                queue,
                &segs,
                &[buf],
                va,
                max_leaves,
                &counts,
                BUDGET,
            )
            .unwrap();
            let (table, status) = map.read();
            assert_eq!(status, 0, "pairs {pairs}");
            let dir = LeafDirectory::scan(&built.bytes).unwrap();
            let (want, base) = dir.flat(&counts).unwrap();
            assert_eq!(base, map.base);
            assert_eq!(table, want, "pairs {pairs}");
            assert!(table.iter().all(|&e| e != NO_LEAF));
            let seconds = table.iter().filter(|&&e| e & 7 == 1).count();
            assert_eq!(pairs, seconds > 0);

            // Descriptor counts too small: the kernel flags it and leaves entries out of range alone.
            let small = leaf_table(
                &pipes,
                device,
                queue,
                &segs,
                &[buf],
                va,
                max_leaves,
                &[10, 0, 10],
                BUDGET,
            )
            .unwrap();
            let (t, st) = small.read();
            assert_ne!(st & status::OUT_OF_RANGE, 0);
            assert_eq!(t.len(), 20);

            // A bound below the real leaf count: refused.
            let low =
                leaf_table(&pipes, device, queue, &segs, &[buf], va, 3, &counts, BUDGET).unwrap();
            assert_ne!(low.read().1 & status::HEADER_BAD, 0);

            // An address no segment holds.
            let lost = leaf_table(
                &pipes,
                device,
                queue,
                &segs,
                &[buf],
                va + 0x100_0000,
                max_leaves,
                &counts,
                BUDGET,
            )
            .unwrap();
            assert_ne!(lost.read().1 & status::HEADER_UNRESOLVED, 0);
            release_all(&[buf]);
        }
    }
}

/// The arena the candidate loop reads: instance word -> directory -> geometry entries -> leaf pointer,
/// compared with the CPU directories, for two bottom levels and a top level that names them (and one unknown).
#[test]
fn the_arena_chain_gives_every_instance_its_leaf_pointers() {
    // SAFETY: Metal calls; objects live for the test.
    unsafe {
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() || send!(device, c"supportsRaytracing"; -> u8) == 0 {
            assert!(
                std::env::var("TARPON_TEST_NO_SKIP").map_or(true, |v| v != "1"),
                "no ray-tracing device"
            );
            eprintln!("no ray-tracing Metal device: skipped");
            return;
        }
        let queue = send!(device, c"newCommandQueue"; -> Id);
        let (tris_a, counts_a) = scene();
        let tris_b: Vec<Triangle> = tris_a.iter().take(200).cloned().collect();
        let counts_b = vec![200u32];
        let fmt = Format {
            box16: false,
            pairs: true,
        };
        let a = build_bottom(fmt, &tris_a);
        let b = build_bottom(fmt, &tris_b);
        let (va_a, va_b, va_i) = (0x4000_0000u64, 0x5000_0000u64, 0x6000_0000u64);
        // Five instances: A, B, A, unknown, B.
        let mut inst = vec![0u8; 5 * 64];
        for (k, va) in [va_a, va_b, va_a, 0x7777_0000u64, va_b]
            .into_iter()
            .enumerate()
        {
            inst[k * 64 + 56..k * 64 + 64].copy_from_slice(&va.to_le_bytes());
        }
        let bufs: Vec<Id> = [&a.bytes, &b.bytes, &inst]
            .iter()
            .map(|x| shared_buffer(device, x))
            .collect();
        let segs = Segments::new(vec![
            (
                va_a,
                a.bytes.len() as u64,
                send!(bufs[0], c"gpuAddress"; -> u64),
            ),
            (
                va_b,
                b.bytes.len() as u64,
                send!(bufs[1], c"gpuAddress"; -> u64),
            ),
            (
                va_i,
                inst.len() as u64,
                send!(bufs[2], c"gpuAddress"; -> u64),
            ),
        ])
        .unwrap();
        let mut arena = LeafArena::new(device).unwrap();
        let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
        arena
            .encode_blas(
                device,
                cmdbuf,
                std::ptr::null_mut(),
                &segs,
                &bufs,
                va_a,
                a.bytes.len() as u32 / 64,
                &counts_a,
            )
            .unwrap();
        arena
            .encode_blas(
                device,
                cmdbuf,
                std::ptr::null_mut(),
                &segs,
                &bufs,
                va_b,
                b.bytes.len() as u32 / 64,
                &counts_b,
            )
            .unwrap();
        let slot = 7u32;
        arena
            .encode_instances(
                device,
                cmdbuf,
                std::ptr::null_mut(),
                &segs,
                &bufs,
                va_i,
                5,
                slot,
                0x0060_0000,
                &[],
                false,
            )
            .unwrap();
        send!(cmdbuf, c"commit"; -> ());
        send!(cmdbuf, c"waitUntilCompleted"; -> ());
        assert_eq!(send!(cmdbuf, c"status"; -> u64), 4);
        assert!(arena.sweep());
        assert_eq!(arena.seen, 0);
        let (_, _, buf) = arena.binding();
        let words = std::slice::from_raw_parts(
            send!(buf, c"contents"; -> *const u32),
            ARENA_WORDS as usize,
        );
        assert_eq!(
            words[tarpon_shader::rtslots::key_word(slot) as usize],
            0x0060_0000
        );
        let dir_a = LeafDirectory::scan(&a.bytes).unwrap();
        let dir_b = LeafDirectory::scan(&b.bytes).unwrap();
        for (k, (dir, counts)) in [
            (Some(&dir_a), &counts_a),
            (Some(&dir_b), &counts_b),
            (Some(&dir_a), &counts_a),
            (None, &counts_a),
            (Some(&dir_b), &counts_b),
        ]
        .into_iter()
        .enumerate()
        {
            let d = words[(slot * INSTANCE_CAP) as usize + k] as usize;
            let Some(dir) = dir else {
                assert_eq!(d, 0, "unknown bottom level");
                continue;
            };
            assert!(d >= DIR_BASE as usize);
            // The directory is by Metal geometry id: the geometries with triangles, in order.
            for (m, (g, &n)) in counts
                .iter()
                .enumerate()
                .filter(|(_, n)| **n > 0)
                .enumerate()
            {
                let first = words[d + m] as usize;
                for prim in 0..n {
                    let got = words[first + prim as usize];
                    assert_eq!(
                        Some(got),
                        dir.leaf(g as u32, prim),
                        "instance {k} g {g} p {prim}"
                    );
                }
            }
        }
        // Instance 0 and 2 share one directory.
        assert_eq!(
            words[(slot * INSTANCE_CAP) as usize],
            words[(slot * INSTANCE_CAP) as usize + 2]
        );
        // Rebuilding the same shape reuses its place.
        let before = arena.binding().0;
        let cb2 = send!(queue, c"commandBuffer"; -> Id);
        arena
            .encode_blas(
                device,
                cb2,
                std::ptr::null_mut(),
                &segs,
                &bufs,
                va_a,
                a.bytes.len() as u32 / 64,
                &counts_a,
            )
            .unwrap();
        send!(cb2, c"commit"; -> ());
        send!(cb2, c"waitUntilCompleted"; -> ());
        assert!(arena.sweep());
        assert_eq!(arena.binding().0, before);
        assert_eq!(
            words[(slot * INSTANCE_CAP) as usize],
            words[(slot * INSTANCE_CAP) as usize + 2]
        );
        release_all(&bufs);
    }
}
