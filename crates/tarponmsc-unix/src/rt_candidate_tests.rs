//! GPU check of the candidate-loop semantics the lowered GI/shadow/reflection programs lean on (run one at a
//! time; skipped without a ray-tracing device, as `rt_gather_tests`):
//!
//! * (a) alpha-tested triangles: a query with every triangle forced non-opaque reports candidates; a loop that
//!   rejects the transparent ones (alpha below 0.125) and commits the others ends on exactly the hit a CPU
//!   walk over every triangle (sorted by distance, first accepted) ends on;
//! * (b) two top levels, near and far, each bound under the slot its address hashes to
//!   (`tarpon_shader::emit::tlas_slot_index_of_base`, the function the translation and the host use), a ray
//!   selecting its structure by that slot only;
//! * the opaque nearest hit equals the title's own BVH model (`rtbvh::trace`) on the same scene.
//!
//! (c), the single-site node answers, is a CPU contract test in `tarpon_shader::rtgi` (it needs no GPU).

use std::ffi::c_void;

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush};
use crate::rt::*;
use crate::rt_gather::*;
use crate::rt_gather_tests::*;

const KERNEL: &std::ffi::CStr = cr#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

struct Cand { uint inst; uint geom; uint prim; uint ok; float t; float u; float v; uint front; };

static uint slot_of(uint base) {
    uint k = base >> 8;
    uint h = k ^ (k >> 5) ^ (k >> 10) ^ (k >> 15);
    return h & 127u;
}
static float alpha_at(float3 p) { return fract(p.x * 2.71f + p.z * 1.93f + 0.37f * p.y); }
static bool tested(uint uid) { return uid == 1 || uid == 2 || uid == 3 || uid == 11 || uid == 12; }

// One candidate loop: non-opaque candidates, the title's alpha test, commit.
static void run(instance_acceleration_structure as, ray r, uint mode, device Cand *cands,
                thread uint &n, thread float &t_out, thread uint &uid_out, thread uint &prim_out) {
    intersection_params prm;
    prm.force_opacity(forced_opacity::non_opaque);
    intersection_query<triangle_data, instancing> q(r, as, 0xFF, prm);
    n = 0;
    t_out = -1.0f; uid_out = 0xffffffffu; prim_out = 0xffffffffu;
    while (q.next()) {
        if (q.get_candidate_intersection_type() != intersection_type::triangle) continue;
        float t = q.get_candidate_triangle_distance();
        uint uid = q.get_candidate_user_instance_id();
        float3 p = r.origin + r.direction * t;
        bool ok = !tested(uid) || alpha_at(p) >= 0.125f;
        if (n < 16) {
            float2 b = q.get_candidate_triangle_barycentric_coord();
            Cand c; c.inst = q.get_candidate_instance_id(); c.geom = q.get_candidate_geometry_id();
            c.prim = q.get_candidate_primitive_id(); c.ok = ok ? 1 : 0; c.t = t; c.u = b.x; c.v = b.y;
            c.front = q.is_candidate_triangle_front_facing() ? 1 : 0;
            cands[n] = c;
        }
        n++;
        if (ok) {
            q.commit_triangle_intersection();
            if (mode == 1) break;
        }
    }
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        t_out = q.get_committed_distance();
        uid_out = q.get_committed_user_instance_id();
        prim_out = q.get_committed_primitive_id();
    }
}

// rays: 8 words each: origin, direction, the walk's base key (va >> 8), a pad.
kernel void trace_cand(instance_acceleration_structure as0 [[buffer(0)]],
                       instance_acceleration_structure as1 [[buffer(1)]],
                       device const uint *rays [[buffer(2)]],
                       constant uint *keys [[buffer(3)]],
                       device float *out_t [[buffer(4)]],
                       device uint *out_uid [[buffer(5)]],
                       device uint *out_prim [[buffer(6)]],
                       device uint *out_n [[buffer(7)]],
                       device Cand *cands [[buffer(8)]],
                       constant uint &mode [[buffer(9)]],
                       uint i [[thread_position_in_grid]]) {
    device const uint *w = rays + i * 8;
    ray r;
    r.origin = float3(as_type<float>(w[0]), as_type<float>(w[1]), as_type<float>(w[2]));
    r.direction = float3(as_type<float>(w[3]), as_type<float>(w[4]), as_type<float>(w[5]));
    r.min_distance = 0.0f;
    r.max_distance = 1.0e30f;
    uint s = slot_of(w[6]);
    uint n = 0; float t = -1.0f; uint uid = 0xffffffffu; uint prim = 0xffffffffu;
    if (s == slot_of(keys[0])) run(as0, r, mode, cands + i * 16, n, t, uid, prim);
    else if (s == slot_of(keys[1])) run(as1, r, mode, cands + i * 16, n, t, uid, prim);
    out_t[i] = t; out_uid[i] = uid; out_prim[i] = prim; out_n[i] = n;
}

kernel void slot_probe(constant uint *keys [[buffer(0)]], device uint *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) { out[i] = slot_of(keys[i]); }
"#;

/// A candidate as the kernel reports it (32 bytes).
#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct Cand {
    inst: u32,
    geom: u32,
    prim: u32,
    ok: u32,
    t: f32,
    u: f32,
    v: f32,
    front: u32,
}

fn alpha_at(p: [f32; 3]) -> f32 {
    let x = p[0] * 2.71 + p[2] * 1.93 + 0.37 * p[1];
    x - x.floor()
}

fn tested(uid: u32) -> bool {
    matches!(uid, 1 | 2 | 3 | 11 | 12)
}

unsafe fn pipeline(rig: &Rig, name: &std::ffi::CStr) -> Id {
    // SAFETY: Metal calls with their methods' signatures.
    unsafe {
        let mut error: Id = std::ptr::null_mut();
        let lib = send!(rig.device, c"newLibraryWithSource:options:error:",
            nsstring(KERNEL) => Id, std::ptr::null_mut::<c_void>() => Id, &raw mut error => *mut Id; -> Id);
        assert!(!lib.is_null(), "the candidate kernel compiles");
        let f = send!(lib, c"newFunctionWithName:", nsstring(name) => Id; -> Id);
        let p = send!(rig.device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id);
        assert!(!p.is_null());
        p
    }
}

struct Out {
    t: Vec<f32>,
    uid: Vec<u32>,
    prim: Vec<u32>,
    n: Vec<u32>,
    cands: Vec<Cand>,
}

#[allow(clippy::too_many_arguments)]
unsafe fn run(
    rig: &Rig,
    pipe: Id,
    tlas: [Id; 2],
    resident: &[Id],
    rays: &[u32],
    keys: [u32; 2],
    mode: u32,
) -> Out {
    // SAFETY: Metal calls on live objects.
    unsafe {
        let n = (rays.len() / 8) as u64;
        let ray_buf = shared_buffer(rig.device, as_bytes(rays));
        let key_buf = shared_buffer(rig.device, as_bytes(&keys));
        let mk = |bytes: u64| send!(rig.device, c"newBufferWithLength:options:", bytes => u64, 0u64 => u64; -> Id);
        let (ot, ou, op, on, oc) = (mk(n * 4), mk(n * 4), mk(n * 4), mk(n * 4), mk(n * 16 * 32));
        let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
        let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
        send!(enc, c"setComputePipelineState:", pipe => Id; -> ());
        for (k, &t) in tlas.iter().enumerate() {
            send!(enc, c"setAccelerationStructure:atBufferIndex:", t => Id, k as u64 => u64; -> ());
            send!(enc, c"useResource:usage:", t => Id, 1u64 => u64; -> ());
        }
        for &b in resident {
            send!(enc, c"useResource:usage:", b => Id, 1u64 => u64; -> ());
        }
        for (i, b) in [ray_buf, key_buf, ot, ou, op, on, oc]
            .into_iter()
            .enumerate()
        {
            send!(enc, c"setBuffer:offset:atIndex:", b => Id, 0u64 => u64, (i + 2) as u64 => u64; -> ());
        }
        send!(enc, c"setBytes:length:atIndex:", (&raw const mode).cast::<c_void>() => *const c_void, 4u64 => u64, 9u64 => u64; -> ());
        crate::rt_gather::dispatch2d(enc, pipe, n, 1);
        send!(enc, c"endEncoding"; -> ());
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: vec![],
            finished: false,
        };
        pending
            .wait("candidate trace", BUDGET)
            .expect("the trace finishes");
        let rd_f = |b: Id| {
            std::slice::from_raw_parts(send!(b, c"contents"; -> *const f32), n as usize).to_vec()
        };
        let rd_u = |b: Id| {
            std::slice::from_raw_parts(send!(b, c"contents"; -> *const u32), n as usize).to_vec()
        };
        let cands =
            std::slice::from_raw_parts(send!(oc, c"contents"; -> *const Cand), n as usize * 16)
                .to_vec();
        Out {
            t: rd_f(ot),
            uid: rd_u(ou),
            prim: rd_u(op),
            n: rd_u(on),
            cands,
        }
    }
}

/// The world-space triangles of one instance of `g` under `m` (row-major 3x4), with their primitive index.
fn world_triangles(g: &TriGeom, m: &[f32; 12]) -> Vec<[[f32; 3]; 3]> {
    let w = transform(g, m);
    let idx: Vec<usize> = match &w.indices {
        Some(Indices::U16(i)) => i.iter().map(|&x| x as usize).collect(),
        Some(Indices::U32(i)) => i.iter().map(|&x| x as usize).collect(),
        None => (0..w.vertices.len() / 3).collect(),
    };
    idx.chunks(3)
        .map(|c| {
            std::array::from_fn(|k| {
                let v = &w.vertices[c[k] * 3..c[k] * 3 + 3];
                [v[0], v[1], v[2]]
            })
        })
        .collect()
}

/// A vertical ray down: barycentrics in xz. `(t, margin)`: margin is the smallest barycentric, so a hit near an
/// edge (|margin| small) is ambiguous between the references.
fn down(tri: &[[f32; 3]; 3], o: [f32; 3]) -> Option<(f32, f32)> {
    down_uv(tri, o).map(|(t, m, _, _)| (t, m))
}

/// [`down`] with the weights of the second and third vertex (the barycentrics Metal and the title's triangle
/// result both report for a plain triangle: nibble 9, I = 1, J = 2).
fn down_uv(tri: &[[f32; 3]; 3], o: [f32; 3]) -> Option<(f32, f32, f32, f32)> {
    let (e1, e2) = (
        [tri[1][0] - tri[0][0], tri[1][2] - tri[0][2]],
        [tri[2][0] - tri[0][0], tri[2][2] - tri[0][2]],
    );
    let det = e1[0] * e2[1] - e1[1] * e2[0];
    if det.abs() < 1e-9 {
        return None;
    }
    let s = [o[0] - tri[0][0], o[2] - tri[0][2]];
    let u = (s[0] * e2[1] - s[1] * e2[0]) / det;
    let v = (e1[0] * s[1] - e1[1] * s[0]) / det;
    let margin = u.min(v).min(1.0 - u - v);
    let y = tri[0][1] + u * (tri[1][1] - tri[0][1]) + v * (tri[2][1] - tri[0][1]);
    Some((o[1] - y, margin, u, v))
}

/// Two keys (a structure's address `>> 8`, low 32 bits) whose slots differ, from `tarpon_shader`'s function.
fn keys() -> [u32; 2] {
    use tarpon_shader::emit::tlas_slot_index_of_base;
    let a = (0x5_0000_0000u64 >> 8) as u32;
    let mut b = (0x6_0000_0000u64 >> 8) as u32;
    while tlas_slot_index_of_base(a) == tlas_slot_index_of_base(b) {
        b += 0x100;
    }
    [a, b]
}

#[test]
fn the_slot_function_of_the_kernel_is_the_one_the_translation_and_host_use() {
    let Some(rig) = rig() else { return };
    // SAFETY: Metal calls on live objects.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let pipe = pipeline(&rig, c"slot_probe");
        let keys: Vec<u32> = (0..256u32)
            .map(|k| k.wrapping_mul(0x0101_3779) ^ 0x5_0000)
            .collect();
        let kb = shared_buffer(rig.device, as_bytes(&keys));
        let ob =
            send!(rig.device, c"newBufferWithLength:options:", 1024u64 => u64, 0u64 => u64; -> Id);
        let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
        let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
        send!(enc, c"setBuffer:offset:atIndex:", kb => Id, 0u64 => u64, 0u64 => u64; -> ());
        send!(enc, c"setBuffer:offset:atIndex:", ob => Id, 0u64 => u64, 1u64 => u64; -> ());
        crate::rt_gather::dispatch2d(enc, pipe, 256, 1);
        send!(enc, c"endEncoding"; -> ());
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: vec![],
            finished: false,
        };
        pending.wait("slot probe", BUDGET).expect("done");
        let got = std::slice::from_raw_parts(send!(ob, c"contents"; -> *const u32), 256);
        for (k, &key) in keys.iter().enumerate() {
            assert_eq!(
                got[k],
                tarpon_shader::emit::tlas_slot_index_of_base(key),
                "key {key:#x}"
            );
        }
        objc_autoreleasePoolPop(pool);
    }
}

#[test]
fn alpha_tested_candidates_and_two_top_levels_end_on_the_cpu_walks_hit() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let g = grid(8, 0.0);
        let va = Mem::new(&rig, 0x5_0000_0000, &vertex_bytes(&g.vertices, 12));
        let ia = Mem::new(&rig, 0x5_1000_0000, &index_bytes(&g));
        let blas_va = 0xAAAA_0000u64;
        // Near: three alpha-tested layers (ids 1..3, y = 3, 2, 1, staggered in x) over an opaque floor (id 4).
        // Far: two tested layers (11, 12) over an opaque floor (13), higher up and shifted.
        let m = |x: f32, y: f32| [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, y, 0.0, 0.0, 1.0, 0.0];
        let near = [
            (1u32, m(0.0, 3.0)),
            (2, m(0.37, 2.0)),
            (3, m(0.71, 1.0)),
            (4, m(0.0, 0.0)),
        ];
        let far = [(11u32, m(0.2, 7.0)), (12, m(0.55, 6.0)), (13, m(0.0, 5.0))];
        let descs = |s: &[(u32, [f32; 12])]| -> Vec<u8> {
            s.iter()
                .flat_map(|&(id, mm)| d3d12_instance(mm, id, 0xff, 0, 0, blas_va))
                .collect()
        };
        let (nb, fb) = (descs(&near), descs(&far));
        let near_mem = Mem::new(&rig, 0x7_0000_0000, &nb);
        let far_mem = Mem::new(&rig, 0x7_1000_0000, &fb);
        let arena = [va.buf, ia.buf, near_mem.buf, far_mem.buf];
        let segs = Segments::new(vec![
            va.segment(),
            ia.segment(),
            near_mem.segment(),
            far_mem.segment(),
        ])
        .unwrap();
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let job = GatherJob {
            transform_va: 0,
            vertex_va: va.va,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count: g.vertices.len() as u32 / 3,
            index_format: 57,
            index_va: ia.va,
            index_count: ia.len as u32 / 2,
        };
        let gathered =
            gather(&pipes, rig.device, rig.queue, &segs, &arena, &[job], BUDGET).expect("gather");
        let blas = build_gathered(rig.device, rig.queue, &gathered, true, BUDGET).expect("build");
        let map = [(blas_va, resource_id(blas.structure))];
        let conv_n = convert_instances(
            &pipes,
            rig.device,
            rig.queue,
            &segs,
            &arena,
            near_mem.va,
            4,
            &map,
            BUDGET,
        )
        .expect("near");
        let conv_f = convert_instances(
            &pipes, rig.device, rig.queue, &segs, &arena, far_mem.va, 3, &map, BUDGET,
        )
        .expect("far");
        let tlas_n = build_top(rig.device, rig.queue, conv_n, 4, BUDGET).expect("near top");
        let tlas_f = build_top(rig.device, rig.queue, conv_f, 3, BUDGET).expect("far top");
        let keys = keys();
        // Rays: down from y = 20, positions off the grid lines and diagonals (and a margin check below).
        let mut words: Vec<u32> = Vec::new();
        let mut which: Vec<usize> = Vec::new();
        let mut seed = 77u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / (1u64 << 24) as f32
        };
        for i in 0..4096usize {
            let o = [0.2 + next() * 7.4, 20.0, 0.2 + next() * 7.4];
            let w = i % 2; // near or far
            words.extend([o[0], o[1], o[2], 0.0, -1.0, 0.0].map(f32::to_bits));
            words.push(keys[w]);
            words.push(0);
            which.push(w);
        }
        let pipe = pipeline(&rig, c"trace_cand");
        let world: [Vec<(u32, Vec<[[f32; 3]; 3]>)>; 2] = [
            near.iter()
                .map(|&(id, mm)| (id, world_triangles(&g, &mm)))
                .collect(),
            far.iter()
                .map(|&(id, mm)| (id, world_triangles(&g, &mm)))
                .collect(),
        ];
        for mode in [0u32, 1] {
            let out = run(
                &rig,
                pipe,
                [tlas_n, tlas_f],
                &[blas.structure],
                &words,
                keys,
                mode,
            );
            let (mut checked, mut bad, mut rejected_changes, mut multi, mut skipped) =
                (0, 0, 0, 0, 0);
            for (i, &w) in which.iter().enumerate() {
                let o = [
                    f32::from_bits(words[i * 8]),
                    f32::from_bits(words[i * 8 + 1]),
                    f32::from_bits(words[i * 8 + 2]),
                ];
                // The CPU walk: every triangle of the selected structure's instances, nearest first, the
                // first one the alpha test accepts.
                let mut hits: Vec<(f32, u32, usize)> = Vec::new();
                let mut ambiguous = false;
                for (id, tris) in &world[w] {
                    for (p, tri) in tris.iter().enumerate() {
                        if let Some((t, margin)) = down(tri, o) {
                            if margin.abs() < 0.01 {
                                ambiguous = true;
                            }
                            if margin > 0.0 {
                                hits.push((t, *id, p));
                            }
                        }
                    }
                }
                hits.sort_by(|a, b| a.0.total_cmp(&b.0));
                let accepts = |h: &(f32, u32, usize)| {
                    !tested(h.1) || alpha_at([o[0], o[1] - h.0, o[2]]) >= 0.125
                };
                for h in &hits {
                    if tested(h.1) && (alpha_at([o[0], o[1] - h.0, o[2]]) - 0.125).abs() < 0.01 {
                        ambiguous = true;
                    }
                }
                if ambiguous {
                    skipped += 1;
                    continue;
                }
                let want = hits.iter().find(|h| accepts(h));
                checked += 1;
                if hits.first().is_some_and(|f| !accepts(f)) {
                    rejected_changes += 1;
                }
                if out.n[i] > 1 {
                    multi += 1;
                }
                let ok = match want {
                    None => out.t[i] < 0.0,
                    Some(h) => {
                        out.t[i] >= 0.0
                            && (out.t[i] - h.0).abs() < 1e-3
                            && out.uid[i] == h.1
                            && out.prim[i] == h.2 as u32
                    }
                };
                // any-hit: the first accepted candidate in Metal's order, so only hit/miss is the same.
                let ok = if mode == 1 {
                    want.is_some() == (out.t[i] >= 0.0)
                } else {
                    ok
                };
                if !ok {
                    bad += 1;
                    if bad <= 8 {
                        eprintln!(
                            "mismatch mode {mode} ray {i} (top {w}) {o:?}: want {want:?}, got t {} uid {} prim {} ({} candidates)",
                            out.t[i], out.uid[i], out.prim[i], out.n[i]
                        );
                    }
                }
            }
            eprintln!(
                "candidate loop mode {mode}: {checked} rays checked ({skipped} ambiguous skipped), {rejected_changes} whose nearest candidate the alpha test rejected, {multi} with several candidates, {bad} disagreements"
            );
            assert_eq!(bad, 0);
            assert!(checked > 3000 && (mode == 1 || rejected_changes > 300 && multi > 300));
            // The candidate records against the title's conventions: the barycentrics are the weights of vertices
            // 1 and 2 (a plain triangle's id nibble 9), and the face sign is D3D12's: these triangles wind so that
            // a ray moving down sees a BACK face (front-clockwise, left-handed), so `den` of the walk's triangle
            // result would be -1.
            let (mut bary_bad, mut face_bad, mut compared) = (0, 0, 0);
            for (i, &w) in which.iter().enumerate() {
                let o = [
                    f32::from_bits(words[i * 8]),
                    f32::from_bits(words[i * 8 + 1]),
                    f32::from_bits(words[i * 8 + 2]),
                ];
                for c in &out.cands[i * 16..i * 16 + (out.n[i] as usize).min(16)] {
                    let tri = &world[w][c.inst as usize].1[c.prim as usize];
                    let Some((_, margin, u, v)) = down_uv(tri, o) else {
                        continue;
                    };
                    if margin.abs() < 0.01 {
                        continue;
                    }
                    compared += 1;
                    if (c.u - u).abs() > 2e-3 || (c.v - v).abs() > 2e-3 {
                        bary_bad += 1;
                        if bary_bad <= 4 {
                            eprintln!(
                                "barycentrics: ray {i} gpu ({}, {}) cpu ({u}, {v})",
                                c.u, c.v
                            );
                        }
                    }
                    if c.front != 0 {
                        face_bad += 1;
                    }
                }
            }
            eprintln!(
                "candidate records: {compared} compared, {bary_bad} barycentric and {face_bad} face-sign disagreements"
            );
            assert_eq!((bary_bad, face_bad), (0, 0));
            // Candidate records: those the kernel marked rejected really are below the threshold.
            let mut seen = 0;
            for (i, &n) in out.n.iter().enumerate() {
                for c in &out.cands[i * 16..i * 16 + (n as usize).min(16)] {
                    let _ = (c.inst, c.geom, c.prim, c.u, c.v, c.front);
                    seen += 1;
                }
            }
            assert!(seen > 3000);
        }
        // A key that hashes to neither slot misses (nothing bound there).
        let mut other = keys[0];
        while tarpon_shader::emit::tlas_slot_index_of_base(other)
            == tarpon_shader::emit::tlas_slot_index_of_base(keys[0])
            || tarpon_shader::emit::tlas_slot_index_of_base(other)
                == tarpon_shader::emit::tlas_slot_index_of_base(keys[1])
        {
            other += 0x100;
        }
        let mut w2 = words[..8].to_vec();
        w2[6] = other;
        let out = run(
            &rig,
            pipe,
            [tlas_n, tlas_f],
            &[blas.structure],
            &w2,
            keys,
            0,
        );
        assert!(out.t[0] < 0.0, "an unbound slot answers a miss");
        release_all(&[tlas_n, tlas_f, conv_n, conv_f]);
        drop((blas, gathered));
        objc_autoreleasePoolPop(pool);
    }
}

// ---- TARPON_RT_ALPHA: the title's per-geometry opaque flags in the Metal bottom level.

const OPACITY_KERNEL: &std::ffi::CStr = cr#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

// One ray per thread straight down. `mode` 0: the structure's own opacity; 1: every triangle forced non-opaque.
// Candidates are rejected (the title's alpha test says "transparent"), so what stays is the committed opaque hit.
kernel void opacity_probe(primitive_acceleration_structure as [[buffer(0)]],
                          device const float *origins [[buffer(1)]],
                          device uint *out_n [[buffer(2)]],
                          device float *out_t [[buffer(3)]],
                          device uint *out_geom [[buffer(4)]],
                          constant uint &mode [[buffer(5)]],
                          uint i [[thread_position_in_grid]]) {
    ray r;
    r.origin = float3(origins[i * 2], 10.0f, origins[i * 2 + 1]);
    r.direction = float3(0.0f, -1.0f, 0.0f);
    r.min_distance = 0.0f;
    r.max_distance = 1.0e30f;
    intersection_params prm;
    if (mode == 1) prm.force_opacity(forced_opacity::non_opaque);
    intersection_query<triangle_data> q(r, as, prm);
    uint n = 0;
    while (q.next()) {
        if (q.get_candidate_intersection_type() == intersection_type::triangle) n++;
    }
    float t = -1.0f; uint g = 0xffffffffu;
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        t = q.get_committed_distance();
        g = q.get_committed_geometry_id();
    }
    out_n[i] = n; out_t[i] = t; out_geom[i] = g;
}
"#;

#[test]
fn the_per_geometry_opaque_flags_the_title_set_reach_the_metal_structure() {
    let Some(rig) = rig() else { return };
    // The pure part: one flag per geometry that has triangles, from bit 0 of the geometry word.
    let job = |count: u32, word: u32| crate::rt_call::RtJob {
        vertex_va: 0,
        index_va: 0,
        vertex_stride: 12,
        vertex_format: 6,
        vertex_count: count,
        index_format: 0,
        index_count: 0,
        pad: word,
        transform_va: 0,
    };
    let jobs = [job(3, 1), job(0, 1), job(3, 256), job(3, 0x201)];
    assert_eq!(
        crate::rt_call::geometry_opacity(&jobs),
        vec![true, false, true]
    );
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        // Geometry 0: an opaque grid at y = 0; geometry 1: a non-opaque (alpha-tested) grid at y = 2 above it.
        let (g0, g1) = (grid(4, 0.0), grid(4, 2.0));
        let v0 = Mem::new(&rig, 0x2_2000_0000, &vertex_bytes(&g0.vertices, 12));
        let i0 = Mem::new(&rig, 0x2_2100_0000, &index_bytes(&g0));
        let v1 = Mem::new(&rig, 0x2_2200_0000, &vertex_bytes(&g1.vertices, 12));
        let i1 = Mem::new(&rig, 0x2_2300_0000, &index_bytes(&g1));
        let segs =
            Segments::new(vec![v0.segment(), i0.segment(), v1.segment(), i1.segment()]).unwrap();
        let mk = |v: &Mem, i: &Mem, g: &TriGeom| GatherJob {
            transform_va: 0,
            vertex_va: v.va,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count: g.vertices.len() as u32 / 3,
            index_format: 57,
            index_va: i.va,
            index_count: index_bytes(g).len() as u32 / 2,
        };
        let jobs = [mk(&v0, &i0, &g0), mk(&v1, &i1, &g1)];
        let pipes = Pipelines::new(rig.device).expect("kernels");
        let arena = [v0.buf, i0.buf, v1.buf, i1.buf];
        let build = |per: Option<&[bool]>, all: bool| {
            let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
            let e = encode_build_opacity(
                &pipes,
                rig.device,
                cmdbuf,
                std::ptr::null_mut(),
                &segs,
                &arena,
                &jobs,
                all,
                per,
                std::ptr::null_mut(),
            )
            .expect("encoded");
            send!(cmdbuf, c"commit"; -> ());
            let mut pending = Pending {
                cmdbuf,
                holds: Vec::new(),
                finished: false,
            };
            pending.wait("opacity build", BUDGET).expect("completes");
            e.structure
        };
        let mut cases = Vec::new();
        // The origins: the middle of 16 cells of the 4x4 grid (every ray crosses both layers).
        let mut origins = Vec::new();
        for z in 0..4 {
            for x in 0..4 {
                origins.extend_from_slice(&[x as f32 + 0.3, z as f32 + 0.3]);
            }
        }
        let n = (origins.len() / 2) as u64;
        let ob = shared_buffer(rig.device, as_bytes(&origins));
        let lib = {
            let mut error: Id = std::ptr::null_mut();
            send!(rig.device, c"newLibraryWithSource:options:error:",
                nsstring(OPACITY_KERNEL) => Id, std::ptr::null_mut::<c_void>() => Id, &raw mut error => *mut Id; -> Id)
        };
        assert!(!lib.is_null(), "the opacity kernel compiles");
        let f = send!(lib, c"newFunctionWithName:", nsstring(c"opacity_probe") => Id; -> Id);
        let mut error: Id = std::ptr::null_mut();
        let pipe = send!(rig.device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id);
        assert!(!pipe.is_null());
        for (label, per, all, mode) in [
            (
                "title flags [opaque, non-opaque]",
                Some(&[true, false][..]),
                true,
                0u32,
            ),
            ("all opaque (the default build)", None, true, 0),
            (
                "title flags, query forces non-opaque",
                Some(&[true, false][..]),
                true,
                1,
            ),
        ] {
            let structure = build(per, all);
            let mk = |bytes: u64| send!(rig.device, c"newBufferWithLength:options:", bytes => u64, 0u64 => u64; -> Id);
            let (on, ot, og) = (mk(n * 4), mk(n * 4), mk(n * 4));
            let cmdbuf = send!(rig.queue, c"commandBuffer"; -> Id);
            let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
            send!(enc, c"setComputePipelineState:", pipe => Id; -> ());
            send!(enc, c"setAccelerationStructure:atBufferIndex:", structure => Id, 0u64 => u64; -> ());
            send!(enc, c"useResource:usage:", structure => Id, 1u64 => u64; -> ());
            for (k, b) in [ob, on, ot, og].into_iter().enumerate() {
                send!(enc, c"setBuffer:offset:atIndex:", b => Id, 0u64 => u64, (k + 1) as u64 => u64; -> ());
            }
            send!(enc, c"setBytes:length:atIndex:", (&raw const mode).cast::<c_void>() => *const c_void, 4u64 => u64, 5u64 => u64; -> ());
            dispatch2d(enc, pipe, n, 1);
            send!(enc, c"endEncoding"; -> ());
            send!(cmdbuf, c"commit"; -> ());
            let mut pending = Pending {
                cmdbuf,
                holds: Vec::new(),
                finished: false,
            };
            pending.wait("opacity trace", BUDGET).expect("done");
            let rd_u = |b: Id| {
                std::slice::from_raw_parts(send!(b, c"contents"; -> *const u32), n as usize)
                    .to_vec()
            };
            let rd_f = |b: Id| {
                std::slice::from_raw_parts(send!(b, c"contents"; -> *const f32), n as usize)
                    .to_vec()
            };
            let (cn, ct, cg) = (rd_u(on), rd_f(ot), rd_u(og));
            eprintln!(
                "{label}: candidates {:?} first t {} first geometry {}",
                &cn[..4],
                ct[0],
                cg[0]
            );
            cases.push((cn, ct, cg));
        }
        // Title flags: the non-opaque layer is a candidate (1 per ray), the opaque floor is committed by Metal (t 10, geometry 0).
        assert!(cases[0].0.iter().all(|&c| c == 1));
        assert!(cases[0].1.iter().all(|&t| (t - 10.0).abs() < 1e-3));
        assert!(cases[0].2.iter().all(|&g| g == 0));
        // All opaque: nothing is a candidate; the nearest layer (y = 2, t 8) is committed (geometry 1).
        assert!(cases[1].0.iter().all(|&c| c == 0));
        assert!(cases[1].1.iter().all(|&t| (t - 8.0).abs() < 1e-3));
        assert!(cases[1].2.iter().all(|&g| g == 1));
        // The query forcing non-opaque overrides the structure: both layers are candidates, nothing is committed.
        assert!(cases[2].0.iter().all(|&c| c == 2));
        assert!(cases[2].1.iter().all(|&t| t < 0.0));
        objc_autoreleasePoolPop(pool);
    }
}
