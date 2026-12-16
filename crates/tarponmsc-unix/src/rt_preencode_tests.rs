//! Tests of the pre-encode transactions (`rt_call::PRE_BEGIN` .. `PRE_ABORT`, `rt_journal`) on a ray-tracing Metal
//! device (skipped without one unless `TARPON_TEST_NO_SKIP=1`): three frames of a real sequence (bottom level
//! build, bottom level refit, top level refit, with the exact BVH at the title's destinations) encoded in
//! place, adopted, and aborted then encoded in place leave identical exact bytes, identical hits of the final
//! top level, and identical unix state; and an aborted pre-encode never leaves ray tracing off. They share the
//! process-wide ray-tracing state (as the other unix-call tests do): run them one at a time
//! (`--test-threads=1`, one test name per run), after nothing else turned ray tracing off in the process.

use std::time::Duration;

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush};
use crate::rt_call::*;
use crate::rt_gather::*;
use crate::rt_gather_tests::{BUDGET, Mem, Rig, d3d12_instance, grid, index_bytes, rig, vertex_bytes};

const BLAS_VA: u64 = 0xd_9000_0000;
const TLAS_VA: u64 = 0xd_a000_0000;
const INST_VA: u64 = 0xd_b000_0000;
const XF_VA: u64 = 0xd_c000_0000;
const GEOMETRY_WORD: u32 = 3 << 8 | 1;

fn zeroed() -> RtParams {
    // SAFETY: plain numbers and null pointers.
    unsafe { std::mem::zeroed() }
}

/// Fresh title memory at fixed addresses (the state of the unix side is keyed by them, so every scenario that
/// uses them starts from what an earlier one left, as a game's next frame does).
struct Scene {
    v: Mem,
    blas: Mem,
    tlas: Mem,
    words: Vec<u64>,
    seg_count: u32,
    arena: Vec<u64>,
    job: RtJob,
    by_index: [RtJob; 4],
    fence: Id,
    verts: usize,
}

unsafe fn scene(rig: &Rig) -> Scene {
    // SAFETY: shared buffers filled from the given bytes; arrays outlive the scene.
    unsafe {
        let g = grid(6, 0.0);
        let v = Mem::new(rig, 0xd_7000_0000, &vertex_bytes(&g.vertices, 12));
        let i = Mem::new(rig, 0xd_8000_0000, &index_bytes(&g));
        let blas = Mem::new(rig, BLAS_VA, &vec![0u8; 1 << 20]);
        let tlas = Mem::new(rig, TLAS_VA, &vec![0u8; 1 << 16]);
        let id = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        // Two descriptions: the sequence's top level takes the first; a top level of two instances before each
        // sequence makes the first frame's top level a full build whatever an earlier sequence left (a refit
        // needs the same instance count).
        let mut descs = d3d12_instance(id, 7, 0xff, 100, 0, BLAS_VA).to_vec();
        descs.extend_from_slice(&d3d12_instance(id, 8, 0xff, 100, 0, BLAS_VA));
        let inst = Mem::new(rig, INST_VA, &descs);
        let mut xf = vec![0u8; 48];
        for (k, x) in [1.0f32, 0.0, 0.0, 100.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().enumerate() {
            xf[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        let xfm = Mem::new(rig, XF_VA, &xf);
        let mems = [&v, &i, &blas, &tlas, &inst, &xfm];
        let seg: Vec<(u64, u64, u64)> = mems.iter().map(|m| m.segment()).collect();
        let words: Vec<u64> = seg.iter().flat_map(|s| [s.0, s.1, s.2]).collect();
        let arena: Vec<u64> = mems.iter().map(|m| m.buf as u64).collect();
        let job = RtJob {
            transform_va: XF_VA,
            vertex_va: v.va,
            index_va: i.va,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count: g.vertices.len() as u32 / 3,
            index_format: 57,
            index_count: index_bytes(&g).len() as u32 / 2,
            pad: GEOMETRY_WORD,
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
        let fence = send!(rig.device, c"newFence"; -> Id);
        Scene {
            verts: g.vertices.len() / 3,
            v,
            blas,
            tlas,
            words,
            seg_count: seg.len() as u32,
            arena,
            job,
            by_index: [empty, empty, empty, job],
            fence,
        }
    }
}

impl Scene {
    fn base(&self, op: u32, cmdbuf: Id) -> RtParams {
        RtParams {
            op,
            cmdbuf: cmdbuf as u64,
            fence: self.fence as u64,
            segments: self.words.as_ptr(),
            segment_count: self.seg_count,
            arena: self.arena.as_ptr(),
            arena_count: self.arena.len() as u32,
            ..zeroed()
        }
    }

    /// One frame's piece into `cmdbuf`: the bottom level (a build or a refit) with its exact BVH, its leaf
    /// directory after a build, the top level (a build or a refit) with its exact BVH, the instance words.
    /// The bottom level's structure and the top level's.
    unsafe fn piece(&self, update: bool, cmdbuf: Id) -> (u64, u64) {
        // SAFETY: the arrays outlive each call; `cmdbuf` is open with no encoder.
        unsafe {
            let mut e = self.base(ENCODE, cmdbuf);
            e.flags = 1 | EXACT | if update { 2 } else { 0 };
            e.size = 1 << 20;
            e.dest = BLAS_VA;
            e.jobs = &self.job;
            e.job_count = 1;
            run(&mut e).expect("bottom level");
            assert_eq!((e.off, e.structure != 0), (0, true));
            if !update {
                let mut l = self.base(ENCODE_LEAF, cmdbuf);
                l.dest = BLAS_VA;
                l.jobs = self.by_index.as_ptr();
                l.job_count = 4;
                run(&mut l).expect("leaf");
                assert_eq!(l.off, 0);
            }
            let mut t = self.base(ENCODE_TOP, cmdbuf);
            t.flags = EXACT;
            t.size = 1 << 16;
            t.dest = TLAS_VA;
            t.source = INST_VA;
            t.job_count = 1;
            run(&mut t).expect("top");
            assert_eq!((t.off, t.structure != 0), (0, true));
            let mut n = self.base(ENCODE_INSTANCES, cmdbuf);
            n.pad2 = 4;
            n.dest = TLAS_VA;
            n.source = INST_VA;
            n.job_count = 1;
            run(&mut n).expect("instances");
            assert_eq!(n.off, 0);
            (e.structure, t.structure)
        }
    }

    /// A top level of two instances (a full build whatever the unix side kept before).
    unsafe fn reset_top(&self, cmdbuf: Id) {
        // SAFETY: as `piece`.
        unsafe {
            let mut t = self.base(ENCODE_TOP, cmdbuf);
            t.flags = EXACT;
            t.size = 1 << 16;
            t.dest = TLAS_VA;
            t.source = INST_VA;
            t.job_count = 2;
            run(&mut t).expect("top of two");
            assert_eq!((t.off, t.structure != 0), (0, true));
        }
    }

    unsafe fn commit(&self, cmdbuf: Id) {
        // SAFETY: a command buffer of ours with its work encoded.
        unsafe {
            send!(cmdbuf, c"commit"; -> ());
            send!(cmdbuf, c"waitUntilCompleted"; -> ());
            assert_eq!(send!(cmdbuf, c"status"; -> u64), 4);
        }
    }

    /// Every vertex moves up by 5 (what the next frame's refit reads).
    unsafe fn move_vertices(&self) {
        // SAFETY: the vertex buffer is shared memory of `verts` float3s.
        unsafe {
            let p = send!(self.v.buf, c"contents"; -> *mut f32);
            for k in 0..self.verts {
                *p.add(k * 3 + 1) += 5.0;
            }
        }
    }
}

unsafe fn pre_op(op: u32, cmdbuf: Id) -> RtParams {
    let mut p = RtParams { op, cmdbuf: cmdbuf as u64, ..zeroed() };
    // SAFETY: no arrays.
    unsafe { run(&mut p).unwrap_or_else(|e| panic!("pre-encode op {op}: {e}")) };
    p
}

#[derive(Clone, Copy, Debug)]
enum Frame {
    /// Encoded in place into its own command buffer, committed.
    InPlace,
    /// Pre-encoded (outstanding), adopted and committed at its turn.
    Adopted,
    /// Pre-encoded, aborted with everything newer, then encoded in place.
    Aborted,
}

struct Outcome {
    blas: Vec<u8>,
    tlas: Vec<u8>,
    hits: Vec<(f32, u32)>,
    counts: DebugCounts,
}

/// Frames 1 (a build) is always in place; frames 2 and 3 (refits) as `modes` say. Frames 2 and 3 are
/// pre-encoded together (both outstanding) before either is taken, as the pool does.
unsafe fn sequence(rig: &Rig, modes: [Frame; 2]) -> Outcome {
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut init = RtParams { op: INIT, device: rig.device as u64, ..zeroed() };
        run(&mut init).expect("init");
        let sc = scene(rig);
        let made = std::cell::RefCell::new(Vec::<Id>::new());
        let cb = || {
            let c = send!(rig.queue, c"commandBuffer"; -> Id);
            made.borrow_mut().push(c);
            c
        };
        // Frame 1 (after a top level that makes its own a full build).
        let c0 = cb();
        sc.reset_top(c0);
        sc.commit(c0);
        let c1 = cb();
        sc.piece(false, c1);
        sc.commit(c1);
        // Frames 2 and 3: the early ones first, in launch order.
        let early: Vec<Option<Id>> = modes
            .iter()
            .map(|m| match m {
                Frame::InPlace => None,
                Frame::Adopted | Frame::Aborted => {
                    // As the pool thread does: its own autorelease pool around the encode, the command buffer
                    // retained (released by whoever adopts or drops it), so the pool's encoders are gone when the
                    // piece is over.
                    let pool2 = objc_autoreleasePoolPush();
                    let c = cb();
                    send!(c, c"retain"; -> Id);
                    pre_op(PRE_BEGIN, c);
                    sc.piece(true, c);
                    let end = pre_op(PRE_END, c);
                    objc_autoreleasePoolPop(pool2);
                    assert_eq!(end.pad, 0, "the piece closed its groups");
                    Some(c)
                }
            })
            .collect();
        // Aborts are newest first and all of the early ones at or after the first aborted one go with it
        // (what the encode path does for an in-place piece: abort everything outstanding).
        let first_abort = modes.iter().position(|m| matches!(m, Frame::Aborted));
        let mut outstanding: Vec<Option<Id>> = early.clone();
        if let Some(fa) = first_abort {
            for k in (fa..2).rev() {
                if let Some(c) = outstanding[k].take() {
                    pre_op(PRE_ABORT, c);
                }
            }
        }
        let (mut blas_s, mut top_s) = (0, 0);
        for k in 0..2 {
            sc.move_vertices();
            let c = match outstanding[k] {
                Some(c) => {
                    pre_op(PRE_ADOPT, c);
                    c
                }
                None => {
                    let c = cb();
                    let (b, t) = sc.piece(true, c);
                    let _ = (b, t);
                    c
                }
            };
            sc.commit(c);
        }
        // The final structures, from a refit of frame 3's state: trace them.
        let mut s = RtParams { op: STATUS, ..zeroed() };
        run(&mut s).expect("status");
        assert_eq!(s.off, 0, "ray tracing stays on");
        // One more refit in place gives the structures to trace (and proves the state a refit starts from).
        sc.move_vertices();
        let c = cb();
        let (b, t) = sc.piece(true, c);
        blas_s = blas_s.max(b);
        top_s = top_s.max(t);
        sc.commit(c);
        let rays: Vec<crate::rt::Ray> = (0..1024u32)
            .map(|i| ([100.0 + (i % 32) as f32 * 0.19, 40.0, (i / 32) as f32 * 0.19], [0.0, -1.0, 0.0]))
            .collect();
        let hits = trace_top(rig.device, rig.queue, top_s as Id, &[blas_s as Id], &rays, false, BUDGET)
            .expect("trace");
        std::thread::sleep(Duration::from_millis(50));
        let mut s = RtParams { op: STATUS, ..zeroed() };
        run(&mut s).expect("status");
        // Every command buffer of the sequence (adopted, aborted or in place) is balanced: nothing of the unix
        // side holds one any more (what is left is the autorelease pool's own reference). An abort or an adopt
        // that keeps a retain, or a flight left behind, shows here (and would hold a queue slot for good).
        // (Metal drops its own references shortly after a completion: given up to a second.)
        let counts = || -> Vec<u64> { made.borrow().iter().map(|&c| send!(c, c"retainCount"; -> u64)).collect() };
        let mut rcs = counts();
        for _ in 0..50 {
            if rcs.iter().all(|&r| r == 1) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
            let mut s = RtParams { op: STATUS, ..zeroed() };
            run(&mut s).expect("status");
            rcs = counts();
        }
        eprintln!("retain counts of {modes:?}: {rcs:?}, state {:?}", debug_counts());
        assert!(rcs.iter().all(|&r| r == 1), "command buffers keep references: {rcs:?} of {modes:?}");
        let bytes = |m: &Mem, n: usize| std::slice::from_raw_parts(send!(m.buf, c"contents"; -> *const u8), n).to_vec();
        let out = Outcome {
            blas: bytes(&sc.blas, 1 << 20),
            tlas: bytes(&sc.tlas, 1 << 16),
            hits,
            counts: debug_counts().expect("state"),
        };
        objc_autoreleasePoolPop(pool);
        out
    }
}

/// The bytes the title's code reads: everything before the first box node (header, leaves).
fn readable(bytes: &[u8]) -> &[u8] {
    let first_box = u32::from_le_bytes(bytes[40..44].try_into().unwrap()) as usize;
    assert!(first_box > 64 && first_box < bytes.len(), "first box offset {first_box}");
    &bytes[..first_box]
}

fn same(a: &Outcome, b: &Outcome, what: &str) {
    let (ra, rb) = (readable(&a.blas), readable(&b.blas));
    let diff = (0..ra.len().min(rb.len())).filter(|&i| ra[i] != rb[i] && !(48..52).contains(&i)).count();
    assert_eq!((ra.len(), diff), (rb.len(), 0), "{what}: the bottom level's header and leaves differ in {diff} places");
    assert_eq!(&a.blas[40..48], &b.blas[40..48], "{what}");
    assert_eq!(a.tlas[..64 + 128], b.tlas[..64 + 128], "{what}: the top level's header and instance node");
    assert_eq!(a.hits, b.hits, "{what}: the final top level answers differently");
    assert_eq!(a.counts, b.counts, "{what}: the unix state differs");
    let boxes = a.blas.iter().zip(&b.blas).filter(|(x, y)| x != y).count();
    eprintln!("{what}: equal; bytes of the whole bottom level that differ (box nodes): {boxes}");
}

#[test]
fn an_aborted_and_re_encoded_sequence_leaves_the_same_exact_bytes_and_state_as_encoding_in_place() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plain = sequence(&rig, [Frame::InPlace, Frame::InPlace]);
        // Control: the same sequence again is equal to itself (the comparison means something).
        let again = sequence(&rig, [Frame::InPlace, Frame::InPlace]);
        same(&plain, &again, "plain against plain");
        // Both outstanding, both aborted (newest first), then in place.
        let aborted = sequence(&rig, [Frame::Aborted, Frame::Aborted]);
        same(&plain, &aborted, "two outstanding, both aborted");
        // The first adopted, the second aborted.
        let mixed = sequence(&rig, [Frame::Adopted, Frame::Aborted]);
        same(&plain, &mixed, "first adopted, second aborted");
        // Both adopted: the pre-encode that stands is the plain encode.
        let adopted = sequence(&rig, [Frame::Adopted, Frame::Adopted]);
        same(&plain, &adopted, "both adopted");
        // The first aborted takes the second (newer) with it.
        let first = sequence(&rig, [Frame::Aborted, Frame::Adopted]);
        same(&plain, &first, "first aborted takes the newer one with it");
    }
}

#[test]
fn an_aborted_pre_encode_never_leaves_ray_tracing_off() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut init = RtParams { op: INIT, device: rig.device as u64, ..zeroed() };
        run(&mut init).expect("init");
        let sc = scene(&rig);
        let c1 = send!(rig.queue, c"commandBuffer"; -> Id);
        sc.piece(false, c1);
        sc.commit(c1);
        let status = || {
            let mut s = RtParams { op: STATUS, ..zeroed() };
            run(&mut s).expect("status");
            s.off
        };
        assert_eq!(status(), 0);
        let before = debug_counts().expect("state");
        assert_eq!((before.flying, before.exact_flights, before.txs), (0, 0, 0), "{before:?}");
        // A pre-encode that sits uncommitted for longer than the flight limit (5 s) is not "an encoded Metal
        // build that did not run".
        let c2 = send!(rig.queue, c"commandBuffer"; -> Id);
        pre_op(PRE_BEGIN, c2);
        sc.piece(true, c2);
        pre_op(PRE_END, c2);
        let held = debug_counts().expect("state");
        assert!(held.flying > 0 && held.exact_flights > 0 && held.txs == 1, "{held:?}");
        std::thread::sleep(Duration::from_secs(6));
        assert_eq!(status(), 0, "an unadopted pre-encode never times out");
        pre_op(PRE_ABORT, c2);
        let gone = debug_counts().expect("state");
        assert_eq!(
            (gone.flying, gone.exact_flights, gone.txs, gone.kept, gone.kept_bytes, gone.exact_kept),
            (0, 0, 0, before.kept, before.kept_bytes, before.exact_kept),
            "an abort removes every flight and restores the kept state: {gone:?}"
        );
        std::thread::sleep(Duration::from_secs(6));
        assert_eq!(status(), 0, "an aborted pre-encode is never counted late");
        // The piece in place now, committed: the run goes on.
        sc.move_vertices();
        let c3 = send!(rig.queue, c"commandBuffer"; -> Id);
        sc.piece(true, c3);
        sc.commit(c3);
        assert_eq!(status(), 0);
        // An adopted pre-encode starts its timer at the adoption: left uncommitted for 6 s after it, ray tracing
        // is off (what a build that never ran is).
        let c4 = send!(rig.queue, c"commandBuffer"; -> Id);
        pre_op(PRE_BEGIN, c4);
        sc.piece(true, c4);
        pre_op(PRE_END, c4);
        std::thread::sleep(Duration::from_secs(6));
        assert_eq!(status(), 0, "still not adopted");
        pre_op(PRE_ADOPT, c4);
        assert_eq!(status(), 0, "the timer starts at the adoption");
        sc.commit(c4);
        assert_eq!(status(), 0);
        // The ordering rules: only the oldest is adopted, only the newest aborted.
        let (c5, c6) = (send!(rig.queue, c"commandBuffer"; -> Id), send!(rig.queue, c"commandBuffer"; -> Id));
        for c in [c5, c6] {
            pre_op(PRE_BEGIN, c);
            sc.piece(true, c);
            pre_op(PRE_END, c);
        }
        let mut bad = RtParams { op: PRE_ADOPT, cmdbuf: c6 as u64, ..zeroed() };
        assert!(run(&mut bad).is_err(), "not the oldest");
        let mut bad = RtParams { op: PRE_ABORT, cmdbuf: c5 as u64, ..zeroed() };
        assert!(run(&mut bad).is_err(), "not the newest");
        pre_op(PRE_ABORT, c6);
        pre_op(PRE_ABORT, c5);
        assert_eq!(status(), 0);
        let end = debug_counts().expect("state");
        assert_eq!((end.flying, end.exact_flights, end.txs, end.off), (0, 0, 0, false), "{end:?}");
        objc_autoreleasePoolPop(pool);
    }
}

/// A pre-encode begin before ray tracing is initialised is an error that changes nothing (the recorder answers
/// "not ready" and encodes in place); initialising afterwards works and the begin then succeeds. Run alone: the
/// RT state is process-wide.
#[test]
fn a_begin_before_the_init_is_an_error_that_changes_nothing() {
    // SAFETY: plain requests without arrays.
    unsafe {
        if debug_counts().is_some() {
            eprintln!("ray tracing is initialised by an earlier test of this process: skipped");
            return;
        }
        let mut b = RtParams { op: PRE_BEGIN, cmdbuf: 1, ..zeroed() };
        assert!(run(&mut b).is_err(), "no state yet");
        assert!(debug_counts().is_none(), "the failed begin created no state");
    }
}
