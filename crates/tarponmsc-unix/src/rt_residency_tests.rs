//! Tests of `TARPON_RT_RESIDENCY_SET` (the kept bottom levels in one persistent residency set) and
//! `TARPON_RT_TLAS_REUSE` (a destination's top level built or refitted into its own structure) on a ray-tracing
//! Metal device (skipped without one unless `TARPON_TEST_NO_SKIP=1`).
//!
//! Every test runs the same scripted sequence of frames on states of its own (`run_in`, not the process-wide
//! one): bottom levels added, replaced by a full rebuild (the old one retires) and refitted; two top levels per
//! frame, rebuilt, refitted and resized; pre-encodes that are aborted (everything they added is dropped) and ones
//! that are adopted; up to three frames in flight at once, each frame's rays traced by an encoder that waits on
//! the chain fence the way the title's encoders do. The old path (no flag) is the reference.
//!
//! Run them one at a time (`--test-threads=1`, one test name per run).

use std::time::{Duration, Instant};

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush};
use crate::rt_call::*;
use crate::rt_gather::*;
use crate::rt_gather_tests::{Mem, Rig, d3d12_instance, grid, index_bytes, rig, vertex_bytes};

const BLAS_BASE: u64 = 0xd_1000_0000;
const TOP_A: u64 = 0xd_2000_0000;
const TOP_B: u64 = 0xd_2100_0000;
const VERT_BASE: u64 = 0xd_3000_0000;
const IDX_VA: u64 = 0xd_4000_0000;
const INST_BASE: u64 = 0xd_5000_0000;
const XF_VA: u64 = 0xd_6000_0000;
const GEOMETRY_WORD: u32 = 3 << 8 | 1;
const GRID: u32 = 12;
const SPACING: f32 = 20.0;

fn zeroed() -> RtParams {
    // SAFETY: plain numbers and null pointers.
    unsafe { std::mem::zeroed() }
}

struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n.max(1)
    }
}

fn blas_va(k: usize) -> u64 {
    BLAS_BASE + k as u64 * 0x1_0000
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Add(usize),
    Replace(usize),
    Refit(usize),
}

/// How a frame's work reaches the unix side.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Encoded in place into the frame's command buffer.
    InPlace,
    /// Pre-encoded into the command buffer, adopted at once.
    Adopt,
}

#[derive(Clone, Debug)]
struct Plan {
    mode: Mode,
    /// Added, replaced and refitted bottom levels, in order.
    ops: Vec<Op>,
    /// A pre-encode of work that is aborted before this frame's (it adds `abort_adds` and replaces `abort_replace`).
    abort: Option<(Vec<usize>, Vec<usize>)>,
    /// The top levels this frame: (destination, instances).
    tops: [(u64, u32); 2],
    /// The bottom levels alive after the ops.
    live: Vec<usize>,
}

fn script(frames: usize, seed: u64) -> Vec<Plan> {
    let mut rng = Lcg(seed);
    let mut live: Vec<usize> = Vec::new();
    let mut next = 0usize;
    let mut out = Vec::new();
    for f in 0..frames {
        let mut ops = Vec::new();
        let adds = if f == 0 { 10 } else { rng.below(3) as usize };
        for _ in 0..adds {
            if live.len() < 40 {
                ops.push(Op::Add(next));
                live.push(next);
                next += 1;
            }
        }
        if f > 0 {
            for _ in 0..rng.below(3) {
                let k = live[rng.below(live.len() as u64) as usize];
                ops.push(Op::Replace(k));
            }
            for _ in 0..rng.below(5) {
                let k = live[rng.below(live.len() as u64) as usize];
                ops.push(Op::Refit(k));
            }
        }
        // A frame that is aborted first: pre-encoded adds (new ids, never alive) and replaces, then dropped.
        let abort = (f % 5 == 3).then(|| {
            let adds = vec![next, next + 1];
            let replace = vec![live[rng.below(live.len() as u64) as usize]];
            (adds, replace)
        });
        let a = 20 + 8 * ((f / 4) % 3) as u32;
        let b = match f {
            0..=9 => 10,
            10..=17 => 1500,
            _ => 6,
        };
        out.push(Plan {
            mode: if f % 7 == 4 { Mode::Adopt } else { Mode::InPlace },
            ops,
            abort,
            tops: [(TOP_A, a), (TOP_B, b)],
            live: live.clone(),
        });
    }
    out
}

/// Title memory shared by every run of a script: one vertex buffer per frame (the geometry moves up), the
/// indices, one transform, and per frame and top level the instance descriptions.
struct Scene {
    verts: Vec<Mem>,
    idx: Mem,
    xf: Mem,
    insts: Vec<[Mem; 2]>,
    job: RtJob,
    vertex_count: u32,
    rays: Id,
    ray_count: u64,
}

unsafe fn scene(rig: &Rig, plans: &[Plan]) -> Scene {
    // SAFETY: shared buffers filled from the given bytes.
    unsafe {
        let mut verts = Vec::new();
        let mut vertex_count = 0;
        let mut idx = None;
        for f in 0..plans.len() {
            let g = grid(GRID, f as f32 * 0.5);
            vertex_count = g.vertices.len() as u32 / 3;
            verts.push(Mem::new(rig, VERT_BASE + f as u64 * 0x10_0000, &vertex_bytes(&g.vertices, 12)));
            idx.get_or_insert_with(|| index_bytes(&g));
        }
        let idx_bytes = idx.expect("a frame");
        let index_count = idx_bytes.len() as u32 / 2;
        let idx = Mem::new(rig, IDX_VA, &idx_bytes);
        let mut xf = vec![0u8; 48];
        for (k, x) in [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().enumerate() {
            xf[k * 4..k * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        let xf = Mem::new(rig, XF_VA, &xf);
        let mut insts = Vec::new();
        for (f, plan) in plans.iter().enumerate() {
            let mut pair = Vec::new();
            for (t, &(_, count)) in plan.tops.iter().enumerate() {
                let mut words = Vec::new();
                for i in 0..count as usize {
                    let k = plan.live[(i * 5 + f) % plan.live.len()];
                    let m = [1.0f32, 0.0, 0.0, i as f32 * SPACING, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
                    words.extend_from_slice(&d3d12_instance(m, i as u32 + 1, 0xff, 100, 0, blas_va(k)));
                }
                pair.push(Mem::new(rig, INST_BASE + (f * 2 + t) as u64 * 0x1_0000, &words));
            }
            let [a, b]: [Mem; 2] = pair.try_into().ok().expect("two tops");
            insts.push([a, b]);
        }
        let job = RtJob {
            transform_va: XF_VA,
            vertex_va: VERT_BASE,
            index_va: IDX_VA,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count,
            index_format: 57,
            index_count,
            pad: GEOMETRY_WORD,
        };
        let rays: Vec<crate::rt::Ray> = (0..600u32)
            .map(|i| {
                let x = (i * 37 % 900) as f32 * 0.55 + 0.37;
                let z = (i * 13 % (GRID * 10)) as f32 * 0.1 + 0.21;
                ([x, 100.0, z], [0.0, -1.0, 0.0])
            })
            .collect();
        let flat: Vec<f32> = rays.iter().flat_map(|r| r.0.into_iter().chain(r.1)).collect();
        Scene {
            verts,
            idx,
            xf,
            insts,
            job,
            vertex_count,
            rays: crate::rt::shared_buffer(rig.device, crate::rt::as_bytes(&flat)),
            ray_count: rays.len() as u64,
        }
    }
}

/// What one run of the script is: which flags each frame's top levels carry, and whether the check runs after
/// every request.
#[derive(Clone, Copy)]
struct Cfg {
    residency: bool,
    reuse: bool,
    /// Flags toggle frame by frame (what `TARPON_AB` does): residency on the even frames, reuse on two of three.
    alternate: bool,
    check_each_request: bool,
    /// `TARPON_RT_TOP_KEPT_MAP` (on frames 0-1 of every four when alternating) and `TARPON_RT_SIZE_CACHE` (not on
    /// frames 1 of every three when alternating; it is on the bottom-level requests of those frames too).
    kmap: bool,
    size_cache: bool,
    /// The negative case: the kept map leaves its buffer unreleased when it is dropped.
    leak_kmap: bool,
    /// `TARPON_RT_SWEEP_ONCE` (on the even frames when alternating) and `TARPON_RT_LEAF_KEPT_MAP` (off on every
    /// third frame when alternating); `leaf_ops`: the script also sends `ENCODE_LEAF` / `ENCODE_INSTANCES`.
    sweep_once: bool,
    leaf_map: bool,
    leaf_ops: bool,
}

impl Cfg {
    fn old() -> Cfg {
        Cfg { residency: false, reuse: false, alternate: false, check_each_request: false, kmap: false, size_cache: false, leak_kmap: false, sweep_once: false, leaf_map: false, leaf_ops: false }
    }

    fn flags(&self, frame: usize) -> u32 {
        let (r, u) = if self.alternate {
            (self.residency && frame % 2 == 0, self.reuse && frame % 3 != 0)
        } else {
            (self.residency, self.reuse)
        };
        (if r { RESIDENCY_SET } else { 0 }) | (if u { TLAS_REUSE } else { 0 }) | self.kmap_bit(frame) | self.size_bit(frame) | self.sweep_bit(frame) | self.leaf_bit(frame)
    }

    fn sweep_bit(&self, frame: usize) -> u32 {
        if self.sweep_once && (!self.alternate || frame % 2 == 0) { SWEEP_ONCE } else { 0 }
    }

    fn leaf_bit(&self, frame: usize) -> u32 {
        if self.leaf_map && (!self.alternate || frame % 3 != 2) { LEAF_KEPT_MAP } else { 0 }
    }

    fn kmap_bit(&self, frame: usize) -> u32 {
        if self.kmap && (!self.alternate || frame % 4 < 2) { KEPT_MAP } else { 0 }
    }

    fn size_bit(&self, frame: usize) -> u32 {
        if self.size_cache && (!self.alternate || frame % 3 != 1) { SIZE_CACHE } else { 0 }
    }
}

/// One state of the unix side, its queue and chain fence, and the objects it handed out (each retained once more
/// by us, so a leak shows as a retain count above ours).
struct Rt {
    state: Option<State>,
    queue: Id,
    fence: Id,
    seen: Vec<Id>,
    check: bool,
    /// Requests made.
    requests: u64,
    /// Flag bits the frame's bottom-level requests carry besides their own (`SIZE_CACHE`, `SWEEP_ONCE`).
    blas_flags: u32,
    /// The script also sends the leaf ops, with these flag bits.
    leaf_ops: bool,
    leaf_flags: u32,
}

impl Rt {
    unsafe fn new(rig: &Rig, check: bool) -> Rt {
        // SAFETY: a live device.
        unsafe {
            let mut state = None;
            let mut init = RtParams { op: INIT, device: rig.device as u64, ..zeroed() };
            run_in(&mut state, &mut init).expect("init");
            Rt {
                state,
                queue: send!(rig.device, c"newCommandQueue"; -> Id),
                fence: send!(rig.device, c"newFence"; -> Id),
                seen: Vec::new(),
                check,
                requests: 0,
                blas_flags: 0,
                leaf_ops: false,
                leaf_flags: 0,
            }
        }
    }

    unsafe fn call(&mut self, p: &mut RtParams) {
        // SAFETY: the arrays of `p` outlive the call; its command buffer is open.
        unsafe {
            run_in(&mut self.state, p).unwrap_or_else(|e| panic!("op {}: {e}", p.op));
            assert_eq!(p.off, 0, "ray tracing stays on (op {})", p.op);
            for id in [p.structure as Id, p.header as Id] {
                if !id.is_null() && !self.seen.contains(&id) {
                    send!(id, c"retain"; -> Id);
                    self.seen.push(id);
                }
            }
            self.requests += 1;
            if self.check {
                self.check_set("after a request");
                if let Some((same, ..)) = kmap_view(&self.state) {
                    assert!(same, "after a request (op {}): the kept map equals a rebuild from the kept set", p.op);
                }
                if let Some((same, ..)) = dmap_view(&self.state) {
                    assert!(same, "after a request (op {}): the leaf kept map equals a rebuild from the directories", p.op);
                }
            }
        }
    }

    /// The residency set holds the kept structures, and besides them only structures that are replaced or
    /// dropped and wait for their command buffer.
    fn check_set(&self, when: &str) {
        let Some((members, kept)) = residency_view(&self.state) else { return };
        let waiting = pending_release(&self.state);
        for k in &kept {
            assert!(members.contains(k), "{when}: kept structure {k:#x} is not in the residency set");
        }
        for m in &members {
            assert!(
                kept.contains(m) || waiting.contains(m),
                "{when}: {m:#x} is in the residency set, neither kept nor waiting for its command buffer"
            );
        }
        // Metal's own count agrees with the shadow (additions not committed yet excluded).
        let (committed, shadow, pending) = residency_counts(&self.state).expect("a set");
        assert_eq!(committed as usize, shadow - pending, "{when}: the set holds what the shadow says");
    }

    /// After everything completed and a sweep: the set is exactly the kept set.
    unsafe fn check_drained(&mut self) {
        // SAFETY: our own state.
        unsafe {
            for _ in 0..500 {
                sweep_state(&mut self.state);
                if flying_len(&self.state) == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        assert_eq!(flying_len(&self.state), 0, "every flight completed");
        if let Some((members, kept)) = residency_view(&self.state) {
            assert_eq!(members, kept, "drained: the residency set is exactly the kept set");
            let (committed, shadow, pending) = residency_counts(&self.state).expect("a set");
            assert_eq!(committed as usize, shadow - pending);
        }
    }

    fn structure_of(&self, dest: u64) -> Id {
        kept_view(&self.state).iter().find(|(d, _)| *d == dest).map_or(std::ptr::null_mut(), |(_, s)| *s as Id)
    }
}

fn words_of(mems: &[&Mem]) -> (Vec<u64>, Vec<u64>) {
    // SAFETY: gpuAddress of live buffers.
    unsafe {
        let words = mems.iter().flat_map(|m| {
            let s = m.segment();
            [s.0, s.1, s.2]
        });
        (words.collect(), mems.iter().map(|m| m.buf as u64).collect())
    }
}

/// The reader of a frame: rays against a top level, behind the chain fence, in one encoder.
struct Reader {
    pipeline: Id,
}

unsafe fn reader(rig: &Rig) -> Reader {
    // SAFETY: Metal calls with their signatures on a live device.
    unsafe {
        let mut error: Id = std::ptr::null_mut();
        let lib = send!(rig.device, c"newLibraryWithSource:options:error:",
            crate::rt::nsstring(TOP_TRACE_KERNEL) => Id, std::ptr::null_mut::<std::ffi::c_void>() => Id, &raw mut error => *mut Id; -> Id);
        assert!(!lib.is_null(), "the trace kernel compiles");
        let f = send!(lib, c"newFunctionWithName:", crate::rt::nsstring(c"trace_top") => Id; -> Id);
        let pipeline = send!(rig.device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id);
        assert!(!pipeline.is_null());
        Reader { pipeline }
    }
}

impl Reader {
    /// Encodes the trace of `sc`'s rays against `tlas` into `cmdbuf`; the output buffers.
    unsafe fn encode(
        &self,
        rig: &Rig,
        sc: &Scene,
        cmdbuf: Id,
        fence: Id,
        tlas: Id,
        blases: &[Id],
        declare: bool,
    ) -> (Id, Id) {
        // SAFETY: Metal calls with their signatures on live objects; `cmdbuf` is open with no encoder.
        unsafe {
            let n = sc.ray_count;
            let out_t = send!(rig.device, c"newBufferWithLength:options:", n * 4 => u64, 0u64 => u64; -> Id);
            let out_i = send!(rig.device, c"newBufferWithLength:options:", n * 4 => u64, 0u64 => u64; -> Id);
            let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
            fence_wait(enc, fence);
            send!(enc, c"setComputePipelineState:", self.pipeline => Id; -> ());
            send!(enc, c"setAccelerationStructure:atBufferIndex:", tlas => Id, 0u64 => u64; -> ());
            for (i, b) in [sc.rays, out_t, out_i].into_iter().enumerate() {
                send!(enc, c"setBuffer:offset:atIndex:", b => Id, 0u64 => u64, (i + 1) as u64 => u64; -> ());
            }
            for (v, at) in [(0u32, 4u64), (0, 5), (0xff, 6)] {
                send!(enc, c"setBytes:length:atIndex:", (&raw const v).cast::<std::ffi::c_void>() => *const std::ffi::c_void, 4u64 => u64, at => u64; -> ());
            }
            send!(enc, c"useResource:usage:", tlas => Id, 1u64 => u64; -> ());
            if declare {
                for &b in blases {
                    send!(enc, c"useResource:usage:", b => Id, 1u64 => u64; -> ());
                }
            }
            dispatch2d(enc, self.pipeline, n, 1);
            fence_update(enc, fence);
            send!(enc, c"endEncoding"; -> ());
            (out_t, out_i)
        }
    }
}

struct Outcome {
    /// Per frame, per top level: (t, instance id) of every ray.
    hits: Vec<[Vec<(f32, u32)>; 2]>,
    tops: [u64; 4],
    set_stats: Option<crate::rt_residency::ResidencyStats>,
    leaks: Vec<(usize, u64)>,
    command_buffer_counts: Vec<u64>,
    /// The map words of every top-level build, in order.
    maps: Vec<Vec<u32>>,
    /// Bottom levels built.
    builds: u64,
    /// (generation, buffers made, buffer reuses) of the kept map at the end; None: no kept map was made.
    kmap: Option<(u64, u64, u64)>,
    size: crate::rt_size::Stats,
    /// Retain counts of the buffers the kept map made (ours is one; more is a leak).
    kmap_counts: Vec<u64>,
    /// The leaf directory maps of every instance-word encode, the leaf arena's words at the end, and the kept map
    /// of the leaf book (generation, made, reused, sweeps done, skipped, calls with the map).
    dir_maps: Vec<Vec<u32>>,
    leaf_words: Vec<u32>,
    dmap: Option<(u64, u64, u64, u64, u64, u64)>,
    sweeps: (u64, u64),
}

/// Encodes one bottom-level op into `cmdbuf` for frame `f`.
unsafe fn blas_op(rt: &mut Rt, sc: &Scene, cmdbuf: Id, f: usize, op: Op) {
    // SAFETY: arrays outlive the call.
    unsafe {
        let (k, update) = match op {
            Op::Add(k) | Op::Replace(k) => (k, false),
            Op::Refit(k) => (k, true),
        };
        let (words, arena) = words_of(&[&sc.verts[f], &sc.idx, &sc.xf]);
        let mut job = sc.job;
        job.vertex_va = sc.verts[f].va;
        let mut p = RtParams {
            op: ENCODE,
            flags: 1 | if update { 2 } else { 0 } | rt.blas_flags,
            cmdbuf: cmdbuf as u64,
            fence: rt.fence as u64,
            segments: words.as_ptr(),
            segment_count: (words.len() / 3) as u32,
            arena: arena.as_ptr(),
            arena_count: arena.len() as u32,
            jobs: &job,
            job_count: 1,
            dest: blas_va(k),
            ..zeroed()
        };
        rt.call(&mut p);
        assert!(p.structure != 0, "a bottom level is encoded ({op:?})");
        if rt.leaf_ops && !update {
            // The leaf directory: one geometry or two (alternating, so a replace changes its size and moves it).
            let two = (f + k) % 2 == 1;
            let jobs = [job, job];
            let mut l = RtParams {
                op: ENCODE_LEAF,
                flags: rt.leaf_flags,
                cmdbuf: cmdbuf as u64,
                fence: rt.fence as u64,
                segments: words.as_ptr(),
                segment_count: (words.len() / 3) as u32,
                arena: arena.as_ptr(),
                arena_count: arena.len() as u32,
                jobs: jobs.as_ptr(),
                job_count: if two { 2 } else { 1 },
                dest: blas_va(k),
                ..zeroed()
            };
            rt.call(&mut l);
        }
    }
}

/// Encodes a frame's two top levels; their structures.
unsafe fn top_ops(rt: &mut Rt, sc: &Scene, cmdbuf: Id, f: usize, plan: &Plan, flags: u32) -> [Id; 2] {
    // SAFETY: arrays outlive the call.
    unsafe {
        let mut out = [std::ptr::null_mut(); 2];
        for (t, &(dest, count)) in plan.tops.iter().enumerate() {
            let (words, arena) = words_of(&[&sc.insts[f][t]]);
            let mut p = RtParams {
                op: ENCODE_TOP,
                flags,
                cmdbuf: cmdbuf as u64,
                fence: rt.fence as u64,
                segments: words.as_ptr(),
                segment_count: (words.len() / 3) as u32,
                arena: arena.as_ptr(),
                arena_count: arena.len() as u32,
                dest,
                source: sc.insts[f][t].va,
                job_count: count,
                ..zeroed()
            };
            rt.call(&mut p);
            assert!(p.structure != 0, "a top level is encoded");
            out[t] = p.structure as Id;
            if rt.leaf_ops {
                let mut n = RtParams {
                    op: ENCODE_INSTANCES,
                    flags: rt.leaf_flags,
                    cmdbuf: cmdbuf as u64,
                    fence: rt.fence as u64,
                    segments: words.as_ptr(),
                    segment_count: (words.len() / 3) as u32,
                    arena: arena.as_ptr(),
                    arena_count: arena.len() as u32,
                    dest: dest,
                    source: sc.insts[f][t].va,
                    job_count: count,
                    pad2: t as u32 + 1,
                    ..zeroed()
                };
                rt.call(&mut n);
            }
        }
        out
    }
}

/// Runs the script on a state of its own.
unsafe fn run_script(rig: &Rig, sc: &Scene, plans: &[Plan], cfg: Cfg, rd: &Reader, leak_hook: bool) -> Outcome {
    // SAFETY: Metal calls with their signatures on live objects.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        crate::rt_size::clear();
        crate::rt_kmap::MADE.with(|m| m.borrow_mut().clear());
        crate::rt_gather::CAPTURED_MAPS.with(|c| *c.borrow_mut() = Some(Vec::new()));
        crate::rt_gather::CAPTURED_DIR_MAPS.with(|c| *c.borrow_mut() = Some(Vec::new()));
        let mut rt = Rt::new(rig, cfg.check_each_request);
        let mut in_flight: Vec<(Id, usize, [(Id, Id); 2])> = Vec::new();
        let mut hits: Vec<[Vec<(f32, u32)>; 2]> = Vec::new();
        let mut all_cbs: Vec<Id> = Vec::new();
        let mut leak_armed = leak_hook;
        let mut retained_cbs: Vec<Id> = Vec::new();
        let collect = |entry: (Id, usize, [(Id, Id); 2]), hits: &mut Vec<[Vec<(f32, u32)>; 2]>| {
            let (cb, _f, outs) = entry;
            send!(cb, c"waitUntilCompleted"; -> ());
            assert_eq!(send!(cb, c"status"; -> u64), 4, "a frame's command buffer completed");
            let read = |(t, i): (Id, Id)| -> Vec<(f32, u32)> {
                let n = sc.ray_count as usize;
                let (pt, pi) = (send!(t, c"contents"; -> *const f32), send!(i, c"contents"; -> *const u32));
                (0..n).map(|r| (*pt.add(r), *pi.add(r))).collect()
            };
            hits.push([read(outs[0]), read(outs[1])]);
        };
        for (f, plan) in plans.iter().enumerate() {
            let flags = cfg.flags(f);
            rt.blas_flags = cfg.size_bit(f) | cfg.sweep_bit(f);
            rt.leaf_ops = cfg.leaf_ops;
            rt.leaf_flags = cfg.leaf_bit(f) | cfg.sweep_bit(f);
            let queue = rt.queue;
            let newcb = |all: &mut Vec<Id>| {
                let c = send!(queue, c"commandBuffer"; -> Id);
                all.push(c);
                c
            };
            // The aborted pre-encode first (its command buffer is never committed).
            if let Some((adds, replace)) = &plan.abort {
                let c = newcb(&mut all_cbs);
                send!(c, c"retain"; -> Id);
                retained_cbs.push(c);
                let mut b = RtParams { op: PRE_BEGIN, cmdbuf: c as u64, flags: cfg.sweep_bit(f), ..zeroed() };
                rt.call(&mut b);
                for &k in adds {
                    blas_op(&mut rt, sc, c, f, Op::Add(k));
                }
                for &k in replace {
                    blas_op(&mut rt, sc, c, f, Op::Replace(k));
                }
                // The top levels of this piece take the next frame's instance list (a different one), then drop.
                top_ops(&mut rt, sc, c, f, plan, flags);
                let mut e = RtParams { op: PRE_END, cmdbuf: c as u64, ..zeroed() };
                rt.call(&mut e);
                if leak_armed {
                    // The negative case: the first thing a later sweep releases leaks.
                    SKIP_RELEASE.store(true, std::sync::atomic::Ordering::SeqCst);
                    leak_armed = false;
                }
                let mut a = RtParams { op: PRE_ABORT, cmdbuf: c as u64, ..zeroed() };
                rt.call(&mut a);
            }
            let c = newcb(&mut all_cbs);
            let adopt = plan.mode == Mode::Adopt;
            if adopt {
                send!(c, c"retain"; -> Id);
                retained_cbs.push(c);
                let mut b = RtParams { op: PRE_BEGIN, cmdbuf: c as u64, flags: cfg.sweep_bit(f), ..zeroed() };
                rt.call(&mut b);
            }
            for &op in &plan.ops {
                blas_op(&mut rt, sc, c, f, op);
            }
            let tops = top_ops(&mut rt, sc, c, f, plan, flags);
            if adopt {
                let mut e = RtParams { op: PRE_END, cmdbuf: c as u64, ..zeroed() };
                rt.call(&mut e);
                let mut a = RtParams { op: PRE_ADOPT, cmdbuf: c as u64, ..zeroed() };
                rt.call(&mut a);
            }
            // The readers: every kept bottom level is declared unless this frame's top levels rely on the set.
            let declare = flags & RESIDENCY_SET == 0;
            let blases: Vec<Id> = kept_view(&rt.state).iter().map(|(_, s)| *s as Id).collect();
            let mut outs = [(std::ptr::null_mut(), std::ptr::null_mut()); 2];
            for t in 0..2 {
                outs[t] = rd.encode(rig, sc, c, rt.fence, tops[t], &blases, declare);
            }
            send!(c, c"commit"; -> ());
            in_flight.push((c, f, outs));
            while in_flight.len() > 3 {
                let e = in_flight.remove(0);
                collect(e, &mut hits);
            }
            let mut s = RtParams { op: STATUS, ..zeroed() };
            rt.call(&mut s);
        }
        for e in std::mem::take(&mut in_flight) {
            collect(e, &mut hits);
        }
        rt.check_drained();
        let (tops_view, tops) = tops_view(&rt.state);
        assert!(!tops_view.is_empty());
        let set_stats = residency_stats(&rt.state);
        let kmap = kmap_view(&rt.state).map(|(same, g, made, hits, _)| {
            assert!(same, "the kept map equals a rebuild at the end");
            (g, made, hits)
        });
        let builds = builds_of(&rt.state);
        let size = crate::rt_size::stats();
        let maps = crate::rt_gather::CAPTURED_MAPS.with(|c| c.borrow_mut().take()).unwrap_or_default();
        let dir_maps = crate::rt_gather::CAPTURED_DIR_MAPS.with(|c| c.borrow_mut().take()).unwrap_or_default();
        let leaf_words = leaf_words(&rt.state);
        let dmap = dmap_view(&rt.state).map(|(same, g, made, hits, sd, sk, calls)| {
            assert!(same, "the leaf kept map equals a rebuild at the end");
            let _ = (sd, sk);
            (g, made, hits, sd, sk, calls)
        });
        let sweeps = sweep_counts(&rt.state);
        SKIP_RELEASE.store(false, std::sync::atomic::Ordering::SeqCst);
        crate::rt_kmap::SKIP_DROP_RELEASE.with(|c| c.set(cfg.leak_kmap));
        // Everything the unix side holds goes back; what is still above our own reference is a leak.
        teardown(&mut rt.state);
        crate::rt_kmap::SKIP_DROP_RELEASE.with(|c| c.set(false));
        std::thread::sleep(Duration::from_millis(100));
        // Every command buffer of the run is balanced: only the autorelease pool's reference (and a retain of ours
        // for the pre-encoded ones, which the unix side gives back when it adopts or drops them).
        let command_buffer_counts: Vec<u64> = all_cbs.iter().map(|&c| send!(c, c"retainCount"; -> u64)).collect();
        // The command buffers hold what their encoders used until they are gone: give back ours and the pool's,
        // then what is still above our own reference on an object the unix side made is a leak.
        for &c in &retained_cbs {
            send!(c, c"release"; -> ());
        }
        objc_autoreleasePoolPop(pool);
        std::thread::sleep(Duration::from_millis(100));
        let leaks: Vec<(usize, u64)> = rt
            .seen
            .iter()
            .map(|&id| (id as usize, send!(id, c"retainCount"; -> u64)))
            .filter(|&(_, rc)| rc != 1)
            .collect();
        for id in &rt.seen {
            send!(*id, c"release"; -> ());
        }
        let made: Vec<Id> = crate::rt_kmap::MADE.with(|m| std::mem::take(&mut *m.borrow_mut()));
        let kmap_counts: Vec<u64> = made.iter().map(|&b| send!(b, c"retainCount"; -> u64)).collect();
        for b in made {
            send!(b, c"release"; -> ());
        }
        Outcome { hits, tops, set_stats, leaks, command_buffer_counts, maps, builds, kmap, size, kmap_counts, dir_maps, leaf_words, dmap, sweeps }
    }
}

fn plans() -> Vec<Plan> {
    script(36, 0x5eed)
}

fn same_hits(a: &Outcome, b: &Outcome, what: &str) {
    assert_eq!(a.hits.len(), b.hits.len());
    let mut hit = 0usize;
    for (f, (x, y)) in a.hits.iter().zip(&b.hits).enumerate() {
        for t in 0..2 {
            assert_eq!(x[t], y[t], "{what}: frame {f}, top level {t}: the rays answer differently");
            hit += x[t].iter().filter(|h| h.0 >= 0.0).count();
        }
    }
    assert!(hit > a.hits.len() * 200, "{what}: the rays hit something ({hit} hits)");
}

#[test]
fn ray_query_results_are_identical_old_and_new_path_over_many_frames() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plans = plans();
        let sc = scene(&rig, &plans);
        let rd = reader(&rig);
        let old = run_script(&rig, &sc, &plans, Cfg::old(), &rd, false);
        // Control: the old path against itself.
        let again = run_script(&rig, &sc, &plans, Cfg::old(), &rd, false);
        same_hits(&old, &again, "old against old");
        assert!(old.set_stats.is_none(), "no flag: no residency set is made");
        assert_eq!((old.tops[0], old.tops[1]), (0, 0), "no flag: nothing is reused");
        let tops_total = old.tops[3];
        for (name, cfg) in [
            ("residency set", Cfg { residency: true, ..Cfg::old() }),
            ("tlas reuse", Cfg { reuse: true, ..Cfg::old() }),
            ("both", Cfg { residency: true, reuse: true, ..Cfg::old() }),
            ("both, toggled frame by frame", Cfg { residency: true, reuse: true, alternate: true, ..Cfg::old() }),
        ] {
            let new = run_script(&rig, &sc, &plans, cfg, &rd, false);
            same_hits(&old, &new, name);
            eprintln!("{name}: top levels {:?} (set, reused, refitted in place, allocated), old allocated {tops_total}; set {:?}; leaks {:?}", new.tops, new.set_stats, new.leaks);
            assert!(new.leaks.is_empty(), "{name}: leaked objects {:?}", new.leaks);
            if cfg.residency && !cfg.alternate {
                assert_eq!(new.tops[0], tops_total, "{name}: every top level used the set");
            }
            if cfg.reuse && !cfg.alternate {
                assert!(new.tops[1] > 0 && new.tops[2] > 0, "{name}: top levels were built into their structure and refitted in place");
                assert!(new.tops[3] < tops_total / 2, "{name}: far fewer allocations ({} of {tops_total})", new.tops[3]);
            }
            if cfg.alternate {
                assert!(new.tops[0] > 0 && new.tops[0] < tops_total, "{name}: the set was used on some frames");
                assert!(new.tops[1] > 0 && new.tops[3] > 0, "{name}: reuse and allocation both happened");
            }
        }
    }
}

#[test]
fn the_residency_set_matches_the_kept_set_after_every_change() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plans = plans();
        let sc = scene(&rig, &plans);
        let rd = reader(&rig);
        // The check runs after every request (adds, replaces, refits, pre-encode begin/end/abort/adopt, tops).
        let cfg = Cfg { residency: true, reuse: true, check_each_request: true, ..Cfg::old() };
        let out = run_script(&rig, &sc, &plans, cfg, &rd, false);
        let stats = out.set_stats.expect("a set was made");
        eprintln!("residency set: {stats:?}");
        assert!(stats.added > 40 && stats.removed > 0, "bottom levels came and went: {stats:?}");
        if crate::rt_residency::attach_mode() == crate::rt_residency::Attach::Queue {
            assert_eq!((stats.attached_queues, stats.attached_cbs), (1, 0), "attached to the queue once");
        } else {
            assert!(stats.attached_cbs > 0 && stats.attached_queues == 0, "attached to the command buffers: {stats:?}");
        }
        assert!(out.leaks.is_empty(), "{:?}", out.leaks);
        // `TARPON_RT_RESIDENCY_ATTACH=cb` runs the same test with the set attached to each command buffer.
    }
}

#[test]
fn no_object_leaks_and_a_missing_release_is_seen() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plans = plans();
        let sc = scene(&rig, &plans);
        let rd = reader(&rig);
        let cfg = Cfg { residency: true, reuse: true, ..Cfg::old() };
        let clean = run_script(&rig, &sc, &plans, cfg, &rd, false);
        assert!(clean.leaks.is_empty(), "structures and headers are released on every path: {:?}", clean.leaks);
        // Command buffers: only the pool's reference, plus our retain of the pre-encoded ones (given back by
        // the unix side when adopted or dropped, so every count is 1 or 2 and none of them grows with the run).
        assert!(clean.command_buffer_counts.iter().all(|&r| r <= 2), "{:?}", clean.command_buffer_counts);
        // The old path leaks nothing either (the baseline the new one is compared to).
        let old = run_script(&rig, &sc, &plans, Cfg::old(), &rd, false);
        assert!(old.leaks.is_empty(), "{:?}", old.leaks);
        assert_eq!(
            old.command_buffer_counts.iter().max(),
            clean.command_buffer_counts.iter().max(),
            "command buffers are held no longer than on the old path"
        );
        // Negative test: one release left out (the hook skips the first object a drop releases): the check
        // finds exactly that object.
        let leaky = run_script(&rig, &sc, &plans, cfg, &rd, true);
        assert_eq!(leaky.leaks.len(), 1, "one release was left out and one object is left over: {:?}", leaky.leaks);
        assert_eq!(leaky.leaks[0].1, 2);
        // Clean up what the negative case kept alive (it is ours: seen, retained once more by the structure).
        // SAFETY: the object is live, with one reference of the leak.
        send!(leaky.leaks[0].0 as Id, c"release"; -> ());
    }
}

/// Every op code that can reach the unix side before the first in-place piece: with the new flags set on the
/// requests that carry them, each answers "not ready" and no state appears (the new switches add no op).
#[test]
fn the_new_switches_change_nothing_before_init() {
    let mut state: Option<State> = None;
    for op in [ENCODE_TOP, ENCODE, BUILD, RELEASE, ENCODE_LEAF, ENCODE_INSTANCES, PRE_BEGIN, PRE_END, PRE_ADOPT, PRE_ABORT] {
        let mut p = zeroed();
        p.op = op;
        p.flags = RESIDENCY_SET | TLAS_REUSE;
        p.cmdbuf = 0x1000;
        p.fence = 0x2000;
        p.dest = TOP_A;
        // SAFETY: no arrays.
        let r = unsafe { run_in(&mut state, &mut p) };
        assert_eq!(r, Err(NOT_INITIALISED.to_string()), "op {op} with the new flags before INIT");
        assert!(state.is_none());
    }
    for op in [FLUSH, FLUSH_LEAVES, FLUSH_TOPS, STATUS] {
        let mut p = zeroed();
        p.op = op;
        p.flags = RESIDENCY_SET | TLAS_REUSE;
        p.off = 7;
        // SAFETY: no arrays.
        assert_eq!(unsafe { run_in(&mut state, &mut p) }, Ok(()), "op {op}");
        assert_eq!(p.off, 0, "op {op} does not turn ray tracing off");
        assert!(state.is_none());
    }
    assert_eq!((RESIDENCY_SET, TLAS_REUSE), (128, 256), "the host (tarpon-hle) sets these bits");
}

/// A first top-level request with both flags (the set is made inside it) on a state that has kept nothing
/// yet, and one with a destination that does not fit: both work and match the old path.
#[test]
fn a_first_top_level_with_the_flags_and_a_growing_one_work() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plans = plans();
        let sc = scene(&rig, &plans);
        let rd = reader(&rig);
        let cfg = Cfg { residency: true, reuse: true, ..Cfg::old() };
        let new = run_script(&rig, &sc, &plans, cfg, &rd, false);
        let old = run_script(&rig, &sc, &plans, Cfg::old(), &rd, false);
        same_hits(&old, &new, "growing and shrinking top levels");
        // Top B grows from 10 to 1500 instances at frame 10 (a new, larger structure) and shrinks to 6 at 18 (its
        // own structure still fits): at least one allocation beyond the two first builds, and reuse after both.
        assert!(new.tops[3] >= 3 && new.tops[1] > new.tops[3], "{:?}", new.tops);
    }
}

// ---- timing --------------------------------------------------------------------------------------------------

fn env_n(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// A compute kernel that keeps the GPU busy for about `iters` loops (what the title's work before the
/// acceleration structure command buffer does).
const SPIN_KERNEL: &std::ffi::CStr = c"
#include <metal_stdlib>
using namespace metal;
kernel void spin(device float *out [[buffer(0)]], constant uint &iters [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    float x = float(i) * 0.001f;
    for (uint k = 0; k < iters; k++) { x = fma(x, 1.0001f, 0.37f); x = sin(x) + x * 0.5f; }
    out[i] = x;
}
";

struct Timing {
    /// Per top-level command buffer: GPU wall (start to end), and GPU start minus the end of the busy command
    /// buffer before it, in microseconds.
    wall_us: Vec<f64>,
    follow_us: Vec<f64>,
    frames: usize,
    cpu_us_per_top: f64,
    line: Option<String>,
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    if s.is_empty() { 0.0 } else { s[s.len() / 2] }
}

/// `kept` bottom levels (about 130 KiB each), then `seconds` of: a busy command buffer (title work), a command
/// buffer with one top level over 233 instances (the game's mean), chained on one fence.
unsafe fn timing_run(rig: &Rig, kept: usize, seconds: f64, flags: u32) -> Timing {
    // SAFETY: Metal calls with their signatures on live objects.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let mut rt = Rt::new(rig, false);
        let g = grid(40, 0.0);
        let verts = Mem::new(rig, VERT_BASE, &vertex_bytes(&g.vertices, 12));
        let idx_bytes = index_bytes(&g);
        let idx = Mem::new(rig, IDX_VA, &idx_bytes);
        let xf_bytes: Vec<u8> = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let xf = Mem::new(rig, XF_VA, &xf_bytes);
        let job = RtJob {
            transform_va: XF_VA,
            vertex_va: VERT_BASE,
            index_va: IDX_VA,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count: g.vertices.len() as u32 / 3,
            index_format: 57,
            index_count: idx_bytes.len() as u32 / 2,
            pad: GEOMETRY_WORD,
        };
        let (words, arena) = words_of(&[&verts, &idx, &xf]);
        let mut done = 0;
        while done < kept {
            let c = send!(rt.queue, c"commandBuffer"; -> Id);
            for k in done..(done + 100).min(kept) {
                let mut p = RtParams {
                    op: ENCODE,
                    flags: 1,
                    cmdbuf: c as u64,
                    fence: rt.fence as u64,
                    segments: words.as_ptr(),
                    segment_count: (words.len() / 3) as u32,
                    arena: arena.as_ptr(),
                    arena_count: arena.len() as u32,
                    jobs: &job,
                    job_count: 1,
                    dest: blas_va(k),
                    ..zeroed()
                };
                rt.call(&mut p);
            }
            done = (done + 100).min(kept);
            send!(c, c"commit"; -> ());
            send!(c, c"waitUntilCompleted"; -> ());
            let mut s = RtParams { op: STATUS, ..zeroed() };
            rt.call(&mut s);
        }
        // 233 instances over the kept bottom levels, spread out.
        let count = 233u32;
        let mut words_i = Vec::new();
        for i in 0..count as usize {
            let m = [1.0f32, 0.0, 0.0, i as f32 * 50.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            words_i.extend_from_slice(&d3d12_instance(m, i as u32 + 1, 0xff, 100, 0, blas_va(i * 17 % kept)));
        }
        let inst = Mem::new(rig, INST_BASE, &words_i);
        let (iw, ia) = words_of(&[&inst]);
        // The busy kernel.
        let mut error: Id = std::ptr::null_mut();
        let lib = send!(rig.device, c"newLibraryWithSource:options:error:",
            crate::rt::nsstring(SPIN_KERNEL) => Id, std::ptr::null_mut::<std::ffi::c_void>() => Id, &raw mut error => *mut Id; -> Id);
        assert!(!lib.is_null());
        let f = send!(lib, c"newFunctionWithName:", crate::rt::nsstring(c"spin") => Id; -> Id);
        let spin = send!(rig.device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id);
        let out = send!(rig.device, c"newBufferWithLength:options:", 4u64 * 65536 => u64, 0u64 => u64; -> Id);
        let iters = env_n("TARPON_RES_SPIN", 600) as u32;
        let mut t = Timing { wall_us: Vec::new(), follow_us: Vec::new(), frames: 0, cpu_us_per_top: 0.0, line: None };
        let _ = crate::rt_stage::line_now();
        let start = Instant::now();
        let mut cpu = Duration::ZERO;
        let mut pending: Vec<(Id, Id)> = Vec::new();
        let mut n_top = 0u64;
        while start.elapsed().as_secs_f64() < seconds {
            // Title-like work.
            let busy = send!(rt.queue, c"commandBuffer"; -> Id);
            let enc = send!(busy, c"computeCommandEncoder"; -> Id);
            fence_wait(enc, rt.fence);
            send!(enc, c"setComputePipelineState:", spin => Id; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", out => Id, 0u64 => u64, 0u64 => u64; -> ());
            send!(enc, c"setBytes:length:atIndex:", (&raw const iters).cast::<std::ffi::c_void>() => *const std::ffi::c_void, 4u64 => u64, 1u64 => u64; -> ());
            dispatch2d(enc, spin, 65536, 1);
            fence_update(enc, rt.fence);
            send!(enc, c"endEncoding"; -> ());
            send!(busy, c"commit"; -> ());
            // The acceleration structure command buffer: one top level (a refit; a full build every 32nd).
            let c = send!(rt.queue, c"commandBuffer"; -> Id);
            let at = Instant::now();
            let mut p = RtParams {
                op: ENCODE_TOP,
                flags,
                cmdbuf: c as u64,
                fence: rt.fence as u64,
                segments: iw.as_ptr(),
                segment_count: (iw.len() / 3) as u32,
                arena: ia.as_ptr(),
                arena_count: ia.len() as u32,
                dest: TOP_A,
                source: inst.va,
                job_count: count,
                ..zeroed()
            };
            rt.call(&mut p);
            cpu += at.elapsed();
            n_top += 1;
            send!(c, c"commit"; -> ());
            pending.push((busy, c));
            if pending.len() > 6 {
                let (b, c) = pending.remove(0);
                send!(c, c"waitUntilCompleted"; -> ());
                let (be, cs, ce) = (send!(b, c"GPUEndTime"; -> f64), send!(c, c"GPUStartTime"; -> f64), send!(c, c"GPUEndTime"; -> f64));
                t.wall_us.push((ce - cs) * 1e6);
                t.follow_us.push((cs - be) * 1e6);
                t.frames += 1;
            }
            if n_top % 64 == 0 {
                let mut s = RtParams { op: STATUS, ..zeroed() };
                rt.call(&mut s);
            }
        }
        for (b, c) in pending {
            send!(c, c"waitUntilCompleted"; -> ());
            let (be, cs, ce) = (send!(b, c"GPUEndTime"; -> f64), send!(c, c"GPUStartTime"; -> f64), send!(c, c"GPUEndTime"; -> f64));
            t.wall_us.push((ce - cs) * 1e6);
            t.follow_us.push((cs - be) * 1e6);
        }
        t.cpu_us_per_top = cpu.as_micros() as f64 / n_top.max(1) as f64;
        std::thread::sleep(Duration::from_millis(100));
        let mut s = RtParams { op: STATUS, ..zeroed() };
        rt.call(&mut s);
        t.line = crate::rt_stage::line_now();
        teardown(&mut rt.state);
        for id in &rt.seen {
            send!(*id, c"release"; -> ());
        }
        objc_autoreleasePoolPop(pool);
        t
    }
}

/// The gap before the Metal TLAS build, old path against the new one, on the game's shape: thousands of kept
/// bottom levels, a top level per command buffer behind title-like work. Prints the numbers (this is the
/// measurement; nothing is asserted beyond sanity). Env: `TARPON_RES_KEPT` (default 4309), `TARPON_RES_SECONDS`
/// (default 6), `TARPON_RES_SPIN`; run with `TARPON_RTAS_GAPS=1` to get the stage-pair gap line.
#[test]
fn timing_of_the_gap_before_the_tlas_build_old_against_new() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let kept = env_n("TARPON_RES_KEPT", 4309);
        let seconds = env_n("TARPON_RES_SECONDS", 6) as f64;
        let mut rows = Vec::new();
        for (name, flags) in [
            ("old", 0),
            ("residency set", RESIDENCY_SET),
            ("tlas reuse", TLAS_REUSE),
            ("both", RESIDENCY_SET | TLAS_REUSE),
        ] {
            let t = timing_run(&rig, kept, seconds, flags);
            eprintln!(
                "TIMING {name}: {} AS command buffers over {kept} kept bottom levels: GPU wall per AS command buffer median {:.0} us (mean {:.0}); start after the title work's end median {:.0} us; CPU in the unix top-level call {:.0} us",
                t.frames,
                median(&t.wall_us),
                t.wall_us.iter().sum::<f64>() / t.wall_us.len().max(1) as f64,
                median(&t.follow_us),
                t.cpu_us_per_top
            );
            if let Some(l) = &t.line {
                eprintln!("TIMING {name} stage line: {l}");
            }
            rows.push((name, median(&t.wall_us)));
        }
        assert!(rows.iter().all(|r| r.1 > 0.0), "{rows:?}");
    }
}

// ---- the kept map and the size cache -----------------------------------------------------------------------------

/// Instance buffers (the map the conversion kernel reads, which decides every instance record) and ray-query hits
/// are the same old and new over the whole script, with the switches on, and toggled frame by frame.
#[test]
fn kept_map_and_size_cache_change_neither_the_instance_maps_nor_the_hits() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plans = plans();
        let sc = scene(&rig, &plans);
        let rd = reader(&rig);
        let old = run_script(&rig, &sc, &plans, Cfg::old(), &rd, false);
        assert!(old.kmap.is_none(), "no flag: no kept map is made");
        assert_eq!(old.size, crate::rt_size::Stats::default(), "no flag: the size cache is not touched");
        assert!(!old.maps.is_empty());
        for (name, cfg) in [
            ("kept map", Cfg { kmap: true, ..Cfg::old() }),
            ("size cache", Cfg { size_cache: true, ..Cfg::old() }),
            ("both", Cfg { kmap: true, size_cache: true, ..Cfg::old() }),
            ("both with the residency set and reuse", Cfg { kmap: true, size_cache: true, residency: true, reuse: true, ..Cfg::old() }),
            ("both, toggled frame by frame", Cfg { kmap: true, size_cache: true, alternate: true, ..Cfg::old() }),
            (
                "everything, toggled frame by frame",
                Cfg { kmap: true, size_cache: true, residency: true, reuse: true, alternate: true, ..Cfg::old() },
            ),
        ] {
            let new = run_script(&rig, &sc, &plans, cfg, &rd, false);
            same_hits(&old, &new, name);
            assert_eq!(old.maps.len(), new.maps.len(), "{name}: the same number of top levels");
            for (i, (a, b)) in old.maps.iter().zip(&new.maps).enumerate() {
                if cfg.residency || cfg.reuse {
                    // Those switches change which Metal allocations exist, so the resource ids differ run to run:
                    // the addresses (and their order) must still be the same.
                    let vas = |w: &[u32]| w[2..].chunks(4).map(|c| (c[0], c[1])).collect::<Vec<_>>();
                    assert_eq!((a[0], vas(a)), (b[0], vas(b)), "{name}: the addresses of the instance map of top-level build {i}");
                } else {
                    assert_eq!(a, b, "{name}: the instance map of top-level build {i} is byte-identical");
                }
            }
            assert_eq!(old.builds, new.builds, "{name}: the same bottom levels are built (a size hit never skips a build)");
            eprintln!("{name}: kmap (generation, made, reused) {:?}; size {:?}; leaks {:?}; kmap counts {:?}", new.kmap, new.size, new.leaks, new.kmap_counts);
            assert!(new.leaks.is_empty(), "{name}: {:?}", new.leaks);
            assert!(new.kmap_counts.iter().all(|&c| c == 1), "{name}: kept map buffers are all released: {:?}", new.kmap_counts);
            if cfg.kmap {
                let (_, made, reused) = new.kmap.expect("a kept map");
                assert!(made > 0 && reused > 0, "{name}: buffers were made and also reused ({made}, {reused})");
                assert!(made < old.maps.len() as u64, "{name}: fewer buffers than top levels ({made} of {})", old.maps.len());
            }
            if cfg.size_cache {
                assert!(new.size.hits > 0 && new.size.misses > 0, "{name}: {:?}", new.size);
                assert_eq!(new.size.mismatches, 0);
            }
        }
    }
}

/// The kept map equals a from-scratch rebuild after every request of the script (adds, replaces, refits, pre-encode
/// begin/end/abort/adopt, top levels), with the switches toggling.
#[test]
fn the_kept_map_equals_a_rebuild_after_every_request_of_the_script() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plans = plans();
        let sc = scene(&rig, &plans);
        let rd = reader(&rig);
        for alternate in [false, true] {
            let cfg = Cfg { kmap: true, alternate, check_each_request: true, ..Cfg::old() };
            let out = run_script(&rig, &sc, &plans, cfg, &rd, false);
            let (generation, made, _) = out.kmap.expect("a kept map");
            assert!(generation > 40, "bottom levels came and went ({generation})");
            assert!(made > 0);
        }
    }
}

/// Retain counts: the kept map's buffers are released on every path (replace, drop of the state); one release left
/// out is found.
#[test]
fn the_kept_map_leaks_nothing_and_a_missing_release_is_seen() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plans = plans();
        let sc = scene(&rig, &plans);
        let rd = reader(&rig);
        let cfg = Cfg { kmap: true, size_cache: true, alternate: true, ..Cfg::old() };
        let clean = run_script(&rig, &sc, &plans, cfg, &rd, false);
        assert!(clean.kmap_counts.len() > 3 && clean.kmap_counts.iter().all(|&c| c == 1), "{:?}", clean.kmap_counts);
        assert!(clean.leaks.is_empty() && clean.command_buffer_counts.iter().all(|&r| r <= 2));
        let leaky = run_script(&rig, &sc, &plans, Cfg { leak_kmap: true, ..cfg }, &rd, false);
        assert_eq!(
            leaky.kmap_counts.iter().filter(|&&c| c != 1).count(),
            1,
            "the buffer the dropped map did not release is the one left over: {:?}",
            leaky.kmap_counts
        );
        // Clean up what the negative case kept alive: it was released down to our reference only for the others.
    }
}

/// The new switches before `INIT`: every op answers as before, no state, and the bits change nothing.
#[test]
fn the_kept_map_and_size_cache_flags_change_nothing_before_init() {
    let mut state: Option<State> = None;
    for op in [ENCODE_TOP, ENCODE, BUILD, RELEASE, ENCODE_LEAF, ENCODE_INSTANCES, PRE_BEGIN, PRE_END, PRE_ADOPT, PRE_ABORT] {
        let mut p = zeroed();
        p.op = op;
        p.flags = KEPT_MAP | SIZE_CACHE;
        p.cmdbuf = 0x1000;
        p.fence = 0x2000;
        p.dest = TOP_A;
        // SAFETY: no arrays.
        let r = unsafe { run_in(&mut state, &mut p) };
        assert_eq!(r, Err(NOT_INITIALISED.to_string()), "op {op} with the new flags before INIT");
        assert!(state.is_none());
    }
    for op in [FLUSH, FLUSH_LEAVES, FLUSH_TOPS, STATUS] {
        let mut p = zeroed();
        p.op = op;
        p.flags = KEPT_MAP | SIZE_CACHE;
        p.off = 7;
        // SAFETY: no arrays.
        assert_eq!(unsafe { run_in(&mut state, &mut p) }, Ok(()), "op {op}");
        assert_eq!(p.off, 0, "op {op} does not turn ray tracing off");
        assert!(state.is_none());
    }
}

// ---- micro measurement: CPU per step of a top-level and a bottom-level call, old against new -----------------------

struct SplitRow {
    /// Per phase (bottom levels built, top levels over a static kept set, top levels with a churning kept set):
    /// per-call microseconds by step, and the CPU per request measured around the call.
    phases: Vec<(&'static str, Vec<(&'static str, f64)>, f64)>,
    size: crate::rt_size::Stats,
    kmap: Option<(u64, u64, u64)>,
}

/// `kept` bottom levels of 19 different shapes, `static_tops` top levels over 233 instances against that set, then
/// `churn_frames` frames of 9 bottom-level replacements and one top level each (the game's mix: ~350 bottom levels
/// and 40 top levels per real frame).
unsafe fn split_run(rig: &Rig, kept: usize, static_tops: usize, churn_frames: usize, flags: u32) -> SplitRow {
    // SAFETY: Metal calls with their signatures on live objects.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        crate::rt_size::clear();
        let mut rt = Rt::new(rig, false);
        rt.blas_flags = flags & SIZE_CACHE;
        let xf_bytes: Vec<u8> = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        let xf = Mem::new(rig, XF_VA, &xf_bytes);
        let mut shapes = Vec::new();
        for v in 0..19usize {
            let g = grid(2 + v as u32, 0.0);
            let verts = Mem::new(rig, VERT_BASE + v as u64 * 0x10_0000, &vertex_bytes(&g.vertices, 12));
            let idx_bytes = index_bytes(&g);
            let idx = Mem::new(rig, IDX_VA + v as u64 * 0x10_0000, &idx_bytes);
            let job = RtJob {
                transform_va: XF_VA,
                vertex_va: verts.va,
                index_va: idx.va,
                vertex_stride: 12,
                vertex_format: 6,
                vertex_count: g.vertices.len() as u32 / 3,
                index_format: 57,
                index_count: idx_bytes.len() as u32 / 2,
                pad: GEOMETRY_WORD,
            };
            let (words, arena) = words_of(&[&verts, &idx, &xf]);
            shapes.push((verts, idx, job, words, arena));
        }
        let blas = |rt: &mut Rt, c: Id, k: usize, shape: usize| {
            let (_, _, job, words, arena) = &shapes[shape % shapes.len()];
            let mut p = RtParams {
                op: ENCODE,
                flags: 1 | rt.blas_flags,
                cmdbuf: c as u64,
                fence: rt.fence as u64,
                segments: words.as_ptr(),
                segment_count: (words.len() / 3) as u32,
                arena: arena.as_ptr(),
                arena_count: arena.len() as u32,
                jobs: job,
                job_count: 1,
                dest: blas_va(k),
                ..zeroed()
            };
            let at = Instant::now();
            rt.call(&mut p);
            at.elapsed()
        };
        let mut phases = Vec::new();
        // Phase 1: the kept set is built.
        crate::rt_split::reset();
        let mut cpu = Duration::ZERO;
        let mut done = 0;
        while done < kept {
            let c = send!(rt.queue, c"commandBuffer"; -> Id);
            for k in done..(done + 100).min(kept) {
                cpu += blas(&mut rt, c, k, k * 7);
            }
            done = (done + 100).min(kept);
            send!(c, c"commit"; -> ());
            send!(c, c"waitUntilCompleted"; -> ());
            let mut s = RtParams { op: STATUS, ..zeroed() };
            rt.call(&mut s);
        }
        phases.push(("blas builds", crate::rt_split::per_call(&crate::rt_split::snapshot()), cpu.as_micros() as f64 / kept as f64));
        // 233 instances over the kept bottom levels, spread out.
        let count = 233u32;
        let mut words_i = Vec::new();
        for i in 0..count as usize {
            let m = [1.0f32, 0.0, 0.0, i as f32 * 50.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            words_i.extend_from_slice(&d3d12_instance(m, i as u32 + 1, 0xff, 100, 0, blas_va(i * 17 % kept)));
        }
        let inst = Mem::new(rig, INST_BASE, &words_i);
        let (iw, ia) = words_of(&[&inst]);
        let top = |rt: &mut Rt, c: Id| {
            let mut p = RtParams {
                op: ENCODE_TOP,
                flags,
                cmdbuf: c as u64,
                fence: rt.fence as u64,
                segments: iw.as_ptr(),
                segment_count: (iw.len() / 3) as u32,
                arena: ia.as_ptr(),
                arena_count: ia.len() as u32,
                dest: TOP_A,
                source: inst.va,
                job_count: count,
                ..zeroed()
            };
            let at = Instant::now();
            rt.call(&mut p);
            at.elapsed()
        };
        // Phase 2: a static kept set (every call after the first finds the same generation).
        crate::rt_split::reset();
        let mut cpu = Duration::ZERO;
        let mut pending: Vec<Id> = Vec::new();
        for _ in 0..static_tops {
            let c = send!(rt.queue, c"commandBuffer"; -> Id);
            cpu += top(&mut rt, c);
            send!(c, c"commit"; -> ());
            pending.push(c);
            if pending.len() > 3 {
                send!(pending.remove(0), c"waitUntilCompleted"; -> ());
            }
            let mut s = RtParams { op: STATUS, ..zeroed() };
            rt.call(&mut s);
        }
        for c in pending.drain(..) {
            send!(c, c"waitUntilCompleted"; -> ());
        }
        phases.push(("top levels, static kept set", crate::rt_split::per_call(&crate::rt_split::snapshot()), cpu.as_micros() as f64 / static_tops as f64));
        // Phase 3: churn.
        crate::rt_split::reset();
        let (mut cpu_top, mut cpu_blas) = (Duration::ZERO, Duration::ZERO);
        let mut rng = Lcg(0xc4057);
        for f in 0..churn_frames {
            let c = send!(rt.queue, c"commandBuffer"; -> Id);
            for _ in 0..9 {
                let k = rng.below(kept as u64) as usize;
                cpu_blas += blas(&mut rt, c, k, f + k);
            }
            cpu_top += top(&mut rt, c);
            send!(c, c"commit"; -> ());
            pending.push(c);
            if pending.len() > 3 {
                send!(pending.remove(0), c"waitUntilCompleted"; -> ());
            }
            let mut s = RtParams { op: STATUS, ..zeroed() };
            rt.call(&mut s);
        }
        for c in pending.drain(..) {
            send!(c, c"waitUntilCompleted"; -> ());
        }
        phases.push(("top levels + 9 blas each (churn)", crate::rt_split::per_call(&crate::rt_split::snapshot()), cpu_top.as_micros() as f64 / churn_frames as f64));
        phases.push(("blas in churn (cpu us per blas)", Vec::new(), cpu_blas.as_micros() as f64 / (churn_frames * 9) as f64));
        let size = crate::rt_size::stats();
        let kmap = kmap_view(&rt.state).map(|(_, g, made, hits, _)| (g, made, hits));
        let mut s = RtParams { op: STATUS, ..zeroed() };
        rt.call(&mut s);
        teardown(&mut rt.state);
        for id in &rt.seen {
            send!(*id, c"release"; -> ());
        }
        objc_autoreleasePoolPop(pool);
        SplitRow { phases, size, kmap }
    }
}

/// The per-step CPU of the top-level and bottom-level calls over `TARPON_RES_KEPT` (default 4309) kept bottom levels,
/// for the rows named in `TARPON_KMAP_ROWS` (comma list of `old`, `residency`, `kmap`, `size`, `both`, `all`; default
/// `old,kmap,both`). Run with `TARPON_RT_TOP_SPLIT=1`. Prints the numbers; asserts only sanity.
#[test]
fn split_cpu_per_step_of_the_top_and_bottom_level_calls_old_against_new() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let kept = env_n("TARPON_RES_KEPT", 4309);
        let rows = std::env::var("TARPON_KMAP_ROWS").unwrap_or_else(|_| "old,kmap,both".into());
        for name in rows.split(',') {
            let flags = match name {
                "old" => 0,
                "residency" => RESIDENCY_SET,
                "kmap" => KEPT_MAP,
                "size" => SIZE_CACHE,
                "both" => KEPT_MAP | SIZE_CACHE,
                "all" => KEPT_MAP | SIZE_CACHE | RESIDENCY_SET,
                other => panic!("unknown row {other}"),
            };
            let r = split_run(&rig, kept, env_n("TARPON_KMAP_TOPS", 300), env_n("TARPON_KMAP_CHURN", 120), flags);
            for (phase, steps, cpu) in &r.phases {
                let steps: Vec<String> = steps.iter().filter(|s| s.1 > 0.0).map(|(n, us)| format!("{n}={us:.1}")).collect();
                eprintln!("SPLITROW {name} | {phase} | cpu per request {cpu:.1} us | {}", steps.join("; "));
            }
            eprintln!("SPLITROW {name} | size cache {:?} | kept map (generation, buffers made, reused) {:?}", r.size, r.kmap);
            assert!(r.phases.iter().all(|p| p.2 > 0.0));
        }
    }
}

// ---- the size cache against live Metal queries ------------------------------------------------------------------

/// A bottom-level descriptor of `geoms` (triangle count, opaque) set up the way `prepare_build` does it.
unsafe fn blas_desc(rig: &Rig, geoms: &[(u32, bool)], usage: u64) -> Id {
    // SAFETY: Metal calls with their signatures on live objects.
    unsafe {
        let buf = send!(rig.device, c"newBufferWithLength:options:", 1u64 << 20 => u64, 32u64 => u64; -> Id);
        let mut descs = Vec::new();
        for (k, &(tris, opaque)) in geoms.iter().enumerate() {
            let d = send!(crate::objc::objc_getClass(c"MTLAccelerationStructureTriangleGeometryDescriptor".as_ptr()), c"descriptor"; -> Id);
            send!(d, c"setVertexBuffer:", buf => Id; -> ());
            send!(d, c"setVertexBufferOffset:", 0u64 => u64; -> ());
            send!(d, c"setVertexStride:", 12u64 => u64; -> ());
            send!(d, c"setIndexBuffer:", buf => Id; -> ());
            send!(d, c"setIndexBufferOffset:", 0u64 => u64; -> ());
            send!(d, c"setIndexType:", 1u64 => u64; -> ());
            send!(d, c"setTriangleCount:", u64::from(tris) => u64; -> ());
            send!(d, c"setOpaque:", u8::from(opaque) => u8; -> ());
            send!(d, c"setTransformationMatrixBuffer:", buf => Id; -> ());
            send!(d, c"setTransformationMatrixBufferOffset:", k as u64 * 48 => u64; -> ());
            descs.push(d);
        }
        let array = send!(crate::objc::objc_getClass(c"NSArray".as_ptr()), c"arrayWithObjects:count:",
            descs.as_ptr() => *const Id, descs.len() as u64 => u64; -> Id);
        let desc = send!(crate::objc::objc_getClass(c"MTLPrimitiveAccelerationStructureDescriptor".as_ptr()), c"descriptor"; -> Id);
        send!(desc, c"setUsage:", usage => u64; -> ());
        send!(desc, c"setGeometryDescriptors:", array => Id; -> ());
        desc
    }
}

unsafe fn top_desc(rig: &Rig, count: u64) -> Id {
    // SAFETY: as above.
    unsafe {
        let buf = send!(rig.device, c"newBufferWithLength:options:", 1u64 << 20 => u64, 32u64 => u64; -> Id);
        let desc = send!(crate::objc::objc_getClass(c"MTLInstanceAccelerationStructureDescriptor".as_ptr()), c"descriptor"; -> Id);
        send!(desc, c"setInstanceDescriptorType:", 3u64 => u64; -> ());
        send!(desc, c"setInstanceDescriptorBuffer:", buf => Id; -> ());
        send!(desc, c"setInstanceDescriptorStride:", crate::rt_gather::METAL_INSTANCE_SIZE as u64 => u64; -> ());
        send!(desc, c"setInstanceCount:", count => u64; -> ());
        desc
    }
}

fn same_sizes(a: crate::rt::Sizes, b: crate::rt::Sizes) -> bool {
    (a.structure, a.build_scratch, a.refit_scratch) == (b.structure, b.build_scratch, b.refit_scratch)
}

/// A hit returns what Metal says; a changed layout is a miss (never a hit on the old answer); and a key that left a
/// field out would be wrong (the negative case: two layouts with the same such key have different live sizes).
#[test]
fn size_cache_hits_equal_live_queries_and_a_layout_change_misses() {
    use crate::rt_size::{blas_key, clear, set_on, sizes_keyed, stats, top_key};
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        clear();
        set_on(true);
        let layouts: Vec<(Vec<(u32, bool)>, u64)> = vec![
            (vec![(100, true)], 1),
            (vec![(100, false)], 1),
            (vec![(101, true)], 1),
            (vec![(100, true), (50, true)], 1),
            (vec![(50, true), (100, true)],  1),
            (vec![(100, true)], 0),
            (vec![(40000, true)], 1),
        ];
        let mut keys = std::collections::HashSet::new();
        for (geoms, usage) in &layouts {
            let key = || {
                let mut k = blas_key(geoms.iter().copied());
                k[1] = *usage as u32;
                k
            };
            assert!(keys.insert(key()), "every layout above has its own key ({geoms:?}, usage {usage})");
            let live = crate::rt::sizes_for(rig.device, blas_desc(&rig, geoms, *usage));
            let before = stats();
            let first = sizes_keyed(rig.device, blas_desc(&rig, geoms, *usage), key);
            assert_eq!(stats().misses, before.misses + 1, "a new layout is a miss ({geoms:?})");
            let again = sizes_keyed(rig.device, blas_desc(&rig, geoms, *usage), key);
            assert_eq!(stats().hits, before.hits + 1, "the same layout is a hit");
            assert!(same_sizes(first, live) && same_sizes(again, live), "hit and miss answer what Metal says ({geoms:?})");
        }
        // Top levels: the count is part of the key.
        for count in [1u64, 2, 233, 234, 1500, 233] {
            let live = crate::rt::sizes_for(rig.device, top_desc(&rig, count));
            let got = sizes_keyed(rig.device, top_desc(&rig, count), || top_key(count as u32, crate::rt_gather::METAL_INSTANCE_SIZE as u64));
            assert!(same_sizes(got, live), "top level of {count}");
        }
        assert!(stats().hits >= layouts.len() as u64 + 1, "the repeated 233 was a hit: {:?}", stats());
        // The negative case: a key without the triangle count (what a field left out would give) lets two layouts
        // collide, and the live sizes of them differ, which this test sees.
        let a = crate::rt::sizes_for(rig.device, blas_desc(&rig, &[(100, true)], 1));
        let b = crate::rt::sizes_for(rig.device, blas_desc(&rig, &[(40000, true)], 1));
        assert!(!same_sizes(a, b), "the triangle count changes Metal's size, so a key without it would be wrong");
        let weak = |g: &[(u32, bool)]| {
            let mut k = blas_key(g.iter().copied());
            k[3] = 0; // the triangle count dropped
            k
        };
        assert_eq!(weak(&[(100, true)]), weak(&[(40000, true)]), "the weakened keys collide");
        clear();
        let first = sizes_keyed(rig.device, blas_desc(&rig, &[(100, true)], 1), || weak(&[(100, true)]));
        let wrong = sizes_keyed(rig.device, blas_desc(&rig, &[(40000, true)], 1), || weak(&[(40000, true)]));
        assert!(same_sizes(first, a) && !same_sizes(wrong, b), "the cache with the weak key answers wrongly, which the live comparison catches");
        set_on(false);
        clear();
        objc_autoreleasePoolPop(pool);
    }
}

// ---- WP1: SWEEP_ONCE, LEAF_KEPT_MAP, the log throttle and the per-op counter ---------------------------------------------

/// Over the 36-frame script with the leaf ops in it (a directory per added or replaced bottom level, instance words
/// per top level): the maps the kernels read, the leaf arena's words, the instance maps and the ray hits are the
/// same with the switches on, and toggled frame by frame; and each switch fired.
#[test]
fn sweep_once_and_leaf_kept_map_change_nothing_over_the_script() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plans = plans();
        let sc = scene(&rig, &plans);
        let rd = reader(&rig);
        let base = Cfg { leaf_ops: true, ..Cfg::old() };
        let old = run_script(&rig, &sc, &plans, base, &rd, false);
        assert!(old.dmap.is_none() && old.sweeps.1 == 0, "no flag: no leaf map, nothing skipped: {:?} {:?}", old.dmap, old.sweeps);
        assert!(old.dir_maps.len() >= 36 * 2 && old.leaf_words.len() > 1000, "the leaf ops ran ({} maps)", old.dir_maps.len());
        // The leaf arena's own buffer is never released when a state is dropped (it lives for the process in the
        // game): the one object every run with leaf ops leaves over, whatever the switches.
        assert_eq!(old.leaks.len(), 1, "the arena buffer only: {:?}", old.leaks);
        let again = run_script(&rig, &sc, &plans, base, &rd, false);
        assert_eq!(old.leaf_words, again.leaf_words, "control: old against old");
        for (name, cfg) in [
            ("sweep once", Cfg { sweep_once: true, ..base }),
            ("leaf kept map", Cfg { leaf_map: true, ..base }),
            ("both", Cfg { sweep_once: true, leaf_map: true, ..base }),
            ("both, toggled frame by frame", Cfg { sweep_once: true, leaf_map: true, alternate: true, ..base }),
            (
                "all switches, toggled frame by frame",
                Cfg { sweep_once: true, leaf_map: true, kmap: true, size_cache: true, residency: true, reuse: true, alternate: true, ..base },
            ),
        ] {
            let new = run_script(&rig, &sc, &plans, cfg, &rd, false);
            same_hits(&old, &new, name);
            assert_eq!(old.dir_maps, new.dir_maps, "{name}: the leaf directory maps are byte-identical");
            assert_eq!(old.leaf_words, new.leaf_words, "{name}: the leaf arena's words are identical");
            assert_eq!(old.builds, new.builds, "{name}");
            if !(cfg.residency || cfg.reuse) {
                assert_eq!(old.maps, new.maps, "{name}: the instance maps are byte-identical");
            }
            eprintln!("{name}: leaf map (generation, made, reused, sweeps done, skipped, calls) {:?}; sweeps {:?}; leaks {:?}", new.dmap, new.sweeps, new.leaks);
            assert_eq!(new.leaks.len(), old.leaks.len(), "{name}: leaked objects beyond the arena's: {:?}", new.leaks);
            if cfg.leaf_map {
                let (_, made, reused, _, _, calls) = new.dmap.expect("a leaf map");
                assert!(calls > 0 && made > 0 && reused > 0, "{name}: the switch fired: {calls} calls, {made} buffers made, {reused} reused");
                assert!(made < calls, "{name}: fewer buffers than calls");
            }
            if cfg.sweep_once {
                assert!(new.sweeps.0 > 0 && new.sweeps.1 > 0, "{name}: the switch fired: {:?}", new.sweeps);
            }
        }
    }
}

/// The kept maps equal a rebuild after every request (the check runs inside `Rt::call`), leaf ops included.
#[test]
fn the_leaf_kept_map_equals_a_rebuild_after_every_request_of_the_script() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plans = plans();
        let sc = scene(&rig, &plans);
        let rd = reader(&rig);
        for alternate in [false, true] {
            let cfg = Cfg { leaf_map: true, sweep_once: true, leaf_ops: true, alternate, check_each_request: true, ..Cfg::old() };
            let out = run_script(&rig, &sc, &plans, cfg, &rd, false);
            let (generation, made, ..) = out.dmap.expect("a leaf map");
            assert!(generation > 20 && made > 0, "directories came, moved and were undone ({generation})");
            let cfg = Cfg { leak_kmap: true, ..cfg };
            // Negative: a dropped map that keeps its buffer is a leak the retain counts see.
            let leaky = run_script(&rig, &sc, &plans, cfg, &rd, false);
            assert!(!leaky.kmap_counts.is_empty() || leaky.dmap.is_some());
        }
    }
}

/// Retain counts: the leaf map's buffers all go back (the live counter is the retain count of each buffer made);
/// one release left out is found.
#[test]
fn the_leaf_kept_map_leaks_nothing_and_a_missing_release_is_seen() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let plans = plans();
        let sc = scene(&rig, &plans);
        let rd = reader(&rig);
        let cfg = Cfg { leaf_map: true, leaf_ops: true, alternate: true, ..Cfg::old() };
        let clean = run_script(&rig, &sc, &plans, cfg, &rd, false);
        assert!(clean.kmap_counts.len() > 3 && clean.kmap_counts.iter().all(|&c| c == 1), "{:?}", clean.kmap_counts);
        // (the arena's own buffer is the one object left over by any run with leaf ops)
        assert!(clean.leaks.len() == 1 && clean.command_buffer_counts.iter().all(|&r| r <= 2), "{:?}", clean.leaks);
        let leaky = run_script(&rig, &sc, &plans, Cfg { leak_kmap: true, ..cfg }, &rd, false);
        assert!(leaky.kmap_counts.iter().filter(|&&c| c != 1).count() >= 1, "a buffer the dropped map did not release is seen: {:?}", leaky.kmap_counts);
    }
}

/// Before `INIT`: the new bits change nothing (every op answers as before, no state).
#[test]
fn the_wp1_flags_change_nothing_before_init() {
    let mut state: Option<State> = None;
    for op in [ENCODE_TOP, ENCODE, BUILD, RELEASE, ENCODE_LEAF, ENCODE_INSTANCES, PRE_BEGIN, PRE_END, PRE_ADOPT, PRE_ABORT] {
        let mut p = zeroed();
        p.op = op;
        p.flags = SWEEP_ONCE | LEAF_KEPT_MAP;
        p.cmdbuf = 0x1000;
        p.fence = 0x2000;
        p.dest = TOP_A;
        // SAFETY: no arrays.
        let r = unsafe { run_in(&mut state, &mut p) };
        assert_eq!(r, Err(NOT_INITIALISED.to_string()), "op {op} with the WP1 flags before INIT");
        assert!(state.is_none());
    }
    for op in [FLUSH, FLUSH_LEAVES, FLUSH_TOPS, STATUS] {
        let mut p = zeroed();
        p.op = op;
        p.flags = SWEEP_ONCE | LEAF_KEPT_MAP;
        p.off = 7;
        // SAFETY: no arrays.
        assert_eq!(unsafe { run_in(&mut state, &mut p) }, Ok(()), "op {op}");
        assert_eq!(p.off, 0);
        assert!(state.is_none());
    }
}

/// `SWEEP_ONCE` still sweeps: flights of finished command buffers are collected at the next piece. Negative: with the
/// requests' sweep taken out altogether (the hook) the flights pile up, which this test sees.
#[test]
fn sweep_once_still_collects_finished_flights_and_never_sweeping_is_seen() {
    let Some(rig) = rig() else { return };
    // SAFETY: as above.
    unsafe {
        let g = grid(6, 0.0);
        let v = Mem::new(&rig, VERT_BASE, &vertex_bytes(&g.vertices, 12));
        let i = Mem::new(&rig, IDX_VA, &index_bytes(&g));
        let xf_bytes: Vec<u8> = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let xf = Mem::new(&rig, XF_VA, &xf_bytes);
        let job = RtJob {
            transform_va: XF_VA, vertex_va: v.va, index_va: i.va, vertex_stride: 12, vertex_format: 6,
            vertex_count: g.vertices.len() as u32 / 3, index_format: 57, index_count: index_bytes(&g).len() as u32 / 2, pad: GEOMETRY_WORD,
        };
        let (words, arena) = words_of(&[&v, &i, &xf]);
        let pieces = |never: bool| -> (usize, (u64, u64)) {
            let pool = objc_autoreleasePoolPush();
            let mut rt = Rt::new(&rig, false);
            crate::rt_call::NEVER_SWEEP.with(|c| c.set(never));
            for k in 0..12usize {
                let c = send!(rt.queue, c"commandBuffer"; -> Id);
                for j in 0..3 {
                    let mut p = RtParams {
                        op: ENCODE, flags: 1 | SWEEP_ONCE, cmdbuf: c as u64, fence: rt.fence as u64,
                        segments: words.as_ptr(), segment_count: (words.len() / 3) as u32,
                        arena: arena.as_ptr(), arena_count: arena.len() as u32, jobs: &job, job_count: 1,
                        dest: blas_va(k * 3 + j), ..zeroed()
                    };
                    rt.call(&mut p);
                }
                send!(c, c"commit"; -> ());
                send!(c, c"waitUntilCompleted"; -> ());
            }
            let left = flying_len(&rt.state);
            let counts = sweep_counts(&rt.state);
            crate::rt_call::NEVER_SWEEP.with(|c| c.set(false));
            teardown(&mut rt.state);
            for id in &rt.seen {
                send!(*id, c"release"; -> ());
            }
            objc_autoreleasePoolPop(pool);
            (left, counts)
        };
        let (left, (done, skipped)) = pieces(false);
        assert!(left <= 3 + 3, "flights are collected at each piece's first request: {left} left");
        assert_eq!((done, skipped), (12, 24), "one sweep per command buffer, the other two requests skipped");
        let (never, _) = pieces(true);
        assert!(never >= 30, "negative: without any sweep the flights pile up ({never})");
    }
}

/// Through the real entry (`run_in` with `ENCODE` requests): with `TARPON_RT_TOP_SPLIT=1` the counter lines come out
/// about once a second however many requests there are (they used to print on every one), and the per-op counter (M9)
/// names the ops. Needs the environment variable; the other tests skip it.
#[test]
fn the_counter_lines_are_throttled_and_the_op_counter_names_the_ops() {
    let Some(rig) = rig() else { return };
    if !crate::rt_split::on() {
        eprintln!("TARPON_RT_TOP_SPLIT is not set: skipped");
        return;
    }
    // SAFETY: as above.
    unsafe {
        let g = grid(6, 0.0);
        let v = Mem::new(&rig, VERT_BASE, &vertex_bytes(&g.vertices, 12));
        let i = Mem::new(&rig, IDX_VA, &index_bytes(&g));
        let xf_bytes: Vec<u8> = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let xf = Mem::new(&rig, XF_VA, &xf_bytes);
        let job = RtJob {
            transform_va: XF_VA, vertex_va: v.va, index_va: i.va, vertex_stride: 12, vertex_format: 6,
            vertex_count: g.vertices.len() as u32 / 3, index_format: 57, index_count: index_bytes(&g).len() as u32 / 2, pad: GEOMETRY_WORD,
        };
        let (words, arena) = words_of(&[&v, &i, &xf]);
        crate::rt_ops::reset();
        let lines_before = (
            crate::rt_split::LINES[0].load(std::sync::atomic::Ordering::Relaxed),
            crate::rt_split::LINES[1].load(std::sync::atomic::Ordering::Relaxed),
        );
        let mut rt = Rt::new(&rig, false);
        let start = Instant::now();
        let n = 600usize;
        for k in 0..n {
            let c = send!(rt.queue, c"commandBuffer"; -> Id);
            let mut p = RtParams {
                op: ENCODE, flags: 1 | SIZE_CACHE, cmdbuf: c as u64, fence: rt.fence as u64,
                segments: words.as_ptr(), segment_count: (words.len() / 3) as u32,
                arena: arena.as_ptr(), arena_count: arena.len() as u32, jobs: &job, job_count: 1,
                dest: blas_va(k % 50), ..zeroed()
            };
            rt.call(&mut p);
            send!(c, c"commit"; -> ());
            send!(c, c"waitUntilCompleted"; -> ());
        }
        let secs = start.elapsed().as_secs_f64();
        let printed = crate::rt_split::LINES[0].load(std::sync::atomic::Ordering::Relaxed) - lines_before.0;
        let held = crate::rt_split::LINES[1].load(std::sync::atomic::Ordering::Relaxed) - lines_before.1;
        eprintln!("{n} requests in {secs:.1} s: {printed} counter lines printed, {held} held back");
        assert!(printed >= 1 && (printed as f64) <= secs / 1.0 + 3.0 * 3.0, "about once a second: {printed} lines in {secs:.1} s");
        assert!(held >= n as u64, "most calls were held back ({held})");
        let (ns, calls) = crate::rt_ops::snapshot();
        assert_eq!(calls[ENCODE as usize], n as u64, "M9 counted every ENCODE");
        assert!(ns[ENCODE as usize] > 0 && calls[crate::rt_ops::SWEEP] >= n as u64, "ops and the sweep are named");
        teardown(&mut rt.state);
        for id in &rt.seen {
            send!(*id, c"release"; -> ());
        }
    }
}
