//! Unix call 17: ray tracing on Metal's acceleration structures for the
//! Windows side (`tarpon_msc_rt`; design in `rt.rs` and `rt_gather.rs`).
//!
//! The Windows side owns no Metal object here: [`Op::Init`] makes a queue
//! and the kernels once, per-process state lives in this library, and each
//! structure is named by a handle (its `id<MTLAccelerationStructure>`).
//! Every GPU job is bounded and polled (`rt::Pending`); the first failure or
//! overrun turns ray tracing off for the run ([`crate::rt::Fallback`]): the
//! next builds answer "off" without touching the GPU, and `off` says so in
//! every reply.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;

use crate::objc::Id;
use crate::rt::{Fallback, RtError};
use crate::rt_gather::{GatherJob, Gathered, Pipelines, Segments, TopReuse, build_gathered, gather};
use crate::rt_journal::{COUNTERS, Counters, Kept, Ledger, Tx, TxQueue};

pub const INIT: u32 = 1;
pub const BUILD: u32 = 2;
pub const RELEASE: u32 = 3;
pub const STATUS: u32 = 4;
/// Encode a build into an open command buffer without waiting (`cmdbuf`, `fence`).
pub const ENCODE: u32 = 5;
/// Encode a top-level build over the instance descriptions at `source` (`job_count` of them) for the destination `dest`.
pub const ENCODE_TOP: u32 = 6;

/// Full top-level builds between the refits of one destination.
const TOP_REBUILD_EVERY: u32 = 32;

/// `TARPON_RT_TOP_REFIT=0` builds every top level in full.
fn top_refit_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_RT_TOP_REFIT").map_or(true, |v| v.trim() != "0"))
}
/// Encode the leaf directory (`rt_leafmap`) of the bottom level built at `dest` (`job_count` `jobs` give the
/// primitives per title geometry index); out: `header` = the arena buffer, `header_va`, `size` its bytes.
pub const ENCODE_LEAF: u32 = 7;
/// Encode the instance words of the top level for `dest` over the descriptions at `source` (`job_count`); with
/// `slots` the heap entries that bind the leaf table are written there.
pub const ENCODE_INSTANCES: u32 = 8;
/// `flags` bit of [`ENCODE`] and [`ENCODE_TOP`]: also write the exact BVH at `dest` (whose size in bytes is
/// the request's `size`, in) behind the Metal build.
pub const EXACT: u32 = 4;
/// `flags` bit of [`ENCODE`] (with a fence): the request is prepared (buffers, structure, descriptors) and its GPU
/// work is kept for [`FLUSH`], which encodes the gathers of all kept requests into one compute encoder, their
/// builds into one acceleration structure encoder and their exact BVHs as builder batches.
pub const DEFER: u32 = 16;
/// Encode what [`DEFER`]red requests of the command buffer `cmdbuf` kept.
pub const FLUSH: u32 = 9;
/// Encode the leaf directories [`ENCODE_LEAF`] requests with the [`DEFER`] flag kept for `cmdbuf`, in one encoder.
pub const FLUSH_LEAVES: u32 = 10;
/// `TARPON_RT_PREENCODE=2`: the encodes between [`PRE_BEGIN`] and [`PRE_END`] of one command buffer (`cmdbuf`)
/// are a pre-encode that keeps an undo journal. [`PRE_END`] answers `pad` 1 where the piece left deferred work
/// open (it cannot stand). [`PRE_ADOPT`] (the oldest outstanding one) keeps it and starts its timers;
/// [`PRE_ABORT`] (the newest outstanding one) undoes everything it changed and releases what it made.
pub const PRE_BEGIN: u32 = 11;
pub const PRE_END: u32 = 12;
pub const PRE_ADOPT: u32 = 13;
pub const PRE_ABORT: u32 = 14;
/// `flags` bit of [`ENCODE_TOP`] with [`EXACT`] (`TARPON_TLAS_BATCH=1`): the exact top-level build is kept for
/// [`FLUSH_TOPS`], which encodes all kept ones of the command buffer as one dispatch chain.
pub const TOP_DEFER: u32 = 32;
/// Encode the exact top-level builds [`TOP_DEFER`]red requests of the command buffer `cmdbuf` kept.
pub const FLUSH_TOPS: u32 = 15;
/// `flags` bit of [`ENCODE_TOP`] with [`EXACT`] (`TARPON_RT_EXACT_TOP_FLAT=1`): the exact top level is the header and
/// the instance nodes in instance order (4 dispatches), not the sorted tree (a top level of more than one instance
/// is always flat: the sorted tree is in Morton order, which the title's hit decode does not read).
pub const TOP_FLAT: u32 = 64;
/// `flags` bit of [`ENCODE_TOP`] (`TARPON_RT_RESIDENCY_SET=1`): the kept bottom levels are resident through one
/// persistent residency set (`rt_residency`), not a `useResources` list in the top level's encoder.
pub const RESIDENCY_SET: u32 = 128;
/// `flags` bit of [`ENCODE_TOP`] (`TARPON_RT_TLAS_REUSE=1`): the top level of a destination is built or refitted
/// into the structure the destination already has when it is big enough, not into a new allocation. Needs the
/// request's fence (the chain that orders the readers); without one the request allocates as before.
pub const TLAS_REUSE: u32 = 256;
/// `flags` bit of [`ENCODE_TOP`] (`TARPON_RT_TOP_KEPT_MAP=1`): the sorted table of the kept bottom levels the
/// conversion kernel reads, and the list for `useResources`, are persistent (`rt_kmap`), not made at each call.
pub const KEPT_MAP: u32 = 512;
/// `flags` bit of [`ENCODE`] and [`ENCODE_TOP`] (`TARPON_RT_SIZE_CACHE=1`): Metal's size queries are cached by
/// the layout of the descriptor (`rt_size`); a hit is used for sizing only.
pub const SIZE_CACHE: u32 = 1024;
/// `flags` bit of [`PRE_BEGIN`], [`ENCODE`] and [`ENCODE_TOP`] (`TARPON_RT_SWEEP_ONCE=1`): the flights are swept once
/// per piece (at [`PRE_BEGIN`] for a pre-encode, at the first request of a command buffer in place), not at every
/// request.
pub const SWEEP_ONCE: u32 = 2048;
/// `flags` bit of [`ENCODE_INSTANCES`] (`TARPON_RT_LEAF_KEPT_MAP=1`): the sorted table of the leaf directories the
/// instance-word kernel reads is persistent (`rt_kmap::DirMap`), not rebuilt (copied and sorted) at each call.
pub const LEAF_KEPT_MAP: u32 = 4096;

/// `flags` bit of [`ENCODE`] (`TARPON_RT_ALPHA`): each geometry carries the title's opaque flag (bit 0 of the job's
/// geometry word, `RtJob::pad`) in the Metal structure instead of all being opaque.
pub const ALPHA: u32 = 8;

/// The opaque flag of each geometry that has triangles, from the jobs' geometry words (`GeometryIndex << 8 | opaque`).
pub fn geometry_opacity(jobs: &[RtJob]) -> Vec<bool> {
    jobs.iter()
        .filter(|j| GatherJob::from(*j).triangles() > 0)
        .map(|j| j.pad & 1 != 0)
        .collect()
}

/// One geometry job as both sides lay it out (`tarpon_metal::RtJob`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RtJob {
    pub vertex_va: u64,
    pub index_va: u64,
    pub vertex_stride: u32,
    pub vertex_format: u32,
    pub vertex_count: u32,
    pub index_format: u32,
    pub index_count: u32,
    pub pad: u32,
    /// Title address of the geometry's 3x4 row-major transform, 0: none.
    pub transform_va: u64,
}

impl From<&RtJob> for GatherJob {
    fn from(j: &RtJob) -> GatherJob {
        GatherJob {
            vertex_va: j.vertex_va,
            vertex_stride: j.vertex_stride,
            vertex_format: j.vertex_format,
            vertex_count: j.vertex_count,
            index_format: j.index_format,
            index_va: j.index_va,
            index_count: j.index_count,
            transform_va: j.transform_va,
        }
    }
}

/// One request (`tarpon_metal::RtParams`, field for field).
#[repr(C)]
pub struct RtParams {
    pub op: u32,
    pub flags: u32,
    pub error: [u8; 256],
    /// In ([`INIT`]): `id<MTLDevice>`.
    pub device: u64,
    /// In ([`BUILD`]): `segment_count` triples (title address, length, GPU
    /// address) and the `arena_count` `id<MTLBuffer>`s they point into.
    pub segments: *const u64,
    pub segment_count: u32,
    pub arena_count: u32,
    pub arena: *const u64,
    /// In ([`BUILD`]): the geometry jobs; out: each job's status bits.
    pub jobs: *const RtJob,
    pub job_count: u32,
    pub budget_ms: u32,
    pub out_status: *mut u32,
    /// In ([`RELEASE`]); out ([`BUILD`]): the structure (0: none).
    pub structure: u64,
    /// Out ([`BUILD`]): its resource id, triangles and size.
    pub resource_id: u64,
    pub triangles: u64,
    pub size: u64,
    /// Out (all): 1 once ray tracing is off for the run.
    pub off: u32,
    pub pad: u32,
    /// Out ([`STATUS`], [`BUILD`]): structures built, geometry jobs left out.
    pub builds: u64,
    pub left_out: u64,
    /// In ([`ENCODE`]): the open `id<MTLCommandBuffer>` (no encoder open) and
    /// the `id<MTLFence>` that orders its encoders (0: none).
    pub cmdbuf: u64,
    pub fence: u64,
    /// In ([`ENCODE`]): the title's destination address of the build and, for an update
    /// (`flags & 2`), its source (0: the destination); 0 destination: not kept for refits.
    pub dest: u64,
    pub source: u64,
    /// Out ([`ENCODE_TOP`]): the 16-byte header buffer of the new top level
    /// (`id<MTLBuffer>` and its GPU address): its first qword is the structure's
    /// resource id, which is what the converter's shaders read through a heap entry.
    pub header: u64,
    pub header_va: u64,
    /// In ([`ENCODE_TOP`]): `slot_count` GPU addresses of heap entries to write the header's address
    /// at, on the GPU, after the build.
    pub slots: *const u64,
    pub slot_count: u32,
    pub pad2: u32,
}

struct Entry {
    // Field order is drop order: the structure goes before the buffers it was built from.
    blas: crate::rt::Blas,
    _gathered: Gathered,
}

/// A build encoded into a command buffer we do not own: kept (with the
/// command buffer, retained) until it completes, then its statuses are
/// counted and it is released (nothing traces it in the build-only mode).
struct Flying {
    enc: crate::rt_gather::Encoded,
    cmdbuf: Id,
    since: std::time::Instant,
    /// Structures replaced by this build, released when it is done.
    retired: Vec<Id>,
    /// Whether it was an update (a refit).
    update: bool,
    /// The pre-encode (its command buffer's handle) this flight belongs to until it is adopted, 0: none.
    /// Such a flight's command buffer is not committed, so it never times out and is never counted.
    spec: u64,
    /// Objects this encode made that no map entry holds (released if the pre-encode is aborted).
    created: Vec<Id>,
}

/// One deferred bottom-level request.
struct GroupItem {
    pr: crate::rt_gather::Prepared,
    arena: Vec<Id>,
    update: bool,
    retired: Vec<Id>,
    /// The exact BVH of this request: its destination, size, buffer, and the title's geometry words.
    exact: Option<(u64, u64, crate::rt_gpubuild::Dest, Vec<u32>)>,
}

/// The deferred requests of one command buffer.
struct Group {
    cmdbuf: Id,
    fence: Id,
    dests: std::collections::HashSet<u64>,
    items: Vec<GroupItem>,
}

/// The most memory of kept structures.
const KEPT_LIMIT: u64 = 1536 << 20;

/// A command buffer in flight longer than this has not run: ray tracing is
/// turned off (the GPU guard will have seen it too).
const FLIGHT_LIMIT: Duration = Duration::from_secs(5);

pub(crate) struct State {
    device: Id,
    queue: Id,
    pipes: Pipelines,
    fb: Fallback,
    live: HashMap<u64, Entry>,
    /// Builds encoded into command buffers that have not completed, or replaced ones
    /// whose command buffer has not.
    flying: Vec<Flying>,
    /// Deferred requests of one command buffer ([`DEFER`]) not yet encoded.
    group: Option<Group>,
    /// Leaf directories of deferred [`ENCODE_LEAF`] requests: (command buffer, fence, preparation, arena).
    leaf_defer: Vec<(Id, Id, crate::rt_leafmap::BlasPrep, Vec<Id>)>,
    /// `TARPON_TLAS_BATCH=1`: exact top-level builds kept for [`FLUSH_TOPS`].
    top_defer: Vec<PendingTop>,
    /// Batches encoded and the builds in them (for the log line).
    top_batches: [u64; 2],
    /// `TARPON_RT_REFIT_HASH=1`: per-destination input hashes on the GPU and the counts of equal ones.
    hashes: Option<(Id, Id)>,
    /// Requests encoded in groups and how many groups (for the log line).
    grouped: [u64; 2],
    /// The destination-keyed state: kept structures, the top levels (a few; a rebuild replaces) and their meta,
    /// the refit hash slots, the exact-seen set. Journaled (`TARPON_RT_PREENCODE=2`).
    led: Ledger,
    /// `TARPON_RT_RESIDENCY_SET`: the residency set of the kept bottom levels, made at the first request that
    /// asks for it ([`ensure_residency`]); once made it follows every change of the kept set, whatever the flag.
    res: Option<crate::rt_residency::RtResidency>,
    /// The set could not be made (or attached): the flag is ignored for good.
    res_failed: bool,
    /// Top levels encoded with the set, into a reused structure (a refit in place of them), and allocated.
    top_stats: [u64; 4],
    /// `TARPON_RT_SWEEP_ONCE`: the command buffer last swept for, and the sweeps done and skipped by the switch
    /// (its "fired" counter), and the instance-word calls that used the kept map.
    swept_for: u64,
    sweep_stats: [u64; 2],
    leaf_map_calls: u64,
    /// Outstanding pre-encodes (ended, not adopted or aborted), oldest first.
    txs: TxQueue,
    /// The command buffer of the pre-encode being recorded (between `PRE_BEGIN` and `PRE_END`).
    rec: Option<(u64, Counters)>,
    tops_refitted: u64,
    /// `TARPON_RT_EXACT_SKIP=1`: bottom levels (destinations) and top-level slots the candidate loop has read; the
    /// exact BVH is written only for these (a first read finds no leaf, the structure is built from the next frame).
    read_blas: std::collections::HashSet<u64>,
    read_slots: std::collections::HashSet<u32>,
    marks_polled: Option<std::time::Instant>,
    /// Destinations whose exact BVH was written once: only their LATER requests may be skipped (a structure built
    /// once and never again, like static geometry, must stay exact whatever the counters say).
    exact_skipped: [u64; 2],
    tops_built: u64,
    instances_built: u64,
    /// The leaf table of the candidate loop (made at the first request for it).
    leaf: Option<crate::rt_leafmap::LeafArena>,
    /// The exact BVH builder (`flags & EXACT`), made at its first request.
    exact: Option<crate::rt_exact::Exact>,
    refits: u64,
    refit_missing: u64,
    refit_other: u64,
    builds: u64,
    left_out: u64,
    /// Jobs counted by status bit (index = bit number) and the 256 MiB regions of the
    /// first unresolved address of each job, for the log line.
    bits: [u64; 8],
    regions: HashMap<u64, u64>,
    said: Option<std::time::Instant>,
    /// CPU microseconds of the encodes: buffers, descriptors and sizes / structure allocation / encoding.
    encode_us: [u64; 3],
    samples: u32,
}

// SAFETY: Metal objects are used from whichever thread calls, one at a time (the lock).
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// What a request answers before [`INIT`] made the state: the host (`tarpon-hle`) reads this text as "not ready",
/// never as a failure that turns ray tracing off. Every op that can reach the unix side before the first
/// in-place piece initialised it must either do nothing (the flushes: nothing is kept yet) or answer this.
pub const NOT_INITIALISED: &str = "ray tracing is not initialised";

/// Runs the request `p`.
///
/// # Safety
/// `p`'s pointers are live for the call and hold the counts they name.
pub unsafe fn run(p: &mut RtParams) -> Result<(), String> {
    let waited = crate::rt_ops::start();
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    crate::rt_ops::add(crate::rt_ops::LOCK_WAIT, waited);
    // SAFETY: by the caller.
    unsafe { run_in(&mut guard, p) }
}

/// [`run`] on the state `guard` (tests give a state of their own).
///
/// # Safety
/// As [`run`].
pub(crate) unsafe fn run_in(guard: &mut Option<State>, p: &mut RtParams) -> Result<(), String> {
    // SAFETY: by the caller.
    unsafe {
        match p.op {
            INIT => {
                if guard.is_some() {
                    return Ok(());
                }
                let device = p.device as Id;
                if device.is_null() || send!(device, c"supportsRaytracing"; -> u8) == 0 {
                    return Err("no ray-tracing Metal device".into());
                }
                let queue = send!(device, c"newCommandQueue"; -> Id);
                let pipes = Pipelines::new(device).map_err(|e| format!("{e:?}"))?;
                *guard = Some(State {
                    device,
                    queue,
                    pipes,
                    fb: Fallback::default(),
                    live: HashMap::new(),
                    flying: Vec::new(),
                    group: None,
                    leaf_defer: Vec::new(),
                    top_defer: Vec::new(),
                    top_batches: [0; 2],
                    hashes: None,
                    grouped: [0; 2],
                    led: Ledger::default(),
                    res: None,
                    res_failed: false,
                    top_stats: [0; 4],
                    swept_for: 0,
                    sweep_stats: [0; 2],
                    leaf_map_calls: 0,
                    txs: TxQueue::default(),
                    rec: None,
                    tops_refitted: 0,
                    read_blas: Default::default(),
                    read_slots: Default::default(),
                    marks_polled: None,
                    exact_skipped: [0; 2],
                    tops_built: 0,
                    instances_built: 0,
                    leaf: None,
                    exact: None,
                    refits: 0,
                    refit_missing: 0,
                    refit_other: 0,
                    builds: 0,
                    left_out: 0,
                    bits: [0; 8],
                    regions: HashMap::new(),
                    said: None,
                    encode_us: [0; 3],
                    samples: 0,
                });
                Ok(())
            }
            // Before `INIT` nothing is kept and nothing is recorded: the flushes and the status have nothing to
            // do, every other op is "not ready" (the host encodes the piece in place, which initialises).
            FLUSH | FLUSH_LEAVES | FLUSH_TOPS | STATUS if guard.is_none() => {
                p.off = 0;
                p.builds = 0;
                p.left_out = 0;
                Ok(())
            }
            op => {
                let st = guard.as_mut().ok_or(NOT_INITIALISED)?;
                let timer = crate::rt_ops::start();
                let r = request(st, op, p);
                crate::rt_ops::add(op as usize, timer);
                p.off = u32::from(st.fb.is_off());
                p.builds = st.builds;
                p.left_out = st.left_out;
                r
            }
        }
    }
}

/// An exact top-level build kept by [`TOP_DEFER`].
struct PendingTop {
    cmdbuf: Id,
    fence: Id,
    segments: Vec<(u64, u64, u64)>,
    arena: Vec<Id>,
    dest: u64,
    dest_size: u64,
    source: u64,
    count: u32,
}

/// Encodes the exact top-level builds kept so far, one batch per command buffer. Called before anything that
/// could change what they read (a bottom level's exact build) is encoded, and by [`FLUSH_TOPS`].
unsafe fn flush_tops(st: &mut State) -> Result<(), RtError> {
    let pending = std::mem::take(&mut st.top_defer);
    let mut at = 0;
    while at < pending.len() {
        let mut end = at;
        while end < pending.len() && pending[end].cmdbuf == pending[at].cmdbuf {
            end += 1;
        }
        let group = &pending[at..end];
        at = end;
        let mut segs: Vec<(u64, u64, u64)> = group.iter().flat_map(|t| t.segments.iter().copied()).collect();
        segs.sort_unstable();
        segs.dedup();
        let mut arena: Vec<Id> = Vec::new();
        for t in group {
            for &b in &t.arena {
                if !arena.contains(&b) {
                    arena.push(b);
                }
            }
        }
        let segments = Segments::new(segs)?;
        let tops: Vec<(u64, u64, u64, u32)> =
            group.iter().map(|t| (t.dest, t.dest_size, t.source, t.count)).collect();
        let ex = st.exact.as_mut().ok_or(RtError::Failed("exact".into()))?;
        // SAFETY: the command buffer is open (the host flushes before it closes it).
        unsafe { ex.encode_top_batch(group[0].cmdbuf, group[0].fence, &segments, &arena, &tops)? };
        st.top_batches[0] += 1;
        st.top_batches[1] += group.len() as u64;
    }
    Ok(())
}

unsafe fn request(st: &mut State, op: u32, p: &mut RtParams) -> Result<(), String> {
    // `SIZE_CACHE`, per request (so that `TARPON_AB` toggles it frame by frame).
    crate::rt_size::set_on(matches!(op, ENCODE | ENCODE_TOP) && p.flags & SIZE_CACHE != 0);
    // SAFETY: by the caller of `run`.
    unsafe {
        match op {
            FLUSH_TOPS => {
                let done = flush_tops(st);
                let _ = st.fb.guard(done);
                Ok(())
            }
            STATUS => {
                timed_sweep(st);
                report(st);
                Ok(())
            }
            ENCODE_TOP => {
                p.structure = 0;
                let dest_size = p.size;
                crate::rt_call_split::call();
                let _total = crate::rt_call_split::time(crate::rt_call_split::Part::Total);
                if st.top_defer.first().is_some_and(|t| t.cmdbuf != p.cmdbuf as Id) {
                    let done = flush_tops(st);
                    let _ = st.fb.guard(done);
                }
                {
                    let _t = crate::rt_call_split::time(crate::rt_call_split::Part::Sweep);
                    sweep_for_request(st, p);
                }
                let prep = crate::rt_call_split::time(crate::rt_call_split::Part::Prep);
                if st.fb.is_off() {
                    return Ok(());
                }
                let segs = std::slice::from_raw_parts(p.segments, p.segment_count as usize * 3);
                let list = segs.chunks(3).map(|c| (c[0], c[1], c[2])).collect();
                let arena: Vec<Id> = std::slice::from_raw_parts(p.arena, p.arena_count as usize)
                    .iter()
                    .map(|&a| a as Id)
                    .collect();
                let slots: &[u64] = if p.slots.is_null() {
                    &[]
                } else {
                    std::slice::from_raw_parts(p.slots, p.slot_count as usize)
                };
                let mut clock = crate::rt_split::start();
                let cmdbuf = p.cmdbuf as Id;
                // `KEPT_MAP`: the persistent table (made now from the kept set the first time, then it follows it).
                let kmap_buf = if p.flags & KEPT_MAP != 0 {
                    let device = st.device;
                    st.led.kmap_enable().buffer(device)
                } else {
                    std::ptr::null_mut()
                };
                crate::rt_split::lap(crate::rt_split::T_KMAP, &mut clock);
                let map: Vec<(u64, u64)> = if kmap_buf.is_null() {
                    st.led.kept().iter().map(|(va, k)| (*va, k.resource_id)).collect()
                } else {
                    Vec::new()
                };
                // `RESIDENCY_SET`: the kept bottom levels are resident through the set, not a list in the encoder.
                let use_set = p.flags & RESIDENCY_SET != 0 && ensure_residency(st, cmdbuf);
                let resident_made: Vec<Id>;
                let resident: &[Id] = if use_set {
                    &[]
                } else if !kmap_buf.is_null() {
                    st.led.kmap().map_or(&[][..], |m| m.structures())
                } else {
                    resident_made = st.led.kept().values().map(|k| k.structure).collect();
                    &resident_made
                };
                crate::rt_split::lap(crate::rt_split::T_VEC, &mut clock);
                // `TLAS_REUSE`: build into the structure this destination has (needs the chain fence, which orders
                // every reader of it before this build and after it).
                let reuse = if p.flags & TLAS_REUSE != 0 && p.fence != 0 {
                    match st.led.tops().get(&p.dest).filter(|_| p.dest != 0) {
                        Some(&(structure, size, header)) => TopReuse { structure, size, header, round: true, map_buf: kmap_buf },
                        None => TopReuse { round: true, map_buf: kmap_buf, ..TopReuse::default() },
                    }
                } else {
                    TopReuse { map_buf: kmap_buf, ..TopReuse::default() }
                };
                // A refit (Metal keeps the tree and follows moved instances and changed bottom levels) of the
                // structure this destination holds, while the instance count is the same; a full build every
                // `TOP_REBUILD_EVERY` frames keeps the tree's quality.
                let (refit_of, streak) = match (st.led.tops().get(&p.dest), st.led.top_meta().get(&p.dest)) {
                    (Some(&(old, _, _)), Some(&(n, streak)))
                        if top_refit_enabled() && n == p.job_count && streak < TOP_REBUILD_EVERY =>
                    {
                        (Some(old), streak + 1)
                    }
                    _ => (None, 0),
                };
                drop(prep);
                let gather = crate::rt_call_split::time(crate::rt_call_split::Part::Gather);
                let encoded = Segments::new(list).and_then(|segments| {
                    crate::rt_gather::encode_top_with(
                        &st.pipes,
                        st.device,
                        cmdbuf,
                        p.fence as Id,
                        &segments,
                        &arena,
                        p.source,
                        p.job_count,
                        &map,
                        resident,
                        slots,
                        refit_of,
                        &reuse,
                    )
                });
                drop(gather);
                let Some(enc) = st.fb.guard(encoded) else {
                    return Ok(());
                };
                if p.flags & EXACT != 0 {
                    let _exact = crate::rt_call_split::time(crate::rt_call_split::Part::Exact);
                    let done = exact_top(st, p, &arena, dest_size, p.flags & TOP_DEFER != 0, p.flags & TOP_FLAT != 0);
                    if st.fb.guard(done).is_none() {
                        return Ok(());
                    }
                }
                let _tail = crate::rt_call_split::time(crate::rt_call_split::Part::Tail);
                p.structure = enc.structure as u64;
                p.triangles = enc.triangles;
                p.size = enc.size;
                st.tops_built += 1;
                if refit_of.is_some() {
                    st.tops_refitted += 1;
                }
                st.top_stats[0] += u64::from(use_set);
                st.top_stats[1] += u64::from(enc.reused);
                st.top_stats[2] += u64::from(enc.reused && refit_of.is_some());
                st.top_stats[3] += u64::from(!enc.reused);
                if p.dest != 0 {
                    st.led.top_meta_insert(p.dest, (p.job_count, streak));
                }
                st.instances_built += enc.triangles;
                for k in 0..3 {
                    st.encode_us[k] += enc.micros[k];
                }
                let mut retired = Vec::new();
                let (header, id) = (enc.header, crate::rt_gather::resource_id(enc.structure));
                p.header = header as u64;
                p.header_va = enc.header_va;
                p.resource_id = id;
                if p.dest != 0 {
                    if let Some((old, _, old_header)) =
                        st.led.top_insert(p.dest, (enc.structure, enc.alloc, header))
                    {
                        // A reused structure and header are the new ones too: nothing was replaced.
                        if old != enc.structure {
                            retired.push(old);
                        }
                        if old_header != header {
                            retired.push(old_header);
                        }
                    }
                } else {
                    retired.push(header);
                }
                send!(cmdbuf, c"retain"; -> Id);
                // A top level without a destination is held by nothing: an abort releases it.
                let created = if p.dest == 0 { vec![enc.structure, header] } else { Vec::new() };
                st.flying.push(Flying {
                    enc,
                    cmdbuf,
                    since: std::time::Instant::now(),
                    retired,
                    update: false,
                    spec: crate::rt_journal::recording(),
                    created,
                });
                Ok(())
            }
            ENCODE => {
                p.structure = 0;
                let dest_size = p.size;
                if !st.top_defer.is_empty() {
                    // A bottom level written now must not be seen by a top level that came before it.
                    let done = flush_tops(st);
                    let _ = st.fb.guard(done);
                }
                sweep_for_request(st, p);
                report(st);
                if st.fb.is_off() {
                    return Ok(());
                }
                let segs = std::slice::from_raw_parts(p.segments, p.segment_count as usize * 3);
                let list = segs.chunks(3).map(|c| (c[0], c[1], c[2])).collect();
                let arena: Vec<Id> = std::slice::from_raw_parts(p.arena, p.arena_count as usize)
                    .iter()
                    .map(|&a| a as Id)
                    .collect();
                let jobs: Vec<GatherJob> = std::slice::from_raw_parts(p.jobs, p.job_count as usize)
                    .iter()
                    .map(GatherJob::from)
                    .collect();
                let cmdbuf = p.cmdbuf as Id;
                // A refit needs the structure this destination was built into, and the same
                // geometry shape (Metal checks nothing here: a mismatch must never reach it).
                let signature: Vec<u32> = jobs
                    .iter()
                    .map(GatherJob::triangles)
                    .filter(|&t| t > 0)
                    .collect();
                let update = p.flags & 2 != 0;
                let mut refit_of: Id = std::ptr::null_mut();
                if update {
                    if p.source != 0 && p.source != p.dest {
                        st.refit_other += 1;
                        return Ok(());
                    }
                    match st.led.kept().get(&p.dest) {
                        Some(k) if k.signature == signature => refit_of = k.structure,
                        _ => {
                            st.refit_missing += 1;
                            return Ok(());
                        }
                    }
                }
                // `ALPHA`: the title's own opaque flag per geometry (bit 0 of the job's geometry word).
                let per_geometry = (p.flags & ALPHA != 0).then(|| {
                    geometry_opacity(std::slice::from_raw_parts(p.jobs, p.job_count as usize))
                });
                if p.flags & DEFER != 0 && p.fence != 0 {
                    return defer_build(st, p, list, arena, &jobs, signature, update, refit_of, dest_size, per_geometry.as_deref());
                }
                let encoded = Segments::new(list).and_then(|segments| {
                    crate::rt_gather::encode_build_opacity(
                        &st.pipes,
                        st.device,
                        cmdbuf,
                        p.fence as Id,
                        &segments,
                        &arena,
                        &jobs,
                        p.flags & 1 != 0,
                        per_geometry.as_deref(),
                        refit_of,
                    )
                });
                let Some(mut enc) = st.fb.guard(encoded) else {
                    return Ok(());
                };
                if p.flags & EXACT != 0 {
                    let pads: Vec<u32> = std::slice::from_raw_parts(p.jobs, p.job_count as usize)
                        .iter()
                        .filter(|j| GatherJob::from(*j).triangles() > 0)
                        .map(|j| j.pad)
                        .collect();
                    let done = exact_bottom(st, p, &arena, &enc, &pads, update, dest_size);
                    if st.fb.guard(done).is_none() {
                        return Ok(());
                    }
                }
                let mut retired = Vec::new();
                if !refit_of.is_null() {
                    st.refits += 1;
                } else if p.dest != 0 && st.led.kept_bytes() + enc.size <= KEPT_LIMIT {
                    // The structure stays for refits; the one it replaces goes when this command buffer is done.
                    enc.owns = false;
                    let k = Kept {
                        structure: enc.structure,
                        resource_id: crate::rt_gather::resource_id(enc.structure),
                        signature,
                        size: enc.size,
                    };
                    let kept_structure = k.structure;
                    if let Some(old) = st.led.kept_insert(p.dest, k) {
                        retired.push(old.structure);
                    }
                    res_add(st, kept_structure);
                }
                p.structure = enc.structure as u64;
                p.resource_id = crate::rt_gather::resource_id(enc.structure);
                p.triangles = enc.triangles;
                p.size = enc.size;
                st.builds += 1;
                for k in 0..3 {
                    st.encode_us[k] += enc.micros[k];
                }
                // The command buffer outlives its owner's use of it here.
                send!(cmdbuf, c"retain"; -> Id);
                st.flying.push(Flying {
                    enc,
                    cmdbuf,
                    since: std::time::Instant::now(),
                    retired,
                    update,
                    spec: crate::rt_journal::recording(),
                    created: Vec::new(),
                });
                Ok(())
            }
            PRE_BEGIN | PRE_END | PRE_ADOPT | PRE_ABORT => pre_op(st, op, p),
            FLUSH_LEAVES => {
                p.header = 0;
                let pending = std::mem::take(&mut st.leaf_defer);
                if let (Some(a), Some(first)) = (st.leaf.as_mut(), pending.first()) {
                    let (cmdbuf, fence) = (first.0, first.1);
                    let mut seen = std::collections::HashSet::new();
                    let mut union = Vec::new();
                    let mut preps = Vec::new();
                    for (_, _, prep, ar) in pending {
                        union.extend(ar.into_iter().filter(|b| seen.insert(*b as usize)));
                        preps.push(prep);
                    }
                    a.encode_blas_many(cmdbuf, fence, &union, preps);
                    let (va, size, buf) = a.binding();
                    p.header = buf as u64;
                    p.header_va = va;
                    p.size = size;
                }
                Ok(())
            }
            FLUSH => {
                p.structure = 0;
                if !st.top_defer.is_empty() {
                    let done = flush_tops(st);
                    let _ = st.fb.guard(done);
                }
                let done = flush_group(st);
                let _ = st.fb.guard(done);
                // The last published acceleration structure GPU time per second, for the HUD row: (wall, sum) in
                // microseconds per second and the command buffers per second x 100.
                use std::sync::atomic::Ordering::Relaxed;
                p.resource_id = crate::rt_stage::AS_LAST[0].load(Relaxed);
                p.triangles = crate::rt_stage::AS_LAST[1].load(Relaxed);
                p.size = crate::rt_stage::AS_LAST[2].load(Relaxed);
                Ok(())
            }
            ENCODE_LEAF | ENCODE_INSTANCES => {
                p.header = 0;
                // `SWEEP_ONCE`: the leaf table's flights were swept with the piece's (`sweep`).
                let skip_sweep = p.flags & SWEEP_ONCE != 0 && p.cmdbuf != 0 && st.swept_for == p.cmdbuf;
                if skip_sweep {
                    st.sweep_stats[1] += 1;
                } else if let Some(a) = st.leaf.as_mut() {
                    if !a.sweep() {
                        st.fb
                            .turn_off(RtError::Timeout("a leaf table command buffer did not run"));
                    }
                }
                if st.fb.is_off() {
                    return Ok(());
                }
                let segs: &[u64] = if p.segments.is_null() || p.segment_count == 0 {
                    &[]
                } else {
                    std::slice::from_raw_parts(p.segments, p.segment_count as usize * 3)
                };
                let list = segs.chunks(3).map(|c| (c[0], c[1], c[2])).collect();
                let arena: Vec<Id> = if p.arena.is_null() || p.arena_count == 0 {
                    Vec::new()
                } else {
                    std::slice::from_raw_parts(p.arena, p.arena_count as usize)
                        .iter()
                        .map(|&a| a as Id)
                        .collect()
                };
                if st.leaf.is_none() {
                    match crate::rt_leafmap::LeafArena::new(st.device) {
                        Ok(a) => st.leaf = Some(a),
                        Err(e) => {
                            st.fb.turn_off(e);
                            return Ok(());
                        }
                    }
                }
                let device = st.device;
                let cmdbuf = p.cmdbuf as Id;
                let fence = p.fence as Id;
                let a = st.leaf.as_mut().ok_or("no leaf arena")?;
                if op == ENCODE_INSTANCES && p.flags & LEAF_KEPT_MAP != 0 {
                    st.leaf_map_calls += 1;
                }
                let defer_leaf = op == ENCODE_LEAF && p.flags & DEFER != 0 && fence as u64 != 0;
                let mut deferred = None;
                let done = Segments::new(list).and_then(|segments| {
                    if op == ENCODE_LEAF {
                        let counts: Vec<u32> =
                            std::slice::from_raw_parts(p.jobs, p.job_count as usize)
                                .iter()
                                .map(|j| GatherJob::from(j).triangles())
                                .collect();
                        let leaves = counts.iter().sum::<u32>().max(1);
                        if defer_leaf {
                            let prep = a.prepare_blas(device, &segments, p.dest, leaves, &counts)?;
                            deferred = Some((prep, arena.clone()));
                            return Ok(());
                        }
                        a.encode_blas(
                            device, cmdbuf, fence, &segments, &arena, p.dest, leaves, &counts,
                        )
                    } else {
                        let slots: &[u64] = if p.slots.is_null() {
                            &[]
                        } else {
                            std::slice::from_raw_parts(p.slots, p.slot_count as usize)
                        };
                        a.encode_instances(
                            device,
                            cmdbuf,
                            fence,
                            &segments,
                            &arena,
                            p.source,
                            p.job_count,
                            // The slot the host placed the structure in (`pad2 - 1`, `rtslots::insert`).
                            p.pad2.wrapping_sub(1),
                            tarpon_shader::rtslots::key_of(p.dest),
                            slots,
                            p.flags & LEAF_KEPT_MAP != 0,
                        )
                    }
                });
                if let Some((prep, ar)) = deferred.take() {
                    st.leaf_defer.push((cmdbuf, fence, prep, ar));
                }
                if st.fb.guard(done).is_some() {
                    let (va, size, buf) = a.binding();
                    p.header = buf as u64;
                    p.header_va = va;
                    p.size = size;
                }
                Ok(())
            }
            RELEASE => {
                st.live.remove(&p.structure);
                Ok(())
            }
            BUILD => {
                p.structure = 0;
                if st.fb.is_off() {
                    return Ok(());
                }
                let segs = std::slice::from_raw_parts(p.segments, p.segment_count as usize * 3);
                let list = segs.chunks(3).map(|c| (c[0], c[1], c[2])).collect();
                let arena: Vec<Id> = std::slice::from_raw_parts(p.arena, p.arena_count as usize)
                    .iter()
                    .map(|&a| a as Id)
                    .collect();
                let jobs: Vec<GatherJob> = std::slice::from_raw_parts(p.jobs, p.job_count as usize)
                    .iter()
                    .map(GatherJob::from)
                    .collect();
                let budget = Duration::from_millis(u64::from(p.budget_ms.max(1)));
                let built = Segments::new(list).and_then(|segments| {
                    let g = gather(
                        &st.pipes, st.device, st.queue, &segments, &arena, &jobs, budget,
                    )?;
                    let blas = build_gathered(st.device, st.queue, &g, p.flags & 1 != 0, budget);
                    Ok((g, blas))
                });
                // A timeout or Metal failure turns ray tracing off; bad geometry does not.
                let Some((g, blas)) = st.fb.guard(built) else {
                    return Ok(());
                };
                if !p.out_status.is_null() {
                    for (i, s) in g.status.iter().enumerate() {
                        *p.out_status.add(i) = *s;
                    }
                }
                st.left_out += (0..jobs.len()).filter(|&i| !g.good(i)).count() as u64;
                let Some(blas) = st.fb.guard(blas) else {
                    return Ok(());
                };
                p.structure = blas.structure as u64;
                p.resource_id = crate::rt_gather::resource_id(blas.structure);
                p.triangles = blas.triangles;
                p.size = blas.size;
                st.builds += 1;
                st.live.insert(p.structure, Entry { blas, _gathered: g });
                Ok(())
            }
            op => Err(format!("no ray-tracing request {op}")),
        }
    }
}


/// The statistics an encode adds, in the order `rt_journal::Counters` has them.
fn counters(st: &State) -> Counters {
    let c: Counters = [
        st.builds,
        st.refits,
        st.refit_missing,
        st.refit_other,
        st.tops_built,
        st.tops_refitted,
        st.instances_built,
        st.grouped[0],
        st.grouped[1],
        st.encode_us[0],
        st.encode_us[1],
        st.encode_us[2],
        st.exact_skipped[0],
        st.exact_skipped[1],
    ];
    debug_assert_eq!(c.len(), COUNTERS);
    c
}

fn set_counters(st: &mut State, c: &Counters) {
    st.builds = c[0];
    st.refits = c[1];
    st.refit_missing = c[2];
    st.refit_other = c[3];
    st.tops_built = c[4];
    st.tops_refitted = c[5];
    st.instances_built = c[6];
    st.grouped = [c[7], c[8]];
    st.encode_us = [c[9], c[10], c[11]];
    st.exact_skipped = [c[12], c[13]];
}

/// `PRE_BEGIN`, `PRE_END`, `PRE_ADOPT` and `PRE_ABORT` of the command buffer `p.cmdbuf`.
unsafe fn pre_op(st: &mut State, op: u32, p: &mut RtParams) -> Result<(), String> {
    let id = p.cmdbuf;
    if id == 0 {
        return Err("a pre-encode needs its command buffer".into());
    }
    match op {
        PRE_BEGIN => {
            if st.rec.is_some() {
                return Err("a pre-encode is already being recorded".into());
            }
            if st.txs.contains(id) {
                return Err("this command buffer has an outstanding pre-encode".into());
            }
            // `SWEEP_ONCE`: this piece's one sweep (its requests skip theirs).
            if p.flags & SWEEP_ONCE != 0 {
                st.swept_for = id;
                st.sweep_stats[0] += 1;
                // SAFETY: by the caller.
                unsafe { timed_sweep(st) };
            }
            // Exact top-level builds a piece before this one kept (`TARPON_TLAS_BATCH`; its flush normally came
            // already) are encoded now, outside the recording: they are not this pre-encode's to undo.
            if !st.top_defer.is_empty() {
                // SAFETY: the host flushes before it closes a command buffer; ours are open.
                let done = unsafe { flush_tops(st) };
                let _ = st.fb.guard(done);
            }
            st.rec = Some((id, counters(st)));
            st.led.begin();
            if let Some(e) = st.exact.as_mut() {
                e.begin_spec();
            }
            if let Some(a) = st.leaf.as_mut() {
                a.begin_spec();
            }
            crate::rt_journal::set_recording(id);
            Ok(())
        }
        PRE_END => {
            let Some((rid, before)) = st.rec.take().filter(|(r, _)| *r == id) else {
                return Err("no pre-encode of this command buffer is being recorded".into());
            };
            crate::rt_journal::set_recording(0);
            st.swept_for = 0;
            let undos = st.led.end();
            if let Some(e) = st.exact.as_mut() {
                e.end_spec(rid);
            }
            if let Some(a) = st.leaf.as_mut() {
                a.end_spec(rid);
            }
            let delta = crate::rt_journal::delta(&before, &counters(st));
            // Deferred work left open (a group not flushed, leaf directories or top levels not encoded) belongs to nobody
            // once the piece is over: the piece cannot stand.
            let dirty = st.group.is_some() || !st.leaf_defer.is_empty() || !st.top_defer.is_empty();
            p.pad = u32::from(dirty);
            p.triangles = undos.len() as u64;
            st.txs.push(Tx { id, undos, delta, dirty });
            Ok(())
        }
        PRE_ADOPT => {
            st.txs.adopt(id)?;
            for f in st.flying.iter_mut().filter(|f| f.spec == id) {
                f.spec = 0;
                f.since = std::time::Instant::now();
            }
            if let Some(e) = st.exact.as_mut() {
                e.adopt(id);
            }
            if let Some(a) = st.leaf.as_mut() {
                a.adopt(id);
            }
            Ok(())
        }
        _ => {
            // PRE_ABORT: the newest outstanding one.
            if st.rec.is_some() {
                return Err("a pre-encode is being recorded".into());
            }
            let tx = st.txs.abort(id)?;
            // SAFETY: the pre-encode's command buffer was never committed; its flights and objects are ours.
            unsafe { abort(st, tx) };
            Ok(())
        }
    }
}

/// Undoes the pre-encode `tx` (see [`PRE_ABORT`]).
unsafe fn abort(st: &mut State, tx: Tx) {
    let id = tx.id;
    // SAFETY: by the caller.
    unsafe {
        if tx.dirty {
            // Whatever the piece left deferred was prepared for this command buffer.
            if let Some(g) = st.group.take() {
                for it in g.items {
                    it.pr.enc.release();
                }
            }
            for (_, _, prep, _) in std::mem::take(&mut st.leaf_defer) {
                crate::rt_leafmap::LeafArena::drop_prepared(prep);
            }
            // Exact top-level builds kept for `FLUSH_TOPS` own nothing (plain addresses): dropping them is the undo.
            st.top_defer.clear();
        }
        let mut i = st.flying.len();
        while i > 0 {
            i -= 1;
            if st.flying[i].spec != id {
                continue;
            }
            let f = st.flying.remove(i);
            send!(f.cmdbuf, c"release"; -> ());
            // Not `f.retired`: the structures this encode replaced are live again.
            f.enc.release();
            release_structures(st, &f.created);
        }
        if let Some(e) = st.exact.as_mut() {
            e.abort(id);
        }
        if let Some(a) = st.leaf.as_mut() {
            a.abort(id);
        }
        // The timing references to the command buffer (it will never complete).
        crate::rt_stage::forget(id as Id);
        let dropped = st.led.undo(tx.undos);
        let ids: Vec<Id> = dropped.structures.iter().chain(&dropped.headers).map(|&a| a as Id).collect();
        release_structures(st, &ids);
    }
    let mut c = counters(st);
    crate::rt_journal::subtract(&mut c, &tx.delta);
    set_counters(st, &c);
}

/// [`DEFER`]: prepares the request and keeps its GPU work in the group of its command buffer (flushed first when
/// the buffer or the destination repeats: a refit follows the build of its destination, not shares an encoder
/// with it). Does what `ENCODE` does after encoding, so the caller sees the same outputs.
#[allow(clippy::too_many_arguments)]
unsafe fn defer_build(
    st: &mut State,
    p: &mut RtParams,
    list: Vec<(u64, u64, u64)>,
    arena: Vec<Id>,
    jobs: &[GatherJob],
    signature: Vec<u32>,
    update: bool,
    refit_of: Id,
    dest_size: u64,
    per_geometry: Option<&[bool]>,
) -> Result<(), String> {
    unsafe {
        let cmdbuf = p.cmdbuf as Id;
        let fence = p.fence as Id;
        if st
            .group
            .as_ref()
            .is_some_and(|g| g.cmdbuf != cmdbuf || g.fence != fence || (p.dest != 0 && g.dests.contains(&p.dest)))
        {
            let done = flush_group(st);
            if st.fb.guard(done).is_none() {
                return Ok(());
            }
        }
        let segments = match Segments::new(list) {
            Ok(s) => s,
            Err(e) => {
                let _: Option<()> = st.fb.guard(Err(e));
                return Ok(());
            }
        };
        let prepared = crate::rt_gather::prepare_build(
            st.device,
            fence,
            &segments,
            jobs,
            p.flags & 1 != 0,
            per_geometry,
            refit_of,
            true,
        );
        let Some(mut pr) = st.fb.guard(prepared) else {
            return Ok(());
        };
        if update && refit_hash() {
            if st.hashes.is_none() {
                let mk = |n: u64| {
                    let b = send!(st.device, c"newBufferWithLength:options:", n => u64, 0u64 => u64; -> Id);
                    if !b.is_null() {
                        std::ptr::write_bytes(send!(b, c"contents"; -> *mut u8), 0, n as usize);
                    }
                    b
                };
                let (cur, stats) = (mk(HASH_SLOTS as u64 * 16), mk(16));
                if !cur.is_null() && !stats.is_null() {
                    st.hashes = Some((cur, stats));
                }
            }
            let slot = st.led.hash_slot(p.dest);
            if let (Some((cur, stats)), true) = (st.hashes, slot < HASH_SLOTS) {
                pr.hash = Some((cur, stats, slot));
            }
        }
        // The exact BVH of this request, decided as the immediate form does.
        let mut exact = None;
        if p.flags & EXACT != 0 && p.dest != 0 && dest_size != 0 {
            poll_marks(st);
            if exact_skip() && !st.read_blas.contains(&p.dest) && !st.led.exact_seen_insert(p.dest) {
                st.exact_skipped[0] += 1;
            } else if pr.enc.gathered.is_some() {
                let pads: Vec<u32> = std::slice::from_raw_parts(p.jobs, p.job_count as usize)
                    .iter()
                    .filter(|j| GatherJob::from(*j).triangles() > 0)
                    .map(|j| j.pad)
                    .collect();
                if pads.len() != pr.enc.job_info.len() {
                    st.fb.turn_off(RtError::Failed("exact BVH: job words do not match".into()));
                    return Ok(());
                }
                let target = segments
                    .resolve(p.dest, dest_size)
                    .and_then(|gpu| crate::rt_exact::locate(&arena, gpu, dest_size));
                match target {
                    Some((buffer, offset)) => {
                        exact = Some((
                            p.dest,
                            dest_size,
                            crate::rt_gpubuild::Dest {
                                buffer,
                                offset,
                                size: dest_size,
                            },
                            pads,
                        ));
                    }
                    None => {
                        st.fb.turn_off(RtError::Unsupported(
                            "exact BVH destination not in a buffer".into(),
                        ));
                        return Ok(());
                    }
                }
            }
        }
        let mut retired = Vec::new();
        if !refit_of.is_null() {
            st.refits += 1;
        } else if p.dest != 0 && st.led.kept_bytes() + pr.enc.size <= KEPT_LIMIT {
            pr.enc.owns = false;
            let k = Kept {
                structure: pr.enc.structure,
                resource_id: crate::rt_gather::resource_id(pr.enc.structure),
                signature,
                size: pr.enc.size,
            };
            let kept_structure = k.structure;
            if let Some(old) = st.led.kept_insert(p.dest, k) {
                retired.push(old.structure);
            }
            res_add(st, kept_structure);
        }
        p.structure = pr.enc.structure as u64;
        p.resource_id = crate::rt_gather::resource_id(pr.enc.structure);
        p.triangles = pr.enc.triangles;
        p.size = pr.enc.size;
        st.builds += 1;
        for k in 0..3 {
            st.encode_us[k] += pr.enc.micros[k];
        }
        let g = st.group.get_or_insert_with(|| Group {
            cmdbuf,
            fence,
            dests: Default::default(),
            items: Vec::new(),
        });
        if p.dest != 0 {
            g.dests.insert(p.dest);
        }
        g.items.push(GroupItem {
            pr,
            arena,
            update,
            retired,
            exact,
        });
        Ok(())
    }
}

/// Encodes the deferred requests: every gather in one compute encoder, every build or refit in one acceleration
/// structure encoder, then the exact BVHs as builder batches.
unsafe fn flush_group(st: &mut State) -> Result<(), RtError> {
    let Some(g) = st.group.take() else {
        return Ok(());
    };
    if g.items.is_empty() {
        return Ok(());
    }
    // SAFETY: the command buffer is open with no encoder (the caller's contract of `ENCODE`); the prepared
    // buffers live until it completes (the flights below).
    unsafe {
        let (cmdbuf, fence) = (g.cmdbuf, g.fence);
        let t0 = std::time::Instant::now();
        let enc = crate::rt_stage::compute(cmdbuf, "group gather");
        crate::rt_gather::fence_wait(enc, fence);
        // The resources the gathers read, declared once for the encoder (not once per dispatch of every request).
        let mut seen = std::collections::HashSet::new();
        let union: Vec<Id> = g
            .items
            .iter()
            .flat_map(|it| it.arena.iter().copied())
            .filter(|b| seen.insert(*b as usize))
            .collect();
        crate::rt_gather::use_arena(enc, &union);
        for it in &g.items {
            crate::rt_gather::encode_gather(enc, &st.pipes, None, &it.pr);
        }
        crate::rt_gather::fence_update(enc, fence);
        send!(enc, c"endEncoding"; -> ());
        let enc = crate::rt_stage::accel(cmdbuf, "group Metal BLAS build/refit");
        crate::rt_gather::fence_wait(enc, fence);
        for it in &g.items {
            crate::rt_gather::encode_as(enc, &it.pr);
        }
        crate::rt_gather::fence_update(enc, fence);
        send!(enc, c"endEncoding"; -> ());
        st.encode_us[2] += t0.elapsed().as_micros() as u64;
        st.grouped[0] += g.items.len() as u64;
        st.grouped[1] += 1;
        // The exact BVHs.
        let mut result = Ok(());
        {
            let list: Vec<crate::rt_exact::BottomItem> = g
                .items
                .iter()
                .filter_map(|it| {
                    let (dest, dest_size, target, pads) = it.exact.as_ref()?;
                    let (vertices, indices, transforms, places) = it.pr.enc.gathered.as_ref()?;
                    Some(crate::rt_exact::BottomItem {
                        dest: *dest,
                        dest_size: *dest_size,
                        update: it.update,
                        jobs: &it.pr.enc.job_info,
                        places,
                        geometry: pads,
                        vertices: *vertices,
                        indices: *indices,
                        transforms: *transforms,
                        target: *target,
                    })
                })
                .collect();
            if !list.is_empty() {
                if st.exact.is_none() {
                    match crate::rt_exact::Exact::new(st.device, st.queue) {
                        Ok(e) => st.exact = Some(e),
                        Err(e) => result = Err(e),
                    }
                }
                if result.is_ok() {
                    if let Some(ex) = st.exact.as_mut() {
                        result = ex.encode_bottoms(cmdbuf, fence, &list);
                    }
                }
            }
        }
        for it in g.items {
            send!(cmdbuf, c"retain"; -> Id);
            st.flying.push(Flying {
                enc: it.pr.enc,
                cmdbuf,
                since: std::time::Instant::now(),
                retired: it.retired,
                update: it.update,
                spec: crate::rt_journal::recording(),
                created: Vec::new(),
            });
        }
        result
    }
}

/// `TARPON_RT_REFIT_HASH=1` (diagnostics, with `TARPON_RT_GROUP=1`): a GPU hash of every refit's gathered input,
/// compared with the previous refit of the same destination; the census says how many refits had an identical input.
fn refit_hash() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_RT_REFIT_HASH").is_ok_and(|v| v.trim() == "1"))
}

const HASH_SLOTS: u32 = 4096;

/// `TARPON_RT_EXACT_SKIP=1`: the exact BVH only for what the candidate loop reads.
fn exact_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_RT_EXACT_SKIP").is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0"))
}

/// Reads the candidate loop's read marks at most 4 times a second and logs what is newly read.
fn poll_marks(st: &mut State) {
    if !tarpon_shader::rtslots::read_count()
        || st
            .marks_polled
            .is_some_and(|t| t.elapsed() < Duration::from_millis(250))
    {
        return;
    }
    st.marks_polled = Some(std::time::Instant::now());
    let Some(a) = st.leaf.as_ref() else { return };
    // SAFETY: the arena is live.
    let (blas, slots) = unsafe { a.read_marks() };
    let (nb, ns) = (blas.len(), slots.len());
    let fresh_b = blas.iter().filter(|v| st.read_blas.insert(**v)).count();
    let fresh_s = slots.iter().filter(|v| st.read_slots.insert(**v)).count();
    if fresh_b + fresh_s > 0 {
        eprintln!(
            "tarponmsc rt: read marks: {nb} of {} bottom levels and {ns} top-level slots read by candidate hits ({fresh_b} + {fresh_s} new); exact BVH skipped so far: {} bottom, {} top",
            a.directories(),
            st.exact_skipped[0],
            st.exact_skipped[1]
        );
    }
}

/// The exact BVH of a bottom-level request whose Metal build was just encoded.
unsafe fn exact_bottom(
    st: &mut State,
    p: &RtParams,
    arena: &[Id],
    enc: &crate::rt_gather::Encoded,
    pads: &[u32],
    update: bool,
    dest_size: u64,
) -> Result<(), RtError> {
    if p.dest == 0 || dest_size == 0 {
        return Ok(());
    }
    poll_marks(st);
    if exact_skip() && !st.read_blas.contains(&p.dest) && !st.led.exact_seen_insert(p.dest) {
        st.exact_skipped[0] += 1;
        return Ok(());
    }
    let Some((vertices, indices, transforms, places)) = enc.gathered.as_ref() else {
        return Ok(());
    };
    if pads.len() != enc.job_info.len() {
        return Err(RtError::Failed("exact BVH: job words do not match".into()));
    }
    if st.exact.is_none() {
        // SAFETY: our live device and queue.
        st.exact = Some(unsafe { crate::rt_exact::Exact::new(st.device, st.queue)? });
    }
    // SAFETY: by the caller of `request`.
    let segs = unsafe { std::slice::from_raw_parts(p.segments, p.segment_count as usize * 3) };
    let segments = Segments::new(segs.chunks(3).map(|c| (c[0], c[1], c[2])).collect())?;
    let ex = st.exact.as_mut().ok_or(RtError::Failed("exact".into()))?;
    if ex.leaves_only() {
        let gpu = segments
            .resolve(p.dest, dest_size)
            .ok_or_else(|| RtError::Unsupported("exact BVH destination not in memory".into()))?;
        // SAFETY: arena buffers are live.
        let (buffer, offset) = unsafe { crate::rt_exact::locate(arena, gpu, dest_size) }
            .ok_or_else(|| RtError::Unsupported("exact BVH destination not in a buffer".into()))?;
        let item = crate::rt_exact::BottomItem {
            dest: p.dest,
            dest_size,
            update,
            jobs: &enc.job_info,
            places,
            geometry: pads,
            vertices: *vertices,
            indices: *indices,
            transforms: *transforms,
            target: crate::rt_gpubuild::Dest {
                buffer,
                offset,
                size: dest_size,
            },
        };
        // SAFETY: by the caller of `request`.
        return unsafe { ex.encode_bottoms(p.cmdbuf as Id, p.fence as Id, &[item]) };
    }
    // SAFETY: by the caller of `request`.
    unsafe {
        ex.encode_bottom(
            p.cmdbuf as Id,
            p.fence as Id,
            &segments,
            arena,
            p.dest,
            dest_size,
            update,
            &enc.job_info,
            places,
            pads,
            *vertices,
            *indices,
            *transforms,
        )
    }
}

/// The exact BVH of a top-level request.
unsafe fn exact_top(
    st: &mut State,
    p: &RtParams,
    arena: &[Id],
    dest_size: u64,
    defer: bool,
    flat: bool,
) -> Result<(), RtError> {
    if p.dest == 0 || dest_size == 0 {
        return Ok(());
    }
    {
        let _t = crate::rt_call_split::time(crate::rt_call_split::Part::Poll);
        poll_marks(st);
    }
    if exact_skip() {
        let slot = st
            .leaf
            .as_ref()
            .and_then(|a| a.slot_of_key(tarpon_shader::rtslots::key_of(p.dest)));
        if !slot.is_some_and(|s| st.read_slots.contains(&s)) && !st.led.exact_seen_insert(p.dest) {
            st.exact_skipped[1] += 1;
            return Ok(());
        }
    }
    if st.exact.is_none() {
        // SAFETY: our live device and queue.
        st.exact = Some(unsafe { crate::rt_exact::Exact::new(st.device, st.queue)? });
    }
    // SAFETY: by the caller of `request`.
    let segs = unsafe { std::slice::from_raw_parts(p.segments, p.segment_count as usize * 3) };
    if defer && p.fence != 0 {
        st.top_defer.push(PendingTop {
            cmdbuf: p.cmdbuf as Id,
            fence: p.fence as Id,
            segments: segs.chunks(3).map(|c| (c[0], c[1], c[2])).collect(),
            arena: arena.to_vec(),
            dest: p.dest,
            dest_size,
            source: p.source,
            count: p.job_count,
        });
        return Ok(());
    }
    let seg_time = crate::rt_call_split::time(crate::rt_call_split::Part::Segments);
    let segments = Segments::new(segs.chunks(3).map(|c| (c[0], c[1], c[2])).collect())?;
    let ex = st.exact.as_mut().ok_or(RtError::Failed("exact".into()))?;
    drop(seg_time);
    let _encode = crate::rt_call_split::time(crate::rt_call_split::Part::Encode);
    // SAFETY: by the caller of `request`.
    unsafe {
        ex.encode_top(
            p.cmdbuf as Id,
            p.fence as Id,
            &segments,
            arena,
            p.dest,
            dest_size,
            p.source,
            p.job_count,
            flat,
        )
    }
}

/// `RtError` for a message (the Windows side logs it).
pub fn describe(e: &RtError) -> String {
    format!("{e:?}")
}

/// The "fired" counters of the unix-side switches of `rtwp1` (with the counter lines, at most once a second).
fn switches_line(st: &State) -> Option<String> {
    static GATE: crate::rt_split::Throttle = crate::rt_split::Throttle::new();
    if !crate::rt_split::on() || !crate::rt_split::line_due(&GATE) {
        return None;
    }
    let (made, hit) = st.leaf.as_ref().and_then(|l| l.book().dmap()).map_or((0, 0), |m| (m.buffers_made, m.buffer_hits));
    Some(format!(
        "tarponmsc rt: fired (TARPON_RT_SWEEP_ONCE) {} sweeps done, {} skipped; (TARPON_RT_LEAF_KEPT_MAP) {} instance-word calls with the map, {} buffers made, {} reused; counter lines printed {}, held back {}",
        st.sweep_stats[0],
        st.sweep_stats[1],
        st.leaf_map_calls,
        made,
        hit,
        crate::rt_split::LINES[0].load(std::sync::atomic::Ordering::Relaxed),
        crate::rt_split::LINES[1].load(std::sync::atomic::Ordering::Relaxed),
    ))
}

/// A line of the jobs' status bits and where addresses failed to resolve, at most every 5 s.
fn report(st: &mut State) {
    let t = crate::rt_ops::start();
    report_lines(st);
    crate::rt_ops::add(crate::rt_ops::REPORT, t);
}

fn report_lines(st: &mut State) {
    for l in [crate::rt_split::line(), crate::rt_size::line(), crate::rt_ops::line(), switches_line(st)].into_iter().flatten() {
        eprintln!("{l}");
    }
    if let Some(l) = crate::rt_stage::line() {
        eprintln!("{l}");
    }
    if let Some(l) = crate::rt_call_split::line() {
        eprintln!("{l}");
    }
    if let Some(l) = crate::rt_stage::as_line() {
        eprintln!("{l}");
    }
    if st.builds == 0
        || st
            .said
            .is_some_and(|t| t.elapsed() < Duration::from_secs(5))
    {
        return;
    }
    st.said = Some(std::time::Instant::now());
    let names = [
        "vertex address unresolved",
        "not finite",
        "index out of range",
        "bad format",
        "too deep",
        "overflow",
        "index address unresolved",
        "transform address unresolved",
    ];
    let bits: Vec<String> = (0..8)
        .filter(|&b| st.bits[b] != 0)
        .map(|b| format!("{} {}", names[b], st.bits[b]))
        .collect();
    let mut regions: Vec<_> = st.regions.iter().map(|(r, n)| (*n, *r)).collect();
    regions.sort_unstable_by(|a, b| b.cmp(a));
    let top: Vec<String> = regions
        .iter()
        .take(8)
        .map(|(n, r)| format!("{:#x}..: {n}", r << 28))
        .collect();
    eprintln!(
        "tarponmsc rt: {} top-level structures encoded over {} instances in all{}",
        st.tops_built,
        st.instances_built,
        if st.top_batches[0] > 0 {
            format!("; exact top levels batched: {} builds in {} batches (TARPON_TLAS_BATCH)", st.top_batches[1], st.top_batches[0])
        } else {
            String::new()
        }
    );
    if let Some((_, stats)) = st.hashes {
        // SAFETY: a shared buffer of ours, written by the GPU; a racy read of two counters is fine for a census.
        let (same, all) = unsafe {
            let p = send!(stats, c"contents"; -> *const u32);
            (std::ptr::read_volatile(p), std::ptr::read_volatile(p.add(1)))
        };
        eprintln!(
            "tarponmsc rt: refit input hash (TARPON_RT_REFIT_HASH): {same} of {all} refits (of a destination refitted before) had exactly the input of the previous one"
        );
    }
    if st.top_stats.iter().any(|&n| n > 0) {
        let set = st.res.as_ref().map(|r| (r.len(), r.stats));
        eprintln!(
            "tarponmsc rt: top levels: {} with the residency set (TARPON_RT_RESIDENCY_SET; {}), {} built into their destination's structure ({} of them refitted in place; TARPON_RT_TLAS_REUSE), {} into a new allocation",
            st.top_stats[0],
            match set {
                Some((n, x)) => format!(
                    "{n} structures, {} added, {} removed, {} commits, attached to {} queues and {} command buffers",
                    x.added, x.removed, x.commits, x.attached_queues, x.attached_cbs
                ),
                None => "no set".to_string(),
            },
            st.top_stats[1],
            st.top_stats[2],
            st.top_stats[3],
        );
    }
    eprintln!(
        "tarponmsc rt: {} refits encoded, {} refits without a matching kept structure, {} with another source, {} structures kept ({} MiB)",
        st.refits,
        st.refit_missing,
        st.refit_other,
        st.led.kept().len(),
        st.led.kept_bytes() >> 20
    );
    eprintln!(
        "tarponmsc rt: {} builds encoded ({:.1} ms CPU in all: buffers+sizes {:.1}, structure allocation {:.1}, encoding {:.1}); {} jobs with a status: [{}]; first unresolved address by 256 MiB region: [{}]",
        st.builds,
        st.encode_us.iter().sum::<u64>() as f64 / 1000.0,
        st.encode_us[0] as f64 / 1000.0,
        st.encode_us[1] as f64 / 1000.0,
        st.encode_us[2] as f64 / 1000.0,
        st.left_out,
        bits.join(", "),
        top.join(", ")
    );
    if let Some(e) = st.exact.as_ref() {
        let t = e.tally;
        eprintln!(
            "tarponmsc rt: exact BVH (TARPON_RT_EXACT_BVH): {} builds, {} refits, {} updates rebuilt (no kept tree or another triangle count), {} top levels, {} left to the Metal path alone (over {} triangles: no leaves in the leaf table), {} triangles, {} scratch buffers made",
            t.builds,
            t.refits,
            t.rebuilt_for_update,
            t.tops,
            t.skipped_big,
            crate::rt_exact::MAX_EXACT_TRIANGLES,
            t.triangles,
            t.scratch_made
        );
    }
}

/// Counts and frees what the GPU is done with; turns ray tracing off for a
/// command buffer that failed or has not run in [`FLIGHT_LIMIT`].
/// Releases `ids` (structures and headers the unix side made and nothing uses any more), after taking the ones
/// the residency set holds out of it.
unsafe fn release_structures(st: &mut State, ids: &[Id]) {
    // SAFETY: by the caller; the set is ours.
    unsafe {
        if let Some(r) = st.res.as_mut() {
            r.forget(ids);
        }
        #[cfg(test)]
        if let Some((first, rest)) = ids.split_first()
            && SKIP_RELEASE.swap(false, std::sync::atomic::Ordering::SeqCst)
        {
            // The leak test's negative case: one release left out.
            let _ = first;
            crate::rt::release_all(rest);
            return;
        }
        crate::rt::release_all(ids);
    }
}

/// Test hook: the next [`release_structures`] with objects leaves the first one unreleased.
#[cfg(test)]
pub(crate) static SKIP_RELEASE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A structure joined the kept set: it joins the residency set (once there is one) at its next flush.
fn res_add(st: &mut State, structure: Id) {
    if let Some(r) = st.res.as_mut() {
        r.add(structure);
    }
}

/// Makes the residency set (the first time), brings it up to date and attaches it to the queue of `cmdbuf`.
/// False: this Metal cannot, or refused; the caller encodes the `useResources` list as before (for good).
unsafe fn ensure_residency(st: &mut State, cmdbuf: Id) -> bool {
    if st.res_failed {
        return false;
    }
    // SAFETY: our device, set and kept structures; `cmdbuf` is open.
    unsafe {
        if st.res.is_none() {
            match crate::rt_residency::RtResidency::new(st.device, crate::rt_residency::attach_mode()) {
                Ok(mut r) => {
                    for k in st.led.kept().values() {
                        r.add(k.structure);
                    }
                    st.res = Some(r);
                }
                Err(why) => {
                    eprintln!("tarponmsc rt: TARPON_RT_RESIDENCY_SET: {why}; the structures are listed per encoder as before");
                    st.res_failed = true;
                    return false;
                }
            }
        }
        let r = st.res.as_mut().expect("made above");
        r.flush();
        if let Err(why) = r.attach(cmdbuf) {
            eprintln!("tarponmsc rt: TARPON_RT_RESIDENCY_SET: {why}; the structures are listed per encoder as before");
            st.res = None;
            st.res_failed = true;
            return false;
        }
        true
    }
}

/// Test hook of this thread (the negative case of `SWEEP_ONCE`): requests never sweep.
#[cfg(test)]
thread_local! {
    pub(crate) static NEVER_SWEEP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`sweep`], timed for the per-op counter.
unsafe fn timed_sweep(st: &mut State) {
    let t = crate::rt_ops::start();
    // SAFETY: by the caller.
    unsafe { sweep(st) };
    crate::rt_ops::add(crate::rt_ops::SWEEP, t);
}

/// The sweep of an `ENCODE` or `ENCODE_TOP` request. With `SWEEP_ONCE` it is skipped while a pre-encode is being
/// recorded (the piece swept at its [`PRE_BEGIN`], whose command buffer the requests carry) and after the first request of
/// a command buffer in place.
unsafe fn sweep_for_request(st: &mut State, p: &RtParams) {
    #[cfg(test)]
    if NEVER_SWEEP.with(|c| c.get()) {
        return;
    }
    if p.flags & SWEEP_ONCE != 0 {
        if p.cmdbuf != 0 && st.swept_for == p.cmdbuf {
            st.sweep_stats[1] += 1;
            return;
        }
        st.swept_for = p.cmdbuf;
        st.sweep_stats[0] += 1;
    }
    // SAFETY: by the caller.
    unsafe { timed_sweep(st) };
}

unsafe fn sweep(st: &mut State) {
    crate::rt_stage::poll();
    // SAFETY: our flights.
    unsafe {
        if let Some(e) = st.exact.as_mut() {
            if !e.sweep() {
                st.fb.turn_off(RtError::Timeout(
                    "an exact BVH command buffer failed or did not run",
                ));
            }
        }
        // The leaf table's flights too: they were swept only at the next leaf encode, so the last ones kept
        // their command buffers (and queue slots) until then.
        if let Some(l) = st.leaf.as_mut() {
            if !l.sweep() {
                st.fb.turn_off(RtError::Timeout("a leaf table command buffer did not run"));
            }
        }
    }
    let mut i = 0;
    // SAFETY: our retained command buffers and the encodes' own objects.
    unsafe {
        while i < st.flying.len() {
            // A pre-encode not adopted yet: its command buffer is not committed (nothing to count, no timeout).
            if st.flying[i].spec != 0 {
                i += 1;
                continue;
            }
            let status = send!(st.flying[i].cmdbuf, c"status"; -> u64);
            if status == 4 || status == 5 {
                let f = st.flying.swap_remove(i);
                if status == 5 {
                    st.fb.turn_off(RtError::Failed(
                        "a command buffer with a Metal build failed".into(),
                    ));
                } else {
                    for (k, (bits, va, idx)) in f.enc.statuses_detailed().into_iter().enumerate() {
                        if bits & 4 != 0 && st.samples < 12 {
                            st.samples += 1;
                            let j = &f.enc.job_info[k];
                            eprintln!(
                                "tarponmsc rt: sample of an index out of range: largest index {idx} for {} vertices (stride {}, vertex format {}) and {} indices (format {}), vertices at {:#x}, indices at {:#x}, {}",
                                j.vertex_count,
                                j.vertex_stride,
                                j.vertex_format,
                                j.index_count,
                                j.index_format,
                                j.vertex_va,
                                j.index_va,
                                if f.update {
                                    "an update"
                                } else {
                                    "a full build"
                                }
                            );
                        }
                        if bits != 0 {
                            st.left_out += 1;
                        }
                        for b in 0..8 {
                            if bits & (1 << b) != 0 {
                                st.bits[b] += 1;
                            }
                        }
                        if va != 0 {
                            *st.regions.entry(va >> 28).or_default() += 1;
                        }
                    }
                }
                send!(f.cmdbuf, c"release"; -> ());
                if status == 4 {
                    f.enc.release();
                    // SAFETY: replaced structures nothing uses once this command buffer is done.
                    release_structures(st, &f.retired);
                }
                // An errored build's objects stay leaked: the GPU may have been left using them.
                continue;
            }
            if st.flying[i].since.elapsed() > FLIGHT_LIMIT {
                st.fb
                    .turn_off(RtError::Timeout("an encoded Metal build did not run"));
            }
            i += 1;
        }
    }
}

/// Test view of the state.
#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct DebugCounts {
    pub flying: usize,
    pub txs: usize,
    pub kept: usize,
    pub kept_bytes: u64,
    pub tops: usize,
    pub exact_flights: usize,
    pub exact_kept: usize,
    pub off: bool,
}

#[cfg(test)]
pub(crate) fn debug_counts() -> Option<DebugCounts> {
    let g = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let st = g.as_ref()?;
    let (exact_flights, exact_kept) = st.exact.as_ref().map_or((0, 0), |e| e.debug_counts());
    Some(DebugCounts {
        flying: st.flying.len(),
        txs: st.txs.len(),
        kept: st.led.kept().len(),
        kept_bytes: st.led.kept_bytes(),
        tops: st.led.tops().len(),
        exact_flights,
        exact_kept,
        off: st.fb.is_off(),
    })
}

/// Test view of the residency set of `state`: its members (sorted) and what the ledger keeps (the structures,
/// sorted); `None` while there is no set.
#[cfg(test)]
pub(crate) fn residency_view(state: &Option<State>) -> Option<(Vec<usize>, Vec<usize>)> {
    let st = state.as_ref()?;
    let r = st.res.as_ref()?;
    let mut kept: Vec<usize> = st.led.kept().values().map(|k| k.structure as usize).collect();
    kept.sort_unstable();
    Some((r.members(), kept))
}

/// Test view: the residency set's counters.
#[cfg(test)]
pub(crate) fn residency_stats(state: &Option<State>) -> Option<crate::rt_residency::ResidencyStats> {
    state.as_ref()?.res.as_ref().map(|r| r.stats)
}

/// Test view: the top levels (structure, allocated bytes, header) by destination, and the `top_stats` counters.
#[cfg(test)]
pub(crate) fn tops_view(state: &Option<State>) -> (Vec<(u64, usize, u64, usize)>, [u64; 4]) {
    let Some(st) = state.as_ref() else { return (Vec::new(), [0; 4]) };
    let mut v: Vec<(u64, usize, u64, usize)> =
        st.led.tops().iter().map(|(d, &(s, n, h))| (*d, s as usize, n, h as usize)).collect();
    v.sort_unstable();
    (v, st.top_stats)
}

/// Test view: whether `state`'s residency set is not usable (made and refused).
#[cfg(test)]
pub(crate) fn residency_failed(state: &Option<State>) -> bool {
    state.as_ref().is_some_and(|s| s.res_failed)
}

/// Test view: the structures the ledger keeps by destination (structure, resource id).
#[cfg(test)]
pub(crate) fn kept_view(state: &Option<State>) -> Vec<(u64, usize)> {
    let Some(st) = state.as_ref() else { return Vec::new() };
    let mut v: Vec<(u64, usize)> = st.led.kept().iter().map(|(d, k)| (*d, k.structure as usize)).collect();
    v.sort_unstable();
    v
}

/// Test view: whether the kept map of `state` equals one made from scratch from the kept set (words, entries,
/// structures), and (generation, buffers made, buffer reuses, bottom levels built); None: no kept map yet.
#[cfg(test)]
pub(crate) fn kmap_view(state: &Option<State>) -> Option<(bool, u64, u64, u64, u64)> {
    let st = state.as_ref()?;
    let m = st.led.kmap()?;
    let mut e: Vec<crate::rt_kmap::Entry> = st
        .led
        .kept()
        .iter()
        .map(|(va, k)| crate::rt_kmap::Entry { va: *va, id: k.resource_id, structure: k.structure })
        .collect();
    e.sort_unstable_by_key(|e| e.va);
    let pairs: Vec<(u64, u64)> = e.iter().map(|e| (e.va, e.id)).collect();
    let same = m.entries() == e.as_slice()
        && m.words() == crate::rt_gather::instance_map_words(&pairs).as_slice()
        && m.structures() == e.iter().map(|e| e.structure).collect::<Vec<_>>().as_slice();
    Some((same, m.generation(), m.buffers_made, m.buffer_hits, st.builds))
}

/// Test view: bottom levels built.
#[cfg(test)]
pub(crate) fn builds_of(state: &Option<State>) -> u64 {
    state.as_ref().map_or(0, |s| s.builds)
}

/// Test view: whether the leaf book's kept map equals one made from its directories, and (generation, buffers made,
/// reuses, sweeps done, sweeps skipped, instance-word calls with the map); None: no kept map yet.
#[cfg(test)]
pub(crate) fn dmap_view(state: &Option<State>) -> Option<(bool, u64, u64, u64, u64, u64, u64)> {
    let st = state.as_ref()?;
    let book = st.leaf.as_ref()?.book();
    let m = book.dmap()?;
    let mut e: Vec<(u64, u32)> = book.dirs().iter().map(|(va, (d, _))| (*va, *d)).collect();
    e.sort_unstable();
    let words: Vec<u32> = e.iter().flat_map(|&(va, d)| [va as u32, (va >> 32) as u32, d]).collect();
    let same = m.entries() == e.as_slice() && m.words() == words.as_slice();
    Some((same, m.generation(), m.buffers_made, m.buffer_hits, st.sweep_stats[0], st.sweep_stats[1], st.leaf_map_calls))
}

/// Test view: (sweeps done, sweeps skipped by `SWEEP_ONCE`).
#[cfg(test)]
pub(crate) fn sweep_counts(state: &Option<State>) -> (u64, u64) {
    state.as_ref().map_or((0, 0), |s| (s.sweep_stats[0], s.sweep_stats[1]))
}

/// Test view: the leaf arena's words so far.
#[cfg(test)]
pub(crate) fn leaf_words(state: &Option<State>) -> Vec<u32> {
    // SAFETY: after the command buffers that wrote the arena completed (the callers drain first).
    state.as_ref().and_then(|s| s.leaf.as_ref()).map_or_else(Vec::new, |l| unsafe { l.words_so_far() })
}

/// Test view: runs the sweep of `state` (what `STATUS` does first).
#[cfg(test)]
pub(crate) fn sweep_state(state: &mut Option<State>) {
    if let Some(st) = state.as_mut() {
        // SAFETY: our own state's flights.
        unsafe { sweep(st) };
    }
}

/// Test view: structures replaced or dropped whose command buffer has not completed (released at a sweep).
#[cfg(test)]
pub(crate) fn pending_release(state: &Option<State>) -> std::collections::HashSet<usize> {
    state
        .as_ref()
        .map(|st| st.flying.iter().flat_map(|f| f.retired.iter().map(|&r| r as usize)).collect())
        .unwrap_or_default()
}

/// Test view: (what Metal says the residency set holds, the shadow's members, additions not committed yet).
#[cfg(test)]
pub(crate) fn residency_counts(state: &Option<State>) -> Option<(u64, usize, usize)> {
    let r = state.as_ref()?.res.as_ref()?;
    Some((r.allocation_count(), r.len(), r.pending_len()))
}

/// Test view: outstanding flights.
#[cfg(test)]
pub(crate) fn flying_len(state: &Option<State>) -> usize {
    state.as_ref().map_or(0, |s| s.flying.len())
}

/// Test: waits for every flight to complete, then releases everything the state holds (kept structures, top
/// levels and their headers) the way the unix side releases them, and drops the state (its residency set).
#[cfg(test)]
pub(crate) unsafe fn teardown(state: &mut Option<State>) {
    // SAFETY: our own state; its command buffers complete.
    unsafe {
        for _ in 0..500 {
            sweep_state(state);
            if flying_len(state) == 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        if let Some(st) = state.as_mut() {
            let mut ids: Vec<Id> = st.led.kept().values().map(|k| k.structure).collect();
            for &(s, _, h) in st.led.tops().values() {
                ids.push(s);
                ids.push(h);
            }
            release_structures(st, &ids);
        }
        *state = None;
    }
}
