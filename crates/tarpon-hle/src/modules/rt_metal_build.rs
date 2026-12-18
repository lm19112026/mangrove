//! Build-only Metal ray tracing (`TARPON_RT_METAL=1` and
//! `TARPON_RT_METAL_BUILD=1`, off by default): each bottom-level build the
//! title asks its builder for is also made as a Metal acceleration
//! structure (unix call 17, `tarponmsc-unix`'s `rt_call`), from geometry
//! the GPU reads through the title's addresses. Nothing traces against
//! them and the title's own builder runs as before; the point is to see, in
//! the log, that the Metal builds work on the title's real geometry and what
//! they cost, against the title's census (`rt_metal`'s line).
//!
//! The work is recorded into the title's own list (`TarponMetalRecord`) where
//! the title calls the builder, so on the GPU it runs after everything the
//! list recorded before (GPU-written geometry included) and is encoded
//! without a CPU wait. The memory it reads is the host's copies of title
//! memory (`tarpon_gpu::external::rt_memory`), current as of the list's
//! submission (`memory::prepare`).
//!
//! Safety: every GPU job is bounded and polled in the unix library; the
//! first failure or overrun turns ray tracing off there and here
//! (`tarpon_metal::gpu_guard::degrade(RT_METAL)`): no more builds are
//! asked, the title runs on as if the switch were off. A GPU guard trip
//! (`gpu_guard::degraded`) stops the builds the same way.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::rt_metal::Geometry;

/// `DXGI_FORMAT_R16_UINT`, `R16_TYPELESS`, `R32_UINT`.
const INDEX_R16: u32 = 57;
const INDEX_R16_TYPELESS: u32 = 53;
const INDEX_R32: u32 = 42;

/// A geometry job for the unix call (`tarpon_metal::RtJob`'s content).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Job {
    pub vertex_va: u64,
    pub index_va: u64,
    pub vertex_stride: u32,
    pub vertex_format: u32,
    pub vertex_count: u32,
    pub index_format: u32,
    pub index_count: u32,
    pub transform_va: u64,
}

/// What [`jobs_for`] left out, by reason.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Skipped {
    /// Procedural (AABB) geometries.
    pub aabb: u32,
    /// A vertex or index format the gather does not read, or a stride below the vertex.
    pub format: u32,
    /// No vertices, no triangles, or counts past the gather's limits.
    pub counts: u32,
}

/// The vertex formats the gather reads and their sizes.
fn vertex_size(format: u32) -> Option<u32> {
    match format {
        6 | 2 => Some(12),
        10 | 16 => Some(8),
        34 => Some(4),
        _ => None,
    }
}

/// The jobs for the geometries of one bottom-level build, and what was left out.
pub(crate) fn jobs_for(geometries: &[Option<Geometry>]) -> (Vec<Job>, Skipped) {
    let mut skipped = Skipped::default();
    let mut jobs = Vec::new();
    for g in geometries.iter().flatten() {
        if g.kind != 0 {
            skipped.aabb += 1;
            continue;
        }
        let index_ok = matches!(
            g.index_format,
            0 | INDEX_R16 | INDEX_R16_TYPELESS | INDEX_R32
        );
        // The console's stride word: the stride in its low 15 bits, and bit 15 swaps corners 0 and 2 of a packed
        // index buffer's triangles (kept in the job's stride for the gather kernel).
        let size_ok = vertex_size(g.vertex_format)
            .is_some_and(|s| (g.vertex_stride & 0x7FFF) >= u64::from(s));
        if !index_ok || !size_ok || g.vertex_stride > u64::from(u32::MAX) {
            skipped.format += 1;
            continue;
        }
        if g.triangles() == 0
            || g.vertex_count == 0
            || g.vertex_count > (48 << 20)
            || g.index_count > (48 << 20)
        {
            skipped.counts += 1;
            continue;
        }
        jobs.push(Job {
            vertex_va: g.vertex_buffer,
            index_va: g.index_buffer,
            vertex_stride: (g.vertex_stride & 0xFFFF) as u32,
            vertex_format: g.vertex_format,
            vertex_count: g.vertex_count,
            index_format: g.index_format,
            index_count: g.index_count,
            transform_va: g.transform,
        });
    }
    (jobs, skipped)
}

/// The jobs of a bottom-level build by TITLE geometry index: one per geometry entry (an empty job for a
/// geometry that has no Metal job: procedural, unsupported, no triangles), so the leaf directory
/// (`tarponmsc-unix::rt_leafmap`) can map Metal's geometry ids (the non-empty ones, in order) to the title's.
pub(crate) fn leaf_jobs_for(geometries: &[Option<Geometry>]) -> Vec<Job> {
    geometries
        .iter()
        .map(|g| {
            g.and_then(|g| jobs_for(&[Some(g)]).0.pop())
                .unwrap_or_default()
        })
        .collect()
}

/// The geometry word of each job of [`jobs_for`], in its order: `GeometryIndex << 8 | opaque` by the geometry's
/// place in the description (what the title's builder writes at a leaf's +48; D3D12's OPAQUE flag is bit 0).
pub(crate) fn job_words_for(geometries: &[Option<Geometry>]) -> Vec<u32> {
    geometries
        .iter()
        .enumerate()
        .filter_map(|(k, g)| {
            let g = (*g)?;
            (!jobs_for(&[Some(g)]).0.is_empty()).then_some((k as u32) << 8 | (g.flags & 1))
        })
        .collect()
}

/// Whether the exact AMD-format BVH is also written at the title's destinations (`TARPON_RT_EXACT_BVH=1`, on top of
/// the ray-query path; off by default).
pub fn exact_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_RT_EXACT_BVH").is_ok_and(|v| v.trim() == "1"))
}

/// Whether the build-only path is asked for.
pub fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let var = |n: &str| std::env::var(n).is_ok_and(|v| v.trim() == "1");
        var("TARPON_RT_METAL") && var("TARPON_RT_METAL_BUILD")
    })
}

/// What the Metal builds have done, for the census line.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Tally {
    pub asked: u64,
    pub built: u64,
    pub triangles: u64,
    pub jobs_left_out: u64,
    pub skipped_aabb: u64,
    pub skipped_format: u64,
    pub skipped_counts: u64,
    /// Jobs built with a title transform.
    pub transformed: u64,
    /// Top-level structures encoded.
    pub tops: u64,
    pub micros: u64,
    pub no_source: u64,
    pub failed: u64,
    /// Bottom-level requests for which the exact BVH had no destination size (no prebuild answer, no earlier build
    /// of the destination): their leaves are missing.
    pub exact_no_size: u64,
}

impl Tally {
    pub fn line(&self) -> String {
        format!(
            "Metal builds (TARPON_RT_METAL_BUILD): {} asked, {} built ({} triangles, {:.1} ms CPU encoding in all), \
             {} geometry jobs left out by the gather, {} geometries skipped before it ({} AABB, {} format, {} counts), {} jobs built with a transform, {} top-level builds, \
             {} with no memory source, {} failed, {} with no size for the exact BVH",
            self.asked,
            self.built,
            self.triangles,
            self.micros as f64 / 1000.0,
            self.jobs_left_out,
            self.skipped_aabb + self.skipped_format + self.skipped_counts,
            self.skipped_aabb,
            self.skipped_format,
            self.skipped_counts,
            self.transformed,
            self.tops,
            self.no_source,
            self.failed,
            self.exact_no_size
        )
    }
}

/// The segments and buffers a set of jobs reads: those of `segments`
/// (sorted triples `(address, length, GPU address)`, `buffers` parallel)
/// that overlap a job's vertex or index range. Keeps the kernels' lookups and
/// the residency calls to what the build touches, not every copy there is.
#[allow(dead_code)]
pub(crate) fn select(segments: &[u64], buffers: &[u64], jobs: &[Job]) -> (Vec<u64>, Vec<u64>) {
    select_with(segments, buffers, jobs, &[])
}

/// [`select`] plus the title ranges in `extra` (a destination the exact BVH is written at).
pub(crate) fn select_with(
    segments: &[u64],
    buffers: &[u64],
    jobs: &[Job],
    extra: &[(u64, u64)],
) -> (Vec<u64>, Vec<u64>) {
    let mut ranges = extra.to_vec();
    for j in jobs {
        let size = u64::from(vertex_size(j.vertex_format).unwrap_or(12));
        let span = u64::from(j.vertex_count.saturating_sub(1))
            * u64::from(j.vertex_stride & 0x7FFF)
            + size;
        // Vertex format 16 (the console's quantised position) has a 32-byte header before the vertices.
        if j.vertex_format == 16 {
            ranges.push((j.vertex_va.saturating_sub(32), span + 32));
        } else {
            ranges.push((j.vertex_va, span));
        }
        let ibytes = match j.index_format {
            0 => 0,
            42 => 4,
            _ => 2,
        };
        // A packed index buffer (format 53): a 12-byte header, 16-byte block records (at most one a triangle), a
        // dword a triangle and the 16-bit stream (at most three a triangle): its length is not in the
        // description, so every segment it can reach is selected.
        let packed = j.index_format == INDEX_R16_TYPELESS;
        let ilen = if packed {
            12 + 26 * u64::from(j.index_count / 3)
        } else {
            u64::from(j.index_count) * ibytes
        };
        ranges.push((j.index_va, ilen));
        // The geometry's transform (48 bytes).
        if j.transform_va != 0 {
            ranges.push((j.transform_va, 48));
        }
    }
    select_ranges(segments, buffers, &ranges)
}

/// The segments and buffers overlapping any of `ranges` (`(address, length)`).
pub(crate) fn select_ranges(
    segments: &[u64],
    buffers: &[u64],
    ranges: &[(u64, u64)],
) -> (Vec<u64>, Vec<u64>) {
    let n = segments.len() / 3;
    let mut take = vec![false; n];
    let end_of = |i: usize| segments[i * 3].saturating_add(segments[i * 3 + 1]);
    for &(lo, len) in ranges {
        if len == 0 {
            continue;
        }
        let hi = lo.saturating_add(len);
        // The first segment that ends after `lo`, then while it starts before `hi`.
        let mut k = (0..n)
            .collect::<Vec<_>>()
            .partition_point(|&i| end_of(i) <= lo);
        while k < n && segments[k * 3] < hi {
            take[k] = true;
            k += 1;
        }
    }
    let (mut segs, mut bufs) = (Vec::new(), Vec::new());
    for k in (0..n).filter(|&k| take[k]) {
        segs.extend_from_slice(&segments[k * 3..k * 3 + 3]);
        bufs.push(buffers[k]);
    }
    bufs.sort_unstable();
    bufs.dedup();
    (segs, bufs)
}

/// Primitives a bottom level's leaf directory may hold, one per triangle plus one a geometry.
fn leaf_prims(leaf_jobs: &[Job]) -> u64 {
    leaf_jobs
        .iter()
        .map(|j| u64::from(j.index_count.max(j.vertex_count)) / 3 + 1)
        .sum()
}

/// `TARPON_RT_PREENCODE_PROBE=1` (counting only, off by default): what an item of recorded Metal work reads
/// when it is encoded, as a list of sections (`tarpon_metal::rtprobe`), without encoding anything or changing
/// any state: the selected title ranges (segments and Metal buffers) of every address range the item touches,
/// its heap entry lists and its flags. `payload.structure` and `payload.slot` are left out: the unix side's
/// order gives them the same values whenever the pieces are encoded in the same order.
pub(crate) struct ItemView<'a> {
    pub jobs: &'a [Job],
    pub leaf_jobs: &'a [Job],
    pub dest: u64,
    pub result: u64,
    pub update: bool,
    pub top: Option<(u64, u32)>,
}

/// What the item's steps are (`run_one`, `run_leaf`, `run_inst` of its piece's phase).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Steps {
    pub one: bool,
    pub leaf: bool,
    pub inst: bool,
}

/// The state every item of a piece reads (read once per piece).
pub(crate) struct ProbeEnv<'a> {
    /// Switches and state flags, as one word (the caller's own layout; compared as it is).
    pub flags: u64,
    /// The title memory source; `None` where `rt_memory` is.
    pub mem: Option<&'a tarpon_gpu::external::RtMemory>,
    pub rt_query: bool,
    /// The exact BVH is asked for and the launch has a fence (the item's own `result > 0` is added here).
    pub exact: bool,
    /// The leaf table's heap entry is still to be bound by this item (its heap entry list is read).
    pub table_unbound: bool,
    /// `rt_leaf_slots()`, read by the caller where `table_unbound` or an instance step needs it.
    pub leaf_slots: &'a [u64],
    /// `rt_slots(dest)` without placing the key (`tarpon_gpu::external::rt_slots_peek`).
    pub slots_of: &'a dyn Fn(u64) -> Option<(u32, Vec<u64>)>,
}

/// Appends the inputs of item number `index` to `out`.
pub(crate) fn probe_item(
    out: &mut tarpon_metal::rtprobe::Inputs,
    index: usize,
    item: &ItemView,
    steps: Steps,
    env: &ProbeEnv,
) {
    use tarpon_metal::rtprobe::Field;
    let exact = env.exact && item.result > 0;
    out.push(
        Field::Flags,
        &[
            index as u64,
            u64::from(item.top.is_some())
                | u64::from(item.update) << 1
                | u64::from(exact) << 2
                | u64::from(steps.one) << 3
                | u64::from(steps.leaf) << 4
                | u64::from(steps.inst) << 5
                | u64::from(item.leaf_jobs.is_empty()) << 6,
        ],
    );
    let Some(mem) = env.mem else {
        out.push(Field::NoMemory, &[1]);
        return;
    };
    let ranges_section = |out: &mut tarpon_metal::rtprobe::Inputs, (segments, arena): (Vec<u64>, Vec<u64>)| {
        out.push(Field::Segments, &segments);
        out.push(Field::Arena, &arena);
    };
    if steps.one {
        if env.table_unbound {
            out.push(Field::Slots, env.leaf_slots);
        }
        if let Some((va, count)) = item.top {
            let mut ranges = vec![(va, u64::from(count) * 64)];
            if exact {
                ranges.push((item.dest, item.result));
            }
            ranges_section(out, select_ranges(&mem.segments, &mem.buffers, &ranges));
            if env.rt_query {
                match (env.slots_of)(item.dest) {
                    Some((own, slots)) => {
                        let mut w = vec![u64::from(own)];
                        w.extend(slots);
                        out.push(Field::Slots, &w);
                    }
                    None => out.push(Field::Slots, &[u64::MAX]),
                }
            }
        } else {
            let extra: Vec<(u64, u64)> = if exact { vec![(item.dest, item.result)] } else { Vec::new() };
            ranges_section(out, select_with(&mem.segments, &mem.buffers, item.jobs, &extra));
        }
    }
    if steps.leaf && item.top.is_none() && !item.update && !item.leaf_jobs.is_empty() && env.rt_query {
        let prims = leaf_prims(item.leaf_jobs);
        ranges_section(
            out,
            select_ranges(&mem.segments, &mem.buffers, &[(item.dest, 64 + prims * 64)]),
        );
    }
    if steps.inst
        && env.rt_query
        && let Some((va, count)) = item.top
    {
        ranges_section(out, select_ranges(&mem.segments, &mem.buffers, &[(va, u64::from(count) * 64)]));
        out.push(Field::Slots, env.leaf_slots);
    }
}

/// Collects the builds of one builder call into `list` as one piece of Metal work ([`end_batch`] records it).
pub(crate) fn begin_batch(list: usize) {
    #[cfg(windows)]
    if asked() {
        windows::begin(list);
    }
    #[cfg(not(windows))]
    let _ = list;
}

/// Records what [`begin_batch`] collected.
pub(crate) fn end_batch() {
    #[cfg(windows)]
    if asked() {
        windows::end();
    }
}

/// A top-level build the title asked for in `list`: `count` instance
/// descriptions at `instances_va`, destination `dest` (recorded like a
/// bottom-level build; the unix side converts them and builds the Metal
/// top level over the bottom levels it kept).
pub(crate) fn build_top(list: usize, dest: u64, instances_va: u64, count: u32, result: u64) {
    if !asked() {
        return;
    }
    tally(|t| t.asked += 1);
    if OFF.load(std::sync::atomic::Ordering::Relaxed) || count == 0 {
        return;
    }
    // `TARPON_LANDFIRST_WHY=1`: where the top-level path writes and reads title memory (names only).
    #[cfg(windows)]
    {
        tarpon_gpu::landfirst::note_rt("RT top-level destination (exact BVH words, GPU-written)", dest, result);
        tarpon_gpu::landfirst::note_rt(
            "RT instance descriptions (written by title compute, read and translated by RT on the GPU)",
            instances_va,
            u64::from(count) * 64,
        );
    }
    #[cfg(windows)]
    windows::note_capture(list, true, false, dest, 0, 0, count, instances_va, &[]);
    #[cfg(windows)]
    windows::record_top(list, dest, instances_va, count, result);
    #[cfg(not(windows))]
    let _ = (list, dest, instances_va, count, result);
}

/// The count of builds, for the census line (encoded ones; the unix side
/// counts what it found wrong after they ran).
static TALLY: Mutex<Tally> = Mutex::new(Tally {
    asked: 0,
    built: 0,
    triangles: 0,
    jobs_left_out: 0,
    skipped_aabb: 0,
    skipped_format: 0,
    skipped_counts: 0,
    transformed: 0,
    tops: 0,
    micros: 0,
    no_source: 0,
    failed: 0,
    exact_no_size: 0,
});

fn tally(f: impl FnOnce(&mut Tally)) {
    let mut t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut t);
    // The native HUD's ray tracing row: a few relaxed stores.
    tarpon_core::hud_facts::note_rt(tarpon_core::hud_facts::RtTally {
        asked: t.asked,
        built: t.built,
        refits: REFITS.load(std::sync::atomic::Ordering::Relaxed),
        triangles: t.triangles,
        failed: t.failed,
        off: OFF.load(std::sync::atomic::Ordering::Relaxed),
    });
}

/// Updates the title asked for (counted, not built): for the HUD.
static REFITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Set once Metal ray tracing has failed: nothing more is recorded.
static OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A bottom-level build the title asked for in `list` (the title's list
/// pointer): also built in Metal, by work recorded into the same list right
/// here, after what the title recorded before (the GPU-written geometry
/// among it) and encoded without any CPU wait. `update` (a refit) is
/// counted and not built. Does nothing unless [`asked`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_bottom(
    list: usize,
    dest: u64,
    source: u64,
    update: bool,
    flags: u32,
    count: u32,
    descs: u64,
    geometries: &[Option<Geometry>],
    result: u64,
) {
    if !asked() {
        return;
    }
    if update {
        REFITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // The destination's size, for the exact BVH, which writes up to this many bytes at `dest`: ONLY what the title's
    // own prebuild answer said for this request's inputs, or, for an update, what that answer was for the full build or
    // rehydrate of this destination that we sized exactly. A guess (another structure's answer, a stale size of a
    // destination the title has since reused) could write past the title's allocation over its neighbours' data.
    let result = {
        static SIZES: Mutex<Option<std::collections::HashMap<u64, u64>>> = Mutex::new(None);
        let mut m = SIZES.lock().unwrap_or_else(|e| e.into_inner());
        let m = m.get_or_insert_with(Default::default);
        if m.len() > 1 << 20 {
            m.clear();
        }
        if update {
            let known = m.get(&dest).copied().unwrap_or(0);
            if known == 0 && exact_asked() {
                tally(|t| t.exact_no_size += 1);
            }
            known
        } else if result > 0 {
            m.insert(dest, result);
            result
        } else {
            // A full build or rehydrate of a destination whose size is unknown: whatever was known of it is stale.
            m.remove(&dest);
            if exact_asked() {
                tally(|t| t.exact_no_size += 1);
            }
            0
        }
    };
    tally(|t| t.asked += 1);
    if OFF.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let (jobs, skipped) = jobs_for(geometries);
    tally(|t| {
        t.skipped_aabb += u64::from(skipped.aabb);
        t.skipped_format += u64::from(skipped.format);
        t.skipped_counts += u64::from(skipped.counts);
        t.transformed += jobs.iter().filter(|j| j.transform_va != 0).count() as u64
    });
    if jobs.is_empty() {
        return;
    }
    // `TARPON_LANDFIRST_WHY=1`: where the bottom-level path writes and reads title memory (names only).
    #[cfg(windows)]
    {
        tarpon_gpu::landfirst::note_rt(
            if update {
                "RT bottom-level destination (refit, exact BVH bytes, GPU-written)"
            } else {
                "RT bottom-level destination (full build, exact BVH bytes, GPU-written)"
            },
            dest,
            result,
        );
        for j in &jobs {
            let ibytes = match j.index_format {
                0 => 0,
                42 => 4,
                _ => 2,
            };
            tarpon_gpu::landfirst::note_rt(
                "RT geometry vertices (title-written, possibly skinned by title compute; RT reads on the GPU)",
                j.vertex_va,
                u64::from(j.vertex_count) * u64::from(j.vertex_stride & 0x7FFF),
            );
            tarpon_gpu::landfirst::note_rt(
                "RT geometry indices (title-written; RT reads on the GPU)",
                j.index_va,
                u64::from(j.index_count) * ibytes,
            );
        }
    }
    #[cfg(windows)]
    windows::note_capture(
        list, false, update, dest, source, flags, count, descs, geometries,
    );
    #[cfg(windows)]
    windows::record(
        list,
        jobs,
        leaf_jobs_for(geometries),
        dest,
        source,
        update,
        result,
        job_words_for(geometries),
    );
    #[cfg(not(windows))]
    let _ = (list, dest, source, update, result);
}

#[cfg(windows)]
mod windows {
    use super::*;
    use std::ffi::c_void;
    use tarpon_gpu::object::Object;
    use tarpon_metal::{Handle, Msc, RtJob, RtParams, gpu_guard, rt_op};

    struct Payload {
        jobs: Vec<Job>,
        dest: u64,
        source: u64,
        update: bool,
        /// A top-level build: the instance descriptions' address and count.
        top: Option<(u64, u32)>,
        /// A bottom-level build: its geometries by title index (empty jobs for the ones left out).
        leaf_jobs: Vec<Job>,
        /// The destination's size by the title's prebuild answer (0: unknown).
        result: u64,
        /// Title geometry words (`index << 8 | opaque`) of `jobs`, for the exact BVH.
        words: Vec<u32>,
        /// What the encode phase made, for the phases after it (split mode: they are pieces of work of their
        /// own): the Metal structure (0: none) and, for a top level, its slot plus one.
        structure: std::sync::atomic::AtomicU64,
        slot: std::sync::atomic::AtomicU32,
    }

    impl Payload {
        #[allow(clippy::too_many_arguments)]
        fn new(
            jobs: Vec<Job>,
            dest: u64,
            source: u64,
            update: bool,
            top: Option<(u64, u32)>,
            leaf_jobs: Vec<Job>,
            result: u64,
            words: Vec<u32>,
        ) -> Payload {
            Payload {
                jobs,
                dest,
                source,
                update,
                top,
                leaf_jobs,
                result,
                words,
                structure: std::sync::atomic::AtomicU64::new(0),
                slot: std::sync::atomic::AtomicU32::new(0),
            }
        }
    }

    /// The leaf table's heap entry has been written once.
    static TABLE_BOUND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static INITED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    static SAID: Mutex<Option<Instant>> = Mutex::new(None);

    /// With the frame recorder on (`TARPON_RECORD`), notes the builder call in the
    /// capture's list, so a replay can build the same structures.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn note_capture(
        list: usize,
        top: bool,
        update: bool,
        dest: u64,
        source: u64,
        flags: u32,
        count: u32,
        descs: u64,
        geometries: &[Option<Geometry>],
    ) {
        if !tarpon_gpu::replay::record::on() {
            return;
        }
        use tarpon_gpu::replay::record::{RtBuild, RtGeometry};
        use windows_core::Interface;
        let geometries = geometries
            .iter()
            .flatten()
            .map(|g| RtGeometry {
                kind: g.kind,
                flags: g.flags,
                transform: g.transform,
                index_format: g.index_format,
                vertex_format: g.vertex_format,
                index_count: g.index_count,
                vertex_count: g.vertex_count,
                index_va: g.index_buffer,
                vertex_va: g.vertex_buffer,
                stride: g.vertex_stride,
            })
            .collect();
        let build = RtBuild {
            top,
            update,
            dest,
            source,
            flags,
            count,
            descs,
            geometries,
        };
        let _ = tarpon_gpu::external::record(list as *const Object, |host_list| {
            tarpon_gpu::replay::record::note_rt_build(host_list.as_raw(), build);
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record(
        list: usize,
        jobs: Vec<Job>,
        leaf_jobs: Vec<Job>,
        dest: u64,
        source: u64,
        update: bool,
        result: u64,
        words: Vec<u32>,
    ) {
        if gpu_guard::degraded(gpu_guard::feature::RT_METAL | gpu_guard::feature::RAYS) {
            return;
        }
        submit(
            list,
            Payload::new(jobs, dest, source, update, None, leaf_jobs, result, words),
        );
    }

    pub(super) fn record_top(list: usize, dest: u64, instances_va: u64, count: u32, result: u64) {
        if gpu_guard::degraded(gpu_guard::feature::RT_METAL | gpu_guard::feature::RAYS) {
            return;
        }
        submit(
            list,
            Payload::new(
                Vec::new(),
                dest,
                0,
                false,
                Some((instances_va, count)),
                Vec::new(),
                result,
                Vec::new(),
            ),
        );
    }

    /// The builds one builder call (a batched build, a rehydrate) asks for in one list are recorded as ONE
    /// piece of Metal work, in order: each piece of work is a command buffer of its own in the host (rtray: 119
    /// pieces and 100 extra command buffers a frame, +35 ms of GPU time), and a call's builds follow each other
    /// with nothing of the title's between them.
    struct Batch {
        items: Vec<Payload>,
    }

    thread_local! {
        static OPEN: std::cell::RefCell<Option<(usize, Vec<Payload>)>> = const { std::cell::RefCell::new(None) };
    }

    /// Starts collecting the builds of one builder call into `list`.
    pub(super) fn begin(list: usize) {
        OPEN.with(|o| {
            let mut o = o.borrow_mut();
            // (a call that did not end: its builds are recorded first)
            if let Some((l, items)) = o.take() {
                flush(l, items);
            }
            *o = Some((list, Vec::new()));
        });
    }

    /// Records what [`begin`] collected as one piece of work.
    pub(super) fn end() {
        if let Some((list, items)) = OPEN.with(|o| o.borrow_mut().take()) {
            flush(list, items);
        }
    }

    fn submit(list: usize, payload: Payload) {
        let batched = OPEN.with(|o| {
            let mut o = o.borrow_mut();
            match o.as_mut() {
                Some((l, items)) if *l == list => {
                    items.push(payload);
                    None
                }
                _ => Some(payload),
            }
        });
        if let Some(p) = batched {
            flush(list, vec![p]);
        }
    }

    /// `TARPON_RT_SPLIT=1` (diagnostics, off by default): the batch is recorded as several pieces of Metal work, one
    /// per phase and kind in order, each with a label of its own, so the encoder times (`TARPON_D3D12_ENCTIME`) say
    /// what each costs: BLAS builds, BLAS refits, TLAS builds (Metal and the exact BVH together: an ablation run
    /// with `TARPON_RT_EXACT_BVH=0` gives the difference), the leaf directories and the top levels' instance words.
    /// `TARPON_RT_SKIP_PARTS=build,refit,top,leaf,inst` leaves those phases out (a timing ablation: the picture
    /// is wrong without them).
    fn split() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("TARPON_RT_SPLIT").is_ok_and(|v| v.trim() == "1"))
    }

    /// `TARPON_RT_SPLIT_CLASSES=1` (with the split): bottom-level builds and refits by triangle count, three classes.
    fn classes() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("TARPON_RT_SPLIT_CLASSES").is_ok_and(|v| v.trim() == "1"))
    }

    /// Triangles of a payload's bottom level (an estimate: index count / 3, or vertex count / 3 without indices).
    fn class_of(p: &Payload) -> u8 {
        let tris: u64 = p
            .jobs
            .iter()
            .map(|j| {
                u64::from(if j.index_format != 0 { j.index_count } else { j.vertex_count }) / 3
            })
            .sum();
        if tris < 5_000 {
            0
        } else if tris < 50_000 {
            1
        } else {
            2
        }
    }

    fn skipped_part(name: &str) -> bool {
        static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
        LIST.get_or_init(|| {
            std::env::var("TARPON_RT_SKIP_PARTS")
                .unwrap_or_default()
                .split(',')
                .map(|x| x.trim().to_owned())
                .filter(|x| !x.is_empty())
                .collect()
        })
        .iter()
        .any(|x| x == name)
    }

    /// One phase of a batch's items.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Phase {
        /// Everything in order (not split).
        All,
        Build,
        Refit,
        Top,
        Leaf,
        Inst,
    }

    struct Piece {
        batch: std::sync::Arc<Batch>,
        phase: Phase,
        /// `TARPON_RT_SPLIT=classes`: the size class of the items (0: under 5k triangles, 1: 5k to 50k, 2: over).
        class: u8,
        /// The items of `batch` this piece runs (indices).
        items: Vec<usize>,
    }

    fn label_of(phase: Phase, class: u8, count: usize) -> &'static std::ffi::CStr {
        if classes() {
            match (phase, class) {
                (Phase::Build, 0) => return c"RT BLAS build <5k tris (Metal+exact)",
                (Phase::Build, 1) => return c"RT BLAS build 5k-50k tris (Metal+exact)",
                (Phase::Build, _) => return c"RT BLAS build >50k tris (Metal+exact)",
                (Phase::Refit, 0) => return c"RT BLAS refit <5k tris (Metal+exact)",
                (Phase::Refit, 1) => return c"RT BLAS refit 5k-50k tris (Metal+exact)",
                (Phase::Refit, _) => return c"RT BLAS refit >50k tris (Metal+exact)",
                _ => {}
            }
        }
        match phase {
            Phase::All if count > 1 => c"Metal ray-tracing batch",
            Phase::All => c"Metal acceleration structure build",
            Phase::Build => c"RT BLAS build (Metal+exact)",
            Phase::Refit => c"RT BLAS refit (Metal+exact)",
            Phase::Top => c"RT TLAS (Metal+exact top)",
            Phase::Leaf => c"RT leaf directory",
            Phase::Inst => c"RT instance words",
        }
    }

    #[cfg(test)]
    mod label_tests {
        use super::*;

        /// `TARPON_RT_PREENCODE` finds the pieces by label (`tarpon_metal::external::is_rt_label`):
        /// every label a piece of these builds can have must be one.
        #[test]
        fn every_piece_label_is_an_rt_label() {
            for phase in [Phase::All, Phase::Build, Phase::Refit, Phase::Top, Phase::Leaf, Phase::Inst] {
                for count in [1, 2] {
                    let label = label_of(phase, 0, count);
                    assert!(
                        tarpon_metal::external::is_rt_label(label.to_str().unwrap()),
                        "{label:?}"
                    );
                }
            }
        }
    }

    /// `TARPON_RT_PREENCODE_PROBE=1` (counting only): the piece's exact inputs now, without encoding anything or
    /// changing any state (`rt_slots` is read without placing a key). `fence_set`: the chain fence the piece
    /// is encoded behind is not 0 (it is at the ask points as it is in place).
    fn piece_inputs(piece: &Piece, fence_set: bool) -> tarpon_metal::rtprobe::Inputs {
        let relaxed = std::sync::atomic::Ordering::Relaxed;
        let rt_query = tarpon_gpu::shader_cache::rt_query();
        let mem = tarpon_gpu::external::rt_memory();
        let table_unbound = rt_query
            && std::env::var("TARPON_RT_SLOT_DIR").map_or(true, |v| v.trim() != "0")
            && !TABLE_BOUND.load(relaxed);
        let leaf_slots = if rt_query { tarpon_gpu::external::rt_leaf_slots() } else { Vec::new() };
        let flags = u64::from(OFF.load(relaxed))
            | u64::from(gpu_guard::degraded(gpu_guard::feature::RT_METAL | gpu_guard::feature::RAYS)) << 1
            | u64::from(INITED.load(relaxed)) << 2
            | u64::from(TABLE_BOUND.load(relaxed)) << 3
            | u64::from(rt_query) << 4
            | u64::from(tarpon_gpu::shader_cache::rt_alpha()) << 5
            | u64::from(group_on()) << 6
            | u64::from(super::exact_asked()) << 7
            | u64::from(fence_set) << 8
            | u64::from(setup_done()) << 9
            | (piece.phase as u64) << 16;
        let env = super::ProbeEnv {
            flags,
            mem: mem.as_deref(),
            rt_query,
            exact: super::exact_asked() && rt_query && fence_set,
            table_unbound,
            leaf_slots: &leaf_slots,
            slots_of: &tarpon_gpu::external::rt_slots_peek,
        };
        let steps = match piece.phase {
            Phase::All => super::Steps { one: true, leaf: true, inst: true },
            Phase::Build | Phase::Refit | Phase::Top => super::Steps { one: true, leaf: false, inst: false },
            Phase::Leaf => super::Steps { one: false, leaf: true, inst: false },
            Phase::Inst => super::Steps { one: false, leaf: false, inst: true },
        };
        let mut out = tarpon_metal::rtprobe::Inputs::new();
        out.push(tarpon_metal::rtprobe::Field::Flags, &[env.flags]);
        for &k in &piece.items {
            let p = &piece.batch.items[k];
            let view = super::ItemView {
                jobs: &p.jobs,
                leaf_jobs: &p.leaf_jobs,
                dest: p.dest,
                result: p.result,
                update: p.update,
                top: p.top,
            };
            super::probe_item(&mut out, k, &view, steps, &env);
        }
        out
    }

    /// The probe's entry for `tarpon-d3d12` (registered with `rt_probe_register`): writes the piece's inputs
    /// into `out` (`cap` words) and returns how many there are (more than `cap`: nothing was written; ask again).
    unsafe extern "system" fn probe_inputs(ctx: *mut c_void, fence_set: u32, out: *mut u64, cap: usize) -> usize {
        // SAFETY: the piece of this work, live until `release`.
        let piece = unsafe { &*ctx.cast::<Piece>() };
        let inputs = piece_inputs(piece, fence_set != 0);
        let words = inputs.words();
        if words.len() <= cap && !out.is_null() {
            // SAFETY: `out` has room for `cap` words.
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), out, words.len()) };
        }
        words.len()
    }

    fn record_piece(list: usize, piece: Piece) {
        if tarpon_gpu::external::rt_probe_on() || tarpon_gpu::external::rt_preencode_requested() {
            static REGISTERED: std::sync::Once = std::sync::Once::new();
            REGISTERED.call_once(|| tarpon_gpu::external::rt_probe_register(probe_inputs));
        }
        if tarpon_gpu::external::rt_preencode_requested() {
            static TX: std::sync::Once = std::sync::Once::new();
            TX.call_once(|| tarpon_gpu::external::rt_tx_register(pre_tx));
        }
        let label = label_of(piece.phase, piece.class, piece.items.len());
        let ctx = Box::into_raw(Box::new(piece)).cast::<c_void>();
        let work = tarpon_metal::external::Work {
            run,
            release,
            ctx,
            label: label.as_ptr(),
        };
        // Recorded at once, or (`TARPON_DEFER_RT_WORK=1`) written down in the list and recorded
        // when it is translated, at this position; the piece is the list's either way.
        let recorded = tarpon_gpu::external::record_metal_work(list as *const Object, work);
        if !recorded {
            tally(|t| t.no_source += 1);
        }
    }

    fn flush(list: usize, items: Vec<Payload>) {
        if items.is_empty() {
            return;
        }
        // The title list calls this translates on the title's thread count here (`TARPON_TITLE_SPLIT=1`).
        let _span = tarpon_gpu::external::title_span();
        let n = items.len();
        let batch = std::sync::Arc::new(Batch { items });
        if !split() {
            record_piece(
                list,
                Piece {
                    batch,
                    phase: Phase::All,
                    class: 0,
                    items: (0..n).collect(),
                },
            );
            return;
        }
        // Runs of the same kind in order, then the leaf directories, then the instance words.
        let kind = |k: usize| {
            let p = &batch.items[k];
            if p.top.is_some() {
                Phase::Top
            } else if p.update {
                Phase::Refit
            } else {
                Phase::Build
            }
        };
        let cls = |k: usize| {
            if classes() && batch.items[k].top.is_none() {
                class_of(&batch.items[k])
            } else {
                0
            }
        };
        let mut k = 0;
        while k < n {
            let ph = kind(k);
            let cl = cls(k);
            let mut run = vec![k];
            while k + 1 < n && kind(k + 1) == ph && cls(k + 1) == cl {
                k += 1;
                run.push(k);
            }
            k += 1;
            record_piece(
                list,
                Piece {
                    batch: batch.clone(),
                    phase: ph,
                    class: cl,
                    items: run,
                },
            );
        }
        let leaves: Vec<usize> = (0..n)
            .filter(|&i| batch.items[i].top.is_none() && !batch.items[i].update)
            .collect();
        if !leaves.is_empty() {
            record_piece(
                list,
                Piece {
                    batch: batch.clone(),
                    phase: Phase::Leaf,
                    class: 0,
                    items: leaves,
                },
            );
        }
        let tops: Vec<usize> = (0..n).filter(|&i| batch.items[i].top.is_some()).collect();
        if !tops.is_empty() {
            record_piece(
                list,
                Piece {
                    batch,
                    phase: Phase::Inst,
                    class: 0,
                    items: tops,
                },
            );
        }
    }

    unsafe extern "system" fn release(ctx: *mut c_void) {
        // SAFETY: the piece made in `record_piece`, released once (the batch with its last piece).
        drop(unsafe { Box::from_raw(ctx.cast::<Piece>()) });
    }

    /// Runs when a queue executes the list: encodes the gather and the build
    /// behind `fence` into `cmdbuf`. Never waits.
    unsafe extern "system" fn run(ctx: *mut c_void, cmdbuf: Handle, fence: Handle) {
        // `TARPON_RT_PREENCODE=1`: encoded ahead of the launch on a pool thread. The
        // once-only setup (library init, the leaf table's heap entry) stays with the
        // first pieces encoded in place, and a piece that skipped anything, or whose
        // state was busy, taints itself: its command buffer is dropped and it is
        // encoded in place, so an early encode never leaves ray tracing out.
        let early = tarpon_gpu::external::pre_encoding();
        if early && (OFF.load(std::sync::atomic::Ordering::Relaxed) || !setup_done()) {
            return tarpon_gpu::external::pre_encode_taint();
        }
        let skipped = || SKIPS.iter().map(|s| s.load(std::sync::atomic::Ordering::Relaxed)).sum::<u64>();
        let before = skipped();
        // SAFETY: as `run_pieces`.
        unsafe { run_pieces(ctx, cmdbuf, fence) };
        if early && (skipped() != before || OFF.load(std::sync::atomic::Ordering::Relaxed)) {
            tarpon_gpu::external::pre_encode_taint();
        }
    }

    /// Whether what the first pieces set up once is done: the unix library is initialised and, where the
    /// ray-query path binds the leaf table's heap entry, that is bound.
    fn setup_done() -> bool {
        INITED.load(std::sync::atomic::Ordering::Relaxed)
            && (!tarpon_gpu::shader_cache::rt_query()
                || std::env::var("TARPON_RT_SLOT_DIR").is_ok_and(|v| v.trim() == "0")
                || TABLE_BOUND.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// The pieces' encoding.
    ///
    /// # Safety
    /// `ctx` is the piece of this work, live until `release`.
    unsafe fn run_pieces(ctx: *mut c_void, cmdbuf: Handle, fence: Handle) {
        // SAFETY: the piece of this work, live until `release`.
        let piece = unsafe { &*ctx.cast::<Piece>() };
        if group_on() && fence != 0 && matches!(piece.phase, Phase::All | Phase::Build | Phase::Refit) {
            return run_grouped(piece, cmdbuf, fence);
        }
        for &k in &piece.items {
            let payload = &piece.batch.items[k];
            match piece.phase {
                Phase::All => {
                    run_one(payload, cmdbuf, fence, false);
                    run_leaf(payload, cmdbuf, fence, false);
                    run_inst(payload, cmdbuf, fence);
                }
                Phase::Build if skipped_part("build") => {}
                Phase::Refit if skipped_part("refit") => {}
                Phase::Top if skipped_part("top") => {}
                Phase::Build | Phase::Refit | Phase::Top => run_one(payload, cmdbuf, fence, false),
                Phase::Leaf if skipped_part("leaf") => {}
                Phase::Leaf => run_leaf(payload, cmdbuf, fence, false),
                Phase::Inst if skipped_part("inst") => {}
                Phase::Inst => run_inst(payload, cmdbuf, fence),
            }
        }
    }

    /// `TARPON_RT_GROUP` (on by default; `0` turns it off): the bottom-level builds and refits of a piece of work are encoded together (their
    /// gathers in one compute encoder, their builds in one acceleration structure encoder, their exact BVHs as
    /// builder batches) instead of two or three encoders and a fence round each.
    fn group_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("TARPON_RT_GROUP").map_or(true, |v| v.trim() != "0"))
    }

    /// Encodes what the deferred requests kept and then their leaf directories.
    fn flush_group(piece: &Piece, open: &mut Vec<&Payload>, cmdbuf: Handle, fence: Handle) {
        if open.is_empty() {
            return;
        }
        // Nothing was encoded before the first piece initialised the unix side, so nothing is kept to flush.
        let kept = INITED.load(std::sync::atomic::Ordering::Relaxed);
        if let Some(msc) = Msc::get().filter(|_| kept) {
            let mut req = RtParams::new(rt_op::FLUSH);
            req.cmdbuf = cmdbuf;
            req.fence = fence;
            // SAFETY: no arrays; `cmdbuf` is open with no encoder.
            match unsafe { msc.rt(&mut req) } {
                Err(why) => return turn_off(&why),
                Ok(()) if req.off != 0 => {
                    return turn_off("the unix side turned ray tracing off (grouped builds)");
                }
                Ok(()) => {
                    // The HUD's acceleration structure GPU row (the unix side's last published figures).
                    tarpon_core::hud_facts::note_as_gpu([req.resource_id, req.triangles, req.size]);
                }
            }
        }
        let mut deferred = false;
        for payload in open.drain(..) {
            if piece.phase == Phase::All {
                run_leaf(payload, cmdbuf, fence, true);
                deferred = true;
            }
        }
        if deferred && kept
            && let Some(msc) = Msc::get() {
                let mut req = RtParams::new(rt_op::FLUSH_LEAVES);
                req.cmdbuf = cmdbuf;
                req.fence = fence;
                // SAFETY: no arrays; `cmdbuf` is open with no encoder.
                match unsafe { msc.rt(&mut req) } {
                    Err(why) => turn_off(&why),
                    Ok(()) if req.off != 0 => {
                        turn_off("the unix side turned ray tracing off (leaf directories)")
                    }
                    Ok(()) => {}
                }
            }
    }

    thread_local! {
        /// Set while a grouped piece runs with `TARPON_TLAS_BATCH` on: its exact top levels are kept for one flush.
        static TOP_BATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Sends `FLUSH_TOPS` for `cmdbuf`: the exact top-level builds the piece's requests kept, as one batch.
    fn flush_tops(cmdbuf: Handle, fence: Handle) {
        // Nothing is kept before the first piece initialised the unix side (no memory source yet).
        if !INITED.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        if let Some(msc) = Msc::get() {
            let mut req = RtParams::new(rt_op::FLUSH_TOPS);
            req.cmdbuf = cmdbuf;
            req.fence = fence;
            // SAFETY: no arrays; `cmdbuf` is open with no encoder.
            match unsafe { msc.rt(&mut req) } {
                Err(why) => turn_off(&why),
                Ok(()) if req.off != 0 => turn_off("the unix side turned ray tracing off (batched top levels)"),
                Ok(()) => {}
            }
        }
    }

    fn run_grouped(piece: &Piece, cmdbuf: Handle, fence: Handle) {
        let batch = piece.phase == Phase::All && fence != 0 && tarpon_gpu::external::tlas_batch_on();
        TOP_BATCH.set(batch);
        run_grouped_inner(piece, cmdbuf, fence);
        if batch {
            TOP_BATCH.set(false);
            flush_tops(cmdbuf, fence);
        }
    }

    fn run_grouped_inner(piece: &Piece, cmdbuf: Handle, fence: Handle) {
        let mut open: Vec<&Payload> = Vec::new();
        for &k in &piece.items {
            let payload = &piece.batch.items[k];
            if payload.top.is_some() {
                flush_group(piece, &mut open, cmdbuf, fence);
                if piece.phase == Phase::All {
                    run_one(payload, cmdbuf, fence, false);
                    run_inst(payload, cmdbuf, fence);
                }
                continue;
            }
            if (piece.phase == Phase::Build && skipped_part("build"))
                || (piece.phase == Phase::Refit && skipped_part("refit"))
            {
                continue;
            }
            // Only a request that reached the unix side is deferred there (a skipped one has nothing to flush: the
            // library may not even be initialised).
            let before = SENT.load(std::sync::atomic::Ordering::Relaxed);
            run_one(payload, cmdbuf, fence, true);
            if SENT.load(std::sync::atomic::Ordering::Relaxed) != before {
                open.push(payload);
            }
        }
        flush_group(piece, &mut open, cmdbuf, fence);
    }

    /// Bottom-level requests that reached the unix side (the grouped path flushes only what was sent).
    static SENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// Why a piece of Metal work did nothing (counted, and said once each: a run that builds nothing must say why).
    static SKIPS: [std::sync::atomic::AtomicU64; 4] =
        [const { std::sync::atomic::AtomicU64::new(0) }; 4];

    fn skip(why: usize, text: &str) {
        if SKIPS[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
            tracing::info!("Metal work skipped for the first time: {text}");
        }
        say();
    }

    /// `run_one`'s time split since the last census line, per kind (0 bottom level, 1 top level):
    /// calls, microseconds before the unix call (title memory source, jobs, ranges, slots), inside it
    /// (`msc.rt`, native), and after it (bookkeeping).
    static SPLIT: [[std::sync::atomic::AtomicU64; 4]; 2] =
        [const { [const { std::sync::atomic::AtomicU64::new(0) }; 4] }; 2];
    static SPLIT_SINCE: Mutex<Option<Instant>> = Mutex::new(None);

    fn split_note(kind: usize, start: Instant, called: Instant, returned: Instant) {
        let us = |a: Instant, b: Instant| b.saturating_duration_since(a).as_micros() as u64;
        let end = Instant::now();
        let row = &SPLIT[kind];
        row[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        row[1].fetch_add(us(start, called), std::sync::atomic::Ordering::Relaxed);
        row[2].fetch_add(us(called, returned), std::sync::atomic::Ordering::Relaxed);
        row[3].fetch_add(us(returned, end), std::sync::atomic::Ordering::Relaxed);
    }

    fn split_line() -> String {
        let mut since = SPLIT_SINCE.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let secs = since.replace(now).map_or(0.0, |t| (now - t).as_secs_f64());
        let take = |k: usize| -> [f64; 4] {
            std::array::from_fn(|i| SPLIT[k][i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64)
        };
        let (b, t) = (take(0), take(1));
        let per_s = |v: f64| if secs > 0.0 { v / 1000.0 / secs } else { 0.0 };
        let each = |v: f64, n: f64| if n > 0.0 { v / n } else { 0.0 };
        format!(
            "run_one split (TARPON_RT_METAL_BUILD) per second over {secs:.1} s, ms: bottom levels {:.0} calls: before the unix call {:.1} ({:.0} us each), inside it {:.1} ({:.0} us each), after {:.1}; \
             top levels {:.0} calls: before {:.1} ({:.0} us each), inside {:.1} ({:.0} us each), after {:.1}",
            if secs > 0.0 { b[0] / secs } else { 0.0 },
            per_s(b[1]),
            each(b[1], b[0]),
            per_s(b[2]),
            each(b[2], b[0]),
            per_s(b[3]),
            if secs > 0.0 { t[0] / secs } else { 0.0 },
            per_s(t[1]),
            each(t[1], t[0]),
            per_s(t[2]),
            each(t[2], t[0]),
            per_s(t[3]),
        )
    }

    /// The census line, at most every 5 s, from whatever runs (also while nothing builds).
    fn say() {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.is_none_or(|t| t.elapsed() >= Duration::from_secs(5)) {
            *said = Some(Instant::now());
            let n = |k: usize| SKIPS[k].load(std::sync::atomic::Ordering::Relaxed);
            tracing::info!("{}", split_line());
            tracing::info!(
                "{}; Metal work skipped: {} ray tracing off, {} guard degraded, {} no Metal host library, {} no memory source",
                TALLY.lock().unwrap_or_else(|e| e.into_inner()).line(),
                n(0),
                n(1),
                n(2),
                n(3)
            );
        }
    }

    fn run_one(payload: &Payload, cmdbuf: Handle, fence: Handle, defer: bool) {
        if OFF.load(std::sync::atomic::Ordering::Relaxed) {
            return skip(0, "ray tracing is off for the run");
        }
        if gpu_guard::degraded(gpu_guard::feature::RT_METAL | gpu_guard::feature::RAYS) {
            return skip(1, "the GPU guard dropped ray tracing");
        }
        let at = Instant::now();
        let Some(msc) = Msc::get() else {
            return skip(2, "tarponmsc is not loaded");
        };
        let Some(mem) = tarpon_gpu::external::rt_memory() else {
            tally(|t| t.no_source += 1);
            return skip(
                3,
                "no title memory source (the page tables or the copies cache are busy or empty)",
            );
        };
        if !INITED.load(std::sync::atomic::Ordering::Relaxed) {
            let mut init = RtParams::new(rt_op::INIT);
            init.device = mem.device;
            // SAFETY: the host's live device.
            if let Err(why) = unsafe { msc.rt(&mut init) } {
                return turn_off(&format!("init: {why}"));
            }
            INITED.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let jobs: Vec<RtJob> = payload
            .jobs
            .iter()
            .enumerate()
            .map(|(k, j)| RtJob {
                vertex_va: j.vertex_va,
                index_va: j.index_va,
                vertex_stride: j.vertex_stride,
                vertex_format: j.vertex_format,
                vertex_count: j.vertex_count,
                index_format: j.index_format,
                index_count: j.index_count,
                pad: payload.words.get(k).copied().unwrap_or(0),
                transform_va: j.transform_va,
            })
            .collect();
        // The leaf table is bound as soon as ray tracing runs at all, before any structure exists (every key is
        // then "not found": a query before the first build sees no hit).
        // (retried until a shader-visible view heap exists to hold the entry)
        let table_slots = if tarpon_gpu::shader_cache::rt_query()
            && std::env::var("TARPON_RT_SLOT_DIR").map_or(true, |v| v.trim() != "0")
            && !TABLE_BOUND.load(std::sync::atomic::Ordering::Relaxed)
        {
            tarpon_gpu::external::rt_leaf_slots()
        } else {
            Vec::new()
        };
        if !table_slots.is_empty() {
            TABLE_BOUND.store(true, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(
                heaps = table_slots.len(),
                "TARPON_RT_QUERY: the leaf table's heap entry is written on the GPU"
            );
            let slots = table_slots;
            let mut req = RtParams::new(rt_op::ENCODE_INSTANCES);
            if tarpon_gpu::external::rt_leaf_kept_map_on() {
                req.flags |= 4096;
            }
            if tarpon_gpu::external::rt_sweep_once_on() {
                req.flags |= 2048;
            }
            req.slots = slots.as_ptr();
            req.slot_count = slots.len() as u32;
            req.cmdbuf = cmdbuf;
            req.fence = fence;
            // SAFETY: no arrays but the slots, which outlive the call; `cmdbuf` is open with no encoder.
            match unsafe { msc.rt(&mut req) } {
                Err(why) => return turn_off(&why),
                Ok(()) if req.off != 0 => {
                    return turn_off("the unix side turned ray tracing off (leaf table)");
                }
                Ok(()) => {
                    if req.header != 0 {
                        tarpon_gpu::external::rt_resident(&[req.header]);
                    }
                }
            }
        }
        // The exact BVH is written only with a destination size the title's prebuild answer gave.
        let exact = super::exact_asked()
            && tarpon_gpu::shader_cache::rt_query()
            && payload.result > 0
            && fence != 0;
        if let Some((va, count)) = payload.top {
            let mut ranges = vec![(va, u64::from(count) * 64)];
            if exact {
                ranges.push((payload.dest, payload.result));
            }
            let (segments, arena) = select_ranges(&mem.segments, &mem.buffers, &ranges);
            let mut req = RtParams::new(rt_op::ENCODE_TOP);
            if exact {
                req.flags |= 4;
                req.size = payload.result;
                // `TARPON_TLAS_BATCH`: its exact build is kept for the piece's flush (`run_grouped`).
                if TOP_BATCH.get() {
                    req.flags |= 32;
                }
                // `TARPON_RT_EXACT_TOP_FLAT`: the header and the instance nodes in instance order only.
                if tarpon_gpu::external::top_flat_on() {
                    req.flags |= 64;
                }
            }
            // `TARPON_RT_RESIDENCY_SET` and `TARPON_RT_TLAS_REUSE` (`rt_call::RESIDENCY_SET`, `TLAS_REUSE`), read per request
            // so that `TARPON_AB` toggles them frame by frame.
            if tarpon_gpu::external::rt_residency_set_on() {
                req.flags |= 128;
            }
            if tarpon_gpu::external::rt_tlas_reuse_on() {
                req.flags |= 256;
            }
            // `TARPON_RT_TOP_KEPT_MAP` and `TARPON_RT_SIZE_CACHE` (`rt_call::KEPT_MAP`, `SIZE_CACHE`), per request as well.
            if tarpon_gpu::external::rt_top_kept_map_on() {
                req.flags |= 512;
            }
            if tarpon_gpu::external::rt_size_cache_on() {
                req.flags |= 1024;
            }
            if tarpon_gpu::external::rt_sweep_once_on() {
                req.flags |= 2048;
            }
            req.dest = payload.dest;
            req.source = va;
            req.job_count = count;
            // The slot this structure is bound in (collision-free: `rtslots`), and its heap entries.
            let (slot, slots) = if tarpon_gpu::shader_cache::rt_query() {
                match tarpon_gpu::external::rt_slots(payload.dest) {
                    Some(placed) => placed,
                    None => return turn_off("a top-level structure could not be given a slot"),
                }
            } else {
                (u32::MAX, Vec::new())
            };
            req.slots = slots.as_ptr();
            req.slot_count = slots.len() as u32;
            req.cmdbuf = cmdbuf;
            req.fence = fence;
            req.segments = segments.as_ptr();
            req.segment_count = (segments.len() / 3) as u32;
            req.arena = arena.as_ptr();
            req.arena_count = arena.len() as u32;
            // SAFETY: as below.
            let called = Instant::now();
            // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
            let top_result = unsafe { msc.rt(&mut req) };
            let returned = Instant::now();
            match top_result {
                Err(why) => return turn_off(&why),
                Ok(()) if req.off != 0 => return turn_off("the unix side turned ray tracing off"),
                Ok(()) => {}
            }
            split_note(1, at, called, returned);
            tally(|t| {
                t.tops += u64::from(req.structure != 0);
                t.micros += at.elapsed().as_micros() as u64;
            });
            // TARPON_RT_QUERY: the translated shadow passes read the structure through the heap slot.
            payload
                .structure
                .store(req.structure, std::sync::atomic::Ordering::Relaxed);
            payload
                .slot
                .store(slot.wrapping_add(1), std::sync::atomic::Ordering::Relaxed);
            if req.structure != 0 && tarpon_gpu::shader_cache::rt_query() {
                expose(Expose::Bind(vec![req.structure, req.header]));
                say();
                static FIRST: std::sync::Once = std::sync::Once::new();
                FIRST.call_once(|| {
                    tracing::info!(
                        slots = slots.len(),
                        triangles_instances = req.triangles,
                        "TARPON_RT_QUERY: the first Metal top level is encoded and its heap entry is written on the GPU at TLAS_VIEW in {} shader-visible view heap(s)",
                        slots.len()
                    );
                });
            }
            return;
        }
        let mut req = RtParams::new(rt_op::ENCODE);
        req.flags = 1
            | if payload.update { 2 } else { 0 }
            | if exact { 4 } else { 0 }
            | if defer && fence != 0 { 16 } else { 0 }
            // TARPON_RT_ALPHA: the Metal geometry carries the title's opaque flag (`rt_call::ALPHA`).
            | if tarpon_gpu::shader_cache::rt_alpha() { 8 } else { 0 }
            // TARPON_RT_SIZE_CACHE: the size query is answered from the cache (`rt_call::SIZE_CACHE`).
            | if tarpon_gpu::external::rt_size_cache_on() { 1024 } else { 0 }
            // TARPON_RT_SWEEP_ONCE (`rt_call::SWEEP_ONCE`).
            | if tarpon_gpu::external::rt_sweep_once_on() { 2048 } else { 0 };
        if exact {
            req.size = payload.result;
        }
        req.dest = payload.dest;
        req.source = payload.source;
        req.cmdbuf = cmdbuf;
        req.fence = fence;
        let extra: Vec<(u64, u64)> = if exact {
            vec![(payload.dest, payload.result)]
        } else {
            Vec::new()
        };
        let (segments, arena) = select_with(&mem.segments, &mem.buffers, &payload.jobs, &extra);
        req.segments = segments.as_ptr();
        req.segment_count = (segments.len() / 3) as u32;
        req.arena = arena.as_ptr();
        req.arena_count = arena.len() as u32;
        req.jobs = jobs.as_ptr();
        req.job_count = jobs.len() as u32;
        // SAFETY: the arrays outlive the call; `cmdbuf` is open with no encoder.
        let called = Instant::now();
        // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
        let r = unsafe { msc.rt(&mut req) };
        let returned = Instant::now();
        match r {
            Err(why) => return turn_off(&why),
            Ok(()) if req.off != 0 => {
                return turn_off("the unix side turned ray tracing off (a failed or late job)");
            }
            Ok(()) => {}
        }
        split_note(0, at, called, returned);
        SENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        payload
            .structure
            .store(req.structure, std::sync::atomic::Ordering::Relaxed);
        if req.structure != 0 && tarpon_gpu::shader_cache::rt_query() {
            expose(Expose::Resident(vec![req.structure]));
        }
        tally(|t| {
            if req.structure != 0 {
                t.built += 1;
                t.triangles += req.triangles;
            }
            t.jobs_left_out = req.left_out;
            t.micros += at.elapsed().as_micros() as u64;
        });
        say();
    }

    /// The leaf directory of a bottom level built by [`run_one`] (read from the exact BVH at `dest`, behind the
    /// build's fence).
    fn run_leaf(payload: &Payload, cmdbuf: Handle, fence: Handle, defer: bool) {
        if payload.top.is_some()
            || payload.update
            || payload.leaf_jobs.is_empty()
            || payload.structure.load(std::sync::atomic::Ordering::Relaxed) == 0
            || !tarpon_gpu::shader_cache::rt_query()
        {
            return;
        }
        let (Some(msc), Some(mem)) = (Msc::get(), tarpon_gpu::external::rt_memory()) else {
            // (Ahead of the launch: the piece is encoded in place instead.)
            return tarpon_gpu::external::pre_encode_taint();
        };
        encode_leaf(msc, &mem, payload, cmdbuf, fence, defer);
    }

    /// The instance words of a top level built by [`run_one`] and the leaf table's slot.
    fn run_inst(payload: &Payload, cmdbuf: Handle, fence: Handle) {
        let Some((va, count)) = payload.top else {
            return;
        };
        if payload.structure.load(std::sync::atomic::Ordering::Relaxed) == 0
            || !tarpon_gpu::shader_cache::rt_query()
        {
            return;
        }
        let (Some(msc), Some(mem)) = (Msc::get(), tarpon_gpu::external::rt_memory()) else {
            return tarpon_gpu::external::pre_encode_taint();
        };
        let slot = payload
            .slot
            .load(std::sync::atomic::Ordering::Relaxed)
            .wrapping_sub(1);
        encode_instances(msc, &mem, payload, va, count, slot, cmdbuf, fence);
    }

    /// Encodes the leaf directory of the bottom level built at `payload.dest` (unix call `ENCODE_LEAF`).
    fn encode_leaf(
        msc: &Msc,
        mem: &tarpon_gpu::external::RtMemory,
        payload: &Payload,
        cmdbuf: Handle,
        fence: Handle,
        defer: bool,
    ) {
        let jobs: Vec<RtJob> = payload
            .leaf_jobs
            .iter()
            .map(|j| RtJob {
                vertex_va: j.vertex_va,
                index_va: j.index_va,
                vertex_stride: j.vertex_stride,
                vertex_format: j.vertex_format,
                vertex_count: j.vertex_count,
                index_format: j.index_format,
                index_count: j.index_count,
                pad: 0,
                transform_va: j.transform_va,
            })
            .collect();
        // The header and the leaf region: 64 bytes each at most, one leaf per primitive.
        let prims = leaf_prims(&payload.leaf_jobs);
        let (segments, arena) = select_ranges(
            &mem.segments,
            &mem.buffers,
            &[(payload.dest, 64 + prims * 64)],
        );
        let mut req = RtParams::new(rt_op::ENCODE_LEAF);
        if defer && fence != 0 {
            req.flags |= 16;
        }
        if tarpon_gpu::external::rt_sweep_once_on() {
            req.flags |= 2048;
        }
        req.dest = payload.dest;
        req.cmdbuf = cmdbuf;
        req.fence = fence;
        req.segments = segments.as_ptr();
        req.segment_count = (segments.len() / 3) as u32;
        req.arena = arena.as_ptr();
        req.arena_count = arena.len() as u32;
        req.jobs = jobs.as_ptr();
        req.job_count = jobs.len() as u32;
        // SAFETY: the arrays outlive the call; `cmdbuf` is open with no encoder.
        match unsafe { msc.rt(&mut req) } {
            Err(why) => turn_off(&why),
            Ok(()) if req.off != 0 => {
                turn_off("the unix side turned ray tracing off (leaf directory)")
            }
            Ok(()) => {}
        }
    }

    /// Encodes the instance words of the top level and binds the leaf table (unix call `ENCODE_INSTANCES`).
    #[allow(clippy::too_many_arguments)]
    fn encode_instances(
        msc: &Msc,
        mem: &tarpon_gpu::external::RtMemory,
        payload: &Payload,
        instances_va: u64,
        count: u32,
        slot: u32,
        cmdbuf: Handle,
        fence: Handle,
    ) {
        let (segments, arena) = select_ranges(
            &mem.segments,
            &mem.buffers,
            &[(instances_va, u64::from(count) * 64)],
        );
        let slots = tarpon_gpu::external::rt_leaf_slots();
        let mut req = RtParams::new(rt_op::ENCODE_INSTANCES);
        // TARPON_RT_LEAF_KEPT_MAP (`rt_call::LEAF_KEPT_MAP`), per request.
        if tarpon_gpu::external::rt_leaf_kept_map_on() {
            req.flags |= 4096;
        }
        if tarpon_gpu::external::rt_sweep_once_on() {
            req.flags |= 2048;
        }
        req.dest = payload.dest;
        req.source = instances_va;
        req.job_count = count;
        // The slot the structure was placed in, plus one (0: none).
        req.pad2 = slot.wrapping_add(1);
        req.slots = slots.as_ptr();
        req.slot_count = slots.len() as u32;
        req.cmdbuf = cmdbuf;
        req.fence = fence;
        req.segments = segments.as_ptr();
        req.segment_count = (segments.len() / 3) as u32;
        req.arena = arena.as_ptr();
        req.arena_count = arena.len() as u32;
        // SAFETY: the arrays outlive the call; `cmdbuf` is open with no encoder.
        match unsafe { msc.rt(&mut req) } {
            Err(why) => return turn_off(&why),
            Ok(()) if req.off != 0 => {
                return turn_off("the unix side turned ray tracing off (instance words)");
            }
            Ok(()) => {}
        }
        if req.header != 0 {
            expose(Expose::Resident(vec![req.header]));
        }
    }

    /// Making Metal allocations resident for the shader-visible heap entries (`rt_bind`, `rt_resident`): a
    /// pre-encoded piece only writes them down ([`pre_tx`] replays them at its adoption, drops them at its
    /// abort), so an aborted pre-encode never exposes an allocation that is released with it.
    enum Expose {
        Bind(Vec<u64>),
        Resident(Vec<u64>),
    }

    fn apply(e: &Expose) {
        match e {
            Expose::Bind(h) => tarpon_gpu::external::rt_bind(h),
            Expose::Resident(h) => tarpon_gpu::external::rt_resident(h),
        }
    }

    thread_local! {
        /// The exposures of the piece this thread is pre-encoding.
        static DEFERRED: std::cell::RefCell<Vec<Expose>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// The exposures of the pre-encoded pieces not adopted or aborted yet, by command buffer.
    static STAGED: Mutex<Vec<(u64, Vec<Expose>)>> = Mutex::new(Vec::new());

    fn expose(e: Expose) {
        if tarpon_gpu::external::pre_encoding() {
            DEFERRED.with(|d| d.borrow_mut().push(e));
        } else {
            apply(&e);
        }
    }

    /// The transaction function of `TARPON_RT_PREENCODE=2` (registered with `rt_tx_register`): `op` 1 begin,
    /// 2 end, 3 adopt, 4 abort of the pre-encode of `cmdbuf`. 0: done; for the end `dirty | entries << 1`;
    /// `u32::MAX`: the unix call failed (ray tracing is off).
    unsafe extern "system" fn pre_tx(op: u32, cmdbuf: u64) -> u32 {
        let Some(msc) = Msc::get() else {
            turn_off("a pre-encode transaction without tarponmsc");
            return u32::MAX;
        };
        // Before the first in-place piece has initialised the unix side there is nothing to journal: not a
        // failure, the piece is encoded in place.
        if op == 1 && !INITED.load(std::sync::atomic::Ordering::Relaxed) {
            return u32::MAX - 1;
        }
        let unix_op = match op {
            1 => rt_op::PRE_BEGIN,
            2 => rt_op::PRE_END,
            3 => rt_op::PRE_ADOPT,
            _ => rt_op::PRE_ABORT,
        };
        let mut req = RtParams::new(unix_op);
        req.cmdbuf = cmdbuf;
        // TARPON_RT_SWEEP_ONCE: the piece's one sweep is the begin's (`rt_call::SWEEP_ONCE`).
        if op == 1 && tarpon_gpu::external::rt_sweep_once_on() {
            req.flags |= 2048;
        }
        // SAFETY: no arrays.
        if let Err(why) = unsafe { msc.rt(&mut req) } {
            if op == 1 {
                // Nothing was begun: this piece is encoded in place; ray tracing stays on.
                return u32::MAX - 1;
            }
            turn_off(&format!("a pre-encode transaction ({op}): {why}"));
            return u32::MAX;
        }
        let mut staged = STAGED.lock().unwrap_or_else(|e| e.into_inner());
        match op {
            1 => {
                DEFERRED.with(|d| d.borrow_mut().clear());
                0
            }
            2 => {
                let mine = DEFERRED.with(|d| std::mem::take(&mut *d.borrow_mut()));
                staged.push((cmdbuf, mine));
                u32::from(req.pad & 1 != 0) | (req.triangles.min(u64::from(u32::MAX >> 2)) as u32) << 1
            }
            3 => {
                if let Some(k) = staged.iter().position(|(c, _)| *c == cmdbuf) {
                    let (_, list) = staged.remove(k);
                    drop(staged);
                    for e in &list {
                        apply(e);
                    }
                }
                0
            }
            _ => {
                staged.retain(|(c, _)| *c != cmdbuf);
                0
            }
        }
    }

    /// What the unix side answers an op that reached it before `INIT` (`tarponmsc-unix`'s `NOT_INITIALISED`).
    pub(super) const NOT_INITIALISED: &str = "ray tracing is not initialised";

    /// Whether `why` is the unix side's "not ready" (no `INIT` yet): never a reason to turn ray tracing off.
    pub(super) fn is_not_ready(why: &str) -> bool {
        why.trim() == NOT_INITIALISED
    }

    #[cfg(test)]
    mod not_ready_tests {
        use super::*;

        /// The unix side's text for an op before `INIT` is "not ready": it does not turn ray tracing off, and
        /// other failures still do (`tarponmsc-unix`'s `rt_not_inited_tests` pin the text from the other side).
        #[test]
        fn an_op_before_init_is_not_ready_and_not_a_reason_to_turn_ray_tracing_off() {
            assert!(is_not_ready("ray tracing is not initialised"));
            assert!(!is_not_ready("init: no ray-tracing Metal device"));
            assert!(!is_not_ready("a pre-encode transaction (2): ray tracing is not initialised"));
            let before = OFF.load(std::sync::atomic::Ordering::Relaxed);
            if !before {
                // The game's order: the top batch flush and the group flushes reach the unix side with no
                // memory source yet, the answer comes back as this text.
                for _ in 0..3 {
                    turn_off("ray tracing is not initialised");
                }
                assert!(!OFF.load(std::sync::atomic::Ordering::Relaxed), "ray tracing stays on");
                assert!(!gpu_guard::degraded(gpu_guard::feature::RT_METAL), "the GPU guard is not told");
            }
        }
    }

    fn turn_off(why: &str) {
        if is_not_ready(why) {
            // The piece does what it can in place (which initialises); the pre-encode that asked is dropped.
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::info!("a ray-tracing op reached the unix side before its first init: not ready, not a failure"));
            tarpon_gpu::external::pre_encode_taint();
            return;
        }
        OFF.store(true, std::sync::atomic::Ordering::Relaxed);
        gpu_guard::degrade(gpu_guard::feature::RT_METAL);
        tally(|t| t.failed += 1);
        tracing::warn!(
            why,
            "Metal ray-tracing builds are off for the rest of the run: {}",
            TALLY.lock().unwrap_or_else(|e| e.into_inner()).line()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri(
        vertex_format: u32,
        index_format: u32,
        index_count: u32,
        vertex_count: u32,
        stride: u64,
    ) -> Geometry {
        Geometry {
            kind: 0,
            flags: 1,
            transform: 0,
            index_format,
            vertex_format,
            index_count,
            vertex_count,
            index_buffer: 0x5000,
            vertex_buffer: 0x6000,
            vertex_stride: stride,
            aabbs: 0,
            aabb_start: 0,
            aabb_stride: 0,
        }
    }

    #[test]
    fn jobs_carry_the_geometry_and_the_rest_is_counted_by_reason() {
        let aabb = Geometry {
            kind: 1,
            aabbs: 4,
            ..Default::default()
        };
        let moved = Geometry {
            transform: 0x9000,
            ..tri(6, 57, 6, 4, 12)
        };
        let geoms = vec![
            Some(tri(6, 57, 6, 4, 16)), // fine: indexed 16-bit
            Some(tri(10, 0, 0, 3, 8)),  // fine: half4 unindexed
            Some(aabb),
            Some(moved),
            Some(tri(7, 57, 6, 4, 12)),      // unknown vertex format
            Some(tri(6, 99, 6, 4, 12)),      // unknown index format
            Some(tri(6, 57, 6, 4, 8)),       // stride below the vertex
            Some(tri(6, 57, 0, 4, 12)),      // no triangles
            Some(tri(6, 0, 0, 1 << 30, 12)), // absurd count
            None,                            // unreadable description
        ];
        let (jobs, s) = jobs_for(&geoms);
        assert_eq!(jobs.len(), 3);
        assert_eq!(
            jobs[0],
            Job {
                vertex_va: 0x6000,
                index_va: 0x5000,
                vertex_stride: 16,
                vertex_format: 6,
                vertex_count: 4,
                index_format: 57,
                index_count: 6,
                transform_va: 0
            }
        );
        assert_eq!((s.aabb, s.format, s.counts), (1, 3, 2));
        assert_eq!(jobs.len(), 3, "the moved one is built, with its transform");
        assert_eq!(jobs[2].transform_va, 0x9000);
    }

    #[test]
    fn selection_keeps_only_the_segments_a_job_reads() {
        // Three segments: 0x1000..0x2000 (buffer 11), 0x5000..0x6000 (12), 0x9000..0xa000 (11).
        let segs = [
            0x1000, 0x1000, 0xA000, 0x5000, 0x1000, 0xB000, 0x9000, 0x1000, 0xC000,
        ];
        let bufs = [11, 12, 11];
        let job = |v: u64, count: u32, i: u64, icount: u32| Job {
            vertex_va: v,
            index_va: i,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count: count,
            index_format: if icount == 0 { 0 } else { 57 },
            index_count: icount,
            transform_va: 0,
        };
        // Vertices in the second segment, indices in the third.
        let (s, b) = select(&segs, &bufs, &[job(0x5100, 10, 0x9000, 30)]);
        assert_eq!(s, vec![0x5000, 0x1000, 0xB000, 0x9000, 0x1000, 0xC000]);
        assert_eq!(b, vec![11, 12]);
        // A job spanning the first two.
        let (s, _) = select(&segs, &bufs, &[job(0x1ff0, 1400, 0, 0)]);
        assert_eq!(s.len() / 3, 2);
        // Nothing mapped: nothing selected (the kernel then marks it unresolved).
        let (s, b) = select(&segs, &bufs, &[job(0x7000, 4, 0, 0)]);
        assert!(s.is_empty() && b.is_empty());
    }

    #[test]
    fn the_tally_line_names_every_count() {
        let t = Tally {
            asked: 5,
            built: 3,
            triangles: 900,
            jobs_left_out: 1,
            skipped_aabb: 1,
            skipped_format: 1,
            skipped_counts: 0,
            transformed: 2,
            tops: 0,
            micros: 4500,
            no_source: 0,
            failed: 0,
            exact_no_size: 0,
        };
        let l = t.line();
        assert!(
            l.contains("5 asked")
                && l.contains("3 built")
                && l.contains("900 triangles")
                && l.contains("4.5 ms"),
            "{l}"
        );
    }

    #[test]
    fn nothing_is_built_unless_asked() {
        // The switches are unset in tests.
        assert!(!asked());
        build_bottom(
            0x1000,
            0x2000,
            0,
            false,
            0,
            0,
            0,
            &[Some(tri(6, 57, 6, 4, 12))],
            0,
        );
        assert_eq!(TALLY.lock().unwrap().asked, 0);
    }

    mod probe_inputs {
        use super::*;
        use tarpon_gpu::external::RtMemory;
        use tarpon_metal::rtprobe::{Field, Inputs};

        fn job(vertex_va: u64) -> Job {
            Job {
                vertex_va,
                index_va: 0,
                vertex_stride: 12,
                vertex_format: 6,
                vertex_count: 3,
                index_format: 0,
                index_count: 0,
                transform_va: 0,
            }
        }

        /// Three 4 KiB segments at 0x10000, 0x20000, 0x30000 in three buffers.
        fn memory() -> RtMemory {
            RtMemory {
                device: 1,
                segments: vec![0x10000, 0x1000, 0x9000_0000, 0x20000, 0x1000, 0x9100_0000, 0x30000, 0x1000, 0x9200_0000],
                buffers: vec![101, 102, 103],
            }
        }

        fn run(
            mem: Option<&RtMemory>,
            jobs: &[Job],
            top: Option<(u64, u32)>,
            slots: &[u64],
            leaf_slots: &[u64],
            exact: bool,
            steps: Steps,
        ) -> Inputs {
            let slots_of = |dest: u64| Some((dest as u32 & 7, slots.to_vec()));
            let env = ProbeEnv { flags: 5, mem, rt_query: true, exact, table_unbound: false, leaf_slots, slots_of: &slots_of };
            let view = ItemView { jobs, leaf_jobs: jobs, dest: 0x20000, result: 0x100, update: false, top };
            let mut out = Inputs::new();
            probe_item(&mut out, 0, &view, steps, &env);
            out
        }

        const ALL: Steps = Steps { one: true, leaf: true, inst: true };

        #[test]
        fn the_same_payload_and_memory_give_equal_records() {
            let m = memory();
            let jobs = [job(0x10010)];
            let a = run(Some(&m), &jobs, None, &[1], &[2], true, ALL);
            let b = run(Some(&m), &jobs, None, &[1], &[2], true, ALL);
            assert!(!a.is_empty());
            assert_eq!(a.first_difference(&b), None);
        }

        #[test]
        fn a_segment_outside_the_selected_ranges_changes_nothing() {
            let jobs = [job(0x10010)];
            let m = memory();
            let a = run(Some(&m), &jobs, None, &[1], &[2], false, ALL);
            // The exact range is off, the leaf range is at 0x20000 only for exact; here the third segment (0x30000)
            // is not touched by any range of the item.
            let mut moved = memory();
            moved.segments[8] = 0x9300_0000;
            moved.buffers[2] = 999;
            let b = run(Some(&moved), &jobs, None, &[1], &[2], false, ALL);
            assert_eq!(a.first_difference(&b), None);
        }

        #[test]
        fn a_segment_inside_a_selected_range_differs_by_segments_or_arena() {
            let jobs = [job(0x10010)];
            let m = memory();
            let a = run(Some(&m), &jobs, None, &[1], &[2], false, ALL);
            let mut moved = memory();
            moved.segments[2] = 0x9400_0000;
            assert_eq!(a.first_difference(&run(Some(&moved), &jobs, None, &[1], &[2], false, ALL)), Some(Field::Segments));
            // The same address range in another Metal buffer: the segments' GPU address is the same, the arena differs.
            let mut other = memory();
            other.buffers[0] = 777;
            assert_eq!(a.first_difference(&run(Some(&other), &jobs, None, &[1], &[2], false, ALL)), Some(Field::Arena));
        }

        #[test]
        fn the_exact_range_adds_the_destination_segment() {
            let jobs = [job(0x10010)];
            let mut m = memory();
            let a = run(Some(&m), &jobs, None, &[1], &[2], true, ALL);
            // With the exact BVH the destination (0x20000) is read: moving its segment differs.
            m.segments[5] = 0x9500_0000;
            assert_eq!(a.first_difference(&run(Some(&m), &jobs, None, &[1], &[2], true, ALL)), Some(Field::Segments));
            // Without it, the same move is not seen by the item.
            let base = memory();
            let c = run(Some(&base), &jobs, None, &[1], &[2], false, Steps { one: true, leaf: false, inst: false });
            let d = run(Some(&m), &jobs, None, &[1], &[2], false, Steps { one: true, leaf: false, inst: false });
            assert_eq!(c.first_difference(&d), None);
        }

        #[test]
        fn a_heap_list_change_differs_by_slots() {
            let m = memory();
            let a = run(Some(&m), &[job(0x10010)], Some((0x30010, 2)), &[1, 2], &[4], false, ALL);
            let slots = run(Some(&m), &[job(0x10010)], Some((0x30010, 2)), &[1, 3], &[4], false, ALL);
            assert_eq!(a.first_difference(&slots), Some(Field::Slots));
            let leaf = run(Some(&m), &[job(0x10010)], Some((0x30010, 2)), &[1, 2], &[5], false, ALL);
            assert_eq!(a.first_difference(&leaf), Some(Field::Slots));
        }

        #[test]
        fn no_memory_and_the_flags_are_told_apart() {
            let m = memory();
            let jobs = [job(0x10010)];
            let a = run(Some(&m), &jobs, None, &[1], &[2], false, ALL);
            let none = run(None, &jobs, None, &[1], &[2], false, ALL);
            assert_eq!(a.first_difference(&none), Some(Field::NoMemory));
            let other_steps = run(Some(&m), &jobs, None, &[1], &[2], false, Steps { one: true, leaf: false, inst: false });
            assert_eq!(a.first_difference(&other_steps), Some(Field::Flags));
        }

        #[test]
        fn a_top_level_without_the_ray_query_reads_no_slots() {
            let m = memory();
            let slots_of = |_: u64| -> Option<(u32, Vec<u64>)> { panic!("no slots without the ray query path") };
            let env = ProbeEnv { flags: 0, mem: Some(&m), rt_query: false, exact: false, table_unbound: false, leaf_slots: &[], slots_of: &slots_of };
            let view = ItemView { jobs: &[], leaf_jobs: &[], dest: 0x20000, result: 0, update: false, top: Some((0x30010, 1)) };
            let mut out = Inputs::new();
            probe_item(&mut out, 0, &view, ALL, &env);
            assert!(!out.is_empty());
        }
    }
}
