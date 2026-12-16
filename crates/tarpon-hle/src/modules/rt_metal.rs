//! The title's calls into its acceleration-structure builder, recorded
//! (`TARPON_RT_METAL=1`, off by default): the first step towards ray
//! tracing on Metal's own acceleration structures (notes
//! `rt-2026-12-13.md`, stage 2a).
//!
//! Grand Theft Auto VI builds and refits its ray-tracing structures through
//! `XboxBvhBuilder.dll`, a C++ class with the D3D12 ray-tracing build
//! interface. The executable imports its constructor and destructor,
//! `BuildRaytracingAccelerationStructureBatched2X`,
//! `RehydrateRaytracingAccelerationStructureBatched2X` (structures loaded
//! prebuilt from the `*_bvh4` packs), `CopyRaytracingAccelerationStructure`,
//! `GetRaytracingAccelerationStructurePrebuildInfo` and
//! `Set64BitMortonCodes`. With the switch on, the loader binds the first
//! four to wrappers here ([`RtHooks`], as `bink`'s `SkipMovies` does): each
//! wrapper records what the call asks for and then calls the DLL's own
//! export with the same arguments, so the title runs as before.
//!
//! What is recorded ([`Census`], logged at most every five seconds while
//! calls come): builds of bottom-level structures (geometries, triangles,
//! vertex and index formats, updates) and of top-level ones (instances),
//! rehydrations, copies by mode, prebuild asks and post-build info asks by
//! type. These are what a Metal build needs to replace the builder:
//! `MTLPrimitiveAccelerationStructureDescriptor` from the geometry, an
//! instance structure from the instance descriptions.
//!
//! `TARPON_RT_METAL_DUMP=<folder>` (a Windows path, `Z:\...` for a Mac
//! folder; never a repository) also writes the inputs of the first
//! `TARPON_RT_METAL_DUMP_MAX` (64) bottom-level builds, top-level builds
//! and rehydrations into files of [`dump`]'s format, read at the call from
//! title memory as the CPU sees it, for `tools/macos/rt-metal-check.swift`
//! (Metal structures built from them, rays compared against a CPU
//! reference). Memory not committed and readable is left out (its length
//! written as 0). Geometry the GPU writes later in the same list (skinning)
//! is dumped as the CPU sees it then.
//!
//! The bounds guard (on whenever `TARPON_BVH_BUILDER=1` or `TARPON_RT_METAL=1`
//! binds the wrappers; there is no switch to turn it off): before the DLL
//! records any GPU work for a build, a rehydration or a copy, every address
//! range the call hands it (vertex, index, transform and AABB buffers, the
//! instance array and the structures it names, destination, source and
//! scratch) is checked on the CPU to lie wholly inside the title's reserved or committed
//! memory ([`guard`]). A call element that fails is left out of what the
//! DLL is given (that one build is skipped; the others in the batch run)
//! and logged with the numbers. The builder's passes read and write
//! title memory through the by-address page table, so a range that leaves
//! the title's memory (free address space: past the end of a pool) is exactly
//! an access that would miss pages. "Inside" means reserved or committed,
//! mapped or not, or one of our own reservations ([`guard::inside_by`]):
//! with `TARPON_SOFT_PAGES` pages are mapped only when touched.
//!
//! A skipped element cannot leave the title waiting: the title waits on
//! queue fences and on its own readbacks, and the fences are signalled by
//! the queue, not by the builder; the guard only leaves one element out of
//! the DLL's recorded work, so every list, barrier and signal around it is
//! still recorded and runs. A skipped build's post-build info is not
//! written (the title keeps what it initialised there) and its destination
//! keeps what it held, the same as a build the title never asked for.
//!
//! Layouts: the D3D12 structures as the Windows SDK defines them
//! (`D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` 0x30 bytes,
//! `D3D12_RAYTRACING_GEOMETRY_DESC` 0x38, `D3D12_RAYTRACING_INSTANCE_DESC`
//! 0x40). The batched form's elements are 0x50 bytes: the 0x30 of the
//! description, then the post-build info count (0x30) and pointer (0x38),
//! then 16 bytes of the console's own (read from the DLL's loop, which
//! steps 0x50 and reads the post-build descriptions there).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use tarpon_loader::{ImportResolver, Provenance, Resolution};
use tarpon_pe::ImportSymbol;

/// The builder's file name.
const DLL: &str = "XboxBvhBuilder.dll";

const BATCHED: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const REHYDRATE: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
const COPY: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";

/// The wrapped exports, in [`ORIGINALS`]' order.
const NAMES: [&str; 4] = [BATCHED, REHYDRATE, COPY, PREBUILD];

/// The DLL's own export addresses, stored before a wrapper is bound.
static ORIGINALS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];

/// Whether `TARPON_RT_METAL`'s value turns the recording on.
fn on_value(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on_value(std::env::var("TARPON_RT_METAL").ok().as_deref());
        if on {
            tracing::info!(
                "TARPON_RT_METAL=1: the title's calls into its acceleration-structure builder are recorded (then run as before)"
            );
        }
        on
    })
}

/// Resolves through `inner`, binding the title's imports of the builder's
/// build, rehydrate, copy and prebuild exports to the recording wrappers
/// when `TARPON_RT_METAL=1` asks for it (bound as before otherwise).
pub struct RtHooks<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for RtHooks<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) if dll.eq_ignore_ascii_case(DLL) && (on() || guard::wanted()) => Resolution::Found {
                address: wrap(name, address),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}

/// The wrapper for export `name` at `address`, or `address` itself.
fn wrap(name: &str, address: usize) -> usize {
    let Some(i) = NAMES.iter().position(|&n| n == name) else {
        return address;
    };
    if address == 0 {
        return address;
    }
    let first = ORIGINALS[i].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
    if first.is_err_and(|bound| bound != address) {
        tracing::warn!(name, "a second builder DLL: its calls are not recorded");
        return address;
    }
    let wrapper: usize = match i {
        0 => batched as Batched as usize,
        1 => rehydrate as Rehydrate as usize,
        2 => copy as Copy as usize,
        _ => prebuild as Prebuild as usize,
    };
    tracing::info!(
        export = short(name),
        "builder export recorded (TARPON_RT_METAL)"
    );
    wrapper
}

/// An export's method name, without the decoration.
fn short(name: &str) -> &str {
    name.trim_start_matches('?')
        .split('@')
        .next()
        .unwrap_or(name)
}

type Batched = extern "system" fn(usize, usize, u32, *const u8);
type Rehydrate = extern "system" fn(usize, usize, u32, *const u8, *const u64) -> i32;
type Copy = extern "system" fn(usize, usize, u64, u64, u32);
type Prebuild = extern "system" fn(usize, *const u8, *const u8, *mut u8);

fn original(i: usize) -> usize {
    ORIGINALS[i].load(Ordering::Acquire)
}

/// `BuildRaytracingAccelerationStructureBatched2X(this, list, count, descs)`.
extern "system" fn batched(this: usize, list: usize, count: u32, descs: *const u8) {
    // SAFETY: bound only once the original is stored; same signature.
    let f: Batched = unsafe { std::mem::transmute::<usize, Batched>(original(0)) };
    if descs.is_null() || count == 0 {
        return f(this, list, count, descs);
    }
    let n = count as usize;
    // SAFETY: the title passes `count` elements of 0x50 bytes.
    let all = unsafe { std::slice::from_raw_parts(descs, n * BATCHED_STRIDE) };
    let mem = guard::TitleMemory::default();
    let mut kept: Vec<u8> = Vec::new();
    let mut skipped = 0usize;
    if on() {
        super::rt_metal_build::begin_batch(list);
    }
    for (k, element) in all.as_chunks::<BATCHED_STRIDE>().0.iter().enumerate() {
        if on() {
            record_build(element, true, list);
        }
        match guard::check_build(&parse_build(element), &mem, &guard::sizes_for(element)) {
            Ok(()) => kept.extend_from_slice(element),
            Err(o) => {
                skipped += 1;
                guard::report("build", k, &o);
            }
        }
    }
    if on() {
        super::rt_metal_build::end_batch();
    }
    if skipped == 0 {
        return f(this, list, count, descs);
    }
    if !kept.is_empty() {
        f(
            this,
            list,
            (kept.len() / BATCHED_STRIDE) as u32,
            kept.as_ptr(),
        );
    }
}

/// `RehydrateRaytracingAccelerationStructureBatched2X(this, list, count,
/// descs, sources)`: `sources`, when given, holds each structure's
/// serialized source in place of the description's source field.
extern "system" fn rehydrate(
    this: usize,
    list: usize,
    count: u32,
    descs: *const u8,
    sources: *const u64,
) -> i32 {
    // SAFETY: as in `batched`.
    let f: Rehydrate = unsafe { std::mem::transmute::<usize, Rehydrate>(original(1)) };
    if descs.is_null() || count == 0 {
        return f(this, list, count, descs, sources);
    }
    let mem = guard::TitleMemory::default();
    let mut kept: Vec<u8> = Vec::new();
    let mut kept_sources: Vec<u64> = Vec::new();
    let mut skipped = 0usize;
    if on() {
        super::rt_metal_build::begin_batch(list);
    }
    for k in 0..count as usize {
        // SAFETY: the title passes `count` descriptions of 0x30 bytes.
        let desc = unsafe { std::slice::from_raw_parts(descs.add(k * DESC_SIZE), DESC_SIZE) };
        let source = if sources.is_null() {
            None
        } else {
            // SAFETY: a source array, when given, holds `count` addresses.
            Some(unsafe { sources.add(k).read_unaligned() })
        };
        if on() {
            record_rehydrate(desc, source, list);
        }
        let b = parse_build(desc);
        match guard::check_rehydrate(&b, source, &mem) {
            Ok(()) => {
                kept.extend_from_slice(desc);
                kept_sources.push(source.unwrap_or(0));
            }
            Err(o) => {
                skipped += 1;
                guard::report("rehydrate", k, &o);
            }
        }
    }
    if on() {
        super::rt_metal_build::end_batch();
    }
    if skipped == 0 {
        return f(this, list, count, descs, sources);
    }
    if kept.is_empty() {
        return 0;
    }
    let sources = if sources.is_null() {
        std::ptr::null()
    } else {
        kept_sources.as_ptr()
    };
    f(
        this,
        list,
        (kept.len() / DESC_SIZE) as u32,
        kept.as_ptr(),
        sources,
    )
}

/// `CopyRaytracingAccelerationStructure(this, list, dest, source, mode)`.
extern "system" fn copy(this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    if on() {
        census(|c| *c.copies.entry(mode).or_default() += 1);
    }
    if let Err(o) = guard::check_copy(dest, source, &guard::TitleMemory::default()) {
        guard::report("copy", 0, &o);
        return;
    }
    // SAFETY: as in `batched`.
    let f: Copy = unsafe { std::mem::transmute::<usize, Copy>(original(2)) };
    f(this, list, dest, source, mode)
}

/// `GetRaytracingAccelerationStructurePrebuildInfo(this, inputs, stream, info)`.
extern "system" fn prebuild(this: usize, inputs: *const u8, stream: *const u8, info: *mut u8) {
    if on() && !inputs.is_null() {
        // SAFETY: the inputs structure is 0x18 bytes.
        let words = unsafe { std::slice::from_raw_parts(inputs, INPUTS_SIZE) };
        let kind = u32_at(words, 0);
        census(|c| *c.prebuilds.entry(kind).or_default() += 1);
    }
    // SAFETY: as in `batched`.
    let f: Prebuild = unsafe { std::mem::transmute::<usize, Prebuild>(original(3)) };
    f(this, inputs, stream, info);
    if !inputs.is_null() && !info.is_null() {
        // SAFETY: the inputs structure is 0x18 bytes, the info 0x18 (three
        // u64), written by the call just made.
        let (i, o) = unsafe {
            (
                std::slice::from_raw_parts(inputs, INPUTS_SIZE),
                std::slice::from_raw_parts(info as *const u8, 0x18),
            )
        };
        guard::note_prebuild(i, o);
    }
}

/// The size the title's prebuild answer gave for a build element's inputs, 0 when none (never a guess: the exact
/// BVH writes that many bytes at the destination).
pub(crate) fn result_size(element: &[u8], _flags: u32, _geoms: &[Option<Geometry>]) -> u64 {
    guard::sizes_for(element).result
}

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`'s size.
const DESC_SIZE: usize = 0x30;
/// The batched form's element size.
const BATCHED_STRIDE: usize = 0x50;
/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`' size.
const INPUTS_SIZE: usize = 0x18;
/// `D3D12_RAYTRACING_GEOMETRY_DESC`'s size.
const GEOMETRY_SIZE: usize = 0x38;
/// `D3D12_RAYTRACING_INSTANCE_DESC`'s size.
const INSTANCE_SIZE: usize = 0x40;

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE`.
const PERFORM_UPDATE: u32 = 0x20;
/// `D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS`.
const ARRAY_OF_POINTERS: u32 = 1;

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap_or_default())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap_or_default())
}

/// A build description's fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Build {
    pub dest: u64,
    /// 0: top level, 1: bottom level.
    pub kind: u32,
    pub flags: u32,
    pub count: u32,
    pub layout: u32,
    /// Instance descriptions' GPU address (top level) or the geometry
    /// descriptions' (or pointers') CPU address (bottom level).
    pub descs: u64,
    pub source: u64,
    /// The scratch memory's GPU address (builds only).
    pub scratch: u64,
}

pub(crate) fn parse_build(d: &[u8]) -> Build {
    Build {
        dest: u64_at(d, 0),
        kind: u32_at(d, 8),
        flags: u32_at(d, 0xC),
        count: u32_at(d, 0x10),
        layout: u32_at(d, 0x14),
        descs: u64_at(d, 0x18),
        source: u64_at(d, 0x20),
        scratch: u64_at(d, 0x28),
    }
}

/// A triangle geometry description's fields (`Kind 0`), or an AABB one's
/// count (`kind 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Geometry {
    pub kind: u32,
    pub flags: u32,
    pub transform: u64,
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub index_buffer: u64,
    pub vertex_buffer: u64,
    pub vertex_stride: u64,
    /// AABBs: their count.
    pub aabbs: u64,
    /// AABBs: the first one's address and the stride.
    pub aabb_start: u64,
    pub aabb_stride: u64,
}

pub(crate) fn parse_geometry(g: &[u8]) -> Geometry {
    let kind = u32_at(g, 0);
    let flags = u32_at(g, 4);
    if kind == 1 {
        return Geometry {
            kind,
            flags,
            aabbs: u64_at(g, 8),
            aabb_start: u64_at(g, 0x10),
            aabb_stride: u64_at(g, 0x18),
            ..Default::default()
        };
    }
    Geometry {
        kind,
        flags,
        transform: u64_at(g, 8),
        index_format: u32_at(g, 0x10),
        vertex_format: u32_at(g, 0x14),
        index_count: u32_at(g, 0x18),
        vertex_count: u32_at(g, 0x1C),
        index_buffer: u64_at(g, 0x20),
        vertex_buffer: u64_at(g, 0x28),
        vertex_stride: u64_at(g, 0x30),
        aabbs: 0,
        aabb_start: 0,
        aabb_stride: 0,
    }
}

impl Geometry {
    /// Triangles: a third of the indices, or of the vertices without
    /// indices (`DXGI_FORMAT_UNKNOWN`).
    pub fn triangles(&self) -> u64 {
        if self.kind != 0 {
            return 0;
        }
        u64::from(if self.index_format == 0 {
            self.vertex_count
        } else {
            self.index_count
        }) / 3
    }

    /// The bytes an index takes, for the formats a build takes.
    pub fn index_bytes(&self) -> Option<usize> {
        match self.index_format {
            0 => Some(0),
            42 => Some(4), // R32_UINT
            57 => Some(2), // R16_UINT
            _ => None,
        }
    }
}

/// What the title asked of its builder since the last report, and in all.
#[derive(Default)]
pub(crate) struct Census {
    pub blas_builds: u64,
    pub blas_updates: u64,
    pub tlas_builds: u64,
    pub tlas_updates: u64,
    pub geometries: u64,
    pub aabb_geometries: u64,
    pub triangles: u64,
    pub instances: u64,
    pub max_instances: u32,
    pub max_triangles: u64,
    /// (vertex format, index format, geometry flags) -> geometries.
    pub formats: BTreeMap<(u32, u32, u32), u64>,
    /// Build flags -> builds.
    pub flags: BTreeMap<u32, u64>,
    pub rehydrated: u64,
    pub copies: BTreeMap<u32, u64>,
    pub prebuilds: BTreeMap<u32, u64>,
    /// Post-build info type -> asks.
    pub postbuild: BTreeMap<u32, u64>,
    /// Unknown console words of the batched form seen non-zero.
    pub console_words: u64,
}

impl Census {
    /// Records one build description (`batched`: the 0x50-byte element)
    /// and its geometry, read through `geometry(k)`.
    pub fn build(
        &mut self,
        b: &Build,
        element: &[u8],
        geometry: &mut dyn FnMut(u32) -> Option<Geometry>,
    ) {
        let update = b.flags & PERFORM_UPDATE != 0;
        *self.flags.entry(b.flags).or_default() += 1;
        if element.len() >= BATCHED_STRIDE && element[0x40..0x50].iter().any(|&x| x != 0) {
            self.console_words += 1;
        }
        if b.kind == 0 {
            self.tlas_builds += 1;
            self.tlas_updates += u64::from(update);
            self.instances += u64::from(b.count);
            self.max_instances = self.max_instances.max(b.count);
            return;
        }
        self.blas_builds += 1;
        self.blas_updates += u64::from(update);
        let mut triangles = 0;
        for k in 0..b.count {
            let Some(g) = geometry(k) else { continue };
            self.geometries += 1;
            if g.kind == 1 {
                self.aabb_geometries += 1;
                continue;
            }
            triangles += g.triangles();
            *self
                .formats
                .entry((g.vertex_format, g.index_format, g.flags))
                .or_default() += 1;
        }
        self.triangles += triangles;
        self.max_triangles = self.max_triangles.max(triangles);
    }

    pub fn line(&self) -> String {
        let map = |m: &BTreeMap<u32, u64>| {
            m.iter()
                .map(|(k, n)| format!("{k:#x}:{n}"))
                .collect::<Vec<_>>()
                .join(" ")
        };
        let formats = self
            .formats
            .iter()
            .map(|((v, i, f), n)| format!("v{v}/i{i}/f{f}:{n}"))
            .collect::<Vec<_>>()
            .join(" ");
        format!(
            "bottom-level builds {} ({} updates; {} geometries, {} of AABBs; {} triangles, at most {} in one), \
             top-level builds {} ({} updates; {} instances, at most {} in one), rehydrated {}, \
             copies by mode [{}], prebuild asks by type [{}], post-build asks by type [{}], build flags [{}], \
             formats (vertex/index/geometry flags) [{}], console words set in {}",
            self.blas_builds,
            self.blas_updates,
            self.geometries,
            self.aabb_geometries,
            self.triangles,
            self.max_triangles,
            self.tlas_builds,
            self.tlas_updates,
            self.instances,
            self.max_instances,
            self.rehydrated,
            map(&self.copies),
            map(&self.prebuilds),
            map(&self.postbuild),
            map(&self.flags),
            formats,
            self.console_words,
        )
    }
}

struct State {
    census: Census,
    since: Option<Instant>,
    calls: u64,
}

static STATE: Mutex<State> = Mutex::new(State {
    census: Census {
        blas_builds: 0,
        blas_updates: 0,
        tlas_builds: 0,
        tlas_updates: 0,
        geometries: 0,
        aabb_geometries: 0,
        triangles: 0,
        instances: 0,
        max_instances: 0,
        max_triangles: 0,
        formats: BTreeMap::new(),
        flags: BTreeMap::new(),
        rehydrated: 0,
        copies: BTreeMap::new(),
        prebuilds: BTreeMap::new(),
        postbuild: BTreeMap::new(),
        console_words: 0,
    },
    since: None,
    calls: 0,
});

/// Runs `f` on the census, then reports it if five seconds have passed
/// since the last report (the counts are since the start).
fn census(f: impl FnOnce(&mut Census)) {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    f(&mut s.census);
    s.calls += 1;
    let now = Instant::now();
    let due = s
        .since
        .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(5));
    if due {
        s.since = Some(now);
        tracing::info!(
            calls = s.calls,
            "builder calls so far (TARPON_RT_METAL): {}",
            s.census.line()
        );
    }
}

/// Copies `len` bytes of title memory at `address` if every page of it is
/// committed and readable, else `None`.
#[cfg(windows)]
fn read_memory(address: u64, len: usize) -> Option<Vec<u8>> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    if address == 0 || len == 0 {
        return None;
    }
    let start = usize::try_from(address).ok()?;
    let end = start.checked_add(len)?;
    let mut at = start;
    while at < end {
        // SAFETY: zeroed plain data, filled by the query.
        let mut q: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of an address; nothing is dereferenced.
        let got = unsafe {
            VirtualQuery(
                at as *const std::ffi::c_void,
                &mut q,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0
            || q.State != MEM_COMMIT
            || q.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0
            || q.Protect == 0
        {
            return None;
        }
        at = (q.BaseAddress as usize).checked_add(q.RegionSize)?;
    }
    let mut out = vec![0u8; len];
    // SAFETY: every page of the range is committed and readable (above).
    unsafe { std::ptr::copy_nonoverlapping(start as *const u8, out.as_mut_ptr(), len) };
    Some(out)
}

#[cfg(not(windows))]
fn read_memory(_address: u64, _len: usize) -> Option<Vec<u8>> {
    None
}

/// The geometry description `k` of bottom-level build `b`, read where the
/// description says (an array, or an array of pointers).
fn geometry_of(b: &Build, k: u32) -> Option<Geometry> {
    let at = if b.layout == ARRAY_OF_POINTERS {
        let p = read_memory(b.descs + 8 * u64::from(k), 8)?;
        u64_at(&p, 0)
    } else {
        b.descs + GEOMETRY_SIZE as u64 * u64::from(k)
    };
    read_memory(at, GEOMETRY_SIZE).map(|g| parse_geometry(&g))
}

fn record_build(element: &[u8], batched: bool, list: usize) {
    let b = parse_build(element);
    if batched && element.len() >= BATCHED_STRIDE {
        let n = u32_at(element, 0x30);
        let p = u64_at(element, 0x38);
        for k in 0..n {
            if let Some(d) = read_memory(p + 16 * u64::from(k), 16) {
                let kind = u32_at(&d, 8);
                census(|c| *c.postbuild.entry(kind).or_default() += 1);
            }
        }
    }
    let mut cache: Vec<Option<Geometry>> = Vec::new();
    if b.kind == 1 {
        cache = (0..b.count.min(4096)).map(|k| geometry_of(&b, k)).collect();
    }
    census(|c| {
        c.build(&b, element, &mut |k| {
            cache.get(k as usize).copied().flatten()
        })
    });
    dump::build(&b, &cache);
    if b.kind == 0 {
        super::rt_metal_build::build_top(
            list,
            b.dest,
            b.descs,
            b.count,
            guard::sizes_for(element).result,
        );
    }
    if b.kind == 1 {
        if rebuild_skip::unchanged(&b, &cache) {
            return;
        }
        super::rt_metal_build::build_bottom(
            list,
            b.dest,
            b.source,
            b.flags & PERFORM_UPDATE != 0,
            b.flags,
            b.count,
            b.descs,
            &cache,
            result_size(element, b.flags, &cache),
        );
    }
}

/// `TARPON_RT_REBUILD_SKIP=1` (off by default): a full bottom-level build whose inputs are byte for byte those
/// of the last build at the same destination is not made again. The inputs are the geometry descriptions, the
/// transforms and the vertex and index bytes themselves, hashed here on the CPU: only when every range reads
/// (title memory a GPU wrote is not readable here, and then nothing is skipped: the inputs cannot be told
/// unchanged). Counted and said every 1000 skips, so a run shows what it would save.
mod rebuild_skip {
    use super::*;
    use std::collections::HashMap;
    use std::hash::{Hash, Hasher};

    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("TARPON_RT_REBUILD_SKIP").is_ok_and(|v| v.trim() == "1"))
    }

    static LAST: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
    static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static UNREADABLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    /// The hash of a build's inputs; `None` when a range does not read (or is a packed index buffer, whose
    /// length the description does not give).
    fn inputs(b: &Build, geometries: &[Option<Geometry>]) -> Option<u64> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (b.flags, b.count).hash(&mut h);
        for g in geometries {
            let g = (*g)?;
            (
                g.kind,
                g.flags,
                g.index_format,
                g.vertex_format,
                g.index_count,
                g.vertex_count,
                g.vertex_stride,
            )
                .hash(&mut h);
            if g.kind != 0 {
                return None;
            }
            if g.transform != 0 {
                read_memory(g.transform, 48)?.hash(&mut h);
            }
            let stride = g.vertex_stride & 0x7FFF;
            let vlen = u64::from(g.vertex_count.saturating_sub(1)) * stride
                + guard::vertex_bytes(g.vertex_format);
            read_memory(g.vertex_buffer, usize::try_from(vlen).ok()?)?.hash(&mut h);
            match g.index_format {
                0 => {}
                42 | 57 => {
                    let ib = if g.index_format == 42 { 4 } else { 2 };
                    read_memory(g.index_buffer, g.index_count as usize * ib)?.hash(&mut h);
                }
                _ => return None,
            }
        }
        Some(h.finish())
    }

    /// Whether this full build repeats the last one at its destination.
    pub(super) fn unchanged(b: &Build, geometries: &[Option<Geometry>]) -> bool {
        if !on() || b.flags & PERFORM_UPDATE != 0 {
            return false;
        }
        let Some(hash) = inputs(b, geometries) else {
            UNREADABLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return false;
        };
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let same = last.get_or_insert_with(HashMap::new).insert(b.dest, hash) == Some(hash);
        if same {
            let n = SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n == 1 || n.is_multiple_of(1000) {
                tracing::info!(
                    skipped = n,
                    unreadable = UNREADABLE.load(std::sync::atomic::Ordering::Relaxed),
                    "TARPON_RT_REBUILD_SKIP: full builds with the inputs of the last one at their destination, not made again"
                );
            }
        }
        same
    }
}

fn record_rehydrate(desc: &[u8], source: Option<u64>, list: usize) {
    let b = parse_build(desc);
    census(|c| c.rehydrated += 1);
    dump::rehydrate(&b, source.unwrap_or(b.source));
    // A rehydrate is a full build from the call's own geometry descriptions: the dehydrated bytes are not read
    // (the console's LeafRehydration takes its leaves from those geometry buffers too; the dehydrated tree only
    // holds the topology). The structure is ours, made like a build's, at the title's destination.
    if b.kind == 1 {
        let cache: Vec<Option<Geometry>> =
            (0..b.count.min(4096)).map(|k| geometry_of(&b, k)).collect();
        super::rt_metal_build::build_bottom(
            list,
            b.dest,
            0,
            false,
            b.flags & !PERFORM_UPDATE,
            b.count,
            b.descs,
            &cache,
            result_size(desc, b.flags, &cache),
        );
    }
}

/// The dump files (`TARPON_RT_METAL_DUMP`), little endian:
///
/// ```text
/// "MRTD" u32 version (1) u32 kind (1 bottom level, 2 top level, 3 rehydrate)
/// u32 build flags u64 dest u64 source u32 count
/// kind 1, per geometry: u32 kind u32 flags u32 vertex format u32 index format
///   u32 vertex count u32 index count u64 vertex stride
///   u64 n, n bytes of the 3x4 transform (0 or 48)
///   u64 n, n bytes of vertices (from the first, vertex count x stride)
///   u64 n, n bytes of indices
/// kind 2: u64 n, n bytes of instance descriptions (count x 64)
/// kind 3: u64 n, n bytes of the serialized source's start (up to 256)
/// ```
pub(crate) mod dump {
    use super::*;

    /// The most bytes one buffer of one geometry is dumped with.
    const MOST: usize = 256 << 20;

    struct Dumps {
        dir: Option<std::path::PathBuf>,
        max: usize,
        written: [usize; 3],
    }

    static DUMPS: Mutex<Option<Dumps>> = Mutex::new(None);

    fn with(kind: usize, f: impl FnOnce(&std::path::Path, usize)) {
        let mut g = DUMPS.lock().unwrap_or_else(|e| e.into_inner());
        let d = g.get_or_insert_with(|| {
            let dir = std::env::var_os("TARPON_RT_METAL_DUMP")
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from);
            let max = std::env::var("TARPON_RT_METAL_DUMP_MAX")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(64);
            if let Some(dir) = &dir {
                let made = std::fs::create_dir_all(dir);
                tracing::info!(dir = %dir.display(), max, ok = made.is_ok(), "builder inputs dumped (TARPON_RT_METAL_DUMP)");
            }
            Dumps {
                dir,
                max,
                written: [0; 3],
            }
        });
        let Some(dir) = d.dir.clone() else { return };
        if d.written[kind] >= d.max {
            return;
        }
        let n = d.written[kind];
        d.written[kind] += 1;
        drop(g);
        f(&dir, n);
    }

    pub(crate) fn header(out: &mut Vec<u8>, kind: u32, b: &Build) {
        out.extend_from_slice(b"MRTD");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&b.flags.to_le_bytes());
        out.extend_from_slice(&b.dest.to_le_bytes());
        out.extend_from_slice(&b.source.to_le_bytes());
        out.extend_from_slice(&b.count.to_le_bytes());
    }

    pub(crate) fn blob(out: &mut Vec<u8>, bytes: Option<&[u8]>) {
        let bytes = bytes.unwrap_or_default();
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    }

    /// A bottom-level build's file, from its geometry and `read` (title
    /// memory).
    pub(crate) fn blas_file(
        b: &Build,
        geometry: &[Option<Geometry>],
        read: &dyn Fn(u64, usize) -> Option<Vec<u8>>,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        header(&mut out, 1, b);
        for g in geometry {
            let g = g.unwrap_or_default();
            for w in [
                g.kind,
                g.flags,
                g.vertex_format,
                g.index_format,
                g.vertex_count,
                g.index_count,
            ] {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out.extend_from_slice(&g.vertex_stride.to_le_bytes());
            let transform = (g.transform != 0).then(|| read(g.transform, 48)).flatten();
            blob(&mut out, transform.as_deref());
            let vlen = (g.vertex_stride as usize).saturating_mul(g.vertex_count as usize);
            let vertices = (g.kind == 0 && vlen <= MOST)
                .then(|| read(g.vertex_buffer, vlen))
                .flatten();
            blob(&mut out, vertices.as_deref());
            let ilen = g.index_bytes().unwrap_or(0) * g.index_count as usize;
            let indices = (g.kind == 0 && ilen > 0 && ilen <= MOST)
                .then(|| read(g.index_buffer, ilen))
                .flatten();
            blob(&mut out, indices.as_deref());
        }
        out
    }

    pub(crate) fn build(b: &Build, geometry: &[Option<Geometry>]) {
        // Updates refit what a build made: the first build is enough.
        if b.flags & PERFORM_UPDATE != 0 {
            return;
        }
        let kind = if b.kind == 1 { 0 } else { 1 };
        with(kind, |dir, n| {
            let (name, bytes) = if b.kind == 1 {
                (
                    format!("blas-{n:04}.mrtd"),
                    blas_file(b, geometry, &read_memory),
                )
            } else {
                let mut out = Vec::new();
                header(&mut out, 2, b);
                let len = INSTANCE_SIZE * b.count as usize;
                blob(&mut out, read_memory(b.descs, len).as_deref());
                (format!("tlas-{n:04}.mrtd"), out)
            };
            let _ = std::fs::write(dir.join(name), bytes);
        });
    }

    pub(crate) fn rehydrate(b: &Build, source: u64) {
        with(2, |dir, n| {
            let mut out = Vec::new();
            let b = Build { source, ..*b };
            header(&mut out, 3, &b);
            // The whole serialized structure when its header (D3D12's serialized header: 32 bytes of driver
            // identifier, then the size including the header, then the deserialized size) says it fits in
            // `TARPON_RT_METAL_DUMP_SOURCE_MAX` bytes (default 16 MiB): the ground truth of the format the
            // title's traversal reads. Else as much of the start as is readable.
            // The size words of the first 256 bytes are not D3D12's layout (rtdump1 showed a different
            // header), so the length is not read from the header: the largest of `most`, halving down to
            // 4 KiB, that is wholly readable (stops at an unmapped page). Early bytes are the tree.
            let most: usize = std::env::var("TARPON_RT_METAL_DUMP_SOURCE_MAX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4 << 20);
            let mut len = most;
            let mut start = None;
            while len >= 256 && start.is_none() {
                start = read_memory(source, len);
                len /= 2;
            }
            blob(&mut out, start.as_deref());
            let _ = std::fs::write(dir.join(format!("rehydrate-{n:04}.mrtd")), out);
        });
    }
}

/// The bounds guard: what the builder is handed, checked before the DLL
/// turns it into GPU work. Plain functions over a [`Mem`] (the title's
/// memory as the CPU sees it), so the tests run everywhere.
pub(crate) mod guard {
    use super::*;

    /// A range is at most this long (16 GiB): longer is a wrong count or
    /// stride, never a buffer.
    pub const MOST_RANGE: u64 = 1 << 34;
    /// Most geometries in one bottom-level structure.
    pub const MOST_GEOMETRIES: u32 = 1 << 16;
    /// Most instances in one top-level structure.
    pub const MOST_INSTANCES: u32 = 1 << 20;

    /// The title's memory as the CPU sees it.
    pub trait Mem {
        /// Whether every byte of `[at, at + len)` is title memory: reserved
        /// or committed, mapped or not (see [`inside_by`]).
        fn inside(&self, at: u64, len: u64) -> bool;
        /// A copy of the bytes, if committed and readable.
        fn read(&self, at: u64, len: usize) -> Option<Vec<u8>>;
    }

    /// A range that leaves the title's memory, or a count or stride that
    /// cannot be one.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct Overrun {
        pub what: &'static str,
        pub start: u64,
        pub len: u64,
        /// The build's own numbers for the log: count, flags, dest.
        pub note: String,
    }

    fn over(what: &'static str, start: u64, len: u64) -> Overrun {
        Overrun {
            what,
            start,
            len,
            note: String::new(),
        }
    }

    /// `Ok` if `[start, start + len)` is inside the title's memory (an empty one is
    /// always fine).
    pub fn range(mem: &dyn Mem, what: &'static str, start: u64, len: u64) -> Result<(), Overrun> {
        if len == 0 {
            return Ok(());
        }
        if start == 0 || len > MOST_RANGE || start.checked_add(len).is_none() {
            return Err(over(what, start, len));
        }
        if !mem.inside(start, len) {
            return Err(over(what, start, len));
        }
        Ok(())
    }

    /// The bytes one vertex of `format` (DXGI) takes; the formats ray
    /// tracing takes, 1 for any other (only the first byte is then known).
    pub fn vertex_bytes(format: u32) -> u64 {
        match format {
            6 => 12,      // R32G32B32_FLOAT
            2 => 16,      // R32G32B32A32_FLOAT
            10 | 13 => 8, // R16G16B16A16_FLOAT, _SNORM
            16 => 8,      // R32G32_FLOAT
            34 | 37 => 4, // R16G16_FLOAT, _SNORM
            24 => 4,      // R10G10B10A2_UNORM
            49 | 51 => 2, // R8G8_UNORM, _SNORM
            _ => 1,
        }
    }

    /// The bytes one index of `format` takes (`None`: not an index format).
    pub fn index_bytes(format: u32) -> Option<u64> {
        match format {
            0 => Some(0),
            42 | 39 => Some(4), // R32_UINT, R32_TYPELESS
            57 | 53 => Some(2), // R16_UINT, R16_TYPELESS
            _ => None,
        }
    }

    /// The sizes the title's own prebuild ask returned for a structure.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct Sizes {
        pub result: u64,
        pub scratch: u64,
        pub update_scratch: u64,
    }

    /// Prebuild answers by the inputs they were asked for (the 0x18 bytes
    /// of `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS`).
    static PREBUILT: Mutex<Option<HashMap<[u8; INPUTS_SIZE], Sizes>>> = Mutex::new(None);

    pub fn note_prebuild(inputs: &[u8], info: &[u8]) {
        let Ok(key) = <[u8; INPUTS_SIZE]>::try_from(inputs) else {
            return;
        };
        let sizes = Sizes {
            result: u64_at(info, 0),
            scratch: u64_at(info, 8),
            update_scratch: u64_at(info, 0x10),
        };
        let mut g = PREBUILT.lock().unwrap_or_else(|e| e.into_inner());
        let map = g.get_or_insert_with(HashMap::new);
        if map.len() >= 8192 {
            map.clear();
        }
        map.insert(key, sizes);
    }

    #[allow(dead_code)]
    static SHAPES: Mutex<Option<HashMap<u64, Sizes>>> = Mutex::new(None);

    #[allow(dead_code)]
    pub fn sizes_of(info: &[u8]) -> Sizes {
        Sizes {
            result: u64_at(info, 0),
            scratch: u64_at(info, 8),
            update_scratch: u64_at(info, 0x10),
        }
    }

    /// Keeps a prebuild answer by the shape of its geometries ([`super::shape_of`]).
    #[allow(dead_code)]
    pub fn note_shape(shape: u64, sizes: Sizes) {
        let mut g = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
        let map = g.get_or_insert_with(HashMap::new);
        if map.len() >= 65536 {
            map.clear();
        }
        // The largest answer seen for a shape: never smaller than any structure of it.
        let e = map.entry(shape).or_default();
        if sizes.result > e.result {
            *e = sizes;
        }
    }

    #[allow(dead_code)]
    pub fn sizes_by_shape(shape: u64) -> Sizes {
        SHAPES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| m.get(&shape).copied())
            .unwrap_or_default()
    }

    /// The sizes asked for the inputs inside a build element (bytes 8 to
    /// 0x20), zero where the title never asked.
    pub fn sizes_for(element: &[u8]) -> Sizes {
        let Some(inputs) = element.get(8..8 + INPUTS_SIZE) else {
            return Sizes::default();
        };
        let Ok(key) = <[u8; INPUTS_SIZE]>::try_from(inputs) else {
            return Sizes::default();
        };
        PREBUILT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|m| m.get(&key).copied())
            .unwrap_or_default()
    }

    fn geometry_at(mem: &dyn Mem, b: &Build, k: u32) -> Result<Geometry, Overrun> {
        let at = if b.layout == ARRAY_OF_POINTERS {
            let p = mem
                .read(b.descs + 8 * u64::from(k), 8)
                .ok_or_else(|| over("geometry pointer", b.descs + 8 * u64::from(k), 8))?;
            u64_at(&p, 0)
        } else {
            b.descs + GEOMETRY_SIZE as u64 * u64::from(k)
        };
        mem.read(at, GEOMETRY_SIZE)
            .map(|g| parse_geometry(&g))
            .ok_or_else(|| over("geometry description", at, GEOMETRY_SIZE as u64))
    }

    /// One triangle or AABB geometry's buffers.
    pub fn check_geometry(mem: &dyn Mem, g: &Geometry) -> Result<(), Overrun> {
        if g.kind == 1 {
            if g.aabbs > MOST_RANGE / 24 {
                return Err(over("AABB count", g.aabb_start, g.aabbs));
            }
            let len = match g.aabbs {
                0 => 0,
                n => (n - 1)
                    .saturating_mul(g.aabb_stride)
                    .saturating_add(24)
                    .max(24),
            };
            if g.aabbs > 0 && g.aabb_start == 0 {
                return Err(over("AABBs", 0, len));
            }
            return range(mem, "AABBs", g.aabb_start, len);
        }
        if g.kind != 0 {
            return Err(over("geometry kind", u64::from(g.kind), 0));
        }
        if g.transform != 0 {
            range(mem, "transform", g.transform, 48)?;
        }
        if g.vertex_count > 0 {
            let len = u64::from(g.vertex_count - 1)
                .saturating_mul(g.vertex_stride)
                .saturating_add(vertex_bytes(g.vertex_format));
            range(mem, "vertex buffer", g.vertex_buffer, len)?;
        }
        let Some(ib) = index_bytes(g.index_format) else {
            return Err(over("index format", u64::from(g.index_format), 0));
        };
        if ib > 0 && g.index_count > 0 {
            range(
                mem,
                "index buffer",
                g.index_buffer,
                ib * u64::from(g.index_count),
            )?;
        }
        Ok(())
    }

    /// One build element: every range it names.
    pub fn check_build(b: &Build, mem: &dyn Mem, sizes: &Sizes) -> Result<(), Overrun> {
        let tag = |mut o: Overrun| {
            o.note = format!(
                "type {} flags {:#x} count {} layout {} dest {:#x} scratch {:#x} source {:#x} \
                 sized by the title's prebuild ask: result {:#x} scratch {:#x} update scratch {:#x}",
                b.kind,
                b.flags,
                b.count,
                b.layout,
                b.dest,
                b.scratch,
                b.source,
                sizes.result,
                sizes.scratch,
                sizes.update_scratch
            );
            o
        };
        check_build_inner(b, mem, sizes).map_err(tag)
    }

    fn check_build_inner(b: &Build, mem: &dyn Mem, sizes: &Sizes) -> Result<(), Overrun> {
        let update = b.flags & PERFORM_UPDATE != 0;
        if b.dest == 0 {
            return Err(over("destination", 0, sizes.result));
        }
        range(mem, "destination", b.dest, sizes.result.max(1))?;
        if b.scratch != 0 {
            let want = if update {
                sizes.update_scratch
            } else {
                sizes.scratch
            };
            range(mem, "scratch", b.scratch, want.max(1))?;
        }
        if update || b.source != 0 {
            range(mem, "source structure", b.source, 1)?;
        }
        if b.kind == 0 {
            if b.count > MOST_INSTANCES {
                return Err(over("instance count", u64::from(b.count), 0));
            }
            let n = u64::from(b.count);
            let per = if b.layout == ARRAY_OF_POINTERS {
                8
            } else {
                INSTANCE_SIZE as u64
            };
            range(mem, "instance descriptions", b.descs, n * per)?;
            if b.layout == ARRAY_OF_POINTERS {
                for k in 0..n {
                    let Some(p) = mem.read(b.descs + 8 * k, 8) else {
                        break;
                    };
                    let at = u64_at(&p, 0);
                    range(mem, "instance description", at, INSTANCE_SIZE as u64)?;
                    check_instance(mem, at)?;
                }
            } else if let Some(all) = mem.read(b.descs, (n as usize) * INSTANCE_SIZE) {
                for one in all.as_chunks::<INSTANCE_SIZE>().0 {
                    check_instance_bytes(mem, one)?;
                }
            }
            return Ok(());
        }
        if b.count > MOST_GEOMETRIES {
            return Err(over("geometry count", u64::from(b.count), 0));
        }
        let n = u64::from(b.count);
        range(
            mem,
            "geometry descriptions",
            b.descs,
            n * if b.layout == ARRAY_OF_POINTERS {
                8
            } else {
                GEOMETRY_SIZE as u64
            },
        )?;
        for k in 0..b.count {
            check_geometry(mem, &geometry_at(mem, b, k)?)?;
        }
        Ok(())
    }

    fn check_instance(mem: &dyn Mem, at: u64) -> Result<(), Overrun> {
        match mem.read(at, INSTANCE_SIZE) {
            Some(one) => check_instance_bytes(mem, &one),
            None => Ok(()),
        }
    }

    /// An instance names its bottom-level structure at 0x38 (0: inactive).
    fn check_instance_bytes(mem: &dyn Mem, one: &[u8]) -> Result<(), Overrun> {
        let structure = u64_at(one, 0x38);
        if structure == 0 {
            return Ok(());
        }
        range(mem, "instance's bottom-level structure", structure, 1)
    }

    /// A rehydration: the destination and the serialized source (from the
    /// array when given, else the description's field).
    pub fn check_rehydrate(b: &Build, source: Option<u64>, mem: &dyn Mem) -> Result<(), Overrun> {
        let source = source.unwrap_or(b.source);
        let tag = |mut o: Overrun| {
            o.note = format!(
                "rehydrate type {} dest {:#x} source {:#x}",
                b.kind, b.dest, source
            );
            o
        };
        let go = || {
            if b.dest == 0 {
                return Err(over("destination", 0, 1));
            }
            range(mem, "destination", b.dest, 1)?;
            if source == 0 {
                return Err(over("serialized source", 0, 16));
            }
            range(mem, "serialized source", source, 16)
        };
        go().map_err(tag)
    }

    /// A copy: both structures' first bytes.
    pub fn check_copy(dest: u64, source: u64, mem: &dyn Mem) -> Result<(), Overrun> {
        for (what, at) in [("copy destination", dest), ("copy source", source)] {
            if at == 0 {
                return Err(over(what, 0, 1));
            }
            range(mem, what, at, 1)?;
        }
        Ok(())
    }

    /// Whether the guard is wanted without `TARPON_RT_METAL`: when the
    /// title's builder is asked to run (`TARPON_BVH_BUILDER=1`).
    pub fn wanted() -> bool {
        static WANTED: OnceLock<bool> = OnceLock::new();
        *WANTED.get_or_init(|| {
            let w = wanted_value(std::env::var_os("TARPON_BVH_BUILDER").as_deref());
            if w {
                tracing::info!(
                    "ray-tracing builder bounds guard on (TARPON_BVH_BUILDER=1): builds, rehydrations and copies whose ranges leave the title's memory are skipped"
                );
            }
            w
        })
    }

    pub fn wanted_value(value: Option<&std::ffi::OsStr>) -> bool {
        value == Some(std::ffi::OsStr::new("1"))
    }

    static REJECTED: AtomicU64 = AtomicU64::new(0);

    /// Logs a rejection: the first sixteen in full, then every 256th.
    pub fn report(call: &str, element: usize, o: &Overrun) {
        let n = REJECTED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_multiple_of(256) {
            tracing::warn!(
                n,
                "ray-tracing builder bounds guard: {call} element {element} skipped, {} {:#x}+{:#x} (end {:#x}) leaves the title's memory; {}",
                o.what,
                o.start,
                o.len,
                o.start.wrapping_add(o.len),
                o.note
            );
        }
    }

    /// The title's memory through `VirtualQuery`.
    #[derive(Default)]
    pub struct TitleMemory {
        /// The last run of title memory found, `[start, end)`.
        last: std::cell::Cell<(u64, u64)>,
    }

    /// Whether `[at, at + len)` lies in the title's memory: every byte of it
    /// is in memory that is not free (`region(a)`: the run holding `a` as
    /// `(start, end)`, `None` for free memory), or the rest is inside one of
    /// our own reservations (`ours(a, len)`). Reserved memory counts, mapped
    /// or not: with `TARPON_SOFT_PAGES` the title's pages are only noted in
    /// our table and show as reservations until a processor touches them, so
    /// "committed" would call valid ranges outside. What the guard is for
    /// (a count or stride running past the end of a pool, into memory nobody
    /// reserved) is free memory.
    pub fn inside_by(
        at: u64,
        len: u64,
        region: &dyn Fn(u64) -> Option<(u64, u64)>,
        ours: &dyn Fn(u64, u64) -> bool,
    ) -> bool {
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        let mut cur = at;
        while cur < end {
            match region(cur) {
                Some((_, hi)) if hi > cur => cur = hi,
                _ => return ours(cur, end - cur),
            }
        }
        true
    }

    impl Mem for TitleMemory {
        #[cfg(windows)]
        fn inside(&self, at: u64, len: u64) -> bool {
            use windows_sys::Win32::System::Memory::{
                MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery,
            };
            let region = |a: u64| {
                let (lo, hi) = self.last.get();
                if (lo..hi).contains(&a) {
                    return Some((lo, hi));
                }
                // SAFETY: zeroed plain data, filled by the query.
                let mut q: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: a query of an address; nothing is dereferenced.
                let got = unsafe {
                    VirtualQuery(
                        a as usize as *const std::ffi::c_void,
                        &mut q,
                        std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
                    )
                };
                if got == 0 || q.State == MEM_FREE {
                    return None;
                }
                let run = (
                    q.BaseAddress as u64,
                    (q.BaseAddress as u64).saturating_add(q.RegionSize as u64),
                );
                self.last.set(run);
                Some(run)
            };
            let ours = |a: u64, n: u64| crate::modules::xmem::soft::covers(a as usize, n as usize);
            inside_by(at, len, &region, &ours)
        }

        #[cfg(not(windows))]
        fn inside(&self, _at: u64, _len: u64) -> bool {
            let _ = &self.last;
            true
        }

        fn read(&self, at: u64, len: usize) -> Option<Vec<u8>> {
            read_memory(at, len)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(kind: u32, flags: u32, count: u32, descs: u64) -> Vec<u8> {
        let mut d = vec![0u8; BATCHED_STRIDE];
        d[0..8].copy_from_slice(&0x1000u64.to_le_bytes());
        d[8..12].copy_from_slice(&kind.to_le_bytes());
        d[12..16].copy_from_slice(&flags.to_le_bytes());
        d[16..20].copy_from_slice(&count.to_le_bytes());
        d[0x18..0x20].copy_from_slice(&descs.to_le_bytes());
        d[0x28..0x30].copy_from_slice(&0x3000u64.to_le_bytes());
        d
    }

    fn triangles(
        vertex_format: u32,
        index_format: u32,
        index_count: u32,
        vertex_count: u32,
    ) -> Vec<u8> {
        let mut g = vec![0u8; GEOMETRY_SIZE];
        g[4..8].copy_from_slice(&1u32.to_le_bytes()); // opaque
        g[0x10..0x14].copy_from_slice(&index_format.to_le_bytes());
        g[0x14..0x18].copy_from_slice(&vertex_format.to_le_bytes());
        g[0x18..0x1C].copy_from_slice(&index_count.to_le_bytes());
        g[0x1C..0x20].copy_from_slice(&vertex_count.to_le_bytes());
        g[0x20..0x28].copy_from_slice(&0x5000u64.to_le_bytes());
        g[0x28..0x30].copy_from_slice(&0x6000u64.to_le_bytes());
        g[0x30..0x38].copy_from_slice(&12u64.to_le_bytes());
        g
    }

    #[test]
    fn the_switch_is_on_only_for_1() {
        assert!(on_value(Some("1")));
        assert!(on_value(Some(" 1 ")));
        assert!(!on_value(None));
        assert!(!on_value(Some("0")));
        assert!(!on_value(Some("")));
        assert!(!on_value(Some("yes")));
    }

    #[test]
    fn descriptions_parse_at_the_sdk_offsets() {
        let d = desc(1, 0x22, 3, 0x2000);
        let b = parse_build(&d);
        assert_eq!(
            b,
            Build {
                dest: 0x1000,
                kind: 1,
                flags: 0x22,
                count: 3,
                layout: 0,
                descs: 0x2000,
                source: 0,
                scratch: 0x3000,
            }
        );
        let g = parse_geometry(&triangles(6, 57, 300, 120));
        assert_eq!(
            (g.kind, g.flags, g.vertex_format, g.index_format),
            (0, 1, 6, 57)
        );
        assert_eq!((g.index_count, g.vertex_count), (300, 120));
        assert_eq!(
            (g.index_buffer, g.vertex_buffer, g.vertex_stride),
            (0x5000, 0x6000, 12)
        );
        assert_eq!(g.triangles(), 100);
        assert_eq!(g.index_bytes(), Some(2));
        let unindexed = parse_geometry(&triangles(6, 0, 0, 99));
        assert_eq!(unindexed.triangles(), 33);
        let mut aabb = vec![0u8; GEOMETRY_SIZE];
        aabb[0..4].copy_from_slice(&1u32.to_le_bytes());
        aabb[8..16].copy_from_slice(&7u64.to_le_bytes());
        let a = parse_geometry(&aabb);
        assert_eq!((a.kind, a.aabbs, a.triangles()), (1, 7, 0));
    }

    #[test]
    fn the_census_counts_builds_updates_and_formats() {
        let mut c = Census::default();
        let g = parse_geometry(&triangles(6, 57, 300, 120));
        let blas = desc(1, 0, 2, 0x2000);
        c.build(&parse_build(&blas), &blas, &mut |_| Some(g));
        let update = desc(1, PERFORM_UPDATE | 1, 1, 0x2000);
        c.build(&parse_build(&update), &update, &mut |_| Some(g));
        let tlas = desc(0, 0, 500, 0x9000);
        c.build(&parse_build(&tlas), &tlas, &mut |_| None);
        assert_eq!((c.blas_builds, c.blas_updates, c.tlas_builds), (2, 1, 1));
        assert_eq!((c.geometries, c.triangles, c.max_triangles), (3, 300, 200));
        assert_eq!((c.instances, c.max_instances), (500, 500));
        assert_eq!(c.formats.get(&(6, 57, 1)), Some(&3));
        assert_eq!(c.console_words, 0);
        let line = c.line();
        assert!(line.contains("bottom-level builds 2 (1 updates"), "{line}");
        assert!(line.contains("v6/i57/f1:3"), "{line}");
    }

    #[test]
    fn a_bottom_level_file_holds_the_geometry_it_reads() {
        let g = parse_geometry(&triangles(6, 57, 3, 3));
        let b = parse_build(&desc(1, 0, 1, 0x2000));
        let read = |at: u64, len: usize| -> Option<Vec<u8>> {
            match at {
                0x6000 => Some((0..len).map(|i| i as u8).collect()),
                0x5000 => Some(vec![0, 0, 1, 0, 2, 0][..len].to_vec()),
                _ => None,
            }
        };
        let f = dump::blas_file(&b, &[Some(g)], &read);
        assert_eq!(&f[0..4], b"MRTD");
        assert_eq!(u32_at(&f, 4), 1);
        assert_eq!(u32_at(&f, 8), 1);
        assert_eq!(u32_at(&f, 32), 1); // count
        let mut at = 36;
        let words: Vec<u32> = (0..6).map(|k| u32_at(&f, at + 4 * k)).collect();
        assert_eq!(words, vec![0, 1, 6, 57, 3, 3]);
        at += 24;
        assert_eq!(u64_at(&f, at), 12);
        at += 8;
        assert_eq!(u64_at(&f, at), 0); // no transform
        at += 8;
        assert_eq!(u64_at(&f, at), 36); // 3 vertices of 12 bytes
        at += 8 + 36;
        assert_eq!(u64_at(&f, at), 6);
        assert_eq!(&f[at + 8..at + 14], &[0, 0, 1, 0, 2, 0]);
        assert_eq!(f.len(), at + 14);
    }

    /// Title memory for the guard's tests: pools and the bytes
    /// of some of them.
    struct Fake {
        pools: Vec<(u64, u64)>,
        bytes: Vec<(u64, Vec<u8>)>,
    }

    impl guard::Mem for Fake {
        fn inside(&self, at: u64, len: u64) -> bool {
            self.pools.iter().any(|&(s, e)| at >= s && at + len <= e)
        }
        fn read(&self, at: u64, len: usize) -> Option<Vec<u8>> {
            self.bytes.iter().find_map(|(s, b)| {
                let off = at.checked_sub(*s)? as usize;
                b.get(off..off + len).map(<[u8]>::to_vec)
            })
        }
    }

    /// The pools of the 14 Dec run `reach2-rt` (log lines "MANGROVE_MISS_WHO
    /// ... pools:"): the BVH pool 0xe76200000 + 0x89700000 and the
    /// placeholder 0x7504140000 + 0xe5e90000.
    const POOL_A: (u64, u64) = (0xe_7620_0000, 0xe_7620_0000 + 0x8970_0000);
    const POOL_B: (u64, u64) = (0x75_0414_0000, 0x75_0414_0000 + 0xe5e9_0000);

    fn fake(bytes: Vec<(u64, Vec<u8>)>) -> Fake {
        Fake {
            pools: vec![POOL_A, POOL_B, (0x1_0000_0000, 0x1_1000_0000)],
            bytes,
        }
    }

    fn element(kind: u32, flags: u32, count: u32, descs: u64, dest: u64, scratch: u64) -> Vec<u8> {
        let mut d = desc(kind, flags, count, descs);
        d[0..8].copy_from_slice(&dest.to_le_bytes());
        d[0x28..0x30].copy_from_slice(&scratch.to_le_bytes());
        d
    }

    fn geometry_bytes(
        index_count: u32,
        vertex_count: u32,
        ib: u64,
        vb: u64,
        stride: u64,
    ) -> Vec<u8> {
        let mut g = triangles(6, 57, index_count, vertex_count);
        g[0x20..0x28].copy_from_slice(&ib.to_le_bytes());
        g[0x28..0x30].copy_from_slice(&vb.to_le_bytes());
        g[0x30..0x38].copy_from_slice(&stride.to_le_bytes());
        g
    }

    const SIZES: guard::Sizes = guard::Sizes {
        result: 0x40_0000,
        scratch: 0x10_0000,
        update_scratch: 0x8_0000,
    };

    #[test]
    fn a_build_inside_its_pools_passes_the_guard() {
        let g = geometry_bytes(300, 120, POOL_A.0 + 0x100_0000, POOL_A.0 + 0x200_0000, 12);
        let mem = fake(vec![(0x1_0000_0000, g)]);
        let e = element(
            1,
            0,
            1,
            0x1_0000_0000,
            POOL_A.0 + 0x1000_0000,
            POOL_A.0 + 0x2000_0000,
        );
        assert_eq!(guard::check_build(&parse_build(&e), &mem, &SIZES), Ok(()));
    }

    /// A vertex buffer whose count times stride runs from inside the pool
    /// past its end, into the region 0xf00000000 where the run logged its
    /// misses: caught with the numbers.
    #[test]
    fn a_vertex_range_past_the_pool_end_is_caught() {
        // 40 M vertices of 64 bytes from 0xe7_9000_0000 end at 0xeff900000+.
        let g = geometry_bytes(0, 40_000_000, 0, POOL_A.0 + 0x3000_0000, 64);
        let mem = fake(vec![(0x1_0000_0000, g)]);
        let e = element(1, 0, 1, 0x1_0000_0000, POOL_A.0 + 0x1000, POOL_A.0 + 0x2000);
        let o = guard::check_build(&parse_build(&e), &mem, &SIZES).unwrap_err();
        assert_eq!(o.what, "vertex buffer");
        assert_eq!(o.start, POOL_A.0 + 0x3000_0000);
        assert_eq!(o.len, 39_999_999 * 64 + 12);
        assert!(o.start + o.len > POOL_A.1, "the range leaves the pool");
        assert!(o.note.contains("count 1"), "{}", o.note);
    }

    #[test]
    fn an_index_buffer_and_an_unknown_index_format_are_caught() {
        let past = POOL_A.1 - 0x100;
        let g = geometry_bytes(3000, 10, past, POOL_A.0 + 0x1000, 12);
        let mem = fake(vec![(0x1_0000_0000, g)]);
        let e = element(1, 0, 1, 0x1_0000_0000, POOL_A.0 + 0x1000, POOL_A.0 + 0x2000);
        let o = guard::check_build(&parse_build(&e), &mem, &SIZES).unwrap_err();
        assert_eq!((o.what, o.start, o.len), ("index buffer", past, 6000));
        let mut bad = triangles(6, 99, 3, 3);
        bad[0x20..0x28].copy_from_slice(&(POOL_A.0 + 0x10).to_le_bytes());
        bad[0x28..0x30].copy_from_slice(&(POOL_A.0 + 0x10).to_le_bytes());
        let mem = fake(vec![(0x1_0000_0000, bad)]);
        let o = guard::check_build(&parse_build(&e), &mem, &SIZES).unwrap_err();
        assert_eq!(o.what, "index format");
    }

    /// The destination from the title's prebuild ask must fit: a structure
    /// placed so that its size crosses the pool end is skipped.
    #[test]
    fn a_destination_past_the_pool_end_is_caught() {
        let g = geometry_bytes(3, 3, POOL_A.0 + 0x10, POOL_A.0 + 0x20, 12);
        let mem = fake(vec![(0x1_0000_0000, g)]);
        let at = POOL_A.1 - 0x20_0000;
        let e = element(1, 0, 1, 0x1_0000_0000, at, POOL_A.0 + 0x2000);
        let o = guard::check_build(&parse_build(&e), &mem, &SIZES).unwrap_err();
        assert_eq!((o.what, o.start, o.len), ("destination", at, 0x40_0000));
        // The same destination with a size that fits.
        let small = guard::Sizes {
            result: 0x10_0000,
            ..SIZES
        };
        assert_eq!(guard::check_build(&parse_build(&e), &mem, &small), Ok(()));
        // An update takes the update scratch, not the build's.
        let upd = element(
            1,
            PERFORM_UPDATE,
            1,
            0x1_0000_0000,
            POOL_A.0 + 0x1000,
            POOL_A.1 - 0x4_0000,
        );
        let o = guard::check_build(&parse_build(&upd), &mem, &SIZES).unwrap_err();
        assert_eq!((o.what, o.len), ("scratch", 0x8_0000));
    }

    #[test]
    fn counts_that_cannot_be_real_are_caught() {
        let mem = fake(vec![]);
        let e = element(
            1,
            0,
            1 << 20,
            0x1_0000_0000,
            POOL_A.0 + 0x1000,
            POOL_A.0 + 0x2000,
        );
        let o = guard::check_build(&parse_build(&e), &mem, &SIZES).unwrap_err();
        assert_eq!(o.what, "geometry count");
        let e = element(
            0,
            0,
            u32::MAX,
            0x1_0000_0000,
            POOL_A.0 + 0x1000,
            POOL_A.0 + 0x2000,
        );
        let o = guard::check_build(&parse_build(&e), &mem, &SIZES).unwrap_err();
        assert_eq!(o.what, "instance count");
        let e = element(1, 0, 1, 0x1_0000_0000, 0, POOL_A.0 + 0x2000);
        assert_eq!(
            guard::check_build(&parse_build(&e), &mem, &SIZES)
                .unwrap_err()
                .what,
            "destination"
        );
    }

    /// A top-level build whose instance names a bottom-level structure
    /// beyond the pool (0xf00000000, the region the misses began in) is
    /// skipped; an inactive instance (address 0) is fine.
    #[test]
    fn an_instance_naming_a_structure_past_the_pool_is_caught() {
        let mut instances = vec![0u8; 2 * INSTANCE_SIZE];
        instances[0x38..0x40].copy_from_slice(&(POOL_A.0 + 0x1_0000).to_le_bytes());
        let mem = fake(vec![(POOL_A.0 + 0x500_0000, instances.clone())]);
        let e = element(
            0,
            0,
            2,
            POOL_A.0 + 0x500_0000,
            POOL_A.0 + 0x1000,
            POOL_A.0 + 0x2000,
        );
        assert_eq!(guard::check_build(&parse_build(&e), &mem, &SIZES), Ok(()));
        instances[INSTANCE_SIZE + 0x38..INSTANCE_SIZE + 0x40]
            .copy_from_slice(&0xf_0000_0000u64.to_le_bytes());
        let mem = fake(vec![(POOL_A.0 + 0x500_0000, instances)]);
        let o = guard::check_build(&parse_build(&e), &mem, &SIZES).unwrap_err();
        assert_eq!(
            (o.what, o.start),
            ("instance's bottom-level structure", 0xf_0000_0000)
        );
        // The instance array itself running past the pool.
        let e = element(
            0,
            0,
            100_000,
            POOL_A.1 - 0x1000,
            POOL_A.0 + 0x1000,
            POOL_A.0 + 0x2000,
        );
        let o = guard::check_build(&parse_build(&e), &mem, &SIZES).unwrap_err();
        assert_eq!(o.what, "instance descriptions");
    }

    #[test]
    fn rehydrations_and_copies_need_ends_inside_title_memory() {
        let mem = fake(vec![]);
        let mut d = vec![0u8; DESC_SIZE];
        d[0..8].copy_from_slice(&(POOL_A.0 + 0x1000).to_le_bytes());
        let b = parse_build(&d);
        assert_eq!(
            guard::check_rehydrate(&b, Some(0), &mem).unwrap_err().what,
            "serialized source"
        );
        assert_eq!(
            guard::check_rehydrate(&b, Some(POOL_B.0 + 0x40), &mem),
            Ok(())
        );
        assert_eq!(
            guard::check_rehydrate(&b, Some(0xf_0000_0000), &mem)
                .unwrap_err()
                .what,
            "serialized source"
        );
        assert_eq!(guard::check_copy(POOL_A.0, POOL_A.0 + 0x10, &mem), Ok(()));
        assert_eq!(
            guard::check_copy(POOL_A.1 + 0x10_0000, POOL_A.0, &mem)
                .unwrap_err()
                .what,
            "copy destination"
        );
    }

    #[test]
    fn prebuild_answers_are_kept_by_their_inputs() {
        let e = element(1, 4, 7, 0x1234_5000, POOL_A.0, POOL_A.0);
        assert_eq!(guard::sizes_for(&e), guard::Sizes::default());
        let mut info = vec![0u8; 0x18];
        info[0..8].copy_from_slice(&0x1111u64.to_le_bytes());
        info[8..16].copy_from_slice(&0x2222u64.to_le_bytes());
        info[16..24].copy_from_slice(&0x3333u64.to_le_bytes());
        guard::note_prebuild(&e[8..8 + INPUTS_SIZE], &info);
        let got = guard::sizes_for(&e);
        assert_eq!(
            (got.result, got.scratch, got.update_scratch),
            (0x1111, 0x2222, 0x3333)
        );
    }

    #[test]
    fn the_guard_is_wanted_whenever_the_builder_is() {
        let os = std::ffi::OsStr::new;
        assert!(guard::wanted_value(Some(os("1"))));
        assert!(!guard::wanted_value(None));
        assert!(!guard::wanted_value(Some(os("0"))));
    }

    /// Reserved-but-not-yet-mapped pages (`TARPON_SOFT_PAGES`: placeholders
    /// until touched) are the title's memory; free address space is not.
    /// The ranges are those the run `rtb1` wrongly skipped (rehydrate dest
    /// 0xe1fd94100, vertex buffer 0xe1fceb750+0x3f0, index 0xdea59df00+0x8a0).
    #[test]
    fn reserved_but_unmapped_soft_pages_are_inside_title_memory() {
        use guard::inside_by;
        // A placeholder reservation 0xe1f000000..0xe20000000: the platform
        // calls it reserved (not free), whatever is mapped.
        let region = |a: u64| {
            (0xe_1f00_0000..0xe_2000_0000)
                .contains(&a)
                .then_some((0xe_1f00_0000, 0xe_2000_0000))
        };
        let none = |_: u64, _: u64| false;
        for (at, len) in [
            (0xe_1fd9_4100u64, 1u64),
            (0xe_1fce_b750, 0x3f0),
            (0xe_1f00_0000, 0x100_0000),
        ] {
            assert!(inside_by(at, len, &region, &none), "{at:#x}+{len:#x}");
        }
        // Past the reservation's end: free address space, rejected.
        assert!(!inside_by(0xe_1fff_ff00, 0x200, &region, &none));
        assert!(!inside_by(0xf_0000_0000, 1, &region, &none));
        // Memory the platform shows as free but our own table covers (a soft
        // page not yet backed by a reservation the platform shows).
        let ours = |a: u64, n: u64| a >= 0xd_ea59_0000 && a + n <= 0xd_ea5a_0000;
        assert!(inside_by(0xd_ea59_df00, 0x8a0, &region, &ours));
        assert!(!inside_by(0xd_ea59_ff00, 0x200, &region, &ours));
        // Reserved then free: the second part decides.
        assert!(!inside_by(0xe_1fff_0000, 0x2_0000, &region, &none));
        assert!(inside_by(0xe_1fff_0000, 0x1_0000, &region, &none));
    }
}
