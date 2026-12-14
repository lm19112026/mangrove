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
//! Layouts: the D3D12 structures as the Windows SDK defines them
//! (`D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` 0x30 bytes,
//! `D3D12_RAYTRACING_GEOMETRY_DESC` 0x38, `D3D12_RAYTRACING_INSTANCE_DESC`
//! 0x40). The batched form's elements are 0x50 bytes: the 0x30 of the
//! description, then the post-build info count (0x30) and pointer (0x38),
//! then 16 bytes of the console's own (read from the DLL's loop, which
//! steps 0x50 and reads the post-build descriptions there).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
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
            ) if dll.eq_ignore_ascii_case(DLL) && on() => Resolution::Found {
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
    if !descs.is_null() {
        for k in 0..count as usize {
            // SAFETY: the title passes `count` elements of 0x50 bytes.
            let element = unsafe {
                std::slice::from_raw_parts(descs.add(k * BATCHED_STRIDE), BATCHED_STRIDE)
            };
            record_build(element, true);
        }
    }
    // SAFETY: bound only once the original is stored; same signature.
    let f: Batched = unsafe { std::mem::transmute::<usize, Batched>(original(0)) };
    f(this, list, count, descs)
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
    if !descs.is_null() {
        for k in 0..count as usize {
            // SAFETY: the title passes `count` descriptions of 0x30 bytes.
            let desc = unsafe { std::slice::from_raw_parts(descs.add(k * DESC_SIZE), DESC_SIZE) };
            let source = if sources.is_null() {
                None
            } else {
                // SAFETY: a source array, when given, holds `count` addresses.
                Some(unsafe { sources.add(k).read_unaligned() })
            };
            record_rehydrate(desc, source);
        }
    }
    // SAFETY: as in `batched`.
    let f: Rehydrate = unsafe { std::mem::transmute::<usize, Rehydrate>(original(1)) };
    f(this, list, count, descs, sources)
}

/// `CopyRaytracingAccelerationStructure(this, list, dest, source, mode)`.
extern "system" fn copy(this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    census(|c| *c.copies.entry(mode).or_default() += 1);
    // SAFETY: as in `batched`.
    let f: Copy = unsafe { std::mem::transmute::<usize, Copy>(original(2)) };
    f(this, list, dest, source, mode)
}

/// `GetRaytracingAccelerationStructurePrebuildInfo(this, inputs, stream, info)`.
extern "system" fn prebuild(this: usize, inputs: *const u8, stream: *const u8, info: *mut u8) {
    if !inputs.is_null() {
        // SAFETY: the inputs structure is 0x18 bytes.
        let words = unsafe { std::slice::from_raw_parts(inputs, INPUTS_SIZE) };
        let kind = u32_at(words, 0);
        census(|c| *c.prebuilds.entry(kind).or_default() += 1);
    }
    // SAFETY: as in `batched`.
    let f: Prebuild = unsafe { std::mem::transmute::<usize, Prebuild>(original(3)) };
    f(this, inputs, stream, info)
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
}

pub(crate) fn parse_geometry(g: &[u8]) -> Geometry {
    let kind = u32_at(g, 0);
    let flags = u32_at(g, 4);
    if kind == 1 {
        return Geometry {
            kind,
            flags,
            aabbs: u64_at(g, 8),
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

fn record_build(element: &[u8], batched: bool) {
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
}

fn record_rehydrate(desc: &[u8], source: Option<u64>) {
    let b = parse_build(desc);
    census(|c| c.rehydrated += 1);
    dump::rehydrate(&b, source.unwrap_or(b.source));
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
            // The serialized start: as much of 256 bytes as is readable.
            let start = [256usize, 64, 16]
                .into_iter()
                .find_map(|len| read_memory(source, len));
            blob(&mut out, start.as_deref());
            let _ = std::fs::write(dir.join(format!("rehydrate-{n:04}.mrtd")), out);
        });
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
}
