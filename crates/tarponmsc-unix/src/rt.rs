//! Ray tracing on Metal's own acceleration structures (stage 2b of the
//! notes `rt-2026-12-13.md`), built from the geometry the title passes to
//! its builder (`tarpon-hle`'s `rt_metal` recorder), with a fallback that
//! turns ray tracing off for the rest of the run instead of ever letting
//! the GPU stay busy.
//!
//! Safety rules, all of them from the WindowServer crashes of 14 Dec 2026:
//!
//! - Every GPU job here (a build, a chunk of rays) is its own command
//!   buffer, so one job is the longest the GPU can be held. It is waited
//!   for by polling its status against a deadline ([`Pending::wait`]), never
//!   with `waitUntilCompleted`.
//! - A job that misses its deadline or fails switches ray tracing off
//!   ([`Fallback`]): from then on every structure is empty and every ray is
//!   a miss, no more work is submitted, and the objects the stuck job uses
//!   are leaked (never released while the GPU may still read them).
//! - There are no GPU-side event waits at all.
//!
//! `cargo test -p tarponmsc-unix rt` runs the pure parts and, one test at a time,
//! the GPU ones (skipped without a device).

use std::ffi::{CStr, c_char, c_void};
use std::time::{Duration, Instant};

use crate::objc::{Id, objc_getClass};

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Size3 {
    pub(crate) w: u64,
    pub(crate) h: u64,
    pub(crate) d: u64,
}

// ---------------------------------------------------------------- pure part

/// Why ray tracing is off.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RtError {
    /// A job did not finish within its budget.
    Timeout(&'static str),
    /// Metal refused or failed a job.
    Failed(String),
    /// The recorded geometry cannot be built (format, counts, sizes).
    Unsupported(String),
    /// Ray tracing is off already.
    Off,
}

/// Limits of one geometry the recorder hands over; beyond them it is not
/// built (the structure is empty), not truncated.
pub const MAX_TRIANGLES_PER_GEOMETRY: u64 = 16 << 20;
pub const MAX_VERTICES_PER_GEOMETRY: u64 = 48 << 20;

/// The time one GPU job may take, and the rays one chunk may trace.
#[derive(Debug, Clone, Copy)]
pub struct Budget {
    pub build: Duration,
    pub trace: Duration,
    pub rays_per_chunk: u32,
}

impl Default for Budget {
    fn default() -> Self {
        Budget {
            build: Duration::from_millis(250),
            trace: Duration::from_millis(100),
            rays_per_chunk: 1 << 20,
        }
    }
}

/// The run's ray-tracing switch: on until one job fails, then off for good.
#[derive(Debug, Default)]
pub struct Fallback {
    off: Option<RtError>,
    pub builds: u64,
    pub chunks: u64,
    pub rays_missed_while_off: u64,
}

impl Fallback {
    pub fn is_off(&self) -> bool {
        self.off.is_some()
    }

    pub fn reason(&self) -> Option<&RtError> {
        self.off.as_ref()
    }

    /// Turns ray tracing off (the first reason stays).
    pub fn turn_off(&mut self, why: RtError) {
        if self.off.is_none() {
            eprintln!("tarponmsc rt: ray tracing is off for the rest of the run: {why:?}");
            self.off = Some(why);
        }
    }

    /// Passes a job's result through; an error turns ray tracing off.
    /// `Unsupported` geometry only skips that one structure (`None`).
    pub fn guard<T>(&mut self, r: Result<T, RtError>) -> Option<T> {
        match r {
            Ok(v) => Some(v),
            Err(e @ RtError::Unsupported(_)) => {
                eprintln!("tarponmsc rt: structure left empty: {e:?}");
                None
            }
            Err(e) => {
                self.turn_off(e);
                None
            }
        }
    }
}

/// Chunks `0..total` into pieces of at most `per` (at least 1): (start, len).
pub fn chunks(total: u32, per: u32) -> impl Iterator<Item = (u32, u32)> {
    let per = per.max(1);
    (0..total.div_ceil(per)).map(move |k| {
        let start = k * per;
        (start, per.min(total - start))
    })
}

/// A recorded triangle geometry as the D3D12 description names it, its
/// buffers already read (vertex bytes `stride` apart, index bytes).
#[derive(Debug, Clone, PartialEq)]
pub struct TriGeom {
    /// Packed `x y z` floats.
    pub vertices: Vec<f32>,
    /// `None`: unindexed, three vertices a triangle.
    pub indices: Option<Indices>,
    pub opaque: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Indices {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl TriGeom {
    pub fn triangles(&self) -> u64 {
        match &self.indices {
            None => self.vertices.len() as u64 / 9,
            Some(Indices::U16(i)) => i.len() as u64 / 3,
            Some(Indices::U32(i)) => i.len() as u64 / 3,
        }
    }

    /// Every index addresses a vertex (a title's garbage must not reach
    /// the GPU: an index past the buffer would read foreign memory).
    pub fn check(&self) -> Result<(), RtError> {
        let verts = self.vertices.len() as u64 / 3;
        if !self.vertices.len().is_multiple_of(3) || verts > MAX_VERTICES_PER_GEOMETRY {
            return Err(RtError::Unsupported(format!("{verts} vertices")));
        }
        let tris = self.triangles();
        if tris == 0 || tris > MAX_TRIANGLES_PER_GEOMETRY {
            return Err(RtError::Unsupported(format!("{tris} triangles")));
        }
        let bad = match &self.indices {
            None => !self.vertices.len().is_multiple_of(9),
            Some(Indices::U16(i)) => {
                !i.len().is_multiple_of(3) || i.iter().any(|&x| u64::from(x) >= verts)
            }
            Some(Indices::U32(i)) => {
                !i.len().is_multiple_of(3) || i.iter().any(|&x| u64::from(x) >= verts)
            }
        };
        if bad {
            return Err(RtError::Unsupported("indices outside the vertices".into()));
        }
        if self.vertices.iter().any(|v| !v.is_finite()) {
            return Err(RtError::Unsupported("non-finite vertex".into()));
        }
        Ok(())
    }
}

/// Reads `count` vertices of DXGI format `format` from `bytes`, `stride`
/// apart, as packed floats. Formats: `R32G32B32_FLOAT` (6),
/// `R32G32B32A32_FLOAT` (2), `R16G16B16A16_FLOAT` (10), `R16G16_FLOAT` (34,
/// z = 0). `None`: another format, or `bytes` too short.
pub fn pack_vertices(format: u32, stride: usize, count: usize, bytes: &[u8]) -> Option<Vec<f32>> {
    type Read = fn(&[u8]) -> [f32; 3];
    let (size, read): (usize, Read) = match format {
        6 | 2 => (12, |b| [f32_at(b, 0), f32_at(b, 4), f32_at(b, 8)]),
        10 => (8, |b| [f16_at(b, 0), f16_at(b, 2), f16_at(b, 4)]),
        34 => (4, |b| [f16_at(b, 0), f16_at(b, 2), 0.0]),
        16 => (8, |b| [f32_at(b, 0), f32_at(b, 4), 0.0]),
        _ => return None,
    };
    if count == 0 || stride < size {
        return None;
    }
    let need = (count - 1).checked_mul(stride)?.checked_add(size)?;
    if bytes.len() < need {
        return None;
    }
    let mut out = Vec::with_capacity(count * 3);
    for v in 0..count {
        out.extend_from_slice(&read(&bytes[v * stride..]));
    }
    Some(out)
}

fn f32_at(b: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(b[at..at + 4].try_into().unwrap_or_default())
}

fn f16_at(b: &[u8], at: usize) -> f32 {
    let h = u16::from_le_bytes(b[at..at + 2].try_into().unwrap_or_default());
    let (sign, exp, frac) = (
        u32::from(h >> 15),
        u32::from((h >> 10) & 0x1f),
        u32::from(h & 0x3ff),
    );
    let bits = match (exp, frac) {
        (0, 0) => sign << 31,
        (0, f) => {
            // Subnormal: normalise.
            let shift = f.leading_zeros() - 21;
            (sign << 31) | ((113 - shift) << 23) | (((f << shift) & 0x3ff) << 13)
        }
        (31, f) => (sign << 31) | (0xff << 23) | (f << 13),
        (e, f) => (sign << 31) | ((e + 112) << 23) | (f << 13),
    };
    f32::from_bits(bits)
}

/// Reads `count` indices of DXGI format `format` (`R16_UINT` 57,
/// `R32_UINT` 42, `R16_TYPELESS` 53 as 16-bit).
pub fn pack_indices(format: u32, count: usize, bytes: &[u8]) -> Option<Indices> {
    match format {
        57 | 53 if bytes.len() >= count * 2 => Some(Indices::U16(
            (0..count)
                .map(|i| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
                .collect(),
        )),
        42 if bytes.len() >= count * 4 => Some(Indices::U32(
            (0..count)
                .map(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap_or_default()))
                .collect(),
        )),
        _ => None,
    }
}

/// One ray: origin, direction.
pub type Ray = ([f32; 3], [f32; 3]);

/// A closest hit: distance and the triangle (primitive) hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    pub t: f32,
    pub primitive: u32,
}

/// CPU reference: closest hit of `ray` over `geom` (Moeller-Trumbore, back
/// faces counted).
pub fn reference_trace(geom: &TriGeom, ray: &Ray) -> Option<Hit> {
    let v = |i: usize| {
        [
            geom.vertices[3 * i],
            geom.vertices[3 * i + 1],
            geom.vertices[3 * i + 2],
        ]
    };
    let tri = |p: usize| -> [usize; 3] {
        match &geom.indices {
            None => [3 * p, 3 * p + 1, 3 * p + 2],
            Some(Indices::U16(i)) => [
                i[3 * p] as usize,
                i[3 * p + 1] as usize,
                i[3 * p + 2] as usize,
            ],
            Some(Indices::U32(i)) => [
                i[3 * p] as usize,
                i[3 * p + 1] as usize,
                i[3 * p + 2] as usize,
            ],
        }
    };
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut best: Option<Hit> = None;
    for p in 0..geom.triangles() as usize {
        let [i0, i1, i2] = tri(p);
        let (a, b, c) = (v(i0), v(i1), v(i2));
        let (e1, e2) = (sub(b, a), sub(c, a));
        let h = cross(ray.1, e2);
        let det = dot(e1, h);
        if det.abs() < 1e-12 {
            continue;
        }
        let f = 1.0 / det;
        let s = sub(ray.0, a);
        let u = f * dot(s, h);
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let q = cross(s, e1);
        let w = f * dot(ray.1, q);
        if w < 0.0 || u + w > 1.0 {
            continue;
        }
        let t = f * dot(e2, q);
        if t > 0.0 && best.is_none_or(|h| t < h.t) {
            best = Some(Hit {
                t,
                primitive: p as u32,
            });
        }
    }
    best
}

// ----------------------------------------------------------------- GPU part

/// A GPU job in flight. Waiting is by polling against a deadline; dropping
/// it unfinished leaks what it holds (the GPU may still read it).
pub struct Pending {
    pub(crate) cmdbuf: Id,
    pub(crate) holds: Vec<Id>,
    pub(crate) finished: bool,
}

const STATUS_COMPLETED: u64 = 4;
const STATUS_ERROR: u64 = 5;

impl Pending {
    fn status(&self) -> u64 {
        // SAFETY: `status` of our live command buffer.
        unsafe { send!(self.cmdbuf, c"status"; -> u64) }
    }

    /// Waits at most `budget` (polling). Err: timeout or a Metal error;
    /// nothing is released then.
    pub fn wait(&mut self, what: &'static str, budget: Duration) -> Result<(), RtError> {
        let start = Instant::now();
        loop {
            match self.status() {
                STATUS_COMPLETED => {
                    self.finished = true;
                    return Ok(());
                }
                STATUS_ERROR => {
                    self.finished = true;
                    return Err(RtError::Failed(format!("{what}: command buffer error")));
                }
                _ if start.elapsed() >= budget => return Err(RtError::Timeout(what)),
                _ => std::thread::sleep(Duration::from_micros(100)),
            }
        }
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        if self.finished {
            // SAFETY: the GPU is done with them; each is ours.
            unsafe {
                for &o in &self.holds {
                    send!(o, c"release"; -> ());
                }
            }
        }
        // Unfinished: leaked on purpose.
    }
}

/// A built bottom-level structure and what it holds.
pub struct Blas {
    pub structure: Id,
    pub triangles: u64,
    pub size: u64,
    pub(crate) holds: Vec<Id>,
}

impl Drop for Blas {
    fn drop(&mut self) {
        // SAFETY: built and finished (a `Blas` exists only after the wait);
        // the caller guarantees no job still traces it.
        unsafe {
            send!(self.structure, c"release"; -> ());
            for &o in &self.holds {
                send!(o, c"release"; -> ());
            }
        }
    }
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct Sizes {
    pub(crate) structure: u64,
    pub(crate) build_scratch: u64,
    pub(crate) refit_scratch: u64,
}

#[cfg(target_arch = "x86_64")]
#[link(name = "objc")]
unsafe extern "C" {
    fn objc_msgSend_stret();
}

pub fn nsstring(s: &CStr) -> Id {
    // SAFETY: NSString's class method with a NUL-terminated string.
    unsafe {
        send!(objc_getClass(c"NSString".as_ptr()), c"stringWithUTF8String:", s.as_ptr() => *const c_char; -> Id)
    }
}

pub(crate) unsafe fn shared_buffer(device: Id, bytes: &[u8]) -> Id {
    // SAFETY: a shared buffer filled from `bytes`.
    unsafe {
        let len = bytes.len().max(16) as u64;
        let b = send!(device, c"newBufferWithLength:options:", len => u64, 0u64 => u64; -> Id);
        if !b.is_null() {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                send!(b, c"contents"; -> *mut u8),
                bytes.len(),
            );
        }
        b
    }
}

pub(crate) fn as_bytes<T>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Builds a bottom-level structure from `geoms` on `queue`, waiting at most
/// `budget` for the GPU. Geometry is validated first ([`TriGeom::check`]).
///
/// # Safety
/// `device` and `queue` are live Metal objects of one device.
pub unsafe fn build_blas(
    device: Id,
    queue: Id,
    geoms: &[TriGeom],
    budget: Duration,
) -> Result<Blas, RtError> {
    if geoms.is_empty() {
        return Err(RtError::Unsupported("no geometry".into()));
    }
    for g in geoms {
        g.check()?;
    }
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let mut holds: Vec<Id> = Vec::new();
        let mut descs: Vec<Id> = Vec::new();
        for g in geoms {
            let d = send!(objc_getClass(c"MTLAccelerationStructureTriangleGeometryDescriptor".as_ptr()), c"descriptor"; -> Id);
            let vb = shared_buffer(device, as_bytes(&g.vertices));
            holds.push(vb);
            send!(d, c"setVertexBuffer:", vb => Id; -> ());
            send!(d, c"setVertexStride:", 12u64 => u64; -> ());
            send!(d, c"setTriangleCount:", g.triangles() => u64; -> ());
            send!(d, c"setOpaque:", u8::from(g.opaque) => u8; -> ());
            match &g.indices {
                None => {}
                Some(Indices::U16(i)) => {
                    let ib = shared_buffer(device, as_bytes(i));
                    holds.push(ib);
                    send!(d, c"setIndexBuffer:", ib => Id; -> ());
                    send!(d, c"setIndexType:", 0u64 => u64; -> ());
                }
                Some(Indices::U32(i)) => {
                    let ib = shared_buffer(device, as_bytes(i));
                    holds.push(ib);
                    send!(d, c"setIndexBuffer:", ib => Id; -> ());
                    send!(d, c"setIndexType:", 1u64 => u64; -> ());
                }
            }
            descs.push(d);
        }
        if holds.iter().any(|b| b.is_null()) {
            release_all(&holds);
            return Err(RtError::Failed(
                "a geometry buffer could not be made".into(),
            ));
        }
        let array = send!(
            objc_getClass(c"NSArray".as_ptr()), c"arrayWithObjects:count:",
            descs.as_ptr() => *const Id, descs.len() as u64 => u64; -> Id
        );
        let desc = send!(objc_getClass(c"MTLPrimitiveAccelerationStructureDescriptor".as_ptr()), c"descriptor"; -> Id);
        send!(desc, c"setGeometryDescriptors:", array => Id; -> ());

        let sizes = sizes_for(device, desc);
        if sizes.structure == 0 {
            release_all(&holds);
            return Err(RtError::Failed("Metal sized the structure at 0".into()));
        }
        let structure =
            send!(device, c"newAccelerationStructureWithSize:", sizes.structure => u64; -> Id);
        let scratch = send!(device, c"newBufferWithLength:options:", sizes.build_scratch.max(16) => u64, 32u64 => u64; -> Id);
        if structure.is_null() || scratch.is_null() {
            release_all(&holds);
            return Err(RtError::Failed("structure or scratch not made".into()));
        }
        let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
        let enc = send!(cmdbuf, c"accelerationStructureCommandEncoder"; -> Id);
        send!(enc, c"buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:",
            structure => Id, desc => Id, scratch => Id, 0u64 => u64; -> ());
        send!(enc, c"endEncoding"; -> ());
        send!(cmdbuf, c"commit"; -> ());
        // The job owns the scratch; the geometry buffers belong to the `Blas`.
        let mut pending = Pending {
            cmdbuf,
            holds: vec![scratch],
            finished: false,
        };
        // On a timeout `pending` and the structure leak: the GPU may still write them.
        pending.wait("acceleration structure build", budget)?;
        let triangles = geoms.iter().map(TriGeom::triangles).sum();
        Ok(Blas {
            structure,
            triangles,
            size: sizes.structure,
            holds,
        })
    }
}

pub(crate) unsafe fn release_all(objs: &[Id]) {
    // SAFETY: objects we made and nothing uses.
    unsafe {
        for &o in objs {
            if !o.is_null() {
                send!(o, c"release"; -> ());
            }
        }
    }
}

pub(crate) unsafe fn sizes_for(device: Id, desc: Id) -> Sizes {
    // SAFETY: `accelerationStructureSizesWithDescriptor:` returns a 24-byte
    // struct: through a hidden pointer (`_stret`) on x86_64.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        {
            let mut out = Sizes::default();
            let f: unsafe extern "C" fn(*mut Sizes, Id, crate::objc::Sel, Id) =
                std::mem::transmute(objc_msgSend_stret as unsafe extern "C" fn());
            f(
                &raw mut out,
                device,
                crate::objc::sel(c"accelerationStructureSizesWithDescriptor:"),
                desc,
            );
            out
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            send!(device, c"accelerationStructureSizesWithDescriptor:", desc => Id; -> Sizes)
        }
    }
}

/// The trace kernel: closest hit of each ray against one structure, `t` and
/// primitive id out (`t` = -1: miss).
pub const TRACE_KERNEL: &CStr = cr#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
kernel void trace(primitive_acceleration_structure as [[buffer(0)]],
                  device const float *rays [[buffer(1)]],
                  device float *out_t [[buffer(2)]],
                  device uint *out_prim [[buffer(3)]],
                  constant uint &base [[buffer(4)]],
                  uint tid [[thread_position_in_grid]]) {
    uint i = base + tid;
    ray r;
    r.origin = float3(rays[i * 6 + 0], rays[i * 6 + 1], rays[i * 6 + 2]);
    r.direction = float3(rays[i * 6 + 3], rays[i * 6 + 4], rays[i * 6 + 5]);
    r.min_distance = 0.0f;
    r.max_distance = 1.0e30f;
    intersection_params prm;
    prm.force_opacity(forced_opacity::opaque);
    intersection_query<triangle_data> q(r, as, prm);
    q.next();
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        out_t[i] = q.get_committed_distance();
        out_prim[i] = q.get_committed_primitive_id();
    } else {
        out_t[i] = -1.0f;
        out_prim[i] = 0xffffffffu;
    }
}
"#;

/// A compiled trace pipeline.
pub struct Tracer {
    pipeline: Id,
}

impl Tracer {
    /// # Safety
    /// `device` is a live Metal device.
    pub unsafe fn new(device: Id) -> Result<Tracer, RtError> {
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let mut error: Id = std::ptr::null_mut();
            let lib = send!(device, c"newLibraryWithSource:options:error:",
                nsstring(TRACE_KERNEL) => Id, std::ptr::null_mut::<c_void>() => Id, &raw mut error => *mut Id; -> Id);
            if lib.is_null() {
                return Err(RtError::Failed("trace kernel does not compile".into()));
            }
            let f = send!(lib, c"newFunctionWithName:", nsstring(c"trace") => Id; -> Id);
            let pipeline = send!(device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id);
            if pipeline.is_null() {
                return Err(RtError::Failed("trace pipeline not made".into()));
            }
            Ok(Tracer { pipeline })
        }
    }

    /// Traces `rays` against `blas` in chunks of `budget.rays_per_chunk`,
    /// each its own command buffer waited for within `budget.trace`.
    /// With the fallback off every ray misses and nothing is submitted; a
    /// chunk that fails turns it off and the rest of the rays miss too.
    ///
    /// # Safety
    /// `device`, `queue` live; `blas` built on the same device.
    pub unsafe fn trace(
        &self,
        fb: &mut Fallback,
        device: Id,
        queue: Id,
        blas: &Blas,
        rays: &[Ray],
        budget: &Budget,
    ) -> Vec<Option<Hit>> {
        let mut result = vec![None; rays.len()];
        if rays.is_empty() {
            return result;
        }
        if fb.is_off() {
            fb.rays_missed_while_off += rays.len() as u64;
            return result;
        }
        let flat: Vec<f32> = rays
            .iter()
            .flat_map(|r| r.0.into_iter().chain(r.1))
            .collect();
        // SAFETY: Metal calls with their methods' signatures on live objects.
        unsafe {
            let ray_buf = shared_buffer(device, as_bytes(&flat));
            let n = rays.len() as u64;
            let out_t =
                send!(device, c"newBufferWithLength:options:", n * 4 => u64, 0u64 => u64; -> Id);
            let out_p =
                send!(device, c"newBufferWithLength:options:", n * 4 => u64, 0u64 => u64; -> Id);
            let mut ok = !ray_buf.is_null() && !out_t.is_null() && !out_p.is_null();
            let mut done = 0u32;
            if ok {
                for (start, len) in chunks(rays.len() as u32, budget.rays_per_chunk) {
                    let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
                    let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
                    send!(enc, c"setComputePipelineState:", self.pipeline => Id; -> ());
                    send!(enc, c"setAccelerationStructure:atBufferIndex:", blas.structure => Id, 0u64 => u64; -> ());
                    send!(enc, c"setBuffer:offset:atIndex:", ray_buf => Id, 0u64 => u64, 1u64 => u64; -> ());
                    send!(enc, c"setBuffer:offset:atIndex:", out_t => Id, 0u64 => u64, 2u64 => u64; -> ());
                    send!(enc, c"setBuffer:offset:atIndex:", out_p => Id, 0u64 => u64, 3u64 => u64; -> ());
                    send!(enc, c"setBytes:length:atIndex:", (&raw const start).cast::<c_void>() => *const c_void, 4u64 => u64, 4u64 => u64; -> ());
                    send!(enc, c"useResource:usage:", blas.structure => Id, 1u64 => u64; -> ());
                    let width = send!(self.pipeline, c"threadExecutionWidth"; -> u64).max(1);
                    send!(enc, c"dispatchThreads:threadsPerThreadgroup:",
                        Size3 { w: u64::from(len), h: 1, d: 1 } => Size3,
                        Size3 { w: width.min(u64::from(len)), h: 1, d: 1 } => Size3; -> ());
                    send!(enc, c"endEncoding"; -> ());
                    send!(cmdbuf, c"commit"; -> ());
                    let mut pending = Pending {
                        cmdbuf,
                        holds: Vec::new(),
                        finished: false,
                    };
                    fb.chunks += 1;
                    if let Err(e) = pending.wait("ray chunk", budget.trace) {
                        fb.turn_off(e);
                        ok = false;
                        break;
                    }
                    done += len;
                }
            }
            if ok {
                let t = send!(out_t, c"contents"; -> *const f32);
                let p = send!(out_p, c"contents"; -> *const u32);
                for (i, slot) in result.iter_mut().enumerate().take(done as usize) {
                    let (tv, pv) = (*t.add(i), *p.add(i));
                    if tv >= 0.0 && pv != u32::MAX {
                        *slot = Some(Hit {
                            t: tv,
                            primitive: pv,
                        });
                    }
                }
                release_all(&[ray_buf, out_t, out_p]);
            }
            // A failed chunk: its buffers leak (the GPU may still touch them).
            // Rays past `done` stay misses.
        }
        result
    }
}
