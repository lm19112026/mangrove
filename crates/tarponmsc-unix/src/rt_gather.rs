//! Steps 1 and 2 of the Metal ray-tracing path: the title's geometry and
//! instances are read on the GPU through the title's own addresses, and
//! turned into what Metal builds from.
//!
//! The title's memory is not CPU-readable (63 of 64 dumped bottom-level
//! structures could not be read), so nothing is copied on the CPU. The host
//! describes the memory it holds as [`Segments`] (title address range ->
//! the GPU address of the Metal buffer that holds it; sorted, disjoint); the
//! kernels resolve every address through them, by binary search, and a
//! range that is not wholly inside one segment is refused, never read.
//!
//! * [`gather`]: per geometry job, vertices (float3, float4, half4, half2)
//!   become packed float3 and indices (none, 16 or 32 bit) become 32-bit,
//!   in two dense buffers. A job whose addresses do not resolve, whose
//!   vertices are not finite, or whose index leaves its vertices is marked
//!   bad in `status` and left out of the build ([`build_gathered`]); nothing
//!   of it reaches a structure.
//! * [`convert_instances`]: the title's `D3D12_RAYTRACING_INSTANCE_DESC`
//!   array (64 bytes: row-major 3x4 transform, id and mask, hit group and
//!   flags, bottom-level address) becomes Metal's indirect instance
//!   descriptors (72 bytes: column-major 4x3, options, mask, offset, user
//!   id, structure resource id); an address no built structure answers to,
//!   or a transform that is not finite, makes the instance inactive (mask 0).
//!
//! Every job is its own command buffer, polled against a deadline
//! ([`crate::rt::Pending`]); a failure is the caller's cue to turn ray
//! tracing off ([`crate::rt::Fallback`]).

use std::ffi::c_void;
use std::time::Duration;

use crate::objc::{Id, objc_getClass};
use crate::rt::{
    Pending, RtError, Size3, as_bytes, nsstring, release_all, shared_buffer, sizes_for,
};

/// Title memory the host holds: `(title address, length, GPU address of the
/// bytes)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Segments {
    list: Vec<(u64, u64, u64)>,
}

impl Segments {
    /// Sorts and checks: no empty or overlapping segment, no wrap.
    pub fn new(mut list: Vec<(u64, u64, u64)>) -> Result<Segments, RtError> {
        list.sort_unstable();
        for w in list.windows(2) {
            if w[0].0.checked_add(w[0].1).is_none_or(|end| end > w[1].0) {
                return Err(RtError::Unsupported("overlapping memory segments".into()));
            }
        }
        if list
            .iter()
            .any(|s| s.1 == 0 || s.0.checked_add(s.1).is_none())
        {
            return Err(RtError::Unsupported(
                "empty or wrapping memory segment".into(),
            ));
        }
        Ok(Segments { list })
    }

    /// The GPU address of `len` bytes at title address `va`, if they lie wholly
    /// inside one segment (what the kernels compute).
    pub fn resolve(&self, va: u64, len: u64) -> Option<u64> {
        let i = self.list.partition_point(|s| s.0 <= va).checked_sub(1)?;
        let (base, size, addr) = self.list[i];
        let end = va.checked_add(len)?;
        (end <= base + size).then(|| addr + (va - base))
    }

    pub fn words(&self) -> Vec<u32> {
        let mut w = vec![self.list.len() as u32, 0];
        for &(va, len, addr) in &self.list {
            for x in [va, len, addr] {
                w.extend_from_slice(&[x as u32, (x >> 32) as u32]);
            }
        }
        w
    }
}

/// One geometry to gather (a recorded triangle geometry).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GatherJob {
    /// Title address of the geometry's 3x4 row-major float transform, 0: none (encoded builds only).
    pub transform_va: u64,
    pub vertex_va: u64,
    pub vertex_stride: u32,
    /// DXGI format (6, 2, 10 or 34, as [`crate::rt::pack_vertices`]).
    pub vertex_format: u32,
    pub vertex_count: u32,
    /// 0: unindexed. Else 57/53 (16-bit) or 42 (32-bit).
    pub index_format: u32,
    pub index_va: u64,
    pub index_count: u32,
}

impl GatherJob {
    /// Triangles it makes.
    pub fn triangles(&self) -> u32 {
        (if self.index_format == 0 {
            self.vertex_count
        } else {
            self.index_count
        }) / 3
    }
}

/// Status bits a job can end with.
pub mod status {
    pub const UNRESOLVED: u32 = 1;
    pub const NOT_FINITE: u32 = 2;
    pub const INDEX_OUT_OF_RANGE: u32 = 4;
    pub const BAD_FORMAT: u32 = 8;
    /// BVH4 decode: the tree is deeper than the decoder's levels (or has a cycle).
    pub const TOO_DEEP: u32 = 16;
    /// BVH4 decode: more nodes or triangles than the limits.
    pub const OVERFLOW: u32 = 32;
    /// An index buffer address did not resolve (the vertex one: [`UNRESOLVED`]).
    pub const UNRESOLVED_INDEX: u32 = 64;
    /// The transform address did not resolve (the geometry is built untransformed).
    pub const UNRESOLVED_TRANSFORM: u32 = 128;
    /// Words a job has in the status buffer: bits, then the first address that did not resolve (low, high).
    pub const STRIDE: usize = 4;
}

const JOB_WORDS: usize = 16;

fn job_words(j: &GatherJob, out_v: u32, out_i: u32) -> [u32; JOB_WORDS] {
    [
        j.vertex_va as u32,
        (j.vertex_va >> 32) as u32,
        j.index_va as u32,
        (j.index_va >> 32) as u32,
        j.vertex_stride,
        j.vertex_format,
        j.vertex_count,
        j.index_format,
        if j.index_format == 0 {
            j.vertex_count
        } else {
            j.index_count
        },
        out_v,
        out_i,
        j.transform_va as u32,
        (j.transform_va >> 32) as u32,
        0,
        0,
        0,
    ]
}

pub(crate) const COMMON: &str = r#"
#include <metal_stdlib>
using namespace metal;
inline ulong u64(uint lo, uint hi) { return (ulong)lo | ((ulong)hi << 32); }
// Segments: word 0 count, then 6 words each (va, len, gpu address as lo, hi).
inline ulong resolve(constant uint *segs, ulong va, ulong len) {
    uint n = segs[0];
    uint lo = 0, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        ulong base = u64(segs[2 + mid * 6], segs[3 + mid * 6]);
        if (base <= va) lo = mid + 1; else hi = mid;
    }
    if (lo == 0) return 0;
    uint k = lo - 1;
    ulong base = u64(segs[2 + k * 6], segs[3 + k * 6]);
    ulong size = u64(segs[4 + k * 6], segs[5 + k * 6]);
    ulong addr = u64(segs[6 + k * 6], segs[7 + k * 6]);
    if (va + len < va || va + len > base + size) return 0;
    return addr + (va - base);
}
inline uint rd32(device const uchar *p) { return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24); }
inline uint rd16(device const uchar *p) { return (uint)p[0] | ((uint)p[1] << 8); }
"#;

const GATHER_KERNELS: &str = r#"
// Input hash of a refit (TARPON_RT_REFIT_HASH=1): sums and xors of mixed words of the gathered vertices, indices and
// transforms into `cur[slot]`, then a compare against the previous refit of the same destination.
// p: vertex words, index words, transform words, slot.
kernel void hash_acc(device const uint* vtx [[buffer(0)]], device const uint* idx [[buffer(1)]],
    device const uint* xf [[buffer(2)]], device atomic_uint* cur [[buffer(3)]], constant uint* p [[buffer(4)]],
    uint i [[thread_position_in_grid]]) {
    uint n = p[0] + p[1] + p[2];
    if (i >= n) return;
    uint w = i < p[0] ? vtx[i] : (i < p[0] + p[1] ? idx[i - p[0]] : xf[i - p[0] - p[1]]);
    uint x = w ^ (i * 0x9E3779B9u); x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
    uint y = (w + i) * 0x27D4EB2Fu; y ^= y >> 15; y *= 0x165667B1u; y ^= y >> 13;
    atomic_fetch_add_explicit(cur + p[3] * 4, x, memory_order_relaxed);
    atomic_fetch_xor_explicit(cur + p[3] * 4 + 1, y, memory_order_relaxed);
}
// stats: [0] refits whose input equals the previous one of the destination, [1] refits compared.
kernel void hash_cmp(device atomic_uint* cur [[buffer(3)]], device atomic_uint* stats [[buffer(0)]],
    constant uint* p [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i != 0) return;
    uint s = p[3] * 4;
    uint a = atomic_load_explicit(cur + s, memory_order_relaxed), b = atomic_load_explicit(cur + s + 1, memory_order_relaxed);
    uint pa = atomic_load_explicit(cur + s + 2, memory_order_relaxed), pb = atomic_load_explicit(cur + s + 3, memory_order_relaxed);
    if (pa != 0 || pb != 0) {
        atomic_fetch_add_explicit(stats + 1, 1u, memory_order_relaxed);
        if (a == pa && b == pb) atomic_fetch_add_explicit(stats, 1u, memory_order_relaxed);
    }
    atomic_store_explicit(cur + s + 2, a | 1u, memory_order_relaxed);
    atomic_store_explicit(cur + s + 3, b, memory_order_relaxed);
    atomic_store_explicit(cur + s, 0u, memory_order_relaxed);
    atomic_store_explicit(cur + s + 1, 0u, memory_order_relaxed);
}
inline void bad(device atomic_uint *status, uint job, uint bit, ulong va) {
    atomic_fetch_or_explicit(&status[job * 4], bit, memory_order_relaxed);
    atomic_store_explicit(&status[job * 4 + 1], (uint)va, memory_order_relaxed);
    atomic_store_explicit(&status[job * 4 + 2], (uint)(va >> 32), memory_order_relaxed);
}

kernel void gather_vertices(constant uint *segs [[buffer(0)]],
                            constant uint *jobs [[buffer(1)]],
                            device packed_float3 *out [[buffer(2)]],
                            device atomic_uint *status [[buffer(3)]],
                            uint2 tid [[thread_position_in_grid]]) {
    constant uint *j = jobs + tid.y * 16;
    uint count = j[6];
    if (tid.x >= count) return;
    // The console's stride word: the stride in its low 15 bits (bit 15 swaps a packed index buffer's corners).
    uint fmt = j[5], stride = j[4] & 0x7FFFu;
    uint size = (fmt == 6 || fmt == 2) ? 12 : ((fmt == 10 || fmt == 16) ? 8 : (fmt == 34 ? 4 : 0));
    if (size == 0 || stride < size) { bad(status, tid.y, 8u, 0); out[j[9] + tid.x] = packed_float3(0.0f); return; }
    ulong va = u64(j[0], j[1]) + (ulong)tid.x * stride;
    ulong a = resolve(segs, va, size);
    if (a == 0) { bad(status, tid.y, 1u, va); out[j[9] + tid.x] = packed_float3(0.0f); return; }
    device const uchar *p = (device const uchar *)a;
    float3 v;
    if (size == 12) {
        v = float3(as_type<float>(rd32(p)), as_type<float>(rd32(p + 4)), as_type<float>(rd32(p + 8)));
    } else if (fmt == 16) {
        // The console's quantised position: two dwords a vertex, a 32-byte header before the first
        // vertex (offset xyz and a component order, then the scale xyz), as its LeafRehydration and
        // LoadTriangles decode it: q = (d0 >> 8, d1[15:0] << 8 | d0[7:0], d1 >> 16), p = q * scale + offset.
        ulong base = u64(j[0], j[1]);
        ulong h = resolve(segs, base - 32, 32);
        if (h == 0) { bad(status, tid.y, 1u, base - 32); out[j[9] + tid.x] = packed_float3(0.0f); return; }
        device const uchar *hp = (device const uchar *)h;
        float3 off = float3(as_type<float>(rd32(hp)), as_type<float>(rd32(hp + 4)), as_type<float>(rd32(hp + 8)));
        uint mode = rd32(hp + 12);
        float3 sc = float3(as_type<float>(rd32(hp + 16)), as_type<float>(rd32(hp + 20)), as_type<float>(rd32(hp + 24)));
        uint d0 = rd32(p), d1 = rd32(p + 4);
        float3 q = float3(float(d0 >> 8), float(((d1 & 0xFFFFu) << 8) | (d0 & 0xFFu)), float(d1 >> 16));
        float3 pp = q * sc + off;
        v = mode == 0u ? pp.zyx : (mode == 1u ? pp.yzx : pp);
    } else if (fmt == 10) {
        v = float3(float(as_type<half>((ushort)rd16(p))), float(as_type<half>((ushort)rd16(p + 2))), float(as_type<half>((ushort)rd16(p + 4))));
    } else {
        v = float3(float(as_type<half>((ushort)rd16(p))), float(as_type<half>((ushort)rd16(p + 2))), 0.0f);
    }
    if (!all(isfinite(v))) { bad(status, tid.y, 2u, va); v = float3(0.0f); }
    out[j[9] + tid.x] = packed_float3(v);
}

kernel void gather_indices(constant uint *segs [[buffer(0)]],
                           constant uint *jobs [[buffer(1)]],
                           device uint *out [[buffer(2)]],
                           device atomic_uint *status [[buffer(3)]],
                           uint2 tid [[thread_position_in_grid]]) {
    constant uint *j = jobs + tid.y * 16;
    uint count = j[8];
    if (tid.x >= count) return;
    uint fmt = j[7];
    uint idx;
    if (fmt == 0) {
        idx = tid.x;
    } else {
        if (fmt == 53) {
            // The console's packed index buffer: dword 0 bits 16:0 the block records, dword 1 the triangle
            // dwords; then the 16-byte records (bit 14 of dword 0 and bits 15:0 of dword 1 are the block's base
            // in indices), a dword a triangle (corners in bits 6:0, 13:7, 20:14, block in 31:21), then the
            // 16-bit index stream. Triangle past the dwords, or a bad record or index: 0 (a degenerate triangle).
            ulong base_va = u64(j[2], j[3]);
            uint t = tid.x / 3, corner = tid.x % 3;
            if ((j[4] >> 15) & 1u) corner = 2u - corner;
            ulong h = resolve(segs, base_va, 8);
            if (h == 0) { bad(status, tid.y, 64u, base_va); out[j[10] + tid.x] = 0; return; }
            device const uchar *hp = (device const uchar *)h;
            uint blocks = rd32(hp) & 0x1FFFFu, words = rd32(hp + 4);
            idx = 0;
            if (t < words) {
                ulong tva = base_va + 12 + 16ul * blocks + 4ul * t;
                ulong ta = resolve(segs, tva, 4);
                if (ta == 0) { bad(status, tid.y, 64u, tva); out[j[10] + tid.x] = 0; return; }
                uint tri = rd32((device const uchar *)ta);
                uint id = tri >> 21;
                if (id < blocks) {
                    ulong rva = base_va + 12 + 16ul * id;
                    ulong ra = resolve(segs, rva, 8);
                    if (ra == 0) { bad(status, tid.y, 64u, rva); out[j[10] + tid.x] = 0; return; }
                    device const uchar *rp = (device const uchar *)ra;
                    uint base = (((rd32(rp) >> 14) & 1u) << 16) | (rd32(rp + 4) & 0xFFFFu);
                    uint c = (tri >> (7u * corner)) & 0x7Fu;
                    ulong iva = base_va + 12 + 16ul * blocks + 4ul * words + 2ul * (base + c);
                    ulong ia = resolve(segs, iva, 2);
                    if (ia == 0) { bad(status, tid.y, 64u, iva); out[j[10] + tid.x] = 0; return; }
                    idx = rd16((device const uchar *)ia);
                }
            }
        } else {
        uint size = (fmt == 42) ? 4 : (fmt == 57 ? 2 : 0);
        if (size == 0) { bad(status, tid.y, 8u, 0); out[j[10] + tid.x] = 0; return; }
        ulong iva = u64(j[2], j[3]) + (ulong)tid.x * size;
        ulong a = resolve(segs, iva, size);
        if (a == 0) { bad(status, tid.y, 64u, iva); out[j[10] + tid.x] = 0; return; }
        device const uchar *p = (device const uchar *)a;
        idx = (size == 4) ? rd32(p) : rd16(p);
        }
    }
    atomic_fetch_max_explicit(&status[tid.y * 4 + 3], idx, memory_order_relaxed);
    if (idx >= j[6]) { bad(status, tid.y, 4u, 0); idx = 0; }
    out[j[10] + tid.x] = idx;
}

// One thread a slot: writes the ray-query heap entry (the header's address) there, on the GPU.
kernel void bind_slots(constant ulong *slots [[buffer(0)]],
                       constant ulong &header [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    device ulong *e = (device ulong *)slots[i];
    e[0] = header;
    e[1] = 0;
    e[2] = 0;
}

// One thread a job: its 3x4 row-major transform (or identity) as Metal's column-major 4x3.
kernel void gather_transforms(constant uint *segs [[buffer(0)]],
                              constant uint *jobs [[buffer(1)]],
                              device float *out [[buffer(2)]],
                              device atomic_uint *status [[buffer(3)]],
                              uint job [[thread_position_in_grid]]) {
    constant uint *j = jobs + job * 16;
    float m[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    ulong va = u64(j[11], j[12]);
    if (va != 0) {
        ulong a = resolve(segs, va, 48);
        if (a == 0) {
            bad(status, job, 128u, va);
        } else {
            device const uchar *p = (device const uchar *)a;
            float t[12];
            bool ok = true;
            for (uint k = 0; k < 12; k++) { t[k] = as_type<float>(rd32(p + k * 4)); ok = ok && isfinite(t[k]); }
            if (ok) { for (uint k = 0; k < 12; k++) m[k] = t[k]; } else { bad(status, job, 2u, va); }
        }
    }
    for (uint c = 0; c < 4; c++)
        for (uint r = 0; r < 3; r++)
            out[job * 12 + c * 3 + r] = m[r * 4 + c];
}
"#;

/// The result of [`gather`]: dense buffers and each job's place and status.
pub struct Gathered {
    pub vertices: Id,
    pub indices: Id,
    pub jobs: Vec<GatherJob>,
    /// Per job: first vertex and first index in the buffers.
    pub places: Vec<(u32, u32)>,
    /// Per job: [`status`] bits.
    pub status: Vec<u32>,
}

impl Drop for Gathered {
    fn drop(&mut self) {
        // SAFETY: made here, finished (a `Gathered` exists after the wait).
        unsafe { release_all(&[self.vertices, self.indices]) }
    }
}

impl Gathered {
    pub fn good(&self, job: usize) -> bool {
        self.status[job] == 0 && self.jobs[job].triangles() > 0
    }
}

/// Limits of one gather (a title's garbage counts must not size our buffers).
pub const MAX_JOBS: usize = 4096;
pub const MAX_ELEMENTS_PER_JOB: u32 = 48 << 20;

pub struct Pipelines {
    vertices: Id,
    indices: Id,
    instances: Id,
    decode: Id,
    transforms: Id,
    bind: Id,
    hash_acc: Id,
    hash_cmp: Id,
}

impl Pipelines {
    /// Compiles the kernels.
    ///
    /// # Safety
    /// `device` is a live Metal device.
    pub unsafe fn new(device: Id) -> Result<Pipelines, RtError> {
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let src = format!("{COMMON}{GATHER_KERNELS}{INSTANCE_KERNEL}{DECODE_KERNEL}");
            let c = std::ffi::CString::new(src).map_err(|_| RtError::Failed("source".into()))?;
            let mut error: Id = std::ptr::null_mut();
            let lib = send!(device, c"newLibraryWithSource:options:error:",
                nsstring(&c) => Id, std::ptr::null_mut::<c_void>() => Id, &raw mut error => *mut Id; -> Id);
            if lib.is_null() {
                let text = if error.is_null() {
                    String::new()
                } else {
                    let d = send!(error, c"localizedDescription"; -> Id);
                    let p = send!(d, c"UTF8String"; -> *const std::ffi::c_char);
                    std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
                };
                return Err(RtError::Failed(format!(
                    "gather kernels do not compile: {text}"
                )));
            }
            let mut make = |name: &std::ffi::CStr| -> Result<Id, RtError> {
                let f = send!(lib, c"newFunctionWithName:", nsstring(name) => Id; -> Id);
                let p = send!(device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id);
                if p.is_null() {
                    Err(RtError::Failed(format!("pipeline {name:?}")))
                } else {
                    Ok(p)
                }
            };
            Ok(Pipelines {
                vertices: make(c"gather_vertices")?,
                indices: make(c"gather_indices")?,
                instances: make(c"convert_instances")?,
                decode: make(c"decode_level")?,
                transforms: make(c"gather_transforms")?,
                bind: make(c"bind_slots")?,
                hash_acc: make(c"hash_acc")?,
                hash_cmp: make(c"hash_cmp")?,
            })
        }
    }
}

pub(crate) unsafe fn dispatch2d(enc: Id, pipeline: Id, x: u64, y: u64) {
    // SAFETY: Metal calls on a live compute encoder.
    unsafe {
        send!(enc, c"setComputePipelineState:", pipeline => Id; -> ());
        let w = send!(pipeline, c"threadExecutionWidth"; -> u64).max(1);
        send!(enc, c"dispatchThreads:threadsPerThreadgroup:",
            Size3 { w: x, h: y, d: 1 } => Size3, Size3 { w: w.min(x), h: 1, d: 1 } => Size3; -> ());
    }
}

pub(crate) unsafe fn use_arena(enc: Id, arena: &[Id]) {
    // SAFETY: live buffers, read by the kernels.
    unsafe {
        for &b in arena {
            send!(enc, c"useResource:usage:", b => Id, 1u64 => u64; -> ());
        }
    }
}

/// Gathers `jobs` through `segments` (whose Metal buffers are `arena`).
///
/// # Safety
/// `device`, `queue` live; `arena` holds the buffers `segments` points into.
pub unsafe fn gather(
    p: &Pipelines,
    device: Id,
    queue: Id,
    segments: &Segments,
    arena: &[Id],
    jobs: &[GatherJob],
    budget: Duration,
) -> Result<Gathered, RtError> {
    if jobs.is_empty() || jobs.len() > MAX_JOBS {
        return Err(RtError::Unsupported(format!(
            "{} geometry jobs",
            jobs.len()
        )));
    }
    let (mut words, mut places) = (Vec::new(), Vec::new());
    let (mut nv, mut ni) = (0u64, 0u64);
    let (mut max_v, mut max_i) = (0u32, 0u32);
    for j in jobs {
        let icount = if j.index_format == 0 {
            j.vertex_count
        } else {
            j.index_count
        };
        if j.vertex_count > MAX_ELEMENTS_PER_JOB || icount > MAX_ELEMENTS_PER_JOB {
            return Err(RtError::Unsupported("a geometry too large".into()));
        }
        places.push((nv as u32, ni as u32));
        words.extend_from_slice(&job_words(j, nv as u32, ni as u32));
        nv += u64::from(j.vertex_count);
        ni += u64::from(icount);
        max_v = max_v.max(j.vertex_count);
        max_i = max_i.max(icount);
    }
    if nv > u64::from(u32::MAX) / 16 || ni > u64::from(u32::MAX) / 16 {
        return Err(RtError::Unsupported("gather too large".into()));
    }
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let seg_buf = shared_buffer(device, as_bytes(&segments.words()));
        let job_buf = shared_buffer(device, as_bytes(&words));
        let vertices = send!(device, c"newBufferWithLength:options:", (nv * 12).max(16) => u64, 0u64 => u64; -> Id);
        let indices = send!(device, c"newBufferWithLength:options:", (ni * 4).max(16) => u64, 0u64 => u64; -> Id);
        let status_buf = shared_buffer(device, as_bytes(&vec![0u32; jobs.len() * status::STRIDE]));
        if [seg_buf, job_buf, vertices, indices, status_buf]
            .iter()
            .any(|b| b.is_null())
        {
            release_all(&[seg_buf, job_buf, vertices, indices, status_buf]);
            return Err(RtError::Failed("gather buffers not made".into()));
        }
        let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
        for (pipeline, out, x) in [(p.vertices, vertices, max_v), (p.indices, indices, max_i)] {
            let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
            send!(enc, c"setBuffer:offset:atIndex:", seg_buf => Id, 0u64 => u64, 0u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", job_buf => Id, 0u64 => u64, 1u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", out => Id, 0u64 => u64, 2u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", status_buf => Id, 0u64 => u64, 3u64 => u64; -> ());
            use_arena(enc, arena);
            dispatch2d(enc, pipeline, u64::from(x.max(1)), jobs.len() as u64);
            send!(enc, c"endEncoding"; -> ());
        }
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: vec![seg_buf, job_buf],
            finished: false,
        };
        if let Err(e) = pending.wait("geometry gather", budget) {
            // The GPU may still use all of them: leak (Pending leaks its own).
            return Err(e);
        }
        let st = send!(status_buf, c"contents"; -> *const u32);
        let status = (0..jobs.len())
            .map(|i| *st.add(i * status::STRIDE))
            .collect();
        release_all(&[status_buf]);
        Ok(Gathered {
            vertices,
            indices,
            jobs: jobs.to_vec(),
            places,
            status,
        })
    }
}

/// Builds one bottom-level structure from the good jobs of `g` (each job a
/// geometry). `Unsupported` if none is good; bad jobs are left out.
///
/// # Safety
/// `device`, `queue` live; `g` finished.
pub unsafe fn build_gathered(
    device: Id,
    queue: Id,
    g: &Gathered,
    opaque: bool,
    budget: Duration,
) -> Result<crate::rt::Blas, RtError> {
    let good: Vec<usize> = (0..g.jobs.len()).filter(|&i| g.good(i)).collect();
    if good.is_empty() {
        return Err(RtError::Unsupported("no geometry gathered cleanly".into()));
    }
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let mut descs = Vec::new();
        let mut triangles = 0u64;
        for &i in &good {
            let d = send!(objc_getClass(c"MTLAccelerationStructureTriangleGeometryDescriptor".as_ptr()), c"descriptor"; -> Id);
            let (v0, i0) = g.places[i];
            send!(d, c"setVertexBuffer:", g.vertices => Id; -> ());
            send!(d, c"setVertexBufferOffset:", u64::from(v0) * 12 => u64; -> ());
            send!(d, c"setVertexStride:", 12u64 => u64; -> ());
            send!(d, c"setIndexBuffer:", g.indices => Id; -> ());
            send!(d, c"setIndexBufferOffset:", u64::from(i0) * 4 => u64; -> ());
            send!(d, c"setIndexType:", 1u64 => u64; -> ());
            send!(d, c"setTriangleCount:", u64::from(g.jobs[i].triangles()) => u64; -> ());
            send!(d, c"setOpaque:", u8::from(opaque) => u8; -> ());
            triangles += u64::from(g.jobs[i].triangles());
            descs.push(d);
        }
        let array = send!(objc_getClass(c"NSArray".as_ptr()), c"arrayWithObjects:count:",
            descs.as_ptr() => *const Id, descs.len() as u64 => u64; -> Id);
        let desc = send!(objc_getClass(c"MTLPrimitiveAccelerationStructureDescriptor".as_ptr()), c"descriptor"; -> Id);
        send!(desc, c"setGeometryDescriptors:", array => Id; -> ());
        let sizes = sizes_for(device, desc);
        if sizes.structure == 0 {
            return Err(RtError::Failed("Metal sized the structure at 0".into()));
        }
        let structure =
            send!(device, c"newAccelerationStructureWithSize:", sizes.structure => u64; -> Id);
        let scratch = send!(device, c"newBufferWithLength:options:", sizes.build_scratch.max(16) => u64, 32u64 => u64; -> Id);
        if structure.is_null() || scratch.is_null() {
            release_all(&[structure, scratch]);
            return Err(RtError::Failed("structure or scratch not made".into()));
        }
        let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
        let enc = send!(cmdbuf, c"accelerationStructureCommandEncoder"; -> Id);
        send!(enc, c"useResource:usage:", g.vertices => Id, 1u64 => u64; -> ());
        send!(enc, c"useResource:usage:", g.indices => Id, 1u64 => u64; -> ());
        send!(enc, c"buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:",
            structure => Id, desc => Id, scratch => Id, 0u64 => u64; -> ());
        send!(enc, c"endEncoding"; -> ());
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: vec![scratch],
            finished: false,
        };
        pending.wait("gathered structure build", budget)?;
        // The geometry buffers belong to `g`, which must outlive the structure.
        Ok(crate::rt::Blas {
            structure,
            triangles,
            size: sizes.structure,
            holds: Vec::new(),
        })
    }
}

// ---------------------------------------------------------------- instances

/// One instance of the title's top level, as `D3D12_RAYTRACING_INSTANCE_DESC`.
pub const D3D12_INSTANCE_SIZE: usize = 64;
/// Metal's `MTLIndirectAccelerationStructureInstanceDescriptor`.
pub const METAL_INSTANCE_SIZE: usize = 72;
pub const MAX_INSTANCES: u32 = 1 << 21;

const INSTANCE_KERNEL: &str = r#"
// Map: word 0 count, then 4 words each (blas address lo, hi, resource id lo, hi), sorted.
kernel void convert_instances(constant uint *segs [[buffer(0)]],
                              constant uint *map [[buffer(1)]],
                              constant uint *params [[buffer(2)]],   // 0,1: instance array address, 2: count
                              device uchar *out [[buffer(3)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid >= params[2]) return;
    device uint *o = (device uint *)(out + tid * 72);
    for (uint k = 0; k < 18; k++) o[k] = 0;                   // inactive by default
    ulong a = resolve(segs, u64(params[0], params[1]) + (ulong)tid * 64, 64);
    if (a == 0) return;
    device const uchar *p = (device const uchar *)a;
    float m[12];
    for (uint k = 0; k < 12; k++) {
        m[k] = as_type<float>(rd32(p + k * 4));
        if (!isfinite(m[k])) return;
    }
    uint idmask = rd32(p + 48), hitflags = rd32(p + 52);
    ulong blas = u64(rd32(p + 56), rd32(p + 60));
    uint n = map[0], lo = 0, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        if (u64(map[2 + mid * 4], map[3 + mid * 4]) < blas) lo = mid + 1; else hi = mid;
    }
    if (lo >= n || u64(map[2 + lo * 4], map[3 + lo * 4]) != blas) return;
    // Row-major 3x4 -> column-major 4x3 (column c = row 0..2 of column c).
    for (uint c = 0; c < 4; c++)
        for (uint r = 0; r < 3; r++)
            o[c * 3 + r] = as_type<uint>(m[r * 4 + c]);
    o[12] = (hitflags >> 24) & 0xF;      // options: the flag bits are Metal's
    o[13] = idmask >> 24;                 // mask
    o[14] = hitflags & 0xFFFFFF;          // intersection function table offset (hit group)
    o[15] = idmask & 0xFFFFFF;            // user id (instance id)
    o[16] = map[4 + lo * 4];              // resource id
    o[17] = map[5 + lo * 4];
}
"#;

/// Built structures by the title address they answer to: `(address, Metal
/// resource id)`.
pub fn instance_map_words(entries: &[(u64, u64)]) -> Vec<u32> {
    let mut e = entries.to_vec();
    e.sort_unstable();
    let mut w = vec![e.len() as u32, 0];
    for (va, id) in e {
        w.extend_from_slice(&[va as u32, (va >> 32) as u32, id as u32, (id >> 32) as u32]);
    }
    w
}

// Test hook: the map words of every top-level build made on this thread while it is armed.
#[cfg(test)]
thread_local! {
    pub(crate) static CAPTURED_MAPS: std::cell::RefCell<Option<Vec<Vec<u32>>>> = const { std::cell::RefCell::new(None) };
}

/// Test hook: the leaf directory map words of every instance-word encode made on this thread while it is armed.
#[cfg(test)]
thread_local! {
    pub(crate) static CAPTURED_DIR_MAPS: std::cell::RefCell<Option<Vec<Vec<u32>>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) unsafe fn capture_dir_map(buf: Id, words: usize) {
    // SAFETY: a live shared buffer of at least `words` words.
    unsafe {
        let p = send!(buf, c"contents"; -> *const u32);
        let w = std::slice::from_raw_parts(p, words).to_vec();
        CAPTURED_DIR_MAPS.with(|c| {
            if let Some(v) = c.borrow_mut().as_mut() {
                v.push(w);
            }
        });
    }
}

#[cfg(test)]
unsafe fn capture_map(buf: Id) {
    // SAFETY: a live shared buffer holding a map (its first word is the entry count).
    unsafe {
        let p = send!(buf, c"contents"; -> *const u32);
        let n = 2 + 4 * *p as usize;
        let words = std::slice::from_raw_parts(p, n).to_vec();
        CAPTURED_MAPS.with(|c| {
            if let Some(v) = c.borrow_mut().as_mut() {
                v.push(words);
            }
        });
    }
}

/// [`instance_map_words`] with its sort and its layout timed apart (`TARPON_RT_TOP_SPLIT`); the same words.
fn instance_map_words_split(entries: &[(u64, u64)], clock: &mut Option<std::time::Instant>) -> Vec<u32> {
    let mut e = entries.to_vec();
    crate::rt_split::lap(crate::rt_split::T_VEC, clock);
    e.sort_unstable();
    crate::rt_split::lap(crate::rt_split::T_SORT, clock);
    let mut w = vec![e.len() as u32, 0];
    for (va, id) in e {
        w.extend_from_slice(&[va as u32, (va >> 32) as u32, id as u32, (id >> 32) as u32]);
    }
    crate::rt_split::lap(crate::rt_split::T_WORDS, clock);
    w
}

/// Converts `count` instance descriptions at title address `instances_va`
/// into Metal's indirect descriptors (a buffer of `count` x 72 bytes).
///
/// # Safety
/// `device`, `queue` live; `arena` holds the buffers `segments` points into.
#[allow(clippy::too_many_arguments)]
pub unsafe fn convert_instances(
    p: &Pipelines,
    device: Id,
    queue: Id,
    segments: &Segments,
    arena: &[Id],
    instances_va: u64,
    count: u32,
    map: &[(u64, u64)],
    budget: Duration,
) -> Result<Id, RtError> {
    if count == 0 || count > MAX_INSTANCES {
        return Err(RtError::Unsupported(format!("{count} instances")));
    }
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let seg_buf = shared_buffer(device, as_bytes(&segments.words()));
        let map_buf = shared_buffer(device, as_bytes(&instance_map_words(map)));
        let params = [instances_va as u32, (instances_va >> 32) as u32, count, 0];
        let par_buf = shared_buffer(device, as_bytes(&params));
        let out = send!(device, c"newBufferWithLength:options:", u64::from(count) * METAL_INSTANCE_SIZE as u64 => u64, 0u64 => u64; -> Id);
        if [seg_buf, map_buf, par_buf, out].iter().any(|b| b.is_null()) {
            release_all(&[seg_buf, map_buf, par_buf, out]);
            return Err(RtError::Failed("instance buffers not made".into()));
        }
        let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
        let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
        for (i, b) in [seg_buf, map_buf, par_buf, out].into_iter().enumerate() {
            send!(enc, c"setBuffer:offset:atIndex:", b => Id, 0u64 => u64, i as u64 => u64; -> ());
        }
        use_arena(enc, arena);
        dispatch2d(enc, p.instances, u64::from(count), 1);
        send!(enc, c"endEncoding"; -> ());
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: vec![seg_buf, map_buf, par_buf],
            finished: false,
        };
        pending.wait("instance conversion", budget)?;
        Ok(out)
    }
}

/// Builds the top-level structure over `count` converted instances; the
/// bottom-level structures `blases` stay alive and are `useResource`d by
/// whoever traces.
///
/// # Safety
/// `device`, `queue` live; `descriptors` from [`convert_instances`].
pub unsafe fn build_top(
    device: Id,
    queue: Id,
    descriptors: Id,
    count: u32,
    budget: Duration,
) -> Result<Id, RtError> {
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let desc = send!(objc_getClass(c"MTLInstanceAccelerationStructureDescriptor".as_ptr()), c"descriptor"; -> Id);
        send!(desc, c"setInstanceDescriptorType:", 3u64 => u64; -> ()); // indirect
        send!(desc, c"setInstanceDescriptorBuffer:", descriptors => Id; -> ());
        send!(desc, c"setInstanceDescriptorStride:", METAL_INSTANCE_SIZE as u64 => u64; -> ());
        send!(desc, c"setInstanceCount:", u64::from(count) => u64; -> ());
        send!(desc, c"setUsage:", 1u64 => u64; -> ()); // refit allowed
        let sizes = sizes_for(device, desc);
        if sizes.structure == 0 {
            return Err(RtError::Failed("Metal sized the top level at 0".into()));
        }
        let structure =
            send!(device, c"newAccelerationStructureWithSize:", sizes.structure => u64; -> Id);
        let scratch = send!(device, c"newBufferWithLength:options:", sizes.build_scratch.max(16) => u64, 32u64 => u64; -> Id);
        if structure.is_null() || scratch.is_null() {
            release_all(&[structure, scratch]);
            return Err(RtError::Failed("top level or scratch not made".into()));
        }
        let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
        let enc = send!(cmdbuf, c"accelerationStructureCommandEncoder"; -> Id);
        send!(enc, c"useResource:usage:", descriptors => Id, 1u64 => u64; -> ());
        send!(enc, c"buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:",
            structure => Id, desc => Id, scratch => Id, 0u64 => u64; -> ());
        send!(enc, c"endEncoding"; -> ());
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: vec![scratch],
            finished: false,
        };
        pending.wait("top-level build", budget)?;
        Ok(structure)
    }
}

/// Refits `source` (a top level of the same instance count) to the converted instances in `descriptors`,
/// into a new structure `destination` of the same size (the source stays intact for work still reading it).
/// Metal's refit keeps the tree and follows the new transforms, masks and referenced structures.
///
/// # Safety
/// `device`, `queue` live; `descriptors` from [`convert_instances`] over the same count `source` was built for.
pub unsafe fn refit_top(
    device: Id,
    queue: Id,
    source: Id,
    descriptors: Id,
    count: u32,
    budget: Duration,
) -> Result<Id, RtError> {
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let desc = send!(objc_getClass(c"MTLInstanceAccelerationStructureDescriptor".as_ptr()), c"descriptor"; -> Id);
        send!(desc, c"setInstanceDescriptorType:", 3u64 => u64; -> ());
        send!(desc, c"setInstanceDescriptorBuffer:", descriptors => Id; -> ());
        send!(desc, c"setInstanceDescriptorStride:", METAL_INSTANCE_SIZE as u64 => u64; -> ());
        send!(desc, c"setInstanceCount:", u64::from(count) => u64; -> ());
        send!(desc, c"setUsage:", 1u64 => u64; -> ()); // refit allowed
        let sizes = sizes_for(device, desc);
        let destination =
            send!(device, c"newAccelerationStructureWithSize:", sizes.structure => u64; -> Id);
        let scratch = send!(device, c"newBufferWithLength:options:", sizes.refit_scratch.max(16) => u64, 32u64 => u64; -> Id);
        if destination.is_null() || scratch.is_null() {
            release_all(&[destination, scratch]);
            return Err(RtError::Failed("refit destination or scratch not made".into()));
        }
        let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
        let enc = send!(cmdbuf, c"accelerationStructureCommandEncoder"; -> Id);
        send!(enc, c"useResource:usage:", descriptors => Id, 1u64 => u64; -> ());
        send!(enc, c"refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:",
            source => Id, desc => Id, destination => Id, scratch => Id, 0u64 => u64; -> ());
        send!(enc, c"endEncoding"; -> ());
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: vec![scratch],
            finished: false,
        };
        pending.wait("top-level refit", budget)?;
        Ok(destination)
    }
}

// -------------------------------------------------------------------- trace

/// Trace kernel over a top-level structure: `mode` 0 closest hit (t,
/// instance id), 1 any hit (a shadow ray: `t` 1 = hit, -1 = miss).
pub const TOP_TRACE_KERNEL: &std::ffi::CStr = cr#"
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;
kernel void trace_top(instance_acceleration_structure as [[buffer(0)]],
                      device const float *rays [[buffer(1)]],
                      device float *out_t [[buffer(2)]],
                      device uint *out_inst [[buffer(3)]],
                      constant uint &mode [[buffer(4)]],
                      constant uint &cull [[buffer(5)]],
                      constant uint &imask [[buffer(6)]],
                      uint i [[thread_position_in_grid]]) {
    ray r;
    r.origin = float3(rays[i * 6 + 0], rays[i * 6 + 1], rays[i * 6 + 2]);
    r.direction = float3(rays[i * 6 + 3], rays[i * 6 + 4], rays[i * 6 + 5]);
    r.min_distance = 0.0f;
    r.max_distance = 1.0e30f;
    intersection_params prm;
    prm.force_opacity(forced_opacity::opaque);
    if (mode == 1) prm.accept_any_intersection(true);
    // The ray's face culling (D3D12's CULL_BACK_FACING / CULL_FRONT_FACING) and instance mask.
    if (cull == 1) prm.set_triangle_cull_mode(triangle_cull_mode::back);
    if (cull == 2) prm.set_triangle_cull_mode(triangle_cull_mode::front);
    intersection_query<triangle_data, instancing> q(r, as, imask, prm);
    q.next();
    if (q.get_committed_intersection_type() == intersection_type::triangle) {
        out_t[i] = mode == 1 ? 1.0f : q.get_committed_distance();
        out_inst[i] = q.get_committed_user_instance_id();
    } else {
        out_t[i] = -1.0f;
        out_inst[i] = 0xffffffffu;
    }
}
"#;

/// Traces `rays` against the top level `tlas` (one chunk, one command
/// buffer) with every bottom-level structure in `blases` resident:
/// `(t, instance user id)` per ray, `t < 0` a miss.
///
/// # Safety
/// `device`, `queue` live; the structures are built and live.
pub unsafe fn trace_top(
    device: Id,
    queue: Id,
    tlas: Id,
    blases: &[Id],
    rays: &[crate::rt::Ray],
    any_hit: bool,
    budget: Duration,
) -> Result<Vec<(f32, u32)>, RtError> {
    // SAFETY: forwarded.
    unsafe { trace_top_with(device, queue, tlas, blases, rays, any_hit, 0, 0xFF, budget) }
}

/// [`trace_top`] with a ray's face culling (0 none, 1 back faces, 2 front faces) and instance mask.
///
/// # Safety
/// As [`trace_top`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn trace_top_with(
    device: Id,
    queue: Id,
    tlas: Id,
    blases: &[Id],
    rays: &[crate::rt::Ray],
    any_hit: bool,
    cull: u32,
    mask: u32,
    budget: Duration,
) -> Result<Vec<(f32, u32)>, RtError> {
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let mut error: Id = std::ptr::null_mut();
        let lib = send!(device, c"newLibraryWithSource:options:error:",
            nsstring(TOP_TRACE_KERNEL) => Id, std::ptr::null_mut::<c_void>() => Id, &raw mut error => *mut Id; -> Id);
        if lib.is_null() {
            return Err(RtError::Failed("top trace kernel does not compile".into()));
        }
        let f = send!(lib, c"newFunctionWithName:", nsstring(c"trace_top") => Id; -> Id);
        let pipeline = send!(device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id);
        if pipeline.is_null() {
            return Err(RtError::Failed("top trace pipeline not made".into()));
        }
        let flat: Vec<f32> = rays
            .iter()
            .flat_map(|r| r.0.into_iter().chain(r.1))
            .collect();
        let n = rays.len() as u64;
        let ray_buf = shared_buffer(device, as_bytes(&flat));
        let out_t =
            send!(device, c"newBufferWithLength:options:", n * 4 => u64, 0u64 => u64; -> Id);
        let out_i =
            send!(device, c"newBufferWithLength:options:", n * 4 => u64, 0u64 => u64; -> Id);
        let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
        let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
        send!(enc, c"setComputePipelineState:", pipeline => Id; -> ());
        send!(enc, c"setAccelerationStructure:atBufferIndex:", tlas => Id, 0u64 => u64; -> ());
        for (i, b) in [ray_buf, out_t, out_i].into_iter().enumerate() {
            send!(enc, c"setBuffer:offset:atIndex:", b => Id, 0u64 => u64, (i + 1) as u64 => u64; -> ());
        }
        let mode = u32::from(any_hit);
        send!(enc, c"setBytes:length:atIndex:", (&raw const mode).cast::<c_void>() => *const c_void, 4u64 => u64, 4u64 => u64; -> ());
        send!(enc, c"setBytes:length:atIndex:", (&raw const cull).cast::<c_void>() => *const c_void, 4u64 => u64, 5u64 => u64; -> ());
        send!(enc, c"setBytes:length:atIndex:", (&raw const mask).cast::<c_void>() => *const c_void, 4u64 => u64, 6u64 => u64; -> ());
        send!(enc, c"useResource:usage:", tlas => Id, 1u64 => u64; -> ());
        for &b in blases {
            send!(enc, c"useResource:usage:", b => Id, 1u64 => u64; -> ());
        }
        dispatch2d(enc, pipeline, n, 1);
        send!(enc, c"endEncoding"; -> ());
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: vec![ray_buf, out_t, out_i],
            finished: false,
        };
        pending.wait("top-level trace", budget)?;
        // `pending` released its holds only when dropped: read first.
        let (t, i) = (
            send!(out_t, c"contents"; -> *const f32),
            send!(out_i, c"contents"; -> *const u32),
        );
        Ok((0..rays.len()).map(|k| (*t.add(k), *i.add(k))).collect())
    }
}

/// The Metal resource id of a built structure (what an instance names).
///
/// # Safety
/// `structure` is a live acceleration structure.
pub unsafe fn resource_id(structure: Id) -> u64 {
    // SAFETY: `gpuResourceID` returns a one-word struct.
    unsafe { send!(structure, c"gpuResourceID"; -> u64) }
}

// ------------------------------------------------------------ BVH4 decoding

/// Levels the decoder walks (a title's trees are shallower; a deeper or
/// cyclic one is refused, not followed).
pub const DECODE_LEVELS: u32 = 40;
/// Nodes one level may hold, and triangles one decode may emit.
pub const DECODE_FRONTIER: u32 = 1 << 16;
pub const DECODE_MAX_TRIANGLES: u32 = 4 << 20;

const DECODE_KERNEL: &str = r#"
// params: 0,1 base address, 2 level, 3 frontier capacity, 4 triangle capacity.
// counts: [0..64) nodes per level, [64] triangles, [65] status.
kernel void decode_level(constant uint *segs [[buffer(0)]],
                         constant uint *p [[buffer(1)]],
                         device uint *frontier [[buffer(2)]],
                         device atomic_uint *counts [[buffer(3)]],
                         device packed_float3 *ov [[buffer(4)]],
                         device uint *oi [[buffer(5)]],
                         device uint *ids [[buffer(6)]],
                         uint tid [[thread_position_in_grid]]) {
    uint level = p[2], cap = p[3];
    uint n = min(atomic_load_explicit(&counts[level], memory_order_relaxed), cap);
    if (tid >= n) return;
    uint ptr = frontier[level * cap + tid];
    uint type = ptr & 7u;
    ulong va = u64(p[0], p[1]) + (ulong)(ptr & ~7u) * 8;
    if (type == 4 || type == 5) {
        ulong a = resolve(segs, va, 16);
        if (a == 0) { atomic_fetch_or_explicit(&counts[65], 1u, memory_order_relaxed); return; }
        device const uchar *q = (device const uchar *)a;
        for (uint c = 0; c < 4; c++) {
            uint child = rd32(q + c * 4);
            if (child == 0xffffffffu) continue;
            if (level + 1 >= 40) { atomic_fetch_or_explicit(&counts[65], 16u, memory_order_relaxed); return; }
            uint k = atomic_fetch_add_explicit(&counts[level + 1], 1u, memory_order_relaxed);
            if (k >= cap) { atomic_fetch_or_explicit(&counts[65], 32u, memory_order_relaxed); continue; }
            frontier[(level + 1) * cap + k] = child;
        }
    } else if (type < 4) {
        ulong a = resolve(segs, va, 64);
        if (a == 0) { atomic_fetch_or_explicit(&counts[65], 1u, memory_order_relaxed); return; }
        device const uchar *q = (device const uchar *)a;
        uint t = atomic_fetch_add_explicit(&counts[64], 1u, memory_order_relaxed);
        if (t >= p[4]) { atomic_fetch_or_explicit(&counts[65], 32u, memory_order_relaxed); return; }
        // Vertex table of GPURT: type 0 (V0 V1 V2), 1 (V1 V3 V2), 2 (V2 V3 V4), 3 (V2 V4 V0).
        uint v0 = type == 0 ? 0 : (type == 1 ? 1 : (type == 2 ? 2 : 2));
        uint v1 = type == 0 ? 1 : (type == 1 ? 3 : (type == 2 ? 3 : 4));
        uint v2 = type == 0 ? 2 : (type == 1 ? 2 : (type == 2 ? 4 : 0));
        uint vs[3] = {v0, v1, v2};
        bool bad = false;
        for (uint k = 0; k < 3; k++) {
            device const uchar *v = q + vs[k] * 12;
            float3 x = float3(as_type<float>(rd32(v)), as_type<float>(rd32(v + 4)), as_type<float>(rd32(v + 8)));
            if (!all(isfinite(x))) { bad = true; x = float3(0.0f); }
            ov[t * 3 + k] = packed_float3(x);
            oi[t * 3 + k] = t * 3 + k;
        }
        if (bad) atomic_fetch_or_explicit(&counts[65], 2u, memory_order_relaxed);
        ids[t * 2] = rd32(q + 60);
        ids[t * 2 + 1] = type;
    }
    // Procedural (7) and instance (6) nodes hold no triangles.
}
"#;

/// A decoded bottom-level tree: the triangles as a one-job [`Gathered`]
/// (build it with [`build_gathered`]) and, per triangle, the title's id
/// word of its node and the node type.
pub struct Decoded {
    pub gathered: Gathered,
    pub ids: Id,
    pub triangles: u32,
}

impl Drop for Decoded {
    fn drop(&mut self) {
        // SAFETY: made here and finished.
        unsafe { release_all(&[self.ids]) }
    }
}

/// Decodes the BVH4 at title address `base` (nodes at `base + (pointer &
/// !7) * 8`, the pointer's low bits the node type) from `root`, breadth
/// first on the GPU, [`DECODE_LEVELS`] levels in one command buffer. A node
/// outside the segments, a tree too deep or too big, or a vertex that is not
/// finite marks the result bad (it builds nothing).
///
/// # Safety
/// `device`, `queue` live; `arena` holds the buffers `segments` points into.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_bvh4(
    p: &Pipelines,
    device: Id,
    queue: Id,
    segments: &Segments,
    arena: &[Id],
    base: u64,
    root: u32,
    budget: Duration,
) -> Result<Decoded, RtError> {
    let (cap, max_tris) = (DECODE_FRONTIER, DECODE_MAX_TRIANGLES);
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let seg_buf = shared_buffer(device, as_bytes(&segments.words()));
        let frontier = send!(device, c"newBufferWithLength:options:", u64::from(cap) * u64::from(DECODE_LEVELS + 1) * 4 => u64, 0u64 => u64; -> Id);
        let mut counts = vec![0u32; 66];
        counts[0] = 1;
        let counts_buf = shared_buffer(device, as_bytes(&counts));
        let vertices = send!(device, c"newBufferWithLength:options:", u64::from(max_tris) * 36 => u64, 0u64 => u64; -> Id);
        let indices = send!(device, c"newBufferWithLength:options:", u64::from(max_tris) * 12 => u64, 0u64 => u64; -> Id);
        let ids = send!(device, c"newBufferWithLength:options:", u64::from(max_tris) * 8 => u64, 0u64 => u64; -> Id);
        if [seg_buf, frontier, counts_buf, vertices, indices, ids]
            .iter()
            .any(|b| b.is_null())
        {
            release_all(&[seg_buf, frontier, counts_buf, vertices, indices, ids]);
            return Err(RtError::Failed("decode buffers not made".into()));
        }
        *send!(frontier, c"contents"; -> *mut u32) = root;
        let cmdbuf = send!(queue, c"commandBuffer"; -> Id);
        for level in 0..DECODE_LEVELS {
            let params = [base as u32, (base >> 32) as u32, level, cap, max_tris, 0];
            let enc = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
            send!(enc, c"setBuffer:offset:atIndex:", seg_buf => Id, 0u64 => u64, 0u64 => u64; -> ());
            send!(enc, c"setBytes:length:atIndex:", params.as_ptr().cast::<c_void>() => *const c_void, 24u64 => u64, 1u64 => u64; -> ());
            for (i, b) in [frontier, counts_buf, vertices, indices, ids]
                .into_iter()
                .enumerate()
            {
                send!(enc, c"setBuffer:offset:atIndex:", b => Id, 0u64 => u64, (i + 2) as u64 => u64; -> ());
            }
            use_arena(enc, arena);
            dispatch2d(enc, p.decode, u64::from(cap), 1);
            send!(enc, c"endEncoding"; -> ());
        }
        send!(cmdbuf, c"commit"; -> ());
        let mut pending = Pending {
            cmdbuf,
            holds: vec![seg_buf, frontier],
            finished: false,
        };
        pending.wait("BVH4 decode", budget)?;
        let c = send!(counts_buf, c"contents"; -> *const u32);
        let (tris, st) = (*c.add(64), *c.add(65));
        release_all(&[counts_buf]);
        let triangles = tris.min(max_tris);
        let mut status = st;
        if tris > max_tris {
            status |= status::OVERFLOW;
        }
        let job = GatherJob {
            transform_va: 0,
            vertex_va: 0,
            vertex_stride: 12,
            vertex_format: 6,
            vertex_count: triangles * 3,
            index_format: 0,
            index_va: 0,
            index_count: 0,
        };
        let gathered = Gathered {
            vertices,
            indices,
            jobs: vec![job],
            places: vec![(0, 0)],
            status: vec![status],
        };
        Ok(Decoded {
            gathered,
            ids,
            triangles,
        })
    }
}

// ------------------------------------------------------------ buffer pool

/// Metal buffers of an encoded build are made again for each of thousands of
/// builds; they are kept by power-of-two size and storage mode and handed out
/// again once the command buffer that used them is done (`pool_release`).
#[derive(Default)]
struct PoolState {
    free: std::collections::HashMap<(u64, u64), Vec<usize>>,
    meta: std::collections::HashMap<usize, (u64, u64)>,
    free_bytes: u64,
}

static POOL: std::sync::Mutex<Option<PoolState>> = std::sync::Mutex::new(None);

/// The most free memory the pool keeps.
const POOL_LIMIT: u64 = 768 << 20;

unsafe fn pool_get(device: Id, len: u64, options: u64) -> Id {
    let class = len.max(4096).next_power_of_two();
    let mut g = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let st = g.get_or_insert_with(PoolState::default);
    if let Some(p) = st.free.get_mut(&(class, options)).and_then(Vec::pop) {
        st.free_bytes -= class;
        return p as Id;
    }
    // SAFETY: a new buffer of `class` bytes.
    let b = unsafe {
        send!(device, c"newBufferWithLength:options:", class => u64, options => u64; -> Id)
    };
    if !b.is_null() {
        st.meta.insert(b as usize, (class, options));
    }
    b
}

/// A shared (CPU-written) pooled buffer holding `bytes`; with `zero_rest`, zeroed past them.
unsafe fn pool_shared(device: Id, bytes: &[u8], zero_rest: bool) -> Id {
    // SAFETY: a shared buffer of at least `bytes.len()`.
    unsafe {
        let b = pool_get(device, bytes.len().max(16) as u64, 0);
        if !b.is_null() {
            let dst = send!(b, c"contents"; -> *mut u8);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            if zero_rest {
                let class = POOL
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .and_then(|s| s.meta.get(&(b as usize)).map(|m| m.0))
                    .unwrap_or(bytes.len() as u64);
                std::ptr::write_bytes(
                    dst.add(bytes.len()),
                    0,
                    (class as usize).saturating_sub(bytes.len()),
                );
            }
        }
        b
    }
}

/// Gives pooled buffers back (others are released), once nothing uses them.
unsafe fn pool_release(ids: &[Id]) {
    let mut g = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let st = g.get_or_insert_with(PoolState::default);
    for &id in ids {
        if id.is_null() {
            continue;
        }
        match st.meta.get(&(id as usize)).copied() {
            Some((class, options)) if st.free_bytes + class <= POOL_LIMIT => {
                st.free
                    .entry((class, options))
                    .or_default()
                    .push(id as usize);
                st.free_bytes += class;
            }
            known => {
                if known.is_some() {
                    st.meta.remove(&(id as usize));
                }
                // SAFETY: ours, and nothing uses it.
                unsafe { send!(id, c"release"; -> ()) };
            }
        }
    }
}

// -------------------------------------------------- encoding without waiting

/// A build encoded into someone else's command buffer ([`encode_build`]):
/// the structure and everything its GPU work uses, to be kept until that
/// command buffer has completed, and the per-job status buffer to read then.
pub struct Encoded {
    pub structure: Id,
    pub triangles: u64,
    pub size: u64,
    pub jobs: usize,
    pub status_buf: Id,
    holds: Vec<Id>,
    /// The jobs encoded (those with triangles), for the reports.
    pub job_info: Vec<GatherJob>,
    /// CPU microseconds the encode took: descriptors and sizes, buffer and structure allocations, encoding.
    pub micros: [u64; 3],
    /// Whether [`Self::release`] releases `structure` (false for a refit's, and for one the caller keeps).
    pub owns: bool,
    /// A top level's header buffer (its resource id) and the GPU address of it; null/0 otherwise.
    pub header: Id,
    pub header_va: u64,
    /// A top level built into the structure (and header) the destination already had (`TARPON_RT_TLAS_REUSE`):
    /// nothing was allocated, and [`Self::structure`] and [`Self::header`] are the ones the ledger holds.
    pub reused: bool,
    /// The bytes allocated for [`Self::structure`] (at least [`Self::size`], which is what the build needs).
    pub alloc: u64,
    /// A bottom-level build's gathered buffers and each job's first vertex and index in them (the exact
    /// builder flattens these on the GPU); held with the rest until the command buffer completes.
    pub(crate) gathered: Option<(Id, Id, Id, Vec<(u32, u32)>)>,
}

impl Encoded {
    /// Reads each job's status (call only once the command buffer completed).
    ///
    /// # Safety
    /// The command buffer `self` was encoded into has completed.
    pub unsafe fn statuses(&self) -> Vec<u32> {
        // SAFETY: the GPU is done with the status buffer.
        unsafe {
            self.statuses_with_addresses()
                .into_iter()
                .map(|s| s.0)
                .collect()
        }
    }

    /// Each job's status bits and the first address that did not resolve (0: none).
    ///
    /// # Safety
    /// As [`Self::statuses`].
    pub unsafe fn statuses_with_addresses(&self) -> Vec<(u32, u64)> {
        // SAFETY: as the detailed form.
        unsafe {
            self.statuses_detailed()
                .into_iter()
                .map(|s| (s.0, s.1))
                .collect()
        }
    }

    /// Status bits, the first unresolved address, and the largest index read.
    ///
    /// # Safety
    /// As [`Self::statuses`].
    pub unsafe fn statuses_detailed(&self) -> Vec<(u32, u64, u32)> {
        // SAFETY: a shared buffer of `jobs` x STRIDE words, the GPU is done with it.
        unsafe {
            let p = send!(self.status_buf, c"contents"; -> *const u32);
            (0..self.jobs)
                .map(|i| {
                    let w = p.add(i * status::STRIDE);
                    (
                        *w,
                        u64::from(*w.add(1)) | u64::from(*w.add(2)) << 32,
                        *w.add(3),
                    )
                })
                .collect()
        }
    }

    /// Releases it all.
    ///
    /// # Safety
    /// The command buffer `self` was encoded into has completed, and nothing
    /// traces `structure` any more.
    pub unsafe fn release(self) {
        // SAFETY: by the caller; everything here is ours.
        unsafe {
            pool_release(&[self.status_buf]);
            if self.owns {
                release_all(&[self.structure]);
            }
            pool_release(&self.holds);
        }
    }
}

pub(crate) unsafe fn fence_wait(enc: Id, fence: Id) {
    // SAFETY: `waitForFence:` on an open encoder that has it.
    unsafe {
        if !fence.is_null() {
            send!(enc, c"waitForFence:", fence => Id; -> ());
        }
    }
}

pub(crate) unsafe fn fence_update(enc: Id, fence: Id) {
    // SAFETY: `updateFence:` on an open encoder that has it.
    unsafe {
        if !fence.is_null() {
            send!(enc, c"updateFence:", fence => Id; -> ());
        }
    }
}

/// Encodes into `cmdbuf` (no encoder open; not committed here) the gather
/// of `jobs` and the build of one bottom-level structure from them, each
/// encoder waiting for `fence` first and updating it after (0: a fence of
/// ours orders the two). Nothing waits on the CPU: a job whose addresses do
/// not resolve (or whose vertices are not finite, or whose index leaves its
/// vertices) is made of zero vertices and index 0, which are degenerate
/// triangles no ray hits; its status says so once the command buffer has
/// completed ([`Encoded::statuses`]). Memory the GPU wrote earlier in the
/// same list is read as it is when this runs on the GPU, after `fence`.
///
/// # Safety
/// `device`, `cmdbuf` live, `cmdbuf` with no encoder open; `fence` 0 or a
/// live `MTLFence`; `arena` holds the buffers `segments` points into and
/// they live until the command buffer completes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prepare_build(
    device: Id,
    fence: Id,
    segments: &Segments,
    jobs: &[GatherJob],
    opaque: bool,
    per_geometry: Option<&[bool]>,
    refit_of: Id,
    keep_desc: bool,
) -> Result<Prepared, RtError> {
    let jobs: Vec<GatherJob> = jobs.iter().copied().filter(|j| j.triangles() > 0).collect();
    if jobs.is_empty() || jobs.len() > MAX_JOBS {
        return Err(RtError::Unsupported(format!(
            "{} geometry jobs",
            jobs.len()
        )));
    }
    let (mut words, mut places) = (Vec::new(), Vec::new());
    let (mut nv, mut ni) = (0u64, 0u64);
    let (mut max_v, mut max_i) = (0u32, 0u32);
    for j in &jobs {
        let icount = if j.index_format == 0 {
            j.vertex_count
        } else {
            j.index_count
        };
        if j.vertex_count > MAX_ELEMENTS_PER_JOB || icount > MAX_ELEMENTS_PER_JOB {
            return Err(RtError::Unsupported("a geometry too large".into()));
        }
        places.push((nv as u32, ni as u32));
        words.extend_from_slice(&job_words(j, nv as u32, ni as u32));
        nv += u64::from(j.vertex_count);
        ni += u64::from(icount);
        max_v = max_v.max(j.vertex_count);
        max_i = max_i.max(icount);
    }
    if nv > u64::from(u32::MAX) / 16 || ni > u64::from(u32::MAX) / 16 {
        return Err(RtError::Unsupported("gather too large".into()));
    }
    let jobs_len = jobs.len();
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let t0 = std::time::Instant::now();
        let mut clock = crate::rt_split::start();
        let seg_words = segments.words();
        let seg_buf = pool_shared(device, as_bytes(&seg_words), false);
        let job_buf = pool_shared(device, as_bytes(&words), false);
        let vertices = pool_get(device, (nv * 12).max(16), 32);
        let indices = pool_get(device, (ni * 4).max(16), 32);
        let status_buf = pool_shared(
            device,
            as_bytes(&vec![0u32; jobs.len() * status::STRIDE]),
            true,
        );
        let transforms = pool_get(device, (jobs.len() as u64 * 48).max(16), 32);
        let own_fence = if fence.is_null() {
            send!(device, c"newFence"; -> Id)
        } else {
            std::ptr::null_mut()
        };
        let chain = if fence.is_null() { own_fence } else { fence };
        crate::rt_split::lap(crate::rt_split::B_BUFFERS, &mut clock);

        // `TARPON_RT_SIZE_CACHE`: this thread's reusable vector (a fresh one if it is in use).
        let mut descs = if crate::rt_size::on() { crate::rt_size::scratch_take() } else { Vec::new() };
        let mut triangles = 0u64;
        for (k, j) in jobs.iter().enumerate() {
            let d = send!(objc_getClass(c"MTLAccelerationStructureTriangleGeometryDescriptor".as_ptr()), c"descriptor"; -> Id);
            let (v0, i0) = places[k];
            send!(d, c"setVertexBuffer:", vertices => Id; -> ());
            send!(d, c"setVertexBufferOffset:", u64::from(v0) * 12 => u64; -> ());
            send!(d, c"setVertexStride:", 12u64 => u64; -> ());
            send!(d, c"setIndexBuffer:", indices => Id; -> ());
            send!(d, c"setIndexBufferOffset:", u64::from(i0) * 4 => u64; -> ());
            send!(d, c"setIndexType:", 1u64 => u64; -> ());
            send!(d, c"setTriangleCount:", u64::from(j.triangles()) => u64; -> ());
            let this = per_geometry
                .and_then(|o| o.get(k))
                .copied()
                .unwrap_or(opaque);
            send!(d, c"setOpaque:", u8::from(this) => u8; -> ());
            send!(d, c"setTransformationMatrixBuffer:", transforms => Id; -> ());
            send!(d, c"setTransformationMatrixBufferOffset:", k as u64 * 48 => u64; -> ());
            triangles += u64::from(j.triangles());
            descs.push(d);
        }
        let array = send!(objc_getClass(c"NSArray".as_ptr()), c"arrayWithObjects:count:",
            descs.as_ptr() => *const Id, descs.len() as u64 => u64; -> Id);
        let desc = send!(objc_getClass(c"MTLPrimitiveAccelerationStructureDescriptor".as_ptr()), c"descriptor"; -> Id);
        send!(desc, c"setUsage:", 1u64 => u64; -> ()); // refit allowed
        send!(desc, c"setGeometryDescriptors:", array => Id; -> ());
        let geometry_count = descs.len();
        crate::rt_size::scratch_put(descs);
        let t1 = std::time::Instant::now();
        crate::rt_split::lap(crate::rt_split::B_DESCS, &mut clock);
        let sizes = crate::rt_size::sizes_keyed(device, desc, || {
            debug_assert_eq!(geometry_count, jobs.len());
            crate::rt_size::blas_key(jobs.iter().enumerate().map(|(k, j)| {
                (j.triangles(), per_geometry.and_then(|o| o.get(k)).copied().unwrap_or(opaque))
            }))
        });
        crate::rt_split::lap(crate::rt_split::B_SIZE, &mut clock);
        let t2 = std::time::Instant::now();
        let refit = !refit_of.is_null();
        let structure = if refit {
            refit_of
        } else if sizes.structure == 0 {
            std::ptr::null_mut()
        } else {
            send!(device, c"newAccelerationStructureWithSize:", sizes.structure => u64; -> Id)
        };
        let scratch_size = if refit {
            sizes.refit_scratch
        } else {
            sizes.build_scratch
        };
        let scratch = pool_get(device, scratch_size.max(16), 32);
        let mut holds = vec![seg_buf, job_buf, vertices, indices, scratch, transforms];
        if !own_fence.is_null() {
            holds.push(own_fence);
        }
        if holds
            .iter()
            .chain([&status_buf, &structure])
            .any(|b| b.is_null())
        {
            pool_release(&holds);
            pool_release(&[status_buf]);
            if !refit {
                release_all(&[structure]);
            }
            return Err(RtError::Failed("build buffers not made".into()));
        }
        let t3 = std::time::Instant::now();
        crate::rt_split::lap(crate::rt_split::B_ALLOC, &mut clock);
        crate::rt_split::count(crate::rt_split::B_CALLS);
        if keep_desc {
            // The descriptor outlives this call (a deferred group encodes it later).
            send!(desc, c"retain"; -> Id);
        }
        let us =
            |a: std::time::Instant, b: std::time::Instant| b.duration_since(a).as_micros() as u64;
        let enc = Encoded {
            structure,
            triangles,
            size: sizes.structure,
            jobs: jobs.len(),
            status_buf,
            holds,
            micros: [us(t0, t1) + us(t1, t2), us(t2, t3), 0],
            owns: !refit,
            header: std::ptr::null_mut(),
            header_va: 0,
            reused: false,
            alloc: 0,
            gathered: Some((vertices, indices, transforms, places.clone())),
            job_info: jobs,
        };
        Ok(Prepared {
            enc,
            seg_buf,
            job_buf,
            vertices,
            indices,
            transforms,
            structure,
            desc,
            scratch,
            refit,
            chain,
            max_v,
            max_i,
            njobs: jobs_len,
            keep_desc,
            words: [(nv * 3) as u32, ni as u32, (jobs_len * 12) as u32],
            hash: None,
        })
    }
}

/// A bottom-level build whose buffers and descriptors are made ([`prepare_build`]) and whose GPU work is not yet
/// encoded: the gathers and the builds of several of them go into ONE compute encoder and ONE acceleration
/// structure encoder ([`encode_gather`], [`encode_as`]) instead of two encoders each.
pub struct Prepared {
    pub enc: Encoded,
    seg_buf: Id,
    job_buf: Id,
    vertices: Id,
    indices: Id,
    transforms: Id,
    structure: Id,
    desc: Id,
    scratch: Id,
    refit: bool,
    chain: Id,
    max_v: u32,
    max_i: u32,
    njobs: usize,
    keep_desc: bool,
    /// Words of the gathered buffers, for the input hash.
    words: [u32; 3],
    /// `TARPON_RT_REFIT_HASH=1`: the hash state buffers (`cur`, `stats`) and the destination's slot.
    pub hash: Option<(Id, Id, u32)>,
}

impl Prepared {
    /// The fence the item's encoders chain on (its own when the title gave none).
    pub fn chain(&self) -> Id {
        self.chain
    }

    /// Whether the build is a refit of an existing structure.
    pub fn is_refit(&self) -> bool {
        self.refit
    }
}

/// The gather of `pr` into an open compute encoder (after the caller's fence wait; the caller updates the fence).
///
/// # Safety
/// `enc` is an open compute encoder of a command buffer `pr`'s buffers outlive; `arena` as in [`encode_build`].
pub unsafe fn encode_gather(enc: Id, p: &Pipelines, arena: Option<&[Id]>, pr: &Prepared) {
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let status_buf = pr.enc.status_buf;
        for (pipeline, out, x) in [
            (p.vertices, pr.vertices, pr.max_v),
            (p.indices, pr.indices, pr.max_i),
        ] {
            send!(enc, c"setBuffer:offset:atIndex:", pr.seg_buf => Id, 0u64 => u64, 0u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", pr.job_buf => Id, 0u64 => u64, 1u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", out => Id, 0u64 => u64, 2u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", status_buf => Id, 0u64 => u64, 3u64 => u64; -> ());
            if let Some(a) = arena {
                use_arena(enc, a);
            }
            dispatch2d(enc, pipeline, u64::from(x.max(1)), pr.njobs as u64);
        }
        send!(enc, c"setBuffer:offset:atIndex:", pr.seg_buf => Id, 0u64 => u64, 0u64 => u64; -> ());
        send!(enc, c"setBuffer:offset:atIndex:", pr.job_buf => Id, 0u64 => u64, 1u64 => u64; -> ());
        send!(enc, c"setBuffer:offset:atIndex:", pr.transforms => Id, 0u64 => u64, 2u64 => u64; -> ());
        send!(enc, c"setBuffer:offset:atIndex:", status_buf => Id, 0u64 => u64, 3u64 => u64; -> ());
        dispatch2d(enc, p.transforms, pr.njobs as u64, 1);
        if let Some((cur, stats, slot)) = pr.hash {
            let q = [pr.words[0], pr.words[1], pr.words[2], slot];
            send!(enc, c"setBuffer:offset:atIndex:", pr.vertices => Id, 0u64 => u64, 0u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", pr.indices => Id, 0u64 => u64, 1u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", pr.transforms => Id, 0u64 => u64, 2u64 => u64; -> ());
            send!(enc, c"setBuffer:offset:atIndex:", cur => Id, 0u64 => u64, 3u64 => u64; -> ());
            send!(enc, c"setBytes:length:atIndex:", q.as_ptr() as *const c_void => *const c_void, 16u64 => u64, 4u64 => u64; -> ());
            dispatch2d(enc, p.hash_acc, u64::from(q[0] + q[1] + q[2]).max(1), 1);
            send!(enc, c"setBuffer:offset:atIndex:", stats => Id, 0u64 => u64, 0u64 => u64; -> ());
            dispatch2d(enc, p.hash_cmp, 1, 1);
        }
    }
}

/// The build or refit of `pr` into an open acceleration structure encoder (after the caller's fence wait; the
/// caller updates the fence). Releases the descriptor kept by [`prepare_build`] (`keep_desc`).
///
/// # Safety
/// `enc` is an open acceleration structure encoder.
pub unsafe fn encode_as(enc: Id, pr: &Prepared) {
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        send!(enc, c"useResource:usage:", pr.vertices => Id, 1u64 => u64; -> ());
        send!(enc, c"useResource:usage:", pr.indices => Id, 1u64 => u64; -> ());
        send!(enc, c"useResource:usage:", pr.transforms => Id, 1u64 => u64; -> ());
        if pr.refit {
            send!(enc, c"refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:",
                pr.structure => Id, pr.desc => Id, pr.structure => Id, pr.scratch => Id, 0u64 => u64; -> ());
        } else {
            send!(enc, c"buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:",
                pr.structure => Id, pr.desc => Id, pr.scratch => Id, 0u64 => u64; -> ());
        }
        if pr.keep_desc {
            send!(pr.desc, c"release"; -> ());
        }
    }
}

/// Encodes into `cmdbuf` (no encoder open; not committed here) the gather
/// of `jobs` and the build of one bottom-level structure from them, each
/// encoder waiting for `fence` first and updating it after (0: a fence of
/// ours orders the two). Nothing waits on the CPU: a job whose addresses do
/// not resolve (or whose vertices are not finite, or whose index leaves its
/// vertices) is made of zero vertices and index 0, which are degenerate
/// triangles no ray hits; its status says so once the command buffer has
/// completed ([`Encoded::statuses`]). Memory the GPU wrote earlier in the
/// same list is read as it is when this runs on the GPU, after `fence`.
///
/// # Safety
/// `device`, `cmdbuf` live, `cmdbuf` with no encoder open; `fence` 0 or a
/// live `MTLFence`; `arena` holds the buffers `segments` points into and
/// they live until the command buffer completes.
#[allow(clippy::too_many_arguments)]
pub unsafe fn encode_build(
    p: &Pipelines,
    device: Id,
    cmdbuf: Id,
    fence: Id,
    segments: &Segments,
    arena: &[Id],
    jobs: &[GatherJob],
    opaque: bool,
    refit_of: Id,
) -> Result<Encoded, RtError> {
    // SAFETY: as the contract above.
    unsafe {
        encode_build_opacity(
            p, device, cmdbuf, fence, segments, arena, jobs, opaque, None, refit_of,
        )
    }
}

/// [`encode_build`] with the opaque flag of each geometry as the title set it (`TARPON_RT_ALPHA`): `per_geometry[k]`
/// is the flag of the k-th job that has triangles (the jobs of `jobs` with none are not geometries of the structure).
/// `None`: every geometry gets `opaque`.
///
/// # Safety
/// As [`encode_build`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn encode_build_opacity(
    p: &Pipelines,
    device: Id,
    cmdbuf: Id,
    fence: Id,
    segments: &Segments,
    arena: &[Id],
    jobs: &[GatherJob],
    opaque: bool,
    per_geometry: Option<&[bool]>,
    refit_of: Id,
) -> Result<Encoded, RtError> {
    // SAFETY: as the contract above.
    unsafe {
        let mut pr = prepare_build(device, fence, segments, jobs, opaque, per_geometry, refit_of, false)?;
        let t3 = std::time::Instant::now();
        let mut clock = crate::rt_split::start();
        let chain = pr.chain;
        // 1. The gather.
        let enc = crate::rt_stage::compute(cmdbuf, "gather");
        fence_wait(enc, chain);
        encode_gather(enc, p, Some(arena), &pr);
        fence_update(enc, chain);
        send!(enc, c"endEncoding"; -> ());
        // 2. The build.
        let enc = crate::rt_stage::accel(cmdbuf, "Metal BLAS build/refit");
        fence_wait(enc, chain);
        encode_as(enc, &pr);
        fence_update(enc, chain);
        send!(enc, c"endEncoding"; -> ());
        crate::rt_split::lap(crate::rt_split::B_ENCODE, &mut clock);
        pr.enc.micros[2] = t3.elapsed().as_micros() as u64;
        Ok(pr.enc)
    }
}

/// Encodes into `cmdbuf` (no encoder open) the conversion of `count`
/// `D3D12_RAYTRACING_INSTANCE_DESC`s at title address `instances_va` and a
/// top-level build over them, as [`encode_build`] does for the bottom level
/// (fence chain, no CPU wait). `map` names the bottom-level structures by
/// the title address they were built for: `(address, resource id)`;
/// `resident` are the structures themselves (Metal must have them
/// resident for the build). The returned [`Encoded`]'s `structure` is the new
/// top level (the caller keeps or releases it), `triangles` the instance count.
///
/// # Safety
/// As [`encode_build`]; `resident` are live acceleration structures.
#[allow(clippy::too_many_arguments)]
pub unsafe fn encode_top(
    p: &Pipelines,
    device: Id,
    cmdbuf: Id,
    fence: Id,
    segments: &Segments,
    arena: &[Id],
    instances_va: u64,
    count: u32,
    map: &[(u64, u64)],
    resident: &[Id],
    slots: &[u64],
    refit_of: Option<Id>,
) -> Result<Encoded, RtError> {
    // SAFETY: as the contract above.
    unsafe {
        encode_top_with(
            p, device, cmdbuf, fence, segments, arena, instances_va, count, map, resident, slots, refit_of,
            &TopReuse::default(),
        )
    }
}

/// The structure and header a destination's top level already has, to be built into again
/// (`TARPON_RT_TLAS_REUSE`). `structure` null: allocate as always.
#[derive(Clone, Copy)]
pub struct TopReuse {
    pub structure: Id,
    /// The bytes allocated for `structure`.
    pub size: u64,
    pub header: Id,
    /// Allocate sizes rounded up to [`TOP_SIZE_CLASS`] (a top level that grows a little still fits).
    pub round: bool,
    /// `TARPON_RT_TOP_KEPT_MAP`: the ready-made instance map buffer (`rt_kmap`), immutable; the build holds its
    /// own reference until the command buffer completes. Null: the map is made from `map` as before.
    pub map_buf: Id,
}

impl Default for TopReuse {
    fn default() -> Self {
        Self { structure: std::ptr::null_mut(), size: 0, header: std::ptr::null_mut(), round: false, map_buf: std::ptr::null_mut() }
    }
}

/// Size class of a pooled top-level structure.
pub const TOP_SIZE_CLASS: u64 = 64 << 10;

/// [`encode_top`] that may build into `reuse`'s structure (when it is at least as large as the build needs) and
/// keep its header, instead of allocating both. A refit of that same structure is done in place. The caller
/// guarantees the order the reuse needs: every encoder that read the structure before is ordered before this
/// build by `fence` (a chain, which is not null), and every reader after waits for the fence this build updates.
///
/// # Safety
/// As [`encode_top`]; `reuse`'s objects are live, and `refit_of` (if any) is `reuse.structure` when that is used.
#[allow(clippy::too_many_arguments)]
pub unsafe fn encode_top_with(
    p: &Pipelines,
    device: Id,
    cmdbuf: Id,
    fence: Id,
    segments: &Segments,
    arena: &[Id],
    instances_va: u64,
    count: u32,
    map: &[(u64, u64)],
    resident: &[Id],
    slots: &[u64],
    refit_of: Option<Id>,
    reuse: &TopReuse,
) -> Result<Encoded, RtError> {
    if count == 0 || count > MAX_INSTANCES {
        return Err(RtError::Unsupported(format!("{count} instances")));
    }
    // SAFETY: Metal calls with their methods' signatures on live objects.
    unsafe {
        let t0 = std::time::Instant::now();
        let mut clock = crate::rt_split::start();
        let seg_buf = pool_shared(device, as_bytes(&segments.words()), false);
        crate::rt_split::lap(crate::rt_split::T_ALLOC, &mut clock);
        let map_buf = if !reuse.map_buf.is_null() {
            // The ready-made map: this build's own reference, released with the other holds.
            send!(reuse.map_buf, c"retain"; -> Id);
            crate::rt_split::lap(crate::rt_split::T_KMAP, &mut clock);
            reuse.map_buf
        } else if clock.is_some() {
            let words = instance_map_words_split(map, &mut clock);
            let b = pool_shared(device, as_bytes(&words), false);
            crate::rt_split::lap(crate::rt_split::T_COPY, &mut clock);
            b
        } else {
            pool_shared(device, as_bytes(&instance_map_words(map)), false)
        };
        #[cfg(test)]
        capture_map(map_buf);
        let params = [instances_va as u32, (instances_va >> 32) as u32, count, 0];
        let par_buf = pool_shared(device, as_bytes(&params), false);
        let descriptors = pool_get(device, u64::from(count) * METAL_INSTANCE_SIZE as u64, 32);
        let own_fence = if fence.is_null() {
            send!(device, c"newFence"; -> Id)
        } else {
            std::ptr::null_mut()
        };
        let chain = if fence.is_null() { own_fence } else { fence };
        let desc = send!(objc_getClass(c"MTLInstanceAccelerationStructureDescriptor".as_ptr()), c"descriptor"; -> Id);
        send!(desc, c"setInstanceDescriptorType:", 3u64 => u64; -> ());
        send!(desc, c"setInstanceDescriptorBuffer:", descriptors => Id; -> ());
        send!(desc, c"setInstanceDescriptorStride:", METAL_INSTANCE_SIZE as u64 => u64; -> ());
        send!(desc, c"setInstanceCount:", u64::from(count) => u64; -> ());
        let t1 = std::time::Instant::now();
        crate::rt_split::lap(crate::rt_split::T_ALLOC, &mut clock);
        let sizes = crate::rt_size::sizes_keyed(device, desc, || {
            crate::rt_size::top_key(count, METAL_INSTANCE_SIZE as u64)
        });
        crate::rt_split::lap(crate::rt_split::T_SIZE, &mut clock);
        let t2 = std::time::Instant::now();
        // The destination's own structure when it is big enough (and `refit_of`, if any, is that one, which is
        // refitted in place): no allocation, and the header stays as it is (it names the same structure).
        let reused = !reuse.structure.is_null()
            && !reuse.header.is_null()
            && sizes.structure != 0
            && reuse.size >= sizes.structure
            && refit_of.is_none_or(|old| old == reuse.structure);
        let alloc_size = if reused {
            reuse.size
        } else if reuse.round && sizes.structure != 0 {
            sizes.structure.div_ceil(TOP_SIZE_CLASS) * TOP_SIZE_CLASS
        } else {
            sizes.structure
        };
        let structure = if reused {
            reuse.structure
        } else if sizes.structure == 0 {
            std::ptr::null_mut()
        } else {
            send!(device, c"newAccelerationStructureWithSize:", alloc_size => u64; -> Id)
        };
        let scratch_size = if refit_of.is_some() {
            sizes.refit_scratch
        } else {
            sizes.build_scratch
        };
        let scratch = pool_get(device, scratch_size.max(16), 32);
        let mut holds = vec![seg_buf, map_buf, par_buf, descriptors, scratch];
        if !own_fence.is_null() {
            holds.push(own_fence);
        }
        // What the shaders reach the structure through: a header holding its resource id.
        let header = if structure.is_null() {
            std::ptr::null_mut()
        } else if reused {
            reuse.header
        } else {
            let words: [u64; 2] = [resource_id(structure), 0];
            shared_buffer(device, as_bytes(&words))
        };
        let slots_buf = if slots.is_empty() {
            std::ptr::null_mut()
        } else {
            pool_shared(device, as_bytes(slots), false)
        };
        let header_va = if header.is_null() {
            0
        } else {
            send!(header, c"gpuAddress"; -> u64)
        };
        if !slots_buf.is_null() {
            holds.push(slots_buf);
        }
        if holds
            .iter()
            .chain([&structure, &header])
            .any(|b| b.is_null())
        {
            pool_release(&holds);
            if !reused {
                release_all(&[structure]);
            }
            return Err(RtError::Failed("top-level buffers not made".into()));
        }
        let t3 = std::time::Instant::now();
        crate::rt_split::lap(crate::rt_split::T_ALLOC, &mut clock);
        let enc = crate::rt_stage::compute(cmdbuf, "TLAS convert");
        fence_wait(enc, chain);
        for (i, b) in [seg_buf, map_buf, par_buf, descriptors]
            .into_iter()
            .enumerate()
        {
            send!(enc, c"setBuffer:offset:atIndex:", b => Id, 0u64 => u64, i as u64 => u64; -> ());
        }
        use_arena(enc, arena);
        dispatch2d(enc, p.instances, u64::from(count), 1);
        fence_update(enc, chain);
        send!(enc, c"endEncoding"; -> ());
        let enc = crate::rt_stage::accel(cmdbuf, "Metal TLAS build/refit");
        fence_wait(enc, chain);
        send!(enc, c"useResource:usage:", descriptors => Id, 1u64 => u64; -> ());
        crate::rt_split::lap(crate::rt_split::T_ENCODE, &mut clock);
        if !resident.is_empty() {
            send!(enc, c"useResources:count:usage:", resident.as_ptr() => *const Id, resident.len() as u64 => u64, 1u64 => u64; -> ());
        }
        crate::rt_split::lap(crate::rt_split::T_USERES, &mut clock);
        if let Some(old) = refit_of {
            send!(enc, c"useResource:usage:", old => Id, 1u64 => u64; -> ());
            if reused {
                // In place: the destination is the source. Every earlier reader is ordered before this encoder
                // by the chain fence, every later one after it (see `TopReuse`).
                send!(enc, c"refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:",
                    old => Id, desc => Id, std::ptr::null_mut::<c_void>() => Id, scratch => Id, 0u64 => u64; -> ());
            } else {
                // Into the new structure: the old one stays intact for the work still reading it.
                send!(enc, c"refitAccelerationStructure:descriptor:destination:scratchBuffer:scratchBufferOffset:",
                    old => Id, desc => Id, structure => Id, scratch => Id, 0u64 => u64; -> ());
            }
        } else {
            send!(enc, c"buildAccelerationStructure:descriptor:scratchBuffer:scratchBufferOffset:",
                structure => Id, desc => Id, scratch => Id, 0u64 => u64; -> ());
        }
        fence_update(enc, chain);
        send!(enc, c"endEncoding"; -> ());
        // The heap entries the shaders read the structure at, written in this command buffer's order.
        if !slots_buf.is_null() {
            let enc = crate::rt_stage::compute(cmdbuf, "TLAS heap entries");
            fence_wait(enc, chain);
            send!(enc, c"setBuffer:offset:atIndex:", slots_buf => Id, 0u64 => u64, 0u64 => u64; -> ());
            send!(enc, c"setBytes:length:atIndex:", (&raw const header_va).cast::<c_void>() => *const c_void, 8u64 => u64, 1u64 => u64; -> ());
            // The buffers the slots lie in (the arena may hold them; a heap is resident in its queue's set).
            use_arena(enc, arena);
            dispatch2d(enc, p.bind, slots.len() as u64, 1);
            fence_update(enc, chain);
            send!(enc, c"endEncoding"; -> ());
        }
        let t4 = std::time::Instant::now();
        crate::rt_split::lap(crate::rt_split::T_ENCODE, &mut clock);
        crate::rt_split::count(crate::rt_split::T_CALLS);
        let us =
            |a: std::time::Instant, b: std::time::Instant| b.duration_since(a).as_micros() as u64;
        Ok(Encoded {
            structure,
            triangles: u64::from(count),
            size: sizes.structure,
            jobs: 0,
            status_buf: std::ptr::null_mut(),
            holds,
            header,
            header_va,
            reused,
            alloc: alloc_size,
            job_info: Vec::new(),
            micros: [us(t0, t1) + us(t1, t2), us(t2, t3), us(t3, t4)],
            owns: false,
            gathered: None,
        })
    }
}
