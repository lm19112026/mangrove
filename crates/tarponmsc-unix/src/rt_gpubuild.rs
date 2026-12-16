//! A GPU builder of the title's BVH (AMD GPURT BVH4, as `tarpon_shader::rtbvh` specifies it on the
//! CPU), in Metal compute kernels compiled at runtime.
//!
//! Two forms of one pipeline:
//! * the **encode form** ([`GpuBuilder::encode_build`], [`GpuBuilder::encode_refit`],
//!   [`GpuBuilder::encode_top`]) only encodes into a caller's command buffer: fixed dispatch counts
//!   from the triangle/instance counts, no CPU readback, no wait. Variable amounts (box nodes, tree
//!   levels) use indirect dispatches written by the GPU, and the box count lives in the sidecar. Inputs
//!   may be written by the GPU earlier in the same command buffer. All scratch comes from a
//!   [`BuilderScratch`] sized up front; the caller keeps scratch, [`Encoded`] and sidecars alive until
//!   the command buffer has completed, and may read the outcome afterwards with [`GpuBuilder::finish`].
//! * the **synchronous form** ([`GpuBuilder::build_batch`], [`GpuBuilder::build_bottom`],
//!   [`GpuBuilder::refit_batch`], ...) used by tests: every stage in budgeted chunks, one command
//!   buffer per chunk ([`LocalBudget`] mirrors `tarpon_metal::gpu_guard::Budgeter`).
//!
//! Many builds are one **batch**: one dispatch per stage over the concatenated triangles, per-build
//! offsets in an item table, a stable sort on (build, Morton code) and one tree frontier for all builds.
//!
//! Stages: bounds, centroid bounds, Morton codes, radix sort (4x8 bit, plus 1-2 passes on the build
//! index for batches), Karras tree (per build, ties by index), bottom-up fit (arrival counters),
//! collapse to 4 children (greedy surface area, BFS queue, up to 72 levels by indirect dispatch),
//! emission through [`Layout`]. Optional layout features, all off by default, are switched on in
//! [`Layout`] by RT once real trees show them: 16-bit boxes ([`Layout::with_box16`]) and triangle pairs
//! ([`Layout::with_pairs`]); instance leaves are [`Layout::for_instances`].
//!
//! Every store is checked in the kernel against the destination size of its build; the host also
//! refuses a destination below [`bound`] before encoding anything.

use std::ffi::c_void;
use std::time::{Duration, Instant};

use tarpon_shader::rtbvh::{self, Format};

use crate::objc::Id;
use crate::rt::{Pending, RtError, Size3, as_bytes, nsstring, release_all, shared_buffer};
use crate::rt_gather::{Gathered, Segments};

/// Most triangles one build takes.
pub const MAX_TRIANGLES: u32 = 1 << 23;
const BLOCK: u32 = 2048;
const RADIX_PASSES: u32 = 4;
/// Binary depth bound of the tree (32 key bits + 32 index bits), plus slack.
pub const MAX_LEVELS: u32 = 72;

/// `TARPON_RT_COLLAPSE_TAIL=1` (off by default): the collapse runs only the first levels as a dispatch pair each
/// and the rest in one threadgroup that stops at the first empty level, instead of 72 pairs of dispatches of which
/// most are empty (a build is ~340 us of launch overhead). The levels are the same work in the same order.
fn collapse_tail() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_TAIL.with(std::cell::Cell::get) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_RT_COLLAPSE_TAIL").is_ok_and(|v| v.trim() == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's override of [`collapse_tail`] and of the head's level count (`TEST_HEAD`).
    pub(crate) static TEST_TAIL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    pub(crate) static TEST_HEAD: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Levels of the collapse encoded one by one for a build over `t` leaves (all of them with the tail off).
fn collapse_head_levels(t: u32) -> u32 {
    if !collapse_tail() {
        return MAX_LEVELS;
    }
    #[cfg(test)]
    if let Some(h) = TEST_HEAD.with(std::cell::Cell::get) {
        return h.min(MAX_LEVELS);
    }
    (12 + t.max(2).next_power_of_two().trailing_zeros()).min(MAX_LEVELS)
}
const FLAT_WORDS: usize = 12;
const ITEM: usize = 16;
const LAY_WORDS: usize = 2;
/// Order word flags (sidecar): bit 31 = a node slot left empty (second triangle of a pair), bit 28 =
/// first triangle of a pair (bits 24-25 rotation of the first, 26-27 the second's rotation).
pub const ORDER_DEAD: u32 = 1 << 31;
pub const ORDER_PAIR: u32 = 1 << 28;
pub const ORDER_INDEX_MASK: u32 = (1 << 24) - 1;

/// What the emission kernels write. The byte layout itself is the title's (`tarpon_shader::rtbvh`
/// documents every field: the 64-byte header with the root pointer at +48, leaves first, box nodes after
/// them with the root last, triangle nodes holding one or two triangles, instance nodes as `LoadInstances`
/// writes them); these are the choices the title's builder also makes per build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Layout {
    /// Write box16 nodes where the structure's bounds fit f16 range (else box32).
    pub box16: bool,
    /// Join adjacent triangles of one geometry that share an edge into one node.
    pub pairs: bool,
    /// The leaves are instance nodes (a top level).
    pub instances: bool,
}

impl Layout {
    pub fn from_format(format: Format) -> Result<Layout, RtError> {
        Ok(Layout {
            box16: format.box16,
            pairs: format.pairs,
            instances: false,
        })
    }

    pub fn with_box16(mut self) -> Result<Layout, RtError> {
        self.box16 = true;
        Ok(self)
    }

    pub fn with_pairs(mut self) -> Result<Layout, RtError> {
        self.pairs = true;
        Ok(self)
    }

    /// Instance leaves (128-byte nodes of type 6). Pairs do not apply.
    pub fn for_instances(mut self) -> Result<Layout, RtError> {
        self.instances = true;
        self.pairs = false;
        Ok(self)
    }

    /// Bytes of a leaf node.
    pub fn leaf_bytes(&self) -> u32 {
        if self.instances {
            rtbvh::INSTANCE as u32
        } else {
            rtbvh::NODE as u32
        }
    }

    fn words(&self) -> [u32; LAY_WORDS] {
        [
            u32::from(self.box16) | u32::from(self.pairs) << 1 | u32::from(self.instances) << 2,
            self.leaf_bytes(),
        ]
    }
}

/// The most bytes a build of `n` leaves writes: the header, the leaves, the alignment pad and at most
/// `n - 1` box32 nodes (the wide tree has no node with fewer than two children).
pub fn bound(layout: &Layout, n: u32) -> u64 {
    rtbvh::size_bound(Format::default(), n as usize, layout.leaf_bytes() as usize) as u64
}

/// Where a structure is written: a Metal buffer, a byte offset into it, and the size the title's
/// prebuild answer allows.
#[derive(Debug, Clone, Copy)]
pub struct Dest {
    pub buffer: Id,
    pub offset: u64,
    pub size: u64,
}

/// Triangles in the builder's own flat form: 12 words each (v0 v1 v2 as f32, geometry index,
/// primitive index, one unused word). A GPU kernel may write them (e.g. the gather) before the build.
pub struct Flat {
    pub buffer: Id,
    pub count: u32,
    owned: bool,
}

impl Drop for Flat {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: made here; every use of it waits for the GPU.
            unsafe { release_all(&[self.buffer]) }
        }
    }
}

impl Flat {
    /// From CPU triangles.
    ///
    /// # Safety
    /// `device` is a live Metal device.
    pub unsafe fn from_triangles(device: Id, tris: &[rtbvh::Triangle]) -> Result<Flat, RtError> {
        let mut w = Vec::with_capacity(tris.len() * FLAT_WORDS);
        for t in tris {
            for v in &t.v {
                w.extend(v.iter().map(|x| x.to_bits()));
            }
            w.extend_from_slice(&[t.geometry, t.primitive, 0]);
        }
        // SAFETY: a shared buffer from plain words.
        let buffer = unsafe { shared_buffer(device, as_bytes(&w)) };
        if buffer.is_null() {
            return Err(RtError::Failed("triangle buffer not made".into()));
        }
        Ok(Flat {
            buffer,
            count: tris.len() as u32,
            owned: true,
        })
    }

    /// A view of a buffer the caller owns (and fills, perhaps on the GPU): `count` flat triangles.
    pub fn wrap(buffer: Id, count: u32) -> Flat {
        Flat {
            buffer,
            count,
            owned: false,
        }
    }
}

/// What a finished build says.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BuildInfo {
    pub triangles: u32,
    pub boxes: u32,
    /// Bytes written from the structure's base (header + leaves + boxes).
    pub used_bytes: u64,
    /// Header dword 0.
    pub root: u32,
    /// The box nodes are box16.
    pub box16: bool,
}

/// What a refit needs of its build: per leaf its source triangle and flags, and the box count in the
/// last word. Made by the build (on the GPU), read by the refit (on the GPU).
pub struct Sidecar {
    order: Id,
    pub triangles: u32,
}

impl Drop for Sidecar {
    fn drop(&mut self) {
        // SAFETY: made here; the caller drops it after the GPU is done.
        unsafe { release_all(&[self.order]) }
    }
}

impl Sidecar {
    /// The Metal buffer (`triangles + 1` words), for readbacks.
    pub fn buffer(&self) -> Id {
        self.order
    }
}

/// Chunk sizing, the same arithmetic as `tarpon_metal::gpu_guard::Budgeter` (an exponential average
/// of ms per unit, growth at most doubling, a slower reading counts at once).
#[derive(Debug, Clone)]
pub struct LocalBudget {
    budget_ms: f64,
    ms_per_unit: Option<f64>,
    last: u32,
    min: u32,
    max: u32,
}

impl LocalBudget {
    pub fn new(budget_ms: f64, min: u32, max: u32) -> Self {
        LocalBudget {
            budget_ms,
            ms_per_unit: None,
            last: min.max(1),
            min: min.max(1),
            max: max.max(min.max(1)),
        }
    }
    pub fn next_chunk(&mut self) -> u32 {
        let n = match self.ms_per_unit {
            None => self.min,
            Some(m) if m <= 0.0 => self.last.saturating_mul(2),
            Some(m) => ((self.budget_ms / m) as u64).min(u64::from(self.last) * 2) as u32,
        };
        self.last = n.clamp(self.min, self.max);
        self.last
    }
    pub fn measured(&mut self, units: u32, ms: f64) {
        if units == 0 {
            return;
        }
        let m = ms / f64::from(units);
        self.ms_per_unit = Some(match self.ms_per_unit {
            None => m,
            Some(old) if m > old => m,
            Some(old) => 0.7 * old + 0.3 * m,
        });
    }
}

const MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct P { uint n; uint base; uint a; uint b; };
struct Lay { uint flags; uint leaf; };
#define NONE 0xffffffffu
#define LEAF 0x80000000u
#define PAIRBIT 0x40000000u
#define DEAD 0x80000000u
#define FW 12u
#define ITEM 16u
#define F_BOX16 1u
#define F_PAIRS 2u
#define F_INST 4u
#define MAXLEV 72u
#define ORDER_PAIR_BIT (1u << 28)
#define HDR 64u
#define QUANT_NONE 0x007F7FFFu

inline ulong u64c(uint lo, uint hi) { return ulong(lo) | (ulong(hi) << 32); }
inline uint ld(device atomic_uint* p, uint i) { return atomic_load_explicit(p + i, memory_order_relaxed); }
inline void st(device atomic_uint* p, uint i, uint v) { atomic_store_explicit(p + i, v, memory_order_relaxed); }
inline float ldf(device atomic_uint* p, uint i) { return as_type<float>(ld(p, i)); }
inline void stf(device atomic_uint* p, uint i, float v) { st(p, i, as_type<uint>(v)); }
inline void fence() { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
inline uint f2o(float f) { uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
inline float o2f(uint u) { u = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u; return as_type<float>(u); }
inline bool pairs_on(constant Lay& L) { return (L.flags & F_PAIRS) != 0; }
inline bool inst_on(constant Lay& L) { return (L.flags & F_INST) != 0; }

// The last item whose `word` is <= g (items are ordered by that word).
inline uint item_of(device const uint* items, uint nb, uint g, uint word) {
    uint lo = 0, hi = nb;
    while (hi - lo > 1) { uint mid = (lo + hi) / 2; if (items[mid * ITEM + word] <= g) lo = mid; else hi = mid; }
    return lo;
}
inline ulong dsize(device const uint* it) { return u64c(it[4], it[5]); }
inline bool inside(device const uint* it, ulong off, ulong len) { return off + len <= dsize(it); }
inline device atomic_uint* dwords(device const uint* it) { return (device atomic_uint*)u64c(it[2], it[3]); }
// Item words: 10 boxes, 11 box prefix, 12 internal base, 13 node base, 14 box16 in use, 15 first box node.
inline uint bsize(device const uint* it) { return it[14] != 0 ? 64u : 128u; }
inline uint leaf_ptr(constant Lay& L, uint k, uint ty) { return uint((ulong(HDR) + ulong(k) * L.leaf) >> 3) | ty; }
inline uint box_ptr(device const uint* it, uint phys) {
    return uint((ulong(it[15]) + ulong(phys) * bsize(it)) >> 3) | (it[14] != 0 ? 4u : 5u);
}

// ---- 16-bit boxes: min rounded down, max rounded up (the title's own rounding is the same on the f16 grid)
inline uint h_dn(float x) {
    half h = half(x);
    if (float(h) > x) { ushort b = as_type<ushort>(h); b = (b & 0x8000u) ? ushort(b + 1) : ushort(b - 1); h = as_type<half>(b); }
    return uint(as_type<ushort>(h));
}
inline uint h_up(float x) {
    half h = half(x);
    if (float(h) < x) { ushort b = as_type<ushort>(h); b = (b & 0x8000u) ? ushort(b - 1) : ushort(b + 1); h = as_type<half>(b); }
    return uint(as_type<ushort>(h));
}
inline float h2f(uint v) { return float(as_type<half>(ushort(v & 0xffffu))); }
// A slot box as words (6 floats or 3 packed halves) at word index `at` of `d`.
inline void put_box(bool b16, device atomic_uint* d, uint at, float3 lo, float3 hi) {
    if (b16) {
        st(d, at, h_dn(lo.x) | (h_dn(lo.y) << 16));
        st(d, at + 1, h_dn(lo.z) | (h_up(hi.x) << 16));
        st(d, at + 2, h_up(hi.y) | (h_up(hi.z) << 16));
    } else {
        stf(d, at, lo.x); stf(d, at + 1, lo.y); stf(d, at + 2, lo.z);
        stf(d, at + 3, hi.x); stf(d, at + 4, hi.y); stf(d, at + 5, hi.z);
    }
}
inline void put_empty(bool b16, device atomic_uint* d, uint at) {
    if (b16) { st(d, at, 0x7c007c00u); st(d, at + 1, 0xfc007c00u); st(d, at + 2, 0xfc00fc00u); }
    else {
        for (uint k = 0; k < 3; k++) { st(d, at + k, 0x7f7fffffu); st(d, at + 3 + k, 0xff7fffffu); }
    }
}
inline void get_box(bool b16, device atomic_uint* d, uint at, thread float3& lo, thread float3& hi) {
    if (b16) {
        uint a = ld(d, at), b = ld(d, at + 1), c = ld(d, at + 2);
        lo = float3(h2f(a), h2f(a >> 16), h2f(b)); hi = float3(h2f(b >> 16), h2f(c), h2f(c >> 16));
    } else {
        lo = float3(ldf(d, at), ldf(d, at + 1), ldf(d, at + 2)); hi = float3(ldf(d, at + 3), ldf(d, at + 4), ldf(d, at + 5));
    }
}

// ---------------------------------------------------------------- 0. init (GPU-side, so an encode needs no CPU writes)
// ctrl: [0] queue tail, [1] level start, [2] level end, [3] error, [4] total boxes
kernel void k_init(constant P& p [[buffer(0)]], device atomic_uint* ctrl [[buffer(2)]], device atomic_uint* cb [[buffer(3)]],
    device uint* itail [[buffer(4)]], device uint* ierr [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    if (p.a == 1) {  // a refit clears only its own status and its bounds accumulator
        ierr[gid] = 0;
        for (uint a = 0; a < 3; a++) { st(cb, gid * 6 + a, 0xffffffffu); st(cb, gid * 6 + 3 + a, 0u); }
        return;
    }
    for (uint a = 0; a < 3; a++) { st(cb, gid * 6 + a, 0xffffffffu); st(cb, gid * 6 + 3 + a, 0u); }
    itail[gid] = 0; ierr[gid] = 0;
    if (gid == 0) for (uint k = 0; k < 8; k++) st(ctrl, k, 0u);
}

// ---------------------------------------------------------------- flatten (gathered buffers -> flat triangles)
// jobs: 8 words per good job: vbase, ibase, tris, indexed, geometry word, out_first, vcount, pad
kernel void k_flatten(constant P& p [[buffer(0)]], device const uint* jobs [[buffer(2)]],
    device const packed_float3* verts [[buffer(3)]], device const uint* idx [[buffer(4)]],
    device uint* flat [[buffer(5)]], device const float* xf [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    uint t = p.base + gid;
    if (t >= p.n) return;
    uint lo = 0, hi = p.a;
    while (hi - lo > 1) { uint mid = (lo + hi) / 2; if (jobs[mid * 8 + 5] <= t) lo = mid; else hi = mid; }
    device const uint* j = jobs + lo * 8;
    uint prim = t - j[5];
    uint i0, i1, i2;
    if (j[3] != 0) { i0 = idx[j[1] + prim * 3]; i1 = idx[j[1] + prim * 3 + 1]; i2 = idx[j[1] + prim * 3 + 2]; }
    else { i0 = prim * 3; i1 = i0 + 1; i2 = i0 + 2; }
    device uint* o = flat + t * FW;
    if (i0 >= j[6] || i1 >= j[6] || i2 >= j[6]) { for (uint k = 0; k < 9; k++) o[k] = 0x7fc00000u; }  // NaN: not a triangle
    else {
        float3 v0 = verts[j[0] + i0], v1 = verts[j[0] + i1], v2 = verts[j[0] + i2];
        // The geometry's transform (D3D12 builds bake it into the vertices): the gather made it column-major, 4 columns of 3.
        if (j[7] != 0) {
            device const float* m = xf + lo * 12;
            float3 w[3] = {v0, v1, v2};
            for (uint c = 0; c < 3; c++) {
                float3 q = w[c];
                w[c] = float3(m[0] * q.x + m[3] * q.y + m[6] * q.z + m[9],
                              m[1] * q.x + m[4] * q.y + m[7] * q.z + m[10],
                              m[2] * q.x + m[5] * q.y + m[8] * q.z + m[11]);
            }
            v0 = w[0]; v1 = w[1]; v2 = w[2];
        }
        o[0] = as_type<uint>(v0.x); o[1] = as_type<uint>(v0.y); o[2] = as_type<uint>(v0.z);
        o[3] = as_type<uint>(v1.x); o[4] = as_type<uint>(v1.y); o[5] = as_type<uint>(v1.z);
        o[6] = as_type<uint>(v2.x); o[7] = as_type<uint>(v2.y); o[8] = as_type<uint>(v2.z);
    }
    o[9] = j[4]; o[10] = prim; o[11] = 0;
}

// ---------------------------------------------------------------- 1. concatenation, boxes, centroid bounds
kernel void k_concat(constant P& p [[buffer(0)]], device const uint* items [[buffer(2)]], device uint* flat [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint g = p.base + gid;
    if (g >= p.n) return;
    uint it = item_of(items, p.b, g, 0);
    device const uint* src = (device const uint*)u64c(items[it * ITEM + 6], items[it * ITEM + 7]);
    uint k = g - items[it * ITEM];
    for (uint w = 0; w < FW; w++) flat[g * FW + w] = src[k * FW + w];
}
// A triangle that is not finite is not a triangle: no box (empty), its leaf is a type 7 pointer.
kernel void k_bounds(constant P& p [[buffer(0)]], device uint* flat [[buffer(2)]],
    device float* pbox [[buffer(3)]], device uint* pvalid [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    uint i = p.base + gid;
    if (i >= p.n) return;
    device uint* t = flat + i * FW;
    float v[9]; bool fin = true;
    for (uint k = 0; k < 9; k++) { v[k] = as_type<float>(t[k]); fin = fin && isfinite(v[k]); }
    pvalid[i] = fin ? 1u : 0u;
    if (fin) {
        for (uint a = 0; a < 3; a++) {
            pbox[i * 6 + a] = min(v[a], min(v[3 + a], v[6 + a]));
            pbox[i * 6 + 3 + a] = max(v[a], max(v[3 + a], v[6 + a]));
        }
    } else {
        for (uint k = 0; k < 9; k++) t[k] = 0;
        for (uint a = 0; a < 3; a++) { pbox[i * 6 + a] = FLT_MAX; pbox[i * 6 + 3 + a] = -FLT_MAX; }
    }
}
kernel void k_cbounds(constant P& p [[buffer(0)]], device const uint* items [[buffer(2)]], device const float* pbox [[buffer(3)]],
    device const uint* pvalid [[buffer(4)]], device atomic_uint* cb [[buffer(5)]],
    uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = p.base + gid;
    bool in = g < p.n;
    uint it = in ? item_of(items, p.b, g, 0) : 0xffffffffu;
    bool valid = in && pvalid[g] != 0;
    uint mn[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu}, mx[3] = {0u, 0u, 0u};
    if (valid) for (uint a = 0; a < 3; a++) { uint o = f2o(0.5f * (pbox[g * 6 + a] + pbox[g * 6 + 3 + a])); mn[a] = o; mx[a] = o; }
    uint first = simd_broadcast_first(it);
    bool same = simd_all(it == first);
    if (same) {
        for (uint a = 0; a < 3; a++) {
            uint rmn = simd_min(mn[a]), rmx = simd_max(mx[a]);
            if (lane == 0 && first != 0xffffffffu) {
                atomic_fetch_min_explicit(cb + first * 6 + a, rmn, memory_order_relaxed);
                atomic_fetch_max_explicit(cb + first * 6 + 3 + a, rmx, memory_order_relaxed);
            }
        }
    } else if (valid) {
        for (uint a = 0; a < 3; a++) {
            atomic_fetch_min_explicit(cb + it * 6 + a, mn[a], memory_order_relaxed);
            atomic_fetch_max_explicit(cb + it * 6 + 3 + a, mx[a], memory_order_relaxed);
        }
    }
}

// ---------------------------------------------------------------- 2. Morton codes
inline uint expand10(uint v) {
    v = (v * 0x00010001u) & 0xFF0000FFu; v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u; v = (v * 0x00000005u) & 0x49249249u; return v;
}
kernel void k_morton(constant P& p [[buffer(0)]], device const uint* items [[buffer(2)]], device const float* pbox [[buffer(3)]],
    device const uint* cbw [[buffer(4)]], device uint* keys [[buffer(5)]], device uint* vals [[buffer(6)]],
    device uint* mort [[buffer(7)]], device const uint* pvalid [[buffer(8)]], uint gid [[thread_position_in_grid]]) {
    uint i = p.base + gid;
    if (i >= p.n) return;
    uint it = item_of(items, p.b, i, 0);
    device const uint* cb = cbw + it * 6;
    uint code = 0;
    if (cb[0] != 0xffffffffu && pvalid[i] != 0) {
        uint q[3];
        for (uint a = 0; a < 3; a++) {
            float lo = o2f(cb[a]), hi = o2f(cb[3 + a]);
            float c = 0.5f * (pbox[i * 6 + a] + pbox[i * 6 + 3 + a]);
            float e = hi - lo;
            float x = e > 0.0f ? (c - lo) / e : 0.0f;
            q[a] = min(uint(clamp(x, 0.0f, 1.0f) * 1024.0f), 1023u);
        }
        code = (expand10(q[0]) << 2) | (expand10(q[1]) << 1) | expand10(q[2]);
    }
    keys[i] = code; vals[i] = i; mort[i] = code;
}
kernel void k_rekey(constant P& p [[buffer(0)]], device const uint* items [[buffer(2)]], device const uint* vals [[buffer(3)]],
    device uint* keys [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    uint i = p.base + gid;
    if (i >= p.n) return;
    keys[i] = item_of(items, p.b, vals[i], 0);
}
kernel void k_remort(constant P& p [[buffer(0)]], device const uint* vals [[buffer(2)]], device const uint* mort [[buffer(3)]],
    device uint* keys [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    uint i = p.base + gid;
    if (i >= p.n) return;
    keys[i] = mort[vals[i]];
}

// ---------------------------------------------------------------- 3. radix sort (8 bits a pass, stable)
kernel void k_rs_count(constant P& p [[buffer(0)]], device const uint* keys [[buffer(2)]],
    device uint* hist [[buffer(3)]], uint tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
    threadgroup atomic_uint h[256];
    atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint block = p.base + tg;
    for (uint e = 0; e < 8; e++) {
        uint i = block * 2048u + e * 256u + lid;
        if (i < p.n) atomic_fetch_add_explicit(&h[(keys[i] >> p.a) & 255u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    hist[block * 256u + lid] = atomic_load_explicit(&h[lid], memory_order_relaxed);
}
kernel void k_rs_scan(constant P& p [[buffer(0)]], device uint* hist [[buffer(2)]],
    uint d [[thread_position_in_threadgroup]]) {
    threadgroup uint tot[256]; threadgroup uint base[256];
    uint total = 0;
    for (uint b = 0; b < p.n; b++) total += hist[b * 256u + d];
    tot[d] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) { uint acc = 0; for (uint k = 0; k < 256; k++) { base[k] = acc; acc += tot[k]; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint run = base[d];
    for (uint b = 0; b < p.n; b++) { uint c = hist[b * 256u + d]; hist[b * 256u + d] = run; run += c; }
}
kernel void k_rs_scatter(constant P& p [[buffer(0)]], device const uint* kin [[buffer(2)]],
    device const uint* vin [[buffer(3)]], device uint* kout [[buffer(4)]], device uint* vout [[buffer(5)]],
    device const uint* hist [[buffer(6)]], uint tg [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint run[256];
    threadgroup uint sgcnt[8][256];
    uint block = p.base + tg;
    run[lid] = hist[block * 256u + lid];
    for (uint tile = 0; tile < 8; tile++) {
        uint i = block * 2048u + tile * 256u + lid;
        bool valid = i < p.n;
        uint key = valid ? kin[i] : 0u;
        uint d = valid ? ((key >> p.a) & 255u) : 0u;
        uint eq = uint(ulong(simd_ballot(valid)));
        for (uint b = 0; b < 8; b++) {
            bool bit = ((d >> b) & 1u) != 0u;
            uint m = uint(ulong(simd_ballot(bit)));
            eq &= bit ? m : ~m;
        }
        uint rank = popcount(eq & ((1u << lane) - 1u));
        uint cnt = popcount(eq);
        for (uint s = 0; s < 8; s++) sgcnt[s][lid] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid && rank == 0) sgcnt[sg][d] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint acc = 0;
        for (uint s = 0; s < 8; s++) { uint c = sgcnt[s][lid]; sgcnt[s][lid] = acc; acc += c; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid) { uint pos = run[d] + sgcnt[sg][d] + rank; kout[pos] = key; vout[pos] = vin[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        run[lid] += acc;
    }
}

// ---------------------------------------------------------------- 4. tree (per item; node ids are local to the item)
kernel void k_leafbox(constant P& p [[buffer(0)]], device const uint* items [[buffer(2)]], device const uint* order [[buffer(3)]],
    device const float* pbox [[buffer(4)]], device atomic_uint* bb [[buffer(5)]], device atomic_uint* flag [[buffer(6)]],
    device uint* parent [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
    uint g = p.base + gid;
    if (g >= p.n) return;
    uint it = item_of(items, p.b, g, 0);
    device const uint* I = items + it * ITEM;
    uint n = I[1];
    if (n < 2) return;
    uint k = g - I[0], ni = n - 1, nb = I[13];
    for (uint a = 0; a < 6; a++) stf(bb, (nb + ni + k) * 6 + a, pbox[order[g] * 6 + a]);
    if (k < ni) st(flag, I[12] + k, 0);
    if (k == 0) parent[nb] = NONE;
}
inline int delta(device const uint* keys, int n, int i, int j) {
    if (j < 0 || j >= n) return -1;
    uint a = keys[i], b = keys[j];
    return a == b ? 32 + int(clz(uint(i) ^ uint(j))) : int(clz(a ^ b));
}
kernel void k_tree(constant P& p [[buffer(0)]], device const uint* items [[buffer(2)]], device const uint* keys0 [[buffer(3)]],
    device uint* child [[buffer(4)]], device uint* parent [[buffer(5)]], uint gid [[thread_position_in_grid]]) {
    uint gg = p.base + gid;
    if (gg >= p.n) return;
    uint it = item_of(items, p.b, gg, 0);
    device const uint* I = items + it * ITEM;
    int n = int(I[1]);
    if (n < 2) return;
    int i = int(gg - I[0]);
    if (i >= n - 1) return;
    device const uint* keys = keys0 + I[0];
    int d = delta(keys, n, i, i + 1) - delta(keys, n, i, i - 1) > 0 ? 1 : -1;
    int dmin = delta(keys, n, i, i - d);
    int lmax = 2;
    while (delta(keys, n, i, i + lmax * d) > dmin) lmax *= 2;
    int l = 0;
    for (int t = lmax / 2; t >= 1; t /= 2) if (delta(keys, n, i, i + (l + t) * d) > dmin) l += t;
    int j = i + l * d;
    int dn = delta(keys, n, i, j);
    int s = 0, t = l;
    do { t = (t + 1) / 2; if (delta(keys, n, i, i + (s + t) * d) > dn) s += t; } while (t > 1);
    int g = i + s * d + min(d, 0);
    uint ni = uint(n - 1);
    uint lc = (min(i, j) == g) ? (ni + uint(g)) : uint(g);
    uint rc = (max(i, j) == g + 1) ? (ni + uint(g + 1)) : uint(g + 1);
    child[2 * (I[12] + uint(i))] = lc; child[2 * (I[12] + uint(i)) + 1] = rc;
    parent[I[13] + lc] = uint(i); parent[I[13] + rc] = uint(i);
}
kernel void k_fit(constant P& p [[buffer(0)]], device const uint* items [[buffer(2)]], device atomic_uint* bb [[buffer(3)]],
    device const uint* child [[buffer(4)]], device const uint* parent [[buffer(5)]], device atomic_uint* flag [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    uint g = p.base + gid;
    if (g >= p.n) return;
    uint it = item_of(items, p.b, g, 0);
    device const uint* I = items + it * ITEM;
    uint n = I[1];
    if (n < 2) return;
    uint ni = n - 1, nb = I[13], ib = I[12];
    uint node = ni + (g - I[0]);
    for (uint guard = 0; guard < 128; guard++) {
        uint pr = parent[nb + node];
        if (pr == NONE) return;
        fence();
        uint old = atomic_fetch_add_explicit(flag + ib + pr, 1u, memory_order_relaxed);
        if (old == 0) return;
        fence();
        uint l = nb + child[2 * (ib + pr)], r = nb + child[2 * (ib + pr) + 1];
        for (uint a = 0; a < 3; a++) {
            stf(bb, (nb + pr) * 6 + a, min(ldf(bb, l * 6 + a), ldf(bb, r * 6 + a)));
            stf(bb, (nb + pr) * 6 + 3 + a, max(ldf(bb, l * 6 + 3 + a), ldf(bb, r * 6 + 3 + a)));
        }
        node = pr;
    }
}

// ---------------------------------------------------------------- triangle pairs
// A pair node holds V0..V3: (V0, V1, V2) is a rotation `ra` of the first triangle A, and the second B
// is the type-1 triple (V1, V3, V2) rotated by `rb`, V3 = B[(rb + 1) % 3]; B runs the shared edge the other way.
inline bool arrange(device const uint* A, device const uint* B, thread uint& ra_out, thread uint& rb_out) {
    if (A[9] != B[9]) return false;
    for (uint ra = 0; ra < 3; ra++) for (uint rb = 0; rb < 3; rb++) {
        bool ok = true;
        for (uint c = 0; c < 3; c++)
            if (A[((ra + 1) % 3) * 3 + c] != B[rb * 3 + c] || A[((ra + 2) % 3) * 3 + c] != B[((rb + 2) % 3) * 3 + c]) { ok = false; break; }
        if (ok) { ra_out = ra; rb_out = rb; return true; }
    }
    return false;
}
// Binary node b (local id) of an item is a pair: both children valid leaves and mergeable.
inline bool pair_ok(constant Lay& L, device const uint* I, uint b, device const uint* child, device const uint* flat,
    device const uint* vals, device const uint* pvalid, thread uint& ra, thread uint& rb, thread uint& k0) {
    if (!pairs_on(L)) return false;
    uint ni = I[1] - 1;
    if (b >= ni) return false;
    uint c0 = child[2 * (I[12] + b)], c1 = child[2 * (I[12] + b) + 1];
    if (c0 < ni || c1 < ni) return false;
    k0 = c0 - ni;
    uint ta = vals[I[0] + k0], tb = vals[I[0] + (c1 - ni)];
    if (pvalid[ta] == 0 || pvalid[tb] == 0) return false;
    return arrange(flat + ta * FW, flat + tb * FW, ra, rb);
}

// ---------------------------------------------------------------- 5. collapse to four children
inline float area(device atomic_uint* bb, uint node) {
    float dx = ldf(bb, node * 6 + 3) - ldf(bb, node * 6);
    float dy = ldf(bb, node * 6 + 4) - ldf(bb, node * 6 + 1);
    float dz = ldf(bb, node * 6 + 5) - ldf(bb, node * 6 + 2);
    float a = dx * dy + dy * dz + dz * dx;
    return isfinite(a) && a > 0.0f ? a : 0.0f;  // an empty box has no area
}
kernel void k_collapse_init(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device atomic_uint* ctrl [[buffer(3)]], device uint* gq [[buffer(4)]], device uint* itail [[buffer(5)]],
    device const uint* child [[buffer(6)]], device const uint* flat [[buffer(7)]], device const uint* vals [[buffer(8)]],
    device const uint* pvalid [[buffer(9)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    device const uint* I = items + gid * ITEM;
    if (I[1] < 2) { itail[gid] = 0; return; }
    uint ra, rb, k0;
    if (pair_ok(L, I, 0, child, flat, vals, pvalid, ra, rb, k0)) { itail[gid] = 0; return; }
    itail[gid] = 1;
    uint q = atomic_fetch_add_explicit(ctrl, 1u, memory_order_relaxed);
    gq[q * 3] = gid; gq[q * 3 + 1] = 0; gq[q * 3 + 2] = 0;
}
inline void collapse_node(uint q, constant Lay& L, device const uint* items,
    device atomic_uint* ctrl, device uint* gq, device uint* wide,
    device const uint* child, device atomic_uint* bb, device atomic_uint* itail,
    device const uint* flat, device const uint* vals, device atomic_uint* ierr,
    device const uint* pvalid) {
    uint it = gq[q * 3], b = gq[q * 3 + 1], j = gq[q * 3 + 2];
    device const uint* I = items + it * ITEM;
    uint ni = I[1] - 1, ib = I[12], nb = I[13];
    uint ra, rb, k0;
    uint s[4] = {child[2 * (ib + b)], child[2 * (ib + b) + 1], 0, 0};
    uint cnt = 2;
    while (cnt < 4) {
        int best = -1; float ba = -1.0f;
        for (uint k = 0; k < cnt; k++)
            if (s[k] < ni && !pair_ok(L, I, s[k], child, flat, vals, pvalid, ra, rb, k0)) { float a = area(bb, nb + s[k]); if (a > ba) { ba = a; best = int(k); } }
        if (best < 0) break;
        uint x = s[best];
        s[best] = child[2 * (ib + x)]; s[cnt] = child[2 * (ib + x) + 1]; cnt++;
    }
    for (uint k = 0; k < 4; k++) {
        uint ref = NONE, id = NONE;
        if (k < cnt) {
            id = s[k];
            if (id < ni) {
                if (pair_ok(L, I, id, child, flat, vals, pvalid, ra, rb, k0)) ref = LEAF | PAIRBIT | k0;
                else {
                    uint nq = atomic_fetch_add_explicit(itail + it, 1u, memory_order_relaxed);
                    if (nq >= ni) { atomic_fetch_or_explicit(ierr + it, 4u, memory_order_relaxed); id = NONE; }
                    else {
                        uint gp = atomic_fetch_add_explicit(ctrl, 1u, memory_order_relaxed);
                        gq[gp * 3] = it; gq[gp * 3 + 1] = id; gq[gp * 3 + 2] = nq; ref = nq;
                    }
                }
            } else ref = LEAF | (id - ni);
        }
        wide[(ib + j) * 8 + k] = ref; wide[(ib + j) * 8 + 4 + k] = id;
    }
}
kernel void k_collapse(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device atomic_uint* ctrl [[buffer(3)]], device uint* gq [[buffer(4)]], device uint* wide [[buffer(5)]],
    device const uint* child [[buffer(6)]], device atomic_uint* bb [[buffer(7)]], device atomic_uint* itail [[buffer(8)]],
    device const uint* flat [[buffer(9)]], device const uint* vals [[buffer(10)]], device atomic_uint* ierr [[buffer(11)]],
    device const uint* pvalid [[buffer(12)]], uint gid [[thread_position_in_grid]]) {
    uint start = ld(ctrl, 1), end = ld(ctrl, 2);
    uint q = start + gid;
    if (q >= end) return;
    collapse_node(q, L, items, ctrl, gq, wide, child, bb, itail, flat, vals, ierr, pvalid);
}
// The levels from p.a on in ONE threadgroup (TARPON_RT_COLLAPSE_TAIL): what k_collapse and k_advance do level by
// level, with a barrier between the levels, stopping at the first empty level (the levels after an empty one are
// empty too). The frontier left after the last level is the same error.
kernel void k_collapse_tail(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device atomic_uint* ctrl [[buffer(3)]], device uint* gq [[buffer(4)]], device uint* wide [[buffer(5)]],
    device const uint* child [[buffer(6)]], device atomic_uint* bb [[buffer(7)]], device atomic_uint* itail [[buffer(8)]],
    device const uint* flat [[buffer(9)]], device const uint* vals [[buffer(10)]], device atomic_uint* ierr [[buffer(11)]],
    device const uint* pvalid [[buffer(12)]], uint tid [[thread_index_in_threadgroup]], uint size [[threads_per_threadgroup]]) {
    for (uint k = p.a; k < MAXLEV; k++) {
        uint start = ld(ctrl, 1), end = ld(ctrl, 2);
        if (start >= end) break;
        for (uint q = start + tid; q < end; q += size)
            collapse_node(q, L, items, ctrl, gq, wide, child, bb, itail, flat, vals, ierr, pvalid);
        threadgroup_barrier(mem_flags::mem_device);
        if (tid == 0) {
            st(ctrl, 1, ld(ctrl, 2));
            uint e = ld(ctrl, 0);
            st(ctrl, 2, e);
            if (k + 1 == MAXLEV) st(ctrl, 3, e - ld(ctrl, 1));
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}
kernel void k_advance(constant P& p [[buffer(0)]], device atomic_uint* ctrl [[buffer(2)]], device uint* iargs [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    st(ctrl, 1, ld(ctrl, 2));
    uint e = ld(ctrl, 0);
    st(ctrl, 2, e);
    uint cnt = e - ld(ctrl, 1);
    iargs[p.a * 4] = (cnt + 63) / 64; iargs[p.a * 4 + 1] = 1; iargs[p.a * 4 + 2] = 1;
    if (p.a == MAXLEV) st(ctrl, 3, cnt);  // frontier left after the last level: an error
}
// Box counts and the box encoding of each item. p.a = 0 build (from itail, written to the sidecar), 1 refit (from it).
// Sidecar words: [n] boxes, [n + 1] box16 in use. The root is the last box node.
kernel void k_prefix(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device uint* items [[buffer(2)]],
    device const uint* itail [[buffer(3)]], device uint* iargs [[buffer(4)]], device atomic_uint* ctrl [[buffer(5)]],
    device atomic_uint* ierr [[buffer(6)]], device atomic_uint* bb [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    uint acc = 0;
    for (uint i = 0; i < p.n; i++) {
        device uint* I = items + i * ITEM;
        device uint* ord = (device uint*)u64c(I[8], I[9]);
        uint n = I[1], m, use16;
        if (p.a == 0) {
            m = itail[i];
            use16 = 0;
            if ((L.flags & F_BOX16) != 0 && n >= 2 && m > 0) {
                use16 = 1;
                for (uint a = 0; a < 6; a++) { float x = ldf(bb, I[13] * 6 + a); if (!(fabs(x) <= 60000.0f)) use16 = 0; }
            }
            ord[n] = m; ord[n + 1] = use16;
        } else { m = ord[n]; use16 = ord[n + 1]; }
        if (n < 2 || m > n - 1) m = 0;
        I[10] = m; I[11] = acc; I[14] = use16;
        I[15] = (HDR + n * L.leaf + 127u) & ~127u;
        acc += m;
        ulong used = m > 0 ? ulong(I[15]) + ulong(m) * (use16 != 0 ? 64ul : 128ul) : ulong(HDR) + ulong(n) * L.leaf;
        if (used > dsize(I)) atomic_fetch_or_explicit(ierr + i, 8u, memory_order_relaxed);
    }
    st(ctrl, 4, acc);
    uint slot = (MAXLEV + 1) * 4;
    iargs[slot] = (acc + 63) / 64; iargs[slot + 1] = 1; iargs[slot + 2] = 1;
}

// ---------------------------------------------------------------- 6. emission
inline void emit_zero(device uint* w, uint bytes) { for (uint k = 0; k < bytes / 4; k++) w[k] = 0; }
// The id word nibble of a triangle whose vertices 1 and 2 sit at positions (1 - r) mod 3 and (2 - r) mod 3 of the tested triple.
inline uint nib(uint r) { return ((1u + 3u - r) % 3u) | ((((2u + 3u - r) % 3u)) << 2); }
inline uint leaf_type(constant Lay& L, device const uint* pvalid, uint tri) {
    if (inst_on(L)) return 6u;
    return pvalid[tri] != 0 ? 0u : 7u;
}
kernel void k_emit_header(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device const uint* child [[buffer(3)]], device const uint* flat [[buffer(4)]], device const uint* vals [[buffer(5)]],
    device atomic_uint* ierr [[buffer(6)]], device const uint* pvalid [[buffer(7)]], device atomic_uint* bb [[buffer(8)]],
    device const float* pbox [[buffer(9)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    device const uint* I = items + gid * ITEM;
    if (!inside(I, 0, HDR)) { atomic_fetch_or_explicit(ierr + gid, 1u, memory_order_relaxed); return; }
    device uint* w = (device uint*)dwords(I);
    uint n = I[1], m = I[10], ra, rb, k0;
    emit_zero(w, HDR);
    ulong end = m > 0 ? ulong(I[15]) + ulong(m) * bsize(I) : ulong(HDR) + ulong(n) * L.leaf;
    w[0] = inst_on(L) ? 0x00020006u : 0x80020006u;
    w[1] = uint(end / 64) - 1;
    w[3] = n;
    float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    uint root = NONE;
    if (n == 1) {
        uint ta = vals[I[0]];
        for (uint a = 0; a < 3; a++) { lo[a] = pbox[ta * 6 + a]; hi[a] = pbox[ta * 6 + 3 + a]; }
        root = leaf_ptr(L, 0, leaf_type(L, pvalid, ta));
    } else if (n > 1) {
        for (uint a = 0; a < 3; a++) { lo[a] = ldf(bb, I[13] * 6 + a); hi[a] = ldf(bb, I[13] * 6 + 3 + a); }
        root = pair_ok(L, I, 0, child, flat, vals, pvalid, ra, rb, k0) ? leaf_ptr(L, k0, 0u) : box_ptr(I, m - 1);
    }
    for (uint a = 0; a < 3; a++) { w[4 + a] = as_type<uint>(lo[a]); w[7 + a] = as_type<uint>(hi[a]); }
    w[10] = I[15];
    w[12] = root;
    w[13] = HDR;
    w[15] = QUANT_NONE;
}
// Leaves in sorted order. The sidecar order word of leaf k: local source index | flags.
kernel void k_emit_leaves(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device const uint* flat [[buffer(3)]], device const uint* vals [[buffer(4)]], device const uint* child [[buffer(5)]],
    device const uint* parent [[buffer(6)]], device atomic_uint* ierr [[buffer(7)]], device const uint* pvalid [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    uint g = p.base + gid;
    if (g >= p.n) return;
    uint it = item_of(items, p.b, g, 0);
    device const uint* I = items + it * ITEM;
    uint n = I[1], k = g - I[0];
    ulong off = ulong(HDR) + ulong(k) * L.leaf;
    device uint* ord = (device uint*)u64c(I[8], I[9]);
    uint local = vals[g] - I[0];
    uint word = local;
    if (!inside(I, off, L.leaf)) { atomic_fetch_or_explicit(ierr + it, 1u, memory_order_relaxed); return; }
    device uint* w = (device uint*)((device uchar*)dwords(I) + off);
    uint ra, rb, k0;
    device const uint* A = flat + vals[g] * FW;
    emit_zero(w, L.leaf);
    if (n >= 2 && pairs_on(L) && pair_ok(L, I, parent[I[13] + (n - 1) + k], child, flat, vals, pvalid, ra, rb, k0)) {
        if (k == k0) {
            device const uint* B = flat + vals[g + 1] * FW;
            for (uint v = 0; v < 3; v++) for (uint c = 0; c < 3; c++) w[v * 3 + c] = A[((ra + v) % 3) * 3 + c];
            for (uint c = 0; c < 3; c++) w[9 + c] = B[((rb + 1) % 3) * 3 + c];
            w[12] = A[9] | 128u; w[13] = A[10]; w[14] = B[10]; w[15] = nib(ra) | (nib(rb) << 8);
            word = (local & 0xffffffu) | (ra << 24) | (rb << 26) | ORDER_PAIR_BIT;
        } else word = local | DEAD;
    } else if (pvalid[vals[g]] != 0) {
        for (uint k2 = 0; k2 < 9; k2++) w[k2] = A[k2];
        for (uint c = 0; c < 3; c++) w[9 + c] = A[6 + c];
        w[12] = A[9]; w[13] = A[10]; w[14] = 0xffffffffu; w[15] = 9u;
    } else { w[12] = A[9]; w[13] = 0xffffffffu; w[14] = 0xffffffffu; w[15] = 0u; }
    ord[k] = word;
}
// ---- leaf-only form (TARPON_RT_EXACT_LEAVES): the header and one leaf per triangle in triangle order, no box nodes.
// The title's code reads only these at hit decode; nothing traverses the tree. Build and refit are the same writes.
kernel void k_leaf_direct(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device atomic_uint* cb [[buffer(3)]], device atomic_uint* ierr [[buffer(4)]],
    uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = p.base + gid;
    bool in = g < p.n;
    uint it = in ? item_of(items, p.b, g, 0) : 0xffffffffu;
    uint mn[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu}, mx[3] = {0u, 0u, 0u};
    bool valid = false;
    if (in) {
        device const uint* I = items + it * ITEM;
        uint k = g - I[0];
        ulong off = ulong(HDR) + ulong(k) * L.leaf;
        if (!inside(I, off, L.leaf)) {
            atomic_fetch_or_explicit(ierr + it, 1u, memory_order_relaxed);
        } else {
            device const uint* A = (device const uint*)u64c(I[6], I[7]) + k * FW;
            device uint* w = (device uint*)((device uchar*)dwords(I) + off);
            bool fin = true;
            for (uint c = 0; c < 9; c++) fin = fin && isfinite(as_type<float>(A[c]));
            emit_zero(w, L.leaf);
            if (fin) {
                for (uint c = 0; c < 9; c++) w[c] = A[c];
                for (uint c = 0; c < 3; c++) w[9 + c] = A[6 + c];
                w[12] = A[9]; w[13] = A[10]; w[14] = 0xffffffffu; w[15] = 9u;
                valid = true;
                for (uint a = 0; a < 3; a++) {
                    float lo = min(as_type<float>(A[a]), min(as_type<float>(A[3 + a]), as_type<float>(A[6 + a])));
                    float hi = max(as_type<float>(A[a]), max(as_type<float>(A[3 + a]), as_type<float>(A[6 + a])));
                    mn[a] = f2o(lo); mx[a] = f2o(hi);
                }
            } else { w[12] = A[9]; w[13] = 0xffffffffu; w[14] = 0xffffffffu; w[15] = 0u; }
        }
    }
    uint first = simd_broadcast_first(it);
    bool same = simd_all(it == first);
    if (same) {
        for (uint a = 0; a < 3; a++) {
            uint rmn = simd_min(mn[a]), rmx = simd_max(mx[a]);
            if (lane == 0 && first != 0xffffffffu) {
                atomic_fetch_min_explicit(cb + first * 6 + a, rmn, memory_order_relaxed);
                atomic_fetch_max_explicit(cb + first * 6 + 3 + a, rmx, memory_order_relaxed);
            }
        }
    } else if (valid) {
        for (uint a = 0; a < 3; a++) {
            atomic_fetch_min_explicit(cb + it * 6 + a, mn[a], memory_order_relaxed);
            atomic_fetch_max_explicit(cb + it * 6 + 3 + a, mx[a], memory_order_relaxed);
        }
    }
}
kernel void k_leaf_hdr(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device const uint* cb [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    device const uint* I = items + gid * ITEM;
    uint n = I[1];
    ulong end = ulong(HDR) + ulong(n) * L.leaf;
    if (n == 0 || !inside(I, 0, end)) return;
    device atomic_uint* d = dwords(I);
    for (uint k = 0; k < 16; k++) st(d, k, 0u);
    st(d, 0, 0x80020006u);
    st(d, 1, uint(end / 64) - 1);
    st(d, 3, n);
    bool any = cb[gid * 6] != 0xffffffffu;
    for (uint a = 0; a < 3; a++) {
        stf(d, 4 + a, any ? o2f(cb[gid * 6 + a]) : FLT_MAX);
        stf(d, 7 + a, any ? o2f(cb[gid * 6 + 3 + a]) : -FLT_MAX);
    }
    st(d, 10, uint((end + 127ul) & ~127ul));
    st(d, 12, leaf_ptr(L, 0, ld(d, HDR / 4 + 15) != 0 ? 0u : 7u));
    st(d, 13, HDR);
    st(d, 15, QUANT_NONE);
}
// ---- flat top level (TARPON_RT_EXACT_TOP_FLAT): the header and one instance node per instance, in instance order.
// The title's hit decode reads instance k at node 64 + 128 * k and nothing walks the boxes.
kernel void k_inst_flat(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device const uint* rec [[buffer(3)]], device const float* pbox [[buffer(4)]], device const uint* pvalid [[buffer(5)]],
    device atomic_uint* cb [[buffer(6)]], device atomic_uint* ierr [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
    uint g = p.base + gid;
    if (g >= p.n) return;
    uint it = item_of(items, max(p.b, 1u), g, 0);
    device const uint* I = items + it * ITEM;
    uint k = g - I[0];
    ulong off = ulong(HDR) + ulong(k) * L.leaf;
    if (!inside(I, off, L.leaf)) { atomic_fetch_or_explicit(ierr + it, 1u, memory_order_relaxed); return; }
    device uint* w = (device uint*)((device uchar*)dwords(I) + off);
    device const uint* r = rec + g * 32;
    emit_zero(w, L.leaf);
    for (uint c = 0; c < 32; c++) w[c] = r[c];
    device uint* ord = (device uint*)u64c(I[8], I[9]);
    ord[k] = k;
    if (pvalid[g] != 0) {
        for (uint a = 0; a < 3; a++) {
            atomic_fetch_min_explicit(cb + it * 6 + a, f2o(pbox[g * 6 + a]), memory_order_relaxed);
            atomic_fetch_max_explicit(cb + it * 6 + 3 + a, f2o(pbox[g * 6 + 3 + a]), memory_order_relaxed);
        }
    }
}
kernel void k_inst_flat_hdr(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device const uint* cb [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n) return;
    device const uint* I = items + gid * ITEM;
    uint n = I[1];
    ulong end = ulong(HDR) + ulong(n) * L.leaf;
    if (n == 0 || !inside(I, 0, end)) return;
    device atomic_uint* d = dwords(I);
    for (uint k = 0; k < 16; k++) st(d, k, 0u);
    st(d, 0, 0x00020006u);
    st(d, 1, uint(end / 64) - 1);
    st(d, 3, n);
    bool any = cb[gid * 6] != 0xffffffffu;
    for (uint a = 0; a < 3; a++) {
        stf(d, 4 + a, any ? o2f(cb[gid * 6 + a]) : FLT_MAX);
        stf(d, 7 + a, any ? o2f(cb[gid * 6 + 3 + a]) : -FLT_MAX);
    }
    st(d, 10, uint((end + 127ul) & ~127ul));
    st(d, 12, leaf_ptr(L, 0, 6u));
    st(d, 13, HDR);
    st(d, 15, QUANT_NONE);
}
// Instance leaves are prepared whole (32 words: the node image except the parent pointer).
kernel void k_emit_inst(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device const uint* rec [[buffer(3)]], device const uint* vals [[buffer(4)]], device atomic_uint* ierr [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    uint g = p.base + gid;
    if (g >= p.n) return;
    uint it = item_of(items, max(p.b, 1u), g, 0);
    device const uint* I = items + it * ITEM;
    uint k = g - I[0];
    ulong off = ulong(HDR) + ulong(k) * L.leaf;
    if (!inside(I, off, L.leaf)) { atomic_fetch_or_explicit(ierr + it, 1u, memory_order_relaxed); return; }
    device uint* w = (device uint*)((device uchar*)dwords(I) + off);
    device const uint* r = rec + vals[g] * 32;
    emit_zero(w, L.leaf);
    for (uint c = 0; c < 32; c++) w[c] = r[c];
    device uint* ord = (device uint*)u64c(I[8], I[9]);
    ord[k] = vals[g] - I[0];
}
// Box nodes: threads are the total box count (indirect), the item found by the box prefix; the root is the last node.
kernel void k_emit_boxes(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device const uint* wide [[buffer(3)]], device atomic_uint* bb [[buffer(4)]], device atomic_uint* ierr [[buffer(5)]],
    device atomic_uint* ctrl [[buffer(6)]], device const uint* vals [[buffer(7)]], device const uint* pvalid [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= ld(ctrl, 4)) return;
    uint it = item_of(items, p.b, gid, 11);
    device const uint* I = items + it * ITEM;
    uint q = gid - I[11], n = I[1], m = I[10];
    if (q >= m) return;
    bool b16 = I[14] != 0;
    uint phys = m - 1 - q;
    ulong off = ulong(I[15]) + ulong(phys) * bsize(I);
    if (!inside(I, off, bsize(I))) { atomic_fetch_or_explicit(ierr + it, 1u, memory_order_relaxed); return; }
    device atomic_uint* d = dwords(I);
    device uint* w = (device uint*)((device uchar*)d + off);
    device atomic_uint* wa = (device atomic_uint*)w;
    emit_zero(w, bsize(I));
    uint myptr = box_ptr(I, phys);
    for (uint s = 0; s < 4; s++) {
        uint ref = wide[(I[12] + q) * 8 + s];
        uint at = 4 + s * (b16 ? 3u : 6u);
        if (ref == NONE) { st(wa, s, NONE); put_empty(b16, wa, at); continue; }
        uint id = wide[(I[12] + q) * 8 + 4 + s];
        uint ptr;
        if (ref & LEAF) {
            uint k = ref & 0x3fffffffu;
            ptr = leaf_ptr(L, k, (ref & PAIRBIT) != 0 ? 0u : leaf_type(L, pvalid, vals[I[0] + k]));
            if (inst_on(L)) st((device atomic_uint*)((device uchar*)d + ulong(HDR) + ulong(k) * L.leaf), 29, myptr);  // +116: the parent
        } else ptr = box_ptr(I, m - 1 - ref);
        st(wa, s, ptr);
        uint nb = I[13] + id;
        put_box(b16, wa, at, float3(ldf(bb, nb * 6), ldf(bb, nb * 6 + 1), ldf(bb, nb * 6 + 2)),
                float3(ldf(bb, nb * 6 + 3), ldf(bb, nb * 6 + 4), ldf(bb, nb * 6 + 5)));
    }
}
kernel void k_copy(constant P& p [[buffer(0)]], device const uint* src [[buffer(2)]], device uint* dst [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    uint i = p.base + gid;
    if (i < p.n) dst[i] = src[i];
}

// ---------------------------------------------------------------- top level: instance nodes from D3D12 instance descriptions
inline uint rd32(device const uchar* p) { return (uint)p[0] | ((uint)p[1] << 8) | ((uint)p[2] << 16) | ((uint)p[3] << 24); }
inline ulong resolve(constant uint* segs, ulong va, ulong len) {
    uint n = segs[0];
    uint lo = 0, hi = n;
    while (lo < hi) {
        uint mid = (lo + hi) / 2;
        ulong base = u64c(segs[2 + mid * 6], segs[3 + mid * 6]);
        if (base <= va) lo = mid + 1; else hi = mid;
    }
    if (lo == 0) return 0;
    uint k = lo - 1;
    ulong base = u64c(segs[2 + k * 6], segs[3 + k * 6]);
    ulong size = u64c(segs[4 + k * 6], segs[5 + k * 6]);
    ulong addr = u64c(segs[6 + k * 6], segs[7 + k * 6]);
    if (va + len < va || va + len > base + size) return 0;
    return addr + (va - base);
}
// The item of instance g holds the title address of its instance array (src, as lo, hi) at word 6; rec = the node
// image (see rtbvh). A batch of top levels is one set of items: instance g of the batch is local index g - items[it][0].
kernel void k_inst_prep(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], constant uint* segs [[buffer(2)]],
    device const uint* items [[buffer(3)]], device uint* rec [[buffer(4)]], device float* pbox [[buffer(5)]],
    device uint* pvalid [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    uint i = p.base + gid;
    if (i >= p.n) return;
    device const uint* I = items + item_of(items, max(p.b, 1u), i, 0) * ITEM;
    uint local = i - I[0];
    device uint* r = rec + i * 32;
    for (uint k = 0; k < 32; k++) r[k] = 0;
    r[28] = local; r[30] = QUANT_NONE;
    pvalid[i] = 0;
    for (uint a = 0; a < 3; a++) { pbox[i * 6 + a] = FLT_MAX; pbox[i * 6 + 3 + a] = -FLT_MAX; }
    ulong da = resolve(segs, u64c(I[6], I[7]) + ulong(local) * 64, 64);
    if (da == 0) return;
    device const uchar* d = (device const uchar*)da;
    float m[12];
    bool fin = true;
    for (uint k = 0; k < 12; k++) { m[k] = as_type<float>(rd32(d + k * 4)); fin = fin && isfinite(m[k]); r[k] = as_type<uint>(m[k]); }
    uint idmask = rd32(d + 48), hitflags = rd32(d + 52);
    r[12] = idmask & 0xFFFFFFu;  // no bottom level: the mask is cleared
    r[13] = hitflags;
    if (!fin) { for (uint k = 0; k < 12; k++) r[k] = 0; return; }
    // The inverse as LoadInstances computes it: cofactors times 1/det (0 when singular), then -(R^-1 t).
    float c[9] = {m[5] * m[10] - m[9] * m[6], m[9] * m[2] - m[1] * m[10], m[1] * m[6] - m[5] * m[2],
                  m[6] * m[8] - m[4] * m[10], m[0] * m[10] - m[8] * m[2], m[4] * m[2] - m[0] * m[6],
                  m[4] * m[9] - m[5] * m[8], m[8] * m[1] - m[0] * m[9], m[0] * m[5] - m[4] * m[1]};
    float det = fma(c[0], m[0], fma(c[1], m[4], c[2] * m[8]));
    float idet = det == 0.0f ? 0.0f : 1.0f / det;
    float inv[9];
    for (uint k = 0; k < 9; k++) inv[k] = c[k] * idet;
    float t[3] = {m[3], m[7], m[11]};
    for (uint row = 0; row < 3; row++) {
        r[16 + row] = as_type<uint>(-fma(inv[row * 3], t[0], fma(inv[row * 3 + 1], t[1], inv[row * 3 + 2] * t[2])));
        for (uint col = 0; col < 3; col++) r[19 + row * 3 + col] = as_type<uint>(inv[row * 3 + col]);
    }
    uint mask = idmask >> 24;
    if (mask == 0) return;
    ulong blas = u64c(rd32(d + 56), rd32(d + 60));
    if ((blas & 255ul) != 0) return;
    ulong ba = resolve(segs, blas, 64);
    if (ba == 0) return;
    device const uchar* h = (device const uchar*)ba;
    uint root = rd32(h + 48), quant = rd32(h + 60);
    if (int(root) <= 0 || (quant & 0x80000000u) != 0) return;  // empty, or quantised boxes (not supported)
    float lo[3], hi[3];
    for (uint a = 0; a < 3; a++) {
        lo[a] = as_type<float>(rd32(h + 16 + a * 4)); hi[a] = as_type<float>(rd32(h + 28 + a * 4));
        if (!isfinite(lo[a]) || !isfinite(hi[a]) || lo[a] > hi[a]) return;
    }
    float wl[3] = {INFINITY, INFINITY, INFINITY}, wh[3] = {-INFINITY, -INFINITY, -INFINITY};
    for (uint corner = 0; corner < 8; corner++) {
        float q[3] = {(corner & 1) ? hi[0] : lo[0], (corner & 2) ? hi[1] : lo[1], (corner & 4) ? hi[2] : lo[2]};
        for (uint row = 0; row < 3; row++) {
            float v = m[row * 4] * q[0] + m[row * 4 + 1] * q[1] + m[row * 4 + 2] * q[2] + m[row * 4 + 3];
            wl[row] = min(wl[row], v); wh[row] = max(wh[row], v);
        }
    }
    for (uint a = 0; a < 3; a++) if (!isfinite(wl[a]) || !isfinite(wh[a])) return;
    bool ident = det == 1.0f && inv[0] == 1.0f && inv[4] == 1.0f && inv[8] == 1.0f;
    r[12] = idmask;
    r[14] = (root & 0x3fffffffu) | (ident ? 0x80000000u : 0u);
    r[15] = uint(blas >> 8);
    r[30] = quant;
    for (uint a = 0; a < 3; a++) { pbox[i * 6 + a] = wl[a]; pbox[i * 6 + 3 + a] = wh[a]; }
    pvalid[i] = 1;
}

// ---------------------------------------------------------------- refit (topology kept)
kernel void k_refit_clear(constant P& p [[buffer(0)]], device uint* pleaf [[buffer(2)]], device uint* pbox [[buffer(3)]],
    device atomic_uint* arrive [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    uint i = p.base + gid;
    if (i >= p.n) return;
    pleaf[i] = NONE; pbox[i] = NONE; st(arrive, i, 0);
}
// Parents and child counts from the structure's own child pointers (indirect: one thread a box). Box nodes are
// numbered by their place in memory (0 = the first).
kernel void k_refit_prep(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device uint* pleaf [[buffer(3)]], device uint* pbox [[buffer(4)]], device uint* need [[buffer(5)]],
    device atomic_uint* ierr [[buffer(6)]], device atomic_uint* ctrl [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= ld(ctrl, 4)) return;
    uint it = item_of(items, p.b, gid, 11);
    device const uint* I = items + it * ITEM;
    uint j = gid - I[11], n = I[1];
    if (j >= I[10]) return;
    ulong bs = bsize(I);
    ulong off = ulong(I[15]) + ulong(j) * bs;
    if (!inside(I, off, bs)) { atomic_fetch_or_explicit(ierr + it, 1u, memory_order_relaxed); return; }
    device atomic_uint* d = dwords(I);
    uint cnt = 0;
    for (uint s = 0; s < 4; s++) {
        uint c = ld(d, uint(off / 4) + s);
        if (c == NONE) continue;
        cnt++;
        ulong co = ulong(c & ~7u) * 8ul;
        uint ty = c & 7u;
        if ((ty == 0u || ty == 6u || ty == 7u) && co >= HDR && (co - HDR) % L.leaf == 0 && (co - HDR) / L.leaf < n)
            pleaf[I[0] + (co - HDR) / L.leaf] = (I[11] + j) * 4 + s;
        else if ((ty == 4u || ty == 5u) && co >= I[15] && (co - I[15]) % bs == 0 && (co - I[15]) / bs < I[10])
            pbox[I[11] + (co - I[15]) / bs] = (I[11] + j) * 4 + s;
        else atomic_fetch_or_explicit(ierr + it, 2u, memory_order_relaxed);
    }
    need[I[11] + j] = cnt;
}
kernel void k_refit_leaves(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device const uint* pleaf [[buffer(3)]], device const uint* pbox [[buffer(4)]], device atomic_uint* arrive [[buffer(5)]],
    device const uint* need [[buffer(6)]], device atomic_uint* ierr [[buffer(7)]], uint gid [[thread_position_in_grid]]) {
    uint g = p.base + gid;
    if (g >= p.n) return;
    uint it = item_of(items, p.b, g, 0);
    device const uint* I = items + it * ITEM;
    uint n = I[1], k = g - I[0];
    ulong loff = ulong(HDR) + ulong(k) * L.leaf;
    if (!inside(I, loff, L.leaf)) { atomic_fetch_or_explicit(ierr + it, 1u, memory_order_relaxed); return; }
    device const uint* ord = (device const uint*)u64c(I[8], I[9]);
    uint word = ord[k];
    if (word & DEAD) return;
    device const uint* src = (device const uint*)u64c(I[6], I[7]);
    device atomic_uint* d = dwords(I);
    uint wb = uint(loff / 4);
    float3 lo, hi;
    bool pair = (word & ORDER_PAIR_BIT) != 0;
    float vv[12];
    bool fin = true;
    uint ra = (word >> 24) & 3u, rb = (word >> 26) & 3u;
    device const uint* A = src + (word & 0xffffffu) * FW;
    device const uint* Bt = src + (ord[k + 1] & 0xffffffu) * FW;
    for (uint v = 0; v < 4; v++) for (uint c = 0; c < 3; c++) {
        uint x = pair ? (v < 3 ? A[((ra + v) % 3) * 3 + c] : Bt[((rb + 1) % 3) * 3 + c]) : (v < 3 ? A[v * 3 + c] : A[6 + c]);
        vv[v * 3 + c] = as_type<float>(x);
        fin = fin && isfinite(vv[v * 3 + c]);
    }
    if (!fin) for (uint q = 0; q < 12; q++) vv[q] = 0.0f;
    lo = float3(vv[0], vv[1], vv[2]); hi = lo;
    for (uint v = 1; v < 4; v++) { float3 x = float3(vv[v * 3], vv[v * 3 + 1], vv[v * 3 + 2]); lo = min(lo, x); hi = max(hi, x); }
    for (uint q = 0; q < 12; q++) stf(d, wb + q, vv[q]);
    uint pr = pleaf[g];
    if (pr == NONE) return;
    bool b16 = I[14] != 0;
    ulong bs = bsize(I);
    uint gbox = pr >> 2;
    uint j = gbox - I[11];
    if (j >= I[10] || !inside(I, ulong(I[15]) + ulong(j) * bs, bs)) { atomic_fetch_or_explicit(ierr + it, 1u, memory_order_relaxed); return; }
    uint sw = b16 ? 3u : 6u;
    put_box(b16, d, uint((ulong(I[15]) + ulong(j) * bs) / 4) + 4 + (pr & 3) * sw, lo, hi);
    for (uint guard = 0; guard < 128; guard++) {
        fence();
        uint old = atomic_fetch_add_explicit(arrive + gbox, 1u, memory_order_relaxed);
        if (old + 1 < need[gbox]) return;
        fence();
        float3 mn = float3(INFINITY), mx = float3(-INFINITY);
        uint boff = uint((ulong(I[15]) + ulong(gbox - I[11]) * bs) / 4);
        for (uint s = 0; s < 4; s++) {
            if (ld(d, boff + s) == NONE) continue;
            float3 l, h;
            get_box(b16, d, boff + 4 + s * sw, l, h);
            mn = min(mn, l); mx = max(mx, h);
        }
        uint up = pbox[gbox];
        if (up == NONE) return;
        uint uj = (up >> 2) - I[11];
        if (uj >= I[10] || !inside(I, ulong(I[15]) + ulong(uj) * bs, bs)) { atomic_fetch_or_explicit(ierr + it, 1u, memory_order_relaxed); return; }
        put_box(b16, d, uint((ulong(I[15]) + ulong(uj) * bs) / 4) + 4 + (up & 3) * sw, mn, mx);
        gbox = up >> 2;
    }
}
// After the leaves: the header's bounds again, exact (not the rounded box16 slots): a reduction over the leaves.
kernel void k_refit_bounds(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device atomic_uint* cb [[buffer(3)]], uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = p.base + gid;
    bool in = g < p.n && !inst_on(L);
    uint it = in ? item_of(items, p.b, g, 0) : 0xffffffffu;
    uint mn[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu}, mx[3] = {0u, 0u, 0u};
    bool valid = false;
    if (in) {
        device const uint* I = items + it * ITEM;
        uint k = g - I[0];
        device const uint* ord = (device const uint*)u64c(I[8], I[9]);
        if ((ord[k] & DEAD) == 0) {
            device atomic_uint* d = dwords(I);
            uint wb = (HDR + k * L.leaf) / 4;
            if (ld(d, wb + 15) != 0) {  // an id word: a triangle node
                valid = true;
                float3 lo = float3(ldf(d, wb), ldf(d, wb + 1), ldf(d, wb + 2)), hi = lo;
                for (uint v = 1; v < 4; v++) {
                    float3 x = float3(ldf(d, wb + v * 3), ldf(d, wb + v * 3 + 1), ldf(d, wb + v * 3 + 2));
                    lo = min(lo, x); hi = max(hi, x);
                }
                for (uint a = 0; a < 3; a++) { mn[a] = f2o(lo[a]); mx[a] = f2o(hi[a]); }
            }
        }
    }
    uint first = simd_broadcast_first(it);
    bool same = simd_all(it == first);
    if (same) {
        for (uint a = 0; a < 3; a++) {
            uint rmn = simd_min(mn[a]), rmx = simd_max(mx[a]);
            if (lane == 0 && first != 0xffffffffu) {
                atomic_fetch_min_explicit(cb + first * 6 + a, rmn, memory_order_relaxed);
                atomic_fetch_max_explicit(cb + first * 6 + 3 + a, rmx, memory_order_relaxed);
            }
        }
    } else if (valid) {
        for (uint a = 0; a < 3; a++) {
            atomic_fetch_min_explicit(cb + it * 6 + a, mn[a], memory_order_relaxed);
            atomic_fetch_max_explicit(cb + it * 6 + 3 + a, mx[a], memory_order_relaxed);
        }
    }
}
kernel void k_refit_hdr(constant P& p [[buffer(0)]], constant Lay& L [[buffer(1)]], device const uint* items [[buffer(2)]],
    device const uint* cb [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= p.n || inst_on(L)) return;
    device const uint* I = items + gid * ITEM;
    if (I[1] == 0) return;
    device atomic_uint* d = dwords(I);
    bool any = cb[gid * 6] != 0xffffffffu;
    for (uint a = 0; a < 3; a++) {
        stf(d, 4 + a, any ? o2f(cb[gid * 6 + a]) : FLT_MAX);
        stf(d, 7 + a, any ? o2f(cb[gid * 6 + 3 + a]) : -FLT_MAX);
    }
}
"#;

#[derive(Clone, Copy)]
struct Pipes {
    flatten: Id,
    init: Id,
    concat: Id,
    bounds: Id,
    cbounds: Id,
    morton: Id,
    rekey: Id,
    remort: Id,
    rs_count: Id,
    rs_scan: Id,
    rs_scatter: Id,
    leafbox: Id,
    tree: Id,
    fit: Id,
    collapse_init: Id,
    collapse: Id,
    collapse_tail: Id,
    advance: Id,
    prefix: Id,
    emit_header: Id,
    emit_leaves: Id,
    emit_inst: Id,
    emit_boxes: Id,
    inst_prep: Id,
    refit_clear: Id,
    refit_prep: Id,
    refit_leaves: Id,
    refit_bounds: Id,
    refit_hdr: Id,
    leaf_direct: Id,
    leaf_hdr: Id,
    inst_flat: Id,
    inst_flat_hdr: Id,
}

/// Everything a build or refit works in, sized up front from triangle (or instance) and item counts.
/// The caller keeps it alive until the command buffers that use it have completed. Roughly 330 bytes
/// per triangle (plus 128 per instance when made for top levels).
pub struct BuilderScratch {
    pub triangles: u32,
    pub items: u32,
    all: Vec<Id>,
    pbox: Id,
    pvalid: Id,
    keys: [Id; 2],
    vals: [Id; 2],
    mort: Id,
    hist: Id,
    bb: Id,
    child: Id,
    parent: Id,
    flag: Id,
    gq: Id,
    wide: Id,
    flatcat: Id,
    pleaf: Id,
    pbox2: Id,
    arrive: Id,
    need: Id,
    iargs: Id,
    ctrl: Id,
    cb: Id,
    itail: Id,
    ierr: Id,
    inst: Id,
    rerr: Id,
}

impl BuilderScratch {
    /// `triangles`: the most leaves (triangles or instances) of all builds that run in one batch;
    /// `items`: the most builds in a batch.
    ///
    /// # Safety
    /// `device` is a live Metal device.
    pub unsafe fn new(
        device: Id,
        triangles: u32,
        items: u32,
        instances: bool,
    ) -> Result<BuilderScratch, RtError> {
        if triangles > MAX_TRIANGLES || triangles == 0 || items == 0 {
            return Err(RtError::Unsupported("scratch size".into()));
        }
        let c = u64::from(triangles);
        let b = u64::from(items);
        let blocks = c.div_ceil(u64::from(BLOCK));
        // SAFETY: buffers on a live device.
        unsafe {
            let mk = |bytes: u64| send!(device, c"newBufferWithLength:options:", bytes.max(16) => u64, 0u64 => u64; -> Id);
            let v = [
                mk(c * 24),                                   // 0 pbox
                mk(c * 4),                                    // 1 pvalid
                mk(c * 4),                                    // 2 keys a
                mk(c * 4),                                    // 3 keys b
                mk(c * 4),                                    // 4 vals a
                mk(c * 4),                                    // 5 vals b
                mk(c * 4),                                    // 6 mort
                mk(blocks * 256 * 4),                         // 7 hist
                mk(2 * c * 24),                               // 8 bb
                mk(c * 8),                                    // 9 child
                mk(2 * c * 4),                                // 10 parent
                mk(c * 4),                                    // 11 flag
                mk(c * 12),                                   // 12 gq
                mk(c * 32),                                   // 13 wide
                mk(c * 48),                                   // 14 flatcat
                mk(c * 4),                                    // 15 pleaf
                mk(c * 4),                                    // 16 pbox2
                mk(c * 4),                                    // 17 arrive
                mk(c * 4),                                    // 18 need
                mk(u64::from(MAX_LEVELS + 2) * 16),           // 19 iargs
                mk(32),                                       // 20 ctrl
                mk(b * 24),                                   // 21 cb
                mk(b * 4),                                    // 22 itail
                mk(b * 4),                                    // 23 ierr
                if instances { mk(c * 128) } else { mk(16) }, // 24 inst
                mk(b * 4),                                    // 25 rerr
            ];
            if v.iter().any(|x| x.is_null()) {
                release_all(&v);
                return Err(RtError::Failed("builder scratch not made".into()));
            }
            Ok(BuilderScratch {
                triangles,
                items,
                all: v.to_vec(),
                pbox: v[0],
                pvalid: v[1],
                keys: [v[2], v[3]],
                vals: [v[4], v[5]],
                mort: v[6],
                hist: v[7],
                bb: v[8],
                child: v[9],
                parent: v[10],
                flag: v[11],
                gq: v[12],
                wide: v[13],
                flatcat: v[14],
                pleaf: v[15],
                pbox2: v[16],
                arrive: v[17],
                need: v[18],
                iargs: v[19],
                ctrl: v[20],
                cb: v[21],
                itail: v[22],
                ierr: v[23],
                inst: v[24],
                rerr: v[25],
            })
        }
    }
}

impl Drop for BuilderScratch {
    fn drop(&mut self) {
        // SAFETY: made here; callers drop it after the GPU is done (the synchronous API leaks it on a timeout).
        unsafe { release_all(&self.all) }
    }
}

/// What an encode leaves for the caller to keep alive until the command buffer completed, and what
/// [`GpuBuilder::finish`] needs to read the outcome.
pub struct Encoded {
    items: Id,
    extra: Vec<Id>,
    ns: Vec<u32>,
    dests: Vec<Dest>,
    layout: Layout,
}

impl Drop for Encoded {
    fn drop(&mut self) {
        // SAFETY: made here; dropped after the GPU is done.
        unsafe {
            release_all(&[self.items]);
            release_all(&self.extra);
        }
    }
}

/// One gathered request to flatten ([`GpuBuilder::encode_flatten_many`]).
pub struct FlattenIn<'a> {
    pub jobs: &'a [crate::rt_gather::GatherJob],
    pub places: &'a [(u32, u32)],
    pub geometry: &'a [u32],
    pub vertices: Id,
    pub indices: Id,
    pub transforms: Id,
}

/// One build of a batch.
pub struct BuildItem<'a> {
    pub flat: &'a Flat,
    pub dest: Dest,
}

/// One refit of a batch.
pub struct RefitItem<'a> {
    pub moved: &'a Flat,
    pub dest: Dest,
    pub sidecar: &'a Sidecar,
}

#[derive(Clone, Copy)]
enum Kind {
    Thread = 0,
    Block = 1,
}

pub struct GpuBuilder {
    device: Id,
    queue: Id,
    pipes: Pipes,
    budgets: [LocalBudget; 2],
    own: Option<BuilderScratch>,
    /// Encode form: every dispatch goes into this command buffer (set only inside `encode_*`).
    sink: Option<Id>,
    /// The stage name the encoders of the next encode report their GPU time under (`TARPON_RT_STAGE_TIMES`).
    pub stage: &'static str,
    /// The compute encoder the encode form's dispatches share (null: none open): one encoder, one fence wait and one
    /// fence update for a whole build, not one of each for each of its ~170 dispatches.
    shared: std::cell::Cell<Id>,
    /// Small buffers an encode made that the caller releases once its command buffer completed
    /// ([`GpuBuilder::take_holds`]).
    pending_holds: Vec<Id>,
    /// Encode form: a fence every encoder waits for first and updates last (the title's chain; untracked
    /// title memory is ordered by it). Null: none.
    fence: Id,
    lay: [u32; LAY_WORDS],
    uses: Vec<Id>,
    /// Longest wait for one command buffer (synchronous form).
    pub wait: Duration,
    /// Command buffers committed by the synchronous form so far.
    pub command_buffers: u64,
    /// Wall milliseconds per stage of the synchronous form, in order.
    pub timings: Vec<(&'static str, f64)>,
    /// Tests only: the kernels check stores against this instead of the destination size.
    pub(crate) kernel_limit: Option<u64>,
}

fn pairs_of(words: &[u32]) -> &[u8] {
    as_bytes(words)
}

fn gpu_address(b: Id) -> u64 {
    // SAFETY: gpuAddress of a live buffer.
    unsafe { send!(b, c"gpuAddress"; -> u64) }
}

fn push_unique(v: &mut Vec<Id>, b: Id) {
    if !v.contains(&b) {
        v.push(b);
    }
}

impl GpuBuilder {
    /// Compiles the kernels.
    ///
    /// # Safety
    /// `device` and `queue` are live Metal objects of one device.
    pub unsafe fn new(
        device: Id,
        queue: Id,
        budget_ms: f64,
        wait: Duration,
    ) -> Result<GpuBuilder, RtError> {
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let c = std::ffi::CString::new(MSL).map_err(|_| RtError::Failed("source".into()))?;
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
                    "BVH builder kernels do not compile: {text}"
                )));
            }
            let make = |name: &std::ffi::CStr| -> Result<Id, RtError> {
                let mut error: Id = std::ptr::null_mut();
                let f = send!(lib, c"newFunctionWithName:", nsstring(name) => Id; -> Id);
                if f.is_null() {
                    return Err(RtError::Failed(format!("kernel {name:?} missing")));
                }
                let p = send!(device, c"newComputePipelineStateWithFunction:error:", f => Id, &raw mut error => *mut Id; -> Id);
                if p.is_null() {
                    Err(RtError::Failed(format!("pipeline {name:?}")))
                } else {
                    Ok(p)
                }
            };
            let pipes = Pipes {
                flatten: make(c"k_flatten")?,
                init: make(c"k_init")?,
                concat: make(c"k_concat")?,
                bounds: make(c"k_bounds")?,
                cbounds: make(c"k_cbounds")?,
                morton: make(c"k_morton")?,
                rekey: make(c"k_rekey")?,
                remort: make(c"k_remort")?,
                rs_count: make(c"k_rs_count")?,
                rs_scan: make(c"k_rs_scan")?,
                rs_scatter: make(c"k_rs_scatter")?,
                leafbox: make(c"k_leafbox")?,
                tree: make(c"k_tree")?,
                fit: make(c"k_fit")?,
                collapse_init: make(c"k_collapse_init")?,
                collapse: make(c"k_collapse")?,
                collapse_tail: make(c"k_collapse_tail")?,
                advance: make(c"k_advance")?,
                prefix: make(c"k_prefix")?,
                emit_header: make(c"k_emit_header")?,
                emit_leaves: make(c"k_emit_leaves")?,
                emit_inst: make(c"k_emit_inst")?,
                emit_boxes: make(c"k_emit_boxes")?,
                inst_prep: make(c"k_inst_prep")?,
                refit_clear: make(c"k_refit_clear")?,
                refit_prep: make(c"k_refit_prep")?,
                refit_leaves: make(c"k_refit_leaves")?,
                refit_bounds: make(c"k_refit_bounds")?,
                refit_hdr: make(c"k_refit_hdr")?,
                leaf_direct: make(c"k_leaf_direct")?,
                leaf_hdr: make(c"k_leaf_hdr")?,
                inst_flat: make(c"k_inst_flat")?,
                inst_flat_hdr: make(c"k_inst_flat_hdr")?,
            };
            Ok(GpuBuilder {
                device,
                queue,
                pipes,
                budgets: [
                    LocalBudget::new(budget_ms, 1 << 18, 1 << 24),
                    LocalBudget::new(budget_ms, 128, 1 << 14),
                ],
                own: None,
                sink: None,
                stage: "exact BVH",
                shared: std::cell::Cell::new(std::ptr::null_mut()),
                pending_holds: Vec::new(),
                fence: std::ptr::null_mut(),
                lay: [0; LAY_WORDS],
                uses: Vec::new(),
                wait,
                command_buffers: 0,
                timings: Vec::new(),
                kernel_limit: None,
            })
        }
    }

    /// Chunk limits for every stage of the synchronous form (tests use small ones to force many buffers).
    /// The small buffers the encodes since the last call made (release them after their command buffer).
    /// Sets the fence the encode form's encoders chain on (null: none).
    pub fn set_fence(&mut self, fence: Id) {
        self.fence = fence;
    }

    pub fn take_holds(&mut self) -> Vec<Id> {
        std::mem::take(&mut self.pending_holds)
    }

    pub fn set_chunk_limits(&mut self, threads: u32, blocks: u32) {
        self.budgets = [
            LocalBudget::new(self.budgets[0].budget_ms, threads, threads),
            LocalBudget::new(self.budgets[1].budget_ms, blocks, blocks),
        ];
    }

    // ------------------------------------------------------------ dispatch plumbing

    /// The encoder of the encode form's dispatches: opened with the first (after the fence, with the resources
    /// the build uses), shared by the rest, closed by [`Self::end_shared`].
    unsafe fn shared_encoder(&self, cmd: Id) -> Id {
        let mut enc = self.shared.get();
        if enc.is_null() {
            // SAFETY: Metal calls on a live command buffer and live buffers.
            unsafe {
                enc = crate::rt_stage::compute(cmd, self.stage);
                if !self.fence.is_null() {
                    send!(enc, c"waitForFence:", self.fence => Id; -> ());
                }
                for &u in &self.uses {
                    send!(enc, c"useResource:usage:", u => Id, 3u64 => u64; -> ());
                }
            }
            self.shared.set(enc);
        }
        enc
    }

    /// Closes the shared encoder (after the build's last dispatch): the fence is updated once.
    unsafe fn end_shared(&self) {
        let enc = self.shared.replace(std::ptr::null_mut());
        if !enc.is_null() {
            // SAFETY: the encoder opened by `shared_encoder`.
            unsafe {
                if !self.fence.is_null() {
                    send!(enc, c"updateFence:", self.fence => Id; -> ());
                }
                send!(enc, c"endEncoding"; -> ());
            }
        }
    }

    /// Pipeline, bytes and buffers of one dispatch.
    unsafe fn bind_state(&self, enc: Id, pipe: Id, p: [u32; 4], bufs: &[(Id, u64)]) {
        // SAFETY: Metal calls on a live encoder and live buffers.
        unsafe {
            send!(enc, c"setComputePipelineState:", pipe => Id; -> ());
            send!(enc, c"setBytes:length:atIndex:", p.as_ptr() as *const c_void => *const c_void, 16u64 => u64, 0u64 => u64; -> ());
            send!(enc, c"setBytes:length:atIndex:", self.lay.as_ptr() as *const c_void => *const c_void, (LAY_WORDS * 4) as u64 => u64, 1u64 => u64; -> ());
            for (k, (b, off)) in bufs.iter().enumerate() {
                send!(enc, c"setBuffer:offset:atIndex:", *b => Id, *off => u64, (k + 2) as u64 => u64; -> ());
            }
        }
    }

    unsafe fn bind(&self, enc: Id, pipe: Id, p: [u32; 4], bufs: &[(Id, u64)]) {
        // SAFETY: Metal calls on a live encoder and live buffers.
        unsafe {
            if !self.fence.is_null() {
                send!(enc, c"waitForFence:", self.fence => Id; -> ());
            }
            send!(enc, c"setComputePipelineState:", pipe => Id; -> ());
            send!(enc, c"setBytes:length:atIndex:", p.as_ptr() as *const c_void => *const c_void, 16u64 => u64, 0u64 => u64; -> ());
            send!(enc, c"setBytes:length:atIndex:", self.lay.as_ptr() as *const c_void => *const c_void, (LAY_WORDS * 4) as u64 => u64, 1u64 => u64; -> ());
            for (k, (b, off)) in bufs.iter().enumerate() {
                send!(enc, c"setBuffer:offset:atIndex:", *b => Id, *off => u64, (k + 2) as u64 => u64; -> ());
            }
            for &u in &self.uses {
                send!(enc, c"useResource:usage:", u => Id, 3u64 => u64; -> ());
            }
        }
    }

    unsafe fn encode(
        &self,
        cmd: Id,
        pipe: Id,
        p: [u32; 4],
        bufs: &[(Id, u64)],
        count: u64,
        groups: bool,
    ) {
        // SAFETY: see `bind`.
        unsafe {
            let shared = self.sink == Some(cmd);
            let enc = if shared {
                self.shared_encoder(cmd)
            } else {
                crate::rt_stage::compute(cmd, self.stage)
            };
            if shared {
                self.bind_state(enc, pipe, p, bufs);
            } else {
                self.bind(enc, pipe, p, bufs);
            }
            if groups {
                send!(enc, c"dispatchThreadgroups:threadsPerThreadgroup:",
                    Size3 { w: count, h: 1, d: 1 } => Size3, Size3 { w: 256, h: 1, d: 1 } => Size3; -> ());
            } else {
                let max = send!(pipe, c"maxTotalThreadsPerThreadgroup"; -> u64).clamp(1, 256);
                send!(enc, c"dispatchThreads:threadsPerThreadgroup:",
                    Size3 { w: count, h: 1, d: 1 } => Size3, Size3 { w: max.min(count).max(1), h: 1, d: 1 } => Size3; -> ());
            }
            if !shared {
                if !self.fence.is_null() {
                    send!(enc, c"updateFence:", self.fence => Id; -> ());
                }
                send!(enc, c"endEncoding"; -> ());
            }
        }
    }

    /// A dispatch whose group count (64 threads a group) the GPU wrote at `args[slot]`.
    unsafe fn encode_indirect(
        &self,
        cmd: Id,
        pipe: Id,
        p: [u32; 4],
        bufs: &[(Id, u64)],
        args: Id,
        slot: u32,
    ) {
        // SAFETY: see `bind`.
        unsafe {
            let shared = self.sink == Some(cmd);
            let enc = if shared {
                self.shared_encoder(cmd)
            } else {
                crate::rt_stage::compute(cmd, self.stage)
            };
            if shared {
                self.bind_state(enc, pipe, p, bufs);
            } else {
                self.bind(enc, pipe, p, bufs);
            }
            send!(enc, c"dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
                args => Id, u64::from(slot) * 16 => u64, Size3 { w: 64, h: 1, d: 1 } => Size3; -> ());
            if !shared {
                if !self.fence.is_null() {
                    send!(enc, c"updateFence:", self.fence => Id; -> ());
                }
                send!(enc, c"endEncoding"; -> ());
            }
        }
    }

    unsafe fn commit_wait(&mut self, cmd: Id, what: &'static str) -> Result<f64, RtError> {
        // SAFETY: a command buffer we just filled.
        unsafe {
            let t0 = Instant::now();
            send!(cmd, c"commit"; -> ());
            self.command_buffers += 1;
            let mut pending = Pending {
                cmdbuf: cmd,
                holds: Vec::new(),
                finished: false,
            };
            pending.wait(what, self.wait)?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            self.timings.push((what, ms));
            Ok(ms)
        }
    }

    /// Where a group of dispatches goes: the sink (encode form) or a new buffer committed by `close`.
    unsafe fn open(&mut self) -> (Id, bool) {
        match self.sink {
            // SAFETY: a command buffer from our live queue.
            None => (unsafe { send!(self.queue, c"commandBuffer"; -> Id) }, true),
            Some(c) => (c, false),
        }
    }

    unsafe fn close(&mut self, cmd: Id, own: bool, what: &'static str) -> Result<(), RtError> {
        if own {
            // SAFETY: see `commit_wait`.
            unsafe { self.commit_wait(cmd, what)? };
        }
        Ok(())
    }

    /// `total` threads (or groups) of `pipe`: one dispatch into the sink, or budgeted chunks each in
    /// its own command buffer.
    unsafe fn dispatch(
        &mut self,
        what: &'static str,
        pipe: Id,
        p: [u32; 4],
        bufs: &[(Id, u64)],
        total: u64,
        groups: bool,
    ) -> Result<(), RtError> {
        if total == 0 {
            return Ok(());
        }
        // SAFETY: Metal calls; buffers outlive the waits.
        unsafe {
            if let Some(cmd) = self.sink {
                self.encode(cmd, pipe, p, bufs, total, groups);
                return Ok(());
            }
            let kind = (if groups { Kind::Block } else { Kind::Thread }) as usize;
            let mut done = 0u64;
            while done < total {
                let chunk = u64::from(self.budgets[kind].next_chunk()).min(total - done);
                let cmd = send!(self.queue, c"commandBuffer"; -> Id);
                let mut pp = p;
                pp[1] = done as u32;
                self.encode(cmd, pipe, pp, bufs, chunk, groups);
                let ms = self.commit_wait(cmd, what)?;
                self.budgets[kind].measured(chunk as u32, ms);
                done += chunk;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ flatten

    /// The flat triangles of the good jobs of `g`, in job order (synchronous).
    ///
    /// # Safety
    /// `g` finished (it is, once returned).
    pub unsafe fn flatten(&mut self, g: &Gathered) -> Result<Flat, RtError> {
        let mut jobs = Vec::new();
        let mut total = 0u64;
        for (j, job) in g.jobs.iter().enumerate() {
            if !g.good(j) {
                continue;
            }
            let tris = job.triangles();
            jobs.extend_from_slice(&[
                g.places[j].0,
                g.places[j].1,
                tris,
                u32::from(job.index_format != 0),
                (j as u32) << 8,
                total as u32,
                job.vertex_count,
                0,
            ]);
            total += u64::from(tris);
        }
        if total == 0 || total > u64::from(MAX_TRIANGLES) {
            return Err(RtError::Unsupported(format!(
                "{total} triangles to flatten"
            )));
        }
        // SAFETY: buffers made here; on an error they are leaked (the GPU may still read them).
        unsafe {
            let job_buf = shared_buffer(self.device, pairs_of(&jobs));
            let flat = send!(self.device, c"newBufferWithLength:options:", total * 48 => u64, 0u64 => u64; -> Id);
            if job_buf.is_null() || flat.is_null() {
                release_all(&[job_buf, flat]);
                return Err(RtError::Failed("flatten buffers not made".into()));
            }
            self.uses.clear();
            self.dispatch(
                "flatten",
                self.pipes.flatten,
                [total as u32, 0, (jobs.len() / 8) as u32, 0],
                &[
                    (job_buf, 0),
                    (g.vertices, 0),
                    (g.indices, 0),
                    (flat, 0),
                    (g.vertices, 0),
                ],
                total,
                false,
            )?;
            release_all(&[job_buf]);
            Ok(Flat {
                buffer: flat,
                count: total as u32,
                owned: true,
            })
        }
    }

    /// Encode form of [`Self::flatten`]: the flat triangles of every job of `jobs` (those with triangles; a job
    /// that turned out bad is made of degenerate triangles by the gather and becomes an invalid leaf), in job
    /// order, with `geometry[j]` (`GeometryIndex << 8 | flags`) as each triangle's geometry word. The
    /// buffers are those of the gather encoded earlier in `cmd`.
    ///
    /// # Safety
    /// `cmd` is an open command buffer with no encoder; `vertices`/`indices` live until it completes.
    pub unsafe fn encode_flatten(
        &mut self,
        cmd: Id,
        jobs: &[crate::rt_gather::GatherJob],
        places: &[(u32, u32)],
        geometry: &[u32],
        vertices: Id,
        indices: Id,
        transforms: Id,
    ) -> Result<Flat, RtError> {
        // SAFETY: forwarded.
        let mut v = unsafe {
            self.encode_flatten_many(
                cmd,
                &[FlattenIn {
                    jobs,
                    places,
                    geometry,
                    vertices,
                    indices,
                    transforms,
                }],
            )?
        };
        v.pop().ok_or_else(|| RtError::Failed("flatten".into()))
    }

    /// [`Self::encode_flatten`] for several gathered requests: one compute encoder (one fence wait and update)
    /// for all of them, one flat buffer each, in order.
    ///
    /// # Safety
    /// As [`Self::encode_flatten`].
    pub unsafe fn encode_flatten_many(
        &mut self,
        cmd: Id,
        items: &[FlattenIn],
    ) -> Result<Vec<Flat>, RtError> {
        let mut staged = Vec::new();
        for it in items {
            let mut words = Vec::new();
            let mut total = 0u64;
            for (j, job) in it.jobs.iter().enumerate() {
                let tris = job.triangles();
                words.extend_from_slice(&[
                    it.places[j].0,
                    it.places[j].1,
                    tris,
                    u32::from(job.index_format != 0),
                    it.geometry[j],
                    total as u32,
                    job.vertex_count,
                    u32::from(job.transform_va != 0),
                ]);
                total += u64::from(tris);
            }
            if total == 0 || total > u64::from(MAX_TRIANGLES) {
                return Err(RtError::Unsupported(format!(
                    "{total} triangles to flatten"
                )));
            }
            staged.push((words, total));
        }
        // SAFETY: buffers made here; the flat ones are returned, the job tables are kept by the caller's flight.
        unsafe {
            let mut made: Vec<(Id, Id)> = Vec::new();
            let mut failed = false;
            for (words, total) in &staged {
                let job_buf = shared_buffer(self.device, pairs_of(words));
                let flat = send!(self.device, c"newBufferWithLength:options:", *total * 48 => u64, 0u64 => u64; -> Id);
                if job_buf.is_null() || flat.is_null() {
                    release_all(&[job_buf, flat]);
                    failed = true;
                    break;
                }
                made.push((job_buf, flat));
            }
            if failed {
                for (j, f) in &made {
                    release_all(&[*j, *f]);
                }
                return Err(RtError::Failed("flatten buffers not made".into()));
            }
            self.sink = Some(cmd);
            self.uses.clear();
            let mut r = Ok(());
            for (k, it) in items.iter().enumerate() {
                let (job_buf, flat) = made[k];
                let total = staged[k].1;
                r = self.dispatch(
                    "flatten",
                    self.pipes.flatten,
                    [total as u32, 0, it.jobs.len() as u32, 0],
                    &[
                        (job_buf, 0),
                        (it.vertices, 0),
                        (it.indices, 0),
                        (flat, 0),
                        (it.transforms, 0),
                    ],
                    total,
                    false,
                );
                if r.is_err() {
                    break;
                }
            }
            self.end_shared();
            self.sink = None;
            if let Err(e) = r {
                for (j, f) in &made {
                    release_all(&[*j, *f]);
                }
                return Err(e);
            }
            let mut out = Vec::new();
            for (k, (job_buf, flat)) in made.into_iter().enumerate() {
                self.pending_holds.push(job_buf);
                out.push(Flat {
                    buffer: flat,
                    count: staged[k].1 as u32,
                    owned: true,
                });
            }
            Ok(out)
        }
    }

    // ------------------------------------------------------------ shared pipeline

    /// Writes the item table and the sidecar buffers; sets `lay` and `uses`.
    unsafe fn prepare(
        &mut self,
        layout: &Layout,
        rows: &[ItemRow],
        sc: &BuilderScratch,
        uses_extra: &[Id],
    ) -> Result<(Id, Vec<Id>), RtError> {
        let total: u64 = rows.iter().map(|r| u64::from(r.n)).sum();
        if rows.is_empty() || rows.len() as u32 > sc.items || total > u64::from(sc.triangles) {
            return Err(RtError::Unsupported(format!(
                "{} items with {total} leaves do not fit scratch for {} items and {} leaves",
                rows.len(),
                sc.items,
                sc.triangles
            )));
        }
        let mut words = vec![0u32; rows.len() * ITEM];
        let mut s = 0u32;
        let (mut ib, mut nb) = (0u32, 0u32);
        for (i, r) in rows.iter().enumerate() {
            let size = self
                .kernel_limit
                .map_or(r.dest.size, |l| l.min(r.dest.size));
            let da = gpu_address(r.dest.buffer) + r.dest.offset;
            let w = &mut words[i * ITEM..(i + 1) * ITEM];
            w[0] = s;
            w[1] = r.n;
            w[2] = da as u32;
            w[3] = (da >> 32) as u32;
            w[4] = size as u32;
            w[5] = (size >> 32) as u32;
            w[6] = r.src as u32;
            w[7] = (r.src >> 32) as u32;
            let oa = gpu_address(r.order);
            w[8] = oa as u32;
            w[9] = (oa >> 32) as u32;
            w[12] = ib;
            w[13] = nb;
            if r.n >= 2 {
                ib += r.n - 1;
                nb += 2 * r.n - 1;
            }
            s += r.n;
        }
        // SAFETY: shared buffer from plain words.
        let items = unsafe { shared_buffer(self.device, pairs_of(&words)) };
        if items.is_null() {
            return Err(RtError::Failed("item table not made".into()));
        }
        self.lay = layout.words();
        self.uses.clear();
        for r in rows {
            push_unique(&mut self.uses, r.dest.buffer);
            push_unique(&mut self.uses, r.order);
            if let Some(b) = r.src_buffer {
                push_unique(&mut self.uses, b);
            }
        }
        for &b in uses_extra {
            push_unique(&mut self.uses, b);
        }
        Ok((items, Vec::new()))
    }

    unsafe fn alloc_order(&self, n: u32) -> Result<Id, RtError> {
        // SAFETY: a buffer on our device.
        let b = unsafe {
            send!(self.device, c"newBufferWithLength:options:", ((u64::from(n) + 2) * 4).max(16) => u64, 0u64 => u64; -> Id)
        };
        if b.is_null() {
            Err(RtError::Failed("sidecar not made".into()))
        } else {
            Ok(b)
        }
    }

    /// The build pipeline for items already described by `items` (the table), into the sink or chunks.
    unsafe fn pipeline(
        &mut self,
        sc: &BuilderScratch,
        items: Id,
        t: u32,
        b: u32,
        flat_in: Option<Id>,
        top: Option<(Id, u64, u32)>,
    ) -> Result<(), RtError> {
        let pipes = self.pipes;
        let (tt, bb) = (u64::from(t), u64::from(b));
        let it = (items, 0u64);
        // SAFETY: see `build_bottom`.
        unsafe {
            self.dispatch(
                "init",
                pipes.init,
                [b, 0, 0, 0],
                &[(sc.ctrl, 0), (sc.cb, 0), (sc.itail, 0), (sc.ierr, 0)],
                bb,
                false,
            )?;
            let flat;
            if let Some((segs, _, count)) = top {
                self.dispatch(
                    "instances",
                    pipes.inst_prep,
                    [count, 0, 0, b],
                    &[(segs, 0), it, (sc.inst, 0), (sc.pbox, 0), (sc.pvalid, 0)],
                    tt,
                    false,
                )?;
                flat = sc.flatcat;
            } else {
                if b > 1 {
                    self.dispatch(
                        "concat",
                        pipes.concat,
                        [t, 0, 0, b],
                        &[it, (sc.flatcat, 0)],
                        tt,
                        false,
                    )?;
                    flat = sc.flatcat;
                } else {
                    flat = flat_in.unwrap();
                }
                self.dispatch(
                    "bounds",
                    pipes.bounds,
                    [t, 0, 0, 0],
                    &[(flat, 0), (sc.pbox, 0), (sc.pvalid, 0)],
                    tt,
                    false,
                )?;
            }
            self.dispatch(
                "centroid bounds",
                pipes.cbounds,
                [t, 0, 0, b],
                &[it, (sc.pbox, 0), (sc.pvalid, 0), (sc.cb, 0)],
                tt,
                false,
            )?;
            self.dispatch(
                "morton",
                pipes.morton,
                [t, 0, 0, b],
                &[
                    it,
                    (sc.pbox, 0),
                    (sc.cb, 0),
                    (sc.keys[0], 0),
                    (sc.vals[0], 0),
                    (sc.mort, 0),
                    (sc.pvalid, 0),
                ],
                tt,
                false,
            )?;
            let blocks = t.div_ceil(BLOCK);
            let mut cur = 0usize;
            let sort_pass =
                |this: &mut GpuBuilder, cur: &mut usize, shift: u32| -> Result<(), RtError> {
                    let (a, d) = (*cur, 1 - *cur);
                    this.dispatch(
                        "radix count",
                        pipes.rs_count,
                        [t, 0, shift, 0],
                        &[(sc.keys[a], 0), (sc.hist, 0)],
                        u64::from(blocks),
                        true,
                    )?;
                    this.dispatch(
                        "radix scan",
                        pipes.rs_scan,
                        [blocks, 0, 0, 0],
                        &[(sc.hist, 0)],
                        1,
                        true,
                    )?;
                    this.dispatch(
                        "radix scatter",
                        pipes.rs_scatter,
                        [t, 0, shift, 0],
                        &[
                            (sc.keys[a], 0),
                            (sc.vals[a], 0),
                            (sc.keys[d], 0),
                            (sc.vals[d], 0),
                            (sc.hist, 0),
                        ],
                        u64::from(blocks),
                        true,
                    )?;
                    *cur = d;
                    Ok(())
                };
            for pass in 0..RADIX_PASSES {
                sort_pass(self, &mut cur, pass * 8)?;
            }
            if b > 1 {
                // Stable sort by build index on top: the builds stay contiguous, sorted inside.
                self.dispatch(
                    "rekey",
                    pipes.rekey,
                    [t, 0, 0, b],
                    &[it, (sc.vals[cur], 0), (sc.keys[cur], 0)],
                    tt,
                    false,
                )?;
                sort_pass(self, &mut cur, 0)?;
                if b > 256 {
                    sort_pass(self, &mut cur, 8)?;
                }
                self.dispatch(
                    "remort",
                    pipes.remort,
                    [t, 0, 0, 0],
                    &[(sc.vals[cur], 0), (sc.mort, 0), (sc.keys[cur], 0)],
                    tt,
                    false,
                )?;
            }
            let (keys, vals) = (sc.keys[cur], sc.vals[cur]);
            self.dispatch(
                "leaf boxes",
                pipes.leafbox,
                [t, 0, 0, b],
                &[
                    it,
                    (vals, 0),
                    (sc.pbox, 0),
                    (sc.bb, 0),
                    (sc.flag, 0),
                    (sc.parent, 0),
                ],
                tt,
                false,
            )?;
            self.dispatch(
                "tree",
                pipes.tree,
                [t, 0, 0, b],
                &[it, (keys, 0), (sc.child, 0), (sc.parent, 0)],
                tt,
                false,
            )?;
            self.dispatch(
                "fit",
                pipes.fit,
                [t, 0, 0, b],
                &[it, (sc.bb, 0), (sc.child, 0), (sc.parent, 0), (sc.flag, 0)],
                tt,
                false,
            )?;
            // Collapse: init, then every level by an indirect dispatch the previous level sized.
            self.dispatch(
                "collapse init",
                pipes.collapse_init,
                [b, 0, 0, b],
                &[
                    it,
                    (sc.ctrl, 0),
                    (sc.gq, 0),
                    (sc.itail, 0),
                    (sc.child, 0),
                    (flat, 0),
                    (vals, 0),
                    (sc.pvalid, 0),
                ],
                bb,
                false,
            )?;
            let (cmd, own) = self.open();
            self.encode(
                cmd,
                pipes.advance,
                [1, 0, 0, 0],
                &[(sc.ctrl, 0), (sc.iargs, 0)],
                1,
                false,
            );
            let levels = collapse_head_levels(t);
            for k in 0..levels {
                self.encode_indirect(
                    cmd,
                    pipes.collapse,
                    [t, 0, k, b],
                    &[
                        it,
                        (sc.ctrl, 0),
                        (sc.gq, 0),
                        (sc.wide, 0),
                        (sc.child, 0),
                        (sc.bb, 0),
                        (sc.itail, 0),
                        (flat, 0),
                        (vals, 0),
                        (sc.ierr, 0),
                        (sc.pvalid, 0),
                    ],
                    sc.iargs,
                    k,
                );
                self.encode(
                    cmd,
                    pipes.advance,
                    [1, 0, k + 1, 0],
                    &[(sc.ctrl, 0), (sc.iargs, 0)],
                    1,
                    false,
                );
            }
            if levels < MAX_LEVELS {
                // The rest of the levels in one threadgroup (the head's last advance made the next level's range).
                self.encode(
                    cmd,
                    pipes.collapse_tail,
                    [t, 0, levels, b],
                    &[
                        it,
                        (sc.ctrl, 0),
                        (sc.gq, 0),
                        (sc.wide, 0),
                        (sc.child, 0),
                        (sc.bb, 0),
                        (sc.itail, 0),
                        (flat, 0),
                        (vals, 0),
                        (sc.ierr, 0),
                        (sc.pvalid, 0),
                    ],
                    1,
                    true,
                );
            }
            self.close(cmd, own, "collapse")?;
            self.dispatch(
                "prefix",
                pipes.prefix,
                [b, 0, 0, 0],
                &[
                    it,
                    (sc.itail, 0),
                    (sc.iargs, 0),
                    (sc.ctrl, 0),
                    (sc.ierr, 0),
                    (sc.bb, 0),
                ],
                1,
                false,
            )?;
            self.dispatch(
                "emit header",
                pipes.emit_header,
                [b, 0, 0, 0],
                &[
                    it,
                    (sc.child, 0),
                    (flat, 0),
                    (vals, 0),
                    (sc.ierr, 0),
                    (sc.pvalid, 0),
                    (sc.bb, 0),
                    (sc.pbox, 0),
                ],
                bb,
                false,
            )?;
            if top.is_some() {
                self.dispatch(
                    "emit instances",
                    pipes.emit_inst,
                    [t, 0, 0, b],
                    &[it, (sc.inst, 0), (vals, 0), (sc.ierr, 0)],
                    tt,
                    false,
                )?;
            } else {
                self.dispatch(
                    "emit leaves",
                    pipes.emit_leaves,
                    [t, 0, 0, b],
                    &[
                        it,
                        (flat, 0),
                        (vals, 0),
                        (sc.child, 0),
                        (sc.parent, 0),
                        (sc.ierr, 0),
                        (sc.pvalid, 0),
                    ],
                    tt,
                    false,
                )?;
            }
            let (cmd, own) = self.open();
            self.encode_indirect(
                cmd,
                pipes.emit_boxes,
                [0, 0, 0, b],
                &[
                    it,
                    (sc.wide, 0),
                    (sc.bb, 0),
                    (sc.ierr, 0),
                    (sc.ctrl, 0),
                    (vals, 0),
                    (sc.pvalid, 0),
                ],
                sc.iargs,
                MAX_LEVELS + 1,
            );
            self.close(cmd, own, "emit boxes")?;
        }
        Ok(())
    }

    fn check_dest(layout: &Layout, n: u32, dest: &Dest) -> Result<(), RtError> {
        if n > MAX_TRIANGLES {
            return Err(RtError::Unsupported(format!("{n} leaves in one build")));
        }
        if dest.offset % 4 != 0 || dest.size >= 1 << 34 {
            return Err(RtError::Unsupported("destination offset or size".into()));
        }
        let need = if n == 0 {
            u64::from(rtbvh::HEADER as u32)
        } else {
            bound(layout, n)
        };
        if dest.size < need {
            return Err(RtError::Unsupported(format!(
                "destination {} bytes is below the bound {need} for {n} leaves",
                dest.size
            )));
        }
        Ok(())
    }

    // ------------------------------------------------------------ encode form

    /// Encodes the builds of `items` (one batch) into `cmd`: nothing is waited for or read back. The
    /// triangle buffers may be written by the GPU earlier in `cmd`. Refuses (encoding nothing) when a
    /// destination is below [`bound`] for its triangle count or the batch exceeds `scratch`.
    ///
    /// Returns the handle to keep until `cmd` has completed, and one [`Sidecar`] per item (for refits).
    ///
    /// # Safety
    /// `cmd` is an open command buffer of this builder's queue; destinations, flats and `scratch` stay
    /// alive and unused by others until it completes.
    pub unsafe fn encode_build(
        &mut self,
        cmd: Id,
        scratch: &BuilderScratch,
        items: &[BuildItem],
        layout: &Layout,
    ) -> Result<(Encoded, Vec<Sidecar>), RtError> {
        self.sink = Some(cmd);
        // SAFETY: forwarded.
        let r = unsafe { self.build_inner(scratch, items, layout) };
        unsafe { self.end_shared() };
        self.sink = None;
        r
    }

    unsafe fn build_inner(
        &mut self,
        sc: &BuilderScratch,
        items: &[BuildItem],
        layout: &Layout,
    ) -> Result<(Encoded, Vec<Sidecar>), RtError> {
        if layout.instances {
            return Err(RtError::Unsupported(
                "bottom-level build with an instance layout".into(),
            ));
        }
        for it in items {
            Self::check_dest(layout, it.flat.count, &it.dest)?;
        }
        // SAFETY: buffers made here are owned by the returned values or released on an error.
        unsafe {
            let mut sidecars: Vec<Sidecar> = Vec::new();
            let mut rows = Vec::new();
            for it in items {
                let order = self.alloc_order(it.flat.count)?;
                sidecars.push(Sidecar {
                    order,
                    triangles: it.flat.count,
                });
                rows.push(ItemRow {
                    n: it.flat.count,
                    dest: it.dest,
                    src: gpu_address(it.flat.buffer),
                    src_buffer: Some(it.flat.buffer),
                    order,
                });
            }
            let (table, _) = self.prepare(layout, &rows, sc, &[])?;
            let t: u32 = rows.iter().map(|r| r.n).sum();
            let flat_in = (items.len() == 1).then(|| items[0].flat.buffer);
            if t > 0 {
                self.pipeline(sc, table, t, items.len() as u32, flat_in, None)?;
            } else {
                // Only headers.
                let pipes = self.pipes;
                self.dispatch(
                    "init",
                    pipes.init,
                    [items.len() as u32, 0, 0, 0],
                    &[(sc.ctrl, 0), (sc.cb, 0), (sc.itail, 0), (sc.ierr, 0)],
                    items.len() as u64,
                    false,
                )?;
                let nb = items.len() as u32;
                self.dispatch(
                    "prefix",
                    pipes.prefix,
                    [nb, 0, 0, 0],
                    &[
                        (table, 0),
                        (sc.itail, 0),
                        (sc.iargs, 0),
                        (sc.ctrl, 0),
                        (sc.ierr, 0),
                        (sc.bb, 0),
                    ],
                    1,
                    false,
                )?;
                self.dispatch(
                    "emit header",
                    pipes.emit_header,
                    [nb, 0, 0, 0],
                    &[
                        (table, 0),
                        (sc.child, 0),
                        (sc.flatcat, 0),
                        (sc.vals[0], 0),
                        (sc.ierr, 0),
                        (sc.pvalid, 0),
                        (sc.bb, 0),
                        (sc.pbox, 0),
                    ],
                    u64::from(nb),
                    false,
                )?;
            }
            Ok((
                Encoded {
                    items: table,
                    extra: Vec::new(),
                    ns: rows.iter().map(|r| r.n).collect(),
                    dests: rows.iter().map(|r| r.dest).collect(),
                    layout: *layout,
                },
                sidecars,
            ))
        }
    }

    /// The leaf-only form of the exact BVH of `items` (one batch, one dispatch per stage): the header (flags, leaf
    /// count, exact bounds, a root pointer at the first leaf) and one leaf node per triangle in triangle order at
    /// the title's destinations, and no box nodes. Build and refit are the same writes. `order` is any small
    /// buffer (the kernels of this form never touch the order words).
    ///
    /// # Safety
    /// As [`GpuBuilder::encode_build`].
    pub unsafe fn encode_leaves(
        &mut self,
        cmd: Id,
        scratch: &BuilderScratch,
        items: &[BuildItem],
        layout: &Layout,
        order: Id,
    ) -> Result<Encoded, RtError> {
        self.sink = Some(cmd);
        // SAFETY: forwarded.
        let r = unsafe { self.leaves_inner(scratch, items, layout, order) };
        unsafe { self.end_shared() };
        self.sink = None;
        r
    }

    unsafe fn leaves_inner(
        &mut self,
        sc: &BuilderScratch,
        items: &[BuildItem],
        layout: &Layout,
        order: Id,
    ) -> Result<Encoded, RtError> {
        if layout.instances {
            return Err(RtError::Unsupported("leaf-only form of an instance layout".into()));
        }
        for it in items {
            Self::check_dest(layout, it.flat.count, &it.dest)?;
        }
        let rows: Vec<ItemRow> = items
            .iter()
            .map(|it| ItemRow {
                n: it.flat.count,
                dest: it.dest,
                src: gpu_address(it.flat.buffer),
                src_buffer: Some(it.flat.buffer),
                order,
            })
            .collect();
        let pipes = self.pipes;
        // SAFETY: see `build_inner`.
        unsafe {
            let (table, _) = self.prepare(layout, &rows, sc, &[])?;
            let (t, b) = (rows.iter().map(|r| r.n).sum::<u32>(), rows.len() as u32);
            let it = (table, 0u64);
            self.dispatch(
                "init",
                pipes.init,
                [b, 0, 1, 0],
                &[(sc.ctrl, 0), (sc.cb, 0), (sc.itail, 0), (sc.rerr, 0)],
                u64::from(b),
                false,
            )?;
            self.dispatch(
                "leaves",
                pipes.leaf_direct,
                [t, 0, 0, b],
                &[it, (sc.cb, 0), (sc.rerr, 0)],
                u64::from(t),
                false,
            )?;
            self.dispatch(
                "leaf header",
                pipes.leaf_hdr,
                [b, 0, 0, 0],
                &[it, (sc.cb, 0)],
                u64::from(b),
                false,
            )?;
            Ok(Encoded {
                items: table,
                extra: Vec::new(),
                ns: rows.iter().map(|r| r.n).collect(),
                dests: rows.iter().map(|r| r.dest).collect(),
                layout: *layout,
            })
        }
    }

    /// Encodes refits of structures built by [`GpuBuilder::encode_build`] / [`GpuBuilder::build_batch`]:
    /// leaf vertices rewritten from `moved`, boxes recomputed bottom-up, topology and ids kept. The box
    /// counts come from the sidecars on the GPU; nothing is read back.
    ///
    /// # Safety
    /// As [`GpuBuilder::encode_build`]; the sidecars' builds have completed or are earlier in `cmd`.
    pub unsafe fn encode_refit(
        &mut self,
        cmd: Id,
        scratch: &BuilderScratch,
        items: &[RefitItem],
        layout: &Layout,
    ) -> Result<Encoded, RtError> {
        self.sink = Some(cmd);
        // SAFETY: forwarded.
        let r = unsafe { self.refit_inner(scratch, items, layout) };
        unsafe { self.end_shared() };
        self.sink = None;
        r
    }

    unsafe fn refit_inner(
        &mut self,
        sc: &BuilderScratch,
        items: &[RefitItem],
        layout: &Layout,
    ) -> Result<Encoded, RtError> {
        for it in items {
            if it.moved.count != it.sidecar.triangles {
                return Err(RtError::Unsupported(
                    "a refit with another triangle count".into(),
                ));
            }
            Self::check_dest(layout, it.moved.count, &it.dest)?;
        }
        let rows: Vec<ItemRow> = items
            .iter()
            .map(|it| ItemRow {
                n: it.moved.count,
                dest: it.dest,
                src: gpu_address(it.moved.buffer),
                src_buffer: Some(it.moved.buffer),
                order: it.sidecar.order,
            })
            .collect();
        let pipes = self.pipes;
        // SAFETY: see `build_inner`.
        unsafe {
            let (table, _) = self.prepare(layout, &rows, sc, &[])?;
            let (t, b) = (rows.iter().map(|r| r.n).sum::<u32>(), rows.len() as u32);
            let it = (table, 0u64);
            self.dispatch(
                "init",
                pipes.init,
                [b, 0, 1, 0],
                &[(sc.ctrl, 0), (sc.cb, 0), (sc.itail, 0), (sc.rerr, 0)],
                u64::from(b),
                false,
            )?;
            self.dispatch(
                "refit clear",
                pipes.refit_clear,
                [t, 0, 0, 0],
                &[(sc.pleaf, 0), (sc.pbox2, 0), (sc.arrive, 0)],
                u64::from(t),
                false,
            )?;
            self.dispatch(
                "prefix",
                pipes.prefix,
                [b, 0, 1, 0],
                &[
                    it,
                    (sc.itail, 0),
                    (sc.iargs, 0),
                    (sc.ctrl, 0),
                    (sc.rerr, 0),
                    (sc.bb, 0),
                ],
                1,
                false,
            )?;
            let (cmd, own) = self.open();
            self.encode_indirect(
                cmd,
                pipes.refit_prep,
                [0, 0, 0, b],
                &[
                    it,
                    (sc.pleaf, 0),
                    (sc.pbox2, 0),
                    (sc.need, 0),
                    (sc.rerr, 0),
                    (sc.ctrl, 0),
                ],
                sc.iargs,
                MAX_LEVELS + 1,
            );
            self.close(cmd, own, "refit prep")?;
            self.dispatch(
                "refit leaves",
                pipes.refit_leaves,
                [t, 0, 0, b],
                &[
                    it,
                    (sc.pleaf, 0),
                    (sc.pbox2, 0),
                    (sc.arrive, 0),
                    (sc.need, 0),
                    (sc.rerr, 0),
                ],
                u64::from(t),
                false,
            )?;
            self.dispatch(
                "refit bounds",
                pipes.refit_bounds,
                [t, 0, 0, b],
                &[it, (sc.cb, 0)],
                u64::from(t),
                false,
            )?;
            self.dispatch(
                "refit header",
                pipes.refit_hdr,
                [b, 0, 0, 0],
                &[it, (sc.cb, 0)],
                u64::from(b),
                false,
            )?;
            Ok(Encoded {
                items: table,
                extra: Vec::new(),
                ns: rows.iter().map(|r| r.n).collect(),
                dests: rows.iter().map(|r| r.dest).collect(),
                layout: *layout,
            })
        }
    }

    /// Encodes a top-level build over `count` D3D12 instance descriptions at title address
    /// `instances_va` (read on the GPU through `segments`, like the bottom-level structures they name).
    /// `layout` is the bottom levels' layout turned [`Layout::for_instances`]. An instance whose
    /// description, transform or bottom level cannot be used becomes a leaf with mask 0 and no bottom
    /// level (it can never be hit). Nothing is read back.
    ///
    /// # Safety
    /// As [`GpuBuilder::encode_build`]; `arena` holds the buffers `segments` points into.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_top(
        &mut self,
        cmd: Id,
        scratch: &BuilderScratch,
        segments: &Segments,
        arena: &[Id],
        instances_va: u64,
        count: u32,
        dest: Dest,
        layout: &Layout,
    ) -> Result<(Encoded, Sidecar), RtError> {
        self.sink = Some(cmd);
        // SAFETY: forwarded.
        let r =
            unsafe { self.top_inner(scratch, segments, arena, instances_va, count, dest, layout) };
        unsafe { self.end_shared() };
        self.sink = None;
        r
    }

    /// Encodes the flat exact top level over the instance descriptions at `instances_va`, at `dest`: the header
    /// and one instance node per instance in instance order (node k at `64 + leaf * k`), no sort, tree or boxes.
    /// The same bytes as [`GpuBuilder::encode_top`] for one instance; for more, the nodes are in the order the
    /// title's hit decode reads them in.
    ///
    /// # Safety
    /// As [`GpuBuilder::encode_top`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_top_flat(
        &mut self,
        cmd: Id,
        scratch: &BuilderScratch,
        segments: &Segments,
        arena: &[Id],
        instances_va: u64,
        count: u32,
        dest: Dest,
        layout: &Layout,
    ) -> Result<(Encoded, Sidecar), RtError> {
        self.sink = Some(cmd);
        // SAFETY: forwarded.
        let r = unsafe { self.top_flat_inner(scratch, segments, arena, instances_va, count, dest, layout) };
        // SAFETY: the encode is over; the shared encoder it opened is closed.
        unsafe { self.end_shared() };
        self.sink = None;
        r
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn top_flat_inner(
        &mut self,
        sc: &BuilderScratch,
        segments: &Segments,
        arena: &[Id],
        instances_va: u64,
        count: u32,
        dest: Dest,
        layout: &Layout,
    ) -> Result<(Encoded, Sidecar), RtError> {
        let req = TopReq { instances_va, count, dest };
        // SAFETY: forwarded.
        let (enc, mut sides) = unsafe { self.top_flat_batch_inner(sc, segments, arena, &[req], layout)? };
        Ok((enc, sides.pop().unwrap()))
    }

    /// The flat form of any number of top levels as one chain of four dispatches (item-aware kernels): each
    /// destination gets what [`GpuBuilder::encode_top_flat`] writes for it alone.
    unsafe fn top_flat_batch_inner(
        &mut self,
        sc: &BuilderScratch,
        segments: &Segments,
        _arena: &[Id],
        reqs: &[TopReq],
        layout: &Layout,
    ) -> Result<(Encoded, Vec<Sidecar>), RtError> {
        if !layout.instances || reqs.is_empty() || reqs.iter().any(|r| r.count == 0) {
            return Err(RtError::Unsupported("top levels need an instance layout and instances".into()));
        }
        let total: u64 = reqs.iter().map(|r| u64::from(r.count)).sum();
        if sc.inst.is_null() || u64::from(sc.triangles) < total || reqs.len() as u32 > sc.items {
            return Err(RtError::Unsupported("scratch without room for the instances".into()));
        }
        for r in reqs {
            Self::check_dest(layout, r.count, &r.dest)?;
        }
        let pipes = self.pipes;
        let (b, t) = (reqs.len() as u32, total as u32);
        // SAFETY: see `build_inner`.
        unsafe {
            let mut sidecars = Vec::new();
            let mut rows = Vec::new();
            for r in reqs {
                let order = self.alloc_order(r.count)?;
                sidecars.push(Sidecar { order, triangles: r.count });
                rows.push(ItemRow { n: r.count, dest: r.dest, src: r.instances_va, src_buffer: None, order });
            }
            let segs = shared_buffer(self.device, pairs_of(&segments.words()));
            let (table, _) = self.prepare(layout, &rows, sc, &[])?;
            let it = (table, 0u64);
            self.dispatch("init", pipes.init, [b, 0, 0, 0], &[(sc.ctrl, 0), (sc.cb, 0), (sc.itail, 0), (sc.ierr, 0)], u64::from(b), false)?;
            self.dispatch(
                "instances",
                pipes.inst_prep,
                [t, 0, 0, b],
                &[(segs, 0), it, (sc.inst, 0), (sc.pbox, 0), (sc.pvalid, 0)],
                total,
                false,
            )?;
            self.dispatch(
                "instances flat",
                pipes.inst_flat,
                [t, 0, 0, b],
                &[it, (sc.inst, 0), (sc.pbox, 0), (sc.pvalid, 0), (sc.cb, 0), (sc.ierr, 0)],
                total,
                false,
            )?;
            self.dispatch("instances flat header", pipes.inst_flat_hdr, [b, 0, 0, 0], &[it, (sc.cb, 0)], u64::from(b), false)?;
            Ok((
                Encoded {
                    items: table,
                    extra: vec![segs],
                    ns: reqs.iter().map(|r| r.count).collect(),
                    dests: reqs.iter().map(|r| r.dest).collect(),
                    layout: *layout,
                },
                sidecars,
            ))
        }
    }

    /// As [`GpuBuilder::encode_top_batch`], in the flat form (instance order).
    ///
    /// # Safety
    /// As [`GpuBuilder::encode_top_batch`].
    pub unsafe fn encode_top_flat_batch(
        &mut self,
        cmd: Id,
        scratch: &BuilderScratch,
        segments: &Segments,
        arena: &[Id],
        reqs: &[TopReq],
        layout: &Layout,
    ) -> Result<(Encoded, Vec<Sidecar>), RtError> {
        self.sink = Some(cmd);
        // SAFETY: forwarded.
        let r = unsafe { self.top_flat_batch_inner(scratch, segments, arena, reqs, layout) };
        // SAFETY: the encode is over; the shared encoder it opened is closed.
        unsafe { self.end_shared() };
        self.sink = None;
        r
    }

    /// [`GpuBuilder::build_top_batch`] in the flat form.
    ///
    /// # Safety
    /// As [`GpuBuilder::build_top_batch`].
    pub unsafe fn build_top_flat_batch(
        &mut self,
        segments: &Segments,
        arena: &[Id],
        reqs: &[TopReq],
        layout: &Layout,
    ) -> Result<Vec<Result<BuildInfo, RtError>>, RtError> {
        let total: u32 = reqs.iter().map(|r| r.count).sum();
        self.ensure(total.max(1), reqs.len() as u32, true)?;
        let sc = self.own.take().unwrap();
        // SAFETY: as in `sync_build`.
        unsafe {
            self.end_shared();
            self.sink = None;
            match self.top_flat_batch_inner(&sc, segments, arena, reqs, layout) {
                Ok((enc, _sides)) => {
                    let r = self.finish(&enc, &sc);
                    drop(enc);
                    self.own = Some(sc);
                    Ok(r)
                }
                Err(e) => {
                    if matches!(e, RtError::Timeout(_)) {
                        std::mem::forget(sc);
                    } else {
                        self.own = Some(sc);
                    }
                    Err(e)
                }
            }
        }
    }

    /// [`GpuBuilder::build_top`] with the flat form ([`GpuBuilder::encode_top_flat`]).
    ///
    /// # Safety
    /// As [`GpuBuilder::build_top`].
    pub unsafe fn build_top_flat(
        &mut self,
        segments: &Segments,
        arena: &[Id],
        instances_va: u64,
        count: u32,
        dest: Dest,
        layout: &Layout,
    ) -> Result<BuildInfo, RtError> {
        self.ensure(count.max(1), 1, true)?;
        let sc = self.own.take().unwrap();
        // SAFETY: as in `sync_build`.
        unsafe {
            self.end_shared();
            self.sink = None;
            match self.top_flat_inner(&sc, segments, arena, instances_va, count, dest, layout) {
                Ok((enc, _side)) => {
                    let r = self.finish(&enc, &sc).pop().unwrap();
                    drop(enc);
                    self.own = Some(sc);
                    r
                }
                Err(e) => {
                    if matches!(e, RtError::Timeout(_)) {
                        std::mem::forget(sc);
                    } else {
                        self.own = Some(sc);
                    }
                    Err(e)
                }
            }
        }
    }

    /// Encodes the exact top-level builds of `reqs` as one batch (one dispatch chain over all their instance lists)
    /// into `cmd`: each destination gets what [`GpuBuilder::encode_top`] would have written for it alone. One
    /// [`Sidecar`] per request.
    ///
    /// # Safety
    /// As [`GpuBuilder::encode_top`]; `scratch` has room for the instances of all of them and one item each.
    pub unsafe fn encode_top_batch(
        &mut self,
        cmd: Id,
        scratch: &BuilderScratch,
        segments: &Segments,
        arena: &[Id],
        reqs: &[TopReq],
        layout: &Layout,
    ) -> Result<(Encoded, Vec<Sidecar>), RtError> {
        self.sink = Some(cmd);
        // SAFETY: forwarded.
        let r = unsafe { self.top_batch_inner(scratch, segments, arena, reqs, layout) };
        // SAFETY: the encode is over; the shared encoder it opened is closed.
        unsafe { self.end_shared() };
        self.sink = None;
        r
    }

    unsafe fn top_batch_inner(
        &mut self,
        sc: &BuilderScratch,
        segments: &Segments,
        arena: &[Id],
        reqs: &[TopReq],
        layout: &Layout,
    ) -> Result<(Encoded, Vec<Sidecar>), RtError> {
        if !layout.instances || reqs.is_empty() || reqs.iter().any(|r| r.count == 0) {
            return Err(RtError::Unsupported(
                "top levels need an instance layout and instances".into(),
            ));
        }
        let total: u64 = reqs.iter().map(|r| u64::from(r.count)).sum();
        if sc.inst.is_null() || u64::from(sc.triangles) < total || reqs.len() as u32 > sc.items {
            return Err(RtError::Unsupported(
                "scratch without room for the instances".into(),
            ));
        }
        for r in reqs {
            Self::check_dest(layout, r.count, &r.dest)?;
        }
        // SAFETY: see `build_inner`.
        unsafe {
            let mut sidecars = Vec::new();
            let mut rows = Vec::new();
            for r in reqs {
                let order = self.alloc_order(r.count)?;
                sidecars.push(Sidecar {
                    order,
                    triangles: r.count,
                });
                rows.push(ItemRow {
                    n: r.count,
                    dest: r.dest,
                    src: r.instances_va,
                    src_buffer: None,
                    order,
                });
            }
            let segs = shared_buffer(self.device, pairs_of(&segments.words()));
            let (table, _) = self.prepare(layout, &rows, sc, arena)?;
            self.pipeline(
                sc,
                table,
                total as u32,
                reqs.len() as u32,
                None,
                Some((segs, 0, total as u32)),
            )?;
            Ok((
                Encoded {
                    items: table,
                    extra: vec![segs],
                    ns: reqs.iter().map(|r| r.count).collect(),
                    dests: reqs.iter().map(|r| r.dest).collect(),
                    layout: *layout,
                },
                sidecars,
            ))
        }
    }

    /// Builds `reqs` as one synchronous batch (the same as [`GpuBuilder::build_top`] of each, in one chain).
    ///
    /// # Safety
    /// As [`GpuBuilder::build_top`].
    pub unsafe fn build_top_batch(
        &mut self,
        segments: &Segments,
        arena: &[Id],
        reqs: &[TopReq],
        layout: &Layout,
    ) -> Result<Vec<Result<BuildInfo, RtError>>, RtError> {
        let total: u32 = reqs.iter().map(|r| r.count).sum();
        // Scratch with an item per request.
        self.ensure(total.max(1), reqs.len() as u32, true)?;
        let sc = self.own.take().unwrap();
        // SAFETY: as in `sync_build`.
        unsafe {
            self.end_shared();
            self.sink = None;
            match self.top_batch_inner(&sc, segments, arena, reqs, layout) {
                Ok((enc, _sides)) => {
                    let r = self.finish(&enc, &sc);
                    drop(enc);
                    self.own = Some(sc);
                    Ok(r)
                }
                Err(e) => {
                    if matches!(e, RtError::Timeout(_)) {
                        std::mem::forget(sc);
                    } else {
                        self.own = Some(sc);
                    }
                    Err(e)
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn top_inner(
        &mut self,
        sc: &BuilderScratch,
        segments: &Segments,
        arena: &[Id],
        instances_va: u64,
        count: u32,
        dest: Dest,
        layout: &Layout,
    ) -> Result<(Encoded, Sidecar), RtError> {
        if !layout.instances || count == 0 {
            return Err(RtError::Unsupported(
                "top level needs an instance layout and instances".into(),
            ));
        }
        if sc.inst.is_null() || sc.triangles < count {
            return Err(RtError::Unsupported(
                "scratch without room for instances".into(),
            ));
        }
        Self::check_dest(layout, count, &dest)?;
        // SAFETY: see `build_inner`.
        unsafe {
            let order = self.alloc_order(count)?;
            let sidecar = Sidecar {
                order,
                triangles: count,
            };
            let segs = shared_buffer(self.device, pairs_of(&segments.words()));
            let row = ItemRow {
                n: count,
                dest,
                src: instances_va,
                src_buffer: None,
                order,
            };
            let (table, _) = self.prepare(layout, &[row], sc, arena)?;
            self.pipeline(sc, table, count, 1, None, Some((segs, instances_va, count)))?;
            Ok((
                Encoded {
                    items: table,
                    extra: vec![segs],
                    ns: vec![count],
                    dests: vec![dest],
                    layout: *layout,
                },
                sidecar,
            ))
        }
    }

    /// After the command buffer of an encode completed: the outcome per item (box count, bytes used,
    /// the root) or the kernels' refusal.
    ///
    /// # Safety
    /// The command buffer has completed; `scratch` is the one it used.
    pub unsafe fn finish(
        &self,
        enc: &Encoded,
        scratch: &BuilderScratch,
    ) -> Vec<Result<BuildInfo, RtError>> {
        // SAFETY: shared buffers the GPU is done with.
        unsafe {
            let ierr = send!(scratch.ierr, c"contents"; -> *const u32);
            let ctrl = send!(scratch.ctrl, c"contents"; -> *const u32);
            (0..enc.ns.len())
                .map(|i| {
                    let e = *ierr.add(i);
                    if e != 0 {
                        return Err(RtError::Failed(format!("item {i} refused (bits {e})")));
                    }
                    if i == 0 && *ctrl.add(3) != 0 {
                        return Err(RtError::Failed(
                            "the wide tree is deeper than the level bound".into(),
                        ));
                    }
                    let n = enc.ns[i];
                    let it = send!(enc.items, c"contents"; -> *const u32).add(i * ITEM);
                    let (m, b16, box_base) = (*it.add(10), *it.add(14) != 0, *it.add(15));
                    let leaf = u64::from(enc.layout.leaf_bytes());
                    let d = enc.dests[i];
                    let dest = send!(d.buffer, c"contents"; -> *const u8).add(d.offset as usize);
                    Ok(BuildInfo {
                        triangles: n,
                        boxes: m,
                        used_bytes: if m > 0 {
                            u64::from(box_base) + u64::from(m) * if b16 { 64 } else { 128 }
                        } else {
                            64 + u64::from(n) * leaf
                        },
                        root: *(dest.add(48) as *const u32),
                        box16: b16,
                    })
                })
                .collect()
        }
    }

    /// After the command buffer of an [`GpuBuilder::encode_refit`] completed: per item, whether a
    /// store was refused.
    ///
    /// # Safety
    /// As [`GpuBuilder::finish`].
    pub unsafe fn finish_refit(
        &self,
        enc: &Encoded,
        scratch: &BuilderScratch,
    ) -> Vec<Result<(), RtError>> {
        // SAFETY: shared buffer the GPU is done with.
        unsafe {
            let e = send!(scratch.rerr, c"contents"; -> *const u32);
            (0..enc.ns.len())
                .map(|i| {
                    if *e.add(i) != 0 {
                        Err(RtError::Failed(format!(
                            "refit item {i} refused (bits {})",
                            *e.add(i)
                        )))
                    } else {
                        Ok(())
                    }
                })
                .collect()
        }
    }

    // ------------------------------------------------------------ synchronous form

    fn ensure(&mut self, t: u32, b: u32, instances: bool) -> Result<(), RtError> {
        if self
            .own
            .as_ref()
            .is_some_and(|s| s.triangles >= t && s.items >= b)
            && (!instances || self.own_has_inst())
        {
            return Ok(());
        }
        let cap = t.max(1024).next_power_of_two().min(MAX_TRIANGLES);
        let bcap = b.max(64).next_power_of_two();
        self.own = None;
        // SAFETY: device is live.
        self.own = Some(unsafe { BuilderScratch::new(self.device, cap, bcap, instances) }?);
        Ok(())
    }

    fn own_has_inst(&self) -> bool {
        self.own.as_ref().is_some_and(|s| {
            // SAFETY: a live buffer's length.
            unsafe { send!(s.inst, c"length"; -> u64) >= u64::from(s.triangles) * 128 }
        })
    }

    /// Builds many bottom levels at once, synchronously and in budgeted chunks. One result per item;
    /// an item that fails the host checks fails alone, a GPU failure fails the batch.
    ///
    /// # Safety
    /// Destinations and flats are live and unused by others meanwhile.
    pub unsafe fn build_batch(
        &mut self,
        items: &[BuildItem],
        layout: &Layout,
    ) -> Vec<Result<(BuildInfo, Sidecar), RtError>> {
        let mut out: Vec<Option<Result<(BuildInfo, Sidecar), RtError>>> =
            (0..items.len()).map(|_| None).collect();
        let mut ok: Vec<usize> = Vec::new();
        for (i, it) in items.iter().enumerate() {
            match Self::check_dest(layout, it.flat.count, &it.dest) {
                Ok(()) => ok.push(i),
                Err(e) => out[i] = Some(Err(e)),
            }
        }
        // Sub-batches: at most BATCH_LEAVES leaves and BATCH_ITEMS builds each.
        let mut at = 0;
        while at < ok.len() {
            let (mut end, mut t) = (at, 0u32);
            while end < ok.len()
                && end - at < BATCH_ITEMS
                && (end == at || t + items[ok[end]].flat.count <= BATCH_LEAVES)
            {
                t += items[ok[end]].flat.count;
                end += 1;
            }
            let group: Vec<&BuildItem> = ok[at..end].iter().map(|&i| &items[i]).collect();
            let sub: Vec<BuildItem> = group
                .iter()
                .map(|g| BuildItem {
                    flat: g.flat,
                    dest: g.dest,
                })
                .collect();
            // SAFETY: the caller's contract.
            let res = unsafe { self.sync_build(&sub, layout, t) };
            match res {
                Ok(v) => {
                    for (k, r) in v.into_iter().enumerate() {
                        out[ok[at + k]] = Some(r);
                    }
                }
                Err(e) => {
                    for k in at..end {
                        out[ok[k]] = Some(Err(RtError::Failed(format!("{e:?}"))));
                    }
                }
            }
            at = end;
        }
        out.into_iter().map(|o| o.unwrap()).collect()
    }

    unsafe fn sync_build(
        &mut self,
        items: &[BuildItem],
        layout: &Layout,
        t: u32,
    ) -> Result<Vec<Result<(BuildInfo, Sidecar), RtError>>, RtError> {
        self.ensure(t.max(1), items.len() as u32, false)?;
        let sc = self.own.take().unwrap();
        // SAFETY: the scratch is ours; on a timeout it is leaked, not released.
        unsafe {
            unsafe { self.end_shared() };
            self.sink = None;
            match self.build_inner(&sc, items, layout) {
                Ok((enc, sidecars)) => {
                    let infos = self.finish(&enc, &sc);
                    drop(enc);
                    self.own = Some(sc);
                    Ok(infos
                        .into_iter()
                        .zip(sidecars)
                        .map(|(r, s)| r.map(|i| (i, s)))
                        .collect())
                }
                Err(e) => {
                    if matches!(e, RtError::Timeout(_)) {
                        std::mem::forget(sc);
                    } else {
                        self.own = Some(sc);
                    }
                    Err(e)
                }
            }
        }
    }

    /// Builds one bottom level (a batch of one).
    ///
    /// # Safety
    /// `dest.buffer` is a live buffer with at least `offset + size` bytes, nothing else uses it meanwhile.
    pub unsafe fn build_bottom_with(
        &mut self,
        flat: &Flat,
        dest: Dest,
        layout: &Layout,
    ) -> Result<(BuildInfo, Sidecar), RtError> {
        // SAFETY: forwarded.
        unsafe { self.build_batch(&[BuildItem { flat, dest }], layout) }
            .pop()
            .unwrap()
    }

    /// [`GpuBuilder::build_bottom_with`] for the default layout of `format`.
    ///
    /// # Safety
    /// As [`GpuBuilder::build_bottom_with`].
    pub unsafe fn build_bottom(
        &mut self,
        flat: &Flat,
        dest: Dest,
        format: Format,
    ) -> Result<(BuildInfo, Sidecar), RtError> {
        let layout = Layout::from_format(format)?;
        // SAFETY: forwarded.
        unsafe { self.build_bottom_with(flat, dest, &layout) }
    }

    /// Refits many structures at once, synchronously.
    ///
    /// # Safety
    /// As [`GpuBuilder::build_batch`].
    pub unsafe fn refit_batch(
        &mut self,
        items: &[RefitItem],
        layout: &Layout,
    ) -> Result<(), RtError> {
        let mut at = 0;
        while at < items.len() {
            let (mut end, mut t) = (at, 0u32);
            while end < items.len()
                && end - at < BATCH_ITEMS
                && (end == at || t + items[end].moved.count <= BATCH_LEAVES)
            {
                t += items[end].moved.count;
                end += 1;
            }
            self.ensure(t.max(1), (end - at) as u32, false)?;
            let sc = self.own.take().unwrap();
            // SAFETY: as in `sync_build`.
            unsafe {
                unsafe { self.end_shared() };
                self.sink = None;
                match self.refit_inner(&sc, &items[at..end], layout) {
                    Ok(enc) => {
                        let ierr = send!(sc.rerr, c"contents"; -> *const u32);
                        let bad = (0..end - at).find(|&i| *ierr.add(i) != 0);
                        drop(enc);
                        self.own = Some(sc);
                        if let Some(i) = bad {
                            return Err(RtError::Failed(format!(
                                "refit of item {} refused",
                                at + i
                            )));
                        }
                    }
                    Err(e) => {
                        if matches!(e, RtError::Timeout(_)) {
                            std::mem::forget(sc);
                        } else {
                            self.own = Some(sc);
                        }
                        return Err(e);
                    }
                }
            }
            at = end;
        }
        Ok(())
    }

    /// Refits one structure.
    ///
    /// # Safety
    /// As [`GpuBuilder::build_bottom`].
    pub unsafe fn refit_bottom(
        &mut self,
        moved: &Flat,
        dest: Dest,
        sidecar: &Sidecar,
        format: Format,
    ) -> Result<(), RtError> {
        let layout = Layout::from_format(format)?;
        // SAFETY: forwarded.
        unsafe {
            self.refit_batch(
                &[RefitItem {
                    moved,
                    dest,
                    sidecar,
                }],
                &layout,
            )
        }
    }

    /// Builds a top level synchronously (see [`GpuBuilder::encode_top`]).
    ///
    /// # Safety
    /// As [`GpuBuilder::encode_top`].
    pub unsafe fn build_top(
        &mut self,
        segments: &Segments,
        arena: &[Id],
        instances_va: u64,
        count: u32,
        dest: Dest,
        layout: &Layout,
    ) -> Result<BuildInfo, RtError> {
        self.ensure(count.max(1), 1, true)?;
        let sc = self.own.take().unwrap();
        // SAFETY: as in `sync_build`.
        unsafe {
            unsafe { self.end_shared() };
            self.sink = None;
            match self.top_inner(&sc, segments, arena, instances_va, count, dest, layout) {
                Ok((enc, _side)) => {
                    let r = self.finish(&enc, &sc).pop().unwrap();
                    drop(enc);
                    self.own = Some(sc);
                    r
                }
                Err(e) => {
                    if matches!(e, RtError::Timeout(_)) {
                        std::mem::forget(sc);
                    } else {
                        self.own = Some(sc);
                    }
                    Err(e)
                }
            }
        }
    }
}

/// Leaves and builds one synchronous sub-batch takes at most.
const BATCH_LEAVES: u32 = 1 << 21;
const BATCH_ITEMS: usize = 8192;

/// One top-level build of a batch (`GpuBuilder::encode_top_batch`): the title's instance array and the destination.
#[derive(Clone, Copy)]
pub struct TopReq {
    pub instances_va: u64,
    pub count: u32,
    pub dest: Dest,
}

struct ItemRow {
    n: u32,
    dest: Dest,
    /// Flat triangle address (build, refit) or the instance array's title address (top level).
    src: u64,
    src_buffer: Option<Id>,
    order: Id,
}
