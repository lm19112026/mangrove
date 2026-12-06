// MVFG's kernels (`crate::mvfg`), as MSL source: the layer's own frame
// generation from the title's motion vectors and depth, ported from larp's
// `mvfg.hlsl` (cs_5_1, one source per pass there; here one kernel per pass).
// `build.rs` compiles them with Apple's Metal compiler into `mvfg.metallib`
// (included by `mvfg.rs`); the source lives in a Rust file because the
// repository's asset policy has no `.metal`.
//
// Convention (larp's, unchanged): motion vectors in render pixels after the
// title's scale, pointing from frame B (the newer, t = 1) to frame A (the
// older, t = 0): A(p + m(p)) = B(p). Depth is kept as rz, 1 at the near
// plane and 0 at the far one, so "farther" is "smaller" in every comparison.
// The inputs are the upscaling's snapshots (`framegen::encode_pack`): per
// render pixel, xy = the motion in UV units after the title's scale and
// z = the nearness (depth_reversed already folded in), which is what makes
// the vectors' scale to render pixels the render size itself and rz the
// snapshot's `.z` — larp's `vscale` and `depth_inverted` need no arguments
// here.
//
// passes (larp's PASS numbers): 1 prep (B's motion dilated by nearest depth),
// 0 clear (keys and level 0, before each generated frame), 2 scatter keys
// (B's texels to time t, 2x2 footprint, the nearest wins), 3 scatter motion
// (the winners), 4 pyramid down (farthest valid child), 5 pyramid up (holes
// take the parent), 6 resolve at the picture's size; 7 the title's interface
// put back over a frame generated from pictures without it (unwired here:
// the present's UI composite does that work — see `crate::mvfg`).
//
// Bindings, one layout for every kernel (the encoders bind them all before
// each dispatch, as larp's descriptor table does): buffer(0) the arguments,
// buffer(1) the scatter keys; texture(0) frame A, (1) frame B, (2) the
// snapshot B, (3) the snapshot A, (4) the dilated motion, (5)-(11) the
// seven pyramid levels, (12) the output. A kernel that declares a binding
// it does not use costs nothing; one left unbound reads nothing.

/// The kernels' MSL.
pub const MVFG_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;

struct MvfgArgs {
    uint2 rsz;      // the size of B's motion and depth in use (render pixels)
    uint2 rszA;     // A's
    uint2 osz;      // the picture's size
    float t;        // this generated frame's time, 0 (A) to 1 (B)
    uint level;     // passes down and up: the finer level of the two
    uint flags;
    float nearp;    // the near and far plane distances
    float farp;
    uint pad0;
};

// flags (larp's; F_DEPTH_INVERTED has no bit: the snapshots carry the
// nearness already)
constant uint F_HDR = 2u;         // the picture is linear HDR, not display-encoded
constant uint F_SHOW_B = 4u;      // no history (first frame, reset): the generated frame is B
constant uint F_NOGAP = 8u;
constant uint F_NOEDGE = 16u;
constant uint F_NOSHADE = 32u;
constant uint F_NOCORE = 64u;
constant uint F_NOBOTH = 128u;
constant uint F_MVFLIP = 256u;    // the title's vectors point the other way
constant uint F_NOFRINGE = 0x80000000u;

constexpr sampler linear_clamp(coord::normalized, filter::linear, address::clamp_to_edge);

// The nearness as an `rz` (1 near, 0 far): the snapshot's `.z` already is
// one (the pack folds the title's depth order in).
static float rz_of(texture2d<float, access::read> snap, int2 q, uint2 rsz) {
    return snap.read(uint2(clamp(q, int2(0), int2(rsz) - 1))).z;
}

// The motion at `q`, in render pixels after the title's scale (the snapshot
// holds it in UV units: the scale to render pixels is the render size).
static float2 mv_of(texture2d<float, access::read> snap, int2 q, uint2 rsz, constant MvfgArgs &a) {
    const float2 m = snap.read(uint2(clamp(q, int2(0), int2(rsz) - 1))).xy * float2(rsz);
    return (a.flags & F_MVFLIP) != 0u ? -m : m;
}

static float meters(float rz, constant MvfgArgs &a) {
    const float n = min(a.nearp, a.farp), f = max(a.nearp, a.farp);
    const float far_inf = n / max(rz, 1e-9);
    const float finite = n * f / (n + max(rz, 0.0) * (f - n));
    return rz <= 0.0 ? 1e5 : ((f > 1e6 || f <= n) ? far_inf : finite);
}

// ---------------- prep: dilate B's motion by nearest depth ----------------
kernel void mvfg_prep(texture2d<float, access::read> snapB [[texture(2)]],
                      texture2d<float, access::write> dil [[texture(4)]],
                      constant MvfgArgs &a [[buffer(0)]],
                      uint2 id [[thread_position_in_grid]]) {
    const int2 o = int2(id);
    if (o.x >= int(a.rsz.x) || o.y >= int(a.rsz.y))
        return;
    float bd = -1.0;
    float2 bm = float2(0.0, 0.0);
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx)
        {
            const int2 q = o + int2(dx, dy);
            const float d = rz_of(snapB, q, a.rsz);
            if (d > bd)
            {
                bd = d;
                bm = mv_of(snapB, q, a.rsz, a);
            }
        }
    // An object's edge texels carry a mix of its motion and the background's; they scattered half-way into the gap
    // beside it as a streak in the object's color. Where something clearly farther is within 2 texels, take, of the
    // texels about as near as the nearest, the one whose motion differs most from that farther thing's.
    if (bd > 0.0 && (a.flags & F_NOEDGE) == 0u)
    {
        constexpr int2 DIRS[8] = { int2(1, 0), int2(1, 1), int2(0, 1), int2(-1, 1), int2(-1, 0), int2(-1, -1), int2(0, -1), int2(1, -1) };
        float2 ms[17];
        float ds[17];
        float fd = 1e30;
        float2 fm = float2(0.0, 0.0);
        for (int i = 0; i < 17; ++i)
        {
            const int2 q = o + (i == 0 ? int2(0, 0) : DIRS[(i - 1) & 7] * (1 + ((i - 1) >> 3)));
            ms[i] = mv_of(snapB, q, a.rsz, a);
            ds[i] = rz_of(snapB, q, a.rsz);
            if (i > 0 && max(ds[i], 0.0) < fd)
            {
                fd = max(ds[i], 0.0);
                fm = ms[i];
            }
        }
        const float zn = meters(bd, a), zf = meters(fd, a);
        if (zf > zn * 1.2 + 0.1)
        {
            float best = -1.0;
            for (int j = 0; j < 17; ++j)
                if (ds[j] > bd * 0.9)
                {
                    const float e = length(ms[j] - fm);
                    if (e > best)
                    {
                        best = e;
                        bm = ms[j];
                    }
                }
        }
    }
    dil.write(float4(bm, max(bd, 0.0), 1.0), uint2(o));
}

// ---------------- clear: keys and level 0 ----------------
kernel void mvfg_clear(device atomic_uint *keys [[buffer(1)]],
                       texture2d<float, access::write> lvl0 [[texture(5)]],
                       constant MvfgArgs &a [[buffer(0)]],
                       uint2 id [[thread_position_in_grid]]) {
    const int2 o = int2(id);
    if (o.x >= int(a.rsz.x) || o.y >= int(a.rsz.y))
        return;
    atomic_store_explicit(&keys[uint(o.y) * a.rsz.x + uint(o.x)], 0u, memory_order_relaxed);
    lvl0.write(float4(0.0, 0.0, 0.0, 0.0), uint2(o));
}

// B's texel at `pos`, splatted over the 2x2 pixels it covers: the nearest
// wins a place, by the key (a depth bucket ordered as the nearness is, then
// the slower texel).
static void splat_key(float2 pos, uint key, device atomic_uint *keys, uint2 rsz) {
    const int2 f = int2(floor(pos));
    for (int j = 0; j < 4; ++j)
    {
        const int2 q = f + int2(j & 1, j >> 1);
        if (q.x < 0 || q.y < 0 || q.x >= int(rsz.x) || q.y >= int(rsz.y))
            continue;
        atomic_fetch_max_explicit(&keys[uint(q.y) * rsz.x + uint(q.x)], key, memory_order_relaxed);
    }
}

// The nearest texel wins a place, but depth is B's, and the road just behind
// a car has come nearer since the time being generated: depths within 20 %
// tie (log steps), and of those the slower texel wins - what stands still on
// screen is what was in front.
static uint key_of_motion(float4 v) {
    uint key = 1u; // the sky (depth 0) still counts
    if (v.z > 0.0)
    {
        const int q = max(int(floor((log2(v.z) + 40.0) * 3.8018)), 0); // 1 / log2(1.2)
        key = ((uint(q) << 8) | uint(255 - min(int(length(v.xy)), 255))) + 1u;
    }
    return key;
}

// ---------------- scatter keys: B's texels to their place at time t ----------------
kernel void mvfg_keys(texture2d<float, access::read> dil [[texture(4)]],
                      device atomic_uint *keys [[buffer(1)]],
                      constant MvfgArgs &a [[buffer(0)]],
                      uint2 id [[thread_position_in_grid]]) {
    const int2 o = int2(id);
    if (o.x >= int(a.rsz.x) || o.y >= int(a.rsz.y))
        return;
    const float4 v = dil.read(uint2(o));
    if (v.w < 0.5)
        return;
    splat_key(float2(o) + (1.0 - a.t) * v.xy, key_of_motion(v), keys, a.rsz);
}

// ---------------- scatter motion: the winners ----------------
kernel void mvfg_scatter(texture2d<float, access::read> dil [[texture(4)]],
                         device const uint *keys [[buffer(1)]],
                         texture2d<float, access::write> lvl0 [[texture(5)]],
                         constant MvfgArgs &a [[buffer(0)]],
                         uint2 id [[thread_position_in_grid]]) {
    const int2 o = int2(id);
    if (o.x >= int(a.rsz.x) || o.y >= int(a.rsz.y))
        return;
    const float4 v = dil.read(uint2(o));
    if (v.w < 0.5)
        return;
    const uint key = key_of_motion(v);
    const int2 f = int2(floor(float2(o) + (1.0 - a.t) * v.xy));
    for (int j = 0; j < 4; ++j)
    {
        const int2 q = f + int2(j & 1, j >> 1);
        if (q.x < 0 || q.y < 0 || q.x >= int(a.rsz.x) || q.y >= int(a.rsz.y))
            continue;
        if (keys[uint(q.y) * a.rsz.x + uint(q.x)] == key)
            lvl0.write(v, uint2(q));
    }
}

// ---------------- pyramid down: each cell = its farthest valid child ----------------
kernel void mvfg_down(texture2d<float, access::read_write> lvl0 [[texture(5)]],
                      texture2d<float, access::read_write> lvl1 [[texture(6)]],
                      texture2d<float, access::read_write> lvl2 [[texture(7)]],
                      texture2d<float, access::read_write> lvl3 [[texture(8)]],
                      texture2d<float, access::read_write> lvl4 [[texture(9)]],
                      texture2d<float, access::read_write> lvl5 [[texture(10)]],
                      texture2d<float, access::read_write> lvl6 [[texture(11)]],
                      constant MvfgArgs &a [[buffer(0)]],
                      uint2 id [[thread_position_in_grid]]) {
    texture2d<float, access::read_write> src, dst;
    switch (a.level)
    {
        case 0: src = lvl0; dst = lvl1; break;
        case 1: src = lvl1; dst = lvl2; break;
        case 2: src = lvl2; dst = lvl3; break;
        case 3: src = lvl3; dst = lvl4; break;
        case 4: src = lvl4; dst = lvl5; break;
        default: src = lvl5; dst = lvl6; break;
    }
    const uint sw = src.get_width(), sh = src.get_height();
    const uint dw = dst.get_width(), dh = dst.get_height();
    const int2 o = int2(id);
    if (o.x >= int(dw) || o.y >= int(dh))
        return;
    float4 best = float4(0.0, 0.0, 0.0, 0.0);
    float bd = 1e30;
    for (int j = 0; j < 4; ++j)
    {
        const int2 q = o * 2 + int2(j & 1, j >> 1);
        if (q.x >= int(sw) || q.y >= int(sh))
            continue;
        const float4 v = src.read(uint2(q));
        if (v.w > 0.5 && v.z < bd)
        {
            bd = v.z;
            best = v;
        }
    }
    dst.write(best, uint2(o));
}

// ---------------- pyramid up: a hole takes its parent ----------------
kernel void mvfg_up(texture2d<float, access::read_write> lvl0 [[texture(5)]],
                    texture2d<float, access::read_write> lvl1 [[texture(6)]],
                    texture2d<float, access::read_write> lvl2 [[texture(7)]],
                    texture2d<float, access::read_write> lvl3 [[texture(8)]],
                    texture2d<float, access::read_write> lvl4 [[texture(9)]],
                    texture2d<float, access::read_write> lvl5 [[texture(10)]],
                    texture2d<float, access::read_write> lvl6 [[texture(11)]],
                    constant MvfgArgs &a [[buffer(0)]],
                    uint2 id [[thread_position_in_grid]]) {
    texture2d<float, access::read_write> fine, parent;
    switch (a.level)
    {
        case 0: fine = lvl0; parent = lvl1; break;
        case 1: fine = lvl1; parent = lvl2; break;
        case 2: fine = lvl2; parent = lvl3; break;
        case 3: fine = lvl3; parent = lvl4; break;
        case 4: fine = lvl4; parent = lvl5; break;
        default: fine = lvl5; parent = lvl6; break;
    }
    const uint fw = fine.get_width(), fh = fine.get_height();
    const uint pw = parent.get_width(), ph = parent.get_height();
    const int2 o = int2(id);
    if (o.x >= int(fw) || o.y >= int(fh))
        return;
    if (fine.read(uint2(o)).w > 0.5)
        return;
    const float4 p = parent.read(uint2(min(o / 2, int2(int(pw), int(ph)) - 1)));
    if (p.w > 0.5)
        fine.write(float4(p.xyz, 1.0), uint2(o));
}

// ---------------- resolve: the generated frame at time t ----------------
// Colors are worked on in "8-bit units", 0..255 of a display encoding (as
// stored for the title's 8-bit pictures, PQ for a linear HDR one), so every
// threshold means what it meant on the PS5.
static float3 pq_encode(float3 lin)
{
    const float3 y = pow(max(lin * (80.0 / 10000.0), 0.0), 0.1593017578);
    return pow((0.8359375 + 18.8515625 * y) / (1.0 + 18.6875 * y), 78.84375);
}
static float3 pq_decode(float3 e)
{
    const float3 p = pow(max(e, 0.0), 1.0 / 78.84375);
    return pow(max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578) * (10000.0 / 80.0);
}
static float4 enc(float4 c, constant MvfgArgs &a) { return (a.flags & F_HDR) != 0u ? float4(pq_encode(c.rgb) * 255.0, c.a) : c * 255.0; }
static float4 fetch(texture2d<float, access::sample> s, int2 q, constant MvfgArgs &a) { return enc(s.read(uint2(clamp(q, int2(0), int2(a.osz) - 1))), a); }
static float4 bilinear(texture2d<float, access::sample> s, float2 q, constant MvfgArgs &a) { return enc(s.sample(linear_clamp, q / float2(a.osz), 0.0), a); }
static float3 lp5(texture2d<float, access::sample> s, float2 q, constant MvfgArgs &a)
{
    const int2 c = int2(q);
    float3 acc = float3(0.0, 0.0, 0.0);
    for (int k = 0; k < 5; ++k)
    {
        const int2 off = k == 0 ? int2(0, 0) : int2((k & 1) != 0 ? 8 : -8, k > 2 ? 8 : -8);
        acc += fetch(s, c + off, a).rgb;
    }
    return acc / 5.0;
}
static float4 out_of(float3 c, float al, constant MvfgArgs &a)
{
    if ((a.flags & F_HDR) != 0u)
        return float4(pq_decode(c / 255.0), al);
    return float4(clamp(c / 255.0, 0.0, 1.0), al / 255.0);
}
// is a texel next to this one clearly nearer than zP? (a background sample taken right beside something nearer
// carries its color: soft edges)
static bool near_edge(bool inA_, int2 q, float zP,
                      texture2d<float, access::read> snapA, texture2d<float, access::read> snapB,
                      constant MvfgArgs &a)
{
    for (int k = 0; k < 4; ++k)
    {
        const int2 n = q + (k == 0 ? int2(1, 0) : k == 1 ? int2(-1, 0) : k == 2 ? int2(0, 1) : int2(0, -1));
        if (meters(inA_ ? rz_of(snapA, n, a.rszA) : rz_of(snapB, n, a.rsz), a) < zP * 0.8 - 0.1)
            return true;
    }
    return false;
}

kernel void mvfg_resolve(texture2d<float, access::sample> frameA [[texture(0)]],
                         texture2d<float, access::sample> frameB [[texture(1)]],
                         texture2d<float, access::read> snapB [[texture(2)]],
                         texture2d<float, access::read> snapA [[texture(3)]],
                         texture2d<float, access::read> lvl0 [[texture(5)]],
                         device const uint *keys [[buffer(1)]],
                         texture2d<float, access::write> outImg [[texture(12)]],
                         constant MvfgArgs &a [[buffer(0)]],
                         uint2 id [[thread_position_in_grid]]) {
    const int2 p = int2(id);
    if (p.x >= int(a.osz.x) || p.y >= int(a.osz.y))
        return;
    if ((a.flags & F_SHOW_B) != 0u)
    {
        outImg.write(frameB.read(uint2(p)), uint2(p));
        return;
    }
    const float2 sc = float2(a.osz) / float2(a.rsz);
    const float2 scA = float2(a.osz) / float2(a.rszA);
    const int2 r = clamp(int2(float2(p) / sc), int2(0, 0), int2(a.rsz) - 1);
    float4 v = lvl0.read(uint2(r));
    // no motion found at any pyramid level (a band wider than the coarsest cell where the scene enters the frame while
    // turning): B's own motion here
    if (v.w < 0.5)
        v = float4(mv_of(snapB, r, a.rsz, a), rz_of(snapB, r, a.rsz), 1.0);
    const bool hole = keys[uint(r.y) * a.rsz.x + uint(r.x)] == 0u;
    // A gap because B's part has left the frame, not because something covers it (at speed: a line and a box along the
    // bottom and right): B's own motion continued past the frame edge, followed back to the last place inside the frame.
    bool offB = false;
    if (hole && (a.flags & F_NOCORE) == 0u)
    {
        float2 M = v.xy;
        const float2 pr = (float2(p) + 0.5) / sc, rlim = float2(a.rsz);
        for (int it = 0; it < 4 && !offB; ++it)
        {
            const float2 d = (1.0 - a.t) * M;
            float2 q = pr - d;
            const bool out_ = !(all(q >= float2(0.0, 0.0)) && all(q < rlim));
            if (out_)
            {
                float s = 1.0;
                if (q.x < 0.5)
                    s = min(s, (pr.x - 0.5) / max(d.x, 1e-3));
                if (q.x > rlim.x - 0.5)
                    s = min(s, (pr.x - (rlim.x - 0.5)) / min(d.x, -1e-3));
                if (q.y < 0.5)
                    s = min(s, (pr.y - 0.5) / max(d.y, 1e-3));
                if (q.y > rlim.y - 0.5)
                    s = min(s, (pr.y - (rlim.y - 0.5)) / min(d.y, -1e-3));
                q = pr - max(s, 0.0) * d;
            }
            const int2 iq = clamp(int2(q), int2(0, 0), int2(a.rsz) - 1);
            const float2 n = mv_of(snapB, iq, a.rsz, a);
            if (out_ && length(n - M) < 0.25 * length(M) + 2.0)
            {
                offB = true;
                v.xyz = float3(n, rz_of(snapB, iq, a.rsz));
            }
            M = n;
        }
    }
    // A gap (nothing of B lands here: it was hidden in B, so it is background). The pyramid's fill often hands it the
    // motion of the object that left, a block-shaped ghost beside the character on camera turns. Candidates: that fill,
    // then A's own motion followed to this place; a candidate is valid when A, where it lands, moves the way it
    // assumes; of the valid ones the farthest wins.
    if (hole && !offB && (a.flags & F_NOGAP) == 0u)
    {
        float2 cm = v.xy;
        float3 best = v.xyz, near_ = v.xyz;
        float best_z = -1.0, near_r = 1e30;
        for (int it = 0; it < 5; ++it)
        {
            const float2 q = ((float2(p) + 0.5) / sc + a.t * cm) * (sc / scA);
            const bool in_ = all(q >= float2(0.0, 0.0)) && all(q < float2(a.rszA));
            const int2 iq = clamp(int2(q), int2(0, 0), int2(a.rszA) - 1);
            const float2 am = mv_of(snapA, iq, a.rszA, a);
            const float ad = rz_of(snapA, iq, a.rszA);
            const float rr = length(am - cm);
            if (in_ && rr < near_r)
            {
                near_r = rr;
                near_ = float3(cm, ad);
            }
            if (in_ && rr < max(2.0, 0.25 * length(cm)) && meters(ad, a) > best_z)
            {
                best_z = meters(ad, a);
                best = float3(cm, ad);
            }
            cm = am;
        }
        v.xyz = best_z >= 0.0 ? best : near_;
    }
    const float2 m = v.xy * sc;
    const float2 c = float2(p) + 0.5;
    const float2 qA = c + a.t * m;
    const float2 qB = c - (1.0 - a.t) * m;
    const float4 cA = bilinear(frameA, qA, a);
    const float4 cB = bilinear(frameB, qB, a);
    const float2 lim = float2(a.osz);
    const bool inA = all(qA >= float2(0.0, 0.0)) && all(qA < lim);
    const bool inB = all(qB >= float2(0.0, 0.0)) && all(qB < lim);
    bool visA = inA;
    float softA = 1.0; // A's share, lowered step by step as A's own motion disagrees (a hard switch showed as outlines)
    float2 mA_land = float2(1e4, 1e4); // A's own motion where the A sample lands (unknown: huge)
    const bool visB0 = !hole && inB;
    if (visA)
    {
        // is the point hidden in A by something nearer, or did A show something much farther there?
        const int2 ra = clamp(int2(qA / scA), int2(0, 0), int2(a.rszA) - 1);
        mA_land = mv_of(snapA, ra, a.rszA, a);
        const float zA = meters(rz_of(snapA, ra, a.rszA), a), zP = meters(v.z, a);
        // the far limit grows with the motion: a road rushing at the camera is 2-3 m farther in A than in B
        const float far_k = (a.flags & F_NOCORE) == 0u ? length(m) / 150.0 : 0.0;
        visA = zA > zP * 0.97 - 0.05 && zA < zP * (1.3 + far_k) + 1.0;
        // a car's bumper and the road under it are almost equally far: compare A's own motion there too
        if (visA && visB0)
        {
            const float lim_m = max(4.0, 0.6 * length(v.xy));
            softA = 1.0 - clamp((length(mA_land - v.xy) - lim_m) / (0.5 * lim_m), 0.0, 1.0);
        }
    }
    const float dA0 = rz_of(snapA, int2(float2(p) / scA), a.rszA);
    bool visB = visB0;
    // the character's outline as a hairline in the sky on both sides on camera turns: one sample lands right beside
    // the character in its frame and carries the soft edge; the other frame has a clean sample: use that one alone
    if (visA && visB && (a.flags & F_NOFRINGE) == 0u)
    {
        const float zE = meters(v.z, a);
        const bool eA = near_edge(true, int2(qA / scA), zE, snapA, snapB, a);
        const bool eB = near_edge(false, int2(qB / sc), zE, snapA, snapB, a);
        if (eA && !eB)
            visA = false;
        else if (eB && !eA)
            visB = false;
    }
    // near the edge of the frame a sample fades out, so the line where one frame stops having the scene does not show
    const float few = (a.flags & F_NOCORE) == 0u ? 200.0 : 48.0;
    const float fA = clamp(min(min(qA.x, lim.x - qA.x), min(qA.y, lim.y - qA.y)) / few, 0.0, 1.0);
    const float fB = clamp(min(min(qB.x, lim.x - qB.x), min(qB.y, lim.y - qB.y)) / few, 0.0, 1.0);
    const float shA = visA ? (1.0 - a.t) * softA * max(fA, 0.02) : 0.0;
    const float shB = visB ? a.t * max(fB, 0.02) : 0.0;
    // neither usable: if only one of the two samples is inside the frame, take that one
    const float wNone = inA != inB ? (inA ? 1.0 : 0.0) : 1.0 - a.t;
    const float wA = (shA + shB) > 0.0 ? shA / (shA + shB) : wNone;
    float4 o = cA * wA + cB * (1.0 - wA);
    const float4 a0 = fetch(frameA, p, a), b0 = fetch(frameB, p, a);
    const float3 dd = abs(a0.rgb - b0.rgb);
    const float du = max(dd.r, max(dd.g, dd.b));
    // Shading that stays in place on screen while the ground under it moves (the car's shadow, its contact strip): the
    // title's motion is the ground's, so the warp carries lit road into the shadow and the dark strip down the road.
    // Where only one frame gives the sample, or the two disagree, and the same place is about equally bright in both
    // real frames, take that place itself.
    if ((a.flags & F_NOSHADE) == 0u)
    {
        bool want = false;
        float kdis = 1.0;
        if (visA && visB && wA > 0.05 && wA < 0.95 && (a.flags & (F_NOCORE | F_NOBOTH)) == 0u)
        {
            const float3 dw3 = abs(cA.rgb - cB.rgb);
            kdis = clamp((max(dw3.r, max(dw3.g, dw3.b)) - 10.0) / 10.0, 0.0, 1.0);
            if (min(fA, fB) < 1.0)
                kdis = max(kdis, clamp((abs(wA - 0.5) * 2.0 - 0.1) / 0.8, 0.0, 1.0));
            want = kdis > 0.0;
        }
        else if (wA <= 0.05 && !hole && inA && inB)
            want = length(mA_land) * sc.x < 16.0;
        else if (wA >= 0.95 && hole && inA)
        {
            want = !inB;
            if (inB)
            {
                const float2 mBq = mv_of(snapB, int2(qB / sc), a.rsz, a);
                want = length(mBq - v.xy) < 0.35 * length(v.xy) + 2.0;
                // B moves faster there than the guess: followed with B's own motion, this place is past the frame edge
                if (!want && (a.flags & F_NOCORE) == 0u)
                {
                    const float2 u = c - (1.0 - a.t) * mBq * sc;
                    want = !(all(u >= float2(0.0, 0.0)) && all(u < lim));
                }
            }
        }
        if (want)
        {
            const float3 A0 = lp5(frameA, float2(p), a), B0 = lp5(frameB, float2(p), a);
            const float3 d0 = abs(A0 - B0);
            const float kst = kdis * (1.0 - clamp((max(d0.r, max(d0.g, d0.b)) - 6.0) / 6.0, 0.0, 1.0));
            if (kst > 0.0 && (a.flags & F_NOCORE) == 0u)
                o.rgb = mix(o.rgb, a0.rgb * (1.0 - a.t) + b0.rgb * a.t, kst);
            else if (kst > 0.0)
            {
                const float3 Aw = lp5(frameA, qA, a), Bw = lp5(frameB, qB, a);
                o.rgb = clamp(o.rgb + kst * ((A0 * (1.0 - a.t) + B0 * a.t) - (Aw * wA + Bw * (1.0 - wA))), 0.0, 255.0);
            }
        }
    }
    // B's part is past the frame edge and A, where the sample lands, shows something that stands still on screen (the
    // car): neither frame has this place, so the same place in both
    if (offB && inA && length(mA_land) * sc.x < 24.0 && length(mA_land - v.xy) > 0.6 * length(v.xy))
        o = a0 * (1.0 - a.t) + b0 * a.t;
    // a thin near thing (a pole, a wire) passing between its places in A and B: both frames show the far background
    const float z0 = min(meters(dA0, a), meters(rz_of(snapB, r, a.rsz), a));
    const bool thin = visA && visB && z0 > 15.0 && meters(v.z, a) < z0 * 0.9;
    // text that is not in the title's interface plane (subtitles): the place and at least three of its four neighbors
    // 2 px away unchanged between A and B
    bool text_here = false;
    if (du < 2.5 && length(m) > 2.0 && !thin)
    {
        int ns = 0;
        for (int k = 0; k < 4; ++k)
        {
            const int2 n = p + (k == 0 ? int2(2, 0) : k == 1 ? int2(-2, 0) : k == 2 ? int2(0, 2) : int2(0, -2));
            const float3 dn = abs(fetch(frameA, n, a).rgb - fetch(frameB, n, a).rgb);
            ns += max(dn.r, max(dn.g, dn.b)) < 2.5 ? 1 : 0;
        }
        text_here = ns >= 3;
    }
    if (text_here)
        o = (a0 + b0) * 0.5;
    // overlays the vectors do not describe: both warped samples valid but clearly disagreeing while the same place
    // barely changed -> the same place
    else if (visA && visB && !thin)
    {
        const float3 dwv = abs(cA.rgb - cB.rgb);
        const float dw = max(dwv.r, max(dwv.g, dwv.b));
        if (du < 0.25 * dw && du < 24.0 && dw > 48.0)
            o = a0 * (1.0 - a.t) + b0 * a.t;
    }
    outImg.write(out_of(o.rgb, b0.a, a), uint2(p));
}

// ---------------- interface: the title's interface over a generated frame ----------------
// (larp's PASS 7; `crate::mvfg::encode_interface`) frameA the title's picture,
// frameB the same without its interface: the generated frame was made from
// pictures without it, so where the two differ the interface is put back
// from the picture, unmoved, in proportion to the difference (its edges and
// translucent parts partly).
kernel void mvfg_interface(texture2d<float, access::read> frameA [[texture(0)]],
                           texture2d<float, access::read> frameB [[texture(1)]],
                           texture2d<float, access::read_write> outImg [[texture(12)]],
                           constant MvfgArgs &a [[buffer(0)]],
                           uint2 id [[thread_position_in_grid]]) {
    const int2 p = int2(id);
    if (p.x >= int(a.osz.x) || p.y >= int(a.osz.y))
        return;
    const float4 shown = frameA.read(uint2(p));
    const float3 bare = frameB.read(uint2(p)).rgb;
    const float3 d = abs(shown.rgb - bare);
    float w = max(d.r, max(d.g, d.b));
    if ((a.flags & F_HDR) == 0u)
        w /= max(1.0, max(max(shown.r, max(shown.g, shown.b)), max(bare.r, max(bare.g, bare.b))));
    w = clamp(w * 64.0, 0.0, 1.0);
    if (w > 0.0)
        outImg.write(mix(outImg.read(uint2(p)), shown, w), uint2(p));
}
"#;