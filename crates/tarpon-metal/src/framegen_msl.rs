// The Metal kernels of frame generation (`crate::framegen`), as MSL source.
// `build.rs` compiles them with Apple's Metal compiler into
// `framegen.metallib` (included by `framegen.rs`); the source lives in a
// Rust file because the repository's asset policy has no `.metal`.
//
// Conventions (FidelityFX's, which the title hands its upscaler): a motion
// vector, scaled, points from a pixel of the current frame to where it was
// in the previous one, so `uv_prev = uv + motion`. A snapshot holds, per
// render pixel, that motion in UV units (xy) and the pixel's nearness (z:
// the depth with larger meaning nearer, as reversed depth is). An
// in-between frame at `t` (0 the previous picture, 1 the current) has the
// pixel at `uv + (1 - t) * motion`.

/// The kernels' MSL.
pub const FRAMEGEN_MSL: &str = r#"#include <metal_stdlib>
using namespace metal;

struct FgArgs {
    float2 motion_scale;   // raw motion -> UV offset (FidelityFX's scale / render size)
    uint2 render;          // the render region: depth, motion, snapshots, fields
    uint2 out_size;        // the pictures' size
    float t;               // 0: the previous picture, 1: the current one
    uint flags;            // 1: depth inverted, 2: a previous snapshot is bound
    float tolerance;       // relative nearness two samples of one surface may differ by
    uint mode;             // 0 warp, 1 blend, 2 show the motion, 3 show the UI mask
    float still;           // colour difference under which a pixel did not change
    float moved;           // render pixels of motion over which a pixel moved
    uint2 motion_size;     // the motion texture's size (read at the render region's scale)
    uint2 src_render;      // the region of the depth texture a snapshot is made from (supersampling: larger than render)
};

constant uint DEPTH_INVERTED = 1u;
constant uint HAVE_PREVIOUS = 2u;

static float nearness(float d, constant FgArgs &a) {
    return (a.flags & DEPTH_INVERTED) != 0u ? d : 1.0 - d;
}

static float4 pack(float d, float2 raw, constant FgArgs &a) {
    float2 m = raw * a.motion_scale;
    // Garbage motion (NaN, huge) counts as none.
    if (!all(isfinite(m)) || any(abs(m) > 4.0)) {
        m = float2(0.0);
    }
    return float4(m, max(nearness(d, a), 0.0), 1.0);
}

static uint2 motion_at(uint2 p, constant FgArgs &a) {
    if (all(a.motion_size == a.render)) {
        return p;
    }
    float2 s = float2(a.motion_size) / float2(a.render);
    return min(uint2((float2(p) + 0.5) * s), a.motion_size - 1u);
}

// Where the depth of snapshot pixel p is: the same pixel, or, when the title
// rendered more pixels than the snapshot has (supersampling), the one at the
// centre of the render pixels p stands for.
static uint2 depth_at(uint2 p, constant FgArgs &a) {
    if (all(a.src_render == a.render)) {
        return p;
    }
    float2 s = float2(a.src_render) / float2(a.render);
    return min(uint2((float2(p) + 0.5) * s), a.src_render - 1u);
}

// The snapshot of an upscaling: depth from a depth texture.
kernel void fg_pack_depth(depth2d<float, access::read> depth [[texture(0)]],
                          texture2d<float, access::read> motion [[texture(1)]],
                          texture2d<float, access::write> snap [[texture(2)]],
                          constant FgArgs &a [[buffer(0)]],
                          uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.render)) {
        return;
    }
    snap.write(pack(depth.read(depth_at(p, a)), motion.read(motion_at(p, a)).xy, a), p);
}

// The same, depth from a colour texture (R32Float and the like).
kernel void fg_pack_float(texture2d<float, access::read> depth [[texture(0)]],
                          texture2d<float, access::read> motion [[texture(1)]],
                          texture2d<float, access::write> snap [[texture(2)]],
                          constant FgArgs &a [[buffer(0)]],
                          uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.render)) {
        return;
    }
    snap.write(pack(depth.read(depth_at(p, a)).x, motion.read(motion_at(p, a)).xy, a), p);
}

// Where a render pixel of the current frame is at `t`, in field pixels;
// false where that is off the screen.
static bool landing(uint2 p, float2 m, constant FgArgs &a, thread uint2 &q) {
    float2 uv = (float2(p) + 0.5) / float2(a.render);
    float2 at = (uv + (1.0 - a.t) * m) * float2(a.render);
    if (any(at < 0.0) || any(at >= float2(a.render))) {
        return false;
    }
    q = uint2(at);
    return true;
}

// A nearness as an atomic key: ordered as the nearness is, never 0 (empty).
static uint key_of(float n) {
    return as_type<uint>(max(n, 0.0)) + 1u;
}

kernel void fg_clear(device uint *field [[buffer(1)]],
                     constant FgArgs &a [[buffer(0)]],
                     uint i [[thread_position_in_grid]]) {
    if (i < a.render.x * a.render.y) {
        field[i] = 0u;
    }
}

// Forward warp, first half: the nearest pixel landing on each field pixel.
kernel void fg_scatter_depth(texture2d<float, access::read> snap [[texture(0)]],
                             device atomic_uint *field [[buffer(1)]],
                             constant FgArgs &a [[buffer(0)]],
                             uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.render)) {
        return;
    }
    float4 s = snap.read(p);
    uint2 q;
    if (!landing(p, s.xy, a, q)) {
        return;
    }
    atomic_fetch_max_explicit(&field[q.y * a.render.x + q.x], key_of(s.z), memory_order_relaxed);
}

// Second half: the nearest one's motion (any of equals: they are one surface).
kernel void fg_scatter_motion(texture2d<float, access::read> snap [[texture(0)]],
                              device const uint *field [[buffer(1)]],
                              device float2 *field_motion [[buffer(2)]],
                              constant FgArgs &a [[buffer(0)]],
                              uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.render)) {
        return;
    }
    float4 s = snap.read(p);
    uint2 q;
    if (!landing(p, s.xy, a, q)) {
        return;
    }
    uint i = q.y * a.render.x + q.x;
    if (field[i] == key_of(s.z)) {
        field_motion[i] = s.xy;
    }
}

// The motion field at `t`: what landed, and in the holes (what is seen at
// `t` but was hidden at the current frame, or cracks) the farthest motion
// around; where nothing is around, the current frame's own motion there.
// w: 1 landed, 0.5 filled, 0 the current frame's.
kernel void fg_fill(texture2d<float, access::read> snap [[texture(0)]],
                    device const uint *field [[buffer(1)]],
                    device const float2 *field_motion [[buffer(2)]],
                    texture2d<float, access::write> at_t [[texture(1)]],
                    constant FgArgs &a [[buffer(0)]],
                    uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.render)) {
        return;
    }
    uint w = a.render.x;
    uint i = p.y * w + p.x;
    uint k = field[i];
    if (k != 0u) {
        at_t.write(float4(field_motion[i], as_type<float>(k - 1u), 1.0), p);
        return;
    }
    const int radii[10] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32};
    const int2 dirs[8] = {int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1),
                          int2(1, 1), int2(-1, -1), int2(1, -1), int2(-1, 1)};
    uint best = 0xffffffffu;
    uint best_i = 0u;
    int until = 64;
    for (int r = 0; r < 10 && radii[r] <= until; r++) {
        for (int d = 0; d < 8; d++) {
            int2 q = int2(p) + dirs[d] * radii[r];
            if (any(q < 0) || any(q >= int2(a.render))) {
                continue;
            }
            uint j = uint(q.y) * w + uint(q.x);
            uint kj = field[j];
            if (kj != 0u && kj < best) {
                best = kj;
                best_i = j;
            }
        }
        if (best != 0xffffffffu && until == 64) {
            // Both sides of a hole are within twice the nearest's distance.
            until = radii[r] * 2;
        }
    }
    if (best != 0xffffffffu) {
        at_t.write(float4(field_motion[best_i], as_type<float>(best - 1u), 0.5), p);
    } else {
        float4 s = snap.read(p);
        at_t.write(float4(s.xy, s.z, 0.0), p);
    }
}

static uint2 render_px(float2 uv, constant FgArgs &a) {
    return min(uint2(max(uv, 0.0) * float2(a.render)), a.render - 1u);
}

static uint2 out_px(float2 uv, constant FgArgs &a) {
    return min(uint2(max(uv, 0.0) * float2(a.out_size)), a.out_size - 1u);
}

static float difference(float4 x, float4 y) {
    float3 d = abs(x.rgb - y.rgb);
    return max(d.r, max(d.g, d.b));
}

// What the title drew over the scene after it was upscaled (its UI): a
// pixel that kept its colour on the screen while the scene under it moved.
// A uniform part of the scene (an object's flat inside) passes too, where
// the current frame's colour is right as well. 1 for such.
kernel void fg_mask(texture2d<float, access::read> current [[texture(0)]],
                    texture2d<float, access::read> previous [[texture(1)]],
                    texture2d<float, access::read> snap [[texture(2)]],
                    texture2d<float, access::write> mask [[texture(3)]],
                    constant FgArgs &a [[buffer(0)]],
                    uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.out_size)) {
        return;
    }
    float2 uv = (float2(p) + 0.5) / float2(a.out_size);
    float ui = 0.0;
    if (difference(current.read(p), previous.read(p)) <= a.still) {
        float2 m = snap.read(render_px(uv, a)).xy;
        if (length(m * float2(a.render)) > a.moved) {
            ui = 1.0;
        }
    }
    mask.write(float4(ui), p);
}

// The in-between picture at `t`.
kernel void fg_resolve(texture2d<float, access::sample> current [[texture(0)]],
                       texture2d<float, access::sample> previous [[texture(1)]],
                       texture2d<float, access::read> snap [[texture(2)]],
                       texture2d<float, access::read> snap_previous [[texture(3)]],
                       texture2d<float, access::read> at_t [[texture(4)]],
                       texture2d<float, access::read> mask [[texture(5)]],
                       texture2d<float, access::write> out [[texture(6)]],
                       constant FgArgs &a [[buffer(0)]],
                       uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.out_size)) {
        return;
    }
    constexpr sampler bilinear(coord::normalized, filter::linear, address::clamp_to_edge);
    float2 uv = (float2(p) + 0.5) / float2(a.out_size);
    float t = a.t;
    if (a.mode == 1u) {
        out.write(mix(previous.sample(bilinear, uv), current.sample(bilinear, uv), t), p);
        return;
    }
    float4 f = at_t.read(render_px(uv, a));
    float2 m = f.xy;
    if (a.mode == 2u) {
        float2 px = m * float2(a.render);
        float4 c = current.sample(bilinear, uv);
        out.write(float4(mix(c.rgb, float3(0.5 + px.x / 32.0, 0.5 + px.y / 32.0, f.w), 0.6), c.a), p);
        return;
    }
    float ui_here = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 q = clamp(int2(p) + int2(dx, dy), int2(0), int2(a.out_size) - 1);
            ui_here = max(ui_here, mask.read(uint2(q)).x);
        }
    }
    if (a.mode == 3u) {
        float4 c = current.sample(bilinear, uv);
        out.write(float4(mix(c.rgb, float3(1.0, 0.0, 1.0), ui_here * 0.7), c.a), p);
        return;
    }
    if (ui_here > 0.5) {
        // The UI as the current frame has it, where it is.
        out.write(current.read(p), p);
        return;
    }
    float2 uc = uv - (1.0 - t) * m;
    float2 up = uv + t * m;
    bool in_c = all(uc >= 0.0) && all(uc <= 1.0);
    bool in_p = all(up >= 0.0) && all(up <= 1.0);
    float n = f.z;
    float limit = n * (1.0 + a.tolerance) + 1e-6;
    // A sample is of another surface where something nearer covers the
    // spot in its frame.
    bool same_c = in_c && snap.read(render_px(uc, a)).z <= limit;
    bool same_p = in_p;
    if (same_p && (a.flags & HAVE_PREVIOUS) != 0u) {
        same_p = snap_previous.read(render_px(up, a)).z <= limit;
    }
    // And better not the UI (or a flat inside, where the other is as good).
    bool ok_c = same_c && mask.read(out_px(uc, a)).x < 0.5;
    bool ok_p = same_p && mask.read(out_px(up, a)).x < 0.5;
    if (!ok_c && !ok_p) {
        ok_c = same_c;
        ok_p = same_p;
    }
    float4 c = current.sample(bilinear, uc);
    float4 q = previous.sample(bilinear, up);
    float wc = ok_c ? t : 0.0;
    float wp = ok_p ? 1.0 - t : 0.0;
    float4 result;
    if (wc + wp > 0.0) {
        result = (c * wc + q * wp) / (wc + wp);
    } else if (in_c || in_p) {
        // Neither is of the surface: the nearer frame's, as warped.
        result = (t >= 0.5 && in_c) || !in_p ? c : q;
    } else {
        result = mix(previous.sample(bilinear, uv), current.sample(bilinear, uv), t);
    }
    out.write(result, p);
}
// MetalFX's frame interpolator's inputs from a snapshot: the depth as the
// title had it (R32Float) and the motion in render pixels (RG16Float).
kernel void fg_split(texture2d<float, access::read> snap [[texture(0)]],
                     texture2d<float, access::write> depth [[texture(1)]],
                     texture2d<float, access::write> motion [[texture(2)]],
                     constant FgArgs &a [[buffer(0)]],
                     uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.render)) {
        return;
    }
    float4 s = snap.read(p);
    depth.write(float4((a.flags & DEPTH_INVERTED) != 0u ? s.z : 1.0 - s.z), p);
    motion.write(float4(s.xy * float2(a.render), 0.0, 0.0), p);
}

// A picture made elsewhere (MetalFX's, in a private texture of ours) into
// `out`, with the UI over it: where the mask (grown by a pixel) says the
// title drew over the scene, the current picture.
kernel void fg_ui_over(texture2d<float, access::read> current [[texture(0)]],
                       texture2d<float, access::read> mask [[texture(1)]],
                       texture2d<float, access::read> made [[texture(2)]],
                       texture2d<float, access::write> out [[texture(3)]],
                       constant FgArgs &a [[buffer(0)]],
                       uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.out_size)) {
        return;
    }
    float ui = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int2 q = clamp(int2(p) + int2(dx, dy), int2(0), int2(a.out_size) - 1);
            ui = max(ui, mask.read(uint2(q)).x);
        }
    }
    out.write(ui > 0.5 ? current.read(p) : made.read(p), p);
}
// The title's colour at an unjittered grid: the title jitters its
// projection each frame for a temporal upscaler (FidelityFX's convention:
// the sample at pixel centre c is of the scene at c - jitter), which MetalFX's
// spatial scaler does not undo; each pixel takes the colour at c + jitter.
struct UnjitterArgs {
    uint2 size;      // the render region, written from the origin
    uint2 src_size;  // the colour texture's size
    float2 jitter;   // render pixels
};

static float4 catmull_weights(float f) {
    return float4(f * (-0.5 + f * (1.0 - 0.5 * f)),
                  1.0 + f * f * (-2.5 + 1.5 * f),
                  f * (0.5 + f * (2.0 - 1.5 * f)),
                  f * f * (-0.5 + 0.5 * f));
}

// Catmull-Rom (sharp where bilinear would soften the edges the spatial
// scaler then finds), kept within the four nearest texels (no ringing).
kernel void fx_unjitter(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant UnjitterArgs &a [[buffer(0)]],
                        uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.size)) {
        return;
    }
    // Texel space, a texel's centre at its index.
    float2 t = float2(p) + a.jitter;
    float2 base = floor(t);
    float2 f = t - base;
    float4 wx = catmull_weights(f.x);
    float4 wy = catmull_weights(f.y);
    int2 last = int2(a.size) - 1;
    float4 sum = float4(0.0);
    float4 lo = float4(1e30);
    float4 hi = float4(-1e30);
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            int2 q = clamp(int2(base) + int2(i - 1, j - 1), int2(0), last);
            float4 c = src.read(uint2(q));
            sum += c * (wx[i] * wy[j]);
            if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                lo = min(lo, c);
                hi = max(hi, c);
            }
        }
    }
    dst.write(clamp(sum, lo, hi), p);
}
// Supersampling: the picture `src` (src_size, from the origin) brought down
// to `dst` (out_size) as the exact mean of the area each output pixel
// covers (a box filter with fractional edges). With `gamma` the values are
// display-coded and are averaged as light.
struct SsaaArgs {
    uint2 out_size;
    uint2 src_size;
    uint gamma;
    uint pad;
};

kernel void fx_ssaa_down(texture2d<float, access::read> src [[texture(0)]],
                         texture2d<float, access::write> dst [[texture(1)]],
                         constant SsaaArgs &a [[buffer(0)]],
                         uint2 p [[thread_position_in_grid]]) {
    if (any(p >= a.out_size)) {
        return;
    }
    float2 ratio = float2(a.src_size) / float2(a.out_size);
    float2 lo = float2(p) * ratio;
    float2 hi = lo + ratio;
    int2 first = int2(floor(lo));
    int2 end = min(int2(ceil(hi)), int2(a.src_size));
    float4 sum = float4(0.0);
    float total = 0.0;
    for (int y = first.y; y < end.y; y++) {
        float wy = min(float(y + 1), hi.y) - max(float(y), lo.y);
        for (int x = first.x; x < end.x; x++) {
            float wx = min(float(x + 1), hi.x) - max(float(x), lo.x);
            float w = max(wx, 0.0) * max(wy, 0.0);
            float4 c = src.read(uint2(x, y));
            // A texel that is not a number counts for nothing (it would
            // otherwise spread to every pixel it touches).
            if (w <= 0.0 || !all(isfinite(c))) {
                continue;
            }
            if (a.gamma != 0u) {
                c.rgb = pow(max(c.rgb, 0.0), 2.2);
            }
            sum += c * w;
            total += w;
        }
    }
    float4 r = total > 0.0 ? sum / total : float4(0.0);
    if (a.gamma != 0u) {
        r.rgb = pow(r.rgb, 1.0 / 2.2);
    }
    dst.write(r, p);
}
"#;
