//! Fits the picture and its optional overlay into the presentation canvas.
//!
//! The title can present a scene and a UI plane at different resolutions.
//! Tarpon blends the other plane over the selected picture when
//! `TARPON_PRESENT_COMPOSITE=1`. Each plane is filtered at its own resolution.
//! `TARPON_PRESENT_MAX` caps the presentation canvas.
//!
//! The same pass grades the picture when `TARPON_GRADE` asks for it
//! ([`grade`]). The overlay is never graded.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Result, s};

use crate::backend::{HostCompute, HostExecution, HostGraphicsBindings};
use crate::host::{HostList, transition};

/// Whether to blend the overlay: on unless `TARPON_PRESENT_COMPOSITE=0`.
pub(crate) fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_PRESENT_COMPOSITE").map_or(true, |v| v != "0"))
}

/// Fit the image inside the canvas while keeping its aspect ratio.
fn fit_picture((width, height): (u32, u32), limit: (u32, u32)) -> (u32, u32) {
    let (w, h) = (u64::from(width), u64::from(height));
    let (mw, mh) = (u64::from(limit.0), u64::from(limit.1));
    if mw * h <= mh * w {
        (limit.0, (h * mw / w).max(1) as u32)
    } else {
        ((w * mh / h).max(1) as u32, limit.1)
    }
}

/// `TARPON_PRESENT_SCALE=<n>` (1 to 4; unset: 1, as before): pixels per
/// unit of the window's client size. Wine without its Retina mode gives the
/// client size in points, so on a Retina display (2) a canvas of the client
/// size is shown at half the display's resolution and enlarged by macOS; at
/// 2 it is shown pixel for pixel.
pub(crate) fn present_scale() -> u32 {
    static SCALE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *SCALE.get_or_init(|| {
        let Ok(value) = std::env::var("TARPON_PRESENT_SCALE") else {
            return 1;
        };
        match parse_scale(&value) {
            Some(n) => {
                if n != 1 {
                    tracing::info!(
                        scale = n,
                        "the presented canvas is the window's client size times this (TARPON_PRESENT_SCALE)"
                    );
                }
                n
            }
            None => {
                tracing::warn!(%value, "invalid TARPON_PRESENT_SCALE (expected 1 to 4); using 1");
                1
            }
        }
    })
}

fn parse_scale(value: &str) -> Option<u32> {
    value.trim().parse().ok().filter(|n| (1..=4).contains(n))
}

/// The canvas for a client area of `client` at `scale` pixels per unit.
pub(crate) fn scaled_target(client: (u32, u32), scale: u32) -> (u32, u32) {
    (
        client.0.saturating_mul(scale),
        client.1.saturating_mul(scale),
    )
}

/// Use the client dimensions so DXGI can present the composed image 1:1.
pub(crate) fn output_size_for_target(source: (u32, u32), target: (u32, u32)) -> (u32, u32) {
    static LIMIT: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();
    let cap = LIMIT.get_or_init(|| {
        let value = std::env::var("TARPON_PRESENT_MAX").ok()?;
        let size = value
            .trim()
            .split_once('x')
            .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
            .filter(|&(w, h)| w > 0 && h > 0);
        if size.is_none() {
            tracing::warn!(%value, "invalid TARPON_PRESENT_MAX (expected positive WIDTHxHEIGHT)");
        }
        size
    });
    size_for_target(source, target, *cap)
}

fn size_for_target(source: (u32, u32), target: (u32, u32), cap: Option<(u32, u32)>) -> (u32, u32) {
    const MAX: u32 = D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
    let limit = cap.map_or((MAX, MAX), |cap| {
        // With an explicit cap, a smaller source also bounds presentation.
        fit_picture(source, (cap.0.min(source.0), cap.1.min(source.1)))
    });
    fit_picture(target, (limit.0.min(target.0), limit.1.min(target.1)))
}

const SOURCE: &str = r#"
cbuffer C : register(b0) {
    uint2 pictureSize;
    uint2 overlaySize;
    uint2 outputSize;
    uint2 fitSize;
    // Saturation, vibrance and the S curve's share; `grading` is 0 for the
    // picture as the title made it.
    float3 grade;
    // Bit 0: grade the picture. Bits 8 and up: the sharpening strength in
    // thousandths (`TARPON_SHARPEN`), 0 for none.
    uint grading;
};
Texture2D<float4> picture : register(t0);
Texture2D<float4> overlay : register(t1);
RWTexture2D<float4> result : register(u0);
#ifdef HUD
// The menu's and the log console's words (tarpon-core's
// `overlay::screen::Screen::words`): the header, the 16 colors, the font and
// the cells.
StructuredBuffer<uint> hud : register(t2);

float3 hud_color(uint i) {
    uint v = hud[16 + i];
    return float3(v & 255, (v >> 8) & 255, (v >> 16) & 255) / 255.0;
}

// The picture's pixel `px` with the overlay's panel drawn over it.
float4 hud_apply(uint2 px, float4 c) {
    uint scale = hud[2];
    uint cols = hud[3];
    uint rows = hud[4];
    uint pad = 2 * scale;
    uint2 origin = uint2(hud[0], hud[1]);
    uint2 panel = uint2(cols * 6 * scale + 2 * pad, rows * 9 * scale + 2 * pad);
    if (any(px < origin) || any(px >= origin + panel)) return c;
    uint2 at = px - origin;
    float3 shaded = lerp(c.rgb, hud_color(0), hud[12] / 255.0);
    if (any(at < pad)) return float4(shaded, c.a);
    uint2 q = at - pad;
    if (q.x >= cols * 6 * scale || q.y >= rows * 9 * scale) return float4(shaded, c.a);
    uint2 cell = q / uint2(6 * scale, 9 * scale);
    uint2 inner = (q % uint2(6 * scale, 9 * scale)) / scale;
    uint v = hud[hud[13] + cell.y * cols + cell.x];
    uint code = v & 255;
    float3 color = shaded;
    uint bg = (v >> 12) & 15;
    if (bg != 0) color = lerp(c.rgb, hud_color(bg), 235.0 / 255.0);
    if (code >= 32 && inner.x < 5 && inner.y < 8) {
        uint word = hud[32 + (code - 32) * 2 + inner.y / 4];
        uint row = (word >> ((inner.y % 4) * 8)) & 255;
        if (((row >> (4 - inner.x)) & 1) != 0) color = hud_color((v >> 8) & 15);
    }
    return float4(color, c.a);
}
#define OUT(color) result[id.xy] = hud_apply(id.xy, color)
#else
#define OUT(color) result[id.xy] = color
#endif

float2 sample_position(float2 uv, uint2 size) {
    float2 extent = float2(size);
    return clamp(uv * extent - 0.5, 0.0, extent - 1.0);
}

float4 premultiply(float4 color) {
    return float4(color.rgb * color.a, color.a);
}

// On the encoded values the screen shows. Saturation scales every color's
// distance from its own gray (Rec. 709 luma kept); vibrance adds more of it
// to dull colors than to vivid ones, and none to grays; curve is the share
// of a smooth S (0 and 1 stay where they are). 1, 0, 0: the picture as is.
float3 graded(float3 c) {
    float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
    float spread = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
    float k = grade.x * (1.0 + grade.y * (1.0 - saturate(spread)));
    c = saturate(luma + (c - luma) * k);
    return lerp(c, c * c * (3.0 - 2.0 * c), grade.z);
}

// The picture as fitted into the window at pixel `local` of the fitted
// rectangle: as it is when the sizes agree, else bilinear.
float4 fitted(int2 local) {
    if (all(pictureSize == fitSize)) return picture.Load(int3(local, 0));
    float2 uv = (float2(local) + 0.5) / float2(fitSize);
    float2 texel = sample_position(uv, pictureSize);
    int2 lo = int2(texel);
    int2 hi = min(lo + 1, int2(pictureSize) - 1);
    float2 weight = frac(texel);
    float4 top = lerp(picture.Load(int3(lo, 0)), picture.Load(int3(hi.x, lo.y, 0)), weight.x);
    float4 bottom = lerp(picture.Load(int3(lo.x, hi.y, 0)), picture.Load(int3(hi, 0)), weight.x);
    return lerp(top, bottom, weight.y);
}

// Contrast-adaptive sharpening (the shape of AMD's CAS) of the fitted
// picture's pixel `at` (value `c`): a negative-lobe filter over the pixel and
// its four neighbours whose weight shrinks where there is little headroom
// (near 0 or 1), so that dark and bright detail does not clip. `amount` is 0
// to 1. When the picture is resampled to the window (a 4K picture on a
// smaller canvas), the neighbours are the resampled ones, so the sharpening
// works on what the screen shows.
float4 sharpened(int2 at, float4 c, float amount) {
    int2 hi = int2(fitSize) - 1;
    float3 n = fitted(clamp(at + int2(0, -1), 0, hi)).rgb;
    float3 s = fitted(clamp(at + int2(0, 1), 0, hi)).rgb;
    float3 w = fitted(clamp(at + int2(-1, 0), 0, hi)).rgb;
    float3 e = fitted(clamp(at + int2(1, 0), 0, hi)).rgb;
    float3 mn = min(c.rgb, min(min(n, s), min(w, e)));
    float3 mx = max(c.rgb, max(max(n, s), max(w, e)));
    float3 amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1.0e-4)));
    float3 weight = amp * -rcp(lerp(8.0, 5.0, saturate(amount)));
    c.rgb = ((n + s + w + e) * weight + c.rgb) * rcp(1.0 + 4.0 * weight);
    return c;
}

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= outputSize)) return;
    uint2 origin = (outputSize - fitSize) / 2;
    if (any(id.xy < origin) || any(id.xy >= origin + fitSize)) {
        OUT(float4(0.0, 0.0, 0.0, 1.0));
        return;
    }
    uint2 local = id.xy - origin;
    float2 uv = (float2(local) + 0.5) / float2(fitSize);
    float4 p = fitted(int2(local));
    if ((grading >> 8) != 0) p = sharpened(int2(local), p, float(grading >> 8) * 0.001);
    if ((grading & 1) != 0) p.rgb = graded(p.rgb);
    if (overlaySize.x == 0) {
        OUT(p);
        return;
    }
    float4 o;
    if (all(overlaySize == fitSize)) {
        o = premultiply(overlay.Load(int3(local, 0)));
    } else {
        float2 texel = sample_position(uv, overlaySize);
        int2 lo = int2(texel);
        int2 hi = min(lo + 1, int2(overlaySize) - 1);
        float2 weight = frac(texel);
        // Premultiply before filtering so clear texels cannot bleed into UI edges.
        float4 top = lerp(premultiply(overlay.Load(int3(lo, 0))), premultiply(overlay.Load(int3(hi.x, lo.y, 0))), weight.x);
        float4 bottom = lerp(premultiply(overlay.Load(int3(lo.x, hi.y, 0))), premultiply(overlay.Load(int3(hi, 0))), weight.x);
        o = lerp(top, bottom, weight.y);
    }
    OUT(float4(p.rgb * (1.0 - o.a) + o.rgb, 1.0));
}
"#;

/// Saturation, vibrance and the S curve's share that leave the picture as is.
pub(crate) const NEUTRAL: [f32; 3] = [1.0, 0.0, 0.0];

/// `TARPON_GRADE=<saturation>,<vibrance>,<curve>` (for example
/// `1.1,0.25,0.1`): how the picture is graded when presented, in the pass
/// that fits it into the window. Unset, `0`, `off` or the neutral `1,0,0`:
/// `None`, and the picture is shown as the title made it. Missing values are
/// neutral; each is bounded (saturation 0 to 3, vibrance -1 to 2, curve -1
/// to 1).
pub(crate) fn grade() -> Option<[f32; 3]> {
    static GRADE: std::sync::OnceLock<Option<[f32; 3]>> = std::sync::OnceLock::new();
    *GRADE.get_or_init(|| {
        let set = std::env::var("TARPON_GRADE").ok()?;
        let grade = parse_grade(&set);
        match grade {
            Some(g) => tracing::info!(
                saturation = g[0],
                vibrance = g[1],
                curve = g[2],
                "the picture is graded when presented (TARPON_GRADE)"
            ),
            None => tracing::info!(
                "the picture is presented as the title made it (TARPON_GRADE neutral or off)"
            ),
        }
        grade
    })
}

/// `TARPON_SHARPEN=<strength>` (0 to 1, off when unset or 0): sharpens the
/// picture in the pass that fits it into the window. At the picture's own
/// size (the 4K picture on a 4K canvas) it works on the picture's pixels; a
/// resampled picture (3840x2160 on the Retina window's 3440x1876 canvas, the
/// `TARPON_PRESENT_SCALE=2` case) is sharpened after the resampling, on the
/// pixels the screen shows (it was left alone before, so the switch did
/// nothing there). The stand-in for the title's `sharpenIntensity`, which this
/// build has no field for (and the title's own `CS_Sharpen` does not run on
/// the FidelityFX path). 0.3 is subtle, 0.7 strong (AMD CAS's range).
pub(crate) fn sharpen() -> Option<f32> {
    static SHARPEN: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *SHARPEN.get_or_init(|| {
        let s = parse_sharpen(&std::env::var("TARPON_SHARPEN").ok()?);
        if let Some(v) = s {
            tracing::info!(strength = v, "the picture is sharpened when presented (TARPON_SHARPEN)");
        }
        s
    })
}

fn parse_sharpen(set: &str) -> Option<f32> {
    let v = set.trim().parse::<f32>().ok()?;
    (v.is_finite() && v > 0.0).then(|| v.min(1.0))
}

fn sharpen_bits(strength: Option<f32>) -> u32 {
    strength.map_or(0, |v| ((v * 1000.0).round() as u32).min(1000) << 8)
}

fn parse_grade(set: &str) -> Option<[f32; 3]> {
    let set = set.trim();
    if set.is_empty() || set == "0" || set.eq_ignore_ascii_case("off") {
        return None;
    }
    let bounds = [(0.0, 3.0), (-1.0, 2.0), (-1.0, 1.0)];
    let mut grade = NEUTRAL;
    for (i, part) in set.split(',').take(3).enumerate() {
        if let Ok(v) = part.trim().parse::<f32>()
            && v.is_finite()
        {
            grade[i] = v.clamp(bounds[i].0, bounds[i].1);
        }
    }
    (grade != NEUTRAL).then_some(grade)
}

/// Whether a picture shown through a view of `format` can be graded: the
/// grade works on encoded values between 0 and 1, and a float picture may
/// hold more than 1, which the grade's bounds would cut.
pub(crate) fn gradable(format: DXGI_FORMAT) -> bool {
    format != DXGI_FORMAT_R16G16B16A16_FLOAT
}

/// The pass's pipeline and its shader-visible heap of three views
/// (picture, overlay, result). Presents run one at a time, under the
/// presenter's lock, and each waits for its list, so one heap serves all.
///
/// The in-game overlay draws in the same dispatch through a second pipeline
/// (the same source with `HUD` defined and a fourth view, the overlay's words),
/// made the first time the overlay is on. With the overlay off the first
/// pipeline runs as before.
pub(crate) struct Compositor {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
    step: u32,
    hud: std::sync::OnceLock<Option<HudPipeline>>,
}

/// The overlay's variant of the pass: its pipeline and its heap of four views
/// (picture, overlay, words, result).
struct HudPipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    heap: ID3D12DescriptorHeap,
}

/// The overlay's words in a buffer the GPU reads, for one presented picture.
pub(crate) struct HudFrame {
    pub(crate) words: ID3D12Resource,
    pub(crate) count: u32,
}

/// Words a drawing may have: the font, a screen of a few thousand cells and
/// the graph fit well within.
const HUD_WORDS: usize = 8192;

/// Upload buffers the overlay's words are written to, one in turn for each
/// presented picture, so a write never lands in a buffer a list still reads.
pub(crate) struct HudUpload {
    buffers: [ID3D12Resource; 4],
    mapped: [MappedWords; 4],
    next: usize,
}

struct MappedWords(*mut u32);
// SAFETY: the pointer is a persistent mapping of a buffer this struct owns;
// only the presenter, under its lock, writes through it.
unsafe impl Send for MappedWords {}

impl HudUpload {
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        let make = || -> Result<(ID3D12Resource, MappedWords)> {
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation and a persistent mapping of an upload
            // buffer, which the CPU only writes.
            unsafe {
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: (HUD_WORDS * 4) as u64,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )?;
                let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
                let mut at: *mut std::ffi::c_void = std::ptr::null_mut();
                buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut at))?;
                Ok((buffer, MappedWords(at.cast())))
            }
        };
        let [a, b, c, d] = [make()?, make()?, make()?, make()?];
        Ok(Self {
            buffers: [a.0, b.0, c.0, d.0],
            mapped: [a.1, b.1, c.1, d.1],
            next: 0,
        })
    }

    /// Writes `words` to the next buffer; `None` when they do not fit.
    pub(crate) fn write(&mut self, words: &[u32]) -> Option<HudFrame> {
        if words.len() > HUD_WORDS {
            return None;
        }
        let at = self.next;
        self.next = (self.next + 1) % self.buffers.len();
        // SAFETY: the mapping holds `HUD_WORDS` words and `words` fits.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), self.mapped[at].0, words.len()) };
        Some(HudFrame {
            words: self.buffers[at].clone(),
            count: words.len() as u32,
        })
    }
}

/// The overlay's pipeline source: the pass with `HUD` defined.
fn hud_source() -> String {
    format!("#define HUD 1\n{SOURCE}")
}

impl HudPipeline {
    fn new(device: &ID3D12Device) -> Result<Self> {
        use crate::compute::{Param, srv, uav};
        let ranges = [srv(0, 3), uav(0, 1)];
        let params = [
            Param::Table(&ranges),
            Param::Constants {
                register: 0,
                count: 12,
            },
        ];
        let (root, pso) = crate::compute::pipeline(&hud_source(), s!("composite_hud"), 0, &params)?;
        // SAFETY: plain object creation.
        let heap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })?
        };
        Ok(Self { root, pso, heap })
    }
}

impl Compositor {
    pub(crate) fn new(device: &ID3D12Device) -> Result<Self> {
        use crate::compute::{Param, srv, uav};
        let ranges = [srv(0, 2), uav(0, 1)];
        let params = [
            Param::Table(&ranges),
            Param::Constants {
                register: 0,
                count: 12,
            },
        ];
        let (root, pso) = crate::compute::pipeline(SOURCE, s!("composite"), 0, &params)?;
        // SAFETY: plain object creation.
        unsafe {
            let heap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 3,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })?;
            let step =
                device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            Ok(Self {
                root,
                pso,
                heap,
                step,
                hud: std::sync::OnceLock::new(),
            })
        }
    }

    /// Records the pass through host execution/compute/binding traits. The
    /// picture and optional overlay must be in a non-pixel shader resource
    /// state and the output-sized `result` (in `format`) in the unordered
    /// access state; they stay so. `grade` is what [`grade`] gives, `None`
    /// for the picture as is. `hud` has the in-game overlay's words to draw
    /// over the result; `None` (or a pipeline that could not be made) records
    /// the pass without it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record<L>(
        &self,
        device: &ID3D12Device,
        list: &L,
        picture: (&ID3D12Resource, DXGI_FORMAT),
        overlay: Option<(&ID3D12Resource, DXGI_FORMAT)>,
        result: &ID3D12Resource,
        format: DXGI_FORMAT,
        grade: Option<[f32; 3]>,
        hud: Option<&HudFrame>,
    ) where
        L: HostExecution<DescriptorHeap = ID3D12DescriptorHeap>
            + HostCompute<RootSignature = ID3D12RootSignature, PipelineState = ID3D12PipelineState>
            + HostGraphicsBindings<GpuView = D3D12_GPU_DESCRIPTOR_HANDLE>,
    {
        self.record_sharpened(
            device, list, picture, overlay, result, format, grade, sharpen(), hud,
        );
    }

    /// [`Compositor::record`] with the sharpening strength given
    /// (`TARPON_SHARPEN`'s, or a test's).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_sharpened<L>(
        &self,
        device: &ID3D12Device,
        list: &L,
        picture: (&ID3D12Resource, DXGI_FORMAT),
        overlay: Option<(&ID3D12Resource, DXGI_FORMAT)>,
        result: &ID3D12Resource,
        format: DXGI_FORMAT,
        grade: Option<[f32; 3]>,
        sharpen: Option<f32>,
        hud: Option<&HudFrame>,
    ) where
        L: HostExecution<DescriptorHeap = ID3D12DescriptorHeap>
            + HostCompute<RootSignature = ID3D12RootSignature, PipelineState = ID3D12PipelineState>
            + HostGraphicsBindings<GpuView = D3D12_GPU_DESCRIPTOR_HANDLE>,
    {
        let hud_pipeline = hud.and_then(|_| {
            self.hud
                .get_or_init(|| {
                    HudPipeline::new(device)
                        .map_err(|e| {
                            tracing::warn!(error = %e, "the overlay's presentation pipeline could not be created");
                        })
                        .ok()
                })
                .as_ref()
        });
        let (root, pso, heap) = hud_pipeline.map_or((&self.root, &self.pso, &self.heap), |h| {
            (&h.root, &h.pso, &h.heap)
        });
        // SAFETY: live resources and our heap of three views (four with the
        // overlay's words, before the result's).
        let (constants, groups_x, groups_y, heap_gpu) = unsafe {
            let at = heap.GetCPUDescriptorHandleForHeapStart();
            let slot = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: at.ptr + (i * self.step) as usize,
            };
            for (i, (texture, format)) in [picture, overlay.unwrap_or(picture)]
                .into_iter()
                .enumerate()
            {
                let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MipLevels: 1,
                            ..Default::default()
                        },
                    },
                };
                device.CreateShaderResourceView(texture, Some(&view), slot(i as u32));
            }
            let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            let mut result_slot = 2;
            if let (Some(_), Some(frame)) = (hud_pipeline, hud) {
                let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_UNKNOWN,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: 0,
                            NumElements: frame.count,
                            StructureByteStride: 4,
                            Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                        },
                    },
                };
                device.CreateShaderResourceView(&frame.words, Some(&view), slot(2));
                result_slot = 3;
            }
            device.CreateUnorderedAccessView(result, None, Some(&view), slot(result_slot));
            let p = picture.0.GetDesc();
            let out = result.GetDesc();
            let (ow, oh) = overlay.map_or((0, 0), |(texture, _)| {
                let d = texture.GetDesc();
                (d.Width as u32, d.Height)
            });
            let picture = (p.Width as u32, p.Height);
            let output = (out.Width as u32, out.Height);
            let fit = fit_picture(picture, output);
            let g = grade.unwrap_or(NEUTRAL);
            let constants = [
                picture.0,
                picture.1,
                ow,
                oh,
                output.0,
                output.1,
                fit.0,
                fit.1,
                g[0].to_bits(),
                g[1].to_bits(),
                g[2].to_bits(),
                u32::from(grade.is_some()) | sharpen_bits(sharpen),
            ];
            (
                constants,
                (out.Width as u32).div_ceil(8),
                out.Height.div_ceil(8),
                heap.GetGPUDescriptorHandleForHeapStart(),
            )
        };
        list.set_descriptor_heaps(&[heap]);
        list.set_compute_root_signature(root);
        list.set_pipeline_state(pso);
        list.set_compute_descriptor_table(0, &heap_gpu);
        list.set_compute_constants(1, &constants, 0);
        list.dispatch(groups_x, groups_y, 1);
    }
}

pub(crate) struct PresentPass<'a> {
    pub(crate) compositor: &'a Compositor,
    pub(crate) target: ID3D12Resource,
    pub(crate) format: DXGI_FORMAT,
    pub(crate) overlay: Option<(&'a ID3D12Resource, u32, DXGI_FORMAT)>,
    pub(crate) grade: Option<[f32; 3]>,
    /// The in-game overlay's words, while it is on.
    pub(crate) hud: Option<HudFrame>,
}

/// Prepare the back-buffer copy source, returning its state after the copy.
/// A composed picture restores the input and overlay here. Each call that
/// uses the compositor must finish executing before its heap is reused.
pub(crate) fn prepare_present_source(
    device: &ID3D12Device,
    commands: &HostList,
    (picture, format, before): (&ID3D12Resource, DXGI_FORMAT, D3D12_RESOURCE_STATES),
    after: D3D12_RESOURCE_STATES,
    pass: Option<&PresentPass<'_>>,
) -> (ID3D12Resource, D3D12_RESOURCE_STATES) {
    const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const COPY: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;
    const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let list = &commands.list;
    // SAFETY: the command list is recording and all resources are live; callers
    // give their current states and wait for execution before reusing them.
    unsafe {
        let Some(pass) = pass else {
            if before != COPY {
                list.ResourceBarrier(&[transition(picture, before, COPY)]);
            }
            return (picture.clone(), after);
        };
        if before != READ {
            list.ResourceBarrier(&[transition(picture, before, READ)]);
        }
        if let Some((overlay, state, _)) = pass.overlay {
            let state = D3D12_RESOURCE_STATES(state as i32);
            if state != READ {
                list.ResourceBarrier(&[transition(overlay, state, READ)]);
            }
        }
        pass.compositor.record(
            device,
            commands,
            (picture, format),
            pass.overlay.map(|(texture, _, format)| (texture, format)),
            &pass.target,
            pass.format,
            pass.grade,
            pass.hud.as_ref(),
        );
        if let Some((overlay, state, _)) = pass.overlay {
            let state = D3D12_RESOURCE_STATES(state as i32);
            if state != READ {
                list.ResourceBarrier(&[transition(overlay, READ, state)]);
            }
        }
        if after != READ {
            list.ResourceBarrier(&[transition(picture, READ, after)]);
        }
        list.ResourceBarrier(&[transition(&pass.target, UAV, COPY)]);
        (pass.target.clone(), UAV)
    }
}

/// An output-sized texture the pass writes, in `format`.
pub(crate) fn result_texture(
    device: &ID3D12Device,
    width: u64,
    height: u32,
    format: DXGI_FORMAT,
) -> Result<ID3D12Resource> {
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: width,
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut texture,
        )?;
    }
    texture.ok_or_else(windows::core::Error::empty)
}

/// The format the pass writes and the swap chain shows for a picture whose
/// swap format is `format`: typed stores to BGRA are optional in D3D12, so
/// BGRA becomes RGBA (the shader reads and writes colors by name, so the
/// picture keeps its colors).
pub(crate) fn result_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    if format == DXGI_FORMAT_B8G8R8A8_UNORM {
        DXGI_FORMAT_R8G8B8A8_UNORM
    } else {
        format
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{
        HostGpu, HostTextures, TextureCopyLocation, TextureFootprint, TextureState,
    };

    #[test]
    fn generated_and_real_pictures_share_the_active_viewport() {
        let Some(host) = crate::host::host() else {
            assert!(
                !crate::switch::on("TARPON_TEST_NO_SKIP"),
                "viewport readback needs D3D12"
            );
            return;
        };
        const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        const W: u32 = 16;
        const H: u32 = 9;
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let compose = Compositor::new(&host.device).unwrap();
        let upload = host.new_list().unwrap();
        let mut keep = Vec::new();
        // The middle position is the synthetic interpolator's output. Moving
        // the foreground uncovers the patterned background behind its left edge.
        let frames = [1, 3, 5].map(|left| {
            (0..W * H)
                .map(|p| {
                    let (x, y) = (p % W, p / W);
                    if (left..left + 4).contains(&x) && (2..7).contains(&y) {
                        [240, 32, 16, 255]
                    } else {
                        [x as u8 * 8, y as u8 * 16, 96, 255]
                    }
                })
                .collect::<Vec<_>>()
        });
        let pictures = frames
            .each_ref()
            .map(|pixels| texture(W, H, pixels, &upload, &mut keep));
        let mut ui = [[0; 4]; (W * H) as usize];
        ui[1] = [32, 240, 64, 255];
        let overlay = texture(W, H, &ui, &upload, &mut keep);
        upload.close();
        host.execute(&[&upload]);

        for (width, height) in [(16, 9), (16, 20), (26, 9)] {
            assert_eq!(fit_picture((W, H), (width, height)), (W, H));
            let origin = ((width - W) / 2, (height - H) / 2);
            let pass = PresentPass {
                compositor: &compose,
                target: result_texture(&host.device, width.into(), height, format).unwrap(),
                format,
                overlay: Some((&overlay, READ.0 as u32, format)),
                grade: None,
                hud: None,
            };
            let footprint = rgba8_footprint(width, height);
            let stride = footprint.row_pitch;
            let readback = buffer(
                D3D12_HEAP_TYPE_READBACK,
                u64::from(stride) * u64::from(height),
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            for (picture, expected) in pictures.iter().zip(&frames) {
                let run = host.new_list().unwrap();
                let (source, after) = prepare_present_source(
                    &host.device,
                    &run,
                    (picture, format, READ),
                    READ,
                    Some(&pass),
                );
                run.copy_texture_region(
                    &TextureCopyLocation::PlacedFootprint {
                        resource: &readback,
                        footprint,
                    },
                    0,
                    0,
                    0,
                    &TextureCopyLocation::Subresource {
                        resource: &source,
                        index: 0,
                    },
                    None,
                );
                run.texture_barrier(
                    &source,
                    TextureState::COPY_SOURCE,
                    TextureState(after.0 as u32),
                );
                run.close();
                host.execute(&[&run]);
                let mut data = std::ptr::null_mut();
                // SAFETY: the readback has finished and the validated pitch spans every row.
                unsafe { readback.Map(0, None, Some(&mut data)).unwrap() };
                for y in 0..height {
                    for x in 0..width {
                        let expected = if (origin.0..origin.0 + W).contains(&x)
                            && (origin.1..origin.1 + H).contains(&y)
                        {
                            let i = ((y - origin.1) * W + x - origin.0) as usize;
                            if ui[i][3] != 0 { ui[i] } else { expected[i] }
                        } else {
                            [0, 0, 0, 255]
                        };
                        // SAFETY: x and y are within the mapped footprint.
                        let actual =
                            unsafe { *data.cast::<[u8; 4]>().add((y * stride / 4 + x) as usize) };
                        assert_eq!(actual, expected, "canvas {width}x{height}, texel {x},{y}");
                    }
                }
                // SAFETY: this test owns the mapped buffer.
                unsafe { readback.Unmap(0, None) };
            }
            eprintln!("verified moving edges, exposed background and UI on {width}x{height}");
        }
    }

    /// A buffer of `len` bytes in `heap`, in `state`.
    fn buffer(heap: D3D12_HEAP_TYPE, len: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let device = &crate::host::host().unwrap().device;
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: heap,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: len,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut buffer,
                )
                .unwrap();
        }
        buffer.unwrap()
    }

    fn rgba8_footprint(width: u32, height: u32) -> TextureFootprint {
        TextureFootprint {
            offset: 0,
            format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32,
            width,
            height,
            depth: 1,
            row_pitch: (width * 4).next_multiple_of(256),
        }
    }

    /// An 8-bit RGBA texture of `width` x `height` holding `texels`, left
    /// in the non-pixel shader resource state; its upload buffer is kept.
    fn texture<L: HostTextures<Resource = ID3D12Resource>>(
        width: u32,
        height: u32,
        texels: &[[u8; 4]],
        list: &L,
        keep: &mut Vec<ID3D12Resource>,
    ) -> ID3D12Resource {
        let device = &crate::host::host().unwrap().device;
        let texture =
            result_texture(device, width.into(), height, DXGI_FORMAT_R8G8B8A8_UNORM).unwrap();
        let upload = buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            u64::from((width * 4).next_multiple_of(256)) * u64::from(height),
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a mapped upload buffer written in bounds.
        unsafe {
            upload.Map(0, None, Some(&mut data)).unwrap();
            for y in 0..height {
                for x in 0..width {
                    let at = data
                        .cast::<u8>()
                        .add((y * (width * 4).next_multiple_of(256) + x * 4) as usize);
                    std::ptr::copy_nonoverlapping(texels[(y * width + x) as usize].as_ptr(), at, 4);
                }
            }
        }
        list.texture_barrier(
            &texture,
            TextureState::UNORDERED_ACCESS,
            TextureState::COPY_DEST,
        );
        list.copy_texture_region(
            &TextureCopyLocation::Subresource {
                resource: &texture,
                index: 0,
            },
            0,
            0,
            0,
            &TextureCopyLocation::PlacedFootprint {
                resource: &upload,
                footprint: rgba8_footprint(width, height),
            },
            None,
        );
        list.texture_barrier(
            &texture,
            TextureState::COPY_DEST,
            TextureState::NON_PIXEL_SHADER_RESOURCE,
        );
        keep.push(upload);
        texture
    }

    #[test]
    fn the_present_scale_multiplies_the_client_size() {
        assert_eq!(parse_scale("2"), Some(2));
        assert_eq!(parse_scale(" 1 "), Some(1));
        assert_eq!(parse_scale("0"), None);
        assert_eq!(parse_scale("5"), None);
        assert_eq!(parse_scale("1.5"), None);
        assert_eq!(scaled_target((1720, 938), 1), (1720, 938));
        assert_eq!(scaled_target((1720, 938), 2), (3440, 1876));
        // A 4K picture in a 1720x938-point window on a Retina display: fitted
        // into 3440x1876 pixels, not 1720x938.
        assert_eq!(
            size_for_target((3840, 2160), scaled_target((1720, 938), 2), None),
            (3440, 1876)
        );
    }

    #[test]
    fn the_presentation_cap_preserves_aspect_and_never_enlarges() {
        let cap = Some((1280, 720));
        let source = (1920, 1080);
        assert_eq!(size_for_target(source, (3840, 2160), cap), (1280, 720));
        assert_eq!(size_for_target(source, (1024, 768), cap), (960, 720));
        assert_eq!(size_for_target(source, (2560, 1080), cap), (1280, 540));
        assert_eq!(size_for_target(source, (640, 360), cap), (640, 360));
        assert_eq!(size_for_target((640, 360), (1280, 720), cap), (640, 360));
        assert_eq!(size_for_target(source, (1, 1440), cap), (1, 720));
    }

    #[test]
    fn uncapped_presentation_uses_the_client_size() {
        let source = (1280, 720);
        for client in [(3840, 2160), (1920, 1200), (640, 360), (1023, 575)] {
            assert_eq!(size_for_target(source, client, None), client);
        }
    }

    #[test]
    fn scaling_filters_each_plane_at_its_own_resolution() {
        check_presented_pixels((12, 6), (12, 6));
        check_presented_pixels((32, 16), (32, 16));
    }

    #[test]
    fn different_client_aspects_center_the_picture_and_overlay_inside_black_bars() {
        check_presented_pixels((12, 10), (12, 6));
        check_presented_pixels((20, 6), (12, 6));
    }

    fn check_presented_pixels((w, h): (u32, u32), (image_w, image_h): (u32, u32)) {
        let Some(host) = crate::host::host() else {
            return;
        };
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let compositor = Compositor::new(&host.device).unwrap();
        let left = (w - image_w) / 2;
        let top = (h - image_h) / 2;
        let stride = (w * 4).next_multiple_of(256);
        let picture_pixel = |x: u32, y: u32| [16 * x as u8, 32 * y as u8, 37, 77];
        let overlay_pixel = |x: u32, y: u32| [21, 8 * x as u8, 16 * y as u8, 255];
        let upload = host.new_list().unwrap();
        let mut keep = Vec::new();
        let picture_texels: Vec<_> = (0..128).map(|n| picture_pixel(n % 16, n / 16)).collect();
        let overlay_texels: Vec<_> = (0..512).map(|n| overlay_pixel(n % 32, n / 32)).collect();
        let picture = texture(16, 8, &picture_texels, &upload, &mut keep);
        let overlay = texture(32, 16, &overlay_texels, &upload, &mut keep);
        upload.close();
        host.execute(&[&upload]);
        for blend in [false, true] {
            let run = host.new_list().unwrap();
            let result = result_texture(&host.device, u64::from(w), h, format).unwrap();
            compositor.record(
                &host.device,
                &run,
                (&picture, format),
                blend.then_some((&overlay, format)),
                &result,
                format,
                None,
                None,
            );
            let back = buffer(
                D3D12_HEAP_TYPE_READBACK,
                u64::from(stride) * u64::from(h),
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            run.texture_barrier(
                &result,
                TextureState::UNORDERED_ACCESS,
                TextureState::COPY_SOURCE,
            );
            run.copy_texture_region(
                &TextureCopyLocation::PlacedFootprint {
                    resource: &back,
                    footprint: rgba8_footprint(w, h),
                },
                0,
                0,
                0,
                &TextureCopyLocation::Subresource {
                    resource: &result,
                    index: 0,
                },
                None,
            );
            run.close();
            host.execute(&[&run]);
            let mut data = std::ptr::null_mut();
            // SAFETY: the copy finished and the buffer stays mapped through the checks.
            unsafe { back.Map(0, None, Some(&mut data)) }.unwrap();
            for y in 0..h {
                for x in 0..w {
                    let mut expected = [0, 0, 0, 255];
                    if (left..left + image_w).contains(&x) && (top..top + image_h).contains(&y) {
                        let u = (f64::from(x - left) + 0.5) / f64::from(image_w);
                        let v = (f64::from(y - top) + 0.5) / f64::from(image_h);
                        // Bilinear sampling of a linear gradient is the
                        // gradient evaluated at the clamped sample position.
                        let sample = |t: f64, size: f64, step: f64| {
                            ((t * size - 0.5).clamp(0.0, size - 1.0) * step).round() as u8
                        };
                        expected = if blend {
                            [21, sample(u, 32.0, 8.0), sample(v, 16.0, 16.0), 255]
                        } else {
                            [sample(u, 16.0, 16.0), sample(v, 8.0, 32.0), 37, 77]
                        };
                    }
                    // SAFETY: x and y are inside the mapped output footprint.
                    let actual =
                        unsafe { *data.cast::<[u8; 4]>().add((y * stride / 4 + x) as usize) };
                    assert!(
                        actual.iter().zip(expected).all(|(a, b)| a.abs_diff(b) <= 1),
                        "pixel {x},{y}, overlay {blend}: {actual:?} vs {expected:?}"
                    );
                }
            }
            // SAFETY: this test owns the finished readback.
            unsafe { back.Unmap(0, None) };
        }
        eprintln!(
            "verified {image_w}x{image_h} image on {w}x{h} output with and without the overlay"
        );
    }

    #[test]
    fn the_sharpening_is_read_bounded_and_packed_above_the_grade_bit() {
        assert_eq!(parse_sharpen(""), None);
        assert_eq!(parse_sharpen("0"), None);
        assert_eq!(parse_sharpen("-1"), None);
        assert_eq!(parse_sharpen("x"), None);
        assert_eq!(parse_sharpen("0.25"), Some(0.25));
        assert_eq!(parse_sharpen("9"), Some(1.0));
        assert_eq!(sharpen_bits(None), 0);
        assert_eq!(sharpen_bits(Some(0.25)), 250 << 8);
        assert_eq!(sharpen_bits(Some(1.0)) & 1, 0, "bit 0 stays the grade's");
    }

    #[test]
    fn the_grade_is_read_bounded_and_neutral_is_none() {
        assert_eq!(parse_grade(""), None);
        assert_eq!(parse_grade("0"), None);
        assert_eq!(parse_grade("off"), None);
        assert_eq!(parse_grade("1,0,0"), None);
        assert_eq!(parse_grade("1.1, 0.25, 0.1"), Some([1.1, 0.25, 0.1]));
        assert_eq!(parse_grade("1.2"), Some([1.2, 0.0, 0.0]));
        assert_eq!(parse_grade("9,x,-5"), Some([3.0, 0.0, -1.0]));
        assert!(gradable(DXGI_FORMAT_R8G8B8A8_UNORM));
        assert!(gradable(DXGI_FORMAT_R10G10B10A2_UNORM));
        assert!(!gradable(DXGI_FORMAT_R16G16B16A16_FLOAT));
    }

    /// A 4x4 picture whose first row is a vivid orange and the rest a mid
    /// gray, graded with more saturation: the orange moves away from its
    /// own gray, the gray and the alpha stay.
    #[test]
    fn the_grade_moves_colors_and_keeps_grays() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let device = &host.device;
        let compositor = Compositor::new(device).expect("the pass compiles");
        let run = host.new_list().unwrap();
        let mut keep = Vec::new();
        let mut texels = [[128, 128, 128, 77]; 16];
        texels[..4].fill([200, 100, 50, 77]);
        let picture = texture(4, 4, &texels, &run, &mut keep);
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let result = result_texture(device, 4, 4, format).unwrap();
        compositor.record(
            device,
            &run,
            (&picture, format),
            None,
            &result,
            format,
            Some([1.5, 0.0, 0.0]),
            None,
        );
        let back = buffer(
            D3D12_HEAP_TYPE_READBACK,
            256 * 4,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        run.texture_barrier(
            &result,
            TextureState::UNORDERED_ACCESS,
            TextureState::COPY_SOURCE,
        );
        run.copy_texture_region(
            &TextureCopyLocation::PlacedFootprint {
                resource: &back,
                footprint: rgba8_footprint(4, 4),
            },
            0,
            0,
            0,
            &TextureCopyLocation::Subresource {
                resource: &result,
                index: 0,
            },
            None,
        );
        run.close();
        host.execute(&[&run]);
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a finished readback buffer.
        unsafe { back.Map(0, None, Some(&mut data)) }.unwrap();
        // SAFETY: inside the mapped buffer: 4 rows at a 256-byte pitch.
        let texel = |x: usize, y: usize| unsafe { *data.cast::<[u8; 4]>().add(y * 64 + x) };
        // Luma 0.4614: each channel goes 1.5 times as far from it.
        let vivid = texel(1, 0);
        assert!(
            vivid
                .iter()
                .zip([241, 91, 16, 77])
                .all(|(a, b)| a.abs_diff(b) <= 1),
            "saturated orange: {vivid:?}"
        );
        let gray = texel(2, 2);
        assert!(
            gray.iter()
                .zip([128, 128, 128, 77])
                .all(|(a, b)| a.abs_diff(b) <= 1),
            "a gray stays: {gray:?}"
        );
    }

    /// A soft edge (80 80 110 140 140 ... in every row) sharpened at full
    /// strength: the pixel on the dark foot of the ramp goes darker and the
    /// one on the bright shoulder brighter, a flat area stays, with no
    /// sharpening the picture is as it was.
    #[test]
    fn the_sharpening_steepens_a_soft_edge_and_keeps_flat_areas() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let device = &host.device;
        let compositor = Compositor::new(device).expect("the pass compiles");
        let row = [60u8, 60, 90, 120, 150, 150, 150, 150];
        let mut texels = [[0u8; 4]; 64];
        for (i, t) in texels.iter_mut().enumerate() {
            let v = row[i % 8];
            *t = [v, v, v, 255];
        }
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let run_with = |sharpen: Option<f32>| -> Vec<u8> {
            let run = host.new_list().unwrap();
            let mut keep = Vec::new();
            let picture = texture(8, 8, &texels, &run, &mut keep);
            let result = result_texture(device, 8, 8, format).unwrap();
            compositor.record_sharpened(
                device,
                &run,
                (&picture, format),
                None,
                &result,
                format,
                None,
                sharpen,
                None,
            );
            let back = buffer(
                D3D12_HEAP_TYPE_READBACK,
                256 * 8,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            run.texture_barrier(
                &result,
                TextureState::UNORDERED_ACCESS,
                TextureState::COPY_SOURCE,
            );
            run.copy_texture_region(
                &TextureCopyLocation::PlacedFootprint {
                    resource: &back,
                    footprint: rgba8_footprint(8, 8),
                },
                0,
                0,
                0,
                &TextureCopyLocation::Subresource {
                    resource: &result,
                    index: 0,
                },
                None,
            );
            run.close();
            host.execute(&[&run]);
            let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: a finished readback buffer.
            unsafe { back.Map(0, None, Some(&mut data)) }.unwrap();
            // SAFETY: inside the mapped buffer: 8 rows at a 256-byte pitch.
            (0..8)
                .map(|x| unsafe { data.cast::<u8>().add(4 * 3 * 64 + x * 4).read() })
                .collect()
        };
        let plain = run_with(None);
        assert_eq!(plain, row.to_vec(), "no sharpening: as it was");
        let sharp = run_with(Some(1.0));
        assert!(sharp[1] < row[1], "dark foot goes darker: {sharp:?}");
        assert_eq!(sharp[2], row[2], "the middle of a straight ramp stays: {sharp:?}");
        assert!(sharp[4] > row[4], "bright shoulder goes brighter: {sharp:?}");
        assert_eq!((sharp[0], sharp[7]), (row[0], row[7]), "flat sides stay: {sharp:?}");
    }

    /// An 8x8 picture shown on a 4x4 canvas (a resampled picture, the
    /// `TARPON_PRESENT_SCALE=2` case) is sharpened after the resampling: the
    /// resampled row 60 105 150 150 keeps its straight middle, its dark foot
    /// goes darker and its bright shoulder brighter; with no sharpening it
    /// is just the resampled row.
    #[test]
    fn a_resampled_picture_is_sharpened_on_what_the_canvas_shows() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let device = &host.device;
        let compositor = Compositor::new(device).expect("the pass compiles");
        let row = [60u8, 60, 90, 120, 150, 150, 150, 150];
        let mut texels = [[0u8; 4]; 64];
        for (i, t) in texels.iter_mut().enumerate() {
            let v = row[i % 8];
            *t = [v, v, v, 255];
        }
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let run_with = |sharpen: Option<f32>| -> Vec<u8> {
            let run = host.new_list().unwrap();
            let mut keep = Vec::new();
            let picture = texture(8, 8, &texels, &run, &mut keep);
            let result = result_texture(device, 4, 4, format).unwrap();
            compositor.record_sharpened(
                device,
                &run,
                (&picture, format),
                None,
                &result,
                format,
                None,
                sharpen,
                None,
            );
            let back = buffer(
                D3D12_HEAP_TYPE_READBACK,
                256 * 4,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            run.texture_barrier(
                &result,
                TextureState::UNORDERED_ACCESS,
                TextureState::COPY_SOURCE,
            );
            run.copy_texture_region(
                &TextureCopyLocation::PlacedFootprint {
                    resource: &back,
                    footprint: rgba8_footprint(4, 4),
                },
                0,
                0,
                0,
                &TextureCopyLocation::Subresource {
                    resource: &result,
                    index: 0,
                },
                None,
            );
            run.close();
            host.execute(&[&run]);
            let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: a finished readback buffer.
            unsafe { back.Map(0, None, Some(&mut data)) }.unwrap();
            // SAFETY: inside the mapped buffer: 4 rows at a 256-byte pitch.
            (0..4)
                .map(|x| unsafe { data.cast::<u8>().add(256 * 2 + x * 4).read() })
                .collect()
        };
        let plain = run_with(None);
        for (got, want) in plain.iter().zip([60u8, 105, 150, 150]) {
            assert!(got.abs_diff(want) <= 1, "resampled as it was: {plain:?}");
        }
        let sharp = run_with(Some(1.0));
        assert!(sharp[0] < plain[0], "dark foot goes darker: {sharp:?}");
        assert!(sharp[1].abs_diff(plain[1]) <= 1, "the middle stays: {sharp:?}");
        assert!(sharp[2] > plain[2], "bright shoulder goes brighter: {sharp:?}");
        assert_eq!(sharp[3], plain[3], "flat side stays: {sharp:?}");
    }

    /// A 4x4 red picture under a 2x2 overlay whose top-left texel is opaque
    /// green, top-right half-transparent blue and the rest clear.
    #[test]
    fn the_overlay_is_blended_over_the_picture() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let device = &host.device;
        let compositor = Compositor::new(device).expect("the pass compiles");
        let run = host.new_list().unwrap();
        let mut keep = Vec::new();
        let picture = texture(4, 4, &[[255, 0, 0, 255]; 16], &run, &mut keep);
        let clear = [255, 255, 255, 0];
        let overlay = texture(
            2,
            2,
            &[[0, 255, 0, 255], [0, 0, 255, 128], clear, clear],
            &run,
            &mut keep,
        );
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let result = result_texture(device, 4, 4, format).unwrap();
        compositor.record(
            device,
            &run,
            (&picture, format),
            Some((&overlay, format)),
            &result,
            format,
            None,
            None,
        );
        let back = buffer(
            D3D12_HEAP_TYPE_READBACK,
            256 * 4,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        run.texture_barrier(
            &result,
            TextureState::UNORDERED_ACCESS,
            TextureState::COPY_SOURCE,
        );
        run.copy_texture_region(
            &TextureCopyLocation::PlacedFootprint {
                resource: &back,
                footprint: rgba8_footprint(4, 4),
            },
            0,
            0,
            0,
            &TextureCopyLocation::Subresource {
                resource: &result,
                index: 0,
            },
            None,
        );
        run.close();
        host.execute(&[&run]);
        let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: a finished readback buffer.
        unsafe { back.Map(0, None, Some(&mut data)) }.unwrap();
        // SAFETY: inside the mapped buffer: 4 rows at a 256-byte pitch.
        let texel = |x: usize, y: usize| unsafe { *data.cast::<[u8; 4]>().add(y * 64 + x) };
        assert_eq!(texel(0, 0), [0, 255, 0, 255]);
        let half = texel(3, 0);
        assert!(
            half[0].abs_diff(127) <= 1 && half[1] == 0 && half[2].abs_diff(128) <= 1,
            "half blue over red: {half:?}"
        );
        assert_eq!(texel(3, 3), [255, 0, 0, 255]);
        let mixed = texel(1, 1);
        assert!(
            mixed
                .iter()
                .zip([88, 143, 24, 255])
                .all(|(a, b)| a.abs_diff(b) <= 1),
            "filter the alpha-weighted colors at the boundary with clear texels: {mixed:?}"
        );
    }

    /// The overlay's pass draws what the CPU drawing of the same words does.
    #[test]
    fn the_overlay_is_drawn_over_the_final_picture_as_the_cpu_drawing_is() {
        use tarpon_core::overlay::screen::{Screen, color};
        let Some(host) = crate::host::host() else {
            assert!(
                !crate::switch::on("TARPON_TEST_NO_SKIP"),
                "the overlay's pass needs D3D12"
            );
            return;
        };
        tarpon_core::logging::init("warn");
        let device = &host.device;
        if let Err(e) = HudPipeline::new(device) {
            panic!("the overlay's pipeline could not be made: {e}");
        }
        const W: u32 = 200;
        const H: u32 = 110;
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let texels: Vec<[u8; 4]> = (0..W * H)
            .map(|p| [(p % W) as u8, (p / W * 2) as u8, 90, 255])
            .collect();
        let compositor = Compositor::new(device).expect("the pass compiles");
        let mut keep = Vec::new();
        let upload = host.new_list().unwrap();
        let picture = texture(W, H, &texels, &upload, &mut keep);
        upload.close();
        host.execute(&[&upload]);

        let mut screen = Screen::new(14, 3);
        screen.put(0, 0, "TARPON MENU", color::GREEN, 0);
        screen.put(0, 1, "g{[~|", color::WHITE, color::SELECT);
        screen.fill_row(2, color::SELECT);
        screen.put(1, 2, "AzQ09", color::YELLOW, color::SELECT);
        for scale in [1, 2] {
            let origin = (8 * scale, 6 * scale);
            let words = screen.words(origin, scale);
            let mut hud = HudUpload::new(device).expect("the words' buffers");
            let frame = hud.write(&words).expect("the words fit");
            let run = host.new_list().unwrap();
            let result = result_texture(device, u64::from(W), H, format).unwrap();
            compositor.record(
                device,
                &run,
                (&picture, format),
                None,
                &result,
                format,
                None,
                Some(&frame),
            );
            let footprint = rgba8_footprint(W, H);
            let stride = footprint.row_pitch;
            let back = buffer(
                D3D12_HEAP_TYPE_READBACK,
                u64::from(stride) * u64::from(H),
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            run.texture_barrier(
                &result,
                TextureState::UNORDERED_ACCESS,
                TextureState::COPY_SOURCE,
            );
            run.copy_texture_region(
                &TextureCopyLocation::PlacedFootprint {
                    resource: &back,
                    footprint,
                },
                0,
                0,
                0,
                &TextureCopyLocation::Subresource {
                    resource: &result,
                    index: 0,
                },
                None,
            );
            run.close();
            host.execute(&[&run]);
            let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: a finished readback buffer.
            unsafe { back.Map(0, None, Some(&mut data)) }.unwrap();
            let (pw, ph) = screen.panel_size(scale);
            let mut worst = 0u8;
            let mut inside = 0;
            for y in 0..H {
                for x in 0..W {
                    // SAFETY: inside the mapped buffer: H rows at the pitch.
                    let got = unsafe {
                        *data
                            .cast::<u8>()
                            .add((y * stride + x * 4) as usize)
                            .cast::<[u8; 4]>()
                    };
                    let under = texels[(y * W + x) as usize];
                    let in_panel =
                        x >= origin.0 && y >= origin.1 && x < origin.0 + pw && y < origin.1 + ph;
                    let want = if in_panel {
                        inside += 1;
                        screen.shade(
                            (x - origin.0, y - origin.1),
                            scale,
                            [under[0], under[1], under[2]],
                        )
                    } else {
                        [under[0], under[1], under[2]]
                    };
                    for c in 0..3 {
                        worst = worst.max(got[c].abs_diff(want[c]));
                    }
                    assert_eq!(got[3], 255, "alpha at {x},{y}");
                    assert!(
                        got[..3].iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 2),
                        "scale {scale} pixel {x},{y}: got {got:?}, the CPU drawing {want:?}"
                    );
                }
            }
            // SAFETY: this test owns the mapped buffer.
            unsafe { back.Unmap(0, None) };
            eprintln!(
                "overlay at scale {scale}: {inside} pixels in the panel, largest difference {worst}"
            );
            assert!(inside > 1000);
        }
    }
}
