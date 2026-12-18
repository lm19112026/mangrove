//! Textures: Metal textures for D3D12's, their views as converter entries
//! (cached Metal texture views, by what they view), typed buffer views
//! (texture-buffer views over a buffer), footprints, copies and samplers.

use std::collections::HashMap;

use super::*;
use tarpon_metal::{
    DescriptorEntry, IDENTITY, SamplerInfo, Swizzle, TextureInfo, texture_type, texture_usage,
};
use windows::Win32::Graphics::Dxgi::Common::*;

/// A Metal texture for a D3D12 texture description, and its resource ID.
pub(crate) fn texture(
    gpu: &Gpu,
    desc: &D3D12_RESOURCE_DESC,
) -> windows_core::Result<(Handle, u64, u32, u32)> {
    let (mut info, mips, slices) = describe(desc)?;
    let t = match plain_texture(gpu, &mut info) {
        Some(t) => t,
        // SAFETY: a winemetal call; `info` outlives it.
        None => unsafe { (gpu.wm.MTLDevice_newTexture)(gpu.device, &mut info) },
    };
    if t == 0 {
        return Err(E_OUTOFMEMORY.into());
    }
    audit_texture(desc);
    exact_count(desc);
    if trace_on() {
        eprintln!(
            "tarpon-d3d12 trace: texture {t:#x} id {:#x} {:?} {}x{}",
            info.gpu_resource_id, desc.Format, info.width, info.height
        );
    }
    Ok((t, info.gpu_resource_id, mips, slices))
}

/// `TARPON_DEPTH_PLAIN=1` (off by default): depth and depth-stencil
/// textures are made with `allowGPUOptimizedContents = NO`, through
/// tarponmsc (winemetal cannot ask for it). Only the memory layout
/// changes: every value read, written, tested, cleared or copied is the
/// same. Measured on the M5 Max (GPUMEM, 13 Dec 2026): a depth texture's
/// optimized layout makes scattered reads slow whatever its usage bits or
/// storage mode; the title's 634a9e3a, which reads the scene depth 22 times
/// a pixel at spiral offsets, takes 2.64 ms a dispatch with the depth as
/// made by default and 1.55 ms plain, with the same outputs bit for bit
/// (replay of its capture). Reads at a pixel's own texel cost the same.
/// A tarponmsc without the call leaves every texture as before and says
/// so once. Textures made here bypass the VA ledger's texture log
/// (`TARPON_VA_LEDGER`).
pub(crate) fn depth_plain() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_DEPTH_PLAIN").is_ok_and(|v| v == "1");
        if on {
            let line = "tarpon-d3d12: depth textures made without GPU-optimized contents \
                        (TARPON_DEPTH_PLAIN=1)";
            eprintln!("{line}");
            tracing::info!("{line}");
        }
        on
    })
}

/// Whether a texture of Metal format `metal` is made plain when the switch
/// says `on`: depth formats only (their reads are what the optimized
/// layout slows; colour textures keep theirs).
pub(crate) fn wants_plain(on: bool, metal: u32) -> bool {
    on && formats::is_depth(metal)
}

/// The texture `info` describes made plain by tarponmsc, where
/// [`depth_plain`] wants it ([`wants_plain`]) and tarponmsc can; `None`
/// for winemetal's usual texture. Metal's refusal falls back too (told
/// once).
fn plain_texture(gpu: &Gpu, info: &mut TextureInfo) -> Option<Handle> {
    if !wants_plain(depth_plain(), info.pixel_format) {
        return None;
    }
    static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static TOLD: std::sync::Once = std::sync::Once::new();
    let Some(msc) = gpu.msc.filter(|m| m.has_plain_texture()) else {
        TOLD.call_once(|| {
            let line = "tarpon-d3d12: TARPON_DEPTH_PLAIN=1, but this tarponmsc makes no plain \
                        textures (tools/macos/build-tarponmsc.sh): depth textures made as before";
            eprintln!("{line}");
            tracing::warn!("{line}");
        });
        return None;
    };
    // SAFETY: tarponmsc's call on our live device; `info` outlives it.
    match unsafe { msc.plain_texture(gpu.device, info) } {
        Ok(t) => {
            let n = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if n == 1 || n.is_power_of_two() && n >= 64 {
                let line = format!(
                    "tarpon-d3d12: depth textures made plain: {n} (format {}, {}x{})",
                    info.pixel_format, info.width, info.height
                );
                eprintln!("{line}");
                tracing::info!("{line}");
            }
            Some(t)
        }
        Err(why) => {
            static REFUSED: std::sync::Once = std::sync::Once::new();
            REFUSED.call_once(|| {
                let line = format!(
                    "tarpon-d3d12: a plain depth texture was refused ({why}): made as before"
                );
                eprintln!("{line}");
                tracing::warn!("{line}");
            });
            None
        }
    }
}

/// The full chain of a volume whose level count was left unspecified.
pub(crate) fn auto_volume_mips(desc: &D3D12_RESOURCE_DESC) -> Option<u32> {
    (desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D && desc.MipLevels == 0).then(|| {
        desc.Width
            .max(u64::from(desc.Height))
            .max(u64::from(desc.DepthOrArraySize))
            .max(1)
            .ilog2()
            + 1
    })
}

/// The Metal texture a D3D12 texture description makes, its levels and
/// its slices.
pub(crate) fn describe(
    desc: &D3D12_RESOURCE_DESC,
) -> windows_core::Result<(TextureInfo, u32, u32)> {
    let format = formats::of_resource(desc).ok_or_else(|| {
        eprintln!("tarpon-d3d12: no Metal format for {:?}", desc.Format);
        windows_core::Error::from(E_INVALIDARG)
    })?;
    let (w, h) = (desc.Width as u32, desc.Height.max(1));
    let mips = if desc.SampleDesc.Count > 1 {
        1
    } else if desc.MipLevels == 0 {
        auto_volume_mips(desc).unwrap_or_else(|| w.max(h).max(1).ilog2() + 1)
    } else {
        u32::from(desc.MipLevels)
    };
    let (kind, depth, slices) = match desc.Dimension {
        // A 1D texture is a 2D texture one texel high: the converter reads
        // `Texture1D` as one (Metal's 1D textures take no level of detail
        // and no mipmaps), and a 1D texture where it reads a 2D one reads as
        // nothing.
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => {
            if desc.DepthOrArraySize > 1 {
                (texture_type::D2_ARRAY, 1, u32::from(desc.DepthOrArraySize))
            } else {
                (texture_type::D2, 1, 1)
            }
        }
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => {
            (texture_type::D3, u32::from(desc.DepthOrArraySize), 1)
        }
        _ => {
            let ms = desc.SampleDesc.Count > 1;
            match (desc.DepthOrArraySize > 1, ms) {
                (true, true) => (
                    texture_type::D2_MS_ARRAY,
                    1,
                    u32::from(desc.DepthOrArraySize),
                ),
                (true, false) => (texture_type::D2_ARRAY, 1, u32::from(desc.DepthOrArraySize)),
                (false, true) => (texture_type::D2_MS, 1, 1),
                (false, false) => (texture_type::D2, 1, 1),
            }
        }
    };
    let usage = effective_usage(desc, format.metal);
    let info = TextureInfo {
        pixel_format: format.metal,
        width: w.max(1),
        height: h,
        depth,
        array_length: slices,
        bits: TextureInfo::bits(kind, mips, desc.SampleDesc.Count.max(1), usage),
        options: tarpon_metal::STORAGE_PRIVATE | crate::untracked(),
        ..Default::default()
    };
    Ok((info, mips, slices))
}

/// The `WMTTextureUsage` of a texture of `desc` in Metal pixel format
/// `metal`.
pub(crate) fn usage(desc: &D3D12_RESOURCE_DESC, metal: u32) -> u32 {
    let mut usage = texture_usage::SHADER_READ | texture_usage::PIXEL_FORMAT_VIEW;
    if desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
        usage |= texture_usage::SHADER_WRITE;
        // no RG32Uint: needs 64-bit texture atomics (not on M1), and
        // we never report them, so no shader asks for them
        if matches!(metal, 53 | 54) {
            usage |= texture_usage::SHADER_ATOMIC;
        }
    }
    if desc.Flags.0
        & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0)
        != 0
    {
        usage |= texture_usage::RENDER_TARGET;
    }
    usage
}

/// What [`TARPON_TEXTURE_USAGE_TIGHT`](usage_tight) says (off by default).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tight {
    Off,
    /// Count what would change, change nothing.
    Check,
    On,
}

/// `TARPON_TEXTURE_USAGE_TIGHT` (off by default; P-C4 of
/// `plan-30fps-2026-12-07.md`): Metal's lossless compression of a texture
/// stays off with `MTLTextureUsageShaderWrite`,
/// `MTLTextureUsagePixelFormatView` and shared storage, and every texture
/// here was made with `PIXEL_FORMAT_VIEW` whatever its views need. The
/// switch takes that usage bit off the textures no typed view of another
/// format comes for (a concrete format: its views are of their own format;
/// [`typed_views_come`] names the two cases where one comes), so those keep
/// their compression. `SHADER_WRITE` and `SHADER_ATOMIC` are the UAV
/// flag's doing and stay with it; `RENDER_TARGET` with the render-target and
/// depth-stencil flags; `SHADER_READ` always. Shared storage: no title
/// texture is made shared (they are all `STORAGE_PRIVATE`; a texture-buffer
/// view is shared by its nature, as it views a buffer). `1` takes the bit
/// off, `check` logs per texture what it would take off and why and changes
/// nothing. The audit's word per texture is [`Audit`]; [`texture`] logs it.
pub(crate) fn usage_tight() -> Tight {
    static TIGHT: OnceLock<Tight> = OnceLock::new();
    *TIGHT.get_or_init(
        || match std::env::var("TARPON_TEXTURE_USAGE_TIGHT").as_deref() {
            Ok("1") => {
                let line = "tarpon-d3d12: textures carry less usage where no view of another \
                            format needs it (TARPON_TEXTURE_USAGE_TIGHT=1)";
                eprintln!("{line}");
                tracing::info!("{line}");
                Tight::On
            }
            Ok("check") => {
                let line = "tarpon-d3d12: textures carry less usage where no view of another \
                            format needs it (check: TARPON_TEXTURE_USAGE_TIGHT=check, nothing \
                            changes)";
                eprintln!("{line}");
                tracing::info!("{line}");
                Tight::Check
            }
            _ => Tight::Off,
        },
    )
}

/// `TARPON_ALIAS_SHARE_E5=1` (startup switch, off by default; `tarpon-gpu`
/// reads it too): a texture the title writes as `R32_UINT` (with the UAV
/// flag) or reads as `R9G9B9E5_SHAREDEXP` is viewed as the other one, so it
/// keeps `PIXEL_FORMAT_VIEW` under every usage level.
pub(crate) fn e5_share() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_ALIAS_SHARE_E5").is_ok_and(|v| v != "0"))
}

/// Whether `desc` is one side of the pair [`e5_share`] bridges.
fn e5_pair(desc: &D3D12_RESOURCE_DESC) -> bool {
    e5_share()
        && (desc.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP
            || (desc.Format == DXGI_FORMAT_R32_UINT
                && desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0))
}

/// Whether a typed view of another format comes for a texture of `desc` in
/// Metal format `metal`: a typeless resource's typed views name their own
/// formats ([`formats::of`]), and a depth-stencil texture's stencil plane is
/// a view of `X32_Stencil8` ([`plane_texture`]).
fn typed_views_come(desc: &D3D12_RESOURCE_DESC, metal: u32) -> bool {
    matches!(
        desc.Format,
        DXGI_FORMAT_R32G32B32A32_TYPELESS
            | DXGI_FORMAT_R16G16B16A16_TYPELESS
            | DXGI_FORMAT_R32G32_TYPELESS
            | DXGI_FORMAT_R10G10B10A2_TYPELESS
            | DXGI_FORMAT_R8G8B8A8_TYPELESS
            | DXGI_FORMAT_R16G16_TYPELESS
            | DXGI_FORMAT_R32_TYPELESS
            | DXGI_FORMAT_R8G8_TYPELESS
            | DXGI_FORMAT_R16_TYPELESS
            | DXGI_FORMAT_R8_TYPELESS
            | DXGI_FORMAT_B8G8R8A8_TYPELESS
            | DXGI_FORMAT_B8G8R8X8_TYPELESS
            | DXGI_FORMAT_R24G8_TYPELESS
            | DXGI_FORMAT_R32G8X24_TYPELESS
            | DXGI_FORMAT_BC1_TYPELESS
            | DXGI_FORMAT_BC2_TYPELESS
            | DXGI_FORMAT_BC3_TYPELESS
            | DXGI_FORMAT_BC4_TYPELESS
            | DXGI_FORMAT_BC5_TYPELESS
            | DXGI_FORMAT_BC6H_TYPELESS
            | DXGI_FORMAT_BC7_TYPELESS
    ) || metal == formats::DEPTH32_STENCIL8
}

/// The audit's word on one texture's `PIXEL_FORMAT_VIEW`: what
/// [`tight_usage`] would do about it, and why, as [`texture`] logs it.
#[derive(Clone, Copy)]
pub(crate) enum Audit {
    /// TIGHT takes the bit off: no typed view of another format comes.
    Drop(&'static str),
    /// TIGHT keeps the bit: a typed view of another format comes.
    Keep(&'static str),
}

/// The `WMTTextureUsage` TIGHT gives a texture of `desc` in Metal format
/// `metal`, and the audit's word on its `PIXEL_FORMAT_VIEW` (`None` where
/// the switch is off). Pure and per texture: [`describe`] takes the usage
/// (so [`crate::resource::allocation`]'s size query agrees with the
/// texture's), [`texture`] logs the word once per texture made.
pub(crate) fn tight_usage(
    tight: Tight,
    desc: &D3D12_RESOURCE_DESC,
    metal: u32,
) -> (u32, Option<Audit>) {
    let usage = usage(desc, metal);
    if tight == Tight::Off {
        return (usage, None);
    }
    let audit = if e5_pair(desc) {
        Audit::Keep("TARPON_ALIAS_SHARE_E5: viewed as R32_UINT or R9G9B9E5")
    } else if typed_views_come(desc, metal) {
        Audit::Keep(if metal == formats::DEPTH32_STENCIL8 {
            "its stencil plane is a view of X32_Stencil8"
        } else {
            "a typeless resource's typed views name other formats"
        })
    } else {
        Audit::Drop("no typed view of another format: the format is concrete")
    };
    let out = match (tight, audit) {
        (Tight::On, Audit::Drop(_)) => usage & !texture_usage::PIXEL_FORMAT_VIEW,
        _ => usage,
    };
    (out, Some(audit))
}

/// Logs TIGHT's audit word for the texture [`texture`] made of `desc`
/// (nothing where the switch is off).
fn audit_texture(desc: &D3D12_RESOURCE_DESC) {
    let metal = formats::of_resource(desc).map_or(0, |f| f.metal);
    let Some(audit) = tight_usage(usage_tight(), desc, metal).1 else {
        return;
    };
    let uav = if desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
        ", ShaderWrite kept (UAV flag)"
    } else {
        ""
    };
    match audit {
        Audit::Drop(why) => {
            let verb = if usage_tight() == Tight::On {
                "drops"
            } else {
                "would drop"
            };
            eprintln!(
                "tarpon-d3d12: texture usage tight: {:?} {}x{}: {verb} PixelFormatView ({why}{uav})",
                desc.Format, desc.Width, desc.Height
            );
        }
        Audit::Keep(why) => eprintln!(
            "tarpon-d3d12: texture usage tight: {:?} {}x{}: keeps PixelFormatView ({why}{uav})",
            desc.Format, desc.Width, desc.Height
        ),
    }
}

/// What `TARPON_TEXTURE_USAGE_EXACT` says (off by default).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Exact {
    Off,
    /// Count what would change and log every view that would break it;
    /// change nothing.
    Check,
    /// `1`: `PIXEL_FORMAT_VIEW` only where D3D12 makes a typed view of
    /// another format possible (typeless formats, a depth-stencil's stencil
    /// plane) or a typed unordered access view may be cast (any texture
    /// with the UAV flag: a title's `R32_UINT` view of an `R11G11B10`
    /// volume is one).
    On,
    /// `2`: as `1`, but a UAV texture of a concrete format is compressible
    /// too (only for a run that has `check` clean for UAV textures).
    All,
}

/// `TARPON_TEXTURE_USAGE_EXACT` (off by default). Measured on the M5 Max
/// (`scratch/compress/probe*.m`): of the usage bits only
/// `MTLTextureUsagePixelFormatView` keeps a private texture from being
/// lossless-compressed (its allocation carries compression metadata,
/// +0.8 %, 128 KiB aligned 2 KiB, exactly when the bit is absent);
/// `ShaderWrite` and `RenderTarget` do not matter on this GPU, and depth
/// and block-compressed formats show no difference. Every texture of ours
/// is private and made whole (no texture is placed in a heap or aliased:
/// only buffers are placed), so the bit is the whole story. This derives
/// the usage from D3D12's flags alone ([`exact_needs_pfv`]), and
/// [`exact_view_check`] sees to it that no view of ours needs a bit a
/// texture lacks.
pub(crate) fn usage_exact() -> Exact {
    static EXACT: OnceLock<Exact> = OnceLock::new();
    *EXACT.get_or_init(|| {
        let (mode, word) = match std::env::var("TARPON_TEXTURE_USAGE_EXACT").as_deref() {
            Ok("1") => (Exact::On, "1"),
            Ok("2") => (Exact::All, "2"),
            Ok("check") => (Exact::Check, "check"),
            _ => return Exact::Off,
        };
        let line = format!(
            "tarpon-d3d12: exact texture usage (TARPON_TEXTURE_USAGE_EXACT={word}{})",
            if mode == Exact::Check {
                ": nothing changes, views that would break it are logged"
            } else {
                ""
            }
        );
        eprintln!("{line}");
        tracing::info!("{line}");
        mode
    })
}

/// Whether `format` has an sRGB twin (UNORM and UNORM_SRGB of one layout):
/// copies and resolves between the two are legal in D3D12, and
/// [`as_format`] makes a view of the texture in the other format for them
/// (the title does: RGBA8 sRGB 4K targets viewed as RGBA8 UNORM). Such a
/// texture keeps PixelFormatView under exact usage, so no view of another
/// format is made of a compressed texture (this faulted before: day/texclass
/// 82bf0842a).
fn srgb_twin(format: DXGI_FORMAT) -> bool {
    matches!(
        format,
        DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | DXGI_FORMAT_B8G8R8A8_UNORM
            | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB
            | DXGI_FORMAT_B8G8R8X8_UNORM
            | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB
            | DXGI_FORMAT_BC1_UNORM
            | DXGI_FORMAT_BC1_UNORM_SRGB
            | DXGI_FORMAT_BC2_UNORM
            | DXGI_FORMAT_BC2_UNORM_SRGB
            | DXGI_FORMAT_BC3_UNORM
            | DXGI_FORMAT_BC3_UNORM_SRGB
            | DXGI_FORMAT_BC7_UNORM
            | DXGI_FORMAT_BC7_UNORM_SRGB
    )
}

/// What identifies a kind of texture in the view list: DXGI format, width,
/// height, flags, mips, slices.
type PfvKey = (i32, u64, u32, i32, u16, u16);

fn pfv_key(desc: &D3D12_RESOURCE_DESC) -> PfvKey {
    (
        desc.Format.0,
        desc.Width,
        desc.Height,
        desc.Flags.0,
        desc.MipLevels,
        desc.DepthOrArraySize,
    )
}

/// `TARPON_TEXTURE_PFV_LIST=<file>`: one `format width height flags mips slices`
/// per line (decimal): textures of these kinds keep PixelFormatView under
/// exact usage, because a run with `TARPON_TEXTURE_USAGE_EXACT=check` and
/// `TARPON_TEXTURE_PFV_RECORD=<file>` saw a view of another format made of
/// one. Decided per texture kind from what the title really does.
fn pfv_list() -> &'static std::collections::HashSet<PfvKey> {
    static LIST: OnceLock<std::collections::HashSet<PfvKey>> = OnceLock::new();
    LIST.get_or_init(|| {
        let mut set = std::collections::HashSet::new();
        if let Ok(path) = std::env::var("TARPON_TEXTURE_PFV_LIST") {
            match std::fs::read_to_string(&path) {
                Ok(text) => {
                    for line in text.lines() {
                        let n: Vec<i64> = line
                            .split_whitespace()
                            .filter_map(|w| w.parse().ok())
                            .collect();
                        if n.len() == 6 {
                            set.insert((
                                n[0] as i32,
                                n[1] as u64,
                                n[2] as u32,
                                n[3] as i32,
                                n[4] as u16,
                                n[5] as u16,
                            ));
                        }
                    }
                    let line = format!(
                        "tarpon-d3d12: texture view list {path}: {} kinds keep PixelFormatView \
                         under exact usage (TARPON_TEXTURE_PFV_LIST)",
                        set.len()
                    );
                    eprintln!("{line}");
                    tracing::info!("{line}");
                }
                Err(e) => eprintln!("tarpon-d3d12: TARPON_TEXTURE_PFV_LIST {path}: {e}"),
            }
        }
        set
    })
}

fn pfv_listed(desc: &D3D12_RESOURCE_DESC) -> bool {
    pfv_list().contains(&pfv_key(desc))
}

/// `TARPON_TEXTURE_PFV_RECORD=<file>` (with `TARPON_TEXTURE_USAGE_EXACT=check`):
/// appends the kind of every texture a view of another format was made of
/// that level 2 would have made without PixelFormatView, once per kind.
fn pfv_record(desc: &D3D12_RESOURCE_DESC) {
    use std::io::Write;
    static SEEN: Mutex<Option<std::collections::HashSet<PfvKey>>> = Mutex::new(None);
    let Ok(path) = std::env::var("TARPON_TEXTURE_PFV_RECORD") else {
        return;
    };
    let key = pfv_key(desc);
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.get_or_insert_with(Default::default).insert(key) {
            return;
        }
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = writeln!(
            f,
            "{} {} {} {} {} {}",
            key.0, key.1, key.2, key.3, key.4, key.5
        );
    }
}

/// Why a texture of `desc` in Metal format `metal` needs
/// `PIXEL_FORMAT_VIEW` under exact usage level `level` (1 or 2), `None`
/// where it does not.
fn exact_needs_pfv(desc: &D3D12_RESOURCE_DESC, metal: u32, level: u8) -> Option<&'static str> {
    if e5_pair(desc) {
        return Some("TARPON_ALIAS_SHARE_E5: the R32_UINT / R9G9B9E5 pair is viewed as the other format");
    }
    if typed_views_come(desc, metal) {
        return Some("typeless format or stencil plane: typed views of other formats");
    }
    if srgb_twin(desc.Format) {
        return Some("sRGB twin: copies and render targets are viewed as the other format");
    }
    if pfv_listed(desc) {
        return Some("listed (TARPON_TEXTURE_PFV_LIST): a view of another format was seen");
    }
    if level == 1 && desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
        return Some("UAV flag: a typed UAV may cast the format");
    }
    None
}

/// The `WMTTextureUsage` a texture of `desc` in Metal format `metal` is
/// made with: [`usage`], with `PIXEL_FORMAT_VIEW` as the active switch
/// says (TIGHT or EXACT; EXACT wins).
pub(crate) fn effective_usage(desc: &D3D12_RESOURCE_DESC, metal: u32) -> u32 {
    let level = match usage_exact() {
        Exact::On => 1,
        Exact::All => 2,
        _ => return tight_usage(usage_tight(), desc, metal).0,
    };
    let usage = usage(desc, metal);
    if exact_needs_pfv(desc, metal, level).is_some() {
        usage
    } else {
        usage & !texture_usage::PIXEL_FORMAT_VIEW
    }
}

/// Texture classes the counters tell apart.
const CLASSES: [&str; 4] = ["render target", "depth-stencil", "UAV", "sampled"];

/// Counters per class: textures made; with `PIXEL_FORMAT_VIEW` now;
/// compressible now (no such bit, not block-compressed); compressible under
/// level 1; compressible under level 2.
static EXACT_COUNTS: [[std::sync::atomic::AtomicU64; 5]; 4] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 5] }; 4];

/// Views that would need a bit their texture lacks, by level (1, 2).
static EXACT_VIOLATIONS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Counts the texture [`texture`] made of `desc` by class (nothing where
/// the switch is off) and says the totals as the count passes a power of
/// two and every 4096 textures.
fn exact_count(desc: &D3D12_RESOURCE_DESC) {
    use std::sync::atomic::Ordering::Relaxed;
    if usage_exact() == Exact::Off {
        return;
    }
    let Some(f) = formats::of_resource(desc) else {
        return;
    };
    let flags = desc.Flags.0;
    let class = if flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
        1
    } else if flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET.0 != 0 {
        0
    } else if flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0 {
        2
    } else {
        3
    };
    let flat = f.block <= 1;
    let now = effective_usage(desc, f.metal) & texture_usage::PIXEL_FORMAT_VIEW != 0;
    let c = &EXACT_COUNTS[class];
    let total = c[0].fetch_add(1, Relaxed) + 1;
    c[1].fetch_add(u64::from(now), Relaxed);
    c[2].fetch_add(u64::from(!now && flat), Relaxed);
    c[3].fetch_add(
        u64::from(flat && exact_needs_pfv(desc, f.metal, 1).is_none()),
        Relaxed,
    );
    c[4].fetch_add(
        u64::from(flat && exact_needs_pfv(desc, f.metal, 2).is_none()),
        Relaxed,
    );
    if total.is_power_of_two() || total.is_multiple_of(4096) {
        let mut line = String::from("tarpon-d3d12: exact texture usage census");
        for (name, c) in CLASSES.iter().zip(&EXACT_COUNTS) {
            line += &format!(
                "; {name} {} (PixelFormatView now {}, compressible now {}, at 1 {}, at 2 {})",
                c[0].load(Relaxed),
                c[1].load(Relaxed),
                c[2].load(Relaxed),
                c[3].load(Relaxed),
                c[4].load(Relaxed)
            );
        }
        line += &format!(
            "; views of another format on a texture without the bit: at 1 {}, at 2 {}",
            EXACT_VIOLATIONS[0].load(Relaxed),
            EXACT_VIOLATIONS[1].load(Relaxed)
        );
        eprintln!("{line}");
        tracing::info!("{line}");
    }
}

/// Every view of ours of another pixel format than its texture ([`view_of`],
/// reached by `path`: an SRV, a UAV, [`as_format`] for render targets, copies
/// and resolves, [`plane_texture`]) goes through here: Metal reads such a
/// view of a texture made without `PIXEL_FORMAT_VIEW` through the compression
/// of the texture's own format. Under `check` it counts and logs (the first
/// 64 per level) what the exact usage of level 1 and 2 would break, and
/// changes nothing; under `1` or `2` it asserts (debug builds) and logs the
/// view the active level breaks, so a missing bit shows.
fn exact_view_check(path: &str, r: &Resource, format: DXGI_FORMAT, metal: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    let mode = usage_exact();
    if mode == Exact::Off {
        return;
    }
    let broken = |level: u8| exact_needs_pfv(&r.desc, r.format, level).is_none();
    for (i, level) in [1u8, 2].into_iter().enumerate() {
        if !broken(level) {
            continue;
        }
        if level == 2 {
            pfv_record(&r.desc);
        }
        let n = EXACT_VIOLATIONS[i].fetch_add(1, Relaxed) + 1;
        let active = matches!((mode, level), (Exact::On, 1) | (Exact::All, 2));
        if n <= 64 || active {
            eprintln!(
                "tarpon-d3d12: exact texture usage: level {level}: {path}: a view as {format:?} \
                 (Metal {metal}) of a {:?} texture (Metal {}, flags {:#x}, {}x{}) that lacks \
                 PixelFormatView{}",
                r.desc.Format,
                r.format,
                r.desc.Flags.0,
                r.desc.Width,
                r.desc.Height,
                if active { " (ACTIVE: made anyway)" } else { "" }
            );
        }
        debug_assert!(
            !active,
            "a view of another format on a texture without PixelFormatView"
        );
    }
}

/// Texture views made so far, by (texture, format, type, levels, slices,
/// swizzle).
type ViewKey = (Handle, u32, u32, u32, u32, u32, u32, [u8; 4]);
static VIEWS: Mutex<Option<HashMap<ViewKey, (Handle, u64)>>> = Mutex::new(None);

/// Each view made ([`view_of`]), where [`bases_kept`]: the texture it views
/// (`order::exact`, discards and store actions tell a texture's passes and
/// copies apart by its own Metal object).
static VIEW_BASE: Mutex<Option<HashMap<Handle, Handle>>> = Mutex::new(None);

/// Whether the textures views are of are kept ([`base_of`]): where
/// encoders are ordered exactly, discards are taken or passes' attachments
/// counted, or dispatches encoded ahead of a pass past transitions
/// (`TARPON_D3D12_DISPATCHES_AHEAD=2`, which tells a transition's texture
/// from the pass's attachments by it: without the bases a view never equals
/// the transition's texture, and a dispatch that reads the pass's own
/// target ran ahead of it).
pub(crate) fn bases_kept() -> bool {
    order::exact()
        || draw::discards()
        || actions::counting()
        || crate::exec::dispatches_ahead_level() >= 2
        || crate::submit::clears_runs() != crate::submit::ClearsRuns::Off
        || crate::g2::tracking()
}

/// The texture `h` views where it is a view of ours, else `h` (where
/// [`bases_kept`]).
pub(crate) fn base_of(h: Handle) -> Handle {
    VIEW_BASE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&h).copied())
        .unwrap_or(h)
}

/// The resource ID of a view of `r` as `format` and `kind`, of `levels` from
/// `level` and `count` slices from `slice`, its channels as D3D12's
/// `mapping` (`Shader4ComponentMapping`) picks them (the texture's own
/// where they are all of it, as it is).
#[allow(clippy::too_many_arguments)]
fn view(
    path: &'static str,
    r: &Resource,
    format: DXGI_FORMAT,
    kind: u32,
    level: u32,
    levels: u32,
    slice: u32,
    count: u32,
    mapping: u32,
) -> u64 {
    view_of(path, r, format, kind, level, levels, slice, count, mapping).1
}

/// D3D12's default component mapping: each channel as it is.
const AS_IT_IS: u32 = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;

/// The Metal swizzle (`MTLTextureSwizzle`: zero 0, one 1, red 2 to alpha 5)
/// of a view whose channels D3D12's `mapping` picks (each 3 bits: 0 to 3 a
/// channel of the texture, 4 zero, 5 one) from what `base` reads: what the
/// shader is given of channel `i` is the mapping's choice among `base`'s.
fn swizzle(base: Swizzle, mapping: u32) -> Swizzle {
    let mut out = [0u8; 4];
    for (i, o) in out.iter_mut().enumerate() {
        *o = match mapping >> (3 * i) & 7 {
            c @ 0..=3 => base.0[c as usize],
            4 => 0,
            _ => 1,
        };
    }
    Swizzle(out)
}

/// `r`'s texture as `format`: itself, or a view of all of it where the
/// formats differ (an sRGB target of a typeless texture, say).
pub(crate) fn as_format(r: &Resource, format: DXGI_FORMAT) -> Handle {
    let metal = formats::of(format).map_or(r.format, |f| f.metal);
    if metal == r.format || formats::is_depth(r.format) {
        return r.texture;
    }
    view_of(
        "as_format (render target, copy, resolve)",
        r,
        format,
        kind_of(&r.desc),
        0,
        r.mips,
        0,
        r.slices,
        AS_IT_IS,
    )
    .0
}

/// The `WMTTextureType` a texture of `desc` is made as.
fn kind_of(desc: &D3D12_RESOURCE_DESC) -> u32 {
    match desc.Dimension {
        // As 2D textures ([`describe`]).
        D3D12_RESOURCE_DIMENSION_TEXTURE1D if desc.DepthOrArraySize > 1 => texture_type::D2_ARRAY,
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => texture_type::D2,
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => texture_type::D3,
        _ if desc.SampleDesc.Count > 1 && desc.DepthOrArraySize > 1 => texture_type::D2_MS_ARRAY,
        _ if desc.SampleDesc.Count > 1 => texture_type::D2_MS,
        _ if desc.DepthOrArraySize > 1 => texture_type::D2_ARRAY,
        _ => texture_type::D2,
    }
}

/// As [`view`], with the view's texture.
#[allow(clippy::too_many_arguments)]
fn view_of(
    path: &'static str,
    r: &Resource,
    format: DXGI_FORMAT,
    kind: u32,
    level: u32,
    levels: u32,
    slice: u32,
    count: u32,
    mapping: u32,
) -> (Handle, u64) {
    let Some(gpu) = gpu() else {
        return (r.texture, r.texture_id);
    };
    // Depth textures are read as they are: Metal views them as no color
    // format. Their stencil (X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT)
    // is a stencil view, where Metal has it in red and D3D12 in green: so
    // red and green both hold it. Read as the depth, it was lost (a tile
    // classification that gathers the stencil's green read the depth's).
    let stencil = r.format == formats::DEPTH32_STENCIL8
        && matches!(
            format,
            DXGI_FORMAT_X32_TYPELESS_G8X24_UINT | DXGI_FORMAT_X24_TYPELESS_G8_UINT
        );
    let metal = if stencil {
        formats::X32_STENCIL8
    } else if formats::is_depth(r.format) {
        r.format
    } else {
        formats::of(format).map_or(r.format, |f| f.metal)
    };
    // MTLTextureSwizzle: zero 0, one 1, red 2.
    let base = if stencil {
        tarpon_metal::Swizzle([2, 2, 0, 1])
    } else {
        IDENTITY
    };
    let swizzle = swizzle(base, mapping);
    let levels = levels.min(r.mips.saturating_sub(level)).max(1);
    let count = count.min(r.slices.saturating_sub(slice)).max(1);
    // A view of all of the texture as it is, is the texture.
    if metal == r.format
        && swizzle.0 == IDENTITY.0
        && kind == kind_of(&r.desc)
        && level == 0
        && levels == r.mips
        && slice == 0
        && count == r.slices
    {
        return (r.texture, r.texture_id);
    }
    if metal != r.format {
        exact_view_check(path, r, format, metal);
    }
    let key = (
        r.texture, metal, kind, level, levels, slice, count, swizzle.0,
    );
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let views = views.get_or_insert_with(HashMap::new);
    if let Some(&found) = views.get(&key) {
        return found;
    }
    let mut id = 0;
    // SAFETY: a winemetal call on our texture; `id` outlives it.
    let v = unsafe {
        (gpu.wm.MTLTexture_newTextureView)(
            r.texture,
            metal,
            kind,
            level as u16,
            levels as u16,
            slice as u16,
            count as u16,
            swizzle,
            &mut id,
        )
    };
    if v == 0 {
        eprintln!("tarpon-d3d12: no Metal view of a texture as {format:?}, type {kind}");
        return (r.texture, r.texture_id);
    }
    // A view is an object of its own to Metal's residency, beside its
    // texture's memory.
    residency::add(v);
    views.insert(key, (v, id));
    if bases_kept() {
        VIEW_BASE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(v, r.texture);
    }
    (v, id)
}

/// The entry of a texture SRV of `r`.
pub(crate) fn srv(r: &Resource, d: Option<&D3D12_SHADER_RESOURCE_VIEW_DESC>) -> DescriptorEntry {
    if trace_on()
        && let Some(d) = d
    {
        // SAFETY: plain words, for the trace.
        let words: [u32; 6] = unsafe { std::mem::transmute_copy(&d.Anonymous) };
        eprintln!(
            "tarpon-d3d12 trace: SRV {:?} dimension {} mapping {:#x} {words:x?}",
            d.Format, d.ViewDimension.0, d.Shader4ComponentMapping
        );
    }
    let Some(d) = d else {
        return DescriptorEntry::texture(r.texture_id, 0.0, 0);
    };
    // SAFETY: the union member the dimension names, in each arm.
    let (kind, level, levels, slice, count, clamp) = unsafe {
        match d.ViewDimension {
            // 1D views are of the 2D textures 1D textures are ([`describe`]).
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let t = d.Anonymous.Texture1D;
                (
                    texture_type::D2,
                    t.MostDetailedMip,
                    t.MipLevels,
                    0,
                    1,
                    t.ResourceMinLODClamp,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let t = d.Anonymous.Texture1DArray;
                (
                    texture_type::D2_ARRAY,
                    t.MostDetailedMip,
                    t.MipLevels,
                    t.FirstArraySlice,
                    t.ArraySize,
                    t.ResourceMinLODClamp,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let t = d.Anonymous.Texture2D;
                (
                    texture_type::D2,
                    t.MostDetailedMip,
                    t.MipLevels,
                    0,
                    1,
                    t.ResourceMinLODClamp,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let t = d.Anonymous.Texture2DArray;
                (
                    texture_type::D2_ARRAY,
                    t.MostDetailedMip,
                    t.MipLevels,
                    t.FirstArraySlice,
                    t.ArraySize,
                    t.ResourceMinLODClamp,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let t = d.Anonymous.Texture3D;
                (
                    texture_type::D3,
                    t.MostDetailedMip,
                    t.MipLevels,
                    0,
                    1,
                    t.ResourceMinLODClamp,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let t = d.Anonymous.TextureCube;
                (
                    texture_type::CUBE,
                    t.MostDetailedMip,
                    t.MipLevels,
                    0,
                    6,
                    t.ResourceMinLODClamp,
                )
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let t = d.Anonymous.TextureCubeArray;
                (
                    texture_type::CUBE_ARRAY,
                    t.MostDetailedMip,
                    t.MipLevels,
                    t.First2DArrayFace,
                    t.NumCubes * 6,
                    t.ResourceMinLODClamp,
                )
            }
            // Multisampled textures (`Texture2DMS`, read by `Load` with a
            // sample index): one level, as Metal's multisample views.
            D3D12_SRV_DIMENSION_TEXTURE2DMS => (texture_type::D2_MS, 0, 1, 0, 1, 0.0),
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = d.Anonymous.Texture2DMSArray;
                (
                    texture_type::D2_MS_ARRAY,
                    0,
                    1,
                    t.FirstArraySlice,
                    t.ArraySize,
                    0.0,
                )
            }
            _ => {
                stub("CreateShaderResourceView (this texture dimension)");
                return DescriptorEntry::default();
            }
        }
    };
    let id = view(
        "srv",
        r,
        d.Format,
        kind,
        level,
        levels,
        slice,
        count,
        d.Shader4ComponentMapping,
    );
    DescriptorEntry::texture(id, clamp, 0)
}

/// The entry of a texture UAV of `r`.
pub(crate) fn uav(r: &Resource, d: Option<&D3D12_UNORDERED_ACCESS_VIEW_DESC>) -> DescriptorEntry {
    let Some(d) = d else {
        return DescriptorEntry::texture(r.texture_id, 0.0, 0);
    };
    // SAFETY: the union member the dimension names, in each arm.
    let (kind, level, slice, count) = unsafe {
        match d.ViewDimension {
            D3D12_UAV_DIMENSION_TEXTURE1D => {
                (texture_type::D2, d.Anonymous.Texture1D.MipSlice, 0, 1)
            }
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
                let t = d.Anonymous.Texture1DArray;
                (
                    texture_type::D2_ARRAY,
                    t.MipSlice,
                    t.FirstArraySlice,
                    t.ArraySize,
                )
            }
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                (texture_type::D2, d.Anonymous.Texture2D.MipSlice, 0, 1)
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                let t = d.Anonymous.Texture2DArray;
                (
                    texture_type::D2_ARRAY,
                    t.MipSlice,
                    t.FirstArraySlice,
                    t.ArraySize,
                )
            }
            D3D12_UAV_DIMENSION_TEXTURE3D => {
                (texture_type::D3, d.Anonymous.Texture3D.MipSlice, 0, 1)
            }
            _ => {
                stub("CreateUnorderedAccessView (this texture dimension)");
                return DescriptorEntry::default();
            }
        }
    };
    let id = view("uav", r, d.Format, kind, level, 1, slice, count, AS_IT_IS);
    DescriptorEntry::texture(id, 0.0, 0)
}

/// Texture-buffer views made so far, by (buffer, start, format, width):
/// the view and its resource ID.
type BufferViews = HashMap<(Handle, u64, u32, u64), (Handle, u64)>;
static BUFFER_VIEWS: Mutex<Option<BufferViews>> = Mutex::new(None);

/// Lazily allocated 1-texel zeroed texture-buffer views by Metal pixel format,
/// used as a valid fallback when a typed buffer view is empty or cannot be
/// constructed (returning `texture_view_id = 0` would trigger a GPU PageFault).
type DummyTypedBuffers = HashMap<u32, (Handle, Handle, u64)>;
static DUMMY_TYPED: Mutex<Option<DummyTypedBuffers>> = Mutex::new(None);

fn dummy_typed_buffer(gpu: &Gpu, pixel_format: u32) -> (Handle, u64) {
    let mut guard = DUMMY_TYPED.lock().unwrap_or_else(|e| e.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    if let Some(&(_, tex, id)) = map.get(&pixel_format) {
        return (tex, id);
    }
    let make = |pf: u32| -> Option<(Handle, Handle, u64)> {
        let (buf, _, cpu) = gpu
            .wm
            .new_buffer(gpu.device, 256, tarpon_metal::STORAGE_SHARED)?;
        // SAFETY: newly allocated shared buffer of at least 256 bytes.
        unsafe { std::ptr::write_bytes(cpu, 0, 256) };
        let mut info = TextureInfo {
            pixel_format: pf,
            width: 1,
            height: 1,
            depth: 1,
            array_length: 1,
            bits: TextureInfo::bits(
                texture_type::BUFFER,
                1,
                1,
                texture_usage::SHADER_READ | texture_usage::SHADER_WRITE,
            ),
            options: tarpon_metal::STORAGE_SHARED,
            ..Default::default()
        };
        // SAFETY: valid 256-byte shared buffer and `info` outlives the call.
        let tex = unsafe { (gpu.wm.MTLBuffer_newTexture)(buf, &mut info, 0, 256) };
        if tex == 0 {
            // SAFETY: unused buffer released once.
            unsafe { (gpu.wm.NSObject_release)(buf) };
            return None;
        }
        residency::add(buf);
        residency::add(tex);
        Some((buf, tex, info.gpu_resource_id))
    };
    // Fall back to R32Uint (53) if the requested pixel format cannot form a
    // Metal texture buffer.
    if let Some(entry) = make(pixel_format).or_else(|| make(53)) {
        let (_, tex, id) = entry;
        map.insert(pixel_format, entry);
        return (tex, id);
    }
    (0, 0)
}

/// A typed buffer view of `count` elements of `format` from byte `offset` of
/// `r`: the converter's typed buffer entry over a texture-buffer view, and the
/// Metal texture handle backing it.
pub(crate) fn typed_buffer(
    r: &Resource,
    format: DXGI_FORMAT,
    offset: u64,
    count: u64,
) -> (DescriptorEntry, Handle) {
    const MAX_TEXTURE_BUFFER_WIDTH: u64 = 256 << 20;
    let (Some(gpu), Some(f)) = (gpu(), formats::of(format)) else {
        return (DescriptorEntry::buffer(r.gpu + offset, count * 4), r.buffer);
    };
    let elem = u64::from(f.bytes).max(1);
    // A reserved buffer (`tiles::reserved`) is a Metal placement sparse
    // buffer, and Metal makes no texture over one, whatever storage the
    // descriptor names: not asked for, view by view (`refused_typed`), and
    // the view is the one a refused texture-buffer view gets.
    if tiles::reserved::is(r) {
        tiles::reserved::refused_typed(format);
        let (dummy_tex, dummy_id) = dummy_typed_buffer(gpu, f.metal);
        return (
            DescriptorEntry {
                gpu_va: r.gpu + offset,
                texture_view_id: dummy_id,
                metadata: 1 << 63,
            },
            if dummy_tex != 0 { dummy_tex } else { r.buffer },
        );
    }
    // Backing buffers are at least a 256-byte multiple (`Winemetal::new_buffer`
    // rounds shared buffers to 16 KiB, and `memheap` rounds to 4 KiB pages).
    let buf_end = (r.base + r.desc.Width).next_multiple_of(256);
    // The view starts on a 256-byte boundary; the elements before the
    // first go in the entry's 8-bit element offset.
    let start = (r.base + offset) & !255;
    let skip = (r.base + offset - start) / elem;
    let max_width = (buf_end.saturating_sub(start) / elem).min(MAX_TEXTURE_BUFFER_WIDTH);
    let width = if count == 0 || start >= buf_end || max_width <= skip {
        0
    } else {
        (skip + count).min(max_width)
    };
    if width == 0 {
        let (dummy_tex, dummy_id) = dummy_typed_buffer(gpu, f.metal);
        return (
            DescriptorEntry {
                gpu_va: r.gpu + offset,
                texture_view_id: dummy_id,
                metadata: 1 << 63,
            },
            if dummy_tex != 0 { dummy_tex } else { r.buffer },
        );
    }
    let effective_count = width.saturating_sub(skip);
    let key = (r.buffer, start, f.metal, width);
    let mut views_guard = BUFFER_VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let views = views_guard.get_or_insert_with(HashMap::new);
    let (tex, id) = match views.get(&key) {
        Some(&(t, id)) => (t, id),
        None => {
            let mut info = TextureInfo {
                pixel_format: f.metal,
                width: width as u32,
                height: 1,
                depth: 1,
                array_length: 1,
                bits: TextureInfo::bits(
                    texture_type::BUFFER,
                    1,
                    1,
                    texture_usage::SHADER_READ | texture_usage::SHADER_WRITE,
                ),
                options: tarpon_metal::STORAGE_SHARED | crate::untracked(),
                ..Default::default()
            };
            let row = (width * elem).next_multiple_of(256);
            // SAFETY: a winemetal call on our buffer; `info` outlives it.
            let t = unsafe { (gpu.wm.MTLBuffer_newTexture)(r.buffer, &mut info, start, row) };
            if t == 0 {
                eprintln!(
                    "tarpon-d3d12: no texture-buffer view as {format:?} (pf={}, start={start:#x}, width={width}, row={row:#x}, buf_end={buf_end:#x}, desc_w={:#x})",
                    f.metal, r.desc.Width
                );
                drop(views_guard);
                let (dummy_tex, dummy_id) = dummy_typed_buffer(gpu, f.metal);
                return (
                    DescriptorEntry {
                        gpu_va: r.gpu + offset,
                        texture_view_id: dummy_id,
                        metadata: 1 << 63,
                    },
                    if dummy_tex != 0 { dummy_tex } else { r.buffer },
                );
            }
            residency::add(t);
            views.insert(key, (t, info.gpu_resource_id));
            (t, info.gpu_resource_id)
        }
    };
    crate::g2::note_backing(tex, r.buffer);
    (
        DescriptorEntry {
            gpu_va: r.gpu + offset,
            texture_view_id: id,
            metadata: (effective_count * elem) & 0xffff_ffff | (skip & 0xff) << 32 | 1 << 63,
        },
        tex,
    )
}

/// `GetCopyableFootprints` for `desc`'s subresources `first..first + n`
/// (D3D12's arguments, as it passes them).
#[allow(clippy::too_many_arguments)]
pub(crate) fn footprints(
    desc: &D3D12_RESOURCE_DESC,
    first: u32,
    n: u32,
    base: u64,
    layouts: *mut D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    rows: *mut u32,
    row_sizes: *mut u64,
    total: *mut u64,
) {
    let mut offset = base;
    let block = formats::of(desc.Format).unwrap_or(formats::Format {
        metal: 0,
        bytes: 4,
        block: 1,
    });
    let mips = auto_volume_mips(desc).unwrap_or(u32::from(desc.MipLevels.max(1)));
    // A depth and stencil format's two planes, as D3D12 lays them out: the
    // depth's 4-byte texels (`R32_TYPELESS`), then the stencil's bytes
    // (`R8_TYPELESS`), each subresource of a plane in its own rows.
    let per_plane = mips
        * if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(desc.DepthOrArraySize).max(1)
        };
    let planes = matches!(
        desc.Format,
        DXGI_FORMAT_R32G8X24_TYPELESS
            | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS
            | DXGI_FORMAT_X32_TYPELESS_G8X24_UINT
    ) && plane_copies();
    for k in 0..n {
        let sub = first + k;
        let (block, format) = match (planes, sub < per_plane) {
            (false, _) => (block, desc.Format),
            (true, true) => (
                formats::Format { bytes: 4, ..block },
                DXGI_FORMAT_R32_TYPELESS,
            ),
            (true, false) => (
                formats::Format { bytes: 1, ..block },
                DXGI_FORMAT_R8_TYPELESS,
            ),
        };
        let (width, height, depth, row_bytes, row_count, pitch);
        if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (width, height, depth) = (desc.Width as u32, 1, 1);
            (row_bytes, row_count) = (desc.Width, 1);
            pitch = desc.Width.next_multiple_of(256) as u32;
        } else {
            let level = sub % mips;
            width = ((desc.Width as u32) >> level).max(1);
            height = (desc.Height >> level).max(1);
            depth = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                (u32::from(desc.DepthOrArraySize) >> level).max(1)
            } else {
                1
            };
            let blocks_w = width.div_ceil(block.block);
            row_count = height.div_ceil(block.block);
            row_bytes = u64::from(blocks_w * block.bytes);
            pitch = row_bytes.next_multiple_of(256) as u32;
        }
        offset = offset.next_multiple_of(512);
        // SAFETY: the caller's arrays of `n` items, each optional.
        unsafe {
            if !layouts.is_null() {
                layouts
                    .add(k as usize)
                    .write(D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: offset,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: width,
                            Height: height,
                            Depth: depth,
                            RowPitch: pitch,
                        },
                    });
            }
            if !rows.is_null() {
                rows.add(k as usize).write(row_count);
            }
            if !row_sizes.is_null() {
                row_sizes.add(k as usize).write(row_bytes);
            }
        }
        offset += u64::from(pitch) * u64::from(row_count) * u64::from(depth);
    }
    if !total.is_null() {
        // SAFETY: by the caller.
        unsafe { total.write(offset - base) };
    }
}

/// The Metal texture a copy of subresource `sub` of `r` names: the
/// texture, or for the stencil plane of a `DEPTH32_STENCIL8` texture
/// (D3D12's plane 1: subresources from its levels times its slices on) a
/// stencil view of it. A blit names the depth of a depth and stencil
/// texture without Metal's `DepthFromDepthStencil` or
/// `StencilFromDepthStencil` option, which winemetal's blits do not pass:
/// the stencil's bytes, copied in so, landed in the depth as four-byte
/// texels, and the stencil kept what it had (GTA's tiled lighting, whose
/// stencil and depth the host layer's depth twins put back every frame,
/// then left all but strips of its tiles unlit).
fn plane_texture(r: &Resource, sub: u32) -> Handle {
    let per_plane = r.mips.max(1) * r.slices.max(1);
    if sub < per_plane || r.format != formats::DEPTH32_STENCIL8 || !plane_copies() {
        return r.texture;
    }
    view_of(
        "plane_texture (stencil plane copy)",
        r,
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        kind_of(&r.desc),
        0,
        r.mips,
        0,
        r.slices,
        AS_IT_IS,
    )
    .0
}

/// Whether copies to and from a depth texture's stencil plane go to its
/// stencil (`TARPON_D3D12_PLANE_COPIES=0` names the texture, as before).
fn plane_copies() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_D3D12_PLANE_COPIES").map_or(true, |v| v != "0"))
}

/// A copy between buffers and textures, recorded by `CopyTextureRegion`.
pub(crate) fn copy_region(
    dst: &D3D12_TEXTURE_COPY_LOCATION,
    x: u32,
    y: u32,
    z: u32,
    src: &D3D12_TEXTURE_COPY_LOCATION,
    b: Option<&D3D12_BOX>,
) -> Option<Cmd> {
    let (d, s) = (
        resource::of(dst.pResource.as_ref())?,
        resource::of(src.pResource.as_ref())?,
    );
    let split =
        |r: &Resource, sub: u32| (sub % r.mips.max(1), sub / r.mips.max(1) % r.slices.max(1));
    // A buffer's rows to or from one plane of a texture: a depth texture's
    // stencil (D3D12's plane 1, subresources past its levels and slices) is
    // the texture's stencil view, as a blit without Metal's depth or
    // stencil option names the depth.
    let plane = |r: &Resource, sub: u32| -> (Handle, u32, u32) {
        let (level, slice) = split(r, sub);
        (plane_texture(r, sub), level, slice)
    };
    // SAFETY: the union member each location's type names.
    unsafe {
        match (dst.Type, src.Type) {
            (
                D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            ) => {
                let p = src.Anonymous.PlacedFootprint;
                let (texture, level, slice) = plane(d, dst.Anonymous.SubresourceIndex);
                let f = p.Footprint;
                let (ox, oy, oz, w, h, dp) = match b {
                    Some(b) => (
                        b.left,
                        b.top,
                        b.front,
                        b.right - b.left,
                        b.bottom - b.top,
                        b.back - b.front,
                    ),
                    None => (0, 0, 0, f.Width, f.Height, f.Depth),
                };
                let block = formats::of(f.Format).map_or(1, |x| x.block);
                let rows = f.Height.div_ceil(block);
                let skip = u64::from(oy / block) * u64::from(f.RowPitch)
                    + u64::from(ox / block)
                        * u64::from(formats::of(f.Format).map_or(4, |x| x.bytes));
                Some(Cmd::BufferToTexture {
                    src: s.buffer,
                    offset: s.base
                        + p.Offset
                        + u64::from(oz) * u64::from(f.RowPitch) * u64::from(rows)
                        + skip,
                    row: f.RowPitch,
                    image: f.RowPitch * rows,
                    size: [w, h, dp],
                    dst: texture,
                    level,
                    slice,
                    origin: [x, y, z],
                })
            }
            (
                D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ) => {
                let p = dst.Anonymous.PlacedFootprint;
                let (texture, level, slice) = plane(s, src.Anonymous.SubresourceIndex);
                let f = p.Footprint;
                let (ox, oy, oz, w, h, dp) = match b {
                    Some(b) => (
                        b.left,
                        b.top,
                        b.front,
                        b.right - b.left,
                        b.bottom - b.top,
                        b.back - b.front,
                    ),
                    None => (0, 0, 0, f.Width, f.Height, f.Depth),
                };
                let block = formats::of(f.Format).map_or(1, |x| x.block);
                // Cropping a volume does not change the stride between its destination slices.
                let image_height = if f.Depth > 1 && (dp > 1 || z != 0) {
                    f.Height
                } else {
                    h
                };
                let rows = image_height.div_ceil(block);
                Some(Cmd::TextureToBuffer {
                    src: texture,
                    level,
                    slice,
                    origin: [ox, oy, oz],
                    size: [w, h, dp],
                    dst: d.buffer,
                    offset: d.base
                        + p.Offset
                        + u64::from(z) * u64::from(f.RowPitch) * u64::from(rows)
                        + u64::from(y / block) * u64::from(f.RowPitch)
                        + u64::from(x / block)
                            * u64::from(formats::of(f.Format).map_or(4, |x| x.bytes)),
                    row: f.RowPitch,
                    image: f.RowPitch * rows,
                })
            }
            (
                D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            ) => {
                let (dl, ds) = split(d, dst.Anonymous.SubresourceIndex);
                let (sl, ss) = split(s, src.Anonymous.SubresourceIndex);
                let w = ((s.desc.Width as u32) >> sl).max(1);
                let h = (s.desc.Height >> sl).max(1);
                let depth = subresource_depth(&s.desc, sl);
                let (ox, oy, oz, w, h, dp) = match b {
                    Some(b) => (
                        b.left,
                        b.top,
                        b.front,
                        b.right - b.left,
                        b.bottom - b.top,
                        b.back - b.front,
                    ),
                    None => (0, 0, 0, w, h, depth),
                };
                let (via, src_block, dst_size) = blocks_copy(s, d, dl, [x, y], [w, h, dp]);
                Some(Cmd::TextureToTexture {
                    src: s.texture,
                    src_level: sl,
                    src_slice: ss,
                    src_origin: [ox, oy, oz],
                    size: [w, h, dp],
                    dst: d.texture,
                    dst_level: dl,
                    dst_slice: ds,
                    dst_origin: [x, y, z],
                    via,
                    src_block,
                    dst_size,
                })
            }
            _ => None,
        }
    }
}

/// How a copy of `size` texels of `s` lands at `at` in level `dst_level` of
/// `d`: `(via, source block, destination texels)`. D3D12 copies between
/// formats whose elements have the same bytes as bytes, a plain texel into
/// a compressed block or back (a 16-byte RGBA32 texel is a BC3 block of 4x4
/// texels), so a region of plain texels lands as as many blocks. A Metal
/// blit between such textures moved only the source's texel count of the
/// destination's texels (a quarter of the rows' blocks, `tests/copies.rs`):
/// those copies go through a buffer, `via` the element's bytes. Otherwise
/// `via` is 0 and the destination takes `size` texels.
pub(crate) fn blocks_copy(
    s: &Resource,
    d: &Resource,
    dst_level: u32,
    at: [u32; 2],
    size: [u32; 3],
) -> (u32, u32, [u32; 3]) {
    let (Some(fs), Some(fd)) = (formats::of(s.desc.Format), formats::of(d.desc.Format)) else {
        return (0, 1, size);
    };
    if fs.block == fd.block || fs.bytes != fd.bytes || !blocks_via_buffer() {
        return (0, fs.block, size);
    }
    // The destination level's texels past `at`: a block over a level
    // smaller than it covers only the level's texels.
    let width = ((d.desc.Width as u32) >> dst_level)
        .max(1)
        .saturating_sub(at[0]);
    let height = (d.desc.Height >> dst_level).max(1).saturating_sub(at[1]);
    let dst = [
        (size[0].div_ceil(fs.block) * fd.block).min(width),
        (size[1].div_ceil(fs.block) * fd.block).min(height),
        size[2],
    ];
    (fs.bytes, fs.block, dst)
}

/// Whether copies between textures of different block sizes go through a
/// buffer (`TARPON_D3D12_BLOCK_COPIES`, on by default; `0`: a Metal blit,
/// which moves too little).
fn blocks_via_buffer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_D3D12_BLOCK_COPIES").is_none_or(|v| v != "0"))
}

/// Samplers made so far, by their description's bytes: the sampler state
/// and its resource ID.
type Samplers = HashMap<[u8; size_of::<D3D12_SAMPLER_DESC>()], (Handle, u64)>;
static SAMPLERS: Mutex<Option<Samplers>> = Mutex::new(None);

/// The converter entry of a sampler described by `d`.
pub(crate) fn sampler(d: &D3D12_SAMPLER_DESC) -> DescriptorEntry {
    let Some(gpu) = gpu() else {
        return DescriptorEntry::default();
    };
    // SAFETY: a plain description, read as bytes.
    let key: [u8; size_of::<D3D12_SAMPLER_DESC>()] = unsafe { std::mem::transmute_copy(d) };
    let mut samplers = SAMPLERS.lock().unwrap_or_else(|e| e.into_inner());
    let samplers = samplers.get_or_insert_with(HashMap::new);
    if let Some(&(_, id)) = samplers.get(&key) {
        return DescriptorEntry::sampler(id, d.MipLODBias);
    }
    let filter = d.Filter.0;
    let address = |m: D3D12_TEXTURE_ADDRESS_MODE| match m {
        D3D12_TEXTURE_ADDRESS_MODE_MIRROR => 3,
        D3D12_TEXTURE_ADDRESS_MODE_CLAMP => 0,
        D3D12_TEXTURE_ADDRESS_MODE_BORDER => 5,
        D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE => 1,
        _ => 2,
    };
    let border = match d.BorderColor {
        [r, g, b, a] if a == 0.0 && r == 0.0 && g == 0.0 && b == 0.0 => 0,
        [r, g, b, _] if r == 0.0 && g == 0.0 && b == 0.0 => 1,
        _ => 2,
    };
    let anisotropic = filter & 0x40 != 0;
    let mut info = SamplerInfo {
        min_filter: u8::from(filter & 0x10 != 0 || anisotropic),
        mag_filter: u8::from(filter & 0x04 != 0 || anisotropic),
        mip_filter: if filter & 0x01 != 0 || anisotropic {
            2
        } else {
            1
        },
        r_address_mode: address(d.AddressW),
        s_address_mode: address(d.AddressU),
        t_address_mode: address(d.AddressV),
        border_color: border,
        compare_function: if filter & 0x80 != 0 {
            (d.ComparisonFunc.0 - 1).clamp(0, 7) as u8
        } else {
            7
        },
        lod_min_clamp: d.MinLOD,
        lod_max_clamp: d.MaxLOD,
        max_anisotropy: if anisotropic {
            d.MaxAnisotropy.clamp(1, 16)
        } else {
            1
        },
        normalized_coords: true,
        lod_average: false,
        support_argument_buffers: true,
        gpu_resource_id: 0,
    };
    // SAFETY: a winemetal call; `info` outlives it.
    let s = unsafe { (gpu.wm.MTLDevice_newSamplerState)(gpu.device, &mut info) };
    samplers.insert(key, (s, info.gpu_resource_id));
    DescriptorEntry::sampler(info.gpu_resource_id, d.MipLODBias)
}

/// Static samplers' tables made so far, by their descriptions' bytes: the
/// buffer and its GPU address. Kept for the process, as samplers are.
type Tables = HashMap<Vec<u8>, (Handle, u64)>;
static STATIC_TABLES: Mutex<Option<Tables>> = Mutex::new(None);

/// The converter's table of a root signature's static samplers: one sampler
/// entry per description, in order, in a shared buffer that is resident from
/// the next submission on (`root::Parsed::static_sampler_table` says where
/// the argument buffer points to it).
pub(crate) fn static_sampler_table(
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
) -> Option<(Handle, u64)> {
    let gpu = gpu()?;
    // SAFETY: plain descriptions, read as bytes.
    let key = unsafe {
        std::slice::from_raw_parts(samplers.as_ptr().cast::<u8>(), size_of_val(samplers))
    }
    .to_vec();
    if let Some(&made) = STATIC_TABLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .get(&key)
    {
        return Some(made);
    }
    let entries: Vec<DescriptorEntry> = samplers
        .iter()
        .map(|s| {
            sampler(&D3D12_SAMPLER_DESC {
                Filter: s.Filter,
                AddressU: s.AddressU,
                AddressV: s.AddressV,
                AddressW: s.AddressW,
                MipLODBias: s.MipLODBias,
                MaxAnisotropy: s.MaxAnisotropy,
                ComparisonFunc: s.ComparisonFunc,
                BorderColor: match s.BorderColor {
                    D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK
                    | D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK_UINT => [0.0, 0.0, 0.0, 1.0],
                    D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE
                    | D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT => [1.0; 4],
                    _ => [0.0; 4],
                },
                MinLOD: s.MinLOD,
                MaxLOD: s.MaxLOD,
            })
        })
        .collect();
    let len = size_of_val(entries.as_slice()) as u64;
    let (buffer, va, cpu) = gpu.wm.new_buffer(
        gpu.device,
        len,
        tarpon_metal::STORAGE_SHARED | crate::untracked(),
    )?;
    // SAFETY: fresh shared memory of at least `len` bytes.
    unsafe { std::ptr::copy_nonoverlapping(entries.as_ptr().cast::<u8>(), cpu, len as usize) };
    residency::add(buffer);
    STATIC_TABLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(key, (buffer, va));
    Some((buffer, va))
}

/// Forgets and lets go of the views made of `texture` and of `buffer` (a
/// resource's going). A Metal view keeps the texture or buffer it views
/// alive, so a view left in [`VIEWS`] or [`BUFFER_VIEWS`] kept the memory
/// of every texture viewed in another format, level or slice, and of every
/// buffer read through a typed view, after the title let it go, and a new
/// object at a released one's address could be given a view of the one
/// before. Views go as their resource does, once the work sent before is
/// done (`residency::release`). As 1391899b in `fix/d3d12-from-gta-runs-4`.
pub(crate) fn forget_views(texture: Handle, buffer: Handle) {
    let Some(gpu) = gpu() else { return };
    let mut gone: Vec<Handle> = Vec::new();
    if texture != 0
        && let Some(views) = VIEWS.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        views.retain(|k, v| {
            let keep = k.0 != texture;
            if !keep {
                gone.push(v.0);
            }
            keep
        });
    }
    if buffer != 0
        && let Some(views) = BUFFER_VIEWS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
    {
        views.retain(|k, v| {
            let keep = k.0 != buffer;
            if !keep {
                gone.push(v.0);
            }
            keep
        });
    }
    if bases_kept()
        && let Some(base) = VIEW_BASE.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        for v in &gone {
            base.remove(v);
        }
    }
    crate::g2::forget_backing(&gone, buffer);
    for v in gone {
        if v != 0 && v != texture {
            residency::release(gpu, v);
        }
    }
}

/// Depth of one mip level of `desc`: for 3-D textures, the halved depth
/// (at least 1); for 1-D and 2-D textures/arrays, 1 per subresource slice.
fn subresource_depth(desc: &D3D12_RESOURCE_DESC, level: u32) -> u32 {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (u32::from(desc.DepthOrArraySize) >> level).max(1)
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_twins_keep_pixel_format_view_under_exact_usage() {
        let rt = |format| D3D12_RESOURCE_DESC {
            Format: format,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            MipLevels: 1,
            ..Default::default()
        };
        // Metal 71: RGBA8Unorm_sRGB, 70: RGBA8Unorm, 115: RGBA16Float.
        for level in [1, 2] {
            assert!(exact_needs_pfv(&rt(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB), 71, level).is_some());
            assert!(exact_needs_pfv(&rt(DXGI_FORMAT_R8G8B8A8_UNORM), 70, level).is_some());
            assert!(exact_needs_pfv(&rt(DXGI_FORMAT_R16G16B16A16_FLOAT), 115, level).is_none());
        }
    }

    #[test]
    fn the_view_list_key_tells_texture_kinds_apart() {
        let a = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            Width: 3840,
            Height: 2160,
            MipLevels: 1,
            DepthOrArraySize: 1,
            ..Default::default()
        };
        let mut b = a;
        b.Width = 2560;
        assert_ne!(pfv_key(&a), pfv_key(&b));
        assert_eq!(pfv_key(&a), pfv_key(&a));
        assert!(!pfv_listed(&a), "no list set");
    }

    #[test]
    fn only_depth_formats_are_made_plain_and_only_with_the_switch() {
        // Depth32Float_Stencil8 (the title's D32_FLOAT_S8X24 and D24S8),
        // Depth32Float and Depth16Unorm.
        for depth in [formats::DEPTH32_STENCIL8, 252, 250] {
            assert!(wants_plain(true, depth), "{depth}");
            assert!(!wants_plain(false, depth), "{depth}");
        }
        // Colour formats keep the optimized layout: R32Float, RGBA8,
        // RGBA16Float, R32Uint, BC7, and the stencil view format.
        for colour in [55, 70, 115, 53, 152, formats::X32_STENCIL8] {
            assert!(!wants_plain(true, colour), "{colour}");
        }
    }

    #[test]
    fn the_title_depth_desc_is_a_depth_format_the_switch_takes() {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 2560,
            Height: 1440,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32G8X24_TYPELESS,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..Default::default()
        };
        let (info, _, _) = describe(&desc).unwrap();
        assert_eq!(info.pixel_format, formats::DEPTH32_STENCIL8);
        assert!(wants_plain(true, info.pixel_format));
        // The plain request carries the same description and usage.
        let p = tarpon_metal::PlainTextureParams::of(7, &info);
        assert_eq!(
            (p.pixel_format, p.width, p.height, p.plain),
            (260, 2560, 1440, 1)
        );
        assert_eq!(p.usage, info.bits >> 24);
        assert_eq!(p.options, info.options);
    }

    #[test]
    fn rg32_uint_uavs_are_made_without_atomics() {
        let desc = D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        assert_eq!(usage(&desc, 103) & texture_usage::SHADER_ATOMIC, 0);
        assert_ne!(usage(&desc, 53) & texture_usage::SHADER_ATOMIC, 0);
    }

    #[test]
    fn subresource_depth_scales_3d_mips_and_keeps_2d_arrays_at_one() {
        let vol = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            DepthOrArraySize: 64,
            ..Default::default()
        };
        assert_eq!(subresource_depth(&vol, 0), 64);
        assert_eq!(subresource_depth(&vol, 1), 32);
        assert_eq!(subresource_depth(&vol, 6), 1);
        assert_eq!(subresource_depth(&vol, 7), 1);

        let array2d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            DepthOrArraySize: 6,
            ..Default::default()
        };
        assert_eq!(subresource_depth(&array2d, 0), 1);
        assert_eq!(subresource_depth(&array2d, 2), 1);
    }

    fn tex_desc(format: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 8,
            Height: 8,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: flags,
            ..Default::default()
        }
    }

    #[test]
    fn exact_keeps_the_format_view_bit_where_a_view_of_another_format_comes() {
        let none = D3D12_RESOURCE_FLAGS(0);
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        // A concrete sampled or render-target texture without an sRGB twin (see
        // `srgb_twins_keep_pixel_format_view_under_exact_usage`): no bit at
        // either level.
        for flags in [none, rt] {
            let d = tex_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, flags);
            assert!(exact_needs_pfv(&d, 115, 1).is_none());
            assert!(exact_needs_pfv(&d, 115, 2).is_none());
        }
        // A typeless one, or a depth-stencil with a stencil plane: both levels.
        let typeless = tex_desc(DXGI_FORMAT_R8G8B8A8_TYPELESS, rt);
        assert!(exact_needs_pfv(&typeless, 70, 1).is_some());
        assert!(exact_needs_pfv(&typeless, 70, 2).is_some());
        let ds = tex_desc(
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        );
        assert!(exact_needs_pfv(&ds, formats::DEPTH32_STENCIL8, 2).is_some());
        // A concrete UAV texture (an R11G11B10 volume under an R32_UINT UAV):
        // level 1 keeps the bit, level 2 lets it go.
        let v = tex_desc(DXGI_FORMAT_R11G11B10_FLOAT, uav);
        assert!(exact_needs_pfv(&v, 92, 1).is_some());
        assert!(exact_needs_pfv(&v, 92, 2).is_none());
        // The other usage bits are the flags' doing, whatever the level.
        let both = usage(&v, 92);
        assert_ne!(both & texture_usage::SHADER_WRITE, 0);
    }

    #[test]
    fn tight_takes_the_format_view_usage_off_concrete_textures_only() {
        let none = D3D12_RESOURCE_FLAGS(0);
        // A concrete format: no typed view of another format comes, so TIGHT
        // takes the pixel-format view's usage off and the texture keeps its
        // compression; check counts it and changes nothing.
        let plain = tex_desc(DXGI_FORMAT_R8G8B8A8_UNORM, none);
        let plain_usage = usage(&plain, 70);
        assert_eq!(
            plain_usage,
            texture_usage::SHADER_READ | texture_usage::PIXEL_FORMAT_VIEW
        );
        let (off, none_audit) = tight_usage(Tight::Off, &plain, 70);
        assert_eq!(off, plain_usage);
        assert!(none_audit.is_none());
        let (check, audit) = tight_usage(Tight::Check, &plain, 70);
        assert_eq!(check, plain_usage, "check changes nothing");
        assert!(matches!(audit, Some(Audit::Drop(_))));
        let (on, _) = tight_usage(Tight::On, &plain, 70);
        assert_eq!(on, texture_usage::SHADER_READ);

        // A typeless resource: its typed views name other formats, so the
        // bit stays.
        let typeless = tex_desc(DXGI_FORMAT_R8G8B8A8_TYPELESS, none);
        let (on, audit) = tight_usage(Tight::On, &typeless, 70);
        assert_eq!(on, usage(&typeless, 70));
        assert!(matches!(audit, Some(Audit::Keep(_))));

        // A depth-stencil texture: its stencil plane is a view of
        // X32_Stencil8, so the bit stays; the render-target usage stays with
        // the depth-stencil flag.
        let ds = tex_desc(
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        );
        let (on, audit) = tight_usage(Tight::On, &ds, formats::DEPTH32_STENCIL8);
        assert_eq!(
            on,
            texture_usage::SHADER_READ
                | texture_usage::PIXEL_FORMAT_VIEW
                | texture_usage::RENDER_TARGET
        );
        assert!(matches!(audit, Some(Audit::Keep(_))));

        // A concrete depth texture without a stencil plane: the bit goes,
        // the render-target usage stays.
        let depth = tex_desc(
            DXGI_FORMAT_D32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        );
        let (on, audit) = tight_usage(Tight::On, &depth, 252);
        assert_eq!(
            on,
            texture_usage::SHADER_READ | texture_usage::RENDER_TARGET
        );
        assert!(matches!(audit, Some(Audit::Drop(_))));

        // A UAV texture keeps the shader-write usage whatever TIGHT does;
        // the pixel-format view's usage still goes where the format is
        // concrete.
        let uav = tex_desc(
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let (on, audit) = tight_usage(Tight::On, &uav, 125);
        assert_eq!(on, texture_usage::SHADER_READ | texture_usage::SHADER_WRITE);
        assert!(matches!(audit, Some(Audit::Drop(_))));
    }
}
