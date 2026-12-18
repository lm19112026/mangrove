//! `amd_fidelityfx_loader_xbox.dll`: AMD FidelityFX's API, served either by:
//! 1. The host's PC build of FidelityFX (`TARPON_FIDELITYFX_DIR`), or
//! 2. Apple's MetalFX (`TARPON_METALFX=1|temporal|spatial`, or automatically
//!    when `TARPON_FRAMEGEN=1`) on the native Metal D3D12 host (`--host metal`),
//!    with automatic fallback from `MTLFXTemporalScaler` to `MTLFXSpatialScaler`
//!    when the Apple Neural Engine is unavailable under Rosetta (Code=26), plus
//!    depth/motion snapshot packing for `MTLFXFrameInterpolator` (`tarponfx`).
//!
//! Without either, this module stays out of the registry and the title's own
//! console DLLs run as before.
#![allow(non_snake_case)]
// Title code calls these through its import table.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{CStr, c_char, c_void};
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, OnceLock};

use tarpon_gpu::object::Object;
use tarpon_metal::framegen::{self, Args as FgArgs, DEPTH_INVERTED, Kernels, Owned, Pack};
use tarpon_metal::fx::{MetalFx, SpatialScalerInfo, TemporalScalerInfo, TemporalScalerProps};
use tarpon_metal::interpolator::CodeSignature;
use tarpon_metal::{Handle, Winemetal, texture_usage};
use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12Resource};
use windows::core::Interface;

use crate::{HleModule, hle_export};

/// The PC build's upscaler, which has the five functions itself.
const DLL: &str = "amd_fidelityfx_upscaler_dx12.dll";

// Return codes.
const OK: u32 = 0;
const UNKNOWN_TYPE: u32 = 2;
const NO_PROVIDER: u32 = 4;
const PARAMETER: u32 = 6;

// Description types (FidelityFX SDK `ffx_upscale.h`).
const CREATE_UPSCALE: u64 = 0x1_0000;
const DISPATCH_UPSCALE: u64 = 0x1_0001;
const QUERY_RATIO_FROM_QUALITY: u64 = 0x1_0002;
const QUERY_RENDER_RES_FROM_QUALITY: u64 = 0x1_0003;
const QUERY_JITTER_PHASE_COUNT: u64 = 0x1_0004;
const QUERY_JITTER_OFFSET: u64 = 0x1_0005;
const DISPATCH_REACTIVE_MASK: u64 = 0x1_0006;
const CONFIGURE_KEYVALUE: u64 = 0x1_0007;
const QUERY_MEMORY_USAGE: u64 = 0x1_0008;
const MEMORY_USAGE_WITH_DEVICE: u64 = 0x1_0009;
const CONSOLE_BACKEND: u64 = 0x100_0002;
const HOST_BACKEND: u64 = 2;
const GET_VERSIONS: u64 = 4;
const GET_PROVIDER_VERSION: u64 = 6;

// `FfxApiCreateContextUpscaleFlags` bits.
const FLAG_HDR: u32 = 1 << 0;
const FLAG_DEPTH_INVERTED: u32 = 1 << 3;
const FLAG_AUTO_EXPOSURE: u32 = 1 << 5;

const METALFX_PROVIDER_ID: u64 = 0x4d46_5801;
const METALFX_PROVIDER_NAME: &CStr = c"MetalFX";

#[repr(C)]
#[derive(Clone, Copy)]
struct Header {
    kind: u64,
    next: *mut Header,
}

/// An upscaler context: flags, largest render and output sizes, a message
/// callback.
#[repr(C)]
#[derive(Clone, Copy)]
struct CreateUpscale {
    header: Header,
    flags: u32,
    max_render: [u32; 2],
    max_output: [u32; 2],
    message: usize,
}

/// The backend description: a device.
#[repr(C)]
struct Backend {
    header: Header,
    device: *mut c_void,
}

/// A resource, its description (type, format, sizes, mips, flags, usage)
/// and the state it is in.
#[repr(C)]
#[derive(Clone, Copy)]
struct Resource {
    resource: *mut c_void,
    description: [u32; 8],
    state: u32,
}

/// One upscaling: the command list, then colour, depth, motion vectors,
/// exposure, reactive mask, transparency mask and output; then jitter,
/// motion-vector scale, sizes, sharpening, frame time, pre-exposure, reset,
/// camera and flags.
#[repr(C)]
#[derive(Clone, Copy)]
struct DispatchUpscale {
    header: Header,
    list: *mut c_void,
    resources: [Resource; 7],
    rest: [u32; 18],
}

const _: () = assert!(size_of::<CreateUpscale>() == 0x30);
const _: () = assert!(size_of::<Resource>() == 0x30);
const _: () = assert!(size_of::<DispatchUpscale>() == 0x1b0);

/// The versions a backend offers: count in and out, ids, names.
#[repr(C)]
struct GetVersions {
    header: Header,
    create_kind: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const c_char,
}

#[repr(C)]
struct ProviderVersion {
    header: Header,
    id: u64,
    name: *const c_char,
}

#[repr(C)]
struct QueryRatio {
    header: Header,
    quality_mode: u32,
    _pad: u32,
    out_ratio: *mut f32,
}

#[repr(C)]
struct QueryRenderRes {
    header: Header,
    display_width: u32,
    display_height: u32,
    quality_mode: u32,
    _pad: u32,
    out_render_width: *mut u32,
    out_render_height: *mut u32,
}

#[repr(C)]
struct QueryPhaseCount {
    header: Header,
    render_width: u32,
    output_width: u32,
    out_count: *mut i32,
}

#[repr(C)]
struct QueryJitterOffset {
    header: Header,
    index: i32,
    phases: i32,
    out_x: *mut f32,
    out_y: *mut f32,
}

#[repr(C)]
struct QueryMemoryUsage {
    header: Header,
    out_usage: *mut [u64; 2],
}

#[repr(C)]
struct QueryMemoryUsageV2 {
    header: Header,
    device: *mut c_void,
    max_render: [u32; 2],
    max_output: [u32; 2],
    out_usage: *mut [u64; 2],
}

type Create = unsafe extern "C" fn(*mut *mut c_void, *mut Header, *const c_void) -> u32;
type Destroy = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> u32;
/// Configure, query and dispatch.
type Call = unsafe extern "C" fn(*mut *mut c_void, *mut Header) -> u32;

struct Host {
    create: Create,
    destroy: Destroy,
    configure: Call,
    query: Call,
    dispatch: Call,
    device: ID3D12Device,
}

// SAFETY: D3D12 devices are free-threaded; the rest is code.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MetalFxMode {
    Off,
    Auto,
    Temporal,
    Spatial,
}

enum ActiveBackend {
    HostDll(Host),
    MetalFx {
        mode: MetalFxMode,
        fx: &'static MetalFx,
        wm: &'static Winemetal,
    },
}

// SAFETY: `MetalFx` and `Winemetal` hold function pointers only; `Host` is Send+Sync.
unsafe impl Send for ActiveBackend {}
// SAFETY: as above.
unsafe impl Sync for ActiveBackend {}

static BACKEND: OnceLock<ActiveBackend> = OnceLock::new();

macro_rules! once {
    ($level:ident, $($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::$level!($($arg)*));
    }};
}

fn parse_metalfx_mode() -> MetalFxMode {
    if let Ok(v) = std::env::var("TARPON_METALFX") {
        let lower = v.trim().to_ascii_lowercase();
        return match lower.as_str() {
            "" | "0" | "false" | "off" | "no" => MetalFxMode::Off,
            "spatial" => MetalFxMode::Spatial,
            "temporal" => MetalFxMode::Temporal,
            _ => MetalFxMode::Auto,
        };
    }
    if std::env::var("TARPON_FRAMEGEN")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
    {
        return MetalFxMode::Auto;
    }
    MetalFxMode::Off
}

/// Serves the title's FidelityFX calls with the PC upscaler in `dir`
/// (`TARPON_FIDELITYFX_DIR`) if provided and valid, or with Apple's MetalFX
/// when `TARPON_METALFX=1|temporal|spatial` (or `TARPON_FRAMEGEN=1`) is set
/// on the native Metal host. Call once, before the import registry is first
/// used: it holds this module only when serving.
pub fn use_host_dir(dir: Option<&Path>) {
    if let Some(dir) = dir {
        match load(dir) {
            Ok((host, versions)) => {
                tracing::info!(folder = %dir.display(), versions, "FidelityFX: the host's upscaler serves the title's");
                tarpon_core::overlay::set_upscaler("FidelityFX (host DLL)");
                let _ = BACKEND.set(ActiveBackend::HostDll(host));
                return;
            }
            Err(why) => tracing::warn!(
                folder = %dir.display(),
                "FidelityFX: {why}; trying MetalFX or title DLLs"
            ),
        }
    }

    let mode = parse_metalfx_mode();
    if mode != MetalFxMode::Off {
        if !tarpon_gpu::external::metal_record_supported() {
            tracing::warn!(
                ?mode,
                "MetalFX requested (TARPON_METALFX), but native Metal host exports are unavailable; title DLLs run"
            );
            return;
        }
        let Some(wm) = Winemetal::get() else {
            tracing::warn!("MetalFX requested, but winemetal.dll is unavailable; title DLLs run");
            return;
        };
        let Some(fx) = MetalFx::get() else {
            tracing::warn!(
                "MetalFX requested, but winemetal MetalFX exports are unavailable; title DLLs run"
            );
            return;
        };
        tracing::info!(
            ?mode,
            framegen = tarpon_gpu::external::framegen_enabled(),
            "FidelityFX: Apple MetalFX serves amd_fidelityfx_loader_xbox.dll"
        );
        tarpon_core::overlay::set_upscaler(&format!("MetalFX {mode:?}"));
        let _ = BACKEND.set(ActiveBackend::MetalFx { mode, fx, wm });
        return;
    }

    tarpon_core::overlay::set_upscaler("the title's own FidelityFX");
    if dir.is_none() {
        tracing::info!(
            "no FidelityFX folder (TARPON_FIDELITYFX_DIR) and TARPON_METALFX off: a title's own FidelityFX DLLs run"
        );
    }
}

/// Whether the host's FidelityFX or MetalFX serves the title's.
pub(crate) fn serving() -> bool {
    BACKEND.get().is_some()
}

fn load(dir: &Path) -> Result<(Host, String), String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LoadLibraryExW,
    };
    let path = std::path::absolute(dir.join(DLL)).map_err(|e| e.to_string())?;
    if !path.is_file() {
        return Err(format!("no {DLL} there"));
    }
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let search = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
    // SAFETY: a NUL-terminated path to the user's FidelityFX build.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), null_mut(), search) };
    if module.is_null() {
        return Err(format!(
            "{DLL} did not load ({})",
            std::io::Error::last_os_error()
        ));
    }
    let find = |name: &CStr| {
        // SAFETY: a loaded module and a NUL-terminated name.
        unsafe { GetProcAddress(module, name.as_ptr().cast()) }
            .map(|f| f as *const c_void)
            .ok_or_else(|| format!("{DLL} has no {}", name.to_string_lossy()))
    };
    let device = tarpon_gpu::external::host_device().ok_or("there is no host GPU")?;
    // SAFETY: the API's exports, with its signatures.
    let host = unsafe {
        Host {
            create: std::mem::transmute::<*const c_void, Create>(find(c"ffxCreateContext")?),
            destroy: std::mem::transmute::<*const c_void, Destroy>(find(c"ffxDestroyContext")?),
            configure: std::mem::transmute::<*const c_void, Call>(find(c"ffxConfigure")?),
            query: std::mem::transmute::<*const c_void, Call>(find(c"ffxQuery")?),
            dispatch: std::mem::transmute::<*const c_void, Call>(find(c"ffxDispatch")?),
            device,
        }
    };
    let versions = versions(&host)?;
    Ok((host, versions))
}

fn versions(host: &Host) -> Result<String, String> {
    let mut count = 0u64;
    let mut query = GetVersions {
        header: Header {
            kind: GET_VERSIONS,
            next: null_mut(),
        },
        create_kind: CREATE_UPSCALE,
        device: host.device.as_raw(),
        count: &mut count,
        ids: null_mut(),
        names: null_mut(),
    };
    // SAFETY: a version query naming the host device.
    let code = unsafe { (host.query)(null_mut(), &mut query.header) };
    if code != OK || count == 0 {
        return Err(format!(
            "it offers no upscaler for the host GPU (code {code})"
        ));
    }
    let mut names = vec![null::<c_char>(); count as usize];
    query.names = names.as_mut_ptr();
    // SAFETY: as above, with room for `count` names.
    unsafe { (host.query)(null_mut(), &mut query.header) };
    Ok(names
        .iter()
        .filter(|n| !n.is_null())
        // SAFETY: NUL-terminated names the DLL keeps.
        .map(|&n| unsafe { CStr::from_ptr(n) }.to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join(", "))
}

fn link(upscale: &mut CreateUpscale, backend: &mut Backend) {
    let after = upscale.header.next;
    // SAFETY: the title's chain.
    backend.header.next = match unsafe { after.as_ref() } {
        Some(h) if h.kind == CONSOLE_BACKEND => h.next,
        _ => after,
    };
    backend.header.kind = HOST_BACKEND;
    upscale.header.next = &raw mut backend.header;
}

fn host_state(state: u32) -> Option<u32> {
    Some(match state {
        0x1 | 0x80 => 0,  // common, present
        0x2 => 0x8,       // unordered access
        0x4 => 0x40,      // compute read
        0x8 => 0x80,      // pixel read
        0xc => 0xc0,      // both
        0x10 => 0x800,    // copy source
        0x20 => 0x400,    // copy destination
        0x100 => 0x4,     // render target
        0x200 => 0x10,    // depth write
        _ => return None, // generic read, indirect arguments
    })
}

/// Halton radical inverse for base `base` (2 or 3) at 1-based `index`.
fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let b = base as f32;
    while index > 0 {
        f /= b;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// Official FidelityFX / MetalFX jitter phase count from render and display widths.
fn jitter_phase_count(render_width: u32, output_width: u32) -> i32 {
    let ratio = output_width.max(1) as f64 / render_width.max(1) as f64;
    ((8.0 * ratio * ratio).ceil() as i32).max(8)
}

/// Halton(2, 3) jitter offset in `[-0.5, 0.5]`.
fn jitter_offset(index: i32, phases: i32) -> (f32, f32) {
    let p = phases.max(1);
    let idx = index.rem_euclid(p) as u32 + 1;
    (halton(idx, 2) - 0.5, halton(idx, 3) - 0.5)
}

fn quality_ratio(mode: u32) -> f32 {
    match mode {
        0 => 1.0, // NativeAA
        1 => 1.5, // Quality
        2 => 1.7, // Balanced
        3 => 2.0, // Performance
        4 => 3.0, // Ultra Performance
        _ => 1.5,
    }
}

/// Cache key for a MetalFX scaler instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ScalerKey {
    device: Handle,
    color_fmt: u32,
    depth_fmt: u32,
    motion_fmt: u32,
    out_fmt: u32,
    color_size: [u32; 2],
    render_size: [u32; 2],
    out_tex_size: [u32; 2],
    /// What the scaler outputs: the picture's size, or, when the title renders
    /// more pixels than the picture has (supersampling), the render's size
    /// (1:1; a downsample to the picture follows).
    out_size: [u32; 2],
    out_usage: u32,
}

#[derive(Clone)]
enum CachedScaler {
    Temporal {
        scaler: Arc<Owned>,
        scratch_out: Option<Arc<Owned>>,
    },
    Spatial {
        scaler: Arc<Owned>,
        scratch_in: Option<Arc<Owned>>,
        scratch_out: Option<Arc<Owned>>,
        /// The kernels that resample the input at an unjittered grid into
        /// `scratch_in` (`TARPON_METALFX_UNJITTER=1`).
        unjitter: Option<&'static Kernels>,
    },
    BlitFallback,
}

/// `TARPON_METALFX_UNJITTER=1`: MetalFX's spatial scaler gets the title's
/// colour resampled at an unjittered grid first
/// (`tarpon_metal::framegen::encode_unjitter`). The title jitters its
/// projection each frame for its temporal upscaler, and the spatial scaler
/// (which runs where the temporal one cannot, as under Rosetta) does not
/// know the jitter: each picture moves by up to half a render pixel (1.5
/// output pixels from 1280x720 to 3840x2160), and frame generation blends
/// such pictures.
fn unjitter() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_METALFX_UNJITTER").is_ok_and(|v| v == "1"))
}

struct MetalCtxInner {
    key: Option<ScalerKey>,
    scaler: Option<CachedScaler>,
    temporal_failed: bool,
    /// Supersampling's staging picture for an output a shader cannot write:
    /// (size, format, texture).
    stage: Option<([u32; 2], u32, Arc<Owned>)>,
}

struct MetalCtx {
    flags: u32,
    max_render: [u32; 2],
    max_output: [u32; 2],
    mode: MetalFxMode,
    fx: &'static MetalFx,
    wm: &'static Winemetal,
    inner: Mutex<MetalCtxInner>,
}

impl MetalCtx {
    /// A texture a shader can write, of the picture's size and format
    /// (kept for the next dispatch).
    fn staging(&self, size: [u32; 2], format: u32, device: Handle) -> Option<Arc<Owned>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((s, f, tex)) = &inner.stage
            && *s == size
            && *f == format
        {
            return Some(tex.clone());
        }
        let tex = framegen::new_texture(
            self.wm,
            device,
            format,
            size,
            texture_usage::SHADER_READ | texture_usage::SHADER_WRITE,
        )
        .map(Arc::new)?;
        inner.stage = Some((size, format, tex.clone()));
        Some(tex)
    }

    fn ensure_scaler(&self, key: ScalerKey) -> CachedScaler {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.key == Some(key)
            && let Some(cached) = &inner.scaler
        {
            return cached.clone();
        }
        let fx = self.fx;
        let wm = self.wm;
        let device = key.device;

        // SAFETY: winemetal autorelease pool around MetalFX scaler creation.
        let pool = unsafe { (wm.NSAutoreleasePool_alloc_init)() };
        let mut chosen: Option<CachedScaler> = None;

        // 1. Try MTLFXTemporalScaler unless user forced Spatial, ANE already
        // failed, or the process is unsigned and asked for spatial then.
        if self.mode != MetalFxMode::Spatial
            && !inner.temporal_failed
            && temporal_by_signature()
            && key.depth_fmt != 0
            && key.motion_fmt != 0
            // SAFETY: live device handle.
            && unsafe { (fx.MTLDevice_supportsFXTemporalScaler)(device) }
        {
            let info = TemporalScalerInfo {
                color_format: key.color_fmt,
                output_format: key.out_fmt,
                depth_format: key.depth_fmt,
                motion_format: key.motion_fmt,
                input_width: key.color_size[0],
                input_height: key.color_size[1],
                output_width: key.out_size[0],
                output_height: key.out_size[1],
                input_content_min_scale: 1.0,
                input_content_max_scale: 3.0,
                auto_exposure: (self.flags & FLAG_AUTO_EXPOSURE) != 0,
                input_content_properties_enabled: true,
                requires_synchronous_initialization: false,
            };
            // SAFETY: live device and valid `TemporalScalerInfo`.
            let handle = unsafe { (fx.MTLDevice_newTemporalScaler)(device, &info) };
            if handle != 0 {
                let needed = texture_usage::SHADER_READ
                    | texture_usage::SHADER_WRITE
                    | texture_usage::RENDER_TARGET;
                let needs_scratch =
                    key.out_tex_size != key.out_size || (key.out_usage & needed) != needed;
                let scratch_out = if needs_scratch {
                    framegen::new_texture(wm, device, key.out_fmt, key.out_size, needed)
                        .map(Arc::new)
                } else {
                    None
                };
                if !needs_scratch || scratch_out.is_some() {
                    tracing::info!(
                        render = ?key.render_size,
                        color = ?key.color_size,
                        output = ?key.out_size,
                        color_fmt = key.color_fmt,
                        depth_fmt = key.depth_fmt,
                        motion_fmt = key.motion_fmt,
                        out_fmt = key.out_fmt,
                        scratch_out = scratch_out.is_some(),
                        "MetalFX: MTLFXTemporalScaler active"
                    );
                    tarpon_core::overlay::set_upscaler(if key.out_size == key.render_size {
                        "MetalFX temporal (1:1)"
                    } else {
                        "MetalFX temporal"
                    });
                    chosen = Some(CachedScaler::Temporal {
                        scaler: Arc::new(Owned(handle)),
                        scratch_out,
                    });
                } else {
                    // SAFETY: releasing unused scaler.
                    unsafe { (wm.NSObject_release)(handle) };
                }
            } else {
                inner.temporal_failed = true;
                tracing::info!(
                    render = ?key.render_size,
                    output = ?key.out_size,
                    color_fmt = key.color_fmt,
                    depth_fmt = key.depth_fmt,
                    motion_fmt = key.motion_fmt,
                    out_fmt = key.out_fmt,
                    "MetalFX: MTLFXTemporalScaler unavailable (ANE/Rosetta Code=26 or unsupported format); falling back to MTLFXSpatialScaler"
                );
            }
        }

        // 2. Fallback to MTLFXSpatialScaler.
        if chosen.is_none()
            // SAFETY: live device handle.
            && unsafe { (fx.MTLDevice_supportsFXSpatialScaler)(device) }
        {
            let info = SpatialScalerInfo {
                color_format: key.color_fmt,
                output_format: key.out_fmt,
                input_width: key.render_size[0],
                input_height: key.render_size[1],
                output_width: key.out_size[0],
                output_height: key.out_size[1],
            };
            // SAFETY: live device and valid `SpatialScalerInfo`.
            let handle = unsafe { (fx.MTLDevice_newSpatialScaler)(device, &info) };
            if handle != 0 {
                let unjitter = if unjitter() {
                    match Kernels::get(wm, device) {
                        Ok(k) => Some(k),
                        Err(why) => {
                            once!(
                                warn,
                                %why,
                                "MetalFX: the jitter is not undone ahead of the spatial scaler"
                            );
                            None
                        }
                    }
                } else {
                    None
                };
                let needs_in = key.color_size != key.render_size || unjitter.is_some();
                let scratch_in = if needs_in {
                    framegen::new_texture(
                        wm,
                        device,
                        key.color_fmt,
                        key.render_size,
                        if unjitter.is_some() {
                            texture_usage::SHADER_READ | texture_usage::SHADER_WRITE
                        } else {
                            texture_usage::SHADER_READ
                        },
                    )
                    .map(Arc::new)
                } else {
                    None
                };
                let needed_out = texture_usage::SHADER_READ | texture_usage::RENDER_TARGET;
                let needs_out =
                    key.out_tex_size != key.out_size || (key.out_usage & needed_out) != needed_out;
                let scratch_out = if needs_out {
                    framegen::new_texture(wm, device, key.out_fmt, key.out_size, needed_out)
                        .map(Arc::new)
                } else {
                    None
                };
                if (!needs_in || scratch_in.is_some()) && (!needs_out || scratch_out.is_some()) {
                    tracing::info!(
                        render = ?key.render_size,
                        color = ?key.color_size,
                        output = ?key.out_size,
                        color_fmt = key.color_fmt,
                        out_fmt = key.out_fmt,
                        scratch_in = scratch_in.is_some(),
                        scratch_out = scratch_out.is_some(),
                        unjittered = unjitter.is_some(),
                        "MetalFX: MTLFXSpatialScaler active"
                    );
                    tarpon_core::overlay::set_upscaler("MetalFX spatial");
                    chosen = Some(CachedScaler::Spatial {
                        scaler: Arc::new(Owned(handle)),
                        scratch_in,
                        scratch_out,
                        unjitter,
                    });
                } else {
                    // SAFETY: releasing unused scaler.
                    unsafe { (wm.NSObject_release)(handle) };
                }
            } else {
                tracing::warn!(
                    render = ?key.render_size,
                    output = ?key.out_size,
                    color_fmt = key.color_fmt,
                    out_fmt = key.out_fmt,
                    "MetalFX: MTLFXSpatialScaler creation failed; falling back to blit copy"
                );
            }
        }

        // SAFETY: draining autorelease pool created above.
        unsafe { (wm.NSObject_release)(pool) };

        let result = chosen.unwrap_or(CachedScaler::BlitFallback);
        inner.key = Some(key);
        inner.scaler = Some(result.clone());
        result
    }
}

/// Payload owned by a recorded `TarponMetalRecord` work item until the host
/// command list is reset or released.
struct MetalDispatchWork {
    wm: &'static Winemetal,
    fx: &'static MetalFx,
    scaler: CachedScaler,
    /// Keeps the underlying D3D12 / Metal textures alive until list reset.
    _keep: Vec<ID3D12Resource>,
    color: Handle,
    depth: Handle,
    motion: Handle,
    exposure: Handle,
    output: Handle,
    /// The colour texture's size (`render` is the part of it rendered).
    color_size: [u32; 2],
    render: [u32; 2],
    out_size: [u32; 2],
    props: TemporalScalerProps,
    /// Optional FrameGen depth+motion snapshot packing to run in the same
    /// command buffer before/with the upscaler.
    fg_pack: Option<(&'static Kernels, Arc<Owned>, Pack)>,
    /// Supersampling: the scaler's picture (at the render's size) is brought
    /// down to `out_size` by the area filter.
    ssaa: Option<SsaaWork>,
}

/// What supersampling adds to a dispatch.
struct SsaaWork {
    kernels: &'static Kernels,
    /// The size the scaler works at and the filter reads.
    size: [u32; 2],
    /// The values are display-coded (`tarpon_metal::ssaa::gamma_coded`).
    gamma: bool,
    /// Where the filter writes when the title's output cannot be written by a
    /// shader; copied to the output after.
    stage: Option<Arc<Owned>>,
}

/// Encodes the downsample from `src` (`work.size`) to the title's output.
///
/// # Safety
/// As `framegen::encode_ssaa_down`.
unsafe fn encode_ssaa(
    w: &MetalDispatchWork,
    ss: &SsaaWork,
    cmdbuf: Handle,
    fence: Handle,
    src: Handle,
    src_size: [u32; 2],
) {
    let dst = ss.stage.as_ref().map_or(w.output, |s| s.0);
    // SAFETY: by the caller; `dst` is the output or our staging texture.
    unsafe {
        framegen::encode_ssaa_down(
            w.wm, ss.kernels, cmdbuf, fence, src, dst, src_size, w.out_size, ss.gamma,
        );
    }
    if let Some(stage) = &ss.stage {
        // SAFETY: copy the filtered picture into the title's output texture.
        unsafe {
            tarpon_gpu::external::encode_blit_copy(
                w.wm, cmdbuf, fence, stage.0, w.output, w.out_size,
            );
        }
    }
}

unsafe extern "system" fn run_metal_dispatch(ctx: *mut c_void, cmdbuf: Handle, fence: Handle) {
    // SAFETY: `ctx` is a live `Box<MetalDispatchWork>` until `release_metal_dispatch`.
    let w = unsafe { &*ctx.cast::<MetalDispatchWork>() };

    // 1. Pack depth + motion vectors into the FrameGen snapshot before later
    //    passes reuse the title's textures.
    if let Some((kernels, _snap_keep, pack)) = &w.fg_pack {
        // SAFETY: `cmdbuf` has no open encoder, `fence` orders encoders, and
        // `_keep` + `_snap_keep` keep all textures alive.
        unsafe { framegen::encode_pack(w.wm, kernels, cmdbuf, fence, pack) };
    }

    // 2. Encode the MetalFX upscaler (or fallback blit).
    match &w.scaler {
        CachedScaler::Temporal {
            scaler,
            scratch_out,
        } => {
            let dst = scratch_out.as_ref().map_or(w.output, |s| s.0);
            // SAFETY: live command buffer (no open encoder), scaler, textures, fence.
            unsafe {
                (w.fx.MTLCommandBuffer_encodeTemporalScale)(
                    cmdbuf, scaler.0, w.color, dst, w.depth, w.motion, w.exposure, fence, &w.props,
                );
            }
            if let (Some(ss), Some(scratch)) = (&w.ssaa, scratch_out) {
                // SAFETY: the scaler's picture at the render's size, filtered down.
                unsafe { encode_ssaa(w, ss, cmdbuf, fence, scratch.0, ss.size) };
            } else if let Some(scratch) = scratch_out {
                // SAFETY: copy scaled output into the title's output texture.
                unsafe {
                    tarpon_gpu::external::encode_blit_copy(
                        w.wm, cmdbuf, fence, scratch.0, w.output, w.out_size,
                    );
                }
            }
        }
        CachedScaler::Spatial {
            scaler,
            scratch_in,
            scratch_out,
            unjitter,
        } => {
            let src = if let Some(scratch) = scratch_in {
                match unjitter {
                    // SAFETY: the `render` part of the colour, resampled at an
                    // unjittered grid into our texture of that size.
                    Some(kernels) => unsafe {
                        framegen::encode_unjitter(
                            w.wm,
                            kernels,
                            cmdbuf,
                            fence,
                            w.color,
                            scratch.0,
                            w.render,
                            w.color_size,
                            [w.props.jitter_offset_x, w.props.jitter_offset_y],
                        );
                    },
                    // SAFETY: extract active `render` sub-rectangle for spatial scaler.
                    None => unsafe {
                        tarpon_gpu::external::encode_blit_copy(
                            w.wm, cmdbuf, fence, w.color, scratch.0, w.render,
                        );
                    },
                }
                scratch.0
            } else {
                w.color
            };
            let dst = scratch_out.as_ref().map_or(w.output, |s| s.0);
            // SAFETY: live command buffer (no open encoder), spatial scaler, textures, fence.
            unsafe {
                (w.fx.MTLCommandBuffer_encodeSpatialScale)(cmdbuf, scaler.0, src, dst, fence);
            }
            if let (Some(ss), Some(scratch)) = (&w.ssaa, scratch_out) {
                // SAFETY: the scaler's picture at the render's size, filtered down.
                unsafe { encode_ssaa(w, ss, cmdbuf, fence, scratch.0, ss.size) };
            } else if let Some(scratch) = scratch_out {
                // SAFETY: copy scaled output into the title's output texture.
                unsafe {
                    tarpon_gpu::external::encode_blit_copy(
                        w.wm, cmdbuf, fence, scratch.0, w.output, w.out_size,
                    );
                }
            }
        }
        CachedScaler::BlitFallback if w.ssaa.is_some() => {
            // No scaler: the title's own render, filtered down.
            if let Some(ss) = &w.ssaa {
                // SAFETY: the render region of the colour, filtered down.
                unsafe { encode_ssaa(w, ss, cmdbuf, fence, w.color, w.render) };
            }
        }
        CachedScaler::BlitFallback => {
            let size = [
                w.render[0].min(w.out_size[0]),
                w.render[1].min(w.out_size[1]),
            ];
            // SAFETY: fallback copy when neither temporal nor spatial scaler built.
            unsafe {
                tarpon_gpu::external::encode_blit_copy(
                    w.wm, cmdbuf, fence, w.color, w.output, size,
                );
            }
        }
    }
}

unsafe extern "system" fn release_metal_dispatch(ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: matches `Box::into_raw` in `dispatch_metalfx`.
        drop(unsafe { Box::from_raw(ctx.cast::<MetalDispatchWork>()) });
    }
}

fn dispatch_metalfx(ctx_ptr: *mut *mut c_void, desc: *mut Header) -> u32 {
    if ctx_ptr.is_null() || desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: created in `ffxCreateContext` as `Box<MetalCtx>`.
    let raw_ctx = unsafe { *ctx_ptr };
    if raw_ctx.is_null() {
        return PARAMETER;
    }
    // SAFETY: live `MetalCtx` until `ffxDestroyContext`.
    let mctx = unsafe { &*raw_ctx.cast::<MetalCtx>() };
    // SAFETY: caller passes a valid `Header`.
    let kind = unsafe { (*desc).kind };
    if kind == DISPATCH_REACTIVE_MASK {
        return OK;
    }
    if kind != DISPATCH_UPSCALE {
        once!(
            warn,
            kind = format_args!("{kind:#x}"),
            "MetalFX: ignoring non-upscale dispatch"
        );
        return UNKNOWN_TYPE;
    }
    // SAFETY: `kind == DISPATCH_UPSCALE`.
    let dispatch = unsafe { desc.cast::<DispatchUpscale>().read() };
    let list = dispatch.list.cast::<Object>().cast_const();

    let mut host_res: [Option<ID3D12Resource>; 7] = Default::default();
    let mut mtl_tex: [Option<tarpon_metal::external::Texture>; 7] = Default::default();
    let mut keep: Vec<ID3D12Resource> = Vec::with_capacity(5);

    for i in [0usize, 1, 2, 3, 6] {
        let r = dispatch.resources[i];
        if r.resource.is_null() {
            continue;
        }
        let wanted = host_state(r.state).unwrap_or(0);
        let Some((tex, _)) =
            tarpon_gpu::external::host_texture(list, r.resource.cast::<Object>(), wanted)
        else {
            if i == 0 || i == 6 {
                once!(
                    warn,
                    slot = i,
                    state = r.state,
                    "MetalFX: required color/output resource has no host texture"
                );
                return PARAMETER;
            }
            continue;
        };
        let Some(mt) = tarpon_gpu::external::metal_texture(&tex) else {
            if i == 0 || i == 6 {
                once!(warn, slot = i, "MetalFX: TarponMetalTexture failed");
                return PARAMETER;
            }
            continue;
        };
        mtl_tex[i] = Some(mt);
        keep.push(tex.clone());
        host_res[i] = Some(tex);
    }

    let (Some(color_mt), Some(out_mt)) = (mtl_tex[0], mtl_tex[6]) else {
        return PARAMETER;
    };
    let depth_mt = mtl_tex[1];
    let motion_mt = mtl_tex[2];
    let exposure_mt = mtl_tex[3];

    let r = dispatch.rest;
    let jitter = [f32::from_bits(r[0]), f32::from_bits(r[1])];
    let motion_scale = [f32::from_bits(r[2]), f32::from_bits(r[3])];
    let render = [
        if r[4] > 0 { r[4] } else { color_mt.width }.min(color_mt.width),
        if r[5] > 0 { r[5] } else { color_mt.height }.min(color_mt.height),
    ];
    let out_size = [
        if r[6] > 0 { r[6] } else { out_mt.width }.min(out_mt.width),
        if r[7] > 0 { r[7] } else { out_mt.height }.min(out_mt.height),
    ];
    // The in-game overlay's render and output sizes (two stores).
    tarpon_core::overlay::note_resolution((render[0], render[1]), (out_size[0], out_size[1]));
    let frame_ms = f32::from_bits(r[10]);
    let pre_exposure = f32::from_bits(r[11]);
    let reset = (r[12] & 0xff) != 0;
    let near = f32::from_bits(r[13]);
    let far = f32::from_bits(r[14]);
    let fov_radians = f32::from_bits(r[15]);
    let depth_reversed = (mctx.flags & FLAG_DEPTH_INVERTED) != 0;

    once!(
        info,
        render = ?render,
        output = ?out_size,
        color_fmt = color_mt.pixel_format,
        depth_fmt = depth_mt.map_or(0, |d| d.pixel_format),
        motion_fmt = motion_mt.map_or(0, |m| m.pixel_format),
        out_fmt = out_mt.pixel_format,
        jitter = ?jitter,
        motion_scale = ?motion_scale,
        frame_ms,
        depth_reversed,
        "MetalFX: first ffxDispatch"
    );

    // Supersampling: the title renders more pixels than the picture it asks
    // for (`TARPON_SUPERSAMPLE`). MetalFX's temporal scaler cannot make a
    // picture smaller, so it runs 1:1 at the render's size and the area
    // filter brings the result down to `out_size`.
    let big = [
        render[0].max(color_mt.width),
        render[1].max(color_mt.height),
    ];
    let mut ssaa_size = tarpon_metal::ssaa::supersampled(big, out_size);
    let mut ssaa_kernels = None;
    if ssaa_size.is_some() {
        match Kernels::get(mctx.wm, color_mt.device) {
            Ok(k) => ssaa_kernels = Some(k),
            Err(why) => {
                once!(warn, %why, "supersampling: the downsample kernel is unavailable; the picture is cropped");
                ssaa_size = None;
            }
        }
    }
    if ssaa_size.is_some() {
        once!(
            info,
            render = ?render,
            output = ?out_size,
            scaler = ?ssaa_size,
            "supersampling: the title renders more than the output (scaler 1:1, area filter down)"
        );
    }
    let key = ScalerKey {
        device: color_mt.device,
        color_fmt: color_mt.pixel_format,
        depth_fmt: depth_mt.map_or(0, |d| d.pixel_format),
        motion_fmt: motion_mt.map_or(0, |m| m.pixel_format),
        out_fmt: out_mt.pixel_format,
        color_size: [color_mt.width, color_mt.height],
        render_size: render,
        out_tex_size: [out_mt.width, out_mt.height],
        out_size: ssaa_size.unwrap_or(out_size),
        out_usage: out_mt.usage,
    };
    let scaler = mctx.ensure_scaler(key);

    // Prepare FrameGen depth+motion snapshot packing if TARPON_FRAMEGEN=1.
    let mut fg_pack = None;
    let mut fg_handoff = None;
    if (tarpon_gpu::external::framegen_enabled() || tarpon_gpu::external::mvfg_enabled())
        && let (Some(d_mt), Some(m_mt)) = (depth_mt, motion_mt)
    {
        match Kernels::get(mctx.wm, color_mt.device) {
            Ok(kernels) => {
                // Supersampling: frame generation works at the picture's size
                // (as at 1:1), its snapshot made from the render's depth and
                // motion by point sampling at the centres of the areas.
                let snap_size = if ssaa_size.is_some() {
                    out_size
                } else {
                    render
                };
                if let Some(snap_owned) = tarpon_gpu::external::acquire_framegen_snapshot(
                    mctx.wm,
                    color_mt.device,
                    snap_size,
                ) {
                    let mut fg_args = FgArgs::new(snap_size, out_size);
                    // Motion in UV units: the title's, over its own render size.
                    fg_args.motion_scale = [
                        motion_scale[0] / render[0].max(1) as f32,
                        motion_scale[1] / render[1].max(1) as f32,
                    ];
                    fg_args.src_render = render;
                    fg_args.motion_size = [m_mt.width, m_mt.height];
                    fg_args.flags = if depth_reversed { DEPTH_INVERTED } else { 0 };
                    let pack = Pack {
                        depth: d_mt.texture,
                        depth_format: d_mt.pixel_format,
                        motion: m_mt.texture,
                        snapshot: snap_owned.0,
                        args: fg_args,
                    };
                    fg_pack = Some((kernels, snap_owned.clone(), pack));
                    fg_handoff = Some(tarpon_gpu::external::FrameGenSnapshot {
                        generation: 0,
                        snapshot: snap_owned,
                        render: snap_size,
                        motion_scale,
                        // In the snapshot's pixels (they are the render's at 1:1).
                        jitter: [
                            jitter[0] * snap_size[0] as f32 / render[0].max(1) as f32,
                            jitter[1] * snap_size[1] as f32 / render[1].max(1) as f32,
                        ],
                        frame_ms,
                        near,
                        far,
                        fov_radians,
                        reset,
                        depth_reversed,
                    });
                }
            }
            Err(why) => {
                once!(warn, %why, "FrameGen: pack kernels unavailable");
            }
        }
    }

    let props = TemporalScalerProps {
        input_content_width: render[0],
        input_content_height: render[1],
        reset,
        depth_reversed,
        motion_vector_scale_x: motion_scale[0],
        motion_vector_scale_y: motion_scale[1],
        jitter_offset_x: jitter[0],
        jitter_offset_y: jitter[1],
        pre_exposure: if pre_exposure > 0.0 && pre_exposure.is_finite() {
            pre_exposure
        } else {
            1.0
        },
    };

    let ssaa = match (ssaa_size, ssaa_kernels) {
        (Some(size), Some(kernels)) => {
            let usable = out_mt.usage & texture_usage::SHADER_WRITE != 0;
            let stage = if usable {
                None
            } else {
                mctx.staging(out_size, out_mt.pixel_format, color_mt.device)
            };
            if usable || stage.is_some() {
                Some(SsaaWork {
                    kernels,
                    size,
                    gamma: tarpon_metal::ssaa::gamma_coded(
                        (mctx.flags & FLAG_HDR) != 0,
                        out_mt.pixel_format,
                    ),
                    stage,
                })
            } else {
                once!(
                    warn,
                    "supersampling: no staging texture for the output; the picture is cropped"
                );
                None
            }
        }
        _ => None,
    };

    let has_fg = fg_pack.is_some();
    let work_box = Box::new(MetalDispatchWork {
        wm: mctx.wm,
        fx: mctx.fx,
        scaler,
        _keep: keep,
        color: color_mt.texture,
        depth: depth_mt.map_or(0, |d| d.texture),
        motion: motion_mt.map_or(0, |m| m.texture),
        exposure: exposure_mt.map_or(0, |e| e.texture),
        output: out_mt.texture,
        color_size: [color_mt.width, color_mt.height],
        render,
        out_size,
        props,
        fg_pack,
        ssaa,
    });
    let label = if has_fg {
        c"MetalFX upscaler + FG pack"
    } else {
        c"MetalFX upscaler"
    };
    let work = tarpon_metal::external::Work {
        run: run_metal_dispatch,
        release: release_metal_dispatch,
        ctx: Box::into_raw(work_box).cast::<c_void>(),
        label: label.as_ptr(),
    };

    let recorded = tarpon_gpu::external::record(list, |host_list| {
        tarpon_gpu::external::metal_record(host_list, &work)
    })
    .unwrap_or_else(|| {
        // SAFETY: `record` did not run, so we release `work.ctx` ourselves.
        unsafe { release_metal_dispatch(work.ctx) };
        false
    });

    if !recorded {
        return PARAMETER;
    }
    if let Some(snap) = fg_handoff {
        tarpon_gpu::external::attach_framegen_snapshot(list, snap);
    }
    OK
}

fn query_metalfx(desc: *mut Header) -> u32 {
    if desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: caller passes a valid FidelityFX query header.
    let kind = unsafe { (*desc).kind };
    match kind {
        GET_VERSIONS => {
            // SAFETY: `kind == GET_VERSIONS`.
            let q = unsafe { &mut *desc.cast::<GetVersions>() };
            if q.count.is_null() {
                return PARAMETER;
            }
            // SAFETY: caller provides writable `count`, and optional `ids`/`names`.
            unsafe {
                let cap = *q.count;
                *q.count = 1;
                if cap >= 1 {
                    if !q.ids.is_null() {
                        *q.ids = METALFX_PROVIDER_ID;
                    }
                    if !q.names.is_null() {
                        *q.names = METALFX_PROVIDER_NAME.as_ptr();
                    }
                }
            }
            OK
        }
        GET_PROVIDER_VERSION => {
            // SAFETY: `kind == GET_PROVIDER_VERSION`.
            let q = unsafe { &mut *desc.cast::<ProviderVersion>() };
            q.id = METALFX_PROVIDER_ID;
            q.name = METALFX_PROVIDER_NAME.as_ptr();
            OK
        }
        QUERY_RATIO_FROM_QUALITY => {
            // SAFETY: `kind == QUERY_RATIO_FROM_QUALITY`.
            let q = unsafe { &mut *desc.cast::<QueryRatio>() };
            if q.out_ratio.is_null() {
                return PARAMETER;
            }
            // SAFETY: writable output float.
            unsafe { *q.out_ratio = quality_ratio(q.quality_mode) };
            OK
        }
        QUERY_RENDER_RES_FROM_QUALITY => {
            // SAFETY: `kind == QUERY_RENDER_RES_FROM_QUALITY`.
            let q = unsafe { &mut *desc.cast::<QueryRenderRes>() };
            let ratio = quality_ratio(q.quality_mode);
            let rw = ((q.display_width as f32 / ratio).round() as u32).max(1);
            let rh = ((q.display_height as f32 / ratio).round() as u32).max(1);
            // SAFETY: writable outputs when non-null.
            unsafe {
                if !q.out_render_width.is_null() {
                    *q.out_render_width = rw;
                }
                if !q.out_render_height.is_null() {
                    *q.out_render_height = rh;
                }
            }
            OK
        }
        QUERY_JITTER_PHASE_COUNT => {
            // SAFETY: `kind == QUERY_JITTER_PHASE_COUNT`.
            let q = unsafe { &mut *desc.cast::<QueryPhaseCount>() };
            if q.out_count.is_null() {
                return PARAMETER;
            }
            // SAFETY: writable output i32.
            unsafe { *q.out_count = jitter_phase_count(q.render_width, q.output_width) };
            OK
        }
        QUERY_JITTER_OFFSET => {
            // SAFETY: `kind == QUERY_JITTER_OFFSET`.
            let q = unsafe { &mut *desc.cast::<QueryJitterOffset>() };
            let (x, y) = jitter_offset(q.index, q.phases);
            // SAFETY: writable outputs when non-null.
            unsafe {
                if !q.out_x.is_null() {
                    *q.out_x = x;
                }
                if !q.out_y.is_null() {
                    *q.out_y = y;
                }
            }
            OK
        }
        QUERY_MEMORY_USAGE => {
            // SAFETY: `kind == QUERY_MEMORY_USAGE`.
            let q = unsafe { &mut *desc.cast::<QueryMemoryUsage>() };
            if !q.out_usage.is_null() {
                // SAFETY: writable `[u64; 2]`.
                unsafe { *q.out_usage = [16 << 20, 0] };
            }
            OK
        }
        MEMORY_USAGE_WITH_DEVICE => {
            // SAFETY: `kind == MEMORY_USAGE_WITH_DEVICE`.
            let q = unsafe { &mut *desc.cast::<QueryMemoryUsageV2>() };
            if !q.out_usage.is_null() {
                // SAFETY: writable `[u64; 2]`.
                unsafe { *q.out_usage = [16 << 20, 0] };
            }
            OK
        }
        _ => {
            once!(
                warn,
                kind = format_args!("{kind:#x}"),
                "MetalFX: unhandled ffxQuery kind"
            );
            UNKNOWN_TYPE
        }
    }
}

extern "C" fn ffxCreateContext(
    context: *mut *mut c_void,
    desc: *mut Header,
    memory: *const c_void,
) -> u32 {
    let Some(backend) = BACKEND.get() else {
        return NO_PROVIDER;
    };
    if context.is_null() || desc.is_null() {
        return PARAMETER;
    }
    // SAFETY: the title passes a chain of descriptions.
    let kind = unsafe { (*desc).kind };
    if kind != CREATE_UPSCALE {
        once!(
            warn,
            kind = format_args!("{kind:#x}"),
            "FidelityFX: only the upscaler runs on the host; another effect was refused"
        );
        return NO_PROVIDER;
    }
    // SAFETY: an upscaler description, by its type.
    let mut upscale = unsafe { desc.cast::<CreateUpscale>().read() };

    match backend {
        ActiveBackend::MetalFx { mode, fx, wm } => {
            let mctx = Box::new(MetalCtx {
                flags: upscale.flags,
                max_render: upscale.max_render,
                max_output: upscale.max_output,
                mode: *mode,
                fx,
                wm,
                inner: Mutex::new(MetalCtxInner {
                    key: None,
                    scaler: None,
                    temporal_failed: false,
                    stage: None,
                }),
            });
            tracing::info!(
                mode = ?mode,
                max_render = ?mctx.max_render,
                max_output = ?mctx.max_output,
                flags = format_args!("{:#x}", mctx.flags),
                "MetalFX: upscaler context created"
            );
            // SAFETY: caller provides writable `context` pointer.
            unsafe { *context = Box::into_raw(mctx).cast::<c_void>() };
            OK
        }
        ActiveBackend::HostDll(host) => {
            let mut backend_desc = Backend {
                header: Header {
                    kind: HOST_BACKEND,
                    next: null_mut(),
                },
                device: host.device.as_raw(),
            };
            link(&mut upscale, &mut backend_desc);
            // SAFETY: a PC chain; the title's later descriptions live for the call.
            let code = unsafe { (host.create)(context, &mut upscale.header, memory) };
            if code != OK {
                tracing::error!(code, render = ?upscale.max_render, output = ?upscale.max_output, flags = format_args!("{:#x}", upscale.flags), "FidelityFX: the host refused the title's upscaler");
                return code;
            }
            let mut version = ProviderVersion {
                header: Header {
                    kind: GET_PROVIDER_VERSION,
                    next: null_mut(),
                },
                id: 0,
                name: null(),
            };
            // SAFETY: a provider query on the context just made.
            unsafe { (host.query)(context, &mut version.header) };
            // SAFETY: a NUL-terminated name the DLL keeps, if any.
            let name = (!version.name.is_null())
                .then(|| unsafe { CStr::from_ptr(version.name) }.to_string_lossy());
            tracing::info!(
                provider = name.as_deref().unwrap_or("?"),
                id = format_args!("{:#x}", version.id),
                render = ?upscale.max_render,
                output = ?upscale.max_output,
                flags = format_args!("{:#x}", upscale.flags),
                "FidelityFX: upscaler context on the host"
            );
            OK
        }
    }
}

extern "C" fn ffxDestroyContext(context: *mut *mut c_void, memory: *const c_void) -> u32 {
    let Some(backend) = BACKEND.get() else {
        return NO_PROVIDER;
    };
    match backend {
        ActiveBackend::MetalFx { .. } => {
            if !context.is_null() {
                // SAFETY: `context` is non-null and holds the handle returned by `ffxCreateContext`.
                let ptr = unsafe { std::ptr::replace(context, null_mut()) };
                if !ptr.is_null() {
                    // SAFETY: matches `Box::into_raw` in `ffxCreateContext`.
                    drop(unsafe { Box::from_raw(ptr.cast::<MetalCtx>()) });
                }
            }
            OK
        }
        ActiveBackend::HostDll(h) => {
            // SAFETY: the title passes its context.
            unsafe { (h.destroy)(context, memory) }
        }
    }
}

/// Settings (key-value pairs, debug messages) name nothing console-specific.
extern "C" fn ffxConfigure(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    let Some(backend) = BACKEND.get() else {
        return NO_PROVIDER;
    };
    match backend {
        ActiveBackend::MetalFx { .. } => {
            if !desc.is_null() {
                // SAFETY: caller passes a valid header.
                let kind = unsafe { (*desc).kind };
                if kind != CONFIGURE_KEYVALUE {
                    once!(
                        debug,
                        kind = format_args!("{kind:#x}"),
                        "MetalFX: ffxConfigure ignored"
                    );
                }
            }
            OK
        }
        ActiveBackend::HostDll(h) => {
            // SAFETY: the title passes its context and descriptions.
            unsafe { (h.configure)(context, desc) }
        }
    }
}

extern "C" fn ffxQuery(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    let Some(backend) = BACKEND.get() else {
        return NO_PROVIDER;
    };
    if desc.is_null() {
        return PARAMETER;
    }
    match backend {
        ActiveBackend::MetalFx { .. } => query_metalfx(desc),
        ActiveBackend::HostDll(host) => {
            // SAFETY: the title passes a description.
            let kind = unsafe { (*desc).kind };
            if kind == GET_VERSIONS || kind == MEMORY_USAGE_WITH_DEVICE {
                once!(
                    warn,
                    kind = format_args!("{kind:#x}"),
                    "FidelityFX: a query naming a device was refused"
                );
                return PARAMETER;
            }
            // SAFETY: as above.
            unsafe { (host.query)(context, desc) }
        }
    }
}

extern "C" fn ffxDispatch(context: *mut *mut c_void, desc: *mut Header) -> u32 {
    let Some(backend) = BACKEND.get() else {
        return NO_PROVIDER;
    };
    if desc.is_null() {
        return PARAMETER;
    }
    match backend {
        ActiveBackend::MetalFx { .. } => dispatch_metalfx(context, desc),
        ActiveBackend::HostDll(host) => {
            // SAFETY: the title passes a description.
            let kind = unsafe { (*desc).kind };
            if kind != DISPATCH_UPSCALE {
                once!(
                    warn,
                    kind = format_args!("{kind:#x}"),
                    "FidelityFX: only upscaling runs on the host; a dispatch was refused"
                );
                return UNKNOWN_TYPE;
            }
            // SAFETY: an upscaling, by its type.
            let mut dispatch = unsafe { desc.cast::<DispatchUpscale>().read() };
            let list = dispatch.list.cast::<Object>().cast_const();
            let mut textures = Vec::new();
            for r in dispatch
                .resources
                .iter_mut()
                .filter(|r| !r.resource.is_null())
            {
                let wanted = host_state(r.state);
                let texture = wanted.and_then(|w| {
                    tarpon_gpu::external::host_texture(list, r.resource.cast::<Object>(), w)
                        .filter(|&(_, state)| state == w)
                });
                let Some((texture, _)) = texture else {
                    once!(
                        warn,
                        state = r.state,
                        "FidelityFX: a resource has no host texture in its state; the upscaling did not run"
                    );
                    return PARAMETER;
                };
                r.resource = texture.as_raw();
                textures.push(texture);
            }
            once!(
                info,
                formats = ?textures.iter().map(|t| {
                    // SAFETY: a live texture.
                    unsafe { t.GetDesc() }.Format.0
                }).collect::<Vec<_>>(),
                "FidelityFX: first upscaling, host formats of its textures"
            );
            tarpon_gpu::external::record(list, |host_list| {
                dispatch.list = host_list.as_raw();
                // SAFETY: the PC dispatch on host objects; the context is the host's.
                unsafe { (host.dispatch)(context, &raw mut dispatch.header) }
            })
            .unwrap_or(PARAMETER)
        }
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "fidelityfx",
        dlls: &["amd_fidelityfx_loader_xbox.dll"],
        exports: vec![
            hle_export!(ffxConfigure),
            hle_export!(ffxCreateContext),
            hle_export!(ffxDestroyContext),
            hle_export!(ffxDispatch),
            hle_export!(ffxQuery),
        ],
    }
}

/// What the process's code signature allows of MetalFX's temporal scaler:
/// whether to make it, and what to say about it once. `signature` is what
/// `tarponfx`'s signature call read (`None`: not known); `spatial` is
/// `TARPON_METALFX_UNSIGNED=spatial`.
///
/// Under Wine every Windows program runs as Wine's loader. Unsigned (a
/// source build), the process has no `CS_VALID`, the Neural Engine refuses
/// the temporal scaler's model (`com.apple.appleneuralengine Code=26`, aned
/// "bundleID rejected"), and under load its command buffers take about 4 s
/// each and time out the GPU (macbox-gdk dffcb7fbfa). Signed ad hoc, the
/// first run took 4.7 ms instead of about 4,000 ms on an M5 Max. The
/// temporal scaler is still made unless the switch asks for the spatial
/// one: that is a lower quality, so only on request.
fn signature_verdict(signature: Option<&CodeSignature>, spatial: bool) -> (bool, Option<String>) {
    use tarpon_metal::interpolator::CS_VALID;
    let Some(signature) = signature.filter(|s| s.status & CS_VALID == 0) else {
        return (true, None);
    };
    let loader = if signature.executable.is_empty() {
        "Wine's loader (lib/wine/x86_64-unix/wine)".to_owned()
    } else {
        format!("Wine's loader {}", signature.executable)
    };
    // The Wine folder, where the loader is where Wine installs it.
    let folder = signature
        .executable
        .strip_suffix("/lib/wine/x86_64-unix/wine")
        .map_or_else(|| "<the Wine folder>".to_owned(), str::to_owned);
    let target = if signature.executable.is_empty() {
        "<the loader>"
    } else {
        &signature.executable
    };
    let why = format!(
        "MetalFX: this process has no valid code signature (csops status {:#x}, no CS_VALID): {loader} is not signed. \
         The Neural Engine refuses MetalFX's temporal scaler then (Code=26), and its command buffers wait about 4 s \
         and time out the GPU. Sign it ad hoc: codesign -f -s - {target} (tools/macos/sign-wine.sh {folder} signs it, \
         bin/wine and bin/wineserver), then start again",
        signature.status
    );
    if spatial {
        (
            false,
            Some(format!(
                "{why}. TARPON_METALFX_UNSIGNED=spatial: the spatial scaler instead (a lower quality, as asked)"
            )),
        )
    } else {
        (
            true,
            Some(format!(
                "{why}. The temporal scaler is made anyway; TARPON_METALFX_UNSIGNED=spatial takes the spatial one instead (a lower quality)"
            )),
        )
    }
}

/// [`signature_verdict`] for this process, decided and said once.
fn temporal_by_signature() -> bool {
    static ALLOWED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ALLOWED.get_or_init(|| {
        let client = tarpon_metal::interpolator::Client::get();
        let signature = client.as_ref().ok().and_then(|c| c.code_signature());
        let spatial = std::env::var("TARPON_METALFX_UNSIGNED").as_deref() == Ok("spatial");
        let (allowed, said) = signature_verdict(signature.as_ref(), spatial);
        match (&said, &signature) {
            (Some(said), _) => tracing::warn!("{said}"),
            (None, Some(s)) => tracing::info!(
                status = format_args!("{:#x}", s.status),
                executable = %s.executable,
                "MetalFX: the process's code signature is valid"
            ),
            (None, None) => tracing::info!(
                why = client.err().unwrap_or_else(|| "its unix library has no signature call".into()),
                "MetalFX: the process's code signature is not known (tarponfx); if the temporal scaler fails with Code=26, sign Wine's loaders (tools/macos/sign-wine.sh)"
            ),
        }
        allowed
    })
}

#[cfg(test)]
mod tests {
    /// An unsigned process (no CS_VALID) is told why the temporal scaler
    /// fails and how to sign; it gets the spatial scaler only on request.
    /// A valid or unknown signature changes nothing.
    #[test]
    fn an_unsigned_process_is_told_and_gets_spatial_only_on_request() {
        use super::signature_verdict;
        use tarpon_metal::interpolator::CodeSignature;
        let loader = "/Users/x/tarpon/target/wine-tiles/lib/wine/x86_64-unix/wine";
        let at = |status: u32, executable: &str| CodeSignature {
            status,
            executable: executable.into(),
        };
        assert_eq!(signature_verdict(None, false), (true, None));
        assert_eq!(signature_verdict(None, true), (true, None));
        assert_eq!(
            signature_verdict(Some(&at(0x2600_0001, loader)), true),
            (true, None)
        );
        let (allowed, said) = signature_verdict(Some(&at(0x2600_0000, loader)), false);
        let said = said.unwrap();
        assert!(
            allowed && said.contains("no CS_VALID") && said.contains("made anyway"),
            "{said}"
        );
        assert!(
            said.contains(&format!("Wine's loader {loader} is not signed")),
            "{said}"
        );
        assert!(
            said.contains(&format!("codesign -f -s - {loader}")),
            "{said}"
        );
        assert!(
            said.contains("tools/macos/sign-wine.sh /Users/x/tarpon/target/wine-tiles signs it"),
            "{said}"
        );
        let (allowed, said) = signature_verdict(Some(&at(0, "")), true);
        let said = said.unwrap();
        assert!(
            !allowed
                && said.contains("TARPON_METALFX_UNSIGNED=spatial: the spatial scaler instead"),
            "{said}"
        );
        assert!(
            said.contains("codesign -f -s - <the loader>")
                && said.contains("sign-wine.sh <the Wine folder>"),
            "{said}"
        );
    }

    use super::*;

    fn header(kind: u64, next: *mut Header) -> Header {
        Header { kind, next }
    }

    /// The title's chain: upscaler, console backend, version.
    #[test]
    fn the_console_backend_becomes_the_hosts() {
        let mut version = header(0x1_000b, null_mut());
        let mut console = Backend {
            header: header(CONSOLE_BACKEND, &raw mut version),
            device: 0x1234 as *mut c_void,
        };
        let mut upscale = CreateUpscale {
            header: header(CREATE_UPSCALE, &raw mut console.header),
            flags: 0x29,
            max_render: [1280, 720],
            max_output: [1920, 1080],
            message: 0,
        };
        let mut backend = Backend {
            header: header(0, null_mut()),
            device: 0x5678 as *mut c_void,
        };
        link(&mut upscale, &mut backend);
        assert_eq!(upscale.header.next, &raw mut backend.header);
        assert_eq!(backend.header.kind, HOST_BACKEND);
        assert_eq!(backend.header.next, &raw mut version);
        assert_eq!(backend.device, 0x5678 as *mut c_void);
        // Without a console backend right after it, ours goes in front.
        let mut upscale = CreateUpscale {
            header: header(CREATE_UPSCALE, &raw mut version),
            ..upscale
        };
        link(&mut upscale, &mut backend);
        assert_eq!(backend.header.next, &raw mut version);
    }

    /// Without the PC build the title's own DLL serves its imports.
    #[test]
    fn without_the_dll_the_titles_own_runs() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load(dir.path()).err().unwrap().contains(DLL));
        assert!(!serving());
        let symbol = tarpon_pe::ImportSymbol::Name {
            hint: 0,
            name: "ffxCreateContext".into(),
        };
        let resolver = crate::HleResolver::new(crate::HostPolicy::none());
        assert_eq!(
            resolver.classify("amd_fidelityfx_loader_xbox.dll", &symbol),
            None
        );
    }

    #[test]
    fn resource_states_read_as_the_pc_backend_reads_them() {
        assert_eq!(host_state(0xc), Some(0xc0));
        assert_eq!(host_state(0x2), Some(0x8));
        assert_eq!(host_state(0x200), Some(0x10));
        assert_eq!(host_state(0x14), None);
    }

    #[test]
    fn metalfx_halton_jitter_and_phase_count() {
        assert_eq!(jitter_phase_count(1280, 1280), 8);
        assert_eq!(jitter_phase_count(1280, 1920), 18);
        assert_eq!(jitter_phase_count(854, 1280), 18);
        assert_eq!(jitter_phase_count(640, 1280), 32);
        for i in 0..32 {
            let (x, y) = jitter_offset(i, 18);
            assert!(x.abs() <= 0.5 && y.abs() <= 0.5, "i={i}: {x}, {y}");
        }
    }
}
