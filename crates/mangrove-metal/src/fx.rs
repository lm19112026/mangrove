//! MetalFX's scalers through `winemetal` (DXMT v0.80's `winemetal.h`):
//! `MTLFXTemporalScaler` and `MTLFXSpatialScaler`, made for fixed formats
//! and sizes and encoded into a command buffer that has no encoder open.
//!
//! What v0.80 sets on a temporal scaler, per encode: colour, depth, motion,
//! exposure and output textures, a fence, the input content size, reset,
//! reversed depth, the motion vector scale, the jitter offset and the
//! pre-exposure. Not there: the reactive mask, jittered motion vectors
//! (macOS 27), and content or output offsets. A spatial scaler gets its two
//! textures and a fence only, so its input is the whole colour texture
//! (the descriptor's input size) and its colour processing is MetalFX's
//! default (perceptual).
//!
//! MetalFX's own requirements, read on an M5 Max (macOS 27.2): inputs need
//! `SHADER_READ`; a temporal scaler's output `SHADER_READ | SHADER_WRITE |
//! RENDER_TARGET`, a spatial one's `SHADER_READ | RENDER_TARGET`; outputs
//! are private. Temporal input content scales of 1 to 3 are supported.

use crate::Handle;

/// `WMTFXTemporalScalerInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TemporalScalerInfo {
    pub color_format: u32,
    pub output_format: u32,
    pub depth_format: u32,
    pub motion_format: u32,
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub input_content_min_scale: f32,
    pub input_content_max_scale: f32,
    pub auto_exposure: bool,
    pub input_content_properties_enabled: bool,
    pub requires_synchronous_initialization: bool,
}

/// `WMTFXSpatialScalerInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpatialScalerInfo {
    pub color_format: u32,
    pub output_format: u32,
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
}

/// `WMTFXTemporalScalerProps`: what one temporal encode is told.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TemporalScalerProps {
    pub input_content_width: u32,
    pub input_content_height: u32,
    pub reset: bool,
    pub depth_reversed: bool,
    pub motion_vector_scale_x: f32,
    pub motion_vector_scale_y: f32,
    pub jitter_offset_x: f32,
    pub jitter_offset_y: f32,
    pub pre_exposure: f32,
}

const _: () = {
    assert!(size_of::<TemporalScalerInfo>() == 44);
    assert!(size_of::<SpatialScalerInfo>() == 24);
    assert!(size_of::<TemporalScalerProps>() == 32);
    assert!(std::mem::offset_of!(TemporalScalerProps, motion_vector_scale_x) == 12);
};

/// `winemetal`'s MetalFX exports, loaded apart from [`crate::Winemetal`] so
/// that a `winemetal` without them leaves the rest of the Metal host alone.
#[allow(non_snake_case)]
pub struct MetalFx {
    pub MTLDevice_supportsFXTemporalScaler: unsafe extern "C" fn(Handle) -> bool,
    pub MTLDevice_supportsFXSpatialScaler: unsafe extern "C" fn(Handle) -> bool,
    pub MTLDevice_newTemporalScaler:
        unsafe extern "C" fn(Handle, *const TemporalScalerInfo) -> Handle,
    pub MTLDevice_newSpatialScaler:
        unsafe extern "C" fn(Handle, *const SpatialScalerInfo) -> Handle,
    /// (command buffer, scaler, colour, output, depth, motion, exposure,
    /// fence, props).
    pub MTLCommandBuffer_encodeTemporalScale: unsafe extern "C" fn(
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        Handle,
        *const TemporalScalerProps,
    ),
    /// (command buffer, scaler, colour, output, fence).
    pub MTLCommandBuffer_encodeSpatialScale:
        unsafe extern "C" fn(Handle, Handle, Handle, Handle, Handle),
}

#[cfg(windows)]
impl MetalFx {
    /// The exports, or `None` where `winemetal.dll` or one of them is
    /// missing.
    pub fn get() -> Option<&'static MetalFx> {
        static LOADED: std::sync::OnceLock<Option<MetalFx>> = std::sync::OnceLock::new();
        LOADED.get_or_init(Self::load).as_ref()
    }

    #[allow(clippy::missing_transmute_annotations)]
    fn load() -> Option<MetalFx> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
        // Loaded already where `Winemetal::get` ran; this only counts it.
        crate::Winemetal::get()?;
        // SAFETY: a NUL-terminated name; the DLL is loaded already.
        let module = unsafe { LoadLibraryA(c"winemetal.dll".as_ptr().cast()) };
        if module.is_null() {
            return None;
        }
        macro_rules! export {
            ($name:ident) => {{
                let name = concat!(stringify!($name), "\0").as_ptr();
                // SAFETY: a loaded module and a NUL-terminated name.
                let f = unsafe { GetProcAddress(module, name) }?;
                // SAFETY: the export of that name has the C signature of
                // winemetal.h (v0.80) that the field declares.
                unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, _>(f) }
            }};
        }
        Some(MetalFx {
            MTLDevice_supportsFXTemporalScaler: export!(MTLDevice_supportsFXTemporalScaler),
            MTLDevice_supportsFXSpatialScaler: export!(MTLDevice_supportsFXSpatialScaler),
            MTLDevice_newTemporalScaler: export!(MTLDevice_newTemporalScaler),
            MTLDevice_newSpatialScaler: export!(MTLDevice_newSpatialScaler),
            MTLCommandBuffer_encodeTemporalScale: export!(MTLCommandBuffer_encodeTemporalScale),
            MTLCommandBuffer_encodeSpatialScale: export!(MTLCommandBuffer_encodeSpatialScale),
        })
    }
}
