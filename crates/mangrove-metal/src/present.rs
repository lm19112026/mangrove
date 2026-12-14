//! Presenting through `winemetal` (v0.80): a `CAMetalLayer` in a Wine
//! window (`CreateMetalViewFromHWND`), its drawables, colour spaces, and the
//! device queries a DXGI adapter answers with. Loaded apart from
//! [`Winemetal`](crate::Winemetal), so compute and memory never depend on
//! these exports.

use std::ffi::c_char;

use crate::{CmdBase, Handle, Size};

/// `WMTLayerProps`: what `MetalLayer_setProps` sets on the layer (on the
/// main thread) and `MetalLayer_getProps` reads.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct LayerProps {
    pub device: Handle,
    pub contents_scale: f64,
    pub drawable_width: f64,
    pub drawable_height: f64,
    pub opaque: bool,
    pub display_sync_enabled: bool,
    pub framebuffer_only: bool,
    pub pixel_format: u32,
}

/// `WMTColorSpace`.
pub mod color_space {
    pub const SRGB: u64 = 0b000;
    pub const SRGB_LINEAR: u64 = 0b001;
    pub const BT2020: u64 = 0b010;
    /// HDR10: BT.2020 primaries, PQ (`itur_2100_PQ`), extended range on.
    pub const HDR_PQ: u64 = 0b100;
    /// scRGB: extended linear sRGB, extended range on.
    pub const HDR_SCRGB: u64 = 0b101;
}

/// `WMTDisplayDescription`: a display's colorimetry (CIE xy, from its
/// ColorSync profile; note the order red, blue, green) and its EDR range as
/// `NSScreen` gives it (`maximum_potential_edr` above 1 for an HDR display).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DisplayDescription {
    pub red: [f32; 2],
    pub blue: [f32; 2],
    pub green: [f32; 2],
    pub white: [f32; 2],
    pub maximum_edr: f32,
    pub maximum_potential_edr: f32,
    pub maximum_reference_edr: f32,
}

/// `WMTPixelFormat`s a `CAMetalLayer` takes that presentation uses.
pub mod layer_format {
    pub const BGRA8_UNORM: u32 = 80;
    pub const BGRA8_UNORM_SRGB: u32 = 81;
    pub const RGB10A2_UNORM: u32 = 90;
    pub const RGBA16_FLOAT: u32 = 115;
}

/// `WMTComputeCommandSetTexture`.
pub const COMPUTE_SET_TEXTURE: u16 = 8;
/// `WMTComputeCommandDispatchThreads`.
pub const COMPUTE_DISPATCH_THREADS: u16 = 9;

/// `wmtcmd_compute_settexture`.
#[repr(C)]
#[derive(Debug)]
pub struct CmdSetTexture {
    pub base: CmdBase,
    pub texture: Handle,
    pub index: u8,
}

/// `wmtcmd_compute_dispatch` with `WMTComputeCommandDispatchThreads`:
/// `size` counts threads, not groups.
#[repr(C)]
#[derive(Debug)]
pub struct CmdDispatchThreads {
    pub base: CmdBase,
    pub size: Size,
}

const _: () = {
    assert!(size_of::<LayerProps>() == 40);
    assert!(size_of::<DisplayDescription>() == 44);
    assert!(size_of::<CmdSetTexture>() == 32);
    assert!(size_of::<CmdDispatchThreads>() == 40);
};

/// `WMTUTF8StringEncoding`.
#[cfg(windows)]
const UTF8: u64 = 4;

/// The `winemetal` exports presentation uses, loaded once.
#[allow(non_snake_case)]
pub struct Present {
    pub CreateMetalViewFromHWND: unsafe extern "C" fn(isize, Handle, *mut Handle) -> Handle,
    pub ReleaseMetalView: unsafe extern "C" fn(Handle),
    pub MetalLayer_getProps: unsafe extern "C" fn(Handle, *mut LayerProps),
    pub MetalLayer_setProps: unsafe extern "C" fn(Handle, *const LayerProps),
    pub MetalLayer_nextDrawable: unsafe extern "C" fn(Handle) -> Handle,
    pub MetalLayer_setColorSpace: unsafe extern "C" fn(Handle, u64) -> bool,
    pub CGColorSpace_checkColorSpaceSupported: unsafe extern "C" fn(u64) -> bool,
    pub WMTGetPrimaryDisplayId: unsafe extern "C" fn() -> u32,
    pub WMTGetDisplayDescription: unsafe extern "C" fn(u32, *mut DisplayDescription),
    pub MetalDrawable_texture: unsafe extern "C" fn(Handle) -> Handle,
    pub MTLCommandBuffer_presentDrawable: unsafe extern "C" fn(Handle, Handle),
    pub MTLCommandBuffer_presentDrawableAfterMinimumDuration:
        unsafe extern "C" fn(Handle, Handle, f64),
    pub MTLTexture_width: unsafe extern "C" fn(Handle) -> u64,
    pub MTLTexture_height: unsafe extern "C" fn(Handle) -> u64,
    pub MTLTexture_pixelFormat: unsafe extern "C" fn(Handle) -> u32,
    pub MTLDevice_name: unsafe extern "C" fn(Handle) -> Handle,
    pub NSString_getCString: unsafe extern "C" fn(Handle, *mut c_char, u64, u64) -> u32,
    pub MTLDevice_registryID: unsafe extern "C" fn(Handle) -> u64,
    pub MTLDevice_recommendedMaxWorkingSetSize: unsafe extern "C" fn(Handle) -> u64,
    pub MTLDevice_currentAllocatedSize: unsafe extern "C" fn(Handle) -> u64,
}

#[cfg(windows)]
impl Present {
    /// The exports, or `None` where `winemetal.dll` is missing or older.
    pub fn get() -> Option<&'static Present> {
        static LOADED: std::sync::OnceLock<Option<Present>> = std::sync::OnceLock::new();
        LOADED.get_or_init(Self::load).as_ref()
    }

    #[allow(clippy::missing_transmute_annotations)]
    fn load() -> Option<Present> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
        // SAFETY: a NUL-terminated name (see `Winemetal::load`).
        let module = unsafe { LoadLibraryA(c"winemetal.dll".as_ptr().cast()) };
        if module.is_null() {
            return None;
        }
        macro_rules! export {
            ($name:ident) => {{
                let name = concat!(stringify!($name), "\0").as_ptr();
                // SAFETY: a module we loaded and a NUL-terminated name.
                let f = unsafe { GetProcAddress(module, name) }?;
                // SAFETY: the export of that name has the C signature of
                // winemetal.h (v0.80) that the field declares.
                unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, _>(f) }
            }};
        }
        Some(Present {
            CreateMetalViewFromHWND: export!(CreateMetalViewFromHWND),
            ReleaseMetalView: export!(ReleaseMetalView),
            MetalLayer_getProps: export!(MetalLayer_getProps),
            MetalLayer_setProps: export!(MetalLayer_setProps),
            MetalLayer_nextDrawable: export!(MetalLayer_nextDrawable),
            MetalLayer_setColorSpace: export!(MetalLayer_setColorSpace),
            CGColorSpace_checkColorSpaceSupported: export!(CGColorSpace_checkColorSpaceSupported),
            WMTGetPrimaryDisplayId: export!(WMTGetPrimaryDisplayId),
            WMTGetDisplayDescription: export!(WMTGetDisplayDescription),
            MetalDrawable_texture: export!(MetalDrawable_texture),
            MTLCommandBuffer_presentDrawable: export!(MTLCommandBuffer_presentDrawable),
            MTLCommandBuffer_presentDrawableAfterMinimumDuration: export!(
                MTLCommandBuffer_presentDrawableAfterMinimumDuration
            ),
            MTLTexture_width: export!(MTLTexture_width),
            MTLTexture_height: export!(MTLTexture_height),
            MTLTexture_pixelFormat: export!(MTLTexture_pixelFormat),
            MTLDevice_name: export!(MTLDevice_name),
            NSString_getCString: export!(NSString_getCString),
            MTLDevice_registryID: export!(MTLDevice_registryID),
            MTLDevice_recommendedMaxWorkingSetSize: export!(MTLDevice_recommendedMaxWorkingSetSize),
            MTLDevice_currentAllocatedSize: export!(MTLDevice_currentAllocatedSize),
        })
    }

    /// The primary display's colorimetry and EDR range.
    pub fn primary_display(&self) -> DisplayDescription {
        let mut desc = DisplayDescription::default();
        // SAFETY: winemetal calls; `desc` outlives them and has the layout
        // of `WMTDisplayDescription` (v0.80).
        unsafe {
            let id = (self.WMTGetPrimaryDisplayId)();
            (self.WMTGetDisplayDescription)(id, &mut desc);
        }
        desc
    }

    /// The device's name ("Apple M5 Max"), empty if it cannot be read.
    pub fn device_name(&self, wm: &crate::Winemetal, device: Handle) -> String {
        let mut buffer = [0u8; 128];
        // SAFETY: winemetal calls; the name comes back autoreleased, so a
        // pool of ours holds it until it is copied out.
        unsafe {
            let pool = (wm.NSAutoreleasePool_alloc_init)();
            let name = (self.MTLDevice_name)(device);
            if name != 0 {
                (self.NSString_getCString)(
                    name,
                    buffer.as_mut_ptr().cast(),
                    buffer.len() as u64,
                    UTF8,
                );
            }
            (wm.NSObject_release)(pool);
        }
        let end = buffer.iter().position(|&b| b == 0).unwrap_or(buffer.len());
        String::from_utf8_lossy(&buffer[..end]).into_owned()
    }
}
