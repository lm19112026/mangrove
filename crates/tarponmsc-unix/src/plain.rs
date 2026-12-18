//! Textures made without GPU-optimized contents
//! (`allowGPUOptimizedContents = NO`), which winemetal's
//! `MTLDevice_newTexture` cannot ask for: tarpon-d3d12 makes the title's
//! depth-stencil textures this way under `TARPON_DEPTH_PLAIN=1`.
//!
//! Why: on the M5 Max a depth texture's optimized layout makes scattered
//! reads of it slow, whatever its usage or storage mode. The title's
//! 634a9e3a reads the scene depth (`Depth32Float_Stencil8`) 22 times a pixel
//! at spiral offsets: 2.64 ms a dispatch with the depth as made today,
//! 1.55 ms without optimized contents, the same outputs bit for bit (replay
//! of its capture, GPUMEM 13 Dec 2026). Only the memory layout changes, so
//! every value read, written, tested or copied is the same.

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};

/// One texture, as both sides lay it out (`tarpon_metal::PlainTextureParams`).
#[repr(C)]
pub struct PlainTextureParams {
    /// In: `id<MTLDevice>`.
    pub device: u64,
    /// In: the texture's `MTLTextureType`, `MTLPixelFormat`, size, levels,
    /// samples and `MTLTextureUsage`.
    pub texture_type: u32,
    pub pixel_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_length: u32,
    pub mips: u32,
    pub samples: u32,
    pub usage: u32,
    /// In: 1 for `allowGPUOptimizedContents = NO`, 0 for Metal's default.
    pub plain: u32,
    /// In: `MTLResourceOptions` (storage mode, hazard tracking).
    pub options: u64,
    /// Out: the new `id<MTLTexture>`, owned by the caller (+1).
    pub texture: u64,
    /// Out: its `gpuResourceID`.
    pub gpu_resource_id: u64,
    /// Out: why it failed, NUL-terminated.
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<PlainTextureParams>() == 328);

/// Makes the texture `p` describes into `p.texture` and `p.gpu_resource_id`.
///
/// # Safety
/// `p.device` is a live `id<MTLDevice>`.
pub unsafe fn create(p: &mut PlainTextureParams) -> Result<(), String> {
    // SAFETY: Objective-C messages with their methods' signatures
    // (`gpuResourceID` returns a struct of one 64-bit word, in a register);
    // the descriptor is released here, the pool takes the rest, and the
    // texture of `newTextureWithDescriptor:` is the caller's.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let device = p.device as Id;
        let class = objc_getClass(c"MTLTextureDescriptor".as_ptr());
        let d = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
        send!(d, c"setTextureType:", u64::from(p.texture_type) => u64; -> ());
        send!(d, c"setPixelFormat:", u64::from(p.pixel_format) => u64; -> ());
        send!(d, c"setWidth:", u64::from(p.width.max(1)) => u64; -> ());
        send!(d, c"setHeight:", u64::from(p.height.max(1)) => u64; -> ());
        send!(d, c"setDepth:", u64::from(p.depth.max(1)) => u64; -> ());
        send!(d, c"setArrayLength:", u64::from(p.array_length.max(1)) => u64; -> ());
        send!(d, c"setMipmapLevelCount:", u64::from(p.mips.max(1)) => u64; -> ());
        send!(d, c"setSampleCount:", u64::from(p.samples.max(1)) => u64; -> ());
        send!(d, c"setUsage:", u64::from(p.usage) => u64; -> ());
        send!(d, c"setResourceOptions:", p.options => u64; -> ());
        send!(d, c"setAllowGPUOptimizedContents:", p.plain == 0 => bool; -> ());
        let t = send!(device, c"newTextureWithDescriptor:", d => Id; -> Id);
        send!(d, c"release"; -> ());
        let id = if t.is_null() {
            0
        } else {
            send!(t, c"gpuResourceID"; -> u64)
        };
        objc_autoreleasePoolPop(pool);
        if t.is_null() {
            return Err("Metal made no texture of this description".into());
        }
        p.texture = t as u64;
        p.gpu_resource_id = id;
        Ok(())
    }
}
