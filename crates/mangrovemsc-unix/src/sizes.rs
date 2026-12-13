//! What a resource takes in a Metal heap (`heapBufferSizeAndAlignWithLength:
//! options:`, `heapTextureSizeAndAlignWithDescriptor:`), for D3D12's
//! `GetResourceAllocationInfo`. winemetal has neither.

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};

/// A query, as both sides lay it out (`mangrove_metal::SizeParams`).
#[repr(C)]
pub struct SizeParams {
    /// In: `id<MTLDevice>`.
    pub device: u64,
    /// In: 0 for a buffer of `length` bytes, 1 for a texture.
    pub kind: u32,
    /// In: a texture's `MTLTextureType`, `MTLPixelFormat`, size, levels,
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
    /// In: `MTLResourceOptions` (storage mode and the rest).
    pub options: u64,
    /// In: a buffer's bytes.
    pub length: u64,
    /// Out: bytes and alignment in a heap.
    pub size: u64,
    pub align: u64,
    /// Out: why it failed, NUL-terminated.
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<SizeParams>() == 336);

/// `MTLSizeAndAlign`.
#[repr(C)]
struct SizeAndAlign {
    size: u64,
    align: u64,
}

/// Fills `p.size` and `p.align`.
///
/// # Safety
/// `p.device` is a live `id<MTLDevice>`.
pub unsafe fn size_and_align(p: &mut SizeParams) -> Result<(), String> {
    // SAFETY: Objective-C messages with their methods' signatures (the
    // 16-byte struct comes back in registers, so through objc_msgSend); the
    // descriptor is released here, the pool takes the rest.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let device = p.device as Id;
        let got = if p.kind == 0 {
            send!(
                device,
                c"heapBufferSizeAndAlignWithLength:options:",
                p.length.max(1) => u64,
                p.options => u64;
                -> SizeAndAlign
            )
        } else {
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
            let got =
                send!(device, c"heapTextureSizeAndAlignWithDescriptor:", d => Id; -> SizeAndAlign);
            send!(d, c"release"; -> ());
            got
        };
        objc_autoreleasePoolPop(pool);
        if got.size == 0 {
            return Err("Metal gives this resource no size".into());
        }
        p.size = got.size;
        p.align = got.align;
        Ok(())
    }
}
