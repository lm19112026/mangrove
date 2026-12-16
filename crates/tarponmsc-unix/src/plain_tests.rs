//! `plain`: textures made with and without GPU-optimized contents. Makes
//! textures only (no command buffer, no dispatch); skipped without a Metal
//! device.

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush};
use crate::plain::*;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

fn params(device: Id, format: u32, plain: u32) -> PlainTextureParams {
    PlainTextureParams {
        device: device as u64,
        texture_type: 2,
        pixel_format: format,
        width: 640,
        height: 360,
        depth: 1,
        array_length: 1,
        mips: 1,
        samples: 1,
        // ShaderRead | RenderTarget | PixelFormatView, as tarpon-d3d12
        // makes a depth-stencil texture.
        usage: 1 | 4 | 16,
        plain,
        // private storage, untracked
        options: 32 | 256,
        texture: 0,
        gpu_resource_id: 0,
        error: [0; 256],
    }
}

#[test]
fn depth_textures_are_made_with_and_without_optimized_contents_as_asked() {
    // SAFETY: Metal calls with their methods' signatures; the textures are
    // released before the pool goes.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() {
            eprintln!("skipped: no Metal device");
            objc_autoreleasePoolPop(pool);
            return;
        }
        // Depth32Float_Stencil8, Depth32Float, Depth16Unorm.
        for format in [260u32, 252, 250] {
            for plain in [0u32, 1] {
                let mut p = params(device, format, plain);
                create(&mut p).unwrap_or_else(|why| panic!("format {format} plain {plain}: {why}"));
                let t = p.texture as Id;
                assert!(!t.is_null());
                assert_ne!(p.gpu_resource_id, 0);
                assert_eq!(send!(t, c"gpuResourceID"; -> u64), p.gpu_resource_id);
                assert_eq!(send!(t, c"pixelFormat"; -> u64), u64::from(format));
                assert_eq!(
                    (send!(t, c"width"; -> u64), send!(t, c"height"; -> u64)),
                    (640, 360)
                );
                assert_eq!(send!(t, c"usage"; -> u64), 1 | 4 | 16);
                assert_eq!(send!(t, c"storageMode"; -> u64), 2, "private");
                let optimized = send!(t, c"allowGPUOptimizedContents"; -> bool);
                assert_eq!(optimized, plain == 0, "format {format} plain {plain}");
                send!(t, c"release"; -> ());
            }
        }
        send!(device, c"release"; -> ());
        objc_autoreleasePoolPop(pool);
    }
}
