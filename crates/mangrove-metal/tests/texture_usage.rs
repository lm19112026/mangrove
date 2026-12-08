//! What a texture's `WMTTextureUsage` decides: `MANGROVE_TEXTURE_USAGE_TIGHT`
//! (mangrove-d3d12) makes the textures no view is made on carry less usage,
//! as Metal's lossless compression stays off with `MTLTextureUsageShaderWrite`,
//! `MTLTextureUsagePixelFormatView` and shared storage, and the conversion
//! reads the usage of every texture. The fact this test is: a texture made
//! without `PIXEL_FORMAT_VIEW` still takes a view of another format (what a
//! sRGB view of a typeless target is) and a view of part of itself (one slice
//! of an array), as a view is not the base's usage's doing. Skipped where
//! winemetal is not installed. Run with the Metal route's Wine:
//! `tools/macos/test-wine.sh -p mangrove-metal --test texture_usage -- --nocapture`.

#![cfg(windows)]

use mangrove_metal::{
    IDENTITY, STORAGE_PRIVATE, TextureInfo, Winemetal, framegen::format, texture_type,
    texture_usage,
};

#[test]
fn views_of_a_texture_without_the_format_view_usage() {
    let Some(wm) = Winemetal::get() else {
        eprintln!("winemetal.dll is not installed: skipped");
        return;
    };
    let device = wm.default_device().expect("a Metal device");
    // A 2x2 array of two 8x8 RGBA8 textures, of no usage but SHADER_READ: no
    // pixel-format view, no shader write, no render target.
    let mut info = TextureInfo {
        pixel_format: format::RGBA8_UNORM,
        width: 8,
        height: 8,
        depth: 1,
        array_length: 2,
        bits: TextureInfo::bits(texture_type::D2_ARRAY, 1, 1, texture_usage::SHADER_READ),
        options: STORAGE_PRIVATE,
        ..Default::default()
    };
    // SAFETY: a winemetal call; `info` outlives it.
    let base = unsafe { (wm.MTLDevice_newTexture)(device, &mut info) };
    assert_ne!(base, 0, "a texture of SHADER_READ alone");
    // A view of another format: what an sRGB view of a typeless texture is.
    let mut id = 0;
    // SAFETY: a winemetal call on our texture; `id` outlives it.
    let other = unsafe {
        (wm.MTLTexture_newTextureView)(
            base,
            format::RGBA8_UNORM_SRGB,
            texture_type::D2_ARRAY,
            0,
            1,
            0,
            2,
            IDENTITY,
            &mut id,
        )
    };
    assert_ne!(
        other,
        0,
        "a view of another format on a texture without PixelFormatView"
    );
    // A view of part of itself: one slice of the array.
    let mut id2 = 0;
    // SAFETY: by the caller.
    let part = unsafe {
        (wm.MTLTexture_newTextureView)(
            base,
            format::RGBA8_UNORM,
            texture_type::D2,
            0,
            1,
            1,
            1,
            IDENTITY,
            &mut id2,
        )
    };
    assert_ne!(
        part,
        0,
        "a view of one slice on a texture without PixelFormatView"
    );
    // SAFETY: three winemetal releases.
    unsafe {
        (wm.NSObject_release)(base);
        (wm.NSObject_release)(other);
        (wm.NSObject_release)(part);
    }
}