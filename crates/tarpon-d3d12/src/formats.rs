//! DXGI formats as Metal pixel formats (`MTLPixelFormat`, which
//! `WMTPixelFormat` mirrors), with their block sizes.

use windows::Win32::Graphics::Dxgi::Common::*;

/// A format on Metal: its pixel format, bytes per block, and the block's
/// width and height in texels (1 for uncompressed formats).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Format {
    pub metal: u32,
    pub bytes: u32,
    pub block: u32,
}

const fn f(metal: u32, bytes: u32) -> Option<Format> {
    Some(Format {
        metal,
        bytes,
        block: 1,
    })
}

const fn bc(metal: u32, bytes: u32) -> Option<Format> {
    Some(Format {
        metal,
        bytes,
        block: 4,
    })
}

/// `format` on Metal, or `None` where Metal has nothing for it. Typeless
/// formats take a typed format of their layout (views give theirs).
pub fn of(format: DXGI_FORMAT) -> Option<Format> {
    match format {
        DXGI_FORMAT_R32G32B32A32_TYPELESS | DXGI_FORMAT_R32G32B32A32_FLOAT => f(125, 16),
        DXGI_FORMAT_R32G32B32A32_UINT => f(123, 16),
        DXGI_FORMAT_R32G32B32A32_SINT => f(124, 16),
        DXGI_FORMAT_R16G16B16A16_TYPELESS | DXGI_FORMAT_R16G16B16A16_FLOAT => f(115, 8),
        DXGI_FORMAT_R16G16B16A16_UNORM => f(110, 8),
        DXGI_FORMAT_R16G16B16A16_UINT => f(113, 8),
        DXGI_FORMAT_R16G16B16A16_SNORM => f(112, 8),
        DXGI_FORMAT_R16G16B16A16_SINT => f(114, 8),
        DXGI_FORMAT_R32G32_TYPELESS | DXGI_FORMAT_R32G32_FLOAT => f(105, 8),
        DXGI_FORMAT_R32G32_UINT => f(103, 8),
        DXGI_FORMAT_R32G32_SINT => f(104, 8),
        DXGI_FORMAT_R10G10B10A2_TYPELESS | DXGI_FORMAT_R10G10B10A2_UNORM => f(90, 4),
        DXGI_FORMAT_R10G10B10A2_UINT => f(91, 4),
        DXGI_FORMAT_R11G11B10_FLOAT => f(92, 4),
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM => f(70, 4),
        DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => f(71, 4),
        DXGI_FORMAT_R8G8B8A8_UINT => f(73, 4),
        DXGI_FORMAT_R8G8B8A8_SNORM => f(72, 4),
        DXGI_FORMAT_R8G8B8A8_SINT => f(74, 4),
        DXGI_FORMAT_R16G16_TYPELESS | DXGI_FORMAT_R16G16_FLOAT => f(65, 4),
        DXGI_FORMAT_R16G16_UNORM => f(60, 4),
        DXGI_FORMAT_R16G16_UINT => f(63, 4),
        DXGI_FORMAT_R16G16_SNORM => f(62, 4),
        DXGI_FORMAT_R16G16_SINT => f(64, 4),
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => f(55, 4),
        DXGI_FORMAT_R32_UINT => f(53, 4),
        DXGI_FORMAT_R32_SINT => f(54, 4),
        DXGI_FORMAT_R8G8_TYPELESS | DXGI_FORMAT_R8G8_UNORM => f(30, 2),
        DXGI_FORMAT_R8G8_UINT => f(33, 2),
        DXGI_FORMAT_R8G8_SNORM => f(32, 2),
        DXGI_FORMAT_R8G8_SINT => f(34, 2),
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_FLOAT => f(25, 2),
        DXGI_FORMAT_R16_UNORM => f(20, 2),
        DXGI_FORMAT_R16_UINT => f(23, 2),
        DXGI_FORMAT_R16_SNORM => f(22, 2),
        DXGI_FORMAT_R16_SINT => f(24, 2),
        DXGI_FORMAT_R8_TYPELESS | DXGI_FORMAT_R8_UNORM => f(10, 1),
        DXGI_FORMAT_R8_UINT => f(13, 1),
        DXGI_FORMAT_R8_SNORM => f(12, 1),
        DXGI_FORMAT_R8_SINT => f(14, 1),
        DXGI_FORMAT_A8_UNORM => f(1, 1),
        DXGI_FORMAT_B8G8R8A8_TYPELESS
        | DXGI_FORMAT_B8G8R8A8_UNORM
        | DXGI_FORMAT_B8G8R8X8_TYPELESS
        | DXGI_FORMAT_B8G8R8X8_UNORM => f(80, 4),
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB | DXGI_FORMAT_B8G8R8X8_UNORM_SRGB => f(81, 4),
        DXGI_FORMAT_R9G9B9E5_SHAREDEXP => f(93, 4),
        DXGI_FORMAT_B5G6R5_UNORM => f(40, 2),
        DXGI_FORMAT_B5G5R5A1_UNORM => f(43, 2), // BGR5A1Unorm, alpha in bit 15
        DXGI_FORMAT_B4G4R4A4_UNORM => f(42, 2),
        DXGI_FORMAT_D32_FLOAT => f(252, 4),
        DXGI_FORMAT_D16_UNORM => {
            let (metal, bytes) = tarpon_metal::depth16_format(depth16_as_32());
            f(metal, bytes)
        }
        // Apple GPUs have no 24-bit depth: 32-bit depth with stencil.
        DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_R24G8_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32G8X24_TYPELESS => f(260, 8),
        DXGI_FORMAT_BC1_TYPELESS | DXGI_FORMAT_BC1_UNORM => bc(130, 8),
        DXGI_FORMAT_BC1_UNORM_SRGB => bc(131, 8),
        DXGI_FORMAT_BC2_TYPELESS | DXGI_FORMAT_BC2_UNORM => bc(132, 16),
        DXGI_FORMAT_BC2_UNORM_SRGB => bc(133, 16),
        DXGI_FORMAT_BC3_TYPELESS | DXGI_FORMAT_BC3_UNORM => bc(134, 16),
        DXGI_FORMAT_BC3_UNORM_SRGB => bc(135, 16),
        DXGI_FORMAT_BC4_TYPELESS | DXGI_FORMAT_BC4_UNORM => bc(140, 8),
        DXGI_FORMAT_BC4_SNORM => bc(141, 8),
        DXGI_FORMAT_BC5_TYPELESS | DXGI_FORMAT_BC5_UNORM => bc(142, 16),
        DXGI_FORMAT_BC5_SNORM => bc(143, 16),
        DXGI_FORMAT_BC6H_TYPELESS | DXGI_FORMAT_BC6H_UF16 => bc(151, 16),
        DXGI_FORMAT_BC6H_SF16 => bc(150, 16),
        DXGI_FORMAT_BC7_TYPELESS | DXGI_FORMAT_BC7_UNORM => bc(152, 16),
        DXGI_FORMAT_BC7_UNORM_SRGB => bc(153, 16),
        _ => None,
    }
}

/// `TARPON_DEPTH16_AS_32=1` (off by default): 16-bit depth textures are
/// made as 32-bit float depth ([`tarpon_metal::depth16_format`]). Values
/// are exact (a 16-bit unorm is representable); the memory doubles.
pub fn depth16_as_32() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_DEPTH16_AS_32").is_ok_and(|v| v == "1");
        if on {
            let line = "tarpon-d3d12: 16-bit depth textures made as 32-bit float (TARPON_DEPTH16_AS_32=1)";
            eprintln!("{line}");
            tracing::info!("{line}");
        }
        on
    })
}

/// `MTLPixelFormatDepth32Float_Stencil8`.
pub const DEPTH32_STENCIL8: u32 = 260;

/// `MTLPixelFormatX32_Stencil8`: the stencil of a `DEPTH32_STENCIL8`
/// texture, as a view of it.
pub const X32_STENCIL8: u32 = 261;

/// The Metal depth format of a depth-stencil format (or of the typeless
/// or color format of a depth resource), or `None`.
pub fn depth(format: DXGI_FORMAT) -> Option<u32> {
    match format {
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => Some(252),
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM => {
            Some(tarpon_metal::depth16_format(depth16_as_32()).0)
        }
        DXGI_FORMAT_D24_UNORM_S8_UINT
        | DXGI_FORMAT_R24G8_TYPELESS
        | DXGI_FORMAT_R24_UNORM_X8_TYPELESS
        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        | DXGI_FORMAT_R32G8X24_TYPELESS
        | DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS => Some(DEPTH32_STENCIL8),
        _ => None,
    }
}

/// The format of a texture resource: `desc`'s, as a depth format where
/// the resource is a depth-stencil one.
pub fn of_resource(
    desc: &windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC,
) -> Option<Format> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    let mut f = of(desc.Format)?;
    if desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
        && let Some(d) = depth(desc.Format)
    {
        f.metal = d;
    }
    Some(f)
}

/// Whether `metal` is a depth format.
pub fn is_depth(metal: u32) -> bool {
    matches!(metal, 250 | 252 | DEPTH32_STENCIL8)
}
