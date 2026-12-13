//! `CheckFeatureSupport`: what an Apple Silicon GPU offers through the
//! converter, in D3D12's terms. Features not answered here are refused, which
//! D3D12 callers read as not supported.

use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;

/// Fills the caller's `data` (`size` bytes) for `feature`.
///
/// # Safety
/// `data` points to the structure `feature` names, of `size` bytes.
pub unsafe fn check(
    feature: D3D12_FEATURE,
    data: *mut core::ffi::c_void,
    size: u32,
) -> windows_core::Result<()> {
    macro_rules! fill {
        ($t:ty, |$d:ident| $body:block) => {{
            if data.is_null() || size as usize != size_of::<$t>() {
                return Err(E_INVALIDARG.into());
            }
            // SAFETY: by the caller, a structure of this type.
            let $d = unsafe { &mut *data.cast::<$t>() };
            $body
            Ok(())
        }};
    }
    match feature {
        D3D12_FEATURE_D3D12_OPTIONS => fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS, |d| {
            *d = D3D12_FEATURE_DATA_D3D12_OPTIONS {
                ResourceBindingTier: D3D12_RESOURCE_BINDING_TIER_3,
                // Reserved buffers over heap tiles (`MANGROVE_D3D12_TILES=1`,
                // `tiles::reserved`): tier 1, a null tile showing a shared
                // zero page writes can reach.
                TiledResourcesTier: if crate::tiles::on() && crate::tiles::reserved::available() {
                    D3D12_TILED_RESOURCES_TIER_1
                } else {
                    D3D12_TILED_RESOURCES_TIER_NOT_SUPPORTED
                },
                ResourceHeapTier: D3D12_RESOURCE_HEAP_TIER_2,
                TypedUAVLoadAdditionalFormats: true.into(),
                ..Default::default()
            };
        }),
        D3D12_FEATURE_D3D12_OPTIONS1 => fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS1, |d| {
            *d = D3D12_FEATURE_DATA_D3D12_OPTIONS1 {
                WaveOps: true.into(),
                WaveLaneCountMin: 32,
                WaveLaneCountMax: 32,
                TotalLaneCount: 32 * 1024,
                ..Default::default()
            };
        }),
        D3D12_FEATURE_SHADER_MODEL => fill!(D3D12_FEATURE_DATA_SHADER_MODEL, |d| {
            if d.HighestShaderModel.0 > D3D_SHADER_MODEL_6_6.0 {
                d.HighestShaderModel = D3D_SHADER_MODEL_6_6;
            }
        }),
        D3D12_FEATURE_D3D12_OPTIONS7 => fill!(D3D12_FEATURE_DATA_D3D12_OPTIONS7, |d| {
            d.MeshShaderTier = D3D12_MESH_SHADER_TIER_1;
            d.SamplerFeedbackTier = D3D12_SAMPLER_FEEDBACK_TIER_NOT_SUPPORTED;
        }),
        D3D12_FEATURE_FORMAT_SUPPORT => fill!(D3D12_FEATURE_DATA_FORMAT_SUPPORT, |d| {
            (d.Support1, d.Support2) = format_support(d.Format);
        }),
        // The first form as well: Mangrove asks it to learn whether the
        // card's memory is the computer's, and only then gives up host
        // copies and textures when the Mac runs short of memory
        // (`mangrove_gpu::resource::unified`).
        D3D12_FEATURE_ARCHITECTURE => fill!(D3D12_FEATURE_DATA_ARCHITECTURE, |d| {
            d.TileBasedRenderer = true.into();
            d.UMA = true.into();
            d.CacheCoherentUMA = true.into();
        }),
        D3D12_FEATURE_ARCHITECTURE1 => fill!(D3D12_FEATURE_DATA_ARCHITECTURE1, |d| {
            d.TileBasedRenderer = true.into();
            d.UMA = true.into();
            d.CacheCoherentUMA = true.into();
            d.IsolatedMMU = true.into();
        }),
        _ => Err(E_INVALIDARG.into()),
    }
}

/// What a format supports here: every format with a Metal format is a
/// texture and a buffer view; color formats are also targets, blendable
/// and typed UAVs (loaded and stored through texture views, or texture
/// buffers for buffers); 32-bit integers also take atomics. Block
/// compressed formats are only sampled, depth formats only depth targets
/// and sampled.
fn format_support(
    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT,
) -> (D3D12_FORMAT_SUPPORT1, D3D12_FORMAT_SUPPORT2) {
    use windows::Win32::Graphics::Dxgi::Common::*;
    let Some(f) = crate::formats::of(format) else {
        return (D3D12_FORMAT_SUPPORT1_NONE, D3D12_FORMAT_SUPPORT2_NONE);
    };
    let read = D3D12_FORMAT_SUPPORT1_TEXTURE1D
        | D3D12_FORMAT_SUPPORT1_TEXTURE2D
        | D3D12_FORMAT_SUPPORT1_TEXTURE3D
        | D3D12_FORMAT_SUPPORT1_TEXTURECUBE
        | D3D12_FORMAT_SUPPORT1_SHADER_LOAD
        | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE
        | D3D12_FORMAT_SUPPORT1_SHADER_GATHER
        | D3D12_FORMAT_SUPPORT1_MIP;
    if f.block > 1 {
        return (read, D3D12_FORMAT_SUPPORT2_NONE);
    }
    if crate::formats::depth(format).is_some()
        && matches!(
            format,
            DXGI_FORMAT_D32_FLOAT
                | DXGI_FORMAT_D16_UNORM
                | DXGI_FORMAT_D24_UNORM_S8_UINT
                | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
        )
    {
        return (
            D3D12_FORMAT_SUPPORT1_TEXTURE2D
                | D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL
                | D3D12_FORMAT_SUPPORT1_MIP,
            D3D12_FORMAT_SUPPORT2_NONE,
        );
    }
    let mut one = read
        | D3D12_FORMAT_SUPPORT1_BUFFER
        | D3D12_FORMAT_SUPPORT1_IA_VERTEX_BUFFER
        | D3D12_FORMAT_SUPPORT1_RENDER_TARGET
        | D3D12_FORMAT_SUPPORT1_BLENDABLE;
    if matches!(format, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
        one |= D3D12_FORMAT_SUPPORT1_IA_INDEX_BUFFER;
    }
    // Apple GPUs render to and blend the packed 16-bit formats, but a
    // shader cannot write them (no `Write` in Metal's pixel format
    // capabilities), so stores through a typed view of one are lost. Say
    // so, as D3DMetal does: Mangrove then makes such textures R8G8B8A8
    // (`mangrove_gpu::resource::target_format`), which Grand Theft Auto VI's
    // sun mask (B5G5R5A1, written by a compute pass) needs to be lit.
    if matches!(
        format,
        DXGI_FORMAT_B5G6R5_UNORM | DXGI_FORMAT_B5G5R5A1_UNORM | DXGI_FORMAT_B4G4R4A4_UNORM
    ) {
        return (one, D3D12_FORMAT_SUPPORT2_NONE);
    }
    one |= D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW;
    let mut two = D3D12_FORMAT_SUPPORT2_UAV_TYPED_LOAD | D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE;
    if matches!(format, DXGI_FORMAT_R32_UINT | DXGI_FORMAT_R32_SINT) {
        two |= D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_ADD
            | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_BITWISE_OPS
            | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_COMPARE_STORE_OR_COMPARE_EXCHANGE
            | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_EXCHANGE
            | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_SIGNED_MIN_OR_MAX
            | D3D12_FORMAT_SUPPORT2_UAV_ATOMIC_UNSIGNED_MIN_OR_MAX;
    }
    (one, two)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_architecture_queries_say_the_memory_is_unified() {
        let mut a = D3D12_FEATURE_DATA_ARCHITECTURE::default();
        // SAFETY: a structure of the type the feature names, of its size.
        unsafe {
            check(
                D3D12_FEATURE_ARCHITECTURE,
                (&raw mut a).cast(),
                size_of_val(&a) as u32,
            )
        }
        .unwrap();
        assert!(a.UMA.as_bool() && a.CacheCoherentUMA.as_bool() && a.TileBasedRenderer.as_bool());
        let mut a1 = D3D12_FEATURE_DATA_ARCHITECTURE1::default();
        // SAFETY: as above.
        unsafe {
            check(
                D3D12_FEATURE_ARCHITECTURE1,
                (&raw mut a1).cast(),
                size_of_val(&a1) as u32,
            )
        }
        .unwrap();
        assert!(a1.UMA.as_bool() && a1.CacheCoherentUMA.as_bool());
        // A size that is not the structure's is refused.
        // SAFETY: the size check refuses before anything is written.
        assert!(unsafe { check(D3D12_FEATURE_ARCHITECTURE, (&raw mut a).cast(), 4) }.is_err());
    }

    #[test]
    fn packed_16_bit_formats_are_targets_but_not_typed_uavs() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let support = |format| {
            let mut d = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
                Format: format,
                ..Default::default()
            };
            // SAFETY: a structure of the type the feature names, of its size.
            unsafe {
                check(
                    D3D12_FEATURE_FORMAT_SUPPORT,
                    (&raw mut d).cast(),
                    size_of_val(&d) as u32,
                )
            }
            .unwrap();
            (d.Support1, d.Support2)
        };
        for format in [
            DXGI_FORMAT_B5G6R5_UNORM,
            DXGI_FORMAT_B5G5R5A1_UNORM,
            DXGI_FORMAT_B4G4R4A4_UNORM,
        ] {
            let (one, two) = support(format);
            assert_ne!(
                one.0 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET.0,
                0,
                "{format:?}"
            );
            assert_eq!(
                one.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0,
                0,
                "{format:?}"
            );
            assert_eq!(two, D3D12_FORMAT_SUPPORT2_NONE, "{format:?}");
        }
        // Formats a shader can write keep their typed views.
        let (one, two) = support(DXGI_FORMAT_R8G8B8A8_UNORM);
        assert_ne!(
            one.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0,
            0
        );
        assert_ne!(two.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0, 0);
    }
}
