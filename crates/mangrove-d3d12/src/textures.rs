//! Textures: Metal textures for D3D12's, their views as converter entries
//! (cached Metal texture views, by what they view), typed buffer views
//! (texture-buffer views over a buffer), footprints, copies and samplers.

use std::collections::HashMap;

use super::*;
use mangrove_metal::{
    DescriptorEntry, IDENTITY, SamplerInfo, Swizzle, TextureInfo, texture_type, texture_usage,
};
use windows::Win32::Graphics::Dxgi::Common::*;

/// A Metal texture for a D3D12 texture description, and its resource ID.
pub(crate) fn texture(
    gpu: &Gpu,
    desc: &D3D12_RESOURCE_DESC,
) -> windows_core::Result<(Handle, u64, u32, u32)> {
    let (mut info, mips, slices) = describe(desc)?;
    // SAFETY: a winemetal call; `info` outlives it.
    let t = unsafe { (gpu.wm.MTLDevice_newTexture)(gpu.device, &mut info) };
    if t == 0 {
        return Err(E_OUTOFMEMORY.into());
    }
    if trace_on() {
        eprintln!(
            "mangrove-d3d12 trace: texture {t:#x} id {:#x} {:?} {}x{}",
            info.gpu_resource_id, desc.Format, info.width, info.height
        );
    }
    Ok((t, info.gpu_resource_id, mips, slices))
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
        eprintln!("mangrove-d3d12: no Metal format for {:?}", desc.Format);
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
    let usage = usage(desc, format.metal);
    let info = TextureInfo {
        pixel_format: format.metal,
        width: w.max(1),
        height: h,
        depth,
        array_length: slices,
        bits: TextureInfo::bits(kind, mips, desc.SampleDesc.Count.max(1), usage),
        options: mangrove_metal::STORAGE_PRIVATE | crate::untracked(),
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
/// (`MANGROVE_D3D12_DISPATCHES_AHEAD=2`, which tells a transition's texture
/// from the pass's attachments by it: without the bases a view never equals
/// the transition's texture, and a dispatch that reads the pass's own
/// target ran ahead of it).
pub(crate) fn bases_kept() -> bool {
    order::exact()
        || draw::discards()
        || actions::counting()
        || crate::exec::dispatches_ahead_level() >= 2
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
    r: &Resource,
    format: DXGI_FORMAT,
    kind: u32,
    level: u32,
    levels: u32,
    slice: u32,
    count: u32,
    mapping: u32,
) -> u64 {
    view_of(r, format, kind, level, levels, slice, count, mapping).1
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
        mangrove_metal::Swizzle([2, 2, 0, 1])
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
        eprintln!("mangrove-d3d12: no Metal view of a texture as {format:?}, type {kind}");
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
            "mangrove-d3d12 trace: SRV {:?} dimension {} mapping {:#x} {words:x?}",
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
    let id = view(r, d.Format, kind, level, 1, slice, count, AS_IT_IS);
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
            .new_buffer(gpu.device, 256, mangrove_metal::STORAGE_SHARED)?;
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
            options: mangrove_metal::STORAGE_SHARED,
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
                options: mangrove_metal::STORAGE_SHARED | crate::untracked(),
                ..Default::default()
            };
            let row = (width * elem).next_multiple_of(256);
            // SAFETY: a winemetal call on our buffer; `info` outlives it.
            let t = unsafe { (gpu.wm.MTLBuffer_newTexture)(r.buffer, &mut info, start, row) };
            if t == 0 {
                eprintln!(
                    "mangrove-d3d12: no texture-buffer view as {format:?} (pf={}, start={start:#x}, width={width}, row={row:#x}, buf_end={buf_end:#x}, desc_w={:#x})",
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
/// stencil (`MANGROVE_D3D12_PLANE_COPIES=0` names the texture, as before).
fn plane_copies() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MANGROVE_D3D12_PLANE_COPIES").map_or(true, |v| v != "0"))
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
/// buffer (`MANGROVE_D3D12_BLOCK_COPIES`, on by default; `0`: a Metal blit,
/// which moves too little).
fn blocks_via_buffer() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MANGROVE_D3D12_BLOCK_COPIES").is_none_or(|v| v != "0"))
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
        mangrove_metal::STORAGE_SHARED | crate::untracked(),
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
}
