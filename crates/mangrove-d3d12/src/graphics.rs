//! Graphics pipelines: vertex or mesh pipelines converted stage by stage
//! with the root signature, made by `mangrovemsc` on the Mac side (vertex
//! input needs a vertex descriptor, which winemetal's pipeline description
//! lacks), with D3D12's fixed-function state translated to Metal's.
//!
//! D3D12 gives vertex strides at draw time (`IASetVertexBuffers`) and Metal
//! wants them in the pipeline, so a pipeline with vertex input is made again
//! for each set of strides it is drawn with (one, nearly always).

use std::collections::HashMap;

use super::*;
use mangrove_metal::render::{
    Attribute, ColorState, DepthStencilInfo, Layout, PipelineParams, StencilInfo,
};
use mangrove_metal::{LayoutElement, Purpose};
use windows::Win32::Graphics::Dxgi::Common::*;

/// The converter's first vertex attribute and first vertex buffer
/// (`kIRStageInAttributeStartIndex`, `kIRVertexBufferBindPoint`).
pub(crate) const FIRST_ATTRIBUTE: u32 = 11;
pub(crate) const FIRST_VERTEX_BUFFER: u32 = 6;

/// What a graphics pipeline keeps for drawing.
pub(crate) struct Graphics {
    pub mesh: bool,
    /// The description the Metal pipelines are made from; layouts are
    /// filled per variant.
    params: PipelineParams,
    /// Each input slot used: (slot, `MTLVertexStepFunction`, step rate,
    /// packed stride).
    slots: Vec<(u32, u32, u32, u32)>,
    /// The Metal pipeline for each set of strides (one per used slot).
    variants: Mutex<HashMap<Vec<u32>, Handle>>,
    pub dsso: Handle,
    pub raster: mangrove_metal::render::SetRasterizerState,
    /// The depth attachment's Metal format (0: none).
    pub depth: u32,
    /// It tests or writes stencil (`actions`, counted).
    pub stencil: bool,
    pub mesh_threads: [u64; 3],
    pub object_threads: [u64; 3],
    pub has_object: bool,
    /// A pipeline with a geometry shader: what its draws need.
    pub geometry: Option<Geometry>,
}

/// A pipeline with a geometry shader runs as Metal's object and mesh
/// stages, as the converter emulates it (`metal_irconverter_runtime.h`,
/// `IRRuntimeDrawIndexedPrimitivesGeometryEmulation`): the vertex shader
/// as the object stage, a group of it shading as many primitives' vertices
/// as its payload holds, and the geometry shader as the mesh stage. A draw
/// passes the vertex buffers in a table rather than Metal's vertex fetch,
/// so the one pipeline serves every set of strides.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    /// Bytes of one vertex's outputs (`vertex_output_size_in_bytes`).
    pub vertex_size: u32,
    /// Input primitives one mesh group takes
    /// (`max_input_primitives_per_mesh_threadgroup`).
    pub primitives_per_group: u32,
    /// The payload's bytes for vertices (`max_payload_size_in_bytes`).
    pub payload: u32,
    /// The geometry shader's instances (`[instance(n)]`).
    pub instances: u32,
}

// SAFETY: Metal objects are usable from any thread; the rest is plain data.
unsafe impl Send for Graphics {}
// SAFETY: as above; the variants are behind a mutex.
unsafe impl Sync for Graphics {}

/// A graphics pipeline description, from either D3D12 form.
pub(crate) struct Desc<'a> {
    pub root: Option<&'a RootSignature>,
    pub vs: &'a [u8],
    pub ps: &'a [u8],
    pub ms: &'a [u8],
    pub amp: &'a [u8],
    pub gs: &'a [u8],
    /// A compute shader: a stream may describe a compute pipeline.
    pub cs: &'a [u8],
    /// A hull or domain shader: not converted yet.
    pub unsupported: bool,
    pub blend: D3D12_BLEND_DESC,
    pub raster: D3D12_RASTERIZER_DESC,
    pub depth: D3D12_DEPTH_STENCIL_DESC,
    pub inputs: &'a [D3D12_INPUT_ELEMENT_DESC],
    pub topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub rtvs: [DXGI_FORMAT; 8],
    pub rt_count: u32,
    pub dsv: DXGI_FORMAT,
    pub samples: u32,
}

/// # Safety
/// `code` is the caller's valid bytecode (or empty).
unsafe fn bytes<'a>(code: &D3D12_SHADER_BYTECODE) -> &'a [u8] {
    if code.pShaderBytecode.is_null() || code.BytecodeLength == 0 {
        &[]
    } else {
        // SAFETY: by the caller.
        unsafe { std::slice::from_raw_parts(code.pShaderBytecode.cast(), code.BytecodeLength) }
    }
}

impl<'a> Desc<'a> {
    /// # Safety
    /// `d` and everything it points to are valid for `'a`.
    pub unsafe fn classic(d: &'a D3D12_GRAPHICS_PIPELINE_STATE_DESC) -> Self {
        // SAFETY: by the caller.
        unsafe {
            Desc {
                root: d
                    .pRootSignature
                    .as_ref()
                    .and_then(|r| r.cast_object_ref::<RootSignature>().ok())
                    .map(|r| &**r),
                vs: bytes(&d.VS),
                ps: bytes(&d.PS),
                ms: &[],
                amp: &[],
                gs: bytes(&d.GS),
                cs: &[],
                unsupported: !bytes(&d.HS).is_empty() || !bytes(&d.DS).is_empty(),
                blend: d.BlendState,
                raster: d.RasterizerState,
                depth: d.DepthStencilState,
                inputs: if d.InputLayout.NumElements == 0
                    || d.InputLayout.pInputElementDescs.is_null()
                {
                    &[]
                } else {
                    std::slice::from_raw_parts(
                        d.InputLayout.pInputElementDescs,
                        d.InputLayout.NumElements as usize,
                    )
                },
                topology: d.PrimitiveTopologyType,
                rtvs: d.RTVFormats,
                rt_count: d.NumRenderTargets,
                dsv: d.DSVFormat,
                samples: d.SampleDesc.Count,
            }
        }
    }

    /// A pipeline-state stream; `None` for one with a subobject this does
    /// not know (its type is reported). A compute pipeline's has `cs`.
    ///
    /// # Safety
    /// The stream and everything it points to are valid for `'a`.
    pub unsafe fn stream(d: &'a D3D12_PIPELINE_STATE_STREAM_DESC) -> Option<Self> {
        let mut out = Desc {
            root: None,
            vs: &[],
            ps: &[],
            ms: &[],
            amp: &[],
            gs: &[],
            cs: &[],
            unsupported: false,
            blend: default_blend(),
            raster: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                ..Default::default()
            },
            inputs: &[],
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            rtvs: [DXGI_FORMAT_UNKNOWN; 8],
            rt_count: 0,
            dsv: DXGI_FORMAT_UNKNOWN,
            samples: 1,
        };
        let base = d.pPipelineStateSubobjectStream.cast::<u8>().cast_const();
        let end = d.SizeInBytes;
        // SAFETY: the stream's shader bytecode, by the caller.
        let code = |c: &D3D12_SHADER_BYTECODE| unsafe { bytes(c) };
        let mut at = 0usize;
        while at + 4 <= end {
            // SAFETY: inside the caller's stream, by the caller.
            let kind = unsafe { base.add(at).cast::<i32>().read_unaligned() };
            macro_rules! read {
                ($t:ty) => {{
                    let (inner, next) = span::<$t>(at);
                    at = next;
                    // SAFETY: a subobject of this type, by the caller.
                    unsafe { &*base.add(inner).cast::<$t>() }
                }};
            }
            match D3D12_PIPELINE_STATE_SUBOBJECT_TYPE(kind) {
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE => {
                    let p = read!(*mut c_void);
                    // SAFETY: the caller's root signature, borrowed.
                    out.root = unsafe { ID3D12RootSignature::from_raw_borrowed(p) }
                        .and_then(|r| r.cast_object_ref::<RootSignature>().ok())
                        .map(|r| &**r);
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS => {
                    out.vs = code(read!(D3D12_SHADER_BYTECODE))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS => {
                    out.ps = code(read!(D3D12_SHADER_BYTECODE))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS => {
                    out.ms = code(read!(D3D12_SHADER_BYTECODE))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS => {
                    out.amp = code(read!(D3D12_SHADER_BYTECODE))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS => {
                    out.gs = code(read!(D3D12_SHADER_BYTECODE))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_HS | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DS => {
                    out.unsupported |= !code(read!(D3D12_SHADER_BYTECODE)).is_empty();
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CS => {
                    out.cs = code(read!(D3D12_SHADER_BYTECODE))
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_STREAM_OUTPUT => {
                    let _ = read!(D3D12_STREAM_OUTPUT_DESC);
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND => out.blend = *read!(D3D12_BLEND_DESC),
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_NODE_MASK
                | D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_FLAGS => {
                    let _ = read!(u32);
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER => {
                    out.raster = *read!(D3D12_RASTERIZER_DESC)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL => {
                    out.depth = *read!(D3D12_DEPTH_STENCIL_DESC)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1 => {
                    let d = read!(D3D12_DEPTH_STENCIL_DESC1);
                    out.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT => {
                    let l = read!(D3D12_INPUT_LAYOUT_DESC);
                    if l.NumElements > 0 && !l.pInputElementDescs.is_null() {
                        // SAFETY: the caller's elements.
                        out.inputs = unsafe {
                            std::slice::from_raw_parts(l.pInputElementDescs, l.NumElements as usize)
                        };
                    }
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY => {
                    out.topology = *read!(D3D12_PRIMITIVE_TOPOLOGY_TYPE);
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS => {
                    let f = read!(D3D12_RT_FORMAT_ARRAY);
                    out.rtvs = f.RTFormats;
                    out.rt_count = f.NumRenderTargets;
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT => {
                    out.dsv = *read!(DXGI_FORMAT)
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC => {
                    out.samples = read!(DXGI_SAMPLE_DESC).Count
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO => {
                    let _ = read!(D3D12_CACHED_PIPELINE_STATE);
                }
                D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VIEW_INSTANCING => {
                    let _ = read!(D3D12_VIEW_INSTANCING_DESC);
                }
                other => {
                    eprintln!(
                        "mangrove-d3d12: a pipeline stream subobject of type {} is not known",
                        other.0
                    );
                    return None;
                }
            }
        }
        Some(out)
    }
}

/// Where a stream subobject of type `T` at `at` keeps its description, and
/// where the next subobject starts (each is pointer-aligned).
fn span<T>(at: usize) -> (usize, usize) {
    let inner = (at + 4).next_multiple_of(align_of::<T>());
    (
        inner,
        (inner + size_of::<T>()).next_multiple_of(size_of::<*const c_void>()),
    )
}

/// D3D12's default blend state: no blending, every channel written.
fn default_blend() -> D3D12_BLEND_DESC {
    let mut b = D3D12_BLEND_DESC::default();
    for rt in &mut b.RenderTarget {
        rt.SrcBlend = D3D12_BLEND_ONE;
        rt.DestBlend = D3D12_BLEND_ZERO;
        rt.BlendOp = D3D12_BLEND_OP_ADD;
        rt.SrcBlendAlpha = D3D12_BLEND_ONE;
        rt.DestBlendAlpha = D3D12_BLEND_ZERO;
        rt.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        rt.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
    }
    b
}

/// `MTLBlendFactor` of a D3D12 blend factor.
fn factor(b: D3D12_BLEND) -> u32 {
    match b {
        D3D12_BLEND_ZERO => 0,
        D3D12_BLEND_ONE => 1,
        D3D12_BLEND_SRC_COLOR => 2,
        D3D12_BLEND_INV_SRC_COLOR => 3,
        D3D12_BLEND_SRC_ALPHA => 4,
        D3D12_BLEND_INV_SRC_ALPHA => 5,
        D3D12_BLEND_DEST_COLOR => 6,
        D3D12_BLEND_INV_DEST_COLOR => 7,
        D3D12_BLEND_DEST_ALPHA => 8,
        D3D12_BLEND_INV_DEST_ALPHA => 9,
        D3D12_BLEND_SRC_ALPHA_SAT => 10,
        D3D12_BLEND_BLEND_FACTOR => 11,
        D3D12_BLEND_INV_BLEND_FACTOR => 12,
        D3D12_BLEND_ALPHA_FACTOR => 13,
        D3D12_BLEND_INV_ALPHA_FACTOR => 14,
        D3D12_BLEND_SRC1_COLOR => 15,
        D3D12_BLEND_INV_SRC1_COLOR => 16,
        D3D12_BLEND_SRC1_ALPHA => 17,
        D3D12_BLEND_INV_SRC1_ALPHA => 18,
        _ => 1,
    }
}

/// `MTLBlendOperation` of a D3D12 blend operation.
fn operation(o: D3D12_BLEND_OP) -> u32 {
    (o.0 as u32).saturating_sub(1).min(4)
}

/// `MTLCompareFunction` of a D3D12 comparison (none: always).
pub(crate) fn compare(c: D3D12_COMPARISON_FUNC) -> u8 {
    match c.0 {
        1..=8 => (c.0 - 1) as u8,
        _ => 7,
    }
}

fn stencil(face: &D3D12_DEPTH_STENCILOP_DESC, enabled: bool, read: u8, write: u8) -> StencilInfo {
    StencilInfo {
        enabled,
        depth_stencil_pass_op: (face.StencilPassOp.0 as u8).saturating_sub(1),
        stencil_fail_op: (face.StencilFailOp.0 as u8).saturating_sub(1),
        depth_fail_op: (face.StencilDepthFailOp.0 as u8).saturating_sub(1),
        stencil_compare_function: compare(face.StencilFunc),
        write_mask: write,
        read_mask: read,
    }
}

/// `MTLVertexFormat` of a vertex input format, or `None`.
fn vertex_format(f: DXGI_FORMAT) -> Option<u32> {
    Some(match f {
        DXGI_FORMAT_R32G32B32A32_FLOAT => 31,
        DXGI_FORMAT_R32G32B32_FLOAT => 30,
        DXGI_FORMAT_R32G32_FLOAT => 29,
        DXGI_FORMAT_R32_FLOAT => 28,
        DXGI_FORMAT_R32G32B32A32_SINT => 35,
        DXGI_FORMAT_R32G32B32_SINT => 34,
        DXGI_FORMAT_R32G32_SINT => 33,
        DXGI_FORMAT_R32_SINT => 32,
        DXGI_FORMAT_R32G32B32A32_UINT => 39,
        DXGI_FORMAT_R32G32B32_UINT => 38,
        DXGI_FORMAT_R32G32_UINT => 37,
        DXGI_FORMAT_R32_UINT => 36,
        DXGI_FORMAT_R16G16B16A16_FLOAT => 27,
        DXGI_FORMAT_R16G16_FLOAT => 25,
        DXGI_FORMAT_R16_FLOAT => 53,
        DXGI_FORMAT_R16G16B16A16_UNORM => 21,
        DXGI_FORMAT_R16G16_UNORM => 19,
        DXGI_FORMAT_R16_UNORM => 51,
        DXGI_FORMAT_R16G16B16A16_SNORM => 24,
        DXGI_FORMAT_R16G16_SNORM => 22,
        DXGI_FORMAT_R16_SNORM => 52,
        DXGI_FORMAT_R16G16B16A16_UINT => 15,
        DXGI_FORMAT_R16G16_UINT => 13,
        DXGI_FORMAT_R16_UINT => 49,
        DXGI_FORMAT_R16G16B16A16_SINT => 18,
        DXGI_FORMAT_R16G16_SINT => 16,
        DXGI_FORMAT_R16_SINT => 50,
        DXGI_FORMAT_R8G8B8A8_UNORM => 9,
        DXGI_FORMAT_R8G8_UNORM => 7,
        DXGI_FORMAT_R8_UNORM => 47,
        DXGI_FORMAT_R8G8B8A8_SNORM => 12,
        DXGI_FORMAT_R8G8_SNORM => 10,
        DXGI_FORMAT_R8_SNORM => 48,
        DXGI_FORMAT_R8G8B8A8_UINT => 3,
        DXGI_FORMAT_R8G8_UINT => 1,
        DXGI_FORMAT_R8_UINT => 45,
        DXGI_FORMAT_R8G8B8A8_SINT => 6,
        DXGI_FORMAT_R8G8_SINT => 4,
        DXGI_FORMAT_R8_SINT => 46,
        DXGI_FORMAT_B8G8R8A8_UNORM => 42,
        DXGI_FORMAT_R10G10B10A2_UNORM => 41,
        DXGI_FORMAT_R11G11B10_FLOAT => 54,
        _ => return None,
    })
}

/// Bytes of a vertex input format.
fn vertex_bytes(f: DXGI_FORMAT) -> u32 {
    formats::of(f).map_or(4, |f| f.bytes).max(1)
}

/// Converts one stage of the pipeline with the root signature.
fn convert(
    msc: &Msc,
    dxil: &[u8],
    root: &root::Parsed,
    what: &str,
) -> windows_core::Result<mangrove_metal::Converted> {
    let desc = root.desc();
    // SAFETY: the description and the storage it points into outlive the call.
    let converted = cache::converted(&[b"stage", dxil, &root.bytes], || unsafe {
        msc.convert(dxil, c"main", (&raw const desc).cast())
    })
    .map_err(|why| {
        eprintln!("mangrove-d3d12: a {what} shader was not converted: {why}");
        windows_core::Error::from(E_INVALIDARG)
    })?;
    debug::dump(dxil, &converted);
    Ok(converted)
}

/// Whether `blend` takes a factor from the pixel shader's second output
/// (dual-source blending, which D3D12 has on target 0 only).
fn dual_source(blend: &D3D12_BLEND_DESC) -> bool {
    let rt = &blend.RenderTarget[0];
    rt.BlendEnable.as_bool()
        && [
            rt.SrcBlend,
            rt.DestBlend,
            rt.SrcBlendAlpha,
            rt.DestBlendAlpha,
        ]
        .iter()
        .any(|b| {
            matches!(
                *b,
                D3D12_BLEND_SRC1_COLOR
                    | D3D12_BLEND_INV_SRC1_COLOR
                    | D3D12_BLEND_SRC1_ALPHA
                    | D3D12_BLEND_INV_SRC1_ALPHA
            )
        })
}

/// Converts `d`'s pixel shader; for dual-source blending its `SV_Target1`
/// becomes Metal's `[[color(0), index(1)]]`, which Metal's blending then
/// takes as source 1 (else Metal refuses the pipeline: the fragment shader
/// "does not write to render target color(0), index(1)").
fn convert_pixel(
    msc: &Msc,
    d: &Desc,
    root: &root::Parsed,
) -> windows_core::Result<mangrove_metal::Converted> {
    if !dual_source(&d.blend) {
        return convert(msc, d.ps, root, "pixel");
    }
    let desc = root.desc();
    // SAFETY: the description and the storage it points into outlive the call.
    cache::converted(&[b"dual-source pixel", d.ps, &root.bytes], || unsafe {
        msc.convert_ex(
            d.ps,
            c"main",
            (&raw const desc).cast(),
            Purpose::DualSourcePixel,
        )
    })
    .map_err(|why| {
        eprintln!("mangrove-d3d12: a dual-source pixel shader was not converted: {why}");
        windows_core::Error::from(E_INVALIDARG)
    })
}

/// `d`'s color attachments with their blending, and its depth and stencil
/// formats, into `params`; the depth attachment's Metal format (0: none).
fn targets(d: &Desc, params: &mut PipelineParams) -> u32 {
    for i in 0..(d.rt_count as usize).min(8) {
        let Some(f) = formats::of(d.rtvs[i]) else {
            continue;
        };
        let rt = if d.blend.IndependentBlendEnable.as_bool() {
            &d.blend.RenderTarget[i]
        } else {
            &d.blend.RenderTarget[0]
        };
        let m = rt.RenderTargetWriteMask;
        params.colors[i] = ColorState {
            format: f.metal,
            blend: u32::from(rt.BlendEnable.as_bool()),
            src_rgb: factor(rt.SrcBlend),
            dst_rgb: factor(rt.DestBlend),
            op_rgb: operation(rt.BlendOp),
            src_alpha: factor(rt.SrcBlendAlpha),
            dst_alpha: factor(rt.DestBlendAlpha),
            op_alpha: operation(rt.BlendOpAlpha),
            // D3D12 writes R, G, B, A as bits 0..3, Metal as bits 3..0.
            mask: u32::from((m & 1) << 3 | (m & 2) << 1 | (m & 4) >> 1 | (m & 8) >> 3),
        };
    }
    let depth = formats::depth(d.dsv).unwrap_or(0);
    params.depth = depth;
    params.stencil = if depth == formats::DEPTH32_STENCIL8 {
        depth
    } else {
        0
    };
    depth
}

/// `d`'s depth-stencil state (made) and rasterizer state.
fn fixed(
    gpu: &Gpu,
    d: &Desc,
    params: &PipelineParams,
    depth: u32,
) -> (Handle, mangrove_metal::render::SetRasterizerState) {
    let ds = &d.depth;
    let enabled = ds.DepthEnable.as_bool() && depth != 0;
    let stencil_on = ds.StencilEnable.as_bool() && params.stencil != 0;
    let info = DepthStencilInfo {
        depth_compare_function: if enabled { compare(ds.DepthFunc) } else { 7 },
        depth_write_enabled: enabled && ds.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL,
        front_stencil: stencil(
            &ds.FrontFace,
            stencil_on,
            ds.StencilReadMask,
            ds.StencilWriteMask,
        ),
        back_stencil: stencil(
            &ds.BackFace,
            stencil_on,
            ds.StencilReadMask,
            ds.StencilWriteMask,
        ),
    };
    // SAFETY: a winemetal call; `info` outlives it.
    let dsso = unsafe { (gpu.wm.MTLDevice_newDepthStencilState)(gpu.device, &info) };

    let r = &d.raster;
    let raster = mangrove_metal::render::SetRasterizerState {
        base: mangrove_metal::CmdBase::new(mangrove_metal::render::cmd::SET_RASTERIZER_STATE),
        fill_mode: u8::from(r.FillMode == D3D12_FILL_MODE_WIREFRAME),
        cull_mode: match r.CullMode {
            D3D12_CULL_MODE_FRONT => 1,
            D3D12_CULL_MODE_BACK => 2,
            _ => 0,
        },
        depth_clip_mode: u8::from(!r.DepthClipEnable.as_bool()),
        winding: u8::from(r.FrontCounterClockwise.as_bool()),
        depth_bias: r.DepthBias as f32,
        slope_scale: r.SlopeScaledDepthBias,
        depth_bias_clamp: r.DepthBiasClamp,
    };
    (dsso, raster)
}

/// A graphics pipeline for `d`.
pub(crate) fn pipeline(
    gpu: &'static Gpu,
    d: &Desc,
    device: ID3D12Device2,
) -> windows_core::Result<Pipeline> {
    let fail = |why: &str| {
        eprintln!("mangrove-d3d12: no graphics pipeline: {why}");
        windows_core::Error::from(E_INVALIDARG)
    };
    let msc = gpu.msc.ok_or_else(|| fail("no mangrovemsc"))?;
    if d.unsupported {
        stub("graphics pipelines with tessellation shaders");
        return Err(E_NOTIMPL.into());
    }
    let root = d.root.ok_or_else(|| fail("no root signature"))?;
    let mesh = !d.ms.is_empty();
    if !mesh && d.vs.is_empty() {
        return Err(fail("no vertex or mesh shader"));
    }
    if !d.gs.is_empty() {
        return geometry_pipeline(gpu, msc, d, &root.parsed, device);
    }
    let first = convert(
        msc,
        if mesh { d.ms } else { d.vs },
        &root.parsed,
        if mesh { "mesh" } else { "vertex" },
    )?;
    let pixel = if d.ps.is_empty() {
        None
    } else {
        Some(convert_pixel(msc, d, &root.parsed)?)
    };
    let object = if d.amp.is_empty() {
        None
    } else {
        Some(convert(msc, d.amp, &root.parsed, "amplification")?)
    };
    let mut stages = vec![(if mesh { d.ms } else { d.vs }, &first)];
    stages.extend(pixel.as_ref().map(|p| (d.ps, p)));
    stages.extend(object.as_ref().map(|o| (d.amp, o)));
    let (args, args_len) = pipeline::layout(&root.parsed, &stages);
    let mut name = format!(
        "{} {}",
        if mesh { "ms" } else { "vs" },
        debug::digest(if mesh { d.ms } else { d.vs })
    );
    if !d.ps.is_empty() {
        name += &format!(" ps {}", debug::digest(d.ps));
    }
    if !d.amp.is_empty() {
        name += &format!(" as {}", debug::digest(d.amp));
    }
    if debug::on() {
        eprintln!("mangrove-d3d12: pipeline {name}");
    }

    let function = |c: &mangrove_metal::Converted| {
        let started = std::time::Instant::now();
        let f = gpu
            .wm
            .function(gpu.device, &c.metallib, c"main")
            .map_err(&fail);
        submit::add_since(submit::S::FunctionUs, started);
        f
    };
    let mut params = PipelineParams {
        device: gpu.device,
        kind: u32::from(mesh),
        samples: d.samples.max(1),
        topology: d.topology.0 as u32,
        alpha_to_coverage: u32::from(d.blend.AlphaToCoverageEnable.as_bool()),
        ..Default::default()
    };
    params.vertex = function(&first)?;
    if let Some(p) = &pixel {
        params.fragment = function(p)?;
    }
    if let Some(o) = &object {
        params.object = function(o)?;
        params.payload = o.number("max_payload_size_in_bytes").unwrap_or(0).max(0) as u32;
    }
    if mesh && params.payload == 0 {
        params.payload = first
            .number("max_payload_size_in_bytes")
            .unwrap_or(0)
            .max(0) as u32;
    }

    let depth = targets(d, &mut params);

    // Vertex input.
    let mut slots: Vec<(u32, u32, u32, u32)> = Vec::new();
    if !mesh && !d.inputs.is_empty() {
        let names = first.vertex_inputs();
        let mut ends: HashMap<u32, u32> = HashMap::new();
        let mut n = 0usize;
        for e in d.inputs {
            // SAFETY: the caller's NUL-terminated semantic name.
            let name = unsafe { e.SemanticName.to_string() }
                .unwrap_or_default()
                .to_lowercase();
            let bytes = vertex_bytes(e.Format);
            let end = ends.entry(e.InputSlot).or_insert(0);
            let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                end.next_multiple_of(bytes.min(4))
            } else {
                e.AlignedByteOffset
            };
            *end = (*end).max(offset + bytes);
            let per_instance = e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
            if !slots.iter().any(|s| s.0 == e.InputSlot) {
                let (step, rate) = match (per_instance, e.InstanceDataStepRate) {
                    (false, _) => (1, 1),
                    (true, 0) => (0, 0),
                    (true, r) => (2, r),
                };
                slots.push((e.InputSlot, step, rate, 0));
            }
            let wanted = format!("{name}{}", e.SemanticIndex);
            let Some(&(_, index)) = names.iter().find(|(n, _)| *n == wanted) else {
                // The shader does not read this element.
                continue;
            };
            let format = vertex_format(e.Format)
                .ok_or_else(|| fail(&format!("no Metal vertex format for {:?}", e.Format)))?;
            if n < 31 {
                params.attribute[n] = Attribute {
                    index: FIRST_ATTRIBUTE + index,
                    format,
                    offset,
                    buffer: FIRST_VERTEX_BUFFER + e.InputSlot,
                };
                n += 1;
            }
        }
        params.attributes = n as u32;
        for s in &mut slots {
            s.3 = ends
                .get(&s.0)
                .copied()
                .unwrap_or(4)
                .next_multiple_of(4)
                .max(4);
        }
        slots.sort_unstable();
    }

    let (dsso, raster) = fixed(gpu, d, &params, depth);

    let threads = |c: &mangrove_metal::Converted| {
        let n = c.numbers("num_threads").unwrap_or_default();
        [
            n.first().copied().unwrap_or(1).max(1),
            n.get(1).copied().unwrap_or(1).max(1),
            n.get(2).copied().unwrap_or(1).max(1),
        ]
    };
    let stencil = d.depth.StencilEnable.as_bool() && params.stencil != 0;
    let g = Graphics {
        mesh,
        params,
        slots,
        variants: Mutex::new(HashMap::new()),
        dsso,
        raster,
        depth,
        stencil,
        mesh_threads: if mesh { threads(&first) } else { [1; 3] },
        object_threads: object.as_ref().map_or([1; 3], threads),
        has_object: object.is_some(),
        geometry: None,
    };
    // Made now with the packed strides, so a pipeline Metal refuses fails here.
    let natural: Vec<u32> = g.slots.iter().map(|s| s.3).collect();
    let started = std::time::Instant::now();
    let pso = g.variant(gpu, &natural).map_err(|why| fail(&why));
    submit::add_since(submit::S::PsoUs, started);
    let pso = pso?;
    Ok(Pipeline {
        device,
        pso,
        threads: [1, 1, 1],
        args,
        args_len,
        static_samplers: pipeline::static_samplers(&root.parsed),
        access: Default::default(),
        icb_pso: 0,
        name,
        graphics: Some(Box::new(g)),
    })
}

/// `IRInputTopology` of a pipeline's primitive type (none for patches).
fn input_topology(t: D3D12_PRIMITIVE_TOPOLOGY_TYPE) -> Option<u32> {
    match t {
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT => Some(1),
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE => Some(2),
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE => Some(3),
        _ => None,
    }
}

/// A pipeline with a geometry shader, as Metal's object and mesh stages
/// ([`Geometry`]): Mangrove's own geometry shaders complete the console's
/// rectangle lists (`mangrove_shader::emit::rectangle_gs`) and give pixel
/// shaders non-provoking vertex values (`vertex_delta_gs`), and a vertex
/// shader cannot do either, as it sees one vertex.
fn geometry_pipeline(
    gpu: &'static Gpu,
    msc: &Msc,
    d: &Desc,
    root: &root::Parsed,
    device: ID3D12Device2,
) -> windows_core::Result<Pipeline> {
    let fail = |why: &str| {
        eprintln!("mangrove-d3d12: no geometry pipeline: {why}");
        windows_core::Error::from(E_INVALIDARG)
    };
    if !msc.converts_ex() {
        stub("graphics pipelines with geometry shaders (this mangrovemsc has none)");
        return Err(E_NOTIMPL.into());
    }
    if !d.ms.is_empty() {
        return Err(fail("a geometry shader in a mesh pipeline"));
    }
    let topology =
        input_topology(d.topology).ok_or_else(|| fail("a geometry shader of patches"))?;

    // The vertex buffers' layout, for the vertex shader's stage-in function.
    let mut ends: HashMap<u32, u32> = HashMap::new();
    let mut slots: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut layout = Vec::new();
    for e in d.inputs.iter().take(31) {
        let bytes = vertex_bytes(e.Format);
        let end = ends.entry(e.InputSlot).or_insert(0);
        let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
            end.next_multiple_of(bytes.min(4))
        } else {
            e.AlignedByteOffset
        };
        *end = (*end).max(offset + bytes);
        if !slots.iter().any(|s| s.0 == e.InputSlot) {
            slots.push((e.InputSlot, 0, 0, 0));
        }
        let per_instance = e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
        layout.push(LayoutElement {
            name: e.SemanticName.0.cast(),
            semantic_index: e.SemanticIndex,
            format: e.Format.0 as u32,
            slot: e.InputSlot,
            offset,
            class: u32::from(per_instance),
            step_rate: e.InstanceDataStepRate,
        });
    }
    slots.sort_unstable();

    let desc = root.desc();
    let signature = (&raw const desc).cast();
    let shape = topology.to_le_bytes();
    let elements = cache::layout_bytes(&layout);
    let (vs, gs) = (
        cache::converted(
            &[b"vertex for geometry", &shape, &elements, d.vs, &root.bytes],
            // SAFETY: the description, the storage it points into and the
            // caller's semantic names outlive the call.
            || unsafe {
                msc.convert_ex(
                    d.vs,
                    c"main",
                    signature,
                    Purpose::Vertex {
                        topology,
                        layout: &layout,
                    },
                )
            },
        ),
        // SAFETY: as above.
        cache::converted(&[b"geometry", &shape, d.gs, &root.bytes], || unsafe {
            msc.convert_ex(d.gs, c"main", signature, Purpose::Geometry { topology })
        }),
    );
    let vs = vs.map_err(|why| fail(&format!("the vertex shader was not converted: {why}")))?;
    let gs = gs.map_err(|why| fail(&format!("the geometry shader was not converted: {why}")))?;
    let pixel = if d.ps.is_empty() {
        None
    } else {
        Some(convert_pixel(msc, d, root)?)
    };
    let mut stages = vec![(d.vs, &vs), (d.gs, &gs)];
    stages.extend(pixel.as_ref().map(|p| (d.ps, p)));
    let (args, args_len) = pipeline::layout(root, &stages);
    let mut name = format!("vs {} gs {}", debug::digest(d.vs), debug::digest(d.gs));
    if !d.ps.is_empty() {
        name += &format!(" ps {}", debug::digest(d.ps));
    }
    if debug::on() {
        eprintln!("mangrove-d3d12: pipeline {name}");
    }
    let number = |c: &mangrove_metal::Converted, key: &str| {
        c.number(key).filter(|&n| n > 0).map(|n| n as u32)
    };
    let geometry = Geometry {
        vertex_size: number(&vs, "vertex_output_size_in_bytes")
            .ok_or_else(|| fail("no vertex output size"))?,
        primitives_per_group: number(&gs, "max_input_primitives_per_mesh_threadgroup")
            .ok_or_else(|| fail("no primitives per mesh group"))?,
        payload: number(&gs, "max_payload_size_in_bytes").unwrap_or(16352),
        instances: number(&gs, "instance_count").unwrap_or(1),
    };

    let mut params = PipelineParams {
        device: gpu.device,
        kind: 2,
        samples: d.samples.max(1),
        topology: d.topology.0 as u32,
        alpha_to_coverage: u32::from(d.blend.AlphaToCoverageEnable.as_bool()),
        vertex_output_size: geometry.vertex_size,
        ..Default::default()
    };
    let depth = targets(d, &mut params);
    let (dsso, raster) = fixed(gpu, d, &params, depth);
    let started = std::time::Instant::now();
    let libraries =
        [&vs.metallib, &gs.metallib, &vs.stage_in].map(|bytes| gpu.wm.library(gpu.device, bytes));
    let fragment = pixel
        .as_ref()
        .map(|p| gpu.wm.function(gpu.device, &p.metallib, c"main"))
        .transpose();
    submit::add_since(submit::S::FunctionUs, started);
    let started = std::time::Instant::now();
    let made = match (libraries, fragment) {
        ([Ok(v), Ok(g), Ok(s)], Ok(f)) => {
            params.vertex_library = v;
            params.geometry_library = g;
            params.stage_in_library = s;
            params.fragment = f.unwrap_or(0);
            // SAFETY: our device, libraries and function, live.
            unsafe { archive::render(gpu, msc, &mut params) }
        }
        (_, Err(why)) => Err(why.to_string()),
        _ => Err("a metallib was refused".to_string()),
    };
    submit::add_since(submit::S::PsoUs, started);
    // The pipeline keeps the functions it was made of.
    for l in libraries.into_iter().flatten() {
        // SAFETY: our library, released once.
        unsafe { (gpu.wm.NSObject_release)(l) };
    }
    params.vertex_library = 0;
    params.geometry_library = 0;
    params.stage_in_library = 0;
    let pso = match made {
        Ok(pso) => pso,
        Err(why) => {
            if params.fragment != 0 {
                // SAFETY: our function, released once.
                unsafe { (gpu.wm.NSObject_release)(params.fragment) };
            }
            // SAFETY: our depth-stencil state, released once.
            unsafe { (gpu.wm.NSObject_release)(dsso) };
            return Err(fail(&why));
        }
    };
    let stencil = d.depth.StencilEnable.as_bool() && params.stencil != 0;
    let g = Graphics {
        mesh: false,
        params,
        slots,
        variants: Mutex::new(HashMap::from([(Vec::new(), pso)])),
        dsso,
        raster,
        depth,
        stencil,
        mesh_threads: [1; 3],
        object_threads: [1; 3],
        has_object: false,
        geometry: Some(geometry),
    };
    Ok(Pipeline {
        device,
        pso,
        threads: [1, 1, 1],
        args,
        args_len,
        static_samplers: pipeline::static_samplers(root),
        access: Default::default(),
        icb_pso: 0,
        name,
        graphics: Some(Box::new(g)),
    })
}

impl Graphics {
    /// The used input slots, in order.
    pub fn slots(&self) -> impl Iterator<Item = u32> + '_ {
        self.slots.iter().map(|s| s.0)
    }

    /// The Metal pipeline for vertex buffers of `strides` (one per used
    /// slot, in order), made the first time.
    pub fn variant(&self, gpu: &Gpu, strides: &[u32]) -> Result<Handle, String> {
        self.variant_made(gpu, strides).map(|(p, _)| p)
    }

    /// [`Graphics::variant`], and whether it was made now.
    pub fn variant_made(&self, gpu: &Gpu, strides: &[u32]) -> Result<(Handle, bool), String> {
        let mut variants = self.variants.lock().unwrap_or_else(|e| e.into_inner());
        if self.geometry.is_some() {
            // One pipeline: the strides go in the draw's vertex buffer table.
            return variants
                .get(&Vec::new())
                .copied()
                .map(|p| (p, false))
                .ok_or_else(|| "no geometry pipeline".to_string());
        }
        if let Some(&p) = variants.get(strides) {
            return Ok((p, false));
        }
        let msc = gpu.msc.ok_or("no mangrovemsc")?;
        let mut p = self.params;
        for (i, (s, &stride)) in self.slots.iter().zip(strides).enumerate().take(31) {
            let (step, rate) = if stride == 0 { (0, 0) } else { (s.1, s.2) };
            p.layout[i] = Layout {
                index: FIRST_VERTEX_BUFFER + s.0,
                stride: if stride == 0 { s.3 } else { stride },
                step,
                rate,
            };
            p.layouts = i as u32 + 1;
        }
        // SAFETY: our device and functions, live.
        let pso = unsafe { archive::render(gpu, msc, &mut p) }?;
        variants.insert(strides.to_vec(), pso);
        Ok((pso, true))
    }
}

impl Drop for Graphics {
    fn drop(&mut self) {
        let Some(g) = gpu() else { return };
        let variants = self.variants.get_mut().unwrap_or_else(|e| e.into_inner());
        // SAFETY: our objects, released once (the pipeline's `pso` is one of
        // the variants, so it is released here, not by the pipeline).
        unsafe {
            for &p in variants.values() {
                (g.wm.NSObject_release)(p);
            }
            for &f in &[self.params.vertex, self.params.fragment, self.params.object] {
                if f != 0 {
                    (g.wm.NSObject_release)(f);
                }
            }
            if self.dsso != 0 {
                (g.wm.NSObject_release)(self.dsso);
            }
        }
    }
}
