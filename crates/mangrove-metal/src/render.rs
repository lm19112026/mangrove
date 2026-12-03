//! Render passes through winemetal (`winemetal.h` v0.80): the pass
//! description, the render commands, depth-stencil states, and render
//! pipelines made by `mangrovemsc` (winemetal's pipeline description has no
//! vertex descriptor). Every size is checked against the header, measured
//! with clang for x86-64.

use super::{CmdBase, ConstMemoryPointer, Handle, Size};

/// `WMTRenderCommandType` values used here.
pub mod cmd {
    pub const USE_RESOURCE: u16 = 1;
    pub const SET_VERTEX_BUFFER: u16 = 2;
    pub const SET_FRAGMENT_BUFFER: u16 = 4;
    pub const SET_MESH_BUFFER: u16 = 6;
    pub const SET_OBJECT_BUFFER: u16 = 8;
    pub const SET_RASTERIZER_STATE: u16 = 12;
    pub const SET_VIEWPORTS: u16 = 13;
    pub const SET_SCISSOR_RECTS: u16 = 14;
    pub const SET_PSO: u16 = 15;
    pub const SET_DSSO: u16 = 16;
    pub const SET_BLEND_FACTOR_AND_STENCIL_REF: u16 = 17;
    pub const DRAW: u16 = 19;
    pub const DRAW_INDEXED: u16 = 20;
    pub const DRAW_INDIRECT: u16 = 21;
    pub const DRAW_INDEXED_INDIRECT: u16 = 22;
    pub const DRAW_MESH_THREADGROUPS: u16 = 23;
    pub const DRAW_MESH_THREADGROUPS_INDIRECT: u16 = 24;
    pub const WAIT_FOR_FENCE: u16 = 33;
    pub const UPDATE_FENCE: u16 = 34;
}

/// `WMTRenderStages`.
pub mod stage {
    pub const VERTEX: u8 = 1;
    pub const FRAGMENT: u8 = 2;
    pub const OBJECT: u8 = 8;
    pub const MESH: u8 = 16;
    /// Every stage a pass of ours runs.
    pub const ALL: u8 = VERTEX | FRAGMENT | OBJECT | MESH;
}

/// `WMTLoadAction` and `WMTStoreAction`.
pub const LOAD_DONT_CARE: u32 = 0;
pub const LOAD: u32 = 1;
pub const LOAD_CLEAR: u32 = 2;
pub const STORE: u32 = 1;

/// `WMTClearColor`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ClearColor {
    pub r: f64,
    pub g: f64,
    pub b: f64,
    pub a: f64,
}

/// `WMTColorAttachmentInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ColorAttachment {
    pub texture: Handle,
    pub load_action: u32,
    pub store_action: u32,
    pub level: u16,
    pub slice: u16,
    pub depth_plane: u32,
    pub clear_color: ClearColor,
    pub resolve_texture: Handle,
    pub resolve_level: u16,
    pub resolve_slice: u16,
    pub resolve_depth_plane: u32,
}

/// `WMTDepthAttachmentInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DepthAttachment {
    pub texture: Handle,
    pub load_action: u32,
    pub store_action: u32,
    pub level: u16,
    pub slice: u16,
    pub depth_plane: u32,
    pub clear_depth: f32,
}

/// `WMTStencilAttachmentInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StencilAttachment {
    pub texture: Handle,
    pub load_action: u32,
    pub store_action: u32,
    pub level: u16,
    pub slice: u16,
    pub depth_plane: u32,
    pub clear_stencil: u8,
}

/// `WMTRenderPassInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RenderPassInfo {
    pub colors: [ColorAttachment; 8],
    pub depth: DepthAttachment,
    pub stencil: StencilAttachment,
    pub default_raster_sample_count: u8,
    pub render_target_array_length: u8,
    pub tile_width: u8,
    pub tile_height: u8,
    pub render_target_height: u32,
    pub render_target_width: u32,
    pub visibility_buffer: Handle,
}

/// `WMTStencilInfo` (operations and compare functions in Metal's values).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct StencilInfo {
    pub enabled: bool,
    pub depth_stencil_pass_op: u8,
    pub stencil_fail_op: u8,
    pub depth_fail_op: u8,
    pub stencil_compare_function: u8,
    pub write_mask: u8,
    pub read_mask: u8,
}

/// `WMTDepthStencilInfo`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DepthStencilInfo {
    pub depth_compare_function: u8,
    pub depth_write_enabled: bool,
    pub front_stencil: StencilInfo,
    pub back_stencil: StencilInfo,
}

/// `wmtcmd_render_useresource`.
#[repr(C)]
pub struct UseResource {
    pub base: CmdBase,
    pub resource: Handle,
    pub usage: u32,
    pub stages: u8,
}

/// `wmtcmd_render_setbuffer`: the kind names the stage.
#[repr(C)]
pub struct SetBuffer {
    pub base: CmdBase,
    pub buffer: Handle,
    pub offset: u64,
    pub index: u8,
}

/// `wmtcmd_render_setrasterizerstate`.
#[repr(C)]
pub struct SetRasterizerState {
    pub base: CmdBase,
    /// `WMTTriangleFillMode`: 0 fill, 1 lines.
    pub fill_mode: u8,
    /// `WMTCullMode`: 0 none, 1 front, 2 back.
    pub cull_mode: u8,
    /// `WMTDepthClipMode`: 0 clip, 1 clamp.
    pub depth_clip_mode: u8,
    /// `WMTWinding`: 0 clockwise, 1 counter-clockwise.
    pub winding: u8,
    pub depth_bias: f32,
    pub slope_scale: f32,
    pub depth_bias_clamp: f32,
}

/// `wmtcmd_render_setpso`.
#[repr(C)]
pub struct SetPso {
    pub base: CmdBase,
    pub pso: Handle,
}

/// `wmtcmd_render_setdsso`.
#[repr(C)]
pub struct SetDsso {
    pub base: CmdBase,
    pub dsso: Handle,
    pub stencil_ref: u8,
}

/// `wmtcmd_render_setblendcolor`.
#[repr(C)]
pub struct SetBlendColor {
    pub base: CmdBase,
    pub red: f32,
    pub green: f32,
    pub blue: f32,
    pub alpha: f32,
    pub stencil_ref: u8,
}

/// `wmtcmd_render_draw` (`WMTPrimitiveType` in `primitive_type`).
#[repr(C)]
pub struct Draw {
    pub base: CmdBase,
    pub primitive_type: u8,
    pub vertex_start: u64,
    pub vertex_count: u64,
    pub instance_count: u32,
    pub base_instance: u32,
}

/// `wmtcmd_render_draw_indexed` (`WMTIndexType`: 0 16-bit, 1 32-bit).
#[repr(C)]
pub struct DrawIndexed {
    pub base: CmdBase,
    pub primitive_type: u8,
    pub index_type: u8,
    pub index_count: u64,
    pub index_buffer: Handle,
    pub index_buffer_offset: u64,
    pub instance_count: u32,
    pub base_vertex: i32,
    pub base_instance: u32,
}

/// `wmtcmd_render_draw_meshthreadgroups`.
#[repr(C)]
pub struct DrawMesh {
    pub base: CmdBase,
    pub threadgroup_per_grid: Size,
    pub object_threadgroup_size: Size,
    pub mesh_threadgroup_size: Size,
}

/// `wmtcmd_render_draw_indirect`: counts from a buffer
/// (`MTLDrawPrimitivesIndirectArguments`, D3D12's draw arguments).
#[repr(C)]
pub struct DrawIndirect {
    pub base: CmdBase,
    pub primitive_type: u8,
    pub buffer: Handle,
    pub offset: u64,
}

/// `wmtcmd_render_draw_indexed_indirect`
/// (`MTLDrawIndexedPrimitivesIndirectArguments`, D3D12's indexed ones).
#[repr(C)]
pub struct DrawIndexedIndirect {
    pub base: CmdBase,
    pub primitive_type: u8,
    pub index_type: u8,
    pub index_buffer: Handle,
    pub index_buffer_offset: u64,
    pub buffer: Handle,
    pub offset: u64,
}

/// `wmtcmd_render_draw_meshthreadgroups_indirect`: the groups from a buffer
/// (`MTLDispatchThreadgroupsIndirectArguments`, D3D12's mesh arguments).
#[repr(C)]
pub struct DrawMeshIndirect {
    pub base: CmdBase,
    pub buffer: Handle,
    pub offset: u64,
    pub object_threadgroup_size: Size,
    pub mesh_threadgroup_size: Size,
}

/// `wmtcmd_render_fence_op`: waiting for an `MTLFence` before `stages`, or
/// updating it after them.
#[repr(C)]
pub struct FenceOp {
    pub base: CmdBase,
    pub fence: Handle,
    pub stages: u8,
}

/// `WMTViewport`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Viewport {
    pub origin_x: f64,
    pub origin_y: f64,
    pub width: f64,
    pub height: f64,
    pub znear: f64,
    pub zfar: f64,
}

/// `wmtcmd_render_setviewports`.
#[repr(C)]
pub struct SetViewports {
    pub base: CmdBase,
    pub viewports: ConstMemoryPointer,
    pub viewport_count: u8,
}

/// `WMTScissorRect`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ScissorRect {
    pub x: u64,
    pub y: u64,
    pub width: u64,
    pub height: u64,
}

/// `wmtcmd_render_setscissorrects`.
#[repr(C)]
pub struct SetScissorRects {
    pub base: CmdBase,
    pub scissor_rects: ConstMemoryPointer,
    pub rect_count: u8,
}

const _: () = {
    assert!(size_of::<ColorAttachment>() == 72);
    assert!(size_of::<DepthAttachment>() == 32);
    assert!(size_of::<StencilAttachment>() == 32);
    assert!(size_of::<RenderPassInfo>() == 664);
    assert!(std::mem::offset_of!(RenderPassInfo, render_target_height) == 644);
    assert!(std::mem::offset_of!(RenderPassInfo, visibility_buffer) == 656);
    assert!(size_of::<StencilInfo>() == 7);
    assert!(size_of::<DepthStencilInfo>() == 16);
    assert!(size_of::<UseResource>() == 32);
    assert!(std::mem::offset_of!(UseResource, stages) == 28);
    assert!(size_of::<SetBuffer>() == 40);
    assert!(size_of::<SetRasterizerState>() == 32);
    assert!(std::mem::offset_of!(SetRasterizerState, depth_bias) == 20);
    assert!(size_of::<SetPso>() == 24);
    assert!(size_of::<SetDsso>() == 32);
    assert!(size_of::<SetBlendColor>() == 40);
    assert!(size_of::<Draw>() == 48);
    assert!(std::mem::offset_of!(Draw, instance_count) == 40);
    assert!(size_of::<DrawIndexed>() == 64);
    assert!(std::mem::offset_of!(DrawIndexed, index_buffer) == 32);
    assert!(std::mem::offset_of!(DrawIndexed, instance_count) == 48);
    assert!(size_of::<DrawMesh>() == 88);
    assert!(size_of::<DrawIndirect>() == 40);
    assert!(std::mem::offset_of!(DrawIndirect, buffer) == 24);
    assert!(size_of::<DrawIndexedIndirect>() == 56);
    assert!(std::mem::offset_of!(DrawIndexedIndirect, index_buffer) == 24);
    assert!(std::mem::offset_of!(DrawIndexedIndirect, buffer) == 40);
    assert!(size_of::<DrawMeshIndirect>() == 80);
    assert!(std::mem::offset_of!(DrawMeshIndirect, object_threadgroup_size) == 32);
    assert!(size_of::<FenceOp>() == 32);
    assert!(std::mem::offset_of!(FenceOp, stages) == 24);
    assert!(size_of::<Viewport>() == 48);
    assert!(size_of::<SetViewports>() == 32);
    assert!(size_of::<ScissorRect>() == 32);
    assert!(size_of::<SetScissorRects>() == 32);
};

/// A winemetal command of any encoder: a struct that starts with its base.
pub trait Command {
    fn base(&mut self) -> &mut CmdBase;
}

macro_rules! commands {
    ($($t:ty),*) => {$(
        impl Command for $t {
            fn base(&mut self) -> &mut CmdBase {
                &mut self.base
            }
        }
    )*};
}
commands!(
    UseResource,
    SetBuffer,
    SetRasterizerState,
    SetPso,
    SetDsso,
    SetBlendColor,
    Draw,
    DrawIndexed,
    DrawMesh,
    DrawIndirect,
    DrawIndexedIndirect,
    DrawMeshIndirect,
    FenceOp,
    SetViewports,
    SetScissorRects
);

// Compute and blit commands share the base, so they chain the same way.
commands!(
    super::CmdSetPso,
    super::CmdSetBuffer,
    super::CmdUseResource,
    super::CmdDispatch,
    super::CmdDispatchIndirect,
    super::CmdFence,
    super::CmdMemoryBarrier,
    super::CmdFillBuffer,
    super::CmdCopyBuffer,
    super::CmdCopyBufferToTexture,
    super::CmdCopyTextureToBuffer,
    super::CmdCopyTextureToTexture
);

/// Commands to encode in one call, each linked to the next, and the data
/// they point to. Boxed, so linking survives the vectors growing.
#[derive(Default)]
pub struct Chain {
    cmds: Vec<Box<dyn Command>>,
    kept: Vec<Box<dyn std::any::Any>>,
}

impl Chain {
    pub fn push<C: Command + 'static>(&mut self, c: C) {
        self.cmds.push(Box::new(c));
    }

    /// Keeps `items` as long as the chain, for a command to point to.
    pub fn keep<T: 'static>(&mut self, items: Vec<T>) -> ConstMemoryPointer {
        let ptr = items.as_ptr().cast();
        self.kept.push(Box::new(items));
        ConstMemoryPointer { ptr }
    }

    pub fn is_empty(&self) -> bool {
        self.cmds.is_empty()
    }

    /// Links the commands in order and returns the first, valid until the
    /// chain is pushed to or dropped.
    pub fn link(&mut self) -> Option<*const CmdBase> {
        let ptrs: Vec<*const CmdBase> = self
            .cmds
            .iter_mut()
            .map(|c| std::ptr::from_mut(c.base()).cast_const())
            .collect();
        for (i, c) in self.cmds.iter_mut().enumerate() {
            c.base().next = ConstMemoryPointer {
                ptr: ptrs.get(i + 1).map_or(std::ptr::null(), |p| p.cast()),
            };
        }
        ptrs.first().copied()
    }
}

/// One color attachment's format and blending in a [`PipelineParams`], in
/// Metal's values (`MTLPixelFormat`, `MTLBlendFactor`, `MTLBlendOperation`,
/// `MTLColorWriteMask`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ColorState {
    pub format: u32,
    pub blend: u32,
    pub src_rgb: u32,
    pub dst_rgb: u32,
    pub op_rgb: u32,
    pub src_alpha: u32,
    pub dst_alpha: u32,
    pub op_alpha: u32,
    pub mask: u32,
}

/// A vertex attribute: Metal attribute index, `MTLVertexFormat`, offset and
/// buffer index.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Attribute {
    pub index: u32,
    pub format: u32,
    pub offset: u32,
    pub buffer: u32,
}

/// A vertex buffer layout: buffer index, stride, `MTLVertexStepFunction`,
/// step rate.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Layout {
    pub index: u32,
    pub stride: u32,
    pub step: u32,
    pub rate: u32,
}

/// A render pipeline for `mangrovemsc` to make (`crates/mangrovemsc-unix`'s
/// `PipelineParams`, field for field).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineParams {
    pub device: u64,
    pub vertex: u64,
    pub object: u64,
    pub fragment: u64,
    /// 0 for a vertex pipeline, 1 for a mesh pipeline, 2 for a vertex
    /// pipeline with a geometry shader (Metal's object and mesh stages, made
    /// from `vertex_library`, `geometry_library` and `stage_in_library`).
    pub kind: u32,
    pub samples: u32,
    pub depth: u32,
    pub stencil: u32,
    /// `MTLPrimitiveTopologyClass`.
    pub topology: u32,
    pub alpha_to_coverage: u32,
    pub rasterization: u32,
    pub payload: u32,
    pub attributes: u32,
    pub layouts: u32,
    pub colors: [ColorState; 8],
    pub attribute: [Attribute; 31],
    pub layout: [Layout; 31],
    pub pso: u64,
    pub error: [u8; 256],
    /// A geometry pipeline's libraries (`MTLLibrary`) of the vertex shader,
    /// the geometry shader and the stage-in function, and the vertex
    /// shader's output bytes (`vertex_output_size_in_bytes`).
    pub vertex_library: u64,
    pub geometry_library: u64,
    pub stage_in_library: u64,
    pub vertex_output_size: u32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<PipelineParams>() == 1648);

impl Default for PipelineParams {
    fn default() -> Self {
        PipelineParams {
            device: 0,
            vertex: 0,
            object: 0,
            fragment: 0,
            kind: 0,
            samples: 1,
            depth: 0,
            stencil: 0,
            topology: 0,
            alpha_to_coverage: 0,
            rasterization: 1,
            payload: 0,
            attributes: 0,
            layouts: 0,
            colors: [ColorState::default(); 8],
            attribute: [Attribute::default(); 31],
            layout: [Layout::default(); 31],
            pso: 0,
            error: [0; 256],
            vertex_library: 0,
            geometry_library: 0,
            stage_in_library: 0,
            vertex_output_size: 0,
            reserved: 0,
        }
    }
}
