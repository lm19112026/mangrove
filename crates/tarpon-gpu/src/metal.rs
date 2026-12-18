//! Metal host GPU backend for Apple Silicon unified memory (Route A.5, issue #221, `docs/backend.md`).
//!
//! Under Wine on macOS, talks to Metal via `winemetal` (DXMT's builtin DLL),
//! enabling zero-copy title buffers (`newBufferWithBytesNoCopy`) on Apple Silicon unified memory.

use crate::backend::{
    BackendKind, BufferState, ClearRect, DescriptorHeapKind, GraphicsPipelineDesc,
    GraphicsPipelineStages, HostBackend, HostCommands, HostCompute, HostDescriptors, HostExecution,
    HostGpu, HostGraphics, HostGraphicsBindings, HostMemory, HostPipelines, HostPresent, HostRect,
    HostRenderTargets, HostTextures, IndexBufferView, InputElementDesc, SamplerDesc, SrvDesc,
    SrvView, TextureBox, TextureCopyLocation, TextureFootprint, TextureState, TitleBuffer, UavDesc,
    UavView, VertexBufferView, Viewport,
};
use crate::host::MeshSupport;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock};
use tarpon_metal::present::{LayerProps, Present, layer_format};
use tarpon_metal::render::{
    self as rm, Chain, ColorAttachment, DepthAttachment, RenderPassInfo, StencilAttachment,
};
use tarpon_metal::{
    CmdBase, CmdCopyBuffer, CmdCopyBufferToTexture, CmdCopyTextureToBuffer,
    CmdCopyTextureToTexture, CmdDispatch, CmdDispatchIndirect, CmdFillBuffer, CmdMemoryBarrier,
    CmdSetBuffer, CmdSetPso, CmdUseResource, CommandBufferStatus, DescriptorEntry, Handle, Msc,
    Origin, Purpose, STORAGE_PRIVATE, STORAGE_SHARED, SamplerInfo, Size, TextureInfo, USAGE_READ,
    USAGE_WRITE, Winemetal, bind, blit, compute, scope, texture_type, texture_usage,
};
use windows::Win32::Graphics::Direct3D12::{
    D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_COMPARISON_FUNC, D3D12_DESCRIPTOR_RANGE_FLAGS,
    D3D12_DESCRIPTOR_RANGE_TYPE, D3D12_DESCRIPTOR_RANGE1, D3D12_FILTER, D3D12_ROOT_CONSTANTS,
    D3D12_ROOT_DESCRIPTOR_FLAGS, D3D12_ROOT_DESCRIPTOR_TABLE1, D3D12_ROOT_DESCRIPTOR1,
    D3D12_ROOT_PARAMETER_TYPE, D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
    D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER1_0,
    D3D12_ROOT_SIGNATURE_DESC1, D3D12_ROOT_SIGNATURE_FLAGS, D3D12_SHADER_VISIBILITY,
    D3D12_STATIC_BORDER_COLOR, D3D12_STATIC_SAMPLER_DESC, D3D12_TEXTURE_ADDRESS_MODE,
    D3D12_VERSIONED_ROOT_SIGNATURE_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0,
};

type BufferVaRegistry = Arc<Mutex<HashMap<Handle, (u64, u64)>>>;

/// A host buffer allocated or wrapped by Metal.
pub(crate) struct MetalBuffer {
    wm: &'static Winemetal,
    pub(crate) handle: Handle,
    pub(crate) gpu_address: u64,
    pub(crate) size: u64,
    pub(crate) cpu_ptr: *mut u8,
    registry: Option<BufferVaRegistry>,
}

impl std::fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("handle", &self.handle)
            .field("gpu_address", &self.gpu_address)
            .field("size", &self.size)
            .field("cpu_ptr", &self.cpu_ptr)
            .finish()
    }
}

impl Drop for MetalBuffer {
    fn drop(&mut self) {
        if self.handle != 0 {
            if let Some(reg) = &self.registry {
                reg.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&self.handle);
            }
            // SAFETY: releasing our winemetal buffer handle.
            unsafe { (self.wm.NSObject_release)(self.handle) };
        }
    }
}

// SAFETY: Metal buffer handles and CPU addresses can be sent across threads.
unsafe impl Send for MetalBuffer {}
// SAFETY: Metal buffer handles and CPU addresses can be shared across threads.
unsafe impl Sync for MetalBuffer {}

/// Keeps an in-place Metal title buffer resident on the GPU.
///
/// On Apple Silicon unified memory, buffers created via `newBufferWithBytesNoCopy`
/// reside directly in unified memory.
#[derive(Debug, Clone)]
pub(crate) struct MetalResidency {
    _resident: bool,
}

/// A quiet token holding off Metal submissions while active.
pub(crate) struct MetalQuiet<'a> {
    _host: &'a MetalHost,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum MetalRootArg {
    Constants(Vec<u32>),
    GpuAddress(u64),
}

#[derive(Debug, Clone)]
enum MetalOp {
    CopyBuffer {
        src: Handle,
        src_offset: u64,
        dst: Handle,
        dst_offset: u64,
        bytes: u64,
    },
    CopyBufferToTexture {
        src: Handle,
        src_offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
        size: Size,
        dst: Handle,
        slice: u32,
        level: u32,
        origin: Origin,
    },
    CopyTextureToBuffer {
        src: Handle,
        slice: u32,
        level: u32,
        origin: Origin,
        size: Size,
        dst: Handle,
        offset: u64,
        bytes_per_row: u32,
        bytes_per_image: u32,
    },
    CopyTextureToTexture {
        src: Handle,
        src_slice: u32,
        src_level: u32,
        src_origin: Origin,
        src_size: Size,
        dst: Handle,
        dst_slice: u32,
        dst_level: u32,
        dst_origin: Origin,
    },
    FillBuffer {
        buffer: Handle,
        offset: u64,
        length: u64,
        value: u8,
    },
    RenderPassClear {
        target: Handle,
        info: Box<RenderPassInfo>,
    },
    MemoryBarrier {
        scope: u8,
    },
    Dispatch {
        pipeline: MetalPipelineState,
        roots: BTreeMap<u32, MetalRootArg>,
        resource_heap: Handle,
        sampler_heap: Handle,
        groups: [u32; 3],
        indirect: Option<(Handle, u64)>,
    },
    Draw(Box<MetalDrawOp>),
}

#[derive(Debug, Clone)]
enum MetalDrawKind {
    Draw {
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    },
    DrawMesh {
        groups: [u32; 3],
    },
    Indirect {
        kind: MetalIndirectKind,
        buffer: Handle,
        offset: u64,
    },
}

#[derive(Debug, Clone)]
struct MetalDrawOp {
    pipeline: MetalPipelineState,
    roots: BTreeMap<u32, MetalRootArg>,
    rtvs: Vec<MetalRenderTargetView>,
    dsv: Option<MetalDepthStencilView>,
    resource_heap: Handle,
    sampler_heap: Handle,
    topology: u32,
    viewports: Vec<Viewport>,
    scissors: Vec<HostRect>,
    blend_factor: [f32; 4],
    stencil_ref: u32,
    vertex_buffers: BTreeMap<u32, VertexBufferView>,
    index_buffer: Option<IndexBufferView>,
    kind: MetalDrawKind,
}

impl MetalOp {
    fn release_retained(&self, mut release: impl FnMut(Handle)) {
        match self {
            Self::CopyBuffer { src, dst, .. }
            | Self::CopyBufferToTexture { src, dst, .. }
            | Self::CopyTextureToBuffer { src, dst, .. }
            | Self::CopyTextureToTexture { src, dst, .. } => {
                release(*src);
                release(*dst);
            }
            Self::FillBuffer { buffer, .. } => release(*buffer),
            Self::RenderPassClear { target, .. } => release(*target),
            Self::MemoryBarrier { .. } => {}
            Self::Dispatch {
                resource_heap,
                sampler_heap,
                indirect,
                ..
            } => {
                release(*resource_heap);
                release(*sampler_heap);
                if let Some((buf, _)) = indirect {
                    release(*buf);
                }
            }
            Self::Draw(draw) => {
                for rtv in &draw.rtvs {
                    release(rtv.texture);
                }
                if let Some(dsv) = draw.dsv {
                    release(dsv.texture);
                }
                release(draw.resource_heap);
                release(draw.sampler_heap);
                if let MetalDrawKind::Indirect { buffer, .. } = draw.kind {
                    release(buffer);
                }
            }
        }
    }
}

struct MetalListState {
    closed: bool,
    ops: Vec<MetalOp>,
    rtvs: Vec<MetalRenderTargetView>,
    dsv: Option<MetalDepthStencilView>,
    resource_heap: Handle,
    sampler_heap: Handle,
    #[allow(dead_code)]
    compute_root: Option<MetalRootSignature>,
    compute_pipeline: Option<MetalPipelineState>,
    compute_roots: BTreeMap<u32, MetalRootArg>,
    #[allow(dead_code)]
    graphics_root: Option<MetalRootSignature>,
    graphics_pipeline: Option<MetalPipelineState>,
    graphics_roots: BTreeMap<u32, MetalRootArg>,
    primitive_topology: u32,
    viewports: Vec<Viewport>,
    scissors: Vec<HostRect>,
    blend_factor: Option<[f32; 4]>,
    stencil_ref: u32,
    #[allow(dead_code)]
    depth_bounds: Option<(f32, f32)>,
    vertex_buffers: BTreeMap<u32, VertexBufferView>,
    index_buffer: Option<IndexBufferView>,
}

impl Default for MetalListState {
    fn default() -> Self {
        Self {
            closed: false,
            ops: Vec::new(),
            rtvs: Vec::new(),
            dsv: None,
            resource_heap: 0,
            sampler_heap: 0,
            compute_root: None,
            compute_pipeline: None,
            compute_roots: BTreeMap::new(),
            graphics_root: None,
            graphics_pipeline: None,
            graphics_roots: BTreeMap::new(),
            primitive_topology: 4, // D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST
            viewports: Vec::new(),
            scissors: Vec::new(),
            blend_factor: None,
            stencil_ref: 0,
            depth_bounds: None,
            vertex_buffers: BTreeMap::new(),
            index_buffer: None,
        }
    }
}

/// Command list recorded for Metal execution.
pub(crate) struct MetalList {
    wm: &'static Winemetal,
    state: Mutex<MetalListState>,
}

impl MetalList {
    fn new(wm: &'static Winemetal) -> Self {
        MetalList {
            wm,
            state: Mutex::new(MetalListState::default()),
        }
    }

    fn retain(&self, handle: Handle) {
        if handle != 0 {
            // SAFETY: handle is a live winemetal object borrowed for recording.
            unsafe { (self.wm.NSObject_retain)(handle) };
        }
    }

    fn release(&self, handle: Handle) {
        if handle != 0 {
            // SAFETY: handle was previously retained on this list.
            unsafe { (self.wm.NSObject_release)(handle) };
        }
    }

    fn push_barrier(&self, mask: u8) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return;
        }
        if let Some(MetalOp::MemoryBarrier { scope: prev }) = state.ops.last_mut() {
            *prev |= mask;
            return;
        }
        state.ops.push(MetalOp::MemoryBarrier { scope: mask });
    }

    fn push_retained(&self, handle: Handle, make_op: impl FnOnce() -> MetalOp) {
        if handle == 0 {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return;
        }
        self.retain(handle);
        state.ops.push(make_op());
    }

    fn record_pair(&self, src: Handle, dst: Handle, make_op: impl FnOnce() -> MetalOp) {
        if src == 0 || dst == 0 {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return;
        }
        self.retain(src);
        self.retain(dst);
        state.ops.push(make_op());
    }
}

impl Drop for MetalList {
    fn drop(&mut self) {
        let (ops, rtvs, dsv, res_heap, samp_heap) = {
            let state = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
            (
                std::mem::take(&mut state.ops),
                std::mem::take(&mut state.rtvs),
                state.dsv.take(),
                std::mem::take(&mut state.resource_heap),
                std::mem::take(&mut state.sampler_heap),
            )
        };
        for op in ops {
            op.release_retained(|h| self.release(h));
        }
        for rtv in rtvs {
            self.release(rtv.texture);
        }
        if let Some(dsv) = dsv {
            self.release(dsv.texture);
        }
        self.release(res_heap);
        self.release(samp_heap);
    }
}

/// Command kind encoded by an indirect signature.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MetalIndirectKind {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
}

/// Indirect command signature for [`HostExecution::execute_indirect`].
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MetalCommandSignature {
    pub(crate) kind: MetalIndirectKind,
    pub(crate) byte_stride: u32,
}

/// Errors produced when parsing a root signature or compiling a Metal PSO.
#[derive(Debug, Clone)]
pub(crate) enum MetalPipelineError {
    InvalidRootSignature(&'static str),
    Unsupported(String),
    Compile(String),
}

impl std::fmt::Display for MetalPipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRootSignature(msg) => write!(f, "invalid Metal root signature: {msg}"),
            Self::Unsupported(msg) => write!(f, "unsupported Metal pipeline configuration: {msg}"),
            Self::Compile(msg) => write!(f, "Metal pipeline compilation failed: {msg}"),
        }
    }
}

struct MetalRootSignatureInner {
    flags: D3D12_ROOT_SIGNATURE_FLAGS,
    params: Box<[D3D12_ROOT_PARAMETER1]>,
    _ranges: Vec<Box<[D3D12_DESCRIPTOR_RANGE1]>>,
    samplers: Box<[D3D12_STATIC_SAMPLER_DESC]>,
}

// SAFETY: pointer fields inside `params` address immutable heap-allocated slices
// owned by `MetalRootSignatureInner` that never move or mutate after creation.
unsafe impl Send for MetalRootSignatureInner {}
// SAFETY: inner descriptor range slices are immutable after construction.
unsafe impl Sync for MetalRootSignatureInner {}

/// Parsed root signature and top-level argument buffer layout for Metal.
#[derive(Clone)]
pub(crate) struct MetalRootSignature {
    inner: Arc<MetalRootSignatureInner>,
}

impl std::fmt::Debug for MetalRootSignature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalRootSignature")
            .field("params", &self.inner.params.len())
            .field("static_samplers", &self.inner.samplers.len())
            .finish()
    }
}

impl MetalRootSignature {
    /// Returns `(byte_offset, byte_size)` for each root parameter in top-level
    /// Metal argument-buffer layout order (constants 4-byte aligned, addresses 8-byte aligned).
    pub(crate) fn layout(&self) -> Vec<(u64, u64)> {
        let mut at = 0u64;
        self.inner
            .params
            .iter()
            .map(|p| {
                let (align, size) = if p.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS
                {
                    // SAFETY: `p.ParameterType` selects the `Constants` union field.
                    let n = unsafe { p.Anonymous.Constants.Num32BitValues };
                    (4u64, 4 * u64::from(n))
                } else {
                    (8u64, 8u64)
                };
                at = at.next_multiple_of(align);
                let here = at;
                at += size;
                (here, size)
            })
            .collect()
    }

    /// Top-level argument buffer offset where the static sampler table pointer
    /// is appended, or `None` when the root signature declares no static samplers.
    pub(crate) fn static_sampler_table_offset(&self) -> Option<u64> {
        if self.inner.samplers.is_empty() {
            return None;
        }
        let end = self.layout().last().map_or(0, |&(at, size)| at + size);
        Some(end.next_multiple_of(8))
    }

    /// Total 8-byte-aligned size of the top-level argument buffer for this signature.
    pub(crate) fn args_len(&self) -> u64 {
        let args_end = self.layout().last().map_or(0, |&(at, size)| at + size);
        let sampler_end = self.static_sampler_table_offset().map_or(0, |at| at + 8);
        args_end.max(sampler_end).next_multiple_of(8).max(8)
    }

    fn as_d3d12_desc(&self) -> D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: self.inner.params.len() as u32,
                    pParameters: self.inner.params.as_ptr().cast_mut(),
                    NumStaticSamplers: self.inner.samplers.len() as u32,
                    pStaticSamplers: self.inner.samplers.as_ptr().cast_mut(),
                    Flags: self.inner.flags,
                },
            },
        }
    }
}

type StaticSamplerTable = (u64, u64, Handle, Vec<Handle>);

struct MetalPipelineStateInner {
    wm: &'static Winemetal,
    is_graphics: bool,
    compute_pso: Handle,
    graphics_pso: Handle,
    threads: [u64; 3],
    args: Vec<(u64, u64)>,
    args_len: u64,
    static_samplers: Option<StaticSamplerTable>,
    vertex_fn: Handle,
    fragment_fn: Handle,
    object_fn: Handle,
    #[allow(dead_code)]
    dsso_info: Option<rm::DepthStencilInfo>,
    #[allow(dead_code)]
    topology_type: i32,
    #[allow(dead_code)]
    sample_count: u32,
}

impl Drop for MetalPipelineStateInner {
    fn drop(&mut self) {
        // SAFETY: releasing retained winemetal pipeline, shader, and sampler handles
        // owned by this pipeline state.
        unsafe {
            for h in [
                self.compute_pso,
                self.graphics_pso,
                self.vertex_fn,
                self.fragment_fn,
                self.object_fn,
            ] {
                if h != 0 {
                    (self.wm.NSObject_release)(h);
                }
            }
            if let Some((_, _, table_buf, samplers)) = &self.static_samplers {
                if *table_buf != 0 {
                    (self.wm.NSObject_release)(*table_buf);
                }
                for &sampler in samplers {
                    if sampler != 0 {
                        (self.wm.NSObject_release)(sampler);
                    }
                }
            }
        }
    }
}

/// Compiled compute or graphics pipeline state for [`MetalHost`].
#[derive(Clone)]
pub(crate) struct MetalPipelineState {
    inner: Arc<MetalPipelineStateInner>,
}

impl std::fmt::Debug for MetalPipelineState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalPipelineState")
            .field("is_graphics", &self.inner.is_graphics)
            .field("compute_pso", &self.inner.compute_pso)
            .field("graphics_pso", &self.inner.graphics_pso)
            .field("threads", &self.inner.threads)
            .field("args_len", &self.inner.args_len)
            .finish()
    }
}

fn read_le_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let chunk: [u8; 4] = bytes.get(offset..offset.checked_add(4)?)?.try_into().ok()?;
    Some(u32::from_le_bytes(chunk))
}

fn decode_standard_root_signature(blob: &[u8]) -> Option<Vec<u32>> {
    const VRS1_MAGIC: u32 = u32::from_le_bytes(*b"VRS1");
    let part = if blob.starts_with(b"DXBC") {
        let part_count = read_le_u32(blob, 28)? as usize;
        (0..part_count.min(64)).find_map(|i| {
            let at = read_le_u32(blob, 32 + 4 * i)? as usize;
            if blob.get(at..at + 4)? != b"RTS0" {
                return None;
            }
            let size = read_le_u32(blob, at + 4)? as usize;
            blob.get(at + 8..at + 8 + size)
        })?
    } else {
        blob
    };
    let version = read_le_u32(part, 0)?;
    if !(1..=3).contains(&version) {
        return None;
    }
    let (count, params_at, samplers, samplers_at, flags) = (
        read_le_u32(part, 4)?,
        read_le_u32(part, 8)?,
        read_le_u32(part, 12)?,
        read_le_u32(part, 16)?,
        read_le_u32(part, 20)?,
    );
    let mut words = vec![VRS1_MAGIC, flags, count, samplers];
    for i in 0..count as usize {
        let at = (params_at as usize).checked_add(12 * i)?;
        let kind = read_le_u32(part, at)?;
        let visibility = read_le_u32(part, at + 4)?;
        let payload = read_le_u32(part, at + 8)? as usize;
        words.extend([kind, visibility]);
        match D3D12_ROOT_PARAMETER_TYPE(kind as i32) {
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                let n = read_le_u32(part, payload)?;
                let ranges = read_le_u32(part, payload + 4)? as usize;
                words.push(n);
                for k in 0..n as usize {
                    if version == 1 {
                        let r_at = ranges.checked_add(20 * k)?;
                        words.extend([
                            read_le_u32(part, r_at)?,
                            read_le_u32(part, r_at + 4)?,
                            read_le_u32(part, r_at + 8)?,
                            read_le_u32(part, r_at + 12)?,
                            0,
                            read_le_u32(part, r_at + 16)?,
                        ]);
                    } else {
                        let r_at = ranges.checked_add(24 * k)?;
                        words.extend([
                            read_le_u32(part, r_at)?,
                            read_le_u32(part, r_at + 4)?,
                            read_le_u32(part, r_at + 8)?,
                            read_le_u32(part, r_at + 12)?,
                            read_le_u32(part, r_at + 16)?,
                            read_le_u32(part, r_at + 20)?,
                        ]);
                    }
                }
            }
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                words.extend([
                    read_le_u32(part, payload)?,
                    read_le_u32(part, payload + 4)?,
                    read_le_u32(part, payload + 8)?,
                ]);
            }
            _ => {
                words.extend([
                    read_le_u32(part, payload)?,
                    read_le_u32(part, payload + 4)?,
                    if version == 1 {
                        0
                    } else {
                        read_le_u32(part, payload + 8)?
                    },
                ]);
            }
        }
    }
    let sampler_stride = if version == 3 { 56 } else { 52 };
    for i in 0..samplers as usize {
        let s_at = (samplers_at as usize).checked_add(sampler_stride * i)?;
        for k in 0..13 {
            words.push(read_le_u32(part, s_at + 4 * k)?);
        }
    }
    Some(words)
}

fn parse_root_signature(blob: &[u8]) -> Result<MetalRootSignature, MetalPipelineError> {
    const VRS1_MAGIC: u32 = u32::from_le_bytes(*b"VRS1");
    let words: Vec<u32> = if blob.starts_with(b"VRS1") {
        if !blob.len().is_multiple_of(4) {
            return Err(MetalPipelineError::InvalidRootSignature(
                "unaligned VRS1 root signature blob",
            ));
        }
        blob.as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk))
            .collect()
    } else {
        decode_standard_root_signature(blob).ok_or(MetalPipelineError::InvalidRootSignature(
            "unrecognized DXBC/RTS0 root signature",
        ))?
    };

    let mut it = words.into_iter();
    if it.next() != Some(VRS1_MAGIC) {
        return Err(MetalPipelineError::InvalidRootSignature(
            "bad root signature magic",
        ));
    }
    let flags = D3D12_ROOT_SIGNATURE_FLAGS(it.next().ok_or(
        MetalPipelineError::InvalidRootSignature("truncated root flags"),
    )? as i32);
    let nparams = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
        "truncated param count",
    ))?;
    let nsamplers = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
        "truncated sampler count",
    ))?;

    let mut params = Vec::with_capacity(nparams as usize);
    let mut ranges: Vec<Box<[D3D12_DESCRIPTOR_RANGE1]>> = Vec::new();
    for _ in 0..nparams {
        let kind = D3D12_ROOT_PARAMETER_TYPE(it.next().ok_or(
            MetalPipelineError::InvalidRootSignature("truncated param type"),
        )? as i32);
        let vis = D3D12_SHADER_VISIBILITY(it.next().ok_or(
            MetalPipelineError::InvalidRootSignature("truncated visibility"),
        )? as i32);
        let anon = match kind {
            D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                let count = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
                    "truncated table count",
                ))?;
                let mut table = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    table.push(D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE(it.next().ok_or(
                            MetalPipelineError::InvalidRootSignature("truncated range type"),
                        )? as i32),
                        NumDescriptors: it.next().ok_or(
                            MetalPipelineError::InvalidRootSignature("truncated range count"),
                        )?,
                        BaseShaderRegister: it.next().ok_or(
                            MetalPipelineError::InvalidRootSignature("truncated range register"),
                        )?,
                        RegisterSpace: it.next().ok_or(
                            MetalPipelineError::InvalidRootSignature("truncated range space"),
                        )?,
                        Flags: D3D12_DESCRIPTOR_RANGE_FLAGS(it.next().ok_or(
                            MetalPipelineError::InvalidRootSignature("truncated range flags"),
                        )? as i32),
                        OffsetInDescriptorsFromTableStart: it.next().ok_or(
                            MetalPipelineError::InvalidRootSignature("truncated range offset"),
                        )?,
                    });
                }
                let boxed = table.into_boxed_slice();
                let ptr = boxed.as_ptr().cast_mut();
                ranges.push(boxed);
                D3D12_ROOT_PARAMETER1_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        NumDescriptorRanges: count,
                        pDescriptorRanges: ptr,
                    },
                }
            }
            D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS {
                    ShaderRegister: it.next().ok_or(MetalPipelineError::InvalidRootSignature(
                        "truncated constant register",
                    ))?,
                    RegisterSpace: it.next().ok_or(MetalPipelineError::InvalidRootSignature(
                        "truncated constant space",
                    ))?,
                    Num32BitValues: it.next().ok_or(MetalPipelineError::InvalidRootSignature(
                        "truncated constant count",
                    ))?,
                },
            },
            _ => D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: it.next().ok_or(MetalPipelineError::InvalidRootSignature(
                        "truncated view register",
                    ))?,
                    RegisterSpace: it.next().ok_or(MetalPipelineError::InvalidRootSignature(
                        "truncated view space",
                    ))?,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAGS(it.next().ok_or(
                        MetalPipelineError::InvalidRootSignature("truncated view flags"),
                    )? as i32),
                },
            },
        };
        params.push(D3D12_ROOT_PARAMETER1 {
            ParameterType: kind,
            Anonymous: anon,
            ShaderVisibility: vis,
        });
    }

    let mut samplers = Vec::with_capacity(nsamplers as usize);
    for _ in 0..nsamplers {
        let filter = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler filter",
        ))?;
        let address_u = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler U",
        ))?;
        let address_v = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler V",
        ))?;
        let address_w = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler W",
        ))?;
        let mip_lod_bias = f32::from_bits(it.next().ok_or(
            MetalPipelineError::InvalidRootSignature("truncated sampler bias"),
        )?);
        let max_anisotropy = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler aniso",
        ))?;
        let comparison_func = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler cmp",
        ))?;
        let border_color = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler border",
        ))?;
        let min_lod = f32::from_bits(it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler min lod",
        ))?);
        let max_lod = f32::from_bits(it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler max lod",
        ))?);
        let shader_register = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler reg",
        ))?;
        let register_space = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler space",
        ))?;
        let shader_visibility = it.next().ok_or(MetalPipelineError::InvalidRootSignature(
            "truncated sampler vis",
        ))?;
        samplers.push(D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER(filter as i32),
            AddressU: D3D12_TEXTURE_ADDRESS_MODE(address_u as i32),
            AddressV: D3D12_TEXTURE_ADDRESS_MODE(address_v as i32),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE(address_w as i32),
            MipLODBias: mip_lod_bias,
            MaxAnisotropy: max_anisotropy,
            ComparisonFunc: D3D12_COMPARISON_FUNC(comparison_func as i32),
            BorderColor: D3D12_STATIC_BORDER_COLOR(border_color as i32),
            MinLOD: min_lod,
            MaxLOD: max_lod,
            ShaderRegister: shader_register,
            RegisterSpace: register_space,
            ShaderVisibility: D3D12_SHADER_VISIBILITY(shader_visibility as i32),
        });
    }

    Ok(MetalRootSignature {
        inner: Arc::new(MetalRootSignatureInner {
            flags,
            params: params.into_boxed_slice(),
            _ranges: ranges,
            samplers: samplers.into_boxed_slice(),
        }),
    })
}

fn pack_argument_buffer(
    cpu: *mut u8,
    len: u64,
    pipeline: &MetalPipelineState,
    roots: &BTreeMap<u32, MetalRootArg>,
    mut lookup_buffer: impl FnMut(u64) -> Option<Handle>,
    used: &mut Vec<(Handle, u32)>,
) {
    if cpu.is_null() || len == 0 {
        return;
    }
    // SAFETY: `cpu` points to a newly allocated shared Metal buffer of `len` bytes.
    unsafe { std::ptr::write_bytes(cpu, 0, len as usize) };
    if let Some((offset, va, table_buf, _)) = &pipeline.inner.static_samplers
        && offset + 8 <= len
    {
        // SAFETY: `offset + 8 <= len` guarantees write fits within the argument buffer.
        unsafe { cpu.add(*offset as usize).cast::<u64>().write_unaligned(*va) };
        if *table_buf != 0 {
            used.push((*table_buf, USAGE_READ));
        }
    }
    for (&slot, arg) in roots {
        let Some(&(offset, size)) = pipeline.inner.args.get(slot as usize) else {
            continue;
        };
        if offset + size > len {
            continue;
        }
        match arg {
            MetalRootArg::Constants(words) => {
                let n = words.len().min(size as usize / 4);
                if n > 0 {
                    // SAFETY: `offset + n * 4 <= offset + size <= len` fits inside `cpu`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            words.as_ptr().cast::<u8>(),
                            cpu.add(offset as usize),
                            n * 4,
                        );
                    }
                }
            }
            MetalRootArg::GpuAddress(va) => {
                if size >= 8 {
                    // SAFETY: `offset + 8 <= offset + size <= len` fits inside `cpu`.
                    unsafe { cpu.add(offset as usize).cast::<u64>().write_unaligned(*va) };
                    if let Some(handle) = lookup_buffer(*va) {
                        used.push((handle, USAGE_READ | USAGE_WRITE));
                    }
                }
            }
        }
    }
}

fn static_sampler_to_desc(sampler: &D3D12_STATIC_SAMPLER_DESC) -> SamplerDesc {
    let border_color = match sampler.BorderColor.0 {
        0 => [0.0, 0.0, 0.0, 0.0],
        1 => [0.0, 0.0, 0.0, 1.0],
        _ => [1.0, 1.0, 1.0, 1.0],
    };
    SamplerDesc {
        filter: sampler.Filter.0,
        address_u: sampler.AddressU.0,
        address_v: sampler.AddressV.0,
        address_w: sampler.AddressW.0,
        mip_lod_bias: sampler.MipLODBias,
        max_anisotropy: sampler.MaxAnisotropy,
        comparison_func: sampler.ComparisonFunc.0,
        border_color,
        min_lod: sampler.MinLOD,
        max_lod: sampler.MaxLOD,
    }
}

fn metal_blend_factor(factor: i32, alpha: bool) -> u32 {
    // MTLBlendFactor: 0=Zero, 1=One, 2=SrcColor, 3=1-SrcColor, 4=SrcAlpha,
    // 5=1-SrcAlpha, 6=DstColor, 7=1-DstColor, 8=DstAlpha, 9=1-DstAlpha,
    // 10=SrcAlphaSaturated, 11=BlendColor, 12=1-BlendColor, 13=BlendAlpha, 14=1-BlendAlpha,
    // 15=Source1Color, 16=1-Source1Color, 17=Source1Alpha, 18=1-Source1Alpha.
    match factor {
        1 => 0,
        2 => 1,
        3 => {
            if alpha {
                4
            } else {
                2
            }
        }
        4 => {
            if alpha {
                5
            } else {
                3
            }
        }
        5 => 4,
        6 => 5,
        7 => 8,
        8 => 9,
        9 => {
            if alpha {
                8
            } else {
                6
            }
        }
        10 => {
            if alpha {
                9
            } else {
                7
            }
        }
        11 => 10,
        14 => {
            if alpha {
                13
            } else {
                11
            }
        }
        15 => {
            if alpha {
                14
            } else {
                12
            }
        }
        16 => 15,
        17 => 16,
        18 => 17,
        19 => 18,
        _ => 1,
    }
}

fn metal_blend_op(op: i32) -> u32 {
    // MTLBlendOperation: 0=Add, 1=Subtract, 2=ReverseSubtract, 3=Min, 4=Max.
    match op {
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        _ => 0,
    }
}

fn metal_color_mask(write_mask: u8) -> u32 {
    let mut out = 0u32;
    if write_mask & 1 != 0 {
        out |= 8; // Red
    }
    if write_mask & 2 != 0 {
        out |= 4; // Green
    }
    if write_mask & 4 != 0 {
        out |= 2; // Blue
    }
    if write_mask & 8 != 0 {
        out |= 1; // Alpha
    }
    out
}

fn metal_compare_function(func: i32) -> u8 {
    // D3D12_COMPARISON_FUNC 1..=8 -> MTLCompareFunction 0..=7.
    (func - 1).clamp(0, 7) as u8
}

fn metal_stencil_op(op: i32) -> u8 {
    // D3D12_STENCIL_OP 1..=8 -> MTLStencilOperation 0..=7.
    (op - 1).clamp(0, 7) as u8
}

fn metal_topology_class(topology_type: i32) -> u32 {
    // D3D12_PRIMITIVE_TOPOLOGY_TYPE: 1=Point, 2=Line, 3=Triangle, 4=Patch.
    match topology_type {
        1 => 1,
        2 => 2,
        3 => 3,
        _ => 0,
    }
}

fn metal_vertex_format(dxgi_format: u32) -> u32 {
    // MTLVertexFormat constants matching D3D12 input elements.
    match dxgi_format {
        2 => 31,  // R32G32B32A32_FLOAT -> Float4
        3 => 36,  // R32G32B32A32_UINT -> UInt4
        4 => 40,  // R32G32B32A32_SINT -> Int4
        6 => 30,  // R32G32B32_FLOAT -> Float3
        7 => 35,  // R32G32B32_UINT -> UInt3
        8 => 39,  // R32G32B32_SINT -> Int3
        10 => 22, // R16G16B16A16_FLOAT -> Half4
        11 => 10, // R16G16B16A16_UNORM -> UShort4Normalized
        12 => 18, // R16G16B16A16_UINT -> UShort4
        16 => 29, // R32G32_FLOAT -> Float2
        17 => 34, // R32G32_UINT -> UInt2
        18 => 38, // R32G32_SINT -> Int2
        24 => 44, // R10G10B10A2_UNORM -> UInt1010102Normalized
        28 => 4,  // R8G8B8A8_UNORM -> UChar4Normalized
        30 => 1,  // R8G8B8A8_UINT -> UChar4
        35 => 20, // R16G16_FLOAT -> Half2
        36 => 8,  // R16G16_UNORM -> UShort2Normalized
        41 => 28, // R32_FLOAT -> Float
        42 => 33, // R32_UINT -> UInt
        43 => 37, // R32_SINT -> Int
        _ => 31,
    }
}

fn build_depth_stencil_info(desc: &GraphicsPipelineDesc<'_>) -> rm::DepthStencilInfo {
    let stencil_face = |face: crate::backend::StencilOpDesc, enabled: bool| -> rm::StencilInfo {
        if !enabled {
            return rm::StencilInfo::default();
        }
        rm::StencilInfo {
            stencil_fail_op: metal_stencil_op(face.fail_op),
            depth_fail_op: metal_stencil_op(face.depth_fail_op),
            depth_stencil_pass_op: metal_stencil_op(face.pass_op),
            stencil_compare_function: metal_compare_function(face.func),
            read_mask: desc.depth_stencil.stencil_read_mask,
            write_mask: desc.depth_stencil.stencil_write_mask,
            enabled: true,
        }
    };
    rm::DepthStencilInfo {
        depth_compare_function: if desc.depth_stencil.depth_enable {
            metal_compare_function(desc.depth_stencil.depth_func)
        } else {
            7 // Always
        },
        depth_write_enabled: desc.depth_stencil.depth_enable
            && desc.depth_stencil.depth_write_mask != 0,
        front_stencil: stencil_face(
            desc.depth_stencil.front_face,
            desc.depth_stencil.stencil_enable,
        ),
        back_stencil: stencil_face(
            desc.depth_stencil.back_face,
            desc.depth_stencil.stencil_enable,
        ),
    }
}

fn metal_primitive_type(topology: u32) -> Option<u8> {
    // D3D_PRIMITIVE_TOPOLOGY: 1=PointList, 2=LineList, 3=LineStrip, 4=TriangleList, 5=TriangleStrip.
    match topology {
        1 => Some(0),
        2 => Some(1),
        3 => Some(2),
        4 => Some(3),
        5 => Some(4),
        _ => None,
    }
}

fn build_draw_render_pass_info(draw: &MetalDrawOp) -> RenderPassInfo {
    let mut info = RenderPassInfo::default();
    let mut width = 0u32;
    let mut height = 0u32;
    for (slot, rtv) in draw.rtvs.iter().take(8).enumerate() {
        if rtv.texture == 0 {
            continue;
        }
        if width == 0 {
            width = rtv.width;
            height = rtv.height;
        }
        info.colors[slot] = ColorAttachment {
            texture: rtv.texture,
            load_action: rm::LOAD,
            store_action: rm::STORE,
            level: rtv.level,
            slice: rtv.slice,
            depth_plane: rtv.depth_plane,
            ..Default::default()
        };
    }
    if let Some(dsv) = draw.dsv
        && dsv.texture != 0
    {
        if width == 0 {
            width = dsv.width;
            height = dsv.height;
        }
        info.depth = DepthAttachment {
            texture: dsv.texture,
            load_action: rm::LOAD,
            store_action: rm::STORE,
            level: dsv.level,
            slice: dsv.slice,
            depth_plane: dsv.depth_plane,
            clear_depth: 1.0,
        };
        if dsv.has_stencil {
            info.stencil = StencilAttachment {
                texture: dsv.texture,
                load_action: rm::LOAD,
                store_action: rm::STORE,
                level: dsv.level,
                slice: dsv.slice,
                depth_plane: dsv.depth_plane,
                clear_stencil: 0,
            };
        }
    }
    info.render_target_width = width;
    info.render_target_height = height;
    info.default_raster_sample_count = draw.pipeline.inner.sample_count.min(255) as u8;
    info
}

/// A render-target view pointing at a [`MetalTexture`] subresource.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MetalRenderTargetView {
    pub(crate) texture: Handle,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) level: u16,
    pub(crate) slice: u16,
    pub(crate) depth_plane: u32,
}

/// A depth-stencil view pointing at a [`MetalTexture`] subresource.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MetalDepthStencilView {
    pub(crate) texture: Handle,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) level: u16,
    pub(crate) slice: u16,
    pub(crate) depth_plane: u32,
    pub(crate) has_stencil: bool,
}

/// A shader-visible GPU descriptor location in a Metal descriptor heap.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct MetalGpuDescriptor {
    pub(crate) gpu_va: u64,
    pub(crate) size: u64,
}

/// A host Metal texture wrapping an `MTLTexture` handle.
#[allow(dead_code)]
pub(crate) struct MetalTexture {
    wm: &'static Winemetal,
    pub(crate) handle: Handle,
    pub(crate) gpu_resource_id: u64,
    pub(crate) pixel_format: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) mip_levels: u32,
    pub(crate) array_length: u32,
}

impl std::fmt::Debug for MetalTexture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalTexture")
            .field("handle", &self.handle)
            .field("gpu_resource_id", &self.gpu_resource_id)
            .field("pixel_format", &self.pixel_format)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("depth", &self.depth)
            .field("mip_levels", &self.mip_levels)
            .field("array_length", &self.array_length)
            .finish()
    }
}

impl Drop for MetalTexture {
    fn drop(&mut self) {
        if self.handle != 0 {
            // SAFETY: releasing our winemetal texture handle.
            unsafe { (self.wm.NSObject_release)(self.handle) };
        }
    }
}

// SAFETY: winemetal texture handles are safe to send between threads.
unsafe impl Send for MetalTexture {}
// SAFETY: winemetal texture handles are safe to share between threads.
unsafe impl Sync for MetalTexture {}

impl MetalTexture {
    fn subresource(&self, index: u32) -> (u32, u32) {
        let mips = self.mip_levels.max(1);
        (index % mips, index / mips)
    }

    fn mip_size(&self, level: u32) -> Size {
        Size {
            width: u64::from((self.width >> level).max(1)),
            height: u64::from((self.height >> level).max(1)),
            depth: u64::from((self.depth >> level).max(1)),
        }
    }

    /// Creates a [`MetalRenderTargetView`] for subresource `index`.
    #[allow(dead_code)]
    pub(crate) fn rtv(&self, index: u32) -> MetalRenderTargetView {
        let (level, slice) = self.subresource(index);
        MetalRenderTargetView {
            texture: self.handle,
            width: (self.width >> level).max(1),
            height: (self.height >> level).max(1),
            level: level as u16,
            slice: slice as u16,
            depth_plane: 0,
        }
    }

    /// Creates a [`MetalDepthStencilView`] for subresource `index`.
    #[allow(dead_code)]
    pub(crate) fn dsv(&self, index: u32) -> MetalDepthStencilView {
        let (level, slice) = self.subresource(index);
        let has_stencil = matches!(self.pixel_format, 255 | 260);
        MetalDepthStencilView {
            texture: self.handle,
            width: (self.width >> level).max(1),
            height: (self.height >> level).max(1),
            level: level as u16,
            slice: slice as u16,
            depth_plane: 0,
            has_stencil,
        }
    }
}

/// A host resource usable by [`HostTextures`] (buffer footprint or Metal texture).
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) enum MetalResource {
    Buffer(MetalBuffer),
    Texture(MetalTexture),
}

impl From<MetalBuffer> for MetalResource {
    fn from(buffer: MetalBuffer) -> Self {
        Self::Buffer(buffer)
    }
}

impl From<MetalTexture> for MetalResource {
    fn from(texture: MetalTexture) -> Self {
        Self::Texture(texture)
    }
}

/// A CPU-addressable descriptor slot inside a [`MetalDescriptorHeap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct MetalCpuDescriptor {
    pub(crate) ptr: usize,
}

/// A Metal argument-buffer descriptor heap backing [`HostDescriptors`].
#[allow(dead_code)]
#[derive(Debug)]
pub(crate) struct MetalDescriptorHeap {
    pub(crate) kind: DescriptorHeapKind,
    pub(crate) count: u32,
    pub(crate) buffer: MetalBuffer,
}

#[allow(dead_code)]
impl MetalDescriptorHeap {
    /// CPU descriptor handle for `slot` (`None` ptr when out of bounds).
    pub(crate) fn cpu_handle(&self, slot: u32) -> MetalCpuDescriptor {
        if slot >= self.count || self.buffer.cpu_ptr.is_null() {
            return MetalCpuDescriptor { ptr: 0 };
        }
        MetalCpuDescriptor {
            ptr: self.buffer.cpu_ptr as usize + slot as usize * size_of::<DescriptorEntry>(),
        }
    }

    /// Shader-visible GPU descriptor handle for `slot` (`None` when out of bounds).
    pub(crate) fn gpu_handle(&self, slot: u32) -> Option<MetalGpuDescriptor> {
        if slot >= self.count || self.buffer.gpu_address == 0 {
            return None;
        }
        let stride = size_of::<DescriptorEntry>() as u64;
        Some(MetalGpuDescriptor {
            gpu_va: self.buffer.gpu_address + u64::from(slot) * stride,
            size: stride,
        })
    }

    /// Reads the converter descriptor entry stored at `slot`.
    pub(crate) fn read_slot(&self, slot: u32) -> Option<DescriptorEntry> {
        let handle = self.cpu_handle(slot);
        (handle.ptr != 0).then(|| read_descriptor_entry(handle))
    }
}

#[allow(dead_code)]
struct MetalPresenter {
    view: Handle,
    layer: Handle,
    hwnd: isize,
}

/// The Metal host GPU backend.
pub(crate) struct MetalHost {
    pub(crate) wm: &'static Winemetal,
    pub(crate) device: Handle,
    pub(crate) queue: Handle,
    backend: BackendKind,
    samplers: Mutex<Vec<Handle>>,
    buffer_vas: BufferVaRegistry,
    presenter: Mutex<Option<MetalPresenter>>,
}

impl MetalHost {
    /// Attempts to initialize the Metal host backend via `winemetal.dll`.
    /// Returns `None` if `winemetal` is unavailable (e.g. on Windows without Wine,
    /// or on Wine without DXMT winemetal).
    pub(crate) fn new() -> Option<Self> {
        let wm = Winemetal::get()?;
        let device = wm.default_device()?;
        // SAFETY: winemetal call creating a new command queue on our retained device.
        let queue = unsafe { (wm.MTLDevice_newCommandQueue)(device, 16) };
        if queue == 0 {
            // SAFETY: releasing device handle if queue creation failed.
            unsafe { (wm.NSObject_release)(device) };
            return None;
        }
        Some(MetalHost {
            wm,
            device,
            queue,
            backend: BackendKind::Metal,
            samplers: Mutex::new(Vec::new()),
            buffer_vas: Arc::new(Mutex::new(HashMap::new())),
            presenter: Mutex::new(None),
        })
    }

    /// Registers a live Metal buffer's `[gpu_address, gpu_address + size)` range.
    fn register_buffer(&self, handle: Handle, gpu_address: u64, size: u64) {
        if handle != 0 && gpu_address != 0 {
            self.buffer_vas
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(handle, (gpu_address, gpu_address.saturating_add(size)));
        }
    }

    /// Finds the live buffer [`Handle`] and byte offset containing `gpu_address`, if registered.
    fn lookup_buffer_span(&self, gpu_address: u64) -> Option<(Handle, u64)> {
        if gpu_address == 0 {
            return None;
        }
        let guard = self.buffer_vas.lock().unwrap_or_else(|e| e.into_inner());
        // `then`, not `then_some`: the offset is worked out only for the
        // span that holds the address (below a span's start it overflows).
        guard.iter().find_map(|(&handle, &(start, end))| {
            (gpu_address >= start && gpu_address < end).then(|| (handle, gpu_address - start))
        })
    }

    /// Finds the live buffer [`Handle`] containing `gpu_address`, if registered.
    fn lookup_buffer(&self, gpu_address: u64) -> Option<Handle> {
        self.lookup_buffer_span(gpu_address)
            .map(|(handle, _)| handle)
    }

    /// Allocates a host Metal buffer reusing [`Winemetal::new_buffer`].
    fn alloc_buffer(&self, size: u64, options: u64) -> Option<MetalBuffer> {
        let len = size.max(1);
        let (handle, gpu_address, cpu_ptr) = self.wm.new_buffer(self.device, len, options)?;
        self.register_buffer(handle, gpu_address, len);
        Some(MetalBuffer {
            wm: self.wm,
            handle,
            gpu_address,
            size: len,
            cpu_ptr,
            registry: Some(Arc::clone(&self.buffer_vas)),
        })
    }

    /// Creates a GPU-private 2D Metal texture for `dxgi_format` with `usage`.
    #[allow(dead_code)]
    fn create_texture_2d(
        &self,
        dxgi_format: u32,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_length: u32,
        usage: u32,
    ) -> Option<MetalTexture> {
        let pixel_format = metal_pixel_format(dxgi_format)?;
        let width = width.max(1);
        let height = height.max(1);
        let mip_levels = mip_levels.max(1);
        let array_length = array_length.max(1);
        let kind = if array_length > 1 {
            texture_type::D2_ARRAY
        } else {
            texture_type::D2
        };
        let mut info = TextureInfo {
            pixel_format,
            width,
            height,
            depth: 1,
            array_length,
            bits: TextureInfo::bits(kind, mip_levels, 1, usage),
            options: STORAGE_PRIVATE,
            ..Default::default()
        };
        // SAFETY: `info` is stack-pinned for the synchronous winemetal call.
        let handle = unsafe { (self.wm.MTLDevice_newTexture)(self.device, &mut info) };
        (handle != 0).then_some(MetalTexture {
            wm: self.wm,
            handle,
            gpu_resource_id: info.gpu_resource_id,
            pixel_format,
            width,
            height,
            depth: 1,
            mip_levels,
            array_length,
        })
    }

    /// Creates a GPU-private 2D Metal texture for `dxgi_format`.
    #[allow(dead_code)]
    pub(crate) fn texture_2d(
        &self,
        dxgi_format: u32,
        width: u32,
        height: u32,
        mip_levels: u32,
        array_length: u32,
    ) -> Option<MetalTexture> {
        self.create_texture_2d(
            dxgi_format,
            width,
            height,
            mip_levels,
            array_length,
            texture_usage::SHADER_READ | texture_usage::SHADER_WRITE,
        )
    }

    /// Creates a GPU-private 2D render-target / depth-stencil Metal texture.
    #[allow(dead_code)]
    pub(crate) fn render_target_2d(
        &self,
        dxgi_format: u32,
        width: u32,
        height: u32,
    ) -> Option<MetalTexture> {
        self.create_texture_2d(
            dxgi_format,
            width,
            height,
            1,
            1,
            texture_usage::RENDER_TARGET | texture_usage::SHADER_READ,
        )
    }
}

impl Drop for MetalHost {
    fn drop(&mut self) {
        if let Some(pres) = self
            .presenter
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            && pres.view != 0
            && let Some(present_api) = Present::get()
        {
            // SAFETY: releasing the Metal view owned by this host.
            unsafe { (present_api.ReleaseMetalView)(pres.view) };
        }
        let samplers = std::mem::take(self.samplers.get_mut().unwrap_or_else(|e| e.into_inner()));
        // SAFETY: releasing retained sampler, queue, and device handles owned by this host.
        unsafe {
            for sampler in samplers {
                if sampler != 0 {
                    (self.wm.NSObject_release)(sampler);
                }
            }
            if self.queue != 0 {
                (self.wm.NSObject_release)(self.queue);
            }
            if self.device != 0 {
                (self.wm.NSObject_release)(self.device);
            }
        }
    }
}

// SAFETY: Metal device and queue handles in winemetal are safe to send between threads.
unsafe impl Send for MetalHost {}
// SAFETY: Metal device and queue handles in winemetal are safe to share between threads.
unsafe impl Sync for MetalHost {}

impl HostBackend for MetalHost {
    fn kind(&self) -> BackendKind {
        self.backend
    }
}

impl HostGpu for MetalHost {
    type List = MetalList;
    type Error = &'static str;
    type Quiet<'a>
        = MetalQuiet<'a>
    where
        Self: 'a;

    fn mesh_support(&self) -> MeshSupport {
        // Apple Silicon Metal 3 (Family 7+) supports mesh & object shaders
        // and full SM 6.6 equivalent through the Metal Shader Converter.
        MeshSupport {
            mesh_shaders: Some(true),
            shader_model_6_6: Some(true),
        }
    }

    fn wave32(&self) -> bool {
        // Apple Silicon GPUs execute in SIMDgroups of 32 threads.
        true
    }

    fn heap_atomics64(&self) -> bool {
        // Apple Silicon GPUs support 64-bit atomics in device memory.
        true
    }

    fn new_list(&self) -> Result<Self::List, Self::Error> {
        Ok(MetalList::new(self.wm))
    }

    fn quiet(&self) -> Option<Self::Quiet<'_>> {
        Some(MetalQuiet { _host: self })
    }

    fn execute(&self, runs: &[&Self::List]) {
        let mut all_ops = Vec::new();
        for run in runs {
            let state = run.state.lock().unwrap_or_else(|e| e.into_inner());
            if !state.ops.is_empty() {
                all_ops.extend(state.ops.iter().cloned());
            }
        }
        if all_ops.is_empty() {
            return;
        }

        // SAFETY: winemetal calls on our live queue and retained buffer handles; the
        // autorelease pool spans command buffer/encoder creation and status inspection.
        unsafe {
            let pool = (self.wm.NSAutoreleasePool_alloc_init)();
            let cmdbuf = (self.wm.MTLCommandQueue_commandBuffer)(self.queue);
            if cmdbuf != 0 {
                let flush_blit = |chain: &mut Chain| {
                    if let Some(first) = chain.link() {
                        let enc = (self.wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
                        if enc != 0 {
                            (self.wm.MTLBlitCommandEncoder_encodeCommands)(enc, first);
                            (self.wm.MTLCommandEncoder_endEncoding)(enc);
                        }
                    }
                    *chain = Chain::default();
                };

                let mut blit_chain = Chain::default();
                let mut transient_buffers: Vec<Handle> = Vec::new();
                for op in all_ops {
                    match op {
                        MetalOp::CopyBuffer {
                            src,
                            src_offset,
                            dst,
                            dst_offset,
                            bytes,
                        } => {
                            blit_chain.push(CmdCopyBuffer {
                                base: CmdBase::new(blit::COPY_BUFFER_TO_BUFFER),
                                src,
                                src_offset,
                                dst,
                                dst_offset,
                                length: bytes,
                            });
                        }
                        MetalOp::CopyBufferToTexture {
                            src,
                            src_offset,
                            bytes_per_row,
                            bytes_per_image,
                            size,
                            dst,
                            slice,
                            level,
                            origin,
                        } => {
                            blit_chain.push(CmdCopyBufferToTexture {
                                base: CmdBase::new(blit::COPY_BUFFER_TO_TEXTURE),
                                src,
                                src_offset,
                                bytes_per_row,
                                bytes_per_image,
                                size,
                                dst,
                                slice,
                                level,
                                origin,
                            });
                        }
                        MetalOp::CopyTextureToBuffer {
                            src,
                            slice,
                            level,
                            origin,
                            size,
                            dst,
                            offset,
                            bytes_per_row,
                            bytes_per_image,
                        } => {
                            blit_chain.push(CmdCopyTextureToBuffer {
                                base: CmdBase::new(blit::COPY_TEXTURE_TO_BUFFER),
                                src,
                                slice,
                                level,
                                origin,
                                size,
                                dst,
                                offset,
                                bytes_per_row,
                                bytes_per_image,
                            });
                        }
                        MetalOp::CopyTextureToTexture {
                            src,
                            src_slice,
                            src_level,
                            src_origin,
                            src_size,
                            dst,
                            dst_slice,
                            dst_level,
                            dst_origin,
                        } => {
                            blit_chain.push(CmdCopyTextureToTexture {
                                base: CmdBase::new(blit::COPY_TEXTURE_TO_TEXTURE),
                                src,
                                src_slice,
                                src_level,
                                src_origin,
                                src_size,
                                dst,
                                dst_slice,
                                dst_level,
                                dst_origin,
                            });
                        }
                        MetalOp::FillBuffer {
                            buffer,
                            offset,
                            length,
                            value,
                        } => {
                            blit_chain.push(CmdFillBuffer {
                                base: CmdBase::new(blit::FILL_BUFFER),
                                buffer,
                                offset,
                                length,
                                value,
                            });
                        }
                        MetalOp::RenderPassClear { mut info, .. } => {
                            flush_blit(&mut blit_chain);
                            let enc = (self.wm.MTLCommandBuffer_renderCommandEncoder)(
                                cmdbuf,
                                info.as_mut(),
                            );
                            if enc != 0 {
                                (self.wm.MTLCommandEncoder_endEncoding)(enc);
                            }
                        }
                        MetalOp::MemoryBarrier { scope: mask } => {
                            flush_blit(&mut blit_chain);
                            let enc =
                                (self.wm.MTLCommandBuffer_computeCommandEncoder)(cmdbuf, false);
                            if enc != 0 {
                                let barrier = CmdMemoryBarrier {
                                    base: CmdBase::new(compute::MEMORY_BARRIER),
                                    scope: mask,
                                };
                                (self.wm.MTLComputeCommandEncoder_encodeCommands)(
                                    enc,
                                    &barrier.base,
                                );
                                (self.wm.MTLCommandEncoder_endEncoding)(enc);
                            }
                        }
                        MetalOp::Dispatch {
                            pipeline,
                            roots,
                            resource_heap,
                            sampler_heap,
                            groups,
                            indirect,
                        } => {
                            flush_blit(&mut blit_chain);
                            if pipeline.inner.compute_pso == 0 {
                                continue;
                            }
                            let arg_len = pipeline.inner.args_len.max(16);
                            let Some((arg_buf, _arg_va, arg_cpu)) =
                                self.wm.new_buffer(self.device, arg_len, STORAGE_SHARED)
                            else {
                                continue;
                            };
                            transient_buffers.push(arg_buf);
                            let mut used = Vec::new();
                            pack_argument_buffer(
                                arg_cpu,
                                arg_len,
                                &pipeline,
                                &roots,
                                |va| self.lookup_buffer(va),
                                &mut used,
                            );
                            let enc =
                                (self.wm.MTLCommandBuffer_computeCommandEncoder)(cmdbuf, false);
                            if enc != 0 {
                                let mut chain = Chain::default();
                                chain.push(CmdSetPso {
                                    base: CmdBase::new(compute::SET_PSO),
                                    pso: pipeline.inner.compute_pso,
                                    threadgroup_size: Size {
                                        width: pipeline.inner.threads[0].max(1),
                                        height: pipeline.inner.threads[1].max(1),
                                        depth: pipeline.inner.threads[2].max(1),
                                    },
                                });
                                chain.push(CmdSetBuffer {
                                    base: CmdBase::new(compute::SET_BUFFER),
                                    buffer: arg_buf,
                                    offset: 0,
                                    index: bind::ARGUMENT_BUFFER,
                                });
                                if resource_heap != 0 {
                                    chain.push(CmdSetBuffer {
                                        base: CmdBase::new(compute::SET_BUFFER),
                                        buffer: resource_heap,
                                        offset: 0,
                                        index: bind::RESOURCE_HEAP,
                                    });
                                    chain.push(CmdUseResource {
                                        base: CmdBase::new(compute::USE_RESOURCE),
                                        resource: resource_heap,
                                        usage: USAGE_READ,
                                    });
                                }
                                if sampler_heap != 0 {
                                    chain.push(CmdSetBuffer {
                                        base: CmdBase::new(compute::SET_BUFFER),
                                        buffer: sampler_heap,
                                        offset: 0,
                                        index: bind::SAMPLER_HEAP,
                                    });
                                    chain.push(CmdUseResource {
                                        base: CmdBase::new(compute::USE_RESOURCE),
                                        resource: sampler_heap,
                                        usage: USAGE_READ,
                                    });
                                }
                                for (res, usage) in used {
                                    chain.push(CmdUseResource {
                                        base: CmdBase::new(compute::USE_RESOURCE),
                                        resource: res,
                                        usage,
                                    });
                                }
                                match indirect {
                                    Some((buffer, offset)) => chain.push(CmdDispatchIndirect {
                                        base: CmdBase::new(compute::DISPATCH_INDIRECT),
                                        buffer,
                                        offset,
                                    }),
                                    None => chain.push(CmdDispatch {
                                        base: CmdBase::new(compute::DISPATCH),
                                        size: Size {
                                            width: u64::from(groups[0]),
                                            height: u64::from(groups[1]),
                                            depth: u64::from(groups[2]),
                                        },
                                    }),
                                }
                                if let Some(first) = chain.link() {
                                    (self.wm.MTLComputeCommandEncoder_encodeCommands)(enc, first);
                                }
                                (self.wm.MTLCommandEncoder_endEncoding)(enc);
                            }
                        }
                        MetalOp::Draw(draw) => {
                            flush_blit(&mut blit_chain);
                            if draw.pipeline.inner.graphics_pso == 0 {
                                continue;
                            }
                            let arg_len = draw.pipeline.inner.args_len.max(16);
                            let Some((arg_buf, _arg_va, arg_cpu)) =
                                self.wm.new_buffer(self.device, arg_len, STORAGE_SHARED)
                            else {
                                continue;
                            };
                            transient_buffers.push(arg_buf);
                            let Some((params_buf, _params_va, params_cpu)) =
                                self.wm.new_buffer(self.device, 512, STORAGE_SHARED)
                            else {
                                continue;
                            };
                            transient_buffers.push(params_buf);

                            let mut used = Vec::new();
                            pack_argument_buffer(
                                arg_cpu,
                                arg_len,
                                &draw.pipeline,
                                &draw.roots,
                                |va| self.lookup_buffer(va),
                                &mut used,
                            );

                            let (words, index_type, indirect_override) = match &draw.kind {
                                MetalDrawKind::Draw {
                                    vertex_count,
                                    instance_count,
                                    start_vertex,
                                    start_instance,
                                } => (
                                    [
                                        *vertex_count,
                                        *instance_count,
                                        *start_vertex,
                                        *start_instance,
                                        0,
                                    ],
                                    0u16,
                                    None,
                                ),
                                MetalDrawKind::DrawIndexed {
                                    index_count,
                                    instance_count,
                                    start_index,
                                    base_vertex,
                                    start_instance,
                                } => {
                                    let wide = draw.index_buffer.is_some_and(|ib| ib.format == 42); // R32_UINT
                                    (
                                        [
                                            *index_count,
                                            *instance_count,
                                            *start_index,
                                            *base_vertex as u32,
                                            *start_instance,
                                        ],
                                        if wide { 2 } else { 1 },
                                        None,
                                    )
                                }
                                MetalDrawKind::DrawMesh { .. } => ([0; 5], 0, None),
                                MetalDrawKind::Indirect { buffer, offset, .. } => {
                                    let wide = draw.index_buffer.is_some_and(|ib| ib.format == 42);
                                    ([0; 5], if wide { 2 } else { 1 }, Some((*buffer, *offset)))
                                }
                            };
                            std::ptr::copy_nonoverlapping(
                                words.as_ptr().cast::<u8>(),
                                params_cpu,
                                20,
                            );
                            params_cpu.add(256).cast::<u16>().write(index_type);

                            let mut pass_info = build_draw_render_pass_info(&draw);
                            let enc = (self.wm.MTLCommandBuffer_renderCommandEncoder)(
                                cmdbuf,
                                &mut pass_info,
                            );
                            if enc == 0 {
                                continue;
                            }

                            let mut dsso = 0;
                            if let Some(info) = &draw.pipeline.inner.dsso_info {
                                let mut ds_copy = *info;
                                dsso = (self.wm.MTLDevice_newDepthStencilState)(
                                    self.device,
                                    &mut ds_copy,
                                );
                            }

                            let mut chain = Chain::default();
                            chain.push(rm::SetPso {
                                base: CmdBase::new(rm::cmd::SET_PSO),
                                pso: draw.pipeline.inner.graphics_pso,
                            });
                            if dsso != 0 {
                                chain.push(rm::SetDsso {
                                    base: CmdBase::new(rm::cmd::SET_DSSO),
                                    dsso,
                                    stencil_ref: draw.stencil_ref.min(u32::from(u8::MAX)) as u8,
                                });
                            }
                            chain.push(rm::SetBlendColor {
                                base: CmdBase::new(rm::cmd::SET_BLEND_FACTOR_AND_STENCIL_REF),
                                red: draw.blend_factor[0],
                                green: draw.blend_factor[1],
                                blue: draw.blend_factor[2],
                                alpha: draw.blend_factor[3],
                                stencil_ref: draw.stencil_ref.min(u32::from(u8::MAX)) as u8,
                            });

                            if !draw.viewports.is_empty() {
                                let vps: Vec<rm::Viewport> = draw
                                    .viewports
                                    .iter()
                                    .map(|v| rm::Viewport {
                                        origin_x: f64::from(v.top_left_x),
                                        origin_y: f64::from(v.top_left_y),
                                        width: f64::from(v.width.max(0.0)),
                                        height: f64::from(v.height.max(0.0)),
                                        znear: f64::from(v.min_depth),
                                        zfar: f64::from(v.max_depth),
                                    })
                                    .collect();
                                let count = vps.len().min(usize::from(u8::MAX)) as u8;
                                let viewports = chain.keep(vps);
                                chain.push(rm::SetViewports {
                                    base: CmdBase::new(rm::cmd::SET_VIEWPORTS),
                                    viewports,
                                    viewport_count: count,
                                });
                            }
                            if !draw.scissors.is_empty() {
                                let scs: Vec<rm::ScissorRect> = draw
                                    .scissors
                                    .iter()
                                    .map(|r| rm::ScissorRect {
                                        x: r.left.max(0) as u64,
                                        y: r.top.max(0) as u64,
                                        width: r.right.saturating_sub(r.left).max(0) as u64,
                                        height: r.bottom.saturating_sub(r.top).max(0) as u64,
                                    })
                                    .collect();
                                let count = scs.len().min(usize::from(u8::MAX)) as u8;
                                let scissor_rects = chain.keep(scs);
                                chain.push(rm::SetScissorRects {
                                    base: CmdBase::new(rm::cmd::SET_SCISSOR_RECTS),
                                    scissor_rects,
                                    rect_count: count,
                                });
                            }

                            let stages = [
                                rm::cmd::SET_VERTEX_BUFFER,
                                rm::cmd::SET_FRAGMENT_BUFFER,
                                rm::cmd::SET_MESH_BUFFER,
                                rm::cmd::SET_OBJECT_BUFFER,
                            ];
                            for cmd_kind in stages {
                                chain.push(rm::SetBuffer {
                                    base: CmdBase::new(cmd_kind),
                                    buffer: arg_buf,
                                    offset: 0,
                                    index: bind::ARGUMENT_BUFFER,
                                });
                                if draw.resource_heap != 0 {
                                    chain.push(rm::SetBuffer {
                                        base: CmdBase::new(cmd_kind),
                                        buffer: draw.resource_heap,
                                        offset: 0,
                                        index: bind::RESOURCE_HEAP,
                                    });
                                }
                                if draw.sampler_heap != 0 {
                                    chain.push(rm::SetBuffer {
                                        base: CmdBase::new(cmd_kind),
                                        buffer: draw.sampler_heap,
                                        offset: 0,
                                        index: bind::SAMPLER_HEAP,
                                    });
                                }
                            }
                            let (draw_args_buf, draw_args_off) =
                                indirect_override.unwrap_or((params_buf, 0));
                            chain.push(rm::SetBuffer {
                                base: CmdBase::new(rm::cmd::SET_VERTEX_BUFFER),
                                buffer: draw_args_buf,
                                offset: draw_args_off,
                                index: 4, // kIRArgumentBufferDrawArgumentsBindPoint
                            });
                            chain.push(rm::SetBuffer {
                                base: CmdBase::new(rm::cmd::SET_VERTEX_BUFFER),
                                buffer: params_buf,
                                offset: 256,
                                index: 5, // kIRArgumentBufferUniformsBindPoint
                            });
                            for (&slot, vb) in &draw.vertex_buffers {
                                if let Some((vb_buf, vb_off)) =
                                    self.lookup_buffer_span(vb.gpu_address)
                                {
                                    chain.push(rm::SetBuffer {
                                        base: CmdBase::new(rm::cmd::SET_VERTEX_BUFFER),
                                        buffer: vb_buf,
                                        offset: vb_off,
                                        index: (6 + slot).min(u32::from(u8::MAX)) as u8,
                                    });
                                    used.push((vb_buf, USAGE_READ));
                                }
                            }
                            if draw.resource_heap != 0 {
                                used.push((draw.resource_heap, USAGE_READ));
                            }
                            if draw.sampler_heap != 0 {
                                used.push((draw.sampler_heap, USAGE_READ));
                            }
                            for (res, usage) in used {
                                chain.push(rm::UseResource {
                                    base: CmdBase::new(rm::cmd::USE_RESOURCE),
                                    resource: res,
                                    usage,
                                    stages: rm::stage::ALL,
                                });
                            }

                            let prim = metal_primitive_type(draw.topology);
                            match &draw.kind {
                                MetalDrawKind::Draw {
                                    vertex_count,
                                    instance_count,
                                    start_vertex,
                                    start_instance,
                                } => {
                                    if let Some(primitive_type) = prim {
                                        chain.push(rm::Draw {
                                            base: CmdBase::new(rm::cmd::DRAW),
                                            primitive_type,
                                            vertex_start: u64::from(*start_vertex),
                                            vertex_count: u64::from(*vertex_count),
                                            instance_count: *instance_count,
                                            base_instance: *start_instance,
                                        });
                                    }
                                }
                                MetalDrawKind::DrawIndexed {
                                    index_count,
                                    instance_count,
                                    start_index,
                                    base_vertex,
                                    start_instance,
                                } => {
                                    if let (Some(primitive_type), Some(ib)) =
                                        (prim, draw.index_buffer)
                                        && let Some((ib_buf, ib_off)) =
                                            self.lookup_buffer_span(ib.gpu_address)
                                    {
                                        let wide = ib.format == 42;
                                        let elem_size = if wide { 4u64 } else { 2u64 };
                                        chain.push(rm::DrawIndexed {
                                            base: CmdBase::new(rm::cmd::DRAW_INDEXED),
                                            primitive_type,
                                            index_type: u8::from(wide),
                                            index_count: u64::from(*index_count),
                                            index_buffer: ib_buf,
                                            index_buffer_offset: ib_off
                                                + u64::from(*start_index) * elem_size,
                                            instance_count: *instance_count,
                                            base_vertex: *base_vertex,
                                            base_instance: *start_instance,
                                        });
                                    }
                                }
                                MetalDrawKind::DrawMesh { groups } => {
                                    chain.push(rm::DrawMesh {
                                        base: CmdBase::new(rm::cmd::DRAW_MESH_THREADGROUPS),
                                        threadgroup_per_grid: Size {
                                            width: u64::from(groups[0]),
                                            height: u64::from(groups[1]),
                                            depth: u64::from(groups[2]),
                                        },
                                        object_threadgroup_size: Size {
                                            width: 1,
                                            height: 1,
                                            depth: 1,
                                        },
                                        mesh_threadgroup_size: Size {
                                            width: 32,
                                            height: 1,
                                            depth: 1,
                                        },
                                    });
                                }
                                MetalDrawKind::Indirect {
                                    kind,
                                    buffer,
                                    offset,
                                } => match kind {
                                    MetalIndirectKind::Draw => {
                                        if let Some(primitive_type) = prim {
                                            chain.push(rm::DrawIndirect {
                                                base: CmdBase::new(rm::cmd::DRAW_INDIRECT),
                                                primitive_type,
                                                buffer: *buffer,
                                                offset: *offset,
                                            });
                                        }
                                    }
                                    MetalIndirectKind::DrawIndexed => {
                                        if let (Some(primitive_type), Some(ib)) =
                                            (prim, draw.index_buffer)
                                            && let Some((ib_buf, ib_off)) =
                                                self.lookup_buffer_span(ib.gpu_address)
                                        {
                                            chain.push(rm::DrawIndexedIndirect {
                                                base: CmdBase::new(rm::cmd::DRAW_INDEXED_INDIRECT),
                                                primitive_type,
                                                index_type: u8::from(ib.format == 42),
                                                index_buffer: ib_buf,
                                                index_buffer_offset: ib_off,
                                                buffer: *buffer,
                                                offset: *offset,
                                            });
                                        }
                                    }
                                    MetalIndirectKind::DispatchMesh => {
                                        chain.push(rm::DrawMeshIndirect {
                                            base: CmdBase::new(
                                                rm::cmd::DRAW_MESH_THREADGROUPS_INDIRECT,
                                            ),
                                            buffer: *buffer,
                                            offset: *offset,
                                            object_threadgroup_size: Size {
                                                width: 1,
                                                height: 1,
                                                depth: 1,
                                            },
                                            mesh_threadgroup_size: Size {
                                                width: 32,
                                                height: 1,
                                                depth: 1,
                                            },
                                        });
                                    }
                                    MetalIndirectKind::Dispatch => {}
                                },
                            }
                            if let Some(first) = chain.link() {
                                (self.wm.MTLRenderCommandEncoder_encodeCommands)(enc, first);
                            }
                            (self.wm.MTLCommandEncoder_endEncoding)(enc);
                            if dsso != 0 {
                                (self.wm.NSObject_release)(dsso);
                            }
                        }
                    }
                }
                flush_blit(&mut blit_chain);

                (self.wm.MTLCommandBuffer_commit)(cmdbuf);
                (self.wm.MTLCommandBuffer_waitUntilCompleted)(cmdbuf);
                for buf in transient_buffers {
                    if buf != 0 {
                        (self.wm.NSObject_release)(buf);
                    }
                }
                let status = (self.wm.MTLCommandBuffer_status)(cmdbuf);
                if status != CommandBufferStatus::Completed {
                    let detail = self.wm.command_buffer_error(cmdbuf);
                    tracing::warn!(?status, error = ?detail, "Metal command buffer did not complete");
                }
            }
            (self.wm.NSObject_release)(pool);
        }
    }
}

impl HostCommands for MetalList {
    type Buffer = MetalBuffer;

    fn copy_buffer(
        &self,
        dst: &Self::Buffer,
        dst_offset: u64,
        src: &Self::Buffer,
        src_offset: u64,
        bytes: u64,
    ) {
        if bytes == 0 {
            return;
        }
        self.record_pair(src.handle, dst.handle, || MetalOp::CopyBuffer {
            src: src.handle,
            src_offset,
            dst: dst.handle,
            dst_offset,
            bytes,
        });
    }

    fn copy_whole_buffer(&self, dst: &Self::Buffer, src: &Self::Buffer) {
        let bytes = dst.size.min(src.size);
        self.copy_buffer(dst, 0, src, 0, bytes);
    }

    fn uav_barrier(&self) {
        self.push_barrier(scope::BUFFERS | scope::TEXTURES);
    }

    fn buffer_barriers(
        &self,
        transitions: &[(&Self::Buffer, BufferState, BufferState)],
        with_uav: bool,
    ) {
        let needs_barrier =
            with_uav || transitions.iter().any(|(_, before, after)| before != after);
        if !needs_barrier {
            return;
        }
        let mask = if with_uav {
            scope::BUFFERS | scope::TEXTURES
        } else {
            scope::BUFFERS
        };
        self.push_barrier(mask);
    }

    fn close(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).closed = true;
    }
}

impl HostMemory for MetalHost {
    type Buffer = MetalBuffer;
    type Residency = MetalResidency;

    fn default_buffer(&self, size: u64) -> Option<Self::Buffer> {
        self.alloc_buffer(size, STORAGE_PRIVATE)
    }

    fn upload_buffer(&self, size: u64) -> Option<(Self::Buffer, *mut u8)> {
        self.shared_buffer(size)
    }

    fn readback_buffer(&self, size: u64) -> Option<(Self::Buffer, *mut u8)> {
        self.shared_buffer(size)
    }

    fn shared_buffer(&self, size: u64) -> Option<(Self::Buffer, *mut u8)> {
        let buffer = self.alloc_buffer(size, STORAGE_SHARED)?;
        let cpu = buffer.cpu_ptr;
        (!cpu.is_null()).then_some((buffer, cpu))
    }

    unsafe fn title_buffer(
        &self,
        address: usize,
        len: usize,
        _preserve_contents: bool,
    ) -> Option<TitleBuffer<Self::Buffer, Self::Residency>> {
        // Metal page size on Apple Silicon is 16 KiB (0x4000).
        const METAL_PAGE: usize = 16 * 1024;
        if address == 0
            || len < METAL_PAGE
            || !address.is_multiple_of(METAL_PAGE)
            || !len.is_multiple_of(METAL_PAGE)
            || address.checked_add(len).is_none()
        {
            return None;
        }

        // SAFETY: caller guarantees [address, address + len) is committed, page-aligned,
        // and owned by the caller.
        let (handle, gpu_address) = unsafe {
            self.wm
                .buffer_over(self.device, address as *mut std::ffi::c_void, len as u64)
        }?;
        self.register_buffer(handle, gpu_address, len as u64);

        let buffer = MetalBuffer {
            wm: self.wm,
            handle,
            gpu_address,
            size: len as u64,
            cpu_ptr: address as *mut u8,
            registry: Some(Arc::clone(&self.buffer_vas)),
        };

        Some(TitleBuffer {
            buffer,
            cpu: address as *mut u8,
            offset: 0,
            gpu: gpu_address,
            residency: MetalResidency { _resident: true },
        })
    }

    fn make_title_memory_resident(&self) {
        // On Apple Silicon unified memory, buffers made over title memory are resident.
    }
}

fn read_descriptor_entry(at: MetalCpuDescriptor) -> DescriptorEntry {
    if at.ptr == 0 {
        return DescriptorEntry::default();
    }
    // SAFETY: caller passes a valid slot handle inside a live MetalDescriptorHeap.
    unsafe { std::ptr::read_unaligned(at.ptr as *const DescriptorEntry) }
}

fn write_descriptor_entry(at: MetalCpuDescriptor, entry: DescriptorEntry) {
    if at.ptr == 0 {
        return;
    }
    // SAFETY: caller passes a valid slot handle inside a live MetalDescriptorHeap.
    unsafe { std::ptr::write_unaligned(at.ptr as *mut DescriptorEntry, entry) };
}

fn write_buffer_descriptor(
    buffer: Option<&MetalBuffer>,
    byte_offset: u64,
    byte_size: u64,
    at: MetalCpuDescriptor,
) {
    let entry = match buffer {
        Some(buf) if buf.gpu_address != 0 && byte_offset <= buf.size => {
            let max_len = buf.size - byte_offset;
            let clamped = if byte_size == 0 {
                max_len
            } else {
                byte_size.min(max_len)
            };
            let gpu_va = buf.gpu_address.saturating_add(byte_offset);
            DescriptorEntry::buffer(gpu_va, clamped)
        }
        _ => DescriptorEntry::default(),
    };
    write_descriptor_entry(at, entry);
}

fn buffer_element_bytes(format: u32, structure_byte_stride: u32, raw: bool) -> Option<u64> {
    if raw {
        return Some(4);
    }
    if structure_byte_stride > 0 {
        return Some(u64::from(structure_byte_stride));
    }
    let (bytes, side) = crate::resource::element(format)?;
    (side == 1).then_some(bytes)
}

fn metal_address_mode(mode: i32) -> u8 {
    // D3D12_TEXTURE_ADDRESS_MODE: 1=WRAP, 2=MIRROR, 3=CLAMP, 4=BORDER, 5=MIRROR_ONCE.
    match mode {
        2 => 3,
        3 => 0,
        4 => 5,
        5 => 1,
        _ => 2,
    }
}

/// `desc` as `TARPON_ANISO` / `TARPON_MIP_BIAS` change it (`crate::sampler_quality`; itself when off).
fn tuned_sampler(desc: &SamplerDesc) -> SamplerDesc {
    use crate::sampler_quality::{Config, Sampler};
    let Some(cfg) = Config::from_env() else {
        return *desc;
    };
    let t = cfg.tune(Sampler {
        filter: desc.filter,
        address_u: desc.address_u,
        address_v: desc.address_v,
        mip_lod_bias: desc.mip_lod_bias,
        max_anisotropy: desc.max_anisotropy,
        min_lod: desc.min_lod,
        max_lod: desc.max_lod,
    });
    SamplerDesc {
        filter: t.filter,
        mip_lod_bias: t.mip_lod_bias,
        max_anisotropy: t.max_anisotropy,
        ..*desc
    }
}

fn metal_sampler_info(desc: &SamplerDesc) -> SamplerInfo {
    let filter = desc.filter;
    let anisotropic = filter & 0x40 != 0;
    let border_color = match desc.border_color {
        [r, g, b, a] if a == 0.0 && r == 0.0 && g == 0.0 && b == 0.0 => 0,
        [r, g, b, _] if r == 0.0 && g == 0.0 && b == 0.0 => 1,
        _ => 2,
    };
    let compare_function = if filter & 0x80 != 0 {
        (desc.comparison_func - 1).clamp(0, 7) as u8
    } else {
        7
    };
    SamplerInfo {
        min_filter: u8::from(filter & 0x10 != 0 || anisotropic),
        mag_filter: u8::from(filter & 0x04 != 0 || anisotropic),
        mip_filter: if filter & 0x01 != 0 || anisotropic {
            2
        } else {
            1
        },
        r_address_mode: metal_address_mode(desc.address_w),
        s_address_mode: metal_address_mode(desc.address_u),
        t_address_mode: metal_address_mode(desc.address_v),
        border_color,
        compare_function,
        lod_min_clamp: desc.min_lod,
        lod_max_clamp: desc.max_lod,
        max_anisotropy: if anisotropic {
            desc.max_anisotropy.clamp(1, 16)
        } else {
            1
        },
        normalized_coords: true,
        lod_average: false,
        support_argument_buffers: true,
        gpu_resource_id: 0,
    }
}

fn write_typed_buffer_view(
    buf: &MetalBuffer,
    format: u32,
    first_element: u64,
    num_elements: u32,
    structure_byte_stride: u32,
    raw: bool,
    at: MetalCpuDescriptor,
) {
    let Some(stride) = buffer_element_bytes(format, structure_byte_stride, raw) else {
        write_descriptor_entry(at, DescriptorEntry::default());
        return;
    };
    write_buffer_descriptor(
        Some(buf),
        first_element.saturating_mul(stride),
        u64::from(num_elements).saturating_mul(stride),
        at,
    );
}

impl MetalHost {
    fn write_sampler(&self, desc: &SamplerDesc, at: MetalCpuDescriptor) {
        let desc = &tuned_sampler(desc);
        let mut info = metal_sampler_info(desc);
        // SAFETY: `info` outlives the winemetal sampler creation call.
        let handle = unsafe { (self.wm.MTLDevice_newSamplerState)(self.device, &mut info) };
        if handle == 0 {
            write_descriptor_entry(at, DescriptorEntry::default());
            return;
        }
        self.samplers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(handle);
        write_descriptor_entry(
            at,
            DescriptorEntry::sampler(info.gpu_resource_id, desc.mip_lod_bias),
        );
    }
}

impl HostDescriptors for MetalHost {
    type Buffer = MetalBuffer;
    type DescriptorHeap = MetalDescriptorHeap;
    type CpuDescriptor = MetalCpuDescriptor;
    type DescriptorError = &'static str;

    fn create_descriptor_heap(
        &self,
        kind: DescriptorHeapKind,
        count: u32,
        _shader_visible: bool,
    ) -> Result<Self::DescriptorHeap, Self::DescriptorError> {
        let slots = count.max(1);
        let byte_len = u64::from(slots) * size_of::<DescriptorEntry>() as u64;
        let buffer = self
            .alloc_buffer(byte_len, STORAGE_SHARED)
            .ok_or("failed to allocate Metal descriptor heap")?;
        if buffer.cpu_ptr.is_null() {
            return Err("Metal descriptor heap has no CPU mapping");
        }
        // SAFETY: `buffer` holds at least `byte_len` writable bytes of shared memory.
        unsafe { std::ptr::write_bytes(buffer.cpu_ptr, 0, byte_len as usize) };
        Ok(MetalDescriptorHeap {
            kind,
            count: slots,
            buffer,
        })
    }

    fn descriptor_increment(&self, _kind: DescriptorHeapKind) -> u32 {
        size_of::<DescriptorEntry>() as u32
    }

    fn copy_descriptors(
        &self,
        _kind: DescriptorHeapKind,
        dsts: &[Self::CpuDescriptor],
        srcs: &[Self::CpuDescriptor],
    ) {
        for (&dst, &src) in dsts.iter().zip(srcs) {
            if dst.ptr != 0 && src.ptr != 0 {
                write_descriptor_entry(dst, read_descriptor_entry(src));
            }
        }
    }

    fn copy_descriptors_simple(
        &self,
        _kind: DescriptorHeapKind,
        count: u32,
        dst_start: Self::CpuDescriptor,
        src_start: Self::CpuDescriptor,
    ) {
        if count == 0 || dst_start.ptr == 0 || src_start.ptr == 0 {
            return;
        }
        let bytes = count as usize * size_of::<DescriptorEntry>();
        // SAFETY: caller guarantees `count` contiguous valid slots at `src_start` and `dst_start`.
        unsafe {
            std::ptr::copy(src_start.ptr as *const u8, dst_start.ptr as *mut u8, bytes);
        }
    }

    fn create_null_sampler(&self, at: Self::CpuDescriptor) {
        let default = SamplerDesc {
            address_u: 3,
            address_v: 3,
            address_w: 3,
            comparison_func: 1,
            max_anisotropy: 1,
            max_lod: f32::MAX,
            ..SamplerDesc::default()
        };
        self.write_sampler(&default, at);
    }

    fn create_raw_buffer_view(
        &self,
        buffer: Option<&Self::Buffer>,
        first_dword: u64,
        dwords: u32,
        _uav: bool,
        at: Self::CpuDescriptor,
    ) {
        let offset = first_dword.saturating_mul(4);
        let size = u64::from(dwords).saturating_mul(4);
        write_buffer_descriptor(buffer, offset, size, at);
    }

    fn create_sampler(&self, desc: &SamplerDesc, at: Self::CpuDescriptor) {
        self.write_sampler(desc, at);
    }

    fn create_srv(
        &self,
        resource: Option<&Self::Buffer>,
        desc: Option<&SrvDesc>,
        at: Self::CpuDescriptor,
    ) {
        match (resource, desc) {
            (None, _) => write_descriptor_entry(at, DescriptorEntry::default()),
            (Some(buf), None) => write_buffer_descriptor(Some(buf), 0, buf.size, at),
            (
                Some(buf),
                Some(SrvDesc {
                    format,
                    view:
                        SrvView::Buffer {
                            first_element,
                            num_elements,
                            structure_byte_stride,
                            raw,
                        },
                    ..
                }),
            ) => write_typed_buffer_view(
                buf,
                *format,
                *first_element,
                *num_elements,
                *structure_byte_stride,
                *raw,
                at,
            ),
            (Some(_), Some(_)) => write_descriptor_entry(at, DescriptorEntry::default()),
        }
    }

    fn create_uav(
        &self,
        resource: Option<&Self::Buffer>,
        desc: Option<&UavDesc>,
        at: Self::CpuDescriptor,
    ) {
        match (resource, desc) {
            (None, _) => write_descriptor_entry(at, DescriptorEntry::default()),
            (Some(buf), None) => write_buffer_descriptor(Some(buf), 0, buf.size, at),
            (
                Some(buf),
                Some(UavDesc {
                    format,
                    view:
                        UavView::Buffer {
                            first_element,
                            num_elements,
                            structure_byte_stride,
                            raw,
                            ..
                        },
                }),
            ) => write_typed_buffer_view(
                buf,
                *format,
                *first_element,
                *num_elements,
                *structure_byte_stride,
                *raw,
                at,
            ),
            (Some(_), Some(_)) => write_descriptor_entry(at, DescriptorEntry::default()),
        }
    }
}

fn metal_pixel_format(dxgi_format: u32) -> Option<u32> {
    Some(match dxgi_format {
        2 | 4 => 125,   // R32G32B32A32_FLOAT / TYPELESS
        10..=15 => 115, // R16G16B16A16_FLOAT / UNORM / UINT / SNORM / SINT
        20 => 260,      // D32_FLOAT_S8X24_UINT
        24 | 25 => 90,  // R10G10B10A2_UNORM
        26 => 92,       // R11G11B10_FLOAT
        27 | 28 => 70,  // R8G8B8A8_TYPELESS / UNORM
        29 => 71,       // R8G8B8A8_UNORM_SRGB
        39 | 41 => 55,  // R32_TYPELESS / R32_FLOAT
        40 => 252,      // D32_FLOAT
        45 => 255,      // D24_UNORM_S8_UINT
        48 | 49 => 30,  // R8G8_TYPELESS / UNORM
        53..=55 => 25,  // R16_FLOAT / TYPELESS / UNORM
        60 | 61 => 10,  // R8_TYPELESS / UNORM
        65 => 1,        // A8_UNORM
        87 | 90 => 80,  // B8G8R8A8_UNORM / TYPELESS
        91 => 81,       // B8G8R8A8_UNORM_SRGB
        _ => return None,
    })
}

fn box_origin_and_size(src_box: Option<&TextureBox>, default_size: Size) -> (Origin, Size) {
    match src_box {
        Some(b) => (
            Origin {
                x: u64::from(b.left),
                y: u64::from(b.top),
                z: u64::from(b.front),
            },
            Size {
                width: u64::from(b.right.saturating_sub(b.left)).max(1),
                height: u64::from(b.bottom.saturating_sub(b.top)).max(1),
                depth: u64::from(b.back.saturating_sub(b.front)).max(1),
            },
        ),
        None => (Origin::default(), default_size),
    }
}

fn footprint_metrics(
    footprint: TextureFootprint,
    src_box: Option<&TextureBox>,
) -> (u64, u32, Size) {
    let (elem_bytes, side) = crate::resource::element(footprint.format).unwrap_or((4, 1));
    let rows_in_plane = footprint.height.max(1).div_ceil(side as u32);
    let bytes_per_image = footprint.row_pitch.saturating_mul(rows_in_plane);
    match src_box {
        Some(b) => {
            let size = Size {
                width: u64::from(b.right.saturating_sub(b.left)).max(1),
                height: u64::from(b.bottom.saturating_sub(b.top)).max(1),
                depth: u64::from(b.back.saturating_sub(b.front)).max(1),
            };
            let offset = footprint.offset
                + u64::from(b.front) * u64::from(bytes_per_image)
                + (u64::from(b.top) / side) * u64::from(footprint.row_pitch)
                + (u64::from(b.left) / side) * elem_bytes;
            (offset, bytes_per_image, size)
        }
        None => (
            footprint.offset,
            bytes_per_image,
            Size {
                width: u64::from(footprint.width).max(1),
                height: u64::from(footprint.height).max(1),
                depth: u64::from(footprint.depth).max(1),
            },
        ),
    }
}

impl HostTextures for MetalList {
    type Resource = MetalResource;

    fn texture_barriers(&self, transitions: &[(&Self::Resource, TextureState, TextureState)]) {
        if transitions.iter().any(|(_, before, after)| before != after) {
            self.push_barrier(scope::BUFFERS | scope::TEXTURES);
        }
    }

    fn copy_texture_region(
        &self,
        dst: &TextureCopyLocation<'_, Self::Resource>,
        x: u32,
        y: u32,
        z: u32,
        src: &TextureCopyLocation<'_, Self::Resource>,
        src_box: Option<&TextureBox>,
    ) {
        match (dst, src) {
            (
                TextureCopyLocation::Subresource {
                    resource: MetalResource::Texture(dst_tex),
                    index: dst_idx,
                },
                TextureCopyLocation::PlacedFootprint {
                    resource: MetalResource::Buffer(src_buf),
                    footprint,
                },
            ) => {
                let (level, slice) = dst_tex.subresource(*dst_idx);
                let (src_offset, bytes_per_image, size) = footprint_metrics(*footprint, src_box);
                let origin = Origin {
                    x: u64::from(x),
                    y: u64::from(y),
                    z: u64::from(z),
                };
                self.record_pair(src_buf.handle, dst_tex.handle, || {
                    MetalOp::CopyBufferToTexture {
                        src: src_buf.handle,
                        src_offset,
                        bytes_per_row: footprint.row_pitch,
                        bytes_per_image,
                        size,
                        dst: dst_tex.handle,
                        slice,
                        level,
                        origin,
                    }
                });
            }
            (
                TextureCopyLocation::PlacedFootprint {
                    resource: MetalResource::Buffer(dst_buf),
                    footprint,
                },
                TextureCopyLocation::Subresource {
                    resource: MetalResource::Texture(src_tex),
                    index: src_idx,
                },
            ) => {
                let (level, slice) = src_tex.subresource(*src_idx);
                let rows_in_plane = footprint.height.max(1);
                let bytes_per_image = footprint.row_pitch.saturating_mul(rows_in_plane);
                let (origin, size) = box_origin_and_size(
                    src_box,
                    Size {
                        width: u64::from(footprint.width).max(1),
                        height: u64::from(footprint.height).max(1),
                        depth: u64::from(footprint.depth).max(1),
                    },
                );
                self.record_pair(src_tex.handle, dst_buf.handle, || {
                    MetalOp::CopyTextureToBuffer {
                        src: src_tex.handle,
                        slice,
                        level,
                        origin,
                        size,
                        dst: dst_buf.handle,
                        offset: footprint.offset,
                        bytes_per_row: footprint.row_pitch,
                        bytes_per_image,
                    }
                });
            }
            (
                TextureCopyLocation::Subresource {
                    resource: MetalResource::Texture(dst_tex),
                    index: dst_idx,
                },
                TextureCopyLocation::Subresource {
                    resource: MetalResource::Texture(src_tex),
                    index: src_idx,
                },
            ) => {
                let (src_level, src_slice) = src_tex.subresource(*src_idx);
                let (dst_level, dst_slice) = dst_tex.subresource(*dst_idx);
                let (src_origin, src_size) =
                    box_origin_and_size(src_box, src_tex.mip_size(src_level));
                let dst_origin = Origin {
                    x: u64::from(x),
                    y: u64::from(y),
                    z: u64::from(z),
                };
                self.record_pair(src_tex.handle, dst_tex.handle, || {
                    MetalOp::CopyTextureToTexture {
                        src: src_tex.handle,
                        src_slice,
                        src_level,
                        src_origin,
                        src_size,
                        dst: dst_tex.handle,
                        dst_slice,
                        dst_level,
                        dst_origin,
                    }
                });
            }
            _ => {}
        }
    }

    fn copy_texture_resource(&self, dst: &Self::Resource, src: &Self::Resource) {
        match (dst, src) {
            (MetalResource::Buffer(dst_buf), MetalResource::Buffer(src_buf)) => {
                self.copy_whole_buffer(dst_buf, src_buf);
            }
            (MetalResource::Texture(dst_tex), MetalResource::Texture(src_tex)) => {
                let slices = dst_tex.array_length.min(src_tex.array_length).max(1);
                let mips = dst_tex.mip_levels.min(src_tex.mip_levels).max(1);
                for slice in 0..slices {
                    for level in 0..mips {
                        let size = src_tex.mip_size(level);
                        self.record_pair(src_tex.handle, dst_tex.handle, || {
                            MetalOp::CopyTextureToTexture {
                                src: src_tex.handle,
                                src_slice: slice,
                                src_level: level,
                                src_origin: Origin::default(),
                                src_size: size,
                                dst: dst_tex.handle,
                                dst_slice: slice,
                                dst_level: level,
                                dst_origin: Origin::default(),
                            }
                        });
                    }
                }
            }
            _ => {}
        }
    }
}

fn uniform_clear_byte(values: [u32; 4]) -> Option<u8> {
    let first = values[0].to_ne_bytes()[0];
    values
        .into_iter()
        .all(|w| w.to_ne_bytes() == [first; 4])
        .then_some(first)
}

impl MetalList {
    fn clear_buffer_uav_bytes(&self, resource: &MetalResource, value: u8) {
        if let MetalResource::Buffer(buf) = resource
            && buf.size > 0
        {
            self.push_retained(buf.handle, || MetalOp::FillBuffer {
                buffer: buf.handle,
                offset: 0,
                length: buf.size,
                value,
            });
        }
    }
}

impl HostRenderTargets for MetalList {
    type Resource = MetalResource;
    type RenderTargetView = MetalRenderTargetView;
    type DepthStencilView = MetalDepthStencilView;
    type CpuView = MetalCpuDescriptor;
    type GpuView = MetalGpuDescriptor;

    fn set_render_targets(
        &self,
        rtvs: &[Self::RenderTargetView],
        dsv: Option<&Self::DepthStencilView>,
    ) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return;
        }
        let old_rtvs = std::mem::take(&mut state.rtvs);
        let old_dsv = state.dsv.take();
        for rtv in rtvs.iter().take(8) {
            self.retain(rtv.texture);
            state.rtvs.push(*rtv);
        }
        if let Some(&dsv) = dsv {
            self.retain(dsv.texture);
            state.dsv = Some(dsv);
        }
        drop(state);

        // SAFETY: releasing previously bound target handles after dropping list lock.
        unsafe {
            for rtv in old_rtvs {
                if rtv.texture != 0 {
                    (self.wm.NSObject_release)(rtv.texture);
                }
            }
            if let Some(dsv) = old_dsv
                && dsv.texture != 0
            {
                (self.wm.NSObject_release)(dsv.texture);
            }
        }
    }

    fn clear_render_target_view(
        &self,
        rtv: &Self::RenderTargetView,
        color: [f32; 4],
        _rects: &[ClearRect],
    ) {
        let mut info = RenderPassInfo {
            default_raster_sample_count: 1,
            render_target_array_length: 1,
            render_target_width: rtv.width.max(1),
            render_target_height: rtv.height.max(1),
            ..Default::default()
        };
        info.colors[0] = ColorAttachment {
            texture: rtv.texture,
            load_action: rm::LOAD_CLEAR,
            store_action: rm::STORE,
            level: rtv.level,
            slice: rtv.slice,
            depth_plane: rtv.depth_plane,
            clear_color: rm::ClearColor {
                r: f64::from(color[0]),
                g: f64::from(color[1]),
                b: f64::from(color[2]),
                a: f64::from(color[3]),
            },
            ..Default::default()
        };
        self.push_retained(rtv.texture, || MetalOp::RenderPassClear {
            target: rtv.texture,
            info: Box::new(info),
        });
    }

    fn clear_depth_stencil_view(
        &self,
        dsv: &Self::DepthStencilView,
        clear_flags: u32,
        depth: f32,
        stencil: u8,
        _rects: &[ClearRect],
    ) {
        let clear_depth = clear_flags & 1 != 0;
        let clear_stencil = dsv.has_stencil && (clear_flags & 2 != 0);
        if !clear_depth && !clear_stencil {
            return;
        }
        let mut info = RenderPassInfo {
            default_raster_sample_count: 1,
            render_target_array_length: 1,
            render_target_width: dsv.width.max(1),
            render_target_height: dsv.height.max(1),
            ..Default::default()
        };
        info.depth = DepthAttachment {
            texture: dsv.texture,
            load_action: if clear_depth {
                rm::LOAD_CLEAR
            } else {
                rm::LOAD
            },
            store_action: rm::STORE,
            level: dsv.level,
            slice: dsv.slice,
            depth_plane: dsv.depth_plane,
            clear_depth: depth,
        };
        if clear_stencil {
            info.stencil = StencilAttachment {
                texture: dsv.texture,
                load_action: rm::LOAD_CLEAR,
                store_action: rm::STORE,
                level: dsv.level,
                slice: dsv.slice,
                depth_plane: dsv.depth_plane,
                clear_stencil: stencil,
            };
        }
        self.push_retained(dsv.texture, || MetalOp::RenderPassClear {
            target: dsv.texture,
            info: Box::new(info),
        });
    }

    fn clear_unordered_access_view_float(
        &self,
        _gpu: &Self::GpuView,
        _cpu: &Self::CpuView,
        resource: &Self::Resource,
        values: [f32; 4],
        _rects: &[ClearRect],
    ) {
        if let Some(byte) = uniform_clear_byte(values.map(f32::to_bits)) {
            self.clear_buffer_uav_bytes(resource, byte);
        }
    }

    fn clear_unordered_access_view_uint(
        &self,
        _gpu: &Self::GpuView,
        _cpu: &Self::CpuView,
        resource: &Self::Resource,
        values: [u32; 4],
        _rects: &[ClearRect],
    ) {
        if let Some(byte) = uniform_clear_byte(values) {
            self.clear_buffer_uav_bytes(resource, byte);
        }
    }
}

impl HostExecution for MetalList {
    type Buffer = MetalBuffer;
    type Texture = MetalTexture;
    type DescriptorHeap = MetalDescriptorHeap;
    type CommandSignature = MetalCommandSignature;

    fn set_descriptor_heaps(&self, heaps: &[&Self::DescriptorHeap]) {
        let (old_res, old_samp) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            let old_res = std::mem::take(&mut state.resource_heap);
            let old_samp = std::mem::take(&mut state.sampler_heap);
            for heap in heaps {
                self.retain(heap.buffer.handle);
                match heap.kind {
                    DescriptorHeapKind::Resource => state.resource_heap = heap.buffer.handle,
                    DescriptorHeapKind::Sampler => state.sampler_heap = heap.buffer.handle,
                }
            }
            (old_res, old_samp)
        };
        self.release(old_res);
        self.release(old_samp);
    }

    fn execute_indirect(
        &self,
        signature: &Self::CommandSignature,
        max_count: u32,
        args: &Self::Buffer,
        args_offset: u64,
        count: Option<(&Self::Buffer, u64)>,
    ) {
        if max_count == 0 || count.is_some() || args.handle == 0 {
            return;
        }
        let stride = u64::from(signature.byte_stride.max(12));
        if signature.kind == MetalIndirectKind::Dispatch {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.closed {
                return;
            }
            let Some(pipeline) = state.compute_pipeline.clone() else {
                return;
            };
            let roots = state.compute_roots.clone();
            let resource_heap = state.resource_heap;
            let sampler_heap = state.sampler_heap;
            for index in 0..max_count {
                let offset = args_offset.saturating_add(u64::from(index).saturating_mul(stride));
                self.retain(resource_heap);
                self.retain(sampler_heap);
                self.retain(args.handle);
                state.ops.push(MetalOp::Dispatch {
                    pipeline: pipeline.clone(),
                    roots: roots.clone(),
                    resource_heap,
                    sampler_heap,
                    groups: [1, 1, 1],
                    indirect: Some((args.handle, offset)),
                });
            }
            return;
        }
        for index in 0..max_count {
            let offset = args_offset.saturating_add(u64::from(index).saturating_mul(stride));
            self.record_draw(
                false,
                MetalDrawKind::Indirect {
                    kind: signature.kind,
                    buffer: args.handle,
                    offset,
                },
            );
        }
    }

    fn resolve_subresource(
        &self,
        dst: &Self::Texture,
        dst_subresource: u32,
        src: &Self::Texture,
        src_subresource: u32,
        _format: u32,
        clip_region: Option<(u32, u32)>,
    ) {
        let (src_level, src_slice) = src.subresource(src_subresource);
        let (dst_level, dst_slice) = dst.subresource(dst_subresource);
        let mut src_size = src.mip_size(src_level);
        let dst_size = dst.mip_size(dst_level);
        if let Some((w, h)) = clip_region {
            src_size.width = src_size.width.min(u64::from(w)).min(dst_size.width).max(1);
            src_size.height = src_size
                .height
                .min(u64::from(h))
                .min(dst_size.height)
                .max(1);
        }
        self.record_pair(src.handle, dst.handle, || MetalOp::CopyTextureToTexture {
            src: src.handle,
            src_slice,
            src_level,
            src_origin: Origin::default(),
            src_size,
            dst: dst.handle,
            dst_slice,
            dst_level,
            dst_origin: Origin::default(),
        });
    }
}

impl MetalHost {
    fn build_static_sampler_table(
        &self,
        root: &MetalRootSignature,
    ) -> Result<Option<StaticSamplerTable>, MetalPipelineError> {
        let Some(offset) = root.static_sampler_table_offset() else {
            return Ok(None);
        };
        let count = root.inner.samplers.len();
        let entry_bytes = size_of::<DescriptorEntry>() as u64;
        let table_bytes = (count as u64).saturating_mul(entry_bytes).max(entry_bytes);
        let Some((table_buf, table_va, table_cpu)) =
            self.wm.new_buffer(self.device, table_bytes, STORAGE_SHARED)
        else {
            return Err(MetalPipelineError::Compile(
                "failed to allocate Metal static sampler table".into(),
            ));
        };
        let mut samplers = Vec::with_capacity(count);
        for (i, sampler) in root.inner.samplers.iter().enumerate() {
            let tuned = tuned_sampler(&static_sampler_to_desc(sampler));
            let mut info = metal_sampler_info(&tuned);
            // SAFETY: `info` is stack-pinned for synchronous winemetal sampler creation.
            let handle = unsafe { (self.wm.MTLDevice_newSamplerState)(self.device, &mut info) };
            if handle == 0 {
                // SAFETY: clean up previously created handles if sampler creation fails.
                unsafe {
                    for s in samplers {
                        (self.wm.NSObject_release)(s);
                    }
                    (self.wm.NSObject_release)(table_buf);
                }
                return Err(MetalPipelineError::Compile(
                    "failed to create static Metal sampler state".into(),
                ));
            }
            samplers.push(handle);
            let entry = DescriptorEntry::sampler(info.gpu_resource_id, tuned.mip_lod_bias);
            // SAFETY: `table_cpu` covers `count` sequential `DescriptorEntry` values.
            unsafe {
                table_cpu
                    .add(i * size_of::<DescriptorEntry>())
                    .cast::<DescriptorEntry>()
                    .write_unaligned(entry);
            }
        }
        Ok(Some((offset, table_va, table_buf, samplers)))
    }
}

impl HostPipelines for MetalHost {
    type RootSignature = MetalRootSignature;
    type PipelineState = MetalPipelineState;
    type PipelineError = MetalPipelineError;

    fn create_root_signature(
        &self,
        blob: &[u8],
    ) -> Result<Self::RootSignature, Self::PipelineError> {
        parse_root_signature(blob)
    }

    fn create_compute_pipeline(
        &self,
        root: &Self::RootSignature,
        bytecode: &[u8],
    ) -> Result<Self::PipelineState, Self::PipelineError> {
        let msc = Msc::get().ok_or_else(|| {
            MetalPipelineError::Unsupported(
                "tarponmsc.dll is unavailable for DXIL-to-Metal compute compilation".into(),
            )
        })?;
        let d3d_desc = root.as_d3d12_desc();
        // SAFETY: `d3d_desc` and the slices inside `root` outlive `msc.convert`.
        let converted = unsafe { msc.convert(bytecode, c"main", (&raw const d3d_desc).cast()) }
            .map_err(MetalPipelineError::Compile)?;
        // `TARPON_TG_HINT`: the shader's threadgroup size for Metal's
        // register budget (`check` only says what it would set).
        let hint = tarpon_metal::tghint::plan_run("gpu cs", converted.threads());
        let compute_pso = match hint {
            Some(h) => self
                .wm
                .library(self.device, &converted.metallib)
                .map_err(str::to_owned)
                .and_then(|library| {
                    // SAFETY: our live device and the library made here.
                    let made =
                        unsafe { msc.compute_hinted(self.wm, self.device, library, c"main", h) };
                    // SAFETY: the library made above, released once.
                    unsafe { (self.wm.NSObject_release)(library) };
                    made
                }),
            None => self
                .wm
                .compute_pipeline(self.device, &converted.metallib, c"main")
                .map_err(str::to_owned),
        }
        .map_err(MetalPipelineError::Compile)?;
        let static_samplers = match self.build_static_sampler_table(root) {
            Ok(table) => table,
            Err(err) => {
                // SAFETY: releasing just-created `compute_pso` on error.
                unsafe { (self.wm.NSObject_release)(compute_pso) };
                return Err(err);
            }
        };
        Ok(MetalPipelineState {
            inner: Arc::new(MetalPipelineStateInner {
                wm: self.wm,
                is_graphics: false,
                compute_pso,
                graphics_pso: 0,
                threads: converted.threads().unwrap_or([1, 1, 1]),
                args: root.layout(),
                args_len: root.args_len(),
                static_samplers,
                vertex_fn: 0,
                fragment_fn: 0,
                object_fn: 0,
                dsso_info: None,
                topology_type: 0,
                sample_count: 1,
            }),
        })
    }

    fn create_graphics_pipeline(
        &self,
        root: &Self::RootSignature,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> Result<Self::PipelineState, Self::PipelineError> {
        let msc = Msc::get().ok_or_else(|| {
            MetalPipelineError::Unsupported(
                "tarponmsc.dll is unavailable for DXIL-to-Metal graphics compilation".into(),
            )
        })?;
        let d3d_desc = root.as_d3d12_desc();
        let sig_ptr = (&raw const d3d_desc).cast();

        let mut params = rm::PipelineParams {
            device: self.device,
            samples: desc.sample_count.max(1),
            topology: metal_topology_class(desc.topology_type),
            alpha_to_coverage: u32::from(desc.blend.alpha_to_coverage_enable),
            depth: metal_pixel_format(desc.dsv_format).unwrap_or(0),
            stencil: if matches!(desc.dsv_format, 20 | 45) {
                metal_pixel_format(desc.dsv_format).unwrap_or(0)
            } else {
                0
            },
            ..Default::default()
        };

        let target_count = (desc.num_render_targets as usize).min(8);
        for (i, rt) in params.colors.iter_mut().take(target_count).enumerate() {
            let blend_idx = if desc.blend.independent_blend_enable {
                i
            } else {
                0
            };
            let b = desc.blend.render_targets[blend_idx];
            rt.format = metal_pixel_format(desc.rtv_formats[i]).unwrap_or(0);
            rt.blend = u32::from(b.blend_enable);
            rt.src_rgb = metal_blend_factor(b.src_blend, false);
            rt.dst_rgb = metal_blend_factor(b.dst_blend, false);
            rt.op_rgb = metal_blend_op(b.blend_op);
            rt.src_alpha = metal_blend_factor(b.src_blend_alpha, true);
            rt.dst_alpha = metal_blend_factor(b.dst_blend_alpha, true);
            rt.op_alpha = metal_blend_op(b.blend_op_alpha);
            rt.mask = metal_color_mask(b.write_mask);
        }

        let fragment_fn = if desc.ps.is_empty() {
            0
        } else {
            let ps_uses_dual = desc.blend.render_targets[..target_count.max(1)]
                .iter()
                .any(|b| matches!(b.src_blend, 16..=19) || matches!(b.dst_blend, 16..=19));
            // SAFETY: `sig_ptr` points to live `d3d_desc`.
            let ps_conv = unsafe {
                if ps_uses_dual && msc.converts_ex() {
                    msc.convert_ex(desc.ps, c"main", sig_ptr, Purpose::DualSourcePixel)
                } else {
                    msc.convert(desc.ps, c"main", sig_ptr)
                }
            }
            .map_err(MetalPipelineError::Compile)?;
            self.wm
                .function(self.device, &ps_conv.metallib, c"main")
                .map_err(|err| MetalPipelineError::Compile(err.into()))?
        };
        params.fragment = fragment_fn;

        let mut vertex_fn: Handle = 0;
        let mut object_fn: Handle = 0;
        match desc.stages {
            GraphicsPipelineStages::Vertex { vs, gs, inputs, .. } => {
                if !gs.is_empty() {
                    if fragment_fn != 0 {
                        // SAFETY: cleanup on unsupported geometry path without `convert_ex`.
                        unsafe { (self.wm.NSObject_release)(fragment_fn) };
                    }
                    return Err(MetalPipelineError::Unsupported(
                        "geometry shaders on Metal graphics pipelines require stage-in linkage"
                            .into(),
                    ));
                }
                // SAFETY: `sig_ptr` points to live `d3d_desc`.
                let vs_conv = unsafe { msc.convert(vs, c"main", sig_ptr) }.map_err(|err| {
                    if fragment_fn != 0 {
                        // SAFETY: releasing already-created fragment function on error.
                        unsafe { (self.wm.NSObject_release)(fragment_fn) };
                    }
                    MetalPipelineError::Compile(err)
                })?;
                vertex_fn = self
                    .wm
                    .function(self.device, &vs_conv.metallib, c"main")
                    .map_err(|err| {
                        if fragment_fn != 0 {
                            // SAFETY: releasing already-created fragment function on error.
                            unsafe { (self.wm.NSObject_release)(fragment_fn) };
                        }
                        MetalPipelineError::Compile(err.into())
                    })?;
                params.kind = 0;
                params.vertex = vertex_fn;
                populate_vertex_layout(&mut params, inputs);
            }
            GraphicsPipelineStages::Mesh { ms } => {
                // SAFETY: `sig_ptr` points to live `d3d_desc`.
                let ms_conv = unsafe { msc.convert(ms, c"main", sig_ptr) }.map_err(|err| {
                    if fragment_fn != 0 {
                        // SAFETY: releasing already-created fragment function on error.
                        unsafe { (self.wm.NSObject_release)(fragment_fn) };
                    }
                    MetalPipelineError::Compile(err)
                })?;
                object_fn = self
                    .wm
                    .function(self.device, &ms_conv.metallib, c"main")
                    .map_err(|err| {
                        if fragment_fn != 0 {
                            // SAFETY: releasing already-created fragment function on error.
                            unsafe { (self.wm.NSObject_release)(fragment_fn) };
                        }
                        MetalPipelineError::Compile(err.into())
                    })?;
                params.kind = 1;
                params.object = object_fn;
            }
        }

        // SAFETY: `self.device` and compiled shader functions are live Metal handles.
        let graphics_pso = unsafe { msc.render_pipeline(&mut params) }.map_err(|err| {
            // SAFETY: releasing shader function handles when PSO creation fails.
            unsafe {
                for h in [vertex_fn, fragment_fn, object_fn] {
                    if h != 0 {
                        (self.wm.NSObject_release)(h);
                    }
                }
            }
            MetalPipelineError::Compile(err)
        })?;

        let static_samplers = match self.build_static_sampler_table(root) {
            Ok(table) => table,
            Err(err) => {
                // SAFETY: releasing render pipeline & shader handles when sampler table fails.
                unsafe {
                    for h in [graphics_pso, vertex_fn, fragment_fn, object_fn] {
                        if h != 0 {
                            (self.wm.NSObject_release)(h);
                        }
                    }
                }
                return Err(err);
            }
        };

        Ok(MetalPipelineState {
            inner: Arc::new(MetalPipelineStateInner {
                wm: self.wm,
                is_graphics: true,
                compute_pso: 0,
                graphics_pso,
                threads: [1, 1, 1],
                args: root.layout(),
                args_len: root.args_len(),
                static_samplers,
                vertex_fn,
                fragment_fn,
                object_fn,
                dsso_info: Some(build_depth_stencil_info(desc)),
                topology_type: desc.topology_type,
                sample_count: desc.sample_count.max(1),
            }),
        })
    }
}

fn populate_vertex_layout(params: &mut rm::PipelineParams, inputs: &[InputElementDesc<'_>]) {
    let mut slot_offsets = [0u32; 31];
    let mut slot_strides = [0u32; 31];
    let mut slot_used = [false; 31];
    for (idx, elem) in inputs.iter().enumerate().take(31) {
        let slot = (elem.input_slot as usize).min(30);
        let offset = if elem.aligned_byte_offset == u32::MAX {
            slot_offsets[slot]
        } else {
            elem.aligned_byte_offset
        };
        let elem_bytes = crate::resource::element(elem.format).map_or(16, |(b, _)| b as u32);
        slot_offsets[slot] = offset.saturating_add(elem_bytes);
        slot_strides[slot] = slot_strides[slot].max(slot_offsets[slot]);
        slot_used[slot] = true;
        params.attribute[idx] = rm::Attribute {
            index: idx as u32,
            format: metal_vertex_format(elem.format),
            offset,
            buffer: 6 + slot as u32,
        };
        params.attributes = (idx + 1) as u32;
    }
    let mut layout_count = 0usize;
    for (slot, used) in slot_used.iter().enumerate() {
        if *used && layout_count < 31 {
            params.layout[layout_count] = rm::Layout {
                index: 6 + slot as u32,
                stride: slot_strides[slot],
                step: 1,
                rate: 0,
            };
            layout_count += 1;
        }
    }
    params.layouts = layout_count as u32;
}

fn set_root_constants(
    roots: &mut BTreeMap<u32, MetalRootArg>,
    slot: u32,
    words: &[u32],
    offset: u32,
) {
    if words.is_empty() {
        return;
    }
    let needed = (offset as usize).saturating_add(words.len());
    match roots.get_mut(&slot) {
        Some(MetalRootArg::Constants(existing)) => {
            if existing.len() < needed {
                existing.resize(needed, 0);
            }
            existing[offset as usize..needed].copy_from_slice(words);
        }
        _ => {
            let mut buf = vec![0u32; needed];
            buf[offset as usize..needed].copy_from_slice(words);
            roots.insert(slot, MetalRootArg::Constants(buf));
        }
    }
}

impl MetalList {
    fn record_draw(&self, require_mesh: bool, kind: MetalDrawKind) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return false;
        }
        let Some(pipeline) = state.graphics_pipeline.clone() else {
            return false;
        };
        if require_mesh && pipeline.inner.object_fn == 0 {
            return false;
        }
        for rtv in &state.rtvs {
            self.retain(rtv.texture);
        }
        if let Some(dsv) = state.dsv {
            self.retain(dsv.texture);
        }
        self.retain(state.resource_heap);
        self.retain(state.sampler_heap);
        if let MetalDrawKind::Indirect { buffer, .. } = &kind {
            self.retain(*buffer);
        }
        let draw = MetalDrawOp {
            pipeline,
            roots: state.graphics_roots.clone(),
            rtvs: state.rtvs.clone(),
            dsv: state.dsv,
            resource_heap: state.resource_heap,
            sampler_heap: state.sampler_heap,
            topology: state.primitive_topology,
            viewports: state.viewports.clone(),
            scissors: state.scissors.clone(),
            blend_factor: state.blend_factor.unwrap_or([0.0; 4]),
            stencil_ref: state.stencil_ref,
            vertex_buffers: state.vertex_buffers.clone(),
            index_buffer: state.index_buffer,
            kind,
        };
        state.ops.push(MetalOp::Draw(Box::new(draw)));
        true
    }
}

impl HostCompute for MetalList {
    type RootSignature = MetalRootSignature;
    type PipelineState = MetalPipelineState;

    fn set_compute_root_signature(&self, root: &Self::RootSignature) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state.compute_root = Some(root.clone());
        }
    }

    fn set_pipeline_state(&self, pipeline: &Self::PipelineState) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return;
        }
        if pipeline.inner.is_graphics {
            state.graphics_pipeline = Some(pipeline.clone());
        } else {
            state.compute_pipeline = Some(pipeline.clone());
        }
    }

    fn set_compute_constants(&self, slot: u32, words: &[u32], offset: u32) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            set_root_constants(&mut state.compute_roots, slot, words, offset);
        }
    }

    fn set_compute_cbv(&self, slot: u32, gpu_address: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state
                .compute_roots
                .insert(slot, MetalRootArg::GpuAddress(gpu_address));
        }
    }

    fn set_compute_srv(&self, slot: u32, gpu_address: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state
                .compute_roots
                .insert(slot, MetalRootArg::GpuAddress(gpu_address));
        }
    }

    fn set_compute_uav(&self, slot: u32, gpu_address: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state
                .compute_roots
                .insert(slot, MetalRootArg::GpuAddress(gpu_address));
        }
    }

    fn dispatch(&self, x: u32, y: u32, z: u32) {
        if x == 0 || y == 0 || z == 0 {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return;
        }
        let Some(pipeline) = state.compute_pipeline.clone() else {
            return;
        };
        let roots = state.compute_roots.clone();
        let resource_heap = state.resource_heap;
        let sampler_heap = state.sampler_heap;
        self.retain(resource_heap);
        self.retain(sampler_heap);
        state.ops.push(MetalOp::Dispatch {
            pipeline,
            roots,
            resource_heap,
            sampler_heap,
            groups: [x, y, z],
            indirect: None,
        });
    }
}

impl HostGraphicsBindings for MetalList {
    type RootSignature = MetalRootSignature;
    type GpuView = MetalGpuDescriptor;

    fn set_graphics_root_signature(&self, root: &Self::RootSignature) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state.graphics_root = Some(root.clone());
        }
    }

    fn set_graphics_constants(&self, slot: u32, words: &[u32], offset: u32) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            set_root_constants(&mut state.graphics_roots, slot, words, offset);
        }
    }

    fn set_graphics_cbv(&self, slot: u32, gpu_address: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state
                .graphics_roots
                .insert(slot, MetalRootArg::GpuAddress(gpu_address));
        }
    }

    fn set_graphics_srv(&self, slot: u32, gpu_address: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state
                .graphics_roots
                .insert(slot, MetalRootArg::GpuAddress(gpu_address));
        }
    }

    fn set_graphics_uav(&self, slot: u32, gpu_address: u64) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state
                .graphics_roots
                .insert(slot, MetalRootArg::GpuAddress(gpu_address));
        }
    }

    fn set_graphics_descriptor_table(&self, slot: u32, base: &Self::GpuView) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state
                .graphics_roots
                .insert(slot, MetalRootArg::GpuAddress(base.gpu_va));
        }
    }

    fn set_compute_descriptor_table(&self, slot: u32, base: &Self::GpuView) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state
                .compute_roots
                .insert(slot, MetalRootArg::GpuAddress(base.gpu_va));
        }
    }
}

impl HostGraphics for MetalList {
    fn set_primitive_topology(&self, topology: u32) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state.primitive_topology = topology;
        }
    }

    fn set_viewports(&self, viewports: &[Viewport]) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state.viewports.clear();
            state.viewports.extend_from_slice(viewports);
        }
    }

    fn set_scissor_rects(&self, rects: &[HostRect]) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state.scissors.clear();
            state.scissors.extend_from_slice(rects);
        }
    }

    fn set_blend_factor(&self, factor: Option<[f32; 4]>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state.blend_factor = factor;
        }
    }

    fn set_stencil_ref(&self, reference: u32) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state.stencil_ref = reference;
        }
    }

    fn set_depth_bounds(&self, min: f32, max: f32) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state.depth_bounds = Some((min, max));
        }
    }

    fn set_vertex_buffers(&self, start_slot: u32, views: &[VertexBufferView]) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed {
            return;
        }
        for (i, view) in views.iter().enumerate() {
            let slot = start_slot.saturating_add(i as u32);
            if view.gpu_address == 0 {
                state.vertex_buffers.remove(&slot);
            } else {
                state.vertex_buffers.insert(slot, *view);
            }
        }
    }

    fn set_index_buffer(&self, view: Option<&IndexBufferView>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.closed {
            state.index_buffer = view.copied();
        }
    }

    fn draw_instanced(
        &self,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) {
        if vertex_count == 0 || instance_count == 0 {
            return;
        }
        self.record_draw(
            false,
            MetalDrawKind::Draw {
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            },
        );
    }

    fn draw_indexed_instanced(
        &self,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        if index_count == 0 || instance_count == 0 {
            return;
        }
        self.record_draw(
            false,
            MetalDrawKind::DrawIndexed {
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            },
        );
    }

    fn dispatch_mesh(&self, x: u32, y: u32, z: u32) -> bool {
        if x == 0 || y == 0 || z == 0 {
            return false;
        }
        self.record_draw(true, MetalDrawKind::DrawMesh { groups: [x, y, z] })
    }
}

fn metal_layer_pixel_format(pixel_format: u32) -> u32 {
    match pixel_format {
        layer_format::BGRA8_UNORM
        | layer_format::BGRA8_UNORM_SRGB
        | layer_format::RGB10A2_UNORM
        | layer_format::RGBA16_FLOAT => pixel_format,
        71 => layer_format::BGRA8_UNORM_SRGB,
        _ => layer_format::BGRA8_UNORM,
    }
}

impl MetalHost {
    /// Binds a Wine `HWND` (`isize`) to a `CAMetalLayer`-backed view for [`HostPresent`].
    #[allow(dead_code)]
    pub(crate) fn attach_window(&self, hwnd: isize) -> bool {
        if hwnd == 0 {
            return false;
        }
        let Some(present_api) = Present::get() else {
            return false;
        };
        let mut guard = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if guard
            .as_ref()
            .is_some_and(|p| p.hwnd == hwnd && p.layer != 0)
        {
            return true;
        }
        if let Some(old) = guard.take()
            && old.view != 0
        {
            // SAFETY: releasing prior Metal view before attaching a new window.
            unsafe { (present_api.ReleaseMetalView)(old.view) };
        }
        let mut layer: Handle = 0;
        // SAFETY: `hwnd` and `self.device` are valid Wine/winemetal handles.
        let view = unsafe { (present_api.CreateMetalViewFromHWND)(hwnd, self.device, &mut layer) };
        if view == 0 || layer == 0 {
            if view != 0 {
                // SAFETY: cleaning up partial view handle when layer creation failed.
                unsafe { (present_api.ReleaseMetalView)(view) };
            }
            return false;
        }
        *guard = Some(MetalPresenter { view, layer, hwnd });
        true
    }
}

impl HostPresent for MetalHost {
    type Texture = MetalTexture;

    fn present(
        &self,
        texture: &Self::Texture,
        _state: u32,
        _overlay: Option<(&Self::Texture, u32)>,
        _frame: u64,
    ) -> Option<bool> {
        if texture.handle == 0 || texture.width == 0 || texture.height == 0 {
            return None;
        }
        let present_api = Present::get()?;
        let layer = {
            let guard = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().map(|p| p.layer)
        }?;
        if layer == 0 {
            return None;
        }

        // SAFETY: winemetal present calls on our live device, queue, and attached CAMetalLayer.
        unsafe {
            let mut props = LayerProps::default();
            (present_api.MetalLayer_getProps)(layer, &mut props);
            let target_format = metal_layer_pixel_format(texture.pixel_format);
            if props.device != self.device
                || props.pixel_format != target_format
                || props.drawable_width != f64::from(texture.width)
                || props.drawable_height != f64::from(texture.height)
            {
                props.device = self.device;
                props.pixel_format = target_format;
                props.drawable_width = f64::from(texture.width);
                props.drawable_height = f64::from(texture.height);
                props.framebuffer_only = true;
                props.opaque = true;
                (present_api.MetalLayer_setProps)(layer, &props);
            }

            let pool = (self.wm.NSAutoreleasePool_alloc_init)();
            let drawable = (present_api.MetalLayer_nextDrawable)(layer);
            if drawable == 0 {
                (self.wm.NSObject_release)(pool);
                return None;
            }
            let dst_tex = (present_api.MetalDrawable_texture)(drawable);
            let cmdbuf = (self.wm.MTLCommandQueue_commandBuffer)(self.queue);
            let mut presented = false;
            if dst_tex != 0 && cmdbuf != 0 {
                let dst_w = (present_api.MTLTexture_width)(dst_tex).max(1);
                let dst_h = (present_api.MTLTexture_height)(dst_tex).max(1);
                let src_size = Size {
                    width: u64::from(texture.width).min(dst_w),
                    height: u64::from(texture.height).min(dst_h),
                    depth: 1,
                };
                let mut chain = Chain::default();
                chain.push(CmdCopyTextureToTexture {
                    base: CmdBase::new(blit::COPY_TEXTURE_TO_TEXTURE),
                    src: texture.handle,
                    src_slice: 0,
                    src_level: 0,
                    src_origin: Origin::default(),
                    src_size,
                    dst: dst_tex,
                    dst_slice: 0,
                    dst_level: 0,
                    dst_origin: Origin::default(),
                });
                let enc = (self.wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
                if enc != 0 {
                    if let Some(first) = chain.link() {
                        (self.wm.MTLBlitCommandEncoder_encodeCommands)(enc, first);
                    }
                    (self.wm.MTLCommandEncoder_endEncoding)(enc);
                    (present_api.MTLCommandBuffer_presentDrawable)(cmdbuf, drawable);
                    (self.wm.MTLCommandBuffer_commit)(cmdbuf);
                    (self.wm.MTLCommandBuffer_waitUntilCompleted)(cmdbuf);
                    presented =
                        (self.wm.MTLCommandBuffer_status)(cmdbuf) == CommandBufferStatus::Completed;
                }
            }
            (self.wm.NSObject_release)(pool);
            presented.then_some(false)
        }
    }
}

/// Dedicated opt-in env switch for the [`MetalHost`] trait-backend scaffold.
///
/// Kept separate from `TARPON_HOST=metal` (which loads `tarpon-d3d12`'s
/// D3D12-on-Metal DLL via `tools/macos/tarpon.sh`) until `MetalHost`
/// executes command lists end-to-end.
pub(crate) const GPU_BACKEND_ENV: &str = "TARPON_GPU_BACKEND";

/// Parses a [`GPU_BACKEND_ENV`] value (`"metal"` or `"mtl"`, case-insensitive).
pub(crate) fn metal_requested_from(value: Option<&str>) -> bool {
    matches!(
        value.map(str::trim),
        Some(v) if v.eq_ignore_ascii_case("metal") || v.eq_ignore_ascii_case("mtl")
    )
}

/// Returns `true` when `TARPON_GPU_BACKEND=metal` (or `mtl`) is set.
pub(crate) fn requested() -> bool {
    let value = std::env::var_os(GPU_BACKEND_ENV);
    metal_requested_from(value.as_deref().and_then(|v| v.to_str()))
}

/// The global Metal host instance, if available under Wine.
pub(crate) fn metal_host() -> Option<&'static MetalHost> {
    static METAL: OnceLock<Option<MetalHost>> = OnceLock::new();
    METAL.get_or_init(MetalHost::new).as_ref()
}

/// Returns the global Metal host scaffold only when `TARPON_GPU_BACKEND=metal`
/// is set and `winemetal` initializes under Wine.
pub(crate) fn selected_host() -> Option<&'static MetalHost> {
    requested().then(metal_host).flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_backend_switch_parses_metal_only() {
        assert!(!metal_requested_from(None));
        assert!(!metal_requested_from(Some("")));
        assert!(!metal_requested_from(Some("d3d12")));
        assert!(!metal_requested_from(Some("vulkan")));
        assert!(metal_requested_from(Some("metal")));
        assert!(metal_requested_from(Some(" Metal ")));
        assert!(metal_requested_from(Some("mtl")));
        assert!(metal_requested_from(Some("MTL")));
    }

    #[test]
    fn selected_host_matches_gpu_backend_env() {
        if requested() {
            assert_eq!(selected_host().is_some(), metal_host().is_some());
        } else {
            assert!(selected_host().is_none());
        }
    }

    #[test]
    fn metal_host_initializes_under_wine_or_skips_gracefully() {
        let Some(metal) = metal_host() else {
            eprintln!("winemetal is unavailable in this environment: test skipped");
            return;
        };
        assert_eq!(metal.kind(), BackendKind::Metal);
        assert_eq!(metal.name(), "metal");
        assert!(metal.wave32());
        assert!(metal.heap_atomics64());
        assert!(metal.mesh_support().supported());

        let default_buf = metal.default_buffer(4096).expect("default Metal buffer");
        assert_ne!(default_buf.gpu_address, 0);
        assert!(default_buf.cpu_ptr.is_null());

        let (shared_buf, shared_ptr) = metal.shared_buffer(4096).expect("shared Metal buffer");
        assert_ne!(shared_buf.gpu_address, 0);
        assert!(!shared_ptr.is_null());
        // SAFETY: shared_ptr points to at least 4096 bytes of committed shared Metal memory.
        unsafe {
            shared_ptr.cast::<u32>().write_volatile(0xCAFE_BABE);
            assert_eq!(shared_ptr.cast::<u32>().read_volatile(), 0xCAFE_BABE);
        }

        assert!(metal.upload_buffer(1024).is_some());
        assert!(metal.readback_buffer(1024).is_some());
    }

    #[test]
    #[cfg(windows)]
    fn metal_title_buffer_wraps_in_place_zero_copy() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        let Some(metal) = metal_host() else {
            eprintln!("winemetal is unavailable in this environment: test skipped");
            return;
        };

        const SIZE: usize = 64 * 1024;
        // SAFETY: allocating committed page-aligned test memory.
        let mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u32>();
        assert!(!mem.is_null());

        // Fill memory with known test pattern.
        for i in 0..(SIZE / 4) {
            // SAFETY: writing within the committed test allocation.
            unsafe { mem.add(i).write_volatile(0xDEAD_0000 + i as u32) };
        }

        // SAFETY: mem points to an aligned committed 64 KiB buffer that outlives tb.
        let tb = unsafe { metal.title_buffer(mem as usize, SIZE, true) }
            .expect("title_buffer should wrap 64 KiB memory without copy");

        assert_eq!(tb.cpu, mem.cast::<u8>());
        assert_ne!(tb.gpu, 0, "GPU address should be non-zero");
        assert_eq!(tb.offset, 0);

        for i in 0..(SIZE / 4) {
            // SAFETY: reading within the committed test allocation.
            let val = unsafe { mem.add(i).read_volatile() };
            assert_eq!(val, 0xDEAD_0000 + i as u32);
        }

        drop(tb);
        // SAFETY: freeing test memory after TitleBuffer dropped.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn metal_title_buffer_rejects_unaligned() {
        let Some(metal) = metal_host() else {
            return;
        };
        // SAFETY: checking unaligned address rejection; address is invalid and length is valid.
        let unaligned = unsafe { metal.title_buffer(0x1008, 16 * 1024, true) };
        assert!(unaligned.is_none());

        // SAFETY: checking null address rejection.
        let zero = unsafe { metal.title_buffer(0, 16 * 1024, true) };
        assert!(zero.is_none());

        // SAFETY: checking sub-16KiB size rejection.
        let too_small = unsafe { metal.title_buffer(0x10000, 4 * 1024, true) };
        assert!(too_small.is_none());
    }

    #[test]
    fn metal_commands_empty_execute_is_noop() {
        let Some(metal) = metal_host() else {
            return;
        };
        let list = metal.new_list().expect("MetalList");
        list.close();
        metal.execute(&[]);
        metal.execute(&[&list]);
    }

    #[test]
    #[cfg(windows)]
    fn metal_commands_copy_and_barrier_roundtrip() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        let Some(metal) = metal_host() else {
            eprintln!("winemetal is unavailable in this environment: test skipped");
            return;
        };

        const SIZE: usize = 64 * 1024;
        const WORDS: usize = SIZE / 4;
        // SAFETY: allocating committed page-aligned test memory for source and destination title buffers.
        let src_mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u32>();
        // SAFETY: allocating destination page-aligned memory.
        let dst_mem = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u32>();
        assert!(!src_mem.is_null() && !dst_mem.is_null());

        for i in 0..WORDS {
            // SAFETY: writing within committed allocations.
            unsafe {
                src_mem.add(i).write_volatile(0xA500_0000 + i as u32);
                dst_mem.add(i).write_volatile(0);
            }
        }

        // SAFETY: src_mem and dst_mem are 64 KiB page-aligned committed buffers that outlive tb_src and tb_dst.
        let tb_src = unsafe { metal.title_buffer(src_mem as usize, SIZE, true) }
            .expect("zero-copy source title_buffer");
        // SAFETY: dst_mem is 64 KiB page-aligned committed buffer that outlives tb_dst.
        let tb_dst = unsafe { metal.title_buffer(dst_mem as usize, SIZE, true) }
            .expect("zero-copy dest title_buffer");
        let gpu_buf = metal
            .default_buffer(SIZE as u64)
            .expect("private GPU buffer");
        let (readback_buf, readback_ptr) = metal
            .readback_buffer(SIZE as u64)
            .expect("readback Metal buffer");

        let list = metal.new_list().expect("MetalList");
        // Copy partial slice, then remainder: title_src -> GPU private -> readback + title_dst.
        let half = (SIZE / 2) as u64;
        list.copy_buffer(&gpu_buf, 0, &tb_src.buffer, 0, half);
        list.copy_buffer(&gpu_buf, half, &tb_src.buffer, half, half);
        list.buffer_barriers(
            &[(&gpu_buf, BufferState::CopyDest, BufferState::CopySource)],
            false,
        );
        list.uav_barrier();
        list.copy_whole_buffer(&readback_buf, &gpu_buf);
        list.copy_whole_buffer(&tb_dst.buffer, &gpu_buf);
        list.close();

        metal.execute(&[&list]);

        let rb_words = readback_ptr.cast::<u32>();
        for i in 0..WORDS {
            let expected = 0xA500_0000 + i as u32;
            // SAFETY: Metal command buffer completed and buffers span WORDS u32s.
            let rb = unsafe { rb_words.add(i).read_volatile() };
            // SAFETY: dst_mem is valid for WORDS u32s after Metal completion.
            let direct = unsafe { dst_mem.add(i).read_volatile() };
            assert_eq!(rb, expected, "readback mismatch at word {i}");
            assert_eq!(
                direct, expected,
                "zero-copy title dest mismatch at word {i}"
            );
        }

        drop(list);
        drop(tb_src);
        drop(tb_dst);
        // SAFETY: freeing test allocations after buffers dropped.
        unsafe {
            VirtualFree(src_mem.cast(), 0, MEM_RELEASE);
            VirtualFree(dst_mem.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn metal_descriptors_heap_samplers_and_buffer_views_roundtrip() {
        let Some(metal) = metal_host() else {
            eprintln!("winemetal is unavailable in this environment: test skipped");
            return;
        };

        assert_eq!(
            metal.descriptor_increment(DescriptorHeapKind::Resource),
            size_of::<DescriptorEntry>() as u32
        );
        assert_eq!(
            metal.descriptor_increment(DescriptorHeapKind::Sampler),
            size_of::<DescriptorEntry>() as u32
        );

        let src_heap = metal
            .create_descriptor_heap(DescriptorHeapKind::Resource, 8, false)
            .expect("source resource heap");
        let dst_heap = metal
            .create_descriptor_heap(DescriptorHeapKind::Resource, 8, true)
            .expect("shader-visible resource heap");
        let samp_heap = metal
            .create_descriptor_heap(DescriptorHeapKind::Sampler, 4, true)
            .expect("sampler heap");

        let buf = metal.default_buffer(4096).expect("default Metal buffer");
        assert!(src_heap.cpu_handle(8).ptr == 0);

        // Slot 0: raw buffer SRV (dwords 4..10 => offset 16, size 24).
        metal.create_raw_buffer_view(Some(&buf), 4, 6, false, src_heap.cpu_handle(0));
        assert_eq!(
            src_heap.read_slot(0),
            Some(DescriptorEntry::buffer(buf.gpu_address + 16, 24))
        );

        // Slot 1: structured SRV (stride 32, elements 2..6 => offset 64, size 128).
        metal.create_srv(
            Some(&buf),
            Some(&SrvDesc {
                format: 0,
                shader_4_component_mapping: 0,
                view: SrvView::Buffer {
                    first_element: 2,
                    num_elements: 4,
                    structure_byte_stride: 32,
                    raw: false,
                },
            }),
            src_heap.cpu_handle(1),
        );
        assert_eq!(
            src_heap.read_slot(1),
            Some(DescriptorEntry::buffer(buf.gpu_address + 64, 128))
        );

        // Slot 2: typed R32_FLOAT (DXGI format 41 -> 4 bytes/elem) UAV.
        metal.create_uav(
            Some(&buf),
            Some(&UavDesc {
                format: 41,
                view: UavView::Buffer {
                    first_element: 10,
                    num_elements: 16,
                    structure_byte_stride: 0,
                    counter_offset_in_bytes: 0,
                    raw: false,
                },
            }),
            src_heap.cpu_handle(2),
        );
        assert_eq!(
            src_heap.read_slot(2),
            Some(DescriptorEntry::buffer(buf.gpu_address + 40, 64))
        );

        // Slot 3: null view writes zeroed DescriptorEntry.
        metal.create_srv(None, None, src_heap.cpu_handle(3));
        assert_eq!(src_heap.read_slot(3), Some(DescriptorEntry::default()));

        // Copy descriptors individually and via contiguous simple copy into dst_heap.
        metal.copy_descriptors_simple(
            DescriptorHeapKind::Resource,
            3,
            dst_heap.cpu_handle(0),
            src_heap.cpu_handle(0),
        );
        metal.copy_descriptors(
            DescriptorHeapKind::Resource,
            &[dst_heap.cpu_handle(5), dst_heap.cpu_handle(6)],
            &[src_heap.cpu_handle(2), src_heap.cpu_handle(0)],
        );
        assert_eq!(dst_heap.read_slot(0), src_heap.read_slot(0));
        assert_eq!(dst_heap.read_slot(1), src_heap.read_slot(1));
        assert_eq!(dst_heap.read_slot(2), src_heap.read_slot(2));
        assert_eq!(dst_heap.read_slot(5), src_heap.read_slot(2));
        assert_eq!(dst_heap.read_slot(6), src_heap.read_slot(0));

        // Samplers: null default + explicit linear wrap sampler.
        metal.create_null_sampler(samp_heap.cpu_handle(0));
        let null_samp = samp_heap.read_slot(0).expect("null sampler slot");
        assert_ne!(
            null_samp.gpu_va, 0,
            "Metal sampler should have gpuResourceID"
        );

        let custom_desc = SamplerDesc {
            filter: 0x15, // MIN_MAG_MIP_LINEAR
            address_u: 1, // WRAP
            address_v: 1,
            address_w: 1,
            mip_lod_bias: 0.5,
            max_anisotropy: 1,
            comparison_func: 1,
            border_color: [0.0; 4],
            min_lod: 0.0,
            max_lod: 8.0,
        };
        metal.create_sampler(&custom_desc, samp_heap.cpu_handle(1));
        let linear_samp = samp_heap.read_slot(1).expect("linear sampler slot");
        assert_ne!(
            linear_samp.gpu_va, 0,
            "Metal sampler should have gpuResourceID"
        );
        assert_eq!(linear_samp.metadata, u64::from(0.5_f32.to_bits()));
    }

    #[test]
    fn metal_textures_copy_and_barrier_roundtrip() {
        let Some(metal) = metal_host() else {
            eprintln!("winemetal is unavailable in this environment: test skipped");
            return;
        };

        const W: u32 = 4;
        const H: u32 = 4;
        const ROW_PITCH: u32 = 256;
        const BUF_BYTES: u64 = (ROW_PITCH * H) as u64;
        const DXGI_RGBA8: u32 = 28;

        let (upload_buf, upload_ptr) = metal.upload_buffer(BUF_BYTES).expect("upload buffer");
        let (readback_buf, readback_ptr) =
            metal.readback_buffer(BUF_BYTES).expect("readback buffer");
        let tex_a: MetalResource = metal
            .texture_2d(DXGI_RGBA8, W, H, 1, 1)
            .expect("Metal texture A")
            .into();
        let tex_b: MetalResource = metal
            .texture_2d(DXGI_RGBA8, W, H, 1, 1)
            .expect("Metal texture B")
            .into();
        let upload: MetalResource = upload_buf.into();
        let readback: MetalResource = readback_buf.into();

        for y in 0..H {
            for x in 0..W {
                let px = 0xFF00_0000 | ((y * 16 + x) << 8) | (x * 17);
                let byte_off = (y * ROW_PITCH + x * 4) as usize;
                // SAFETY: `upload_ptr` spans at least `BUF_BYTES`.
                unsafe { upload_ptr.add(byte_off).cast::<u32>().write_volatile(px) };
                // SAFETY: `readback_ptr` spans at least `BUF_BYTES`.
                unsafe { readback_ptr.add(byte_off).cast::<u32>().write_volatile(0) };
            }
        }

        let footprint = TextureFootprint {
            offset: 0,
            format: DXGI_RGBA8,
            width: W,
            height: H,
            depth: 1,
            row_pitch: ROW_PITCH,
        };

        let list = metal.new_list().expect("MetalList");
        list.copy_texture_region(
            &TextureCopyLocation::Subresource {
                resource: &tex_a,
                index: 0,
            },
            0,
            0,
            0,
            &TextureCopyLocation::PlacedFootprint {
                resource: &upload,
                footprint,
            },
            None,
        );
        list.texture_barriers(&[(&tex_a, TextureState::COPY_DEST, TextureState::COPY_SOURCE)]);
        list.copy_texture_resource(&tex_b, &tex_a);
        list.texture_barriers(&[(&tex_b, TextureState::COPY_DEST, TextureState::COPY_SOURCE)]);
        list.copy_texture_region(
            &TextureCopyLocation::PlacedFootprint {
                resource: &readback,
                footprint,
            },
            0,
            0,
            0,
            &TextureCopyLocation::Subresource {
                resource: &tex_b,
                index: 0,
            },
            None,
        );
        list.close();
        metal.execute(&[&list]);

        for y in 0..H {
            for x in 0..W {
                let expected = 0xFF00_0000 | ((y * 16 + x) << 8) | (x * 17);
                let byte_off = (y * ROW_PITCH + x * 4) as usize;
                // SAFETY: `readback_ptr` completed GPU write and spans `BUF_BYTES`.
                let got = unsafe { readback_ptr.add(byte_off).cast::<u32>().read_volatile() };
                assert_eq!(got, expected, "texel mismatch at ({x}, {y})");
            }
        }
    }

    #[test]
    fn metal_render_targets_clear_and_uav_fill_roundtrip() {
        let Some(metal) = metal_host() else {
            eprintln!("winemetal is unavailable in this environment: test skipped");
            return;
        };

        const W: u32 = 4;
        const H: u32 = 4;
        const ROW_PITCH: u32 = 256;
        const TEX_BUF_BYTES: u64 = (ROW_PITCH * H) as u64;
        const DXGI_RGBA8: u32 = 28;
        const DXGI_D32_FLOAT: u32 = 40;

        let rt_tex = metal
            .render_target_2d(DXGI_RGBA8, W, H)
            .expect("Metal render-target texture");
        let ds_tex = metal
            .render_target_2d(DXGI_D32_FLOAT, W, H)
            .expect("Metal depth texture");
        let rtv = rt_tex.rtv(0);
        let dsv = ds_tex.dsv(0);
        let rt_res: MetalResource = rt_tex.into();

        let (tex_rb_buf, tex_rb_ptr) = metal
            .readback_buffer(TEX_BUF_BYTES)
            .expect("texture readback buffer");
        let tex_rb_res: MetalResource = tex_rb_buf.into();

        let priv_uav: MetalResource = metal.default_buffer(4096).expect("UAV GPU buffer").into();
        let (buf_rb, buf_rb_ptr) = metal.readback_buffer(4096).expect("UAV buffer readback");
        let buf_rb_res: MetalResource = buf_rb.into();

        let list = metal.new_list().expect("MetalList");
        list.set_render_targets(&[rtv], Some(&dsv));
        list.clear_render_target_view(&rtv, [0.2, 0.4, 0.6, 1.0], &[]);
        list.clear_depth_stencil_view(&dsv, 1, 1.0, 0, &[]);
        list.clear_unordered_access_view_uint(
            &MetalGpuDescriptor::default(),
            &MetalCpuDescriptor::default(),
            &priv_uav,
            [0xABAB_ABAB; 4],
            &[],
        );
        list.texture_barriers(&[(&rt_res, TextureState::COPY_DEST, TextureState::COPY_SOURCE)]);
        list.copy_texture_region(
            &TextureCopyLocation::PlacedFootprint {
                resource: &tex_rb_res,
                footprint: TextureFootprint {
                    offset: 0,
                    format: DXGI_RGBA8,
                    width: W,
                    height: H,
                    depth: 1,
                    row_pitch: ROW_PITCH,
                },
            },
            0,
            0,
            0,
            &TextureCopyLocation::Subresource {
                resource: &rt_res,
                index: 0,
            },
            None,
        );
        list.uav_barrier();
        list.copy_texture_resource(&buf_rb_res, &priv_uav);
        list.close();
        metal.execute(&[&list]);

        // Verify hardware Metal render-target clear ([0.2, 0.4, 0.6, 1.0] -> [51, 102, 153, 255]).
        for y in 0..H {
            for x in 0..W {
                let off = (y * ROW_PITCH + x * 4) as usize;
                // SAFETY: `tex_rb_ptr` spans `TEX_BUF_BYTES` after completed GPU execution.
                let px = unsafe { std::slice::from_raw_parts(tex_rb_ptr.add(off), 4) };
                assert_eq!(px, &[51, 102, 153, 255], "clear mismatch at ({x}, {y})");
            }
        }

        // Verify UAV buffer fill (0xABAB_ABAB) copied back cleanly.
        let rb_words = buf_rb_ptr.cast::<u32>();
        for i in 0..1024 {
            // SAFETY: `buf_rb_ptr` spans 4096 bytes after completed GPU execution.
            let word = unsafe { rb_words.add(i).read_volatile() };
            assert_eq!(word, 0xABAB_ABAB, "UAV fill mismatch at word {i}");
        }
    }

    #[test]
    fn metal_execution_heaps_and_resolve_roundtrip() {
        let Some(metal) = metal_host() else {
            eprintln!("winemetal is unavailable in this environment: test skipped");
            return;
        };

        const SRC_W: u32 = 8;
        const SRC_H: u32 = 8;
        const DST_W: u32 = 4;
        const DST_H: u32 = 4;
        const ROW_PITCH: u32 = 256;
        const DXGI_RGBA8: u32 = 28;

        let res_heap = metal
            .create_descriptor_heap(DescriptorHeapKind::Resource, 4, true)
            .expect("resource heap");
        let samp_heap = metal
            .create_descriptor_heap(DescriptorHeapKind::Sampler, 4, true)
            .expect("sampler heap");

        let src_tex = metal
            .render_target_2d(DXGI_RGBA8, SRC_W, SRC_H)
            .expect("source texture");
        let dst_tex = metal
            .texture_2d(DXGI_RGBA8, DST_W, DST_H, 1, 1)
            .expect("dest texture");
        let rtv = src_tex.rtv(0);

        let (rb_buf, rb_ptr) = metal
            .readback_buffer(u64::from(ROW_PITCH * DST_H))
            .expect("readback buffer");
        let rb_res: MetalResource = rb_buf.into();

        let indirect_buf = metal.default_buffer(64).expect("indirect args buffer");
        let sig = MetalCommandSignature {
            kind: MetalIndirectKind::Dispatch,
            byte_stride: 12,
        };

        let list = metal.new_list().expect("MetalList");
        list.set_descriptor_heaps(&[&res_heap, &samp_heap]);
        {
            let state = list.state.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(state.resource_heap, res_heap.buffer.handle);
            assert_eq!(state.sampler_heap, samp_heap.buffer.handle);
        }

        // Clear source to coral [1.0, 0.5, 0.25, 1.0], then clipped resolve into 4x4 dst.
        list.clear_render_target_view(&rtv, [1.0, 0.5, 0.25, 1.0], &[]);
        list.resolve_subresource(&dst_tex, 0, &src_tex, 0, DXGI_RGBA8, Some((DST_W, DST_H)));
        list.execute_indirect(&sig, 0, &indirect_buf, 0, None);

        let dst_res: MetalResource = dst_tex.into();
        list.texture_barriers(&[(&dst_res, TextureState::COPY_DEST, TextureState::COPY_SOURCE)]);
        list.copy_texture_region(
            &TextureCopyLocation::PlacedFootprint {
                resource: &rb_res,
                footprint: TextureFootprint {
                    offset: 0,
                    format: DXGI_RGBA8,
                    width: DST_W,
                    height: DST_H,
                    depth: 1,
                    row_pitch: ROW_PITCH,
                },
            },
            0,
            0,
            0,
            &TextureCopyLocation::Subresource {
                resource: &dst_res,
                index: 0,
            },
            None,
        );
        list.close();
        metal.execute(&[&list]);

        for y in 0..DST_H {
            for x in 0..DST_W {
                let off = (y * ROW_PITCH + x * 4) as usize;
                // SAFETY: `rb_ptr` spans readback allocation after Metal completion.
                let px = unsafe { std::slice::from_raw_parts(rb_ptr.add(off), 4) };
                assert_eq!(
                    px,
                    &[255, 128, 64, 255],
                    "resolved pixel mismatch at ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn metal_pipelines_and_compute_roundtrip() {
        let Some(metal) = metal_host() else {
            return;
        };

        // Build a VRS1 root signature covering constants, a descriptor table, root CBV,
        // 4-byte-aligned constants followed by an 8-byte-aligned root UAV.
        let mut vrs1_words: Vec<u32> = Vec::new();
        vrs1_words.push(u32::from_le_bytes(*b"VRS1"));
        vrs1_words.extend([0, 5, 0]); // flags=0, 5 params, 0 samplers
        // Param 0: 2x 32-bit constants (type 1, visibility 0)
        vrs1_words.extend([1, 0, 0, 0, 2]);
        // Param 1: Descriptor table with 1 SRV range (type 0, visibility 0)
        vrs1_words.extend([0, 0, 1, 0, 4, 0, 0, 0, 0]);
        // Param 2: Root CBV (type 2, visibility 0)
        vrs1_words.extend([2, 0, 1, 0, 0]);
        // Param 3: 1x 32-bit constant (type 1, visibility 0) -> offset 24, size 4
        vrs1_words.extend([1, 0, 2, 0, 1]);
        // Param 4: Root UAV (type 4, visibility 0) -> aligned to offset 32, size 8
        vrs1_words.extend([4, 0, 0, 0, 0]);
        let vrs1_blob: Vec<u8> = vrs1_words.iter().flat_map(|w| w.to_le_bytes()).collect();

        let root = metal
            .create_root_signature(&vrs1_blob)
            .expect("VRS1 root signature");
        assert_eq!(
            root.layout(),
            vec![(0, 8), (8, 8), (16, 8), (24, 4), (32, 8)]
        );
        assert_eq!(root.static_sampler_table_offset(), None);
        assert_eq!(root.args_len(), 40);

        // Also validate standard RTS0 (version 2) root signature decoding.
        // Header: version=2, count=1, params_at=24, samplers=0, samplers_at=0, flags=0.
        // Param 0 at 24 (12 bytes): kind=1 (CONSTANTS), vis=0, payload=36.
        // Payload at 36: reg=0, space=0, num_32bit_values=3.
        let rts0_words: [u32; 12] = [2, 1, 24, 0, 0, 0, 1, 0, 36, 0, 0, 3];
        let rts0_blob: Vec<u8> = rts0_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let rts0_root = metal
            .create_root_signature(&rts0_blob)
            .expect("RTS0 root signature");
        assert_eq!(rts0_root.layout(), vec![(0, 12)]);
        assert_eq!(rts0_root.args_len(), 16);

        // Without tarponmsc.dll loaded in test Wine prefix, invalid DXIL cleanly yields Err
        // rather than panicking.
        assert!(metal.create_compute_pipeline(&root, &[0u8; 16]).is_err());

        // Construct a synthetic pipeline carrying `root`'s layout to exercise HostCompute state
        // tracking, argument-buffer packing into a real shared Metal buffer, and execution.
        let pso = MetalPipelineState {
            inner: Arc::new(MetalPipelineStateInner {
                wm: metal.wm,
                is_graphics: false,
                compute_pso: 0,
                graphics_pso: 0,
                threads: [8, 1, 1],
                args: root.layout(),
                args_len: root.args_len(),
                static_samplers: None,
                vertex_fn: 0,
                fragment_fn: 0,
                object_fn: 0,
                dsso_info: None,
                topology_type: 0,
                sample_count: 1,
            }),
        };

        let cbv_buf = metal.default_buffer(64).expect("cbv buffer");
        let uav_buf = metal.default_buffer(64).expect("uav buffer");
        let (arg_buf, arg_ptr) = metal.shared_buffer(pso.inner.args_len).expect("arg buffer");

        let list = metal.new_list().expect("MetalList");
        list.set_compute_root_signature(&root);
        list.set_pipeline_state(&pso);
        list.set_compute_constant(0, 0x1122_3344, 0);
        list.set_compute_constant(0, 0x5566_7788, 1);
        list.set_compute_cbv(2, cbv_buf.gpu_address);
        list.set_compute_constants(3, &[0xAABB_CCDD], 0);
        list.set_compute_uav(4, uav_buf.gpu_address);
        list.dispatch(2, 1, 1);
        list.execute_indirect(
            &MetalCommandSignature {
                kind: MetalIndirectKind::Dispatch,
                byte_stride: 12,
            },
            1,
            &uav_buf,
            0,
            None,
        );

        let captured_roots = {
            let state = list.state.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(state.ops.len(), 2);
            match &state.ops[0] {
                MetalOp::Dispatch { groups, roots, .. } => {
                    assert_eq!(*groups, [2, 1, 1]);
                    roots.clone()
                }
                other => panic!("expected MetalOp::Dispatch, got {other:?}"),
            }
        };

        let mut used = Vec::new();
        pack_argument_buffer(
            arg_ptr,
            arg_buf.size,
            &pso,
            &captured_roots,
            |va| metal.lookup_buffer(va),
            &mut used,
        );
        // SAFETY: `arg_ptr` backs `arg_buf.size` (40) readable bytes.
        let packed = unsafe { std::slice::from_raw_parts(arg_ptr, 40) };
        assert_eq!(read_le_u32(packed, 0), Some(0x1122_3344));
        assert_eq!(read_le_u32(packed, 4), Some(0x5566_7788));
        assert_eq!(read_le_u32(packed, 8), Some(0)); // untouched table slot zeroed
        assert_eq!(packed[16..24], cbv_buf.gpu_address.to_le_bytes());
        assert_eq!(read_le_u32(packed, 24), Some(0xAABB_CCDD));
        assert_eq!(read_le_u32(packed, 28), Some(0)); // alignment padding before slot 4
        assert_eq!(packed[32..40], uav_buf.gpu_address.to_le_bytes());
        assert!(used.iter().any(|&(h, _)| h == cbv_buf.handle));
        assert!(used.iter().any(|&(h, _)| h == uav_buf.handle));

        list.close();
        metal.execute(&[&list]);
    }

    #[test]
    fn metal_graphics_bindings_and_draw_roundtrip() {
        let Some(metal) = metal_host() else {
            return;
        };

        let mut vrs1_words: Vec<u32> = Vec::new();
        vrs1_words.push(u32::from_le_bytes(*b"VRS1"));
        vrs1_words.extend([0, 3, 0]);
        vrs1_words.extend([1, 0, 0, 0, 2]); // slot 0: 2 constants
        vrs1_words.extend([0, 0, 1, 0, 1, 0, 0, 0, 0]); // slot 1: descriptor table
        vrs1_words.extend([2, 0, 1, 0, 0]); // slot 2: root CBV
        let vrs1_blob: Vec<u8> = vrs1_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let root = metal
            .create_root_signature(&vrs1_blob)
            .expect("graphics root signature");

        let gfx_pso = MetalPipelineState {
            inner: Arc::new(MetalPipelineStateInner {
                wm: metal.wm,
                is_graphics: true,
                compute_pso: 0,
                graphics_pso: 0,
                threads: [1, 1, 1],
                args: root.layout(),
                args_len: root.args_len(),
                static_samplers: None,
                vertex_fn: 0,
                fragment_fn: 0,
                object_fn: 0,
                dsso_info: None,
                topology_type: 3,
                sample_count: 1,
            }),
        };

        const DXGI_RGBA8: u32 = 28;
        let rt = metal
            .render_target_2d(DXGI_RGBA8, 8, 8)
            .expect("render target");
        let rtv = rt.rtv(0);
        let heap = metal
            .create_descriptor_heap(DescriptorHeapKind::Resource, 4, true)
            .expect("shader-visible heap");
        let gpu_view = heap.gpu_handle(1).expect("gpu handle");
        let vb_buf = metal.default_buffer(128).expect("vertex buffer");
        let ib_buf = metal.default_buffer(64).expect("index buffer");
        let cbv_buf = metal.default_buffer(64).expect("cbv buffer");

        let list = metal.new_list().expect("MetalList");
        list.set_descriptor_heaps(&[&heap]);
        list.set_render_targets(&[rtv], None);
        list.set_graphics_root_signature(&root);
        list.set_pipeline_state(&gfx_pso);
        list.set_graphics_constants(0, &[0x1234_5678, 0x9ABC_DEF0], 0);
        list.set_graphics_descriptor_table(1, &gpu_view);
        list.set_graphics_cbv(2, cbv_buf.gpu_address);
        list.set_primitive_topology(4);
        list.set_viewports(&[Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 8.0,
            height: 8.0,
            min_depth: 0.0,
            max_depth: 1.0,
        }]);
        list.set_scissor_rects(&[HostRect {
            left: 0,
            top: 0,
            right: 8,
            bottom: 8,
        }]);
        list.set_blend_factor(Some([0.25, 0.5, 0.75, 1.0]));
        list.set_stencil_ref(7);
        list.set_depth_bounds(0.1, 0.9);
        list.set_vertex_buffers(
            0,
            &[VertexBufferView {
                gpu_address: vb_buf.gpu_address + 16,
                size_bytes: 64,
                stride_bytes: 16,
            }],
        );
        list.set_index_buffer(Some(&IndexBufferView {
            gpu_address: ib_buf.gpu_address + 8,
            size_bytes: 32,
            format: 42,
        }));
        list.draw_instanced(3, 1, 0, 0);
        list.draw_indexed_instanced(6, 1, 0, 0, 0);
        // Without a mesh object function bound, `dispatch_mesh` cleanly returns false.
        assert!(!list.dispatch_mesh(1, 1, 1));
        list.set_compute_descriptor_table(1, &gpu_view);

        {
            let state = list.state.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(state.ops.len(), 2);
            assert_eq!(
                state.compute_roots.get(&1),
                Some(&MetalRootArg::GpuAddress(gpu_view.gpu_va))
            );
            match &state.ops[1] {
                MetalOp::Draw(draw) => {
                    assert_eq!(draw.rtvs.len(), 1);
                    assert_eq!(draw.viewports.len(), 1);
                    assert_eq!(draw.scissors.len(), 1);
                    assert_eq!(draw.stencil_ref, 7);
                    assert_eq!(
                        metal.lookup_buffer_span(draw.vertex_buffers[&0].gpu_address),
                        Some((vb_buf.handle, 16))
                    );
                    let pass = build_draw_render_pass_info(draw);
                    assert_eq!(pass.render_target_width, 8);
                    assert_eq!(pass.render_target_height, 8);
                    assert_eq!(pass.colors[0].texture, rt.handle);
                }
                other => panic!("expected MetalOp::Draw, got {other:?}"),
            }
        }

        list.close();
        metal.execute(&[&list]);
    }

    #[test]
    fn metal_present_headless_and_layer_roundtrip() {
        let Some(metal) = metal_host() else {
            return;
        };

        assert_eq!(metal_layer_pixel_format(80), layer_format::BGRA8_UNORM);
        assert_eq!(metal_layer_pixel_format(81), layer_format::BGRA8_UNORM_SRGB);
        assert_eq!(metal_layer_pixel_format(71), layer_format::BGRA8_UNORM_SRGB);
        assert_eq!(metal_layer_pixel_format(90), layer_format::RGB10A2_UNORM);
        assert_eq!(metal_layer_pixel_format(115), layer_format::RGBA16_FLOAT);

        let rt = metal
            .render_target_2d(87, 16, 16) // B8G8R8A8_UNORM
            .expect("present texture");
        // Without a bound Wine window HWND, headless presentation returns `None` cleanly.
        assert_eq!(HostPresent::present(metal, &rt, 0, None, 1), None);
        assert!(!metal.attach_window(0));
    }
}
