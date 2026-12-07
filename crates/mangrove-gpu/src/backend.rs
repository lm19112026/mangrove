//! What the platform code asks of the host GPU, as traits, so that more than
//! one graphics API can sit under it (#221).
//!
//! The console's D3D12.X runs on host D3D12, and [`crate::host::Host`] is
//! that host: one device, its direct queue and the memory it makes. These
//! traits name the parts of it the rest of the crate uses, in terms any host
//! GPU can provide. D3D12 is their first implementation and, for now, the
//! only one: its code moved behind them unchanged. A Metal host, reached from
//! Windows code through a Wine unixlib and able to put buffers over title
//! memory itself (Apple Silicon's memory is unified), is meant to be the
//! second.
//!
//! What is behind the traits so far:
//!
//! - [`HostGpu`]: what the host GPU can run, command lists, and submission.
//! - [`HostMemory`]: host buffers, by how the CPU and the GPU share them, plus
//!   in-place title buffers and residency.
//! - [`HostCommands`]: buffer copies, buffer state barriers, global
//!   shader-write barriers, and closing a list for submission.
//! - [`HostPipelines`]: host root signature, compute pipeline, and graphics/mesh
//!   pipeline creation (`docs/backend.md`, step 4).
//! - [`HostCompute`]: compute root signatures, pipelines, root arguments, and
//!   dispatches.
//! - [`HostTextures`]: texture copies (subresource, placed footprint, and
//!   whole resource) and texture state barriers.
//! - [`HostPresent`]: presenting rendered frames and optional UI overlays
//!   (`docs/backend.md`, step 5).
//! - [`HostBackend`] / [`BackendKind`]: selecting the active host backend via
//!   `MANGROVE_HOST` (`d3d12` default, `metal` planned).
//! - [`HostGraphics`]: fixed-function graphics state, vertex/index buffer
//!   bindings, draws, and mesh dispatches.
//! - [`HostRenderTargets`]: binding render/depth targets and clearing
//!   render-target, depth-stencil, and unordered-access views.
//! - [`HostExecution`]: descriptor heap binding, indirect command execution,
//!   and MSAA subresource resolves.
//! - [`HostGraphicsBindings`]: graphics root arguments (signatures, 32-bit
//!   constants, root CBVs/SRVs/UAVs) and graphics/compute descriptor tables.
//! - [`HostDescriptors`]: descriptor heap creation, descriptor copies, and
//!   sampler / raw-buffer view creation (`docs/backend.md`, step 3).
//!
//! Not yet: typed/textured views, binary pipeline archives, and GPU texture
//! detiling.
//! `docs/backend.md` lists the order they are meant to follow in.

/// Host GPU backend selected by `MANGROVE_HOST` (`docs/backend.md`, step 6).
///
/// D3D12 stays the default while the Metal backend is built out behind the
/// traits in this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum BackendKind {
    #[default]
    D3D12,
    Metal,
}

impl BackendKind {
    /// Environment variable selecting the host backend (`d3d12` or `metal`).
    pub(crate) const ENV: &str = "MANGROVE_HOST";

    /// Canonical lowercase backend name (`"d3d12"` or `"metal"`).
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::D3D12 => "d3d12",
            Self::Metal => "metal",
        }
    }

    /// Reads [`Self::ENV`], defaulting to [`BackendKind::D3D12`] when unset,
    /// empty, or unrecognized.
    pub(crate) fn from_env() -> Self {
        Self::parse_os(std::env::var_os(Self::ENV).as_deref())
    }

    /// Parses a `MANGROVE_HOST` value (`"d3d12"` / `"d3d"` or `"metal"` /
    /// `"mtl"`, ASCII case-insensitive, trimmed), falling back to D3D12.
    pub(crate) fn parse_os(value: Option<&std::ffi::OsStr>) -> Self {
        let Some(raw) = value.and_then(|v| v.to_str()) else {
            return Self::D3D12;
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "d3d12" | "d3d" => Self::D3D12,
            "metal" | "mtl" => Self::Metal,
            other => {
                tracing::warn!(
                    value = other,
                    env = Self::ENV,
                    "unknown host backend; defaulting to d3d12"
                );
                Self::D3D12
            }
        }
    }
}

/// Identifies the active host GPU backend (`docs/backend.md`, step 6).
#[allow(dead_code)]
pub(crate) trait HostBackend: Send + Sync {
    /// Active backend implementation.
    fn kind(&self) -> BackendKind;

    /// Canonical lowercase name of the active backend.
    fn name(&self) -> &'static str {
        self.kind().as_str()
    }
}

/// The host GPU: what it can run, its command lists, and its submissions.
pub(crate) trait HostGpu: Send + Sync {
    /// A host command list, recorded on one thread and then run by one
    /// submission at a time.
    type List;
    /// Why the host could not make a list.
    type Error;
    /// Submissions held off for as long as it lives ([`HostGpu::quiet`]).
    type Quiet<'a>
    where
        Self: 'a;

    /// Whether the host runs translated mesh shaders, and what it lacks if
    /// not.
    fn mesh_support(&self) -> crate::host::MeshSupport;

    /// Whether the host's waves have at most 32 lanes, so that wave64
    /// compute programs are translated for waves of 32.
    fn wave32(&self) -> bool;

    /// Whether the host runs 64-bit atomics on typed resources that shaders
    /// reach through the descriptor heap.
    fn heap_atomics64(&self) -> bool;

    /// A new list, open for recording.
    fn new_list(&self) -> Result<Self::List, Self::Error>;

    /// Holds submissions off until the result is dropped, where the host
    /// needs that while a view heap is made and filled. `None` where it does
    /// not, or where this thread holds them off already.
    fn quiet(&self) -> Option<Self::Quiet<'_>>;

    /// Runs closed lists, in order, as one submission, and waits for them.
    fn execute(&self, runs: &[&Self::List]);
}

/// A host buffer placed directly over title memory (zero-copy).
///
/// On D3D12 this is either an `OpenExistingHeapFromAddress*` placed buffer
/// (where the host supports it) or a `mach_vm_remap`-aliased write-back L0
/// buffer under D3DMetal (#207). On Metal it is a `newBufferWithBytesNoCopy`
/// buffer kept resident by `residency`.
pub(crate) struct TitleBuffer<B, R> {
    /// The host buffer backing `[address, address + len)`.
    pub buffer: B,
    /// CPU address of byte 0 of the title range (the mapped host buffer view
    /// under `mach_vm_remap`, or `address as *mut u8` for in-place heaps and
    /// Metal no-copy buffers).
    pub cpu: *mut u8,
    /// Byte offset inside `buffer` where byte 0 of the title range starts.
    pub offset: u64,
    /// Host GPU virtual address of byte 0 of the title range.
    pub gpu: u64,
    /// Keeps the underlying heap or residency-set membership alive for as
    /// long as this buffer lives. Declared after `buffer` so `buffer` drops
    /// first.
    pub residency: R,
}

/// Host buffers, by how the CPU and the GPU share them. Each mapped buffer
/// comes with the CPU address of its first byte, valid while the buffer
/// lives.
pub(crate) trait HostMemory: Send + Sync {
    /// A host buffer.
    type Buffer;
    /// Keeps an in-place [`TitleBuffer`] backing alive and resident.
    type Residency: Send + Sync;

    /// A buffer only the GPU reads and writes, ready to be copied into.
    fn default_buffer(&self, size: u64) -> Option<Self::Buffer>;

    /// A buffer the CPU writes and the GPU reads.
    fn upload_buffer(&self, size: u64) -> Option<(Self::Buffer, *mut u8)>;

    /// A buffer the GPU copies into and the CPU reads.
    fn readback_buffer(&self, size: u64) -> Option<(Self::Buffer, *mut u8)>;

    /// A buffer in memory that the CPU reads and writes quickly and that
    /// shaders read and write too: for host copies of title memory.
    fn shared_buffer(&self, size: u64) -> Option<(Self::Buffer, *mut u8)>;

    /// A zero-copy host buffer over `[address, address + len)` of title
    /// memory, or `None` when the host does not support in-place title memory
    /// or refuses this range.
    ///
    /// When `preserve_contents` is true, existing bytes in `[address, address + len)`
    /// must survive (needed when the host remaps pages rather than wrapping
    /// existing physical pages in place).
    ///
    /// # Safety
    /// `[address, address + len)` must be committed, page-aligned, owned by
    /// the caller, and stay mapped while the returned buffer lives.
    unsafe fn title_buffer(
        &self,
        address: usize,
        len: usize,
        preserve_contents: bool,
    ) -> Option<TitleBuffer<Self::Buffer, Self::Residency>>;

    /// Ensures every live in-place title buffer is resident on the host GPU
    /// before a submission runs (commits a Metal residency set; a no-op on
    /// D3D12 where heaps stay resident while held by [`Self::Residency`]).
    fn make_title_memory_resident(&self) {}
}

#[cfg(test)]
mod tests {
    use super::{HostMemory, TitleBuffer};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    struct MockBuffer(Arc<Mutex<Vec<&'static str>>>);

    impl Drop for MockBuffer {
        fn drop(&mut self) {
            self.0.lock().unwrap().push("buffer");
        }
    }

    struct MockResidency {
        live: Arc<AtomicUsize>,
        drops: Arc<Mutex<Vec<&'static str>>>,
    }

    impl Drop for MockResidency {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::Relaxed);
            self.drops.lock().unwrap().push("residency");
        }
    }

    struct MockHost {
        live: Arc<AtomicUsize>,
        commits: AtomicUsize,
        drops: Arc<Mutex<Vec<&'static str>>>,
    }

    impl HostMemory for MockHost {
        type Buffer = MockBuffer;
        type Residency = MockResidency;

        fn default_buffer(&self, _size: u64) -> Option<Self::Buffer> {
            None
        }

        fn upload_buffer(&self, _size: u64) -> Option<(Self::Buffer, *mut u8)> {
            None
        }

        fn readback_buffer(&self, _size: u64) -> Option<(Self::Buffer, *mut u8)> {
            None
        }

        fn shared_buffer(&self, _size: u64) -> Option<(Self::Buffer, *mut u8)> {
            None
        }

        unsafe fn title_buffer(
            &self,
            address: usize,
            len: usize,
            _preserve_contents: bool,
        ) -> Option<TitleBuffer<Self::Buffer, Self::Residency>> {
            if address == 0 || len == 0 {
                return None;
            }
            self.live.fetch_add(1, Ordering::Relaxed);
            Some(TitleBuffer {
                buffer: MockBuffer(self.drops.clone()),
                cpu: address as *mut u8,
                offset: 0,
                gpu: 0x1000_0000 + address as u64,
                residency: MockResidency {
                    live: self.live.clone(),
                    drops: self.drops.clone(),
                },
            })
        }

        fn make_title_memory_resident(&self) {
            self.commits.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn title_buffer_drops_buffer_before_residency_and_tracks_commits() {
        let host = MockHost {
            live: Arc::new(AtomicUsize::new(0)),
            commits: AtomicUsize::new(0),
            drops: Arc::new(Mutex::new(Vec::new())),
        };
        let mut backing = [0u8; 64];
        let tb = unsafe {
            // SAFETY: valid test stack buffer.
            host.title_buffer(backing.as_mut_ptr() as usize, backing.len(), true)
        }
        .expect("title_buffer");
        assert_eq!(host.live.load(Ordering::Relaxed), 1);
        host.make_title_memory_resident();
        assert_eq!(host.commits.load(Ordering::Relaxed), 1);
        drop(tb);
        assert_eq!(host.live.load(Ordering::Relaxed), 0);
        assert_eq!(*host.drops.lock().unwrap(), vec!["buffer", "residency"]);
    }
}

/// How the GPU uses a host buffer on either side of a barrier.
///
/// D3D12 turns these into resource-state transitions; a Metal host has no
/// per-buffer layout states and only needs execution and memory ordering
/// where a write precedes a later read or write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferState {
    /// Default / shared state between submissions and CPU refreshes.
    Common,
    /// Unordered shader writes (and read-modify-write).
    UnorderedAccess,
    /// Shader reads from any stage.
    ShaderRead,
    /// Source of a GPU copy.
    CopySource,
    /// Destination of a GPU copy.
    CopyDest,
    /// Argument buffer read by an indirect draw or dispatch.
    IndirectArgument,
}

/// Copy and barrier commands recorded into a host command list.
///
/// The first slice of command recording moved behind a trait
/// (`docs/backend.md`, step 1): buffer copies, buffer state transitions,
/// global shader-write barriers, and closing the list for submission.
/// Draws, dispatches and bindings stay on `HostList::list` until the next
/// step.
#[allow(dead_code)]
pub(crate) trait HostCommands {
    /// A host buffer, matching [`HostMemory::Buffer`].
    type Buffer;

    /// Copies `bytes` from `src` at `src_offset` into `dst` at `dst_offset`.
    fn copy_buffer(
        &self,
        dst: &Self::Buffer,
        dst_offset: u64,
        src: &Self::Buffer,
        src_offset: u64,
        bytes: u64,
    );

    /// Copies the whole `src` buffer into `dst`.
    fn copy_whole_buffer(&self, dst: &Self::Buffer, src: &Self::Buffer);

    /// Orders every shader write recorded earlier on this list before any
    /// shader read or write recorded after it.
    fn uav_barrier(&self);

    /// Moves a buffer from `before` to `after`.
    fn buffer_barrier(&self, buffer: &Self::Buffer, before: BufferState, after: BufferState) {
        self.buffer_barriers(&[(buffer, before, after)], false);
    }

    /// Batches buffer transitions (and, when `with_uav` is true, a global
    /// shader-write barrier) into one host barrier call.
    fn buffer_barriers(
        &self,
        transitions: &[(&Self::Buffer, BufferState, BufferState)],
        with_uav: bool,
    );

    /// Closes the list so [`HostGpu::execute`] can run it.
    fn close(&self);
}

/// Per-render-target blend state (`D3D12_RENDER_TARGET_BLEND_DESC`,
/// `docs/backend.md`, step 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct RenderTargetBlendDesc {
    /// Whether blending is enabled for this target.
    pub(crate) blend_enable: bool,
    /// Whether logic operations are enabled for this target.
    pub(crate) logic_op_enable: bool,
    /// Source color blend factor (`D3D12_BLEND`).
    pub(crate) src_blend: i32,
    /// Destination color blend factor (`D3D12_BLEND`).
    pub(crate) dst_blend: i32,
    /// Color blend operation (`D3D12_BLEND_OP`).
    pub(crate) blend_op: i32,
    /// Source alpha blend factor (`D3D12_BLEND`).
    pub(crate) src_blend_alpha: i32,
    /// Destination alpha blend factor (`D3D12_BLEND`).
    pub(crate) dst_blend_alpha: i32,
    /// Alpha blend operation (`D3D12_BLEND_OP`).
    pub(crate) blend_op_alpha: i32,
    /// Logic operation (`D3D12_LOGIC_OP`).
    pub(crate) logic_op: i32,
    /// Color channel write mask (`D3D12_COLOR_WRITE_ENABLE`).
    pub(crate) write_mask: u8,
}

/// Output-merger blend state (`D3D12_BLEND_DESC`, `docs/backend.md`, step 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct BlendDesc {
    /// Enables alpha-to-coverage multisampling.
    pub(crate) alpha_to_coverage_enable: bool,
    /// Uses distinct blend state per render target when true.
    pub(crate) independent_blend_enable: bool,
    /// Blend states for up to 8 bound render targets.
    pub(crate) render_targets: [RenderTargetBlendDesc; 8],
}

/// Fixed-function rasterizer state (`D3D12_RASTERIZER_DESC`, `docs/backend.md`,
/// step 4).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct RasterizerDesc {
    /// Fill mode (`D3D12_FILL_MODE`).
    pub(crate) fill_mode: i32,
    /// Triangle culling mode (`D3D12_CULL_MODE`).
    pub(crate) cull_mode: i32,
    /// Front-facing winding order.
    pub(crate) front_counter_clockwise: bool,
    /// Constant depth bias.
    pub(crate) depth_bias: i32,
    /// Maximum depth bias clamp.
    pub(crate) depth_bias_clamp: f32,
    /// Depth bias factor scaled by polygon slope.
    pub(crate) slope_scaled_depth_bias: f32,
    /// Enables depth-buffer clipping.
    pub(crate) depth_clip_enable: bool,
    /// Enables multisample antialiasing rules.
    pub(crate) multisample_enable: bool,
    /// Enables antialiased line rasterization.
    pub(crate) antialiased_line_enable: bool,
    /// Forced sample count when UAV-only rasterizing.
    pub(crate) forced_sample_count: u32,
    /// Conservative rasterization mode (`D3D12_CONSERVATIVE_RASTERIZATION_MODE`).
    pub(crate) conservative_raster: i32,
}

/// Stencil test reactions for front or back faces (`D3D12_DEPTH_STENCILOP_DESC`,
/// `docs/backend.md`, step 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct StencilOpDesc {
    /// Action when stencil test fails (`D3D12_STENCIL_OP`).
    pub(crate) fail_op: i32,
    /// Action when stencil passes and depth fails (`D3D12_STENCIL_OP`).
    pub(crate) depth_fail_op: i32,
    /// Action when both stencil and depth pass (`D3D12_STENCIL_OP`).
    pub(crate) pass_op: i32,
    /// Comparison function (`D3D12_COMPARISON_FUNC`).
    pub(crate) func: i32,
}

/// Depth and stencil state (`D3D12_DEPTH_STENCIL_DESC1`, `docs/backend.md`,
/// step 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct DepthStencilDesc {
    /// Enables depth testing.
    pub(crate) depth_enable: bool,
    /// Depth write mask (`D3D12_DEPTH_WRITE_MASK`).
    pub(crate) depth_write_mask: i32,
    /// Depth comparison function (`D3D12_COMPARISON_FUNC`).
    pub(crate) depth_func: i32,
    /// Enables stencil testing.
    pub(crate) stencil_enable: bool,
    /// Mask applied when reading stencil bits.
    pub(crate) stencil_read_mask: u8,
    /// Mask applied when writing stencil bits.
    pub(crate) stencil_write_mask: u8,
    /// Front-facing stencil operations.
    pub(crate) front_face: StencilOpDesc,
    /// Back-facing stencil operations.
    pub(crate) back_face: StencilOpDesc,
    /// Enables hardware depth-bounds testing (`OMSetDepthBounds`).
    pub(crate) depth_bounds_test_enable: bool,
}

/// One vertex-input layout element (`D3D12_INPUT_ELEMENT_DESC`,
/// `docs/backend.md`, step 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct InputElementDesc<'a> {
    /// HLSL semantic name (null-terminated for zero-copy D3D12 translation).
    pub(crate) semantic_name: &'a std::ffi::CStr,
    /// HLSL semantic index.
    pub(crate) semantic_index: u32,
    /// Element `DXGI_FORMAT` value.
    pub(crate) format: u32,
    /// Input assembler vertex buffer slot.
    pub(crate) input_slot: u32,
    /// Byte offset from the start of a vertex, or `u32::MAX` (`D3D12_APPEND_ALIGNED_ELEMENT`).
    pub(crate) aligned_byte_offset: u32,
    /// True for per-instance stepping; false for per-vertex stepping.
    pub(crate) per_instance: bool,
    /// Instances to draw before stepping per-instance data.
    pub(crate) instance_data_step_rate: u32,
}

/// Pre-rasterization shader stages of a graphics pipeline (`docs/backend.md`,
/// step 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GraphicsPipelineStages<'a> {
    /// Classic vertex (+ optional geometry) shader stages and input layout.
    Vertex {
        /// Vertex shader DXIL/DXBC bytecode.
        vs: &'a [u8],
        /// Optional geometry shader bytecode (empty when unused).
        gs: &'a [u8],
        /// Vertex input element descriptions.
        inputs: &'a [InputElementDesc<'a>],
        /// Primitive restart strip-cut value (`D3D12_INDEX_BUFFER_STRIP_CUT_VALUE`).
        strip_cut: i32,
    },
    /// Mesh-shader pipeline stage (`DXIL` mesh shader).
    Mesh {
        /// Mesh shader bytecode.
        ms: &'a [u8],
    },
}

/// Complete host-independent description for compiling a graphics or mesh
/// pipeline state (`docs/backend.md`, step 4).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GraphicsPipelineDesc<'a> {
    /// Pre-rasterization stage configuration (vertex+geometry or mesh).
    pub(crate) stages: GraphicsPipelineStages<'a>,
    /// Pixel shader bytecode (empty when depth-only / UAV-only).
    pub(crate) ps: &'a [u8],
    /// Output-merger blend state.
    pub(crate) blend: BlendDesc,
    /// Multisample coverage mask.
    pub(crate) sample_mask: u32,
    /// Fixed-function rasterizer state.
    pub(crate) rasterizer: RasterizerDesc,
    /// Depth, stencil, and depth-bounds state.
    pub(crate) depth_stencil: DepthStencilDesc,
    /// Primitive topology class (`D3D12_PRIMITIVE_TOPOLOGY_TYPE`).
    pub(crate) topology_type: i32,
    /// Number of active render-target formats in `rtv_formats`.
    pub(crate) num_render_targets: u32,
    /// Render-target `DXGI_FORMAT` values.
    pub(crate) rtv_formats: [u32; 8],
    /// Depth-stencil `DXGI_FORMAT` value.
    pub(crate) dsv_format: u32,
    /// MSAA sample count.
    pub(crate) sample_count: u32,
    /// MSAA sample quality level.
    pub(crate) sample_quality: u32,
}

/// Root signature and compiled pipeline creation (`docs/backend.md`, step 4).
#[allow(dead_code)]
pub(crate) trait HostPipelines: Send + Sync {
    /// A host root signature (`ID3D12RootSignature` under D3D12).
    type RootSignature;
    /// A compiled pipeline state object (`ID3D12PipelineState` under D3D12).
    type PipelineState;
    /// Why root signature or pipeline creation failed.
    type PipelineError;

    /// Creates a root signature from serialized root signature bytes (or an
    /// embedded DXBC/DXIL container).
    fn create_root_signature(
        &self,
        blob: &[u8],
    ) -> Result<Self::RootSignature, Self::PipelineError>;

    /// Compiles/creates a compute pipeline state from `root` and DXIL/DXBC
    /// shader `bytecode`.
    fn create_compute_pipeline(
        &self,
        root: &Self::RootSignature,
        bytecode: &[u8],
    ) -> Result<Self::PipelineState, Self::PipelineError>;

    /// Compiles/creates a graphics or mesh pipeline state from `root` and
    /// `desc`.
    fn create_graphics_pipeline(
        &self,
        root: &Self::RootSignature,
        desc: &GraphicsPipelineDesc<'_>,
    ) -> Result<Self::PipelineState, Self::PipelineError>;
}

/// Compute pipeline, root argument, and dispatch commands recorded into a
/// host command list (`docs/backend.md`, step 1).
#[allow(dead_code)]
pub(crate) trait HostCompute {
    /// A host root signature.
    type RootSignature;
    /// A host pipeline state.
    type PipelineState;

    /// Binds the compute root signature.
    fn set_compute_root_signature(&self, root: &Self::RootSignature);

    /// Binds a pipeline state.
    fn set_pipeline_state(&self, pipeline: &Self::PipelineState);

    /// Sets `words` as consecutive 32-bit compute root constants starting at
    /// `offset` dwords in root parameter `slot`.
    fn set_compute_constants(&self, slot: u32, words: &[u32], offset: u32);

    /// Sets a single 32-bit compute root constant at `offset` dwords in `slot`.
    fn set_compute_constant(&self, slot: u32, value: u32, offset: u32) {
        self.set_compute_constants(slot, &[value], offset);
    }

    /// Sets a compute root constant buffer view by host GPU virtual address.
    fn set_compute_cbv(&self, slot: u32, gpu_address: u64);

    /// Sets a compute root shader resource view by host GPU virtual address.
    fn set_compute_srv(&self, slot: u32, gpu_address: u64);

    /// Sets a compute root unordered access view by host GPU virtual address.
    fn set_compute_uav(&self, slot: u32, gpu_address: u64);

    /// Dispatches `x` by `y` by `z` compute thread groups.
    fn dispatch(&self, x: u32, y: u32, z: u32);
}

/// D3D12 resource state bits for a host texture barrier.
///
/// Wraps the state bitmask directly so arbitrary tracked read-state
/// combinations pass through unchanged until non-D3D12 hosts translate them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextureState(pub(crate) u32);

#[allow(dead_code)]
impl TextureState {
    pub(crate) const COMMON: Self = Self(0);
    pub(crate) const UNORDERED_ACCESS: Self = Self(0x8);
    pub(crate) const NON_PIXEL_SHADER_RESOURCE: Self = Self(0x40);
    pub(crate) const PIXEL_SHADER_RESOURCE: Self = Self(0x80);
    pub(crate) const SHADER_RESOURCE: Self = Self(0x40 | 0x80);
    pub(crate) const COPY_DEST: Self = Self(0x400);
    pub(crate) const COPY_SOURCE: Self = Self(0x800);
}

/// A placed texture subresource footprint inside a host buffer, matching
/// D3D12's `D3D12_PLACED_SUBRESOURCE_FOOTPRINT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextureFootprint {
    pub(crate) offset: u64,
    pub(crate) format: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) row_pitch: u32,
}

/// An axis-aligned sub-box within a texture or placed footprint, matching
/// D3D12's `D3D12_BOX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextureBox {
    pub(crate) left: u32,
    pub(crate) top: u32,
    pub(crate) front: u32,
    pub(crate) right: u32,
    pub(crate) bottom: u32,
    pub(crate) back: u32,
}

/// Which part of a host resource a texture copy reads from or writes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextureCopyLocation<'a, R> {
    /// Subresource `index` of a host texture.
    Subresource { resource: &'a R, index: u32 },
    /// A linear texture footprint placed inside a host buffer.
    PlacedFootprint {
        resource: &'a R,
        footprint: TextureFootprint,
    },
}

/// Texture copies and texture state transitions recorded on a command list
/// (`docs/backend.md`, step 1).
#[allow(dead_code)]
pub(crate) trait HostTextures {
    /// A host texture or staging/readback buffer.
    type Resource;

    /// Moves a texture from `before` to `after`.
    fn texture_barrier(
        &self,
        resource: &Self::Resource,
        before: TextureState,
        after: TextureState,
    ) {
        self.texture_barriers(&[(resource, before, after)]);
    }

    /// Batches texture state transitions into one host barrier call.
    fn texture_barriers(&self, transitions: &[(&Self::Resource, TextureState, TextureState)]);

    /// Copies `src` (subresource or placed buffer footprint) into `dst` at
    /// texel coordinates `(x, y, z)`, optionally restricted to `src_box`.
    fn copy_texture_region(
        &self,
        dst: &TextureCopyLocation<'_, Self::Resource>,
        x: u32,
        y: u32,
        z: u32,
        src: &TextureCopyLocation<'_, Self::Resource>,
        src_box: Option<&TextureBox>,
    );

    /// Copies the whole `src` texture into `dst`.
    fn copy_texture_resource(&self, dst: &Self::Resource, src: &Self::Resource);
}

/// Frame presentation onto the host output (`docs/backend.md`, step 5).
#[allow(dead_code)]
pub(crate) trait HostPresent: Send + Sync {
    /// A host texture resource (`ID3D12Resource` under D3D12).
    type Texture;

    /// Presents `texture` (currently in `state`) for `frame`, optionally
    /// blending `overlay` (with its state). Returns `None` when nothing was
    /// presented, or `Some(black)` where diagnostics report black frames.
    fn present(
        &self,
        texture: &Self::Texture,
        state: u32,
        overlay: Option<(&Self::Texture, u32)>,
        frame: u64,
    ) -> Option<bool>;
}

/// A rasterizer viewport matching `D3D12_VIEWPORT`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Viewport {
    pub(crate) top_left_x: f32,
    pub(crate) top_left_y: f32,
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) min_depth: f32,
    pub(crate) max_depth: f32,
}

/// An integer scissor rectangle matching Win32 `RECT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostRect {
    pub(crate) left: i32,
    pub(crate) top: i32,
    pub(crate) right: i32,
    pub(crate) bottom: i32,
}

/// An axis-aligned integer clear rectangle matching Win32 `RECT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClearRect {
    pub(crate) left: i32,
    pub(crate) top: i32,
    pub(crate) right: i32,
    pub(crate) bottom: i32,
}

/// A vertex buffer slice bound to an input slot (`D3D12_VERTEX_BUFFER_VIEW`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexBufferView {
    pub(crate) gpu_address: u64,
    pub(crate) size_bytes: u32,
    pub(crate) stride_bytes: u32,
}

/// An index buffer slice (`D3D12_INDEX_BUFFER_VIEW`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexBufferView {
    pub(crate) gpu_address: u64,
    pub(crate) size_bytes: u32,
    pub(crate) format: u32,
}

/// Fixed-function graphics state, input assembly, and draw calls recorded on
/// a host command list (`docs/backend.md`, step 1).
#[allow(dead_code)]
pub(crate) trait HostGraphics {
    /// Sets the primitive topology enum value (`D3D_PRIMITIVE_TOPOLOGY`).
    fn set_primitive_topology(&self, topology: u32);

    /// Sets the active rasterizer viewports.
    fn set_viewports(&self, viewports: &[Viewport]);

    /// Sets the active scissor rectangles.
    fn set_scissor_rects(&self, rects: &[HostRect]);

    /// Sets or clears the output-merger blend factor.
    fn set_blend_factor(&self, factor: Option<[f32; 4]>);

    /// Sets the output-merger stencil reference value.
    fn set_stencil_ref(&self, reference: u32);

    /// Sets the depth-bounds test range when supported on this list.
    fn set_depth_bounds(&self, min: f32, max: f32);

    /// Binds vertex buffer views starting at `start_slot`.
    fn set_vertex_buffers(&self, start_slot: u32, views: &[VertexBufferView]);

    /// Binds or clears the index buffer view.
    fn set_index_buffer(&self, view: Option<&IndexBufferView>);

    /// Records a non-indexed instanced draw.
    fn draw_instanced(
        &self,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    );

    /// Records an indexed instanced draw.
    fn draw_indexed_instanced(
        &self,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    );

    /// Records a mesh-shader dispatch; returns `false` if mesh shading is
    /// unavailable on this list.
    fn dispatch_mesh(&self, x: u32, y: u32, z: u32) -> bool;
}

/// Output-merger target bindings and view clear commands recorded on a host
/// command list (`docs/backend.md`, step 1).
#[allow(dead_code)]
pub(crate) trait HostRenderTargets {
    /// A host texture or buffer (`ID3D12Resource` under D3D12).
    type Resource;
    /// A host render-target view handle (`D3D12_CPU_DESCRIPTOR_HANDLE` under D3D12).
    type RenderTargetView;
    /// A host depth-stencil view handle (`D3D12_CPU_DESCRIPTOR_HANDLE` under D3D12).
    type DepthStencilView;
    /// A CPU-only descriptor handle for unordered-access clears.
    type CpuView;
    /// A shader-visible GPU descriptor handle for unordered-access clears.
    type GpuView;

    /// Binds render targets and an optional depth-stencil target on the list.
    fn set_render_targets(
        &self,
        rtvs: &[Self::RenderTargetView],
        dsv: Option<&Self::DepthStencilView>,
    );

    /// Clears a render-target view to `color`, optionally restricted to `rects`.
    fn clear_render_target_view(
        &self,
        rtv: &Self::RenderTargetView,
        color: [f32; 4],
        rects: &[ClearRect],
    );

    /// Clears depth and/or stencil planes of `dsv`, optionally restricted to `rects`.
    fn clear_depth_stencil_view(
        &self,
        dsv: &Self::DepthStencilView,
        clear_flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[ClearRect],
    );

    /// Clears an unordered-access view with float `values`.
    fn clear_unordered_access_view_float(
        &self,
        gpu: &Self::GpuView,
        cpu: &Self::CpuView,
        resource: &Self::Resource,
        values: [f32; 4],
        rects: &[ClearRect],
    );

    /// Clears an unordered-access view with unsigned-int `values`.
    fn clear_unordered_access_view_uint(
        &self,
        gpu: &Self::GpuView,
        cpu: &Self::CpuView,
        resource: &Self::Resource,
        values: [u32; 4],
        rects: &[ClearRect],
    );
}

/// Descriptor heap binding, indirect command execution, and subresource
/// resolves recorded on a host command list (`docs/backend.md`, step 1).
#[allow(dead_code)]
pub(crate) trait HostExecution {
    /// A host buffer (`ID3D12Resource` under D3D12).
    type Buffer;
    /// A host texture (`ID3D12Resource` under D3D12).
    type Texture;
    /// A shader-visible descriptor heap (`ID3D12DescriptorHeap` under D3D12).
    type DescriptorHeap;
    /// A host command signature (`ID3D12CommandSignature` under D3D12).
    type CommandSignature;

    /// Binds shader-visible descriptor heaps (`CBV_SRV_UAV` and/or `SAMPLER`).
    fn set_descriptor_heaps(&self, heaps: &[&Self::DescriptorHeap]);

    /// Executes up to `max_count` GPU-generated commands described by
    /// `signature` starting at `args_offset` in `args` (optionally clamped by
    /// a GPU count buffer).
    fn execute_indirect(
        &self,
        signature: &Self::CommandSignature,
        max_count: u32,
        args: &Self::Buffer,
        args_offset: u64,
        count: Option<(&Self::Buffer, u64)>,
    );

    /// Resolves MSAA `src` subresource into `dst` subresource, clipping to
    /// `clip_region` `(width, height)` when source and destination sizes differ.
    fn resolve_subresource(
        &self,
        dst: &Self::Texture,
        dst_subresource: u32,
        src: &Self::Texture,
        src_subresource: u32,
        format: u32,
        clip_region: Option<(u32, u32)>,
    );
}

/// Graphics root arguments and compute/graphics descriptor table bindings
/// recorded on a host command list (`docs/backend.md`, step 1).
#[allow(dead_code)]
pub(crate) trait HostGraphicsBindings {
    /// A compiled root signature (`ID3D12RootSignature` under D3D12).
    type RootSignature;
    /// A shader-visible descriptor handle (`D3D12_GPU_DESCRIPTOR_HANDLE` under D3D12).
    type GpuView;

    /// Binds the graphics root signature for subsequent draws.
    fn set_graphics_root_signature(&self, root: &Self::RootSignature);

    /// Writes `words` (32-bit dwords) into root parameter `slot` starting at
    /// dword `offset` for the graphics pipeline.
    fn set_graphics_constants(&self, slot: u32, words: &[u32], offset: u32);

    /// Writes one 32-bit `value` into graphics root parameter `slot` at dword
    /// `offset`.
    fn set_graphics_constant(&self, slot: u32, value: u32, offset: u32) {
        self.set_graphics_constants(slot, &[value], offset);
    }

    /// Binds a GPU virtual address as a graphics root constant buffer view.
    fn set_graphics_cbv(&self, slot: u32, gpu_address: u64);

    /// Binds a GPU virtual address as a graphics root shader resource view.
    fn set_graphics_srv(&self, slot: u32, gpu_address: u64);

    /// Binds a GPU virtual address as a graphics root unordered access view.
    fn set_graphics_uav(&self, slot: u32, gpu_address: u64);

    /// Binds a descriptor table base handle on the graphics pipeline.
    fn set_graphics_descriptor_table(&self, slot: u32, base: &Self::GpuView);

    /// Binds a descriptor table base handle on the compute pipeline.
    fn set_compute_descriptor_table(&self, slot: u32, base: &Self::GpuView);
}

/// Which kind of host descriptor heap is created or copied (`docs/backend.md`,
/// step 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DescriptorHeapKind {
    /// CBV, SRV, and UAV descriptors.
    Resource,
    /// Sampler descriptors.
    Sampler,
}

/// Host-independent sampler descriptor (`D3D12_SAMPLER_DESC`,
/// `docs/backend.md`, step 3).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct SamplerDesc {
    /// Sampling filter (`D3D12_FILTER`).
    pub(crate) filter: i32,
    /// U-coordinate addressing mode (`D3D12_TEXTURE_ADDRESS_MODE`).
    pub(crate) address_u: i32,
    /// V-coordinate addressing mode (`D3D12_TEXTURE_ADDRESS_MODE`).
    pub(crate) address_v: i32,
    /// W-coordinate addressing mode (`D3D12_TEXTURE_ADDRESS_MODE`).
    pub(crate) address_w: i32,
    /// Mipmap LOD bias.
    pub(crate) mip_lod_bias: f32,
    /// Maximum anisotropy clamp.
    pub(crate) max_anisotropy: u32,
    /// Depth comparison function (`D3D12_COMPARISON_FUNC`).
    pub(crate) comparison_func: i32,
    /// Border color RGBA.
    pub(crate) border_color: [f32; 4],
    /// Minimum LOD clamp.
    pub(crate) min_lod: f32,
    /// Maximum LOD clamp.
    pub(crate) max_lod: f32,
}

/// Dimension-specific shader resource view parameters (`docs/backend.md`, step 3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum SrvView {
    /// Buffer SRV (raw, typed, or structured).
    Buffer {
        /// Index of the first element in the view.
        first_element: u64,
        /// Number of elements in the view.
        num_elements: u32,
        /// Byte stride per element for structured buffers (0 otherwise).
        structure_byte_stride: u32,
        /// True for `R32_TYPELESS` raw byte-address buffer views.
        raw: bool,
    },
    /// 1D texture SRV.
    Texture1D {
        /// Most detailed mip level.
        most_detailed_mip: u32,
        /// Number of mip levels (`u32::MAX` for all remaining).
        mip_levels: u32,
        /// Minimum LOD clamp.
        resource_min_lod_clamp: f32,
    },
    /// 1D texture array SRV.
    Texture1DArray {
        /// Most detailed mip level.
        most_detailed_mip: u32,
        /// Number of mip levels (`u32::MAX` for all remaining).
        mip_levels: u32,
        /// First array slice.
        first_array_slice: u32,
        /// Number of array slices.
        array_size: u32,
        /// Minimum LOD clamp.
        resource_min_lod_clamp: f32,
    },
    /// 2D texture SRV.
    Texture2D {
        /// Most detailed mip level.
        most_detailed_mip: u32,
        /// Number of mip levels (`u32::MAX` for all remaining).
        mip_levels: u32,
        /// Plane slice index.
        plane_slice: u32,
        /// Minimum LOD clamp.
        resource_min_lod_clamp: f32,
    },
    /// 2D texture array SRV.
    Texture2DArray {
        /// Most detailed mip level.
        most_detailed_mip: u32,
        /// Number of mip levels (`u32::MAX` for all remaining).
        mip_levels: u32,
        /// First array slice.
        first_array_slice: u32,
        /// Number of array slices.
        array_size: u32,
        /// Plane slice index.
        plane_slice: u32,
        /// Minimum LOD clamp.
        resource_min_lod_clamp: f32,
    },
    /// Multisampled 2D texture SRV.
    Texture2DMS,
    /// Multisampled 2D texture array SRV.
    Texture2DMSArray {
        /// First array slice.
        first_array_slice: u32,
        /// Number of array slices.
        array_size: u32,
    },
    /// 3D volume texture SRV.
    Texture3D {
        /// Most detailed mip level.
        most_detailed_mip: u32,
        /// Number of mip levels (`u32::MAX` for all remaining).
        mip_levels: u32,
        /// Minimum LOD clamp.
        resource_min_lod_clamp: f32,
    },
    /// Cube texture SRV.
    TextureCube {
        /// Most detailed mip level.
        most_detailed_mip: u32,
        /// Number of mip levels (`u32::MAX` for all remaining).
        mip_levels: u32,
        /// Minimum LOD clamp.
        resource_min_lod_clamp: f32,
    },
    /// Cube texture array SRV.
    TextureCubeArray {
        /// Most detailed mip level.
        most_detailed_mip: u32,
        /// Number of mip levels (`u32::MAX` for all remaining).
        mip_levels: u32,
        /// First 2D array face.
        first_2d_array_face: u32,
        /// Number of cubes.
        num_cubes: u32,
        /// Minimum LOD clamp.
        resource_min_lod_clamp: f32,
    },
}

/// Host-independent shader resource view descriptor
/// (`D3D12_SHADER_RESOURCE_VIEW_DESC`, `docs/backend.md`, step 3).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SrvDesc {
    /// `DXGI_FORMAT` value.
    pub(crate) format: u32,
    /// Component swizzle (`D3D12_SHADER_COMPONENT_MAPPING`).
    pub(crate) shader_4_component_mapping: u32,
    /// Dimension-specific parameters.
    pub(crate) view: SrvView,
}

/// Dimension-specific unordered access view parameters (`docs/backend.md`, step 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UavView {
    /// Buffer UAV (raw, typed, or structured).
    Buffer {
        /// Index of the first element in the view.
        first_element: u64,
        /// Number of elements in the view.
        num_elements: u32,
        /// Byte stride per element for structured buffers (0 otherwise).
        structure_byte_stride: u32,
        /// Byte offset of the append/consume counter (0 when unused).
        counter_offset_in_bytes: u64,
        /// True for `R32_TYPELESS` raw byte-address buffer views.
        raw: bool,
    },
    /// 1D texture UAV.
    Texture1D {
        /// Mipmap slice index.
        mip_slice: u32,
    },
    /// 1D texture array UAV.
    Texture1DArray {
        /// Mipmap slice index.
        mip_slice: u32,
        /// First array slice.
        first_array_slice: u32,
        /// Number of array slices.
        array_size: u32,
    },
    /// 2D texture UAV.
    Texture2D {
        /// Mipmap slice index.
        mip_slice: u32,
        /// Plane slice index.
        plane_slice: u32,
    },
    /// 2D texture array UAV.
    Texture2DArray {
        /// Mipmap slice index.
        mip_slice: u32,
        /// First array slice.
        first_array_slice: u32,
        /// Number of array slices.
        array_size: u32,
        /// Plane slice index.
        plane_slice: u32,
    },
    /// 3D volume texture UAV.
    Texture3D {
        /// Mipmap slice index.
        mip_slice: u32,
        /// First depth slice.
        first_w_slice: u32,
        /// Number of depth slices.
        w_size: u32,
    },
}

/// Host-independent unordered access view descriptor
/// (`D3D12_UNORDERED_ACCESS_VIEW_DESC`, `docs/backend.md`, step 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UavDesc {
    /// `DXGI_FORMAT` value.
    pub(crate) format: u32,
    /// Dimension-specific parameters.
    pub(crate) view: UavView,
}

/// Host descriptor heaps, descriptor copies, and descriptor writes
/// (`docs/backend.md`, step 3).
#[allow(dead_code)]
pub(crate) trait HostDescriptors: Send + Sync {
    /// A host buffer (`ID3D12Resource` under D3D12).
    type Buffer;
    /// A host descriptor heap (`ID3D12DescriptorHeap` under D3D12).
    type DescriptorHeap;
    /// A CPU-addressable descriptor handle (`D3D12_CPU_DESCRIPTOR_HANDLE` under D3D12).
    type CpuDescriptor: Copy;
    /// Why the host could not create a descriptor heap.
    type DescriptorError;

    /// Allocates a descriptor heap holding `count` slots of `kind`.
    fn create_descriptor_heap(
        &self,
        kind: DescriptorHeapKind,
        count: u32,
        shader_visible: bool,
    ) -> Result<Self::DescriptorHeap, Self::DescriptorError>;

    /// Stride in bytes between consecutive descriptor slots of `kind`.
    fn descriptor_increment(&self, kind: DescriptorHeapKind) -> u32;

    /// Copies individual single-slot descriptors from `srcs` into `dsts`.
    fn copy_descriptors(
        &self,
        kind: DescriptorHeapKind,
        dsts: &[Self::CpuDescriptor],
        srcs: &[Self::CpuDescriptor],
    );

    /// Copies contiguous descriptor ranges `(dsts[i], srcs[i], counts[i])`.
    fn copy_descriptor_ranges(
        &self,
        kind: DescriptorHeapKind,
        dsts: &[Self::CpuDescriptor],
        srcs: &[Self::CpuDescriptor],
        counts: &[u32],
    ) {
        for ((&dst, &src), &count) in dsts.iter().zip(srcs).zip(counts) {
            if count > 0 {
                self.copy_descriptors_simple(kind, count, dst, src);
            }
        }
    }

    /// Copies `count` contiguous descriptor slots starting at `src_start` into
    /// `dst_start`.
    fn copy_descriptors_simple(
        &self,
        kind: DescriptorHeapKind,
        count: u32,
        dst_start: Self::CpuDescriptor,
        src_start: Self::CpuDescriptor,
    );

    /// Writes a default point sampler at `at`.
    fn create_null_sampler(&self, at: Self::CpuDescriptor);

    /// Writes a raw (`R32_TYPELESS`) buffer SRV or UAV spanning `dwords` words
    /// starting at `first_dword` (or a null raw buffer view when `buffer` is
    /// `None`) at `at`.
    fn create_raw_buffer_view(
        &self,
        buffer: Option<&Self::Buffer>,
        first_dword: u64,
        dwords: u32,
        uav: bool,
        at: Self::CpuDescriptor,
    );

    /// Writes a sampler descriptor described by `desc` at `at`.
    fn create_sampler(&self, desc: &SamplerDesc, at: Self::CpuDescriptor);

    /// Writes a shader resource view described by `desc` (or the resource's
    /// default view when `desc` is `None`) for `resource` (or a null view when
    /// `resource` is `None`) at `at`.
    fn create_srv(
        &self,
        resource: Option<&Self::Buffer>,
        desc: Option<&SrvDesc>,
        at: Self::CpuDescriptor,
    );

    /// Writes an unordered access view described by `desc` (or the resource's
    /// default view when `desc` is `None`) for `resource` (or a null view when
    /// `resource` is `None`) at `at`.
    fn create_uav(
        &self,
        resource: Option<&Self::Buffer>,
        desc: Option<&UavDesc>,
        at: Self::CpuDescriptor,
    );
}

#[cfg(test)]
mod command_tests {
    use super::{
        BufferState, ClearRect, HostCommands, HostCompute, HostExecution, HostGraphics,
        HostGraphicsBindings, HostRect, HostRenderTargets, HostTextures, IndexBufferView,
        TextureBox, TextureCopyLocation, TextureFootprint, TextureState, VertexBufferView,
        Viewport,
    };
    use std::cell::RefCell;

    #[derive(Debug, PartialEq, Eq)]
    enum RecordedLocation {
        Subresource {
            resource: u32,
            index: u32,
        },
        PlacedFootprint {
            resource: u32,
            footprint: TextureFootprint,
        },
    }

    impl From<&TextureCopyLocation<'_, u32>> for RecordedLocation {
        fn from(loc: &TextureCopyLocation<'_, u32>) -> Self {
            match *loc {
                TextureCopyLocation::Subresource { resource, index } => Self::Subresource {
                    resource: *resource,
                    index,
                },
                TextureCopyLocation::PlacedFootprint {
                    resource,
                    footprint,
                } => Self::PlacedFootprint {
                    resource: *resource,
                    footprint,
                },
            }
        }
    }

    #[derive(Debug, PartialEq)]
    enum Op {
        CopyBuffer {
            dst: u32,
            dst_offset: u64,
            src: u32,
            src_offset: u64,
            bytes: u64,
        },
        CopyWhole {
            dst: u32,
            src: u32,
        },
        UavBarrier,
        BufferBarriers {
            transitions: Vec<(u32, BufferState, BufferState)>,
            with_uav: bool,
        },
        TextureBarriers(Vec<(u32, TextureState, TextureState)>),
        CopyTextureRegion {
            dst: RecordedLocation,
            at: [u32; 3],
            src: RecordedLocation,
            src_box: Option<TextureBox>,
        },
        CopyTextureResource {
            dst: u32,
            src: u32,
        },
        SetPrimitiveTopology(u32),
        SetViewports(Vec<Viewport>),
        SetScissorRects(Vec<HostRect>),
        SetBlendFactor(Option<[f32; 4]>),
        SetStencilRef(u32),
        SetDepthBounds(f32, f32),
        SetVertexBuffers(u32, Vec<VertexBufferView>),
        SetIndexBuffer(Option<IndexBufferView>),
        DrawInstanced(u32, u32, u32, u32),
        DrawIndexedInstanced(u32, u32, u32, i32, u32),
        DispatchMesh(u32, u32, u32),
        SetRenderTargets(Vec<usize>, Option<usize>),
        ClearRtv(usize, [f32; 4], Vec<ClearRect>),
        ClearDsv(usize, u32, f32, u8, Vec<ClearRect>),
        ClearUavFloat(u64, usize, u32, [f32; 4], Vec<ClearRect>),
        ClearUavUint(u64, usize, u32, [u32; 4], Vec<ClearRect>),
        SetDescriptorHeaps(Vec<u32>),
        ExecuteIndirect {
            signature: u32,
            max_count: u32,
            args: u32,
            args_offset: u64,
            count: Option<(u32, u64)>,
        },
        ResolveSubresource {
            dst: u32,
            dst_subresource: u32,
            src: u32,
            src_subresource: u32,
            format: u32,
            clip_region: Option<(u32, u32)>,
        },
        Close,
    }

    #[derive(Default)]
    struct RecordingList {
        ops: RefCell<Vec<Op>>,
    }

    impl HostCommands for RecordingList {
        type Buffer = u32;

        fn copy_buffer(&self, dst: &u32, dst_offset: u64, src: &u32, src_offset: u64, bytes: u64) {
            self.ops.borrow_mut().push(Op::CopyBuffer {
                dst: *dst,
                dst_offset,
                src: *src,
                src_offset,
                bytes,
            });
        }

        fn copy_whole_buffer(&self, dst: &u32, src: &u32) {
            self.ops.borrow_mut().push(Op::CopyWhole {
                dst: *dst,
                src: *src,
            });
        }

        fn uav_barrier(&self) {
            self.ops.borrow_mut().push(Op::UavBarrier);
        }

        fn buffer_barriers(
            &self,
            transitions: &[(&u32, BufferState, BufferState)],
            with_uav: bool,
        ) {
            self.ops.borrow_mut().push(Op::BufferBarriers {
                transitions: transitions
                    .iter()
                    .map(|&(b, from, to)| (*b, from, to))
                    .collect(),
                with_uav,
            });
        }

        fn close(&self) {
            self.ops.borrow_mut().push(Op::Close);
        }
    }

    impl HostTextures for RecordingList {
        type Resource = u32;

        fn texture_barriers(&self, transitions: &[(&u32, TextureState, TextureState)]) {
            self.ops.borrow_mut().push(Op::TextureBarriers(
                transitions
                    .iter()
                    .map(|&(resource, before, after)| (*resource, before, after))
                    .collect(),
            ));
        }

        fn copy_texture_region(
            &self,
            dst: &TextureCopyLocation<'_, u32>,
            x: u32,
            y: u32,
            z: u32,
            src: &TextureCopyLocation<'_, u32>,
            src_box: Option<&TextureBox>,
        ) {
            self.ops.borrow_mut().push(Op::CopyTextureRegion {
                dst: dst.into(),
                at: [x, y, z],
                src: src.into(),
                src_box: src_box.copied(),
            });
        }

        fn copy_texture_resource(&self, dst: &u32, src: &u32) {
            self.ops.borrow_mut().push(Op::CopyTextureResource {
                dst: *dst,
                src: *src,
            });
        }
    }

    impl HostGraphics for RecordingList {
        fn set_primitive_topology(&self, topology: u32) {
            self.ops
                .borrow_mut()
                .push(Op::SetPrimitiveTopology(topology));
        }

        fn set_viewports(&self, viewports: &[Viewport]) {
            self.ops
                .borrow_mut()
                .push(Op::SetViewports(viewports.to_vec()));
        }

        fn set_scissor_rects(&self, rects: &[HostRect]) {
            self.ops
                .borrow_mut()
                .push(Op::SetScissorRects(rects.to_vec()));
        }

        fn set_blend_factor(&self, factor: Option<[f32; 4]>) {
            self.ops.borrow_mut().push(Op::SetBlendFactor(factor));
        }

        fn set_stencil_ref(&self, reference: u32) {
            self.ops.borrow_mut().push(Op::SetStencilRef(reference));
        }

        fn set_depth_bounds(&self, min: f32, max: f32) {
            self.ops.borrow_mut().push(Op::SetDepthBounds(min, max));
        }

        fn set_vertex_buffers(&self, start_slot: u32, views: &[VertexBufferView]) {
            self.ops
                .borrow_mut()
                .push(Op::SetVertexBuffers(start_slot, views.to_vec()));
        }

        fn set_index_buffer(&self, view: Option<&IndexBufferView>) {
            self.ops
                .borrow_mut()
                .push(Op::SetIndexBuffer(view.copied()));
        }

        fn draw_instanced(
            &self,
            vertex_count: u32,
            instance_count: u32,
            start_vertex: u32,
            start_instance: u32,
        ) {
            self.ops.borrow_mut().push(Op::DrawInstanced(
                vertex_count,
                instance_count,
                start_vertex,
                start_instance,
            ));
        }

        fn draw_indexed_instanced(
            &self,
            index_count: u32,
            instance_count: u32,
            start_index: u32,
            base_vertex: i32,
            start_instance: u32,
        ) {
            self.ops.borrow_mut().push(Op::DrawIndexedInstanced(
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            ));
        }

        fn dispatch_mesh(&self, x: u32, y: u32, z: u32) -> bool {
            self.ops.borrow_mut().push(Op::DispatchMesh(x, y, z));
            true
        }
    }

    impl HostRenderTargets for RecordingList {
        type Resource = u32;
        type RenderTargetView = usize;
        type DepthStencilView = usize;
        type CpuView = usize;
        type GpuView = u64;

        fn set_render_targets(&self, rtvs: &[usize], dsv: Option<&usize>) {
            self.ops
                .borrow_mut()
                .push(Op::SetRenderTargets(rtvs.to_vec(), dsv.copied()));
        }

        fn clear_render_target_view(&self, rtv: &usize, color: [f32; 4], rects: &[ClearRect]) {
            self.ops
                .borrow_mut()
                .push(Op::ClearRtv(*rtv, color, rects.to_vec()));
        }

        fn clear_depth_stencil_view(
            &self,
            dsv: &usize,
            clear_flags: u32,
            depth: f32,
            stencil: u8,
            rects: &[ClearRect],
        ) {
            self.ops.borrow_mut().push(Op::ClearDsv(
                *dsv,
                clear_flags,
                depth,
                stencil,
                rects.to_vec(),
            ));
        }

        fn clear_unordered_access_view_float(
            &self,
            gpu: &u64,
            cpu: &usize,
            resource: &u32,
            values: [f32; 4],
            rects: &[ClearRect],
        ) {
            self.ops.borrow_mut().push(Op::ClearUavFloat(
                *gpu,
                *cpu,
                *resource,
                values,
                rects.to_vec(),
            ));
        }

        fn clear_unordered_access_view_uint(
            &self,
            gpu: &u64,
            cpu: &usize,
            resource: &u32,
            values: [u32; 4],
            rects: &[ClearRect],
        ) {
            self.ops.borrow_mut().push(Op::ClearUavUint(
                *gpu,
                *cpu,
                *resource,
                values,
                rects.to_vec(),
            ));
        }
    }

    impl HostExecution for RecordingList {
        type Buffer = u32;
        type Texture = u32;
        type DescriptorHeap = u32;
        type CommandSignature = u32;

        fn set_descriptor_heaps(&self, heaps: &[&u32]) {
            self.ops
                .borrow_mut()
                .push(Op::SetDescriptorHeaps(heaps.iter().map(|&&h| h).collect()));
        }

        fn execute_indirect(
            &self,
            signature: &u32,
            max_count: u32,
            args: &u32,
            args_offset: u64,
            count: Option<(&u32, u64)>,
        ) {
            self.ops.borrow_mut().push(Op::ExecuteIndirect {
                signature: *signature,
                max_count,
                args: *args,
                args_offset,
                count: count.map(|(b, o)| (*b, o)),
            });
        }

        fn resolve_subresource(
            &self,
            dst: &u32,
            dst_subresource: u32,
            src: &u32,
            src_subresource: u32,
            format: u32,
            clip_region: Option<(u32, u32)>,
        ) {
            self.ops.borrow_mut().push(Op::ResolveSubresource {
                dst: *dst,
                dst_subresource,
                src: *src,
                src_subresource,
                format,
                clip_region,
            });
        }
    }

    #[test]
    fn host_commands_records_copies_barriers_and_close() {
        let list = RecordingList::default();
        list.copy_buffer(&2, 16, &1, 8, 64);
        list.buffer_barrier(&2, BufferState::CopyDest, BufferState::CopySource);
        list.uav_barrier();
        list.copy_whole_buffer(&3, &2);
        list.buffer_barriers(
            &[
                (&2, BufferState::CopySource, BufferState::Common),
                (&3, BufferState::CopyDest, BufferState::IndirectArgument),
            ],
            true,
        );
        list.close();

        assert_eq!(
            &*list.ops.borrow(),
            &[
                Op::CopyBuffer {
                    dst: 2,
                    dst_offset: 16,
                    src: 1,
                    src_offset: 8,
                    bytes: 64,
                },
                Op::BufferBarriers {
                    transitions: vec![(2, BufferState::CopyDest, BufferState::CopySource)],
                    with_uav: false,
                },
                Op::UavBarrier,
                Op::CopyWhole { dst: 3, src: 2 },
                Op::BufferBarriers {
                    transitions: vec![
                        (2, BufferState::CopySource, BufferState::Common),
                        (3, BufferState::CopyDest, BufferState::IndirectArgument),
                    ],
                    with_uav: true,
                },
                Op::Close,
            ]
        );
    }

    #[test]
    fn host_textures_records_copies_and_barriers() {
        let list = RecordingList::default();
        let footprint = TextureFootprint {
            offset: 512,
            format: 28,
            width: 8,
            height: 4,
            depth: 1,
            row_pitch: 256,
        };
        let box_rows = TextureBox {
            left: 0,
            top: 2,
            front: 0,
            right: 8,
            bottom: 4,
            back: 1,
        };

        list.texture_barrier(&10, TextureState::COMMON, TextureState::COPY_DEST);
        list.copy_texture_region(
            &TextureCopyLocation::Subresource {
                resource: &10,
                index: 1,
            },
            0,
            2,
            0,
            &TextureCopyLocation::PlacedFootprint {
                resource: &20,
                footprint,
            },
            Some(&box_rows),
        );
        list.texture_barriers(&[
            (&10, TextureState::COPY_DEST, TextureState::COPY_SOURCE),
            (&11, TextureState::COMMON, TextureState::COPY_DEST),
        ]);
        list.copy_texture_resource(&11, &10);
        list.texture_barrier(&11, TextureState::COPY_DEST, TextureState::SHADER_RESOURCE);

        assert_eq!(
            &*list.ops.borrow(),
            &[
                Op::TextureBarriers(vec![(10, TextureState::COMMON, TextureState::COPY_DEST)]),
                Op::CopyTextureRegion {
                    dst: RecordedLocation::Subresource {
                        resource: 10,
                        index: 1,
                    },
                    at: [0, 2, 0],
                    src: RecordedLocation::PlacedFootprint {
                        resource: 20,
                        footprint,
                    },
                    src_box: Some(box_rows),
                },
                Op::TextureBarriers(vec![
                    (10, TextureState::COPY_DEST, TextureState::COPY_SOURCE),
                    (11, TextureState::COMMON, TextureState::COPY_DEST),
                ]),
                Op::CopyTextureResource { dst: 11, src: 10 },
                Op::TextureBarriers(vec![(
                    11,
                    TextureState::COPY_DEST,
                    TextureState::SHADER_RESOURCE,
                )]),
            ]
        );
    }

    #[test]
    fn host_render_targets_records_targets_and_clears() {
        let list = RecordingList::default();
        let rect = ClearRect {
            left: 4,
            top: 8,
            right: 20,
            bottom: 24,
        };

        list.set_render_targets(&[100, 101], Some(&200));
        list.clear_render_target_view(&100, [0.25, 0.5, 0.75, 1.0], &[rect]);
        list.clear_depth_stencil_view(&200, 3, 0.75, 0x11, &[]);
        list.clear_unordered_access_view_float(&0x4000, &300, &7, [1.0, 2.0, 3.0, 4.0], &[]);
        list.clear_unordered_access_view_uint(&0x5000, &301, &8, [1, 2, 3, 4], &[rect]);

        assert_eq!(
            &*list.ops.borrow(),
            &[
                Op::SetRenderTargets(vec![100, 101], Some(200)),
                Op::ClearRtv(100, [0.25, 0.5, 0.75, 1.0], vec![rect]),
                Op::ClearDsv(200, 3, 0.75, 0x11, vec![]),
                Op::ClearUavFloat(0x4000, 300, 7, [1.0, 2.0, 3.0, 4.0], vec![]),
                Op::ClearUavUint(0x5000, 301, 8, [1, 2, 3, 4], vec![rect]),
            ]
        );
    }

    #[test]
    fn host_graphics_records_state_bindings_and_draws() {
        let list = RecordingList::default();
        let viewport = Viewport {
            top_left_x: 0.0,
            top_left_y: 0.0,
            width: 1280.0,
            height: 720.0,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let scissor = HostRect {
            left: 0,
            top: 0,
            right: 1280,
            bottom: 720,
        };
        let vb = VertexBufferView {
            gpu_address: 0x1000_0000,
            size_bytes: 256,
            stride_bytes: 16,
        };
        let ib = IndexBufferView {
            gpu_address: 0x2000_0000,
            size_bytes: 64,
            format: 42,
        };

        list.set_primitive_topology(4);
        list.set_viewports(&[viewport]);
        list.set_scissor_rects(&[scissor]);
        list.set_blend_factor(Some([0.25, 0.5, 0.75, 1.0]));
        list.set_stencil_ref(7);
        list.set_depth_bounds(0.1, 0.9);
        list.set_vertex_buffers(0, &[vb]);
        list.set_index_buffer(Some(&ib));
        list.draw_instanced(3, 1, 0, 0);
        list.draw_indexed_instanced(6, 2, 0, -1, 0);
        assert!(list.dispatch_mesh(4, 1, 1));

        assert_eq!(
            &*list.ops.borrow(),
            &[
                Op::SetPrimitiveTopology(4),
                Op::SetViewports(vec![viewport]),
                Op::SetScissorRects(vec![scissor]),
                Op::SetBlendFactor(Some([0.25, 0.5, 0.75, 1.0])),
                Op::SetStencilRef(7),
                Op::SetDepthBounds(0.1, 0.9),
                Op::SetVertexBuffers(0, vec![vb]),
                Op::SetIndexBuffer(Some(ib)),
                Op::DrawInstanced(3, 1, 0, 0),
                Op::DrawIndexedInstanced(6, 2, 0, -1, 0),
                Op::DispatchMesh(4, 1, 1),
            ]
        );
    }

    #[test]
    fn host_execution_records_heaps_indirect_and_resolve() {
        let list = RecordingList::default();
        list.set_descriptor_heaps(&[&10, &11]);
        list.execute_indirect(&20, 64, &30, 128, Some((&31, 4)));
        list.execute_indirect(&20, 8, &30, 0, None);
        list.resolve_subresource(&40, 0, &41, 1, 28, None);
        list.resolve_subresource(&42, 0, &43, 0, 28, Some((1280, 720)));

        assert_eq!(
            &*list.ops.borrow(),
            &[
                Op::SetDescriptorHeaps(vec![10, 11]),
                Op::ExecuteIndirect {
                    signature: 20,
                    max_count: 64,
                    args: 30,
                    args_offset: 128,
                    count: Some((31, 4)),
                },
                Op::ExecuteIndirect {
                    signature: 20,
                    max_count: 8,
                    args: 30,
                    args_offset: 0,
                    count: None,
                },
                Op::ResolveSubresource {
                    dst: 40,
                    dst_subresource: 0,
                    src: 41,
                    src_subresource: 1,
                    format: 28,
                    clip_region: None,
                },
                Op::ResolveSubresource {
                    dst: 42,
                    dst_subresource: 0,
                    src: 43,
                    src_subresource: 0,
                    format: 28,
                    clip_region: Some((1280, 720)),
                },
            ]
        );
    }

    #[derive(Debug, PartialEq, Eq)]
    enum ComputeOp {
        RootSig(u32),
        Pso(u32),
        Constants {
            slot: u32,
            words: Vec<u32>,
            offset: u32,
        },
        Cbv {
            slot: u32,
            gpu: u64,
        },
        Srv {
            slot: u32,
            gpu: u64,
        },
        Uav {
            slot: u32,
            gpu: u64,
        },
        Dispatch(u32, u32, u32),
    }

    #[derive(Default)]
    struct RecordingCompute {
        ops: RefCell<Vec<ComputeOp>>,
    }

    impl HostCompute for RecordingCompute {
        type RootSignature = u32;
        type PipelineState = u32;

        fn set_compute_root_signature(&self, root: &u32) {
            self.ops.borrow_mut().push(ComputeOp::RootSig(*root));
        }

        fn set_pipeline_state(&self, pipeline: &u32) {
            self.ops.borrow_mut().push(ComputeOp::Pso(*pipeline));
        }

        fn set_compute_constants(&self, slot: u32, words: &[u32], offset: u32) {
            self.ops.borrow_mut().push(ComputeOp::Constants {
                slot,
                words: words.to_vec(),
                offset,
            });
        }

        fn set_compute_cbv(&self, slot: u32, gpu_address: u64) {
            self.ops.borrow_mut().push(ComputeOp::Cbv {
                slot,
                gpu: gpu_address,
            });
        }

        fn set_compute_srv(&self, slot: u32, gpu_address: u64) {
            self.ops.borrow_mut().push(ComputeOp::Srv {
                slot,
                gpu: gpu_address,
            });
        }

        fn set_compute_uav(&self, slot: u32, gpu_address: u64) {
            self.ops.borrow_mut().push(ComputeOp::Uav {
                slot,
                gpu: gpu_address,
            });
        }

        fn dispatch(&self, x: u32, y: u32, z: u32) {
            self.ops.borrow_mut().push(ComputeOp::Dispatch(x, y, z));
        }
    }

    #[test]
    fn host_compute_records_bindings_and_dispatch() {
        let list = RecordingCompute::default();
        list.set_compute_root_signature(&7);
        list.set_pipeline_state(&11);
        list.set_compute_constants(0, &[1, 2], 0);
        list.set_compute_constant(0, 64, 2);
        list.set_compute_cbv(1, 0x1000);
        list.set_compute_srv(2, 0x2000);
        list.set_compute_uav(3, 0x3000);
        list.dispatch(4, 2, 1);

        assert_eq!(
            &*list.ops.borrow(),
            &[
                ComputeOp::RootSig(7),
                ComputeOp::Pso(11),
                ComputeOp::Constants {
                    slot: 0,
                    words: vec![1, 2],
                    offset: 0,
                },
                ComputeOp::Constants {
                    slot: 0,
                    words: vec![64],
                    offset: 2,
                },
                ComputeOp::Cbv {
                    slot: 1,
                    gpu: 0x1000
                },
                ComputeOp::Srv {
                    slot: 2,
                    gpu: 0x2000
                },
                ComputeOp::Uav {
                    slot: 3,
                    gpu: 0x3000
                },
                ComputeOp::Dispatch(4, 2, 1),
            ]
        );
    }

    #[derive(Debug, PartialEq, Eq)]
    enum BindingOp {
        GfxRootSig(u32),
        GfxConstants {
            slot: u32,
            words: Vec<u32>,
            offset: u32,
        },
        GfxCbv {
            slot: u32,
            gpu: u64,
        },
        GfxSrv {
            slot: u32,
            gpu: u64,
        },
        GfxUav {
            slot: u32,
            gpu: u64,
        },
        GfxTable {
            slot: u32,
            base: u64,
        },
        ComputeTable {
            slot: u32,
            base: u64,
        },
    }

    #[derive(Default)]
    struct RecordingGraphicsBindings {
        ops: RefCell<Vec<BindingOp>>,
    }

    impl HostGraphicsBindings for RecordingGraphicsBindings {
        type RootSignature = u32;
        type GpuView = u64;

        fn set_graphics_root_signature(&self, root: &u32) {
            self.ops.borrow_mut().push(BindingOp::GfxRootSig(*root));
        }

        fn set_graphics_constants(&self, slot: u32, words: &[u32], offset: u32) {
            self.ops.borrow_mut().push(BindingOp::GfxConstants {
                slot,
                words: words.to_vec(),
                offset,
            });
        }

        fn set_graphics_cbv(&self, slot: u32, gpu_address: u64) {
            self.ops.borrow_mut().push(BindingOp::GfxCbv {
                slot,
                gpu: gpu_address,
            });
        }

        fn set_graphics_srv(&self, slot: u32, gpu_address: u64) {
            self.ops.borrow_mut().push(BindingOp::GfxSrv {
                slot,
                gpu: gpu_address,
            });
        }

        fn set_graphics_uav(&self, slot: u32, gpu_address: u64) {
            self.ops.borrow_mut().push(BindingOp::GfxUav {
                slot,
                gpu: gpu_address,
            });
        }

        fn set_graphics_descriptor_table(&self, slot: u32, base: &u64) {
            self.ops
                .borrow_mut()
                .push(BindingOp::GfxTable { slot, base: *base });
        }

        fn set_compute_descriptor_table(&self, slot: u32, base: &u64) {
            self.ops
                .borrow_mut()
                .push(BindingOp::ComputeTable { slot, base: *base });
        }
    }

    #[test]
    fn host_graphics_bindings_record_roots_and_tables() {
        let list = RecordingGraphicsBindings::default();
        list.set_graphics_root_signature(&9);
        list.set_graphics_constants(0, &[10, 20], 1);
        list.set_graphics_constant(0, 30, 3);
        list.set_graphics_cbv(1, 0x4000);
        list.set_graphics_srv(2, 0x5000);
        list.set_graphics_uav(3, 0x6000);
        list.set_graphics_descriptor_table(4, &0x7000);
        list.set_compute_descriptor_table(5, &0x8000);

        assert_eq!(
            &*list.ops.borrow(),
            &[
                BindingOp::GfxRootSig(9),
                BindingOp::GfxConstants {
                    slot: 0,
                    words: vec![10, 20],
                    offset: 1,
                },
                BindingOp::GfxConstants {
                    slot: 0,
                    words: vec![30],
                    offset: 3,
                },
                BindingOp::GfxCbv {
                    slot: 1,
                    gpu: 0x4000
                },
                BindingOp::GfxSrv {
                    slot: 2,
                    gpu: 0x5000
                },
                BindingOp::GfxUav {
                    slot: 3,
                    gpu: 0x6000
                },
                BindingOp::GfxTable {
                    slot: 4,
                    base: 0x7000
                },
                BindingOp::ComputeTable {
                    slot: 5,
                    base: 0x8000
                },
            ]
        );
    }
}

#[cfg(test)]
mod pipeline_tests {
    use super::{
        BlendDesc, DepthStencilDesc, GraphicsPipelineDesc, GraphicsPipelineStages, HostPipelines,
        InputElementDesc, RasterizerDesc,
    };
    use std::sync::Mutex;

    #[derive(Debug, PartialEq, Eq)]
    enum Op {
        RootSignature(Vec<u8>),
        ComputePipeline {
            root: usize,
            bytecode: Vec<u8>,
        },
        GraphicsPipeline {
            root: usize,
            mesh: bool,
            stage_len: usize,
            ps_len: usize,
            depth_bounds: bool,
            inputs: usize,
            rtv_count: u32,
        },
    }

    #[derive(Default)]
    struct MockHost {
        ops: Mutex<Vec<Op>>,
    }

    impl HostPipelines for MockHost {
        type RootSignature = usize;
        type PipelineState = usize;
        type PipelineError = ();

        fn create_root_signature(&self, blob: &[u8]) -> Result<usize, ()> {
            self.ops
                .lock()
                .unwrap()
                .push(Op::RootSignature(blob.to_vec()));
            Ok(blob.len())
        }

        fn create_compute_pipeline(&self, root: &usize, bytecode: &[u8]) -> Result<usize, ()> {
            self.ops.lock().unwrap().push(Op::ComputePipeline {
                root: *root,
                bytecode: bytecode.to_vec(),
            });
            Ok(*root + bytecode.len())
        }

        fn create_graphics_pipeline(
            &self,
            root: &usize,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> Result<usize, ()> {
            let (mesh, stage_len, inputs) = match desc.stages {
                GraphicsPipelineStages::Vertex { vs, inputs, .. } => {
                    (false, vs.len(), inputs.len())
                }
                GraphicsPipelineStages::Mesh { ms } => (true, ms.len(), 0),
            };
            self.ops.lock().unwrap().push(Op::GraphicsPipeline {
                root: *root,
                mesh,
                stage_len,
                ps_len: desc.ps.len(),
                depth_bounds: desc.depth_stencil.depth_bounds_test_enable,
                inputs,
                rtv_count: desc.num_render_targets,
            });
            Ok(*root + stage_len + desc.ps.len())
        }
    }

    #[test]
    fn host_pipelines_records_root_and_compute_creation() {
        let host = MockHost::default();
        let root = host.create_root_signature(&[1, 2, 3, 4]).unwrap();
        let pso = host.create_compute_pipeline(&root, &[9, 8, 7]).unwrap();

        let inputs = [InputElementDesc {
            semantic_name: c"POSITION",
            semantic_index: 0,
            format: 6,
            input_slot: 0,
            aligned_byte_offset: 0,
            per_instance: false,
            instance_data_step_rate: 0,
        }];
        let gfx_pso = host
            .create_graphics_pipeline(
                &root,
                &GraphicsPipelineDesc {
                    stages: GraphicsPipelineStages::Vertex {
                        vs: &[10, 11],
                        gs: &[],
                        inputs: &inputs,
                        strip_cut: 0,
                    },
                    ps: &[12, 13, 14],
                    blend: BlendDesc::default(),
                    sample_mask: u32::MAX,
                    rasterizer: RasterizerDesc::default(),
                    depth_stencil: DepthStencilDesc::default(),
                    topology_type: 3,
                    num_render_targets: 1,
                    rtv_formats: [28, 0, 0, 0, 0, 0, 0, 0],
                    dsv_format: 0,
                    sample_count: 1,
                    sample_quality: 0,
                },
            )
            .unwrap();
        let mesh_pso = host
            .create_graphics_pipeline(
                &root,
                &GraphicsPipelineDesc {
                    stages: GraphicsPipelineStages::Mesh {
                        ms: &[20, 21, 22, 23],
                    },
                    ps: &[24],
                    blend: BlendDesc::default(),
                    sample_mask: u32::MAX,
                    rasterizer: RasterizerDesc::default(),
                    depth_stencil: DepthStencilDesc {
                        depth_bounds_test_enable: true,
                        ..Default::default()
                    },
                    topology_type: 3,
                    num_render_targets: 2,
                    rtv_formats: [28, 28, 0, 0, 0, 0, 0, 0],
                    dsv_format: 40,
                    sample_count: 1,
                    sample_quality: 0,
                },
            )
            .unwrap();

        assert_eq!(root, 4);
        assert_eq!(pso, 7);
        assert_eq!(gfx_pso, 9);
        assert_eq!(mesh_pso, 9);
        assert_eq!(
            &*host.ops.lock().unwrap(),
            &[
                Op::RootSignature(vec![1, 2, 3, 4]),
                Op::ComputePipeline {
                    root: 4,
                    bytecode: vec![9, 8, 7],
                },
                Op::GraphicsPipeline {
                    root: 4,
                    mesh: false,
                    stage_len: 2,
                    ps_len: 3,
                    depth_bounds: false,
                    inputs: 1,
                    rtv_count: 1,
                },
                Op::GraphicsPipeline {
                    root: 4,
                    mesh: true,
                    stage_len: 4,
                    ps_len: 1,
                    depth_bounds: true,
                    inputs: 0,
                    rtv_count: 2,
                },
            ]
        );
    }
}

#[cfg(test)]
mod present_tests {
    use super::HostPresent;
    use std::sync::Mutex;

    #[derive(Debug, PartialEq, Eq)]
    struct Presented {
        texture: u32,
        state: u32,
        overlay: Option<(u32, u32)>,
        frame: u64,
    }

    #[derive(Default)]
    struct MockHost {
        calls: Mutex<Vec<Presented>>,
    }

    impl HostPresent for MockHost {
        type Texture = u32;

        fn present(
            &self,
            texture: &u32,
            state: u32,
            overlay: Option<(&u32, u32)>,
            frame: u64,
        ) -> Option<bool> {
            self.calls.lock().unwrap().push(Presented {
                texture: *texture,
                state,
                overlay: overlay.map(|(o, s)| (*o, s)),
                frame,
            });
            Some(overlay.is_none())
        }
    }

    #[test]
    fn host_present_records_frame_and_overlay() {
        let host = MockHost::default();
        assert_eq!(host.present(&10, 0x800, None, 1), Some(true));
        assert_eq!(host.present(&10, 0x800, Some((&11, 0x40)), 2), Some(false));

        assert_eq!(
            &*host.calls.lock().unwrap(),
            &[
                Presented {
                    texture: 10,
                    state: 0x800,
                    overlay: None,
                    frame: 1,
                },
                Presented {
                    texture: 10,
                    state: 0x800,
                    overlay: Some((11, 0x40)),
                    frame: 2,
                },
            ]
        );
    }
}

#[cfg(test)]
mod backend_switch_tests {
    use super::{BackendKind, HostBackend};
    use std::ffi::OsStr;

    struct DummyHost(BackendKind);

    impl HostBackend for DummyHost {
        fn kind(&self) -> BackendKind {
            self.0
        }
    }

    #[test]
    fn backend_kind_defaults_and_parses_env_values() {
        assert_eq!(BackendKind::default(), BackendKind::D3D12);
        assert_eq!(BackendKind::parse_os(None), BackendKind::D3D12);
        assert_eq!(
            BackendKind::parse_os(Some(OsStr::new(""))),
            BackendKind::D3D12
        );
        assert_eq!(
            BackendKind::parse_os(Some(OsStr::new("  d3d12  "))),
            BackendKind::D3D12
        );
        assert_eq!(
            BackendKind::parse_os(Some(OsStr::new("D3D"))),
            BackendKind::D3D12
        );
        assert_eq!(
            BackendKind::parse_os(Some(OsStr::new("metal"))),
            BackendKind::Metal
        );
        assert_eq!(
            BackendKind::parse_os(Some(OsStr::new("  MTL "))),
            BackendKind::Metal
        );
        assert_eq!(
            BackendKind::parse_os(Some(OsStr::new("vulkan"))),
            BackendKind::D3D12
        );

        assert_eq!(DummyHost(BackendKind::D3D12).name(), "d3d12");
        assert_eq!(DummyHost(BackendKind::Metal).name(), "metal");
    }
}

#[cfg(test)]
mod descriptor_tests {
    use super::{
        DescriptorHeapKind, HostDescriptors, SamplerDesc, SrvDesc, SrvView, UavDesc, UavView,
    };
    use std::sync::Mutex;

    #[derive(Debug, PartialEq)]
    enum Op {
        CreateHeap(DescriptorHeapKind, u32, bool),
        Increment(DescriptorHeapKind),
        Copy(DescriptorHeapKind, Vec<usize>, Vec<usize>),
        CopySimple(DescriptorHeapKind, u32, usize, usize),
        NullSampler(usize),
        RawView {
            buffer: Option<u32>,
            first_dword: u64,
            dwords: u32,
            uav: bool,
            at: usize,
        },
        Sampler(SamplerDesc, usize),
        Srv(Option<u32>, Option<SrvDesc>, usize),
        Uav(Option<u32>, Option<UavDesc>, usize),
    }

    #[derive(Default)]
    struct MockHost {
        ops: Mutex<Vec<Op>>,
    }

    impl HostDescriptors for MockHost {
        type Buffer = u32;
        type DescriptorHeap = u32;
        type CpuDescriptor = usize;
        type DescriptorError = ();

        fn create_descriptor_heap(
            &self,
            kind: DescriptorHeapKind,
            count: u32,
            shader_visible: bool,
        ) -> Result<u32, ()> {
            self.ops
                .lock()
                .unwrap()
                .push(Op::CreateHeap(kind, count, shader_visible));
            Ok(count)
        }

        fn descriptor_increment(&self, kind: DescriptorHeapKind) -> u32 {
            self.ops.lock().unwrap().push(Op::Increment(kind));
            if kind == DescriptorHeapKind::Sampler {
                16
            } else {
                32
            }
        }

        fn copy_descriptors(&self, kind: DescriptorHeapKind, dsts: &[usize], srcs: &[usize]) {
            self.ops
                .lock()
                .unwrap()
                .push(Op::Copy(kind, dsts.to_vec(), srcs.to_vec()));
        }

        fn copy_descriptors_simple(
            &self,
            kind: DescriptorHeapKind,
            count: u32,
            dst_start: usize,
            src_start: usize,
        ) {
            self.ops
                .lock()
                .unwrap()
                .push(Op::CopySimple(kind, count, dst_start, src_start));
        }

        fn create_null_sampler(&self, at: usize) {
            self.ops.lock().unwrap().push(Op::NullSampler(at));
        }

        fn create_raw_buffer_view(
            &self,
            buffer: Option<&u32>,
            first_dword: u64,
            dwords: u32,
            uav: bool,
            at: usize,
        ) {
            self.ops.lock().unwrap().push(Op::RawView {
                buffer: buffer.copied(),
                first_dword,
                dwords,
                uav,
                at,
            });
        }

        fn create_sampler(&self, desc: &SamplerDesc, at: usize) {
            self.ops.lock().unwrap().push(Op::Sampler(*desc, at));
        }

        fn create_srv(&self, resource: Option<&u32>, desc: Option<&SrvDesc>, at: usize) {
            self.ops
                .lock()
                .unwrap()
                .push(Op::Srv(resource.copied(), desc.copied(), at));
        }

        fn create_uav(&self, resource: Option<&u32>, desc: Option<&UavDesc>, at: usize) {
            self.ops
                .lock()
                .unwrap()
                .push(Op::Uav(resource.copied(), desc.copied(), at));
        }
    }

    #[test]
    fn host_descriptors_records_heaps_copies_and_views() {
        let host = MockHost::default();
        assert_eq!(
            host.create_descriptor_heap(DescriptorHeapKind::Resource, 64, true),
            Ok(64)
        );
        assert_eq!(host.descriptor_increment(DescriptorHeapKind::Resource), 32);
        host.create_null_sampler(0x100);
        host.create_raw_buffer_view(Some(&7), 16, 256, true, 0x200);
        host.create_raw_buffer_view(None, 0, 1, false, 0x220);
        let sampler = SamplerDesc {
            filter: 21,
            max_anisotropy: 4,
            ..Default::default()
        };
        let srv = SrvDesc {
            format: 28,
            shader_4_component_mapping: 0x1688,
            view: SrvView::Texture2D {
                most_detailed_mip: 0,
                mip_levels: 1,
                plane_slice: 0,
                resource_min_lod_clamp: 0.0,
            },
        };
        let uav = UavDesc {
            format: 41,
            view: UavView::Buffer {
                first_element: 2,
                num_elements: 16,
                structure_byte_stride: 0,
                counter_offset_in_bytes: 0,
                raw: false,
            },
        };
        host.create_sampler(&sampler, 0x120);
        host.create_srv(Some(&9), Some(&srv), 0x240);
        host.create_uav(None, Some(&uav), 0x260);
        host.copy_descriptors_simple(DescriptorHeapKind::Sampler, 8, 0x300, 0x100);
        host.copy_descriptors(
            DescriptorHeapKind::Resource,
            &[0x400, 0x420],
            &[0x200, 0x220],
        );

        assert_eq!(
            &*host.ops.lock().unwrap(),
            &[
                Op::CreateHeap(DescriptorHeapKind::Resource, 64, true),
                Op::Increment(DescriptorHeapKind::Resource),
                Op::NullSampler(0x100),
                Op::RawView {
                    buffer: Some(7),
                    first_dword: 16,
                    dwords: 256,
                    uav: true,
                    at: 0x200,
                },
                Op::RawView {
                    buffer: None,
                    first_dword: 0,
                    dwords: 1,
                    uav: false,
                    at: 0x220,
                },
                Op::Sampler(sampler, 0x120),
                Op::Srv(Some(9), Some(srv), 0x240),
                Op::Uav(None, Some(uav), 0x260),
                Op::CopySimple(DescriptorHeapKind::Sampler, 8, 0x300, 0x100),
                Op::Copy(
                    DescriptorHeapKind::Resource,
                    vec![0x400, 0x420],
                    vec![0x200, 0x220],
                ),
            ]
        );
    }
}
