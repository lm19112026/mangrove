//! Metal for Tarpon's Windows code under Wine, through DXMT's `winemetal`
//! (issue #221, `docs/backend.md`).
//!
//! Tarpon runs on a Mac as a Windows program under Wine, so it cannot call
//! Metal directly. DXMT (3Shain/dxmt) solved that for its D3D11 layer with
//! `winemetal`: a Wine builtin DLL (`winemetal.dll`) whose exports forward
//! through a Wine unix call to a Mach-O library (`winemetal.so`) that drives
//! Metal. This crate loads that DLL at run time and calls it; nothing links
//! against it, so a build or a host without it is unaffected.
//!
//! The ABI here is `winemetal.h` of DXMT v0.80 (MIT), the release
//! `tools/macos/install-winemetal.sh` installs. Every struct below mirrors
//! one of that header, with its size checked at compile time; a newer DXMT
//! changes nothing until the pin moves.
//!
//! What it is for: a Metal host (`HostGpu`, `HostMemory`, `HostCommands` in
//! `tarpon-gpu`) whose buffers are the title's own memory, wrapped with
//! `newBufferWithBytesNoCopy` (`MTLDevice_newBuffer` with a memory pointer),
//! instead of host copies of it. This first part is the bridge and a test
//! that proves the wrapping under Wine and Rosetta.

use std::ffi::{c_char, c_void};

pub mod encoding;
pub mod external;
pub mod frame_rates;
#[cfg(windows)]
pub mod framegen;
pub mod fx;
pub mod gpu_guard;
pub mod interpolator;
#[cfg(windows)]
pub mod mvfg;
pub mod preencode;
pub mod preencode2;
pub mod rtprobe;
pub mod present;
pub mod protprobe;
pub mod quarantine;
pub mod quit_drain;
pub mod render;
pub mod shutdown_signal;
pub mod ssaa;
pub mod tghint;
pub mod va_ledger;

/// A Metal object as `winemetal` names it (`obj_handle_t`; 0 is none).
pub type Handle = u64;

/// `WMTMemoryPointer` (x86-64: just the pointer).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MemoryPointer {
    pub ptr: *mut c_void,
}

/// `WMTConstMemoryPointer`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ConstMemoryPointer {
    pub ptr: *const c_void,
}

/// `WMTResourceOptions` (64-bit in the header, as Metal's
/// `MTLResourceOptions`): CPU and GPU share the memory.
pub const STORAGE_SHARED: u64 = 0;
/// `WMTResourceOptions`: only the GPU reaches the memory.
pub const STORAGE_PRIVATE: u64 = 32;
/// `WMTResourceOptions`: the memory is the render pass's tiles. A
/// memoryless texture has no device memory of its own: it is an attachment
/// of a render pass and nothing else (no sampler, no copy, no later pass
/// reads it), its contents living and dying with the pass (D4 step 2,
/// memoryless intermediates).
pub const STORAGE_MEMORYLESS: u64 = 48;
/// `WMTResourceOptions`: hazards not tracked by Metal (we place barriers).
pub const HAZARD_UNTRACKED: u64 = 256;

/// `WMTBufferInfo`: with `memory.ptr` set, the buffer is made over that
/// memory without a copy (`newBufferWithBytesNoCopy`); its GPU address comes
/// back in `gpu_address`.
#[repr(C)]
#[derive(Debug)]
pub struct BufferInfo {
    pub length: u64,
    pub options: u64,
    pub memory: MemoryPointer,
    pub gpu_address: u64,
}

/// `WMTSize`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Size {
    pub width: u64,
    pub height: u64,
    pub depth: u64,
}

/// `WMTComputePipelineInfo`.
#[repr(C)]
#[derive(Debug)]
pub struct ComputePipelineInfo {
    pub compute_function: Handle,
    pub binary_archives_for_lookup: ConstMemoryPointer,
    pub binary_archive_for_serialization: Handle,
    pub num_binary_archives_for_lookup: u8,
    pub fail_on_binary_archive_miss: bool,
    pub padding: u8,
    pub tgsize_is_multiple_of_sgwidth: bool,
    pub immutable_buffers: u32,
}

/// `WMTComputeCommandType` values used here.
pub mod compute {
    pub const DISPATCH: u16 = 1;
    pub const DISPATCH_INDIRECT: u16 = 2;
    pub const SET_PSO: u16 = 3;
    pub const SET_BUFFER: u16 = 4;
    pub const USE_RESOURCE: u16 = 6;
    pub const WAIT_FOR_FENCE: u16 = 10;
    pub const UPDATE_FENCE: u16 = 11;
    pub const MEMORY_BARRIER: u16 = 12;
}

/// `WMTBlitCommandType` values used here.
pub mod blit {
    pub const COPY_BUFFER_TO_BUFFER: u16 = 1;
    pub const COPY_BUFFER_TO_TEXTURE: u16 = 2;
    pub const COPY_TEXTURE_TO_BUFFER: u16 = 3;
    pub const COPY_TEXTURE_TO_TEXTURE: u16 = 4;
    pub const WAIT_FOR_FENCE: u16 = 6;
    pub const UPDATE_FENCE: u16 = 7;
    pub const FILL_BUFFER: u16 = 8;
}

/// `WMTBarrierScope`.
pub mod scope {
    pub const BUFFERS: u8 = 1;
    pub const TEXTURES: u8 = 2;
    pub const RENDER_TARGETS: u8 = 4;
}

/// `WMTCommandBufferProperty`: GPU times in nanoseconds of the host clock
/// (`GPUStartTime` and `GPUEndTime`, which Metal gives in seconds), and
/// when the CPU began and finished scheduling the command buffer
/// (`kernelStartTime`, `kernelEndTime`), on the same clock.
pub mod property {
    pub const KERNEL_START_TIME: u32 = 0;
    pub const KERNEL_END_TIME: u32 = 1;
    pub const GPU_START_TIME: u32 = 2;
    pub const GPU_END_TIME: u32 = 3;
}

/// `WMTOrigin`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Origin {
    pub x: u64,
    pub y: u64,
    pub z: u64,
}

/// `wmtcmd_blit_copy_from_buffer_to_texture`.
#[repr(C)]
#[derive(Debug)]
pub struct CmdCopyBufferToTexture {
    pub base: CmdBase,
    pub src: Handle,
    pub src_offset: u64,
    pub bytes_per_row: u32,
    pub bytes_per_image: u32,
    pub size: Size,
    pub dst: Handle,
    pub slice: u32,
    pub level: u32,
    pub origin: Origin,
}

/// `wmtcmd_blit_copy_from_texture_to_buffer`.
#[repr(C)]
#[derive(Debug)]
pub struct CmdCopyTextureToBuffer {
    pub base: CmdBase,
    pub src: Handle,
    pub slice: u32,
    pub level: u32,
    pub origin: Origin,
    pub size: Size,
    pub dst: Handle,
    pub offset: u64,
    pub bytes_per_row: u32,
    pub bytes_per_image: u32,
}

/// `wmtcmd_blit_copy_from_texture_to_texture`.
#[repr(C)]
#[derive(Debug)]
pub struct CmdCopyTextureToTexture {
    pub base: CmdBase,
    pub src: Handle,
    pub src_slice: u32,
    pub src_level: u32,
    pub src_origin: Origin,
    pub src_size: Size,
    pub dst: Handle,
    pub dst_slice: u32,
    pub dst_level: u32,
    pub dst_origin: Origin,
}

/// `WMTTextureInfo`: `bits` packs the texture type (bits 0-7), mip level
/// count (8-15), sample count (16-23) and usage (24-31), as the header's
/// bit-fields do.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct TextureInfo {
    pub pixel_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_length: u32,
    pub bits: u32,
    pub options: u64,
    pub reserved: u32,
    pub mach_port: u32,
    pub gpu_resource_id: u64,
}

impl TextureInfo {
    pub fn bits(kind: u32, mips: u32, samples: u32, usage: u32) -> u32 {
        (kind & 0xff) | (mips & 0xff) << 8 | (samples & 0xff) << 16 | (usage & 0xff) << 24
    }
}

/// `WMTTextureType`.
pub mod texture_type {
    pub const D1: u32 = 0;
    pub const D1_ARRAY: u32 = 1;
    pub const D2: u32 = 2;
    pub const D2_ARRAY: u32 = 3;
    pub const D2_MS: u32 = 4;
    pub const CUBE: u32 = 5;
    pub const CUBE_ARRAY: u32 = 6;
    pub const D3: u32 = 7;
    pub const D2_MS_ARRAY: u32 = 8;
    pub const BUFFER: u32 = 9;
}

/// `WMTTextureUsage`.
pub mod texture_usage {
    pub const SHADER_READ: u32 = 1;
    pub const SHADER_WRITE: u32 = 2;
    pub const RENDER_TARGET: u32 = 4;
    pub const PIXEL_FORMAT_VIEW: u32 = 16;
    pub const SHADER_ATOMIC: u32 = 32;
}

/// `WMTTextureSwizzleChannels` (red, green, blue, alpha as they are).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Swizzle(pub [u8; 4]);

pub const IDENTITY: Swizzle = Swizzle([2, 3, 4, 5]);

/// `WMTSamplerInfo` (its enums are a byte each).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SamplerInfo {
    pub min_filter: u8,
    pub mag_filter: u8,
    pub mip_filter: u8,
    pub r_address_mode: u8,
    pub s_address_mode: u8,
    pub t_address_mode: u8,
    pub border_color: u8,
    pub compare_function: u8,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub max_anisotropy: u32,
    pub normalized_coords: bool,
    pub lod_average: bool,
    pub support_argument_buffers: bool,
    pub gpu_resource_id: u64,
}

/// `wmtcmd_base`: every command starts so; `next` chains them.
#[repr(C)]
#[derive(Debug)]
pub struct CmdBase {
    pub kind: u16,
    pub reserved: [u16; 3],
    pub next: ConstMemoryPointer,
}

/// `wmtcmd_compute_setpso`.
#[repr(C)]
#[derive(Debug)]
pub struct CmdSetPso {
    pub base: CmdBase,
    pub pso: Handle,
    pub threadgroup_size: Size,
}

/// `wmtcmd_compute_setbuffer`.
#[repr(C)]
#[derive(Debug)]
pub struct CmdSetBuffer {
    pub base: CmdBase,
    pub buffer: Handle,
    pub offset: u64,
    pub index: u8,
}

/// `wmtcmd_compute_useresource`: a resource the encoder's work reaches
/// through an argument buffer, with how (`USAGE_*`).
#[repr(C)]
#[derive(Debug)]
pub struct CmdUseResource {
    pub base: CmdBase,
    pub resource: Handle,
    pub usage: u32,
}

/// `WMTResourceUsage`.
pub const USAGE_READ: u32 = 1;
pub const USAGE_WRITE: u32 = 2;
pub const USAGE_SAMPLE: u32 = 4;

/// `wmtcmd_blit_copy_from_buffer_to_buffer`.
#[repr(C)]
#[derive(Debug)]
pub struct CmdCopyBuffer {
    pub base: CmdBase,
    pub src: Handle,
    pub src_offset: u64,
    pub dst: Handle,
    pub dst_offset: u64,
    pub length: u64,
}

/// `wmtcmd_compute_dispatch` (threadgroups).
#[repr(C)]
#[derive(Debug)]
pub struct CmdDispatch {
    pub base: CmdBase,
    pub size: Size,
}

/// `wmtcmd_compute_dispatch_indirect`: threadgroups read from a buffer
/// (`MTLDispatchThreadgroupsIndirectArguments`, D3D12's dispatch arguments).
#[repr(C)]
#[derive(Debug)]
pub struct CmdDispatchIndirect {
    pub base: CmdBase,
    pub buffer: Handle,
    pub offset: u64,
}

/// `wmtcmd_compute_fence_op` and `wmtcmd_blit_fence_op`: waiting for or
/// updating an `MTLFence` (the kind says which, and of which encoder).
#[repr(C)]
#[derive(Debug)]
pub struct CmdFence {
    pub base: CmdBase,
    pub fence: Handle,
}

/// `wmtcmd_compute_memory_barrier` (`scope::*`).
#[repr(C)]
#[derive(Debug)]
pub struct CmdMemoryBarrier {
    pub base: CmdBase,
    pub scope: u8,
}

/// `wmtcmd_blit_fillbuffer`: `length` bytes of `value` from `offset`.
#[repr(C)]
#[derive(Debug)]
pub struct CmdFillBuffer {
    pub base: CmdBase,
    pub buffer: Handle,
    pub offset: u64,
    pub length: u64,
    pub value: u8,
}

const _: () = {
    assert!(size_of::<BufferInfo>() == 32);
    assert!(size_of::<ComputePipelineInfo>() == 32);
    assert!(size_of::<CmdBase>() == 16);
    assert!(size_of::<CmdSetPso>() == 48);
    assert!(size_of::<CmdSetBuffer>() == 40);
    assert!(size_of::<CmdDispatch>() == 40);
    assert!(size_of::<CmdDispatchIndirect>() == 32);
    assert!(size_of::<CmdFence>() == 24);
    assert!(size_of::<CmdMemoryBarrier>() == 24);
    assert!(size_of::<CmdFillBuffer>() == 48);
    assert!(std::mem::offset_of!(CmdFillBuffer, value) == 40);
    assert!(size_of::<CmdCopyBuffer>() == 56);
    assert!(size_of::<CmdUseResource>() == 32);
    assert!(size_of::<CmdCopyBufferToTexture>() == 104);
    assert!(size_of::<CmdCopyTextureToBuffer>() == 104);
    assert!(size_of::<CmdCopyTextureToTexture>() == 120);
    assert!(size_of::<TextureInfo>() == 48);
    // Offsets as mingw lays the header out (`options` is 64-bit: as a
    // 32-bit field, its high half was padding left as it was on the stack).
    assert!(std::mem::offset_of!(BufferInfo, options) == 8);
    assert!(std::mem::offset_of!(BufferInfo, memory) == 16);
    assert!(std::mem::offset_of!(TextureInfo, options) == 24);
    assert!(std::mem::offset_of!(TextureInfo, mach_port) == 36);
    assert!(std::mem::offset_of!(TextureInfo, gpu_resource_id) == 40);
    assert!(size_of::<SamplerInfo>() == 32);
};

impl CmdBase {
    /// A command of `kind` followed by nothing.
    pub const fn new(kind: u16) -> Self {
        CmdBase {
            kind,
            reserved: [0; 3],
            next: ConstMemoryPointer {
                ptr: std::ptr::null(),
            },
        }
    }
}

/// `WMTCommandBufferStatus`.
#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandBufferStatus {
    NotEnqueued = 0,
    Enqueued = 1,
    Committed = 2,
    Scheduled = 3,
    Completed = 4,
    Error = 5,
}

/// `WMTCaptureDestination` values (Xcode's Metal frame capture).
pub mod capture {
    /// The capture goes to the developer tools (Xcode's window).
    pub const DEVELOPER_TOOLS: u8 = 1;
    /// The capture is a GPU trace document written to the output URL.
    pub const GPU_TRACE_DOCUMENT: u8 = 2;
}

/// `WMTCaptureInfo`: what a capture records and where its document goes.
/// `output_url` is wine's unix path of the document as a C string (the unix
/// side turns it into a file URL; a Windows path's backslashes are
/// file-name characters there, not separators); [`capture::DEVELOPER_TOOLS`]
/// ignores it, so it is the path even there.
#[repr(C)]
#[derive(Debug)]
pub struct CaptureInfo {
    pub capture_object: Handle,
    pub output_url: ConstMemoryPointer,
    pub destination: u8,
}

/// The `winemetal` exports used so far, loaded once.
#[allow(non_snake_case)]
pub struct Winemetal {
    pub WMTCopyAllDevices: unsafe extern "C" fn() -> Handle,
    pub NSArray_object: unsafe extern "C" fn(Handle, u64) -> Handle,
    pub NSObject_retain: unsafe extern "C" fn(Handle),
    pub NSObject_release: unsafe extern "C" fn(Handle),
    pub NSAutoreleasePool_alloc_init: unsafe extern "C" fn() -> Handle,
    pub MTLDevice_newCommandQueue: unsafe extern "C" fn(Handle, u64) -> Handle,
    pub MTLDevice_newBuffer: unsafe extern "C" fn(Handle, *mut BufferInfo) -> Handle,
    pub DispatchData_alloc_init: unsafe extern "C" fn(u64, u64) -> Handle,
    pub MTLDevice_newLibrary: unsafe extern "C" fn(Handle, Handle, *mut Handle) -> Handle,
    pub MTLLibrary_newFunction: unsafe extern "C" fn(Handle, *const c_char) -> Handle,
    pub MTLDevice_newComputePipelineState:
        unsafe extern "C" fn(Handle, *const ComputePipelineInfo, *mut Handle) -> Handle,
    pub MTLCommandQueue_commandBuffer: unsafe extern "C" fn(Handle) -> Handle,
    pub MTLCommandBuffer_computeCommandEncoder: unsafe extern "C" fn(Handle, bool) -> Handle,
    pub MTLComputeCommandEncoder_encodeCommands: unsafe extern "C" fn(Handle, *const CmdBase),
    pub MTLCommandBuffer_blitCommandEncoder: unsafe extern "C" fn(Handle) -> Handle,
    pub MTLBlitCommandEncoder_encodeCommands: unsafe extern "C" fn(Handle, *const CmdBase),
    pub MTLDevice_newTexture: unsafe extern "C" fn(Handle, *mut TextureInfo) -> Handle,
    pub MTLBuffer_newTexture: unsafe extern "C" fn(Handle, *mut TextureInfo, u64, u64) -> Handle,
    pub MTLTexture_newTextureView:
        unsafe extern "C" fn(Handle, u32, u32, u16, u16, u16, u16, Swizzle, *mut u64) -> Handle,
    pub MTLDevice_newSamplerState: unsafe extern "C" fn(Handle, *mut SamplerInfo) -> Handle,
    pub MTLCommandEncoder_endEncoding: unsafe extern "C" fn(Handle),
    pub MTLCommandBuffer_commit: unsafe extern "C" fn(Handle),
    pub MTLCommandBuffer_waitUntilCompleted: unsafe extern "C" fn(Handle),
    pub MTLCommandBuffer_status: unsafe extern "C" fn(Handle) -> CommandBufferStatus,
    pub MTLCommandBuffer_renderCommandEncoder:
        unsafe extern "C" fn(Handle, *mut render::RenderPassInfo) -> Handle,
    pub MTLRenderCommandEncoder_encodeCommands: unsafe extern "C" fn(Handle, *const CmdBase),
    pub MTLDevice_newDepthStencilState:
        unsafe extern "C" fn(Handle, *const render::DepthStencilInfo) -> Handle,
    pub MTLCommandBuffer_error: unsafe extern "C" fn(Handle) -> Handle,
    pub NSObject_description: unsafe extern "C" fn(Handle) -> Handle,
    pub NSString_getCString: unsafe extern "C" fn(Handle, *mut c_char, u64, u64) -> u32,
    pub MTLDevice_newFence: unsafe extern "C" fn(Handle) -> Handle,
    /// `property::*` of a command buffer.
    pub MTLCommandBuffer_property: unsafe extern "C" fn(Handle, u32) -> u64,
    /// The process's shared capture manager (Xcode's Metal frame capture).
    pub MTLCaptureManager_sharedCaptureManager: unsafe extern "C" fn() -> Handle,
    /// Starts a capture of `info`'s object. The boolean is not winemetal's
    /// to give: the unix side leaves the call's result out of the return, so
    /// the document after the stop is the proof of a start.
    pub MTLCaptureManager_startCapture: unsafe extern "C" fn(Handle, *mut CaptureInfo) -> bool,
    pub MTLCaptureManager_stopCapture: unsafe extern "C" fn(Handle),
    /// Shared events, where this winemetal exports them ([`Events`]).
    pub events: Option<Events>,
}

/// winemetal's shared-event exports (DXMT's `winemetal.h`): a GPU-side
/// signal and wait between command queues. Loaded apart from the rest, so a
/// winemetal without them still gives the Metal host.
#[allow(non_snake_case)]
pub struct Events {
    /// `id<MTLSharedEvent>`, owned by the caller (starts at 0).
    pub MTLDevice_newSharedEvent: unsafe extern "C" fn(Handle) -> Handle,
    /// The event's `signaledValue`.
    pub MTLSharedEvent_signaledValue: unsafe extern "C" fn(Handle) -> u64,
    /// Sets the event's `signaledValue` from the CPU.
    pub MTLSharedEvent_signalValue: unsafe extern "C" fn(Handle, u64),
    /// `[cmdbuf encodeSignalEvent:event value:]` (no encoder open): set
    /// once the command buffer's earlier passes are done.
    pub MTLCommandBuffer_encodeSignalEvent: unsafe extern "C" fn(Handle, Handle, u64),
    /// `[cmdbuf encodeWaitForEvent:event value:]` (no encoder open): the
    /// command buffer's later passes wait for the value.
    pub MTLCommandBuffer_encodeWaitForEvent: unsafe extern "C" fn(Handle, Handle, u64),
}

#[cfg(windows)]
static REAL_RELEASE: std::sync::OnceLock<unsafe extern "C" fn(Handle)> = std::sync::OnceLock::new();
#[cfg(windows)]
static REAL_RETAIN: std::sync::OnceLock<unsafe extern "C" fn(Handle)> = std::sync::OnceLock::new();

#[cfg(windows)]
unsafe extern "C" fn ledger_release(h: Handle) {
    let last = va_ledger::released(h);
    if let Some(&f) = REAL_RELEASE.get() {
        // `TARPON_FAULT_FIX=1`: our last release of an allocation waits
        // for the work sent before it (`quarantine`).
        if let Some(bytes) = last.filter(|_| quarantine::on()) {
            quarantine::hold(quarantine::Deferred::Release(f, h), bytes);
            return;
        }
        // SAFETY: winemetal's own export, called as the caller would.
        unsafe { f(h) };
    }
}

#[cfg(windows)]
type NewTexture = unsafe extern "C" fn(Handle, *mut TextureInfo) -> Handle;
#[cfg(windows)]
type BufferTexture = unsafe extern "C" fn(Handle, *mut TextureInfo, u64, u64) -> Handle;
#[cfg(windows)]
static REAL_NEW_TEXTURE: std::sync::OnceLock<NewTexture> = std::sync::OnceLock::new();
#[cfg(windows)]
static REAL_BUFFER_TEXTURE: std::sync::OnceLock<BufferTexture> = std::sync::OnceLock::new();

/// Texture storage has no GPU address in Metal: the ledger logs its size (an
/// estimate of 4 bytes a texel), its format and its resource id, so a fault
/// can be matched to textures let go just before it.
#[cfg(windows)]
unsafe extern "C" fn ledger_new_texture(device: Handle, info: *mut TextureInfo) -> Handle {
    let Some(f) = REAL_NEW_TEXTURE.get() else {
        return 0;
    };
    // SAFETY: winemetal's own export, called as the caller would.
    let t = unsafe { f(device, info) };
    if t != 0 {
        // SAFETY: the caller's live info, filled by the call.
        let i = unsafe { &*info };
        let bytes = u64::from(i.width)
            * u64::from(i.height)
            * u64::from(i.depth.max(1))
            * u64::from(i.array_length.max(1))
            * 4;
        va_ledger::created_texture(
            "texture",
            t,
            i.gpu_resource_id,
            bytes,
            i.pixel_format,
            i.width,
            i.height,
        );
    }
    t
}

/// A texture over a buffer: its range in the buffer's address space is logged.
#[cfg(windows)]
unsafe extern "C" fn ledger_buffer_texture(
    buffer: Handle,
    info: *mut TextureInfo,
    offset: u64,
    row: u64,
) -> Handle {
    let Some(f) = REAL_BUFFER_TEXTURE.get() else {
        return 0;
    };
    // SAFETY: winemetal's own export, called as the caller would.
    let t = unsafe { f(buffer, info, offset, row) };
    if t != 0 {
        // SAFETY: the caller's live info.
        let i = unsafe { &*info };
        va_ledger::created_texture(
            "buffer-texture",
            t,
            i.gpu_resource_id,
            row * u64::from(i.height.max(1)),
            i.pixel_format,
            i.width,
            i.height,
        );
        va_ledger::event(format_args!(
            "  buffer-texture h={t:#x} over buffer h={buffer:#x} offset={offset:#x} row={row:#x}"
        ));
    }
    t
}

#[cfg(windows)]
unsafe extern "C" fn ledger_retain(h: Handle) {
    va_ledger::retained(h);
    if let Some(f) = REAL_RETAIN.get() {
        // SAFETY: winemetal's own export, called as the caller would.
        unsafe { f(h) };
    }
}

#[cfg(windows)]
impl Winemetal {
    /// `winemetal.dll`'s exports, or `None` where it is not installed (on
    /// Windows, or a Wine without it): the Metal host is then unavailable.
    pub fn get() -> Option<&'static Winemetal> {
        static LOADED: std::sync::OnceLock<Option<Winemetal>> = std::sync::OnceLock::new();
        LOADED.get_or_init(Self::load).as_ref()
    }

    // Each `export!` transmutes to the type of the field it fills, which
    // states the export's C signature; spelling it twice would only let the
    // two drift apart.
    #[allow(clippy::missing_transmute_annotations)]
    fn load() -> Option<Winemetal> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
        // SAFETY: a NUL-terminated name; loading a DLL runs its DllMain,
        // which for winemetal only connects its unix library.
        let module = unsafe { LoadLibraryA(c"winemetal.dll".as_ptr().cast()) };
        if module.is_null() {
            return None;
        }
        macro_rules! export {
            ($name:ident) => {{
                let name = concat!(stringify!($name), "\0").as_ptr();
                // SAFETY: a module we loaded and a NUL-terminated name.
                let f = unsafe { GetProcAddress(module, name) }?;
                // SAFETY: the export of that name has the C signature of
                // winemetal.h (v0.80) that the field declares.
                unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, _>(f) }
            }};
        }
        // Optional: `None` where any one of them is missing.
        let events = (|| {
            Some(Events {
                MTLDevice_newSharedEvent: export!(MTLDevice_newSharedEvent),
                MTLSharedEvent_signaledValue: export!(MTLSharedEvent_signaledValue),
                MTLSharedEvent_signalValue: export!(MTLSharedEvent_signalValue),
                MTLCommandBuffer_encodeSignalEvent: export!(MTLCommandBuffer_encodeSignalEvent),
                MTLCommandBuffer_encodeWaitForEvent: export!(MTLCommandBuffer_encodeWaitForEvent),
            })
        })();
        let mut loaded = Winemetal {
            events,
            WMTCopyAllDevices: export!(WMTCopyAllDevices),
            NSArray_object: export!(NSArray_object),
            NSObject_retain: export!(NSObject_retain),
            NSObject_release: export!(NSObject_release),
            NSAutoreleasePool_alloc_init: export!(NSAutoreleasePool_alloc_init),
            MTLDevice_newCommandQueue: export!(MTLDevice_newCommandQueue),
            MTLDevice_newBuffer: export!(MTLDevice_newBuffer),
            DispatchData_alloc_init: export!(DispatchData_alloc_init),
            MTLDevice_newLibrary: export!(MTLDevice_newLibrary),
            MTLLibrary_newFunction: export!(MTLLibrary_newFunction),
            MTLDevice_newComputePipelineState: export!(MTLDevice_newComputePipelineState),
            MTLCommandQueue_commandBuffer: export!(MTLCommandQueue_commandBuffer),
            MTLCommandBuffer_computeCommandEncoder: export!(MTLCommandBuffer_computeCommandEncoder),
            MTLComputeCommandEncoder_encodeCommands: export!(
                MTLComputeCommandEncoder_encodeCommands
            ),
            MTLCommandBuffer_blitCommandEncoder: export!(MTLCommandBuffer_blitCommandEncoder),
            MTLBlitCommandEncoder_encodeCommands: export!(MTLBlitCommandEncoder_encodeCommands),
            MTLDevice_newTexture: export!(MTLDevice_newTexture),
            MTLBuffer_newTexture: export!(MTLBuffer_newTexture),
            MTLTexture_newTextureView: export!(MTLTexture_newTextureView),
            MTLDevice_newSamplerState: export!(MTLDevice_newSamplerState),
            MTLCommandEncoder_endEncoding: export!(MTLCommandEncoder_endEncoding),
            MTLCommandBuffer_commit: export!(MTLCommandBuffer_commit),
            MTLCommandBuffer_waitUntilCompleted: export!(MTLCommandBuffer_waitUntilCompleted),
            MTLCommandBuffer_status: export!(MTLCommandBuffer_status),
            MTLCommandBuffer_renderCommandEncoder: export!(MTLCommandBuffer_renderCommandEncoder),
            MTLRenderCommandEncoder_encodeCommands: export!(MTLRenderCommandEncoder_encodeCommands),
            MTLDevice_newDepthStencilState: export!(MTLDevice_newDepthStencilState),
            MTLCommandBuffer_error: export!(MTLCommandBuffer_error),
            NSObject_description: export!(NSObject_description),
            NSString_getCString: export!(NSString_getCString),
            MTLDevice_newFence: export!(MTLDevice_newFence),
            MTLCommandBuffer_property: export!(MTLCommandBuffer_property),
            MTLCaptureManager_sharedCaptureManager: export!(MTLCaptureManager_sharedCaptureManager),
            MTLCaptureManager_startCapture: export!(MTLCaptureManager_startCapture),
            MTLCaptureManager_stopCapture: export!(MTLCaptureManager_stopCapture),
        };
        if va_ledger::enabled() {
            // `TARPON_VA_LEDGER`, `TARPON_FAULT_TRACE`,
            // `TARPON_FAULT_FIX`: count our retains and releases of the
            // objects it knows, to log (or hold back) when they go.
            let _ = REAL_RELEASE.set(loaded.NSObject_release);
            let _ = REAL_RETAIN.set(loaded.NSObject_retain);
            loaded.NSObject_release = ledger_release;
            loaded.NSObject_retain = ledger_retain;
            let _ = REAL_NEW_TEXTURE.set(loaded.MTLDevice_newTexture);
            let _ = REAL_BUFFER_TEXTURE.set(loaded.MTLBuffer_newTexture);
            loaded.MTLDevice_newTexture = ledger_new_texture;
            loaded.MTLBuffer_newTexture = ledger_buffer_texture;
        }
        Some(loaded)
    }

    /// The first Metal device (an Apple Silicon Mac has one), retained.
    pub fn default_device(&self) -> Option<Handle> {
        // SAFETY: winemetal calls; the array is ours to release, the device
        // is retained before it goes.
        unsafe {
            let all = (self.WMTCopyAllDevices)();
            if all == 0 {
                return None;
            }
            let device = (self.NSArray_object)(all, 0);
            if device != 0 {
                (self.NSObject_retain)(device);
            }
            (self.NSObject_release)(all);
            (device != 0).then_some(device)
        }
    }

    /// A new buffer of `len` bytes with resource `options`, its GPU address,
    /// and its CPU address where the CPU reaches it (null for private ones).
    ///
    /// Shared buffers take whole 16 KiB pages: Metal puts small ones several
    /// to a page, and when this process's code (translated by Rosetta) wrote
    /// into one, making the next froze the thread in a loop of faults that
    /// never came back (M3's test, 512- and 1,536-byte buffers, then 72
    /// bytes). Their reported length stays the one asked for by the caller.
    pub fn new_buffer(
        &self,
        device: Handle,
        len: u64,
        options: u64,
    ) -> Option<(Handle, u64, *mut u8)> {
        let len = if options & STORAGE_PRIVATE == 0 {
            len.next_multiple_of(16 << 10)
        } else {
            len
        };
        let mut info = BufferInfo {
            length: len,
            options,
            memory: MemoryPointer {
                ptr: std::ptr::null_mut(),
            },
            gpu_address: 0,
        };
        // SAFETY: a winemetal call; `info` outlives it.
        let buffer = unsafe { (self.MTLDevice_newBuffer)(device, &mut info) };
        if buffer != 0 {
            va_ledger::created("buffer", buffer, info.gpu_address, len);
        }
        (buffer != 0).then_some((buffer, info.gpu_address, info.memory.ptr.cast()))
    }

    /// A buffer over `len` bytes of our memory at `ptr`, shared with the
    /// GPU without a copy, and its GPU address.
    ///
    /// # Safety
    /// `ptr..ptr + len` stays mapped and is not freed while the buffer lives.
    pub unsafe fn buffer_over(
        &self,
        device: Handle,
        ptr: *mut c_void,
        len: u64,
    ) -> Option<(Handle, u64)> {
        // SAFETY: by the caller.
        unsafe { self.buffer_over_with(device, ptr, len, STORAGE_SHARED) }
    }

    /// [`Winemetal::buffer_over`] with Metal resource `options` (its hazard
    /// tracking mode, [`HAZARD_UNTRACKED`]).
    ///
    /// # Safety
    /// As [`Winemetal::buffer_over`].
    pub unsafe fn buffer_over_with(
        &self,
        device: Handle,
        ptr: *mut c_void,
        len: u64,
        options: u64,
    ) -> Option<(Handle, u64)> {
        let mut info = BufferInfo {
            length: len,
            options,
            memory: MemoryPointer { ptr },
            gpu_address: 0,
        };
        // SAFETY: by the caller; `info` outlives the call.
        let buffer = unsafe { (self.MTLDevice_newBuffer)(device, &mut info) };
        if buffer != 0 {
            va_ledger::created("over", buffer, info.gpu_address, len);
        }
        (buffer != 0 && info.memory.ptr == ptr).then_some((buffer, info.gpu_address))
    }

    /// `function` of the metallib `bytes`, retained (the library goes; the
    /// function keeps what it needs of it).
    pub fn function(
        &self,
        device: Handle,
        bytes: &[u8],
        function: &std::ffi::CStr,
    ) -> Result<Handle, &'static str> {
        // SAFETY: winemetal calls; `bytes` and `function` outlive them.
        unsafe {
            let data = (self.DispatchData_alloc_init)(bytes.as_ptr() as u64, bytes.len() as u64);
            let mut error = 0;
            let library = (self.MTLDevice_newLibrary)(device, data, &mut error);
            (self.NSObject_release)(data);
            if library == 0 {
                return Err("the metallib was refused");
            }
            let f = (self.MTLLibrary_newFunction)(library, function.as_ptr());
            (self.NSObject_release)(library);
            if f == 0 {
                Err("no such function in the metallib")
            } else {
                Ok(f)
            }
        }
    }

    /// The Metal library of the metallib `bytes`, retained.
    pub fn library(&self, device: Handle, bytes: &[u8]) -> Result<Handle, &'static str> {
        // SAFETY: winemetal calls; `bytes` outlives them.
        unsafe {
            let data = (self.DispatchData_alloc_init)(bytes.as_ptr() as u64, bytes.len() as u64);
            let mut error = 0;
            let library = (self.MTLDevice_newLibrary)(device, data, &mut error);
            (self.NSObject_release)(data);
            if library == 0 {
                Err("the metallib was refused")
            } else {
                Ok(library)
            }
        }
    }

    /// A compute pipeline for `function` of the metallib `bytes`.
    pub fn compute_pipeline(
        &self,
        device: Handle,
        bytes: &[u8],
        function: &std::ffi::CStr,
    ) -> Result<Handle, &'static str> {
        let library = self.library(device, bytes)?;
        let pso = self.compute_pipeline_in(device, library, function);
        // SAFETY: the library made above, released once.
        unsafe { (self.NSObject_release)(library) };
        pso
    }

    /// A compute pipeline for `function` of `library` (which stays the
    /// caller's).
    pub fn compute_pipeline_in(
        &self,
        device: Handle,
        library: Handle,
        function: &std::ffi::CStr,
    ) -> Result<Handle, &'static str> {
        self.compute_pipeline_flagged(device, library, function, false)
    }

    /// [`Winemetal::compute_pipeline_in`] with winemetal's one
    /// threadgroup-size field: whether the size is a whole number of SIMD
    /// groups (it has no field for the largest size).
    pub fn compute_pipeline_flagged(
        &self,
        device: Handle,
        library: Handle,
        function: &std::ffi::CStr,
        multiple_of_width: bool,
    ) -> Result<Handle, &'static str> {
        // SAFETY: winemetal calls on the caller's live device and library;
        // `function` outlives them.
        unsafe {
            let f = (self.MTLLibrary_newFunction)(library, function.as_ptr());
            if f == 0 {
                return Err("no such function in the library");
            }
            let info = ComputePipelineInfo {
                compute_function: f,
                binary_archives_for_lookup: ConstMemoryPointer {
                    ptr: std::ptr::null(),
                },
                binary_archive_for_serialization: 0,
                num_binary_archives_for_lookup: 0,
                fail_on_binary_archive_miss: false,
                padding: 0,
                tgsize_is_multiple_of_sgwidth: multiple_of_width,
                immutable_buffers: 0,
            };
            let mut error = 0;
            let pso = (self.MTLDevice_newComputePipelineState)(device, &info, &mut error);
            (self.NSObject_release)(f);
            if pso == 0 {
                Err("the compute pipeline was refused")
            } else {
                Ok(pso)
            }
        }
    }

    /// Runs `groups` threadgroups of `threads` threads of `pso` with
    /// `buffer` at index 0, on a command buffer of `queue`, and waits for
    /// it. Its status at the end.
    pub fn dispatch_and_wait(
        &self,
        queue: Handle,
        pso: Handle,
        buffer: Handle,
        threads: u64,
        groups: u64,
    ) -> CommandBufferStatus {
        let dispatch = CmdDispatch {
            base: CmdBase::new(compute::DISPATCH),
            size: Size {
                width: groups,
                height: 1,
                depth: 1,
            },
        };
        let mut set_buffer = CmdSetBuffer {
            base: CmdBase::new(compute::SET_BUFFER),
            buffer,
            offset: 0,
            index: 0,
        };
        set_buffer.base.next.ptr = (&raw const dispatch).cast();
        let mut set_pso = CmdSetPso {
            base: CmdBase::new(compute::SET_PSO),
            pso,
            threadgroup_size: Size {
                width: threads,
                height: 1,
                depth: 1,
            },
        };
        set_pso.base.next.ptr = (&raw const set_buffer).cast();
        let _encoding = crate::encoding::enter();
        // SAFETY: winemetal calls on objects of ours; the command chain lives
        // on this stack until `encodeCommands` returns. The command buffer
        // and its encoder come back autoreleased: a pool of this thread's
        // holds them until the status is read (unix calls run on the
        // calling thread, so the pool spans them).
        unsafe {
            let pool = (self.NSAutoreleasePool_alloc_init)();
            let cmdbuf = (self.MTLCommandQueue_commandBuffer)(queue);
            let encoder = (self.MTLCommandBuffer_computeCommandEncoder)(cmdbuf, false);
            (self.MTLComputeCommandEncoder_encodeCommands)(encoder, &set_pso.base);
            (self.MTLCommandEncoder_endEncoding)(encoder);
            (self.MTLCommandBuffer_commit)(cmdbuf);
            (self.MTLCommandBuffer_waitUntilCompleted)(cmdbuf);
            let status = (self.MTLCommandBuffer_status)(cmdbuf);
            (self.NSObject_release)(pool);
            status
        }
    }
}

/// One compute dispatch's bindings for [`Winemetal::compute`].
pub struct Compute<'a> {
    pub pso: Handle,
    /// Threads per group.
    pub threads: [u64; 3],
    /// Buffers bound by index (the converter's: 0 the resource heap, 1 the
    /// sampler heap, 2 the top-level argument buffer).
    pub buffers: &'a [(u8, Handle)],
    /// Resources reached through argument buffers, with their `USAGE_*`.
    pub used: &'a [(Handle, u32)],
    pub groups: [u64; 3],
}

#[cfg(windows)]
impl Winemetal {
    /// Why the command buffer `cmdbuf` failed: its `NSError`'s description
    /// (`Error Domain=MTLCommandBufferErrorDomain Code=3 "... (... PageFault)"`,
    /// say), or `None` where it has none. Call it while the command buffer is
    /// alive (before its autorelease pool goes).
    pub fn command_buffer_error(&self, cmdbuf: Handle) -> Option<String> {
        const UTF8: u64 = 4;
        let mut text = vec![0u8; 2048];
        // SAFETY: winemetal calls; the error and its description are
        // autoreleased, so a pool of ours holds them until they are copied.
        unsafe {
            let pool = (self.NSAutoreleasePool_alloc_init)();
            let error = (self.MTLCommandBuffer_error)(cmdbuf);
            let description = if error == 0 {
                0
            } else {
                (self.NSObject_description)(error)
            };
            if description != 0 {
                (self.NSString_getCString)(
                    description,
                    text.as_mut_ptr().cast(),
                    text.len() as u64,
                    UTF8,
                );
            }
            (self.NSObject_release)(pool);
            if description == 0 {
                return None;
            }
        }
        let end = text.iter().position(|&b| b == 0).unwrap_or(text.len());
        Some(String::from_utf8_lossy(&text[..end]).into_owned())
    }

    /// Runs one compute dispatch on a command buffer of `queue` and waits
    /// for it; its status at the end.
    pub fn compute(&self, queue: Handle, c: &Compute) -> CommandBufferStatus {
        self.compute_checked(queue, c).0
    }

    /// As [`Winemetal::compute`], with why the command buffer failed where
    /// it did not complete ([`Winemetal::command_buffer_error`]).
    pub fn compute_checked(
        &self,
        queue: Handle,
        c: &Compute,
    ) -> (CommandBufferStatus, Option<String>) {
        self.compute_labeled(queue, c, None)
    }

    /// As [`Winemetal::compute_checked`]; with `debug`, on a command buffer
    /// of tarponmsc's that records encoder status ([`Msc::command_buffer`]),
    /// whose command buffer and encoder are labelled with the text, and why
    /// it failed told with its encoders' states ([`Msc::report`]).
    pub fn compute_labeled(
        &self,
        queue: Handle,
        c: &Compute,
        debug: Option<(&Msc, &str)>,
    ) -> (CommandBufferStatus, Option<String>) {
        let size = |s: [u64; 3]| Size {
            width: s[0],
            height: s[1],
            depth: s[2],
        };
        let mut set_pso = CmdSetPso {
            base: CmdBase::new(compute::SET_PSO),
            pso: c.pso,
            threadgroup_size: size(c.threads),
        };
        let mut buffers: Vec<CmdSetBuffer> = c
            .buffers
            .iter()
            .map(|&(index, buffer)| CmdSetBuffer {
                base: CmdBase::new(compute::SET_BUFFER),
                buffer,
                offset: 0,
                index,
            })
            .collect();
        let mut used: Vec<CmdUseResource> = c
            .used
            .iter()
            .map(|&(resource, usage)| CmdUseResource {
                base: CmdBase::new(compute::USE_RESOURCE),
                resource,
                usage,
            })
            .collect();
        let dispatch = CmdDispatch {
            base: CmdBase::new(compute::DISPATCH),
            size: size(c.groups),
        };
        // The chain, linked once nothing moves: pipeline, buffers, used
        // resources, dispatch.
        let mut chain: Vec<*mut CmdBase> = vec![&raw mut set_pso.base];
        chain.extend(buffers.iter_mut().map(|b| &raw mut b.base));
        chain.extend(used.iter_mut().map(|u| &raw mut u.base));
        let last = (&raw const dispatch.base).cast::<std::ffi::c_void>();
        for w in chain.windows(2) {
            // SAFETY: pointers to the commands above, alive until the end.
            unsafe { (*w[0]).next.ptr = w[1].cast_const().cast() };
        }
        // SAFETY: as above; the chain's last command before the dispatch.
        unsafe { (**chain.last().expect("the pipeline at least")).next.ptr = last };
        let _encoding = crate::encoding::enter();
        // SAFETY: winemetal calls on objects of ours; the chain lives on
        // this stack until `encodeCommands` returns; the command buffer and
        // encoder are held by this thread's autorelease pool until the end.
        unsafe {
            let pool = (self.NSAutoreleasePool_alloc_init)();
            let cmdbuf = debug
                .and_then(|(msc, _)| msc.command_buffer(queue))
                .unwrap_or_else(|| (self.MTLCommandQueue_commandBuffer)(queue));
            let encoder = (self.MTLCommandBuffer_computeCommandEncoder)(cmdbuf, false);
            if let Some((msc, label)) = debug {
                msc.label(cmdbuf, label);
                msc.label(encoder, label);
            }
            (self.MTLComputeCommandEncoder_encodeCommands)(encoder, &set_pso.base);
            (self.MTLCommandEncoder_endEncoding)(encoder);
            (self.MTLCommandBuffer_commit)(cmdbuf);
            (self.MTLCommandBuffer_waitUntilCompleted)(cmdbuf);
            let status = (self.MTLCommandBuffer_status)(cmdbuf);
            let why = if status == CommandBufferStatus::Completed {
                None
            } else {
                debug
                    .and_then(|(msc, _)| msc.report(cmdbuf))
                    .or_else(|| self.command_buffer_error(cmdbuf))
            };
            (self.NSObject_release)(pool);
            (status, why)
        }
    }
}

/// `IRDescriptorTableEntry` of Apple's Metal Shader Converter runtime: one
/// slot of a descriptor heap or table in a Metal buffer.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DescriptorEntry {
    pub gpu_va: u64,
    pub texture_view_id: u64,
    pub metadata: u64,
}

const _: () = assert!(size_of::<DescriptorEntry>() == 24);

impl DescriptorEntry {
    /// A buffer (`IRDescriptorTableSetBuffer`): its address, its size in
    /// bytes in the metadata's low 32 bits.
    pub fn buffer(gpu_va: u64, size: u64) -> Self {
        DescriptorEntry {
            gpu_va,
            texture_view_id: 0,
            metadata: size & 0xffff_ffff,
        }
    }

    /// A texture (`IRDescriptorTableSetTexture`): its `gpuResourceID`, the
    /// minimum LOD clamp's bits low and `metadata` high.
    pub fn texture(resource_id: u64, min_lod_clamp: f32, metadata: u32) -> Self {
        DescriptorEntry {
            gpu_va: 0,
            texture_view_id: resource_id,
            metadata: u64::from(min_lod_clamp.to_bits()) | u64::from(metadata) << 32,
        }
    }

    /// A sampler (`IRDescriptorTableSetSampler`): its `gpuResourceID`, the LOD
    /// bias's bits.
    pub fn sampler(resource_id: u64, lod_bias: f32) -> Self {
        DescriptorEntry {
            gpu_va: resource_id,
            texture_view_id: 0,
            metadata: u64::from(lod_bias.to_bits()),
        }
    }
}

/// The converter's buffer indices (`metal_irconverter_runtime.h`).
pub mod bind {
    pub const RESOURCE_HEAP: u8 = 0;
    pub const SAMPLER_HEAP: u8 = 1;
    pub const ARGUMENT_BUFFER: u8 = 2;
}

/// A shader converted for Metal by [`Msc::convert`].
#[derive(Debug)]
pub struct Converted {
    /// The converter's `IRShaderStage`.
    pub stage: u32,
    pub metallib: Vec<u8>,
    /// The reflection as JSON.
    pub reflection: String,
    /// A vertex shader's stage-in function as a Metal library, when it was
    /// converted for a geometry shader ([`Msc::convert_ex`]); else empty.
    pub stage_in: Vec<u8>,
}

impl Converted {
    /// The top-level argument buffer's entries: (byte offset, size, type).
    pub fn argument_buffer(&self) -> Vec<(u64, u64, String)> {
        let Some(start) = self.reflection.find("\"TopLevelArgumentBuffer\":[") else {
            return Vec::new();
        };
        let rest = &self.reflection[start..];
        let end = rest.find(']').unwrap_or(rest.len());
        rest[..end]
            .split('{')
            .skip(1)
            .filter_map(|e| {
                let num = |key: &str| -> Option<u64> {
                    let at = e.find(&format!("\"{key}\":"))? + key.len() + 3;
                    e[at..]
                        .split(|c: char| !c.is_ascii_digit())
                        .next()?
                        .parse()
                        .ok()
                };
                let kind = e
                    .find("\"Type\":\"")
                    .map(|at| e[at + 8..].split('"').next().unwrap_or("").to_string());
                Some((num("EltOffset")?, num("Size")?, kind.unwrap_or_default()))
            })
            .collect()
    }

    /// The numbers of the array `key` (a mesh or amplification shader's
    /// `num_threads`, say).
    pub fn numbers(&self, key: &str) -> Option<Vec<u64>> {
        let at = self.reflection.find(&format!("\"{key}\":["))? + key.len() + 4;
        self.reflection[at..]
            .split(']')
            .next()?
            .split(',')
            .map(|n| n.trim().parse::<u64>().ok())
            .collect()
    }

    /// The number `key` at the top of the reflection
    /// (`max_payload_size_in_bytes`, say).
    pub fn number(&self, key: &str) -> Option<i64> {
        let at = self.reflection.find(&format!("\"{key}\":"))? + key.len() + 3;
        let rest = self.reflection[at..].trim_start();
        let end = rest
            .find(|c: char| c != '-' && !c.is_ascii_digit())
            .unwrap_or(rest.len());
        rest[..end].parse().ok()
    }

    /// A vertex shader's inputs: each semantic as the converter names it
    /// (lowercase name and index: `texcoord0`) and its attribute, counted
    /// from `kIRStageInAttributeStartIndex`.
    pub fn vertex_inputs(&self) -> Vec<(String, u32)> {
        let Some(start) = self.reflection.find("\"vertex_inputs\":[") else {
            return Vec::new();
        };
        let rest = &self.reflection[start..];
        let end = rest.find(']').unwrap_or(rest.len());
        rest[..end]
            .split('{')
            .skip(1)
            .filter_map(|e| {
                let at = e.find("\"index\":")? + 8;
                let index = e[at..]
                    .split(|c: char| !c.is_ascii_digit())
                    .next()?
                    .parse()
                    .ok()?;
                let at = e.find("\"name\":\"")? + 8;
                let name = e[at..].split('"').next()?.to_string();
                Some((name, index))
            })
            .collect()
    }

    /// Threads per group of a compute shader (`tg_size`).
    pub fn threads(&self) -> Option<[u64; 3]> {
        let at = self.reflection.find("\"tg_size\":[")? + 11;
        let mut it = self.reflection[at..]
            .split(']')
            .next()?
            .split(',')
            .map(|n| n.trim().parse::<u64>());
        Some([it.next()?.ok()?, it.next()?.ok()?, it.next()?.ok()?])
    }
}

/// `tarponmsc.dll` (`crates/tarponmsc`): Apple's Metal Shader Converter
/// on the Mac side of this Wine process.
#[cfg_attr(not(windows), allow(dead_code))]
pub struct Msc {
    convert: unsafe extern "system" fn(*mut std::ffi::c_void) -> i32,
    release: unsafe extern "system" fn(*mut std::ffi::c_void) -> i32,
    pipeline: unsafe extern "system" fn(*mut std::ffi::c_void) -> i32,
    residency: unsafe extern "system" fn(*mut std::ffi::c_void) -> i32,
    /// `tarpon_msc_debug`, where this tarponmsc has it.
    debug: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// Geometry conversions and heap sizes: `None` from an older tarponmsc.
    convert_ex: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    release_ex: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    size_and_align: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// The pipeline archive's two calls: `None` from an older tarponmsc.
    archive: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    archived_pipeline: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// Metal libraries compiled from source: `None` from an older tarponmsc.
    library_from_source: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// Placement heaps, sparse buffers and their mappings: `None` from an
    /// older tarponmsc.
    tiles: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// Metal 4 command encoding for the title's compute and copy work:
    /// `None` from an older tarponmsc.
    mtl4: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// Indirect command buffers for `ExecuteIndirect`'s dispatches: `None`
    /// from an older tarponmsc.
    icb: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// The env mirror into the unix library's C environ: `None` from an
    /// older tarponmsc.
    set_env: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// Per-thread CPU times for the census: `None` from an older
    /// tarponmsc.
    thread_cpu: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// The native HUD: `None` from an older tarponmsc.
    hud: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// Ray tracing on Metal's acceleration structures: `None` from an older
    /// tarponmsc.
    rt: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// Textures made without GPU-optimized contents
    /// ([`Msc::plain_texture`]): `None` from an older tarponmsc.
    plain_texture: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
    /// The protect probe's thread sampler and shared counters
    /// ([`protprobe`]): `None` from an older tarponmsc.
    protprobe: Option<unsafe extern "system" fn(*mut std::ffi::c_void) -> i32>,
}

/// A request about the pipeline archive (`crates/tarponmsc-unix`'s
/// `archive::ArchiveParams`, field for field): see [`Msc::archive_open`].
#[repr(C)]
pub struct ArchiveParams {
    pub op: u32,
    pub reserved: u32,
    pub device: u64,
    pub dir: *const c_char,
    pub budget_mb: u64,
    pub quiet_ms: u64,
    pub max_age_ms: u64,
    pub shards: u64,
    pub removed: u64,
    pub hits: u64,
    pub misses: u64,
    pub added: u64,
    pub add_failures: u64,
    pub pending: u64,
    pub hit_us: u64,
    pub miss_us: u64,
    pub written: u64,
    pub written_bytes: u64,
    pub write_ms: u64,
    pub folder: [u8; 512],
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<ArchiveParams>() == 912);

/// One env entry mirrored into the C environ the unix library reads
/// (`crates/tarponmsc-unix`'s `archive::SetEnvParams`, field for field):
/// see [`Msc::set_env`].
#[repr(C)]
#[derive(Default)]
pub struct SetEnvParams {
    pub name: *const c_char,
    pub value: *const c_char,
}

const _: () = assert!(size_of::<SetEnvParams>() == 16);

/// What the pipeline archive says of itself ([`Msc::archive_open`],
/// [`Msc::archive_write`]).
#[derive(Clone, Debug, Default)]
pub struct ArchiveState {
    /// The shard folder (a unix path).
    pub folder: String,
    /// Shards looked up in, and shards removed when it opened (damaged, or
    /// over the budget).
    pub shards: u64,
    pub removed: u64,
    /// Pipelines found in it, compiled by Metal, added to this run's
    /// shard, not added, and added but not written yet.
    pub hits: u64,
    pub misses: u64,
    pub added: u64,
    pub add_failures: u64,
    pub pending: u64,
    /// Microseconds making the pipelines found, and those compiled (with
    /// their lookups and additions).
    pub hit_us: u64,
    pub miss_us: u64,
    /// Of the last write: pipelines, bytes and milliseconds (0 if nothing
    /// was written).
    pub written: u64,
    pub written_bytes: u64,
    pub write_ms: u64,
}

impl Default for ArchiveParams {
    fn default() -> Self {
        ArchiveParams {
            op: 0,
            reserved: 0,
            device: 0,
            dir: std::ptr::null(),
            budget_mb: 0,
            quiet_ms: 0,
            max_age_ms: 0,
            shards: 0,
            removed: 0,
            hits: 0,
            misses: 0,
            added: 0,
            add_failures: 0,
            pending: 0,
            hit_us: 0,
            miss_us: 0,
            written: 0,
            written_bytes: 0,
            write_ms: 0,
            folder: [0; 512],
            error: [0; 256],
        }
    }
}

#[cfg(windows)]
impl ArchiveParams {
    fn state(&self) -> ArchiveState {
        let end = self
            .folder
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.folder.len());
        ArchiveState {
            folder: String::from_utf8_lossy(&self.folder[..end]).into_owned(),
            shards: self.shards,
            removed: self.removed,
            hits: self.hits,
            misses: self.misses,
            added: self.added,
            add_failures: self.add_failures,
            pending: self.pending,
            hit_us: self.hit_us,
            miss_us: self.miss_us,
            written: self.written,
            written_bytes: self.written_bytes,
            write_ms: self.write_ms,
        }
    }
}

/// A pipeline made with the archive (`crates/tarponmsc-unix`'s
/// `archive::ArchivedParams`, field for field).
#[repr(C)]
struct ArchivedParams {
    kind: u32,
    hit: u32,
    device: u64,
    function: u64,
    render: *mut render::PipelineParams,
    pso: u64,
    error: [u8; 256],
    /// In (kind 2): `maxTotalThreadsPerThreadgroup`.
    max_threads: u32,
    reserved: u32,
}

const _: () = assert!(size_of::<ArchivedParams>() == 304);

/// The NUL-terminated text in `bytes`.
#[cfg(windows)]
fn text_of(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// What a stage is converted for ([`Msc::convert_ex`]).
#[derive(Clone, Copy, Debug)]
pub enum Purpose<'a> {
    /// A pixel shader that blends with its second output (`SRC1_*`).
    DualSourcePixel,
    /// The vertex shader before a geometry shader whose input primitives
    /// are `topology` (`IRInputTopology`: points 1, lines 2, triangles 3),
    /// reading vertex buffers laid out as `layout` says.
    Vertex {
        topology: u32,
        layout: &'a [LayoutElement],
    },
    /// The geometry shader.
    Geometry { topology: u32 },
}

/// A vertex input for the stage-in function of a vertex shader before a
/// geometry shader (`crates/tarponmsc-unix`'s `LayoutElement`): the
/// semantic's NUL-terminated name and `IRInputElementDescriptor1`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LayoutElement {
    pub name: *const c_char,
    pub semantic_index: u32,
    /// `DXGI_FORMAT`.
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    /// 0 per vertex, 1 per instance.
    pub class: u32,
    pub step_rate: u32,
}

const _: () = assert!(size_of::<LayoutElement>() == 32);

/// `crates/tarponmsc-unix`'s `ConvertExParams`.
#[repr(C)]
struct ConvertExParams {
    base: ConvertParams,
    purpose: u32,
    topology: u32,
    layout: *const LayoutElement,
    layout_count: u64,
    stage_in: *mut u8,
    stage_in_size: u64,
}

const _: () = assert!(size_of::<ConvertExParams>() == 360);

/// What a resource takes in a Metal heap (`crates/tarponmsc-unix`'s
/// `SizeParams`): a buffer (`kind` 0) of `length` bytes, or a texture
/// (`kind` 1) as `MTLTextureDescriptor` describes one; with
/// `MTLResourceOptions`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SizeParams {
    pub device: u64,
    pub kind: u32,
    pub texture_type: u32,
    pub pixel_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_length: u32,
    pub mips: u32,
    pub samples: u32,
    pub usage: u32,
    pub options: u64,
    pub length: u64,
    pub size: u64,
    pub align: u64,
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<SizeParams>() == 336);

/// A Metal library compiled from source (`crates/tarponmsc-unix`'s
/// `SourceParams`).
#[repr(C)]
struct SourceParams {
    device: u64,
    source: *const c_char,
    library: u64,
    error: [u8; 256],
}

const _: () = assert!(size_of::<SourceParams>() == 280);

/// A texture made without GPU-optimized contents (`crates/tarponmsc-unix`'s
/// `plain::PlainTextureParams`, field for field): see [`Msc::plain_texture`].
#[repr(C)]
pub struct PlainTextureParams {
    pub device: u64,
    pub texture_type: u32,
    pub pixel_format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub array_length: u32,
    pub mips: u32,
    pub samples: u32,
    pub usage: u32,
    /// 1: `allowGPUOptimizedContents = NO`.
    pub plain: u32,
    pub options: u64,
    pub texture: u64,
    pub gpu_resource_id: u64,
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<PlainTextureParams>() == 328);

impl PlainTextureParams {
    /// The request for a plain texture of `info` (its `bits` unpacked as
    /// [`TextureInfo::bits`] packs them) on `device`.
    pub fn of(device: Handle, info: &TextureInfo) -> PlainTextureParams {
        PlainTextureParams {
            device,
            texture_type: info.bits & 0xff,
            pixel_format: info.pixel_format,
            width: info.width,
            height: info.height,
            depth: info.depth,
            array_length: info.array_length,
            mips: (info.bits >> 8) & 0xff,
            samples: (info.bits >> 16) & 0xff,
            usage: (info.bits >> 24) & 0xff,
            plain: 1,
            options: info.options,
            texture: 0,
            gpu_resource_id: 0,
            error: [0; 256],
        }
    }
}

impl Default for SizeParams {
    fn default() -> Self {
        SizeParams {
            device: 0,
            kind: 0,
            texture_type: 0,
            pixel_format: 0,
            width: 1,
            height: 1,
            depth: 1,
            array_length: 1,
            mips: 1,
            samples: 1,
            usage: 0,
            options: 0,
            length: 0,
            size: 0,
            align: 0,
            error: [0; 256],
        }
    }
}

/// A request to tarponmsc's tiles call (`crates/tarponmsc-unix`'s
/// `tiles::TilesParams`, field for field): see [`Msc::tiles_heap_create`]
/// and the calls after it.
#[repr(C)]
pub struct TilesParams {
    pub op: u32,
    pub page: u32,
    pub device: u64,
    pub size: u64,
    pub heap: u64,
    pub buffer: u64,
    pub gpu: u64,
    pub cpu: u64,
    pub queue: u64,
    pub cmdbuf: u64,
    pub event: u64,
    pub after: u64,
    pub value: u64,
    pub timeout_ms: u64,
    pub ops: *const TileOp,
    pub op_count: u64,
    pub unmaps: *const TileUnmap,
    pub unmap_count: u64,
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<TilesParams>() == 392);

impl TilesParams {
    /// A request for `op` with nothing else filled in.
    pub fn new(op: u32) -> TilesParams {
        TilesParams {
            op,
            page: 0,
            device: 0,
            size: 0,
            heap: 0,
            buffer: 0,
            gpu: 0,
            cpu: 0,
            queue: 0,
            cmdbuf: 0,
            event: 0,
            after: 0,
            value: 0,
            timeout_ms: 0,
            ops: std::ptr::null(),
            op_count: 0,
            unmaps: std::ptr::null(),
            unmap_count: 0,
            error: [0; 256],
        }
    }
}

/// The tiles call's operations ([`TilesParams::op`]).
pub mod tiles_op {
    pub const HEAP_CREATE: u32 = 0;
    pub const HEAP_RELEASE: u32 = 1;
    pub const BUFFER_CREATE: u32 = 2;
    pub const BUFFER_RELEASE: u32 = 3;
    pub const MAP: u32 = 4;
    pub const MAP_ORDERED: u32 = 5;
    pub const CMDBUF_SIGNAL: u32 = 6;
    pub const CMDBUF_WAIT: u32 = 7;
    pub const WAIT: u32 = 8;
    pub const EVENT: u32 = 9;
    pub const QUEUE_RELEASE: u32 = 10;
    /// As `WAIT`, with kicks while the event is late (a tarponmsc that
    /// has it; one that does not fails with "an unknown tiles op").
    pub const WAIT_KICKED: u32 = 11;
}

/// A request to tarponmsc's Metal 4 encoding call (`crates/tarponmsc-unix`'s
/// `mtl4::Mtl4Params`, field for field): see [`Msc::mtl4`].
#[repr(C)]
pub struct Mtl4Params {
    pub op: u32,
    pub device: u64,
    pub queue: u64,
    pub mtl4: u64,
    pub event: u64,
    pub allocator: u64,
    pub residency: u64,
    /// A second `id<MTLResidencySet>` of the queue (0: none): the tiles'
    /// set, whose placement heaps the run's kernels write into.
    pub residency_b: u64,
    pub cmdbuf: u64,
    pub encoder: u64,
    /// 0 the chain is the compute encoder's commands, 1 the blit encoder's
    /// (the two kind spaces share their numbers).
    pub space: u32,
    pub cmds: *const c_void,
    pub encoded: u64,
    pub skipped: u64,
    pub value: u64,
    pub release: u64,
    /// `WAIT`: how long to wait for the event, in milliseconds.
    pub timeout_ms: u64,
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<Mtl4Params>() == 392);

impl Mtl4Params {
    /// A request for `op` with nothing else filled in.
    pub fn new(op: u32) -> Mtl4Params {
        Mtl4Params {
            op,
            device: 0,
            queue: 0,
            mtl4: 0,
            event: 0,
            allocator: 0,
            residency: 0,
            residency_b: 0,
            cmdbuf: 0,
            encoder: 0,
            space: 0,
            cmds: std::ptr::null(),
            encoded: 0,
            skipped: 0,
            value: 0,
            release: 0,
            timeout_ms: 0,
            error: [0; 256],
        }
    }
}

/// A request to tarponmsc's indirect command buffer call
/// (`crates/tarponmsc-unix`'s `icb::IcbParams`, field for field): see
/// [`Msc::icb`] and [`icb_op`].
#[repr(C)]
pub struct IcbParams {
    pub op: u32,
    /// `ENCODE`, `EXECUTE`: the records.
    pub count: u32,
    pub device: u64,
    /// `ENCODE`, `EXECUTE`: the open compute encoder.
    pub encoder: u64,
    /// Out of `NEW_KERNEL`, in to `ENCODE`: the encode kernel's pipeline.
    pub kernel: u64,
    /// Out of `NEW_BUFFER`, in to `ENCODE` and `EXECUTE`: the ICB.
    pub icb: u64,
    /// `ENCODE`: the records' buffer and byte offset.
    pub records: u64,
    pub records_offset: u64,
    /// `ENCODE`: the buffer holding the encode kernel's parameters, at the
    /// byte offset.
    pub params: u64,
    pub params_offset: u64,
    /// `ENCODE`: the buffer the kernel finds the ICB in, at the byte offset
    /// (`NEW_BUFFER` writes the ICB's resource ID at its start when it is
    /// not 0).
    pub container: u64,
    pub container_offset: u64,
    /// `ICB_PIPELINE`: the function in, the pipeline out.
    pub function: u64,
    /// `NEW_BUFFER`: the most commands.
    pub max_commands: u64,
    /// Out of `NEW_BUFFER`: the ICB's resource ID.
    pub resource_id: u64,
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<IcbParams>() == 8 + 13 * 8 + 256);

impl IcbParams {
    /// A request for `op` with nothing else filled in.
    pub fn new(op: u32) -> IcbParams {
        IcbParams {
            op,
            count: 0,
            device: 0,
            encoder: 0,
            kernel: 0,
            icb: 0,
            records: 0,
            records_offset: 0,
            params: 0,
            params_offset: 0,
            container: 0,
            container_offset: 0,
            function: 0,
            max_commands: 0,
            resource_id: 0,
            error: [0; 256],
        }
    }
}

/// The indirect command buffer call's operations ([`IcbParams::op`]).
pub mod icb_op {
    /// The encode kernel's pipeline.
    pub const NEW_KERNEL: u32 = 0;
    /// An ICB of dispatch commands.
    pub const NEW_BUFFER: u32 = 1;
    /// A pipeline of a function that an ICB's commands may run.
    pub const ICB_PIPELINE: u32 = 2;
    /// The encode kernel's dispatch on the encoder.
    pub const ENCODE: u32 = 3;
    /// The ICB's first commands on the encoder.
    pub const EXECUTE: u32 = 4;
    /// As `ICB_PIPELINE`, with the threadgroup size in `count`
    /// (`TARPON_TG_HINT`).
    pub const ICB_PIPELINE_SIZED: u32 = 5;
}

/// The bytes of a pthread name ([`ThreadCpu::name`]).
pub const THREAD_CPU_NAME_LEN: usize = 64;

/// One thread's CPU for the census ([`Msc::thread_cpu`]): its pthread name
/// (a Win32 description; empty and NUL-padded where none) and the user plus
/// system CPU time it has used, in nanoseconds.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ThreadCpu {
    pub name: [u8; THREAD_CPU_NAME_LEN],
    pub cpu_ns: u64,
}

impl Default for ThreadCpu {
    fn default() -> ThreadCpu {
        ThreadCpu {
            name: [0u8; THREAD_CPU_NAME_LEN],
            cpu_ns: 0,
        }
    }
}

/// A request to tarponmsc's thread CPU call
/// (`crates/tarponmsc-unix`'s `thread_cpu::ThreadCpuParams`, field for
/// field): fill `threads` (room for `count` entries) with the task's
/// threads' names and CPU times; see [`Msc::thread_cpu`].
#[repr(C)]
pub struct ThreadCpuParams {
    pub op: u32,
    pub reserved: u32,
    /// In: the array's capacity. Out: the threads filled.
    pub count: u64,
    pub threads: *mut ThreadCpu,
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<ThreadCpuParams>() == 8 + 16 + 256);

/// Frame times the native HUD's graph carries.
pub const HUD_GRAPH_MAX: usize = 300;
/// Bytes of the slowest frame's cause in [`HudStats`].
pub const HUD_CAUSE_LEN: usize = 56;

/// One native HUD update's figures (`crates/tarponmsc-unix`'s
/// `hud::HudStats`, field for field).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HudStats {
    pub rendered_fps: f32,
    pub shown_fps: f32,
    pub frame_ms: f32,
    pub low_fps: f32,
    pub min_ms: f32,
    pub median_ms: f32,
    pub p95_ms: f32,
    pub max_ms: f32,
    pub gpu_busy_pct: f32,
    pub gpu_busy_ms: f32,
    pub gpu_wait_ms: f32,
    pub translations_per_s: f32,
    pub pacer_period_ms: f32,
    pub slowest_ms: f32,
    pub producer_us: f32,
    pub fg_mode: u32,
    pub fg_factor: u32,
    pub pacer: u32,
    pub graph_len: u32,
    pub valid: u32,
    pub slowest_cause: [u8; HUD_CAUSE_LEN],
    pub graph: [f32; HUD_GRAPH_MAX],
}

const _: () = assert!(size_of::<HudStats>() == 15 * 4 + 5 * 4 + HUD_CAUSE_LEN + HUD_GRAPH_MAX * 4);

impl HudStats {
    pub const fn zeroed() -> HudStats {
        HudStats {
            rendered_fps: 0.0,
            shown_fps: 0.0,
            frame_ms: 0.0,
            low_fps: 0.0,
            min_ms: 0.0,
            median_ms: 0.0,
            p95_ms: 0.0,
            max_ms: 0.0,
            gpu_busy_pct: 0.0,
            gpu_busy_ms: 0.0,
            gpu_wait_ms: 0.0,
            translations_per_s: 0.0,
            pacer_period_ms: 0.0,
            slowest_ms: 0.0,
            producer_us: 0.0,
            fg_mode: 0,
            fg_factor: 0,
            pacer: 0,
            graph_len: 0,
            valid: 0,
            slowest_cause: [0; HUD_CAUSE_LEN],
            graph: [0.0; HUD_GRAPH_MAX],
        }
    }
}

/// A request to tarponmsc's native HUD call
/// (`crates/tarponmsc-unix`'s `hud::HudParams`, field for field).
#[repr(C)]
pub struct HudParams {
    pub op: u32,
    pub corner: u32,
    pub view: u64,
    pub detail: u32,
    pub scale_milli: u32,
    pub stats: *const HudStats,
    pub state: u32,
    pub main_us: u32,
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<HudParams>() == 8 + 8 + 8 + 8 + 8 + 256);

/// `HudParams::op`.
pub mod hud_op {
    pub const ATTACH: u32 = 0;
    pub const UPDATE: u32 = 1;
    pub const DETACH: u32 = 2;
    pub const QUERY: u32 = 3;
    /// The picture rows' text: `view` is the address of the bytes and `detail`
    /// their length. A tarponmsc from before this op answers with an error.
    pub const INFO: u32 = 4;
}

/// `HudParams::state` on the way back.
pub mod hud_state {
    pub const NONE: u32 = 0;
    pub const ATTACHING: u32 = 1;
    pub const UP: u32 = 2;
    pub const FAILED: u32 = 3;
}

/// The bytes of the encode kernel's parameters
/// (`crates/tarponmsc-unix`'s `icb::EncodeParams`).
pub const ICB_PARAMS_SIZE: usize = 32;

/// The bytes of the buffer the encode kernel finds the ICB in.
pub const ICB_CONTAINER_SIZE: usize = 8;

/// The Metal 4 encoding call's operations ([`Mtl4Params::op`]).
pub mod mtl4_op {
    /// A queue's `MTL4CommandQueue` and event, made on first use.
    pub const QUEUE: u32 = 0;
    /// A new `MTL4CommandAllocator`.
    pub const ALLOC: u32 = 1;
    /// The allocator's command buffers are done with.
    pub const ALLOC_RESET: u32 = 2;
    /// A command buffer over the allocator and its compute encoder.
    pub const BEGIN: u32 = 3;
    /// winemetal's commands into the open encoder.
    pub const ENCODE: u32 = 4;
    /// The encoder and the command buffer are ended.
    pub const END: u32 = 5;
    /// The command buffer on the MTL4 queue.
    pub const COMMIT: u32 = 6;
    /// The queue's event at the value the commit reaches.
    pub const SIGNAL: u32 = 7;
    /// One object let go.
    pub const RELEASE: u32 = 8;
    /// Waits (up to `timeout_ms`) for the queue's event to reach `value`.
    pub const WAIT: u32 = 9;
    /// The run's MTL4 queue waits for the tile mappings' event of Metal
    /// queue `queue` to reach `value` (before the next commit).
    pub const WAIT_TILES: u32 = 10;
    /// The tile mappings' MTL4 queue of Metal queue `queue` waits for
    /// `event` to reach `value` (before the mapping asked for next).
    pub const TILES_WAIT: u32 = 11;
    pub const WAIT_EVENT: u32 = 12;
    pub const TIMES: u32 = 13;
}

/// A placement heap of shared memory ([`Msc::tiles_heap_create`]): an
/// `MTLHeap` of type placement, shared storage, untracked, and one buffer
/// placed over all of it at offset 0, through which the CPU and the GPU
/// reach its memory. A placed buffer is a window into that buffer
/// (`gpu + offset`, `cpu + offset`), never a second Metal buffer over the
/// same pages (#221).
#[derive(Clone, Copy, Debug)]
pub struct TilesHeap {
    /// `id<MTLHeap>`: what [`TileOp::heap`] names, and what goes into
    /// residency sets.
    pub heap: Handle,
    /// `id<MTLBuffer>` over the whole heap.
    pub buffer: Handle,
    /// The heap's memory as the GPU reaches it (`buffer.gpuAddress`).
    pub gpu: u64,
    /// The heap's memory as the CPU reaches it (`buffer.contents`).
    pub cpu: *mut u8,
    /// Bytes: the size asked for, rounded up to the page.
    pub size: u64,
    /// The sparse page in bytes.
    pub page: u64,
}

/// A placement sparse buffer ([`Msc::tiles_buffer_create`]): no memory of
/// its own, its pages are mapped onto heap pages ([`Msc::tiles_map`]).
#[derive(Clone, Copy, Debug)]
pub struct TilesBuffer {
    /// `id<MTLBuffer>`, private storage, untracked.
    pub buffer: Handle,
    /// `gpuAddress`.
    pub gpu: u64,
    /// Bytes: the length asked for, rounded up to the page.
    pub len: u64,
    /// The sparse page in bytes.
    pub page: u64,
}

/// `count` pages of a sparse buffer from `buffer_page` on, mapped onto as
/// many pages of `heap` ([`TilesHeap::heap`]) from `heap_page` on.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileOp {
    pub buffer_page: u64,
    pub heap: Handle,
    pub heap_page: u64,
    pub count: u64,
}

/// `count` pages of a sparse buffer from `buffer_page` on, unmapped (they
/// read zero after it).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileUnmap {
    pub buffer_page: u64,
    pub count: u64,
}

/// A request to tarponmsc's debugging call (`crates/tarponmsc-unix`'s
/// `DebugParams`, field for field).
#[repr(C)]
struct DebugParams {
    op: u32,
    reserved: u32,
    object: u64,
    text: *const c_char,
    out: *mut u8,
    out_len: u64,
    result: u64,
}

const _: () = assert!(size_of::<DebugParams>() == 48);

/// A batch of changes to a queue's residency set for `tarponmsc`
/// (`crates/tarponmsc-unix`'s `ResidencyParams`, field for field).
#[repr(C)]
pub struct ResidencyParams {
    pub device: u64,
    pub queue: u64,
    /// The set: 0 until the first batch makes it (and adds it to the queue).
    pub set: u64,
    pub add: *const u64,
    pub adds: u64,
    pub remove: *const u64,
    pub removes: u64,
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<ResidencyParams>() == 312);

/// The block `tarponmsc` fills (`crates/tarponmsc-unix`'s `ConvertParams`).
#[repr(C)]
struct ConvertParams {
    dxil: *const u8,
    dxil_size: u64,
    entry: *const c_char,
    root_signature: *const c_void,
    stage: u32,
    reserved: u32,
    metallib: *mut u8,
    metallib_size: u64,
    reflection: *mut c_char,
    error: [u8; 256],
}

const _: () = assert!(size_of::<ConvertParams>() == 320);

/// The tarponmsc protocol this side was built for: the number of the newest
/// unix call and the parameter blocks' layouts as of it. Rule for every
/// change: calls and blocks only grow (a new call number, fields appended at
/// the end of a block); a block that must change otherwise gets a new call.
/// So an older tarponmsc lacks calls (their `Option`s are `None`) and a
/// newer one serves an older caller unchanged; this word is only logged.
pub const MSC_PROTOCOL: u32 = 4;

/// One geometry job of a ray-tracing build (`crates/tarponmsc-unix`'s
/// `rt_call::RtJob`, field for field).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtJob {
    pub vertex_va: u64,
    pub index_va: u64,
    pub vertex_stride: u32,
    pub vertex_format: u32,
    pub vertex_count: u32,
    pub index_format: u32,
    pub index_count: u32,
    pub pad: u32,
    pub transform_va: u64,
}

/// One ray-tracing request (`crates/tarponmsc-unix`'s `rt_call::RtParams`,
/// field for field); see [`Msc::rt`].
#[repr(C)]
pub struct RtParams {
    pub op: u32,
    pub flags: u32,
    pub error: [u8; 256],
    pub device: u64,
    pub segments: *const u64,
    pub segment_count: u32,
    pub arena_count: u32,
    pub arena: *const u64,
    pub jobs: *const RtJob,
    pub job_count: u32,
    pub budget_ms: u32,
    pub out_status: *mut u32,
    pub structure: u64,
    pub resource_id: u64,
    pub triangles: u64,
    pub size: u64,
    pub off: u32,
    pub pad: u32,
    pub builds: u64,
    pub left_out: u64,
    pub cmdbuf: u64,
    pub fence: u64,
    pub dest: u64,
    pub source: u64,
    pub header: u64,
    pub header_va: u64,
    pub slots: *const u64,
    pub slot_count: u32,
    pub pad2: u32,
}

/// [`RtParams`]' and [`RtJob`]'s sizes, asserted by the unix side too.
pub const RT_PARAMS_SIZE: usize = 440;
pub const RT_JOB_SIZE: usize = 48;
const _: () = assert!(size_of::<RtParams>() == RT_PARAMS_SIZE);
const _: () = assert!(size_of::<RtJob>() == RT_JOB_SIZE);

/// `RtParams::op` values.
pub mod rt_op {
    pub const INIT: u32 = 1;
    pub const BUILD: u32 = 2;
    pub const RELEASE: u32 = 3;
    pub const STATUS: u32 = 4;
    pub const ENCODE: u32 = 5;
    pub const ENCODE_TOP: u32 = 6;
    pub const ENCODE_LEAF: u32 = 7;
    pub const ENCODE_INSTANCES: u32 = 8;
    /// Encode the requests an `ENCODE` with the `DEFER` flag (16) kept for `cmdbuf`.
    pub const FLUSH: u32 = 9;
    /// Encode the leaf directories the `ENCODE_LEAF` requests with the `DEFER` flag kept.
    pub const FLUSH_LEAVES: u32 = 10;
    /// `TARPON_RT_PREENCODE=2`: the encodes of `cmdbuf` between `PRE_BEGIN` and `PRE_END` are journaled; `PRE_END`
    /// answers `pad` 1 where the piece left deferred work open and `triangles` the journal's entries;
    /// `PRE_ADOPT` (the oldest outstanding one) keeps the pre-encode, `PRE_ABORT` (the newest) undoes it.
    pub const PRE_BEGIN: u32 = 11;
    pub const PRE_END: u32 = 12;
    pub const PRE_ADOPT: u32 = 13;
    pub const PRE_ABORT: u32 = 14;
    /// Encode the exact top-level builds the `ENCODE_TOP` requests with the `TOP_DEFER` flag (32) kept for `cmdbuf`.
    pub const FLUSH_TOPS: u32 = 15;
}

impl RtParams {
    pub fn new(op: u32) -> RtParams {
        RtParams {
            op,
            flags: 0,
            error: [0; 256],
            device: 0,
            segments: std::ptr::null(),
            segment_count: 0,
            arena_count: 0,
            arena: std::ptr::null(),
            jobs: std::ptr::null(),
            job_count: 0,
            budget_ms: 0,
            out_status: std::ptr::null_mut(),
            structure: 0,
            resource_id: 0,
            triangles: 0,
            size: 0,
            off: 0,
            pad: 0,
            builds: 0,
            left_out: 0,
            cmdbuf: 0,
            fence: 0,
            dest: 0,
            source: 0,
            header: 0,
            header_va: 0,
            slots: std::ptr::null(),
            slot_count: 0,
            pad2: 0,
        }
    }
}

#[cfg(windows)]
impl Msc {
    /// Runs the ray-tracing request `p`.
    ///
    /// # Safety
    /// `p`'s arrays are live for the call and hold the counts they name; its
    /// device and buffers are live Metal objects.
    pub unsafe fn rt(&self, p: &mut RtParams) -> Result<(), String> {
        let Some(f) = self.rt else {
            return Err("this tarponmsc has no ray-tracing call".into());
        };
        // `TARPON_PROTECT_PROBE=2`: counts the ray-tracing unix call in progress.
        let _probe = protprobe::rt_call();
        // SAFETY: by the caller; the block outlives the call.
        if unsafe { f((&raw mut *p).cast()) } != 0 {
            let end = p
                .error
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.error.len());
            return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
        }
        Ok(())
    }
}

/// The folders Wine loads its builtin DLLs from, in its order: what
/// `WINEDLLDIR0`, `WINEDLLDIR1`, ... name (`get` answers for index `i`; Wine
/// writes them as NT paths, `\??\Z:\...`), up to the first gap.
pub fn wine_dll_dirs(get: impl Fn(usize) -> Option<String>) -> Vec<String> {
    (0..)
        .map_while(get)
        .map(|d| d.strip_prefix("\\??\\").unwrap_or(&d).trim_end_matches('\\').to_owned())
        .filter(|d| !d.is_empty())
        .collect()
}

/// What to pass to `LoadLibrary` for `tarponmsc.dll`, best first: the
/// builtin of each of Wine's DLL folders by path (the one that matches the
/// `tarponmsc.so` beside it), then the bare name as a last resort.
pub fn msc_load_candidates(dll_dirs: &[String]) -> Vec<String> {
    let mut v: Vec<String> = dll_dirs
        .iter()
        .map(|d| format!("{d}\\x86_64-windows\\tarponmsc.dll"))
        .collect();
    v.push("tarponmsc.dll".to_owned());
    v
}

#[cfg(test)]
mod msc_load_tests {
    use super::*;

    #[test]
    fn wine_dirs_come_from_the_numbered_variables_without_the_nt_prefix() {
        let vars = ["\\??\\Z:\\w\\lib\\wine", "\\??\\Z:\\fx\\"];
        let dirs = wine_dll_dirs(|i| vars.get(i).map(|s| s.to_string()));
        assert_eq!(dirs, ["Z:\\w\\lib\\wine", "Z:\\fx"]);
        assert!(wine_dll_dirs(|_| None).is_empty());
    }

    #[test]
    fn the_builtin_by_path_comes_before_the_bare_name() {
        let c = msc_load_candidates(&["Z:\\w\\lib\\wine".to_owned()]);
        assert_eq!(c, ["Z:\\w\\lib\\wine\\x86_64-windows\\tarponmsc.dll", "tarponmsc.dll"]);
        assert_eq!(msc_load_candidates(&[]), ["tarponmsc.dll"]);
    }
}

#[cfg(windows)]
impl Msc {
    /// `tarponmsc.dll`, or `None` where it is not installed
    /// (`tools/macos/build-tarponmsc.sh`).
    pub fn get() -> Option<&'static Msc> {
        static LOADED: std::sync::OnceLock<Option<Msc>> = std::sync::OnceLock::new();
        LOADED
            .get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
                // SAFETY: NUL-terminated names; the exports have the
                // signature the fields declare (crates/tarponmsc).
                unsafe {
                    // Wine loads a builtin by bare name only where a placeholder
                    // of it is in the prefix's system32 (and then loads that
                    // copy, whatever Wine runs now); a prefix shared by several
                    // Wines has none, or a stale one, and a plain PE beside the
                    // executable (cargo's own `tarponmsc.dll`) would be taken
                    // instead and has no unix library. So the builtin of the
                    // Wine that runs is loaded by its path first.
                    let dll_dirs = wine_dll_dirs(|i| std::env::var(format!("WINEDLLDIR{i}")).ok());
                    let mut module = std::ptr::null_mut();
                    let mut last_error = 0;
                    let mut tried = Vec::new();
                    for path in msc_load_candidates(&dll_dirs) {
                        let c = std::ffi::CString::new(path.clone()).ok()?;
                        module = LoadLibraryA(c.as_ptr().cast());
                        if module.is_null() {
                            last_error = windows_sys::Win32::Foundation::GetLastError();
                            tried.push(format!("{path} (error {last_error})"));
                        } else {
                            eprintln!("tarpon-metal: tarponmsc loaded from {path}");
                            break;
                        }
                    }
                    if module.is_null() {
                        eprintln!(
                            "tarpon-metal: no tarponmsc: LoadLibrary failed for every candidate: {} (not a Wine builtin in this Wine's lib/wine/x86_64-windows, or its unix library tarponmsc.so is missing or does not load; last error {last_error})",
                            tried.join(", ")
                        );
                        return None;
                    }
                    // Required exports: say which one is missing.
                    let required = |name: &std::ffi::CStr| {
                        let f = GetProcAddress(module, name.as_ptr().cast());
                        if f.is_none() {
                            eprintln!(
                                "tarpon-metal: no tarponmsc: this tarponmsc.dll lacks the export {name:?} (a version older than the caller's; the exports only ever grow)"
                            );
                        }
                        f
                    };
                    let convert = required(c"tarpon_msc_convert")?;
                    let release = required(c"tarpon_msc_release")?;
                    let pipeline = required(c"tarpon_msc_pipeline")?;
                    let residency = required(c"tarpon_msc_residency")?;
                    // Optional version word: logged either way. Differences are not refused: the
                    // parameter blocks only ever grow at their ends and the unix call numbers are
                    // only ever added (see `MSC_PROTOCOL`).
                    match GetProcAddress(module, c"tarpon_msc_protocol".as_ptr().cast()) {
                        Some(f) => {
                            let v = std::mem::transmute::<unsafe extern "system" fn() -> isize, unsafe extern "system" fn() -> u32>(f)();
                            if v == MSC_PROTOCOL {
                                eprintln!("tarpon-metal: tarponmsc protocol {v} (as the caller's)");
                            } else {
                                eprintln!(
                                    "tarpon-metal: WARNING tarponmsc protocol {v}, the caller expects {MSC_PROTOCOL}: calls added after the older of the two are not available"
                                );
                            }
                        }
                        None => eprintln!("tarpon-metal: tarponmsc has no protocol word (older than protocol 1): its newest calls are unavailable"),
                    }
                    let debug = GetProcAddress(module, c"tarpon_msc_debug".as_ptr().cast());
                    type F = unsafe extern "system" fn(*mut std::ffi::c_void) -> i32;
                    type G = unsafe extern "system" fn() -> isize;
                    let optional = |name: &std::ffi::CStr| {
                        GetProcAddress(module, name.as_ptr().cast())
                            .map(|f| std::mem::transmute::<G, F>(f))
                    };
                    Some(Msc {
                        convert: std::mem::transmute::<G, F>(convert),
                        release: std::mem::transmute::<G, F>(release),
                        pipeline: std::mem::transmute::<G, F>(pipeline),
                        residency: std::mem::transmute::<G, F>(residency),
                        debug: debug.map(|d| std::mem::transmute::<G, F>(d)),
                        convert_ex: optional(c"tarpon_msc_convert_ex"),
                        release_ex: optional(c"tarpon_msc_release_ex"),
                        size_and_align: optional(c"tarpon_msc_size_and_align"),
                        archive: optional(c"tarpon_msc_archive"),
                        archived_pipeline: optional(c"tarpon_msc_archived_pipeline"),
                        library_from_source: optional(c"tarpon_msc_library_from_source"),
                        tiles: optional(c"tarpon_msc_tiles"),
                        mtl4: optional(c"tarpon_msc_mtl4"),
                        icb: optional(c"tarpon_msc_icb"),
                        set_env: optional(c"tarpon_msc_set_env"),
                        thread_cpu: optional(c"tarpon_msc_thread_cpu"),
                        hud: optional(c"tarpon_msc_hud"),
                        rt: optional(c"tarpon_msc_rt"),
                        plain_texture: optional(c"tarpon_msc_plain_texture"),
                        protprobe: optional(c"tarpon_msc_protprobe"),
                    })
                }
            })
            .as_ref()
    }

    /// The render pipeline `p` describes, owned by the caller, or why
    /// Metal refused it.
    ///
    /// # Safety
    /// `p`'s device and functions are live Metal objects.
    pub unsafe fn render_pipeline(&self, p: &mut render::PipelineParams) -> Result<Handle, String> {
        // SAFETY: by the caller; the block outlives the call.
        if unsafe { (self.pipeline)((&raw mut *p).cast()) } != 0 {
            let end = p
                .error
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.error.len());
            return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
        }
        Ok(p.pso)
    }

    fn debug_call(
        &self,
        op: u32,
        object: Handle,
        text: *const c_char,
        out: &mut [u8],
    ) -> Option<u64> {
        let debug = self.debug?;
        let mut p = DebugParams {
            op,
            reserved: 0,
            object,
            text,
            out: out.as_mut_ptr(),
            out_len: out.len() as u64,
            result: 0,
        };
        // SAFETY: tarponmsc's call with a block that outlives it; the
        // caller's object is live.
        (unsafe { debug((&raw mut p).cast()) } == 0).then_some(p.result)
    }

    /// A command buffer of `queue` that records each encoder's execution
    /// status, autoreleased into this thread's pool (as winemetal's
    /// `MTLCommandQueue_commandBuffer`), or `None` where tarponmsc cannot.
    pub fn command_buffer(&self, queue: Handle) -> Option<Handle> {
        self.debug_call(0, queue, std::ptr::null(), &mut [])
            .filter(|&c| c != 0)
    }

    /// Labels a command buffer or an encoder.
    pub fn label(&self, object: Handle, text: &str) {
        if let Ok(t) = std::ffi::CString::new(text) {
            self.debug_call(1, object, t.as_ptr(), &mut []);
        }
    }

    /// Opens a debug group on an encoder (closed by [`Msc::pop_group`]).
    pub fn push_group(&self, encoder: Handle, text: &str) {
        if let Ok(t) = std::ffi::CString::new(text) {
            self.debug_call(2, encoder, t.as_ptr(), &mut []);
        }
    }

    /// Closes the encoder's innermost debug group.
    pub fn pop_group(&self, encoder: Handle) {
        self.debug_call(3, encoder, std::ptr::null(), &mut []);
    }

    /// Why the command buffer `cmdbuf` failed, with each encoder's label,
    /// state (completed, affected, pending, FAULTED) and the debug groups
    /// open where it stopped, where it records them ([`Msc::command_buffer`]).
    pub fn report(&self, cmdbuf: Handle) -> Option<String> {
        let mut out = vec![0u8; 4096];
        self.debug_call(4, cmdbuf, std::ptr::null(), &mut out)?;
        let end = out.iter().position(|&b| b == 0).unwrap_or(out.len());
        Some(String::from_utf8_lossy(&out[..end]).into_owned())
    }

    /// Adds `add` to and removes `remove` from the residency set of `queue`
    /// in `set` (made, and added to the queue, while `*set` is 0), then
    /// commits it.
    ///
    /// # Safety
    /// The device, queue, set and allocations are live Metal objects.
    pub unsafe fn residency(
        &self,
        device: Handle,
        queue: Handle,
        set: &mut Handle,
        add: &[Handle],
        remove: &[Handle],
    ) -> Result<(), String> {
        let mut p = ResidencyParams {
            device,
            queue,
            set: *set,
            add: add.as_ptr(),
            adds: add.len() as u64,
            remove: remove.as_ptr(),
            removes: remove.len() as u64,
            error: [0; 256],
        };
        // SAFETY: by the caller; the block and arrays outlive the call.
        let failed = unsafe { (self.residency)((&raw mut p).cast()) } != 0;
        *set = p.set;
        if failed {
            let end = p
                .error
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.error.len());
            return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
        }
        Ok(())
    }

    /// `dxil` (entry point `entry`) as a Metal library, laid out as the root
    /// signature `root_signature` says (a `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`,
    /// or null for the converter's own layout).
    ///
    /// # Safety
    /// A non-null `root_signature` and what it points to are valid for the call.
    pub unsafe fn convert(
        &self,
        dxil: &[u8],
        entry: &std::ffi::CStr,
        root_signature: *const c_void,
    ) -> Result<Converted, String> {
        let mut p = ConvertParams {
            dxil: dxil.as_ptr(),
            dxil_size: dxil.len() as u64,
            entry: entry.as_ptr(),
            root_signature,
            stage: 0,
            reserved: 0,
            metallib: std::ptr::null_mut(),
            metallib_size: 0,
            reflection: std::ptr::null_mut(),
            error: [0; 256],
        };
        // SAFETY: the block and its inputs outlive the call; outputs are
        // copied before they are released.
        unsafe {
            if (self.convert)((&raw mut p).cast()) != 0 {
                let end = p
                    .error
                    .iter()
                    .position(|&b| b == 0)
                    .unwrap_or(p.error.len());
                return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
            }
            let out = Converted {
                stage: p.stage,
                metallib: std::slice::from_raw_parts(p.metallib, p.metallib_size as usize).to_vec(),
                reflection: std::ffi::CStr::from_ptr(p.reflection)
                    .to_string_lossy()
                    .into_owned(),
                stage_in: Vec::new(),
            };
            (self.release)((&raw mut p).cast());
            Ok(out)
        }
    }

    /// Whether this tarponmsc converts stages for what their pipelines
    /// need ([`Msc::convert_ex`]: geometry shaders, dual-source blending).
    pub fn converts_ex(&self) -> bool {
        self.convert_ex.is_some() && self.release_ex.is_some()
    }

    /// As [`Msc::convert`], for what the stage's pipeline needs: with a
    /// geometry shader, which runs as Metal's object and mesh stages, a
    /// vertex shader comes with its stage-in function
    /// ([`Converted::stage_in`]).
    ///
    /// # Safety
    /// As [`Msc::convert`]; `layout`'s names are NUL-terminated strings
    /// valid for the call.
    pub unsafe fn convert_ex(
        &self,
        dxil: &[u8],
        entry: &std::ffi::CStr,
        root_signature: *const c_void,
        purpose: Purpose,
    ) -> Result<Converted, String> {
        let (Some(convert), Some(release)) = (self.convert_ex, self.release_ex) else {
            return Err("this tarponmsc converts stages of its own only".into());
        };
        let (kind, topology, layout) = match purpose {
            Purpose::Vertex { topology, layout } => (1, topology, layout),
            Purpose::Geometry { topology } => (2, topology, &[][..]),
            Purpose::DualSourcePixel => (3, 0, &[][..]),
        };
        let mut p = ConvertExParams {
            base: ConvertParams {
                dxil: dxil.as_ptr(),
                dxil_size: dxil.len() as u64,
                entry: entry.as_ptr(),
                root_signature,
                stage: 0,
                reserved: 0,
                metallib: std::ptr::null_mut(),
                metallib_size: 0,
                reflection: std::ptr::null_mut(),
                error: [0; 256],
            },
            purpose: kind,
            topology,
            layout: layout.as_ptr(),
            layout_count: layout.len() as u64,
            stage_in: std::ptr::null_mut(),
            stage_in_size: 0,
        };
        // SAFETY: the block and its inputs outlive the call; outputs are
        // copied before they are released.
        unsafe {
            if convert((&raw mut p).cast()) != 0 {
                let e = &p.base.error;
                let end = e.iter().position(|&b| b == 0).unwrap_or(e.len());
                return Err(String::from_utf8_lossy(&e[..end]).into_owned());
            }
            let b = &p.base;
            let out = Converted {
                stage: b.stage,
                metallib: std::slice::from_raw_parts(b.metallib, b.metallib_size as usize).to_vec(),
                reflection: std::ffi::CStr::from_ptr(b.reflection)
                    .to_string_lossy()
                    .into_owned(),
                stage_in: if p.stage_in.is_null() {
                    Vec::new()
                } else {
                    std::slice::from_raw_parts(p.stage_in, p.stage_in_size as usize).to_vec()
                },
            };
            release((&raw mut p).cast());
            Ok(out)
        }
    }

    /// Whether this tarponmsc keeps pipelines in an archive
    /// ([`Msc::archive_open`]).
    pub fn archives(&self) -> bool {
        self.archive.is_some() && self.archived_pipeline.is_some()
    }

    fn archive_call(&self, p: &mut ArchiveParams) -> Result<ArchiveState, String> {
        let f = self
            .archive
            .ok_or("this tarponmsc keeps no pipeline archive")?;
        // SAFETY: tarponmsc's call with a block that outlives it; its
        // device and folder are the caller's, live for the call.
        if unsafe { f((&raw mut *p).cast()) } != 0 {
            return Err(text_of(&p.error));
        }
        Ok(p.state())
    }

    /// Opens the pipeline archive in the folder `dir` (a unix path) for
    /// `device`, once a process (again, it says what was opened): shards
    /// within `budget_mb` megabytes are looked up in from now on, and
    /// pipelines Metal compiles are added to this run's.
    ///
    /// # Safety
    /// `device` is a live Metal device.
    pub unsafe fn archive_open(
        &self,
        device: Handle,
        dir: &std::ffi::CStr,
        budget_mb: u64,
    ) -> Result<ArchiveState, String> {
        let mut p = ArchiveParams {
            op: 0,
            device,
            dir: dir.as_ptr(),
            budget_mb,
            ..Default::default()
        };
        self.archive_call(&mut p)
    }

    /// Writes the pipelines added since the last write as a new shard,
    /// once `quiet_ms` passed since the last was added or `max_age_ms`
    /// since the first (both 0: now); what it wrote is in the state.
    pub fn archive_write(&self, quiet_ms: u64, max_age_ms: u64) -> Result<ArchiveState, String> {
        let mut p = ArchiveParams {
            op: 1,
            quiet_ms,
            max_age_ms,
            ..Default::default()
        };
        self.archive_call(&mut p)
    }

    /// The archive's counts.
    pub fn archive_state(&self) -> Result<ArchiveState, String> {
        let mut p = ArchiveParams {
            op: 2,
            ..Default::default()
        };
        self.archive_call(&mut p)
    }

    /// Mirrors one env entry into the C environ the unix library reads: an
    /// env a parent set programmatically is in the process's PEB and not in
    /// its C environ, and the unix library reads the C environ (the
    /// archive's folder and the conversion key on the env). `Err` when this
    /// tarponmsc has no such call: an older one mirrors nothing.
    pub fn set_env(&self, name: &str, value: &str) -> Result<(), String> {
        let f = self
            .set_env
            .ok_or("this tarponmsc mirrors no env into the unix library")?;
        let c_name =
            std::ffi::CString::new(name).map_err(|_| format!("the env name {name:?} has a NUL"))?;
        let c_value = std::ffi::CString::new(value)
            .map_err(|_| format!("the env value of {name:?} has a NUL"))?;
        let mut p = SetEnvParams {
            name: c_name.as_ptr(),
            value: c_value.as_ptr(),
        };
        // SAFETY: tarponmsc's call with a block that outlives it; the
        // strings are the caller's, live for the call.
        if unsafe { f((&raw mut p).cast()) } != 0 {
            return Err(format!("the unix library refused the env entry {name:?}"));
        }
        Ok(())
    }

    /// A compute pipeline of `function`, looked up in the archive and else
    /// compiled (and added to it), described as winemetal's
    /// `MTLDevice_newComputePipelineState` describes one; whether it was
    /// found. With a `hint` ([`tghint`]) the descriptor carries the
    /// threadgroup size (kind 2: a tarponmsc without it refuses, which
    /// the caller sees as an error).
    ///
    /// # Safety
    /// `device` and `function` are live Metal objects.
    pub unsafe fn archived_compute(
        &self,
        device: Handle,
        function: Handle,
        hint: Option<tghint::Hint>,
    ) -> Result<(Handle, bool), String> {
        let f = self
            .archived_pipeline
            .ok_or("this tarponmsc keeps no pipeline archive")?;
        let mut p = ArchivedParams {
            kind: if hint.is_some() { 2 } else { 0 },
            hit: 0,
            device,
            function,
            render: std::ptr::null_mut(),
            pso: 0,
            error: [0; 256],
            max_threads: hint.map_or(0, |h| h.max_threads),
            reserved: 0,
        };
        // SAFETY: by the caller; the block outlives the call.
        if unsafe { f((&raw mut p).cast()) } != 0 || p.pso == 0 {
            return Err(text_of(&p.error));
        }
        Ok((p.pso, p.hit != 0))
    }

    /// A compute pipeline of `function` of `library` carrying the threadgroup
    /// size `hint` ([`tghint`]): made by tarponmsc (with the archive when
    /// it is on) so the descriptor has `maxTotalThreadsPerThreadgroup`; with
    /// a tarponmsc that cannot, through winemetal with only the
    /// multiple-of-width flag (said once).
    ///
    /// # Safety
    /// `device` and `library` are live Metal objects.
    pub unsafe fn compute_hinted(
        &self,
        wm: &Winemetal,
        device: Handle,
        library: Handle,
        function: &std::ffi::CStr,
        hint: tghint::Hint,
    ) -> Result<Handle, String> {
        // SAFETY: winemetal calls on the caller's live objects.
        let f = unsafe { (wm.MTLLibrary_newFunction)(library, function.as_ptr()) };
        if f == 0 {
            return Err("no such function in the library".into());
        }
        // SAFETY: the live device and the function made above.
        let made = unsafe { self.archived_compute(device, f, Some(hint)) };
        // SAFETY: the function made above, released once.
        unsafe { (wm.NSObject_release)(f) };
        match made {
            Ok((pso, _)) => Ok(pso),
            Err(why) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    eprintln!(
                        "tarpon: tg-hint: this tarponmsc cannot set the largest size ({why}); only the multiple-of-width flag is set"
                    );
                });
                wm.compute_pipeline_flagged(device, library, function, hint.multiple_of_width)
                    .map_err(str::to_owned)
            }
        }
    }

    /// As [`Msc::render_pipeline`], looked up in the archive first and
    /// added to it if Metal compiled it; whether it was found.
    ///
    /// # Safety
    /// As [`Msc::render_pipeline`].
    pub unsafe fn archived_render(
        &self,
        r: &mut render::PipelineParams,
    ) -> Result<(Handle, bool), String> {
        let f = self
            .archived_pipeline
            .ok_or("this tarponmsc keeps no pipeline archive")?;
        let mut p = ArchivedParams {
            kind: 1,
            hit: 0,
            device: r.device,
            function: 0,
            render: &raw mut *r,
            pso: 0,
            error: [0; 256],
            max_threads: 0,
            reserved: 0,
        };
        // SAFETY: by the caller; the blocks outlive the call.
        if unsafe { f((&raw mut p).cast()) } != 0 {
            return Err(text_of(&r.error));
        }
        Ok((r.pso, p.hit != 0))
    }

    /// The size and alignment Metal gives the resource `p` describes in a
    /// heap, or `None` (an older tarponmsc, or Metal's refusal).
    ///
    /// # Safety
    /// `p.device` is a live Metal device.
    pub unsafe fn size_and_align(&self, p: &mut SizeParams) -> Option<(u64, u64)> {
        let f = self.size_and_align?;
        // SAFETY: by the caller; the block outlives the call.
        (unsafe { f((&raw mut *p).cast()) } == 0).then_some((p.size, p.align))
    }

    /// The Metal library of `source`, compiled by Metal on the Mac side
    /// (`newLibraryWithSource:`, which needs no Xcode) and owned by the
    /// caller; or why not.
    pub fn library_from_source(
        &self,
        device: Handle,
        source: &std::ffi::CStr,
    ) -> Result<Handle, String> {
        let f = self
            .library_from_source
            .ok_or("this tarponmsc cannot compile Metal source (tools/macos/build-tarponmsc.sh)")?;
        let mut p = SourceParams {
            device,
            source: source.as_ptr(),
            library: 0,
            error: [0; 256],
        };
        // SAFETY: tarponmsc's call with a block that outlives it; the
        // device is the caller's live one.
        if unsafe { f((&raw mut p).cast()) } != 0 || p.library == 0 {
            let end = p
                .error
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.error.len());
            return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
        }
        Ok(p.library)
    }

    /// Whether this tarponmsc has the tiles call ([`Msc::tiles_heap_create`]
    /// and the calls after it).
    pub fn has_tiles(&self) -> bool {
        self.tiles.is_some()
    }

    /// Runs the tiles request `p`.
    ///
    /// # Safety
    /// `p`'s Metal objects are live and of the kinds its op takes, and its
    /// arrays hold as many as their counts say.
    pub unsafe fn tiles(&self, p: &mut TilesParams) -> Result<(), String> {
        let Some(f) = self.tiles else {
            return Err("this tarponmsc has no tiles call".into());
        };
        // SAFETY: by the caller; the block outlives the call.
        if unsafe { f((&raw mut *p).cast()) } != 0 {
            let end = p
                .error
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.error.len());
            return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
        }
        Ok(())
    }

    /// Whether this tarponmsc makes textures without GPU-optimized
    /// contents ([`Msc::plain_texture`]).
    pub fn has_plain_texture(&self) -> bool {
        self.plain_texture.is_some()
    }

    /// The texture `info` describes (format, size, `bits`, `options`, as for
    /// winemetal's `MTLDevice_newTexture`), made by Metal with
    /// `allowGPUOptimizedContents = NO`: owned by the caller, its resource
    /// id in `info.gpu_resource_id`. Or why not (an older tarponmsc, or
    /// Metal's refusal).
    ///
    /// # Safety
    /// `device` is a live Metal device.
    pub unsafe fn plain_texture(
        &self,
        device: Handle,
        info: &mut TextureInfo,
    ) -> Result<Handle, String> {
        let f = self
            .plain_texture
            .ok_or("this tarponmsc makes no plain textures (tools/macos/build-tarponmsc.sh)")?;
        let mut p = PlainTextureParams::of(device, info);
        // SAFETY: by the caller; the block outlives the call.
        if unsafe { f((&raw mut p).cast()) } != 0 || p.texture == 0 {
            return Err(text_of(&p.error));
        }
        info.gpu_resource_id = p.gpu_resource_id;
        Ok(p.texture)
    }

    /// Whether this tarponmsc has the Metal 4 encoding call
    /// ([`Msc::mtl4`], D6).
    pub fn has_mtl4(&self) -> bool {
        self.mtl4.is_some()
    }

    /// Whether this tarponmsc has the indirect command buffer call
    /// ([`Msc::icb`], D8).
    pub fn has_icb(&self) -> bool {
        self.icb.is_some()
    }

    /// Whether this tarponmsc has the per-thread CPU call
    /// ([`Msc::thread_cpu`]).
    pub fn has_thread_cpu(&self) -> bool {
        self.thread_cpu.is_some()
    }

    /// Runs the thread CPU request `p`: fills `p`'s thread array with the
    /// task's threads' names and CPU times. This Wine's `GetThreadTimes`
    /// gives zeroes for every real thread handle, and this is where the
    /// census's CPU times come from.
    ///
    /// # Safety
    /// `p.threads` points at room for `p.count` entries, live for the call.
    pub unsafe fn thread_cpu(&self, p: &mut ThreadCpuParams) -> Result<(), String> {
        let Some(f) = self.thread_cpu else {
            return Err("this tarponmsc has no thread CPU call".into());
        };
        // SAFETY: by the caller; the block outlives the call.
        if unsafe { f((&raw mut *p).cast()) } != 0 {
            let end = p
                .error
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.error.len());
            return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
        }
        Ok(())
    }

    /// Whether this tarponmsc has the protect probe's call
    /// ([`Msc::protprobe`]).
    pub fn has_protprobe(&self) -> bool {
        self.protprobe.is_some()
    }

    /// Runs the protect probe request `p` (`TARPON_PROTECT_PROBE=2`): see
    /// [`protprobe`].
    ///
    /// # Safety
    /// `p` is live for the call.
    pub unsafe fn protprobe(&self, p: &mut protprobe::ProbeParams) -> Result<(), String> {
        let Some(f) = self.protprobe else {
            return Err("this tarponmsc has no protect probe call".into());
        };
        // SAFETY: by the caller; the block outlives the call.
        if unsafe { f((&raw mut *p).cast()) } != 0 {
            let end = p
                .error
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.error.len());
            return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
        }
        Ok(())
    }

    /// Whether this tarponmsc has the native HUD call ([`Msc::hud`]).
    pub fn has_hud(&self) -> bool {
        self.hud.is_some()
    }

    /// Runs the native HUD request `p`: attaches the panel over a Metal
    /// view's window, updates its figures or takes it down. On success `p`
    /// carries the panel's state and the main thread's cost.
    ///
    /// # Safety
    /// `p.stats` is null or points at a live [`HudStats`].
    pub unsafe fn hud(&self, p: &mut HudParams) -> Result<(), String> {
        let Some(f) = self.hud else {
            return Err("this tarponmsc has no HUD call".into());
        };
        // SAFETY: by the caller; the block outlives the call.
        if unsafe { f((&raw mut *p).cast()) } != 0 {
            let end = p
                .error
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.error.len());
            return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
        }
        Ok(())
    }

    /// Runs the indirect command buffer request `p`.
    ///
    /// # Safety
    /// `p`'s Metal objects are live and of the kinds its op takes.
    pub unsafe fn icb(&self, p: &mut IcbParams) -> Result<(), String> {
        let Some(f) = self.icb else {
            return Err("this tarponmsc has no indirect command buffer call".into());
        };
        // SAFETY: by the caller; the block outlives the call.
        if unsafe { f((&raw mut *p).cast()) } != 0 {
            let end = p
                .error
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.error.len());
            return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
        }
        Ok(())
    }

    /// Runs the Metal 4 encoding request `p`.
    ///
    /// # Safety
    /// `p`'s Metal objects are live and of the kinds its op takes, and its
    /// `cmds` chain (when its op reads one) holds as many commands as the
    /// encoder takes.
    pub unsafe fn mtl4(&self, p: &mut Mtl4Params) -> Result<(), String> {
        let Some(f) = self.mtl4 else {
            return Err("this tarponmsc has no Metal 4 call".into());
        };
        // SAFETY: by the caller; the block outlives the call.
        if unsafe { f((&raw mut *p).cast()) } != 0 {
            let end = p
                .error
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(p.error.len());
            return Err(String::from_utf8_lossy(&p.error[..end]).into_owned());
        }
        Ok(())
    }

    /// A placement heap of `size` bytes (rounded up to `page`, 16, 64 or
    /// 256 KiB) on `device`, and the buffer over it ([`TilesHeap`]).
    ///
    /// # Safety
    /// `device` is a live Metal device.
    pub unsafe fn tiles_heap_create(
        &self,
        device: Handle,
        size: u64,
        page: u64,
    ) -> Result<TilesHeap, String> {
        let mut p = TilesParams::new(tiles_op::HEAP_CREATE);
        p.device = device;
        p.size = size;
        p.page = u32::try_from(page).map_err(|_| format!("a sparse page of {page} bytes"))?;
        // SAFETY: by the caller.
        unsafe { self.tiles(&mut p) }?;
        va_ledger::created("heap-buffer", p.buffer, p.gpu, p.size);
        Ok(TilesHeap {
            heap: p.heap,
            buffer: p.buffer,
            gpu: p.gpu,
            cpu: p.cpu as *mut u8,
            size: p.size,
            page,
        })
    }

    /// The CPU address of the heap's memory.
    pub fn tiles_heap_cpu(&self, heap: &TilesHeap) -> *mut u8 {
        heap.cpu
    }

    /// Releases the heap and the buffer over it (a mapping in flight keeps
    /// the heap until it is done).
    ///
    /// # Safety
    /// `heap` came from [`Msc::tiles_heap_create`] and is released once.
    pub unsafe fn tiles_heap_release(&self, heap: &TilesHeap) {
        let mut p = TilesParams::new(tiles_op::HEAP_RELEASE);
        p.heap = heap.heap;
        p.buffer = heap.buffer;
        let last = va_ledger::released(heap.buffer);
        if let (Some(f), true) = (self.tiles, quarantine::on()) {
            // `TARPON_FAULT_FIX=1`: the heap and its buffer go later.
            let bytes = last.unwrap_or(heap.size);
            quarantine::hold(
                quarantine::Deferred::Tiles(f, tiles_op::HEAP_RELEASE, heap.heap, heap.buffer),
                bytes,
            );
            return;
        }
        // SAFETY: by the caller.
        let _ = unsafe { self.tiles(&mut p) };
    }

    /// A placement sparse buffer of `len` bytes (rounded up to `page`) on
    /// `device`, with nothing mapped (it reads zero).
    ///
    /// # Safety
    /// `device` is a live Metal device.
    pub unsafe fn tiles_buffer_create(
        &self,
        device: Handle,
        len: u64,
        page: u64,
    ) -> Result<TilesBuffer, String> {
        let mut p = TilesParams::new(tiles_op::BUFFER_CREATE);
        p.device = device;
        p.size = len;
        p.page = u32::try_from(page).map_err(|_| format!("a sparse page of {page} bytes"))?;
        // SAFETY: by the caller.
        unsafe { self.tiles(&mut p) }?;
        va_ledger::created("sparse", p.buffer, p.gpu, p.size);
        Ok(TilesBuffer {
            buffer: p.buffer,
            gpu: p.gpu,
            len: p.size,
            page,
        })
    }

    /// The GPU address of the sparse buffer.
    pub fn tiles_buffer_gpu(&self, buffer: &TilesBuffer) -> u64 {
        buffer.gpu
    }

    /// Releases the sparse buffer (a mapping in flight keeps it until it is
    /// done).
    ///
    /// # Safety
    /// `buffer` came from [`Msc::tiles_buffer_create`] and is released once.
    pub unsafe fn tiles_buffer_release(&self, buffer: &TilesBuffer) {
        let mut p = TilesParams::new(tiles_op::BUFFER_RELEASE);
        p.buffer = buffer.buffer;
        let last = va_ledger::released(buffer.buffer);
        if let (Some(f), true) = (self.tiles, quarantine::on()) {
            // `TARPON_FAULT_FIX=1`: our hold on the sparse buffer goes
            // later.
            quarantine::hold(
                quarantine::Deferred::Tiles(f, tiles_op::BUFFER_RELEASE, 0, buffer.buffer),
                last.unwrap_or(0),
            );
            return;
        }
        // SAFETY: by the caller.
        let _ = unsafe { self.tiles(&mut p) };
    }

    fn ledger_map(buffer: Handle, ops: &[TileOp], unmap: &[TileUnmap]) {
        if !va_ledger::mapping_wanted() {
            return;
        }
        let o: Vec<(u64, u64, u64)> = ops
            .iter()
            .map(|o| (o.buffer_page, o.heap, o.count))
            .collect();
        let u: Vec<(u64, u64)> = unmap.iter().map(|u| (u.buffer_page, u.count)).collect();
        va_ledger::mapping(buffer, &o, &u);
    }

    fn map_params(
        op: u32,
        queue: Handle,
        buffer: Handle,
        ops: &[TileOp],
        unmap: &[TileUnmap],
    ) -> TilesParams {
        let mut p = TilesParams::new(op);
        p.queue = queue;
        p.buffer = buffer;
        p.ops = ops.as_ptr();
        p.op_count = ops.len() as u64;
        p.unmaps = unmap.as_ptr();
        p.unmap_count = unmap.len() as u64;
        p
    }

    /// Maps pages of the sparse `buffer` ([`TilesBuffer::buffer`]): `unmap`
    /// first (those pages read zero after it), then `ops` in order, on the
    /// MTL4 queue that goes with our `queue`, ordered against it by a
    /// command buffer this call commits on `queue`: everything committed to
    /// `queue` before the call completes before the mapping changes, and
    /// everything committed after it sees the new mapping. Nothing waits on
    /// the CPU; the mapping keeps the buffer and the heaps it names until
    /// it is done. The value it signals on `queue`'s event comes back
    /// ([`Msc::tiles_wait`]).
    ///
    /// # Safety
    /// `queue` is a live command queue of ours and `buffer`, the heaps in
    /// `ops` live objects of [`Msc::tiles_buffer_create`] and
    /// [`Msc::tiles_heap_create`].
    pub unsafe fn tiles_map(
        &self,
        queue: Handle,
        buffer: Handle,
        ops: &[TileOp],
        unmap: &[TileUnmap],
    ) -> Result<u64, String> {
        Self::ledger_map(buffer, ops, unmap);
        let mut p = Self::map_params(tiles_op::MAP, queue, buffer, ops, unmap);
        // SAFETY: by the caller; the arrays outlive the call.
        unsafe { self.tiles(&mut p) }?;
        Ok(p.value)
    }

    /// As [`Msc::tiles_map`], ordered by the caller instead: nothing is
    /// committed on `queue`; the MTL4 queue waits until `queue`'s event
    /// reaches `after` (0: no wait), maps, and signals `signal` (above
    /// `after`). The caller's command buffers signal `after`
    /// ([`Msc::tiles_cmdbuf_signal`]) where every earlier piece of work
    /// that reaches the remapped pages has COMPLETED (command buffers of a
    /// queue may overlap: a signal merely encoded after a read is not
    /// enough), and wait for `signal` ([`Msc::tiles_cmdbuf_wait`]) before
    /// the work after the mapping. Values grow strictly in GPU order.
    ///
    /// # Safety
    /// As [`Msc::tiles_map`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn tiles_map_ordered(
        &self,
        queue: Handle,
        buffer: Handle,
        ops: &[TileOp],
        unmap: &[TileUnmap],
        after: u64,
        signal: u64,
    ) -> Result<(), String> {
        Self::ledger_map(buffer, ops, unmap);
        let mut p = Self::map_params(tiles_op::MAP_ORDERED, queue, buffer, ops, unmap);
        p.after = after;
        p.value = signal;
        // SAFETY: by the caller; the arrays outlive the call.
        unsafe { self.tiles(&mut p) }
    }

    /// Encodes a signal of `value` on the tiles event of `cmdbuf`'s queue
    /// into our command buffer `cmdbuf` (no encoder open).
    ///
    /// # Safety
    /// `cmdbuf` is a live, uncommitted command buffer of ours with no
    /// encoder open.
    pub unsafe fn tiles_cmdbuf_signal(&self, cmdbuf: Handle, value: u64) -> Result<(), String> {
        let mut p = TilesParams::new(tiles_op::CMDBUF_SIGNAL);
        p.cmdbuf = cmdbuf;
        p.value = value;
        // SAFETY: by the caller.
        unsafe { self.tiles(&mut p) }
    }

    /// Encodes a wait for `value` on the tiles event of `cmdbuf`'s queue
    /// into our command buffer `cmdbuf` (no encoder open).
    ///
    /// # Safety
    /// As [`Msc::tiles_cmdbuf_signal`].
    pub unsafe fn tiles_cmdbuf_wait(&self, cmdbuf: Handle, value: u64) -> Result<(), String> {
        let mut p = TilesParams::new(tiles_op::CMDBUF_WAIT);
        p.cmdbuf = cmdbuf;
        p.value = value;
        // SAFETY: by the caller.
        unsafe { self.tiles(&mut p) }
    }

    /// Waits on the CPU, up to `timeout_ms`, for `queue`'s tiles event to
    /// reach `value`: whether it did.
    ///
    /// # Safety
    /// `queue` is a live command queue of ours.
    pub unsafe fn tiles_wait(&self, queue: Handle, value: u64, timeout_ms: u64) -> bool {
        let mut p = TilesParams::new(tiles_op::WAIT);
        p.queue = queue;
        p.value = value;
        p.timeout_ms = timeout_ms;
        // SAFETY: by the caller.
        unsafe { self.tiles(&mut p) }.is_ok()
    }

    /// As [`Msc::tiles_wait`], and while the event is late (below `value`
    /// after `patience_ms`) tarponmsc tries the `kicks` it names (bits:
    /// 1 an empty command buffer on `queue`, 2 an empty MTL4 command buffer
    /// on the MTL4 queue, 4 a page mapped on a second MTL4 queue, 8 the
    /// late mapping made again there) and tells on stderr what each did.
    /// `Err` says why: the event stayed below, or this tarponmsc has no
    /// such call ("an unknown tiles op").
    ///
    /// # Safety
    /// `queue` is a live command queue of ours.
    pub unsafe fn tiles_wait_kicked(
        &self,
        queue: Handle,
        value: u64,
        timeout_ms: u64,
        patience_ms: u64,
        kicks: u64,
    ) -> Result<(), String> {
        let mut p = TilesParams::new(tiles_op::WAIT_KICKED);
        p.queue = queue;
        p.value = value;
        p.timeout_ms = timeout_ms;
        p.after = patience_ms;
        p.size = kicks;
        // SAFETY: by the caller.
        unsafe { self.tiles(&mut p) }
    }

    /// `queue`'s tiles event (`id<MTLSharedEvent>`) and its signalled value.
    ///
    /// # Safety
    /// `queue` is a live command queue of ours.
    pub unsafe fn tiles_event(&self, queue: Handle) -> Result<(Handle, u64), String> {
        let mut p = TilesParams::new(tiles_op::EVENT);
        p.queue = queue;
        // SAFETY: by the caller.
        unsafe { self.tiles(&mut p) }?;
        Ok((p.event, p.value))
    }

    /// Lets go of what goes with `queue` here (its MTL4 queue and event,
    /// what mappings in flight keep), after waiting up to 5 s for its last
    /// mapping. Before `queue` itself goes.
    ///
    /// # Safety
    /// `queue` maps no more.
    pub unsafe fn tiles_queue_release(&self, queue: Handle) {
        let mut p = TilesParams::new(tiles_op::QUEUE_RELEASE);
        p.queue = queue;
        // SAFETY: by the caller.
        let _ = unsafe { self.tiles(&mut p) };
    }
}

#[cfg(test)]
mod plain_texture_tests {
    use super::*;

    #[test]
    fn plain_texture_params_unpack_the_texture_info_bits() {
        let info = TextureInfo {
            pixel_format: 260,
            width: 2560,
            height: 1440,
            depth: 1,
            array_length: 6,
            bits: TextureInfo::bits(
                texture_type::D2_ARRAY,
                3,
                1,
                texture_usage::SHADER_READ
                    | texture_usage::RENDER_TARGET
                    | texture_usage::PIXEL_FORMAT_VIEW,
            ),
            options: STORAGE_PRIVATE | HAZARD_UNTRACKED,
            ..Default::default()
        };
        let p = PlainTextureParams::of(0x1234, &info);
        assert_eq!(p.device, 0x1234);
        assert_eq!(p.texture_type, texture_type::D2_ARRAY);
        assert_eq!(
            (p.pixel_format, p.width, p.height, p.depth, p.array_length),
            (260, 2560, 1440, 1, 6)
        );
        assert_eq!((p.mips, p.samples), (3, 1));
        assert_eq!(p.usage, 1 | 4 | 16);
        assert_eq!(p.options, STORAGE_PRIVATE | HAZARD_UNTRACKED);
        assert_eq!((p.plain, p.texture, p.gpu_resource_id), (1, 0, 0));
    }
}

/// The Metal format and bytes a 16-bit depth texture (`D16_UNORM`, the
/// typeless and unorm views of it) is made in: `MTLPixelFormatDepth16Unorm`
/// (250, 2 bytes), or with `promote` (`TARPON_DEPTH16_AS_32=1`)
/// `MTLPixelFormatDepth32Float` (252, 4 bytes). The title's shadow-map pool
/// is made of 16-bit depth textures at load; every page fault of the load
/// hang that was caught with an address lies in it, and larpcity/larp found
/// the same on Intel Arc (D16 shadow-map arrays fault, promoted to D32
/// there; PR 3990). A 16-bit unorm depth is exact in 32-bit float.
pub const fn depth16_format(promote: bool) -> (u32, u32) {
    if promote { (252, 4) } else { (250, 2) }
}

#[cfg(test)]
mod depth16_tests {
    use super::depth16_format;

    #[test]
    fn depth16_is_promoted_to_32_bit_float_only_when_asked() {
        assert_eq!(depth16_format(false), (250, 2));
        assert_eq!(depth16_format(true), (252, 4));
    }
}
