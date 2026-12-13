//! Metal 4 command encoding for the title's compute and copy work (D6,
//! `MANGROVE_METAL4=1` in `mangrove-d3d12`): one `MTL4ComputeCommandEncoder`
//! for a run of dispatches and copies between two render passes, with the
//! title's barriers as encoder barriers by stage, instead of winemetal's
//! compute and blit encoders of Metal 3.
//!
//! - A queue of ours gets one `MTL4CommandQueue` (`newMTL4CommandQueue`, as
//!   [`super::tiles`] does) and one `MTLSharedEvent`, made on first use and
//!   kept per queue; the event orders the queue against the command queues
//!   of Metal 3 (a run's work signals it, a later command buffer waits for
//!   it, as [`super::tiles`]'s mapping event does).
//! - One `MTL4CommandAllocator` per run (`newCommandAllocator`; a run is a
//!   submission's compute and copy work, one encode thread's), a command
//!   buffer over it (`newCommandBuffer`, `beginCommandBufferWithAllocator:`)
//!   and the queue's residency set on it (`useResidencySet:`: Metal 4 has no
//!   `useResource` per dispatch).
//! - The commands are winemetal's own (`wmtcmd_*`, as `mangrove-metal` lays
//!   them out): the chain the D3D12 side already builds for its compute and
//!   blit encoders is walked here, kind by kind. Dispatches go through an
//!   `MTL4ArgumentTable` (the converter's bindings by GPU address, set where
//!   they change, as D6 designs); the title's memory barriers become encoder
//!   barriers by stage (`barrierAfterEncoderStages:beforeEncoderStages:
//!   visibilityOptions:`, every stage of the encoder before every stage of
//!   what comes, which is what D6 starts with); the fences stay
//!   `MTLFence`s (`updateFence:`, `waitForFence:`).
//! - The run commits with `commit:count:` and signals the queue's event;
//!   [`WAIT`] blocks until the event reaches the value the commit signals
//!   (the completion thread's wait), and the command buffer and its
//!   allocator are released with [`RELEASE`] once its work is done.
//!
//! The blit encoder's copies go through the MTL4 encoder's own copy methods
//! (`copyFromBuffer:...:toTexture:...`, `copyFromTexture:...:toBuffer:...`,
//! `copyFromTexture:...:toTexture:...`). What the encoder does not take yet
//! (D6's rest): the render passes (`MTL4` render encoders, suspend and
//! resume). A chain with one of those fails here, and the D3D12 side keeps
//! the run on Metal 3.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex};

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush};

/// One request, as both sides lay it out (`mangrove_metal::Mtl4Params`).
#[repr(C)]
pub struct Mtl4Params {
    /// In: what to do ([`QUEUE`] and on).
    pub op: u32,
    /// In: `id<MTLDevice>`.
    pub device: u64,
    /// In: our `id<MTLCommandQueue>`, for [`QUEUE`].
    pub queue: u64,
    /// Out ([`QUEUE`]): the queue's `id<MTL4CommandQueue>`; in: the one to
    /// encode on, for [`BEGIN`].
    pub mtl4: u64,
    /// Out ([`QUEUE`]): the queue's `id<MTLSharedEvent>`; in ([`COMMIT`]):
    /// the event the queue's work before the commit waits for (0: none).
    pub event: u64,
    /// Out ([`ALLOC`]): the new `id<MTL4CommandAllocator>`; in: the one to
    /// encode on, for [`BEGIN`].
    pub allocator: u64,
    /// In ([`BEGIN`]): the queue's `id<MTLResidencySet>` (0: none).
    pub residency: u64,
    /// In ([`BEGIN`]): a second `id<MTLResidencySet>` of the queue (0:
    /// none) — the tiles' set, whose placement heaps and sparse buffers
    /// the run's kernels write into. A command buffer reaches only the
    /// resources of the sets it declares, so a run writing title memory
    /// takes both.
    pub residency_b: u64,
    /// Out ([`BEGIN`]): the new `id<MTL4CommandBuffer>`; in: the one to end
    /// and commit, for [`END`] and [`COMMIT`].
    pub cmdbuf: u64,
    /// Out ([`BEGIN`]): the new `id<MTL4ComputeCommandEncoder>`; in: the one
    /// the commands go into, for [`ENCODE`] and [`END`].
    pub encoder: u64,
    /// In ([`ENCODE`]): 0 the chain is the compute encoder's commands
    /// (`mangrove_metal::compute`), 1 the blit encoder's (`mangrove_metal::
    /// blit`); the two kind spaces share their numbers, so the chain says
    /// which one it is.
    pub space: u32,
    /// In ([`ENCODE`]): the first command of the chain (`wmtcmd_*`, linked
    /// by `CmdBase::next`, null at the end).
    pub cmds: *const c_void,
    /// Out ([`ENCODE`]): how many commands the encoder took, and how many
    /// it skipped (the residency ones).
    pub encoded: u64,
    pub skipped: u64,
    /// In ([`COMMIT`], [`SIGNAL`]): the event's value; out ([`SIGNAL`]):
    /// the value signalled.
    pub value: u64,
    /// In ([`RELEASE`]): the object to release.
    pub release: u64,
    /// In ([`WAIT`]): how long to wait for the event, in milliseconds.
    pub timeout_ms: u64,
    /// Out: why it failed, NUL-terminated.
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<Mtl4Params>() == 392);

/// [`QUEUE`]: the queue's `MTL4CommandQueue` and event, made on first use.
pub const QUEUE: u32 = 0;
/// [`ALLOC`]: a new `MTL4CommandAllocator`.
pub const ALLOC: u32 = 1;
/// [`ALLOC_RESET`]: the allocator's command buffers are done with.
pub const ALLOC_RESET: u32 = 2;
/// [`BEGIN`]: a command buffer over the allocator and its compute encoder.
pub const BEGIN: u32 = 3;
/// [`ENCODE`]: winemetal's commands into the open encoder.
pub const ENCODE: u32 = 4;
/// [`END`]: the encoder and the command buffer are ended.
pub const END: u32 = 5;
/// [`COMMIT`]: the command buffer on the MTL4 queue.
pub const COMMIT: u32 = 6;
/// [`SIGNAL`]: the queue's event at the value the commit reaches.
pub const SIGNAL: u32 = 7;
/// [`RELEASE`]: one object let go.
pub const RELEASE: u32 = 8;
/// [`WAIT`]: waits (up to `timeout_ms`) for the event to reach `value`.
pub const WAIT: u32 = 9;
/// The run's MTL4 queue (`mtl4`) waits for the tile mappings' event of
/// Metal queue `queue` to reach `value`, before the next [`COMMIT`]: the
/// run's work starts behind the mapping that set it (D6: the run and the
/// mappings sit on two MTL4 queues with no order between them).
pub const WAIT_TILES: u32 = 10;
/// The tile mappings' MTL4 queue of Metal queue `queue` waits for `event`
/// to reach `value`, before the mapping asked for next: a mapping applies
/// behind the run before it, which signals `event` at its end.
pub const TILES_WAIT: u32 = 11;
/// The run's MTL4 queue (`mtl4`) waits for the shared event `event` to reach
/// `value`, before the next [`COMMIT`]: the run's work starts behind a
/// signal of another Metal queue (a D3D12 fence wait between lanes).
pub const WAIT_EVENT: u32 = 12;
/// The GPU times of a commit made with `space` 1 ([`COMMIT`]): `encoded`
/// is the cell [`COMMIT`] gave back; waits up to `timeout_ms` for Metal's
/// commit feedback, then gives the start in `value` and the end in
/// `skipped` (nanoseconds, 0 where it did not come).
pub const TIMES: u32 = 13;

/// `WMTCommandType` of the compute commands (`mangrove_metal::compute`).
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

/// `WMTCommandType` of the blit commands (`mangrove_metal::blit`).
pub mod blit {
    pub const COPY_BUFFER_TO_BUFFER: u16 = 1;
    pub const COPY_BUFFER_TO_TEXTURE: u16 = 2;
    pub const COPY_TEXTURE_TO_BUFFER: u16 = 3;
    pub const COPY_TEXTURE_TO_TEXTURE: u16 = 4;
    pub const WAIT_FOR_FENCE: u16 = 6;
    pub const UPDATE_FENCE: u16 = 7;
    pub const FILL_BUFFER: u16 = 8;
}

/// `WMTBarrierScope` (`mangrove_metal::scope`).
pub mod scope {
    pub const BUFFERS: u8 = 1;
    pub const TEXTURES: u8 = 2;
}

/// `WMTSize` (`mangrove_metal::Size`), as `MTLSize`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Size {
    pub width: u64,
    pub height: u64,
    pub depth: u64,
}

/// `WMTOrigin` (`mangrove_metal::Origin`), as `MTLOrigin`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Origin {
    pub x: u64,
    pub y: u64,
    pub z: u64,
}

/// `NSRange`, as `fillBuffer:range:value:` takes it.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Range {
    location: u64,
    length: u64,
}

/// winemetal's `CmdBase`: the command's kind and the next command's address
/// (`mangrove_metal::CmdBase`, 16 bytes).
#[repr(C)]
pub struct CmdBase {
    pub kind: u16,
    pub reserved: [u16; 3],
    pub next: *const CmdBase,
}

#[cfg(test)]
impl CmdBase {
    /// A command of `kind` followed by nothing.
    pub const fn new(kind: u16) -> Self {
        CmdBase {
            kind,
            reserved: [0; 3],
            next: std::ptr::null(),
        }
    }
}

/// `wmtcmd_compute_setpso` (`mangrove_metal::CmdSetPso`, 48 bytes).
#[repr(C)]
pub struct CmdSetPso {
    pub base: CmdBase,
    pub pso: u64,
    pub threadgroup_size: Size,
}

/// `wmtcmd_compute_setbuffer` (`mangrove_metal::CmdSetBuffer`, 40 bytes).
#[repr(C)]
pub struct CmdSetBuffer {
    pub base: CmdBase,
    pub buffer: u64,
    pub offset: u64,
    pub index: u8,
}

/// `wmtcmd_compute_dispatch` (`mangrove_metal::CmdDispatch`, 40 bytes).
#[repr(C)]
pub struct CmdDispatch {
    pub base: CmdBase,
    pub size: Size,
}

/// `wmtcmd_compute_dispatch_indirect` (`mangrove_metal::CmdDispatchIndirect`,
/// 32 bytes).
#[repr(C)]
pub struct CmdDispatchIndirect {
    pub base: CmdBase,
    pub buffer: u64,
    pub offset: u64,
}

/// `wmtcmd_compute_fence_op` and `wmtcmd_blit_fence_op`
/// (`mangrove_metal::CmdFence`, 24 bytes).
#[repr(C)]
pub struct CmdFence {
    pub base: CmdBase,
    pub fence: u64,
}

/// `wmtcmd_compute_memory_barrier` (`mangrove_metal::CmdMemoryBarrier`,
/// 24 bytes).
#[repr(C)]
pub struct CmdMemoryBarrier {
    pub base: CmdBase,
    pub scope: u8,
}

/// `wmtcmd_blit_copy_from_buffer_to_buffer` (`mangrove_metal::CmdCopyBuffer`,
/// 56 bytes).
#[repr(C)]
pub struct CmdCopyBuffer {
    pub base: CmdBase,
    pub src: u64,
    pub src_offset: u64,
    pub dst: u64,
    pub dst_offset: u64,
    pub length: u64,
}

/// `wmtcmd_blit_fillbuffer` (`mangrove_metal::CmdFillBuffer`, 48 bytes).
#[repr(C)]
pub struct CmdFillBuffer {
    pub base: CmdBase,
    pub buffer: u64,
    pub offset: u64,
    pub length: u64,
    pub value: u8,
}

/// `wmtcmd_blit_copy_from_buffer_to_texture`
/// (`mangrove_metal::CmdCopyBufferToTexture`, 104 bytes).
#[repr(C)]
pub struct CmdCopyBufferToTexture {
    pub base: CmdBase,
    pub src: u64,
    pub src_offset: u64,
    pub bytes_per_row: u32,
    pub bytes_per_image: u32,
    pub size: Size,
    pub dst: u64,
    pub slice: u32,
    pub level: u32,
    pub origin: Origin,
}

/// `wmtcmd_blit_copy_from_texture_to_buffer`
/// (`mangrove_metal::CmdCopyTextureToBuffer`, 104 bytes).
#[repr(C)]
pub struct CmdCopyTextureToBuffer {
    pub base: CmdBase,
    pub src: u64,
    pub slice: u32,
    pub level: u32,
    pub origin: Origin,
    pub size: Size,
    pub dst: u64,
    pub offset: u64,
    pub bytes_per_row: u32,
    pub bytes_per_image: u32,
}

/// `wmtcmd_blit_copy_from_texture_to_texture`
/// (`mangrove_metal::CmdCopyTextureToTexture`, 120 bytes).
#[repr(C)]
pub struct CmdCopyTextureToTexture {
    pub base: CmdBase,
    pub src: u64,
    pub src_slice: u32,
    pub src_level: u32,
    pub src_origin: Origin,
    pub src_size: Size,
    pub dst: u64,
    pub dst_slice: u32,
    pub dst_level: u32,
    pub dst_origin: Origin,
}

const _: () = {
    assert!(size_of::<CmdBase>() == 16);
    assert!(size_of::<CmdSetPso>() == 48);
    assert!(size_of::<CmdSetBuffer>() == 40);
    assert!(size_of::<CmdDispatch>() == 40);
    assert!(size_of::<CmdDispatchIndirect>() == 32);
    assert!(size_of::<CmdFence>() == 24);
    assert!(size_of::<CmdMemoryBarrier>() == 24);
    assert!(size_of::<CmdCopyBuffer>() == 56);
    assert!(size_of::<CmdFillBuffer>() == 48);
    assert!(size_of::<CmdCopyBufferToTexture>() == 104);
    assert!(size_of::<CmdCopyTextureToBuffer>() == 104);
    assert!(size_of::<CmdCopyTextureToTexture>() == 120);
};

/// `MTLStages` of the encoder's own work (`MTLCommandEncoder.h`): every
/// stage an `MTL4ComputeCommandEncoder` can encode, before every one of
/// them, which is what D6 starts every barrier with.
/// `MTLStageDispatch`: a barrier from dispatches to dispatches.
const STAGE_DISPATCH: u64 = 1 << 27;

/// `CmdMemoryBarrier::scope` bit (`mangrove-d3d12`'s `g2::DISPATCH_ONLY`):
/// only dispatches before it and after it.
const DISPATCH_ONLY: u8 = 0x10;

const ENCODER_STAGES: u64 = (1 << 27) | (1 << 28) | (1 << 29); // Dispatch, Blit, AccelerationStructure

/// `MTL4VisibilityOptionDevice`: the barrier's caches flush to the GPU's
/// memory coherence point.
const VISIBILITY_DEVICE: u64 = 1;

/// The buffer bindings the argument table holds: the converter's three
/// (`mangrove_metal::bind`: the resource heap, the sampler heap and the
/// argument buffer) and the shader's own buffer registers beyond them, which
/// the D3D12 side sets by their register (up to fifteen).
const MAX_BUFFER_BINDINGS: u64 = 16;

/// What one open encoder has here: its pipeline state and threadgroup size
/// (from its `wmtcmd_compute_setpso`), its argument table (made at the
/// first `wmtcmd_compute_setbuffer`) and the GPU address each binding slot
/// holds (0: none), so a binding a dispatch repeats is not set again.
struct Encoder {
    device: u64,
    pso: u64,
    threadgroup_size: Size,
    table: u64,
    slots: [u64; MAX_BUFFER_BINDINGS as usize],
}

/// The queues' `MTL4CommandQueue`s and events, by our command queue
/// (as [`super::tiles`]'s), and the open encoders' state, by encoder.
static QUEUES: LazyLock<Mutex<HashMap<u64, (u64, u64)>>> = LazyLock::new(Default::default);
static ENCODERS: LazyLock<Mutex<HashMap<u64, Encoder>>> = LazyLock::new(Default::default);

/// Does one request ([`QUEUE`] and on).
///
/// # Safety
/// The handles in `p` are live objects of this library (or 0), the chain at
/// `p.cmds` is winemetal's commands with their pointees live, and `p`
/// outlives the call.
pub unsafe fn run(p: &mut Mtl4Params) -> Result<(), String> {
    // SAFETY: Objective-C messages with their methods' signatures, on the
    // caller's objects; the pool takes what is autoreleased.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let result = match p.op {
            QUEUE => queue(p),
            ALLOC => alloc(p),
            ALLOC_RESET => alloc_reset(p),
            BEGIN => begin(p),
            ENCODE => encode(p),
            END => end(p),
            COMMIT => commit(p),
            SIGNAL => signal(p),
            RELEASE => release(p),
            WAIT => wait(p),
            WAIT_TILES => wait_tiles(p),
            TILES_WAIT => tiles_wait(p),
            WAIT_EVENT => wait_event(p),
            TIMES => times(p),
            op => Err(format!("an unknown Metal 4 op {op}")),
        };
        objc_autoreleasePoolPop(pool);
        result
    }
}

unsafe fn queue(p: &mut Mtl4Params) -> Result<(), String> {
    if p.queue == 0 {
        return Err("no queue".into());
    }
    let mut queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(mtl4, event)) = queues.get(&p.queue) {
        p.mtl4 = mtl4;
        p.event = event;
        return Ok(());
    }
    // SAFETY: MTLDevice's methods with their signatures.
    let (mtl4, event) = unsafe {
        let device = p.device as Id;
        let mtl4 = send!(device, c"newMTL4CommandQueue"; -> Id);
        if mtl4.is_null() {
            return Err("this Metal makes no Metal 4 command queue".into());
        }
        let event = send!(device, c"newSharedEvent"; -> Id);
        if event.is_null() {
            send!(mtl4, c"release"; -> ());
            return Err("Metal made no shared event".into());
        }
        (mtl4 as u64, event as u64)
    };
    queues.insert(p.queue, (mtl4, event));
    p.mtl4 = mtl4;
    p.event = event;
    Ok(())
}

/// [`WAIT_TILES`].
///
/// # Safety
/// `p.mtl4` is the run's live queue and `p.queue` a live Metal queue.
unsafe fn wait_tiles(p: &mut Mtl4Params) -> Result<(), String> {
    if p.mtl4 == 0 || p.queue == 0 {
        return Err("no Metal 4 queue or no queue".into());
    }
    // SAFETY: by the caller; the queue's method with its signature.
    unsafe {
        let (_, event) = super::tiles::mapping_queue(p.queue)?;
        if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
            eprintln!(
                "mtl4: run queue waits for tiles event {event} value {}",
                p.value
            );
        }
        send!(
            p.mtl4 as Id,
            c"waitForEvent:value:",
            event as Id => Id,
            p.value => u64;
            -> ()
        );
    }
    Ok(())
}

/// [`WAIT_EVENT`].
///
/// # Safety
/// `p.mtl4` is a live Metal 4 queue and `p.event` a live shared event.
unsafe fn wait_event(p: &mut Mtl4Params) -> Result<(), String> {
    if p.mtl4 == 0 || p.event == 0 {
        return Err("no Metal 4 queue or no event".into());
    }
    // SAFETY: by the caller; the queue's method with its signature.
    unsafe {
        send!(
            p.mtl4 as Id,
            c"waitForEvent:value:",
            p.event as Id => Id,
            p.value => u64;
            -> ()
        );
    }
    Ok(())
}

/// [`TILES_WAIT`].
///
/// # Safety
/// `p.queue` is a live Metal queue and `p.event` a live shared event.
unsafe fn tiles_wait(p: &mut Mtl4Params) -> Result<(), String> {
    if p.queue == 0 || p.event == 0 {
        return Err("no queue or no event".into());
    }
    // SAFETY: by the caller; the queue's method with its signature.
    unsafe {
        let (mtl4, _) = super::tiles::mapping_queue(p.queue)?;
        if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
            eprintln!(
                "mtl4: mapping queue waits for run event {} value {}",
                p.event, p.value
            );
        }
        send!(
            mtl4 as Id,
            c"waitForEvent:value:",
            p.event as Id => Id,
            p.value => u64;
            -> ()
        );
    }
    Ok(())
}

unsafe fn alloc(p: &mut Mtl4Params) -> Result<(), String> {
    // SAFETY: MTLDevice's method with its signature.
    let allocator = unsafe { send!(p.device as Id, c"newCommandAllocator"; -> Id) };
    if allocator.is_null() {
        return Err("Metal made no command allocator".into());
    }
    p.allocator = allocator as u64;
    Ok(())
}

unsafe fn alloc_reset(p: &mut Mtl4Params) -> Result<(), String> {
    if p.allocator == 0 {
        return Err("no allocator".into());
    }
    // SAFETY: the allocator's method with its signature.
    unsafe { send!(p.allocator as Id, c"reset"; -> ()) };
    Ok(())
}

unsafe fn begin(p: &mut Mtl4Params) -> Result<(), String> {
    if p.allocator == 0 || p.mtl4 == 0 {
        return Err("no allocator or no Metal 4 queue".into());
    }
    if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
        eprintln!(
            "mtl4: begin sets residency={} tiles={}",
            p.residency, p.residency_b
        );
    }
    // SAFETY: MTLDevice's and the objects' methods with their signatures.
    let (cmdbuf, encoder) = unsafe {
        let cmdbuf = send!(p.device as Id, c"newCommandBuffer"; -> Id);
        if cmdbuf.is_null() {
            return Err("Metal made no command buffer".into());
        }
        send!(
            cmdbuf,
            c"beginCommandBufferWithAllocator:",
            p.allocator as Id => Id;
            -> ()
        );
        if p.residency != 0 {
            send!(
                cmdbuf,
                c"useResidencySet:",
                p.residency as Id => Id;
                -> ()
            );
        }
        if p.residency_b != 0 {
            send!(
                cmdbuf,
                c"useResidencySet:",
                p.residency_b as Id => Id;
                -> ()
            );
        }
        let encoder = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
        if encoder.is_null() {
            send!(cmdbuf, c"endCommandBuffer"; -> ());
            send!(cmdbuf, c"release"; -> ());
            return Err("Metal made no compute encoder".into());
        }
        // The encoder comes back autoreleased: it lives past this call's
        // pool, held by this reference until [`END`] lets it go.
        send!(encoder, c"retain"; -> Id);
        (cmdbuf as u64, encoder as u64)
    };
    ENCODERS.lock().unwrap_or_else(|e| e.into_inner()).insert(
        encoder,
        Encoder {
            device: p.device,
            pso: 0,
            threadgroup_size: Size::default(),
            table: 0,
            slots: [0; MAX_BUFFER_BINDINGS as usize],
        },
    );
    p.cmdbuf = cmdbuf;
    p.encoder = encoder;
    Ok(())
}

/// Orders the work after it behind everything encoded before it and makes
/// their writes visible to it: the encoder's fences order execution, the
/// barrier flushes the caches (a block copy's staging read back as none of
/// its copies, a fill's value read back as what a dispatch wrote before
/// it, a dispatch's reads of another encoder's writes likewise). The same
/// barrier shape as [`encode`]'s memory barrier: every stage before, every
/// stage after, at the device's coherence point.
///
/// # Safety
/// `encoder` is a live `id<MTL4ComputeCommandEncoder>`.
#[inline]
unsafe fn visibility_barrier(encoder: Id) {
    // SAFETY: the encoder's method with its signature.
    unsafe {
        send!(
            encoder,
            c"barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:",
            ENCODER_STAGES => u64,
            ENCODER_STAGES => u64,
            VISIBILITY_DEVICE => u64;
            -> ()
        );
    }
}

unsafe fn encode(p: &mut Mtl4Params) -> Result<(), String> {
    if p.encoder == 0 {
        return Err("no encoder".into());
    }
    let mut encoders = ENCODERS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(enc) = encoders.get_mut(&p.encoder) else {
        drop(encoders);
        return Err("the encoder is not ours (was it begun here?)".into());
    };
    let encoder = p.encoder as Id;
    let device = enc.device as Id;
    let mut cmds = p.cmds.cast::<CmdBase>();
    let (mut encoded, mut skipped) = (0u64, 0u64);
    // SAFETY: the chain and what it points to are live for the call, as
    // winemetal's own encoders take them; every method below has the
    // signature its selector states.
    unsafe {
        while !cmds.is_null() {
            let cmd = &*cmds;
            let kind = cmd.kind;
            let next = cmd.next;
            let blit = p.space != 0;
            if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
                eprintln!(
                    "mtl4: {} command kind {kind}",
                    if blit { "blit" } else { "compute" }
                );
            }
            match (blit, kind) {
                (false, compute::SET_PSO) => {
                    let c = &*cmds.cast::<CmdSetPso>();
                    enc.pso = c.pso;
                    enc.threadgroup_size = c.threadgroup_size;
                    send!(encoder, c"setComputePipelineState:", c.pso as Id => Id; -> ());
                    encoded += 1;
                }
                (false, compute::SET_BUFFER) => {
                    let c = &*cmds.cast::<CmdSetBuffer>();
                    let index = usize::from(c.index);
                    if index >= enc.slots.len() {
                        return Err(format!(
                            "the buffer binding index {index} is past the argument table's"
                        ));
                    }
                    // SAFETY: the buffer is live; `gpuAddress` returns it.
                    let address = send!(c.buffer as Id, c"gpuAddress"; -> u64) + c.offset;
                    if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
                        // SAFETY: the buffer is live; `contents` maps it.
                        let contents = send!(c.buffer as Id, c"contents"; -> *mut c_void);
                        let head = if contents.is_null() {
                            (u64::MAX, u64::MAX)
                        } else {
                            let p = contents.cast::<u8>().add(c.offset as usize) as *const u64;
                            (p.read_unaligned(), p.add(1).read_unaligned())
                        };
                        eprintln!(
                            "mtl4: set buffer {index} -> {address:#x} (first words {:#x} {:#x})",
                            head.0, head.1
                        );
                    }
                    if enc.slots[index] != address {
                        enc.slots[index] = address;
                        let table = argument_table(&mut *enc, device);
                        send!(
                            table,
                            c"setAddress:atIndex:",
                            address => u64,
                            index as u64 => u64;
                            -> ()
                        );
                    }
                    encoded += 1;
                }
                (false, compute::USE_RESOURCE) => {
                    // The residency set holds everything; Metal 4's encoder
                    // takes no per-dispatch resource.
                    skipped += 1;
                }
                (false, compute::DISPATCH) | (false, compute::DISPATCH_INDIRECT) => {
                    // What a dispatch reads waits for and sees everything
                    // encoded before it (a fill or copy's writes, else its
                    // reads come back as what stood there before).
                    visibility_barrier(encoder);
                    let table = enc.table;
                    if table != 0 {
                        send!(encoder, c"setArgumentTable:", table as Id => Id; -> ());
                    }
                    let threadgroup = enc.threadgroup_size;
                    if kind == compute::DISPATCH {
                        let c = &*cmds.cast::<CmdDispatch>();
                        if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
                            eprintln!(
                                "mtl4: dispatch grid=({},{},{}) tg=({},{},{}) table={} enc={:p}",
                                c.size.width,
                                c.size.height,
                                c.size.depth,
                                threadgroup.width,
                                threadgroup.height,
                                threadgroup.depth,
                                table,
                                encoder as *const c_void
                            );
                        }
                        dispatch_threadgroups(encoder, &c.size, &threadgroup);
                    } else {
                        let c = &*cmds.cast::<CmdDispatchIndirect>();
                        dispatch_threadgroups_indirect(
                            encoder,
                            c.buffer as Id,
                            c.offset,
                            &threadgroup,
                        );
                    }
                    encoded += 1;
                }
                (false, compute::MEMORY_BARRIER) => {
                    let c = &*cmds.cast::<CmdMemoryBarrier>();
                    if c.scope & (scope::BUFFERS | scope::TEXTURES) != 0 {
                        // `MANGROVE_BARRIER_PRECISE`: between two dispatches only.
                        let stages = if c.scope & DISPATCH_ONLY != 0 {
                            STAGE_DISPATCH
                        } else {
                            ENCODER_STAGES
                        };
                        send!(
                            encoder,
                            c"barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:",
                            stages => u64,
                            stages => u64,
                            VISIBILITY_DEVICE => u64;
                            -> ()
                        );
                    }
                    encoded += 1;
                }
                (false, compute::WAIT_FOR_FENCE) | (true, blit::WAIT_FOR_FENCE) => {
                    let c = &*cmds.cast::<CmdFence>();
                    send!(
                        encoder,
                        c"waitForFence:beforeEncoderStages:",
                        c.fence as Id => Id,
                        ENCODER_STAGES => u64;
                        -> ()
                    );
                    encoded += 1;
                }
                (false, compute::UPDATE_FENCE) | (true, blit::UPDATE_FENCE) => {
                    // The work behind this fence may be a Metal 3 encoder (a
                    // render pass, the next batch): what the encoder wrote is
                    // flushed to the device before the fence is updated.
                    visibility_barrier(encoder);
                    let c = &*cmds.cast::<CmdFence>();
                    send!(
                        encoder,
                        c"updateFence:afterEncoderStages:",
                        c.fence as Id => Id,
                        ENCODER_STAGES => u64;
                        -> ()
                    );
                    encoded += 1;
                }
                (true, blit::COPY_BUFFER_TO_BUFFER) => {
                    visibility_barrier(encoder);
                    let c = &*cmds.cast::<CmdCopyBuffer>();
                    send!(
                        encoder,
                        c"copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:",
                        c.src as Id => Id,
                        c.src_offset => u64,
                        c.dst as Id => Id,
                        c.dst_offset => u64,
                        c.length => u64;
                        -> ()
                    );
                    encoded += 1;
                }
                (true, blit::COPY_BUFFER_TO_TEXTURE) => {
                    visibility_barrier(encoder);
                    let c = &*cmds.cast::<CmdCopyBufferToTexture>();
                    send!(
                        encoder,
                        c"copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",
                        c.src as Id => Id,
                        c.src_offset => u64,
                        c.bytes_per_row as u64 => u64,
                        c.bytes_per_image as u64 => u64,
                        c.size => Size,
                        c.dst as Id => Id,
                        c.slice as u64 => u64,
                        c.level as u64 => u64,
                        c.origin => Origin;
                        -> ()
                    );
                    encoded += 1;
                }
                (true, blit::COPY_TEXTURE_TO_BUFFER) => {
                    visibility_barrier(encoder);
                    let c = &*cmds.cast::<CmdCopyTextureToBuffer>();
                    send!(
                        encoder,
                        c"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:",
                        c.src as Id => Id,
                        c.slice as u64 => u64,
                        c.level as u64 => u64,
                        c.origin => Origin,
                        c.size => Size,
                        c.dst as Id => Id,
                        c.offset => u64,
                        c.bytes_per_row as u64 => u64,
                        c.bytes_per_image as u64 => u64;
                        -> ()
                    );
                    encoded += 1;
                }
                (true, blit::COPY_TEXTURE_TO_TEXTURE) => {
                    visibility_barrier(encoder);
                    let c = &*cmds.cast::<CmdCopyTextureToTexture>();
                    send!(
                        encoder,
                        c"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",
                        c.src as Id => Id,
                        c.src_slice as u64 => u64,
                        c.src_level as u64 => u64,
                        c.src_origin => Origin,
                        c.src_size => Size,
                        c.dst as Id => Id,
                        c.dst_slice as u64 => u64,
                        c.dst_level as u64 => u64,
                        c.dst_origin => Origin;
                        -> ()
                    );
                    encoded += 1;
                }
                (true, blit::FILL_BUFFER) => {
                    visibility_barrier(encoder);
                    let c = &*cmds.cast::<CmdFillBuffer>();
                    send!(
                        encoder,
                        c"fillBuffer:range:value:",
                        c.buffer as Id => Id,
                        Range {
                            location: c.offset,
                            length: c.length,
                        } => Range,
                        c.value => u8;
                        -> ()
                    );
                    encoded += 1;
                }
                (_, other) => {
                    return Err(format!(
                        "command kind {other} is not on the Metal 4 encoder yet"
                    ));
                }
            }
            cmds = next;
        }
    }
    p.encoded = encoded;
    p.skipped = skipped;
    Ok(())
}

unsafe fn end(p: &mut Mtl4Params) -> Result<(), String> {
    if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
        eprintln!("mtl4: end (encoder {}, cmdbuf {})", p.encoder, p.cmdbuf);
    }
    if p.encoder != 0 {
        // SAFETY: the encoder's methods with their signatures.
        unsafe {
            send!(p.encoder as Id, c"endEncoding"; -> ());
            send!(p.encoder as Id, c"release"; -> ());
        }
    }
    if p.cmdbuf != 0 {
        // SAFETY: the command buffer's method with its signature.
        unsafe { send!(p.cmdbuf as Id, c"endCommandBuffer"; -> ()) };
    }
    let mut encoders = ENCODERS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(enc) = encoders.remove(&p.encoder)
        && enc.table != 0
    {
        // SAFETY: the table is live.
        unsafe { send!(enc.table as Id, c"release"; -> ()) };
    }
    Ok(())
}

unsafe fn commit(p: &mut Mtl4Params) -> Result<(), String> {
    if p.mtl4 == 0 || p.cmdbuf == 0 {
        return Err("no Metal 4 queue or no command buffer".into());
    }
    if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
        eprintln!(
            "mtl4: commit (cmdbuf {}, wait-for event {} value {})",
            p.cmdbuf, p.event, p.value
        );
    }
    // SAFETY: the queue's and the command buffer's methods with their
    // signatures; the array holds the one command buffer for the call.
    unsafe {
        let cmdbuf = p.cmdbuf as Id;
        if p.event != 0 {
            send!(
                p.mtl4 as Id,
                c"waitForEvent:value:",
                p.event as Id => Id,
                p.value => u64;
                -> ()
            );
        }
        let buffers = [cmdbuf];
        // `space` 1: Metal's commit feedback tells the GPU times (the cell
        // comes back in `encoded`, [`TIMES`] reads it).
        let options = if p.space == 1 {
            feedback_options(p)
        } else {
            std::ptr::null_mut()
        };
        if options.is_null() {
            send!(
                p.mtl4 as Id,
                c"commit:count:",
                buffers.as_ptr() => *const Id,
                1u64 => u64;
                -> ()
            );
        } else {
            send!(
                p.mtl4 as Id,
                c"commit:count:options:",
                buffers.as_ptr() => *const Id,
                1u64 => u64,
                options => Id;
                -> ()
            );
            send!(options, c"release"; -> ());
        }
    }
    Ok(())
}

/// What a commit's feedback handler fills in.
struct Times {
    done: std::sync::atomic::AtomicBool,
    start: std::sync::atomic::AtomicU64,
    end: std::sync::atomic::AtomicU64,
}

/// A global-style Objective-C block of the signature
/// `void (^)(id<MTL4CommitFeedback>)` that carries the cell its handler
/// fills in.
#[repr(C)]
struct FeedbackBlock {
    isa: *const c_void,
    flags: i32,
    reserved: i32,
    invoke: extern "C" fn(*mut FeedbackBlock, Id),
    descriptor: *const FeedbackDescriptor,
    times: *const Times,
}

#[repr(C)]
struct FeedbackDescriptor {
    reserved: usize,
    size: usize,
}

static FEEDBACK_DESCRIPTOR: FeedbackDescriptor = FeedbackDescriptor {
    reserved: 0,
    size: size_of::<FeedbackBlock>(),
};

unsafe extern "C" {
    static _NSConcreteGlobalBlock: [*const c_void; 32];
}

/// `BLOCK_IS_GLOBAL`: Metal copies the block without copying what it
/// holds (the cell is kept by the leak until [`times`] takes it).
const BLOCK_IS_GLOBAL: i32 = 1 << 28;

extern "C" fn feedback(block: *mut FeedbackBlock, info: Id) {
    // SAFETY: the block is ours and its cell is leaked until read; the
    // feedback object answers its two time properties.
    unsafe {
        let t = &*(*block).times;
        let start = send!(info, c"GPUStartTime"; -> f64);
        let end = send!(info, c"GPUEndTime"; -> f64);
        t.start
            .store((start * 1e9) as u64, std::sync::atomic::Ordering::Relaxed);
        t.end
            .store((end * 1e9) as u64, std::sync::atomic::Ordering::Relaxed);
        t.done.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Commit options with a feedback handler that fills a new cell, given back
/// in `p.encoded`; null where this Metal has no such options.
///
/// # Safety
/// Called under [`run`]'s pool.
unsafe fn feedback_options(p: &mut Mtl4Params) -> Id {
    // SAFETY: Objective-C messages with their methods' signatures.
    unsafe {
        let class = crate::objc::objc_getClass(c"MTL4CommitOptions".as_ptr());
        if class.is_null() {
            return std::ptr::null_mut();
        }
        let options = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
        if options.is_null() {
            return options;
        }
        let times = Box::leak(Box::new(Times {
            done: false.into(),
            start: 0.into(),
            end: 0.into(),
        }));
        let block = Box::leak(Box::new(FeedbackBlock {
            isa: (&raw const _NSConcreteGlobalBlock).cast(),
            flags: BLOCK_IS_GLOBAL,
            reserved: 0,
            invoke: feedback,
            descriptor: &raw const FEEDBACK_DESCRIPTOR,
            times,
        }));
        send!(options, c"addFeedbackHandler:", std::ptr::from_mut(block) => *mut FeedbackBlock; -> ());
        p.encoded = std::ptr::from_ref(times) as u64;
        options
    }
}

/// [`TIMES`].
///
/// # Safety
/// `p.encoded` is a cell [`COMMIT`] gave back, not asked for before.
unsafe fn times(p: &mut Mtl4Params) -> Result<(), String> {
    if p.encoded == 0 {
        return Err("no commit feedback cell".into());
    }
    // SAFETY: by the caller; the cell stays until read.
    let t = unsafe { &*(p.encoded as *const Times) };
    let started = std::time::Instant::now();
    while !t.done.load(std::sync::atomic::Ordering::Acquire)
        && started.elapsed().as_millis() < u128::from(p.timeout_ms)
    {
        std::thread::sleep(std::time::Duration::from_micros(200));
    }
    if t.done.load(std::sync::atomic::Ordering::Acquire) {
        p.value = t.start.load(std::sync::atomic::Ordering::Relaxed);
        p.skipped = t.end.load(std::sync::atomic::Ordering::Relaxed);
        // SAFETY: the handler is done with the cell; the leaked block holds
        // only its address and is not called again.
        drop(unsafe { Box::from_raw(p.encoded as *mut Times) });
    } else {
        p.value = 0;
        p.skipped = 0;
    }
    Ok(())
}

unsafe fn signal(p: &mut Mtl4Params) -> Result<(), String> {
    if p.mtl4 == 0 || p.event == 0 {
        return Err("no Metal 4 queue or no event".into());
    }
    if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
        eprintln!("mtl4: signal (event {}, value {})", p.event, p.value);
    }
    // SAFETY: the queue's method with its signature.
    unsafe {
        send!(
            p.mtl4 as Id,
            c"signalEvent:value:",
            p.event as Id => Id,
            p.value => u64;
            -> ()
        );
    }
    p.value += 1;
    Ok(())
}

unsafe fn release(p: &mut Mtl4Params) -> Result<(), String> {
    if p.release == 0 {
        return Err("nothing to release".into());
    }
    // SAFETY: the object is live and retained by us.
    unsafe { send!(p.release as Id, c"release"; -> ()) };
    Ok(())
}

unsafe fn wait(p: &mut Mtl4Params) -> Result<(), String> {
    if p.event == 0 {
        return Err("no event".into());
    }
    let trace = std::env::var_os("MANGROVE_MTL4_TRACE").is_some();
    // SAFETY: MTLSharedEvent's method with its signature (`BOOL` comes back
    // in the low byte on both architectures), as [`super::tiles`]'s wait.
    let reached = unsafe {
        send!(
            p.event as Id,
            c"waitUntilSignaledValue:timeoutMS:",
            p.value => u64,
            p.timeout_ms => u64;
            -> u8
        ) != 0
    };
    if trace {
        eprintln!(
            "mtl4: wait (event {}, value {}, timeout {} ms, reached {})",
            p.event, p.value, p.timeout_ms, reached
        );
    }
    if reached {
        Ok(())
    } else {
        Err(format!("the run's event stayed below {}", p.value))
    }
}

/// The encoder's argument table, made at its first binding: slots for every
/// buffer binding (up to [`MAX_BUFFER_BINDINGS`]), initialized to none (D6's
/// bindings by GPU address).
///
/// # Safety
/// `device` is a live `id<MTLDevice>`.
unsafe fn argument_table(enc: &mut Encoder, device: Id) -> Id {
    if enc.table != 0 {
        return enc.table as Id;
    }
    // SAFETY: the descriptor's and the device's methods with their
    // signatures.
    let table = unsafe {
        let descriptor = send!(
            super::objc::objc_getClass(c"MTL4ArgumentTableDescriptor".as_ptr()),
            c"new";
            -> Id
        );
        send!(
            descriptor,
            c"setMaxBufferBindCount:",
            MAX_BUFFER_BINDINGS => u64;
            -> ()
        );
        send!(
            descriptor,
            c"setInitializeBindings:",
            1u8 => u8;
            -> ()
        );
        let mut error: Id = std::ptr::null_mut();
        let table = send!(
            device,
            c"newArgumentTableWithDescriptor:error:",
            descriptor => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        if table.is_null() && error.is_null() {
            return std::ptr::null_mut();
        }
        send!(descriptor, c"release"; -> ());
        table
    };
    if table.is_null() {
        return std::ptr::null_mut();
    }
    enc.table = table as u64;
    table
}

/// `[encoder dispatchThreadgroups:threadsPerThreadgroup:]`: the sizes go by
/// value, as [`super::tiles_tests`] does them; the platform's ABI passes the
/// 24-byte `MTLSize` the way `objc_msgSend` and Metal agree on (indirectly
/// where that is the rule), from the declared type alone.
///
/// # Safety
/// `encoder` is a live `id<MTL4ComputeCommandEncoder>`.
unsafe fn dispatch_threadgroups(encoder: Id, grid: &Size, threadgroup: &Size) {
    // SAFETY: by the caller; the sizes are live for the call.
    unsafe {
        send!(
            encoder,
            c"dispatchThreadgroups:threadsPerThreadgroup:",
            *grid => Size,
            *threadgroup => Size;
            -> ()
        );
    }
}

/// `[encoder dispatchThreadgroupsWithIndirectBuffer:
/// threadsPerThreadgroup:]`: as [`dispatch_threadgroups`], with the grid read
/// from the buffer.
///
/// # Safety
/// As [`dispatch_threadgroups`]; `buffer` is a live `id<MTLBuffer>`.
unsafe fn dispatch_threadgroups_indirect(encoder: Id, buffer: Id, offset: u64, threadgroup: &Size) {
    // SAFETY: by the caller; the buffer and the size are live for the call.
    // Metal 4 takes the arguments' GPU address, offset included.
    unsafe {
        let address = send!(buffer, c"gpuAddress"; -> u64) + offset;
        send!(
            encoder,
            c"dispatchThreadgroupsWithIndirectBuffer:threadsPerThreadgroup:",
            address => u64,
            *threadgroup => Size;
            -> ()
        );
    }
}
