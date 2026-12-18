//! Frame generation's kernels (`src/framegen_msl.rs`, compiled by `build.rs`
//! into `framegen.metallib`): in-between pictures made from two of the
//! title's and the motion vectors and depth it handed its upscaler, as AMD's
//! FSR 3 frame generation and DLSS frame generation make them. MetalFX has a
//! frame interpolator of its own (`MTLFXFrameInterpolator`, macOS 26), but
//! winemetal v0.80 has no export for it.
//!
//! Two pieces of work, each encoded into a command buffer that has no
//! encoder open, in one compute encoder that waits for the given fence first
//! and updates it last (as `crate::external` asks):
//!
//! - [`encode_pack`], at an upscaling: the frame's depth and motion vectors
//!   into a snapshot of ours ([`new_snapshot`], RGBA32Float at the render
//!   size: motion in UV units, nearness), before the title's later passes
//!   reuse its textures.
//! - [`encode_interpolate`], at a present: the picture at `t` between the
//!   previous picture and the current one. The current frame's pixels are
//!   carried to where they are at `t` (nearest wins), the holes left take the
//!   farthest motion around them, and each output pixel then takes both
//!   pictures where that motion says it was and is, each only where it shows
//!   the same surface (the snapshots' nearness; the previous frame's where
//!   one is given), weighted by how near `t` is to its frame. What the title
//!   drew over the scene (its UI: pixels that kept their colour on the screen
//!   while the scene under them moved) stays as the current picture has it.
//!   [`Mode::Blend`] is the plain cross-fade; [`Mode::Motion`] and
//!   [`Mode::Mask`] show the motion at `t` and the UI mask, to check them.

use crate::present::{
    COMPUTE_DISPATCH_THREADS, COMPUTE_SET_TEXTURE, CmdDispatchThreads, CmdSetTexture,
};
use crate::{
    CmdBase, CmdFence, CmdMemoryBarrier, CmdSetBuffer, CmdSetPso, ConstMemoryPointer, Handle,
    STORAGE_PRIVATE, Size, TextureInfo, Winemetal, compute, scope, texture_type, texture_usage,
};

/// The kernels' MSL source, as `build.rs` wrote it.
static SOURCE: &str = concat!(
    include_str!(concat!(env!("OUT_DIR"), "/framegen.metal")),
    "\0"
);

#[cfg(tarpon_framegen_kernel)]
static KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/framegen.metallib"));

/// `MTLPixelFormat`s used here.
pub mod format {
    pub const R8_UNORM: u32 = 10;
    pub const R32_FLOAT: u32 = 55;
    pub const RG16_FLOAT: u32 = 65;
    pub const RGBA8_UNORM: u32 = 70;
    pub const RGBA8_UNORM_SRGB: u32 = 71;
    pub const RGBA16_FLOAT: u32 = 115;
    pub const RGBA32_FLOAT: u32 = 125;
    pub const DEPTH16_UNORM: u32 = 250;
    pub const DEPTH32_FLOAT: u32 = 252;
    pub const DEPTH24_UNORM_STENCIL8: u32 = 255;
    pub const DEPTH32_FLOAT_STENCIL8: u32 = 260;
}

/// Whether a texture of `pixel_format` is read as a depth texture.
pub fn is_depth(pixel_format: u32) -> bool {
    matches!(
        pixel_format,
        format::DEPTH16_UNORM
            | format::DEPTH32_FLOAT
            | format::DEPTH24_UNORM_STENCIL8
            | format::DEPTH32_FLOAT_STENCIL8
    )
}

/// What an in-between picture shows (`TARPON_FRAME_GEN_MODE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u32)]
pub enum Mode {
    /// Both pictures carried along the motion: the frame generation.
    #[default]
    Warp = 0,
    /// The two pictures cross-faded.
    Blend = 1,
    /// The current picture under the motion at `t` (red: right, green: down,
    /// blue: 1 landed, 0.5 a hole filled, 0 the current frame's own).
    Motion = 2,
    /// The current picture with the UI mask in magenta.
    Mask = 3,
}

/// The kernels' `FgArgs`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Args {
    /// What turns the title's motion vectors into UV offsets: FidelityFX's
    /// motion vector scale divided by the render size.
    pub motion_scale: [f32; 2],
    /// The render region (from the origin) of depth and motion.
    pub render: [u32; 2],
    /// The pictures' size.
    pub out_size: [u32; 2],
    /// Where between the previous picture (0) and the current one (1).
    pub t: f32,
    /// [`DEPTH_INVERTED`], [`HAVE_PREVIOUS`].
    pub flags: u32,
    /// How much nearer than the surface at `t` a sample may be and still be
    /// of it (relative).
    pub tolerance: f32,
    pub mode: u32,
    /// The colour difference under which a pixel kept its colour.
    pub still: f32,
    /// Render pixels of motion over which the scene under a pixel moved.
    pub moved: f32,
    /// The motion texture's size.
    pub motion_size: [u32; 2],
    /// The region of the depth texture a snapshot is made from: `render`
    /// unless the title rendered more pixels than the snapshot has
    /// (supersampling: the snapshot is at the output's size, its depth taken
    /// from the render's pixels at the centres of the areas they stand for).
    pub src_render: [u32; 2],
}

const _: () = assert!(size_of::<Args>() == 64);

/// Larger depth is nearer (FidelityFX's inverted depth).
pub const DEPTH_INVERTED: u32 = 1;
/// A snapshot of the previous frame is given.
pub const HAVE_PREVIOUS: u32 = 2;

impl Args {
    /// The defaults for a render of `render` and pictures of `out_size`.
    pub fn new(render: [u32; 2], out_size: [u32; 2]) -> Args {
        Args {
            motion_scale: [1.0 / render[0] as f32, 1.0 / render[1] as f32],
            render,
            out_size,
            t: 0.5,
            flags: DEPTH_INVERTED,
            tolerance: 0.05,
            mode: Mode::Warp as u32,
            still: 1.5 / 255.0,
            moved: 0.75,
            motion_size: render,
            src_render: render,
        }
    }
}

/// `wmtcmd_compute_setbytes`.
#[repr(C)]
struct CmdSetBytes {
    base: CmdBase,
    bytes: ConstMemoryPointer,
    length: u64,
    index: u8,
}

const _: () = assert!(size_of::<CmdSetBytes>() == 40);

/// `WMTComputeCommandSetBytes`.
const SET_BYTES: u16 = 7;

/// The kernels' pipelines on one device.
pub struct Kernels {
    pack_depth: Handle,
    pack_float: Handle,
    clear: Handle,
    scatter_depth: Handle,
    scatter_motion: Handle,
    fill: Handle,
    mask: Handle,
    resolve: Handle,
    split: Handle,
    ui_over: Handle,
    unjitter: Handle,
    ssaa_down: Handle,
}

impl Kernels {
    /// The pipelines on `device`, made once (a Mac has one GPU); why not
    /// where the kernels were not built or Metal refused them.
    pub fn get(wm: &Winemetal, device: Handle) -> Result<&'static Kernels, String> {
        static MADE: std::sync::OnceLock<Result<Kernels, String>> = std::sync::OnceLock::new();
        MADE.get_or_init(|| Self::make(wm, device))
            .as_ref()
            .map_err(Clone::clone)
    }

    fn library(wm: &Winemetal, device: Handle) -> Result<Handle, String> {
        let from_source = std::env::var("TARPON_D3D12_KERNELS").is_ok_and(|v| v == "source");
        #[cfg(tarpon_framegen_kernel)]
        if !from_source {
            return wm.library(device, KERNELS).map_err(str::to_owned);
        }
        let _ = (wm, from_source);
        let msc = crate::Msc::get()
            .ok_or_else(|| "no tarponmsc to compile frame generation's Metal kernels".to_owned())?;
        let source = std::ffi::CStr::from_bytes_with_nul(SOURCE.as_bytes())
            .map_err(|_| "a NUL inside frame generation's Metal source".to_owned())?;
        msc.library_from_source(device, source)
    }

    fn make(wm: &Winemetal, device: Handle) -> Result<Kernels, String> {
        let library = Self::library(wm, device)?;
        let pso = |name: &std::ffi::CStr| {
            wm.compute_pipeline_in(device, library, name)
                .map_err(|e| format!("{}: {e}", name.to_string_lossy()))
        };
        let made = (|| {
            Ok(Kernels {
                pack_depth: pso(c"fg_pack_depth")?,
                pack_float: pso(c"fg_pack_float")?,
                clear: pso(c"fg_clear")?,
                scatter_depth: pso(c"fg_scatter_depth")?,
                scatter_motion: pso(c"fg_scatter_motion")?,
                fill: pso(c"fg_fill")?,
                mask: pso(c"fg_mask")?,
                resolve: pso(c"fg_resolve")?,
                split: pso(c"fg_split")?,
                ui_over: pso(c"fg_ui_over")?,
                unjitter: pso(c"fx_unjitter")?,
                ssaa_down: pso(c"fx_ssaa_down")?,
            })
        })();
        // SAFETY: `library` was retained by `Winemetal::library` or
        // `Msc::library_from_source`; each created pipeline keeps what it needs.
        unsafe { (wm.NSObject_release)(library) };
        made
    }
}

/// A Metal object of ours, released with it.
#[derive(Debug)]
pub struct Owned(pub Handle);

impl Drop for Owned {
    fn drop(&mut self) {
        if self.0 != 0
            && let Some(wm) = Winemetal::get()
        {
            // SAFETY: ours, released once.
            unsafe { (wm.NSObject_release)(self.0) };
        }
    }
}

// SAFETY: Metal objects are usable from any thread.
unsafe impl Send for Owned {}
// SAFETY: as above.
unsafe impl Sync for Owned {}

/// A private 2D texture of `pixel_format` on `device`.
pub fn new_texture(
    wm: &Winemetal,
    device: Handle,
    pixel_format: u32,
    size: [u32; 2],
    usage: u32,
) -> Option<Owned> {
    let mut info = TextureInfo {
        pixel_format,
        width: size[0].max(1),
        height: size[1].max(1),
        depth: 1,
        array_length: 1,
        bits: TextureInfo::bits(texture_type::D2, 1, 1, usage),
        options: STORAGE_PRIVATE,
        ..Default::default()
    };
    // SAFETY: a winemetal call; `info` outlives it.
    let t = unsafe { (wm.MTLDevice_newTexture)(device, &mut info) };
    (t != 0).then_some(Owned(t))
}

/// A snapshot for a render of `render`: written by [`encode_pack`], read by
/// [`encode_interpolate`].
pub fn new_snapshot(wm: &Winemetal, device: Handle, render: [u32; 2]) -> Option<Owned> {
    new_texture(
        wm,
        device,
        format::RGBA32_FLOAT,
        render,
        texture_usage::SHADER_READ | texture_usage::SHADER_WRITE,
    )
}

/// What [`encode_interpolate`] works in, for one render and picture size.
#[derive(Debug)]
pub struct Scratch {
    pub render: [u32; 2],
    pub out_size: [u32; 2],
    field: Owned,
    field_motion: Owned,
    at_t: Owned,
    /// The UI mask (R8 at the pictures' size): `encode_ui_over`'s, which a
    /// generator of its own (MVFG's) owns without the rest of a
    /// [`Scratch`].
    pub mask: Owned,
    /// MetalFX's frame interpolator's depth (R32Float) and motion
    /// (RG16Float, render pixels), from a snapshot ([`encode_split`]).
    pub interpolator_depth: Owned,
    pub interpolator_motion: Owned,
}

impl Scratch {
    pub fn new(
        wm: &Winemetal,
        device: Handle,
        render: [u32; 2],
        out_size: [u32; 2],
    ) -> Option<Scratch> {
        let pixels = u64::from(render[0]) * u64::from(render[1]);
        let rw = texture_usage::SHADER_READ | texture_usage::SHADER_WRITE;
        Some(Scratch {
            render,
            out_size,
            field: Owned(wm.new_buffer(device, pixels * 4, STORAGE_PRIVATE)?.0),
            field_motion: Owned(wm.new_buffer(device, pixels * 8, STORAGE_PRIVATE)?.0),
            at_t: new_texture(wm, device, format::RGBA32_FLOAT, render, rw)?,
            mask: new_texture(wm, device, format::R8_UNORM, out_size, rw)?,
            interpolator_depth: new_texture(wm, device, format::R32_FLOAT, render, rw)?,
            interpolator_motion: new_texture(wm, device, format::RG16_FLOAT, render, rw)?,
        })
    }
}

/// One compute encoder's commands, each encoded as it comes. winemetal
/// keeps a pipeline's threadgroup size for the commands of one call only,
/// so a dispatch goes in one call with its pipeline.
pub(crate) struct Encoder<'a> {
    wm: &'a Winemetal,
    encoder: Handle,
    fence: Handle,
    pso: std::cell::Cell<(Handle, [u64; 2])>,
}

impl<'a> Encoder<'a> {
    /// A compute encoder on `cmdbuf` that waits for `fence` (where not 0).
    ///
    /// # Safety
    /// `cmdbuf` has no encoder open; `fence` is 0 or a live `MTLFence`.
    pub(crate) unsafe fn new(wm: &'a Winemetal, cmdbuf: Handle, fence: Handle) -> Encoder<'a> {
        // SAFETY: by the caller; the encoder is autoreleased into the
        // caller's pool.
        let encoder = unsafe { (wm.MTLCommandBuffer_computeCommandEncoder)(cmdbuf, false) };
        let e = Encoder {
            wm,
            encoder,
            fence,
            pso: std::cell::Cell::new((0, [1, 1])),
        };
        if fence != 0 {
            e.fence_op(compute::WAIT_FOR_FENCE);
        }
        e
    }

    fn command(&self, c: &CmdBase) {
        // SAFETY: an open encoder of ours and commands that live through
        // the call.
        unsafe { (self.wm.MTLComputeCommandEncoder_encodeCommands)(self.encoder, c) };
    }

    fn fence_op(&self, kind: u16) {
        let c = CmdFence {
            base: CmdBase::new(kind),
            fence: self.fence,
        };
        self.command(&c.base);
    }

    /// The pipeline of the dispatches from here (set with each).
    pub(crate) fn pipeline(&self, pso: Handle, group: [u64; 2]) {
        self.pso.set((pso, group));
    }

    pub(crate) fn texture(&self, index: u8, texture: Handle) {
        let c = CmdSetTexture {
            base: CmdBase::new(COMPUTE_SET_TEXTURE),
            texture,
            index,
        };
        self.command(&c.base);
    }

    pub(crate) fn buffer(&self, index: u8, buffer: Handle) {
        let c = CmdSetBuffer {
            base: CmdBase::new(compute::SET_BUFFER),
            buffer,
            offset: 0,
            index,
        };
        self.command(&c.base);
    }

    fn args(&self, args: &Args) {
        self.bytes(std::ptr::from_ref(args).cast(), size_of::<Args>() as u64);
    }

    /// `length` bytes as `buffer(0)`'s contents: a kernel's arguments struct
    /// (MVFG's [`crate::mvfg::MvfgArgs`] and this module's [`Args`] alike).
    pub(crate) fn bytes(&self, ptr: *const std::ffi::c_void, length: u64) {
        let c = CmdSetBytes {
            base: CmdBase::new(SET_BYTES),
            bytes: ConstMemoryPointer { ptr },
            length,
            index: 0,
        };
        self.command(&c.base);
    }

    pub(crate) fn dispatch(&self, threads: [u32; 2]) {
        let (pso, group) = self.pso.get();
        let dispatch = CmdDispatchThreads {
            base: CmdBase::new(COMPUTE_DISPATCH_THREADS),
            size: Size {
                width: u64::from(threads[0].max(1)),
                height: u64::from(threads[1].max(1)),
                depth: 1,
            },
        };
        let mut set = CmdSetPso {
            base: CmdBase::new(compute::SET_PSO),
            pso,
            threadgroup_size: Size {
                width: group[0],
                height: group[1],
                depth: 1,
            },
        };
        set.base.next.ptr = (&raw const dispatch.base).cast();
        self.command(&set.base);
    }

    /// What the dispatches before wrote is seen by those after.
    pub(crate) fn barrier(&self) {
        let c = CmdMemoryBarrier {
            base: CmdBase::new(compute::MEMORY_BARRIER),
            scope: scope::BUFFERS | scope::TEXTURES,
        };
        self.command(&c.base);
    }

    pub(crate) fn end(self) {
        if self.fence != 0 {
            self.fence_op(compute::UPDATE_FENCE);
        }
        // SAFETY: our open encoder, ended once.
        unsafe { (self.wm.MTLCommandEncoder_endEncoding)(self.encoder) };
    }
}

const GROUP: [u64; 2] = [16, 16];

/// An upscaling's depth and motion vectors, snapshotted.
#[derive(Debug, Clone, Copy)]
pub struct Pack {
    pub depth: Handle,
    pub depth_format: u32,
    pub motion: Handle,
    pub snapshot: Handle,
    /// `render`, `src_render`, `motion_scale`, `motion_size` and `flags` are used.
    pub args: Args,
}

/// Encodes [`Pack`] into `cmdbuf`.
///
/// # Safety
/// `cmdbuf` has no encoder open and lives in a pool of the caller's;
/// `fence` is 0 or a live `MTLFence`; the textures are live, the depth and
/// motion readable and at least the render size, the snapshot one of
/// [`new_snapshot`] at the render size.
pub unsafe fn encode_pack(wm: &Winemetal, k: &Kernels, cmdbuf: Handle, fence: Handle, p: &Pack) {
    // SAFETY: by the caller.
    let e = unsafe { Encoder::new(wm, cmdbuf, fence) };
    let pso = if is_depth(p.depth_format) {
        k.pack_depth
    } else {
        k.pack_float
    };
    e.pipeline(pso, GROUP);
    e.texture(0, p.depth);
    e.texture(1, p.motion);
    e.texture(2, p.snapshot);
    e.args(&p.args);
    e.dispatch(p.args.render);
    e.end();
}

/// One in-between picture.
#[derive(Debug, Clone, Copy)]
pub struct Interpolate<'a> {
    pub current: Handle,
    pub previous: Handle,
    /// The current frame's snapshot.
    pub snapshot: Handle,
    /// The previous frame's, if there is one (then [`HAVE_PREVIOUS`] is set).
    pub snapshot_previous: Option<Handle>,
    pub out: Handle,
    pub scratch: &'a Scratch,
    pub args: Args,
}

/// Encodes [`Interpolate`] into `cmdbuf`.
///
/// # Safety
/// As [`encode_pack`]; the pictures and `out` are at `args.out_size` (the
/// pictures readable and samplable, `out` writable, all of one colour
/// format family), the snapshots and the scratch at the render size.
pub unsafe fn encode_interpolate(
    wm: &Winemetal,
    k: &Kernels,
    cmdbuf: Handle,
    fence: Handle,
    i: &Interpolate,
) {
    let s = i.scratch;
    let mut args = i.args;
    args.render = s.render;
    args.out_size = s.out_size;
    let previous_snapshot = i.snapshot_previous.unwrap_or(i.snapshot);
    if i.snapshot_previous.is_some() {
        args.flags |= HAVE_PREVIOUS;
    } else {
        args.flags &= !HAVE_PREVIOUS;
    }
    let render = args.render;
    // SAFETY: by the caller.
    let e = unsafe { Encoder::new(wm, cmdbuf, fence) };
    if args.mode != Mode::Blend as u32 {
        // The motion at `t`.
        e.pipeline(k.clear, [256, 1]);
        e.buffer(1, s.field.0);
        e.args(&args);
        e.dispatch([render[0] * render[1], 1]);
        e.barrier();
        e.pipeline(k.scatter_depth, GROUP);
        e.texture(0, i.snapshot);
        e.dispatch(render);
        e.barrier();
        e.pipeline(k.scatter_motion, GROUP);
        e.buffer(2, s.field_motion.0);
        e.dispatch(render);
        e.barrier();
        e.pipeline(k.fill, GROUP);
        e.texture(1, s.at_t.0);
        e.dispatch(render);
        // The UI mask.
        e.pipeline(k.mask, GROUP);
        e.texture(0, i.current);
        e.texture(1, i.previous);
        e.texture(2, i.snapshot);
        e.texture(3, s.mask.0);
        e.dispatch(args.out_size);
        e.barrier();
    }
    e.pipeline(k.resolve, GROUP);
    e.args(&args);
    e.texture(0, i.current);
    e.texture(1, i.previous);
    e.texture(2, i.snapshot);
    e.texture(3, previous_snapshot);
    e.texture(4, s.at_t.0);
    e.texture(5, s.mask.0);
    e.texture(6, i.out);
    e.dispatch(args.out_size);
    e.end();
}

/// Encodes MetalFX's frame interpolator's inputs from `snapshot` into
/// `scratch` (its `interpolator_depth` and `interpolator_motion`).
///
/// # Safety
/// As [`encode_pack`]; the snapshot and the scratch at the render size.
pub unsafe fn encode_split(
    wm: &Winemetal,
    k: &Kernels,
    cmdbuf: Handle,
    fence: Handle,
    snapshot: Handle,
    scratch: &Scratch,
    args: &Args,
) {
    let mut args = *args;
    args.render = scratch.render;
    args.out_size = scratch.out_size;
    // SAFETY: by the caller.
    let e = unsafe { Encoder::new(wm, cmdbuf, fence) };
    e.pipeline(k.split, GROUP);
    e.args(&args);
    e.texture(0, snapshot);
    e.texture(1, scratch.interpolator_depth.0);
    e.texture(2, scratch.interpolator_motion.0);
    e.dispatch(args.render);
    e.end();
}

/// Encodes `made` (a picture made elsewhere, MetalFX's or MVFG's) into `out`
/// with the UI over it: the mask (from the two pictures and the snapshot),
/// then the current picture wherever it says the title drew over the scene.
/// The mask texture is the caller's (a [`Scratch`]'s, or one of its own).
///
/// # Safety
/// As [`encode_interpolate`]; `made` readable at the pictures' size, `args`
/// carrying the render size and the pictures' size.
#[allow(clippy::too_many_arguments)]
pub unsafe fn encode_ui_over(
    wm: &Winemetal,
    k: &Kernels,
    cmdbuf: Handle,
    fence: Handle,
    current: Handle,
    previous: Handle,
    snapshot: Handle,
    mask: Handle,
    made: Handle,
    out: Handle,
    args: &Args,
) {
    // SAFETY: by the caller.
    let e = unsafe { Encoder::new(wm, cmdbuf, fence) };
    e.pipeline(k.mask, GROUP);
    e.args(args);
    e.texture(0, current);
    e.texture(1, previous);
    e.texture(2, snapshot);
    e.texture(3, mask);
    e.dispatch(args.out_size);
    e.barrier();
    e.pipeline(k.ui_over, GROUP);
    e.texture(0, current);
    e.texture(1, mask);
    e.texture(2, made);
    e.texture(3, out);
    e.dispatch(args.out_size);
    e.end();
}

/// `fx_ssaa_down`'s arguments.
#[repr(C)]
struct SsaaArgs {
    out_size: [u32; 2],
    src_size: [u32; 2],
    gamma: u32,
    pad: u32,
}

/// Encodes the supersampling downsample into `cmdbuf`: the picture `src`
/// (the region `src_size` from its origin) to `dst` (`out_size`, writable)
/// as the exact mean of the area each output pixel covers
/// ([`crate::ssaa::weights`] is the same arithmetic). `gamma`: the values are
/// display-coded and averaged as light ([`crate::ssaa::gamma_coded`]).
///
/// # Safety
/// As [`encode_pack`]; `src` readable and at least `src_size`, `dst`
/// writable and at least `out_size`, of compatible formats.
#[allow(clippy::too_many_arguments)]
pub unsafe fn encode_ssaa_down(
    wm: &Winemetal,
    k: &Kernels,
    cmdbuf: Handle,
    fence: Handle,
    src: Handle,
    dst: Handle,
    src_size: [u32; 2],
    out_size: [u32; 2],
    gamma: bool,
) {
    let a = SsaaArgs {
        out_size,
        src_size,
        gamma: u32::from(gamma),
        pad: 0,
    };
    // SAFETY: by the caller.
    let e = unsafe { Encoder::new(wm, cmdbuf, fence) };
    e.pipeline(k.ssaa_down, GROUP);
    e.bytes(std::ptr::from_ref(&a).cast(), size_of::<SsaaArgs>() as u64);
    e.texture(0, src);
    e.texture(1, dst);
    e.dispatch(out_size);
    e.end();
}

/// `fx_unjitter`'s arguments.
#[repr(C)]
struct UnjitterArgs {
    size: [u32; 2],
    src_size: [u32; 2],
    jitter: [f32; 2],
}

/// Encodes the title's colour `src` (`src_size`, the render region `size`
/// from its origin) resampled at an unjittered grid into `dst` (at least
/// `size`): FidelityFX's jitter, in render pixels, undone ahead of MetalFX's
/// spatial scaler, which does not know it. FidelityFX's convention is that
/// the sample at pixel centre c is of the scene at c - jitter, so each pixel
/// takes the colour at c + jitter (Catmull-Rom within the four nearest
/// texels, which keeps the edges the scaler then finds).
///
/// # Safety
/// As [`encode_pack`]; `src` readable, `dst` writable, of compatible
/// formats.
#[allow(clippy::too_many_arguments)]
pub unsafe fn encode_unjitter(
    wm: &Winemetal,
    k: &Kernels,
    cmdbuf: Handle,
    fence: Handle,
    src: Handle,
    dst: Handle,
    size: [u32; 2],
    src_size: [u32; 2],
    jitter: [f32; 2],
) {
    let a = UnjitterArgs {
        size,
        src_size,
        jitter,
    };
    // SAFETY: by the caller.
    let e = unsafe { Encoder::new(wm, cmdbuf, fence) };
    e.pipeline(k.unjitter, GROUP);
    let c = CmdSetBytes {
        base: CmdBase::new(SET_BYTES),
        bytes: ConstMemoryPointer {
            ptr: std::ptr::from_ref(&a).cast(),
        },
        length: size_of::<UnjitterArgs>() as u64,
        index: 0,
    };
    e.command(&c.base);
    e.texture(0, src);
    e.texture(1, dst);
    e.dispatch(size);
    e.end();
}
