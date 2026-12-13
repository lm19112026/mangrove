//! MVFG's encoders (`src/mvfg_msl.rs`, compiled by `build.rs` into
//! `mvfg.metallib`): the layer's own frame generation from the title's motion
//! vectors and depth — the generator larp's `mvfg` records, ported to the
//! snapshots the upscaling hands the layer ([`crate::framegen::encode_pack`]).
//!
//! It needs neither vendor's runtime, so it runs on any card, and it
//! generates one, two or three frames to each of the title's (2x to 4x,
//! [`MOST`]). B's texels are carried to the time being generated (the nearest
//! wins a place), the gaps that leaves get their motion from a six-level
//! pyramid checked against A's own motion, and each pixel of the generated
//! frame is taken from A and B where both see it, from the one that does where
//! only one does, and from the same place in both where the title's motion
//! does not describe what is shown.
//!
//! One generation is [`encode_generate`]: every pass a dispatch of one
//! compute encoder with its pipeline and arguments (as larp records its
//! passes on one list), a memory barrier between them — prep once, then per
//! generated frame clear, keys, scatter, the pyramid down and up, and the
//! resolve. The UI over a generated frame is [`crate::framegen::encode_ui_over`]
//! (the mask of the two pictures and the snapshot), as with the interpolator's.
//!
//! The inputs are the snapshots: per render pixel, the motion in UV units
//! after the title's scale (so the vectors' scale to render pixels is the
//! render size) and the nearness (the title's depth order already folded in,
//! so it is the `rz` the kernels compare). larp's `Frame` carries the raw
//! depth and vectors with their own scale and inversion; here the snapshot
//! carries all of it, and [`MvfgArgs`] needs no such fields.

use std::ffi::c_void;

use crate::framegen::Encoder;
use crate::{Handle, Winemetal};

/// The kernels' MSL source, as `build.rs` wrote it.
static SOURCE: &str = concat!(include_str!(concat!(env!("OUT_DIR"), "/mvfg.metal")), "\0");

#[cfg(mangrove_mvfg_kernel)]
static KERNELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mvfg.metallib"));

/// The most frames generated to one of the title's (larp's `MOST`).
pub const MOST: usize = 3;

/// The threadgroup of every pass (larp's `[numthreads(8, 8, 1)]`).
const GROUP: [u64; 2] = [8, 8];

/// `MvfgArgs` in the kernels: larp's `Constants`, less `vscale`/`vscale_a`
/// (the snapshots' vectors scale to render pixels by the render size) and
/// `depth_inverted` (the pack folds the title's depth order in).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MvfgArgs {
    /// The size of B's motion and depth in use (render pixels).
    pub rsz: [u32; 2],
    /// A's.
    pub rsz_a: [u32; 2],
    /// The picture's size.
    pub osz: [u32; 2],
    /// This generated frame's time, 0 (A) to 1 (B); set per generated frame.
    pub t: f32,
    /// The passes down and up: the finer level of the two; set per pass.
    pub level: u32,
    /// [`F_HDR`] and the rule flags.
    pub flags: u32,
    /// The near and far plane distances (the kernels turn the nearness into
    /// meters with them).
    pub nearp: f32,
    pub farp: f32,
    pub pad0: u32,
}

const _: () = assert!(size_of::<MvfgArgs>() == 48);

/// The picture is linear HDR, not display-encoded (larp's `F_HDR`): the
/// resolve works on it in PQ, in 8-bit units.
pub const F_HDR: u32 = 2;
/// No history (first frame, reset): the generated frame is B (larp's).
pub const F_SHOW_B: u32 = 4;
/// The rule flags `MANGROVE_MVFG_OFF` turns off for comparing (larp's):
/// nogap, noedge, noshade, nocore, noboth, mvflip, nofringe.
pub const RULE_FLAGS: u32 = 8 | 16 | 32 | 64 | 128 | 256 | 0x8000_0000;

/// The eight passes' pipelines on one device.
pub struct MvfgKernels {
    prep: Handle,
    clear: Handle,
    keys: Handle,
    scatter: Handle,
    down: Handle,
    up: Handle,
    resolve: Handle,
    interface: Handle,
}

impl MvfgKernels {
    /// The pipelines on `device`, made once (a Mac has one GPU); why not
    /// where the kernels were not built or Metal refused them.
    pub fn get(wm: &Winemetal, device: Handle) -> Result<&'static MvfgKernels, String> {
        static MADE: std::sync::OnceLock<Result<MvfgKernels, String>> = std::sync::OnceLock::new();
        MADE.get_or_init(|| Self::make(wm, device))
            .as_ref()
            .map_err(Clone::clone)
    }

    fn library(wm: &Winemetal, device: Handle) -> Result<Handle, String> {
        let from_source = std::env::var("MANGROVE_D3D12_KERNELS").is_ok_and(|v| v == "source");
        #[cfg(mangrove_mvfg_kernel)]
        if !from_source {
            return wm.library(device, KERNELS).map_err(str::to_owned);
        }
        let _ = (wm, from_source);
        let msc = crate::Msc::get()
            .ok_or_else(|| "no mangrovemsc to compile MVFG's Metal kernels".to_owned())?;
        let source = std::ffi::CStr::from_bytes_with_nul(SOURCE.as_bytes())
            .map_err(|_| "a NUL inside MVFG's Metal source".to_owned())?;
        msc.library_from_source(device, source)
    }

    fn make(wm: &Winemetal, device: Handle) -> Result<MvfgKernels, String> {
        let library = Self::library(wm, device)?;
        let pso = |name: &std::ffi::CStr| {
            wm.compute_pipeline_in(device, library, name)
                .map_err(|e| format!("{}: {e}", name.to_string_lossy()))
        };
        let made = (|| {
            Ok(MvfgKernels {
                prep: pso(c"mvfg_prep")?,
                clear: pso(c"mvfg_clear")?,
                keys: pso(c"mvfg_keys")?,
                scatter: pso(c"mvfg_scatter")?,
                down: pso(c"mvfg_down")?,
                up: pso(c"mvfg_up")?,
                resolve: pso(c"mvfg_resolve")?,
                interface: pso(c"mvfg_interface")?,
            })
        })();
        // SAFETY: `library` was retained by `Winemetal::library` or
        // `Msc::library_from_source`; each created pipeline keeps what it needs.
        unsafe { (wm.NSObject_release)(library) };
        made
    }
}

/// One generation: `count` frames between the frame before (A) and `frame_b`
/// (B), at even steps.
pub struct Generate<'a> {
    /// The pictures: A the older, B the newer (both at `osz`, readable and
    /// samplable).
    pub frame_a: Handle,
    pub frame_b: Handle,
    /// The snapshots: B's and A's (at `rsz` and `rsz_a`, RGBA32Float: the
    /// motion in UV units, the nearness).
    pub snap_b: Handle,
    pub snap_a: Handle,
    /// The generator's own textures: the dilated motion (RGBA32Float at
    /// `rsz`), the scatter keys (`rsz` pixels of `u32`), the seven pyramid
    /// levels (RGBA32Float, [`Generate::level_size`] each).
    pub dilated: Handle,
    pub keys: Handle,
    pub levels: &'a [Handle; 7],
    /// One output per generated frame (`count` entries), resolved in order
    /// (larp's `Frame::outputs`).
    pub out: &'a [Handle],
    /// `rsz`, `rsz_a`, `osz`, the flags and the plane distances; `t` and
    /// `level` are set per generated frame and per pass.
    pub base: MvfgArgs,
    pub level_size: &'a [[u32; 2]; 7],
    /// 1 to [`MOST`], the frames generated to one of the title's.
    pub count: usize,
    /// No history (first frame, reset): the generated frames are B's.
    pub show_b: bool,
}

/// Encodes [`Generate`] into `cmdbuf`: one compute encoder, every pass a
/// dispatch with its pipeline and arguments, a memory barrier between them.
/// The bindings are the module's one layout, set once; each dispatch sets
/// its own pipeline and arguments, as larp's root signature and descriptor
/// table do for one generated frame.
///
/// # Safety
/// `cmdbuf` has no encoder open and lives in a pool of the caller's; `fence`
/// is 0 or a live `MTLFence`; the pictures and the snapshots are live and
/// readable, each of `out`'s `count` entries writable in turn, the
/// generator's textures live (the keys buffer at least `rsz` pixels, the
/// levels at their sizes); `count` 1 to [`MOST`].
pub unsafe fn encode_generate(
    wm: &Winemetal,
    k: &MvfgKernels,
    cmdbuf: Handle,
    fence: Handle,
    g: &Generate,
) {
    // SAFETY: by the caller.
    let e = unsafe { Encoder::new(wm, cmdbuf, fence) };
    let args = |e: &Encoder, c: &MvfgArgs| {
        e.bytes(
            std::ptr::from_ref(c).cast::<c_void>(),
            size_of::<MvfgArgs>() as u64,
        )
    };
    e.buffer(1, g.keys);
    e.texture(0, g.frame_a);
    e.texture(1, g.frame_b);
    e.texture(2, g.snap_b);
    e.texture(3, g.snap_a);
    e.texture(4, g.dilated);
    for (l, level) in g.levels.iter().enumerate() {
        e.texture(5 + l as u8, *level);
    }
    let mut base = g.base;
    if !g.show_b {
        // Prep: B's motion dilated by nearest depth, once before the frames
        // (larp records it the same).
        base.t = 0.5;
        base.level = 0;
        e.pipeline(k.prep, GROUP);
        args(&e, &base);
        e.dispatch(g.base.rsz);
        e.barrier();
    }
    for frame in 0..g.count {
        let mut c = base;
        c.t = (frame + 1) as f32 / (g.count + 1) as f32;
        if !g.show_b {
            e.pipeline(k.clear, GROUP);
            args(&e, &c);
            e.dispatch(g.base.rsz);
            e.barrier();
            e.pipeline(k.keys, GROUP);
            args(&e, &c);
            e.dispatch(g.base.rsz);
            e.barrier();
            e.pipeline(k.scatter, GROUP);
            args(&e, &c);
            e.dispatch(g.base.rsz);
            e.barrier();
            for l in 0..6 {
                c.level = l as u32;
                e.pipeline(k.down, GROUP);
                args(&e, &c);
                e.dispatch(g.level_size[l + 1]);
                e.barrier();
            }
            for l in (0..6).rev() {
                c.level = l as u32;
                e.pipeline(k.up, GROUP);
                args(&e, &c);
                e.dispatch(g.level_size[l]);
                e.barrier();
            }
            c.level = 0;
        }
        // Each generated frame resolves into its own output (larp's
        // per-frame descriptor table); the binding goes with the dispatch.
        e.texture(12, g.out[frame]);
        e.pipeline(k.resolve, GROUP);
        args(&e, &c);
        e.dispatch(g.base.osz);
        e.barrier();
    }
    e.end();
}

/// The title's interface put back over a generated frame (larp's PASS 7;
/// `crate::mvfg`'s present does not wire it — the UI composite over every
/// generated frame does that work). `picture` the title's, `hudless` the
/// same before its interface was drawn, `out` the generated frame (read and
/// written), of `size`.
///
/// # Safety
/// As [`crate::framegen::encode_pack`]; the pictures readable and `out`
/// writable, of one size and format family.
#[allow(clippy::too_many_arguments)]
pub unsafe fn encode_interface(
    wm: &Winemetal,
    k: &MvfgKernels,
    cmdbuf: Handle,
    fence: Handle,
    picture: Handle,
    hudless: Handle,
    out: Handle,
    size: [u32; 2],
    args: &MvfgArgs,
) {
    // SAFETY: by the caller.
    let e = unsafe { Encoder::new(wm, cmdbuf, fence) };
    e.texture(0, picture);
    e.texture(1, hudless);
    e.texture(12, out);
    e.pipeline(k.interface, GROUP);
    e.bytes(
        std::ptr::from_ref(args).cast::<c_void>(),
        size_of::<MvfgArgs>() as u64,
    );
    e.dispatch(size);
    e.end();
}
