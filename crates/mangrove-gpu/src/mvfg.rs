//! MVFG frame generation presenter state (`MANGROVE_MVFG=1`) on the native
//! Metal host (`--host metal`): the layer's own frame generation from the
//! title's motion vectors and depth (larp's `mvfg`), beside the MetalFX
//! interpolator's.
//!
//! Takes the same packed depth + motion snapshots `fidelityfx::ffxDispatch`
//! hands the interpolator (`crate::external::take_latest_framegen_snapshot`),
//! generates one to three frames to each of the title's with
//! [`mangrove_metal::mvfg::encode_generate`] (neither vendor's runtime),
//! composites the title's UI over each with the interpolator's mask passes
//! ([`mangrove_metal::framegen::encode_ui_over`]), and paces presentation
//! with the interpolator's [`FramePacer`].
//!
//! It needs neither vendor's runtime, so it runs wherever the Metal host
//! runs, and it is checked first: with both `MANGROVE_MVFG` and
//! `MANGROVE_FRAMEGEN` set, MVFG's generation takes the pair.

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use mangrove_metal::framegen::{self, Args as FgArgs, DEPTH_INVERTED, Kernels, Owned, format};
use mangrove_metal::mvfg::{self, F_HDR, F_SHOW_B, Generate, MOST, MvfgArgs, MvfgKernels};
use mangrove_metal::{Handle, STORAGE_PRIVATE, Winemetal, texture_usage};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::external::{self, FrameGenSnapshot};
use crate::framegen::{FramePacer, History, Viewport, create_texture};

/// The frames generated to one of the title's (`MANGROVE_MVFG_FRAMES`, 1 to
/// [`MOST`], default 1 = 2x).
pub(crate) fn count() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        let asked = std::env::var("MANGROVE_MVFG_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse().ok());
        match asked {
            Some(n) if (1..=MOST).contains(&n) => n,
            Some(n) => {
                tracing::warn!(
                    frames = n,
                    "MANGROVE_MVFG_FRAMES outside 1..={MOST}, clamped"
                );
                n.clamp(1, MOST)
            }
            None => 1,
        }
    })
}

/// The rules turned off for comparing, as the kernels' flag bits
/// (`MANGROVE_MVFG_OFF`, names separated by commas; larp's `LARP_MVFG_OFF`).
fn off_flags() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        let Ok(list) = std::env::var("MANGROVE_MVFG_OFF") else {
            return 0;
        };
        let mut flags = 0;
        for name in list.split(',').map(str::trim) {
            flags |= match name {
                "nogap" => 8,
                "noedge" => 16,
                "noshade" => 32,
                "nocore" => 64,
                "noboth" => 128,
                "mvflip" => 256,
                "nofringe" => 0x8000_0000,
                _ => 0,
            };
        }
        if flags != 0 {
            tracing::info!(
                flags = format_args!("{flags:#x}"),
                "MVFG frame generation: rules off by MANGROVE_MVFG_OFF={list}"
            );
        }
        flags
    })
}

/// The generator's own textures for one `(render, out, format)`: the dilated
/// motion, the scatter keys, the seven pyramid levels and the UI mask, made
/// when the first generation needs them and again whenever the sizes change.
/// Held by an `Arc` so a generation queued for the old sizes keeps its
/// textures while a new context is made.
struct MvfgContext {
    render: [u32; 2],
    out_size: [u32; 2],
    color_fmt: u32,
    /// The dilated motion (a picture's float format at the render size).
    dilated: Owned,
    /// The scatter keys (`rsz` pixels of `u32`).
    keys: Owned,
    /// The pyramid: the render size and six halvings of it.
    levels: [Owned; 7],
    level_size: [[u32; 2]; 7],
    /// The UI mask (R8 at the pictures' size), `encode_ui_over`'s.
    mask: Owned,
    /// The raw generated pictures, one per generated frame (larp's
    /// `Frame::outputs`); the UI is composited over them into the
    /// presenter's presented pictures.
    made: Vec<Owned>,
}

/// The frames generated now: the in-game menu's value, never above the
/// start's [`count`] (the swap chain's buffers were made for that many).
pub(crate) fn count_live() -> usize {
    let menu = mangrove_core::overlay::registry().get(mangrove_core::overlay::Id::MvfgFrames);
    (menu.max(1) as usize).min(count())
}

/// Per-presenter MVFG state held by `host::Presenter`.
pub(crate) struct MvfgPresenter {
    /// The interpolator's kernels: the mask and the UI composite over a
    /// generated frame.
    kernels: &'static Kernels,
    mvfg_kernels: &'static MvfgKernels,
    wm: &'static Winemetal,
    device: Handle,
    count: usize,
    /// Copy of the last real presented frame (`COPY_DEST` between frames).
    prev_picture: Option<(ID3D12Resource, u32, u32, DXGI_FORMAT)>,
    /// The pictures `encode_ui_over` writes (`UNORDERED_ACCESS` between
    /// frames), one per generated frame.
    gen_out: Option<Vec<(ID3D12Resource, u32, u32, DXGI_FORMAT)>>,
    pipeline: Option<Arc<MvfgContext>>,
    /// Whether a generation ran at the current context (a first generation
    /// after it has no frame before and shows B).
    primed: bool,
    /// The frame before's snapshot: holding its `Arc` keeps the pool's slot
    /// from being reused while a generation reads it, and it is the A side's
    /// motion and nearness.
    prev_snap: Option<FrameGenSnapshot>,
    history: History,
    pacer: FramePacer,
}

impl MvfgPresenter {
    /// Initializes MVFG frame generation for `device` (`MTLDevice` handle),
    /// logging the reason if the kernels are unavailable.
    pub(crate) fn new(device: Handle) -> Result<Self, String> {
        let wm = Winemetal::get().ok_or("winemetal.dll unavailable")?;
        let kernels = Kernels::get(wm, device)?;
        let mvfg_kernels = MvfgKernels::get(wm, device)?;
        let count = count();
        if external::framegen_enabled() {
            static SAID: OnceLock<()> = OnceLock::new();
            if SAID.set(()).is_ok() {
                tracing::info!(
                    "MANGROVE_MVFG and MANGROVE_FRAMEGEN both set: MVFG's own generation takes the pair"
                );
            }
        }
        tracing::info!(
            count,
            "MVFG frame generation ready (the layer's own, no vendor runtime)"
        );
        Ok(Self {
            kernels,
            mvfg_kernels,
            wm,
            device,
            count,
            prev_picture: None,
            gen_out: None,
            pipeline: None,
            primed: false,
            prev_snap: None,
            history: History::default(),
            pacer: FramePacer::new(),
        })
    }

    /// Ensures `prev_picture` (in `COPY_DEST`) and the presented pictures
    /// (in `UNORDERED_ACCESS`, one per generated frame) match the active
    /// picture, before composition.
    pub(crate) fn ensure_surfaces(
        &mut self,
        device: &ID3D12Device,
        viewport: Viewport,
    ) -> Option<(ID3D12Resource, Vec<ID3D12Resource>)> {
        // The menu may have changed how many are generated.
        self.count = count_live();
        if self.history.update(viewport) {
            self.reset_pacing();
        }
        let [width, height] = viewport.active_size();
        let format = viewport.picture.3;
        let prev_ok = self
            .prev_picture
            .as_ref()
            .is_some_and(|&(_, w, h, f)| (w, h, f) == (width, height, format));
        if !prev_ok {
            let tex = create_texture(
                device,
                width,
                height,
                format,
                D3D12_RESOURCE_FLAG_NONE,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )
            .ok()?;
            self.prev_picture = Some((tex, width, height, format));
        }
        let gen_ok = self.gen_out.as_ref().is_some_and(|v| {
            v.len() == self.count
                && v.iter()
                    .all(|&(_, w, h, f)| (w, h, f) == (width, height, format))
        });
        if !gen_ok {
            let mut made = Vec::with_capacity(self.count);
            for _ in 0..self.count {
                let tex = create_texture(
                    device,
                    width,
                    height,
                    format,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
                .ok()?;
                made.push((tex, width, height, format));
            }
            self.gen_out = Some(made);
        }
        Some((
            self.prev_picture.as_ref()?.0.clone(),
            self.gen_out
                .as_ref()?
                .iter()
                .map(|(t, _, _, _)| t.clone())
                .collect(),
        ))
    }

    /// Whether a previous valid frame is stored in `prev_picture`.
    pub(crate) fn has_prev(&self) -> bool {
        self.history.valid
    }

    /// Records the pure render-work time before presenting generated + real
    /// frames, excluding swap-chain `Present()` waits.
    pub(crate) fn note_frame_ready(&mut self) {
        self.pacer.note_frame_ready(Instant::now());
    }

    /// Clears collected work-time samples and marks the generation for reset
    /// when it is skipped (menus, transitions, resets, or surface
    /// recreation).
    pub(crate) fn reset_pacing(&mut self) {
        self.history.valid = false;
        self.prev_snap = None;
        self.pacer.reset_window();
        self.primed = false;
    }

    /// Marks `prev_picture` as populated and records when the real frame's
    /// `Present()` returned.
    pub(crate) fn mark_real_presented(&mut self) {
        self.history.valid = true;
        self.pacer.mark_present_finished(Instant::now());
    }

    /// The hold for each picture after the first generated one: the tuned
    /// half-frame ratio for a pair, an even split beyond it.
    pub(crate) fn picture_pace_secs(&self) -> f64 {
        self.pacer.picture_pace_secs(self.count)
    }

    /// Records `encode_generate` -> `encode_ui_over` for every generated
    /// frame into `list` via `MangroveMetalRecord`. Returns `true` if
    /// recorded; the frame before's snapshot is kept only then.
    pub(crate) fn record_generate(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        current: &ID3D12Resource,
        previous: &ID3D12Resource,
        gen_out: &[ID3D12Resource],
        snap: FrameGenSnapshot,
    ) -> bool {
        let Some(curr_mt) = external::metal_texture(current) else {
            return false;
        };
        let Some(prev_mt) = external::metal_texture(previous) else {
            return false;
        };
        let mut out_mtl = Vec::with_capacity(gen_out.len());
        for out in gen_out {
            let Some(mt) = external::metal_texture(out) else {
                return false;
            };
            out_mtl.push(mt.texture);
            if mt.pixel_format != curr_mt.pixel_format {
                return false;
            }
        }
        let color_fmt = curr_mt.pixel_format;
        if prev_mt.pixel_format != color_fmt {
            return false;
        }
        let Some(viewport) = self.history.viewport else {
            return false;
        };
        let out_size = viewport.active_size();
        let render = snap.render;

        let need_rebuild = !self.pipeline.as_ref().is_some_and(|p| {
            p.render == render
                && p.out_size == out_size
                && p.color_fmt == color_fmt
                && p.made.len() == self.count
        });
        if need_rebuild {
            let Some(context) = self.make_context(render, out_size, color_fmt) else {
                tracing::warn!(
                    ?render,
                    ?out_size,
                    color_fmt,
                    "MVFG: failed to allocate the generation's textures"
                );
                return false;
            };
            tracing::info!(
                ?render,
                ?out_size,
                color_fmt,
                count = self.count,
                "MVFG: generation context created"
            );
            self.primed = false;
            self.pipeline = Some(Arc::new(context));
        }
        let Some(context) = self.pipeline.clone() else {
            return false;
        };

        // The frame before: its snapshot unless there is none of its size,
        // this is a reset, or no generation ran at this context yet (its
        // picture then is not the frame before either).
        let a_valid = self.primed
            && !snap.reset
            && self.prev_snap.as_ref().is_some_and(|s| s.render == render);
        self.primed = true;
        let show_b = !a_valid;
        let (snap_a, rsz_a) = match self.prev_snap.as_ref().filter(|_| a_valid) {
            Some(s) => (s.snapshot.clone(), s.render),
            None => (snap.snapshot.clone(), render),
        };

        let (near, far) =
            if snap.near.is_finite() && snap.far.is_finite() && snap.near > 0.0 && snap.far > 0.0 {
                (snap.near.min(snap.far), snap.near.max(snap.far))
            } else {
                (0.1, 1000.0)
            };
        let base = MvfgArgs {
            rsz: [render[0].max(1), render[1].max(1)],
            rsz_a: [rsz_a[0].max(1), rsz_a[1].max(1)],
            osz: out_size,
            // The generator sets this per generated frame (and the prep pass
            // at 0.5); the value here is never read.
            t: 0.5,
            level: 0,
            flags: off_flags()
                | if color_fmt == format::RGBA16_FLOAT {
                    F_HDR
                } else {
                    0
                }
                | if show_b { F_SHOW_B } else { 0 },
            nearp: near,
            farp: far,
            pad0: 0,
        };
        let mut fg_args = FgArgs::new(render, out_size);
        fg_args.flags = if snap.depth_reversed {
            DEPTH_INVERTED
        } else {
            0
        };

        let mut keep = vec![current.clone(), previous.clone()];
        keep.extend(gen_out.iter().cloned());
        let work_box = Box::new(MvfgWork {
            wm: self.wm,
            kernels: self.kernels,
            mvfg_kernels: self.mvfg_kernels,
            context,
            snapshot: snap.snapshot.clone(),
            prev_snapshot: snap_a,
            _keep: keep,
            curr_mtl: curr_mt.texture,
            prev_mtl: prev_mt.texture,
            out_mtl,
            base,
            fg_args,
            count: self.count,
        });
        let work = mangrove_metal::external::Work {
            run: run_mvfg,
            release: release_mvfg,
            ctx: Box::into_raw(work_box).cast::<c_void>(),
            label: c"MVFG".as_ptr(),
        };
        let recorded = external::metal_record(list, &work);
        if recorded {
            self.prev_snap = Some(snap);
        }
        recorded
    }

    /// The generator's textures for `(render, out_size, color_fmt)`: the
    /// dilated motion and the pyramid at the render size (larp's context),
    /// the UI mask and the raw generated pictures at the pictures'.
    fn make_context(
        &self,
        render: [u32; 2],
        out_size: [u32; 2],
        color_fmt: u32,
    ) -> Option<MvfgContext> {
        let rw = texture_usage::SHADER_READ | texture_usage::SHADER_WRITE;
        let pixels = u64::from(render[0]) * u64::from(render[1]);
        let dilated =
            framegen::new_texture(self.wm, self.device, format::RGBA16_FLOAT, render, rw)?;
        let keys = Owned(
            self.wm
                .new_buffer(self.device, pixels * 4, STORAGE_PRIVATE)?
                .0,
        );
        let mut levels = Vec::with_capacity(7);
        let mut level_size = Vec::with_capacity(7);
        let mut s = render;
        for l in 0..7 {
            if l > 0 {
                s = [s[0].div_ceil(2).max(1), s[1].div_ceil(2).max(1)];
            }
            levels.push(framegen::new_texture(
                self.wm,
                self.device,
                format::RGBA16_FLOAT,
                s,
                rw,
            )?);
            level_size.push(s);
        }
        let mask = framegen::new_texture(self.wm, self.device, format::R8_UNORM, out_size, rw)?;
        let mut made = Vec::with_capacity(self.count);
        for _ in 0..self.count {
            made.push(framegen::new_texture(
                self.wm,
                self.device,
                color_fmt,
                out_size,
                rw,
            )?);
        }
        Some(MvfgContext {
            render,
            out_size,
            color_fmt,
            dilated,
            keys,
            levels: levels.try_into().ok()?,
            level_size: level_size.try_into().ok()?,
            mask,
            made,
        })
    }
}

/// One generation's recorded work, kept until its command list has run.
struct MvfgWork {
    wm: &'static Winemetal,
    kernels: &'static Kernels,
    mvfg_kernels: &'static MvfgKernels,
    context: Arc<MvfgContext>,
    snapshot: Arc<Owned>,
    prev_snapshot: Arc<Owned>,
    _keep: Vec<ID3D12Resource>,
    curr_mtl: Handle,
    prev_mtl: Handle,
    out_mtl: Vec<Handle>,
    base: MvfgArgs,
    fg_args: FgArgs,
    count: usize,
}

unsafe extern "system" fn run_mvfg(ctx: *mut c_void, cmdbuf: Handle, fence: Handle) {
    // SAFETY: live `Box<MvfgWork>` until `release_mvfg`.
    let w = unsafe { &*ctx.cast::<MvfgWork>() };
    // SAFETY: `cmdbuf` has no open encoder, `fence` orders encoders, and
    // `_keep` / the `Arc`s keep all textures alive.
    unsafe {
        let levels: [Handle; 7] = std::array::from_fn(|l| w.context.levels[l].0);
        let made: Vec<Handle> = w.context.made.iter().map(|o| o.0).collect();
        mvfg::encode_generate(
            w.wm,
            w.mvfg_kernels,
            cmdbuf,
            fence,
            &Generate {
                frame_a: w.prev_mtl,
                frame_b: w.curr_mtl,
                snap_b: w.snapshot.0,
                snap_a: w.prev_snapshot.0,
                dilated: w.context.dilated.0,
                keys: w.context.keys.0,
                levels: &levels,
                out: &made,
                base: w.base,
                level_size: &w.context.level_size,
                count: w.count,
                show_b: (w.base.flags & F_SHOW_B) != 0,
            },
        );
        // The title's UI over every generated frame, as with the
        // interpolator's: the mask of the two pictures and the snapshot,
        // then the current picture wherever the title drew over the scene.
        for (made_k, out_k) in made.iter().zip(&w.out_mtl) {
            framegen::encode_ui_over(
                w.wm,
                w.kernels,
                cmdbuf,
                fence,
                w.curr_mtl,
                w.prev_mtl,
                w.snapshot.0,
                w.context.mask.0,
                *made_k,
                *out_k,
                &w.fg_args,
            );
        }
    }
}

unsafe extern "system" fn release_mvfg(ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: matches `Box::into_raw` in `record_generate`.
        drop(unsafe { Box::from_raw(ctx.cast::<MvfgWork>()) });
    }
}
