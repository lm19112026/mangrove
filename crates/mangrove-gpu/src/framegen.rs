//! MetalFX Frame Generation presenter state (`MANGROVE_FRAMEGEN=1`) on the
//! native Metal host (`--host metal`).
//!
//! Takes packed depth + motion snapshots handed off by `fidelityfx::ffxDispatch`
//! (`crate::external::take_latest_framegen_snapshot`), splits them into
//! `MTLFXFrameInterpolator` inputs via `mangrove_metal::framegen::encode_split`,
//! generates an in-between frame via `mangrovefx` (`interpolator::Client::encode`),
//! composites crisp UI pixels over it (`framegen::encode_ui_over`), and paces
//! presentation with `MangrovePresentPace`.

use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

use mangrove_metal::framegen::{
    self, Args as FgArgs, DEPTH_INVERTED, Kernels, Owned, Scratch, format,
};
use mangrove_metal::interpolator::{Client, Create, Encode};
use mangrove_metal::{Handle, Winemetal, texture_usage};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_SAMPLE_DESC};

use crate::external::{self, FrameGenSnapshot};

/// RAII wrapper for a `mangrovefx` `MTLFXFrameInterpolator` handle.
struct OwnedInterpolator {
    client: &'static Client,
    handle: Handle,
}

impl Drop for OwnedInterpolator {
    fn drop(&mut self) {
        if self.handle != 0 {
            self.client.release(self.handle);
        }
    }
}

// SAFETY: MetalFX interpolator handles are Objective-C objects usable across threads.
unsafe impl Send for OwnedInterpolator {}
// SAFETY: as above.
unsafe impl Sync for OwnedInterpolator {}

/// Cached `MTLFXFrameInterpolator` + scratch textures for one `(render, out, format)`.
struct Pipeline {
    render: [u32; 2],
    out_size: [u32; 2],
    color_fmt: u32,
    interpolator: Arc<OwnedInterpolator>,
    scratch: Arc<Scratch>,
    made: Arc<Owned>,
    primed: bool,
}

/// Tracks real inter-frame render work time (excluding `Present()` waits) to
/// compute the half-frame pacing delay for the real picture of a FrameGen pair.
///
/// Using a short sliding median of pure work time (measured from the end of
/// the previous `Present` to just before the next pair's first `Present`)
/// avoids two failure modes of wall-clock EMA pacing:
/// - **Feedback ratchet**: `Present()` waits on `CAMetalLayer.nextDrawable()`
///   never feed back into the interval estimate.
/// - **Compile spikes**: a one- or two-frame pipeline compilation hitch does
///   not inflate the median or stall subsequent fast frames.
pub(crate) struct FramePacer {
    recent_work: [f64; Self::WINDOW],
    len: usize,
    next: usize,
    last_present_end: Option<Instant>,
}

impl FramePacer {
    const WINDOW: usize = 5;
    /// Fraction of the median render-work interval to hold the interpolated
    /// frame on screen before showing the real frame. Slightly below `0.5` to
    /// absorb display refresh quantization (`presentDrawable:afterMinimumDuration:`
    /// rounds up to the next vsync) without exhausting the swap chain's drawables.
    const HALF_FRAME_RATIO: f64 = 0.45;
    const MIN_PACE_SECS: f64 = 0.004;
    const MAX_PACE_SECS: f64 = 0.25;
    const DEFAULT_WORK_SECS: f64 = 1.0 / 30.0;

    pub(crate) fn new() -> Self {
        Self {
            recent_work: [0.0; Self::WINDOW],
            len: 0,
            next: 0,
            last_present_end: None,
        }
    }

    /// Clears collected work-time samples across resize, menu/world
    /// transitions, or interpolation resets while keeping `last_present_end`.
    pub(crate) fn reset_window(&mut self) {
        self.len = 0;
        self.next = 0;
    }

    /// Records the pure work time elapsed since the end of the previous
    /// real-frame `Present()`, before the current pair's `Present()` calls.
    pub(crate) fn note_frame_ready(&mut self, now: Instant) {
        if let Some(prev_end) = self.last_present_end {
            let dt = now.saturating_duration_since(prev_end).as_secs_f64();
            self.push_work_sample(dt);
        }
    }

    /// Records when the real frame's `Present()` returned so the next frame's
    /// work time excludes all swap-chain / CoreAnimation wait time.
    pub(crate) fn mark_present_finished(&mut self, now: Instant) {
        self.last_present_end = Some(now);
    }

    fn push_work_sample(&mut self, dt: f64) {
        if dt.is_finite() && (0.001..=2.0).contains(&dt) {
            self.recent_work[self.next] = dt;
            self.next = (self.next + 1) % Self::WINDOW;
            self.len = (self.len + 1).min(Self::WINDOW);
        }
    }

    fn median_work_secs(&self) -> f64 {
        if self.len == 0 {
            return Self::DEFAULT_WORK_SECS;
        }
        let mut sorted = [0.0; Self::WINDOW];
        sorted[..self.len].copy_from_slice(&self.recent_work[..self.len]);
        sorted[..self.len].sort_by(f64::total_cmp);
        sorted[(self.len - 1) / 2]
    }

    fn half_frame_pace_secs(&self) -> f64 {
        (self.median_work_secs() * Self::HALF_FRAME_RATIO)
            .clamp(Self::MIN_PACE_SECS, Self::MAX_PACE_SECS)
    }

    /// The hold for each picture after the first generated one: the tuned
    /// half-frame ratio for a generated/real pair, an even split of the
    /// median work across the `count` pictures beyond the first for more
    /// generated frames than one.
    pub(crate) fn picture_pace_secs(&self, count: usize) -> f64 {
        if count <= 1 {
            return self.half_frame_pace_secs();
        }
        (self.median_work_secs() / count as f64).clamp(Self::MIN_PACE_SECS, Self::MAX_PACE_SECS)
    }
}

/// The dimensions of the active picture and the presentation context it
/// belongs to. HDR/SDR alternate planes may use the same format.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Viewport {
    pub(crate) picture: (u32, u32, i32, DXGI_FORMAT),
    pub(crate) canvas: (u32, u32, DXGI_FORMAT),
    pub(crate) render: Option<[u32; 2]>,
    pub(crate) sdr_alternate: Option<usize>,
}

impl Viewport {
    pub(crate) fn active_size(self) -> [u32; 2] {
        [self.picture.0, self.picture.1]
    }
}

#[derive(Default)]
pub(crate) struct History {
    pub(crate) viewport: Option<Viewport>,
    pub(crate) valid: bool,
}

impl History {
    pub(crate) fn update(&mut self, viewport: Viewport) -> bool {
        if self.viewport.replace(viewport) == Some(viewport) {
            return false;
        }
        self.valid = false;
        true
    }
}

/// Per-presenter MetalFX Frame Generation state held by `host::Presenter`.
pub(crate) struct FrameGenPresenter {
    client: &'static Client,
    kernels: &'static Kernels,
    wm: &'static Winemetal,
    device: Handle,
    /// Copy of the last real presented frame (`COPY_DEST` between frames).
    prev_picture: Option<(ID3D12Resource, u32, u32, DXGI_FORMAT)>,
    /// D3D12 UAV texture that `encode_ui_over` writes (`UNORDERED_ACCESS` between frames).
    interp_out: Option<(ID3D12Resource, u32, u32, DXGI_FORMAT)>,
    pipeline: Option<Pipeline>,
    history: History,
    pacer: FramePacer,
}

impl FrameGenPresenter {
    /// Initializes MetalFX Frame Generation for `device` (`MTLDevice` handle),
    /// logging the reason if `mangrovefx` or MetalFX frame interpolation is
    /// unavailable.
    pub(crate) fn new(device: Handle) -> Result<Self, String> {
        let wm = Winemetal::get().ok_or("winemetal.dll unavailable")?;
        let client = Client::get()?;
        if !client.supported(device) {
            return Err("MTLFXFrameInterpolator not supported on this GPU/macOS".into());
        }
        let kernels = Kernels::get(wm, device)?;
        tracing::info!("MetalFX Frame Generation ready (mangrovefx + MTLFXFrameInterpolator)");
        Ok(Self {
            client,
            kernels,
            wm,
            device,
            prev_picture: None,
            interp_out: None,
            pipeline: None,
            history: History::default(),
            pacer: FramePacer::new(),
        })
    }

    /// Ensures `prev_picture` (in `COPY_DEST`) and `interp_out` (in
    /// `UNORDERED_ACCESS`) match the active picture, before composition.
    pub(crate) fn ensure_surfaces(
        &mut self,
        device: &ID3D12Device,
        viewport: Viewport,
    ) -> Option<(ID3D12Resource, ID3D12Resource)> {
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
        let out_ok = self
            .interp_out
            .as_ref()
            .is_some_and(|&(_, w, h, f)| (w, h, f) == (width, height, format));
        if !out_ok {
            let tex = create_texture(
                device,
                width,
                height,
                format,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )
            .ok()?;
            self.interp_out = Some((tex, width, height, format));
        }
        Some((
            self.prev_picture.as_ref()?.0.clone(),
            self.interp_out.as_ref()?.0.clone(),
        ))
    }

    /// Whether a previous valid frame is stored in `prev_picture`.
    pub(crate) fn has_prev(&self) -> bool {
        self.history.valid
    }

    /// Records the pure render-work time before presenting an interpolated +
    /// real frame pair, excluding swap-chain `Present()` waits.
    pub(crate) fn note_frame_ready(&mut self) {
        self.pacer.note_frame_ready(Instant::now());
    }

    /// Clears collected work-time samples and marks the interpolator history
    /// for reset when interpolation is skipped (menus, transitions, resets, or
    /// surface recreation).
    pub(crate) fn reset_pacing(&mut self) {
        self.history.valid = false;
        self.pacer.reset_window();
        if let Some(p) = &mut self.pipeline {
            p.primed = false;
        }
    }

    /// Marks `prev_picture` as populated and records when the real frame's
    /// `Present()` returned.
    pub(crate) fn mark_real_presented(&mut self) {
        self.history.valid = true;
        self.pacer.mark_present_finished(Instant::now());
    }

    /// Returns the half-frame pacing duration to use before presenting the
    /// real frame after the interpolated frame.
    pub(crate) fn half_frame_pace_secs(&self) -> f64 {
        self.pacer.half_frame_pace_secs()
    }

    /// Records `encode_split` -> `MTLFXFrameInterpolator` -> `encode_ui_over`
    /// into `list` via `MangroveMetalRecord`. Returns `true` if recorded.
    pub(crate) fn record_interpolate(
        &mut self,
        list: &ID3D12GraphicsCommandList,
        current: &ID3D12Resource,
        previous: &ID3D12Resource,
        interp_out: &ID3D12Resource,
        snap: FrameGenSnapshot,
    ) -> bool {
        let (Some(curr_mt), Some(prev_mt), Some(out_mt)) = (
            external::metal_texture(current),
            external::metal_texture(previous),
            external::metal_texture(interp_out),
        ) else {
            return false;
        };
        let color_fmt = curr_mt.pixel_format;
        if prev_mt.pixel_format != color_fmt || out_mt.pixel_format != color_fmt {
            return false;
        }
        let Some(viewport) = self.history.viewport else {
            return false;
        };
        let out_size = viewport.active_size();
        let render = snap.render;

        let need_rebuild = !self.pipeline.as_ref().is_some_and(|p| {
            p.render == render && p.out_size == out_size && p.color_fmt == color_fmt
        });
        if need_rebuild {
            let Some(scratch) = Scratch::new(self.wm, self.device, render, out_size) else {
                tracing::warn!(
                    ?render,
                    ?out_size,
                    "FrameGen: failed to allocate scratch textures"
                );
                return false;
            };
            let rw_rt = texture_usage::SHADER_READ
                | texture_usage::SHADER_WRITE
                | texture_usage::RENDER_TARGET;
            let Some(made) =
                framegen::new_texture(self.wm, self.device, color_fmt, out_size, rw_rt)
            else {
                tracing::warn!(
                    ?out_size,
                    color_fmt,
                    "FrameGen: failed to allocate made texture"
                );
                return false;
            };
            let mut create = Create {
                device: self.device,
                color_format: color_fmt,
                output_format: color_fmt,
                depth_format: format::R32_FLOAT,
                motion_format: format::RG16_FLOAT,
                input: render,
                output: out_size,
                ..Default::default()
            };
            let handle = match self.client.create(&mut create) {
                Ok(h) => h,
                Err(why) => {
                    tracing::warn!(
                        ?render,
                        ?out_size,
                        color_fmt,
                        %why,
                        "FrameGen: MTLFXFrameInterpolator creation failed"
                    );
                    return false;
                }
            };
            tracing::info!(
                ?render,
                ?out_size,
                color_fmt,
                "FrameGen: MTLFXFrameInterpolator created"
            );
            self.pipeline = Some(Pipeline {
                render,
                out_size,
                color_fmt,
                interpolator: Arc::new(OwnedInterpolator {
                    client: self.client,
                    handle,
                }),
                scratch: Arc::new(scratch),
                made: Arc::new(made),
                primed: false,
            });
        }

        let Some(pipe) = &mut self.pipeline else {
            return false;
        };
        let reset = snap.reset || !pipe.primed;
        pipe.primed = true;

        let delta_time = if snap.frame_ms.is_finite() && snap.frame_ms > 0.1 {
            (snap.frame_ms / 1000.0).clamp(1.0 / 240.0, 0.5)
        } else {
            self.pacer.median_work_secs().clamp(1.0 / 240.0, 0.5) as f32
        };
        let (near, far) =
            if snap.near.is_finite() && snap.far.is_finite() && snap.near > 0.0 && snap.far > 0.0 {
                (snap.near.min(snap.far), snap.near.max(snap.far))
            } else {
                (0.1, 1000.0)
            };
        let fov_degrees = if snap.fov_radians.is_finite() && snap.fov_radians > 0.05 {
            snap.fov_radians.to_degrees().clamp(15.0, 150.0)
        } else {
            60.0
        };

        let mut args = FgArgs::new(render, out_size);
        args.flags = if snap.depth_reversed {
            DEPTH_INVERTED
        } else {
            0
        };

        let work_box = Box::new(FrameGenWork {
            wm: self.wm,
            kernels: self.kernels,
            client: self.client,
            interpolator: pipe.interpolator.clone(),
            scratch: pipe.scratch.clone(),
            made: pipe.made.clone(),
            snapshot: snap.snapshot,
            _keep: [current.clone(), previous.clone(), interp_out.clone()],
            curr_mtl: curr_mt.texture,
            prev_mtl: prev_mt.texture,
            out_mtl: out_mt.texture,
            args,
            jitter: snap.jitter,
            delta_time,
            near,
            far,
            fov_degrees,
            aspect: out_size[0] as f32 / out_size[1].max(1) as f32,
            reset: u32::from(reset),
            depth_reversed: u32::from(snap.depth_reversed),
        });
        let work = mangrove_metal::external::Work {
            run: run_framegen,
            release: release_framegen,
            ctx: Box::into_raw(work_box).cast::<c_void>(),
            label: c"MetalFX FrameGen".as_ptr(),
        };
        external::metal_record(list, &work)
    }
}

struct FrameGenWork {
    wm: &'static Winemetal,
    kernels: &'static Kernels,
    client: &'static Client,
    interpolator: Arc<OwnedInterpolator>,
    scratch: Arc<Scratch>,
    made: Arc<Owned>,
    snapshot: Arc<Owned>,
    _keep: [ID3D12Resource; 3],
    curr_mtl: Handle,
    prev_mtl: Handle,
    out_mtl: Handle,
    args: FgArgs,
    jitter: [f32; 2],
    delta_time: f32,
    near: f32,
    far: f32,
    fov_degrees: f32,
    aspect: f32,
    reset: u32,
    depth_reversed: u32,
}

unsafe extern "system" fn run_framegen(ctx: *mut c_void, cmdbuf: Handle, fence: Handle) {
    // SAFETY: live `Box<FrameGenWork>` until `release_framegen`.
    let w = unsafe { &*ctx.cast::<FrameGenWork>() };
    // SAFETY: `cmdbuf` has no open encoder, `fence` orders encoders, and
    // `_keep` / `Arc`s keep all textures and the interpolator alive.
    unsafe {
        framegen::encode_split(
            w.wm,
            w.kernels,
            cmdbuf,
            fence,
            w.snapshot.0,
            &w.scratch,
            &w.args,
        );
        let mut enc = Encode {
            interpolator: w.interpolator.handle,
            command_buffer: cmdbuf,
            fence,
            color: w.curr_mtl,
            previous: w.prev_mtl,
            depth: w.scratch.interpolator_depth.0,
            motion: w.scratch.interpolator_motion.0,
            ui: 0,
            output: w.made.0,
            motion_scale: [1.0, 1.0],
            jitter: w.jitter,
            delta_time: w.delta_time,
            near: w.near,
            far: w.far,
            fov_degrees: w.fov_degrees,
            aspect: w.aspect,
            reset: w.reset,
            depth_reversed: w.depth_reversed,
            ui_composited: 0,
        };
        let status = w.client.encode(&mut enc);
        if status != 0 {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    status = format_args!("{status:#x}"),
                    "FrameGen: interpolator encode failed"
                );
            });
            external::encode_blit_copy(w.wm, cmdbuf, fence, w.curr_mtl, w.out_mtl, w.args.out_size);
            return;
        }
        framegen::encode_ui_over(
            w.wm,
            w.kernels,
            cmdbuf,
            fence,
            w.curr_mtl,
            w.prev_mtl,
            w.snapshot.0,
            w.scratch.mask.0,
            w.made.0,
            w.out_mtl,
            &w.args,
        );
    }
}

unsafe extern "system" fn release_framegen(ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: matches `Box::into_raw` in `record_interpolate`.
        drop(unsafe { Box::from_raw(ctx.cast::<FrameGenWork>()) });
    }
}

pub(crate) fn create_texture(
    device: &ID3D12Device,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    initial: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: plain committed 2D texture creation.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(width),
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: flags,
                ..Default::default()
            },
            initial,
            None,
            &mut texture,
        )?;
    }
    texture.ok_or_else(windows::core::Error::empty)
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{FramePacer, History, Viewport};
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_R8G8B8A8_UNORM as SDR, DXGI_FORMAT_R10G10B10A2_UNORM as HDR,
    };

    #[test]
    fn viewport_changes_invalidate_frame_history() {
        let initial = Viewport {
            picture: (1280, 720, SDR.0, SDR),
            canvas: (1280, 720, SDR),
            render: Some([853, 480]),
            sdr_alternate: None,
        };
        let mut history = History::default();
        for viewport in [
            initial,
            Viewport {
                canvas: (835, 1011, SDR),
                ..initial
            },
            Viewport {
                canvas: (1600, 720, SDR),
                ..initial
            },
            Viewport {
                picture: (1920, 1080, SDR.0, SDR),
                ..initial
            },
            Viewport {
                render: Some([960, 540]),
                ..initial
            },
            Viewport {
                picture: (1280, 720, HDR.0, HDR),
                canvas: (1280, 720, HDR),
                ..initial
            },
            Viewport {
                picture: (1280, 720, HDR.0, HDR),
                canvas: (1280, 720, HDR),
                sdr_alternate: Some(1),
                ..initial
            },
        ] {
            assert!(history.update(viewport));
            assert!(!history.valid);
            history.valid = true;
            assert!(!history.update(viewport));
            assert!(history.valid);
        }
    }

    #[test]
    fn viewport_interpolation_uses_the_active_picture() {
        for canvas in [(1280, 720, SDR), (835, 1011, SDR), (1600, 720, SDR)] {
            let viewport = Viewport {
                picture: (1280, 720, SDR.0, SDR),
                canvas,
                render: Some([853, 480]),
                sdr_alternate: None,
            };
            assert_eq!(viewport.active_size(), [1280, 720]);
        }
    }

    #[test]
    fn pacer_excludes_present_waits_and_never_ratchets() {
        let mut pacer = FramePacer::new();
        let mut t = Instant::now();
        pacer.mark_present_finished(t);

        // Real render work is 300 ms, while swap-chain Present() stalls 200 ms.
        for _ in 0..10 {
            t += Duration::from_millis(300);
            pacer.note_frame_ready(t);
            let pace = pacer.half_frame_pace_secs();
            assert!(
                (pace - 0.135).abs() < 1e-6,
                "expected 0.135s pace (0.45 * 300 ms), got {pace}"
            );
            t += Duration::from_millis(200);
            pacer.mark_present_finished(t);
        }
    }

    #[test]
    fn pacer_ignores_shader_compile_spikes() {
        let mut pacer = FramePacer::new();
        let mut t = Instant::now();
        pacer.mark_present_finished(t);

        for work_ms in [300, 305, 1800, 295, 300, 1900, 302] {
            t += Duration::from_millis(work_ms);
            pacer.note_frame_ready(t);
            t += Duration::from_millis(2);
            pacer.mark_present_finished(t);
        }
        let pace = pacer.half_frame_pace_secs();
        assert!(
            (pace - 0.302 * 0.45).abs() < 0.003,
            "two compile spikes should not inflate median pace, got {pace}"
        );
    }

    #[test]
    fn pacer_adapts_quickly_across_scene_and_reset() {
        let mut pacer = FramePacer::new();
        let mut t = Instant::now();
        pacer.mark_present_finished(t);

        // Heavy scene (~450 ms) then lighter scene (~240 ms).
        for _ in 0..5 {
            t += Duration::from_millis(450);
            pacer.note_frame_ready(t);
            pacer.mark_present_finished(t);
        }
        assert!((pacer.half_frame_pace_secs() - 0.450 * 0.45).abs() < 1e-6);

        for _ in 0..3 {
            t += Duration::from_millis(240);
            pacer.note_frame_ready(t);
            pacer.mark_present_finished(t);
        }
        assert!(
            (pacer.half_frame_pace_secs() - 0.240 * 0.45).abs() < 1e-6,
            "median should drop to lighter scene within 3 frames"
        );

        // Resetting clears old samples so the first world frame seeds immediately.
        pacer.reset_window();
        t += Duration::from_millis(320);
        pacer.note_frame_ready(t);
        assert!((pacer.half_frame_pace_secs() - 0.320 * 0.45).abs() < 1e-6);
    }

    #[test]
    fn pacer_clamps_bounds_and_ignores_huge_stalls() {
        let mut pacer = FramePacer::new();
        let mut t = Instant::now();
        pacer.mark_present_finished(t);

        // 10 s loading pause is ignored, leaving the conservative default.
        t += Duration::from_secs(10);
        pacer.note_frame_ready(t);
        assert!((pacer.half_frame_pace_secs() - (1.0 / 30.0) * 0.45).abs() < 1e-6);

        // Very fast frame clamps to MIN_PACE_SECS (4 ms).
        pacer.mark_present_finished(t);
        t += Duration::from_millis(4);
        pacer.note_frame_ready(t);
        assert!((pacer.half_frame_pace_secs() - 0.004).abs() < 1e-6);

        // Very slow frame clamps to MAX_PACE_SECS (250 ms).
        pacer.reset_window();
        pacer.mark_present_finished(t);
        t += Duration::from_millis(1200);
        pacer.note_frame_ready(t);
        assert!((pacer.half_frame_pace_secs() - 0.25).abs() < 1e-6);
    }
}
