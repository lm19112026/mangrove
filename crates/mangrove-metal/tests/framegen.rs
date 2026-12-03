//! Frame generation's kernels (`mangrove_metal::framegen`) on a synthetic
//! scene with known motion: a textured background panning, a textured
//! foreground box moving another way in front of it (nearer), and a static
//! UI box drawn over both, as the title draws its UI over the upscaled
//! scene. Two frames are rendered on the CPU (time 0 and 1) with exact
//! motion vectors (render pixels, FidelityFX's: to where the pixel was the
//! frame before; RG16Float, as the title's) and reversed depth
//! (Depth32Float), snapshotted and interpolated at `t`; the result is
//! compared with the scene rendered at `t`, against the plain cross-fade and
//! against showing the current frame again.
//!
//! Also the GPU time of an in-between picture at the title's sizes: 1280x720
//! to 1280x720 and 1280x720 to 3840x2160.
//!
//! Needs `winemetal.dll` and the Metal compiler at build time (skipped
//! without). Run with `tools/macos/test-wine.sh -p mangrove-metal --test
//! framegen --release -- --nocapture`.

#![cfg(windows)]

use std::sync::Mutex;

use mangrove_metal::framegen::{
    self, Args, DEPTH_INVERTED, Interpolate, Kernels, Mode, Owned, Pack, Scratch, format,
};
use mangrove_metal::{
    CmdBase, CmdCopyBufferToTexture, CmdCopyTextureToBuffer, CommandBufferStatus, Handle, Origin,
    STORAGE_SHARED, Size, Winemetal, blit, property, texture_usage,
};

/// One GPU test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

struct Gpu {
    wm: &'static Winemetal,
    device: Handle,
    queue: Handle,
    kernels: &'static Kernels,
}

fn gpu() -> Option<Gpu> {
    let Some(wm) = Winemetal::get() else {
        eprintln!("winemetal.dll is not installed: skipped");
        return None;
    };
    let device = wm.default_device().expect("a Metal device");
    // SAFETY: a winemetal call on our device.
    let queue = unsafe { (wm.MTLDevice_newCommandQueue)(device, 16) };
    assert_ne!(queue, 0);
    let kernels = Kernels::get(wm, device).expect("the kernels load");
    Some(Gpu {
        wm,
        device,
        queue,
        kernels,
    })
}

impl Gpu {
    /// Runs `f` on a command buffer of ours and waits; its GPU time in ms.
    fn run(&self, f: impl FnOnce(Handle)) -> f64 {
        let wm = self.wm;
        // SAFETY: winemetal calls on our queue; the command buffer is held by
        // the pool until the end.
        unsafe {
            let pool = (wm.NSAutoreleasePool_alloc_init)();
            let cmdbuf = (wm.MTLCommandQueue_commandBuffer)(self.queue);
            f(cmdbuf);
            (wm.MTLCommandBuffer_commit)(cmdbuf);
            (wm.MTLCommandBuffer_waitUntilCompleted)(cmdbuf);
            let status = (wm.MTLCommandBuffer_status)(cmdbuf);
            let why = wm.command_buffer_error(cmdbuf);
            let ms =
                ((wm.MTLCommandBuffer_property)(cmdbuf, property::GPU_END_TIME).saturating_sub(
                    (wm.MTLCommandBuffer_property)(cmdbuf, property::GPU_START_TIME),
                )) as f64
                    / 1e6;
            (wm.NSObject_release)(pool);
            assert_eq!(status, CommandBufferStatus::Completed, "{why:?}");
            ms
        }
    }

    fn shared(&self, len: usize) -> (Owned, *mut u8) {
        let (b, _, cpu) = self
            .wm
            .new_buffer(self.device, len as u64, STORAGE_SHARED)
            .expect("a shared buffer");
        (Owned(b), cpu)
    }

    /// A private texture holding `bytes` (rows of `size[0] * bpp`).
    fn upload(
        &self,
        pixel_format: u32,
        size: [u32; 2],
        bpp: u32,
        bytes: &[u8],
        usage: u32,
    ) -> Owned {
        let t = framegen::new_texture(self.wm, self.device, pixel_format, size, usage)
            .expect("a texture");
        let (buffer, cpu) = self.shared(bytes.len());
        // SAFETY: the shared buffer holds at least `bytes.len()` bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), cpu, bytes.len()) };
        let copy = CmdCopyBufferToTexture {
            base: CmdBase::new(blit::COPY_BUFFER_TO_TEXTURE),
            src: buffer.0,
            src_offset: 0,
            bytes_per_row: size[0] * bpp,
            bytes_per_image: size[0] * size[1] * bpp,
            size: Size {
                width: size[0].into(),
                height: size[1].into(),
                depth: 1,
            },
            dst: t.0,
            slice: 0,
            level: 0,
            origin: Origin::default(),
        };
        self.run(|cmdbuf| {
            // SAFETY: a blit on live objects; the command outlives the call.
            unsafe {
                let e = (self.wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
                (self.wm.MTLBlitCommandEncoder_encodeCommands)(e, &copy.base);
                (self.wm.MTLCommandEncoder_endEncoding)(e);
            }
        });
        t
    }

    /// An RGBA8 texture's pixels.
    fn read(&self, texture: Handle, size: [u32; 2]) -> Vec<[u8; 4]> {
        let len = (size[0] * size[1] * 4) as usize;
        let (buffer, cpu) = self.shared(len);
        let copy = CmdCopyTextureToBuffer {
            base: CmdBase::new(blit::COPY_TEXTURE_TO_BUFFER),
            src: texture,
            slice: 0,
            level: 0,
            origin: Origin::default(),
            size: Size {
                width: size[0].into(),
                height: size[1].into(),
                depth: 1,
            },
            dst: buffer.0,
            offset: 0,
            bytes_per_row: size[0] * 4,
            bytes_per_image: size[0] * size[1] * 4,
        };
        self.run(|cmdbuf| {
            // SAFETY: as in `upload`.
            unsafe {
                let e = (self.wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
                (self.wm.MTLBlitCommandEncoder_encodeCommands)(e, &copy.base);
                (self.wm.MTLCommandEncoder_endEncoding)(e);
            }
        });
        // SAFETY: the finished copy wrote `len` bytes there.
        let bytes = unsafe { std::slice::from_raw_parts(cpu, len) };
        bytes.as_chunks::<4>().0.to_vec()
    }
}

/// The scene: sizes and how things move, per frame, in picture pixels.
#[derive(Debug, Clone, Copy)]
struct Scene {
    render: [u32; 2],
    out: [u32; 2],
    background: [f32; 2],
    foreground: [f32; 2],
}

const FAR: f32 = 0.05;
const NEAR: f32 = 0.5;

impl Scene {
    fn new(render: [u32; 2], out: [u32; 2]) -> Scene {
        let (w, h) = (out[0] as f32, out[1] as f32);
        Scene {
            render,
            out,
            background: [0.012 * w, 0.008 * h],
            foreground: [-0.03 * w, 0.015 * h],
        }
    }

    /// The foreground box's corner and size at time `s`.
    fn boxed(&self, s: f32) -> ([f32; 2], [f32; 2]) {
        let (w, h) = (self.out[0] as f32, self.out[1] as f32);
        let at = [
            0.45 * w + self.foreground[0] * s,
            0.25 * h + self.foreground[1] * s,
        ];
        (at, [0.25 * w, 0.3 * h])
    }

    fn in_box(&self, x: f32, y: f32, s: f32) -> bool {
        let (at, size) = self.boxed(s);
        x >= at[0] && x < at[0] + size[0] && y >= at[1] && y < at[1] + size[1]
    }

    /// The UI box: fixed on the screen.
    fn in_ui(&self, x: f32, y: f32) -> bool {
        let (w, h) = (self.out[0] as f32, self.out[1] as f32);
        x >= 0.05 * w && x < 0.25 * w && y >= 0.8 * h && y < 0.9 * h
    }

    /// The colour at picture position (x, y) at time `s`, in 0..1.
    fn color(&self, x: f32, y: f32, s: f32) -> [f32; 3] {
        if self.in_ui(x, y) {
            // Text-like: white and dark lines.
            let line = ((y as u32) / 2).is_multiple_of(3);
            return if line {
                [0.1, 0.1, 0.1]
            } else {
                [0.95, 0.95, 0.9]
            };
        }
        let scale = self.out[0] as f32 / 640.0;
        if self.in_box(x, y, s) {
            let (at, _) = self.boxed(s);
            let (u, v) = ((x - at[0]) / scale, (y - at[1]) / scale);
            let stripe = ((u / 6.0).floor() as i32 + (v / 9.0).floor() as i32) & 1 == 0;
            let wave = 0.5 + 0.4 * (v * 0.21).sin();
            return if stripe {
                [0.9, 0.35, 0.2]
            } else {
                [0.3, wave, 0.85]
            };
        }
        let (u, v) = (
            (x - self.background[0] * s) / scale,
            (y - self.background[1] * s) / scale,
        );
        let checker = ((u / 11.0).floor() as i32 + (v / 11.0).floor() as i32) & 1 == 0;
        [
            0.5 + 0.35 * (u * 0.13).sin() * (v * 0.07).cos(),
            if checker { 0.75 } else { 0.25 },
            0.2 + 0.6 * (v / (self.out[1] as f32 / scale)).clamp(0.0, 1.0),
        ]
    }

    /// The picture at time `s`, RGBA8, point-sampled at pixel centres.
    fn picture(&self, s: f32) -> Vec<[u8; 4]> {
        let [w, h] = self.out;
        let mut p = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            for x in 0..w {
                let c = self.color(x as f32 + 0.5, y as f32 + 0.5, s);
                p.push([
                    (c[0] * 255.0 + 0.5) as u8,
                    (c[1] * 255.0 + 0.5) as u8,
                    (c[2] * 255.0 + 0.5) as u8,
                    255,
                ]);
            }
        }
        p
    }

    /// Depth (reversed) and motion (render pixels, half floats) of the
    /// frame at time `s`, at the render size.
    fn depth_motion(&self, s: f32) -> (Vec<u8>, Vec<u8>) {
        let [rw, rh] = self.render;
        let k = [
            self.render[0] as f32 / self.out[0] as f32,
            self.render[1] as f32 / self.out[1] as f32,
        ];
        let (mut depth, mut motion) = (Vec::new(), Vec::new());
        for y in 0..rh {
            for x in 0..rw {
                let (ox, oy) = ((x as f32 + 0.5) / k[0], (y as f32 + 0.5) / k[1]);
                let fore = self.in_box(ox, oy, s);
                let v = if fore {
                    self.foreground
                } else {
                    self.background
                };
                depth.extend_from_slice(&(if fore { NEAR } else { FAR }).to_le_bytes());
                for (i, c) in v.iter().enumerate() {
                    // To where it was the frame before: back along v.
                    motion.extend_from_slice(&half(-c * k[i]).to_le_bytes());
                }
            }
        }
        (depth, motion)
    }
}

/// An `f32` as an IEEE half (round to nearest, normal range).
fn half(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    if f == 0.0 || exp <= 0 {
        return sign;
    }
    let mant = (b & 0x7f_ffff) + 0x1000;
    let (exp, mant) = if mant & 0x80_0000 != 0 {
        (exp + 1, 0)
    } else {
        (exp, mant)
    };
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

/// Mean absolute error over RGB of `a` against `b` (0..1), within `rect`
/// (x0, y0, x1, y1), and the share of pixels off by more than 0.1.
fn error(a: &[[u8; 4]], b: &[[u8; 4]], width: u32, rect: [u32; 4]) -> (f64, f64) {
    let (mut sum, mut bad, mut n) = (0.0, 0usize, 0usize);
    for y in rect[1]..rect[3] {
        for x in rect[0]..rect[2] {
            let i = (y * width + x) as usize;
            let d: f64 = (0..3)
                .map(|c| (f64::from(a[i][c]) - f64::from(b[i][c])).abs() / 255.0)
                .sum::<f64>()
                / 3.0;
            sum += d;
            bad += usize::from(d > 0.1);
            n += 1;
        }
    }
    (sum / n as f64, bad as f64 / n as f64)
}

/// What the scene's textures are on the GPU.
struct Frames {
    previous: Owned,
    current: Owned,
    snapshot_previous: Owned,
    snapshot: Owned,
    out: Owned,
    scratch: Scratch,
}

fn frames(g: &Gpu, scene: &Scene) -> Frames {
    let read = texture_usage::SHADER_READ;
    let picture = |s: f32| {
        let p = scene.picture(s);
        g.upload(format::RGBA8_UNORM, scene.out, 4, p.as_flattened(), read)
    };
    let (previous, current) = (picture(0.0), picture(1.0));
    let snap = |s: f32| {
        let (depth, motion) = scene.depth_motion(s);
        let depth = g.upload(format::DEPTH32_FLOAT, scene.render, 4, &depth, read);
        let motion = g.upload(format::RG16_FLOAT, scene.render, 4, &motion, read);
        let snapshot = framegen::new_snapshot(g.wm, g.device, scene.render).expect("a snapshot");
        let pack = Pack {
            depth: depth.0,
            depth_format: format::DEPTH32_FLOAT,
            motion: motion.0,
            snapshot: snapshot.0,
            args: Args::new(scene.render, scene.out),
        };
        // SAFETY: live textures of the sizes `Pack` asks for.
        g.run(|cmdbuf| unsafe { framegen::encode_pack(g.wm, g.kernels, cmdbuf, 0, &pack) });
        snapshot
    };
    Frames {
        previous,
        current,
        snapshot_previous: snap(0.0),
        snapshot: snap(1.0),
        out: framegen::new_texture(
            g.wm,
            g.device,
            format::RGBA8_UNORM,
            scene.out,
            texture_usage::SHADER_READ | texture_usage::SHADER_WRITE,
        )
        .expect("an output"),
        scratch: Scratch::new(g.wm, g.device, scene.render, scene.out).expect("scratch"),
    }
}

/// Interpolates at `t` with `mode`; the picture and the GPU time in ms.
fn interpolate(
    g: &Gpu,
    f: &Frames,
    scene: &Scene,
    t: f32,
    mode: Mode,
    previous: bool,
) -> (Vec<[u8; 4]>, f64) {
    let mut args = Args::new(scene.render, scene.out);
    args.t = t;
    args.mode = mode as u32;
    args.flags = DEPTH_INVERTED;
    let i = Interpolate {
        current: f.current.0,
        previous: f.previous.0,
        snapshot: f.snapshot.0,
        snapshot_previous: previous.then_some(f.snapshot_previous.0),
        out: f.out.0,
        scratch: &f.scratch,
        args,
    };
    // SAFETY: live textures of the sizes `Interpolate` asks for.
    let ms =
        g.run(|cmdbuf| unsafe { framegen::encode_interpolate(g.wm, g.kernels, cmdbuf, 0, &i) });
    (g.read(f.out.0, scene.out), ms)
}

#[test]
fn in_between_pictures_follow_the_motion() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else { return };
    // Rendered at half the picture's size, as the title upscales.
    let scene = Scene::new([480, 270], [960, 540]);
    let f = frames(&g, &scene);
    let [w, h] = scene.out;
    let margin = (scene.foreground[0].abs().max(scene.background[0].abs()) as u32) + 4;
    let rect = [margin, margin, w - margin, h - margin];
    for t in [0.5_f32, 1.0 / 3.0, 2.0 / 3.0] {
        let truth = scene.picture(t);
        let (warp, _) = interpolate(&g, &f, &scene, t, Mode::Warp, true);
        let (warp_alone, _) = interpolate(&g, &f, &scene, t, Mode::Warp, false);
        let (blend, _) = interpolate(&g, &f, &scene, t, Mode::Blend, true);
        let current = scene.picture(1.0);
        let e_warp = error(&warp, &truth, w, rect);
        let e_alone = error(&warp_alone, &truth, w, rect);
        let e_blend = error(&blend, &truth, w, rect);
        let e_repeat = error(&current, &truth, w, rect);
        // The UI box, inside its edges, as it is.
        let (ux, uy) = ((0.05 * w as f32) as u32 + 2, (0.8 * h as f32) as u32 + 2);
        let ui = [
            ux,
            uy,
            (0.25 * w as f32) as u32 - 2,
            (0.9 * h as f32) as u32 - 2,
        ];
        let e_ui = error(&warp, &truth, w, ui);
        eprintln!(
            "t {t:.3}: mean error (share off by > 0.1): warp {:.4} ({:.3}), warp without the previous depth {:.4} ({:.3}), cross-fade {:.4} ({:.3}), the current frame again {:.4} ({:.3}); UI box {:.4} ({:.3})",
            e_warp.0,
            e_warp.1,
            e_alone.0,
            e_alone.1,
            e_blend.0,
            e_blend.1,
            e_repeat.0,
            e_repeat.1,
            e_ui.0,
            e_ui.1
        );
        assert!(
            e_warp.0 < 0.4 * e_blend.0,
            "warp {e_warp:?} against cross-fade {e_blend:?}"
        );
        assert!(
            e_warp.0 < 0.4 * e_repeat.0,
            "warp {e_warp:?} against repeating {e_repeat:?}"
        );
        assert!(e_warp.1 < 0.05, "too many pixels off: {e_warp:?}");
        assert!(e_ui.1 < 0.02, "the UI moved: {e_ui:?}");
    }
}

#[test]
fn the_debug_views_and_a_combined_depth_stencil_run() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else { return };
    let scene = Scene::new([160, 90], [320, 180]);
    let f = frames(&g, &scene);
    for mode in [Mode::Motion, Mode::Mask] {
        let (p, _) = interpolate(&g, &f, &scene, 0.5, mode, true);
        assert_eq!(p.len(), (320 * 180) as usize);
    }
    // The title's depth is Depth32Float_Stencil8: read as depth.
    let depth = framegen::new_texture(
        g.wm,
        g.device,
        format::DEPTH32_FLOAT_STENCIL8,
        scene.render,
        texture_usage::SHADER_READ | texture_usage::RENDER_TARGET,
    )
    .expect("a depth-stencil texture");
    let motion = framegen::new_snapshot(g.wm, g.device, scene.render).expect("motion");
    let pack = Pack {
        depth: depth.0,
        depth_format: format::DEPTH32_FLOAT_STENCIL8,
        motion: motion.0,
        snapshot: f.snapshot.0,
        args: Args::new(scene.render, scene.out),
    };
    // SAFETY: live textures of the render size.
    g.run(|cmdbuf| unsafe { framegen::encode_pack(g.wm, g.kernels, cmdbuf, 0, &pack) });
}

/// The GPU time of one in-between picture (and of the snapshot an
/// upscaling takes) at the title's sizes.
#[test]
fn an_in_between_picture_costs_milliseconds() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else { return };
    for (render, out) in [([1280, 720], [1280, 720]), ([1280, 720], [3840, 2160])] {
        let scene = Scene::new(render, out);
        let f = frames(&g, &scene);
        // Each phase twelve times: halfway (one picture a frame), a third and
        // two thirds (two, MANGROVE_FRAME_GEN_COUNT=2).
        let phases = [0.5_f32, 1.0 / 3.0, 2.0 / 3.0];
        let mut per_phase = phases.map(|_| Vec::new());
        for i in 0..36 {
            let p = i % phases.len();
            per_phase[p].push(interpolate(&g, &f, &scene, phases[p], Mode::Warp, true).1);
        }
        let first = per_phase[0][0];
        let medians = per_phase.clone().map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        });
        eprintln!(
            "{}x{} -> {}x{}: an in-between picture's GPU ms (median of 12) at t 1/2 {:.2}, 1/3 {:.2}, 2/3 {:.2}",
            render[0], render[1], out[0], out[1], medians[0], medians[1], medians[2]
        );
        let times = {
            let mut all: Vec<f64> = per_phase.concat();
            all.sort_by(f64::total_cmp);
            all
        };
        let (_, blend) = interpolate(&g, &f, &scene, 0.5, Mode::Blend, true);
        let mut packs: Vec<f64> = (0..8)
            .map(|_| {
                let (depth, motion) = scene.depth_motion(1.0);
                let read = texture_usage::SHADER_READ;
                let depth = g.upload(format::DEPTH32_FLOAT, render, 4, &depth, read);
                let motion = g.upload(format::RG16_FLOAT, render, 4, &motion, read);
                let pack = Pack {
                    depth: depth.0,
                    depth_format: format::DEPTH32_FLOAT,
                    motion: motion.0,
                    snapshot: f.snapshot.0,
                    args: Args::new(render, out),
                };
                // SAFETY: live textures of the render size.
                g.run(|cmdbuf| unsafe { framegen::encode_pack(g.wm, g.kernels, cmdbuf, 0, &pack) })
            })
            .collect();
        packs.sort_by(f64::total_cmp);
        eprintln!(
            "{}x{} -> {}x{}: an in-between picture {:.2} ms GPU (median of 36; first {first:.2}, most {:.2}), cross-fade {blend:.2} ms; the snapshot at an upscaling {:.3} ms",
            render[0], render[1], out[0], out[1], times[18], times[35], packs[4]
        );
        assert!(
            times[18] < 20.0,
            "an in-between picture took {} ms",
            times[18]
        );
    }
}

/// MetalFX's own frame interpolator, through `mangrovefx` (WINEDLLPATH
/// naming `tools/macos/build-mangrovefx.sh`'s folder), on the same scene:
/// fed from the snapshots as frame generation feeds it, with the UI laid
/// over its picture. It interpolates only once it has seen the frames
/// before (two pairs after a reset, each pair's previous picture the pair
/// before's current one), so it runs along frames 0 to 5 and the picture
/// between 4 and 5 is compared. Skipped without `mangrovefx` unless
/// `MANGROVE_FRAME_GEN_APPLE_REQUIRED=1`.
#[test]
fn metalfx_interpolates_the_scene_too() {
    use mangrove_metal::interpolator::{Client, Create, Encode};
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else { return };
    let client = match Client::get() {
        Ok(c) => c,
        Err(why) => {
            assert!(
                std::env::var("MANGROVE_FRAME_GEN_APPLE_REQUIRED").as_deref() != Ok("1"),
                "{why}"
            );
            eprintln!("{why}: skipped");
            return;
        }
    };
    assert!(
        client.supported(g.device),
        "MetalFX has no frame interpolator here"
    );
    const FRAMES: usize = 6;
    let read = texture_usage::SHADER_READ;
    for (render, out) in [
        ([480, 270], [960, 540]),
        ([1280, 720], [1280, 720]),
        ([1280, 720], [3840, 2160]),
    ] {
        let scene = Scene::new(render, out);
        let pictures: Vec<Owned> = (0..FRAMES)
            .map(|k| {
                let p = scene.picture(k as f32);
                g.upload(format::RGBA8_UNORM, out, 4, p.as_flattened(), read)
            })
            .collect();
        let snapshots: Vec<Owned> = (0..FRAMES)
            .map(|k| {
                let (depth, motion) = scene.depth_motion(k as f32);
                let depth = g.upload(format::DEPTH32_FLOAT, render, 4, &depth, read);
                let motion = g.upload(format::RG16_FLOAT, render, 4, &motion, read);
                let snapshot = framegen::new_snapshot(g.wm, g.device, render).expect("a snapshot");
                let pack = Pack {
                    depth: depth.0,
                    depth_format: format::DEPTH32_FLOAT,
                    motion: motion.0,
                    snapshot: snapshot.0,
                    args: Args::new(render, out),
                };
                // SAFETY: live textures of the sizes `Pack` asks for.
                g.run(|cmdbuf| unsafe { framegen::encode_pack(g.wm, g.kernels, cmdbuf, 0, &pack) });
                snapshot
            })
            .collect();
        let scratch = Scratch::new(g.wm, g.device, render, out).expect("scratch");
        let rw = read | texture_usage::SHADER_WRITE;
        let made = framegen::new_texture(
            g.wm,
            g.device,
            format::RGBA8_UNORM,
            out,
            rw | texture_usage::RENDER_TARGET,
        )
        .expect("MetalFX's output");
        let shown =
            framegen::new_texture(g.wm, g.device, format::RGBA8_UNORM, out, rw).expect("an output");
        let mut args = Args::new(render, out);
        args.flags = DEPTH_INVERTED;
        let mut c = Create {
            device: g.device,
            color_format: format::RGBA8_UNORM,
            output_format: format::RGBA8_UNORM,
            depth_format: format::R32_FLOAT,
            motion_format: format::RG16_FLOAT,
            input: render,
            output: out,
            ..Default::default()
        };
        // Pair k: frame k - 1 to frame k; the picture of the last pair, and
        // the GPU time of each.
        let mut along = |scale: f32| -> (Vec<[u8; 4]>, Vec<f64>) {
            let interpolator = client.create(&mut c).expect("an interpolator");
            let times = (1..FRAMES)
                .map(|k| {
                    g.run(|cmdbuf| {
                        // SAFETY: live textures of the sizes the kernels and
                        // the interpolator were made for.
                        unsafe {
                            framegen::encode_split(
                                g.wm,
                                g.kernels,
                                cmdbuf,
                                0,
                                snapshots[k].0,
                                &scratch,
                                &args,
                            );
                            let mut e = Encode {
                                interpolator,
                                command_buffer: cmdbuf,
                                color: pictures[k].0,
                                previous: pictures[k - 1].0,
                                depth: scratch.interpolator_depth.0,
                                motion: scratch.interpolator_motion.0,
                                output: made.0,
                                motion_scale: [scale, scale],
                                delta_time: 1.0 / 7.0,
                                near: 0.1,
                                far: 1000.0,
                                fov_degrees: 60.0,
                                aspect: out[0] as f32 / out[1] as f32,
                                reset: u32::from(k == 1),
                                depth_reversed: 1,
                                ..Default::default()
                            };
                            assert_eq!(client.encode(&mut e), 0);
                            framegen::encode_ui_over(
                                g.wm,
                                g.kernels,
                                cmdbuf,
                                0,
                                pictures[k].0,
                                pictures[k - 1].0,
                                snapshots[k].0,
                                &scratch,
                                made.0,
                                shown.0,
                                &args,
                            );
                        }
                    })
                })
                .collect();
            client.release(interpolator);
            (g.read(shown.0, out), times)
        };
        let [w, h] = out;
        if render != out || w < 2000 {
            let margin = (scene.foreground[0].abs().max(scene.background[0].abs()) as u32) + 4;
            let rect = [margin, margin, w - margin, h - margin];
            let truth = scene.picture(FRAMES as f32 - 1.5);
            let repeat = error(&scene.picture(FRAMES as f32 - 1.0), &truth, w, rect);
            let (ux, uy) = ((0.05 * w as f32) as u32 + 2, (0.8 * h as f32) as u32 + 2);
            let ui_rect = [
                ux,
                uy,
                (0.25 * w as f32) as u32 - 2,
                (0.9 * h as f32) as u32 - 2,
            ];
            let f = frames(&g, &scene);
            let ours = error(
                &interpolate(&g, &f, &scene, 0.5, Mode::Warp, true).0,
                &scene.picture(0.5),
                w,
                rect,
            );
            let blend = error(
                &interpolate(&g, &f, &scene, 0.5, Mode::Blend, true).0,
                &scene.picture(0.5),
                w,
                rect,
            );
            let mut best = (f64::MAX, 0.0);
            for scale in [1.0_f32, w as f32 / render[0] as f32] {
                let (p, times) = along(scale);
                let e = error(&p, &truth, w, rect);
                let e_ui = error(&p, &truth, w, ui_rect);
                eprintln!(
                    "{}x{} -> {}x{}: MetalFX's interpolator, motion scale {scale}: mean error {:.4} ({:.3} off by > 0.1), UI box {:.4}; our kernel {:.4}, the cross-fade {:.4}, the current frame again {:.4}; GPU ms per pair {times:.2?}",
                    render[0], render[1], w, h, e.0, e.1, e_ui.0, ours.0, blend.0, repeat.0
                );
                if e.0 < best.0 {
                    best = (e.0, scale);
                }
            }
            if render != out {
                assert_eq!(best.1, 1.0, "render pixels, as the title's vectors are");
                assert!(
                    best.0 < 0.6 * repeat.0,
                    "MetalFX's {} against repeating's {}",
                    best.0,
                    repeat.0
                );
            }
        }
        if w >= 1280 {
            let (_, mut times) = along(1.0);
            let first = times[0];
            times.sort_by(f64::total_cmp);
            eprintln!(
                "MetalFX's interpolator {}x{} -> {}x{}: {:.2} ms GPU a picture (median of {}, with our inputs and the UI over it; first {first:.2}, most {:.2})",
                render[0],
                render[1],
                w,
                h,
                times[times.len() / 2],
                times.len(),
                times[times.len() - 1]
            );
        }
    }
}
