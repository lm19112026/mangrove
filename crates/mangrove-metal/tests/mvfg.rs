//! MVFG's kernels (`mangrove_metal::mvfg`) on the synthetic scene of the
//! frame generation's test: two frames rendered on the CPU with exact
//! motion vectors and reversed depth, packed into the snapshots the
//! upscaling's `fg_pack` makes, and generated at `t` — compared with the
//! scene rendered at `t`, against a cross-fade of the two pictures and
//! against showing the current frame again.
//!
//! Also `F_SHOW_B` (no frame before: the generated picture is the current
//! one, to the texel) and three generated frames at even steps.
//!
//! Needs `winemetal.dll` and the Metal compiler at build time (skipped
//! without). Run with `tools/macos/test-wine.sh -p mangrove-metal --test
//! mvfg --release -- --nocapture`.

#![cfg(windows)]

use std::sync::Mutex;

use mangrove_metal::framegen::{self, Args, Kernels, Owned, Pack, format};
use mangrove_metal::mvfg::{self, F_SHOW_B, Generate, MvfgArgs, MvfgKernels};
use mangrove_metal::{
    CmdBase, CmdCopyBufferToTexture, CmdCopyTextureToBuffer, CommandBufferStatus, Handle, Origin,
    STORAGE_PRIVATE, STORAGE_SHARED, Size, Winemetal, blit, property, texture_usage,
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

/// The scene's textures on the GPU: the two pictures and their snapshots.
struct Frames {
    previous: Owned,
    current: Owned,
    snapshot_previous: Owned,
    snapshot: Owned,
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
    }
}

/// The generator's own textures (as `crate::mvfg`'s presenter makes them).
struct Ctx {
    dilated: Owned,
    keys: Owned,
    levels: [Owned; 7],
    level_size: [[u32; 2]; 7],
    made: Vec<Owned>,
}

fn context(g: &Gpu, scene: &Scene, count: usize) -> Ctx {
    let rw = texture_usage::SHADER_READ | texture_usage::SHADER_WRITE;
    let pixels = u64::from(scene.render[0]) * u64::from(scene.render[1]);
    let dilated =
        framegen::new_texture(g.wm, g.device, format::RGBA16_FLOAT, scene.render, rw)
            .expect("the dilated motion");
    let keys = Owned(
        g.wm
            .new_buffer(g.device, pixels * 4, STORAGE_PRIVATE)
            .expect("the scatter keys")
            .0,
    );
    let mut levels = Vec::with_capacity(7);
    let mut level_size = Vec::with_capacity(7);
    let mut s = scene.render;
    for l in 0..7 {
        if l > 0 {
            s = [s[0].div_ceil(2).max(1), s[1].div_ceil(2).max(1)];
        }
        levels.push(
            framegen::new_texture(g.wm, g.device, format::RGBA16_FLOAT, s, rw)
                .expect("a motion level"),
        );
        level_size.push(s);
    }
    let mut made = Vec::with_capacity(count);
    for _ in 0..count {
        made.push(
            framegen::new_texture(g.wm, g.device, format::RGBA8_UNORM, scene.out, rw)
                .expect("an output"),
        );
    }
    Ctx {
        dilated,
        keys,
        levels: {
            let n = levels.len();
            levels.try_into().unwrap_or_else(|_| panic!("seven levels, got {n}"))
        },
        level_size: {
            let n = level_size.len();
            level_size.try_into().unwrap_or_else(|_| panic!("seven sizes, got {n}"))
        },
        made,
    }
}

/// Generates `count` frames between the two pictures; the outputs' pixels
/// and the GPU time in ms.
fn generate(
    g: &Gpu,
    f: &Frames,
    ctx: &Ctx,
    scene: &Scene,
    count: usize,
    show_b: bool,
) -> (Vec<Vec<[u8; 4]>>, f64) {
    let kernels = MvfgKernels::get(g.wm, g.device).expect("MVFG's kernels load");
    let base = MvfgArgs {
        rsz: scene.render,
        rsz_a: scene.render,
        osz: scene.out,
        // The generator sets this per generated frame (and the prep pass at
        // 0.5); the value here is never read.
        t: 0.5,
        level: 0,
        flags: if show_b { F_SHOW_B } else { 0 },
        nearp: 0.1,
        farp: 1000.0,
        pad0: 0,
    };
    let levels: [Handle; 7] = std::array::from_fn(|l| ctx.levels[l].0);
    let made: Vec<Handle> = ctx.made.iter().map(|o| o.0).collect();
    let generated = Generate {
        frame_a: f.previous.0,
        frame_b: f.current.0,
        snap_b: f.snapshot.0,
        snap_a: f.snapshot_previous.0,
        dilated: ctx.dilated.0,
        keys: ctx.keys.0,
        levels: &levels,
        out: &made,
        base,
        level_size: &ctx.level_size,
        count,
        show_b,
    };
    // SAFETY: live textures of the sizes `Generate` asks for.
    let ms =
        g.run(|cmdbuf| unsafe { mvfg::encode_generate(g.wm, kernels, cmdbuf, 0, &generated) });
    let pics = ctx.made.iter().map(|o| g.read(o.0, scene.out)).collect();
    (pics, ms)
}

/// A cross-fade of two pictures, as the reference.
fn cross_fade(a: &[[u8; 4]], b: &[[u8; 4]], t: f64) -> Vec<[u8; 4]> {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            [
                (f64::from(x[0]) * (1.0 - t) + f64::from(y[0]) * t) as u8,
                (f64::from(x[1]) * (1.0 - t) + f64::from(y[1]) * t) as u8,
                (f64::from(x[2]) * (1.0 - t) + f64::from(y[2]) * t) as u8,
                255,
            ]
        })
        .collect()
}

#[test]
fn in_between_pictures_follow_the_motion() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else { return };
    // Rendered at half the picture's size, as the title upscales.
    let scene = Scene::new([480, 270], [960, 540]);
    let f = frames(&g, &scene);
    let ctx = context(&g, &scene, 1);
    let [w, h] = scene.out;
    let margin = (scene.foreground[0].abs().max(scene.background[0].abs()) as u32) + 4;
    let rect = [margin, margin, w - margin, h - margin];
    // The UI box, inside its edges, as it is.
    let (ux, uy) = ((0.05 * w as f32) as u32 + 2, (0.8 * h as f32) as u32 + 2);
    let ui = [ux, uy, (0.25 * w as f32) as u32 - 2, (0.9 * h as f32) as u32 - 2];

    let (pics, ms) = generate(&g, &f, &ctx, &scene, 1, false);
    let generated = pics.into_iter().next().expect("one output");
    let truth = scene.picture(0.5);
    let a = scene.picture(0.0);
    let b = scene.picture(1.0);
    let blend = cross_fade(&a, &b, 0.5_f64);
    let e_gen = error(&generated, &truth, w, rect);
    let e_blend = error(&blend, &truth, w, rect);
    let e_repeat = error(&b, &truth, w, rect);
    let e_ui = error(&generated, &truth, w, ui);
    eprintln!(
        "t 0.500 ({ms:.2} ms): mean error (share off by > 0.1): MVFG {:.4} ({:.3}), cross-fade {:.4} ({:.3}), the current frame again {:.4} ({:.3}); UI box {:.4} ({:.3})",
        e_gen.0,
        e_gen.1,
        e_blend.0,
        e_blend.1,
        e_repeat.0,
        e_repeat.1,
        e_ui.0,
        e_ui.1
    );
    assert!(
        e_gen.0 < 0.4 * e_blend.0,
        "MVFG {e_gen:?} against cross-fade {e_blend:?}"
    );
    assert!(
        e_gen.0 < 0.4 * e_repeat.0,
        "MVFG {e_gen:?} against repeating {e_repeat:?}"
    );
    assert!(e_gen.1 < 0.05, "too many pixels off: {e_gen:?}");
    assert!(e_ui.1 < 0.02, "the UI moved: {e_ui:?}");
}

#[test]
fn without_a_frame_before_the_current_picture_is_shown() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else { return };
    let scene = Scene::new([480, 270], [960, 540]);
    let f = frames(&g, &scene);
    let ctx = context(&g, &scene, 1);
    let (pics, _) = generate(&g, &f, &ctx, &scene, 1, true);
    let generated = pics.into_iter().next().expect("one output");
    let current = scene.picture(1.0);
    let off = generated
        .iter()
        .zip(&current)
        .filter(|(x, y)| x != y)
        .count();
    eprintln!("F_SHOW_B: {off} of {} texels differ from the current picture", generated.len());
    assert_eq!(off, 0, "the generated picture is not the current one");
}

#[test]
fn three_generated_frames_step_evenly() {
    let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(g) = gpu() else { return };
    let scene = Scene::new([480, 270], [960, 540]);
    let f = frames(&g, &scene);
    let ctx = context(&g, &scene, 3);
    let [w, h] = scene.out;
    let margin = (scene.foreground[0].abs().max(scene.background[0].abs()) as u32) + 4;
    let rect = [margin, margin, w - margin, h - margin];
    let (pics, ms) = generate(&g, &f, &ctx, &scene, 3, false);
    let a = scene.picture(0.0);
    let b = scene.picture(1.0);
    for (k, generated) in pics.iter().enumerate() {
        let t = (k + 1) as f32 / 4.0;
        let truth = scene.picture(t);
        let blend = cross_fade(&a, &b, f64::from(t));
        let e_gen = error(generated, &truth, w, rect);
        let e_blend = error(&blend, &truth, w, rect);
        eprintln!(
            "t {t:.3} of 3 ({:.2} ms for all three): mean error (share off by > 0.1): MVFG {:.4} ({:.3}), cross-fade {:.4} ({:.3})",
            ms,
            e_gen.0,
            e_gen.1,
            e_blend.0,
            e_blend.1
        );
        assert!(
            e_gen.0 < 0.4 * e_blend.0,
            "t {t}: MVFG {e_gen:?} against cross-fade {e_blend:?}"
        );
    }
}