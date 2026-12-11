//! A native test window for the HUD: a `CAMetalLayer` view like the one the
//! swap chain gets under Wine, the overlay attached through the same call
//! the D3D12 side makes, synthetic figures fed at 4 Hz, and a screenshot of
//! this window only.
//!
//!   cargo run -p mangrovemsc-unix --example hud_harness -- <png> [corner] [full|min] [seconds]
//!
//! The screenshot goes where `<png>` says (keep it out of the repository).

// Off macOS (the gnullvm clippy and build runs) the example is an empty program.
#![cfg_attr(not(target_os = "macos"), no_main)]
#![cfg(target_os = "macos")]
// A throwaway test window: every call is an Objective-C message on live objects.
#![allow(
    clippy::undocumented_unsafe_blocks,
    clippy::deref_addrof,
    static_mut_refs
)]

use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicU32, Ordering};

use mangrovemsc_unix::hud::{self, HudParams, HudStats};

type Id = *mut c_void;
type Sel = *const c_void;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_allocateClassPair(superclass: Id, name: *const c_char, extra: usize) -> Id;
    fn objc_registerClassPair(class: Id);
    fn class_addMethod(class: Id, name: Sel, imp: *const c_void, types: *const c_char) -> bool;
}
#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {}
#[link(name = "QuartzCore", kind = "framework")]
unsafe extern "C" {}
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}
unsafe extern "C" {
    static _dispatch_main_q: u8;
    fn dispatch_after_f(
        when: u64,
        queue: *const c_void,
        context: *mut c_void,
        work: extern "C" fn(*mut c_void),
    );
    fn dispatch_time(when: u64, delta: i64) -> u64;
}

macro_rules! send {
    ($recv:expr, $sel:literal $(, $arg:expr => $ty:ty)* ; -> $ret:ty) => {{
        let f: unsafe extern "C" fn(Id, Sel $(, $ty)*) -> $ret =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f($recv, sel_registerName($sel.as_ptr()) $(, $arg)*)
    }};
}

fn class(name: &CStr) -> Id {
    unsafe { objc_getClass(name.as_ptr()) }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Rect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Size {
    w: f64,
    h: f64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Origin3 {
    x: usize,
    y: usize,
    z: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Size3 {
    w: usize,
    h: usize,
    d: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Region {
    origin: Origin3,
    size: Size3,
}

const W: usize = 960;
const H: usize = 540;

extern "C" fn make_backing_layer(_this: Id, _sel: Sel) -> Id {
    unsafe { send!(class(c"CAMetalLayer"), c"layer"; -> Id) }
}

fn pattern() -> Vec<u8> {
    // BGRA: a colourful field with fine detail, so the blur shows.
    let mut px = vec![0u8; W * H * 4];
    for y in 0..H {
        for x in 0..W {
            let i = (y * W + x) * 4;
            let (fx, fy) = (x as f32 / W as f32, y as f32 / H as f32);
            let mut r = 40.0 + 180.0 * fx;
            let mut g = 60.0 + 140.0 * (1.0 - fy);
            let mut b = 120.0 + 100.0 * ((fx * 6.0).sin() * 0.5 + 0.5);
            if (x / 24 + y / 24) % 2 == 0 {
                r *= 0.8;
                g *= 0.8;
                b *= 0.8;
            }
            let (dx, dy) = (x as f32 - 700.0, y as f32 - 200.0);
            if dx * dx + dy * dy < 90.0 * 90.0 {
                (r, g, b) = (250.0, 210.0, 60.0);
            }
            px[i] = b.min(255.0) as u8;
            px[i + 1] = g.min(255.0) as u8;
            px[i + 2] = r.min(255.0) as u8;
            px[i + 3] = 255;
        }
    }
    px
}

fn stats(step: u32) -> HudStats {
    let mut s = HudStats::zeroed();
    s.valid = 1;
    let wob = ((step as f32) * 0.7).sin();
    s.rendered_fps = 31.0 + 4.0 * wob;
    s.shown_fps = 2.0 * s.rendered_fps;
    s.frame_ms = 1000.0 / s.rendered_fps;
    s.low_fps = 24.0;
    s.min_ms = 28.9;
    s.median_ms = 32.4;
    s.p95_ms = 38.0;
    s.max_ms = 52.3;
    s.gpu_busy_pct = 71.0;
    s.gpu_busy_ms = 23.0;
    s.gpu_wait_ms = 6.1;
    s.translations_per_s = 0.0;
    s.pacer = 1;
    s.pacer_period_ms = 33.3;
    s.slowest_ms = 52.3;
    s.fg_mode = 1;
    s.fg_factor = 1;
    let cause = b"present waiting for the frame's GPU work";
    s.slowest_cause[..cause.len()].copy_from_slice(cause);
    s.graph_len = 150;
    for i in 0..150 {
        let spike = if i % 47 == 0 { 20.0 } else { 0.0 };
        s.graph[i] = 32.0 + 3.0 * ((i as f32) * 0.9).sin() + spike;
    }
    s
}

static STEP: AtomicU32 = AtomicU32::new(0);
static mut OUT: Option<String> = None;
static mut WINDOW: Id = std::ptr::null_mut();
static mut STEPS: u32 = 12;
static mut CLICK: bool = false;

#[repr(C)]
#[derive(Clone, Copy)]
struct Pt {
    x: f64,
    y: f64,
}

/// A left click at `at` (window coordinates, y up) through the application's
/// `sendEvent:`, as the event loop delivers one (type 1 down, 2 up).
unsafe fn click(at: Pt) {
    unsafe {
        let app = send!(class(c"NSApplication"), c"sharedApplication"; -> Id);
        let number = send!(WINDOW, c"windowNumber"; -> isize);
        for ty in [1usize, 2usize] {
            let ev = send!(class(c"NSEvent"), c"mouseEventWithType:location:modifierFlags:timestamp:windowNumber:context:eventNumber:clickCount:pressure:",
                ty => usize, at => Pt, 0usize => usize, 1.0f64 => f64, number => isize,
                std::ptr::null_mut::<c_void>() => Id, 0isize => isize, 1isize => isize, 1.0f32 => f32; -> Id);
            send!(app, c"sendEvent:", ev => Id; -> ());
        }
    }
}

extern "C" fn tick(_: *mut c_void) {
    let n = STEP.fetch_add(1, Ordering::Relaxed);
    let s = stats(n);
    let mut p = params(hud::UPDATE);
    p.stats = &raw const s;
    unsafe {
        let _ = hud::run(&mut p);
        if CLICK && n == 3 {
            // The mode button (top right of a top-left panel at scale 1).
            click(Pt {
                x: 12.0 + 340.0 - 12.0 - 11.0,
                y: H as f64 - (12.0 + 10.0 + 7.0),
            });
        }
        if n == STEPS / 2 {
            let number = send!(WINDOW, c"windowNumber"; -> isize);
            if let Some(out) = (*&raw const OUT).as_deref() {
                let st = std::process::Command::new("screencapture")
                    .args(["-x", "-o", "-l", &number.to_string(), out])
                    .status();
                eprintln!("screencapture: {st:?} -> {out}");
            }
        }
        if n >= STEPS {
            eprintln!("state {} main_us {}", p.state, p.main_us);
            std::process::exit(0);
        }
        dispatch_after_f(
            dispatch_time(0, 250_000_000),
            (&raw const _dispatch_main_q).cast(),
            std::ptr::null_mut(),
            tick,
        );
    }
}

fn params(op: u32) -> HudParams {
    HudParams {
        op,
        corner: 0,
        view: 0,
        detail: 1,
        scale_milli: 0,
        stats: std::ptr::null(),
        state: 0,
        main_us: 0,
        error: [0; 256],
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let corner: u32 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(0);
    let full = args.get(3).is_none_or(|v| v != "min");
    unsafe {
        OUT = args.get(1).cloned();
        CLICK = args.get(5).is_some_and(|v| v == "click");
        STEPS = args
            .get(4)
            .and_then(|v| v.parse::<u32>().ok())
            .map_or(12, |s| s * 4);
        let app = send!(class(c"NSApplication"), c"sharedApplication"; -> Id);
        send!(app, c"setActivationPolicy:", 0isize => isize; -> bool);
        // The metal view class, as Wine's makes its layer.
        let vc = objc_allocateClassPair(class(c"NSView"), c"HarnessMetalView".as_ptr(), 0);
        class_addMethod(
            vc,
            sel_registerName(c"makeBackingLayer".as_ptr()),
            make_backing_layer as *const c_void,
            c"@@:".as_ptr(),
        );
        objc_registerClassPair(vc);
        let frame = Rect {
            x: 200.0,
            y: 200.0,
            w: W as f64,
            h: H as f64,
        };
        let window = send!(send!(class(c"NSWindow"), c"alloc"; -> Id),
            c"initWithContentRect:styleMask:backing:defer:",
            frame => Rect, 3usize => usize, 2usize => usize, false => bool; -> Id);
        WINDOW = window;
        let content = send!(window, c"contentView"; -> Id);
        let local = Rect {
            x: 0.0,
            y: 0.0,
            w: W as f64,
            h: H as f64,
        };
        let view = send!(send!(vc, c"alloc"; -> Id), c"initWithFrame:", local => Rect; -> Id);
        send!(view, c"setAutoresizingMask:", 18usize => usize; -> ());
        send!(content, c"addSubview:", view => Id; -> ());
        send!(view, c"setWantsLayer:", true => bool; -> ());
        let layer = send!(view, c"layer"; -> Id);
        let device = MTLCreateSystemDefaultDevice();
        send!(layer, c"setDevice:", device => Id; -> ());
        send!(layer, c"setPixelFormat:", 80usize => usize; -> ());
        send!(layer, c"setFramebufferOnly:", false => bool; -> ());
        send!(layer, c"setDrawableSize:", Size { w: W as f64, h: H as f64 } => Size; -> ());
        // One frame: a CPU-made pattern blitted into the drawable.
        let desc = send!(class(c"MTLTextureDescriptor"), c"texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            80usize => usize, W => usize, H => usize, false => bool; -> Id);
        let tex = send!(device, c"newTextureWithDescriptor:", desc => Id; -> Id);
        let px = pattern();
        let region = Region {
            origin: Origin3 { x: 0, y: 0, z: 0 },
            size: Size3 { w: W, h: H, d: 1 },
        };
        send!(tex, c"replaceRegion:mipmapLevel:withBytes:bytesPerRow:", region => Region, 0usize => usize, px.as_ptr() => *const u8, W * 4 => usize; -> ());
        send!(window, c"makeKeyAndOrderFront:", std::ptr::null_mut::<c_void>() => Id; -> ());
        send!(app, c"activateIgnoringOtherApps:", true => bool; -> ());
        let queue = send!(device, c"newCommandQueue"; -> Id);
        let cb = send!(queue, c"commandBuffer"; -> Id);
        let drawable = send!(layer, c"nextDrawable"; -> Id);
        let target = send!(drawable, c"texture"; -> Id);
        let blit = send!(cb, c"blitCommandEncoder"; -> Id);
        send!(blit, c"copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",
            tex => Id, 0usize => usize, 0usize => usize, Origin3 { x: 0, y: 0, z: 0 } => Origin3,
            Size3 { w: W, h: H, d: 1 } => Size3, target => Id, 0usize => usize, 0usize => usize,
            Origin3 { x: 0, y: 0, z: 0 } => Origin3; -> ());
        send!(blit, c"endEncoding"; -> ());
        send!(cb, c"presentDrawable:", drawable => Id; -> ());
        send!(cb, c"commit"; -> ());
        // The overlay, as the D3D12 side attaches it.
        let mut p = params(hud::ATTACH);
        p.view = view as u64;
        p.corner = corner;
        p.detail = u32::from(full)
            | if std::env::var("HUD_SOLID").is_ok() {
                2
            } else {
                0
            };
        let r = hud::run(&mut p);
        eprintln!("attach: {r:?}");
        dispatch_after_f(
            dispatch_time(0, 250_000_000),
            (&raw const _dispatch_main_q).cast(),
            std::ptr::null_mut(),
            tick,
        );
        send!(app, c"run"; -> ());
    }
}
