//! The native HUD's views: an `NSVisualEffectView` (HUD material) panel with
//! labels, a frame-time graph and two small buttons, added over the game's
//! window by macOS, not drawn into the game's frame. Everything here runs on
//! the main thread.
//!
//! The panel's host view answers every hit test with nothing, so the game
//! gets all mouse and keyboard input and the window keeps its focus; the two
//! buttons are read from a local event monitor that swallows only a left
//! click inside their rectangles.

use std::ffi::{CString, c_char, c_void};
use std::sync::{Mutex, OnceLock};

use super::HudStats;
use super::layout::{self, Geometry, MARGIN, RADIUS, Rect};
use super::model::{self, Machine, Rows, Run, SysSample, Tone, Weight};
use crate::objc::{Id, Sel, objc_getClass, sel};

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct Size {
    pub w: f64,
    pub h: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct NsRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_allocateClassPair(superclass: Id, name: *const c_char, extra: usize) -> Id;
    fn objc_registerClassPair(class: Id);
    fn class_addMethod(class: Id, name: Sel, imp: *const c_void, types: *const c_char) -> bool;
    #[cfg(target_arch = "x86_64")]
    fn objc_msgSend_stret();
}

#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {
    static NSFontAttributeName: Id;
    static NSForegroundColorAttributeName: Id;
}

#[link(name = "QuartzCore", kind = "framework")]
unsafe extern "C" {}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGPathCreateMutable() -> *mut c_void;
    fn CGPathMoveToPoint(path: *mut c_void, transform: *const c_void, x: f64, y: f64);
    fn CGPathAddLineToPoint(path: *mut c_void, transform: *const c_void, x: f64, y: f64);
    fn CGPathCloseSubpath(path: *mut c_void);
    fn CGPathCreateWithRoundedRect(
        rect: NsRect,
        corner_width: f64,
        corner_height: f64,
        transform: *const c_void,
    ) -> *mut c_void;
    fn CGPathRelease(path: *mut c_void);
}

unsafe extern "C" {
    static _NSConcreteGlobalBlock: [*const c_void; 32];
}

fn class(name: &std::ffi::CStr) -> Id {
    // SAFETY: a NUL-terminated class name.
    unsafe { objc_getClass(name.as_ptr()) }
}

/// An autoreleased `NSString`.
fn ns(text: &str) -> Id {
    let c = CString::new(text.replace('\0', " ")).unwrap_or_default();
    // SAFETY: `NSString`'s class method with a NUL-terminated UTF-8 string.
    unsafe {
        send!(class(c"NSString"), c"stringWithUTF8String:", c.as_ptr() => *const c_char; -> Id)
    }
}

fn rgba(r: f64, g: f64, b: f64, a: f64) -> Id {
    // SAFETY: `NSColor`'s class method with four doubles.
    unsafe {
        send!(class(c"NSColor"), c"colorWithSRGBRed:green:blue:alpha:",
            r => f64, g => f64, b => f64, a => f64; -> Id)
    }
}

fn tone_color(t: Tone) -> Id {
    match t {
        Tone::Primary => rgba(0.96, 0.96, 0.97, 1.0),
        Tone::Secondary => rgba(0.96, 0.96, 0.97, 0.68),
        Tone::Tertiary => rgba(0.96, 0.96, 0.97, 0.45),
        Tone::Green => rgba(0.30, 0.86, 0.46, 1.0),
        Tone::Yellow => rgba(1.0, 0.80, 0.25, 1.0),
        Tone::Red => rgba(1.0, 0.36, 0.33, 1.0),
    }
}

fn cg_color(color: Id) -> *mut c_void {
    // SAFETY: an `NSColor`; its `CGColor` lives as long as the color.
    unsafe { send!(color, c"CGColor"; -> *mut c_void) }
}

fn font(size: f64, weight: Weight) -> Id {
    let w = match weight {
        Weight::Regular => 0.0,
        Weight::Medium => 0.23,
        Weight::Semibold => 0.30,
    };
    // SAFETY: `NSFont`'s class method (digits have one width each).
    unsafe {
        send!(class(c"NSFont"), c"monospacedDigitSystemFontOfSize:weight:",
            size => f64, w => f64; -> Id)
    }
}

/// An autoreleased attributed string of `runs`, sized by `scale`.
fn attributed(runs: &[Run], scale: f64) -> Id {
    // SAFETY: plain Foundation and AppKit calls on objects made here; the
    // attribute names are AppKit's constants.
    unsafe {
        let all =
            send!(send!(class(c"NSMutableAttributedString"), c"alloc"; -> Id), c"init"; -> Id);
        for r in runs {
            let keys = [NSFontAttributeName, NSForegroundColorAttributeName];
            let values = [
                font(f64::from(r.size) * scale, r.weight),
                tone_color(r.tone),
            ];
            let dict = send!(class(c"NSDictionary"), c"dictionaryWithObjects:forKeys:count:",
                values.as_ptr() => *const Id, keys.as_ptr() => *const Id, 2usize => usize; -> Id);
            let piece = send!(send!(class(c"NSAttributedString"), c"alloc"; -> Id),
                c"initWithString:attributes:", ns(&r.text) => Id, dict => Id; -> Id);
            send!(all, c"appendAttributedString:", piece => Id; -> ());
            send!(piece, c"release"; -> ());
        }
        send!(all, c"autorelease"; -> Id)
    }
}

/// A view's `bounds` or `frame` (a struct return: `objc_msgSend_stret` on
/// Intel, where Rosetta runs Wine's libraries).
fn rect_of(view: Id, selector: &std::ffi::CStr) -> NsRect {
    #[cfg(target_arch = "x86_64")]
    {
        let mut out = NsRect::default();
        // SAFETY: a view and a selector returning an `NSRect`, by the stret ABI.
        unsafe {
            let f: unsafe extern "C" fn(*mut NsRect, Id, Sel) =
                std::mem::transmute(objc_msgSend_stret as unsafe extern "C" fn());
            f(&raw mut out, view, sel(selector));
        }
        out
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: a view and a selector returning an `NSRect`.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> NsRect =
            std::mem::transmute(crate::objc::objc_msgSend as unsafe extern "C" fn());
        f(view, sel(selector))
    }
}

fn frame_of(r: Rect) -> NsRect {
    NsRect {
        x: r.x,
        y: r.y,
        w: r.w,
        h: r.h,
    }
}

// The panel's host view: a plain `NSView` that is flipped (y down, as the
// layout says) and is never hit.
extern "C" fn host_hit_test(_this: Id, _sel: Sel, _point: Point) -> Id {
    std::ptr::null_mut()
}

extern "C" fn host_flipped(_this: Id, _sel: Sel) -> bool {
    true
}

extern "C" fn host_no(_this: Id, _sel: Sel) -> bool {
    false
}

fn host_class() -> Id {
    static CLASS: OnceLock<usize> = OnceLock::new();
    *CLASS.get_or_init(|| {
        // SAFETY: the runtime's class-pair calls; the implementations have
        // the signatures their type encodings give.
        unsafe {
            let c = objc_allocateClassPair(class(c"NSView"), c"TarponHudHost".as_ptr(), 0);
            if c.is_null() {
                return objc_getClass(c"TarponHudHost".as_ptr()) as usize;
            }
            class_addMethod(
                c,
                sel(c"hitTest:"),
                host_hit_test as *const c_void,
                c"@@:{CGPoint=dd}".as_ptr(),
            );
            class_addMethod(
                c,
                sel(c"isFlipped"),
                host_flipped as *const c_void,
                c"c@:".as_ptr(),
            );
            class_addMethod(
                c,
                sel(c"mouseDownCanMoveWindow"),
                host_no as *const c_void,
                c"c@:".as_ptr(),
            );
            class_addMethod(
                c,
                sel(c"acceptsFirstResponder"),
                host_no as *const c_void,
                c"c@:".as_ptr(),
            );
            objc_registerClassPair(c);
            c as usize
        }
    }) as Id
}

/// A global (capture-free) Objective-C block of the signature
/// `NSEvent *(^)(NSEvent *)`.
#[repr(C)]
struct Block {
    isa: *const c_void,
    flags: i32,
    reserved: i32,
    invoke: extern "C" fn(*mut Block, Id) -> Id,
    descriptor: *const BlockDescriptor,
}

#[repr(C)]
struct BlockDescriptor {
    reserved: usize,
    size: usize,
}

static BLOCK_DESCRIPTOR: BlockDescriptor = BlockDescriptor {
    reserved: 0,
    size: size_of::<Block>(),
};

/// `BLOCK_IS_GLOBAL`.
const BLOCK_IS_GLOBAL: i32 = 1 << 28;
const LEFT_MOUSE_DOWN: usize = 1;
const LEFT_MOUSE_UP: usize = 2;

struct Shared(Option<Ui>);
// SAFETY: the views are touched only on the main thread (the refresh and the
// event monitor both run there); the mutex orders the rest.
unsafe impl Send for Shared {}

static UI: Mutex<Shared> = Mutex::new(Shared(None));

fn with_ui<R>(f: impl FnOnce(&mut Option<Ui>) -> R) -> R {
    f(&mut UI.lock().unwrap_or_else(|e| e.into_inner()).0)
}

extern "C" fn monitor(_block: *mut Block, event: Id) -> Id {
    let swallow = with_ui(|ui| ui.as_mut().is_some_and(|u| u.click(event)));
    if swallow { std::ptr::null_mut() } else { event }
}

/// How a panel is set up.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// 0 top left, 1 top right, 2 bottom left, 3 bottom right.
    pub corner: u32,
    pub full: bool,
    /// No backdrop blur: a translucent dark fill instead (the blur is
    /// compositor work in the window server).
    pub solid: bool,
    /// 0 for automatic (follows the window's height).
    pub scale: f64,
}

struct Ui {
    window: Id,
    parent: Id,
    root: Id,
    effect: Id,
    title: Id,
    button_corner: Id,
    button_mode: Id,
    accent: Id,
    big_left: Id,
    big_right: Id,
    graph_host: Id,
    graph_fill: Id,
    graph_line: Id,
    graph_target: Id,
    lines: Vec<(model::Id, Id)>,
    monitor: Id,
    opts: Options,
    scale: f64,
    geo: Geometry,
    swallow_up: bool,
    stats: Option<HudStats>,
    sys: SysSample,
    info: Vec<model::InfoRow>,
    machine: Machine,
}

fn label(wrapping: bool) -> Id {
    // SAFETY: `NSTextField`'s label constructors.
    unsafe {
        let l = if wrapping {
            send!(class(c"NSTextField"), c"wrappingLabelWithString:", ns("") => Id; -> Id)
        } else {
            send!(class(c"NSTextField"), c"labelWithString:", ns("") => Id; -> Id)
        };
        send!(l, c"setSelectable:", false => bool; -> ());
        l
    }
}

fn set_frame(view: Id, r: Rect) {
    // SAFETY: a view and an `NSRect`.
    unsafe { send!(view, c"setFrame:", frame_of(r) => NsRect; -> ()) }
}

fn add(parent: Id, child: Id) {
    // SAFETY: two views.
    unsafe { send!(parent, c"addSubview:", child => Id; -> ()) }
}

fn shape(host_layer: Id) -> Id {
    // SAFETY: a `CAShapeLayer` added to a layer.
    unsafe {
        let l = send!(class(c"CAShapeLayer"), c"layer"; -> Id);
        send!(host_layer, c"addSublayer:", l => Id; -> ());
        l
    }
}

fn transaction<R>(f: impl FnOnce() -> R) -> R {
    // SAFETY: `CATransaction`'s class methods.
    unsafe {
        send!(class(c"CATransaction"), c"begin"; -> ());
        send!(class(c"CATransaction"), c"setDisableActions:", true => bool; -> ());
    }
    let r = f();
    // SAFETY: as above.
    unsafe { send!(class(c"CATransaction"), c"commit"; -> ()) };
    r
}

fn path_of_graph(times: &[f32], area: Rect, top_ms: f64) -> (*mut c_void, *mut c_void) {
    // SAFETY: Core Graphics path calls on paths made here; the caller
    // releases both.
    unsafe {
        let line = CGPathCreateMutable();
        let fill = CGPathCreateMutable();
        let n = times.len();
        if n >= 2 {
            let at = |i: usize, ms: f32| {
                let x = area.w * i as f64 / (n - 1) as f64;
                let up = (f64::from(ms) / top_ms).clamp(0.0, 1.0);
                (x, area.h * up)
            };
            CGPathMoveToPoint(fill, std::ptr::null(), 0.0, 0.0);
            for (i, &ms) in times.iter().enumerate() {
                let (x, y) = at(i, ms);
                if i == 0 {
                    CGPathMoveToPoint(line, std::ptr::null(), x, y);
                } else {
                    CGPathAddLineToPoint(line, std::ptr::null(), x, y);
                }
                CGPathAddLineToPoint(fill, std::ptr::null(), x, y);
            }
            CGPathAddLineToPoint(fill, std::ptr::null(), area.w, 0.0);
            CGPathCloseSubpath(fill);
        }
        (line, fill)
    }
}

impl Ui {
    /// Builds the panel in `parent` (the window's content view), or `None`
    /// if the pieces cannot be made.
    fn new(window: Id, parent: Id, opts: Options, machine: Machine) -> Option<Ui> {
        let pb = rect_of(parent, c"bounds");
        let scale = if opts.scale > 0.0 {
            opts.scale
        } else {
            (pb.h / 1080.0).clamp(1.0, 2.5)
        };
        // SAFETY: AppKit and Core Animation calls on objects made here, on
        // the main thread.
        unsafe {
            let root = send!(send!(host_class(), c"alloc"; -> Id), c"init"; -> Id);
            if root.is_null() {
                return None;
            }
            send!(root, c"setWantsLayer:", true => bool; -> ());
            let dark = send!(class(c"NSAppearance"), c"appearanceNamed:",
                ns("NSAppearanceNameVibrantDark") => Id; -> Id);
            if !dark.is_null() {
                send!(root, c"setAppearance:", dark => Id; -> ());
            }
            let kind = if opts.solid {
                c"NSView"
            } else {
                c"NSVisualEffectView"
            };
            let effect = send!(send!(class(kind), c"alloc"; -> Id), c"init"; -> Id);
            if !opts.solid {
                send!(effect, c"setMaterial:", 13isize => isize; -> ()); // HUD window
                send!(effect, c"setBlendingMode:", 1isize => isize; -> ()); // within window
                send!(effect, c"setState:", 1isize => isize; -> ()); // always active
            }
            send!(effect, c"setWantsLayer:", true => bool; -> ());
            let effect_layer = send!(effect, c"layer"; -> Id);
            if opts.solid {
                send!(effect_layer, c"setBackgroundColor:", cg_color(rgba(0.07, 0.08, 0.10, 0.84)) => *mut c_void; -> ());
            }
            send!(effect_layer, c"setCornerRadius:", RADIUS * scale => f64; -> ());
            send!(effect_layer, c"setMasksToBounds:", true => bool; -> ());
            send!(effect_layer, c"setBorderWidth:", 0.5 => f64; -> ());
            send!(effect_layer, c"setBorderColor:", cg_color(rgba(1.0, 1.0, 1.0, 0.14)) => *mut c_void; -> ());
            add(root, effect);
            let title = label(false);
            add(root, title);
            let button_corner = label(false);
            let button_mode = label(false);
            for b in [button_corner, button_mode] {
                send!(b, c"setAlignment:", 1isize => isize; -> ());
                send!(b, c"setWantsLayer:", true => bool; -> ());
                let l = send!(b, c"layer"; -> Id);
                send!(l, c"setCornerRadius:", 4.0 * scale => f64; -> ());
                send!(l, c"setBackgroundColor:", cg_color(rgba(1.0, 1.0, 1.0, 0.12)) => *mut c_void; -> ());
                add(root, b);
            }
            let accent = send!(send!(class(c"NSView"), c"alloc"; -> Id), c"init"; -> Id);
            send!(accent, c"setWantsLayer:", true => bool; -> ());
            let gl = send!(class(c"CAGradientLayer"), c"layer"; -> Id);
            let stops: [*mut c_void; 3] = [
                cg_color(rgba(0.22, 0.80, 0.66, 0.85)),
                cg_color(rgba(0.35, 0.55, 1.0, 0.85)),
                cg_color(rgba(0.78, 0.40, 1.0, 0.85)),
            ];
            let colors = send!(class(c"NSArray"), c"arrayWithObjects:count:",
                stops.as_ptr() => *const *mut c_void, 3usize => usize; -> Id);
            send!(gl, c"setColors:", colors => Id; -> ());
            send!(gl, c"setStartPoint:", Point { x: 0.0, y: 0.5 } => Point; -> ());
            send!(gl, c"setEndPoint:", Point { x: 1.0, y: 0.5 } => Point; -> ());
            send!(gl, c"setCornerRadius:", 0.75 * scale => f64; -> ());
            send!(accent, c"setLayer:", gl => Id; -> ());
            add(root, accent);
            let big_left = label(false);
            let big_right = label(false);
            send!(big_right, c"setAlignment:", 2isize => isize; -> ()); // right
            add(root, big_left);
            add(root, big_right);
            let graph_host = send!(send!(class(c"NSView"), c"alloc"; -> Id), c"init"; -> Id);
            send!(graph_host, c"setWantsLayer:", true => bool; -> ());
            let host_layer = send!(graph_host, c"layer"; -> Id);
            send!(host_layer, c"setCornerRadius:", 4.0 * scale => f64; -> ());
            send!(host_layer, c"setMasksToBounds:", true => bool; -> ());
            send!(host_layer, c"setBackgroundColor:", cg_color(rgba(0.0, 0.0, 0.0, 0.18)) => *mut c_void; -> ());
            let graph_fill = shape(host_layer);
            let graph_line = shape(host_layer);
            let graph_target = shape(host_layer);
            add(root, graph_host);
            let mut lines = Vec::new();
            for &(id, _) in &model::LINES {
                let l = label(id == model::Id::Slowest || id.is_info());
                add(root, l);
                lines.push((id, l));
            }
            // The monitor: left clicks on the two buttons.
            let block = Box::leak(Box::new(Block {
                isa: (&raw const _NSConcreteGlobalBlock).cast(),
                flags: BLOCK_IS_GLOBAL,
                reserved: 0,
                invoke: monitor,
                descriptor: &raw const BLOCK_DESCRIPTOR,
            }));
            let mask = (1u64 << LEFT_MOUSE_DOWN) | (1u64 << LEFT_MOUSE_UP);
            let mon = send!(class(c"NSEvent"), c"addLocalMonitorForEventsMatchingMask:handler:",
                mask => u64, std::ptr::from_mut(block) => *mut Block; -> Id);
            if !mon.is_null() {
                send!(mon, c"retain"; -> Id);
            }
            // Above the game's views.
            send!(parent, c"addSubview:positioned:relativeTo:",
                root => Id, 1isize => isize, std::ptr::null_mut::<c_void>() => Id; -> ());
            let mut ui = Ui {
                window,
                parent,
                root,
                effect,
                title,
                button_corner,
                button_mode,
                accent,
                big_left,
                big_right,
                graph_host,
                graph_fill,
                graph_line,
                graph_target,
                lines,
                monitor: mon,
                opts,
                scale,
                geo: layout::geometry(opts.full, scale),
                swallow_up: false,
                stats: None,
                sys: SysSample::default(),
                info: Vec::new(),
                machine,
            };
            ui.render();
            Some(ui)
        }
    }

    /// Reads, writes and places everything for the current state.
    fn render(&mut self) {
        // SAFETY: a pool pushed and popped on this thread.
        // SAFETY: a pool pushed here and popped by `finish`.
        let pool = unsafe { crate::objc::objc_autoreleasePoolPush() };
        let pb = rect_of(self.parent, c"bounds");
        if self.opts.scale <= 0.0 {
            let auto = (pb.h / 1080.0).clamp(1.0, 2.5);
            if (auto - self.scale).abs() > 0.01 {
                self.scale = auto;
            }
        }
        let s = self.scale;
        self.geo = layout::geometry(self.opts.full, s);
        let rows: Rows = model::build(
            self.stats.as_ref(),
            &self.sys,
            &self.machine,
            &self.info,
            self.opts.full,
        );
        let g = self.geo.clone();
        // SAFETY: the views this panel owns, on the main thread.
        let flipped = unsafe { send!(self.parent, c"isFlipped"; -> bool) };
        let (ox, oy) = layout::origin(self.opts.corner, (pb.w, pb.h), g.size, MARGIN * s, flipped);
        transaction(|| {
            set_frame(
                self.root,
                Rect {
                    x: ox,
                    y: oy,
                    w: g.size.0,
                    h: g.size.1,
                },
            );
            set_frame(
                self.effect,
                Rect {
                    x: 0.0,
                    y: 0.0,
                    w: g.size.0,
                    h: g.size.1,
                },
            );
            // SAFETY: as above; the shadow follows the panel's shape.
            unsafe {
                let layer = send!(self.root, c"layer"; -> Id);
                send!(layer, c"setShadowOpacity:", 0.35f32 => f32; -> ());
                send!(layer, c"setShadowRadius:", 12.0 * s => f64; -> ());
                send!(layer, c"setShadowOffset:", Size { w: 0.0, h: -3.0 * s } => Size; -> ());
                let path = CGPathCreateWithRoundedRect(
                    NsRect {
                        x: 0.0,
                        y: 0.0,
                        w: g.size.0,
                        h: g.size.1,
                    },
                    RADIUS * s,
                    RADIUS * s,
                    std::ptr::null(),
                );
                send!(layer, c"setShadowPath:", path => *mut c_void; -> ());
                CGPathRelease(path);
                let eff = send!(self.effect, c"layer"; -> Id);
                send!(eff, c"setCornerRadius:", RADIUS * s => f64; -> ());
            }
            set_frame(self.title, g.title);
            set_frame(self.button_corner, g.button_corner);
            set_frame(self.button_mode, g.button_mode);
            set_frame(self.accent, g.accent);
            set_frame(self.big_left, g.big_left);
            set_frame(self.big_right, g.big_right);
            let small = |t: &str, tone: Tone, size: f32| {
                attributed(
                    &[Run {
                        text: t.to_owned(),
                        tone,
                        size,
                        weight: Weight::Semibold,
                    }],
                    s,
                )
            };
            let corner_glyph =
                ["\u{2196}", "\u{2197}", "\u{2199}", "\u{2198}"][self.opts.corner as usize & 3];
            let mode_glyph = if self.opts.full { "\u{2212}" } else { "+" };
            // SAFETY: labels this panel owns.
            unsafe {
                send!(self.title, c"setAttributedStringValue:", small("TARPON", Tone::Tertiary, 9.5) => Id; -> ());
                send!(self.button_corner, c"setAttributedStringValue:", small(corner_glyph, Tone::Secondary, 10.0) => Id; -> ());
                send!(self.button_mode, c"setAttributedStringValue:", small(mode_glyph, Tone::Secondary, 10.0) => Id; -> ());
                send!(self.big_left, c"setAttributedStringValue:", attributed(&rows.big_left, s) => Id; -> ());
                send!(self.big_right, c"setAttributedStringValue:", attributed(&rows.big_right, s) => Id; -> ());
            }
            for (id, l) in &self.lines {
                let at = g.lines.iter().find(|(i, _)| i == id);
                let text = rows.lines.iter().find(|(i, _)| i == id);
                // SAFETY: labels this panel owns.
                unsafe {
                    match (at, text) {
                        (Some((_, r)), Some((_, runs))) => {
                            send!(*l, c"setHidden:", false => bool; -> ());
                            set_frame(*l, *r);
                            send!(*l, c"setAttributedStringValue:", attributed(runs, s) => Id; -> ());
                        }
                        _ => send!(*l, c"setHidden:", true => bool; -> ()),
                    }
                }
            }
            self.render_graph();
        });
        // SAFETY: the pool pushed above.
        unsafe { crate::objc::objc_autoreleasePoolPop(pool) };
    }

    fn render_graph(&mut self) {
        let Some(area) = self.geo.graph else {
            // SAFETY: a view this panel owns.
            unsafe { send!(self.graph_host, c"setHidden:", true => bool; -> ()) };
            return;
        };
        // SAFETY: the graph's views and layers, on the main thread; the
        // paths are made and released here.
        unsafe {
            send!(self.graph_host, c"setHidden:", false => bool; -> ());
            set_frame(self.graph_host, area);
            let local = Rect {
                x: 0.0,
                y: 0.0,
                w: area.w,
                h: area.h,
            };
            let times: &[f32] = self.stats.as_ref().map_or(&[], |s| {
                &s.graph[..(s.graph_len as usize).min(s.graph.len())]
            });
            let peak = times.iter().copied().fold(0.0f32, f32::max);
            let top = (f64::from(peak) * 1.15).clamp(50.0, 250.0);
            let (line, fill) = path_of_graph(times, local, top);
            let last_tone = self
                .stats
                .as_ref()
                .map_or(Tone::Tertiary, |s| model::fps_tone(s.rendered_fps));
            let accent = tone_color(match last_tone {
                Tone::Tertiary => Tone::Secondary,
                t => t,
            });
            for l in [self.graph_fill, self.graph_line, self.graph_target] {
                set_frame(l, local);
            }
            send!(self.graph_fill, c"setPath:", fill => *mut c_void; -> ());
            send!(self.graph_fill, c"setFillColor:", cg_color(rgba(0.40, 0.70, 1.0, 0.22)) => *mut c_void; -> ());
            send!(self.graph_fill, c"setStrokeColor:", std::ptr::null_mut::<c_void>() => *mut c_void; -> ());
            send!(self.graph_line, c"setPath:", line => *mut c_void; -> ());
            send!(self.graph_line, c"setFillColor:", std::ptr::null_mut::<c_void>() => *mut c_void; -> ());
            send!(self.graph_line, c"setStrokeColor:", cg_color(accent) => *mut c_void; -> ());
            send!(self.graph_line, c"setLineWidth:", 1.2 * self.scale => f64; -> ());
            CGPathRelease(line);
            CGPathRelease(fill);
            // The 30 fps line (33.3 ms).
            let target = CGPathCreateMutable();
            let y = area.h * (1000.0 / 30.0 / top).clamp(0.0, 1.0);
            CGPathMoveToPoint(target, std::ptr::null(), 0.0, y);
            CGPathAddLineToPoint(target, std::ptr::null(), area.w, y);
            send!(self.graph_target, c"setPath:", target => *mut c_void; -> ());
            send!(self.graph_target, c"setFillColor:", std::ptr::null_mut::<c_void>() => *mut c_void; -> ());
            send!(self.graph_target, c"setStrokeColor:", cg_color(rgba(1.0, 1.0, 1.0, 0.30)) => *mut c_void; -> ());
            send!(self.graph_target, c"setLineWidth:", 0.7 * self.scale => f64; -> ());
            let dash = send!(class(c"NSArray"), c"arrayWithObjects:count:",
                [send!(class(c"NSNumber"), c"numberWithDouble:", 3.0 * self.scale => f64; -> Id),
                 send!(class(c"NSNumber"), c"numberWithDouble:", 3.0 * self.scale => f64; -> Id)].as_ptr() => *const Id,
                2usize => usize; -> Id);
            send!(self.graph_target, c"setLineDashPattern:", dash => Id; -> ());
            CGPathRelease(target);
        }
    }

    /// New figures.
    fn update(&mut self, stats: Option<HudStats>, sys: SysSample, info: Vec<model::InfoRow>) {
        if stats.is_some() {
            self.stats = stats;
        }
        self.sys = sys;
        self.info = info;
        self.render();
    }

    /// A mouse event at the app level: `true` if a button took it.
    fn click(&mut self, event: Id) -> bool {
        // SAFETY: an `NSEvent` the monitor was given, and this panel's views.
        unsafe {
            let ty = send!(event, c"type"; -> usize);
            if ty != LEFT_MOUSE_DOWN && ty != LEFT_MOUSE_UP {
                return false;
            }
            if send!(event, c"window"; -> Id) != self.window {
                return false;
            }
            if ty == LEFT_MOUSE_UP {
                return std::mem::take(&mut self.swallow_up);
            }
            let p = send!(event, c"locationInWindow"; -> Point);
            let local = send!(self.root, c"convertPoint:fromView:", p => Point, std::ptr::null_mut::<c_void>() => Id; -> Point);
            let (x, y) = (local.x, local.y);
            if self.geo.button_mode.contains(x, y) {
                self.opts.full = !self.opts.full;
            } else if self.geo.button_corner.contains(x, y) {
                self.opts.corner = (self.opts.corner + 1) & 3;
            } else {
                return false;
            }
        }
        self.swallow_up = true;
        self.render();
        true
    }

    fn remove(self) {
        // SAFETY: this panel's own objects, on the main thread; the root
        // was made by `alloc`/`init` here.
        unsafe {
            if !self.monitor.is_null() {
                send!(class(c"NSEvent"), c"removeMonitor:", self.monitor => Id; -> ());
                send!(self.monitor, c"release"; -> ());
            }
            send!(self.root, c"removeFromSuperview"; -> ());
            send!(self.root, c"release"; -> ());
            send!(self.effect, c"release"; -> ());
            send!(self.accent, c"release"; -> ());
            send!(self.graph_host, c"release"; -> ());
        }
    }
}

/// Why a panel could not be put up.
#[derive(Debug, PartialEq, Eq)]
pub enum Attach {
    Done,
    /// No window yet: try again later.
    NotYet,
    Failed(&'static str),
}

/// Adds the panel over the window of the view or layer behind `handle`.
pub fn attach(handle: u64, opts: Options) -> Attach {
    if handle == 0 {
        return Attach::Failed("no view");
    }
    if with_ui(|u| u.is_some()) {
        return Attach::Done;
    }
    // SAFETY: a pool pushed here and popped by `finish`.
    let pool = unsafe { crate::objc::objc_autoreleasePoolPush() };
    // SAFETY: `handle` is a live Metal view (or layer) of the caller's;
    // everything is checked by class before it is used.
    let outcome = unsafe {
        let obj = handle as Id;
        let is = |c: Id| send!(obj, c"isKindOfClass:", c => Id; -> bool);
        let view = if is(class(c"NSView")) {
            obj
        } else if is(class(c"CALayer")) {
            let d = send!(obj, c"delegate"; -> Id);
            if d.is_null() || !send!(d, c"isKindOfClass:", class(c"NSView") => Id; -> bool) {
                return finish(pool, Attach::Failed("the layer has no view"));
            }
            d
        } else {
            return finish(
                pool,
                Attach::Failed("the handle is neither a view nor a layer"),
            );
        };
        let window = send!(view, c"window"; -> Id);
        if window.is_null() {
            Attach::NotYet
        } else {
            let content = send!(window, c"contentView"; -> Id);
            if content.is_null() {
                Attach::NotYet
            } else {
                match Ui::new(window, content, opts, super::sys::machine()) {
                    Some(ui) => {
                        with_ui(|u| *u = Some(ui));
                        Attach::Done
                    }
                    None => Attach::Failed("the panel could not be made"),
                }
            }
        }
    };
    finish(pool, outcome)
}

fn finish(pool: *mut c_void, outcome: Attach) -> Attach {
    // SAFETY: the pool pushed by the caller.
    unsafe { crate::objc::objc_autoreleasePoolPop(pool) };
    outcome
}

/// New figures for the panel, if there is one; `true` if there was.
pub fn update(stats: Option<HudStats>, sys: SysSample, info: Vec<model::InfoRow>) -> bool {
    with_ui(|u| match u {
        Some(ui) => {
            ui.update(stats, sys, info);
            true
        }
        None => false,
    })
}

/// Takes the panel down.
pub fn detach() {
    if let Some(ui) = with_ui(Option::take) {
        ui.remove();
    }
}
