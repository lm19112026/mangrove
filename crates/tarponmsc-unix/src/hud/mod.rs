//! The native HUD (`TARPON_HUD=native`): a macOS overlay (an
//! `NSVisualEffectView` panel) put over the game window's content view by
//! macOS itself, so nothing is drawn into the game's frame and the GPU does
//! no work for it. The D3D12 side hands over the swap chain's Metal view once
//! (unix call 16, op [`ATTACH`]) and then a fixed-size [`HudStats`] a few
//! times a second ([`UPDATE`]); the call only copies the struct and wakes
//! the main thread, which updates the panel. CPU and memory figures are read
//! here, on the main thread, so the render thread never pays for them.
//!
//! Layout: [`model`] (text and traffic lights), [`layout`] (geometry), [`ui`]
//! (Cocoa), [`sys`] (process and machine figures).

pub mod layout;
pub mod model;
pub mod sys;
pub mod ui;

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

/// Frame times the graph carries (the last ~5 s).
pub const GRAPH_MAX: usize = 300;
/// Bytes of the slowest frame's cause (NUL-terminated text).
pub const CAUSE_LEN: usize = 56;

/// One update's figures, as both sides lay it out
/// (`tarpon_d3d12::hud::HudStats`, field for field).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HudStats {
    /// Frames the title rendered a second, pictures shown a second (frame
    /// generation's included), and milliseconds per rendered frame.
    pub rendered_fps: f32,
    pub shown_fps: f32,
    pub frame_ms: f32,
    /// Frames a second of the slowest 1 % of the window's frames.
    pub low_fps: f32,
    pub min_ms: f32,
    pub median_ms: f32,
    pub p95_ms: f32,
    pub max_ms: f32,
    /// The GPU's busy share of the wall time, and per rendered frame the
    /// time it was busy and the time it waited for the next submission.
    pub gpu_busy_pct: f32,
    pub gpu_busy_ms: f32,
    pub gpu_wait_ms: f32,
    /// Shader translations (cache misses) a second.
    pub translations_per_s: f32,
    pub pacer_period_ms: f32,
    /// The longest frame of the window and why (the frame statistics' cause).
    pub slowest_ms: f32,
    /// The producer's own cost per rendered frame, microseconds.
    pub producer_us: f32,
    /// 0 off, 1 MVFG, 2 MetalFX; and the pictures generated to each frame.
    pub fg_mode: u32,
    pub fg_factor: u32,
    /// 0 off, 1 steady period, 2 free-running.
    pub pacer: u32,
    /// Entries of `graph` that are set (oldest first).
    pub graph_len: u32,
    /// 0 before the first frames.
    pub valid: u32,
    pub slowest_cause: [u8; CAUSE_LEN],
    pub graph: [f32; GRAPH_MAX],
}

const _: () = assert!(size_of::<HudStats>() == 15 * 4 + 5 * 4 + CAUSE_LEN + GRAPH_MAX * 4);

impl HudStats {
    pub fn zeroed() -> HudStats {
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
            slowest_cause: [0; CAUSE_LEN],
            graph: [0.0; GRAPH_MAX],
        }
    }
}

/// The HUD call's request (`tarpon_metal::HudParams`, field for field).
#[repr(C)]
pub struct HudParams {
    pub op: u32,
    /// [`ATTACH`]: 0 top left, 1 top right, 2 bottom left, 3 bottom right.
    pub corner: u32,
    /// [`ATTACH`]: the swap chain's Metal view (or its layer).
    pub view: u64,
    /// [`ATTACH`]: bit 0 the full view, bit 1 no backdrop blur.
    pub detail: u32,
    /// [`ATTACH`]: the scale times 1000, 0 for automatic.
    pub scale_milli: u32,
    /// [`UPDATE`]: the figures.
    pub stats: *const HudStats,
    /// Out: [`STATE_ATTACHING`] and the like.
    pub state: u32,
    /// Out: the main thread's average microseconds a refresh.
    pub main_us: u32,
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<HudParams>() == 8 + 8 + 8 + 8 + 8 + 256);

pub const ATTACH: u32 = 0;
pub const UPDATE: u32 = 1;
pub const DETACH: u32 = 2;
pub const QUERY: u32 = 3;
/// The picture rows' text: `view` is the address, `detail` the length.
pub const INFO: u32 = 4;

pub const STATE_NONE: u32 = 0;
pub const STATE_ATTACHING: u32 = 1;
pub const STATE_UP: u32 = 2;
pub const STATE_FAILED: u32 = 3;

/// The picture rows' latest text (`tarpon_core::hud_facts::encode`).
static INFO_TEXT: Mutex<Vec<u8>> = Mutex::new(Vec::new());
/// Most bytes of it kept.
const INFO_MAX: usize = 4096;

static STATE: AtomicU32 = AtomicU32::new(STATE_NONE);
static MAIN_US: AtomicU32 = AtomicU32::new(0);

/// What the render side has put down for the main thread to take.
struct Pending {
    attach: Option<(u64, ui::Options)>,
    detach: bool,
    stats: Option<Box<HudStats>>,
    /// A refresh is queued on the main thread.
    queued: bool,
    tries: u32,
}

static PENDING: Mutex<Pending> = Mutex::new(Pending {
    attach: None,
    detach: false,
    stats: None,
    queued: false,
    tries: 0,
});

/// Attach attempts (one per refresh, a few a second) before giving up.
const MAX_TRIES: u32 = 60;

unsafe extern "C" {
    static _dispatch_main_q: u8;
    fn dispatch_async_f(
        queue: *const c_void,
        context: *mut c_void,
        work: extern "C" fn(*mut c_void),
    );
}

fn wake(p: &mut Pending) {
    if p.queued {
        return;
    }
    p.queued = true;
    // SAFETY: the main queue and a function that takes no context.
    unsafe {
        dispatch_async_f(
            (&raw const _dispatch_main_q).cast(),
            std::ptr::null_mut(),
            refresh,
        )
    };
}

struct Main {
    sampler: sys::Sampler,
    sys: model::SysSample,
}

static MAIN: Mutex<Option<Main>> = Mutex::new(None);

/// On the main thread: takes what is pending and updates the panel.
extern "C" fn refresh(_: *mut c_void) {
    let begun = Instant::now();
    let (attach, detach, stats) = {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        p.queued = false;
        (p.attach, std::mem::take(&mut p.detach), p.stats.take())
    };
    if detach {
        ui::detach();
        STATE.store(STATE_NONE, Ordering::Release);
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).attach = None;
        return;
    }
    if let Some((view, opts)) = attach {
        match ui::attach(view, opts) {
            ui::Attach::Done => {
                STATE.store(STATE_UP, Ordering::Release);
                PENDING.lock().unwrap_or_else(|e| e.into_inner()).attach = None;
            }
            ui::Attach::NotYet => {
                let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
                p.tries += 1;
                if p.tries >= MAX_TRIES {
                    p.attach = None;
                    STATE.store(STATE_FAILED, Ordering::Release);
                }
            }
            ui::Attach::Failed(_) => {
                PENDING.lock().unwrap_or_else(|e| e.into_inner()).attach = None;
                STATE.store(STATE_FAILED, Ordering::Release);
            }
        }
    }
    if STATE.load(Ordering::Acquire) == STATE_UP {
        let sys = {
            let mut m = MAIN.lock().unwrap_or_else(|e| e.into_inner());
            let m = m.get_or_insert_with(|| Main {
                sampler: sys::Sampler::default(),
                sys: model::SysSample::default(),
            });
            m.sys = m.sampler.sample();
            m.sys
        };
        let info = model::parse_info(&INFO_TEXT.lock().unwrap_or_else(|e| e.into_inner()));
        ui::update(stats.map(|b| *b), sys, info);
    }
    let us = begun.elapsed().as_micros().min(u128::from(u32::MAX)) as u32;
    let old = MAIN_US.load(Ordering::Relaxed);
    MAIN_US.store(
        if old == 0 { us } else { (old * 7 + us) / 8 },
        Ordering::Relaxed,
    );
}

/// The HUD call's work: see [`HudParams`].
///
/// # Safety
/// `p.stats` is null or points to a live [`HudStats`] for an [`UPDATE`];
/// `p.view` points at `p.detail` live bytes for an [`INFO`].
pub unsafe fn run(p: &mut HudParams) -> Result<(), String> {
    match p.op {
        ATTACH => {
            let opts = ui::Options {
                corner: p.corner & 3,
                full: p.detail & 1 != 0,
                solid: p.detail & 2 != 0,
                scale: f64::from(p.scale_milli) / 1000.0,
            };
            let mut pend = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            if STATE.load(Ordering::Acquire) != STATE_UP {
                pend.attach = Some((p.view, opts));
                pend.tries = 0;
                STATE.store(STATE_ATTACHING, Ordering::Release);
                wake(&mut pend);
            }
        }
        UPDATE => {
            // SAFETY: by the caller.
            let Some(stats) = (unsafe { p.stats.as_ref() }) else {
                return Err("no stats".into());
            };
            let mut pend = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            match pend.stats.as_deref_mut() {
                Some(slot) => *slot = *stats,
                None => pend.stats = Some(Box::new(*stats)),
            }
            wake(&mut pend);
        }
        DETACH => {
            let mut pend = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            pend.detach = true;
            pend.attach = None;
            wake(&mut pend);
        }
        QUERY => {}
        INFO => {
            if p.view == 0 {
                return Err("no picture rows".into());
            }
            let len = (p.detail as usize).min(INFO_MAX);
            // SAFETY: by the caller: the render side's bytes, live for the call.
            let bytes = unsafe { std::slice::from_raw_parts(p.view as *const u8, len) };
            *INFO_TEXT.lock().unwrap_or_else(|e| e.into_inner()) = bytes.to_vec();
            let mut pend = PENDING.lock().unwrap_or_else(|e| e.into_inner());
            wake(&mut pend);
        }
        other => return Err(format!("unknown HUD op {other}")),
    }
    p.state = STATE.load(Ordering::Acquire);
    p.main_us = MAIN_US.load(Ordering::Relaxed);
    Ok(())
}
