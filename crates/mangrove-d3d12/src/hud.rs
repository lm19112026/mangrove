//! The native HUD's feed (`MANGROVE_HUD=native`, the default): a macOS panel
//! over the game window, drawn by macOS and not into the game's frame (the
//! Mac side is `crates/mangrovemsc-unix`'s `hud`). This module takes the
//! figures the D3D12 side knows (frame times and why the long ones were long
//! from `frametimes`, the GPU's busy and waiting time from `timeline`, shader
//! translations, the pacer) together with what the host tells it
//! ([`MangroveHudFacts`]: pictures generated, frame generation's mode, and
//! whether the native HUD is wanted), and hands the Mac side a fixed
//! [`HudStats`] about four times a second through one unix call.
//!
//! Nothing runs until the host has called [`MangroveHudFacts`], so test
//! programs and hosts that are not Mangrove's never get a panel. With
//! `show` 0 (the HUD is off or one of the old in-frame ones) the panel is
//! taken down. [`MangroveHudStatus`] tells the host whether the panel is up
//! (the host then draws no in-frame HUD) or cannot be (it falls back to the
//! in-frame one).
//!
//! Cost on the frame's thread: a ring push in `frametimes::present` and, four
//! times a second, one sample (a sort of at most a few hundred frame times)
//! and a copy of 1.3 KB; both are counted (`S::HudCpuNs`) and printed on the
//! per-frame line. No GPU work at all.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use mangrove_metal::{HUD_CAUSE_LEN, HUD_GRAPH_MAX, HudParams, HudStats, Msc, hud_op, hud_state};

use crate::frametimes;
use crate::submit::{self, S};
use crate::timeline;

/// How often the Mac side gets figures.
const PERIOD: Duration = Duration::from_millis(250);
/// What rates look back over.
const LOOKBACK: Duration = Duration::from_millis(1250);

/// [`MangroveHudStatus`]: no answer yet.
const STATUS_PENDING: u32 = 0;
/// The panel is up.
const STATUS_UP: u32 = 1;
/// There is no panel and will not be one (no Mac side call, no view, it
/// failed).
const STATUS_UNAVAILABLE: u32 = 2;

static SEEN: AtomicBool = AtomicBool::new(false);
static SHOW: AtomicBool = AtomicBool::new(false);
static STATUS: AtomicU32 = AtomicU32::new(STATUS_PENDING);
static GENERATED: AtomicU64 = AtomicU64::new(0);
static FG_MODE: AtomicU32 = AtomicU32::new(0);
static FG_FACTOR: AtomicU32 = AtomicU32::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// Whether the figures are wanted: the host asked for the native HUD.
pub(crate) fn wanted() -> bool {
    SEEN.load(Ordering::Relaxed) && SHOW.load(Ordering::Relaxed)
}

/// The host tells what only it knows, once per rendered frame (relaxed
/// stores): `show` 1 while the native HUD is wanted, `generated` the
/// pictures frame generation has made so far, `fg_mode` 0 off, 1 MVFG, 2
/// MetalFX, and `fg_factor` the pictures it makes to each rendered frame.
#[unsafe(no_mangle)]
pub extern "system" fn MangroveHudFacts(show: u32, generated: u64, fg_mode: u32, fg_factor: u32) {
    GENERATED.store(generated, Ordering::Relaxed);
    FG_MODE.store(fg_mode, Ordering::Relaxed);
    FG_FACTOR.store(fg_factor, Ordering::Relaxed);
    SHOW.store(show != 0, Ordering::Relaxed);
    SEEN.store(true, Ordering::Relaxed);
}

/// Whether the native panel is up: 0 not yet, 1 up, 2 it cannot be (the
/// host then draws its own in-frame HUD).
#[unsafe(no_mangle)]
pub extern "system" fn MangroveHudStatus() -> u32 {
    STATUS.load(Ordering::Relaxed)
}

/// Test hook: the encoders and command buffers made since the start, into
/// `out[0..6]`: render, compute and blit encoders, command buffers, and the
/// native HUD's CPU time in nanoseconds on the frame's thread and the
/// presents seen. Shows that the native HUD adds no encoders to the game's
/// frames and what it costs per present.
///
/// # Safety
/// `out` points at room for six `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MangroveEncoderTotals(out: *mut u64) {
    let e = submit::ever;
    let t = [
        e(S::RenderEncoders),
        e(S::ComputeEncoders),
        e(S::BlitEncoders),
        e(S::CommandBuffers),
        e(S::HudCpuNs),
        PRESENTS.load(Ordering::Relaxed),
    ];
    // SAFETY: by the caller.
    unsafe { out.cast::<[u64; 6]>().write_unaligned(t) };
}

#[derive(Clone, Copy)]
struct Snap {
    at: Instant,
    presents: u64,
    generated: u64,
    busy: u64,
    starved: u64,
    translations: u64,
    cost_ns: u64,
}

struct Hud {
    /// The swap chain that owns the panel, and whether an attach was sent.
    owner: usize,
    attached: bool,
    last: Option<Instant>,
    snaps: VecDeque<Snap>,
}

static HUD: Mutex<Hud> = Mutex::new(Hud {
    owner: 0,
    attached: false,
    last: None,
    snaps: VecDeque::new(),
});

/// What the environment says of the panel's start: its corner
/// (`MANGROVE_HUD_CORNER`: `tl`, `tr`, `bl`, `br`, or 0 to 3), its detail
/// (`MANGROVE_HUD_DETAIL=min` for the minimal view) and its scale
/// (`MANGROVE_HUD_SCALE`, a number; `auto` follows the window's height).
fn start_options() -> (u32, u32, u32) {
    let corner = match std::env::var("MANGROVE_HUD_CORNER")
        .map(|v| v.to_ascii_lowercase())
        .as_deref()
    {
        Ok("tr" | "1" | "top-right") => 1,
        Ok("bl" | "2" | "bottom-left") => 2,
        Ok("br" | "3" | "bottom-right") => 3,
        _ => 0,
    };
    let detail = u32::from(std::env::var("MANGROVE_HUD_DETAIL").map_or(true, |v| v != "min"));
    // `MANGROVE_HUD_BLUR=0`: a translucent fill instead of the backdrop blur.
    let detail = detail
        | if std::env::var("MANGROVE_HUD_BLUR").is_ok_and(|v| v == "0") {
            2
        } else {
            0
        };
    let scale = std::env::var("MANGROVE_HUD_SCALE")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| (0.5..=6.0).contains(v))
        .map_or(0, |v| (v * 1000.0) as u32);
    (corner, detail, scale)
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

fn snap(now: Instant) -> Snap {
    let t = timeline::totals();
    Snap {
        at: now,
        presents: PRESENTS.load(Ordering::Relaxed),
        generated: GENERATED.load(Ordering::Relaxed),
        busy: t[0],
        starved: t[1],
        translations: submit::ever(S::CacheMisses),
        cost_ns: submit::ever(S::HudCpuNs),
    }
}

/// A present of swap chain `owner` (whose Metal view is `view`, 0 when it
/// has none) began at `now`; `pacer` is its state (0 off, 1 steady, 2 free)
/// and period in milliseconds. Called after `frametimes::present`.
pub(crate) fn present(owner: usize, view: u64, now: Instant, pacer: (u32, f64)) {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
    if !SEEN.load(Ordering::Relaxed) {
        return;
    }
    let show = SHOW.load(Ordering::Relaxed);
    if !show {
        // The host turned the native HUD off: a panel there goes.
        let up = {
            let mut h = HUD.lock().unwrap_or_else(|e| e.into_inner());
            (h.owner == owner && h.attached).then(|| {
                h.attached = false;
                h.owner = 0;
                h.last = None;
                h.snaps.clear();
            })
        };
        if up.is_some() {
            let mut p = params(hud_op::DETACH);
            call(&mut p);
            STATUS.store(STATUS_PENDING, Ordering::Relaxed);
        }
        return;
    }
    if view == 0 || STATUS.load(Ordering::Relaxed) == STATUS_UNAVAILABLE {
        return;
    }
    let cost = Instant::now();
    let mut h = HUD.lock().unwrap_or_else(|e| e.into_inner());
    if h.owner != 0 && h.owner != owner {
        return;
    }
    if h.last.is_some_and(|l| now.duration_since(l) < PERIOD) {
        return;
    }
    h.owner = owner;
    h.last = Some(now);
    let s = snap(now);
    h.snaps.push_back(s);
    while h.snaps.len() > 2
        && h.snaps
            .get(1)
            .is_some_and(|n| now.duration_since(n.at) >= LOOKBACK)
    {
        h.snaps.pop_front();
    }
    let base = h.snaps.front().copied().unwrap_or(s);
    if !h.attached {
        let (corner, detail, scale_milli) = start_options();
        let mut p = params(hud_op::ATTACH);
        p.corner = corner;
        p.view = view;
        p.detail = detail;
        p.scale_milli = scale_milli;
        if !call(&mut p) {
            STATUS.store(STATUS_UNAVAILABLE, Ordering::Relaxed);
            return;
        }
        h.attached = true;
    }
    drop(h);
    let stats = build(&base, &s, now, pacer);
    let mut p = params(hud_op::UPDATE);
    p.stats = &raw const stats;
    if !call(&mut p) {
        STATUS.store(STATUS_UNAVAILABLE, Ordering::Relaxed);
    } else {
        STATUS.store(
            match p.state {
                hud_state::UP => STATUS_UP,
                hud_state::FAILED => STATUS_UNAVAILABLE,
                _ => STATUS_PENDING,
            },
            Ordering::Relaxed,
        );
        MAIN_US.store(p.main_us, Ordering::Relaxed);
    }
    submit::add_kept(S::HudCpuNs, cost.elapsed().as_nanos() as u64);
    submit::add_kept(S::HudUpdates, 1);
}

/// The main thread's average microseconds a refresh, as last reported.
static MAIN_US: AtomicU32 = AtomicU32::new(0);

/// The main thread's cost of a refresh of the panel (microseconds).
pub(crate) fn main_us() -> u32 {
    MAIN_US.load(Ordering::Relaxed)
}

fn call(p: &mut HudParams) -> bool {
    let Some(msc) = Msc::get().filter(|m| m.has_hud()) else {
        return false;
    };
    // SAFETY: `p.stats` is null or a live stats struct for the call.
    match unsafe { msc.hud(p) } {
        Ok(()) => true,
        Err(why) => {
            eprintln!("mangrove-d3d12: native HUD: {why}");
            false
        }
    }
}

/// A swap chain with this view is going away: its panel goes first.
pub(crate) fn detach(owner: usize) {
    let mine = {
        let mut h = HUD.lock().unwrap_or_else(|e| e.into_inner());
        (h.owner == owner && h.attached).then(|| {
            h.attached = false;
            h.owner = 0;
            h.last = None;
            h.snaps.clear();
        })
    };
    if mine.is_some() {
        let mut p = params(hud_op::DETACH);
        call(&mut p);
        STATUS.store(STATUS_PENDING, Ordering::Relaxed);
    }
}

fn build(base: &Snap, now: &Snap, at: Instant, pacer: (u32, f64)) -> HudStats {
    let mut s = HudStats::zeroed();
    let span = now.at.duration_since(base.at).as_secs_f64();
    let frames = now.presents.saturating_sub(base.presents) as f64;
    let window = frametimes::hud_window(at);
    if span > 0.05 && PRESENTS.load(Ordering::Relaxed) > 2 {
        s.valid = 1;
        let fps = frames / span;
        s.rendered_fps = fps as f32;
        s.frame_ms = if fps > 0.0 {
            (1000.0 / fps) as f32
        } else {
            0.0
        };
        s.shown_fps = (fps + now.generated.saturating_sub(base.generated) as f64 / span) as f32;
        let busy = now.busy.saturating_sub(base.busy) as f64;
        s.gpu_busy_pct = (100.0 * busy / (span * 1e9)).min(100.0) as f32;
        if frames > 0.0 {
            s.gpu_busy_ms = (busy / 1e6 / frames) as f32;
            s.gpu_wait_ms = (now.starved.saturating_sub(base.starved) as f64 / 1e6 / frames) as f32;
            s.producer_us = (now.cost_ns.saturating_sub(base.cost_ns) as f64 / 1e3 / frames) as f32;
        }
        s.translations_per_s =
            (now.translations.saturating_sub(base.translations) as f64 / span) as f32;
    }
    s.pacer = pacer.0;
    s.pacer_period_ms = pacer.1 as f32;
    s.fg_mode = FG_MODE.load(Ordering::Relaxed);
    s.fg_factor = FG_FACTOR.load(Ordering::Relaxed);
    if let Some(w) = window {
        s.min_ms = w.min_ms;
        s.median_ms = w.median_ms;
        s.p95_ms = w.p95_ms;
        s.max_ms = w.max_ms;
        s.low_fps = w.low_fps;
        s.slowest_ms = w.slowest_ms;
        if let Some(slot) = w.slowest_cause {
            let name = frametimes::cause_name(slot).as_bytes();
            let n = name.len().min(HUD_CAUSE_LEN - 1);
            s.slowest_cause[..n].copy_from_slice(&name[..n]);
        }
        let keep = w.times_ms.len().min(HUD_GRAPH_MAX);
        s.graph[..keep].copy_from_slice(&w.times_ms[w.times_ms.len() - keep..]);
        s.graph_len = keep as u32;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stats_are_what_the_window_and_the_counters_say() {
        let t0 = Instant::now();
        let base = Snap {
            at: t0,
            presents: 100,
            generated: 100,
            busy: 0,
            starved: 0,
            translations: 10,
            cost_ns: 0,
        };
        let now = Snap {
            at: t0 + Duration::from_secs(1),
            presents: 130,
            generated: 160,
            busy: 700_000_000,
            starved: 90_000_000,
            translations: 16,
            cost_ns: 30 * 4_000,
        };
        PRESENTS.store(130, Ordering::Relaxed);
        let s = build(&base, &now, now.at, (1, 33.3));
        assert_eq!(s.valid, 1);
        assert!((s.rendered_fps - 30.0).abs() < 1e-3);
        assert!((s.shown_fps - 90.0).abs() < 1e-3, "{}", s.shown_fps);
        assert!((s.gpu_busy_pct - 70.0).abs() < 1e-3);
        assert!((s.gpu_busy_ms - 700.0 / 30.0).abs() < 1e-3);
        assert!((s.gpu_wait_ms - 3.0).abs() < 1e-3);
        assert!((s.translations_per_s - 6.0).abs() < 1e-3);
        assert!((s.producer_us - 4.0).abs() < 1e-3);
        assert_eq!((s.pacer, s.pacer_period_ms), (1, 33.3));
    }

    #[test]
    fn the_host_facts_switch_the_figures_on() {
        // Before the host speaks nothing is wanted.
        assert!(!wanted() || SEEN.load(Ordering::Relaxed));
        MangroveHudFacts(1, 5, 1, 1);
        assert!(wanted());
        assert_eq!(FG_MODE.load(Ordering::Relaxed), 1);
        MangroveHudFacts(0, 5, 1, 1);
        assert!(!wanted());
    }
}
