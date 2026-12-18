//! The native HUD's feed (`TARPON_HUD=native`, the default): a macOS panel
//! over the game window, drawn by macOS and not into the game's frame (the
//! Mac side is `crates/tarponmsc-unix`'s `hud`). This module takes the
//! figures the D3D12 side knows (frame times and why the long ones were long
//! from `frametimes`, the GPU's busy and waiting time from `timeline`, shader
//! translations, the pacer) together with what the host tells it
//! ([`TarponHudFacts`]: pictures generated, frame generation's mode, and
//! whether the native HUD is wanted), and hands the Mac side a fixed
//! [`HudStats`] about four times a second through one unix call.
//!
//! Nothing runs until the host has called [`TarponHudFacts`], so test
//! programs and hosts that are not Tarpon's never get a panel. With
//! `show` 0 (`TARPON_HUD=off`) the panel is taken down.
//! [`TarponHudStatus`] tells the host whether the panel is up or cannot be,
//! and [`TarponHudWhy`] why not; the host then logs it once and shows
//! nothing in the game's frame (there is no in-frame HUD to fall back to).
//! [`TarponHudOptions`] carries the panel's corner and detail from the
//! host's settings (the F10 menu); a change puts the panel up again.
//!
//! Cost on the frame's thread: a ring push in `frametimes::present` and, four
//! times a second, one sample (a sort of at most a few hundred frame times)
//! and a copy of 1.3 KB; both are counted (`S::HudCpuNs`) and printed on the
//! per-frame line. No GPU work at all.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tarpon_metal::frame_rates;
use tarpon_metal::{HUD_CAUSE_LEN, HUD_GRAPH_MAX, HudParams, HudStats, Msc, hud_op, hud_state};

use crate::frametimes;
use crate::submit::{self, S};
use crate::timeline;

/// How often the Mac side gets figures.
const PERIOD: Duration = Duration::from_millis(250);
/// What rates look back over.
const LOOKBACK: Duration = Duration::from_millis(1250);

/// [`TarponHudStatus`]: no answer yet.
const STATUS_PENDING: u32 = 0;
/// The panel is up.
const STATUS_UP: u32 = 1;
/// There is no panel and will not be one (no Mac side call, no view, it
/// failed).
const STATUS_UNAVAILABLE: u32 = 2;

static SEEN: AtomicBool = AtomicBool::new(false);
static SHOW: AtomicBool = AtomicBool::new(false);
static STATUS: AtomicU32 = AtomicU32::new(STATUS_PENDING);
/// Why the status is [`STATUS_UNAVAILABLE`] ([`TarponHudWhy`]): 0 not known,
/// 1 the Mac side has no HUD call (an older `tarponmsc`), 2 a call to it
/// failed, 3 the panel could not be put up (no window or view).
static WHY: AtomicU32 = AtomicU32::new(0);
/// The host's corner and minimal flag ([`TarponHudOptions`]); `NO_OPTIONS`
/// until it says.
static OPT_CORNER: AtomicU32 = AtomicU32::new(NO_OPTIONS);
static OPT_MINIMAL: AtomicU32 = AtomicU32::new(0);
const NO_OPTIONS: u32 = u32::MAX;
/// Swap chain presents that were frame generation's in-between pictures
/// (told by the host through [`TarponNextPresentGenerated`]) and all the
/// swap chain's presents. Rendered frames are the difference.
static GENERATED: AtomicU64 = AtomicU64::new(0);
/// The next present is a generated picture ([`TarponNextPresentGenerated`]).
static NEXT_GENERATED: AtomicBool = AtomicBool::new(false);
static FG_MODE: AtomicU32 = AtomicU32::new(0);
static FG_FACTOR: AtomicU32 = AtomicU32::new(0);
static PRESENTS: AtomicU64 = AtomicU64::new(0);

/// Whether the figures are wanted: the host asked for the native HUD.
pub(crate) fn wanted() -> bool {
    SEEN.load(Ordering::Relaxed) && SHOW.load(Ordering::Relaxed)
}

/// The host tells what only it knows, once per rendered frame (relaxed
/// stores): `show` 1 while the native HUD is wanted, `_generated` the
/// pictures frame generation has made so far (not used: this side counts
/// generated presents itself, see [`TarponNextPresentGenerated`], so the
/// count is exact at every present), `fg_mode` 0 off, 1 MVFG, 2 MetalFX,
/// and `fg_factor` the pictures it makes to each rendered frame.
#[unsafe(no_mangle)]
pub extern "system" fn TarponHudFacts(show: u32, _generated: u64, fg_mode: u32, fg_factor: u32) {
    FG_MODE.store(fg_mode, Ordering::Relaxed);
    FG_FACTOR.store(fg_factor, Ordering::Relaxed);
    SHOW.store(show != 0, Ordering::Relaxed);
    SEEN.store(true, Ordering::Relaxed);
}

/// The host says the next swap chain present is one of frame generation's
/// in-between pictures, not a rendered frame. Call right before that
/// `Present`; it holds for that present only. The HUD and the frame times
/// count rendered frames only, so its fps, ms, percentiles, GPU time a frame
/// and slowest frame all mean a rendered frame, like the window title.
#[unsafe(no_mangle)]
pub extern "system" fn TarponNextPresentGenerated() {
    NEXT_GENERATED.store(true, Ordering::Relaxed);
}

/// Whether the present now beginning is a generated picture; clears the mark.
pub(crate) fn take_generated() -> bool {
    NEXT_GENERATED.swap(false, Ordering::Relaxed)
}

/// Whether the native panel is up: 0 not yet, 1 up, 2 it cannot be (the
/// host then shows no HUD at all).
#[unsafe(no_mangle)]
pub extern "system" fn TarponHudStatus() -> u32 {
    STATUS.load(Ordering::Relaxed)
}

/// Why the panel cannot be (with [`TarponHudStatus`] 2): 1 the Mac side has
/// no HUD call, 2 a call to it failed (the error is on stderr), 3 the panel
/// could not be put up (no window or view); 0 not known.
#[unsafe(no_mangle)]
pub extern "system" fn TarponHudWhy() -> u32 {
    WHY.load(Ordering::Relaxed)
}

/// The picture rows' text the host last gave ([`TarponHudInfo`]), and
/// whether the Mac side takes it (0 not tried, 1 yes, 2 no: an older
/// tarponmsc, which keeps the panel as it was).
static INFO: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static INFO_SUPPORT: AtomicU32 = AtomicU32::new(0);
static INFO_FRESH: AtomicBool = AtomicBool::new(false);

/// The host's picture rows (`tarpon_core::hud_facts::encode`), at most a few
/// times a second: kept and sent with the next update. `len` over the
/// buffer's limit is cut.
///
/// # Safety
/// `text` points at `len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponHudInfo(text: *const u8, len: u32) {
    if text.is_null() {
        return;
    }
    // SAFETY: by the caller.
    let bytes = unsafe { std::slice::from_raw_parts(text, (len as usize).min(4096)) };
    let mut info = INFO.lock().unwrap_or_else(|e| e.into_inner());
    if info.as_slice() != bytes {
        info.clear();
        info.extend_from_slice(bytes);
        INFO_FRESH.store(true, Ordering::Relaxed);
    }
}

/// Sends the picture rows to the Mac side if the host gave new ones: once
/// per change of text, and never again to a tarponmsc that does not know the
/// op (said once).
fn send_info() {
    if INFO_SUPPORT.load(Ordering::Relaxed) == 2 || !INFO_FRESH.swap(false, Ordering::Relaxed) {
        return;
    }
    let text = INFO.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if text.is_empty() {
        return;
    }
    let Some(msc) = Msc::get().filter(|m| m.has_hud()) else {
        return;
    };
    let mut p = params(hud_op::INFO);
    p.view = text.as_ptr() as u64;
    p.detail = text.len() as u32;
    // SAFETY: `text` outlives the call; the Mac side copies it.
    match unsafe { msc.hud(&mut p) } {
        Ok(()) => INFO_SUPPORT.store(1, Ordering::Relaxed),
        Err(why) => {
            INFO_SUPPORT.store(2, Ordering::Relaxed);
            eprintln!(
                "tarpon-d3d12: native HUD: the picture rows are not shown ({why}); install this build's tarponmsc"
            );
        }
    }
}

/// The host's settings for the panel (relaxed stores, once per rendered
/// frame): its `corner` (0 top left, 1 top right, 2 bottom left, 3 bottom
/// right) and `minimal` (non-zero for the minimal view). Until the host
/// calls this the environment (`TARPON_HUD_CORNER`, `TARPON_HUD_DETAIL`)
/// decides. A change takes the panel down and puts it up again.
#[unsafe(no_mangle)]
pub extern "system" fn TarponHudOptions(corner: u32, minimal: u32) {
    OPT_MINIMAL.store(u32::from(minimal != 0), Ordering::Relaxed);
    OPT_CORNER.store(corner & 3, Ordering::Relaxed);
}

/// The host's corner and minimal flag, once it has said.
fn host_options() -> Option<(u32, u32)> {
    let corner = OPT_CORNER.load(Ordering::Relaxed);
    (corner != NO_OPTIONS).then(|| (corner, OPT_MINIMAL.load(Ordering::Relaxed)))
}

/// The panel is not to be had: the host is told through the status.
fn unavailable(why: u32) {
    WHY.store(why, Ordering::Relaxed);
    STATUS.store(STATUS_UNAVAILABLE, Ordering::Relaxed);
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
pub unsafe extern "system" fn TarponEncoderTotals(out: *mut u64) {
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
    /// The corner and minimal flag the panel was put up with.
    options: (u32, u32),
    /// The panel was taken down to be put up again with other options: the
    /// attach waits until the Mac side has finished taking it down.
    reattach: bool,
}

static HUD: Mutex<Hud> = Mutex::new(Hud {
    owner: 0,
    attached: false,
    options: (0, 0),
    reattach: false,
    last: None,
    snaps: VecDeque::new(),
});

/// What the panel starts with: its corner and detail from the host's
/// settings ([`TarponHudOptions`]) or else the environment
/// (`TARPON_HUD_CORNER`: `tl`, `tr`, `bl`, `br`, or 0 to 3;
/// `TARPON_HUD_DETAIL=min` for the minimal view), and its scale
/// (`TARPON_HUD_SCALE`, a number; `auto` follows the window's height).
fn start_options() -> (u32, u32, u32) {
    let env_corner = match std::env::var("TARPON_HUD_CORNER")
        .map(|v| v.to_ascii_lowercase())
        .as_deref()
    {
        Ok("tr" | "1" | "top-right") => 1,
        Ok("bl" | "2" | "bottom-left") => 2,
        Ok("br" | "3" | "bottom-right") => 3,
        _ => 0,
    };
    let env_minimal = std::env::var("TARPON_HUD_DETAIL").is_ok_and(|v| v == "min");
    let (corner, minimal) = host_options().unwrap_or((env_corner, u32::from(env_minimal)));
    let detail = u32::from(minimal == 0);
    // `TARPON_HUD_BLUR=0`: a translucent fill instead of the backdrop blur.
    let detail = detail
        | if std::env::var("TARPON_HUD_BLUR").is_ok_and(|v| v == "0") {
            2
        } else {
            0
        };
    let scale = std::env::var("TARPON_HUD_SCALE")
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
///
/// A `generated` present (frame generation's in-between picture) is counted
/// and nothing more: the panel updates on rendered frames, where the pacer
/// reads the same each time.
pub(crate) fn present(owner: usize, view: u64, now: Instant, pacer: (u32, f64), generated: bool) {
    PRESENTS.fetch_add(1, Ordering::Relaxed);
    if generated {
        GENERATED.fetch_add(1, Ordering::Relaxed);
        return;
    }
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
    // The host's settings changed (the F10 menu): take the panel down; it
    // goes up again with them once the Mac side has finished.
    if h.attached && host_options().is_some_and(|o| o != h.options) {
        h.attached = false;
        h.reattach = true;
        h.snaps.clear();
        let mut p = params(hud_op::DETACH);
        call(&mut p);
        STATUS.store(STATUS_PENDING, Ordering::Relaxed);
        return;
    }
    if !h.attached {
        if h.reattach {
            let mut p = params(hud_op::QUERY);
            if !call(&mut p) {
                unavailable(WHY.load(Ordering::Relaxed).max(2));
                return;
            }
            if p.state != hud_state::NONE {
                return;
            }
            h.reattach = false;
        }
        let (corner, detail, scale_milli) = start_options();
        let mut p = params(hud_op::ATTACH);
        p.corner = corner;
        p.view = view;
        p.detail = detail;
        p.scale_milli = scale_milli;
        if !call(&mut p) {
            unavailable(WHY.load(Ordering::Relaxed).max(2));
            return;
        }
        h.attached = true;
        h.options = (corner, u32::from(detail & 1 == 0));
    }
    drop(h);
    let stats = build(&base, &s, now, pacer);
    let mut p = params(hud_op::UPDATE);
    p.stats = &raw const stats;
    if !call(&mut p) {
        unavailable(WHY.load(Ordering::Relaxed).max(2));
    } else {
        match p.state {
            hud_state::UP => STATUS.store(STATUS_UP, Ordering::Relaxed),
            hud_state::FAILED => unavailable(3),
            _ => STATUS.store(STATUS_PENDING, Ordering::Relaxed),
        }
        MAIN_US.store(p.main_us, Ordering::Relaxed);
    }
    send_info();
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
        WHY.store(1, Ordering::Relaxed);
        return false;
    };
    // SAFETY: `p.stats` is null or a live stats struct for the call.
    match unsafe { msc.hud(p) } {
        Ok(()) => true,
        Err(why) => {
            eprintln!("tarpon-d3d12: native HUD: {why}");
            WHY.store(2, Ordering::Relaxed);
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
    let presents = now.presents.saturating_sub(base.presents);
    let generated = now.generated.saturating_sub(base.generated);
    // Rendered frames: the presents that were not in-between pictures.
    let real = frame_rates::real_of(presents, generated);
    let window = frametimes::hud_window(at);
    if span > 0.05 && PRESENTS.load(Ordering::Relaxed) > 2 {
        s.valid = 1;
        if let Some(r) = frame_rates::rates(real, generated, span) {
            s.rendered_fps = r.real_fps as f32;
            s.frame_ms = r.ms_per_real as f32;
            s.shown_fps = r.shown_fps as f32;
        }
        // The GPU's busy share is of the time, whatever a frame is; its
        // times a frame are a rendered frame's, with the in-between
        // pictures' work in it.
        let busy = now.busy.saturating_sub(base.busy) as f64;
        s.gpu_busy_pct = (100.0 * busy / (span * 1e9)).min(100.0) as f32;
        s.gpu_busy_ms = frame_rates::per_real(busy / 1e6, real) as f32;
        s.gpu_wait_ms =
            frame_rates::per_real(now.starved.saturating_sub(base.starved) as f64 / 1e6, real)
                as f32;
        s.producer_us =
            frame_rates::per_real(now.cost_ns.saturating_sub(base.cost_ns) as f64 / 1e3, real)
                as f32;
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
    fn with_generation_the_figures_are_per_rendered_frame() {
        // One second: 40 swap chain presents, 20 of them generated (one for
        // every rendered frame): 20 rendered frames, 40 pictures shown.
        let t0 = Instant::now();
        let base = Snap {
            at: t0,
            presents: 100,
            generated: 50,
            busy: 0,
            starved: 0,
            translations: 10,
            cost_ns: 0,
        };
        let now = Snap {
            at: t0 + Duration::from_secs(1),
            presents: 140,
            generated: 70,
            busy: 750_000_000,
            starved: 100_000_000,
            translations: 16,
            cost_ns: 20 * 4_000,
        };
        PRESENTS.store(140, Ordering::Relaxed);
        let s = build(&base, &now, now.at, (1, 33.3));
        assert_eq!(s.valid, 1);
        assert!((s.rendered_fps - 20.0).abs() < 1e-3);
        assert!((s.frame_ms - 50.0).abs() < 1e-3);
        assert!((s.shown_fps - 40.0).abs() < 1e-3, "{}", s.shown_fps);
        // 75 % busy of the second, 37.5 ms and 5 ms waiting a rendered frame.
        assert!((s.gpu_busy_pct - 75.0).abs() < 1e-3);
        assert!((s.gpu_busy_ms - 37.5).abs() < 1e-3);
        assert!((s.gpu_wait_ms - 5.0).abs() < 1e-3);
        assert!((s.translations_per_s - 6.0).abs() < 1e-3);
        assert!((s.producer_us - 4.0).abs() < 1e-3);
        assert_eq!((s.pacer, s.pacer_period_ms), (1, 33.3));
    }

    #[test]
    fn without_generation_shown_is_rendered() {
        let t0 = Instant::now();
        let base = Snap {
            at: t0,
            presents: 100,
            generated: 7,
            busy: 0,
            starved: 0,
            translations: 0,
            cost_ns: 0,
        };
        let now = Snap {
            at: t0 + Duration::from_secs(2),
            presents: 160,
            generated: 7,
            busy: 1_200_000_000,
            starved: 60_000_000,
            translations: 0,
            cost_ns: 0,
        };
        PRESENTS.store(160, Ordering::Relaxed);
        let s = build(&base, &now, now.at, (0, 0.0));
        assert!((s.rendered_fps - 30.0).abs() < 1e-3);
        assert_eq!(s.rendered_fps, s.shown_fps);
        assert!((s.gpu_busy_ms - 20.0).abs() < 1e-3);
        assert!((s.gpu_wait_ms - 1.0).abs() < 1e-3);
    }

    #[test]
    fn a_generated_mark_holds_for_one_present() {
        assert!(!take_generated());
        TarponNextPresentGenerated();
        assert!(take_generated());
        assert!(!take_generated());
    }

    #[test]
    fn the_host_facts_switch_the_figures_on() {
        // Before the host speaks nothing is wanted.
        assert!(!wanted() || SEEN.load(Ordering::Relaxed));
        TarponHudFacts(1, 5, 1, 1);
        assert!(wanted());
        assert_eq!(FG_MODE.load(Ordering::Relaxed), 1);
        TarponHudFacts(0, 5, 1, 1);
        assert!(!wanted());
    }

    #[test]
    fn the_host_options_are_a_corner_and_a_minimal_flag_once_given() {
        // Nothing is given until the host says; then the corner is masked
        // and any non-zero detail is the minimal view.
        assert!(host_options().is_none() || OPT_CORNER.load(Ordering::Relaxed) <= 3);
        TarponHudOptions(7, 5);
        assert_eq!(host_options(), Some((3, 1)));
        TarponHudOptions(1, 0);
        assert_eq!(host_options(), Some((1, 0)));
        OPT_CORNER.store(NO_OPTIONS, Ordering::Relaxed);
        assert_eq!(host_options(), None);
    }
}
