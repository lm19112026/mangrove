//! In-run A/B toggling (`TARPON_AB=<name>[:off/on][,<name>...]`, off by default).
//!
//! A switch read through [`Switch`] (or [`ValueSwitch`]) and named in
//! `TARPON_AB` follows the phase's mask: one bit per listed switch, in list
//! order. [`tick`] (called once per title `Present`, between frames) moves to
//! the next phase every `TARPON_AB_PERIOD_S` seconds (default 10), starting
//! `TARPON_AB_START_S` seconds (default 0) after the world has begun (title
//! frames over 100 ms for 5 s running).
//!
//! `TARPON_AB_MODE=pair` (default): phases alternate A (all listed switches
//! off) and B (all on). `TARPON_AB_MODE=leave1`: phases rotate through "all
//! on", "all on minus switch 1", "all on minus switch 2", ... and repeat; the
//! summary names for each switch what removing it does to the frame, GPU busy
//! and GPU idle, against the all-on phases of the same cycle.
//!
//! `NAME:off/on` gives a non-boolean switch its two values (e.g.
//! `TARPON_MAX_FLIGHTS:3/5`); read it with [`ValueSwitch::get`].
//!
//! The mask lives in `tarpon-d3d12` (which has its own `Switch` for switches
//! in that DLL); this module reaches it by `GetProcAddress`.
#![cfg_attr(not(windows), allow(dead_code))]

#[cfg(not(windows))]
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// `(name, off value, on value)` per listed switch, in list order.
fn listed() -> &'static [(String, u64, u64)] {
    static NAMES: OnceLock<Vec<(String, u64, u64)>> = OnceLock::new();
    NAMES.get_or_init(|| {
        std::env::var("TARPON_AB")
            .map(|v| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| match s.split_once(':') {
                        Some((n, vals)) => {
                            let (a, b) = vals.split_once('/').unwrap_or((vals, vals));
                            (n.to_string(), a.parse().unwrap_or(0), b.parse().unwrap_or(1))
                        }
                        None => (s.to_string(), 0, 1),
                    })
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// Whether any switch is toggled.
pub(crate) fn active() -> bool {
    !listed().is_empty()
}

#[cfg(not(windows))]
static LOCAL_MASK: AtomicU32 = AtomicU32::new(0);

#[cfg(windows)]
struct Exports {
    phase: unsafe extern "system" fn() -> u32,
    set: unsafe extern "system" fn(u32),
    sample: unsafe extern "system" fn(*mut u64),
}

#[cfg(windows)]
#[allow(clippy::missing_transmute_annotations)]
fn exports() -> Option<&'static Exports> {
    static E: OnceLock<Option<Exports>> = OnceLock::new();
    E.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: `d3d12.dll` is loaded once the host device exists.
        let m = unsafe { GetModuleHandleA(c"d3d12.dll".as_ptr().cast()) };
        if m.is_null() {
            return None;
        }
        let get = |n: &std::ffi::CStr| {
            // SAFETY: valid module, NUL-terminated name.
            unsafe { GetProcAddress(m, n.as_ptr().cast()) }
        };
        let (p, s, a) = (
            get(c"TarponAbPhase")?,
            get(c"TarponAbSetPhase")?,
            get(c"TarponAbSample")?,
        );
        // SAFETY: the exports' exact ABIs (`tarpon-d3d12`'s `ab.rs`).
        Some(unsafe {
            Exports {
                phase: std::mem::transmute(p),
                set: std::mem::transmute(s),
                sample: std::mem::transmute(a),
            }
        })
    })
    .as_ref()
}

fn mask() -> u32 {
    #[cfg(windows)]
    {
        // SAFETY: zero-arg atomic read.
        exports().map_or(0, |e| unsafe { (e.phase)() })
    }
    #[cfg(not(windows))]
    LOCAL_MASK.load(Ordering::Acquire)
}

fn set_mask(m: u32) {
    #[cfg(windows)]
    if let Some(e) = exports() {
        // SAFETY: stores an atomic.
        unsafe { (e.set)(m) };
    }
    #[cfg(not(windows))]
    LOCAL_MASK.store(m, Ordering::Release);
}

/// GPU totals so far in nanoseconds: busy, starved, latency, buffers.
fn sample() -> [u64; 4] {
    #[cfg(windows)]
    if let Some(e) = exports() {
        let mut out = [0u64; 4];
        // SAFETY: four writable values.
        unsafe { (e.sample)(out.as_mut_ptr()) };
        return out;
    }
    [0; 4]
}

/// A switch that `TARPON_AB` may toggle: build it `static`, read it with `on()`.
pub(crate) struct Switch {
    name: &'static str,
    env: OnceLock<bool>,
    at: OnceLock<Option<usize>>,
}

impl Switch {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self { name, env: OnceLock::new(), at: OnceLock::new() }
    }

    fn index(&self) -> Option<usize> {
        *self.at.get_or_init(|| listed().iter().position(|(n, _, _)| n == self.name))
    }

    /// Whether the switch is asked for: set in the environment or named in `TARPON_AB`.
    pub(crate) fn requested(&self) -> bool {
        self.index().is_some() || crate::switch::on(self.name)
    }

    /// The environment's value (set and not `0`), or, when `TARPON_AB` names
    /// the switch, whether the phase's mask has its bit.
    pub(crate) fn on(&self) -> bool {
        if let Some(i) = self.index() {
            return mask() >> i & 1 == 1;
        }
        *self.env.get_or_init(|| crate::switch::on(self.name))
    }
}

/// A number-valued switch that `TARPON_AB` may toggle (`NAME:off/on`).
pub(crate) struct ValueSwitch {
    name: &'static str,
    at: OnceLock<Option<usize>>,
}

impl ValueSwitch {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self { name, at: OnceLock::new() }
    }

    /// The listed value for the phase, or `default` (what the environment
    /// and the code's own default give) where `TARPON_AB` does not name it.
    pub(crate) fn get(&self, default: u64) -> u64 {
        let i = *self
            .at
            .get_or_init(|| listed().iter().position(|(n, _, _)| n == self.name));
        match i {
            Some(i) => {
                let (_, off, on) = listed()[i];
                if mask() >> i & 1 == 1 { on } else { off }
            }
            None => default,
        }
    }
}

/// One closed phase: its mask, ms per real frame, GPU busy, GPU idle waiting, real frames, and the
/// GPU guard features that were off when it closed (`gpu_guard::feature` bits; 0 while all ran). A guard
/// feature never comes back, so a phase with a non-zero value and every phase after it ran without
/// something the title's frame normally has (ray tracing, say): its numbers say nothing about the switches.
type Done = (u32, f64, f64, f64, u64, u32);

/// The GPU guard features that are off now (`gpu_guard::feature` bits).
fn guard_off() -> u32 {
    use tarpon_metal::gpu_guard::{degraded, feature};
    [feature::RAYS, feature::RT_METAL]
        .into_iter()
        .filter(|&f| degraded(f))
        .fold(0, |m, f| m | f)
}

/// The names of the guard features in `mask`.
fn guard_names(mask: u32) -> String {
    use tarpon_metal::gpu_guard::feature;
    let mut v = Vec::new();
    if mask & feature::RAYS != 0 {
        v.push("title ray passes");
    }
    if mask & feature::RT_METAL != 0 {
        v.push("Metal ray tracing");
    }
    if v.is_empty() { "none".to_string() } else { v.join(" + ") }
}

/// What the closed phases say about the run's validity: `None` while no GPU guard feature was off in any,
/// else a sentence that names the first invalid phase and how many there are. Every phase from the first
/// one in which a feature went off to the last is invalid (the feature does not come back).
fn invalid_note(done: &[Done]) -> Option<String> {
    let first = done.iter().position(|d| d.5 != 0)?;
    let mask = done.iter().fold(0, |m, d| m | d.5);
    Some(format!(
        "INVALID PHASES: {} of {} phases ran with a GPU guard feature off ({}), from phase {first} on; they are left out of every verdict",
        done.len() - first,
        done.len(),
        guard_names(mask)
    ))
}

#[derive(Default)]
struct State {
    began: Option<Instant>,
    /// The last title Present, and since when frames have taken more than
    /// [`WORLD_FRAME_MS`] each (the world is on: menus and loading screens run
    /// at 33 ms).
    last_tick: Option<Instant>,
    slow_since: Option<Instant>,
    world_since: Option<Instant>,
    phase_began: Option<Instant>,
    frames: u64,
    index: u32,
    gpu_before: [u64; 4],
    done: Vec<Done>,
}

static STATE: Mutex<State> = Mutex::new(State {
    began: None,
    last_tick: None,
    slow_since: None,
    world_since: None,
    phase_began: None,
    frames: 0,
    index: 0,
    gpu_before: [0; 4],
    done: Vec::new(),
});

/// A frame slower than this is a world frame (not a menu or loading frame).
const WORLD_FRAME_MS: f64 = 100.0;
/// How long frames must stay that slow before the world counts as begun.
const WORLD_SETTLE_S: f64 = 5.0;

fn secs(var: &str, default: f64) -> f64 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn leave1() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_AB_MODE").is_ok_and(|v| v == "leave1"))
}

/// The mask of phase `index`.
fn phase_mask(index: u32, n: usize) -> u32 {
    let all = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
    if leave1() {
        let r = index as usize % (n + 1);
        if r == 0 { all } else { all & !(1 << (r - 1)) }
    } else if index & 1 == 1 {
        all
    } else {
        0
    }
}

/// Two-sided 95 % t quantile for `df` degrees of freedom.
fn t95(df: usize) -> f64 {
    const T: [f64; 12] = [
        0.0, 12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20,
    ];
    T.get(df).copied().unwrap_or(if df < 30 { 2.1 } else { 1.96 })
}

/// Mean and 95 % half-width of `xs`.
fn mean_ci(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    let m = xs.iter().sum::<f64>() / n as f64;
    if n < 2 {
        return (m, f64::NAN);
    }
    let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64;
    (m, t95(n - 1) * (var / n as f64).sqrt())
}

/// The pair summary: A (off) against B (on), paired by adjacent phases.
fn pair_summary(done: &[Done], all: u32) -> Option<String> {
    let note = invalid_note(done);
    let a: Vec<&Done> = done.iter().filter(|d| d.5 == 0 && d.0 != all).collect();
    let b: Vec<&Done> = done.iter().filter(|d| d.5 == 0 && d.0 == all).collect();
    let pairs = a.len().min(b.len());
    if pairs == 0 {
        return note.map(|n| format!("TARPON_AB summary: no valid pair. {n}"));
    }
    let line = |name: &str, f: fn(&Done) -> f64| {
        let (ma, ca) = mean_ci(&a.iter().map(|d| f(d)).collect::<Vec<_>>());
        let (mb, cb) = mean_ci(&b.iter().map(|d| f(d)).collect::<Vec<_>>());
        let diffs: Vec<f64> = (0..pairs).map(|i| f(b[i]) - f(a[i])).collect();
        let (md, cd) = mean_ci(&diffs);
        format!("{name}: A {ma:.1} +-{ca:.1}, B {mb:.1} +-{cb:.1}, B-A {md:+.1} +-{cd:.1}")
    };
    Some(format!(
        "TARPON_AB summary over {} A and {} B phases ({pairs} pairs; per real frame, ms): {}; {}; {}{}",
        a.len(),
        b.len(),
        line("frame", |d| d.1),
        line("GPU busy", |d| d.2),
        line("GPU idle waiting", |d| d.3),
        note.map(|n| format!(". {n}")).unwrap_or_default()
    ))
}

/// Whether a cycle's phases are all of one world: no phase with far more
/// real frames than the cycle's median or an ms per frame under half of it
/// (a menu or loading stretch inside the phase).
fn cycle_clean(c: &[Done]) -> bool {
    let med = |mut xs: Vec<f64>| {
        xs.sort_by(f64::total_cmp);
        xs[xs.len() / 2]
    };
    let ms = med(c.iter().map(|d| d.1).collect());
    let frames = med(c.iter().map(|d| d.4 as f64).collect());
    c.iter()
        .all(|d| d.1 >= 0.5 * ms && (d.4 as f64) <= 2.0 * frames.max(1.0))
}

/// The leave-one-out summary: per switch, the phases without it against the
/// all-on phase that opened the same cycle (differences over cycles); only
/// cycles without a blip count.
fn leave1_summary(done: &[Done], names: &[(String, u64, u64)]) -> Option<String> {
    let n = names.len();
    let note = invalid_note(done);
    let all_cycles: Vec<&[Done]> = done.chunks(n + 1).filter(|c| c.len() == n + 1).collect();
    let cycles: Vec<&[Done]> = all_cycles
        .iter()
        .copied()
        .filter(|c| c.iter().all(|d| d.5 == 0) && cycle_clean(c))
        .collect();
    let tail = note.as_ref().map(|n| format!(". {n}")).unwrap_or_default();
    if cycles.is_empty() {
        return Some(format!(
            "TARPON_AB leave1 summary: world cycles used: 0 of {}{}{tail}",
            all_cycles.len(),
            if note.is_some() { " (NO VERDICT: every switch's phases ran without a guard feature)" } else { "" }
        ));
    }
    let mut parts = Vec::new();
    for (j, (name, _, _)) in names.iter().enumerate() {
        let one = |f: fn(&Done) -> f64| {
            let d: Vec<f64> = cycles.iter().map(|c| f(&c[j + 1]) - f(&c[0])).collect();
            let (m, c) = mean_ci(&d);
            format!("{m:+.1} +-{c:.1}")
        };
        let (m, c) = mean_ci(
            &cycles
                .iter()
                .map(|c| c[j + 1].1 - c[0].1)
                .collect::<Vec<_>>(),
        );
        let verdict = if m.is_nan() || c.is_nan() || m.abs() <= c {
            "undecided"
        } else if m > 0.0 {
            "a PLUS (the frame is slower without it)"
        } else {
            "a MINUS (the frame is faster without it)"
        };
        parts.push(format!(
            "{name}: removing it changes frame {}, GPU busy {}, GPU idle {}: {verdict}",
            one(|d| d.1),
            one(|d| d.2),
            one(|d| d.3)
        ));
    }
    let (all_ms, all_ci) = mean_ci(&cycles.iter().map(|c| c[0].1).collect::<Vec<_>>());
    Some(format!(
        "TARPON_AB leave1 summary, world cycles used: {} of {} (all-on {:.1} +-{:.1} ms/real frame): {}{tail}",
        cycles.len(),
        all_cycles.len(),
        all_ms,
        all_ci,
        parts.join("; ")
    ))
}

/// One title `Present`, between frames: counts the frame and, when the
/// phase has run its period, closes it and starts the next.
pub(crate) fn tick() {
    if !active() {
        return;
    }
    let names = listed();
    let now = Instant::now();
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.began.get_or_insert(now);
    // The world has begun once real frames have taken more than 100 ms for
    // 5 s running (the run script's menus and loading run at 33 ms); the
    // phases start `TARPON_AB_START_S` after that.
    let world = match s.world_since {
        Some(w) => w,
        None => {
            let interval = s.last_tick.map(|t| now.duration_since(t).as_secs_f64() * 1e3);
            s.last_tick = Some(now);
            match interval {
                Some(ms) if ms > WORLD_FRAME_MS => {
                    let since = *s.slow_since.get_or_insert(now);
                    if now.duration_since(since).as_secs_f64() >= WORLD_SETTLE_S {
                        s.world_since = Some(now);
                        tracing::info!("TARPON_AB: the world has begun (frames over {WORLD_FRAME_MS} ms for {WORLD_SETTLE_S} s)");
                    }
                }
                _ => s.slow_since = None,
            }
            let Some(w) = s.world_since else { return };
            w
        }
    };
    if now.duration_since(world).as_secs_f64() < secs("TARPON_AB_START_S", 0.0) {
        return;
    }
    let Some(phase_began) = s.phase_began else {
        s.phase_began = Some(now);
        s.gpu_before = sample();
        s.frames = 0;
        set_mask(phase_mask(0, names.len()));
        return;
    };
    s.frames += 1;
    let wall = now.duration_since(phase_began).as_secs_f64();
    if wall < secs("TARPON_AB_PERIOD_S", 10.0) {
        return;
    }
    let n = s.frames.max(1) as f64;
    let gpu = sample();
    let d = |i: usize| gpu[i].saturating_sub(s.gpu_before[i]) as f64 / 1e6 / n;
    let (ms, busy, wait) = (wall * 1e3 / n, d(0), d(1));
    let m = phase_mask(s.index, names.len());
    let frames = s.frames;
    let off = guard_off();
    s.done.push((m, ms, busy, wait, frames, off));
    tracing::info!(
        "TARPON_AB phase {} (mask {:#b}): {:.1} s, {} real frames, {:.1} ms/real frame, GPU busy {:.1}, GPU idle waiting for work {:.1}{}",
        s.index,
        m,
        wall,
        s.frames,
        ms,
        busy,
        wait,
        if off != 0 {
            format!(" INVALID: GPU guard feature off ({})", guard_names(off))
        } else {
            String::new()
        }
    );
    let summary = if leave1() {
        leave1_summary(&s.done, names)
    } else {
        let all = phase_mask(1, names.len());
        pair_summary(&s.done, all)
    };
    if let Some(l) = summary {
        tracing::info!("{l}");
    }
    s.index += 1;
    s.phase_began = Some(now);
    s.frames = 0;
    s.gpu_before = gpu;
    set_mask(phase_mask(s.index, names.len()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_and_interval() {
        let (m, c) = mean_ci(&[10.0, 12.0, 14.0]);
        assert!((m - 12.0).abs() < 1e-9);
        assert!((c - 4.30 * 2.0 / 3f64.sqrt()).abs() < 1e-9);
        assert!(mean_ci(&[1.0]).1.is_nan());
    }

    #[test]
    fn unlisted_switch_follows_the_environment_not_the_mask() {
        static SW: Switch = Switch::new("TARPON_AB_TEST_UNSET");
        set_mask(u32::MAX);
        assert!(!SW.on());
        set_mask(0);
    }

    #[test]
    fn unlisted_value_switch_is_its_default() {
        static SW: ValueSwitch = ValueSwitch::new("TARPON_AB_TEST_VALUE");
        assert_eq!(SW.get(7), 7);
    }

    #[test]
    fn leave1_masks_rotate_through_all_on_and_each_off() {
        // Not through the environment: the pair mode's masks, then leave-one-out's by hand.
        assert_eq!(phase_mask(0, 3), 0);
        assert_eq!(phase_mask(1, 3), 0b111);
    }

    #[test]
    fn a_cycle_with_a_blip_is_left_out_and_the_count_is_told() {
        let names = vec![("A".to_string(), 0, 1), ("B".to_string(), 0, 1)];
        let mut done: Vec<Done> = Vec::new();
        for i in 0..3 {
            done.push((0b11, 300.0, 100.0, 50.0, 30, 0));
            done.push((0b10, 310.0 + i as f64, 100.0, 50.0, 30, 0));
            done.push((0b01, 290.0, 100.0, 50.0, 30, 0));
        }
        // A cycle whose last phase was mostly a loading screen: 70 frames at 140 ms.
        done.push((0b11, 300.0, 100.0, 50.0, 30, 0));
        done.push((0b10, 310.0, 100.0, 50.0, 30, 0));
        done.push((0b01, 140.0, 100.0, 50.0, 70, 0));
        let line = leave1_summary(&done, &names).unwrap();
        assert!(line.contains("world cycles used: 3 of 4"), "{line}");
    }

    #[test]
    fn leave1_summary_names_a_plus_and_a_minus() {
        let names = vec![("A".to_string(), 0, 1), ("B".to_string(), 0, 1)];
        // cycles of [all, minus A, minus B]: removing A costs 20 ms, removing B saves 20 ms.
        let mut done = Vec::new();
        for _ in 0..4 {
            done.push((0b11, 300.0, 100.0, 50.0, 30, 0));
            done.push((0b10, 320.0, 100.0, 70.0, 30, 0));
            done.push((0b01, 280.0, 100.0, 30.0, 30, 0));
        }
        // One wiggle so the intervals are not degenerate.
        done[3].1 += 1.0;
        let line = leave1_summary(&done, &names).unwrap();
        assert!(line.contains("A: removing it changes frame +"), "{line}");
        assert!(line.contains("world cycles used: 4 of 4"), "{line}");
        assert!(line.contains("a PLUS"), "{line}");
        assert!(line.contains("a MINUS"), "{line}");
    }

    /// The run that lost ray tracing 5.5 s in (rtpre-group, 16 Dec): the guard dropped Metal ray tracing in
    /// phase 0, so every phase is invalid and the summary gives no verdict.
    #[test]
    fn phases_after_a_guard_feature_went_off_are_invalid_and_no_verdict_is_given() {
        use tarpon_metal::gpu_guard::feature;
        let names = vec![("A".to_string(), 0, 1), ("B".to_string(), 0, 1)];
        let mut done: Vec<Done> = Vec::new();
        for _ in 0..4 {
            done.push((0b11, 300.0, 100.0, 50.0, 30, feature::RT_METAL));
            done.push((0b10, 320.0, 100.0, 70.0, 30, feature::RT_METAL));
            done.push((0b01, 280.0, 100.0, 30.0, 30, feature::RT_METAL));
        }
        let line = leave1_summary(&done, &names).unwrap();
        assert!(line.contains("world cycles used: 0 of 4"), "{line}");
        assert!(line.contains("NO VERDICT"), "{line}");
        assert!(line.contains("INVALID PHASES: 12 of 12"), "{line}");
        assert!(line.contains("Metal ray tracing"), "{line}");
        assert!(!line.contains("MINUS") && !line.contains("PLUS"), "{line}");
    }

    #[test]
    fn cycles_before_the_guard_dropped_a_feature_still_count() {
        use tarpon_metal::gpu_guard::feature;
        let names = vec![("A".to_string(), 0, 1), ("B".to_string(), 0, 1)];
        let mut done: Vec<Done> = Vec::new();
        for _ in 0..3 {
            done.push((0b11, 300.0, 100.0, 50.0, 30, 0));
            done.push((0b10, 320.0, 100.0, 70.0, 30, 0));
            done.push((0b01, 280.0, 100.0, 30.0, 30, 0));
        }
        done[3].1 += 1.0;
        // The cycle in which the feature went off (the first phase of it still ran with all on) and the phase after.
        done.push((0b11, 300.0, 100.0, 50.0, 30, 0));
        done.push((0b10, 100.0, 100.0, 70.0, 30, feature::RAYS));
        done.push((0b01, 100.0, 100.0, 30.0, 30, feature::RAYS));
        done.push((0b11, 100.0, 100.0, 50.0, 30, feature::RAYS));
        let line = leave1_summary(&done, &names).unwrap();
        assert!(line.contains("world cycles used: 3 of 4"), "{line}");
        assert!(line.contains("INVALID PHASES: 3 of 13"), "{line}");
        assert!(line.contains("from phase 10 on"), "{line}");
        assert!(line.contains("title ray passes"), "{line}");
        assert!(invalid_note(&done[..10]).is_none());
    }

    #[test]
    fn the_pair_summary_leaves_invalid_phases_out() {
        use tarpon_metal::gpu_guard::feature;
        let all = 0b1;
        let done: Vec<Done> = vec![
            (0, 300.0, 100.0, 50.0, 30, 0),
            (all, 290.0, 100.0, 50.0, 30, 0),
            (0, 100.0, 100.0, 50.0, 30, feature::RT_METAL),
            (all, 100.0, 100.0, 50.0, 30, feature::RT_METAL),
        ];
        let line = pair_summary(&done, all).unwrap();
        assert!(line.contains("1 pairs"), "{line}");
        assert!(line.contains("INVALID PHASES: 2 of 4"), "{line}");
        let none = pair_summary(&done[2..], all).unwrap();
        assert!(none.contains("no valid pair"), "{none}");
    }
}
