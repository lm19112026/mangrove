//! `MANGROVE_PRESENT_PACING=gpu` (#1212; off by default): each present asks
//! Metal to show its drawable no sooner than one frame period after the
//! drawable before (`presentDrawable:afterMinimumDuration:`), the period
//! taken from when the GPU finished consecutive presents.
//!
//! Ported from BareMetalVI's `BAREMETAL_PRESENT_PACING=gpu` (#830, by
//! `bulbulogludemir`, GPL-3.0): `GpuCadence` and its bounds are theirs. It
//! came out of BareMetalVI #812: on an M5 Max, windowed, the GPU dropped to
//! its idle clock about 95 s into the world whenever presents went out back
//! to back with the GPU saturated, and pacing that left the GPU idle between
//! frames kept the clock up. Their present delay of 100 ms or more did, and
//! so did a fixed 220 ms `afterMinimumDuration`. Pacing from the present
//! interval itself fed on its own delay, so this one keys on GPU completion.
//!
//! Here a present runs and waits on the presenting thread
//! (`SwapChain::present`), so the GPU's end time of its command buffer is
//! known before the next present. A present that waited for its drawable is
//! not a sample: with every drawable queued, its completion follows the
//! display, and the period would hold itself up (the ratchet #1062 took out
//! of frame generation). Leaving it out breaks the run of consecutive
//! frames, which BareMetalVI's rule for a skipped frame turns into no
//! pacing until two consecutive presents have completed again.
//!
//! `MANGROVE_PACING_HOLD` (`=1`, `=check`; off by default) changes that last
//! step: the late present's GPU end is noted as the cadence's last present
//! without sampling it, so the period holds across it and the next
//! consecutive present still gives a sample. Without it, runs whose drawables
//! come late often (kept clears, merged blits) drop the period again and
//! again and never settle (`docs/slow-switches.md`). Measured on 8 Dec: the
//! hold latches a period above the frame time for good (+60 ms/frame); do not
//! use it, `MANGROVE_PACING_FREE` replaces it.

//! `MANGROVE_PACING_FREE` (`=1`, `=check`; off by default) is the fix for the
//! latch that hold turned out to be (`docs/slow-switches.md`, section 6): with the pacer on, the
//! GPU's ends are no sample of the title's frame time any more (a frame's
//! present blit starts after its drawable, which comes `period` after the one
//! before), so a period above the real frame time `T` feeds on itself and no
//! sample can lower it. Free mode takes `T` from the title thread's own
//! presents (entry to entry, less the time it sat asking for a drawable), asks
//! for only `factor * T` (`factor <= 0.9`, so the display outruns the title
//! and the drawables never queue up behind the pacer), halves `factor` at
//! every late drawable and lets it creep back by 0.02 a clean present. Below
//! 0.2 the pacer is off until clean presents bring it back.

use std::time::{Duration, Instant};

/// The switch.
pub(crate) const SWITCH: &str = "MANGROVE_PRESENT_PACING";

/// The hold's switch (`MANGROVE_PACING_HOLD`).
pub(crate) const HOLD: &str = "MANGROVE_PACING_HOLD";

/// A present whose drawable took longer than this to come waited for the
/// display, not for the GPU.
pub(crate) const DRAWABLE_WAIT: Duration = Duration::from_millis(2);

/// What a value of `MANGROVE_PACING_HOLD` says: 0 off, 1 hold the period
/// across a present whose drawable came late, 2 check (count them, hold
/// nothing).
fn mode_of(value: &str) -> u8 {
    match value.trim() {
        "1" => 1,
        "check" => 2,
        _ => 0,
    }
}

/// The free period's switch (`MANGROVE_PACING_FREE`).
pub(crate) const FREE: &str = "MANGROVE_PACING_FREE";

/// The highest share of the frame time a free-mode present asks to wait.
const FREE_MAX: f64 = 0.9;
/// Below this share free mode asks for no wait at all.
const FREE_MIN: f64 = 0.2;
/// What a clean present adds to the share.
const FREE_STEP: f64 = 0.02;

/// What `MANGROVE_PACING_FREE` says, read once: 0 off, 1 on, 2 check (the
/// period and share are kept and counted, the old period is still used).
pub(crate) fn free_mode() -> u8 {
    static ONCE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        let mode = mode_of(&std::env::var(FREE).unwrap_or_default());
        if mode != 0 {
            let line = format!(
                "mangrove-d3d12: {FREE}={}: the pacer's period is the title's own frame time (present to                  present less the wait for drawables) and it asks for at most {:.0}% of it{}",
                mode_name(mode),
                FREE_MAX * 100.0,
                if mode == 1 { "" } else { " (check: kept and counted, the GPU-end period is used)" }
            );
            tracing::info!("{line}");
            eprintln!("{line}");
        }
        mode
    })
}

/// What `MANGROVE_PACING_HOLD` says, read once.
pub(crate) fn hold_mode() -> u8 {
    static ONCE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        let mode = mode_of(&std::env::var(HOLD).unwrap_or_default());
        if mode != 0 {
            let line = format!(
                "mangrove-d3d12: {HOLD}={}: a present whose drawable came late keeps its GPU end in \
                 the cadence's run and the period holds across it (it can latch the period above the frame time: \
                 use MANGROVE_PACING_FREE){}",
                mode_name(mode),
                if mode == 1 {
                    ""
                } else {
                    " (check: counted, nothing held)"
                }
            );
            tracing::info!("{line}");
            eprintln!("{line}");
        }
        mode
    })
}

/// The hold's mode as `MANGROVE_PACING_HOLD` names it, for the log line.
fn mode_name(mode: u8) -> &'static str {
    if mode == 1 { "1" } else { "check" }
}

/// How a swap chain paces its presents.
#[derive(Default)]
pub(crate) enum Pacing {
    /// Presents as the sync interval (or frame generation's pace) says.
    #[default]
    Off,
    /// `gpu`: at least the period of the GPU's completions apart.
    Gpu(GpuCadence),
}

impl Pacing {
    /// `gpu` paces; anything else, unset included, does not.
    pub(crate) fn from_switch(value: &str) -> Self {
        match value.trim() {
            "gpu" => Self::Gpu(GpuCadence::default()),
            _ => Self::Off,
        }
    }

    /// The switch as it is set now (read for each swap chain made).
    pub(crate) fn from_env() -> Self {
        let pacing = Self::from_switch(&std::env::var(SWITCH).unwrap_or_default());
        if matches!(pacing, Self::Gpu(_)) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::info!(
                    "mangrove-d3d12: {SWITCH}=gpu: presents are shown at least the GPU's frame period apart"
                );
                eprintln!(
                    "mangrove-d3d12: {SWITCH}=gpu: presents are shown at least the GPU's frame period apart"
                );
            });
        }
        pacing
    }

    /// The least time, in seconds, the next drawable should wait after the
    /// one before it was shown, if any.
    pub(crate) fn period(&self) -> Option<f64> {
        match self {
            Self::Off => None,
            Self::Gpu(cadence) => {
                if free_mode() == 1 {
                    cadence.free_ask()
                } else {
                    cadence.period
                }
            }
        }
    }

    /// The cadence, when pacing from the GPU.
    pub(crate) fn cadence(&mut self) -> Option<&mut GpuCadence> {
        match self {
            Self::Off => None,
            Self::Gpu(cadence) => Some(cadence),
        }
    }
}

/// When the GPU finished the presents, and the period they give.
#[derive(Default, Debug)]
pub(crate) struct GpuCadence {
    /// The last present recorded and the GPU's end of it, in seconds.
    last: Option<(u64, f64)>,
    /// The smoothed time between consecutive presents' ends, in seconds.
    period: Option<f64>,
    /// Free mode: when the last present began and how long it sat asking for
    /// a drawable, and the title's frame time they give (smoothed, seconds).
    free_last: Option<(Instant, f64)>,
    free_period: Option<f64>,
    /// Free mode: the share of the frame time asked for (0 is read as
    /// [`FREE_MAX`] before the first late drawable).
    free_share: f64,
    /// Whether the present before asked for a wait.
    pub(crate) asked_before: bool,
    /// Modelled display time of the last present with a known end, seconds.
    model_shown: f64,
    /// Seconds the last present was modelled held, for the caller to count.
    pub(crate) last_held: f64,
}

impl GpuCadence {
    /// Notes that present `frame` (counting up) ended on the GPU at `end`
    /// seconds. Two consecutive presents less than a second apart give a
    /// sample, bounded to 1/240 to 0.25 s, and the period moves a quarter
    /// of the way towards it. Any other pair (a present skipped, failed or
    /// left out, or a pause) leaves no period until the next pair.
    pub(crate) fn record(&mut self, frame: u64, end: f64) {
        if !end.is_finite() || end <= 0.0 {
            return;
        }
        if let Some((previous_frame, previous_end)) = self.last {
            if frame <= previous_frame || end <= previous_end {
                return;
            }
            // Present blits mark the end of frames. Their spacing covers all
            // work between presents, rather than timing only the copy into
            // the drawable.
            let elapsed = end - previous_end;
            let had = self.period.is_some();
            self.period = if frame == previous_frame + 1 && elapsed < 1.0 {
                let sample = elapsed.clamp(1.0 / 240.0, 0.250);
                Some(
                    self.period
                        .map_or(sample, |period| period * 0.75 + sample * 0.25),
                )
            } else {
                // Skip a hidden, failed or paused frame as a cadence sample.
                None
            };
            if had && self.period.is_none() {
                crate::submit::add(crate::submit::S::PacerRebuilds, 1);
            }
        }
        self.last = Some((frame, end));
    }

    /// Free mode: present `n` begins at `now`. Its frame time is the time
    /// since the present before began, less what that one spent asking for
    /// a drawable; a pause (a second or more) is no sample.
    pub(crate) fn free_enter(&mut self, now: Instant) {
        if let Some((before, blocked)) = self.free_last {
            let t = now.duration_since(before).as_secs_f64() - blocked;
            if t > 0.0 && t < 1.0 {
                let t = t.clamp(1.0 / 240.0, 0.250);
                self.free_period = Some(
                    self.free_period
                        .map_or(t, |period| period * 0.75 + t * 0.25),
                );
            }
        }
    }

    /// Free mode: the present that began at `now` sat `blocked` seconds
    /// asking for a drawable (`late`: it took at least [`DRAWABLE_WAIT`]).
    pub(crate) fn free_leave(&mut self, now: Instant, blocked: f64, late: bool) {
        self.free_last = Some((now, blocked));
        if self.free_share == 0.0 {
            self.free_share = FREE_MAX;
        }
        self.free_share = if late {
            self.free_share * 0.5
        } else {
            (self.free_share + FREE_STEP).min(FREE_MAX)
        };
    }

    /// Free mode: the wait to ask for, seconds, if any.
    pub(crate) fn free_ask(&self) -> Option<f64> {
        let share = if self.free_share == 0.0 {
            FREE_MAX
        } else {
            self.free_share
        };
        self.free_period
            .filter(|_| share >= FREE_MIN)
            .map(|t| t * share)
    }

    /// The free period and share, for the line (seconds, share).
    pub(crate) fn free_state(&self) -> (f64, f64) {
        (
            self.free_period.unwrap_or(0.0),
            if self.free_share == 0.0 {
                FREE_MAX
            } else {
                self.free_share
            },
        )
    }

    /// The pacer's cost, modelled: the present ended on the GPU at `end`
    /// seconds and asked to be shown `asked` seconds after the one before
    /// (0: at once). Metal shows it at the later of its end and that, so it
    /// was held for the difference. Display sync is not modelled: this is the
    /// pacer's own share, and a lower bound where the display also waits.
    /// Returns the seconds held.
    pub(crate) fn model_held(&mut self, end: f64, asked: f64) -> f64 {
        if !end.is_finite() || end <= 0.0 {
            return 0.0;
        }
        let shown = if asked > 0.0 {
            end.max(self.model_shown + asked)
        } else {
            end
        };
        // A shown time far past the end is a modelling gap (a pause).
        let held = if shown - end < 1.0 { shown - end } else { 0.0 };
        self.model_shown = if held > 0.0 || asked > 0.0 {
            shown.min(end + 1.0)
        } else {
            end
        };
        self.last_held = held;
        held
    }

    /// Notes that present `frame` ended on the GPU at `end` seconds while
    /// its drawable came late (`MANGROVE_PACING_HOLD`): it is the cadence's
    /// last present, so the next consecutive present still gives a sample,
    /// but its end is no sample itself and the period holds across it.
    pub(crate) fn note_missed(&mut self, frame: u64, end: f64) {
        if !end.is_finite() || end <= 0.0 {
            return;
        }
        if let Some((previous_frame, previous_end)) = self.last
            && (frame <= previous_frame || end <= previous_end)
        {
            return;
        }
        self.last = Some((frame, end));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// BareMetalVI's `gpu_cadence_smooths_and_bounds_consecutive_completions`.
    #[test]
    fn gpu_cadence_smooths_and_bounds_consecutive_completions() {
        let mut cadence = GpuCadence::default();
        cadence.record(1, 1.0);
        assert_eq!(cadence.period, None);
        cadence.record(2, 1.125);
        assert_eq!(cadence.period, Some(0.125));
        cadence.record(3, 1.625);
        assert_eq!(cadence.period, Some(0.15625));
        cadence.record(4, f64::NAN);
        cadence.record(2, 1.75);
        cadence.record(4, 1.5);
        assert_eq!(cadence.last, Some((3, 1.625)));
        cadence.record(5, 1.75);
        assert_eq!(cadence.period, None);
        cadence.record(6, 1.751);
        assert_eq!(cadence.period, Some(1.0 / 240.0));
        cadence.record(7, 3.0);
        assert_eq!(cadence.period, None);
    }

    /// BareMetalVI's `pacing_requires_an_explicit_mode`, without their
    /// `complete` mode: our presents already wait for their blit.
    #[test]
    fn pacing_requires_an_explicit_mode() {
        for value in ["", "off", "0", "1", "unknown", "complete"] {
            assert!(matches!(Pacing::from_switch(value), Pacing::Off), "{value}");
        }
        assert!(matches!(Pacing::from_switch("gpu"), Pacing::Gpu(_)));
        assert!(matches!(Pacing::from_switch(" gpu "), Pacing::Gpu(_)));
    }

    /// A present left out (one that waited for its drawable) stops the
    /// pacing until two consecutive presents have ended again, so a held
    /// display can never keep the period up.
    #[test]
    fn a_present_left_out_stops_the_pacing_until_two_more_end() {
        let near = |period: Option<f64>, expected: f64| {
            period.is_some_and(|p| (p - expected).abs() < 1e-9)
        };
        let mut cadence = GpuCadence::default();
        cadence.record(1, 10.0);
        assert_eq!(cadence.period, None, "one present gives no period");
        cadence.record(2, 10.1);
        cadence.record(3, 10.2);
        assert!(near(cadence.period, 0.1), "{:?}", cadence.period);
        // Present 4 waited for its drawable and was not recorded.
        cadence.record(5, 10.5);
        assert_eq!(cadence.period, None, "unpaced after a gap");
        cadence.record(6, 10.55);
        assert!(near(cadence.period, 0.05), "{:?}", cadence.period);
        assert!(near(Pacing::Gpu(cadence).period(), 0.05));
        assert_eq!(Pacing::Off.period(), None);
    }

    /// `MANGROVE_PACING_HOLD`: a late present kept in the run with its GPU
    /// end holds the period across it, and the next consecutive present
    /// still samples from it; the guards of [`GpuCadence::record`] stand.
    #[test]
    fn a_late_present_holds_the_period_when_the_hold_is_on() {
        let near = |period: Option<f64>, expected: f64| {
            period.is_some_and(|p| (p - expected).abs() < 1e-9)
        };
        let mut cadence = GpuCadence::default();
        cadence.record(1, 10.0);
        cadence.record(2, 10.1);
        cadence.record(3, 10.2);
        assert!(near(cadence.period, 0.1), "{:?}", cadence.period);
        // Present 4 waited for its drawable: noted, not sampled.
        cadence.note_missed(4, 10.5);
        assert!(near(cadence.period, 0.1), "{:?}", cadence.period);
        // Present 5 is consecutive with it and samples from it.
        cadence.record(5, 10.65);
        assert!(
            near(cadence.period, 0.1 * 0.75 + 0.15 * 0.25),
            "{:?}",
            cadence.period
        );
        // A noted present that ends no later than its before moves nothing,
        // as in `record`: the run breaks and the period starts again.
        cadence.note_missed(6, 10.6);
        assert_eq!(cadence.last, Some((5, 10.65)));
        cadence.record(7, 10.8);
        assert_eq!(cadence.period, None, "a gap leaves no period");
        cadence.record(8, 10.9);
        assert!(near(cadence.period, 0.1), "{:?}", cadence.period);
        // A non-finite or empty end is no note at all.
        cadence.note_missed(9, f64::NAN);
        assert_eq!(cadence.last, Some((8, 10.9)));
    }

    /// How the three ways to derive the period behave in a title whose
    /// frames take 70 to 150 ms of its own time (110 on average, a fixed
    /// pseudo-random run), three drawables, a present that waits for its
    /// frame, and a period seeded by a loading hitch of 177 ms (what
    /// `n14-c-pacing` started with). Returns the mean frame time of the last
    /// 200 frames and the asked wait at the end.
    fn simulate(kind: u8) -> (f64, f64) {
        let mut seed = 12345u64;
        let mut own = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            0.070 + 0.080 * ((seed >> 33) as f64 / (1u64 << 31) as f64)
        };
        let mut cadence = GpuCadence::default();
        let t0 = Instant::now();
        let at = |s: f64| t0 + Duration::from_secs_f64(s);
        // The seed: consecutive ends 177 ms apart.
        cadence.record(1, 100.0);
        cadence.record(2, 100.177);
        cadence.record(3, 100.354);
        let mut shown = [100.354f64; 3];
        let mut entry = 100.4;
        let mut frames = Vec::new();
        let mut last_end = 100.354;
        for n in 4u64..1000 {
            if kind == 2 {
                cadence.free_enter(at(entry - 100.0));
            }
            let ask = match kind {
                2 => cadence.free_ask().unwrap_or(0.0),
                _ => cadence.period.unwrap_or(0.0),
            };
            // Drawable n comes when the display moved on from n - 3.
            let acquired = entry.max(shown[(n % 3) as usize]);
            let blocked = acquired - entry;
            let end = acquired + 0.002;
            let display = end.max(shown[((n + 2) % 3) as usize] + ask);
            shown[(n % 3) as usize] = display;
            let late = blocked >= DRAWABLE_WAIT.as_secs_f64();
            match kind {
                0 => {
                    if late {
                        cadence.note_missed(n, end);
                    } else {
                        cadence.record(n, end);
                    }
                }
                1 => {
                    if !late {
                        cadence.record(n, end);
                    }
                }
                _ => {
                    cadence.free_leave(at(entry - 100.0), blocked, late);
                }
            }
            frames.push(end - last_end);
            last_end = end;
            entry = end + own();
        }
        let tail = &frames[frames.len() - 200..];
        (
            tail.iter().sum::<f64>() / 200.0,
            match kind {
                2 => cadence.free_ask().unwrap_or(0.0),
                _ => cadence.period.unwrap_or(0.0),
            },
        )
    }

    /// The hold keeps a period above the frame time for good (the frame
    /// time follows it); the plain run's drop of the period lets frames go
    /// back to their own time; the free period never delays the title.
    #[test]
    fn the_hold_latches_and_the_free_period_does_not() {
        let (held, held_period) = simulate(0);
        let (plain, _) = simulate(1);
        let (free, free_ask) = simulate(2);
        // The title's own frames average 112 ms (110 and the blit).
        assert!(
            held > 0.140 && held_period > 0.140,
            "hold: {held} {held_period}"
        );
        assert!(plain < 0.120, "plain: {plain}");
        assert!((free - plain).abs() < 0.001, "free {free} plain {plain}");
        assert!(free_ask <= 0.152 * FREE_MAX, "free ask {free_ask}");
    }

    /// The modelled hold: a ready frame is shown at the later of its end and
    /// the last shown time plus the ask.
    #[test]
    fn the_pacer_holds_a_ready_frame_up_to_its_ask() {
        let mut c = GpuCadence::default();
        assert_eq!(c.model_held(10.0, 0.0), 0.0);
        // Ends 50 ms later, asked 100 ms after the last shown: held 50 ms.
        let held = c.model_held(10.05, 0.1);
        assert!((held - 0.1 + 0.05).abs() < 1e-9, "{held}");
        // Ends after the ask: not held.
        assert_eq!(c.model_held(10.5, 0.1), 0.0);
    }

    /// Free mode: a late drawable halves the share, below the cut-off the
    /// pacer asks for nothing, clean presents bring it back.
    #[test]
    fn the_free_share_backs_off_at_once_and_creeps_back() {
        let t0 = Instant::now();
        let mut c = GpuCadence::default();
        for i in 0..4 {
            let now = t0 + Duration::from_millis(100 * i);
            c.free_enter(now);
            c.free_leave(now, 0.0, false);
        }
        let ask = c.free_ask().unwrap();
        assert!((ask - 0.1 * FREE_MAX).abs() < 1e-3, "{ask}");
        let now = t0 + Duration::from_millis(400);
        c.free_enter(now);
        c.free_leave(now, 0.05, true);
        c.free_leave(now, 0.05, true);
        c.free_leave(now, 0.05, true);
        assert!(c.free_ask().is_none(), "cut off");
        for _ in 0..40 {
            c.free_leave(now, 0.0, false);
        }
        assert!(c.free_ask().is_some(), "back");
    }

    /// The hold's switch values.
    #[test]
    fn the_hold_switch_reads_one_or_check() {
        for (value, mode) in [
            ("", 0),
            ("0", 0),
            ("1", 1),
            ("check", 2),
            ("2", 0),
            (" hold ", 0),
            ("1 ", 1),
        ] {
            assert_eq!(mode_of(value), mode, "{value:?}");
        }
        assert_eq!(mode_name(1), "1");
        assert_eq!(mode_name(2), "check");
    }
}
