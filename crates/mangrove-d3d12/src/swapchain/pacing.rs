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
//! again and never settle (`docs/slow-switches.md`).

use std::time::Duration;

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

/// What `MANGROVE_PACING_HOLD` says, read once.
pub(crate) fn hold_mode() -> u8 {
    static ONCE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        let mode = mode_of(&std::env::var(HOLD).unwrap_or_default());
        if mode != 0 {
            let line = format!(
                "mangrove-d3d12: {HOLD}={}: a present whose drawable came late keeps its GPU end in \
                 the cadence's run and the period holds across it{}",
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
            Self::Gpu(cadence) => cadence.period,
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
        }
        self.last = Some((frame, end));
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
