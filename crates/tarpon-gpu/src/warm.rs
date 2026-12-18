//! When presentation is steady (`TARPON_PREP_AHEAD_WARM`): frames presented
//! since the last gap in presentation, from the frame count seen at the
//! calls. Plain `std`.

/// A gap in presentation (a loading screen), in milliseconds.
pub(crate) const GAP_MS: u64 = 500;

/// The frames of steady presentation before prep-ahead starts
/// (`TARPON_PREP_AHEAD_WARM`): the value if the variable is set (0: always),
/// else 0. Off by default since the landing wait holds both lanes
/// (`TARPON_D3D12_CPU_WAIT_ALL_LANES`, the cause of the load fault); kept
/// for manual use, [`DEFAULT_FRAMES`] is a sensible value.
pub(crate) fn frames_needed(value: Option<&str>, _refresh_behind: bool) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
}

/// About ten seconds of frames.
#[allow(dead_code)]
pub(crate) const DEFAULT_FRAMES: u64 = 300;

/// With `TARPON_PREP_AHEAD_WARM_SLOW=1`: a gap is also at least this many
/// times the typical (median) frame interval, so frames that are themselves
/// slow (a frame of 600 ms is no loading screen) do not reset the count.
pub(crate) const SLOW_GAP_FACTOR: u64 = 4;

/// With `TARPON_PREP_AHEAD_WARM_SLOW=1`: the count also counts as reached once
/// this many frames have come since the last gap and as much time as the
/// frames asked for would take at 30 fps ([`MS_PER_FRAME`] each).
pub(crate) const MIN_TIMED_FRAMES: u64 = 8;
pub(crate) const MS_PER_FRAME: u64 = 33;

/// The recent frame intervals kept for the typical one.
const RECENT: usize = 8;

#[derive(Debug)]
pub(crate) struct Warm {
    /// The frame count at the last call, and when it last changed.
    last_frames: u64,
    last_change_ms: u64,
    /// The frame count at the end of the last gap.
    base: u64,
    seen: bool,
    /// `TARPON_PREP_AHEAD_WARM_SLOW=1`: the gap threshold follows the frame
    /// interval, and the time since the gap's end is kept.
    slow: bool,
    /// When the last gap ended (the first frame after it came).
    gap_end_ms: u64,
    /// The last frame intervals, ms (a ring).
    recent: [u64; RECENT],
    recent_n: usize,
}

impl Warm {
    pub(crate) const fn new() -> Warm {
        Warm {
            last_frames: 0,
            last_change_ms: 0,
            base: 0,
            seen: false,
            slow: false,
            gap_end_ms: 0,
            recent: [0; RECENT],
            recent_n: 0,
        }
    }

    /// Turns the slow-frame rules ([`SLOW_GAP_FACTOR`]) on or off.
    pub(crate) fn set_slow(&mut self, on: bool) {
        self.slow = on;
    }

    /// The median of the recent frame intervals, 0 while none is known.
    fn typical_ms(&self) -> u64 {
        let n = self.recent_n.min(RECENT);
        if n == 0 {
            return 0;
        }
        let mut v = self.recent;
        v[..n].sort_unstable();
        v[n / 2]
    }

    /// The interval after which no frame is a gap: [`GAP_MS`], and with the
    /// slow-frame rules at least [`SLOW_GAP_FACTOR`] typical intervals.
    fn gap_ms(&self) -> u64 {
        if self.slow {
            GAP_MS.max(SLOW_GAP_FACTOR * self.typical_ms())
        } else {
            GAP_MS
        }
    }

    /// The milliseconds since the last gap ended, as of `now_ms`.
    pub(crate) fn since_gap_ms(&self, now_ms: u64) -> u64 {
        now_ms.saturating_sub(self.gap_end_ms)
    }

    /// Whether presentation has been steady for `need` frames, or (with the
    /// slow-frame rules) for [`MIN_TIMED_FRAMES`] frames and as long as
    /// `need` frames take at 30 fps: a world that runs below 5 fps must not
    /// need minutes to count as steady.
    pub(crate) fn warm(&mut self, frames: u64, now_ms: u64, need: u64) -> bool {
        let n = self.observe(frames, now_ms);
        n >= need
            || (self.slow
                && n >= MIN_TIMED_FRAMES
                && self.since_gap_ms(now_ms) >= need.saturating_mul(MS_PER_FRAME))
    }

    /// The frames presented since the last gap, as of `now_ms` with `frames`
    /// presented so far: 0 while a gap lasts.
    pub(crate) fn observe(&mut self, frames: u64, now_ms: u64) -> u64 {
        if !self.seen {
            self.seen = true;
            (self.last_frames, self.last_change_ms, self.base) = (frames, now_ms, frames);
            self.gap_end_ms = now_ms;
            return 0;
        }
        let gap = self.gap_ms();
        if frames != self.last_frames {
            let dt = now_ms.saturating_sub(self.last_change_ms);
            if dt >= gap {
                // Frames come again after a gap: this one is the first.
                self.base = self.last_frames;
                self.gap_end_ms = now_ms;
            }
            if self.slow {
                // Gaps too: the median shrugs one off, and a world that
                // runs slower than the threshold catches up with it.
                let per = dt / frames.saturating_sub(self.last_frames).max(1);
                self.recent[self.recent_n % RECENT] = per;
                self.recent_n += 1;
            }
            self.last_frames = frames;
            self.last_change_ms = now_ms;
        } else if now_ms.saturating_sub(self.last_change_ms) >= gap {
            // A gap now.
            self.base = frames;
            self.gap_end_ms = now_ms;
            return 0;
        }
        frames.saturating_sub(self.base)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_frames_are_no_gap_and_time_counts_as_steady() {
        // As the default: frames of 600 ms reset the count every time.
        let mut plain = Warm::new();
        let mut slow = Warm::new();
        slow.set_slow(true);
        let (mut t, mut n) = (0u64, 1000u64);
        plain.observe(n, t);
        slow.observe(n, t);
        // Steady 30 fps first: the typical interval is known.
        for _ in 0..20 {
            t += 33;
            n += 1;
            plain.observe(n, t);
            slow.observe(n, t);
        }
        // A loading screen of 5 s is a gap for both.
        t += 5_000;
        n += 1;
        assert_eq!(plain.observe(n, t), 1);
        assert_eq!(slow.observe(n, t), 1);
        // The world then runs at 600 ms a frame.
        let mut p = 0;
        let mut s = 0;
        for _ in 0..40 {
            t += 600;
            n += 1;
            p = plain.observe(n, t);
            s = slow.observe(n, t);
        }
        // The default resets on every frame; the slow rules count them once
        // the typical interval has caught up (a few slow frames).
        assert_eq!(p, 1);
        assert!(s >= 30, "{s}");
        // 300 frames would take 3 minutes here: the time criterion (300 x 33 ms
        // = 9.9 s) holds the gate open after 8 frames and 9.9 s.
        let mut w = Warm::new();
        w.set_slow(true);
        let (mut t, mut n) = (0u64, 0u64);
        let mut first_warm = None;
        for i in 0..40 {
            t += 600;
            n += 1;
            if w.warm(n, t, 300) && first_warm.is_none() {
                first_warm = Some(i);
            }
        }
        let i = first_warm.expect("warm by time");
        assert!((15..=20).contains(&i), "{i}");
        // Not warm without the switch at the same pace.
        let mut d = Warm::new();
        let (mut t, mut n) = (0u64, 0u64);
        for _ in 0..40 {
            t += 600;
            n += 1;
            assert!(!d.warm(n, t, 300));
        }
    }

    #[test]
    fn a_loading_screen_after_slow_frames_is_still_a_gap() {
        let mut w = Warm::new();
        w.set_slow(true);
        let (mut t, mut n) = (0u64, 0u64);
        for _ in 0..30 {
            t += 600;
            n += 1;
            w.observe(n, t);
        }
        assert!(w.observe(n, t) >= 29);
        // 4 x 600 ms = 2.4 s without a frame: a gap.
        assert_eq!(w.observe(n, t + 2_500), 0);
        t += 8_000;
        n += 1;
        assert_eq!(w.observe(n, t), 1);
        assert_eq!(w.since_gap_ms(t), 0);
    }

    #[test]
    fn warm_up_is_off_unless_asked_for() {
        assert_eq!(frames_needed(None, true), 0);
        assert_eq!(frames_needed(None, false), 0);
        assert_eq!(frames_needed(Some("0"), true), 0);
        assert_eq!(frames_needed(Some(" 120 "), true), 120);
        assert_eq!(frames_needed(Some("120"), false), 120);
        // Not a number: as unset.
        assert_eq!(frames_needed(Some("x"), true), 0);
    }

    #[test]
    fn a_loading_screen_resets_the_count_and_steady_frames_raise_it() {
        let mut w = Warm::new();
        // First seen at frame 1000: nothing counted yet.
        assert_eq!(w.observe(1000, 0), 0);
        // Steady frames every 33 ms.
        let mut t = 0;
        let mut n = 1000;
        for _ in 0..300 {
            t += 33;
            n += 1;
            w.observe(n, t);
        }
        assert_eq!(w.observe(n, t), 300);
        // A loading screen: no frames for 5 s.
        assert_eq!(w.observe(n, t + 2_000), 0);
        assert_eq!(w.observe(n, t + 5_000), 0);
        // The world's first frames: counted from the gap's end.
        t += 5_000;
        assert_eq!(w.observe(n + 1, t + 40), 1);
        assert_eq!(w.observe(n + 5, t + 200), 5);
        // 300 steady frames later it is warm again.
        let mut last = 0;
        for i in 0..300 {
            n += 1;
            last = w.observe(n + 5, t + 240 + i * 33);
        }
        assert!(last >= 299, "{last}");
    }
}
