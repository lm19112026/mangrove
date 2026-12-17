//! Ramps for keys that stand for analogue values, and the average a reader
//! sees.
//!
//! The title reads the pad a few times a second, our frames being long. A
//! value sampled at the read would turn a 50 ms tap in a 200 ms frame into a
//! full push for the whole frame. So each axis is calculated at every poll
//! (8 ms) and the title gets the **average since its last read**.

/// A value that moves toward its target at a limited speed.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ramp {
    pub value: f32,
}

impl Ramp {
    /// Moves for `dt` seconds toward `target`: `rise` seconds from zero to
    /// full when pushing further out on the same side, `fall` seconds for
    /// everything else (returning, and reversing through zero).
    pub fn step(&mut self, target: f32, dt: f32, rise: f32, fall: f32) {
        if dt <= 0.0 {
            return;
        }
        let outward = target != 0.0
            && (self.value == 0.0 || self.value.signum() == target.signum())
            && target.abs() > self.value.abs();
        let seconds = if outward { rise } else { fall }.max(0.001);
        let max = dt / seconds;
        let d = target - self.value;
        self.value = if d.abs() <= max {
            target
        } else {
            self.value + max * d.signum()
        };
    }

    pub fn reset(&mut self) {
        self.value = 0.0;
    }
}

/// The longest stretch one average covers (seconds). A title that does not
/// read for longer gets the recent past, not a smear of everything.
pub const WINDOW: f32 = 0.3;

/// Time-weighted average of a value since the last [`Averager::restart`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Averager {
    sum: f32,
    time: f32,
    last: f32,
}

impl Averager {
    /// The value held for `dt` seconds.
    pub fn add(&mut self, value: f32, dt: f32) {
        if self.time >= WINDOW {
            self.sum = 0.0;
            self.time = 0.0;
        }
        self.sum += value * dt;
        self.time += dt;
        self.last = value;
    }

    /// The average since the last restart; the latest value when no time
    /// has passed.
    pub fn get(&self) -> f32 {
        if self.time > 0.0 {
            self.sum / self.time
        } else {
            self.last
        }
    }

    /// The title read: what comes next counts from here.
    pub fn restart(&mut self) {
        self.sum = 0.0;
        self.time = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(rise: f32, fall: f32, polls: &[(f32, u32)], dt: f32) -> Ramp {
        let mut r = Ramp::default();
        for (target, n) in polls {
            for _ in 0..*n {
                r.step(*target, dt, rise, fall);
            }
        }
        r
    }

    #[test]
    fn it_rises_and_falls_in_the_given_times() {
        let r = run(0.18, 0.09, &[(1.0, 9)], 0.01);
        assert!((r.value - 0.5).abs() < 1e-4, "{}", r.value);
        let r = run(0.18, 0.09, &[(1.0, 40), (0.0, 4)], 0.01);
        assert!((r.value - (1.0 - 0.04 / 0.09)).abs() < 1e-4, "{}", r.value);
        assert_eq!(run(0.18, 0.09, &[(1.0, 40), (0.0, 20)], 0.01).value, 0.0);
    }

    #[test]
    fn reversing_passes_zero_without_stopping() {
        let mut r = Ramp { value: 1.0 };
        let mut prev = r.value;
        let mut crossed = false;
        for _ in 0..60 {
            r.step(-1.0, 0.005, 0.18, 0.09);
            assert!(r.value < prev || r.value == -1.0, "never pauses");
            crossed |= prev > 0.0 && r.value <= 0.0;
            prev = r.value;
        }
        assert!(crossed);
        assert_eq!(r.value, -1.0);
    }

    #[test]
    fn the_result_does_not_depend_on_how_often_it_is_stepped() {
        for dt in [0.001_f32, 0.008, 0.03] {
            let n = (0.12 / dt).round() as u32;
            let mut r = Ramp::default();
            for _ in 0..n {
                r.step(1.0, dt, 0.18, 0.09);
            }
            let want = (n as f32 * dt) / 0.18;
            assert!(
                (r.value - want).abs() < 1e-3,
                "dt {dt}: {} vs {want}",
                r.value
            );
        }
    }

    #[test]
    fn a_short_tap_in_a_long_frame_is_a_quarter() {
        let mut a = Averager::default();
        for i in 0..20 {
            a.add(if i < 5 { 1.0 } else { 0.0 }, 0.01);
        }
        assert!((a.get() - 0.25).abs() < 1e-4);
        // After a read it counts from there.
        a.restart();
        a.add(1.0, 0.01);
        assert_eq!(a.get(), 1.0);
    }

    #[test]
    fn an_unread_average_covers_only_the_recent_window() {
        let mut a = Averager::default();
        for _ in 0..100 {
            a.add(1.0, 0.01);
        }
        for _ in 0..10 {
            a.add(0.0, 0.01);
        }
        assert!(a.get() < 0.5, "{}", a.get());
    }
}
