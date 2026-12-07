//! The per-second line of `MANGROVE_STEP_OVER` (counting only). The step-over
//! handler logs a trap it stepped over at the first three and at powers of
//! two, so once a pool stays full (thousands of steps) a step leaves no line
//! with its time. While steps happen, this adds at most one line a second:
//! the steps since the last such line. Plain std, so its tests run everywhere.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
#[cfg(windows)]
use std::{sync::OnceLock, time::Instant};

/// No line written yet.
const NONE: u64 = u64::MAX;

/// When the last line was written and how many steps came since.
pub(crate) struct Lines {
    /// Milliseconds on [`now_ms`]'s clock, or [`NONE`].
    last: AtomicU64,
    since: AtomicU64,
}

impl Lines {
    pub(crate) const fn new() -> Self {
        Self {
            last: AtomicU64::new(NONE),
            since: AtomicU64::new(0),
        }
    }

    /// A step at `now_ms`: if it writes a line, the steps since the last
    /// line, this one included. Takes no lock (the exception handler calls it).
    pub(crate) fn step(&self, now_ms: u64) -> Option<u64> {
        self.since.fetch_add(1, Relaxed);
        let last = self.last.load(Relaxed);
        let due = last == NONE || now_ms.saturating_sub(last) >= 1000;
        if due
            && self
                .last
                .compare_exchange(last, now_ms, Relaxed, Relaxed)
                .is_ok()
        {
            Some(self.since.swap(0, Relaxed))
        } else {
            None
        }
    }
}

/// The handler's lines.
#[cfg(windows)]
pub(crate) static LINES: Lines = Lines::new();

#[cfg(windows)]
static START: OnceLock<Instant> = OnceLock::new();

/// Starts the clock (when `MANGROVE_STEP_OVER` is set).
#[cfg(windows)]
pub(crate) fn start() {
    START.get_or_init(Instant::now);
}

/// Milliseconds since [`start`] (0 before it).
#[cfg(windows)]
pub(crate) fn now_ms() -> u64 {
    START.get().map_or(0, |s| s.elapsed().as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn at_most_one_line_a_second_carrying_the_steps_since_the_last() {
        let lines = Lines::new();
        assert_eq!(lines.step(5_000), Some(1), "the first step writes a line");
        for t in [5_001, 5_400, 5_999] {
            assert_eq!(lines.step(t), None, "within the second: no line at {t}");
        }
        assert_eq!(
            lines.step(6_000),
            Some(4),
            "a second later: the three before and this one"
        );
        assert_eq!(lines.step(6_500), None);
    }

    #[test]
    fn after_a_quiet_stretch_the_next_step_writes_at_once() {
        let lines = Lines::new();
        assert_eq!(lines.step(1_000), Some(1));
        assert_eq!(lines.step(60_000), Some(1), "a minute without steps");
        // A thread that read the clock before another wrote a later line.
        assert_eq!(lines.step(59_000), None);
        assert_eq!(lines.step(61_000), Some(2));
    }
}
