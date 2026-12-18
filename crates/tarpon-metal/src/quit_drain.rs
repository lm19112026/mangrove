//! `TARPON_QUIT_DRAIN=1`: a clean GPU exit. When the title ends, nothing
//! new is encoded (the encoding gate), what is held is committed, every
//! event a command buffer may wait for is raised past its waits (the shared
//! events of [`crate::shutdown_signal`] and the tiles events of each queue,
//! whose waits are encoded inside tarponmsc and so noted here by value),
//! and every command buffer in flight is waited for, up to a total limit,
//! before the process goes on to end. Off (the default): nothing changes.
//!
//! Background (9/10 Dec 2026): the process ended with 5-12 flights in the
//! air; the kernel then tore down its GPU client while those command buffers
//! were still blocked, and WindowServer stalled behind a lock in IOGPU.
//! `TARPON_SHUTDOWN_SIGNAL_ALL` raised 0 events in those runs: the waits
//! of tarponmsc's tiles events (`tiles_cmdbuf_wait`, the `after` of an
//! ordered mapping) were not among those it noted.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Whether `TARPON_QUIT_DRAIN` is set (not `0`), or the GPU guard is in full mode.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // The GPU guard in full mode (`gpu_guard`) always ends the process with a drain.
    *ON.get_or_init(|| {
        std::env::var_os("TARPON_QUIT_DRAIN").is_some_and(|v| v != "0")
            || crate::gpu_guard::enabled()
    })
}

/// The total time the drain may take before the process ends anyway.
pub const TOTAL_LIMIT: Duration = Duration::from_secs(8);

/// The largest value any tiles-event wait named (all queues; a queue's event
/// is raised to it, which only ever lets a wait through).
static TILES_WAIT_MAX: AtomicU64 = AtomicU64::new(0);

/// A wait for `value` on a tiles event was encoded (no-op with the switch off).
pub fn note_tiles_wait(value: u64) {
    if enabled() {
        TILES_WAIT_MAX.fetch_max(value, Ordering::Relaxed);
    }
}

/// The largest tiles-event value waited for so far.
pub fn tiles_wait_max() -> u64 {
    TILES_WAIT_MAX.load(Ordering::Relaxed)
}

/// What to signal on an event at `current` when waits go up to `max`: the
/// value to signal, `None` if it already is at or past it (never lowers).
pub fn raise_to(current: u64, max: u64) -> Option<u64> {
    (max > current).then_some(max)
}

/// How the flights in the air developed during the drain: pure bookkeeping.
#[derive(Debug, Default, Clone)]
pub struct Progress {
    first: Option<u32>,
    last: u32,
    /// Milliseconds since the start at the last change of the count.
    last_change_ms: u64,
    /// Milliseconds since the start when the count first read zero.
    done_ms: Option<u64>,
    samples: u32,
}

impl Progress {
    /// `left` flights at `at_ms` after the start.
    pub fn observe(&mut self, at_ms: u64, left: u32) {
        self.samples += 1;
        if self.first.is_none() {
            self.first = Some(left);
            self.last_change_ms = at_ms;
        } else if left != self.last {
            self.last_change_ms = at_ms;
        }
        self.last = left;
        if left == 0 && self.done_ms.is_none() {
            self.done_ms = Some(at_ms);
        }
    }

    /// Flights at the first sample.
    pub fn first(&self) -> u32 {
        self.first.unwrap_or(0)
    }

    /// Flights at the last sample.
    pub fn left(&self) -> u32 {
        self.last
    }

    /// Milliseconds until none was left (`None`: some still were).
    pub fn done_ms(&self) -> Option<u64> {
        self.done_ms
    }

    /// Milliseconds the count has not changed, at `at_ms`.
    pub fn stuck_ms(&self, at_ms: u64) -> u64 {
        at_ms.saturating_sub(self.last_change_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raise_never_lowers() {
        assert_eq!(raise_to(3, 9), Some(9));
        assert_eq!(raise_to(9, 9), None);
        assert_eq!(raise_to(12, 9), None);
    }

    #[test]
    fn progress_tracks_first_last_and_stall() {
        let mut p = Progress::default();
        p.observe(0, 7);
        p.observe(20, 7);
        assert_eq!(p.first(), 7);
        assert_eq!(p.stuck_ms(500), 500);
        p.observe(600, 3);
        assert_eq!(p.stuck_ms(700), 100);
        assert_eq!(p.done_ms(), None);
        p.observe(900, 0);
        assert_eq!((p.left(), p.done_ms()), (0, Some(900)));
    }

    #[test]
    fn tiles_wait_max_only_grows() {
        // The switch is off in tests: nothing is noted.
        note_tiles_wait(5);
        assert_eq!(tiles_wait_max(), 0);
    }
}
