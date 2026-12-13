//! `MANGROVE_SHUTDOWN_SIGNAL_ALL=1`: at the end of the process, every
//! `MTLSharedEvent` that GPU work waits on is signalled to the largest value
//! any wait names, so no command buffer stays blocked on a value the CPU
//! (whose threads are being ended) would have signalled later.
//!
//! Background (9 Dec 2026): twice the macOS GPU driver hung as a run ended
//! (WindowServer blocked in IOGPU, all displays black). A D3D12 fence maps to
//! a shared event, `ID3D12CommandQueue::Wait` to `encodeWaitForEvent`; when the
//! threads that would signal later stop, the waiting command buffers never
//! finish and the driver cannot recover cleanly once the process is gone.
//!
//! Every wait is noted here ([`Events::encode_wait`]) while the switch is on;
//! [`signal_all`] raises each event to its maximum pending wait value.
//! Off (the default): nothing is recorded and nothing signalled.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::{Events, Handle};

/// The largest value waited for, per event: pure bookkeeping.
#[derive(Debug, Default)]
pub struct PendingWaits {
    max: HashMap<Handle, u64>,
}

impl PendingWaits {
    /// A wait for `value` of `event` was encoded.
    pub fn note(&mut self, event: Handle, value: u64) {
        if event == 0 {
            return;
        }
        let m = self.max.entry(event).or_insert(0);
        *m = (*m).max(value);
    }

    /// The event is released: forget it (its handle may be reused).
    pub fn forget(&mut self, event: Handle) {
        self.max.remove(&event);
    }

    /// The largest value waited for on `event`.
    pub fn max_wait(&self, event: Handle) -> Option<u64> {
        self.max.get(&event).copied()
    }

    /// The signals to make: events whose current value (`signaled`) is below
    /// their largest wait, with that value, in handle order.
    pub fn plan(&self, signaled: impl Fn(Handle) -> u64) -> Vec<(Handle, u64)> {
        let mut out: Vec<_> = self
            .max
            .iter()
            .filter(|&(&e, &v)| signaled(e) < v)
            .map(|(&e, &v)| (e, v))
            .collect();
        out.sort_unstable();
        out
    }

    pub fn len(&self) -> usize {
        self.max.len()
    }

    pub fn is_empty(&self) -> bool {
        self.max.is_empty()
    }
}

/// Whether `MANGROVE_SHUTDOWN_SIGNAL_ALL` (or `MANGROVE_QUIT_DRAIN`, which includes it) is set.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("MANGROVE_SHUTDOWN_SIGNAL_ALL").is_some_and(|v| v != "0")
            || crate::quit_drain::enabled()
    })
}

static WAITS: Mutex<Option<PendingWaits>> = Mutex::new(None);

fn with<T>(f: impl FnOnce(&mut PendingWaits) -> T) -> T {
    let mut g = WAITS.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(PendingWaits::default))
}

/// Notes a wait (no-op with the switch off).
pub fn note_wait(event: Handle, value: u64) {
    if enabled() {
        with(|w| w.note(event, value));
    }
}

/// Forgets a released event (no-op with the switch off).
pub fn forget_event(event: Handle) {
    if enabled() {
        with(|w| w.forget(event));
    }
}

/// Raises every event to its largest pending wait value. How many it
/// signalled. Safe to call repeatedly and from any thread; never lowers a
/// value. Does nothing with the switch off.
pub fn signal_all(events: &Events) -> usize {
    if !enabled() {
        return 0;
    }
    // Under the lock, so a released event is not signalled meanwhile.
    with(|w| {
        // SAFETY: winemetal calls on events noted live and not yet forgotten.
        let plan = w.plan(|e| unsafe { (events.MTLSharedEvent_signaledValue)(e) });
        for &(e, v) in &plan {
            // SAFETY: as above.
            unsafe { (events.MTLSharedEvent_signalValue)(e, v) };
        }
        plan.len()
    })
}

/// [`signal_all`] with this process's winemetal (where there is one).
#[cfg(windows)]
pub fn signal_all_now() -> usize {
    crate::Winemetal::get()
        .and_then(|wm| wm.events.as_ref())
        .map_or(0, signal_all)
}

#[cfg(not(windows))]
pub fn signal_all_now() -> usize {
    0
}

impl Events {
    /// `encodeWaitForEvent`, noted for [`signal_all`].
    ///
    /// # Safety
    /// As the winemetal call: an open command buffer, no encoder open, a live event.
    pub unsafe fn encode_wait(&self, cmdbuf: Handle, event: Handle, value: u64) {
        note_wait(event, value);
        // SAFETY: by the caller.
        unsafe { (self.MTLCommandBuffer_encodeWaitForEvent)(cmdbuf, event, value) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_maximum_per_event() {
        let mut w = PendingWaits::default();
        w.note(1, 5);
        w.note(1, 9);
        w.note(1, 7);
        w.note(2, 3);
        w.note(0, 99);
        assert_eq!(w.max_wait(1), Some(9));
        assert_eq!(w.max_wait(2), Some(3));
        assert_eq!(w.max_wait(0), None);
        assert_eq!(w.len(), 2);
    }

    #[test]
    fn plan_skips_events_already_far_enough() {
        let mut w = PendingWaits::default();
        w.note(1, 9);
        w.note(2, 3);
        w.note(3, 4);
        let at = |e: Handle| match e {
            1 => 9,
            2 => 1,
            _ => 0,
        };
        assert_eq!(w.plan(at), vec![(2, 3), (3, 4)]);
    }

    #[test]
    fn forgotten_events_are_not_signalled() {
        let mut w = PendingWaits::default();
        w.note(7, 2);
        w.forget(7);
        assert!(w.is_empty());
        assert!(w.plan(|_| 0).is_empty());
    }
}
