//! `MANGROVE_WAIT_SITES`: the events the title gave to a fence's
//! `SetEventOnCompletion`, for mangrove-hle's wait-site log to tell a wait for
//! the GPU from a wait on the title's own events. Off unless the switch is
//! set (anything but empty, `0` and `off`); then each handle is remembered
//! (at most [`LIMIT`]) and [`MangroveFenceEvent`] answers for it.
//!
//! The log is in another module of the same process, so the answer is an
//! export of this DLL, looked up by name the first time it is wanted.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

/// How many distinct handles are remembered.
const LIMIT: usize = 4096;

static STATE: AtomicU8 = AtomicU8::new(0);
static EVENTS: Mutex<Option<HashSet<isize>>> = Mutex::new(None);

fn parse(value: Option<&str>) -> bool {
    value.is_some_and(|v| !matches!(v, "" | "0" | "off"))
}

fn on() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            static INIT: OnceLock<bool> = OnceLock::new();
            let on =
                *INIT.get_or_init(|| parse(std::env::var("MANGROVE_WAIT_SITES").ok().as_deref()));
            STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// The title gave `event` to `SetEventOnCompletion`.
pub(crate) fn note(event: isize) {
    if event == 0 || !on() {
        return;
    }
    let mut events = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    let events = events.get_or_insert_with(HashSet::new);
    if events.len() < LIMIT {
        events.insert(event);
    }
}

/// Whether `event` was given to a fence's `SetEventOnCompletion` (1) or not
/// (0). A handle the title closed and reused stays listed.
#[unsafe(no_mangle)]
pub extern "system" fn MangroveFenceEvent(event: isize) -> u32 {
    u32::from(
        EVENTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|events| events.contains(&event)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_like_the_others() {
        assert!(!parse(None));
        assert!(!parse(Some("")));
        assert!(!parse(Some("0")));
        assert!(!parse(Some("off")));
        assert!(parse(Some("1")));
        assert!(parse(Some("spin")));
    }

    #[test]
    fn a_given_event_is_known_and_another_is_not() {
        EVENTS
            .lock()
            .unwrap()
            .get_or_insert_with(HashSet::new)
            .insert(0x44);
        assert_eq!(MangroveFenceEvent(0x44), 1);
        assert_eq!(MangroveFenceEvent(0x48), 0);
    }
}
