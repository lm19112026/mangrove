//! `MANGROVE_SYNC_LANDS=1` (off by default; with `MANGROVE_SPEC_PREP=1`): a
//! preparation behind a flight in the air syncs the descriptor heaps on a
//! thread of its own, `mangrove-sync-lands`, while the submit worker lands
//! that flight as soon as the GPU has run it.
//!
//! A flight's title fence values (and its bottom-of-pipe values) move at
//! its landing, which needs the submission lock. The submit worker holds it
//! while it prepares the next flight, and lands the one in the air only
//! between its lists' steps (`land_if_done`), after the heap sync: the
//! frame's first flight (91 lists in Grand Theft Auto VI) runs ~12 ms on
//! the GPU while the next preparation's heap sync takes longer, and landed
//! a median 18 ms after the GPU was done with it (run mt150, the second
//! flight 9 ms). The title reads those values from memory, polling.
//!
//! Here the sync runs beside, and the worker polls the flights' fences
//! every 250 µs meanwhile and lands those the GPU is done with, oldest
//! first, as it would between two lists. Nothing changes order: the landing is the same landing, at an
//! earlier point of the same preparation, and the heap sync already runs
//! while landings happen (`mangrove-flight`'s, and `MANGROVE_SYNC_AHEAD`'s sync
//! thread). A landing that makes views shaders read (`note_made_read`)
//! while the sync runs has the heaps synced again after it, as a settle
//! would. The landing's own work (copy-back, bottom-of-pipe writes) now
//! overlaps the sync instead of following it.

use std::sync::atomic::Ordering;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

/// `MANGROVE_SYNC_LANDS=1` (with `MANGROVE_SPEC_PREP=1`, whose landings
/// between steps it uses).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_SYNC_LANDS.load(Ordering::Acquire) {
        1 => return false,
        2 => return super::spec_prep_enabled(),
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| {
        let on = crate::switch::on("MANGROVE_SYNC_LANDS");
        if on {
            tracing::info!(
                "heap syncs behind a flight run on mangrove-sync-lands while the worker lands it once the GPU is done (MANGROVE_SYNC_LANDS=1, with MANGROVE_SPEC_PREP=1)"
            );
        }
        on
    });
    on && super::spec_prep_enabled()
}

/// Tests: [`enabled`] (0 as the environment says, 1 off, 2 on).
#[cfg(test)]
pub(crate) static TEST_SYNC_LANDS: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Idle,
    Asked,
    Done,
}

struct Helper {
    state: Mutex<State>,
    changed: Condvar,
}

fn helper() -> &'static Helper {
    static HELPER: OnceLock<&'static Helper> = OnceLock::new();
    HELPER.get_or_init(|| {
        let h: &'static Helper = Box::leak(Box::new(Helper {
            state: Mutex::new(State::Idle),
            changed: Condvar::new(),
        }));
        let _ = std::thread::Builder::new()
            .name("mangrove-sync-lands".into())
            .spawn(move || {
                // The submit worker's own sync, which it waits for.
                crate::cores::started(crate::cores::Role::Submit);
                loop {
                    {
                        let mut s = h.state.lock().unwrap_or_else(|e| e.into_inner());
                        while *s != State::Asked {
                            s = h.changed.wait(s).unwrap_or_else(|e| e.into_inner());
                        }
                    }
                    // A sync that panics still ends the worker's wait.
                    let _ = std::panic::catch_unwind(crate::descriptor::sync_heaps);
                    *h.state.lock().unwrap_or_else(|e| e.into_inner()) = State::Done;
                    h.changed.notify_all();
                }
            });
        h
    })
}

/// Counts since the last report: syncs run beside, landings made during
/// them, syncs made again after such a landing.
static COUNTS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`COUNTS`] since the last call.
pub(crate) fn take_counts() -> [u64; 3] {
    COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

/// The heap sync at the head of a preparation (`Host::prepare_submission`).
/// With the switch, behind a flight in the air: on `mangrove-sync-lands`,
/// this thread landing that flight meanwhile once the GPU has run it.
pub(crate) fn sync_heaps() {
    let behind = enabled() && super::PREPARING_AHEAD.with(std::cell::Cell::get).is_some();
    if !behind {
        crate::descriptor::sync_heaps();
        return;
    }
    let h = helper();
    *h.state.lock().unwrap_or_else(|e| e.into_inner()) = State::Asked;
    h.changed.notify_all();
    let landed_before = crate::host::SUBMISSIONS_DONE.load(Ordering::Acquire);
    loop {
        {
            let s = h.state.lock().unwrap_or_else(|e| e.into_inner());
            let (mut s, _) = h
                .changed
                .wait_timeout_while(s, Duration::from_micros(250), |s| *s != State::Done)
                .unwrap_or_else(|e| e.into_inner());
            if *s == State::Done {
                *s = State::Idle;
                break;
            }
        }
        // As between two lists' steps: lands what the GPU has run.
        super::land_if_done();
    }
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    if crate::host::SUBMISSIONS_DONE.load(Ordering::Acquire) != landed_before {
        COUNTS[1].fetch_add(1, Ordering::Relaxed);
        // Views a landing made while the sync ran may be on pages it had
        // passed: synced again, as a settle syncs them.
        if super::take_made_read() {
            COUNTS[2].fetch_add(1, Ordering::Relaxed);
            crate::descriptor::sync_heaps();
        }
    }
}
