//! The PresentX drain (`queue::drain_submit`): what it waits for, and `TARPON_DRAIN_PREP_BEHIND`.
//!
//! The drain loop pumps what is ready (launching queued submissions behind the flights in the air where the
//! host allows), then lands every flight in the air and waits for the GPU while it does. A submission that
//! another title thread queues during that wait cannot be launched until the whole landing is over: the pump
//! lock is the drain's, so the submit worker waits for it, and the GPU runs dry behind the last flight.
//!
//! **M8 (`TARPON_DRAIN_STATS=1`, counters only):** per landing wait of the drain: how many flights were in the
//! air, how long it lasted, whether held work was queued when it began (the pump could not take it), whether a
//! submission arrived during it and how long before its end the first one did.
//!
//! **`TARPON_DRAIN_PREP_BEHIND=1`** (default off, toggled per frame by `TARPON_AB`): the drain waits for the
//! GPU end of the *oldest* flight and for an arrival at once. An arrival pumps again (the submission is
//! prepared and launched behind the flights still in the air, as the pump does anywhere else); the end of the
//! oldest flight lands that flight alone, and the loop looks again. PresentX still returns only when nothing is
//! in the air and nothing is left to pump, exactly as before: the loop's exit test is unchanged. The order of
//! commits is the order of the held queues (FIFO per queue); only the moment a queued submission is taken moves
//! earlier. The wait holds neither `Host::submitted` nor `Host::land`.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use crate::ab::Switch;

/// What waiting for the oldest flight found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrontWait {
    /// No flight in the list (a landing under way beside, or none).
    None,
    /// The GPU is done with the flight of this fence value (not landed yet).
    Done(u64),
    /// A submission arrived first.
    Woken,
    /// A landing under way beside (another thread) ended, or a flight is in the list again: look again.
    Landed,
}

static PREP_BEHIND: Switch = Switch::new("TARPON_DRAIN_PREP_BEHIND");

/// Tests: 0 as the environment says, 1 off, 2 on.
#[cfg(test)]
pub(crate) static TEST_PREP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether this drain prepares behind the flights in the air (read once per drain).
pub(crate) fn prep_behind() -> bool {
    #[cfg(test)]
    match TEST_PREP.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    PREP_BEHIND.on()
}

/// Whether the M8 counters run (`TARPON_DRAIN_STATS=1`). Off: one `OnceLock` read.
pub(crate) fn stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_DRAIN_STATS").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Whether a drain is watching for arrivals now.
static WATCH: AtomicBool = AtomicBool::new(false);
/// The first arrival since the watch began (nanoseconds since [`epoch`] plus 1), 0 for none.
static FIRST_ARRIVAL_NS: AtomicU64 = AtomicU64::new(0);
/// The arrival event (a Win32 auto-reset event) as an integer, 0 until made.
static ARRIVAL_EVENT: AtomicUsize = AtomicUsize::new(0);

fn epoch() -> Instant {
    static E: OnceLock<Instant> = OnceLock::new();
    *E.get_or_init(Instant::now)
}

fn now_ns() -> u64 {
    epoch().elapsed().as_nanos() as u64 + 1
}

#[cfg(windows)]
fn make_event() -> Option<windows::Win32::Foundation::HANDLE> {
    // SAFETY: a plain auto-reset, unsignalled event of our own.
    unsafe { windows::Win32::System::Threading::CreateEventW(None, false, false, None) }.ok()
}

/// The event the GPU's completion of the oldest flight signals (auto-reset), made once.
#[cfg(windows)]
pub(crate) fn fence_event() -> Option<windows::Win32::Foundation::HANDLE> {
    static E: OnceLock<usize> = OnceLock::new();
    let raw = *E.get_or_init(|| make_event().map_or(0, |h| h.0 as usize));
    (raw != 0).then_some(windows::Win32::Foundation::HANDLE(raw as *mut std::ffi::c_void))
}

#[cfg(windows)]
fn arrival_event() -> Option<windows::Win32::Foundation::HANDLE> {
    let mut raw = ARRIVAL_EVENT.load(Ordering::Acquire);
    if raw == 0 {
        let made = make_event()?.0 as usize;
        raw = match ARRIVAL_EVENT.compare_exchange(0, made, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => made,
            Err(other) => {
                // SAFETY: the event we just made and lost the race with.
                let _ = unsafe { windows::Win32::Foundation::CloseHandle(windows::Win32::Foundation::HANDLE(made as *mut _)) };
                other
            }
        };
    }
    Some(windows::Win32::Foundation::HANDLE(raw as *mut std::ffi::c_void))
}

/// A submission's segment was queued (`queue::submit`, under the held queue's lock): with a drain watching,
/// the first one is stamped and the drain is woken. Off (no drain watching): one relaxed load.
#[cfg(windows)]
pub(crate) fn arrived() {
    if !WATCH.load(Ordering::Relaxed) {
        return;
    }
    let _ = FIRST_ARRIVAL_NS.compare_exchange(0, now_ns(), Ordering::AcqRel, Ordering::Acquire);
    let raw = ARRIVAL_EVENT.load(Ordering::Acquire);
    if raw != 0 {
        // SAFETY: our live event.
        let _ = unsafe { windows::Win32::System::Threading::SetEvent(windows::Win32::Foundation::HANDLE(raw as *mut _)) };
    }
}

/// One drain's watch: set where the drain takes the pump lock, cleared where it ends.
#[cfg(windows)]
pub(crate) struct Watch {
    /// The arrival event, with `TARPON_DRAIN_PREP_BEHIND`.
    pub(crate) event: Option<windows::Win32::Foundation::HANDLE>,
}

#[cfg(windows)]
impl Watch {
    /// `None` where neither the counters nor the switch are on.
    pub(crate) fn begin(prep: bool) -> Option<Self> {
        if !prep && !stats_on() {
            return None;
        }
        let event = if prep { arrival_event() } else { None };
        if let Some(e) = event {
            // A stale arrival of an earlier drain is not this one's.
            // SAFETY: our live event.
            let _ = unsafe { windows::Win32::System::Threading::ResetEvent(e) };
        }
        FIRST_ARRIVAL_NS.store(0, Ordering::Release);
        WATCH.store(true, Ordering::Release);
        Some(Self { event })
    }

    /// The nanoseconds since the first arrival of this watch, if one came.
    pub(crate) fn first_arrival_age_ns(&self) -> Option<u64> {
        let at = FIRST_ARRIVAL_NS.load(Ordering::Acquire);
        (at != 0).then(|| now_ns().saturating_sub(at))
    }

    /// Forgets the arrivals so far (a new wait begins).
    pub(crate) fn rearm(&self) {
        FIRST_ARRIVAL_NS.store(0, Ordering::Release);
    }
}

#[cfg(windows)]
impl Drop for Watch {
    fn drop(&mut self) {
        WATCH.store(false, Ordering::Release);
    }
}

#[derive(Clone, Copy)]
enum C {
    /// Landing waits of the drain (a flight in the air when `finish_flight_now` began).
    Waits,
    WaitUs,
    /// Waits that began with exactly one flight in the air.
    OneFlight,
    /// Waits that began with held work queued (the pump had not taken it).
    HeldAtStart,
    /// Waits during which a submission arrived, and microseconds from the first arrival to the wait's end.
    Arrived,
    ArrivedUs,
    /// `TARPON_DRAIN_PREP_BEHIND`: wakes by an arrival, pumps after a wake that moved something, flights
    /// landed one at a time.
    Woken,
    WokenMoved,
    LandedOne,
    /// Drains (PresentX) with the switch on and off.
    DrainsOn,
    DrainsOff,
}

const N: usize = 11;
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// A drain began, with the switch `prep`.
pub(crate) fn note_drain(prep: bool) {
    if stats_on() {
        add(if prep { C::DrainsOn } else { C::DrainsOff }, 1);
    }
}

/// A landing wait of the plain drain ended: `flights` in the air when it began (0: none counted), whether held work
/// was queued then, how long it lasted, and the age of the first arrival during it, if any.
pub(crate) fn note_wait(flights: u32, held_at_start: bool, us: u64, first_arrival_age_ns: Option<u64>) {
    if !stats_on() || flights == 0 {
        return;
    }
    add(C::Waits, 1);
    add(C::WaitUs, us);
    add(C::OneFlight, u64::from(flights == 1));
    add(C::HeldAtStart, u64::from(held_at_start));
    if let Some(age) = first_arrival_age_ns {
        add(C::Arrived, 1);
        add(C::ArrivedUs, age / 1000);
    }
}

/// Wakes by an arrival since the start (never reset: the tests' proof that the switch acts), and those after which
/// the pump moved something.
pub(crate) static WOKEN_EVER: AtomicU64 = AtomicU64::new(0);
pub(crate) static WOKEN_MOVED_EVER: AtomicU64 = AtomicU64::new(0);

/// `TARPON_DRAIN_PREP_BEHIND`: a wake by an arrival, whether the pump after it moved something.
pub(crate) fn note_woken(moved: bool) {
    WOKEN_MOVED_EVER.fetch_add(u64::from(moved), Ordering::Relaxed);
    if stats_on() {
        add(C::Woken, 1);
        add(C::WokenMoved, u64::from(moved));
    }
}

/// `TARPON_DRAIN_PREP_BEHIND`: one flight landed alone.
pub(crate) fn note_landed_one(waited_us: u64, flights: u32, held_at_start: bool, first_arrival_age_ns: Option<u64>) {
    if !stats_on() {
        return;
    }
    add(C::LandedOne, 1);
    note_wait(flights, held_at_start, waited_us, first_arrival_age_ns);
}

/// The frame line over `frames` real frames, or `None` with the counters off or empty; they start again.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !stats_on() {
        return None;
    }
    let v: Vec<u64> = COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    if v.iter().all(|&x| x == 0) {
        return None;
    }
    let g = |c: C| v[c as usize] as f64;
    let f = frames.max(f64::MIN_POSITIVE);
    let waits = g(C::Waits).max(1.0);
    let arrived = g(C::Arrived).max(1.0);
    Some(format!(
        "PresentX drain per frame (TARPON_DRAIN_STATS=1, M8): {:.2} drains (switch on {:.2}, off {:.2}); {:.2} landing waits \
         ({:.2} with exactly one flight in the air), {:.2} ms in all, {:.2} ms each; held work already queued when \
         a wait began {:.2}; a submission arrived during the wait {:.2} (first arrival {:.2} ms before the wait's end on \
         average, {:.2} ms per frame); TARPON_DRAIN_PREP_BEHIND: woken by an arrival {:.2}, of which the pump moved \
         something {:.2}, flights landed alone {:.2}",
        (g(C::DrainsOn) + g(C::DrainsOff)) / f,
        g(C::DrainsOn) / f,
        g(C::DrainsOff) / f,
        g(C::Waits) / f,
        g(C::OneFlight) / f,
        g(C::WaitUs) / 1e3 / f,
        g(C::WaitUs) / 1e3 / waits,
        g(C::HeldAtStart) / f,
        g(C::Arrived) / f,
        g(C::ArrivedUs) / 1e3 / arrived,
        g(C::ArrivedUs) / 1e3 / f,
        g(C::Woken) / f,
        g(C::WokenMoved) / f,
        g(C::LandedOne) / f,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_is_empty_with_the_counters_off() {
        // The environment of the test process does not set it.
        if !stats_on() {
            assert!(line(1.0).is_none());
        }
    }
}
