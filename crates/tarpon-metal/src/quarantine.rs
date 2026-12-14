//! `TARPON_FAULT_FIX=1` (off by default): the last release of ours of a
//! GPU allocation (a Metal buffer, a placement heap and the buffer over it,
//! a sparse buffer, a texture; what [`crate::va_ledger`] tracks) is held
//! back until every command buffer sent before it is done and at least
//! `TARPON_FAULT_FIX_MS` (1000) have passed. Work still in flight, or
//! committed a little later through a stale address, then reads memory
//! that is still there instead of faulting the GPU
//! (`kIOGPUCommandBufferCallbackErrorPageFault`, the world-entry faults of
//! 11/12 Dec: level 0/1, no mapping at all at the address). Nothing is
//! drawn differently and no work waits: only memory goes back later.
//! Past `TARPON_FAULT_FIX_MB` (8192) held, the oldest go as soon as their
//! command buffers are done, whatever their age.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// A release held back, done at [`drain`].
#[derive(Clone, Copy, Debug)]
pub enum Deferred {
    /// `release(handle)` (winemetal's `NSObject_release`).
    Release(unsafe extern "C" fn(u64), u64),
    /// A tarponmsc tiles call (`HEAP_RELEASE` or `BUFFER_RELEASE`) with
    /// its heap and buffer.
    Tiles(
        unsafe extern "system" fn(*mut std::ffi::c_void) -> i32,
        u32,
        u64,
        u64,
    ),
}

struct Held {
    what: Deferred,
    bytes: u64,
    at: Instant,
    /// Command buffers sent when it was let go ([`set_clock`]).
    sent: u64,
}

struct State {
    held: VecDeque<Held>,
    bytes: u64,
    total: u64,
}

static STATE: Mutex<State> = Mutex::new(State {
    held: VecDeque::new(),
    bytes: 0,
    total: 0,
});
static ANY: AtomicBool = AtomicBool::new(false);
static CLOCK: OnceLock<fn() -> (u64, u64)> = OnceLock::new();
static HELD_MAX_MB: AtomicU64 = AtomicU64::new(0);

/// Whether `TARPON_FAULT_FIX=1`.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_FAULT_FIX").is_ok_and(|v| v == "1");
        if on {
            eprintln!(
                "tarpon-metal: TARPON_FAULT_FIX=1: GPU allocations go {} ms after their last release and once the command buffers sent before it are done (held at most {} MB past that age)",
                min_age().as_millis(),
                cap() >> 20
            );
        }
        on
    })
}

fn min_age() -> Duration {
    static MS: OnceLock<u64> = OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("TARPON_FAULT_FIX_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1000)
    }))
}

fn cap() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("TARPON_FAULT_FIX_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8192)
    }) << 20
}

/// How many command buffers were sent and how many are done (on every
/// queue): `tarpon-d3d12` gives it once.
pub fn set_clock(clock: fn() -> (u64, u64)) {
    let _ = CLOCK.set(clock);
}

fn clock() -> (u64, u64) {
    CLOCK.get().map_or((0, 0), |c| c())
}

/// Holds `what` back (its allocation `bytes` long), then lets go of what is
/// ready.
pub fn hold(what: Deferred, bytes: u64) {
    let (sent, _) = clock();
    {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        s.held.push_back(Held {
            what,
            bytes,
            at: Instant::now(),
            sent,
        });
        s.bytes += bytes;
        s.total += 1;
        HELD_MAX_MB.fetch_max(s.bytes >> 20, Ordering::Relaxed);
        ANY.store(true, Ordering::Release);
    }
    drain();
}

/// The releases ready at `now` with `done` command buffers done: from the
/// front, those old enough whose command buffers are done, and past the cap
/// those whose command buffers are done.
fn ready(s: &mut State, now: Instant, done: u64, min_age: Duration, cap: u64) -> Vec<Deferred> {
    let mut out = Vec::new();
    while let Some(f) = s.held.front() {
        let work_done = f.sent <= done;
        let old = now.saturating_duration_since(f.at) >= min_age;
        if !(work_done && (old || s.bytes > cap)) {
            break;
        }
        let f = s.held.pop_front().expect("a front");
        s.bytes -= f.bytes;
        out.push(f.what);
    }
    out
}

/// Lets go of what is ready (cheap when nothing is held).
pub fn drain() {
    if !ANY.load(Ordering::Acquire) {
        return;
    }
    let (_, done) = clock();
    let go = {
        let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let go = ready(&mut s, Instant::now(), done, min_age(), cap());
        if s.held.is_empty() {
            ANY.store(false, Ordering::Release);
        }
        go
    };
    for d in go {
        run(d);
    }
}

fn run(d: Deferred) {
    match d {
        // SAFETY: the release the caller would have made, made later.
        Deferred::Release(f, h) => unsafe { f(h) },
        Deferred::Tiles(f, op, heap, buffer) => {
            let mut p = crate::TilesParams::new(op);
            p.heap = heap;
            p.buffer = buffer;
            // SAFETY: the tiles call the caller would have made, made later.
            let _ = unsafe { f((&raw mut p).cast()) };
        }
    }
}

/// What is held now (count, bytes), with `TARPON_FAULT_FIX=1`.
pub fn held() -> Option<(usize, u64)> {
    if !on() {
        return None;
    }
    let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    Some((s.held.len(), s.bytes))
}

/// Releases held so far and the most held at once (MB), for the report.
pub fn totals() -> (u64, u64) {
    let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    (s.total, HELD_MAX_MB.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" fn nop(_: u64) {}

    fn held(at: Instant, sent: u64, bytes: u64, h: u64) -> Held {
        Held {
            what: Deferred::Release(nop, h),
            bytes,
            at,
            sent,
        }
    }

    fn state(items: Vec<Held>) -> State {
        let bytes = items.iter().map(|h| h.bytes).sum();
        State {
            held: items.into(),
            bytes,
            total: 0,
        }
    }

    fn handles(v: &[Deferred]) -> Vec<u64> {
        v.iter()
            .map(|d| match d {
                Deferred::Release(_, h) => *h,
                Deferred::Tiles(..) => 0,
            })
            .collect()
    }

    #[test]
    fn waits_for_the_work_sent_before_and_the_age() {
        let t0 = Instant::now();
        let age = Duration::from_millis(1000);
        let mut s = state(vec![held(t0, 5, 10, 1), held(t0, 7, 10, 2)]);
        // Old enough, its command buffers not done: kept.
        assert!(ready(&mut s, t0 + age, 4, age, u64::MAX).is_empty());
        // Done, too young: kept.
        assert!(ready(&mut s, t0, 9, age, u64::MAX).is_empty());
        // The first one's work done and old enough: only it goes.
        assert_eq!(handles(&ready(&mut s, t0 + age, 5, age, u64::MAX)), vec![1]);
        assert_eq!(s.bytes, 10);
        assert_eq!(handles(&ready(&mut s, t0 + age, 7, age, u64::MAX)), vec![2]);
        assert_eq!(s.bytes, 0);
    }

    #[test]
    fn past_the_cap_goes_once_its_work_is_done() {
        let t0 = Instant::now();
        let age = Duration::from_millis(1000);
        let mut s = state(vec![
            held(t0, 1, 100, 1),
            held(t0, 2, 100, 2),
            held(t0, 9, 100, 3),
        ]);
        // 300 held, cap 150: young ones whose work is done go until under it;
        // the one whose work is not done stays (and keeps the rest behind).
        assert_eq!(handles(&ready(&mut s, t0, 2, age, 150)), vec![1, 2]);
        assert_eq!(s.bytes, 100);
        assert!(ready(&mut s, t0, 2, age, 50).is_empty());
    }

    #[test]
    fn off_without_the_variable() {
        assert!(!on());
        assert_eq!(super::held(), None);
    }
}
