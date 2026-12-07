//! The title's threads on the fast cores (`MANGROVE_TITLE_PRIORITY=n`, D5
//! step 3): a title thread below the floor runs at it, the first time it
//! enters our code.
//!
//! Wine maps a Windows priority to a Mach precedence and a latency/
//! throughput tier (`title-sync.md` §4): under load a NORMAL thread runs at
//! the Performance cores' speed, a HIGHEST one keeps the fastest cores'
//! speed. The pthread QoS classes are not the lever, and Wine cannot set
//! them from the PE side. The title's busiest workers — the recording
//! threads, ~300 ms a frame in our command lists — run at NORMAL, the
//! title's lowest priority after Bink's; title-main and the presenting
//! thread are TIME_CRITICAL and the job threads HIGHEST already.
//!
//! A thread is raised the first time it enters one of our vtable calls
//! ([`crate::title_split::enter`], [`crate::title_split::presented`] and the
//! queue's `execute`). Threads of ours (named `mangrove`/`dstorage`) are
//! left as we set them (D3 step 6 places them), threads at or above the
//! floor stay as the title set them, and background-mode threads are left
//! alone. At most as many threads are raised as the Mac has cores of its
//! fastest level ([`crate::darwin::Layout::top`]): the rest keep the title's
//! priority, so the busy threads that need performance cores stay at most
//! that many (the B-run lesson: 13 raised threads ran 130 ms instead of
//! 111). The raise counts since the start: the threads raised in a frame's
//! first moments are the ones the frame waits for; a thread the title
//! creates later finds the budget spent and keeps its priority.
//!
//! The title's own `SetThreadPriority` calls are not bound here: a thread
//! the title re-sets below the floor mid-run stays there (the metal-safe
//! lineage's `waits.rs` binding raises those too).
//!
//! `MANGROVE_TITLE_PRIORITY=n` (-2..=15, off by default): `2` (HIGHEST) is
//! the measured fix (`title-sync.md` §4: the recording threads keep
//! Super-core speed under load). The frame line counts the threads raised
//! per frame ([`line`]).
#![allow(dead_code)]

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// `GetThreadPriority` of a thread in background mode: a mode, not a level.
const BACKGROUND: i32 = 0x7fff_ffff;

/// The test override of the floor ([`floor`]): `UNSET` reads the
/// environment, `OFF` switches off, any other value is the floor itself.
#[cfg(test)]
static TEST_FLOOR: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(UNSET);
#[cfg(test)]
const UNSET: i32 = i32::MIN;
#[cfg(test)]
const OFF: i32 = i32::MIN + 1;

/// `MANGROVE_TITLE_PRIORITY` (-2..=15): the least priority the title's
/// threads run at; `None` without the switch.
fn floor() -> Option<i32> {
    #[cfg(test)]
    match TEST_FLOOR.load(std::sync::atomic::Ordering::Acquire) {
        UNSET => {}
        OFF => return None,
        floor => return (-2..=15).contains(&floor).then_some(floor),
    }
    static FLOOR: OnceLock<Option<i32>> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        std::env::var("MANGROVE_TITLE_PRIORITY")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|p| (-2..=15).contains(p))
    })
}

/// How many threads are raised at most: the Mac's cores of its fastest
/// level, else no limit.
fn budget() -> usize {
    crate::darwin::layout().map_or(usize::MAX, |layout| layout.top() as usize)
}

/// The threads raised so far: their id, the priority before and after.
static RAISED: Mutex<Vec<(u32, i32, i32)>> = Mutex::new(Vec::new());

/// The threads raised since the start, and this frame.
static TOTAL: AtomicU64 = AtomicU64::new(0);
static THIS_FRAME: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Whether this thread entered our code already (raised or not).
    static SEEN: Cell<bool> = const { Cell::new(false) };
}

/// A title thread enters one of our vtable calls: the first time, it is
/// raised to [`floor`] when it is below it and the budget of raised threads
/// is not spent. Threads of ours are left as we set them.
#[inline]
pub(crate) fn seen() {
    let Some(floor) = floor() else {
        return;
    };
    SEEN.with(|seen| {
        if seen.get() {
            return;
        }
        seen.set(true);
        raise(floor);
    });
}

/// Whether a thread at `now` is raised to `floor`: below it, not in
/// background mode, and with the budget of raised threads not spent.
fn raises(now: i32, floor: i32, raised: usize, budget: usize) -> bool {
    now < floor && now != BACKGROUND && raised < budget
}

fn raise(floor: i32) {
    if crate::title_split::ours(std::thread::current().name()) {
        return;
    }
    #[cfg(not(windows))]
    let _ = floor;
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority,
        };
        // SAFETY: the calling thread's own priority and id; the handle is
        // the calling thread's pseudo-handle.
        unsafe {
            let handle = GetCurrentThread();
            let now = GetThreadPriority(handle);
            let mut raised = RAISED.lock().unwrap_or_else(|e| e.into_inner());
            if !raises(now, floor, raised.len(), budget()) {
                return;
            }
            if SetThreadPriority(handle, floor) != 0 {
                raised.push((GetCurrentThreadId(), now, floor));
                TOTAL.fetch_add(1, Relaxed);
                THIS_FRAME.fetch_add(1, Relaxed);
            }
        }
    }
}

/// The frame line: the title threads raised to the floor this frame and
/// since the start; none without the switch.
pub(crate) fn line(frames: f64) -> Option<String> {
    let floor = floor()?;
    let per = THIS_FRAME.swap(0, Relaxed) as f64 / frames.max(f64::MIN_POSITIVE);
    let total = TOTAL.load(Relaxed);
    let budget = match crate::darwin::layout() {
        Some(layout) => format!("{} threads, the Mac's fastest cores", layout.top()),
        None => "no limit (no layout known)".to_owned(),
    };
    Some(format!(
        "title threads raised to priority {floor} per frame {per:.1}: {total} \
         since the start, at most {budget}; threads at or above the floor stay \
         as the title set them"
    ))
}

#[cfg(all(test, windows))]
pub(crate) fn with_floor<R>(floor: i32, f: impl FnOnce() -> R) -> R {
    struct Restore(i32);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_FLOOR.store(self.0, std::sync::atomic::Ordering::Release);
        }
    }
    let prev = TEST_FLOOR.swap(floor, std::sync::atomic::Ordering::AcqRel);
    let _restore = Restore(prev);
    f()
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_NORMAL,
    };

    /// The tests share the floor guard, the raise notes and the threads'
    /// priorities; one at a time.
    fn locked() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// This thread at `priority`, not seen yet; the notes and the frame
    /// counter cleared.
    fn reset_thread(priority: i32) {
        // SAFETY: the calling thread's own priority.
        unsafe {
            assert_ne!(SetThreadPriority(GetCurrentThread(), priority), 0);
        }
        SEEN.with(|seen| seen.set(false));
        RAISED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        TOTAL.store(0, Relaxed);
        THIS_FRAME.store(0, Relaxed);
    }

    fn this_priority() -> i32 {
        // SAFETY: the calling thread's own priority.
        unsafe { GetThreadPriority(GetCurrentThread()) }
    }

    #[test]
    fn a_title_thread_below_the_floor_is_raised_the_first_time_it_enters() {
        let _lock = locked();
        with_floor(2, || {
            let _t = std::thread::Builder::new()
                .spawn(|| {
                    reset_thread(THREAD_PRIORITY_NORMAL);
                    seen();
                    assert_eq!(
                        this_priority(),
                        2,
                        "the first entry into our code raises the thread to the floor"
                    );
                    // The second entry finds the thread at the floor: nothing.
                    SEEN.with(|seen| seen.set(false));
                    seen();
                    assert_eq!(this_priority(), 2);
                })
                .expect("a thread");
            _t.join().expect("the thread");
        });
        let notes = RAISED.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(
            notes.len(),
            1,
            "one raise noted, the second entry finds the thread at the floor: {notes:?}"
        );
        assert!(
            notes.iter().all(|&(_, from, to)| from == 0 && to == 2),
            "NORMAL to the floor: {notes:?}"
        );
    }

    #[test]
    fn a_thread_at_or_above_the_floor_is_left_alone() {
        let _lock = locked();
        reset_thread(2);
        with_floor(2, || {
            seen();
            assert_eq!(this_priority(), 2, "HIGHEST is at the floor already");
        });
        reset_thread(15);
        with_floor(2, || {
            seen();
            assert_eq!(
                this_priority(),
                15,
                "TIME_CRITICAL stays as the title set it"
            );
        });
        assert!(
            RAISED.lock().unwrap_or_else(|e| e.into_inner()).is_empty(),
            "nothing noted for a thread at or above the floor"
        );
        reset_thread(THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn the_decision_leaves_background_mode_threads_alone() {
        // This Wine never reports the background mode through
        // GetThreadPriority (SetThreadPriority refuses it), so the mode's
        // keep-aside is the decision's own.
        assert!(
            raises(THREAD_PRIORITY_NORMAL, 2, 0, 6),
            "below the floor, room left"
        );
        assert!(!raises(BACKGROUND, 2, 0, 6), "a mode, not a level");
        assert!(!raises(2, 2, 0, 6), "at the floor already");
        assert!(!raises(15, 2, 0, 6), "above the floor");
        assert!(
            !raises(THREAD_PRIORITY_NORMAL, 2, 6, 6),
            "the budget is spent"
        );
    }

    #[test]
    fn the_budget_of_fastest_cores_caps_the_raised_threads() {
        let _lock = locked();
        let Some(layout) = crate::darwin::layout() else {
            // No layout known: the budget is unlimited, the thread is raised.
            reset_thread(THREAD_PRIORITY_NORMAL);
            with_floor(2, seen);
            assert_eq!(this_priority(), 2);
            reset_thread(THREAD_PRIORITY_NORMAL);
            return;
        };
        let cap = layout.top() as usize;
        assert!(cap > 0, "the Mac's cores of its fastest level");
        reset_thread(THREAD_PRIORITY_NORMAL);
        // The budget spent: this thread keeps the title's priority.
        RAISED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend((0..cap).map(|i| (i as u32, 0, 2)));
        with_floor(2, seen);
        assert_eq!(
            this_priority(),
            THREAD_PRIORITY_NORMAL,
            "the budget is spent"
        );
        // Room again: it is raised.
        reset_thread(THREAD_PRIORITY_NORMAL);
        with_floor(2, seen);
        assert_eq!(
            this_priority(),
            2,
            "with the budget free the thread is raised"
        );
    }

    #[test]
    fn a_thread_of_ours_is_left_as_we_set_it() {
        let _lock = locked();
        with_floor(2, || {
            let _t = std::thread::Builder::new()
                .name("mangrove-title-priority-test".to_owned())
                .spawn(|| {
                    reset_thread(THREAD_PRIORITY_NORMAL);
                    seen();
                    assert_eq!(
                        this_priority(),
                        THREAD_PRIORITY_NORMAL,
                        "our threads wait for D3 step 6, not for this"
                    );
                })
                .expect("a thread");
            _t.join().expect("the thread");
        });
        assert!(
            RAISED.lock().unwrap_or_else(|e| e.into_inner()).is_empty(),
            "our threads are not noted"
        );
        reset_thread(THREAD_PRIORITY_NORMAL);
    }

    #[test]
    fn the_frame_line_counts_the_raised_threads() {
        let _lock = locked();
        assert!(line(1.0).is_none(), "no line without the switch");
        reset_thread(THREAD_PRIORITY_NORMAL);
        with_floor(2, || {
            seen();
            let report = line(1.0).expect("a line with the switch on");
            assert!(
                report.contains("title threads raised to priority 2 per frame 1.0"),
                "{report}"
            );
            assert!(report.contains("1 since the start"), "{report}");
            assert!(
                line(1.0).unwrap().contains("per frame 0.0"),
                "swap per frame"
            );
        });
        reset_thread(THREAD_PRIORITY_NORMAL);
    }
}
