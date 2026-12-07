//! Priority-lane scheduling and bounded wait budgets for asynchronous host
//! pipeline compilation.
//!
//! Requested compute pipelines jump ahead of requested graphics pipelines and
//! early pre-warms, and a compute dispatch waits for its pipeline
//! (`MANGROVE_SYNC_COMPUTE_PSO`, on by default) instead of being dropped when a
//! cold frame exhausts the shorter graphics compilation budget: a title's
//! compute work keeps state from frame to frame, and one frame without it can
//! spoil the rest of a session (GTA VI's interiors stayed nearly black for
//! whole runs after 36 to 102 compute dispatches of the world's first frame
//! were dropped, on D3DMetal too; never in a run without such drops).

use std::collections::VecDeque;
use std::ffi::OsStr;
#[cfg(windows)]
use std::sync::OnceLock;
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

/// Default waiting budget per title frame for graphics pipelines (and for
/// compute pipelines when `MANGROVE_SYNC_COMPUTE_PSO=0` or after a pipeline
/// exceeds [`COMPUTE_BUDGET`]).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const GRAPHICS_BUDGET: Duration = Duration::from_millis(500);

/// How long a worker may take to make one compute pipeline (from when it
/// starts on it) before a dispatch waiting for it gives up: a stalled
/// compiler. With the title's hang watchdog on and no
/// `MANGROVE_COMPUTE_FRAME_BUDGET`, also the wall-clock window of a title
/// frame's compute waits (from the frame's first one, across all recording
/// threads), past which its compute dispatches are dropped, as before.
pub(crate) const COMPUTE_BUDGET: Duration = Duration::from_secs(10);

/// The longest one compute dispatch waits for its pipeline in all, queued
/// or being made: a backstop should a pipeline never be started.
pub(crate) const COMPUTE_WAIT_MAX: Duration = Duration::from_secs(120);

/// How often a waiting compute dispatch looks at whether its pipeline has
/// been in the making for longer than [`COMPUTE_BUDGET`].
const COMPUTE_WAIT_SLICE: Duration = Duration::from_millis(50);

/// The wall-clock window a title frame's compute waits share, past which its
/// compute dispatches are dropped; `None`: no window, a compute dispatch
/// waits until its pipeline is made unless the compiler stalls on it
/// ([`COMPUTE_BUDGET`]).
///
/// `MANGROVE_COMPUTE_FRAME_BUDGET=<seconds>` sets it (`0`: none). Unset, there
/// is none when the title's hang watchdog is off (`MANGROVE_NO_HANG_WATCHDOG=1`,
/// in every switch set of `tools/macos/sets`): that watchdog ends a title
/// whose main thread has not finished a frame for 30 s, which a cold first
/// world frame waiting for all its compute pipelines could outlast.
/// Otherwise it is [`COMPUTE_BUDGET`], as before.
#[cfg(windows)]
pub(crate) fn compute_frame_window() -> Option<Duration> {
    static WINDOW: OnceLock<Option<Duration>> = OnceLock::new();
    *WINDOW.get_or_init(|| {
        let window = frame_window_from(
            std::env::var("MANGROVE_COMPUTE_FRAME_BUDGET").ok().as_deref(),
            crate::switch::on("MANGROVE_NO_HANG_WATCHDOG"),
        );
        match window {
            Some(window) => tracing::info!(
                secs = window.as_secs_f64(),
                "a frame's compute dispatches are dropped once its compute waits pass the window (MANGROVE_COMPUTE_FRAME_BUDGET)"
            ),
            None => tracing::info!(
                "compute dispatches wait for their pipelines however long the frame takes (MANGROVE_COMPUTE_FRAME_BUDGET=<seconds> bounds it)"
            ),
        }
        window
    })
}

/// [`compute_frame_window`] from the switch's value (seconds; `0` for none)
/// and whether the title's hang watchdog is off, for an unset or unreadable
/// value.
pub(crate) fn frame_window_from(value: Option<&str>, no_hang_watchdog: bool) -> Option<Duration> {
    match value.map(|v| v.trim().parse::<f64>()) {
        // A window too long for a `Duration` is no window.
        Some(Ok(secs)) if secs > 0.0 => Duration::try_from_secs_f64(secs).ok(),
        Some(Ok(_)) => None,
        _ if no_hang_watchdog => None,
        _ => Some(COMPUTE_BUDGET),
    }
}

/// Whether a default-on switch is enabled: unset or any value other than `"0"`.
pub(crate) fn value_is_enabled(value: Option<&OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// Whether cold compute dispatches wait for their pipelines (within
/// [`COMPUTE_BUDGET`] of compiling each) and get priority over queued
/// graphics pipelines (`MANGROVE_SYNC_COMPUTE_PSO`: default on; `"0"`
/// disables: they share the graphics budget and are dropped past it).
#[cfg(windows)]
pub(crate) fn sync_compute_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = value_is_enabled(std::env::var_os("MANGROVE_SYNC_COMPUTE_PSO").as_deref());
        if on {
            tracing::info!(
                secs = COMPUTE_BUDGET.as_secs(),
                "compute dispatches wait for cold pipelines (unless one takes longer than secs to make)"
            );
        }
        on
    })
}

/// Worker queue lanes, drained in ascending priority order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lane {
    /// Compute pipelines a live dispatch is waiting for.
    Compute = 0,
    /// Graphics pipelines (or non-prioritized compute) a live draw waits for.
    Graphics = 1,
    /// Pipelines the title set on a list whose draws have not asked yet
    /// (`MANGROVE_PIPELINE_AHEAD`): behind every pipeline waited for, ahead
    /// of the early starts.
    Soon = 2,
    /// Early pre-warm pipelines started at creation from a prior run's list.
    Early = 3,
}

/// Selects the worker lane for a pipeline: early pre-warms go to
/// [`Lane::Early`]; requested pipelines go to [`Lane::Compute`] when compute
/// synchronization is enabled for them, else [`Lane::Graphics`].
pub(crate) fn lane_for(now: bool, sync_compute: bool) -> Lane {
    if !now {
        Lane::Early
    } else if sync_compute {
        Lane::Compute
    } else {
        Lane::Graphics
    }
}

/// FIFO lanes drained in order: [`Lane::Compute`], [`Lane::Graphics`],
/// [`Lane::Soon`], then [`Lane::Early`].
pub(crate) struct PriorityQueue<T> {
    lanes: [VecDeque<T>; 4],
}

impl<T> PriorityQueue<T> {
    pub(crate) const fn new() -> Self {
        Self {
            lanes: [
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
                VecDeque::new(),
            ],
        }
    }

    pub(crate) fn push(&mut self, lane: Lane, item: T) {
        self.lanes[lane as usize].push_back(item);
    }

    pub(crate) fn pop(&mut self) -> Option<T> {
        self.lanes.iter_mut().find_map(VecDeque::pop_front)
    }

    /// The next pipeline a draw or dispatch waits for or will soon (the
    /// compute lane, the graphics lane, then [`Lane::Soon`]), leaving the
    /// early starts.
    pub(crate) fn pop_requested(&mut self) -> Option<T> {
        self.lanes[..Lane::Early as usize]
            .iter_mut()
            .find_map(VecDeque::pop_front)
    }
}

/// Remaining compute wait allowance: the smaller of what remains in the
/// frame's wall-clock `window` (`since_frame_first`) and what remains in this
/// pipeline's own compilation `budget` (`making_for`).
pub(crate) fn compute_left(
    since_frame_first: Duration,
    making_for: Duration,
    window: Duration,
    budget: Duration,
) -> Duration {
    window
        .saturating_sub(since_frame_first)
        .min(budget.saturating_sub(making_for))
}

/// Result of waiting for a pending pipeline on a recording thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WaitOutcome {
    pub(crate) waited: Duration,
    pub(crate) ready: bool,
    pub(crate) used_compute_budget: bool,
    pub(crate) compute_timed_out: bool,
    pub(crate) pipeline_timed_out: bool,
}

/// Tracks per-frame graphics and compute wait budgets independently.
pub(crate) struct WaitBudgets {
    graphics_budget: Duration,
    /// Per pipeline: how long it may be in the making (a stalled compiler).
    compute_budget: Duration,
    /// The frame's wall-clock compute window, if any
    /// ([`compute_frame_window`]).
    frame_window: Option<Duration>,
    /// The longest one compute wait lasts in all ([`COMPUTE_WAIT_MAX`]).
    compute_wait_max: Duration,
    /// `(frame, cumulative_spent)` for the shared graphics wait budget.
    graphics: Mutex<(u64, Duration)>,
    /// `(frame, first_wait_instant)` for the wall-clock compute wait window.
    compute_first: Mutex<(u64, Option<Instant>)>,
}

impl WaitBudgets {
    /// The runtime's: [`GRAPHICS_BUDGET`], [`COMPUTE_BUDGET`] and the
    /// window `MANGROVE_COMPUTE_FRAME_BUDGET` asks for (none by default).
    #[cfg(windows)]
    pub(crate) fn new() -> Self {
        Self::with_frame_window(
            GRAPHICS_BUDGET,
            COMPUTE_BUDGET,
            compute_frame_window(),
            COMPUTE_WAIT_MAX,
        )
    }

    /// With a frame window as long as the per-pipeline budget, as the
    /// runtime had before compute dispatches waited for their pipelines.
    #[cfg(test)]
    pub(crate) const fn with_budgets(graphics_budget: Duration, compute_budget: Duration) -> Self {
        Self::with_frame_window(
            graphics_budget,
            compute_budget,
            Some(compute_budget),
            COMPUTE_WAIT_MAX,
        )
    }

    pub(crate) const fn with_frame_window(
        graphics_budget: Duration,
        compute_budget: Duration,
        frame_window: Option<Duration>,
        compute_wait_max: Duration,
    ) -> Self {
        Self {
            graphics_budget,
            compute_budget,
            frame_window,
            compute_wait_max,
            graphics: Mutex::new((u64::MAX, Duration::ZERO)),
            compute_first: Mutex::new((u64::MAX, None)),
        }
    }

    /// A compute dispatch's wait without a frame window: until its pipeline
    /// is made, unless the pipeline has been in the making for
    /// `compute_budget` (a stalled compiler) or the wait has lasted
    /// `compute_wait_max`. A pipeline still queued behind others is waited
    /// for: the dispatch is the title's, and its work may be what later
    /// frames build on.
    fn wait_made(
        &self,
        making_elapsed: impl Fn() -> Duration,
        is_ready: impl Fn() -> bool,
        done: &(Mutex<()>, Condvar),
    ) -> WaitOutcome {
        let started = Instant::now();
        let (lock, cond) = done;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !is_ready()
            && making_elapsed() < self.compute_budget
            && started.elapsed() < self.compute_wait_max
        {
            let rest = self.compute_wait_max.saturating_sub(started.elapsed());
            held = cond
                .wait_timeout(held, rest.min(COMPUTE_WAIT_SLICE))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        drop(held);
        let ready = is_ready();
        WaitOutcome {
            waited: started.elapsed(),
            ready,
            used_compute_budget: true,
            compute_timed_out: !ready,
            pipeline_timed_out: !ready && making_elapsed() >= self.compute_budget,
        }
    }

    /// Waits on `done` until `is_ready()` becomes true or the applicable
    /// budget expires.
    ///
    /// When `sync_compute` is true and `making_elapsed()` is below
    /// `compute_budget`, waits until the pipeline is made ([`Self::wait_made`]),
    /// or, with a frame window, against that per-frame wall-clock window,
    /// without touching the graphics budget either way. Otherwise waits
    /// against the per-frame graphics budget.
    pub(crate) fn wait_for(
        &self,
        frame: u64,
        sync_compute: bool,
        making_elapsed: impl Fn() -> Duration,
        is_ready: impl Fn() -> bool,
        done: &(Mutex<()>, Condvar),
    ) -> WaitOutcome {
        let making_before = making_elapsed();
        let use_compute = sync_compute && making_before < self.compute_budget;
        let window = match self.frame_window {
            None if use_compute => return self.wait_made(making_elapsed, is_ready, done),
            window => window.unwrap_or(self.compute_budget),
        };
        let left = if use_compute {
            let mut first = self.compute_first.lock().unwrap_or_else(|e| e.into_inner());
            if first.0 == u64::MAX || frame > first.0 {
                *first = (frame, Some(Instant::now()));
            }
            let since = first.1.map_or(Duration::ZERO, |at| at.elapsed());
            compute_left(since, making_before, window, self.compute_budget)
        } else {
            let mut spent = self.graphics.lock().unwrap_or_else(|e| e.into_inner());
            if spent.0 != u64::MAX && frame < spent.0 {
                // A thread that read an older frame number gets nothing,
                // rather than resetting the newer frame's budget to spend
                // again.
                Duration::ZERO
            } else {
                if spent.0 == u64::MAX || frame > spent.0 {
                    *spent = (frame, Duration::ZERO);
                }
                self.graphics_budget.saturating_sub(spent.1)
            }
        };

        if left.is_zero() {
            let ready = is_ready();
            return WaitOutcome {
                waited: Duration::ZERO,
                ready,
                used_compute_budget: use_compute,
                compute_timed_out: use_compute && !ready,
                pipeline_timed_out: use_compute
                    && !ready
                    && making_elapsed() >= self.compute_budget,
            };
        }

        let started = Instant::now();
        let (lock, cond) = done;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !is_ready() {
            let rest = left.saturating_sub(started.elapsed());
            if rest.is_zero() {
                break;
            }
            held = cond
                .wait_timeout(held, rest)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        drop(held);

        let waited = started.elapsed();
        let ready = is_ready();
        if !use_compute {
            let mut spent = self.graphics.lock().unwrap_or_else(|e| e.into_inner());
            if spent.0 == frame {
                spent.1 = spent.1.saturating_add(waited);
            }
        }
        WaitOutcome {
            waited,
            ready,
            used_compute_budget: use_compute,
            compute_timed_out: use_compute && !ready,
            pipeline_timed_out: use_compute && !ready && making_elapsed() >= self.compute_budget,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn switch_defaults_on_and_disables_on_zero() {
        assert!(value_is_enabled(None));
        assert!(value_is_enabled(Some(OsStr::new("1"))));
        assert!(value_is_enabled(Some(OsStr::new("true"))));
        assert!(!value_is_enabled(Some(OsStr::new("0"))));
    }

    #[test]
    fn requested_compute_jumps_ahead_of_graphics_and_early() {
        let mut q = PriorityQueue::new();
        q.push(lane_for(false, false), "early-gfx");
        q.push(lane_for(false, true), "early-compute");
        q.push(lane_for(true, false), "req-gfx");
        q.push(lane_for(true, true), "req-compute");

        assert_eq!(q.pop(), Some("req-compute"));
        assert_eq!(q.pop(), Some("req-gfx"));
        assert_eq!(q.pop(), Some("early-gfx"));
        assert_eq!(q.pop(), Some("early-compute"));
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn pipelines_set_on_a_list_go_after_those_waited_for_and_before_early_starts() {
        let mut q = PriorityQueue::new();
        q.push(Lane::Early, "early");
        q.push(Lane::Soon, "soon 1");
        q.push(Lane::Graphics, "drawn");
        q.push(Lane::Soon, "soon 2");
        q.push(Lane::Compute, "dispatched");
        assert_eq!(q.pop(), Some("dispatched"));
        assert_eq!(q.pop(), Some("drawn"));
        assert_eq!(q.pop(), Some("soon 1"));
        assert_eq!(q.pop(), Some("soon 2"));
        assert_eq!(q.pop(), Some("early"));
        assert_eq!(q.pop(), None);
    }

    #[test]
    fn workers_that_take_only_requested_pipelines_leave_the_early_starts() {
        let mut q = PriorityQueue::new();
        q.push(Lane::Early, "early");
        q.push(Lane::Soon, "soon");
        q.push(Lane::Graphics, "drawn");
        q.push(Lane::Compute, "dispatched");
        assert_eq!(q.pop_requested(), Some("dispatched"));
        assert_eq!(q.pop_requested(), Some("drawn"));
        assert_eq!(q.pop_requested(), Some("soon"));
        assert_eq!(q.pop_requested(), None);
        assert_eq!(q.pop(), Some("early"));
    }

    #[test]
    fn compute_left_respects_frame_and_pipeline_bounds() {
        let s = Duration::from_secs;
        let (w, b) = (COMPUTE_BUDGET, COMPUTE_BUDGET);
        assert_eq!(compute_left(s(0), s(0), w, b), COMPUTE_BUDGET);
        assert_eq!(compute_left(COMPUTE_BUDGET, s(0), w, b), Duration::ZERO);
        assert_eq!(compute_left(s(0), COMPUTE_BUDGET, w, b), Duration::ZERO);
        assert_eq!(compute_left(s(3), s(8), w, b), COMPUTE_BUDGET - s(8));
        assert_eq!(compute_left(s(8), s(3), w, b), COMPUTE_BUDGET - s(8));
        // A frame window longer than the per-pipeline budget
        // (`MANGROVE_COMPUTE_FRAME_BUDGET=30`) is not cut to that budget.
        assert_eq!(compute_left(s(12), s(0), s(30), b), COMPUTE_BUDGET);
        assert_eq!(compute_left(s(25), s(0), s(30), b), s(5));
        assert_eq!(compute_left(s(25), s(8), s(30), b), s(2));
    }

    /// A cold compute dispatch waits for its pipeline even after the frame's
    /// shorter graphics budget is exhausted, while graphics pipelines remain
    /// asynchronous and drop immediately.
    #[test]
    fn cold_compute_waits_after_graphics_budget_is_exhausted() {
        // The compute window is far longer than the worker's 70 ms, so a
        // worker thread that starts late under load still lands inside it;
        // the wait ends as soon as the worker signals.
        let budgets = WaitBudgets::with_budgets(Duration::from_millis(30), Duration::from_secs(5));
        let done = Arc::new((Mutex::new(()), Condvar::new()));

        // Exhaust frame 1's graphics budget with a slow graphics pipeline.
        let gfx1 = budgets.wait_for(1, false, || Duration::ZERO, || false, &done);
        assert!(!gfx1.ready);
        assert!(!gfx1.used_compute_budget);

        // A second cold graphics pipeline on the same frame drops immediately.
        let gfx2 = budgets.wait_for(1, false, || Duration::ZERO, || false, &done);
        assert!(!gfx2.ready);
        assert_eq!(gfx2.waited, Duration::ZERO);

        // A cold compute pipeline whose worker finishes in 70 ms (> 30 ms
        // graphics budget) completes instead of dropping.
        let ready = Arc::new(AtomicBool::new(false));
        let ready_worker = ready.clone();
        let done_worker = done.clone();
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(70));
            ready_worker.store(true, Ordering::Release);
            let _held = done_worker.0.lock().unwrap();
            done_worker.1.notify_all();
        });

        let cs = budgets.wait_for(
            1,
            true,
            || Duration::ZERO,
            || ready.load(Ordering::Acquire),
            &done,
        );
        worker.join().unwrap();
        assert!(cs.ready, "cold compute dispatch must wait for its pipeline");
        assert!(cs.used_compute_budget);
        assert!(!cs.compute_timed_out);
        assert!(!cs.pipeline_timed_out);
    }

    /// With compute wait disabled (`sync_compute = false`), a compute dispatch
    /// shares the graphics budget and drops once it is spent.
    #[test]
    fn disabled_compute_wait_uses_graphics_budget() {
        let budgets =
            WaitBudgets::with_budgets(Duration::from_millis(20), Duration::from_millis(500));
        let done = (Mutex::new(()), Condvar::new());

        let first = budgets.wait_for(1, false, || Duration::ZERO, || false, &done);
        assert!(!first.ready);
        let second = budgets.wait_for(1, false, || Duration::ZERO, || false, &done);
        assert!(!second.ready);
        assert!(!second.used_compute_budget);
        assert_eq!(second.waited, Duration::ZERO);
    }

    /// A recording thread that read the frame number before another moved it
    /// on neither waits nor resets the newer frame's graphics budget, so
    /// that frame cannot spend its budget twice.
    #[test]
    fn stale_frame_does_not_reset_the_graphics_budget() {
        let budgets =
            WaitBudgets::with_budgets(Duration::from_millis(20), Duration::from_millis(500));
        let done = (Mutex::new(()), Condvar::new());

        // Frame 2 spends its whole graphics budget on a cold pipeline.
        let newer = budgets.wait_for(2, false, || Duration::ZERO, || false, &done);
        assert!(!newer.ready);
        assert!(newer.waited >= Duration::from_millis(20));

        // A thread still on frame 1 gets nothing.
        let stale = budgets.wait_for(1, false, || Duration::ZERO, || false, &done);
        assert!(!stale.ready);
        assert_eq!(stale.waited, Duration::ZERO);

        // Frame 2's budget is still spent.
        let again = budgets.wait_for(2, false, || Duration::ZERO, || false, &done);
        assert!(!again.ready);
        assert_eq!(again.waited, Duration::ZERO);
        assert_eq!(*budgets.graphics.lock().unwrap(), (2, newer.waited));

        // The next frame gets a fresh budget.
        let next = budgets.wait_for(3, false, || Duration::ZERO, || false, &done);
        assert!(next.waited >= Duration::from_millis(20));
    }

    /// A compute pipeline that exceeds its per-pipeline compilation cap stops
    /// getting the extended compute wait on subsequent frames, and concurrent
    /// compute waits share one wall-clock frame window.
    ///
    /// The upper bounds on `waited` are kept far from the waits they check:
    /// with the whole suite running in parallel, a condvar timeout can wake
    /// tens of milliseconds late (#747).
    #[test]
    fn compute_waits_stop_after_pipeline_and_frame_caps() {
        let compute_budget = Duration::from_secs(5);
        let budgets = WaitBudgets::with_budgets(Duration::from_millis(20), compute_budget);
        let done = (Mutex::new(()), Condvar::new());

        // Pipeline has already been compiling for all but 40 ms of its cap, so
        // it waits only for those 40 ms, not for the frame's whole window.
        let started_making = Instant::now() - (compute_budget - Duration::from_millis(40));
        let first = budgets.wait_for(1, true, || started_making.elapsed(), || false, &done);
        assert!(!first.ready);
        assert!(first.used_compute_budget);
        assert!(first.compute_timed_out);
        assert!(first.pipeline_timed_out);
        assert!(first.waited < compute_budget / 2);

        // On the next frame, the same stalled pipeline falls back to the short
        // graphics budget rather than burning another compute window.
        let next_frame = budgets.wait_for(2, true, || started_making.elapsed(), || false, &done);
        assert!(!next_frame.ready);
        assert!(!next_frame.used_compute_budget);
        assert!(next_frame.waited < compute_budget / 2);

        // Frame 3: once the wall-clock compute window expires, another compute
        // dispatch on the same frame drops immediately without waiting again.
        // A short window keeps the test fast; nothing here bounds a wait from
        // above.
        let budgets =
            WaitBudgets::with_budgets(Duration::from_millis(20), Duration::from_millis(120));
        let frame3_a = budgets.wait_for(3, true, || Duration::ZERO, || false, &done);
        assert!(frame3_a.compute_timed_out);
        let frame3_b = budgets.wait_for(3, true, || Duration::ZERO, || false, &done);
        assert!(frame3_b.compute_timed_out);
        assert_eq!(frame3_b.waited, Duration::ZERO);
    }

    /// A cold first world frame: one worker makes the frame's compute
    /// pipelines one after the other, each in 15 ms, while the recording
    /// thread meets their dispatches in order. With a frame window (as
    /// before) the dispatches past it are dropped, as GTA VI's first world
    /// frame lost 36 to 102 of them, after which its interiors stayed dark
    /// for the whole run; without one (the default with the title's hang
    /// watchdog off) every dispatch gets its pipeline.
    fn cold_frame(frame_window: Option<Duration>) -> (usize, usize) {
        const PIPELINES: usize = 24;
        const EACH: Duration = Duration::from_millis(15);
        let budgets = WaitBudgets::with_frame_window(
            Duration::from_millis(20),
            Duration::from_millis(500),
            frame_window,
            Duration::from_secs(5),
        );
        let done = Arc::new((Mutex::new(()), Condvar::new()));
        // Per pipeline: when the worker started it, whether it is made.
        let started: Arc<Vec<Mutex<Option<Instant>>>> =
            Arc::new((0..PIPELINES).map(|_| Mutex::new(None)).collect());
        let made: Arc<Vec<AtomicBool>> =
            Arc::new((0..PIPELINES).map(|_| AtomicBool::new(false)).collect());
        let worker = {
            let (done, started, made) = (done.clone(), started.clone(), made.clone());
            std::thread::spawn(move || {
                for i in 0..PIPELINES {
                    *started[i].lock().unwrap() = Some(Instant::now());
                    std::thread::sleep(EACH);
                    made[i].store(true, Ordering::Release);
                    let _held = done.0.lock().unwrap();
                    done.1.notify_all();
                }
            })
        };
        let mut ran = 0;
        for i in 0..PIPELINES {
            let outcome = budgets.wait_for(
                1,
                true,
                || {
                    started[i]
                        .lock()
                        .unwrap()
                        .map_or(Duration::ZERO, |at| at.elapsed())
                },
                || made[i].load(Ordering::Acquire),
                &done,
            );
            assert!(outcome.used_compute_budget);
            ran += usize::from(outcome.ready);
        }
        worker.join().unwrap();
        (ran, PIPELINES)
    }

    #[test]
    fn a_frame_window_drops_the_compute_dispatches_of_a_cold_frame() {
        let (ran, all) = cold_frame(Some(Duration::from_millis(100)));
        assert!(
            ran < all,
            "past the window dispatches are dropped ({ran} of {all} ran)"
        );
    }

    #[test]
    fn without_a_frame_window_every_compute_dispatch_of_a_cold_frame_runs() {
        let (ran, all) = cold_frame(None);
        assert_eq!(ran, all);
    }

    /// Without a frame window a pipeline the compiler has been on for longer
    /// than the per-pipeline budget still ends the wait (a stalled compiler),
    /// and the next frame's dispatch of it falls back to the graphics budget.
    ///
    /// The waits last about 40 ms and exactly the 20 ms graphics budget, and
    /// are bounded above by half the backstop they must be told apart from:
    /// with the whole suite running in parallel, a condvar timeout can wake
    /// well over 100 ms late (as in #747).
    #[test]
    fn without_a_frame_window_a_stalled_compiler_ends_the_wait() {
        let backstop = Duration::from_secs(5);
        let budgets = WaitBudgets::with_frame_window(
            Duration::from_millis(20),
            Duration::from_millis(120),
            None,
            backstop,
        );
        let done = (Mutex::new(()), Condvar::new());
        let started_making = Instant::now() - Duration::from_millis(80);
        let first = budgets.wait_for(1, true, || started_making.elapsed(), || false, &done);
        assert!(!first.ready);
        assert!(first.compute_timed_out);
        assert!(first.pipeline_timed_out);
        assert!(first.waited < backstop / 2, "{:?}", first.waited);
        let next = budgets.wait_for(2, true, || started_making.elapsed(), || false, &done);
        assert!(!next.used_compute_budget);
        assert!(
            next.waited >= Duration::from_millis(20),
            "{:?}",
            next.waited
        );
        assert!(next.waited < backstop / 2, "{:?}", next.waited);
    }

    /// A pipeline no worker ever starts is waited for at most the backstop.
    #[test]
    fn without_a_frame_window_a_pipeline_never_started_waits_the_backstop() {
        let budgets = WaitBudgets::with_frame_window(
            Duration::from_millis(20),
            Duration::from_millis(120),
            None,
            Duration::from_millis(250),
        );
        let done = (Mutex::new(()), Condvar::new());
        let outcome = budgets.wait_for(1, true, || Duration::ZERO, || false, &done);
        assert!(!outcome.ready);
        assert!(outcome.compute_timed_out);
        assert!(!outcome.pipeline_timed_out);
        assert!(outcome.waited >= Duration::from_millis(250));
        assert!(outcome.waited < Duration::from_secs(2));
    }

    #[test]
    fn the_frame_window_follows_its_switch_and_the_hang_watchdog() {
        let s = Duration::from_secs;
        assert_eq!(frame_window_from(Some("4"), true), Some(s(4)));
        assert_eq!(
            frame_window_from(Some("2.5"), false),
            Some(Duration::from_millis(2500))
        );
        assert_eq!(frame_window_from(Some("0"), false), None);
        assert_eq!(frame_window_from(Some("1e30"), false), None);
        assert_eq!(frame_window_from(Some("inf"), false), None);
        assert_eq!(frame_window_from(None, true), None);
        assert_eq!(frame_window_from(None, false), Some(COMPUTE_BUDGET));
        assert_eq!(frame_window_from(Some("soon"), false), Some(COMPUTE_BUDGET));
        assert_eq!(frame_window_from(Some("soon"), true), None);
    }
}
