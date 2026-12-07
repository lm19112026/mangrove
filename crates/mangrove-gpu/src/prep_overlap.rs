//! The next host submission's heap sync beside the rest of this one's
//! preparation (`MANGROVE_PREP_OVERLAP=1`, off by default).
//!
//! The submit worker prepares one host submission after another, and the
//! first part of each preparation is the heap sync
//! ([`crate::descriptor::sync_heaps`]): every slot the title wrote since the
//! last sync is made again. The sync needs nothing of the submission before
//! it. A sync makes the slots the title wrote up to that moment, and a
//! submission only needs one that ends after its lists were released.
//! Everything after the sync (uploads, the lists' steps and title copies,
//! the flush of refreshes, landings, preludes, the launch) keeps its order
//! on the worker.
//!
//! With the switch, once a preparation's heap sync is done
//! (`Host::prepare_submission`, [`kick`]), `mangrove-prep-next` syncs for the
//! next preparation while the worker goes on with the rest of this one. It
//! syncs again, at most every `MANGROVE_PREP_OVERLAP_MS` (1 by default; `0`:
//! once), until a sync of the worker's begins ([`arrived`]), and for at most
//! [`AGAIN_FOR`] after a kick. The title writes its heaps all through a
//! frame, so one sync right after this one's would leave the next
//! preparation everything written later.
//!
//! Syncs go one at a time ([`one_at_a_time`]): the next preparation's own
//! sync waits for one in progress here, because that one took the written
//! ranges (and the descriptor stores' marks) and the submission needs their
//! slots made. Then it makes only what the title wrote since.
//!
//! Why a sync beside the worker's preparation is exact: it makes what the
//! title wrote by then, as a sync at the head of the next preparation would.
//! The title does not rewrite the slots of work it has submitted until that
//! work's fence moves, and our fences move when the work lands. So the
//! submission being prepared, and the flights in the air, read no slot a
//! sync here changes. The same holds for the syncs `main` already makes
//! while flights are in the air (`MANGROVE_PREP_AHEAD`, `MANGROVE_SYNC_EARLY`),
//! and for the title's own view calls, which make slots while the worker
//! prepares.
//!
//! **Not with `MANGROVE_GPU_HEAPS`, nor with `MANGROVE_GPU_VIEWS` unless
//! the head is on** ([`allowed`]): there a sync writes view rows ahead
//! (`MangroveWriteAhead`) and queues the translations that read them, and
//! our D3D12 takes the rows, then the translations, at the head of each
//! submission. A sync on this thread can run while the launch thread takes
//! a head, so its rows could land a head after the translations that read
//! them. With `MANGROVE_GPU_VIEWS_HEAD=1` every row goes through
//! `MangroveWriteAhead` — applied at the head before its translations, in
//! queue order — the syncs wait for one in progress at the gate, and the
//! worker's launch follows its sync, so the ordering holds and the overlap
//! runs. On the worker that cannot happen: it syncs before it launches, and
//! waits for the head of the launch before (`host::wait_until_head_drained`).
//! With `MANGROVE_GPU_HEAPS` (without the head) the overlap stays off, and
//! the log says so.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

/// Whether the overlap may run with these switches: not with constants
/// translated on the GPU at a submission's head, and not with views unless
/// the head is on — with it, every row goes through `MangroveWriteAhead`
/// (applied at the head of the next submission, before its translations),
/// the syncs wait for the gate one at a time, and the worker's launch
/// follows its sync, so a row published beside the worker's preparation
/// reaches the same head as the translations that read it (or the next
/// one's, as a miss the ring makes one submission late).
fn allowed(asked: bool, gpu_views: bool, gpu_heaps: bool, head: bool) -> bool {
    asked && (!gpu_views || head) && !gpu_heaps
}

/// `MANGROVE_PREP_OVERLAP=1` (and [`allowed`]).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if TEST_OVERLAP.load(Ordering::Acquire) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("MANGROVE_PREP_OVERLAP");
        let (views, heaps) = (
            crate::switch::on("MANGROVE_GPU_VIEWS"),
            crate::switch::on("MANGROVE_GPU_HEAPS"),
        );
        let head = views && crate::descriptor::gpu_views::head_enabled();
        let on = allowed(asked, views, heaps, head);
        if on {
            tracing::info!(
                again_ms = again_every().map_or(0, |d| d.as_millis() as u64),
                "the next preparation's heap sync runs on mangrove-prep-next beside the rest of this one \
                 (MANGROVE_PREP_OVERLAP=1)"
            );
        } else if asked {
            tracing::warn!(
                "MANGROVE_PREP_OVERLAP is left off: with MANGROVE_GPU_VIEWS without the head, or \
                 MANGROVE_GPU_HEAPS, a heap sync's rows and translations must reach the same \
                 submission's head, which a sync beside a launch cannot promise"
            );
        }
        on
    })
}

/// Tests: the overlap on, whatever the switch says.
#[cfg(test)]
pub(crate) static TEST_OVERLAP: AtomicBool = AtomicBool::new(false);

/// Whether new views' rows are made on `mangrove-prep-next`:
/// `MANGROVE_GPU_VIEWS_HEAD=1` queues every new view's key at its call
/// ([`crate::descriptor::gpu_views::queue_pending_row`]) and this thread
/// publishes the rows in the background of the submissions, beside the
/// worker's preparation — the sync itself never makes rows.
fn rows_on() -> bool {
    crate::descriptor::gpu_views::head_enabled()
}

/// `MANGROVE_PREP_OVERLAP_MS`: the least time between two syncs
/// `mangrove-prep-next` makes for one preparation (1 ms by default; `0`: one
/// sync, no more).
fn again_every() -> Option<Duration> {
    static MS: OnceLock<u64> = OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("MANGROVE_PREP_OVERLAP_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1)
    });
    (ms > 0).then(|| Duration::from_millis(ms))
}

/// The longest `mangrove-prep-next` keeps syncing for one preparation
/// without the next one's sync beginning (the title paused, a loading
/// screen): then it waits for the next kick.
const AGAIN_FOR: Duration = Duration::from_millis(250);

// ---------------------------------------------------------------------------
// The gate: one heap sync at a time.

/// Whether syncs go one at a time: with the switch, or in a test that asks
/// for it ([`test_gate`]).
fn gated() -> bool {
    #[cfg(test)]
    if TEST_GATE.load(Ordering::Acquire) > 0 {
        return true;
    }
    on()
}

/// Tests: how many tests have syncs go one at a time ([`test_gate`]).
#[cfg(test)]
static TEST_GATE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Tests: syncs go one at a time while the guard lives.
#[cfg(test)]
pub(crate) fn test_gate() -> impl Drop {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            TEST_GATE.fetch_sub(1, Ordering::AcqRel);
        }
    }
    TEST_GATE.fetch_add(1, Ordering::AcqRel);
    Off
}

/// One sync at a time: [`crate::descriptor::sync_heaps`] holds it while it
/// takes the written ranges and makes their slots.
static GATE: Mutex<()> = Mutex::new(());

/// What the hang watchdog names (`crate::hang`, `MANGROVE_HANG_DUMP=1`).
static HANG_GATE: crate::hang::Label =
    crate::hang::Label("the heap syncs' gate (MANGROVE_PREP_OVERLAP, one sync at a time)");
static HANG_IDLE: crate::hang::Label =
    crate::hang::Label("mangrove-prep-next's wait for a kick (idle)");
static HANG_AHEAD: crate::hang::Label =
    crate::hang::Label("mangrove-prep-next's syncs for the next preparation");

/// [`GATE`] held, marked for the hang watchdog.
pub(crate) struct GateGuard {
    _guard: MutexGuard<'static, ()>,
    _mark: crate::hang::Mark,
}

thread_local! {
    /// Whether this thread syncs ahead (`mangrove-prep-next`, tests).
    static AHEAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Held by every heap sync while the switch is on. A sync waits for the one
/// in progress on another thread to finish making the slots it took. A sync
/// not made ahead ends the syncs made for it ([`arrived`]); its wait is
/// counted as the worker's.
pub(crate) fn one_at_a_time() -> Option<GateGuard> {
    if !gated() {
        return None;
    }
    let ahead = AHEAD.with(std::cell::Cell::get);
    if !ahead {
        arrived();
    }
    let mark = crate::hang::waits(&HANG_GATE);
    let guard = match GATE.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let waiting = Instant::now();
            // `MANGROVE_SYNC_PARTS`: until the sync in progress lets the
            // gate go this thread makes chunks of its batches (it took the
            // ranges this one needs made).
            let helped =
                crate::sync_parallel::help_until(GATE_HELP_FOR, || match GATE.try_lock() {
                    Ok(guard) => Some(guard),
                    Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
                    Err(std::sync::TryLockError::WouldBlock) => None,
                });
            let guard = match helped {
                Some(guard) => guard,
                None => GATE.lock().unwrap_or_else(|e| e.into_inner()),
            };
            if !ahead {
                STATS[Stat::Waits as usize].fetch_add(1, Ordering::Relaxed);
                STATS[Stat::WaitNs as usize]
                    .fetch_add(waiting.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            guard
        }
    };
    if !ahead {
        STATS[Stat::Own as usize].fetch_add(1, Ordering::Relaxed);
    }
    mark.acquired();
    Some(GateGuard {
        _guard: guard,
        _mark: mark,
    })
}

/// `MANGROVE_SYNC_PARTS`: the longest a thread at the gate looks for chunks
/// of the sync in progress before it sleeps on the gate as without the
/// switch (a wait was 2.3 ms on average in the old line's run mt359).
const GATE_HELP_FOR: Duration = Duration::from_millis(6);

/// Whether this thread's syncs count as ahead (`mangrove-prep-next`, or
/// inside [`as_ahead`]).
pub(crate) fn is_ahead() -> bool {
    AHEAD.with(std::cell::Cell::get)
}

/// Runs `f` as `mangrove-prep-next` does: its syncs count as ahead and do
/// not end the syncs made ahead.
pub(crate) fn as_ahead<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            AHEAD.with(|a| a.set(self.0));
        }
    }
    let _reset = Reset(AHEAD.with(|a| a.replace(true)));
    f()
}

/// One sync ahead, through the gate; none if a sync not made ahead began
/// since the last kick (it covers what this one would take). Whether it
/// synced.
pub(crate) fn sync_once() -> bool {
    let one = as_ahead(one_at_a_time);
    if one.is_some() && ARRIVED.load(Ordering::Acquire) && !keep_going() {
        return false;
    }
    crate::descriptor::sync_heaps_held();
    true
}

/// Tests: [`sync_once`] syncs even after a sync not made ahead began.
#[cfg(test)]
static TEST_KEEP_GOING: AtomicBool = AtomicBool::new(false);

fn keep_going() -> bool {
    #[cfg(test)]
    if TEST_KEEP_GOING.load(Ordering::Acquire) {
        return true;
    }
    false
}

/// Tests: syncs ahead go on whatever arrives while the guard lives.
#[cfg(test)]
pub(crate) fn test_keep_going() -> impl Drop {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            TEST_KEEP_GOING.store(false, Ordering::Release);
        }
    }
    TEST_KEEP_GOING.store(true, Ordering::Release);
    Off
}

fn made_again() -> u64 {
    crate::descriptor::SYNC_STATS[crate::descriptor::SyncStat::Made as usize]
        .load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// `mangrove-prep-next`.

/// Whether a sync not made ahead has begun since the last [`kick`]: the
/// next preparation's own, which ends the ones made for it.
static ARRIVED: AtomicBool = AtomicBool::new(true);

/// A heap sync not made ahead begins ([`one_at_a_time`]).
fn arrived() {
    ARRIVED.store(true, Ordering::Release);
    // `MANGROVE_SYNC_PARTS`: `mangrove-prep-next`, asleep between two syncs,
    // wakes to make chunks of this one.
    if crate::sync_parallel::queued() {
        drop(NAP.0.lock().unwrap_or_else(|e| e.into_inner()));
        NAP.1.notify_all();
    }
}

/// `MANGROVE_SYNC_PARTS`: where `mangrove-prep-next` sleeps between two
/// syncs, so that [`arrived`] can wake it.
static NAP: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// `MANGROVE_SYNC_PARTS`: the longest `mangrove-prep-next` looks for chunks
/// of the worker's sync after it began, before it sleeps until the next
/// kick (the worker's syncs took 1.5 ms each in the old line's run mt359,
/// and a kick follows each).
const HELP_FOR: Duration = Duration::from_millis(5);

/// Whether the next sync is asked for, and the condition the thread waits on.
static WORK: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

/// `MANGROVE_SYNC_AT_ECL=1` (off by default; needs `MANGROVE_PREP_OVERLAP=1`):
/// whether the title's `ExecuteCommandLists` asks for a sync ahead
/// ([`at_submit`]).
fn at_submit_on() -> bool {
    #[cfg(test)]
    if TEST_AT_SUBMIT.load(Ordering::Acquire) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_SYNC_AT_ECL"))
}

#[cfg(test)]
pub(crate) static TEST_AT_SUBMIT: AtomicBool = AtomicBool::new(false);

/// Title submissions that asked for a sync ahead, and of them those that
/// found one already asked for and not begun (`MANGROVE_SYNC_AT_ECL=1`),
/// since the last frame report.
static AT_SUBMIT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title called `ExecuteCommandLists` (`MANGROVE_SYNC_AT_ECL=1`, D1/D3):
/// the slots it wrote for these lists are made now, on `mangrove-prep-next`,
/// instead of when the submission's preparation is asked for, which is after
/// the flight before it landed. Exact as every sync ahead is (the module
/// doc): the title rewrites no slot of work it has submitted before that
/// work's fence moves, so the sync makes what any later sync would, only
/// earlier; the worker's own sync still follows and makes what was written
/// since. Nothing is waited for here: the title thread takes a lock and
/// notifies. Counts apart from [`kick`], and leaves the worker's arrival
/// flag alone.
pub(crate) fn at_submit() {
    if !at_submit_on() || !on() {
        return;
    }
    start();
    AT_SUBMIT[0].fetch_add(1, Ordering::Relaxed);
    let mut work = WORK.0.lock().unwrap_or_else(|e| e.into_inner());
    if *work {
        AT_SUBMIT[1].fetch_add(1, Ordering::Relaxed);
    }
    *work = true;
    WORK.1.notify_one();
}

/// A preparation's heap sync is done: the next preparation's begins now,
/// on `mangrove-prep-next` (started at the first call). With the head
/// ([`rows_on`]) the thread wakes to publish the new views' rows beside it.
pub(crate) fn kick() {
    if !on() && !rows_on() {
        return;
    }
    start();
    if on() {
        STATS[Stat::Kicks as usize].fetch_add(1, Ordering::Relaxed);
        ARRIVED.store(false, Ordering::Release);
    }
    let mut work = WORK.0.lock().unwrap_or_else(|e| e.into_inner());
    if *work && on() {
        // One asked for and not begun: it takes what this one would.
        STATS[Stat::Merged as usize].fetch_add(1, Ordering::Relaxed);
    }
    *work = true;
    WORK.1.notify_one();
}

fn start() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("mangrove-prep-next".into())
            .spawn(|| {
                // `MANGROVE_PREP_NEXT_QOS=1`: on the fastest cores (D3 step 6).
                crate::cores::started(crate::cores::Role::PrepNext);
                run()
            });
    });
}

fn run() {
    loop {
        // `MANGROVE_SYNC_PARTS`: the worker's own sync has begun (it ended
        // the syncs made for it below), and until its kick this thread has
        // nothing to do: it makes chunks of that sync's batches.
        if on() && crate::sync_parallel::queued() && ARRIVED.load(Ordering::Acquire) {
            let _ = crate::sync_parallel::help_until(HELP_FOR, || {
                (*WORK.0.lock().unwrap_or_else(|e| e.into_inner())).then_some(())
            });
        }
        {
            let _idle = crate::hang::within(&HANG_IDLE);
            let mut work = WORK.0.lock().unwrap_or_else(|e| e.into_inner());
            while !*work {
                work = WORK.1.wait(work).unwrap_or_else(|e| e.into_inner());
            }
            *work = false;
        }
        let _ahead = crate::hang::within(&HANG_AHEAD);
        if on() {
            let kicked = Instant::now();
            loop {
                let started = Instant::now();
                let made = made_again();
                if !sync_once() {
                    break;
                }
                // Counted here, so that the line (and the tests) count only
                // this thread's syncs.
                STATS[Stat::Syncs as usize].fetch_add(1, Ordering::Relaxed);
                STATS[Stat::SyncNs as usize]
                    .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                STATS[Stat::Made as usize]
                    .fetch_add(made_again().saturating_sub(made), Ordering::Relaxed);
                // Again while the worker is still busy with the rest of its
                // preparation; done once its next sync has begun.
                let Some(every) = again_every() else {
                    break;
                };
                if ARRIVED.load(Ordering::Acquire) || kicked.elapsed() > AGAIN_FOR {
                    break;
                }
                if let Some(left) = every.checked_sub(started.elapsed()) {
                    if crate::sync_parallel::queued() {
                        // As the sleep, ended by the worker's sync beginning.
                        let nap = NAP.0.lock().unwrap_or_else(|e| e.into_inner());
                        let _ = NAP
                            .1
                            .wait_timeout_while(nap, left, |_| !ARRIVED.load(Ordering::Acquire))
                            .unwrap_or_else(|e| e.into_inner());
                    } else {
                        std::thread::sleep(left);
                    }
                }
                if ARRIVED.load(Ordering::Acquire) {
                    break;
                }
            }
            if rows_on() {
                // A test with both hooks on: the rows after the syncs.
                crate::descriptor::gpu_views::drain_pending_rows();
            }
        } else if rows_on() {
            // `MANGROVE_GPU_VIEWS_HEAD=1`: the new views' rows, published
            // while the worker goes on with the rest of its preparation.
            crate::descriptor::gpu_views::drain_pending_rows();
        }
    }
}

/// The overlap's state for the hang watchdog (`crate::hang`), read without
/// waiting for a lock.
pub(crate) fn hang_state() -> String {
    if !on() {
        return "MANGROVE_PREP_OVERLAP off".into();
    }
    format!(
        "MANGROVE_PREP_OVERLAP: {}; {}; a sync not made ahead arrived since the last kick {}",
        crate::hang::try_state(&GATE, "the gate", |_| String::new()),
        crate::hang::try_state(&WORK.0, "mangrove-prep-next's kick", |w| format!(
            "asked {w}"
        )),
        ARRIVED.load(Ordering::Acquire)
    )
}

/// What the frame report's line counts, since the last one.
#[derive(Clone, Copy)]
enum Stat {
    /// Kicks: preparations whose sync was done.
    Kicks,
    /// Of them, taken by one asked for before and not begun.
    Merged,
    /// Syncs run on `mangrove-prep-next`.
    Syncs,
    /// Their nanoseconds, the wait for the gate included.
    SyncNs,
    /// Slots they made again.
    Made,
    /// Syncs not made ahead (the worker's).
    Own,
    /// Of them, those that waited for one ahead in progress.
    Waits,
    /// Their nanoseconds waiting.
    WaitNs,
}

static STATS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The counters since the last call, by [`Stat`].
fn take() -> [u64; 8] {
    STATS.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

/// The frame report's line, per frame over `frames`.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let s = take();
    if at_submit_on() {
        let asked = AT_SUBMIT[0].swap(0, Ordering::Relaxed);
        let merged = AT_SUBMIT[1].swap(0, Ordering::Relaxed);
        tracing::info!(
            "heap syncs asked at the title's ExecuteCommandLists (MANGROVE_SYNC_AT_ECL=1) per frame: {:.1} \
             ({:.1} taken by one asked before)",
            asked as f64 / frames,
            merged as f64 / frames,
        );
    }
    let per = |n: u64| n as f64 / frames;
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    tracing::info!(
        "next preparations' heap syncs beside this one's rest (MANGROVE_PREP_OVERLAP=1) per frame: {:.1} asked \
         ({:.1} taken by one asked before), {:.1} run on mangrove-prep-next in {:.1} ms, {:.0} slots made there; \
         the submit worker's own syncs {:.1}, {:.1} of them waited for one in progress, {:.1} ms",
        per(s[Stat::Kicks as usize]),
        per(s[Stat::Merged as usize]),
        per(s[Stat::Syncs as usize]),
        ms(s[Stat::SyncNs as usize]),
        per(s[Stat::Made as usize]),
        per(s[Stat::Own as usize]),
        per(s[Stat::Waits as usize]),
        ms(s[Stat::WaitNs as usize]),
    );
}

/// Tests: whether a sync ahead is asked for and not yet taken.
#[cfg(test)]
pub(crate) fn ask_pending_for_test() -> bool {
    *WORK.0.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) fn at_submit_counts_for_test() -> [u64; 2] {
    AT_SUBMIT.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

#[cfg(test)]
pub(crate) fn take_for_test() -> [u64; 8] {
    take()
}

/// Tests: the tests that switch the overlap's test hooks on, or read its
/// counters, one at a time (the hooks and counters are the process's).
#[cfg(test)]
pub(crate) fn test_serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Views without the head, or constants translated on the GPU at a
    /// submission's head, turn the overlap off.
    #[test]
    fn the_overlap_stays_off_with_gpu_views_or_heaps() {
        assert!(allowed(true, false, false, false));
        assert!(!allowed(false, false, false, false));
        assert!(!allowed(true, true, false, false), "MANGROVE_GPU_VIEWS");
        assert!(!allowed(true, false, true, false), "MANGROVE_GPU_HEAPS");
        assert!(!allowed(true, true, true, false));
        assert!(
            !allowed(true, false, true, true),
            "constants, even with the head"
        );
    }

    /// The exclusion lifts with `MANGROVE_GPU_VIEWS_HEAD=1`: every row goes
    /// through `MangroveWriteAhead`, ordered at the head before the
    /// translations that read them, so a sync beside the worker's
    /// preparation cannot strand a row one head late.
    #[test]
    fn the_overlap_runs_with_gpu_views_when_the_head_orders_the_rows() {
        assert!(
            allowed(true, true, false, true),
            "views with the head: the overlap runs"
        );
        assert!(
            !allowed(true, true, true, true),
            "constants still exclude, head or not"
        );
    }
}
