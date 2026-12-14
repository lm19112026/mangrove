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
    let guard = lock_gate(ahead);
    if !ahead {
        STATS[Stat::Own as usize].fetch_add(1, Ordering::Relaxed);
    }
    mark.acquired();
    Some(GateGuard {
        _guard: guard,
        _mark: mark,
    })
}

/// [`GATE`], helping the sync in progress meanwhile; a wait not `ahead`
/// counted as the worker's.
fn lock_gate(ahead: bool) -> MutexGuard<'static, ()> {
    match GATE.try_lock() {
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
    }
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
// `MANGROVE_HEAPSYNC_COVER=1` (off by default): the submit worker's own sync
// skipped where a finished sync covers its submission. Ported from
// day/hitch4 4d1258c72 (`MANGROVE_HITCH_FIX` bit 16, never measured) onto
// night/best, as a switch of its own.
//
// Each sync takes a number when it begins, before it takes anything
// ([`take_begins`], in `descriptor::sync_heaps_held`), and notes it done when
// it has made every slot it took ([`take_done`]). Syncs go one at a time
// ([`one_at_a_time`]), so a sync numbered `n` begins after every lower one
// finished, and once the highest done is `n` all of them are.
//
// A submission needs the slots the title wrote for its lists made, and
// those it wrote are written by the time the lists are released: at
// `ExecuteCommandLists` for lists nothing holds back then, or once their
// waits hold ([`released_now`], noted by `queue` on each list). A sync
// that begins after that takes every range those writes marked: the
// write's mark is made before the release is noted (a fault, a hooked store
// or our own call on the writing thread), and [`released_now`] and
// [`take_begins`] are ordered by a full fence on both sides. The title does
// not rewrite the slots of submitted work until its fence moves, which is
// at its landing, after the launch (the module doc): what that sync made of
// them is still what they hold when the submission launches.
//
// Two more things change what a sync makes and are not the title's writes
// for these lists: our own writes into heap memory (copy-backs of what
// shaders wrote, page mappings, kernel and DirectStorage writes;
// `crate::watch`) and views forgotten (`descriptor::forget`: a slot left
// stale is made null by the next sync to pass it, `MANGROVE_STALE_LEFT_FORGET`).
// Each moves [`HOST_NEEDS`] to the number a sync must have to see it
// ([`host_wrote_heaps`]). A submission needs a sync numbered at least the
// highest of its lists' and [`HOST_NEEDS`] as it is at its preparation:
// what the worker's own sync there would have seen. Without one finished
// (or in progress, then waited for), the worker syncs itself, as before.

/// Syncs begun: the number of the last one (from 1).
static TAKES_BEGUN: AtomicU64 = AtomicU64::new(0);
/// The highest number of a sync done: every sync up to it is.
static TAKES_DONE: AtomicU64 = AtomicU64::new(0);
/// The least number of a sync that sees our latest own write into heap
/// memory or the latest view forgotten (0: none yet).
static HOST_NEEDS: AtomicU64 = AtomicU64::new(0);

/// A heap sync begins: its number, taken before it takes the written ranges.
pub(crate) fn take_begins() -> u64 {
    let n = TAKES_BEGUN.fetch_add(1, Ordering::SeqCst) + 1;
    // Its takes come after; the release noted on another thread before
    // this number was handed out was made after that thread's writes
    // (and their marks): a full fence on both sides ([`released_now`]).
    std::sync::atomic::fence(Ordering::SeqCst);
    n
}

/// The sync numbered `n` has made every slot it took.
pub(crate) fn take_done(n: u64) {
    TAKES_DONE.fetch_max(n, Ordering::SeqCst);
}

/// The least number of a sync that takes what was marked before now: the
/// one after the last that began.
pub(crate) fn released_now() -> u64 {
    std::sync::atomic::fence(Ordering::SeqCst);
    TAKES_BEGUN.load(Ordering::SeqCst) + 1
}

/// Our own write into heap memory just now (`forgot`: views forgotten): the
/// next preparations need a sync that began after it (switch on only).
pub(crate) fn host_wrote_heaps(forgot: bool) {
    if skip_on() {
        HOST_NEEDS.fetch_max(released_now(), Ordering::SeqCst);
        SKIPS[if forgot { Skip::Forgets } else { Skip::HostWrites } as usize]
            .fetch_add(1, Ordering::Relaxed);
    }
}

/// `MANGROVE_HEAPSYNC_COVER=1`, where it can run: syncs go one at a time and
/// `mangrove-prep-next` makes them ([`on`]); not with the view head
/// (`MANGROVE_GPU_VIEWS` with `MANGROVE_GPU_VIEWS_HEAD`: the worker's sync
/// after a landing reads back the miss slots of landed rounds), GPU heaps
/// (`MANGROVE_GPU_HEAPS`: the worker's sync waits for the head of the launch
/// before) or records mode, which make the worker's own sync do more than a
/// sync ahead.
pub(crate) fn skip_on() -> bool {
    #[cfg(test)]
    if TEST_SKIP.load(Ordering::Acquire) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::switch::on("MANGROVE_HEAPSYNC_COVER") {
            return false;
        }
        #[cfg(windows)]
        let other = crate::descriptor::gpu_views::head_enabled()
            || crate::descriptor::gpu::enabled()
            || crate::records::on();
        #[cfg(not(windows))]
        let other = false;
        let can = on() && !other;
        if can {
            tracing::info!(
                "the submit worker skips its own heap sync where a finished sync covers its submission \
                 (MANGROVE_HEAPSYNC_COVER=1)"
            );
        } else {
            tracing::warn!(
                "MANGROVE_HEAPSYNC_COVER is left off: it needs MANGROVE_PREP_OVERLAP=1, and not the GPU view \
                 head, MANGROVE_GPU_HEAPS or records mode"
            );
        }
        can
    })
}

/// Tests: the switch on, whatever the environment says.
#[cfg(test)]
pub(crate) static TEST_SKIP: AtomicBool = AtomicBool::new(false);

/// What the worker does about its own sync ([`skip_own_sync`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OwnSync {
    /// A finished sync covers the submission: none of its own.
    Covered,
    /// The covering sync is in progress: wait for it, none of its own.
    WaitFor(u64),
    /// Its own: a list was not seen released at a known sync number.
    Unreleased,
    /// Its own: no sync began after its lists' release.
    Behind,
    /// Its own: our own heap write (or a forgotten view) since the last
    /// sync that began.
    Host,
}

/// The choice for a submission whose lists need a sync numbered `lists`
/// (`None`: one was not seen released), our own heap writes `host`, with
/// syncs up to `begun` begun and up to `done` finished.
pub(crate) fn choose(lists: Option<u64>, host: u64, begun: u64, done: u64) -> OwnSync {
    let Some(lists) = lists else {
        return OwnSync::Unreleased;
    };
    let needed = lists.max(host).max(1);
    if done >= needed {
        OwnSync::Covered
    } else if begun >= needed {
        OwnSync::WaitFor(needed)
    } else if begun >= lists.max(1) {
        OwnSync::Host
    } else {
        OwnSync::Behind
    }
}

/// The sync number a submission's lists need: the highest of theirs, `None`
/// when one was not seen released (0) or there are none.
pub(crate) fn lists_need(lists: impl IntoIterator<Item = u64>) -> Option<u64> {
    let mut any = false;
    let mut need = Some(0u64);
    for n in lists {
        any = true;
        need = need.and_then(|m| (n != 0).then_some(m.max(n)));
    }
    if any { need } else { None }
}

/// At the head of a preparation (`Host::prepare_submission`), with the sync
/// numbers its lists need (0: not seen released, [`released_now`]
/// otherwise): whether it may go on without a sync of its own. Waits for
/// the covering sync if it is in progress, making chunks of it meanwhile.
pub(crate) fn skip_own_sync(lists: impl IntoIterator<Item = u64>) -> bool {
    if !skip_on() {
        return false;
    }
    let choice = choose(
        lists_need(lists),
        HOST_NEEDS.load(Ordering::SeqCst),
        TAKES_BEGUN.load(Ordering::SeqCst),
        TAKES_DONE.load(Ordering::SeqCst),
    );
    let count = |k: Skip| {
        SKIPS[k as usize].fetch_add(1, Ordering::Relaxed);
    };
    match choice {
        OwnSync::Covered => {
            count(Skip::Skipped);
            true
        }
        OwnSync::WaitFor(needed) => {
            let waiting = Instant::now();
            let mark = crate::hang::waits(&HANG_GATE);
            let done = || (TAKES_DONE.load(Ordering::SeqCst) >= needed).then_some(());
            // A sync takes its number holding the gate, so the covering one
            // holds it now or is done: once the gate is free it is done,
            // unless it ended without making all it took (a panic).
            let covered = crate::sync_parallel::help_until(GATE_HELP_FOR, done).is_some() || {
                drop(GATE.lock().unwrap_or_else(|e| e.into_inner()));
                done().is_some()
            };
            mark.acquired();
            let ns = waiting.elapsed().as_nanos() as u64;
            SKIPS[Skip::WaitNs as usize].fetch_add(ns, Ordering::Relaxed);
            if !covered {
                count(Skip::Behind);
                return false;
            }
            STATS[Stat::Waits as usize].fetch_add(1, Ordering::Relaxed);
            STATS[Stat::WaitNs as usize].fetch_add(ns, Ordering::Relaxed);
            count(Skip::Skipped);
            count(Skip::Waited);
            true
        }
        OwnSync::Unreleased => {
            count(Skip::Unreleased);
            false
        }
        OwnSync::Behind => {
            count(Skip::Behind);
            false
        }
        OwnSync::Host => {
            count(Skip::Host);
            false
        }
    }
}

/// The counters of [`SKIPS`].
#[derive(Clone, Copy)]
enum Skip {
    /// Own syncs skipped.
    Skipped,
    /// Of them, after waiting for the covering one in progress.
    Waited,
    /// Kept: a list not seen released.
    Unreleased,
    /// Kept: no sync begun after the release (or the covering one ended
    /// without being done).
    Behind,
    /// Kept: our own heap write or a forgotten view since the last begun.
    Host,
    /// Our own writes into heap memory noted.
    HostWrites,
    /// Calls forgetting views noted.
    Forgets,
    /// Nanoseconds waiting for a covering sync in progress.
    WaitNs,
    /// Nanoseconds of release walks at `ExecuteCommandLists` and CPU
    /// signals (`queue`), and at the worker's takes with the chain.
    WalkNs,
    /// `MANGROVE_HEAPSYNC_COVER_CHAIN=1`: segments released with a wait met
    /// by a released segment's bottom-of-pipe write.
    ChainHeld,
    /// Released with a wait met by a flight in the air or a piece taken.
    ChainElsewhere,
    /// Of both, released by the walks at the worker's takes.
    ChainAtTake,
    /// Walks at the worker's takes.
    TakeWalks,
}

/// [`Skip`] since the last frame report.
static SKIPS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// A release walk took `ns` (`queue`).
pub(crate) fn note_walk(ns: u64) {
    SKIPS[Skip::WalkNs as usize].fetch_add(ns, Ordering::Relaxed);
}

/// `MANGROVE_HEAPSYNC_COVER_CHAIN=1` (with `MANGROVE_HEAPSYNC_COVER=1` able
/// to run, [`skip_on`]): a segment held behind a wait is seen released when
/// GPU work already released writes the waited value at its bottom of pipe
/// (a released segment, a flight in the air, a piece the worker takes),
/// not only once the value is in memory: it then runs with nothing more
/// from the title, which cannot order its writes for it after its
/// `ExecuteCommandLists` (`crate::hold::Held::visit_released_with`). Off by
/// default.
pub(crate) fn chain_on() -> bool {
    #[cfg(test)]
    if TEST_CHAIN.load(Ordering::Acquire) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::switch::on("MANGROVE_HEAPSYNC_COVER_CHAIN") {
            return false;
        }
        let can = skip_on();
        if can {
            tracing::info!(
                "segments behind waits that released GPU work meets count as released \
                 (MANGROVE_HEAPSYNC_COVER_CHAIN=1)"
            );
        } else {
            tracing::warn!("MANGROVE_HEAPSYNC_COVER_CHAIN is left off: it needs MANGROVE_HEAPSYNC_COVER=1");
        }
        can
    })
}

/// Tests: the chain on, whatever the environment says.
#[cfg(test)]
pub(crate) static TEST_CHAIN: AtomicBool = AtomicBool::new(false);

/// A chained release walk released `via_held` and `via_elsewhere` segments
/// (`at_take`: at the worker's take).
pub(crate) fn note_chain(via_held: u32, via_elsewhere: u32, at_take: bool) {
    SKIPS[Skip::ChainHeld as usize].fetch_add(u64::from(via_held), Ordering::Relaxed);
    SKIPS[Skip::ChainElsewhere as usize].fetch_add(u64::from(via_elsewhere), Ordering::Relaxed);
    if at_take {
        SKIPS[Skip::ChainAtTake as usize]
            .fetch_add(u64::from(via_held + via_elsewhere), Ordering::Relaxed);
        SKIPS[Skip::TakeWalks as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// Tests: the sync numbers, set (begun, done, host).
#[cfg(test)]
pub(crate) fn set_takes_for_test(begun: u64, done: u64, host: u64) {
    TAKES_BEGUN.store(begun, Ordering::SeqCst);
    TAKES_DONE.store(done, Ordering::SeqCst);
    HOST_NEEDS.store(host, Ordering::SeqCst);
}

/// Tests: the sync numbers (begun, done, host).
#[cfg(test)]
pub(crate) fn takes_for_test() -> (u64, u64, u64) {
    (
        TAKES_BEGUN.load(Ordering::SeqCst),
        TAKES_DONE.load(Ordering::SeqCst),
        HOST_NEEDS.load(Ordering::SeqCst),
    )
}

/// Tests: skipped, waited, unreleased, behind, host since the last call.
#[cfg(test)]
pub(crate) fn skips_for_test() -> [u64; 5] {
    let k = SKIPS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    [k[0], k[1], k[2], k[3], k[4]]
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
    if skip_on() {
        let k = SKIPS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
        tracing::info!(
            "the submit worker's own heap syncs skipped (MANGROVE_HEAPSYNC_COVER=1) per frame: {:.1} \
             ({:.1} after waiting {:.2} ms for the covering one); kept: lists not seen released {:.1}, no sync \
             begun after the release {:.1}, our heap writes since {:.1} (heap writes of ours {:.1}, views \
             forgotten {:.1}); release walks {:.2} ms",
            per(k[Skip::Skipped as usize]),
            per(k[Skip::Waited as usize]),
            ms(k[Skip::WaitNs as usize]),
            per(k[Skip::Unreleased as usize]),
            per(k[Skip::Behind as usize]),
            per(k[Skip::Host as usize]),
            per(k[Skip::HostWrites as usize]),
            per(k[Skip::Forgets as usize]),
            ms(k[Skip::WalkNs as usize]),
        );
        if chain_on() {
            tracing::info!(
                "segments seen released through GPU work ahead (MANGROVE_HEAPSYNC_COVER_CHAIN=1) per frame: \
                 {:.1} behind a released segment's write, {:.1} behind a flight in the air or a piece taken; \
                 {:.1} of them at the worker's takes ({:.1} walks)",
                per(k[Skip::ChainHeld as usize]),
                per(k[Skip::ChainElsewhere as usize]),
                per(k[Skip::ChainAtTake as usize]),
                per(k[Skip::TakeWalks as usize]),
            );
        }
    }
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

    /// The choice: covered by a finished sync, wait for the covering one in
    /// progress, or a sync of its own, and why.
    #[test]
    fn the_own_sync_is_skipped_only_behind_a_covering_sync() {
        assert_eq!(choose(None, 0, 9, 9), OwnSync::Unreleased);
        assert_eq!(choose(Some(5), 0, 5, 5), OwnSync::Covered);
        assert_eq!(choose(Some(5), 0, 9, 7), OwnSync::Covered);
        assert_eq!(choose(Some(5), 0, 6, 4), OwnSync::WaitFor(5));
        assert_eq!(choose(Some(5), 0, 4, 4), OwnSync::Behind);
        // Our heap write after the lists' release: a later sync is needed.
        assert_eq!(choose(Some(5), 7, 6, 6), OwnSync::Host);
        assert_eq!(choose(Some(5), 7, 7, 6), OwnSync::WaitFor(7));
        assert_eq!(choose(Some(5), 7, 8, 7), OwnSync::Covered);
        assert_eq!(choose(Some(5), 7, 4, 4), OwnSync::Behind);
        // No sync at all yet: never covered.
        assert_eq!(choose(Some(0), 0, 0, 0), OwnSync::Behind);
    }

    /// A submission needs the highest of its lists' numbers; one list not
    /// seen released (0), or no list at all, leaves it its own sync.
    #[test]
    fn a_submission_needs_the_highest_of_its_lists() {
        assert_eq!(lists_need([3, 7, 5]), Some(7));
        assert_eq!(lists_need([3, 0, 5]), None);
        assert_eq!(lists_need(std::iter::empty::<u64>()), None);
    }

    /// The switch is off by default: without it nothing is skipped and no
    /// heap write is noted.
    #[test]
    fn nothing_is_skipped_without_the_switch() {
        let _serial = test_serial();
        TEST_SKIP.store(false, Ordering::Release);
        if std::env::var_os("MANGROVE_HEAPSYNC_COVER").is_none() {
            assert!(!skip_on());
            set_takes_for_test(3, 3, 0);
            assert!(!skip_own_sync([2]));
            host_wrote_heaps(false);
            assert_eq!(takes_for_test(), (3, 3, 0));
            set_takes_for_test(0, 0, 0);
        }
    }

    /// The numbers: a sync begun after a release is the one it needs; our
    /// heap writes ask for the one after the last begun.
    #[test]
    fn a_release_needs_the_next_sync_to_begin() {
        let _serial = test_serial();
        TEST_SKIP.store(true, Ordering::Release);
        set_takes_for_test(10, 10, 0);
        assert_eq!(released_now(), 11);
        let n = take_begins();
        assert_eq!(n, 11);
        assert_eq!(released_now(), 12);
        take_done(n);
        host_wrote_heaps(false);
        assert_eq!(takes_for_test(), (11, 11, 12));
        // Done only moves forward.
        take_done(3);
        assert_eq!(takes_for_test().1, 11);
        TEST_SKIP.store(false, Ordering::Release);
        set_takes_for_test(0, 0, 0);
    }

    /// The worker's decision with the numbers as they are: covered lists go
    /// without a sync; a list not seen released, a submission without
    /// lists, and our heap writes after the last sync begun keep it.
    #[test]
    fn the_worker_skips_its_sync_only_when_covered() {
        let _serial = test_serial();
        TEST_SKIP.store(true, Ordering::Release);
        let _ = skips_for_test();
        set_takes_for_test(3, 3, 0);
        assert!(skip_own_sync([2, 3]));
        assert!(!skip_own_sync([2, 0]), "a list not seen released");
        assert!(!skip_own_sync(std::iter::empty::<u64>()), "no lists");
        assert!(!skip_own_sync([4]), "no sync begun after the release");
        set_takes_for_test(3, 3, 4);
        assert!(!skip_own_sync([2]), "our heap write after the last sync");
        assert_eq!(skips_for_test(), [1, 0, 2, 1, 1]);
        TEST_SKIP.store(false, Ordering::Release);
        set_takes_for_test(0, 0, 0);
    }

    /// With the covering sync in progress the worker waits for it alone and
    /// goes on without one of its own; a sync that ended without being done
    /// (a panic) leaves it its own.
    #[test]
    fn the_worker_waits_for_the_covering_sync_in_progress() {
        let _serial = test_serial();
        TEST_SKIP.store(true, Ordering::Release);
        let _ = skips_for_test();
        set_takes_for_test(4, 3, 0);
        let (held, release) = std::sync::mpsc::channel::<()>();
        let syncing = std::thread::spawn(move || {
            let _gate = GATE.lock().unwrap_or_else(|e| e.into_inner());
            held.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(30));
            take_done(4);
        });
        release.recv().unwrap();
        let waited = Instant::now();
        assert!(skip_own_sync([4]));
        assert!(waited.elapsed() >= Duration::from_millis(20), "it waited for the sync");
        syncing.join().unwrap();
        assert_eq!(skips_for_test(), [1, 1, 0, 0, 0]);
        // Begun, never done, the gate free: its own sync.
        set_takes_for_test(5, 4, 0);
        assert!(!skip_own_sync([5]));
        assert_eq!(skips_for_test(), [0, 0, 0, 1, 0]);
        TEST_SKIP.store(false, Ordering::Release);
        set_takes_for_test(0, 0, 0);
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
