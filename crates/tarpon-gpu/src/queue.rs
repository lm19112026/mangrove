//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

#[cfg(all(test, windows))]
pub(crate) const QUEUE_IID: Iid = QUEUE_IIDS[0];

#[cfg(all(test, windows))]
impl QueueDesc {
    pub(crate) fn compute() -> Self {
        Self {
            kind: 2,
            priority: 0,
            flags: 0,
            nodes: 0,
        }
    }
}

#[cfg(all(test, windows))]
pub(crate) fn submit_one(queue: This, list: This) {
    execute(queue, 1, &list);
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Queue>(this)
}

/// Queues the lists' host lists behind what the queue holds, and runs what
/// may run (`crate::hold`; decision 0007).
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    // The submitting thread is a title thread like any other
    // (`TARPON_TITLE_PRIORITY`); `execute_x` runs through here too.
    crate::title_priority::seen();
    #[cfg(not(windows))]
    let _ = this;
    if lists.is_null() {
        return;
    }
    #[cfg(windows)]
    if crate::host::host().is_some() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        title_submits();
        let arrived = std::time::Instant::now();
        // Lists recorded for a later translation are translated before the
        // queues' lock is taken: the translation may want it.
        {
            // A translation the title's thread runs here counts under this line
            // (`TARPON_TITLE_SPLIT=1`), not under the methods it replays.
            let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
            for &l in lists {
                crate::list::settle(l);
            }
        }
        let settled = std::time::Instant::now();
        let mut held = held_for(Why::Submission);
        let entered = std::time::Instant::now();
        // Direct title memory: the lookups made for these lists see the
        // arena's changes the title made before it submitted them.
        crate::direct::submitting();
        // `TARPON_HEAPSYNC_COVER=1`: each segment is seen released below.
        let skip = crate::prep_overlap::skip_on();
        for &l in lists {
            let list_segments = crate::list::segments(l);
            // `TARPON_PREENCODE_ASK_EARLY=1`: only counted here (where the RT pieces are, by queue kind); the ask is
            // made where the held queues release the segments (`pump_ready_under_drain`), in the order they launch
            // in. Asking per title queue at the title's submission put the asks in the order of the submissions,
            // not of the launches, and missed the lists of the compute queue.
            crate::external::note_settled_pieces(&list_segments, queue(this).kind);
            for segment in list_segments {
                if skip {
                    segment.submitted_for_sync();
                }
                let waits = segment.waits();
                // Whose queue it is, for a flight cut over two host queues
                // (`TARPON_ASYNC_QUEUE=1`, `host::split`).
                crate::host::split::note_queue(&segment, queue(this).kind == 2);
                held.push(this as usize, Item::Segment(segment, waits));
                crate::drain_prep::arrived();
            }

            if let Some(snap) = crate::list::clone_framegen_snapshot(l) {
                crate::external::push_framegen_snapshot(snap);
            }
        }
        account().submissions += 1;
        // `TARPON_HEAPSYNC_COVER=1`: the segments nothing holds back are
        // released now, after the title wrote their slots (and those it held
        // back before, whose waits hold now).
        if skip {
            note_released(&held);
        }
        // `TARPON_SYNC_AT_ECL=1`: the heap sync for what the title wrote
        // starts now, beside the flight in the air.
        crate::prep_overlap::at_submit();
        if crate::gap_trace::on() {
            use crate::gap_trace::{Label::S, span};
            let now = std::time::Instant::now();
            span(S("title ExecuteCommandLists: settling its lists"), arrived, settled);
            span(S("title ExecuteCommandLists: waiting for the queues' lock"), settled, entered);
            span(S("title ExecuteCommandLists: queueing its work"), entered, now);
        }
        if crate::timeline::enabled() {
            crate::timeline::title(count, arrived, settled, entered, std::time::Instant::now());
        }
        if crate::host::async_submit_enabled() {
            drop(held);
            ensure_submit_worker();
            wake_submit();
            add_run(Why::Submission, entered);
        } else if crate::host::flight1_enabled() {
            drop(held);
            add_run(Why::Submission, entered);
            pump_unlocked(Why::Submission);
        } else {
            // The submission has landed and the queues' lock is free: a
            // listed frame's per-submission dumps run now, not inside the
            // submission they follow (#585). Behind the submit worker or
            // Flight-1 the pump runs elsewhere: `present` dumps what it
            // recorded.
            pump_then_dump(held, Why::Submission);
        }
        return;
    }
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// `TARPON_HEAPSYNC_COVER=1`: the held list segments nothing holds back
/// any more (`crate::hold::Held::visit_released`) are seen released now: a
/// sync that begins after this takes what the title wrote for them, which it
/// did before their release (`crate::prep_overlap`). Each release is noted
/// after it was seen. A segment taken before it was seen released has its
/// own sync at its preparation.
///
/// `TARPON_HEAPSYNC_COVER_CHAIN=1`: a segment whose waits GPU work already
/// released meets (a released segment's bottom-of-pipe write, a flight in the
/// air asked without waiting for its lock) is released now too
/// (`crate::hold::Held::visit_released_with`).
#[cfg(windows)]
fn note_released(held: &Holding) {
    let walking = std::time::Instant::now();
    if crate::prep_overlap::chain_on() {
        let host = crate::host::host();
        let in_air = |w: &crate::hold::ValueWait| host.is_some_and(|h| h.in_air_bop_writes_now(w));
        let visited = note_released_chained(held, &in_air);
        crate::prep_overlap::note_chain(visited.via_held, visited.via_elsewhere, false);
    } else {
        let _ = held.visit_released(&read_value, &held_fence, &|s| s.seen_released(), &mut |s| {
            s.note_released(crate::prep_overlap::released_now())
        });
    }
    crate::prep_overlap::note_walk(walking.elapsed().as_nanos() as u64);
}

/// `TARPON_HEAPSYNC_COVER_CHAIN=1`: the release walk with waits met by
/// released segments of the queues or by `elsewhere`.
#[cfg(windows)]
pub(crate) fn note_released_chained(
    held: &Holding,
    elsewhere: &dyn Fn(&crate::hold::ValueWait) -> bool,
) -> crate::hold::Visited {
    let will_write =
        |s: &std::sync::Arc<crate::host::HostList>, w: &crate::hold::ValueWait| s.will_write(w);
    held.visit_released_with(
        &read_value,
        &held_fence,
        &|s| s.seen_released(),
        &mut |s| s.note_released(crate::prep_overlap::released_now()),
        Some(&crate::hold::Chain {
            will_write: &will_write,
            elsewhere,
        }),
    )
}

/// `TARPON_HEAPSYNC_COVER_CHAIN=1`, on the submit worker as it takes a
/// piece (`taken`) from the queues: the held segments whose waits the piece,
/// a flight in the air or a released segment writes are released now.
#[cfg(windows)]
fn note_released_at_take(held: &Holding, taken: &[(std::sync::Arc<crate::host::HostList>, bool)]) {
    let walking = std::time::Instant::now();
    // The piece itself is released: the pump took it with its waits met.
    for (s, _) in taken {
        s.note_released(crate::prep_overlap::released_now());
    }
    let host = crate::host::host();
    let elsewhere = |w: &crate::hold::ValueWait| {
        taken.iter().any(|(s, _)| s.will_write(w))
            || host.is_some_and(|h| h.in_air_bop_writer(w).is_some())
    };
    let visited = note_released_chained(held, &elsewhere);
    crate::prep_overlap::note_chain(visited.via_held, visited.via_elsewhere, true);
    crate::prep_overlap::note_walk(walking.elapsed().as_nanos() as u64);
}

/// `TARPON_HEAPSYNC_COVER=1`: a fence moved on the CPU (the title's
/// Signal): the held segments it lets go are seen released now.
#[cfg(windows)]
pub(crate) fn note_released_after_signal() {
    if crate::prep_overlap::skip_on() {
        note_released(&held());
    }
}

#[cfg(all(windows, test))]
pub(crate) fn create_direct_for_test() -> This {
    let null = std::ptr::null();
    let desc = QueueDesc {
        kind: 0,
        priority: 0,
        flags: 0,
        nodes: 0,
    };
    let mut q = null;
    assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
    q
}

#[cfg(all(windows, test))]
pub(crate) fn create_kind_for_test(kind: u32) -> This {
    let null = std::ptr::null();
    let desc = QueueDesc { kind, priority: 0, flags: 0, nodes: 0 };
    let mut q = null;
    assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
    q
}

#[cfg(all(windows, test))]
pub(crate) fn execute_for_test(this: This, lists: &[This]) {
    execute(this, lists.len() as u32, lists.as_ptr());
}

#[cfg(all(windows, test))]
pub(crate) fn signal_for_test(this: This, fence: This, value: u64) -> HRESULT {
    signal(this, fence, value)
}

#[cfg(all(windows, test))]
pub(crate) fn wait_for_test(this: This, fence: This, value: u64) -> HRESULT {
    wait(this, fence, value)
}

/// Whether the queue has a FIFO item besides its currently running action.
#[cfg(all(windows, test))]
pub(crate) fn pending_operation_for_test(this: This) -> bool {
    held()
        .blocked(&read_value)
        .iter()
        .any(|&(queue, ..)| queue == this as usize)
}

/// `CopyPageMappingsBatchX` with one batch of one range.
#[cfg(all(windows, test))]
pub(crate) fn map_pages_for_test(
    this: This,
    destination: u64,
    kind: u32,
    start: u32,
    count: u32,
    pool: u64,
) -> HRESULT {
    let range = PageRange { kind, start, count };
    let batch = PageBatch {
        destination,
        count: 1,
        ranges: &raw const range,
    };
    copy_page_mappings(this, 1, &batch, pool, start + count, 0)
}

/// What ran held work: the title's submission, a queue's Signal or Wait, a
/// CPU fence call, PresentX, host work of ours that runs synchronously
/// behind the queued work (`TARPON_ASYNC_SUBMIT=1` or `TARPON_FLIGHT1=1`:
/// read-backs, captures, page mappings), our timer, or a completed Flight-1
/// landing.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) enum Why {
    Submission,
    Signal,
    Wait,
    Fence,
    Present,
    Sync,
    Timer,
    #[cfg(windows)]
    Flight,
}

#[cfg(windows)]
use crate::hold::{Action, Item, Ready};

/// Every queue's held work.
#[cfg(windows)]
type Holding = crate::hold::Held<std::sync::Arc<crate::host::HostList>>;

#[cfg(windows)]
static HELD: std::sync::Mutex<Holding> = std::sync::Mutex::new(crate::hold::Held::new());

/// Serializes unlocked pumping (`tarpon-submit`, `drain_submit`, and
/// `TARPON_FLIGHT1=1` direct calls). Strictly above `HELD` in the lock DAG.
#[cfg(windows)]
static SUBMIT_DRAIN: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(windows)]
static SUBMIT_WORK: (std::sync::Mutex<bool>, std::sync::Condvar) =
    (std::sync::Mutex::new(false), std::sync::Condvar::new());

/// What the hang watchdog names (`crate::hang`, `TARPON_HANG_DUMP=1`).
#[cfg(windows)]
static HANG_DRAIN: crate::hang::Label = crate::hang::Label("SUBMIT_DRAIN (the queues' pump)");
#[cfg(windows)]
static HANG_HELD: crate::hang::Label = crate::hang::Label("HELD (every queue's held work)");
#[cfg(windows)]
static HANG_IDLE: crate::hang::Label = crate::hang::Label("tarpon-submit's wait for work (idle)");
#[cfg(windows)]
static HANG_PRESENTS: crate::hang::Label =
    crate::hang::Label("a wait for queued presents to be prepared or shown (PresentX)");

#[cfg(windows)]
thread_local! {
    /// True while this thread holds `SUBMIT_DRAIN` (so nested `Host::execute`
    /// calls on the submit worker do not re-enter `drain_submit`).
    static ON_SUBMIT_THREAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(windows)]
struct OnSubmit(bool);

#[cfg(windows)]
impl OnSubmit {
    fn enter() -> Self {
        Self(ON_SUBMIT_THREAD.with(|c| c.replace(true)))
    }
}

#[cfg(windows)]
impl Drop for OnSubmit {
    fn drop(&mut self) {
        ON_SUBMIT_THREAD.with(|c| c.set(self.0));
    }
}

#[cfg(windows)]
fn ensure_submit_worker() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("tarpon-submit".into())
            .spawn(submit_worker);
    });
}

#[cfg(windows)]
fn wake_submit() {
    *SUBMIT_WORK.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
    SUBMIT_WORK.1.notify_one();
}

#[cfg(windows)]
fn submit_worker() {
    crate::cores::started(crate::cores::Role::Submit);
    IS_WORKER.with(|w| w.set(true));
    loop {
        let idle_from = std::time::Instant::now();
        {
            let _idle = crate::hang::within(&HANG_IDLE);
            let mut work = SUBMIT_WORK.0.lock().unwrap_or_else(|e| e.into_inner());
            while !*work {
                work = SUBMIT_WORK.1.wait(work).unwrap_or_else(|e| e.into_inner());
            }
            *work = false;
        }
        crate::gap_trace::span(
            crate::gap_trace::Label::S("submit worker: idle, waiting for work"),
            idle_from,
            std::time::Instant::now(),
        );
        let started = std::time::Instant::now();
        {
            // The trace and the stall note see this take of the pump lock
            // (`TARPON_TRACE_TITLE_LOCK`, `TARPON_STALL_S`).
            let mut _hold = SiteHold::take(SITE_WORKER);
            let _wait = crate::stall::doing(crate::stall::Doing::DrainLock, 0);
            let _drain = crate::hang::lock(&SUBMIT_DRAIN, &HANG_DRAIN);
            _hold.acquired();
            crate::stall::took(TAKER_DRAIN);
            drop(_wait);
            worker_part(WorkerPart::DrainLock, started);
            let _on = OnSubmit::enter();
            pump_ready_under_drain(Why::Submission);
        }
        WORKER_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

#[cfg(windows)]
thread_local! {
    /// True on `tarpon-submit` ([`submit_worker`]): what it runs counts in
    /// [`WORKER_PARTS`].
    static IS_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the calling thread is the submit worker (`tarpon-submit`).
#[cfg(windows)]
pub(crate) fn on_submit_worker() -> bool {
    IS_WORKER.with(std::cell::Cell::get)
}

/// Parts of the submit worker's busy time ([`WORKER_US`]), in
/// [`WORKER_PART_NAMES`]' order: what the frame report's "submit worker
/// busy" line breaks it into besides the host submissions' landing,
/// preparing and launching.
#[cfg(windows)]
#[derive(Clone, Copy)]
pub(crate) enum WorkerPart {
    /// Waiting for `SUBMIT_DRAIN` (another thread pumping: a present's
    /// drain, our own synchronous host work, a page mapping done at once).
    DrainLock,
    /// Taking the next ready work out of the queues (`HELD`, its lock too).
    Picking,
    /// Running host submissions (`Ready::Segments`), all of it.
    Submissions,
    /// Landing the flights in the air before a page mapping
    /// (`CopyPageMappingsBatchX` queued behind its queue, [`direct_only`]
    /// refusing it).
    MappingLanding,
    /// The page mapping itself; with [`map_behind`] its landing of its
    /// queue's flights too, and the mappings set aside when they run.
    Mapping,
    /// Landing the flights in the air before any other queued action
    /// (a queued present, our host work).
    ActionLanding,
    /// That action itself.
    Action,
    /// Fence signals the queues held.
    Signals,
    /// Noting the frames queued with presents that are prepared now.
    Prepared,
}

/// [`WorkerPart`]'s names, for the frame report.
#[cfg(windows)]
pub(crate) const WORKER_PART_NAMES: [&str; 9] = [
    "waiting for the queues' pump lock",
    "taking ready work",
    "host submissions",
    "landing the flights in the air before a page mapping",
    "page mappings",
    "landing them before another queued action",
    "other queued actions",
    "fence signals",
    "noting frames prepared",
];

/// Microseconds of each [`WorkerPart`] since the last [`take_worker_parts`].
#[cfg(windows)]
static WORKER_PARTS: [AtomicU64; WORKER_PART_NAMES.len()] =
    [const { AtomicU64::new(0) }; WORKER_PART_NAMES.len()];

/// Counts the time since `since` as `part`'s, on the submit worker only.
#[cfg(windows)]
fn worker_part(part: WorkerPart, since: std::time::Instant) {
    if on_submit_worker() {
        WORKER_PARTS[part as usize]
            .fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// `TARPON_LEAN_PUMP=1` (off by default; the coalesced pump of
/// `TARPON_ASYNC_SUBMIT=1`): a take asks each held segment's hazard flags
/// once and keeps the piece's as it grows ([`crate::hold::JoinFlags`]).
/// Without it every join test folds the flags of the whole piece, walking
/// every deferred step of every segment in it, for each segment of a run.
/// It takes the same work either way. In a GTA world frame the keep-stores
/// line's pump spent 62 ms outside host submissions without it, 25 ms with
/// it (runs 88b, 88c); here the worker's line names it ("taking ready
/// work").
#[cfg(windows)]
pub(crate) fn lean_pump() -> bool {
    #[cfg(test)]
    match TEST_LEAN_PUMP.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_LEAN_PUMP");
        if on {
            tracing::info!(
                "the held-work pump asks each segment's flags once a take (TARPON_LEAN_PUMP=1)"
            );
        }
        on
    })
}

/// Tests: [`lean_pump`] (0 as the environment says, 1 off, 2 on).
#[cfg(all(windows, test))]
pub(crate) static TEST_LEAN_PUMP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `TARPON_MAP_BEHIND=1` (off by default): a page mapping queued behind
/// its queue's work (`CopyPageMappingsBatchX`, an [`Item::Action`]) lands
/// only the flights holding that queue's work, through the last of them
/// ([`land_queue_work`], `Host::land_through`), before it maps: flights
/// launched after them with other queues' work stay in the air, as the
/// console runs a queue's mapping after that queue's work and orders it
/// with no other queue's. And without queued presents (every queue action
/// is then a page mapping), a mapping whose queue's work is still in the
/// air is set aside until it lands, its queue held, while the pump takes
/// and launches other queues' work ([`defer_mapping`]). Without the switch
/// the pump lands every flight in the air before any action that needs a
/// landing, and the submit worker waits for the GPU there (2.6 queued
/// mappings a GTA world frame). A queued present lands everything, as
/// before; a mapping over direct memory alone ([`mapping_refusal`]) lands
/// nothing, as before.
#[cfg(windows)]
pub(crate) fn map_behind() -> bool {
    #[cfg(test)]
    match TEST_MAP_BEHIND.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_MAP_BEHIND");
        if on {
            tracing::info!(
                "page mappings land only the flights with their queue's work (TARPON_MAP_BEHIND=1)"
            );
        }
        on
    })
}

/// Tests: [`map_behind`] (0 as the environment says, 1 off, 2 on).
#[cfg(all(windows, test))]
pub(crate) static TEST_MAP_BEHIND: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Tests: host submissions the pump took ([`Ready::Segments`]), counted
/// as they are taken (before they are prepared).
#[cfg(all(windows, test))]
pub(crate) static PIECES_TAKEN: AtomicU64 = AtomicU64::new(0);

/// Per queue, the host submission (its number, `crate::host::submissions_begun`)
/// last holding its work ([`map_behind`]). A leaf lock: nothing is taken
/// under it, and it is taken under `SUBMIT_DRAIN` alone.
#[cfg(windows)]
static LAST_FLIGHT_OF: std::sync::Mutex<Vec<(usize, u64)>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
fn note_last_flight(queues: &[usize], value: u64) {
    let mut last = LAST_FLIGHT_OF.lock().unwrap_or_else(|e| e.into_inner());
    for &q in queues {
        match last.iter_mut().find(|(lq, _)| *lq == q) {
            Some((_, v)) => *v = (*v).max(value),
            None => last.push((q, value)),
        }
    }
}

/// The host submission last holding `queue`'s work, if any did.
#[cfg(windows)]
fn last_flight_of(queue: usize) -> Option<u64> {
    LAST_FLIGHT_OF
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(q, _)| *q == queue)
        .map(|&(_, v)| v)
}

/// Page mappings taken while their queue's work was still in the air
/// ([`defer_mapping`]): the queue, the submission its work lands with, the
/// mapping. Their queues stay running (held) until they ran. A leaf lock:
/// let go before a mapping runs or its queue is let go (`HELD`).
#[cfg(windows)]
static DEFERRED_MAPPINGS: std::sync::Mutex<Vec<(usize, u64, Action)>> =
    std::sync::Mutex::new(Vec::new());

/// [`map_behind`]'s counts since the last frame report: mappings set aside,
/// mappings that landed only their queue's flights, and those that landed
/// every flight (a queue no submission held yet).
#[cfg(windows)]
static MAP_BEHIND_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// With [`map_behind`] and no queued presents: `run`, a page mapping of
/// `queue` that must land its queue's work first, is set aside if the
/// submission holding the queue's last work has not landed (`None`), to run
/// once it has ([`run_due_mappings`]); the pump goes on with other queues'
/// work meanwhile instead of waiting for the GPU. Otherwise `run` back.
#[cfg(windows)]
fn defer_mapping(queue: usize, run: Action) -> Option<Action> {
    if present_queued() {
        return Some(run);
    }
    match last_flight_of(queue) {
        Some(v) if crate::host::submissions_done() < v => {
            DEFERRED_MAPPINGS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((queue, v, run));
            MAP_BEHIND_COUNTS[0].fetch_add(1, Ordering::Relaxed);
            None
        }
        _ => Some(run),
    }
}

/// Runs the page mappings set aside whose queue's work has landed (all of
/// them with `all`: nothing is in the air), oldest first, and lets their
/// queues go on; whether any ran. Each lands its queue's work itself
/// ([`land_queue_work`]), so one whose landing is still under way (its
/// copy-backs) waits for it.
#[cfg(windows)]
fn run_due_mappings(all: bool) -> bool {
    let due: Vec<(usize, u64, Action)> = {
        let mut deferred = DEFERRED_MAPPINGS.lock().unwrap_or_else(|e| e.into_inner());
        if deferred.is_empty() {
            return false;
        }
        let done = crate::host::submissions_done();
        let (due, wait): (Vec<_>, Vec<_>) = std::mem::take(&mut *deferred)
            .into_iter()
            .partition(|&(_, v, _)| all || v <= done);
        *deferred = wait;
        due
    };
    let ran = !due.is_empty();
    for (queue, _, run) in due {
        run();
        held().finish_running(&[queue]);
    }
    ran
}

/// Before a page mapping of `queue` runs (`TARPON_MAP_BEHIND=1`): the
/// queue's work before it has run and landed. The flights through the last
/// holding its work land, those after it stay in the air; for a queue no
/// submission held yet, every flight lands.
#[cfg(windows)]
fn land_queue_work(host: &crate::host::Host, queue: usize) {
    match last_flight_of(queue) {
        Some(v) => {
            host.land_through(v);
            MAP_BEHIND_COUNTS[1].fetch_add(1, Ordering::Relaxed);
        }
        None => {
            host.finish_flight_now();
            MAP_BEHIND_COUNTS[2].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Tests: page mappings set aside so far ([`defer_mapping`]), not cleared.
#[cfg(all(windows, test))]
pub(crate) fn set_aside_for_test() -> u64 {
    MAP_BEHIND_COUNTS[0].load(Ordering::Relaxed)
}

/// [`MAP_BEHIND_COUNTS`] per frame over `frames`, cleared: nothing with
/// the switch off.
#[cfg(windows)]
pub(crate) fn take_map_behind(frames: f64) -> Option<String> {
    let [aside, own, all] = MAP_BEHIND_COUNTS
        .each_ref()
        .map(|a| a.swap(0, Ordering::Relaxed));
    map_behind().then(|| {
        format!(
            "set aside until their queue's work landed {:.1}, landed only their queue's flights {:.1}, \
             every flight {:.1} (TARPON_MAP_BEHIND=1)",
            aside as f64 / frames,
            own as f64 / frames,
            all as f64 / frames
        )
    })
}

/// [`WORKER_PARTS`] since the last call, cleared (the frame report).
#[cfg(windows)]
pub(crate) fn take_worker_parts() -> [u64; WORKER_PART_NAMES.len()] {
    WORKER_PARTS
        .each_ref()
        .map(|a| a.swap(0, Ordering::Relaxed))
}

/// Microseconds `tarpon-submit` spent running queued work since the last
/// [`take_worker_us`]: host work that, without `TARPON_ASYNC_SUBMIT=1`,
/// holds the title's threads.
#[cfg(windows)]
static WORKER_US: AtomicU64 = AtomicU64::new(0);

/// [`WORKER_US`] since the last call, cleared (the frame report).
#[cfg(windows)]
pub(crate) fn take_worker_us() -> u64 {
    WORKER_US.swap(0, Ordering::Relaxed)
}

#[cfg(windows)]
fn start_held_timer() {
    static TIMER: std::sync::Once = std::sync::Once::new();
    TIMER.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("tarpon held work".into())
            .spawn(|| {
                let tick = HeldTick::new();
                loop {
                    tick.wait();
                    pump_held_if_free(Why::Timer);
                }
            });
    });
}

/// The held-work timer's 2 ms tick. `std::thread::sleep` makes a waitable
/// timer for every call and closes it after (on Windows, a high-resolution
/// one): under Wine each of those is a wineserver round trip, about 500 a
/// second, beside the title's own server calls (a profile of the prison
/// cell on a 24 GB M5 Pro saw `NtCreateTimer` and `NtClose` from this loop
/// at ~11 ms a frame). One periodic timer made once and waited on does the
/// same with one wait a tick; `sleep` stays where it cannot be made.
#[cfg(windows)]
struct HeldTick(Option<windows_sys::Win32::Foundation::HANDLE>);

#[cfg(windows)]
impl HeldTick {
    const MS: u32 = 2;

    fn new() -> Self {
        use windows_sys::Win32::System::Threading::{
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW, SetWaitableTimer,
            TIMER_ALL_ACCESS,
        };
        let make = |flags| {
            // SAFETY: no name, default security; the handle is checked.
            let t = unsafe {
                CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), flags, TIMER_ALL_ACCESS)
            };
            (!t.is_null()).then_some(t)
        };
        let Some(timer) = make(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION).or_else(|| make(0)) else {
            return Self(None);
        };
        // First due in one tick (relative, in 100 ns units), then every tick.
        let due: i64 = -(i64::from(Self::MS) * 10_000);
        // SAFETY: a timer handle of ours; no completion routine.
        let set =
            unsafe { SetWaitableTimer(timer, &due, Self::MS as i32, None, std::ptr::null(), 0) };
        if set == 0 {
            // SAFETY: the handle made above, closed once.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(timer) };
            return Self(None);
        }
        Self(Some(timer))
    }

    fn wait(&self) {
        use windows_sys::Win32::System::Threading::{INFINITE, WaitForSingleObject};
        match self.0 {
            // SAFETY: the periodic timer made in `new`, never closed (the
            // thread runs for the process's life).
            Some(timer) => unsafe {
                WaitForSingleObject(timer, INFINITE);
            },
            None => std::thread::sleep(std::time::Duration::from_millis(u64::from(Self::MS))),
        }
    }
}

/// What the copy-ordered split saw since the last frame line: calls, parts
/// run, boundaries at a CPU title copy and at a footprint upload, lists with
/// a title copy / footprint upload / footprint readback.
#[cfg(windows)]
static COPY_ORDER: [std::sync::atomic::AtomicU64; 8] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// The line's text for the frames since the last one (counts cleared).
#[cfg(windows)]
fn copy_order_line() -> String {
    let t: Vec<u64> = COPY_ORDER
        .iter()
        .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed))
        .collect();
    format!(
        "copy-ordered parts (flight splits at title copies): {} pieces run, {} parts, boundaries at a CPU title copy {}, at a footprint upload {}; lists with a title copy {}, a footprint upload {}, a footprint readback {}",
        t[0], t[1], t[2], t[3], t[4], t[5], t[6]
    )
}

/// Runs an ordered queue piece in parts when a deferred CPU copy or
/// footprint upload needs an earlier segment to land before preparation.
#[cfg(windows)]
fn for_each_copy_ordered_part(
    segments: Vec<(std::sync::Arc<crate::host::HostList>, bool)>,
    mut run: impl FnMut(Vec<(std::sync::Arc<crate::host::HostList>, bool)>),
) {
    let mut boundaries = Vec::new();
    let mut checked = 0;
    let mut pending_readback = false;
    for (index, (list, _)) in segments.iter().enumerate() {
        let (title_copy, footprint_upload, readback) = list.copy_ordering();
        let title_boundary = title_copy
            && index > 0
            && segments[checked..index]
                .iter()
                .any(|(prior, _)| prior.needs_completion_before_title_copy());
        let footprint_boundary = footprint_upload && pending_readback;
        {
            use std::sync::atomic::Ordering::Relaxed;
            COPY_ORDER[2].fetch_add(u64::from(title_boundary), Relaxed);
            COPY_ORDER[3].fetch_add(u64::from(footprint_boundary), Relaxed);
            COPY_ORDER[4].fetch_add(u64::from(title_copy), Relaxed);
            COPY_ORDER[5].fetch_add(u64::from(footprint_upload), Relaxed);
            COPY_ORDER[6].fetch_add(u64::from(readback), Relaxed);
        }
        if title_boundary || footprint_boundary {
            boundaries.push(index);
            pending_readback = false;
        }
        if title_copy || footprint_boundary {
            checked = index;
        }
        pending_readback |= readback;
    }
    COPY_ORDER[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    COPY_ORDER[1].fetch_add(
        boundaries.len() as u64 + 1,
        std::sync::atomic::Ordering::Relaxed,
    );
    if boundaries.is_empty() {
        run(segments);
        return;
    }
    let mut remaining = segments.into_iter();
    let mut start = 0;
    for end in boundaries {
        run(remaining.by_ref().take(end - start).collect());
        start = end;
    }
    run(remaining.collect());
}

/// Pumps all currently ready segments/signals from `HELD` while holding
/// `SUBMIT_DRAIN` and releasing `HELD` around every host GPU call.
#[cfg(windows)]
fn pump_ready_under_drain(why: Why) -> bool {
    let Some(host) = crate::host::host() else {
        return false;
    };
    let fence = held_fence;
    let max_lists = join_lists();
    let mut moved_any = false;
    let mut pieces = 0u32;
    let mut segments_count = 0u32;
    let mut unknown_count = 0u32;
    let mut coalesced_bop_total = 0u32;
    let mut in_air_total = 0u32;
    let mut hazard_splits_total = 0u32;
    let mut waited_all = Vec::new();
    let started = std::time::Instant::now();
    let mut ran = std::time::Duration::ZERO;
    let lean = lean_pump();
    loop {
        // `TARPON_MAP_BEHIND=1`: page mappings set aside whose queue's
        // work has landed since run now.
        let at = std::time::Instant::now();
        if run_due_mappings(false) {
            moved_any = true;
            worker_part(WorkerPart::Mapping, at);
        }
        let picking = std::time::Instant::now();
        let next = {
            let mut held = held();
            if held.is_empty() {
                None
            } else {
                for (queue, waits) in held.force_older_than(VALVE) {
                    account().forced += 1;
                    tracing::warn!(
                        queue = kind(queue),
                        ?waits,
                        "held work runs without its waits after {VALVE:?} (safety valve)"
                    );
                }
                let will_write = |seg: &std::sync::Arc<crate::host::HostList>,
                                  wait: &crate::hold::ValueWait| {
                    seg.will_write(wait)
                };
                // `TARPON_EARLY_PUMP=1` (D3 step 0): a flight in the air
                // whose bottom-of-pipe write satisfies a held segment's wait
                // lets the piece take it, with the piece waiting on that
                // flight's fence value at its head, on the GPU.
                let in_air_will_write =
                    |wait: &crate::hold::ValueWait| -> Option<crate::hold::InAir> {
                        host.in_air_bop_writer(wait)
                    };
                // `TARPON_LEAN_PUMP=1`: each segment's flags once a take,
                // the piece's kept as it grows (`crate::hold::JoinFlags`).
                type List = std::sync::Arc<crate::host::HostList>;
                let memo = crate::hold::JoinFlags::new();
                let flags = |s: &List| s.batch_flags();
                let key = |s: &List| std::sync::Arc::as_ptr(s) as usize;
                let can_join = |piece: &[(List, bool)], next: &List| {
                    if piece.len() >= max_lists {
                        return false;
                    }
                    let (existing, next_flags) = if lean {
                        (memo.piece(piece, &key, &flags), memo.of(next, &key, &flags))
                    } else {
                        let existing = piece
                            .iter()
                            .fold(crate::hold::BatchFlags::default(), |acc, (s, _)| {
                                acc.merge(s.batch_flags())
                            });
                        (existing, next.batch_flags())
                    };
                    crate::hold::can_join_batch(existing, next_flags, piece.len(), max_lists)
                };
                let item = held.take_ready_with(
                    &read_value,
                    &fence,
                    &will_write,
                    Some(&in_air_will_write),
                    &can_join,
                    coalesce_pieces() && !crate::host::async_compute_enabled(),
                );
                // `TARPON_HEAPSYNC_COVER_CHAIN=1`: what waits for this
                // piece's (or the flights in the air's) writes is released now.
                if crate::prep_overlap::chain_on()
                    && let Some(Ready::Segments { segments, .. }) = &item
                {
                    note_released_at_take(&held, segments);
                }
                if item.is_none() && !held.is_empty() {
                    start_held_timer();
                }
                #[cfg(test)]
                if matches!(item, Some(Ready::Segments { .. })) {
                    PIECES_TAKEN.fetch_add(1, Ordering::Relaxed);
                }
                item
            }
        };
        worker_part(WorkerPart::Picking, picking);
        let Some(ready) = next else {
            break;
        };
        moved_any = true;
        match ready {
            Ready::Action { queue, run } => {
                // Counted apart on the submit worker: a page mapping, or
                // something else.
                let mapping = on_submit_worker() && is_mapping(&run);
                let (landing, running) = if mapping {
                    (WorkerPart::MappingLanding, WorkerPart::Mapping)
                } else {
                    (WorkerPart::ActionLanding, WorkerPart::Action)
                };
                // The queue's work before it is on the host GPU: land it
                // (as the next preparation would), so its copy-back reaches
                // memory as it was mapped, then act. A page mapping over
                // direct title memory alone lands nothing (`mapping_refusal`).
                // `TARPON_MAP_BEHIND=1`: each action lands what it needs
                // itself (a page mapping the flights holding its queue's
                // work, a queued present all), and a page mapping whose
                // queue's work is still in the air is set aside until it
                // lands, its queue held, while the pump takes other work.
                let at = std::time::Instant::now();
                let refusal = mapping_refusal(&run);
                if let Some(why) = refusal
                    && mapping
                {
                    MAPPING_REFUSALS[why as usize].fetch_add(1, Ordering::Relaxed);
                    if matches!(why, Refusal::ShownTwice) {
                        SHOWN_TWICE[host.flights_shared_footprint() as usize]
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                let run = if !map_behind() {
                    if refusal.is_some() {
                        let census = (mapping && crate::landfirst::on())
                            .then(|| mapping_census_key(refusal, usize::from(host.flights_shared_footprint())));
                        let landing = std::time::Instant::now();
                        host.finish_flight_now();
                        if let Some(key) = census {
                            crate::landfirst::record(key, landing.elapsed().as_micros() as u64);
                        }
                    }
                    run
                } else if refusal.is_some() {
                    match defer_mapping(queue, run) {
                        Some(run) => run,
                        None => continue,
                    }
                } else {
                    run
                };
                worker_part(landing, at);
                let at = std::time::Instant::now();
                run();
                held().finish_running(&[queue]);
                worker_part(running, at);
            }
            Ready::Signal { fence, value } => {
                let at = std::time::Instant::now();
                if !crate::host::flight1_enabled()
                    || !host.attach_signal(fence as This, value, true)
                {
                    crate::fence::set_by(fence as This, value, crate::title_waits::Who::Worker);
                    crate::fence::let_go(fence as This);
                }
                worker_part(WorkerPart::Signals, at);
            }
            Ready::Segments {
                queues,
                segments,
                signals,
                waited,
                unknown,
                coalesced_bop_waits,
                coalesced_bop_waits_in_air,
                in_air_waits,
                hazard_splits,
            } => {
                // `TARPON_PREENCODE_ASK_EARLY=1`: the released segments' RT pieces are asked for now, in launch order,
                // before the preparation (its list steps and the launch job) begins.
                if crate::external::rt_preencode_ask_early_on() {
                    let lists: Vec<_> = segments.iter().map(|(l, _)| l.clone()).collect();
                    crate::external::note_released_pieces(&lists);
                    crate::external::rt_preencode_ask_early(&lists);
                }
                pieces += 1;
                segments_count += segments.len() as u32;
                unknown_count += unknown;
                coalesced_bop_total += coalesced_bop_waits;
                in_air_total += coalesced_bop_waits_in_air;
                hazard_splits_total += hazard_splits;
                waited_all.extend(waited);
                let at = std::time::Instant::now();
                let use_async = crate::host::async_compute_enabled()
                    && !queues.is_empty()
                    && queues.iter().all(|&q| queue(q as This).kind == 2);
                // `TARPON_EARLY_PUMP=1`: the piece's flights wait on the
                // flights in the air at their head, on the GPU. A piece split
                // into parts by copy ordering runs its parts in order, so the
                // wait belongs to the part that goes first.
                let mut waits = in_air_waits;
                for_each_copy_ordered_part(segments, |part| {
                    let (run_segments, barriers) = part.into_iter().unzip();
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::PumpExecutes, 1);
                    let waits = std::mem::take(&mut waits);
                    if crate::host::flight1_enabled() {
                        // `TARPON_SLICE=1`: with no flight in the air, the
                        // part runs as growing slices; the waits at the
                        // head of the first.
                        if crate::slice::enabled() && !host.has_in_flight() {
                            let mut waits = Some(waits);
                            crate::slice::run_sliced(run_segments, barriers, |s, b| {
                                let w = waits.take().unwrap_or_default();
                                host.execute_flight1_on(s, b, use_async, &w);
                            });
                        } else {
                            host.execute_flight1_on(run_segments, barriers, use_async, &waits);
                        }
                    } else {
                        host.execute_sync_segments(run_segments, barriers);
                    }
                });
                // The host submission now holding these queues' latest work:
                // a page mapping behind it lands through it
                // (`TARPON_MAP_BEHIND=1`). Noted before the queues run on.
                note_last_flight(&queues, crate::host::submissions_begun());
                for (fence, value) in signals {
                    if !crate::host::flight1_enabled()
                        || !host.attach_signal(fence as This, value, true)
                    {
                        crate::fence::set_by(fence as This, value, crate::title_waits::Who::Worker);
                        crate::fence::let_go(fence as This);
                    }
                }
                ran += at.elapsed();
                held().finish_running(&queues);
                worker_part(WorkerPart::Submissions, at);
            }
        }
        // What was taken is handed to the host GPU: frames queued with a
        // present before it may be prepared now (`TARPON_ASYNC_PRESENT`).
        let at = std::time::Instant::now();
        note_prepared();
        worker_part(WorkerPart::Prepared, at);
    }
    if segments_count > 0 || unknown_count > 0 {
        let mut a = account();
        a.pump += started.elapsed().saturating_sub(ran);
        a.pieces += pieces;
        a.segments += segments_count;
        a.unknown += unknown_count;
        a.coalesced_bop_waits += coalesced_bop_total;
        a.coalesced_bop_waits_in_air += in_air_total;
        a.hazard_splits += hazard_splits_total;
        for (queue, waited) in waited_all {
            a.released.push((kind(queue), waited, why));
        }
    }
    moved_any
}

/// Runs what may run now on the calling thread (`TARPON_FLIGHT1=1` without
/// the submit worker), its wait for [`SUBMIT_DRAIN`] and its run counted in
/// [`BLOCKED_US`] as `why`'s.
#[cfg(windows)]
fn pump_unlocked(why: Why) {
    let waits = crate::hang::waits(&HANG_DRAIN);
    let mut _hold = SiteHold::take(why as usize);
    let _wait = crate::stall::doing(crate::stall::Doing::DrainLock, why as u64);
    let _drain = lock_timed(&SUBMIT_DRAIN, &BLOCKED_US[why as usize][0]);
    _hold.acquired();
    crate::stall::took(TAKER_DRAIN);
    drop(_wait);
    waits.acquired();
    let _on = OnSubmit::enter();
    let entered = std::time::Instant::now();
    if crate::timeline::critpath_on() {
        DRAIN_LOCKED.with(|c| c.set(Some(entered)));
    }
    pump_ready_under_drain(why);
    add_run(why, entered);
}

/// Drains all runnable queued work on `tarpon-submit` and waits for any
/// active Flight-1 submission to finish completely (repeating if landing a
/// flight unblocks additional held work).
#[cfg(windows)]
pub(crate) fn drain_submit(why: Why) {
    let Some(host) = crate::host::host() else {
        return;
    };
    if ON_SUBMIT_THREAD.with(std::cell::Cell::get) {
        host.finish_flight_now();
        return;
    }
    // The calling thread waits here for the submit worker's turn and the
    // flight in the air, then runs what is left: counted as `why`'s.
    let waits = crate::hang::waits(&HANG_DRAIN);
    // The trace and the stall note see this take of the pump lock.
    let mut _hold = SiteHold::take(why as usize);
    let _wait = crate::stall::doing(crate::stall::Doing::DrainLock, why as u64);
    let _drain = lock_timed(&SUBMIT_DRAIN, &BLOCKED_US[why as usize][0]);
    _hold.acquired();
    crate::stall::took(TAKER_DRAIN);
    drop(_wait);
    waits.acquired();
    let _on = OnSubmit::enter();
    let entered = std::time::Instant::now();
    // `TARPON_DRAIN_PREP_BEHIND`: read once per drain (a `TARPON_AB` phase changes between frames).
    let prep = crate::drain_prep::prep_behind() && matches!(why, Why::Present);
    let watch = crate::drain_prep::Watch::begin(prep);
    crate::drain_prep::note_drain(prep);
    let stats = crate::drain_prep::stats_on();
    let mut woken = false;
    loop {
        let moved = pump_ready_under_drain(why);
        if woken {
            crate::drain_prep::note_woken(moved);
            woken = false;
        }
        let landed;
        if let Some(wake) = watch.as_ref().and_then(|w| w.event).filter(|_| prep && host.has_in_flight()) {
            // Waits for the GPU's end of the oldest flight or for a submission to arrive: an arrival is
            // prepared and launched behind the flights still in the air before any of them is landed.
            let began = std::time::Instant::now();
            let flights = if stats { host.flights_in_air() } else { 0 };
            let held_at_start = stats && !held().is_empty();
            if let Some(w) = &watch {
                w.rearm();
            }
            match host.wait_front_gpu_or(wake) {
                crate::drain_prep::FrontWait::Woken => {
                    crate::drain_prep::WOKEN_EVER.fetch_add(1, Ordering::Relaxed);
                    woken = true;
                    continue;
                }
                crate::drain_prep::FrontWait::Done(v) => {
                    landed = host.land_through(v);
                    let age = watch.as_ref().and_then(|w| w.first_arrival_age_ns());
                    crate::drain_prep::note_landed_one(began.elapsed().as_micros() as u64, flights, held_at_start, age);
                }
                crate::drain_prep::FrontWait::Landed => landed = false,
                crate::drain_prep::FrontWait::None => landed = host.finish_flight_now(),
            }
        } else if stats && host.has_in_flight() {
            let began = std::time::Instant::now();
            let flights = host.flights_in_air();
            let held_at_start = !held().is_empty();
            if let Some(w) = &watch {
                w.rearm();
            }
            landed = host.finish_flight_now();
            let age = watch.as_ref().and_then(|w| w.first_arrival_age_ns());
            crate::drain_prep::note_wait(flights, held_at_start, began.elapsed().as_micros() as u64, age);
        } else {
            landed = host.finish_flight_now();
        }
        // Nothing in the air: page mappings set aside for a flight run now
        // (`TARPON_MAP_BEHIND=1`), and what their queues held may follow.
        if !moved && !landed && !host.has_in_flight() && !run_due_mappings(true) {
            break;
        }
    }
    drop(watch);
    add_run(why, entered);
}

#[cfg(windows)]
thread_local! {
    /// `TARPON_CRITPATH=1`: when this thread's last drain took the pump
    /// lock (the PresentX record takes it).
    static DRAIN_LOCKED: std::cell::Cell<Option<std::time::Instant>> =
        const { std::cell::Cell::new(None) };
}

/// `TARPON_CRITPATH=1`: one PresentX's record, made when it returns.
#[cfg(windows)]
struct PresentRecord {
    enter: Option<std::time::Instant>,
    drained: Option<std::time::Instant>,
}

#[cfg(windows)]
impl PresentRecord {
    fn enter() -> Self {
        let on = crate::timeline::critpath_on() || crate::gap_trace::on();
        if on {
            DRAIN_LOCKED.with(|c| c.set(None));
        }
        Self {
            enter: on.then(std::time::Instant::now),
            drained: None,
        }
    }

    fn drained(&mut self) {
        if self.enter.is_some() {
            self.drained = Some(std::time::Instant::now());
        }
    }
}

#[cfg(windows)]
impl Drop for PresentRecord {
    fn drop(&mut self) {
        if let Some(enter) = self.enter {
            let locked = DRAIN_LOCKED.with(std::cell::Cell::take);
            if crate::gap_trace::on() {
                use crate::gap_trace::{Label::S, span};
                let now = std::time::Instant::now();
                let (lock, drain) = (locked.unwrap_or(enter), self.drained.unwrap_or(enter));
                span(S("title Present: waiting for the pump lock"), enter, lock);
                span(S("title Present: draining (landing flights)"), lock, drain);
                span(S("title Present: after the drain"), drain, now);
            }
            if crate::timeline::critpath_on() {
                crate::timeline::present(enter, locked, self.drained);
            }
        }
    }
}

/// Called by synchronous `Host::execute` callers (`present`, `resource.rs`,
/// `composite`, `capture`) before touching the GPU so they execute strictly
/// after any queued async-submit work or in-flight Flight-1 submission.
#[cfg(windows)]
#[track_caller]
pub(crate) fn before_sync() {
    if (crate::host::async_submit_enabled() || crate::host::flight1_enabled())
        && !ON_SUBMIT_THREAD.with(std::cell::Cell::get)
    {
        let caller = std::panic::Location::caller();
        let started = std::time::Instant::now();
        drain_submit(Why::Sync);
        note_sync(caller, started.elapsed());
    }
}

/// What drained the queued work (`TARPON_ASYNC_SUBMIT=1` or
/// `TARPON_FLIGHT1=1`), for the frame report ([`log_drains`]).
#[cfg(windows)]
#[derive(Clone, Copy)]
enum Drain {
    /// PresentX waited for all queued work.
    Present,
    /// A page mapping batch was done at once: its queue held nothing, the
    /// submission pump was idle, and no flight was in the air or landing.
    MappingAtOnce,
    /// A page mapping batch was queued behind its queue's work.
    MappingQueued,
}

#[cfg(windows)]
static DRAINS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[cfg(windows)]
fn note_drain(d: Drain) {
    DRAINS[d as usize].fetch_add(1, Ordering::Relaxed);
}

/// Our synchronous host work that drained queued work since the last
/// report: where it was called from, how often, and microseconds waited.
#[cfg(windows)]
static SYNCS: std::sync::Mutex<Vec<(&'static std::panic::Location<'static>, u64, u64)>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
fn note_sync(at: &'static std::panic::Location<'static>, waited: std::time::Duration) {
    let mut syncs = SYNCS.lock().unwrap_or_else(|e| e.into_inner());
    let us = waited.as_micros() as u64;
    match syncs.iter_mut().find(|(l, ..)| *l == at) {
        Some((_, n, t)) => (*n, *t) = (*n + 1, *t + us),
        None => syncs.push((at, 1, us)),
    }
}

/// The frame report's line of what drained the queued work, per frame over
/// `frames`: nothing unless something did; before it, that of the presents
/// queued instead ([`log_queued_presents`]).
#[cfg(windows)]
pub(crate) fn log_drains(frames: f64) {
    log_queued_presents(frames);
    log_show_times(frames);
    if let Some(l) = crate::drain_prep::line(frames) {
        tracing::info!("{l}");
    }
    let [present, at_once, queued] = DRAINS.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let mut syncs = std::mem::take(&mut *SYNCS.lock().unwrap_or_else(|e| e.into_inner()));
    if present + at_once + queued == 0 && syncs.is_empty() {
        return;
    }
    syncs.sort_by_key(|&(_, _, us)| std::cmp::Reverse(us));
    let per = |n: u64| n as f64 / frames;
    let sites: Vec<String> = syncs
        .iter()
        .take(6)
        .map(|(l, n, us)| {
            format!(
                "{}:{} {:.1}x {:.1} ms",
                l.file(),
                l.line(),
                per(*n),
                *us as f64 / 1e3 / frames
            )
        })
        .collect();
    tracing::info!(
        "queued host work drained per frame: by presents {:.1}; page mappings done at once {:.1}, queued \
         behind their queue {:.1}; by our own host work {:.1} ({})",
        per(present),
        per(at_once),
        per(queued),
        per(syncs.iter().map(|s| s.1).sum()),
        if sites.is_empty() {
            "none".into()
        } else {
            sites.join(", ")
        }
    );
}

/// Called by `tarpon-flight` (and `Quiet::drop`) strictly AFTER releasing
/// `Host::submitted`, in case a landed flight's BoP writes or fence signals
/// unblocked work held in `HELD`.
#[cfg(windows)]
pub(crate) fn on_flight_landed() {
    if crate::host::async_submit_enabled() {
        ensure_submit_worker();
        wake_submit();
    } else if crate::host::flight1_enabled()
        && let Ok(_drain) = SUBMIT_DRAIN.try_lock()
    {
        let mut _hold = SiteHold::take(Why::Flight as usize);
        _hold.acquired();
        let _on = OnSubmit::enter();
        pump_ready_under_drain(Why::Flight);
    }
}

#[cfg(windows)]
fn held() -> std::sync::MutexGuard<'static, Holding> {
    let _waits = crate::hang::waits(&HANG_HELD);
    // The stall note: this thread waits for the held work's lock
    // (`TARPON_STALL_S`).
    let _note = crate::stall::doing(crate::stall::Doing::HeldLock, 0);
    let guard = HELD.lock().unwrap_or_else(|e| e.into_inner());
    crate::stall::took(TAKER_HELD);
    guard
}

/// Whether another thread holds `SUBMIT_DRAIN` right now, looked at
/// without waiting (`crate::stall::say`'s line).
#[cfg(windows)]
pub(crate) fn drain_lock_held() -> bool {
    SUBMIT_DRAIN.try_lock().is_err()
}

/// Whether another thread holds `HELD` right now (`crate::stall::say`).
#[cfg(windows)]
pub(crate) fn held_lock_held() -> bool {
    HELD.try_lock().is_err()
}

/// Microseconds the threads that ran held work spent on it, by what ran it
/// ([`Why`], in its order): `[0]` waiting for the queues' lock, `[1]` in
/// the pump, the host submissions included. The thread that called is held
/// for both: a title thread for all but [`Why::Timer`], which is ours. The
/// frame report divides them by its frames ([`take_blocked`]).
///
/// With `TARPON_ASYNC_SUBMIT=1` a title's call only queues its work, and
/// `[1]` is that; the threads that wait for the submit worker to drain
/// (PresentX, our synchronous host work) count the lock they wait for in
/// `[0]` and what they then wait for and run in `[1]`. The worker's own
/// time is [`WORKER_US`].
#[cfg(windows)]
static BLOCKED_US: [[AtomicU64; 2]; WHY_NAMES.len()] =
    [const { [const { AtomicU64::new(0) }; 2] }; WHY_NAMES.len()];

/// Adds the microseconds since `entered` to `why`'s time in the pump
/// ([`BLOCKED_US`]`[why][1]`).
#[cfg(windows)]
fn add_run(why: Why, entered: std::time::Instant) {
    BLOCKED_US[why as usize][1].fetch_add(entered.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// [`held`] for a caller that runs held work for `why`, its wait for the
/// lock counted in [`BLOCKED_US`].
#[cfg(windows)]
fn held_for(why: Why) -> std::sync::MutexGuard<'static, Holding> {
    let _waits = crate::hang::waits(&HANG_HELD);
    // The stall note: this thread waits for the held work's lock
    // (`TARPON_STALL_S`).
    let _note = crate::stall::doing(crate::stall::Doing::HeldLock, 0);
    let guard = lock_timed(&HELD, &BLOCKED_US[why as usize][0]);
    crate::stall::took(TAKER_HELD);
    guard
}

/// Locks `lock`, adding the microseconds it waited to `waited`.
#[cfg(any(windows, test))]
fn lock_timed<'a, T>(
    lock: &'a std::sync::Mutex<T>,
    waited: &AtomicU64,
) -> std::sync::MutexGuard<'a, T> {
    let asked = std::time::Instant::now();
    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    waited.fetch_add(asked.elapsed().as_micros() as u64, Ordering::Relaxed);
    guard
}

/// [`Why`]'s variants in their order, as the frame report names them: the
/// title's submissions, its queues' Signals and Waits, its CPU fence calls,
/// its presents, our synchronous host work behind queued work, and our
/// timer thread.
#[cfg(windows)]
pub(crate) const WHY_NAMES: [&str; 7] = [
    "title submissions",
    "queue signals",
    "queue waits",
    "fence calls",
    "presents",
    "our syncs",
    "our timer",
];
#[cfg(windows)]
const _: () = assert!(Why::Timer as usize + 1 == WHY_NAMES.len());

/// The title's time from a present returning to its next submission
/// (`ExecuteCommandLists`), the floor of what its CPU work costs a frame:
/// microseconds, and of them the time its threads were held in our queue
/// work meanwhile ([`BLOCKED_US`], all title threads), since the last frame
/// report; then frames measured. The rest is the title's own work, its
/// calls into our command lists and other functions included.
#[cfg(windows)]
static TITLE_GAP: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// When the last present returned (microseconds since [`epoch_us`]; 0 once
/// a submission closed the gap), and the queue work held then.
#[cfg(windows)]
static PRESENT_RETURNED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(windows)]
fn epoch_us() -> u64 {
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    EPOCH
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros() as u64
        + 1
}

/// The title threads' time held in our queue work, all of it ([`BLOCKED_US`]
/// but our timer's).
#[cfg(windows)]
fn held_total() -> u64 {
    BLOCKED_US[..Why::Timer as usize]
        .iter()
        .flat_map(|w| w.iter())
        .map(|a| a.load(Ordering::Relaxed))
        .sum()
}

/// Counts the PresentX call's time ([`ShowPart::Present`]) when dropped, and
/// marks the thread as the title's for [`note_show_part`] meanwhile.
#[cfg(windows)]
struct PresentTimed(std::time::Instant);

#[cfg(windows)]
impl PresentTimed {
    fn enter() -> Self {
        IN_PRESENT.with(|c| c.set(true));
        Self(std::time::Instant::now())
    }
}

#[cfg(windows)]
impl Drop for PresentTimed {
    fn drop(&mut self) {
        note_show_part(ShowPart::Present, self.0);
        IN_PRESENT.with(|c| c.set(false));
    }
}

/// Notes a present returning to the title when dropped.
#[cfg(windows)]
struct PresentReturning;

#[cfg(windows)]
impl Drop for PresentReturning {
    fn drop(&mut self) {
        PRESENT_RETURNED[1].store(held_total(), Ordering::Relaxed);
        PRESENT_RETURNED[0].store(epoch_us(), Ordering::Release);
    }
}

/// The title submits: the first submission since a present closes its gap.
#[cfg(windows)]
fn title_submits() {
    let returned = PRESENT_RETURNED[0].swap(0, Ordering::AcqRel);
    if returned == 0 {
        return;
    }
    let gap = epoch_us().saturating_sub(returned);
    // `take_blocked` may have cleared the counters meanwhile: then nothing
    // is subtracted.
    let held = held_total()
        .saturating_sub(PRESENT_RETURNED[1].load(Ordering::Relaxed))
        .min(gap);
    TITLE_GAP[0].fetch_add(gap, Ordering::Relaxed);
    TITLE_GAP[1].fetch_add(held, Ordering::Relaxed);
    TITLE_GAP[2].fetch_add(1, Ordering::Relaxed);
}

/// The frame report's line for [`TITLE_GAP`], per frame measured.
#[cfg(windows)]
pub(crate) fn log_title_gap() {
    let [us, held, frames] = TITLE_GAP.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    if frames == 0 {
        return;
    }
    let ms = |us: u64| us as f64 / 1e3 / frames as f64;
    tracing::info!(
        "title CPU from a present returning to its next submission, ms per frame: {:.1}, of it held in our \
         queue work {:.1}, so the title's own (its calls into our command lists included) {:.1}",
        ms(us),
        ms(held),
        ms(us - held),
    );
}

/// [`BLOCKED_US`] since the last call, cleared: for each [`Why`], the
/// microseconds waiting for the queues' lock and in the pump.
#[cfg(windows)]
pub(crate) fn take_blocked() -> [[u64; 2]; WHY_NAMES.len()] {
    BLOCKED_US
        .each_ref()
        .map(|w| w.each_ref().map(|a| a.swap(0, Ordering::Relaxed)))
}

/// [`crate::stall::TAKER`]'s indices: the two pump locks.
#[cfg(windows)]
const TAKER_DRAIN: usize = 0;
#[cfg(windows)]
const TAKER_HELD: usize = 1;

/// `TARPON_TRACE_TITLE_LOCK=1` (off by default): how long the queues'
/// pump lock (`SUBMIT_DRAIN`) was waited for and held, by the call site
/// that took it — after BareMetalVI's `BAREMETAL_TRACE_TITLE_LOCK` (the
/// lock hold+wait per call site, the ones that held it longest). The
/// frame report's [`log_title_lock`] line names the sites, milliseconds
/// waited + held per frame and the takes' count; the waits are counted as
/// before with it off ([`BLOCKED_US`], [`WORKER_PARTS`]).
#[cfg(windows)]
pub(crate) fn trace_title_lock() -> bool {
    #[cfg(test)]
    match TEST_TRACE.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_TRACE_TITLE_LOCK"))
}

/// Tests: [`trace_title_lock`] (0 as the environment says, 1 off, 2 on).
#[cfg(all(windows, test))]
pub(crate) static TEST_TRACE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The takes' sites, in [`SITE_NAMES`]' order: each [`Why`] (its index,
/// the drain pumps it through), a landed flight (`Why::Flight`, which
/// never indexes [`BLOCKED_US`]), and the submit worker.
#[cfg(windows)]
const SITE_NAMES: [&str; 9] = [
    "title submissions",
    "queue signals",
    "queue waits",
    "fence calls",
    "presents",
    "our syncs",
    "our timer",
    "a landed flight",
    "the submit worker",
];

/// [`SITE_NAMES`]' index of the submit worker's own takes.
#[cfg(windows)]
const SITE_WORKER: usize = 8;

/// Per site ([`SITE_NAMES`]): microseconds waiting for the lock, holding
/// it, and takes ([`SiteHold`], [`log_title_lock`]).
#[cfg(windows)]
static SITE_US: [[AtomicU64; 3]; SITE_NAMES.len()] =
    [const { [const { AtomicU64::new(0) }; 3] }; SITE_NAMES.len()];

/// Notes one take of `SUBMIT_DRAIN` at site `site`: the microseconds
/// until the lock is taken ([`SiteHold::acquired`]) are its wait, the
/// rest its hold.
#[cfg(windows)]
pub(crate) struct SiteHold(Option<(usize, std::time::Instant, Option<std::time::Instant>)>);

#[cfg(windows)]
impl SiteHold {
    /// Notes the ask for the lock at `site`.
    pub(crate) fn take(site: usize) -> Self {
        if !trace_title_lock() {
            return Self(None);
        }
        Self(Some((site, std::time::Instant::now(), None)))
    }

    /// The lock is taken: everything since [`take`](SiteHold::take) was
    /// its wait, the rest its hold.
    fn acquired(&mut self) {
        if let Some((_, _, split)) = &mut self.0 {
            *split = Some(std::time::Instant::now());
        }
    }
}

#[cfg(windows)]
impl Drop for SiteHold {
    fn drop(&mut self) {
        let Some((site, asked, split)) = self.0.take() else {
            return;
        };
        let now = std::time::Instant::now();
        let split = split.unwrap_or(now);
        let cell = &SITE_US[site];
        cell[0].fetch_add(
            split.saturating_duration_since(asked).as_micros() as u64,
            Ordering::Relaxed,
        );
        cell[1].fetch_add(
            now.saturating_duration_since(split).as_micros() as u64,
            Ordering::Relaxed,
        );
        cell[2].fetch_add(1, Ordering::Relaxed);
    }
}

/// The frame report's line for [`SITE_US`], per frame over `frames`:
/// nothing with the trace off and nothing took the lock.
#[cfg(windows)]
pub(crate) fn log_title_lock(frames: f64) {
    if !trace_title_lock() {
        return;
    }
    let sites: Vec<String> = SITE_NAMES
        .iter()
        .zip(SITE_US.each_ref())
        .filter_map(|(name, cell)| {
            let [wait, hold, n] = cell.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
            (n > 0).then(|| {
                format!(
                    "{name} {:.1}+{:.1} ms ({n:.0})",
                    wait as f64 / 1e3 / frames,
                    hold as f64 / 1e3 / frames
                )
            })
        })
        .collect();
    if sites.is_empty() {
        return;
    }
    tracing::info!(
        "the queues' pump lock per frame, ms waited + held (takes), by call site: {}",
        sites.join(", ")
    );
}

/// Runs held work that may run now (`why` for the frame line).
pub(crate) fn pump_held(why: Why) {
    #[cfg(windows)]
    {
        if crate::host::async_submit_enabled() {
            ensure_submit_worker();
            wake_submit();
        } else if crate::host::flight1_enabled() {
            pump_unlocked(why);
        } else {
            pump(&mut held_for(why), why);
        }
    }
    #[cfg(not(windows))]
    let _ = why;
}

/// The same unless another thread is at it (calls that poll: a fence's
/// value, our timer).
pub(crate) fn pump_held_if_free(why: Why) {
    #[cfg(windows)]
    {
        if crate::host::async_submit_enabled() {
            if !held().is_empty() {
                ensure_submit_worker();
                wake_submit();
            }
        } else if crate::host::flight1_enabled() {
            if let Ok(_drain) = SUBMIT_DRAIN.try_lock() {
                // The trace sees this take of the pump lock (a try: no
                // wait, the hold is what the line reads).
                let mut _hold = SiteHold::take(why as usize);
                _hold.acquired();
                let _on = OnSubmit::enter();
                let entered = std::time::Instant::now();
                pump_ready_under_drain(why);
                add_run(why, entered);
            }
        } else if let Ok(mut held) = HELD.try_lock() {
            pump(&mut held, why);
        }
    }
    #[cfg(not(windows))]
    let _ = why;
}

/// How long a queue's head may wait before it runs anyway.
// shortcut: a safety valve against a wait nothing satisfies (a write we do
// not make), which would hold the title's fences until its 30 s watchdog
// ends the run; counted and logged, remove once runs show it never fires.
#[cfg(all(windows, not(test)))]
const VALVE: std::time::Duration = std::time::Duration::from_secs(10);
/// Tests share one process and its held work, and a suite under load stalls
/// a test's thread (or the held-work timer, on a lock a slow submission of
/// another test holds) past ten seconds: a held segment then ran without the
/// wait that orders it after another queue's write. No test depends on the
/// valve (the `hold` tests give `force_older_than` a limit of their own).
#[cfg(all(windows, test))]
const VALVE: std::time::Duration = std::time::Duration::from_secs(3600);

/// Whether ready segments across queues and chained bottom-of-pipe waits are
/// coalesced into one host submission (`TARPON_COALESCE_PIECES`, on by default
/// unless `"0"`).
#[cfg(windows)]
fn coalesce_pieces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("TARPON_COALESCE_PIECES").is_none_or(|v| v != "0");
        if !on {
            tracing::info!("queue piece coalescing disabled (TARPON_COALESCE_PIECES=0)");
        }
        on
    })
}

/// Maximum number of host command lists joined into one coalesced submission
/// (`TARPON_JOIN_LISTS`, default 64).
#[cfg(windows)]
fn join_lists() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("TARPON_JOIN_LISTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(64)
    })
}

/// Runs what held work may run now (`why`), its time counted in
/// [`BLOCKED_US`].
#[cfg(windows)]
fn pump(held: &mut Holding, why: Why) {
    let entered = std::time::Instant::now();
    pump_work(held, why);
    add_run(why, entered);
}

/// [`pump`], and then the per-submission dumps of a listed frame that the work
/// it ran recorded, once its lock is free: a dump submits lists of its own, so
/// it cannot run while the work it follows is held (#585).
#[cfg(windows)]
fn pump_then_dump(mut held: std::sync::MutexGuard<'static, Holding>, why: Why) {
    pump(&mut held, why);
    drop(held);
    #[cfg(feature = "diagnostics")]
    crate::capture::dump_pending();
}

#[cfg(windows)]
fn pump_work(held: &mut Holding, why: Why) {
    if held.is_empty() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let read = read_value;
    for (queue, waits) in held.force_older_than(VALVE) {
        account().forced += 1;
        tracing::warn!(
            queue = kind(queue),
            ?waits,
            "held work runs without its waits after {VALVE:?} (safety valve)"
        );
    }
    let fence = held_fence;
    let max_lists = join_lists();
    let will_write = |seg: &std::sync::Arc<crate::host::HostList>,
                      wait: &crate::hold::ValueWait| { seg.will_write(wait) };
    // `TARPON_EARLY_PUMP=1` (D3 step 0): as in `pump_ready_under_drain`,
    // a flight in the air whose bottom-of-pipe write satisfies a wait lets
    // its segment go. This pump runs pieces synchronously: the first part
    // lands every flight in the air before its lists run (`execute_sync`),
    // so the waits the pump asks for are already satisfied when the piece
    // runs, and are not forwarded to the GPU.
    let in_air_will_write = |wait: &crate::hold::ValueWait| -> Option<crate::hold::InAir> {
        host.in_air_bop_writer(wait)
    };
    let can_join = |piece: &[(std::sync::Arc<crate::host::HostList>, bool)],
                    next: &std::sync::Arc<crate::host::HostList>| {
        if piece.len() >= max_lists {
            return false;
        }
        let existing = piece
            .iter()
            .fold(crate::hold::BatchFlags::default(), |acc, (s, _)| {
                acc.merge(s.batch_flags())
            });
        crate::hold::can_join_batch(existing, next.batch_flags(), piece.len(), max_lists)
    };
    let started = std::time::Instant::now();
    let mut ran = std::time::Duration::ZERO;
    let mut run = |segments, _in_air_waits: Vec<crate::hold::InAir>| {
        let at = std::time::Instant::now();
        for_each_copy_ordered_part(segments, |part| {
            let (lists, barriers): (Vec<_>, Vec<_>) = part
                .iter()
                .map(|(list, barrier)| (&**list, *barrier))
                .unzip();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::PumpExecutes, 1);
            host.execute_with_barriers(&lists, &barriers);
            part.into_iter()
                .for_each(|(list, _)| crate::list::recycle(list));
        });
        ran += at.elapsed();
    };
    let mut signal = |f: usize, value: u64| {
        crate::fence::set_by(f as This, value, crate::title_waits::Who::Pump);
        crate::fence::let_go(f as This);
    };
    let pumped = held.pump(&mut crate::hold::World {
        read: &read,
        fence: &fence,
        will_write: &will_write,
        in_air_will_write: Some(&in_air_will_write),
        can_join: &can_join,
        coalesce: coalesce_pieces(),
        run: &mut run,
        signal: &mut signal,
    });
    if pumped.segments > 0 || pumped.unknown > 0 {
        let mut a = account();
        a.pump += started.elapsed().saturating_sub(ran);
        a.pieces += pumped.pieces;
        a.segments += pumped.segments;
        a.unknown += pumped.unknown;
        a.coalesced_bop_waits += pumped.coalesced_bop_waits;
        a.coalesced_bop_waits_in_air += pumped.coalesced_bop_waits_in_air;
        a.hazard_splits += pumped.hazard_splits;
        for (queue, waited) in pumped.waited {
            a.released.push((kind(queue), waited, why));
        }
    }
    // Once work stays held, a timer tests it every 2 ms: memory the title
    // writes from the CPU, or the valve, may let it go with no call of ours.
    if held.is_empty() {
        return;
    }
    start_held_timer();
}

/// The value a wait tests (4 or 8 bytes), if the memory can be read.
#[cfg(windows)]
fn read_value(address: u64, bytes: u8) -> Option<u64> {
    let mut value = [0u8; 8];
    crate::host::read_into(
        address as *const u8,
        &mut value[..usize::from(bytes.min(8))],
    )
    .then(|| u64::from_le_bytes(value))
}

/// A queue's type, for logs (0 graphics, 2 compute, 3 copy). Titles do not
/// release queues that hold work.
#[cfg(windows)]
fn kind(queue: usize) -> u32 {
    self::queue(queue as This).kind
}

/// What queues did with held work since the last presented frame.
#[cfg(windows)]
#[derive(Default)]
struct Account {
    submissions: u32,
    pieces: u32,
    segments: u32,
    /// Segments that waited: queue type, how long, what ran them.
    released: Vec<(u32, std::time::Duration, Why)>,
    unknown: u32,
    forced: u32,
    mappings: u32,
    coalesced_bop_waits: u32,
    /// Waits satisfied by a bottom-of-pipe write of a flight in the air
    /// (`TARPON_EARLY_PUMP=1`, D3 step 0): the segment was taken before
    /// that flight landed, its piece waiting on the flight's fence at its
    /// head.
    coalesced_bop_waits_in_air: u32,
    hazard_splits: u32,
    /// Time in the pump outside host submissions.
    pump: std::time::Duration,
    /// The title's queue Waits for a fence value not reached yet, which
    /// hold their queue's later work ([`wait`]), and of them those a signal
    /// already queued behind a flight in the air meets (what
    /// `TARPON_LATE_FENCE=1` lets go at once, [`held_fence`]).
    queue_waits: u32,
    queue_waits_queued: u32,
}

/// A fence's value as the fence Waits of held work see it: the title's,
/// or with `TARPON_LATE_FENCE=1` the value a signal queued behind the
/// flights in the air sets it to when they land, if higher
/// ([`crate::host::late_fence_enabled`]). The work behind such a wait goes
/// to the host queue behind those flights.
#[cfg(windows)]
fn held_fence(fence: usize) -> u64 {
    let now = crate::fence::value(fence as This);
    if !crate::host::late_fence_enabled() {
        return now;
    }
    crate::host::host()
        .and_then(|h| h.queued_signal(fence))
        .map_or(now, |queued| now.max(queued))
}

/// Counts a queue Wait for `value` of `fence` that holds its queue's later
/// work, for the frame line ([`Account::queue_waits`]).
#[cfg(windows)]
fn note_queue_wait(fence: usize, value: u64) {
    let queued = crate::host::host()
        .and_then(|h| h.queued_signal(fence))
        .is_some_and(|v| v >= value);
    let mut a = account();
    a.queue_waits += 1;
    a.queue_waits_queued += u32::from(queued);
}

#[cfg(windows)]
fn account() -> std::sync::MutexGuard<'static, Account> {
    static ACCOUNT: std::sync::OnceLock<std::sync::Mutex<Account>> = std::sync::OnceLock::new();
    ACCOUNT
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// The frame line of held work: what waited, how long and what released it,
/// and what is still held at the present, with the waits that do not hold.
#[cfg(windows)]
fn account_frame(frame: u64, drained: bool) {
    let (cuts, early) = crate::list::take_cuts();
    let (fence_waits, fence_waited) = crate::fence::take_waited();
    let a = std::mem::take(&mut *account());
    // A present queued behind its frame's work runs while the title queues
    // the next frame's: what is held then was not held at the present.
    let blocked = if drained {
        held().blocked(&read_value)
    } else {
        Vec::new()
    };
    if a.released.is_empty()
        && blocked.is_empty()
        && a.forced == 0
        && a.unknown == 0
        && a.mappings == 0
        && a.queue_waits == 0
        && a.coalesced_bop_waits_in_air == 0
    {
        return;
    }
    let longest = a.released.iter().map(|r| r.1).max().unwrap_or_default();
    let mut by = [0u32; 8];
    for r in &a.released {
        by[r.2 as usize] += 1;
    }
    if crate::timeline::enabled() {
        crate::timeline::report(frame);
    }
    tracing::info!(
        frame,
        submissions = a.submissions,
        pieces = a.pieces,
        segments = a.segments,
        cuts,
        early_resets = early,
        waited = a.released.len(),
        coalesced_bop_waits = a.coalesced_bop_waits,
        coalesced_bop_waits_in_air = a.coalesced_bop_waits_in_air,
        hazard_splits = a.hazard_splits,
        longest_ms = longest.as_secs_f64() * 1e3,
        pump_ms = a.pump.as_secs_f64() * 1e3,
        fence_waits,
        fence_wait_ms = fence_waited.as_secs_f64() * 1e3,
        queue_waits = a.queue_waits,
        queue_waits_queued = a.queue_waits_queued,
        "held work this frame (submissions; host submissions, segments; lists cut at waits; lists reset or released \
         while held, each keeping its own host list; segments that waited, released by \
         submission/signal/wait/fence/present/sync/timer/flight {by:?}; coalesced BoP waits, \
         of them those met by a flight in the air (TARPON_EARLY_PUMP=1), and hazard splits; \
         time in the pump outside host submissions; events the title waited on for fence values and their summed waits; queue Waits for \
         a fence value not reached yet, and of them those a signal queued behind a flight in the air meets, which \
         TARPON_LATE_FENCE=1 lets go at once); held at the present: {}",
        blocked.len()
    );
    tracing::info!(frame, "{}", copy_order_line());
    tracing::debug!(
        frame,
        "held work released this frame (queue type, ms, by): {:?}",
        a.released
            .iter()
            .map(|(k, d, w)| (k, d.as_secs_f64() * 1e3, w))
            .collect::<Vec<_>>()
    );
    for (queue, items, waited, unmet) in &blocked {
        let level_warn = blocked.len() > 1;
        let unmet: Vec<String> = unmet
            .iter()
            .map(|w| {
                format!(
                    "{:#x} cmp {} {:#x} (is {:?})",
                    w.address,
                    w.comparison,
                    w.reference,
                    read_value(w.address, w.bytes)
                )
            })
            .collect();
        if level_warn {
            tracing::warn!(
                frame,
                queue = kind(*queue),
                items,
                waited_ms = waited.as_millis(),
                ?unmet,
                "two or more queues hold work at the present"
            );
        } else {
            tracing::info!(
                frame,
                queue = kind(*queue),
                items,
                waited_ms = waited.as_millis(),
                ?unmet,
                "a queue holds work at the present"
            );
        }
    }
    if a.forced > 0 || a.unknown > 0 || a.mappings > 0 {
        tracing::warn!(
            frame,
            forced = a.forced,
            unknown = a.unknown,
            mappings = a.mappings,
            "held work: run without its waits (valve), waits with an unknown comparison (taken as holding), \
             page mappings done ahead of held work"
        );
    }
}

/// One plane of a `PresentX` call (0x48-byte stride): frame token,
/// resource count, and pointer to the plane's resources.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    _rest: [u64; 6],
}
const _: () = assert!(std::mem::size_of::<Plane>() == 0x48);
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they run, so it signals as Signal does.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
/// At once, or behind the work the queue holds (its fence, and the memory
/// the title reads it at, move only once that work has run).
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    {
        let mut held = held_for(Why::Signal);
        if held.holds_work(this as usize) {
            crate::fence::keep(fence);
            held.push(this as usize, Item::Signal(fence as usize, value));
            if crate::host::async_submit_enabled() {
                drop(held);
                ensure_submit_worker();
                wake_submit();
            } else if crate::host::flight1_enabled() {
                drop(held);
                pump_unlocked(Why::Signal);
            } else {
                pump_then_dump(held, Why::Signal);
            }
        } else if crate::host::flight1_enabled()
            && crate::host::host().is_some_and(|h| h.attach_signal(fence, value, false))
        {
            drop(held);
        } else {
            crate::fence::set_by(fence, value, crate::title_waits::Who::CpuSignal);
            // Another queue may wait for this fence.
            if crate::host::async_submit_enabled() {
                drop(held);
                ensure_submit_worker();
                wake_submit();
            } else if crate::host::flight1_enabled() {
                drop(held);
                pump_unlocked(Why::Signal);
            } else {
                pump_then_dump(held, Why::Signal);
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = this;
        crate::fence::set(fence, value);
    }
    S_OK
}
/// The queue's later work waits until the fence reaches `value`
/// (with `TARPON_LATE_FENCE=1`, or until a signal that sets it there is
/// queued behind a flight in the air, [`held_fence`]).
///
/// shortcut: the fence is not kept alive while the queue waits for it;
/// Grand Theft Auto VI makes no queue wait for a fence (the held work's
/// frame line counts those that hold work, `queue_waits`).
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if crate::host::host().is_some() && crate::fence::value(fence) < value {
        note_queue_wait(fence as usize, value);
        let mut held = held_for(Why::Wait);
        held.push(this as usize, Item::FenceWait(fence as usize, value));
        if crate::host::async_submit_enabled() {
            drop(held);
            ensure_submit_worker();
            wake_submit();
        } else if crate::host::flight1_enabled() {
            drop(held);
            pump_unlocked(Why::Wait);
        } else {
            pump_then_dump(held, Why::Wait);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        let value = match self {
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Frames presented so far (for counters outside this crate).
pub fn frames_presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Every plane's resources. Only the start of a plane description is
/// known (token, count, resources), so the planes after the first are
/// found by their stride: the first offset past the first plane where the
/// same frame token is followed by a count of 1 to 16 and a list whose
/// first entry is one of our resources. All reads there are checked.
#[cfg(windows)]
fn plane_resources(planes: u32, plane: *const Plane) -> (Vec<Vec<This>>, bool) {
    let read_u64 = |at: usize| {
        let mut b = [0u8; 8];
        crate::host::read_into(at as *const u8, &mut b).then(|| u64::from_le_bytes(b))
    };
    let list = |at: usize| -> Option<Vec<This>> {
        let count = read_u64(at + 8)? as u32;
        let resources = read_u64(at + 16)? as usize;
        if !(1..=16).contains(&count) || resources == 0 {
            return None;
        }
        let all: Option<Vec<This>> = (0..count as usize)
            .map(|i| read_u64(resources + 8 * i).map(|r| r as This))
            .collect();
        all.filter(|r| r.iter().all(|&r| crate::resource::is_resource(r)))
    };
    let base = plane as usize;
    if planes == 0 || base == 0 {
        return (Vec::new(), false);
    }
    let Some(first) = list(base) else {
        return (Vec::new(), false);
    };
    let mut all = vec![first];
    let mut sdr_alternate = false;
    if planes > 1
        && let Some(token) = read_u64(base)
        && let Some(stride) = (24..=256)
            .step_by(8)
            .find(|&o| read_u64(base + o) == Some(token) && list(base + o).is_some())
    {
        for k in 1..planes.min(4) as usize {
            match list(base + k * stride) {
                Some(r) => all.push(r),
                None => break,
            }
        }
        // Microsoft's Xbox HDR10 sample submits two full versions of the
        // same frame: the PQ/BT.2020 frame and a G22/BT.709 GameDVR frame.
        // ColorSpace is at 0x28 only in the known layout. Keep selecting
        // ordinary UI planes on layouts whose other fields are unknown.
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
        };
        const COLOR_SPACE: usize = 0x28;
        let space = |at| read_u64(at + COLOR_SPACE).map(|word| word as i32);
        let full_view = |at, width, height| {
            // Follow the sample's full source rectangle and default
            // placement, scale, extension, and plane flags.
            let bounds = |rect: usize| {
                rect != 0
                    && read_u64(rect) == Some(0)
                    && rect.checked_add(8).and_then(read_u64)
                        == Some(width | (u64::from(height) << 32))
            };
            read_u64(at + 0x18).is_some_and(|rect| bounds(rect as usize))
                && read_u64(at + 0x20) == Some(0)
                && read_u64(at + COLOR_SPACE).is_some_and(|flags| flags >> 32 == 0)
                && read_u64(at + 0x30).is_some_and(|word| word as u32 == 0)
                && read_u64(at + 0x38) == Some(0)
                && read_u64(at + 0x40).is_some_and(|word| word as u32 == 0)
        };
        if planes == 2
            && stride == size_of::<Plane>()
            && let [hdr, sdr] = all.as_slice()
            && let ([hdr], [sdr]) = (hdr.as_slice(), sdr.as_slice())
            && hdr != sdr
            && space(base) == Some(DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020.0)
            && space(base + stride) == Some(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709.0)
            && crate::resource::allows_display(*hdr)
            && crate::resource::allows_display(*sdr)
            && let (Some((w, h, hdr_format)), Some((sw, sh, sdr_format))) = (
                crate::resource::texture_kind(*hdr),
                crate::resource::texture_kind(*sdr),
            )
        {
            sdr_alternate = (w, h) == (sw, sh)
                && w <= i32::MAX as u64
                && h <= i32::MAX as u32
                && matches!(hdr_format, 23..=25)
                && matches!(sdr_format, 23..=25 | 27..=29 | 87 | 90 | 91)
                && full_view(base, w, h)
                && full_view(base + stride, w, h);
        }
    }
    (all, sdr_alternate)
}

/// The first plane's `ColorSpace` (byte offset 0x28, as in the public Xbox
/// HDR10 sample's layout) as a colour space a layer shows
/// ([`crate::present_hdr::plane_space`]), else unknown.
#[cfg(windows)]
fn first_plane_space(planes: u32, plane: *const Plane) -> i32 {
    let mut b = [0u8; 8];
    if planes == 0
        || plane.is_null()
        || !crate::host::read_into((plane as usize + 0x28) as *const u8, &mut b)
    {
        return crate::present_hdr::SPACE_UNKNOWN;
    }
    crate::present_hdr::plane_space(u64::from_le_bytes(b))
}

/// Logs when the available planes or selected picture change: each plane's
/// resources as (width, height, host format) (#15: the first plane held a
/// black 1920x1080 texture while a larger render target held the picture).
#[cfg(windows)]
fn log_planes(
    frame: u64,
    planes: u32,
    found: &[Vec<This>],
    selected: Option<usize>,
    first_space: i32,
) {
    use std::sync::Mutex;
    /// A resource's width, height and host format.
    type Shown = (u64, u32, i32);
    type PlaneReport = (u32, Vec<Vec<Shown>>, Option<usize>, i32);
    static LAST: Mutex<Option<PlaneReport>> = Mutex::new(None);
    let sizes: Vec<Vec<Shown>> = found
        .iter()
        .map(|plane| {
            plane
                .iter()
                .map(|&r| {
                    crate::resource::host_resource(r).map_or((0, 0, -1), |t| {
                        // SAFETY: a live resource.
                        let d = unsafe { t.GetDesc() };
                        (d.Width, d.Height, d.Format.0)
                    })
                })
                .collect()
        })
        .collect();
    let now = Some((planes, sizes, selected, first_space));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *last != now {
        let (planes, sizes, selected, first_space) = now.as_ref().expect("just set");
        tracing::info!(
            frame,
            planes,
            found = sizes.len(),
            selected = ?selected,
            resources = ?sizes,
            first_plane_color_space = first_space,
            "presented planes: each plane's resources as (width, height, format), and the selected source if usable"
        );
        *last = now;
    }
}

/// The plane whose first resource is shown: `TARPON_PRESENT_PLANE=<n>`
/// (counted from 0) when that plane was found, else the supplied SDR
/// alternate if present, else the first plane with a resource (#15:
/// on Series S plane 0 is the scene and plane 1 the 3840x2160 UI).
#[cfg(windows)]
fn shown_plane(found: &[Vec<This>], sdr_alternate: bool) -> (usize, Option<PresentSource>) {
    static PLANE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let want = *PLANE.get_or_init(|| {
        std::env::var("TARPON_PRESENT_PLANE")
            .ok()
            .and_then(|v| v.parse().ok())
    });
    pick_plane(want, found.len(), sdr_alternate, |i| {
        let &resource = found[i].first()?;
        Some((resource, crate::resource::host_copy(resource)?))
    })
}

#[cfg(windows)]
type PresentSource = (This, std::sync::Arc<crate::resource::HostTexture>);

/// Resolve an explicit selection as requested. Automatic selection tries
/// SDR first for a paired alternate and falls back to an available picture.
#[cfg(any(windows, test))]
fn pick_plane<T>(
    want: Option<usize>,
    count: usize,
    sdr_alternate: bool,
    mut source: impl FnMut(usize) -> Option<T>,
) -> (usize, Option<T>) {
    if let Some(w) = want.filter(|&w| w < count) {
        return (w, source(w));
    }
    let prefer_sdr = sdr_alternate && count > 1;
    if prefer_sdr && let Some(sdr) = source(1) {
        return (1, Some(sdr));
    }
    (0..count)
        .filter(|&i| !prefer_sdr || i != 1)
        .find_map(|i| source(i).map(|picture| (i, Some(picture))))
        .unwrap_or((0, None))
}

/// How far PresentX lets the title run ahead once it queues presents behind
/// their frame's work instead of waiting for all queued work.
#[cfg(windows)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ahead {
    /// The present before is shown first (`TARPON_PRESENT_QUEUED=1`).
    Shown,
    /// At most this many frames queued and not yet prepared
    /// (`TARPON_ASYNC_PRESENT=<n>`).
    Prepared(u32),
}

/// The most frames `TARPON_ASYNC_PRESENT` lets the title run ahead.
#[cfg(windows)]
const MOST_AHEAD: u32 = 8;

/// Tests: [`present_ahead`]. `u32::MAX` as the environment says, 0 drains
/// at PresentX, [`TEST_AHEAD_SHOWN`] the first form, else that many frames
/// ahead.
#[cfg(all(windows, test))]
pub(crate) static TEST_ASYNC_PRESENT: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

/// [`TEST_ASYNC_PRESENT`]'s value for [`Ahead::Shown`].
#[cfg(all(windows, test))]
pub(crate) const TEST_AHEAD_SHOWN: u32 = u32::MAX - 1;

/// Whether PresentX queues the present behind its frame's work for the
/// submit worker, with `TARPON_ASYNC_SUBMIT=1`, and how far the title may
/// then run ahead of it: `TARPON_ASYNC_PRESENT=<n>` (1 to 8) lets it queue
/// up to `n` frames that are not yet prepared (whose work before their
/// present is not all handed to the host GPU), a frame-latency limit like
/// DXGI's `MaximumFrameLatency`; `TARPON_PRESENT_QUEUED=1`, the first form,
/// waits for the present before to be shown. Unset (or 0), PresentX waits
/// for the queued work as before.
///
/// Safe to run ahead by: what the preparation reads of title memory later
/// than the title's submission (refreshed host copies, heap descriptors,
/// texture uploads, fills and title copies, indirect arguments, host work)
/// is all read before the fence values and bottom-of-pipe words that
/// follow the work move, as the console's GPU reads it; command lists, root
/// arguments and the present's planes are copied when the title records or
/// calls. The title keeps memory a frame's GPU work reads until such a
/// value says the work is done, or in rings deeper than the frames the
/// console's GPU lags behind: a ring deeper than `n` covers it.
#[cfg(windows)]
pub(crate) fn present_ahead() -> Option<Ahead> {
    #[cfg(test)]
    match TEST_ASYNC_PRESENT.load(Ordering::Acquire) {
        u32::MAX => {}
        0 => return None,
        TEST_AHEAD_SHOWN => return Some(Ahead::Shown),
        n => return Some(Ahead::Prepared(n)),
    }
    static ASKED: std::sync::OnceLock<Option<Ahead>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| {
        let raw = std::env::var("TARPON_ASYNC_PRESENT").ok();
        let raw = raw.as_deref().map(str::trim).filter(|v| !v.is_empty());
        let n = raw.map(|v| {
            v.parse::<u32>().unwrap_or_else(|_| {
                tracing::warn!(value = v, "TARPON_ASYNC_PRESENT is a number of frames: presents wait for the queued work");
                0
            })
        });
        let asked = match n {
            Some(0) => None,
            Some(n) => {
                if n > MOST_AHEAD {
                    tracing::warn!(n, "TARPON_ASYNC_PRESENT lets the title run at most {MOST_AHEAD} frames ahead");
                }
                Some(Ahead::Prepared(n.min(MOST_AHEAD)))
            }
            None => crate::switch::on("TARPON_PRESENT_QUEUED").then_some(Ahead::Shown),
        };
        let on = asked.filter(|_| crate::host::async_submit_enabled());
        match on {
            Some(Ahead::Prepared(n)) => tracing::info!(
                n,
                "presents queued behind their frame's work (TARPON_ASYNC_PRESENT={n}): PresentX returns once the \
                 present is queued, the title's next frame overlapping tarpon-submit's preparation of this one, \
                 and waits only while {n} frame(s) queued are not yet prepared"
            ),
            Some(Ahead::Shown) => tracing::info!(
                "presents queued behind their frame's work (TARPON_PRESENT_QUEUED=1): PresentX returns at once and \
                 tarpon-submit shows the frame once the work before it ran"
            ),
            None if asked.is_some() => tracing::warn!(
                "TARPON_ASYNC_PRESENT and TARPON_PRESENT_QUEUED need TARPON_ASYNC_SUBMIT=1: presents wait for the \
                 queued work"
            ),
            None => {}
        }
        on
    })
}

/// Whether PresentX queues presents behind their frame's work
/// ([`present_ahead`]).
#[cfg(windows)]
fn present_queued() -> bool {
    present_ahead().is_some()
}

/// Tests: [`prepared_lists`] as the environment says (0), off (1) or on (2).
#[cfg(all(windows, test))]
pub(crate) static TEST_PREPARED_LISTS: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// `TARPON_PREPARED_LISTS=1` (with `TARPON_ASYNC_PRESENT`): a frame queued
/// with a present counts as prepared once its present's action has begun
/// and every list the title submitted before the present, on any queue,
/// was handed to the host GPU. Fence waits, Signals and our actions (page
/// mappings) that the queues still hold from before the present do not
/// hold it: they are no work of the frame's, and what waits behind them
/// waits for something later (when the present's action begins, everything
/// before it on its own queue was handed over).
///
/// Without it, any item pushed before the present holds the frame. In
/// Grand Theft Auto VI's cutscenes (2.2 to 4.7 page mappings a frame queued
/// behind their queue's fence waits, against 0.2 in the world) one is still
/// held when the frame before's present begins in a third of the frames,
/// and is taken only after the title's next frame has run: that PresentX
/// then waits for two frames' work (~195 ms) and the next returns at once
/// (~5 ms), while the presents shown are ~97 ms apart.
///
/// Lists still bound the title, so `TARPON_ASYNC_PRESENT`'s ring contract
/// is unchanged.
#[cfg(windows)]
fn prepared_lists() -> bool {
    #[cfg(test)]
    match TEST_PREPARED_LISTS.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_PREPARED_LISTS");
        if on {
            tracing::info!(
                "frames queued with a present count as prepared once the title's lists before the present are \
                 handed to the host GPU (TARPON_PREPARED_LISTS=1): fence waits, Signals and page mappings the \
                 queues hold from before it do not hold the title at the bound"
            );
        }
        on
    })
}

/// Frames counted prepared by [`prepared_lists`] while a fence wait, Signal
/// or action from before their present was still held, since the last
/// frame report: those the title went on from earlier than without it.
#[cfg(windows)]
static PREPARED_BY_LISTS: AtomicU64 = AtomicU64::new(0);

/// A present queued and its frame not yet prepared: its number, when it was
/// queued (when PresentX let the title go on), and whether its action has
/// begun (its queue's work before it handed to the host GPU).
#[cfg(windows)]
struct Pending {
    id: u64,
    at: std::time::Instant,
    begun: bool,
}

/// Presents queued for the submit worker ([`queue_present_with`]), all
/// told: queued, their frames prepared, shown; and those not yet prepared,
/// oldest first.
#[cfg(windows)]
struct Presents {
    queued: u64,
    prepared: u64,
    shown: u64,
    pending: std::collections::VecDeque<Pending>,
}

/// [`Presents`], and the condition the title's thread waits on for frames
/// to be prepared or shown.
#[cfg(windows)]
static PRESENTS: (std::sync::Mutex<Presents>, std::sync::Condvar) = (
    std::sync::Mutex::new(Presents {
        queued: 0,
        prepared: 0,
        shown: 0,
        pending: std::collections::VecDeque::new(),
    }),
    std::sync::Condvar::new(),
);

#[cfg(windows)]
fn presents() -> std::sync::MutexGuard<'static, Presents> {
    PRESENTS.0.lock().unwrap_or_else(|e| e.into_inner())
}

/// Frames queued with a present and not yet prepared ([`Presents::pending`]),
/// so that the pump asks nothing while there are none.
#[cfg(windows)]
static UNPREPARED: AtomicU64 = AtomicU64::new(0);

/// What [`QUEUED_PRESENTS`] counts.
#[cfg(windows)]
#[derive(Clone, Copy)]
enum Queued {
    /// Presents queued.
    Presents,
    /// Times the title's thread waited at the bound, and microseconds.
    Waits,
    WaitedUs,
    /// Times it went on while the frames ahead were held behind waits.
    WentOn,
    /// Frames queued and not yet prepared when PresentX returned (its own
    /// included), summed, and the most.
    AheadSum,
    AheadMost,
    /// Frames prepared, and microseconds from their PresentX to prepared.
    Prepared,
    ToPreparedUs,
    /// Presents shown, and microseconds from their PresentX to shown.
    Shown,
    ToShownUs,
}

#[cfg(windows)]
const QUEUED_COUNTS: usize = Queued::ToShownUs as usize + 1;

/// Since the last frame report ([`log_queued_presents`]).
#[cfg(windows)]
static QUEUED_PRESENTS: [AtomicU64; QUEUED_COUNTS] = [const { AtomicU64::new(0) }; QUEUED_COUNTS];

#[cfg(windows)]
fn count_queued(what: Queued, n: u64) {
    QUEUED_PRESENTS[what as usize].fetch_add(n, Ordering::Relaxed);
}

/// Queues `show` on `queue` behind the work the queue holds: the submit
/// worker runs it once everything before it on the queue went to the host
/// GPU and landed ([`Item::Action`]), as PresentX is a queue operation on the
/// console, and the title's thread goes on with its next frame meanwhile.
/// First it waits at the bound [`present_ahead`] sets
/// ([`wait_at_bound`]).
#[cfg(windows)]
fn queue_present_with(queue: This, show: impl FnOnce() + Send + 'static) {
    let ahead = present_ahead().unwrap_or(Ahead::Shown);
    wait_at_bound(ahead);
    // Its frame is the work pushed before it, on any queue: so `at` is
    // taken before the present is pushed.
    let (id, at) = {
        let mut p = presents();
        p.queued += 1;
        let (id, at) = (p.queued, std::time::Instant::now());
        p.pending.push_back(Pending {
            id,
            at,
            begun: false,
        });
        let ahead = p.pending.len() as u64;
        UNPREPARED.store(ahead, Ordering::Relaxed);
        count_queued(Queued::AheadSum, ahead);
        QUEUED_PRESENTS[Queued::AheadMost as usize].fetch_max(ahead, Ordering::Relaxed);
        (id, at)
    };
    count_queued(Queued::Presents, 1);
    held_for(Why::Present).push(
        queue as usize,
        Item::Action(Box::new(move || {
            // Everything before it landed (`TARPON_MAP_BEHIND=1` leaves the
            // landing to each action; without it the pump landed it).
            if map_behind()
                && let Some(host) = crate::host::host()
            {
                host.finish_flight_now();
            }
            present_begun(id);
            show();
            count_queued(Queued::Shown, 1);
            count_queued(Queued::ToShownUs, at.elapsed().as_micros() as u64);
            presents().shown += 1;
            PRESENTS.1.notify_all();
        })),
    );
    ensure_submit_worker();
    wake_submit();
}

/// A queued present's action began: its queue's work before it was handed
/// to the host GPU.
#[cfg(windows)]
fn present_begun(id: u64) {
    if let Some(p) = presents().pending.iter_mut().find(|p| p.id == id) {
        p.begun = true;
    }
    note_prepared();
}

/// Notes the frames queued with presents that are prepared now: the
/// present's action has begun, and no queue holds work pushed before the
/// present was (other queues' work of the frame was handed to the host GPU
/// too); with [`prepared_lists`], no queue holds a list pushed before it.
/// Called by whatever pumps the queues, after each thing it took and ran
/// (nothing is being prepared then), and by a present's action.
#[cfg(windows)]
fn note_prepared() {
    if UNPREPARED.load(Ordering::Relaxed) == 0 {
        return;
    }
    let lists = prepared_lists();
    let (oldest, oldest_list) = {
        let held = held();
        let oldest = held.oldest_pushed();
        (
            oldest,
            if lists {
                held.oldest_segment_pushed()
            } else {
                oldest
            },
        )
    };
    let mut p = presents();
    let before = p.pending.len();
    let mut latency = 0;
    let mut by_lists = 0;
    p.pending.retain(|f| {
        let prepared = f.begun && oldest_list.is_none_or(|o| o > f.at);
        if prepared {
            latency += f.at.elapsed().as_micros() as u64;
            by_lists += u64::from(oldest.is_some_and(|o| o <= f.at));
        }
        !prepared
    });
    if by_lists > 0 {
        PREPARED_BY_LISTS.fetch_add(by_lists, Ordering::Relaxed);
    }
    UNPREPARED.store(p.pending.len() as u64, Ordering::Relaxed);
    let prepared = (before - p.pending.len()) as u64;
    if prepared > 0 {
        p.prepared += prepared;
        drop(p);
        count_queued(Queued::Prepared, prepared);
        count_queued(Queued::ToPreparedUs, latency);
        PRESENTS.1.notify_all();
    }
}

/// Waits until the title may queue another present, in `ahead`'s terms:
/// fewer than its frames queued are not yet prepared, or every present
/// queued before is shown. Counted as the present's wait for the queues
/// ([`BLOCKED_US`]).
#[cfg(windows)]
fn wait_at_bound(ahead: Ahead) {
    let (waited, at_all, went) = wait_presents(|p| match ahead {
        Ahead::Shown => p.shown >= p.queued,
        Ahead::Prepared(n) => p.pending.len() < n as usize,
    });
    BLOCKED_US[Why::Present as usize][0].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    if at_all {
        count_queued(Queued::Waits, 1);
        count_queued(Queued::WaitedUs, waited.as_micros() as u64);
    }
    if !went {
        count_queued(Queued::WentOn, 1);
    }
}

/// Waits until `may_go` holds of the presents. Frames queued can be held
/// behind work that waits for something not done yet, such as a value the
/// title writes after PresentX returns: once the submit worker has been
/// idle for a few of its timer's ticks, with nothing on the host GPU, the
/// title goes on, as PresentX did when its queue held such work, and those
/// frames are prepared and shown when that work runs. Returns how long it
/// waited, whether it waited at all, and whether `may_go` held (else the
/// worker went idle).
#[cfg(windows)]
fn wait_presents(may_go: impl Fn(&Presents) -> bool) -> (std::time::Duration, bool, bool) {
    const TICK: std::time::Duration = std::time::Duration::from_millis(2);
    const IDLE_TICKS: u32 = 3;
    let started = std::time::Instant::now();
    let mut idle = 0;
    let mut at_all = false;
    let _waits = crate::hang::within(&HANG_PRESENTS);
    let went = loop {
        {
            let p = presents();
            if may_go(&p) {
                break true;
            }
            at_all = true;
            let (p, _) = PRESENTS
                .1
                .wait_timeout(p, TICK)
                .unwrap_or_else(|e| e.into_inner());
            if may_go(&p) {
                break true;
            }
        }
        idle = if submit_worker_idle() { idle + 1 } else { 0 };
        if idle >= IDLE_TICKS {
            break false;
        }
    };
    (started.elapsed(), at_all, went)
}

/// Whether nothing runs queued work now: no thread pumps it, the submit
/// worker is not woken, and no host submission is in the air.
#[cfg(windows)]
fn submit_worker_idle() -> bool {
    let _drain = match SUBMIT_DRAIN.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    !*SUBMIT_WORK.0.lock().unwrap_or_else(|e| e.into_inner())
        && !crate::host::host().is_some_and(crate::host::Host::has_in_flight)
}

/// The queues' state for the hang watchdog (`crate::hang`), read without
/// waiting for a lock.
#[cfg(windows)]
pub(crate) fn hang_state() -> String {
    let drain = crate::hang::try_state(&SUBMIT_DRAIN, "SUBMIT_DRAIN", |_| String::new());
    let work = crate::hang::try_state(&SUBMIT_WORK.0, "tarpon-submit's work flag", |w| {
        format!("asked {w}")
    });
    // What each queue holds and what its head waits for: a title wait for
    // GPU work we hold back shows here (the fence values are read without
    // a lock, as the title reads them).
    let held = crate::hang::try_state(&HELD, "HELD", |h| {
        let lines = h.hang_lines(&read_value, &|f| crate::fence::value(f as This), &|q| {
            format!("{q:#x} (type {})", kind(q))
        });
        if lines.is_empty() {
            "nothing held".to_string()
        } else {
            lines.join("; ")
        }
    });
    format!(
        "queues: {drain}; {work}; {held}; frames presented {}",
        FRAMES.load(Ordering::Relaxed)
    )
}

/// For the hang watchdog ([`crate::fence::describe_word`]): what the queues
/// hold that names `fence`, the queues' lock only tried.
#[cfg(windows)]
pub(crate) fn held_mentions(fence: usize) -> String {
    match HELD.try_lock() {
        Ok(h) => {
            let m = h.mentions(fence, &|q| format!("{q:#x} (type {})", kind(q)));
            if m.is_empty() {
                "the queues hold nothing that names it".to_string()
            } else {
                format!("the queues hold: {}", m.join("; "))
            }
        }
        Err(std::sync::TryLockError::Poisoned(_)) => "the queues' lock is poisoned".to_string(),
        Err(std::sync::TryLockError::WouldBlock) => "the queues' lock is held".to_string(),
    }
}

/// The frame report's line for [`QUEUED_PRESENTS`]: nothing unless presents
/// were queued.
#[cfg(windows)]
fn log_queued_presents(frames: f64) {
    let q = QUEUED_PRESENTS
        .each_ref()
        .map(|a| a.swap(0, Ordering::Relaxed));
    let queued = q[Queued::Presents as usize];
    if queued == 0 {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    let ms_each = |us: u64, n: u64| {
        if n == 0 {
            0.0
        } else {
            us as f64 / 1e3 / n as f64
        }
    };
    let bound = match present_ahead() {
        Some(Ahead::Prepared(n)) => format!("TARPON_ASYNC_PRESENT={n}"),
        _ => "TARPON_PRESENT_QUEUED=1".to_string(),
    };
    tracing::info!(
        "presents queued behind their frame's work ({bound}) per frame: {:.1}; frames queued and not yet prepared \
         when PresentX returned {:.2} on average, {} at most; ms from PresentX to its frame prepared {:.1} (the title \
         ran ahead of the submit worker that long) and to shown {:.1}; the title waited at the bound {:.2} times, \
         {:.1} ms per frame; went on with the frames ahead held behind waits {}",
        per(queued),
        q[Queued::AheadSum as usize] as f64 / queued as f64,
        q[Queued::AheadMost as usize],
        ms_each(
            q[Queued::ToPreparedUs as usize],
            q[Queued::Prepared as usize]
        ),
        ms_each(q[Queued::ToShownUs as usize], q[Queued::Shown as usize]),
        per(q[Queued::Waits as usize]),
        per(q[Queued::WaitedUs as usize]) / 1e3,
        q[Queued::WentOn as usize],
    );
    let by_lists = PREPARED_BY_LISTS.swap(0, Ordering::Relaxed);
    if prepared_lists() {
        tracing::info!(
            "frames counted prepared by their lists while a fence wait, Signal or page mapping from before their \
             present was still held (TARPON_PREPARED_LISTS=1), per frame: {:.2}",
            per(by_lists)
        );
    }
}

/// [`queue_present_with`] for tests: queues `show` on `queue`.
#[cfg(all(windows, test))]
pub(crate) fn queue_present_for_test(queue: This, show: impl FnOnce() + Send + 'static) {
    queue_present_with(queue, show);
}

/// [`queue_present_with`] for tests: captures this frame's submitted FrameGen
/// snapshot before waiting at the bound or returning, and delivers it to `show`.
#[cfg(all(windows, test))]
pub(crate) fn queue_present_with_framegen_for_test(
    queue: This,
    show: impl FnOnce(Option<crate::external::FrameGenSnapshot>) + Send + 'static,
) {
    let fg_snap = crate::external::take_latest_framegen_snapshot();
    queue_present_with(queue, move || show(fg_snap));
}

/// Tests: waits for the presents queued so far to be shown, and says
/// whether they were (else the worker went idle with one held).
#[cfg(all(windows, test))]
pub(crate) fn wait_for_presents_for_test() -> bool {
    let count = presents().queued;
    wait_presents(|p| p.shown >= count);
    presents().shown >= count
}

/// Tests: presents queued, their frames prepared and shown, all told, and
/// frames not yet prepared now.
#[cfg(all(windows, test))]
pub(crate) fn presents_for_test() -> [u64; 4] {
    let p = presents();
    [p.queued, p.prepared, p.shown, p.pending.len() as u64]
}

/// Tests: [`QUEUED_PRESENTS`] since the last call (or frame report),
/// cleared: presents queued, times the title waited at the bound and
/// microseconds, times it went on, frames ahead at PresentX summed and the
/// most, frames prepared and microseconds to it, shown and microseconds.
#[cfg(all(windows, test))]
pub(crate) fn take_queued_presents_for_test() -> [u64; QUEUED_COUNTS] {
    QUEUED_PRESENTS
        .each_ref()
        .map(|a| a.swap(0, Ordering::Relaxed))
}

/// `TARPON_PRESENT_SHOW_BEHIND=1` (off by default; in-run A/B switch): PresentX
/// keeps the whole drain of the queued work, as without the switch (title
/// memory is the same as at `TARPON_ASYNC_PRESENT=0`), and then hands the
/// show (the frame generation composite and the swap chain's presents,
/// [`show`]) to tarpon-submit as a queued present ([`queue_present_with`],
/// [`Ahead::Shown`]) instead of running it on the title's thread. The title
/// goes on with its next frame while the composite runs. At most one show is
/// queued: the next PresentX waits for the one before to be shown before it
/// queues its own (the swap chain's back buffer and the planes it reads are
/// the one before's until then), and a PresentX that shows on its own thread
/// again (the switch off, or work still held) first waits for it. Read per
/// present, never cached.
#[cfg(windows)]
static SHOW_BEHIND: crate::ab::Switch = crate::ab::Switch::new("TARPON_PRESENT_SHOW_BEHIND");

/// Tests: [`show_behind`] as the environment says (0), off (1) or on (2).
#[cfg(all(windows, test))]
pub(crate) static TEST_SHOW_BEHIND: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// [`SHOW_BEHIND`] now.
#[cfg(windows)]
fn show_behind() -> bool {
    #[cfg(test)]
    match TEST_SHOW_BEHIND.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static TOLD: std::sync::Once = std::sync::Once::new();
    if !SHOW_BEHIND.requested() {
        return false;
    }
    TOLD.call_once(|| {
        if crate::host::async_submit_enabled() {
            tracing::info!(
                "TARPON_PRESENT_SHOW_BEHIND: PresentX drains the queued work as before, then queues the show (the \
                 composite and the swap chain's presents) for tarpon-submit and returns; at most one show queued"
            );
        } else {
            tracing::warn!(
                "TARPON_PRESENT_SHOW_BEHIND needs TARPON_ASYNC_SUBMIT=1: PresentX shows on its own thread"
            );
        }
    });
    SHOW_BEHIND.on() && crate::host::async_submit_enabled()
}

/// A show was queued behind by [`show_after_drain`] and no PresentX has
/// waited for it since: the next one that shows on its own thread must.
#[cfg(windows)]
static SHOW_QUEUED: AtomicBool = AtomicBool::new(false);

/// Shows the frame once PresentX drained the queued work: `show(drained)`
/// runs here on the title's thread, or, with `behind` and no work held by the
/// queues, is queued for tarpon-submit as the present on `queue`
/// ([`queue_present_with`] waits first until the show queued before is done,
/// so at most one is queued and the back buffer is free for it) and PresentX
/// goes on at once. A show on the title's own thread first waits for a
/// queued one (a flip of the switch, or work held), so two never run
/// together and they run in order.
#[cfg(windows)]
fn show_after_drain(queue: This, behind: bool, show: impl FnOnce(bool) + Send + 'static) {
    // Work the queues still hold (behind waits the title resolves later)
    // would hold the queued show too: shown on this thread, as ever.
    if behind && held().oldest_pushed().is_none() {
        SHOW_QUEUED.store(true, Ordering::Release);
        let waited = std::time::Instant::now();
        queue_present_with(queue, move || {
            let began = std::time::Instant::now();
            show(false);
            note_show_part(ShowPart::BehindShow, began);
        });
        note_show_part(ShowPart::Handoff, waited);
        return;
    }
    if SHOW_QUEUED.swap(false, Ordering::AcqRel) {
        let waited = std::time::Instant::now();
        wait_at_bound(Ahead::Shown);
        note_show_part(ShowPart::FlipWait, waited);
    }
    show(true);
}

/// Tests: [`show_after_drain`] for a present on `queue`.
#[cfg(all(windows, test))]
pub(crate) fn show_after_drain_for_test(
    queue: This,
    behind: bool,
    show: impl FnOnce(bool) + Send + 'static,
) {
    show_after_drain(queue, behind, show);
}

/// What the title thread spends in a PresentX, and the submit worker's
/// shows, counted with `TARPON_PRESENT_SHOW_TIMES=1` (or the switch
/// `TARPON_PRESENT_SHOW_BEHIND` named): microseconds.
#[cfg(windows)]
#[derive(Clone, Copy)]
pub(crate) enum ShowPart {
    /// The whole PresentX call.
    Present,
    /// Its drain of the queued work.
    Drain,
    /// Handing the show over (waiting for the show before, queueing).
    Handoff,
    /// A show on the title's thread waiting for a queued one (a flip).
    FlipWait,
    /// A show queued, run by tarpon-submit.
    BehindShow,
    /// A show's whole run, on whichever thread ran it.
    Show,
    /// Before `Host::present_with_framegen` in the show: the frame's
    /// accounting, logs, the plane chosen.
    ShowPre,
    /// `Host::present_with_framegen`.
    Host,
    /// After it: recorder, GPU capture, benchmark.
    ShowPost,
    /// In the host's present: the overlay's words written for the pass.
    Hud,
    /// The composite and copy lists executed (`execute_sync`).
    Exec,
    /// The pacing wait before a swap chain present.
    Pace,
    /// `swap_chain.Present`.
    SwapPresent,
}

#[cfg(windows)]
const SHOW_PARTS: usize = ShowPart::SwapPresent as usize + 1;
#[cfg(windows)]
const SHOW_NAMES: [&str; SHOW_PARTS] = [
    "PresentX call",
    "drain",
    "hand-off",
    "wait for a queued show",
    "queued show (submit)",
    "show",
    "show before the host present",
    "host present",
    "show after it",
    "HUD words",
    "composite + copy lists (execute_sync)",
    "pacing wait",
    "swap chain Present",
];

/// `[title thread, other threads][part]`, microseconds, and how many times
/// each part ran.
#[cfg(windows)]
static SHOW_US: [[AtomicU64; SHOW_PARTS]; 2] =
    [const { [const { AtomicU64::new(0) }; SHOW_PARTS] }; 2];
#[cfg(windows)]
static SHOW_RUNS: [[AtomicU64; SHOW_PARTS]; 2] =
    [const { [const { AtomicU64::new(0) }; SHOW_PARTS] }; 2];

#[cfg(windows)]
thread_local! {
    /// This thread is inside PresentX (so its show time is the title's).
    static IN_PRESENT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the show times are counted.
#[cfg(windows)]
fn show_times_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_PRESENT_SHOW_TIMES") || SHOW_BEHIND.requested();
        if on {
            tracing::info!(
                "present show times counted per present: the title thread's PresentX, drain, hand-off and show \
                 parts, and the shows tarpon-submit ran"
            );
        }
        on
    })
}

/// Counts the time since `since` as `part`, for the title's thread if it is
/// inside PresentX, else for another.
#[cfg(windows)]
pub(crate) fn note_show_part(part: ShowPart, since: std::time::Instant) {
    note_show_span(part, since.elapsed());
}

/// [`note_show_part`] for a duration.
#[cfg(windows)]
fn note_show_span(part: ShowPart, took: std::time::Duration) {
    if !show_times_on() {
        return;
    }
    let who = usize::from(!IN_PRESENT.with(std::cell::Cell::get));
    SHOW_US[who][part as usize].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    SHOW_RUNS[who][part as usize].fetch_add(1, Ordering::Relaxed);
}

/// The present's show times line, per present over `frames`.
#[cfg(windows)]
fn log_show_times(frames: f64) {
    if !show_times_on() {
        return;
    }
    let us = SHOW_US.each_ref().map(|r| r.each_ref().map(|a| a.swap(0, Ordering::Relaxed)));
    let runs = SHOW_RUNS.each_ref().map(|r| r.each_ref().map(|a| a.swap(0, Ordering::Relaxed)));
    let presents = runs[0][ShowPart::Present as usize];
    if presents == 0 {
        return;
    }
    let frames = frames.max(f64::MIN_POSITIVE);
    let mut title = Vec::new();
    let mut other = Vec::new();
    for i in 0..SHOW_PARTS {
        if runs[0][i] != 0 {
            title.push(format!("{} {:.2} ({:.2}x)", SHOW_NAMES[i], us[0][i] as f64 / 1e3 / frames, runs[0][i] as f64 / frames));
        }
        if runs[1][i] != 0 {
            other.push(format!("{} {:.2} ({:.2}x)", SHOW_NAMES[i], us[1][i] as f64 / 1e3 / frames, runs[1][i] as f64 / frames));
        }
    }
    let called = us[0][ShowPart::Present as usize] as f64 / 1e3 / frames;
    let parts = us[0][ShowPart::Drain as usize]
        + us[0][ShowPart::Handoff as usize]
        + us[0][ShowPart::FlipWait as usize]
        + us[0][ShowPart::Show as usize];
    tracing::info!(
        "present show times per frame, ms (runs per frame): title thread in PresentX {:.2} (not in drain, hand-off or \
         its own show: {:.2}): {}; other threads: {}",
        called,
        called - parts as f64 / 1e3 / frames,
        title.join(", "),
        other.join(", "),
    );
}

/// Shows the first resource of one plane in our window (the first plane
/// unless `TARPON_PRESENT_PLANE` picks another).
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    // The title's own time starts when this returns (`TitleGap`).
    #[cfg(windows)]
    let _returning = PresentReturning;
    #[cfg(windows)]
    let _timed = PresentTimed::enter();
    #[cfg(windows)]
    let mut _record = PresentRecord::enter();
    crate::ab::tick();
    crate::cores::presenting();
    crate::title_split::presented();
    #[cfg(feature = "diagnostics")]
    crate::frame::presented();
    // With presents queued (`TARPON_ASYNC_PRESENT=<n>`,
    // `TARPON_PRESENT_QUEUED=1`), after the first frame (whose present
    // makes the swap chain on the title's thread): the planes are read now,
    // as the title may reuse their description once this returns, and their
    // resources held until shown, as it may release them.
    #[cfg(windows)]
    if present_queued() && FRAMES.load(Ordering::Relaxed) > 0 && crate::host::host().is_some() {
        let (found, sdr_alternate) = plane_resources(planes, plane_parameters);
        let first_space = first_plane_space(planes, plane_parameters);
        for &r in found.iter().flatten() {
            object::add_ref(r);
        }
        let found: Vec<Vec<usize>> = found
            .iter()
            .map(|p| p.iter().map(|&r| r as usize).collect())
            .collect();
        // Capture the FrameGen snapshot published by this frame's already-
        // submitted command lists before waiting at the async-present bound or
        // returning to the title, so the next frame's work cannot overwrite or
        // steal it while this present is queued.
        let fg_snap = crate::external::take_latest_framegen_snapshot();
        queue_present_with(this, move || {
            let found: Vec<Vec<This>> = found
                .iter()
                .map(|p| p.iter().map(|&r| r as This).collect())
                .collect();
            show(planes, &found, sdr_alternate, first_space, false, fg_snap);
            for &r in found.iter().flatten() {
                object::release_ref(r);
            }
        });
        return S_OK;
    }
    // What may run before the frame is shown does.
    // shortcut: PresentX does not wait behind work the queue still holds (it
    // shows the frame as far as it ran); the frame line names such work.
    #[cfg(windows)]
    if crate::host::async_submit_enabled() || crate::host::flight1_enabled() {
        note_drain(Drain::Present);
        let _frame_piece = crate::slow_frames::timed(crate::slow_frames::Counter::PresentDrain);
        let drain_began = std::time::Instant::now();
        drain_submit(Why::Present);
        note_show_part(ShowPart::Drain, drain_began);
        _record.drained();
    } else {
        pump_held(Why::Present);
    }
    #[cfg(not(windows))]
    pump_held(Why::Present);
    #[cfg(windows)]
    let (found, sdr_alternate) = plane_resources(planes, plane_parameters);
    #[cfg(windows)]
    let first_space = first_plane_space(planes, plane_parameters);
    #[cfg(not(windows))]
    let (found, sdr_alternate): (Vec<Vec<This>>, bool) = {
        let _ = (this, plane_parameters);
        (Vec::new(), false)
    };
    #[cfg(not(windows))]
    let first_space = crate::present_hdr::SPACE_UNKNOWN;
    #[cfg(windows)]
    let fg_snap = crate::external::take_latest_framegen_snapshot();
    // `TARPON_PRESENT_SHOW_BEHIND=1`: after the first frame (whose present
    // makes the swap chain on the title's thread), the show is queued for
    // tarpon-submit; the planes are held until it ran, and the FrameGen
    // snapshot (taken above, after the drain) goes with it.
    #[cfg(windows)]
    #[allow(clippy::needless_return)]
    {
        let behind = show_behind() && FRAMES.load(Ordering::Relaxed) > 0 && crate::host::host().is_some();
        for &r in found.iter().flatten() {
            object::add_ref(r);
        }
        let found: Vec<Vec<usize>> = found
            .iter()
            .map(|p| p.iter().map(|&r| r as usize).collect())
            .collect();
        show_after_drain(this, behind, move |drained| {
            let began = std::time::Instant::now();
            let found: Vec<Vec<This>> = found
                .iter()
                .map(|p| p.iter().map(|&r| r as This).collect())
                .collect();
            show(planes, &found, sdr_alternate, first_space, drained, fg_snap);
            for &r in found.iter().flatten() {
                object::release_ref(r);
            }
            note_show_part(ShowPart::Show, began);
        });
        return S_OK;
    }
    #[cfg(not(windows))]
    {
        show(planes, &found, sdr_alternate, first_space, true);
        S_OK
    }
}

#[cfg(all(windows, test))]
pub(crate) fn present_planes_for_test(
    resources: &[This],
    spaces: &[u64],
    queued: bool,
    full_rect: bool,
) {
    assert_eq!(resources.len(), spaces.len());
    let rectangles = [0_i32, 0, 16, 16];
    let rect = if full_rect {
        rectangles.as_ptr() as u64
    } else {
        0
    };
    let planes = resources
        .iter()
        .zip(spaces)
        .map(|(texture, &space)| {
            // Public Xbox HDR10 sample layout: one resource per plane, full
            // source rectangle and ColorSpace at byte offset 0x28.
            [
                17_u64,
                1,
                std::ptr::from_ref(texture) as u64,
                rect,
                0,
                space,
                0,
                0,
                0,
            ]
        })
        .collect::<Vec<_>>();
    let queue = create_direct_for_test();
    assert_eq!(
        present(
            queue,
            resources.len() as u32,
            planes.as_ptr().cast(),
            std::ptr::null()
        ),
        S_OK
    );
    if queued {
        assert!(
            wait_for_presents_for_test(),
            "queued GPU present did not complete"
        );
    }
    object::release_ref(queue);
}

/// PresentX's work once the frame's work before it ran: counts the frame,
/// and shows the first resource of the shown plane of `found` (each plane's
/// resources, of the `planes` the title passed). Run on the title's thread
/// once it `drained` the queued work, or else on the submit worker in its
/// queue's order (`TARPON_PRESENT_QUEUED=1`), where what queues hold then
/// says nothing of the present and is not reported.
fn show(
    planes: u32,
    found: &[Vec<This>],
    sdr_alternate: bool,
    first_space: i32,
    drained: bool,
    #[cfg(windows)] fg_snap: Option<crate::external::FrameGenSnapshot>,
) {
    #[cfg(windows)]
    let began = std::time::Instant::now();
    #[cfg(windows)]
    let mut host_span: Option<(std::time::Instant, std::time::Instant)> = None;
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    crate::hang::progress();
    #[cfg(windows)]
    crate::slow_frames::presented(frame, &crate::host::SLOW_PHASE_NAMES);
    crate::hitch::presented();
    #[cfg(windows)]
    account_frame(frame, drained);
    #[cfg(not(windows))]
    let _ = (planes, found, sdr_alternate, first_space, drained);
    #[cfg(windows)]
    crate::shadow::trim_pools();
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
        }
    }
    #[cfg(windows)]
    crate::hdr_probe::on_present(frame);
    // Draws on the host so far, for the frame recorder's world frames
    // (`TARPON_RECORD_AT=w<n>`) and the benchmark: read where
    // `capture::presented` reads them, so that both tell the same frame as
    // the world's first.
    #[cfg(windows)]
    let drawn = crate::draw::drawn();
    #[cfg(not(windows))]
    let drawn = 0;
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::presented(frame);
        // A listed frame's submission whose work a Signal, a Wait, the submit
        // worker or this present ran holds its dumps back; they go before the
        // frame's own.
        crate::capture::dump_pending();
        if crate::capture::listed(frame) || crate::capture::has_targets() {
            crate::capture::dump_targets(frame);
        }
    }
    #[cfg(windows)]
    let mut black_frame = false;
    #[cfg(not(windows))]
    let black_frame = false;
    // With HDR presentation (`TARPON_PRESENT_HDR`) the HDR10 plane is
    // shown, not its SDR copy for game DVR.
    #[cfg(windows)]
    let hdr = crate::present_hdr::mode() == crate::present_hdr::Mode::Pq;
    #[cfg(windows)]
    let (shown, picture) = shown_plane(found, sdr_alternate && !hdr);
    #[cfg(windows)]
    log_planes(
        frame,
        planes,
        found,
        picture.as_ref().map(|_| shown),
        first_space,
    );
    // The shown plane's colour space, for the swap chain: the SDR copy's is
    // G22/BT.709 by its detection; another plane's is not known.
    #[cfg(windows)]
    if hdr {
        crate::present_hdr::set_shown_space(if shown == 0 {
            first_space
        } else {
            crate::present_hdr::SPACE_SDR
        });
    }
    #[cfg(windows)]
    if let Some((resource, picture)) = picture
        && let Some(host) = crate::host::host()
    {
        use std::sync::atomic::Ordering::Relaxed;
        let texture = picture.texture.clone();
        const COPY_SOURCE: u32 = 0x800;
        // Use the state of the copy we selected, even if eviction replaces
        // the title resource's cached copy before it is presented.
        let state = picture.state.swap(COPY_SOURCE, Relaxed);
        // The other plane's first resource, blended over the picture unless
        // `TARPON_PRESENT_COMPOSITE=0` (#15: the 4K UI on Series S).
        // An HDR10 plane is not blended with another (an SDR copy of it, or
        // UI in another colour space, would be mixed into PQ code values):
        // the planes line above tells what the other one is.
        let hdr10_alone = hdr && first_space == crate::present_hdr::SPACE_HDR10;
        if hdr10_alone && found.len() > 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    planes = found.len(),
                    sdr_alternate,
                    "HDR presentation: only the HDR10 plane is shown; the others are not blended over it"
                );
            });
        }
        let other = (found.len() == 2 && !sdr_alternate && !hdr10_alone)
            .then(|| found[1 - shown].first().copied())
            .flatten()
            .filter(|&o| o != resource && crate::composite::wanted())
            .and_then(crate::resource::host_copy);
        // Keep the overlay copy and its state together as for the picture:
        // eviction can replace the title resource's cached copy at any time.
        let overlay_state = other
            .as_ref()
            .map(|copy| copy.state.swap(COPY_SOURCE, Relaxed));
        let overlay = other
            .as_ref()
            .zip(overlay_state)
            .map(|(copy, before)| (&copy.texture, before));
        let host_began = std::time::Instant::now();
        let shown = host.present_with_framegen(
            &texture,
            state,
            overlay,
            frame,
            fg_snap,
            sdr_alternate.then_some(shown),
        );
        host_span = Some((host_began, std::time::Instant::now()));
        black_frame = shown.unwrap_or(false);
        if let Some((copy, before)) = other.as_ref().zip(overlay_state) {
            copy.state.store(before, Relaxed);
        }
        picture.state.store(state, Relaxed);
        // The frame recorder's end of a frame (`TARPON_RECORD`): the picture
        // is in `state` again.
        crate::replay::record::present(frame, Some((&texture, state)), drawn);
        #[cfg(feature = "diagnostics")]
        blinks(frame, resource, state, shown);
        #[cfg(not(feature = "diagnostics"))]
        let _ = shown;
    } else {
        crate::replay::record::present(frame, None, drawn);
    }
    // The GPU capture's frames (`TARPON_GPU_CAPTURE`): a presented frame
    // counts, shown or not, as the recorder's own presents do.
    #[cfg(windows)]
    crate::gpu_capture::present(frame);
    crate::bench::on_present(drawn, black_frame);
    #[cfg(windows)]
    {
        let end = std::time::Instant::now();
        match host_span {
            Some((from, to)) => {
                note_show_span(ShowPart::ShowPre, from.saturating_duration_since(began));
                note_show_span(ShowPart::Host, to.saturating_duration_since(from));
                note_show_span(ShowPart::ShowPost, end.saturating_duration_since(to));
            }
            None => note_show_span(ShowPart::ShowPre, end.saturating_duration_since(began)),
        }
    }
}
/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. Grand Theft Auto VI streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages).
///
/// On the console the batch is a queue operation, in the queue's order.
/// With `TARPON_ASYNC_SUBMIT=1` or `TARPON_FLIGHT1=1` it is: the batch
/// runs at once if its queue and the submission pump are idle and no
/// flight is in progress. Otherwise it is queued as an [`Item::Action`]
/// (the pump lands the flight, maps, then prepares the queue's later work).
///
/// shortcut: otherwise done at once, ahead of work the queue still holds
/// (counted in the frame line).
extern "system" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    // The batches as the title passed them: it may reuse them once we return.
    let batches: Vec<(u64, Vec<PageRange>)> = if count == 0 {
        Vec::new()
    } else {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
            .iter()
            .filter(|b| !b.ranges.is_null())
            .map(|b| {
                // SAFETY: each batch holds `count` ranges.
                let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
                (b.destination, ranges.to_vec())
            })
            .collect()
    };
    #[cfg(windows)]
    {
        let async_submit = crate::host::async_submit_enabled();
        let queue = this as usize;
        if (async_submit || crate::host::flight1_enabled())
            && let Some(host) = crate::host::host()
        {
            // A pump can be preparing work even when there is no flight in
            // the air. Hold SUBMIT_DRAIN across the immediate mapping and
            // reserve this queue so its signals cannot pass the mapping.
            let drain = match SUBMIT_DRAIN.try_lock() {
                Ok(guard) => Some(guard),
                Err(std::sync::TryLockError::Poisoned(e)) => Some(e.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => None,
            };
            // Direct title memory: at once with flights in the air too.
            let direct = drain.is_some()
                && crate::direct::active()
                && host.has_in_flight()
                && direct_only(&batches);
            let mut queues = held_for(Why::Sync);
            if drain.is_some() && (!host.has_in_flight() || direct) && queues.start_if_idle(queue) {
                drop(queues);
                let _on = OnSubmit::enter();
                note_drain(Drain::MappingAtOnce);
                map_pages(map, &batches, pool, pool_pages);
                held().finish_running(&[queue]);
                return S_OK;
            }
            queues.push(
                queue,
                Item::Action(queued_mapping(map, batches, pool, pool_pages, queue)),
            );
            drop(queues);
            drop(drain);
            note_drain(Drain::MappingQueued);
            if async_submit {
                ensure_submit_worker();
                wake_submit();
            } else {
                pump_unlocked(Why::Sync);
            }
            return S_OK;
        }
        if held().holds_work(queue) {
            account().mappings += 1;
        }
    }
    #[cfg(not(windows))]
    let _ = this;
    map_pages(map, &batches, pool, pool_pages);
    S_OK
}

/// A page mapping queued behind its queue's work, as the action the pump
/// runs. With direct title memory it is noted ([`DIRECT_MAPPINGS`]): the
/// pump then runs it without landing the flights in the air first when it
/// maps direct memory alone ([`mapping_refusal`]), and it decides again as
/// it runs, landing them itself if not.
#[cfg(windows)]
fn queued_mapping(
    map: crate::resource::PageMapper,
    batches: Vec<(u64, Vec<PageRange>)>,
    pool: u64,
    pool_pages: u32,
    queue: usize,
) -> Action {
    if !crate::direct::active() {
        return Box::new(move || {
            // `TARPON_MAP_BEHIND=1`: the pump left the landing to it.
            if map_behind()
                && let Some(host) = crate::host::host()
            {
                land_queue_work(host, queue);
            }
            map_pages(map, &batches, pool, pool_pages)
        });
    }
    let batches = std::sync::Arc::new(batches);
    let token = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (mapped, mine) = (batches.clone(), token.clone());
    let action: Action = Box::new(move || {
        let direct = forget_direct_mapping(mine.load(Ordering::Acquire)) && direct_only(&mapped);
        if !direct && let Some(host) = crate::host::host() {
            if map_behind() {
                land_queue_work(host, queue);
            } else {
                host.finish_flight_now();
            }
        }
        map_pages(map, &mapped, pool, pool_pages)
    });
    token.store(
        note_direct_mapping(&action, &token, batches),
        Ordering::Release,
    );
    action
}

/// Direct title memory (`crate::direct`): whether a page mapping of
/// `batches` may run without landing the flights in the air first. It may
/// when every page it maps or unmaps lies in memory the arena mirrors, no
/// page there is shown at another address, and nothing in the air writes
/// that memory when it lands: no copy of it but the arena's (a host copy,
/// a widened view, a tiled copy), no tracker of its pages other than a host
/// copy's (a texture's staging, a descriptor heap's), and no bottom-of-pipe
/// write or read-back of a flight into it. The arena maps the new tiles for
/// the next submission handed to the GPU (`crate::direct::take`); the work
/// in the air reads the old ones.
#[cfg(windows)]
pub(crate) fn direct_only(batches: &[(u64, Vec<PageRange>)]) -> bool {
    direct_refusal(batches).is_none()
}

/// Why [`direct_only`] refuses a page mapping (it lands the flights in the
/// air first), in [`REFUSAL_NAMES`]' order; counted for the submit
/// worker's line ([`MAPPING_REFUSALS`]).
#[cfg(windows)]
#[derive(Clone, Copy)]
enum Refusal {
    /// No direct title memory, no host, or a mapping not noted as one.
    Off,
    NotDirect,
    ShownTwice,
    Aliased,
    Tracked,
    HostCopy,
    Widened,
    FlightWrites,
    /// It maps nothing (only skipped pages).
    Nothing,
}

#[cfg(windows)]
const REFUSAL_NAMES: [&str; 9] = [
    "not a direct mapping",
    "a page not in direct title memory",
    "a page shown twice",
    "a page shown at another address",
    "a texture's or heap's tracker over a page",
    "a host copy over a page",
    "a widened view over a page",
    "a flight in the air writing there at its landing",
    "nothing mapped",
];

/// Page mappings the submit worker landed the flights in the air for, by
/// [`Refusal`], since the last frame report.
#[cfg(windows)]
static MAPPING_REFUSALS: [AtomicU64; REFUSAL_NAMES.len()] =
    [const { AtomicU64::new(0) }; REFUSAL_NAMES.len()];

/// Of the mappings refused for a page shown twice, by what the flights in
/// the air may write ([`Host::flights_shared_footprint`]): none in the air,
/// some but none writing shared pages (a skip candidate), some that may.
#[cfg(windows)]
static SHOWN_TWICE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`MAPPING_REFUSALS`] per frame over `frames`, the reasons that had any,
/// cleared: "none" if no mapping landed the flights.
#[cfg(windows)]
pub(crate) fn take_mapping_refusals(frames: f64) -> String {
    let parts: Vec<String> = REFUSAL_NAMES
        .iter()
        .zip(
            MAPPING_REFUSALS
                .each_ref()
                .map(|a| a.swap(0, Ordering::Relaxed)),
        )
        .filter(|&(_, n)| n > 0)
        .map(|(why, n)| format!("{why} {:.1}", n as f64 / frames))
        .collect();
    let shown = SHOWN_TWICE.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let twice = if shown.iter().sum::<u64>() > 0 {
        format!(
            "; of the pages shown twice: no flight in the air {:.1}, flights none of which may write shared pages {:.1}, \
             some that may {:.1}",
            shown[0] as f64 / frames,
            shown[1] as f64 / frames,
            shown[2] as f64 / frames
        )
    } else {
        String::new()
    };
    if parts.is_empty() {
        "none".into()
    } else {
        format!("{}{twice}", parts.join(", "))
    }
}

/// `TARPON_MAP_OVER_TEXTURES=1` (off by default): [`direct_only`] lets a
/// page mapping over direct title memory run with flights in the air when
/// only textures' staging trackers hold its pages; a descriptor heap's
/// tracker still lands them first. A texture's tracker writes nothing when
/// a flight lands: the mapping tells it its pages changed
/// (`watch::title_memory_remapped`, as every mapping does), the work in the
/// air reads the arena's old tiles and the uploads staged before it, and
/// what a landing does write on the CPU (bottom-of-pipe writes, read-backs)
/// [`Host::flights_land_into`](crate::host::Host::flights_land_into) still
/// refuses. Before, every mapping of streamed texture pages into the
/// title's tiled heap landed the flights first.
#[cfg(windows)]
pub(crate) fn map_over_textures() -> bool {
    #[cfg(test)]
    match TEST_MAP_OVER_TEXTURES.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_MAP_OVER_TEXTURES");
        if on {
            tracing::info!(
                "page mappings over direct memory that textures track run with flights in the air (TARPON_MAP_OVER_TEXTURES=1)"
            );
        }
        on
    })
}

/// Tests: [`map_over_textures`] (0 as the environment says, 1 off, 2 on).
#[cfg(all(windows, test))]
pub(crate) static TEST_MAP_OVER_TEXTURES: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

#[cfg(windows)]
thread_local! {
    /// `TARPON_LANDFIRST_WHY=1`: the pages [`direct_refusal`] last refused.
    static REFUSED_AT: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

/// [`direct_only`]'s answer with its reason: `None` if the mapping may run
/// with flights in the air.
#[cfg(windows)]
fn direct_refusal(batches: &[(u64, Vec<PageRange>)]) -> Option<Refusal> {
    if !crate::direct::active() {
        return Some(Refusal::Off);
    }
    let Some(host) = crate::host::host() else {
        return Some(Refusal::Off);
    };
    let mut any = false;
    for (destination, ranges) in batches {
        let mut at = *destination as usize;
        for r in ranges {
            let len = r.count as usize * PAGE as usize;
            // Skipped pages (3) keep what they show.
            if r.kind != 3 && len > 0 {
                let end = at.saturating_add(len);
                let refused = if !crate::direct::covers(at, len) {
                    Some(Refusal::NotDirect)
                } else if crate::direct::shares(at, len) {
                    Some(Refusal::ShownTwice)
                } else if crate::watch::aliased(at, len) {
                    Some(Refusal::Aliased)
                } else if if map_over_textures() {
                    crate::watch::tracked_by_heaps(at, len)
                } else {
                    crate::watch::tracked_by_others(at, len)
                } {
                    Some(Refusal::Tracked)
                } else if crate::shadow::over(at, end).iter().any(|s| !s.is_aliased()) {
                    Some(Refusal::HostCopy)
                } else if !crate::shadow::widened_in(at, end).is_empty() {
                    Some(Refusal::Widened)
                } else if host.flights_land_into(at, end) {
                    Some(Refusal::FlightWrites)
                } else {
                    None
                };
                if refused.is_some() {
                    if crate::landfirst::on() {
                        REFUSED_AT.with(|c| c.set(Some((at, end))));
                    }
                    return refused;
                }
                any = true;
            }
            at = at.saturating_add(len);
        }
    }
    (!any).then_some(Refusal::Nothing)
}

/// Tests: [`direct_only`] of one batch mapping `pages` pages at `at`.
#[cfg(all(windows, test))]
pub(crate) fn direct_only_for_test(at: u64, pages: u32) -> bool {
    direct_only(&[(
        at,
        vec![PageRange {
            kind: 0,
            start: 0,
            count: pages,
        }],
    )])
}

/// Page mappings over direct title memory not yet run ([`direct_only`]):
/// their actions' keys (their boxes' addresses), a token each action holds
/// (an action dropped unrun leaves a dead one, so a later box at its
/// address is not taken for it), and their batches.
#[cfg(windows)]
#[allow(clippy::type_complexity)]
static DIRECT_MAPPINGS: std::sync::Mutex<
    Vec<(
        usize,
        std::sync::Weak<std::sync::atomic::AtomicUsize>,
        std::sync::Arc<Vec<(u64, Vec<PageRange>)>>,
    )>,
> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
fn action_key(action: &Action) -> usize {
    (&raw const **action).cast::<()>() as usize
}

/// A page mapping's action over `batches`, holding `token`, about to be
/// pushed: its key.
#[cfg(windows)]
fn note_direct_mapping(
    action: &Action,
    token: &std::sync::Arc<std::sync::atomic::AtomicUsize>,
    batches: std::sync::Arc<Vec<(u64, Vec<PageRange>)>>,
) -> usize {
    let k = action_key(action);
    let mut m = DIRECT_MAPPINGS.lock().unwrap_or_else(|e| e.into_inner());
    m.retain(|(_, t, _)| t.strong_count() > 0);
    m.push((k, std::sync::Arc::downgrade(token), batches));
    k
}

/// The mapping with key `k` runs: forgotten. Whether it was noted.
#[cfg(windows)]
fn forget_direct_mapping(k: usize) -> bool {
    let mut m = DIRECT_MAPPINGS.lock().unwrap_or_else(|e| e.into_inner());
    m.iter()
        .position(|(x, _, _)| *x == k)
        .map(|i| m.swap_remove(i))
        .is_some()
}

/// Whether `action` is a queued page mapping, for the submit worker's parts
/// ([`WorkerPart::Mapping`]): known with direct title memory, which notes
/// every mapping it queues ([`queued_mapping`]); without it, counted with
/// the other actions.
#[cfg(windows)]
fn is_mapping(action: &Action) -> bool {
    if !crate::direct::active() {
        return false;
    }
    let k = action_key(action);
    DIRECT_MAPPINGS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|(x, t, _)| *x == k && t.strong_count() > 0)
}

/// `None` if `action` is a page mapping that may run without landing the
/// flights in the air now ([`direct_only`]), else why not.
#[cfg(windows)]
fn mapping_refusal(action: &Action) -> Option<Refusal> {
    if !crate::direct::active() {
        return Some(Refusal::Off);
    }
    let k = action_key(action);
    let batches = {
        let m = DIRECT_MAPPINGS.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_, _, b)) = m.iter().find(|(x, t, _)| *x == k && t.strong_count() > 0) else {
            return Some(Refusal::Off);
        };
        b.clone()
    };
    direct_refusal(&batches)
}

/// `TARPON_LANDFIRST_WHY=1`: the census line of a page mapping that lands the flights in the air first: the
/// reason it was refused, the pages (and what memory they are), and what the flights may write on shared pages.
#[cfg(windows)]
fn mapping_census_key(refusal: Option<Refusal>, shared: usize) -> crate::landfirst::Key {
    let name = refusal.map_or("none", |r| REFUSAL_NAMES[r as usize]);
    let at = REFUSED_AT.with(std::cell::Cell::take);
    crate::landfirst::Key {
        site: "queue.rs page mapping (submit worker)".to_owned(),
        reader: format!("the page mapping itself: {name}"),
        writer: match shared {
            0 => "no flight in the air".to_owned(),
            1 => "flights in the air, none of which may write shared pages".to_owned(),
            _ => "flights in the air that may write shared pages (or write there at their landing)".to_owned(),
        },
        region: at.map_or_else(String::new, |(a, b)| {
            format!("pages {a:#x}..{b:#x} ({}): {}", crate::landfirst::size((b - a) as u64), crate::landfirst::classify(a, b))
        }),
    }
}

/// Maps `batches` of `pool` (`pool_pages` pages) with `map`. One run is one
/// landing: with `TARPON_MAP_POOL` set, its churn per landing is the
/// deltas of the copies' counters over it ([`crate::churn::note_landing`]).
fn map_pages(
    map: crate::resource::PageMapper,
    batches: &[(u64, Vec<PageRange>)],
    pool: u64,
    pool_pages: u32,
) {
    let noting = crate::churn::churn_noting();
    let before = noting.then(crate::churn::churn_counts);
    let mut ok = true;
    for (destination, ranges) in batches {
        let mut at = *destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed")
        });
    }
    if let (Some(before), Some(after)) = (before, noting.then(crate::churn::churn_counts)) {
        let delta: [u64; crate::churn::KINDS] =
            std::array::from_fn(|i| after[i].saturating_sub(before[i]));
        crate::churn::note_landing(delta);
    }
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from Grand Theft Auto VI's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

/// All 38 slots of the console's queue (0x00-0x128). The last two,
/// `EnableLiveDebuggingX` 0x120 and `WaitX` 0x128, log and fail like any
/// other slot we have not written, instead of reading past the table.
const fn queue_table(newer: bool) -> [*const (); 38] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 38>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<38> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<38> = Table(queue_table(true));

#[cfg(test)]
mod tests {

    /// The trace counts a take's wait and hold at its site, and nothing
    /// with it off.
    #[cfg(windows)]
    #[test]
    fn the_trace_counts_a_takes_wait_and_hold_per_site() {
        super::TEST_TRACE.store(2, std::sync::atomic::Ordering::Release);
        let before = super::SITE_US[4]
            .each_ref()
            .map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed));
        {
            let mut hold = super::SiteHold::take(4);
            std::thread::sleep(std::time::Duration::from_millis(2));
            hold.acquired();
            std::thread::sleep(std::time::Duration::from_millis(3));
        }
        let [wait, held, n] = super::SITE_US[4]
            .each_ref()
            .map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed));
        assert_eq!(n, 1, "one take counted");
        assert!(wait >= 1_000, "the ask before the lock counted: {wait} us");
        assert!(held >= 2_000, "the hold counted: {held} us");
        let [b0, b1, b2] = before;
        super::SITE_US[4][0].store(b0, std::sync::atomic::Ordering::Relaxed);
        super::SITE_US[4][1].store(b1, std::sync::atomic::Ordering::Relaxed);
        super::SITE_US[4][2].store(b2, std::sync::atomic::Ordering::Relaxed);
        super::TEST_TRACE.store(0, std::sync::atomic::Ordering::Release);
    }

    #[cfg(windows)]
    #[test]
    fn the_trace_off_notes_nothing() {
        super::TEST_TRACE.store(1, std::sync::atomic::Ordering::Release);
        let before = super::SITE_US[5]
            .each_ref()
            .map(|a| a.load(std::sync::atomic::Ordering::Relaxed));
        drop(super::SiteHold::take(5));
        let after = super::SITE_US[5]
            .each_ref()
            .map(|a| a.load(std::sync::atomic::Ordering::Relaxed));
        assert_eq!(before, after, "nothing counted with the trace off");
        super::TEST_TRACE.store(0, std::sync::atomic::Ordering::Release);
    }

    /// The title's gap runs from a present returning to its next submission,
    /// once a present: later submissions add nothing.
    #[cfg(windows)]
    #[test]
    fn the_title_gap_runs_from_a_present_to_the_next_submission() {
        let before = super::TITLE_GAP
            .each_ref()
            .map(|a| a.load(std::sync::atomic::Ordering::Relaxed));
        drop(super::PresentReturning);
        std::thread::sleep(std::time::Duration::from_millis(5));
        super::title_submits();
        super::title_submits();
        let after = super::TITLE_GAP
            .each_ref()
            .map(|a| a.load(std::sync::atomic::Ordering::Relaxed));
        // Other tests present and submit too, and the frame report takes the
        // counts: only what this one adds at least is checked.
        assert!(after[2] > before[2] || after[2] >= 1, "a frame measured");
        assert!(
            after[0] >= before[0] + 5_000 || after[0] >= 5_000,
            "{} then {} us",
            before[0],
            after[0]
        );
    }
    use super::*;
    use crate::object::slot;

    /// Both queue tables reach the console's last slot: `EnableLiveDebuggingX`
    /// 0x120 and `WaitX` 0x128 fail as unwritten slots do instead of
    /// jumping through what follows the table.
    #[test]
    fn queue_tables_cover_every_console_slot() {
        for table in [&FUNCTIONS, &NEWER_FUNCTIONS] {
            assert_eq!(table.0.len(), 38);
            for offset in [0x120, 0x128] {
                // SAFETY: an unwritten slot holds `object::missing`, which
                // takes no arguments.
                let f: extern "system" fn() -> HRESULT =
                    unsafe { std::mem::transmute(table.0[offset / 8]) };
                assert_eq!(f(), object::E_NOTIMPL, "{offset:#x}");
            }
        }
    }

    /// A lock another thread holds is waited for, and the wait is counted
    /// in microseconds; a free lock adds next to nothing.
    #[test]
    fn a_timed_lock_counts_its_wait() {
        let lock = std::sync::Mutex::new(());
        let waited = AtomicU64::new(0);
        drop(lock_timed(&lock, &waited));
        assert!(waited.load(Ordering::Relaxed) < 5_000, "a free lock");
        let (taken, take) = std::sync::mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| {
                let _held = lock.lock().unwrap();
                taken.send(()).unwrap();
                std::thread::sleep(std::time::Duration::from_millis(30));
            });
            take.recv().unwrap();
            let before = waited.load(Ordering::Relaxed);
            drop(lock_timed(&lock, &waited));
            let counted = waited.load(Ordering::Relaxed) - before;
            assert!(
                counted >= 20_000,
                "waited {counted} us for a lock held 30 ms"
            );
        });
    }

    /// Which plane gets shown: the one `TARPON_PRESENT_PLANE` names when
    /// it names one, else the alternate or first available resource.
    #[test]
    fn the_first_plane_is_shown_unless_one_is_named() {
        let choose = |want, sources: &[Option<u32>], alternate| {
            pick_plane(want, sources.len(), alternate, |i| sources[i])
        };
        let scene_and_ui = [Some(2), Some(4)];
        assert_eq!(choose(None, &scene_and_ui, false), (0, Some(2)));
        assert_eq!(choose(Some(1), &scene_and_ui, false), (1, Some(4)));
        assert_eq!(choose(Some(5), &scene_and_ui, false), (0, Some(2)));
        assert_eq!(choose(None, &[None, Some(4)], false), (1, Some(4)));
        assert_eq!(choose(None, &[Some(4)], false), (0, Some(4)));
        assert_eq!(choose(None, &[None, None], false), (0, None));
        assert_eq!(choose(None, &[], false), (0, None));
        assert_eq!(choose(None, &scene_and_ui, true), (1, Some(4)));
        assert_eq!(choose(Some(0), &scene_and_ui, true), (0, Some(2)));

        let mut calls = Vec::new();
        let fallback = pick_plane(None, 2, true, |i| {
            calls.push(i);
            [Some(2), None][i]
        });
        assert_eq!(fallback, (0, Some(2)));
        assert_eq!(calls, [1, 0]);
        assert_eq!(choose(Some(1), &[Some(2), None], true), (1, None));
    }

    /// Two planes 64 bytes apart (as a longer plane description would
    /// place them), each listing one of our textures, are both found; a
    /// list naming something else is not taken for a plane. This reads
    /// title memory through the host, so it runs where a host exists.
    #[cfg(windows)]
    #[test]
    fn planes_after_the_first_are_found_by_their_stride() {
        let texture = || {
            let layout = std::alloc::Layout::from_size_align(1 << 16, 1 << 16).unwrap();
            // SAFETY: a non-zero size; leaked, as title memory outlives a test.
            let address = unsafe { std::alloc::alloc_zeroed(layout) } as u64;
            let words: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 1 | 1 << 16, 28, 1, 0, 0x105, 0, 0];
            let iid = guid(
                0x696442be,
                0xa72e,
                0x4059,
                [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
            );
            let mut out = std::ptr::null();
            let made = crate::resource::create_at_address(
                std::ptr::null(),
                address,
                words.as_ptr().cast(),
                0,
                std::ptr::null(),
                &iid,
                &mut out,
            );
            assert_eq!(made, S_OK);
            out
        };
        let (a, b) = (texture(), texture());
        let (list_a, list_b) = (Box::new([a]), Box::new([b]));
        let mut planes = [0u64; 16];
        planes[0] = 7;
        planes[1] = 1;
        planes[2] = list_a.as_ptr() as u64;
        planes[8] = 7;
        planes[9] = 1;
        planes[10] = list_b.as_ptr() as u64;
        let found = plane_resources(2, planes.as_ptr().cast());
        assert_eq!(found, (vec![vec![a], vec![b]], false));
        // The second plane names a list of something that is not ours.
        let bogus = Box::new([planes.as_ptr() as This]);
        planes[10] = bogus.as_ptr() as u64;
        assert_eq!(
            plane_resources(2, planes.as_ptr().cast()),
            (vec![vec![a]], false)
        );
    }

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        // Signals complete at once only without `TARPON_ASYNC_SUBMIT` and
        // `TARPON_FLIGHT1`: the mode lock keeps a test that switches them on
        // from running meanwhile.
        #[cfg(windows)]
        let _mode = crate::host::ModeGuard::new(false, false);
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// Grand Theft Auto VI's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }
}
