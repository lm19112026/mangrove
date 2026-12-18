//! Wait-Before-Prep Flight-1 GPU overlap (`TARPON_FLIGHT1=1`) and opt-in
//! async submission mode (`TARPON_ASYNC_SUBMIT=1`).
//!
//! At most one GPU submission (`InFlight`) is in flight at a time. While the
//! host GPU executes Flight N, the title's CPU threads immediately return from
//! submission and record Flight N+1 into fresh `HostList`s (`list::restart`
//! sees `Arc::strong_count > 1` and splits off spare lists). Before Flight N+1
//! touches any shared CPU/GPU state (`evict_unused`, `sync_heaps`,
//! `bindless::uploads` / `texture::recycle`, `Shadow::update`, `Mark::arm`),
//! `finish_flight_locked` waits for Flight N's fence, checks its `Mark`,
//! releases worker staging (`Uploads::release_worker`), copies back GPU writes,
//! lands texture readbacks, runs `after` closures and bottom-of-pipe writes,
//! returns the upload list, recycles its `HostList`s, and delivers any attached
//! title fence signals.
//!
//! A background `tarpon-flight` thread waits on `flight_event` without
//! holding `HELD` or `Host::submitted`, then acquires `Host::submitted` to
//! land the completed flight so fence waiters and BoP pollers wake promptly
//! even when the title submits no further work.
//!
//! `TARPON_LAUNCH_HELD=1` (`super::held`): a flight whose shaders mark their
//! writes, prepared behind flights in the air, is launched held instead of
//! landing them first: `tarpon-launch` begins a hold of our D3D12 and gives
//! it the lists, encoded now and committed on the release. Whichever thread
//! lands the last flight ahead arms it and releases it right after that
//! landing ([`Host::release_held_front`]); nothing waits for a held flight's
//! fence before that.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use super::calls::{LeftOut, Path};
use super::{Batch, Holding, Host, HostList, Mark};
use crate::object::This;

pub(crate) mod cpu_reads;
pub(crate) mod ledger;
pub(crate) mod split;
pub(crate) mod gpustage_census;
pub(crate) mod staging_behind;
pub(crate) mod sync_lands;

/// Whether asynchronous submission launching (`ExecuteCommandLists` + `Signal`
/// on the dedicated `tarpon-launch` worker thread) is enabled (`TARPON_ASYNC_LAUNCH=1`).
pub(crate) fn async_launch_enabled() -> bool {
    #[cfg(test)]
    match TEST_ASYNC_LAUNCH.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_ASYNC_LAUNCH");
        if on {
            tracing::info!(
                "async command-list launch enabled (TARPON_ASYNC_LAUNCH=1): overlapping ExecuteCommandLists with next prepare"
            );
        }
        on
    })
}

/// Tests: 0 as the environment says, 1 off, 2 on.
#[cfg(test)]
pub(crate) static TEST_ASYNC_LAUNCH: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Whether a flight cut over both host queues (`split`, `TARPON_ASYNC_QUEUE`)
/// is launched on `tarpon-launch` too (`TARPON_SPLIT_ASYNC_LAUNCH=1`, off by
/// default; needs `TARPON_ASYNC_LAUNCH=1`): the submit worker works out the
/// plan (its fence values are taken in flight order there) and goes on with
/// the next preparation while `tarpon-launch` runs the plan's calls
/// (`ExecuteCommandLists` on both queues, the hand-offs between them), in
/// the order the jobs were queued.
pub(crate) fn split_async_launch_enabled() -> bool {
    #[cfg(test)]
    match TEST_SPLIT_ASYNC_LAUNCH.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static SW: crate::ab::Switch = crate::ab::Switch::new("TARPON_SPLIT_ASYNC_LAUNCH");
    SW.on()
}

/// Tests: 0 as the environment says, 1 off, 2 on.
#[cfg(test)]
pub(crate) static TEST_SPLIT_ASYNC_LAUNCH: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// A cut flight's plan, handed to `tarpon-launch`.
struct SendPlan(split::Plan);

// SAFETY: as [`SendLists`]: closed command lists kept alive by
// `InFlight.segments` until the flight has landed, run in queue order by
// `tarpon-launch`.
unsafe impl Send for SendPlan {}

struct SendLists(Vec<Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList>>);

// SAFETY: Closed D3D12 command lists kept alive by `InFlight.segments` until
// after the GPU fence completes in `land()`, processed sequentially by `tarpon-launch`.
unsafe impl Send for SendLists {}

struct LaunchJob {
    fence_value: u64,
    queue_fence_value: u64,
    is_async: bool,
    writes_shared_direct: bool,
    lists: SendLists,
    launch_seq: u64,
    /// `TARPON_EARLY_PUMP=1`: the flights in the air this flight was taken
    /// for; the queue waits on their fence values at its head, on the GPU,
    /// before its lists run.
    waits: Vec<crate::hold::InAir>,
    /// `TARPON_LAUNCH_HELD=1`: launched held behind the flights ahead
    /// (`super::held`): the hold begins first, and the lists and their
    /// signal are held behind it until the release.
    held: Option<Arc<super::held::HeldLaunch>>,
    /// `TARPON_FLIGHTS_OVERLAP=1`: the flight value whose landing the
    /// queue waits for on the GPU before its lists (`super::overlap`).
    landed_wait: Option<u64>,
    /// `TARPON_STAGE_WAIT_OWN_LANE=1`: `landed_wait` is taken on lane 0
    /// alone (`TarponQueueWaitCpuOwnLane`): the launch raises the lane-1
    /// gate ([`submit_launch`]).
    own_lane_wait: bool,
    /// `TARPON_SPLIT_ASYNC_LAUNCH=1`: the flight is cut over both host
    /// queues: `lists` is empty and the plan's steps are run in its place.
    plan: Option<SendPlan>,
    /// `TARPON_PARK_HELD=1`: encoded now under a hold, released by the
    /// landing it waits for (`super::parkheld`).
    park: Option<Arc<super::parkheld::ParkHold>>,
}

impl LaunchJob {
    /// Whether the job commits to lane 1 (the second Metal queue), or
    /// orders it behind a landing: a flight on the second host queue, a cut
    /// one (its second queue), or one whose GPU wait for a landing holds
    /// every lane (`lane_wide_wait`) and not lane 0 alone.
    fn commits_to_lane1(&self) -> bool {
        self.is_async || self.plan.is_some() || (self.landed_wait.is_some() && !self.own_lane_wait)
    }
}

/// `TARPON_STAGE_WAIT_OWN_LANE=1`: the highest landing a launch waits for on
/// lane 0 alone. Until it is signalled, nothing but that landing's staging
/// copies may be committed to lane 1 (they are what the landing waits for,
/// and lane 0's work stands behind that wait): the launches that would
/// commit to lane 1 park ([`submit_launch`]). Raised, under `PARKED`, when
/// such a launch is enqueued, which is before it or anything behind it is
/// committed.
static LANE1_GATE: AtomicU64 = AtomicU64::new(0);

/// Whether a landing the lane-1 gate stands for is signalled.
fn lane1_gate_open(gate: u64) -> bool {
    super::overlap::signalled_value() >= gate
}

static LAUNCH_QUEUE: Mutex<VecDeque<LaunchJob>> = Mutex::new(VecDeque::new());
static LAUNCH_WORK: Condvar = Condvar::new();
static LAUNCH_DONE_LOCK: Mutex<()> = Mutex::new(());
static LAUNCH_DONE: Condvar = Condvar::new();
static ENQUEUED_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static LAUNCHED_FENCE: AtomicU64 = AtomicU64::new(0);
static LAUNCHED_COUNT: AtomicU64 = AtomicU64::new(0);
static ACTIVE_LAUNCH_SEQ: AtomicU64 = AtomicU64::new(0);
static ACTIVE_HEAD_TARGET: AtomicU64 = AtomicU64::new(0);

type HeadDrainedFn = unsafe extern "system" fn() -> u64;

fn head_drained_fn() -> Option<HeadDrainedFn> {
    static FN: OnceLock<Option<HeadDrainedFn>> = OnceLock::new();
    *FN.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: `d3d12.dll` is already loaded once the host device exists.
        let module = unsafe { GetModuleHandleA(c"d3d12.dll".as_ptr().cast()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: valid module and NUL-terminated export name.
        let sym = unsafe { GetProcAddress(module, c"TarponHeadDrained".as_ptr().cast()) }?;
        // SAFETY: exact `TarponHeadDrained` ABI (`extern "system" fn() -> u64`).
        Some(unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, HeadDrainedFn>(sym)
        })
    })
}

/// A launch job that waits for a landing before it is enqueued
/// (`TARPON_LANDED_CPU_WAIT=1`), and since when.
struct Parked {
    /// `None` once given to the launch worker as a held flight (`park`).
    job: Option<LaunchJob>,
    fence_value: u64,
    park: Option<Arc<super::parkheld::ParkHold>>,
    wait_for: Option<u64>,
    /// `TARPON_STAGE_WAIT_OWN_LANE=1`: the lane-1 gate the job waits for
    /// (its landing's fence signalled, not only recorded).
    gate: Option<u64>,
    since: std::time::Instant,
}

/// The jobs not enqueued yet, oldest first. A job waits here for the landing
/// of `wait_for` instead of on the launch worker: the worker stays free, and
/// to everyone who counts launches (`wait_until_head_drained`,
/// `wait_all_launched`) the job does not exist until its landing is done,
/// exactly as if the flight had landed its predecessor first and been
/// prepared after it. Jobs behind a parked one park too (launches keep their
/// order). Taken before `LAUNCH_QUEUE`.
static PARKED: Mutex<VecDeque<Parked>> = Mutex::new(VecDeque::new());

/// Enqueues `job` for the launch worker, or parks it until the landing of
/// `wait_for` is signalled (a landing releases it, [`release_parked`]).
fn submit_launch(job: LaunchJob, wait_for: Option<u64>) {
    // `TARPON_RT_PREENCODE=1`: the flight's ray-tracing pieces are encoded
    // ahead on a pool thread, in the order flights are asked (which is the
    // order they launch in, parked or not). A cut flight (`plan`) and the
    // second queue's are left to encode in place.
    if !job.is_async && job.plan.is_none() {
        // `TARPON_RT_PREENCODE_PROBE=1` (counting only): the pieces' inputs at the first ask point.
        crate::external::rt_probe_ask(&job.lists.0, 0);
        crate::external::note_launch_lists(&job.lists.0);
        crate::external::note_launch_asked(crate::external::rt_preencode_ask(&job.lists.0));
    }
    let mut parked = PARKED.lock().unwrap_or_else(|e| e.into_inner());
    // A launch that waits for its landing on lane 0 alone raises the gate
    // first, as soon as it is enqueued: whatever is enqueued after it sees
    // the gate (it is the first thing under this lock that does).
    if job.own_lane_wait
        && let Some(v) = job.landed_wait
    {
        LANE1_GATE.fetch_max(v, Ordering::AcqRel);
    }
    let gate = job
        .commits_to_lane1()
        .then(|| LANE1_GATE.load(Ordering::Acquire))
        .filter(|&g| g != 0);
    if !must_park(
        parked.is_empty(),
        wait_for,
        super::overlap::landed_value(),
        gate,
        super::overlap::signalled_value(),
    ) {
        push_launch(job);
        return;
    }
    let gated = gate.is_some_and(|g| !lane1_gate_open(g));
    super::overlap::add(
        if wait_for.is_some_and(|v| super::overlap::landed_value() < v) {
            super::overlap::Count::Parked
        } else {
            super::overlap::Count::HeldBehind
        },
        1,
    );
    if gated {
        super::overlap::add(super::overlap::Count::OwnLaneGated, 1);
    }
    let fence_value = job.fence_value;
    let mut job = job;
    let mut park = None;
    // `TARPON_PARK_HELD=1`: the first parked job is encoded now, held; its
    // commit waits for the landing (under the `PARKED` lock, so a landing
    // that comes next finds the entry: `release_parked` takes it too).
    if let Some(wait) = wait_for
        && super::parkheld::enabled()
        && super::overlap::landed_value() < wait
    {
        match super::parkheld::eligible(
            waits_block(&job),
            job.plan.is_some(),
            job.is_async,
            gate.is_some(),
            parked.is_empty(),
            HELD_IN_AIR.load(Ordering::Acquire),
        ) {
            Some(why) => super::parkheld::note(why),
            None => {
                let ph = super::parkheld::ParkHold::with_waits(
                    job.fence_value,
                    job.is_async,
                    job.waits.clone(),
                    wait,
                );
                job.park = Some(ph.clone());
                park = Some(ph);
            }
        }
    }
    let kept = if park.is_some() {
        push_launch(job);
        None
    } else {
        Some(job)
    };
    parked.push_back(Parked {
        job: kept,
        fence_value,
        park,
        wait_for,
        gate: gate.filter(|&g| !lane1_gate_open(g)),
        since: std::time::Instant::now(),
    });
    start_parked_watch();
}

/// Whether a job waiting for the landing of `wait_for` parks, with the
/// landed value `landed` and nothing (or something) parked before it.
/// `gate`: the lane-1 gate a job that commits to lane 1 waits for, with the
/// value the landing fence was signalled to (`signalled`).
fn must_park(
    parked_empty: bool,
    wait_for: Option<u64>,
    landed: u64,
    gate: Option<u64>,
    signalled: u64,
) -> bool {
    !parked_empty
        || wait_for.is_some_and(|v| landed < v)
        || gate.is_some_and(|g| signalled < g)
}

fn push_launch(mut job: LaunchJob) {
    // `TARPON_RT_PREENCODE_PROBE=1` (counting only): the pieces' inputs at the second ask point, as the job
    // is let go after the landing it waited for (a job that did not wait gets both at once).
    if !job.is_async && job.plan.is_none() {
        crate::external::rt_probe_ask(&job.lists.0, 1);
    }
    ensure_launch_worker();
    job.launch_seq = ENQUEUED_LAUNCHES.fetch_add(1, Ordering::AcqRel) + 1;
    LAUNCH_QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back(job);
    LAUNCH_WORK.notify_one();
}

/// After a landing was signalled: the parked jobs whose landing is done go
/// to the launch worker, in order; a held one (`TARPON_PARK_HELD=1`) is
/// released, outside `PARKED` (the release calls into our D3D12).
pub(crate) fn release_parked() {
    let mut holds: Vec<Arc<super::parkheld::ParkHold>> = Vec::new();
    {
        let mut parked = PARKED.lock().unwrap_or_else(|e| e.into_inner());
        while parked.front().is_some_and(|p| {
            p.wait_for.is_none_or(|v| super::overlap::landed_value() >= v)
                && p.gate.is_none_or(lane1_gate_open)
        }) {
            if let Some(p) = parked.pop_front() {
                super::overlap::add(
                    super::overlap::Count::ParkedUs,
                    p.since.elapsed().as_micros() as u64,
                );
                match (p.park, p.job) {
                    (Some(ph), _) => holds.push(ph),
                    (None, Some(job)) => push_launch(job),
                    (None, None) => {}
                }
            }
        }
    }
    for ph in &holds {
        super::parkheld::release(ph);
    }
    // The flight behind it, still waiting, is encoded now as well: its hold
    // begins once the one before is released (above).
    if !holds.is_empty() {
        hold_next_parked();
    }
}

/// Tests: the watchdog's release of every parked hold (what the tarpon-gpu
/// park watchdog does after 2 s); how many were released.
#[cfg(test)]
pub(crate) fn recover_parked_for_test() -> usize {
    let holds: Vec<_> = PARKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(|p| p.park.clone())
        .collect();
    holds
        .iter()
        .filter(|ph| super::parkheld::release_recover(ph) == super::parkheld::Released::Done)
        .count()
}

/// Whether the early-pump waits of `job` stop it from being held
/// ([`super::parkheld::waits_block`]).
fn waits_block(job: &LaunchJob) -> bool {
    !job.waits.is_empty()
        && super::parkheld::waits_block(
            job.is_async,
            &job.waits,
            // Not `host().async_queue()`: it makes the queue on first ask.
            crate::host::async_compute_enabled(),
        )
}

/// `TARPON_PARK_HELD=1`: the first parked job, still plain and waiting for
/// its landing, is given to the launch worker held.
fn hold_next_parked() {
    if !super::parkheld::enabled() {
        return;
    }
    let mut parked = PARKED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(front) = parked.front_mut() else { return };
    let Some(wait) = front.wait_for else { return };
    if front.park.is_some()
        || front.gate.is_some()
        || super::overlap::landed_value() >= wait
    {
        return;
    }
    let Some(job) = front.job.as_ref() else { return };
    if let Some(why) = super::parkheld::eligible(
        waits_block(job),
        job.plan.is_some(),
        job.is_async,
        false,
        true,
        HELD_IN_AIR.load(Ordering::Acquire),
    ) {
        super::parkheld::note(why);
        return;
    }
    let mut job = front.job.take().expect("checked");
    let ph = super::parkheld::ParkHold::with_waits(job.fence_value, job.is_async, job.waits.clone(), wait);
    job.park = Some(ph.clone());
    front.park = Some(ph);
    push_launch(job);
}

/// How long a job may stay parked before it is let go (an error: a landing
/// that never came; nothing in a normal run).
const PARKED_LIMIT: std::time::Duration = std::time::Duration::from_secs(3);

fn start_parked_watch() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("tarpon-parked-watch".into())
            .spawn(|| {
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(250));
                    // (held, recovered already, value): a held entry is released
                    // by its own watchdog after 2 s; a plain one, or a held one
                    // the landing of which still did not come, at 3 s.
                    let stuck = PARKED
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .front()
                        .filter(|p| {
                            p.since.elapsed()
                                >= if p.park.as_ref().is_some_and(|ph| !ph.recovered()) {
                                    super::parkheld::LIMIT
                                } else {
                                    PARKED_LIMIT
                                }
                        })
                        .map(|p| (p.park.clone(), p.wait_for.or(p.gate)));
                    if let Some((Some(ph), landing)) = &stuck
                        && !ph.recovered()
                    {
                        // A hold that waited over 2 s: told with every
                        // thread's marks and stacks (and the hold's details),
                        // then released by itself, in exact order: what other
                        // queues sent meanwhile (the landing's staging copies)
                        // first, the held flight after. The landing is not
                        // let go: it completes once its copies are committed.
                        super::parkheld::note_watchdog();
                        tracing::warn!(
                            landing = ?landing,
                            "TARPON_PARK_HELD: a held flight waited over 2 s for its landing: \
                             its hold was released by the watchdog (a bug)"
                        );
                        crate::hang::dump(super::parkheld::LIMIT);
                        super::parkheld::release_recover(ph);
                        continue;
                    }
                    let stuck = stuck.and_then(|(_, v)| v);
                    if let Some(v) = stuck {
                        super::overlap::let_go(v);
                        release_parked();
                    }
                }
            });
    });
}

type WaitHeadFn = unsafe extern "system" fn(u64, u64) -> u64;

fn wait_head_fn() -> Option<WaitHeadFn> {
    static FN: OnceLock<Option<WaitHeadFn>> = OnceLock::new();
    *FN.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: `d3d12.dll` is already loaded once the host device exists.
        let module = unsafe { GetModuleHandleA(c"d3d12.dll".as_ptr().cast()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: valid module and NUL-terminated export name.
        let sym = unsafe { GetProcAddress(module, c"TarponWaitHeadDrained".as_ptr().cast()) }?;
        // SAFETY: exact `TarponWaitHeadDrained` ABI.
        Some(unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, WaitHeadFn>(sym)
        })
    })
}

/// `TARPON_HEAD_DRAIN_CONDVAR=1` (off by default): the head-drain wait sleeps
/// on a condvar in `tarpon-d3d12` instead of spinning on `yield_now`.
fn head_drain_condvar() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_HEAD_DRAIN_CONDVAR"))
}

fn ensure_launch_worker() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("tarpon-launch".into())
            .spawn(|| {
                let Some(host) = super::host() else {
                    return;
                };
                loop {
                    let mut job = {
                        let mut q = LAUNCH_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                        let idle = super::launchwaits::time(super::launchwaits::Site::LaunchIdle);
                        while q.is_empty() {
                            q = LAUNCH_WORK.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                        drop(idle);
                        q.pop_front().expect("non-empty queue")
                    };
                    let queue = if job.is_async {
                        host.async_queue().unwrap_or_else(|| host.queue())
                    } else {
                        host.queue()
                    };
                    // `TARPON_PARK_HELD=1`: a parked flight is encoded now under a
                    // hold of its own; the landing it waits for releases it
                    // (`super::parkheld`).
                    let park = job.park.take();
                    let park_held = park.as_ref().is_some_and(|ph| {
                        match ph.begin(
                            || super::parkheld::d3d12_begin(&queue),
                            || {
                                let _ = super::parkheld::release_on_host(ph, false);
                            },
                        ) {
                            super::parkheld::Began::Held => true,
                            super::parkheld::Began::Late => false,
                            super::parkheld::Began::Refused => {
                                // Plain: given to the queue once its landing is done.
                                ph.wait_released();
                                false
                            }
                        }
                    });
                    // `TARPON_LAUNCH_HELD=1`: the hold begins first (no lists, at
                    // once), so the lists and their signal below are held.
                    let refused = job.held.as_ref().is_some_and(|held| {
                        let holding = begin_hold(&queue);
                        if !holding {
                            super::held::add(super::held::Count::Refused, 1);
                        }
                        held.begun(holding);
                        !holding
                    });
                    // `ExecuteCommandLists` calls the job makes (each drains
                    // its own head): one, or a cut flight's plan's.
                    let calls = job.plan.as_ref().map_or(1, |p| {
                        p.0.ops
                            .iter()
                            .filter(|op| matches!(op, split::Op::Main(_) | split::Op::Side(_)))
                            .count()
                            .max(1) as u64
                    });
                    let head_target = head_drained_fn()
                        .map_or(0, |f| {
                            // SAFETY: zero-arg atomic read exported by `tarpon-d3d12`.
                            let drained = unsafe { f() };
                            // Refused, it waits for the release below: its
                            // head is not waited for (held launches have heaps
                            // written in place, so its head drains nothing).
                            if refused { drained } else { drained.saturating_add(calls) }
                        });
                    ACTIVE_HEAD_TARGET.store(head_target, Ordering::Release);
                    ACTIVE_LAUNCH_SEQ.store(job.launch_seq, Ordering::Release);
                    {
                        let _g = LAUNCH_DONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                        LAUNCH_DONE.notify_all();
                    }
                    // Refused: given to the queue once the flights ahead
                    // landed and it was armed (slower, as exact).
                    if refused && let Some(held) = &job.held {
                        let _t = super::launchwaits::time(super::launchwaits::Site::HeldRelease);
                        held.wait_released();
                    }

                    let fence = if job.is_async {
                        host.async_fence().unwrap_or(&host.fence)
                    } else {
                        &host.fence
                    };
                    // A held flight's arena mappings and copies run at its
                    // release, in their old place ahead of it.
                    if !park_held {
                        crate::direct::launching(&queue, job.fence_value);
                    }
                    crate::direct::launched(job.fence_value, job.writes_shared_direct);
                    // SAFETY: closed lists, owned fences and events stay alive for process lifetime.
                    unsafe {
                        // `TARPON_EARLY_PUMP=1`: the flights in the air this
                        // flight was taken for, waited for at its head, on the
                        // GPU. A wait on the queue's own fence is submission
                        // order; on the other queue's fence it holds this
                        // queue until that flight lands.
                        // A held flight's waits were issued at its release.
                        let waits_done = park_held || park.as_ref().is_some_and(|ph| ph.waits_issued());
                        for wait in job.waits.iter().filter(|_| !waits_done) {
                            let wait_fence = if wait.is_async {
                                host.async_fence().unwrap_or(&host.fence)
                            } else {
                                &host.fence
                            };
                            if let Err(e) = queue.Wait(wait_fence, wait.queue_fence_value) {
                                tracing::warn!(error = %e, "early-pump fence wait failed");
                            }
                        }
                        // `TARPON_FLIGHTS_OVERLAP=1`: behind the landing of
                        // a flight whose bottom-of-pipe writes it may read in
                        // place, on the GPU.
                        if let Some(v) = job.landed_wait {
                            let _t = super::launchwaits::time(super::launchwaits::Site::QueueWait);
                            super::overlap::gpu_wait_on(host, &queue, v, job.own_lane_wait);
                        }
                        let executing = super::launchwaits::time(super::launchwaits::Site::ExecuteLists);
                        let probe = crate::protect_probe::execute();
                        if let Some(plan) = &job.plan {
                            split::launch(host, &queue, &plan.0);
                        } else {
                            queue.ExecuteCommandLists(&job.lists.0);
                        }
                        drop(executing);
                        drop(probe);
                        let _signalling = super::launchwaits::time(super::launchwaits::Site::SignalAfter);
                        if let Err(e) = queue.Signal(fence, job.queue_fence_value).and_then(|()| {
                            fence.SetEventOnCompletion(job.queue_fence_value, host.event)?;
                            fence.SetEventOnCompletion(job.queue_fence_value, host.flight_event)
                        }) {
                            tracing::warn!(error = %e, "async host flight submission not signalled");
                        }
                    }

                    LAUNCHED_FENCE.fetch_max(job.fence_value, Ordering::AcqRel);
                    LAUNCHED_COUNT.store(job.launch_seq, Ordering::Release);
                    {
                        let _g = LAUNCH_DONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                        LAUNCH_DONE.notify_all();
                    }
                    // Encoded and signalled under its hold: if its landing
                    // came meanwhile, released now.
                    if park_held && let Some(ph) = &park {
                        ph.encoded(|| super::parkheld::release_on_host(ph, false));
                    }
                }
            });
    });
}

/// Begins the hold of a held launch on our D3D12 (`super::held::begin`);
/// false where it refused. A refusal turns held launches off from then on:
/// our D3D12 refuses for its settings (work waited for piece by piece, the
/// profile, the trace, one list at a time), which do not change.
fn begin_hold(queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue) -> bool {
    #[cfg(test)]
    if TEST_REFUSE_HOLD.load(Ordering::Acquire) {
        return false;
    }
    let holding = super::held::begin(queue);
    if !holding && !HOLDS_REFUSED.swap(true, Ordering::AcqRel) {
        tracing::warn!(
            "our D3D12 refused to hold a host flight: it is given to the queue once the flights ahead have landed, \
             and no flight is launched held from now on (TARPON_LAUNCH_HELD=1)"
        );
    }
    holding
}

/// Our D3D12 refused a hold: no flight is launched held from then on.
static HOLDS_REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tests: our D3D12's hold is taken as refused (`tarpon-launch` then waits
/// for the release).
#[cfg(test)]
pub(super) static TEST_REFUSE_HOLD: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// What the hang watchdog names (`crate::hang`, `TARPON_HANG_DUMP=1`).
static HANG_FINISHER_IDLE: crate::hang::Label =
    crate::hang::Label("tarpon-flight's wait for a flight in the air (idle)");
static HANG_FINISHER_GPU: crate::hang::Label =
    crate::hang::Label("tarpon-flight's wait for the host GPU to finish the oldest flight");
static HANG_LAUNCHED: crate::hang::Label =
    crate::hang::Label("a wait for tarpon-launch to hand a flight to the host queue");
static HANG_HEAD: crate::hang::Label =
    crate::hang::Label("a wait for our D3D12 to drain the head of the launch in progress");
static HANG_LAND: crate::hang::Label = crate::hang::Label("a flight's landing");
/// `Host::submitted`, as the hang watchdog names it.
pub(super) static HANG_SUBMITTED: crate::hang::Label =
    crate::hang::Label("Host::submitted (one submission at a time, its landings too)");
/// `Host::land`, as the hang watchdog names it (step 1a.4).
static HANG_LAND_LOCK: crate::hang::Label = crate::hang::Label(
    "Host::land (one landing at a time; a holder of Host::submitted waits for one under way)",
);

thread_local! {
    /// This thread holds `Host::land` ([`LandHeld`]): a landing path it
    /// enters again from inside a landing (a spec preparation's landing
    /// that lands ahead again, as before the lock) does not take it twice.
    static HOLDS_LAND: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread holds `Host::land` (step 1b's gate does not wait on
/// such a thread: the landing it would wait for may need the lock).
pub(super) fn holds_land() -> bool {
    HOLDS_LAND.with(std::cell::Cell::get)
}

/// `Host::land` held by this thread (or by an outer frame of it).
pub(super) struct LandHeld<'a> {
    _guard: Option<crate::hang::Locked<'a, ()>>,
}

impl Drop for LandHeld<'_> {
    fn drop(&mut self) {
        if self._guard.is_some() {
            HOLDS_LAND.with(|h| h.set(false));
        }
    }
}

/// The launch worker's and flights' state for the hang watchdog
/// (`crate::hang`), read without waiting for a lock.
pub(crate) fn flight_hang_state() -> String {
    format!(
        "launches: enqueued {}, launched {} (fence {}), active {}",
        ENQUEUED_LAUNCHES.load(Ordering::Acquire),
        LAUNCHED_COUNT.load(Ordering::Acquire),
        LAUNCHED_FENCE.load(Ordering::Acquire),
        ACTIVE_LAUNCH_SEQ.load(Ordering::Acquire),
    )
}

impl Host {
    /// `Host::submitted` and the flights in the air for the hang watchdog,
    /// read without waiting for a lock.
    pub(crate) fn hang_state(&self) -> String {
        let submitted =
            crate::hang::try_state(&self.submitted, "Host::submitted", |s| format!("{s} begun"));
        let flight = crate::hang::try_state(&self.flight, "the flight state", |f| {
            format!(
                "{} in the air (fences {:?}), landing {}",
                f.flights.len(),
                f.flights.iter().map(|f| f.fence_value).collect::<Vec<_>>(),
                f.landing
            )
        });
        format!(
            "host: {submitted}; {flight}; submissions done {}",
            super::SUBMISSIONS_DONE.load(Ordering::Acquire)
        )
    }
}

/// Flights in the air launched held and not yet released (one at a time):
/// a landing looks for one only then.
static HELD_IN_AIR: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread is `tarpon-flight` (who released a held flight, for the
    /// frame report).
    static FINISHER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether `fence_value` has completed `ExecuteCommandLists` and `Signal`
/// ([`wait_until_launched`] without the wait).
fn launched(fence_value: u64) -> bool {
    !async_launch_enabled()
        || LAUNCHED_FENCE.load(Ordering::Acquire) >= fence_value
        || LAUNCHED_COUNT.load(Ordering::Acquire) >= ENQUEUED_LAUNCHES.load(Ordering::Acquire)
}

/// Blocks until `fence_value` has completed `ExecuteCommandLists` and `Signal`.
pub(crate) fn wait_until_launched(fence_value: u64) {
    if !async_launch_enabled() || LAUNCHED_FENCE.load(Ordering::Acquire) >= fence_value {
        return;
    }
    // A job parked for a landing (`TARPON_LANDED_CPU_WAIT=1`) is not counted
    // as enqueued yet: wait for it to be released first (its landing, done
    // by another thread, releases it).
    while PARKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|p| p.fence_value <= fence_value)
    {
        std::thread::sleep(std::time::Duration::from_micros(100));
    }
    if LAUNCHED_COUNT.load(Ordering::Acquire) >= ENQUEUED_LAUNCHES.load(Ordering::Acquire) {
        return;
    }
    let _waits = crate::hang::within(&HANG_LAUNCHED);
    let mut g = LAUNCH_DONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    while LAUNCHED_FENCE.load(Ordering::Acquire) < fence_value
        && LAUNCHED_COUNT.load(Ordering::Acquire) < ENQUEUED_LAUNCHES.load(Ordering::Acquire)
    {
        g = LAUNCH_DONE.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}

/// Blocks until all queued asynchronous launches have finished `ExecuteCommandLists`
/// and `Signal`.
pub(crate) fn wait_all_launched() {
    if !async_launch_enabled() {
        return;
    }
    let target = ENQUEUED_LAUNCHES.load(Ordering::Acquire);
    if LAUNCHED_COUNT.load(Ordering::Acquire) >= target {
        return;
    }
    let _waits = crate::hang::within(&HANG_LAUNCHED);
    let mut g = LAUNCH_DONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    while LAUNCHED_COUNT.load(Ordering::Acquire) < target {
        g = LAUNCH_DONE.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}

/// Waits until the latest in-flight async launch has finished its submission-head
/// drain (`TarponWriteAhead` / `TarponTranslateViewsAhead`) in `tarpon-d3d12`,
/// allowing next batch's `sync_heaps()` to overlap with `exec::run`.
pub(crate) fn wait_until_head_drained() {
    if !async_launch_enabled() {
        return;
    }
    let began = std::time::Instant::now();
    wait_until_head_drained_inner();
    let ns = began.elapsed().as_nanos() as u64;
    HEAD_WAIT[0].fetch_add(1, Ordering::Relaxed);
    HEAD_WAIT[1].fetch_add(ns, Ordering::Relaxed);
    HEAD_WAIT[2].fetch_max(ns, Ordering::Relaxed);
}

/// Head-drain waits: calls, nanoseconds, longest (always counted).
static HEAD_WAIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The line for the head-drain waits per frame (`TARPON_HEAD_DRAIN_CONDVAR`
/// on or off), once per report.
fn head_wait_line(frames: f64) -> Option<String> {
    let n = HEAD_WAIT[0].swap(0, Ordering::Relaxed);
    let ns = HEAD_WAIT[1].swap(0, Ordering::Relaxed);
    let max = HEAD_WAIT[2].swap(0, Ordering::Relaxed);
    if n == 0 {
        return None;
    }
    let f = frames.max(f64::MIN_POSITIVE);
    Some(format!(
        "head-drain waits per frame (TARPON_HEAD_DRAIN_CONDVAR={}): {:.1} waits, {:.2} ms, longest {:.2} ms",
        u8::from(head_drain_condvar()),
        n as f64 / f,
        ns as f64 / 1e6 / f,
        max as f64 / 1e6
    ))
}

fn wait_until_head_drained_inner() {
    let _t = super::launchwaits::time(super::launchwaits::Site::HeadDrained);
    let target_seq = ENQUEUED_LAUNCHES.load(Ordering::Acquire);
    if target_seq == 0 || LAUNCHED_COUNT.load(Ordering::Acquire) >= target_seq {
        return;
    }
    let Some(head_fn) = head_drained_fn() else {
        wait_all_launched();
        return;
    };
    // Sleep on condvar while earlier queued launches are still waiting to start `target_seq`.
    if ACTIVE_LAUNCH_SEQ.load(Ordering::Acquire) < target_seq
        && LAUNCHED_COUNT.load(Ordering::Acquire) < target_seq
    {
        let mut g = LAUNCH_DONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        while ACTIVE_LAUNCH_SEQ.load(Ordering::Acquire) < target_seq
            && LAUNCHED_COUNT.load(Ordering::Acquire) < target_seq
        {
            g = LAUNCH_DONE.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
    if LAUNCHED_COUNT.load(Ordering::Acquire) >= target_seq {
        return;
    }
    let target_head = ACTIVE_HEAD_TARGET.load(Ordering::Acquire);
    if target_head == 0 {
        wait_all_launched();
        return;
    }
    // `patches::apply` finishes in ~50 us at the top of `ExecuteCommandLists`.
    let _waits = crate::hang::within(&HANG_HEAD);
    let cv = if head_drain_condvar() { wait_head_fn() } else { None };
    loop {
        // SAFETY: zero-arg atomic read exported by `tarpon-d3d12`.
        let drained = unsafe { head_fn() };
        if drained >= target_head || LAUNCHED_COUNT.load(Ordering::Acquire) >= target_seq {
            return;
        }
        if let Some(wait) = cv {
            // Bounded (1 ms) so the launch finishing without a head is seen.
            // SAFETY: exact export ABI.
            unsafe { wait(target_head, 1000) };
        } else {
            std::thread::yield_now();
        }
    }
}

/// Whether Wait-Before-Prep Flight-1 overlap is enabled (`TARPON_FLIGHT1=1`,
/// or implicitly enabled when `TARPON_ASYNC_SUBMIT=1` unless
/// `TARPON_FLIGHT1=0` is explicitly set; disabled when `TARPON_GPU_TIMING`
/// is on).
pub(crate) fn flight1_enabled() -> bool {
    #[cfg(test)]
    match TEST_FLIGHT1.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if super::timing() {
            return false;
        }
        let on = match std::env::var("TARPON_FLIGHT1").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => async_submit_env(),
        };
        if on {
            tracing::info!(
                "Flight-1 GPU overlap enabled (TARPON_FLIGHT1=1): wait-before-prep with background flight finisher"
            );
        }
        on
    })
}

/// Whether submissions are queued to the dedicated `tarpon-submit` thread
/// (`TARPON_ASYNC_SUBMIT=1`, off by default).
pub(crate) fn async_submit_enabled() -> bool {
    #[cfg(test)]
    match TEST_ASYNC_SUBMIT.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = async_submit_env();
        if on {
            tracing::info!(
                "Async submission worker enabled (TARPON_ASYNC_SUBMIT=1): submissions prepared and launched on tarpon-submit"
            );
        }
        on
    })
}

fn async_submit_env() -> bool {
    std::env::var_os("TARPON_ASYNC_SUBMIT").is_some_and(|v| v == "1")
}

/// Tests: 0 as the environment says, 1 off, 2 on.
#[cfg(test)]
static TEST_EARLY_PUMP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether held work may be taken for a flight in the air whose
/// bottom-of-pipe write satisfies its wait (`TARPON_EARLY_PUMP=1`, D3 step
/// 0, off by default): the segment goes before that flight lands, its piece
/// waits on the flight's fence value at its head, on the GPU, and the next
/// flight is asked while one is still in the air.
pub(crate) fn early_pump_enabled() -> bool {
    #[cfg(test)]
    match TEST_EARLY_PUMP.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::value_is_on(std::env::var_os("TARPON_EARLY_PUMP").as_deref()))
}

#[cfg(test)]
pub(crate) fn with_early_pump<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_EARLY_PUMP.store(self.0, Ordering::Release);
        }
    }
    let prev = TEST_EARLY_PUMP.swap(if on { 2 } else { 1 }, Ordering::AcqRel);
    let _restore = Restore(prev);
    f()
}

/// Maximum number of submissions allowed in flight simultaneously under
/// `TARPON_PREP_AHEAD` (`TARPON_MAX_FLIGHTS`, default `2`, clamped to
/// `2..=MAX_FLIGHTS_CAP`).
pub(crate) fn max_flights() -> usize {
    #[cfg(test)]
    {
        let n = TEST_MAX_FLIGHTS.load(Ordering::Acquire);
        if n > 0 {
            return n.clamp(2, super::MAX_FLIGHTS_CAP);
        }
    }
    static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // `TARPON_AB=TARPON_MAX_FLIGHTS:<off>/<on>`: the window per phase. A
    // flight in the air keeps the slot it was given under the other window;
    // the sliding window waits where the slot a new flight maps to is still
    // taken (`pipeland::window`).
    static AB: crate::ab::ValueSwitch = crate::ab::ValueSwitch::new("TARPON_MAX_FLIGHTS");
    let base = *MAX.get_or_init(|| {
        let n = std::env::var("TARPON_MAX_FLIGHTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(2, super::MAX_FLIGHTS_CAP);
        // Step 1c: above 2 only where the wait graph proves the window
        // acyclic (`TARPON_PIPELAND=landlock,mapwait`).
        let (n, why) = crate::pipeland::flights_allowed(n, crate::pipeland::config());
        if let Some(why) = why {
            tracing::warn!(max_flights = n, "TARPON_MAX_FLIGHTS {why}");
            eprintln!("tarpon-gpu: TARPON_MAX_FLIGHTS {why}; window {n}");
        }
        if n > 2 {
            tracing::info!(
                max_flights = n,
                "deep multi-flight GPU pipelining enabled (TARPON_MAX_FLIGHTS)"
            );
        }
        n
    });
    let asked = AB.get(base as u64) as usize;
    if asked == base {
        return base;
    }
    crate::pipeland::flights_allowed(asked.clamp(2, super::MAX_FLIGHTS_CAP), crate::pipeland::config()).0
}

#[cfg(test)]
static TEST_MAX_FLIGHTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn with_max_flights<R>(limit: usize, f: impl FnOnce() -> R) -> R {
    struct Reset(usize);
    impl Drop for Reset {
        fn drop(&mut self) {
            if let Some(h) = super::host() {
                h.finish_flight_now();
            }
            TEST_MAX_FLIGHTS.store(self.0, Ordering::Release);
        }
    }
    if let Some(h) = super::host() {
        h.finish_flight_now();
    }
    let prev = TEST_MAX_FLIGHTS.swap(limit, Ordering::AcqRel);
    let _reset = Reset(prev);
    f()
}

#[cfg(test)]
static TEST_FLIGHT1: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
static TEST_ASYNC_SUBMIT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
static TEST_PREP_AHEAD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
static TEST_MODE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(test)]
static TEST_SPEC_PREP: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
pub(crate) struct ModeGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    prev_flight1: u8,
    prev_async: u8,
    prev_ahead: u8,
    prev_spec: u8,
}

#[cfg(test)]
impl ModeGuard {
    pub(crate) fn new(flight1: bool, async_submit: bool) -> Self {
        Self::with_prep_ahead(flight1, async_submit, false)
    }

    pub(crate) fn with_prep_ahead(flight1: bool, async_submit: bool, ahead: bool) -> Self {
        Self::with_mode(flight1, async_submit, if ahead { 2 } else { 1 }, false)
    }

    /// Flight-1 with `TARPON_PREP_AHEAD=ranges`.
    pub(crate) fn with_prep_ranges() -> Self {
        Self::with_mode(true, false, 3, false)
    }

    /// [`Self::with_prep_ranges`] with `TARPON_ASYNC_SUBMIT=1`: the title's
    /// queues pumped on `tarpon-submit`.
    pub(crate) fn with_prep_ranges_async() -> Self {
        Self::with_mode(true, true, 3, false)
    }

    /// Flight-1 with `TARPON_PREP_AHEAD=ranges` and `TARPON_SPEC_PREP=1`.
    pub(crate) fn with_spec_prep() -> Self {
        Self::with_mode(true, false, 3, true)
    }

    fn with_mode(flight1: bool, async_submit: bool, ahead: u8, spec: bool) -> Self {
        let lock = TEST_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::queue::drain_submit(crate::queue::Why::Present);
        if let Some(h) = super::host() {
            h.finish_flight_now();
        }
        let prev_flight1 = TEST_FLIGHT1.swap(if flight1 { 2 } else { 1 }, Ordering::AcqRel);
        let prev_async = TEST_ASYNC_SUBMIT.swap(if async_submit { 2 } else { 1 }, Ordering::AcqRel);
        let prev_ahead = TEST_PREP_AHEAD.swap(ahead, Ordering::AcqRel);
        let prev_spec = TEST_SPEC_PREP.swap(if spec { 2 } else { 1 }, Ordering::AcqRel);
        Self {
            _lock: lock,
            prev_flight1,
            prev_async,
            prev_ahead,
            prev_spec,
        }
    }
}

#[cfg(test)]
impl Drop for ModeGuard {
    fn drop(&mut self) {
        crate::queue::drain_submit(crate::queue::Why::Present);
        if let Some(h) = super::host() {
            h.finish_flight_now();
        }
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        crate::queue::drain_submit(crate::queue::Why::Present);
        if let Some(h) = super::host() {
            h.finish_flight_now();
        }
        TEST_FLIGHT1.store(self.prev_flight1, Ordering::Release);
        TEST_ASYNC_SUBMIT.store(self.prev_async, Ordering::Release);
        TEST_PREP_AHEAD.store(self.prev_ahead, Ordering::Release);
        TEST_SPEC_PREP.store(self.prev_spec, Ordering::Release);
    }
}

/// Before a flight is given to the host GPU: the pages its shaders may
/// write with no list declaring them are armed (`Shadow::arm_undeclared`),
/// the unordered views of its heaps (the bindless path) and every copy the
/// page tables of its title-memory programs name. Their writes are marked
/// and go back by the pages marked (`Shadow::copy_back_marked`), and a page
/// the title wrote since the copy took it, and that nothing saved, keeps
/// the title's bytes whole, the shaders' there dropped. Waited for, the
/// title's thread that submits cannot write meanwhile; a flight lets it go
/// on, and it writes a frame's data into pages the GPU writes too (on the
/// console both land, byte by byte). Armed, the first title write to such
/// a page saves its bytes from before, and the copy-back keeps both. The
/// copies armed, to disarm when it lands.
///
/// `flight`: its fence value, the owner of what it arms
/// (`crate::pipeland::owners`).
pub(super) fn arm_undeclared(
    segments: &[Arc<HostList>],
    heaps: &[Arc<crate::bindless::Viewed>],
    flight: u64,
) -> Vec<Arc<crate::shadow::Shadow>> {
    let mut armed: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut arm = |copy: &Arc<crate::shadow::Shadow>, address: usize, len: usize| {
        if copy.arm_undeclared(address, len, flight) && seen.insert(Arc::as_ptr(copy) as usize) {
            armed.push(copy.clone());
        }
    };
    for heap in heaps {
        crate::bindless::written_ranges(heap, &mut arm);
    }
    for list in segments {
        let deferred = list.deferred();
        if deferred.memory_keys.is_empty() {
            continue;
        }
        let keys: Vec<usize> = deferred.memory_keys.clone();
        drop(deferred);
        for key in keys {
            crate::memory::copies(key, |copy| {
                if copy.is_tracked() {
                    let (start, len) = copy.range();
                    arm(copy, start as usize, len as usize);
                }
            });
        }
    }
    armed
}

/// Tests: the host queue waits on a fence of ours from [`Gate::hold`] to
/// [`Gate::open`] (or the drop): a flight given meanwhile stays in the air.
/// A watchdog opens it after 2 s: another test's submission behind the gate
/// holds the submission lock while it waits, and the thread that would open
/// it may be waiting for that lock.
#[cfg(test)]
pub(crate) struct Gate {
    fence: GateFence,
    opened: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(test)]
#[derive(Clone)]
struct GateFence(windows::Win32::Graphics::Direct3D12::ID3D12Fence);

// SAFETY: D3D12 fences are free-threaded.
#[cfg(test)]
unsafe impl Send for GateFence {}

#[cfg(test)]
impl GateFence {
    fn open(&self, opened: &std::sync::atomic::AtomicBool) {
        if !opened.swap(true, Ordering::AcqRel) {
            // SAFETY: our fence.
            unsafe { self.0.Signal(1) }.expect("the gate opens");
        }
    }
}

#[cfg(test)]
impl Gate {
    pub(crate) fn hold(host: &Host) -> Gate {
        Self::hold_after(host, None)
    }

    /// Whether a gate holds the host queue's work on the GPU here: D3DMetal
    /// does; our D3D12 runs work behind a queue's `Wait` at once, except
    /// with `TARPON_ASYNC_QUEUE=1`, where it orders the wait on the GPU
    /// for a fence the async queue signalled first
    /// ([`Gate::hold_in_the_air`]).
    pub(crate) fn holds_here() -> bool {
        !crate::host::gpu_copies::ours() || crate::host::gpu_copies::async_queue()
    }

    /// A gate that keeps the host queue's next flights in the air wherever
    /// [`Gate::holds_here`]: signalled first by the async queue where our
    /// D3D12 orders waits on the GPU.
    pub(crate) fn hold_in_the_air(host: &Host) -> Gate {
        if crate::host::gpu_copies::async_queue() {
            Self::hold_after(host, host.async_queue().as_ref())
        } else {
            Self::hold(host)
        }
    }

    /// As [`Gate::hold`], the gate's fence signalled (to 0) by `signaller`
    /// first: our D3D12 with `TARPON_ASYNC_QUEUE=1` holds a queue on the
    /// GPU only for a fence a queue of the other Metal queue signalled last.
    pub(crate) fn hold_after(
        host: &Host,
        signaller: Option<&windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue>,
    ) -> Gate {
        // SAFETY: plain creation; our queues signal and wait on our fence.
        let fence = unsafe {
            let fence: windows::Win32::Graphics::Direct3D12::ID3D12Fence = host
                .device
                .CreateFence(
                    0,
                    windows::Win32::Graphics::Direct3D12::D3D12_FENCE_FLAG_NONE,
                )
                .expect("a gate fence");
            if let Some(q) = signaller {
                q.Signal(&fence, 0).expect("the signaller signals the gate");
            }
            host.queue()
                .Wait(&fence, 1)
                .expect("the queue waits on the gate");
            GateFence(fence)
        };
        let opened = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (f, o) = (fence.clone(), opened.clone());
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_secs(2));
            f.open(&o);
        });
        Gate { fence, opened }
    }

    pub(crate) fn open(&mut self) {
        self.fence.open(&self.opened);
    }
}

#[cfg(test)]
impl Drop for Gate {
    fn drop(&mut self) {
        self.fence.open(&self.opened);
    }
}

/// Protected by `Host::flight` (leaf lock strictly below `HELD` and
/// `Host::submitted`, above only `Fence::waiters`).
#[derive(Default)]
pub(super) struct FlightState {
    /// The launched flights awaiting wait + landing, oldest first: one, or
    /// with `TARPON_PREP_AHEAD=1` two. Each is taken once, the oldest
    /// first, by whichever thread lands it under `Host::submitted`.
    flights: std::collections::VecDeque<InFlight>,
    /// True while a flight taken from `flights` lands (its copy-back, BoP
    /// writes and signals): `attach_signal` then queues behind it.
    landing: bool,
    /// Title fences queued behind the landing flight (each kept alive via
    /// `fence::keep`), delivered when it has landed.
    landing_signals: Vec<(usize, u64)>,
    /// Whether the background `tarpon-flight` finisher thread has been spawned.
    worker_started: bool,
    /// When the host GPU last finished our work (a landed flight's fence, or
    /// a synchronous submission's end) and nothing has been launched since:
    /// the start of the GPU's idle time before the next flight.
    free_since: Option<std::time::Instant>,
    /// `TARPON_PIPELAND=visible` (step 1a.1): what the preparation's
    /// decisions need of the flight that is landing, from when it is taken
    /// from `flights` until it has signalled.
    landing_view: Option<LandingView>,
}

/// What the preparation's decisions read of a flight ahead of it.
pub(super) struct LandingView {
    fence_value: u64,
    slot: usize,
    quiet: bool,
    writes: Option<Writes>,
    unknown: Option<Unknown>,
    would_overlap: bool,
    /// Its programs read heaps owing first reads (`InFlight::reads_heaps`).
    reads_heaps: bool,
    /// Its ledger had effects (step 1a.4: a preparation that queued them
    /// waits on the GPU for its landing, as for a flight in the air).
    ledger_queued: bool,
    /// Its ledger stages textures (`Ledger::has_stages`).
    ledger_stages: bool,
    /// Its ledger has effects besides stagings (`Ledger::has_others`).
    ledger_others: bool,
    /// The title memory its ledger reads (`Ledger::sources`).
    ledger_sources: Vec<(usize, usize)>,
    /// The indirect-work budget words its lists own (`budget_in_air`).
    budget_words: Vec<usize>,
}

/// A flight ahead of a preparation: one in the air, or the one landing.
#[derive(Clone, Copy)]
struct Ahead<'a> {
    fence_value: u64,
    quiet: bool,
    writes: Option<&'a Writes>,
    unknown: Option<Unknown>,
    would_overlap: bool,
}

impl FlightState {
    /// The flights ahead of a preparation, oldest first: the landing one
    /// (with `TARPON_PIPELAND=visible`; each met is counted), then those
    /// in the air.
    fn ahead(&self) -> impl Iterator<Item = Ahead<'_>> {
        let landing = self.landing_view.as_ref().map(|l| {
            crate::pipeland::met_landing(crate::pipeland::Met::Ahead);
            Ahead {
                fence_value: l.fence_value,
                quiet: l.quiet,
                writes: l.writes.as_ref(),
                unknown: l.unknown,
                would_overlap: l.would_overlap,
            }
        });
        landing
            .into_iter()
            .chain(self.flights.iter().map(|f| Ahead {
                fence_value: f.fence_value,
                quiet: f.quiet,
                writes: f.writes.as_ref(),
                unknown: f.unknown,
                would_overlap: f.would_overlap,
            }))
    }

    /// Whether a flight up to fence value `v` stages textures at its
    /// landing: one in the air, or (step 1a.4) the one landing.
    fn stages_upto(&self, v: u64) -> bool {
        self.landing_view
            .as_ref()
            .is_some_and(|l| l.fence_value <= v && l.ledger_stages)
            || self
                .flights
                .iter()
                .any(|f| f.fence_value <= v && f.ledger.has_stages())
    }

    /// Whether a flight up to `v` stages textures and also has other effects
    /// at its landing (`TARPON_STAGING_LANE_STAGES_ONLY=1` lands such a
    /// flight first).
    fn mixed_upto(&self, v: u64) -> bool {
        self.landing_view
            .as_ref()
            .is_some_and(|l| l.fence_value <= v && l.ledger_stages && l.ledger_others)
            || self
                .flights
                .iter()
                .any(|f| f.fence_value <= v && f.ledger.has_stages() && f.ledger.has_others())
    }

    /// A ledger push finds no flight in the air: with one landing it would
    /// have to wait for that landing (counted, step 1a.1).
    fn note_push_without_newest(&self) {
        if self.flights.is_empty() && self.landing_view.is_some() {
            crate::pipeland::met_landing(crate::pipeland::Met::Push);
        }
    }
}

/// Step 1a.3: the slots of marks a landing found not run while it held no
/// `Host::submitted`. `Host::lost` probes the queue (a submission of its
/// own, a fence value) and may replace it, which only a holder of
/// `Host::submitted` may do: the next one does it
/// ([`Host::probe_lost_deferred`]) before it lands or launches anything.
/// Empty while every landing holds `Host::submitted` (until step 1a.4).
static LOST_DEFERRED: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Microseconds the flights launched since the last frame report spent in
/// each step ([`take_flight_times`], in [`Step`]'s order).
static FLIGHT_US: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Flights launched since the last frame report.
static FLIGHTS: AtomicU64 = AtomicU64::new(0);

/// What [`FLIGHT_US`] counts, per flight.
#[derive(Clone, Copy)]
enum Step {
    /// From asking to launch to the flight before it having landed (its GPU
    /// time left and its copy-back), when it had to.
    Landing,
    /// Preparing: refreshing host copies and textures, heaps, preludes (and,
    /// prepared ahead, landing the flight before it where something needed it).
    Preparing,
    /// The host `ExecuteCommandLists` and `Signal` calls.
    Launching,
    /// The GPU's idle time before the flight while no work was there to run.
    IdleUnasked,
    /// The GPU's idle time before the flight while it was being prepared.
    IdlePreparing,
}

fn add_step(step: Step, d: std::time::Duration) {
    crate::gap_trace::lately(
        crate::gap_trace::Label::S(match step {
            Step::Landing => "flight: landing the flight before",
            Step::Preparing => "flight: preparing (whole)",
            Step::Launching => "flight: launching (ExecuteCommandLists, Signal)",
            Step::IdleUnasked | Step::IdlePreparing => return,
        }),
        d,
    );
    FLIGHT_US[step as usize].fetch_add(d.as_micros() as u64, Ordering::Relaxed);
    match step {
        Step::Landing => {
            crate::slow_frames::add(crate::slow_frames::Counter::FlightWait, d.as_nanos() as u64)
        }
        Step::Preparing => crate::slow_frames::add(
            crate::slow_frames::Counter::FlightPrepare,
            d.as_nanos() as u64,
        ),
        Step::Launching => crate::slow_frames::add(
            crate::slow_frames::Counter::FlightLaunch,
            d.as_nanos() as u64,
        ),
        _ => {}
    }
    // The submit worker's own share of the first three: what its busy line
    // breaks its host submissions into (other threads run flights too, a
    // present's drain).
    if (step as usize) < WORKER_FLIGHT_US.len() && crate::queue::on_submit_worker() {
        WORKER_FLIGHT_US[step as usize].fetch_add(d.as_micros() as u64, Ordering::Relaxed);
    }
}

/// Of [`FLIGHT_US`]' landing, preparing and launching: the microseconds the
/// submit worker spent so, since the last frame report.
static WORKER_FLIGHT_US: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The GPU's idle time before a flight launched at `launched`, split at
/// when its work was there: from `free` (the GPU finished our last work)
/// to `asked` (the submit worker began this flight) nothing waited to run;
/// from then (or from `free`, if the worker was already waiting for the
/// last flight to land) to `launched` the flight was being prepared.
fn idle_split(
    free: std::time::Instant,
    asked: std::time::Instant,
    launched: std::time::Instant,
) -> (std::time::Duration, std::time::Duration) {
    let ready = asked.max(free);
    (
        ready.saturating_duration_since(free),
        launched.saturating_duration_since(ready),
    )
}

/// The flights launched since the last call, and per [`Step`] their
/// microseconds, cleared (the frame report).
pub(crate) fn take_flight_times() -> (u64, [u64; 5]) {
    (
        FLIGHTS.swap(0, Ordering::Relaxed),
        FLIGHT_US.each_ref().map(|a| a.swap(0, Ordering::Relaxed)),
    )
}

/// Why a flight prepared ahead (`TARPON_PREP_AHEAD=1`) landed the one in
/// the air before it launched ([`land_ahead`]); [`AHEAD`] counts them.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Early {
    /// The flight in the air was not quiet at landing: its copy-back, marks,
    /// work after it or uploads change what a preparation reads. Landed
    /// before preparing (as without the switch).
    NotQuiet,
    /// The frame's eviction pass gives up host objects.
    Eviction,
    /// Unordered views are made again.
    Remake,
    /// The shared UAV barrier lists are needed.
    #[allow(dead_code)]
    Barriers,
    /// A shader-visible heap is made and filled (`Host::quiet`).
    Quiet,
    /// The new flight's title copies, done on the CPU while preparing.
    TitleCopy,
    /// The new flight's shaders mark what they write: the landing of the one
    /// before takes the marks, so it lands before the new one runs.
    Marks,
    /// No second mark could be made.
    NoMark,
    /// `TARPON_PREP_AHEAD=ranges`: the new flight refreshes or writes host
    /// copy bytes the one in the air writes (or any of a copy its shaders
    /// may mark).
    Overlap,
    /// `TARPON_PREP_AHEAD=ranges`: the new flight reads title memory on
    /// the CPU (a fill or texture staging that overlaps writes, or host work).
    CpuRead,
    /// `TARPON_MEMORY_READS_KNOWN`: the new flight's preparation rewrites a
    /// page table that programs of the flight in the air read.
    Tables,
    /// `TARPON_MARKS_BEHIND`: the new flight indexes a heap owing first
    /// reads, which a landing ahead of it could make ([`owing_blocks`]).
    Owing,
    /// `TARPON_SPEC_PREP=1`: the GPU had run the flight in the air, which
    /// lands at once for what waits on its fences ([`land_if_done`]).
    Done,
    /// `TARPON_FLIGHTS_OVERLAP=1`: the flight in the air writes
    /// bottom-of-pipe values into memory read in place at its landing, and
    /// the new one cannot wait for that landing on the GPU (a launch split
    /// over two queues, or no such wait here): it lands first.
    InPlace,
    /// `TARPON_SPEC_PREP=1`: the settle of a preparation behind a flight
    /// writing title memory at addresses known only at its landing
    /// ([`Writes::unknown`]).
    Settle,
}

/// [`AHEAD`]'s slots: flights prepared while one was in the air, of them
/// launched while it still was, then one per [`Early`].
const AHEAD_SLOTS: usize = 2 + Early::Settle as usize + 1;

/// Fence-wait microseconds incurred by preparation, indexed by the early
/// landing reason. Copy-back and callbacks after the fence are excluded.
#[cfg(feature = "diagnostics")]
static AHEAD_WAIT_US: [AtomicU64; AHEAD_SLOTS - 2] = [const { AtomicU64::new(0) }; AHEAD_SLOTS - 2];

/// Preparations behind a flight that was not quiet but whose writes were
/// known (`TARPON_PREP_AHEAD=ranges`), since the last frame report.
static BEHIND_BY_RANGES: AtomicU64 = AtomicU64::new(0);

/// Counts since the last frame report ([`AHEAD_SLOTS`]).
static AHEAD: [AtomicU64; AHEAD_SLOTS] = [const { AtomicU64::new(0) }; AHEAD_SLOTS];

thread_local! {
    /// While this thread prepares a flight behind one in the air: the host
    /// and its submission counter (behind the `Host::submitted` lock this
    /// thread holds), for [`land_ahead`].
    static PREPARING_AHEAD: std::cell::Cell<Option<(*const Host, *mut u64)>> =
        const { std::cell::Cell::new(None) };
    /// While this thread prepares a flight behind one that is not quiet
    /// (`TARPON_PREP_AHEAD=ranges`): what that one writes, which the
    /// preparation must not read or rewrite before it lands.
    static AHEAD_OF: std::cell::RefCell<Option<Writes>> = const { std::cell::RefCell::new(None) };
    /// Why [`land_ahead`] last landed the flights in the air for this
    /// thread's preparation behind them (`TARPON_FLY_BEHIND`'s line).
    static LANDED_FOR: std::cell::Cell<Option<Early>> = const { std::cell::Cell::new(None) };
}

/// What a flight writes that a preparation behind it must not read early
/// (`TARPON_PREP_AHEAD=ranges`): known before it runs, unlike the pages
/// its shaders mark, which only their bound (the copies owning mark bits)
/// is.
#[derive(Clone, Default)]
pub(crate) struct Writes {
    /// Title memory, as sorted, merged `[from, to)`: the ranges its shaders
    /// declared (whole 64 KiB pages: the trackers take pages), its
    /// bottom-of-pipe writes, and every copy its shaders may mark.
    spans: Vec<(usize, usize)>,
    /// Host copies (by address) none of whose bytes a preparation may
    /// refresh: those its shaders may mark.
    whole: std::collections::HashSet<usize>,
    /// Host copies its shaders write in declared ranges: a preparation may
    /// refresh other ranges of them, but not declare writes of its own
    /// there (one snapshot, one pending set a copy).
    written: std::collections::HashSet<usize>,
    /// Whether its shaders mark what they write.
    marks: bool,
    /// Whether its programs read title memory through page tables
    /// (`TARPON_MEMORY_READS_KNOWN`): a preparation behind it rewrites none
    /// of them before it lands ([`before_table_rewrite`]).
    tables: bool,
    /// `TARPON_SPEC_PREP=1`: its landing also writes title memory at
    /// addresses known only then, for these [`Unknown`] (bits `1 << why`):
    /// work after it, read-backs, bottom-of-pipe writes into host copies. A
    /// preparation behind it reads no title memory on the CPU before it
    /// lands, stages no texture, rewrites no page table, and lands it before
    /// launching, then asks again for what it asked meanwhile (the settle,
    /// `Batch::settle`).
    unknown: u8,
    /// `TARPON_FLIGHTS_OVERLAP=1`: its landing writes bottom-of-pipe values
    /// into memory read in place, taken as known: a flight launched behind
    /// it waits for its landing on the GPU (`super::overlap`).
    in_place: bool,
    /// `TARPON_CPU_READS_BEHIND`: the sealed spans of what it writes at
    /// known addresses (declared ranges, bottom-of-pipe and other landing
    /// writes), before the copies its shaders may mark are added
    /// ([`Self::behind`]); empty with the switch off.
    exact: Vec<(usize, usize)>,
    /// `TARPON_LAZY_ALIAS=1`: the sealed source spans (page-aligned, merged)
    /// whose alias pages are NOT in `spans`; a query asks the alias runs
    /// instead of reading ~100k expanded ranges ([`Self::overlaps`]). Empty
    /// when `spans` already holds the aliases (switch off) or there are none.
    lazy: Vec<(usize, usize)>,
    /// `lazy` is in use ([`Self::behind_with`]), even where it is empty.
    lazy_mode: bool,
    /// `TARPON_LANDFIRST_WHY=1`: what put each span into the footprint
    /// (`(from, to, crate::landfirst::tag)`); empty with the census off.
    tags: Vec<(usize, usize, u8)>,
    /// `TARPON_GPUSTAGE_CENSUS`: every span with the writer tag that added it
    /// (unsorted; empty with the census off).
    census: Vec<(usize, usize, u8)>,
}

/// [`Writes::texture_spans`].
#[allow(clippy::large_enum_variant)]
enum TextureSpans {
    /// The expanded, merged ranges ([`Writes::expanded_spans`]).
    Expanded(Vec<(usize, usize)>),
    /// Lazy: `R` meets `spans`, or `A(R)` meets `lazy` or `pages` (the spans
    /// by whole pages), or `A(A(R))` meets `lazy` (`A`: the pages showing the
    /// same memory, links being symmetric).
    Lazy {
        writes: Writes,
        pages: Vec<(usize, usize)>,
    },
}

impl TextureSpans {
    fn meets(&self, from: usize, to: usize) -> bool {
        match self {
            Self::Expanded(spans) => spans_overlap(spans, from, to),
            Self::Lazy { writes, pages } => {
                if from >= to {
                    return false;
                }
                if writes.overlaps(from, to) {
                    return true;
                }
                let q = [(from, to)];
                if crate::watch::alias_first_meeting(&q, pages).is_some() {
                    return true;
                }
                let first = crate::watch::alias_spans_of(&q);
                crate::watch::alias_first_meeting(&first, &writes.lazy).is_some()
            }
        }
    }
}

/// `TARPON_LAZY_ALIAS=1`: footprints keep the alias pages of what a flight
/// writes as a question to the alias runs, not as expanded ranges
/// ([`Writes::behind`]); the answers are the same.
pub(crate) fn lazy_alias_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_LAZY_ALIAS"))
}

/// `spans` (sorted, merged) widened to whole pages, merged again.
fn page_aligned(spans: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let page = crate::watch::PAGE;
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for &(from, to) in spans {
        let (from, to) = (from / page * page, to.div_ceil(page).saturating_mul(page));
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

impl Writes {
    /// Its landing writes title memory at addresses known only then, for
    /// `why` (`TARPON_SPEC_PREP=1`).
    pub(crate) fn unknown_for(&mut self, why: Unknown) {
        self.unknown |= 1 << why as u8;
    }

    /// The first [`Unknown`] its landing writes at unknown addresses for,
    /// if any (`TARPON_SPEC_PREP=1`).
    pub(crate) fn first_unknown(&self) -> Option<Unknown> {
        Unknown::ALL
            .into_iter()
            .find(|&why| self.unknown & (1 << why as u8) != 0)
    }

    /// Its landing writes into memory read in place, taken as known
    /// (`TARPON_FLIGHTS_OVERLAP=1`): a flight behind it runs only once it
    /// landed.
    pub(crate) fn in_place(&mut self) {
        self.in_place = true;
    }

    /// Whether a flight behind it must wait for its landing ([`Self::in_place`]).
    pub(crate) fn is_in_place(&self) -> bool {
        self.in_place
    }

    /// Adds host copy `copy` whole, by address only: shaders write it at
    /// addresses known only at the landing (a title-memory program's page
    /// table names it), and what they wrote goes back to title memory then.
    pub(crate) fn copy_whole(&mut self, copy: usize) {
        self.whole.insert(copy);
    }

    /// `TARPON_LANDFIRST_WHY=1`: `[from, to)` is in the footprint for `tag`
    /// (`crate::landfirst::tag`). Nothing with the census off.
    pub(crate) fn tag(&mut self, from: usize, to: usize, tag: u8) {
        if from < to && crate::landfirst::on() && self.tags.len() < (1 << 16) {
            self.tags.push((from, to, tag));
        }
    }

    /// Adds title range `[from, to)` (unsorted until [`Self::seal`]).
    pub(crate) fn span(&mut self, from: usize, to: usize) {
        self.span_tag(from, to, gpustage_census::TAG_LANDING_KNOWN);
    }

    /// [`Self::span`] with the writer tag the census names it by.
    pub(crate) fn span_tag(&mut self, from: usize, to: usize, tag: u8) {
        if from < to {
            self.spans.push((from, to));
            if gpustage_census::on() {
                self.census.push((from, to, tag));
            }
        }
    }

    /// The census bits of the writers whose spans meet `[from, to)`.
    pub(crate) fn census_mask(&self, from: usize, to: usize) -> u8 {
        self.census
            .iter()
            .filter(|&&(a, b, _)| a < to && from < b)
            .fold(0, |m, &(_, _, t)| m | 1 << t)
    }

    /// Adds a declared write of copy `copy` at `[from, to)`.
    pub(crate) fn declared(&mut self, copy: usize, from: usize, to: usize) {
        let page = crate::watch::PAGE;
        self.written.insert(copy);
        self.span_tag(
            from / page * page,
            to.div_ceil(page).saturating_mul(page),
            gpustage_census::TAG_DECLARED_COPY,
        );
    }

    /// Adds every byte of copy `copy` at `[from, to)`.
    pub(crate) fn whole(&mut self, copy: usize, from: usize, to: usize) {
        self.whole.insert(copy);
        self.span_tag(from, to, gpustage_census::TAG_COPY_WHOLE);
    }

    /// The flight's shaders mark what they write.
    pub(crate) fn marks(&mut self) {
        self.marks = true;
    }

    /// The flight's programs read title memory through page tables.
    pub(crate) fn tables(&mut self) {
        self.tables = true;
    }

    /// Adds a write its landing makes on the CPU into host copy `copy`'s
    /// memory at known bytes (`TARPON_BOTTOM_OF_PIPE_KNOWN`,
    /// `TARPON_READ_BACK_KNOWN`; the bytes go in as a [`Self::span`]): a
    /// preparation behind it declares no shader write of the copy.
    pub(crate) fn landing_write(&mut self, copy: usize) {
        self.written.insert(copy);
    }

    /// Unions `other` into `self` (call [`Self::behind`] or [`Self::seal`] before querying).
    fn merge(&mut self, other: &Self) {
        self.spans.extend_from_slice(&other.spans);
        self.whole.extend(&other.whole);
        self.written.extend(&other.written);
        self.marks |= other.marks;
        self.tables |= other.tables;
        self.unknown |= other.unknown;
        self.in_place |= other.in_place;
        self.lazy.extend_from_slice(&other.lazy);
        if self.tags.len() < (1 << 16) {
            self.tags.extend_from_slice(&other.tags);
        }
        self.census.extend_from_slice(&other.census);
    }

    /// Sorts and merges the spans.
    fn seal(&mut self) {
        self.spans.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.spans.len());
        for &(from, to) in &self.spans {
            match merged.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => merged.push((from, to)),
            }
        }
        self.spans = merged;
    }

    /// Whether `[from, to)` shares a byte with the spans (sealed).
    fn overlaps(&self, from: usize, to: usize) -> bool {
        spans_overlap(&self.spans, from, to)
            || (!self.lazy.is_empty()
                && from < to
                && crate::watch::alias_first_meeting(&[(from, to)], &self.lazy).is_some())
    }

    /// Adds `[from, to)` to the sealed spans, kept sorted and merged.
    fn hold(&mut self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let first = self.spans.partition_point(|&(_, end)| end < from);
        let last = self.spans.partition_point(|&(start, _)| start <= to);
        let (mut a, mut b) = (from, to);
        if first < last {
            a = a.min(self.spans[first].0);
            b = b.max(self.spans[last - 1].1);
        }
        self.spans.splice(first..last, [(a, b)]);
    }

    /// Expands `self.spans` with any symmetric alias pages from
    /// [`crate::watch::alias_pages`] into a sorted, merged span list so many
    /// textures can be checked with binary search instead of taking the alias
    /// read lock per texture.
    fn expanded_spans(&self) -> Vec<(usize, usize)> {
        if self.spans.is_empty() {
            return Vec::new();
        }
        let mut spans = self.spans.clone();
        spans.extend(crate::watch::alias_spans_of(&self.spans));
        spans.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
        for (from, to) in spans {
            match merged.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => merged.push((from, to)),
            }
        }
        merged
    }

    /// What a texture's memory is asked against (`before_texture_uploads`):
    /// the spans, the pages showing the same memory as them, and those
    /// pages' own aliases.
    fn texture_spans(&self) -> TextureSpans {
        if !self.lazy_mode {
            return TextureSpans::Expanded(self.expanded_spans());
        }
        TextureSpans::Lazy {
            writes: Writes {
                spans: self.spans.clone(),
                lazy: self.lazy.clone(),
                ..Writes::default()
            },
            pages: page_aligned(&self.spans),
        }
    }

    /// For the preparation behind the flight: sealed, with every copy its
    /// shaders may mark (as of now: a copy made later has no bits the
    /// flight's shaders could mark).
    fn behind(&self) -> Self {
        self.behind_with(lazy_alias_enabled())
    }

    /// [`Self::behind`], with the alias pages kept lazily or expanded.
    fn behind_with(&self, lazy: bool) -> Self {
        let started = std::time::Instant::now();
        let mut w = self.clone();
        if cpu_reads::active() {
            let mut known = self.clone();
            known.seal();
            w.exact = known.spans;
        }
        if w.marks {
            for (copy, from, len, aliased_only) in crate::shadow::mark_owner_extents() {
                if aliased_only {
                    w.span_tag(from, from + len, gpustage_census::TAG_MARK_OWNER);
                } else {
                    w.whole.insert(copy);
                    w.span_tag(from, from + len, gpustage_census::TAG_MARK_OWNER);
                }
            }
        }
        w.seal();
        // What it writes is the title's physical memory: the pages that show
        // the same memory at other addresses (`crate::watch::alias_pages`)
        // are written with it, and a preparation behind it keeps off those
        // too.
        let alias_started = std::time::Instant::now();
        let elsewhere = if lazy {
            w.lazy_mode = true;
            w.lazy = page_aligned(&w.spans);
            Vec::new()
        } else {
            crate::watch::alias_spans_of(&w.spans)
        };
        ELSEWHERE[4].fetch_add(
            alias_started.elapsed().as_micros() as u64,
            Ordering::Relaxed,
        );
        if !elsewhere.is_empty() {
            let added: usize = elsewhere
                .iter()
                .map(|&(a, b)| (b - a) / crate::watch::PAGE)
                .sum();
            ELSEWHERE[0].fetch_add(added as u64, Ordering::Relaxed);
            w.spans.extend(elsewhere);
            w.seal();
        }
        ELSEWHERE[5].fetch_add(
            alias_started.elapsed().as_micros() as u64,
            Ordering::Relaxed,
        );
        ELSEWHERE[6].fetch_add(w.spans.len() as u64, Ordering::Relaxed);
        // A host copy lying over a page it writes (in place under the copy,
        // or through another address) is not written by its shaders: its
        // tracker hears of the write at the landing, and until then the copy
        // counts as clean. A preparation passes clean copies by wherever it
        // meets them (a refresh ask, a heap scan, a page table), so a
        // submission run before that landing would read the copy without
        // what the shaders wrote. Such a flight writes, for the preparation
        // behind it, at addresses known only at its landing: the settle
        // (`TARPON_SPEC_PREP=1`) asks again all it passed by once it has
        // landed; without the settle it lands first (`Host::execute_flight1_on`).
        let shown_started = std::time::Instant::now();
        let shown = if w.unknown == 0 && copy_shown_enabled() {
            w.copy_shown()
        } else {
            None
        };
        ELSEWHERE[3].fetch_add(
            shown_started.elapsed().as_micros() as u64,
            Ordering::Relaxed,
        );
        if let Some((copy, from, to)) = shown {
            w.unknown_for(Unknown::CopyShown);
            ELSEWHERE[1].fetch_add(1, Ordering::Relaxed);
            static NAMED: AtomicU64 = AtomicU64::new(0);
            if NAMED.fetch_add(1, Ordering::Relaxed) < 24 {
                let (start, size) = copy.range();
                tracing::info!(
                    copy = format_args!("{start:#x}+{size:#x}"),
                    written = format_args!("{from:#x}..{to:#x}"),
                    "a host copy shows pages the flights in the air write: the preparation behind them settles, or \
                     they land first (the first 24 are named)"
                );
            }
        }
        ELSEWHERE[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        w
    }

    /// PIPELAND2 (`TARPON_PIPELAND=shown`): every host copy
    /// [`Self::copy_shown`] could name that is tracked, with the bytes of it
    /// the flights' landings may write: the copy's range clipped to the
    /// sealed spans where it meets them at its own addresses (with the alias
    /// pages expanded these include the other addresses), its whole range
    /// where it meets them only at another address (lazy alias pages). A
    /// copy with no write tracking is left out: it is never clean, so no
    /// preparation passes it by, and a refresh of it that meets what the
    /// flights write is queued by `TARPON_REFRESH_BEHIND` as ever.
    fn copies_shown(&self) -> Vec<ledger::RefreshWork> {
        let mut seen: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut copies: Vec<(Arc<crate::shadow::Shadow>, (usize, usize))> =
            crate::shadow::over_spans(&[(0, usize::MAX)])
                .into_iter()
                .filter(|(copy, _, _)| {
                    let key = Arc::as_ptr(copy) as usize;
                    !copy.is_aliased()
                        && copy.dirty_bit().is_some()
                        && !self.whole.contains(&key)
                        && !self.written.contains(&key)
                        && seen.insert(key)
                })
                .map(|(copy, _, _)| {
                    let (start, size) = copy.range();
                    let start = start as usize;
                    (copy, (start, start.saturating_add(size as usize)))
                })
                .collect();
        copies.sort_by_key(|c| c.1.0);
        let mut out: Vec<ledger::RefreshWork> = Vec::new();
        let mut rest: Vec<(Arc<crate::shadow::Shadow>, (usize, usize))> = Vec::new();
        for (copy, (from, to)) in copies {
            let mut ranges = crate::ranges::Ranges::default();
            let first = self.spans.partition_point(|&(_, end)| end <= from);
            for &(a, b) in self.spans[first..].iter().take_while(|&&(a, _)| a < to) {
                let (a, b) = (a.max(from), b.min(to));
                if a < b {
                    ranges.insert(a, b, 0);
                }
            }
            if ranges.as_slice().is_empty() {
                rest.push((copy, (from, to)));
            } else {
                out.push((copy, ranges));
            }
        }
        if self.lazy_mode && !self.lazy.is_empty() && !rest.is_empty() {
            let queries: Vec<(usize, usize)> = rest.iter().map(|c| c.1).collect();
            let mut at = 0;
            while at < queries.len() {
                let Some(i) = crate::watch::alias_first_meeting(&queries[at..], &self.lazy) else {
                    break;
                };
                let (copy, (from, to)) = rest[at + i].clone();
                let mut ranges = crate::ranges::Ranges::default();
                ranges.insert(from, to, 0);
                out.push((copy, ranges));
                at += i + 1;
            }
        }
        out
    }

    /// The first host copy, neither read in place nor written by the flight
    /// itself, that holds a byte of what the flight writes (sealed spans,
    /// other addresses included), with the written range it meets.
    fn copy_shown(&self) -> Option<(Arc<crate::shadow::Shadow>, usize, usize)> {
        let fits = |copy: &Arc<crate::shadow::Shadow>| {
            let key = Arc::as_ptr(copy) as usize;
            !copy.is_aliased() && !self.whole.contains(&key) && !self.written.contains(&key)
        };
        if self.lazy_mode {
            // The aliases are not spans: ask each copy that could be shown
            // (one pass over the copies, one lock for the alias runs).
            let mut copies: Vec<(Arc<crate::shadow::Shadow>, (usize, usize))> =
                crate::shadow::over_spans(&[(0, usize::MAX)])
                    .into_iter()
                    .filter(|(copy, _, _)| fits(copy))
                    .map(|(copy, _, _)| {
                        let (start, size) = copy.range();
                        (
                            copy,
                            (
                                start as usize,
                                (start as usize).saturating_add(size as usize),
                            ),
                        )
                    })
                    .collect();
            copies.sort_by_key(|c| c.1.0);
            let ranges: Vec<(usize, usize)> = copies.iter().map(|c| c.1).collect();
            let direct = ranges
                .iter()
                .position(|&(a, b)| spans_overlap(&self.spans, a, b));
            let aliased = crate::watch::alias_first_meeting(&ranges, &self.lazy);
            let i = match (direct, aliased) {
                (Some(d), Some(a)) => d.min(a),
                (d, a) => d.or(a)?,
            };
            let (copy, (from, to)) = copies.swap_remove(i);
            return Some((copy, from, to));
        }
        // Many spans (the pages at other addresses of a big write): one pass
        // over the copies instead of a lookup per span.
        if self.spans.len() > 32 {
            return crate::shadow::over_spans(&self.spans)
                .into_iter()
                .find(|(copy, _, _)| fits(copy));
        }
        self.spans.iter().find_map(|&(from, to)| {
            crate::shadow::over(from, to)
                .into_iter()
                .find_map(|copy| fits(&copy).then_some((copy, from, to)))
        })
    }
}

/// `TARPON_COPY_SHOWN` (on unless `0`): flights whose written pages a host
/// copy shows count, for the preparation behind them, as writing at
/// addresses known only at their landing ([`Writes::behind`]): it settles
/// with `TARPON_SPEC_PREP=1`, else they land first. `0` passes such copies
/// by as clean, as before (to measure what the rule costs). Marking flights
/// count every copy with mark bits as written, so with direct title memory
/// (its spans take marks) a typed view's own copy over it keeps them all
/// from going ahead.
pub(crate) fn copy_shown_enabled() -> bool {
    #[cfg(test)]
    match TEST_COPY_SHOWN.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on_by_default("TARPON_COPY_SHOWN");
        if !on {
            tracing::warn!(
                "TARPON_COPY_SHOWN=0: host copies showing pages a flight writes are passed by as clean behind it"
            );
        }
        on
    })
}

/// Tests: [`copy_shown_enabled`] (0 as the environment says, 1 off, 2 on).
#[cfg(test)]
static TEST_COPY_SHOWN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Tests: [`copy_shown_enabled`] off while it lives. Process-wide: for tests
/// that hold [`ModeGuard`], so no other flight test runs meanwhile. Tests of
/// other rules use it: every copy with mark bits that other tests leave
/// alive (direct title memory's spans, and copies of its pages) is one a
/// marking flight may write.
#[cfg(test)]
pub(crate) struct CopyShownOff(u8);

#[cfg(test)]
impl CopyShownOff {
    pub(crate) fn new() -> Self {
        Self(TEST_COPY_SHOWN.swap(1, Ordering::AcqRel))
    }
}

#[cfg(test)]
impl Drop for CopyShownOff {
    fn drop(&mut self) {
        TEST_COPY_SHOWN.store(self.0, Ordering::Release);
    }
}

/// Since the last frame report: pages added to flights' footprints for
/// showing, at another address, memory the flight writes, and footprints
/// taken as writing at unknown addresses because a host copy shows pages
/// they write ([`Writes::behind`]).
static ELSEWHERE: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// Whether the current preparation has an in-flight footprint to check.
pub(crate) fn has_ahead_footprint() -> bool {
    AHEAD_OF.with(|footprint| footprint.borrow().is_some())
}

/// Whether programs of a flight in the air that this thread prepares behind
/// read title memory through page tables (`TARPON_MEMORY_READS_KNOWN`):
/// then no page table is rewritten before it lands
/// ([`before_table_rewrite`]).
///
/// So too behind flights writing title memory at addresses known only at
/// their landing (`TARPON_SPEC_PREP=1`): their programs may read the
/// tables, and their copy-back reads the layout they ran with.
pub(crate) fn ahead_reads_tables() -> bool {
    AHEAD_OF.with(|w| {
        w.borrow()
            .as_ref()
            .is_some_and(|w| w.tables || w.unknown != 0)
    }) || shown_pending()
}

/// Before a preparation rewrites a page table (`crate::memory::prepare`):
/// lands the flights in the air first if programs of theirs read title
/// memory through page tables (`TARPON_MEMORY_READS_KNOWN`), as the GPU
/// reads the table while they run and their landing looks bits up in it.
pub(crate) fn before_table_rewrite() {
    if ahead_reads_tables() {
        land_ahead(Early::Tables);
    }
}

/// Whether refreshing any range in `ranges` of copy `copy` conflicts with the
/// flight currently in the air (`AHEAD_OF`).
pub(crate) fn conflicts_refresh(copy: usize, ranges: &[(usize, usize)]) -> bool {
    // `TARPON_GPU_ACCESS_PROOF=1`: memory the console's GPU only reads is
    // written by no flight, whole copies and unknown landings included.
    if !ranges.is_empty()
        && ranges
            .iter()
            .all(|&(from, to)| crate::gpu_access::proves_unwritten(from, to.saturating_sub(from)))
    {
        return false;
    }
    AHEAD_OF.with(|w| {
        w.borrow().as_ref().is_some_and(|w| {
            w.whole.contains(&copy) || ranges.iter().any(|&(from, to)| w.overlaps(from, to))
        })
    })
}

/// Whether declaring a GPU write on `[address, address + len)` of copy `copy`
/// conflicts with the flight currently in the air (`AHEAD_OF`).
pub(crate) fn conflicts_gpu_write(copy: usize, address: usize, len: usize) -> bool {
    AHEAD_OF.with(|w| {
        w.borrow().as_ref().is_some_and(|w| {
            w.whole.contains(&copy)
                || w.written.contains(&copy)
                || w.overlaps(address, address.saturating_add(len))
        })
    })
}

/// Before a preparation refreshes `[address, address + len)` of copy
/// `copy`: lands the flight in the air first if it writes there.
#[allow(dead_code)]
pub(crate) fn before_refresh(copy: usize, address: usize, len: usize) {
    if conflicts_refresh(copy, &[(address, address.saturating_add(len))]) {
        land_ahead(Early::Overlap);
    }
}

/// Before a preparation declares that its shaders write
/// `[address, address + len)` of copy `copy` (`Shadow::writing`).
#[allow(dead_code)]
pub(crate) fn before_gpu_write(copy: usize, address: usize, len: usize) {
    if conflicts_gpu_write(copy, address, len) {
        land_ahead(Early::Overlap);
    }
}

/// Before a preparation reads title memory on the CPU: `[address, address
/// + len)`, or anything (`None`, host work). `kind` and `label` name the
/// read for `TARPON_CPU_READS_BEHIND`'s report.
pub(crate) fn before_cpu_read(
    kind: cpu_reads::Kind,
    range: Option<(usize, usize)>,
    label: &'static str,
) {
    // `TARPON_GPU_ACCESS_PROOF=1`: a read of memory the console's GPU only
    // reads cannot see anything a flight in the air writes.
    if range.is_some_and(|(address, len)| crate::gpu_access::proves_unwritten(address, len)) {
        return;
    }
    cpu_reads::note(kind, range, label);
    crate::landfirst::set_reader(
        "CPU read of title memory",
        range.map(|(a, l)| (a, a.saturating_add(l))),
        || format!("{kind:?} ({label})"),
    );
    land_for_read(kind, range);
    // Not landed: the note is for no one.
    let _ = crate::landfirst::take_reader();
}

/// Lands the flights in the air if a read of `range` meets what they write.
fn land_for_read(kind: cpu_reads::Kind, range: Option<(usize, usize)>) {
    let hit = AHEAD_OF.with(|w| {
        w.borrow().as_ref().is_some_and(|w| {
            w.unknown != 0
                || range
                    .is_none_or(|(address, len)| w.overlaps(address, address.saturating_add(len)))
        })
    }) || shown_pending();
    if hit {
        cpu_reads::note_landed(kind);
        if crate::landfirst::on() && crate::landfirst::peek_reader().is_none() {
            crate::landfirst::set_reader("CPU read of title memory", range.map(|(a, l)| (a, a.saturating_add(l))), || {
                format!(
                    "{kind:?}{}",
                    if shown_pending() { ", a shown copy's refresh is pending" } else { "" }
                )
            });
        }
        land_ahead(Early::CpuRead);
    }
}

/// Before a host step runs in a preparation (`Step::Host`): what it touches
/// decides whether a flight in the air lands first. Undeclared work may
/// touch anything and lands it; with `TARPON_CPU_READS_BEHIND=1` work with
/// a declared footprint lands it only if it meets the flight.
pub(crate) fn before_host_step(touch: cpu_reads::Touch) {
    use cpu_reads::{Kind, Touch};
    let (kind, range) = match touch {
        Touch::Unknown => (Kind::HostUnknown, None),
        Touch::Nothing => (Kind::HostNothing, None),
        Touch::Budget(_) => (Kind::HostBudget, None),
        Touch::Reads(address, len) => (Kind::HostReads, Some((address, len))),
    };
    cpu_reads::note(kind, range, "host step");
    if !cpu_reads::on() {
        land_for_read(kind, None);
        return;
    }
    match touch {
        Touch::Unknown => land_for_read(kind, None),
        Touch::Nothing => {}
        Touch::Budget(at) => {
            if budget_in_air(at) {
                cpu_reads::note_hold(kind);
                cpu_reads::note_landed(kind);
                land_ahead(Early::CpuRead);
            }
        }
        Touch::Reads(address, len) => {
            if !crate::gpu_access::proves_unwritten(address, len) {
                land_for_read(kind, range);
            }
        }
    }
}

/// Whether a flight in the air holds a list that owns the indirect-work
/// budget word at `at`, which a host step of this preparation would zero.
fn budget_in_air(at: usize) -> bool {
    let Some((host, _)) = PREPARING_AHEAD.with(std::cell::Cell::get) else {
        return false;
    };
    // SAFETY: as in `land_ahead`: set by this thread's preparation, under
    // the lock that keeps the host alive.
    let host = unsafe { &*host };
    let state = host.flight.lock().unwrap_or_else(|e| e.into_inner());
    // The landing flight's lists too (step 1a.4): its landing may be
    // reading the word now; the caller lands it first, that is: waits.
    state
        .landing_view
        .as_ref()
        .is_some_and(|l| l.budget_words.contains(&at))
        || state
            .flights
            .iter()
            .any(|f| f.segments.iter().any(|s| s.budget_word() == Some(at)))
}

/// `TARPON_CPU_READS_BEHIND=1`: a title-memory read of this preparation
/// (`Step::Fill`, `Step::Snapshot`: `len` bytes at `src` into the list's
/// scratch at `dst`) that meets what the flight in the air writes is not
/// made now: it is queued on the newest flight in the air, whose landing
/// runs it once its writes are in title memory, and the new flight is
/// launched with the GPU wait for that landing. True where it was queued
/// (the caller makes no copy); false where it is to be made as ever (the
/// switch is off, the read meets nothing, or the flight writes at unknown
/// addresses).
pub(crate) fn defer_cpu_read(
    kind: cpu_reads::Kind,
    dst: usize,
    src: usize,
    len: usize,
    label: &'static str,
) -> bool {
    if !cpu_reads::on() || crate::gpu_access::proves_unwritten(src, len) {
        return false;
    }
    let hit = AHEAD_OF.with(|w| {
        w.borrow()
            .as_ref()
            .is_some_and(|w| w.unknown == 0 && w.overlaps(src, src.saturating_add(len)))
    });
    if !hit {
        return false;
    }
    let Some((host, _)) = PREPARING_AHEAD.with(std::cell::Cell::get) else {
        return false;
    };
    // SAFETY: as in `land_ahead`.
    let host = unsafe { &*host };
    let queued = {
        let mut state = host.flight.lock().unwrap_or_else(|e| e.into_inner());
        state.note_push_without_newest();
        match state.flights.back_mut() {
            Some(_) => {
                let epoch = ledger::epoch_for(state.flights.len() - 1, state.landing);
                let effect = ledger::Effect::Read(kind, cpu_reads::Queued { dst, src, len });
                let probe = ledger::note_probe(&effect);
                if let Some(newest) = state.flights.back_mut()
                    && newest.ledger.push(effect, epoch)
                {
                    ledger::note_queued_kind(probe);
                }
                true
            }
            None => false,
        }
    };
    if queued {
        cpu_reads::note(kind, Some((src, len)), label);
    }
    queued
}

/// `TARPON_FLIGHT_LEDGER`: the declared writes of this preparation into
/// host copies the flight in the air writes too (`Shadow::writing`) are
/// queued on the newest flight in the air, whose landing makes them after
/// its copy-back; the new flight waits for that landing on the GPU. True
/// where queued (the caller lands nothing); false where the flight is to be
/// landed as ever.
/// `owner`: the declaring preparation's (`super::preparing_owner`), whose
/// writes the landing makes for it.
pub(crate) fn defer_declared_writes(writes: &mut Vec<ledger::DeclaredWrite>, owner: u64) -> bool {
    if !ledger::active() || writes.is_empty() {
        return false;
    }
    let Some((host, _)) = PREPARING_AHEAD.with(std::cell::Cell::get) else {
        return false;
    };
    // SAFETY: as in `land_ahead`.
    let host = unsafe { &*host };
    let mut state = host.flight.lock().unwrap_or_else(|e| e.into_inner());
    state.note_push_without_newest();
    if state.flights.is_empty() {
        return false;
    }
    let epoch = ledger::epoch_for(state.flights.len() - 1, state.landing);
    let verify_key = writes.first().map(|(shadow, address, _, _)| {
        crate::refresh_verify::key_of(
            std::sync::Arc::as_ptr(shadow) as usize ^ 0x5752,
            *address,
            writes.len(),
        )
    });
    let effect = ledger::Effect::Writing(owner, std::mem::take(writes));
    let probe = ledger::note_probe(&effect);
    if let Some(newest) = state.flights.back_mut() {
        if crate::refresh_verify::on()
            && let Some(key) = verify_key
        {
            crate::refresh_verify::note_queued(key, newest.fence_value);
        }
        crate::pending_landing::note_fence(newest.fence_value);
        newest.ledger.push(effect, epoch);
    }
    ledger::note_queued_kind(probe);
    true
}

/// `TARPON_REFRESH_BEHIND_PARTS` ([`crate::pipeland::refresh_behind_parts`]).
fn refresh_behind_parts() -> (bool, bool) {
    static P: OnceLock<(bool, bool)> = OnceLock::new();
    *P.get_or_init(|| {
        let p = crate::pipeland::refresh_behind_parts(
            std::env::var("TARPON_REFRESH_BEHIND_PARTS").ok().as_deref(),
        );
        if p != (true, true) {
            eprintln!("tarpon-gpu: REFRESH_BEHIND runs only its {} part (TARPON_REFRESH_BEHIND_PARTS)", if p.0 { "defer" } else { "shown" });
        }
        p
    })
}

/// `TARPON_DEFERRED_LAND_AT_START=1` (diagnostic): a preparation that starts
/// behind flights, one of which carries effects queued on its landing, lands
/// them first.
fn land_at_start() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_DEFERRED_LAND_AT_START");
        if on {
            eprintln!("tarpon-gpu: a preparation lands flights carrying queued effects first (TARPON_DEFERRED_LAND_AT_START=1)");
        }
        on
    })
}

/// `TARPON_REFRESH_BEHIND=1` (off by default; needs
/// `TARPON_FLIGHT_LEDGER`): refreshes of host copies over memory the
/// flight in the air writes are queued on its landing, which copies the
/// bytes after its copy-back, and the new flight waits for that landing on
/// the GPU, instead of landing the flight on the preparing thread.
pub(crate) fn refresh_behind() -> bool {
    #[cfg(test)]
    match TEST_REFRESH_BEHIND.load(Ordering::Acquire) {
        1 => return false,
        2 => return ledger::active(),
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_REFRESH_BEHIND");
        if on {
            tracing::info!(
                "TARPON_REFRESH_BEHIND=1: refreshes of host copies over memory a flight in the air writes run at its \
                 landing (needs TARPON_FLIGHT_LEDGER)"
            );
        }
        on
    }) && ledger::active()
}

/// Tests: [`refresh_behind`] (0 as the environment says, 1 off, 2 on with the ledger).
#[cfg(test)]
pub(crate) static TEST_REFRESH_BEHIND: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// Preparations whose refreshes were queued on a landing (`defer_refreshes`),
/// all told (tests check the branch ran).
/// Launches that landed the flight they queued something on first because
/// their GPU wait did not reach it (`pending_landing::must_land`).
static LAUNCH_LANDED_FIRST: AtomicU64 = AtomicU64::new(0);

static REFRESHES_DEFERRED: AtomicU64 = AtomicU64::new(0);

/// Refreshes queued on a landing so far.
#[cfg(test)]
pub(crate) fn refreshes_deferred() -> u64 {
    REFRESHES_DEFERRED.load(Ordering::Relaxed)
}

/// `TARPON_REFRESH_BEHIND=1`: queues the refreshes `work` (copies over
/// what the flight in the air writes) on the newest flight in the air. True
/// where queued (the caller lands nothing and counts the ranges as
/// refreshed); false where the flight is to be landed as ever.
pub(crate) fn defer_refreshes(work: &[ledger::RefreshWork]) -> bool {
    if !refresh_behind() || !refresh_behind_parts().0 || work.is_empty() {
        return false;
    }
    let Some((host, _)) = PREPARING_AHEAD.with(std::cell::Cell::get) else {
        return false;
    };
    // SAFETY: as in `land_ahead`.
    let host = unsafe { &*host };
    let mut state = host.flight.lock().unwrap_or_else(|e| e.into_inner());
    state.note_push_without_newest();
    if state.flights.is_empty() {
        return false;
    }
    let epoch = ledger::epoch_for(state.flights.len() - 1, state.landing);
    REFRESHES_DEFERRED.fetch_add(1, Ordering::Relaxed);
    let effect = ledger::Effect::Refresh(work.to_vec());
    let probe = ledger::note_probe(&effect);
    if let Some(newest) = state.flights.back_mut() {
        if crate::refresh_verify::on()
            && let Some((shadow, ranges)) = work.first()
        {
            crate::refresh_verify::note_queued(
                crate::refresh_verify::key_of(
                    std::sync::Arc::as_ptr(shadow) as usize,
                    ranges.as_slice().first().map_or(0, |r| r.0),
                    work.len(),
                ),
                newest.fence_value,
            );
        }
        crate::pending_landing::note_fence(newest.fence_value);
        for (shadow, ranges) in work {
            crate::pending_landing::add(std::sync::Arc::as_ptr(shadow) as usize, ranges.as_slice());
        }
        newest.ledger.push(effect, epoch);
    }
    ledger::note_queued_kind(probe);
    true
}

/// Whether a read queued for the landing of the newest flight in the air
/// has a source overlapping `[from, to)`: a write there lands it first.
fn queued_reads_overlap(from: usize, to: usize) -> bool {
    let Some((host, _)) = PREPARING_AHEAD.with(std::cell::Cell::get) else {
        return false;
    };
    // SAFETY: as in `land_ahead`.
    let host = unsafe { &*host };
    let state = host.flight.lock().unwrap_or_else(|e| e.into_inner());
    // A read queued on the flight that is landing may be running now
    // (step 1a.4): a write there waits for that landing (lands it first).
    let landing = state.landing_view.as_ref().is_some_and(|l| {
        l.ledger_sources
            .iter()
            .any(|&(at, len)| at < to && from < at.saturating_add(len))
    });
    landing
        || state
            .flights
            .back()
            .is_some_and(|f| f.ledger.reads_overlap(from, to))
}

/// Whether `[from, to)` shares a byte with sorted, non-overlapping `spans`.
fn spans_overlap(spans: &[(usize, usize)], from: usize, to: usize) -> bool {
    let i = spans.partition_point(|&(_, end)| end <= from);
    spans
        .get(i)
        .is_some_and(|&(start, _)| start < to && from < to)
}

/// What [`before_texture_uploads`] decided.
pub(super) struct TextureUploads {
    /// The flights in the air were landed first.
    pub(super) landed: bool,
    /// The pre-verified upload work of a preparation that did not land
    /// ([`crate::bindless::collect_checked_work`]).
    pub(super) checked: Option<Vec<crate::bindless::UploadItem>>,
    /// The textures the submission stages now: those of its lists less the
    /// ones queued for a landing (`TARPON_STAGING_BEHIND=1`); none where
    /// nothing was queued.
    pub(super) now: Option<Vec<crate::bindless::UploadItem>>,
    /// `TARPON_STAGING_WRITTEN`: textures it stages although they are
    /// queued on the landing too, each with where its upload is to be told
    /// ([`staging_behind::PrepStaged`]).
    pub(super) prep_staged: Vec<(
        Arc<crate::texture::Staging>,
        Arc<staging_behind::PrepStaged>,
    )>,
}

impl TextureUploads {
    fn landed() -> Self {
        Self {
            landed: true,
            checked: None,
            now: None,
            prep_staged: Vec::new(),
        }
    }

    fn unchanged() -> Self {
        Self {
            landed: false,
            checked: None,
            now: None,
            prep_staged: Vec::new(),
        }
    }
}

/// `TARPON_STAGING_WRITTEN`: whether a texture a preparation would queue
/// for the landing of the flight in the air is staged by the preparation
/// instead (and queued for a look only): its own tracker says pages of it
/// changed already. An untracked texture (compared at every refresh, never
/// clean) stays queued as before.
fn staged_by_prep(staging: &crate::texture::Staging) -> bool {
    staging.clean_marks().is_some() && staging.maybe_changed()
}

/// Lands a flight before texture staging reads bytes that its copy-back can
/// change, or returns the pre-verified upload work when every direct and
/// bindless texture source (including currently-clean heap textures whose
/// title memory or alias pages could be dirtied by copy-back) is disjoint from
/// the in-flight writes.
///
/// With `TARPON_STAGING_BEHIND=1` the direct textures whose memory meets the
/// writes do not land the flight: they are queued on it and staged by its
/// landing ([`staging_behind`]).
///
/// When `TARPON_HEAP_WORKER` is enabled, keeps the conservative landing for
/// heap uploads because the background worker reads title memory outside this
/// check.
pub(super) fn before_texture_uploads(
    heaps: &[Arc<crate::bindless::Viewed>],
    textures: &[crate::bindless::UploadItem],
) -> TextureUploads {
    use staging_behind::Held;
    if cpu_reads::active() {
        for (staging, _) in textures {
            let (address, len) = staging.memory_range();
            cpu_reads::note(
                cpu_reads::Kind::TextureStaging,
                Some((address, len)),
                "texture staging",
            );
        }
    }
    let behind = staging_behind::mode();
    // `TARPON_LANDFIRST_WHY=1`: the note for the land-first a path below makes.
    let note_up = |what: &str, first: Option<(usize, usize)>| {
        if !crate::landfirst::on() {
            return;
        }
        let first = first.or_else(|| textures.first().map(|(s, _)| s.memory_range()));
        crate::landfirst::set_reader(
            "texture upload staging (CPU reads texture pages)",
            first.map(|(a, l)| (a, a.saturating_add(l))),
            || {
                format!(
                    "{what}: {} textures, {} heaps{}",
                    textures.len(),
                    heaps.len(),
                    if shown_pending() { ", a shown copy's refresh is pending" } else { "" }
                )
            },
        );
    };
    // `TARPON_SPEC_PREP=1`: what a landing writes at unknown addresses
    // may be a texture's.
    let unknown = AHEAD_OF.with(|w| w.borrow().as_ref().is_some_and(|w| w.unknown != 0))
        || shown_pending();
    if unknown && (!heaps.is_empty() || !textures.is_empty()) {
        if behind != staging_behind::Mode::Off {
            staging_behind::note_held(Held::Unknown);
        }
        cpu_reads::note_landed(cpu_reads::Kind::TextureStaging);
        note_up(
            if shown_pending() {
                "the flights' written pages are shown by a host copy"
            } else {
                "the flights write at unknown addresses"
            },
            None,
        );
        land_ahead(Early::CpuRead);
        return TextureUploads::landed();
    }
    let expanded = AHEAD_OF.with(|w| {
        w.borrow()
            .as_ref()
            .filter(|writes| !writes.spans.is_empty())
            .map(Writes::texture_spans)
    });
    let Some(expanded) = expanded else {
        return TextureUploads::unchanged();
    };
    if crate::heap_worker::on() && (!heaps.is_empty() || crate::heap_worker::has_ready()) {
        if behind != staging_behind::Mode::Off {
            staging_behind::note_held(Held::Worker);
        }
        cpu_reads::note_landed(cpu_reads::Kind::TextureHeaps);
        note_up("the heap worker reads title memory on its own", None);
        land_ahead(Early::CpuRead);
        return TextureUploads::landed();
    }
    let meets = |staging: &crate::texture::Staging| {
        let (address, len) = staging.memory_range();
        expanded.meets(address, address.saturating_add(len))
    };
    let mut now = None;
    let mut list_late: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let written = behind == staging_behind::Mode::On && staging_behind::written_only();
    let mut prep_staged: Vec<(
        Arc<crate::texture::Staging>,
        Arc<staging_behind::PrepStaged>,
    )> = Vec::new();
    if behind != staging_behind::Mode::Off {
        // The textures of this submission that meet what the flights write,
        // each once; those the title's CPU never uploads (`host_written`)
        // are not staged by anyone.
        let mut seen = std::collections::HashSet::new();
        let mut met: Vec<&crate::bindless::UploadItem> = Vec::new();
        for item in textures {
            if !item.1.host_written.load(Ordering::Relaxed)
                && meets(&item.0)
                && seen.insert(Arc::as_ptr(&item.0) as usize)
            {
                met.push(item);
            }
        }
        if !met.is_empty() {
            let bound_only = AHEAD_OF.with(|w| {
                w.borrow().as_ref().map_or(0, |w| {
                    met.iter()
                        .filter(|(s, _)| {
                            let (address, len) = s.memory_range();
                            !spans_overlap(&w.exact, address, address.saturating_add(len))
                        })
                        .count()
                })
            });
            let changed = met.iter().filter(|(s, _)| s.maybe_changed()).count();
            let stagings: Vec<&crate::texture::Staging> = met.iter().map(|(s, _)| &**s).collect();
            staging_behind::note_prep(&stagings, bound_only, changed);
        }
        if behind == staging_behind::Mode::On && !met.is_empty() {
            let prep: Vec<Option<Arc<staging_behind::PrepStaged>>> = met
                .iter()
                .map(|(s, _)| {
                    (written && staged_by_prep(s))
                        .then(|| Arc::new(staging_behind::PrepStaged::default()))
                })
                .collect();
            let queued = defer_staging(&met, false, &prep);
            if queued {
                staging_behind::note_queued(met.len());
                // Those the preparation stages stay in its own list.
                list_late = met
                    .iter()
                    .zip(&prep)
                    .filter(|(_, p)| p.is_none())
                    .map(|((s, _), _)| Arc::as_ptr(s) as usize)
                    .collect();
                for ((s, _), p) in met.iter().zip(prep) {
                    if let Some(p) = p {
                        prep_staged.push((s.clone(), p));
                    }
                }
                now = Some(
                    textures
                        .iter()
                        .filter(|(s, _)| !list_late.contains(&(Arc::as_ptr(s) as usize)))
                        .cloned()
                        .collect::<Vec<_>>(),
                );
            } else {
                staging_behind::note_held(Held::NoQueue);
            }
        }
    }
    let rest: &[crate::bindless::UploadItem] = now.as_deref().unwrap_or(textures);
    // With the switch on a texture the title's CPU never uploads
    // (`host_written`) is staged by no one: it holds nothing.
    let holds = |(staging, copy): &crate::bindless::UploadItem| {
        meets(staging)
            && !(behind == staging_behind::Mode::On && copy.host_written.load(Ordering::Relaxed))
    };
    if now.is_none() && textures.iter().any(holds) {
        cpu_reads::note_landed(cpu_reads::Kind::TextureStaging);
        note_up(
            "a texture's memory meets what the flights write (staging behind off or no queue)",
            textures.iter().find(|t| holds(t)).map(|(s, _)| s.memory_range()),
        );
        land_ahead(Early::CpuRead);
        return TextureUploads::landed();
    }
    if heaps.is_empty() {
        return TextureUploads {
            landed: false,
            checked: None,
            now,
            prep_staged,
        };
    }
    // `TARPON_STAGING_BEHIND=1`: a texture a heap views that meets the
    // writes is queued for the landing like a list's, instead of landing the
    // flight.
    let mut heap_late: Vec<crate::bindless::UploadItem> = Vec::new();
    let queue_heaps = behind == staging_behind::Mode::On;
    match crate::bindless::collect_checked_work(
        heaps,
        rest,
        |address, len| expanded.meets(address, address.saturating_add(len)),
        queue_heaps.then_some(&mut heap_late),
    ) {
        Ok(mut work) if !heap_late.is_empty() => {
            // A texture the lists read as well is queued already.
            heap_late.retain(|(s, _)| !list_late.contains(&(Arc::as_ptr(s) as usize)));
            let met: Vec<&crate::bindless::UploadItem> = heap_late.iter().collect();
            let stagings: Vec<&crate::texture::Staging> = met.iter().map(|(s, _)| &**s).collect();
            staging_behind::note_heap_prep(&stagings);
            // The normal upload leaves a texture a heap views readable by
            // shaders (no list's prelude does it for those); the landing's
            // copies leave it in the state found: queued only where that
            // already is the readable one.
            let readable = |(_, copy): &&crate::bindless::UploadItem| {
                copy.state.load(Ordering::Relaxed)
                    == copy.legal_state(crate::backend::TextureState::SHADER_RESOURCE.0)
            };
            // `TARPON_FLIGHT_LEDGER`: a texture in another state is moved to
            // the readable one by the landing's own list (its recorded state
            // is that one from now: nothing of the flights behind the
            // landing runs before it), as the normal upload leaves it.
            let unreadable = !met.iter().all(readable);
            // `TARPON_STAGING_WRITTEN`: one already readable whose pages
            // changed already is staged by the normal upload too (which
            // leaves it readable, as found) and queued for a look only.
            let prep: Vec<Option<Arc<staging_behind::PrepStaged>>> = met
                .iter()
                .map(|item| {
                    (written && readable(item) && staged_by_prep(&item.0))
                        .then(|| Arc::new(staging_behind::PrepStaged::default()))
                })
                .collect();
            if unreadable && !ledger::active() {
                staging_behind::note_held(Held::Heaps);
                cpu_reads::note_landed(cpu_reads::Kind::TextureHeaps);
                note_up("a heap texture is not in the readable state and the ledger is off", None);
                land_ahead(Early::CpuRead);
                TextureUploads {
                    landed: true,
                    checked: None,
                    now,
                    prep_staged,
                }
            } else if met.is_empty() || defer_staging(&met, unreadable, &prep) {
                staging_behind::note_queued(met.len());
                for (item, p) in met.iter().zip(prep) {
                    if let Some(p) = p {
                        work.push((item.0.clone(), item.1.clone()));
                        prep_staged.push((item.0.clone(), p));
                    }
                }
                TextureUploads {
                    landed: false,
                    checked: Some(work),
                    now,
                    prep_staged,
                }
            } else {
                staging_behind::note_held(Held::NoQueue);
                cpu_reads::note_landed(cpu_reads::Kind::TextureHeaps);
                note_up("a heap texture's staging cannot be queued on the landing", None);
                land_ahead(Early::CpuRead);
                TextureUploads {
                    landed: true,
                    checked: None,
                    now,
                    prep_staged,
                }
            }
        }
        Ok(work) => TextureUploads {
            landed: false,
            checked: Some(work),
            now,
            prep_staged,
        },
        Err(()) => {
            cpu_reads::note(cpu_reads::Kind::TextureHeaps, None, "texture heap scan");
            cpu_reads::note_landed(cpu_reads::Kind::TextureHeaps);
            if behind != staging_behind::Mode::Off {
                staging_behind::note_held(Held::Heaps);
            }
            note_up("the heap scan could not be proven disjoint from what the flights write", None);
            land_ahead(Early::CpuRead);
            TextureUploads {
                landed: true,
                checked: None,
                now,
                prep_staged,
            }
        }
    }
}

/// `TARPON_STAGING_BEHIND=1`: queues the staging of `met` (textures whose
/// memory meets what the flights in the air write) on the newest flight in
/// the air, whose landing stages them. True where it was queued; false where
/// the flight is to be landed as ever (no flight to queue on, or no queue for
/// the copies).
///
/// `prep` (by `met`'s index, or empty): `TARPON_STAGING_WRITTEN`'s record of
/// a texture the preparation stages too ([`staging_behind::Late::prep`]).
fn defer_staging(
    met: &[&crate::bindless::UploadItem],
    to_readable: bool,
    prep: &[Option<Arc<staging_behind::PrepStaged>>],
) -> bool {
    let Some((host, _)) = PREPARING_AHEAD.with(std::cell::Cell::get) else {
        return false;
    };
    // SAFETY: as in `land_ahead`.
    let host = unsafe { &*host };
    if !staging_behind::available(host) {
        return false;
    }
    let readable = |copy: &Arc<crate::resource::HostTexture>| {
        copy.legal_state(crate::backend::TextureState::SHADER_RESOURCE.0)
    };
    let late: Vec<staging_behind::Late> = met
        .iter()
        .enumerate()
        .map(|(i, (staging, copy))| {
            let rest = copy.state.load(Ordering::Relaxed);
            staging_behind::Late {
                staging: staging.clone(),
                copy: copy.clone(),
                // Where the preparation found the texture: the state the new
                // flight's prelude moves it from.
                rest,
                after: if to_readable { readable(copy) } else { rest },
                prep: prep.get(i).cloned().flatten(),
                census: if gpustage_census::on() {
                    let (a, n) = staging.memory_range();
                    AHEAD_OF.with(|w| {
                        w.borrow()
                            .as_ref()
                            .map_or(0, |w| w.census_mask(a, a.saturating_add(n)))
                    })
                } else {
                    0
                },
            }
        })
        .collect();
    let staged_too = late.iter().filter(|l| l.prep.is_some()).count();
    let mut state = host.flight.lock().unwrap_or_else(|e| e.into_inner());
    state.note_push_without_newest();
    // `TARPON_D3D12_CPU_WAIT_ALL_LANES`: a flight that waits on the GPU for
    // a landing at or after this flight's holds the staging lane's queue too;
    // the staging copies queued on this flight would stand behind that wait
    // and the landing would wait for them: not queued, the caller lands first.
    if let Some(newest) = state.flights.back()
        && super::overlap::lane_blocks_staging(newest.fence_value)
    {
        super::overlap::add(super::overlap::Count::StagingBlocked, 1);
        return false;
    }
    match state.flights.back_mut() {
        Some(_) => {
            let epoch = ledger::epoch_for(state.flights.len() - 1, state.landing);
            if to_readable {
                for l in &late {
                    l.copy.state.store(l.after, Ordering::Relaxed);
                }
            }
            staging_behind::note_prep_staged(staged_too);
            if let Some(newest) = state.flights.back_mut() {
                for l in late {
                    let effect = ledger::Effect::Stage(l);
                    let kind_probe = ledger::note_probe(&effect);
                    if newest.ledger.push(effect, epoch) {
                        ledger::note_queued_kind(kind_probe);
                    }
                }
            }
            true
        }
        None => false,
    }
}

/// Lands the flights in the air first if this thread prepares one behind
/// them and `why` needs the GPU done with them; nothing otherwise.
#[track_caller]
pub(crate) fn land_ahead(why: Early) {
    let site = std::panic::Location::caller().line();
    // A landing can `Viewed::set` on a heap whose lock `bindless::refresh*`
    // holds on this thread (non-reentrant): self-deadlock (15 Dec 2026).
    debug_assert!(
        !crate::bindless::in_viewed_lock(),
        "land_ahead called while a Viewed lock is held"
    );
    if crate::bindless::in_viewed_lock() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| eprintln!("tarpon: land_ahead called while a Viewed lock is held"));
    }
    // `TARPON_LANDFIRST_WHY=1`: the reader noted for this call, taken either way.
    let reader = if crate::landfirst::on() {
        crate::landfirst::take_reader()
    } else {
        None
    };
    let Some((host, submitted)) = PREPARING_AHEAD.with(std::cell::Cell::get) else {
        return;
    };
    // SAFETY: set by `execute_flight1` around its preparation, on this
    // thread, which holds the lock `submitted` is behind and does not
    // otherwise touch it until it clears the cell.
    let (host, submitted) = unsafe { (&*host, &mut *submitted) };
    if host.has_in_flight() {
        // Described before the footprint is taken out below.
        let census = crate::landfirst::on().then(|| landfirst_key(why, site, reader.as_ref()));
        AHEAD[2 + why as usize].fetch_add(1, Ordering::Relaxed);
        ledger::note_hold(why);
        LANDED_FOR.with(|c| c.set(Some(why)));
        PREPARING_AHEAD.with(|c| c.set(None));
        AHEAD_OF.with(|w| w.borrow_mut().take());
        gpustage_census::begin_land();
        let landing = std::time::Instant::now();
        let prepared = PREP_AT
            .with(|c| c.get())
            .map(|at| landing.duration_since(at));
        {
            let _t = super::launchwaits::time(super::launchwaits::Site::LandAhead);
            let _by = super::launchwaits::time_caller(std::panic::Location::caller(), true);
            host.finish_flight_locked_for(submitted, None, None, Some(why));
        }
        crate::frame_note::note(crate::frame_note::Kind::Landing, landing.elapsed());
        PREP_LANDING_US.with(|c| c.set(c.get() + landing.elapsed().as_micros() as u64));
        match why {
            Early::InPlace => {
                gpustage_census::end_land("InPlace", landing.elapsed().as_micros() as u64)
            }
            Early::CpuRead => {
                gpustage_census::end_land("CpuRead", landing.elapsed().as_micros() as u64)
            }
            _ => {}
        }
        note_land_site(site, why, prepared.unwrap_or_default(), landing.elapsed());
        if let Some(key) = census {
            crate::landfirst::record(key, landing.elapsed().as_micros() as u64);
        }
    }
}

/// `TARPON_LANDFIRST_WHY=1`: the line of the census for a land-first at `site` for `why`, read by `reader`:
/// what the flights in the air write ([`Writes`], by the tags of what put each span there) and what memory the
/// read meets of it (or, with no range to meet, the host copy shown, the in-place writes, the read's own memory).
fn landfirst_key(why: Early, site: u32, reader: Option<&crate::landfirst::Reader>) -> crate::landfirst::Key {
    use crate::landfirst::{classify, rt_kind_in, size, tag, tags_summary};
    let (writer, region) = AHEAD_OF.with(|w| {
        let w = w.borrow();
        let Some(w) = w.as_ref() else {
            return (
                "(no footprint: the flights' writes are not known, they land first by default)".to_owned(),
                reader
                    .and_then(|r| r.range)
                    .map_or_else(String::new, |(a, b)| format!("the read: {}", classify(a, b))),
            );
        };
        // What of the footprint the read meets (the first span), by the spans, or only through an alias page.
        let meeting = reader.and_then(|r| r.range).and_then(|(from, to)| {
            if from >= to {
                return None;
            }
            let first = w.spans.partition_point(|&(_, end)| end <= from);
            match w.spans.get(first) {
                Some(&(a, b)) if a < to => Some((a.max(from), b.min(to), false)),
                _ => w.overlaps(from, to).then_some((from, to, true)),
            }
        });
        let mut parts: Vec<String> = Vec::new();
        let names: Vec<String> = Unknown::ALL
            .into_iter()
            .filter(|&u| w.unknown & (1 << u as u8) != 0)
            .map(|u| format!("{u:?}"))
            .collect();
        if !names.is_empty() {
            parts.push(format!("landing writes at unknown addresses ({})", names.join("+")));
        }
        if shown_pending() {
            parts.push("a host copy shows the pages they write (its refresh is queued on the landing)".into());
        }
        parts.push(format!(
            "footprint {} spans, {} whole copies{}{}",
            w.spans.len(),
            w.whole.len(),
            if w.marks { ", shaders mark what they write" } else { "" },
            if w.in_place { ", writes into memory read in place at the landing" } else { "" },
        ));
        let tags = tags_summary(&w.tags, meeting.map(|(a, b, _)| (a, b)));
        if !tags.is_empty() {
            parts.push(tags);
        }
        let region = if let Some((a, b, alias)) = meeting {
            let rt = rt_kind_in(a, b).map(|(k, ..)| k);
            parts.push(match rt {
                Some(_) => "the memory the read meets is written by the RT stage (a registered destination)".to_owned(),
                None => "the memory the read meets is written by title dispatches / landing writes (tags above)".to_owned(),
            });
            format!(
                "read meets the writes{} at {a:#x}..{b:#x} ({}): {}",
                if alias { " through an alias page" } else { "" },
                size((b - a) as u64),
                classify(a, b)
            )
        } else if let Some((copy, from, to)) = w.copy_shown() {
            let (start, len) = copy.range();
            format!(
                "host copy shown {start:#x}+{} meets the writes at {from:#x}..{to:#x}: {}",
                size(len),
                classify(start as usize, (start + len) as usize)
            )
        } else if let Some(&(a, b, _)) = w.tags.iter().find(|t| t.2 == tag::BOP_IN_PLACE) {
            let n = w.tags.iter().filter(|t| t.2 == tag::BOP_IN_PLACE).count();
            format!("{n} in-place bottom-of-pipe writes, the first at {a:#x}..{b:#x}: {}", classify(a, b))
        } else if let Some((a, b)) = reader.and_then(|r| r.range) {
            format!("the read, not meeting the footprint: {}", classify(a, b))
        } else {
            String::new()
        };
        (parts.join("; "), region)
    });
    crate::landfirst::Key {
        site: format!("flight.rs:{site} ({why:?})"),
        reader: reader.map_or_else(
            || "(not noted at this site)".to_owned(),
            |r| {
                if r.detail.is_empty() {
                    r.kind.to_owned()
                } else {
                    format!("{}: {}", r.kind, r.detail)
                }
            },
        ),
        writer,
        region,
    }
}

thread_local! {
    /// When this thread began preparing behind the flights in the air.
    static PREP_AT: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
    /// Microseconds this preparation spent landing flights (`land_ahead`).
    static PREP_LANDING_US: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Per `land_ahead` call site (line in this file) since the last frame
/// report: landings, the preparation time spent before them, and the
/// landings' own time, in microseconds.
static LAND_SITES: std::sync::Mutex<Vec<LandSite>> = std::sync::Mutex::new(Vec::new());

/// One [`LAND_SITES`] entry: line, reason, landings, microseconds prepared before, microseconds landing.
type LandSite = (u32, Early, u64, u64, u64);

/// Whole preparations that began behind a flight in the air and ended up
/// landing it (count, microseconds from the start to the end of the
/// preparation, landing time inside that), and those that stayed behind.
static BEHIND_PREPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn note_land_site(
    site: u32,
    why: Early,
    prepared: std::time::Duration,
    landing: std::time::Duration,
) {
    let mut sites = LAND_SITES.lock().unwrap_or_else(|e| e.into_inner());
    let (p, l) = (prepared.as_micros() as u64, landing.as_micros() as u64);
    match sites.iter_mut().find(|e| e.0 == site) {
        Some(e) => {
            e.2 += 1;
            e.3 += p;
            e.4 += l;
        }
        None => sites.push((site, why, 1, p, l)),
    }
}

/// The per-site landing lines of the frame report.
fn report_land_sites(frames: f64) {
    let mut sites = std::mem::take(&mut *LAND_SITES.lock().unwrap_or_else(|e| e.into_inner()));
    let b = BEHIND_PREPS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed));
    if sites.is_empty() && b[0] + b[3] == 0 {
        return;
    }
    sites.sort_by_key(|e| std::cmp::Reverse(e.4));
    let per = |n: u64| n as f64 / frames.max(f64::MIN_POSITIVE);
    let ms = |us: u64| per(us) / 1000.0;
    let list = sites
        .iter()
        .take(10)
        .map(|&(site, why, n, p, l)| {
            format!(
                "flight.rs:{site} ({why:?}) {:.2}x, {:.2} ms prepared before, {:.2} ms landing",
                per(n),
                ms(p),
                ms(l)
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    tracing::info!(
        "preparations behind a flight that landed it first per frame: {:.2}, {:.2} ms whole (of it landing {:.2} ms, \
         the rest, {:.2} ms, is preparation redone or run after the landing); stayed behind {:.2}, {:.2} ms; \
         landings by site: {list}",
        per(b[0]),
        ms(b[1]),
        ms(b[2]),
        ms(b[1].saturating_sub(b[2])),
        per(b[3]),
        ms(b[4]),
    );
}

/// Before a preparation's title copies (buffer copies the title recorded,
/// done on the CPU while preparing): the flights in the air land first.
/// With `TARPON_SPEC_PREP=1` behind flights whose writes are known, each
/// copy asks instead ([`before_title_copy`]).
pub(crate) fn before_title_copies() {
    let known = spec_prep_enabled()
        && AHEAD_OF.with(|w| w.borrow().as_ref().is_some_and(|w| w.unknown == 0));
    if !known {
        crate::landfirst::set_reader("title buffer copy done on the CPU", None, || {
            "every copy lands the flights (TARPON_SPEC_PREP off or unknown landing writes)".into()
        });
        land_ahead(Early::TitleCopy);
    }
}

/// `TARPON_SPEC_PREP=1`, before a title copy of `len` bytes from `src` to
/// `dst` behind flights in the air whose writes are known: they land first
/// if the copy reads or writes what they write, writes memory the GPU
/// reads in place (zero-copy buffers, direct title memory), or touches
/// memory shown at two addresses. Otherwise the copy runs while they are in
/// the air: its source is not what their landing writes, and they read
/// host copies, not title memory. Returns whether they are still in the
/// air, when the copy's destination must be held ([`title_copied_ahead`]).
pub(crate) fn before_title_copy(dst: usize, src: usize, len: usize) -> bool {
    use crate::spec_prep::Count;
    let (dst_end, src_end) = (dst.saturating_add(len), src.saturating_add(len));
    let hit = AHEAD_OF.with(|w| {
        w.borrow().as_ref().map(|w| {
            if w.unknown != 0 {
                Some(Count::CopiesLandedUnknown)
            } else if shown_pending() {
                Some(Count::CopiesLandedShown)
            } else if w.overlaps(dst, dst_end) || w.overlaps(src, src_end) {
                Some(Count::CopiesLandedWrites)
            } else if queued_reads_overlap(dst, dst_end) {
                cpu_reads::note_source_written();
                Some(Count::CopiesLandedWrites)
            } else if crate::shadow::has_aliased_overlap(dst as u64, dst_end as u64) {
                Some(Count::CopiesLandedInPlace)
            } else if crate::watch::aliased(dst, len) || crate::watch::aliased(src, len) {
                Some(Count::CopiesLandedShown)
            } else {
                None
            }
        })
    });
    match hit {
        None => false,
        Some(Some(why)) => {
            crate::spec_prep::add(Count::CopiesLanded, 1);
            crate::spec_prep::add(why, 1);
            crate::landfirst::set_reader(
                "title buffer copy done on the CPU",
                Some((dst, dst_end)),
                || format!("source {src:#x}..{src_end:#x}: {why:?}"),
            );
            land_ahead(Early::TitleCopy);
            false
        }
        Some(None) => {
            crate::spec_prep::add(Count::CopiesAhead, 1);
            true
        }
    }
}

/// A title copy into `[dst, dst + len)` ran while flights are in the air
/// ([`before_title_copy`]): its bytes are for after them, and they may read
/// the host copies of that memory, so none of them is refreshed, and
/// nothing else reads it on the CPU, before they land (held as what they
/// write).
pub(crate) fn title_copied_ahead(dst: usize, len: usize) {
    AHEAD_OF.with(|w| {
        if let Some(w) = w.borrow_mut().as_mut() {
            w.hold(dst, dst.saturating_add(len));
        }
    });
}

/// Tests: PIPELAND2's negative control. The shown copies' bit leaves the
/// footprint but no refresh is queued (nor looked for again): the flight
/// behind must then read the copy without the landing's write.
#[cfg(test)]
pub(crate) static TEST_SHOWN_BROKEN: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

thread_local! {
    /// PIPELAND2 (`TARPON_PIPELAND=shown`): the footprint of the flights a
    /// preparation on this thread queued the shown copies' refresh behind
    /// ([`shown_queue_at_start`]), for the look after its lists' steps
    /// ([`shown_again`]).
    static SHOWN_QUEUED: std::cell::RefCell<Option<Writes>> = const { std::cell::RefCell::new(None) };
    /// How many copies' refresh the look queued, and the host copies' generation at it
    /// ([`shown_pending_decision`]).
    static SHOWN_QUEUED_COPIES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static SHOWN_QUEUED_GENERATION: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether this thread's preparation queued the shown copies' refresh on the
/// newest flight ([`shown_queue_at_start`]) and nothing has landed it since
/// ([`shown_again`] takes the mark): the copies' bytes, and everything a
/// scan of them builds (views and slots from a heap, a page table), are the
/// old ones until that landing, and nothing settles them after it. A step
/// that reads them on the CPU lands the flights first
/// ([`land_if_shown_pending`]).
pub(crate) fn shown_pending() -> bool {
    let queued = SHOWN_QUEUED.with(|c| c.borrow().is_some());
    if !queued || !shown_untracked_free() {
        return queued;
    }
    shown_pending_decision(
        SHOWN_QUEUED_COPIES.with(std::cell::Cell::get),
        SHOWN_QUEUED_GENERATION.with(std::cell::Cell::get),
        crate::shadow::generation(),
    )
}

/// `TARPON_SHOWN_UNTRACKED_FREE=1` (default off): a queued look at the copies that show what the flights write
/// ([`shown_queue_at_start`]) that found no tracked copy to refresh (`queued_copies` 0: only copies with no write
/// tracking show those pages) leaves nothing pending, unless a host copy was made or dropped since the look
/// (`generation`): the tracked copies are the only ones a preparation passes by as clean, so only their stale
/// bytes (and what a scan of them builds) are a reason to land the flights for a CPU read; an untracked copy is
/// never clean and a refresh of it that meets what the flights write is queued or landed as for any copy.
pub(crate) fn shown_pending_decision(queued_copies: u64, generation_at_look: u64, generation_now: u64) -> bool {
    queued_copies > 0 || generation_now != generation_at_look
}

/// `TARPON_SHOWN_UNTRACKED_FREE=1`.
pub(crate) fn shown_untracked_free() -> bool {
    #[cfg(test)]
    match TEST_SHOWN_FREE.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    // Toggled by `TARPON_AB`: the decision comes from this thread's own look, so a flip
    // between preparations leaves nothing behind.
    static SW: crate::ab::Switch = crate::ab::Switch::new("TARPON_SHOWN_UNTRACKED_FREE");
    SW.on()
}

/// Tests: [`shown_untracked_free`]: 0 as the environment, 1 off, 2 on.
#[cfg(test)]
pub(crate) static TEST_SHOWN_FREE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Lands the flights in the air if the shown copies' refresh is queued on
/// them ([`shown_pending`]): the caller reads what they write on the CPU.
pub(crate) fn land_if_shown_pending(why: Early) {
    if shown_pending() {
        crate::landfirst::set_reader("host step that builds views, slots or tables from copies", None, || {
            "a shown copy's refresh is pending".into()
        });
        land_ahead(why);
    }
}

/// Pushes `work` (refreshes of host copies) on the ledger of the newest
/// flight in the air, as [`defer_refreshes`] does: false (nothing queued)
/// with no flight in the air (none, or only a landing one: its ledger went
/// with it).
fn push_refreshes(state: &mut FlightState, work: Vec<ledger::RefreshWork>) -> bool {
    state.note_push_without_newest();
    if state.flights.is_empty() {
        return false;
    }
    let epoch = ledger::epoch_for(state.flights.len() - 1, state.landing);
    REFRESHES_DEFERRED.fetch_add(1, Ordering::Relaxed);
    let verify_key = work.first().map(|(shadow, ranges)| {
        crate::refresh_verify::key_of(
            std::sync::Arc::as_ptr(shadow) as usize,
            ranges.as_slice().first().map_or(0, |r| r.0),
            work.len(),
        )
    });
    let put_off: Vec<ledger::RefreshWork> = work.clone();
    let effect = ledger::Effect::Refresh(work);
    let probe = ledger::note_probe(&effect);
    if let Some(newest) = state.flights.back_mut() {
        if crate::refresh_verify::on()
            && let Some(key) = verify_key
        {
            crate::refresh_verify::note_queued(key, newest.fence_value);
        }
        crate::pending_landing::note_fence(newest.fence_value);
        for (shadow, ranges) in &put_off {
            crate::pending_landing::add(std::sync::Arc::as_ptr(shadow) as usize, ranges.as_slice());
        }
        newest.ledger.push(effect, epoch);
    }
    ledger::note_queued_kind(probe);
    true
}

/// PIPELAND2 (`TARPON_PIPELAND=shown`), at the start of a preparation
/// behind the flights in the air whose footprint `all` (sealed, as
/// [`Writes::behind`] made it) has a host copy showing what they write as
/// its only unknown write ([`Unknown::CopyShown`]): every such copy's
/// refresh over what they write goes on the newest flight's ledger, and
/// the bit leaves `all`, so the preparation neither settles nor lands them.
///
/// Why exact: the copy's bytes there change only by those landings'
/// copy-backs (its tracker hears of them then); the ledger runs at the
/// newest flight's landing, after the copy-backs of every flight ahead
/// (landings come in fence order, one at a time), and copies what its
/// tracker took as changed ([`crate::shadow::Shadow::update_ranges`]), as
/// the settle's asking again did after the landing. This flight's launch
/// waits on the GPU for that landing (its ledger is not empty: the queued
/// wait), so none of its shaders reads the copy before. Everything else of
/// the footprint is known by address and kept off as behind any flight with
/// known writes. A copy made, or passed by, after this look is taken by
/// [`shown_again`]. Returns whether it queued.
fn shown_queue_at_start(state: &mut FlightState, all: &mut Writes) -> bool {
    let bit = 1u8 << Unknown::CopyShown as u8;
    #[cfg(test)]
    let broken = TEST_SHOWN_BROKEN.load(Ordering::Acquire);
    #[cfg(not(test))]
    let broken = false;
    let config = crate::pipeland::config();
    let started = std::time::Instant::now();
    let mut copies = 0u64;
    let queued =
        crate::pipeland::shown_queues(all.unknown, bit, config.shown, refresh_behind() && refresh_behind_parts().1, || {
            let work = if broken {
                Vec::new()
            } else {
                all.copies_shown()
            };
            copies = work.len() as u64;
            // Nothing tracked shows their pages (a copy with no write tracking
            // only): nothing can be passed by as clean.
            work.is_empty() || push_refreshes(state, work)
        });
    if config.shown && all.unknown != 0 {
        crate::pipeland::note_shown(
            crate::pipeland::ShownAt::FindUs,
            started.elapsed().as_micros() as u64,
        );
    }
    if queued {
        all.unknown &= !bit;
        crate::pipeland::note_shown(crate::pipeland::ShownAt::Queued, 1);
        crate::pipeland::note_shown(crate::pipeland::ShownAt::QueuedCopies, copies);
        SHOWN_QUEUED.with(|c| *c.borrow_mut() = Some(all.clone()));
        SHOWN_QUEUED_COPIES.with(|c| c.set(copies));
        SHOWN_QUEUED_GENERATION.with(|c| c.set(crate::shadow::generation()));
    } else if config.shown && all.unknown == bit {
        crate::pipeland::note_shown(crate::pipeland::ShownAt::Settled, 1);
    }
    queued
}

/// PIPELAND2 (`TARPON_PIPELAND=shown`), after the lists' steps of a
/// preparation that queued the shown copies' refresh at its start
/// ([`shown_queue_at_start`]): the copies showing what those flights write
/// are looked for again, so that one made since (or one the start did not
/// see) is not passed by as clean. Still in the air: their refresh is queued
/// on the newest flight again (a refresh of a copy found clean then does
/// nothing). Landed meanwhile (a land-ahead point of this preparation): the
/// ledger refresh ran at that landing, and what is not clean now is copied
/// here, as the settle asked again. Only a landing under way beside it
/// (step 1a.4) is waited for first. Nothing without the part.
pub(crate) fn shown_again() {
    let Some(all) = SHOWN_QUEUED.with(|c| c.borrow_mut().take()) else {
        return;
    };
    #[cfg(test)]
    if TEST_SHOWN_BROKEN.load(Ordering::Acquire) {
        return;
    }
    let started = std::time::Instant::now();
    let work = all.copies_shown();
    crate::pipeland::note_shown(
        crate::pipeland::ShownAt::FindUs,
        started.elapsed().as_micros() as u64,
    );
    if work.is_empty() {
        return;
    }
    let n = work.len() as u64;
    if let Some((host, _)) = PREPARING_AHEAD.with(std::cell::Cell::get) {
        // SAFETY: as in `land_ahead`.
        let host = unsafe { &*host };
        let pushed = {
            let mut state = host.flight.lock().unwrap_or_else(|e| e.into_inner());
            push_refreshes(&mut state, work.clone())
        };
        if pushed {
            crate::pipeland::note_shown(crate::pipeland::ShownAt::AgainQueued, n);
            return;
        }
        // Only a landing flight ahead: its copy-back may be under way.
        let waiting = std::time::Instant::now();
        land_ahead(Early::Settle);
        crate::pipeland::note_shown(
            crate::pipeland::ShownAt::WaitUs,
            waiting.elapsed().as_micros() as u64,
        );
    }
    for (copy, ranges) in &work {
        copy.update_ranges(ranges.as_slice());
    }
    crate::pipeland::note_shown(crate::pipeland::ShownAt::AgainNow, n);
}

/// The settle (`TARPON_SPEC_PREP=1`): the flights the lists' steps ran
/// behind land, if they did not already, and nothing is kept off after.
pub(super) fn settle_landing() {
    land_ahead(Early::Settle);
    PREPARING_AHEAD.with(|c| c.set(None));
    AHEAD_OF.with(|w| w.borrow_mut().take());
}

/// Whether this thread prepares a flight behind one in the air whose
/// landing writes title memory at addresses known only then
/// (`TARPON_SPEC_PREP=1`, [`Writes::unknown`]).
pub(crate) fn ahead_of_unknown() -> bool {
    AHEAD_OF.with(|w| w.borrow().as_ref().is_some_and(|w| w.unknown != 0))
}

/// `TARPON_SPEC_PREP=1`, between two lists of a preparation behind a
/// flight in the air: it lands at once if the GPU is done with it. The
/// preparing thread holds the submission lock, so `tarpon-flight` cannot
/// land it meanwhile, and what waits on its fences or bottom-of-pipe writes
/// would wait for the rest of the preparation.
pub(crate) fn land_if_done() {
    // Only the settle's flights, with `TARPON_COPY_SHOWN_SETTLE` alone.
    if !spec_prep_enabled() && !(copy_shown_settle_enabled() && ahead_of_unknown()) {
        return;
    }
    let Some((host, _)) = PREPARING_AHEAD.with(std::cell::Cell::get) else {
        return;
    };
    // At most every 200 µs: a fence query is a call into the host's driver,
    // and a submission joins up to 64 lists.
    thread_local! {
        static ASKED: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
    }
    let now = std::time::Instant::now();
    if ASKED.with(|a| {
        a.get()
            .is_some_and(|at| now.duration_since(at) < std::time::Duration::from_micros(200))
    }) {
        return;
    }
    ASKED.with(|a| a.set(Some(now)));
    // SAFETY: set by `execute_flight1_on` around its preparation, on this
    // thread; the host lives for the process.
    let host = unsafe { &*host };
    if host.front_flight_ran().is_some() {
        crate::spec_prep::add(crate::spec_prep::Count::Polled, 1);
        land_ran(Early::Done);
    }
}

/// Lands the flights in the air that the GPU has run, oldest first, if this
/// thread prepares one behind them; those still running stay in the air,
/// and what the preparation keeps off stays as it is (what the landed ones
/// write is in it). With none left in the air, as [`land_ahead`].
fn land_ran(why: Early) {
    let Some((host, submitted)) = PREPARING_AHEAD.with(std::cell::Cell::get) else {
        return;
    };
    // SAFETY: as in `land_ahead`.
    let (host, submitted) = unsafe { (&*host, &mut *submitted) };
    let mut landed = false;
    while let Some(v) = host.front_flight_ran() {
        landed |= host.finish_flight_locked_for(submitted, Some(v), None, Some(why));
    }
    if landed {
        AHEAD[2 + why as usize].fetch_add(1, Ordering::Relaxed);
    }
    if !host.has_in_flight() {
        if landed {
            LANDED_FOR.with(|c| c.set(Some(why)));
        }
        PREPARING_AHEAD.with(|c| c.set(None));
        AHEAD_OF.with(|w| w.borrow_mut().take());
    }
}

/// `TARPON_SPEC_PREP=1` (off by default; with `TARPON_PREP_AHEAD=ranges`):
/// a submission is also prepared behind a flight whose landing writes title
/// memory at addresses known only then: work after it (texture read-backs
/// into buffers, the page write-back of title-memory programs), texture
/// read-backs, bottom-of-pipe writes into host copies ([`Writes::unknown`]).
/// The copies its title-memory programs write through their page tables
/// count whole, as marked copies do.
///
/// Behind such a flight the preparation runs the lists' steps first (asks,
/// refreshes of copies it does not write, declared shader writes), noting
/// every copy, slot, heap and page table it asks; title memory read on the
/// CPU (fills, host work), a page-table rewrite or texture staging land it
/// first. Refreshes of copies with no write tracking (never clean) wait
/// for the landing. Then it lands (the settle, before the uploads), and
/// every copy asked meanwhile that is not clean now is brought up to date
/// again, as the normal order would have seen it. Launched after that,
/// with nothing in flight before it.
///
/// Also, behind any flight, that flight lands as soon as the GPU ran it
/// ([`land_if_done`]).
pub(crate) fn spec_prep_enabled() -> bool {
    #[cfg(test)]
    match TEST_SPEC_PREP.load(Ordering::Acquire) {
        1 => return false,
        2 => return prep_ranges_enabled(),
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_SPEC_PREP");
        if on && !prep_ranges_enabled() {
            tracing::warn!("TARPON_SPEC_PREP=1 needs TARPON_PREP_AHEAD=ranges, and is off without it");
        }
        let on = on && prep_ranges_enabled();
        if on {
            tracing::info!(
                "host submissions also prepared behind flights writing title memory at addresses known at landing (TARPON_SPEC_PREP=1)"
            );
        }
        on
    })
}

/// Tests: `TARPON_COPY_SHOWN_SETTLE` (0: as the environment, 1: off, 2: on).
#[cfg(test)]
pub(crate) static TEST_COPY_SHOWN_SETTLE: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// `TARPON_COPY_SHOWN_SETTLE=1` (off by default; needs
/// `TARPON_PREP_AHEAD=ranges`): `TARPON_SPEC_PREP`'s settle, only for a
/// flight whose landing writes are all known except that a host copy shows
/// pages they write ([`Unknown::CopyShown`]). A preparation behind it runs
/// the lists' steps first, noting every ask a clean copy answered; the
/// flight then lands, and each noted copy that is not clean now (its tracker
/// heard of the write at the landing) is asked again, as after a landing.
/// Flights with any other unknown write are landed first as without it, and
/// nothing else of `TARPON_SPEC_PREP` (title copies behind, heap syncs on
/// another thread) is switched on.
pub(crate) fn copy_shown_settle_enabled() -> bool {
    #[cfg(test)]
    match TEST_COPY_SHOWN_SETTLE.load(Ordering::Acquire) {
        1 => return false,
        2 => return prep_ranges_enabled(),
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_COPY_SHOWN_SETTLE");
        if on && !prep_ranges_enabled() {
            tracing::warn!("TARPON_COPY_SHOWN_SETTLE=1 needs TARPON_PREP_AHEAD=ranges, and is off without it");
        } else if on {
            tracing::info!(
                "host submissions prepared behind flights writing pages a host copy shows settle after their landing (TARPON_COPY_SHOWN_SETTLE=1)"
            );
        }
        on
    }) && prep_ranges_enabled()
}

/// Whether a preparation behind a flight with unknown landing writes settles
/// (`TARPON_SPEC_PREP=1`, or `TARPON_COPY_SHOWN_SETTLE=1` where the
/// flight's only unknown write is [`Unknown::CopyShown`]; the other unknowns
/// are never taken without the first, [`HostList::ahead_writes`]).
pub(crate) fn settle_enabled() -> bool {
    spec_prep_enabled() || copy_shown_settle_enabled()
}

/// Whether a landing since the last [`take_made_read`] made views shaders
/// read ([`note_made_read`]).
static MADE_READ: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A landing made the views shaders read and found null
/// (`descriptor::make_read`): a settle syncs the heaps again.
pub(crate) fn note_made_read() {
    if settle_enabled() {
        MADE_READ.store(true, Ordering::Release);
    }
}

/// Whether a landing made views since the last call, cleared.
pub(crate) fn take_made_read() -> bool {
    MADE_READ.swap(false, Ordering::AcqRel)
}

/// Whether a submission may be prepared while the one before it is in
/// flight (`TARPON_PREP_AHEAD=1`, with Flight-1; off by default).
///
/// It is when the flight in the air is quiet at landing
/// ([`HostList::quiet_at_landing`]): its landing then changes nothing the
/// preparation reads. The preparation refreshes host copies in place while
/// that flight's shaders read them: as on the console, the title does not
/// change memory submitted work reads until that work's fence moves, which
/// is at its landing, so a refresh rewrites what the flight reads with the
/// same bytes. Whatever else needs the GPU done with it lands it first
/// ([`land_ahead`], [`Early`]): the frame's eviction, a view remake, the
/// shared barrier lists, a heap fill, title copies (done on the CPU here,
/// on the console by the GPU after the flight), and, before launching, the
/// new flight's write marks (the landing takes the marks bitmaps whole).
pub(crate) fn prep_ahead_enabled() -> bool {
    #[cfg(test)]
    match TEST_PREP_AHEAD.load(Ordering::Acquire) {
        1 => return false,
        2 | 3 => return flight1_enabled(),
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = flight1_enabled()
            && std::env::var_os("TARPON_PREP_AHEAD").is_some_and(|v| v == "1" || v == "ranges");
        if on {
            tracing::info!(
                ranges = prep_ranges_enabled(),
                "host submissions prepared while the one before is in flight (TARPON_PREP_AHEAD)"
            );
        }
        on
    })
}

#[cfg(test)]
static TEST_LATE_FENCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether a title queue's `Wait(fence, value)` counts as met for the work
/// it holds back once a signal of at least `value` is queued behind a
/// flight in the air (`TARPON_LATE_FENCE=1`, off by default;
/// [`Host::queued_signal`]). The waiting work then goes to the host queue
/// behind that flight instead of being held until it lands. The host queue
/// runs its submissions in order, so the work runs after what the
/// signalling queue gave before its signal, which is the order the wait
/// asks for. Its preparation stays after what that flight's landing writes
/// as any later submission's does: the flight lands first, or the
/// preparation goes ahead of the landing only where `TARPON_PREP_AHEAD`
/// lets it ([`prep_ahead_enabled`]). The title's fences still move only
/// when the flights land.
///
/// Off with `TARPON_ASYNC_COMPUTE=1`: the title's compute queues then go
/// to a second host queue, which runs beside the first, so the waiting
/// work could run before the flight that carries the signal.
///
/// Ported from the xmem fork 9d72949 by `luniiya` (GPL-3.0), their #212.
pub(crate) fn late_fence_enabled() -> bool {
    #[cfg(test)]
    match TEST_LATE_FENCE.load(Ordering::Acquire) {
        1 => return false,
        2 => return !super::async_compute_enabled(),
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::switch::on("TARPON_LATE_FENCE") {
            return false;
        }
        if super::async_compute_enabled() {
            tracing::warn!(
                "TARPON_LATE_FENCE=1 left off: with TARPON_ASYNC_COMPUTE=1 the title's compute queues go to a \
                 second host queue, which is not ordered with the first"
            );
            return false;
        }
        tracing::info!(
            "a queue's fence wait is met by a signal queued behind a flight in the air (TARPON_LATE_FENCE=1)"
        );
        true
    })
}

/// Runs `f` with `TARPON_LATE_FENCE` on or off.
#[cfg(test)]
fn with_late_fence<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_LATE_FENCE.store(self.0, Ordering::Release);
        }
    }
    let prev = TEST_LATE_FENCE.swap(if on { 2 } else { 1 }, Ordering::AcqRel);
    let _restore = Restore(prev);
    f()
}

/// `TARPON_PREP_AHEAD=ranges` (off by default): a submission is also
/// prepared behind a flight that is not quiet at landing, when what makes
/// it so is known before it runs ([`HostList::ahead_writes`]): ranges its
/// shaders declare, write marks (bound by the copies owning mark bits) and
/// bottom-of-pipe writes outside host copies. The preparation then lands
/// it first only where it would read or rewrite those ([`Writes`],
/// [`Early::Overlap`], [`Early::CpuRead`]).
///
/// Its landing writes title memory the preparation did not read, and puts
/// nothing into host copies: what its shaders wrote is in them already,
/// and a refresh of other bytes of a copy touches neither its snapshot nor
/// its pending ranges (`Shadow::update_ranges` syncs only bytes in pending
/// ranges into the snapshot).
///
/// Texture uploads also wait when their source could change at landing
/// ([`before_texture_uploads`]).
///
/// `TARPON_SYNC_EARLY=1` (off by default): before a submission waits for
/// the one in flight to land (Wait-Before-Prep), the descriptors the title
/// wrote into its heaps are mirrored (`descriptor::sync_heaps`, ~24 ms a
/// frame in the world, run I) while that one still runs on the GPU, so the
/// submit worker waits that much less after it. The preparation syncs again
/// after the landing, for what the title wrote meanwhile and the views the
/// landing made (`descriptor::make_read`), which then costs little.
///
/// As with `TARPON_PREP_AHEAD=1`, which syncs heaps behind a quiet flight:
/// on the console the title does not change descriptors that work it
/// submitted reads until that work's fence moves, which is at its landing,
/// so the slots a sync rewrites are none the flight in the air reads.
pub(crate) fn sync_early_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SYNC_EARLY.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_SYNC_EARLY");
        if on {
            tracing::info!(
                "heap views synced while the last host submission runs (TARPON_SYNC_EARLY=1)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// [`sync_early_enabled`] on this test's thread.
    static TEST_SYNC_EARLY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Heap syncs done while the last flight ran ([`sync_early_enabled`]) and
/// their microseconds, since the last frame report.
static SYNCED_EARLY: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn prep_ranges_enabled() -> bool {
    #[cfg(test)]
    match TEST_PREP_AHEAD.load(Ordering::Acquire) {
        3 => return flight1_enabled(),
        1 | 2 => return false,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| {
        flight1_enabled() && std::env::var_os("TARPON_PREP_AHEAD").is_some_and(|v| v == "ranges")
    });
    on && prep_ahead_warm()
}

/// `TARPON_PREP_AHEAD_WARM_SLOW` (on by default, `0` turns it off): a world that runs below
/// 5 fps (the RT configuration: 350-600 ms a frame) never got warm with the
/// rules below, because every frame of 500 ms or more counted as a gap and
/// 300 frames take minutes: prep-ahead and every rule that needs it
/// (`TARPON_FLY_BEHIND` and the others) stayed off for a whole run, which
/// shows as the host GPU idle during every preparation. With it a gap is
/// 500 ms and four typical frame intervals (a loading screen still is one),
/// and the gate is open after 8 frames and as much time as the frames asked
/// for take at 30 fps (about 10 s).
///
/// `TARPON_PREP_AHEAD_WARM=<frames>` (0: always; unset: 300 where
/// `TARPON_REFRESH_BEHIND` is on, else always): a preparation goes
/// behind a flight in the air (`TARPON_PREP_AHEAD=ranges`) only once that
/// many frames have been presented since the last gap of half a second or
/// more without one (a loading screen). The faults of the load into the
/// world all fall in its first submissions, before the first world frame is
/// presented; prep-ahead is a steady-state saving, so it waits until the
/// frames come steadily.
fn prep_ahead_warm() -> bool {
    static NEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let need = *NEED.get_or_init(|| {
        let n = crate::warm::frames_needed(
            std::env::var("TARPON_PREP_AHEAD_WARM").ok().as_deref(),
            refresh_behind(),
        );
        if n > 0 {
            eprintln!("tarpon-gpu: preparation goes behind a flight only after {n} frames since a presentation gap of {} ms (TARPON_PREP_AHEAD_WARM)", crate::warm::GAP_MS);
        }
        n
    });
    if need == 0 {
        return true;
    }
    static STATE: Mutex<crate::warm::Warm> = Mutex::new(crate::warm::Warm::new());
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static SLOW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let slow = *SLOW.get_or_init(|| {
        let on = crate::switch::on_by_default("TARPON_PREP_AHEAD_WARM_SLOW");
        if on {
            tracing::info!(
                "TARPON_PREP_AHEAD_WARM_SLOW=1: a frame interval is a gap only at {}x the typical one, and {} frames \
                 of {} ms count as steady after {} frames and their time (a world below 5 fps would otherwise \
                 never warm up)",
                crate::warm::SLOW_GAP_FACTOR,
                need,
                crate::warm::MS_PER_FRAME,
                crate::warm::MIN_TIMED_FRAMES,
            );
        }
        on
    });
    let now = START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64;
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.set_slow(slow);
    s.warm(crate::queue::presented(), now, need)
}

/// A rule that makes more of what a flight's landing writes known before
/// it runs ([`HostList::ahead_writes`]), so that a preparation goes behind
/// it instead of after its landing. Each is off by default and needs
/// `TARPON_PREP_AHEAD=ranges`; `TARPON_FLY_BEHIND=1` turns all on unless
/// one is set to `0`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Known {
    /// `TARPON_MEMORY_READS_KNOWN`: programs using title memory through a
    /// page table none of which stores there write nothing at the landing.
    MemoryReads,
    /// `TARPON_READ_BACK_KNOWN`: a texture read back into a title buffer
    /// (`CopyTextureRegion`) is a landing write of the footprint's bytes.
    ReadBack,
    /// `TARPON_BOTTOM_OF_PIPE_KNOWN`: a bottom-of-pipe write into a host
    /// copy is a landing write of its bytes.
    BottomOfPipe,
}

impl Known {
    const ALL: [Self; 3] = [Self::MemoryReads, Self::ReadBack, Self::BottomOfPipe];

    fn name(self) -> &'static str {
        match self {
            Self::MemoryReads => "TARPON_MEMORY_READS_KNOWN",
            Self::ReadBack => "TARPON_READ_BACK_KNOWN",
            Self::BottomOfPipe => "TARPON_BOTTOM_OF_PIPE_KNOWN",
        }
    }

    /// Whether the rule is on (and `TARPON_PREP_AHEAD=ranges` is).
    pub(crate) fn on(self) -> bool {
        #[cfg(test)]
        {
            let set = TEST_KNOWN.load(Ordering::Acquire);
            if set & TEST_KNOWN_SET != 0 {
                return set & (1 << self as u8) != 0 && prep_ranges_enabled();
            }
        }
        static ON: std::sync::OnceLock<[bool; 3]> = std::sync::OnceLock::new();
        let asked = ON.get_or_init(|| {
            let fly = fly_behind_asked();
            let on = Self::ALL.map(|k| match std::env::var_os(k.name()) {
                Some(v) => crate::switch::value_is_on(Some(&v)),
                None => fly,
            });
            for (k, &on) in Self::ALL.iter().zip(&on) {
                let name = k.name();
                if on && !prep_ranges_enabled() {
                    tracing::warn!("{name} needs TARPON_PREP_AHEAD=ranges (and Flight-1): off");
                } else if on {
                    tracing::info!("{name} on: a flight's landing writes known before it runs");
                }
            }
            on
        });
        asked[self as usize] && prep_ranges_enabled()
    }
}

/// Tests: `TARPON_TEXTURE_BACK_KNOWN` (0: as the environment, 1: off, 2: on).
#[cfg(test)]
pub(crate) static TEST_TEXTURE_BACK_KNOWN: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// `TARPON_TEXTURE_BACK_KNOWN=1` (off by default; needs
/// `TARPON_PREP_AHEAD=ranges`): a closed list's texture read-backs
/// (`TARPON_TEXTURE_BACK`, the ocean's maps tiled back into title memory at
/// the landing) are landing writes of the bytes of their title ranges, held
/// and spanned as a footprint read-back's are, instead of writes at unknown
/// addresses that keep the next flight from being prepared behind.
pub(crate) fn texture_back_known() -> bool {
    #[cfg(test)]
    match TEST_TEXTURE_BACK_KNOWN.load(Ordering::Acquire) {
        1 => return false,
        2 => return prep_ranges_enabled(),
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_TEXTURE_BACK_KNOWN");
        if on && !prep_ranges_enabled() {
            tracing::warn!("TARPON_TEXTURE_BACK_KNOWN needs TARPON_PREP_AHEAD=ranges (and Flight-1): off");
        } else if on {
            tracing::info!("TARPON_TEXTURE_BACK_KNOWN on: a texture read-back is a landing write of its title range");
        }
        on
    }) && prep_ranges_enabled()
}

/// Whether `TARPON_FLY_BEHIND=1` was asked for.
fn fly_behind_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_FLY_BEHIND");
        if on && !prep_ranges_enabled() {
            tracing::warn!("TARPON_FLY_BEHIND needs TARPON_PREP_AHEAD=ranges and Flight-1: off");
        }
        on
    })
}

/// `TARPON_FLY_BEHIND=1` (off by default; with `TARPON_PREP_AHEAD=ranges`):
/// every [`Known`] rule, [`marks_behind_enabled`] and [`owing_exact`] on
/// unless set to `0`, and the frame report's line
/// of what kept each flight from launching behind the one in the air
/// ([`Blocked`]).
pub(crate) fn fly_behind_enabled() -> bool {
    #[cfg(test)]
    if TEST_KNOWN.load(Ordering::Acquire) & TEST_KNOWN_SET != 0 {
        return prep_ranges_enabled();
    }
    fly_behind_asked() && prep_ranges_enabled()
}

/// Tests: [`Known::on`] for the rules whose bits are set, when
/// [`TEST_KNOWN_SET`] is.
#[cfg(test)]
static TEST_KNOWN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
const TEST_KNOWN_SET: u8 = 0x80;

/// Tests: the [`Known`] rules in `on` (and no others) while it lives, as
/// they were when dropped.
#[cfg(test)]
pub(crate) struct KnownGuard(u8);

#[cfg(test)]
impl KnownGuard {
    pub(crate) fn set(on: &[Known]) -> Self {
        Self::with_marks(on, false, false)
    }

    /// [`Self::set`], with [`marks_behind_enabled`] and [`owing_exact`] as
    /// given.
    pub(crate) fn with_marks(on: &[Known], marks_behind: bool, owing_exact: bool) -> Self {
        let bits = on.iter().fold(TEST_KNOWN_SET, |b, &k| b | 1 << k as u8)
            | u8::from(marks_behind) << TEST_MARKS_BEHIND
            | u8::from(owing_exact) << TEST_OWING_EXACT;
        Self(TEST_KNOWN.swap(bits, Ordering::AcqRel))
    }
}

/// [`TEST_KNOWN`]'s bits of [`marks_behind_enabled`] and [`owing_exact`].
#[cfg(test)]
const TEST_MARKS_BEHIND: u8 = 3;
#[cfg(test)]
const TEST_OWING_EXACT: u8 = 4;

/// A switch on with `TARPON_FLY_BEHIND=1` unless set to `0`, off by
/// default; with `TARPON_PREP_AHEAD=ranges`. `bit`: its test bit in
/// [`TEST_KNOWN`].
fn fly_rule(on: &'static std::sync::OnceLock<bool>, name: &str, what: &str, _bit: u8) -> bool {
    #[cfg(test)]
    {
        let set = TEST_KNOWN.load(Ordering::Acquire);
        if set & TEST_KNOWN_SET != 0 {
            return set & (1 << _bit) != 0 && prep_ranges_enabled();
        }
    }
    let asked = *on.get_or_init(|| {
        let on = match std::env::var_os(name) {
            Some(v) => crate::switch::value_is_on(Some(&v)),
            None => fly_behind_asked(),
        };
        if on && !prep_ranges_enabled() {
            tracing::warn!("{name} needs TARPON_PREP_AHEAD=ranges (and Flight-1): off");
        } else if on {
            tracing::info!("{name} on: {what}");
        }
        on
    });
    asked && prep_ranges_enabled()
}

/// `TARPON_MARKS_BEHIND=1` (off by default; with `TARPON_PREP_AHEAD=ranges`;
/// on with `TARPON_FLY_BEHIND=1` unless `0`): a flight whose shaders mark
/// what they write is launched behind the flights in the air instead of
/// landing them first, where its marked writes and theirs reach memory read
/// in place only ([`marks_in_place`]).
///
/// Without it every marking flight lands the flights ahead at its launch
/// (`Early::Marks`): the two view-write bitmaps are global, and a landing
/// takes (reads and zeroes) them whole, which would zero words the later
/// flight's shaders are setting bits in and hand its marks to the wrong
/// landing; and arming and the bytes kept for a marked copy-back are by
/// host copy, not by flight.
///
/// With it, a landing with a marking flight launched after it still in the
/// air only peeks ([`InFlight::peeks_marks`], `shadow::peek_marks`): it
/// reads the bits and tells the trackers of the in-place pages set, and
/// leaves every bit, the read marks and the counts to the last lander,
/// which takes them as before. Exact because:
/// - the GPU runs submissions in launch order: a later flight reads an
///   earlier one's writes into in-place memory as it does now; only the
///   CPU's take of the marks moves, to a landing in launch order with no
///   flight that could set a bit in the air;
/// - a peek tells a superset of the pages its flight wrote, and telling a
///   tracker early or twice only makes it look again; each mark is taken
///   and counted once, by the last lander;
/// - none of these flights' marked writes reaches a host copy, so no
///   copy-back by marks, no arming of undeclared writes and no kept bytes
///   are shared between flights in the air; none has programs using title
///   memory (whose withheld writes are by landing);
/// - a preparation that reads what a flight in the air writes lands it
///   first by the ranges rules (its marks span every copy owning mark
///   bits);
/// - no slot was left null since the read marks were last taken
///   (`shadow::forgets_pending`): the take after both flights would clear
///   the later one's read of it, which the earlier one's take leaves;
/// - no flight is launched behind a landing that could make a view it
///   reads at a slot left for its first read ([`owing_blocks`]); this holds
///   for flights that mark nothing too, while the switch is on.
pub(crate) fn marks_behind_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    let bit = TEST_MARKS_BEHIND;
    #[cfg(not(test))]
    let bit = 0;
    fly_rule(
        &ON,
        "TARPON_MARKS_BEHIND",
        "a marking flight is launched behind flights whose marked writes reach in-place memory only; their \
         landings peek at the marks, the last lander takes them",
        bit,
    )
}

/// `TARPON_MARKS_LAND_WAIT=check|1` (off by default; with
/// `TARPON_MARKS_BEHIND`, `TARPON_FLIGHTS_OVERLAP=1` and our D3D12's GPU
/// wait for a CPU signal): a marking flight that [`NotBehind`] keeps behind no
/// flight in the air is launched behind them all the same, with the GPU wait
/// for the landing of the newest of them, when
/// - the reason is a host copy its marked writes reach, a flight ahead not in
///   place, or a slot left null since the read marks were taken (not title
///   memory programs, not a heap owing first reads);
/// - every flight in the air, and it, have known reaches
///   ([`InFlight::host_reach`]: the host copies their marked writes can
///   reach, the lists' declared ones and every unordered view of their
///   heaps), and the reaches are disjoint.
///
/// Exact because every reason is about the new flight's shaders running while
/// a landing ahead of it takes the view-write marks, tells trackers, makes
/// views and ends what a copy keeps for a marked copy-back: with the wait
/// none of its shaders runs before the newest landing, and the landings are
/// in launch order, so each lands as without the new flight (no peek); what
/// its preparation does to a host copy meanwhile (arming pages, bytes kept)
/// touches no copy a flight ahead reaches, and the declared writes that
/// meet a flight in the air are deferred past its landing as before
/// (`TARPON_FLIGHTS_OVERLAP`). `check` counts what `1` would do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LandWait {
    Off,
    Check,
    On,
}

/// Tests: 0 as the environment says, else `1 + LandWait as u8`.
#[cfg(test)]
pub(crate) static TEST_LAND_WAIT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

pub(crate) fn land_wait() -> LandWait {
    #[cfg(test)]
    match TEST_LAND_WAIT.load(Ordering::Acquire) {
        1 => return LandWait::Off,
        2 => return LandWait::Check,
        3 => return LandWait::On,
        _ => {}
    }
    static MODE: OnceLock<LandWait> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("TARPON_MARKS_LAND_WAIT").ok().as_deref().map(str::trim) {
        Some("check") => {
            tracing::info!("TARPON_MARKS_LAND_WAIT=check: counts the marking flights it would launch behind flights whose marks reach host copies");
            LandWait::Check
        }
        Some("0") | Some("") | None => LandWait::Off,
        Some(_) => {
            tracing::info!(
                "TARPON_MARKS_LAND_WAIT=1: a marking flight whose marks reach host copies no flight in the air                  reaches is launched behind them with the GPU wait for the newest landing"
            );
            LandWait::On
        }
    })
}

/// Since the last frame report: flights launched behind for it, those it
/// would have (`check`), and those it kept from it by why: a reason it does
/// not cover, a reach not known, reaches that meet, no GPU wait here.
/// Since the last frame report: marking flights whose programs use title
/// memory through page tables, launched with none in the air and with one.
static TITLE_FLIGHTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

static LAND_WAITS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// `TARPON_MARKS_LAND_TABLES=1` (off by default; with
/// `TARPON_MARKS_LAND_WAIT`): a flight whose programs use title memory
/// through page tables reaches the host copies the tables name (a superset of
/// what their shaders write, as [`arm_undeclared`] arms them), so it can be
/// launched behind flights with the wait for their landing where those copies
/// are not the ones they reach, and flights behind one such are held by that
/// reach instead of by not knowing it.
pub(crate) fn land_tables() -> bool {
    #[cfg(test)]
    match TEST_LAND_TABLES.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_MARKS_LAND_TABLES");
        if on {
            tracing::info!("TARPON_MARKS_LAND_TABLES=1: programs using title memory reach the copies their page tables name");
        }
        on
    })
}

/// Tests: `TARPON_MARKS_LAND_TABLES` (0: as the environment, 1: off, 2: on).
#[cfg(test)]
pub(crate) static TEST_LAND_TABLES: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// `TARPON_OWING_EXACT=1` (with `TARPON_MARKS_BEHIND`; on with
/// `TARPON_FLY_BEHIND=1` unless `0`): which flights a heap owing first
/// reads keeps from flying behind ([`owing_blocks`]). A program takes a view
/// at an index it computes from a heap (a flight's heap steps; a draw's
/// table slots are made at the draw), and a heap owes a slot whose view was
/// left for its first read (`bindless::Viewed::owe`): a shader reading it
/// reads null, marks the read, and the landing that takes the read marks
/// makes the view in every heap at that index
/// (`crate::descriptor::make_read`).
/// - Without it, a flight indexing an owing heap flies behind nothing.
/// - With it, it flies behind flights none of which marks reads of a heap
///   it indexes, if no landing since the read marks were last taken peeked
///   behind one that did: no landing ahead of it can make a view it reads.
///   In launch order alone the first read of such a slot is null as well,
///   and its own landing (or the last lander behind it) makes it.
/// - A flight indexing no owing heap reads no slot left for a first read
///   and flies behind any flight.
pub(crate) fn owing_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    #[cfg(test)]
    let bit = TEST_OWING_EXACT;
    #[cfg(not(test))]
    let bit = 0;
    marks_behind_enabled()
        && fly_rule(
            &ON,
            "TARPON_OWING_EXACT",
            "a flight indexing a heap owing first reads flies behind flights that mark no heap reads",
            bit,
        )
}

/// Whether a flight that indexes a heap owing first reads (`indexes_owing`)
/// must land the flights in the air first ([`owing_exact`]): `ahead_reads`
/// whether one of them, or a landing that peeked since the read marks were
/// last taken, marks reads of slots of a heap.
pub(super) fn owing_blocks(indexes_owing: bool, ahead_reads: bool, exact: bool) -> bool {
    indexes_owing && (!exact || ahead_reads)
}

/// Whether a landing peeked behind a flight whose programs mark reads of a
/// heap's slots since the read marks were last taken ([`owing_exact`]).
static READS_LEFT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Why a marking flight was not launched behind the flights in the air
/// (`TARPON_MARKS_BEHIND`): it landed them first, as without the switch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NotBehind {
    /// A marked write of its lists, or an unordered view of a heap its
    /// programs write through, reaches a host copy or memory with widened
    /// views.
    HostCopy,
    /// It has programs using title memory.
    TitleMemory,
    /// A flight in the air is not one whose marked writes all reach memory
    /// read in place.
    Ahead,
    /// A slot was left null since the read marks were last taken.
    Forgets,
    /// It indexes a heap owing first reads ([`owing_blocks`]).
    Owing,
}

/// Since the last frame report: marking flights launched behind flights in
/// the air for their marks being in place, those that landed them first by
/// [`NotBehind`], landings that peeked, landings that took, and the pages
/// peeks told.
static MARKS_BEHIND: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// `TARPON_MARKS_BEHIND`: whether every copy the marked writes of a flight
/// of `segments` (its heaps `heaps`) can reach is memory read in place with
/// no widened views: the copies its lists declared marked writes of, and,
/// where a program writes through a heap's own views, every unordered view
/// its heaps hold at the launch (the title rewrites no slot a submitted
/// list uses until it ran). Lists that mark nothing reach nothing.
pub(super) fn marks_in_place(
    segments: &[Arc<HostList>],
    heaps: &[Arc<crate::bindless::Viewed>],
) -> Result<(), NotBehind> {
    let mut through_heap = false;
    for list in segments.iter().filter(|s| s.marks_writes()) {
        through_heap |= list.marks_in_place()?;
    }
    if through_heap {
        let mut all = true;
        for heap in heaps {
            crate::bindless::written_ranges(heap, |copy, _, _| {
                all &= copy.is_aliased() && !copy.has_widened();
            });
        }
        if !all {
            return Err(NotBehind::HostCopy);
        }
    }
    Ok(())
}

/// `TARPON_MARKS_BEHIND`'s report: the copies the marked writes of a flight
/// reach that are not memory read in place with no widened views (what it
/// takes a flight behind others to land them first for), by how they are
/// reached. A flight's reach is the lists' declared marked writes and, where
/// a program writes through a heap's own views, every unordered view its heaps
/// hold ([`marks_in_place`]).
pub(super) fn host_reach(
    segments: &[Arc<HostList>],
    heaps: &[Arc<crate::bindless::Viewed>],
) -> Vec<(Arc<crate::shadow::Shadow>, &'static str)> {
    let mut reach = Vec::new();
    let mut through_heap = false;
    for list in segments.iter().filter(|s| s.marks_writes()) {
        list.host_copy_reach(&mut reach);
        if land_tables() {
            list.table_copy_reach(&mut reach);
        }
        through_heap |= list.writes_through_heap();
    }
    if through_heap {
        for heap in heaps {
            crate::bindless::written_ranges(heap, |copy, _, _| {
                if !(copy.is_aliased() && !copy.has_widened()) {
                    reach.push((copy.clone(), "an unordered view of a heap"));
                }
            });
        }
    }
    reach
}

/// What kept marking flights from flying behind others, by copy: (start,
/// length, aliased, widened, how reached) -> (flights, flights whose reach
/// no flight in the air shared).
type ReachKey = (u64, u64, bool, bool, &'static str);
static REACH: Mutex<Option<std::collections::HashMap<ReachKey, (u64, u64)>>> = Mutex::new(None);

/// Marking flights a per-copy rule would have let fly behind (their host
/// copies and those of the flights in the air disjoint) and those it would
/// not.
static REACH_DISJOINT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Notes a marking flight that lands the flights in the air for host copies:
/// `reach` its copies, `air` those of the flights in the air.
fn note_reach(reach: &[(Arc<crate::shadow::Shadow>, &'static str)], air: &[usize]) {
    let disjoint = reach
        .iter()
        .all(|(c, _)| !air.contains(&(Arc::as_ptr(c) as usize)));
    REACH_DISJOINT[usize::from(!disjoint)].fetch_add(1, Ordering::Relaxed);
    let mut map = REACH.lock().unwrap_or_else(|e| e.into_inner());
    let map = map.get_or_insert_with(Default::default);
    let mut seen = Vec::new();
    for (copy, how) in reach {
        let (start, len) = copy.range();
        let key = (start, len, copy.is_aliased(), copy.has_widened(), *how);
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        let e = map.entry(key).or_default();
        e.0 += 1;
        e.1 += u64::from(disjoint);
    }
}

/// A landing peeked at the view-write marks (`peeked`) or took them;
/// `reads`: its flight marks reads of a heap's slots.
fn note_marks_landing(peeked: bool, reads: bool) {
    MARKS_BEHIND[if peeked { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
    if !peeked {
        READS_LEFT.store(false, Ordering::Release);
    } else if reads {
        READS_LEFT.store(true, Ordering::Release);
    }
}

/// The frame report's `TARPON_MARKS_BEHIND` line; none without it.
fn marks_behind_line(frames: f64) -> Option<String> {
    let per = |c: &AtomicU64| c.swap(0, Ordering::Relaxed) as f64 / frames.max(f64::MIN_POSITIVE);
    let m = MARKS_BEHIND.each_ref().map(per);
    if !marks_behind_enabled() {
        return None;
    }
    Some(
        format!(
            "marking flights behind flights in the air per frame (TARPON_MARKS_BEHIND, TARPON_OWING_EXACT {}): launched \
         behind for their marks being in place {:.1}; landed the flights ahead first for: a host copy its marked \
         writes reach {:.1}, title-memory programs {:.1}, a flight ahead not in place {:.1}, a slot left null since \
         the read marks were taken {:.1}, a heap owing first reads {:.1}; landings that peeked {:.1} (in-place pages \
         told {:.0}), that took the marks {:.1}; heap slots owing first reads now {}",
            if owing_exact() { "on" } else { "off" },
            m[0],
            m[1],
            m[2],
            m[3],
            m[4],
            m[5],
            m[6],
            m[8],
            m[7],
            crate::bindless::owed_total(),
        ) + &reach_report(frames),
    )
}

/// The host copies marking flights reached, most often first (the first 6),
/// and what a per-copy rule would have let fly.
fn reach_report(frames: f64) -> String {
    let disjoint = REACH_DISJOINT
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed));
    let map = REACH.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut copies: Vec<_> = map.unwrap_or_default().into_iter().collect();
    copies.sort_by_key(|&(k, (n, _))| (std::cmp::Reverse(n), k));
    let names: Vec<String> = copies
        .iter()
        .take(6)
        .map(|&((start, len, aliased, widened, how), (n, free))| {
            format!(
                "{start:#x}+{len:#x} {}{} {how} {:.1} ({:.1} with no flight in the air reaching it)",
                if aliased { "aliased" } else { "host copy" },
                if widened { " widened" } else { "" },
                n as f64 / frames.max(f64::MIN_POSITIVE),
                free as f64 / frames.max(f64::MIN_POSITIVE),
            )
        })
        .collect();
    let waits = LAND_WAITS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(f64::MIN_POSITIVE));
    let waits = if land_wait() == LandWait::Off {
        String::new()
    } else {
        format!(
            "; TARPON_MARKS_LAND_WAIT={}: launched behind with the wait for the newest landing {:.1}, would have {:.1}; \
             kept off by: a reason it does not cover {:.1}, a reach not known {:.1} (its own, programs using title memory with \
             TARPON_MARKS_LAND_TABLES {}: {:.1}; a flight ahead's, it reaching copies: {:.1}), reaches that meet {:.1}, no GPU \
             wait {:.1}; of those launched behind: indexing a heap owing first reads {:.1}, reaching no copy behind a flight \
             whose reach is not known {:.1}",
            if land_wait() == LandWait::On {
                "1"
            } else {
                "check"
            },
            waits[0],
            waits[1],
            waits[2],
            waits[3],
            if land_tables() { "on" } else { "off" },
            waits[6],
            waits[7],
            waits[4],
            waits[5],
            waits[8],
            waits[9],
        )
    };
    let title = TITLE_FLIGHTS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(f64::MIN_POSITIVE));
    format!(
        "{waits}; marking flights with programs using title memory through page tables launched with none in the air \
         {:.1}, behind flights in the air {:.1}; marking flights that landed the flights ahead for host copies: whose \
         copies none of those flights reached {:.1}, others {:.1}; most reached: {}",
        title[0],
        title[1],
        disjoint[0] as f64 / frames.max(f64::MIN_POSITIVE),
        disjoint[1] as f64 / frames.max(f64::MIN_POSITIVE),
        if names.is_empty() {
            "none".to_string()
        } else {
            names.join(", ")
        },
    )
}

thread_local! {
    /// While this thread lands a flight with a marking flight launched after
    /// it still in the air (`TARPON_MARKS_BEHIND`): its landing peeks.
    static PEEKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the landing in progress on this thread only peeks at the
/// view-write marks and leaves them, the read marks and the counts to the
/// last lander ([`marks_behind_enabled`]).
pub(crate) fn peeks_marks() -> bool {
    PEEKING.with(std::cell::Cell::get)
}

/// A landing that [`peeks_marks`] told `pages` in-place pages.
pub(crate) fn peeked(pages: usize) {
    MARKS_BEHIND[8].fetch_add(pages as u64, Ordering::Relaxed);
}

#[cfg(test)]
impl Drop for KnownGuard {
    fn drop(&mut self) {
        TEST_KNOWN.store(self.0, Ordering::Release);
    }
}

/// Why what a flight's landing writes is not known before it runs
/// ([`HostList::ahead_writes`]), the first such of its lists.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Unknown {
    /// Programs using title memory through a page table that store there
    /// (or were bound with no pipeline telling): their copy-back.
    MemoryStores,
    /// A texture read back into a title buffer.
    ReadBack,
    /// Other work after a list (diagnostics).
    After,
    /// Texture read-backs into title textures (`TARPON_TEXTURE_BACK`).
    TextureBacks,
    /// A bottom-of-pipe write into a host copy, or one into memory read in
    /// place.
    BottomOfPipe,
    /// A host copy, neither read in place nor written by the flights, shows
    /// a page they write, at the same address or at another one showing
    /// the same memory: its tracker hears of the write only at the landing,
    /// and a preparation passes clean copies by ([`Writes::behind`]; for
    /// the flights in the air together, not one of them).
    CopyShown,
}

impl Unknown {
    /// Every one, in order.
    pub(crate) const ALL: [Self; 6] = [
        Self::MemoryStores,
        Self::ReadBack,
        Self::After,
        Self::TextureBacks,
        Self::BottomOfPipe,
        Self::CopyShown,
    ];
}

/// [`Unknown`]'s count.
const UNKNOWNS: usize = Unknown::ALL.len();

/// Since the last frame report (`TARPON_SPEC_PREP=1`): preparations
/// behind flights writing at addresses known only at their landing (each
/// settles), then by [`Unknown`] (one may have several).
static SETTLE_WHY: [AtomicU64; 1 + UNKNOWNS] = [const { AtomicU64::new(0) }; 1 + UNKNOWNS];

/// Counts a preparation that settles behind flights writing at unknown
/// addresses for `why` ([`Writes::unknown_for`]'s bits).
fn note_settle_why(why: u8) {
    SETTLE_WHY[0].fetch_add(1, Ordering::Relaxed);
    for u in Unknown::ALL {
        if why & (1 << u as u8) != 0 {
            SETTLE_WHY[1 + u as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The frame report's line of [`SETTLE_WHY`], cleared; none without
/// `TARPON_SPEC_PREP=1`.
fn settle_why_line(frames: f64) -> Option<String> {
    let n = SETTLE_WHY.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if !settle_enabled() {
        return None;
    }
    let per = |i: usize| n[i] as f64 / frames.max(f64::MIN_POSITIVE);
    Some(format!(
        "preparations that settle behind flights writing at addresses known only at their landing per frame: \
         {:.2}; by why (one may have several): title-memory stores {:.2}, a texture read into a buffer {:.2}, \
         other work after a list {:.2}, texture read-backs {:.2}, a bottom-of-pipe write into a host copy {:.2}, \
         a host copy showing pages they write {:.2}",
        per(0),
        per(1 + Unknown::MemoryStores as usize),
        per(1 + Unknown::ReadBack as usize),
        per(1 + Unknown::After as usize),
        per(1 + Unknown::TextureBacks as usize),
        per(1 + Unknown::BottomOfPipe as usize),
        per(1 + Unknown::CopyShown as usize),
    ))
}

/// What kept a flight from launching behind the one in the air, the first
/// thing (`TARPON_FLY_BEHIND`'s frame line, [`BLOCKED`]).
#[derive(Clone, Copy)]
enum Blocked {
    /// Nothing: launched behind one in the air.
    Behind,
    /// None was in the air when it was asked for.
    NoneInAir,
    /// Prepared behind one that then landed by itself, its run done, before
    /// this one launched.
    Ran,
    /// The one in the air: not quiet with its landing's writes unknown,
    /// for [`Unknown`] (the next [`UNKNOWNS`] from this one).
    Unknown,
}

/// Since the last frame report: flights launched by [`Blocked`] (the
/// [`Unknown`] ones each), then by [`Early`] (landed first while prepared
/// behind, as [`AHEAD`] counts them but only for flights that did not end
/// up behind one).
static BLOCKED: [AtomicU64; Blocked::Unknown as usize + UNKNOWNS + Early::Settle as usize + 1] =
    [const { AtomicU64::new(0) };
        Blocked::Unknown as usize + UNKNOWNS + Early::Settle as usize + 1];

/// Flights launched on the second host queue (`TARPON_ASYNC_COMPUTE=1`):
/// this frame's, and since the start.
static ASYNC_LAUNCHED: AtomicU64 = AtomicU64::new(0);
static ASYNC_THIS_FRAME: AtomicU64 = AtomicU64::new(0);

fn note_blocked(slot: usize) {
    BLOCKED[slot].fetch_add(1, Ordering::Relaxed);
}

/// The `TARPON_FLY_BEHIND` frame line: what kept each flight launched
/// from launching behind the one in the air, per frame; none without it.
fn blocked_line(frames: f64) -> Option<String> {
    let n = BLOCKED.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    if !fly_behind_enabled() {
        return None;
    }
    let per = |i: usize| n[i] as f64 / frames.max(f64::MIN_POSITIVE);
    let u = Blocked::Unknown as usize;
    let e = u + UNKNOWNS;
    let early = |x: Early| per(e + x as usize);
    let on = |b: bool| if b { "on" } else { "off" };
    let rules = Known::ALL
        .iter()
        .map(|&k| format!("{} {}", k.name(), on(k.on())))
        .chain([
            format!("TARPON_MARKS_BEHIND {}", on(marks_behind_enabled())),
            format!("TARPON_OWING_EXACT {}", on(owing_exact())),
        ])
        .collect::<Vec<_>>()
        .join(", ");
    Some(format!(
        "flights launched per frame {:.1}: behind one in the air {:.1}; none in the air {:.1}; prepared behind one \
         that landed by itself first {:.1}; kept off by the one in \
         the air's landing writes not known before it ran: title-memory stores {:.1}, a texture read into a buffer \
         {:.1}, other work after it {:.1}, texture read-backs {:.1}, a bottom-of-pipe write into a host copy {:.1}, \
         a host copy showing pages they write {:.1}; \
         prepared behind it, then landed it for: eviction {:.1}, view remake {:.1}, barrier lists {:.1}, heap fill \
         {:.1}, title copies {:.1}, write marks of the new one {:.1}, no second mark {:.1}, what it writes {:.1}, CPU \
         reads {:.1}, page tables it reads {:.1}, first reads it may make {:.1}, its run done {:.1}, the settle of \
         its writes at unknown addresses {:.1}, bottom-of-pipe writes into memory read in place with no GPU wait \
         {:.1} (TARPON_FLY_BEHIND: {rules}; TARPON_SPEC_PREP {})",
        n.iter().sum::<u64>() as f64 / frames.max(f64::MIN_POSITIVE),
        per(Blocked::Behind as usize),
        per(Blocked::NoneInAir as usize),
        per(Blocked::Ran as usize),
        per(u),
        per(u + 1),
        per(u + 2),
        per(u + 3),
        per(u + 4),
        per(u + 5),
        early(Early::Eviction),
        early(Early::Remake),
        early(Early::Barriers),
        early(Early::Quiet),
        early(Early::TitleCopy),
        early(Early::Marks),
        early(Early::NoMark),
        early(Early::Overlap),
        early(Early::CpuRead),
        early(Early::Tables),
        early(Early::Owing),
        early(Early::Done),
        early(Early::Settle),
        early(Early::InPlace),
        on(spec_prep_enabled()),
    ))
}

/// `TARPON_BIG_FLIGHT_STATS=1` (stats only, off by default): the segment
/// count from which a flight counts as big (`TARPON_BIG_FLIGHT_SEGMENTS`,
/// 32 by default); `None` with the switch off.
fn big_flight_threshold() -> Option<usize> {
    #[cfg(test)]
    if let t @ 1.. = TEST_BIG.load(Ordering::Acquire) {
        return Some(t);
    }
    static T: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *T.get_or_init(|| {
        crate::switch::on("TARPON_BIG_FLIGHT_STATS").then(|| {
            std::env::var("TARPON_BIG_FLIGHT_SEGMENTS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(32)
        })
    })
}

/// Tests: the big-flight threshold (0: as the environment).
#[cfg(test)]
pub(crate) static TEST_BIG: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

const BIG_SLOTS: usize = Blocked::Unknown as usize + UNKNOWNS + Early::Settle as usize + 1;

/// Big flights since the last frame report by what kept each from launching
/// behind the one in the air (the slots of [`BLOCKED`]), then their count
/// and their preparation microseconds (landing wait left out), and the
/// microseconds of those not launched behind.
static BIG: [AtomicU64; BIG_SLOTS + 3] = [const { AtomicU64::new(0) }; BIG_SLOTS + 3];

fn note_big(
    slot: usize,
    segments: usize,
    prep: std::time::Duration,
    landing_wait: std::time::Duration,
) {
    if big_flight_threshold().is_none_or(|t| segments < t) {
        return;
    }
    let us = prep.saturating_sub(landing_wait).as_micros() as u64;
    BIG[slot].fetch_add(1, Ordering::Relaxed);
    BIG[BIG_SLOTS].fetch_add(1, Ordering::Relaxed);
    BIG[BIG_SLOTS + 1].fetch_add(us, Ordering::Relaxed);
    if slot != Blocked::Behind as usize {
        BIG[BIG_SLOTS + 2].fetch_add(us, Ordering::Relaxed);
    }
}

/// The `TARPON_BIG_FLIGHT_STATS` frame line: per frame, the big flights
/// (their segments at least the threshold), their preparation, and what kept
/// each from launching behind the flight in the air.
fn big_flight_line(frames: f64) -> Option<String> {
    let n = BIG.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let threshold = big_flight_threshold()?;
    if n[BIG_SLOTS] == 0 {
        return None;
    }
    let f = frames.max(f64::MIN_POSITIVE);
    let per = |i: usize| n[i] as f64 / f;
    let u = Blocked::Unknown as usize;
    let e = u + UNKNOWNS;
    Some(format!(
        "big flights (at least {threshold} segments) per frame {:.2}, preparing {:.2} ms (of it {:.2} ms for those not \
         launched behind): behind one in the air {:.2}; none in the air {:.2}; behind one that landed by itself {:.2}; kept \
         off by the one in the air's unknown landing writes: title-memory stores {:.2}, a texture read into a buffer {:.2}, \
         other work after it {:.2}, texture read-backs {:.2}, a bottom-of-pipe write {:.2}, a host copy showing pages \
         they write {:.2}; prepared behind then landed it for: eviction {:.2}, view remake {:.2}, barrier lists {:.2}, \
         heap fill {:.2}, title copies {:.2}, marks {:.2}, no second mark {:.2}, what it writes {:.2}, CPU reads {:.2}, \
         page tables {:.2}, first reads (owing) {:.2}, run done {:.2}, settle {:.2}, in place without GPU wait {:.2}",
        per(BIG_SLOTS),
        n[BIG_SLOTS + 1] as f64 / 1e3 / f,
        n[BIG_SLOTS + 2] as f64 / 1e3 / f,
        per(Blocked::Behind as usize),
        per(Blocked::NoneInAir as usize),
        per(Blocked::Ran as usize),
        per(u),
        per(u + 1),
        per(u + 2),
        per(u + 3),
        per(u + 4),
        per(u + 5),
        per(e + Early::Eviction as usize),
        per(e + Early::Remake as usize),
        per(e + Early::Barriers as usize),
        per(e + Early::Quiet as usize),
        per(e + Early::TitleCopy as usize),
        per(e + Early::Marks as usize),
        per(e + Early::NoMark as usize),
        per(e + Early::Overlap as usize),
        per(e + Early::CpuRead as usize),
        per(e + Early::Tables as usize),
        per(e + Early::Owing as usize),
        per(e + Early::Done as usize),
        per(e + Early::Settle as usize),
        per(e + Early::InPlace as usize),
    ))
}

/// The frame report's line for asynchronous submission, per frame over
/// `frames` frames: nothing unless a flight was launched.
pub(crate) fn log_frame(frames: f64) {
    crate::slot_group::log(frames);
    super::held::log(frames);
    super::parkheld::log(frames);
    super::overlap::log(frames);
    let syncs = crate::list::take_syncs();
    if syncs.iter().any(|&n| n != 0) {
        tracing::info!(
            "console pipeline syncs the host drops, per frame: top of the pipe {:.1} ({:.1} with flags or control), \
             bottom {:.1} ({:.1}); TARPON_D3D12_INDIRECT_SCOPE is exact against the title's barriers only",
            syncs[0] as f64 / frames,
            syncs[2] as f64 / frames,
            syncs[1] as f64 / frames,
            syncs[3] as f64 / frames,
        );
    }
    if let Some(l) = crate::pipeland::line(frames) {
        tracing::info!("{l}");
    }
    if let Some(l) = crate::pipeland::visible_line(frames) {
        tracing::info!("{l}");
    }
    if let Some(l) = crate::pipeland::owners::line(frames) {
        tracing::info!("{l}");
    }
    if let Some(l) = crate::pipeland::landlock_line(frames) {
        tracing::info!("{l}");
    }
    if let Some(l) = crate::pipeland::mapwait_line(frames) {
        tracing::info!("{l}");
    }
    if let Some(l) = crate::pipeland::shown_line(frames) {
        tracing::info!("{l}");
    }
    super::launchwaits::log(frames);
    if let Some(l) = head_wait_line(frames) {
        tracing::info!("{l}");
    }
    if let Some(l) = super::launchwaits::lock_line(frames, &LAND_NAMES) {
        tracing::info!("{l}");
    }
    cpu_reads::log(frames);
    staging_behind::log(frames);
    crate::gap_prof::log(frames);
    ledger::log(
        frames,
        LAND_US[1][LAND_PHASES].load(Ordering::Relaxed) as f64 / frames.max(f64::MIN_POSITIVE),
    );
    log_landings(frames);
    log_overlap_cost(frames);
    split::log_frame(frames);
    let (flights, us) = take_flight_times();
    let worker = crate::queue::take_worker_us();
    let parts = crate::queue::take_worker_parts();
    let worker_steps = WORKER_FLIGHT_US
        .each_ref()
        .map(|a| a.swap(0, Ordering::Relaxed));
    let mut refusals = crate::queue::take_mapping_refusals(frames);
    if let Some(behind) = crate::queue::take_map_behind(frames) {
        refusals = format!("{refusals}; {behind}");
    }
    let ahead = AHEAD.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    #[cfg(feature = "diagnostics")]
    let ahead_wait = AHEAD_WAIT_US
        .each_ref()
        .map(|a| a.swap(0, Ordering::Relaxed));
    crate::back_split::log(frames);
    crate::gap_trace::log(frames);
    if crate::land_why::on()
        && let Some(line) = crate::land_why::COUNTS.line(frames)
    {
        tracing::info!("{line}");
    }
    crate::refresh_split::log(frames);
    crate::protect_probe::log(frames);
    if let Some(line) = blocked_line(frames) {
        tracing::info!("{line}");
    }
    if let Some(line) = big_flight_line(frames) {
        tracing::info!("{line}");
    }
    if let Some(line) = marks_behind_line(frames) {
        tracing::info!("{line}");
    }
    if let Some(line) = crate::gpu_access::line(frames) {
        tracing::info!("{line}");
    }
    if let Some(line) = crate::fence::take_wait_probe(frames) {
        tracing::info!("{line}");
    }
    if let Some(line) = crate::title_priority::line(frames) {
        tracing::info!("{line}");
    }
    if let Some(line) = crate::thread_census::line(frames) {
        tracing::info!("{line}");
    }
    if crate::host::async_compute_enabled() {
        let per =
            ASYNC_THIS_FRAME.swap(0, Ordering::Relaxed) as f64 / frames.max(f64::MIN_POSITIVE);
        let total = ASYNC_LAUNCHED.load(Ordering::Relaxed);
        let (suffix, direct) = if crate::host::async_compute_direct() {
            ("_DIRECT", " under direct title memory")
        } else {
            ("", "")
        };
        tracing::info!(
            "flights on the second host queue per frame {per:.1}{direct} \
             (TARPON_ASYNC_COMPUTE{suffix}), on the async fence; {total} \
             since the start"
        );
    }
    crate::mem_census::log();
    crate::guard_fast::log(frames);
    if flights == 0 {
        return;
    }
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let [landing, preparing, launching, unasked, idle_preparing] = us.map(ms);
    // The worker's busy time adds up: its parts (host submissions apart),
    // and of its host submissions the flights' steps it ran and the work
    // around them; the rest is its loop. The steps above count every
    // thread's flights: those other threads ran (a present's drain) are
    // named after.
    use crate::queue::WorkerPart;
    let submissions = parts[WorkerPart::Submissions as usize];
    let own_steps: u64 = worker_steps.iter().sum();
    let all_steps = us[0] + us[1] + us[2];
    let named: Vec<String> = crate::queue::WORKER_PART_NAMES
        .iter()
        .zip(parts)
        .enumerate()
        .filter(|&(i, _)| i != WorkerPart::Submissions as usize)
        .map(|(_, (name, us))| format!("{name} {:.1}", ms(us)))
        .collect();
    let rest = worker.saturating_sub(parts.iter().sum());
    tracing::info!(
        "host submissions in flight per frame: {:.1}; ms per frame: submit worker busy {:.1} (waiting for the last \
         to land {landing:.1}, preparing {preparing:.1}, launching {launching:.1}); host GPU idle before them \
         {:.1} (nothing to run {unasked:.1}, preparing {idle_preparing:.1}); the worker's busy time by part: host \
         submissions {:.1} (their landing, preparing and launching on it {:.1}, the work around them {:.1}), {}, \
         its loop {:.1}; landing, preparing and launching on other threads {:.1}; page mappings that landed the \
         flights in the air first, per frame by why: {refusals}",
        flights as f64 / frames,
        ms(worker),
        unasked + idle_preparing,
        ms(submissions),
        ms(own_steps),
        ms(submissions.saturating_sub(own_steps)),
        named.join(", "),
        ms(rest),
        ms(all_steps.saturating_sub(own_steps)),
    );
    // One line a frame summary for any scene: how long the host GPU sat idle
    // before the flights, and which part of the submit chain it waited on.
    {
        let idle = unasked + idle_preparing;
        let part = |p: WorkerPart| ms(parts[p as usize]);
        tracing::info!(
            "GPU idle {idle:.1} ms/frame (host GPU idle before the flights), cause breakdown: the last flight's \
             landing before the next preparation {landing:.1} ms of worker time, page mappings landing the flights \
             first {:.1}, other queued actions landing first {:.1}; GPU idle while preparing {idle_preparing:.1}, \
             with nothing to run {unasked:.1}; flights {:.1} per frame, launching {launching:.1} ms",
            part(WorkerPart::MappingLanding),
            part(WorkerPart::ActionLanding),
            flights as f64 / frames,
        );
    }
    if let Some(line) = crate::slice::line(frames) {
        tracing::info!("{line}");
    }
    let [early, early_us] = SYNCED_EARLY
        .each_ref()
        .map(|a| a.swap(0, Ordering::Relaxed));
    if sync_early_enabled() {
        tracing::info!(
            "heap views synced while the last host submission ran, per frame: {:.1} syncs, {:.1} ms \
             (TARPON_SYNC_EARLY=1)",
            early as f64 / frames,
            early_us as f64 / 1e3 / frames,
        );
    }
    let spec = crate::spec_prep::take();
    if settle_enabled()
        && let Some(line) = crate::spec_prep::report(&spec, frames)
    {
        tracing::info!("{line}");
    }
    if let Some(line) = settle_why_line(frames) {
        tracing::info!("{line}");
    }
    let [beside, landed, again] = sync_lands::take_counts();
    if sync_lands::enabled() {
        tracing::info!(
            "heap syncs behind a flight on tarpon-sync-lands per frame (TARPON_SYNC_LANDS=1): {:.1}, \
             flights landed during them {:.1}, synced again for the views a landing made {:.1}",
            beside as f64 / frames,
            landed as f64 / frames,
            again as f64 / frames,
        );
    }
    let elsewhere = ELSEWHERE.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if prep_ahead_enabled() {
        let per = |n: u64| n as f64 / frames;
        let p = PROBE.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
        let r = &p[Probe::Optimistic as usize + 1..];
        tracing::info!(
            "prep-ahead probe per frame: flights not quiet at landing, for declared ranges {:.1}, write marks {:.1}, \
             work after {:.1}, bottom-of-pipe writes {:.1}, read-backs {:.1}, table textures {:.1}, uploads {:.1}; \
             preparations right behind one {:.1}: behind one not quiet only for ranges/marks/BoP {:.1}; refreshing \
             nothing it declared {:.1}, nothing it wrote {:.1}, nothing a view write reaches {:.1}; could go ahead \
             by ranges {:.1} (if marks were known ahead {:.1})",
            per(r[0]),
            per(r[1]),
            per(r[2]),
            per(r[3]),
            per(r[4]),
            per(r[5]),
            per(r[6]),
            per(p[Probe::Behind as usize]),
            per(p[Probe::RangesOnly as usize]),
            per(p[Probe::CleanKnown as usize]),
            per(p[Probe::CleanActual as usize]),
            per(p[Probe::CleanBound as usize]),
            per(p[Probe::Ceiling as usize]),
            per(p[Probe::Optimistic as usize]),
        );
        tracing::info!(
            "host submissions prepared while the last was in flight per frame: {:.1}, launched while it still \
             was {:.1}; landed it first for: not quiet at landing {:.1}, eviction {:.1}, view remake {:.1}, \
             barrier lists {:.1}, heap fill {:.1}, title copies {:.1}, marks of the new one {:.1}, no second \
             mark {:.1}; behind one not quiet by ranges {:.1} (TARPON_PREP_AHEAD=ranges), landed it first for \
             what it writes {:.1}, CPU reads {:.1}, page tables it reads {:.1}, first reads it may make {:.1}, \
             its run done {:.1}, the settle of its writes at unknown addresses {:.1} (TARPON_SPEC_PREP); pages \
             at other addresses added to flights' writes {:.0}, preparations behind flights whose written pages a \
             host copy shows {:.1} (settled with TARPON_SPEC_PREP, else landed first); building those footprints took {:.2} ms per frame, of it looking for host copies over them {:.2} ms; the alias ranges {:.2} ms, with the merge {:.2} ms, {:.0} spans in a footprint, {:.0} alias runs met before the merge; the alias run view refreshed {:.0} pages a frame taking {:.2} ms",
            per(ahead[0]),
            per(ahead[1]),
            per(ahead[2]),
            per(ahead[3]),
            per(ahead[4]),
            per(ahead[5]),
            per(ahead[6]),
            per(ahead[7]),
            per(ahead[8]),
            per(ahead[9]),
            per(BEHIND_BY_RANGES.swap(0, Ordering::Relaxed)),
            per(ahead[10]),
            per(ahead[11]),
            per(ahead[12]),
            per(ahead[13]),
            per(ahead[2 + Early::Done as usize]),
            per(ahead[2 + Early::Settle as usize]),
            per(elsewhere[0]),
            per(elsewhere[1]),
            per(elsewhere[2]) / 1000.0,
            per(elsewhere[3]) / 1000.0,
            per(elsewhere[4]) / 1000.0,
            per(elsewhere[5]) / 1000.0,
            per(elsewhere[6]),
            per(crate::watch::ALIAS_RUNS_BUILT[2].swap(0, Ordering::Relaxed)),
            per(crate::watch::ALIAS_RUNS_BUILT[0].swap(0, Ordering::Relaxed)),
            per(crate::watch::ALIAS_RUNS_BUILT[1].swap(0, Ordering::Relaxed)) / 1_000_000.0,
        );
        report_land_sites(frames);
        for line in crate::landfirst::report(frames) {
            tracing::info!("{line}");
        }
        #[cfg(feature = "diagnostics")]
        {
            let title_copy = ahead_wait[Early::TitleCopy as usize];
            let buffer_overlap = ahead_wait[Early::Overlap as usize];
            let cpu_read = ahead_wait[Early::CpuRead as usize];
            let other = ahead_wait.iter().sum::<u64>() - title_copy - buffer_overlap - cpu_read;
            tracing::info!(
                "prep-ahead GPU fence wait ms/frame: title copies {:.2}, overlapping buffer work {:.2}, \
                 CPU reads {:.2}, other {:.2}",
                ms(title_copy),
                ms(buffer_overlap),
                ms(cpu_read),
                ms(other),
            );
        }
    }
}

/// Why a landed flight was not quiet at landing, as bits of the probe below.
#[derive(Clone, Copy)]
pub(crate) enum NotQuiet {
    /// Ranges its shaders write, declared before it ran.
    Declared,
    /// Its shaders mark what they write through views (known only after).
    Marks,
    /// Work after it (title memory written at computed addresses).
    After,
    /// Bottom-of-pipe writes.
    BottomOfPipe,
    /// Texture read-backs.
    ReadBack,
    /// Table textures it brought up to date.
    Textures,
    /// Heap uploads of its own (their staging is rewound by the next).
    Uploads,
}

const NOT_QUIET: usize = NotQuiet::Uploads as usize + 1;
// `TARPON_LAND_WHY` counts the same bits in the same order.
const _: () = assert!(NOT_QUIET == crate::land_why::REASONS);

/// The `TARPON_PREP_AHEAD` probe's counts since the last frame report:
/// [`Probe`]'s slots, then per [`NotQuiet`] reason the flights that had it.
static PROBE: [AtomicU64; Probe::Optimistic as usize + 1 + NOT_QUIET] =
    [const { AtomicU64::new(0) }; Probe::Optimistic as usize + 1 + NOT_QUIET];

/// What the probe counts of preparations right behind a flight that was not
/// quiet at landing (prepared after it landed, as Wait-Before-Prep does).
#[derive(Clone, Copy)]
enum Probe {
    /// Such preparations.
    Behind,
    /// Of them, behind a flight not quiet only for what a range rule can
    /// check: declared ranges, write marks, bottom-of-pipe writes.
    RangesOnly,
    /// Of them, refreshing nothing in the ranges the flight declared or
    /// wrote at its bottom of pipe (known before it lands).
    CleanKnown,
    /// Of them, refreshing nothing in what the flight actually wrote,
    /// marked pages included (known only once it landed).
    CleanActual,
    /// [`Self::CleanKnown`], and, behind a flight marking its writes,
    /// refreshing no host copy any view writes can reach.
    CleanBound,
    /// [`Self::RangesOnly`] and [`Self::CleanBound`]: what a range rule
    /// could prepare behind its flight.
    Ceiling,
    /// [`Self::RangesOnly`] and [`Self::CleanActual`]: the same, if what a
    /// flight marks were known before it ran.
    Optimistic,
}

/// A flight as it landed, for the probe: its fence, why it was not quiet,
/// the ranges it wrote (declared and bottom-of-pipe), and the pages its
/// shaders marked.
struct Landed {
    fence: u64,
    reasons: u8,
    wrote: Vec<(usize, usize)>,
    marked: Vec<(usize, usize)>,
}

/// What the landing in progress wrote, filled by [`probe_wrote`] and
/// [`probe_marked`] (one landing at a time, under `Host::submitted`).
/// Title ranges as start and length.
type Spans = Vec<(usize, usize)>;
static PROBE_SINK: std::sync::Mutex<(Spans, Spans)> =
    std::sync::Mutex::new((Vec::new(), Vec::new()));
static LAST_LANDED: std::sync::Mutex<Option<Landed>> = std::sync::Mutex::new(None);

thread_local! {
    /// While a flight is prepared with the probe on: the host-copy ranges
    /// its refreshes rewrite (copy, address, bytes).
    static PROBE_ASKED: std::cell::RefCell<Option<Vec<(usize, usize, usize)>>> =
        const { std::cell::RefCell::new(None) };
}

/// A refresh of a written copy's range (`crate::host::Batch::add`).
pub(crate) fn probe_refresh(copy: usize, address: usize, len: usize) {
    PROBE_ASKED.with(|p| {
        if let Some(asked) = p.borrow_mut().as_mut() {
            asked.push((copy, address, len));
        }
    });
}

/// A landing begins writing back.
pub(crate) fn probe_landing_starts() {
    if prep_ahead_enabled() {
        let mut sink = PROBE_SINK.lock().unwrap_or_else(|e| e.into_inner());
        sink.0.clear();
        sink.1.clear();
    }
}

/// The landing writes `[address, address + len)` of title memory: a range
/// shaders declared, or a bottom-of-pipe write.
pub(crate) fn probe_wrote(address: usize, len: usize) {
    if prep_ahead_enabled() {
        PROBE_SINK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .push((address, len));
    }
}

/// The landing writes back a page shaders marked.
pub(crate) fn probe_marked(address: usize, len: usize) {
    if prep_ahead_enabled() {
        PROBE_SINK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .push((address, len));
    }
}

/// Whether any of the half-open `a` ranges overlaps any of `b` (each as
/// start and length), sorting both.
fn overlaps(a: &mut [(usize, usize)], b: &mut [(usize, usize)]) -> bool {
    a.sort_unstable();
    b.sort_unstable();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let (a0, a1) = (a[i].0, a[i].0.saturating_add(a[i].1));
        let (b0, b1) = (b[j].0, b[j].0.saturating_add(b[j].1));
        if a0 < b1 && b0 < a1 && a1 > a0 && b1 > b0 {
            return true;
        }
        if a1 <= b1 { i += 1 } else { j += 1 }
    }
    false
}

/// Counts the preparation that just refreshed `asked` against `landed`, the
/// flight that landed right before it.
fn probe_compare(landed: &Landed, asked: &[(usize, usize, usize)]) {
    use NotQuiet as N;
    let bit = |r: N| landed.reasons & (1 << r as u8) != 0;
    let ranges_only = landed.reasons
        & !((1 << N::Declared as u8)
            | (1 << N::Marks as u8)
            | (1 << N::BottomOfPipe as u8)
            | (1 << N::Textures as u8)
            | (1 << N::Uploads as u8))
        == 0;
    let mut refreshed: Vec<(usize, usize)> = asked.iter().map(|&(_, a, n)| (a, n)).collect();
    let clean_known = !overlaps(&mut refreshed, &mut landed.wrote.clone());
    let mut actual: Vec<(usize, usize)> =
        landed.wrote.iter().chain(&landed.marked).copied().collect();
    let clean_actual = !overlaps(&mut refreshed, &mut actual);
    let clean_bound = clean_known
        && (!bit(N::Marks) || {
            let owners = crate::shadow::mark_owners();
            !asked.iter().any(|(copy, ..)| owners.contains(copy))
        });
    let count = |p: Probe, on: bool| {
        if on {
            PROBE[p as usize].fetch_add(1, Ordering::Relaxed);
        }
    };
    count(Probe::Behind, true);
    count(Probe::RangesOnly, ranges_only);
    count(Probe::CleanKnown, clean_known);
    count(Probe::CleanActual, clean_actual);
    count(Probe::CleanBound, clean_bound);
    count(Probe::Ceiling, ranges_only && clean_bound);
    count(Probe::Optimistic, ranges_only && clean_actual);
}

#[cfg(test)]
pub(super) fn probe_counts() -> Vec<u64> {
    PROBE.iter().map(|a| a.load(Ordering::Relaxed)).collect()
}

/// A bottom-of-pipe value write of a flight in the air
/// (`TARPON_EARLY_PUMP=1`): asked by held segments' waits while the
/// flight flies ([`Host::in_air_bop_writer`]), dropped with the flight at
/// its landing.
#[derive(Clone, Copy, Debug)]
struct BopWrite {
    address: usize,
    bytes: usize,
    value: u64,
}

/// The last write in `writes` at `addr` of at least `need` bytes, and
/// whether its value satisfies `wait`; `None` if there is none (the same rule
/// as [`HostList::will_write`]).
fn bop_write_satisfies(
    writes: &[BopWrite],
    addr: usize,
    need: usize,
    wait: &crate::hold::ValueWait,
) -> Option<bool> {
    writes
        .iter()
        .rev()
        .find(|w| w.address == addr && w.bytes >= need)
        .map(|w| wait.holds_for(w.value) == Some(true))
}

struct InFlight {
    fence_value: u64,
    queue_fence_value: u64,
    is_async: bool,
    segments: Vec<Arc<HostList>>,
    /// `TARPON_EARLY_PUMP=1`: its lists' bottom-of-pipe value writes,
    /// collected at send time; empty with the switch off.
    bop_writes: Vec<BopWrite>,
    /// Copies whose pages it armed for its shaders' undeclared writes
    /// ([`arm_undeclared`]), disarmed once it has landed.
    armed: Vec<Arc<crate::shadow::Shadow>>,
    /// `TARPON_FLIGHT_LEDGER`: the copies the landing of the flight ahead
    /// armed for it ([`ledger::Effect::Arm`]), disarmed as `armed` is.
    armed_late: Option<Arc<Mutex<Vec<Arc<crate::shadow::Shadow>>>>>,
    uploads: Option<crate::bindless::Uploads>,
    batch: Batch,
    heaps: Vec<Arc<crate::bindless::Viewed>>,
    split_count: usize,
    started: std::time::Instant,
    prepared: std::time::Instant,
    launched: std::time::Instant,
    waited: bool,
    /// Whether its landing changes nothing a later preparation reads: no
    /// uploads of its own, and every list quiet at landing.
    quiet: bool,
    /// Title fences attached behind it.
    signals: Vec<(usize, u64)>,
    /// Not quiet, but what its landing writes is known
    /// (`TARPON_PREP_AHEAD=ranges`).
    writes: Option<Writes>,
    /// Not quiet, and why what its landing writes is not known.
    unknown: Option<Unknown>,
    /// Flight slot index (`0..MAX_FLIGHTS_CAP`) owning this submission's
    /// upload pool, barrier lists, and end-of-submission mark.
    slot: usize,
    /// `TARPON_LAUNCH_HELD=1`: launched held and not yet released
    /// ([`Host::release_held_front`]).
    held: Option<Arc<super::held::HeldLaunch>>,
    /// `TARPON_MARKS_BEHIND`: a marking flight was launched behind it while
    /// it was in the air: its landing peeks at the view-write marks and
    /// leaves them, the read marks and the counts to the last lander.
    peeks_marks: bool,
    /// `TARPON_MARKS_BEHIND`: its marked writes, if any, reach memory read
    /// in place only ([`marks_in_place`]): a marking flight may fly behind it.
    in_place_marks: bool,
    /// The host copies its marked writes reach (`TARPON_MARKS_BEHIND`'s
    /// report), as pointers.
    ///
    /// None where not known (programs using title memory, or other
    /// reasons [`marks_in_place`] gives).
    host_reach: Option<Vec<usize>>,
    /// Its programs mark reads of slots of heaps they index
    /// ([`owing_exact`]).
    reads_heaps: bool,
    /// `TARPON_FLIGHTS_OVERLAP=check`: its landing's writes are not known
    /// only for bottom-of-pipe writes into memory read in place; with the
    /// switch on they would be.
    would_overlap: bool,
    /// What the preparations of the flights behind it left for its landing
    /// (`TARPON_CPU_READS_BEHIND=1` reads of title memory,
    /// `TARPON_STAGING_BEHIND=1` texture staging, `TARPON_FLIGHT_LEDGER`
    /// both): its landing runs them after its own writes
    /// ([`ledger::activate`]).
    ledger: ledger::Ledger,
    /// `TARPON_PIPELAND=count`: the union of the binding reasons
    /// (`crate::pipeland::BOP` ...) of the flights that wait on the GPU for
    /// its landing; 0 where none does.
    pipeland_waiters: u8,
    /// The binding mask of the first launch that registered a wait for this landing (0: none yet).
    pipeland_first: u8,
    /// The span of its preparing, launch and flight, ended when it has
    /// landed (`TARPON_GPU_RELEASE_EXACT=1`, `release_exact`).
    _span: Option<crate::release_exact::Span>,
}

impl HostList {
    /// Whether the list's landing writes title memory `[from, to)` on the
    /// CPU: a bottom-of-pipe write there, or any read-back into title
    /// memory ([`Host::flights_land_into`]).
    fn lands_into(&self, from: usize, to: usize) -> bool {
        let d = self.deferred();
        d.has_footprint_readback
            || d.writes
                .iter()
                .any(|&(at, _, bytes)| at < to && from < at.saturating_add(bytes))
    }
}

// SAFETY: Every field is `Send` (D3D12 objects are free-threaded; `HostList`
// and `Uploads` — including its owned upload list and `ReadyDrain` — are
// `Send`; `Batch` holds `Arc<Shadow>` and ranges).
unsafe impl Send for InFlight {}

impl Host {
    /// `TARPON_EARLY_PUMP=1` (D3 step 0): whether a flight in the air
    /// (asked newest first) bottom-of-pipe writes a value that satisfies
    /// `wait`, and which fence its queue signals at when it lands, so a
    /// held segment may be taken for it: the piece waits on that fence
    /// value at its head, on the GPU. The same rule as
    /// [`HostList::will_write`]: the last write at the address, at least
    /// `wait.bytes` of it, holding for `wait`. `None` with the switch off
    /// or when no flight in the air writes it.
    pub(crate) fn in_air_bop_writer(
        &self,
        wait: &crate::hold::ValueWait,
    ) -> Option<crate::hold::InAir> {
        if !early_pump_enabled() {
            return None;
        }
        let addr = wait.address as usize;
        let need = usize::from(wait.bytes);
        let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
        for f in state.flights.iter().rev() {
            // The newest flight that writes the address decides, by its last
            // write there: an older flight's value is overwritten by it.
            match bop_write_satisfies(&f.bop_writes, addr, need, wait) {
                Some(true) => {
                    return Some(crate::hold::InAir {
                        is_async: f.is_async,
                        queue_fence_value: f.queue_fence_value,
                    });
                }
                Some(false) => return None,
                None => {}
            }
        }
        None
    }

    /// `TARPON_HEAPSYNC_COVER_CHAIN=1`: [`Self::in_air_bop_writer`]
    /// asked without waiting for the flights' lock (from the title's
    /// `ExecuteCommandLists` or Signal): `false` while another thread holds
    /// it, so the waiting segment is left to a later walk.
    pub(crate) fn in_air_bop_writes_now(&self, wait: &crate::hold::ValueWait) -> bool {
        if !early_pump_enabled() {
            return false;
        }
        let addr = wait.address as usize;
        let need = usize::from(wait.bytes);
        let state = match self.flight.try_lock() {
            Ok(state) => state,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        // The newest flight that writes the address decides.
        state
            .flights
            .iter()
            .rev()
            .find_map(|f| bop_write_satisfies(&f.bop_writes, addr, need, wait))
            .unwrap_or(false)
    }

    /// Runs `segments` with Flight-1 overlap when enabled: prepares and
    /// launches them on the host queue and returns while the GPU executes.
    /// Wait-Before-Prep: the flight in the air lands first, unless
    /// `TARPON_PREP_AHEAD=1` lets this one be prepared behind it
    /// ([`prep_ahead_enabled`]), at most two in flight.
    /// `in_air_waits` (`TARPON_EARLY_PUMP=1`): the flights in the air the
    /// piece was taken for; the queue waits on their fence values at the
    /// piece's head, on the GPU, before its lists run.
    /// Falls back to synchronous execution when Flight-1 is disabled or when
    /// per-submission diagnostics tracing is active on this frame.
    #[cfg(test)]
    pub(crate) fn execute_flight1(&self, segments: Vec<Arc<HostList>>, barrier_before: Vec<bool>) {
        self.execute_flight1_on(segments, barrier_before, false, &[]);
    }

    pub(crate) fn execute_flight1_on(
        &self,
        segments: Vec<Arc<HostList>>,
        barrier_before: Vec<bool>,
        use_async_queue: bool,
        in_air_waits: &[crate::hold::InAir],
    ) {
        if segments.is_empty() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let traced = crate::capture::listed(crate::queue::presented() + 1);
        #[cfg(not(feature = "diagnostics"))]
        let traced = false;
        if !flight1_enabled() || traced {
            self.execute_sync_segments(segments, barrier_before);
            return;
        }

        let asked = std::time::Instant::now();
        let mut submitted = {
            let _t = super::launchwaits::time(super::launchwaits::Site::SubmittedLock);
            let begun = super::launchwaits::lock_wait_begin();
            let held = crate::hang::lock(&self.submitted, &HANG_SUBMITTED);
            super::launchwaits::lock_wait_end(begun);
            held
        };
        let _holding = Holding::enter();
        self.probe_lost_deferred(&mut submitted);
        let ahead = prep_ahead_enabled();
        let limit = max_flights();
        let mut slot = 0usize;
        if ahead {
            // Sliding window: keep fewer than `limit` flights in the air and
            // ensure `slot` is free before reusing its upload/barrier/mark pool.
            loop {
                let next_slot = ((*submitted + 1) as usize) % limit;
                let decided = {
                    let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
                    let landing = state.landing_view.as_ref().map(|l| (l.slot, l.fence_value));
                    let flights: Vec<(usize, u64)> = state
                        .flights
                        .iter()
                        .map(|f| (f.slot, f.fence_value))
                        .collect();
                    if landing.is_some() {
                        crate::pipeland::met_landing(crate::pipeland::Met::Window);
                    }
                    crate::pipeland::window(limit, next_slot, landing, &flights)
                };
                let v = match decided {
                    crate::pipeland::Window::Free => {
                        slot = next_slot;
                        break;
                    }
                    crate::pipeland::Window::LandFirst(v) => v,
                    // Step 1a.4 (`TARPON_PIPELAND=landlock`): the flight
                    // landing beside this preparation owns the slot or fills
                    // the window: wait for its landing, then decide again.
                    // (Without the landing lock no preparation runs during
                    // a landing.)
                    crate::pipeland::Window::AfterLanding(_) => {
                        drop(self.take_land(crate::pipeland::Wait::Window));
                        continue;
                    }
                };
                let _t = super::launchwaits::time(super::launchwaits::Site::WindowFull);
                self.finish_flight_locked(&mut submitted, Some(v), None);
            }
        }
        // Behind all flights in the air when every one is quiet at landing or
        // (`TARPON_PREP_AHEAD=ranges`) has known writes: union what the
        // preparation must keep off.
        let mut shown = false;
        // `TARPON_BIG_FLIGHT_STATS`: what kept this flight from launching
        // behind the one in the air (the slot of [`BLOCKED`]).
        let mut big_slot: Option<usize> = None;
        // `TARPON_FLIGHTS_OVERLAP=1`: the newest flight in the air whose
        // landing writes into memory read in place, which this one waits
        // for on the GPU; `=check`: whether the flights in the air would
        // have let this one be prepared behind them.
        let mut landed_wait = None;
        let mut would_overlap = false;
        SHOWN_QUEUED.with(|c| c.borrow_mut().take());
        let (behind, ahead_of) = if ahead {
            let mut state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            landed_wait = state
                .ahead()
                .filter(|f| f.writes.is_some_and(Writes::is_in_place))
                .map(|f| f.fence_value)
                .max();
            would_overlap = super::overlap::check()
                && state.ahead().any(|f| f.would_overlap)
                && state
                    .ahead()
                    .all(|f| f.quiet || f.writes.is_some() || f.would_overlap);
            if state.ahead().next().is_none() {
                (false, None)
            } else if state.ahead().all(|f| f.quiet) {
                (true, None)
            } else if state.ahead().all(|f| f.quiet || f.writes.is_some()) {
                let mut combined = Writes::default();
                for f in state.ahead() {
                    if let Some(w) = f.writes {
                        combined.merge(w);
                    }
                }
                let mut all = combined.behind();
                // PIPELAND2 (`TARPON_PIPELAND=shown`): where a host copy
                // showing what they write is the only unknown, the copies'
                // refresh goes on the newest flight's ledger (run at its
                // landing, after every copy-back ahead) and this flight's
                // launch waits for that landing on the GPU: nothing lands
                // or settles here, and the preparation goes on behind them
                // as behind flights whose writes are all known.
                shown_queue_at_start(&mut state, &mut all);
                // A host copy shows what they write and nothing settles
                // (`Writes::behind`): they land first, as flights whose
                // writes are not known.
                if all.unknown != 0 && !settle_enabled() {
                    shown = true;
                    (false, None)
                } else {
                    if all.unknown != 0 {
                        note_settle_why(all.unknown);
                    }
                    (true, Some(all))
                }
            } else {
                (false, None)
            }
        } else {
            (false, None)
        };
        if !behind {
            if ahead && self.has_in_flight() {
                AHEAD[2 + Early::NotQuiet as usize].fetch_add(1, Ordering::Relaxed);
            }
            let first_unknown = {
                let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
                if state.ahead().next().is_none() {
                    None
                } else {
                    let first = state.ahead().find_map(|f| f.unknown);
                    let other = if shown {
                        Unknown::CopyShown
                    } else {
                        Unknown::After
                    };
                    Some(first.unwrap_or(other))
                }
            };
            let slot_blocked = match first_unknown {
                None => Blocked::NoneInAir as usize,
                Some(u) => Blocked::Unknown as usize + u as usize,
            };
            big_slot = Some(slot_blocked);
            note_blocked(slot_blocked);
            // `TARPON_SYNC_EARLY=1`: what the title wrote into its heaps is
            // mirrored while Flight N-1 still runs, not after it landed.
            if sync_early_enabled() && self.has_in_flight() {
                let started = std::time::Instant::now();
                crate::host::PREP_FENCE.store(*submitted + 1, Ordering::Relaxed);
                crate::descriptor::sync_heaps();
                SYNCED_EARLY[0].fetch_add(1, Ordering::Relaxed);
                SYNCED_EARLY[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // Wait-Before-Prep: drain Flight N-1 completely before Flight N
            // touches any shared Shadow, upload staging pool, or Mark
            // buffer (and, without `TARPON_SYNC_EARLY`, descriptor heap).
            {
                let _t = super::launchwaits::time(super::launchwaits::Site::LandBeforePrep);
                self.finish_flight_locked(&mut submitted, None, None);
            }
            if would_overlap {
                super::overlap::add(super::overlap::Count::Would, 1);
                super::overlap::add_wait(asked.elapsed());
            }
        }
        let landed = std::time::Instant::now();
        // `TARPON_CRITPATH=1`: the preparing phases so far, for this
        // flight's share.
        let phases_at_landed = crate::timeline::critpath_on().then(crate::hitch::prep_phases_now);

        let next = *submitted;
        if behind {
            AHEAD[0].fetch_add(1, Ordering::Relaxed);
            LANDED_FOR.with(|c| c.set(None));
            let counter: *mut u64 = &mut *submitted;
            PREP_AT.with(|c| c.set(Some(std::time::Instant::now())));
            PREP_LANDING_US.with(|c| c.set(0));
            PREPARING_AHEAD.with(|c| c.set(Some((self as *const Host, counter))));
            if ahead_of.is_some() {
                BEHIND_BY_RANGES.fetch_add(1, Ordering::Relaxed);
            }
            cpu_reads::begin(ahead_of.as_ref());
            AHEAD_OF.with(|w| *w.borrow_mut() = ahead_of);
            if land_at_start()
                && self
                    .flight
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .flights
                    .iter()
                    .any(|f| !f.ledger.is_empty())
            {
                crate::landfirst::set_reader("start of a preparation behind flights", None, || {
                    "a flight in the air has queued effects (land_at_start)".into()
                });
                land_ahead(Early::Overlap);
            }
        }
        let probing = ahead && !behind;
        if probing {
            PROBE_ASKED.with(|p| *p.borrow_mut() = Some(Vec::new()));
        }
        let prep = {
            let run_refs: Vec<&HostList> = segments.iter().map(|s| &**s).collect();
            self.prepare_submission(next, slot, &run_refs, &barrier_before, false)
        };
        cpu_reads::end();
        // `TARPON_SPEC_PREP=1`: a flight whose landing writes title memory
        // at unknown addresses lands before the next is launched (its
        // settle, in `prepare_submission`, did that already).
        let left_unknown = ahead_of_unknown();
        debug_assert!(
            !(left_unknown && self.has_in_flight()),
            "a preparation behind a flight with unknown writes did not settle"
        );
        if left_unknown {
            settle_landing();
        }
        // Of the preparing, the wait for that landing: counted as landing.
        let prep_wait = prep.landing_wait;
        if probing {
            let asked = PROBE_ASKED
                .with(|p| p.borrow_mut().take())
                .unwrap_or_default();
            let landed = LAST_LANDED.lock().unwrap_or_else(|e| e.into_inner()).take();
            // Only right behind the flight that landed last, with nothing
            // submitted between.
            if let Some(landed) = landed.filter(|l| l.reasons != 0 && l.fence == next) {
                probe_compare(&landed, &asked);
            }
        }
        // Still behind a flight in the air: it lands before this one runs if
        // this one marks its writes, or if there is no second mark.
        // `TARPON_MARKS_BEHIND`: unless its marked writes and theirs reach
        // memory read in place only, and it reads no view a landing ahead
        // of it could make ([`Host::stays_behind`]).
        let book_started = std::time::Instant::now();
        let air_before = self.has_in_flight();
        let marks = segments.iter().any(|s| s.marks_writes());
        // `TARPON_ASYNC_QUEUE=1` under direct title memory: its title
        // compute queues' segments go to the second host queue (`split`),
        // launched here in calls of their own, never split at preludes.
        // An all-compute piece flies whole on the second host queue instead
        // (`TARPON_ASYNC_COMPUTE_DIRECT=1`, D7): the cut is for mixed
        // pieces, which such a piece never is.
        let mut splitting = split::applies()
            && segments.iter().any(|s| split::is_compute(s))
            && !(use_async_queue && crate::host::async_compute_direct());
        let in_place_marks = marks_behind_enabled().then(|| marks_in_place(&segments, &prep.heaps));
        if marks && matches!(in_place_marks, Some(Err(NotBehind::TitleMemory))) {
            TITLE_FLIGHTS[usize::from(self.has_in_flight())].fetch_add(1, Ordering::Relaxed);
        }
        let mut hold = false;
        // The host copies its marked writes reach where they are not memory
        // read in place: reported by `TARPON_MARKS_BEHIND`, and what
        // `TARPON_MARKS_LAND_WAIT` keeps apart from the flights ahead.
        let reach = if marks
            && (matches!(in_place_marks, Some(Err(NotBehind::HostCopy)))
                || matches!(in_place_marks, Some(Err(NotBehind::TitleMemory))) && land_tables())
        {
            host_reach(&segments, &prep.heaps)
        } else {
            Vec::new()
        };
        // None: not known.
        let new_reach: Option<Vec<usize>> = match in_place_marks {
            _ if !marks => Some(Vec::new()),
            Some(Ok(())) => Some(Vec::new()),
            Some(Err(NotBehind::HostCopy)) => {
                Some(reach.iter().map(|(c, _)| Arc::as_ptr(c) as usize).collect())
            }
            Some(Err(NotBehind::TitleMemory)) if land_tables() => {
                Some(reach.iter().map(|(c, _)| Arc::as_ptr(c) as usize).collect())
            }
            _ => None,
        };
        // `TARPON_MARKS_LAND_WAIT=1`: the newest landing it waits for.
        let mut marks_wait: Option<u64> = None;
        if let Some(in_place) = in_place_marks.filter(|_| behind && self.has_in_flight()) {
            if let Err((why, cause)) = self.stays_behind(marks, in_place, &prep.heaps) {
                let air: Vec<Option<Vec<usize>>> = {
                    let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
                    state.flights.iter().map(|f| f.host_reach.clone()).collect()
                };
                if marks && (!reach.is_empty() || matches!(why, Early::Marks)) {
                    let air_all: Vec<usize> = air.iter().flatten().flatten().copied().collect();
                    note_reach(&reach, &air_all);
                }
                match self.land_wait_for(cause, why, new_reach.as_deref(), &air) {
                    Some(fence) => marks_wait = Some(fence),
                    None => {
                        crate::landfirst::set_reader(
                            "launch of the new flight (its marked writes, or what it reads, meet the flights ahead)",
                            None,
                            || format!("not behind for {cause:?}; reach {} host copies", reach.len()),
                        );
                        land_ahead(why)
                    }
                }
            }
        } else if behind && marks {
            // `TARPON_LAUNCH_HELD=1`: marking, it is launched held behind
            // the flights in the air instead, and runs once they landed
            // ([`Self::release_held_front`]); not one split over two host
            // queues, which is launched here, not by the launch worker.
            hold = !splitting && self.may_hold();
            if !hold {
                crate::landfirst::set_reader("launch of a marking flight", None, || {
                    "it cannot be held behind the flights in the air".into()
                });
                land_ahead(Early::Marks);
            }
        }
        if behind && self.has_in_flight() && self.mark_for_slot(slot).is_none() {
            crate::landfirst::set_reader("launch of the new flight", None, || {
                "no second write mark for its slot".into()
            });
            land_ahead(Early::NoMark);
        }
        if behind && air_before && self.has_in_flight() {
            COST_US[3].fetch_add(book_started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        // `TARPON_FLIGHTS_OVERLAP=1`: behind a flight whose landing writes
        // into memory read in place, the queue waits for that landing on the
        // GPU before this one's lists; held, the release comes after it; a
        // launch split over two queues, or no such wait here, lands it first.
        // `TARPON_CPU_READS_BEHIND=1`: the newest flight in the air runs
        // reads this preparation queued at its landing: this one waits for
        // that landing too (as it lands first if it cannot).
        let (queued_wait, queued_stages) = if behind {
            let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            // The newest flight in the air that has queued effects, not just
            // the newest flight: an effect a preparation queued on an older
            // flight (a refresh of a host copy, staged textures) is run by
            // that flight's landing, and this one may read what it makes
            // visible. On the host queue the newer flights' own waits stand
            // ahead of this one's lists, but a flight flown on the second
            // host queue is ordered behind none of them.
            match crate::pipeland::queued_landing(
                state
                    .flights
                    .iter()
                    .map(|f| (f.fence_value, !f.ledger.is_empty(), f.ledger.has_stages())),
            ) {
                Some((v, stages)) => (Some(v), stages),
                None if state.flights.is_empty() => state
                    .landing_view
                    .as_ref()
                    .filter(|l| l.ledger_queued)
                    .map_or((None, false), |l| (Some(l.fence_value), l.ledger_stages)),
                None => (None, false),
            }
        } else {
            (None, false)
        };
        // For the staging line: whether the landing's queued textures were
        // the only reason to wait for it.
        let queued_only = queued_stages
            && landed_wait
                .filter(|_| behind)
                .is_none_or(|v| queued_wait.is_some_and(|q| q > v))
            && marks_wait.is_none_or(|v| queued_wait.is_some_and(|q| q > v));
        // `TARPON_CUT_STAGING_WHOLE=1`: a flight to cut over both host
        // queues that waits on the GPU for a landing that stages textures
        // on the second lane is not cut: the wait would stand at the head
        // of that lane ahead of the staging copies the landing waits for
        // (it landed the flight first on the CPU, site `InPlace`). It flies
        // whole on the host queue behind the wait; the cut only spreads
        // work over two queues, so nothing else changes.
        if splitting && !hold && behind && !super::overlap::staging_lane_active() {
            let waits_for_stages = landed_wait
                .max(queued_wait)
                .max(marks_wait)
                .is_some_and(|v| {
                    self.flight
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .stages_upto(v)
                });
            if waits_for_stages {
                super::overlap::add(super::overlap::Count::CutWithStages, 1);
                if super::overlap::cut_staging_whole() {
                    super::overlap::add(super::overlap::Count::CutWhole, 1);
                    splitting = false;
                }
            }
        }
        // `TARPON_LANDED_CPU_WAIT=1`: the wait for `landed_wait` is on the CPU.
        let mut cpu_wait = false;
        // `TARPON_STAGE_WAIT_OWN_LANE=1`: the GPU wait for `landed_wait` is
        // on lane 0 alone.
        let mut own_lane_wait = false;
        let mut async_here = use_async_queue
            && !splitting
            && crate::host::async_compute_enabled()
            && (!crate::direct::active() || crate::host::async_compute_direct())
            && self.async_queue().is_some()
            && self.async_fence().is_some();
        // `TARPON_PIPELAND=count`: the three reasons, before they are
        // joined into the one value waited for.
        let pipeland_parts = (landed_wait.filter(|_| behind), queued_wait, marks_wait);
        let mut landed_wait = landed_wait
            .filter(|_| behind)
            .max(queued_wait)
            .max(marks_wait);
        // The texture staging copies of a landing run on a compute queue,
        // which is the second Metal lane (`staging_behind`): a wait for that
        // landing queued on the second lane would stand ahead of them while
        // the landing waits for them to finish. A flight that would fly
        // whole on the second host queue flies on the host queue instead,
        // where its wait is free of them; a cut one (its second queue waits
        // on the lane) lands the one it is behind first.
        if let Some(v) = landed_wait
            && (super::overlap::lane_wide_wait()
            || super::overlap::nolane_stage_park()
            || async_here
            || (splitting && super::overlap::split_landed_wait()))
            && !hold
            && self
                .flight
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .stages_upto(v)
            // `TARPON_STAGING_LANE=1`: the staging copies are on a queue of
            // their own, no wait stands ahead of them (not for a landing
            // with other effects besides, `TARPON_STAGING_LANE_STAGES_ONLY=1`).
            && (!super::overlap::staging_lane_active()
                || self
                    .flight
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .mixed_upto(v)
                    .then(|| super::overlap::add(super::overlap::Count::StagingMixed, 1))
                    .is_some()
                    && super::overlap::staging_stages_only())
        {
            if !splitting
                && prep.native_boundaries.is_empty()
                && HELD_IN_AIR.load(Ordering::Acquire) == 0
                && super::overlap::stage_wait_own_lane()
                && super::overlap::gpu_wait_available(self)
            {
                // The flight is committed at once, behind a GPU wait on
                // lane 0 alone (it flies whole on the host queue, as for
                // `StagingHostQueue`); the landing's staging copies on lane 1
                // run ahead of everything committed there later, which the
                // lane-1 gate parks ([`submit_launch`]) until the landing.
                own_lane_wait = true;
                async_here = false;
                super::overlap::add(super::overlap::Count::OwnLaneDecided, 1);
            } else if async_here && !super::overlap::lane_wide_wait() {
                async_here = false;
                super::overlap::add(super::overlap::Count::StagingHostQueue, 1);
            } else if super::overlap::landed_cpu_wait()
                // A cut flight parks too where its launch goes to
                // `tarpon-launch` with its plan (`TARPON_SPLIT_ASYNC_LAUNCH=1`).
                && (!splitting || (!hold && split_async_launch_enabled()))
                && prep.native_boundaries.is_empty()
            {
                // The launch is parked until the landing (`submit_launch`);
                // the flights in the air land beside (`tarpon-flight`).
                cpu_wait = true;
                super::overlap::add(super::overlap::Count::CpuWaits, 1);
                // `TARPON_NOLANE_STAGE_PARK=1`: the landing's staging copies
                // go on lane 0 after the flights in the air, then this one.
                if super::overlap::nolane_stage_park() {
                    super::overlap::add(super::overlap::Count::NolaneParks, 1);
                }
            } else {
                super::overlap::add(super::overlap::Count::LandedFirst, 1);
                crate::landfirst::set_reader(
                    "GPU wait of the new flight for a landing that stages textures (lane-wide wait)",
                    None,
                    || {
                        format!(
                            "waits on landing {v}: in-place bottom-of-pipe writes {:?}, queued effects {:?}, marks {:?}; \
                             the landing's staging copies run on lane 1 behind that wait",
                            pipeland_parts.0, pipeland_parts.1, pipeland_parts.2
                        )
                    },
                );
                land_ahead(Early::InPlace);
                landed_wait = None;
            }
        }
        if landed_wait.is_some() {
            super::overlap::add(super::overlap::Count::Behind, 1);
            let cut_waits = splitting && super::overlap::split_landed_wait();
            if hold {
                landed_wait = None;
            } else if (splitting && !cut_waits) || !super::overlap::gpu_wait_available(self) {
                if self.has_in_flight() {
                    super::overlap::add(super::overlap::Count::LandedFirst, 1);
                    super::overlap::add(
                        if splitting {
                            super::overlap::Count::SplitLanded
                        } else {
                            super::overlap::Count::NoWaitLanded
                        },
                        1,
                    );
                    crate::landfirst::set_reader(
                        "GPU wait of the new flight for a landing",
                        None,
                        || {
                            format!(
                                "{}: waits on landing {:?}; in-place bottom-of-pipe {:?}, queued {:?}, marks {:?}",
                                if splitting { "cut over both host queues, split wait off" } else { "no GPU wait here" },
                                landed_wait, pipeland_parts.0, pipeland_parts.1, pipeland_parts.2
                            )
                        },
                    );
                    land_ahead(Early::InPlace);
                }
                landed_wait = None;
            } else if cut_waits {
                super::overlap::add(super::overlap::Count::SplitWaits, 1);
            }
        }
        // `TARPON_NOLANE_STAGE_PARK=1` guard: with no second lane, a flight
        // behind a landing that stages textures must not hold a GPU wait for
        // it: that wait would stand ahead of the staging copies on lane 0,
        // and the landing waits for them. Counted, must be 0.
        if super::overlap::nolane_stage_park()
            && !cpu_wait
            && let Some(v) = landed_wait
            && self
                .flight
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .stages_upto(v)
        {
            super::overlap::add(super::overlap::Count::NolaneGpuWait, 1);
            tracing::error!(
                value = v,
                "TARPON_NOLANE_STAGE_PARK: a flight behind a staging landing was given a GPU wait in no-lane (guard, must be 0)"
            );
        }
        if queued_stages && landed_wait.is_some() && landed_wait == queued_wait {
            staging_behind::note_queued_wait(queued_only);
        }
        // `TARPON_PIPELAND=count`: why this launch waits for that landing,
        // noted on the flight it waits for (its landing counts the time).
        if crate::pipeland::config().count
            && let Some(v) = landed_wait
            && let Some((_, bind, present)) =
                crate::pipeland::binding(pipeland_parts.0, pipeland_parts.1, pipeland_parts.2)
        {
            let met = super::overlap::landed_value() >= v;
            crate::pipeland::note_wait(bind, present, met);
            let mut state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(f) = state.flights.iter_mut().find(|f| f.fence_value == v) {
                if f.pipeland_first == 0 {
                    f.pipeland_first = bind;
                }
                f.pipeland_waiters |= bind;
            }
        }
        // Whatever this preparation put off to a landing is there when the
        // launch's lists run: the GPU waits for that landing, or it is landed
        // now. A launch whose wait does not reach it (a path that cleared
        // its wait, a value below the flight's) would read the copies before
        // the landing refreshed them.
        // Decided now, before the preparation after this one may queue
        // texture staging on that flight (`overlap::lane_blocks_staging`).
        if let Some(v) = landed_wait
            && !cpu_wait
            && !own_lane_wait
        {
            super::overlap::note_lane_wait(v);
        }
        let queued_on = crate::pending_landing::take_newest_fence();
        if crate::pending_landing::must_land(queued_on, landed_wait, super::overlap::landed_value())
        {
            if LAUNCH_LANDED_FIRST.fetch_add(1, Ordering::Relaxed) == 0 {
                eprintln!("tarpon-gpu: a launch landed the flight it queued something on first: its GPU wait did not reach it (the first one told)");
            }
            crate::landfirst::set_reader("launch of the new flight", None, || {
                format!("something it queued on landing {queued_on:?} is not reached by its GPU wait {landed_wait:?}")
            });
            land_ahead(Early::Overlap);
        }
        if crate::refresh_verify::on() {
            crate::refresh_verify::at_launch(landed_wait, super::overlap::landed_value());
        }
        PREPARING_AHEAD.with(|c| c.set(None));
        AHEAD_OF.with(|w| w.borrow_mut().take());
        let still_behind = behind && self.has_in_flight();
        if behind && let Some(at) = PREP_AT.with(std::cell::Cell::take) {
            let whole = at.elapsed().as_micros() as u64;
            let landing = PREP_LANDING_US.with(|c| c.replace(0));
            if LANDED_FOR.with(std::cell::Cell::get).is_some() && !still_behind {
                BEHIND_PREPS[0].fetch_add(1, Ordering::Relaxed);
                BEHIND_PREPS[1].fetch_add(whole, Ordering::Relaxed);
                BEHIND_PREPS[2].fetch_add(landing, Ordering::Relaxed);
            } else {
                BEHIND_PREPS[3].fetch_add(1, Ordering::Relaxed);
                BEHIND_PREPS[4].fetch_add(whole, Ordering::Relaxed);
            }
        }
        if still_behind {
            AHEAD[1].fetch_add(1, Ordering::Relaxed);
        }
        let holding = hold && still_behind;
        if behind {
            let landed_for = LANDED_FOR.with(std::cell::Cell::take);
            let slot_blocked = match (still_behind, landed_for) {
                (true, _) => Blocked::Behind as usize,
                (false, Some(why)) => Blocked::Unknown as usize + UNKNOWNS + why as usize,
                (false, None) => Blocked::Ran as usize,
            };
            big_slot = Some(slot_blocked);
            note_blocked(slot_blocked);
        }
        if let Some(slot_blocked) = big_slot {
            note_big(slot_blocked, segments.len(), landed.elapsed(), prep_wait);
        }

        let mut native_boundaries = prep.native_boundaries;
        if splitting {
            native_boundaries.clear();
        }
        let fence_value = *submitted + 1;
        let mark = self.mark_for_slot(slot);
        // Split marks are shared: kept together behind a flight in the air,
        // and (step 1a.3, `TARPON_PIPELAND=visible`) behind the flight that
        // is landing, which may be reading them (`saw`) now: armed again
        // here, they would tell it a mark was lost. Never met while landings
        // hold `Host::submitted`.
        let behind_landing = !native_boundaries.is_empty() && {
            let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            state.landing_view.is_some()
        };
        if behind_landing {
            crate::pipeland::met_landing(crate::pipeland::Met::Ahead);
        }
        if mark.is_none() || still_behind || behind_landing {
            let why = if mark.is_none() {
                LeftOut::NoMark
            } else {
                LeftOut::Behind
            };
            super::calls::splits_left_out(why, native_boundaries.len());
            native_boundaries.clear();
        }
        let mut split_pool = (!native_boundaries.is_empty())
            .then(|| self.split_marks.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(pool) = split_pool.as_deref_mut() {
            if let Some(marks) = pool.as_mut()
                && let Err(error) = (marks.len()..native_boundaries.len()).try_for_each(|_| {
                    marks.push(Mark::new(self)?);
                    Ok::<_, windows::core::Error>(())
                })
            {
                tracing::warn!(
                    %error,
                    "could not make split submission marks, keeping the native batch together"
                );
                *pool = None;
            }
            if pool.is_none() {
                super::calls::splits_left_out(LeftOut::NoMarks, native_boundaries.len());
                native_boundaries.clear();
            }
        }
        let split_marks = split_pool
            .as_deref()
            .and_then(Option::as_deref)
            .unwrap_or(&[]);

        *submitted += 1;
        debug_assert_eq!(*submitted, fence_value);
        super::SUBMISSIONS_BEGUN.store(*submitted, Ordering::Release);
        #[cfg(feature = "diagnostics")]
        crate::resource::life::note(0, crate::resource::life::SUBMITTED, fence_value, 0);

        let mut group = prep.lists;
        let titles_end = group.len();
        if let Some(mark) = mark {
            mark.arm(fence_value);
            group.push(mark.list());
        }
        // Armed before the GPU may write: a title write from here on saves
        // its page. Held, once the flights ahead landed and disarmed what
        // they armed (the same copies, often), before the release.
        // `TARPON_FLIGHT_LEDGER`: a flight that waits on the GPU for the
        // landing of the newest flight in the air arms at that landing
        // (after its copy-back, before its signal: the order a landing first
        // gives), so the copies both reach are never armed by two flights.
        let late_arm = if !holding && ledger::active() && still_behind {
            landed_wait
        } else {
            None
        };
        let armed_late = late_arm.and_then(|v| {
            let sink = Arc::new(Mutex::new(Vec::new()));
            let mut state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            state.note_push_without_newest();
            let epoch = ledger::epoch_for(state.flights.len().saturating_sub(1), state.landing);
            let newest = state.flights.back_mut().filter(|f| f.fence_value == v)?;
            let effect = ledger::Effect::Arm(ledger::ArmWork {
                segments: segments.clone(),
                heaps: prep.heaps.clone(),
                sink: sink.clone(),
                flight: fence_value,
            });
            let probe = ledger::note_probe(&effect);
            newest.ledger.push(effect, epoch);
            ledger::note_queued_kind(probe);
            Some(sink)
        });
        // Step 1a.4: with no flight in the air to arm at the landing of, the
        // flight waited for is landing beside this preparation, or has
        // landed: armed now, after that landing (its copy-back first, as
        // the arming at it would have it).
        if late_arm.is_some() && armed_late.is_none() {
            drop(self.take_land(crate::pipeland::Wait::LateArm));
        }
        let armed = if holding || armed_late.is_some() {
            Vec::new()
        } else {
            arm_undeclared(&segments, &prep.heaps, fence_value)
        };
        let held = holding.then(|| Arc::new(super::held::HeldLaunch::default()));
        // Direct title memory's arena changes are in the host queue's
        // order: all its work stays on that queue (`crate::direct`) —
        // unless `TARPON_ASYNC_COMPUTE_DIRECT=1` (D7 step 1):
        // `crate::direct::launching` takes the queue, the batch waits on
        // the host fence's value (`apply`), and the ordering between the
        // two queues comes from the title's own fences (Signal/Wait).
        let is_async = async_here;
        if is_async {
            ASYNC_LAUNCHED.fetch_add(1, Ordering::Relaxed);
            ASYNC_THIS_FRAME.fetch_add(1, Ordering::Relaxed);
        }
        let queue = if is_async {
            self.async_queue().expect("checked")
        } else {
            self.queue()
        };
        let fence = if is_async {
            self.async_fence().expect("checked")
        } else {
            &self.fence
        };
        let queue_fence_value = if is_async {
            self.async_submitted.fetch_add(1, Ordering::AcqRel) + 1
        } else {
            fence_value
        };
        let launched = std::time::Instant::now();
        {
            let _t = super::launchwaits::time(super::launchwaits::Site::MakeResident);
            crate::backend::HostMemory::make_title_memory_resident(self);
        }
        let writes_shared_direct = segments.iter().any(|s| s.writes_shared_direct());
        debug_assert!(
            !holding || (async_launch_enabled() && native_boundaries.is_empty() && !splitting)
        );
        // `TARPON_SPLIT_ASYNC_LAUNCH=1`: a cut flight (not held) goes to
        // `tarpon-launch` with its plan.
        let split_async = splitting && !holding && split_async_launch_enabled();
        let waited = if async_launch_enabled()
            && native_boundaries.is_empty()
            && (!splitting || split_async)
        {
            ensure_launch_worker();
            let planning = std::time::Instant::now();
            let plan = split_async
                .then(|| {
                    split::plan(
                        self,
                        &segments,
                        &barrier_before,
                        &group,
                        &prep.firsts,
                        usize::from(prep.uploads.is_some()),
                        titles_end,
                        mark.is_some().then(|| group[titles_end].clone()),
                    )
                })
                .flatten();
            if plan.is_some() {
                split::async_launched(planning.elapsed().as_micros() as u64);
            }
            let native = plan.as_ref().map_or(group.len(), |p| p.lists);
            #[cfg(test)]
            super::tests::native_call(native);
            super::calls::call(Path::Flight, native);
            super::calls::submission(Path::Flight);
            let group = if plan.is_some() { Vec::new() } else { group };
            // `TARPON_LANDED_CPU_WAIT=1`: the job waits for its landing
            // before it is enqueued, as if it were prepared after it
            // ([`submit_launch`]); no GPU wait is encoded for it.
            let park_for = cpu_wait.then_some(landed_wait).flatten();
            submit_launch(
                LaunchJob {
                    fence_value,
                    queue_fence_value,
                    is_async,
                    writes_shared_direct,
                    lists: SendLists(group),
                    launch_seq: 0,
                    waits: in_air_waits.to_vec(),
                    held: held.clone(),
                    landed_wait: if park_for.is_some() { None } else { landed_wait },
                    own_lane_wait: own_lane_wait && park_for.is_none() && landed_wait.is_some(),
                    plan: plan.map(SendPlan),
                    park: None,
                },
                park_for,
            );
            true
        } else {
            {
                let _t = super::launchwaits::time(super::launchwaits::Site::WaitAllLaunched);
                wait_all_launched();
            }
            // Direct title memory: the arena's changes made before this
            // hand-off are mapped on the queue ahead of its lists.
            {
                let _t = super::launchwaits::time(super::launchwaits::Site::DirectLaunching);
                crate::direct::launching(&queue, fence_value);
                crate::direct::launched(fence_value, writes_shared_direct);
            }
            let plan = splitting
                .then(|| {
                    split::plan(
                        self,
                        &segments,
                        &barrier_before,
                        &group,
                        &prep.firsts,
                        usize::from(prep.uploads.is_some()),
                        titles_end,
                        mark.is_some().then(|| group[titles_end].clone()),
                    )
                })
                .flatten();
            // SAFETY: closed lists; fence and events are ours.
            unsafe {
                // `TARPON_EARLY_PUMP=1`: the flights in the air this
                // flight was taken for, waited for at its head, on the GPU
                // (as in the launch worker above).
                for wait in in_air_waits {
                    let wait_fence = if wait.is_async {
                        self.async_fence().unwrap_or(&self.fence)
                    } else {
                        &self.fence
                    };
                    if let Err(e) = queue.Wait(wait_fence, wait.queue_fence_value) {
                        tracing::warn!(error = %e, "early-pump fence wait failed");
                    }
                }
                // `TARPON_FLIGHTS_OVERLAP=1`: the host queue waits first; a cut flight
                // (`TARPON_SPLIT_LANDED_WAIT=1`) hands the second queue its
                // work after that wait.
                if let Some(v) = landed_wait {
                    let _t = super::launchwaits::time(super::launchwaits::Site::QueueWait);
                    if cpu_wait || own_lane_wait {
                        // Not reached (the decision asks for the async
                        // launch); the last resort, on this thread.
                        super::overlap::cpu_wait_landed(v);
                    } else {
                        super::overlap::gpu_wait(self, &queue, v);
                    }
                }
                let executing = super::launchwaits::time(super::launchwaits::Site::ExecuteLists);
                let probe = crate::protect_probe::execute();
                if let Some(plan) = &plan {
                    #[cfg(test)]
                    super::tests::native_call(plan.lists);
                    super::calls::call(Path::Flight, plan.lists);
                    super::calls::submission(Path::Flight);
                    split::launch(self, &queue, plan);
                    group.clear();
                }
                let mut first = 0;
                for (&end, m) in native_boundaries.iter().zip(split_marks) {
                    m.arm(fence_value);
                    let mut marked = group[first..end].to_vec();
                    marked.push(m.list());
                    #[cfg(test)]
                    super::tests::native_call(marked.len());
                    super::calls::call(Path::Flight, marked.len());
                    queue.ExecuteCommandLists(&marked);
                    first = end;
                }
                if plan.is_none() {
                    #[cfg(test)]
                    super::tests::native_call(group.len() - first);
                    super::calls::call(Path::Flight, group.len() - first);
                    super::calls::submission(Path::Flight);
                    queue.ExecuteCommandLists(&group[first..]);
                }
                drop(executing);
                drop(probe);
                let _signalling = super::launchwaits::time(super::launchwaits::Site::SignalAfter);
                match queue.Signal(fence, queue_fence_value).and_then(|()| {
                    fence.SetEventOnCompletion(queue_fence_value, self.event)?;
                    fence.SetEventOnCompletion(queue_fence_value, self.flight_event)
                }) {
                    Ok(()) => true,
                    Err(e) => {
                        tracing::warn!(error = %e, "host flight submission not signalled");
                        false
                    }
                }
            }
        };
        drop(split_pool);
        let sent = std::time::Instant::now();
        add_step(Step::Landing, (landed - asked) + prep_wait);
        add_step(
            Step::Preparing,
            (launched - landed).saturating_sub(prep_wait),
        );
        {
            let outcome = match (behind, still_behind) {
                (false, _) => 0,
                (true, false) => 1,
                (true, true) => 2,
            };
            COST_N[outcome].fetch_add(1, Ordering::Relaxed);
            COST_US[outcome].fetch_add(
                (launched - landed).saturating_sub(prep_wait).as_micros() as u64,
                Ordering::Relaxed,
            );
        }
        add_step(Step::Launching, sent - launched);
        if crate::timeline::enabled() {
            crate::timeline::flight(
                fence_value,
                segments.len(),
                is_async,
                asked,
                landed,
                launched,
                sent,
                phases_at_landed.map(|before| {
                    let after = crate::hitch::prep_phases_now();
                    std::array::from_fn(|i| after[i].saturating_sub(before[i]))
                }),
            );
        }
        FLIGHTS.fetch_add(1, Ordering::Relaxed);
        crate::watch::causes::flight();

        let quiet = prep.uploads.is_none() && segments.iter().all(|s| s.quiet_at_landing());
        // `TARPON_SPEC_PREP=1`: writes at addresses known only at its
        // landing are taken too (`Writes::unknown`); the preparation behind
        // it settles.
        let writes_started = std::time::Instant::now();
        let (writes, unknown, would_overlap) = if !quiet && prep_ranges_enabled() {
            let mut w = Writes::default();
            let spec = spec_prep_enabled();
            match segments
                .iter()
                .try_for_each(|s| s.ahead_writes(&mut w, spec))
            {
                Ok(()) => {
                    let first = w.first_unknown();
                    (Some(w), first, false)
                }
                Err(why) => {
                    // `TARPON_FLIGHTS_OVERLAP=check`: would they be known
                    // with bottom-of-pipe writes into memory read in place
                    // known (asked dry: nothing held)?
                    let would = why == Unknown::BottomOfPipe && super::overlap::check() && {
                        let mut dry = Writes::default();
                        segments
                            .iter()
                            .all(|s| s.ahead_writes_as(&mut dry, spec, true, true).is_ok())
                    };
                    (None, Some(why), would)
                }
            }
        } else {
            (None, None, false)
        };
        COST_US[4].fetch_add(
            writes_started.elapsed().as_micros() as u64,
            Ordering::Relaxed,
        );
        let split_count = native_boundaries.len();
        let reads_heaps = marks && !prep.heaps.is_empty();
        // `TARPON_EARLY_PUMP=1`: what these lists write bottom-of-pipe at
        // a known value, so held segments' waits can be taken for this
        // flight while it is in the air. Timestamps write no value.
        let bop_writes = if early_pump_enabled() {
            let mut writes = Vec::new();
            for s in segments.iter() {
                let d = s.deferred();
                for &(at, what, bytes) in d.writes.iter() {
                    if let crate::queue::Written::Value(v) = what {
                        writes.push(BopWrite {
                            address: at,
                            bytes,
                            value: v,
                        });
                    }
                }
            }
            writes
        } else {
            Vec::new()
        };
        let flight = InFlight {
            fence_value,
            queue_fence_value,
            is_async,
            segments,
            bop_writes,
            armed,
            armed_late,
            uploads: prep.uploads,
            batch: prep.batch,
            heaps: prep.heaps,
            split_count,
            started: prep.started,
            prepared: prep.prepared,
            launched,
            waited,
            quiet,
            signals: Vec::new(),
            writes,
            unknown,
            slot,
            held,
            peeks_marks: false,
            in_place_marks: !marks || matches!(in_place_marks, Some(Ok(()))),
            host_reach: new_reach,
            reads_heaps,
            would_overlap,
            ledger: ledger::Ledger::default(),
            pipeland_waiters: 0,
            pipeland_first: 0,
            _span: prep.span,
        };
        if holding {
            HELD_IN_AIR.fetch_add(1, Ordering::AcqRel);
            super::held::add(super::held::Count::Held, 1);
        }
        {
            let mut state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            debug_assert!(
                state.flights.len() < limit && (state.flights.is_empty() || still_behind)
            );
            if let Some(free) = state.free_since.take() {
                crate::gap_trace::gap(free, asked, launched);
                let (unasked, preparing) = idle_split(free, asked, launched);
                add_step(Step::IdleUnasked, unasked);
                add_step(Step::IdlePreparing, preparing);
            }
            state.flights.push_back(flight);
            if !state.worker_started {
                state.worker_started = true;
                spawn_flight_worker();
            }
        }
        self.flight_wake.notify_one();
    }

    /// `TARPON_MARKS_LAND_WAIT`: the landing the new flight waits for on
    /// the GPU instead of landing the flights ahead, where [`land_wait`]
    /// allows it: `cause`/`why` the reason it was kept behind none,
    /// `new_reach` its reach, `air` theirs. Counts what it did.
    fn land_wait_for(
        &self,
        cause: NotBehind,
        why: Early,
        new_reach: Option<&[usize]>,
        air: &[Option<Vec<usize>>],
    ) -> Option<u64> {
        let mode = land_wait();
        if mode == LandWait::Off {
            return None;
        }
        let count = |i: usize| LAND_WAITS[i].fetch_add(1, Ordering::Relaxed);
        // The reasons the wait covers: a marking flight kept behind by the
        // host copies it reaches or the flights ahead's, and one that
        // indexes a heap owing first reads (its first reads and the views
        // the landings ahead make are in the order of the landings, as it
        // runs after them all).
        let covered = match why {
            Early::Marks => {
                matches!(
                    cause,
                    NotBehind::HostCopy | NotBehind::Ahead | NotBehind::Forgets
                ) || (cause == NotBehind::TitleMemory && (land_tables() || ledger::active()))
            }
            Early::Owing => true,
            _ => false,
        };
        if !covered {
            count(2);
            return None;
        }
        // `TARPON_FLIGHT_LEDGER`: the arming of this flight is left for the
        // landing it waits for (`ledger::Effect::Arm`), so what the flights
        // reach is no reason to land them: no copy is armed by two.
        if !ledger::active() {
            let Some(new_reach) = new_reach else {
                // Its own reach is not known (programs using title memory
                // through page tables, `TARPON_MARKS_LAND_TABLES` off).
                count(3);
                count(6);
                return None;
            };
            // A flight that reaches no host copy shares none with the flights
            // ahead, whatever they reach: it keeps no per-copy state of its own
            // (arming, bytes kept) for a landing ahead to disturb.
            if !new_reach.is_empty() {
                if air.iter().any(Option::is_none) {
                    count(3);
                    count(7);
                    return None;
                }
                if air
                    .iter()
                    .flatten()
                    .any(|theirs| theirs.iter().any(|c| new_reach.contains(c)))
                {
                    count(4);
                    return None;
                }
            } else if air.iter().any(Option::is_none) {
                count(9);
            }
        }
        if !super::overlap::gpu_wait_available(self) {
            count(5);
            return None;
        }
        let newest = {
            let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            state.flights.back().map(|f| f.fence_value)
        };
        if matches!(why, Early::Owing) {
            count(8);
        }
        count(if mode == LandWait::On { 0 } else { 1 });
        if mode == LandWait::On { newest } else { None }
    }

    /// `TARPON_MARKS_BEHIND`: whether a flight launched now (`marks`: its
    /// shaders mark their writes; `in_place`: [`marks_in_place`] of it; its
    /// heaps `heaps`) stays behind the flights in the air; why it lands them
    /// first if not. A marking flight that stays makes each of them peek at
    /// its landing ([`InFlight::peeks_marks`]).
    fn stays_behind(
        &self,
        marks: bool,
        in_place: Result<(), NotBehind>,
        heaps: &[Arc<crate::bindless::Viewed>],
    ) -> Result<(), (Early, NotBehind)> {
        let indexes_owing = heaps.iter().any(|v| v.owes_any());
        let mut state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
        // `TARPON_PIPELAND=visible`: the flight that is landing counts as
        // ahead. It may be taking the marks (reading and zeroing the words)
        // right now, and is not told to peek once its landing has begun, so
        // a marking flight never stays behind it (step 1a.2's peeking rule;
        // never met while landings hold `Host::submitted`).
        let landing = state.landing_view.as_ref().map(|l| {
            crate::pipeland::met_landing(crate::pipeland::Met::Ahead);
            l.reads_heaps
        });
        let ahead_reads = READS_LEFT.load(Ordering::Acquire)
            || landing == Some(true)
            || state.flights.iter().any(|f| f.reads_heaps);
        let why = if owing_blocks(indexes_owing, ahead_reads, owing_exact()) {
            Some(NotBehind::Owing)
        } else if !marks {
            None
        } else if let Err(why) = in_place {
            Some(why)
        } else if landing.is_some() || !state.flights.iter().all(|f| f.in_place_marks) {
            Some(NotBehind::Ahead)
        } else if crate::shadow::forgets_pending() {
            Some(NotBehind::Forgets)
        } else {
            None
        };
        match why {
            None => {
                if marks {
                    // Set before the GPU is given this flight: from here on
                    // no landing of theirs zeroes a word it may mark.
                    state.flights.iter_mut().for_each(|f| f.peeks_marks = true);
                    MARKS_BEHIND[0].fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            }
            Some(why) => {
                if marks {
                    MARKS_BEHIND[1 + why as usize].fetch_add(1, Ordering::Relaxed);
                }
                Err((
                    if why == NotBehind::Owing {
                        Early::Owing
                    } else {
                        Early::Marks
                    },
                    why,
                ))
            }
        }
    }

    /// Runs `segments` synchronously and recycles them afterward. Used by the
    /// submit worker when `TARPON_ASYNC_SUBMIT=1` with `TARPON_FLIGHT1=0`
    /// and as the fallback for traced frames.
    pub(crate) fn execute_sync_segments(
        &self,
        segments: Vec<Arc<HostList>>,
        barrier_before: Vec<bool>,
    ) {
        wait_all_launched();
        let lists: Vec<&HostList> = segments.iter().map(|s| &**s).collect();
        self.execute_sync(&lists, &barrier_before);
        drop(lists);
        crate::list::recycle_batch(segments);
    }

    /// Attaches a title fence signal behind the newest flight in the air (or
    /// the one landing). Returns `true` if attached (the caller must NOT call
    /// `fence::set` immediately), or `false` if no flight is active.
    ///
    /// If `already_kept` is `false`, this calls `fence::keep(fence)` before
    /// storing it.
    pub(crate) fn attach_signal(&self, fence: This, value: u64, already_kept: bool) -> bool {
        let mut state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
        if state.flights.is_empty() && !state.landing {
            return false;
        }
        if !already_kept {
            crate::fence::keep(fence);
        }
        match state.flights.back_mut() {
            Some(newest) => newest.signals.push((fence as usize, value)),
            None => state.landing_signals.push((fence as usize, value)),
        }
        true
    }

    /// The highest value a title fence signal queued behind the flights in
    /// the air, or behind the one landing, sets `fence` to when they land
    /// ([`Self::attach_signal`]); `None` if none is queued for it. Without
    /// `TARPON_ASYNC_COMPUTE=1` every flight is on the one host queue, so
    /// what it is given from now on runs after those flights.
    pub(crate) fn queued_signal(&self, fence: usize) -> Option<u64> {
        let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
        let landing: &[(usize, u64)] = if state.landing {
            &state.landing_signals
        } else {
            &[]
        };
        state
            .flights
            .iter()
            .flat_map(|f| &f.signals)
            .chain(landing)
            .filter(|&&(f, _)| f == fence)
            .map(|&(_, v)| v)
            .max()
    }

    /// Notes that a synchronous submission left the host GPU free at `at`,
    /// for the next flight's idle time.
    pub(super) fn note_gpu_free(&self, at: std::time::Instant) {
        self.flight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .free_since = Some(at);
    }

    /// `TARPON_LAUNCH_HELD=1`: whether a flight prepared behind the flights
    /// in the air may be launched held behind them: launched on
    /// `tarpon-launch`, none held already (one at a time), our D3D12 holding
    /// nothing, and direct title memory off (`TARPON_DIRECT_MEMORY`: its
    /// arena's changes are mapped on the queue at each launch, where a hold
    /// would keep them back).
    fn may_hold(&self) -> bool {
        super::held::launch_held_enabled()
            // A held flight is released by the landing of the flight ahead
            // of it: one landing beside its preparation may have ended before
            // it is in the air (step 1a.4).
            && !crate::pipeland::config().landlock
            && async_launch_enabled()
            && !HOLDS_REFUSED.load(Ordering::Acquire)
            && HELD_IN_AIR.load(Ordering::Acquire) == 0
            && super::parkheld::in_air() == 0
            && !crate::direct::enabled()
            && super::held::available()
            && self.has_in_flight()
    }

    /// `TARPON_LAUNCH_HELD=1`, under `Host::submitted` right after a
    /// landing, by whichever thread landed it: if the flight now oldest in
    /// the air was launched held, the flights ahead of it have landed (their
    /// marks taken, their copies disarmed). It is armed
    /// ([`arm_undeclared`]) and released: our D3D12 commits it and what was
    /// submitted after it. `ahead_done`: when the GPU was done with the
    /// flight that landed.
    fn release_held_front(&self, ahead_done: std::time::Instant) {
        self.release_held(ahead_done, true);
    }

    /// [`Self::release_held_front`]; with `front_only` false, the held flight
    /// wherever it is in the air (a lost mark's probe waits for the newest
    /// flight: a held one behind flights not yet landed is released first,
    /// ahead of their landing, as nothing else would release it).
    fn release_held(&self, ahead_done: std::time::Instant, front_only: bool) {
        if HELD_IN_AIR.load(Ordering::Acquire) == 0 {
            return;
        }
        let taken = {
            let mut state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            let n = if front_only { 1 } else { state.flights.len() };
            state.flights.iter_mut().take(n).find_map(|f| {
                let held = f.held.take()?;
                Some((held, f.segments.clone(), f.heaps.clone(), f.fence_value))
            })
        };
        let Some((held, segments, heaps, value)) = taken else {
            return;
        };
        HELD_IN_AIR.fetch_sub(1, Ordering::AcqRel);
        let armed = arm_undeclared(&segments, &heaps, value);
        {
            // Nothing lands it meanwhile: landings hold `Host::land` (and
            // with `TARPON_PIPELAND=landlock` no flight is launched held).
            let mut state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            match state.flights.iter_mut().find(|f| f.fence_value == value) {
                Some(f) => f.armed = armed,
                None => {
                    debug_assert!(false, "a held flight landed before its release");
                    for copy in &armed {
                        copy.disarm_undeclared(value);
                    }
                }
            }
        }
        #[cfg(test)]
        {
            let delay = TEST_RELEASE_DELAY_US.load(Ordering::Acquire);
            if delay > 0 {
                std::thread::sleep(std::time::Duration::from_micros(delay));
            }
        }
        // Refused: `tarpon-launch` gives it to the queue now.
        if held.release() == super::held::Hold::Holding && !super::held::release(&self.queue()) {
            super::held::add(super::held::Count::TimedOut, 1);
        }
        let by = if FINISHER.with(std::cell::Cell::get) {
            super::held::Count::ByFinisher
        } else {
            super::held::Count::ByWorker
        };
        super::held::add(by, 1);
        super::held::add(
            super::held::Count::GapUs,
            ahead_done.elapsed().as_micros() as u64,
        );
    }

    /// The fence value of the oldest flight in the air if the GPU has run
    /// it (its queue fence reached); `None` with none, or while it is not
    /// launched yet (`TARPON_ASYNC_LAUNCH`) or held (`TARPON_LAUNCH_HELD`).
    fn front_flight_ran(&self) -> Option<u64> {
        let front = {
            let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            if state.landing {
                return None;
            }
            state.flights.front().map(|f| {
                (
                    f.fence_value,
                    f.is_async,
                    f.queue_fence_value,
                    f.waited,
                    f.held.is_some(),
                )
            })
        };
        let (fence_value, is_async, value, waited, held) = front?;
        if held || !launched(fence_value) {
            return None;
        }
        if !waited {
            return Some(fence_value);
        }
        let fence = if is_async {
            self.async_fence().unwrap_or(&self.fence)
        } else {
            &self.fence
        };
        // SAFETY: plain fence completion query.
        (unsafe { fence.GetCompletedValue() } >= value).then_some(fence_value)
    }

    /// Whether a flight is currently in the air or landing.
    pub(crate) fn has_in_flight(&self) -> bool {
        let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
        !state.flights.is_empty() || state.landing
    }

    /// How many flights are in the air now, a landing under way counted (counters).
    pub(crate) fn flights_in_air(&self) -> u32 {
        let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
        state.flights.len() as u32 + u32::from(state.landing)
    }

    /// Whether a flight in the air may write title memory `[from, to)` on
    /// the CPU when it lands: a bottom-of-pipe write there, or a read-back
    /// into title memory (whose rows are not tracked by address); or one is
    /// landing now. A page mapping there with such a flight in the air
    /// waits for its landing (`crate::queue::direct_only`).
    pub(crate) fn flights_land_into(&self, from: usize, to: usize) -> bool {
        let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
        state.landing
            || state
                .flights
                .iter()
                .flat_map(|f| &f.segments)
                .any(|s| s.lands_into(from, to))
    }

    /// For the page-mapping report: how the flights in the air relate to
    /// pages shown at two addresses: 0 none in the air (and none landing),
    /// 1 some, none of whose shaders may write such pages
    /// ([`HostList::writes_shared_direct`]), 2 some may.
    pub(crate) fn flights_shared_footprint(&self) -> u8 {
        let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
        if state.flights.is_empty() && !state.landing {
            return 0;
        }
        if state.landing
            || state
                .flights
                .iter()
                .flat_map(|f| &f.segments)
                .any(|s| s.writes_shared_direct())
        {
            2
        } else {
            1
        }
    }

    /// Waits for and lands the flights in the air whose fence values are
    /// `through` or less, oldest first, and for a landing under way
    /// (`TARPON_MAP_BEHIND=1`: a page mapping lands the flights holding its
    /// queue's work, not those launched after them). A flight leaves the
    /// list as its landing begins and lands under `Host::submitted`, so
    /// taking that lock waits for its copy-backs too. Locks as
    /// [`Self::finish_flight_now`]: `Host::flight` alone, then
    /// `Host::submitted` and under it `Host::flight`. Returns `true` if it
    /// landed one.
    pub(crate) fn land_through(&self, through: u64) -> bool {
        let next = || {
            let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            let front = state
                .flights
                .front()
                .map(|f| f.fence_value)
                .filter(|&v| v <= through);
            (front, state.landing)
        };
        if next() == (None, false) {
            return false;
        }
        let mut submitted = crate::hang::lock(&self.submitted, &HANG_SUBMITTED);
        let _holding = Holding::enter();
        // A landing under way beside (step 1a.4) does not hold
        // `Host::submitted`: wait for it here.
        drop(self.take_land(crate::pipeland::Wait::Through));
        let mut landed = false;
        while let (Some(v), _) = next() {
            landed |= self.finish_flight_locked(&mut submitted, Some(v), None);
        }
        landed
    }

    /// Waits for and lands every flight in the air now. Returns `true` if a
    /// flight was landed by this call.
    #[track_caller]
    pub(crate) fn finish_flight_now(&self) -> bool {
        if !self.has_in_flight() {
            return false;
        }
        let mut submitted = crate::hang::lock(&self.submitted, &HANG_SUBMITTED);
        let _holding = Holding::enter();
        self.finish_flight_locked(&mut submitted, None, None)
    }

    /// `TARPON_DRAIN_PREP_BEHIND`: waits for the GPU to finish the oldest flight in the air (without landing
    /// it), or for `wake` (a submission that arrived, [`crate::drain_prep::arrived`]), whichever comes first.
    /// Holds no lock while it waits: not `Host::submitted`, not `Host::land`. Only the oldest flight is waited
    /// for: a flight behind it may be held until the one before it lands, and the caller lands one flight, then
    /// looks again.
    pub(crate) fn wait_front_gpu_or(&self, wake: windows::Win32::Foundation::HANDLE) -> crate::drain_prep::FrontWait {
        use crate::drain_prep::FrontWait;
        use windows::Win32::Foundation::WAIT_OBJECT_0;
        use windows::Win32::System::Threading::{WaitForMultipleObjects, WaitForSingleObject};
        let front = {
            let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            state
                .flights
                .front()
                .map(|f| (f.fence_value, f.waited, f.is_async, f.queue_fence_value))
        };
        let Some((fence_value, waited, is_async, queue_fence_value)) = front else {
            // No flight is waiting in the list: with `TARPON_PIPELAND=landlock` the landing thread takes each
            // flight out of it as soon as it is launched and waits for the GPU there. The drain waits for that
            // landing to end (polling, a millisecond at most), or for an arrival.
            if !self.flight.lock().unwrap_or_else(|e| e.into_inner()).landing {
                return FrontWait::None;
            }
            loop {
                // SAFETY: a live event.
                if unsafe { WaitForSingleObject(wake, 1) } == WAIT_OBJECT_0 {
                    return FrontWait::Woken;
                }
                let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
                if !state.landing || !state.flights.is_empty() {
                    return FrontWait::Landed;
                }
            }
        };
        wait_until_launched(fence_value);
        if !waited {
            return FrontWait::Done(fence_value);
        }
        let fence = if is_async {
            self.async_fence().unwrap_or(&self.fence)
        } else {
            &self.fence
        };
        let Some(event) = crate::drain_prep::fence_event() else {
            return FrontWait::Done(fence_value);
        };
        loop {
            // SAFETY: plain fence completion query.
            if unsafe { fence.GetCompletedValue() } >= queue_fence_value {
                return FrontWait::Done(fence_value);
            }
            // SAFETY: our fence; an event of our own, auto-reset, used by this wait alone (the drain holds the
            // pump lock, and only the thread that holds it waits here).
            if unsafe { fence.SetEventOnCompletion(queue_fence_value, event) }.is_err() {
                // The landing's own wait takes over.
                return FrontWait::Done(fence_value);
            }
            // SAFETY: two live events.
            let woke = unsafe { WaitForMultipleObjects(&[event, wake], false, 250) };
            if woke.0 == WAIT_OBJECT_0.0 + 1 {
                return FrontWait::Woken;
            }
        }
    }

    /// Lands flights under `Host::submitted`, oldest first. When
    /// `only_if_fence` is `Some(v)`, lands only the oldest, and only if its
    /// fence value is `v` (used by `tarpon-flight` so it never blocks on a
    /// newer flight while holding `Host::submitted`); else every one.
    /// `waited_at`, when provided by `tarpon-flight`, records the exact
    /// instant the GPU fence completed so lock-wait latency is never billed
    /// as GPU execution time.
    #[track_caller]
    pub(super) fn finish_flight_locked(
        &self,
        submitted: &mut u64,
        only_if_fence: Option<u64>,
        waited_at: Option<std::time::Instant>,
    ) -> bool {
        let _by =
            super::launchwaits::time_caller(std::panic::Location::caller(), self.has_in_flight());
        self.finish_flight_locked_for(submitted, only_if_fence, waited_at, None)
    }

    fn finish_flight_locked_for(
        &self,
        submitted: &mut u64,
        only_if_fence: Option<u64>,
        waited_at: Option<std::time::Instant>,
        reason: Option<Early>,
    ) -> bool {
        self.probe_lost_deferred(submitted);
        // One landing at a time: a landing under way on `tarpon-flight`
        // beside this holder of `Host::submitted` (step 1a.4) ends first.
        let _land = self.take_land(crate::pipeland::Wait::Land);
        self.land_loop(Some(submitted), only_if_fence, waited_at, reason)
    }

    /// Takes `Host::land` (lock order: `Host::submitted` first, if at all);
    /// a wait for a landing under way is counted at `at`. Nothing where
    /// this thread holds it already.
    fn take_land(&self, at: crate::pipeland::Wait) -> LandHeld<'_> {
        if HOLDS_LAND.with(std::cell::Cell::get) {
            return LandHeld { _guard: None };
        }
        let busy = matches!(
            self.land.try_lock(),
            Err(std::sync::TryLockError::WouldBlock)
        );
        let asked = busy.then(std::time::Instant::now);
        let held = self.hold_land();
        if let Some(t) = asked {
            crate::pipeland::note_lock_wait(at, t.elapsed().as_micros() as u64);
        }
        held
    }

    /// Takes `Host::land`, uncounted; nothing where this thread holds it.
    pub(super) fn hold_land(&self) -> LandHeld<'_> {
        if HOLDS_LAND.with(std::cell::Cell::get) {
            return LandHeld { _guard: None };
        }
        let guard = crate::hang::lock(&self.land, &HANG_LAND_LOCK);
        HOLDS_LAND.with(|h| h.set(true));
        LandHeld {
            _guard: Some(guard),
        }
    }

    /// `TARPON_PIPELAND=landlock` (step 1a.4), on `tarpon-flight`: lands
    /// the oldest flight if its fence value is `v` under `Host::land` alone,
    /// beside whatever holds `Host::submitted` (a preparation). A lost
    /// mark's probe is left to the next holder of `Host::submitted`.
    fn finish_flight_landing(&self, v: u64, waited_at: std::time::Instant) -> bool {
        let _alone = super::LandsAlone::enter();
        let _land = self.hold_land();
        let preparing = super::submissions_held();
        let landed = self.land_loop(None, Some(v), Some(waited_at), None);
        if landed {
            crate::pipeland::note_beside(crate::pipeland::Beside::Landing);
            if preparing {
                crate::pipeland::note_beside(crate::pipeland::Beside::WhilePreparing);
            }
        }
        landed
    }

    /// The loop of [`Self::finish_flight_locked_for`], under `Host::land`:
    /// `submitted` as in [`Self::land`].
    fn land_loop(
        &self,
        mut submitted: Option<&mut u64>,
        only_if_fence: Option<u64>,
        waited_at: Option<std::time::Instant>,
        reason: Option<Early>,
    ) -> bool {
        let mut landed_any = false;
        loop {
            let flight = {
                let mut state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
                match state.flights.front() {
                    Some(f) if only_if_fence.is_none_or(|v| f.fence_value == v) => {
                        let flight = state.flights.pop_front();
                        if let Some(f) = &flight {
                            state.landing = true;
                            state.landing_signals = f.signals.clone();
                            if crate::pipeland::config().visible {
                                state.landing_view = Some(LandingView {
                                    fence_value: f.fence_value,
                                    slot: f.slot,
                                    quiet: f.quiet,
                                    writes: f.writes.clone(),
                                    unknown: f.unknown,
                                    would_overlap: f.would_overlap,
                                    reads_heaps: f.reads_heaps,
                                    ledger_queued: !f.ledger.is_empty(),
                                    ledger_stages: f.ledger.has_stages(),
                                    ledger_others: f.ledger.has_others(),
                                    ledger_sources: f.ledger.sources(),
                                    budget_words: f
                                        .segments
                                        .iter()
                                        .filter_map(|s| s.budget_word())
                                        .collect(),
                                });
                            }
                        }
                        flight
                    }
                    _ => None,
                }
            };
            let Some(flight) = flight else {
                return landed_any;
            };
            let gpu_done = self.land(
                submitted.as_deref_mut(),
                flight,
                waited_at.filter(|_| !landed_any),
                reason,
            );
            // A flight launched held behind it is released now, before
            // anything waits for it (the loop's next landing among them;
            // nothing lands it meanwhile: this thread holds `Host::land`).
            self.release_held_front(gpu_done);
            landed_any = true;
            if only_if_fence.is_some() {
                return true;
            }
        }
    }

    /// Step 1a.3: the probes of lost marks that landings holding no
    /// `Host::submitted` left ([`LOST_DEFERRED`]), run by its holder before
    /// it lands or launches anything.
    pub(super) fn probe_lost_deferred(&self, submitted: &mut u64) {
        let slots = std::mem::take(&mut *LOST_DEFERRED.lock().unwrap_or_else(|e| e.into_inner()));
        for slot in slots {
            if let Some(mark) = self.mark_for_slot(slot) {
                self.lost(submitted, mark);
            }
        }
    }

    /// Lands `flight`, taken from the front of `Host::flight`'s flights;
    /// when the GPU was done with it. `submitted`: the counter behind
    /// `Host::submitted` if this thread holds it; else (a landing beside the
    /// preparation, step 1a.4) the probe of a lost mark is left to its next
    /// holder ([`Self::probe_lost_deferred`]).
    fn land(
        &self,
        submitted: Option<&mut u64>,
        mut flight: InFlight,
        waited_at: Option<std::time::Instant>,
        _reason: Option<Early>,
    ) -> std::time::Instant {
        debug_assert!(
            flight.held.is_none(),
            "a held flight lands before its release"
        );
        let _landing = crate::hang::within(&HANG_LAND);
        // Under `Host::land` alone (`tarpon-flight`, step 1a.4): its GPU
        // waits are on `tarpon-flight`'s own event, not `Host::event`,
        // which a preparation beside may be waiting on.
        let alone = submitted.is_none();
        let wait_queue = |is_async: bool, value: u64| {
            if alone {
                self.wait_for_queue_on_event(is_async, self.flight_event, value, 250);
            } else {
                self.wait_for_queue(is_async, value);
            }
        };
        let mut clock = LandClock::start();
        wait_until_launched(flight.fence_value);
        let gpu_done = if flight.waited {
            let fence = if flight.is_async {
                self.async_fence().unwrap_or(&self.fence)
            } else {
                &self.fence
            };
            // SAFETY: plain fence completion query.
            if unsafe { fence.GetCompletedValue() } < flight.queue_fence_value {
                #[cfg(feature = "diagnostics")]
                let started = _reason.map(|_| std::time::Instant::now());
                wait_queue(flight.is_async, flight.queue_fence_value);
                let done = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                if let Some((reason, started)) = _reason.zip(started) {
                    AHEAD_WAIT_US[reason as usize].fetch_add(
                        done.duration_since(started).as_micros() as u64,
                        Ordering::Relaxed,
                    );
                }
                done
            } else {
                waited_at.unwrap_or_else(std::time::Instant::now)
            }
        } else {
            std::time::Instant::now()
        };
        clock.lap(LandPhase::WaitGpu);
        let gpu_duration = gpu_done.saturating_duration_since(flight.launched);
        #[cfg(test)]
        super::tests::native_call_group(flight.waited);
        {
            let mut state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
            // With a newer flight in the air the GPU is not free.
            if state.flights.is_empty() {
                state.free_since = Some(gpu_done);
            }
        }

        let mark = self.mark_for_slot(flight.slot);
        let split_failed = if flight.split_count > 0 {
            let pool = self.split_marks.lock().unwrap_or_else(|e| e.into_inner());
            pool.as_deref().is_some_and(|marks| {
                marks
                    .iter()
                    .take(flight.split_count)
                    .any(|m| !m.saw(flight.fence_value))
            })
        } else {
            false
        };
        if flight.waited
            && let Some(mark) = mark
            && (!mark.saw(flight.fence_value) || split_failed)
            // SAFETY: a plain query.
            && unsafe { self.device.GetDeviceRemovedReason() }.is_ok()
        {
            // A newer flight in the air ran on the same queue: done with it
            // first, as the probe that follows submits behind it (a held
            // one released first: nothing else would).
            self.release_held(gpu_done, false);
            let newest = {
                let state = self.flight.lock().unwrap_or_else(|e| e.into_inner());
                state
                    .flights
                    .back()
                    .map(|f| (f.is_async, f.queue_fence_value))
            };
            if let Some((is_async, v)) = newest {
                // A newer flight may wait on the GPU for this landing
                // (`TARPON_FLIGHTS_OVERLAP=1`): let it run first.
                // Its queued reads are made first: its writes are not in
                // title memory yet (a mark lost: the GPU never ran the
                // marks), which the reads cannot wait for here.
                ledger::activate(self, &flight.ledger);
                flight.ledger.drop_stages();
                // The landing is signalled BEFORE the wait for the launches:
                // a launch in progress may wait for this very landing (a
                // flight's GPU wait, a tile mapping behind it that waits on
                // the CPU for the work before it, the mapping gate), so
                // waiting for it first closed a cycle (the stalls of
                // `q8-lanewait2/8-load`: the landing waited for the launch,
                // the launch's mapping for the landing).
                super::overlap::landed(flight.fence_value, gpu_done);
                wait_all_launched();
                wait_queue(is_async, v);
            }
            match submitted {
                Some(submitted) => self.lost(submitted, mark),
                None => {
                    crate::pipeland::note_beside(crate::pipeland::Beside::LostDeferred);
                    LOST_DEFERRED
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(flight.slot);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::resource::life::note(0, crate::resource::life::RAN, flight.fence_value, 0);
        // This flight's fence, not the newest submission's: another may still
        // be in the air (`TARPON_PREP_AHEAD=1`).
        let done = flight.fence_value;
        super::SUBMISSIONS_DONE.store(done, Ordering::Release);
        super::note_landed(done);
        // The GPU fence has completed: return worker-owned staging chunks now
        // at the same point as the synchronous path.
        if let Some(u) = &flight.uploads {
            u.release_worker();
        }
        // Tests: a landing beside the preparation that takes its time, so
        // preparations run while it is under way (step 1a.4).
        #[cfg(test)]
        if alone {
            let delay = TEST_LANDING_DELAY_US.load(Ordering::Acquire);
            if delay > 0 {
                TEST_LANDINGS_DELAYED.fetch_add(1, Ordering::AcqRel);
                std::thread::sleep(std::time::Duration::from_micros(delay));
            }
        }

        clock.lap(LandPhase::Setup);
        // The GPU is done: from here until the signal the next flight's GPU may
        // be waiting on this landing, so its guard syscalls go first
        // (`TARPON_PROTECT_LANDING_FIRST=1`).
        let _first = crate::refresh_cost::landing_first();
        {
            let run_refs: Vec<&HostList> = flight
                .uploads
                .as_ref()
                .map(|u| u.list())
                .into_iter()
                .chain(flight.segments.iter().map(|s| &**s))
                .collect();
            PEEKING.with(|c| c.set(flight.peeks_marks));
            self.finish_post_gpu(
                &run_refs,
                flight.batch,
                flight.heaps,
                flight.started,
                flight.prepared,
                gpu_duration,
                None,
                done,
            );
            PEEKING.with(|c| c.set(false));
            if marks_behind_enabled() {
                note_marks_landing(flight.peeks_marks, flight.reads_heaps);
            }
        }

        clock.lap(LandPhase::PostGpu);
        let pipeland_post = crate::pipeland::config()
            .count
            .then(|| (std::time::Instant::now(), flight.ledger.kind_counts()));
        // Its copy-back is done: what it armed is as anything else again.
        for copy in &flight.armed {
            copy.disarm_undeclared(flight.fence_value);
        }
        if let Some(late) = &flight.armed_late {
            for copy in late.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                copy.disarm_undeclared(flight.fence_value);
            }
        }
        // Reads the preparation of a flight behind it queued: its writes are
        // in title memory now, and the GPU of that flight starts after this
        // landing is signalled.
        // Textures the preparation of a flight behind it left for its landing
        // are staged now, and their copies done, before the landing is signalled.
        ledger::activate(self, &flight.ledger);
        clock.lap(LandPhase::Reads);
        clock.lap(LandPhase::Staging);
        // Its writes are in title memory: flights waiting on the GPU for
        // this landing run (`TARPON_FLIGHTS_OVERLAP=1`).
        super::overlap::landed(done, gpu_done);
        clock.lap(LandPhase::Signal);
        if let Some((post, kinds)) = pipeland_post {
            let now = std::time::Instant::now();
            crate::pipeland::note_landing(
                flight.pipeland_waiters,
                flight.pipeland_first,
                post.saturating_duration_since(gpu_done).as_micros() as u64,
                now.saturating_duration_since(post).as_micros() as u64,
                kinds,
            );
        }

        let (probe, land_why) = (prep_ahead_enabled(), crate::land_why::on());
        if probe || land_why {
            let mut reasons = flight
                .segments
                .iter()
                .fold(0, |b, s| b | s.not_quiet_reasons());
            if flight.uploads.is_some() {
                reasons |= 1 << NotQuiet::Uploads as u8;
            }
            if land_why {
                crate::land_why::COUNTS.landed(reasons);
            }
            if probe {
                for r in 0..NOT_QUIET {
                    if reasons & (1 << r) != 0 {
                        PROBE[Probe::Optimistic as usize + 1 + r].fetch_add(1, Ordering::Relaxed);
                    }
                }
                let (wrote, marked) =
                    std::mem::take(&mut *PROBE_SINK.lock().unwrap_or_else(|e| e.into_inner()));
                *LAST_LANDED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Landed {
                    fence: done,
                    reasons,
                    wrote,
                    marked,
                });
            }
        }

        // Return the upload list to `bindless::LIST` and recycle host lists
        // only after the GPU fence and post-GPU work have finished (before
        // signaling title fences so title threads waking to reset lists find
        // warm spares ready in `list::SPARE`).
        {
            let _timed = crate::back_split::time(crate::back_split::Part::TailUploads);
            drop(flight.uploads);
        }
        {
            let _timed = crate::back_split::time(crate::back_split::Part::TailRecycle);
            crate::list::recycle_batch(flight.segments);
        }

        // Deliver every title fence signal queued behind this flight before
        // it stops landing, so later `queue::signal` calls can never overtake
        // an attached signal.
        let mut state = {
            let _timed = crate::back_split::time(crate::back_split::Part::TailLock);
            self.flight.lock().unwrap_or_else(|e| e.into_inner())
        };
        let _signals = crate::back_split::time(crate::back_split::Part::TailSignals);
        for (fence, value) in state.landing_signals.drain(..) {
            crate::fence::set_by(fence as This, value, crate::title_waits::Who::Landing(done));
            crate::fence::let_go(fence as This);
        }
        // What the flight wrote at the bottom of the pipe is in place too:
        // patched fence waits sleeping for a write look again
        // (`TARPON_MWAITX_WAKE=1`).
        crate::fence::moved();
        state.landing = false;
        state.landing_view = None;
        ledger::landed();
        drop(state);
        drop(_signals);
        crate::back_split::landing_done(gpu_done);
        clock.lap(LandPhase::Tail);
        if crate::title_waits::on() {
            crate::title_waits::note_landing(
                done,
                gpu_done,
                clock.at[LandPhase::Signal as usize],
            );
        }
        if crate::timeline::critpath_on() {
            crate::timeline::landing(
                done,
                FINISHER.with(std::cell::Cell::get),
                clock.started,
                gpu_done,
                clock.at[LandPhase::PostGpu as usize],
                clock.at[LandPhase::Signal as usize],
            );
        }
        clock.done();
        gpu_done
    }
}

/// Landings made by a preparing thread so far (tests: the flights landed
/// first inside a preparation).
#[cfg(test)]
pub(crate) fn landed_by_preparing() -> u64 {
    LAND_US[1][LAND_PHASES].load(Ordering::Relaxed)
}

/// The parts of a landing, for the frame report's timing line.
#[derive(Clone, Copy)]
enum LandPhase {
    /// Until the GPU was seen done (waiting for it, then the fence query).
    WaitGpu,
    /// From there to the start of the post-GPU work (the mark probe).
    Setup,
    /// `finish_post_gpu`: timing checks, copy-back of ranges and marks,
    /// bottom-of-pipe writes, after callbacks, texture read-backs.
    PostGpu,
    /// Disarming and the reads queued for this landing.
    Reads,
    /// The staging queued for this landing (`TARPON_STAGING_BEHIND=1`).
    Staging,
    /// The landing fence signal.
    Signal,
    /// The probe, recycling lists, title fence signals.
    Tail,
}
const LAND_PHASES: usize = LandPhase::Tail as usize + 1;
const LAND_NAMES: [&str; LAND_PHASES] = [
    "GPU done",
    "setup",
    "post-GPU work (copy-back, marks, writes)",
    "queued reads",
    "queued staging",
    "landing signal",
    "tail (lists, signals)",
];
/// Microseconds per phase, landings and total microseconds, by who landed:
/// `tarpon-flight` (0) or a preparing thread (1).
static LAND_US: [[AtomicU64; LAND_PHASES + 2]; 2] =
    [const { [const { AtomicU64::new(0) }; LAND_PHASES + 2] }; 2];

struct LandClock {
    last: std::time::Instant,
    started: std::time::Instant,
    us: [u64; LAND_PHASES],
    /// When each phase last ended (`TARPON_CRITPATH=1`'s landing record).
    at: [std::time::Instant; LAND_PHASES],
}

impl LandClock {
    fn start() -> Self {
        let now = std::time::Instant::now();
        Self {
            last: now,
            started: now,
            us: [0; LAND_PHASES],
            at: [now; LAND_PHASES],
        }
    }

    fn lap(&mut self, phase: LandPhase) {
        let now = std::time::Instant::now();
        super::launchwaits::lock_phase(phase as usize, self.last, now);
        crate::gap_trace::span(
            crate::gap_trace::Label::S(match phase {
                LandPhase::WaitGpu => "landing: waiting for the GPU",
                LandPhase::Setup => "landing: setup",
                LandPhase::PostGpu => "landing: post-GPU work",
                LandPhase::Reads => "landing: queued reads",
                LandPhase::Staging => "landing: queued staging",
                LandPhase::Signal => "landing: signal",
                LandPhase::Tail => "landing: tail",
            }),
            self.last,
            now,
        );
        self.us[phase as usize] += now.duration_since(self.last).as_micros() as u64;
        self.at[phase as usize] = now;
        self.last = now;
    }

    fn done(self) {
        let who = usize::from(!FINISHER.with(std::cell::Cell::get));
        for (i, us) in self.us.iter().enumerate() {
            LAND_US[who][i].fetch_add(*us, Ordering::Relaxed);
        }
        LAND_US[who][LAND_PHASES].fetch_add(1, Ordering::Relaxed);
        LAND_US[who][LAND_PHASES + 1]
            .fetch_add(self.started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Since the last frame report: preparation microseconds and flights by what
/// became of the preparation (landed the flight in the air before it began
/// or no flight was there; prepared behind one that was then landed inside
/// the preparation; prepared behind one and launched behind it), and the
/// microseconds of the launch-side bookkeeping that only the overlap
/// machinery needs (the marks/reach decision with no landing in it; the
/// landing writes of the launched flight). Step 3.0 of the structural CPU
/// design: what the overlap path costs when it cannot overlap.
static COST_US: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static COST_N: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn log_overlap_cost(frames: f64) {
    let us = COST_US.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let n = COST_N.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if n.iter().all(|&x| x == 0) {
        return;
    }
    let f = frames.max(f64::MIN_POSITIVE);
    let ms = |i: usize| us[i] as f64 / 1e3 / f;
    let per = |i: usize| n[i] as f64 / f;
    tracing::info!(
        "overlap cost per frame (preparation ms excluding the landing wait; flights): no flight in the air to prepare behind {:.1} flights {:.2} ms, \
         prepared behind then landed inside the preparation {:.1} flights {:.2} ms, prepared behind and launched behind it {:.1} flights {:.2} ms; \
         launch-side bookkeeping: marks and reach decision without a landing {:.2} ms, the launched flight's landing writes {:.2} ms",
        per(0),
        ms(0),
        per(1),
        ms(1),
        per(2),
        ms(2),
        ms(3),
        ms(4),
    );
}

/// The frame report's landing breakdown, per frame over `frames`.
fn log_landings(frames: f64) {
    let taken = LAND_US
        .each_ref()
        .map(|w| w.each_ref().map(|c| c.swap(0, Ordering::Relaxed)));
    if taken.iter().all(|w| w[LAND_PHASES] == 0) {
        return;
    }
    let frames = frames.max(f64::MIN_POSITIVE);
    let part = |who: usize| {
        let w = &taken[who];
        let phases: Vec<String> = (0..LAND_PHASES)
            .map(|i| format!("{} {:.2}", LAND_NAMES[i], w[i] as f64 / 1e3 / frames))
            .collect();
        format!(
            "{:.1} landings, {:.2} ms in all: {}",
            w[LAND_PHASES] as f64 / frames,
            w[LAND_PHASES + 1] as f64 / 1e3 / frames,
            phases.join(", ")
        )
    };
    tracing::info!(
        "landings per frame, ms (CPU work of the landing; \"GPU done\" includes waiting for the GPU): by tarpon-flight: {}; \
         by a preparing thread (landed first inside a preparation): {}",
        part(0),
        part(1)
    );
}

/// Tests: the release of a held flight waits this long first (nothing of
/// it may run meanwhile).
#[cfg(test)]
pub(super) static TEST_RELEASE_DELAY_US: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
pub(super) static TEST_PAUSE_LANDING: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Tests: microseconds a landing under `Host::land` alone sleeps inside,
/// after its flight left the list (step 1a.4), and how many did.
#[cfg(test)]
pub(super) static TEST_LANDING_DELAY_US: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
pub(super) static TEST_LANDINGS_DELAYED: AtomicU64 = AtomicU64::new(0);

fn spawn_flight_worker() {
    let _ = std::thread::Builder::new()
        .name("tarpon-flight".into())
        .spawn(|| {
            // `TARPON_HOST_QOS`: raised with the submit worker.
            crate::cores::started(crate::cores::Role::Flight);
            FINISHER.with(|f| f.set(true));
            let Some(host) = super::host() else {
                return;
            };
            loop {
                let (fence_value, queue_fence_value, is_async, waited) = {
                    let _idle = crate::hang::within(&HANG_FINISHER_IDLE);
                    let mut state = host.flight.lock().unwrap_or_else(|e| e.into_inner());
                    while state.flights.is_empty() {
                        state = host
                            .flight_wake
                            .wait(state)
                            .unwrap_or_else(|e| e.into_inner());
                    }
                    let f = state.flights.front().expect("a flight in the air");
                    (f.fence_value, f.queue_fence_value, f.is_async, f.waited)
                };
                // Wait on the GPU fence WITHOUT holding `HELD` or
                // `Host::submitted`, ensuring `tarpon-launch` already signaled it.
                wait_until_launched(fence_value);
                if waited {
                    let _waits = crate::hang::within(&HANG_FINISHER_GPU);
                    host.wait_for_queue_on_event(
                        is_async,
                        host.flight_event,
                        queue_fence_value,
                        250,
                    );
                }
                let gpu_done = std::time::Instant::now();
                #[cfg(test)]
                while TEST_PAUSE_LANDING.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                // Skip acquiring `Host::submitted` if another thread already
                // claimed and began landing this flight while we waited.
                let still_mine = host
                    .flight
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .flights
                    .front()
                    .is_some_and(|f| f.fence_value == fence_value);
                if !still_mine {
                    continue;
                }
                let landed = if crate::pipeland::config().landlock {
                    // Step 1a.4: beside the preparation, under `Host::land`.
                    host.finish_flight_landing(fence_value, gpu_done)
                } else {
                    let mut submitted = crate::hang::lock(&host.submitted, &HANG_SUBMITTED);
                    let _holding = Holding::enter();
                    host.finish_flight_locked(&mut submitted, Some(fence_value), Some(gpu_done))
                };
                // Strictly AFTER dropping `Host::submitted`: wake held work or
                // the submit worker in case this flight's BoP writes or fence
                // signals unblocked another queue.
                if landed {
                    crate::queue::on_flight_landed();
                }
            }
        });
}

#[cfg(test)]
mod tests {
    /// The newest write at the address decides; an earlier value that a later
    /// write overwrites does not satisfy a wait (D3 step 0, last-write rule).
    #[test]
    fn bop_write_satisfies_uses_the_last_write_at_the_address() {
        let w = |address, bytes, value| BopWrite {
            address,
            bytes,
            value,
        };
        let ask = |reference| crate::hold::ValueWait {
            address: 16,
            bytes: 8,
            comparison: crate::hold::EQUAL,
            reference,
            mask: u64::MAX,
        };
        let writes = [w(16, 8, 7), w(24, 8, 9), w(16, 8, 0)];
        assert_eq!(bop_write_satisfies(&writes, 16, 8, &ask(7)), Some(false));
        assert_eq!(bop_write_satisfies(&writes, 16, 8, &ask(0)), Some(true));
        assert_eq!(bop_write_satisfies(&writes, 32, 8, &ask(7)), None);
        // A narrower write does not stand for the wait's byte count.
        assert_eq!(bop_write_satisfies(&[w(16, 4, 7)], 16, 8, &ask(7)), None);
    }

    #[test]
    fn a_launch_parks_for_an_unlanded_value_and_behind_a_parked_one() {
        assert!(!must_park(true, None, 0, None, 0));
        assert!(!must_park(true, Some(5), 5, None, 0));
        assert!(must_park(true, Some(6), 5, None, 0));
        // Launches keep their order: behind a parked job all park.
        assert!(must_park(false, None, 100, None, 100));
        assert!(must_park(false, Some(1), 100, None, 100));
    }

    fn job(is_async: bool, landed_wait: Option<u64>, own_lane_wait: bool, cut: bool) -> LaunchJob {
        LaunchJob {
            park: None,
            fence_value: 1,
            queue_fence_value: 1,
            is_async,
            writes_shared_direct: false,
            lists: SendLists(Vec::new()),
            launch_seq: 0,
            waits: Vec::new(),
            held: None,
            landed_wait,
            own_lane_wait,
            plan: cut.then(|| SendPlan(split::Plan { ops: Vec::new(), lists: 0 })),
        }
    }

    /// `TARPON_STAGE_WAIT_OWN_LANE=1`: what commits to lane 1 is gated, a
    /// launch that waits on lane 0 alone or not at all is not.
    #[test]
    fn only_launches_that_commit_to_lane_one_are_gated() {
        assert!(!job(false, None, false, false).commits_to_lane1());
        assert!(!job(false, Some(4), true, false).commits_to_lane1(), "own lane wait");
        assert!(job(false, Some(4), false, false).commits_to_lane1(), "lane-wide wait");
        assert!(job(true, None, false, false).commits_to_lane1(), "second host queue");
        assert!(job(false, None, false, true).commits_to_lane1(), "cut flight");
    }

    #[test]
    fn the_lane_one_gate_parks_until_the_landing_fence_is_signalled() {
        // Gate 7: parks while the fence is at 6, goes at 7.
        assert!(must_park(true, None, 9, Some(7), 6), "landed is not signalled");
        assert!(!must_park(true, None, 9, Some(7), 7));
        // No gate for a job that commits nothing to lane 1.
        assert!(!must_park(true, None, 0, None, 0));
        // Behind a parked job all park, gate or not.
        assert!(must_park(false, None, 9, Some(7), 9));
    }

    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    mod cpu_reads_tests;
    mod frame_pattern_tests;
    mod known_tests;
    mod ledger_tests;
    mod marks_behind_tests;
    mod overlap_tests;
    mod staging_tests;

    use super::*;
    use crate::backend::{
        HostCommands, HostCompute, HostExecution, HostGpu, HostGraphicsBindings, HostMemory,
    };
    use crate::host::host;
    use crate::object::{S_OK, This, slot};
    use crate::queue::Written;

    fn make_queue_and_fence() -> (This, This) {
        let q = crate::queue::create_direct_for_test();
        let mut f = std::ptr::null();
        assert_eq!(
            crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f),
            S_OK
        );
        (q, f)
    }

    fn queue_signal(q: This, f: This, value: u64) {
        let hr = crate::queue::signal_for_test(q, f, value);
        assert_eq!(hr, S_OK);
    }

    fn queue_execute(q: This, lists: &[This]) {
        crate::queue::execute_for_test(q, lists);
    }

    fn make_title_list() -> (This, This) {
        let null = std::ptr::null();
        let alloc_iid = crate::object::guid(
            0x6102dee4,
            0xaf59,
            0x4b09,
            [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
        );
        let list_iid = crate::object::guid(
            0x5b160d0f,
            0xac1b,
            0x4185,
            [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
        );
        let mut alloc = null;
        assert_eq!(
            crate::list::create_allocator(null, 0, &alloc_iid, &mut alloc),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            crate::list::create_list(null, 0, 0, alloc, null, &list_iid, &mut list),
            S_OK
        );
        (alloc, list)
    }

    fn close_title_list(list: This) {
        let close = slot::<extern "system" fn(This) -> i32>(list, 0x48);
        assert_eq!(close(list), S_OK);
    }

    fn reset_title_list(list: This, alloc: This) {
        let reset = slot::<extern "system" fn(This, This, This) -> i32>(list, 0x50);
        assert_eq!(reset(list, alloc, std::ptr::null()), S_OK);
    }

    fn wait_fence(f: This, target: u64, timeout: Duration) -> bool {
        let start = Instant::now();
        while crate::fence::value(f) < target {
            if start.elapsed() >= timeout {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        true
    }

    /// Under `TARPON_FLIGHT1=1`, a GPU copy + Shadow copy-back + `after`
    /// callback + bottom-of-pipe write + attached `queue::signal` all land in
    /// order via the background `tarpon-flight` finisher without requiring a
    /// second submission.
    #[test]
    fn flight1_delivers_signals_bop_writes_and_copy_back_in_order() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::new(true, false);

        let (q, f) = make_queue_and_fence();
        let mut title_buf = vec![0u32; 16];
        let title_addr = title_buf.as_mut_ptr() as u64;
        let shadow = crate::shadow::find(title_addr, 64).expect("shadow");

        // Prepare source upload buffer containing 0xCAFE_BABE.
        let (src_buf, src_ptr) = host.upload_buffer(64).expect("upload buffer");
        // SAFETY: mapped 64-byte upload buffer.
        unsafe {
            src_ptr.cast::<u32>().write_volatile(0xCAFE_BABE);
        }

        let seg = Arc::new(host.new_list().expect("host list"));
        seg.copy_buffer(&shadow.buffer, shadow.offset(title_addr), &src_buf, 0, 4);
        seg.keep(&src_buf);
        shadow.gpu_writes(&seg, title_addr, 4, false);

        let after_ran = Arc::new(AtomicBool::new(false));
        let after_flag = after_ran.clone();
        let title_ptr_num = title_addr as usize;
        let saw_copy_back_in_after = Arc::new(AtomicBool::new(false));
        let saw_cb = saw_copy_back_in_after.clone();
        let mut bop_word: u64 = 0;
        let bop_ptr_num = (&raw mut bop_word) as usize;
        let saw_bop_not_yet_written = Arc::new(AtomicBool::new(false));
        let saw_bop = saw_bop_not_yet_written.clone();

        seg.defer_after(move || {
            after_flag.store(true, Ordering::Release);
            // SAFETY: title_buf and bop_word outlive the flight.
            unsafe {
                let copied = (title_ptr_num as *const u32).read_volatile();
                if copied == 0xCAFE_BABE {
                    saw_cb.store(true, Ordering::Release);
                }
                if (bop_ptr_num as *const u64).read_volatile() == 0 {
                    saw_bop.store(true, Ordering::Release);
                }
            }
        });
        seg.defer_write(bop_ptr_num as *mut u8, Written::Value(0x1234_5678), 8);
        seg.close();

        host.execute_flight1(vec![seg], vec![]);
        queue_signal(q, f, 7);

        // Background `tarpon-flight` must finish the flight and deliver the
        // attached fence signal even with no further submissions.
        assert!(
            wait_fence(f, 7, Duration::from_secs(5)),
            "tarpon-flight did not deliver attached fence signal"
        );
        assert!(after_ran.load(Ordering::Acquire), "defer_after did not run");
        assert!(
            saw_copy_back_in_after.load(Ordering::Acquire),
            "copy_back must complete before defer_after"
        );
        assert!(
            saw_bop_not_yet_written.load(Ordering::Acquire),
            "BoP writes must run after defer_after"
        );
        assert_eq!(
            // SAFETY: flight has landed and fence reached 7.
            unsafe { (&raw const bop_word).read_volatile() },
            0x1234_5678
        );
        assert_eq!(title_buf[0], 0xCAFE_BABE);
        assert!(!host.has_in_flight());
    }

    /// `Host::quiet()` drains any active Flight-1 work cleanly before
    /// returning `Quiet` (preserving D3DMetal Issue #31's GPU-idle guarantee
    /// around shader-visible heap null-fill) with zero deadlock.
    #[test]
    fn flight1_quiet_waits_for_in_flight_before_heap_creation() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::new(true, false);

        let mut bop_word: u32 = 0;
        let seg = Arc::new(host.new_list().expect("host list"));
        seg.defer_write((&raw mut bop_word).cast(), Written::Value(99), 4);
        seg.close();

        host.execute_flight1(vec![seg], vec![]);
        // `quiet()` locks `submitted` and finishes any in-flight work.
        // Force a direct `finish_flight_now` check via `quiet()` (note: off
        // Wine `quiet()` returns None, so also test `finish_flight_now`
        // directly when off Wine).
        let q = host.quiet();
        if q.is_some() {
            assert!(
                !host.has_in_flight(),
                "Host::quiet() returned while a GPU flight was still active"
            );
            // SAFETY: flight has landed before `quiet()` returned.
            assert_eq!(unsafe { (&raw const bop_word).read_volatile() }, 99);
            drop(q);
        } else {
            host.finish_flight_now();
            assert!(!host.has_in_flight());
            // SAFETY: flight has landed after `finish_flight_now()`.
            assert_eq!(unsafe { (&raw const bop_word).read_volatile() }, 99);
        }
    }

    /// Reproduces the 2-submission shadow overlap:
    /// Flight 1 reads `OLD` (`0x11223300`) from a `Shadow` into `out1`, then
    /// the CPU immediately mutates title memory to `NEW` (`0xAABBCC00`) and
    /// submits Flight 2 reading the same `Shadow` into `out2`.
    /// Because Flight-1 enforces Wait-Before-Prep, Flight 1 MUST observe
    /// `OLD` and Flight 2 MUST observe `NEW` (never `NEW, NEW`) across 10
    /// consecutive iterations.
    #[test]
    fn flight1_never_clobbers_in_flight_shadow_data() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::new(true, false);

        // Allocate a page-aligned title buffer so Shadow tracks it cleanly.
        let layout = std::alloc::Layout::from_size_align(4096, 4096).unwrap();
        // SAFETY: valid layout; freed after all flights finish.
        let title_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let title_addr = title_ptr as u64;
        let shadow = crate::shadow::find(title_addr, 4096).expect("shadow");

        let (out1_buf, out1_ptr) = host.mapped_buffer(64, true).expect("out1");
        let (out2_buf, out2_ptr) = host.mapped_buffer(64, true).expect("out2");

        for iter in 0..10u32 {
            let old_val = 0x1122_3300u32 | iter;
            let new_val = 0xAABB_CC00u32 | iter;
            // SAFETY: valid 4096-byte title buffer and 64-byte readback buffers.
            unsafe {
                title_ptr.cast::<u32>().write_volatile(old_val);
                out1_ptr.cast::<u32>().write_volatile(0);
                out2_ptr.cast::<u32>().write_volatile(0);
            }

            let seg1 = Arc::new(host.new_list().expect("seg1"));
            shadow.refresh(&seg1, title_addr, 64);
            seg1.copy_buffer(&out1_buf, 0, &shadow.buffer, shadow.offset(title_addr), 4);
            seg1.keep(&out1_buf);
            HostCommands::close(&*seg1);

            // Launch Flight 1 asynchronously!
            host.execute_flight1(vec![seg1], vec![]);

            // Immediately overwrite title memory with NEW while Flight 1 is
            // still in flight (exactly the #273 overlap window).
            // SAFETY: valid title buffer.
            unsafe {
                title_ptr.cast::<u32>().write_volatile(new_val);
            }

            let seg2 = Arc::new(host.new_list().expect("seg2"));
            shadow.refresh(&seg2, title_addr, 64);
            seg2.copy_buffer(&out2_buf, 0, &shadow.buffer, shadow.offset(title_addr), 4);
            seg2.keep(&out2_buf);
            HostCommands::close(&*seg2);

            // Flight 2 MUST wait for Flight 1 before refreshing `shadow`.
            host.execute_flight1(vec![seg2], vec![]);
            host.finish_flight_now();

            // SAFETY: both flights have landed.
            let got1 = unsafe { out1_ptr.cast::<u32>().read_volatile() };
            // SAFETY: both flights have landed.
            let got2 = unsafe { out2_ptr.cast::<u32>().read_volatile() };
            assert_eq!(
                (got1, got2),
                (old_val, new_val),
                "iter {iter}: Shadow.data clobbered in flight! got ({got1:#x}, {got2:#x}), expected ({old_val:#x}, {new_val:#x})"
            );
        }

        // SAFETY: all flights landed; free title buffer.
        unsafe { std::alloc::dealloc(title_ptr, layout) };
    }

    /// Under `TARPON_FLIGHT1=1` + `TARPON_HEAP_WORKER=1`, `bindless::Uploads`
    /// keeps both the upload list and the worker `ReadyDrain` alive across the
    /// flight until the GPU fence completes, then calls `release_worker()` and
    /// returns the upload list to the reuse pool so subsequent submissions see
    /// the uploaded texture and cleanly reset the dirty upload list.
    #[test]
    fn flight1_uploads_releases_heap_worker_drain_after_fence() {
        use crate::compute::{Param, srv, uav};
        use windows::core::s;

        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::new(true, false);
        let _worker = crate::heap_worker::EnableForTest::new();

        const PAGE_BYTES: usize = 64 * 1024;
        const LINEAR: u32 = 1;
        const SHADER: &str = r#"
RWByteAddressBuffer dst : register(u0);
Texture2D<float4> tex : register(t0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint texel = (uint)round(tex.Load(int3(id.x, 0, 0)).x * 255.0);
    dst.Store(id.x * 4, texel);
}
"#;

        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 16, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let heap_iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &heap_iid, &mut heap),
            S_OK
        );
        let title_heap = crate::descriptor::heap(heap);
        let slot_at = |i: u64| title_heap.start + 32 * i;
        let heap_host = title_heap.host().expect("host view heap");

        let pool = crate::watch::tests::pool(1);
        let addr_a = pool as u64;
        // SAFETY: dedicated pool page.
        unsafe {
            std::ptr::write_bytes(addr_a as *mut u8, 0x44, PAGE_BYTES);
        }
        let placed_res = [3u32, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, LINEAR, 0, 0];
        let mut desc_a = [0u32; 16];
        (desc_a[0], desc_a[1], desc_a[2], desc_a[5]) = (28, 4, 0x1688, 1);
        (desc_a[10], desc_a[11]) = (addr_a as u32, (addr_a >> 32) as u32);

        let dst_desc: [u32; 14] = [1, 0, 0, 0, 256, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let props = [1u32, 0, 0, 0, 0];
        let res_iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut dst = null;
        assert_eq!(
            crate::resource::create_committed(
                null,
                props.as_ptr().cast(),
                0,
                dst_desc.as_ptr().cast(),
                0,
                std::ptr::null(),
                &res_iid,
                &mut dst,
            ),
            S_OK
        );
        let (dst_bytes, _) = crate::resource::buffer_bytes(dst).unwrap();
        let uav_desc: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        crate::descriptor::create_uav(null, dst, null, &uav_desc, slot_at(0));
        crate::descriptor::create_placed_srv(null, &placed_res, &desc_a, slot_at(1));

        _worker.step_heap(title_heap);
        assert!(crate::heap_worker::has_ready());

        let (root, pso) = crate::compute::pipeline(
            SHADER,
            s!("flight_worker"),
            0,
            &[Param::Table(&[uav(0, 1), srv(0, 1)])],
        )
        .unwrap();
        let seg = Arc::new(host.new_list().unwrap());
        seg.set_descriptor_heaps(&[&heap_host.heap]);
        seg.set_compute_root_signature(&root);
        seg.set_compute_descriptor_table(0, &heap_host.gpu(0));
        seg.set_pipeline_state(&pso);
        seg.dispatch(1, 1, 1);
        seg.defer_heap(&heap_host.viewed);
        seg.close();

        let (q, f) = make_queue_and_fence();
        host.execute_flight1(vec![seg], vec![]);
        queue_signal(q, f, 1);

        assert!(
            wait_fence(f, 1, Duration::from_secs(5)),
            "tarpon-flight did not land worker upload flight"
        );
        assert!(!host.has_in_flight());
        assert!(heap_host.kept(1), "slot 1 published at flight submission");
        // Not asserted: `has_ready` is false only until the flight's kick of the
        // heap worker finds more to stage, which depends on timing. The
        // read-back below shows the staged upload ran.
        let out = crate::shadow::find(dst_bytes as u64, 256).unwrap();
        assert_eq!(out.read_host(dst_bytes as u64, 4), [0x44, 0x44, 0x44, 0x44]);

        // A follow-up empty flight exercises resetting the returned dirty upload list.
        let seg2 = Arc::new(host.new_list().unwrap());
        seg2.close();
        host.execute_flight1(vec![seg2], vec![]);
        host.finish_flight_now();
        assert!(!host.has_in_flight());

        crate::object::release_ref(heap);
        crate::object::release_ref(dst);
        crate::watch::tests::free(pool);
    }

    /// The GPU's idle time before a flight is split at when its work was
    /// there: a worker that came to a free GPU had nothing to run until it
    /// came; one already waiting for the last flight to land prepared all
    /// the idle time.
    #[test]
    fn idle_time_is_split_at_when_the_work_was_there() {
        let free = Instant::now();
        let ms = Duration::from_millis;
        assert_eq!(idle_split(free, free + ms(5), free + ms(8)), (ms(5), ms(3)));
        assert_eq!(
            idle_split(free + ms(4), free, free + ms(10)),
            (ms(0), ms(6))
        );
        assert_eq!(idle_split(free, free, free), (ms(0), ms(0)));
    }

    /// Under `TARPON_ASYNC_SUBMIT=1` the title's `ExecuteCommandLists` and
    /// `Signal` only queue: the title's thread is back while the work waits
    /// for a memory value, may reset the list at once, and never runs host
    /// work itself. The fence moves only once the work ran, after its
    /// bottom-of-pipe write.
    #[test]
    fn async_submit_runs_host_work_off_the_title_thread_and_signals_after_it() {
        let Some(_) = host() else {
            return;
        };
        let _mode = ModeGuard::new(true, true);
        const GREATER_EQUAL: u32 = 7;

        let (q, f) = make_queue_and_fence();
        let (alloc, list) = make_title_list();
        let flag = Box::new(std::sync::atomic::AtomicU64::new(0));
        let flag_addr = std::ptr::from_ref(&*flag) as u64;
        let ran_on = Arc::new(std::sync::Mutex::new(None));
        let mut word: u64 = 0;

        crate::list::wait64(list, flag_addr, GREATER_EQUAL, 1, 0);
        let seg = crate::list::host_list(list).expect("host list");
        let r = ran_on.clone();
        seg.defer_after(move || {
            *r.lock().unwrap() = Some(std::thread::current().id());
        });
        seg.defer_write((&raw mut word).cast(), Written::Value(0x5eed), 8);
        close_title_list(list);
        queue_execute(q, &[list]);
        queue_signal(q, f, 1);

        assert_eq!(
            crate::fence::value(f),
            0,
            "the fence moved before the work ran"
        );
        assert!(ran_on.lock().unwrap().is_none(), "the held work ran");
        // D3D12 lets a submitted list be reset at once.
        reset_title_list(list, alloc);
        close_title_list(list);

        flag.store(1, Ordering::Release);
        assert!(
            wait_fence(f, 1, Duration::from_secs(5)),
            "the submit worker did not run the work once its wait held"
        );
        // SAFETY: the fence reached 1, so the write landed before it.
        assert_eq!(unsafe { (&raw const word).read_volatile() }, 0x5eed);
        let thread = ran_on.lock().unwrap().expect("the work ran");
        assert_ne!(
            thread,
            std::thread::current().id(),
            "host work ran on the title's thread"
        );
        let (flights, _) = take_flight_times();
        assert!(flights >= 1, "the flight was not counted");
    }

    /// With `TARPON_PRESENT_QUEUED=1` PresentX queues the present behind
    /// the work its queue holds: the submit worker runs it once that work ran,
    /// its bottom-of-pipe write included, and not on the title's thread. While
    /// that work waits for a value nobody has written yet (the title may write
    /// it after PresentX returns), the title's next present does not wait for
    /// the one held: it goes on once the worker is idle.
    #[test]
    fn a_queued_present_runs_behind_its_queues_work_and_never_holds_the_title_behind_a_wait() {
        let Some(_) = host() else {
            return;
        };
        let _mode = ModeGuard::new(true, true);
        const GREATER_EQUAL: u32 = 7;
        // Leaked: a failing run may leave the work and the present queued.
        let flag: &'static std::sync::atomic::AtomicU64 =
            Box::leak(Box::new(std::sync::atomic::AtomicU64::new(0)));
        let word: &'static mut u64 = Box::leak(Box::new(0));
        let word_at = std::ptr::from_mut(word) as usize;

        let (q, _f) = make_queue_and_fence();
        let (_alloc, list) = make_title_list();
        crate::list::wait64(list, std::ptr::from_ref(flag) as u64, GREATER_EQUAL, 1, 0);
        crate::list::host_list(list)
            .expect("host list")
            .defer_write(word_at as *mut u8, Written::Value(0x5eed), 8);
        close_title_list(list);
        queue_execute(q, &[list]);

        let seen = Arc::new(std::sync::Mutex::new(None));
        let s = seen.clone();
        crate::queue::queue_present_for_test(q, move || {
            // SAFETY: a leaked word, written by the work before the present.
            let w = unsafe { (word_at as *const u64).read_volatile() };
            *s.lock().unwrap() = Some((w, std::thread::current().id()));
        });
        // The title's next present waits for this one on another thread, so
        // that a wait that never ends fails the test rather than hangs it.
        let wait_for_presents = || {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || tx.send(crate::queue::wait_for_presents_for_test()));
            rx.recv_timeout(Duration::from_secs(20))
                .expect("the title's thread was held behind a present that could not run")
        };

        assert!(
            !wait_for_presents(),
            "the present ran before the work it was queued behind"
        );
        assert!(
            seen.lock().unwrap().is_none(),
            "the present ran before the work it was queued behind"
        );

        flag.store(1, Ordering::Release);
        let start = Instant::now();
        while !wait_for_presents() {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "the present did not run once its queue's work could"
            );
        }
        let (w, thread) = seen.lock().unwrap().expect("the present ran");
        assert_eq!(w, 0x5eed, "the present ran before its queue's work landed");
        assert_ne!(
            thread,
            std::thread::current().id(),
            "the present ran on the title's thread"
        );
    }

    /// Under `TARPON_ASYNC_SUBMIT=1` a queue that waits for another
    /// queue's fence completes only after that queue's work: whenever the
    /// title reads the waiting queue's fence as reached, the other fence and
    /// the other queue's bottom-of-pipe write show too, and neither fence
    /// moves before the first queue's work could run. (The worker may join
    /// both queues' work into one host submission; the title sees its
    /// effects only when it has landed.)
    #[test]
    fn async_submit_queue_wait_completes_after_the_signalling_queue_work() {
        let Some(_) = host() else {
            return;
        };
        let _mode = ModeGuard::new(true, true);
        const GREATER_EQUAL: u32 = 7;

        let (qa, fa) = make_queue_and_fence();
        let (qb, fb) = make_queue_and_fence();
        let (_alloc_a, la) = make_title_list();
        let (_alloc_b, lb) = make_title_list();
        let flag = Box::new(std::sync::atomic::AtomicU64::new(0));
        let flag_addr = std::ptr::from_ref(&*flag) as u64;
        let mut a_word: u64 = 0;
        let mut b_word: u64 = 0;

        crate::list::wait64(la, flag_addr, GREATER_EQUAL, 1, 0);
        crate::list::host_list(la)
            .expect("host list a")
            .defer_write((&raw mut a_word).cast(), Written::Value(1), 8);
        close_title_list(la);
        queue_execute(qa, &[la]);
        queue_signal(qa, fa, 1);

        assert_eq!(crate::queue::wait_for_test(qb, fa, 1), S_OK);
        crate::list::host_list(lb)
            .expect("host list b")
            .defer_write((&raw mut b_word).cast(), Written::Value(2), 8);
        close_title_list(lb);
        queue_execute(qb, &[lb]);
        queue_signal(qb, fb, 1);

        assert_eq!((crate::fence::value(fa), crate::fence::value(fb)), (0, 0));
        // SAFETY: plain reads of words the landings write.
        let words = || unsafe {
            (
                (&raw const a_word).read_volatile(),
                (&raw const b_word).read_volatile(),
            )
        };
        assert_eq!(words(), (0, 0), "held work wrote before its wait held");
        flag.store(1, Ordering::Release);
        let start = Instant::now();
        loop {
            // B's fence first: anything it shows must already show A's.
            let b = crate::fence::value(fb);
            let a = crate::fence::value(fa);
            if b >= 1 {
                assert_eq!(a, 1, "queue b completed before the fence it waited for");
                assert_eq!(words(), (1, 2), "a fence moved before its queue's writes");
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "the waiting queue's work did not run"
            );
            std::thread::yield_now();
        }
    }

    fn flights_in_air(host: &Host) -> usize {
        host.flight.lock().unwrap().flights.len()
    }

    fn ahead_counts() -> [u64; AHEAD_SLOTS] {
        AHEAD.each_ref().map(|a| a.load(Ordering::Relaxed))
    }

    /// A closed host list that copies `value` into the first word of `out`
    /// (a mapped buffer): it writes nothing that goes back to title memory.
    fn quiet_copy(
        host: &Host,
        value: u32,
        out: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    ) -> Arc<HostList> {
        let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
        // SAFETY: mapped 64-byte upload buffer.
        unsafe { src_ptr.cast::<u32>().write_volatile(value) };
        let seg = Arc::new(host.new_list().expect("host list"));
        seg.copy_buffer(out, 0, &src, 0, 4);
        seg.keep(&src);
        seg.keep(out);
        seg.close();
        seg
    }

    /// Runs `attempt` until it took the path it tests (up to 20 times):
    /// another test's `Host::quiet` (a heap made on its thread) lands every
    /// flight in the air, so the flight a test holds may land before the
    /// decision it tests. What each attempt checks of the results holds
    /// either way.
    fn until_taken(mut attempt: impl FnMut() -> bool) {
        assert!(
            (0..20).any(|_| attempt()),
            "the flight held in the air was always landed by another thread first"
        );
    }

    /// With `TARPON_PREP_AHEAD=1` a submission behind a quiet flight (one
    /// whose landing writes nothing back) is prepared while it is in the air
    /// and launched behind it: two in flight. Both run, the newer one's
    /// refresh reads what the title wrote, and their fences move in order.
    #[test]
    fn prep_ahead_launches_behind_a_quiet_flight_and_lands_in_order() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ahead(true, false, true);
        until_taken(|| launches_behind_once(host));
    }

    fn launches_behind_once(host: &Host) -> bool {
        // The frame's eviction pass is done: it would land the flight first.
        crate::resource::evict_unused();
        let (_q, f1) = make_queue_and_fence();
        let (_q2, f2) = make_queue_and_fence();
        let layout = std::alloc::Layout::from_size_align(4096, 4096).unwrap();
        // SAFETY: valid layout; freed at the end.
        let title_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let title_addr = title_ptr as u64;
        let shadow = crate::shadow::find(title_addr, 4096).expect("shadow");
        let (out1, out1_ptr) = host.mapped_buffer(64, true).expect("out1");
        let (out2, out2_ptr) = host.mapped_buffer(64, true).expect("out2");
        let mut bop: u64 = 0;
        let before = ahead_counts();

        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        host.execute_flight1(vec![quiet_copy(host, 0x1111_0001, &out1)], vec![]);
        assert!(host.attach_signal(f1, 1, false));
        // Another test's synchronous submission may land it at once: then
        // this attempt does not take the path (`until_taken`).
        let first_in_air = flights_in_air(host) == 1;

        // SAFETY: valid title buffer.
        unsafe { title_ptr.cast::<u32>().write_volatile(0x2222_0002) };
        let seg2 = Arc::new(host.new_list().expect("seg2"));
        shadow.refresh(&seg2, title_addr, 64);
        seg2.copy_buffer(&out2, 0, &shadow.buffer, shadow.offset(title_addr), 4);
        seg2.keep(&out2);
        seg2.defer_write((&raw mut bop).cast(), Written::Value(7), 8);
        seg2.close();
        host.execute_flight1(vec![seg2], vec![]);
        assert!(host.attach_signal(f2, 1, false));

        let after = ahead_counts();
        let taken = first_in_air
            && after[0] - before[0] == 1
            && after[1] - before[1] == 1
            && flights_in_air(host) == 2;

        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        let start = Instant::now();
        loop {
            let (b, a) = (crate::fence::value(f2), crate::fence::value(f1));
            if b >= 1 {
                assert_eq!(
                    a, 1,
                    "the newer flight's fence moved before the older one's"
                );
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "the flights did not land"
            );
            std::thread::yield_now();
        }
        // SAFETY: both flights have landed.
        unsafe {
            assert_eq!(out1_ptr.cast::<u32>().read_volatile(), 0x1111_0001);
            assert_eq!(out2_ptr.cast::<u32>().read_volatile(), 0x2222_0002);
            assert_eq!((&raw const bop).read_volatile(), 7);
        }
        assert!(!host.has_in_flight());
        drop(shadow);
        // Not freed: the next attempt gets other memory. Freed here, its host
        // copy (still registered, as the title never released it) would be
        // found again at the same address with this attempt's bytes.
        let _ = layout;
        taken
    }

    /// `TARPON_EARLY_PUMP=1` (D3 step 0): a flight in the air answers
    /// [`Host::in_air_bop_writer`] with the fence its queue signals at when
    /// its bottom-of-pipe write satisfies a held segment's wait — the newest
    /// flight first, its last write at the address, the byte count asked.
    /// The switch off at the ask, nothing answers; a flight sent with the
    /// switch off collects no writes and answers nothing either; once it
    /// landed, nothing is in the air to answer.
    #[test]
    fn early_pump_in_air_bop_writer_reads_the_flights_in_the_air() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        let (out, _out_ptr) = host.mapped_buffer(64, true).expect("out");
        let (src, src_ptr) = host.upload_buffer(64).expect("upload");
        // SAFETY: mapped 64-byte upload buffer.
        unsafe { src_ptr.cast::<u32>().write_volatile(1) };
        let mut bop: u64 = 0;
        let bop_addr = std::ptr::from_ref(&bop) as u64;
        let ask = |reference: u64| crate::hold::ValueWait {
            address: bop_addr,
            bytes: 8,
            comparison: crate::hold::GREATER_EQUAL,
            reference,
            mask: u64::MAX,
        };
        let mut send = |host: &Host| {
            let seg = Arc::new(host.new_list().expect("seg"));
            seg.copy_buffer(&out, 0, &src, 0, 4);
            seg.keep(&src);
            seg.keep(&out);
            seg.defer_write((&raw mut bop).cast(), Written::Value(7), 8);
            seg.close();
            host.execute_flight1_on(vec![seg], vec![], false, &[]);
        };
        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        with_early_pump(true, || send(host));
        let (is_async, fence_value) = {
            let state = host.flight.lock().unwrap();
            let f = state.flights.back().expect("a flight in the air");
            (f.is_async, f.queue_fence_value)
        };
        assert_eq!(
            with_early_pump(true, || host.in_air_bop_writer(&ask(7))),
            Some(crate::hold::InAir {
                is_async,
                queue_fence_value: fence_value
            })
        );
        assert_eq!(
            with_early_pump(true, || host.in_air_bop_writer(&ask(8))),
            None,
            "7 does not satisfy >= 8"
        );
        let other = crate::hold::ValueWait {
            address: bop_addr + 8,
            ..ask(7)
        };
        assert_eq!(
            with_early_pump(true, || host.in_air_bop_writer(&other)),
            None,
            "no flight writes that address"
        );
        // The switch off at the ask: nothing answers.
        assert_eq!(
            with_early_pump(false, || host.in_air_bop_writer(&ask(7))),
            None
        );
        // A flight sent with the switch off collects no bottom-of-pipe
        // writes: it answers nothing even with the switch on at the ask.
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
        with_early_pump(false, || send(host));
        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        assert_eq!(
            with_early_pump(true, || host.in_air_bop_writer(&ask(7))),
            None,
            "a flight sent with the switch off collects no writes"
        );
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
    }

    /// `TARPON_HEAPSYNC_COVER_CHAIN=1`: with a flight in the air whose
    /// bottom-of-pipe write meets a wait, [`Host::in_air_bop_writes_now`]
    /// says so (and not for a value it does not meet, nor while another
    /// holder has the flights' lock); the chained release walk over real
    /// host lists releases a segment behind a held writer (on its own queue
    /// or another), the one behind it, and one behind the flight in the air,
    /// but not one behind a value nothing writes. The plain walk releases
    /// only the writer.
    #[test]
    fn chained_release_walk_sees_segments_behind_released_gpu_writes() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        let (out, _out_ptr) = host.mapped_buffer(64, true).expect("out");
        let (src, src_ptr) = host.upload_buffer(64).expect("upload");
        // SAFETY: mapped 64-byte upload buffer.
        unsafe { src_ptr.cast::<u32>().write_volatile(1) };
        // Labels nothing writes from the CPU; they outlive every list here.
        let mut labels = [0u64; 4];
        let base = labels.as_mut_ptr() as u64;
        let at = move |i: usize| base + 8 * i as u64;
        let ask = |i: usize, reference: u64| crate::hold::ValueWait {
            address: at(i),
            bytes: 8,
            comparison: crate::hold::GREATER_EQUAL,
            reference,
            mask: u64::MAX,
        };
        let air = Arc::new(host.new_list().expect("air"));
        air.copy_buffer(&out, 0, &src, 0, 4);
        air.keep(&src);
        air.keep(&out);
        air.defer_write(at(0) as *mut u8, Written::Value(7), 8);
        air.close();
        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        with_early_pump(true, || {
            host.execute_flight1_on(vec![air], vec![], false, &[])
        });
        let asked = with_early_pump(true, || {
            let met = host.in_air_bop_writes_now(&ask(0, 7));
            let short = host.in_air_bop_writes_now(&ask(0, 8));
            let busy = {
                let _lock = host.flight.lock().unwrap();
                host.in_air_bop_writes_now(&ask(0, 7))
            };
            (met, short, busy)
        });
        assert_eq!(
            asked,
            (true, false, false),
            "met, a value too high, the lock busy"
        );
        let list = |write: Option<usize>, wait: Option<(usize, u64)>| {
            let l = Arc::new(host.new_list().expect("list"));
            if let Some(i) = write {
                l.defer_write(at(i) as *mut u8, Written::Value(1), 8);
            }
            if let Some((i, v)) = wait {
                l.defer_wait(ask(i, v));
            }
            l.close();
            l.submitted_for_sync();
            l
        };
        let walk = |chained: bool| {
            // Queue 1: c waits for p's write (queue 2, walked after it), d
            // behind c; queue 3: e waits for the flight in the air; queue 4:
            // f waits for a label nothing writes.
            let (c, d, p) = (
                list(None, Some((1, 1))),
                list(None, None),
                list(Some(1), None),
            );
            let (e, f) = (list(None, Some((0, 7))), list(None, Some((2, 1))));
            let mut held: crate::hold::Held<Arc<HostList>> = crate::hold::Held::new();
            held.push(1, crate::hold::Item::Segment(c.clone(), c.waits()));
            held.push(1, crate::hold::Item::Segment(d.clone(), d.waits()));
            held.push(2, crate::hold::Item::Segment(p.clone(), p.waits()));
            held.push(3, crate::hold::Item::Segment(e.clone(), e.waits()));
            held.push(4, crate::hold::Item::Segment(f.clone(), f.waits()));
            let visited = with_early_pump(true, || {
                if chained {
                    crate::queue::note_released_chained(&held, &|w| host.in_air_bop_writes_now(w))
                } else {
                    // SAFETY: every wait here names one of `labels`.
                    let read = |a: u64, _| Some(unsafe { (a as *const u64).read_volatile() });
                    let left =
                        held.visit_released(&read, &|_| 0, &|s| s.seen_released(), &mut |s| {
                            s.note_released(crate::prep_overlap::released_now())
                        });
                    crate::hold::Visited {
                        left,
                        ..Default::default()
                    }
                }
            });
            ([&c, &d, &p, &e, &f].map(|l| l.seen_released()), visited)
        };
        let (plain, _) = walk(false);
        assert_eq!(
            plain,
            [false, false, true, false, false],
            "plain: the writer only"
        );
        let (chained, visited) = walk(true);
        assert_eq!(chained, [true, true, true, true, false], "chained");
        assert_eq!(
            (visited.left, visited.via_held, visited.via_elsewhere),
            (true, 1, 1)
        );
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
        // SAFETY: `at(0)` is `labels[0]`, alive here.
        let landed = unsafe { (at(0) as *const u64).read_volatile() };
        assert_eq!(landed, 7, "the flight's write landed");
        let _ = &mut labels;
    }

    /// `TARPON_EARLY_PUMP=1` (D3 step 0): the next flight is asked while
    /// one is still in the air. A piece taken for a flight in the air waits
    /// on that flight's fence at its head, on the GPU, before its lists run:
    /// with `TARPON_PREP_AHEAD=ranges` and the flight's bottom-of-pipe
    /// write known before it runs (as `TARPON_FLY_BEHIND=1` turns it on),
    /// the second flight is prepared and launched behind the first (two in
    /// the air), and both bottom-of-pipe writes are in memory after they
    /// land.
    #[test]
    fn early_pump_asks_the_next_flight_while_one_is_in_the_air() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        // `TARPON_FLY_BEHIND=1` turns the bottom-of-pipe rule on: the
        // first flight's write at a known address counts as known, so the
        // second flight goes behind it instead of after its landing.
        let _known = KnownGuard::set(&[Known::BottomOfPipe]);
        let (out, _out_ptr) = host.mapped_buffer(64, true).expect("out");
        let (src, src_ptr) = host.upload_buffer(64).expect("upload");
        // SAFETY: mapped 64-byte upload buffer.
        unsafe { src_ptr.cast::<u32>().write_volatile(1) };
        let mut first: u64 = 0;
        let mut second: u64 = 0;
        let first_addr = std::ptr::from_ref(&first) as u64;
        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        with_early_pump(true, || {
            let seg1 = Arc::new(host.new_list().expect("seg1"));
            seg1.copy_buffer(&out, 0, &src, 0, 4);
            seg1.keep(&src);
            seg1.keep(&out);
            seg1.defer_write((&raw mut first).cast(), Written::Value(7), 8);
            seg1.close();
            host.execute_flight1_on(vec![seg1], vec![], false, &[]);
            assert_eq!(flights_in_air(host), 1);
            {
                let state = host.flight.lock().unwrap();
                let f = state.flights.back().expect("a flight in the air");
                eprintln!(
                    "DEBUG early pump 2: bop_writes={:?} quiet={} writes={}",
                    f.bop_writes,
                    f.quiet,
                    f.writes.is_some()
                );
            }
            let wait = {
                let state = host.flight.lock().unwrap();
                let f = state.flights.back().expect("a flight in the air");
                crate::hold::InAir {
                    is_async: f.is_async,
                    queue_fence_value: f.queue_fence_value,
                }
            };
            let seg2 = Arc::new(host.new_list().expect("seg2"));
            seg2.copy_buffer(&out, 0, &src, 0, 4);
            seg2.keep(&src);
            seg2.keep(&out);
            seg2.defer_wait(crate::hold::ValueWait {
                address: first_addr,
                bytes: 8,
                comparison: crate::hold::GREATER_EQUAL,
                reference: 7,
                mask: u64::MAX,
            });
            seg2.defer_write((&raw mut second).cast(), Written::Value(9), 8);
            seg2.close();
            host.execute_flight1_on(vec![seg2], vec![], false, &[wait]);
            // The second flight is asked while the first is still in the air.
            assert_eq!(flights_in_air(host), 2);
        });
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        let start = Instant::now();
        loop {
            if !host.has_in_flight() {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "the flights did not land"
            );
            std::thread::yield_now();
        }
        host.finish_flight_now();
        // SAFETY: both flights have landed.
        unsafe {
            assert_eq!((&raw const first).read_volatile(), 7);
            assert_eq!((&raw const second).read_volatile(), 9);
        }
    }

    /// The hazard prep-ahead must not cross: a flight in the air whose
    /// shaders write a host copy, which goes back to title memory when it
    /// lands. A submission refreshing that copy is prepared only after the
    /// flight landed, so it reads the bytes the GPU wrote (now in title
    /// memory), not stale ones over them.
    #[test]
    fn prep_ahead_lands_a_flight_with_copy_back_before_preparing() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ahead(true, false, true);
        until_taken(|| copy_back_once(host));
    }

    fn copy_back_once(host: &Host) -> bool {
        let layout = std::alloc::Layout::from_size_align(4096, 4096).unwrap();
        // SAFETY: valid layout; freed at the end.
        let title_ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let title_addr = title_ptr as u64;
        let shadow = crate::shadow::find(title_addr, 4096).expect("shadow");
        let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
        // SAFETY: mapped 64-byte upload buffer.
        unsafe { src_ptr.cast::<u32>().write_volatile(0xCAFE_BABE) };
        let (out2, out2_ptr) = host.mapped_buffer(64, true).expect("out2");
        let before = ahead_counts();

        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        let seg1 = Arc::new(host.new_list().expect("seg1"));
        seg1.copy_buffer(&shadow.buffer, shadow.offset(title_addr), &src, 0, 4);
        seg1.keep(&src);
        shadow.gpu_writes(&seg1, title_addr, 4, false);
        seg1.close();
        assert!(!seg1.quiet_at_landing());
        host.execute_flight1(vec![seg1], vec![]);

        let seg2 = Arc::new(host.new_list().expect("seg2"));
        shadow.refresh(&seg2, title_addr, 64);
        seg2.copy_buffer(&out2, 0, &shadow.buffer, shadow.offset(title_addr), 4);
        seg2.keep(&out2);
        seg2.close();
        host.execute_flight1(vec![seg2], vec![]);
        let after = ahead_counts();
        assert_eq!(
            after[0], before[0],
            "prepared behind a flight that writes back"
        );
        let taken = after[2 + Early::NotQuiet as usize] - before[2 + Early::NotQuiet as usize] == 1;

        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
        // SAFETY: both flights have landed.
        unsafe {
            assert_eq!(
                title_ptr.cast::<u32>().read_volatile(),
                0xCAFE_BABE,
                "the GPU's write went back"
            );
            assert_eq!(
                out2_ptr.cast::<u32>().read_volatile(),
                0xCAFE_BABE,
                "the refresh overwrote it"
            );
        }
        drop(shadow);
        // Not freed: the next attempt gets other memory. Freed here, its host
        // copy (still registered, as the title never released it) would be
        // found again at the same address with this attempt's bytes.
        let _ = layout;
        taken
    }

    /// With `TARPON_SYNC_EARLY=1` the heaps are synced while the flight
    /// before is still in the air, then it lands and the next one runs, in
    /// order.
    #[test]
    fn sync_early_syncs_heaps_while_the_last_flight_runs() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::new(true, false);
        TEST_SYNC_EARLY.with(|c| c.set(Some(true)));
        until_taken(|| {
            let (_q, f1) = make_queue_and_fence();
            let (_q2, f2) = make_queue_and_fence();
            let (out1, out1_ptr) = host.mapped_buffer(64, true).expect("out1");
            let (out2, out2_ptr) = host.mapped_buffer(64, true).expect("out2");
            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(vec![quiet_copy(host, 0x5151_0001, &out1)], vec![]);
            assert!(host.attach_signal(f1, 1, false));
            let in_air = flights_in_air(host) == 1;
            let before = SYNCED_EARLY[0].load(Ordering::Relaxed);
            // The next one lands it itself (the pause holds only the
            // landing thread), after syncing the heaps.
            host.execute_flight1(vec![quiet_copy(host, 0x5151_0002, &out2)], vec![]);
            assert!(host.attach_signal(f2, 1, false));
            let synced = SYNCED_EARLY[0].load(Ordering::Relaxed) > before;
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            assert_eq!((crate::fence::value(f1), crate::fence::value(f2)), (1, 1));
            // SAFETY: both flights have landed.
            unsafe {
                assert_eq!(out1_ptr.cast::<u32>().read_volatile(), 0x5151_0001);
                assert_eq!(out2_ptr.cast::<u32>().read_volatile(), 0x5151_0002);
            }
            in_air && synced
        });
        TEST_SYNC_EARLY.with(|c| c.set(None));
    }

    /// `TARPON_LAZY_ALIAS`: the lazy footprint answers every query as the
    /// expanded one does, for the writes themselves, held ranges, and the
    /// textures' two hops (`TextureSpans`).
    #[test]
    fn lazy_footprint_answers_as_the_expanded_one() {
        let page = crate::watch::PAGE;
        let (a, b, c) = (
            crate::watch::tests::pool(24),
            crate::watch::tests::pool(24),
            crate::watch::tests::pool(24),
        );
        // a[i] shows b[i] for i < 12, b[i] shows c[i] for 6 <= i < 18.
        for i in 0..12 {
            crate::watch::title_memory_aliased(a + i * page, &[b + i * page]);
        }
        for i in 6..18 {
            crate::watch::title_memory_aliased(b + i * page, &[c + i * page]);
        }
        let mut seed = 0x51ed_270b_a5f1_9d33u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let bases = [a, b, c];
        let (mut met, mut missed) = (0, 0);
        for _ in 0..300 {
            let mut w = Writes::default();
            for _ in 0..1 + next(3) {
                let at = bases[next(3)] + next(24) * page + next(page);
                w.span(at, at + 1 + next(3 * page));
            }
            let (mut expanded, mut lazy) = (w.behind_with(false), w.behind_with(true));
            if next(3) == 0 {
                let at = bases[next(3)] + next(24) * page + next(page);
                let held = (at, at + 1 + next(2 * page));
                expanded.hold(held.0, held.1);
                lazy.hold(held.0, held.1);
            }
            let (tex_expanded, tex_lazy) = (expanded.texture_spans(), lazy.texture_spans());
            for _ in 0..40 {
                let at = bases[next(3)] + next(24) * page + next(page);
                let to = at + 1 + next(2 * page);
                assert_eq!(
                    lazy.overlaps(at, to),
                    expanded.overlaps(at, to),
                    "overlaps {at:#x}..{to:#x}"
                );
                let want = tex_expanded.meets(at, to);
                assert_eq!(tex_lazy.meets(at, to), want, "texture {at:#x}..{to:#x}");
                if want { met += 1 } else { missed += 1 }
            }
        }
        assert!(
            met > 100 && missed > 100,
            "both answers must be seen: {met}/{missed}"
        );
    }

    #[test]
    fn writes_keep_declared_pages_bottom_of_pipe_bytes_and_whole_copies() {
        let page = crate::watch::PAGE;
        let mut w = Writes::default();
        w.declared(1, page + 8, page + 12);
        w.span(10 * page + 3, 10 * page + 5);
        w.whole(2, 20 * page, 21 * page);
        w.declared(1, 2 * page, 2 * page + 1);
        let w = w.behind();
        // Declared bytes count as their whole pages, joined where they meet.
        assert_eq!(w.spans[0], (page, 3 * page));
        assert!(w.overlaps(page, page + 1) && w.overlaps(3 * page - 1, 3 * page));
        assert!(!w.overlaps(0, page) && !w.overlaps(3 * page, 4 * page));
        // Bottom-of-pipe writes are their bytes only.
        assert!(w.overlaps(10 * page + 4, 10 * page + 100));
        assert!(!w.overlaps(10 * page, 10 * page + 3) && !w.overlaps(10 * page + 5, 11 * page));
        assert!(w.overlaps(20 * page + 77, 20 * page + 78));
        assert!(!w.overlaps(5, 5), "an empty range overlaps nothing");
        assert!(w.whole.contains(&2) && w.written.contains(&1) && !w.whole.contains(&1));
    }

    #[test]
    fn over_spans_finds_the_copies_over_each_span_as_over_does() {
        let page = crate::watch::PAGE;
        let (_, a, shadow_a) = title_page();
        let (_, b, shadow_b) = title_page();
        let (a, b) = (a as usize, b as usize);
        let key = |s: &Arc<crate::shadow::Shadow>| Arc::as_ptr(s) as usize;
        let mut spans = vec![(a + 8, a + 16), (b + page - 4, b + page + 4)];
        spans.sort_unstable();
        let found = crate::shadow::over_spans(&spans);
        for (copy, from, to) in &found {
            // The span reported is one the copy holds a byte of.
            assert!(spans.contains(&(*from, *to)));
            assert!(
                crate::shadow::over(*from, *to)
                    .iter()
                    .any(|c| key(c) == key(copy))
            );
        }
        // What `over` finds is what `over_spans` has to find.
        assert!(
            crate::shadow::over(a + 8, a + 16)
                .iter()
                .any(|c| key(c) == key(&shadow_a))
        );
        // Each copy is reported with the first of the spans it meets.
        let has = |s: &Arc<crate::shadow::Shadow>| found.iter().any(|(c, _, _)| key(c) == key(s));
        assert!(has(&shadow_a) && has(&shadow_b));
        // Memory no copy holds finds nothing.
        assert!(
            crate::shadow::over_spans(&[(page, page + 8)])
                .iter()
                .all(|(_, f, _)| *f != page)
        );
        assert!(crate::shadow::over_spans(&[]).is_empty());
    }

    /// 64 KiB of zeroed title memory on its own pages (never freed: see
    /// [`launches_behind_once`]), and its host copy.
    fn title_page() -> (*mut u8, u64, Arc<crate::shadow::Shadow>) {
        let page = crate::watch::PAGE;
        let layout = std::alloc::Layout::from_size_align(page, page).unwrap();
        // SAFETY: valid layout.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        let shadow = crate::shadow::find(ptr as u64, page as u64).expect("shadow");
        (ptr, ptr as u64, shadow)
    }

    /// A list whose shader-like copy writes `value` into the first word of
    /// `shadow`'s copy of `at`, declared as a GPU write (it goes back).
    fn writes_back(
        host: &Host,
        shadow: &Arc<crate::shadow::Shadow>,
        at: u64,
        value: u32,
    ) -> Arc<HostList> {
        let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
        // SAFETY: mapped 64-byte upload buffer.
        unsafe { src_ptr.cast::<u32>().write_volatile(value) };
        let seg = Arc::new(host.new_list().expect("host list"));
        seg.copy_buffer(&shadow.buffer, shadow.offset(at), &src, 0, 4);
        seg.keep(&src);
        shadow.gpu_writes(&seg, at, 4, false);
        seg.close();
        seg
    }

    /// A list refreshing the first 64 bytes of `shadow`'s copy of `at` and
    /// copying its first word into `out`.
    fn reads(
        host: &Host,
        shadow: &Arc<crate::shadow::Shadow>,
        at: u64,
        out: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    ) -> Arc<HostList> {
        let seg = Arc::new(host.new_list().expect("host list"));
        shadow.refresh(&seg, at, 64);
        seg.copy_buffer(out, 0, &shadow.buffer, shadow.offset(at), 4);
        seg.keep(out);
        seg.close();
        seg
    }

    #[test]
    fn sampled_texture_sees_previous_submission_in_sync_mode() {
        texture_upload_dependency(false, TextureMemory::Same);
    }

    #[test]
    fn sampled_texture_sees_previous_submission_with_prep_ranges() {
        texture_upload_dependency(true, TextureMemory::Same);
    }

    #[test]
    fn sampled_texture_sees_previous_submission_through_an_alias_with_prep_ranges() {
        texture_upload_dependency(true, TextureMemory::Alias);
    }

    #[test]
    fn sampled_disjoint_texture_upload_keeps_prep_ranges_overlap() {
        texture_upload_dependency(true, TextureMemory::Disjoint);
    }

    #[test]
    fn bindless_texture_sees_previous_submission_with_prep_ranges() {
        bindless_texture_upload_dependency(TextureMemory::Same, true);
        bindless_texture_upload_dependency(TextureMemory::Same, false);
    }

    #[test]
    fn bindless_texture_sees_previous_submission_through_an_alias_with_prep_ranges() {
        bindless_texture_upload_dependency(TextureMemory::Alias, true);
        bindless_texture_upload_dependency(TextureMemory::Alias, false);
    }

    #[test]
    fn bindless_disjoint_texture_upload_keeps_prep_ranges_overlap() {
        bindless_texture_upload_dependency(TextureMemory::Disjoint, true);
        bindless_texture_upload_dependency(TextureMemory::Disjoint, false);
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum TextureMemory {
        Same,
        Alias,
        Disjoint,
    }

    fn texture_upload_dependency(prep_ranges: bool, memory: TextureMemory) {
        let Some(host) = host() else {
            assert!(
                std::env::var_os("TARPON_REQUIRE_GPU_TESTS").is_none(),
                "D3D12 device required for texture dependency readback"
            );
            eprintln!("skipped: no D3D12 device for texture dependency readback");
            return;
        };
        let _mode = if prep_ranges {
            ModeGuard::with_prep_ranges()
        } else {
            ModeGuard::new(false, false)
        };
        until_taken(|| texture_upload_dependency_once(host, prep_ranges, memory));
    }

    fn texture_upload_dependency_once(
        host: &Host,
        prep_ranges: bool,
        memory: TextureMemory,
    ) -> bool {
        use crate::compute::{Param, srv};
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, ID3D12DescriptorHeap,
        };
        use windows::core::s;

        let (write_address, texture_address, shadow) = match memory {
            TextureMemory::Alias => {
                let (a, b) = crate::watch::tests::twin_views(1);
                (
                    a,
                    b,
                    crate::shadow::find(a as u64, crate::watch::PAGE as u64).unwrap(),
                )
            }
            TextureMemory::Same => {
                let (page, address, shadow) = title_page();
                (page as usize, address as usize, shadow)
            }
            TextureMemory::Disjoint => {
                let (page, _, shadow) = title_page();
                let (texture_page, _, _) = title_page();
                (page as usize, texture_page as usize, shadow)
            }
        };
        const OLD: u32 = 0x1234_5678;
        const NEW: u32 = 0xb89a_5522;
        // SAFETY: the first dword of a new allocation in this test.
        unsafe { (texture_address as *mut u32).write(OLD) };

        let words = [3u32, 0, 0, 0, 4, 0, 4, 1 | 1 << 16, 42, 1, 0, 0x100, 0, 0];
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let null = std::ptr::null();
        let mut texture = null;
        assert_eq!(
            crate::resource::create_at_address(
                null,
                texture_address as u64,
                words.as_ptr().cast(),
                0,
                null.cast(),
                &iid,
                &mut texture,
            ),
            S_OK
        );
        let native_texture =
            crate::resource::host_resource(texture).expect("title texture host resource");
        let (out, mapped) = host.shared_buffer(4).expect("texture shader output");
        let (root, pso) = crate::compute::pipeline(
            r#"
Texture2D<uint> source : register(t0);
RWByteAddressBuffer output : register(u0);
[numthreads(1, 1, 1)]
void main() {
    output.Store(0, source.Load(int3(0, 0, 0)));
}
"#,
            s!("sample_title_texture"),
            0,
            &[Param::Table(&[srv(0, 1)]), Param::Uav { register: 0 }],
        )
        .unwrap();
        // SAFETY: a shader-visible heap with one SRV for the live texture.
        let heap: ID3D12DescriptorHeap = unsafe {
            let heap: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap();
            host.device.CreateShaderResourceView(
                &native_texture,
                None,
                heap.GetCPUDescriptorHandleForHeapStart(),
            );
            heap
        };

        let (alloc_n, writer) = make_title_list();
        let (alloc_next, reader) = make_title_list();
        let q = crate::queue::create_direct_for_test();
        let writer_host = crate::list::host_list(writer).unwrap();
        let reader_host = crate::list::host_list(reader).unwrap();
        let (upload, upload_ptr) = host.upload_buffer(4).expect("write source");
        // SAFETY: a live upload allocation, buffer, and shader-visible heap.
        let (out_va, heap_start) = unsafe {
            upload_ptr.cast::<u32>().write(NEW);
            (
                out.GetGPUVirtualAddress(),
                heap.GetGPUDescriptorHandleForHeapStart(),
            )
        };
        writer_host.copy_buffer(
            &shadow.buffer,
            shadow.offset(write_address as u64),
            &upload,
            0,
            4,
        );
        reader_host.set_descriptor_heaps(&[&heap]);
        reader_host.set_compute_root_signature(&root);
        reader_host.set_compute_descriptor_table(0, &heap_start);
        reader_host.set_compute_uav(1, out_va);
        reader_host.set_pipeline_state(&pso);
        reader_host.dispatch(1, 1, 1);
        shadow.gpu_writes(writer_host, write_address as u64, 4, false);
        crate::texture::upload(reader_host, texture, &native_texture);

        // Leave flight N unlanded until N+1 is prepared or waits for it.
        // The host itself can still land N synchronously when it needs to.
        TEST_PAUSE_LANDING.store(prep_ranges, Ordering::Release);
        close_title_list(writer);
        close_title_list(reader);
        queue_execute(q, &[writer]);
        let by_ranges = BEHIND_BY_RANGES.load(Ordering::Relaxed);
        let before = ahead_counts();
        queue_execute(q, &[reader]);
        let behind = BEHIND_BY_RANGES.load(Ordering::Relaxed) > by_ranges;
        let launched_behind = ahead_counts()[1] > before[1];
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        crate::queue::drain_submit(crate::queue::Why::Present);
        // SAFETY: both lists have completed, including the GPU write's copy-back.
        let sampled = unsafe { mapped.cast::<u32>().read() };
        // SAFETY: this dword belongs to the writer's allocation.
        let title_word = unsafe { (write_address as *const u32).read() };
        for object in [writer, reader, alloc_n, alloc_next, q, texture] {
            crate::object::release_ref(object);
        }
        assert_eq!(title_word, NEW, "submission N copied its write back");
        let expected = if memory == TextureMemory::Disjoint {
            OLD
        } else {
            NEW
        };
        assert_eq!(sampled, expected, "submission N+1 sampled the wrong texel");
        !prep_ranges || (behind && (memory != TextureMemory::Disjoint || launched_behind))
    }

    fn bindless_texture_upload_dependency(memory: TextureMemory, cached_walk: bool) {
        let Some(host) = host() else {
            assert!(
                std::env::var_os("TARPON_REQUIRE_GPU_TESTS").is_none(),
                "D3D12 device required for bindless texture dependency readback"
            );
            eprintln!("skipped: no D3D12 device for bindless texture dependency readback");
            return;
        };
        // The mode lock first, as every other test takes them (with the
        // heap worker's lock first, this deadlocked against
        // `flight1_uploads_releases_heap_worker_drain_after_fence`).
        let _mode = ModeGuard::with_prep_ranges();
        let _worker = crate::heap_worker::serial();
        until_taken(|| bindless_texture_upload_dependency_once(host, memory, cached_walk));
    }

    fn bindless_texture_upload_dependency_once(
        host: &Host,
        memory: TextureMemory,
        cached_walk: bool,
    ) -> bool {
        use crate::compute::{Param, srv};
        use windows::core::s;

        let (write_address, texture_address, shadow) = match memory {
            TextureMemory::Alias => {
                let (a, b) = crate::watch::tests::twin_views(1);
                (
                    a,
                    b,
                    crate::shadow::find(a as u64, crate::watch::PAGE as u64).unwrap(),
                )
            }
            TextureMemory::Same => {
                let (page, address, shadow) = title_page();
                (page as usize, address as usize, shadow)
            }
            TextureMemory::Disjoint => {
                let (page, _, shadow) = title_page();
                let (texture_page, _, _) = title_page();
                (page as usize, texture_page as usize, shadow)
            }
        };
        const OLD: u32 = 0x1234_5678;
        const NEW: u32 = 0xb89a_5522;
        const DISJOINT_DIRTY: u32 = 0x55aa_33cc;
        // SAFETY: the first dword of a new allocation in this test.
        unsafe { (texture_address as *mut u32).write(OLD) };

        let words = [3u32, 0, 0, 0, 4, 0, 4, 1 | 1 << 16, 42, 1, 0, 0x100, 0, 0];
        let res_iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let heap_iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        let null = std::ptr::null();
        let mut texture = null;
        assert_eq!(
            crate::resource::create_at_address(
                null,
                texture_address as u64,
                words.as_ptr().cast(),
                0,
                null.cast(),
                &res_iid,
                &mut texture,
            ),
            S_OK
        );
        // Make the texture's host copy and bind it through a title shader-visible
        // descriptor heap so `Viewed` tracks it as a bindless heap texture.
        let _native_texture =
            crate::resource::host_resource(texture).expect("title texture host resource");
        let heap_desc: [u32; 8] = [0, 4, 1, 0, 0, 0, 0, 0];
        let mut title_heap_obj = null;
        assert_eq!(
            crate::descriptor::create_heap(
                null,
                heap_desc.as_ptr().cast(),
                &heap_iid,
                &mut title_heap_obj,
            ),
            S_OK
        );
        let title_heap = crate::descriptor::heap(title_heap_obj);
        crate::descriptor::create_srv(null, texture, std::ptr::null(), title_heap.start);
        let heap_host = title_heap.host().expect("a host view heap");
        heap_host.viewed.cache_walk(cached_walk);

        let (out, mapped) = host.shared_buffer(4).expect("texture shader output");
        let (root, pso) = crate::compute::pipeline(
            r#"
Texture2D<uint> source : register(t0);
RWByteAddressBuffer output : register(u0);
[numthreads(1, 1, 1)]
void main() {
    output.Store(0, source.Load(int3(0, 0, 0)));
}
"#,
            s!("sample_bindless_title_texture"),
            0,
            &[Param::Table(&[srv(0, 1)]), Param::Uav { register: 0 }],
        )
        .unwrap();
        // SAFETY: live shared output buffer.
        let out_va = unsafe { out.GetGPUVirtualAddress() };

        let q = crate::queue::create_direct_for_test();
        // Warmup submission: upload `OLD` once through the bindless heap so its
        // clean tracker is clean before flight N runs. This proves `before_texture_uploads`
        // inspects currently-clean bindless sources rather than skipping them.
        let (alloc_warm, warmup) = make_title_list();
        let warm_host = crate::list::host_list(warmup).unwrap();
        warm_host.set_descriptor_heaps(&[&heap_host.heap]);
        warm_host.set_compute_root_signature(&root);
        warm_host.set_compute_descriptor_table(0, &heap_host.gpu(0));
        warm_host.set_compute_uav(1, out_va);
        warm_host.set_pipeline_state(&pso);
        warm_host.dispatch(1, 1, 1);
        warm_host.defer_heap(&heap_host.viewed);
        close_title_list(warmup);
        queue_execute(q, &[warmup]);
        crate::queue::drain_submit(crate::queue::Why::Present);
        assert_eq!(
            // SAFETY: warmup completed.
            unsafe { mapped.cast::<u32>().read() },
            OLD,
            "warmup sampled OLD"
        );

        let (alloc_n, writer) = make_title_list();
        let (alloc_next, reader) = make_title_list();
        let writer_host = crate::list::host_list(writer).unwrap();
        let reader_host = crate::list::host_list(reader).unwrap();
        let (upload, upload_ptr) = host.upload_buffer(4).expect("write source");
        // SAFETY: a live upload allocation.
        unsafe { upload_ptr.cast::<u32>().write(NEW) };
        writer_host.copy_buffer(
            &shadow.buffer,
            shadow.offset(write_address as u64),
            &upload,
            0,
            4,
        );
        shadow.gpu_writes(writer_host, write_address as u64, 4, false);

        reader_host.set_descriptor_heaps(&[&heap_host.heap]);
        reader_host.set_compute_root_signature(&root);
        reader_host.set_compute_descriptor_table(0, &heap_host.gpu(0));
        reader_host.set_compute_uav(1, out_va);
        reader_host.set_pipeline_state(&pso);
        reader_host.dispatch(1, 1, 1);
        reader_host.defer_heap(&heap_host.viewed);

        // For the disjoint case, also dirty the disjoint texture on the CPU so
        // the test verifies live bindless texture uploads still run while flight N
        // remains in flight.
        if memory == TextureMemory::Disjoint {
            // SAFETY: disjoint title allocation owned by this test.
            unsafe { (texture_address as *mut u32).write(DISJOINT_DIRTY) };
        }

        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        close_title_list(writer);
        close_title_list(reader);
        queue_execute(q, &[writer]);
        let by_ranges = BEHIND_BY_RANGES.load(Ordering::Relaxed);
        let before = ahead_counts();
        queue_execute(q, &[reader]);
        let behind = BEHIND_BY_RANGES.load(Ordering::Relaxed) > by_ranges;
        let launched_behind = ahead_counts()[1] > before[1];
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        crate::queue::drain_submit(crate::queue::Why::Present);

        // SAFETY: both lists have completed, including the GPU write's copy-back.
        let sampled = unsafe { mapped.cast::<u32>().read() };
        // SAFETY: this dword belongs to the writer's allocation.
        let title_word = unsafe { (write_address as *const u32).read() };
        for object in [
            warmup,
            alloc_warm,
            writer,
            reader,
            alloc_n,
            alloc_next,
            q,
            title_heap_obj,
            texture,
        ] {
            crate::object::release_ref(object);
        }
        assert_eq!(title_word, NEW, "submission N copied its write back");
        let expected = if memory == TextureMemory::Disjoint {
            DISJOINT_DIRTY
        } else {
            NEW
        };
        assert_eq!(
            sampled, expected,
            "submission N+1 sampled the wrong bindless texel (cached_walk={cached_walk})"
        );
        behind && (memory != TextureMemory::Disjoint || launched_behind)
    }

    /// With `TARPON_PREP_AHEAD=ranges`, a submission behind a flight whose
    /// shaders write other memory (which goes back when it lands) is
    /// prepared and launched while that one is in the air: two in flight.
    /// Its refresh reads what the title wrote, and the first one's write
    /// goes back.
    #[test]
    fn prep_ranges_launches_behind_a_flight_writing_other_memory() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        until_taken(|| ranges_behind_once(host));
    }

    fn ranges_behind_once(host: &Host) -> bool {
        crate::resource::evict_unused();
        let (a_ptr, a, a_copy) = title_page();
        let (b_ptr, b, b_copy) = title_page();
        let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
        let before = ahead_counts();
        let by_ranges = BEHIND_BY_RANGES.load(Ordering::Relaxed);

        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        let seg1 = writes_back(host, &a_copy, a, 0xCAFE_BABE);
        assert!(!seg1.quiet_at_landing());
        host.execute_flight1(vec![seg1], vec![]);
        // The title writes the other memory while the flight is in the air.
        // SAFETY: valid title memory.
        unsafe { b_ptr.cast::<u32>().write_volatile(0x2222_0002) };
        host.execute_flight1(vec![reads(host, &b_copy, b, &out)], vec![]);
        let after = ahead_counts();
        let taken = after[0] - before[0] == 1
            && after[1] - before[1] == 1
            && BEHIND_BY_RANGES.load(Ordering::Relaxed) > by_ranges
            && flights_in_air(host) == 2;

        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
        // SAFETY: both flights have landed.
        unsafe {
            assert_eq!(
                a_ptr.cast::<u32>().read_volatile(),
                0xCAFE_BABE,
                "the GPU's write went back"
            );
            assert_eq!(
                out_ptr.cast::<u32>().read_volatile(),
                0x2222_0002,
                "the refresh read the title's write"
            );
        }
        taken
    }

    /// The hazard the range rule must not cross: a submission refreshing
    /// bytes the flight in the air writes. That flight lands first (in the
    /// middle of the preparation), so the refresh does not put the title's
    /// older bytes over the GPU's write: both the title and the newer
    /// flight see it.
    #[test]
    fn prep_ranges_lands_before_refreshing_what_the_flight_writes() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        until_taken(|| ranges_overlap_once(host));
    }

    fn ranges_overlap_once(host: &Host) -> bool {
        crate::resource::evict_unused();
        let (a_ptr, a, a_copy) = title_page();
        let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
        let before = ahead_counts();
        let overlap = 2 + Early::Overlap as usize;

        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        host.execute_flight1(vec![writes_back(host, &a_copy, a, 0xCAFE_BABE)], vec![]);
        // The title writes beside what the GPU writes: the copy needs a
        // refresh, which covers the GPU's word too.
        // SAFETY: valid title memory.
        unsafe { a_ptr.add(32).cast::<u32>().write_volatile(0x3333_0003) };
        host.execute_flight1(vec![reads(host, &a_copy, a, &out)], vec![]);
        let after = ahead_counts();
        let taken = after[0] - before[0] == 1 && after[overlap] - before[overlap] == 1;
        assert_eq!(
            after[1], before[1],
            "launched behind a flight writing what it refreshed"
        );

        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
        // SAFETY: both flights have landed.
        unsafe {
            assert_eq!(
                a_ptr.cast::<u32>().read_volatile(),
                0xCAFE_BABE,
                "the GPU's write went back"
            );
            assert_eq!(
                out_ptr.cast::<u32>().read_volatile(),
                0xCAFE_BABE,
                "the refresh overwrote it"
            );
            assert_eq!(a_ptr.add(32).cast::<u32>().read_volatile(), 0x3333_0003);
        }
        taken
    }

    /// A submission whose shaders mark their writes is prepared behind a
    /// quiet flight, but that flight lands before it launches: its landing
    /// takes the write marks, which would be the new one's.
    #[test]
    fn prep_ahead_lands_before_launching_a_flight_that_marks_writes() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ahead(true, false, true);
        until_taken(|| marks_once(host));
    }

    fn marks_once(host: &Host) -> bool {
        crate::resource::evict_unused();
        let (out1, _) = host.mapped_buffer(64, true).expect("out1");
        let (out2, out2_ptr) = host.mapped_buffer(64, true).expect("out2");
        let before = ahead_counts();

        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        host.execute_flight1(vec![quiet_copy(host, 1, &out1)], vec![]);
        let seg2 = quiet_copy(host, 0x3333_0003, &out2);
        seg2.note_unknown_gpu_write();
        assert!(seg2.marks_writes() && !seg2.quiet_at_landing());
        host.execute_flight1(vec![seg2], vec![]);
        let after = ahead_counts();
        let early = |e: Early| after[2 + e as usize] - before[2 + e as usize];
        assert_eq!(
            after[1], before[1],
            "launched while the first was in the air"
        );
        let taken = after[0] - before[0] == 1 && early(Early::Marks) == 1;

        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
        assert_eq!(
            // SAFETY: the flights have landed.
            unsafe { out2_ptr.cast::<u32>().read_volatile() },
            0x3333_0003
        );
        taken
    }

    /// A title copy in a submission is done on the CPU while it is
    /// prepared, which on the console runs on the GPU after the work before
    /// it: prepared behind a flight, the submission lands it first.
    #[test]
    fn prep_ahead_lands_before_a_title_copy() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ahead(true, false, true);
        until_taken(|| title_copy_once(host));
    }

    fn title_copy_once(host: &Host) -> bool {
        crate::resource::evict_unused();
        let (out1, _) = host.mapped_buffer(64, true).expect("out1");
        let from = [0x5eed_u64; 4];
        let mut to = [0u64; 4];
        let before = ahead_counts();

        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        host.execute_flight1(vec![quiet_copy(host, 1, &out1)], vec![]);
        let seg2 = Arc::new(host.new_list().expect("seg2"));
        seg2.defer_copy(to.as_mut_ptr().cast(), from.as_ptr().cast(), 32);
        seg2.close();
        host.execute_flight1(vec![seg2], vec![]);
        let after = ahead_counts();
        let early = |e: Early| after[2 + e as usize] - before[2 + e as usize];
        assert_eq!(
            after[1], before[1],
            "launched behind the flight with a title copy"
        );
        let taken = after[0] - before[0] == 1 && early(Early::TitleCopy) == 1;

        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
        assert_eq!(to, from);
        taken
    }

    #[test]
    fn overlaps_finds_shared_bytes_only() {
        let a = [(100, 10), (0, 10)];
        assert!(!overlaps(&mut a.clone(), &mut [(10, 90), (110, 5)]));
        assert!(overlaps(&mut a.clone(), &mut [(109, 1)]));
        assert!(!overlaps(&mut [(5, 0)], &mut [(0, 10)]), "an empty range");
    }

    /// The probe, behind a flight whose shaders write a declared range of
    /// one host copy: a preparation refreshing another copy could have gone
    /// ahead by ranges; one refreshing that range could not.
    #[test]
    fn prep_ahead_probe_counts_overlapping_and_disjoint_refreshes() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ahead(true, false, true);
        let layout = std::alloc::Layout::from_size_align(1 << 16, 1 << 16).unwrap();
        // SAFETY: valid layouts; freed at the end.
        let (a_ptr, b_ptr) = unsafe {
            (
                std::alloc::alloc_zeroed(layout),
                std::alloc::alloc_zeroed(layout),
            )
        };
        let (a, b) = (a_ptr as u64, b_ptr as u64);
        let (sa, sb) = (
            crate::shadow::find(a, 4096).expect("a"),
            crate::shadow::find(b, 4096).expect("b"),
        );
        let (src, _) = host.upload_buffer(64).expect("upload buffer");
        let slot = |s: Probe| s as usize;
        // One round: a flight writing `a`, then one refreshing `refreshed`
        // after the title wrote it.
        let round = |refreshed: u64, shadow: &Arc<crate::shadow::Shadow>| {
            let seg1 = Arc::new(host.new_list().expect("seg1"));
            seg1.copy_buffer(&sa.buffer, sa.offset(a), &src, 0, 4);
            seg1.keep(&src);
            sa.gpu_writes(&seg1, a, 4, false);
            seg1.close();
            host.execute_flight1(vec![seg1], vec![]);
            // SAFETY: the title's buffer.
            unsafe { (refreshed as *mut u32).add(16).write_volatile(0x77) };
            let seg2 = Arc::new(host.new_list().expect("seg2"));
            shadow.refresh(&seg2, refreshed, 256);
            seg2.close();
            let before = probe_counts();
            host.execute_flight1(vec![seg2], vec![]);
            host.finish_flight_now();
            let after = probe_counts();
            [
                Probe::Behind,
                Probe::RangesOnly,
                Probe::CleanKnown,
                Probe::Ceiling,
            ]
            .map(|p| after[slot(p)] - before[slot(p)])
        };
        // Another test's flight landing between the two (the last landed is
        // the process's) leaves a round uncompared: it runs again.
        let compared = |refreshed: u64, shadow: &Arc<crate::shadow::Shadow>| {
            (0..20)
                .map(|_| round(refreshed, shadow))
                .find(|counts| counts[0] == 1)
                .expect("another test's flight landed between the two every time")
        };
        let [_, ranges, clean, ceiling] = compared(b, &sb);
        assert_eq!(
            ranges, 1,
            "compared behind a flight with declared writes only"
        );
        assert_eq!((clean, ceiling), (1, 1), "another copy: could go ahead");
        let [_, _, clean, ceiling] = compared(a, &sa);
        assert_eq!((clean, ceiling), (0, 0), "the range it wrote: could not");
        drop((sa, sb));
        // SAFETY: the flights have landed.
        unsafe {
            std::alloc::dealloc(a_ptr, layout);
            std::alloc::dealloc(b_ptr, layout);
        }
    }

    /// The fence [`recording_mapper`] reads, and what it saw: each mapping's
    /// destination and the fence's value then.
    static MAPPING_FENCE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static MAPPED: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());

    mod direct_mapping_tests;
    mod held_tests;
    mod late_fence_tests;
    mod mapping_tests;
    mod present_tests;
    mod pump_tests;
    mod split_tests;

    fn recording_mapper(to: u64, from: u64, len: u64) -> bool {
        let fence = MAPPING_FENCE.load(Ordering::Acquire) as This;
        if let Some(mapped) = mapping_tests::remap(to, from, len, fence) {
            return mapped;
        }
        MAPPED
            .lock()
            .unwrap()
            .push((to, crate::fence::value(fence)));
        true
    }

    /// Under `TARPON_ASYNC_SUBMIT=1` a page mapping batch behind work its
    /// queue holds does not wait for it: the title's call returns at once,
    /// and the batch is mapped once the work before it ran (its fence, 1,
    /// moved) and before the work after it (fence 2) did.
    #[test]
    fn async_submit_queues_page_mappings_in_their_queues_order() {
        let Some(_) = host() else {
            return;
        };
        let _mode = ModeGuard::new(true, true);
        const GREATER_EQUAL: u32 = 7;
        const UNMAPPED: u32 = 2;
        // No other test of this crate sets a mapper.
        crate::resource::use_page_mapper(recording_mapper);

        let (q, f) = make_queue_and_fence();
        MAPPING_FENCE.store(f as usize, Ordering::Release);
        MAPPED.lock().unwrap().clear();
        let (_alloc_a, la) = make_title_list();
        let (_alloc_b, lb) = make_title_list();
        let flag = Box::new(std::sync::atomic::AtomicU64::new(0));
        let flag_addr = std::ptr::from_ref(&*flag) as u64;

        crate::list::wait64(la, flag_addr, GREATER_EQUAL, 1, 0);
        close_title_list(la);
        queue_execute(q, &[la]);
        queue_signal(q, f, 1);
        let destination = 0x7_1234_0000;
        assert_eq!(
            crate::queue::map_pages_for_test(q, destination, UNMAPPED, 0, 1, 0),
            S_OK
        );
        assert!(
            MAPPED.lock().unwrap().is_empty(),
            "mapped ahead of the work its queue holds"
        );
        close_title_list(lb);
        queue_execute(q, &[lb]);
        queue_signal(q, f, 2);

        flag.store(1, Ordering::Release);
        assert!(
            wait_fence(f, 2, Duration::from_secs(5)),
            "the queue's work did not run"
        );
        assert_eq!(*MAPPED.lock().unwrap(), [(destination, 1)]);
    }

    /// Under `TARPON_ASYNC_SUBMIT=1` + `TARPON_FLIGHT1=1`, submits
    /// multiple lists with immediate title `Reset` (exercising `list::restart`
    /// early-reset splitting), interleaved `Signal`s, and `drain_submit`
    /// (as called by `PresentX`), verifying strict FIFO completion order.
    #[test]
    fn async_submit_drains_cleanly_at_present_and_preserves_order() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::new(true, true);

        let (q, f) = make_queue_and_fence();
        let (alloc, list) = make_title_list();

        let mut words = [0u64; 6];
        for (i, slot_word) in words.iter_mut().enumerate() {
            if i > 0 {
                reset_title_list(list, alloc);
            }
            let seg = crate::list::host_list(list).expect("host list");
            let val = (i as u64 + 1) * 100;
            seg.defer_write((slot_word as *mut u64).cast(), Written::Value(val), 8);
            close_title_list(list);
            queue_execute(q, &[list]);
            queue_signal(q, f, i as u64 + 1);
        }

        // Simulates PresentX draining `tarpon-submit` + any active flight.
        crate::queue::drain_submit(crate::queue::Why::Present);

        assert_eq!(crate::fence::value(f), 6);
        assert!(!host.has_in_flight());
        for (i, &w) in words.iter().enumerate() {
            assert_eq!(w, (i as u64 + 1) * 100, "submission {i} BoP mismatch");
        }
    }

    #[test]
    fn async_compute_queue_executes_concurrently_while_direct_queue_is_gated() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        crate::host::with_async_compute(true, || {
            // The repair's switch is on for this test whatever the suite's
            // direct-memory spans left `direct::active()` at: the async
            // flight flies on the second host queue either way (D7 step 1),
            // and without it the flight would stay on the host queue behind
            // the gate once any test's span has started the arena.
            crate::host::with_async_compute_direct(true, || {
                let (out_a, out_a_ptr) = host.mapped_buffer(64, true).expect("out_a");
                let (out_b, out_b_ptr) = host.mapped_buffer(64, true).expect("out_b");

                // Our D3D12 with `TARPON_ASYNC_QUEUE=1`: the async host queue
                // is a compute queue on a Metal queue of its own, and the direct
                // queue is held on the GPU for a gate the async queue signalled
                // first. Without the switch our D3D12 runs both host queues on
                // one Metal queue and holds neither.
                let held = crate::host::gpu_copies::async_queue();
                let mut gate = if held {
                    Gate::hold_after(host, host.async_queue().as_ref())
                } else {
                    Gate::hold(host)
                };
                host.execute_flight1_on(
                    vec![quiet_copy(host, 0x1111_0001, &out_a)],
                    vec![],
                    false,
                    &[],
                );

                let async_before = host.async_submitted.load(Ordering::Acquire);
                host.execute_flight1_on(
                    vec![quiet_copy(host, 0x7777_0007, &out_b)],
                    vec![],
                    true,
                    &[],
                );
                let async_target = async_before + 1;
                let async_fence = host.async_fence().expect("async fence");

                let deadline = Instant::now() + Duration::from_secs(1);
                // SAFETY: plain fence completion query while Direct queue is gated.
                while unsafe { async_fence.GetCompletedValue() } < async_target
                    && Instant::now() < deadline
                {
                    std::thread::sleep(Duration::from_millis(2));
                }
                // SAFETY: plain fence completion query + readback after completion.
                let async_done_while_direct_gated =
                    unsafe { async_fence.GetCompletedValue() } >= async_target;
                assert!(
                    async_done_while_direct_gated,
                    "async compute queue must finish independently while direct queue is gated"
                );
                assert_eq!(
                    // SAFETY: async_target fence completed, so out_b is written.
                    unsafe { out_b_ptr.cast::<u32>().read_volatile() },
                    0x7777_0007
                );
                if held {
                    // SAFETY: a plain read of our mapped buffer.
                    let direct = unsafe { out_a_ptr.cast::<u32>().read_volatile() };
                    assert_ne!(
                        direct, 0x1111_0001,
                        "the direct queue's flight stays behind the gate while the async queue's runs"
                    );
                }
                eprintln!(
                    "async compute host queue ran beside the gated direct queue (held on our D3D12's first Metal queue: {held})"
                );

                gate.open();
                host.finish_flight_now();
                assert_eq!(
                    // SAFETY: both flights landed.
                    unsafe { out_a_ptr.cast::<u32>().read_volatile() },
                    0x1111_0001
                );
            });
        });
    }

    #[test]
    fn prep_ranges_overlaps_behind_flight_with_coalesced_barriers() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        until_taken(|| {
            crate::resource::evict_unused();
            let (a_ptr, a, a_copy) = title_page();
            let (b_ptr, b, b_copy) = title_page();
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let before = ahead_counts();
            let barriers_idx = 2 + Early::Barriers as usize;

            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(
                vec![writes_back(host, &a_copy, a, 0xCAFE_BABE)],
                vec![false],
            );
            // SAFETY: valid title memory.
            unsafe { b_ptr.cast::<u32>().write_volatile(0x4444_0004) };
            let seg2a = Arc::new(host.new_list().expect("list 2a"));
            seg2a.close();
            let seg2b = reads(host, &b_copy, b, &out);
            host.execute_flight1(vec![seg2a, seg2b], vec![false, true]);
            let after = ahead_counts();
            let taken = after[0] - before[0] == 1
                && after[1] - before[1] == 1
                && after[barriers_idx] == before[barriers_idx]
                && flights_in_air(host) == 2;

            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            // SAFETY: both flights have landed.
            unsafe {
                assert_eq!(a_ptr.cast::<u32>().read_volatile(), 0xCAFE_BABE);
                assert_eq!(out_ptr.cast::<u32>().read_volatile(), 0x4444_0004);
            }
            taken
        });
    }

    #[test]
    fn prep_ranges_flushes_safe_shadows_before_landing_on_conflict() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        until_taken(|| {
            crate::resource::evict_unused();
            let (a_ptr, a, a_copy) = title_page();
            let (b_ptr, b, b_copy) = title_page();
            let (out_a, out_a_ptr) = host.mapped_buffer(64, true).expect("out_a");
            let (out_b, out_b_ptr) = host.mapped_buffer(64, true).expect("out_b");
            let before = ahead_counts();
            let overlap = 2 + Early::Overlap as usize;

            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(vec![writes_back(host, &a_copy, a, 0xCAFE_BABE)], vec![]);
            // SAFETY: valid title memory.
            unsafe { b_ptr.cast::<u32>().write_volatile(0x5555_0005) };
            let seg = Arc::new(host.new_list().expect("list"));
            b_copy.refresh(&seg, b, 4);
            a_copy.refresh(&seg, a, 4);
            let copy = |dst: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
                        shadow: &crate::shadow::Shadow,
                        addr: u64| {
                seg.copy_buffer(dst, 0, &shadow.buffer, shadow.offset(addr), 4);
            };
            copy(&out_b, &b_copy, b);
            copy(&out_a, &a_copy, a);
            seg.close();
            host.execute_flight1(vec![seg], vec![]);

            let after = ahead_counts();
            let taken = after[0] - before[0] == 1 && after[overlap] - before[overlap] == 1;
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            // SAFETY: both flights have landed.
            unsafe {
                assert_eq!(a_ptr.cast::<u32>().read_volatile(), 0xCAFE_BABE);
                assert_eq!(out_a_ptr.cast::<u32>().read_volatile(), 0xCAFE_BABE);
                assert_eq!(out_b_ptr.cast::<u32>().read_volatile(), 0x5555_0005);
            }
            taken
        });
    }

    #[test]
    fn prep_ranges_overlaps_behind_flight_with_texture_uploads() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        until_taken(|| {
            crate::resource::evict_unused();
            let (a_ptr, a, a_copy) = title_page();
            let (b_ptr, b, b_copy) = title_page();
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let before = ahead_counts();

            let make_tex = || {
                let mut desc = [0u32; 14];
                desc[0] = 3; // 2D
                desc[4] = 4;
                desc[6] = 4;
                desc[7] = 1 | (1 << 16);
                desc[8] = 28; // R8G8B8A8_UNORM
                desc[9] = 1;
                desc[11] = 1; // linear
                let props = [1u32, 0, 0, 0, 0];
                let mut res = std::ptr::null();
                let iid = crate::object::guid(
                    0x696442be,
                    0xa72e,
                    0x4059,
                    [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
                );
                assert_eq!(
                    crate::resource::create_committed(
                        std::ptr::null(),
                        props.as_ptr().cast(),
                        0,
                        desc.as_ptr().cast(),
                        0,
                        std::ptr::null(),
                        &iid,
                        &mut res,
                    ),
                    crate::object::S_OK
                );
                let copy = crate::resource::host_copy(res).expect("host texture");
                (res, copy)
            };

            let (ra, ca) = make_tex();
            let (rb, cb) = make_tex();

            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            let seg1 = writes_back(host, &a_copy, a, 0xCAFE_BABE);
            crate::texture::upload(&seg1, ra, &ca.texture);
            host.execute_flight1(vec![seg1], vec![]);

            // SAFETY: valid title memory.
            unsafe { b_ptr.cast::<u32>().write_volatile(0x6666_0006) };
            let seg2 = reads(host, &b_copy, b, &out);
            crate::texture::upload(&seg2, rb, &cb.texture);
            host.execute_flight1(vec![seg2], vec![]);

            let after = ahead_counts();
            let taken =
                after[0] - before[0] == 1 && after[1] - before[1] == 1 && flights_in_air(host) == 2;

            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            // SAFETY: both flights have landed.
            unsafe {
                assert_eq!(a_ptr.cast::<u32>().read_volatile(), 0xCAFE_BABE);
                assert_eq!(out_ptr.cast::<u32>().read_volatile(), 0x6666_0006);
            }
            crate::object::release(ra);
            crate::object::release(rb);
            taken
        });
    }

    fn distinct_title_page(id: usize) -> (*mut u8, u64, Arc<crate::shadow::Shadow>) {
        let page = crate::watch::PAGE;
        let layout = std::alloc::Layout::from_size_align(page, page).unwrap();
        // SAFETY: valid layout.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        crate::shadow::register(id, ptr as u64, page as u64);
        let shadow = crate::shadow::find(ptr as u64, page as u64).expect("shadow");
        (ptr, ptr as u64, shadow)
    }

    #[test]
    fn deep_multi_flight_keeps_n_disjoint_submissions_in_air_and_lands_in_order() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        with_max_flights(8, || {
            until_taken(|| {
                crate::resource::evict_unused();
                let pages: Vec<_> = (0..9).map(|i| distinct_title_page(0x9100 + i)).collect();
                TEST_PAUSE_LANDING.store(true, Ordering::Release);
                for (i, &(_, addr, ref copy)) in pages.iter().take(8).enumerate() {
                    let nop = Arc::new(host.new_list().expect("nop"));
                    nop.close();
                    let wb = writes_back(host, copy, addr, 0xA000_0000 + i as u32);
                    host.execute_flight1(vec![nop, wb], vec![false, true]);
                }
                let at_eight = flights_in_air(host) == 8;

                let nop = Arc::new(host.new_list().expect("nop 9"));
                nop.close();
                let wb9 = writes_back(host, &pages[8].2, pages[8].1, 0xA000_0008);
                host.execute_flight1(vec![nop, wb9], vec![false, true]);
                let sliding_eight = flights_in_air(host) == 8;

                TEST_PAUSE_LANDING.store(false, Ordering::Release);
                host.finish_flight_now();
                for (i, &(ptr, addr, _)) in pages.iter().enumerate() {
                    let got = unsafe {
                        // SAFETY: all 9 flights have landed.
                        ptr.cast::<u32>().read_volatile()
                    };
                    assert_eq!(got, 0xA000_0000 + i as u32, "page {i} mismatch");
                    crate::shadow::unregister(0x9100 + i, addr);
                }
                at_eight && sliding_eight
            });
        });
    }

    #[test]
    fn deep_multi_flight_unions_writes_across_all_in_flight_submissions() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        with_max_flights(8, || {
            until_taken(|| {
                crate::resource::evict_unused();
                let (_pa, a, a_copy) = distinct_title_page(0x9200);
                let (_pb, b, b_copy) = distinct_title_page(0x9201);
                let (_pc, c, c_copy) = distinct_title_page(0x9202);
                let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
                let before = ahead_counts();
                let overlap = 2 + Early::Overlap as usize;

                TEST_PAUSE_LANDING.store(true, Ordering::Release);
                host.execute_flight1(vec![writes_back(host, &a_copy, a, 0x1111_1111)], vec![]);
                host.execute_flight1(vec![writes_back(host, &b_copy, b, 0x2222_2222)], vec![]);
                host.execute_flight1(vec![writes_back(host, &c_copy, c, 0x3333_3333)], vec![]);
                let three_in_air = flights_in_air(host) == 3;

                // Flight 4 reads middle Flight 2's page B: unioned AHEAD_OF
                // must catch it and land Flight 2 before refreshing B.
                host.execute_flight1(vec![reads(host, &b_copy, b, &out)], vec![]);
                let after = ahead_counts();
                let caught_overlap = after[overlap] - before[overlap] >= 1;

                TEST_PAUSE_LANDING.store(false, Ordering::Release);
                host.finish_flight_now();
                let got = unsafe {
                    // SAFETY: all flights have landed.
                    out_ptr.cast::<u32>().read_volatile()
                };
                assert_eq!(got, 0x2222_2222);
                crate::shadow::unregister(0x9200, a);
                crate::shadow::unregister(0x9201, b);
                crate::shadow::unregister(0x9202, c);
                three_in_air && caught_overlap
            });
        });
    }

    #[test]
    fn deep_multi_flight_reuses_slots_across_24_submissions_with_uploads_and_barriers() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        let make_tex = || {
            let mut desc = [0u32; 14];
            desc[0] = 3; // 2D
            desc[4] = 4;
            desc[6] = 4;
            desc[7] = 1 | (1 << 16);
            desc[8] = 28; // R8G8B8A8_UNORM
            desc[9] = 1;
            desc[11] = 1; // linear
            let props = [1u32, 0, 0, 0, 0];
            let mut res = std::ptr::null();
            let iid = crate::object::guid(
                0x696442be,
                0xa72e,
                0x4059,
                [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
            );
            assert_eq!(
                crate::resource::create_committed(
                    std::ptr::null(),
                    props.as_ptr().cast(),
                    0,
                    desc.as_ptr().cast(),
                    0,
                    std::ptr::null(),
                    &iid,
                    &mut res,
                ),
                crate::object::S_OK
            );
            let copy = crate::resource::host_copy(res).expect("host texture");
            (res, copy)
        };

        with_max_flights(8, || {
            crate::resource::evict_unused();
            let pages: Vec<_> = (0..24).map(|_| title_page()).collect();
            let texes: Vec<_> = (0..24).map(|_| make_tex()).collect();
            for i in 0..24 {
                let nop = Arc::new(host.new_list().expect("nop"));
                nop.close();
                let wb = writes_back(host, &pages[i].2, pages[i].1, 0x5500_0000 + i as u32);
                crate::texture::upload(&wb, texes[i].0, &texes[i].1.texture);
                host.execute_flight1(vec![nop, wb], vec![false, true]);
            }
            host.finish_flight_now();
            for (i, &(ptr, ..)) in pages.iter().enumerate() {
                let got = unsafe {
                    // SAFETY: all 24 flights have landed.
                    ptr.cast::<u32>().read_volatile()
                };
                assert_eq!(
                    got,
                    0x5500_0000 + i as u32,
                    "24-flight wraparound page {i} mismatch"
                );
            }
            for (res, _) in texes {
                crate::object::release(res);
            }
        });
    }

    #[test]
    #[ignore = "times deep multi-flight overlap on host GPU"]
    fn bench_deep_multi_flight_2_vs_16() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        let pages: Vec<_> = (0..32).map(|i| distinct_title_page(0x9300 + i)).collect();
        let run = |limit: usize| {
            with_max_flights(limit, || {
                host.finish_flight_now();
                let started = Instant::now();
                for (i, &(_, addr, ref copy)) in pages.iter().enumerate() {
                    let wb = writes_back(host, copy, addr, 0xBB00_0000 + i as u32);
                    std::thread::sleep(Duration::from_millis(1));
                    host.execute_flight1(vec![wb], vec![]);
                }
                host.finish_flight_now();
                started.elapsed()
            })
        };
        let d2 = run(2);
        let d16 = run(16);
        for (i, &(_, addr, _)) in pages.iter().enumerate() {
            crate::shadow::unregister(0x9300 + i, addr);
        }
        let speedup = d2.as_secs_f64() / d16.as_secs_f64();
        eprintln!(
            "bench_deep_multi_flight_2_vs_16 (32 submissions): max=2 {:.2} ms, max=16 {:.2} ms, speedup {speedup:.2}x",
            d2.as_secs_f64() * 1e3,
            d16.as_secs_f64() * 1e3,
        );
    }

    #[test]
    fn async_launch_waiters_wake_after_fence_and_seq_advance() {
        let base_enqueued = ENQUEUED_LAUNCHES.load(Ordering::Acquire);
        let base_launched_seq = LAUNCHED_COUNT.load(Ordering::Acquire);
        let orig_fence = LAUNCHED_FENCE.load(Ordering::Acquire);
        let target_fence = orig_fence + 10;

        ENQUEUED_LAUNCHES.store(base_enqueued + 1, Ordering::Release);
        let waiter = std::thread::spawn(move || {
            let mut g = LAUNCH_DONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            while LAUNCHED_FENCE.load(Ordering::Acquire) < target_fence
                || LAUNCHED_COUNT.load(Ordering::Acquire) <= base_enqueued
            {
                g = LAUNCH_DONE.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        });

        std::thread::sleep(Duration::from_millis(5));
        LAUNCHED_FENCE.fetch_max(target_fence, Ordering::AcqRel);
        LAUNCHED_COUNT.store(base_enqueued + 1, Ordering::Release);
        {
            let _g = LAUNCH_DONE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            LAUNCH_DONE.notify_all();
        }
        waiter.join().expect("launch waiter finished");

        ENQUEUED_LAUNCHES.store(base_enqueued, Ordering::Release);
        LAUNCHED_COUNT.store(base_launched_seq, Ordering::Release);
        LAUNCHED_FENCE.store(orig_fence, Ordering::Release);
    }

    /// `TARPON_SPEC_PREP=1` tests: a title page in write-tracked memory
    /// (taken by its copy, so clean until written), or in plain memory
    /// (never clean: its refreshes wait for the settle).
    fn spec_page(tracked: bool) -> (*mut u8, u64, Arc<crate::shadow::Shadow>) {
        if !tracked {
            return title_page();
        }
        let page = crate::watch::PAGE;
        let p = crate::watch::tests::pool(1);
        crate::shadow::register(p, p as u64, page as u64);
        let copy = crate::shadow::find(p as u64, page as u64).expect("a copy of tracked memory");
        copy.update(p, page);
        (p as *mut u8, p as u64, copy)
    }

    /// A list whose only effect is what its landing writes into title memory
    /// at `at`: work after it (as a texture read-back into a buffer does)
    /// or a bottom-of-pipe write.
    fn writes_at_landing(host: &Host, at: u64, value: u32, bottom_of_pipe: bool) -> Arc<HostList> {
        let seg = Arc::new(host.new_list().expect("host list"));
        if bottom_of_pipe {
            seg.defer_write(at as *mut u8, Written::Value(u64::from(value)), 4);
        } else {
            let at = at as usize;
            seg.defer_after(move || {
                let bytes = value.to_le_bytes();
                let _writing = crate::watch::writing(at, 4);
                crate::host::write_mapped(at as *mut u8, bytes.as_ptr(), 4);
            });
        }
        seg.close();
        seg
    }

    /// Behind a flight whose landing writes title memory at an address
    /// known only then, the next submission is prepared while it is in the
    /// air, launched once it landed, and reads what the landing wrote: the
    /// copy it refreshes is brought up to date at the settle (asked again
    /// if it was clean when first asked, refreshed only then if it is never
    /// clean). Needs the host GPU (Wine), as the other flight tests.
    fn spec_prep_reads_what_the_landing_wrote(tracked: bool, bottom_of_pipe: bool) {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_spec_prep();
        until_taken(|| {
            crate::resource::evict_unused();
            let (b_ptr, b, b_copy) = spec_page(tracked);
            let clean = b_copy.clean();
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let value = 0x7A7A_0001 + u32::from(tracked) + 2 * u32::from(bottom_of_pipe);
            let before = (ahead_counts(), crate::spec_prep::peek());

            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(
                vec![writes_at_landing(host, b, value, bottom_of_pipe)],
                vec![],
            );
            let in_air = flights_in_air(host) == 1;
            host.execute_flight1(vec![reads(host, &b_copy, b, &out)], vec![]);
            let after = (ahead_counts(), crate::spec_prep::peek());
            let spec = |c: crate::spec_prep::Count| after.1[c as usize] - before.1[c as usize];
            // Prepared behind it, and launched only once it landed.
            let taken = in_air
                && after.0[0] - before.0[0] == 1
                && after.0[1] == before.0[1]
                && spec(crate::spec_prep::Count::Prepared) == 1
                && (!tracked || !clean || spec(crate::spec_prep::Count::ReAsked) >= 1);
            assert!(
                flights_in_air(host) <= 1,
                "launched behind a flight with unknown writes"
            );

            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            // SAFETY: both flights have landed; valid title memory.
            unsafe {
                assert_eq!(
                    b_ptr.cast::<u32>().read_volatile(),
                    value,
                    "the landing's write"
                );
                assert_eq!(
                    out_ptr.cast::<u32>().read_volatile(),
                    value,
                    "the next submission saw it"
                );
            }
            if tracked {
                crate::shadow::unregister(b_ptr as usize, b);
            }
            taken
        });
    }

    #[test]
    fn spec_prep_reads_what_work_after_wrote_into_a_clean_copy() {
        spec_prep_reads_what_the_landing_wrote(true, false);
    }

    #[test]
    fn spec_prep_reads_what_work_after_wrote_into_a_copy_never_clean() {
        spec_prep_reads_what_the_landing_wrote(false, false);
    }

    #[test]
    fn spec_prep_reads_a_bottom_of_pipe_write_into_a_copy() {
        spec_prep_reads_what_the_landing_wrote(true, true);
    }

    /// `TARPON_SPEC_PREP=1`: behind a flight whose writes are known, a
    /// title copy that touches none of them runs while it is in the air; the
    /// copy's destination is held, so the next list's refresh of it lands
    /// the flight first and reads the copied bytes. A title copy into what
    /// the flight writes lands it first, and goes over the GPU's bytes, as
    /// in the normal order. Needs the host GPU (Wine).
    fn spec_prep_title_copy(into_what_it_writes: bool) {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_spec_prep();
        until_taken(|| {
            crate::resource::evict_unused();
            let (a_ptr, a, a_copy) = title_page();
            let (b_ptr, b, b_copy) = title_page();
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let from = [0x5EED_0001u32 + u32::from(into_what_it_writes); 4];
            let (dst_ptr, dst, dst_copy) = if into_what_it_writes {
                (a_ptr, a, &a_copy)
            } else {
                (b_ptr, b, &b_copy)
            };
            let before = (ahead_counts(), crate::spec_prep::peek());

            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(vec![writes_back(host, &a_copy, a, 0xCAFE_BABE)], vec![]);
            let in_air = flights_in_air(host) == 1;
            let copies = Arc::new(host.new_list().expect("copies"));
            copies.defer_copy(dst_ptr, from.as_ptr().cast(), 16);
            copies.close();
            host.execute_flight1(
                vec![copies, reads(host, dst_copy, dst, &out)],
                vec![false, false],
            );
            let after = (ahead_counts(), crate::spec_prep::peek());
            let spec = |c: crate::spec_prep::Count| after.1[c as usize] - before.1[c as usize];
            let early = |e: Early| after.0[2 + e as usize] - before.0[2 + e as usize];
            let taken = in_air
                && after.0[0] - before.0[0] == 1
                && if into_what_it_writes {
                    spec(crate::spec_prep::Count::CopiesLanded) == 1 && early(Early::TitleCopy) == 1
                } else {
                    spec(crate::spec_prep::Count::CopiesAhead) == 1 && early(Early::TitleCopy) == 0
                };

            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            // SAFETY: both flights have landed; valid title memory.
            unsafe {
                assert_eq!(
                    dst_ptr.cast::<u32>().read_volatile(),
                    from[0],
                    "the title copy's bytes"
                );
                assert_eq!(
                    out_ptr.cast::<u32>().read_volatile(),
                    from[0],
                    "the next list read them"
                );
                if !into_what_it_writes {
                    assert_eq!(
                        a_ptr.cast::<u32>().read_volatile(),
                        0xCAFE_BABE,
                        "the GPU's write went back"
                    );
                }
            }
            taken
        });
    }

    #[test]
    fn spec_prep_runs_a_title_copy_clear_of_the_flight_while_it_is_in_the_air() {
        spec_prep_title_copy(false);
    }

    #[test]
    fn spec_prep_lands_the_flight_before_a_title_copy_into_what_it_writes() {
        spec_prep_title_copy(true);
    }

    /// Without `TARPON_SPEC_PREP=1` (`TARPON_PREP_AHEAD=ranges` alone) a
    /// flight with work after it still lands before the next is prepared.
    #[test]
    fn prep_ranges_alone_lands_a_flight_with_work_after_first() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        until_taken(|| {
            crate::resource::evict_unused();
            let (b_ptr, b, b_copy) = title_page();
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let before = ahead_counts();
            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(vec![writes_at_landing(host, b, 0x7B7B_0001, false)], vec![]);
            let in_air = flights_in_air(host) == 1;
            host.execute_flight1(vec![reads(host, &b_copy, b, &out)], vec![]);
            let after = ahead_counts();
            let taken = in_air && after[0] == before[0];
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            // SAFETY: both flights have landed; valid title memory.
            unsafe {
                assert_eq!(b_ptr.cast::<u32>().read_volatile(), 0x7B7B_0001);
                assert_eq!(out_ptr.cast::<u32>().read_volatile(), 0x7B7B_0001);
            }
            taken
        });
    }

    /// Behind a flight whose writes are known (`TARPON_PREP_AHEAD=ranges`),
    /// a submission that reads a host copy showing, at another address, the
    /// physical page that flight's shaders write reads what they wrote, as
    /// the console's order gives it: the copy was clean when the
    /// preparation asked for it, and goes dirty only at the landing.
    #[test]
    fn a_copy_at_another_address_reads_what_the_known_flight_ahead_wrote() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        let page = crate::watch::PAGE;
        let mut round = 0u32;
        until_taken(|| {
            round += 1;
            crate::resource::evict_unused();
            let (a, b) = crate::watch::tests::twin_views(1);
            // SAFETY: our fresh views of one page.
            unsafe { (a as *mut u32).write_volatile(0x1111_0000) };
            crate::shadow::register(a, a as u64, page as u64);
            crate::shadow::register(b, b as u64, page as u64);
            let a_copy =
                crate::shadow::find(a as u64, page as u64).expect("a copy at the first address");
            let b_copy =
                crate::shadow::find(b as u64, page as u64).expect("a copy at the second address");
            a_copy.update(a, page);
            b_copy.update(b, page);
            let tracked = b_copy.dirty_bit().is_some() && b_copy.clean();
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let value = 0xC0DE_0000 + round;
            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(vec![writes_back(host, &a_copy, a as u64, value)], vec![]);
            let in_air = flights_in_air(host) == 1;
            let clean_at_the_ask = b_copy.clean();
            host.execute_flight1(vec![reads(host, &b_copy, b as u64, &out)], vec![]);
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            // SAFETY: both flights have landed; our views and mapped output.
            let (title, read) = unsafe {
                (
                    (b as *const u32).read_volatile(),
                    out_ptr.cast::<u32>().read_volatile(),
                )
            };
            crate::shadow::unregister(a, a as u64);
            crate::shadow::unregister(b, b as u64);
            assert_eq!(
                title, value,
                "the flight's write reached the page, seen at the other address"
            );
            if !tracked {
                crate::skipped_gpu_test("the second view's copy has no write tracking here");
                return true;
            }
            if in_air && clean_at_the_ask {
                assert_eq!(
                    read, value,
                    "the submission behind read the copy at the other address without the flight's write"
                );
            }
            in_air && clean_at_the_ask
        });
    }

    /// As [`a_copy_at_another_address_reads_what_the_known_flight_ahead_wrote`],
    /// the copy reached through a page table: the table's step passes clean
    /// copies by without asking for them, so only the flight's footprint
    /// can tell that the copy shows what it writes (`Writes::behind`: the
    /// preparation settles, and the table is looked at again after the
    /// landing).
    #[test]
    fn a_page_table_copy_at_another_address_reads_what_the_known_flight_ahead_wrote() {
        let _guard = crate::memory::tests::gpu_test_lock();
        let (Some(host), Some(_views)) = (host(), crate::memory::heap()) else {
            return;
        };
        let _mode = ModeGuard::with_spec_prep();
        let page = crate::watch::PAGE;
        let mut round = 0u32;
        until_taken(|| {
            round += 1;
            crate::resource::evict_unused();
            let (a, b) = crate::watch::tests::twin_views(1);
            assert!(
                b < 1 << 40,
                "the second view at {b:#x}, above what a page table names"
            );
            // SAFETY: our fresh views of one page.
            unsafe { (a as *mut u32).write_volatile(0x2222_0000) };
            crate::shadow::register(a, a as u64, page as u64);
            crate::shadow::register(b, b as u64, page as u64);
            let a_copy =
                crate::shadow::find(a as u64, page as u64).expect("a copy at the first address");
            let b_copy =
                crate::shadow::find(b as u64, page as u64).expect("a copy at the second address");
            // A submission with the table: it names both copies from here on.
            let warm = host.new_list().unwrap();
            let _map = crate::memory::bind(&warm, crate::memory::OURS).expect("a page table");
            warm.close();
            host.execute(&[&warm]);
            a_copy.update(a, page);
            b_copy.update(b, page);
            let tracked = b_copy.dirty_bit().is_some() && b_copy.clean();
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let value = 0xFACE_0000 + round;
            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(vec![writes_back(host, &a_copy, a as u64, value)], vec![]);
            let in_air = flights_in_air(host) == 1;
            let clean_at_the_ask = b_copy.clean();
            // The reader: its page table's step brings the copies it names
            // up to date; it copies the copy's first word out.
            let seg = Arc::new(host.new_list().expect("host list"));
            let _map = crate::memory::bind(&seg, crate::memory::OURS).expect("a page table");
            seg.copy_buffer(&out, 0, &b_copy.buffer, b_copy.offset(b as u64), 4);
            seg.keep(&out);
            seg.close();
            host.execute_flight1(vec![seg], vec![]);
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            // SAFETY: both flights have landed; our view and mapped output.
            let (title, read) = unsafe {
                (
                    (b as *const u32).read_volatile(),
                    out_ptr.cast::<u32>().read_volatile(),
                )
            };
            crate::shadow::unregister(a, a as u64);
            crate::shadow::unregister(b, b as u64);
            assert_eq!(
                title, value,
                "the flight's write reached the page, seen at the other address"
            );
            if !tracked {
                crate::skipped_gpu_test("the second view's copy has no write tracking here");
                return true;
            }
            if in_air && clean_at_the_ask {
                assert_eq!(
                    read, value,
                    "the submission behind read the page table's copy at the other address without the flight's write"
                );
            }
            in_air && clean_at_the_ask
        });
    }

    /// `TARPON_SPEC_PREP=1`: the frame report counts the preparations that
    /// settle by each reason their flights' writes are not known.
    #[test]
    fn settles_are_counted_by_why() {
        let _mode = ModeGuard::with_spec_prep();
        let _ = settle_why_line(1.0);
        note_settle_why((1 << Unknown::BottomOfPipe as u8) | (1 << Unknown::CopyShown as u8));
        let line = settle_why_line(1.0).expect("a line with TARPON_SPEC_PREP=1");
        for part in [
            "per frame: 1.00;",
            "a bottom-of-pipe write into a host copy 1.00",
            "a host copy showing pages they write 1.00",
            "title-memory stores 0.00",
        ] {
            assert!(line.contains(part), "{part:?} in {line:?}");
        }
    }

    /// `TARPON_COPY_SHOWN_SETTLE`: the settle is on for flights whose only
    /// unknown write is a host copy showing their pages, without the rest of
    /// `TARPON_SPEC_PREP` (which also takes the other unknowns, title
    /// copies behind and the early landing of any flight).
    #[test]
    fn copy_shown_settle_is_not_spec_prep() {
        let _mode = ModeGuard::with_mode(true, false, 3, false);
        assert!(!settle_enabled());
        TEST_COPY_SHOWN_SETTLE.store(2, Ordering::Release);
        assert!(settle_enabled(), "the settle for a shown copy");
        assert!(!spec_prep_enabled(), "nothing else of the spec prep");
        // No flight is being prepared behind: no early landing either.
        assert!(!ahead_of_unknown());
        land_if_done();
        TEST_COPY_SHOWN_SETTLE.store(1, Ordering::Release);
        assert!(!settle_enabled());
        TEST_COPY_SHOWN_SETTLE.store(0, Ordering::Release);
    }

    /// `TARPON_SYNC_LANDS=1`: behind a flight whose landing writes title
    /// memory (a bottom-of-pipe write into a host copy), the next
    /// preparation's heap sync runs on `tarpon-sync-lands` while this
    /// thread lands the flight once the GPU is done. The next submission
    /// still reads what the landing wrote, and the fence attached to the
    /// first moves.
    #[test]
    fn sync_lands_lands_the_flight_beside_the_heap_sync() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_spec_prep();
        sync_lands::TEST_SYNC_LANDS.store(2, Ordering::Release);
        until_taken(|| {
            crate::resource::evict_unused();
            let (b_ptr, b, b_copy) = spec_page(true);
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let (_q, f) = make_queue_and_fence();
            let value = 0x5A5A_0001;
            let _ = sync_lands::take_counts();
            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(vec![writes_at_landing(host, b, value, true)], vec![]);
            assert!(host.attach_signal(f, 7, false));
            let in_air = flights_in_air(host) == 1;
            host.execute_flight1(vec![reads(host, &b_copy, b, &out)], vec![]);
            let [beside, ..] = sync_lands::take_counts();
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            assert_eq!(crate::fence::value(f), 7, "the first flight's fence");
            // SAFETY: both flights have landed; valid title memory.
            unsafe {
                assert_eq!(
                    b_ptr.cast::<u32>().read_volatile(),
                    value,
                    "the landing's write"
                );
                assert_eq!(
                    out_ptr.cast::<u32>().read_volatile(),
                    value,
                    "the next submission saw it"
                );
            }
            crate::shadow::unregister(b_ptr as usize, b);
            in_air && beside >= 1
        });
        sync_lands::TEST_SYNC_LANDS.store(0, Ordering::Release);
    }

    /// `TARPON_PIPELAND=landlock` for a test (with `visible` and
    /// `owners`), landings under `Host::land` alone sleeping `delay_us`
    /// inside; both back off when dropped (before the test's `ModeGuard`,
    /// which lands what is left).
    struct LandlockOn;
    impl LandlockOn {
        fn new(delay_us: u64) -> Self {
            crate::pipeland::TEST_CONFIG.store(1 + 15, Ordering::Release);
            TEST_LANDING_DELAY_US.store(delay_us, Ordering::Release);
            LandlockOn
        }
    }
    impl Drop for LandlockOn {
        fn drop(&mut self) {
            TEST_LANDING_DELAY_US.store(0, Ordering::Release);
            crate::pipeland::TEST_CONFIG.store(0, Ordering::Release);
        }
    }

    /// A flight whose shaders write `value` into the title word at `at`
    /// (through `shadow`; its landing copies it back), and `bop` at the
    /// bottom of the pipe.
    fn writes_word_back(
        host: &Host,
        shadow: &Arc<crate::shadow::Shadow>,
        at: u64,
        value: u32,
        bop: *mut u64,
    ) -> Arc<HostList> {
        let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
        // SAFETY: mapped 64-byte upload buffer.
        unsafe { src_ptr.cast::<u32>().write_volatile(value) };
        let seg = Arc::new(host.new_list().expect("host list"));
        seg.copy_buffer(&shadow.buffer, shadow.offset(at), &src, 0, 4);
        seg.keep(&src);
        shadow.gpu_writes(&seg, at, 4, false);
        seg.defer_write(bop.cast(), Written::Value(u64::from(value)), 8);
        seg
    }

    /// Waits up to 5 s for a landing under `Host::land` alone to have begun
    /// after `delayed` of them; whether one did.
    fn landing_began(delayed: u64) -> bool {
        let start = Instant::now();
        while TEST_LANDINGS_DELAYED.load(Ordering::Acquire) <= delayed {
            if start.elapsed() > Duration::from_secs(5) {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    /// Step 1a.4: flight 1's landing (a copy-back of a title word) runs on
    /// `tarpon-flight` under `Host::land` alone and takes 40 ms. Flight 2
    /// is prepared meanwhile on this thread, holding `Host::submitted`: it
    /// meets the landing flight in the window, refreshes the word flight 1
    /// writes (so waits for that landing), and copies it out. It reads what
    /// the copy-back wrote, the fences and bottom-of-pipe words are right,
    /// and nothing is left in the air.
    #[test]
    fn pipeland_landlock_prepares_beside_a_landing_and_waits_where_it_must() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        let _on = LandlockOn::new(40_000);
        until_taken(|| {
            crate::resource::evict_unused();
            let mut title = vec![0u32; 1024];
            let at = title.as_mut_ptr() as u64;
            let shadow = crate::shadow::find(at, 64).expect("shadow");
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let (_q, f) = make_queue_and_fence();
            let mut bop: u64 = 0;
            let value = 0x1a4a_0001;

            let delayed = TEST_LANDINGS_DELAYED.load(Ordering::Acquire);
            let seg1 = writes_word_back(host, &shadow, at, value, &raw mut bop);
            seg1.close();
            host.execute_flight1(vec![seg1], vec![]);
            if !host.attach_signal(f, 1, false) {
                crate::fence::set(f, 1);
            }
            let began = landing_began(delayed);
            let met = crate::pipeland::met_counts();
            let waits = crate::pipeland::lock_waits(crate::pipeland::Wait::Land);

            let seg2 = Arc::new(host.new_list().expect("seg2"));
            shadow.refresh(&seg2, at, 64);
            seg2.copy_buffer(&out, 0, &shadow.buffer, shadow.offset(at), 4);
            seg2.keep(&out);
            seg2.close();
            host.execute_flight1(vec![seg2], vec![]);
            let met_window = crate::pipeland::met_counts()[0].saturating_sub(met[0]);
            let waited =
                crate::pipeland::lock_waits(crate::pipeland::Wait::Land).saturating_sub(waits);
            host.finish_flight_now();

            assert!(
                wait_fence(f, 1, Duration::from_secs(5)),
                "flight 1's signal"
            );
            assert!(!host.has_in_flight(), "a flight left in the air");
            // SAFETY: both flights landed; `title` and `bop` outlive them.
            unsafe {
                assert_eq!((&raw const bop).read_volatile(), u64::from(value));
                assert_eq!(
                    out_ptr.cast::<u32>().read_volatile(),
                    value,
                    "flight 2 read before the copy-back"
                );
            }
            assert_eq!(title[0], value, "the copy-back");
            drop(shadow);
            began && met_window >= 1 && waited >= 1
        });
    }

    /// Step 1a.4 under stress: 64 flights back to back, each writing its
    /// value into one of eight title words a page apart (copied back at its
    /// landing) and reading another (a refresh, copied out): every fourth
    /// the one the flight just before it writes, the others one written
    /// seven flights before; with a title fence signal each; landings under
    /// `Host::land` alone sleep 0, 0.5 or 2 ms inside (the preparation
    /// after a 2 ms one starts once it began); another thread lands
    /// everything now and then. Every read sees the copy-back before it, the
    /// fence never goes backwards and ends at the last value, every
    /// bottom-of-pipe word arrived, nothing is left in the air, and
    /// landings were made beside preparations.
    #[test]
    fn pipeland_landlock_stress_reads_every_copy_back_in_order() {
        let Some(host) = host() else {
            return;
        };
        let _mode = ModeGuard::with_prep_ranges();
        let _on = LandlockOn::new(0);
        const FLIGHTS: usize = 64;
        const WORDS: usize = 8;
        const PAGE_WORDS: usize = 1024;
        crate::resource::evict_unused();
        let mut title = vec![0u32; WORDS * PAGE_WORDS];
        let base = title.as_mut_ptr() as u64;
        let word = |k: usize| base + (k * PAGE_WORDS * 4) as u64;
        let shadow = crate::shadow::find(base, (WORDS * PAGE_WORDS * 4) as u64).expect("shadow");
        let outs: Vec<_> = (0..FLIGHTS)
            .map(|_| host.mapped_buffer(64, true).expect("out"))
            .collect();
        let mut bops = vec![0u64; FLIGHTS];
        let (_q, fence) = make_queue_and_fence();
        let beside = crate::pipeland::beside(crate::pipeland::Beside::Landing);
        let done = Arc::new(AtomicBool::new(false));
        let backwards = Arc::new(AtomicU64::new(0));
        let monitor = {
            let (done, backwards) = (done.clone(), backwards.clone());
            let fence = fence as usize;
            std::thread::spawn(move || {
                let mut last = 0;
                while !done.load(Ordering::Acquire) {
                    let v = crate::fence::value(fence as This);
                    if v < last {
                        backwards.fetch_add(1, Ordering::Relaxed);
                    }
                    last = v;
                    std::thread::yield_now();
                }
            })
        };
        let lander = {
            let done = done.clone();
            std::thread::spawn(move || {
                let host = super::super::host().expect("host");
                let mut n = 0u64;
                while !done.load(Ordering::Acquire) {
                    if n.is_multiple_of(11) {
                        host.finish_flight_now();
                    }
                    n += 1;
                    std::thread::sleep(Duration::from_micros(300));
                }
            })
        };
        let value = |i: usize| 0x5100_0000 + i as u32;
        // Every fourth flight reads the word the flight before it writes (in
        // the air or landing: it waits for that landing); the others one the
        // flight seven before wrote.
        let read_of = |i: usize| {
            if i.is_multiple_of(4) {
                (i + WORDS - 1) % WORDS
            } else {
                (i + 1) % WORDS
            }
        };
        for i in 0..FLIGHTS {
            TEST_LANDING_DELAY_US.store([0, 500, 2000][i % 3], Ordering::Release);
            let seg = writes_word_back(host, &shadow, word(i % WORDS), value(i), &raw mut bops[i]);
            let read = word(read_of(i));
            shadow.refresh(&seg, read, 64);
            seg.copy_buffer(&outs[i].0, 0, &shadow.buffer, shadow.offset(read), 4);
            seg.keep(&outs[i].0);
            seg.close();
            let delayed = TEST_LANDINGS_DELAYED.load(Ordering::Acquire);
            host.execute_flight1(vec![seg], vec![]);
            let v = i as u64 + 1;
            if !host.attach_signal(fence, v, false) {
                crate::fence::set(fence, v);
            }
            // Every third (its landing sleeps 2 ms): the next preparation
            // starts once `tarpon-flight` is landing it, when it does
            // (another thread, or the next preparation, may land it first).
            if i % 3 == 2 {
                let start = Instant::now();
                while TEST_LANDINGS_DELAYED.load(Ordering::Acquire) <= delayed
                    && host.has_in_flight()
                    && start.elapsed() < Duration::from_millis(50)
                {
                    std::thread::yield_now();
                }
            }
        }
        host.finish_flight_now();
        let start = Instant::now();
        while crate::fence::value(fence) < FLIGHTS as u64 {
            assert!(
                start.elapsed() < Duration::from_secs(20),
                "the last signal did not arrive"
            );
            std::thread::yield_now();
        }
        done.store(true, Ordering::Release);
        monitor.join().unwrap();
        lander.join().unwrap();
        assert_eq!(
            backwards.load(Ordering::Relaxed),
            0,
            "a fence value went backwards"
        );
        assert!(!host.has_in_flight());
        for i in 0..FLIGHTS {
            // The word flight i reads was last written by the latest flight
            // before it that writes that word.
            let want = (0..i)
                .rev()
                .find(|j| j % WORDS == read_of(i))
                .map_or(0, value);
            // SAFETY: landed; mapped read-back buffers and `bops` outlive the flights.
            let (got, bop) = unsafe {
                (
                    outs[i].1.cast::<u32>().read_volatile(),
                    (&raw const bops[i]).read_volatile(),
                )
            };
            assert_eq!(got, want, "flight {i} read word {}", read_of(i));
            assert_eq!(bop, u64::from(value(i)), "flight {i}'s bottom-of-pipe word");
        }
        for k in 0..WORDS {
            let last = (0..FLIGHTS)
                .rev()
                .find(|i| i % WORDS == k)
                .expect("a writer");
            assert_eq!(title[k * PAGE_WORDS], value(last), "word {k}");
        }
        assert!(
            crate::pipeland::beside(crate::pipeland::Beside::Landing) > beside,
            "no landing was made under the landing lock alone"
        );
        drop(shadow);
    }
}
