//! Where a texture refresh's thread time goes (`TARPON_REFRESH_COST=1`, off
//! by default; counting only).
//!
//! In the game a texture refresh (`Staging::refresh`, run by
//! `texture::refresh_all` on the texture workers) costs about 3.5 ms of
//! thread time per MB read, while the kernels the existing
//! `TARPON_TEXTURE_BYTES` line times (reading the changed pages, hashing,
//! detiling, taking staging space) add up to about 0.4 ms per MB. This module
//! times everything else a refresh does, per refresh and summed over the
//! threads, and prints per frame and per MB:
//! - the refresh's total wall time, and the thread's user and kernel
//!   processor time over it (`GetThreadTimes`): wall minus both is time the
//!   thread was blocked (locks, scheduling), kernel time is system calls and
//!   page faults;
//! - the parts of a refresh in order: waiting for the texture's `last` lock,
//!   the DirectStorage "coming" checks, taking the tracker's pages
//!   (`take_split`, with the guard lock, `GetWriteWatch`/`VirtualQuery`,
//!   `VirtualProtect` and their lock waits itemized, from `refresh_split`'s
//!   timers), planning (touched subresources and rows), the read buffer,
//!   reading, classifying (hashing), taking staging space (its chunk lock and
//!   new chunks, which are Metal buffer creations, itemized) and detiling;
//!   what none of them covers is printed as "not itemized";
//! - how long a job waited between `refresh_all` handing it out and a worker
//!   starting it, and `refresh_all`'s own wall time;
//! - the process's page faults in the interval (every thread) and, summed over
//!   the refreshes, those that happened while a refresh ran (threads
//!   overlapping count each other's, so an upper bound).
//!
//! The pure part (`Snapshot` and its lines) has native tests; the clocks and
//! system calls are Windows only.

#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Whether refreshes are timed in detail (`TARPON_REFRESH_COST=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_REFRESH_COST");
        if on {
            tracing::info!("timing texture refreshes in detail (TARPON_REFRESH_COST=1)");
        }
        on
    })
}

/// The parts of one refresh, in the order they run, that do not overlap.
#[derive(Clone, Copy)]
pub(crate) enum Phase {
    /// Waiting for the texture's `last` lock.
    LockWait = 0,
    /// The DirectStorage "coming" checks.
    Coming = 1,
    /// Taking the tracker's changed pages (`take_split`, `untracked`,
    /// `update_unmapped`).
    Take = 2,
    /// Touched subresources and the rows to detile.
    Plan = 3,
    /// Getting the read buffer (`Scratch::take`).
    Scratch = 4,
    /// Reading the changed pages.
    Read = 5,
    /// Classifying the subresources (hashing).
    Classify = 6,
    /// Taking staging space.
    Space = 7,
    /// Detiling into staging.
    Detile = 8,
}

pub(crate) const PHASES: usize = Phase::Detile as usize + 1;
const PHASE_NAMES: [&str; PHASES] = [
    "texture lock wait",
    "coming checks",
    "tracker take",
    "plan",
    "read buffer",
    "read",
    "classify/hash",
    "staging space",
    "detile",
];

/// Parts inside [`Phase::Space`] (itemized, not added to the sum).
#[derive(Clone, Copy)]
pub(crate) enum Sub {
    /// Waiting for the staging chunks' lock.
    ChunkLock = 0,
    /// Making a new staging chunk (a Metal buffer).
    NewChunk = 1,
    /// A staging buffer of its own (over a chunk): pool lock and creation.
    BigBuffer = 2,
}

const SUBS: usize = 3;
const SUB_NAMES: [&str; SUBS] = [
    "chunk lock wait",
    "new chunk (Metal buffer)",
    "own buffer (over a chunk)",
];

/// Locks whose contention is counted (`try_lock` failed).
#[derive(Clone, Copy)]
pub(crate) enum Lock {
    /// The texture's `last` lock.
    Last = 0,
    /// The staging chunks' lock.
    Chunks = 1,
    /// The shared read buffers' lock.
    ScratchBig = 2,
}

const LOCKS: usize = 3;
const LOCK_NAMES: [&str; LOCKS] = ["texture", "staging chunks", "read buffers"];

/// What a refresh ended as.
#[derive(Clone, Copy)]
pub(crate) enum Outcome {
    /// Nothing read, nothing staged (clean, deferred, nothing touched).
    Empty = 0,
    /// Read bytes but staged nothing (equal hashes, rows untouched).
    ReadOnly = 1,
    /// Staged an upload.
    Upload = 2,
}

const OUTCOMES: usize = 3;

/// `refresh_split`'s parts and counts, as itemized inside the tracker take.
pub(crate) const SPLIT_PARTS: usize = 18;
pub(crate) const SPLIT_COUNTS: usize = 19;

static PHASE_NS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static PHASE_CALLS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static SUB_NS: [AtomicU64; SUBS] = [const { AtomicU64::new(0) }; SUBS];
static SUB_CALLS: [AtomicU64; SUBS] = [const { AtomicU64::new(0) }; SUBS];
static CONTENDED: [AtomicU64; LOCKS] = [const { AtomicU64::new(0) }; LOCKS];
static OUTCOME: [AtomicU64; OUTCOMES] = [const { AtomicU64::new(0) }; OUTCOMES];
static SPLIT_NS: [AtomicU64; SPLIT_PARTS] = [const { AtomicU64::new(0) }; SPLIT_PARTS];
static SPLIT_COUNT: [AtomicU64; SPLIT_COUNTS] = [const { AtomicU64::new(0) }; SPLIT_COUNTS];
static TOTAL_NS: AtomicU64 = AtomicU64::new(0);
static USER_NS: AtomicU64 = AtomicU64::new(0);
static KERNEL_NS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static FAULTS_IN: AtomicU64 = AtomicU64::new(0);
static SCHED_NS: AtomicU64 = AtomicU64::new(0);
static SCHED_JOBS: AtomicU64 = AtomicU64::new(0);
static ALL_NS: AtomicU64 = AtomicU64::new(0);
static ALL_CALLS: AtomicU64 = AtomicU64::new(0);
static ALL_JOBS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread is inside a timed refresh.
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Whether this thread is inside a timed refresh (for code other paths
/// share).
pub(crate) fn active() -> bool {
    on() && ACTIVE.with(Cell::get)
}

/// Times `phase` until dropped; nothing with the switch off or outside a
/// refresh.
pub(crate) struct Timed(Option<(Instant, Phase)>);

pub(crate) fn time(phase: Phase) -> Timed {
    Timed(active().then(|| (Instant::now(), phase)))
}

impl Drop for Timed {
    fn drop(&mut self) {
        if let Some((at, phase)) = self.0.take() {
            PHASE_NS[phase as usize].fetch_add(at.elapsed().as_nanos() as u64, Relaxed);
            PHASE_CALLS[phase as usize].fetch_add(1, Relaxed);
        }
    }
}

/// Times a sub-part of staging space until dropped.
pub(crate) struct TimedSub(Option<(Instant, Sub)>);

pub(crate) fn time_sub(sub: Sub) -> TimedSub {
    TimedSub(active().then(|| (Instant::now(), sub)))
}

impl Drop for TimedSub {
    fn drop(&mut self) {
        if let Some((at, sub)) = self.0.take() {
            SUB_NS[sub as usize].fetch_add(at.elapsed().as_nanos() as u64, Relaxed);
            SUB_CALLS[sub as usize].fetch_add(1, Relaxed);
        }
    }
}

/// Locks `m`, counting a contended lock (`try_lock` would block) and timing
/// the wait into `wait` when the wait is a [`Phase`] or [`Sub`] the caller
/// names through `record`.
pub(crate) fn lock<'a, T>(
    m: &'a std::sync::Mutex<T>,
    which: Lock,
    record: impl FnOnce(u64),
) -> std::sync::MutexGuard<'a, T> {
    if !active() {
        return m.lock().unwrap_or_else(|e| e.into_inner());
    }
    match m.try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            CONTENDED[which as usize].fetch_add(1, Relaxed);
            let at = Instant::now();
            let g = m.lock().unwrap_or_else(|e| e.into_inner());
            record(at.elapsed().as_nanos() as u64);
            g
        }
    }
}

/// The texture's `last` lock, its wait timed.
pub(crate) fn lock_last<'a, T>(m: &'a std::sync::Mutex<T>) -> std::sync::MutexGuard<'a, T> {
    lock(m, Lock::Last, |ns| {
        PHASE_NS[Phase::LockWait as usize].fetch_add(ns, Relaxed);
        PHASE_CALLS[Phase::LockWait as usize].fetch_add(1, Relaxed);
    })
}

/// The staging chunks' lock, its wait timed.
pub(crate) fn lock_chunks<'a, T>(m: &'a std::sync::Mutex<T>) -> std::sync::MutexGuard<'a, T> {
    lock(m, Lock::Chunks, |ns| {
        SUB_NS[Sub::ChunkLock as usize].fetch_add(ns, Relaxed);
        SUB_CALLS[Sub::ChunkLock as usize].fetch_add(1, Relaxed);
    })
}

/// The shared read buffers' lock (contention only; its wait is part of the
/// read buffer phase).
pub(crate) fn lock_scratch<'a, T>(m: &'a std::sync::Mutex<T>) -> std::sync::MutexGuard<'a, T> {
    lock(m, Lock::ScratchBig, |_| {})
}

/// A `refresh_split` part took `ns` inside a refresh (`index` is its
/// `Part as usize`).
pub(crate) fn add_split(index: usize, ns: u64) {
    if index < SPLIT_PARTS {
        SPLIT_NS[index].fetch_add(ns, Relaxed);
    }
}

/// A `refresh_split` count inside a refresh.
pub(crate) fn add_split_count(index: usize, n: u64) {
    if index < SPLIT_COUNTS {
        SPLIT_COUNT[index].fetch_add(n, Relaxed);
    }
}

/// One refresh's total, its thread's processor time and its page faults,
/// from [`start`] until dropped.
pub(crate) struct Refresh(Option<Started>);

struct Started {
    at: Instant,
    user: u64,
    kernel: u64,
    faults: u64,
    /// The thread was already inside a refresh (one run in a wait of
    /// another).
    was_active: bool,
}

pub(crate) fn start() -> Refresh {
    if !on() {
        return Refresh(None);
    }
    let was_active = ACTIVE.with(|a| a.replace(true));
    let (user, kernel) = thread_times();
    Refresh(Some(Started {
        at: Instant::now(),
        user,
        kernel,
        faults: page_faults(),
        was_active,
    }))
}

impl Refresh {
    /// The refresh ended as `outcome`, having read `bytes`.
    pub(crate) fn end(&self, outcome: Outcome, bytes: usize) {
        if self.0.is_some() {
            OUTCOME[outcome as usize].fetch_add(1, Relaxed);
            BYTES.fetch_add(bytes as u64, Relaxed);
        }
    }
}

impl Drop for Refresh {
    fn drop(&mut self) {
        if let Some(s) = self.0.take() {
            let total = s.at.elapsed().as_nanos() as u64;
            let (user, kernel) = thread_times();
            let faults = page_faults();
            TOTAL_NS.fetch_add(total, Relaxed);
            USER_NS.fetch_add(user.saturating_sub(s.user), Relaxed);
            KERNEL_NS.fetch_add(kernel.saturating_sub(s.kernel), Relaxed);
            FAULTS_IN.fetch_add(faults.saturating_sub(s.faults), Relaxed);
            ACTIVE.with(|a| a.set(s.was_active));
        }
    }
}

/// `refresh_all` handed `jobs` refreshes out at `at`; `wall` is called when it
/// has run them all.
pub(crate) fn dispatched(jobs: usize) -> Dispatch {
    if !on() {
        return Dispatch(None);
    }
    ALL_CALLS.fetch_add(1, Relaxed);
    ALL_JOBS.fetch_add(jobs as u64, Relaxed);
    Dispatch(Some(Instant::now()))
}

/// `refresh_all`'s wall timer; each job asks it how long it waited.
pub(crate) struct Dispatch(Option<Instant>);

impl Dispatch {
    /// A job starts: its wait since the dispatch.
    pub(crate) fn job_started(&self) {
        if let Some(at) = self.0 {
            SCHED_NS.fetch_add(at.elapsed().as_nanos() as u64, Relaxed);
            SCHED_JOBS.fetch_add(1, Relaxed);
        }
    }
}

impl Drop for Dispatch {
    fn drop(&mut self) {
        if let Some(at) = self.0 {
            ALL_NS.fetch_add(at.elapsed().as_nanos() as u64, Relaxed);
        }
    }
}

#[cfg(windows)]
fn thread_times() -> (u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let mut t = [FILETIME {
        dwLowDateTime: 0,
        dwHighDateTime: 0,
    }; 4];
    let [created, exited, kernel, user] = &mut t;
    // SAFETY: four times of our own thread into our own variables.
    unsafe { GetThreadTimes(GetCurrentThread(), created, exited, kernel, user) };
    let v = |f: &FILETIME| (u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime)) * 100;
    (v(user), v(kernel))
}

#[cfg(not(windows))]
fn thread_times() -> (u64, u64) {
    (0, 0)
}

/// The process's page faults so far (all threads, soft and hard).
#[cfg(windows)]
fn page_faults() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    u64::from(c.PageFaultCount)
}

#[cfg(not(windows))]
fn page_faults() -> u64 {
    0
}

/// Everything counted since the last report, plain numbers.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Snapshot {
    pub total_ns: u64,
    pub user_ns: u64,
    pub kernel_ns: u64,
    pub bytes: u64,
    pub outcome: [u64; OUTCOMES],
    pub phase_ns: [u64; PHASES],
    pub phase_calls: [u64; PHASES],
    pub sub_ns: [u64; SUBS],
    pub sub_calls: [u64; SUBS],
    pub contended: [u64; LOCKS],
    pub split_ns: [u64; SPLIT_PARTS],
    pub split_count: [u64; SPLIT_COUNTS],
    pub faults_in_refresh: u64,
    pub faults_interval: u64,
    pub sched_ns: u64,
    pub sched_jobs: u64,
    pub all_ns: u64,
    pub all_calls: u64,
    pub all_jobs: u64,
}

impl Snapshot {
    /// Refreshes counted.
    pub(crate) fn refreshes(&self) -> u64 {
        self.outcome.iter().sum()
    }

    /// Time no listed part covers (the parts do not overlap, so this is the
    /// total minus their sum, zero if clocks make it negative).
    pub(crate) fn not_itemized_ns(&self) -> u64 {
        self.total_ns
            .saturating_sub(self.phase_ns.iter().sum::<u64>())
    }

    /// Wall time the thread was neither running user code nor in the
    /// kernel on its own account: blocked on locks or descheduled.
    pub(crate) fn blocked_ns(&self) -> u64 {
        self.total_ns.saturating_sub(self.user_ns + self.kernel_ns)
    }
}

/// Takes and resets the counters; `faults_interval` is the process's page
/// faults over the interval.
pub(crate) fn take(faults_interval: u64) -> Snapshot {
    let t = |a: &AtomicU64| a.swap(0, Relaxed);
    Snapshot {
        total_ns: t(&TOTAL_NS),
        user_ns: t(&USER_NS),
        kernel_ns: t(&KERNEL_NS),
        bytes: t(&BYTES),
        outcome: std::array::from_fn(|i| t(&OUTCOME[i])),
        phase_ns: std::array::from_fn(|i| t(&PHASE_NS[i])),
        phase_calls: std::array::from_fn(|i| t(&PHASE_CALLS[i])),
        sub_ns: std::array::from_fn(|i| t(&SUB_NS[i])),
        sub_calls: std::array::from_fn(|i| t(&SUB_CALLS[i])),
        contended: std::array::from_fn(|i| t(&CONTENDED[i])),
        split_ns: std::array::from_fn(|i| t(&SPLIT_NS[i])),
        split_count: std::array::from_fn(|i| t(&SPLIT_COUNT[i])),
        faults_in_refresh: t(&FAULTS_IN),
        faults_interval,
        sched_ns: t(&SCHED_NS),
        sched_jobs: t(&SCHED_JOBS),
        all_ns: t(&ALL_NS),
        all_calls: t(&ALL_CALLS),
        all_jobs: t(&ALL_JOBS),
    }
}

/// `ns` as milliseconds per frame and per MB read (`-` with no MB).
fn per(ns: u64, frames: f64, mb: f64) -> String {
    let ms = ns as f64 / 1e6;
    if mb > 0.0 {
        format!("{:.2} ms ({:.2}/MB)", ms / frames, ms / mb)
    } else {
        format!("{:.2} ms (-/MB)", ms / frames)
    }
}

/// The report's lines over `frames` frames; none when nothing was refreshed.
pub(crate) fn lines(s: &Snapshot, frames: f64, split_names: &[&str]) -> Vec<String> {
    let n = s.refreshes();
    if n == 0 || frames <= 0.0 {
        return Vec::new();
    }
    let mb = s.bytes as f64 / 1e6;
    let mut out = Vec::new();
    out.push(format!(
        "texture refresh cost per frame, thread time summed over the workers (TARPON_REFRESH_COST=1): \
         {:.1} refreshes ({:.1} empty, {:.1} read only, {:.1} uploads) reading {:.2} MB; total {}; thread \
         processor time user {}, kernel {}, blocked or descheduled {}; page faults of the process {:.0}, \
         during refreshes (upper bound, threads overlap) {:.0}",
        n as f64 / frames,
        s.outcome[Outcome::Empty as usize] as f64 / frames,
        s.outcome[Outcome::ReadOnly as usize] as f64 / frames,
        s.outcome[Outcome::Upload as usize] as f64 / frames,
        mb / frames,
        per(s.total_ns, frames, mb),
        per(s.user_ns, frames, mb),
        per(s.kernel_ns, frames, mb),
        per(s.blocked_ns(), frames, mb),
        s.faults_interval as f64 / frames,
        s.faults_in_refresh as f64 / frames,
    ));
    let parts: Vec<String> = PHASE_NAMES
        .iter()
        .enumerate()
        .map(|(i, name)| {
            format!(
                "{name} {} ({:.1} calls)",
                per(s.phase_ns[i], frames, mb),
                s.phase_calls[i] as f64 / frames
            )
        })
        .collect();
    out.push(format!(
        "  parts in order: {}; not itemized {}; per refresh {:.3} ms",
        parts.join(", "),
        per(s.not_itemized_ns(), frames, mb),
        s.total_ns as f64 / 1e6 / n as f64,
    ));
    let subs: Vec<String> = SUB_NAMES
        .iter()
        .enumerate()
        .map(|(i, name)| {
            format!(
                "{name} {} ({:.1} calls)",
                per(s.sub_ns[i], frames, mb),
                s.sub_calls[i] as f64 / frames
            )
        })
        .collect();
    let locks: Vec<String> = LOCK_NAMES
        .iter()
        .enumerate()
        .map(|(i, name)| format!("{name} {:.1}", s.contended[i] as f64 / frames))
        .collect();
    out.push(format!(
        "  inside staging space: {}; contended lock takes per frame: {}",
        subs.join(", "),
        locks.join(", ")
    ));
    let split: Vec<String> = split_names
        .iter()
        .enumerate()
        .filter(|&(i, _)| i < SPLIT_PARTS && s.split_ns[i] > 0)
        .map(|(i, name)| format!("{name} {}", per(s.split_ns[i], frames, mb)))
        .collect();
    out.push(format!(
        "  inside the tracker take: {}; protect calls {:.1} for {:.1} pages, pages found guarded {:.1}, \
         guarded anew {:.1}, single-range splits {:.1}",
        if split.is_empty() {
            "none timed".to_string()
        } else {
            split.join(", ")
        },
        s.split_count[8] as f64 / frames,
        s.split_count[9] as f64 / frames,
        s.split_count[15] as f64 / frames,
        s.split_count[16] as f64 / frames,
        s.split_count[18] as f64 / frames,
    ));
    out.push(format!(
        "  refresh_all: {:.1} calls, {:.1} jobs, wall {}; jobs waited for a worker {:.3} ms each ({})",
        s.all_calls as f64 / frames,
        s.all_jobs as f64 / frames,
        per(s.all_ns, frames, mb),
        if s.sched_jobs > 0 {
            s.sched_ns as f64 / 1e6 / s.sched_jobs as f64
        } else {
            0.0
        },
        per(s.sched_ns, frames, mb),
    ));
    out
}

/// Who takes `PROTECT_SYSCALL` (the process-wide lock around a take's
/// `GetWriteWatch` / `VirtualQuery` filter and `VirtualProtect` calls).
#[derive(Clone, Copy, Debug)]
pub(crate) enum ProtectSite {
    /// `Tracked::take_split_many` (the batched take).
    TakeMany = 0,
    /// `Tracked::take_split` (one texture's or heap's take).
    Take = 1,
    /// `Tracked::taken` (pages re-guarded after a copy).
    Taken = 2,
    /// `protect` from a mapping notice (`title_memory_aliased`, the title's
    /// own thread).
    Remap = 3,
}

const PROTECT_SITES: usize = 4;
const PROTECT_SITE_NAMES: [&str; PROTECT_SITES] = [
    "take_split_many",
    "take_split",
    "taken (re-guard)",
    "remap notice (title thread)",
];

struct ProtectStat {
    locks: AtomicU64,
    wait_ns: AtomicU64,
    held_ns: AtomicU64,
    max_held_ns: AtomicU64,
}

#[allow(clippy::declare_interior_mutable_const)]
const PROTECT_ZERO: ProtectStat = ProtectStat {
    locks: AtomicU64::new(0),
    wait_ns: AtomicU64::new(0),
    held_ns: AtomicU64::new(0),
    max_held_ns: AtomicU64::new(0),
};
static PROTECT_STATS: [ProtectStat; PROTECT_SITES] = [PROTECT_ZERO; PROTECT_SITES];
/// Filter probes (`GetWriteWatch`) and region queries (`VirtualQuery`).
static FILTER_PROBES: AtomicU64 = AtomicU64::new(0);
static FILTER_QUERIES: AtomicU64 = AtomicU64::new(0);

/// A `PROTECT_SYSCALL` guard that, with the switch on, adds how long it was
/// waited for and held to its site's counters.
pub(crate) struct ProtectHold<'a> {
    _guard: std::sync::MutexGuard<'a, ()>,
    held: Option<(Instant, ProtectSite)>,
}

/// `TARPON_PROTECT_LANDING_FIRST` (on by default, `0` turns it off): a landing's guard
/// syscalls (its copy-backs' re-guards, the refreshes it runs) take
/// `PROTECT_SYSCALL` before the other threads' (texture takes, heap
/// refreshes, the preparation's): those wait while a landing waits for it
/// (at most [`LANDING_FIRST_MAX_US`] a call, so none starves). Nothing but
/// the order of independent syscalls changes. The GPU of the next flight is
/// waiting on the landing's signal while it runs (best-q6-rt: 8 landings a
/// real frame, `PROTECT_SYSCALL` waited 150 ms of a second beside 190 held).
pub(crate) fn landing_first_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on_by_default("TARPON_PROTECT_LANDING_FIRST");
        if on {
            tracing::info!("TARPON_PROTECT_LANDING_FIRST=1: a landing's guard syscalls go before the other threads'");
        }
        on
    })
}

/// The longest a thread yields to waiting landings for one call, in
/// microseconds.
const LANDING_FIRST_MAX_US: u32 = 2_000;

/// Landings waiting for `PROTECT_SYSCALL`.
static LANDERS_WAITING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    /// This thread is landing a flight whose GPU is done.
    static LANDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Marks the calling thread as landing until dropped (`landing_first_enabled`).
pub(crate) struct LandingFirst(bool);

pub(crate) fn landing_first() -> LandingFirst {
    let on = landing_first_enabled();
    if on {
        LANDING.with(|l| l.set(true));
    }
    LandingFirst(on)
}

impl Drop for LandingFirst {
    fn drop(&mut self) {
        if self.0 {
            LANDING.with(|l| l.set(false));
        }
    }
}

/// Before taking the lock: a landing announces itself, the others give way
/// while one waits. Returns whether the caller is a landing to un-announce.
fn priority_before() -> bool {
    use std::sync::atomic::Ordering::AcqRel;
    if !landing_first_enabled() {
        return false;
    }
    if LANDING.with(std::cell::Cell::get) {
        LANDERS_WAITING.fetch_add(1, AcqRel);
        return true;
    }
    // The bound is measured on the clock: under Wine a 50 us sleep can take
    // a millisecond or more, so counting 50 us a turn would stretch the wait.
    let began = std::time::Instant::now();
    let bound = std::time::Duration::from_micros(u64::from(LANDING_FIRST_MAX_US));
    while LANDERS_WAITING.load(std::sync::atomic::Ordering::Acquire) > 0 && began.elapsed() < bound {
        std::thread::sleep(std::time::Duration::from_micros(50));
    }
    false
}

fn priority_after(announced: bool) {
    if announced {
        LANDERS_WAITING.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

/// Takes `m` for `site`; timed only with `TARPON_REFRESH_COST=1`.
pub(crate) fn lock_protect(m: &std::sync::Mutex<()>, site: ProtectSite) -> ProtectHold<'_> {
    let announced = priority_before();
    let held = lock_protect_timed(m, site);
    priority_after(announced);
    held
}

fn lock_protect_timed(m: &std::sync::Mutex<()>, site: ProtectSite) -> ProtectHold<'_> {
    let cost = on();
    // `TARPON_HITCH_PROF=1` times the waits and holds too.
    if !cost && !crate::hitch::prof_on() {
        return ProtectHold {
            _guard: m.lock().unwrap_or_else(|e| e.into_inner()),
            held: None,
        };
    }
    let asked = Instant::now();
    let guard = m.lock().unwrap_or_else(|e| e.into_inner());
    let got = Instant::now();
    let waited = got.duration_since(asked).as_nanos() as u64;
    crate::hitch::add(crate::hitch::C::ProtectWait, waited);
    if cost {
        let stat = &PROTECT_STATS[site as usize];
        stat.locks.fetch_add(1, Relaxed);
        stat.wait_ns.fetch_add(waited, Relaxed);
    }
    ProtectHold {
        _guard: guard,
        held: Some((got, site)),
    }
}

impl Drop for ProtectHold<'_> {
    fn drop(&mut self) {
        if let Some((got, site)) = self.held {
            let ns = got.elapsed().as_nanos() as u64;
            crate::hitch::add(crate::hitch::C::ProtectHeld, ns);
            if on() {
                let stat = &PROTECT_STATS[site as usize];
                stat.held_ns.fetch_add(ns, Relaxed);
                stat.max_held_ns.fetch_max(ns, Relaxed);
            }
        }
    }
}

/// Counts one filter syscall (`query`: `VirtualQuery`, else `GetWriteWatch`).
pub(crate) fn protect_filter_call(query: bool) {
    if on() {
        let c = if query {
            &FILTER_QUERIES
        } else {
            &FILTER_PROBES
        };
        c.fetch_add(1, Relaxed);
    }
}

/// The lock holders' lines, per frame; counters reset. Empty if idle.
fn protect_lines(frames: f64) -> Vec<String> {
    let frames = frames.max(1.0);
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let mut out = Vec::new();
    for (i, name) in PROTECT_SITE_NAMES.iter().enumerate() {
        let st = &PROTECT_STATS[i];
        let locks = st.locks.swap(0, Relaxed);
        let (wait, held, max) = (
            st.wait_ns.swap(0, Relaxed),
            st.held_ns.swap(0, Relaxed),
            st.max_held_ns.swap(0, Relaxed),
        );
        if locks > 0 {
            out.push(format!(
                "  protect-syscall lock, {name}: {:.1} locks/frame, waited {:.2} ms/frame, held {:.2} ms/frame (mean {:.0} us, max {:.2} ms)",
                locks as f64 / frames,
                ms(wait),
                ms(held),
                held as f64 / 1e3 / locks as f64,
                max as f64 / 1e6,
            ));
        }
    }
    let (probes, queries) = (
        FILTER_PROBES.swap(0, Relaxed),
        FILTER_QUERIES.swap(0, Relaxed),
    );
    let local = crate::filter_local::take_counts();
    if probes + queries + local[0] > 0 {
        out.push(format!(
            "  runtime-page filter syscalls per frame: {:.1} GetWriteWatch, {:.1} VirtualQuery; runs answered locally (TARPON_FILTER_LOCAL_FIRST) {:.1} for {:.1} pages",
            probes as f64 / frames,
            queries as f64 / frames,
            local[0] as f64 / frames,
            local[1] as f64 / frames,
        ));
    }
    out
}

/// The frame report's lines (nothing with the switch off).
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let faults = {
        static LAST: AtomicU64 = AtomicU64::new(0);
        let now = page_faults();
        now.saturating_sub(LAST.swap(now, Relaxed).min(now))
    };
    let snapshot = take(faults);
    let names: Vec<&str> = crate::refresh_split::part_names().to_vec();
    for line in lines(&snapshot, frames, &names) {
        tracing::info!("{line}");
    }
    for line in protect_lines(frames) {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counters are process-wide: tests that take them go one at a time.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn sample() -> Snapshot {
        let mut s = Snapshot {
            total_ns: 100_000_000,
            user_ns: 30_000_000,
            kernel_ns: 20_000_000,
            bytes: 20_000_000,
            ..Default::default()
        };
        s.outcome = [2, 1, 7];
        s.phase_ns[Phase::Read as usize] = 10_000_000;
        s.phase_ns[Phase::Detile as usize] = 30_000_000;
        s.phase_ns[Phase::Take as usize] = 20_000_000;
        s
    }

    #[test]
    fn what_no_part_covers_is_total_minus_the_parts() {
        assert_eq!(sample().not_itemized_ns(), 40_000_000);
    }

    #[test]
    fn parts_longer_than_the_total_leave_nothing_not_negative() {
        let mut s = sample();
        s.phase_ns[Phase::Read as usize] = 500_000_000;
        assert_eq!(s.not_itemized_ns(), 0);
    }

    #[test]
    fn blocked_time_is_wall_minus_processor_time() {
        assert_eq!(sample().blocked_ns(), 50_000_000);
        let mut s = sample();
        s.user_ns = 90_000_000;
        s.kernel_ns = 90_000_000;
        assert_eq!(s.blocked_ns(), 0);
    }

    #[test]
    fn refreshes_are_the_outcomes_summed() {
        assert_eq!(sample().refreshes(), 10);
    }

    #[test]
    fn per_frame_and_per_mb_are_divided_by_frames_and_megabytes() {
        // 100 ms over 2 frames and 20 MB.
        assert_eq!(per(100_000_000, 2.0, 20.0), "50.00 ms (5.00/MB)");
        assert_eq!(per(100_000_000, 2.0, 0.0), "50.00 ms (-/MB)");
    }

    #[test]
    fn nothing_refreshed_prints_nothing() {
        assert!(lines(&Snapshot::default(), 10.0, &[]).is_empty());
        assert!(lines(&sample(), 0.0, &[]).is_empty());
    }

    #[test]
    fn the_lines_name_the_numbers_a_reader_needs() {
        let mut s = sample();
        s.split_ns[4] = 5_000_000;
        s.split_count[8] = 20;
        s.sched_ns = 4_000_000;
        s.sched_jobs = 8;
        s.faults_interval = 400;
        let text = lines(&s, 2.0, &["a", "b", "c", "d", "VirtualProtect"]).join("\n");
        assert!(
            text.contains("5.0 refreshes (1.0 empty, 0.5 read only, 3.5 uploads) reading 10.00 MB")
        );
        assert!(text.contains("total 50.00 ms (5.00/MB)"));
        assert!(text.contains("blocked or descheduled 25.00 ms (2.50/MB)"));
        assert!(text.contains("not itemized 20.00 ms (2.00/MB)"));
        assert!(text.contains("VirtualProtect 2.50 ms (0.25/MB)"));
        assert!(text.contains("protect calls 10.0"));
        assert!(text.contains("waited for a worker 0.500 ms each"));
        assert!(text.contains("page faults of the process 200"));
    }

    #[test]
    fn taking_resets_the_counters() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TOTAL_NS.fetch_add(7, Relaxed);
        OUTCOME[Outcome::Upload as usize].fetch_add(1, Relaxed);
        let s = take(3);
        assert!(s.total_ns >= 7 && s.faults_interval == 3);
        let again = take(0);
        assert_eq!(again.total_ns, 0);
        assert_eq!(again.refreshes(), 0);
    }

    #[test]
    fn nothing_is_timed_with_the_switch_off() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        // The tests run without TARPON_REFRESH_COST.
        assert!(!active());
        let _t = time(Phase::Read);
        let r = start();
        r.end(Outcome::Upload, 5);
        drop(r);
        assert_eq!(take(0).refreshes(), 0);
    }
}

#[cfg(test)]
mod protect_tests {
    use super::*;

    #[test]
    fn the_lock_holder_lines_name_the_site_and_reset() {
        let _serial = PROTECT_TEST_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let st = &PROTECT_STATS[ProtectSite::Remap as usize];
        st.locks.store(4, Relaxed);
        st.wait_ns.store(2_000_000, Relaxed);
        st.held_ns.store(8_000_000, Relaxed);
        st.max_held_ns.store(5_000_000, Relaxed);
        FILTER_PROBES.store(10, Relaxed);
        FILTER_QUERIES.store(4, Relaxed);
        let lines = protect_lines(2.0);
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].contains("remap notice"), "{}", lines[0]);
        assert!(lines[0].contains("2.0 locks/frame"), "{}", lines[0]);
        assert!(lines[0].contains("held 4.00 ms/frame"), "{}", lines[0]);
        assert!(lines[0].contains("max 5.00 ms"), "{}", lines[0]);
        assert!(
            lines[1].contains("5.0 GetWriteWatch, 2.0 VirtualQuery"),
            "{}",
            lines[1]
        );
        assert!(
            protect_lines(2.0).is_empty(),
            "counters reset by the first read"
        );
    }

    #[test]
    fn nothing_is_counted_with_the_switch_off() {
        let _serial = PROTECT_TEST_SERIAL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if on() {
            return;
        }
        let m = std::sync::Mutex::new(());
        drop(lock_protect(&m, ProtectSite::Take));
        protect_filter_call(true);
        assert!(protect_lines(1.0).is_empty());
    }
}

#[cfg(test)]
static PROTECT_TEST_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
