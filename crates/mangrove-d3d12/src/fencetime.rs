//! How fast a title learns that the GPU reached a fence value, and the
//! shorter path to it (P-A1).
//!
//! A queue's `Signal` is reached on the CPU by the lane's completion thread
//! (`submit`): it takes the lane's command buffers and signals in commit
//! order, waits for each command buffer (`waitUntilCompleted`), keeps its
//! GPU times and releases what it held, and only then reaches the signals
//! behind it (`Fence::reach`, which sets the title's events).
//!
//! `MANGROVE_FENCE_LATENCY=1` measures every stage of that path for each
//! value a queue signals, and prints once a second, per stage, the 50th and
//! 95th percentile and the most, in microseconds:
//!
//! - `signal>gpu-end`: the title's `Signal` to the GPU's end of the last
//!   command buffer before the reach (GPU work, not ours);
//! - `gpu-end>seen`: that end to the completion thread knowing it (Metal's
//!   wake-up of `waitUntilCompleted`, or of the shared event below);
//! - `seen>reach`: knowing it to the reach (the command buffer's bookkeeping
//!   and releases, what else is in the lane before the reach);
//! - `reach>set`: the reach to its events set (the fence's lock and Wine's
//!   `SetEvent`);
//! - `set>wake`: the events being set to a title thread blocked in
//!   `SetEventOnCompletion` (no event) running again;
//! - `set>poll`: to the title's first `GetCompletedValue` that sees the value;
//! - `set>call`: to the next call into our D3D12 of the thread that gave the
//!   event (the title waits for the event in Wine, so its wake shows only
//!   at its next call: an upper bound);
//! - `signal>set`: the whole of it, `Signal` to the events set;
//! - `event>done`: with the shared event, how much earlier it woke the
//!   completion thread than `waitUntilCompleted` would have;
//! - `check-gain`: with `MANGROVE_FENCE_EARLY=check`, how much earlier the
//!   reach would have been.
//!
//! The GPU's times are on Metal's host clock, ours on the performance
//! counter: the offset between the two is bounded from below by each
//! commit (Metal schedules a command buffer after its commit began) and
//! from above by each completion seen (after the GPU's end); the line says
//! how far apart the bounds are. `=keep` keeps the samples for [`take`]
//! instead of printing them (tests).
//!
//! `MANGROVE_FENCE_EARLY=1` shortens what is not GPU work ([`Early`]):
//!
//! - `place`: a queue's signal waits only for that queue's own work: it is
//!   queued behind the queue's last command buffer (and the fence's last
//!   signal), not behind work other queues committed since; reached at once
//!   where the queue has nothing in flight. Not where the queue waited
//!   (`ID3D12CommandQueue::Wait`) for a value not reached when it waited
//!   (its work may hang on that of the queue that signals it).
//! - `wake`: signals are reached as soon as the GPU is done with the
//!   command buffer before them, ahead of its bookkeeping and releases.
//! - `event`: each command buffer signals a shared event of its lane at its
//!   end (behind its last encoder, which the default order's chain keeps
//!   behind all of its work; not with `MANGROVE_D3D12_ENCODER_ORDER=d3d12`,
//!   nor in a submission encoded in parts); the completion thread waits
//!   for the event (`waitUntilSignaledValue`, through mangrovemsc) instead
//!   of `waitUntilCompleted`, then reaches the signals behind it (implies
//!   `wake`). A command buffer that ends without the signal (failed) is
//!   waited for as before.
//! - `poll`: `GetCompletedValue` reads the value without the fence's lock
//!   (unless a reach is setting the events that very moment).
//! - `prio`: the completion threads run at `THREAD_PRIORITY_TIME_CRITICAL`.
//!
//! `=1` (or `on`) is all of them; a comma list names some
//! (`MANGROVE_FENCE_EARLY=place,wake`). `=check` changes nothing the title
//! sees: signals are placed and reached as before, the shared event is
//! signalled and waited for beside `waitUntilCompleted`, and the line gives
//! the time each reach would have been earlier (`check-gain`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use mangrove_metal::Handle;

/// `MANGROVE_FENCE_LATENCY`: 0 off, 1 printed once a second, 2 kept for
/// [`take`].
fn latency_mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("MANGROVE_FENCE_LATENCY").as_deref() {
            Ok("keep") => 2,
            Ok(v) if !matches!(v.trim(), "" | "0" | "off") => 1,
            _ => 0,
        },
    )
}

/// Whether the stages are measured (`MANGROVE_FENCE_LATENCY`).
#[inline]
pub(crate) fn latency() -> bool {
    latency_mode() != 0
}

/// What `MANGROVE_FENCE_EARLY` turns on (module docs).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Early {
    pub place: bool,
    pub wake: bool,
    pub event: bool,
    pub poll: bool,
    pub prio: bool,
    /// Nothing changes; what would be earlier is measured.
    pub check: bool,
}

impl Early {
    /// Whether anything is on or measured.
    pub fn any(self) -> bool {
        self.place || self.wake || self.event || self.poll || self.prio || self.check
    }

    /// The parts as named in the switch.
    fn text(self) -> String {
        if self.check {
            return "check".into();
        }
        let parts: Vec<&str> = [
            (self.place, "place"),
            (self.wake, "wake"),
            (self.event, "event"),
            (self.poll, "poll"),
            (self.prio, "prio"),
        ]
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, n)| *n)
        .collect();
        if parts.is_empty() {
            "off".into()
        } else {
            parts.join(",")
        }
    }
}

/// `MANGROVE_FENCE_EARLY`'s value (module docs); unknown parts are ignored.
pub fn parse_early(v: &str) -> Early {
    let v = v.trim();
    match v {
        "" | "0" | "off" => return Early::default(),
        "1" | "on" | "all" => {
            return Early {
                place: true,
                wake: true,
                event: true,
                poll: true,
                prio: true,
                check: false,
            };
        }
        "check" => {
            return Early {
                check: true,
                ..Early::default()
            };
        }
        _ => {}
    }
    let mut e = Early::default();
    for part in v.split(',').map(str::trim) {
        match part {
            "place" => e.place = true,
            "wake" => e.wake = true,
            "event" => {
                e.event = true;
                e.wake = true;
            }
            "poll" => e.poll = true,
            "prio" => e.prio = true,
            _ => {}
        }
    }
    e
}

/// `MANGROVE_FENCE_EARLY`, read once.
pub(crate) fn early() -> Early {
    static EARLY: OnceLock<Early> = OnceLock::new();
    *EARLY.get_or_init(|| {
        let e = std::env::var("MANGROVE_FENCE_EARLY")
            .map_or_else(|_| Early::default(), |v| parse_early(&v));
        if e.any() {
            eprintln!(
                "mangrove-d3d12: fences reached early (MANGROVE_FENCE_EARLY={})",
                e.text()
            );
        }
        e
    })
}

/// Whether signals are placed behind their own queue's work, or where they
/// would be is measured.
#[inline]
pub(crate) fn placing() -> bool {
    let e = early();
    e.place || e.check
}

/// Whether command buffers that end a submission signal the lane's shared
/// event (`event`, or measured by `check`).
#[inline]
pub(crate) fn events() -> bool {
    let e = early();
    e.event || e.check
}

/// The performance counter in nanoseconds (Wine's runs at 10 MHz).
pub(crate) fn qpc_ns() -> u64 {
    use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    static FREQ: OnceLock<u64> = OnceLock::new();
    let freq = *FREQ.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: plain query.
        let _ = unsafe { QueryPerformanceFrequency(&mut f) };
        f.max(1) as u64
    });
    let mut c = 0i64;
    // SAFETY: plain query.
    let _ = unsafe { QueryPerformanceCounter(&mut c) };
    (u128::from(c as u64) * 1_000_000_000 / u128::from(freq)) as u64
}

/// The `qpc_ns` of now where the stages are measured, else 0.
#[inline]
pub(crate) fn stamp() -> u64 {
    if latency() { qpc_ns() } else { 0 }
}

// ---------------------------------------------------------------------------
// Where a signal goes (`place`).

/// What placing a signal sees of a lane's pending items, front first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    /// A command buffer (or a submission's memory, `gpu` false) of the
    /// queue at `queue` (0: ours, of no queue).
    Work { queue: usize, gpu: bool },
    /// A signal of the fence at `fence`.
    Reach { fence: usize },
}

/// Where a signal of `fence` by the queue at `queue` goes among a lane's
/// pending `items` (front first), the completion thread waiting for work
/// of the queue `busy` now (`None`: for nothing, or past the GPU's part of
/// it): `None` reached at once, `Some(i)` inserted at `i`. Behind the
/// queue's own last work and the fence's last pending signal; work of other
/// queues after those does not hold it.
pub fn slot(items: &[Seen], busy: Option<usize>, queue: usize, fence: usize) -> Option<usize> {
    let last = items.iter().rposition(|s| match *s {
        Seen::Work { queue: q, .. } => q == queue,
        Seen::Reach { fence: f } => f == fence,
    });
    match last {
        Some(i) => Some(i + 1),
        None if busy == Some(queue) => Some(0),
        None => None,
    }
}

/// How many of a lane's pending `items` (front first) are signals that may
/// be reached now that the GPU did the work before them: up to the first
/// work with GPU work in it (a submission's memory has none). Their indices.
pub fn leading(items: &[Seen]) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, s) in items.iter().enumerate() {
        match *s {
            Seen::Reach { .. } => out.push(i),
            Seen::Work { gpu: false, .. } => {}
            Seen::Work { gpu: true, .. } => break,
        }
    }
    out
}

/// Waits of queues for fence values not reached when they waited
/// (`ID3D12CommandQueue::Wait`): such a queue's work may hang on the
/// signalling queue's, so its signals stay behind everything (`place`).
struct Waits {
    list: Vec<(
        usize,
        windows::Win32::Graphics::Direct3D12::ID3D12Fence,
        u64,
    )>,
    /// Too many kept: no signal is placed early any more.
    overflowed: bool,
}

// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for Waits {}

static WAITS: Mutex<Waits> = Mutex::new(Waits {
    list: Vec::new(),
    overflowed: false,
});

fn completed(fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence) -> u64 {
    // SAFETY: a plain query on a live fence.
    unsafe { fence.GetCompletedValue() }
}

/// The queue at `queue` waits for `value` of `fence` (`placing` only).
pub(crate) fn queue_waits(
    queue: usize,
    fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence,
    value: u64,
) {
    if completed(fence) >= value {
        return;
    }
    let mut w = WAITS.lock().unwrap_or_else(|e| e.into_inner());
    if w.overflowed {
        return;
    }
    w.list.retain(|(_, f, v)| completed(f) < *v);
    if w.list.len() >= 1024 {
        w.overflowed = true;
        w.list.clear();
        eprintln!(
            "mangrove-d3d12: over 1024 queue waits for values not reached: signals stay behind all work (MANGROVE_FENCE_EARLY)"
        );
        return;
    }
    w.list.push((queue, fence.clone(), value));
}

/// Whether the queue at `queue` may have its signals placed early: it waits
/// for no value not reached yet.
pub(crate) fn unhindered(queue: usize) -> bool {
    let mut w = WAITS.lock().unwrap_or_else(|e| e.into_inner());
    if w.overflowed {
        return false;
    }
    if w.list.iter().all(|(q, _, _)| *q != queue) {
        return true;
    }
    w.list.retain(|(_, f, v)| completed(f) < *v);
    w.list.iter().all(|(q, _, _)| *q != queue)
}

// ---------------------------------------------------------------------------
// The lanes' shared events (`event`).

/// Each lane's event and the last value asked of it.
static LANE_EVENTS: [OnceLock<Option<Handle>>; crate::lanes::LANES] =
    [const { OnceLock::new() }; crate::lanes::LANES];
static LANE_VALUES: [AtomicU64; crate::lanes::LANES] =
    [const { AtomicU64::new(0) }; crate::lanes::LANES];

fn lane_event(gpu: &crate::Gpu, lane: usize) -> Option<Handle> {
    let lane = lane.min(crate::lanes::LANES - 1);
    *LANE_EVENTS[lane].get_or_init(|| {
        let events = gpu.wm.events.as_ref()?;
        // Waited for through mangrovemsc's Metal 4 call (its wait takes any
        // shared event).
        if !gpu.msc.is_some_and(|m| m.has_mtl4()) {
            eprintln!(
                "mangrove-d3d12: no wait for a shared event in this mangrovemsc: completions stay waited for as before (MANGROVE_FENCE_EARLY=event)"
            );
            return None;
        }
        // SAFETY: a winemetal call on our device; kept for the process.
        let e = unsafe { (events.MTLDevice_newSharedEvent)(gpu.device) };
        (e != 0).then_some(e)
    })
}

/// Encodes into `cmdbuf` of lane `lane` (no encoder open, everything in it
/// behind its last encoder) a signal of the lane's event: the value it
/// signals, 0 where none was encoded. Under the encoder lock, so values go
/// up in commit order.
pub(crate) fn encode_end(gpu: &crate::Gpu, lane: usize, cmdbuf: Handle) -> u64 {
    if cmdbuf == 0 {
        return 0;
    }
    let (Some(events), Some(event)) = (gpu.wm.events.as_ref(), lane_event(gpu, lane)) else {
        return 0;
    };
    let value = LANE_VALUES[lane.min(crate::lanes::LANES - 1)].fetch_add(1, Ordering::Relaxed) + 1;
    // SAFETY: a winemetal call on our open command buffer, no encoder open;
    // the event lives for the process.
    unsafe { (events.MTLCommandBuffer_encodeSignalEvent)(cmdbuf, event, value) };
    value
}

/// How long one wait for an event lasts before the command buffer's status
/// is asked (a failed one may never signal).
const EVENT_SLICE_MS: u64 = 50;

/// Waits until lane `lane`'s event reaches `value` (the end of `cmdbuf`):
/// true once it has; false where it could not be waited for, or `cmdbuf`
/// ended without it (failed): the caller waits for the command buffer.
pub(crate) fn wait_event(gpu: &crate::Gpu, lane: usize, value: u64, cmdbuf: Handle) -> bool {
    let (Some(msc), Some(event)) = (gpu.msc, lane_event(gpu, lane)) else {
        return false;
    };
    let mut p = mangrove_metal::Mtl4Params::new(mangrove_metal::mtl4_op::WAIT);
    p.event = event;
    p.value = value;
    p.timeout_ms = EVENT_SLICE_MS;
    loop {
        // SAFETY: the event lives for the process.
        if unsafe { msc.mtl4(&mut p) }.is_ok() {
            add(C::EventWaits);
            return true;
        }
        // SAFETY: a winemetal call on our retained command buffer.
        let status = unsafe { (gpu.wm.MTLCommandBuffer_status)(cmdbuf) };
        if matches!(
            status,
            mangrove_metal::CommandBufferStatus::Completed
                | mangrove_metal::CommandBufferStatus::Error
        ) {
            add(C::EventFallbacks);
            return false;
        }
    }
}

// ---------------------------------------------------------------------------
// The clocks.

/// The most of (commit on the counter - Metal's kernel start), and the
/// least of (completion seen on the counter - GPU end), in nanoseconds:
/// Metal's host clock plus the offset is the counter, the offset between
/// the two (module docs).
static OFFSET_LO: AtomicI64 = AtomicI64::new(i64::MIN);
static OFFSET_HI: AtomicI64 = AtomicI64::new(i64::MAX);

/// Notes a command buffer's commit (`commit_ns`, before the call) and
/// Metal's kernel start, and its completion seen (`seen_ns`) and GPU end
/// (Metal's host nanoseconds; 0 where unknown).
pub(crate) fn note_clock(commit_ns: u64, kernel_start: u64, seen_ns: u64, gpu_end: u64) {
    if commit_ns != 0 && kernel_start != 0 {
        OFFSET_LO.fetch_max(commit_ns as i64 - kernel_start as i64, Ordering::Relaxed);
    }
    if seen_ns != 0 && gpu_end != 0 {
        OFFSET_HI.fetch_min(seen_ns as i64 - gpu_end as i64, Ordering::Relaxed);
    }
}

/// Metal's host nanoseconds `t` on the counter (0 where not known yet).
pub(crate) fn on_counter(t: u64) -> u64 {
    if t == 0 {
        return 0;
    }
    let (lo, hi) = (
        OFFSET_LO.load(Ordering::Relaxed),
        OFFSET_HI.load(Ordering::Relaxed),
    );
    let offset = match (lo != i64::MIN, hi != i64::MAX) {
        (true, true) => lo.min(hi),
        (true, false) => lo,
        (false, true) => hi,
        (false, false) => return 0,
    };
    (t as i64 + offset).max(0) as u64
}

// ---------------------------------------------------------------------------
// The samples.

/// The stages measured (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    SignalGpuEnd,
    GpuEndSeen,
    SeenReach,
    ReachSet,
    SetWake,
    SetPoll,
    SetCall,
    SignalSet,
    EventDone,
    CheckGain,
}

pub const STAGES: usize = 10;

/// Each stage's name in the line.
pub const NAMES: [&str; STAGES] = [
    "signal>gpu-end",
    "gpu-end>seen",
    "seen>reach",
    "reach>set",
    "set>wake",
    "set>poll",
    "set>call",
    "signal>set",
    "event>done",
    "check-gain",
];

/// What the line counts.
#[derive(Clone, Copy)]
pub(crate) enum C {
    /// Signals reached at once (nothing of theirs in flight).
    AtOnce,
    /// Signals placed ahead of other queues' work (`place`; or would have
    /// been, `check`), and the items they passed.
    Placed,
    Passed,
    /// Signals reached ahead of their command buffer's bookkeeping
    /// (`wake`).
    Woken,
    /// Completions seen through the lane's event, and those that fell back
    /// to the command buffer.
    EventWaits,
    EventFallbacks,
}

const COUNTS: usize = 6;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
pub(crate) fn add(c: C) {
    add_n(c, 1);
}

#[inline]
pub(crate) fn add_n(c: C, n: u64) {
    if latency() {
        COUNT[c as usize].fetch_add(n, Ordering::Relaxed);
    }
}

struct Samples {
    stages: [Vec<u32>; STAGES],
    since: Option<std::time::Instant>,
}

static SAMPLES: Mutex<Samples> = Mutex::new(Samples {
    stages: [const { Vec::new() }; STAGES],
    since: None,
});

/// The most samples a stage keeps between two lines.
const KEEP: usize = 1 << 16;

fn us(ns: u64) -> u32 {
    u32::try_from(ns / 1000).unwrap_or(u32::MAX)
}

/// `to - from` in microseconds, as a sample of `stage` (nothing where
/// either is unknown or `to` comes first).
pub(crate) fn sample(stage: Stage, from: u64, to: u64) {
    if from == 0 || to == 0 || to < from {
        return;
    }
    let mut s = SAMPLES.lock().unwrap_or_else(|e| e.into_inner());
    let v = &mut s.stages[stage as usize];
    if v.len() < KEEP {
        v.push(us(to - from));
    }
}

/// What the completion thread knows of the last command buffer it saw done
/// on a lane: the GPU's end on the counter, and when it saw it done.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Guard {
    pub gpu_end: u64,
    pub seen: u64,
}

static GUARDS: [Mutex<Guard>; crate::lanes::LANES] = [const {
    Mutex::new(Guard {
        gpu_end: 0,
        seen: 0,
    })
}; crate::lanes::LANES];

pub(crate) fn set_guard(lane: usize, g: Guard) {
    *GUARDS[lane.min(crate::lanes::LANES - 1)]
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = g;
}

pub(crate) fn guard(lane: usize) -> Guard {
    *GUARDS[lane.min(crate::lanes::LANES - 1)]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// The samples of one reach of a queue's signal made at `signal`, behind
/// the work `guard` says of (`None`: reached at once), reached from
/// `reach` with its events set by `set`; `would` where `check` knew when it
/// could have been reached.
pub(crate) fn reached(signal: u64, guard: Option<Guard>, reach: u64, set: u64, would: u64) {
    if !latency() {
        return;
    }
    match guard {
        Some(g) => {
            sample(Stage::SignalGpuEnd, signal, g.gpu_end);
            sample(Stage::GpuEndSeen, g.gpu_end, g.seen);
            sample(Stage::SeenReach, g.seen, reach);
        }
        None => add(C::AtOnce),
    }
    sample(Stage::ReachSet, reach, set);
    sample(Stage::SignalSet, signal, set);
    if would != 0 {
        sample(Stage::CheckGain, would, reach.max(would));
    }
}

// ---------------------------------------------------------------------------
// The title's side: who waits for which event.

/// Events given to `SetEventOnCompletion` by a title thread (its id), until
/// set; and the threads whose events were set since, with when.
struct Waiters {
    by_event: HashMap<isize, u32>,
    woken: Vec<(u32, u64)>,
}

static WAITERS: Mutex<Option<Waiters>> = Mutex::new(None);
/// Whether [`Waiters::woken`] has anyone, read without the lock.
static ANY_WOKEN: AtomicBool = AtomicBool::new(false);

fn waiters() -> std::sync::MutexGuard<'static, Option<Waiters>> {
    WAITERS.lock().unwrap_or_else(|e| e.into_inner())
}

fn thread_id() -> u32 {
    // SAFETY: plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// The calling thread gave `event` to `SetEventOnCompletion`.
pub(crate) fn event_given(event: isize) {
    if !latency() {
        return;
    }
    let tid = thread_id();
    let mut w = waiters();
    let w = w.get_or_insert_with(|| Waiters {
        by_event: HashMap::new(),
        woken: Vec::new(),
    });
    if w.by_event.len() < 4096 {
        w.by_event.insert(event, tid);
    }
}

/// A reach set `event` at `set_ns`.
pub(crate) fn event_set(event: isize, set_ns: u64) {
    let mut w = waiters();
    let Some(w) = w.as_mut() else { return };
    if let Some(tid) = w.by_event.remove(&event) {
        if w.woken.len() < 256 {
            w.woken.push((tid, set_ns));
        }
        ANY_WOKEN.store(true, Ordering::Release);
    }
}

/// A call into our D3D12 by a title thread: the `set>call` of a thread
/// whose event was set.
#[inline]
pub(crate) fn touch() {
    if !ANY_WOKEN.load(Ordering::Acquire) {
        return;
    }
    let now = qpc_ns();
    let tid = thread_id();
    let mut w = waiters();
    let Some(w) = w.as_mut() else { return };
    let mut i = 0;
    while i < w.woken.len() {
        if w.woken[i].0 == tid {
            let (_, set) = w.woken.swap_remove(i);
            sample(Stage::SetCall, set, now);
        } else {
            i += 1;
        }
    }
    if w.woken.is_empty() {
        ANY_WOKEN.store(false, Ordering::Release);
    }
}

// ---------------------------------------------------------------------------
// The line.

/// The `p`-th percentile of sorted `v`.
fn pct(v: &[u32], p: f64) -> u32 {
    if v.is_empty() {
        return 0;
    }
    let i = ((v.len() - 1) as f64 * p).round() as usize;
    v[i.min(v.len() - 1)]
}

/// One stage's samples summed up: count, 50th and 95th percentile, most.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Summary {
    pub n: usize,
    pub p50: u32,
    pub p95: u32,
    pub max: u32,
}

pub fn summarize(v: &mut [u32]) -> Summary {
    v.sort_unstable();
    Summary {
        n: v.len(),
        p50: pct(v, 0.5),
        p95: pct(v, 0.95),
        max: v.last().copied().unwrap_or(0),
    }
}

/// The samples since the last call (or line), per stage, in microseconds;
/// and the counts (`C`'s order).
pub fn take() -> ([Vec<u32>; STAGES], [u64; COUNTS]) {
    let stages = {
        let mut s = SAMPLES.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut s.stages, [const { Vec::new() }; STAGES])
    };
    let counts = std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed));
    (stages, counts)
}

/// The line, once a second (`MANGROVE_FENCE_LATENCY=1`), from a submitting
/// thread.
pub(crate) fn report() {
    if latency_mode() != 1 {
        return;
    }
    {
        let mut s = SAMPLES.lock().unwrap_or_else(|e| e.into_inner());
        let now = std::time::Instant::now();
        match s.since {
            Some(t) if now.duration_since(t).as_secs_f64() < 1.0 => return,
            _ => s.since = Some(now),
        }
    }
    let (mut stages, counts) = take();
    let mut text = format!(
        "mangrove-d3d12 fence latency (MANGROVE_FENCE_LATENCY=1, early {}), us p50/p95/max (n):",
        early().text()
    );
    for (i, v) in stages.iter_mut().enumerate() {
        if v.is_empty() {
            continue;
        }
        let s = summarize(v);
        text += &format!(" {} {}/{}/{} ({})", NAMES[i], s.p50, s.p95, s.max, s.n);
        text.push(',');
    }
    let (lo, hi) = (
        OFFSET_LO.load(Ordering::Relaxed),
        OFFSET_HI.load(Ordering::Relaxed),
    );
    let clock = if lo != i64::MIN && hi != i64::MAX {
        format!("{} us", (hi - lo).max(0) / 1000)
    } else {
        "unknown".into()
    };
    let placed = counts[C::Placed as usize];
    text += &format!(
        " reached at once {}, placed ahead {} (past {:.1} items), woken early {}, event waits {} (fell back {}), clock bounds {clock} apart",
        counts[C::AtOnce as usize],
        placed,
        counts[C::Passed as usize] as f64 / placed.max(1) as f64,
        counts[C::Woken as usize],
        counts[C::EventWaits as usize],
        counts[C::EventFallbacks as usize],
    );
    eprintln!("{text}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_names_its_parts() {
        assert_eq!(parse_early("0"), Early::default());
        assert_eq!(parse_early(""), Early::default());
        let all = parse_early("1");
        assert!(all.place && all.wake && all.event && all.poll && all.prio && !all.check);
        assert_eq!(parse_early("on"), all);
        let check = parse_early("check");
        assert!(check.check && !check.place && !check.wake && !check.event);
        let some = parse_early("place, poll");
        assert!(some.place && some.poll && !some.wake && !some.event && !some.prio);
        let event = parse_early("event");
        assert!(
            event.event && event.wake,
            "the event implies the early wake"
        );
        assert_eq!(parse_early("nonsense"), Early::default());
    }

    #[test]
    fn percentiles_of_a_few_samples() {
        let mut v = vec![5, 1, 9, 3, 7];
        let s = summarize(&mut v);
        assert_eq!(
            s,
            Summary {
                n: 5,
                p50: 5,
                p95: 9,
                max: 9
            }
        );
        assert_eq!(summarize(&mut []), Summary::default());
    }

    use Seen::{Reach, Work};
    const A: usize = 0xa0;
    const B: usize = 0xb0;
    const F: usize = 0xf0;
    const G: usize = 0xf8;

    #[test]
    fn a_signal_goes_behind_its_own_queues_work_only() {
        let w = |queue| Work { queue, gpu: true };
        // B's work, then A's: B's signal goes right behind B's.
        assert_eq!(slot(&[w(B), w(A), w(A)], None, B, F), Some(1));
        // Behind the fence's own last signal, whoever signalled it.
        assert_eq!(
            slot(&[w(B), w(A), Reach { fence: F }, w(A)], None, B, F),
            Some(3)
        );
        // Another fence's signal does not hold it.
        assert_eq!(slot(&[w(B), Reach { fence: G }, w(A)], None, B, F), Some(1));
        // Nothing of B's pending: at once, unless the thread waits for B's.
        assert_eq!(slot(&[w(A), w(0)], None, B, F), None);
        assert_eq!(slot(&[w(A)], Some(B), B, F), Some(0));
        assert_eq!(slot(&[], Some(A), B, F), None);
        // A submission's memory of B's counts as B's (it goes after B's
        // command buffers).
        assert_eq!(
            slot(
                &[
                    w(B),
                    Work {
                        queue: B,
                        gpu: false
                    },
                    w(A)
                ],
                None,
                B,
                F
            ),
            Some(2)
        );
    }

    #[test]
    fn signals_lead_up_to_the_next_gpu_work() {
        let items = [
            Reach { fence: F },
            Work {
                queue: A,
                gpu: false,
            },
            Reach { fence: G },
            Work {
                queue: A,
                gpu: true,
            },
            Reach { fence: F },
        ];
        assert_eq!(leading(&items), vec![0, 2]);
        assert!(
            leading(&[
                Work {
                    queue: A,
                    gpu: true
                },
                Reach { fence: F }
            ])
            .is_empty()
        );
        assert!(leading(&[]).is_empty());
    }

    /// A small deterministic generator (no dependency for it).
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// A lane as the completion thread sees it, with items of their own
    /// identity: work (an id) or a signal (fence, value, and the ids of the
    /// GPU work of its queue submitted before it and not done then).
    #[derive(Clone, Debug)]
    enum Item {
        Work {
            id: usize,
            queue: usize,
            gpu: bool,
        },
        Reach {
            fence: usize,
            value: u64,
            needs: Vec<usize>,
        },
    }

    fn seen(items: &[Item]) -> Vec<Seen> {
        items
            .iter()
            .map(|i| match i {
                Item::Work { queue, gpu, .. } => Seen::Work {
                    queue: *queue,
                    gpu: *gpu,
                },
                Item::Reach { fence, .. } => Seen::Reach { fence: *fence },
            })
            .collect()
    }

    /// Random submissions on three queues and signals of three fences, the
    /// GPU doing the work in commit order, the completion thread taking it
    /// in order (and, with `wake`, reaching the signals right behind the
    /// work it saw done): no fence value is ever reached before all work
    /// its queue submitted before the signal is done, nor before the work
    /// of every earlier value of the same fence; and values of a fence are
    /// reached in the order they were signalled. Signals do get ahead of
    /// other queues' work (the test would be empty otherwise).
    #[test]
    fn no_fence_is_reached_before_its_work() {
        for (seed, wake) in [(1u64, false), (2, true), (3, true), (4, false), (5, true)] {
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed);
            let queues = [0xa0usize, 0xb0, 0xc0];
            let fences = [0xf0usize, 0xf8, 0x100];
            let mut items: Vec<Item> = Vec::new();
            let mut done = vec![false; 0];
            let mut next_value = [0u64; 3];
            // Per fence: the highest value reached, and per value the work
            // that had to be done.
            let mut reached = [0u64; 3];
            let mut guarded: Vec<Vec<(u64, Vec<usize>)>> = vec![Vec::new(); 3];
            // The work each queue submitted, by id.
            let mut of_queue: Vec<Vec<usize>> = vec![Vec::new(); 3];
            let mut busy: Option<(usize, usize)> = None;
            let mut ahead = 0usize;
            let reach = |fence: usize,
                         value: u64,
                         needs: &[usize],
                         done: &[bool],
                         reached: &mut [u64; 3],
                         guarded: &[Vec<(u64, Vec<usize>)>]| {
                let fi = fences.iter().position(|&f| f == fence).unwrap();
                for id in needs {
                    assert!(
                        done[*id],
                        "seed {seed}: value {value} of a fence reached before its work {id}"
                    );
                }
                // Every earlier value's work too.
                for (v, n) in &guarded[fi] {
                    if *v <= value {
                        for id in n {
                            assert!(
                                done[*id],
                                "seed {seed}: value {value} reached before the work of value {v}"
                            );
                        }
                    }
                }
                assert!(
                    value > reached[fi],
                    "seed {seed}: values of a fence out of order"
                );
                reached[fi] = value;
            };
            for _ in 0..4000 {
                match rng.below(10) {
                    // Submit: one to three command buffers, maybe memory.
                    0..=3 => {
                        let qi = rng.below(3) as usize;
                        for _ in 0..1 + rng.below(3) {
                            let id = done.len();
                            done.push(false);
                            of_queue[qi].push(id);
                            items.push(Item::Work {
                                id,
                                queue: queues[qi],
                                gpu: true,
                            });
                        }
                        // A submission's memory: no GPU work, so nothing a
                        // signal guards (given back whenever it is taken).
                        if rng.below(4) == 0 {
                            let id = done.len();
                            done.push(false);
                            items.push(Item::Work {
                                id,
                                queue: queues[qi],
                                gpu: false,
                            });
                        }
                    }
                    // Signal: placed by `slot`.
                    4..=5 => {
                        let qi = rng.below(3) as usize;
                        let fi = rng.below(3) as usize;
                        next_value[fi] += 1;
                        let value = next_value[fi];
                        let needs: Vec<usize> = of_queue[qi]
                            .iter()
                            .copied()
                            .filter(|&id| !done[id])
                            .collect();
                        guarded[fi].push((value, needs.clone()));
                        let at = slot(&seen(&items), busy.map(|b| b.0), queues[qi], fences[fi]);
                        match at {
                            None => reach(fences[fi], value, &needs, &done, &mut reached, &guarded),
                            Some(i) => {
                                if i < items.len() {
                                    ahead += 1;
                                }
                                items.insert(
                                    i,
                                    Item::Reach {
                                        fence: fences[fi],
                                        value,
                                        needs,
                                    },
                                );
                            }
                        }
                    }
                    // The completion thread takes the next item.
                    _ => {
                        if let Some((_, id)) = busy.take() {
                            // The GPU did the work it waits for.
                            done[id] = true;
                            if wake {
                                // Taken out back to front, reached front to
                                // back (as `submit`'s completion thread).
                                let lead = leading(&seen(&items));
                                let mut taken: Vec<Item> =
                                    lead.iter().rev().map(|&i| items.remove(i)).collect();
                                taken.reverse();
                                for item in taken {
                                    let Item::Reach {
                                        fence,
                                        value,
                                        needs,
                                    } = item
                                    else {
                                        unreachable!()
                                    };
                                    reach(fence, value, &needs, &done, &mut reached, &guarded);
                                }
                            }
                            continue;
                        }
                        if items.is_empty() {
                            continue;
                        }
                        match items.remove(0) {
                            Item::Work { id, queue, gpu } => {
                                if gpu {
                                    busy = Some((queue, id));
                                } else {
                                    done[id] = true;
                                }
                            }
                            Item::Reach {
                                fence,
                                value,
                                needs,
                            } => {
                                reach(fence, value, &needs, &done, &mut reached, &guarded);
                            }
                        }
                    }
                }
            }
            assert!(ahead > 50, "seed {seed}: only {ahead} signals got ahead");
        }
    }
}
