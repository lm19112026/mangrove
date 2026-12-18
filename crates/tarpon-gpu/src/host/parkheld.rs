//! `TARPON_PARK_HELD=1` (off by default, read per flight, `TARPON_AB`-capable):
//! a flight prepared behind a landing that parks (`TARPON_LANDED_CPU_WAIT`,
//! `TARPON_NOLANE_STAGE_PARK`) is encoded at once by our D3D12 under a hold
//! (`TarponExecuteHeldParked`) and only its commit waits for the landing
//! (`TarponReleaseParked`), instead of waiting for the landing with its
//! whole Metal encoding. The GPU runs the same command buffers in the same
//! order (the flights in the air, the landing's staging copies, the view
//! writes the landing made, then this flight); only the CPU time of the
//! encoding moves ahead.
//!
//! Exactness, by what the encoding reads:
//! - the lists' commands are closed before the park;
//! - the view and heap writes queued for a batch's head are left to the
//!   release batch (our D3D12, `submit::release_parked`), which commits
//!   ahead of the held work, where the old flow encoded them at the head of
//!   the flight after the landing;
//! - direct memory's arena mappings and refresh copies (`direct::launching`)
//!   run at the release, in their old place ahead of the flight;
//! - encodes that need the GPU done first (CPU reads of records, CPU clears,
//!   a present, a tile mapping waited on the CPU) wait for the release in
//!   our D3D12 (`wait_for_release`), lending the encoder lock to the release
//!   path. Counted, not a fallback: the flight is then encoded as late as
//!   before.
//!
//! One hold at a time. A flight that cannot be held falls back to the
//! parked path (counted by reason in [`Why`]).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue;
use windows::core::{HRESULT, Interface};

#[cfg(not(test))]
static SWITCH: crate::ab::Switch = crate::ab::Switch::new("TARPON_PARK_HELD");

/// Tests: 0 as the environment says, 1 off, 2 on.
#[cfg(test)]
pub(crate) static TEST_PARK_HELD: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether a flight parked now is held (read per flight; a flip is safe: a
/// hold under way is released as usual).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    return TEST_PARK_HELD.load(Ordering::Acquire) == 2;
    #[cfg(not(test))]
    {
        SWITCH.on() && super::overlap::landed_cpu_wait() && calls().is_some()
    }
}

/// Why a parked flight was not held (or not as planned), for the report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Early-pump waits at its head.
    Waits,
    /// A flight cut over two queues.
    Plan,
    /// On the second host queue.
    Async,
    /// Our D3D12 says its encodes read state a landing changes
    /// (`TarponParkHeldReady`).
    #[cfg_attr(test, allow(dead_code))]
    Unready,
    /// A hold lasts already (this one's, or `TARPON_LAUNCH_HELD`'s).
    OneHold,
    /// Another job is parked ahead of it.
    NotFirst,
    /// The lane-1 gate.
    Gate,
    /// Our D3D12 refused the hold.
    Refused,
    /// The landing came before `tarpon-launch` began the hold: launched as
    /// a plain flight.
    Late,
    /// A hold waited over 2 s: released by the watchdog (exact order).
    Watchdog,
    /// Our D3D12 has no staging queue registered (`TarponSetStagingQueue`):
    /// a hold would hold the landing's own staging copies back.
    #[allow(dead_code)]
    Unregistered,
}

const WHYS: usize = 11;

/// What the report counts.
#[derive(Clone, Copy)]
enum C {
    Holds,
    Released,
    EncodeAheadUs,
    ReleaseCommitUs,
    ReleasedEncoding,
    Watchdog,
    /// Early-pump waits issued at a release instead of at the launch.
    WaitsMoved,
    /// Of those, waits for a value at or below the landing's.
    WaitsAtOrBelow,
    /// Of those, waits for a value above the landing's (expected 0).
    WaitsAbove,
    /// Parked holds released by the watchdog's recover release.
    Recovered,
    Total,
}

static COUNTS: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
static FALLBACKS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
/// Reasons that applied to a flight besides the one `eligible` returned.
static ALSO: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
/// Holds begun and not released (at most one is ever meant).
static IN_AIR: AtomicU64 = AtomicU64::new(0);

fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn note(why: Why) {
    FALLBACKS[why as usize].fetch_add(1, Ordering::Relaxed);
}

/// Holds begun and not released yet.
pub(crate) fn in_air() -> u64 {
    IN_AIR.load(Ordering::Acquire)
}

type Begin = unsafe extern "system" fn(*mut std::ffi::c_void) -> HRESULT;
type HoldState = unsafe extern "system" fn() -> u32;
type Ready = unsafe extern "system" fn() -> u32;
type BypassBegin = unsafe extern "system" fn() -> u32;
type BypassEnd = unsafe extern "system" fn(u32);
type Counts = unsafe extern "system" fn(*mut u64);

/// Our D3D12's calls (`TarponExecuteHeldParked`, `TarponReleaseParked`, ...).
#[cfg_attr(test, allow(dead_code))]
struct Calls {
    begin: Begin,
    release: Begin,
    state: HoldState,
    ready: Ready,
    release_recover: Begin,
    bypass_begin: BypassBegin,
    bypass_end: BypassEnd,
    counts: Counts,
    /// `TarponParkPoolCounts` (the pool wait and its loans); optional.
    pool_counts: Option<Counts>,
}

#[allow(clippy::missing_transmute_annotations)]
fn calls() -> Option<&'static Calls> {
    static FOUND: OnceLock<Option<Calls>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            // SAFETY: module queries with NUL-terminated names; each export has
            // the signature its type names.
            unsafe {
                let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
                if module.is_null() {
                    return None;
                }
                macro_rules! get {
                    ($n:expr) => {
                        std::mem::transmute(GetProcAddress(module, $n.as_ptr().cast())?)
                    };
                }
                Some(Calls {
                    begin: get!(c"TarponExecuteHeldParked"),
                    release: get!(c"TarponReleaseParked"),
                    state: get!(c"TarponHoldState"),
                    ready: get!(c"TarponParkHeldReady"),
                    release_recover: get!(c"TarponReleaseParkedRecover"),
                    bypass_begin: get!(c"TarponBypassBegin"),
                    bypass_end: get!(c"TarponBypassEnd"),
                    counts: get!(c"TarponParkHeldCounts"),
                    pool_counts: GetProcAddress(module, c"TarponParkPoolCounts".as_ptr().cast())
                        .map(|f| std::mem::transmute::<unsafe extern "system" fn() -> isize, Counts>(f)),
                })
            }
        })
        .as_ref()
}

/// Whether early-pump waits stop a flight from being held. Waits on the
/// one host queue's own fence (`!is_async`, no second host queue: `TARPON_ASYNC_COMPUTE` off) are met by
/// commit order and are issued at the release (see [`d3d12_release`]); any
/// other wait may be a GPU wait our D3D12 encodes at encode time, which
/// needs its own proof.
pub(crate) fn waits_block(job_is_async: bool, waits: &[crate::hold::InAir], has_async_queue: bool) -> bool {
    !waits.is_empty() && (job_is_async || has_async_queue || waits.iter().any(|w| w.is_async))
}

/// Whether a flight with these properties may be held now (`None`), or why
/// not. `waits`: [`waits_block`]. `other_holds`: `TARPON_LAUNCH_HELD`'s
/// count. Every reason is evaluated; the first one in the order below is
/// returned and the others are counted as `also`, so the next blocker is
/// never hidden behind the first one.
pub(crate) fn eligible(
    waits: bool,
    plan: bool,
    is_async: bool,
    gate: bool,
    parked_empty: bool,
    other_holds: u64,
) -> Option<Why> {
    let mut reasons: Vec<Why> = Vec::new();
    if waits {
        reasons.push(Why::Waits);
    }
    if plan {
        reasons.push(Why::Plan);
    }
    if is_async {
        reasons.push(Why::Async);
    }
    if gate {
        reasons.push(Why::Gate);
    }
    if !parked_empty {
        reasons.push(Why::NotFirst);
    }
    let one_hold = in_air() != 0 || other_holds != 0;
    #[cfg(not(test))]
    {
        match calls() {
            None => reasons.push(Why::Refused),
            Some(c) => {
                // SAFETY: our D3D12's exports, no arguments.
                unsafe {
                    let busy = (c.state)() != 0;
                    let ready = (c.ready)();
                    if one_hold || busy {
                        reasons.push(Why::OneHold);
                    }
                    match ready {
                        0 => {}
                        3 => reasons.push(Why::Unregistered),
                        _ => reasons.push(Why::Unready),
                    }
                }
            }
        }
    }
    #[cfg(test)]
    if one_hold {
        reasons.push(Why::OneHold);
    }
    let first = reasons.first().copied();
    for why in reasons.iter().skip(1) {
        ALSO[*why as usize].fetch_add(1, Ordering::Relaxed);
    }
    first
}

/// Where a parked flight's hold stands, between `tarpon-launch` (which
/// begins it and encodes) and the thread that lands the flight ahead (which
/// releases it). All transitions under one mutex that is never held across
/// a call into our D3D12.
pub(crate) struct ParkHold {
    m: Mutex<St>,
    cv: Condvar,
    /// The flight's fence value and queue, for the release's work.
    pub(crate) value: u64,
    pub(crate) is_async: bool,
    /// The early-pump waits of the flight, issued at the release (after
    /// `direct::launching`, their old place) instead of at the launch.
    waits: Vec<crate::hold::InAir>,
    /// The landing the hold waits for (its flight fence value).
    landing: u64,
    /// The release issued the waits: `tarpon-launch` must not issue them too.
    waits_issued: std::sync::atomic::AtomicBool,
    /// The watchdog released the hold (once).
    recovered: std::sync::atomic::AtomicBool,
}

#[derive(Default)]
struct St {
    phase: Phase,
    released: bool,
    claimed: bool,
    begun_at: Option<Instant>,
    encoded_at: Option<Instant>,
}

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    /// `tarpon-launch` has yet to begin the hold.
    #[default]
    Queued,
    /// Our D3D12 holds (the flight is being encoded).
    Holding,
    /// Encoded and signalled, held.
    Encoded,
    /// Not held (late, refused): `tarpon-launch` goes on as for a plain
    /// parked flight once released.
    NotHeld,
}

/// What `tarpon-launch` does after [`ParkHold::begin`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Began {
    /// Encode now, held.
    Held,
    /// The landing came already: launch as a plain flight at once.
    Late,
    /// Our D3D12 refused: wait for the release ([`ParkHold::wait_released`]),
    /// then launch as a plain flight.
    Refused,
}

/// What the releasing thread did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Released {
    /// It released the hold itself.
    Done,
    /// `tarpon-launch` has not begun: it will see the flag and go on plain.
    Flagged,
    /// Not held (refused, late) or released by the other side already.
    Nothing,
}

impl ParkHold {
    #[allow(dead_code)]
    pub(crate) fn new(value: u64, is_async: bool) -> std::sync::Arc<ParkHold> {
        ParkHold::with_waits(value, is_async, Vec::new(), 0)
    }

    /// A hold of the flight `value` whose early-pump `waits` are issued at its
    /// release, behind the landing of `landing`.
    pub(crate) fn with_waits(
        value: u64,
        is_async: bool,
        waits: Vec<crate::hold::InAir>,
        landing: u64,
    ) -> std::sync::Arc<ParkHold> {
        std::sync::Arc::new(ParkHold {
            m: Mutex::new(St::default()),
            cv: Condvar::new(),
            value,
            is_async,
            waits,
            landing,
            waits_issued: std::sync::atomic::AtomicBool::new(false),
            recovered: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Whether the release already issued the flight's waits.
    pub(crate) fn waits_issued(&self) -> bool {
        self.waits_issued.load(Ordering::Acquire)
    }

    /// Marks the watchdog's release; true the first time only.
    pub(crate) fn mark_recovered(&self) -> bool {
        !self.recovered.swap(true, Ordering::AcqRel)
    }

    /// Whether the watchdog released this hold already.
    pub(crate) fn recovered(&self) -> bool {
        self.recovered.load(Ordering::Acquire)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, St> {
        self.m.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// On `tarpon-launch`, before the flight's lists: begins the hold with
    /// `begin` (our D3D12's, true where it holds), unless the landing came
    /// already. `release` releases an empty hold begun just as the landing
    /// came.
    pub(crate) fn begin(&self, begin: impl FnOnce() -> bool, release: impl FnOnce()) -> Began {
        {
            let mut s = self.lock();
            if s.released {
                s.phase = Phase::NotHeld;
                note(Why::Late);
                return Began::Late;
            }
        }
        let holding = begin();
        let mut s = self.lock();
        if !holding {
            s.phase = Phase::NotHeld;
            note(Why::Refused);
            return Began::Refused;
        }
        IN_AIR.fetch_add(1, Ordering::AcqRel);
        add(C::Holds, 1);
        s.begun_at = Some(Instant::now());
        if s.released {
            // The landing came while the hold began: nothing to hold for.
            s.phase = Phase::NotHeld;
            s.claimed = true;
            drop(s);
            release();
            IN_AIR.fetch_sub(1, Ordering::AcqRel);
            note(Why::Late);
            return Began::Late;
        }
        s.phase = Phase::Holding;
        Began::Held
    }

    /// On `tarpon-launch`, after the flight's lists and signal were given to
    /// the held queue: if the landing came meanwhile and nobody released,
    /// releases now.
    pub(crate) fn encoded(&self, release: impl FnOnce() -> bool) {
        let mut s = self.lock();
        if s.phase != Phase::Holding {
            return;
        }
        s.phase = Phase::Encoded;
        s.encoded_at = Some(Instant::now());
        if s.released && !s.claimed {
            s.claimed = true;
            drop(s);
            self.finish(release, false);
        }
    }

    /// The landing is done: marks it, and releases the hold if one stands.
    /// Never blocks on `tarpon-launch`.
    pub(crate) fn release_now(&self, release: impl FnOnce() -> bool) -> Released {
        let mut s = self.lock();
        s.released = true;
        self.cv.notify_all();
        match s.phase {
            Phase::Holding | Phase::Encoded if !s.claimed => {
                s.claimed = true;
                let encoding = s.phase == Phase::Holding;
                drop(s);
                self.finish(release, encoding);
                Released::Done
            }
            Phase::Queued => Released::Flagged,
            _ => Released::Nothing,
        }
    }

    fn finish(&self, release: impl FnOnce() -> bool, still_encoding: bool) {
        let now = Instant::now();
        {
            let s = self.lock();
            if let Some(b) = s.begun_at {
                // Encode time moved ahead of the release: all of it where
                // encoded already, else up to the release.
                let until = s.encoded_at.unwrap_or(now).min(now);
                add(C::EncodeAheadUs, until.saturating_duration_since(b).as_micros() as u64);
            }
        }
        if still_encoding {
            add(C::ReleasedEncoding, 1);
        }
        release();
        add(C::ReleaseCommitUs, now.elapsed().as_micros() as u64);
        add(C::Released, 1);
        IN_AIR.fetch_sub(1, Ordering::AcqRel);
    }

    /// Refused: `tarpon-launch` waits here for the landing.
    pub(crate) fn wait_released(&self) {
        let mut s = self.lock();
        while !s.released {
            s = self.cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Whether the landing came.
    #[cfg(test)]
    pub(crate) fn is_released(&self) -> bool {
        self.lock().released
    }
}

/// The real hold begin: our D3D12 holds `queue` from now on.
pub(crate) fn d3d12_begin(queue: &ID3D12CommandQueue) -> bool {
    #[cfg(test)]
    if let Some(f) = TEST_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).begin {
        return f();
    }
    let Some(c) = calls() else { return false };
    // SAFETY: our queue.
    unsafe { (c.begin)(queue.as_raw()) == HRESULT(0) }
}

/// The release of the hold of the flight `value` on `queue`: in its old
/// place, direct memory's mappings and copies first (`direct::launching`),
/// then the early-pump `waits` (the old order: launching, waits, lists), the
/// queued view writes and the release in our D3D12 after, all past the hold
/// on this thread. `recover`: a watchdog's release (items in exact order).
pub(crate) fn d3d12_release(
    queue: &ID3D12CommandQueue,
    value: u64,
    waits: &[(&windows::Win32::Graphics::Direct3D12::ID3D12Fence, u64)],
    recover: bool,
) -> bool {
    #[cfg(test)]
    if let Some(f) = TEST_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).release {
        return f();
    }
    let Some(c) = calls() else { return false };
    // SAFETY: our exports.
    let prev = unsafe { (c.bypass_begin)() };
    if crate::direct::enabled() {
        crate::direct::launching(queue, value);
    }
    for (fence, v) in waits {
        // SAFETY: a live fence of ours; past the hold on this thread.
        if let Err(e) = unsafe { queue.Wait(*fence, *v) } {
            tracing::warn!(error = %e, "early-pump fence wait failed");
        }
    }
    // SAFETY: our queue.
    let ok = unsafe {
        let f = if recover { c.release_recover } else { c.release };
        f(queue.as_raw()) == HRESULT(0)
    };
    // SAFETY: ends what `bypass_begin` began, on this thread.
    unsafe { (c.bypass_end)(prev) };
    ok
}

/// Releases `ph`'s hold on the host queue of its flight (the landing is done).
pub(crate) fn release(ph: &ParkHold) -> Released {
    ph.release_now(|| release_on_host(ph, false))
}

/// The watchdog's release of `ph` (the landing did not come in 2 s): the
/// landing is left alone and completes by itself once its staging copies are
/// committed; our D3D12 commits what other queues sent first. Once per hold.
pub(crate) fn release_recover(ph: &ParkHold) -> Released {
    if !ph.mark_recovered() {
        return Released::Nothing;
    }
    let r = ph.release_now(|| release_on_host(ph, true));
    if r == Released::Done {
        add(C::Recovered, 1);
    }
    r
}

/// The release of `ph`'s hold on the host queue.
pub(crate) fn release_on_host(ph: &ParkHold, recover: bool) -> bool {
    let Some(host) = super::host() else { return false };
    let queue = if ph.is_async {
        host.async_queue().unwrap_or_else(|| host.queue())
    } else {
        host.queue()
    };
    let waits: Vec<_> = ph
        .waits
        .iter()
        .map(|w| {
            let fence = if w.is_async {
                host.async_fence().unwrap_or(&host.fence)
            } else {
                &host.fence
            };
            (fence, w.queue_fence_value)
        })
        .collect();
    if !waits.is_empty() && !ph.waits_issued.swap(true, Ordering::AcqRel) {
        add(C::WaitsMoved, waits.len() as u64);
        for w in &ph.waits {
            let c = if w.queue_fence_value <= ph.landing { C::WaitsAtOrBelow } else { C::WaitsAbove };
            add(c, 1);
        }
        d3d12_release(&queue, ph.value, &waits, recover)
    } else {
        d3d12_release(&queue, ph.value, &[], recover)
    }
}

/// Tests: replacement for our D3D12's begin and release.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct Hooks {
    pub(crate) begin: Option<fn() -> bool>,
    pub(crate) release: Option<fn() -> bool>,
}
#[cfg(test)]
pub(crate) static TEST_HOOKS: Mutex<Hooks> = Mutex::new(Hooks { begin: None, release: None });

/// The report's line, per frame over `frames`; none without holds or
/// fallbacks since the last. Also drains our D3D12's counters.
pub(crate) fn log(frames: f64) {
    let c = COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let f = FALLBACKS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let mut d = [0u64; 26];
    if let Some(calls) = calls() {
        // SAFETY: 26 writable values.
        unsafe { (calls.counts)(d.as_mut_ptr()) };
    }
    // The pool wait and its loans (`TARPON_PARK_LEND_POOL`, `TARPON_PARK_STREAM`) and the pool's own time.
    let mut pl = [0u64; 32];
    if let Some(f) = calls().and_then(|c| c.pool_counts) {
        // SAFETY: 32 writable values.
        unsafe { f(pl.as_mut_ptr()) };
    }
    pool_log(&pl, frames);
    if c.iter().chain(&f).chain(&d).all(|&n| n == 0) {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    let released = c[C::Released as usize];
    let names = [
        "waits", "plan", "async", "unready", "one-hold", "not-first", "gate", "refused", "late", "watchdog",
        "unregistered",
    ];
    let also: Vec<String> = ALSO
        .iter()
        .map(|c| c.swap(0, Ordering::Relaxed))
        .zip(names)
        .filter(|(n, _)| *n != 0)
        .map(|(n, name)| format!("{name} {:.2}", per(n)))
        .collect();
    let why: Vec<String> = f
        .iter()
        .zip(names)
        .filter(|(n, _)| **n != 0)
        .map(|(n, name)| format!("{name} {:.2}", per(*n)))
        .collect();
    tracing::info!(
        "park-held (TARPON_PARK_HELD=1) per frame: {:.2} holds, {:.1} ms of encode moved ahead of the release, \
         release to commit {:.2} ms ({:.0} us a release; {:.2} released while still encoding), \
         fallbacks [{}] (also applied [{}]), watchdog fires {:.2} (recovered {:.2}); waits moved to the release {:.2} \
         ({:.2} at or below the landing value, {:.2} above, expected 0), {:.2} event boundaries put in at the release; our D3D12: {:.2} staging commits past the hold, {:.2} lent locks, \
         {:.2} release batches, {:.2} encoder waits in the hold, {:.1} ms exempt lock wait, {:.2} lent waits skipped (must be 0; {:.2} more are the release path's own tile mappings, which bypass the hold: expected), {:.2} foreign held (must be 0), {:.2} recovered by the d3d12 side; \
         TARPON_D3D12_PARK_PARALLEL: {:.2} submissions encoded in {:.2} parts under a park hold, kept on one thread {:.2} (lists can drain: {}), {:.2} (not a park hold of the queue), {:.2} (other: switch off, encoder waiting, bypassing thread), \
         held encode wall {:.1} ms cut ({:.2} each) and {:.1} ms on one thread ({:.2} each), items put in out of order {:.2} (must be 0)",
        per(c[C::Holds as usize]),
        c[C::EncodeAheadUs as usize] as f64 / 1e3 / frames,
        c[C::ReleaseCommitUs as usize] as f64 / 1e3 / frames,
        c[C::ReleaseCommitUs as usize] as f64 / released.max(1) as f64,
        per(c[C::ReleasedEncoding as usize]),
        why.join(", "),
        also.join(", "),
        per(c[C::Watchdog as usize]),
        per(c[C::Recovered as usize]),
        per(c[C::WaitsMoved as usize]),
        per(c[C::WaitsAtOrBelow as usize]),
        per(c[C::WaitsAbove as usize]),
        per(d[8]),
        per(d[0]),
        per(d[1]),
        per(d[2]),
        per(d[3]),
        d[5] as f64 / 1e3 / frames,
        per(d[4]),
        per(d[18]),
        per(d[6]),
        per(d[7]),
        per(d[9]),
        per(d[10]),
        per(d[11]),
        [
            "indirect on the CPU",
            "counted indirect",
            "no plain pipeline",
            "geometry draw without a job",
            "no buffer span",
            "CPU UAV clear",
        ]
        .iter()
        .zip(&d[20..26])
        .filter(|(_, n)| **n != 0)
        .map(|(name, n)| format!("{:.2} {name}", per(*n)))
        .collect::<Vec<_>>()
        .join(", "),
        per(d[12]),
        per(d[13]),
        d[15] as f64 / 1e3 / frames,
        d[15] as f64 / 1e3 / d[9].max(1) as f64,
        d[16] as f64 / 1e3 / frames,
        d[16] as f64 / 1e3 / d[17].max(1) as f64,
        per(d[14]),
    );
    let _ = C::Total;
}

/// The line of the pool wait (M5), the loans, the first RT piece's place in the held flight (M7) and the pool's
/// time split (M6), per real frame over `frames`; none where nothing was counted.
fn pool_log(pl: &[u64; 32], frames: f64) {
    let (early_pieces, early_calls) = crate::external::take_early_asks();
    if early_calls != 0 {
        tracing::info!(
            "TARPON_PREENCODE_ASK_EARLY per frame: {:.2} RT pieces asked in {:.2} releases of held segments to the flight preparation",
            early_pieces as f64 / frames,
            early_calls as f64 / frames
        );
    }
    let (seen, launch_asked) = crate::external::take_settled_census();
    let lead = crate::external::take_lead_ms();
    if seen.iter().any(|&(_, c)| c != 0) {
        tracing::info!(
            "TARPON_PREENCODE_ASK_EARLY census per frame: RT pieces in the lists of title submissions when settled: \
             direct queue {:.2} in {:.2} submissions, compute queue {:.2} in {:.2}, other {:.2} in {:.2}; asked for \
             at the release by the held queues {:.2} (above); asked for in submit_launch after that {:.2}; lead time per piece: settle -> release {:.2} ms, \
             release -> where submit_launch asks {:.2} ms",
            seen[0].0 as f64 / frames,
            seen[0].1 as f64 / frames,
            seen[1].0 as f64 / frames,
            seen[1].1 as f64 / frames,
            seen[2].0 as f64 / frames,
            seen[2].1 as f64 / frames,
            early_pieces as f64 / frames,
            launch_asked as f64 / frames,
            lead.0,
            lead.1,
        );
    }
    if pl.iter().all(|&n| n == 0) {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    let ms = |us: u64| us as f64 / 1e3 / frames;
    let avg = |us: u64, n: u64| us as f64 / 1e3 / n.max(1) as f64;
    tracing::info!(
        "park-pool per frame: loans: {:.2} begun ({:.1} ms lent), borrowed by staging {:.2}, by the release {:.2}, \
         release refused {:.2} (TARPON_PARK_STREAM off), {:.2} waits where another part was still running, {:.2} released while lent, \
         {:.2} pieces taken after the release; \
         M5 take: {:.2} RT pieces taken, {:.2} after a wait for the pool ({:.1} ms waited, {:.1} ms a wait), \
         ready ahead of the take {:.2} ({:.1} ms ahead each), abort before an in-place piece {:.1} ms; \
         per piece asked and taken ({:.2}): ask to pool begin {:.1} ms, encode {:.1} ms, ask to take {:.1} ms; \
         M7 first RT piece of a held flight ({:.2} flights, {:.2} RT pieces under holds): {:.1} command buffers in the hold, {:.1} ms after the hold began; \
         M6 pool ({:.2} pieces): lock wait {:.1} ms, inputs {:.1} ms, command buffer {:.1} ms, begin {:.1} ms, run {:.1} ms, end {:.1} ms, abort {:.1} ms, idle {:.1} ms",
        per(pl[0]),
        ms(pl[1]),
        per(pl[2]),
        per(pl[3]),
        per(pl[4]),
        per(pl[5]),
        per(pl[29]),
        per(pl[30]),
        per(pl[6]),
        per(pl[7]),
        ms(pl[8]),
        avg(pl[8], pl[7]),
        per(pl[10]),
        avg(pl[9], pl[10]),
        ms(pl[28]),
        per(pl[14]),
        avg(pl[11], pl[14]),
        avg(pl[12], pl[14]),
        avg(pl[13], pl[14]),
        per(pl[15]),
        per(pl[18]),
        pl[16] as f64 / pl[15].max(1) as f64,
        avg(pl[17], pl[15]),
        per(pl[19]),
        ms(pl[20]),
        ms(pl[21]),
        ms(pl[22]),
        ms(pl[23]),
        ms(pl[24]),
        ms(pl[25]),
        ms(pl[26]),
        ms(pl[27]),
    );
}

/// Tests: holds begun, released, watchdog fires and recoveries so far (not
/// drained).
#[cfg(test)]
pub(crate) fn test_counts() -> [u64; 8] {
    let c = |i: C| COUNTS[i as usize].load(Ordering::Relaxed);
    [
        c(C::Holds),
        c(C::Released),
        c(C::Watchdog),
        c(C::Recovered),
        c(C::WaitsMoved),
        c(C::WaitsAtOrBelow),
        c(C::WaitsAbove),
        FALLBACKS[Why::Waits as usize].load(Ordering::Relaxed),
    ]
}

/// Tests: zeroes the counters [`test_counts`] reads.
#[cfg(test)]
pub(crate) fn test_reset_counts() {
    for c in COUNTS.iter().chain(FALLBACKS.iter()) {
        c.store(0, Ordering::Relaxed);
    }
}

/// Tests: our D3D12's park counters (`TarponParkHeldCounts`), drained.
#[cfg(test)]
pub(crate) fn test_d3d12_counts() -> [u64; 26] {
    let mut d = [0u64; 26];
    if let Some(calls) = calls() {
        // SAFETY: 26 writable values.
        unsafe { (calls.counts)(d.as_mut_ptr()) };
    }
    d
}

/// A hold waited over 2 s (a landing that did not come).
pub(crate) fn note_watchdog() {
    add(C::Watchdog, 1);
    note(Why::Watchdog);
}

/// How long a hold may wait for its landing before it is let go.
pub(crate) const LIMIT: std::time::Duration = std::time::Duration::from_secs(2);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    /// One test at a time (the counters and `IN_AIR` are process-wide).
    static ONE: Mutex<()> = Mutex::new(());

    fn one() -> std::sync::MutexGuard<'static, ()> {
        ONE.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Runs `f` on a thread and fails if it takes over `secs`.
    fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
        rx.recv_timeout(Duration::from_secs(secs)).expect("deadlock: timed out")
    }

    #[test]
    fn the_landing_before_the_hold_begins_launches_a_plain_flight() {
        let _o = one();
        let ph = ParkHold::new(1, false);
        assert_eq!(release_now_with(&ph, || true), Released::Flagged);
        assert_eq!(ph.begin(|| panic!("no hold begins"), || {}), Began::Late);
        assert_eq!(in_air(), 0);
    }

    #[test]
    fn one_release_whatever_the_order_and_never_before_the_hold() {
        let _o = one();
        for round in 0..200 {
            let ph = ParkHold::new(round, false);
            let log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
            let releases = Arc::new(AtomicUsize::new(0));
            let (l1, r1, p1) = (log.clone(), releases.clone(), ph.clone());
            // tarpon-launch: begin, encode, signal, encoded.
            let worker = std::thread::spawn(move || {
                let l = l1.clone();
                let r = r1.clone();
                let began = p1.begin(
                    || {
                        l.lock().unwrap().push("begin");
                        true
                    },
                    || {
                        r.fetch_add(1, Ordering::SeqCst);
                    },
                );
                if began == Began::Held {
                    l1.lock().unwrap().push("encode");
                    let r = r1.clone();
                    let l = l1.clone();
                    p1.encoded(move || {
                        l.lock().unwrap().push("release-by-worker");
                        r.fetch_add(1, Ordering::SeqCst);
                        true
                    });
                }
                began
            });
            let (l2, r2, p2) = (log.clone(), releases.clone(), ph.clone());
            // The landing thread.
            let lander = std::thread::spawn(move || {
                if round % 2 == 0 {
                    std::thread::yield_now();
                }
                p2.release_now(|| {
                    l2.lock().unwrap().push("release-by-landing");
                    r2.fetch_add(1, Ordering::SeqCst);
                    true
                })
            });
            let began = within(5, move || worker.join().unwrap());
            let released = within(5, move || lander.join().unwrap());
            let log = log.lock().unwrap().clone();
            let n = releases.load(Ordering::SeqCst);
            match (began, released) {
                // Landing first (flag), the worker saw it: no hold, no release.
                (Began::Late, Released::Flagged | Released::Nothing) if !log.contains(&"begin") => {
                    assert_eq!(n, 0, "{log:?}");
                }
                // The hold had begun when the landing came: released once.
                _ => assert_eq!(n, 1, "{began:?} {released:?} {log:?}"),
            }
            if let Some(r) = log.iter().position(|e| e.starts_with("release")) {
                assert!(log[..r].contains(&"begin"), "released before the hold: {log:?}");
            }
            assert_eq!(in_air(), 0, "{log:?}");
        }
    }

    #[test]
    fn no_deadlock_with_an_encode_that_waits_for_the_release() {
        let _o = one();
        // The encode stands in wait_for_release (state 2) until the release
        // is made; the landing thread must release without waiting for it.
        let ph = ParkHold::new(5, false);
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (g1, p1) = (gate.clone(), ph.clone());
        let worker = std::thread::spawn(move || {
            assert_eq!(p1.begin(|| true, || {}), Began::Held);
            // "wait_for_release": blocked until the releaser says so.
            let (m, cv) = &*g1;
            let mut done = m.lock().unwrap();
            while !*done {
                done = cv.wait(done).unwrap();
            }
            drop(done);
            p1.encoded(|| true);
        });
        // Let the worker reach the wait.
        while in_air() == 0 {
            std::thread::yield_now();
        }
        let g2 = gate.clone();
        let released = within(5, move || {
            release_now_with(&ph, move || {
                let (m, cv) = &*g2;
                *m.lock().unwrap() = true;
                cv.notify_all();
                true
            })
        });
        assert_eq!(released, Released::Done);
        within(5, move || worker.join().unwrap());
        assert_eq!(in_air(), 0);
    }

    #[test]
    fn early_pump_waits_on_the_one_host_queue_do_not_block_a_hold_others_do() {
        use crate::hold::InAir;
        let own = [InAir { is_async: false, queue_fence_value: 5 }];
        let other = [InAir { is_async: true, queue_fence_value: 5 }];
        // No waits: nothing blocks.
        assert!(!waits_block(false, &[], false));
        // The host queue's own fence, no second host queue: met by commit order.
        assert!(!waits_block(false, &own, false));
        assert_eq!(eligible(waits_block(false, &own, false), false, false, false, true, 0), None);
        // A wait on the other host queue's fence, a flight on it, or a second
        // queue that exists: kept as `Waits`.
        assert!(waits_block(false, &other, true));
        assert!(waits_block(true, &own, true));
        assert!(waits_block(false, &own, true));
        assert_eq!(
            eligible(waits_block(false, &other, true), false, false, false, true, 0),
            Some(Why::Waits)
        );
    }

    #[test]
    fn every_reason_is_counted_not_only_the_first() {
        let _o = one();
        for c in &ALSO {
            c.store(0, Ordering::Relaxed);
        }
        // Waits first, plan and gate also apply.
        assert_eq!(eligible(true, true, false, true, true, 0), Some(Why::Waits));
        assert_eq!(ALSO[Why::Waits as usize].load(Ordering::Relaxed), 0);
        assert_eq!(ALSO[Why::Plan as usize].load(Ordering::Relaxed), 1);
        assert_eq!(ALSO[Why::Gate as usize].load(Ordering::Relaxed), 1);
        assert_eq!(ALSO[Why::NotFirst as usize].load(Ordering::Relaxed), 0);
        assert_eq!(eligible(false, false, false, false, false, 1), Some(Why::NotFirst));
        assert_eq!(ALSO[Why::OneHold as usize].load(Ordering::Relaxed), 1);
        for c in &ALSO {
            c.store(0, Ordering::Relaxed);
        }
    }

    #[test]
    fn the_watchdog_releases_a_hold_once() {
        let _o = one();
        let ph = ParkHold::new(13, false);
        assert_eq!(ph.begin(|| true, || {}), Began::Held);
        ph.encoded(|| true);
        assert!(!ph.recovered());
        assert!(ph.mark_recovered());
        assert!(!ph.mark_recovered(), "the second call is not a first");
        // The landing that comes later finds the hold released already.
        assert_eq!(release_now_with(&ph, || true), Released::Done);
        assert_eq!(release_now_with(&ph, || panic!("released twice")), Released::Nothing);
        assert_eq!(in_air(), 0);
    }

    #[test]
    fn at_most_one_hold() {
        let _o = one();
        assert_eq!(eligible(false, false, false, false, true, 0), None);
        let ph = ParkHold::new(7, false);
        assert_eq!(ph.begin(|| true, || {}), Began::Held);
        assert_eq!(in_air(), 1);
        assert_eq!(eligible(false, false, false, false, true, 0), Some(Why::OneHold));
        assert_eq!(eligible(false, false, false, false, false, 0), Some(Why::NotFirst));
        assert_eq!(eligible(false, false, false, false, true, 1), Some(Why::OneHold));
        assert_eq!(release_now_with(&ph, || true), Released::Done);
        assert_eq!(in_air(), 0);
        assert_eq!(eligible(false, false, false, false, true, 0), None);
    }

    #[test]
    fn the_fallbacks_are_plain_parked_flights() {
        let _o = one();
        assert_eq!(eligible(true, false, false, false, true, 0), Some(Why::Waits));
        assert_eq!(eligible(false, true, false, false, true, 0), Some(Why::Plan));
        assert_eq!(eligible(false, false, true, false, true, 0), Some(Why::Async));
        assert_eq!(eligible(false, false, false, true, true, 0), Some(Why::Gate));
        // Refused by our D3D12: waits for the release, then goes plain.
        let ph = ParkHold::new(9, false);
        assert_eq!(ph.begin(|| false, || {}), Began::Refused);
        assert_eq!(in_air(), 0);
        let p2 = ph.clone();
        let waiter = std::thread::spawn(move || p2.wait_released());
        std::thread::sleep(Duration::from_millis(20));
        assert!(!ph.is_released());
        assert_eq!(release_now_with(&ph, || panic!("nothing held")), Released::Nothing);
        within(5, move || waiter.join().unwrap());
    }

    #[test]
    fn flipping_off_mid_run_leaves_a_hold_to_release_as_usual() {
        let _o = one();
        TEST_PARK_HELD.store(2, Ordering::Release);
        assert!(enabled());
        let ph = ParkHold::new(11, false);
        assert_eq!(ph.begin(|| true, || {}), Began::Held);
        TEST_PARK_HELD.store(1, Ordering::Release);
        assert!(!enabled());
        assert_eq!(release_now_with(&ph, || true), Released::Done);
        assert_eq!(in_air(), 0);
        TEST_PARK_HELD.store(0, Ordering::Release);
    }

    fn release_now_with(ph: &ParkHold, f: impl FnOnce() -> bool) -> Released {
        ph.release_now(f)
    }
}
