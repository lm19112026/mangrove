//! `TARPON_LAUNCH_WAITS=1` (off by default): every place on the flight
//! launch path that can wait for the GPU or for another flight, timed per
//! frame with the reason and the site, so a run names what keeps a flight
//! from reaching the Metal queue while the one before it is still running.
//! Counting only; with the switch off a guard costs one relaxed load.
//!
//! The d3d12 side (command buffers asked for and committed, the lane
//! drains, turns and holds inside `ExecuteCommandLists`) is
//! `tarpon-d3d12`'s own part list (`TARPON_D3D12_ENCODE_PROFILE`, which
//! this switch turns on too).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Whether the waits are timed.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_LAUNCH_WAITS"))
}

/// A wait on the launch path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Site {
    /// `Host::submitted`: held by a landing (the flight worker) or another
    /// submission while the launch asks for it.
    SubmittedLock,
    /// The sliding window: `max_flights` in the air (or the slot's pools
    /// busy), the oldest is landed before this one is prepared.
    WindowFull,
    /// Not prepared behind the flights in the air: they land first.
    LandBeforePrep,
    /// A landing the preparation or the launch asked for (`land_ahead`).
    LandAhead,
    /// The synchronous launch waits for the launch worker's queue to be
    /// empty (`wait_all_launched`).
    WaitAllLaunched,
    /// The queue's wait for a landing, asked of our D3D12 (`gpu_wait`).
    QueueWait,
    /// `ExecuteCommandLists` of the flight's lists, on the submit worker
    /// (synchronous launch) or on `tarpon-launch`: the encoding and the
    /// commits in our D3D12 included.
    ExecuteLists,
    /// The `Signal` and event set-up behind the lists.
    SignalAfter,
    /// Direct title memory's arena hand-off before the lists.
    DirectLaunching,
    /// Title memory made resident before the launch.
    MakeResident,
    /// `tarpon-launch` waits for a job (idle, not a stall).
    LaunchIdle,
    /// A held launch waits for its release.
    HeldRelease,
    /// The next preparation waits for our D3D12 to drain the head of the
    /// launch in progress (`wait_until_head_drained`).
    HeadDrained,
}

const SITES: usize = Site::HeadDrained as usize + 1;

const NAMES: [&str; SITES] = [
    "Host::submitted lock",
    "window full: landing the oldest flight",
    "landing the flights ahead before preparing",
    "landing asked for during preparation (land_ahead)",
    "waiting for the launch worker's queue (wait_all_launched)",
    "queue wait for a landing (gpu_wait)",
    "ExecuteCommandLists of the flight (encoding, commits)",
    "Signal and events after the lists",
    "direct title memory hand-off",
    "title memory made resident",
    "tarpon-launch idle for a job",
    "held launch waiting for its release",
    "waiting for the launch in progress to drain its head",
];

static NS: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static COUNT: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
static MAX_NS: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
/// Waits of more than [`SLOW_US`], where the time is the stall.
static SLOW: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];

/// What counts as a stall in the line: a wait of at least this long.
const SLOW_US: u64 = 500;

/// Times a wait until dropped (nothing with the switch off).
pub(crate) struct Timer(Option<(Site, Instant)>);

#[inline]
pub(crate) fn time(site: Site) -> Timer {
    Timer(on().then(|| (site, Instant::now())))
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some((site, started)) = self.0 {
            note(site, started.elapsed().as_nanos() as u64);
        }
    }
}

/// Counts a wait of `ns` at `site`.
pub(crate) fn note(site: Site, ns: u64) {
    let i = site as usize;
    NS[i].fetch_add(ns, Ordering::Relaxed);
    COUNT[i].fetch_add(1, Ordering::Relaxed);
    MAX_NS[i].fetch_max(ns, Ordering::Relaxed);
    if ns >= SLOW_US * 1000 {
        SLOW[i].fetch_add(1, Ordering::Relaxed);
    }
}

/// The line: per frame over `frames`, the sites that waited, longest total
/// first; none with the switch off. The counts are cleared either way.
fn take(frames: f64) -> Vec<(usize, f64, f64, f64, f64)> {
    let frames = frames.max(f64::MIN_POSITIVE);
    let mut out = Vec::new();
    for i in 0..SITES {
        let ns = NS[i].swap(0, Ordering::Relaxed);
        let n = COUNT[i].swap(0, Ordering::Relaxed);
        let max = MAX_NS[i].swap(0, Ordering::Relaxed);
        let slow = SLOW[i].swap(0, Ordering::Relaxed);
        if n > 0 {
            out.push((
                i,
                ns as f64 / 1e6 / frames,
                n as f64 / frames,
                max as f64 / 1e6,
                slow as f64 / frames,
            ));
        }
    }
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

fn line(parts: &[(usize, f64, f64, f64, f64)]) -> String {
    let text: Vec<String> = parts
        .iter()
        .map(|&(i, ms, n, max, slow)| {
            format!(
                "{} {ms:.2} ms ({n:.1} calls, longest {max:.2} ms, {slow:.1} over {SLOW_US} us)",
                NAMES[i]
            )
        })
        .collect();
    format!(
        "TARPON_LAUNCH_WAITS: launch path waits per frame: {}",
        if text.is_empty() {
            "none".to_string()
        } else {
            text.join("; ")
        }
    )
}

/// One landing site: where `finish_flight_locked` was called from, on which
/// thread: landings, microseconds, the longest in microseconds.
type Caller = (&'static str, u32, String, u64, u64, u64);

static CALLERS: std::sync::Mutex<Vec<Caller>> = std::sync::Mutex::new(Vec::new());

/// Times a landing of flights in the air asked for from `at`, by caller and
/// thread (`flights in the air` false: nothing is timed, nothing lands).
pub(crate) fn time_caller(at: &'static std::panic::Location<'static>, in_air: bool) -> CallerTimer {
    CallerTimer((on() && in_air).then(|| (at, Instant::now())))
}

pub(crate) struct CallerTimer(Option<(&'static std::panic::Location<'static>, Instant)>);

impl Drop for CallerTimer {
    fn drop(&mut self) {
        let Some((at, started)) = self.0 else { return };
        let us = started.elapsed().as_micros() as u64;
        let thread = std::thread::current()
            .name()
            .unwrap_or("unnamed")
            .to_string();
        let mut callers = CALLERS.lock().unwrap_or_else(|e| e.into_inner());
        match callers
            .iter_mut()
            .find(|c| c.0 == at.file() && c.1 == at.line() && c.2 == thread)
        {
            Some(c) => {
                c.3 += 1;
                c.4 += us;
                c.5 = c.5.max(us);
            }
            None => callers.push((at.file(), at.line(), thread, 1, us, us)),
        }
    }
}

/// The landings with flights in the air since the last line, per frame, by
/// caller (file:line) and thread, longest total first.
fn callers_line(frames: f64) -> Option<String> {
    let mut callers = std::mem::take(&mut *CALLERS.lock().unwrap_or_else(|e| e.into_inner()));
    if callers.is_empty() {
        return None;
    }
    let frames = frames.max(f64::MIN_POSITIVE);
    callers.sort_by_key(|c| std::cmp::Reverse(c.4));
    let text: Vec<String> = callers
        .iter()
        .map(|c| {
            format!(
                "{}:{} on {} {:.2} ms ({:.1} landings, longest {:.2} ms)",
                c.0.rsplit(['/', '\\']).next().unwrap_or(c.0),
                c.1,
                c.2,
                c.4 as f64 / 1e3 / frames,
                c.3 as f64 / frames,
                c.5 as f64 / 1e3
            )
        })
        .collect();
    Some(format!(
        "TARPON_LAUNCH_WAITS: landings of flights in the air per frame, by who asked: {}",
        text.join("; ")
    ))
}

/// Where the submit worker's wait for `Host::submitted` went, by what the
/// landing that held it was doing: nanoseconds per [`crate::host::flight`]
/// landing phase (at most [`LOCK_PHASES`]), then the part nobody's landing
/// accounts for (another holder: a preparation, a sync submission).
pub(crate) const LOCK_PHASES: usize = 8;
static LOCK_PHASE_NS: [AtomicU64; LOCK_PHASES] = [const { AtomicU64::new(0) }; LOCK_PHASES];
static LOCK_TOTAL_NS: AtomicU64 = AtomicU64::new(0);
static LOCK_WAITS: AtomicU64 = AtomicU64::new(0);
/// Since when the submit worker waits for the lock (ns since [`base`] plus
/// one); 0: it does not.
static WAITING_SINCE: AtomicU64 = AtomicU64::new(0);

fn base() -> Instant {
    static BASE: OnceLock<Instant> = OnceLock::new();
    *BASE.get_or_init(Instant::now)
}

fn ns_at(at: Instant) -> u64 {
    at.saturating_duration_since(base()).as_nanos() as u64 + 1
}

/// The submit worker begins to wait for `Host::submitted`.
pub(crate) fn lock_wait_begin() -> Option<Instant> {
    on().then(|| {
        let now = Instant::now();
        WAITING_SINCE.store(ns_at(now), Ordering::Release);
        now
    })
}

/// It has the lock: what it waited is counted.
pub(crate) fn lock_wait_end(begun: Option<Instant>) {
    if let Some(begun) = begun {
        WAITING_SINCE.store(0, Ordering::Release);
        LOCK_TOTAL_NS.fetch_add(begun.elapsed().as_nanos() as u64, Ordering::Relaxed);
        LOCK_WAITS.fetch_add(1, Ordering::Relaxed);
    }
}

/// A landing was in landing phase `phase` from `from` to `to`: the part of
/// it the submit worker waited through is that phase's.
pub(crate) fn lock_phase(phase: usize, from: Instant, to: Instant) {
    let since = WAITING_SINCE.load(Ordering::Acquire);
    if since == 0 {
        return;
    }
    let (from, to) = (ns_at(from).max(since), ns_at(to));
    if to > from {
        LOCK_PHASE_NS[phase.min(LOCK_PHASES - 1)].fetch_add(to - from, Ordering::Relaxed);
    }
}

/// The line for the lock wait per frame, by landing phase (`names`); none
/// where it did not wait.
pub(crate) fn lock_line(frames: f64, names: &[&str]) -> Option<String> {
    let frames = frames.max(f64::MIN_POSITIVE);
    let total = LOCK_TOTAL_NS.swap(0, Ordering::Relaxed);
    let waits = LOCK_WAITS.swap(0, Ordering::Relaxed);
    let phases: Vec<u64> = LOCK_PHASE_NS
        .iter()
        .map(|c| c.swap(0, Ordering::Relaxed))
        .collect();
    if !on() || waits == 0 {
        return None;
    }
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let known: u64 = phases.iter().sum();
    let mut parts: Vec<String> = names
        .iter()
        .zip(&phases)
        .filter(|(_, ns)| **ns > 0)
        .map(|(n, ns)| format!("a landing's {n} {:.2} ms", ms(*ns)))
        .collect();
    parts.push(format!(
        "no landing running {:.2} ms",
        ms(total.saturating_sub(known))
    ));
    Some(format!(
        "TARPON_LAUNCH_WAITS: the wait for Host::submitted per frame {:.2} ms ({:.1} waits), by what held it: {}",
        ms(total),
        waits as f64 / frames,
        parts.join(", ")
    ))
}

/// The frame report's line over `frames` frames.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    tracing::info!("{}", line(&take(frames)));
    if let Some(l) = callers_line(frames) {
        tracing::info!("{l}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A landing phase the waiter sat through is counted from the start of
    /// the wait only, and what no landing covers is the rest.
    #[test]
    fn lock_wait_is_split_by_the_phase_it_overlapped() {
        let _ = lock_line(1.0, &[]);
        WAITING_SINCE.store(0, Ordering::Release);
        let t0 = Instant::now();
        // Not waiting: not counted.
        lock_phase(2, t0, t0 + std::time::Duration::from_millis(3));
        assert_eq!(LOCK_PHASE_NS[2].load(Ordering::Relaxed), 0);
        // Waiting from t0 + 1 ms: of a phase from t0 to t0 + 4 ms, 3 ms count.
        WAITING_SINCE.store(
            ns_at(t0 + std::time::Duration::from_millis(1)),
            Ordering::Release,
        );
        lock_phase(2, t0, t0 + std::time::Duration::from_millis(4));
        assert_eq!(LOCK_PHASE_NS[2].load(Ordering::Relaxed), 3_000_000);
        LOCK_TOTAL_NS.store(5_000_000, Ordering::Relaxed);
        LOCK_WAITS.store(1, Ordering::Relaxed);
        WAITING_SINCE.store(0, Ordering::Release);
        // `on()` is off in tests: the line is a no-op there, the numbers are
        // what the test reads.
        assert_eq!(LOCK_TOTAL_NS.load(Ordering::Relaxed) - 3_000_000, 2_000_000);
        let _ = lock_line(1.0, &[]);
    }

    /// The line names the sites that waited, the longest first.
    #[test]
    fn line_lists_waits_longest_first() {
        let _ = take(1.0);
        note(Site::WindowFull, 2_000_000);
        note(Site::ExecuteLists, 9_000_000);
        note(Site::ExecuteLists, 1_000_000);
        let parts = take(2.0);
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].0, Site::ExecuteLists as usize);
        let l = line(&parts);
        assert!(l.contains("ExecuteCommandLists of the flight (encoding, commits) 5.00 ms (1.0 calls, longest 9.00 ms, 1.0 over 500 us)"), "{l}");
        assert!(l.find("ExecuteCommandLists").unwrap() < l.find("window full").unwrap());
        assert_eq!(
            line(&take(1.0)),
            "TARPON_LAUNCH_WAITS: launch path waits per frame: none"
        );
    }
}
