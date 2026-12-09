//! `MANGROVE_LAUNCH_WAITS=1` (off by default): every place on the flight
//! launch path that can wait for the GPU or for another flight, timed per
//! frame with the reason and the site, so a run names what keeps a flight
//! from reaching the Metal queue while the one before it is still running.
//! Counting only; with the switch off a guard costs one relaxed load.
//!
//! The d3d12 side (command buffers asked for and committed, the lane
//! drains, turns and holds inside `ExecuteCommandLists`) is
//! `mangrove-d3d12`'s own part list (`MANGROVE_D3D12_ENCODE_PROFILE`, which
//! this switch turns on too).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Whether the waits are timed.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_LAUNCH_WAITS"))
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
    /// (synchronous launch) or on `mangrove-launch`: the encoding and the
    /// commits in our D3D12 included.
    ExecuteLists,
    /// The `Signal` and event set-up behind the lists.
    SignalAfter,
    /// Direct title memory's arena hand-off before the lists.
    DirectLaunching,
    /// Title memory made resident before the launch.
    MakeResident,
    /// `mangrove-launch` waits for a job (idle, not a stall).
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
    "mangrove-launch idle for a job",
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
        "MANGROVE_LAUNCH_WAITS: launch path waits per frame: {}",
        if text.is_empty() {
            "none".to_string()
        } else {
            text.join("; ")
        }
    )
}

/// The frame report's line over `frames` frames.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    tracing::info!("{}", line(&take(frames)));
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(line(&take(1.0)), "MANGROVE_LAUNCH_WAITS: launch path waits per frame: none");
    }
}
