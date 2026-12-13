//! `MANGROVE_SLOW_FRAMES=<ms>` (counting only): one log line for each
//! presented frame whose host preparing, summed over the host submissions
//! prepared since the present before, took longer than `<ms>`. It splits that
//! preparing by phase, gives the host copies refreshed and the textures
//! uploaded in it (ms and MB), and the host copies of title memory made again
//! after they were given up under memory pressure. Frames under the threshold
//! log nothing. Unset (or `0`), nothing is taken.
//!
//! `MANGROVE_SLOW_FRAME_MS=<ms>` (counting only): one log line for each
//! presented frame whose wall time (from the present before to this one) is
//! longer than `<ms>`: the wall, and the time and count of each named host
//! piece taken in that frame (see [`Counter`]), the preparing phases and the
//! uploads. Pieces overlap across threads, so they do not sum to the wall.
//! Off (the default), each hook costs one load of a `OnceLock`.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// The phases [`crate::host`] times its preparing by, in its order.
pub(crate) const PHASES: usize = 8;

/// Preparing by phase since the last present, in nanoseconds.
static PHASE_NS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
/// Copies' microseconds and bytes, textures' microseconds and bytes, since the
/// last present (as `host::PREPARING`).
static PREPARING: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Host copies made again after being given up under memory pressure.
static REMADE: AtomicU64 = AtomicU64::new(0);

/// The threshold in microseconds, from a value in milliseconds: `None` when
/// unset, `0` or not a number.
pub(crate) fn parse_threshold_us(value: Option<&str>) -> Option<u64> {
    // The leading number only: a value with stray text after it (a queue line
    // copied with its markdown fence, `100```) still switches the record on.
    let value = value?.trim();
    let end = value
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(value.len());
    let ms: f64 = value[..end].parse().ok()?;
    (ms > 0.0 && ms.is_finite()).then_some((ms * 1000.0) as u64)
}

/// The switch's threshold in microseconds, if it is on (logged once).
pub(crate) fn threshold_us() -> Option<u64> {
    static ON: OnceLock<Option<u64>> = OnceLock::new();
    *ON.get_or_init(|| {
        let us = parse_threshold_us(std::env::var("MANGROVE_SLOW_FRAMES").ok().as_deref());
        if let Some(us) = us {
            tracing::info!(
                threshold_ms = us as f64 / 1000.0,
                "frames whose host preparing takes longer than this are logged one by one (MANGROVE_SLOW_FRAMES)"
            );
        }
        us
    })
}

/// The wall-time threshold of `MANGROVE_SLOW_FRAME_MS` in microseconds, if
/// it is on (logged once).
pub(crate) fn wall_threshold_us() -> Option<u64> {
    static ON: OnceLock<Option<u64>> = OnceLock::new();
    *ON.get_or_init(|| {
        let us = parse_threshold_us(std::env::var("MANGROVE_SLOW_FRAME_MS").ok().as_deref());
        if let Some(us) = us {
            tracing::info!(
                threshold_ms = us as f64 / 1000.0,
                "frames whose wall time is longer than this are logged one by one with their host pieces (MANGROVE_SLOW_FRAME_MS)"
            );
        }
        us
    })
}

fn on() -> bool {
    threshold_us().is_some() || wall_threshold_us().is_some()
}

/// The named host pieces of a frame that `MANGROVE_SLOW_FRAME_MS` times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Counter {
    /// A tile mapping batch before a submission (`direct`).
    MapBatch,
    /// A shader-visible heap sync (`descriptor::sync_heaps_held`).
    HeapSync,
    /// A host pipeline loaded from the library or made (`pipeline::library`).
    Pipeline,
    /// A flight asked to launch until the flight before it landed.
    FlightWait,
    /// A flight's preparing.
    FlightPrepare,
    /// A flight's host `ExecuteCommandLists` and `Signal`.
    FlightLaunch,
    /// The GPU run time of a host submission, committed until done.
    GpuRun,
    /// A present's drain of the submit worker and last flight.
    PresentDrain,
}

/// How many counters there are.
pub(crate) const COUNTERS: usize = 8;

/// The counters' names in the log line, in [`Counter`]'s order.
const COUNTER_NAMES: [&str; COUNTERS] = [
    "mapping batches",
    "heap syncs",
    "pipelines",
    "flight waits",
    "flight preparing",
    "flight launching",
    "host GPU runs",
    "present drain",
];

/// Calls and nanoseconds of each [`Counter`] since the last present.
static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
static NS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
/// When the last frame was presented.
static LAST_PRESENT: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// One `c` piece took `ns` nanoseconds (when `MANGROVE_SLOW_FRAME_MS` is on).
pub(crate) fn add(c: Counter, ns: u64) {
    crate::hitch::piece(c as usize, ns);
    if wall_threshold_us().is_some() {
        COUNT[c as usize].fetch_add(1, Ordering::Relaxed);
        NS[c as usize].fetch_add(ns, Ordering::Relaxed);
    }
}

/// Times the piece until dropped; `None` (nothing taken) when the switch is off.
pub(crate) struct Timed(Counter, std::time::Instant);

pub(crate) fn timed(c: Counter) -> Option<Timed> {
    (wall_threshold_us().is_some() || crate::hitch::prof_on())
        .then(|| Timed(c, std::time::Instant::now()))
}

impl Drop for Timed {
    fn drop(&mut self) {
        add(self.0, self.1.elapsed().as_nanos() as u64);
    }
}

/// One frame's wall time and counters, as taken at its present.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Wall {
    pub(crate) wall_us: u64,
    pub(crate) count: [u64; COUNTERS],
    pub(crate) ns: [u64; COUNTERS],
}

/// The log line for a frame over `threshold_us` of wall time.
pub(crate) fn wall_line(
    n: u64,
    w: &Wall,
    frame: &Frame,
    threshold_us: u64,
    names: &[&str; PHASES],
) -> Option<String> {
    if w.wall_us <= threshold_us {
        return None;
    }
    let pieces: Vec<String> = COUNTER_NAMES
        .iter()
        .zip(w.count.iter().zip(w.ns))
        .filter(|&(_, (&c, _))| c > 0)
        .map(|(name, (&c, ns))| format!("{name} {c}x {:.1} ms", ns as f64 / 1e6))
        .collect();
    let phases: Vec<String> = names
        .iter()
        .zip(frame.phase_ns)
        .filter(|&(_, ns)| ns >= 100_000)
        .map(|(name, ns)| format!("{name} {:.1}", ns as f64 / 1e6))
        .collect();
    Some(format!(
        "slow frame {n}: wall {:.1} ms; {}; preparing phases ({}); copies {:.1} ms {:.1} MB, textures {:.1} ms {:.1} MB",
        w.wall_us as f64 / 1e3,
        if pieces.is_empty() {
            "no timed piece".to_owned()
        } else {
            pieces.join(", ")
        },
        phases.join(", "),
        frame.preparing[0] as f64 / 1e3,
        frame.preparing[1] as f64 / 1e6,
        frame.preparing[2] as f64 / 1e3,
        frame.preparing[3] as f64 / 1e6,
    ))
}

/// A phase of the preparing took `ns` nanoseconds.
pub(crate) fn add_phase(phase: usize, ns: u64) {
    if on() && phase < PHASES {
        PHASE_NS[phase].fetch_add(ns, Ordering::Relaxed);
    }
}

/// As `host::PREPARING[i]` (copies' µs, bytes; textures' µs, bytes).
pub(crate) fn add_preparing(i: usize, v: u64) {
    if on() && i < 4 {
        PREPARING[i].fetch_add(v, Ordering::Relaxed);
    }
}

/// A host copy given up under memory pressure was made again.
pub(crate) fn remade() {
    if on() {
        REMADE.fetch_add(1, Ordering::Relaxed);
    }
}

/// One frame's preparing, as taken at its present.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Frame {
    pub(crate) phase_ns: [u64; PHASES],
    /// Copies' µs and bytes, textures' µs and bytes.
    pub(crate) preparing: [u64; 4],
    pub(crate) remade: u64,
}

impl Frame {
    pub(crate) fn preparing_us(&self) -> u64 {
        self.phase_ns.iter().sum::<u64>() / 1000
    }

    /// The share of the preparing in copies and texture uploads.
    pub(crate) fn upload_share(&self) -> f64 {
        let us = self.preparing_us();
        if us == 0 {
            return 0.0;
        }
        (self.preparing[0] + self.preparing[2]) as f64 / us as f64
    }
}

/// The log line for `frame` (presented frame number `n`), if its preparing
/// took longer than `threshold_us`.
pub(crate) fn line(
    n: u64,
    frame: &Frame,
    threshold_us: u64,
    names: &[&str; PHASES],
) -> Option<String> {
    let us = frame.preparing_us();
    if us <= threshold_us {
        return None;
    }
    let phases: Vec<String> = names
        .iter()
        .zip(frame.phase_ns)
        .filter(|&(_, ns)| ns >= 100_000)
        .map(|(name, ns)| format!("{name} {:.1}", ns as f64 / 1e6))
        .collect();
    Some(format!(
        "slow frame {n}: preparing {:.1} ms ({}); copies {:.1} ms {:.1} MB, textures {:.1} ms {:.1} MB ({:.0} % of the \
         preparing); host copies made again after a give-up {}",
        us as f64 / 1e3,
        phases.join(", "),
        frame.preparing[0] as f64 / 1e3,
        frame.preparing[1] as f64 / 1e6,
        frame.preparing[2] as f64 / 1e3,
        frame.preparing[3] as f64 / 1e6,
        frame.upload_share() * 100.0,
        frame.remade,
    ))
}

/// Frame `n` was presented: takes what its preparing took and logs it if
/// that was over the threshold, and logs its wall time and host pieces if
/// that was over `MANGROVE_SLOW_FRAME_MS`.
pub(crate) fn presented(n: u64, names: &[&str; PHASES]) {
    let (threshold, wall_threshold) = (threshold_us(), wall_threshold_us());
    if threshold.is_none() && wall_threshold.is_none() {
        return;
    }
    let frame = Frame {
        phase_ns: PHASE_NS.each_ref().map(|c| c.swap(0, Ordering::Relaxed)),
        preparing: PREPARING.each_ref().map(|c| c.swap(0, Ordering::Relaxed)),
        remade: REMADE.swap(0, Ordering::Relaxed),
    };
    if let Some(threshold) = threshold
        && let Some(line) = line(n, &frame, threshold, names)
    {
        tracing::info!("{line} (MANGROVE_SLOW_FRAMES)");
    }
    if let Some(threshold) = wall_threshold {
        let now = std::time::Instant::now();
        let before = LAST_PRESENT
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(now);
        let w = Wall {
            wall_us: before.map_or(0, |b| (now - b).as_micros() as u64),
            count: COUNT.each_ref().map(|c| c.swap(0, Ordering::Relaxed)),
            ns: NS.each_ref().map(|c| c.swap(0, Ordering::Relaxed)),
        };
        if let Some(line) = wall_line(n, &w, &frame, threshold, names) {
            tracing::info!("{line} (MANGROVE_SLOW_FRAME_MS)");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAMES: [&str; PHASES] = [
        "evicting",
        "heap views synced",
        "uploads",
        "list steps",
        "preludes",
        "refreshes",
        "landing early",
        "other",
    ];

    #[test]
    fn the_threshold_is_read_in_milliseconds_and_off_when_unset_or_zero() {
        assert_eq!(parse_threshold_us(None), None);
        assert_eq!(parse_threshold_us(Some("0")), None);
        assert_eq!(parse_threshold_us(Some("abc")), None);
        assert_eq!(parse_threshold_us(Some("300")), Some(300_000));
        assert_eq!(parse_threshold_us(Some(" 12.5 ")), Some(12_500));
        assert_eq!(
            parse_threshold_us(Some("100```")),
            Some(100_000),
            "stray text after the number"
        );
        assert_eq!(parse_threshold_us(Some("-5")), None);
        assert_eq!(parse_threshold_us(Some("")), None);
    }

    #[test]
    fn only_frames_over_the_threshold_give_a_line_with_their_split() {
        let mut f = Frame::default();
        f.phase_ns[2] = 250_000_000; // uploads 250 ms
        f.phase_ns[1] = 40_000_000; // heap sync 40 ms
        f.phase_ns[7] = 40_000; // other 0.04 ms: under 0.1 ms, left out
        f.preparing = [30_000, 8_000_000, 200_000, 64_000_000];
        f.remade = 3;
        assert_eq!(line(7, &f, 300_000, &NAMES), None, "290 ms is not over 300");
        let l = line(7, &f, 200_000, &NAMES).expect("over 200 ms");
        assert!(l.starts_with("slow frame 7: preparing 290.0 ms"), "{l}");
        assert!(l.contains("heap views synced 40.0, uploads 250.0"), "{l}");
        assert!(!l.contains("other"), "{l}");
        assert!(
            l.contains("copies 30.0 ms 8.0 MB, textures 200.0 ms 64.0 MB (79 % of the preparing)"),
            "{l}"
        );
        assert!(l.ends_with("made again after a give-up 3"), "{l}");
    }

    #[test]
    fn the_upload_share_is_copies_and_textures_over_the_preparing() {
        let mut f = Frame::default();
        f.phase_ns[0] = 100_000_000;
        f.preparing = [20_000, 0, 30_000, 0];
        assert!((f.upload_share() - 0.5).abs() < 1e-9);
        assert_eq!(Frame::default().upload_share(), 0.0);
    }

    #[test]
    fn a_frame_over_the_wall_threshold_logs_its_pieces_and_a_short_one_nothing() {
        let mut w = Wall {
            wall_us: 250_000,
            ..Wall::default()
        };
        w.count[Counter::MapBatch as usize] = 2;
        w.ns[Counter::MapBatch as usize] = 48_000_000;
        w.count[Counter::FlightPrepare as usize] = 5;
        w.ns[Counter::FlightPrepare as usize] = 180_000_000;
        let mut f = Frame::default();
        f.phase_ns[2] = 120_000_000;
        assert_eq!(
            wall_line(9, &w, &f, 250_000, &NAMES),
            None,
            "250 ms is not over 250"
        );
        let l = wall_line(9, &w, &f, 100_000, &NAMES).expect("over 100 ms");
        assert!(l.starts_with("slow frame 9: wall 250.0 ms; mapping batches 2x 48.0 ms, flight preparing 5x 180.0 ms;"), "{l}");
        assert!(l.contains("preparing phases (uploads 120.0)"), "{l}");
        assert!(!l.contains("heap syncs"), "{l}");
        let none = wall_line(
            9,
            &Wall {
                wall_us: 300_000,
                ..Wall::default()
            },
            &Frame::default(),
            100_000,
            &NAMES,
        )
        .unwrap();
        assert!(none.contains("no timed piece"), "{none}");
    }

    #[test]
    fn the_counter_names_are_one_per_counter() {
        assert_eq!(COUNTER_NAMES.len(), COUNTERS);
        assert_eq!(Counter::PresentDrain as usize, COUNTERS - 1);
    }
}
