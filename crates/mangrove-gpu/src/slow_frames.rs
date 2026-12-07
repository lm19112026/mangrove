//! `MANGROVE_SLOW_FRAMES=<ms>` (counting only): one log line for each
//! presented frame whose host preparing, summed over the host submissions
//! prepared since the present before, took longer than `<ms>`. It splits that
//! preparing by phase, gives the host copies refreshed and the textures
//! uploaded in it (ms and MB), and the host copies of title memory made again
//! after they were given up under memory pressure. Frames under the threshold
//! log nothing. Unset (or `0`), nothing is taken.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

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
    let ms: f64 = value?.trim().parse().ok()?;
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

fn on() -> bool {
    threshold_us().is_some()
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
/// that was over the threshold.
pub(crate) fn presented(n: u64, names: &[&str; PHASES]) {
    let Some(threshold) = threshold_us() else {
        return;
    };
    let frame = Frame {
        phase_ns: PHASE_NS.each_ref().map(|c| c.swap(0, Ordering::Relaxed)),
        preparing: PREPARING.each_ref().map(|c| c.swap(0, Ordering::Relaxed)),
        remade: REMADE.swap(0, Ordering::Relaxed),
    };
    if let Some(line) = line(n, &frame, threshold, names) {
        tracing::info!("{line} (MANGROVE_SLOW_FRAMES)");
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
}
