//! `MANGROVE_REFRESH_KINDS=1` (counting only, off unless asked): which kind
//! of host copy each refresh of a batch is (a loose window, a title buffer,
//! a zero-copy alias), and how many loose-window refreshes a larger window
//! would have made one: loose windows of a batch that touch another of the
//! batch, and those that share a 1 MiB or a 4 MiB aligned window with
//! another of the batch. One line every 5 s, per presented frame. The
//! batches are noted by `crate::shadow::note_refresh_batch` (Windows).
//!
//! Unset, each batch costs one `OnceLock` read.

// Natively only `tally` and its tests are used.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether refreshes are counted by kind.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MANGROVE_REFRESH_KINDS");
        if on {
            tracing::info!("refreshes of host copies are counted by kind (MANGROVE_REFRESH_KINDS)");
        }
        on
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Loose,
    Buffer,
    Aliased,
}

/// One refresh of a batch: its copy's kind and title range, and the bytes
/// its ranges asked for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Refresh {
    pub(crate) kind: Kind,
    pub(crate) start: u64,
    pub(crate) end: u64,
    pub(crate) bytes: u64,
}

/// A batch's counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    /// Refreshes and bytes: loose windows, title buffers, aliases.
    pub(crate) refreshes: [u64; 3],
    pub(crate) bytes: [u64; 3],
    /// Loose windows whose range touches or overlaps another loose window
    /// of the batch.
    pub(crate) touching: u64,
    /// Loose-window refreshes a 1 MiB / 4 MiB aligned window would have
    /// saved: those of the batch minus the distinct larger windows their
    /// starts fall in.
    pub(crate) merged: [u64; 2],
}

/// Counts one batch's refreshes (`items` in any order).
pub(crate) fn tally(items: &[Refresh]) -> Tally {
    let mut t = Tally::default();
    let mut loose: Vec<(u64, u64)> = Vec::new();
    for r in items {
        let i = r.kind as usize;
        t.refreshes[i] += 1;
        t.bytes[i] += r.bytes;
        if r.kind == Kind::Loose {
            loose.push((r.start, r.end));
        }
    }
    loose.sort_unstable();
    for (i, &(start, end)) in loose.iter().enumerate() {
        let before = loose[..i].iter().any(|&(_, e)| e >= start);
        let after = loose.get(i + 1).is_some_and(|&(s, _)| s <= end);
        if before || after {
            t.touching += 1;
        }
    }
    for (k, shift) in [20u32, 22].into_iter().enumerate() {
        let mut windows: Vec<u64> = loose.iter().map(|&(s, _)| s >> shift).collect();
        windows.dedup();
        t.merged[k] = (loose.len() - windows.len()) as u64;
    }
    t
}

/// Running counts: refreshes (3), bytes (3), touching, merged (2), batches.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The last line's time and presented frame.
static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);

/// Counts one refresh batch's copies ([`Refresh`] each), from
/// `crate::shadow::note_refresh_batch`.
pub(crate) fn record(items: &[Refresh]) {
    let t = tally(items);
    let add = |i: usize, n: u64| COUNTS[i].fetch_add(n, Relaxed);
    for k in 0..3 {
        add(k, t.refreshes[k]);
        add(3 + k, t.bytes[k]);
    }
    add(6, t.touching);
    add(7, t.merged[0]);
    add(8, t.merged[1]);
    add(9, 1);
    log_every(Duration::from_secs(5));
}

fn log_every(every: Duration) {
    let now = (Instant::now(), crate::queue::presented());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (at, frame) = *last.get_or_insert(now);
    if now.0.duration_since(at) < every {
        return;
    }
    *last = Some(now);
    drop(last);
    let frames = now.1.saturating_sub(frame).max(1) as f64;
    let c: Vec<f64> = COUNTS
        .iter()
        .map(|a| a.swap(0, Relaxed) as f64 / frames)
        .collect();
    let all = (c[0] + c[1] + c[2]).max(f64::MIN_POSITIVE);
    tracing::info!(
        "refreshes per frame by kind: loose windows {:.0} ({:.1} MB), title buffers {:.0} ({:.1} MB), \
         aliases {:.0} ({:.1} MB), in {:.1} batches; loose windows touching another of their batch {:.0}; \
         loose refreshes one window would have saved: 1 MiB {:.0} ({:.0} % of all refreshes), 4 MiB {:.0} \
         ({:.0} %) (MANGROVE_REFRESH_KINDS)",
        c[0],
        c[3] / 1e6,
        c[1],
        c[4] / 1e6,
        c[2],
        c[5] / 1e6,
        c[9],
        c[6],
        c[7],
        c[7] * 100.0 / all,
        c[8],
        c[8] * 100.0 / all,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(kind: Kind, start: u64, len: u64) -> Refresh {
        Refresh {
            kind,
            start,
            end: start + len,
            bytes: 100,
        }
    }

    const W: u64 = 256 << 10;

    #[test]
    fn kinds_are_counted_apart() {
        let t = tally(&[
            r(Kind::Loose, 0, W),
            r(Kind::Buffer, 1 << 30, 4096),
            r(Kind::Aliased, 2 << 30, 4096),
        ]);
        assert_eq!((t.refreshes, t.bytes), ([1, 1, 1], [100, 100, 100]));
        assert_eq!((t.touching, t.merged), (0, [0, 0]));
    }

    #[test]
    fn neighbouring_windows_touch_and_share_a_larger_one() {
        // Three 256 KiB windows in the first 1 MiB, one in the second, all
        // four in the first 4 MiB, and one far away.
        let t = tally(&[
            r(Kind::Loose, 0, W),
            r(Kind::Loose, W, W),
            r(Kind::Loose, 3 * W, W),
            r(Kind::Loose, 4 * W, W),
            r(Kind::Loose, 64 << 20, W),
        ]);
        // [0, W) and [W, 2W) touch, [3W, 4W) and [4W, 5W) touch.
        assert_eq!(t.touching, 4);
        // 1 MiB windows: three in the first, one in the second, one far.
        assert_eq!(t.merged[0], 2);
        // 4 MiB windows: four in the first, one far.
        assert_eq!(t.merged[1], 3);
    }

    #[test]
    fn a_spanning_window_overlapping_another_touches_it() {
        let t = tally(&[r(Kind::Loose, 0, 2 * W), r(Kind::Loose, W, W)]);
        assert_eq!(t.touching, 2);
        // Title buffers never count as mergeable windows.
        let b = tally(&[r(Kind::Buffer, 0, W), r(Kind::Buffer, W, W)]);
        assert_eq!((b.touching, b.merged), (0, [0, 0]));
    }
}
