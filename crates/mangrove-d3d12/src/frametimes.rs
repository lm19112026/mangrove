//! Per-second frame-time statistics, with a short reason for the long
//! frames, on the per-frame line (`MANGROVE_FRAME_STATS`, on; `=0` turns it
//! off).
//!
//! A frame is the time from one present's entry to the next's. At each
//! present the counters of the waits and the work that can stretch a frame
//! are read (a few relaxed loads) and the frame gets what they gained since
//! the present before. Once a second the line gives the least, median, 95th
//! percentile and longest frame, the frames over twice the median, and for
//! those the cause that took the larger part of their excess (at least 30%,
//! else "other": the title's or the GPU's own work). The causes are the
//! ones this DLL sees, and what other components note through
//! `MangroveFrameNote`: DirectStorage waits and flight landing waits.
//!
//! The cost of the bookkeeping is on the line (`frame stats ... us/frame`).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Instant;

use crate::submit::{self, S};

/// Causes, in the order of [`Rec::parts`].
const NAMES: [&str; PARTS] = [
    "shader translation and pipelines",
    "synchronous work",
    "present asking for a drawable",
    "present waiting for the encoder lock",
    "CPU drains of indirect work and clears",
    "streaming (DirectStorage) waits",
    "flight landing waits",
    "other noted waits",
    "present waiting for the frame's GPU work",
    "pacer period rebuilds",
];
const PARTS: usize = 10;
/// Frames kept per second (more are counted, not kept).
const CAP: usize = 2048;

struct Rec {
    us: u32,
    parts: [u32; PARTS],
}

struct State {
    last: Option<Instant>,
    seen: [u64; PARTS],
    recs: Vec<Rec>,
    dropped: u64,
}

static STATE: Mutex<State> = Mutex::new(State {
    last: None,
    seen: [0; PARTS],
    recs: Vec::new(),
    dropped: 0,
});

/// Whether the statistics are kept (`MANGROVE_FRAME_STATS`, on unless `0`).
pub(crate) fn enabled() -> bool {
    static MODE: AtomicU8 = AtomicU8::new(0);
    match MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("MANGROVE_FRAME_STATS").map_or(true, |v| v != "0");
            MODE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// The counters' values now, as [`NAMES`] has them.
fn read() -> [u64; PARTS] {
    let p = submit::peek;
    let present = p(S::PresentUs);
    let drawable = p(S::PresentDrawableUs);
    let lock = p(S::PresentLockUs);
    [
        p(S::PipelineUs),
        p(S::WaitUs),
        drawable,
        lock,
        p(S::DrainCountedUs) + p(S::DrainGeometryUs) + p(S::DrainIndirectUs) + p(S::DrainClearUs),
        p(S::NoteStreamUs),
        p(S::NoteLandingUs),
        p(S::NoteOtherUs),
        present.saturating_sub(drawable + lock),
        p(S::PacerRebuilds),
    ]
}

/// A present began at `now`.
pub(crate) fn present(now: Instant) {
    if !enabled() {
        return;
    }
    let cost = Instant::now();
    let cur = read();
    {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(last) = st.last {
            let us = now
                .duration_since(last)
                .as_micros()
                .min(u128::from(u32::MAX)) as u32;
            if st.recs.len() < CAP {
                let parts = std::array::from_fn(|i| {
                    // A count (the last part) is not microseconds.
                    cur[i].saturating_sub(st.seen[i]).min(u64::from(u32::MAX)) as u32
                });
                st.recs.push(Rec { us, parts });
            } else {
                st.dropped += 1;
            }
        }
        st.last = Some(now);
        st.seen = cur;
    }
    submit::add(S::FrameStatsCpuNs, cost.elapsed().as_nanos() as u64);
}

/// The counters are about to be taken (zeroed) for the line.
pub(crate) fn counters_reset() {
    STATE.lock().unwrap_or_else(|e| e.into_inner()).seen = [0; PARTS];
}

/// The frames of the second as a part of the line, and the CPU the
/// statistics took per frame in microseconds is added by the caller.
pub(crate) fn take_line() -> Option<String> {
    if !enabled() {
        return None;
    }
    let cost = Instant::now();
    let (mut recs, dropped) = {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        (
            std::mem::take(&mut st.recs),
            std::mem::take(&mut st.dropped),
        )
    };
    if recs.len() < 3 {
        return None;
    }
    let n = recs.len();
    let mut sorted: Vec<u32> = recs.iter().map(|r| r.us).collect();
    sorted.sort_unstable();
    let median = sorted[n / 2];
    let ms = |us: u32| f64::from(us) / 1e3;
    let p95 = sorted[((n - 1) as f64 * 0.95).ceil() as usize];
    recs.retain(|r| u64::from(r.us) > 2 * u64::from(median));
    // Per cause: frames it is the main reason of, and their excess.
    let mut by = [(0u32, 0u64); PARTS + 1];
    for r in &recs {
        let excess = u64::from(r.us - median);
        let (i, biggest) = (0..PARTS)
            .map(|i| {
                // The rebuild count carries no time: it is the reason only
                // when nothing else is.
                let t = if i == PARTS - 1 {
                    u64::from(r.parts[i].min(1))
                } else {
                    u64::from(r.parts[i])
                };
                (i, t)
            })
            .max_by_key(|&(_, t)| t)
            .unwrap_or((0, 0));
        let slot = if i == PARTS - 1 {
            if biggest > 0 { i } else { PARTS }
        } else if biggest * 10 >= excess * 3 {
            i
        } else if r.parts[PARTS - 1] > 0 {
            PARTS - 1
        } else {
            PARTS
        };
        by[slot].0 += 1;
        by[slot].1 += excess;
    }
    let mut why: Vec<(usize, (u32, u64))> = by
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, b)| b.0 > 0)
        .collect();
    why.sort_by_key(|&(_, b)| std::cmp::Reverse(b.1));
    let why = why
        .iter()
        .map(|&(i, (count, excess))| {
            format!(
                "{count} {} ({:.0} ms over)",
                if i == PARTS {
                    "other (the title's or the GPU's own work)"
                } else {
                    NAMES[i]
                },
                excess as f64 / 1e3
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let line = format!(
        "; frame times this second (present to present): min {:.1} / median {:.1} / p95 {:.1} / max {:.1} ms, {} of {n} frames over 2x the median{}{}",
        ms(sorted[0]),
        ms(median),
        ms(p95),
        ms(sorted[n - 1]),
        recs.len(),
        if why.is_empty() {
            String::new()
        } else {
            format!(" (by cause: {why})")
        },
        if dropped > 0 {
            format!(" ({dropped} frames not kept)")
        } else {
            String::new()
        },
    );
    submit::add(S::FrameStatsCpuNs, cost.elapsed().as_nanos() as u64);
    Some(line)
}

/// `MangroveFrameNote`: another component of the process (the host's
/// flights, DirectStorage) tells how long the title or its frame waited,
/// in microseconds, for the per-frame line's reasons. `kind`: 1 a streaming
/// (DirectStorage) wait, 2 a flight landing wait, anything else other.
#[unsafe(no_mangle)]
pub extern "system" fn MangroveFrameNote(kind: u32, micros: u64) {
    submit::add(
        match kind {
            1 => S::NoteStreamUs,
            2 => S::NoteLandingUs,
            _ => S::NoteOtherUs,
        },
        micros,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line's statistics and the cause of a long frame.
    #[test]
    fn a_long_frame_gets_its_main_cause() {
        // The bookkeeping costs well under 0.2 ms a frame (the one global
        // state is shared, so it is measured here, first).
        let t = Instant::now();
        for _ in 0..20_000 {
            present(Instant::now());
        }
        let per = t.elapsed().as_secs_f64() / 20_000.0;
        assert!(per < 0.000_05, "{per} s a frame");
        eprintln!("frame statistics: {:.3} us per present", per * 1e6);
        let mut st = STATE.lock().unwrap();
        st.recs.clear();
        for _ in 0..9 {
            st.recs.push(Rec {
                us: 100_000,
                parts: [0; PARTS],
            });
        }
        let mut parts = [0; PARTS];
        parts[0] = 150_000;
        st.recs.push(Rec { us: 300_000, parts });
        let mut parts = [0; PARTS];
        parts[2] = 10_000;
        st.recs.push(Rec { us: 250_000, parts });
        drop(st);
        let line = take_line().unwrap();
        assert!(line.contains("median 100.0"), "{line}");
        assert!(line.contains("max 300.0"), "{line}");
        assert!(line.contains("2 of 11 frames over 2x the median"), "{line}");
        assert!(
            line.contains("1 shader translation and pipelines (200 ms over)"),
            "{line}"
        );
        assert!(
            line.contains("1 other (the title's or the GPU's own work) (150 ms over)"),
            "{line}"
        );
    }
}
