//! Per-second frame-time statistics, with a short reason for the long
//! frames, on the per-frame line (`TARPON_FRAME_STATS`, on; `=0` turns it
//! off).
//!
//! A frame is the time from one RENDERED present's entry to the next's:
//! frame generation's in-between pictures go through the same swap chain
//! but are not frames (their presents add their counters to the frame they
//! fall in and are otherwise skipped), so a frame here is the same frame the
//! title's caption counts. At each present the counters of the waits and the work that can stretch a frame
//! are read (a few relaxed loads) and the frame gets what they gained since
//! the present before. Once a second the line gives the least, median, 95th
//! percentile and longest frame, the frames over twice the median, and for
//! those the cause that took the larger part of their excess (at least 30%,
//! else "other": the title's or the GPU's own work). The causes are the
//! ones this DLL sees, and what other components note through
//! `TarponFrameNote`: DirectStorage waits and flight landing waits.
//!
//! The cost of the bookkeeping is on the line (`frame stats ... us/frame`).

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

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

#[derive(Clone, Copy)]
struct Rec {
    us: u32,
    parts: [u32; PARTS],
}

/// How long the native HUD's window looks back, and the frames its ring
/// keeps (a little over 5 s at 100 frames a second).
pub(crate) const HUD_WINDOW: Duration = Duration::from_secs(5);
const RING_CAP: usize = 640;

struct State {
    /// The last rendered present's entry.
    last: Option<Instant>,
    seen: [u64; PARTS],
    /// What the counters gained since the last rendered present (the
    /// in-between pictures' presents in it included).
    pending: [u32; PARTS],
    recs: Vec<Rec>,
    dropped: u64,
    /// The last few seconds' frames with their ends, for the native HUD
    /// (only kept while it asks for them).
    ring: VecDeque<(Instant, Rec)>,
}

static STATE: Mutex<State> = Mutex::new(State {
    last: None,
    seen: [0; PARTS],
    pending: [0; PARTS],
    recs: Vec::new(),
    dropped: 0,
    ring: VecDeque::new(),
});

/// Whether the statistics are kept (`TARPON_FRAME_STATS`, on unless `0`).
pub(crate) fn enabled() -> bool {
    static MODE: AtomicU8 = AtomicU8::new(0);
    match MODE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = std::env::var("TARPON_FRAME_STATS").map_or(true, |v| v != "0");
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

/// A present began at `now`; `generated` is one of frame generation's
/// in-between pictures, which is not a frame.
pub(crate) fn present(now: Instant, generated: bool) {
    let hud = crate::hud::wanted();
    let keep = enabled();
    if !keep && !hud {
        return;
    }
    let cost = Instant::now();
    let cur = read();
    {
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.note(now, cur, generated, keep, hud);
    }
    submit::add(S::FrameStatsCpuNs, cost.elapsed().as_nanos() as u64);
}

impl State {
    /// A present at `now` with the counters at `cur`: the counters' gain is
    /// the frame's; a generated present only adds its gain to the frame it
    /// falls in, a rendered one ends it.
    fn note(&mut self, now: Instant, cur: [u64; PARTS], generated: bool, keep: bool, hud: bool) {
        #[allow(clippy::needless_range_loop)]
        for i in 0..PARTS {
            // A count (the last part) is not microseconds.
            let gained = cur[i].saturating_sub(self.seen[i]).min(u64::from(u32::MAX)) as u32;
            self.pending[i] = self.pending[i].saturating_add(gained);
        }
        self.seen = cur;
        if generated {
            return;
        }
        if let Some(last) = self.last {
            let us = now
                .duration_since(last)
                .as_micros()
                .min(u128::from(u32::MAX)) as u32;
            let parts = self.pending;
            if keep {
                if self.recs.len() < CAP {
                    self.recs.push(Rec { us, parts });
                } else {
                    self.dropped += 1;
                }
            }
            if hud {
                while self.ring.len() >= RING_CAP
                    || self
                        .ring
                        .front()
                        .is_some_and(|(end, _)| now.duration_since(*end) > HUD_WINDOW + HUD_WINDOW)
                {
                    self.ring.pop_front();
                }
                self.ring.push_back((now, Rec { us, parts }));
            }
        }
        self.pending = [0; PARTS];
        self.last = Some(now);
    }
}

/// The cause slot of a frame that took `excess` microseconds more than the
/// median: the one part that took at least 30 % of the excess (the largest),
/// else the pacer's rebuilds if any, else [`PARTS`] for "other".
fn cause_slot(r: &Rec, excess: u64) -> usize {
    let (i, biggest) = (0..PARTS)
        .map(|i| {
            // The rebuild count carries no time: it is the reason only when
            // nothing else is.
            let t = if i == PARTS - 1 {
                u64::from(r.parts[i].min(1))
            } else {
                u64::from(r.parts[i])
            };
            (i, t)
        })
        .max_by_key(|&(_, t)| t)
        .unwrap_or((0, 0));
    if i == PARTS - 1 {
        if biggest > 0 { i } else { PARTS }
    } else if biggest * 10 >= excess * 3 {
        i
    } else if r.parts[PARTS - 1] > 0 {
        PARTS - 1
    } else {
        PARTS
    }
}

/// The words for a cause slot.
pub(crate) fn cause_name(slot: usize) -> &'static str {
    NAMES
        .get(slot)
        .copied()
        .unwrap_or("the title's or the GPU's own work")
}

/// The last [`HUD_WINDOW`] of frames, for the native HUD.
pub(crate) struct HudWindow {
    /// Frame times in milliseconds, oldest first.
    pub times_ms: Vec<f32>,
    pub min_ms: f32,
    pub median_ms: f32,
    pub p95_ms: f32,
    pub max_ms: f32,
    /// Frames a second of the slowest 1 % of the frames (the mean of that
    /// slice, as a rate), at least one frame.
    pub low_fps: f32,
    /// The longest frame, and its cause's slot (`None` when it is within
    /// 1.5 times the median: no outlier to explain).
    pub slowest_ms: f32,
    pub slowest_cause: Option<usize>,
}

/// The ring's frames of the last [`HUD_WINDOW`] before `now`, `None` with
/// fewer than three.
pub(crate) fn hud_window(now: Instant) -> Option<HudWindow> {
    let recs: Vec<Rec> = {
        let st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        st.ring
            .iter()
            .filter(|(end, _)| now.saturating_duration_since(*end) <= HUD_WINDOW)
            .map(|(_, r)| *r)
            .collect()
    };
    if recs.len() < 3 {
        return None;
    }
    let mut sorted: Vec<u32> = recs.iter().map(|r| r.us).collect();
    sorted.sort_unstable();
    let n = sorted.len();
    let median = sorted[n / 2];
    let ms = |us: u32| us as f32 / 1e3;
    let slice = n.div_ceil(100).max(1);
    let low_mean = sorted[n - slice..]
        .iter()
        .map(|&u| f64::from(u))
        .sum::<f64>()
        / slice as f64;
    let worst = recs.iter().max_by_key(|r| r.us)?;
    let outlier = u64::from(worst.us) * 2 > u64::from(median) * 3;
    Some(HudWindow {
        times_ms: recs.iter().map(|r| ms(r.us)).collect(),
        min_ms: ms(sorted[0]),
        median_ms: ms(median),
        p95_ms: ms(sorted[((n - 1) as f64 * 0.95).ceil() as usize]),
        max_ms: ms(sorted[n - 1]),
        low_fps: (1e6 / low_mean) as f32,
        slowest_ms: ms(worst.us),
        slowest_cause: outlier
            .then(|| cause_slot(worst, u64::from(worst.us.saturating_sub(median)))),
    })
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
        let slot = cause_slot(r, excess);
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
        "; frame times this second (rendered frame to rendered frame): min {:.1} / median {:.1} / p95 {:.1} / max {:.1} ms, {} of {n} frames over 2x the median{}{}",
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

/// `TarponFrameNote`: another component of the process (the host's
/// flights, DirectStorage) tells how long the title or its frame waited,
/// in microseconds, for the per-frame line's reasons. `kind`: 1 a streaming
/// (DirectStorage) wait, 2 a flight landing wait, anything else other.
#[unsafe(no_mangle)]
pub extern "system" fn TarponFrameNote(kind: u32, micros: u64) {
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
            present(Instant::now(), false);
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

    /// With frame generation a frame is rendered present to rendered
    /// present: the in-between pictures' presents are no frames of their own
    /// (no 1.9 ms "frames"), and the waits they saw count to the frame.
    #[test]
    fn generated_presents_are_not_frames() {
        let mut st = State {
            last: None,
            seen: [0; PARTS],
            pending: [0; PARTS],
            recs: Vec::new(),
            dropped: 0,
            ring: VecDeque::new(),
        };
        let t0 = Instant::now();
        let ms = |n: u64| t0 + Duration::from_millis(n);
        let mut cur = [0u64; PARTS];
        // Rendered at 0, then per frame: a generated picture 2 ms after the
        // rendered one before it, and the next rendered one 100 ms on.
        st.note(ms(0), cur, false, true, true);
        for k in 1..=4u64 {
            cur[1] += 3_000;
            st.note(ms(100 * (k - 1) + 2), cur, true, true, true);
            cur[1] += 7_000;
            st.note(ms(100 * k), cur, false, true, true);
        }
        assert_eq!(st.recs.len(), 4);
        assert!(
            st.recs.iter().all(|r| r.us == 100_000),
            "{:?}",
            st.recs.iter().map(|r| r.us).collect::<Vec<_>>()
        );
        // Both presents' waits are in the frame they fell in.
        assert!(st.recs.iter().all(|r| r.parts[1] == 10_000));
        assert_eq!(st.ring.len(), 4);
        // Without generation every present is a frame, as before.
        st.recs.clear();
        for k in 5..=7u64 {
            st.note(ms(100 * k), cur, false, true, true);
        }
        assert_eq!(st.recs.len(), 3);
    }
}
