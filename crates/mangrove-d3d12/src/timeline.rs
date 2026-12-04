//! Where the GPU's time goes between our command buffers, from their GPU
//! and kernel times (`GPUStartTime`/`GPUEndTime`, `kernelStartTime`: when
//! the CPU began scheduling it, which is about when it was committed), in
//! the order they were committed (they run in that order on our one
//! queue). Cheap: four reads per command buffer on the completion thread.
//!
//! An idle gap before a command buffer is put down to the CPU (the GPU ran
//! dry before it was committed): between submissions (Mangrove had not
//! submitted the next yet) or within one (the rest of the submission was
//! still being encoded); what is left of it once it was committed is the
//! GPU's own latency between command buffers. Gaps inside a command buffer,
//! between its encoders, are not seen here: they count as busy.
//!
//! `MANGROVE_D3D12_TIMELINE=1` prints every command buffer's times as well.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// One finished command buffer's times, in host nanoseconds.
#[derive(Clone, Copy, Default)]
pub(crate) struct Times {
    pub submission: u64,
    pub seq: u64,
    /// The submission's last command buffer.
    pub last: bool,
    pub kernel_start: u64,
    pub kernel_end: u64,
    pub start: u64,
    pub end: u64,
}

#[derive(Default)]
struct State {
    /// The latest end of GPU work so far.
    until: u64,
    /// The submission of the command buffer before.
    submission: u64,
    /// The current submission's first command buffer: its kernel start.
    first_committed: u64,
    sums: Sums,
}

/// Sums since the last line, in nanoseconds.
#[derive(Default, Clone, Copy)]
struct Sums {
    /// Idle before a command buffer of a later submission than the one before,
    /// while it was not committed: Mangrove and the title preparing.
    between: u64,
    /// Idle before a command buffer of the same submission, not committed:
    /// the rest of the submission being encoded.
    within: u64,
    /// Idle before a command buffer that was committed.
    latency: u64,
    gaps: u64,
    gaps_over_ms: u64,
    longest: u64,
    /// From a submission's first commit to the GPU starting on it.
    first_lag: u64,
    firsts: u64,
    /// From a submission's last commit to the GPU finishing it.
    tail: u64,
    /// From a submission's first commit to the GPU finishing it.
    span: u64,
    lasts: u64,
    command_buffers: u64,
}

static STATE: Mutex<State> = Mutex::new(State {
    until: 0,
    submission: 0,
    first_committed: 0,
    sums: Sums {
        between: 0,
        within: 0,
        latency: 0,
        gaps: 0,
        gaps_over_ms: 0,
        longest: 0,
        first_lag: 0,
        firsts: 0,
        tail: 0,
        span: 0,
        lasts: 0,
        command_buffers: 0,
    },
});

/// Totals since the start (never reset), for benches and tests: GPU busy
/// (no two command buffers counted twice), idle between command buffers
/// with the next not committed, idle with it committed, command buffers.
static TOTAL_BUSY: AtomicU64 = AtomicU64::new(0);
static TOTAL_STARVED: AtomicU64 = AtomicU64::new(0);
static TOTAL_LATENCY: AtomicU64 = AtomicU64::new(0);
static TOTAL_BUFFERS: AtomicU64 = AtomicU64::new(0);

fn trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MANGROVE_D3D12_TIMELINE").is_ok_and(|v| v == "1"))
}

/// Adds a finished command buffer (in commit order).
pub(crate) fn finished(t: Times) {
    if t.start == 0 || t.end <= t.start {
        return;
    }
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let new_submission = t.submission != s.submission;
    if new_submission {
        s.submission = t.submission;
        s.first_committed = t.kernel_start;
        if t.kernel_start != 0 && t.start >= t.kernel_start {
            s.sums.first_lag += t.start - t.kernel_start;
            s.sums.firsts += 1;
        }
    }
    let until = s.until;
    if until != 0 && t.start > until {
        let gap = t.start - until;
        // The part of the gap before it was committed.
        let cpu = t.kernel_start.saturating_sub(until).min(gap);
        if new_submission {
            s.sums.between += cpu;
        } else {
            s.sums.within += cpu;
        }
        s.sums.latency += gap - cpu;
        s.sums.gaps += 1;
        s.sums.gaps_over_ms += u64::from(gap >= 1_000_000);
        s.sums.longest = s.sums.longest.max(gap);
        TOTAL_STARVED.fetch_add(cpu, Ordering::Relaxed);
        TOTAL_LATENCY.fetch_add(gap - cpu, Ordering::Relaxed);
    }
    let busy = t.end.saturating_sub(t.start.max(until));
    TOTAL_BUSY.fetch_add(busy, Ordering::Relaxed);
    TOTAL_BUFFERS.fetch_add(1, Ordering::Relaxed);
    s.until = until.max(t.end);
    s.sums.command_buffers += 1;
    if t.last && t.kernel_start != 0 {
        s.sums.tail += t.end.saturating_sub(t.kernel_start);
        s.sums.span += t.end.saturating_sub(s.first_committed);
        s.sums.lasts += 1;
    }
    drop(s);
    if trace() {
        let ms = |a: u64, b: u64| (a as f64 - b as f64) / 1e6;
        eprintln!(
            "mangrove-d3d12 timeline: #{} submission {}{}: committed {:+.3} ms, scheduled {:+.3}, \
             GPU {:+.3} to {:+.3} ms (relative to the GPU's end before)",
            t.seq,
            t.submission,
            if t.last { " (last)" } else { "" },
            ms(t.kernel_start, until),
            ms(t.kernel_end, until),
            ms(t.start, until),
            ms(t.end, until),
        );
    }
}

/// The line about the GPU's time, per `unit` over `per` of them in `secs`,
/// with `busy` nanoseconds of GPU work and `encoders` encoders; and starts
/// the sums again.
pub(crate) fn line(unit: &str, per: f64, secs: f64, busy: u64, encoders: u64) -> String {
    let sums = std::mem::take(&mut STATE.lock().unwrap_or_else(|e| e.into_inner()).sums);
    let ms = |ns: u64| ns as f64 / 1e6 / per;
    let wall = secs * 1e3 / per;
    let avg = |ns: u64, n: u64| ns as f64 / 1e6 / n.max(1) as f64;
    format!(
        "mangrove-d3d12: GPU timeline per {unit}: busy {:.1} ms of {wall:.1} ({:.0}%), {:.1} us of GPU time an encoder; \
         idle between command buffers {:.1} ms: {:.1} waiting for the next submission, {:.1} for the rest of a submission \
         to be encoded, {:.1} after a commit ({:.0} gaps, {:.1} of them 1 ms or more, the longest {:.2} ms); \
         a submission's GPU work starts {:.2} ms after its first command buffer is committed, ends {:.2} ms after its last \
         and {:.2} ms after its first; {:.1} command buffers",
        ms(busy),
        if wall > 0.0 {
            100.0 * ms(busy) / wall
        } else {
            0.0
        },
        busy as f64 / 1e3 / encoders.max(1) as f64,
        ms(sums.between + sums.within + sums.latency),
        ms(sums.between),
        ms(sums.within),
        ms(sums.latency),
        sums.gaps as f64 / per,
        sums.gaps_over_ms as f64 / per,
        sums.longest as f64 / 1e6,
        avg(sums.first_lag, sums.firsts),
        avg(sums.tail, sums.lasts),
        avg(sums.span, sums.lasts),
        sums.command_buffers as f64 / per,
    )
}

/// GPU totals since the start, in nanoseconds: busy, idle with the next
/// command buffer not committed, idle with it committed; and command
/// buffers. For benches and tests.
pub fn totals() -> [u64; 4] {
    [
        TOTAL_BUSY.load(Ordering::Relaxed),
        TOTAL_STARVED.load(Ordering::Relaxed),
        TOTAL_LATENCY.load(Ordering::Relaxed),
        TOTAL_BUFFERS.load(Ordering::Relaxed),
    ]
}
