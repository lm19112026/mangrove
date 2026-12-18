//! `TARPON_QUEUE_TIMES=1` (a diagnostic, off by default): the GPU time of
//! the work of the title's compute queue, told apart from the rest.
//!
//! The title submits to a graphics and a compute queue (Grand Theft Auto VI:
//! about ten submissions of 197 lists and seven of one list a frame). Here
//! all of it goes to one Metal queue, each encoder behind the one before
//! (`order`): the compute queue's work never runs beside the graphics
//! queue's. To know what running it beside could gain, tarpon-gpu starts
//! each host list with a marker naming the title queue its title list is
//! for ([`MARKER`], `ID3D12GraphicsCommandList::SetMarker`, `Cmd::Queue`);
//! a list's commands after a compute-queue marker go in command buffers of
//! their own (the open one is committed where that begins and ends), whose
//! GPU time is summed apart. The line ([`report`]) gives a frame's
//! compute-queue GPU time, its command buffers, dispatches and draws, and
//! the rest's GPU time.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::*;

/// The marker's metadata ("VQUE"): its data is the title queue's
/// `D3D12_COMMAND_LIST_TYPE` as four bytes.
pub const MARKER: u32 = 0x5651_5545;

/// The title's compute queue type (`D3D12_COMMAND_LIST_TYPE_COMPUTE`).
pub(crate) const COMPUTE: u8 = 2;

/// Whether the work is timed by title queue (`TARPON_QUEUE_TIMES=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_QUEUE_TIMES").is_ok_and(|v| v == "1"))
}

/// By tag (0 the rest, 1 the compute queue's): GPU nanoseconds and command
/// buffers; then dispatches and draws of the compute queue's lists.
static NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static BUFFERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static DRAWS: AtomicU64 = AtomicU64::new(0);
/// Since the start (tests): the compute queue's command buffers done and
/// dispatches encoded.
static TOTAL_BUFFERS: AtomicU64 = AtomicU64::new(0);
static TOTAL_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// Tests: the compute queue's command buffers done and dispatches encoded
/// so far.
pub fn totals() -> (u64, u64) {
    (TOTAL_BUFFERS.load(Relaxed), TOTAL_DISPATCHES.load(Relaxed))
}

fn index(tag: u8) -> usize {
    usize::from(tag == COMPUTE)
}

/// A command buffer of `tag` ran from `start` to `end` (GPU, ns).
pub(crate) fn ran(tag: u8, start: u64, end: u64) {
    if !on() || end <= start {
        return;
    }
    NS[index(tag)].fetch_add(end - start, Relaxed);
    BUFFERS[index(tag)].fetch_add(1, Relaxed);
    if tag == COMPUTE {
        TOTAL_BUFFERS.fetch_add(1, Relaxed);
    }
}

/// A command of a compute-queue list: counted where it is work.
pub(crate) fn counted(cmd: &Cmd) {
    match cmd {
        Cmd::Dispatch(_) => {
            DISPATCHES.fetch_add(1, Relaxed);
            TOTAL_DISPATCHES.fetch_add(1, Relaxed);
        }
        Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::DispatchMesh(_) => {
            DRAWS.fetch_add(1, Relaxed);
        }
        Cmd::Indirect { .. } => {
            DISPATCHES.fetch_add(1, Relaxed);
        }
        _ => {}
    }
}

/// The line's part, per `per`.
pub(crate) fn report(per: f64) -> String {
    if !on() {
        return String::new();
    }
    let ms = |i: usize| NS[i].swap(0, Relaxed) as f64 / per / 1e6;
    let n = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / per;
    let (compute, rest) = (ms(1), ms(0));
    format!(
        "; GPU time of the title's compute queue's lists {compute:.2} ms in {:.1} command buffers ({:.1} \
         dispatches or indirect executions, {:.1} draws), of the rest {rest:.2} ms in {:.1} (TARPON_QUEUE_TIMES)",
        n(&BUFFERS[1]),
        n(&DISPATCHES),
        n(&DRAWS),
        n(&BUFFERS[0])
    )
}

/// With a second lane (`lanes`, `TARPON_ASYNC_QUEUE=1`): each lane's GPU
/// time (its command buffers' spans, overlaps within a lane counted once)
/// and the time both lanes ran at once, in nanoseconds; since the last
/// line ([`lanes_report`]) and since the start ([`lane_totals`]).
struct Lanes {
    /// Per lane, the spans seen lately, disjoint and in order.
    spans: [std::collections::VecDeque<(u64, u64)>; 2],
    busy: [u64; 2],
    both: u64,
    total_busy: [u64; 2],
    total_both: u64,
}

static LANES: std::sync::Mutex<Lanes> = std::sync::Mutex::new(Lanes {
    spans: [
        std::collections::VecDeque::new(),
        std::collections::VecDeque::new(),
    ],
    busy: [0; 2],
    both: 0,
    total_busy: [0; 2],
    total_both: 0,
});

/// Spans kept per lane: enough to cover the command buffers in flight.
const KEPT: usize = 512;

/// The parts of `[s, e)` that `spans` (disjoint, in order) do not cover.
fn uncovered(spans: &std::collections::VecDeque<(u64, u64)>, s: u64, e: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let mut at = s;
    for &(a, b) in spans {
        if b <= at {
            continue;
        }
        if a >= e {
            break;
        }
        if a > at {
            out.push((at, a.min(e)));
        }
        at = at.max(b);
        if at >= e {
            break;
        }
    }
    if at < e {
        out.push((at, e));
    }
    out
}

/// How much of `[s, e)` `spans` cover.
fn covered(spans: &std::collections::VecDeque<(u64, u64)>, s: u64, e: u64) -> u64 {
    spans
        .iter()
        .map(|&(a, b)| b.min(e).saturating_sub(a.max(s)))
        .sum()
}

/// A command buffer of lane `lane` ran from `start` to `end` (GPU, ns).
pub(crate) fn lane_ran(lane: u8, start: u64, end: u64) {
    // (The staging lane is not part of the comparison.)
    if end <= start || !crate::lanes::active() || lane > 1 {
        return;
    }
    let lane = usize::from(lane);
    let mut l = LANES.lock().unwrap_or_else(|e| e.into_inner());
    let new = uncovered(&l.spans[lane], start, end);
    for &(s, e) in &new {
        let both = covered(&l.spans[1 - lane], s, e);
        l.busy[lane] += e - s;
        l.total_busy[lane] += e - s;
        l.both += both;
        l.total_both += both;
    }
    let spans = &mut l.spans[lane];
    for (s, e) in new {
        let at = spans.partition_point(|&(a, _)| a < s);
        spans.insert(at, (s, e));
    }
    // Neighbours that touch become one.
    let mut merged: std::collections::VecDeque<(u64, u64)> =
        std::collections::VecDeque::with_capacity(spans.len());
    for &(a, b) in spans.iter() {
        match merged.back_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push_back((a, b)),
        }
    }
    while merged.len() > KEPT {
        merged.pop_front();
    }
    *spans = merged;
}

/// Since the start: each lane's GPU nanoseconds and those both ran at once
/// (tests).
pub fn lane_totals() -> ([u64; 2], u64) {
    let l = LANES.lock().unwrap_or_else(|e| e.into_inner());
    (l.total_busy, l.total_both)
}

/// [`lane_totals`] for tarpon-gpu's tests through the DLL: the first Metal
/// queue's GPU nanoseconds since the start (`which` 0), the second's (1),
/// and those both ran at once (2).
#[unsafe(no_mangle)]
pub extern "system" fn TarponLaneTotals(which: u32) -> u64 {
    let (busy, both) = lane_totals();
    match which {
        0 => busy[0],
        1 => busy[1],
        _ => both,
    }
}

/// The lanes' part of the line, per `per`: each lane's GPU ms and the ms
/// both were busy.
pub(crate) fn lanes_report(per: f64) -> String {
    if !crate::lanes::active() {
        return String::new();
    }
    let mut l = LANES.lock().unwrap_or_else(|e| e.into_inner());
    let (busy, both) = (std::mem::take(&mut l.busy), std::mem::take(&mut l.both));
    format!(
        "; GPU ms of the first Metal queue {:.2}, of the second {:.2}, both at once {:.2}",
        busy[0] as f64 / per / 1e6,
        busy[1] as f64 / per / 1e6,
        both as f64 / per / 1e6
    )
}
