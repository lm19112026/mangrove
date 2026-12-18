//! A flight cut over two host queues under direct title memory
//! (`TARPON_ASYNC_QUEUE=1`, off by default; our D3D12).
//!
//! The title submits to a graphics queue and compute queues that run side by
//! side on the console, ordered only by the waits it declares. Here the
//! queues' held work is taken in pieces (`crate::hold`) and each piece is a
//! flight on the one host queue, so none of the compute queues' work runs
//! beside the graphics queue's. `TARPON_ASYNC_COMPUTE=1` sends pieces of the
//! compute queues alone to a second host queue, but stays off under direct
//! title memory, whose arena changes are made on the host queue.
//!
//! With the switch, our D3D12 gives a compute host queue a Metal queue of its
//! own (`tarpon_d3d12`'s `lanes`), and under direct title memory each flight
//! is cut over both host queues: the segments of the title's compute queues
//! go to the second host queue ([`Host::async_queue`]), the rest stays on
//! the host queue. The flight is prepared, launched and landed as one, as
//! before:
//!
//! - **Behind everything before it.** The second queue's first segments in
//!   a flight wait on the GPU (a fence the host queue signals there, a
//!   hand-off) for the host queue's work so far: every earlier flight, the
//!   flight's own uploads, and the arena's changes it takes.
//! - **The title's waits within the flight hold on the GPU.** A segment
//!   taken behind a wait that a segment of the same flight meets (a
//!   bottom-of-pipe write it makes, or a fence Signal of its queue:
//!   `barrier_before`) waits on the GPU for the segment that meets it,
//!   where that is on the other host queue: a hand-off right after that
//!   segment, or the host queue waiting for a fence the second queue
//!   signals after it. Where the segment that meets the wait cannot be told
//!   (a fence), it waits for all of the other queue's work in the flight
//!   before it.
//! - **The flight ends on the host queue.** The host queue waits for the
//!   second queue's part before its end-of-flight mark and its fence: the
//!   flight's fence still says that all of it ran, so its landing, the
//!   flights after it and direct memory's waits are as on one queue.
//! - **Waits across flights stay on the CPU.** A value that a
//!   bottom-of-pipe write sets is written into title memory when its flight
//!   lands, and a fence is signalled then: a segment waiting for either in
//!   an earlier flight is held until that flight has landed, as before. Its
//!   flight then begins behind the earlier one on both queues.
//!
//! So what runs at once is the second queue's work and the host queue's
//! work after it in the same flight that does not wait for it. Without
//! direct title memory nothing changes: host copies of title memory are
//! brought up to date and copied back around flights in ways that assume
//! one queue.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, ID3D12CommandList, ID3D12CommandQueue, ID3D12Fence,
};

use super::super::{Host, HostList};

/// Tests: flights are cut without direct title memory too.
#[cfg(test)]
pub(crate) static TEST_ANY_MEMORY: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Tests: the waits within a flight are left out (the flight's first
/// hand-off and its end stay), to see what they keep apart.
#[cfg(test)]
pub(crate) static TEST_NO_WAITS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Whether flights are cut over both host queues now: the switch, our D3D12
/// and direct title memory.
pub(crate) fn applies() -> bool {
    if !crate::host::gpu_copies::async_queue() {
        return false;
    }
    #[cfg(test)]
    if TEST_ANY_MEMORY.load(Ordering::Acquire) {
        return true;
    }
    crate::direct::active()
}

/// Host lists last handed to one of the title's compute queues, by address
/// (with the switch only).
static COMPUTE: Mutex<Option<HashSet<usize>>> = Mutex::new(None);

/// `segment` was handed to a title queue, a compute queue's where `compute`
/// (`crate::queue`'s submissions).
pub(crate) fn note_queue(segment: &HostList, compute: bool) {
    if !crate::host::gpu_copies::async_queue() {
        return;
    }
    let key = std::ptr::from_ref(segment) as usize;
    let mut set = COMPUTE.lock().unwrap_or_else(|e| e.into_inner());
    let set = set.get_or_insert_with(HashSet::new);
    if compute {
        set.insert(key);
    } else {
        set.remove(&key);
    }
}

/// Whether `segment` was last handed to a title compute queue.
pub(crate) fn is_compute(segment: &HostList) -> bool {
    let key = std::ptr::from_ref(segment) as usize;
    COMPUTE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|set| set.contains(&key))
}

/// The fences between the host queues: `lane`, which the host queue signals
/// at a hand-off and the second queue waits for, and `part`, which the
/// second queue signals and the host queue waits for; each with the last
/// value asked.
struct Fences {
    lane: ID3D12Fence,
    part: ID3D12Fence,
    lane_value: AtomicU64,
    part_value: AtomicU64,
}

// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for Fences {}
// SAFETY: as above.
unsafe impl Sync for Fences {}

fn fences(host: &Host) -> Option<&'static Fences> {
    static FENCES: OnceLock<Option<Fences>> = OnceLock::new();
    FENCES
        .get_or_init(|| {
            // SAFETY: plain fence creation on our live device.
            let made = unsafe {
                host.device
                    .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                    .and_then(|lane| {
                        host.device
                            .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                            .map(|part| (lane, part))
                    })
            };
            match made {
                Ok((lane, part)) => Some(Fences {
                    lane,
                    part,
                    lane_value: AtomicU64::new(0),
                    part_value: AtomicU64::new(0),
                }),
                Err(e) => {
                    tracing::warn!(error = %e, "no fences between the host queues: flights stay on one");
                    None
                }
            }
        })
        .as_ref()
}

/// One step of a flight's launch over both host queues ([`plan`]).
pub(crate) enum Op {
    /// Lists on the host queue.
    Main(Vec<Option<ID3D12CommandList>>),
    /// Lists on the second queue.
    Side(Vec<Option<ID3D12CommandList>>),
    /// The host queue signals `lane` to the value and the second queue waits
    /// for it: what follows there is behind the host queue's work so far.
    Handoff(u64),
    /// The second queue signals `part` to the value and the host queue waits
    /// for it: what follows there is behind the second queue's work so far.
    Back(u64),
}

/// A flight's launch over both host queues.
pub(crate) struct Plan {
    pub(crate) ops: Vec<Op>,
    /// The lists it hands over, for the native call count.
    pub(crate) lists: usize,
}

/// Per frame: flights cut, the segments and lists that went to the second
/// queue, hand-offs, the host queue's waits for the second queue within a
/// flight (before its end), and flights' ends.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Per frame: cut flights handed to `tarpon-launch`
/// (`TARPON_SPLIT_ASYNC_LAUNCH=1`) and the time the submit worker spent
/// working out their plans (microseconds).
static ASYNC: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Tests: cut flights handed to `tarpon-launch` since the start.
#[cfg(test)]
pub(crate) static ASYNC_TOTAL: AtomicU64 = AtomicU64::new(0);

/// A cut flight handed to `tarpon-launch`, its plan taking `us`.
pub(crate) fn async_launched(us: u64) {
    #[cfg(test)]
    ASYNC_TOTAL.fetch_add(1, Ordering::Relaxed);
    ASYNC[0].fetch_add(1, Ordering::Relaxed);
    ASYNC[1].fetch_add(us, Ordering::Relaxed);
}

/// Since the start, as [`COUNTS`] (tests).
static TOTALS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Ordering::Relaxed);
    TOTALS[i].fetch_add(n, Ordering::Relaxed);
}

/// Tests: [`COUNTS`] since the start.
#[cfg(test)]
pub(crate) fn totals() -> [u64; 6] {
    TOTALS.each_ref().map(|t| t.load(Ordering::Relaxed))
}

/// What segment `j` of `segments` must follow among the segments before it
/// on the other side (`other(k)`: segment `k` is on the other host queue):
/// the last of them, by index, or `None` for none. It follows a wait the
/// flight meets (`barrier`): the segment before it whose bottom-of-pipe
/// write meets one of its waits, where that is on the other side; where no
/// segment before it meets one (a fence Signal of the piece met it), every
/// segment of the other side before it.
fn follows(
    segments: &[Arc<HostList>],
    j: usize,
    barrier: bool,
    other: &dyn Fn(usize) -> bool,
) -> Option<usize> {
    #[cfg(test)]
    if TEST_NO_WAITS.load(Ordering::Acquire) {
        return None;
    }
    if !barrier {
        return None;
    }
    let waits = segments[j].waits();
    let met_by = |k: usize| waits.iter().any(|w| segments[k].will_write(w));
    match (0..j).rev().find(|&k| met_by(k)) {
        // Met within the flight: by the other side's last writer, if any.
        Some(_) => (0..j).rev().find(|&k| other(k) && met_by(k)),
        None => (0..j).rev().find(|&k| other(k)),
    }
}

/// The launch of a flight's `lists` over both host queues: its preparation's
/// lists, `firsts[r]` where run `r` begins, the first `ours` runs ours
/// (uploads), then one run per segment of `segments` (taken with
/// `barrier_before`), the title's runs ending at `end`; `mark` ends the host
/// queue's part. `None` where no segment is a compute queue's, or the
/// fences between the queues cannot be made.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    host: &Host,
    segments: &[Arc<HostList>],
    barrier_before: &[bool],
    lists: &[Option<ID3D12CommandList>],
    firsts: &[usize],
    ours: usize,
    end: usize,
    mark: Option<Option<ID3D12CommandList>>,
) -> Option<Plan> {
    let compute: Vec<bool> = segments.iter().map(|s| is_compute(s)).collect();
    if !compute.iter().any(|&c| c) || firsts.len() != ours + segments.len() {
        return None;
    }
    let f = fences(host)?;
    let range = |j: usize| {
        let r = ours + j;
        let to = firsts.get(r + 1).copied().unwrap_or(end).min(end);
        &lists[firsts[r].min(to)..to]
    };
    // Each side's work not given yet, by segment (`None`: ours, first on
    // the host queue), and how far each side's given work reaches: the
    // segments of the side given so far, as the index after the last.
    let mut main: Vec<(Option<usize>, Vec<Option<ID3D12CommandList>>)> = vec![(
        None,
        lists[..firsts.get(ours).copied().unwrap_or(end).min(end)].to_vec(),
    )];
    let mut side: Vec<(usize, Vec<Option<ID3D12CommandList>>)> = Vec::new();
    let mut ops = Vec::new();
    // The host queue's work the second queue is behind (`None`: not yet
    // this flight's start), and the second queue's the host queue is behind.
    let mut handed: Option<usize> = None;
    let mut backed = 0usize;
    let (mut moved, mut moved_lists, mut handoffs, mut backs) = (0u64, 0u64, 0u64, 0u64);
    // Gives the side's work up to segment `upto` (exclusive) as one step.
    fn give_until<T>(
        acc: &mut Vec<(T, Vec<Option<ID3D12CommandList>>)>,
        upto: impl Fn(&T) -> bool,
    ) -> Vec<Option<ID3D12CommandList>> {
        let n = acc.iter().take_while(|(k, _)| upto(k)).count();
        acc.drain(..n).flat_map(|(_, l)| l).collect()
    }
    for j in 0..segments.len() {
        let barrier = barrier_before.get(j).copied().unwrap_or(false);
        if compute[j] {
            // Behind the host queue's work it follows (at least ours and
            // every earlier flight, at the flight's first hand-off).
            let after = follows(segments, j, barrier, &|k| !compute[k]).map_or(0, |k| k + 1);
            if handed.is_none_or(|h| after > h) {
                let given = give_until(&mut main, |k| k.is_none_or(|k| k < after));
                let reach = after.max(handed.unwrap_or(0));
                if !side.is_empty() {
                    ops.push(Op::Side(side.drain(..).flat_map(|(_, l)| l).collect()));
                }
                if !given.is_empty() {
                    ops.push(Op::Main(given));
                }
                ops.push(Op::Handoff(f.lane_value.fetch_add(1, Ordering::AcqRel) + 1));
                handoffs += 1;
                handed = Some(reach);
            }
            side.push((j, range(j).to_vec()));
            moved += 1;
            moved_lists += range(j).len() as u64;
        } else {
            let after = follows(segments, j, barrier, &|k| compute[k]).map_or(0, |k| k + 1);
            if after > backed {
                let given = give_until(&mut side, |&k| k < after);
                if !given.is_empty() {
                    ops.push(Op::Side(given));
                }
                let pending: Vec<_> = main.drain(..).flat_map(|(_, l)| l).collect();
                if !pending.is_empty() {
                    ops.push(Op::Main(pending));
                }
                ops.push(Op::Back(f.part_value.fetch_add(1, Ordering::AcqRel) + 1));
                backs += 1;
                backed = after;
            }
            main.push((Some(j), range(j).to_vec()));
        }
    }
    // The end: the host queue waits for the second queue's part, then marks.
    if !side.is_empty() {
        ops.push(Op::Side(side.drain(..).flat_map(|(_, l)| l).collect()));
    }
    let rest: Vec<_> = main.drain(..).flat_map(|(_, l)| l).collect();
    if !rest.is_empty() {
        ops.push(Op::Main(rest));
    }
    ops.push(Op::Back(f.part_value.fetch_add(1, Ordering::AcqRel) + 1));
    if let Some(mark) = mark {
        ops.push(Op::Main(vec![mark]));
    }
    let lists = ops
        .iter()
        .map(|op| match op {
            Op::Main(l) | Op::Side(l) => l.len(),
            _ => 0,
        })
        .sum();
    count(0, 1);
    count(1, moved);
    count(2, moved_lists);
    count(3, handoffs);
    count(4, backs);
    count(5, 1);
    Some(Plan { ops, lists })
}

/// Runs `plan`'s steps on `main` (the host queue) and the second queue, in
/// order, before the host queue's fence signal. Whether every call took.
pub(crate) fn launch(host: &Host, main: &ID3D12CommandQueue, plan: &Plan) -> bool {
    let (Some(side), Some(f)) = (host.async_queue(), fences(host)) else {
        return false;
    };
    let mut ok = true;
    for op in &plan.ops {
        // SAFETY: closed lists of ours; our queues and fences.
        let done = unsafe {
            match op {
                Op::Main(l) => {
                    main.ExecuteCommandLists(l);
                    Ok(())
                }
                Op::Side(l) => {
                    side.ExecuteCommandLists(l);
                    Ok(())
                }
                Op::Handoff(v) => main
                    .Signal(&f.lane, *v)
                    .and_then(|()| side.Wait(&f.lane, *v)),
                Op::Back(v) => side
                    .Signal(&f.part, *v)
                    .and_then(|()| main.Wait(&f.part, *v)),
            }
        };
        if let Err(e) = done {
            tracing::warn!(error = %e, "a step of a flight over two host queues failed");
            ok = false;
        }
    }
    ok
}

/// The frame report's line, per `frames`.
pub(crate) fn log_frame(frames: f64) {
    if !crate::host::gpu_copies::async_queue() {
        return;
    }
    let n: Vec<f64> = COUNTS
        .iter()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames)
        .collect();
    tracing::info!(
        "title compute queues on the second host queue per frame (TARPON_ASYNC_QUEUE): flights cut {:.1}, \
         segments {:.1} ({:.1} lists) there; hand-offs {:.1}, host queue waits for it within a flight {:.1}, \
         at a flight's end {:.1}",
        n[0],
        n[1],
        n[2],
        n[3],
        n[4],
        n[5]
    );
    let launched = ASYNC[0].swap(0, Ordering::Relaxed) as f64 / frames;
    let plan_ms = ASYNC[1].swap(0, Ordering::Relaxed) as f64 / frames / 1e3;
    tracing::info!(
        "cut flights launched on tarpon-launch per frame (TARPON_SPLIT_ASYNC_LAUNCH=1): {launched:.1} of the {:.1} cut, \
         their plans worked out on the submit worker in {plan_ms:.2} ms",
        n[0]
    );
}
