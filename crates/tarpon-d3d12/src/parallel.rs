//! A submission's lists encoded on several threads
//! (`TARPON_D3D12_ENCODE_THREADS=n`, 1 by default: all on the caller's).
//!
//! The lists of one `ExecuteCommandLists` are cut into up to `n` parts of
//! lists in a row, about as many commands each. The caller encodes the
//! first part (with the submission's head) into its own batch; threads of
//! ours encode the others at the same time, each into a batch of its own
//! (`submit::Batch::part`): its own command buffers, encoders, argument
//! memory and what it knows the encoders were given. Metal runs a queue's
//! command buffers in the order they are committed, and our fence orders
//! encoders in that order too, so each part commits its command buffers
//! only once every part before it has committed all of its own
//! (`Gate`): the GPU sees the same encoders in the same order as from one
//! thread, cut into more command buffers and passes (a pass that went on
//! from one list into the next ends where a part ends). A part that must
//! wait for the GPU, or for everything before it to be committed (records
//! read on the CPU, a UAV clear on the CPU), waits for its turn first.
//! `ExecuteCommandLists` returns once every part is committed.
//!
//! Only with encoders in a chain (`order`'s default) and without
//! `TARPON_D3D12_SYNC`, the profile or the trace; a submission with heap
//! translations or recorded Metal work in its lists, or of fewer than
//! [`part_min`] commands a part, is encoded on one thread as before. So is a
//! submission on a second lane (`lanes`) or while a hold lasts
//! (`TarponExecuteHeld`, whose command buffers are held in submission
//! order; except under a park hold of its own queue with
//! `TARPON_D3D12_PARK_PARALLEL=1`, [`PARK_PARALLEL`]), and where passes'
//! attachments are counted (`actions`).
//!
//! Ported from the old line's 53ddb01eb.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar};
use std::time::{Duration, Instant};

use super::*;
use submit::{Batch, Part};

/// How submissions are encoded: `TARPON_ENCODE_PARALLEL=<n>` (relaxed:
/// the standing play set's `TARPON_ASYNC_QUEUE` second lane and
/// `TARPON_FRAME_BUDGET` counting no longer keep it off), `=check[:<n>]`
/// (the plan is made and counted for every submission, as for `<n>` threads
/// (3 by default), but nothing runs in parallel) or the older
/// `TARPON_D3D12_ENCODE_THREADS=<n>` (strict, as it was ported).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Config {
    pub threads: usize,
    /// Plans, counts and reports only.
    pub check: bool,
    /// Where a second lane exists, submissions on the first are cut; where
    /// the counting is only the frame statistics, they are cut too.
    pub relaxed: bool,
}

pub(crate) fn config() -> Config {
    // `TARPON_AB=TARPON_ENCODE_PARALLEL:<off>/<on>`: fewer encoding threads
    // per phase, at most what the environment started the pool with.
    static AB: crate::ab::ValueSwitch = crate::ab::ValueSwitch::new("TARPON_ENCODE_PARALLEL");
    let base = base_config();
    let asked = AB.get(base.threads as u64) as usize;
    if asked == base.threads {
        return base;
    }
    Config { threads: asked.clamp(1, base.threads.max(1)), ..base }
}

fn base_config() -> Config {
    static C: OnceLock<Config> = OnceLock::new();
    *C.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string());
        let (threads, check, relaxed) = match var("TARPON_ENCODE_PARALLEL").as_deref() {
            None | Some("" | "0" | "off") => {
                let n = var("TARPON_D3D12_ENCODE_THREADS")
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(1);
                (n, false, false)
            }
            Some(v) if v == "check" || v.starts_with("check:") => {
                let n = v
                    .strip_prefix("check:")
                    .and_then(|n| n.parse::<usize>().ok())
                    .unwrap_or(3);
                (n, true, true)
            }
            Some(v) => (v.parse::<usize>().unwrap_or(3), false, true),
        };
        let c = Config {
            threads: threads.clamp(1, 8),
            check,
            relaxed,
        };
        if c.threads > 1 {
            let line = format!(
                "tarpon-d3d12: a submission's lists {} on up to {} threads \
                 ({}), parts of {} commands or more",
                if c.check {
                    "planned (not run)"
                } else {
                    "encoded"
                },
                c.threads,
                if c.relaxed {
                    "TARPON_ENCODE_PARALLEL"
                } else {
                    "TARPON_D3D12_ENCODE_THREADS"
                },
                part_min()
            );
            tracing::info!("{line}");
            eprintln!("{line}");
        }
        c
    })
}

/// Parts encoded on the workers since the start (for tests).
pub(crate) static PARTS_ON_WORKERS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// `TARPON_ENCODE_LANE_PARTS=1` (off by default; needs the relaxed
/// `TARPON_ENCODE_PARALLEL`): a submission on the second lane is cut into
/// parts like one on the first. A part carries its lane (`Batch::part_of`):
/// the lane's Metal queue, fence chain and order, and its commits keep
/// the lane's order through the submission's `Gate`; the caller still
/// returns only once every part is committed, so the two lanes' commit
/// order is what it was from one thread.
pub(crate) fn lane_parts() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_ENCODE_LANE_PARTS").is_ok_and(|v| !v.is_empty() && v != "0");
        if on {
            eprintln!("tarpon-d3d12: second-lane submissions are encoded in parts too (TARPON_ENCODE_LANE_PARTS)");
        }
        on
    })
}

/// Commands a part takes at least (`TARPON_D3D12_ENCODE_PART_MIN`, 384;
/// 1 in tests, to cut small submissions too): smaller submissions stay on
/// one thread.
fn part_min() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("TARPON_D3D12_ENCODE_PART_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(384)
    })
}

/// Which parts of a submission have committed all their command buffers.
pub(crate) struct Gate {
    done: Mutex<usize>,
    moved: Condvar,
    /// How many parts the submission has (the caller's included).
    parts: usize,
    /// Bit `k`: a thread is blocked in [`Gate::wait_for`]`(k)` (part `k` waits for its turn; bit `parts` is the
    /// caller waiting for the end of all of them).
    blocked: std::sync::atomic::AtomicU32,
}

impl Gate {
    fn new(parts: usize) -> Gate {
        Gate {
            done: Mutex::new(0),
            moved: Condvar::new(),
            parts,
            blocked: std::sync::atomic::AtomicU32::new(0),
        }
    }

    fn done_count(&self) -> std::sync::MutexGuard<'_, usize> {
        self.done.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Whether every part before part `index` is done.
    pub(crate) fn reached(&self, index: usize) -> bool {
        *self.done_count() >= index
    }

    /// Waits until every part before part `index` is done.
    pub(crate) fn wait_for(&self, index: usize) {
        let mut done = self.done_count();
        if *done >= index {
            return;
        }
        self.blocked.fetch_or(1 << index.min(31), Ordering::AcqRel);
        while *done < index {
            done = self.moved.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        self.blocked.fetch_and(!(1 << index.min(31)), Ordering::AcqRel);
    }

    /// Whether every part after part `index` is blocked waiting for its turn: none of them touches anything
    /// until part `index` is done (which the caller, part `index`'s thread, is not). Parts that are done count
    /// too, so a part before `index` is not asked about. Stale answers are safe in one direction only: a part
    /// that is about to block counts as running (the answer is false, and the caller asks again).
    pub(crate) fn others_wait_for_their_turn(&self, index: usize) -> bool {
        let blocked = self.blocked.load(Ordering::Acquire);
        (index + 1..self.parts).all(|k| blocked >> k & 1 == 1)
    }

    /// Part `index` has committed everything (after the parts before it).
    pub(crate) fn done(&self, index: usize) {
        let mut done = self.done_count();
        *done = (*done).max(index + 1);
        self.moved.notify_all();
    }
}

/// The lists of a submission, shared with the threads that encode them.
struct Lists(Vec<Arc<Recorded>>);

// SAFETY: the commands hold D3D12 objects of ours (free-threaded, as
// D3D12's are) and plain data; a list's commands are only read while it is
// encoded, and the submission waits for every part before it returns.
unsafe impl Send for Lists {}
// SAFETY: as above.
unsafe impl Sync for Lists {}

/// Why a submission stays on one thread (counted by `TARPON_ENCODE_PARALLEL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Fewer than two lists, or fewer commands than two parts take.
    Small,
    /// Encoders not in a chain, `TARPON_D3D12_SYNC`, the profile or the trace.
    Order,
    /// A submission on a second lane, or (strict) any second lane there is.
    Lane,
    /// A hold (`TarponExecuteHeld`) is in progress.
    Hold,
    /// Passes' attachments are counted in order (`actions`), or (strict)
    /// anything is counted.
    Counting,
    /// Heap translations or recorded Metal work in the lists.
    Metal,
    /// The Metal 4 runs (`TARPON_METAL4`) take their event values at the
    /// commit, which the parts do out of order.
    Metal4,
    /// A park hold of this queue lasts (`TARPON_D3D12_PARK_PARALLEL`), but
    /// the lists hold a command that can wait for its release
    /// ([`exec::may_drain`]): such a part would wait with the encoder lock
    /// the staging batch needs.
    HoldDrain,
    /// A hold lasts that is not a park hold of this queue
    /// (`TARPON_D3D12_PARK_PARALLEL` on).
    HoldNotPark,
}

const WHYS: usize = Why::HoldNotPark as usize + 1;
const WHY_NAMES: [&str; WHYS] = [
    "too small",
    "encoder order",
    "second lane",
    "hold",
    "counting",
    "heap translations or recorded Metal work",
    "Metal 4 runs",
    "hold (lists can drain)",
    "hold (not a park hold of the queue)",
];

/// What a piece of recorded Metal work (ray tracing builds) weighs when the
/// lists are cut into parts, in tenths of a microsecond
/// (`TARPON_ENCODE_METAL_WEIGHT`, 2 by default: as any other command, which
/// leaves the parts that carry them far longer than the plan thought; one
/// piece took about 1.4 ms of encoding in the RT census, so about 14000).
fn metal_weight() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("TARPON_ENCODE_METAL_WEIGHT")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(2)
    })
}

/// What a command costs to encode, in tenths of a microsecond, about (from
/// the encode profile of the title's frame: a draw 30, an indirect draw
/// 19, a dispatch 13, a copy 100, a barrier 7, root arguments 1).
fn cost(cmd: &Cmd) -> u32 {
    match cmd {
        Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::DispatchMesh(_) => 30,
        Cmd::Indirect { .. } => 19,
        Cmd::Dispatch(_) => 13,
        Cmd::CopyBuffer { .. }
        | Cmd::BufferToTexture { .. }
        | Cmd::TextureToBuffer { .. }
        | Cmd::TextureToTexture { .. } => 100,
        Cmd::ClearUav { .. } | Cmd::ClearColor { .. } | Cmd::ClearDepth { .. } => 50,
        Cmd::Targets { .. } => 150,
        Cmd::Barrier { .. } | Cmd::Discard { .. } => 7,
        Cmd::Metal(_) => metal_weight(),
        _ => 2,
    }
}

/// The decision for one submission.
pub(crate) enum Plan {
    /// One thread, for this reason.
    Serial(Why),
    /// Cut before these lists; and the cost of each part, as planned.
    Parts(Vec<usize>, Vec<u64>),
}

/// `TARPON_D3D12_PARK_PARALLEL=1` (off by default; `TARPON_AB` may toggle
/// it): a submission under a park hold of its own queue (`TARPON_PARK_HELD`)
/// is encoded in parts like any other, where nothing in its lists can wait
/// for the hold's release. Its parts put their command buffers into the hold
/// in turn ([`submit::Batch::release`]), so the items are in the order of
/// the lists as from one thread. The encode then takes a third to a half of
/// the time, and the landing's staging batch, which waits for the encoder
/// lock the held encode keeps, gets it that much sooner.
pub(crate) static PARK_PARALLEL: crate::ab::Switch = crate::ab::Switch::new("TARPON_D3D12_PARK_PARALLEL");

/// What a lasting hold means for the plan of a submission of a queue.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum HoldGate {
    /// No hold lasts.
    Free,
    /// A park hold of this queue lasts, and the switch is on: parts are
    /// allowed if no list can drain.
    Parked,
    /// One thread, for this reason.
    Serial(Why),
}

/// [`HoldGate`] for the hold `view` and a submission of `queue`, with the
/// switch `on` (and whether Metal 4 runs `mtl4`).
pub(crate) fn hold_gate(view: submit::HoldView, queue: usize, on: bool, mtl4: bool) -> HoldGate {
    if view.state == 0 {
        return HoldGate::Free;
    }
    // The switch off is the old rule. An encoder waiting for the release
    // (state 2) holds the lock lent to the release; a thread bypassing the
    // hold is the release path or the staging queue, whose own order the
    // hold does not keep; Metal 4 runs take their event values at the
    // commit.
    if !on || view.state != 1 || view.bypass || mtl4 {
        return HoldGate::Serial(Why::Hold);
    }
    if !view.park || view.queue != queue {
        return HoldGate::Serial(Why::HoldNotPark);
    }
    HoldGate::Parked
}

/// Where the lists are cut: the first list of each part after the first,
/// or why the submission stays on one thread.
pub(crate) fn decide(lists: &[Arc<Recorded>], batch: &Batch) -> Plan {
    let cfg = config();
    let n = cfg.threads;
    if n < 2 {
        return Plan::Serial(Why::Small);
    }
    if order::mode() != order::Mode::Chain || submit::sync() || submit::profile() || submit::enctime() || trace_on() {
        return Plan::Serial(Why::Order);
    }
    if (batch.lane != 0 && !(cfg.relaxed && lane_parts())) || (!cfg.relaxed && lanes::active()) {
        return Plan::Serial(Why::Lane);
    }
    let view = submit::hold_view();
    match hold_gate(view, batch.queue_address(), PARK_PARALLEL.on(), mtl4::enabled()) {
        HoldGate::Free => {}
        HoldGate::Serial(why) => {
            if view.park {
                submit::park_count(
                    if why == Why::HoldNotPark { submit::pc::SERIAL_NOT_PARK } else { submit::pc::SERIAL_OTHER },
                    1,
                );
            }
            return Plan::Serial(why);
        }
        HoldGate::Parked => {
            // Nothing in the lists may wait for the release: the part would
            // wait with the encoder lock the landing's staging batch needs.
            if let Some(why) = lists.iter().find_map(|l| exec::may_drain(l)) {
                submit::park_count(submit::pc::SERIAL_DRAIN, 1);
                submit::park_count(submit::pc::DRAIN_BY + why as usize, 1);
                return Plan::Serial(Why::HoldDrain);
            }
        }
    }
    let counting = if cfg.relaxed {
        actions::counting_in_order()
    } else {
        actions::counting()
    };
    if counting {
        return Plan::Serial(Why::Counting);
    }
    // Metal 4 runs take their event values in blocks of their own in parts
    // (`mtl4::PartRuns`); the strict switch keeps them off.
    if mtl4::enabled() && !cfg.relaxed {
        return Plan::Serial(Why::Metal4);
    }
    if lists.len() < 2 {
        return Plan::Serial(Why::Small);
    }
    let mut total = 0;
    let mut weight = Vec::with_capacity(lists.len());
    for recorded in lists {
        let mut w = 0u64;
        for c in &recorded.cmds {
            // Heap translations and recorded Metal work: a part that meets
            // recorded work takes its turn first (`Batch::metal`), so they stay
            // in order; the strict switch keeps them off.
            if !cfg.relaxed && matches!(c, Cmd::Translate(_) | Cmd::Metal(_)) {
                return Plan::Serial(Why::Metal);
            }
            w += u64::from(cost(c));
        }
        total += recorded.cmds.len();
        weight.push(w);
    }
    let parts = n.min(total / part_min()).min(lists.len());
    if parts < 2 {
        return Plan::Serial(Why::Small);
    }
    match cut(&weight, parts) {
        Some((cuts, costs)) => Plan::Parts(cuts, costs),
        None => Plan::Serial(Why::Small),
    }
}

/// Cuts lists of cost `weight` into up to `parts` parts of lists in a row
/// of about the same cost: the first list of each part after the first,
/// and each part's cost. None where no cut is left.
fn cut(weight: &[u64], parts: usize) -> Option<(Vec<usize>, Vec<u64>)> {
    let all: u64 = weight.iter().sum::<u64>().max(1);
    let mut cuts = Vec::with_capacity(parts.saturating_sub(1));
    let mut costs = vec![0u64];
    let mut seen = 0u64;
    let mut part = 0usize;
    for (i, &w) in weight.iter().enumerate() {
        // A list goes to the part its middle falls in.
        let of = (((seen + w / 2) * parts as u64 / all) as usize).min(parts - 1);
        if i > 0 && of > part {
            part = of;
            cuts.push(i);
            costs.push(0);
        }
        *costs.last_mut().unwrap_or(&mut 0) += w;
        seen += w;
    }
    (!cuts.is_empty()).then_some((cuts, costs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_get_about_the_same_cost() {
        // One heavy list among light ones: it stands alone.
        let (cuts, costs) = cut(&[10, 10, 10, 100, 10, 10, 10], 3).unwrap();
        assert_eq!(cuts, vec![3, 4]);
        assert_eq!(costs, vec![30, 100, 30]);
        // Even lists split evenly.
        let (cuts, costs) = cut(&[5; 12], 4).unwrap();
        assert_eq!(cuts, vec![3, 6, 9]);
        assert_eq!(costs, vec![15; 4]);
    }

    const Q: usize = 0x1000;

    fn view(state: u32, park: bool, queue: usize, bypass: bool) -> submit::HoldView {
        submit::HoldView { state, park, queue, bypass }
    }

    #[test]
    fn no_hold_leaves_the_plan_alone() {
        assert_eq!(hold_gate(view(0, false, 0, false), Q, true, false), HoldGate::Free);
        assert_eq!(hold_gate(view(0, false, 0, false), Q, false, false), HoldGate::Free);
    }

    #[test]
    fn switch_off_keeps_a_hold_on_one_thread() {
        assert_eq!(hold_gate(view(1, true, Q, false), Q, false, false), HoldGate::Serial(Why::Hold));
    }

    #[test]
    fn switch_on_allows_parts_under_a_park_hold_of_the_queue() {
        assert_eq!(hold_gate(view(1, true, Q, false), Q, true, false), HoldGate::Parked);
    }

    #[test]
    fn a_launch_hold_or_another_queues_hold_stays_on_one_thread() {
        assert_eq!(hold_gate(view(1, false, Q, false), Q, true, false), HoldGate::Serial(Why::HoldNotPark));
        assert_eq!(hold_gate(view(1, true, 0x2000, false), Q, true, false), HoldGate::Serial(Why::HoldNotPark));
    }

    #[test]
    fn an_encoder_waiting_for_the_release_keeps_one_thread() {
        assert_eq!(hold_gate(view(2, true, Q, false), Q, true, false), HoldGate::Serial(Why::Hold));
    }

    #[test]
    fn a_bypassing_thread_or_metal4_keeps_one_thread() {
        assert_eq!(hold_gate(view(1, true, Q, true), Q, true, false), HoldGate::Serial(Why::Hold));
        assert_eq!(hold_gate(view(1, true, Q, false), Q, true, true), HoldGate::Serial(Why::Hold));
    }

    #[test]
    fn lists_without_commands_that_drain_do_not_drain() {
        let none = Recorded { cmds: Vec::new(), has_geometry: false };
        assert!(exec::may_drain(&none).is_none());
        let some = Recorded { cmds: vec![Cmd::Dispatch([1, 1, 1])], has_geometry: false };
        assert!(exec::may_drain(&some).is_none());
    }

    #[test]
    fn nothing_is_cut_where_one_list_has_it_all() {
        assert!(cut(&[1000], 3).is_none());
        // Parts never exceed what the lists allow, and every list is in one.
        let (cuts, costs) = cut(&[1, 1], 8).unwrap();
        assert_eq!(cuts, vec![1]);
        assert_eq!(costs.iter().sum::<u64>(), 2);
    }
}

/// What [`plan`] decided for a submission.
#[derive(Default)]
pub(crate) struct Planned {
    /// A park hold of the batch's queue lasted at the plan: the encoding is
    /// counted by [`Planned::held_encoded`].
    under_park: bool,
    /// Where to cut (run in parts), or none (one thread).
    pub cuts: Option<Vec<usize>>,
    /// `check`: the cost of each part the plan would have made.
    checked: Option<Vec<u64>>,
}

/// [`decide`] as the callers use it, counted. In `check` the submission
/// always runs on one thread; [`Planned::observe`] counts what the plan
/// would have saved.
pub(crate) fn plan(lists: &[Arc<Recorded>], batch: &Batch) -> Planned {
    let cfg = config();
    if cfg.threads < 2 {
        return Planned::default();
    }
    let started = Instant::now();
    let view = submit::hold_view();
    let under_park = view.state != 0 && view.park && view.queue == batch.queue_address();
    let d = decide(lists, batch);
    add(St::PlanUs, started.elapsed().as_micros() as u64);
    add(St::Submissions, 1);
    match d {
        Plan::Serial(why) => {
            WHY_COUNT[why as usize].fetch_add(1, Ordering::Relaxed);
            Planned { under_park, ..Planned::default() }
        }
        Plan::Parts(cuts, costs) => {
            if cfg.check {
                Planned {
                    under_park,
                    cuts: None,
                    checked: Some(costs),
                }
            } else {
                if under_park {
                    submit::park_count(submit::pc::CUT, 1);
                    submit::park_count(submit::pc::CUT_PARTS, cuts.len() as u64 + 1);
                }
                Planned {
                    under_park,
                    cuts: Some(cuts),
                    checked: None,
                }
            }
        }
    }
}

impl Planned {
    /// The encoding of the lists took `took`: counted for a submission
    /// under a park hold of its queue (cut in parts, or on one thread), to
    /// compare the held encode's wall time.
    pub(crate) fn held_encoded(&self, took: Duration) {
        if !self.under_park {
            return;
        }
        let us = took.as_micros() as u64;
        if self.cuts.is_some() {
            submit::park_count(submit::pc::ENCODE_CUT_US, us);
        } else {
            submit::park_count(submit::pc::ENCODE_SERIAL_US, us);
            submit::park_count(submit::pc::ENCODE_SERIAL, 1);
        }
    }

    /// `check`: counts the plan of a submission that was encoded on one
    /// thread in `serial` (what it would have saved, by cost: the cost of
    /// the largest part over the whole).
    pub(crate) fn observe(&self, serial: Duration) {
        let us = serial.as_micros() as u64;
        if config().threads > 1 {
            add(St::SerialUs, us);
        }
        if let Some(costs) = &self.checked {
            let all: u64 = costs.iter().sum();
            let max = costs.iter().copied().max().unwrap_or(0);
            add(St::Eligible, 1);
            add(St::CheckedParts, costs.len() as u64);
            add(St::EligibleSerialUs, us);
            add(St::EligibleCriticalUs, us * max / all.max(1));
        }
    }
}

/// What the encoding on several threads cost and saved, per frame
/// (`report`).
#[derive(Clone, Copy)]
pub(crate) enum St {
    Submissions,
    /// Submissions run in parts, and their parts.
    Run,
    RunParts,
    /// Microseconds of making the plans.
    PlanUs,
    /// Microseconds the caller spent encoding its own part, committing it
    /// (its turn) and waiting for the others.
    CallerRunUs,
    CallerCommitUs,
    GateWaitUs,
    /// Microseconds the worker threads' parts took, end to end.
    WorkerUs,
    /// `check`: submissions that would have been cut, their parts, the
    /// microseconds they took on one thread and the estimate for the largest
    /// part (by cost) alone; the microseconds of all submissions' one-thread
    /// encoding.
    Eligible,
    CheckedParts,
    EligibleSerialUs,
    EligibleCriticalUs,
    SerialUs,
}

/// Why a part waits for the parts before it to commit ([`part_wait`]).
#[derive(Clone, Copy)]
pub(crate) enum Turn {
    /// The part's end.
    Finish,
    /// Recorded Metal work (`Batch::metal`: ray tracing builds).
    Metal,
    /// A command buffer made before its turn, released.
    Held,
    /// A drain (a wait for the GPU).
    Drain,
}

/// Per part index (the last row takes the rest): parts, microseconds of
/// encoding end to end, microseconds waiting for the turn by [`Turn`], and
/// microseconds in recorded Metal work.
const PART_ROWS: usize = 8;
static PART: [[AtomicU64; 8]; PART_ROWS] = [const { [const { AtomicU64::new(0) }; 8] }; PART_ROWS];

fn part_add(index: usize, field: usize, n: u64) {
    PART[index.min(PART_ROWS - 1)][field].fetch_add(n, Ordering::Relaxed);
}

/// Part `index` ran for `us`.
fn part_run(index: usize, us: u64) {
    part_add(index, 0, 1);
    part_add(index, 1, us);
}

/// Part `index` waited `us` for its turn, `why`.
pub(crate) fn part_wait(index: usize, why: Turn, us: u64) {
    part_add(index, 2 + why as usize, us);
}

/// Part `index` spent `us` in recorded Metal work.
pub(crate) fn part_metal(index: usize, us: u64) {
    part_add(index, 6, us);
}

fn part_line(per: f64) -> String {
    let mut rows = Vec::new();
    for (i, row) in PART.iter().enumerate() {
        let v: Vec<f64> = row.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64).collect();
        if v[0] == 0.0 {
            continue;
        }
        let ms = |k: usize| v[k] / 1e3 / per;
        rows.push(format!(
            "part {}{}: {:.1} runs, encode {:.1} ms, waiting for the turn {:.1} ms (at its end {:.1}, recorded Metal work {:.1}, held release {:.1}, drains {:.1}), in recorded Metal work {:.1} ms",
            i,
            if i == PART_ROWS - 1 { "+" } else { "" },
            v[0] / per,
            ms(1),
            ms(2) + ms(3) + ms(4) + ms(5),
            ms(2),
            ms(3),
            ms(4),
            ms(5),
            ms(6),
        ));
    }
    rows.join("; ")
}

const STS: usize = St::SerialUs as usize + 1;
static STAT: [AtomicU64; STS] = [const { AtomicU64::new(0) }; STS];
static WHY_COUNT: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];

fn add(s: St, n: u64) {
    STAT[s as usize].fetch_add(n, Ordering::Relaxed);
}

/// The line of the frame statistics for the encoding on several threads
/// (nothing where it is off), zeroed with every call.
pub(crate) fn report(per: f64, unit: &str) -> Option<String> {
    let cfg = config();
    if cfg.threads < 2 {
        return None;
    }
    let v: Vec<u64> = STAT.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    let why: Vec<u64> = WHY_COUNT
        .iter()
        .map(|a| a.swap(0, Ordering::Relaxed))
        .collect();
    let g = |s: St| v[s as usize] as f64;
    let ms = |s: St| g(s) / 1e3 / per;
    let n = |s: St| g(s) / per;
    let declined: Vec<String> = why
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(i, &c)| format!("{:.1} {}", c as f64 / per, WHY_NAMES[i]))
        .collect();
    let declined = if declined.is_empty() {
        "none".to_string()
    } else {
        declined.join(", ")
    };
    Some(if cfg.check {
        format!(
            "tarpon-d3d12: encode parallel check per {unit} ({} threads planned, nothing run in parallel): \
             {:.1} submissions, {:.1} one-thread encode ms; {:.1} would be cut in {:.1} parts, taking {:.1} ms on one \
             thread, about {:.1} ms with the largest part alone (could save about {:.1} ms on the critical path); \
             kept on one thread: {declined}; plans cost {:.2} ms",
            cfg.threads,
            n(St::Submissions),
            ms(St::SerialUs),
            n(St::Eligible),
            n(St::CheckedParts),
            ms(St::EligibleSerialUs),
            ms(St::EligibleCriticalUs),
            ms(St::EligibleSerialUs) - ms(St::EligibleCriticalUs),
            ms(St::PlanUs),
        )
    } else {
        format!(
            "tarpon-d3d12: encode parallel per {unit} ({} threads): {:.1} submissions, {:.1} cut in {:.1} parts; \
             caller ms: own part {:.1}, committing it {:.1}, waiting for the other parts {:.1}; workers' parts {:.1} ms \
             of CPU on {} threads; kept on one thread: {declined}; plans cost {:.2} ms; by part index: {}",
            cfg.threads,
            n(St::Submissions),
            n(St::Run),
            n(St::RunParts),
            ms(St::CallerRunUs),
            ms(St::CallerCommitUs),
            ms(St::GateWaitUs),
            ms(St::WorkerUs),
            cfg.threads - 1,
            ms(St::PlanUs),
            part_line(per),
        )
    })
}

type Job = Box<dyn FnOnce() + Send>;

/// The threads of ours, one per part after the first.
fn workers() -> &'static Mutex<Vec<Sender<Job>>> {
    static WORKERS: OnceLock<Mutex<Vec<Sender<Job>>>> = OnceLock::new();
    WORKERS.get_or_init(|| Mutex::new(Vec::new()))
}

fn worker(jobs: Receiver<Job>) {
    while let Ok(job) = jobs.recv() {
        // A part that panicked is marked done all the same (`Finish`); the
        // thread stays for the next.
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).is_err() {
            eprintln!("tarpon-d3d12: encoding a part of a submission panicked");
        }
    }
}

/// Runs `job` on worker `k`, started once.
fn run_on(k: usize, job: Job) {
    let mut w = workers().lock().unwrap_or_else(|e| e.into_inner());
    while w.len() <= k {
        let (tx, rx) = channel::<Job>();
        let name = format!("tarpon-d3d12 encode {}", w.len() + 1);
        std::thread::Builder::new()
            .name(name)
            .spawn(move || worker(rx))
            .expect("a thread to encode on");
        w.push(tx);
    }
    // A worker only stops with the process.
    let _ = w[k].send(job);
}

/// The calling thread's priority, given to the workers for the part they
/// take (the caller may be raised, `TARPON_HOST_QOS`).
fn priority() -> i32 {
    use windows::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};
    // SAFETY: the calling thread's own priority.
    unsafe { GetThreadPriority(GetCurrentThread()) }
}

fn set_priority(p: i32) {
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY,
    };
    // SAFETY: the calling thread's own priority.
    unsafe {
        if GetThreadPriority(GetCurrentThread()) != p {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY(p));
        }
    }
}

/// Marks a part done even where its encoding panicked, so the parts after
/// it and the caller go on.
struct Finish<'a>(&'a Gate, usize, bool);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        if !self.2 {
            self.0.wait_for(self.1);
            self.0.done(self.1);
        }
    }
}

/// Encodes `lists` cut at `cuts` (`plan`): the first part into `batch` on
/// this thread, the others on the workers; returns once all are committed.
pub(crate) fn encode(batch: &mut Batch, lists: Vec<Arc<Recorded>>, cuts: &[usize]) {
    let gpu = batch.gpu;
    let of = batch.part_of();
    let parts = cuts.len() + 1;
    let gate = Arc::new(Gate::new(parts));
    let lists = Arc::new(Lists(lists));
    let priority = priority();
    let runs = mtl4::PartRuns::begin(batch.gpu, lanes::metal_queue(batch.gpu, batch.lane), parts);
    submit::add(submit::S::Parallel, 1);
    submit::add(submit::S::Parts, parts as u64);
    add(St::Run, 1);
    add(St::RunParts, parts as u64);
    let bounds: Vec<(usize, usize)> = std::iter::once(0)
        .chain(cuts.iter().copied())
        .zip(cuts.iter().copied().chain(std::iter::once(lists.0.len())))
        .collect();
    for (k, &(from, to)) in bounds.iter().enumerate().skip(1) {
        let (gate, lists, runs) = (gate.clone(), lists.clone(), runs.clone());
        let last = k == parts - 1;
        run_on(
            k - 1,
            Box::new(move || {
                set_priority(priority);
                let began = Instant::now();
                let mut finish = Finish(&gate, k, false);
                let mut part = Part::new(gate.clone(), k, last);
                part.set_runs(runs);
                let mut b = Batch::part(gpu, of, part);
                let mut state = exec::State::default();
                // Where only the frame statistics count passes' attachments
                // (`TARPON_FRAME_BUDGET=1`), the part looks ahead in all lists.
                b.cursor.lists(&lists.0);
                for (i, recorded) in lists.0[from..to].iter().enumerate() {
                    b.cursor.list = from + i;
                    exec::run(recorded, &mut state, &mut b);
                }
                b.finish_part();
                add(St::WorkerUs, began.elapsed().as_micros() as u64);
                part_run(k, began.elapsed().as_micros() as u64);
                PARTS_ON_WORKERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                finish.2 = true;
                drop(b);
            }),
        );
    }
    batch.begin_parts(gate.clone(), false, runs.clone());
    let (from, to) = bounds[0];
    let mut state = exec::State::default();
    let began = Instant::now();
    batch.cursor.lists(&lists.0);
    for (i, recorded) in lists.0[from..to].iter().enumerate() {
        batch.cursor.list = from + i;
        exec::run(recorded, &mut state, batch);
    }
    let ran = Instant::now();
    batch.finish_part();
    let committed = Instant::now();
    gate.wait_for(parts);
    if let Some(runs) = &runs {
        runs.finish();
    }
    add(St::CallerRunUs, (ran - began).as_micros() as u64);
    part_run(0, (committed - began).as_micros() as u64);
    add(St::CallerCommitUs, (committed - ran).as_micros() as u64);
    add(St::GateWaitUs, committed.elapsed().as_micros() as u64);
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    #[test]
    fn the_parts_after_a_part_are_quiet_only_when_each_waits_for_its_turn() {
        let gate = Arc::new(Gate::new(4));
        // Part 3 alone is not enough: parts 1 and 2 still run.
        assert!(!gate.others_wait_for_their_turn(0));
        let waiters: Vec<_> = (1..4)
            .map(|k| {
                let g = gate.clone();
                std::thread::spawn(move || g.wait_for(k))
            })
            .collect();
        let t = Instant::now();
        while !gate.others_wait_for_their_turn(0) {
            assert!(t.elapsed() < Duration::from_secs(5), "all three wait");
            std::thread::sleep(Duration::from_millis(1));
        }
        // The last part (3) has nobody after it; part 2 is quiet only if 3 waits.
        assert!(gate.others_wait_for_their_turn(2) && gate.others_wait_for_their_turn(3));
        gate.done(0);
        waiters.into_iter().for_each(|w| {
            // Parts 2 and 3 still wait for the parts before them: release all.
            gate.done(1);
            gate.done(2);
            w.join().unwrap();
        });
        assert!(gate.reached(3));
    }
}
