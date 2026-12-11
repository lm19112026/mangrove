//! A submission's lists encoded on several threads
//! (`MANGROVE_D3D12_ENCODE_THREADS=n`, 1 by default: all on the caller's).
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
//! `MANGROVE_D3D12_SYNC`, the profile or the trace; a submission with heap
//! translations or recorded Metal work in its lists, or of fewer than
//! [`part_min`] commands a part, is encoded on one thread as before. So is a
//! submission on a second lane (`lanes`) or while a hold lasts
//! (`MangroveExecuteHeld`, whose command buffers are held in submission
//! order), and where passes' attachments are counted (`actions`).
//!
//! Ported from the old line's 53ddb01eb.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar};
use std::time::{Duration, Instant};

use super::*;
use submit::{Batch, Part};

/// How submissions are encoded: `MANGROVE_ENCODE_PARALLEL=<n>` (relaxed:
/// the standing play set's `MANGROVE_ASYNC_QUEUE` second lane and
/// `MANGROVE_FRAME_BUDGET` counting no longer keep it off), `=check[:<n>]`
/// (the plan is made and counted for every submission, as for `<n>` threads
/// (3 by default), but nothing runs in parallel) or the older
/// `MANGROVE_D3D12_ENCODE_THREADS=<n>` (strict, as it was ported).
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
    static C: OnceLock<Config> = OnceLock::new();
    *C.get_or_init(|| {
        let var = |k: &str| std::env::var(k).ok().map(|v| v.trim().to_string());
        let (threads, check, relaxed) = match var("MANGROVE_ENCODE_PARALLEL").as_deref() {
            None | Some("" | "0" | "off") => {
                let n = var("MANGROVE_D3D12_ENCODE_THREADS")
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
                "mangrove-d3d12: a submission's lists {} on up to {} threads \
                 ({}), parts of {} commands or more",
                if c.check {
                    "planned (not run)"
                } else {
                    "encoded"
                },
                c.threads,
                if c.relaxed {
                    "MANGROVE_ENCODE_PARALLEL"
                } else {
                    "MANGROVE_D3D12_ENCODE_THREADS"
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

/// `MANGROVE_ENCODE_LANE_PARTS=1` (off by default; needs the relaxed
/// `MANGROVE_ENCODE_PARALLEL`): a submission on the second lane is cut into
/// parts like one on the first. A part carries its lane (`Batch::part_of`):
/// the lane's Metal queue, fence chain and order, and its commits keep
/// the lane's order through the submission's `Gate`; the caller still
/// returns only once every part is committed, so the two lanes' commit
/// order is what it was from one thread.
pub(crate) fn lane_parts() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MANGROVE_ENCODE_LANE_PARTS").is_ok_and(|v| !v.is_empty() && v != "0");
        if on {
            eprintln!("mangrove-d3d12: second-lane submissions are encoded in parts too (MANGROVE_ENCODE_LANE_PARTS)");
        }
        on
    })
}

/// Commands a part takes at least (`MANGROVE_D3D12_ENCODE_PART_MIN`, 384;
/// 1 in tests, to cut small submissions too): smaller submissions stay on
/// one thread.
fn part_min() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("MANGROVE_D3D12_ENCODE_PART_MIN")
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
}

impl Gate {
    fn new() -> Gate {
        Gate {
            done: Mutex::new(0),
            moved: Condvar::new(),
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
        while *done < index {
            done = self.moved.wait(done).unwrap_or_else(|e| e.into_inner());
        }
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

/// Why a submission stays on one thread (counted by `MANGROVE_ENCODE_PARALLEL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Fewer than two lists, or fewer commands than two parts take.
    Small,
    /// Encoders not in a chain, `MANGROVE_D3D12_SYNC`, the profile or the trace.
    Order,
    /// A submission on a second lane, or (strict) any second lane there is.
    Lane,
    /// A hold (`MangroveExecuteHeld`) is in progress.
    Hold,
    /// Passes' attachments are counted in order (`actions`), or (strict)
    /// anything is counted.
    Counting,
    /// Heap translations or recorded Metal work in the lists.
    Metal,
    /// The Metal 4 runs (`MANGROVE_METAL4`) take their event values at the
    /// commit, which the parts do out of order.
    Metal4,
}

const WHYS: usize = Why::Metal4 as usize + 1;
const WHY_NAMES: [&str; WHYS] = [
    "too small",
    "encoder order",
    "second lane",
    "hold",
    "counting",
    "heap translations or recorded Metal work",
    "Metal 4 runs",
];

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

/// Where the lists are cut: the first list of each part after the first,
/// or why the submission stays on one thread.
pub(crate) fn decide(lists: &[Arc<Recorded>], batch: &Batch) -> Plan {
    let cfg = config();
    let n = cfg.threads;
    if n < 2 {
        return Plan::Serial(Why::Small);
    }
    if order::mode() != order::Mode::Chain || submit::sync() || submit::profile() || trace_on() {
        return Plan::Serial(Why::Order);
    }
    if (batch.lane != 0 && !(cfg.relaxed && lane_parts())) || (!cfg.relaxed && lanes::active()) {
        return Plan::Serial(Why::Lane);
    }
    if submit::hold_state() != 0 {
        return Plan::Serial(Why::Hold);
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
    let d = decide(lists, batch);
    add(St::PlanUs, started.elapsed().as_micros() as u64);
    add(St::Submissions, 1);
    match d {
        Plan::Serial(why) => {
            WHY_COUNT[why as usize].fetch_add(1, Ordering::Relaxed);
            Planned::default()
        }
        Plan::Parts(cuts, costs) => {
            if cfg.check {
                Planned {
                    cuts: None,
                    checked: Some(costs),
                }
            } else {
                Planned {
                    cuts: Some(cuts),
                    checked: None,
                }
            }
        }
    }
}

impl Planned {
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
            "mangrove-d3d12: encode parallel check per {unit} ({} threads planned, nothing run in parallel): \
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
            "mangrove-d3d12: encode parallel per {unit} ({} threads): {:.1} submissions, {:.1} cut in {:.1} parts; \
             caller ms: own part {:.1}, committing it {:.1}, waiting for the other parts {:.1}; workers' parts {:.1} ms \
             of CPU on {} threads; kept on one thread: {declined}; plans cost {:.2} ms",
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
            eprintln!("mangrove-d3d12: encoding a part of a submission panicked");
        }
    }
}

/// Runs `job` on worker `k`, started once.
fn run_on(k: usize, job: Job) {
    let mut w = workers().lock().unwrap_or_else(|e| e.into_inner());
    while w.len() <= k {
        let (tx, rx) = channel::<Job>();
        let name = format!("mangrove-d3d12 encode {}", w.len() + 1);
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
/// take (the caller may be raised, `MANGROVE_HOST_QOS`).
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
    let gate = Arc::new(Gate::new());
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
                // (`MANGROVE_FRAME_BUDGET=1`), the part looks ahead in all lists.
                b.cursor.lists(&lists.0);
                for (i, recorded) in lists.0[from..to].iter().enumerate() {
                    b.cursor.list = from + i;
                    exec::run(recorded, &mut state, &mut b);
                }
                b.finish_part();
                add(St::WorkerUs, began.elapsed().as_micros() as u64);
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
    add(St::CallerCommitUs, (committed - ran).as_micros() as u64);
    add(St::GateWaitUs, committed.elapsed().as_micros() as u64);
}
