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

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar};

use super::*;
use submit::{Batch, Part};

/// Threads a submission is encoded on (`MANGROVE_D3D12_ENCODE_THREADS`, 1:
/// the caller's alone; at most 8).
pub(crate) fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("MANGROVE_D3D12_ENCODE_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, 8);
        if n > 1 {
            let line = format!(
                "mangrove-d3d12: a submission's lists encoded on up to {n} threads \
                 (MANGROVE_D3D12_ENCODE_THREADS), parts of {} commands or more",
                part_min()
            );
            tracing::info!("{line}");
            eprintln!("{line}");
        }
        n
    })
}

/// Parts encoded on the workers since the start (for tests).
pub(crate) static PARTS_ON_WORKERS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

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

/// Where the lists are cut: the first list of each part after the first,
/// or `None` where the submission stays on one thread.
pub(crate) fn plan(lists: &[Arc<Recorded>], batch: &Batch) -> Option<Vec<usize>> {
    let n = threads();
    if n < 2
        || lists.len() < 2
        || order::mode() != order::Mode::Chain
        || submit::sync()
        || submit::profile()
        || trace_on()
        || batch.lane != 0
        || lanes::active()
        || submit::hold_state() != 0
        || actions::counting()
    {
        return None;
    }
    let mut total = 0;
    for recorded in lists {
        if recorded
            .cmds
            .iter()
            .any(|c| matches!(c, Cmd::Translate(_) | Cmd::Metal(_)))
        {
            return None;
        }
        total += recorded.cmds.len();
    }
    let parts = n.min(total / part_min()).min(lists.len());
    if parts < 2 {
        return None;
    }
    // About `total / parts` commands each, cut between lists.
    let mut cuts = Vec::with_capacity(parts - 1);
    let mut seen = 0;
    for (i, recorded) in lists.iter().enumerate() {
        let next = cuts.len() + 1;
        if next < parts && i > 0 && seen >= total * next / parts && cuts.last() != Some(&i) {
            cuts.push(i);
        }
        seen += recorded.cmds.len();
    }
    (!cuts.is_empty()).then_some(cuts)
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
    submit::add(submit::S::Parallel, 1);
    submit::add(submit::S::Parts, parts as u64);
    let bounds: Vec<(usize, usize)> = std::iter::once(0)
        .chain(cuts.iter().copied())
        .zip(cuts.iter().copied().chain(std::iter::once(lists.0.len())))
        .collect();
    for (k, &(from, to)) in bounds.iter().enumerate().skip(1) {
        let (gate, lists) = (gate.clone(), lists.clone());
        let last = k == parts - 1;
        run_on(
            k - 1,
            Box::new(move || {
                set_priority(priority);
                let mut finish = Finish(&gate, k, false);
                let mut b = Batch::part(gpu, of, Part::new(gate.clone(), k, last));
                let mut state = exec::State::default();
                for recorded in &lists.0[from..to] {
                    exec::run(recorded, &mut state, &mut b);
                }
                b.finish_part();
                PARTS_ON_WORKERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                finish.2 = true;
                drop(b);
            }),
        );
    }
    batch.begin_parts(gate.clone(), false);
    let (from, to) = bounds[0];
    let mut state = exec::State::default();
    for recorded in &lists.0[from..to] {
        exec::run(recorded, &mut state, batch);
    }
    batch.finish_part();
    gate.wait_for(parts);
}
