//! `MANGROVE_POOL_WAITS=1`: a fork-join pool whose idle threads poll for
//! work briefly and then sleep, for the heap sync's parts
//! (`mangrove-sync-par`) and the texture workers, instead of rayon's.
//!
//! An idle rayon worker yields 32 times (`thread::yield_now`, under Wine
//! `NtYieldExecution`, a system call each) before it sleeps, after every
//! piece of work: ~3 ms a frame on the sync helpers and ~2 on the texture
//! workers in GTA VI (mt187's profile). Here a thread that runs out of work
//! polls the pool's generation counter with `spin_loop` for
//! [`spin_ns`] (no system call) and then waits on a condition variable; the
//! caller works on the job too and waits the same way for the threads that
//! joined it.
//!
//! One job at a time: a caller that finds the pool busy (another caller's
//! job), or that is a pool thread itself, runs its job on its own thread.
//! A panic in a job is caught where it happened and raised in the caller
//! once every thread has left the job (its closure borrows the caller's
//! stack).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

/// Whether our pools replace rayon's (`MANGROVE_POOL_WAITS=1`, off by
/// default).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MANGROVE_POOL_WAITS");
        if on {
            tracing::info!(
                spin_us = spin_ns() / 1000,
                "the sync helpers and texture workers poll, then sleep when idle (MANGROVE_POOL_WAITS)"
            );
        }
        on
    })
}

/// How long an idle thread polls for the next job before it sleeps
/// (`MANGROVE_POOL_SPIN_US`, 30 by default, at most 1000).
fn spin_ns() -> u64 {
    static NS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *NS.get_or_init(|| {
        std::env::var("MANGROVE_POOL_SPIN_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(30)
            .min(1000)
            * 1000
    })
}

/// A job: `f(i)` for each `i` below `n`, handed out by `next`. Both live on
/// the caller's stack until every thread that joined has left.
#[derive(Clone, Copy)]
struct Job {
    f: *const (dyn Fn(usize) + Sync + 'static),
    n: usize,
    next: *const AtomicUsize,
}

// SAFETY: the pointers are used only while the caller waits for the job's
// threads (see `Pool::for_each`); `f` is `Sync`.
unsafe impl Send for Job {}

#[derive(Default)]
struct State {
    /// The job threads may join, if any.
    job: Option<Job>,
    /// Threads in the job.
    active: usize,
    /// The first panic in a pool thread.
    panic: Option<Box<dyn std::any::Any + Send>>,
}

struct Shared {
    state: Mutex<State>,
    /// Advanced with each job, for idle threads to poll.
    generation: AtomicU64,
    /// [`State::active`], for the caller to poll.
    active: AtomicUsize,
    /// Pool threads waiting for a job; wakes them.
    asleep: AtomicUsize,
    work: Condvar,
    done: Condvar,
    /// A caller has the pool.
    busy: AtomicBool,
}

thread_local! {
    /// This thread is one of a pool's, or runs a job now.
    static IN_POOL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A fixed set of threads that run [`Pool::for_each`]'s jobs with the
/// caller.
pub(crate) struct Pool {
    shared: Arc<Shared>,
}

impl Pool {
    /// `threads` threads named `name` and their number, each running
    /// `started` first.
    pub(crate) fn new(name: &str, threads: usize, started: fn()) -> std::io::Result<Self> {
        let name = name.to_owned();
        Self::new_each(move |k| format!("{name} {k}"), threads, move |_| started())
    }

    /// `threads` threads, thread `k` named `name(k)` and running
    /// `started(k)` first (`MANGROVE_SYNC_PARTS`: a pool of raised parts and
    /// of helpers, `crate::sync_parallel`).
    pub(crate) fn new_each(
        name: impl Fn(usize) -> String,
        threads: usize,
        started: impl Fn(usize) + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        let started = Arc::new(started);
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            generation: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            asleep: AtomicUsize::new(0),
            work: Condvar::new(),
            done: Condvar::new(),
            busy: AtomicBool::new(false),
        });
        for k in 0..threads {
            let shared = shared.clone();
            let started = started.clone();
            std::thread::Builder::new().name(name(k)).spawn(move || {
                IN_POOL.with(|p| p.set(true));
                started(k);
                work(&shared);
            })?;
        }
        Ok(Pool { shared })
    }

    /// Runs `f(i)` for each `i` below `n` on the pool's threads and this
    /// one, and returns when all have run (a panic in one is raised here).
    pub(crate) fn for_each(&self, n: usize, f: impl Fn(usize) + Sync) {
        let s = &*self.shared;
        if n <= 1 || IN_POOL.with(std::cell::Cell::get) || s.busy.swap(true, Acquire) {
            (0..n).for_each(f);
            return;
        }
        self.post(n, f);
    }

    /// Runs `f` once on each thread that joins: this one, the pool's
    /// threads that see the job while it is posted, and guests
    /// ([`Pool::help`]); returns when all have left (`MANGROVE_SYNC_PARTS`:
    /// each takes chunks from a queue of the caller's until it gets none).
    /// A caller that finds the pool busy, or is in a job, runs it alone.
    pub(crate) fn each_thread(&self, f: impl Fn() + Sync) {
        let s = &*self.shared;
        if IN_POOL.with(std::cell::Cell::get) || s.busy.swap(true, Acquire) {
            f();
            return;
        }
        self.post(ONCE, |_| f());
    }

    /// Posts the job (the pool is this caller's: `busy` taken), works on it
    /// and waits for the threads that joined.
    fn post(&self, n: usize, f: impl Fn(usize) + Sync) {
        let s = &*self.shared;
        let next = AtomicUsize::new(0);
        let f: &(dyn Fn(usize) + Sync) = &f;
        // SAFETY: only the lifetime is erased; the job is taken back below
        // and every thread that joined it has left before this returns.
        let f: *const (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(f) };
        {
            let mut state = s.state.lock().unwrap_or_else(|e| e.into_inner());
            state.job = Some(Job { f, n, next: &next });
            s.generation.fetch_add(1, Release);
        }
        if s.asleep.load(Acquire) > 0 {
            s.work.notify_all();
        }
        let _in = InPool::enter();
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: `f` is the closure above, alive for this call.
            run(unsafe { &*f }, n, &next)
        }));
        let panic = {
            let mut state = s.state.lock().unwrap_or_else(|e| e.into_inner());
            state.job = None;
            drop(state);
            // The threads that joined finish their last `f` and leave.
            let polled = std::time::Instant::now();
            while s.active.load(Acquire) > 0 && (polled.elapsed().as_nanos() as u64) < spin_ns() {
                std::hint::spin_loop();
            }
            let mut state = s.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.active > 0 {
                state = s.done.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.panic.take()
        };
        s.busy.store(false, Release);
        if let Err(p) = mine {
            std::panic::resume_unwind(p);
        }
        if let Some(p) = panic {
            std::panic::resume_unwind(p);
        }
    }
}

impl Pool {
    /// A thread that is not the pool's and has nothing to do meanwhile
    /// joins the job another caller posted, if one is posted that it has
    /// not joined (`seen`: the pool's generation it looked at last, any
    /// value never reached at first), and leaves when the job's indices are
    /// handed out: true if it joined one (`MANGROVE_SYNC_PARTS`: a thread
    /// waiting for the sync in progress makes parts of it). As a pool
    /// thread's: the caller waits for it, a panic of its is raised there.
    pub(crate) fn help(&self, seen: &mut u64) -> bool {
        let s = &*self.shared;
        if s.generation.load(Acquire) == *seen || IN_POOL.with(std::cell::Cell::get) {
            return false;
        }
        let mut state = s.state.lock().unwrap_or_else(|e| e.into_inner());
        *seen = s.generation.load(Acquire);
        let Some(job) = state.job else {
            return false;
        };
        state.active += 1;
        s.active.store(state.active, Release);
        drop(state);
        let _in = InPool::enter();
        // SAFETY: as a pool thread's (`work`): the caller keeps `f` and
        // `next` alive until `active` is back to 0, which the leaving below
        // counts.
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            run(&*job.f, job.n, &*job.next)
        }));
        let mut state = s.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(p) = ran {
            state.panic.get_or_insert(p);
        }
        state.active -= 1;
        s.active.store(state.active, Release);
        if state.active == 0 {
            s.done.notify_all();
        }
        true
    }
}

/// Marks this thread as running a job while it lives.
struct InPool(bool);

impl InPool {
    fn enter() -> Self {
        InPool(IN_POOL.with(|p| p.replace(true)))
    }
}

impl Drop for InPool {
    fn drop(&mut self) {
        IN_POOL.with(|p| p.set(self.0));
    }
}

/// A job's `n` for [`Pool::each_thread`]: `f(0)` once on each thread.
const ONCE: usize = usize::MAX;

fn run(f: &(dyn Fn(usize) + Sync), n: usize, next: &AtomicUsize) {
    if n == ONCE {
        f(0);
        return;
    }
    loop {
        let i = next.fetch_add(1, Relaxed);
        if i >= n {
            return;
        }
        f(i);
    }
}

/// A pool thread: joins each job it sees, polls for the next one for
/// [`spin_ns`], then sleeps until one comes.
fn work(s: &Shared) {
    let mut seen = 0u64;
    loop {
        // Poll, no system call.
        let polled = std::time::Instant::now();
        while s.generation.load(Acquire) == seen && (polled.elapsed().as_nanos() as u64) < spin_ns()
        {
            std::hint::spin_loop();
        }
        let mut state = s.state.lock().unwrap_or_else(|e| e.into_inner());
        let job = loop {
            let generation = s.generation.load(Acquire);
            if generation != seen {
                seen = generation;
                if let Some(job) = state.job {
                    break job;
                }
            }
            s.asleep.fetch_add(1, AcqRel);
            state = s.work.wait(state).unwrap_or_else(|e| e.into_inner());
            s.asleep.fetch_sub(1, AcqRel);
        };
        state.active += 1;
        s.active.store(state.active, Release);
        drop(state);
        // SAFETY: the caller keeps `f` and `next` alive until `active` is
        // back to 0, which this thread's leaving below counts.
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            run(&*job.f, job.n, &*job.next)
        }));
        let mut state = s.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(p) = ran {
            state.panic.get_or_insert(p);
        }
        state.active -= 1;
        s.active.store(state.active, Release);
        if state.active == 0 {
            s.done.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    /// Every index runs once, on several threads, job after job; a nested
    /// call and one from another caller meanwhile run on their own thread.
    #[test]
    fn each_index_runs_once() {
        let pool = Pool::new("fork test", 3, || {}).unwrap();
        for round in 0..200 {
            let n = 1 + round % 97;
            let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            pool.for_each(n, |i| {
                hits[i].fetch_add(1, Relaxed);
                if i == 0 {
                    // Nested: inline.
                    pool.for_each(3, |_| {});
                }
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1), "round {round}");
        }
        let total = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..50 {
                        pool.for_each(64, |_| {
                            total.fetch_add(1, Relaxed);
                        });
                    }
                });
            }
        });
        assert_eq!(total.load(Relaxed), 4 * 50 * 64);
    }

    /// A thread that is not the pool's joins a job in progress and runs
    /// indices of it; every index still runs once, and with no job posted
    /// it joins nothing.
    #[test]
    fn a_guest_joins_the_job_in_progress() {
        let pool = Pool::new_each(|k| format!("fork guest {k}"), 2, |_| {}).unwrap();
        let mut seen = u64::MAX;
        assert!(!pool.help(&mut seen), "no job posted");
        let stop = AtomicBool::new(false);
        // Ends the guest when this test ends, however it does.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Release);
            }
        }
        let (by_guest, joined) = (AtomicU64::new(0), AtomicU64::new(0));
        thread_local! {
            static GUEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        std::thread::scope(|scope| {
            scope.spawn(|| {
                GUEST.with(|g| g.set(true));
                let mut seen = u64::MAX;
                while !stop.load(Acquire) {
                    if pool.help(&mut seen) {
                        joined.fetch_add(1, Relaxed);
                    } else {
                        std::hint::spin_loop();
                    }
                }
            });
            let _stop = Stop(&stop);
            for round in 0..300 {
                let n = 1 + round % 61;
                // Once on each thread that joins, this one among them.
                let (threads, here) = (AtomicU64::new(0), AtomicU64::new(0));
                let me = std::thread::current().id();
                pool.each_thread(|| {
                    threads.fetch_add(1, Relaxed);
                    if std::thread::current().id() == me {
                        here.fetch_add(1, Relaxed);
                    }
                });
                assert_eq!(here.load(Relaxed), 1, "round {round}");
                assert!((1..=4).contains(&threads.load(Relaxed)), "round {round}");
                let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
                pool.for_each(n, |i| {
                    hits[i].fetch_add(1, Relaxed);
                    if GUEST.with(std::cell::Cell::get) {
                        by_guest.fetch_add(1, Relaxed);
                    }
                    // Long enough for the guest to see the job.
                    for _ in 0..2_000 {
                        std::hint::spin_loop();
                    }
                });
                assert!(hits.iter().all(|h| h.load(Relaxed) == 1), "round {round}");
            }
        });
        // A job is joined at most once, and what the guest ran it ran in one.
        assert!(joined.load(Relaxed) <= 600);
        assert!(by_guest.load(Relaxed) == 0 || joined.load(Relaxed) > 0);
    }

    /// A panic in a pool thread's index reaches the caller once the job is
    /// done, and the pool runs the next job.
    #[test]
    fn a_panic_reaches_the_caller() {
        let pool = Pool::new("fork panic", 2, || {}).unwrap();
        let ran = AtomicU64::new(0);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.for_each(64, |i| {
                ran.fetch_add(1, Relaxed);
                if i == 40 {
                    panic!("index 40");
                }
            });
        }));
        assert!(caught.is_err());
        let after = AtomicU64::new(0);
        pool.for_each(10, |_| {
            after.fetch_add(1, Relaxed);
        });
        assert_eq!(after.load(Relaxed), 10);
    }
}
