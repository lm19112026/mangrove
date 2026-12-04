//! `MANGROVE_DSTORAGE_WAITS=1` (off unless asked, in every build): how long
//! the title waits on each status entry it polls while pending, what stood
//! in front of it, and what the workers did meanwhile. Grand Theft Auto VI
//! polls a status entry in a `Sleep(1)` loop while a load waits for its
//! reads; when that wait outlasts about 30 s its own hang watchdog ends the
//! game. The counts say whether running the reads of the polled queue first
//! could shorten such a wait (the reads of other queues the workers started
//! meanwhile are its ceiling), and the time split says where a busy worker's
//! time goes: reading, zlib, BCPack, writing into physical pages, or waiting
//! for the scheduler's lock.
//!
//! - One line per wait of 0.5 s or more, when the title first sees the entry
//!   done.
//! - Every 30 s, a summary of the waits.
//! - The scheduler's 5 s summary at info level instead of debug.
//!
//! Unset, each hook costs one `OnceLock` read.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Whether waits are counted (`MANGROVE_DSTORAGE_WAITS=1`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on =
            std::env::var_os("MANGROVE_DSTORAGE_WAITS").is_some_and(|v| !v.is_empty() && v != "0");
        if on {
            tracing::info!(
                "dstorage: waits on polled status entries are counted (MANGROVE_DSTORAGE_WAITS)"
            );
        }
        on
    })
}

/// A wait is being followed: a done poll then takes the lock to end it.
pub(super) static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Nanoseconds since start, never reset (the 5 s summary resets its own).
pub(super) static READ_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static INFLATE_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static BCPACK_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static PAGE_WRITE_NS: AtomicU64 = AtomicU64::new(0);
/// Waiting to take the scheduler's lock: workers after a read, and the
/// title's polls.
pub(super) static WORKER_LOCK_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static POLL_LOCK_NS: AtomicU64 = AtomicU64::new(0);

/// Adds the time since `started` to `total` (the caller checks [`on`]).
pub(super) fn add(total: &AtomicU64, started: Instant) {
    total.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Split {
    read: u64,
    inflate: u64,
    bcpack: u64,
    page_write: u64,
    worker_lock: u64,
    poll_lock: u64,
}

impl Split {
    fn now() -> Split {
        let load = |a: &AtomicU64| a.load(Ordering::Relaxed);
        Split {
            read: load(&READ_NS),
            inflate: load(&INFLATE_NS),
            bcpack: load(&BCPACK_NS),
            page_write: load(&PAGE_WRITE_NS),
            worker_lock: load(&WORKER_LOCK_NS),
            poll_lock: load(&POLL_LOCK_NS),
        }
    }

    fn since(self, then: Split) -> Split {
        Split {
            read: self.read.saturating_sub(then.read),
            inflate: self.inflate.saturating_sub(then.inflate),
            bcpack: self.bcpack.saturating_sub(then.bcpack),
            page_write: self.page_write.saturating_sub(then.page_write),
            worker_lock: self.worker_lock.saturating_sub(then.worker_lock),
            poll_lock: self.poll_lock.saturating_sub(then.poll_lock),
        }
    }
}

/// Where the polled status stands, when the title first polls it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Place {
    pub(super) lane: u64,
    pub(super) seq: u64,
    pub(super) class: usize,
    /// Its own queue's reads in front of it, not started, and their bytes.
    pub(super) ahead: u64,
    pub(super) ahead_bytes: u64,
    /// Its own queue's reads in front of it, running.
    pub(super) running: u64,
    /// Other queues' reads waiting, and their bytes.
    pub(super) others: u64,
    pub(super) others_bytes: u64,
}

/// One wait the title is polling.
#[derive(Debug)]
pub(super) struct Wait {
    array: usize,
    index: u32,
    since: Instant,
    polls: u64,
    /// `None`: the entry is in no submitted queue (held or not submitted).
    place: Option<Place>,
    staged: u64,
    refused_at: u64,
    split_at: Split,
    /// Reads started during the wait: its own queue's in front of it, and
    /// any other.
    own: (u64, u64),
    other: (u64, u64),
}

impl Wait {
    pub(super) fn new(
        array: usize,
        index: u32,
        place: Option<Place>,
        staged: u64,
        refused: u64,
    ) -> Wait {
        Wait {
            array,
            index,
            since: Instant::now(),
            polls: 1,
            place,
            staged,
            refused_at: refused,
            split_at: Split::now(),
            own: (0, 0),
            other: (0, 0),
        }
    }

    pub(super) fn is(&self, array: usize, index: u32) -> bool {
        self.array == array && self.index == index
    }

    pub(super) fn polled(&mut self) {
        self.polls += 1;
    }

    /// Where the status stood, and the reads started since: (own, other),
    /// each (reads, bytes).
    #[cfg(test)]
    pub(super) fn seen(&self) -> (Option<Place>, (u64, u64), (u64, u64)) {
        (self.place, self.own, self.other)
    }

    /// A worker started read `seq` of queue `lane`, of `bytes`.
    pub(super) fn started(&mut self, lane: u64, seq: u64, bytes: u64) {
        let ours = self.place.is_some_and(|p| p.lane == lane && seq < p.seq);
        let count = if ours { &mut self.own } else { &mut self.other };
        count.0 += 1;
        count.1 += bytes;
    }
}

/// The wait followed now, and the waits finished since the last summary.
#[derive(Debug, Default)]
pub(super) struct Book {
    pub(super) wait: Option<Wait>,
    /// Starts refused for want of staging space, never reset.
    pub(super) refused: u64,
    count: u64,
    total: Duration,
    longest: Duration,
    own_bytes: u64,
    other_bytes: u64,
    summary_at: Option<Instant>,
}

/// Waits shorter than this are counted but not logged one by one.
const LINE: Duration = Duration::from_millis(500);
const SUMMARY: Duration = Duration::from_secs(30);

fn mb(bytes: u64) -> f64 {
    bytes as f64 / 1e6
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

impl Book {
    /// Ends the wait followed: the title saw its entry done (`done`), or
    /// went on to poll another (`!done`).
    pub(super) fn end(&mut self, done: bool) {
        let Some(w) = self.wait.take() else {
            return;
        };
        ACTIVE.store(false, Ordering::Relaxed);
        let waited = w.since.elapsed();
        self.count += 1;
        self.total += waited;
        self.longest = self.longest.max(waited);
        self.own_bytes += w.own.1;
        self.other_bytes += w.other.1;
        if waited < LINE {
            return;
        }
        let split = Split::now().since(w.split_at);
        let place = w.place.map_or("in no submitted queue".to_owned(), |p| {
            format!(
                "queue {} class {}: {} reads in front ({:.1} MB), {} of them running; \
                 other queues {} reads waiting ({:.1} MB)",
                p.lane,
                p.class,
                p.ahead,
                mb(p.ahead_bytes),
                p.running,
                p.others,
                mb(p.others_bytes)
            )
        });
        tracing::info!(
            "dstorage: a polled status waited {:.2} s ({}, {} polls) (MANGROVE_DSTORAGE_WAITS): \
             when first polled {place}, staged {:.1} MB; during the wait: own reads started {} \
             ({:.1} MB), other queues' {} ({:.1} MB), staging refusals {}; workers' ms: reading \
             {:.0}, zlib {:.0}, BCPack {:.0}, page writes {:.0}, waiting for the lock {:.0}; the \
             title's polls waited for the lock {:.0} ms",
            waited.as_secs_f64(),
            if done { "done" } else { "left for another" },
            w.polls,
            mb(w.staged),
            w.own.0,
            mb(w.own.1),
            w.other.0,
            mb(w.other.1),
            self.refused.saturating_sub(w.refused_at),
            ms(split.read),
            ms(split.inflate),
            ms(split.bcpack),
            ms(split.page_write),
            ms(split.worker_lock),
            ms(split.poll_lock),
        );
    }

    /// The 30 s summary (from the scheduler's watch thread).
    pub(super) fn report(&mut self) {
        let now = Instant::now();
        let at = *self.summary_at.get_or_insert(now);
        if now.duration_since(at) < SUMMARY {
            return;
        }
        self.summary_at = Some(now);
        if self.count == 0 {
            return;
        }
        let both = (self.own_bytes + self.other_bytes).max(1);
        tracing::info!(
            "dstorage: polled status waits in the last {:.0} s (MANGROVE_DSTORAGE_WAITS): {} waits, \
             {:.1} s in all, longest {:.2} s; reads started during them {:.1} MB for the polled \
             queues and {:.1} MB for others ({:.0} % others)",
            now.duration_since(at).as_secs_f64(),
            self.count,
            self.total.as_secs_f64(),
            self.longest.as_secs_f64(),
            mb(self.own_bytes),
            mb(self.other_bytes),
            self.other_bytes as f64 * 100.0 / both as f64,
        );
        self.count = 0;
        self.total = Duration::ZERO;
        self.longest = Duration::ZERO;
        self.own_bytes = 0;
        self.other_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place() -> Place {
        Place {
            lane: 3,
            seq: 100,
            class: 2,
            ahead: 4,
            ahead_bytes: 4 << 20,
            running: 1,
            others: 10,
            others_bytes: 10 << 20,
        }
    }

    #[test]
    fn reads_count_as_the_polled_queue_s_only_in_front_of_its_status() {
        let mut w = Wait::new(0x1000, 0, Some(place()), 0, 0);
        w.started(3, 99, 1000); // in front, same queue
        w.started(3, 101, 1000); // behind it: not what it waits on
        w.started(4, 50, 2000); // another queue
        assert_eq!(w.own, (1, 1000));
        assert_eq!(w.other, (2, 3000));
        // A status in no submitted queue counts every start as another's.
        let mut lost = Wait::new(0x1000, 0, None, 0, 0);
        lost.started(3, 99, 1000);
        assert_eq!((lost.own, lost.other), ((0, 0), (1, 1000)));
    }

    #[test]
    fn a_wait_is_one_array_entry_and_ends_once() {
        let mut book = Book {
            wait: Some(Wait::new(0x1000, 2, Some(place()), 0, 0)),
            ..Book::default()
        };
        let w = book.wait.as_mut().unwrap();
        assert!(w.is(0x1000, 2) && !w.is(0x1000, 0) && !w.is(0x2000, 2));
        w.polled();
        w.started(3, 1, 500);
        book.end(true);
        assert!(book.wait.is_none());
        assert_eq!((book.count, book.own_bytes, book.other_bytes), (1, 500, 0));
        // Ending again with nothing followed changes nothing.
        book.end(true);
        assert_eq!(book.count, 1);
    }

    #[test]
    fn the_time_split_is_taken_as_a_difference() {
        let then = Split::now();
        READ_NS.fetch_add(5, Ordering::Relaxed);
        assert!(Split::now().since(then).read >= 5);
    }
}
