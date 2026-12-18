//! A verifier for the refreshes `TARPON_REFRESH_BEHIND=1` defers to a
//! flight's landing (`TARPON_REFRESH_VERIFY=1`, off by default).
//!
//! A preparation behind a flight in the air queues the refresh of a host copy
//! on that flight's ledger and counts the ranges as done; the landing copies
//! them from title memory; the launch of the flight prepared behind waits for
//! that landing on the GPU. Three things can go wrong, and this watches
//! each, with a line (the first [`MOST`]) naming the flight, the copy and
//! the age:
//!
//! - **not covered**: the launch's GPU wait is for a landing older than a
//!   flight it queued a refresh on, and that flight has not landed yet;
//! - **never ran**: a flight landed (the landing signal is at or past its
//!   fence value) and a refresh queued on it was not run by that landing;
//! - **differs**: right after the landing copied a range, the host copy and
//!   title memory differ there (outside the ranges shaders are writing;
//!   title threads writing meanwhile show as a few bytes, a copy that did
//!   not happen as a whole range).
//!
//! The registry is plain `std`, so its decisions are tested everywhere.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Lines told at most.
const MOST: u64 = 40;

static TOLD: AtomicU64 = AtomicU64::new(0);

/// Whether `TARPON_REFRESH_VERIFY=1`.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_REFRESH_VERIFY").is_ok_and(|v| v == "1");
        if on {
            tracing::info!("TARPON_REFRESH_VERIFY=1: deferred refreshes are checked at queue, landing and launch");
            eprintln!("tarpon-gpu: deferred refreshes are checked at queue, landing and launch (TARPON_REFRESH_VERIFY=1)");
        }
        on
    })
}

/// Bytes found different in pages the write tracking says changed since the
/// copy took them (a title thread wrote meanwhile), told with the next line.
static EXPLAINED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_explained(bytes: u64) {
    EXPLAINED.fetch_add(bytes, Ordering::Relaxed);
}

/// Tells `line` (once per [`MOST`]).
pub(crate) fn tell(line: &str) {
    if TOLD.fetch_add(1, Ordering::Relaxed) < MOST {
        tracing::warn!("refresh verify: {line}");
        eprintln!(
            "tarpon-gpu: refresh verify: {line} [explained so far: {} bytes]",
            EXPLAINED.load(Ordering::Relaxed)
        );
    }
}

/// What the registry knows of one queued refresh.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Entry {
    /// The flight (its fence value) whose landing runs it.
    pub(crate) fence: u64,
    pub(crate) queued: Instant,
    pub(crate) ran: bool,
}

#[derive(Default)]
pub(crate) struct Registry {
    pub(crate) entries: HashMap<u64, Entry>,
}

/// A key for a queued refresh: its first copy's address, first range and
/// the number of copies (the same from the queue's clone and the landing's).
pub(crate) fn key_of(first_copy: usize, first_from: usize, copies: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for w in [first_copy as u64, first_from as u64, copies as u64] {
        h ^= w;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl Registry {
    pub(crate) fn queued(&mut self, key: u64, fence: u64) {
        self.entries.insert(
            key,
            Entry {
                fence,
                queued: Instant::now(),
                ran: false,
            },
        );
    }

    /// The landing ran it: whether the registry knew it.
    pub(crate) fn ran(&mut self, key: u64) -> bool {
        match self.entries.get_mut(&key) {
            Some(e) => {
                e.ran = true;
                true
            }
            None => false,
        }
    }

    /// Entries on flights that have landed (`landed` at or past their fence)
    /// whose refresh did not run, taken out; and the ones that ran, dropped.
    pub(crate) fn never_ran(&mut self, landed: u64) -> Vec<(u64, Entry)> {
        let mut bad = Vec::new();
        self.entries.retain(|&k, e| {
            if e.fence > landed {
                return true;
            }
            if !e.ran {
                bad.push((k, *e));
            }
            false
        });
        bad
    }
}

/// The first of `fences` (flights this preparation queued a refresh on) that
/// the launch does not cover: still in the air (past `landed`) and not at or
/// below the launch's GPU wait.
pub(crate) fn uncovered(fences: &[u64], wait: Option<u64>, landed: u64) -> Option<u64> {
    fences
        .iter()
        .copied()
        .filter(|&f| f > landed && wait.is_none_or(|w| w < f))
        .min()
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

thread_local! {
    /// Fences of the flights this thread's preparation queued a refresh on.
    static QUEUED_ON: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn registry<R>(f: impl FnOnce(&mut Registry) -> R) -> R {
    let mut g = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Registry::default))
}

/// A refresh queued on the flight of `fence`.
pub(crate) fn note_queued(key: u64, fence: u64) {
    registry(|r| r.queued(key, fence));
    QUEUED_ON.with(|q| q.borrow_mut().push(fence));
}

/// A landing ran the refresh of `key`.
pub(crate) fn note_ran(key: u64) {
    if !registry(|r| r.ran(key)) {
        tell("a landing ran a refresh the queue never noted");
    }
}

/// At a launch with GPU wait `wait` (`landed`: the landing signal now):
/// checks what this preparation queued, and what landed since.
pub(crate) fn at_launch(wait: Option<u64>, landed: u64) {
    let fences = QUEUED_ON.with(|q| std::mem::take(&mut *q.borrow_mut()));
    if let Some(f) = uncovered(&fences, wait, landed) {
        tell(&format!(
            "NOT COVERED: this launch queued a refresh on flight {f} (not landed: landed {landed}) and waits for {wait:?}"
        ));
    }
    for (key, e) in registry(|r| r.never_ran(landed)) {
        tell(&format!(
            "NEVER RAN: the refresh {key:#x} queued {} ms ago on flight {} (landed {landed}) was not run by its landing",
            e.queued.elapsed().as_millis(),
            e.fence
        ));
    }
}

/// How many bytes of `a` and `b` (equal length) differ, and the first
/// differing offset.
pub(crate) fn differences(a: &[u8], b: &[u8]) -> (usize, Option<usize>) {
    let mut n = 0;
    let mut first = None;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            n += 1;
            first.get_or_insert(i);
        }
    }
    (n, first)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_must_wait_for_a_flight_it_queued_on_that_has_not_landed() {
        // Queued on flights 10 and 12; 10 landed.
        assert_eq!(uncovered(&[10, 12], Some(12), 10), None);
        assert_eq!(uncovered(&[10, 12], Some(11), 10), Some(12));
        assert_eq!(uncovered(&[10, 12], None, 10), Some(12));
        // Everything landed: nothing to wait for.
        assert_eq!(uncovered(&[10, 12], None, 12), None);
        assert_eq!(uncovered(&[], None, 0), None);
        // The oldest uncovered is named.
        assert_eq!(uncovered(&[14, 12], Some(10), 9), Some(12));
    }

    #[test]
    fn a_queued_refresh_that_a_landing_did_not_run_is_found() {
        let mut r = Registry::default();
        let (a, b, c) = (key_of(1, 0x10, 2), key_of(2, 0x20, 1), key_of(3, 0x30, 1));
        r.queued(a, 5);
        r.queued(b, 5);
        r.queued(c, 7);
        assert!(r.ran(a));
        assert!(!r.ran(0xdead));
        // Flight 5 landed: b was never run; a is dropped; c waits.
        let bad = r.never_ran(5);
        assert_eq!(bad.len(), 1);
        assert_eq!(bad[0].0, b);
        assert_eq!(r.entries.len(), 1);
        assert!(r.never_ran(6).is_empty());
        assert_eq!(r.never_ran(7).len(), 1);
    }

    #[test]
    fn keys_tell_copies_and_ranges_apart() {
        assert_ne!(key_of(1, 0, 1), key_of(2, 0, 1));
        assert_ne!(key_of(1, 0, 1), key_of(1, 4, 1));
        assert_ne!(key_of(1, 0, 1), key_of(1, 0, 2));
        assert_eq!(key_of(7, 8, 9), key_of(7, 8, 9));
    }

    #[test]
    fn differences_counts_and_places_them() {
        assert_eq!(differences(&[1, 2, 3, 4], &[1, 2, 3, 4]), (0, None));
        assert_eq!(differences(&[1, 2, 3, 4], &[1, 9, 3, 8]), (2, Some(1)));
    }
}
