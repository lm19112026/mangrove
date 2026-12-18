//! `TARPON_RT_TOP_SPLIT=1` (or `TARPON_RT_STAGE_TIMES=1`; diagnostics, off by default): where the CPU time of a
//! top-level request (`ENCODE_TOP`) goes inside the unix call, by piece. `TARPON_RT_STAGE_TIMES` is GPU time only;
//! this is the CPU side the pre-encode pool pays per top level.
//!
//! Pieces (they do not nest, except `exact` which holds `poll`, `segments` and `encode`):
//! - `sweep`: the call's sweep of finished work, before anything is encoded;
//! - `prep`: the arguments turned into vectors (segments, arena, the kept-structure map and residency list);
//! - `gather`: `rt_gather::encode_top` (the Metal top-level path), with its `Segments::new`;
//! - `exact`: `exact_top` as a whole; inside it `poll` (the read-mark poll), `segments` (the segment index and the
//!   scratch it makes) and `encode` (`Exact::encode_top`);
//! - `tail`: the bookkeeping after the encodes (ledger inserts, the flying entry, counters).
//!
//! Off, each guard costs one `OnceLock` read.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[derive(Clone, Copy)]
pub enum Part {
    Sweep,
    Prep,
    Gather,
    Exact,
    Poll,
    Segments,
    Encode,
    Tail,
    Total,
}

const PARTS: usize = 9;
const NAMES: [&str; PARTS] = ["sweep", "prep", "gather", "exact", "exact poll", "exact segments", "exact encode", "tail", "total"];
static US: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static CALLS: AtomicU64 = AtomicU64::new(0);
static SAID: AtomicU64 = AtomicU64::new(0);
static START: OnceLock<Instant> = OnceLock::new();

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let set = |k: &str| std::env::var(k).is_ok_and(|v| v.trim() == "1");
        set("TARPON_RT_TOP_SPLIT") || set("TARPON_RT_STAGE_TIMES")
    })
}

/// Adds the time from its creation to its drop to `part`.
pub struct Guard(Option<(Part, Instant)>);

pub fn time(part: Part) -> Guard {
    if on() { Guard(Some((part, Instant::now()))) } else { Guard(None) }
}

/// A top-level request began (counted once per call).
pub fn call() {
    if on() {
        CALLS.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some((part, at)) = self.0.take() {
            US[part as usize].fetch_add(at.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
}

/// The split since the last line (at most every 5 s), or none.
pub fn line() -> Option<String> {
    if !on() {
        return None;
    }
    let now = START.get_or_init(Instant::now).elapsed().as_secs();
    let last = SAID.load(Ordering::Relaxed);
    if now < last + 5 {
        return None;
    }
    SAID.store(now, Ordering::Relaxed);
    let calls = CALLS.swap(0, Ordering::Relaxed);
    let v: Vec<u64> = US.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    if calls == 0 {
        return None;
    }
    let parts: Vec<String> = NAMES
        .iter()
        .zip(&v)
        .map(|(n, us)| format!("{n} {:.0} us", *us as f64 / calls as f64))
        .collect();
    Some(format!("tarponmsc rt: TARPON_RT_TOP_SPLIT call-level split per top-level call ({calls} calls, CPU): {}", parts.join(", ")))
}
