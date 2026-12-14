//! Refresh split (`TARPON_REFRESH_SPLIT=1`, off by default; counting only).
//!
//! Before a submission runs, the host copies of title memory it reads are
//! refreshed: the pages the title wrote since are copied into the copy, and
//! guarded again. This module counts, per frame:
//! - the refresh batches (`Host::flush_work_now`), their wall time, and the
//!   copies' own times summed (larger than the wall when copies run in
//!   parallel);
//! - the parts summed over all threads: waiting for a copy's source lock,
//!   taking pages retaken, waiting for the process's guard lock, waiting for
//!   the protection-syscall lock, the `VirtualProtect` calls themselves, the
//!   rest of the split, copying the bytes, the snapshot sync, untracked whole
//!   copies;
//! - copies, ranges and runs, bytes, protect calls and pages;
//! - in each batch, ranges that start within a page of where the one before
//!   (by address, any copy) ended, and ranges on the same page as it: what
//!   joined runs or one guard call for neighbours could save;
//! - its own cost: the clock pairs it took, times one empty pair's time.
//!
//! A second line splits the guard pass inside `take_split` /
//! `take_split_many` (the "split in all" part) further: collecting the
//! changed pages, the partition under the guard lock, the runtime-page
//! filter (`GetWriteWatch`, `VirtualQuery`), the protect loop (the
//! `VirtualProtect` calls inside it), retaking the guard lock, the
//! reconcile, the commit callbacks, reopening pages a fault cancelled,
//! releasing the guard lock and splitting the runs; what is left of the
//! split is printed as not itemized. It also counts pages found guarded
//! already and guarded anew, single-range splits, and of the neighbouring
//! ranges in a batch those that belong to another copy.

#![cfg_attr(not(windows), allow(dead_code))]
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Whether refreshes are split (`TARPON_REFRESH_SPLIT=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_REFRESH_SPLIT");
        if on {
            tracing::info!(
                "splitting the refreshes of host copies by part (TARPON_REFRESH_SPLIT=1)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

thread_local! {
    /// This thread is inside a copy's refresh ([`refreshing`]).
    static IN_REFRESH: Cell<bool> = const { Cell::new(false) };
}

/// A part of the refreshes ([`time`]).
#[derive(Clone, Copy)]
pub(crate) enum Part {
    /// Waiting for a copy's source lock (`widened_source`).
    SourceLock = 0,
    /// `Tracked::take_retaken` and forgetting their sums.
    Retaken = 1,
    /// Waiting for the process's guard lock in `take_split_many`.
    GuardWait = 2,
    /// Waiting for the protection-syscall lock.
    ProtectLock = 3,
    /// `VirtualProtect` calls.
    Protect = 4,
    /// The whole of `take_split_many` (the three above, and the guard
    /// pass's parts from [`Part::Pages`] on, are inside it).
    Split = 5,
    /// Copying the title's bytes into the copy (`Shadow::copy`).
    Copy = 6,
    /// Putting refreshed bytes into a writing submission's snapshot.
    Snapshot = 7,
    /// Collecting a split's changed pages and its whole pages.
    Pages = 8,
    /// `protect_with_aliases`' partition under the guard lock.
    Partition = 9,
    /// The runtime-page filter (`GetWriteWatch`, `VirtualQuery`).
    Filter = 10,
    /// The protect loop over runs (the `VirtualProtect` calls are inside).
    ProtectLoop = 11,
    /// Retaking the guard lock after the unlocked part.
    Relock = 12,
    /// Reconciling under the guard lock.
    Reconcile = 13,
    /// The commit callbacks (the copy's changed pages).
    Commit = 14,
    /// Reopening pages a concurrent fault cancelled.
    Reopen = 15,
    /// Releasing the guard lock.
    Unlock = 16,
    /// Splitting the ranges into runs to copy.
    Runs = 17,
}

const PARTS: usize = 18;
const PART_NAMES: [&str; PARTS] = [
    "source lock",
    "pages retaken",
    "guard lock wait",
    "protect-syscall lock wait",
    "VirtualProtect",
    "split in all",
    "copying",
    "snapshot sync",
    "pages",
    "guard partition",
    "runtime-page filter",
    "protect loop",
    "guard lock retaken",
    "reconcile",
    "commit callbacks",
    "reopening",
    "guard lock released",
    "runs",
];
/// The parts the second line prints, in its order.
const INSIDE: [Part; 10] = [
    Part::Pages,
    Part::Partition,
    Part::Filter,
    Part::ProtectLoop,
    Part::Relock,
    Part::Reconcile,
    Part::Commit,
    Part::Reopen,
    Part::Unlock,
    Part::Runs,
];

/// What the refreshes count ([`count`]).
#[derive(Clone, Copy)]
pub(crate) enum Count {
    /// Refresh batches.
    Batches = 0,
    /// Batches run in parallel.
    Parallel = 1,
    /// Batch wall time, ns.
    BatchNs = 2,
    /// Copies refreshed (one `update_ranges` each).
    Copies = 3,
    /// Of them, clean (nothing to do).
    Clean = 4,
    /// Ranges asked.
    Ranges = 5,
    /// Runs copied.
    Runs = 6,
    /// Bytes copied.
    Bytes = 7,
    /// `VirtualProtect` calls.
    ProtectCalls = 8,
    /// Pages they guarded.
    ProtectPages = 9,
    /// Ranges starting within a page of the one before in their batch.
    Adjacent = 10,
    /// Of them, on the same page as the one before.
    SamePage = 11,
    /// The copies' own times, summed, ns.
    CopyNs = 12,
    /// Of the neighbouring ranges, those of another copy than the one before.
    AdjacentOther = 13,
    /// Of the same-page ones, those of another copy.
    SamePageOther = 14,
    /// Pages a split found guarded already.
    AlreadyGuarded = 15,
    /// Pages it guarded anew (candidates, aliases included).
    Candidates = 16,
    /// Pages reopened because a fault cancelled their guarding.
    Reopened = 17,
    /// Splits of a single range (`Tracked::take_split`).
    Single = 18,
}

const COUNTS: usize = 19;

static NS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static PAIRS: AtomicU64 = AtomicU64::new(0);

/// Times `part` until dropped (nothing when off). The flags: counted in this
/// module's parts (inside a copy's refresh), and in
/// `crate::refresh_cost`'s (inside a texture's refresh,
/// `TARPON_REFRESH_COST`).
pub(crate) struct Timed(Option<(Instant, Part)>, bool, bool);

impl Drop for Timed {
    fn drop(&mut self) {
        if let Some((at, part)) = self.0 {
            let ns = at.elapsed().as_nanos() as u64;
            if self.1 {
                NS[part as usize].fetch_add(ns, Ordering::Relaxed);
                PAIRS.fetch_add(1, Ordering::Relaxed);
            }
            if self.2 {
                crate::refresh_cost::add_split(part as usize, ns);
            }
        }
    }
}

/// Times `part` only inside a refresh (for code other paths share): of a
/// host copy (`TARPON_REFRESH_SPLIT`) or of a texture
/// (`TARPON_REFRESH_COST`).
pub(crate) fn time_in_refresh(part: Part) -> Timed {
    let copy = on() && IN_REFRESH.with(Cell::get);
    let texture = crate::refresh_cost::active();
    Timed(
        (copy || texture).then(|| (Instant::now(), part)),
        copy,
        texture,
    )
}

/// The parts' names, by `Part as usize`.
pub(crate) fn part_names() -> &'static [&'static str] {
    &PART_NAMES
}

/// Adds `n` to `what`.
pub(crate) fn count(what: Count, n: u64) {
    if on() {
        COUNT[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// Adds `n` to `what` only inside a refresh.
pub(crate) fn count_in_refresh(what: Count, n: u64) {
    if on() && IN_REFRESH.with(Cell::get) {
        COUNT[what as usize].fetch_add(n, Ordering::Relaxed);
    }
    if crate::refresh_cost::active() {
        crate::refresh_cost::add_split_count(what as usize, n);
    }
}

/// Marks this thread as inside a copy's refresh until dropped; times it.
pub(crate) struct Refreshing(Option<(Instant, bool)>);

impl Drop for Refreshing {
    fn drop(&mut self) {
        if let Some((at, was)) = self.0 {
            IN_REFRESH.with(|r| r.set(was));
            COUNT[Count::CopyNs as usize]
                .fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
            PAIRS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// One copy's refresh starts.
pub(crate) fn refreshing(ranges: usize) -> Refreshing {
    if !on() {
        return Refreshing(None);
    }
    COUNT[Count::Copies as usize].fetch_add(1, Ordering::Relaxed);
    COUNT[Count::Ranges as usize].fetch_add(ranges as u64, Ordering::Relaxed);
    let was = IN_REFRESH.with(|r| r.replace(true));
    Refreshing(Some((Instant::now(), was)))
}

/// A refresh batch: its ranges (title addresses, all copies) with the
/// index of the copy each belongs to, for the adjacency counts; returns its
/// wall timer.
pub(crate) fn batch(
    ranges: impl Iterator<Item = (usize, (usize, usize))>,
    parallel: bool,
) -> Batch {
    if !on() {
        return Batch(None);
    }
    const PAGE: usize = 4096;
    let mut all: Vec<((usize, usize), usize)> = ranges
        .filter(|(_, (a, b))| a < b)
        .map(|(copy, r)| (r, copy))
        .collect();
    all.sort_unstable();
    let (mut adjacent, mut same, mut adjacent_other, mut same_other) = (0, 0, 0, 0);
    for w in all.windows(2) {
        let (((_, end), copy), ((next, _), next_copy)) = (w[0], w[1]);
        if next <= end + PAGE {
            let other = u64::from(copy != next_copy);
            adjacent += 1;
            adjacent_other += other;
            if next / PAGE <= end.saturating_sub(1) / PAGE {
                same += 1;
                same_other += other;
            }
        }
    }
    COUNT[Count::AdjacentOther as usize].fetch_add(adjacent_other, Ordering::Relaxed);
    COUNT[Count::SamePageOther as usize].fetch_add(same_other, Ordering::Relaxed);
    COUNT[Count::Batches as usize].fetch_add(1, Ordering::Relaxed);
    COUNT[Count::Parallel as usize].fetch_add(u64::from(parallel), Ordering::Relaxed);
    COUNT[Count::Adjacent as usize].fetch_add(adjacent, Ordering::Relaxed);
    COUNT[Count::SamePage as usize].fetch_add(same, Ordering::Relaxed);
    Batch(Some(Instant::now()))
}

/// A batch's wall timer ([`batch`]).
pub(crate) struct Batch(Option<Instant>);

impl Drop for Batch {
    fn drop(&mut self) {
        if let Some(at) = self.0 {
            COUNT[Count::BatchNs as usize]
                .fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
            PAIRS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The time one empty clock pair takes, ns (the fastest of 8 x 4096).
fn pair_ns() -> f64 {
    static NS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *NS.get_or_init(|| {
        (0..8)
            .map(|_| {
                let at = Instant::now();
                for _ in 0..4096 {
                    std::hint::black_box(Instant::now().elapsed());
                }
                at.elapsed().as_nanos() as f64 / 4096.0
            })
            .fold(f64::MAX, f64::min)
    })
}

/// The frame report's line over `frames` frames.
pub(crate) fn log(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let ns: [f64; PARTS] =
        std::array::from_fn(|i| NS[i].swap(0, Ordering::Relaxed) as f64 / frames / 1e6);
    let c: [f64; COUNTS] =
        std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let own = PAIRS.swap(0, Ordering::Relaxed) as f64 * pair_ns() / frames / 1e6;
    let copies = c[Count::Copies as usize];
    // The first line keeps its eight parts; the guard pass's go on the second.
    let parts: Vec<String> = PART_NAMES
        .iter()
        .zip(ns)
        .take(8)
        .map(|(n, v)| format!("{n} {v:.1}"))
        .collect();
    tracing::info!(
        "refreshes per frame: {:.1} batches ({:.1} in parallel) taking {:.1} ms wall, the copies' own times summed {:.1} ms; \
         {:.0} copies ({:.0} clean), {:.0} ranges, {:.1} MB; {:.1} µs a copy (own times); parts summed over threads, ms: {}; \
         VirtualProtect {:.0} calls, {:.0} pages; ranges within a page of the one before in their batch {:.0} \
         ({:.0} on the same page); own cost {:.2} ms (TARPON_REFRESH_SPLIT=1)",
        c[Count::Batches as usize],
        c[Count::Parallel as usize],
        c[Count::BatchNs as usize] / 1e6,
        c[Count::CopyNs as usize] / 1e6,
        copies,
        c[Count::Clean as usize],
        c[Count::Ranges as usize],
        c[Count::Bytes as usize] / 1e6,
        if copies > 0.0 {
            c[Count::CopyNs as usize] / 1e3 / copies
        } else {
            0.0
        },
        parts.join(", "),
        c[Count::ProtectCalls as usize],
        c[Count::ProtectPages as usize],
        c[Count::Adjacent as usize],
        c[Count::SamePage as usize],
        own,
    );
    let inside: f64 = INSIDE.iter().map(|&p| ns[p as usize]).sum::<f64>()
        + ns[Part::GuardWait as usize]
        + ns[Part::ProtectLock as usize];
    let split = ns[Part::Split as usize];
    tracing::info!(
        "refresh guard pass per frame, ms summed over threads: {}; guard lock wait {:.1}, protect-syscall lock wait {:.1}; \
         not itemized {:.1} of split in all {:.1} (VirtualProtect {:.1} is inside the protect loop); pages found guarded \
         {:.0}, guarded anew {:.0}, reopened {:.0}; single-range splits {:.0} of {:.0} copies; neighbouring ranges of \
         another copy {:.0} of {:.0} ({:.0} of the {:.0} on the same page) (TARPON_REFRESH_SPLIT=1)",
        INSIDE
            .iter()
            .map(|&p| format!("{} {:.1}", PART_NAMES[p as usize], ns[p as usize]))
            .collect::<Vec<_>>()
            .join(", "),
        ns[Part::GuardWait as usize],
        ns[Part::ProtectLock as usize],
        (split - inside).max(0.0),
        split,
        ns[Part::Protect as usize],
        c[Count::AlreadyGuarded as usize],
        c[Count::Candidates as usize],
        c[Count::Reopened as usize],
        c[Count::Single as usize],
        copies,
        c[Count::AdjacentOther as usize],
        c[Count::Adjacent as usize],
        c[Count::SamePageOther as usize],
        c[Count::SamePage as usize],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_on<T>(f: impl FnOnce() -> T) -> T {
        TEST_ON.with(|o| o.set(Some(true)));
        let out = f();
        TEST_ON.with(|o| o.set(None));
        out
    }

    #[test]
    fn neighbours_in_a_batch_are_counted() {
        with_on(|| {
            let load = |c: Count| COUNT[c as usize].load(Ordering::Relaxed);
            let counts = || {
                [
                    Count::Adjacent,
                    Count::SamePage,
                    Count::AdjacentOther,
                    Count::SamePageOther,
                ]
                .map(load)
            };
            let before = counts();
            // Two on one page (copies 0 and 1), one a page later (copy 1),
            // one far away.
            drop(batch(
                [
                    (0, (0x1000, 0x1100)),
                    (1, (0x1200, 0x1300)),
                    (1, (0x2300, 0x2400)),
                    (0, (0x9000, 0x9100)),
                ]
                .into_iter(),
                false,
            ));
            let after = counts();
            let d: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
            assert_eq!(
                d,
                [2, 1, 1, 1],
                "neighbours, same page, of another copy, same page of another copy"
            );
        });
    }

    #[test]
    fn parts_inside_a_refresh_only() {
        with_on(|| {
            let before = NS[Part::Protect as usize].load(Ordering::Relaxed);
            drop(time_in_refresh(Part::Protect));
            assert_eq!(
                NS[Part::Protect as usize].load(Ordering::Relaxed),
                before,
                "outside a refresh"
            );
            let r = refreshing(1);
            {
                let _t = time_in_refresh(Part::Protect);
                std::hint::black_box(0);
            }
            drop(r);
            assert!(!IN_REFRESH.with(Cell::get), "the flag is restored");
        });
    }
}
