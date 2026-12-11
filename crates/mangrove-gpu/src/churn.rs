//! Per-landing page-mapping churn (`MANGROVE_MAP_POOL`).
//!
//! The title's GPU page-mapping copies (`CopyPageMappingsBatchX` into its
//! tiled heap; `mangrove-hle`'s xmem `map_alias`) map and unmap Wine views
//! per landing: every changed 64 KiB slot is an `UnmapViewOfFile2` and a
//! `MapViewOfFile3`, each a wineserver round trip holding the process's one
//! address-space lock (~45 % of the landing in the traces). With the switch
//! `MANGROVE_MAP_POOL=1` the xmem keeps the views a landing unmapped in a
//! pool and re-uses them when the same physical pages come back to the same
//! address, instead of mapping and unmapping per landing; `=check` records
//! what the pool would keep and runs every view operation as before, so the
//! counters say what the pool would save before it is on.
//!
//! xmem pushes the copies' events (inside its page-mapping copies only, and
//! only with the switch set); one `CopyPageMappingsBatchX` run is one
//! landing ([`note_landing`]); the frame report reads the landed totals
//! ([`log`]).

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// What the counters pair up, `[calls, pages]` each: view maps, view
/// unmaps, pages a copy's destination already showed, pool hits, pool
/// misses and pool evictions.
pub const MAPS: usize = 0;
pub const UNMAPS: usize = 2;
pub const NOOPS: usize = 4;
pub const HITS: usize = 6;
pub const MISSES: usize = 8;
pub const EVICTS: usize = 10;
/// The counters' size: `(calls, pages)` per kind above.
pub const KINDS: usize = 12;

/// `MANGROVE_MAP_POOL`: off (unset or `0`), `check`, or on (`1`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Off by default: no pool, no counters.
    Off,
    /// `check`: the pool records what it would keep; every view operation
    /// runs as without it.
    Check,
    /// `1`: the pool keeps the views and re-uses them.
    On,
}

static MODE: OnceLock<Mode> = OnceLock::new();

thread_local! {
    /// Tests put a mode here (the environment's is read once).
    static TEST_MODE: Cell<Option<Mode>> = const { Cell::new(None) };
    /// This thread's churn events since it last read them ([`churn_counts`]):
    /// the copies run on one thread at a time, so the per-landing deltas
    /// read these.
    static N: [Cell<u64>; KINDS] = const { [const { Cell::new(0) }; KINDS] };
}

/// The mode of this run (`MANGROVE_MAP_POOL=1|check`, off by default).
pub fn mode() -> Mode {
    if let Some(m) = TEST_MODE.try_with(|t| t.get()).ok().flatten() {
        return m;
    }
    *MODE.get_or_init(|| match std::env::var("MANGROVE_MAP_POOL").as_deref() {
        Err(_) | Ok("") | Ok("0") => Mode::Off,
        Ok("check") => Mode::Check,
        Ok(_) => Mode::On,
    })
}

/// Whether xmem's page-mapping copies note their churn (the switch set).
pub fn churn_noting() -> bool {
    mode() != Mode::Off
}

/// Tests: the calling thread's mode override.
pub fn set_test_mode(mode: Option<Mode>) {
    TEST_MODE.with(|t| t.set(mode));
}

/// One churn event of the copies: `calls` calls of kind `which`, over
/// `pages` pages (xmem pushes inside its page-mapping copies).
pub fn push(which: usize, calls: u64, pages: u64) {
    N.with(|n| {
        n[which].set(n[which].get() + calls);
        n[which + 1].set(n[which + 1].get() + pages);
    });
}

/// This thread's churn events so far (`[calls, pages]` per kind).
pub fn churn_counts() -> [u64; KINDS] {
    N.with(|n| n.each_ref().map(|c| c.get()))
}

/// The landing totals for the frame report: landings and their churn.
static LANDINGS: AtomicU64 = AtomicU64::new(0);
static PER_FRAME: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

/// Notes one landing's churn (the deltas of [`churn_counts`] over one
/// `CopyPageMappingsBatchX` run) and, with the switch set, logs what the
/// copies did and what the pool saved (or, with `check`, would save).
pub(crate) fn note_landing(delta: [u64; KINDS]) {
    LANDINGS.fetch_add(1, Ordering::Relaxed);
    for (k, v) in delta.iter().enumerate() {
        PER_FRAME[k].fetch_add(*v, Ordering::Relaxed);
    }
    let [
        maps,
        map_pages,
        unmaps,
        unmap_pages,
        noops,
        _,
        hits,
        hit_pages,
        misses,
        miss_pages,
        evicts,
        _,
    ] = delta;
    let what = match mode() {
        Mode::Check => "the pool would re-map",
        Mode::On => "the pool re-mapped",
        Mode::Off => return,
    };
    tracing::info!(
        "page-mapping landing: maps {maps} ({map_pages} pages), unmaps {unmaps} ({unmap_pages} \
         pages), pages already showing {noops}; {what} {hits} ({hit_pages} pages) without a view \
         operation, misses {misses} ({miss_pages} pages), evictions {evicts}"
    );
}

/// The frame report's line: the copies' churn per landing and per frame.
/// Nothing without the switch.
#[cfg(windows)]
pub(crate) fn log(frames: f64) {
    let landings = LANDINGS.swap(0, Ordering::Relaxed);
    if landings == 0 {
        return;
    }
    let n: [f64; KINDS] = PER_FRAME
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64);
    let per_landing = |k: usize| n[k] / landings as f64;
    let per_frame = |k: usize| n[k] / frames.max(f64::MIN_POSITIVE);
    tracing::info!(
        "page-mapping churn over {landings} landings and {frames:.0} frames: per landing {:.1} \
         maps ({:.1} pages), {:.1} unmaps ({:.1} pages), {:.1} pages already showing, pool {:.1} \
         hits ({:.1} pages), {:.1} misses, {:.1} evictions; per frame {:.1} maps, {:.1} unmaps",
        per_landing(MAPS),
        per_landing(MAPS + 1),
        per_landing(UNMAPS),
        per_landing(UNMAPS + 1),
        per_landing(NOOPS + 1),
        per_landing(HITS),
        per_landing(HITS + 1),
        per_landing(MISSES),
        per_landing(EVICTS),
        per_frame(MAPS),
        per_frame(UNMAPS),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_counters_count_what_the_copies_do() {
        set_test_mode(Some(Mode::On));
        let before = churn_counts();
        push(MAPS, 2, 3);
        push(NOOPS, 0, 4);
        push(HITS, 1, 1);
        let after = churn_counts();
        let d: Vec<u64> = after.iter().zip(&before).map(|(a, b)| a - b).collect();
        assert_eq!(d[MAPS], 2, "map calls");
        assert_eq!(d[MAPS + 1], 3, "mapped pages");
        assert_eq!(d[UNMAPS], 0, "no unmaps");
        assert_eq!(d[NOOPS + 1], 4, "pages already showing");
        assert_eq!(d[HITS], 1, "one pool hit");
        set_test_mode(None);
    }

    #[test]
    fn the_mode_follows_the_switch_values() {
        // The environment's own reading, once; the test override aside.
        set_test_mode(Some(Mode::Check));
        assert_eq!(mode(), Mode::Check);
        assert!(churn_noting());
        set_test_mode(Some(Mode::Off));
        assert!(!churn_noting());
        set_test_mode(None);
        // Whatever the environment says, the default run is a mode.
        let m = mode();
        assert!(m == Mode::Off || m == Mode::Check || m == Mode::On);
    }
}
