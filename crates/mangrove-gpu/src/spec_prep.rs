//! Preparation behind flights whose landing writes title memory at
//! addresses known only then (`MANGROVE_SPEC_PREP=1`, with
//! `MANGROVE_PREP_AHEAD=ranges`): the counters and the frame-report line.
//!
//! `MANGROVE_PREP_AHEAD=ranges` prepares a submission behind the flight in
//! the air when what that flight's landing writes is known before it runs.
//! A flight with work after it (texture read-backs into buffers, the page
//! write-back of title-memory programs), texture read-backs or a
//! bottom-of-pipe write into a host copy lands first. With this switch the
//! preparation goes on behind it: the lists' steps run (asks and the
//! refreshes of copies it does not write), every copy, slot, heap and page
//! table asked is noted, and once the lists' steps are done it lands (the
//! settle). What was asked meanwhile and is not clean now is brought up to
//! date again, as the normal order would have seen it, before the uploads,
//! the preludes and the launch (`host.rs`, `host/flight.rs`).
//!
//! Plain `std`, so its tests run everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};

/// What the frame-report line counts.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Count {
    /// Host submissions whose lists' steps ran behind a flight whose landing
    /// writes title memory at unknown addresses.
    Prepared,
    /// Of them, those behind which the flight landed before the settle (its
    /// GPU work was done, or a step needed it landed).
    LandedAhead,
    /// Flights landed between two lists as soon as the GPU had run them
    /// (behind any flight, for what waits on their fences).
    Polled,
    /// Settles that found a copy asked meanwhile written since.
    Redone,
    /// The copies brought up to date again so.
    ReAsked,
    /// Refreshes of copies with no write tracking left for the settle.
    Deferred,
    /// Heap syncs again at the settle, as the landing made views.
    Resynced,
    /// Microseconds of the lists' steps behind the flight.
    AheadUs,
    /// Microseconds settling, the wait for the landing included.
    SettleUs,
    /// Of them, waiting for the GPU and the landing.
    WaitUs,
    /// Title copies (done on the CPU while preparing) run behind a flight
    /// whose writes are known, as they touch none of them.
    CopiesAhead,
    /// Title copies behind such a flight that landed it first.
    CopiesLanded,
    /// Of them, by the first reason that held: the flight writes at
    /// addresses known only at its landing; the copy reads or writes what
    /// it writes; it writes title memory read in place, which the flight's
    /// shaders may read; it touches memory shown at several addresses.
    CopiesLandedUnknown,
    CopiesLandedWrites,
    CopiesLandedInPlace,
    CopiesLandedShown,
}

/// [`Count`]'s slots.
pub(crate) const COUNTS: usize = Count::CopiesLandedShown as usize + 1;

static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Adds `n` to `what`.
pub(crate) fn add(what: Count, n: u64) {
    COUNTERS[what as usize].fetch_add(n, Ordering::Relaxed);
}

/// The counts since the last call, cleared.
pub(crate) fn take() -> [u64; COUNTS] {
    COUNTERS.each_ref().map(|c| c.swap(0, Ordering::Relaxed))
}

/// The counts so far, left as they are (tests).
#[cfg(test)]
pub(crate) fn peek() -> [u64; COUNTS] {
    COUNTERS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

/// The frame-report line for `counts` over `frames` frames: nothing if no
/// submission was prepared so and no flight landed early.
pub(crate) fn report(counts: &[u64; COUNTS], frames: f64) -> Option<String> {
    let at = |c: Count| counts[c as usize];
    if [
        Count::Prepared,
        Count::Polled,
        Count::CopiesAhead,
        Count::CopiesLanded,
    ]
    .into_iter()
    .all(|c| at(c) == 0)
    {
        return None;
    }
    let frames = frames.max(f64::MIN_POSITIVE);
    let per = |c: Count| at(c) as f64 / frames;
    let ms = |c: Count| at(c) as f64 / 1e3 / frames;
    Some(format!(
        "host submissions prepared behind a flight writing at unknown addresses per frame \
         (MANGROVE_SPEC_PREP=1): {:.1} ({:.1} saw it land before the settle), flights landed once run {:.1}; \
         ms per frame: lists' steps ahead {:.1}, settling {:.1} (waiting for the landing {:.1}); settles \
         redone {:.1} ({:.1} copies asked again), refreshes left for the settle {:.1}, heap syncs again {:.1}; \
         title copies run behind a flight {:.1}, landed it {:.1} (behind unknown writes {:.1}, over its \
         writes {:.1}, into in-place memory {:.1}, shown at several addresses {:.1})",
        per(Count::Prepared),
        per(Count::LandedAhead),
        per(Count::Polled),
        ms(Count::AheadUs),
        ms(Count::SettleUs),
        ms(Count::WaitUs),
        per(Count::Redone),
        per(Count::ReAsked),
        per(Count::Deferred),
        per(Count::Resynced),
        per(Count::CopiesAhead),
        per(Count::CopiesLanded),
        per(Count::CopiesLandedUnknown),
        per(Count::CopiesLandedWrites),
        per(Count::CopiesLandedInPlace),
        per(Count::CopiesLandedShown),
    ))
}

#[cfg(test)]
mod tests {
    #[cfg_attr(windows, allow(unused_imports))]
    use super::{COUNTS, Count, add, report, take};

    #[test]
    fn nothing_to_report_without_such_a_preparation() {
        assert_eq!(report(&[0; COUNTS], 10.0), None);
        let mut counts = [0; COUNTS];
        counts[Count::Resynced as usize] = 3;
        assert_eq!(
            report(&counts, 10.0),
            None,
            "only with preparations or early landings"
        );
        counts[Count::Polled as usize] = 1;
        assert!(
            report(&counts, 10.0).is_some(),
            "early landings alone are reported"
        );
        let mut counts = [0; COUNTS];
        counts[Count::CopiesAhead as usize] = 1;
        assert!(
            report(&counts, 1.0).is_some(),
            "title copies run ahead alone are reported"
        );
    }

    #[test]
    fn counts_and_times_are_per_frame() {
        let mut counts = [0; COUNTS];
        counts[Count::Prepared as usize] = 60;
        counts[Count::LandedAhead as usize] = 6;
        counts[Count::Polled as usize] = 4;
        counts[Count::AheadUs as usize] = 90_000;
        counts[Count::SettleUs as usize] = 41_000;
        counts[Count::WaitUs as usize] = 3_000;
        counts[Count::Redone as usize] = 2;
        counts[Count::ReAsked as usize] = 8;
        counts[Count::Deferred as usize] = 20;
        counts[Count::CopiesAhead as usize] = 34;
        counts[Count::CopiesLanded as usize] = 6;
        counts[Count::CopiesLandedInPlace as usize] = 4;
        counts[Count::CopiesLandedShown as usize] = 2;
        let line = report(&counts, 2.0).expect("a line");
        for part in [
            "(MANGROVE_SPEC_PREP=1): 30.0 (3.0 saw it land before the settle)",
            "flights landed once run 2.0",
            "lists' steps ahead 45.0, settling 20.5 (waiting for the landing 1.5)",
            "settles redone 1.0 (4.0 copies asked again)",
            "refreshes left for the settle 10.0",
            "heap syncs again 0.0",
            "title copies run behind a flight 17.0, landed it 3.0 (behind unknown writes 0.0, over its \
             writes 0.0, into in-place memory 2.0, shown at several addresses 1.0)",
        ] {
            assert!(line.contains(part), "{part:?} in {line:?}");
        }
    }

    // Not under Windows: the host tests there read the shared counters.
    #[cfg(not(windows))]
    #[test]
    fn a_report_takes_the_counts() {
        let _ = take();
        add(Count::Prepared, 5);
        add(Count::SettleUs, 1_500);
        let counts = take();
        assert_eq!(counts[Count::Prepared as usize], 5);
        assert_eq!(counts[Count::SettleUs as usize], 1_500);
        assert_eq!(take(), [0; COUNTS], "cleared");
    }
}
