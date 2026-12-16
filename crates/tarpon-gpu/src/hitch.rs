//! Streaming hitches of the heavy scene (`TARPON_HITCH_PROF`,
//! `TARPON_HITCH_FIX`; both off by default).
//!
//! In the heavy scene the frames of the first 30 s carry hitches of
//! 0.3-1.0 s at the same world seconds in every run. The GPU is idle in
//! them waiting for the submit worker, whose preparing is then mostly the
//! `uploads` phase: the texture refreshes of what DirectStorage streamed in
//! (130 MB a hitch frame, ~2.7 ms of thread time a MB, ~70 % of it in the
//! tracker take that guards the changed pages again through Wine, behind the
//! process-wide `PROTECT_SYSCALL` lock).
//!
//! `TARPON_HITCH_PROF=1`: one line a second with the CPU milliseconds of
//! that second by category: the submit worker's preparing phases, the parts
//! of the `uploads` phase (choosing the textures, stagings made, guarding
//! ahead, the refreshes' wall, recording), the refreshes' thread time (its
//! tracker take, the `PROTECT_SYSCALL` waits and holds), the named host
//! pieces of `TARPON_SLOW_FRAME_MS` (heap syncs, mapping batches, flight
//! waits, preparing, launching, present drains), the DirectStorage workers
//! (reading, zlib, BCPack, writing, busy) and the frames of the second (the
//! longest, how many over 150 and 250 ms). Off, each hook is one load of a
//! `OnceLock`.
//!
//! `TARPON_HITCH_FIX=<n>`:
//! - 1: before a batch of texture refreshes (`texture::refresh_all`) is
//!   handed to the texture workers, the whole changed pages of all of them
//!   are guarded in one pass (one `PROTECT_SYSCALL` hold, the runtime-page
//!   filter over the union, one `VirtualProtect` a contiguous run). They stay
//!   changed in every tracker, so each refresh's own take finds them guarded
//!   and commits them without a system call. The same state as a page another
//!   tracker of the same memory has taken already: what is read, and when,
//!   does not change (a write after the guard faults and marks the page again,
//!   as a write after a take does).
//! - 2: 1, and batches of at least [`BURST`] refreshes run on a pool of
//!   [`BURST_THREADS`] texture workers instead of the usual four at most.
//!   (Levels 1 and 2 are rejected: no gain in the hitches, and 2 of 2 runs
//!   faulted. Kept for the record, unchanged.)
//! - 3: no guarding ahead. The tracker take's runtime-page filter answers
//!   the pages of views the runtime mapped (`crate::views`) and soft pages
//!   without asking Wine (`GetWriteWatch` / `VirtualQuery`, ~570 calls a
//!   hitch frame, under `PROTECT_SYSCALL` and Wine's `virtual_mutex`), and
//!   `PROTECT_SYSCALL` is held around each `VirtualProtect` only (as
//!   `TARPON_PROTECT_LOCK_PER_CALL`), so a take holds it for its system
//!   calls and nothing else. Same pages guarded, in the same order, before
//!   the same reads.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// `TARPON_HITCH_PROF=1`: the per-second line (logged once when on).
pub fn prof_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_HITCH_PROF");
        if on {
            tracing::info!(
                "CPU time of each second by category, for the streaming hitches (TARPON_HITCH_PROF=1)"
            );
        }
        on
    })
}

/// The level of `TARPON_HITCH_FIX` from its value: 0 (off) when unset or
/// not a number.
pub(crate) fn parse_fix(value: Option<&str>) -> u8 {
    value.and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0)
}

/// `TARPON_HITCH_FIX=<n>` (0 off, the default; logged once when on).
pub(crate) fn fix() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = parse_fix(std::env::var("TARPON_HITCH_FIX").ok().as_deref());
        if level > 0 {
            if level == 3 {
                tracing::info!(
                    level,
                    "tracker takes answer the runtime's views without Wine and hold PROTECT_SYSCALL per VirtualProtect (TARPON_HITCH_FIX=3)"
                );
            } else {
                tracing::info!(
                    level,
                    "texture refresh batches guard their changed pages in one pass first{} (TARPON_HITCH_FIX)",
                    if level >= 2 {
                        ", large ones on more texture workers"
                    } else {
                        ""
                    }
                );
            }
        }
        level
    })
}

/// Levels 1 and 2: a refresh batch's changed pages guarded ahead.
pub(crate) fn guard_ahead_on() -> bool {
    matches!(fix(), 1 | 2)
}

/// Level 2: large batches on [`BURST_THREADS`].
pub(crate) fn burst_on() -> bool {
    fix() == 2
}

/// Level 3: the runtime-page filter answers views and soft pages here
/// (`crate::views`), and `PROTECT_SYSCALL` is held per `VirtualProtect`.
pub(crate) fn local_filter() -> bool {
    fix() == 3
}

/// Refreshes in one batch from which level 2 runs it on [`BURST_THREADS`].
pub(crate) const BURST: usize = 32;
/// Texture workers for a burst with `TARPON_HITCH_FIX=2`.
pub(crate) const BURST_THREADS: usize = 8;

/// What is counted: nanoseconds, except where the name says otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum C {
    // The submit worker's preparing, by phase (`host::Phase`, in its order).
    PrepEvicting,
    PrepHeapSync,
    PrepUploads,
    PrepListSteps,
    PrepPreludes,
    PrepRefreshes,
    PrepLandingEarly,
    PrepOther,
    // The `uploads` phase (`bindless::uploads_for_slot_with_work`).
    UploadSelect,
    UploadRefreshAll,
    UploadRecord,
    /// Stagings made (a count) and the time of their trackers' making.
    StagingsMade,
    StagingTrackNs,
    /// `TARPON_HITCH_FIX`: guarding a batch's pages ahead (time, pages).
    GuardAhead,
    GuardAheadPages,
    // Texture refreshes, thread time summed over the workers.
    Refreshes,
    RefreshNs,
    RefreshBytes,
    RefreshTake,
    /// Waits for and holds of `PROTECT_SYSCALL`, every site.
    ProtectWait,
    ProtectHeld,
    // `slow_frames::Counter`, in its order: the named host pieces.
    MapBatch,
    HeapSync,
    Pipeline,
    FlightWait,
    FlightPrepare,
    FlightLaunch,
    GpuRun,
    PresentDrain,
    // DirectStorage workers (thread time summed).
    DsRequests,
    DsBytes,
    DsBusy,
    DsRead,
    DsZlib,
    DsBcPack,
    DsWrite,
    // The tracker takes' system calls (counts, every take): the runtime-page
    // filter's pages answered here (`TARPON_HITCH_FIX=3`), its
    // `GetWriteWatch` and `VirtualQuery` calls, `VirtualProtect(READONLY)`
    // calls and those of them that failed.
    FilterLocal,
    FilterCalls,
    ProtectCalls,
    ProtectFailed,
}

/// How many counters there are.
pub const COUNTERS: usize = C::ProtectFailed as usize + 1;

static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

/// Adds `v` to `c` (with the switch on).
#[inline]
pub fn add(c: C, v: u64) {
    if prof_on() {
        COUNT[c as usize].fetch_add(v, Relaxed);
    }
}

/// Times a piece until dropped, `None` (nothing taken) with the switch off.
pub struct Timed(C, Instant);

#[inline]
pub fn timed(c: C) -> Option<Timed> {
    prof_on().then(|| Timed(c, Instant::now()))
}

impl Drop for Timed {
    fn drop(&mut self) {
        #[cfg(windows)]
        crate::gap_trace::span(crate::gap_trace::Label::C(self.0), self.1, Instant::now());
        COUNT[self.0 as usize].fetch_add(self.1.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// A clock read only with the switch on, for pieces timed by hand.
#[inline]
pub fn now() -> Option<Instant> {
    prof_on().then(Instant::now)
}

/// Adds the time since `since` (from [`now`]) to `c`.
#[inline]
pub fn since(c: C, since: Option<Instant>) {
    if let Some(t) = since {
        #[cfg(windows)]
        crate::gap_trace::span(crate::gap_trace::Label::C(c), t, Instant::now());
        COUNT[c as usize].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }
}

/// `host::Phase`'s names, for the gap trace.
#[cfg(windows)]
const PHASE_NAMES: [&str; 8] = [
    "prep: evicting",
    "prep: heap sync",
    "prep: uploads",
    "prep: list steps",
    "prep: preludes",
    "prep: refreshes",
    "prep: landing early",
    "prep: other",
];

/// The submit worker's preparing phase `phase` (`host::Phase` as a number)
/// took `ns`.
#[inline]
pub(crate) fn phase(phase: usize, ns: u64) {
    if prof_on() && phase < 8 {
        #[cfg(windows)]
        crate::gap_trace::lately(
            crate::gap_trace::Label::S(PHASE_NAMES[phase]),
            std::time::Duration::from_nanos(ns),
        );
        COUNT[C::PrepEvicting as usize + phase].fetch_add(ns, Relaxed);
    }
}

/// The submit worker's preparing phases so far, nanoseconds in
/// `host::Phase`'s order (`TARPON_CRITPATH=1` takes a flight's share as
/// the difference around its preparation; zeros with the switch off).
pub(crate) fn prep_phases_now() -> [u64; 8] {
    std::array::from_fn(|i| COUNT[C::PrepEvicting as usize + i].load(Relaxed))
}

/// One of `slow_frames`' named pieces (`Counter` as a number) took `ns`.
#[inline]
pub(crate) fn piece(counter: usize, ns: u64) {
    if prof_on() && counter < 8 {
        COUNT[C::MapBatch as usize + counter].fetch_add(ns, Relaxed);
    }
}

/// The frames of the second: count, longest, over 150 ms, over 250 ms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Frames {
    pub(crate) n: u64,
    pub(crate) longest_us: u64,
    pub(crate) over150: u64,
    pub(crate) over250: u64,
}

impl Frames {
    fn note(&mut self, us: u64) {
        self.n += 1;
        self.longest_us = self.longest_us.max(us);
        self.over150 += u64::from(us > 150_000);
        self.over250 += u64::from(us > 250_000);
    }
}

struct Window {
    started: Option<Instant>,
    last_present: Option<Instant>,
    frames: Frames,
}

static WINDOW: Mutex<Window> = Mutex::new(Window {
    started: None,
    last_present: None,
    frames: Frames {
        n: 0,
        longest_us: 0,
        over150: 0,
        over250: 0,
    },
});

/// A frame was presented: counts it, and once a second has passed logs the
/// second's line and starts the next.
pub(crate) fn presented() {
    if !prof_on() {
        return;
    }
    let now = Instant::now();
    let mut w = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(before) = w.last_present.replace(now) {
        let us = (now - before).as_micros() as u64;
        w.frames.note(us);
    }
    let started = *w.started.get_or_insert(now);
    let secs = (now - started).as_secs_f64();
    if secs < 1.0 {
        return;
    }
    let frames = std::mem::take(&mut w.frames);
    w.started = Some(now);
    drop(w);
    let values: [u64; COUNTERS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    tracing::info!("{}", line(secs, &frames, &values));
}

/// The per-second line (pure, for the tests).
pub(crate) fn line(secs: f64, f: &Frames, v: &[u64; COUNTERS]) -> String {
    let ms = |c: C| v[c as usize] as f64 / 1e6 / secs;
    let n = |c: C| v[c as usize] as f64 / secs;
    let mb = |c: C| v[c as usize] as f64 / 1e6 / secs;
    format!(
        "hitch prof (TARPON_HITCH_PROF=1), per second over {secs:.2} s: frames {} (longest {:.0} ms, \
         over 150 ms {}, over 250 ms {}); submit worker preparing ms: uploads {:.1} (choosing {:.1}, \
         refreshing {:.1}, recording {:.1}; stagings made {:.0} in {:.1}; guarded ahead {:.1} for {:.0} \
         pages), heap views synced {:.1}, list steps {:.1}, landing early {:.1}, refreshes {:.1}, \
         evicting {:.1}, preludes {:.1}, other {:.1}; texture refreshes {:.0} reading {:.1} MB, thread ms \
         {:.1} (tracker take {:.1}), PROTECT_SYSCALL waited {:.1} held {:.1}; host pieces ms: heap syncs \
         {:.1}, mapping batches {:.1}, pipelines {:.1}, flight waits {:.1}, flight preparing {:.1}, \
         flight launching {:.1}, host GPU runs {:.1}, present drain {:.1}; DirectStorage {:.0} requests \
         {:.1} MB, worker ms busy {:.1}: reading {:.1}, zlib {:.1}, BCPack {:.1}, opening and writing pages {:.1}; \
         take calls: filter pages answered here {:.0}, filter calls {:.0}, VirtualProtect {:.0} ({:.0} failed)",
        f.n,
        f.longest_us as f64 / 1e3,
        f.over150,
        f.over250,
        ms(C::PrepUploads),
        ms(C::UploadSelect),
        ms(C::UploadRefreshAll),
        ms(C::UploadRecord),
        n(C::StagingsMade),
        ms(C::StagingTrackNs),
        ms(C::GuardAhead),
        n(C::GuardAheadPages),
        ms(C::PrepHeapSync),
        ms(C::PrepListSteps),
        ms(C::PrepLandingEarly),
        ms(C::PrepRefreshes),
        ms(C::PrepEvicting),
        ms(C::PrepPreludes),
        ms(C::PrepOther),
        n(C::Refreshes),
        mb(C::RefreshBytes),
        ms(C::RefreshNs),
        ms(C::RefreshTake),
        ms(C::ProtectWait),
        ms(C::ProtectHeld),
        ms(C::HeapSync),
        ms(C::MapBatch),
        ms(C::Pipeline),
        ms(C::FlightWait),
        ms(C::FlightPrepare),
        ms(C::FlightLaunch),
        ms(C::GpuRun),
        ms(C::PresentDrain),
        n(C::DsRequests),
        mb(C::DsBytes),
        ms(C::DsBusy),
        ms(C::DsRead),
        ms(C::DsZlib),
        ms(C::DsBcPack),
        ms(C::DsWrite),
        n(C::FilterLocal),
        n(C::FilterCalls),
        n(C::ProtectCalls),
        n(C::ProtectFailed),
    )
}

/// Sorted, deduplicated union of page lists.
pub(crate) fn union_pages(mut pages: Vec<usize>) -> Vec<usize> {
    pages.sort_unstable();
    pages.dedup();
    pages
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fix_level_is_a_number_and_off_otherwise() {
        assert_eq!(parse_fix(None), 0);
        assert_eq!(parse_fix(Some("")), 0);
        assert_eq!(parse_fix(Some("x")), 0);
        assert_eq!(parse_fix(Some("0")), 0);
        assert_eq!(parse_fix(Some("1")), 1);
        assert_eq!(parse_fix(Some(" 2 ")), 2);
        assert_eq!(parse_fix(Some("3")), 3);
    }

    #[test]
    fn frames_count_the_longest_and_the_slow_ones() {
        let mut f = Frames::default();
        for us in [100_000, 160_000, 300_000, 90_000] {
            f.note(us);
        }
        assert_eq!(
            f,
            Frames {
                n: 4,
                longest_us: 300_000,
                over150: 2,
                over250: 1
            }
        );
    }

    #[test]
    fn the_line_divides_by_the_seconds() {
        let mut v = [0u64; COUNTERS];
        v[C::PrepUploads as usize] = 200_000_000; // 200 ms over 2 s
        v[C::Refreshes as usize] = 500;
        v[C::DsBytes as usize] = 64_000_000;
        v[C::DsWrite as usize] = 4_000_000;
        let f = Frames {
            n: 9,
            longest_us: 712_000,
            over150: 3,
            over250: 1,
        };
        let l = line(2.0, &f, &v);
        assert!(
            l.contains("frames 9 (longest 712 ms, over 150 ms 3, over 250 ms 1)"),
            "{l}"
        );
        assert!(l.contains("uploads 100.0 (choosing 0.0"), "{l}");
        assert!(l.contains("texture refreshes 250 reading 0.0 MB"), "{l}");
        assert!(l.contains("DirectStorage 0 requests 32.0 MB"), "{l}");
        assert!(l.contains("opening and writing pages 2.0;"), "{l}");
        assert!(
            l.contains("filter pages answered here 0, filter calls 0, VirtualProtect 0 (0 failed)"),
            "{l}"
        );
    }

    #[test]
    fn the_counters_end_with_the_take_calls() {
        assert_eq!(COUNTERS, 40);
        assert_eq!(C::PrepOther as usize, 7);
        assert_eq!(C::MapBatch as usize + 7, C::PresentDrain as usize);
    }

    #[test]
    fn pages_are_united_sorted() {
        assert_eq!(union_pages(vec![5, 3, 5, 1, 3]), vec![1, 3, 5]);
    }
}
