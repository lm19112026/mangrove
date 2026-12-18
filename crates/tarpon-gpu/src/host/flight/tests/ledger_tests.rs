//! `TARPON_FLIGHT_LEDGER=check|1` (`super::super::ledger`): the effects a
//! preparation behind a flight in the air leaves for its landing run on the
//! landing thread, after its copy-back and before its landing is signalled;
//! the flight behind waits for it on the GPU. Off: the flight in the air
//! lands first. Every effect runs at the epoch it was queued for (stale
//! reads 0), `check` repeats and compares the reads (no difference), and
//! the game's frame pattern (host copy through a heap, memory read in place,
//! a heap owing first reads, the ocean's read-back, a flight cut over both
//! queues, a fill of what a bottom-of-pipe write lands) flies behind with no
//! landing by a preparing thread. Need the host GPU (Wine), as the other
//! flight tests.

use super::cpu_reads_tests::{Reads, needs_gpu_wait, once, word};
use super::marks_behind_tests::{
    LandWaitMode, heap_write, host_copy, in_place_pages, land_waits, marked_write, marks_counts,
};
use super::*;
use crate::host::flight::cpu_reads::Mode as ReadsMode;
use crate::host::flight::ledger::{self, Mode, TEST_MODE};
use crate::host::overlap;

/// The test's modes: Flight-1 with `TARPON_PREP_AHEAD=ranges`,
/// `TARPON_BOTTOM_OF_PIPE_KNOWN`, `TARPON_FLIGHTS_OVERLAP=1`, and the
/// ledger in `mode`. Lands everything and puts the modes back when dropped.
struct LedgerMode {
    prev: u8,
    overlap_prev: u8,
    _known: KnownGuard,
    _mode: ModeGuard,
}

impl LedgerMode {
    fn new(mode: Mode) -> LedgerMode {
        let guard = ModeGuard::with_prep_ranges();
        let known = KnownGuard::set(&[Known::BottomOfPipe]);
        let overlap_prev = overlap::TEST_MODE.swap(1 + overlap::Mode::On as u8, Ordering::AcqRel);
        let prev = TEST_MODE.swap(1 + mode as u8, Ordering::AcqRel);
        LedgerMode {
            prev,
            overlap_prev,
            _known: known,
            _mode: guard,
        }
    }
}

impl Drop for LedgerMode {
    fn drop(&mut self) {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        if let Some(h) = host() {
            h.finish_flight_now();
        }
        TEST_MODE.store(self.prev, Ordering::Release);
        overlap::TEST_MODE.store(self.overlap_prev, Ordering::Release);
    }
}

fn reads_mode(mode: Mode) -> ReadsMode {
    if mode == Mode::Off {
        ReadsMode::Off
    } else {
        ReadsMode::On
    }
}

#[test]
fn off_a_fill_lands_the_flight_in_the_air_first() {
    let Some(host) = host() else {
        return;
    };
    let _mode = LedgerMode::new(Mode::Off);
    if needs_gpu_wait(host) {
        let run = ledger::effects_run();
        until_taken(|| once(host, reads_mode(Mode::Off), Reads::Fill));
        assert_eq!(ledger::effects_run(), run, "off: no ledger ran");
    }
}

#[test]
fn on_a_fill_runs_at_the_landing_at_its_epoch() {
    let Some(host) = host() else {
        return;
    };
    let _mode = LedgerMode::new(Mode::On);
    if needs_gpu_wait(host) {
        let (run, stale) = (ledger::effects_run(), ledger::stale());
        until_taken(|| once(host, reads_mode(Mode::On), Reads::Fill));
        assert!(ledger::effects_run() > run, "the landing ran the ledger");
        assert_eq!(ledger::stale(), stale, "no stale read");
    }
}

#[test]
fn check_repeats_the_read_and_finds_no_difference() {
    let Some(host) = host() else {
        return;
    };
    let _mode = LedgerMode::new(Mode::Check);
    if needs_gpu_wait(host) {
        let (rechecked, differences) = ledger::checks();
        let stale = ledger::stale();
        until_taken(|| once(host, reads_mode(Mode::Check), Reads::Fill));
        let after = ledger::checks();
        assert!(after.0 > rechecked, "the read was repeated");
        assert_eq!(after.1, differences, "the repeated read found other bytes");
        assert_eq!(ledger::stale(), stale, "no stale read");
    }
}

#[test]
fn a_host_step_touching_nothing_leaves_the_ledger_empty() {
    let Some(host) = host() else {
        return;
    };
    let _mode = LedgerMode::new(Mode::On);
    if needs_gpu_wait(host) {
        let run = ledger::effects_run();
        until_taken(|| {
            once(
                host,
                ReadsMode::On,
                Reads::Host(super::super::cpu_reads::Touch::Nothing),
            )
        });
        // A host step is no effect; the flight behind may arm at the landing.
        assert!(ledger::effects_run() - run <= 1, "a host step is no effect");
    }
}

/// The frame of the game with every kind the ledger carries: a host copy
/// written through a heap, memory read in place, a heap owing first reads,
/// the ocean's read-back, a flight cut over both queues, and a bottom-of-pipe
/// write whose word the next flight fills from (a ledger effect), each frame
/// with its landings paused until all are launched. Over 30 frames: flights
/// launched behind, the watchdog at zero, no stale read, every value back.
fn frame_pattern(mode: Mode) {
    let Some(host) = host() else {
        return;
    };
    let _mode = LedgerMode::new(mode);
    let _rules = KnownGuard::with_marks(&[Known::BottomOfPipe], true, true);
    let _shown = CopyShownOff::new();
    let _wait = LandWaitMode::new(LandWait::On);
    let _back = super::frame_pattern_tests::BackKnown::set(true);
    let _switches = super::frame_pattern_tests::Switches::set(false, true);
    let _any = super::frame_pattern_tests::AnyMemory::on();
    if !needs_gpu_wait(host) {
        return;
    }
    let Some((span, start)) = in_place_pages(host) else {
        eprintln!("in-place buffers take no mark bits here: skipped");
        return;
    };
    let Some((fill_span, fill_page)) = super::cpu_reads_tests::in_place_page(host) else {
        return;
    };
    let owing = Arc::new(crate::bindless::Viewed::new(false));
    owing.owe(9);
    let before = (
        overlap::counts()[overlap::Count::Forced as usize],
        BLOCKED[Blocked::Behind as usize].load(Ordering::Relaxed),
        ledger::stale(),
        ledger::effects_run(),
    );
    let mut flew = 0;
    with_max_flights(9, || {
        for frame in 0..30u32 {
            crate::resource::evict_unused();
            crate::shadow::copy_back_marks(&[], false);
            let (p, copy) = host_copy();
            let (q, other) = host_copy();
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let (out2, out2_ptr) = host.mapped_buffer(64, true).expect("out2");
            let (scratch, scratch_ptr) = host.mapped_buffer(64, true).expect("scratch");
            // SAFETY: our mapped buffer.
            unsafe { scratch_ptr.cast::<u32>().write_volatile(0xDEAD_BEEF) };
            let ocean = crate::texback::test_ocean(host);
            let preparing = landed_by_preparing();
            let (a, b, c) = (p + 0x80, start + 0x500, start + 0x600);
            let (d, fill_at) = (q + 0x80, fill_page + 0x40);
            // SAFETY: the page is ours, mapped.
            unsafe { (fill_at as *mut u32).write_volatile(0x0BAD_0BAD) };
            let v = 0x2000_0000 + frame;
            let indexing = |heap: &Arc<crate::bindless::Viewed>, at: usize, value: u32| {
                let seg = Arc::new(host.new_list().expect("host list"));
                seg.note_marks();
                seg.defer_heap(heap);
                let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
                // SAFETY: mapped 64-byte upload buffer.
                unsafe { src_ptr.cast::<u32>().write_volatile(value) };
                seg.copy_buffer(&span.buffer, span.offset(at as u64), &src, 0, 4);
                seg.keep(&src);
                span.gpu_writes(&seg, at as u64, 4, true);
                seg.close();
                seg
            };
            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(vec![heap_write(host, &copy, p, a, v, false)], vec![]);
            let one = flights_in_air(host);
            if one == 1 {
                assert!(crate::shadow::mark_written_for_test(&copy, a as u64));
            }
            // The same host copy again, at another page: arms at the landing.
            let a2 = p + 0x4000;
            host.execute_flight1(vec![heap_write(host, &copy, p, a2, v + 6, true)], vec![]);
            host.execute_flight1(vec![marked_write(host, &span, b, v + 1)], vec![]);
            host.execute_flight1(vec![indexing(&owing, c, v + 2)], vec![]);
            host.execute_flight1(vec![ocean.list.clone()], vec![]);
            let cut = heap_write(host, &other, q, d, v + 4, true);
            super::super::split::note_queue(&cut, true);
            host.execute_flight1(vec![cut.clone()], vec![]);
            super::super::split::note_queue(&cut, false);
            let writer = Arc::new(host.new_list().expect("writer"));
            writer.defer_write(fill_at as *mut u8, Written::Value(u64::from(v + 5)), 4);
            writer.close();
            host.execute_flight1(vec![writer.clone()], vec![]);
            let filler = Arc::new(host.new_list().expect("filler"));
            filler.defer_fill(scratch_ptr, fill_at as *const u8, 4);
            filler.copy_buffer(&out2, 0, &scratch, 0, 4);
            filler.keep(&scratch);
            filler.keep(&out2);
            filler.close();
            host.execute_flight1(vec![filler], vec![]);
            let in_air = flights_in_air(host);
            let landed_here = landed_by_preparing();
            if one == 1 && in_air >= 2 {
                flew += 1;
                assert_eq!(
                    landed_here, preparing,
                    "frame {frame}: a preparing thread landed a flight (in the air {in_air})"
                );
            }
            assert!(crate::shadow::mark_written_for_test(&span, b as u64));
            assert!(crate::shadow::mark_written_for_test(&span, c as u64));
            assert!(crate::shadow::mark_written_for_test(&other, d as u64));
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.execute_flight1(vec![quiet_copy(host, v + 3, &out)], vec![]);
            host.finish_flight_now();
            // SAFETY: the flights have landed; valid memory.
            unsafe {
                if one == 1 {
                    assert_eq!((a as *const u32).read_volatile(), v, "frame {frame}: copy");
                    assert_eq!(
                        (a2 as *const u32).read_volatile(),
                        v + 6,
                        "frame {frame}: copy again"
                    );
                }
                assert_eq!(
                    (b as *const u32).read_volatile(),
                    v + 1,
                    "frame {frame}: in place"
                );
                assert_eq!(
                    (c as *const u32).read_volatile(),
                    v + 2,
                    "frame {frame}: owing"
                );
                assert_eq!(
                    (d as *const u32).read_volatile(),
                    v + 4,
                    "frame {frame}: cut"
                );
                assert_eq!(
                    out_ptr.cast::<u32>().read_volatile(),
                    v + 3,
                    "frame {frame}: quiet"
                );
            }
            assert_eq!(
                word(out2_ptr),
                v + 5,
                "frame {frame}: the fill read what the landing wrote"
            );
            writer.reset();
            drop((copy, other, ocean));
        }
    });
    owing.owed_made(9);
    crate::shadow::unregister_aliased(fill_span.range().0);
    assert_eq!(
        overlap::counts()[overlap::Count::Forced as usize],
        before.0,
        "the watchdog let go of a wait"
    );
    assert!(
        BLOCKED[Blocked::Behind as usize].load(Ordering::Relaxed) > before.1,
        "flights were launched behind the one in the air"
    );
    assert_eq!(ledger::stale(), before.2, "stale reads");
    if mode != Mode::Off {
        assert!(ledger::effects_run() > before.3, "the ledger ran effects");
    }
    assert!(flew > 0, "some frames chained flights in the air");
}

#[test]
fn the_frame_pattern_with_a_ledger_effect_flies_behind_on() {
    frame_pattern(Mode::On);
}

#[test]
fn the_frame_pattern_with_a_ledger_effect_flies_behind_in_check() {
    frame_pattern(Mode::Check);
}

/// Two flights marking the SAME host copy (a heap's own views reach it, at
/// other pages): with the ledger the second arms at the landing of the first
/// and flies behind it with the wait for that landing (two in the air, an
/// arming run at the landing); off, it lands the first. Both ways every
/// marked page goes back once with its value, nothing peeked.
fn same_copy_once(host: &Host, ledger_on: bool) -> bool {
    crate::resource::evict_unused();
    let (p, copy) = host_copy();
    let (a, b) = (p + 0x80, p + 0x4000);
    crate::shadow::copy_back_marks(&[], false);
    let (counts, waits, run) = (marks_counts(), land_waits(), ledger::effects_run());
    let (preparing, stale) = (landed_by_preparing(), ledger::stale());
    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    host.execute_flight1(
        vec![heap_write(host, &copy, p, a, 0x3333_0003, false)],
        vec![],
    );
    let first = flights_in_air(host) == 1;
    assert!(crate::shadow::mark_written_for_test(&copy, a as u64));
    host.execute_flight1(
        vec![heap_write(host, &copy, p, b, 0x4444_0004, true)],
        vec![],
    );
    let in_air = flights_in_air(host);
    let after = land_waits();
    let landed_here = landed_by_preparing();
    let decided = if ledger_on {
        in_air == 2 && after[0] - waits[0] == 1
    } else {
        in_air == 1
    };
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: the flights have landed; valid memory.
    unsafe {
        assert_eq!(
            (a as *const u32).read_volatile(),
            0x3333_0003,
            "first went back"
        );
        assert_eq!(
            (b as *const u32).read_volatile(),
            0x4444_0004,
            "second went back"
        );
    }
    assert!(
        crate::shadow::peek_marks().is_empty(),
        "the bitmap is empty after the takes"
    );
    assert_eq!(marks_counts()[6], counts[6], "no landing peeked");
    assert_eq!(ledger::stale(), stale, "no stale read");
    if ledger_on && decided {
        assert_eq!(landed_here, preparing, "no landing by a preparing thread");
        assert!(
            ledger::effects_run() > run,
            "the landing armed for the flight behind"
        );
    }
    drop(copy);
    first && decided
}

fn same_copy(mode: Mode) {
    let Some(host) = host() else {
        return;
    };
    let _mode = LedgerMode::new(mode);
    let _rules = KnownGuard::with_marks(&[], true, true);
    let _shown = CopyShownOff::new();
    let _wait = LandWaitMode::new(LandWait::On);
    if !needs_gpu_wait(host) {
        return;
    }
    with_max_flights(4, || {
        until_taken(|| same_copy_once(host, mode != Mode::Off))
    });
}

#[test]
fn on_two_flights_marking_the_same_host_copy_fly_behind_each_other() {
    same_copy(Mode::On);
}

#[test]
fn check_two_flights_marking_the_same_host_copy_fly_behind_each_other() {
    same_copy(Mode::Check);
}

#[test]
fn off_two_flights_marking_the_same_host_copy_land_the_first() {
    same_copy(Mode::Off);
}

/// A list whose GPU copy writes `value` at `at` of host copy `copy` and
/// declares the write (`Shadow::writing` at preparation).
fn declared_write(
    host: &Host,
    copy: &Arc<crate::shadow::Shadow>,
    at: usize,
    value: u32,
) -> Arc<HostList> {
    let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
    // SAFETY: mapped 64-byte upload buffer.
    unsafe { src_ptr.cast::<u32>().write_volatile(value) };
    let seg = Arc::new(host.new_list().expect("host list"));
    seg.copy_buffer(&copy.buffer, copy.offset(at as u64), &src, 0, 4);
    seg.keep(&src);
    copy.gpu_writes(&seg, at as u64, 4, false);
    seg.close();
    seg
}

/// Two flights declaring writes into the same host copy: with the ledger the
/// second's writes are made by the landing of the first and it flies behind
/// with the wait for it; off, it lands the first. Both ways both words go
/// back.
fn declared_once(host: &Host, ledger_on: bool) -> bool {
    crate::resource::evict_unused();
    let (p, copy) = host_copy();
    let (a, b) = (p + 0x80, p + 0x4000);
    crate::shadow::copy_back_marks(&[], false);
    let (run, preparing, stale) = (
        ledger::effects_run(),
        landed_by_preparing(),
        ledger::stale(),
    );
    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    host.execute_flight1(vec![declared_write(host, &copy, a, 0x5555_0005)], vec![]);
    let first = flights_in_air(host) == 1;
    host.execute_flight1(vec![declared_write(host, &copy, b, 0x6666_0006)], vec![]);
    let in_air = flights_in_air(host);
    let landed_here = landed_by_preparing();
    let decided = if ledger_on { in_air == 2 } else { in_air == 1 };
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: the flights have landed; valid memory.
    unsafe {
        assert_eq!(
            (a as *const u32).read_volatile(),
            0x5555_0005,
            "first went back"
        );
        assert_eq!(
            (b as *const u32).read_volatile(),
            0x6666_0006,
            "second went back"
        );
    }
    assert_eq!(ledger::stale(), stale, "no stale read");
    if ledger_on && decided {
        assert_eq!(landed_here, preparing, "no landing by a preparing thread");
        assert!(
            ledger::effects_run() > run,
            "the landing made the declared writes"
        );
    }
    drop(copy);
    first && decided
}

fn declared(mode: Mode) {
    let Some(host) = host() else {
        return;
    };
    let _mode = LedgerMode::new(mode);
    let _rules = KnownGuard::with_marks(&[], true, true);
    let _shown = CopyShownOff::new();
    let _wait = LandWaitMode::new(LandWait::On);
    if !needs_gpu_wait(host) {
        return;
    }
    with_max_flights(4, || until_taken(|| declared_once(host, mode != Mode::Off)));
}

#[test]
fn on_declared_writes_into_the_same_host_copy_are_made_by_the_landing_ahead() {
    declared(Mode::On);
}

#[test]
fn check_declared_writes_into_the_same_host_copy_are_made_by_the_landing_ahead() {
    declared(Mode::Check);
}

#[test]
fn off_declared_writes_into_the_same_host_copy_land_the_flight_ahead() {
    declared(Mode::Off);
}

/// `TARPON_REFRESH_BEHIND` for a test's life (1 off, 2 on).
struct RefreshBehindMode(u8);

impl RefreshBehindMode {
    fn new(on: bool) -> Self {
        Self(TEST_REFRESH_BEHIND.swap(if on { 2 } else { 1 }, Ordering::AcqRel))
    }
}

impl Drop for RefreshBehindMode {
    fn drop(&mut self) {
        TEST_REFRESH_BEHIND.store(self.0, Ordering::Release);
    }
}

/// A flight whose landing writes a word of a tracked page (bottom of pipe,
/// known), and a flight behind it reading that page through its host copy,
/// which needs the refresh of the written bytes: with
/// `TARPON_REFRESH_BEHIND=1` the landing makes the refresh after its
/// copy-back and the second flight flies behind it, waiting on the GPU; off,
/// the refresh lands the first flight. Both ways the second reads the word.
fn refresh_once(host: &Host, behind: bool) -> bool {
    crate::resource::evict_unused();
    let (b_ptr, b, b_copy) = spec_page(true);
    let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
    let value = 0x7B7B_0001 + u32::from(behind);
    let (run, preparing, stale) = (
        ledger::effects_run(),
        landed_by_preparing(),
        ledger::stale(),
    );
    let queued = refreshes_deferred();
    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    host.execute_flight1(vec![writes_at_landing(host, b, value, true)], vec![]);
    let first = flights_in_air(host) == 1;
    host.execute_flight1(vec![reads(host, &b_copy, b, &out)], vec![]);
    let in_air = flights_in_air(host);
    let landed_here = landed_by_preparing();
    let decided = if behind { in_air == 2 } else { in_air == 1 };
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: both flights have landed; valid memory.
    unsafe {
        assert_eq!(
            b_ptr.cast::<u32>().read_volatile(),
            value,
            "the landing's write"
        );
        assert_eq!(
            out_ptr.cast::<u32>().read_volatile(),
            value,
            "the next flight read it"
        );
    }
    assert_eq!(ledger::stale(), stale, "no stale read");
    if behind && decided {
        assert_eq!(landed_here, preparing, "no landing by a preparing thread");
        assert!(ledger::effects_run() > run, "the landing made the refresh");
        assert!(
            refreshes_deferred() > queued,
            "the refresh was queued on the landing"
        );
    }
    if !behind {
        assert_eq!(refreshes_deferred(), queued, "off: nothing queued");
    }
    crate::shadow::unregister(b_ptr as usize, b);
    first && decided
}

fn refresh(behind: bool) {
    let Some(host) = host() else {
        return;
    };
    let _mode = LedgerMode::new(Mode::On);
    let _shown = CopyShownOff::new();
    let _wait = LandWaitMode::new(LandWait::On);
    let _refresh = RefreshBehindMode::new(behind);
    assert!(
        needs_gpu_wait(host),
        "no GPU wait for a CPU-signalled fence here: the test proves nothing"
    );
    let queued = refreshes_deferred();
    with_max_flights(4, || until_taken(|| refresh_once(host, behind)));
    // The branch ran (until_taken passes only for a run that decided as
    // asked; a test that returned early proves nothing).
    if behind {
        assert!(
            refreshes_deferred() > queued,
            "the queued-refresh branch never ran"
        );
    }
}

#[test]
fn on_a_refresh_of_what_the_flight_ahead_writes_is_made_by_its_landing() {
    refresh(true);
}

#[test]
fn off_a_refresh_of_what_the_flight_ahead_writes_lands_it() {
    refresh(false);
}

/// PIPELAND2 (`TARPON_PIPELAND=shown`): how a run of [`shown_once`] goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shown {
    /// As the best set: `TARPON_COPY_SHOWN_SETTLE=1`, the part off: the
    /// preparation behind lands the flight (the settle).
    Settles,
    /// The part on: the copy's refresh queued on the flight's ledger.
    Queued,
    /// The negative control: the part on, the bit taken out, nothing queued.
    Broken,
}

/// Behind a flight whose shaders write a page through one view's host copy
/// (known writes, `TARPON_PREP_AHEAD=ranges`), a flight reading the same
/// physical page through the other view's copy, which is clean when asked
/// and goes dirty only at the landing (the copy shows the pages the flight
/// writes: [`Unknown::CopyShown`]). The landing is held until both are
/// prepared. Settled, the preparation lands the first flight; queued, it
/// does not, the second flight waits on the GPU for the landing, whose
/// ledger refreshes the copy after the copy-back: both read the write. The
/// negative control reads the copy without it (so the test sees a missing
/// refresh). Returns whether the run took the path asked for.
fn shown_once(host: &Host, how: Shown, round: u32) -> bool {
    crate::resource::evict_unused();
    let page = crate::watch::PAGE;
    let (a, b) = crate::watch::tests::twin_views(1);
    let stale = 0x1111_0000 + round;
    // SAFETY: our fresh views of one page.
    unsafe { (a as *mut u32).write_volatile(stale) };
    crate::shadow::register(a, a as u64, page as u64);
    crate::shadow::register(b, b as u64, page as u64);
    let a_copy = crate::shadow::find(a as u64, page as u64).expect("a copy at the first address");
    let b_copy = crate::shadow::find(b as u64, page as u64).expect("a copy at the second address");
    a_copy.update(a, page);
    b_copy.update(b, page);
    let tracked = b_copy.dirty_bit().is_some() && b_copy.clean();
    let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
    let value = 0x5A5A_0000 + round;
    let preparing = landed_by_preparing();
    let queued = crate::pipeland::shown_count(crate::pipeland::ShownAt::Queued);
    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    host.execute_flight1(vec![writes_back(host, &a_copy, a as u64, value)], vec![]);
    let first = flights_in_air(host) == 1;
    let clean_at_the_ask = b_copy.clean();
    host.execute_flight1(vec![reads(host, &b_copy, b as u64, &out)], vec![]);
    let in_air = flights_in_air(host);
    let landed_here = landed_by_preparing() - preparing;
    let queued = crate::pipeland::shown_count(crate::pipeland::ShownAt::Queued) - queued;
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: both flights have landed; our views and mapped output.
    let (title, read) = unsafe {
        (
            (b as *const u32).read_volatile(),
            out_ptr.cast::<u32>().read_volatile(),
        )
    };
    crate::shadow::unregister(a, a as u64);
    crate::shadow::unregister(b, b as u64);
    assert_eq!(
        title, value,
        "the flight's write reached the page, seen at the other address"
    );
    if !tracked {
        crate::skipped_gpu_test("the second view's copy has no write tracking here");
        return true;
    }
    let taken = first && clean_at_the_ask;
    if !taken {
        return false;
    }
    match how {
        Shown::Settles => {
            assert_eq!(queued, 0, "settled: nothing queued");
            assert_eq!(read, value, "settled: the flight behind read the write");
            in_air == 1 && landed_here >= 1
        }
        Shown::Queued => {
            assert_eq!(
                read, value,
                "queued: the flight behind read the write the landing's refresh brought"
            );
            if in_air == 2 {
                assert_eq!(queued, 1, "queued once, at the start of the preparation");
                assert_eq!(landed_here, 0, "no landing by the preparing thread");
            }
            in_air == 2
        }
        Shown::Broken => {
            if in_air == 2 {
                assert_eq!(
                    read, stale,
                    "the negative control read the copy without the write"
                );
            }
            in_air == 2
        }
    }
}

/// [`shown_once`] in the best set's modes (`TARPON_FLIGHT_LEDGER=1`,
/// `TARPON_REFRESH_BEHIND=1`, `TARPON_COPY_SHOWN_SETTLE=1`,
/// `TARPON_MARKS_LAND_WAIT=1`), with `TARPON_PIPELAND=shown` or not.
fn shown(how: Shown) {
    let Some(host) = host() else {
        return;
    };
    let _mode = LedgerMode::new(Mode::On);
    let _wait = LandWaitMode::new(LandWait::On);
    let _refresh = RefreshBehindMode::new(true);
    let shown_prev = TEST_COPY_SHOWN.swap(2, Ordering::AcqRel);
    let settle_prev = TEST_COPY_SHOWN_SETTLE.swap(2, Ordering::AcqRel);
    let part = if how == Shown::Settles { 0 } else { 32 };
    let config_prev = crate::pipeland::TEST_CONFIG.swap(1 + part, Ordering::AcqRel);
    let broken_prev = TEST_SHOWN_BROKEN.swap(how == Shown::Broken, Ordering::AcqRel);
    assert!(
        needs_gpu_wait(host),
        "no GPU wait for a CPU-signalled fence here: the test proves nothing"
    );
    let mut round = 0;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        with_max_flights(4, || {
            until_taken(|| {
                round += 1;
                shown_once(host, how, round)
            })
        })
    }));
    TEST_SHOWN_BROKEN.store(broken_prev, Ordering::Release);
    crate::pipeland::TEST_CONFIG.store(config_prev, Ordering::Release);
    TEST_COPY_SHOWN_SETTLE.store(settle_prev, Ordering::Release);
    TEST_COPY_SHOWN.store(shown_prev, Ordering::Release);
    if let Err(e) = result {
        std::panic::resume_unwind(e);
    }
}

#[test]
fn pipeland2_shown_off_a_copy_showing_the_flights_write_settles() {
    shown(Shown::Settles);
}

#[test]
fn pipeland2_shown_a_copy_showing_the_flights_write_is_refreshed_by_its_landing() {
    shown(Shown::Queued);
}

#[test]
fn pipeland2_shown_negative_control_without_the_refresh_reads_stale() {
    shown(Shown::Broken);
}

#[test]
fn shown_untracked_free_decision_keeps_every_tracked_or_new_copy() {
    // Nothing tracked shows the pages and no copy came or went: nothing is pending.
    assert!(!shown_pending_decision(0, 7, 7));
    // A tracked copy's refresh is queued: pending, as before.
    assert!(shown_pending_decision(1, 7, 7));
    assert!(shown_pending_decision(3, 7, 9));
    // A copy made or dropped since the look could be passed by as clean: pending.
    assert!(shown_pending_decision(0, 7, 8));
}

#[test]
fn shown_untracked_free_changes_only_a_look_that_queued_no_copy() {
    let set = |queued: u64, generation: u64| {
        SHOWN_QUEUED.with(|c| *c.borrow_mut() = Some(Writes::default()));
        SHOWN_QUEUED_COPIES.with(|c| c.set(queued));
        SHOWN_QUEUED_GENERATION.with(|c| c.set(generation));
    };
    let now = crate::shadow::generation();
    for (switch, queued, generation, pending) in [
        (1u8, 0u64, now, true),  // off: any queued look is pending (as before)
        (2, 0, now, false),      // on, no tracked copy, no new copy
        (2, 2, now, true),       // on, two tracked copies queued
        (2, 0, now.wrapping_sub(1), true), // on, a copy made since the look
    ] {
        TEST_SHOWN_FREE.store(switch, Ordering::Release);
        set(queued, generation);
        assert_eq!(shown_pending(), pending, "switch {switch}, queued {queued}");
    }
    TEST_SHOWN_FREE.store(0, Ordering::Release);
    SHOWN_QUEUED.with(|c| c.borrow_mut().take());
    assert!(!shown_pending(), "no look queued: nothing pending");
}
