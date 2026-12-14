//! The holds that kept every flight of the game's frame from launching
//! behind the one in the air (n25-on, 6 flights a frame, none behind), one
//! test each and then the frame's pattern together: a flight marking
//! memory read in place behind one marking a host copy, a flight indexing a
//! heap owing first reads, a texture read back into title memory (the
//! ocean's maps), a flight cut over both host queues, and the host copy
//! declared by a list. Each flies behind the flight in the air with the
//! GPU wait for its landing: two in the air, no landing by a preparing
//! thread, the watchdog at zero, every value exactly as with the flights
//! landed first. Need the host GPU (Wine), as the other flight tests.

use super::marks_behind_tests::{
    LandWaitMode, heap_write, host_copy, in_place_pages, land_waits, marked_write, marks_counts,
};
use super::*;
use crate::host::overlap;

fn forced() -> u64 {
    overlap::counts()[overlap::Count::Forced as usize]
}

/// Whether the GPU wait for a landing is there (else the tests skip, or
/// fail with `MANGROVE_TEST_NO_SKIP`).
fn gpu_wait_here(host: &Host) -> bool {
    if overlap::gpu_wait_available(host) {
        return true;
    }
    assert!(
        std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
        "SKIPPED GPU TEST: no queue wait for a landing on the GPU"
    );
    false
}

/// Counts of flights launched behind the one in the air since the start.
fn behind_total() -> u64 {
    BLOCKED[Blocked::Behind as usize].load(Ordering::Relaxed)
}

/// `MANGROVE_TEXTURE_BACK_KNOWN` as given while it lives.
pub(super) struct BackKnown(u8);

impl BackKnown {
    pub(super) fn set(on: bool) -> Self {
        Self(TEST_TEXTURE_BACK_KNOWN.swap(if on { 2 } else { 1 }, Ordering::AcqRel))
    }
}

impl Drop for BackKnown {
    fn drop(&mut self) {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        if let Some(h) = host() {
            h.finish_flight_now();
        }
        TEST_TEXTURE_BACK_KNOWN.store(self.0, Ordering::Release);
    }
}

/// `MANGROVE_MARKS_LAND_TABLES`, `MANGROVE_SPLIT_LANDED_WAIT` as given while
/// it lives.
pub(super) struct Switches(u8, u8);

impl Switches {
    pub(super) fn set(tables: bool, split: bool) -> Self {
        Self(
            TEST_LAND_TABLES.swap(if tables { 2 } else { 1 }, Ordering::AcqRel),
            overlap::TEST_SPLIT_WAIT.swap(if split { 2 } else { 1 }, Ordering::AcqRel),
        )
    }
}

impl Drop for Switches {
    fn drop(&mut self) {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        if let Some(h) = host() {
            h.finish_flight_now();
        }
        TEST_LAND_TABLES.store(self.0, Ordering::Release);
        overlap::TEST_SPLIT_WAIT.store(self.1, Ordering::Release);
    }
}

/// N marks a host copy (a heap's own views reach it); N+1 marks memory read
/// in place only. Without the wait N+1 lands N first (a flight ahead not in
/// place); with it N+1 reaches no host copy and flies behind, whatever N
/// reaches.
fn host_copy_then_in_place_once(
    host: &Host,
    span: &Arc<crate::shadow::Shadow>,
    start: usize,
) -> bool {
    crate::resource::evict_unused();
    crate::shadow::copy_back_marks(&[], false);
    let (p, copy) = host_copy();
    let (a, b) = (p + 0x80, start + 0x2c0);
    let (counts, waits, preparing) = (marks_counts(), land_waits(), landed_by_preparing());
    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    host.execute_flight1(
        vec![heap_write(host, &copy, p, a, 0x1111_0001, false)],
        vec![],
    );
    let first = flights_in_air(host) == 1;
    assert!(crate::shadow::mark_written_for_test(&copy, a as u64));
    host.execute_flight1(vec![marked_write(host, span, b, 0x2222_0002)], vec![]);
    let in_air = flights_in_air(host);
    let after = (marks_counts(), land_waits());
    let landed_here = landed_by_preparing();
    let decided = in_air == 2
        && after.1[0] - waits[0] == 1
        && after.0[1 + NotBehind::Ahead as usize] - counts[1 + NotBehind::Ahead as usize] == 1;
    assert!(crate::shadow::mark_written_for_test(span, b as u64));
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: the flights have landed; valid memory.
    unsafe {
        assert_eq!(
            (a as *const u32).read_volatile(),
            0x1111_0001,
            "N went back"
        );
        assert_eq!((b as *const u32).read_volatile(), 0x2222_0002, "N+1 wrote");
    }
    assert!(
        crate::shadow::peek_marks().is_empty(),
        "the bitmap is empty after the takes"
    );
    assert_eq!(landed_here, preparing, "no landing by a preparing thread");
    drop(copy);
    first && decided
}

#[test]
fn an_in_place_flight_flies_behind_a_flight_reaching_a_host_copy() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    let _rules = KnownGuard::with_marks(&[], true, true);
    let _shown = CopyShownOff::new();
    let _wait = LandWaitMode::new(LandWait::On);
    if !gpu_wait_here(host) {
        return;
    }
    let Some((span, start)) = in_place_pages(host) else {
        eprintln!("in-place buffers take no mark bits here: skipped");
        return;
    };
    let before = forced();
    with_max_flights(4, || {
        until_taken(|| host_copy_then_in_place_once(host, &span, start))
    });
    assert_eq!(forced(), before, "the watchdog let go of a wait");
}

/// N indexes a heap (its programs read slots of it); N+1 indexes a heap that
/// owes a first read. Off the wait N+1 lands N (a landing could make the
/// view it reads); with it N+1 flies behind, as it runs after the landing.
fn owing_behind_once(
    host: &Host,
    span: &Arc<crate::shadow::Shadow>,
    start: usize,
    other: &Arc<crate::bindless::Viewed>,
    owing: &Arc<crate::bindless::Viewed>,
) -> bool {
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
    crate::resource::evict_unused();
    crate::shadow::copy_back_marks(&[], false);
    let (ahead, waits, preparing) = (ahead_counts(), land_waits(), landed_by_preparing());
    let (a, b) = (start + 0x300, start + 0x400);
    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    host.execute_flight1(vec![indexing(other, a, 0x3333_0003)], vec![]);
    let first = flights_in_air(host) == 1;
    host.execute_flight1(vec![indexing(owing, b, 0x4444_0004)], vec![]);
    let behind = flights_in_air(host) == 2;
    let owed = ahead_counts()[2 + Early::Owing as usize] - ahead[2 + Early::Owing as usize];
    let waited = land_waits()[8] - waits[8];
    let landed_here = landed_by_preparing();
    assert!(crate::shadow::mark_written_for_test(span, a as u64));
    assert!(crate::shadow::mark_written_for_test(span, b as u64));
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: the flights have landed; mapped memory.
    unsafe {
        assert_eq!((a as *const u32).read_volatile(), 0x3333_0003);
        assert_eq!((b as *const u32).read_volatile(), 0x4444_0004);
    }
    assert_eq!(landed_here, preparing, "no landing by a preparing thread");
    first && behind && owed == 0 && waited == 1
}

#[test]
fn a_flight_indexing_an_owing_heap_flies_behind_with_the_landing_wait() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    let _rules = KnownGuard::with_marks(&[], true, true);
    let _shown = CopyShownOff::new();
    let _wait = LandWaitMode::new(LandWait::On);
    if !gpu_wait_here(host) {
        return;
    }
    let Some((span, start)) = in_place_pages(host) else {
        eprintln!("in-place buffers take no mark bits here: skipped");
        return;
    };
    let owing = Arc::new(crate::bindless::Viewed::new(false));
    owing.owe(7);
    let other = Arc::new(crate::bindless::Viewed::new(false));
    let before = forced();
    with_max_flights(4, || {
        until_taken(|| owing_behind_once(host, &span, start, &other, &owing))
    });
    owing.owed_made(7);
    assert_eq!(forced(), before, "the watchdog let go of a wait");
}

/// The ocean's list reads a texture back into title memory at its landing; a
/// quiet flight behind it is prepared behind and launched with the flight
/// in the air when the read-back is a known write
/// (`MANGROVE_TEXTURE_BACK_KNOWN`), lands it first otherwise.
fn texture_back_once(host: &Host, known: bool) -> bool {
    crate::resource::evict_unused();
    let ocean = crate::texback::test_ocean(host);
    let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
    let preparing = landed_by_preparing();
    let unknown =
        BLOCKED[Blocked::Unknown as usize + Unknown::TextureBacks as usize].load(Ordering::Relaxed);
    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    host.execute_flight1(vec![ocean.list.clone()], vec![]);
    let first = flights_in_air(host) == 1;
    host.execute_flight1(vec![quiet_copy(host, 0x5555_0005, &out)], vec![]);
    let in_air = flights_in_air(host);
    let kept_off = BLOCKED[Blocked::Unknown as usize + Unknown::TextureBacks as usize]
        .load(Ordering::Relaxed)
        - unknown;
    let landed_here = landed_by_preparing();
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: the flights have landed; mapped memory.
    unsafe {
        assert_eq!(
            out_ptr.cast::<u32>().read_volatile(),
            0x5555_0005,
            "the second flight ran"
        );
    }
    assert!(
        ocean.backing[..64 * 64 * 4].iter().any(|&b| b != 0xCC),
        "the read-back landed in title memory"
    );
    if known {
        assert_eq!(landed_here, preparing, "no landing by a preparing thread");
        first && in_air == 2 && kept_off == 0
    } else {
        first && in_air == 1 && kept_off == 1
    }
}

#[test]
fn a_texture_read_back_is_a_known_write_and_flies_behind_with_it_on_only() {
    let Some(host) = host() else {
        return;
    };
    for known in [false, true] {
        let _mode = ModeGuard::with_prep_ranges();
        let _rules = KnownGuard::with_marks(&[], true, true);
        let _shown = CopyShownOff::new();
        let _back = BackKnown::set(known);
        with_max_flights(4, || until_taken(|| texture_back_once(host, known)));
    }
}

/// N marks a host copy; N+1 marks another, and is taken for a title compute
/// queue, so the flight is cut over both host queues. Without
/// `MANGROVE_SPLIT_LANDED_WAIT` it lands N first for being cut; with it the
/// host queue waits for the landing on the GPU ahead of both queues' work.
fn cut_behind_once(host: &Host, wait: bool) -> bool {
    crate::resource::evict_unused();
    crate::shadow::copy_back_marks(&[], false);
    let (p, copy) = host_copy();
    let (q, other) = host_copy();
    let (a, b) = (p + 0x80, q + 0x80);
    let (waits, preparing) = (overlap::counts(), landed_by_preparing());
    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    host.execute_flight1(
        vec![heap_write(host, &copy, p, a, 0x6666_0006, false)],
        vec![],
    );
    let first = flights_in_air(host) == 1;
    assert!(crate::shadow::mark_written_for_test(&copy, a as u64));
    let cut = heap_write(host, &other, q, b, 0x7777_0007, true);
    super::super::split::note_queue(&cut, true);
    host.execute_flight1(vec![cut.clone()], vec![]);
    super::super::split::note_queue(&cut, false);
    let in_air = flights_in_air(host);
    let after = overlap::counts();
    let landed_here = landed_by_preparing();
    let split = |c: overlap::Count| after[c as usize] - waits[c as usize];
    let decided = if wait {
        in_air == 2 && split(overlap::Count::SplitWaits) == 1
    } else {
        in_air == 1 && split(overlap::Count::SplitLanded) == 1
    };
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: the flights have landed; valid memory.
    unsafe {
        assert_eq!(
            (a as *const u32).read_volatile(),
            0x6666_0006,
            "first went back"
        );
        assert_eq!(
            (b as *const u32).read_volatile(),
            0x7777_0007,
            "second went back"
        );
    }
    assert!(
        crate::shadow::peek_marks().is_empty(),
        "the bitmap is empty after the takes"
    );
    if wait {
        assert_eq!(landed_here, preparing, "no landing by a preparing thread");
    }
    drop((copy, other));
    first && decided
}

#[test]
fn a_flight_cut_over_both_queues_waits_for_the_landing_on_the_gpu_with_the_switch() {
    let Some(host) = host() else {
        return;
    };
    if !crate::host::gpu_copies::async_queue() {
        assert!(
            std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
            "SKIPPED GPU TEST: MANGROVE_ASYNC_QUEUE is off"
        );
        return;
    }
    for wait in [false, true] {
        let _mode = ModeGuard::with_prep_ranges();
        let _rules = KnownGuard::with_marks(&[], true, true);
        let _shown = CopyShownOff::new();
        let _wait = LandWaitMode::new(LandWait::On);
        let _switches = Switches::set(false, wait);
        let _any = AnyMemory::on();
        if !gpu_wait_here(host) {
            return;
        }
        let before = forced();
        with_max_flights(4, || until_taken(|| cut_behind_once(host, wait)));
        assert_eq!(forced(), before, "the watchdog let go of a wait");
    }
}

/// [`split::TEST_ANY_MEMORY`] on while it lives.
pub(super) struct AnyMemory;

impl AnyMemory {
    pub(super) fn on() -> AnyMemory {
        super::super::split::TEST_ANY_MEMORY.store(true, Ordering::Release);
        AnyMemory
    }
}

impl Drop for AnyMemory {
    fn drop(&mut self) {
        super::super::split::TEST_ANY_MEMORY.store(false, Ordering::Release);
    }
}

/// The game's frame: six flights, the first three chained in the air at
/// once (a host copy written through a heap, memory read in place, a heap
/// owing first reads), the ocean's read-back, a flight cut over both queues
/// and a quiet one, each frame with its landings paused until all are
/// launched, then not paused for the next frame. Over many frames: flights
/// launched behind the one in the air, never a landing by a preparing
/// thread in a frame that flew, the watchdog at zero, every value back.
#[test]
fn the_frames_six_flights_fly_behind_and_never_hang() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    let _rules = KnownGuard::with_marks(&[], true, true);
    let _shown = CopyShownOff::new();
    let _wait = LandWaitMode::new(LandWait::On);
    let _back = BackKnown::set(true);
    let _switches = Switches::set(false, true);
    if !gpu_wait_here(host) {
        return;
    }
    let Some((span, start)) = in_place_pages(host) else {
        eprintln!("in-place buffers take no mark bits here: skipped");
        return;
    };
    let owing = Arc::new(crate::bindless::Viewed::new(false));
    owing.owe(9);
    let before = (forced(), behind_total());
    let mut flew = 0;
    with_max_flights(4, || {
        for frame in 0..30u32 {
            crate::resource::evict_unused();
            crate::shadow::copy_back_marks(&[], false);
            let (p, copy) = host_copy();
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let ocean = crate::texback::test_ocean(host);
            let preparing = landed_by_preparing();
            let (a, b, c) = (p + 0x80, start + 0x500, start + 0x600);
            let v = 0x1000_0000 + frame;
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
            host.execute_flight1(vec![marked_write(host, &span, b, v + 1)], vec![]);
            host.execute_flight1(vec![indexing(&owing, c, v + 2)], vec![]);
            host.execute_flight1(vec![ocean.list.clone()], vec![]);
            let in_air = flights_in_air(host);
            let landed_here = landed_by_preparing();
            // What the chain left in the air before the pause lifts.
            if one == 1 && in_air >= 2 {
                flew += 1;
                assert_eq!(
                    landed_here, preparing,
                    "frame {frame}: a preparing thread landed a flight"
                );
            }
            assert!(crate::shadow::mark_written_for_test(&span, b as u64));
            assert!(crate::shadow::mark_written_for_test(&span, c as u64));
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.execute_flight1(vec![quiet_copy(host, v + 3, &out)], vec![]);
            host.finish_flight_now();
            // SAFETY: the flights have landed; valid memory.
            unsafe {
                if one == 1 {
                    assert_eq!((a as *const u32).read_volatile(), v, "frame {frame}: copy");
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
                    out_ptr.cast::<u32>().read_volatile(),
                    v + 3,
                    "frame {frame}: quiet"
                );
            }
            drop((copy, ocean));
        }
    });
    owing.owed_made(9);
    assert_eq!(forced(), before.0, "the watchdog let go of a wait");
    assert!(
        behind_total() > before.1,
        "flights were launched behind the one in the air"
    );
    assert!(flew > 0, "some frames chained three flights in the air");
}

/// `MANGROVE_BIG_FLIGHT_STATS`: only flights of at least the threshold count,
/// by the reason that kept them off, with their preparation; game-sized
/// flights (65 segments) and a hundred thousand notes stay cheap.
#[test]
fn big_flight_stats_count_big_flights_by_reason() {
    let _ = big_flight_line(1.0);
    TEST_BIG.store(32, Ordering::Release);
    let us = std::time::Duration::from_micros;
    note_big(Blocked::Behind as usize, 3, us(500), us(0));
    note_big(
        Blocked::Unknown as usize + Unknown::TextureBacks as usize,
        65,
        us(40_000),
        us(10_000),
    );
    note_big(Blocked::Behind as usize, 65, us(2_000), us(0));
    let line = big_flight_line(2.0).expect("a line");
    assert!(
        line.contains("per frame 1.00, preparing 16.00 ms (of it 15.00 ms"),
        "{line}"
    );
    assert!(line.contains("behind one in the air 0.50"), "{line}");
    assert!(line.contains("texture read-backs 0.50"), "{line}");
    let started = std::time::Instant::now();
    for _ in 0..100_000 {
        note_big(Blocked::NoneInAir as usize, 65, us(30_000), us(1_000));
    }
    assert!(started.elapsed() < std::time::Duration::from_secs(1));
    let _ = big_flight_line(1.0);
    TEST_BIG.store(0, Ordering::Release);
}
