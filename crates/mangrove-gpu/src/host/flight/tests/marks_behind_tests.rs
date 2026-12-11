//! `MANGROVE_MARKS_BEHIND` and `MANGROVE_OWING_EXACT`: a marking flight
//! launched behind flights in the air whose marked writes, like its own,
//! reach memory read in place only. Each test runs with the switch off and
//! on where it can, and checks the same values both ways. Need the host
//! GPU (Wine), as the other flight tests.

use super::*;
use crate::host::overlap;

/// Eight pages of memory read in place through a host buffer of ours (the
/// title address is the buffer's own mapping), and the address of each
/// page's first byte. None where in-place copies take no mark bits.
pub(super) fn in_place_pages(host: &Host) -> Option<(Arc<crate::shadow::Shadow>, usize)> {
    let page = crate::watch::PAGE;
    let (buffer, data) = host.shared_buffer(8 * page as u64)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let span = crate::shadow::Shadow::new_in_place(
        crate::backend::TitleBuffer {
            buffer,
            cpu: data,
            offset: 0,
            gpu,
            residency: crate::host::HostResidency::default(),
        },
        data as u64,
        8 * page as u64,
    );
    assert!(span.is_aliased() && !span.has_widened());
    span.marked().then_some((span, data as usize))
}

/// A list writing `value` at `at` of `copy` on the GPU, declared as a
/// marked shader write there (its shaders mark the pages they write).
pub(super) fn marked_write(
    host: &Host,
    copy: &Arc<crate::shadow::Shadow>,
    at: usize,
    value: u32,
) -> Arc<HostList> {
    let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
    // SAFETY: mapped 64-byte upload buffer.
    unsafe { src_ptr.cast::<u32>().write_volatile(value) };
    let seg = Arc::new(host.new_list().expect("host list"));
    seg.note_marks();
    seg.copy_buffer(&copy.buffer, copy.offset(at as u64), &src, 0, 4);
    seg.keep(&src);
    copy.gpu_writes(&seg, at as u64, 4, true);
    seg.close();
    seg
}

/// A marking list copying the word at `at` of `copy` into `out`, and
/// writing `value` at `mine` of it (marked).
pub(super) fn marked_read(
    host: &Host,
    copy: &Arc<crate::shadow::Shadow>,
    at: usize,
    out: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    mine: usize,
    value: u32,
) -> Arc<HostList> {
    let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
    // SAFETY: mapped 64-byte upload buffer.
    unsafe { src_ptr.cast::<u32>().write_volatile(value) };
    let seg = Arc::new(host.new_list().expect("host list"));
    seg.note_marks();
    copy.refresh(&seg, at as u64, 64);
    seg.copy_buffer(out, 0, &copy.buffer, copy.offset(at as u64), 4);
    seg.copy_buffer(&copy.buffer, copy.offset(mine as u64), &src, 0, 4);
    seg.keep(&src);
    seg.keep(out);
    copy.gpu_writes(&seg, mine as u64, 4, true);
    seg.close();
    seg
}

pub(super) fn marks_counts() -> Vec<u64> {
    MARKS_BEHIND
        .iter()
        .map(|a| a.load(Ordering::Relaxed))
        .collect()
}

fn taken() -> Vec<usize> {
    crate::shadow::TAKEN_MARKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// N writes through a view into memory read in place and marks its page;
/// N+1, marking too, reads that word on the GPU and writes (and marks) a
/// page of its own. Off: N+1 lands N first. On: N+1 is launched behind N
/// (two in the air), N's landing peeks and N+1's takes. Both ways N+1 reads
/// what N wrote, each marked page is taken exactly once, and the bitmap is
/// empty afterwards.
fn n_then_reader_once(
    host: &Host,
    span: &Arc<crate::shadow::Shadow>,
    start: usize,
    on: bool,
) -> bool {
    let page = crate::watch::PAGE;
    crate::resource::evict_unused();
    let (a, b) = (start + page + 0x40, start + 3 * page + 0x40);
    let value = 0x6d61_726b + u32::from(on);
    let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
    // Marks left by anything before go now.
    crate::shadow::copy_back_marks(&[], false);
    let (counts, taken_before, ahead) = (marks_counts(), taken().len(), ahead_counts());

    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    host.execute_flight1(vec![marked_write(host, span, a, value)], vec![]);
    let first = flights_in_air(host) == 1;
    // Its shaders mark the page they wrote.
    assert!(crate::shadow::mark_written_for_test(span, a as u64));
    host.execute_flight1(
        vec![marked_read(host, span, a, &out, b, 0x0b0b_0b0b)],
        vec![],
    );
    let (in_air, after) = (flights_in_air(host), marks_counts());
    let decided = if on {
        in_air == 2 && after[0] - counts[0] == 1
    } else {
        in_air == 1
            && ahead_counts()[2 + Early::Marks as usize] - ahead[2 + Early::Marks as usize] == 1
    };
    assert!(crate::shadow::mark_written_for_test(span, b as u64));

    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    let landed = marks_counts();
    // SAFETY: the flights have landed; mapped memory.
    unsafe {
        assert_eq!(
            out_ptr.cast::<u32>().read_volatile(),
            value,
            "N+1 read what N wrote"
        );
        assert_eq!((a as *const u32).read_volatile(), value);
        assert_eq!((b as *const u32).read_volatile(), 0x0b0b_0b0b);
    }
    let pages = taken()[taken_before..].to_vec();
    let once = |p: usize| pages.iter().filter(|&&q| q == p & !(page - 1)).count() == 1;
    assert!(
        once(a) && once(b),
        "each marked page taken once: {pages:x?}"
    );
    assert!(
        crate::shadow::peek_marks().is_empty(),
        "the bitmap is empty after the take"
    );
    let peeks = landed[6] - counts[6];
    first && decided && (!on || peeks == 1)
}

#[test]
fn a_marking_flight_reads_what_the_one_ahead_wrote_and_marks_are_taken_once() {
    let Some(host) = host() else {
        return;
    };
    for on in [false, true] {
        let _mode = ModeGuard::with_prep_ranges();
        let _rules = KnownGuard::with_marks(&[], on, on);
        let _shown = CopyShownOff::new();
        let Some((span, start)) = in_place_pages(host) else {
            eprintln!("in-place buffers take no mark bits here: skipped");
            return;
        };
        with_max_flights(4, || {
            until_taken(|| n_then_reader_once(host, &span, start, on))
        });
    }
}

/// Which marked writes reach memory read in place only
/// ([`marks_in_place`]): a declared marked write into a host copy does not,
/// nor a list with programs using title memory; a list marking nothing
/// reaches nothing.
#[test]
fn marked_writes_into_host_copies_or_by_title_memory_programs_are_not_in_place() {
    let Some(host) = host() else {
        return;
    };
    let Some((span, start)) = in_place_pages(host) else {
        eprintln!("in-place buffers take no mark bits here: skipped");
        return;
    };
    let (p, copy) = host_copy();
    let in_place = marked_write(host, &span, start + 0x80, 1);
    assert_eq!(marks_in_place(std::slice::from_ref(&in_place), &[]), Ok(()));
    let into_copy = marked_write(host, &copy, p + 0x80, 2);
    assert_eq!(
        marks_in_place(&[in_place.clone(), into_copy.clone()], &[]),
        Err(NotBehind::HostCopy)
    );
    // Our view heap's page table is the memory tests' too.
    let _one = crate::memory::tests::gpu_test_lock();
    let memory = Arc::new(host.new_list().expect("host list"));
    memory.note_marks();
    let _map = crate::memory::bind(&memory, crate::memory::OURS).expect("a page table");
    memory.close();
    assert_eq!(memory.marks_in_place(), Err(NotBehind::TitleMemory));
    let plain = quiet_copy(host, 3, &host.mapped_buffer(64, true).expect("out").0);
    assert!(!plain.marks_writes());
    assert_eq!(
        marks_in_place(&[plain.clone(), memory.clone()], &[]),
        Err(NotBehind::TitleMemory),
        "a list marking nothing reaches nothing, a marking one's title memory counts"
    );
    for list in [in_place, into_copy, memory, plain] {
        list.reset();
    }
}

/// A page of write-tracked memory registered as a title buffer, and its
/// host copy (not memory read in place), taken. Never released, as the
/// other flight tests' title memory.
pub(super) fn host_copy() -> (usize, Arc<crate::shadow::Shadow>) {
    let page = crate::watch::PAGE;
    let p = crate::watch::tests::pool(1);
    crate::shadow::register(p, p as u64, page as u64);
    let copy = crate::shadow::find(p as u64, page as u64).expect("a host copy");
    assert!(!copy.is_aliased());
    // Taken: a page the title wrote since would keep the title's bytes.
    copy.update(p, page);
    (p, copy)
}

/// A flight in the air whose marked writes reach a host copy keeps a
/// marking flight whose writes are in place from flying behind it.
#[test]
fn a_flight_ahead_marking_a_host_copy_still_lands_first() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    let _rules = KnownGuard::with_marks(&[], true, true);
    let _shown = CopyShownOff::new();
    let Some((span, start)) = in_place_pages(host) else {
        eprintln!("in-place buffers take no mark bits here: skipped");
        return;
    };
    let page = crate::watch::PAGE;
    with_max_flights(4, || {
        until_taken(|| {
            crate::resource::evict_unused();
            let (p, copy) = host_copy();
            let counts = marks_counts();
            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(vec![marked_write(host, &copy, p + 0x80, 2)], vec![]);
            let first = flights_in_air(host) == 1;
            // Its shaders mark the page they wrote: the take copies it back.
            assert!(crate::shadow::mark_written_for_test(
                &copy,
                (p + 0x80) as u64
            ));
            host.execute_flight1(vec![marked_write(host, &span, start + 2 * page, 3)], vec![]);
            let ahead = flights_in_air(host) == 1
                && marks_counts()[1 + NotBehind::Ahead as usize]
                    - counts[1 + NotBehind::Ahead as usize]
                    == 1;
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            // SAFETY: the flights have landed; valid memory.
            unsafe {
                assert_eq!(
                    ((p + 0x80) as *const u32).read_volatile(),
                    2,
                    "the host copy's write went back"
                );
                assert_eq!(((start + 2 * page) as *const u32).read_volatile(), 3);
            }
            drop(copy);
            first && ahead
        })
    });
}

/// A slot left null since the read marks were last taken keeps a marking
/// flight from flying behind: the take after both would clear the later
/// one's read of it.
#[test]
fn a_slot_left_null_since_the_last_take_lands_the_flight_ahead() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    let _rules = KnownGuard::with_marks(&[], true, true);
    let _shown = CopyShownOff::new();
    let Some((span, start)) = in_place_pages(host) else {
        eprintln!("in-place buffers take no mark bits here: skipped");
        return;
    };
    with_max_flights(4, || {
        until_taken(|| {
            crate::resource::evict_unused();
            // The bitmap read marks go to, which the takes clear them in.
            assert!(crate::shadow::view_writes(false).is_some());
            let counts = marks_counts();
            TEST_PAUSE_LANDING.store(true, Ordering::Release);
            host.execute_flight1(vec![marked_write(host, &span, start + 0x100, 1)], vec![]);
            let first = flights_in_air(host) == 1;
            crate::shadow::forget_read(mangrove_shader::emit::HEAP_VIEWS - 1);
            host.execute_flight1(vec![marked_write(host, &span, start + 0x200, 2)], vec![]);
            let kept = flights_in_air(host) == 1
                && marks_counts()[1 + NotBehind::Forgets as usize]
                    - counts[1 + NotBehind::Forgets as usize]
                    == 1;
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            assert!(!crate::shadow::forgets_pending(), "the take drained it");
            first && kept
        })
    });
}

/// [`owing_blocks`]' truth table.
#[test]
fn a_heap_owing_first_reads_holds_back_only_what_a_landing_ahead_could_make() {
    // Indexing no owing heap: never held back.
    for ahead in [false, true] {
        for exact in [false, true] {
            assert!(!owing_blocks(false, ahead, exact));
        }
    }
    // Without the exact rule: always held back.
    assert!(owing_blocks(true, false, false) && owing_blocks(true, true, false));
    // With it: only behind a flight (or an untaken peek) marking heap reads.
    assert!(!owing_blocks(true, false, true));
    assert!(owing_blocks(true, true, true));
}

/// N, marking, indexes a heap (its programs read slots of it through the
/// heap); N+1, marking, indexes a heap that owes a first read. With
/// `MANGROVE_OWING_EXACT` N+1 lands N first (N's take could make the view
/// N+1 reads); behind a flight indexing no heap it flies, and with the
/// coarse rule (`MANGROVE_OWING_EXACT=0`) it never does.
#[test]
fn a_flight_indexing_an_owing_heap_flies_behind_only_flights_marking_no_heap_reads() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    let Some((span, start)) = in_place_pages(host) else {
        eprintln!("in-place buffers take no mark bits here: skipped");
        return;
    };
    let indexing = |heap: &Arc<crate::bindless::Viewed>, at: usize| {
        let seg = Arc::new(host.new_list().expect("host list"));
        seg.note_marks();
        seg.defer_heap(heap);
        let (src, _) = host.upload_buffer(64).expect("upload buffer");
        seg.copy_buffer(&span.buffer, span.offset(at as u64), &src, 0, 4);
        seg.keep(&src);
        span.gpu_writes(&seg, at as u64, 4, true);
        seg.close();
        seg
    };
    let owing = Arc::new(crate::bindless::Viewed::new(false));
    owing.owe(7);
    let other = Arc::new(crate::bindless::Viewed::new(false));
    // (exact rule, N indexes a heap) -> N+1 flies behind
    for (exact, n_indexes, flies) in [
        (true, true, false),
        (true, false, true),
        (false, false, false),
    ] {
        let _rules = KnownGuard::with_marks(&[], true, exact);
        let _shown = CopyShownOff::new();
        with_max_flights(4, || {
            until_taken(|| {
                crate::resource::evict_unused();
                crate::shadow::copy_back_marks(&[], false);
                let ahead = ahead_counts();
                TEST_PAUSE_LANDING.store(true, Ordering::Release);
                let n = if n_indexes {
                    indexing(&other, start + 0x300)
                } else {
                    marked_write(host, &span, start + 0x300, 1)
                };
                host.execute_flight1(vec![n], vec![]);
                let first = flights_in_air(host) == 1;
                host.execute_flight1(vec![indexing(&owing, start + 0x400)], vec![]);
                let behind = flights_in_air(host) == 2;
                let owed =
                    ahead_counts()[2 + Early::Owing as usize] - ahead[2 + Early::Owing as usize];
                TEST_PAUSE_LANDING.store(false, Ordering::Release);
                host.finish_flight_now();
                first && behind == flies && owed == u64::from(!flies)
            })
        });
    }
    owing.owed_made(7);
    assert!(!owing.owes_any());
}

/// `MANGROVE_MARKS_LAND_WAIT`: the switch's modes for a test, with
/// `MANGROVE_FLIGHTS_OVERLAP=1` (the GPU wait for a landing), put back when
/// dropped.
pub(super) struct LandWaitMode {
    prev: u8,
    overlap_prev: u8,
    reads_prev: u8,
}

impl LandWaitMode {
    pub(super) fn new(mode: LandWait) -> Self {
        let overlap_prev = overlap::TEST_MODE.swap(1 + overlap::Mode::On as u8, Ordering::AcqRel);
        // As the game runs: host steps with a declared footprint do not
        // land the flight in the air.
        let reads_prev = super::super::cpu_reads::TEST_MODE.swap(
            1 + super::super::cpu_reads::Mode::On as u8,
            Ordering::AcqRel,
        );
        Self {
            prev: TEST_LAND_WAIT.swap(1 + mode as u8, Ordering::AcqRel),
            overlap_prev,
            reads_prev,
        }
    }
}

impl Drop for LandWaitMode {
    fn drop(&mut self) {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        if let Some(h) = host() {
            h.finish_flight_now();
        }
        TEST_LAND_WAIT.store(self.prev, Ordering::Release);
        super::super::cpu_reads::TEST_MODE.store(self.reads_prev, Ordering::Release);
        overlap::TEST_MODE.store(self.overlap_prev, Ordering::Release);
    }
}

/// A list whose shaders write `value` at `at` of host copy `copy`
/// (`start`: its first address, one page) through a heap's own unordered view
/// of it, which no list declares: it marks the page, and the copy is what
/// the heap's views reach.
pub(super) fn heap_write(
    host: &Host,
    copy: &Arc<crate::shadow::Shadow>,
    start: usize,
    at: usize,
    value: u32,
    marks_on_gpu: bool,
) -> Arc<HostList> {
    let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
    // SAFETY: mapped 64-byte upload buffer.
    unsafe { src_ptr.cast::<u32>().write_volatile(value) };
    let viewed = Arc::new(crate::bindless::Viewed::default());
    viewed.set_buffer_slot(
        0,
        Some((copy, start as u64, crate::watch::PAGE as u64, true)),
    );
    let seg = Arc::new(host.new_list().expect("host list"));
    seg.note_marks();
    seg.note_unknown_gpu_write();
    seg.defer_heap(&viewed);
    seg.copy_buffer(&copy.buffer, copy.offset(at as u64), &src, 0, 4);
    seg.keep(&src);
    // The shaders' own mark, set when the list runs, as a real one is.
    if marks_on_gpu {
        assert!(crate::shadow::mark_written_on_gpu_for_test(
            host, &seg, copy, at as u64
        ));
    }
    seg.close();
    seg
}

pub(super) fn land_waits() -> Vec<u64> {
    LAND_WAITS
        .iter()
        .map(|a| a.load(Ordering::Relaxed))
        .collect()
}

/// Two flights, each marking a host copy of its own (`same`: the same one):
/// the second is launched behind the first with the wait for its landing
/// when the copies differ (two in the air), lands the first where they are
/// the same. Both ways every marked page goes back once, with its value.
fn two_host_copies_once(host: &Host, same: bool, pause: bool) -> bool {
    crate::resource::evict_unused();
    let (p, copy) = host_copy();
    let (q, other) = if same { (p, copy.clone()) } else { host_copy() };
    let (a, b) = (p + 0x80, q + if same { 0x4000 } else { 0x80 });
    crate::shadow::copy_back_marks(&[], false);
    let (counts, waits) = (marks_counts(), land_waits());
    TEST_PAUSE_LANDING.store(pause, Ordering::Release);
    host.execute_flight1(
        vec![heap_write(host, &copy, p, a, 0x1111_0001, false)],
        vec![],
    );
    let first = flights_in_air(host) == 1;
    assert!(crate::shadow::mark_written_for_test(&copy, a as u64));
    host.execute_flight1(
        vec![heap_write(host, &other, q, b, 0x2222_0002, !same)],
        vec![],
    );
    let in_air = flights_in_air(host);
    let after = land_waits();
    let decided = if same {
        in_air == 1 && after[4] - waits[4] == 1
    } else {
        in_air == 2 && after[0] - waits[0] == 1
    };
    if same {
        assert!(crate::shadow::mark_written_for_test(&other, b as u64));
    }
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: the flights have landed; valid memory.
    unsafe {
        assert_eq!(
            (a as *const u32).read_volatile(),
            0x1111_0001,
            "first went back"
        );
        assert_eq!(
            (b as *const u32).read_volatile(),
            0x2222_0002,
            "second went back"
        );
    }
    assert!(
        crate::shadow::peek_marks().is_empty(),
        "the bitmap is empty after the takes"
    );
    // Nothing peeked: the second flight cannot run before the landing.
    assert_eq!(marks_counts()[6], counts[6], "no landing peeked");
    drop((copy, other));
    first && decided
}

#[test]
fn land_wait_launches_a_flight_marking_other_host_copies_behind_with_the_landing_wait() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    let _rules = KnownGuard::with_marks(&[], true, true);
    let _shown = CopyShownOff::new();
    let _wait = LandWaitMode::new(LandWait::On);
    if !overlap::gpu_wait_available(host) {
        assert!(
            std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
            "SKIPPED GPU TEST: no queue wait for a landing on the GPU"
        );
        return;
    }
    with_max_flights(4, || {
        until_taken(|| two_host_copies_once(host, false, true))
    });
}

#[test]
fn land_wait_lands_the_flight_ahead_where_the_host_copies_are_the_same() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    let _rules = KnownGuard::with_marks(&[], true, true);
    let _shown = CopyShownOff::new();
    let _wait = LandWaitMode::new(LandWait::On);
    if !overlap::gpu_wait_available(host) {
        return;
    }
    with_max_flights(4, || until_taken(|| two_host_copies_once(host, true, true)));
}

#[test]
fn land_wait_off_and_check_land_the_flight_ahead_for_host_copies() {
    let Some(host) = host() else {
        return;
    };
    for mode in [LandWait::Off, LandWait::Check] {
        let _mode = ModeGuard::with_prep_ranges();
        let _rules = KnownGuard::with_marks(&[], true, true);
        let _shown = CopyShownOff::new();
        let _wait = LandWaitMode::new(mode);
        with_max_flights(4, || {
            until_taken(|| {
                crate::resource::evict_unused();
                let (p, copy) = host_copy();
                let (q, other) = host_copy();
                let counts = marks_counts();
                TEST_PAUSE_LANDING.store(true, Ordering::Release);
                host.execute_flight1(vec![heap_write(host, &copy, p, p + 0x80, 1, false)], vec![]);
                let first = flights_in_air(host) == 1;
                assert!(crate::shadow::mark_written_for_test(
                    &copy,
                    (p + 0x80) as u64
                ));
                host.execute_flight1(
                    vec![heap_write(host, &other, q, q + 0x80, 2, false)],
                    vec![],
                );
                let landed = flights_in_air(host) == 1
                    && marks_counts()[1 + NotBehind::HostCopy as usize]
                        - counts[1 + NotBehind::HostCopy as usize]
                        == 1;
                assert!(crate::shadow::mark_written_for_test(
                    &other,
                    (q + 0x80) as u64
                ));
                TEST_PAUSE_LANDING.store(false, Ordering::Release);
                host.finish_flight_now();
                drop((copy, other));
                first && landed
            })
        });
    }
}

/// Many pairs of flights over host copies of their own, the landings not
/// paused: no hang, the watchdog stays at zero, every value goes back.
#[test]
fn land_wait_pairs_never_hang_and_every_marked_page_goes_back() {
    let Some(host) = host() else {
        return;
    };
    if !crate::needs_metal("land-wait pairs: unconfirmed on the software adapter") {
        return;
    }
    let _mode = ModeGuard::with_prep_ranges();
    let _rules = KnownGuard::with_marks(&[], true, true);
    let _shown = CopyShownOff::new();
    let _wait = LandWaitMode::new(LandWait::On);
    if !overlap::gpu_wait_available(host) {
        return;
    }
    let forced = || overlap::counts()[overlap::Count::Forced as usize];
    let before = (forced(), land_waits()[0]);
    with_max_flights(4, || {
        let mut taken = 0;
        for _ in 0..60 {
            if two_host_copies_once(host, false, false) {
                taken += 1;
            }
        }
        assert!(taken > 0, "some pairs flew behind");
    });
    assert_eq!(forced(), before.0, "the watchdog let go of a wait");
    assert!(land_waits()[0] > before.1);
}
