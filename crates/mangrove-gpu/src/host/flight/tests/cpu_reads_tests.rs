//! `MANGROVE_CPU_READS_BEHIND` (`super::super::cpu_reads`): a flight behind
//! one in the air whose landing writes the memory it reads on the CPU
//! (a fill of upload memory, a host step). Off and with `check` the
//! preparation lands the flight first; with `1` a fill is queued on it and
//! run by its landing, a host step of declared footprint does not land it,
//! and the new flight waits on the GPU for that landing: two in the air,
//! and the GPU reads what the landing wrote, never the bytes from before.
//! Need the host GPU (Wine), as the other flight tests.

use super::*;
use crate::host::flight::cpu_reads::{Mode, TEST_MODE, Touch};
use crate::host::overlap;

/// The test's modes: Flight-1 with `MANGROVE_PREP_AHEAD=ranges`,
/// `MANGROVE_BOTTOM_OF_PIPE_KNOWN`, `MANGROVE_FLIGHTS_OVERLAP=1` (so the
/// flight in the air is known and a flight behind it may wait for its
/// landing on the GPU) and the mode under test. Lands everything and puts
/// the modes back when dropped.
struct ReadsMode {
    prev: u8,
    overlap_prev: u8,
    _known: KnownGuard,
    _mode: ModeGuard,
}

impl ReadsMode {
    fn new(mode: Mode) -> ReadsMode {
        let guard = ModeGuard::with_prep_ranges();
        let known = KnownGuard::set(&[Known::BottomOfPipe]);
        let overlap_prev = overlap::TEST_MODE.swap(1 + overlap::Mode::On as u8, Ordering::AcqRel);
        let prev = TEST_MODE.swap(1 + mode as u8, Ordering::AcqRel);
        ReadsMode {
            prev,
            overlap_prev,
            _known: known,
            _mode: guard,
        }
    }
}

impl Drop for ReadsMode {
    fn drop(&mut self) {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        if let Some(h) = host() {
            h.finish_flight_now();
        }
        TEST_MODE.store(self.prev, Ordering::Release);
        overlap::TEST_MODE.store(self.overlap_prev, Ordering::Release);
    }
}

/// A page of memory read in place, as the overlap tests make one.
pub(super) fn in_place_page(host: &Host) -> Option<(Arc<crate::shadow::Shadow>, usize)> {
    let page = crate::watch::PAGE;
    let (buffer, data) = host.shared_buffer(page as u64)?;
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
        page as u64,
    );
    assert!(span.is_aliased());
    crate::shadow::register_aliased(span.clone());
    Some((span, data as usize))
}

/// The first word of a mapped buffer.
pub(super) fn word(ptr: *mut u8) -> u32 {
    // SAFETY: a mapped buffer of at least 4 bytes, alive for the test.
    unsafe { ptr.cast::<u32>().read_volatile() }
}

/// Waits up to `limit` for `done`.
pub(super) fn until(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while !done() {
        if start.elapsed() > limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// What the flight behind (B) does on the CPU while it is prepared.
#[derive(Clone, Copy, Debug)]
pub(super) enum Reads {
    /// A fill of the word the flight in the air writes, into upload
    /// memory its GPU work copies out.
    Fill,
    /// A host step of the declared footprint, and a GPU copy of a word
    /// the landing writes in place.
    Host(Touch),
}

/// A writes `value` bottom-of-pipe into a page read in place, its landing
/// paused; B reads on the CPU as `reads` says, then copies a word out on
/// the GPU. Returns whether the flights were as the decision under test
/// wants (false: another thread landed A first, try again). What B's GPU
/// read is checked every time.
pub(super) fn once(host: &Host, mode: Mode, reads: Reads) -> bool {
    crate::resource::evict_unused();
    let Some((span, page)) = in_place_page(host) else {
        return true;
    };
    let at = page + 0x40;
    // SAFETY: the page is ours, mapped; the word is the title's before.
    unsafe { (at as *mut u32).write_volatile(0x0BAD_0BAD) };
    let value = 0x5A5A_1000 + mode as u32;
    let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
    let (scratch, scratch_ptr) = host.mapped_buffer(64, true).expect("scratch");
    // SAFETY: our mapped buffer.
    unsafe { scratch_ptr.cast::<u32>().write_volatile(0xDEAD_BEEF) };
    let ran = Arc::new(AtomicBool::new(false));

    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    let a = Arc::new(host.new_list().expect("a list"));
    a.defer_write(at as *mut u8, Written::Value(u64::from(value)), 4);
    a.close();
    host.execute_flight1(vec![a.clone()], vec![]);
    let first = flights_in_air(host) == 1;

    let b = Arc::new(host.new_list().expect("b list"));
    match reads {
        Reads::Fill => {
            b.defer_fill(scratch_ptr, at as *const u8, 4);
            b.copy_buffer(&out, 0, &scratch, 0, 4);
            b.keep(&scratch);
        }
        Reads::Host(touch) => {
            let ran = ran.clone();
            b.defer_host_touching(touch, move || ran.store(true, Ordering::Release));
            b.copy_buffer(&out, 0, &span.buffer, span.offset(at as u64), 4);
            b.keep(&span.buffer);
        }
    }
    b.keep(&out);
    b.close();
    host.execute_flight1(vec![b], vec![]);
    let in_air = flights_in_air(host);
    // Queued reads wait for the landing; a read that lands the flight first
    // has run by now.
    let queued_expected = mode == Mode::On
        && match reads {
            Reads::Fill => true,
            Reads::Host(Touch::Nothing) => true,
            Reads::Host(_) => false,
        };
    let taken = first && in_air == if queued_expected { 2 } else { 1 };
    if taken && queued_expected {
        // A ran on the GPU; its landing is paused: B waits for it on the
        // GPU and nothing it reads was written yet.
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(
            word(out_ptr),
            0,
            "the flight behind ran before the landing ({reads:?})"
        );
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        assert!(
            until(Duration::from_secs(5), || !host.has_in_flight()),
            "the finisher landed both"
        );
    } else {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
    }
    if taken {
        assert_eq!(
            word(out_ptr),
            value,
            "the GPU read what the landing wrote ({mode:?}, {reads:?})"
        );
        if let Reads::Host(_) = reads {
            assert!(ran.load(Ordering::Acquire), "the host step ran");
        }
    }
    crate::shadow::unregister_aliased(span.range().0);
    a.reset();
    taken
}

/// With the host's queue wait for a landing on the GPU (else skipped, or
/// failing where `MANGROVE_TEST_NO_SKIP` is set).
pub(super) fn needs_gpu_wait(host: &Host) -> bool {
    if overlap::gpu_wait_available(host) {
        return true;
    }
    assert!(
        std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
        "SKIPPED GPU TEST: no queue wait for a landing on the GPU"
    );
    eprintln!("SKIPPED GPU TEST: no queue wait for a landing on the GPU");
    false
}

#[test]
fn off_a_fill_lands_the_flight_in_the_air_first() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ReadsMode::new(Mode::Off);
    if needs_gpu_wait(host) {
        until_taken(|| once(host, Mode::Off, Reads::Fill));
    }
}

#[test]
fn check_a_fill_still_lands_the_flight_first_and_is_counted() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ReadsMode::new(Mode::Check);
    if needs_gpu_wait(host) {
        until_taken(|| once(host, Mode::Check, Reads::Fill));
    }
}

#[test]
fn on_a_fill_runs_at_the_landing_and_the_flight_behind_waits_for_it_on_the_gpu() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ReadsMode::new(Mode::On);
    if needs_gpu_wait(host) {
        until_taken(|| once(host, Mode::On, Reads::Fill));
    }
}

#[test]
fn on_a_host_step_touching_nothing_does_not_land_the_flight_in_the_air() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ReadsMode::new(Mode::On);
    if needs_gpu_wait(host) {
        until_taken(|| once(host, Mode::On, Reads::Host(Touch::Nothing)));
    }
}

#[test]
fn on_a_host_step_of_unknown_footprint_lands_the_flight_first() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ReadsMode::new(Mode::On);
    if needs_gpu_wait(host) {
        until_taken(|| once(host, Mode::On, Reads::Host(Touch::Unknown)));
    }
}

#[test]
fn off_a_host_step_touching_nothing_still_lands_the_flight_first() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ReadsMode::new(Mode::Off);
    if needs_gpu_wait(host) {
        until_taken(|| once(host, Mode::Off, Reads::Host(Touch::Nothing)));
    }
}
