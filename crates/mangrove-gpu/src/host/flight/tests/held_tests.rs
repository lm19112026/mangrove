//! Held launches (`MANGROVE_LAUNCH_HELD=1`, `super::super::held`): a flight
//! whose shaders mark their writes, prepared behind a flight in the air, is
//! launched held behind it instead of landing it first. These tests check
//! that the held flight does not run on the GPU before the flight ahead has
//! landed, that whichever thread lands that flight releases it (the flight
//! finisher, or the submitting thread), that a hold our D3D12 refuses waits
//! for the release on `mangrove-launch`, that a second marking flight behind
//! a held one lands both first (one hold at a time), and that the same
//! submissions with the switch off give the same results. They need our
//! D3D12 (`tools/macos/test-metal.sh`); elsewhere they skip.
use super::*;
use crate::host::held::{Count, TEST_LAUNCH_HELD, counts};

/// The test's modes: Flight-1 with `MANGROVE_PREP_AHEAD`, flights launched on
/// `mangrove-launch`, held launches `on` or off. Lands everything and puts
/// the modes back when dropped.
struct HeldMode {
    prev_async: u8,
    prev_held: u8,
    _mode: ModeGuard,
}

impl HeldMode {
    /// `None` where held launches cannot be on here (not our D3D12).
    fn new(on: bool) -> Option<HeldMode> {
        let mode = ModeGuard::with_prep_ahead(true, false, true);
        let prev_async = TEST_ASYNC_LAUNCH.swap(2, Ordering::AcqRel);
        let prev_held = TEST_LAUNCH_HELD.swap(if on { 2 } else { 1 }, Ordering::AcqRel);
        let held = HeldMode {
            prev_async,
            prev_held,
            _mode: mode,
        };
        (!on || crate::host::held::launch_held_enabled()).then_some(held)
    }
}

impl Drop for HeldMode {
    fn drop(&mut self) {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        if let Some(h) = host() {
            h.finish_flight_now();
        }
        wait_all_launched();
        TEST_REFUSE_HOLD.store(false, Ordering::Release);
        TEST_RELEASE_DELAY_US.store(0, Ordering::Release);
        TEST_ASYNC_LAUNCH.store(self.prev_async, Ordering::Release);
        TEST_LAUNCH_HELD.store(self.prev_held, Ordering::Release);
    }
}

/// Fails where `MANGROVE_TEST_NO_SKIP` asks that nothing be skipped.
fn skipped(why: &str) {
    assert!(
        std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
        "SKIPPED GPU TEST: {why}"
    );
    eprintln!("SKIPPED GPU TEST: {why}");
}

/// The first word of a mapped buffer.
fn word(ptr: *mut u8) -> u32 {
    // SAFETY: a mapped buffer of at least 4 bytes, alive for the test.
    unsafe { ptr.cast::<u32>().read_volatile() }
}

/// Waits up to `limit` for `done`.
fn until(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while !done() {
        if start.elapsed() > limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// Who lands the flight ahead of the held one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lander {
    /// `mangrove-flight`, the submitting thread idle.
    Finisher,
    /// The submitting thread (`finish_flight_now`).
    Worker,
}

/// The differences of the held-launch counts and of the landings before a
/// launch for `why` since `held` and `ahead` (`counts`, `ahead_counts`).
fn since(held: [u64; 6], ahead: [u64; AHEAD_SLOTS], why: Early) -> ([u64; 6], u64) {
    let (h, a) = (counts(), ahead_counts());
    let early = 2 + why as usize;
    (
        std::array::from_fn(|i| h[i] - held[i]),
        a[early] - ahead[early],
    )
}

/// A quiet flight in the air, its landing paused, and a marking one behind
/// it writing `0x2222_0002`: launched held (or, with held launches off or
/// refused, as the modes say), it does not run while the first's GPU work
/// is done and its landing waits. Then `lander` lands the first, and both
/// words are the flights'. False where another thread landed the first
/// before the second's launch (the decision under test not taken).
fn held_once(host: &Host, lander: Lander, held_on: bool, refused: bool) -> bool {
    // The frame's eviction pass is done: it would land the flight first.
    crate::resource::evict_unused();
    let (out1, out1_ptr) = host.mapped_buffer(64, true).expect("out1");
    let (out2, out2_ptr) = host.mapped_buffer(64, true).expect("out2");
    let (held_before, ahead_before) = (counts(), ahead_counts());

    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    host.execute_flight1(vec![quiet_copy(host, 0x1111_0001, &out1)], vec![]);
    let seg2 = quiet_copy(host, 0x2222_0002, &out2);
    seg2.note_unknown_gpu_write();
    assert!(seg2.marks_writes());
    host.execute_flight1(vec![seg2], vec![]);
    let (held, marks) = since(held_before, ahead_before, Early::Marks);
    let taken = if held_on {
        held[Count::Held as usize] == 1
    } else {
        marks == 1
    };
    if !taken {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
        return false;
    }
    if held_on {
        assert_eq!(
            marks, 0,
            "held: the flight ahead was not landed for the marks"
        );
        assert_eq!(flights_in_air(host), 2, "both in the air");
        // `mangrove-launch` begins the hold (or is refused) on its own time.
        if refused {
            assert!(
                until(Duration::from_secs(5), || {
                    since(held_before, ahead_before, Early::Marks).0[Count::Refused as usize] == 1
                }),
                "our D3D12 refused the hold"
            );
        } else {
            assert!(
                until(Duration::from_secs(5), || !crate::host::held::available()),
                "our D3D12 holds while it is held"
            );
            assert_eq!(held[Count::Refused as usize], 0);
        }
        // The first ran on the GPU; the held one did not, its landing
        // paused.
        assert!(
            until(Duration::from_secs(5), || word(out1_ptr) == 0x1111_0001),
            "the flight ahead ran"
        );
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(
            word(out2_ptr),
            0,
            "the held flight did not run before the flight ahead landed"
        );
    } else {
        assert_eq!(held[Count::Held as usize], 0, "off: nothing held");
        assert_eq!(
            flights_in_air(host),
            1,
            "off: the first landed before the second's launch"
        );
    }

    match lander {
        Lander::Finisher => {
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            assert!(
                until(Duration::from_secs(5), || !host.has_in_flight()),
                "the flight finisher landed both"
            );
        }
        Lander::Worker => {
            host.finish_flight_now();
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
        }
    }
    assert_eq!(word(out1_ptr), 0x1111_0001);
    assert_eq!(word(out2_ptr), 0x2222_0002);
    if held_on {
        let (held, _) = since(held_before, ahead_before, Early::Marks);
        let (by, other) = match lander {
            Lander::Finisher => (Count::ByFinisher, Count::ByWorker),
            Lander::Worker => (Count::ByWorker, Count::ByFinisher),
        };
        assert_eq!(
            (held[by as usize], held[other as usize]),
            (1, 0),
            "released once, by the thread that landed the flight ahead"
        );
        assert_eq!(
            held[Count::TimedOut as usize],
            0,
            "released by us, not the watchdog"
        );
        assert!(crate::host::held::available(), "nothing held now");
    }
    taken
}

#[test]
fn a_held_launch_runs_only_after_the_flight_ahead_landed_released_by_the_finisher() {
    let Some(host) = host() else {
        return;
    };
    let Some(_mode) = HeldMode::new(true) else {
        return skipped("held launches need our D3D12");
    };
    until_taken(|| held_once(host, Lander::Finisher, true, false));
}

#[test]
fn a_held_launch_is_released_by_the_submitting_thread_landing_the_flight_ahead() {
    let Some(host) = host() else {
        return;
    };
    let Some(_mode) = HeldMode::new(true) else {
        return skipped("held launches need our D3D12");
    };
    // The release waits a while: nothing of the held flight runs meanwhile
    // (its word is checked after both landed, its order by the fences).
    TEST_RELEASE_DELAY_US.store(20_000, Ordering::Release);
    until_taken(|| held_once(host, Lander::Worker, true, false));
}

#[test]
fn a_refused_hold_waits_for_the_release_on_mangrove_launch() {
    let Some(host) = host() else {
        return;
    };
    let Some(_mode) = HeldMode::new(true) else {
        return skipped("held launches need our D3D12");
    };
    TEST_REFUSE_HOLD.store(true, Ordering::Release);
    until_taken(|| held_once(host, Lander::Finisher, true, true));
}

#[test]
fn with_held_launches_off_the_flight_ahead_lands_first_and_the_words_are_the_same() {
    let Some(host) = host() else {
        return;
    };
    let _mode = HeldMode::new(false).expect("off works everywhere");
    until_taken(|| held_once(host, Lander::Worker, false, false));
}

/// A flight behind a held one lands the flights ahead first (a held flight
/// marks its writes: its landing is not quiet), which releases the held
/// one, and runs after both: its word over the held flight's stays.
#[test]
fn a_flight_behind_a_held_one_lands_both_first() {
    let Some(host) = host() else {
        return;
    };
    let Some(_mode) = HeldMode::new(true) else {
        return skipped("held launches need our D3D12");
    };
    until_taken(|| {
        crate::resource::evict_unused();
        let (out1, out1_ptr) = host.mapped_buffer(64, true).expect("out1");
        let (out2, out2_ptr) = host.mapped_buffer(64, true).expect("out2");
        let (held_before, ahead_before) = (counts(), ahead_counts());
        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        host.execute_flight1(vec![quiet_copy(host, 0x1111_0001, &out1)], vec![]);
        let seg2 = quiet_copy(host, 0x2222_0002, &out2);
        seg2.note_unknown_gpu_write();
        host.execute_flight1(vec![seg2], vec![]);
        if since(held_before, ahead_before, Early::Marks).0[Count::Held as usize] != 1 {
            TEST_PAUSE_LANDING.store(false, Ordering::Release);
            host.finish_flight_now();
            return false;
        }
        let seg3 = quiet_copy(host, 0x3333_0003, &out2);
        seg3.note_unknown_gpu_write();
        host.execute_flight1(vec![seg3], vec![]);
        let (held, not_quiet) = since(held_before, ahead_before, Early::NotQuiet);
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
        assert_eq!(held[Count::Held as usize], 1, "one hold at a time");
        assert_eq!(
            not_quiet, 1,
            "the third landed the two ahead before its preparation"
        );
        assert_eq!(
            held[Count::ByWorker as usize],
            1,
            "the held one released by that landing"
        );
        assert_eq!(word(out1_ptr), 0x1111_0001);
        assert_eq!(
            word(out2_ptr),
            0x3333_0003,
            "the third ran after the held one"
        );
        true
    });
}
