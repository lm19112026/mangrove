//! `MANGROVE_FLIGHTS_OVERLAP` (`super::super::overlap`): a flight whose
//! bottom-of-pipe write lands in memory read in place, and one behind it
//! whose GPU work reads those bytes in place. Off and with `check` the
//! second is prepared only after the first landed; with `1` it is launched
//! behind it (two in the air) and waits on the GPU for that landing. Every
//! way the second reads the value the landing wrote, never the bytes from
//! before. Need the host GPU (Wine), as the other flight tests.

use super::*;
use crate::host::overlap::{self, Count, Mode, TEST_MODE};

/// The test's modes: Flight-1 with `MANGROVE_PREP_AHEAD=ranges`,
/// `MANGROVE_BOTTOM_OF_PIPE_KNOWN` and the overlap mode. Lands everything
/// and puts the modes back when dropped.
struct OverlapMode {
    prev: u8,
    _known: KnownGuard,
    _mode: ModeGuard,
}

impl OverlapMode {
    fn new(mode: Mode) -> OverlapMode {
        let guard = ModeGuard::with_prep_ranges();
        let known = KnownGuard::set(&[Known::BottomOfPipe]);
        let prev = TEST_MODE.swap(1 + mode as u8, Ordering::AcqRel);
        OverlapMode {
            prev,
            _known: known,
            _mode: guard,
        }
    }
}

impl Drop for OverlapMode {
    fn drop(&mut self) {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        if let Some(h) = host() {
            h.finish_flight_now();
        }
        TEST_MODE.store(self.prev, Ordering::Release);
    }
}

/// A page of memory read in place through a host buffer of ours (the title
/// address is the buffer's own mapping), registered as a zero-copy region:
/// the copy and the address of its first byte.
fn in_place_page(host: &Host) -> Option<(Arc<crate::shadow::Shadow>, usize)> {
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

/// A closed list copying the word at `at` of `span`, read in place, into
/// the first word of `out`.
fn read_in_place(
    host: &Host,
    span: &Arc<crate::shadow::Shadow>,
    at: usize,
    out: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Arc<HostList> {
    let seg = Arc::new(host.new_list().expect("host list"));
    seg.copy_buffer(out, 0, &span.buffer, span.offset(at as u64), 4);
    seg.keep(&span.buffer);
    seg.keep(out);
    seg.close();
    seg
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

/// N writes `value` bottom-of-pipe into a page read in place; N+1 copies
/// the word there, read in place on the GPU, out. False where another
/// thread landed N before N+1's launch (the decision under test not taken).
fn overlap_once(host: &Host, mode: Mode) -> bool {
    // The frame's eviction pass is done: it would land the flight first.
    crate::resource::evict_unused();
    let Some((span, page)) = in_place_page(host) else {
        return true;
    };
    let at = page + 0x40;
    // SAFETY: the page is ours, mapped; the word is the title's before.
    unsafe { (at as *mut u32).write_volatile(0x0BAD_0BAD) };
    let value = 0x5A5A_0001 + mode as u32;
    let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
    let before = overlap::counts();

    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    let a = Arc::new(host.new_list().expect("a list"));
    a.defer_write(at as *mut u8, Written::Value(u64::from(value)), 4);
    a.close();
    host.execute_flight1(vec![a.clone()], vec![]);
    let first = flights_in_air(host) == 1;
    host.execute_flight1(vec![read_in_place(host, &span, at, &out)], vec![]);
    let in_air = flights_in_air(host);
    let after = overlap::counts();
    let since = |c: Count| after[c as usize] - before[c as usize];
    let taken = first
        && match mode {
            Mode::On => in_air == 2 && since(Count::Behind) == 1,
            Mode::Check => in_air == 1 && since(Count::Would) == 1,
            Mode::Off => in_air == 1,
        };
    if taken && mode == Mode::On {
        assert_eq!(since(Count::GpuWaits), 1, "launched with a GPU wait");
        // The first ran on the GPU; its landing is paused, and the second
        // waits for it on the GPU.
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(
            word(out_ptr),
            0,
            "the flight behind did not run before the landing"
        );
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        assert!(
            until(Duration::from_secs(5), || !host.has_in_flight()),
            "the flight finisher landed both"
        );
    } else {
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
    }
    if taken {
        assert_eq!(
            word(out_ptr),
            value,
            "the flight behind read what the landing wrote ({mode:?})"
        );
        assert!(
            mode != Mode::On || overlap::landed_value() > 0,
            "the landing signalled"
        );
    }
    crate::shadow::unregister_aliased(span.range().0);
    a.reset();
    taken
}

#[test]
fn off_the_flight_behind_an_in_place_write_waits_for_its_landing() {
    let Some(host) = host() else {
        return;
    };
    let _mode = OverlapMode::new(Mode::Off);
    until_taken(|| overlap_once(host, Mode::Off));
}

#[test]
fn check_counts_the_flight_it_would_launch_behind_and_changes_nothing() {
    let Some(host) = host() else {
        return;
    };
    let _mode = OverlapMode::new(Mode::Check);
    until_taken(|| overlap_once(host, Mode::Check));
}

#[test]
fn on_the_flight_behind_waits_for_the_landing_on_the_gpu() {
    let Some(host) = host() else {
        return;
    };
    let _mode = OverlapMode::new(Mode::On);
    if !overlap::gpu_wait_available(host) {
        assert!(
            std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
            "SKIPPED GPU TEST: no queue wait for a landing on the GPU"
        );
        eprintln!("SKIPPED GPU TEST: no queue wait for a landing on the GPU");
        return;
    }
    until_taken(|| overlap_once(host, Mode::On));
}

/// A fence of the host's device and the wait for it on the CPU, for the
/// tests of the landing fence below.
fn test_fence(host: &Host) -> windows::Win32::Graphics::Direct3D12::ID3D12Fence {
    use windows::Win32::Graphics::Direct3D12::D3D12_FENCE_FLAG_NONE;
    // SAFETY: a plain fence on the host's device.
    unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.expect("fence")
}

fn completed(fence: &windows::Win32::Graphics::Direct3D12::ID3D12Fence) -> u64 {
    // SAFETY: a plain query.
    unsafe { fence.GetCompletedValue() }
}

/// The hang of n12-all-warm: the landing of the flight a new flight waits
/// for came before the landing fence existed (the first wait of the run),
/// so no value was kept and no later signal repeated it: the GPU waited for
/// ever (3 s watchdog, then a host GPU timeout). The fence is made up to the
/// landings so far, and the queue's work behind the wait runs.
#[test]
fn a_landing_before_the_fence_existed_does_not_hold_the_queue_for_ever() {
    let Some(host) = host() else {
        return;
    };
    if !overlap::gpu_wait_available(host) {
        assert!(
            std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
            "SKIPPED GPU TEST: no queue wait for a landing on the GPU"
        );
        return;
    }
    let tracker = overlap::Tracker::new();
    // The landing, with no fence yet.
    assert!(tracker.land(9));
    assert!(tracker.make(host));
    assert_eq!(
        tracker.completed(),
        9,
        "the fence took the landing that came first"
    );
    // A wait for it, then work behind the wait.
    let queue = host.queue();
    assert!(tracker.wait(host, &queue, 9));
    let probe = test_fence(host);
    // SAFETY: our queue and fence.
    unsafe { queue.Signal(&probe, 1) }.expect("signal");
    assert!(
        until(Duration::from_secs(5), || completed(&probe) >= 1),
        "the work behind the wait ran"
    );
}

/// A wait for a landing still to come holds the queue's work until the
/// landing is signalled, then lets it run: the landing behind a wait does
/// not need that queue's later work.
#[test]
fn a_wait_for_a_landing_holds_the_queue_until_it_is_signalled() {
    let Some(host) = host() else {
        return;
    };
    if !overlap::gpu_wait_available(host) {
        assert!(
            std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
            "SKIPPED GPU TEST: no queue wait for a landing on the GPU"
        );
        return;
    }
    let tracker = overlap::Tracker::new();
    assert!(tracker.make(host));
    let queue = host.queue();
    assert!(tracker.wait(host, &queue, 4));
    let probe = test_fence(host);
    // SAFETY: our queue and fence.
    unsafe { queue.Signal(&probe, 1) }.expect("signal");
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(completed(&probe), 0, "the queue waits for the landing");
    assert!(tracker.land(4));
    assert!(
        until(Duration::from_secs(5), || completed(&probe) >= 1),
        "the landing's signal released the queue"
    );
}
