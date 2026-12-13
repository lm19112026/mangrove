//! Direct title memory (`MANGROVE_DIRECT_MEMORY=1`, `crate::direct`): a page
//! mapping over memory the arena mirrors, which nothing in the air writes
//! when it lands, maps at once with a flight in the air (the arena maps the
//! new tiles for the next submission handed to the GPU). Over other memory,
//! over direct memory with a copy of its own (a widened view), or over
//! memory a flight in the air writes at its landing (a bottom-of-pipe
//! write), the flights land first, as without direct memory.
use super::*;

/// Direct title memory on this test's thread, and a reservation of `pages`
/// pages the arena mirrors.
struct Span {
    at: usize,
    len: usize,
}

impl Span {
    fn new(pages: usize) -> Option<Span> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        crate::direct::TEST_DIRECT.with(|c| c.set(Some(true)));
        if !crate::direct::enabled() {
            crate::direct::TEST_DIRECT.with(|c| c.set(None));
            eprintln!(
                "no direct title memory on this host (Rosetta and reserved buffers): skipped"
            );
            return None;
        }
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        let len = pages * crate::watch::PAGE;
        // Memory another test gave back may still have a copy of that test
        // over it (a loose window, #1136): such memory is kept until a
        // fresh allocation lies outside every copy, then given back.
        let mut kept = Vec::new();
        let at = loop {
            // SAFETY: a fresh read-write allocation of ours.
            let at = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            } as usize;
            assert_ne!(at, 0);
            if crate::shadow::over(at, at + len).is_empty() {
                break at;
            }
            assert!(kept.len() < 256, "no memory outside other tests' copies");
            kept.push(at);
        };
        for k in kept {
            // SAFETY: ours, never used.
            unsafe { VirtualFree(k as *mut _, 0, MEM_RELEASE) };
        }
        assert!(crate::direct::span(at, len), "mirrored");
        Some(Span { at, len })
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        crate::direct::released(self.at, self.len);
        // SAFETY: ours.
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
        crate::direct::TEST_DIRECT.with(|c| c.set(None));
    }
}

/// Mappings made (each one's destination and queue a's fence then).
type Mapped = Vec<(u64, u64)>;

/// A flight of queue a held in the air (its landing paused, its work behind
/// a gate on the GPU), then a page mapping of queue a at `destination`:
/// what was mapped before the flight could land (each mapping's
/// destination and a's fence then), and what was mapped in all.
fn mapping_in_the_air(host: &Host, destination: u64) -> (Mapped, Mapped) {
    let word: &'static std::sync::atomic::AtomicU64 =
        Box::leak(Box::new(std::sync::atomic::AtomicU64::new(0)));
    mapping_in_the_air_writing(host, destination, word, EARLY_NOT_EXPECTED)
}

/// How long a mapping that must wait for the landing is given to show up
/// early (it never does; the window only has to be long enough to catch one
/// that wrongly maps at once).
const EARLY_NOT_EXPECTED: Duration = Duration::from_millis(500);

/// How long a mapping that must run at once is given: it returns as soon as
/// it has. (500 ms was too short for a submit worker another test's slow
/// submission kept busy: 1 failure in 75 stage-6 runs at 4 threads.)
const EARLY_EXPECTED: Duration = Duration::from_secs(10);

/// [`mapping_in_the_air`] for a mapping over direct memory that must be made
/// at once.
fn mapping_in_the_air_at_once(host: &Host, destination: u64) -> (Mapped, Mapped) {
    let word: &'static std::sync::atomic::AtomicU64 =
        Box::leak(Box::new(std::sync::atomic::AtomicU64::new(0)));
    mapping_in_the_air_writing(host, destination, word, EARLY_EXPECTED)
}

/// [`mapping_in_the_air`], the flight's bottom-of-pipe write going into
/// `word`.
fn mapping_in_the_air_writing(
    host: &Host,
    destination: u64,
    word: &std::sync::atomic::AtomicU64,
    early_window: Duration,
) -> (Mapped, Mapped) {
    const UNMAPPED: u32 = 2;
    crate::resource::use_page_mapper(recording_mapper);
    crate::resource::evict_unused();
    word.store(0, Ordering::Release);
    let (qa, fa) = make_queue_and_fence();
    MAPPING_FENCE.store(fa as usize, Ordering::Release);
    MAPPED.lock().unwrap().clear();
    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    let mut gate = Gate::hold(host);
    let begun = crate::host::submissions_begun();
    let (_alloc, la) = make_title_list();
    crate::list::host_list(la).expect("host list").defer_write(
        std::ptr::from_ref(word).cast_mut().cast(),
        Written::Value(1),
        8,
    );
    close_title_list(la);
    queue_execute(qa, &[la]);
    queue_signal(qa, fa, 1);
    let start = Instant::now();
    while crate::host::submissions_begun() < begun + 1 && start.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        crate::host::submissions_begun() > begun,
        "a's list was not launched"
    );
    assert_eq!(
        crate::queue::map_pages_for_test(qa, destination, UNMAPPED, 0, 1, 0),
        S_OK
    );
    let start = Instant::now();
    while MAPPED.lock().unwrap().is_empty() && start.elapsed() < early_window {
        std::thread::sleep(Duration::from_millis(1));
    }
    let early = MAPPED.lock().unwrap().clone();
    gate.open();
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    assert!(
        wait_fence(fa, 1, Duration::from_secs(10)),
        "a's work did not run"
    );
    crate::queue::drain_submit(crate::queue::Why::Present);
    host.finish_flight_now();
    let mapped = MAPPED.lock().unwrap().clone();
    assert_eq!(word.load(Ordering::Acquire), 1, "a's work ran");
    (early, mapped)
}

#[test]
fn a_mapping_over_direct_memory_does_not_land_the_flight_in_the_air() {
    let Some(host) = host() else { return };
    let _mode = ModeGuard::with_prep_ranges_async();
    let Some(span) = Span::new(2) else { return };
    let destination = (span.at + crate::watch::PAGE) as u64;
    assert!(crate::direct::covers(
        destination as usize,
        crate::watch::PAGE
    ));
    let (at, len) = (destination as usize, crate::watch::PAGE);
    let why = (
        crate::direct::refuses(at as u64, (at + len) as u64),
        crate::watch::aliased(at, len),
        crate::watch::tracked_by_others(at, len),
        crate::shadow::over(at, at + len)
            .iter()
            .map(|s| (s.is_aliased(), s.range()))
            .collect::<Vec<_>>(),
        crate::shadow::widened_in(at, at + len).len(),
    );
    assert!(
        crate::queue::direct_only_for_test(destination, 1),
        "direct only: (refused, shown twice, tracked, copies over it, widened) {why:?}"
    );
    let (early, mapped) = mapping_in_the_air_at_once(host, destination);
    assert_eq!(
        early,
        [(destination, 0)],
        "mapped at once, before a's flight landed"
    );
    assert_eq!(mapped, [(destination, 0)], "mapped once");
}

#[test]
fn a_mapping_over_other_memory_lands_the_flight_first() {
    let Some(host) = host() else { return };
    let _mode = ModeGuard::with_prep_ranges_async();
    let Some(_span) = Span::new(1) else { return };
    let destination = 0x7_4321_0000;
    assert!(!crate::direct::covers(
        destination as usize,
        crate::watch::PAGE
    ));
    let (early, mapped) = mapping_in_the_air(host, destination);
    // The gate holds a's work on the GPU only where the queue's Wait waits
    // on the GPU (D3DMetal); on our D3D12 a's work runs at once and the
    // mapping lands its flight itself before it maps. Either way, no mapping
    // may see a's fence before a's work ran.
    assert!(
        early.iter().all(|&(_, fence)| fence == 1),
        "mapped before a's flight landed: {early:?}"
    );
    assert_eq!(mapped, [(destination, 1)], "after a's flight landed");
}

/// A widened view (a copy of three-channel elements made from title
/// memory) over the destination may go back at a landing: the flight lands
/// first.
#[test]
fn a_mapping_over_direct_memory_with_a_copy_of_its_own_lands_the_flight_first() {
    let Some(host) = host() else { return };
    let _mode = ModeGuard::with_prep_ranges_async();
    let Some(span) = Span::new(2) else { return };
    let destination = (span.at + crate::watch::PAGE) as u64;
    let over = crate::shadow::find(destination, 256).expect("the arena's view");
    assert!(over.is_aliased());
    let widened = over
        .widened(destination + 0x100, 48, 0)
        .expect("a widened view");
    assert!(
        !crate::queue::direct_only_for_test(destination, 1),
        "a widened view over it"
    );
    let (early, mapped) = mapping_in_the_air(host, destination);
    // The gate holds a's work on the GPU only where the queue's Wait waits
    // on the GPU (D3DMetal); on our D3D12 a's work runs at once and the
    // mapping lands its flight itself before it maps. Either way, no mapping
    // may see a's fence before a's work ran.
    assert!(
        early.iter().all(|&(_, fence)| fence == 1),
        "mapped before a's flight landed: {early:?}"
    );
    assert_eq!(mapped, [(destination, 1)], "after a's flight landed");
    drop(widened);
}

/// A flight in the air whose bottom-of-pipe write goes into the page the
/// mapping changes writes it on the CPU when it lands: it lands first, so
/// the write reaches the page as it was mapped when the flight ran, as on
/// the console.
#[test]
fn a_mapping_over_direct_memory_a_flight_writes_at_landing_lands_it_first() {
    let Some(host) = host() else { return };
    let _mode = ModeGuard::with_prep_ranges_async();
    let Some(span) = Span::new(2) else { return };
    let destination = (span.at + crate::watch::PAGE) as u64;
    assert!(crate::queue::direct_only_for_test(destination, 1));
    // SAFETY: an aligned word inside the span's committed memory.
    let word = unsafe { &*((destination + 0x100) as *const std::sync::atomic::AtomicU64) };
    let (early, mapped) = mapping_in_the_air_writing(host, destination, word, EARLY_NOT_EXPECTED);
    // The gate holds a's work on the GPU only where the queue's Wait waits
    // on the GPU (D3DMetal); on our D3D12 a's work runs at once and the
    // mapping lands its flight itself before it maps. Either way, no mapping
    // may see a's fence before a's work ran.
    assert!(
        early.iter().all(|&(_, fence)| fence == 1),
        "mapped before a's flight landed: {early:?}"
    );
    assert_eq!(mapped, [(destination, 1)], "after a's flight landed");
}

/// Sets [`crate::queue::map_over_textures`] for a test, as it was when
/// dropped.
struct OverTextures(u8);

impl OverTextures {
    fn set(on: bool) -> Self {
        Self(crate::queue::TEST_MAP_OVER_TEXTURES.swap(if on { 2 } else { 1 }, Ordering::AcqRel))
    }
}

impl Drop for OverTextures {
    fn drop(&mut self) {
        crate::queue::TEST_MAP_OVER_TEXTURES.store(self.0, Ordering::Release);
    }
}

/// `MANGROVE_MAP_OVER_TEXTURES=1`: a texture's tracker over the pages a
/// mapping over direct memory maps no longer lands the flights in the air
/// first; a descriptor heap's still does, and without the switch either
/// does. The page is a watched pool's (trackers hold it), mirrored as a
/// span, as the title's tiled heap is. With the switch, the mapping runs
/// at once with a's flight in the air while a texture tracks its page.
#[test]
fn a_texture_tracker_over_the_pages_lands_the_flight_first_only_without_the_switch() {
    let Some(host) = host() else { return };
    let _mode = ModeGuard::with_prep_ranges_async();
    crate::direct::TEST_DIRECT.with(|c| c.set(Some(true)));
    if !crate::direct::enabled() {
        crate::direct::TEST_DIRECT.with(|c| c.set(None));
        eprintln!("no direct title memory on this host (Rosetta and reserved buffers): skipped");
        return;
    }
    let page = crate::watch::PAGE;
    let at = crate::watch::tests::pool(1);
    assert!(crate::direct::span(at, page), "mirrored");
    let destination = at as u64;
    assert!(
        crate::queue::direct_only_for_test(destination, 1),
        "no tracker: direct only"
    );

    let texture = crate::watch::track(at, page, true).expect("a texture's tracker");
    let _ = texture.take(at, at + page);
    for on in [false, true] {
        let _over = OverTextures::set(on);
        assert_eq!(
            crate::queue::direct_only_for_test(destination, 1),
            on,
            "a texture's tracker, the switch {on}"
        );
    }
    {
        let _over = OverTextures::set(true);
        let (early, mapped) = mapping_in_the_air_at_once(host, destination);
        assert_eq!(
            early,
            [(destination, 0)],
            "mapped at once, before a's flight landed, a texture tracking the page"
        );
        assert_eq!(mapped, [(destination, 0)], "mapped once");
    }
    drop(texture);

    let heap = crate::watch::track_heap(at, page, true).expect("a heap's tracker");
    let _ = heap.take(at, at + page);
    for on in [false, true] {
        let _over = OverTextures::set(on);
        assert!(
            !crate::queue::direct_only_for_test(destination, 1),
            "a heap's tracker, the switch {on}"
        );
    }
    drop(heap);

    crate::direct::released(at, page);
    crate::direct::TEST_DIRECT.with(|c| c.set(None));
    crate::watch::tests::free(at);
}

/// The second host queue under direct title memory (D7 step 1,
/// `MANGROVE_ASYNC_COMPUTE_DIRECT=1`): with `MANGROVE_ASYNC_COMPUTE=1`, a
/// compute queue's piece flies whole on the second host queue with its own
/// fence, the arena's changes taken at its hand-off (`direct::launching`
/// takes the queue), and the ordering between the queues comes from the
/// title's own fences. Without the switch the exclusion stands and the same
/// flight stays on the host queue.
fn async_flight_under_direct_memory(repair: bool) {
    let Some(host) = host() else {
        return;
    };
    let Some(_span) = Span::new(2) else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    crate::host::with_async_compute(true, || {
        crate::host::with_async_compute_direct(repair, || {
            let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
            let value = if repair { 0xAAAA_0001 } else { 0xBBBB_0002 };
            let async_before = host.async_submitted.load(Ordering::Acquire);
            host.execute_flight1_on(vec![quiet_copy(host, value, &out)], vec![], true, &[]);
            if repair {
                assert_eq!(
                    host.async_submitted.load(Ordering::Acquire),
                    async_before + 1,
                    "the flight flew on the second host queue under direct title memory"
                );
                let async_fence = host.async_fence().expect("async fence");
                let target = async_before + 1;
                let deadline = Instant::now() + Duration::from_secs(20);
                // SAFETY: plain fence completion query.
                while unsafe { async_fence.GetCompletedValue() } < target
                    && Instant::now() < deadline
                {
                    std::thread::sleep(Duration::from_millis(2));
                }
                // SAFETY: the async fence completed; the flight's write landed.
                assert_eq!(
                    // SAFETY: a mapped buffer's word, written by the flight.
                    unsafe { out_ptr.cast::<u32>().read_volatile() },
                    value,
                    "the flight on the second host queue ran and wrote its value"
                );
            } else {
                assert_eq!(
                    host.async_submitted.load(Ordering::Acquire),
                    async_before,
                    "without the switch the flight stays on the host queue"
                );
                host.finish_flight_now();
                // SAFETY: the flight landed; its write is there.
                assert_eq!(
                    // SAFETY: a mapped buffer's word, written by the flight.
                    unsafe { out_ptr.cast::<u32>().read_volatile() },
                    value,
                    "the flight on the host queue ran and wrote its value"
                );
            }
            host.finish_flight_now();
        });
    });
}

#[test]
fn an_async_compute_flight_flies_whole_under_direct_title_memory() {
    async_flight_under_direct_memory(true);
}

#[test]
fn the_same_flight_stays_on_the_host_queue_without_the_second_queue_switch() {
    async_flight_under_direct_memory(false);
}
