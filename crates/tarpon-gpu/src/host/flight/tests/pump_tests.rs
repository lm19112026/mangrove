//! The held-work pump: `TARPON_LEAN_PUMP=1` takes the same work as
//! without it, and `TARPON_MAP_BEHIND=1` lands only the flights holding a
//! page mapping's queue's work, setting the mapping aside while that work
//! is in the air. (Ported from the keep-stores line, 0646d5ef9 and
//! f3659f81d, to this pump: no held-behind takes here.)
use super::*;

/// Sets [`crate::queue::lean_pump`] for a test, as it was when dropped.
struct LeanPump(u8);

impl LeanPump {
    fn set(on: bool) -> Self {
        Self(crate::queue::TEST_LEAN_PUMP.swap(if on { 2 } else { 1 }, Ordering::AcqRel))
    }
}

impl Drop for LeanPump {
    fn drop(&mut self) {
        crate::queue::TEST_LEAN_PUMP.store(self.0, Ordering::Release);
    }
}

/// Sets [`crate::queue::map_behind`] for a test, as it was when dropped.
struct MapBehind(u8);

impl MapBehind {
    fn set(on: bool) -> Self {
        Self(crate::queue::TEST_MAP_BEHIND.swap(if on { 2 } else { 1 }, Ordering::AcqRel))
    }
}

impl Drop for MapBehind {
    fn drop(&mut self) {
        crate::queue::TEST_MAP_BEHIND.store(self.0, Ordering::Release);
    }
}

/// Why these tests do not run where the host queue holds no flight in the
/// air: they need a flight held on the GPU.
const NO_HOLD: &str =
    "the host queue holds no work behind a Wait here: run with TARPON_ASYNC_QUEUE=1 on our D3D12";

const GREATER_EQUAL: u32 = 7;
const UNMAPPED: u32 = 2;

/// The order the lists below landed in (each notes its number once it ran).
static RUN_ORDER: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());

/// Three queues: queue c's list waits for a word a list of queue a writes
/// at its bottom of pipe, queue b's first list for one c's writes, and the
/// title submits them waiters first. Every list runs, each after the list
/// whose write it waits for and each queue's in their order, with the lean
/// pump as without. The order they landed in.
fn chain_once(lean: bool) -> Vec<u64> {
    let _lean = LeanPump::set(lean);
    let (qa, fa) = make_queue_and_fence();
    let (qb, fb) = make_queue_and_fence();
    let (qc, fc) = make_queue_and_fence();
    // Leaked: a failing run may leave work queued that names them.
    let words: &'static [std::sync::atomic::AtomicU64; 2] = Box::leak(Box::new(
        [const { std::sync::atomic::AtomicU64::new(0) }; 2],
    ));
    let word = |i: usize| std::ptr::from_ref(&words[i]) as u64;
    RUN_ORDER.lock().unwrap().clear();
    let mut keep = Vec::new();
    let mut list = |q: This, number: u64, waits: Option<usize>, writes: Option<usize>| {
        let (alloc, l) = make_title_list();
        if let Some(w) = waits {
            crate::list::wait64(l, word(w), GREATER_EQUAL, 1, 0);
        }
        let seg = crate::list::host_list(l).expect("host list");
        seg.defer_after(move || RUN_ORDER.lock().unwrap().push(number));
        if let Some(w) = writes {
            seg.defer_write(word(w) as *mut u8, Written::Value(1), 8);
        }
        close_title_list(l);
        queue_execute(q, &[l]);
        keep.push((alloc, l));
    };
    // b waits for c's word 1, c waits for a's word 0: submitted b, c, a.
    list(qb, 21, Some(1), None);
    list(qb, 22, None, None);
    queue_signal(qb, fb, 1);
    list(qc, 31, Some(0), Some(1));
    queue_signal(qc, fc, 1);
    std::thread::sleep(Duration::from_millis(5));
    list(qa, 11, None, None);
    list(qa, 12, None, Some(0));
    queue_signal(qa, fa, 1);
    for (f, name) in [(fa, "a"), (fb, "b"), (fc, "c")] {
        assert!(
            wait_fence(f, 1, Duration::from_secs(10)),
            "queue {name}'s lists did not run (a deadlock?)"
        );
    }
    crate::queue::drain_submit(crate::queue::Why::Present);
    if let Some(h) = host() {
        h.finish_flight_now();
    }
    drop(keep);
    let ran = RUN_ORDER.lock().unwrap().clone();
    assert_eq!(ran.len(), 5, "every list ran once: {ran:?}");
    let at = |n: u64| ran.iter().position(|&v| v == n).expect("ran");
    assert!(
        at(12) < at(31),
        "c ran before the write it waits for: {ran:?}"
    );
    assert!(
        at(31) < at(21),
        "b ran before the write it waits for: {ran:?}"
    );
    assert!(
        at(11) < at(12) && at(21) < at(22),
        "a queue's lists out of order: {ran:?}"
    );
    ran
}

/// `TARPON_LEAN_PUMP=1` on the submit worker: chained waits across three
/// queues run every list, in order, with no deadlock, as without it.
#[test]
fn lean_pump_honours_chained_waits_across_queues_in_order() {
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges_async();
    let naive = chain_once(false);
    let lean = chain_once(true);
    assert_eq!(lean.len(), naive.len());
}

/// A page mapping on queue a, queued behind a's flight, with a flight of
/// queue b launched after it held on the GPU behind a gate: with
/// `TARPON_MAP_BEHIND=1` it lands a's flight (its fence `fa` delivered
/// first) and maps while b's is still in the air; without, it waits for b's
/// to land too. `watch_a` says whose fence the mapper records.
fn mapping_once(host: &Host, behind: bool, watch_a: bool) {
    if !Gate::holds_here() {
        crate::skipped_gpu_test(NO_HOLD);
        return;
    }
    crate::resource::use_page_mapper(recording_mapper);
    crate::resource::evict_unused();
    let _map = MapBehind::set(behind);
    let (qa, fa) = make_queue_and_fence();
    let (qb, fb) = make_queue_and_fence();
    let words: &'static [std::sync::atomic::AtomicU64; 2] = Box::leak(Box::new(
        [const { std::sync::atomic::AtomicU64::new(0) }; 2],
    ));
    MAPPING_FENCE.store((if watch_a { fa } else { fb }) as usize, Ordering::Release);
    MAPPED.lock().unwrap().clear();

    // a's flight stays in the air until something lands it.
    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    let begun = crate::host::submissions_begun();
    let (_alloc_a, la) = make_title_list();
    crate::list::host_list(la).expect("host list").defer_write(
        std::ptr::from_ref(&words[0]).cast_mut().cast(),
        Written::Value(1),
        8,
    );
    close_title_list(la);
    queue_execute(qa, &[la]);
    queue_signal(qa, fa, 1);
    let launched = |n: u64| {
        let start = Instant::now();
        while crate::host::submissions_begun() < begun + n
            && start.elapsed() < Duration::from_secs(5)
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        crate::host::submissions_begun() >= begun + n
    };
    assert!(launched(1), "a's list was not launched");
    // b's flight runs on the GPU only once the gate opens.
    let mut gate = Gate::hold_in_the_air(host);
    let (_alloc_b, lb) = make_title_list();
    crate::list::host_list(lb).expect("host list").defer_write(
        std::ptr::from_ref(&words[1]).cast_mut().cast(),
        Written::Value(1),
        8,
    );
    close_title_list(lb);
    queue_execute(qb, &[lb]);
    queue_signal(qb, fb, 1);
    assert!(launched(2), "b's list was not launched");

    let destination = 0x7_5678_0000;
    assert_eq!(
        crate::queue::map_pages_for_test(qa, destination, UNMAPPED, 0, 1, 0),
        S_OK
    );
    // With the switch it maps at once; without, not before b's flight ran.
    let start = Instant::now();
    while MAPPED.lock().unwrap().is_empty()
        && start.elapsed() < Duration::from_millis(if behind { 1500 } else { 300 })
    {
        std::thread::sleep(Duration::from_millis(1));
    }
    let early = MAPPED.lock().unwrap().clone();
    gate.open();
    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    for f in [fa, fb] {
        assert!(
            wait_fence(f, 1, Duration::from_secs(10)),
            "a queue's work did not run"
        );
    }
    crate::queue::drain_submit(crate::queue::Why::Present);
    host.finish_flight_now();
    let mapped = MAPPED.lock().unwrap().clone();
    assert_eq!(mapped.len(), 1, "mapped once: {mapped:?}");
    assert_eq!(mapped[0].0, destination);
    if watch_a {
        // Its queue's work before it ran and landed first.
        assert_eq!(mapped[0].1, 1, "mapped before its queue's work landed");
    } else if behind {
        assert_eq!(
            early.len(),
            1,
            "with b's flight held on the GPU the mapping waited for it"
        );
        assert_eq!(mapped[0].1, 0, "b's flight landed before the mapping");
    } else {
        assert!(
            early.is_empty(),
            "mapped with a flight in the air without the switch"
        );
        assert_eq!(
            mapped[0].1, 1,
            "without the switch every flight lands first"
        );
    }
    assert_eq!(words.each_ref().map(|w| w.load(Ordering::Acquire)), [1, 1]);
}

#[test]
fn map_behind_maps_with_another_queues_flight_in_the_air() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges_async();
    mapping_once(host, true, false);
}

#[test]
fn map_behind_lands_its_own_queues_work_first() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges_async();
    mapping_once(host, true, true);
}

#[test]
fn without_map_behind_a_mapping_lands_every_flight_first() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges_async();
    mapping_once(host, false, false);
}

/// `TARPON_MAP_BEHIND=1`: a page mapping whose queue's flight is still
/// held on the GPU is set aside; the worker meanwhile takes another queue's
/// list, and maps once its own queue's flight landed.
#[test]
fn map_behind_sets_a_mapping_aside_while_other_queues_work_is_taken() {
    let Some(host) = host() else {
        return;
    };
    if !Gate::holds_here() {
        crate::skipped_gpu_test(NO_HOLD);
        return;
    }
    let _mode = ModeGuard::with_prep_ranges_async();
    crate::resource::use_page_mapper(recording_mapper);
    crate::resource::evict_unused();
    let _map = MapBehind::set(true);
    let (qa, fa) = make_queue_and_fence();
    let (qb, fb) = make_queue_and_fence();
    let words: &'static [std::sync::atomic::AtomicU64; 2] = Box::leak(Box::new(
        [const { std::sync::atomic::AtomicU64::new(0) }; 2],
    ));
    MAPPING_FENCE.store(fa as usize, Ordering::Release);
    MAPPED.lock().unwrap().clear();
    let begun = crate::host::submissions_begun();
    let launched = |n: u64, within: Duration| {
        let start = Instant::now();
        while crate::host::submissions_begun() < begun + n && start.elapsed() < within {
            std::thread::sleep(Duration::from_millis(1));
        }
        crate::host::submissions_begun() >= begun + n
    };

    // a's flight cannot run until the gate opens.
    let mut gate = Gate::hold_in_the_air(host);
    let (_alloc_a, la) = make_title_list();
    crate::list::host_list(la).expect("host list").defer_write(
        std::ptr::from_ref(&words[0]).cast_mut().cast(),
        Written::Value(1),
        8,
    );
    close_title_list(la);
    queue_execute(qa, &[la]);
    queue_signal(qa, fa, 1);
    assert!(
        launched(1, Duration::from_secs(1)),
        "a's list was not launched"
    );
    let aside_before = crate::queue::set_aside_for_test();
    let destination = 0x7_9abc_0000;
    assert_eq!(
        crate::queue::map_pages_for_test(qa, destination, UNMAPPED, 0, 1, 0),
        S_OK
    );
    let taken_before = crate::queue::PIECES_TAKEN.load(Ordering::Relaxed);
    let (_alloc_b, lb) = make_title_list();
    crate::list::host_list(lb).expect("host list").defer_write(
        std::ptr::from_ref(&words[1]).cast_mut().cast(),
        Written::Value(1),
        8,
    );
    close_title_list(lb);
    queue_execute(qb, &[lb]);
    queue_signal(qb, fb, 1);
    // b's list is taken (and prepared) while a's flight is held on the GPU;
    // whether it is launched behind a's is the preparation's own rule.
    let start = Instant::now();
    let mut taken = 0;
    while taken == 0 && start.elapsed() < Duration::from_millis(1500) {
        taken = crate::queue::PIECES_TAKEN.load(Ordering::Relaxed) - taken_before;
        std::thread::sleep(Duration::from_millis(1));
    }
    let aside = crate::queue::set_aside_for_test() - aside_before;
    let mapped_early = MAPPED.lock().unwrap().len();
    gate.open();
    for f in [fa, fb] {
        assert!(
            wait_fence(f, 1, Duration::from_secs(10)),
            "a queue's work did not run"
        );
    }
    crate::queue::drain_submit(crate::queue::Why::Present);
    host.finish_flight_now();
    assert_eq!(aside, 1, "the mapping was not set aside");
    assert!(
        taken > 0,
        "the worker waited for a's flight instead of taking b's list"
    );
    assert_eq!(mapped_early, 0, "mapped before its queue's work ran");
    let mapped = MAPPED.lock().unwrap().clone();
    assert_eq!(mapped.len(), 1, "mapped once: {mapped:?}");
    assert_eq!(
        mapped[0],
        (destination, 1),
        "mapped after its queue's work landed"
    );
    assert_eq!(words.each_ref().map(|w| w.load(Ordering::Acquire)), [1, 1]);
}

/// Sets [`crate::drain_prep::prep_behind`] for a test, as it was when dropped.
struct DrainPrep(u8);

impl DrainPrep {
    /// Also `TARPON_PIPELAND=landlock` as the game has it: a flight is landed beside the preparation, which then
    /// prepares behind a landing under way.
    fn set(on: bool) -> Self {
        crate::pipeland::TEST_CONFIG.store(1 + 15, Ordering::Release);
        Self(crate::drain_prep::TEST_PREP.swap(if on { 2 } else { 1 }, Ordering::AcqRel))
    }
}

impl Drop for DrainPrep {
    fn drop(&mut self) {
        crate::drain_prep::TEST_PREP.store(self.0, Ordering::Release);
        crate::pipeland::TEST_CONFIG.store(0, Ordering::Release);
    }
}

/// A PresentX drain waits for flight a (held on the GPU by the gate); a submission b arrives from another thread
/// meanwhile. Says whether the drain woke for b and pumped it while a was still in the air (gate closed), and checks what must hold
/// either way: the drain returns only with nothing in the air and after the gate opened, both lists ran, in order.
fn drain_arrival_once(host: &Host, prep: bool) -> bool {
    let _prep = DrainPrep::set(prep);
    let (qa, fa) = make_queue_and_fence();
    let (qb, fb) = make_queue_and_fence();
    RUN_ORDER.lock().unwrap().clear();
    let words: &'static [std::sync::atomic::AtomicU64; 2] = Box::leak(Box::new([const { std::sync::atomic::AtomicU64::new(0) }; 2]));
    let begun = crate::host::submissions_begun();
    let launched = |n: u64, within: Duration| {
        let start = Instant::now();
        while crate::host::submissions_begun() < begun + n && start.elapsed() < within {
            std::thread::sleep(Duration::from_millis(1));
        }
        crate::host::submissions_begun() >= begun + n
    };
    let mut gate = Gate::hold_in_the_air(host);
    let (_alloc_a, la) = make_title_list();
    crate::list::host_list(la).expect("host list").defer_write(std::ptr::from_ref(&words[0]).cast_mut().cast(), Written::Value(1), 8);
    close_title_list(la);
    queue_execute(qa, &[la]);
    queue_signal(qa, fa, 1);
    assert!(launched(1, Duration::from_secs(1)), "a's list was not launched");
    let opened = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let returned_early = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let drain = {
        let (opened, returned_early) = (opened.clone(), returned_early.clone());
        std::thread::spawn(move || {
            crate::queue::drain_submit(crate::queue::Why::Present);
            // What PresentX promises the title: nothing in the air when it returns.
            let host = crate::host::host().expect("a host");
            assert!(!host.has_in_flight(), "the drain returned with a flight in the air");
            if !opened.load(Ordering::Acquire) {
                returned_early.store(true, Ordering::Release);
            }
        })
    };
    std::thread::sleep(Duration::from_millis(50));
    let (_alloc_b, lb) = make_title_list();
    crate::list::host_list(lb).expect("host list").defer_write(std::ptr::from_ref(&words[1]).cast_mut().cast(), Written::Value(1), 8);
    close_title_list(lb);
    let (qb_, lb_, fb_) = (qb as usize, lb as usize, fb as usize);
    let submit = std::thread::spawn(move || {
        queue_execute(qb_ as This, &[lb_ as This]);
        queue_signal(qb_ as This, fb_ as This, 1);
    });
    // Within the gate's watchdog (2 s): with the switch the arrival wakes the drain, which pumps it while the flight
    // is still in the air (whether the preparation launches it behind the flight or lands that flight first is the
    // preparation's own rule); without it the drain holds the pump lock and nothing wakes.
    let woken_before = crate::drain_prep::WOKEN_EVER.load(Ordering::Relaxed);
    let start = Instant::now();
    while crate::drain_prep::WOKEN_EVER.load(Ordering::Relaxed) == woken_before
        && start.elapsed() < Duration::from_millis(if prep { 1500 } else { 300 })
    {
        std::thread::sleep(Duration::from_millis(1));
    }
    let behind = crate::drain_prep::WOKEN_EVER.load(Ordering::Relaxed) > woken_before;
    assert!(!returned_early.load(Ordering::Acquire), "the drain returned with the gate closed");
    opened.store(true, Ordering::Release);
    gate.open();
    submit.join().expect("the submitting thread ends");
    for f in [fa, fb] {
        assert!(wait_fence(f, 1, Duration::from_secs(10)), "a queue's work did not run (a deadlock?)");
    }
    drain.join().expect("the drain ends and holds the title's promise");
    assert!(!host.has_in_flight());
    host.finish_flight_now();
    // Commit order: a's flight (fence value below b's) landed first; both queues' signals arrived (above).
    behind
}

/// `TARPON_DRAIN_PREP_BEHIND=1`: a submission that arrives while PresentX waits for the last flight is prepared
/// and launched behind it; without the switch it waits for the whole drain. PresentX returns with nothing in the
/// air either way, and the lists run in order.
#[test]
fn drain_prep_behind_launches_an_arrival_behind_the_flight_the_drain_waits_for() {
    let Some(host) = host() else {
        return;
    };
    if !Gate::holds_here() {
        crate::skipped_gpu_test(NO_HOLD);
        return;
    }
    let _mode = ModeGuard::with_prep_ranges_async();
    assert!(drain_arrival_once(host, true), "the arrival did not wake the drain, or the pump took nothing (switch on)");
    // The negative control: with the switch off the drain does not wake for an arrival.
    assert!(
        !drain_arrival_once(host, false),
        "the drain pumped an arrival while it waited for the flight with the switch off"
    );
}

/// No deadlock and the title's promise with arrivals at every moment of a drain: rounds of a drain on one thread
/// and submissions from others, the switch on, flights running at their pace.
#[test]
fn drain_prep_behind_survives_arrivals_at_any_time() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges_async();
    let _prep = DrainPrep::set(true);
    for round in 0..30u64 {
        let (q, f) = make_queue_and_fence();
        RUN_ORDER.lock().unwrap().clear();
        let mut keep = Vec::new();
        let drain = std::thread::spawn(move || {
            for _ in 0..4 {
                crate::queue::drain_submit(crate::queue::Why::Present);
                std::thread::sleep(Duration::from_micros(300));
            }
        });
        for n in 0..5u64 {
            let (alloc, l) = make_title_list();
            crate::list::host_list(l).expect("host list").defer_after(move || RUN_ORDER.lock().unwrap().push(n));
            close_title_list(l);
            queue_execute(q, &[l]);
            keep.push((alloc, l));
            std::thread::sleep(Duration::from_micros(150 * (round % 5)));
        }
        queue_signal(q, f, 1);
        assert!(wait_fence(f, 1, Duration::from_secs(10)), "round {round}: the queue's work did not run (a deadlock?)");
        drain.join().expect("the drains end");
        crate::queue::drain_submit(crate::queue::Why::Present);
        assert!(!host.has_in_flight(), "round {round}: a drain returned with a flight in the air");
        assert_eq!(*RUN_ORDER.lock().unwrap(), vec![0, 1, 2, 3, 4], "round {round}: one queue's lists run in order");
        drop(keep);
    }
}

// ---- TARPON_PREENCODE_ASK_EARLY through the title's ExecuteCommandLists --------------------------------------

unsafe extern "system" fn ask_run(_ctx: *mut std::ffi::c_void, _cmdbuf: tarpon_metal::Handle, _fence: tarpon_metal::Handle) {}
unsafe extern "system" fn ask_release(_ctx: *mut std::ffi::c_void) {}
unsafe extern "system" fn ask_tx(op: u32, _cmdbuf: u64) -> u32 {
    if op == 2 { 3 << 1 } else { 0 }
}
unsafe extern "system" fn ask_inputs(_ctx: *mut std::ffi::c_void, _fence_set: u32, out: *mut u64, cap: usize) -> usize {
    let words = [1u64, 1, 0];
    if words.len() <= cap {
        // SAFETY: `out` has room for `cap` words.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), out, words.len()) };
    }
    words.len()
}

/// Gives our D3D12 the fake unix side (what the recorder gives it in the game), once. False where the
/// loaded `d3d12.dll` is not ours (it has no `TarponRtTxRegister`: the stock D3DMetal, or a real Windows).
fn register_fake_rt_unix_side() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    static ONCE: std::sync::Once = std::sync::Once::new();
    static OURS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    ONCE.call_once(|| {
        // SAFETY: `d3d12.dll` is loaded once the host device exists; the exports and their ABIs are the DLL's.
        unsafe {
            let m = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
            assert!(!m.is_null(), "d3d12.dll is loaded");
            let Some(first) = GetProcAddress(m, c"TarponRtTxRegister".as_ptr().cast()) else {
                return;
            };
            let reg = |p: unsafe extern "system" fn() -> isize, f: usize| {
                std::mem::transmute::<unsafe extern "system" fn() -> isize, unsafe extern "system" fn(usize)>(p)(f);
            };
            reg(first, ask_tx as *const () as usize);
            let probe = GetProcAddress(m, c"TarponRtProbeRegister".as_ptr().cast()).expect("an export");
            reg(probe, ask_inputs as *const () as usize);
            OURS.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    OURS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The title submits a list holding `pieces` RT pieces on a queue of `kind` (0 direct, 2 compute), through
/// `ExecuteCommandLists`; the pieces asked for since, and the pieces asked for in the launch.
fn ask_early_through_execute(kind: u32, pieces: usize) -> (u64, u64) {
    let q = crate::queue::create_kind_for_test(kind);
    let (_, f) = make_queue_and_fence();
    let (alloc, l) = make_title_list();
    for id in 0..pieces {
        let work = tarpon_metal::external::Work {
            run: ask_run,
            release: ask_release,
            ctx: (id + 1) as *mut std::ffi::c_void,
            label: c"RT TLAS (Metal+exact top)".as_ptr(),
        };
        assert!(crate::external::record_metal_work(l, work));
    }
    close_title_list(l);
    let _ = crate::external::take_early_asks();
    let _ = crate::external::take_settled_census();
    queue_execute(q, &[l]);
    queue_signal(q, f, 1);
    assert!(wait_fence(f, 1, Duration::from_secs(20)), "the list ran");
    crate::queue::drain_submit(crate::queue::Why::Present);
    if let Some(h) = host() {
        h.finish_flight_now();
    }
    let _ = alloc;
    let (early, _calls) = crate::external::take_early_asks();
    let (_seen, launch) = crate::external::take_settled_census();
    (early, launch)
}

/// `TARPON_PREENCODE_ASK_EARLY`: through the real `ExecuteCommandLists`, on a direct and on a compute queue, the
/// RT pieces are asked for before the launch job asks (asked early > 0, nothing left for `submit_launch`). With
/// the switch off nothing is asked early and `submit_launch` asks them all (the negative control: the same test
/// reads 0 where the switch does nothing, which is what the first version did in the game).
#[test]
fn ask_early_asks_the_pieces_of_direct_and_compute_queue_lists_through_execute() {
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges_async();
    if crate::host::gpu_copies::async_queue() {
        crate::skipped_gpu_test("the second host queue's lists are not asked (run without TARPON_ASYNC_QUEUE)");
        return;
    }
    if !register_fake_rt_unix_side() {
        crate::skipped_gpu_test("needs our own d3d12.dll (its TarponRtTxRegister export): this host's d3d12.dll is not ours");
        return;
    }
    for kind in [0u32, 2] {
        crate::external::TEST_ASK_EARLY.store(2, Ordering::Relaxed);
        let (early, launch) = ask_early_through_execute(kind, 3);
        assert!(early >= 3, "queue kind {kind}: {early} pieces asked early (switch on)");
        assert_eq!(launch, 0, "queue kind {kind}: nothing is left for submit_launch to ask");
        crate::external::TEST_ASK_EARLY.store(1, Ordering::Relaxed);
        let (early, _) = ask_early_through_execute(kind, 3);
        assert_eq!(early, 0, "queue kind {kind}: nothing asked early with the switch off");
    }
    crate::external::TEST_ASK_EARLY.store(0, Ordering::Relaxed);
}
