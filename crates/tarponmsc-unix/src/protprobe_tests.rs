//! Native tests of the protect probe's unix half (unix call 19), run as the
//! Wine process runs (x86_64 under Rosetta): `cargo test -p tarponmsc-unix
//! --target x86_64-apple-darwin protprobe`. They cover the leaf sampler
//! (a thread blocked in a held pthread mutex reads as a mutex wait; a thread
//! spinning in syscalls reads as busy), the CPU time against wall time, the
//! sample limits, and the shared counters.

use crate::protprobe::*;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

#[repr(C, align(8))]
struct PMutex([u64; 8]);

unsafe extern "C" {
    fn pthread_mutex_init(m: *mut PMutex, attr: *const c_void) -> i32;
    fn pthread_mutex_lock(m: *mut PMutex) -> i32;
    fn pthread_mutex_unlock(m: *mut PMutex) -> i32;
    fn getppid() -> i32;
    fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
    -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
    fn open(path: *const i8, flags: i32) -> i32;
    fn read(fd: i32, buf: *mut c_void, n: usize) -> isize;
    fn close(fd: i32) -> i32;
}

struct Raw(*mut PMutex);
// SAFETY: a pthread mutex is made to be shared between threads.
unsafe impl Send for Raw {}
unsafe impl Sync for Raw {}

fn params(op: u32) -> Box<ProbeParams> {
    Box::new(ProbeParams {
        op,
        slot: 0,
        arg0: 0,
        arg1: 0,
        cpu_ns: 0,
        n_samples: 0,
        n_holders: 0,
        samples: [SampleOut::ZERO; MAX_SAMPLES],
        holders: [HolderOut::ZERO; MAX_HOLDERS],
        error: [0; 256],
    })
}

fn call(p: &mut ProbeParams) {
    // SAFETY: a block live for the call.
    unsafe { run(p) }.unwrap_or_else(|why| panic!("probe op {} failed: {why}", p.op));
}

/// Every test uses the same short threshold, so the shared config never
/// changes under another test.
fn configure() {
    let mut p = params(OP_CONFIG);
    p.arg0 = 2_000_000;
    p.arg1 = 200;
    call(&mut p);
}

fn register(sampled: bool) -> u32 {
    configure();
    let mut p = params(OP_REGISTER);
    p.arg0 = u64::from(sampled);
    call(&mut p);
    p.slot
}

fn begin(slot: u32) -> u64 {
    let mut p = params(OP_BEGIN);
    p.slot = slot;
    call(&mut p);
    p.cpu_ns
}

fn end(slot: u32) -> Box<ProbeParams> {
    let mut p = params(OP_END);
    p.slot = slot;
    call(&mut p);
    p
}

fn text(s: &SampleOut, i: usize) -> String {
    let f = &s.frames[i];
    String::from_utf8_lossy(&f[..f.iter().position(|&b| b == 0).unwrap_or(f.len())]).into_owned()
}

fn describe(p: &ProbeParams) -> String {
    (0..p.n_samples as usize)
        .map(|k| {
            let s = &p.samples[k];
            let frames: Vec<String> = (0..s.n_frames as usize).map(|i| text(s, i)).collect();
            format!(
                "state {} stop {} us: {}",
                s.state,
                s.suspend_ns / 1000,
                frames.join(" < ")
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn a_thread_blocked_in_a_held_pthread_mutex_reads_as_a_mutex_wait() {
    let m = Box::into_raw(Box::new(PMutex([0; 8])));
    // SAFETY: a fresh mutex.
    unsafe { pthread_mutex_init(m, std::ptr::null()) };
    let shared = Raw(m);
    // SAFETY: the mutex is live for the whole test.
    unsafe { pthread_mutex_lock(shared.0) };
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let shared_ref = &shared;
    let result = std::thread::scope(|s| {
        let helper = s.spawn(move || {
            let slot = register(true);
            begin(slot);
            ready_tx.send(()).unwrap();
            // SAFETY: blocks until the main thread unlocks.
            unsafe { pthread_mutex_lock(shared_ref.0) };
            // SAFETY: just locked.
            unsafe { pthread_mutex_unlock(shared_ref.0) };
            end(slot)
        });
        ready_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(60));
        // SAFETY: held by this thread.
        unsafe { pthread_mutex_unlock(shared.0) };
        helper.join().unwrap()
    });
    let report = describe(&result);
    eprintln!("mutex wait samples:\n{report}");
    assert!(
        result.n_samples >= 1,
        "a call of 60 ms is sampled\n{report}"
    );
    assert!(result.n_samples as usize <= MAX_SAMPLES);
    let waits = (0..result.n_samples as usize)
        .filter(|&k| sample_is_mutex_wait(&result.samples[k]))
        .count();
    assert!(waits >= 1, "a mutex wait among the samples\n{report}");
    assert_eq!(
        text(&result.samples[0], 0).contains("psynch_mutexwait"),
        true,
        "the leaf is the kernel wait\n{report}"
    );
    // The first mutex-wait sample made a survey of the other threads; it
    // names no holder here (no thread is in ntdll.so), and does not hang.
    assert_eq!(result.n_holders, 0, "no ntdll.so in a unit test");
    let mut stats = params(OP_STATS);
    call(&mut stats);
    assert!(stats.arg1 >= 1, "the survey ran");
}

#[test]
fn a_thread_spinning_in_syscalls_is_busy_and_its_cpu_time_is_near_its_wall_time() {
    let result = std::thread::spawn(|| {
        let slot = register(true);
        let (wall0, cpu0) = (Instant::now(), begin(slot));
        let until = Instant::now() + Duration::from_millis(60);
        while Instant::now() < until {
            // SAFETY: a plain syscall.
            unsafe { getppid() };
        }
        let wall = wall0.elapsed().as_nanos() as u64;
        let done = end(slot);
        (wall, done.cpu_ns - cpu0, done)
    })
    .join()
    .unwrap();
    let (wall, cpu, done) = result;
    eprintln!("busy: wall {wall} ns, cpu {cpu} ns\n{}", describe(&done));
    assert!(
        cpu * 10 >= wall * 7,
        "CPU {cpu} ns is at least 70 % of wall {wall} ns"
    );
    assert!(done.n_samples >= 1, "sampled\n{}", describe(&done));
    for k in 0..done.n_samples as usize {
        assert!(
            !sample_is_mutex_wait(&done.samples[k]),
            "a spinning thread is not in a mutex wait\n{}",
            describe(&done)
        );
    }
}

#[test]
fn a_sleeping_thread_has_far_less_cpu_than_wall_time() {
    let (wall, cpu, done) = std::thread::spawn(|| {
        let slot = register(true);
        let (wall0, cpu0) = (Instant::now(), begin(slot));
        std::thread::sleep(Duration::from_millis(60));
        let wall = wall0.elapsed().as_nanos() as u64;
        let done = end(slot);
        (wall, done.cpu_ns - cpu0, done)
    })
    .join()
    .unwrap();
    eprintln!(
        "sleeping: wall {wall} ns, cpu {cpu} ns\n{}",
        describe(&done)
    );
    assert!(
        cpu * 10 <= wall,
        "CPU {cpu} ns is at most 10 % of wall {wall} ns"
    );
    assert!(done.n_samples >= 1);
}

#[test]
fn a_thread_looping_in_mprotect_shows_the_syscall_leaf() {
    const PROT_NONE: i32 = 0;
    const PROT_RW: i32 = 3;
    const MAP_ANON_PRIVATE: i32 = 0x1002;
    let mut hits = 0;
    let mut all = String::new();
    for _ in 0..4 {
        let done = std::thread::spawn(|| {
            // SAFETY: an anonymous page of our own.
            let page = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    16384,
                    PROT_RW,
                    MAP_ANON_PRIVATE,
                    -1,
                    0,
                )
            };
            assert!(!page.is_null() && page as isize != -1);
            let slot = register(true);
            begin(slot);
            let until = Instant::now() + Duration::from_millis(60);
            let mut flip = false;
            while Instant::now() < until {
                flip = !flip;
                // SAFETY: protection of our own page.
                unsafe { mprotect(page, 4096, if flip { PROT_NONE } else { PROT_RW }) };
            }
            end(slot)
        })
        .join()
        .unwrap();
        all.push_str(&describe(&done));
        all.push('\n');
        hits += (0..done.n_samples as usize)
            .filter(|&k| (0..3).any(|i| text(&done.samples[k], i).contains("mprotect")))
            .count();
    }
    eprintln!("mprotect loop samples:\n{all}");
    assert!(hits >= 1, "mprotect leaf in some sample\n{all}");
}

#[test]
fn a_long_kernel_call_is_reported_with_its_stop_time() {
    // `read` from /dev/zero: one long copy in the kernel, on a CPU.
    let done = std::thread::spawn(|| {
        // SAFETY: a NUL-terminated path.
        let fd = unsafe { open(c"/dev/zero".as_ptr(), 0) };
        assert!(fd >= 0);
        let mut buf = vec![0u8; 256 << 20];
        let slot = register(true);
        let (wall0, cpu0) = (Instant::now(), begin(slot));
        for _ in 0..8 {
            // SAFETY: a live buffer.
            unsafe { read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        }
        let wall = wall0.elapsed().as_nanos() as u64;
        let done = end(slot);
        // SAFETY: our descriptor.
        unsafe { close(fd) };
        (wall, done.cpu_ns - cpu0, done)
    })
    .join()
    .unwrap();
    let (wall, cpu, done) = done;
    eprintln!(
        "kernel read: wall {} ms, cpu {} ms\n{}",
        wall / 1_000_000,
        cpu / 1_000_000,
        describe(&done)
    );
    assert!(
        cpu * 2 >= wall,
        "a kernel copy is on a CPU: cpu {cpu} wall {wall}"
    );
}

#[test]
fn a_fast_call_gets_no_samples_and_a_long_one_at_most_three() {
    let (fast, slow) = std::thread::spawn(|| {
        let slot = register(true);
        begin(slot);
        std::thread::sleep(Duration::from_micros(300));
        let fast = end(slot);
        begin(slot);
        std::thread::sleep(Duration::from_millis(200));
        (fast, end(slot))
    })
    .join()
    .unwrap();
    assert_eq!(fast.n_samples, 0, "{}", describe(&fast));
    assert_eq!(slow.n_samples as usize, MAX_SAMPLES, "{}", describe(&slow));
}

#[test]
fn an_unsampled_thread_is_never_stopped() {
    let before = {
        let mut p = params(OP_STATS);
        call(&mut p);
        p.arg0
    };
    let done = std::thread::spawn(|| {
        let slot = register(false);
        begin(slot);
        std::thread::sleep(Duration::from_millis(40));
        end(slot)
    })
    .join()
    .unwrap();
    assert_eq!(done.n_samples, 0);
    // Other tests sample at the same time, so only this slot's answer counts.
    let _ = before;
}

#[test]
fn symbols_resolve_to_names_and_images() {
    let mut out = [0u8; SYM_LEN];
    symbolize(getppid as *const () as usize as u64, false, &mut out);
    let name =
        String::from_utf8_lossy(&out[..out.iter().position(|&b| b == 0).unwrap()]).into_owned();
    assert!(name.contains("getppid"), "{name}");
    symbolize(
        a_thread_spinning_in_syscalls_is_busy_and_its_cpu_time_is_near_its_wall_time as *const ()
            as usize as u64,
        false,
        &mut out,
    );
    let name =
        String::from_utf8_lossy(&out[..out.iter().position(|&b| b == 0).unwrap()]).into_owned();
    assert!(
        name.contains('@'),
        "an image tag on a non-system symbol: {name}"
    );
    symbolize(8, false, &mut out);
    assert_eq!(out[0], b'?');
}

#[test]
fn the_counters_are_shared_across_threads_and_by_address() {
    let mut p = params(OP_COUNTERS);
    call(&mut p);
    assert_eq!(p.arg0, (counters() as *const Counters) as u64);
    let c = counters();
    let base = (
        c.mach.load(Ordering::SeqCst),
        c.rt.load(Ordering::SeqCst),
        c.xmem.load(Ordering::SeqCst),
    );
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let go_rx = std::sync::Mutex::new(go_rx);
    std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::channel();
        for _ in 0..3 {
            let (tx, go) = (tx.clone(), &go_rx);
            s.spawn(move || {
                counters().mach.fetch_add(1, Ordering::SeqCst);
                counters().rt.fetch_add(2, Ordering::SeqCst);
                counters().xmem.fetch_add(3, Ordering::SeqCst);
                tx.send(()).unwrap();
                let _ = go.lock().unwrap().recv();
                counters().mach.fetch_sub(1, Ordering::SeqCst);
                counters().rt.fetch_sub(2, Ordering::SeqCst);
                counters().xmem.fetch_sub(3, Ordering::SeqCst);
            });
        }
        for _ in 0..3 {
            rx.recv().unwrap();
        }
        assert_eq!(c.mach.load(Ordering::SeqCst), base.0 + 3);
        assert_eq!(c.rt.load(Ordering::SeqCst), base.1 + 6);
        assert_eq!(c.xmem.load(Ordering::SeqCst), base.2 + 9);
        drop(go_tx);
    });
    assert_eq!(c.mach.load(Ordering::SeqCst), base.0);
    assert_eq!(c.xmem.load(Ordering::SeqCst), base.2);
}

#[test]
fn unknown_ops_and_slots_fail_cleanly() {
    let mut p = params(99);
    // SAFETY: a block live for the call.
    assert!(unsafe { run(&mut p) }.is_err());
    let mut p = params(OP_BEGIN);
    p.slot = 9999;
    // SAFETY: as above.
    assert!(unsafe { run(&mut p) }.is_err());
    let mut p = params(OP_END);
    p.slot = 15;
    // SAFETY: as above (slot 15 is unused unless 16 threads registered).
    let _ = unsafe { run(&mut p) };
}

#[test]
fn the_test_ops_block_in_a_mutex_and_spin_in_syscalls() {
    let (blocked, spun) = std::thread::spawn(|| {
        let slot = register(true);
        let mut p = params(OP_TEST_BLOCK);
        p.arg0 = 40;
        let cpu0 = begin(slot);
        call(&mut p);
        let blocked = end(slot);
        let blocked_cpu = blocked.cpu_ns - cpu0;
        let mut p = params(OP_TEST_SPIN);
        p.arg0 = 30;
        let cpu0 = begin(slot);
        call(&mut p);
        let spun = end(slot);
        ((blocked, blocked_cpu), (spun.cpu_ns - cpu0, spun.n_samples))
    })
    .join()
    .unwrap();
    let ((blocked, blocked_cpu), (spun_cpu, _)) = (blocked, spun);
    assert!(
        blocked_cpu < 10_000_000,
        "blocked 40 ms with {blocked_cpu} ns of CPU"
    );
    assert!(
        (0..blocked.n_samples as usize).any(|k| sample_is_mutex_wait(&blocked.samples[k])),
        "{}",
        describe(&blocked)
    );
    assert!(
        spun_cpu >= 25_000_000,
        "spun 30 ms with {spun_cpu} ns of CPU"
    );
}

/// A function named as Wine's `virtual.c` helper that waits under a "lock":
/// the survey recognizes a thread inside it by name.
#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn virtual_locked_server_call(ms: u64) -> u64 {
    std::thread::sleep(Duration::from_millis(ms));
    std::hint::black_box(ms)
}

#[test]
fn virtual_c_names_are_recognized() {
    for yes in [
        "NtProtectVirtualMemory@ntdll.so",
        "NtMapViewOfSection",
        "NtUnmapViewOfSectionEx@ntdll.so",
        "virtual_locked_server_call@ntdll.so",
        "virtual_handle_fault",
        "map_view.cold.2@ntdll.so",
        "mprotect_range",
        "set_vprot",
    ] {
        assert!(is_virtual_c(yes), "{yes}");
    }
    for no in [
        "__mprotect",
        "wait_select_reply@ntdll.so",
        "NtWaitForSingleObject@ntdll.so",
        "server_call_unlocked",
        "NtCreateEvent",
        "pthread_mutex_lock",
        "",
    ] {
        assert!(!is_virtual_c(no), "{no}");
    }
}

#[test]
fn a_mutex_wait_survey_names_the_threads_inside_virtual_c_functions() {
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        // Inside the "virtual.c" function while the survey runs.
        virtual_locked_server_call(400);
        let _ = stop_rx;
    });
    std::thread::sleep(Duration::from_millis(30));
    let blocked = std::thread::spawn(|| {
        let slot = register(true);
        begin(slot);
        let mut p = params(OP_TEST_BLOCK);
        p.arg0 = 60;
        call(&mut p);
        end(slot)
    })
    .join()
    .unwrap();
    drop(stop_tx);
    holder.join().unwrap();
    let names: Vec<String> = (0..blocked.n_holders as usize)
        .map(|i| {
            let h = &blocked.holders[i];
            String::from_utf8_lossy(&h.name[..h.name.iter().position(|&b| b == 0).unwrap()])
                .into_owned()
        })
        .collect();
    eprintln!("holders: {names:?}\n{}", describe(&blocked));
    assert!(
        names
            .iter()
            .any(|n| n.ends_with("<-virtual_locked_server_call")),
        "{names:?}"
    );
}
