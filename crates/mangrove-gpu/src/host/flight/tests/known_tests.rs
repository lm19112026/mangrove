//! The [`Known`] rules (`MANGROVE_MEMORY_READS_KNOWN`,
//! `MANGROVE_READ_BACK_KNOWN`, `MANGROVE_BOTTOM_OF_PIPE_KNOWN`), each with
//! the rule off and on: the next submission reads what the flight ahead of
//! it wrote (the same values both ways, landing it first), and one reading
//! something else is launched behind it, two in the air, only with the
//! rule. Need the host GPU (Wine), as the other flight tests.

use super::*;

/// 64 KiB of write-tracked title memory (a write-watched pool, registered
/// as a title buffer) and its copy, taken: clean until the title (or a
/// landing) writes it. Never released, as the other flight tests' title
/// memory: freed, its address would come back to a later test with this
/// copy's tracker still over it while lists aging for reuse hold the copy.
fn tracked_page() -> (usize, Arc<crate::shadow::Shadow>) {
    let page = crate::watch::PAGE;
    let p = crate::watch::tests::pool(1);
    crate::shadow::register(p, p as u64, page as u64);
    let copy = crate::shadow::find(p as u64, page as u64).expect("a copy");
    copy.update(p, page);
    (p, copy)
}

fn blocked_counts() -> Vec<u64> {
    BLOCKED.iter().map(|a| a.load(Ordering::Relaxed)).collect()
}

/// What a flight's landing writes on the CPU into `at` in the test below.
#[derive(Clone, Copy, Debug)]
enum LandingWrite {
    /// A bottom-of-pipe write.
    BottomOfPipe,
    /// A texture read back into a title buffer: the footprint's rows are
    /// written at the landing (`crate::list::read_back`).
    ReadBack,
}

/// N writes `value` into a host copy's memory at its landing; N+1 writes
/// another buffer; N+2 refreshes the copy over the bytes and copies them
/// out. Off: N+1 is prepared after N landed (N's writes are not known).
/// On: N+1 is launched behind N (two in the air) while N holds the copy as
/// written; N+2's refresh meets N's bytes and lands both first. Both ways
/// N+2 reads `value`, and the copy is clean again once N's list let go.
fn landing_write_once(host: &Host, kind: LandingWrite, on: bool) -> bool {
    let page = crate::watch::PAGE;
    crate::resource::evict_unused();
    let (b, b_copy) = tracked_page();
    let tracked = b_copy.clean();
    assert!(
        tracked,
        "write-watched memory is tracked, and taken by its copy"
    );
    let at = b + 0x40;
    let value = 0x7C7C_0001_u64 + on as u64;
    let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
    let (beside, beside_ptr) = host.mapped_buffer(64, true).expect("beside");
    let (before, blocked_before) = (ahead_counts(), blocked_counts());

    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    let a = Arc::new(host.new_list().expect("a list"));
    match kind {
        LandingWrite::BottomOfPipe => a.defer_write(at as *mut u8, Written::Value(value), 8),
        LandingWrite::ReadBack => a.defer_footprint_readback((at, at + 8), move || {
            let _writing = crate::watch::writing(at, 8);
            // SAFETY: the test's title memory, alive until it is freed.
            unsafe { (at as *mut u64).write_volatile(value) };
        }),
    }
    a.keep(&out);
    a.close();
    host.execute_flight1(vec![a.clone()], vec![]);
    let first = flights_in_air(host) == 1;
    // Held as written while the list holds the write to come.
    let held = !on || !tracked || !b_copy.clean();

    host.execute_flight1(vec![quiet_copy(host, 0x0c0c_0c0c, &beside)], vec![]);
    let (mid, blocked_mid) = (ahead_counts(), blocked_counts());
    let delta = |c: &[u64], b: &[u64], i: usize| c[i] - b[i];
    let launched_behind = flights_in_air(host) == 2 && delta(&mid, &before, 1) == 1;
    let unknown = Blocked::Unknown as usize
        + match kind {
            LandingWrite::BottomOfPipe => Unknown::BottomOfPipe,
            LandingWrite::ReadBack => Unknown::ReadBack,
        } as usize;
    let told = if on {
        delta(&blocked_mid, &blocked_before, Blocked::Behind as usize) == 1
    } else {
        delta(&blocked_mid, &blocked_before, unknown) == 1
    };
    let second = if on {
        launched_behind
    } else {
        !launched_behind && flights_in_air(host) == 1
    };

    host.execute_flight1(vec![reads(host, &b_copy, at as u64, &out)], vec![]);
    let after = ahead_counts();
    let landed_for_it = !on || delta(&after, &mid, 2 + Early::Overlap as usize) == 1;

    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: the flights have landed; valid title memory and mapped buffers.
    unsafe {
        assert_eq!(
            (at as *const u64).read_volatile(),
            value,
            "{kind:?}: the landing's write"
        );
        assert_eq!(
            out_ptr.cast::<u32>().read_volatile(),
            value as u32,
            "{kind:?}: N+2 read it"
        );
        assert_eq!(beside_ptr.cast::<u32>().read_volatile(), 0x0c0c_0c0c);
    }
    // Its list reset, the copy is as its tracker says again.
    a.reset();
    b_copy.update(b, page);
    assert!(
        !tracked || b_copy.clean(),
        "{kind:?}: clean once the list let go of it"
    );
    first && held && second && told && landed_for_it
}

fn landing_write(kind: LandingWrite, rule: Known) {
    let Some(host) = host() else {
        return;
    };
    for on in [false, true] {
        let _mode = ModeGuard::with_prep_ranges();
        let _known = KnownGuard::set(&[rule][..usize::from(on)]);
        // Three in the air: the third's refresh, not the window, lands the
        // first.
        with_max_flights(4, || until_taken(|| landing_write_once(host, kind, on)));
    }
}

/// `MANGROVE_BOTTOM_OF_PIPE_KNOWN`: a bottom-of-pipe write into a host copy
/// is a landing write of known bytes.
#[test]
fn a_bottom_of_pipe_write_into_a_copy_is_a_known_write() {
    landing_write(LandingWrite::BottomOfPipe, Known::BottomOfPipe);
}

/// `MANGROVE_READ_BACK_KNOWN`: a texture read back into a title buffer is a
/// landing write of the footprint's bytes.
#[test]
fn a_texture_read_back_into_a_buffer_is_a_known_write() {
    landing_write(LandingWrite::ReadBack, Known::ReadBack);
}

/// One rule does not make the other's write known: a bottom-of-pipe write
/// with only `MANGROVE_READ_BACK_KNOWN` keeps the next preparation after the
/// landing.
#[test]
fn each_rule_knows_its_own_write_only() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    let _known = KnownGuard::set(&[Known::ReadBack, Known::MemoryReads]);
    until_taken(|| {
        crate::resource::evict_unused();
        let (b, b_copy) = tracked_page();
        let (beside, _) = host.mapped_buffer(64, true).expect("beside");
        let blocked = blocked_counts();
        TEST_PAUSE_LANDING.store(true, Ordering::Release);
        let a = Arc::new(host.new_list().expect("a list"));
        a.defer_write((b + 8) as *mut u8, Written::Value(5), 8);
        a.close();
        host.execute_flight1(vec![a.clone()], vec![]);
        let first = flights_in_air(host) == 1;
        host.execute_flight1(vec![quiet_copy(host, 1, &beside)], vec![]);
        let kept = flights_in_air(host) == 1;
        let told = blocked_counts()[Blocked::Unknown as usize + Unknown::BottomOfPipe as usize]
            - blocked[Blocked::Unknown as usize + Unknown::BottomOfPipe as usize]
            == 1;
        TEST_PAUSE_LANDING.store(false, Ordering::Release);
        host.finish_flight_now();
        a.reset();
        drop(b_copy);
        first && kept && told
    });
}

/// `MANGROVE_MEMORY_READS_KNOWN`: a list whose programs using title memory
/// through a page table only read there, as their pipelines tell, marks
/// nothing and writes nothing at its landing but reads the table; one with
/// a storing program, or with the rule off, writes at addresses known only
/// at its landing. The lists are bound to our view heap's table as `draw`
/// binds them and not launched: a flight of one refreshes, and arms, every
/// copy the table names, the other tests' among them, which broke the
/// flight tests after it (their refreshes read zeros).
#[test]
fn a_list_only_reading_title_memory_writes_nothing_unknown() {
    let Some(host) = host() else {
        return;
    };
    // Our view heap's page table is the memory tests' too.
    let _one = crate::memory::tests::gpu_test_lock();
    // The arena of direct memory is up or not while this runs: a direct test
    // on another thread would make the copy-backs known (direct memory's
    // rule), and the unknown this test asserts would not be. The rule rides
    // crate::direct::enabled() (the switch), not the arena's having mirrored:
    // with direct memory on, the title-memory programs' copy-backs count as
    // known writes and every case's landing is known, its marks going whole
    // with the copies the page tables name -- so the test asserts both worlds.
    let _serial = crate::host::direct_tests::SERIAL
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _mode = ModeGuard::with_prep_ranges();
    let direct = crate::direct::enabled();
    for (on, stores) in [(false, false), (true, false), (true, true)] {
        let _known = KnownGuard::set(&[Known::MemoryReads][..usize::from(on)]);
        let a = host.new_list().expect("a list");
        let _map = crate::memory::bind(&a, crate::memory::OURS).expect("a page table");
        a.note_memory_program(stores);
        a.close();
        let reads_only = on && !stores;
        assert_eq!(a.marks_writes(), !reads_only, "on {on}, stores {stores}");
        let mut w = Writes::default();
        match a.ahead_writes(&mut w, false) {
            Ok(()) => {
                assert!(reads_only || direct, "on {on}, stores {stores}: known");
                let w = w.behind();
                assert!(w.tables, "the page tables go with it");
                assert_eq!(w.marks, a.marks_writes());
                if !direct {
                    // Without direct memory only a reading list's landing
                    // is known, and it writes nothing: the clean w is the
                    // point. With direct memory a storing list's marks go
                    // whole behind() (the copies the page tables name, the
                    // marked extents of the process), so the w carries them.
                    assert!(w.spans.is_empty() && w.written.is_empty());
                }
            }
            Err(why) => {
                assert!(!reads_only && !direct, "a reading list unknown");
                assert_eq!(why, Unknown::MemoryStores);
            }
        }
        a.reset();
    }
    // A table bound with no pipeline telling counts as storing.
    let _known = KnownGuard::set(&[Known::MemoryReads]);
    let a = host.new_list().expect("a list");
    let _map = crate::memory::bind(&a, crate::memory::OURS).expect("a page table");
    a.close();
    assert!(a.marks_writes());
    let mut w = Writes::default();
    match a.ahead_writes(&mut w, false) {
        Ok(()) => {
            // With direct memory the table's copy-backs count as known: the
            // no-pipeline marks go with the copies the table names, and
            // behind() carries the marked extents of the process.
            assert!(direct, "a no-pipeline table known");
            let w = w.behind();
            assert!(w.tables && w.marks);
        }
        Err(why) => {
            assert!(!direct, "a no-pipeline table unknown");
            assert_eq!(why, Unknown::MemoryStores);
        }
    }
    a.reset();
}

/// While a flight reading page tables is in the air
/// (`MANGROVE_MEMORY_READS_KNOWN`), a preparation behind it rewrites none:
/// `memory::prepare` refuses where the table is to be rewritten (a copy
/// made since) and leaves it as it is, for the caller to land the flight
/// first (`flight::before_table_rewrite`). The flights in the air pass the
/// tables on to the preparation behind them.
#[test]
fn a_page_table_a_flight_ahead_reads_is_not_rewritten() {
    let Some(host) = host() else {
        return;
    };
    let _one = crate::memory::tests::gpu_test_lock();
    let a = host.new_list().expect("a list");
    let _map = crate::memory::bind(&a, crate::memory::OURS).expect("a page table");
    a.close();
    // A copy made: the table is to be rewritten.
    let (_p, _copy) = tracked_page();
    assert!(
        !crate::memory::prepare(crate::memory::OURS, true, |_, _, _| panic!("nothing asked")),
        "refused while kept"
    );
    a.reset();
    let (mut ahead, mut other) = (Writes::default(), Writes::default());
    ahead.tables();
    other.span(0x1000, 0x2000);
    other.merge(&ahead);
    assert!(
        other.behind().tables,
        "the tables of every flight in the air"
    );
    assert!(!Writes::default().behind().tables);
}

/// `MANGROVE_FLY_BEHIND`'s line counts every launched flight once, by the
/// first thing that kept it from launching behind the one in the air.
#[test]
fn the_blocker_line_counts_each_flight_once() {
    let Some(host) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges();
    let _known = KnownGuard::set(&[]);
    let (out, _) = host.mapped_buffer(64, true).expect("out");
    let _ = blocked_line(1.0);
    for n in 0..3 {
        host.execute_flight1(vec![quiet_copy(host, n, &out)], vec![]);
    }
    host.finish_flight_now();
    let line = blocked_line(1.0).expect("a line with the rules' test switch set");
    assert!(
        line.starts_with("flights launched per frame 3.0:"),
        "{line}"
    );
    assert!(
        blocked_counts().iter().all(|&n| n == 0),
        "taken by the line"
    );
}

/// With direct title memory (`crate::direct`), the title-memory programs'
/// copy-backs count as known writes, not as after-work at unknown
/// addresses: a list whose after-work is only the copy-backs of its
/// page-table programs has known landing writes, and the copies the page
/// tables name go whole; the next submission does not settle for them.
/// Without direct memory, the storing list's copy-backs keep it unknown
/// (`Unknown::MemoryStores`), as before.
#[test]
fn copy_backs_over_direct_memory_are_known_writes() {
    let Some(host) = host() else {
        return;
    };
    // Our view heap's page table is the memory tests' too, and the arena of
    // direct memory is up or not while this runs (a direct test on another
    // thread would make the copy-backs known).
    let _one = crate::memory::tests::gpu_test_lock();
    let _serial = crate::host::direct_tests::SERIAL
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _mode = ModeGuard::with_prep_ranges();
    let _known = KnownGuard::set(&[Known::MemoryReads]);
    // Without direct memory: unknown, as before.
    crate::direct::TEST_DIRECT.with(|c| c.set(Some(false)));
    let a = host.new_list().expect("a list");
    let _map = crate::memory::bind(&a, crate::memory::OURS).expect("a page table");
    a.note_memory_program(true);
    a.close();
    assert_eq!(
        a.ahead_writes(&mut Writes::default(), false),
        Err(Unknown::MemoryStores),
        "a storing list's copy-backs without direct memory"
    );
    a.reset();
    // With direct memory on this thread and the arena live: known.
    crate::direct::TEST_DIRECT.with(|c| c.set(Some(true)));
    if !crate::direct::enabled() {
        crate::direct::TEST_DIRECT.with(|c| c.set(None));
        return;
    }
    // SAFETY: a fresh read-write allocation of ours, one page of title
    // memory backed by GPU heaps so the arena is live.
    let at = unsafe {
        windows_sys::Win32::System::Memory::VirtualAlloc(
            std::ptr::null(),
            crate::watch::PAGE,
            windows_sys::Win32::System::Memory::MEM_RESERVE
                | windows_sys::Win32::System::Memory::MEM_COMMIT,
            windows_sys::Win32::System::Memory::PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(at, 0, "memory");
    assert!(
        crate::direct::back(at, crate::watch::PAGE),
        "backed by GPU heaps"
    );
    let a = host.new_list().expect("a list");
    let _map = crate::memory::bind(&a, crate::memory::OURS).expect("a page table");
    a.note_memory_program(true);
    a.close();
    let mut w = Writes::default();
    a.ahead_writes(&mut w, false)
        .expect("known with direct memory");
    let w = w.behind();
    assert!(w.tables, "the page tables go with it");
    // The copies the page tables name go whole. The view heap's table of
    // this process names none (its copies are the shadows live when it is
    // first built, and the bare test leaves none of its own); where a table
    // names copies, they are whole.
    crate::memory::copies(crate::memory::OURS, |copy| {
        assert!(
            w.whole.contains(&(std::sync::Arc::as_ptr(copy) as usize)),
            "the copy the page table names goes whole"
        );
    });
    a.reset();
    crate::direct::released(at, 0);
    // SAFETY: ours.
    unsafe {
        windows_sys::Win32::System::Memory::VirtualFree(
            at as *mut _,
            0,
            windows_sys::Win32::System::Memory::MEM_RELEASE,
        )
    };
    crate::direct::TEST_DIRECT.with(|c| c.set(None));
    crate::direct::reset_for_tests();
}
