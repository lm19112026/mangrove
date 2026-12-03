//! The [`Known`] rules (`VICTORY_MEMORY_READS_KNOWN`,
//! `VICTORY_READ_BACK_KNOWN`, `VICTORY_BOTTOM_OF_PIPE_KNOWN`), each with
//! the rule off and on: the next submission reads what the flight ahead of
//! it wrote (the same values both ways, landing it first), and one reading
//! something else is launched behind it, two in the air, only with the
//! rule. Need the host GPU (Wine), as the other flight tests.

use super::*;

/// 64 KiB of write-tracked title memory (a write-watched pool, registered
/// as a title buffer) and its copy, taken: clean until the title (or a
/// landing) writes it.
fn tracked_page() -> (usize, Arc<crate::shadow::Shadow>) {
    let page = crate::watch::PAGE;
    let p = crate::watch::tests::pool(1);
    crate::shadow::register(p, p as u64, page as u64);
    let copy = crate::shadow::find(p as u64, page as u64).expect("a copy");
    copy.update(p, page);
    (p, copy)
}

fn let_go(p: usize, copy: Arc<crate::shadow::Shadow>) {
    crate::shadow::unregister(p, p as u64);
    drop(copy);
    crate::watch::tests::free(p);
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
    let_go(b, b_copy);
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

/// `VICTORY_BOTTOM_OF_PIPE_KNOWN`: a bottom-of-pipe write into a host copy
/// is a landing write of known bytes.
#[test]
fn a_bottom_of_pipe_write_into_a_copy_is_a_known_write() {
    landing_write(LandingWrite::BottomOfPipe, Known::BottomOfPipe);
}

/// `VICTORY_READ_BACK_KNOWN`: a texture read back into a title buffer is a
/// landing write of the footprint's bytes.
#[test]
fn a_texture_read_back_into_a_buffer_is_a_known_write() {
    landing_write(LandingWrite::ReadBack, Known::ReadBack);
}

/// One rule does not make the other's write known: a bottom-of-pipe write
/// with only `VICTORY_READ_BACK_KNOWN` keeps the next preparation after the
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
        let_go(b, b_copy);
        first && kept && told
    });
}

/// N binds the page table of our view heap for a program that, as its
/// pipeline tells, stores there (`stores`) or only reads; N+1 writes
/// another buffer; N+2 binds the same table after a copy was made (the
/// table is to be rewritten). Off, or with a storing program: N's
/// copy-back after it writes at addresses known only at its landing, and
/// N+1 is prepared after it landed. On with a reading program: N+1 flies
/// behind it, and N+2's preparation lands it before rewriting the table N
/// reads.
fn memory_reads_once(host: &Host, on: bool, stores: bool) -> bool {
    crate::resource::evict_unused();
    let (out, out_ptr) = host.mapped_buffer(64, true).expect("out");
    let (beside, beside_ptr) = host.mapped_buffer(64, true).expect("beside");
    let (before, blocked_before) = (ahead_counts(), blocked_counts());

    TEST_PAUSE_LANDING.store(true, Ordering::Release);
    let a = Arc::new(host.new_list().expect("a list"));
    let _map = crate::memory::bind(&a, crate::memory::OURS).expect("a page table");
    a.note_memory_program(stores);
    let (src, src_ptr) = host.upload_buffer(64).expect("upload buffer");
    // SAFETY: mapped 64-byte upload buffer.
    unsafe { src_ptr.cast::<u32>().write_volatile(0x3131_0001) };
    a.copy_buffer(&out, 0, &src, 0, 4);
    a.keep(&src);
    a.keep(&out);
    a.close();
    let reads_only = on && !stores;
    assert_eq!(
        a.marks_writes(),
        !reads_only,
        "a program only reading writes nothing unknown"
    );
    host.execute_flight1(vec![a], vec![]);
    let first = flights_in_air(host) == 1;

    host.execute_flight1(vec![quiet_copy(host, 0x3131_0002, &beside)], vec![]);
    let (mid, blocked_mid) = (ahead_counts(), blocked_counts());
    let behind = flights_in_air(host) == 2 && mid[1] - before[1] == 1;
    let told = if reads_only {
        blocked_mid[Blocked::Behind as usize] - blocked_before[Blocked::Behind as usize] == 1
    } else {
        let u = Blocked::Unknown as usize + Unknown::MemoryStores as usize;
        blocked_mid[u] - blocked_before[u] == 1
    };

    // A copy made since: the table is to be rewritten.
    let (p, copy) = tracked_page();
    let c = Arc::new(host.new_list().expect("a list"));
    let _map = crate::memory::bind(&c, crate::memory::OURS).expect("a page table");
    c.note_memory_program(false);
    c.close();
    host.execute_flight1(vec![c], vec![]);
    let after = ahead_counts();
    let tables = after[2 + Early::Tables as usize] - mid[2 + Early::Tables as usize];

    TEST_PAUSE_LANDING.store(false, Ordering::Release);
    host.finish_flight_now();
    // SAFETY: the flights have landed.
    unsafe {
        assert_eq!(out_ptr.cast::<u32>().read_volatile(), 0x3131_0001);
        assert_eq!(beside_ptr.cast::<u32>().read_volatile(), 0x3131_0002);
    }
    let_go(p, copy);
    let decided = if reads_only {
        behind && tables == 1
    } else {
        !behind && tables == 0
    };
    first && told && decided
}

/// `VICTORY_MEMORY_READS_KNOWN`: programs using title memory through a page
/// table none of which stores there write nothing at the landing.
#[test]
fn a_flight_only_reading_title_memory_writes_nothing_unknown() {
    let Some(host) = host() else {
        return;
    };
    for (on, stores) in [(false, false), (true, false), (true, true)] {
        let _mode = ModeGuard::with_prep_ranges();
        let _known = KnownGuard::set(if on { &[Known::MemoryReads] } else { &[] });
        with_max_flights(4, || until_taken(|| memory_reads_once(host, on, stores)));
    }
}

/// `VICTORY_FLY_BEHIND`'s line counts every launched flight once, by the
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
