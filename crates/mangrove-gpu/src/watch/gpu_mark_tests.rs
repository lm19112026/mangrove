//! Shaders' writes that leave the guards on ([`super::gpu_writes_guarded`],
//! `MANGROVE_GPU_WRITES_GUARDED=1`): a page shaders wrote in place is marked
//! changed in every tracker holding it, and at every address showing its
//! memory, and stays guarded, so the title's next write still faults and
//! the next take copies it with no protection call. Then what it costs
//! over frames against opening the guards (`bench_gpu_marks`, ignored).

use super::tests::{PROTECTS, free, pool, twin_views};
use super::*;

/// Shaders' writes leave the guards of `[at, at + len)` on while it lives.
struct Guarded(usize, usize);

impl Guarded {
    fn allow(at: usize, len: usize) -> Guarded {
        let range = (at / PAGE, (at + len).div_ceil(PAGE));
        GPU_GUARDED_TEST_PAGES.lock().unwrap().push(range);
        Guarded(range.0, range.1)
    }
}

impl Drop for Guarded {
    fn drop(&mut self) {
        let mut pages = GPU_GUARDED_TEST_PAGES.lock().unwrap();
        if let Some(i) = pages.iter().position(|&r| r == (self.0, self.1)) {
            pages.swap_remove(i);
        }
    }
}

fn write(at: usize, value: u32) {
    // SAFETY: memory of the test's; a guard's fault opens it.
    unsafe { (at as *mut u32).write_volatile(value) };
}

fn protects() -> usize {
    PROTECTS.with(std::cell::Cell::get)
}

/// Two pages shown at two addresses (as the runtime shows the title's
/// physical pages through a pool view and its heaps), a host copy at each
/// address and a texture's tracker at the first, all taken. Shaders write
/// the first page at the first address: every tracker of it, and the copy
/// at the other address, has it changed; with the switch its guards stay on
/// at both addresses, and the copy's next take copies it with no
/// protection call; without, the landing opens it and the take guards it
/// again. Either way the title's next write, at either address, reaches
/// the copies.
#[test]
fn shaders_writes_mark_every_tracker_and_leave_the_guards_on() {
    for guarded in [false, true] {
        let (base, other_at) = twin_views(2);
        let _allowed = guarded.then(|| {
            [
                Guarded::allow(base, 2 * PAGE),
                Guarded::allow(other_at, 2 * PAGE),
            ]
        });
        let copy = track_copy(base, 2 * PAGE, true).expect("tracked");
        let texture = track(base, 2 * PAGE, true).expect("tracked");
        let other = track_copy(other_at, 2 * PAGE, true).expect("tracked");
        for t in [&copy, &texture] {
            assert_eq!(t.take(base, base + 2 * PAGE), [(base, base + 2 * PAGE)]);
        }
        assert_eq!(
            other.take(other_at, other_at + 2 * PAGE),
            [(other_at, other_at + 2 * PAGE)]
        );
        assert!(
            read_only(base) && read_only(other_at),
            "guarded at both addresses"
        );

        notify_written(base + 256, 1024);
        let (p, q) = (base / PAGE, other_at / PAGE);
        assert!(
            copy.changed(p) && texture.changed(p),
            "{guarded}: the trackers there"
        );
        assert!(other.changed(q), "{guarded}: the copy at the other address");
        assert!(
            !copy.changed(p + 1) && !other.changed(q + 1),
            "{guarded}: not the next page"
        );
        assert_eq!(read_only(base), guarded, "guarded: the guard stays on");
        assert!(
            read_only(other_at),
            "{guarded}: the other address stays guarded"
        );

        let before = protects();
        assert_eq!(
            copy.take(base, base + 2 * PAGE),
            [(base, base + PAGE)],
            "{guarded}"
        );
        let calls = protects() - before;
        if guarded {
            assert_eq!(calls, 0, "guarded already: no protection call");
        } else {
            assert!(calls >= 1, "opened at the landing: guarded again");
        }
        assert!(read_only(base), "{guarded}: guarded after the take");
        assert_eq!(
            other.take(other_at, other_at + 2 * PAGE),
            [(other_at, other_at + PAGE)],
            "{guarded}"
        );
        assert_eq!(
            texture.take(base, base + 2 * PAGE),
            [(base, base + PAGE)],
            "{guarded}"
        );

        // The title writes at the other address: the fault marks both copies.
        write(other_at + 64, 7);
        assert!(
            copy.changed(p) && other.changed(q) && texture.changed(p),
            "{guarded}: the title's write"
        );
        assert_eq!(copy.take(base, base + 2 * PAGE), [(base, base + PAGE)]);
        // SAFETY: a page of ours.
        let seen = unsafe { ((base + 64) as *const u32).read_volatile() };
        assert_eq!(seen, 7, "one page at both addresses");
        drop((copy, texture, other));
    }
}

/// A take guarding a page while shaders' writes are marked keeps the guard
/// but leaves the page changed: what the GPU wrote may land after the
/// take's copy.
#[test]
fn a_take_guarding_meanwhile_leaves_the_page_changed() {
    let at = pool(1);
    let page = at / PAGE;
    let mut g = guards();
    g.guarding.insert(
        page,
        GuardOp {
            op_id: u64::MAX,
            reopen: false,
            skip_commit: false,
        },
    );
    mark_written_guarded(&mut g, page, page + 1, &[], Open::Own(Own::CopyBack));
    let op = g.guarding.remove(&page).expect("still guarding");
    drop(g);
    assert!(op.skip_commit && !op.reopen, "kept guarded, left changed");
    free(at);
}

/// A page the title's stores opened this frame is opened by shaders'
/// writes as before (the title is likely to write it again before the next
/// take); its neighbour, not written by the title, stays guarded.
#[test]
fn a_page_the_title_writes_is_opened_by_shaders_writes() {
    let base = pool(2);
    let _allowed = Guarded::allow(base, 2 * PAGE);
    let copy = track_copy(base, 2 * PAGE, true).expect("tracked");
    assert_eq!(copy.take(base, base + 2 * PAGE), [(base, base + 2 * PAGE)]);
    write(base + 8, 1);
    assert_eq!(copy.take(base, base + 2 * PAGE), [(base, base + PAGE)]);
    assert!(read_only(base) && read_only(base + PAGE), "both guarded");
    notify_written(base, 2 * PAGE);
    assert!(writable(base), "written by the title this frame: opened");
    assert!(
        read_only(base + PAGE),
        "not written by the title: left guarded"
    );
    assert_eq!(
        copy.take(base, base + 2 * PAGE),
        [(base, base + 2 * PAGE)],
        "both changed"
    );
    drop(copy);
    free(base);
}

/// After shaders' writes left a page guarded, the runtime maps other memory
/// there: the trackers see it changed, the take guards it again, and the
/// title's next write faults.
#[test]
fn a_mapping_after_shaders_writes_is_seen() {
    let base = pool(2);
    let _allowed = Guarded::allow(base, 2 * PAGE);
    let copy = track_copy(base, 2 * PAGE, true).expect("tracked");
    assert_eq!(copy.take(base, base + 2 * PAGE), [(base, base + 2 * PAGE)]);
    notify_written(base, PAGE);
    assert!(read_only(base), "left guarded");
    assert_eq!(copy.take(base, base + 2 * PAGE), [(base, base + PAGE)]);
    title_memory_remapped(base, PAGE);
    assert!(copy.changed(base / PAGE), "the mapping");
    assert_eq!(copy.take(base, base + 2 * PAGE), [(base, base + PAGE)]);
    assert!(read_only(base), "guarded again after the mapping");
    write(base + 32, 9);
    assert!(copy.changed(base / PAGE), "the title's write after it");
    drop(copy);
    free(base);
}

/// Frames in small, as Grand Theft Auto VI's world makes them: `COPIES`
/// windows of pages shown at two addresses, refreshed whole by each of
/// `SUBMISSIONS` submissions; after each, a landing marks `GPU_PAGES` pages
/// the shaders wrote in place (the same each frame, held by the windows);
/// the title writes `WRITTEN` other pages on a thread of its own. Per
/// frame: the landings' time, the refreshes' (takes and copies) and their
/// protection calls, the title's writes' time (its faults), pages copied.
fn gpu_frames(name: &str, guarded: bool) {
    const COPIES: usize = 8;
    const PAGES: usize = 64;
    const SUBMISSIONS: usize = 8;
    const GPU_PAGES: usize = 16;
    const WRITTEN: usize = 96;
    const FRAMES: usize = 24;
    let windows: Vec<(usize, usize)> = (0..COPIES).map(|_| twin_views(PAGES)).collect();
    let _allowed: Vec<Guarded> = if guarded {
        windows
            .iter()
            .flat_map(|&(a, b)| {
                [
                    Guarded::allow(a, PAGES * PAGE),
                    Guarded::allow(b, PAGES * PAGE),
                ]
            })
            .collect()
    } else {
        Vec::new()
    };
    let trackers: Vec<Tracked> = windows
        .iter()
        .map(|&(a, _)| track_copy(a, PAGES * PAGE, true).expect("tracked"))
        .collect();
    let mut host = vec![0u8; COPIES * PAGES * PAGE];
    // Shaders write pages in the windows' first quarters, at their first
    // address; the title writes in their second quarters, at the other.
    let gpu: Vec<usize> = (0..SUBMISSIONS * GPU_PAGES)
        .map(|i| windows[i % COPIES].0 + (i / COPIES % (PAGES / 4)) * PAGE + 256)
        .collect();
    let written: Vec<usize> = (0..WRITTEN)
        .map(|i| windows[i % COPIES].1 + (PAGES / 4 + i / COPIES % (PAGES / 4)) * PAGE + 128)
        .collect();
    let refresh_all = |host: &mut [u8]| -> usize {
        let mut pages = 0;
        for (c, (&(a, _), t)) in windows.iter().zip(&trackers).enumerate() {
            for (from, to) in t.take(a, a + PAGES * PAGE) {
                let dst = &mut host[c * PAGES * PAGE + (from - a)..][..to - from];
                // SAFETY: tracked pages of ours, mapped.
                dst.copy_from_slice(unsafe {
                    std::slice::from_raw_parts(from as *const u8, to - from)
                });
                pages += (to - from).div_ceil(PAGE);
            }
        }
        pages
    };
    refresh_all(&mut host);
    let (mut landing, mut refreshing, mut copied, mut calls) = (0.0, 0.0, 0usize, 0usize);
    let stop = std::sync::atomic::AtomicBool::new(false);
    let writes_done = AtomicU64::new(0);
    let write_ns = AtomicU64::new(0);
    std::thread::scope(|s| {
        s.spawn(|| {
            let mut v = 0u32;
            while !stop.load(Ordering::Relaxed) {
                for &at in &written {
                    v = v.wrapping_add(1);
                    let started = std::time::Instant::now();
                    write(at, v);
                    write_ns.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    writes_done.fetch_add(1, Ordering::Relaxed);
                    let pause = std::time::Instant::now();
                    while pause.elapsed() < std::time::Duration::from_micros(80) {
                        std::hint::spin_loop();
                    }
                }
            }
        });
        for _ in 0..FRAMES {
            for sub in 0..SUBMISSIONS {
                let submission = std::time::Instant::now();
                let started = std::time::Instant::now();
                let before = protects();
                copied += refresh_all(&mut host);
                calls += protects() - before;
                refreshing += started.elapsed().as_secs_f64() * 1e6;
                // The submission ran; its landing tells what shaders wrote.
                let started = std::time::Instant::now();
                let _back = own_write(Own::CopyBack);
                for &at in &gpu[sub * GPU_PAGES..(sub + 1) * GPU_PAGES] {
                    notify_written(at, 4096);
                }
                landing += started.elapsed().as_secs_f64() * 1e6;
                while submission.elapsed() < std::time::Duration::from_millis(1) {
                    std::hint::spin_loop();
                }
            }
            frame_end();
        }
        stop.store(true, Ordering::Relaxed);
    });
    let f = FRAMES as f64;
    let writes = writes_done.load(Ordering::Relaxed);
    let ns = write_ns.load(Ordering::Relaxed) as f64;
    eprintln!(
        "  {name}: landings {:.2} ms, refreshes {:.2} ms ({:.0} pages copied, {:.0} protection calls), \
         title thread {:.2} ms in its writes ({:.0} writes, {:.1} us each), a frame",
        landing / f / 1e3,
        refreshing / f / 1e3,
        copied as f64 / f,
        calls as f64 / f,
        ns / 1e6 / f,
        writes as f64 / f,
        ns / 1e3 / writes.max(1) as f64,
    );
    drop(trackers);
}

#[test]
fn notify_written_runs_batches_multiple_runs_in_guarded_and_open_modes() {
    for guarded in [false, true] {
        let (base, other_at) = twin_views(4);
        let _allowed = guarded.then(|| {
            [
                Guarded::allow(base, 4 * PAGE),
                Guarded::allow(other_at, 4 * PAGE),
            ]
        });
        let copy = track_copy(base, 4 * PAGE, true).expect("tracked");
        let other = track_copy(other_at, 4 * PAGE, true).expect("tracked");
        assert_eq!(copy.take(base, base + 4 * PAGE), [(base, base + 4 * PAGE)]);
        assert_eq!(
            other.take(other_at, other_at + 4 * PAGE),
            [(other_at, other_at + 4 * PAGE)]
        );
        // Page 2 had a recent CPU store so guarded mode still opens page 2,
        // while page 0 stays guarded.
        write(base + 2 * PAGE + 16, 42);
        assert_eq!(
            copy.take(base, base + 4 * PAGE),
            [(base + 2 * PAGE, base + 3 * PAGE)]
        );
        assert!(read_only(base) && read_only(base + 2 * PAGE));

        let _own = own_write(Own::CopyBack);
        // Batch: page 0 (guarded), empty run, page 2 (recently stored), page 3 (adjacent).
        notify_written_runs(&[
            (base, PAGE),
            (base + PAGE, 0),
            (base + 2 * PAGE, PAGE),
            (base + 3 * PAGE, PAGE),
        ]);
        let (p, q) = (base / PAGE, other_at / PAGE);
        assert!(
            copy.changed(p) && !copy.changed(p + 1) && copy.changed(p + 2) && copy.changed(p + 3)
        );
        assert!(
            other.changed(q)
                && !other.changed(q + 1)
                && other.changed(q + 2)
                && other.changed(q + 3)
        );
        assert_eq!(read_only(base), guarded, "page 0 guard matches mode");
        assert!(read_only(base + PAGE), "untouched page 1 stays guarded");
        assert!(
            !read_only(base + 2 * PAGE),
            "recently stored page 2 is opened"
        );
        assert_eq!(
            read_only(base + 3 * PAGE),
            guarded,
            "page 3 guard matches mode"
        );

        drop(copy);
        drop(other);
        free(base);
        free(other_at);
    }
}

#[test]
#[ignore = "times shaders' writes marking guarded pages over frames"]
fn bench_gpu_marks() {
    eprintln!(
        "shaders' writes over frames (8 windows of 64 pages shown at two addresses, 8 submissions refreshing them whole, \
         each landing 16 pages shaders wrote; the title writing 96 pages on its own thread):"
    );
    for round in 0..2 {
        for guarded in [false, true] {
            let name = format!(
                "round {round}, {}",
                if guarded {
                    "guards left on (MANGROVE_GPU_WRITES_GUARDED=1)"
                } else {
                    "guards opened"
                }
            );
            gpu_frames(&name, guarded);
        }
    }
}
