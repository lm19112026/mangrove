//! Hot heap pages ([`super::hot_heap_pages`]): a page a descriptor heap's
//! tracker holds (with host copies or alone) and the title writes again
//! soon after a take goes hot, stays open and is in every take of every
//! tracker holding it, so no write goes unseen and none faults; a texture's
//! staging over it cools it. Without the switch the same writes fault and
//! the trackers see the same pages.

use super::*;

/// The three tests share the guards and the frame counter: a sibling's
/// `frame_end()` landing between two frames of this test (the tests run two
/// at a time) would slip a frame into [`super::note_opened`]'s "two frames
/// running" window, and the page would not go hot. They run one at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Lets the pages of `[at, at + len)` go hot where a heap holds them, while
/// it lives.
struct HeapHot(usize, usize);

impl HeapHot {
    fn allow(at: usize, len: usize) -> HeapHot {
        let range = (at / PAGE, (at + len).div_ceil(PAGE));
        HOT_HEAP_TEST_PAGES.lock().unwrap().push(range);
        HeapHot(range.0, range.1)
    }
}

impl Drop for HeapHot {
    fn drop(&mut self) {
        let mut pages = HOT_HEAP_TEST_PAGES.lock().unwrap();
        if let Some(i) = pages.iter().position(|&r| r == (self.0, self.1)) {
            pages.swap_remove(i);
        }
        drop(pages);
        let mut g = guards();
        cool(&mut g, self.0, self.1);
    }
}

fn hot(at: usize) -> bool {
    guards().hot.contains_key(&(at / PAGE))
}

/// A chunk's footer, as the title's allocator writes it at the end of each
/// 64 KiB chunk of its descriptor-table arena.
fn footer(page: usize, value: u64) {
    // SAFETY: the test's memory; a guard's fault opens it.
    unsafe { ((page + PAGE - 0x18) as *mut u64).write_volatile(value) };
}

/// A heap over two pages and a host copy over the first, both taken.
struct Scene {
    p: usize,
    heap: Tracked,
    copy: Tracked,
}

fn scene() -> Scene {
    let p = tests::pool(2);
    let heap = track_heap(p, 2 * PAGE, true).expect("pool memory is tracked");
    let copy = track_copy(p, PAGE, true).expect("pool memory is tracked");
    let _ = heap.take(p, p + 2 * PAGE);
    let _ = copy.take(p, p + PAGE);
    Scene { p, heap, copy }
}

/// Three frames of a footer write into each page, a heap sync's take after
/// each, and the copy's take: what each take returned, and whether each
/// write found its page open (no fault).
fn frames(s: &Scene) -> (Vec<Vec<(usize, usize)>>, Vec<bool>) {
    let (mut taken, mut open) = (Vec::new(), Vec::new());
    for frame in 0..3u64 {
        for k in 0..2 {
            let page = s.p + k * PAGE;
            open.push(writable(page));
            footer(page, 0x5157_0000 + frame * 2 + k as u64);
        }
        let rel = |runs: Vec<(usize, usize)>| {
            runs.into_iter()
                .map(|(a, b)| (a - s.p, b - s.p))
                .collect::<Vec<_>>()
        };
        taken.push(rel(s.heap.take(s.p, s.p + 2 * PAGE)));
        taken.push(rel(s.copy.take(s.p, s.p + PAGE)));
        frame_end();
    }
    (taken, open)
}

#[test]
fn heap_pages_written_every_frame_go_hot_and_every_take_has_them() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // Without the switch: every first write of a frame faults.
    let guarded = scene();
    let (taken_guarded, open_guarded) = frames(&guarded);
    assert!(
        open_guarded.iter().all(|&o| !o),
        "each write found its page guarded: {open_guarded:?}"
    );
    assert!(!hot(guarded.p) && !hot(guarded.p + PAGE));

    // With it: the second write of a page within a frame running makes it
    // hot; from then on it is open, and every take has it.
    let s = scene();
    let _hot = HeapHot::allow(s.p, 2 * PAGE);
    let (taken, open) = frames(&s);
    assert!(hot(s.p) && hot(s.p + PAGE), "both pages hot");
    assert_eq!(&open[..2], [false, false], "the first frame's writes fault");
    assert!(
        open[4..].iter().all(|&o| o),
        "from the third frame on they find the page open: {open:?}"
    );
    // The trackers see every write, as with the guards.
    assert_eq!(taken, taken_guarded, "the same pages taken as changed");
    // And a write with no take between: the next takes have it.
    footer(s.p, 9);
    assert_eq!(s.heap.take(s.p, s.p + 2 * PAGE), [(s.p, s.p + 2 * PAGE)]);
    assert_eq!(s.copy.take(s.p, s.p + PAGE), [(s.p, s.p + PAGE)]);
    assert!(writable(s.p) && writable(s.p + PAGE), "left open");
    drop((s.heap, s.copy, guarded.heap, guarded.copy));
    tests::free(s.p);
    tests::free(guarded.p);
}

#[test]
fn a_textures_staging_keeps_heap_pages_guarded() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let s = scene();
    let _hot = HeapHot::allow(s.p, 2 * PAGE);
    let _ = frames(&s);
    assert!(hot(s.p));
    // A texture's tracker over the first page: cooled, and guarded at the
    // next take.
    let texture = track(s.p, PAGE, true).expect("tracked");
    assert!(!hot(s.p), "cooled by the texture's tracker");
    assert!(hot(s.p + PAGE), "the other page stays hot");
    let _ = s.heap.take(s.p, s.p + 2 * PAGE);
    let _ = s.copy.take(s.p, s.p + PAGE);
    let _ = texture.take(s.p, s.p + PAGE);
    assert!(read_only(s.p), "guarded again");
    // Written twice more: it does not go hot while the texture holds it.
    for _ in 0..2 {
        footer(s.p, 1);
        let _ = s.heap.take(s.p, s.p + 2 * PAGE);
        let _ = texture.take(s.p, s.p + PAGE);
    }
    assert!(!hot(s.p));
    assert!(texture.changed(s.p / PAGE) || read_only(s.p));
    drop((texture, s.heap, s.copy));
    tests::free(s.p);
}

#[test]
fn copies_alone_do_not_go_hot_with_the_heap_switch() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let p = tests::pool(1);
    let _hot = HeapHot::allow(p, PAGE);
    let copy = track_copy(p, PAGE, true).expect("tracked");
    for frame in 0..3u64 {
        let _ = copy.take(p, p + PAGE);
        footer(p, frame);
        footer(p, frame + 1);
        frame_end();
    }
    assert!(
        !hot(p),
        "no heap holds it: VICTORY_HOT_PAGES's, not this switch's"
    );
    drop(copy);
    tests::free(p);
}

/// µs a frame on the title's thread (its writes) and on the syncing thread
/// (the heap's takes), for 64 heap pages written once a frame and synced
/// eight times a frame, guarded and hot
/// (`cargo test ... bench_hot_heap_pages -- --ignored --nocapture`).
#[test]
#[ignore = "bench"]
fn bench_hot_heap_pages() {
    const N: usize = 64;
    const FRAMES: usize = 20;
    const SYNCS: usize = 8;
    let run = |hot_on: bool| {
        let p = tests::pool(N);
        let _hot = hot_on.then(|| HeapHot::allow(p, N * PAGE));
        let heap = track_heap(p, N * PAGE, true).expect("tracked");
        let _ = heap.take(p, p + N * PAGE);
        let (mut writes, mut takes, mut pages) =
            (std::time::Duration::ZERO, std::time::Duration::ZERO, 0usize);
        for frame in 0..FRAMES {
            let started = std::time::Instant::now();
            for k in 0..N {
                footer(p + k * PAGE, frame as u64);
            }
            writes += started.elapsed();
            for _ in 0..SYNCS {
                let started = std::time::Instant::now();
                let runs = heap.take(p, p + N * PAGE);
                takes += started.elapsed();
                pages += runs.iter().map(|(a, b)| (b - a) / PAGE).sum::<usize>();
            }
            frame_end();
        }
        drop(heap);
        tests::free(p);
        let f = FRAMES as f64;
        (
            writes.as_secs_f64() * 1e6 / f,
            takes.as_secs_f64() * 1e6 / f,
            pages as f64 / f,
        )
    };
    let guarded = run(false);
    let hot = run(true);
    eprintln!(
        "bench_hot_heap_pages: {N} heap pages written once a frame, {SYNCS} syncs a frame: guarded {:.0} us of \
         writes, {:.0} us of takes, {:.0} pages to check a frame; hot {:.0} us of writes, {:.0} us of takes, {:.0} \
         pages to check a frame (each about 5 us of slot checks in GTA's heap sync)",
        guarded.0, guarded.1, guarded.2, hot.0, hot.1, hot.2
    );
}
