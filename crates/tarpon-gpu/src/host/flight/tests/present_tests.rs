//! Presents queued behind their frame's work with the title running ahead
//! (`TARPON_ASYNC_PRESENT=<n>`): PresentX returns once the present is
//! queued, and the title records and writes its next frame while the
//! submit worker still prepares this one, at most `n` frames not yet
//! prepared. A frame's preparation reads title memory (here a host copy's
//! refresh) after the title's PresentX: what the title rewrites after
//! PresentX must not reach a frame queued before, unless the title's ring
//! is no deeper than the bound and it does not wait for the frame's fence,
//! which would race the console's GPU as well.
use super::*;

/// Sets [`crate::queue::present_ahead`] for a test (`n` frames ahead), as
/// it was when dropped.
struct AsyncPresent(u32);

impl AsyncPresent {
    fn set(n: u32) -> Self {
        Self(crate::queue::TEST_ASYNC_PRESENT.swap(n, Ordering::AcqRel))
    }
}

impl Drop for AsyncPresent {
    fn drop(&mut self) {
        crate::queue::TEST_ASYNC_PRESENT.store(self.0, Ordering::Release);
    }
}

/// How long the submit worker takes to prepare each frame, before it reads
/// the frame's title memory: the title is far quicker, so it runs ahead.
const PREP: Duration = Duration::from_millis(60);

/// What the title writes for frame `n`.
fn value(n: usize) -> u32 {
    0x5100 + n as u32
}

type Page = (*mut u8, u64, Arc<crate::shadow::Shadow>);

/// Writes `v` into the first word of a title page.
fn write(page: &Page, v: u32) {
    // SAFETY: a leaked title page of ours.
    unsafe { page.0.cast::<u32>().write_volatile(v) };
}

/// The first word of a title page.
fn read(page: &Page) -> u32 {
    // SAFETY: a leaked title page of ours.
    unsafe { page.0.cast::<u32>().read_volatile() }
}

/// A title list for one frame: its preparation first takes [`PREP`] (a
/// busy submit worker), then brings `slot`'s host copy up to date from
/// title memory, and its GPU work copies the slot's first word into
/// `out`'s, which goes back to title memory when it lands.
fn frame_list(slot: &Page, out: &Page) -> This {
    let (_alloc, list) = make_title_list();
    let seg = crate::list::host_list(list).expect("host list");
    seg.defer_host(|| std::thread::sleep(PREP));
    slot.2.refresh(seg, slot.1, 64);
    seg.copy_buffer(
        &out.2.buffer,
        out.2.offset(out.1),
        &slot.2.buffer,
        slot.2.offset(slot.1),
        4,
    );
    out.2.gpu_writes(seg, out.1, 4, false);
    close_title_list(list);
    list
}

/// Presents shown, in their order: the frame and the first word of its
/// output page then.
type Shown = Arc<std::sync::Mutex<Vec<(usize, u32)>>>;

/// PresentX of frame `n` on `q`: the present notes the frame and what its
/// work wrote when it is shown. Returns how long the title's thread was
/// held, and the frames queued and not yet prepared once it returned.
fn present(q: This, n: usize, out: &Page, shown: &Shown) -> (Duration, u64) {
    let (s, at) = (shown.clone(), out.0 as usize);
    let called = Instant::now();
    crate::queue::queue_present_for_test(q, move || {
        // SAFETY: a leaked title page; the frame's work wrote it back.
        let w = unsafe { (at as *const u32).read_volatile() };
        s.lock().unwrap().push((n, w));
    });
    (called.elapsed(), crate::queue::presents_for_test()[3])
}

/// Waits for every present queued to be shown, on another thread, so that
/// one that never is fails the test rather than hangs it.
fn all_shown() -> bool {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(crate::queue::wait_for_presents_for_test()));
    rx.recv_timeout(Duration::from_secs(30))
        .expect("the presents were not shown")
}

/// Frames queued with nothing held: none ahead now, nothing left of an
/// earlier test.
fn settled() {
    let start = Instant::now();
    while crate::queue::presents_for_test()[3] > 0 {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "frames queued before this test were never prepared"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    crate::queue::take_queued_presents_for_test();
}

const FRAMES: usize = 6;

/// What [`ring`] saw: each frame's output, the presents in the order shown,
/// the frames ahead at each PresentX's return, and the present counts
/// ([`crate::queue::take_queued_presents_for_test`]).
type Ring = (Vec<u32>, Vec<(usize, u32)>, Vec<u64>, [u64; 10]);

/// The title runs `FRAMES` frames `ahead` frames ahead with a ring of
/// `depth` slots: right after PresentX of frame `n` it writes frame
/// `n + 1`'s slot, which frame `n + 1 - depth` read. Returns what each
/// frame's work saw, the presents in the order shown, and the frames ahead
/// at each PresentX's return.
fn ring(ahead: u32, depth: usize) -> Ring {
    let _async = AsyncPresent::set(ahead);
    settled();
    let (q, _f) = make_queue_and_fence();
    let slots: Vec<Page> = (0..depth).map(|_| title_page()).collect();
    let outs: Vec<Page> = (0..FRAMES).map(|_| title_page()).collect();
    let shown: Shown = Arc::default();
    let mut at_return = Vec::new();
    write(&slots[0], value(0));
    for n in 0..FRAMES {
        let list = frame_list(&slots[n % depth], &outs[n]);
        queue_execute(q, &[list]);
        let (_, ahead_now) = present(q, n, &outs[n], &shown);
        at_return.push(ahead_now);
        // The title's next frame, at once: its slot of the ring.
        write(&slots[(n + 1) % depth], value(n + 1));
    }
    assert!(all_shown(), "a present was held behind work that never ran");
    let stats = crate::queue::take_queued_presents_for_test();
    let seen = outs.iter().map(read).collect();
    let order = shown.lock().unwrap().clone();
    (seen, order, at_return, stats)
}

/// Each frame's work saw what the title wrote for it, and its present came
/// after that work, in order.
fn check_frames(seen: &[u32], order: &[(usize, u32)]) {
    for (n, &w) in seen.iter().enumerate() {
        assert_eq!(
            w,
            value(n),
            "frame {n} read what the title wrote for frame {} after its PresentX",
            w.wrapping_sub(0x5100)
        );
    }
    let frames: Vec<usize> = order.iter().map(|&(n, _)| n).collect();
    assert_eq!(
        frames,
        (0..FRAMES).collect::<Vec<_>>(),
        "presents shown out of order"
    );
    for &(n, w) in order {
        assert_eq!(w, value(n), "frame {n} was shown before its work landed");
    }
}

/// `TARPON_ASYNC_PRESENT=1` with a ring of two (the console's double
/// buffering): PresentX returns while its frame is still prepared, and
/// waits only while the frame before is; so when the title rewrites the
/// slot the frame before read, right after PresentX and with no fence
/// waited for, that frame has read it. Every frame sees its own contents,
/// the presents come in order behind their frames' work, never more than
/// one frame is ahead, and the title ran ahead of the worker for about a
/// preparation each frame.
#[test]
fn async_present_bounds_the_title_to_one_frame_ahead_and_a_ring_of_two_keeps_each_frames_contents()
{
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::new(true, true);
    let (seen, order, at_return, stats) = ring(1, 2);
    check_frames(&seen, &order);
    assert!(
        at_return.iter().all(|&a| a <= 1),
        "more than a frame ahead: {at_return:?}"
    );
    assert_eq!(stats[5], 1, "frames ahead at most");
    assert!(
        stats[1] >= 1,
        "the title never waited at the bound: {stats:?}"
    );
    // Each frame was prepared about a preparation after its PresentX: the
    // title's next frame overlapped it.
    let to_prepared = Duration::from_micros(stats[7] / stats[6].max(1));
    assert!(
        to_prepared >= PREP / 2,
        "the title did not run ahead: {to_prepared:?} ({stats:?})"
    );
}

/// The same with the next host submission prepared ahead by ranges
/// (`TARPON_PREP_AHEAD=ranges`).
#[test]
fn async_present_keeps_each_frames_contents_prepared_ahead_by_ranges() {
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::with_prep_ranges_async();
    let (seen, order, at_return, _) = ring(1, 2);
    check_frames(&seen, &order);
    assert!(
        at_return.iter().all(|&a| a <= 1),
        "more than a frame ahead: {at_return:?}"
    );
}

/// `TARPON_ASYNC_PRESENT=2` with a ring of three: two frames ahead at
/// most, and reached.
#[test]
fn async_present_two_frames_ahead_with_a_ring_of_three() {
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::new(true, true);
    let (seen, order, at_return, stats) = ring(2, 3);
    check_frames(&seen, &order);
    assert!(
        at_return.iter().all(|&a| a <= 2),
        "more than two frames ahead: {at_return:?}"
    );
    assert_eq!(stats[5], 2, "never two frames ahead: {at_return:?}");
}

/// The other side of the contract, and proof the title runs ahead of the
/// preparation: a ring no deeper than the bound (here one buffer the title
/// rewrites right after PresentX, waiting for nothing) reaches the frame
/// still being prepared, as it would reach the console's GPU still running
/// it. A title keeps such memory behind its fences (next test).
#[test]
fn a_ring_no_deeper_than_the_bound_reaches_the_frame_still_prepared() {
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::new(true, true);
    let (seen, order, _, _) = ring(1, 1);
    let later = (0..FRAMES - 1).filter(|&n| seen[n] == value(n + 1)).count();
    assert!(
        later >= 1,
        "no frame was still prepared when the title wrote its next: {seen:x?}"
    );
    let frames: Vec<usize> = order.iter().map(|&(n, _)| n).collect();
    assert_eq!(
        frames,
        (0..FRAMES).collect::<Vec<_>>(),
        "presents shown out of order"
    );
}

/// One buffer the title rewrites each frame once the fence after the frame
/// that read it says that work is done (the console's way without a
/// ring): the fence moves only after the preparation read the buffer and
/// the work landed, so every frame sees its own contents, and the title
/// ran ahead until it needed the fence.
#[test]
fn a_buffer_rewritten_behind_the_frames_fence_keeps_its_contents_running_ahead() {
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::new(true, true);
    let _async = AsyncPresent::set(1);
    settled();
    let (q, f) = make_queue_and_fence();
    let slot = title_page();
    let outs: Vec<Page> = (0..FRAMES).map(|_| title_page()).collect();
    let shown: Shown = Arc::default();
    let mut fenced = Duration::ZERO;
    for (n, out) in outs.iter().enumerate() {
        if n > 0 {
            let waiting = Instant::now();
            assert!(
                wait_fence(f, n as u64, Duration::from_secs(10)),
                "frame {} never completed",
                n - 1
            );
            fenced += waiting.elapsed();
        }
        write(&slot, value(n));
        let list = frame_list(&slot, out);
        queue_execute(q, &[list]);
        queue_signal(q, f, n as u64 + 1);
        let (_, ahead) = present(q, n, out, &shown);
        assert!(ahead <= 1);
    }
    assert!(all_shown());
    let seen: Vec<u32> = outs.iter().map(read).collect();
    check_frames(&seen, &shown.lock().unwrap());
    assert!(
        fenced >= PREP,
        "the title never waited for a frame's fence: {fenced:?}"
    );
}

/// Sets [`crate::queue::prepared_lists`] for a test, as it was when dropped.
struct PreparedLists(u8);

impl PreparedLists {
    fn set(on: bool) -> Self {
        Self(crate::queue::TEST_PREPARED_LISTS.swap(if on { 2 } else { 1 }, Ordering::AcqRel))
    }
}

impl Drop for PreparedLists {
    fn drop(&mut self) {
        crate::queue::TEST_PREPARED_LISTS.store(self.0, Ordering::Release);
    }
}

/// Two frames on one queue, and before frame 0's present, on a second
/// queue, a fence Wait for the value frame 1's work signals and a Signal
/// behind it (as page mappings queue behind such waits). Returns how long
/// PresentX of frame 1 held the title, what each frame's work saw, and the
/// presents in the order shown. Each frame's preparation takes [`PREP`].
fn frames_behind_a_later_wait(lists: bool) -> (Duration, Vec<u32>, Vec<(usize, u32)>) {
    let _async = AsyncPresent::set(1);
    let _lists = PreparedLists::set(lists);
    settled();
    let (q, f) = make_queue_and_fence();
    let (q2, g) = make_queue_and_fence();
    let slots = [title_page(), title_page()];
    let outs = [title_page(), title_page()];
    let shown: Shown = Arc::default();
    write(&slots[0], value(0));
    queue_execute(q, &[frame_list(&slots[0], &outs[0])]);
    assert_eq!(crate::queue::wait_for_test(q2, f, 1), S_OK);
    queue_signal(q2, g, 1);
    let (_, ahead) = present(q, 0, &outs[0], &shown);
    assert_eq!(ahead, 1);
    write(&slots[1], value(1));
    queue_execute(q, &[frame_list(&slots[1], &outs[1])]);
    queue_signal(q, f, 1);
    let (held, _) = present(q, 1, &outs[1], &shown);
    assert!(all_shown(), "a present was held behind work that never ran");
    assert!(
        wait_fence(g, 1, Duration::from_secs(10)),
        "the second queue's wait never ended"
    );
    crate::queue::take_queued_presents_for_test();
    let seen = outs.iter().map(read).collect();
    let order = shown.lock().unwrap().clone();
    (held, seen, order)
}

/// `TARPON_PREPARED_LISTS=1`: a fence wait (and what waits behind it) on
/// another queue from before frame 0's present, waiting for frame 1's
/// work, no longer holds the title at frame 1's PresentX until frame 1's
/// work has run too, only until frame 0's has; without it, PresentX waits
/// for both frames. Both ways each frame sees its own contents and the
/// presents come in order behind their work.
#[test]
fn async_present_counts_a_frame_prepared_once_its_lists_are_handed_with_prepared_lists() {
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::new(true, true);
    let (held_both, seen, order) = frames_behind_a_later_wait(false);
    let frames: Vec<usize> = order.iter().map(|&(n, _)| n).collect();
    assert_eq!(frames, [0, 1], "presents shown out of order");
    for (n, &w) in seen.iter().enumerate() {
        assert_eq!(w, value(n), "frame {n} without the switch");
    }
    let (held_one, seen, order) = frames_behind_a_later_wait(true);
    let frames: Vec<usize> = order.iter().map(|&(n, _)| n).collect();
    assert_eq!(
        frames,
        [0, 1],
        "presents shown out of order with the switch"
    );
    for (n, &w) in seen.iter().enumerate() {
        assert_eq!(w, value(n), "frame {n} with the switch");
    }
    for &(n, w) in &order {
        assert_eq!(w, value(n), "frame {n} was shown before its work landed");
    }
    eprintln!(
        "PresentX of frame 1 held the title {held_both:?} without TARPON_PREPARED_LISTS, {held_one:?} with it"
    );
    assert!(
        held_both >= PREP + PREP / 2,
        "without the switch PresentX did not wait for frame 1's work: {held_both:?}"
    );
    assert!(
        held_one < PREP + PREP / 2,
        "with the switch PresentX still waited for frame 1's work: {held_one:?}"
    );
}

/// The ring of two with `TARPON_PREPARED_LISTS=1`: the title's lists
/// still bound it to one frame ahead, so each frame keeps its contents.
#[test]
fn async_present_with_prepared_lists_bounds_the_title_by_its_lists() {
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::new(true, true);
    let _lists = PreparedLists::set(true);
    let (seen, order, at_return, stats) = ring(1, 2);
    check_frames(&seen, &order);
    assert!(
        at_return.iter().all(|&a| a <= 1),
        "more than a frame ahead: {at_return:?}"
    );
    assert!(
        stats[1] >= 1,
        "the title never waited at the bound: {stats:?}"
    );
}

/// A frame held behind a value the title writes only after its next
/// PresentX (Grand Theft Auto VI releases work by values its CPU writes):
/// at the bound, the title's thread goes on once the worker is idle rather
/// than wait for what only it can release; then both presents are shown, in
/// order, behind their work.
#[test]
fn async_present_never_holds_the_title_behind_a_frame_only_it_can_release() {
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::new(true, true);
    let _async = AsyncPresent::set(1);
    settled();
    const GREATER_EQUAL: u32 = 7;
    // Leaked: a failing run may leave the work queued.
    let flag: &'static std::sync::atomic::AtomicU64 =
        Box::leak(Box::new(std::sync::atomic::AtomicU64::new(0)));
    let (q, _f) = make_queue_and_fence();
    let slots = [title_page(), title_page()];
    let outs = [title_page(), title_page()];
    let shown: Shown = Arc::default();
    write(&slots[0], value(0));
    write(&slots[1], value(1));

    let (_alloc, held) = make_title_list();
    crate::list::wait64(held, std::ptr::from_ref(flag) as u64, GREATER_EQUAL, 1, 0);
    close_title_list(held);
    queue_execute(q, &[held, frame_list(&slots[0], &outs[0])]);
    let (_, ahead) = present(q, 0, &outs[0], &shown);
    assert_eq!(ahead, 1);
    queue_execute(q, &[frame_list(&slots[1], &outs[1])]);
    let (held_for, ahead) = {
        let (tx, rx) = std::sync::mpsc::channel();
        let (s, at) = (shown.clone(), outs[1].0 as usize);
        let q = q as usize;
        std::thread::spawn(move || {
            let called = Instant::now();
            crate::queue::queue_present_for_test(q as This, move || {
                // SAFETY: a leaked title page; the frame's work wrote it back.
                let w = unsafe { (at as *const u32).read_volatile() };
                s.lock().unwrap().push((1, w));
            });
            tx.send((called.elapsed(), crate::queue::presents_for_test()[3]))
        });
        rx.recv_timeout(Duration::from_secs(10))
            .expect("PresentX held the title behind a frame only the title can release")
    };
    assert_eq!(ahead, 2, "the held frame was prepared before its wait held");
    assert!(held_for < Duration::from_secs(2), "{held_for:?}");
    assert!(
        shown.lock().unwrap().is_empty(),
        "a present ran before the work it was queued behind"
    );

    flag.store(1, Ordering::Release);
    let start = Instant::now();
    while !all_shown() {
        assert!(
            start.elapsed() < Duration::from_secs(10),
            "the presents did not run once their work could"
        );
    }
    let stats = crate::queue::take_queued_presents_for_test();
    assert!(
        stats[3] >= 1,
        "the title did not go on past the held frame: {stats:?}"
    );
    let order = shown.lock().unwrap().clone();
    assert_eq!(order, vec![(0, value(0)), (1, value(1))]);
}

/// Under `TARPON_ASYNC_PRESENT=2`, each queued `PresentX` receives the exact
/// FrameGen snapshot published by the command lists submitted before it:
/// - a snapshot attached to a list that is reset before submission is dropped;
/// - a next-frame list that records a snapshot before `PresentX(0)` does not
///   leak into `PresentX(0)` before it is submitted;
/// - delaying `PresentX(0)` while frame 1 is submitted with its own fence and
///   new generation still delivers generation 0 to frame 0 and generation 1 to
///   frame 1;
/// - a subsequent frame with no snapshot falls back to `None`; and
/// - consuming the presents leaves the ring empty with no retained `Arc`s.
#[test]
fn async_present_binds_each_framegen_snapshot_generation_to_its_own_present() {
    let Some(_) = host() else {
        return;
    };
    let _mode = ModeGuard::new(true, true);
    let _async = AsyncPresent::set(2);
    settled();
    let _ = crate::external::take_latest_framegen_snapshot();

    let make_snap = |jitter_x: f32, render: [u32; 2], reset: bool| {
        let owned = Arc::new(tarpon_metal::framegen::Owned(0));
        let snap = crate::external::FrameGenSnapshot {
            generation: 0,
            snapshot: owned.clone(),
            render,
            motion_scale: [1.0, 1.0],
            jitter: [jitter_x, 0.5],
            frame_ms: 16.6,
            near: 0.1,
            far: 1000.0,
            fov_radians: 1.0,
            reset,
            depth_reversed: true,
        };
        (snap, owned)
    };

    // Unsubmitted list reset drops its attached snapshot without publishing it.
    let (reset_alloc, reset_list) = make_title_list();
    let (unused_snap, unused_owned) = make_snap(9.0, [640, 360], false);
    crate::external::attach_framegen_snapshot(reset_list, unused_snap);
    assert!(crate::external::take_latest_framegen_snapshot().is_none());
    close_title_list(reset_list);
    reset_title_list(reset_list, reset_alloc);
    assert_eq!(Arc::strong_count(&unused_owned), 1);
    assert!(crate::external::take_latest_framegen_snapshot().is_none());

    let (q, f) = make_queue_and_fence();
    let slots = [title_page(), title_page(), title_page()];
    let outs = [title_page(), title_page(), title_page()];
    for (i, slot) in slots.iter().enumerate() {
        write(slot, value(i));
    }

    let make_frame = |idx: usize| {
        let (alloc, list) = make_title_list();
        let seg = crate::list::host_list(list).expect("host list");
        if idx == 0 {
            seg.defer_host(|| std::thread::sleep(PREP));
        }
        slots[idx].2.refresh(seg, slots[idx].1, 64);
        seg.copy_buffer(
            &outs[idx].2.buffer,
            outs[idx].2.offset(outs[idx].1),
            &slots[idx].2.buffer,
            slots[idx].2.offset(slots[idx].1),
            4,
        );
        outs[idx].2.gpu_writes(seg, outs[idx].1, 4, false);
        (alloc, list)
    };

    let (alloc0, list0) = make_frame(0);
    let (snap0, owned0) = make_snap(0.125, [1280, 720], false);
    crate::external::attach_framegen_snapshot(list0, snap0);
    close_title_list(list0);
    // Recording alone must not publish into the handoff ring.
    assert!(crate::external::take_latest_framegen_snapshot().is_none());

    queue_execute(q, &[list0]);
    queue_signal(q, f, 1);

    // Next frame starts recording its snapshot before PresentX(0) is called.
    let (alloc1, list1) = make_frame(1);
    let (snap1, owned1) = make_snap(0.375, [1920, 1080], true);
    crate::external::attach_framegen_snapshot(list1, snap1);
    close_title_list(list1);

    type SeenSnap = (usize, u32, Option<(u64, f32, [u32; 2], bool)>);
    let received: Arc<std::sync::Mutex<Vec<SeenSnap>>> = Arc::default();

    for (idx, out) in outs.iter().enumerate() {
        if idx == 1 {
            queue_execute(q, &[list1]);
            queue_signal(q, f, 2);
        } else if idx == 2 {
            let (_alloc2, list2) = make_frame(2);
            close_title_list(list2);
            queue_execute(q, &[list2]);
            queue_signal(q, f, 3);
        }
        let rec = received.clone();
        let at = out.0 as usize;
        crate::queue::queue_present_with_framegen_for_test(q, move |snap| {
            // SAFETY: a leaked title page written back by this frame's work.
            let word = unsafe { (at as *const u32).read_volatile() };
            let meta = snap.map(|s| (s.generation, s.jitter[0], s.render, s.reset));
            rec.lock().unwrap().push((idx, word, meta));
        });
    }

    assert!(all_shown(), "queued presents with snapshots did not finish");
    assert!(
        wait_fence(f, 3, Duration::from_secs(10)),
        "fence 3 never landed"
    );

    let got = received.lock().unwrap().clone();
    assert_eq!(got.len(), 3);
    assert_eq!(got[0].0, 0);
    assert_eq!(got[0].1, value(0));
    let (g0, j0, r0, rst0) = got[0].2.expect("frame 0 must receive snapshot 0");
    assert!(g0 > 0);
    assert_eq!((j0, r0, rst0), (0.125, [1280, 720], false));

    assert_eq!(got[1].0, 1);
    assert_eq!(got[1].1, value(1));
    let (g1, j1, r1, rst1) = got[1].2.expect("frame 1 must receive snapshot 1");
    assert!(g1 > g0, "generation must advance ({g0} -> {g1})");
    assert_eq!((j1, r1, rst1), (0.375, [1920, 1080], true));

    assert_eq!(got[2].0, 2);
    assert_eq!(got[2].1, value(2));
    assert!(
        got[2].2.is_none(),
        "frame 2 had no snapshot and must fall back to None"
    );

    // Resetting the title lists releases their clones; ring stays empty.
    reset_title_list(list0, alloc0);
    reset_title_list(list1, alloc1);
    assert!(crate::external::take_latest_framegen_snapshot().is_none());
    assert_eq!(Arc::strong_count(&owned0), 1);
    assert_eq!(Arc::strong_count(&owned1), 1);
}

/// `TARPON_PRESENT_SHOW_BEHIND`: PresentX drains all queued work, then
/// queues its show for tarpon-submit and returns. One show at most queued,
/// shown in order, never two at once, each after its frame's work landed
/// (the drain); and a flip to the show on the title's own thread waits for
/// the show queued before.
mod show_behind {
    use super::*;

    /// How long each show takes, so that a second one running together or the
    /// title's return before it is seen.
    const SHOW: Duration = Duration::from_millis(150);

    /// One show: frame, when it began and ended, on the title's thread or not,
    /// and what its frame's output page held then.
    type Seen = (usize, Instant, Instant, bool, u32);

    struct Run {
        seen: Arc<std::sync::Mutex<Vec<Seen>>>,
        running: Arc<std::sync::atomic::AtomicUsize>,
        most: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Run {
        fn new() -> Self {
            Self {
                seen: Arc::default(),
                running: Arc::default(),
                most: Arc::default(),
            }
        }

        /// PresentX of frame `n` as `queue::present` does it after its
        /// drain: the title's lists were queued already.
        fn present(&self, q: This, n: usize, out: &Page, behind: bool) -> Duration {
            let title = std::thread::current().id();
            let (seen, running, most) = (self.seen.clone(), self.running.clone(), self.most.clone());
            let at = out.0 as usize;
            // The drain waits for the pump lock the worker holds while it runs
            // the show queued before, so it counts here.
            let called = Instant::now();
            crate::queue::drain_submit(crate::queue::Why::Present);
            crate::queue::show_after_drain_for_test(q, behind, move |_drained| {
                let now = running.fetch_add(1, Ordering::AcqRel) + 1;
                most.fetch_max(now, Ordering::AcqRel);
                let began = Instant::now();
                // SAFETY: a leaked title page; the frame's work wrote it back.
                let w = unsafe { (at as *const u32).read_volatile() };
                std::thread::sleep(SHOW);
                running.fetch_sub(1, Ordering::AcqRel);
                seen.lock()
                    .unwrap()
                    .push((n, began, Instant::now(), std::thread::current().id() == title, w));
            });
            called.elapsed()
        }
    }

    fn frames(pattern: &[bool]) -> (Run, Vec<Duration>, Vec<u64>) {
        let _mode = ModeGuard::new(true, true);
        settled();
        let (q, _f) = make_queue_and_fence();
        let depth = 2;
        let slots: Vec<Page> = (0..depth).map(|_| title_page()).collect();
        let outs: Vec<Page> = (0..pattern.len()).map(|_| title_page()).collect();
        let run = Run::new();
        let mut returned = Vec::new();
        let mut ahead = Vec::new();
        write(&slots[0], value(0));
        for (n, &behind) in pattern.iter().enumerate() {
            let list = frame_list(&slots[n % depth], &outs[n]);
            queue_execute(q, &[list]);
            returned.push(run.present(q, n, &outs[n], behind));
            let p = crate::queue::presents_for_test();
            ahead.push(p[0] - p[2]);
            write(&slots[(n + 1) % depth], value(n + 1));
        }
        assert!(all_shown(), "a queued show never ran");
        (run, returned, ahead)
    }

    /// Every show was seen once, in frame order, none running with another,
    /// each after its frame's work landed (the drain) and before the next
    /// began.
    fn check(run: &Run, pattern: &[bool]) {
        let seen = run.seen.lock().unwrap().clone();
        assert_eq!(seen.len(), pattern.len());
        for (i, &(n, _, _, title, w)) in seen.iter().enumerate() {
            assert_eq!(n, i, "shows out of order");
            assert_eq!(title, !pattern[i], "frame {n} shown on the wrong thread");
            assert_eq!(w, value(n), "frame {n} was shown before its work landed");
        }
        for pair in seen.windows(2) {
            assert!(pair[1].1 >= pair[0].2, "two shows ran together: {pair:?}");
        }
        assert_eq!(run.most.load(Ordering::Acquire), 1, "two shows at once");
    }

    #[test]
    fn the_title_returns_before_the_show_and_one_show_is_queued_at_most() {
        let Some(_) = host() else {
            return;
        };
        let pattern = [true; 6];
        let (run, returned, ahead) = frames(&pattern);
        check(&run, &pattern);
        assert!(ahead.iter().all(|&a| a <= 1), "more than one show queued: {ahead:?}");
        // The first PresentX returned long before its show ended (the next ones
        // wait for the show before, so only the first is bound by nothing).
        assert!(returned[0] < SHOW * 3 / 4, "the title waited for its own show: {:?}", returned);
    }

    #[test]
    fn a_flip_to_the_title_thread_waits_for_the_queued_show() {
        let Some(_) = host() else {
            return;
        };
        for pattern in [
            [true, true, false, false, true, false],
            [true, false, true, false, true, false],
            [false, true, false, false, true, true],
        ] {
            let (run, _returned, _ahead) = frames(&pattern);
            check(&run, &pattern);
        }
    }

    #[test]
    fn the_next_present_waits_for_the_show_before_before_it_queues_its_own() {
        let Some(_) = host() else {
            return;
        };
        let pattern = [true; 4];
        let (run, returned, _) = frames(&pattern);
        check(&run, &pattern);
        // From the second on, a PresentX had to wait for the show before (150 ms,
        // less the time since it was queued).
        for (n, r) in returned.iter().enumerate().skip(1) {
            assert!(*r >= SHOW / 4, "present {n} did not wait for the show before: {r:?}");
        }
    }
}
