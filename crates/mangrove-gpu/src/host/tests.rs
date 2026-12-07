//! Unit tests of the host (split out of `host.rs`, which the
//! repository's file-size limit caps; no behaviour change).

#[test]
fn mesh_support_requires_both_feature_queries_to_confirm_support() {
    use super::MeshSupport;

    for (mesh_shaders, shader_model_6_6, supported) in [
        (Some(true), Some(true), true),
        (Some(false), Some(true), false),
        (Some(true), Some(false), false),
        (None, Some(true), false),
        (Some(true), None, false),
    ] {
        let features = MeshSupport {
            mesh_shaders,
            shader_model_6_6,
        };
        assert_eq!(features.supported(), supported);
    }
}

/// A packed budget (MANGROVE_BUDGET_PACK) is a slot of a shared slab:
/// budgets of two lists come from one slab, at slots of their own, and a
/// given-back slot returns behind the submissions running then.
#[test]
fn packed_budgets_come_from_shared_slabs_at_slots_of_their_own() {
    use super::{BUDGET_SLABS, BUDGET_SLOT, Budget, BudgetFree};
    let Some(_host) = super::host() else { return };
    let a = Budget::new(true).expect("a packed budget");
    let b = Budget::new(true).expect("another packed budget");
    let (Budget::Packed(slot_a), Budget::Packed(slot_b)) = (a, b) else {
        panic!("packed budgets");
    };
    assert_eq!(slot_a.slab, slot_b.slab, "one slab serves both");
    assert_ne!(slot_a.offset, slot_b.offset, "slots of their own");
    assert_eq!(
        slot_b.offset - slot_a.offset,
        BUDGET_SLOT,
        "taken from the front"
    );
    assert_eq!(
        slot_b.data - slot_a.data,
        (slot_b.offset - slot_a.offset) as usize,
        "the slot's mapped address"
    );
    assert_eq!(
        slot_b.gpu - slot_a.gpu,
        slot_b.offset - slot_a.offset,
        "the slot's GPU address"
    );
    let free_before = BUDGET_SLABS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .1
        .len();
    drop(BudgetFree(slot_a.slab, slot_a.offset));
    assert_eq!(
        BUDGET_SLABS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .len(),
        free_before + 1,
        "a given-back slot returns"
    );
    assert!(
        !BUDGET_SLABS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .is_empty(),
        "a slab was made"
    );
}

/// A pooled prelude (MANGROVE_PRELUDE_POOL) is made when the pool has
/// none whose submission ran, and comes back once one has: an unsent
/// prelude (`u64::MAX`) is not reusable.
#[test]
fn pooled_preludes_come_back_once_their_submission_ran() {
    use super::{PRELUDE_POOL, PRELUDE_POOL_STATS, take_prelude};
    use std::sync::atomic::Ordering::Relaxed;
    let Some(_host) = super::host() else { return };
    let made0 = PRELUDE_POOL_STATS[1].load(Relaxed);
    let (allocator, list, list7, made) = take_prelude();
    assert!(made, "a new prelude: the pool had none");
    assert_eq!(
        PRELUDE_POOL_STATS[1].load(Relaxed),
        made0 + 1,
        "counted made"
    );
    PRELUDE_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((allocator, list, list7, u64::MAX));
    let (allocator, list, list7, made) = take_prelude();
    assert!(made, "an unsent prelude is not reusable");
    assert_eq!(PRELUDE_POOL_STATS[1].load(Relaxed), made0 + 2, "made again");
    PRELUDE_POOL
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((allocator, list, list7, 0));
    let (_allocator, _list, _list7, made) = take_prelude();
    assert!(!made, "a prelude whose submission ran comes back");
    assert_eq!(
        PRELUDE_POOL_STATS[1].load(Relaxed),
        made0 + 2,
        "not made again"
    );
}

/// Exercise the real swap chain with no cap or MANGROVE_PRESENT_MAX=1280x720.
#[test]
#[ignore = "requires DXGI and exclusive access to the test presenter"]
fn presentation_resizes_a_hidden_swap_chain() {
    use super::*;
    let host = host().expect("a host GPU");
    let capped = std::env::var("MANGROVE_PRESENT_MAX").as_deref() == Ok("1280x720");
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    // SAFETY: a hidden Win32 control owned by this test thread.
    let hwnd = unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("STATIC"),
            w!("Mangrove display test"),
            WS_POPUP,
            0,
            0,
            1280,
            720,
            None,
            None,
            None,
            None,
        )
    }
    .unwrap();
    let presenter = host
        .presenter_for_window(&host.queue(), hwnd, 320, 180, format)
        .unwrap();
    host.presenter.lock().unwrap().presenter = Some(presenter);
    let state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
    let picture = crate::composite::result_texture(&host.device, 1920, 1080, format).unwrap();
    let ui = crate::composite::result_texture(&host.device, 3840, 2160, format).unwrap();
    let small = crate::composite::result_texture(&host.device, 640, 360, format).unwrap();
    for (frame, (client, source, overlay, capped_size)) in [
        ((1920, 1080), &picture, None, (1280, 720)),
        ((1920, 1080), &picture, Some((&ui, state)), (1280, 720)),
        ((1280, 720), &small, None, (640, 360)),
        ((800, 450), &picture, None, (800, 450)),
        ((1024, 768), &picture, None, (960, 720)),
        ((1280, 540), &picture, Some((&ui, state)), (1280, 540)),
    ]
    .into_iter()
    .enumerate()
    {
        // SAFETY: this thread owns the hidden, borderless window. Its
        // outer dimensions are its client dimensions even under Wine.
        unsafe {
            SetWindowPos(
                hwnd,
                None,
                0,
                0,
                client.0,
                client.1,
                SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE,
            )
        }
        .unwrap();
        assert!(
            host.present(source, state, overlay, frame as u64 + 1)
                .is_some()
        );
        let presentation = host.presenter.lock().unwrap();
        let chain = &presentation.presenter.as_ref().unwrap().swap_chain;
        // SAFETY: a live swap chain after presenting and waiting for the copy.
        let desc = unsafe { chain.GetDesc1() }.unwrap();
        let expected = if capped {
            capped_size
        } else {
            (client.0 as u32, client.1 as u32)
        };
        assert_eq!((desc.Width, desc.Height), expected);
        // SAFETY: plain query after executing the presentation command list.
        unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
        eprintln!(
            "presented frame {} on a {}x{} DXGI swap chain",
            frame + 1,
            desc.Width,
            desc.Height
        );
    }
    host.presenter.lock().unwrap().presenter.take();
    // SAFETY: the swap chain was released and this thread owns the window.
    unsafe { DestroyWindow(hwnd) }.unwrap();
}

#[derive(Default)]
struct NativeCallTrace {
    groups: Vec<(Vec<usize>, bool)>,
    calls: Vec<usize>,
}

thread_local! {
    static NATIVE_CALLS: std::cell::RefCell<Option<NativeCallTrace>> =
        const { std::cell::RefCell::new(None) };

    /// Every transition barrier built on this thread (resource, before,
    /// after), in order.
    pub(crate) static ISSUED: std::cell::RefCell<Vec<(usize, u32, u32)>> = const { std::cell::RefCell::new(Vec::new()) };

    /// Every global barrier recorded on this thread (sync before, sync
    /// after), in order ([`super::global_barrier`]).
    pub(crate) static GLOBAL_ISSUED: std::cell::RefCell<Vec<(i32, i32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The barriers built on this thread since the last call.
pub(crate) fn issued() -> Vec<(usize, u32, u32)> {
    ISSUED.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

/// The global barriers recorded on this thread since the last call.
pub(crate) fn global_issued() -> Vec<(i32, i32)> {
    GLOBAL_ISSUED.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

pub(crate) fn start_native_call_trace() {
    NATIVE_CALLS.with(|trace| {
        assert!(
            trace
                .borrow_mut()
                .replace(NativeCallTrace::default())
                .is_none()
        );
    });
}

pub(crate) fn take_native_call_trace() -> Vec<(Vec<usize>, bool)> {
    NATIVE_CALLS.with(|trace| trace.borrow_mut().take().unwrap().groups)
}

pub(super) fn native_call(lists: usize) {
    NATIVE_CALLS.with(|trace| {
        if let Some(trace) = trace.borrow_mut().as_mut() {
            trace.calls.push(lists);
        }
    });
}

pub(super) fn native_call_group(fence_waited: bool) {
    NATIVE_CALLS.with(|trace| {
        if let Some(trace) = trace.borrow_mut().as_mut() {
            trace
                .groups
                .push((std::mem::take(&mut trace.calls), fence_waited));
        }
    });
}

/// Replays transitions in the order the GPU runs them from the states
/// in `states` (resources not in it are not checked), by the debug
/// layer's rule: each barrier's before-state is the resource's current
/// one. The first that is not, else the states after.
pub(crate) fn replay(
    issued: &[(usize, u32, u32)],
    states: &mut std::collections::HashMap<usize, u32>,
) -> Result<(), String> {
    for (k, &(resource, before, after)) in issued.iter().enumerate() {
        if let Some(state) = states.get_mut(&resource) {
            if *state != before {
                return Err(format!(
                    "barrier {k} on {resource:#x}: before {before:#x}, but the resource is in {state:#x}"
                ));
            }
            *state = after;
        }
    }
    Ok(())
}

#[test]
fn frame_report_includes_the_frames_before_the_last_caption() {
    use super::FrameWindow;
    use std::time::{Duration, Instant};

    let start = Instant::now();
    let sample = |seconds, frames, drawn| FrameWindow {
        since: start + Duration::from_secs(seconds),
        frames,
        drawn,
        generated: 0,
    };
    let mut caption = sample(0, 0, 10);
    let mut report = caption;
    let second = Duration::from_secs(1);
    let period = Duration::from_secs(5);
    let early = sample(4, 120, 370);
    assert_eq!(caption.sample(early, second).unwrap().fps, 30.0);
    assert!(report.sample(early, period).is_none());

    let end = sample(5, 125, 510);
    let short = caption.sample(end, second).unwrap();
    let full = report.sample(end, period).unwrap();
    assert_eq!((short.fps, short.ms, short.draws), (5.0, 200.0, 28.0));
    assert_eq!(
        (full.frames, full.fps, full.ms, full.draws),
        (125.0, 25.0, 40.0, 4.0)
    );
    assert!(report.sample(end, period).is_none());
    let following = report.sample(sample(10, 135, 530), period).unwrap();
    assert_eq!(
        (following.frames, following.fps, following.draws),
        (10.0, 2.0, 2.0)
    );
    assert_eq!(following.shown_fps, None);
}

#[test]
fn the_caption_counts_frame_generation_pictures_while_it_makes_them() {
    use super::FrameWindow;
    use std::time::{Duration, Instant};

    let start = Instant::now();
    let sample = |seconds, frames, generated| FrameWindow {
        since: start + Duration::from_secs(seconds),
        frames,
        drawn: 0,
        generated,
    };
    let second = Duration::from_secs(1);
    let mut caption = sample(0, 0, 0);
    // 13 frames presented and 13 in-between pictures before them.
    let rates = caption.sample(sample(1, 13, 13), second).unwrap();
    assert_eq!((rates.fps, rates.shown_fps), (13.0, Some(26.0)));
    // Frame generation stopped: no figure of its own.
    let rates = caption.sample(sample(2, 26, 13), second).unwrap();
    assert_eq!((rates.fps, rates.shown_fps), (13.0, None));
}

#[test]
fn swap_chain_failures_retry_once_per_second_and_success_clears_the_wait() {
    use super::{Duration, Instant, SwapChainRetry};

    let start = Instant::now();
    let mut retry = SwapChainRetry::default();
    let mut attempts = 0;
    // Two seconds at 60 Hz, with a failure on every eligible attempt.
    for frame in 0..120 {
        retry.attempt(start + Duration::from_millis(frame * 1000 / 60), || {
            attempts += 1;
            Err::<(), _>("desktop unavailable")
        });
    }
    assert_eq!(attempts, 2);
    let recovered = start + Duration::from_secs(2);
    assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(42)), Some(Ok(42)));
    assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(43)), Some(Ok(43)));
}

use super::*;

/// `take_reads_for` bounds scanning to `max_slots` (including partial tail
/// words across 256-bit chunks), skips the title-memory bitmap when
/// `scan_memory` is false, and still clears forgotten slots from both
/// bitmaps.
#[test]
fn take_reads_for_respects_slot_bound_and_memory_flag() {
    use crate::shadow::{forget_read, forget_reads, take_reads_for, tests::mark_read, view_writes};

    let Some(host) = host() else { return };
    let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    // Drain the setup's forgotten slots before the test writes fresh marks.
    view_writes(false).expect("plain bitmap");
    view_writes(true).expect("memory bitmap");
    let (s_plain, s_mem, s_tail, s_beyond) = (13u32, 275u32, 299u32, 305u32);
    forget_reads(&[s_plain, s_mem, s_tail, s_beyond]);
    let _ = take_reads_for(0, false);

    mark_read(false, s_plain);
    mark_read(true, s_mem);
    mark_read(false, s_tail);
    mark_read(false, s_beyond);

    // Bounded at 300 with scan_memory=false: returns s_plain and s_tail,
    // skips s_mem (memory bitmap) and s_beyond (>= 300).
    let got = take_reads_for(300, false);
    assert!(got.contains(&s_plain), "plain slot in range: {got:?}");
    assert!(got.contains(&s_tail), "tail slot < 300: {got:?}");
    assert!(
        !got.contains(&s_mem),
        "memory slot skipped when scan_memory=false"
    );
    assert!(!got.contains(&s_beyond), "slot >= max_slots skipped");

    // Growing max_slots to 320 and enabling scan_memory picks up both.
    let got2 = take_reads_for(320, true);
    assert!(
        !got2.contains(&s_plain) && !got2.contains(&s_tail),
        "reported once"
    );
    assert!(
        got2.contains(&s_mem),
        "memory slot picked up when scan_memory=true"
    );
    assert!(
        got2.contains(&s_beyond),
        "slot picked up once max_slots grows"
    );

    // Forgotten memory slot is cleared even when scan_memory=false.
    forget_read(s_mem);
    let _ = take_reads_for(0, false);
    assert!(!take_reads_for(320, true).contains(&s_mem));

    // Clean up test bits.
    forget_reads(&[s_plain, s_mem, s_tail, s_beyond]);
    let _ = take_reads_for(0, false);
}

/// Shaders that use title memory mark their reads in their own bitmap:
/// read marks of both bitmaps are taken, each slot once until it is
/// forgotten, and a forgotten slot's next read is taken again.
#[test]
fn read_marks_of_both_bitmaps_are_taken() {
    let Some(host) = host() else { return };
    // No submission takes the marks meanwhile.
    let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    let (plain, memory) = (
        mangrove_shader::emit::HEAP_VIEWS - 2,
        mangrove_shader::emit::HEAP_VIEWS - 1,
    );
    crate::shadow::tests::mark_read(false, plain);
    crate::shadow::tests::mark_read(true, memory);
    let taken = crate::shadow::take_reads();
    assert!(taken.contains(&plain), "a plain shader's read");
    assert!(
        taken.contains(&memory),
        "a read by a shader that uses title memory"
    );
    let again = crate::shadow::take_reads();
    assert!(
        !again.contains(&plain) && !again.contains(&memory),
        "each once"
    );
    crate::shadow::forget_read(memory);
    assert!(
        !crate::shadow::take_reads().contains(&memory),
        "forgotten: its mark cleared"
    );
    crate::shadow::tests::mark_read(true, memory);
    assert!(
        crate::shadow::take_reads().contains(&memory),
        "read again after it was forgotten"
    );
}

/// The textures shaders read through the heap since the last eviction
/// pass are named again at each pass (a slot's read is reported as new
/// only once), and the marks are cleared for the next.
#[test]
fn heap_reads_since_the_last_pass_name_their_textures() {
    let Some(host) = host() else { return };
    let null = std::ptr::null();
    let heap_desc: [u32; 8] = [0, 4, 1, 0, 0, 0, 0, 0];
    let mut heap = null;
    let iid = crate::object::guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    );
    assert_eq!(
        crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
        0
    );
    let title_heap = crate::descriptor::heap(heap);
    // A 4x1 RGBA8 texture, linear, in memory of its own, and a 2D view.
    let memory = vec![0u8; 1 << 16];
    let address = memory.as_ptr() as u64;
    let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
    let mut view = [0u32; 16];
    view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
    (view[10], view[11]) = (address as u32, (address >> 32) as u32);
    crate::descriptor::create_placed_srv(null, &words, &view, title_heap.start);
    let heap_host = title_heap.host().expect("a host view heap");
    assert!(heap_host.mirror(0, title_heap.start, true).is_some());
    let texture = crate::resource::texture_at(address, &words).expect("its resource");
    let raw =
        windows::core::Interface::as_raw(&crate::resource::made_copy(texture).unwrap().texture)
            as usize;
    // No submission takes the marks meanwhile.
    let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    for _ in 0..2 {
        crate::shadow::tests::mark_read(false, 0);
        let slots = crate::shadow::reads_since();
        assert!(slots.contains(&0), "the slot read");
        assert!(
            crate::descriptor::read_textures(&slots).contains(&raw),
            "its texture named"
        );
        assert!(
            !crate::shadow::reads_since().contains(&0),
            "the marks cleared"
        );
    }
}

/// While [`ShowAfterScene`] lives, this thread takes `MANGROVE_SHOW_AFTER`
/// as `on` and holds the submission lock, so the submission counters
/// change only as the test says (one submission begun, then run); both
/// are put back when it goes.
struct ShowAfterScene<'a> {
    // Dropped before the lock: what is made under it (a view heap) does
    // not take the lock again (`Host::quiet`) while this is held.
    _holding: Holding,
    _one: std::sync::MutexGuard<'a, u64>,
    done: u64,
}

impl ShowAfterScene<'_> {
    fn new(host: &Host, on: bool) -> ShowAfterScene<'_> {
        let one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let holding = Holding::enter();
        crate::descriptor::host::set_show_after(Some(on));
        let done = SUBMISSIONS_DONE.load(Ordering::Acquire);
        SUBMISSIONS_BEGUN.store(done, Ordering::Release);
        ShowAfterScene {
            _holding: holding,
            _one: one,
            done,
        }
    }

    /// A submission is handed to the queue and still runs.
    fn begin(&self) {
        SUBMISSIONS_BEGUN.store(self.done + 1, Ordering::Release);
    }

    /// That submission has run: none runs any more.
    fn finish(&self) {
        SUBMISSIONS_DONE.store(self.done + 1, Ordering::Release);
    }
}

impl Drop for ShowAfterScene<'_> {
    fn drop(&mut self) {
        // Back to `*submitted`, which the lock kept as it was.
        SUBMISSIONS_DONE.store(self.done, Ordering::Release);
        SUBMISSIONS_BEGUN.store(self.done, Ordering::Release);
        crate::descriptor::host::set_show_after(None);
    }
}

/// A title heap of 4 view slots with a 12x1 RGBA8 placed texture viewed
/// at slot 0, made in it; and a way to write a view of another texture
/// of the same memory there (`n` 1, 2, ...: its offset), as the title
/// would. Placed textures are kept by address and description for the
/// process (`resource::texture_at`), so the memory is never freed and
/// the width is one no other test uses: a texture another test made at
/// a reused address would not be new.
fn show_after_heap() -> (&'static crate::descriptor::Heap, impl Fn(u64)) {
    let memory: &'static [u8] = Vec::leak(vec![0u8; 1 << 17]);
    let null = std::ptr::null();
    let heap_desc: [u32; 8] = [0, 4, 1, 0, 0, 0, 0, 0];
    let mut heap = null;
    let iid = crate::object::guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    );
    assert_eq!(
        crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
        0
    );
    let title_heap = crate::descriptor::heap(heap);
    let base = memory.as_ptr() as u64;
    let start = title_heap.start;
    let write = move |n: u64| {
        let words: [u32; 14] = [3, 0, 0, 0, 12, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let address = base + n * (1 << 13);
        let mut view = [0u32; 16];
        view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        (view[10], view[11]) = (address as u32, (address >> 32) as u32);
        crate::descriptor::create_placed_srv(std::ptr::null(), &words, &view, start);
    };
    write(0);
    let heap_host = title_heap.host().expect("a host view heap");
    assert!(heap_host.mirror(0, start, true).is_some());
    assert!(
        heap_host.texture_slot_made_from(0, start),
        "the first texture shown"
    );
    (title_heap, write)
}

/// `MANGROVE_SHOW_AFTER=1`: a slot whose new record views a texture made
/// while a submission runs keeps showing what it showed (lists on the
/// GPU read it by index), and is made from the new record at the next
/// submission's preparation, when none runs.
#[test]
fn show_after_holds_a_slot_of_a_fresh_texture_until_the_next_submission() {
    let Some(host) = host() else { return };
    let scene = ShowAfterScene::new(host, true);
    let (title_heap, write) = show_after_heap();
    let heap_host = title_heap.host().expect("a host view heap");
    scene.begin();
    write(1);
    assert!(
        heap_host.mirror(0, title_heap.start, true).is_some(),
        "the new view, for the draw's list"
    );
    assert!(heap_host.is_held(0), "held while the submission runs");
    assert!(
        !heap_host.texture_slot_made_from(0, title_heap.start),
        "the slot still shows the first texture"
    );
    scene.finish();
    assert_eq!(heap_host.show_held(), 1);
    assert!(!heap_host.is_held(0));
    assert!(
        heap_host.texture_slot_made_from(0, title_heap.start),
        "the new texture shown"
    );
}

/// Without the switch a slot is made at once, as before.
#[test]
fn show_after_off_makes_a_slot_of_a_fresh_texture_at_once() {
    let Some(host) = host() else { return };
    let scene = ShowAfterScene::new(host, false);
    let (title_heap, write) = show_after_heap();
    let heap_host = title_heap.host().expect("a host view heap");
    scene.begin();
    write(1);
    assert!(heap_host.mirror(0, title_heap.start, true).is_some());
    assert!(!heap_host.is_held(0));
    assert!(
        heap_host.texture_slot_made_from(0, title_heap.start),
        "made at once"
    );
}

/// A held slot the title wrote again before the next submission is not
/// made from the record it was held for: that write is the slot's.
#[test]
fn show_after_drops_a_held_slot_the_title_wrote_again() {
    let Some(host) = host() else { return };
    let scene = ShowAfterScene::new(host, true);
    let (title_heap, write) = show_after_heap();
    let heap_host = title_heap.host().expect("a host view heap");
    scene.begin();
    write(1);
    assert!(heap_host.mirror(0, title_heap.start, true).is_some());
    assert!(heap_host.is_held(0));
    write(2);
    scene.finish();
    assert_eq!(heap_host.show_held(), 0, "the record held for is gone");
    assert!(!heap_host.is_held(0));
}

/// The idle rule against the heap reads that thrashed (run evict1): a
/// texture shaders read through the heap in every frame stays over more
/// frames and time than the idle limits; one read once is given up. A
/// list of the title's naming a texture (a table read, a copy) stamps it
/// as used; a list of ours (uploads) does not.
#[test]
fn textures_read_every_frame_stay_and_title_lists_stamp_theirs() {
    let Some(host) = host() else { return };
    let null = std::ptr::null();
    let heap_desc: [u32; 8] = [0, 8, 1, 0, 0, 0, 0, 0];
    let mut heap = null;
    let iid = crate::object::guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    );
    assert_eq!(
        crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
        0
    );
    let title_heap = crate::descriptor::heap(heap);
    let step = 32;
    // Two 4x1 RGBA8 textures, linear, in memory of their own, viewed at
    // slots 5 and 6.
    let memory = vec![0u8; 1 << 17];
    let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
    let heap_host = title_heap.host().expect("a host view heap");
    let textures: Vec<crate::object::This> = [5u32, 6]
        .iter()
        .map(|&slot| {
            let address = memory.as_ptr() as u64 + u64::from(slot) * (1 << 13);
            let mut view = [0u32; 16];
            view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
            (view[10], view[11]) = (address as u32, (address >> 32) as u32);
            let at = title_heap.start + u64::from(slot) * step;
            crate::descriptor::create_placed_srv(null, &words, &view, at);
            assert!(heap_host.mirror(slot, at, true).is_some());
            crate::resource::texture_at(address, &words).expect("its resource")
        })
        .collect();
    let owned: Vec<_> = textures
        .iter()
        .map(|&t| crate::resource::owned(t).expect("may be given up"))
        .collect();
    let (idle_frames, idle_ms) = (crate::resource::IDLE_FRAMES, crate::resource::IDLE_MS);
    {
        // No submission takes the marks meanwhile.
        let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // Passes a third of the idle limits apart, over three times them.
        for k in 0..10 {
            crate::shadow::tests::mark_read(false, 5);
            if k == 0 {
                crate::shadow::tests::mark_read(false, 6);
            }
            let read = crate::descriptor::read_textures(&crate::shadow::reads_since());
            crate::resource::evict_among(
                &owned,
                &read,
                1000 + k * idle_frames / 3,
                1_000_000 + k * idle_ms / 3,
                0,
            );
            assert!(
                crate::resource::made_copy(textures[0]).is_some(),
                "read every frame: stays (frame {k})"
            );
        }
    }
    assert!(
        crate::resource::made_copy(textures[1]).is_none(),
        "read once: given up"
    );
    drop(owned);
    // A title list naming the texture stamps it, an upload list does not.
    let copy = crate::resource::host_copy(textures[0]).unwrap();
    for (ours, stamped) in [(true, false), (false, true)] {
        copy.unstamp();
        let list = host.new_list().unwrap();
        if ours {
            list.set_ours();
        }
        let _ = list.transition(textures[0], 0x40);
        assert_eq!(copy.last_used().0 != u64::MAX, stamped, "ours: {ours}");
    }
}

/// Textures the heaps view are brought up to date only if the title used
/// them lately: one whose pages changed but that no shader read is not
/// uploaded; read in the last pass, it is.
#[test]
fn heap_textures_unread_lately_are_not_brought_up() {
    let Some(host) = host() else { return };
    let address = crate::watch::tests::pool(1) as u64;
    let words: [u32; 14] = [3, 0, 0, 0, 64, 0, 64, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
    let iid = crate::object::guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    );
    let mut object = std::ptr::null();
    let null = std::ptr::null();
    assert_eq!(
        crate::resource::create_at_address(
            null,
            address,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut object
        ),
        0
    );
    let copy = crate::resource::host_copy(object).expect("a host texture");
    let mut desc = [0u32; 10];
    desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
    let viewed = std::sync::Arc::new(crate::bindless::Viewed::default());
    viewed.set(
        0,
        Some(&crate::descriptor::View::Shader(
            object as usize,
            Some(desc),
        )),
        true,
    );
    // No submission uploads meanwhile.
    let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the texture's memory, 256-byte rows of 64 texels.
    unsafe { std::ptr::write_bytes(address as *mut u8, 0x40, 64 * 64 * 4) };
    copy.unstamp();
    let _ = crate::bindless::uploads(std::slice::from_ref(&viewed), &[]);
    assert_eq!(
        crate::texture::uploads(object),
        0,
        "not read lately: not brought up"
    );
    copy.stamp();
    let _ = crate::bindless::uploads(std::slice::from_ref(&viewed), &[]);
    assert_eq!(
        crate::texture::uploads(object),
        1,
        "read in the last pass: brought up"
    );
}

/// Heap textures brought up in one submission are refreshed side by
/// side, each into its own staging and its own upload.
#[test]
fn heap_textures_brought_up_together_each_get_their_upload() {
    let Some(host) = host() else { return };
    let iid = crate::object::guid(
        0x696442be,
        0xa72e,
        0x4059,
        [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
    );
    let pool = crate::watch::tests::pool(6);
    let viewed = std::sync::Arc::new(crate::bindless::Viewed::default());
    let objects: Vec<crate::object::This> = (0..6u32)
        .map(|k| {
            // RGBA8 128x128 (one page each), linear, each its own bytes.
            let address = (pool + k as usize * crate::watch::PAGE) as u64;
            // SAFETY: the texture's own page of the pool.
            unsafe {
                std::ptr::write_bytes(address as *mut u8, 0x10 * k as u8, crate::watch::PAGE)
            };
            let words: [u32; 14] = [3, 0, 0, 0, 128, 0, 128, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
            let mut object = std::ptr::null();
            assert_eq!(
                crate::resource::create_at_address(
                    std::ptr::null(),
                    address,
                    words.as_ptr().cast(),
                    0,
                    std::ptr::null(),
                    &iid,
                    &mut object
                ),
                0
            );
            crate::resource::host_copy(object)
                .expect("a host texture")
                .stamp();
            let mut desc = [0u32; 10];
            desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
            viewed.set(
                k,
                Some(&crate::descriptor::View::Shader(
                    object as usize,
                    Some(desc),
                )),
                true,
            );
            object
        })
        .collect();
    // No submission uploads meanwhile.
    let _one = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    let _ = crate::bindless::uploads(std::slice::from_ref(&viewed), &[]);
    for &object in &objects {
        assert_eq!(crate::texture::uploads(object), 1, "each brought up once");
    }
    let _ = crate::bindless::uploads(std::slice::from_ref(&viewed), &[]);
    for &object in &objects {
        assert_eq!(crate::texture::uploads(object), 1, "unchanged: not again");
    }
}

#[test]
fn list_scratch_grows_to_fit_and_keeps_what_the_last_cycle_reached() {
    let Some(host) = host() else { return };
    let list = host.new_list().unwrap();
    let chunks = || list.scratch.lock().unwrap().chunks.len();
    let first = list.scratch(1).unwrap();
    let second = list.scratch(1).unwrap();
    assert_eq!(second.0 - first.0, 256);
    assert_eq!(second.1 as usize - first.1 as usize, 256);
    assert_eq!(
        list.scratch.lock().unwrap().chunks[0].capacity,
        FIRST_SCRATCH_CHUNK
    );
    let large = list.scratch(96 << 10).unwrap();
    assert_eq!(list.scratch.lock().unwrap().chunks[1].capacity, 128 << 10);
    let wide = list.scratch(200 << 10).unwrap();
    assert_eq!(list.scratch.lock().unwrap().chunks[2].capacity, 256 << 10);
    assert!(list.scratch(u64::MAX).is_none());
    assert!(list.scratch(SCRATCH_CHUNK + 1).is_some());
    list.close();
    host.execute(&[&list]);
    list.reset();
    // The cycle reached the third chunk: all kept, at their addresses.
    assert_eq!(list.scratch(96 << 10).unwrap(), large);
    assert_eq!(list.scratch(200 << 10).unwrap(), wide);
    assert_eq!(chunks(), 3);
    list.close();
    host.execute(&[&list]);
    list.reset();
    // One that reached the second: the third stays (one chunk of slack).
    assert_eq!(list.scratch(96 << 10).unwrap(), large);
    list.close();
    host.execute(&[&list]);
    list.reset();
    assert_eq!(chunks(), 3);
    // One that stayed in the first: the third goes (the old rule kept
    // every chunk for good), the second stays.
    assert_eq!(list.scratch(512).unwrap(), first);
    list.close();
    host.execute(&[&list]);
    list.reset();
    assert_eq!(chunks(), 2);
    assert_eq!(list.scratch(512).unwrap(), first);
    assert_eq!(list.scratch(96 << 10).unwrap(), large);
    list.close();
}

#[test]
fn list_uploads_share_scratch_chunks_at_texture_alignment() {
    let Some(host) = host() else { return };
    let list = host.new_list().unwrap();
    let (first, at, _) = list.upload(1).unwrap();
    assert_eq!(at, 0);
    // A 256-byte scratch use in between leaves the next upload at 512.
    let (gpu, _) = list.scratch(1).unwrap();
    let (second, next, _) = list.upload(700).unwrap();
    assert_eq!(next, 512);
    assert_eq!(first, second, "one chunk, not a buffer per copy");
    // SAFETY: a live buffer.
    assert_eq!(gpu, unsafe { first.GetGPUVirtualAddress() } + 256);
    assert_eq!(list.scratch.lock().unwrap().chunks.len(), 1);
    // A copy larger than a chunk has a buffer of its own, at 0.
    let (big, at, _) = list.upload(SCRATCH_CHUNK + 1).unwrap();
    assert_eq!(at, 0);
    assert_ne!(big.as_raw(), first.as_raw());
    assert_eq!(list.scratch.lock().unwrap().chunks.len(), 1);
    list.close();
}

#[test]
fn a_shed_list_makes_its_scratch_again_from_the_first_chunk() {
    let Some(host) = host() else { return };
    let Ok(list) = host.new_list() else { return };
    list.scratch(200 << 10).unwrap();
    list.close();
    list.reset();
    assert!(list.scratch_bytes() > 0, "kept for the next cycle");
    list.shed_scratch();
    assert_eq!(list.scratch_bytes(), 0);
    list.scratch(1).unwrap();
    assert_eq!(list.scratch_bytes(), FIRST_SCRATCH_CHUNK);
    list.close();
}

#[test]
fn warp_adapter_accepts_only_software() {
    // This probes DXGI without creating a D3D12 device or running a title.
    // SAFETY: plain DXGI adapter queries.
    let raw = unsafe {
        let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0)) else {
            return;
        };
        factory.EnumWarpAdapter::<IDXGIAdapter>()
    };
    let Ok(raw) = raw else { return };
    // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
    // IDXGIAdapter1; `raw` owns that interface.
    let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
    eprintln!(
        "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
        desc.VendorId, desc.Flags
    );
    assert_eq!(
        warp_adapter().is_ok(),
        desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
    );
}

/// A node of the device-removed data is a list by pointer or by name.
/// The name is what still matches when the runtime records another
/// object than the one we hold (the debug layer wraps ours), and a
/// different list or an unnamed node never matches.
#[test]
fn a_breadcrumb_node_is_found_by_pointer_or_by_name() {
    let ours = [0x1000, 0x1008];
    let name = list_name(7);
    let is = |pointer, text| node_is_list(pointer, text, &ours, &name);
    assert_eq!(name, "mangrove host list 7");
    assert!(is(Some(0x1000), None));
    assert!(is(Some(0x1008), Some("other")));
    assert!(is(Some(0x9999), Some("mangrove host list 7")));
    assert!(is(None, Some("mangrove host list 7")));
    assert!(!is(Some(0x9999), Some("mangrove host list 70")));
    assert!(!is(Some(0x9999), None));
    assert!(!is(None, None));
    // The debug layer appends its own note to the name we gave.
    assert!(is(
        None,
        Some("mangrove host list 7 (debug layer indirect)")
    ));
    assert!(is(None, Some("mangrove host list 7 (x)")));
    assert!(!is(
        None,
        Some("mangrove host list 70 (debug layer indirect)")
    ));
    assert!(!is(None, Some("mangrove host list 7 debug layer")));
    assert!(!is(None, Some("mangrove host list 7(")));
    assert!(is(None, Some("mangrove host list 7")));
    assert_eq!(list_name(70), "mangrove host list 70");
}

/// The pointers of one list: the interface pointers it answers with
/// are all there, and another list's are not.
#[test]
fn a_list_knows_every_pointer_it_answers_with() {
    // SAFETY: plain device and list creation on the software adapter.
    unsafe {
        let Ok(adapter) = warp_adapter() else { return };
        let mut device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
            return;
        }
        let device = device.unwrap();
        // An open list holds its allocator: one each.
        let make = || -> ID3D12GraphicsCommandList {
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap()
        };
        let (a, b) = (make(), make());
        let pointers = identities(&a);
        assert!(pointers.contains(&(a.as_raw() as usize)));
        let unknown = a.cast::<windows::core::IUnknown>().unwrap();
        assert!(pointers.contains(&(unknown.as_raw() as usize)));
        let command_list = a.cast::<ID3D12CommandList>().unwrap();
        assert!(pointers.contains(&(command_list.as_raw() as usize)));
        let other = identities(&b);
        assert!(pointers.iter().all(|p| !other.contains(p)));
        // As a node: the same object by any of its pointers; a node
        // naming the other list by pointer and our name still matches.
        let name = list_name(3);
        let is = |pointer, text| node_is_list(pointer, text, &pointers, &name);
        assert!(is(Some(command_list.as_raw() as usize), None));
        assert!(!is(Some(b.as_raw() as usize), None));
        assert!(is(Some(b.as_raw() as usize), Some(&name)));
    }
}

/// A node as the runtime gives it, built by hand: `HostList::is_node`
/// reads the pointer and the copied name, and the name alone finds a
/// list the runtime records under another object.
#[test]
fn is_node_reads_the_name_the_runtime_copied() {
    let Some(host) = host() else { return };
    let Ok(list) = host.new_list() else { return };
    let mut wide: Vec<u16> = list_name(list.id).encode_utf16().collect();
    wide.push(0);
    let mut node = D3D12_AUTO_BREADCRUMB_NODE::default();
    assert!(!list.is_node(&node), "an empty node is no list");
    node.pCommandListDebugNameW = windows::core::PCWSTR(wide.as_ptr());
    assert!(list.is_node(&node), "found by its name alone");
    let mut other: Vec<u16> = list_name(list.id + 1).encode_utf16().collect();
    other.push(0);
    node.pCommandListDebugNameW = windows::core::PCWSTR(other.as_ptr());
    assert!(!list.is_node(&node), "another list's name is no match");
    // With the debug layer: our name and the layer's note, in either
    // name field; and a list whose number only starts with ours is not it.
    let note =
        std::ffi::CString::new(format!("{} (debug layer indirect)", list_name(list.id))).unwrap();
    node.pCommandListDebugNameW = windows::core::PCWSTR::null();
    node.pCommandListDebugNameA = note.as_ptr().cast();
    assert!(
        list.is_node(&node),
        "found by its ANSI name with the layer's note"
    );
    let longer =
        std::ffi::CString::new(format!("{}0 (debug layer indirect)", list_name(list.id))).unwrap();
    node.pCommandListDebugNameA = longer.as_ptr().cast();
    assert!(
        !list.is_node(&node),
        "a number that only starts with ours is no match"
    );
}

#[test]
fn parallel_batch_flush_updates_multiple_shadows_identically() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    if super::host().is_none() {
        return;
    }
    let len = 0x40000usize;
    let mut ptrs = Vec::new();
    let mut shadows = Vec::new();
    for i in 0..3usize {
        // SAFETY: fresh committed allocation, freed below.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let pattern = (0x21 + i as u8).wrapping_mul(3);
        // SAFETY: `len` committed bytes at `p`.
        unsafe { std::ptr::write_bytes(p as *mut u8, pattern, len) };
        let id = 0x9100 + i;
        crate::shadow::register(id, p as u64, len as u64);
        let shadow = crate::shadow::find(p as u64, len as u64).expect("shadow");
        ptrs.push((id, p, pattern));
        shadows.push(shadow);
    }
    let mut batch = super::Batch::default();
    for (i, &(_, p, _)) in ptrs.iter().enumerate() {
        batch.add(&shadows[i], p, len);
    }
    let copied = batch.flush();
    assert!(copied >= 3 * len);
    for (i, &(_, _, pattern)) in ptrs.iter().enumerate() {
        assert_eq!(
            shadows[i].read_host(ptrs[i].1 as u64, 4),
            vec![u32::from_le_bytes([pattern; 4]); 4]
        );
        crate::shadow::unregister(ptrs[i].0, ptrs[i].1 as u64);
        // SAFETY: our allocation.
        unsafe { VirtualFree(ptrs[i].1 as *mut _, 0, MEM_RELEASE) };
    }
}

#[test]
fn bind_pipeline_deduplicates_kept_objects_until_reset() {
    let Some(host) = host() else { return };
    let Ok(list) = host.new_list() else { return };
    let Ok((root, pso)) = crate::compute::pipeline(
        "[numthreads(1, 1, 1)] void main() {}",
        windows::core::s!("bind_pipeline_test"),
        0,
        &[],
    ) else {
        list.close();
        return;
    };

    list.bind_pipeline("test_pso", &pso, &root);
    list.bind_pipeline("test_pso", &pso, &root);
    assert_eq!(list.deferred().kept.len(), 2);
    assert_eq!(list.deferred().bound_pipelines.len(), 1);

    list.close();
    list.reset();
    assert!(list.deferred().kept.is_empty());
    assert!(list.deferred().bound_pipelines.is_empty());
    list.bind_pipeline("test_pso", &pso, &root);
    assert_eq!(list.deferred().kept.len(), 2);
    list.close();
}

#[test]
fn keep_deduplicates_repeated_objects_until_reset() {
    let Some(host) = host() else { return };
    let Ok(list) = host.new_list() else { return };
    let Some((a, _)) = host.mapped_buffer(256, false) else {
        list.close();
        return;
    };
    let Some((b, _)) = host.mapped_buffer(256, false) else {
        list.close();
        return;
    };

    list.keep(&a);
    list.keep(&a);
    assert_eq!(list.deferred().kept.len(), 1);
    assert_eq!(list.deferred().kept_ptrs.len(), 1);

    list.keep(&b);
    assert_eq!(list.deferred().kept.len(), 2);
    assert_eq!(list.deferred().kept_ptrs.len(), 2);

    list.close();
    list.reset();
    assert!(list.deferred().kept.is_empty());
    assert!(list.deferred().kept_ptrs.is_empty());

    list.keep(&a);
    assert_eq!(list.deferred().kept.len(), 1);
    assert_eq!(list.deferred().kept_ptrs.len(), 1);
    list.close();
}

/// `MANGROVE_FILL_AT_CLOSE`: a constant fill from memory the console
/// labels execute-read is copied at once and leaves no step; `=check` also
/// leaves a check and the fill as before; memory without the label, or
/// the mode off, leaves the fill as today.
#[test]
fn a_fill_from_execute_read_memory_is_made_at_close() {
    use crate::gpu_access::{self as acc, Fill, TEST_FILL, TEST_FORCE};
    use std::sync::atomic::Ordering::Release;
    let Some(host) = host() else { return };
    let Ok(list) = host.new_list() else { return };
    let labelled = vec![0x5au8; 4096];
    let plain = vec![0x6bu8; 4096];
    let base = labelled.as_ptr() as usize;
    TEST_FORCE.store(true, Release);
    acc::record(base, 4096, 0x8404);
    let _ = Fill::Off;
    let steps = |l: &HostList| l.deferred().copies.len();
    // Off: the step, labelled or not.
    TEST_FILL.store(1, Release);
    list.fill_scratch(labelled.as_ptr(), 64).expect("off");
    assert_eq!(steps(&list), 1);
    // Close: nothing for the labelled memory, the step for the rest.
    TEST_FILL.store(2, Release);
    list.fill_scratch(labelled.as_ptr().wrapping_add(256), 64)
        .expect("close");
    assert_eq!(steps(&list), 1, "no step for execute-read memory");
    list.fill_scratch(plain.as_ptr(), 64).expect("unlabelled");
    assert_eq!(
        steps(&list),
        2,
        "unlabelled memory is still filled in the preparation"
    );
    // Check: the comparison and the fill.
    TEST_FILL.store(3, Release);
    list.fill_scratch(labelled.as_ptr().wrapping_add(512), 64)
        .expect("check");
    assert_eq!(steps(&list), 4);
    TEST_FILL.store(0, Release);
    acc::forget(base, 4096);
    TEST_FORCE.store(false, Release);
    list.close();
    list.reset();
}

#[test]
fn fill_scratch_reuses_upload_until_title_copy_and_reset() {
    let Some(host) = host() else { return };
    let Ok(list) = host.new_list() else { return };
    let data = [0x11u8; 64];
    let a = list.fill_scratch(data.as_ptr(), 64).expect("first fill");
    let b = list.fill_scratch(data.as_ptr(), 64).expect("cached fill");
    assert_eq!(a, b);
    assert_eq!(list.deferred().copies.len(), 1);

    let mut dst = [0u8; 16];
    list.defer_copy(dst.as_mut_ptr(), data.as_ptr(), 16);
    let c = list
        .fill_scratch(data.as_ptr(), 64)
        .expect("after title copy");
    assert_ne!(a, c);
    assert_eq!(list.deferred().copies.len(), 3);

    list.close();
    list.reset();
    let d = list.fill_scratch(data.as_ptr(), 64).expect("after reset");
    assert_eq!(d, a, "scratch restarts from chunk 0 after reset");
    list.close();
}

#[test]
fn host_list_epoch_and_deferred_steps_track_mutations() {
    let Some(host) = host() else { return };
    let Ok(list) = host.new_list() else { return };
    let start_epoch = list.epoch();
    let start_def_epoch = list.deferred_epoch();
    assert_ne!(start_epoch, 0);
    assert_ne!(start_def_epoch, 0);
    assert_eq!(list.deferred_steps(), 0);

    let p = crate::watch::tests::pool(1);
    crate::shadow::register(p, p as u64, crate::watch::PAGE as u64);
    let shadow = crate::shadow::find(p as u64, crate::watch::PAGE as u64).expect("shadow");

    // First refresh queues 1 deferred step without invalidating other
    // already-recorded read entries; identical repeat adds no step.
    list.defer_refresh(&shadow, p, 256);
    assert_eq!(list.epoch(), start_epoch);
    assert_eq!(list.deferred_steps(), 1);

    list.defer_refresh(&shadow, p, 256);
    assert_eq!(
        list.epoch(),
        start_epoch,
        "deduplicated refresh keeps epoch"
    );
    assert_eq!(
        list.deferred_steps(),
        1,
        "deduplicated refresh adds no step"
    );

    // Deferred copy bumps both epochs, adds a step, and clears refresh dedup.
    let src = [0x22u8; 16];
    list.defer_copy(p as *mut u8, src.as_ptr(), src.len());
    let after_copy = list.epoch();
    let after_copy_def = list.deferred_epoch();
    assert_ne!(after_copy, start_epoch);
    assert_ne!(after_copy_def, start_def_epoch);
    assert_eq!(list.deferred_steps(), 2);

    // need_rebind and defer_gpu_write do not invalidate already-recorded
    // read-only descriptor preparation.
    list.need_rebind();
    assert_eq!(list.epoch(), after_copy);
    assert_eq!(list.deferred_epoch(), after_copy_def);
    assert!(list.take_rebind());

    list.defer_gpu_write(&shadow, p, 256, false);
    assert_eq!(list.epoch(), after_copy);
    assert_eq!(list.deferred_epoch(), after_copy_def);
    assert_eq!(list.deferred_steps(), 3);

    // Reset advances both epochs and clears queued deferred steps.
    list.close();
    list.reset();
    assert_ne!(list.epoch(), after_copy);
    assert_ne!(list.deferred_epoch(), after_copy_def);
    assert_eq!(list.deferred_steps(), 0);
    list.close();

    crate::shadow::unregister(p, p as u64);
}

#[test]
fn host_list_will_write_and_batch_flags_reflect_deferred_steps() {
    let Some(host) = host() else { return };
    let Ok(producer) = host.new_list() else {
        return;
    };
    let Ok(consumer) = host.new_list() else {
        return;
    };

    let mut word = 0u64;
    let addr = (&raw mut word) as u64;
    let wait_ge_5 = crate::hold::ValueWait {
        address: addr,
        bytes: 8,
        comparison: 7, // GREATER_EQUAL
        reference: 5,
        mask: u64::MAX,
    };
    let wait_ge_9 = crate::hold::ValueWait {
        address: addr,
        bytes: 8,
        comparison: 7,
        reference: 9,
        mask: u64::MAX,
    };

    assert!(!producer.will_write(&wait_ge_5));
    producer.defer_write(addr as *mut u8, crate::queue::Written::Value(7), 8);
    assert!(producer.will_write(&wait_ge_5));
    assert!(!producer.will_write(&wait_ge_9));
    // A later timestamp write to the same address is unknown at submission time.
    producer.defer_write(addr as *mut u8, crate::queue::Written::GpuTimestamp, 8);
    assert!(!producer.will_write(&wait_ge_5));
    // A later value write restores a known satisfying value.
    producer.defer_write(addr as *mut u8, crate::queue::Written::Value(9), 8);
    assert!(producer.will_write(&wait_ge_9));

    assert_eq!(producer.batch_flags(), crate::hold::BatchFlags::default());
    let src = [0x22u8; 16];
    let mut dst = [0u8; 16];
    producer.defer_copy(dst.as_mut_ptr(), src.as_ptr(), 16);
    let p_flags = producer.batch_flags();
    assert!(p_flags.has_title_copy && p_flags.has_cpu_read);
    assert!(!p_flags.has_gpu_write && !p_flags.has_after && !p_flags.has_textures);

    consumer.defer_after(|| {});
    let c_flags = consumer.batch_flags();
    assert!(c_flags.has_after);
    assert!(crate::hold::can_join_batch(p_flags, c_flags, 1, 64));
    assert!(!crate::hold::can_join_batch(c_flags, p_flags, 1, 64));

    producer.close();
    consumer.close();
    host.execute_with_barriers(&[&producer, &consumer], &[false, true]);
    assert_eq!(word, 9);
}

/// A list holding a snapshot of constants (`crate::rewritten`) reads
/// title memory when its steps run, as one holding a fill does: where
/// held pieces are joined (#419) it does not follow, across a wait, a
/// segment whose shaders write, whose writes are in title memory only
/// once that segment has run. A list that reads its constants in place,
/// or whose table follows the title's slots, holds no such copy.
#[test]
fn a_list_with_a_snapshot_of_constants_joins_no_piece_after_a_shaders_writes() {
    use crate::hold::{BatchFlags, can_join_batch};
    let Some(host) = host() else { return };
    let (Ok(writer), Ok(in_place), Ok(snapshot)) =
        (host.new_list(), host.new_list(), host.new_list())
    else {
        return;
    };
    let p = crate::watch::tests::pool(1);
    crate::shadow::register(p, p as u64, crate::watch::PAGE as u64);
    let shadow = crate::shadow::find(p as u64, crate::watch::PAGE as u64).expect("shadow");

    writer.defer_gpu_write(&shadow, p, 256, false);
    let wrote = writer.batch_flags();
    assert_eq!(
        wrote,
        BatchFlags {
            has_gpu_write: true,
            ..Default::default()
        }
    );

    in_place.defer_constant(p, 32);
    in_place.defer_table(|_| {});
    assert_eq!(in_place.deferred_steps(), 2);
    assert_eq!(
        in_place.batch_flags(),
        BatchFlags::default(),
        "no copy of title memory"
    );
    assert!(can_join_batch(wrote, in_place.batch_flags(), 1, 64));

    assert!(
        snapshot.snapshot(p as u64, 32).is_some(),
        "scratch for a snapshot"
    );
    let read = snapshot.batch_flags();
    assert_eq!(
        read,
        BatchFlags {
            has_cpu_read: true,
            ..Default::default()
        },
        "as a fill"
    );
    assert!(
        !can_join_batch(wrote, read, 1, 64),
        "not after a shader's writes"
    );
    assert!(can_join_batch(read, wrote, 1, 64), "a writer may follow it");
    assert!(can_join_batch(in_place.batch_flags(), read, 1, 64));

    for list in [&writer, &in_place, &snapshot] {
        list.close();
    }
    crate::shadow::unregister(p, p as u64);
}
