//! Unit tests of the host (split out of `host.rs`, which the
//! repository's file-size limit caps; no behaviour change).

// `mod tests` is already taken at the top of this file
use super::Batch;
use crate::backend::HostGpu;
use crate::shadow::Shadow;
use crate::watch::PAGE;
use std::sync::Arc;

/// A host copy of tracked title memory: a submission whose lists all ask
/// for it whole copies the one page the title wrote, once, and again
/// only after a step that writes title memory.
#[test]
fn a_copy_is_refreshed_once_per_submission_by_the_pages_written() {
    let p = crate::watch::tests::pool(4);
    let len = 4 * PAGE;
    crate::shadow::register(p, p as u64, len as u64);
    let Some(copy) = crate::shadow::find(p as u64, len as u64) else {
        crate::shadow::unregister(p, p as u64);
        return; // no host GPU here
    };
    let mut batch = Batch::default();
    batch.add(&copy, p, len);
    assert_eq!(batch.flush(), len, "all of it at first");
    // SAFETY: our pool, guarded since the copy took it.
    unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(7) };
    // The next submission: two lists ask for the copy.
    let mut batch = Batch::default();
    batch.add(&copy, p, len);
    batch.add(&copy, p + 100, 200);
    assert_eq!(batch.flush(), PAGE, "the page written");
    assert_eq!(copy.read_host((p + PAGE + 8) as u64, 1)[0], 7);
    // SAFETY: as above.
    unsafe { (p as *mut u8).write_volatile(1) };
    batch.add(&copy, p, len);
    assert_eq!(batch.flush(), 0, "nothing again in the submission");
    batch.title_written();
    batch.add(&copy, p, len);
    assert_eq!(batch.flush(), PAGE, "after a title write, what changed");
    crate::shadow::unregister(p, p as u64);
    drop(copy);
    crate::watch::tests::free(p);
}

/// End-to-end: `bindless::refresh` keeps >256 KiB holes disjoint through
/// `Batch::add` -> `Batch::flush`, refreshing only the viewed endpoint
/// pages and leaving the unrefreshed middle hole absent from
/// `Batch::current` so a later draw reading the middle still refreshes it.
#[test]
fn disjoint_bindless_spans_skip_middle_hole_in_batch_and_preserve_exact_current() {
    const PAGES: usize = 16; // 1 MiB (> 256 KiB merge gap)
    let p = crate::watch::tests::pool(PAGES);
    let len = PAGES * PAGE;
    crate::shadow::register(p, p as u64, len as u64);
    let Some(copy) = crate::shadow::find(p as u64, len as u64) else {
        crate::shadow::unregister(p, p as u64);
        crate::watch::tests::free(p);
        return; // no host GPU here
    };
    // Initial flush brings the copy clean and arms write-watch guards.
    let mut init = Batch::default();
    init.add(&copy, p, len);
    assert_eq!(init.flush(), len);

    // Dirty every page (head, middle hole, and tail).
    for page in 0..PAGES {
        // SAFETY: our committed pool of `PAGES` pages.
        unsafe { ((p + page * PAGE) as *mut u8).write_volatile(0x40 + page as u8) };
    }

    let viewed = crate::bindless::Viewed::with_disjoint_spans(true, true);
    viewed.set_buffer_slot(1, Some((&copy, p as u64, 4096, false)));
    viewed.set_buffer_slot(2, Some((&copy, p as u64 + 32 * 1024, 4096, false)));
    viewed.set_buffer_slot(
        3,
        Some((&copy, (p + (PAGES - 1) * PAGE) as u64, 4096, false)),
    );

    let mut batch = Batch::default();
    crate::bindless::refresh(&viewed, |s, a, l| batch.add(s, a, l));
    assert_eq!(
        batch.refreshes.len(),
        1,
        "all disjoint spans of one Shadow stay grouped into one worker entry"
    );
    assert_eq!(
        batch.refreshes[0].1.as_slice(),
        &[
            (p, p + 36 * 1024),
            (p + (PAGES - 1) * PAGE, p + (PAGES - 1) * PAGE + 4096),
        ]
    );
    // Only the viewed head (36 KiB) and tail (4 KiB) sub-intervals are
    // copied; the 14 middle pages are completely skipped.
    assert_eq!(batch.flush(), 36 * 1024 + 4096);
    assert_eq!(copy.read_host(p as u64, 1)[0] as u8, 0x40);
    assert_eq!(
        copy.read_host((p + (PAGES - 1) * PAGE) as u64, 1)[0] as u8,
        0x40 + (PAGES - 1) as u8
    );

    // A subsequent request inside the unrefreshed middle hole must NOT be
    // skipped by `Batch::current` (exact span tracking).
    let mid = p + 8 * PAGE;
    assert_ne!(
        copy.read_host(mid as u64, 1)[0] as u8,
        0x48,
        "middle hole was not copied yet"
    );
    batch.add(&copy, mid, PAGE);
    assert_eq!(batch.flush(), PAGE, "middle hole was not marked current");
    assert_eq!(copy.read_host(mid as u64, 1)[0] as u8, 0x48);

    drop(viewed);
    drop(copy);
    crate::shadow::unregister(p, p as u64);
    crate::watch::tests::free(p);
}

/// A list asking again for what the submission already brought up to
/// date copies nothing, and the copystat line says so: the skipped
/// bytes are what staying current saved the later lists.
#[test]
#[cfg(feature = "diagnostics")]
fn a_still_current_ask_is_counted_skipped() {
    let Some((p, copy)) = plain(2) else {
        return;
    };
    let len = 2 * PAGE;
    let mut batch = Batch::default();
    batch.add(&copy, p, len);
    assert!(batch.flush() > 0, "all of it at first");
    let (skips, bytes) = (
        crate::copystat::count(crate::copystat::C::Skipped),
        crate::copystat::count(crate::copystat::C::SkippedBytes),
    );
    batch.add(&copy, p, len);
    assert_eq!(batch.flush(), 0, "nothing again in the submission");
    assert!(
        crate::copystat::count(crate::copystat::C::Skipped) > skips,
        "the ask counted"
    );
    assert!(
        crate::copystat::count(crate::copystat::C::SkippedBytes) >= bytes + len as u64,
        "its bytes"
    );
    done(p, Some(copy));
}

/// A copy of `pages` pages of plain private memory, which is not the
/// runtime's: untracked, copied whole whatever was asked for. None
/// without a host GPU.
fn plain(pages: usize) -> Option<(usize, Arc<Shadow>)> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
    };
    // SAFETY: a fresh allocation, freed by `done`.
    let p = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            pages * PAGE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as usize;
    assert!(p != 0);
    crate::shadow::register(p, p as u64, (pages * PAGE) as u64);
    let copy = crate::shadow::find(p as u64, (pages * PAGE) as u64);
    if copy.is_none() {
        done(p, None);
    }
    copy.map(|c| (p, c))
}

fn done(p: usize, copy: Option<Arc<Shadow>>) {
    crate::shadow::unregister(p, p as u64);
    drop(copy);
    crate::watch::tests::free(p);
}

/// Fills `len` bytes of title memory at `at`.
fn fill(at: usize, len: usize, byte: u8) {
    // SAFETY: memory of the test's own allocations.
    unsafe { std::ptr::write_bytes(at as *mut u8, byte, len) };
}

/// A title copy of `len` bytes from `src` to `dst`, as a list's step
/// runs it.
fn title_copy(batch: &mut Batch, dst: usize, src: usize, len: usize) {
    batch.title_copied(dst, len);
    super::copy_mapped(dst as *mut u8, src as *const u8, len, true);
}

/// Runs a list holding one title copy of `len` bytes from `src` to
/// `dst` with `MANGROVE_SAME_COPIES` as `mode` on this thread (1 probe,
/// 2 skip).
fn copy_with(batch: &mut Batch, mode: u8, dst: usize, src: usize, len: usize) {
    let list = super::host().unwrap().new_list().unwrap();
    list.defer_copy(dst as *mut u8, src as *const u8, len);
    super::same_copy::TEST_MODE.with(|m| m.set(mode));
    list.run_deferred(batch, 0);
    super::same_copy::TEST_MODE.with(|m| m.set(0));
}

/// The list-steps line counts each step, and times host work.
#[test]
fn list_steps_are_counted_by_kind() {
    let Some(host) = super::host() else {
        return; // no host GPU here
    };
    let list = host.new_list().unwrap();
    list.defer_host(|| std::thread::sleep(std::time::Duration::from_millis(2)));
    let before = super::STEPS[3].load(std::sync::atomic::Ordering::Relaxed);
    let before_us =
        super::STEPS[super::STEP_NAMES.len() + 3].load(std::sync::atomic::Ordering::Relaxed);
    list.run_deferred(&mut Batch::default(), 0);
    // Another test's frame report may take the counts meanwhile.
    let (after, after_us) = (
        super::STEPS[3].load(std::sync::atomic::Ordering::Relaxed),
        super::STEPS[super::STEP_NAMES.len() + 3].load(std::sync::atomic::Ordering::Relaxed),
    );
    assert!(after > before || after >= 1, "{before} then {after}");
    assert!(
        after_us >= before_us + 2000 || after_us >= 2000,
        "{before_us} then {after_us} us"
    );
}

/// The frame report's refreshed-copies line counts each copy's
/// refreshed bytes, once per range brought up.
#[test]
fn refreshes_are_counted_by_copy() {
    let Some((p, a)) = plain(2) else {
        return; // no host GPU here
    };
    fill(p, 2 * PAGE, 0x5a);
    let before = crate::shadow::refreshed_bytes(&a);
    let mut batch = Batch::default();
    batch.add(&a, p, PAGE);
    assert_eq!(batch.flush(), PAGE);
    // Another test's frame report may take the counts meanwhile.
    let after = crate::shadow::refreshed_bytes(&a);
    assert!(
        after == before + PAGE as u64 || after == PAGE as u64,
        "{before} then {after}"
    );
    done(p, Some(a));
}

/// `MANGROVE_SAME_COPIES=skip`: a title copy whose bytes the destination
/// and its host copy hold already is left out, so the copy stays
/// current and nothing is refreshed again; with `probe` it still runs.
#[test]
fn a_title_copy_of_bytes_in_place_is_left_out() {
    // Memory another test gave back may still show elsewhere or have a
    // second copy registered: then nothing is compared (as it should
    // not be). Such memory is kept, and other memory taken. A loose
    // window another test left (up to 4 MiB, `shadow::loose`) holds 32
    // of these allocations, which come one after another from the same
    // free space, so the tries reach past two whole windows (#1136).
    const TRIES: usize = 2 * (4 << 20) / (2 * PAGE);
    let mut kept = Vec::new();
    let (p, a) = loop {
        let Some((p, a)) = plain(2) else {
            return; // no host GPU here
        };
        if !crate::watch::aliased(p, 2 * PAGE) && crate::shadow::over(p, p + 2 * PAGE).len() == 1 {
            break (p, a);
        }
        assert!(kept.len() < TRIES, "no plain memory without other copies");
        kept.push((p, a));
    };
    fill(p, 2 * PAGE, 0x5a);
    let mut batch = Batch::default();
    batch.add(&a, p, 2 * PAGE);
    assert_eq!(
        batch.flush(),
        2 * PAGE,
        "the host copy takes the title's bytes"
    );

    copy_with(&mut batch, 2, p + PAGE, p, 256);
    batch.add(&a, p, 2 * PAGE);
    assert_eq!(batch.flush(), 0, "left out: the copy is still current");

    copy_with(&mut batch, 1, p + PAGE, p, 256);
    batch.add(&a, p, 2 * PAGE);
    assert!(
        batch.flush() > 0,
        "probe: the copy ran and its destination is due again"
    );
    done(p, Some(a));
    for (p, a) in kept {
        done(p, Some(a));
    }
}

/// What comparing a title copy costs against running it, under Wine:
/// `cargo test --release -p mangrove-gpu --lib same_copy_costs --
/// --ignored --nocapture` (through `tools/macos/test-wine.sh`).
#[test]
#[ignore = "times title copies against comparing them"]
fn same_copy_costs() {
    let pages = 2 * (8 << 20) / PAGE;
    let Some((p, a)) = plain(pages) else {
        return; // no host GPU here
    };
    let half = pages / 2 * PAGE;
    fill(p, 2 * half, 0x5a);
    let mut batch = Batch::default();
    batch.add(&a, p, 2 * half);
    batch.flush();
    for len in [4 << 10, 64 << 10, 1 << 20, 8 << 20] {
        let rounds = (256 << 20) / len;
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            super::copy_mapped((p + half) as *mut u8, p as *const u8, len, true);
        }
        let copy = started.elapsed().as_secs_f64() / rounds as f64;
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            assert!(super::same_copy::in_place(p + half, p, len));
        }
        let compare = started.elapsed().as_secs_f64() / rounds as f64;
        println!(
            "{:>5} KiB: copy {:.1} us ({:.1} GB/s), compare {:.1} us ({:.1} GB/s)",
            len >> 10,
            copy * 1e6,
            len as f64 / copy / 1e9,
            compare * 1e6,
            len as f64 / compare / 1e9
        );
    }
    done(p, Some(a));
}

/// A title copy that changes the destination, or whose destination's
/// host copy holds other bytes than the title's, runs with `skip` too.
#[test]
fn a_title_copy_that_changes_anything_still_runs() {
    let Some((p, a)) = plain(2) else {
        return; // no host GPU here
    };
    fill(p, 2 * PAGE, 0x5a);
    let mut batch = Batch::default();
    batch.add(&a, p, 2 * PAGE);
    batch.flush();

    // Other bytes at the source.
    fill(p, 256, 0x11);
    copy_with(&mut batch, 2, p + PAGE, p, 256);
    // SAFETY: committed title memory.
    assert_eq!(unsafe { *((p + PAGE) as *const u8) }, 0x11, "the copy ran");
    batch.add(&a, p, 2 * PAGE);
    assert!(batch.flush() > 0);
    assert_eq!(a.read_host((p + PAGE) as u64, 1)[0], 0x1111_1111);

    // The title's source and destination agree, but the host copy holds
    // other bytes there that nothing makes due (what shaders wrote and
    // kept in the copy): the copy runs, as on the console it would
    // overwrite them, and the refresh it makes due puts the source's
    // bytes into the host copy.
    fill(p, 256, 0x77);
    fill(p + PAGE, 256, 0x77);
    batch.add(&a, p, 2 * PAGE);
    batch.flush();
    a.write_host((p + PAGE) as u64, &[0xee; 256]);
    copy_with(&mut batch, 2, p + PAGE, p, 256);
    batch.add(&a, p, 2 * PAGE);
    assert!(batch.flush() > 0, "the copy made its destination due again");
    assert_eq!(a.read_host((p + PAGE) as u64, 1)[0], 0x7777_7777);
    done(p, Some(a));
}

#[test]
fn overlapping_title_copy_refreshes_its_destination() {
    let Some((pa, a)) = plain(4) else {
        return; // no host GPU here
    };
    let (pb, b) = plain(4).expect("second host buffer");
    fill(pa, PAGE, 0x12);
    fill(pa + PAGE, PAGE, 0x34);
    fill(pb, 4 * PAGE, 0x56);
    let mut batch = Batch::default();
    batch.add(&a, pa, 4 * PAGE);
    batch.add(&b, pb, 4 * PAGE);
    let list = super::host().unwrap().new_list().unwrap();
    list.defer_move((pa + PAGE) as *mut u8, pa as *const u8, 2 * PAGE);
    list.run_deferred(&mut batch, 0);
    batch.add(&a, pa, 4 * PAGE);
    batch.add(&b, pb, 4 * PAGE);
    assert_eq!(
        batch.flush(),
        2 * PAGE + 4 * PAGE,
        "the overlapping copy's destination plus the disjoint copy deferred until flush"
    );
    assert_eq!(a.read_host((pa + PAGE) as u64, 1)[0], 0x1212_1212);
    assert_eq!(a.read_host((pa + 2 * PAGE) as u64, 1)[0], 0x3434_3434);
    assert_eq!(b.read_host(pb as u64, 1)[0], 0x5656_5656);
    batch.add(&a, pa, 4 * PAGE);
    batch.add(&b, pb, 4 * PAGE);
    assert_eq!(batch.flush(), 0, "both copies are now current");
    done(pa, Some(a));
    done(pb, Some(b));
}

#[test]
fn step_gpu_write_flushes_only_its_own_shadow() {
    // Only with `MANGROVE_PREP_AHEAD=ranges`; otherwise a write flushes all.
    let _mode = super::flight::ModeGuard::with_prep_ranges();
    let Some((pa, a)) = plain(2) else {
        return; // no host GPU here
    };
    let (pb, b) = plain(2).expect("second host buffer");
    fill(pa, 2 * PAGE, 0x21);
    fill(pb, 2 * PAGE, 0x43);
    let mut batch = Batch::default();
    batch.add(&a, pa, 2 * PAGE);
    batch.add(&b, pb, 2 * PAGE);
    let list = super::host().unwrap().new_list().unwrap();
    list.defer_gpu_write(&a, pa, 64, false);
    list.run_deferred(&mut batch, 0);
    assert_eq!(batch.refreshes.len(), 1, "only shadow b remains pending");
    assert_eq!(a.read_host(pa as u64, 1)[0], 0x2121_2121);
    assert_eq!(batch.flush(), 2 * PAGE, "disjoint shadow b flushes at end");
    assert_eq!(b.read_host(pb as u64, 1)[0], 0x4343_4343);
    let _ = a.copy_back(pa, 64);
    done(pa, Some(a));
    done(pb, Some(b));
}

/// A non-aliased title copy flushes only overlapping pending refreshes,
/// invalidates their destination coverage, and leaves disjoint pending
/// shadows queued so subsequent `add`s coalesce until final `flush()`.
#[test]
fn selective_title_copy_flushes_only_overlapping_pending_shadows() {
    let Some((pa, a)) = plain(4) else {
        return; // no host GPU here
    };
    let (pb, b) = plain(4).expect("second host buffer");
    let (pc, c) = plain(2).expect("third host buffer");
    fill(pa, 4 * PAGE, 0x11);
    fill(pb, 4 * PAGE, 0x22);
    fill(pc, 2 * PAGE, 0x33);

    let mut batch = Batch::default();
    batch.add(&a, pa, 4 * PAGE);
    batch.add(&b, pb, 4 * PAGE);
    batch.add(&c, pc, 2 * PAGE);
    assert_eq!(batch.refreshes.len(), 3);
    assert_eq!(batch.pending.len(), 3);

    // Copy into `a` (overlapping) while `b` and `c` are disjoint.
    let src = [0xAAu8; 64];
    title_copy(&mut batch, pa + PAGE, src.as_ptr() as usize, src.len());

    // `a` was flushed before the copy, while `b` and `c` stayed queued.
    assert_eq!(
        batch.refreshes.len(),
        2,
        "disjoint shadows remain queued across title_copied"
    );
    assert_eq!(batch.pending.len(), 2);
    assert_eq!(
        a.read_host(pa as u64, 1)[0],
        0x1111_1111,
        "overlapping shadow was flushed before title copy"
    );
    assert_eq!(
        b.read_host(pb as u64, 1)[0],
        0,
        "disjoint shadow was not prematurely flushed"
    );
    assert_eq!(
        c.read_host(pc as u64, 1)[0],
        0,
        "second disjoint shadow was not prematurely flushed"
    );

    // Subsequent adds for `b` and `c` coalesce into their still-pending
    // entries; `a` queues only the invalidated destination window.
    batch.add(&a, pa, 4 * PAGE);
    batch.add(&b, pb, 4 * PAGE);
    batch.add(&c, pc, 2 * PAGE);
    assert_eq!(batch.refreshes.len(), 3);
    assert_eq!(batch.pending.len(), 3);

    let dest_len = if crate::watch::fault_tracking() {
        PAGE
    } else {
        src.len()
    };
    assert_eq!(
        batch.flush(),
        dest_len + 4 * PAGE + 2 * PAGE,
        "final flush copies only `a`'s destination plus the two deferred disjoint shadows once"
    );
    assert_eq!(a.read_host((pa + PAGE) as u64, 1)[0], 0xAAAA_AAAA);
    assert_eq!(b.read_host(pb as u64, 1)[0], 0x2222_2222);
    assert_eq!(c.read_host(pc as u64, 1)[0], 0x3333_3333);

    batch.add(&a, pa, 4 * PAGE);
    batch.add(&b, pb, 4 * PAGE);
    batch.add(&c, pc, 2 * PAGE);
    assert_eq!(
        batch.flush(),
        0,
        "all three shadows are current after final flush"
    );

    done(pa, Some(a));
    done(pb, Some(b));
    done(pc, Some(c));
}

/// An aliased title copy still falls back to flushing every pending
/// shadow conservatively, even disjoint ones.
#[test]
fn aliased_title_copy_still_flushes_pending_disjoint_shadows() {
    let (a, _b) = crate::watch::tests::twin_views(2);
    let Some((pd, d)) = plain(2) else {
        return; // no host GPU here
    };
    fill(pd, 2 * PAGE, 0x44);
    let src = crate::watch::tests::pool(1);
    fill(src, PAGE, 0x55);

    let mut batch = Batch::default();
    batch.add(&d, pd, 2 * PAGE);
    assert_eq!(batch.refreshes.len(), 1);
    title_copy(&mut batch, a, src, PAGE);
    assert_eq!(
        batch.refreshes.len(),
        0,
        "aliased copy must conservatively flush pending disjoint shadows"
    );
    assert_eq!(d.read_host(pd as u64, 1)[0], 0x4444_4444);

    done(pd, Some(d));
    done(src, None);
}

/// Two copies of title memory, every list of a submission asking for
/// both whole between title copies: a title copy makes due again only
/// the bytes it wrote, and copies far apart in one copy are two
/// ranges, not what is between them.
#[test]
fn a_title_copy_makes_due_again_only_the_bytes_it_wrote() {
    let (Some((pa, a)), Some((pb, b))) = (plain(64), plain(4)) else {
        return; // no host GPU here
    };
    let (la, lb) = (64 * PAGE, 4 * PAGE);
    fill(pb, lb, 0x5a);
    let mut batch = Batch::default();
    batch.add(&a, pa, la);
    batch.add(&b, pb, lb);
    assert_eq!(batch.flush(), la + lb, "all of both at first");
    // Two copies into the big one, a list asking for both after them.
    title_copy(&mut batch, pa + 5 * PAGE, pb, PAGE);
    title_copy(&mut batch, pa + 50 * PAGE, pb, 2 * PAGE);
    batch.add(&a, pa, la);
    batch.add(&b, pb, lb);
    assert_eq!(
        batch.flush(),
        3 * PAGE,
        "the bytes written, not the 45 pages between"
    );
    assert_eq!(a.read_host((pa + 5 * PAGE) as u64, 1)[0], 0x5a5a_5a5a);
    assert_eq!(a.read_host((pa + 52 * PAGE - 4) as u64, 1)[0], 0x5a5a_5a5a);
    assert_eq!(a.read_host((pa + 52 * PAGE) as u64, 1)[0], 0, "not past it");
    assert_eq!(
        a.read_host((pa + 5 * PAGE - 4) as u64, 1)[0],
        0,
        "nor before it"
    );
    // And nothing more until the next write.
    batch.add(&a, pa, la);
    batch.add(&b, pb, lb);
    assert_eq!(batch.flush(), 0);
    // A step that may write anywhere makes everything due again.
    batch.title_written();
    batch.add(&a, pa, la);
    batch.add(&b, pb, lb);
    assert_eq!(batch.flush(), la + lb);
    done(pa, Some(a));
    done(pb, Some(b));
}

/// What a title copy wrote is checked again where it is, and only
/// there, down to the bytes where nothing is tracked.
#[test]
fn a_title_copy_within_a_page_is_refreshed_exactly_where_nothing_is_tracked() {
    let Some((p, copy)) = plain(2) else {
        return; // no host GPU here
    };
    fill(p + PAGE, 8, 0x77);
    let mut batch = Batch::default();
    batch.add(&copy, p, 2 * PAGE);
    batch.flush();
    title_copy(&mut batch, p + 100, p + PAGE, 8);
    batch.add(&copy, p, 2 * PAGE);
    let tracking = crate::watch::fault_tracking();
    // With tracking the pages the write marks changed, whole.
    assert_eq!(batch.flush(), if tracking { PAGE } else { 8 });
    assert_eq!(copy.read_host(p as u64 + 100, 1)[0], 0x7777_7777);
    done(p, Some(copy));
}

/// A range asked for in part first is current only where it covers
/// whole pages with tracking (a page taken in part stays changed, and
/// copy-back reads that as the title's write): the request for all of
/// the copy takes the ends whole.
#[test]
fn a_partial_request_leaves_the_ends_to_the_next() {
    let p = crate::watch::tests::pool(10);
    let len = 10 * PAGE;
    crate::shadow::register(p, p as u64, len as u64);
    let Some(copy) = crate::shadow::find(p as u64, len as u64) else {
        done(p, None);
        return; // no host GPU here
    };
    let mut batch = Batch::default();
    batch.add(&copy, p + 100, 6 * PAGE);
    assert_eq!(batch.flush(), 6 * PAGE, "just the bytes asked for");
    batch.add(&copy, p, len);
    let tracking = crate::watch::fault_tracking();
    let rest = if tracking { 5 * PAGE } else { 4 * PAGE };
    assert_eq!(
        batch.flush(),
        rest,
        "the pages the first took in part, and the rest"
    );
    batch.add(&copy, p, len);
    assert_eq!(batch.flush(), 0);
    // A fresh submission finds nothing changed.
    let mut batch = Batch::default();
    batch.add(&copy, p, len);
    assert_eq!(batch.flush(), if tracking { 0 } else { len });
    done(p, Some(copy));
}

/// With tracking, a title copy inside one page leaves the page taken
/// whole by the request after it, not changed for the next submission.
#[test]
fn a_title_copy_inside_a_page_takes_the_page_whole_with_tracking() {
    if !crate::watch::fault_tracking() {
        return;
    }
    let p = crate::watch::tests::pool(4);
    let len = 4 * PAGE;
    crate::shadow::register(p, p as u64, len as u64);
    let Some(copy) = crate::shadow::find(p as u64, len as u64) else {
        done(p, None);
        return; // no host GPU here
    };
    let mut batch = Batch::default();
    batch.add(&copy, p, len);
    assert_eq!(batch.flush(), len);
    let from = [0x33u8; 50];
    title_copy(&mut batch, p + PAGE + 100, from.as_ptr() as usize, 50);
    batch.add(&copy, p, len);
    assert_eq!(batch.flush(), PAGE, "the page the copy touched, once");
    assert_eq!(copy.read_host((p + PAGE + 100) as u64, 1)[0], 0x3333_3333);
    let mut next = Batch::default();
    next.add(&copy, p, len);
    assert_eq!(next.flush(), 0, "not left changed for the next submission");
    done(p, Some(copy));
}

/// Pages the runtime maps at two addresses: a title copy at one
/// changes what a copy of the other holds, so it makes everything due
/// again, as any step that may write anywhere does.
#[test]
fn a_title_copy_into_pages_shown_elsewhere_makes_everything_due_again() {
    let (a, b) = crate::watch::tests::twin_views(2);
    let len = 2 * PAGE;
    crate::shadow::register(a, a as u64, len as u64);
    crate::shadow::register(b, b as u64, len as u64);
    let (Some(ca), Some(cb)) = (
        crate::shadow::find(a as u64, len as u64),
        crate::shadow::find(b as u64, len as u64),
    ) else {
        crate::shadow::unregister(a, a as u64);
        crate::shadow::unregister(b, b as u64);
        return; // no host GPU here
    };
    let src = crate::watch::tests::pool(1);
    fill(src, PAGE, 0x42);
    let mut batch = Batch::default();
    batch.add(&ca, a, len);
    batch.add(&cb, b, len);
    batch.flush();
    // Through the first view; the second shows it too.
    title_copy(&mut batch, a, src, PAGE);
    batch.add(&ca, a, len);
    batch.add(&cb, b, len);
    batch.flush();
    assert_eq!(
        cb.read_host(b as u64, 1)[0],
        0x4242_4242,
        "the other view's copy has it"
    );
    assert_eq!(ca.read_host(a as u64, 1)[0], 0x4242_4242);
    crate::shadow::unregister(a, a as u64);
    crate::shadow::unregister(b, b as u64);
    done(src, None);
}

#[test]
fn batch_pool_recycles_cleanly() {
    let mut batch = Batch::take();
    batch.pending.insert(0x1234_5678, 0);
    batch.extents.flushed(0x1234_5678, 0x1000, 0x2000);
    let cap = batch.pending.capacity();
    let viewed = Arc::new(crate::bindless::Viewed::new(false));
    super::HostList::run_steps(&mut batch, &[super::Step::Slot(viewed.clone(), 0)]);
    assert!(batch.slot_indices.capacity() > 0);
    let slots = batch.slot_indices.as_ptr();
    super::HostList::run_steps(&mut batch, &[super::Step::Slot(viewed, 1)]);
    assert_eq!(batch.slot_indices.as_ptr(), slots);
    assert!(batch.slot_indices.is_empty());
    drop(batch);

    let recycled = Batch::take();
    assert!(recycled.pending.is_empty());
    assert!(recycled.current.is_empty());
    assert!(recycled.refreshes.is_empty());
    assert!(recycled.pending.capacity() >= cap);
    assert!(recycled.slot_indices.is_empty());
}
