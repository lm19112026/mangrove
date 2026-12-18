//! `TARPON_DEFER_RT_WORK=1`: host Metal work recorded into a title list
//! (the RT builder's pieces) keeps its place among the list's calls, whether
//! it is recorded at once or written down and replayed by the translation.
//! Runs under Wine on the Metal `d3d12.dll` (one GPU test at a time).

use super::*;
use crate::object::{Iid, guid, slot};
use std::sync::Mutex;

const QUEUE: Iid = guid(
    0x0ec870a6,
    0x5d7e,
    0x4c22,
    [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
);
const FENCE: Iid = guid(
    0x0a753dcf,
    0xc4d8,
    0x4b91,
    [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
);

/// What the works' `run` and `release` saw, by context id, in order.
static RUNS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static RELEASES: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// One scenario at a time (they share the logs above and the switches).
static ONE: Mutex<()> = Mutex::new(());

/// Encodes nothing but the fence the work must wait for and update.
unsafe extern "system" fn run(ctx: *mut std::ffi::c_void, cmdbuf: tarpon_metal::Handle, fence: tarpon_metal::Handle) {
    use tarpon_metal::{CmdBase, CmdFence, blit};
    RUNS.lock().unwrap().push(ctx as usize);
    let Some(wm) = tarpon_metal::Winemetal::get() else {
        return;
    };
    if fence == 0 {
        return;
    }
    let update = CmdFence {
        base: CmdBase::new(blit::UPDATE_FENCE),
        fence,
    };
    let mut wait = CmdFence {
        base: CmdBase::new(blit::WAIT_FOR_FENCE),
        fence,
    };
    wait.base.next.ptr = (&raw const update.base).cast();
    // SAFETY: the command buffer has no encoder open; the commands live
    // through `encodeCommands`.
    unsafe {
        let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
        (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, &wait.base);
        (wm.MTLCommandEncoder_endEncoding)(encoder);
    }
}

unsafe extern "system" fn release(ctx: *mut std::ffi::c_void) {
    RELEASES.lock().unwrap().push(ctx as usize);
}

fn work(id: usize) -> tarpon_metal::external::Work {
    tarpon_metal::external::Work {
        run,
        release,
        ctx: id as *mut std::ffi::c_void,
        label: c"test work".as_ptr(),
    }
}

struct Outcome {
    /// What the translation did to this list, in order.
    trace: Vec<String>,
    runs: Vec<usize>,
    releases: Vec<usize>,
    deferred: u64,
}

/// Records dispatches, draws and four pieces of work into a list, submits
/// it, waits, and reports what the translation did to it.
fn scenario(list_defers: bool, work_deferred: bool) -> Outcome {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    defer::force_on(list_defers);
    crate::external::DEFER_WORK_FORCE.store(
        if work_deferred { 2 } else { 1 },
        std::sync::atomic::Ordering::Relaxed,
    );
    crate::external::TRACE.lock().unwrap_or_else(|e| e.into_inner()).clear();
    RUNS.lock().unwrap().clear();
    RELEASES.lock().unwrap().clear();
    let _ = crate::external::take_work_counts();
    let device = crate::device::device();
    let create = |at: usize, args: &dyn Fn() -> This| -> This {
        let _ = (at, args);
        std::ptr::null()
    };
    let _ = create;
    let mut allocator = std::ptr::null();
    let hr = slot::<extern "system" fn(This, u32, *const Iid, *mut This) -> i32>(device, 0x48)(
        device,
        0,
        &ALLOCATOR_IIDS[0],
        &mut allocator,
    );
    assert_eq!(hr, S_OK);
    let mut list = std::ptr::null();
    let hr = slot::<extern "system" fn(This, u32, u32, This, This, *const Iid, *mut This) -> i32>(
        device, 0x60,
    )(
        device,
        0,
        0,
        allocator,
        std::ptr::null(),
        &LIST_IIDS[1],
        &mut list,
    );
    assert_eq!(hr, S_OK);
    let rec = |id: usize| {
        assert!(crate::external::record_metal_work(list, work(id)));
    };
    state::dispatch(list, 1, 1, 1);
    state::draw(list, 3, 1, 0, 0);
    rec(1);
    state::dispatch(list, 2, 1, 1);
    rec(2);
    rec(3);
    state::draw(list, 6, 1, 0, 0);
    state::dispatch(list, 4, 1, 1);
    rec(4);
    assert_eq!(close(list), S_OK);
    // Submit and wait.
    let mut queue = std::ptr::null();
    let desc = [0u32; 4];
    assert_eq!(
        slot::<extern "system" fn(This, *const u32, *const Iid, *mut This) -> i32>(device, 0x40)(
            device,
            desc.as_ptr(),
            &QUEUE,
            &mut queue
        ),
        S_OK
    );
    let mut fence = std::ptr::null();
    assert_eq!(
        slot::<extern "system" fn(This, u64, u32, *const Iid, *mut This) -> i32>(device, 0x120)(
            device, 0, 0, &FENCE, &mut fence
        ),
        S_OK
    );
    slot::<extern "system" fn(This, u32, *const This)>(queue, 0x50)(queue, 1, &list);
    slot::<extern "system" fn(This, This, u64) -> i32>(queue, 0x70)(queue, fence, 1);
    let started = std::time::Instant::now();
    while slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence) < 1 {
        assert!(started.elapsed() < std::time::Duration::from_secs(60), "the list ran");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let prefix = format!("{:#x} ", list as usize);
    let trace = crate::external::TRACE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(|l| l.strip_prefix(&prefix).map(str::to_string))
        .collect();
    let release_object = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
    release_object(list);
    release_object(allocator);
    release_object(fence);
    release_object(queue);
    crate::external::DEFER_WORK_FORCE.store(0, std::sync::atomic::Ordering::Relaxed);
    defer::force_on(false);
    Outcome {
        trace,
        runs: RUNS.lock().unwrap().clone(),
        releases: RELEASES.lock().unwrap().clone(),
        deferred: crate::external::take_work_counts().0,
    }
}

#[test]
fn host_work_keeps_its_place_in_the_list_deferred_or_not() {
    if crate::host::host().is_none() || !crate::external::metal_record_supported() {
        return; // no Metal host here
    }
    // The title's calls (Dispatch = code 2, Draw = 0) and the work between them.
    let expected: Vec<String> = [
        "cmd 2", "cmd 0", "work 0x1", "cmd 2", "work 0x2", "work 0x3", "cmd 0", "cmd 2", "work 0x4",
    ]
    .map(str::to_string)
    .to_vec();
    let at_once = scenario(true, false);
    let written_down = scenario(true, true);
    assert_eq!(at_once.deferred, 0);
    assert_eq!(written_down.deferred, 4, "all four pieces were written down");
    assert_eq!(at_once.trace, expected, "recorded at once");
    assert_eq!(
        written_down.trace, expected,
        "written down, replayed in the same place"
    );
    for o in [&at_once, &written_down] {
        assert_eq!(o.runs, [1, 2, 3, 4], "the work runs in list order");
        let mut released = o.releases.clone();
        released.sort_unstable();
        assert_eq!(released, [1, 2, 3, 4], "each context is released once");
    }
    // A list that does not defer records at once whatever the switch says.
    let plain = scenario(false, true);
    assert_eq!(plain.deferred, 0);
    assert_eq!(plain.runs, [1, 2, 3, 4]);
    let mut released = plain.releases.clone();
    released.sort_unstable();
    assert_eq!(released, [1, 2, 3, 4]);
}
