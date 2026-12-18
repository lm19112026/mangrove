//! `TARPON_RT_PREENCODE_REQUEUE` (`preencode.rs`): where one piece is encoded in place and the pre-encodes of the
//! pieces after it are undone, those pieces go back to the pool (in ask order, right after the in-place piece)
//! instead of being encoded in place one after another. The adopt rules do not change: a requeued piece is adopted
//! only from the front of the line and only where its inputs at the launch equal the ones its second encode read.
//!
//! As `rt_preencode.rs`, with a fake unix side (`tx`), fake inputs and pieces that encode nothing. The switch is
//! flipped per phase through `TARPON_AB` (`TarponAbSetPhase`), as in the game.
//!
//! With the Metal route's Wine: `tools/macos/test-wine.sh -p tarpon-d3d12 --test rt_requeue`.
//! Skipped where winemetal is not installed.

#![cfg(windows)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tarpon_metal::external::Work;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ev {
    /// A piece ran: (id, on the pool thread, command buffer, fence).
    Run(u64, bool, u64, u64),
    /// A transaction: (op 1 begin, 2 end, 3 adopt, 4 abort, command buffer).
    Tx(u32, u64),
}

static EVENTS: Mutex<Vec<Ev>> = Mutex::new(Vec::new());
/// Each piece's current inputs word (default 0): a test changes it to differ.
static INPUTS: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
/// Pieces that taint themselves on the pool thread.
static TAINTS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
/// Pieces whose pool encode sleeps (ms).
static SLOW: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);

fn on_pool() -> bool {
    std::thread::current().name().is_some_and(|n| n.contains("pre-encode"))
}

unsafe extern "system" fn run(ctx: *mut c_void, cmdbuf: u64, fence: u64) {
    let id = ctx as u64;
    if on_pool() {
        if TAINTS.lock().unwrap().contains(&id) {
            tarpon_d3d12::TarponPreEncodeTaint();
        }
        let ms = SLOW.lock().unwrap().as_ref().and_then(|m| m.get(&id).copied()).unwrap_or(0);
        if ms > 0 {
            std::thread::sleep(Duration::from_millis(ms));
        }
    }
    EVENTS.lock().unwrap().push(Ev::Run(id, on_pool(), cmdbuf, fence));
}

unsafe extern "system" fn release(_ctx: *mut c_void) {}

/// While set, a begin answers "not ready" (the unix side is not initialised yet).
static NOT_READY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

unsafe extern "system" fn tx(op: u32, cmdbuf: u64) -> u32 {
    if op == 1 && NOT_READY.load(std::sync::atomic::Ordering::Relaxed) {
        return u32::MAX - 1;
    }
    EVENTS.lock().unwrap().push(Ev::Tx(op, cmdbuf));
    // The end: not dirty, three journal entries.
    if op == 2 { 3 << 1 } else { 0 }
}

unsafe extern "system" fn inputs(ctx: *mut c_void, _fence_set: u32, out: *mut u64, cap: usize) -> usize {
    let v = INPUTS.lock().unwrap().as_ref().and_then(|m| m.get(&(ctx as u64)).copied()).unwrap_or(0);
    let words = [1u64, 1, v];
    if words.len() <= cap {
        // SAFETY: `out` has room for `cap` words.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), out, words.len()) };
    }
    words.len()
}

fn set_inputs(id: u64, v: u64) {
    INPUTS.lock().unwrap().get_or_insert_with(HashMap::new).insert(id, v);
}

fn device() -> Option<ID3D12Device> {
    let mut out = std::ptr::null_mut();
    // SAFETY: our own D3D12CreateDevice with a valid out-pointer.
    let hr = unsafe {
        tarpon_d3d12::D3D12CreateDevice(
            std::ptr::null_mut(),
            D3D_FEATURE_LEVEL_12_0,
            &ID3D12Device::IID,
            &mut out,
        )
    };
    // SAFETY: on success `out` is an ID3D12Device we own.
    (hr.is_ok() && !out.is_null()).then(|| unsafe { ID3D12Device::from_raw(out) })
}

/// A closed list holding the pieces `ids`, labelled as RT work.
fn list_of(device: &ID3D12Device, ids: &[u64], label: &std::ffi::CStr) -> ID3D12CommandList {
    // SAFETY: plain D3D12 calls; `TarponMetalRecord` takes the work by value.
    unsafe {
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("an allocator");
        let l: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("a list");
        for &id in ids {
            let work = Work { run, release, ctx: id as *mut c_void, label: label.as_ptr() };
            let hr = tarpon_d3d12::TarponMetalRecord(l.as_raw(), &work);
            assert!(hr.is_ok(), "recorded");
        }
        l.Close().expect("closed");
        l.cast().expect("a command list")
    }
}

fn execute(queue: &ID3D12CommandQueue, fence: &ID3D12Fence, value: u64, lists: &[Option<ID3D12CommandList>]) {
    // SAFETY: plain D3D12 calls on live objects.
    unsafe {
        queue.ExecuteCommandLists(lists);
        queue.Signal(fence, value).expect("signalled");
        let began = Instant::now();
        while fence.GetCompletedValue() < value {
            assert!(began.elapsed().as_secs() < 30, "submission {value} is done");
            std::thread::yield_now();
        }
    }
}

fn ask(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) -> u32 {
    // SAFETY: live lists and queue of this DLL.
    unsafe { tarpon_d3d12::TarponPreEncode(queue.as_raw(), lists.as_ptr(), lists.len() as u32, 0) }
}

fn take_events() -> Vec<Ev> {
    std::mem::take(&mut *EVENTS.lock().unwrap())
}

/// Waits until the pool has finished `n` pieces (a run each, or a taint's abort).
fn wait_pool_runs(n: usize) {
    let began = Instant::now();
    while EVENTS.lock().unwrap().iter().filter(|e| matches!(e, Ev::Run(_, true, ..))).count() < n {
        assert!(began.elapsed().as_secs() < 30, "{n} pieces encoded early");
        std::thread::sleep(Duration::from_millis(2));
    }
    // The end (and an abort) of the last follows its run.
    std::thread::sleep(Duration::from_millis(30));
}

/// Each transaction with the piece it was for: (position, op, piece id). The command buffer handle can be
/// reused by a later piece (a freed one), so a piece is found by the pool run of that handle next to it: a
/// begin is followed by the run, every other op comes after it.
fn txs(ev: &[Ev]) -> Vec<(usize, u32, u64)> {
    let mut out = Vec::new();
    for (p, e) in ev.iter().enumerate() {
        let Ev::Tx(op, c) = e else { continue };
        let run = |range: &mut dyn Iterator<Item = usize>| -> Option<u64> {
            for q in range {
                if let Ev::Run(id, true, c2, _) = ev[q]
                    && c2 == *c {
                        return Some(id);
                    }
            }
            None
        };
        let id = if *op == 1 { run(&mut (p + 1..ev.len())) } else { run(&mut (0..p).rev()) };
        out.push((p, *op, id.unwrap_or(0)));
    }
    out
}

fn ids(ev: &[Ev], pool: Option<bool>) -> Vec<u64> {
    ev.iter()
        .filter_map(|e| if let Ev::Run(i, p, ..) = e { pool.is_none_or(|w| w == *p).then_some(*i) } else { None })
        .collect()
}

fn tx_ids(ev: &[Ev], op: u32) -> Vec<u64> {
    txs(ev).into_iter().filter(|x| x.1 == op).map(|x| x.2).collect()
}

const REQ: u32 = 1;

fn phase(on: bool) {
    tarpon_d3d12::TarponAbSetPhase(if on { REQ } else { 0 });
}

/// Pool runs of `id` so far in `ev`.
fn pool_runs_of(ev: &[Ev], id: u64) -> usize {
    ev.iter().filter(|e| matches!(e, Ev::Run(i, true, ..) if *i == id)).count()
}

/// Waits until the pool ran `id` `n` times in total since the events were last taken (and its end/abort followed).
fn wait_runs_of(id: u64, n: usize) {
    let began = Instant::now();
    while pool_runs_of(&EVENTS.lock().unwrap(), id) < n {
        assert!(began.elapsed().as_secs() < 30, "piece {id} encoded {n} times by the pool");
        std::thread::sleep(Duration::from_millis(2));
    }
    std::thread::sleep(Duration::from_millis(30));
}

/// The transaction ops of `id`, in order.
fn ops_of(ev: &[Ev], id: u64) -> Vec<u32> {
    txs(ev).into_iter().filter(|x| x.2 == id).map(|x| x.1).collect()
}

/// Every piece's transactions: chunks of begin, end, then abort (undone) or adopt (the last chunk only).
fn well_formed(ops: &[u32]) -> bool {
    ops.len().is_multiple_of(3)
        && ops.chunks(3).enumerate().all(|(i, c)| {
            c[0] == 1 && c[1] == 2 && (c[2] == 4 || (c[2] == 3 && (i + 1) * 3 == ops.len()))
        })
}

/// Begin position of the `k`-th (0-based) pool encode of `id`.
fn run_pos(ev: &[Ev], id: u64, pool: bool, k: usize) -> usize {
    ev.iter()
        .enumerate()
        .filter(|(_, e)| matches!(e, Ev::Run(i, p, ..) if *i == id && *p == pool))
        .nth(k)
        .map(|(p, _)| p)
        .unwrap_or_else(|| panic!("run {k} of piece {id} (pool {pool}) in {ev:?}"))
}

fn no_leak(label: &str) {
    std::thread::sleep(Duration::from_millis(30));
    let (made, handed, released, alive) = tarpon_d3d12::preencode_buffers();
    assert_eq!(
        alive as usize,
        tarpon_d3d12::preencode_outstanding(),
        "{label}: made {made}, handed {handed}, released {released}: command buffers leaked"
    );
}

#[test]
fn pieces_after_an_in_place_one_go_back_to_the_pool_and_are_adopted_exactly() {
    // SAFETY: set before anything of d3d12 reads them, in this test's own process (its only test).
    unsafe {
        std::env::set_var("TARPON_AB", "TARPON_RT_PREENCODE_REQUEUE");
        std::env::set_var("TARPON_ENCODE_PARALLEL", "3");
        std::env::set_var("TARPON_D3D12_ENCODE_PART_MIN", "1");
    }
    let Some(device) = device() else {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return;
    };
    // SAFETY: the registered functions have the ABI the exports document and live for the process.
    unsafe {
        tarpon_d3d12::TarponRtProbeRegister(inputs as *const () as usize);
        tarpon_d3d12::TarponRtTxRegister(tx as *const () as usize);
    }
    let label = c"RT TLAS (Metal+exact top)";
    // SAFETY: plain D3D12 calls.
    let (queue, fence): (ID3D12CommandQueue, ID3D12Fence) = unsafe {
        (
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).expect("a queue"),
            device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence"),
        )
    };
    let mut value = 0u64;
    let counts = || tarpon_d3d12::preencode_counts();

    // 1. Switch off (the negative control): flight A = [4, 5], flight B = [6], 5's inputs changed. 6's pre-encode
    // is undone with 5's and 6 is encoded in place at its launch; the pool never encodes 6 again.
    phase(false);
    let (a, b) = ([Some(list_of(&device, &[4, 5], label))], [Some(list_of(&device, &[6], label))]);
    assert_eq!(ask(&queue, &a) + ask(&queue, &b), 3);
    wait_pool_runs(3);
    set_inputs(5, 1);
    for f in [&a, &b] {
        value += 1;
        execute(&queue, &fence, value, f);
    }
    let ev = take_events();
    assert_eq!(tx_ids(&ev, 3), [4], "{ev:?}");
    assert_eq!(tx_ids(&ev, 4), [6, 5], "newest first: {ev:?}");
    assert_eq!(ids(&ev, Some(false)), [5, 6], "both in place: {ev:?}");
    assert_eq!(pool_runs_of(&ev, 6), 1, "off: the pool does not encode 6 again: {ev:?}");
    no_leak("off");

    // 2. Switch on: the same flights. 6 goes back to the pool at the abort, is encoded again after the in-place
    // 5, and is adopted at its launch: no in-place encode of 6, exactly one more pool encode, adopted once.
    phase(true);
    let before = counts();
    let (a, b) = ([Some(list_of(&device, &[14, 15], label))], [Some(list_of(&device, &[16], label))]);
    assert_eq!(ask(&queue, &a) + ask(&queue, &b), 3);
    wait_pool_runs(3);
    set_inputs(15, 1);
    value += 1;
    execute(&queue, &fence, value, &a);
    wait_runs_of(16, 2);
    value += 1;
    execute(&queue, &fence, value, &b);
    let ev = take_events();
    assert_eq!(tx_ids(&ev, 3), [14, 16], "14 adopted, then the requeued 16: {ev:?}");
    assert_eq!(tx_ids(&ev, 4), [16, 15], "aborted newest first (16's first encode, then 15): {ev:?}");
    assert_eq!(ids(&ev, Some(false)), [15], "only the piece that differs is encoded in place: {ev:?}");
    assert_eq!(pool_runs_of(&ev, 16), 2, "encoded twice on the pool (the first undone), never in place: {ev:?}");
    assert_eq!(ops_of(&ev, 16), [1, 2, 4, 1, 2, 3], "begin, end, abort, then begin, end, adopt: {ev:?}");
    assert_eq!(ops_of(&ev, 15), [1, 2, 4], "{ev:?}");
    assert!(
        run_pos(&ev, 15, false, 0) < run_pos(&ev, 16, true, 1),
        "the second encode of 16 comes after the in-place 15 (the line's order): {ev:?}"
    );
    let now = counts();
    assert_eq!(now[2] - before[2], 2, "adopted: 14 and the requeued 16");
    no_leak("on");

    // 3. The exactness of a requeued piece: its inputs change after the requeue, so its second encode is not
    // adopted; it is undone and encoded in place (the negative test of the adopt rule).
    let (a, b) = ([Some(list_of(&device, &[24, 25], label))], [Some(list_of(&device, &[26], label))]);
    assert_eq!(ask(&queue, &a) + ask(&queue, &b), 3);
    wait_pool_runs(3);
    set_inputs(25, 1);
    value += 1;
    execute(&queue, &fence, value, &a);
    wait_runs_of(26, 2);
    set_inputs(26, 9);
    value += 1;
    execute(&queue, &fence, value, &b);
    let ev = take_events();
    assert_eq!(tx_ids(&ev, 3), [24], "26's second encode is not adopted: {ev:?}");
    assert_eq!(ops_of(&ev, 26), [1, 2, 4, 1, 2, 4], "undone twice: {ev:?}");
    assert_eq!(ids(&ev, Some(false)), [25, 26], "26 encoded in place at its launch: {ev:?}");
    set_inputs(25, 0);
    set_inputs(26, 0);
    no_leak("changed after requeue");

    // 4. Several pieces go back in ask order: the pool encodes them in the order they were asked.
    let (a, b, c) = (
        [Some(list_of(&device, &[34, 35], label))],
        [Some(list_of(&device, &[36, 37], label))],
        [Some(list_of(&device, &[38], label))],
    );
    assert_eq!(ask(&queue, &a) + ask(&queue, &b) + ask(&queue, &c), 5);
    wait_pool_runs(5);
    set_inputs(35, 1);
    value += 1;
    execute(&queue, &fence, value, &a);
    wait_runs_of(38, 2);
    set_inputs(35, 0);
    for f in [&b, &c] {
        value += 1;
        execute(&queue, &fence, value, f);
    }
    let ev = take_events();
    assert_eq!(tx_ids(&ev, 3), [34, 36, 37, 38], "{ev:?}");
    // The pool's encodes after the in-place 35 (the first encodes of 36..38 came before it).
    let after_35 = ev.iter().position(|e| matches!(e, Ev::Run(35, false, ..))).expect("35 in place");
    let again: Vec<u64> = ev[after_35..]
        .iter()
        .filter_map(|e| if let Ev::Run(i, true, ..) = e { Some(*i) } else { None })
        .filter(|i| [36, 37, 38].contains(i))
        .collect();
    assert_eq!(again, [36, 37, 38], "handed back in ask order: {ev:?}");
    assert_eq!(ids(&ev, Some(false)), [35], "only 35 in place: {ev:?}");
    no_leak("several");

    // 5. Many rounds, mixed, with the switch flipped per round: no leak, nothing outstanding in the end, never a
    // piece encoded in place that was not undone first.
    for round in 0..40u64 {
        phase(round % 2 == 0);
        let base = 100 + round * 10;
        let (a, b) = (
            [Some(list_of(&device, &[base, base + 1], label))],
            [Some(list_of(&device, &[base + 2, base + 3], label))],
        );
        assert_eq!(ask(&queue, &a) + ask(&queue, &b), 4);
        wait_pool_runs(4);
        take_events();
        if round % 3 != 2 {
            set_inputs(base + 1, 50 + round);
        }
        value += 1;
        execute(&queue, &fence, value, &a);
        if round % 4 == 1 {
            // Dropped without a launch: its pre-encodes are orphans.
            drop(b);
        } else {
            std::thread::sleep(Duration::from_millis(40));
            value += 1;
            execute(&queue, &fence, value, &b);
        }
        let ev = take_events();
        for id in [base, base + 1, base + 2, base + 3] {
            let ops = ops_of(&ev, id);
            assert!(well_formed(&ops), "round {round}, piece {id}: {ops:?} in {ev:?}");
        }
        set_inputs(base + 1, 0);
        no_leak(&format!("round {round}"));
    }
    // One more ordinary launch reaps what the orphans left.
    phase(false);
    let f = [Some(list_of(&device, &[9000, 9001], label))];
    assert_eq!(ask(&queue, &f), 2);
    wait_pool_runs(2);
    value += 1;
    execute(&queue, &fence, value, &f);
    take_events();
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(tarpon_d3d12::preencode_outstanding(), 0, "nothing outstanding in the end");
    let (made, handed, released, alive) = tarpon_d3d12::preencode_buffers();
    assert_eq!(alive, 0, "made {made} = handed {handed} + released {released}: none alive");

    // 6. Before INIT: begins answer "not ready" (the unix side is not initialised). Asks, an in-place piece and a
    // requeue-capable abort meet no open transaction; pre-encoding is not given up, and once ready the next flights
    // are pre-encoded, aborted, requeued and adopted again.
    phase(true);
    NOT_READY.store(true, std::sync::atomic::Ordering::Relaxed);
    for round in 0..3u64 {
        let base = 9100 + round * 10;
        let (a, b) = ([Some(list_of(&device, &[base, base + 1], label))], [Some(list_of(&device, &[base + 2], label))]);
        assert_eq!(ask(&queue, &a) + ask(&queue, &b), 3);
        std::thread::sleep(Duration::from_millis(60));
        take_events();
        for f in [&a, &b] {
            value += 1;
            execute(&queue, &fence, value, f);
        }
        let ev = take_events();
        assert_eq!(ids(&ev, Some(false)), [base, base + 1, base + 2], "in place, in order: {ev:?}");
        assert!(tx_ids(&ev, 2).is_empty() && tx_ids(&ev, 3).is_empty() && tx_ids(&ev, 4).is_empty(), "{ev:?}");
    }
    NOT_READY.store(false, std::sync::atomic::Ordering::Relaxed);
    let (a, b) = ([Some(list_of(&device, &[9200, 9201], label))], [Some(list_of(&device, &[9202], label))]);
    assert_eq!(ask(&queue, &a) + ask(&queue, &b), 3);
    wait_pool_runs(3);
    set_inputs(9201, 1);
    value += 1;
    execute(&queue, &fence, value, &a);
    wait_runs_of(9202, 2);
    value += 1;
    execute(&queue, &fence, value, &b);
    let ev = take_events();
    assert_eq!(tx_ids(&ev, 3), [9200, 9202], "pre-encoding and the requeue work after the not-ready flights: {ev:?}");
    set_inputs(9201, 0);
    no_leak("after not ready");
}
