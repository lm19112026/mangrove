//! `TARPON_RT_PREENCODE=2` (`preencode.rs`): pieces of recorded Metal work labelled as ray-tracing builds are
//! encoded ahead on a pool thread when `TarponPreEncode` asks, and adopted or aborted at their place in the
//! launch.
//!
//! The pieces here encode nothing (an empty command buffer is a legal one): each `run` writes down who ran it,
//! and a fake transaction function (what `tarpon-hle` gives for the unix side's `PRE_BEGIN`, `PRE_END`,
//! `PRE_ADOPT`, `PRE_ABORT`) writes down every transaction, so the tests see the exact order of everything the
//! unix side would have been told: which pieces were encoded on the pool, which were adopted, which were
//! aborted (newest first, before the in-place encode that caused it) and which were encoded in place. A fake
//! inputs function gives each piece's inputs, which a test changes to force an abort.
//!
//! With the Metal route's Wine: `tools/macos/test-wine.sh -p tarpon-d3d12 --test rt_preencode`.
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

/// The rules every scenario keeps: (1) in-place runs are in ascending piece order; (2) at an in-place run of
/// piece k, every piece after k that was pre-encoded and not adopted yet has been aborted before it; the aborts
/// right before an in-place run are newest first; (3) every piece's transactions are begin, end, then one of
/// adopt or abort.
fn check_order(ev: &[Ev]) {
    let t = txs(ev);
    let ops_of = |id: u64| t.iter().filter(|x| x.2 == id).map(|x| x.1).collect::<Vec<_>>();
    let mut last_in_place = 0;
    for (p, e) in ev.iter().enumerate() {
        let Ev::Run(k, false, ..) = e else { continue };
        assert!(*k > last_in_place, "in-place runs in launch order: {ev:?}");
        last_in_place = *k;
        for (q, op, j) in &t {
            if *op == 1 && *q < p && *j > *k {
                let closed = t.iter().any(|x| x.2 == *j && x.1 == 4 && x.0 < p);
                assert!(closed, "piece {j} was encoded before piece {k} in place and not aborted first: {ev:?}");
            }
        }
        let aborted: Vec<u64> = t.iter().filter(|x| x.1 == 4 && x.0 < p && p - x.0 <= t.len() + 1).map(|x| x.2).collect();
        let _ = aborted;
    }
    // Aborts that run together are newest first.
    for w in t.windows(2) {
        if w[0].1 == 4 && w[1].1 == 4 && w[1].0 == w[0].0 + 1 {
            assert!(w[0].2 > w[1].2, "aborts are newest first: {ev:?}");
        }
    }
    for (_, _, id) in &t {
        let ops = ops_of(*id);
        assert!(ops == [1, 2, 3] || ops == [1, 2, 4], "piece {id}: transactions {ops:?} in {ev:?}");
    }
}

fn ids(ev: &[Ev], pool: Option<bool>) -> Vec<u64> {
    ev.iter()
        .filter_map(|e| if let Ev::Run(i, p, ..) = e { pool.is_none_or(|w| w == *p).then_some(*i) } else { None })
        .collect()
}

fn tx_ids(ev: &[Ev], op: u32) -> Vec<u64> {
    txs(ev).into_iter().filter(|x| x.1 == op).map(|x| x.2).collect()
}

#[test]
fn early_command_buffers_are_adopted_in_order_aborted_newest_first_and_safe_to_flip() {
    // SAFETY: set before anything of d3d12 reads them, in this test's own process (its only test): submissions
    // are cut into parts, so the pieces meet the parts' turns.
    unsafe {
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
    let mut counts = tarpon_d3d12::preencode_counts();
    let delta = |now: [u64; 5], before: [u64; 5]| std::array::from_fn::<u64, 5, _>(|i| now[i] - before[i]);

    // 1. Nothing asked yet: pieces are encoded in place, in order, no transactions, nothing counted.
    let flight = [Some(list_of(&device, &[1, 2], label)), Some(list_of(&device, &[3], label))];
    value += 1;
    execute(&queue, &fence, value, &flight);
    let ev = take_events();
    assert_eq!(ids(&ev, None), [1, 2, 3]);
    assert!(ev.iter().all(|e| matches!(e, Ev::Run(_, false, c, _) if *c != 0)), "in place, on a command buffer, no transactions");
    assert_eq!(tarpon_d3d12::preencode_counts(), counts, "the switch off counts nothing");
    let in_place_args = ev.iter().filter_map(|e| if let Ev::Run(i, _, c, f) = e { Some((*i, *c != 0, *f != 0)) } else { None }).collect::<Vec<_>>();

    // 0. Asked before the unix side is initialised: every begin answers "not ready". The pieces are encoded in
    // place, in order, no transaction is left open, and pre-encoding is not given up: once ready, the next
    // flight is pre-encoded and adopted.
    NOT_READY.store(true, std::sync::atomic::Ordering::Relaxed);
    for round in 0..3u64 {
        let flight = [Some(list_of(&device, &[900 + round * 2, 901 + round * 2], label))];
        assert_eq!(ask(&queue, &flight), 2);
        std::thread::sleep(Duration::from_millis(60));
        value += 1;
        execute(&queue, &fence, value, &flight);
        let ev = take_events();
        assert_eq!(ids(&ev, Some(false)), [900 + round * 2, 901 + round * 2], "encoded in place: {ev:?}");
        assert!(tx_ids(&ev, 3).is_empty() && tx_ids(&ev, 2).is_empty(), "no transaction past the begin: {ev:?}");
    }
    NOT_READY.store(false, std::sync::atomic::Ordering::Relaxed);
    counts = tarpon_d3d12::preencode_counts();
    let flight = [Some(list_of(&device, &[950, 951], label))];
    assert_eq!(ask(&queue, &flight), 2);
    wait_pool_runs(2);
    value += 1;
    execute(&queue, &fence, value, &flight);
    let ev = take_events();
    check_order(&ev);
    assert_eq!(tx_ids(&ev, 3), [950, 951], "pre-encoding still works after the not-ready flights");
    assert_eq!(tarpon_d3d12::preencode_counts()[2] - counts[2], 2);
    counts = tarpon_d3d12::preencode_counts();

    // 2. Asked: encoded on the pool in list order inside transactions, adopted at their places in order.
    let flight = [Some(list_of(&device, &[1, 2], label)), Some(list_of(&device, &[3], label))];
    assert_eq!(ask(&queue, &flight), 3);
    wait_pool_runs(3);
    value += 1;
    execute(&queue, &fence, value, &flight);
    let ev = take_events();
    check_order(&ev);
    assert_eq!(ids(&ev, None), [1, 2, 3], "pool order is list order");
    assert_eq!(ids(&ev, Some(true)), [1, 2, 3], "encoded on the pool thread, not again in place");
    assert_eq!(tx_ids(&ev, 1), [1, 2, 3]);
    assert_eq!(tx_ids(&ev, 2), [1, 2, 3]);
    assert_eq!(tx_ids(&ev, 3), [1, 2, 3], "adopted in order");
    assert!(tx_ids(&ev, 4).is_empty());
    let early_args = ev.iter().filter_map(|e| if let Ev::Run(i, _, c, f) = e { Some((*i, *c != 0, *f != 0)) } else { None }).collect::<Vec<_>>();
    assert_eq!(early_args, in_place_args, "the same pieces get a command buffer and the fence either way");
    let now = tarpon_d3d12::preencode_counts();
    assert_eq!(delta(now, counts), [3, 3, 3, 0, 0], "asked, encoded, adopted; none aborted or in place");
    counts = now;

    // 3. A piece whose inputs changed between its pre-encode and the launch: the earlier one is adopted; this one
    // and the newer one are aborted, newest first, and then both are encoded in place.
    let flight = [Some(list_of(&device, &[4, 5, 6], label))];
    assert_eq!(ask(&queue, &flight), 3);
    wait_pool_runs(3);
    set_inputs(5, 1);
    value += 1;
    execute(&queue, &fence, value, &flight);
    let ev = take_events();
    check_order(&ev);
    assert_eq!(tx_ids(&ev, 3), [4]);
    assert_eq!(tx_ids(&ev, 4), [6, 5], "aborted newest first");
    assert_eq!(ids(&ev, Some(false)), [5, 6]);
    let abort_at = ev.iter().position(|e| matches!(e, Ev::Tx(4, _))).unwrap();
    let in_place_at = ev.iter().position(|e| matches!(e, Ev::Run(5, false, ..))).unwrap();
    assert!(abort_at < in_place_at, "the aborts come before the in-place encode");
    let now = tarpon_d3d12::preencode_counts();
    assert_eq!(delta(now, counts), [3, 3, 1, 2, 2], "one adopted, two aborted and encoded in place");
    counts = now;

    // 4. Flipping the switch between flights: flight 1 asked, flight 2 not, flight 3 asked. Flight 2's piece is
    // encoded in place after flight 1's was adopted, which aborts flight 3's early command buffer: pieces are
    // never committed out of order.
    let (f1, f2, f3) = (
        [Some(list_of(&device, &[10], label))],
        [Some(list_of(&device, &[20], label))],
        [Some(list_of(&device, &[30], label))],
    );
    assert_eq!(ask(&queue, &f1), 1);
    assert_eq!(ask(&queue, &f3), 1);
    wait_pool_runs(2);
    for f in [&f1, &f2, &f3] {
        value += 1;
        execute(&queue, &fence, value, f);
    }
    let ev = take_events();
    check_order(&ev);
    assert_eq!(ids(&ev, None), [10, 30, 20, 30]);
    assert_eq!(tx_ids(&ev, 3), [10]);
    assert_eq!(tx_ids(&ev, 4), [30]);
    let now = tarpon_d3d12::preencode_counts();
    assert_eq!(delta(now, counts), [2, 2, 1, 1, 2], "1 adopted, 3 aborted, 2 and 3 in place");
    counts = now;

    // 5. A piece that taints itself on the pool is aborted at once (its journal ended and undone) and encoded in
    // place at its launch.
    TAINTS.lock().unwrap().push(60);
    let flight = [Some(list_of(&device, &[60, 61], label))];
    assert_eq!(ask(&queue, &flight), 2);
    wait_pool_runs(2);
    value += 1;
    execute(&queue, &fence, value, &flight);
    TAINTS.lock().unwrap().clear();
    let ev = take_events();
    check_order(&ev);
    assert_eq!(tx_ids(&ev, 4), [60, 61], "60 aborted by the pool at once, 61 (newer than the in-place 60) at the launch");
    assert_eq!(ids(&ev, Some(false)), [60, 61]);
    assert!(ids(&ev, Some(false)).contains(&60), "the tainted piece is encoded in place");
    let now = tarpon_d3d12::preencode_counts();
    assert_eq!(now[2] - counts[2], 0, "nothing is adopted");

    // 6. The first version's race: a slow pool, a piece whose inputs changed, more pieces queued behind it.
    // Whatever the pool did meanwhile, nothing after the in-place piece was encoded before it unaborted.
    for round in 0..20u64 {
        let base = 100 + round * 10;
        SLOW.lock().unwrap().get_or_insert_with(HashMap::new).insert(base, 25);
        let flight = [Some(list_of(&device, &[base, base + 1, base + 2, base + 3], label))];
        assert_eq!(ask(&queue, &flight), 4);
        // Once the slow piece is encoded, its inputs change.
        let began = Instant::now();
        while !EVENTS.lock().unwrap().iter().any(|e| matches!(e, Ev::Run(i, true, ..) if *i == base)) {
            assert!(began.elapsed().as_secs() < 30, "the slow piece is encoded");
            std::thread::sleep(Duration::from_millis(1));
        }
        set_inputs(base, 8 + round);
        value += 1;
        execute(&queue, &fence, value, &flight);
        let ev = take_events();
        check_order(&ev);
        assert_eq!(ids(&ev, Some(false)).first(), Some(&base), "the piece whose inputs changed is the first in place: {ev:?}");
    }

    // 6b. Command buffers: every one a pre-encode makes is handed to a launch (adopted) or released, exactly
    // once, on every path: adopted, aborted by inputs, aborted with the newer ones, aborted earlier, tainted,
    // never launched (orphans: the list is dropped with its pre-encode outstanding), and a full line.
    // `alive` is `made - handed - released` and must be 0 whenever nothing is outstanding.
    for round in 0..30u64 {
        let base = 1000 + round * 10;
        let taint = round % 7 == 3;
        if taint {
            TAINTS.lock().unwrap().push(base + 1);
        }
        let flight = [Some(list_of(&device, &[base, base + 1, base + 2, base + 3], label))];
        assert_eq!(ask(&queue, &flight), 4);
        wait_pool_runs(if taint { 2 } else { 4 });
        match round % 5 {
            // Never launched: dropped with the pre-encodes outstanding.
            0 | 4 => drop(flight),
            // Inputs of a middle piece changed: aborted with the newer ones.
            1 => {
                set_inputs(base + 1, 100 + round);
                value += 1;
                execute(&queue, &fence, value, &flight);
            }
            _ => {
                value += 1;
                execute(&queue, &fence, value, &flight);
            }
        }
        TAINTS.lock().unwrap().clear();
        take_events();
        // What is alive is what is in the line: a command buffer that neither went to a launch nor was released
        // would hold a queue slot for good (the game hung on exactly this: "asking the queue for a command
        // buffer, 0 in flight").
        std::thread::sleep(Duration::from_millis(15));
        let (made, handed, released, alive) = tarpon_d3d12::preencode_buffers();
        assert_eq!(
            alive as usize,
            tarpon_d3d12::preencode_outstanding(),
            "round {round}: made {made}, handed {handed}, released {released}: command buffers leaked"
        );
    }
    // One more launch of ordinary pieces reaps what the orphans left (the pool aborts them before it makes
    // another, or the launch aborts them as out of order).
    let flight = [Some(list_of(&device, &[2000, 2001], label))];
    assert_eq!(ask(&queue, &flight), 2);
    wait_pool_runs(2);
    value += 1;
    execute(&queue, &fence, value, &flight);
    take_events();
    assert_eq!(tarpon_d3d12::preencode_outstanding(), 0, "nothing outstanding after the last launch");
    let (made, handed, released, alive) = tarpon_d3d12::preencode_buffers();
    assert!(made > 100, "command buffers were made: {made}");
    assert_eq!(alive, 0, "made {made} = handed {handed} + released {released}: none alive");

    // 8. `TARPON_PREENCODE_ASK_EARLY`: flight B is asked while flight A (before it) has not launched: the asks
    // come in launch order (the line's order), no park hold lasts. Both are adopted in order, nothing aborted.
    for round in 0..4u64 {
        let base = 3000 + round * 100;
        let a = [Some(list_of(&device, &[base, base + 1], label))];
        let b = [Some(list_of(&device, &[base + 10, base + 11], label))];
        assert_eq!(ask(&queue, &a), 2);
        assert_eq!(ask(&queue, &b), 2);
        wait_pool_runs(4);
        counts = tarpon_d3d12::preencode_counts();
        for f in [&a, &b] {
            value += 1;
            execute(&queue, &fence, value, f);
        }
        let ev = take_events();
        check_order(&ev);
        assert_eq!(tx_ids(&ev, 3), [base, base + 1, base + 10, base + 11], "adopted in the order of the asks: {ev:?}");
        assert!(tx_ids(&ev, 4).is_empty() && ids(&ev, Some(false)).is_empty(), "none aborted or in place: {ev:?}");
        let now = tarpon_d3d12::preencode_counts();
        assert_eq!(delta(now, counts), [0, 0, 4, 0, 0]);
    }
    // 8b. The title wrote something a piece of B reads between the early ask and B's launch: A is adopted, B's
    // first piece differs, so B's two pieces are aborted newest first and encoded in place, in order.
    for round in 0..3u64 {
        let base = 3500 + round * 100;
        let a = [Some(list_of(&device, &[base], label))];
        let b = [Some(list_of(&device, &[base + 10, base + 11], label))];
        assert_eq!(ask(&queue, &a), 1);
        assert_eq!(ask(&queue, &b), 2);
        wait_pool_runs(3);
        set_inputs(base + 10, 700 + round);
        for f in [&a, &b] {
            value += 1;
            execute(&queue, &fence, value, f);
        }
        let ev = take_events();
        check_order(&ev);
        assert_eq!(tx_ids(&ev, 3), [base]);
        assert_eq!(tx_ids(&ev, 4), [base + 11, base + 10], "newest first: {ev:?}");
        assert_eq!(ids(&ev, Some(false)), [base + 10, base + 11], "in place, in order: {ev:?}");
    }
    // 8c. Before INIT: the early asks of two flights meet a unix side that is not ready (every begin answers
    // "not ready"). Both flights are encoded in place, in order; no transaction is left open; INIT then happens
    // (the next in-place piece did it) and the next early asks are pre-encoded and adopted. The pre-encode is
    // never given up (BROKEN stays false: the later flight adopts).
    for round in 0..3u64 {
        let base = 4000 + round * 100;
        NOT_READY.store(true, std::sync::atomic::Ordering::Relaxed);
        let a = [Some(list_of(&device, &[base, base + 1], label))];
        let b = [Some(list_of(&device, &[base + 10], label))];
        assert_eq!(ask(&queue, &a), 2);
        assert_eq!(ask(&queue, &b), 1);
        std::thread::sleep(Duration::from_millis(80));
        // INIT ran meanwhile (the first in-place piece did it): the launches meet a ready unix side.
        NOT_READY.store(false, std::sync::atomic::Ordering::Relaxed);
        for f in [&a, &b] {
            value += 1;
            execute(&queue, &fence, value, f);
        }
        let ev = take_events();
        check_order(&ev);
        assert_eq!(ids(&ev, Some(false)), [base, base + 1, base + 10], "in place, in order: {ev:?}");
        assert!(tx_ids(&ev, 3).is_empty() && tx_ids(&ev, 2).is_empty(), "no transaction past the begin: {ev:?}");
        // Early asks now work.
        let c = [Some(list_of(&device, &[base + 20, base + 21], label))];
        let d = [Some(list_of(&device, &[base + 30], label))];
        assert_eq!(ask(&queue, &c) + ask(&queue, &d), 3);
        wait_pool_runs(3);
        for f in [&c, &d] {
            value += 1;
            execute(&queue, &fence, value, f);
        }
        let ev = take_events();
        check_order(&ev);
        assert_eq!(tx_ids(&ev, 3), [base + 20, base + 21, base + 30], "adopted after INIT: {ev:?}");
    }
    // 8d. No leak over all of it, and the abort rate of the early asks is counted.
    std::thread::sleep(Duration::from_millis(30));
    let (made, handed, released, alive) = tarpon_d3d12::preencode_buffers();
    assert_eq!(alive as usize, tarpon_d3d12::preencode_outstanding(), "made {made}, handed {handed}, released {released}");

    // 7. Work that is not ray tracing is never asked for.
    let other = [Some(list_of(&device, &[40], c"MetalFX upscaler"))];
    assert_eq!(ask(&queue, &other), 0);
    value += 1;
    execute(&queue, &fence, value, &other);
    assert_eq!(ids(&take_events(), Some(false)), [40]);
}
