//! `TARPON_RT_PREENCODE=2` under a park hold (`TARPON_PARK_HELD`) with the held submission encoded in parts
//! (`TARPON_D3D12_PARK_PARALLEL=1`). The held flight's pieces of ray-tracing work are asked for ahead (as the launch
//! job does), then the flight is executed while a park hold of its queue lasts, its parts running on several
//! threads, and released after the landing's staging copy went past the hold.
//!
//! What must hold, in every scenario:
//!
//! - **Adopt order.** The pieces adopted, in the order of the transactions, are in the order of the lists; a part's
//!   piece is taken only in the part's turn, so a later part never adopts before an earlier one.
//! - **Abort order.** Every abort of outstanding pre-encodes is newest first and comes before the in-place encode
//!   that caused it; in-place runs are in ascending piece order (the rules of `rt_preencode.rs`'s `check_order`).
//! - **Commit order.** A chain of copies, one in each list next to its piece, shows any command buffer (adopted or
//!   in place) put into the hold out of order: the chain's last word is the first source's only if all ran in order
//!   after the staging copy. `OUT_OF_ORDER` stays 0.
//! - **No leak.** Every command buffer a pre-encode makes is handed to a launch or released; none is alive without
//!   being in the line.
//!
//! The pieces encode nothing (an empty command buffer is a legal one). With the Metal route's Wine:
//! `tools/macos/test-wine.sh -p tarpon-d3d12 --test rt_preencode_held`. Skipped where winemetal is not installed.

#![cfg(windows)]

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tarpon_metal::external::Work;
use windows::Win32::Foundation::S_OK;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, w};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ev {
    /// A piece ran: (id, on the pool thread, command buffer).
    Run(u64, bool, u64),
    /// A transaction: (op 1 begin, 2 end, 3 adopt, 4 abort, command buffer).
    Tx(u32, u64),
}

static EVENTS: Mutex<Vec<Ev>> = Mutex::new(Vec::new());
static INPUTS: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
static TAINTS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

fn on_pool() -> bool {
    std::thread::current().name().is_some_and(|n| n.contains("pre-encode"))
}

unsafe extern "system" fn run(ctx: *mut c_void, cmdbuf: u64, _fence: u64) {
    let id = ctx as u64;
    if on_pool() && TAINTS.lock().unwrap().contains(&id) {
        tarpon_d3d12::TarponPreEncodeTaint();
    }
    EVENTS.lock().unwrap().push(Ev::Run(id, on_pool(), cmdbuf));
}

unsafe extern "system" fn release(_ctx: *mut c_void) {}

unsafe extern "system" fn tx(op: u32, cmdbuf: u64) -> u32 {
    EVENTS.lock().unwrap().push(Ev::Tx(op, cmdbuf));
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

struct Free<T>(T);
// SAFETY: D3D12 interfaces may be used from any thread.
unsafe impl<T> Send for Free<T> {}
// SAFETY: as above.
unsafe impl<T> Sync for Free<T> {}

fn device() -> Option<ID3D12Device> {
    let mut out = std::ptr::null_mut();
    // SAFETY: our own D3D12CreateDevice with a valid out-pointer.
    let hr = unsafe {
        tarpon_d3d12::D3D12CreateDevice(std::ptr::null_mut(), D3D_FEATURE_LEVEL_12_0, &ID3D12Device::IID, &mut out)
    };
    // SAFETY: on success `out` is an ID3D12Device we own.
    (hr.is_ok() && !out.is_null()).then(|| unsafe { ID3D12Device::from_raw(out) })
}

const WORDS: u64 = 64;

fn buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain D3D12 calls with descriptions that outlive them.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: WORDS * 4,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                    ..Default::default()
                },
                state,
                None,
                &mut r,
            )
            .expect("a buffer");
    }
    r.expect("a buffer")
}

fn with_words<T>(r: &ID3D12Resource, f: impl FnOnce(&mut [u32]) -> T) -> T {
    let mut p = std::ptr::null_mut();
    // SAFETY: a mappable buffer of `WORDS` words, unmapped after.
    unsafe {
        r.Map(0, None, Some(&mut p)).expect("mapped");
        let out = f(std::slice::from_raw_parts_mut(p.cast::<u32>(), WORDS as usize));
        r.Unmap(0, None);
        out
    }
}

/// A closed list that records the piece `id` (labelled as RT work) and then copies `src` into `dst`.
fn piece_and_copy(
    device: &ID3D12Device,
    id: u64,
    dst: &ID3D12Resource,
    src: &ID3D12Resource,
) -> ID3D12GraphicsCommandList {
    // SAFETY: plain D3D12 calls on live objects; `TarponMetalRecord` takes the work by value.
    unsafe {
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
        let l: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .expect("a list");
        let work = Work { run, release, ctx: id as *mut c_void, label: c"RT TLAS (Metal+exact top)".as_ptr() };
        // Diagnosis only: `STACK_TEST_NO_PIECE=1` records the copies alone.
        if std::env::var_os("STACK_TEST_NO_PIECE").is_none() {
            assert!(tarpon_d3d12::TarponMetalRecord(l.as_raw(), &work).is_ok(), "recorded");
        }
        l.CopyBufferRegion(dst, 0, src, 0, WORDS * 4);
        l.Close().expect("closed");
        std::mem::forget(allocator);
        l
    }
}

fn staging_copy(device: &ID3D12Device, dst: &ID3D12Resource, src: &ID3D12Resource) -> ID3D12GraphicsCommandList {
    // SAFETY: as above.
    unsafe {
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("an allocator");
        let l: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &allocator, None)
            .expect("a list");
        l.CopyBufferRegion(dst, 0, src, 0, WORDS * 4);
        l.Close().expect("closed");
        std::mem::forget(allocator);
        l
    }
}

fn until(limit: Duration, mut done: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while !done() {
        if start.elapsed() > limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

fn take_events() -> Vec<Ev> {
    std::mem::take(&mut *EVENTS.lock().unwrap())
}

fn wait_pool_runs(n: usize) {
    if std::env::var_os("STACK_TEST_NO_ASK").is_some() {
        return;
    }
    assert!(
        until(Duration::from_secs(30), || EVENTS
            .lock()
            .unwrap()
            .iter()
            .filter(|e| matches!(e, Ev::Run(_, true, _)))
            .count()
            >= n),
        "{n} pieces encoded early"
    );
    std::thread::sleep(Duration::from_millis(30));
}

/// Each transaction with the piece it was for: (position, op, piece id); a begin is followed by its pool run,
/// every other op comes after it.
fn txs(ev: &[Ev]) -> Vec<(usize, u32, u64)> {
    let mut out = Vec::new();
    for (p, e) in ev.iter().enumerate() {
        let Ev::Tx(op, c) = e else { continue };
        let find = |mut range: &mut dyn Iterator<Item = usize>| -> Option<u64> {
            (&mut range).find_map(|q| match ev[q] {
                Ev::Run(id, true, c2) if c2 == *c => Some(id),
                _ => None,
            })
        };
        let id = if *op == 1 { find(&mut (p + 1..ev.len())) } else { find(&mut (0..p).rev()) };
        out.push((p, *op, id.unwrap_or(0)));
    }
    out
}

fn tx_ids(ev: &[Ev], op: u32) -> Vec<u64> {
    txs(ev).into_iter().filter(|x| x.1 == op).map(|x| x.2).collect()
}

fn in_place(ev: &[Ev]) -> Vec<u64> {
    ev.iter().filter_map(|e| if let Ev::Run(i, false, _) = e { Some(*i) } else { None }).collect()
}

/// The ordering rules of `rt_preencode.rs`: in-place runs ascending; before an in-place run of piece k every newer
/// piece pre-encoded and not adopted is aborted; aborts that run together are newest first; every piece's
/// transactions are begin, end, then adopt or abort; adopts come in ascending piece order.
fn check_order(ev: &[Ev]) {
    let t = txs(ev);
    let mut last = 0;
    for (p, e) in ev.iter().enumerate() {
        let Ev::Run(k, false, _) = e else { continue };
        assert!(*k > last, "in-place runs in launch order: {ev:?}");
        last = *k;
        for (q, op, j) in &t {
            if *op == 1 && *q < p && *j > *k {
                let closed = t.iter().any(|x| x.2 == *j && x.1 == 4 && x.0 < p);
                assert!(closed, "piece {j} was encoded before piece {k} in place and not aborted first: {ev:?}");
            }
        }
    }
    for w in t.windows(2) {
        if w[0].1 == 4 && w[1].1 == 4 && w[1].0 == w[0].0 + 1 {
            assert!(w[0].2 > w[1].2, "aborts are newest first: {ev:?}");
        }
    }
    for (_, _, id) in &t {
        let ops: Vec<u32> = t.iter().filter(|x| x.2 == *id).map(|x| x.1).collect();
        assert!(ops == [1, 2, 3] || ops == [1, 2, 4], "piece {id}: transactions {ops:?} in {ev:?}");
    }
    let adopted = tx_ids(ev, 3);
    assert!(adopted.windows(2).all(|w| w[0] < w[1]), "adopted in the order of the lists: {adopted:?} in {ev:?}");
}

fn counts() -> [u64; 26] {
    let mut d = [0u64; 26];
    // SAFETY: 26 writable values.
    unsafe { tarpon_d3d12::TarponParkHeldCounts(d.as_mut_ptr()) };
    d
}

const CUT: usize = 9;
const OUT_OF_ORDER: usize = 14;
const FOREIGN_HELD: usize = 6;
const RECOVERED: usize = 7;
const LENT_WAIT_SKIPPED: usize = 4;

struct Rig {
    device: ID3D12Device,
    host: ID3D12CommandQueue,
    staging: ID3D12CommandQueue,
    host_fence: ID3D12Fence,
    staging_fence: ID3D12Fence,
    upload: ID3D12Resource,
    first: ID3D12Resource,
    out: ID3D12Resource,
    round: u64,
    /// The chain's buffers, alive for the whole test (a list does not keep what it copies).
    keep: Vec<ID3D12Resource>,
}

impl Rig {
    fn new() -> Option<Rig> {
        let device = device()?;
        // SAFETY: plain D3D12 calls.
        unsafe {
            let host: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .ok()?;
            let staging: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default() })
                .ok()?;
            staging.SetName(w!("texture staging queue")).ok()?;
            let host_fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let staging_fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let first = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let out = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            Some(Rig { device, host, staging, host_fence, staging_fence, upload, first, out, round: 0, keep: Vec::new() })
        }
    }

    /// `n` lists, list i holding the piece `base + i` and one step of the copy chain (first -> ... -> out).
    fn flight(&mut self, base: u64, n: usize) -> Vec<Option<ID3D12CommandList>> {
        let bufs: Vec<ID3D12Resource> = (0..n - 1)
            .map(|_| buffer(&self.device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        let lists = (0..n)
            .map(|i| {
                let src = if i == 0 { &self.first } else { &bufs[i - 1] };
                let dst = if i == n - 1 { &self.out } else { &bufs[i] };
                piece_and_copy(&self.device, base + i as u64, dst, src).cast().ok()
            })
            .collect();
        self.keep.extend(bufs);
        lists
    }

    fn ask(&self, lists: &[Option<ID3D12CommandList>]) -> u32 {
        // Diagnosis only: `STACK_TEST_NO_ASK=1` runs the same flights without pre-encodes.
        if std::env::var_os("STACK_TEST_NO_ASK").is_some() {
            return lists.len() as u32;
        }
        // SAFETY: live lists and queue of this DLL.
        unsafe { tarpon_d3d12::TarponPreEncode(self.host.as_raw(), lists.as_ptr(), lists.len() as u32, 0) }
    }

    /// Begins a park hold, executes `lists` under it from another thread, runs the landing's staging copy past
    /// the hold, releases, and checks that the chain ran in order after the staging copy.
    fn held_round(&mut self, lists: &[Option<ID3D12CommandList>]) {
        self.round += 1;
        let round = self.round;
        let sentinel = 0xB000_0000 + (round as u32) * 0x100;
        with_words(&self.out, |w| w.fill(0));
        // SAFETY: our queue.
        let began = unsafe { tarpon_d3d12::TarponExecuteHeldParked(self.host.as_raw()) };
        assert_eq!(began, S_OK, "a park hold began");
        std::thread::scope(|scope| {
            let this = Free((&*self, lists));
            let held = scope.spawn(move || {
                let s = this;
                let (rig, lists) = s.0;
                // SAFETY: our queue, fence and lists.
                unsafe {
                    rig.host.ExecuteCommandLists(lists);
                    rig.host.Signal(&rig.host_fence, round).expect("signal held");
                }
            });
            with_words(&self.upload, |w| w.iter_mut().enumerate().for_each(|(i, x)| *x = sentinel + i as u32));
            let copy = staging_copy(&self.device, &self.first, &self.upload);
            // SAFETY: our queue, fence and list.
            unsafe {
                self.staging.ExecuteCommandLists(&[copy.cast().ok()]);
                self.staging.Signal(&self.staging_fence, round).expect("signal copies");
            }
            assert!(
                // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
                until(Duration::from_secs(10), || unsafe { self.staging_fence.GetCompletedValue() } >= round),
                "the staging copy went past the hold"
            );
            held.join().expect("the held encode");
        });
        // SAFETY: plain fence calls.
        assert!(unsafe { self.host_fence.GetCompletedValue() } < round, "nothing of the held submission ran before the release");
        // SAFETY: our queue.
        assert_eq!(unsafe { tarpon_d3d12::TarponReleaseParked(self.host.as_raw()) }, S_OK);
        assert!(
            // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
            until(Duration::from_secs(20), || unsafe { self.host_fence.GetCompletedValue() } >= round),
            "the held submission ran"
        );
        let want: Vec<u32> = (0..WORDS as u32).map(|i| sentinel + i).collect();
        assert_eq!(with_words(&self.out, |w| w.to_vec()), want, "round {round}: the chain ran in order, after the staging copy");
        assert_eq!(tarpon_d3d12::TarponHoldState(), 0);
    }
}

#[test]
fn pre_encodes_are_adopted_and_aborted_in_order_under_a_park_hold_in_parts() {
    // SAFETY: set before anything of d3d12 reads them, in this test's own process (its only test).
    unsafe {
        for (k, v) in [
            ("TARPON_D3D12_PARK_PARALLEL", "1"),
            ("TARPON_ENCODE_PARALLEL", "4"),
            ("TARPON_D3D12_ENCODE_PART_MIN", "1"),
        ] {
            if std::env::var_os(k).is_none() {
                std::env::set_var(k, v);
            }
        }
    }
    let Some(mut rig) = Rig::new() else {
        assert!(std::env::var_os("TARPON_TEST_NO_SKIP").is_none_or(|v| v == "0"), "SKIPPED GPU TEST: no Metal device");
        eprintln!("SKIPPED GPU TEST: no Metal device");
        return;
    };
    // The registered functions have the ABI the exports document and live for the process.
    if std::env::var_os("STACK_TEST_NO_REG").is_none() {
        // SAFETY: as above.
        unsafe {
            tarpon_d3d12::TarponRtProbeRegister(inputs as *const () as usize);
            tarpon_d3d12::TarponRtTxRegister(tx as *const () as usize);
        }
    }
    let _ = counts();
    let n = 12usize;
    let mut base = 100u64;
    let mut next = |step: u64| {
        let b = base;
        base += step;
        b
    };

    // 1. Every piece asked, nothing changed: all adopted, in the order of the lists, at their places in the parts.
    for _ in 0..6 {
        let b = next(100);
        let lists = rig.flight(b, n);
        assert_eq!(rig.ask(&lists), n as u32);
        wait_pool_runs(n);
        rig.held_round(&lists);
        let ev = take_events();
        check_order(&ev);
        assert_eq!(tx_ids(&ev, 3), (b..b + n as u64).collect::<Vec<_>>(), "all adopted in order: {ev:?}");
        assert!(tx_ids(&ev, 4).is_empty() && in_place(&ev).is_empty(), "none aborted or in place: {ev:?}");
    }

    // 2. A piece in the middle of the held flight (a later part) has other inputs: the earlier ones are adopted,
    // it and the newer ones aborted newest first, then encoded in place in order.
    for round in 0..6u64 {
        let b = next(100);
        let k = 3 + (round % 7);
        let lists = rig.flight(b, n);
        assert_eq!(rig.ask(&lists), n as u32);
        wait_pool_runs(n);
        set_inputs(b + k, 50 + round);
        rig.held_round(&lists);
        let ev = take_events();
        check_order(&ev);
        assert_eq!(tx_ids(&ev, 3), (b..b + k).collect::<Vec<_>>(), "the earlier ones adopted: {ev:?}");
        assert_eq!(in_place(&ev), (b + k..b + n as u64).collect::<Vec<_>>(), "the rest in place, in order: {ev:?}");
        let aborted = tx_ids(&ev, 4);
        assert_eq!(aborted, (b + k..b + n as u64).rev().collect::<Vec<_>>(), "aborted newest first: {ev:?}");
    }

    // 3. A piece taints itself on the pool: aborted at once, encoded in place at its place under the hold.
    for round in 0..4u64 {
        let b = next(100);
        let k = 2 + round * 3;
        TAINTS.lock().unwrap().push(b + k);
        let lists = rig.flight(b, n);
        assert_eq!(rig.ask(&lists), n as u32);
        wait_pool_runs(n.min(k as usize + 1));
        rig.held_round(&lists);
        TAINTS.lock().unwrap().clear();
        let ev = take_events();
        check_order(&ev);
        assert!(in_place(&ev).contains(&(b + k)), "the tainted piece was encoded in place: {ev:?}");
    }

    // 4. An older flight asked and never launched (orphan), then a held flight: the held one's first piece is not
    // at the front of the line, so the orphans are aborted newest first before it is encoded in place.
    for _ in 0..4 {
        let (orphan, held) = (next(100), next(100));
        let o = rig.flight(orphan, 4);
        assert_eq!(rig.ask(&o), 4);
        let lists = rig.flight(held, n);
        assert_eq!(rig.ask(&lists), n as u32);
        wait_pool_runs(4 + n);
        drop(o);
        rig.held_round(&lists);
        let ev = take_events();
        check_order(&ev);
        assert_eq!(in_place(&ev), (held..held + n as u64).collect::<Vec<_>>(), "in place, in order: {ev:?}");
    }

    // 5. Not asked at all while another flight is: in-place pieces of the unasked held flight abort the asked
    // one's early command buffers (newer) before they run.
    for _ in 0..3 {
        let (held, later) = (next(100), next(100));
        let lists = rig.flight(held, n);
        let l2 = rig.flight(later, 3);
        assert_eq!(rig.ask(&l2), 3);
        wait_pool_runs(3);
        rig.held_round(&lists);
        let ev = take_events();
        check_order(&ev);
        assert_eq!(in_place(&ev), (held..held + n as u64).collect::<Vec<_>>(), "in place, in order: {ev:?}");
        assert_eq!(tx_ids(&ev, 4), (later..later + 3).rev().collect::<Vec<_>>(), "the later flight's early ones aborted: {ev:?}");
        drop(l2);
    }

    // No leak: every command buffer a pre-encode made was handed to a launch or released.
    std::thread::sleep(Duration::from_millis(30));
    let (made, handed, released, alive) = tarpon_d3d12::preencode_buffers();
    assert_eq!(alive as usize, tarpon_d3d12::preencode_outstanding(), "made {made}, handed {handed}, released {released}");
    let d = counts();
    assert!(d[CUT] > 0, "the held flights were encoded in parts: {}", d[CUT]);
    assert_eq!(d[OUT_OF_ORDER], 0, "items put into the hold out of order");
    assert_eq!(d[FOREIGN_HELD], 0);
    assert_eq!(d[RECOVERED], 0);
    assert_eq!(d[LENT_WAIT_SKIPPED], 0);
}
