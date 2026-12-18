//! `TARPON_PARK_LEND_POOL` and `TARPON_PARK_STREAM` (`submit::pool_lend_begin`, `preencode::take`): a held encode
//! whose RT piece is still being encoded on the pre-encode pool lends the encoder lock, so the landing's staging
//! batch gets past it, and the release (the landing's) may commit what the hold holds so far while the flight is
//! still being encoded; the rest of the flight then commits command buffer by command buffer as it ends.
//!
//! The pool is a stub that holds a chosen piece (`BLOCK`) until the test lets it go, so the order of events is the
//! test's. Each round has a chain of copies, one in every list next to its piece (as `rt_preencode_held.rs`):
//! the chain's last word equals the staging copy's sentinel only if every command buffer (the adopted early
//! ones, the in-place ones, the streamed ones) ran in order after the staging copy. A command buffer committed
//! twice or never would crash Metal or hang the host fence.
//!
//! Scenarios (`TARPON_AB` lists both switches; the test sets the phase mask, bit 0 lend, bit 1 stream):
//! - lend on: the staging copy finishes while the piece is still held on the pool (serial and in parts);
//! - lend off (the negative test): it does not, and finishes once the pool is let go (no deadlock either way);
//! - stream on: the landing's release runs while the pool holds the piece; the flight's rest is committed after
//!   it, in order; the same through the watchdog's recover release (everything committed once);
//! - 100 rounds with a slow piece, lend on, in parts.
//!
//! With the Metal route's Wine: `tools/macos/test-wine.sh -p tarpon-d3d12 --test park_lend`.
//! Skipped where winemetal is not installed (`TARPON_TEST_NO_SKIP=1` fails instead).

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
#[allow(dead_code)]
static TAINTS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

fn on_pool() -> bool {
    std::thread::current().name().is_some_and(|n| n.contains("pre-encode"))
}

/// Pieces the pool stub holds until the test lets them go, and pieces it only slows (ms).
static BLOCK: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static SLOW: Mutex<Option<HashMap<u64, u64>>> = Mutex::new(None);
static STARTED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

unsafe extern "system" fn run(ctx: *mut c_void, cmdbuf: u64, _fence: u64) {
    let id = ctx as u64;
    if on_pool() {
        STARTED.lock().unwrap().push(id);
        let began = Instant::now();
        while BLOCK.lock().unwrap().contains(&id) {
            assert!(began.elapsed() < Duration::from_secs(40), "the test never let piece {id} go");
            std::thread::sleep(Duration::from_millis(1));
        }
        let ms = SLOW.lock().unwrap().as_ref().and_then(|m| m.get(&id).copied()).unwrap_or(0);
        if ms > 0 {
            std::thread::sleep(Duration::from_millis(ms));
        }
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

#[allow(dead_code)]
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

#[allow(dead_code)]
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

#[allow(dead_code)]
fn tx_ids(ev: &[Ev], op: u32) -> Vec<u64> {
    txs(ev).into_iter().filter(|x| x.1 == op).map(|x| x.2).collect()
}

#[allow(dead_code)]
fn in_place(ev: &[Ev]) -> Vec<u64> {
    ev.iter().filter_map(|e| if let Ev::Run(i, false, _) = e { Some(*i) } else { None }).collect()
}

/// The ordering rules of `rt_preencode.rs`: in-place runs ascending; before an in-place run of piece k every newer
/// piece pre-encoded and not adopted is aborted; aborts that run together are newest first; every piece's
/// transactions are begin, end, then adopt or abort; adopts come in ascending piece order.
#[allow(dead_code)]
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



static TOTAL: Mutex<[u64; 32]> = Mutex::new([0; 32]);

/// The pool counters since the last call (they are drained), also summed into [`TOTAL`].
fn pool_counts() -> [u64; 32] {
    let mut d = [0u64; 32];
    // SAFETY: 32 writable values.
    unsafe { tarpon_d3d12::TarponParkPoolCounts(d.as_mut_ptr()) };
    let mut t = TOTAL.lock().unwrap();
    for i in 0..32 {
        t[i] += d[i];
    }
    d
}

fn total(i: usize) -> u64 {
    let _ = pool_counts();
    TOTAL.lock().unwrap()[i]
}

fn park_counts() -> [u64; 26] {
    let mut d = [0u64; 26];
    // SAFETY: 26 writable values.
    unsafe { tarpon_d3d12::TarponParkHeldCounts(d.as_mut_ptr()) };
    d
}

const LEND_BEGUN: usize = 0;
const BORROWED_STAGING: usize = 2;
const RELEASED_LENT: usize = 29;
const OUT_OF_ORDER: usize = 14;
const FOREIGN_HELD: usize = 6;
const RECOVERED: usize = 7;
const LENT_WAIT_SKIPPED: usize = 4;

#[derive(Clone, Copy, PartialEq)]
enum End {
    /// The pool is let go, then the release (the old flow: the landing's release after the encode).
    AfterEncode,
    /// The landing's release while the pool still holds the piece (`TARPON_PARK_STREAM`).
    ReleaseWhileHeld,
    /// The same through the watchdog's recover release.
    RecoverWhileHeld,
}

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

    fn flight(&mut self, base: u64, n: usize) -> Vec<Option<ID3D12CommandList>> {
        let bufs: Vec<ID3D12Resource> = (0..n.saturating_sub(1))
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
        // SAFETY: live lists and queue of this DLL.
        unsafe { tarpon_d3d12::TarponPreEncode(self.host.as_raw(), lists.as_ptr(), lists.len() as u32, 0) }
    }

    fn staged(&self, round: u64) -> bool {
        // SAFETY: our fence.
        unsafe { self.staging_fence.GetCompletedValue() >= round }
    }

    /// One landing. `blocked`: the piece the pool holds. `mask`: bit 0 lend, bit 1 stream. `lends`: whether the
    /// staging copy must get through while the piece is held (else it must not, until the pool is let go).
    fn round(&mut self, lists: &[Option<ID3D12CommandList>], blocked: Option<u64>, mask: u32, lends: bool, end: End) {
        self.round += 1;
        let round = self.round;
        let sentinel = 0xC000_0000 + (round as u32) * 0x100;
        with_words(&self.out, |w| w.fill(0));
        tarpon_d3d12::TarponAbSetPhase(mask);
        STARTED.lock().unwrap().clear();
        if let Some(b) = blocked {
            BLOCK.lock().unwrap().push(b);
        }
        let asked = self.ask(lists);
        assert_eq!(asked as usize, lists.len());
        if let Some(b) = blocked {
            assert!(until(Duration::from_secs(30), || STARTED.lock().unwrap().contains(&b)), "the pool began piece {b}");
        }
        let _ = pool_counts();
        let _ = park_counts();
        // SAFETY: our queue.
        assert_eq!(unsafe { tarpon_d3d12::TarponExecuteHeldParked(self.host.as_raw()) }, S_OK, "a park hold began");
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
            if blocked.is_some() {
                // The held encode is waiting for the pool (it lends, or not).
                if lends {
                    let before = total(LEND_BEGUN);
                    assert!(
                        until(Duration::from_secs(20), || total(LEND_BEGUN) > before),
                        "the held encode lent the lock while it waited for the pool"
                    );
                } else {
                    std::thread::sleep(Duration::from_millis(300));
                }
            }
            with_words(&self.upload, |w| w.iter_mut().enumerate().for_each(|(i, x)| *x = sentinel + i as u32));
            let copy = staging_copy(&self.device, &self.first, &self.upload);
            // On a thread of its own: without the loan the call waits for the held encode's lock.
            let copy = Free((&*self, copy));
            let stage = scope.spawn(move || {
                let c = copy;
                let (rig, copy) = c.0;
                // SAFETY: our queue, fence and list.
                unsafe {
                    rig.staging.ExecuteCommandLists(&[copy.cast().ok()]);
                    rig.staging.Signal(&rig.staging_fence, round).expect("signal copies");
                }
            });
            if blocked.is_some() && !lends {
                std::thread::sleep(Duration::from_millis(1000));
                assert!(!self.staged(round), "without the loan the staging copy waits for the held encode");
            } else if blocked.is_some() {
                assert!(
                    until(Duration::from_secs(10), || self.staged(round)),
                    "the staging copy went past the held encode while the pool still held the piece"
                );
                assert!(
                    BLOCK.lock().unwrap().contains(&blocked.unwrap()),
                    "the pool still holds the piece (the copy did not wait for it)"
                );
            }
            match end {
                End::AfterEncode => {}
                End::ReleaseWhileHeld | End::RecoverWhileHeld => {
                    // The landing releases only after its staging copy is done (and not before it).
                    assert!(until(Duration::from_secs(20), || self.staged(round)), "the staging copy is done before the release");
                    // The landing: the staging copy is done, the release comes while the pool holds the piece.
                    // SAFETY: our queue.
                    let hr = unsafe {
                        if end == End::ReleaseWhileHeld {
                            tarpon_d3d12::TarponReleaseParked(self.host.as_raw())
                        } else {
                            tarpon_d3d12::TarponReleaseParkedRecover(self.host.as_raw())
                        }
                    };
                    assert_eq!(hr, S_OK);
                    assert_eq!(tarpon_d3d12::TarponHoldState(), 0, "released");
                    // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
                    assert!(unsafe { self.host_fence.GetCompletedValue() } < round, "the flight's end is not committed yet");
                }
            }
            if let Some(b) = blocked {
                BLOCK.lock().unwrap().retain(|&x| x != b);
            }
            held.join().expect("the held encode");
            stage.join().expect("the staging batch");
        });
        assert!(
            until(Duration::from_secs(20), || self.staged(round)),
            "the staging copy finished (no deadlock)"
        );
        if end == End::AfterEncode {
            // SAFETY: plain fence calls.
            assert!(unsafe { self.host_fence.GetCompletedValue() } < round, "nothing of the held submission ran before the release");
            // SAFETY: our queue.
            assert_eq!(unsafe { tarpon_d3d12::TarponReleaseParked(self.host.as_raw()) }, S_OK);
        }
        assert!(
            // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
            until(Duration::from_secs(20), || unsafe { self.host_fence.GetCompletedValue() } >= round),
            "the held submission ran"
        );
        let want: Vec<u32> = (0..WORDS as u32).map(|i| sentinel + i).collect();
        assert_eq!(with_words(&self.out, |w| w.to_vec()), want, "round {round}: the chain ran in order, after the staging copy");
        assert_eq!(tarpon_d3d12::TarponHoldState(), 0);
        let d = park_counts();
        assert_eq!(d[OUT_OF_ORDER], 0, "items put into the hold out of order");
        assert_eq!(d[FOREIGN_HELD], 0);
        assert_eq!(d[LENT_WAIT_SKIPPED], 0);
        assert_eq!(d[RECOVERED], u64::from(end == End::RecoverWhileHeld), "recover releases");
    }
}

fn set_env() {
    // SAFETY: set before anything of d3d12 reads them, in this test's own process (its only test).
    unsafe {
        for (k, v) in [
            ("TARPON_D3D12_PARK_PARALLEL", "1"),
            ("TARPON_ENCODE_PARALLEL", "4"),
            ("TARPON_D3D12_ENCODE_PART_MIN", "1"),
            ("TARPON_AB", "TARPON_PARK_LEND_POOL,TARPON_PARK_STREAM"),
            ("TARPON_RT_PREENCODE_STATS", "1"),
        ] {
            std::env::set_var(k, v);
        }
    }
}

#[test]
fn a_held_encode_waiting_for_the_pool_lends_the_lock_and_the_flight_streams_after_the_release() {
    set_env();
    let Some(mut rig) = Rig::new() else {
        assert!(std::env::var_os("TARPON_TEST_NO_SKIP").is_none_or(|v| v == "0"), "SKIPPED GPU TEST: no Metal device");
        eprintln!("SKIPPED GPU TEST: no Metal device");
        return;
    };
    // SAFETY: the registered functions have the ABI the exports document and live for the process.
    unsafe {
        tarpon_d3d12::TarponRtProbeRegister(inputs as *const () as usize);
        tarpon_d3d12::TarponRtTxRegister(tx as *const () as usize);
    }
    let mut base = 100u64;
    let mut next = || {
        base += 100;
        base
    };
    // 1. Serial (one list) and in parts (eight): lend on, the pool holds the first / a middle / the last piece.
    for (n, k) in [(1usize, 0usize), (8, 0), (8, 3), (8, 7)] {
        for _ in 0..3 {
            let b = next();
            let lists = rig.flight(b, n);
            rig.round(&lists, Some(b + k as u64), 0b01, true, End::AfterEncode);
            let ev = take_events();
            assert_eq!(adopted(&ev), (b..b + n as u64).collect::<Vec<_>>(), "all adopted in order: {ev:?}");
        }
    }
    assert!(total(LEND_BEGUN) >= 12, "loans began: {}", total(LEND_BEGUN));
    assert!(total(BORROWED_STAGING) >= 12, "the staging batches borrowed: {}", total(BORROWED_STAGING));
    // 2. The negative test: lend off. The staging copy waits for the held encode (it cannot get past), and
    // finishes once the pool is let go; nothing deadlocks.
    for (n, k) in [(1usize, 0usize), (8, 3)] {
        let b = next();
        let lists = rig.flight(b, n);
        rig.round(&lists, Some(b + k as u64), 0b00, false, End::AfterEncode);
        take_events();
    }
    // 3. Stream: the release while the pool holds the piece, in parts and serial; then the watchdog's recover
    // release (everything committed once).
    for (n, k, end) in [
        (1usize, 0usize, End::ReleaseWhileHeld),
        (8, 3, End::ReleaseWhileHeld),
        (8, 0, End::ReleaseWhileHeld),
        (8, 5, End::ReleaseWhileHeld),
        (8, 3, End::RecoverWhileHeld),
    ] {
        let b = next();
        let lists = rig.flight(b, n);
        rig.round(&lists, Some(b + k as u64), 0b11, true, end);
        let ev = take_events();
        assert_eq!(adopted(&ev), (b..b + n as u64).collect::<Vec<_>>(), "all adopted in order after the release: {ev:?}");
    }
    assert!(total(RELEASED_LENT) >= 5, "the releases came while a loan lasted");
    // 4. 100 rounds with a slow piece in parts, lend on: no deadlock, chain in order every time.
    for round in 0..100u64 {
        let b = next();
        SLOW.lock().unwrap().get_or_insert_with(HashMap::new).insert(b + 2 + round % 4, 2 + round % 5);
        let lists = rig.flight(b, 6);
        rig.round(&lists, None, 0b11, true, if round % 3 == 0 { End::ReleaseWhileHeld } else { End::AfterEncode });
        take_events();
    }
    // 5. Lend on, nothing blocked, a negative control for the switches: with the mask 0 the old flow runs.
    let b = next();
    let lists = rig.flight(b, 8);
    rig.round(&lists, None, 0, true, End::AfterEncode);
    take_events();
    // No leak: every command buffer a pre-encode made was handed to a launch or released.
    std::thread::sleep(Duration::from_millis(30));
    let (made, handed, released, alive) = tarpon_d3d12::preencode_buffers();
    assert_eq!(alive as usize, tarpon_d3d12::preencode_outstanding(), "made {made}, handed {handed}, released {released}");
    assert_eq!(tarpon_d3d12::preencode_outstanding(), 0);
}

fn adopted(ev: &[Ev]) -> Vec<u64> {
    let txs = txs(ev);
    txs.into_iter().filter(|x| x.1 == 3).map(|x| x.2).collect()
}
