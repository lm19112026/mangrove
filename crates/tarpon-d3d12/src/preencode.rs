//! `TARPON_RT_PREENCODE=2` (the switch is read by `tarpon-gpu`, which asks; `=1`, the first version with a global
//! guard and no undo, is refused there): the pieces of recorded Metal work of the ray-tracing builds (TLAS, BLAS
//! builds and refits, the gather, leaf directories, instance words) are encoded into command buffers of their
//! own on a pool thread when the flight that holds them is asked for (`TarponPreEncode`, from `tarpon-gpu` when
//! the launch job is made), instead of inside an encode part at the launch, where each piece holds the part's
//! turn and every part behind it waits.
//!
//! The launch still commits them in order: `Batch::metal_early` takes the early command buffer at the piece's
//! place, after the part's turn, and commits it as it would the one it made itself. Metal's fences and events
//! follow commit order, so the GPU order is the one of encoding in place; only the CPU time moved.
//!
//! What keeps the picture identical (rules in `tarpon_metal::preencode2`):
//!
//! - **Unix-side transactions.** The recorder (`tarpon-hle`) gives a function ([`TarponRtTxRegister`]) that runs
//!   `PRE_BEGIN`, `PRE_END`, `PRE_ADOPT` and `PRE_ABORT` of the unix call for a command buffer. Everything an
//!   encode changes there is journaled between begin and end ([`tarponmsc-unix`'s `rt_journal`]); an abort undoes
//!   it exactly and releases what the encode made; an adopt keeps it.
//! - **One line.** One lock ([`ENCODE_LOCK`]) around every encoding of an RT piece, early or in place. The pool
//!   encodes in ask order and keeps each result in the [`LINE`]; the launch adopts only from its front, and only
//!   when the piece's inputs now ([`crate::rtprobe`]'s record, taken by the recorder: the selected title memory
//!   ranges and their GPU addresses, heap entry lists, flags) are the ones its encode read. There is no global
//!   guard.
//! - **Abort all, newest first, before any in-place encode.** A piece that is not adopted (never asked, taken
//!   back, failed, other inputs, other lane, out of order) first takes the encode lock (so the pool is stopped
//!   and nothing after it in the line is begun), aborts every outstanding pre-encode newest first, and only then
//!   encodes in place. This is also the fix of the first version's race (`Slot::take` used to mark a piece
//!   taken back before the lock was held, so the pool could encode its successor first).
//! - **No timeouts before adoption.** A pre-encoded command buffer is not committed, so the unix side counts it
//!   toward no 5 s limit until it is adopted, and an aborted one is gone from every flight list.
//! - A pre-encode taints itself ([`TarponPreEncodeTaint`]) where the piece did not do all it should (no memory
//!   source, setup not done, a skipped piece) or left deferred work open: it is aborted and the piece is encoded
//!   in place.
//! - Not with `TARPON_METAL4` (its runs take event values at the commit) or `TARPON_ENCODER_LABELS`.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, Weak};
use std::time::Instant;

use super::*;
use tarpon_metal::preencode2::{Decision, Found, Line, Slot, Why, decide};
use tarpon_metal::rtprobe::Inputs;

/// Command buffers made for pre-encodes, handed to a launch (committed from there on) and released here, never
/// reset: `made - handed - released` is the number alive in a pre-encode (in the line or being encoded). Every
/// command buffer a pre-encode makes is a [`Buf`], and a `Buf` ends in exactly one of `into_raw` (adopted: the
/// batch commits it and owns the release) or `drop` (released here).
static MADE: AtomicU64 = AtomicU64::new(0);
static HANDED: AtomicU64 = AtomicU64::new(0);
static RELEASED: AtomicU64 = AtomicU64::new(0);
/// Pieces not made because the line was full.
static CAPPED: AtomicU64 = AtomicU64::new(0);
/// Whether the slot of a piece was dropped with its pre-encode still in the line (its list was dropped before
/// its launch): the pool then aborts the outstanding ones (newest first) before it makes another.
static ORPHANED: AtomicBool = AtomicBool::new(false);

/// How many pre-encodes may be outstanding at once: a command buffer not committed holds a slot of its queue
/// (`TARPON_QUEUE_DEPTH`) until it is released, and a launch that finds none blocks inside Metal for good.
fn max_outstanding() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| (crate::queue_depth() as usize / 4).clamp(4, 64))
}

/// `(made, handed to a launch, released, alive)` command buffers of pre-encodes since the start.
pub fn preencode_buffers() -> (u64, u64, u64, u64) {
    let (m, h, r) = (MADE.load(Ordering::Acquire), HANDED.load(Ordering::Acquire), RELEASED.load(Ordering::Acquire));
    (m, h, r, m.saturating_sub(h + r))
}

/// Pre-encodes outstanding (in the line) now.
pub fn preencode_outstanding() -> usize {
    LINE.len()
}

/// `TARPON_RT_PREENCODE_REQUEUE`: where one piece is encoded in place, so that `abort_outstanding` undoes the
/// pre-encodes of the pieces after it, those pieces go straight back to the pool (to be encoded again, in their
/// ask order, right after the in-place piece) instead of being encoded in place one after another on the launch
/// path. The adopt rules are untouched: a requeued piece is adopted only from the front of the line and only
/// when its inputs at the launch equal the ones its (second) encode read.
static REQUEUE: crate::ab::Switch = crate::ab::Switch::new("TARPON_RT_PREENCODE_REQUEUE");

/// How often one piece may be handed back to the pool: an abort that takes it again after that leaves it to be
/// encoded in place.
const MAX_REQUEUES: u32 = 2;

/// What the line keeps of a pre-encode: the command buffer, and (for a requeue) the piece it was made for.
pub(crate) struct Pending {
    buf: Buf,
    work: Weak<external::Recorded>,
    lane: usize,
    order: u64,
}

/// An early command buffer: retained, not committed, with no encoder open.
pub(crate) struct Buf(Handle);

impl Buf {
    fn new(h: Handle) -> Self {
        MADE.fetch_add(1, Ordering::AcqRel);
        Buf(h)
    }

    pub(crate) fn into_raw(self) -> Handle {
        let h = self.0;
        HANDED.fetch_add(1, Ordering::AcqRel);
        std::mem::forget(self);
        h
    }

    pub(crate) fn raw(&self) -> Handle {
        self.0
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        RELEASED.fetch_add(1, Ordering::AcqRel);
        if self.0 != 0
            && let Some(gpu) = gpu()
        {
            // SAFETY: the command buffer we retained, never committed; its encoders ended where the work
            // encoded it.
            unsafe { (gpu.wm.NSObject_release)(self.0) };
        }
    }
}

/// What the slot of a piece keeps of its pre-encode: its place in the [`LINE`] (which holds the command buffer),
/// the lane it was made for and the inputs its encode read.
pub(crate) struct Early {
    seq: u64,
    lane: usize,
    inputs: Inputs,
    encode_us: u64,
    /// Not taken by a launch yet: dropped like this, the piece's list went away with its pre-encode in the line.
    armed: bool,
    /// The pre-encode is a second one of a piece handed back to the pool (counters only).
    requeued: bool,
    /// When it was asked for, when the pool began it and when it was ready (counters only; M5).
    asked_at: Instant,
    began_at: Instant,
    ready_at: Instant,
}

/// Whether the pool wait and the pool's own time are counted (`TARPON_RT_PREENCODE_STATS=1`, or the encode
/// profile / launch waits that the line's other parts are under). Off: one `OnceLock` read.
fn stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::prof::on() || std::env::var("TARPON_RT_PREENCODE_STATS").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

fn micros(d: std::time::Duration) -> u64 {
    d.as_micros() as u64
}

fn pl_add(i: usize, us: u64) {
    crate::submit::pool_count(i, us);
}

impl Drop for Early {
    fn drop(&mut self) {
        if self.armed {
            ORPHANED.store(true, Ordering::Release);
        }
    }
}

pub(crate) type EarlySlot = Slot<Early>;

/// What the encode path got from [`take`].
pub(crate) enum Taken {
    /// Commit this command buffer here.
    Adopt(Buf),
    /// Encode in place, under this lock (every outstanding pre-encode is aborted).
    InPlace(#[allow(dead_code)] MutexGuard<'static, ()>),
    /// Nothing was ever asked for in this run: encode in place as before, with no lock and no counting.
    Plain,
}

/// Taken around every encoding of an RT piece (early or in place).
static ENCODE_LOCK: Mutex<()> = Mutex::new(());
/// The pre-encodes made and neither adopted nor aborted, oldest first (their command buffers).
static LINE: Line<Pending> = Line::new();
/// Whether any piece was ever asked for: before that nothing here is on the encode path (the switch off costs
/// one load).
static ASKED_EVER: AtomicBool = AtomicBool::new(false);
/// A transaction call failed (a bug, not a state of the world): ray tracing was turned off by the recorder and
/// nothing more is pre-encoded.
static BROKEN: AtomicBool = AtomicBool::new(false);
/// Moved by what the first version's guard read (kept for the probe's "global guard" column).
static MOVED: AtomicU64 = AtomicU64::new(0);
/// The recorder's transaction function (`extern "system" fn(op, cmdbuf) -> u32`), or 0.
static TX_FN: AtomicUsize = AtomicUsize::new(0);

/// Something the pieces read changed (a tile mapping, an allocation let go): only the probe's global guard
/// column still counts it.
pub(crate) fn moved() {
    MOVED.fetch_add(1, Ordering::AcqRel);
}

/// What [`moved`] counted so far (the probe's guard value reads it).
pub(crate) fn moved_count() -> u64 {
    MOVED.load(Ordering::Acquire)
}

const TX_BEGIN: u32 = 1;
const TX_END: u32 = 2;
const TX_ADOPT: u32 = 3;
const TX_ABORT: u32 = 4;
/// What a transaction function answers when the unix call failed.
const TX_FAILED: u32 = u32::MAX;
/// What it answers to a begin when the unix side is not ready yet (ray tracing not initialised: the first
/// in-place piece does that). Not a failure: the piece is encoded in place, nothing else changes.
const TX_NOT_READY: u32 = u32::MAX - 1;

/// The recorder gives its transaction function: `op` 1 begin, 2 end, 3 adopt, 4 abort of the command buffer
/// `cmdbuf`. It answers 0 for a call that went well; for the end, `dirty | (journal entries << 1)` (dirty: the
/// piece left deferred work open and cannot stand); `u32::MAX` when the unix call failed (it has turned ray
/// tracing off).
///
/// # Safety
/// `f` is an `extern "system" fn(u32, u64) -> u32` that stays valid for the run.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponRtTxRegister(f: usize) {
    TX_FN.store(f, Ordering::Release);
}

fn tx(op: u32, cmdbuf: Handle) -> Option<u32> {
    let f = TX_FN.load(Ordering::Acquire);
    if f == 0 {
        return None;
    }
    // SAFETY: registered by the recorder: `extern "system" fn(u32, u64) -> u32`.
    let r = unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(u32, u64) -> u32>(f)(op, cmdbuf) };
    if r == TX_NOT_READY {
        return None;
    }
    if r == TX_FAILED {
        BROKEN.store(true, Ordering::Release);
        eprintln!("tarpon-d3d12: a ray-tracing pre-encode transaction ({op}) failed: pre-encoding stops");
        return None;
    }
    Some(r)
}

thread_local! {
    static IN_PRE: Cell<bool> = const { Cell::new(false) };
    static TAINT: Cell<bool> = const { Cell::new(false) };
}

/// Whether the calling thread is encoding a piece ahead of its launch.
#[unsafe(no_mangle)]
pub extern "system" fn TarponInPreEncode() -> u32 {
    IN_PRE.with(Cell::get).into()
}

/// The piece being encoded ahead did not do all it should: its command buffer is aborted and the piece encoded
/// in place.
#[unsafe(no_mangle)]
pub extern "system" fn TarponPreEncodeTaint() {
    TAINT.with(|t| t.set(true));
}

#[derive(Clone, Copy)]
enum C {
    Asked,
    Encoded,
    Failed,
    Adopted,
    InPlace,
    AbortEvents,
    AbortedPieces,
    Journal,
    PoolUs,
    SavedUs,
    InPlaceUs,
    Requeued,
    RequeuedAdopted,
    /// Asked pieces directly after another asked piece in the same list (no other command between), and the runs
    /// of such pieces: what one command buffer per run would save (`TARPON_RT_POOL_ONE_CB` census, M9).
    Adjacent,
    Runs,
}

const COUNTERS: usize = 15;
static COUNTS: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
/// By why a piece was encoded in place; and by why an abort of the outstanding ones began (the piece in place).
static WHYS: [AtomicU64; Why::COUNT] = [const { AtomicU64::new(0) }; Why::COUNT];
static ABORTS_BY: [AtomicU64; Why::COUNT] = [const { AtomicU64::new(0) }; Why::COUNT];

/// The same counters, never reset (for tests and `preencode_counts`).
static EVER: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
    EVER[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// Since the start: pieces asked, encoded early, adopted at their place, aborted (pieces), encoded in place.
pub fn preencode_counts() -> [u64; 5] {
    let g = |c: C| EVER[c as usize].load(Ordering::Relaxed);
    [g(C::Asked), g(C::Encoded), g(C::Adopted), g(C::AbortedPieces), g(C::InPlace)]
}

/// The counters since the last line, per present, or empty when nothing ran.
pub(crate) fn report(per: f64) -> String {
    let v: Vec<u64> = COUNTS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    let w: Vec<u64> = WHYS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    let b: Vec<u64> = ABORTS_BY.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    if v.iter().all(|&x| x == 0) {
        return String::new();
    }
    let g = |c: C| v[c as usize] as f64;
    let list = |a: &[u64]| {
        let s: Vec<String> = a
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(i, &n)| format!("{:.2} {}", n as f64 / per, Why::NAMES[i]))
            .collect();
        if s.is_empty() { "none".to_string() } else { s.join(", ") }
    };
    format!(
        "; TARPON_RT_PREENCODE per present: {:.1} pieces asked, {:.1} encoded early ({:.1} failed), {:.1} adopted at their place, \
         {:.1} encoded in place ({}); {:.2} aborts of the outstanding ones ({}) taking {:.2} pieces; {:.1} journal entries; \
         pool CPU {:.1} ms, launch path saved {:.1} ms, encoded in place on the launch path {:.1} ms; \
         handed back to the pool {:.2} pieces ({:.2} of them adopted after it); asked pieces right after another asked piece of \
         the same list, with no command between: {:.2} in {:.2} runs; \
         command buffers of pre-encodes since the start: {} made, {} handed to a launch, {} released, {} alive ({} in the line, {} pieces not made: line full)",
        g(C::Asked) / per,
        g(C::Encoded) / per,
        g(C::Failed) / per,
        g(C::Adopted) / per,
        g(C::InPlace) / per,
        list(&w),
        g(C::AbortEvents) / per,
        list(&b),
        g(C::AbortedPieces) / per,
        g(C::Journal) / per,
        g(C::PoolUs) / 1e3 / per,
        g(C::SavedUs) / 1e3 / per,
        g(C::InPlaceUs) / 1e3 / per,
        g(C::Requeued) / per,
        g(C::RequeuedAdopted) / per,
        g(C::Adjacent) / per,
        g(C::Runs) / per,
        preencode_buffers().0,
        preencode_buffers().1,
        preencode_buffers().2,
        preencode_buffers().3,
        LINE.len(),
        CAPPED.load(Ordering::Relaxed),
    )
}

/// Counts an RT piece's time encoded in place on the launch path.
pub(crate) fn in_place_took(us: u64) {
    add(C::InPlaceUs, us);
}

struct Task {
    work: Arc<external::Recorded>,
    lane: usize,
    asked_at: Instant,
    /// The ask order (the line's order); a piece handed back keeps it.
    order: u64,
    requeued: bool,
}

impl Task {
    fn copy(&self) -> Task {
        Task { work: self.work.clone(), lane: self.lane, asked_at: self.asked_at, order: self.order, requeued: self.requeued }
    }
}

/// The pool's queue: tasks by ask order, so a piece handed back is encoded before everything asked after it.
struct PoolQueue {
    tasks: Mutex<BTreeMap<u64, Task>>,
    wake: Condvar,
}

static NEXT_ORDER: AtomicU64 = AtomicU64::new(1);

fn pool() -> &'static PoolQueue {
    static POOL: OnceLock<&'static PoolQueue> = OnceLock::new();
    POOL.get_or_init(|| {
        let q: &'static PoolQueue =
            Box::leak(Box::new(PoolQueue { tasks: Mutex::new(BTreeMap::new()), wake: Condvar::new() }));
        std::thread::Builder::new()
            .name("tarpon-d3d12 rt pre-encode".into())
            .spawn(move || worker(q))
            .expect("a thread to pre-encode on");
        q
    })
}

impl PoolQueue {
    fn push(&self, t: Task) {
        self.tasks.lock().unwrap_or_else(|e| e.into_inner()).insert(t.order, t);
        self.wake.notify_one();
    }

    /// The oldest ask, waiting for one.
    fn pop(&self) -> Task {
        let mut q = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some((_, t)) = q.pop_first() {
                return t;
            }
            q = self.wake.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Whether a task older than `order` waits (a piece handed back while this one waited for the lock).
    fn older_than(&self, order: u64) -> bool {
        self.tasks.lock().unwrap_or_else(|e| e.into_inner()).first_key_value().is_some_and(|(&o, _)| o < order)
    }
}

fn worker(q: &'static PoolQueue) {
    loop {
        let idle = Instant::now();
        let task = q.pop();
        if stats_on() {
            pl_add(crate::submit::pl::POOL_IDLE_US, micros(idle.elapsed()));
        }
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| encode(q, &task))).is_err() {
            eprintln!("tarpon-d3d12: pre-encoding a piece of ray-tracing work panicked");
            IN_PRE.with(|p| p.set(false));
            // The piece may have left a journal open: the recorder ends and aborts it where it can. The state
            // of the unix side is then not certain: nothing more is pre-encoded.
            BROKEN.store(true, Ordering::Release);
            task.work.pre.finish(None);
        }
    }
}

/// Whether pieces may be encoded ahead at all in this process.
fn possible() -> bool {
    !mtl4::enabled()
        && !labels::on()
        && gpu().is_some()
        && TX_FN.load(Ordering::Acquire) != 0
        && crate::rtprobe::active()
        && !BROKEN.load(Ordering::Acquire)
}

fn encode(q: &PoolQueue, task: &Task) {
    let Some(gpu) = gpu() else {
        task.work.pre.finish(None);
        return;
    };
    // The lock first: a piece taken back or encoded in place holds it, so the pool cannot begin a successor
    // before it.
    let stats = stats_on();
    let locking = Instant::now();
    let lock = ENCODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let began_at = Instant::now();
    // A piece handed back while this one waited for the lock is older: it goes first (the line's order).
    if q.older_than(task.order) {
        drop(lock);
        q.push(task.copy());
        return;
    }
    if !task.work.pre.begin() {
        return;
    }
    if stats {
        pl_add(crate::submit::pl::POOL_PIECES, 1);
        pl_add(crate::submit::pl::POOL_LOCK_US, micros(began_at - locking));
    }
    let fail = |lock: MutexGuard<'_, ()>| {
        drop(lock);
        add(C::Failed, 1);
        task.work.pre.finish(None);
    };
    if BROKEN.load(Ordering::Acquire) {
        return fail(lock);
    }
    // A piece whose list went away with its pre-encode outstanding blocks the line (nothing after it can be
    // adopted before it): undo every outstanding one, newest first, as an in-place encode would.
    if ORPHANED.swap(false, Ordering::AcqRel) {
        let aborting = Instant::now();
        abort_outstanding(None, false);
        if stats {
            pl_add(crate::submit::pl::POOL_ABORT_US, micros(aborting.elapsed()));
        }
    }
    // Command buffers not committed hold queue slots: never more than the cap at once, so a launch always
    // finds one.
    if LINE.len() >= max_outstanding() {
        CAPPED.fetch_add(1, Ordering::Relaxed);
        return fail(lock);
    }
    let wm = gpu.wm;
    let chain = lanes::chain(gpu, task.lane);
    // The inputs this encode reads, taken under the lock, right before it.
    let reading = Instant::now();
    let Some(inputs) = crate::rtprobe::inputs_now(&task.work, chain != 0) else {
        return fail(lock);
    };
    let began = Instant::now();
    if stats {
        pl_add(crate::submit::pl::POOL_INPUTS_US, micros(began - reading));
    }
    let mut opened = began;
    let mut ran = (began, began);
    let mut tx_open = false;
    // SAFETY: winemetal calls on our queue; the command buffer comes back autoreleased into this pool and is
    // retained until it is committed (or dropped); the pool holds the encoders until it is popped.
    let mut buf: Option<Buf> = None;
    // SAFETY: the pointers and handles used here were created or checked earlier in this function, and stay valid for the call.
    unsafe {
        let pool = (wm.NSAutoreleasePool_alloc_init)();
        let queue = lanes::metal_queue(gpu, task.lane);
        // As `Batch::cmdbuf` makes it.
        let c = debug::status_msc(gpu)
            .and_then(|m| m.command_buffer(queue))
            .unwrap_or_else(|| (wm.MTLCommandQueue_commandBuffer)(queue));
        if c != 0 {
            (wm.NSObject_retain)(c);
            buf = Some(Buf::new(c));
            if let Some(m) = debug::msc(gpu) {
                m.label(c, &format!("command buffer {}", debug::next()));
            }
            opened = Instant::now();
            tx_open = tx(TX_BEGIN, c).is_some();
            if tx_open {
                IN_PRE.with(|p| p.set(true));
                TAINT.with(|t| t.set(false));
                ran.0 = Instant::now();
                // SAFETY: the recorder's contract, as `external::run`.
                (task.work.work().run)(task.work.work().ctx, c, chain);
                ran.1 = Instant::now();
                IN_PRE.with(|p| p.set(false));
            }
        }
        (wm.NSObject_release)(pool);
    }
    let cmdbuf = buf.as_ref().map_or(0, Buf::raw);
    let tainted = TAINT.with(|t| t.replace(false));
    let ending = Instant::now();
    let end = if tx_open { tx(TX_END, cmdbuf) } else { None };
    let us = began.elapsed().as_micros() as u64;
    add(C::PoolUs, us);
    if stats {
        let ended = Instant::now();
        // The command buffer, its label and the begin transaction; the run (recorder and unix call); the end.
        pl_add(crate::submit::pl::POOL_CMDBUF_US, micros(opened - began));
        if tx_open {
            pl_add(crate::submit::pl::POOL_BEGIN_US, micros(ran.0 - opened));
            pl_add(crate::submit::pl::POOL_RUN_US, micros(ran.1 - ran.0));
        }
        pl_add(crate::submit::pl::POOL_END_US, micros(ended - ending));
    }
    let (dirty, entries) = end.map_or((true, 0), |e| (e & 1 != 0, u64::from(e >> 1)));
    add(C::Journal, entries);
    if cmdbuf == 0 || !tx_open || end.is_none() || tainted || dirty {
        if end.is_some() {
            // The newest outstanding: nothing was made after it.
            let _ = tx(TX_ABORT, cmdbuf);
        }
        drop(buf);
        return fail(lock);
    }
    let Some(buf) = buf else {
        return fail(lock);
    };
    let seq = LINE.push(Pending { buf, work: Arc::downgrade(&task.work), lane: task.lane, order: task.order });
    drop(lock);
    add(C::Encoded, 1);
    task.work.pre.finish(Some(Early {
        seq,
        lane: task.lane,
        inputs,
        encode_us: us,
        armed: true,
        requeued: task.requeued,
        asked_at: task.asked_at,
        began_at,
        ready_at: Instant::now(),
    }));
}

/// Undoes every outstanding pre-encode, newest first (under [`ENCODE_LOCK`]): the unix side first, then the
/// command buffer is released. `why` is what began it (an in-place piece), none for an orphan.
///
/// With `TARPON_RT_PREENCODE_REQUEUE` (and `requeue`: not for an orphan's abort), every piece whose pre-encode
/// is undone here and which no launch took yet goes back to the pool, in its place by ask order (so the pool
/// encodes it again right after the piece that is encoded in place under the lock the caller holds). The pool
/// queue's own mutex is the only lock taken here, and it is never held while anything else is called.
fn abort_outstanding(why: Option<Why>, requeue: bool) {
    let outstanding = LINE.abort_all();
    if outstanding.is_empty() {
        return;
    }
    if let Some(why) = why {
        ABORTS_BY[why as usize].fetch_add(1, Ordering::Relaxed);
    }
    add(C::AbortEvents, 1);
    add(C::AbortedPieces, outstanding.len() as u64);
    let back = requeue && REQUEUE.on() && !BROKEN.load(Ordering::Acquire);
    let mut again = Vec::new();
    for (_, pending) in outstanding {
        let Pending { buf, work, lane, order } = pending;
        let _ = tx(TX_ABORT, buf.raw());
        drop(buf);
        if back
            && let Some(work) = work.upgrade()
            && let Some(mut old) = work.pre.requeue(MAX_REQUEUES)
        {
            // Not an orphan: its list is alive and it is asked again.
            old.armed = false;
            drop(old);
            again.push(Task { work, lane, asked_at: Instant::now(), order, requeued: true });
        }
    }
    if !again.is_empty() {
        add(C::Requeued, again.len() as u64);
        let q = pool();
        for t in again {
            q.push(t);
        }
    }
}

/// Lends the encoder lock while the held encode waits for the pool (`TARPON_PARK_LEND_POOL`).
struct PoolLend<'a> {
    quiet: &'a dyn Fn() -> bool,
    began: Option<Instant>,
    refused: bool,
}

impl tarpon_metal::preencode2::LendHook for PoolLend<'_> {
    fn begin(&mut self) -> tarpon_metal::preencode2::Lend {
        let answer = crate::submit::pool_lend_begin(self.quiet);
        match answer {
            tarpon_metal::preencode2::Lend::Yes => self.began = Some(Instant::now()),
            tarpon_metal::preencode2::Lend::Later if !self.refused => {
                self.refused = true;
                crate::submit::pool_count(crate::submit::pl::NOT_QUIET, 1);
            }
            _ => {}
        }
        answer
    }

    fn end(&mut self) {
        if let Some(began) = self.began.take() {
            crate::submit::pool_lend_end(began);
        }
    }
}

/// The encode path is at an RT piece, after its part's turn: the early command buffer if it stands, else the
/// lock to encode in place under, after every outstanding pre-encode was aborted (newest first).
///
/// While the pool encodes the piece, a held encode lends the encoder lock (`TARPON_PARK_LEND_POOL`,
/// [`crate::submit::pool_lend_begin`]): `quiet` says that no other part of the submission is running.
pub(crate) fn take(work: &external::Recorded, lane: usize, fence_set: bool, quiet: &dyn Fn() -> bool) -> Taken {
    if !ASKED_EVER.load(Ordering::Acquire) {
        return Taken::Plain;
    }
    let stats = stats_on();
    let called = Instant::now();
    if stats {
        crate::submit::note_rt_piece_in_hold();
    }
    // Waits for a pre-encode of this piece in progress (without the lock: the pool holds it while it encodes).
    let mut hook = PoolLend { quiet, began: None, refused: false };
    let (found, waited) = work.pre.take_lending(&mut hook, std::time::Duration::from_micros(100));
    if stats {
        pl_add(crate::submit::pl::TAKES, 1);
        if let Some(w) = waited.waited {
            pl_add(crate::submit::pl::TAKES_WAITED, 1);
            pl_add(crate::submit::pl::TAKE_WAIT_US, micros(w));
        }
    }
    let why = match found {
        Found::NotAsked => Why::NotAsked,
        Found::NotStarted => Why::NotStarted,
        Found::Failed => Why::Failed,
        Found::Ready(mut early) => {
            early.armed = false;
            if stats {
                pl_add(crate::submit::pl::ASKED_TAKEN_N, 1);
                pl_add(crate::submit::pl::ASK_TO_BEGIN_US, micros(early.began_at.saturating_duration_since(early.asked_at)));
                pl_add(crate::submit::pl::ENCODE_US, micros(early.ready_at.saturating_duration_since(early.began_at)));
                pl_add(crate::submit::pl::ASK_TO_TAKE_US, micros(called.saturating_duration_since(early.asked_at)));
                if waited.waited.is_none() {
                    pl_add(crate::submit::pl::READY_AHEAD_N, 1);
                    pl_add(crate::submit::pl::READY_AHEAD_US, micros(called.saturating_duration_since(early.ready_at)));
                }
            }
            let outstanding = LINE.contains(early.seq);
            // The inputs only where they can matter.
            let equal = outstanding
                && early.lane == lane
                && crate::rtprobe::inputs_now(work, fence_set).is_some_and(|now| now == early.inputs);
            match decide(early.lane, lane, equal, outstanding, LINE.is_front(early.seq)) {
                Decision::Adopt => {
                    if let Some(Pending { buf, .. }) = LINE.adopt(early.seq) {
                        let _ = tx(TX_ADOPT, buf.raw());
                        add(C::Adopted, 1);
                        if early.requeued {
                            add(C::RequeuedAdopted, 1);
                        }
                        add(C::SavedUs, early.encode_us);
                        return Taken::Adopt(buf);
                    }
                    Why::OutOfOrder
                }
                Decision::Abort(why) => why,
            }
        }
    };
    WHYS[why as usize].fetch_add(1, Ordering::Relaxed);
    add(C::InPlace, 1);
    // Stop the pool (the lock), then undo every outstanding pre-encode, newest first.
    let aborting = Instant::now();
    let held = ENCODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    abort_outstanding(Some(why), true);
    if stats {
        pl_add(crate::submit::pl::TAKE_ABORT_US, micros(aborting.elapsed()));
    }
    Taken::InPlace(held)
}

/// Asks for the RT pieces in `lists` (the lists of a launch job) to be encoded early for a submission on
/// `queue`'s lane; how many were asked.
///
/// # Safety
/// `lists` is `count` command lists (or null entries) of this DLL, `queue` one of its queues.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponPreEncode(
    queue: *mut c_void,
    lists: *const Option<ID3D12CommandList>,
    count: u32,
    _guard: usize,
) -> u32 {
    if queue.is_null() || lists.is_null() || !possible() {
        return 0;
    }
    // SAFETY: by the caller.
    let queue = unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue) };
    let Some(lane) = queue.and_then(|q| q.cast_object_ref::<Queue>().ok()).map(|q| q.lane) else {
        return 0;
    };
    // Only the first lane's queue: the second lane's work is ordered by its own waits, and a command buffer
    // made for one lane is refused on another.
    if lane != 0 {
        return 0;
    }
    ASKED_EVER.store(true, Ordering::Release);
    // SAFETY: by the caller.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    let mut asked = 0;
    let q = pool();
    for list in lists.iter().flatten() {
        let Ok(list) = list.cast_object_ref::<List>() else {
            continue;
        };
        let recorded = list.cmds.lock().unwrap_or_else(|e| e.into_inner()).clone();
        // Whether the command before this one was an asked piece (census of adjacent pieces).
        let mut after_asked = false;
        for cmd in &recorded.cmds {
            let mut is_asked = false;
            if let Cmd::Metal(work) = cmd
                && work.is_rt()
                && work.pre.ask()
            {
                is_asked = true;
                add(if after_asked { C::Adjacent } else { C::Runs }, 1);
                asked += 1;
                add(C::Asked, 1);
                let order = NEXT_ORDER.fetch_add(1, Ordering::AcqRel);
                q.push(Task { work: work.clone(), lane, asked_at: Instant::now(), order, requeued: false });
            }
            after_asked = is_asked;
        }
    }
    asked
}

/// How many ray-tracing pieces (recorded Metal work labelled as RT) the commands of `lists` hold now, asked or
/// not (a census for `tarpon-gpu`'s ask counters: where the pieces are when the title submits, by queue kind).
///
/// # Safety
/// `lists` is `count` command lists (or null entries) of this DLL.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponRtPieceCount(lists: *const Option<ID3D12CommandList>, count: u32) -> u32 {
    if lists.is_null() {
        return 0;
    }
    // SAFETY: by the caller.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    let mut n = 0;
    for list in lists.iter().flatten() {
        let Ok(list) = list.cast_object_ref::<List>() else { continue };
        let recorded = list.cmds.lock().unwrap_or_else(|e| e.into_inner()).clone();
        n += recorded.cmds.iter().filter(|c| matches!(c, Cmd::Metal(w) if w.is_rt())).count() as u32;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_why_names_cover_every_reason() {
        assert_eq!(Why::NAMES.len(), Why::COUNT);
    }
}
