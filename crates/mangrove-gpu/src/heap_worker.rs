//! Background worker for heap-indexed texture creation and detiling
//! (`MANGROVE_HEAP_WORKER=1`, off by default).
//!
//! Moves host texture creation, staging allocation, memory comparison/hashing,
//! and CPU detiling for bindless heap-indexed textures off `Host::execute` onto
//! a single dedicated thread (`mangrove-heap`).
//!
//! D3DMetal / single-queue invariants:
//! - No second D3D12 command queue: the worker never submits commands and never
//!   acquires `Host::submitted`, preserving `Host::quiet()` (shader-visible heap
//!   creation serialization), `Host::lost()` / queue replacement, `Mark` checks,
//!   and linear `HostTexture::state` tracking.
//! - Isolated staging pool ([`WorkerStaging`]): worker-owned upload chunks and
//!   oversize buffers are transferred to [`ReadyBatch`] and only returned when
//!   `Host::execute` finishes waiting on its fence, so `crate::texture::recycle`
//!   can never rewind or overwrite staging memory in use by the worker.
//! - Delayed slot publication ([`Publish`]): a host descriptor slot is only
//!   mirrored to its new texture inside `Host::execute` once the upload copy is
//!   recorded ahead of the title's lists; if the title overwrote the slot or the
//!   texture became host/GPU-written meanwhile, the stale upload is skipped.
//! - No rayon contention: the worker runs detiles sequentially on itself and
//!   never calls `crate::texture::in_parallel`, avoiding work-stealing deadlocks
//!   and contention with `Host::execute`.
//! - Table-bound textures (`Step::Texture`) stay synchronous in `Host::execute`
//!   so UI and explicit draws never flicker.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::backend::HostMemory;
use crate::descriptor::{Heap, View};
use crate::object::This;
use crate::resource::HostTexture;
use crate::texture::{Staging, Upload, WorkerRefresh};

#[cfg(test)]
thread_local! {
    /// Test-only per-thread override for [`on`]: `None` uses `MANGROVE_HEAP_WORKER`,
    /// `Some(b)` forces `b` on this thread without disturbing parallel tests.
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether background heap-indexed texture uploads are enabled
/// (`MANGROVE_HEAP_WORKER=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_ON.get() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_HEAP_WORKER"))
}

/// Frame-log counters since the last report:
/// `[busy_ns, detile_ns, batches, shown, stale_slot, skipped_written]`.
pub(crate) static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `MANGROVE_HEAP_WORKER_STATS=1`: the worker logs where its time and its lock
/// waits go (the frame log's `diagnostics` build is not needed).
fn stats_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_HEAP_WORKER_STATS"))
}

/// Contention counters, ns or counts since the last stats line:
/// `[passes, loop1, loop2, snapshot, holds, swept, considered, push_wait, take_wait]`.
const PASSES: usize = 0;
const LOOP1: usize = 1;
const LOOP2: usize = 2;
const SNAPSHOT: usize = 3;
const HOLDS: usize = 4;
const SWEPT: usize = 5;
const CONSIDERED: usize = 6;
const PUSH_WAIT: usize = 7;
const TAKE_WAIT: usize = 8;
static CONT: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// Runs `f`, adding its wall time in ns to `CONT[slot]` when stats are on.
fn timed<R>(slot: usize, f: impl FnOnce() -> R) -> R {
    if !stats_on() {
        return f();
    }
    let started = Instant::now();
    let out = f();
    CONT[slot].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    out
}

/// Prints and resets the contention counters, at most every 5 s.
fn log_contention(last: &mut Instant, frames: &mut u64) {
    if !stats_on() || last.elapsed().as_secs() < 5 {
        return;
    }
    let presented = crate::queue::presented();
    let n = presented.saturating_sub(*frames).max(1) as f64;
    *frames = presented;
    *last = Instant::now();
    let c: [f64; 9] = std::array::from_fn(|i| CONT[i].swap(0, Relaxed) as f64);
    let busy = STATS[0].load(Relaxed) as f64;
    let ms = |i: usize| c[i] / 1e6 / n;
    tracing::info!(
        "heap worker stats per frame: {:.1} passes; ms: loop 1 {:.1}, loop 2 {:.1} \
         (view snapshot {:.1}, holds {:.1}); {:.0} views swept, {:.0} considered; \
         lock waits ms: ready push {:.2}, ready take (submit side) {:.2}; \
         busy since start {:.0} ms",
        c[PASSES] / n,
        ms(LOOP1),
        ms(LOOP2),
        ms(SNAPSHOT),
        ms(HOLDS),
        c[SWEPT] / n,
        c[CONSIDERED] / n,
        ms(PUSH_WAIT),
        ms(TAKE_WAIT),
        busy / 1e6,
    );
}

/// Flush a ready batch to `Host::execute` once it accumulates this many staging
/// bytes or this much wall time, so newly streamed textures appear promptly.
const BATCH_BYTES: u64 = 48 << 20;
const BATCH_MS: u128 = 40;

/// Soft cap on staging buffer capacity waiting in [`READY`] so unified
/// memory does not grow unboundedly if submissions stall. The batch in
/// progress can cross the cap, including a single oversized upload.
const MAX_READY_BYTES: u64 = 192 << 20;

/// Worker-owned staging chunk size and retention bounds.
const WORKER_CHUNK: u64 = 16 << 20;
const WORKER_CHUNKS_KEPT: usize = 16;
const WORKER_OVERSIZE_MIN: u64 = 32 << 20;
const WORKER_OVERSIZE_MAX: u64 = 128 << 20;

/// A descriptor slot to publish once its texture's upload copy is recorded into
/// the submission's upload list.
pub(crate) struct Publish {
    pub(crate) heap: usize,
    pub(crate) index: u32,
    pub(crate) handle: u64,
    pub(crate) key: u64,
}

/// One pre-staged texture upload ready for `Host::execute` to record into its
/// upload list and publish.
pub(crate) struct ReadyUpload {
    pub(crate) resource: usize,
    pub(crate) staging: Arc<Staging>,
    pub(crate) copy: Arc<HostTexture>,
    pub(crate) upload: Option<Upload>,
    pub(crate) publish: Option<Publish>,
    /// A COM reference to `resource`, so the title cannot free it between
    /// the worker's pass and the submission that records and publishes this
    /// upload (which look it up by address: `made_copy`, `staging`). Without
    /// it a texture the title released meanwhile was read and locked through
    /// a dangling pointer, and the lock word it flipped lay in whatever the
    /// allocator had put there since (a crash in a later `Release` through a
    /// table that was no longer there, run n51-hw).
    #[allow(dead_code)]
    pub(crate) held: Option<crate::resource::Held>,
}

// SAFETY: `ID3D12Resource`, `Staging`, and `HostTexture` are free-threaded;
// `resource` and `Publish::heap` are kept alive by `Held` / `HeldHeap`.
unsafe impl Send for ReadyUpload {}

/// Owns a COM reference to a title descriptor [`Heap`].
struct HeldHeap(This);

// SAFETY: only the atomic reference count and locked/immutable heap fields are
// touched from the worker and submitting threads.
unsafe impl Send for HeldHeap {}

impl HeldHeap {
    /// `None` if the heap is being destroyed (or is not a registered
    /// shader-visible heap): nothing may be staged for it then.
    fn new(heap: &Heap) -> Option<Self> {
        crate::descriptor::try_hold(heap).map(HeldHeap)
    }

    fn ptr(&self) -> This {
        self.0
    }

    fn heap(&self) -> &Heap {
        crate::descriptor::heap(self.0)
    }
}

impl Drop for HeldHeap {
    fn drop(&mut self) {
        crate::object::release_ref(self.0);
    }
}

/// A batch of pre-staged uploads and the worker staging buffers backing them.
pub(crate) struct ReadyBatch {
    pub(crate) uploads: Vec<ReadyUpload>,
    chunks: Vec<(ID3D12Resource, usize)>,
    oversize: Vec<(u64, ID3D12Resource, usize)>,
    _heap: HeldHeap,
}

// SAFETY: D3D12 resources and persistent upload-buffer mappings are owned
// exclusively by this batch until returned to `WORKER_STAGING` after the
// submission's fence completes.
unsafe impl Send for ReadyBatch {}

/// Drained batches owned by a submission's `Uploads` until `Host::execute`
/// finishes waiting on the GPU fence; dropping returns staging buffers to
/// [`WORKER_STAGING`].
pub(crate) struct ReadyDrain {
    batches: Vec<ReadyBatch>,
}

impl ReadyDrain {
    pub(crate) fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    pub(crate) fn iter_uploads(&self) -> impl Iterator<Item = &ReadyUpload> {
        self.batches.iter().flat_map(|b| b.uploads.iter())
    }
}

impl Drop for ReadyDrain {
    fn drop(&mut self) {
        let mut chunks = Vec::new();
        let mut oversize = Vec::new();
        for mut batch in self.batches.drain(..) {
            batch.uploads.clear();
            chunks.append(&mut batch.chunks);
            oversize.append(&mut batch.oversize);
        }
        if !chunks.is_empty() || !oversize.is_empty() {
            return_staging(chunks, oversize);
        }
    }
}

/// Worker-private staging buffer pool, completely separate from
/// `crate::texture`'s synchronous `CHUNKS` and `BUFFERS`.
struct WorkerStaging {
    free_chunks: Vec<(ID3D12Resource, usize)>,
    chunk_peak: crate::recent::Peak,
    free_oversize: VecDeque<(u64, ID3D12Resource, usize)>,
    free_oversize_bytes: u64,
    oversize_peak: crate::recent::Peak,
}

// SAFETY: upload buffers and their persistent CPU mappings are only ever owned
// by one active `Batch`, one `ReadyBatch`, or this pool's free lists.
unsafe impl Send for WorkerStaging {}

static WORKER_STAGING: Mutex<WorkerStaging> = Mutex::new(WorkerStaging {
    free_chunks: Vec::new(),
    chunk_peak: crate::recent::Peak::new(),
    free_oversize: VecDeque::new(),
    free_oversize_bytes: 0,
    oversize_peak: crate::recent::Peak::new(),
});

fn take_worker_chunk() -> Option<(ID3D12Resource, usize)> {
    let existing = lock(&WORKER_STAGING).free_chunks.pop();
    if let Some(chunk) = existing {
        return Some(chunk);
    }
    let (buffer, data) = crate::host::host()?.upload_buffer(WORKER_CHUNK)?;
    crate::host::name(&buffer, || "heap worker staging chunk".into());
    Some((buffer, data as usize))
}

fn take_worker_oversize(size: u64) -> Option<(u64, ID3D12Resource, usize)> {
    let class = size.max(1 << 16).next_power_of_two();
    let existing = {
        let mut pool = lock(&WORKER_STAGING);
        let pos = pool.free_oversize.iter().position(|e| e.0 == class);
        pos.and_then(|i| pool.free_oversize.remove(i))
            .inspect(|_| pool.free_oversize_bytes -= class)
    };
    if let Some(entry) = existing {
        return Some(entry);
    }
    let (buffer, data) = crate::host::host()?.upload_buffer(class)?;
    crate::host::name(&buffer, || "heap worker staging oversize".into());
    Some((class, buffer, data as usize))
}

fn return_staging(
    chunks: Vec<(ID3D12Resource, usize)>,
    oversize: Vec<(u64, ID3D12Resource, usize)>,
) {
    let now = Instant::now();
    let chunk_count = chunks.len();
    let oversize_bytes: u64 = oversize.iter().map(|e| e.0).sum();
    let mut dropped_chunks = Vec::new();
    let mut dropped_oversize = Vec::new();
    {
        let mut pool = lock(&WORKER_STAGING);
        let keep_chunks = pool
            .chunk_peak
            .begin(now, chunk_count)
            .clamp(1, WORKER_CHUNKS_KEPT);
        pool.free_chunks.extend(chunks);
        if pool.free_chunks.len() > keep_chunks {
            dropped_chunks = pool.free_chunks.split_off(keep_chunks);
        }
        let keep_oversize = (pool.oversize_peak.begin(now, oversize_bytes as usize) as u64)
            .clamp(WORKER_OVERSIZE_MIN, WORKER_OVERSIZE_MAX);
        for entry in oversize {
            pool.free_oversize_bytes += entry.0;
            pool.free_oversize.push_back(entry);
        }
        while pool.free_oversize_bytes > keep_oversize
            && let Some(old) = pool.free_oversize.pop_front()
        {
            pool.free_oversize_bytes -= old.0;
            dropped_oversize.push(old);
        }
    }
    // Drop freed COM resources outside `WORKER_STAGING`.
    drop(dropped_chunks);
    drop(dropped_oversize);
}

static READY: Mutex<Vec<ReadyBatch>> = Mutex::new(Vec::new());
static READY_COUNT: AtomicUsize = AtomicUsize::new(0);
static READY_BYTES: AtomicU64 = AtomicU64::new(0);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Fast lock-free check used by `Host::execute` to see if pre-staged uploads
/// are waiting to be recorded and published.
pub(crate) fn has_ready() -> bool {
    READY_COUNT.load(Relaxed) > 0
}

/// Number of batches, budget charge, and native buffer widths waiting for a submission.
#[cfg(test)]
pub(crate) fn ready_widths_for_test() -> (usize, u64, u64) {
    let ready = lock(&READY);
    let width = |buffer: &ID3D12Resource| {
        // SAFETY: this queue owns the live staging buffer.
        unsafe { buffer.GetDesc() }.Width
    };
    let native = ready
        .iter()
        .flat_map(|batch| {
            batch
                .chunks
                .iter()
                .map(|(buffer, _)| width(buffer))
                .chain(batch.oversize.iter().map(|(_, buffer, _)| width(buffer)))
        })
        .sum();
    (ready.len(), READY_BYTES.load(Relaxed), native)
}

/// Drains all pre-staged batches ready for the submission about to run.
/// Called by `bindless::uploads` under `Host::submitted`.
pub(crate) fn take_ready() -> ReadyDrain {
    if READY_COUNT.load(Relaxed) == 0 {
        return ReadyDrain {
            batches: Vec::new(),
        };
    }
    let batches = {
        let mut ready = timed(TAKE_WAIT, || lock(&READY));
        READY_COUNT.store(0, Relaxed);
        READY_BYTES.store(0, Relaxed);
        std::mem::take(&mut *ready)
    };
    STATS[2].fetch_add(batches.len() as u64, Relaxed);
    ReadyDrain { batches }
}

/// In-progress batch built on `mangrove-heap`.
struct Batch {
    heap: This,
    uploads: Vec<ReadyUpload>,
    active: Option<(ID3D12Resource, usize, u64)>,
    chunks: Vec<(ID3D12Resource, usize)>,
    oversize: Vec<(u64, ID3D12Resource, usize)>,
    payload_bytes: u64,
    began: Instant,
}

impl Batch {
    fn new(heap: &Heap) -> Self {
        Batch {
            heap: std::ptr::from_ref(heap).cast(),
            uploads: Vec::new(),
            active: None,
            chunks: Vec::new(),
            oversize: Vec::new(),
            payload_bytes: 0,
            began: Instant::now(),
        }
    }

    /// Allocates 512-byte-aligned staging space owned exclusively by this batch.
    fn alloc(&mut self, size: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        if size > WORKER_CHUNK {
            let entry = take_worker_oversize(size)?;
            let out = (entry.1.clone(), 0, entry.2 as *mut u8);
            self.oversize.push(entry);
            return Some(out);
        }
        loop {
            if let Some((buffer, data, used)) = &mut self.active {
                let at = used.next_multiple_of(512);
                if at + size <= WORKER_CHUNK {
                    let out = (buffer.clone(), at, (*data + at as usize) as *mut u8);
                    *used = at + size;
                    return Some(out);
                }
                if let Some((old_buf, old_data, _)) = self.active.take() {
                    self.chunks.push((old_buf, old_data));
                }
            }
            let (buffer, data) = take_worker_chunk()?;
            self.active = Some((buffer, data, 0));
        }
    }

    fn push(&mut self, upload: ReadyUpload, staging_bytes: u64) {
        if self.uploads.is_empty() {
            self.began = Instant::now();
        }
        self.uploads.push(upload);
        self.payload_bytes += staging_bytes;
        if self.payload_bytes >= BATCH_BYTES || self.began.elapsed().as_millis() >= BATCH_MS {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if let Some((buf, data, _)) = self.active.take() {
            self.chunks.push((buf, data));
        }
        let uploads = std::mem::take(&mut self.uploads);
        let chunks = std::mem::take(&mut self.chunks);
        let oversize = std::mem::take(&mut self.oversize);
        self.payload_bytes = 0;
        if uploads.is_empty() {
            if !chunks.is_empty() || !oversize.is_empty() {
                return_staging(chunks, oversize);
            }
            return;
        }
        // A partially used chunk or rounded oversize buffer occupies its
        // full capacity until the submitting thread drains this batch.
        let bytes = chunks.len() as u64 * WORKER_CHUNK
            + oversize.iter().map(|&(capacity, ..)| capacity).sum::<u64>();
        let Some(heap) = HeldHeap::new(crate::descriptor::heap(self.heap)) else {
            // The heap is going away: its uploads have no consumer.
            drop(uploads);
            return_staging(chunks, oversize);
            return;
        };
        let mut ready = timed(PUSH_WAIT, || lock(&READY));
        ready.push(ReadyBatch {
            uploads,
            chunks,
            oversize,
            _heap: heap,
        });
        READY_COUNT.store(ready.len(), Relaxed);
        READY_BYTES.fetch_add(bytes, Relaxed);
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Pending heaps for the worker to sweep, plus its wakeup condvar.
struct Job {
    heaps: Mutex<Vec<HeldHeap>>,
    wake: Condvar,
}

static JOB: OnceLock<Job> = OnceLock::new();
/// Held by whoever runs the texture pass (the worker, or an urgent recording
/// thread preempting it via [`urgent`]).
static PASS: Mutex<()> = Mutex::new(());
/// Set while an urgent caller is waiting for [`PASS`].
static URGENT: AtomicBool = AtomicBool::new(false);

/// Wakes the background worker to sweep `heap`. Returns `false` if the worker
/// is disabled or could not be spawned (the caller falls back synchronously).
///
/// Only accepts heaps whose `HostHeap` already exists (`made_host()`), so the
/// worker can never trigger `HostHeap::new()` or `Host::quiet()`.
pub(crate) fn kick(heap: &Heap) -> bool {
    if !on() || heap.made_host().is_none() {
        return false;
    }
    static STARTED: OnceLock<bool> = OnceLock::new();
    let started = *STARTED.get_or_init(|| {
        JOB.get_or_init(|| Job {
            heaps: Mutex::new(Vec::new()),
            wake: Condvar::new(),
        });
        match std::thread::Builder::new()
            .name("mangrove-heap".into())
            .spawn(worker)
        {
            Ok(_) => {
                tracing::info!(
                    "heap-indexed textures staged on background thread (MANGROVE_HEAP_WORKER)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "could not start mangrove-heap worker thread");
                false
            }
        }
    });
    let Some(job) = JOB.get().filter(|_| started) else {
        return false;
    };
    let this: This = std::ptr::from_ref(heap).cast();
    let mut heaps = lock(&job.heaps);
    if !heaps.iter().any(|h| h.ptr() == this) {
        let Some(held) = HeldHeap::new(heap) else {
            return false;
        };
        heaps.push(held);
    }
    job.wake.notify_one();
    true
}

/// Preempts the worker for an urgent synchronous caller (e.g. a one-time bake
/// draw on a recording thread): the worker yields [`PASS`] and flushes what it
/// has staged so far.
#[allow(dead_code)] // used by tests and Phase 2 bake-source pre-upload
pub(crate) fn urgent() -> MutexGuard<'static, ()> {
    if let Ok(pass) = PASS.try_lock() {
        return pass;
    }
    URGENT.store(true, Relaxed);
    let pass = lock(&PASS);
    URGENT.store(false, Relaxed);
    pass
}

/// Whether the worker must pause and hand [`PASS`] to an urgent caller.
pub(crate) fn make_way() -> bool {
    URGENT.load(Relaxed)
}

/// Periodic frame-log summary for `MANGROVE_HEAP_WORKER`.
#[cfg(feature = "diagnostics")]
pub(crate) fn log(frames: f64) {
    let [busy, detiling, batches, shown, stale, skipped] =
        std::array::from_fn::<f64, 6, _>(|i| STATS[i].swap(0, Relaxed) as f64 / frames);
    if busy > 0.0 || batches > 0.0 || shown > 0.0 {
        tracing::info!(
            "heap worker (MANGROVE_HEAP_WORKER), per frame: {:.1} ms busy ({:.1} ms detiling); \
             {batches:.1} batches, {shown:.0} slots published, {stale:.1} overwritten before publish, \
             {skipped:.1} skipped (host/GPU written or evicted)",
            busy / 1e6,
            detiling / 1e6,
        );
    }
}

fn worker() {
    let Some(job) = JOB.get() else {
        return;
    };
    let mut sweep = Sweep::new(false);
    let mut last_log = Instant::now();
    let mut last_frames = crate::queue::presented();
    loop {
        log_contention(&mut last_log, &mut last_frames);
        let heap = {
            let mut heaps = lock(&job.heaps);
            loop {
                if let Some(next) = heaps.pop() {
                    break next;
                }
                heaps = job.wake.wait(heaps).unwrap_or_else(|e| e.into_inner());
            }
        };
        if READY_BYTES.load(Relaxed) >= MAX_READY_BYTES {
            std::thread::sleep(std::time::Duration::from_millis(4));
            let mut heaps = lock(&job.heaps);
            if !heaps.iter().any(|h| h.ptr() == heap.ptr()) {
                heaps.push(heap);
            }
            continue;
        }
        let started = Instant::now();
        {
            let _pass = lock(&PASS);
            process_heap(heap.heap(), &mut sweep);
        }
        STATS[0].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        CONT[PASSES].fetch_add(1, Relaxed);
        while make_way() {
            std::thread::yield_now();
        }
    }
}

/// Sweeps due slots from `heap`'s `UploadQueue` and dirty `Viewed::textures`,
/// staging uploads into `Batch` without touching `Host::submitted`,
/// `SHADER_HEAPS`, or `crate::texture::workers`.
/// How the worker revisits already published views (loop 2). Walking every
/// view each pass cost 60 to 95 ms of CPU a frame with ~85k views (n73-hw-stats),
/// nearly all of it `hold()` on textures the title is not using. Now the full
/// walk runs every [`FULL_SWEEP`], and keeps the views a list used by then;
/// the passes between visit only those, once per presented frame. A texture
/// that starts being used between two full walks is refreshed by the
/// submitting thread meanwhile (the synchronous path), as without the worker.
struct Sweep {
    /// Every pass walks every view (tests).
    always: bool,
    frame: u64,
    full_at: Option<Instant>,
    active: Vec<usize>,
}

const FULL_SWEEP: std::time::Duration = std::time::Duration::from_millis(400);

impl Sweep {
    fn new(always: bool) -> Self {
        Sweep {
            always,
            frame: u64::MAX,
            full_at: None,
            active: Vec::new(),
        }
    }

    /// The views to visit this pass and whether it is a full walk, or `None`
    /// to skip loop 2 (already visited this frame).
    fn plan(&mut self, frame: u64) -> Option<bool> {
        let full = self.always || self.full_at.is_none_or(|t| t.elapsed() >= FULL_SWEEP);
        if !full && self.frame == frame {
            return None;
        }
        self.frame = frame;
        if full {
            self.full_at = Some(Instant::now());
            self.active.clear();
        }
        Some(full)
    }
}

fn process_heap(heap: &Heap, sweep: &mut Sweep) {
    let Some(host) = heap.made_host() else {
        return;
    };
    let frame = crate::queue::presented();
    static LAST_PASS_MS: AtomicU64 = AtomicU64::new(0);
    let now_ms = now_millis();
    let frame_ms = now_ms
        .saturating_sub(LAST_PASS_MS.swap(now_ms, Relaxed))
        .max(100);
    let max_wait =
        crate::descriptor::host::relook_frames(frame_ms, crate::descriptor::host::relook_ms());
    let mut batch = Batch::new(heap);
    let mut handled_resources = std::collections::HashSet::new();

    // 1. Queued texture slots: Tier-0 GPU read-marks first, then PR #1246 fair
    //    1:1 interleaving of retries and fresh slots.
    let loop1 = Instant::now();
    let due = host.texture_slots_due(frame, 4096);
    for (index, write) in due {
        if make_way() || READY_BYTES.load(Relaxed) >= MAX_READY_BYTES {
            break;
        }
        let Some(handle) = heap.handle(index) else {
            host.texture_slot_done(index, write);
            continue;
        };
        let Some((view, key)) = crate::descriptor::view_and_key(handle) else {
            host.texture_slot_done(index, write);
            continue;
        };
        let (resource, held) = match &*view {
            View::Placed(false, ..) => {
                let Some(View::Shader(r, _)) = crate::descriptor::host::placed_texture(&view)
                else {
                    host.texture_slot_done(index, write);
                    continue;
                };
                // Placed textures made by `texture_at` are never freed, but
                // holding them keeps the resource invariant uniform.
                let held = crate::resource::hold(r as This);
                (r as This, held)
            }
            View::Shader(object, _) => {
                if crate::resource::buffer_bytes(*object as This).is_some() {
                    host.texture_slot_done(index, write);
                    continue;
                }
                let Some(held) = crate::resource::hold(*object as This) else {
                    host.texture_slot_done(index, write);
                    continue;
                };
                (*object as This, Some(held))
            }
            _ => {
                host.texture_slot_done(index, write);
                continue;
            }
        };
        let Some(copy) = crate::resource::host_copy(resource) else {
            host.texture_slot_done(index, write);
            continue;
        };
        if !copy.title_written() || copy.host_written.load(Relaxed) || copy.is_gpu_written() {
            // Host/GPU-written texture: publish slot if unmade, no CPU upload.
            if !host.texture_slot_made_from(index, handle)
                && let Some(staging) = crate::texture::staging(resource, &copy.texture)
            {
                batch.push(
                    ReadyUpload {
                        resource: resource as usize,
                        staging,
                        copy,
                        upload: None,
                        publish: Some(Publish {
                            heap: std::ptr::from_ref(heap) as usize,
                            index,
                            handle,
                            key,
                        }),
                        held,
                    },
                    0,
                );
            }
            host.texture_slot_done(index, write);
            continue;
        }
        let Some(staging) = crate::texture::staging(resource, &copy.texture) else {
            host.texture_slot_done(index, write);
            continue;
        };
        let detile_start = Instant::now();
        let refreshed = staging.refresh_for_worker(&mut |sz| batch.alloc(sz));
        STATS[1].fetch_add(detile_start.elapsed().as_nanos() as u64, Relaxed);
        match refreshed {
            WorkerRefresh::Uploaded(upload) => {
                handled_resources.insert(resource as usize);
                let sz = staging.size_bytes();
                batch.push(
                    ReadyUpload {
                        resource: resource as usize,
                        staging,
                        copy,
                        upload: Some(upload),
                        publish: Some(Publish {
                            heap: std::ptr::from_ref(heap) as usize,
                            index,
                            handle,
                            key,
                        }),
                        held,
                    },
                    sz,
                );
                host.texture_slot_done(index, write);
            }
            WorkerRefresh::Unchanged => {
                handled_resources.insert(resource as usize);
                if !host.texture_slot_made_from(index, handle) {
                    batch.push(
                        ReadyUpload {
                            resource: resource as usize,
                            staging,
                            copy,
                            upload: None,
                            publish: Some(Publish {
                                heap: std::ptr::from_ref(heap) as usize,
                                index,
                                handle,
                                key,
                            }),
                            held,
                        },
                        0,
                    );
                }
                host.texture_slot_done(index, write);
            }
            WorkerRefresh::Unreadable => {
                host.texture_slot_later(index, write, frame, max_wait);
            }
        }
    }

    // 2. Refresh already-published `used_recently()` textures whose title memory
    //    changed (e.g. streamed mip arrivals or dynamic CPU-updated textures).
    if stats_on() {
        CONT[LOOP1].fetch_add(loop1.elapsed().as_nanos() as u64, Relaxed);
    }
    let loop2 = Instant::now();
    let Some(full) = sweep.plan(frame) else {
        return;
    };
    let views = if full {
        timed(SNAPSHOT, || host.viewed.texture_resources())
    } else {
        sweep.active.clone()
    };
    CONT[SWEPT].fetch_add(views.len() as u64, Relaxed);
    let _loop2 = Loop2(loop2);
    for r in views {
        if make_way() || READY_BYTES.load(Relaxed) >= MAX_READY_BYTES {
            break;
        }
        if !handled_resources.insert(r) {
            continue;
        }
        let Some(held) = timed(HOLDS, || crate::resource::hold(r as This)) else {
            continue;
        };
        let Some(copy) = crate::resource::made_copy(r as This) else {
            continue;
        };
        CONT[CONSIDERED].fetch_add(1, Relaxed);
        if full && copy.used_recently() {
            sweep.active.push(r);
        }
        if !copy.used_recently()
            || !copy.title_written()
            || copy.host_written.load(Relaxed)
            || copy.is_gpu_written()
        {
            continue;
        }
        let Some(staging) = crate::texture::staging(r as This, &copy.texture) else {
            continue;
        };
        if !staging.maybe_changed() {
            continue;
        }
        let detile_start = Instant::now();
        let refreshed = staging.refresh_for_worker(&mut |sz| batch.alloc(sz));
        STATS[1].fetch_add(detile_start.elapsed().as_nanos() as u64, Relaxed);
        if let WorkerRefresh::Uploaded(upload) = refreshed {
            let sz = staging.size_bytes();
            batch.push(
                ReadyUpload {
                    resource: r,
                    staging,
                    copy,
                    upload: Some(upload),
                    publish: None,
                    held: Some(held),
                },
                sz,
            );
        }
    }
}

/// Adds loop 2's wall time to the stats when it ends, however it ends.
struct Loop2(Instant);

impl Drop for Loop2 {
    fn drop(&mut self) {
        if stats_on() {
            CONT[LOOP2].fetch_add(self.0.elapsed().as_nanos() as u64, Relaxed);
        }
    }
}

fn now_millis() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Held by a test that enables the worker, and by GPU tests that must not run
/// beside one: `kick_worker_heaps` wakes the worker for every shader-visible
/// heap, so a test's heap swept by it loses its tracked page changes.
#[cfg(test)]
pub(crate) fn serial() -> MutexGuard<'static, ()> {
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    lock(&TEST_LOCK)
}

/// Test helper: temporarily enables `heap_worker` on the calling thread and
/// resets its queues cleanly on drop.
#[cfg(test)]
pub(crate) struct EnableForTest {
    prev: Option<bool>,
    _guard: MutexGuard<'static, ()>,
}

#[cfg(test)]
impl EnableForTest {
    pub(crate) fn new() -> Self {
        let guard = serial();
        let prev = TEST_ON.replace(Some(true));
        // Drain any stale entries left by an earlier test.
        drop(take_ready());
        EnableForTest {
            prev,
            _guard: guard,
        }
    }

    /// Runs `process_heap` synchronously on the caller thread (under `PASS`) so
    /// GPU integration tests can assert exact publication/upload ordering
    /// without racing wall-clock sleeps.
    pub(crate) fn step_heap(&self, heap: &Heap) {
        let _pass = lock(&PASS);
        process_heap(heap, &mut Sweep::new(true));
    }
}

#[cfg(test)]
impl Drop for EnableForTest {
    fn drop(&mut self) {
        drop(take_ready());
        TEST_ON.set(self.prev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use std::time::Duration;

    /// Loop 2 walks every view only every `FULL_SWEEP`, otherwise the views
    /// used at the last full walk and once per frame: with 100k views the
    /// passes between full walks cost nothing that grows with them.
    #[test]
    fn sweep_walks_all_views_rarely_and_the_active_ones_once_a_frame() {
        let mut sweep = Sweep::new(false);
        assert_eq!(sweep.plan(10), Some(true), "the first pass walks all");
        sweep.active.extend(0..100);
        assert_eq!(sweep.plan(10), None, "same frame: nothing to do");
        assert_eq!(sweep.plan(11), Some(false), "next frame: the active only");
        let started = Instant::now();
        for frame in 12..100_012 {
            assert_ne!(sweep.plan(frame), None);
        }
        assert!(
            started.elapsed() < Duration::from_millis(50),
            "planning is independent of the view count"
        );
        sweep.full_at = Some(Instant::now() - FULL_SWEEP);
        assert_eq!(sweep.plan(100_012), Some(true), "a full walk is due");
        assert!(sweep.active.is_empty(), "and rebuilds the active set");
        let mut always = Sweep::new(true);
        assert_eq!(always.plan(1), Some(true));
        assert_eq!(always.plan(1), Some(true), "tests walk all every time");
    }

    /// An upload the worker staged holds a reference to its texture until the
    /// submission that publishes it is done with it (n51-hw: the upload named
    /// the texture by address only, and a later `Release` went through freed
    /// memory).
    #[test]
    fn a_staged_upload_holds_its_texture() {
        let Some(_host) = crate::host::host() else {
            return;
        };
        if !crate::needs_metal("a staged texture upload: unconfirmed on the software adapter") {
            return;
        }
        let worker = EnableForTest::new();
        let null = std::ptr::null();
        let heap_iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        let pool = crate::watch::tests::pool(1);
        // SAFETY: a dedicated pool page.
        unsafe { std::ptr::write_bytes(pool as *mut u8, 0x44, 64 * 1024) };
        let placed_res = [3u32, 0, 0, 0, 4, 0, 1, 1 | (1 << 16), 28, 1, 0, 0x100, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[5]) = (28, 4, 0x1688, 1);
        (desc[10], desc[11]) = (pool as u32, (pool as u64 >> 32) as u32);
        let heap_desc: [u32; 8] = [0, 16, 1, 0, 0, 0, 0, 0];
        let mut heap_object = null;
        assert_eq!(
            crate::descriptor::create_heap(
                null,
                heap_desc.as_ptr().cast(),
                &heap_iid,
                &mut heap_object
            ),
            0
        );
        let heap = crate::descriptor::heap(heap_object);
        // The worker only stages heaps whose host view already exists.
        heap.host().expect("host view heap");
        crate::descriptor::create_placed_srv(null, &placed_res, &desc, heap.start);
        worker.step_heap(heap);
        assert!(has_ready(), "the worker staged the texture");
        let texture = crate::resource::texture_at(pool as u64, &placed_res).expect("texture");
        let with_upload = crate::object::refs(texture);
        drop(take_ready());
        assert_eq!(
            crate::object::refs(texture),
            with_upload - 1,
            "the staged upload held a reference to the texture, given back with it"
        );
        // A registered heap can be held; one that is not registered (a heap
        // being destroyed unregisters before its memory goes) cannot.
        let before = crate::object::refs(heap_object);
        let held = HeldHeap::new(heap).expect("a live shader-visible heap");
        assert_eq!(crate::object::refs(heap_object), before + 1);
        drop(held);
        assert_eq!(crate::object::refs(heap_object), before);
        let hidden_desc: [u32; 8] = [0, 16, 0, 0, 0, 0, 0, 0];
        let mut hidden = null;
        assert_eq!(
            crate::descriptor::create_heap(
                null,
                hidden_desc.as_ptr().cast(),
                &heap_iid,
                &mut hidden
            ),
            0
        );
        assert!(
            HeldHeap::new(crate::descriptor::heap(hidden)).is_none(),
            "an unregistered heap is skipped"
        );
        // Holding what is no live texture takes nothing and releases nothing.
        let before = crate::object::refs(hidden);
        assert!(crate::resource::hold(hidden).is_none());
        assert_eq!(crate::object::refs(hidden), before);
        crate::object::release_ref(hidden);
        crate::object::release_ref(heap_object);
        crate::watch::tests::free(pool);
    }

    /// Urgent preemption hands `PASS` from a busy worker loop to the urgent
    /// caller promptly without deadlock.
    #[test]
    fn urgent_preempts_worker_without_deadlock() {
        let stop = Arc::new(AtomicBool::new(false));
        let yields = Arc::new(AtomicU32::new(0));
        let stop_w = stop.clone();
        let yields_w = yields.clone();
        let handle = std::thread::spawn(move || {
            while !stop_w.load(Relaxed) {
                {
                    let _pass = lock(&PASS);
                    for _ in 0..500 {
                        if make_way() {
                            yields_w.fetch_add(1, Relaxed);
                            break;
                        }
                        std::thread::sleep(Duration::from_micros(50));
                    }
                }
                while make_way() {
                    std::thread::yield_now();
                }
            }
        });
        // Give the worker a moment to enter `PASS`.
        std::thread::sleep(Duration::from_millis(5));
        for _ in 0..8 {
            let started = Instant::now();
            let _guard = urgent();
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "urgent() took too long to preempt worker"
            );
            drop(_guard);
            std::thread::sleep(Duration::from_millis(2));
        }
        stop.store(true, Relaxed);
        handle.join().unwrap();
        assert!(
            yields.load(Relaxed) > 0,
            "worker should have observed make_way()"
        );
    }

    /// Worker staging chunks are isolated from `crate::texture::recycle`:
    /// recycling the synchronous pools never resets or drops a worker chunk
    /// held by an active `ReadyDrain`, and returning chunks shrinks back after
    /// `recent::WINDOW`.
    #[test]
    fn worker_staging_leases_isolated_from_recycle() {
        let Some(_host) = crate::host::host() else {
            return;
        };
        let chunk = take_worker_chunk().expect("worker chunk");
        let raw = windows::core::Interface::as_raw(&chunk.0) as usize;
        // Rewinding the synchronous pools must not affect `WORKER_STAGING`.
        crate::texture::recycle();
        {
            let pool = lock(&WORKER_STAGING);
            assert!(
                !pool
                    .free_chunks
                    .iter()
                    .any(|(b, _)| windows::core::Interface::as_raw(b) as usize == raw),
                "checked-out worker chunk must stay exclusively owned across texture::recycle()"
            );
        }
        return_staging(vec![chunk], Vec::new());
        {
            let pool = lock(&WORKER_STAGING);
            assert!(
                pool.free_chunks
                    .iter()
                    .any(|(b, _)| windows::core::Interface::as_raw(b) as usize == raw),
                "returned worker chunk should be available for reuse"
            );
        }
    }
}
