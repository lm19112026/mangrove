//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap;
//! overlap them with per-submission fences once more than clears run.

mod calls;
mod clamp_groups;
mod clamp_named;
mod descriptors;
#[cfg(test)]
mod direct_copy_tests;
#[cfg(test)]
mod direct_tests;
mod flight;
pub(crate) mod gpu_copies;
mod held;
mod known;
mod pipelines;
#[cfg(test)]
mod present_probe;
pub(crate) mod same_copy;
#[cfg(test)]
mod title_copy_tests;
#[cfg(test)]
pub(crate) use flight::{Gate, ModeGuard};
pub(crate) use flight::{
    async_submit_enabled, flight_hang_state, flight1_enabled, late_fence_enabled, probe_marked,
    split, wait_until_head_drained,
};
pub(crate) use gpu_copies::gpu_title_copies;

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::backend::{
    BackendKind, BufferState, ClearRect, HostBackend, HostCommands, HostCompute, HostExecution,
    HostGpu, HostGraphics, HostGraphicsBindings, HostMemory, HostPresent, HostRect,
    HostRenderTargets, HostTextures, IndexBufferView, TextureBox, TextureCopyLocation,
    TextureState, TitleBuffer, VertexBufferView, Viewport,
};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_12_0, D3D_PRIMITIVE_TOPOLOGY};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

/// Maximum number of host GPU submissions that may be in flight simultaneously
/// (`MANGROVE_MAX_FLIGHTS`, clamped to `2..=MAX_FLIGHTS_CAP`).
pub(crate) const MAX_FLIGHTS_CAP: usize = 32;

/// A console state as a host texture state: PC bits only (not the console's
/// own, compression hints from bit 25 up, which the host rejects), and none
/// of the buffer-only ones the console allows on textures (vertex, constant
/// and index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    state & 0x01ff_ffff & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

thread_local! {
    /// The thread holds the submission lock ([`HostGpu::execute`] or
    /// [`HostGpu::quiet`]).
    static HOLDS_SUBMISSIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The thread holds the submission lock while this lives.
struct Holding(bool);

impl Holding {
    fn enter() -> Self {
        Holding(HOLDS_SUBMISSIONS.with(|h| h.replace(true)))
    }
}

impl Drop for Holding {
    fn drop(&mut self) {
        HOLDS_SUBMISSIONS.with(|h| h.set(self.0));
    }
}

#[cfg(test)]
static TEST_ASYNC_COMPUTE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether title compute queues (`kind == 2`) are routed to a dedicated
/// second host command queue (`MANGROVE_ASYNC_COMPUTE=1`, off by default).
pub(crate) fn async_compute_enabled() -> bool {
    #[cfg(test)]
    match TEST_ASYNC_COMPUTE.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::switch::value_is_on(std::env::var_os("MANGROVE_ASYNC_COMPUTE").as_deref())
    })
}

#[cfg(test)]
pub(crate) fn with_async_compute<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_ASYNC_COMPUTE.store(self.0, Ordering::Release);
        }
    }
    let prev = TEST_ASYNC_COMPUTE.swap(if on { 2 } else { 1 }, Ordering::AcqRel);
    let _restore = Restore(prev);
    f()
}

#[cfg(test)]
static TEST_ASYNC_COMPUTE_DIRECT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether `MANGROVE_ASYNC_COMPUTE=1` sends a piece of the title's compute
/// queues to the second host queue under direct title memory too (D7 step 1,
/// `MANGROVE_ASYNC_COMPUTE_DIRECT=1`, off by default): the exclusion came
/// from the arena's changes being made on the host queue, but
/// [`crate::direct::launching`] takes the queue, the batch waits on the host
/// fence's value (`apply`), and the ordering between the two queues comes
/// from the title's own fences (Signal/Wait), as on D3D12. The flight then
/// flies whole on the second host queue with its own fence; the flight cut
/// (`host::flight::split`, `MANGROVE_ASYNC_QUEUE=1`) stays for the mixed
/// pieces, which such a piece never is.
pub(crate) fn async_compute_direct() -> bool {
    #[cfg(test)]
    match TEST_ASYNC_COMPUTE_DIRECT.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::switch::value_is_on(std::env::var_os("MANGROVE_ASYNC_COMPUTE_DIRECT").as_deref())
    })
}

#[cfg(test)]
pub(crate) fn with_async_compute_direct<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_ASYNC_COMPUTE_DIRECT.store(self.0, Ordering::Release);
        }
    }
    let prev = TEST_ASYNC_COMPUTE_DIRECT.swap(if on { 2 } else { 1 }, Ordering::AcqRel);
    let _restore = Restore(prev);
    f()
}

/// Submissions held off ([`HostGpu::quiet`]).
pub(crate) struct Quiet<'a> {
    holding: Option<Holding>,
    held: Option<std::sync::MutexGuard<'a, u64>>,
    landed: bool,
}

impl Drop for Quiet<'_> {
    fn drop(&mut self) {
        // Drop in strict order: thread-local flag, then submission lock, and
        // only after releasing `submitted` notify held queues if a flight landed.
        self.holding.take();
        self.held.take();
        if self.landed {
            crate::queue::on_flight_landed();
        }
    }
}

/// Prepared submission artifacts owned between `prepare_submission` and
/// `finish_post_gpu`.
struct PreparedSubmission {
    lists: Vec<Option<ID3D12CommandList>>,
    /// Where each run's lists start in `lists` (`flight::split`).
    firsts: Vec<usize>,
    native_boundaries: Vec<usize>,
    batch: Batch,
    heaps: Vec<std::sync::Arc<crate::bindless::Viewed>>,
    uploads: Option<crate::bindless::Uploads>,
    started: std::time::Instant,
    prepared: std::time::Instant,
    /// Of the preparing, the wait for the flight before to land at a
    /// settle (`MANGROVE_SPEC_PREP=1`; none otherwise).
    landing_wait: std::time::Duration,
    #[cfg(feature = "diagnostics")]
    traced: bool,
}

pub(crate) struct Host {
    backend: BackendKind,
    pub(crate) device: ID3D12Device,
    /// The direct queue; a new one replaces it when it stops running work
    /// ([`Host::lost`]).
    queue: Mutex<ID3D12CommandQueue>,
    /// Optional second command queue for title compute queues
    /// (`MANGROVE_ASYNC_COMPUTE=1`), backed by its own `ID3D12Fence` so compute
    /// work overlaps Direct work on Apple Silicon.
    async_queue: OnceLock<Option<ID3D12CommandQueue>>,
    async_fence: OnceLock<Option<ID3D12Fence>>,
    async_submitted: std::sync::atomic::AtomicU64,
    pub(crate) depth_bounds_supported: bool,
    enhanced_barriers_supported: bool,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    /// Per-flight-slot end-of-submission marks (`MANGROVE_PREP_AHEAD` /
    /// `MANGROVE_MAX_FLIGHTS` keep up to `MAX_FLIGHTS_CAP` submissions in flight
    /// without arming one mark while another is still executing on the GPU).
    marks: [OnceLock<Option<Mark>>; MAX_FLIGHTS_CAP],
    /// Extra marks for native calls before the final call of a split submission.
    split_marks: Mutex<Option<Vec<Mark>>>,
    /// Reusable global UAV barrier lists inserted between coalesced queue pieces
    /// (one pool per flight slot so `MANGROVE_PREP_AHEAD` / `MANGROVE_MAX_FLIGHTS`
    /// keeps each in-flight submission's barrier lists isolated).
    barrier_lists: [Mutex<Option<Vec<BarrierList>>>; MAX_FLIGHTS_CAP],
    event: HANDLE,
    /// Separate fence event waited on exclusively by `mangrove-flight` outside
    /// `Host::submitted`.
    flight_event: HANDLE,
    /// At-most-one active GPU flight and title fence signals queued behind it.
    flight: Mutex<flight::FlightState>,
    /// Wakes `mangrove-flight` whenever a new flight is launched.
    flight_wake: Condvar,
    rtvs: ID3D12DescriptorHeap,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    dsvs: ID3D12DescriptorHeap,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// A ring of CPU-only views, for the CPU handles of unordered access
    /// clears, used as `rtvs`.
    cpu_views: ID3D12DescriptorHeap,
    cpu_view_size: u32,
    next_cpu_view: AtomicU32,
    /// With `MANGROVE_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Presentation>,
    /// Zero-filled 64 KiB read fallback for null or unmapped direct root CBVs/SRVs.
    zero_root_read: OnceLock<Option<(ID3D12Resource, u64)>>,
    /// Isolated 64 KiB write sink for null or unmapped direct root UAVs.
    sink_root_uav: OnceLock<Option<(ID3D12Resource, u64)>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on, and the mark's mapped
// buffers only used, under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// What shows that a submission ran: a list run last in every submission,
/// which copies the submission's number from upload memory into read-back
/// memory. Under D3DMetal, macOS ends a command buffer when the GPU locks up
/// on it (`kIOGPUCommandBufferCallbackErrorHang`: about 50 ms into a draw
/// whose every pixel runs long) or takes a page fault in it ("MMU
/// interrupt" in the gpuEvent report, #178), and after some
/// of those the queue ignores everything submitted to it, presents included
/// (`kIOGPUCommandBufferCallbackErrorSubmissionsIgnored`), while its fence
/// still completes and the device is not removed (#50). A
/// list after the ended one in the same submission does not run either.
/// `WriteBufferImmediate` writes nothing under D3DMetal 4.0 beta 3, so this
/// is a copy.
struct Mark {
    list: ID3D12GraphicsCommandList,
    _allocator: ID3D12CommandAllocator,
    _buffers: [ID3D12Resource; 2],
    /// The number the list copies (upload memory).
    number: *mut u64,
    /// Where it lands (read-back memory).
    seen: *const u64,
}

impl Mark {
    fn new(host: &Host) -> windows::core::Result<Mark> {
        let (number, numbers) = host
            .mapped_buffer(8, false)
            .ok_or_else(windows::core::Error::empty)?;
        let (seen, seen_at) = host
            .mapped_buffer(8, true)
            .ok_or_else(windows::core::Error::empty)?;
        // SAFETY: plain object creation, and a copy between our buffers,
        // which stay in their states (copy source, copy destination).
        unsafe {
            let allocator: ID3D12CommandAllocator = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = host.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            list.CopyBufferRegion(&seen, 0, &number, 0, 8);
            list.Close()?;
            name(&list, || "submission mark".into());
            Ok(Mark {
                list,
                _allocator: allocator,
                _buffers: [number, seen],
                number: numbers.cast(),
                seen: seen_at.cast_const().cast(),
            })
        }
    }

    /// Sets the number the next run of the list copies. Under the
    /// submission lock, once the last submission has finished.
    fn arm(&self, value: u64) {
        // SAFETY: our mapped upload buffer, which no submission reads now.
        unsafe { self.number.write_volatile(value) }
    }

    /// Whether the last run of the list copied `value`.
    fn saw(&self, value: u64) -> bool {
        // SAFETY: our mapped read-back buffer.
        unsafe { self.seen.read_volatile() == value }
    }

    fn list(&self) -> Option<ID3D12CommandList> {
        self.list.cast().ok()
    }
}

/// A closed command list holding a single global UAV barrier, inserted between
/// coalesced queue pieces that crossed a bottom-of-pipe wait or fence boundary
/// so GPU writes in the producer are visible to the consumer.
struct BarrierList {
    list: ID3D12GraphicsCommandList,
    _allocator: ID3D12CommandAllocator,
}

impl BarrierList {
    fn new(host: &Host) -> windows::core::Result<Self> {
        // SAFETY: plain D3D12 object creation with a single global UAV barrier.
        unsafe {
            let allocator: ID3D12CommandAllocator = host
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = host.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            list.ResourceBarrier(&[uav_barrier()]);
            list.Close()?;
            name(&list, || "coalesced piece UAV barrier".into());
            Ok(Self {
                list,
                _allocator: allocator,
            })
        }
    }

    fn list(&self) -> Option<ID3D12CommandList> {
        self.list.cast().ok()
    }
}

/// Submissions that did not run to their mark, and queues made since to
/// replace one that stopped running work.
static LOST: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Lanes that gave up waiting for a 64-bit atomic's lock, over the run
/// (`crate::shadow::take_gave_up`).
static GAVE_UP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws recorded after compute work in the same host list since the last
/// frame-rate line ([`HostList::note_work`]): the render passes compute
/// splits.
static WORK_SWITCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`WORK_SWITCHES`] since the last call.
pub(crate) fn take_work_switches() -> u64 {
    WORK_SWITCHES.swap(0, Ordering::Relaxed)
}

/// Host lists whose indirect executions spent more than half of their
/// budget ([`crate::indirect::BUDGET`]) since the last frame-rate line, and
/// the most one spent. No record costs more than half, so a list that spent
/// half or less emptied none for the budget; one past half may have.
static BUDGET_SPENT: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`BUDGET_SPENT`] since the last call: lists past half, the most spent.
pub(crate) fn take_budget_spent() -> [u64; 2] {
    BUDGET_SPENT
        .each_ref()
        .map(|n| n.swap(0, Ordering::Relaxed))
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Of the preparing's copies (`PREPARING[0..2]`): title copies between
/// buffers (count, microseconds, bytes), then fills of upload memory from
/// title memory (the same), since the last frame-rate line. The rest of
/// those copies are refreshes of host copies.
static COPY_KINDS: [std::sync::atomic::AtomicU64; 6] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Of the preparing's list steps (`HostList::run_deferred`), since the last
/// frame-rate line, by [`STEP_NAMES`]: how many ran, and their nanoseconds
/// (each step timed alone, with refreshes, slots and snapshot table checks
/// timed one in [`SAMPLE_EVERY`] and scaled up from those samples).
static STEPS: [std::sync::atomic::AtomicU64; 2 * STEP_NAMES.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2 * STEP_NAMES.len()];

/// One refresh, slot, GPU-write, texture, or snapshot table check in this many
/// is timed (two clock reads each; a world frame has ~80,000 list steps).
const SAMPLE_EVERY: u64 = 64;

const STEP_NAMES: [&str; 9] = [
    "title copies and fills",
    "refreshes asked",
    "table slots",
    "host work",
    "shader writes declared (snapshots, the refreshes they flush)",
    "table textures",
    "heap scans (bindless)",
    "page tables (title memory)",
    "snapshot table checks",
];

/// Whether list-step kind `kind` is one of the high-volume sampled ones.
fn sampled(kind: usize) -> bool {
    matches!(kind, 1 | 2 | 4 | 5 | 8)
}

thread_local! {
    /// Thread-local per-kind step sequence counters so 1-in-[`SAMPLE_EVERY`]
    /// sampling stays uniform across short command lists without atomic traffic.
    static STEP_SEQ: std::cell::Cell<[u64; STEP_NAMES.len()]> = const { std::cell::Cell::new([0; STEP_NAMES.len()]) };
}

/// Stack-local list-step counters flushed into [`STEPS`] once per command list,
/// replacing ~80,000 per-step atomic `fetch_add`s per frame with <= 18 per list.
struct StepStats {
    counts: [u64; STEP_NAMES.len()],
    ns: [u64; STEP_NAMES.len()],
    seq: [u64; STEP_NAMES.len()],
}

impl StepStats {
    fn new() -> Self {
        Self {
            counts: [0; STEP_NAMES.len()],
            ns: [0; STEP_NAMES.len()],
            seq: STEP_SEQ.with(std::cell::Cell::get),
        }
    }

    #[inline]
    fn start(&mut self, kind: usize) -> StepTimer<'_> {
        let seq = self.seq[kind];
        self.seq[kind] = seq.wrapping_add(1);
        let timed = !sampled(kind) || seq.is_multiple_of(SAMPLE_EVERY);
        StepTimer {
            stats: self,
            kind,
            started: timed.then(std::time::Instant::now),
        }
    }
}

impl Drop for StepStats {
    fn drop(&mut self) {
        STEP_SEQ.with(|s| s.set(self.seq));
        let kinds = STEP_NAMES.len();
        for k in 0..kinds {
            if self.counts[k] != 0 {
                STEPS[k].fetch_add(self.counts[k], Ordering::Relaxed);
            }
            if self.ns[k] != 0 {
                STEPS[kinds + k].fetch_add(self.ns[k], Ordering::Relaxed);
            }
        }
    }
}

/// Notes one list step into a stack-local [`StepStats`] when dropped (each arm
/// of `run_steps` ends its own way).
struct StepTimer<'a> {
    stats: &'a mut StepStats,
    kind: usize,
    started: Option<std::time::Instant>,
}

impl Drop for StepTimer<'_> {
    #[inline]
    fn drop(&mut self) {
        self.stats.counts[self.kind] += 1;
        if let Some(started) = self.started {
            let ns = started.elapsed().as_nanos() as u64;
            let ns = if sampled(self.kind) {
                ns * SAMPLE_EVERY
            } else {
                ns
            };
            self.stats.ns[self.kind] += ns;
        }
    }
}

/// Of the preparing, by phase ([`Phase`]), in nanoseconds since the last
/// frame-rate line: where a submission's CPU time goes, so a frame report
/// says which part to make faster. Read with [`take_phases`].
static PREP_PHASES: [std::sync::atomic::AtomicU64; PHASE_NAMES.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; PHASE_NAMES.len()];

/// The phases of [`Host::prepare_submission`], in the order they run.
#[derive(Clone, Copy)]
enum Phase {
    /// Host textures given up, unordered views made again.
    Evicting,
    /// `descriptor::sync_heaps`: what the title wrote into its heaps.
    HeapSync,
    /// Spare lists trimmed, textures and heaps brought up (`bindless::uploads`).
    Uploads,
    /// The lists' deferred steps (`HostList::run_deferred`): title copies,
    /// the refreshes they flush, heap and page-table scans, host work.
    ListSteps,
    /// The lists' preludes (state moves, hoisted clamps).
    Preludes,
    /// The refreshes still pending once every list's steps ran.
    Refreshes,
    /// Waiting for a flight to land first (`MANGROVE_PREP_AHEAD=1`).
    LandingEarly,
    /// Everything else: barrier lists, bookkeeping, the hang note.
    Other,
}

const PHASE_NAMES: [&str; 8] = [
    "evicting",
    "heap views synced",
    "uploads",
    "list steps",
    "preludes",
    "refreshes",
    "landing early",
    "other",
];

/// Adds each phase's time to [`PREP_PHASES`] as the next one starts.
struct PhaseClock(std::time::Instant);

impl PhaseClock {
    /// Counts the time since the last lap as `phase`'s.
    fn lap(&mut self, phase: Phase) {
        let now = std::time::Instant::now();
        let ns = (now - self.0).as_nanos() as u64;
        PREP_PHASES[phase as usize].fetch_add(ns, Ordering::Relaxed);
        crate::slow_frames::add_phase(phase as usize, ns);
        self.0 = now;
    }
}

/// Adds to `PREPARING[i]`, and to the frame's own count with
/// `MANGROVE_SLOW_FRAMES` (`crate::slow_frames`).
pub(crate) fn note_preparing(i: usize, v: u64) {
    PREPARING[i].fetch_add(v, Ordering::Relaxed);
    crate::slow_frames::add_preparing(i, v);
}

/// The phase names [`crate::slow_frames`] logs by.
pub(crate) const SLOW_PHASE_NAMES: [&str; crate::slow_frames::PHASES] = PHASE_NAMES;

/// The phases' microseconds since the last call, by [`PHASE_NAMES`]
/// (counted in nanoseconds: a phase between two lists is often less than one).
fn take_phases() -> [u64; PHASE_NAMES.len()] {
    PREP_PHASES
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) / 1000)
}

/// `(MANGROVE_INPLACE_MARKED_ONLY, MANGROVE_INPLACE_MARKED_WIDENED)` from
/// their values: both off when unset; `MANGROVE_INPLACE_MARKED_WIDENED=1`
/// turns the first on too unless it is set (`0` keeps it off, and then the
/// second does nothing).
fn marked_in_place_switches(
    only: Option<&std::ffi::OsStr>,
    widened: Option<&std::ffi::OsStr>,
) -> (bool, bool) {
    let widened = crate::switch::value_is_on(widened);
    let only = match only {
        Some(_) => crate::switch::value_is_on(only),
        None => widened,
    };
    (only, widened && only)
}

/// [`marked_in_place_switches`] from the environment, read once.
fn marked_in_place() -> (bool, bool) {
    static ON: OnceLock<(bool, bool)> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = marked_in_place_switches(
            std::env::var_os("MANGROVE_INPLACE_MARKED_ONLY").as_deref(),
            std::env::var_os("MANGROVE_INPLACE_MARKED_WIDENED").as_deref(),
        );
        match on {
            (true, true) => tracing::info!(
                "shaders' writes declared over in-place memory are left to the pages they marked, over copies with widened views too (MANGROVE_INPLACE_MARKED_WIDENED=1)"
            ),
            (true, false) => tracing::info!(
                "shaders' writes declared over in-place memory are left to the pages they marked (MANGROVE_INPLACE_MARKED_ONLY=1)"
            ),
            _ => {}
        }
        on
    })
}

/// [`marked_in_place`], for tests.
#[cfg(test)]
pub(crate) fn marked_in_place_for_test() -> (bool, bool) {
    marked_in_place()
}

/// Whether shaders' writes declared over in-place title memory mark the
/// trackers over the range (textures' staging, other copies of its pages)
/// changed only over the pages shaders marked, where every declaration of
/// the range in the submission was marked (`MANGROVE_INPLACE_MARKED_ONLY=1`,
/// off by default).
fn marked_in_place_only() -> bool {
    marked_in_place().0
}

/// Whether in-place ranges over a copy with widened views are left to their
/// marks too (`MANGROVE_INPLACE_MARKED_WIDENED=1`, off by default; it turns
/// [`marked_in_place_only`] on unless that is set): the marked copy-back
/// refreshes the widened views over the marked pages
/// ([`crate::shadow::Shadow::copy_back_marked`]).
fn marked_in_place_widened() -> bool {
    marked_in_place().1
}

/// Why shaders' writes declared over in-place memory mark the whole range at
/// the landing instead of only the pages they marked ([`whole_why`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Whole {
    /// `MANGROVE_INPLACE_MARKED_ONLY` is off.
    NoMarks = 0,
    /// A declaration of the range was not marked (a host clear, a root view
    /// with no heap view, a title copy on the GPU).
    Unmarked = 1,
    /// Withheld (shaders that read title memory with no copy missed).
    Withheld = 2,
    /// The copy has widened views (`MANGROVE_INPLACE_MARKED_WIDENED=1` leaves
    /// those to their marks).
    Widened = 3,
}

const WHOLE_NAMES: [&str; 4] = [
    "switch off",
    "a declaration not marked",
    "withheld",
    "widened views over the copy",
];

/// For a declared range over in-place memory: `None` when it is left to the
/// pages shaders marked, else why it is marked whole. `marks_on`:
/// `MANGROVE_INPLACE_MARKED_ONLY` is on; `marked`: every declaration of the
/// range was marked; `goes_back`: it is not withheld; `widened`: the copy
/// has widened views; `widened_ok`: `MANGROVE_INPLACE_MARKED_WIDENED=1`.
pub(crate) fn whole_why(
    marks_on: bool,
    marked: bool,
    goes_back: bool,
    widened: bool,
    widened_ok: bool,
) -> Option<Whole> {
    if !marks_on {
        Some(Whole::NoMarks)
    } else if !marked {
        Some(Whole::Unmarked)
    } else if !goes_back {
        Some(Whole::Withheld)
    } else if widened && !widened_ok {
        Some(Whole::Widened)
    } else {
        None
    }
}

#[cfg(test)]
#[test]
fn declared_in_place_ranges_go_to_their_marks_unless_something_says_whole() {
    // marks on, every declaration marked, goes back, widened, widened ok
    assert_eq!(
        whole_why(false, true, true, false, false),
        Some(Whole::NoMarks)
    );
    assert_eq!(
        whole_why(true, false, true, false, true),
        Some(Whole::Unmarked)
    );
    assert_eq!(
        whole_why(true, true, false, false, true),
        Some(Whole::Withheld)
    );
    assert_eq!(
        whole_why(true, true, true, true, false),
        Some(Whole::Widened)
    );
    assert_eq!(
        whole_why(true, true, true, true, true),
        None,
        "MANGROVE_INPLACE_MARKED_WIDENED=1"
    );
    assert_eq!(whole_why(true, true, true, false, false), None);
}

#[cfg(test)]
#[test]
fn the_marked_in_place_switches_are_off_unless_set() {
    use std::ffi::OsStr;
    let s = |v: &'static str| Some(OsStr::new(v));
    assert_eq!(marked_in_place_switches(None, None), (false, false));
    assert_eq!(marked_in_place_switches(s("1"), None), (true, false));
    assert_eq!(marked_in_place_switches(s("0"), None), (false, false));
    assert_eq!(
        marked_in_place_switches(None, s("1")),
        (true, true),
        "widened turns marked-only on"
    );
    assert_eq!(marked_in_place_switches(s("1"), s("1")), (true, true));
    assert_eq!(
        marked_in_place_switches(s("0"), s("1")),
        (false, false),
        "marked-only off wins"
    );
    assert_eq!(marked_in_place_switches(s("1"), s("0")), (true, false));
}

/// Declared in-place ranges since the last report: bytes left to their
/// marks, bytes marked whole by [`Whole`], and the ranges marked whole
/// (address, length) with their landings and why.
static IN_PLACE_LEFT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static IN_PLACE_WHOLE: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];
type WholeRanges = std::collections::BTreeMap<(usize, usize), (u64, u8)>;
static IN_PLACE_WHOLE_RANGES: Mutex<WholeRanges> = Mutex::new(std::collections::BTreeMap::new());

fn note_in_place_whole(why: Whole, address: usize, len: usize) {
    IN_PLACE_WHOLE[why as usize].fetch_add(len as u64, Ordering::Relaxed);
    let mut ranges = IN_PLACE_WHOLE_RANGES
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if ranges.len() < 4096 || ranges.contains_key(&(address, len)) {
        let e = ranges.entry((address, len)).or_insert((0, why as u8));
        e.0 += 1;
        e.1 = why as u8;
    }
}

/// The frame report's line on shaders' writes declared over in-place
/// memory, per frame over `frames` frames: MB left to their marks, MB
/// marked whole by why, and the largest ranges marked whole.
pub(crate) fn log_in_place_whole(frames: f64) {
    let left = IN_PLACE_LEFT.swap(0, Ordering::Relaxed);
    let bytes = IN_PLACE_WHOLE
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed));
    let ranges = std::mem::take(
        &mut *IN_PLACE_WHOLE_RANGES
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    );
    if left == 0 && bytes.iter().all(|&b| b == 0) {
        return;
    }
    let mut largest: Vec<((usize, usize), (u64, u8))> = ranges.into_iter().collect();
    largest.sort_by_key(|&((_, len), (n, _))| std::cmp::Reverse(len as u64 * n));
    let largest: Vec<String> = largest
        .iter()
        .take(6)
        .map(|&((at, len), (n, why))| {
            format!(
                "{at:#x}+{:.1} MB {:.1}x ({})",
                len as f64 / 1e6,
                n as f64 / frames,
                WHOLE_NAMES[usize::from(why)]
            )
        })
        .collect();
    let parts: Vec<String> = WHOLE_NAMES
        .iter()
        .zip(bytes)
        .map(|(name, b)| format!("{name} {:.1}", b as f64 / 1e6 / frames))
        .collect();
    tracing::info!(
        "shaders' writes declared over in-place memory per frame: {:.1} MB left to the pages they marked; \
         MB marked whole at the landing by why: {} (MANGROVE_INPLACE_MARKED_ONLY {}, MANGROVE_INPLACE_MARKED_WIDENED {}); largest: {}",
        left as f64 / 1e6 / frames,
        parts.join(", "),
        if marked_in_place_only() { "on" } else { "off" },
        if marked_in_place_widened() {
            "on"
        } else {
            "off"
        },
        largest.join(", ")
    );
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`MANGROVE_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            crate::bench::mark_device_removed();
            text.push_str(&format!("; device removed: {e}"));
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => {
                text.push_str("; a diagnostics build with MANGROVE_D3D12_DEBUG=1 names the command")
            }
            None => {}
        }
    }
    tracing::error!("{text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    static HOST: OnceLock<Option<Host>> = OnceLock::new();
    HOST.get_or_init(|| match create() {
        Ok(host) => {
            // The loading status in the window's caption, from now on.
            crate::caption::start(title_window);
            // The memory minute's sampler (`MANGROVE_MEMORY_CSV`), from now on.
            crate::memline::start();
            Some(host)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

fn create() -> windows::core::Result<Host> {
    let requested = BackendKind::from_env();
    let backend = match requested {
        BackendKind::D3D12 => BackendKind::D3D12,
        BackendKind::Metal => {
            tracing::warn!(
                env = BackendKind::ENV,
                requested = requested.as_str(),
                active = BackendKind::D3D12.as_str(),
                "Metal backend is not wired yet; falling back to D3D12"
            );
            BackendKind::D3D12
        }
    };
    tracing::info!(backend = backend.as_str(), "selected host GPU backend");
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("MANGROVE_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`MANGROVE_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("MANGROVE_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_on() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("MANGROVE_D3D12_WARP") {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        // The frame recorder (`MANGROVE_RECORD`, docs/replay.md), before
        // anything is made with the device: it sees what the device makes.
        crate::replay::record::from_env(&device);
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
        let depth_bounds_supported = device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS2,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
            .is_ok()
            && options.DepthBoundsTestSupported.as_bool()
            // D3DMetal reports the test and does not apply it (Metal has
            // none): bounds that should reject a draw leave it whole, as when
            // the host has no test, and the plain pipeline states are safer.
            && !crate::under_wine();
        let mut options12 = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        let enhanced_barriers_supported = device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut options12).cast(),
                size_of_val(&options12) as u32,
            )
            .is_ok()
            && options12.EnhancedBarriersSupported.as_bool();
        tracing::info!(
            enhanced_barriers = enhanced_barriers_supported,
            "host enhanced barriers"
        );
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let flight_event = CreateEventW(None, false, false, None)?;
        let rtvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let cpu_views: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })?;
        let cpu_view_size =
            device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        tracing::info!("host D3D12 device ready");
        crate::ambient::announce();
        crate::ray_skip::announce();
        // The console fuses its multiply-adds (`v_fma_f32`, `v_fmac_f32`,
        // `v_fma_mix*`); the lowering's DXIL `FMad` is fused only where the
        // host chooses (the RX 6700 XT does, WARP does not).
        match mangrove_shader::emit::host::Host::from_device(device.clone()).fuses_fmad() {
            Ok(true) => {}
            Ok(false) => tracing::warn!(
                "the host GPU does not fuse multiply-adds: results of the console's fused v_fma and v_fmac can differ in kind here"
            ),
            Err(e) => tracing::debug!(error = %e, "multiply-add fusing not checked"),
        }
        Ok(Host {
            backend,
            device,
            queue: Mutex::new(queue),
            async_queue: OnceLock::new(),
            async_fence: OnceLock::new(),
            async_submitted: std::sync::atomic::AtomicU64::new(0),
            depth_bounds_supported,
            enhanced_barriers_supported,
            fence,
            submitted: Mutex::new(0),
            marks: [const { OnceLock::new() }; MAX_FLIGHTS_CAP],
            split_marks: Mutex::new(Some(Vec::new())),
            barrier_lists: [const { Mutex::new(Some(Vec::new())) }; MAX_FLIGHTS_CAP],
            event,
            flight_event,
            flight: Mutex::new(flight::FlightState::default()),
            flight_wake: Condvar::new(),
            rtvs,
            rtv_size,
            dsvs,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            cpu_views,
            cpu_view_size,
            next_cpu_view: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(Presentation::default()),
            zero_root_read: OnceLock::new(),
            sink_root_uav: OnceLock::new(),
        })
    }
}

/// Process private commit and working set, in bytes.
pub(crate) fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.PagefileUsage as u64, c.WorkingSetSize as u64)
}

/// Whether the host D3D12 device has been removed.
pub(crate) fn device_removed() -> bool {
    // SAFETY: plain device query.
    host().is_some_and(|h| unsafe { h.device.GetDeviceRemovedReason() }.is_err())
}

/// The PCI vendor id of the host device's adapter (NVIDIA 0x10DE), 0 if it
/// cannot be told.
pub(crate) fn host_vendor() -> u32 {
    static VENDOR: OnceLock<u32> = OnceLock::new();
    *VENDOR.get_or_init(|| {
        let Some(host) = host() else { return 0 };
        // SAFETY: plain DXGI queries for the device's own adapter.
        let vendor = unsafe {
            let luid = host.device.GetAdapterLuid();
            CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
                .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(luid))
                .and_then(|a| a.GetDesc1())
                .map_or(0, |d| d.VendorId)
        };
        tracing::info!(vendor = format_args!("{vendor:#x}"), "host adapter vendor");
        vendor
    })
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

/// Diagnostics, `MANGROVE_GPU_TIMING`: GPU time per kind of command and
/// pipeline (ms, commands) and lists' wall time against the sum of their
/// commands' (ms), since the last frame-rate line.
#[cfg(feature = "diagnostics")]
type GpuTimes = (std::collections::HashMap<String, (f64, u64)>, f64, f64);
#[cfg(feature = "diagnostics")]
static GPU_TIMES: Mutex<Option<GpuTimes>> = Mutex::new(None);

/// Adds a timed list's commands (from [`HostList::slowest`]) to [`GPU_TIMES`],
/// by the command's kind and pipeline: its note before the first ` | `,
/// without counts and addresses.
#[cfg(feature = "diagnostics")]
fn gpu_times(wall: Duration, commands: &[(f64, String)]) {
    let mut times = GPU_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let (by, wall_ms, sum) = times.get_or_insert_with(Default::default);
    *wall_ms += wall.as_secs_f64() * 1e3;
    for (ms, note) in commands {
        // "draw 3x1 [mesh 1f.., pixel 2e..] | ...": the kind and the pipeline.
        let head = note.split(" | ").next().unwrap_or_default();
        let kind = head.split(' ').next().unwrap_or_default();
        let key = match head.find('[') {
            Some(at) => format!("{kind} {}", &head[at..]),
            None => kind.to_owned(),
        };
        let e = by.entry(key).or_default();
        (e.0, e.1) = (e.0 + ms, e.1 + 1);
        *sum += ms;
    }
}

/// Logs [`GPU_TIMES`] per frame over `frames` frames: the 25 costliest.
#[cfg(feature = "diagnostics")]
fn log_gpu_times(frames: f64) {
    let Some((by, wall, sum)) = GPU_TIMES.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    tracing::info!(
        "GPU timing: lists {:.1} ms/frame of wall time, their commands {:.1} ms/frame",
        wall / frames,
        sum / frames
    );
    let mut by: Vec<_> = by.into_iter().collect();
    by.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    for (key, (ms, n)) in by.iter().take(25) {
        tracing::info!(
            "  GPU {:.2} ms/frame in {:.1} commands/frame: {key}",
            ms / frames,
            *n as f64 / frames
        );
    }
}

pub(crate) fn video_memory_bytes() -> Option<[(u64, u64); 2]> {
    static ADAPTER: OnceLock<Option<IDXGIAdapter3>> = OnceLock::new();
    let adapter = ADAPTER
        .get_or_init(|| {
            let device = &host()?.device;
            // SAFETY: plain device and DXGI queries.
            unsafe {
                let luid = device.GetAdapterLuid();
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).ok()?;
                factory.EnumAdapterByLuid(luid).ok()
            }
        })
        .as_ref()?;
    let info = |group| {
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: a valid out pointer.
        unsafe { adapter.QueryVideoMemoryInfo(0, group, &mut info) }.ok()?;
        Some((info.CurrentUsage, info.Budget))
    };
    Some([
        info(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)?,
        info(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL)?,
    ])
}

/// Diagnostics: the host device's video memory use and budget, in MB, local
/// (on the card) and non-local (system memory the GPU reads), as the
/// system's memory manager sees them: use over budget makes it page
/// allocations at submissions.
pub(crate) fn video_memory() -> Option<[(f64, f64); 2]> {
    let [(lu, lb), (nu, nb)] = video_memory_bytes()?;
    Some([
        (lu as f64 / 1e6, lb as f64 / 1e6),
        (nu as f64 / 1e6, nb as f64 / 1e6),
    ])
}

/// Local adapter VRAM usage and budget in bytes, for benchmark telemetry.
pub(crate) fn bench_video_memory() -> Option<(u64, u64)> {
    Some(video_memory_bytes()?[0])
}

#[cfg(test)]
pub(crate) mod tests {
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
        use crate::shadow::{
            forget_read, forget_reads, take_reads_for, tests::mark_read, view_writes,
        };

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
                let words: [u32; 14] =
                    [3, 0, 0, 0, 128, 0, 128, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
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
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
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
        let note = std::ffi::CString::new(format!("{} (debug layer indirect)", list_name(list.id)))
            .unwrap();
        node.pCommandListDebugNameW = windows::core::PCWSTR::null();
        node.pCommandListDebugNameA = note.as_ptr().cast();
        assert!(
            list.is_node(&node),
            "found by its ANSI name with the layer's note"
        );
        let longer =
            std::ffi::CString::new(format!("{}0 (debug layer indirect)", list_name(list.id)))
                .unwrap();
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
}

/// Monotonic command-list mutation epoch shared across all [`HostList`]s so
/// resets and newly created lists never reuse an earlier epoch.
static NEXT_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_epoch() -> u64 {
    NEXT_EPOCH.fetch_add(1, Ordering::Relaxed)
}

type WidenedWrite = (std::sync::Arc<crate::shadow::Shadow>, usize, usize);

/// UAV writes and heap-writing draws in command-recording order.
enum WidenedEvent {
    Write(WidenedWrite),
    Heap(std::sync::Arc<crate::bindless::Viewed>),
}

/// The position of each heap's last event, by heap address (the events hold
/// the heaps, so no address is reused).
fn last_heap_events(events: &[WidenedEvent]) -> std::collections::HashMap<usize, usize> {
    events
        .iter()
        .enumerate()
        .filter_map(|(index, event)| match event {
            WidenedEvent::Heap(heap) => Some((std::sync::Arc::as_ptr(heap) as usize, index)),
            WidenedEvent::Write(_) => None,
        })
        .collect()
}

/// A list's widened events since its last barrier, and the writes taken
/// from them that no barrier widened yet (heap events expanded). Both are
/// emptied, not made again, from barrier to barrier and from one use of the
/// list to the next: a heap event expands to every UAV range of the heap,
/// tens of thousands in the world.
#[derive(Default)]
struct WidenedPending {
    events: Vec<WidenedEvent>,
    writes: Vec<WidenedWrite>,
}

/// Room for widened writes a list keeps when it closes at least, in writes
/// (24 bytes each), so that small lists never give theirs back.
const WIDENED_KEEP_MIN: usize = 1 << 12;

/// Empties a list's widened write buffer at its close, keeping the room for
/// its next use (the world's lists need about the same each frame) but not
/// more than twice what this use needed, `used`: a peak is not kept for
/// good.
fn empty_widened<T>(v: &mut Vec<T>, used: usize) {
    v.clear();
    let keep = used.max(WIDENED_KEEP_MIN).next_power_of_two();
    if v.capacity() > 2 * keep {
        v.shrink_to(keep);
    }
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    /// Its command allocator and when it was made: with [`allocator_trim`] a
    /// reset now and then takes a new one, and the old one, which keeps the
    /// most memory its list ever recorded into it, goes behind the
    /// submissions running then ([`retire`]).
    allocator: Mutex<(ID3D12CommandAllocator, std::time::Instant)>,
    pub(crate) list: ID3D12GraphicsCommandList,
    pub(crate) depth_bounds: Option<ID3D12GraphicsCommandList1>,
    /// Cached `ID3D12GraphicsCommandList7` for `list` when the host supports
    /// Enhanced Barriers (`D3D12_FEATURE_D3D12_OPTIONS12`), avoiding per-draw
    /// `QueryInterface`.
    pub(crate) list7: Option<ID3D12GraphicsCommandList7>,
    /// Cached `ID3D12GraphicsCommandList7` for `prelude.1` when Enhanced
    /// Barriers are supported. `None` with [`prelude_pool`]: a pooled prelude
    /// carries its own cast in the pool.
    pub(crate) prelude7: Option<ID3D12GraphicsCommandList7>,
    /// Monotonic epoch bumped whenever texture state, twin state, deferred
    /// dedup sets, or the list itself resets ([`HostList::changed_something`]).
    epoch: std::sync::atomic::AtomicU64,
    /// Monotonic epoch bumped only when deferred refresh/slot deduplication
    /// sets are cleared (`reset` or `defer_title_copy`).
    deferred_epoch: std::sync::atomic::AtomicU64,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset (`trim_scratch` gives up what a peak grew).
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// The host textures of the title textures the list asked for
    /// ([`HostList::host_copy`]).
    copies: Mutex<crate::list_copies::Copies>,
    /// Depth textures with a writable twin the list uses (`crate::twin`),
    /// by host copy: the side its first use needs and the side it leaves
    /// newer.
    twins: Mutex<std::collections::HashMap<usize, crate::twin::Use>>,
    /// A copy of ours replaced the list's compute root signature and
    /// pipeline: draws and dispatches set theirs again.
    rebind: std::sync::atomic::AtomicBool,
    /// Shadow ranges written through UAVs: the history late views may need,
    /// and ordered events written since the last barrier.
    widened_writes: Mutex<Vec<WidenedWrite>>,
    widened_pending: Mutex<WidenedPending>,
    /// Exact source shadows whose buffers widening commands read. Their COM
    /// objects alone do not keep an arena slice out of the reuse pool.
    widened_sources: Mutex<Vec<std::sync::Arc<crate::shadow::Shadow>>>,
    /// Widened buffers that have consumed every write recorded so far.
    widened_ready: Mutex<std::collections::HashSet<usize>>,
    /// Widened buffers this list has transitioned, by host address.
    widened_states: Mutex<std::collections::HashMap<usize, (ID3D12Resource, BufferState)>>,
    /// A list of ours (uploads), whose uses are no use of the title's
    /// (`crate::resource::evict`).
    ours: std::sync::atomic::AtomicBool,
    /// The draw or dispatch being recorded runs a program using title
    /// memory ([`HostList::writer_uses_memory`]).
    memory_writer: std::sync::atomic::AtomicBool,
    /// A marker group for the bound pipeline is open ([`markers`]).
    marked: std::sync::atomic::AtomicBool,
    /// The list that runs those transitions just before this one. Made with
    /// the list unless [`prelude_pool`]: with it, the preludes come from one
    /// shared pool ([`HostList::prelude`]) and this is `None`.
    prelude: Option<(
        Mutex<(ID3D12CommandAllocator, std::time::Instant)>,
        ID3D12GraphicsCommandList,
    )>,
    /// The pipelines the list binds, for reports of slow submissions: shared
    /// with the hang note ([`WAITING_ON`]), which names them only if the
    /// GPU hangs, so a submission takes the sets, not copies of the names.
    pipelines: Mutex<Pipelines>,
    /// Which list this is, for the name that tells it apart in device-removed
    /// data (see [`HostList::is_node`]).
    id: u64,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted. A buffer of
    /// its own, or — with [`budget_pack`] — a 256-byte slot of a shared one
    /// ([`Budget`]).
    budget: OnceLock<Option<Budget>>,
    /// What the last draw or dispatch recorded was ([`HostList::note_work`]):
    /// 0 nothing yet, 1 a draw, 2 compute.
    work: std::sync::atomic::AtomicU8,
    /// Clamped indirect arguments (`crate::indirect`), reused by each
    /// inline execution in turn in legacy sync mode; replaced by a bigger one
    /// when too small. With the census's count of it while it is the list's
    /// (`MANGROVE_MEM_CENSUS`).
    arguments: Mutex<Option<(ID3D12Resource, crate::mem_census::Live)>>,
    /// Bump-allocated disjoint 16-byte-aligned inline argument slices used in
    /// narrow clamp sync mode (`MANGROVE_CLAMP_SYNC=1`) so consecutive inline
    /// clamps have zero WAR hazard against earlier `ExecuteIndirect` calls.
    inline_arguments: Mutex<ArgumentArena>,
    /// Indirect clamps hoisted into `prelude`, their bump-allocated argument
    /// buffers, and the list's GPU-write hazard tracker.
    clamps: Mutex<HoistedClamps>,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: Mutex<Vec<Note>>,
    /// In a frame `crate::capture` lists: the textures the list renders to
    /// or writes, and the pipeline that first wrote each (diagnostics).
    #[cfg(feature = "diagnostics")]
    targets: Mutex<Vec<(usize, String)>>,
    /// With `MANGROVE_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// With `MANGROVE_GPU_TIMING_CUTS`: the one kind and pipeline of the
    /// list's draws or dispatches, once it has any (`crate::timing_cuts`).
    #[cfg(feature = "diagnostics")]
    timed: Mutex<Option<crate::timing_cuts::Timed>>,
}

// SAFETY: D3D12 objects are free-threaded; a host list is recorded by the
// title list's one recording thread, then run by one submission at a time
// (the queues hold it between, `crate::hold`).
unsafe impl Send for HostList {}
// SAFETY: as above.
unsafe impl Sync for HostList {}

/// A list's prelude: an allocator and a closed list (and its Enhanced
/// Barriers cast, when the host has them). Made with the list without
/// [`prelude_pool`]; from [`PRELUDE_POOL`] with it ([`take_prelude`]).
fn make_prelude(
    host: &Host,
) -> windows::core::Result<(
    ID3D12CommandAllocator,
    ID3D12GraphicsCommandList,
    Option<ID3D12GraphicsCommandList7>,
)> {
    // SAFETY: plain object creation.
    unsafe {
        let prelude_allocator: ID3D12CommandAllocator = host
            .device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let prelude: ID3D12GraphicsCommandList = host.device.CreateCommandList(
            0,
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            &prelude_allocator,
            None,
        )?;
        prelude.Close()?;
        PRELUDES_MADE.fetch_add(1, Ordering::Relaxed);
        let prelude7 = host
            .enhanced_barriers()
            .then(|| prelude.cast::<ID3D12GraphicsCommandList7>().ok())
            .flatten();
        Ok((prelude_allocator, prelude, prelude7))
    }
}

/// Whether host command allocators are taken anew now and then
/// (`MANGROVE_ALLOCATOR_TRIM=1`; off by default). A D3D12 command allocator
/// never gives back the memory of the most its list ever recorded into it: a
/// list that once took a loading frame's commands keeps that for the run,
/// and a list's preludes made for as long as it lived. With the switch a
/// list's reset (and a prelude's, before it records again: the only moments
/// its allocator holds nothing that runs) takes a new allocator when the one
/// it has is `MANGROVE_ALLOCATOR_TRIM_S` seconds old (30), and the old one
/// goes behind the submissions running then ([`retire`]), never while a list
/// could run from it. A title list executed again without a reset keeps its
/// allocator: only resets swap.
pub(crate) fn allocator_trim() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var_os("MANGROVE_ALLOCATOR_TRIM")
            .is_some_and(|v| v == "1")
            .then(|| {
                std::env::var("MANGROVE_ALLOCATOR_TRIM_S")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .unwrap_or(30u64)
                    .clamp(5, 3600)
            })
    })
}

/// Since the start: host list allocators and prelude allocators taken anew
/// ([`allocator_trim`]).
pub(crate) static ALLOCATOR_TRIMS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// With [`allocator_trim`]: `slot` (an allocator and when it was made) takes
/// a new allocator if its own is old enough; the old one is retired. Whether
/// it did (the new one needs no reset). To be called only where the
/// allocator's last commands have run.
fn allocator_refresh(
    slot: &mut (ID3D12CommandAllocator, std::time::Instant),
    count: &std::sync::atomic::AtomicU64,
) -> bool {
    let Some(secs) = allocator_trim() else {
        return false;
    };
    if slot.1.elapsed().as_secs() < secs {
        return false;
    }
    let Some(host) = host() else {
        return false;
    };
    // SAFETY: plain object creation.
    let made: windows::core::Result<ID3D12CommandAllocator> = unsafe {
        host.device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
    };
    match made {
        Ok(fresh) => {
            let old = std::mem::replace(slot, (fresh, std::time::Instant::now()));
            retire_any(old.0);
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            true
        }
        Err(_) => {
            // No new one now: the old one serves on, and is asked again later.
            slot.1 = std::time::Instant::now();
            false
        }
    }
}

/// Since the start: preludes made, per list and from [`PRELUDE_POOL`] alike.
pub(crate) static PRELUDES_MADE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Whether host lists' preludes come from one shared pool
/// (`MANGROVE_PRELUDE_POOL=1`; off by default). A prelude runs in one
/// submission only: the transitions and twin copies its list needs before
/// it, recorded again at each submission of the list. Each host list kept a
/// prelude of its own (an allocator and a list) for as long as it lived, and
/// an allocator with a list that recorded anything costs private memory
/// however little it holds (`memtel`'s card test). With the switch a prelude
/// is taken from the pool when a submission records one, and goes back to it
/// once that submission has passed its fence ([`prelude_pool_sent`]); idle
/// ones past [`PRELUDE_POOL_IDLE`] are let go. A list's own prelude is not
/// made.
pub(crate) fn prelude_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MANGROVE_PRELUDE_POOL").is_some_and(|v| v == "1"))
}

/// The most idle preludes the pool keeps.
const PRELUDE_POOL_IDLE: usize = 64;

/// A prelude of the pool: allocator, list, its Enhanced Barriers cast, and
/// the fence value of the submission that last ran it (0: never sent;
/// `u64::MAX`: recorded for the submission being made, not sent yet).
type PooledPrelude = (
    ID3D12CommandAllocator,
    ID3D12GraphicsCommandList,
    Option<ID3D12GraphicsCommandList7>,
    u64,
);

static PRELUDE_POOL: Mutex<Vec<PooledPrelude>> = Mutex::new(Vec::new());

/// Preludes of the pool alive, and made so far.
pub(crate) static PRELUDE_POOL_STATS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A prelude of the pool whose last submission has run, or a new one: taken
/// out of the pool until recorded. Whether it is new.
fn take_prelude() -> (
    ID3D12CommandAllocator,
    ID3D12GraphicsCommandList,
    Option<ID3D12GraphicsCommandList7>,
    bool,
) {
    let completed = submissions_done();
    {
        let mut pool = PRELUDE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(at) = pool
            .iter()
            .position(|p| p.3 != u64::MAX && p.3 <= completed)
        {
            let (allocator, list, list7, _) = pool.swap_remove(at);
            return (allocator, list, list7, false);
        }
    }
    let Some((allocator, list, list7)) = host().and_then(|h| make_prelude(h).ok()) else {
        fail(format_args!(
            "no host list for a state prelude (MANGROVE_PRELUDE_POOL=1)"
        ));
    };
    PRELUDE_POOL_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    PRELUDE_POOL_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    (allocator, list, list7, true)
}

/// After a submission is sent with fence value `fence`: the preludes recorded
/// for it run under that value; idle ones past [`PRELUDE_POOL_IDLE`] are let
/// go (their submissions have run).
pub(crate) fn prelude_pool_sent(fence: u64) {
    if !prelude_pool() {
        return;
    }
    let completed = submissions_done();
    let gone = {
        let mut pool = PRELUDE_POOL.lock().unwrap_or_else(|e| e.into_inner());
        for p in pool.iter_mut().filter(|p| p.3 == u64::MAX) {
            p.3 = fence;
        }
        let idle = pool.iter().filter(|p| p.3 <= completed).count();
        let mut extra = idle.saturating_sub(PRELUDE_POOL_IDLE);
        let mut gone = Vec::new();
        let mut i = 0;
        while extra > 0 && i < pool.len() {
            if pool[i].3 <= completed {
                gone.push(pool.swap_remove(i));
                extra -= 1;
            } else {
                i += 1;
            }
        }
        gone
    };
    PRELUDE_POOL_STATS[0].fetch_sub(gone.len() as u64, std::sync::atomic::Ordering::Relaxed);
    // Let go outside the lock; their submissions have run.
    drop(gone);
}

/// Whether host lists' indirect-work budgets share buffers
/// (`MANGROVE_BUDGET_PACK=1`; off by default). A budget is the 512 bytes a
/// list's indirect executions write through its address (a root view; no
/// barrier names its buffer: the budget word and the 64-lane clamp's scratch
/// dwords), and each list made a shared buffer of its own for it; a committed
/// buffer takes 64 KiB. With the switch a budget is a 512-byte slot of a
/// 64 KiB buffer of [`BUDGET_SLABS`], zeroed when taken; its slot goes back
/// behind the submissions running when its list goes ([`retire`]).
fn budget_pack() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MANGROVE_BUDGET_PACK").is_some_and(|v| v == "1"))
}

const BUDGET_SLOT: u64 = 512;
const BUDGET_SLAB: u64 = 64 << 10;

/// The budgets' buffers (buffer, mapping, GPU address) and the free slots
/// (buffer, offset).
type BudgetSlabs = (Vec<(ID3D12Resource, usize, u64)>, Vec<(usize, u64)>);

static BUDGET_SLABS: Mutex<BudgetSlabs> = Mutex::new((Vec::new(), Vec::new()));

/// A host list's indirect-work budget: a buffer of its own, or a slot of a
/// shared one.
enum Budget {
    Own(ID3D12Resource, usize, u64),
    Packed(BudgetSlot),
}

/// A slot of [`BUDGET_SLABS`]: given back when dropped, behind the
/// submissions running then.
struct BudgetSlot {
    slab: usize,
    offset: u64,
    data: usize,
    gpu: u64,
}

/// Gives a slot back when dropped ([`retire`] drops it once the submissions
/// running at the list's end have finished).
struct BudgetFree(usize, u64);

impl Drop for BudgetFree {
    fn drop(&mut self) {
        BUDGET_SLABS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .1
            .push((self.0, self.1));
    }
}

impl Drop for BudgetSlot {
    fn drop(&mut self) {
        retire_any(BudgetFree(self.slab, self.offset));
    }
}

impl Budget {
    /// A new budget: with [`budget_pack`] a zeroed slot of a shared slab,
    /// else a buffer of its own. `pack` is passed, not read, so the tests
    /// take both paths without the environment.
    fn new(pack: bool) -> Option<Budget> {
        if !pack {
            let (buffer, data) = host()?.shared_buffer(BUDGET_SLOT)?;
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            return Some(Budget::Own(buffer, data as usize, gpu));
        }
        let mut slabs = BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        if slabs.1.is_empty() {
            let (buffer, data) = host()?.shared_buffer(BUDGET_SLAB)?;
            name(&buffer, || "indirect budgets".into());
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let at = slabs.0.len();
            slabs.0.push((buffer, data as usize, gpu));
            // Taken from the front: the slab's first slot first.
            slabs.1.extend(
                (0..BUDGET_SLAB / BUDGET_SLOT)
                    .rev()
                    .map(|k| (at, k * BUDGET_SLOT)),
            );
        }
        let (slab, offset) = slabs.1.pop()?;
        let (_, data, gpu) = &slabs.0[slab];
        let (data, gpu) = (data + offset as usize, gpu + offset);
        // A slot given back holds its last list's words: zeroed, as a new
        // buffer is.
        // SAFETY: the slot's 512 mapped bytes, ours alone now (its last
        // list's submissions ran).
        unsafe { std::ptr::write_bytes(data as *mut u8, 0, BUDGET_SLOT as usize) };
        Some(Budget::Packed(BudgetSlot {
            slab,
            offset,
            data,
            gpu,
        }))
    }

    fn data(&self) -> usize {
        match self {
            Budget::Own(_, data, _) => *data,
            Budget::Packed(slot) => slot.data,
        }
    }

    fn gpu(&self) -> u64 {
        match self {
            Budget::Own(_, _, gpu) => *gpu,
            Budget::Packed(slot) => slot.gpu,
        }
    }

    /// The buffer the budget's words live in: its own, or the slab a packed
    /// budget's slot comes from (a group pass's barrier may name it).
    fn buffer(&self) -> Option<ID3D12Resource> {
        match self {
            Budget::Own(buffer, _, _) => Some(buffer.clone()),
            Budget::Packed(slot) => BUDGET_SLABS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .0
                .get(slot.slab)
                .map(|(buffer, _, _)| buffer.clone()),
        }
    }
}

pub(crate) fn warn_depth_bounds() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!("the host GPU has no depth bounds test; depth bounds are ignored")
    });
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

/// Asked for every texture a draw reads: hashed as [`SlotHasher`] does, not
/// with SipHash (these sets and maps are a list's own; the per-list sets of
/// [`Deferred`] are too).
type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
    std::hash::BuildHasherDefault<SlotHasher>,
>;

/// Whether device-removed data is on (`MANGROVE_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("MANGROVE_D3D12_DRED"))
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`MANGROVE_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `MANGROVE_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_GPU_TIMING") || timing_cuts_on())
}

/// Whether a few pipelines at a time get host lists of their own, so that
/// a timed list of theirs runs one pipeline and its wall time is that
/// pipeline's (`MANGROVE_GPU_TIMING_CUTS`, diagnostics builds; turns the
/// timing on): GPU time per pipeline where timestamps do not advance, as
/// under D3DMetal. See `crate::timing_cuts`.
#[cfg(feature = "diagnostics")]
pub(crate) fn timing_cuts_on() -> bool {
    *timing_cuts() != crate::timing_cuts::Mode::Off
}

#[cfg(feature = "diagnostics")]
fn timing_cuts() -> &'static crate::timing_cuts::Mode {
    static MODE: OnceLock<crate::timing_cuts::Mode> = OnceLock::new();
    MODE.get_or_init(|| {
        let mode = crate::timing_cuts::mode_of(std::env::var("MANGROVE_GPU_TIMING_CUTS").ok().as_deref());
        if mode != crate::timing_cuts::Mode::Off {
            tracing::info!(
                ?mode,
                "MANGROVE_GPU_TIMING_CUTS: host lists of their own for a few pipelines at a time, each list \
                 run and timed on its own"
            );
        }
        mode
    })
}

/// A sweep's pipelines and where it is (`MANGROVE_GPU_TIMING_CUTS=sweep`).
#[cfg(feature = "diagnostics")]
static SWEEP: Mutex<Option<crate::timing_cuts::Sweep>> = Mutex::new(None);

/// Whether the title pipeline `this` gets host lists of its own now: it
/// has a listed shader (remembered per pipeline, which the title makes
/// once and keeps), or the sweep is at it.
#[cfg(feature = "diagnostics")]
pub(crate) fn timing_cut_own(this: usize) -> bool {
    use crate::timing_cuts::Mode;
    if this == 0 {
        return false;
    }
    match timing_cuts() {
        Mode::Off => false,
        Mode::Sweep(_) => SWEEP
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Default::default)
            .times(this),
        Mode::Listed(listed) => {
            static SEEN: Mutex<Option<std::collections::HashMap<usize, bool>>> = Mutex::new(None);
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            *seen
                .get_or_insert_with(Default::default)
                .entry(this)
                .or_insert_with(|| {
                    crate::timing_cuts::lists(
                        listed,
                        &crate::pipeline::shaders_of(this as crate::object::This),
                    )
                })
        }
    }
}

/// The timed lists' wall time by pipeline since the last frame-rate line
/// (`MANGROVE_GPU_TIMING_CUTS`).
#[cfg(feature = "diagnostics")]
static GPU_WALLS: Mutex<Option<crate::timing_cuts::Walls>> = Mutex::new(None);

/// Logs [`GPU_WALLS`] over `frames` frames: the 40 pipelines that cost most
/// above the lists' floor, each per frame it had lists in.
#[cfg(feature = "diagnostics")]
fn log_gpu_walls(frames: f64) {
    let Some(walls) = GPU_WALLS.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let (lists, ms, floor, rows) = walls.report(frames);
    let sweep = match timing_cuts() {
        crate::timing_cuts::Mode::Sweep(n) => {
            let mut sweep = SWEEP.lock().unwrap_or_else(|e| e.into_inner());
            let (now, live) = sweep.get_or_insert_with(Default::default).advance(*n);
            format!("; the sweep goes on with {now} of the {live} pipelines drawn with")
        }
        _ => String::new(),
    };
    tracing::info!(
        "GPU wall time by pipeline: {lists:.1} timed lists/frame, {ms:.1} ms/frame; a list's floor {floor:.3} ms \
         (tenth percentile); {} lines{sweep}",
        rows.len()
    );
    for r in rows.iter().take(40) {
        tracing::info!(
            "  GPU wall {:.2} ms ({:.2} above the floor) in {:.1} lists, {:.1} commands a frame, \
             in {} frames: {}",
            r.ms,
            r.above,
            r.lists,
            r.commands,
            r.frames,
            r.label
        );
    }
}

/// On D3DMetal, a separate native queue call before a deferred UAV-to-SRV
/// prelude can make the preceding producer's writes visible.
fn split_uav_srv_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_GPU_SPLIT_UAV_SRV_PRELUDE"))
}

/// Whether host lists group each title pipeline's commands in a marker
/// group named by its shaders (`MANGROVE_GPU_MARKERS=1`), so that a GPU
/// capture or trace of the host can tell them apart: D3D12 timestamps all
/// read 0 under D3DMetal, so `MANGROVE_GPU_TIMING` cannot time them on a
/// Mac. Whether a tool shows the groups is up to the host's driver (on a
/// Mac, D3DMetal's debug groups); off, nothing is recorded.
pub(crate) fn markers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_GPU_MARKERS"))
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on), and for
/// the frame recorder (`MANGROVE_RECORD`), whose reports name pipelines and
/// resources by it.
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if crate::replay::record::on() {
        let text = text();
        crate::replay::record::name(object, &text);
        return name_it(object, || text);
    }
    name_it(object, text);
}

/// [`name`] for the device-removed report alone.
fn name_it(object: &impl Interface, text: impl FnOnce() -> String) {
    if dred_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// The id of the next host list (see [`HostList::is_node`]).
static NEXT_LIST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The name a host list gets with device-removed data on.
fn list_name(id: u64) -> String {
    format!("mangrove host list {id}")
}

/// The pointers one of our list objects answers to: its own and the one each
/// interface a runtime may record it by gives (COM identity is the
/// `IUnknown` one). Only our live object is queried: a node of the
/// device-removed data may name a list that is long released, so its pointer
/// is compared and never dereferenced.
fn identities(list: &impl Interface) -> Vec<usize> {
    let mut found = vec![list.as_raw() as usize];
    let mut add = |pointer: Option<*mut core::ffi::c_void>| {
        if let Some(pointer) = pointer {
            found.push(pointer as usize);
        }
    };
    add(list
        .cast::<windows::core::IUnknown>()
        .ok()
        .map(|i| i.as_raw()));
    add(list.cast::<ID3D12Object>().ok().map(|i| i.as_raw()));
    add(list.cast::<ID3D12DeviceChild>().ok().map(|i| i.as_raw()));
    add(list.cast::<ID3D12CommandList>().ok().map(|i| i.as_raw()));
    found.sort_unstable();
    found.dedup();
    found
}

/// Whether a node of the device-removed data is a list: by pointer, or by the
/// name the runtime copied when the list was submitted. With the debug layer
/// on, the object we hold is its wrapper and the runtime records another
/// one, so no pointer of ours matches, and it appends its own note to our
/// name ("mangrove host list 158 (debug layer indirect)"). The name matches
/// exactly or followed by " (": never as the start of another number.
fn node_is_list(
    node_pointer: Option<usize>,
    node_name: Option<&str>,
    pointers: &[usize],
    name: &str,
) -> bool {
    node_pointer.is_some_and(|p| pointers.contains(&p))
        || node_name.is_some_and(|n| {
            n == name
                || n.strip_prefix(name)
                    .is_some_and(|rest| rest.starts_with(" ("))
        })
}

/// Upload chunks handed out front to back: the chunks, the one in use and
/// the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<ScratchChunk>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

const SCRATCH_CHUNK: u64 = 4 << 20;
const FIRST_SCRATCH_CHUNK: u64 = 64 << 10;
const ARGUMENT_CHUNK_FIRST: u64 = 64 << 10;
const ARGUMENT_CHUNK_MAX: u64 = 4 << 20;
const MAX_HAZARD_RANGES: usize = 256;
/// Clamps a list started for a clamp must hoist before another is cut for
/// ([`HostList::clamp_cut_pays`]): with one, the cut cost what clamping
/// inline would have.
const CUT_PAYS: usize = 2;

struct ArgumentChunk {
    buffer: ID3D12Resource,
    gpu: u64,
    capacity: u64,
    /// The census's count of the chunk while it lives (`MANGROVE_MEM_CENSUS`).
    _live: crate::mem_census::Live,
}

/// Tracks title-address ranges written on the GPU earlier in a host list so
/// indirect argument clamps only hoist into the list's prelude when neither
/// their argument range nor their count word could have been written earlier
/// in the same list, and preserves sequential budget order once any inline
/// clamp has run.
/// Why an indirect argument clamp cannot run in its list's prelude.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ClampBlock {
    /// An earlier command of the list may write any title buffer (heap
    /// views, title memory).
    Unknown,
    /// An earlier command of the list writes the arguments or the count.
    Overlap,
    /// An earlier clamp of the list ran inline (the budget is charged in
    /// recorded order), or a group pass of the list was recorded.
    AfterInline,
    /// The GPU reads the arguments or the count in place in title memory:
    /// clamped inline, not hoisted, grouped or cut for
    /// ([`crate::indirect::clamped_in_place`]).
    InPlace,
}

#[derive(Default)]
pub(crate) struct WriteHazard {
    /// Sorted, disjoint, non-empty half-open title address ranges `[start, end)`.
    ranges: Vec<(u64, u64)>,
    /// Set when an earlier command can write arbitrary buffer memory (e.g.
    /// bindless heap UAV writes or page-table memory writes).
    unknown: bool,
    /// Set once an inline clamp has been recorded in this list so subsequent
    /// clamps stay inline and charge the shared budget in recorded order.
    inline_used: bool,
}

impl WriteHazard {
    pub(crate) fn note_write(&mut self, start: u64, len: u64) {
        if self.unknown || len == 0 {
            return;
        }
        let end = start.saturating_add(len);
        if end <= start {
            return;
        }
        if self.ranges.last() == Some(&(start, end)) {
            return;
        }
        let pos = self.ranges.partition_point(|&(s, _)| s < start);
        let mut lo = pos;
        let mut new_start = start;
        let mut new_end = end;
        if lo > 0 && self.ranges[lo - 1].1 >= new_start {
            lo -= 1;
            new_start = self.ranges[lo].0;
            new_end = new_end.max(self.ranges[lo].1);
        }
        let mut hi = pos;
        while hi < self.ranges.len() && self.ranges[hi].0 <= new_end {
            new_end = new_end.max(self.ranges[hi].1);
            hi += 1;
        }
        self.ranges
            .splice(lo..hi, std::iter::once((new_start, new_end)));
        if self.ranges.len() > MAX_HAZARD_RANGES {
            self.unknown = true;
            self.ranges.clear();
        }
    }

    pub(crate) fn note_unknown(&mut self) {
        self.unknown = true;
        self.ranges.clear();
    }

    pub(crate) fn note_inline(&mut self) {
        self.inline_used = true;
    }

    pub(crate) fn overlaps(&self, start: u64, len: u64) -> bool {
        if self.unknown {
            return true;
        }
        if len == 0 {
            return false;
        }
        let end = start.saturating_add(len);
        let pos = self.ranges.partition_point(|&(_, e)| e <= start);
        pos < self.ranges.len() && self.ranges[pos].0 < end
    }

    #[cfg(test)]
    pub(crate) fn can_hoist(&self, arguments: u64, len: u64, count: Option<u64>) -> bool {
        self.blocker(arguments, len, count).is_none()
    }

    /// What keeps a clamp of `[arguments, arguments + len)` (and the
    /// 4-byte `count`) out of the prelude, if anything.
    pub(crate) fn blocker(
        &self,
        arguments: u64,
        len: u64,
        count: Option<u64>,
    ) -> Option<ClampBlock> {
        if self.inline_used {
            return Some(ClampBlock::AfterInline);
        }
        if self.unknown {
            return Some(ClampBlock::Unknown);
        }
        if self.overlaps(arguments, len) || count.is_some_and(|at| self.overlaps(at, 4)) {
            return Some(ClampBlock::Overlap);
        }
        None
    }

    pub(crate) fn clear(&mut self) {
        self.ranges.clear();
        self.unknown = false;
        self.inline_used = false;
    }
}

#[derive(Default)]
struct ArgumentArena {
    chunks: Vec<ArgumentChunk>,
    current: usize,
    used: u64,
    touched: usize,
    oversized: Vec<ID3D12Resource>,
}

impl ArgumentArena {
    fn alloc(
        &mut self,
        host: &Host,
        bytes: u64,
        label: &str,
    ) -> Option<(ID3D12Resource, u64, u64)> {
        let size = bytes.max(16).checked_next_multiple_of(16)?;
        if size > ARGUMENT_CHUNK_MAX {
            let (buffer, _) = host.shared_buffer(size)?;
            name(&buffer, || format!("{label} {size:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.oversized.push(buffer.clone());
            return Some((buffer, 0, gpu));
        }
        while let Some(chunk) = self.chunks.get(self.current) {
            if size <= chunk.capacity - self.used {
                break;
            }
            self.current += 1;
            self.used = 0;
        }
        if self.current == self.chunks.len() {
            let next = self.chunks.last().map_or(ARGUMENT_CHUNK_FIRST, |c| {
                (2 * c.capacity).min(ARGUMENT_CHUNK_MAX)
            });
            let capacity = size
                .next_multiple_of(ARGUMENT_CHUNK_FIRST)
                .max(next)
                .min(ARGUMENT_CHUNK_MAX);
            let (buffer, _) = host.shared_buffer(capacity)?;
            name(&buffer, || format!("{label} {capacity:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.chunks.push(ArgumentChunk {
                buffer,
                gpu,
                capacity,
                _live: crate::mem_census::Live::new(
                    crate::mem_census::LiveSite::ArgumentChunks,
                    capacity,
                ),
            });
            self.used = 0;
        }
        let current = self.current;
        let at = self.used;
        let chunk = &self.chunks[current];
        let result = (chunk.buffer.clone(), at, chunk.gpu + at);
        self.used = at + size;
        self.touched = self.touched.max(current + 1);
        Some(result)
    }

    fn touched_buffers(&self) -> Vec<ID3D12Resource> {
        let mut out = Vec::with_capacity(self.touched + self.oversized.len());
        out.extend(
            self.chunks
                .iter()
                .take(self.touched)
                .map(|c| c.buffer.clone()),
        );
        out.extend(self.oversized.iter().cloned());
        out
    }

    fn reset(&mut self) -> (Vec<ArgumentChunk>, Vec<ID3D12Resource>) {
        let kept = (self.touched + 1).min(self.chunks.len());
        let spent_chunks = self.chunks.split_off(kept);
        let spent_oversized = std::mem::take(&mut self.oversized);
        self.current = 0;
        self.used = 0;
        self.touched = 0;
        (spent_chunks, spent_oversized)
    }
}

#[derive(Default)]
struct HoistedClamps {
    arena: ArgumentArena,
    pending: Vec<crate::indirect::PendingClamp>,
    budget_gpu: u64,
    hazard: WriteHazard,
    /// The list was started for a clamp that could not run in the prelude
    /// of the one before it (`crate::list::cut_for_clamp`).
    cut: bool,
    /// The clamp group open in the list, if any (`crate::indirect` group
    /// passes): the last pass recorded, which may still take executions.
    group: Option<ClampGroup>,
    /// The group passes' output buffers, kept from recording to recording,
    /// the one in use and the bytes of it the passes of this recording took.
    group_chunks: Vec<GroupChunk>,
    group_current: usize,
    group_used: u64,
    /// Group passes recorded since the list was made.
    group_passes: u64,
    /// Of them behind a barrier naming the budget, and of everything.
    group_named: [u64; 2],
}

/// The bytes of one group pass's output: a slot for each of its jobs.
const GROUP_OUT: u64 = crate::indirect::GROUP_JOBS as u64 * crate::indirect::GROUP_SLOT as u64;

/// The bytes of a buffer of group passes' outputs: eight passes.
const GROUP_CHUNK: u64 = 8 * GROUP_OUT;

/// Clamp group buffers all have one layout and capacity. Cap the shared idle
/// set at 16 MiB and let the memory-pressure pass discard it.
const IDLE_GROUP_CHUNKS: usize = ((16 << 20) / GROUP_CHUNK) as usize;
static CLAMP_GROUP_SPARE: Mutex<Vec<ID3D12Resource>> = Mutex::new(Vec::new());

fn clamp_group_pool_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_CLAMP_GROUP_BUFFER_POOL"))
}

fn take_clamp_group_buffer(host: &Host) -> Option<ID3D12Resource> {
    if clamp_group_pool_enabled()
        && let Some(buffer) = CLAMP_GROUP_SPARE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
    {
        return Some(buffer);
    }
    let (buffer, _) = host.shared_buffer(GROUP_CHUNK)?;
    name(&buffer, || {
        format!("indirect clamp groups {GROUP_CHUNK:#x}")
    });
    Some(buffer)
}

pub(crate) fn recycle_clamp_group_buffers(mut chunks: Vec<GroupChunk>) {
    if chunks.is_empty() {
        return;
    }
    {
        let mut spare = CLAMP_GROUP_SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let keep = chunks.len().min(IDLE_GROUP_CHUNKS - spare.len());
        spare.extend(chunks.drain(..keep).map(|chunk| chunk.buffer));
    }
    if !chunks.is_empty() {
        release_later(Box::new(chunks));
    }
}

pub(crate) fn trim_idle_clamp_group_buffers() {
    if clamp_group_pool_enabled() {
        let spare = {
            let mut pool = CLAMP_GROUP_SPARE.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *pool)
        };
        if !spare.is_empty() {
            release_later(Box::new(spare));
        }
    }
}

/// A buffer of group passes' outputs, and whether a pass of this recording
/// left it readable as arguments (else it is common).
pub(crate) struct GroupChunk {
    buffer: ID3D12Resource,
    readable: bool,
}

#[cfg(test)]
#[test]
#[ignore = "requires D3D12 and MANGROVE_CLAMP_GROUP_BUFFER_POOL=1"]
fn reset_recycles_clamp_group_output_for_a_different_list() {
    assert!(clamp_group_pool_enabled());
    let host = host().expect("D3D12 host");
    trim_idle_clamp_group_buffers();
    crate::indirect::with_clamp_sync(false, || {
        let record = |list: &HostList, x: u32| {
            let (source, data) = host.shared_buffer(64 << 10).unwrap();
            // SAFETY: this buffer has never been submitted and its mapped
            // storage has room for three aligned dispatch arguments.
            let address = unsafe {
                data.cast::<[u32; 3]>().write([x, 2, 3]);
                source.GetGPUVirtualAddress()
            };
            let (seat, opened) = list
                .clamp_group_seat((&source, address), (address, 12), Vec::new)
                .expect("a clamp group");
            assert!(opened);
            list.clamp_group_join(&seat, address, (2, 12)).unwrap()
        };
        let read = |(buffer, offset): &(ID3D12Resource, u64)| {
            let mut mapped = std::ptr::null_mut();
            // SAFETY: the list ran to completion and wrote the 12-byte
            // dispatch record at an aligned in-bounds offset.
            unsafe {
                buffer.Map(0, None, Some(&mut mapped)).unwrap();
                let words = mapped
                    .cast::<u8>()
                    .add(*offset as usize)
                    .cast::<[u32; 3]>()
                    .read();
                buffer.Unmap(0, None);
                words
            }
        };

        let first = host.new_list().unwrap();
        let first_output = record(&first, 7);
        first.close();
        host.execute(&[&first]);
        assert_eq!(read(&first_output), [7, 2, 3]);

        // A closed, executed list can still be resubmitted. Keep its buffer
        // separate from the next recording until its allocator resets.
        let second = host.new_list().unwrap();
        let second_output = record(&second, 11);
        assert_ne!(first_output.0.as_raw(), second_output.0.as_raw());
        host.execute(&[&first]);
        assert_eq!(read(&first_output), [7, 2, 3]);
        first.reset();

        let third = host.new_list().unwrap();
        let third_output = record(&third, 13);
        assert_eq!(first_output.0.as_raw(), third_output.0.as_raw());
        assert_ne!(second_output.0.as_raw(), third_output.0.as_raw());
        second.close();
        third.close();
        host.execute(&[&second, &third]);
        assert_eq!(read(&second_output), [11, 2, 3]);
        assert_eq!(read(&third_output), [13, 2, 3]);
        second.reset();
        third.reset();
    });
    trim_idle_clamp_group_buffers();
    assert!(CLAMP_GROUP_SPARE.lock().unwrap().is_empty());
    // SAFETY: plain query of the live host device.
    assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
}

/// A group pass recorded in a list, which executions recorded after it
/// join until it cannot take the next one ([`HostList::clamp_group_seat`]).
struct ClampGroup {
    /// Which pass of the list it is ([`HostList::clamp_group_join`]).
    pass: u64,
    /// Its table of jobs, in the list's upload memory.
    table: usize,
    jobs: u32,
    /// The host addresses of the buffers it reads records from.
    sources: [u64; crate::indirect::GROUP_SOURCES],
    /// Where its output is: a buffer of [`HoistedClamps::group_chunks`], the
    /// byte its first slot is at.
    chunk: usize,
    base: u64,
    /// What commands recorded after the pass wrote: an execution reading
    /// any of it cannot join.
    since: WriteHazard,
    /// Seated at the start of a span ([`HostList::seat_span_gate`]).
    seated: bool,
}

/// A place in a list's clamp group for an indirect execution about to be
/// recorded ([`HostList::clamp_group_seat`]): the pass, and which of its
/// sources the record is read from.
pub(crate) struct GroupSeat {
    pass: u64,
    source: usize,
}

impl HoistedClamps {
    fn touched_buffers(&self) -> Vec<ID3D12Resource> {
        self.arena.touched_buffers()
    }

    /// A command of the list writes `[start, start + len)` of a title buffer.
    fn note_write(&mut self, start: u64, len: u64) {
        self.hazard.note_write(start, len);
        if let Some(group) = &mut self.group {
            group.since.note_write(start, len);
        }
    }

    /// A command of the list may write any title buffer.
    fn note_unknown(&mut self) {
        self.hazard.note_unknown();
        if let Some(group) = &mut self.group {
            group.since.note_unknown();
        }
    }
}

struct ScratchChunk {
    buffer: ID3D12Resource,
    mapped: usize,
    gpu: u64,
    capacity: u64,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer and memory copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy between overlapping title ranges (destination, source, bytes).
    Move(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory.
    Fill(usize, usize, usize),
    /// As `Fill`, of constants a view in a table reads in place of its
    /// buffer's host copy, which a later copy of the submission rewrites
    /// (`crate::rewritten`).
    Snapshot(usize, usize, usize),
    /// A constant view in a table reads a range (address, bytes) in its
    /// buffer's host copy: a title copy into it later in the submission
    /// reaches its pass (`crate::rewritten`).
    Constant(usize, usize),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a copy into it.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings the current buffer view of a table slot up to date: the title
    /// may have rewritten the slot since the draw was recorded.
    Slot(std::sync::Arc<crate::bindless::Viewed>, u32),
    /// The same of a table made afresh for a snapshot, whose slots are
    /// made when its pass is recorded: those the title rewrote since are
    /// made again (`crate::draw`, `remake_table`), and the buffer ranges
    /// their views read, which it names through its argument (host copy,
    /// address, bytes), brought up to date.
    Table(Remake),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy;
    /// whether they mark the pages they write (no snapshot then), and
    /// whether their program uses title memory (then the range is withheld
    /// when such a list misses, `crate::memory::withholding`).
    GpuWrite(
        std::sync::Arc<crate::shadow::Shadow>,
        usize,
        usize,
        bool,
        bool,
    ),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a title copy intervenes.
    Texture(
        std::sync::Arc<crate::texture::Staging>,
        std::sync::Arc<crate::resource::HostTexture>,
    ),
    /// Brings every buffer range a view heap's views reach up to date
    /// (`crate::bindless`).
    Heap(std::sync::Arc<crate::bindless::Viewed>),
    /// Shaders read title memory through a view heap's page table (the
    /// heap's key, `crate::memory`): the table names every copy, each
    /// brought up to date.
    Memory(usize),
}

/// What a [`Step::Table`] runs.
type Remake =
    Box<dyn Fn(&mut dyn FnMut(&std::sync::Arc<crate::shadow::Shadow>, usize, usize)) + Send>;

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<ID3D12Resource>,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Raw COM pointers already pushed into [`Self::kept`] by [`HostList::keep`].
    kept_ptrs: std::collections::HashSet<usize, std::hash::BuildHasherDefault<PtrHasher>>,
    /// Pipelines [`HostList::bind_pipeline`] already kept and noted since reset.
    bound_pipelines: std::collections::HashSet<usize, std::hash::BuildHasherDefault<SlotHasher>>,
    /// Unaligned root-CBV scratch copies (`(source, bytes)` → host GPU address)
    /// valid until the next title copy or list reset.
    filled_scratch: std::collections::HashMap<(usize, usize), u64>,
    /// Snapshots of constants for views in tables (`(source, bytes)` → the
    /// scratch buffer and the offset in it), valid as `filled_scratch` is.
    snapshots: std::collections::HashMap<(usize, usize), (ID3D12Resource, u64)>,
    /// The title memory the list's shaders were declared to write so far
    /// (`Step::GpuWrite`) and no title copy of the list has written since,
    /// kept while constants get snapshots: none is taken of bytes among
    /// these (`crate::rewritten`).
    written: crate::ranges::Ranges,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed:
        std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<SlotHasher>>,
    /// Table slots asked for since the last title write (heap, index).
    slots: SlotSet,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize, std::hash::BuildHasherDefault<SlotHasher>>,
    /// Title textures written by GPU shaders that match `MANGROVE_TEXTURE_BACK`,
    /// copied into readback buffers when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Recorded GPU-to-CPU texture readbacks to retile into title memory once
    /// the submission completes.
    texture_backs: Vec<crate::texback::Back>,
    /// Last GPU source copied into each aliased host texture in this list.
    texture_aliases: std::collections::HashMap<usize, usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// The memory values the list waits for before it starts (a list the
    /// title records with a wait after commands is cut there,
    /// `crate::list`).
    waits: Vec<crate::hold::ValueWait>,
    /// Whether a step zeroes the indirect-work budget.
    budget_zeroed: bool,
    /// Whether the list binds the bitmaps shaders mark their writes through
    /// views in ([`crate::shadow::copy_back_marks`]).
    marks: bool,
    /// Whether the list bound the title-memory write/read mark bitmap
    /// (`shadow::view_writes(true)`).
    memory_marks: bool,
    /// Indices into [`Self::copies`] of every [`Step::GpuWrite`], letting
    /// post-GPU completion and landing queries avoid scanning all steps.
    gpu_write_steps: Vec<u32>,
    /// Title-memory heap keys pushed via [`HostList::defer_memory`].
    memory_keys: Vec<usize>,
    /// Whether `copies` contains any `Step::Heap`, `Step::Texture`, or
    /// `Step::GpuWrite` steps, letting submission prep and completion skip
    /// scanning `copies` for lists that have none.
    has_heaps: bool,
    has_textures: bool,
    has_title_copy: bool,
    /// What title copies on the GPU write ([`HostList::gpu_title_copy`]).
    gpu_copied: Vec<(usize, usize)>,
    /// [`HostList::ask_rects_cut`].
    rects_cut: bool,
    has_gpu_writes: bool,
    /// Explicit footprint commands which read title memory during
    /// preparation or write it when the submission lands.
    has_footprint_upload: bool,
    has_footprint_readback: bool,
    /// Work done once the list has run, before the bottom-of-pipe writes
    /// (title memory shaders wrote at addresses they computed goes back).
    after: Vec<Box<dyn Fn() + Send>>,
    // only held until the list is reset, no work: keeps `after` empty so
    // the list can still be quiet at landing
    holds: Vec<Box<dyn std::any::Any + Send>>,
    /// Asked once the list has run, before anything goes back: whether its
    /// shaders read title memory with no copy (`crate::memory`); then what
    /// they wrote through views does not go back either.
    missed: Vec<Box<dyn Fn() -> bool + Send>>,
    /// Of `after`, the page write-backs of programs using title memory
    /// through a page table ([`HostList::defer_copy_back`]).
    after_copy_back: usize,
    /// Of `after`, texture read-backs into title buffers, by the title
    /// memory `[from, to)` their footprint takes
    /// ([`HostList::defer_footprint_readback`]).
    footprint_backs: Vec<(usize, usize)>,
    /// Its programs using title memory through page tables, as their
    /// pipelines tell ([`HostList::note_memory_program`]): any told, any of
    /// them storing there, and whether something else noted an unknown GPU
    /// write ([`HostList::note_unknown_gpu_write`]).
    memory_noted: bool,
    memory_stores: bool,
    unknown_other: bool,
    /// Host copies its landing writes on the CPU at known bytes, held as
    /// written until the list is reset ([`HostList::known_landing_write`]).
    landing_holds: Vec<crate::shadow::LandingHold>,
    /// Host copies over direct title memory (`crate::direct`; typed views
    /// read copies of their own) that shaders bound so far write, with the
    /// range: copied into the spans' buffers on the GPU before the list's
    /// next command ([`HostList::flush_direct_backs`]), so that direct
    /// readers after it see what they wrote.
    direct_backs: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
}

struct DeferredReset {
    texture_backs: Vec<crate::texback::Back>,
    holds: Vec<Box<dyn std::any::Any + Send>>,
    spent_uploads: Vec<ID3D12Resource>,
    spent_snapshots: Vec<ID3D12Resource>,
}

pub(crate) struct OverflowCleanup {
    pub(crate) clamps: Vec<GroupChunk>,
    pub(crate) backs: Vec<crate::texback::Back>,
    pub(crate) holds: Vec<Box<dyn std::any::Any + Send>>,
}

impl Deferred {
    /// Clears all per-recording state while retaining warm container capacity
    /// (up to a cap so peak lists in `list::SPARE` do not hoard RAM). Returns
    /// texture readbacks (recycled after `list.Reset`), synchronous holds (such
    /// as list-owned `Upload` blocks), and per-list D3D12 upload/snapshot
    /// buffers to release off-thread.
    fn reset_keeping_capacity(&mut self) -> DeferredReset {
        fn clear_vec<T>(v: &mut Vec<T>, max_cap: usize) {
            v.clear();
            if v.capacity() > max_cap {
                v.shrink_to(max_cap);
            }
        }
        fn clear_set<T: Eq + std::hash::Hash, S: std::hash::BuildHasher>(
            s: &mut std::collections::HashSet<T, S>,
            max_cap: usize,
        ) {
            s.clear();
            if s.capacity() > max_cap {
                s.shrink_to(max_cap);
            }
        }
        fn clear_map<K: Eq + std::hash::Hash, V, S: std::hash::BuildHasher>(
            m: &mut std::collections::HashMap<K, V, S>,
            max_cap: usize,
        ) {
            m.clear();
            if m.capacity() > max_cap {
                m.shrink_to(max_cap);
            }
        }

        let Self {
            copies,
            uploads,
            kept,
            kept_ptrs,
            bound_pipelines,
            filled_scratch,
            snapshots,
            written,
            refreshed,
            slots,
            textures,
            back_wanted,
            texture_backs,
            texture_aliases,
            writes,
            waits,
            budget_zeroed,
            marks,
            memory_marks,
            gpu_write_steps,
            memory_keys,
            has_heaps,
            has_textures,
            has_title_copy,
            gpu_copied,
            rects_cut,
            has_gpu_writes,
            has_footprint_upload,
            has_footprint_readback,
            after,
            holds,
            missed,
            after_copy_back,
            footprint_backs,
            memory_noted,
            memory_stores,
            unknown_other,
            landing_holds,
            direct_backs,
        } = self;

        let backs = std::mem::take(texture_backs);
        let holds = std::mem::take(holds);
        let spent_uploads = std::mem::take(uploads);
        let spent_snapshots: Vec<ID3D12Resource> = if snapshots.is_empty() {
            Vec::new()
        } else {
            let v = snapshots.drain().map(|(_, (buf, _))| buf).collect();
            if snapshots.capacity() > 256 {
                snapshots.shrink_to(256);
            }
            v
        };

        clear_vec(copies, 4096);
        clear_vec(kept, 2048);
        clear_set(kept_ptrs, 2048);
        clear_set(bound_pipelines, 256);
        clear_map(filled_scratch, 256);
        *written = crate::ranges::Ranges::new();
        clear_set(refreshed, 4096);
        clear_set(slots, 4096);
        clear_set(textures, 256);
        clear_vec(back_wanted, 64);
        clear_map(texture_aliases, 256);
        clear_vec(writes, 64);
        clear_vec(waits, 64);
        clear_vec(gpu_write_steps, 1024);
        clear_vec(gpu_copied, 64);
        clear_vec(memory_keys, 64);
        clear_vec(after, 64);
        clear_vec(missed, 64);
        clear_vec(footprint_backs, 64);
        clear_vec(direct_backs, 64);
        // Let go: the copies are as their trackers say again.
        clear_vec(landing_holds, 64);

        *budget_zeroed = false;
        *marks = false;
        *memory_marks = false;
        *has_heaps = false;
        *has_textures = false;
        *has_title_copy = false;
        *rects_cut = false;
        *has_gpu_writes = false;
        *has_footprint_upload = false;
        *has_footprint_readback = false;
        *after_copy_back = 0;
        *memory_noted = false;
        *memory_stores = false;
        *unknown_other = false;

        DeferredReset {
            texture_backs: backs,
            holds,
            spent_uploads,
            spent_snapshots,
        }
    }
}

/// Features reported by the D3D12 device used for rendering. A failed
/// feature query leaves its result unknown.
#[derive(Clone, Copy)]
pub struct MeshSupport {
    pub mesh_shaders: Option<bool>,
    pub shader_model_6_6: Option<bool>,
}

impl MeshSupport {
    /// Translated mesh shaders need both features.
    pub fn supported(self) -> bool {
        self.mesh_shaders == Some(true) && self.shader_model_6_6 == Some(true)
    }
}

/// Checks the active host without loading a title. Returns `None` if
/// Mangrove could not initialise its D3D12 host.
pub fn host_mesh_support() -> Option<MeshSupport> {
    Some(host()?.mesh_support())
}

impl Host {
    /// The driver's version, as the system counts it (0: not known).
    ///
    /// Warming keeps this beside the pipelines it made, so that a new driver
    /// makes them stale. Under Wine the number the adapter gives would
    /// describe the Windows-side stub rather than the D3DMetal build that
    /// actually compiles the pipelines, so it answers "not known" until there
    /// is something here worth comparing. That costs a stale warm cache
    /// across a Game Porting Toolkit update: clear the folder by hand after
    /// one.
    pub(crate) fn driver(&self) -> i64 {
        0
    }
}

impl HostGpu for Host {
    type List = HostList;
    type Error = windows::core::Error;
    type Quiet<'a> = Quiet<'a>;

    fn mesh_support(&self) -> MeshSupport {
        static MESH: OnceLock<MeshSupport> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let support = unsafe {
                let mesh_shaders = self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS7,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                );
                let shader_model = self.device.CheckFeatureSupport(
                    D3D12_FEATURE_SHADER_MODEL,
                    (&raw mut model).cast(),
                    size_of_val(&model) as u32,
                );
                MeshSupport {
                    mesh_shaders: mesh_shaders
                        .ok()
                        .map(|()| options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED),
                    shader_model_6_6: shader_model
                        .ok()
                        .map(|()| model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0),
                }
            };
            tracing::info!(mesh = support.supported(), "host mesh shader support");
            support
        })
    }

    /// Whether the host's waves have at most 32 lanes, 32 among them
    /// (NVIDIA, Intel): `WaveSize(64)` is refused there, so wave64 compute
    /// programs are translated for waves of 32
    /// (`mangrove_shader::emit::Options::host_wave32`); logged once.
    fn wave32(&self) -> bool {
        static WAVE32: OnceLock<bool> = OnceLock::new();
        *WAVE32.get_or_init(|| {
            let host = mangrove_shader::emit::host::Host::from_device(self.device.clone());
            match host.wave32() {
                Ok(wave32) => {
                    tracing::info!(wave32, "host waves of 32 lanes at most");
                    wave32
                }
                Err(e) => {
                    tracing::warn!(error = %e, "host wave lanes not known");
                    false
                }
            }
        })
    }

    /// Whether the host runs 64-bit atomics on typed resources in the
    /// descriptor heap (translated 64-bit image atomics); logged once.
    fn heap_atomics64(&self) -> bool {
        static ATOMICS: OnceLock<bool> = OnceLock::new();
        *ATOMICS.get_or_init(|| {
            let mut typed = D3D12_FEATURE_DATA_D3D12_OPTIONS9::default();
            let mut heap = D3D12_FEATURE_DATA_D3D12_OPTIONS11::default();
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS9,
                        (&raw mut typed).cast(),
                        size_of_val(&typed) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_D3D12_OPTIONS11,
                            (&raw mut heap).cast(),
                            size_of_val(&heap) as u32,
                        )
                        .is_ok()
            };
            let atomics = ok
                && typed.AtomicInt64OnTypedResourceSupported.as_bool()
                && heap.AtomicInt64OnDescriptorHeapResourceSupported.as_bool();
            tracing::info!(atomics, "host 64-bit atomics on typed heap resources");
            atomics
        })
    }

    /// A new list, open for recording.
    fn new_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            // With the prelude pool a list keeps no prelude of its own: the
            // preludes come from the pool ([`HostList::prelude`]).
            let (prelude, prelude7) = if prelude_pool() {
                (None, None)
            } else {
                let (prelude_allocator, prelude, prelude7) = make_prelude(self)?;
                (
                    Some((
                        Mutex::new((prelude_allocator, std::time::Instant::now())),
                        prelude,
                    )),
                    prelude7,
                )
            };
            let id = NEXT_LIST.fetch_add(1, Ordering::Relaxed);
            name(&list, || list_name(id));
            let list7 = self
                .enhanced_barriers()
                .then(|| list.cast::<ID3D12GraphicsCommandList7>().ok())
                .flatten();
            Ok(HostList {
                allocator: Mutex::new((allocator, std::time::Instant::now())),
                depth_bounds: self
                    .depth_bounds_supported
                    .then(|| list.cast())
                    .transpose()?,
                list7,
                prelude7,
                list,
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                deferred_epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                deferred: Mutex::default(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                copies: Mutex::default(),
                twins: Mutex::default(),
                rebind: false.into(),
                widened_writes: Mutex::default(),
                widened_pending: Mutex::default(),
                widened_sources: Mutex::default(),
                widened_ready: Mutex::default(),
                widened_states: Mutex::default(),
                ours: false.into(),
                memory_writer: false.into(),
                prelude,
                pipelines: Mutex::default(),
                id,
                budget: OnceLock::new(),
                work: 0.into(),
                arguments: Mutex::new(None),
                inline_arguments: Mutex::default(),
                clamps: Mutex::default(),
                marked: std::sync::atomic::AtomicBool::new(false),
                #[cfg(feature = "diagnostics")]
                notes: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                targets: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                #[cfg(feature = "diagnostics")]
                timed: Mutex::default(),
            })
        }
    }

    /// Holds other threads' submissions off until dropped, around the making
    /// of a shader-visible host view heap and its fill with null views
    /// (millions of descriptor copies). Under Wine on D3DMetal, lists other
    /// threads submitted during such a fill lost their views: their
    /// shaders' writes were dropped and their reads gave zeros, whatever
    /// heap the lists bound (issue #31). Nothing on a thread
    /// that holds the submission lock already, nor off Wine.
    fn quiet(&self) -> Option<Quiet<'_>> {
        if !crate::under_wine() {
            return None;
        }
        if HOLDS_SUBMISSIONS.with(std::cell::Cell::get) {
            // A submission being prepared behind one in flight
            // (`MANGROVE_PREP_AHEAD=1`) lands it first: the GPU is idle
            // around a heap's fill, as when it is prepared after it.
            flight::land_ahead(flight::Early::Quiet);
            return None;
        }
        let mut held = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let holding = Holding::enter();
        // Ensure the GPU is completely idle before descriptor heap creation /
        // null-fill begins (issue #31).
        let landed = self.finish_flight_locked(&mut held, None, None);
        Some(Quiet {
            holding: Some(holding),
            held: Some(held),
            landed,
        })
    }

    /// Runs closed lists and waits for them.
    #[track_caller]
    fn execute(&self, runs: &[&HostList]) {
        self.execute_with_barriers(runs, &[]);
    }
}

impl Host {
    /// Whether the host device reports D3D12 Enhanced Barriers support
    /// (`D3D12_FEATURE_D3D12_OPTIONS12::EnhancedBarriersSupported`).
    pub(crate) fn enhanced_barriers(&self) -> bool {
        self.enhanced_barriers_supported
    }

    /// Runs closed lists and waits for them, inserting a global UAV barrier
    /// command list before each `runs[i]` where `barrier_before.get(i) == Some(&true)`.
    /// Drains any queued async-submit work and any active Flight-1 submission
    /// first so synchronous callers observe strictly ordered GPU state.
    #[track_caller]
    pub(crate) fn execute_with_barriers(&self, runs: &[&HostList], barrier_before: &[bool]) {
        if !HOLDS_SUBMISSIONS.with(std::cell::Cell::get) {
            crate::queue::before_sync();
        }
        self.execute_sync(runs, barrier_before);
    }

    /// Runs closed lists synchronously under `self.submitted`, finishing any
    /// active Flight-1 submission first.
    pub(crate) fn execute_sync(&self, runs: &[&HostList], barrier_before: &[bool]) {
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = crate::hang::lock(&self.submitted, &flight::HANG_SUBMITTED);
        let _holding = Holding::enter();
        self.finish_flight_locked(&mut submitted, None, None);

        #[cfg(feature = "diagnostics")]
        let gpu_timing = timing();
        #[cfg(not(feature = "diagnostics"))]
        let gpu_timing = false;

        let mut prep = self.prepare_submission(*submitted, 0, runs, barrier_before, gpu_timing);
        let run_refs: Vec<&HostList> = prep
            .uploads
            .as_ref()
            .map(|u| u.list())
            .into_iter()
            .chain(runs.iter().copied())
            .collect();
        let runs = &run_refs[..];

        // Diagnostics: each list on its own, timed (`MANGROVE_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if gpu_timing {
            prep.firsts
                .iter()
                .zip(prep.firsts.iter().skip(1).chain([&prep.lists.len()]))
                .map(|(&a, &b)| &prep.lists[a..b])
                .collect()
        } else {
            vec![&prep.lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&prep.lists[..]];
        let mut removed_in = None;
        let mark = self.mark();
        // A failed earlier call may leave the queue able to run the final mark.
        // Give each native call its own mark so failure recovery can see it.
        if mark.is_none() {
            calls::splits_left_out(calls::LeftOut::NoMark, prep.native_boundaries.len());
            prep.native_boundaries.clear();
        }
        let mut split_pool = (!prep.native_boundaries.is_empty())
            .then(|| self.split_marks.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(pool) = split_pool.as_deref_mut() {
            if let Some(marks) = pool.as_mut()
                && let Err(error) = (marks.len()..prep.native_boundaries.len()).try_for_each(|_| {
                    marks.push(Mark::new(self)?);
                    Ok::<_, windows::core::Error>(())
                })
            {
                tracing::warn!(
                    %error,
                    "could not make split submission marks, keeping the native batch together"
                );
                *pool = None;
            }
            if pool.is_none() {
                calls::splits_left_out(calls::LeftOut::NoMarks, prep.native_boundaries.len());
                prep.native_boundaries.clear();
            }
        }
        let split_marks = split_pool
            .as_deref()
            .and_then(Option::as_deref)
            .unwrap_or(&[]);
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            SUBMISSIONS_BEGUN.store(*submitted, Ordering::Release);
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            crate::resource::life::note(0, crate::resource::life::SUBMITTED, *submitted, 0);
            // Last, the list that shows the submission ran.
            let mut group = group.to_vec();
            if let Some(mark) = mark {
                mark.arm(*submitted);
                group.push(mark.list());
            }
            let queue = self.queue();
            self.make_title_memory_resident();
            // Direct title memory: the arena's changes made before this
            // hand-off are mapped on the queue ahead of its lists.
            crate::direct::launching(&queue, *submitted);
            crate::direct::launched(*submitted, runs.iter().any(|r| r.writes_shared_direct()));
            // SAFETY: closed lists; the fence and event are ours.
            let waited = unsafe {
                // All native calls share the existing fence signal and wait.
                let mut first = 0;
                for (&end, mark) in prep.native_boundaries.iter().zip(split_marks) {
                    mark.arm(*submitted);
                    let mut marked = group[first..end].to_vec();
                    marked.push(mark.list());
                    #[cfg(test)]
                    tests::native_call(marked.len());
                    calls::call(calls::Path::Sync, marked.len());
                    queue.ExecuteCommandLists(&marked);
                    first = end;
                }
                #[cfg(test)]
                tests::native_call(group.len() - first);
                calls::call(calls::Path::Sync, group.len() - first);
                calls::submission(calls::Path::Sync);
                queue.ExecuteCommandLists(&group[first..]);
                let waited = queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                match waited {
                    Ok(()) => {
                        self.wait_for(*submitted);
                        true
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "host submission not waited for");
                        false
                    }
                }
            };
            #[cfg(test)]
            tests::native_call_group(waited);
            // The preludes recorded for this submission run under its fence;
            // the pool's idle ones past their most come back ([`prelude_pool`]).
            prelude_pool_sent(*submitted);
            if waited
                && let Some(mark) = mark
                && (!mark.saw(*submitted)
                    || split_marks
                        .iter()
                        .take(prep.native_boundaries.len())
                        .any(|m| !m.saw(*submitted)))
                // SAFETY: a plain query.
                && unsafe { self.device.GetDeviceRemovedReason() }.is_ok()
            {
                self.lost(&mut submitted, mark);
            }
            #[cfg(feature = "diagnostics")]
            crate::resource::life::note(0, crate::resource::life::RAN, *submitted, 0);
            #[cfg(feature = "diagnostics")]
            if groups.len() > 1 {
                // SAFETY: a plain query.
                let frequency = unsafe { queue.GetTimestampFrequency() }.unwrap_or(1);
                gpu_times(
                    started.elapsed(),
                    &runs[i].slowest(frequency, usize::MAX).unwrap_or_default(),
                );
            }
            #[cfg(feature = "diagnostics")]
            if gpu_timing && timing_cuts_on() {
                let timed = runs[i].timed.lock().unwrap_or_else(|e| e.into_inner());
                GPU_WALLS
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get_or_insert_with(Default::default)
                    .add(
                        started.elapsed().as_secs_f64() * 1e3,
                        timed.as_ref(),
                        crate::queue::presented(),
                    );
            }
            #[cfg(feature = "diagnostics")]
            if groups.len() > 1 && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i]
                    .notes
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .len();
                tracing::warn!(
                    ms = started.elapsed().as_millis(),
                    commands,
                    "slow host list"
                );
                match runs[i].slowest(frequency, 6) {
                    Some(slowest) => {
                        for (ms, op) in slowest {
                            tracing::warn!("slow list command, {ms:.1} ms: {op}");
                        }
                    }
                    None => {
                        static SAID: std::sync::Once = std::sync::Once::new();
                        SAID.call_once(|| {
                            tracing::warn!(
                                frequency,
                                "GPU timestamps do not advance on this adapter: \
                                 slow lists are timed whole, their commands are not"
                            )
                        });
                    }
                }
            }
            if groups.len() > 1 && removed_in.is_none() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    removed_in = Some(i);
                }
            }
            let _ = (i, started);
        }
        drop(split_pool);
        if flight1_enabled() {
            self.note_gpu_free(std::time::Instant::now());
        }
        let done = *submitted;
        SUBMISSIONS_DONE.store(done, Ordering::Release);
        note_landed(done);
        // The GPU fence has completed: return worker-owned staging chunks now.
        if let Some(u) = &prep.uploads {
            u.release_worker();
        }
        self.finish_post_gpu(
            runs,
            prep.batch,
            prep.heaps,
            prep.started,
            prep.prepared,
            prep.prepared.elapsed(),
            removed_in,
            done,
        );
        // A listed frame: what this submission's lists drew. The dump is held
        // until this call has returned (`crate::capture::dump_pending`): it
        // submits lists of its own, which cannot run inside a submission.
        #[cfg(feature = "diagnostics")]
        if prep.traced {
            let sub = *submitted;
            let mut targets: Vec<(usize, String)> = Vec::new();
            for r in runs {
                for t in r.targets.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    if !targets.iter().any(|x| x.0 == t.0) {
                        targets.push(t.clone());
                    }
                }
            }
            drop(run_refs);
            drop(prep.uploads);
            drop(submitted);
            crate::capture::dump_submission(sub, &targets);
        }
    }

    /// Prepares a submission under `self.submitted` once any prior flight has
    /// finished: evicts unused textures, syncs descriptor heaps, trims idle
    /// lists, records texture uploads, inserts coalesced UAV barriers, runs
    /// deferred CPU copies/refreshes, and builds preludes (including hoisted
    /// indirect clamps).
    fn prepare_submission(
        &self,
        submitted: u64,
        flight_slot: usize,
        runs: &[&HostList],
        barrier_before: &[bool],
        gpu_timing: bool,
    ) -> PreparedSubmission {
        let started = std::time::Instant::now();
        let mut clock = PhaseClock(started);
        #[cfg(feature = "diagnostics")]
        let faults = crate::copystat::page_faults();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ExecuteLists, runs.len() as u64);
        // Host textures the title has not used for a while (or past the
        // card's budget) are given up first: the last submission has run.
        // With `MANGROVE_PREP_AHEAD=1` a submission still in flight lands
        // first (nothing otherwise): eviction gives up what it may use.
        if crate::resource::evict_due() {
            clock.lap(Phase::Other);
            flight::land_ahead(flight::Early::Eviction);
            clock.lap(Phase::LandingEarly);
        }
        crate::resource::evict_unused();
        // The first shader writing through a heap may run in this
        // submission: unordered views left null are made again first.
        if crate::bindless::take_remake() {
            clock.lap(Phase::Evicting);
            flight::land_ahead(flight::Early::Remake);
            clock.lap(Phase::LandingEarly);
            let mut part = crate::resource::EvictClock(std::time::Instant::now());
            crate::descriptor::remake_unordered();
            part.lap(crate::resource::EvictPart::Remake);
        }
        clock.lap(Phase::Evicting);
        // Descriptors the title copied into its heaps itself, before the
        // heaps' views are brought up to date below.
        // `MANGROVE_SPEC_PREP=1`: views a landing makes from here on are
        // synced again at a settle.
        if flight::spec_prep_enabled() {
            flight::take_made_read();
        }
        #[cfg(feature = "diagnostics")]
        let syncing =
            crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::SyncHeapsUs);
        // `MANGROVE_SYNC_LANDS=1`: behind flights, on a thread of its own
        // while this one lands those the GPU has run.
        PREP_FENCE.store(submitted + 1, Ordering::Relaxed);
        flight::sync_lands::sync_heaps();
        // Slots left as they were while the last submission ran, because
        // the texture they now view was made meanwhile (`MANGROVE_SHOW_AFTER`).
        crate::descriptor::show_held();
        #[cfg(feature = "diagnostics")]
        drop(syncing);
        clock.lap(Phase::HeapSync);
        // `MANGROVE_PREP_OVERLAP=1`: the next preparation's heap sync begins
        // beside the rest of this one.
        crate::prep_overlap::kick();
        // Textures heap-indexing shaders may read, and textures read through
        // tables, uploaded first by a list of ours where their title memory
        // changed.
        let mut heaps: Vec<std::sync::Arc<crate::bindless::Viewed>> = Vec::new();
        let mut textures: Vec<(
            std::sync::Arc<crate::texture::Staging>,
            std::sync::Arc<crate::resource::HostTexture>,
        )> = Vec::new();
        for list in runs {
            let deferred = list.deferred();
            if !deferred.has_heaps && !deferred.has_textures {
                continue;
            }
            for step in &deferred.copies {
                match step {
                    Step::Heap(v) => heaps.push(v.clone()),
                    Step::Texture(staging, copy) => textures.push((staging.clone(), copy.clone())),
                    _ => {}
                }
            }
        }
        let mut batch = Batch::take();
        let has_title_copies = runs.iter().any(|list| list.has_title_copy());
        let copies_before_uploads = has_title_copies && (!heaps.is_empty() || !textures.is_empty());
        let mut copy_prefixes = Vec::new();
        if copies_before_uploads {
            // The queue has completed earlier GPU work in a separate part.
            // Apply its ordered CPU copy prefix before staging the textures
            // these lists read, including cached heap texture walks.
            clock.lap(Phase::Other);
            flight::before_title_copies();
            clock.lap(Phase::LandingEarly);
            for list in runs {
                copy_prefixes.push(list.run_title_copy_prefix(&mut batch));
                if list.needs_completion_before_title_copy() {
                    break;
                }
            }
            clock.lap(Phase::ListSteps);
        }
        // `MANGROVE_SPEC_PREP=1`: behind a flight whose landing writes title
        // memory at addresses known only then, the lists' steps run first,
        // noting what they ask; then it lands (the settle), what was asked
        // and written since is asked again, and the rest runs as after a
        // landing. Title copies landed it already (above, or before the
        // lists' steps below).
        let settled = !has_title_copies && flight::ahead_of_unknown();
        let mut landing_wait = std::time::Duration::ZERO;
        if settled {
            use crate::spec_prep::{Count, add};
            let ahead = std::time::Instant::now();
            add(Count::Prepared, 1);
            batch.settle = Some(SettleLog::default());
            clock.lap(Phase::Other);
            for list in runs {
                list.run_deferred(&mut batch, 0);
                clock.lap(Phase::ListSteps);
                flight::land_if_done();
                clock.lap(Phase::LandingEarly);
            }
            let settling = std::time::Instant::now();
            add(Count::AheadUs, (settling - ahead).as_micros() as u64);
            if !flight::ahead_of_unknown() {
                add(Count::LandedAhead, 1);
            }
            flight::settle_landing();
            landing_wait = settling.elapsed();
            clock.lap(Phase::LandingEarly);
            if flight::take_made_read() {
                add(Count::Resynced, 1);
                PREP_FENCE.store(submitted + 1, Ordering::Relaxed);
                crate::descriptor::sync_heaps();
                crate::descriptor::show_held();
                clock.lap(Phase::HeapSync);
            }
            let (again, deferred) = batch.settle();
            if again > 0 {
                add(Count::Redone, 1);
                add(Count::ReAsked, again);
            }
            add(Count::Deferred, deferred);
            add(Count::SettleUs, settling.elapsed().as_micros() as u64);
            add(Count::WaitUs, landing_wait.as_micros() as u64);
            clock.lap(Phase::ListSteps);
        }
        // Every submission, not only those with textures to bring up: the
        // staging pools and the upload list (it holds what the last
        // submission staged) age on each one (`uploads`), and so do the
        // idle spare lists. The last submission has run.
        crate::list::trim_idle();
        let (landed_for_uploads, checked_uploads) =
            flight::before_texture_uploads(&heaps, &textures);
        if landed_for_uploads {
            clock.lap(Phase::LandingEarly);
        }
        let flight_slot = flight_slot % MAX_FLIGHTS_CAP;
        #[cfg(feature = "diagnostics")]
        let uploading =
            crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::UploadsUs);
        let uploads = crate::bindless::uploads_for_slot_with_work(
            flight_slot,
            &heaps,
            &textures,
            checked_uploads,
        );
        #[cfg(feature = "diagnostics")]
        drop(uploading);
        clock.lap(Phase::Uploads);
        let uploads_offset = usize::from(uploads.is_some());
        let run_refs: Vec<&HostList> = uploads
            .as_ref()
            .map(|u| u.list())
            .into_iter()
            .chain(runs.iter().copied())
            .collect();
        let runs = &run_refs[..];
        // A frame `crate::capture` lists: every command of every list, in
        // the order the GPU runs them (with `MANGROVE_D3D12_DRED`, which
        // notes them).
        #[cfg(feature = "diagnostics")]
        let traced = crate::capture::listed(crate::queue::presented() + 1);
        #[cfg(feature = "diagnostics")]
        if traced {
            for (i, r) in runs.iter().enumerate() {
                let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                for (k, (note, _)) in notes.iter().enumerate() {
                    tracing::info!(
                        target: "mangrove_gpu::trace",
                        "s{} l{i}/{} #{k}: {note}",
                        submitted + 1,
                        runs.len()
                    );
                }
            }
        }
        let split_preludes = !gpu_timing && split_uav_srv_prelude();
        let needed_barriers = barrier_before.iter().copied().filter(|&b| b).count();
        // Per-slot barrier-list pools keep each in-flight submission's barrier lists isolated.
        let mut barrier_pool = (needed_barriers > 0).then(|| {
            self.barrier_lists[flight_slot]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        });
        if let Some(pool) = barrier_pool.as_deref_mut()
            && let Some(barriers) = pool.as_mut()
            && let Err(error) = (barriers.len()..needed_barriers).try_for_each(|_| {
                barriers.push(BarrierList::new(self)?);
                Ok::<_, windows::core::Error>(())
            })
        {
            tracing::warn!(
                %error,
                "could not make coalesced UAV barrier lists, submitting without extra barriers"
            );
            *pool = None;
        }
        let barrier_lists = barrier_pool
            .as_deref()
            .and_then(Option::as_deref)
            .unwrap_or(&[]);
        let mut barrier_cursor = 0usize;
        let mut native_boundaries = Vec::new();
        let mut lists: Vec<Option<ID3D12CommandList>> =
            Vec::with_capacity(2 * runs.len() + needed_barriers);
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        // If there was no texture staging, the CPU copies run here. Any
        // preceding flight must still land before the copies read or write
        // title memory.
        if has_title_copies && !copies_before_uploads {
            clock.lap(Phase::Other);
            flight::before_title_copies();
            clock.lap(Phase::LandingEarly);
        }
        clock.lap(Phase::Other);
        for (idx, list) in runs.iter().enumerate() {
            let first_step = idx
                .checked_sub(uploads_offset)
                .and_then(|i| copy_prefixes.get(i).copied())
                .unwrap_or(0);
            // Settled: the title's lists ran their steps before the landing;
            // our upload list runs its own.
            if !settled || idx < uploads_offset {
                list.run_deferred(&mut batch, first_step);
                clock.lap(Phase::ListSteps);
                // `MANGROVE_SPEC_PREP=1`: what waits on the fences of a flight
                // in the air need not wait for the rest of this.
                flight::land_if_done();
            }
            clock.lap(Phase::ListSteps);
            firsts.push(lists.len());
            let needs_barrier = idx
                .checked_sub(uploads_offset)
                .and_then(|i| barrier_before.get(i).copied())
                .unwrap_or(false);
            if needs_barrier && let Some(barrier) = barrier_lists.get(barrier_cursor) {
                lists.push(barrier.list());
                calls::lists(calls::Kind::Barrier, 1);
                barrier_cursor += 1;
            }
            #[cfg(feature = "diagnostics")]
            let _timed =
                crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::PreludeUs);
            // Detected for the counter too (`calls`), split only when asked.
            if let Some((prelude, uav_to_srv)) = list.prelude(split_preludes || calls::on()) {
                if uav_to_srv {
                    calls::lists(calls::Kind::UavToSrv, 1);
                }
                if split_preludes && uav_to_srv && !lists.is_empty() {
                    native_boundaries.push(lists.len());
                }
                lists.push(Some(prelude));
                calls::lists(calls::Kind::Prelude, 1);
            }
            lists.push(list.list.cast().ok());
            let kind = if idx < uploads_offset {
                calls::Kind::Upload
            } else {
                calls::Kind::Title
            };
            calls::lists(kind, 1);
            clock.lap(Phase::Preludes);
        }
        drop(barrier_pool);
        batch.flush();
        batch.finish_gpu_writes();
        clock.lap(Phase::Refreshes);
        #[cfg(feature = "diagnostics")]
        batch.log_refreshes(submitted + 1, runs.len());
        #[cfg(not(feature = "diagnostics"))]
        let _ = submitted;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::FaultsPrep,
            crate::copystat::page_faults().saturating_sub(faults),
        );
        calls::splits_asked(native_boundaries.len());
        if !native_boundaries.is_empty() {
            static FIRST_SPLIT: std::sync::Once = std::sync::Once::new();
            FIRST_SPLIT.call_once(|| {
                tracing::info!(
                    native_calls = native_boundaries.len() + 1,
                    "split host submission at deferred UAV-to-SRV preludes"
                );
            });
        }
        // What a hang would be waiting on (`Host::wait_for` names it after 8 s).
        {
            let mut waiting = WAITING_ON.lock().unwrap_or_else(|e| e.into_inner());
            waiting.0 = runs.len();
            waiting.1.clear();
            waiting.1.extend(runs.iter().map(|l| {
                l.pipelines
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
            }));
        }
        drop(run_refs);
        // The hang note is part of the preparing, which it used to follow.
        clock.lap(Phase::Other);
        let prepared = clock.0;
        PreparedSubmission {
            lists,
            firsts,
            native_boundaries,
            batch,
            heaps,
            uploads,
            started,
            prepared,
            landing_wait,
            #[cfg(feature = "diagnostics")]
            traced,
        }
    }

    /// Runs post-GPU completion work under `self.submitted` after the host
    /// fence has completed: timing/removal checks, mark & shadow copy-back,
    /// texture readback landings, `after` callbacks, bottom-of-pipe writes,
    /// deferred retirement, and info-queue logs.
    #[allow(clippy::too_many_arguments)]
    fn finish_post_gpu(
        &self,
        runs: &[&HostList],
        batch: Batch,
        heaps: Vec<std::sync::Arc<crate::bindless::Viewed>>,
        started: std::time::Instant,
        prepared: std::time::Instant,
        gpu: std::time::Duration,
        removed_in: Option<usize>,
        done: u64,
    ) {
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines = pipeline_names(runs.iter().map(|l| {
                l.pipelines
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
            }));
            tracing::warn!(
                ms = gpu.as_millis(),
                lists = runs.len(),
                ?pipelines,
                "slow host submission"
            );
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs),
                removed_during(runs, removed_in)
            ));
        }
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let faults = crate::copystat::page_faults();
        // One list's lock at a time: a submission may name a list twice.
        let mut back: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool)> = Vec::new();
        // Shaders that read memory with no copy computed something else than
        // the console's: it stays out of title memory, where it broke the
        // title's own data (runs c1, c4), and so does what every program
        // using title memory wrote while any misses
        // (`crate::memory::withholding`). Only lists with such programs have
        // checks; all are asked before anything goes back. Other programs in
        // those lists write through bounded views from their own inputs:
        // their ranges go back (the imposter transforms beside the BVH
        // builder in one list, run light13).
        let mut scan_memory = false;
        let mut any_gpu_writes = false;
        let missed: Vec<bool> = runs
            .iter()
            .map(|list| {
                let deferred = list.deferred();
                scan_memory |= deferred.memory_marks;
                any_gpu_writes |= deferred.has_gpu_writes;
                deferred.missed.iter().any(|check| check())
            })
            .collect();
        crate::memory::note_submission(missed.contains(&true));
        let withholding = crate::memory::withholding();
        // Whether every declaration of each range was marked (its shaders
        // mark the pages they write through it).
        let mut marked_only: Vec<bool> = Vec::new();
        let mut any_withheld = false;
        if any_gpu_writes {
            let mut index: std::collections::HashMap<
                (usize, usize, usize),
                usize,
                std::hash::BuildHasherDefault<SlotHasher>,
            > = std::collections::HashMap::default();
            for (list, &missed) in runs.iter().zip(&missed) {
                let deferred = list.deferred();
                if !deferred.has_gpu_writes {
                    continue;
                }
                let missed = missed || withholding && !deferred.missed.is_empty();
                for &step_idx in &deferred.gpu_write_steps {
                    if let Some(Step::GpuWrite(shadow, address, len, marked, memory)) =
                        deferred.copies.get(step_idx as usize)
                    {
                        let key = (std::sync::Arc::as_ptr(shadow) as usize, *address, *len);
                        // A range both kinds declare is withheld whole.
                        let goes_back = !(missed && *memory);
                        if !goes_back {
                            any_withheld = true;
                        }
                        match index.get(&key) {
                            Some(&i) => {
                                back[i].3 &= goes_back;
                                marked_only[i] &= *marked;
                            }
                            None => {
                                index.insert(key, back.len());
                                back.push((shadow.clone(), *address, *len, goes_back));
                                marked_only.push(*marked);
                            }
                        }
                    }
                }
            }
        }
        // A range overlapping a withheld one of the same copy is withheld
        // too: its copy-back would take the other's bytes along (pages a
        // program using title memory and another both wrote).
        let withheld: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = if any_withheld {
            let held: Vec<(usize, usize, usize)> = back
                .iter()
                .filter(|b| !b.3)
                .map(|(s, a, n, _)| (std::sync::Arc::as_ptr(s) as usize, *a, *n))
                .collect();
            for b in back.iter_mut().filter(|b| b.3) {
                let copy = std::sync::Arc::as_ptr(&b.0) as usize;
                b.3 = !held
                    .iter()
                    .any(|&(c, a, n)| c == copy && a < b.1 + b.2 && b.1 < a + n);
            }
            back.iter()
                .filter(|b| !b.3)
                .map(|(s, a, n, _)| (s.clone(), *a, *n))
                .collect()
        } else {
            Vec::new()
        };
        // Pages shaders marked first: the copy-backs below end what the
        // copies keep for them.
        flight::probe_landing_starts();
        for (_, address, len, _) in &back {
            flight::probe_wrote(*address, *len);
        }
        // `MANGROVE_MARKS_BEHIND`: with a marking flight launched after it in
        // the air it only peeks, and leaves the bits, the read marks and the
        // counts below to the last lander.
        let peek = flight::peeks_marks();
        if peek {
            flight::peeked(crate::shadow::peek_marks().len());
        } else {
            crate::shadow::copy_back_marks_for(&withheld, withholding, scan_memory);
        }
        // Texture views left null that shaders read: made for what follows.
        let read = if peek {
            Vec::new()
        } else {
            crate::shadow::take_reads_for(crate::descriptor::max_views_heap_count(), scan_memory)
        };
        if !read.is_empty() {
            flight::note_made_read();
            crate::descriptor::make_read(&read);
        }
        // Lanes that gave up waiting for a 64-bit atomic's lock: their
        // updates may be lost (`mangrove_shader::emit`, "Atomic locks").
        let gave_up = if peek {
            0
        } else {
            crate::shadow::take_gave_up()
        };
        if gave_up > 0 {
            let before = GAVE_UP.fetch_add(gave_up, Ordering::Relaxed);
            let total = before + gave_up;
            if before == 0 || before.ilog2() != total.ilog2() {
                tracing::warn!(
                    gave_up,
                    total,
                    "lanes gave up waiting for a 64-bit atomic's lock and went on without it, so their updates may be lost (#240)"
                );
            }
        }
        // In-place memory: a declared range "goes back" by marking every
        // tracker over it changed (textures' staging, other copies of its
        // pages: nothing can tell what shaders wrote there), and by
        // refreshing every widened view over it, so whatever reads a big
        // declared range was brought up again after every submission. Where
        // every declaration of the range was marked, the marked pages
        // (`copy_back_marks` above, which refreshes the widened views over
        // them too) are what shaders wrote: with
        // `MANGROVE_INPLACE_MARKED_ONLY=1` only those are marked. A copy with
        // widened views keeps its whole ranges unless
        // `MANGROVE_INPLACE_MARKED_WIDENED=1`. Why the others are marked
        // whole is counted ([`log_in_place_whole`]).
        {
            let (marks_on, widened_ok) = (marked_in_place_only(), marked_in_place_widened());
            let mut i = 0;
            back.retain(|(shadow, address, len, goes_back)| {
                let marked = marked_only[i];
                i += 1;
                if !shadow.is_aliased() {
                    return true;
                }
                match whole_why(
                    marks_on,
                    marked,
                    *goes_back,
                    shadow.has_widened(),
                    widened_ok,
                ) {
                    None => {
                        IN_PLACE_LEFT.fetch_add(*len as u64, Ordering::Relaxed);
                        false
                    }
                    Some(why) => {
                        note_in_place_whole(why, *address, *len);
                        true
                    }
                }
            });
        }
        let total_back_bytes: usize = back.iter().filter(|b| b.3).map(|b| b.2).sum();
        if crate::shadow::parallel_copies_enabled()
            && total_back_bytes >= crate::shadow::PARALLEL_COPY_BACK_MIN_BYTES
        {
            type BackGroup = (
                std::sync::Arc<crate::shadow::Shadow>,
                Vec<(usize, usize, bool)>,
            );
            let mut groups: Vec<BackGroup> = Vec::new();
            for (shadow, address, len, goes_back) in &back {
                match groups
                    .iter_mut()
                    .find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow))
                {
                    Some((_, items)) => items.push((*address, *len, *goes_back)),
                    None => groups.push((shadow.clone(), vec![(*address, *len, *goes_back)])),
                }
            }
            let shadow_ranges: Vec<(u64, u64)> = groups.iter().map(|(s, _)| s.range()).collect();
            if groups.len() >= 2 && crate::shadow::copy_back_ranges_disjoint(&shadow_ranges) {
                crate::texture::in_parallel(groups.len(), |i| {
                    let (shadow, items) = &groups[i];
                    for &(address, len, goes_back) in items {
                        if goes_back {
                            let written = shadow.copy_back(address, len);
                            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
                        } else {
                            shadow.keep_writes(address, len);
                            crate::memory::note_withheld(len as u64);
                            crate::memory::drop_withheld(address, len);
                        }
                    }
                });
            } else {
                for (shadow, address, len, goes_back) in &back {
                    let (address, len) = (*address, *len);
                    if *goes_back {
                        let written = shadow.copy_back(address, len);
                        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
                    } else {
                        shadow.keep_writes(address, len);
                        crate::memory::note_withheld(len as u64);
                        crate::memory::drop_withheld(address, len);
                    }
                }
            }
        } else {
            for (shadow, address, len, goes_back) in &back {
                let (address, len) = (*address, *len);
                if *goes_back {
                    let written = shadow.copy_back(address, len);
                    COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
                } else {
                    shadow.keep_writes(address, len);
                    crate::memory::note_withheld(len as u64);
                    crate::memory::drop_withheld(address, len);
                }
            }
        }
        for list in runs {
            for back in &list.deferred().texture_backs {
                crate::texback::land(back);
            }
        }
        for list in runs {
            for work in &list.deferred().after {
                work();
            }
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(
            crate::copystat::C::FaultsBack,
            crate::copystat::page_faults().saturating_sub(faults),
        );
        for list in runs {
            for &(at, _, bytes) in &list.deferred().writes {
                flight::probe_wrote(at, bytes);
            }
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        // The submission has run and the next waits for our lock. Host
        // copies and retired GPU objects stay alive across `bury_lag`
        // submissions (~2 frames by default) so D3DMetal/AGX never faults on
        // recently retired buffer or texture virtual addresses.
        retire_any((batch, back, withheld, heaps));
        advance_retired(done);
        self.log_messages();
    }

    /// Waits until the host fence reaches `value`. The event is only a
    /// wake-up: the fence's completed value decides. Under D3DMetal a
    /// submission's work can finish without its event ever being set
    /// (#50: the title's main thread slept for good in this wait while the
    /// queue was idle), so the wait wakes every second to check the fence
    /// itself. A late event left set by an earlier wait cannot end a later
    /// wait early, as the fence is checked after every wake-up too.
    fn wait_for(&self, value: u64) {
        self.wait_for_on_event(self.event, value, 1000);
    }

    /// Waits until the host fence reaches `value`, polling `event` every
    /// `poll_ms` milliseconds so a dropped D3DMetal event (#50) never hangs.
    pub(super) fn wait_for_on_event(&self, event: HANDLE, value: u64, poll_ms: u32) {
        self.wait_for_fence_on_event(&self.fence, event, value, poll_ms);
    }

    pub(super) fn wait_for_queue(&self, is_async: bool, value: u64) {
        let fence = if is_async {
            self.async_fence().unwrap_or(&self.fence)
        } else {
            &self.fence
        };
        self.wait_for_fence_on_event(fence, self.event, value, 1000);
    }

    pub(super) fn wait_for_queue_on_event(
        &self,
        is_async: bool,
        event: HANDLE,
        value: u64,
        poll_ms: u32,
    ) {
        let fence = if is_async {
            self.async_fence().unwrap_or(&self.fence)
        } else {
            &self.fence
        };
        self.wait_for_fence_on_event(fence, event, value, poll_ms);
    }

    fn wait_for_fence_on_event(
        &self,
        fence: &ID3D12Fence,
        event: HANDLE,
        value: u64,
        poll_ms: u32,
    ) {
        use std::sync::atomic::AtomicU64;
        static MISSED: AtomicU64 = AtomicU64::new(0);
        static HANG: crate::hang::Label = crate::hang::Label("a wait for a host GPU fence");
        let _waits = crate::hang::within(&HANG);
        let started = std::time::Instant::now();
        let mut next_log_secs = 1u64;
        let mut logged_hang = false;
        loop {
            // SAFETY: our fence.
            if unsafe { fence.GetCompletedValue() } >= value {
                return;
            }
            // SAFETY: our event and fence.
            let woke = unsafe { WaitForSingleObject(event, poll_ms) };
            // SAFETY: as above.
            let completed = unsafe { fence.GetCompletedValue() };
            if completed >= value {
                if woke != windows::Win32::Foundation::WAIT_OBJECT_0
                    && started.elapsed().as_millis() >= 1000
                {
                    let n = MISSED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        tracing::warn!(
                            n,
                            value,
                            completed,
                            "a host submission finished without setting its event; went on after checking the fence"
                        );
                    }
                }
                return;
            }
            if woke != windows::Win32::Foundation::WAIT_OBJECT_0 {
                let seconds = started.elapsed().as_secs();
                if seconds >= next_log_secs {
                    tracing::warn!(seconds, value, completed, "still waiting for the host GPU");
                    next_log_secs = (next_log_secs * 2).max(seconds + 1);
                }
                if !logged_hang && seconds >= 8 {
                    logged_hang = true;
                    let what = {
                        let waiting = WAITING_ON.lock().unwrap_or_else(|e| e.into_inner());
                        let pipelines = pipeline_names(waiting.1.iter().cloned());
                        format!("{} lists, pipelines {pipelines:?}", waiting.0)
                    };
                    tracing::error!(%what, value, "host GPU hang: the submission waited on");
                }
            }
        }
    }

    /// The queue submissions go to now.
    /// The fence host submissions signal, by number.
    pub(crate) fn submission_fence(&self) -> &ID3D12Fence {
        &self.fence
    }

    pub(crate) fn queue(&self) -> ID3D12CommandQueue {
        self.queue.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Optional second host command queue for title compute queues
    /// (`MANGROVE_ASYNC_COMPUTE=1`).
    pub(super) fn async_queue(&self) -> Option<ID3D12CommandQueue> {
        self.async_queue
            .get_or_init(|| {
                // A Metal queue of its own (`gpu_copies::async_queue`).
                let kind = if gpu_copies::async_queue() {
                    D3D12_COMMAND_LIST_TYPE_COMPUTE
                } else {
                    D3D12_COMMAND_LIST_TYPE_DIRECT
                };
                // SAFETY: plain D3D12 command queue creation on our live device.
                let q: windows::core::Result<ID3D12CommandQueue> = unsafe {
                    self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: kind,
                        ..Default::default()
                    })
                };
                match q {
                    Ok(q) => {
                        name(&q, || "async compute host queue".into());
                        Some(q)
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "could not make async compute host queue");
                        None
                    }
                }
            })
            .clone()
    }

    /// Fence paired with [`Self::async_queue`].
    pub(super) fn async_fence(&self) -> Option<&ID3D12Fence> {
        self.async_fence
            .get_or_init(|| {
                // SAFETY: plain D3D12 fence creation on our live device.
                unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.ok()
            })
            .as_ref()
    }

    /// The list submissions end with ([`Mark`]); `None` if it could not be
    /// made, and then submissions are not checked.
    /// The mark the host submission in `slot` ends with, so up to
    /// `MAX_FLIGHTS_CAP` in-flight submissions never re-arm each other's mark.
    fn mark_for_slot(&self, slot: usize) -> Option<&Mark> {
        let slot = slot % MAX_FLIGHTS_CAP;
        self.marks[slot]
            .get_or_init(|| {
                Mark::new(self)
                    .inspect_err(|e| {
                        if slot == 0 {
                            tracing::warn!(error = %e, "no submission mark: submissions the host GPU drops go unseen");
                        } else {
                            tracing::warn!(slot, error = %e, "no submission mark for flight slot");
                        }
                    })
                    .ok()
            })
            .as_ref()
    }

    fn mark(&self) -> Option<&Mark> {
        self.mark_for_slot(0)
    }

    /// After a submission that did not run to its mark: what it drew is
    /// missing. If the queue no longer runs work, a new queue replaces it,
    /// and the next present makes its swap chain on that one. Under the
    /// submission lock.
    fn lost(&self, submitted: &mut u64, mark: &Mark) {
        let lost = LOST[0].fetch_add(1, Ordering::Relaxed) + 1;
        // A lane that held a lock of an emulated 64-bit atomic when the GPU
        // ended its shader never frees it (`mangrove_shader::emit`, "Atomic
        // locks"): free them all before anything else runs.
        let freed = crate::shadow::free_atomic_locks();
        if freed > 0 {
            tracing::warn!(
                freed,
                "atomic locks left taken by the ended submission freed"
            );
        }
        if self.runs(submitted, mark) {
            if lost.is_power_of_two() {
                tracing::warn!(
                    lost,
                    "the host GPU ended a submission before it finished, and what it drew is missing \
                     (under D3DMetal, macOS ends a command buffer when the GPU locks up, as on a draw \
                     that holds it too long, or takes a page fault)"
                );
            }
            return;
        }
        if let Err(e) = self.replace_queue() {
            fail(format_args!(
                "the host queue stopped running work, and no new queue could be made: {e}"
            ));
        }
        if !self.runs(submitted, mark) {
            fail(format_args!(
                "the host queue stopped running work, and a new queue does not run it either"
            ));
        }
        let queues = LOST[1].fetch_add(1, Ordering::Relaxed) + 1;
        if queues.is_power_of_two() {
            tracing::warn!(
                lost,
                queues,
                "the host queue stopped running work after the GPU ended a submission \
                 (macOS ignores what is submitted to it): moved to a new queue"
            );
        }
    }

    /// Whether the queue runs work: the mark alone, as a submission of its
    /// own. Under the submission lock.
    fn runs(&self, submitted: &mut u64, mark: &Mark) -> bool {
        *submitted += 1;
        SUBMISSIONS_BEGUN.store(*submitted, Ordering::Release);
        mark.arm(*submitted);
        let queue = self.queue();
        // SAFETY: a closed list; the fence and event are ours.
        unsafe {
            calls::call(calls::Path::Mark, 1);
            calls::submission(calls::Path::Mark);
            queue.ExecuteCommandLists(&[mark.list()]);
            let waited = queue
                .Signal(&self.fence, *submitted)
                .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
            match waited {
                Ok(()) => self.wait_for(*submitted),
                Err(e) => tracing::warn!(error = %e, "host check not waited for"),
            }
        }
        mark.saw(*submitted)
    }

    /// A new direct queue in place of the current one. Under the submission
    /// lock, so no submission is on the old queue.
    fn replace_queue(&self) -> windows::core::Result<()> {
        // SAFETY: plain object creation.
        let queue: ID3D12CommandQueue = unsafe {
            self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
        }?;
        *self.queue.lock().unwrap_or_else(|e| e.into_inner()) = queue;
        Ok(())
    }

    /// With `MANGROVE_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                    #[cfg(feature = "diagnostics")]
                    for name in names.iter().filter(|_| what == "inside freed") {
                        text.push_str(&crate::resource::life::of(name));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // The nodes, oldest list first, and which run each is.
            let mut nodes = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                nodes.push(p);
                node = p.pNext;
            }
            let index: Vec<Option<usize>> = nodes
                .iter()
                .map(|p| runs.iter().position(|r| r.is_node(p)))
                .collect();
            if let Some(last) = nodes.last()
                && index.iter().all(Option::is_none)
            {
                let name = |w: windows::core::PCWSTR, a: *const u8| {
                    let w = (!w.is_null()).then(|| w.to_string().unwrap_or_default());
                    let a = (!a.is_null()).then(|| {
                        std::ffi::CStr::from_ptr(a.cast())
                            .to_string_lossy()
                            .into_owned()
                    });
                    format!("{w:?}/{a:?}")
                };
                tracing::warn!(
                    nodes = nodes.len(),
                    last_pointer = ?last.pCommandList.as_ref().map(|l| l.as_raw()),
                    last_names = %name(last.pCommandListDebugNameW, last.pCommandListDebugNameA),
                    "no breadcrumb node named one of our lists"
                );
            }
            // Every list's progress (done/count), in the runtime's order.
            let progress: Vec<String> = nodes
                .iter()
                .zip(&index)
                .map(|(p, index)| {
                    let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                    format!("{done}/{} {index:?}", p.BreadcrumbCount)
                })
                .collect();
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            for (p, index) in nodes.iter().zip(&index) {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let run = index.map(|i| runs[i]);
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = run.map_or_else(Vec::new, |r| {
                        let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    } else if let Some(r) = run {
                        let pipelines = r.pipelines.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A slot of CPU-only views, valid until it is recorded.
    pub(crate) fn cpu_view(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_cpu_view.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a live heap.
        let mut handle = unsafe { self.cpu_views.GetCPUDescriptorHandleForHeapStart() };
        handle.ptr += (slot * self.cpu_view_size) as usize;
        handle
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let mut handle = self.dsvs.GetCPUDescriptorHandleForHeapStart();
            handle.ptr += (slot * self.dsv_size) as usize;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    ..Default::default()
                };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC {
                                Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                                Count: STAMPS,
                                NodeMask: 0,
                            },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran);
    /// `None` when its timestamps did not advance (D3DMetal reads them all
    /// as 0, at a frequency of 60).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Option<Vec<(f64, String)>> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Some(Vec::new());
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE {
            Begin: 0,
            End: (count + 1) * 8,
        };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Some(Vec::new());
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        if count > 0 && stamps.windows(2).all(|w| w[0] == w[1]) {
            return None;
        }
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (
                    ticks as f64 * 1e3 / frequency.max(1) as f64,
                    notes[i].0.chars().take(300).collect(),
                )
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        Some(times)
    }

    /// Whether `node` of the device-removed data (its breadcrumbs) is this
    /// list.
    fn is_node(&self, node: &D3D12_AUTO_BREADCRUMB_NODE) -> bool {
        // SAFETY: only the pointer and the name text are read: the pointer is
        // compared, never used, and the name is the runtime's copy.
        let (pointer, wide, ansi) = unsafe {
            (
                node.pCommandList.as_ref().map(|l| l.as_raw() as usize),
                (!node.pCommandListDebugNameW.is_null())
                    .then(|| node.pCommandListDebugNameW.to_string().unwrap_or_default()),
                (!node.pCommandListDebugNameA.is_null()).then(|| {
                    std::ffi::CStr::from_ptr(node.pCommandListDebugNameA.cast())
                        .to_string_lossy()
                        .into_owned()
                }),
            )
        };
        let (pointers, name) = (identities(&self.list), list_name(self.id));
        node_is_list(pointer, wide.as_deref(), &pointers, &name)
            || node_is_list(None, ansi.as_deref(), &pointers, &name)
    }

    pub(crate) fn close(&self) {
        self.flush_direct_backs();
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count =
                (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list
                    .ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        self.textures_back();
        self.widen_close();
        self.hoisted_clamps_close();
        self.end_marker();
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        let DeferredReset {
            texture_backs,
            holds,
            spent_uploads,
            spent_snapshots,
        } = {
            let mut deferred = self.deferred();
            deferred.reset_keeping_capacity()
        };
        // Drop synchronous holds (e.g. list-owned `Upload` memory unregistering
        // shadows and guards) outside the deferred lock, before submission prep.
        drop(holds);
        if !spent_uploads.is_empty() {
            release_later(Box::new(spent_uploads));
        }
        if !spent_snapshots.is_empty() {
            release_later(Box::new(spent_snapshots));
        }
        self.states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.copies
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.widened_writes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let mut pending = self
            .widened_pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pending.events.clear();
        pending.writes.clear();
        drop(pending);
        self.widened_sources
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.widened_ready
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.widened_states
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        {
            // The hang note may still hold the set: a new one, not a copy.
            reset_pipelines(&mut self.pipelines.lock().unwrap_or_else(|e| e.into_inner()));
        }
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.targets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        #[cfg(feature = "diagnostics")]
        self.timed.lock().unwrap_or_else(|e| e.into_inner()).take();
        self.trim_scratch();
        let clamp_groups = self.reset_hoisted_clamps();
        self.reset_inline_arguments();
        self.marked.store(false, Ordering::Relaxed);
        self.work.store(0, Ordering::Relaxed);
        let mut allocator = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
        let fresh = allocator_refresh(&mut allocator, &ALLOCATOR_TRIMS[0]);
        // SAFETY: the list is not executing; a fresh allocator is new and
        // empty.
        let reset = unsafe {
            (if fresh { Ok(()) } else { allocator.0.Reset() })
                .and_then(|()| self.list.Reset(&allocator.0, None))
        };
        drop(allocator);
        if let Err(e) = reset {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        // Recycle readback buffers only once the command allocator and list
        // have reset cleanly so no live command list still references them.
        for back in texture_backs {
            back.recycle();
        }
        // Close returned submitted group output to COMMON (or left it in
        // COMMON with narrow barriers). An unsubmitted list ran no moves.
        // Only after Reset can a different list record into these buffers.
        recycle_clamp_group_buffers(clamp_groups);
        self.changed_deferred();
    }

    /// Bumps the list's texture/state mutation epoch whenever a recorded
    /// transition or twin copy/write changes what subsequent texture
    /// descriptor preparation would need to do.
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// Bumps both the deferred-dedup epoch and texture/state epoch when
    /// deferred refresh/slot sets are cleared (`reset` or title copy).
    fn changed_deferred(&self) {
        let next = next_epoch();
        self.deferred_epoch.store(next, Ordering::Relaxed);
        self.epoch.store(next, Ordering::Relaxed);
    }

    /// Monotonic epoch of the last texture/state or reset mutation on this list.
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Monotonic epoch of the last deferred refresh/slot invalidation on this list.
    pub(crate) fn deferred_epoch(&self) -> u64 {
        self.deferred_epoch.load(Ordering::Relaxed)
    }

    /// Number of deferred submission-time steps currently queued on this list.
    pub(crate) fn deferred_steps(&self) -> usize {
        self.deferred().copies.len()
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    /// A depth texture with a writable twin (`crate::twin`) has the side
    /// the use needs brought up to date first; unordered access moves the
    /// twin, not the depth texture (nothing returned).
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(ID3D12Resource, u32)> {
        // One host texture for the whole move (`crate::resource::evict` may
        // give it up meanwhile; this list then holds it).
        let copy = self.host_copy(resource)?;
        // Unordered access through the twin skips `track` below.
        copy.note_state(wanted);
        if let Some(Some(twin)) = copy.twin.get()
            && crate::twin::route(self, &copy, twin, wanted)
        {
            return None;
        }
        let wanted = copy.legal_state(wanted);
        // Cloned (two calls into the host) only for a barrier.
        self.track(&copy, wanted)
            .map(|before| (copy.texture.clone(), before))
    }

    /// `resource`'s host texture ([`crate::resource::host_copy`]), as the
    /// list last had it if that still stands (`crate::list_copies`): no
    /// lock or reference shared with other threads.
    pub(crate) fn host_copy(
        &self,
        resource: crate::object::This,
    ) -> Option<crate::list_copies::CopyRef<'_>> {
        if !crate::list_copies::on() {
            return crate::resource::host_copy(resource).map(crate::list_copies::CopyRef::Own);
        }
        let mut copies = self.copies.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: cleared only by `reset`, after the list's last submission
        // and never while a call records into it, which the answer does
        // not outlive.
        unsafe { copies.get(resource) }
    }

    /// [`HostList::host_copy`]'s answer if the list has one that still
    /// stands, without asking the resource (nothing is made).
    pub(crate) fn host_copy_held(
        &self,
        resource: crate::object::This,
    ) -> Option<crate::list_copies::CopyRef<'_>> {
        let copies = self.copies.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: as in `host_copy`.
        unsafe { copies.held(resource) }
    }

    /// The list's state for host texture `copy` becomes `wanted` (a legal
    /// one): the state it leaves, if that is a change. Nothing for the
    /// list's first use (its prelude moves the texture there).
    fn track(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> Option<u32> {
        copy.note_state(wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                copy.note_used();
                if !self.ours.load(Ordering::Relaxed) {
                    copy.stamp();
                }
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    copy.bump_transition_gen();
                    self.changed_something();
                    Some(before)
                } else {
                    None
                }
            }
        }
    }

    /// [`HostList::transition`] for a host texture of ours (a twin's
    /// plane), returning the raw before/after [`TextureState`] pair when a
    /// barrier is needed.
    pub(crate) fn move_texture_states(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: TextureState,
    ) -> Option<(TextureState, TextureState)> {
        let wanted = copy.legal_state(wanted.0);
        let before = self.track(copy, wanted)?;
        Some((TextureState(before), TextureState(wanted)))
    }

    /// [`HostList::transition`] for a host texture of ours (a twin's
    /// plane), without twins: the barrier to record, if one is needed.
    pub(crate) fn move_texture(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> Option<D3D12_RESOURCE_BARRIER> {
        let (before, after) = self.move_texture_states(copy, TextureState(wanted))?;
        Some(transition(
            &copy.texture,
            D3D12_RESOURCE_STATES(before.0 as i32),
            D3D12_RESOURCE_STATES(after.0 as i32),
        ))
    }

    /// A use of the depth texture `depth` (with a twin) needing `side`
    /// (`crate::twin::DEPTH` or `TWIN`): whether a copy must be recorded
    /// now (true: into the depth texture). The list's first use is the
    /// prelude's to prepare.
    pub(crate) fn twin_use(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        side: u8,
        writes: bool,
        whole: bool,
        stores: bool,
    ) -> Option<bool> {
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        match twins.entry(std::sync::Arc::as_ptr(depth) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                let u = v.insert(crate::twin::Use::new(depth, side, writes, whole));
                if stores {
                    u.store();
                }
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = o.get().last();
                let copy = o.get_mut().again(side, writes, whole);
                if stores {
                    o.get_mut().store();
                }
                if copy.is_some() || o.get().last() != before {
                    depth.bump_transition_gen();
                    self.changed_something();
                }
                copy
            }
        }
    }

    /// The list is one of ours (uploads): what it uses is no use of the
    /// title's.
    pub(crate) fn set_ours(&self) {
        self.ours.store(true, Ordering::Relaxed);
    }

    /// What the list's shaders write from now until the guard goes is
    /// written by a program using title memory (`uses`) or not.
    pub(crate) fn writer_uses_memory(&self, uses: bool) -> impl Drop + '_ {
        struct Reset<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Relaxed);
            }
        }
        self.memory_writer.store(uses, Ordering::Relaxed);
        Reset(&self.memory_writer)
    }

    /// Marks title texture `resource` as GPU-written on this command list so
    /// eligible 2D textures (`MANGROVE_TEXTURE_BACK`) are copied into a readback
    /// buffer when the list closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if crate::texback::wanted(resource) {
            self.register_texture_back(resource);
        }
    }

    /// A draw or clear writes title render target `resource`: copied back as
    /// [`Self::texture_written`] copies, and also if it is the phone camera's
    /// photo target with `MANGROVE_TEXTURE_BACK=...,photo`
    /// ([`crate::texback::render_target_wanted`]): the title's CPU encodes
    /// the photo from that texture's title memory.
    pub(crate) fn render_target_written(&self, resource: crate::object::This) {
        if crate::texback::wanted(resource) || crate::texback::render_target_wanted(resource) {
            self.register_texture_back(resource);
        }
    }

    fn register_texture_back(&self, resource: crate::object::This) {
        let mut deferred = self.deferred();
        if !deferred
            .back_wanted
            .iter()
            .any(|target| target.owner() == resource as usize)
            && let Some(target) = crate::texback::Target::new(resource)
        {
            deferred.back_wanted.push(target);
        }
    }

    /// Whether this command list has recorded GPU-to-CPU texture readbacks.
    #[allow(dead_code)]
    pub(crate) fn has_texture_backs(&self) -> bool {
        !self.deferred().texture_backs.is_empty()
    }

    /// Destination title-memory ranges `[start, end)` updated when this command
    /// list's GPU-to-CPU texture readbacks land.
    #[allow(dead_code)]
    pub(crate) fn texture_back_ranges(&self) -> Vec<(usize, usize)> {
        self.deferred()
            .texture_backs
            .iter()
            .map(crate::texback::Back::range)
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn texture_back_raw_ptrs_for_test(&self) -> Vec<usize> {
        self.deferred()
            .texture_backs
            .iter()
            .map(crate::texback::Back::raw_resource_ptr)
            .collect()
    }

    /// Before the list closes: copies eligible GPU-written textures into host
    /// readback buffers (`crate::texback::record`).
    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for target in wanted {
            if !target.is_valid() {
                continue;
            }
            if let Some(barrier) = self.move_texture(&target.copy, COPY_SOURCE) {
                // SAFETY: open command list and valid resource transition.
                unsafe { self.list.ResourceBarrier(&[barrier]) };
            }
            if let Some(back) = crate::texback::record(self, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn keep_upload_for_test(&self, upload: ID3D12Resource) {
        self.deferred().uploads.push(upload);
    }

    /// A copy of ours replaced the compute root signature and pipeline.
    pub(crate) fn need_rebind(&self) {
        self.rebind.store(true, Ordering::Relaxed);
    }

    /// Whether the list's compute root signature and pipeline must be set
    /// again (once).
    pub(crate) fn take_rebind(&self) -> bool {
        self.rebind.swap(false, Ordering::Relaxed)
    }

    /// A widened SRV is about to be read by this list. A view first made after
    /// an earlier barrier also needs the writes retained since this list began.
    pub(crate) fn mark_widened_read(&self, buffer: &ID3D12Resource) {
        let key = buffer.as_raw() as usize;
        let ready = self
            .widened_ready
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&key);
        if !ready {
            self.sync_widened();
        }
        // Reads need no transition: a cached view is either still common or
        // was left shader-readable by its last widening copy.
    }

    /// A UAV wrote a shadow range that may feed a widened SRV after a later
    /// buffer barrier. Keep writes even before the first widened view exists.
    pub(crate) fn mark_widened_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        if !crate::under_wine() || len == 0 {
            return;
        }
        self.widened_pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .events
            .push(WidenedEvent::Write((shadow.clone(), address, len)));
    }

    /// A heap-indexing shader may write through any of this heap's current
    /// UAV views. Its ranges are read at the barrier, not while binding.
    pub(crate) fn mark_widened_heap(&self, heap: &std::sync::Arc<crate::bindless::Viewed>) {
        if !crate::under_wine() {
            return;
        }
        self.widened_pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .events
            .push(WidenedEvent::Heap(heap.clone()));
    }

    /// Keeps an exact source shadow's arena slice alive until the list resets.
    pub(crate) fn keep_shadow(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let mut sources = self
            .widened_sources
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !sources
            .iter()
            .any(|other| std::sync::Arc::ptr_eq(shadow, other))
        {
            sources.push(shadow.clone());
        }
    }

    /// After the title's buffer/UAV barrier, widen the shadow ranges written
    /// before it so later SRVs in this submission see the UAV output.
    pub(crate) fn sync_widened(&self) {
        let mut pending = self
            .widened_pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let WidenedPending { events, writes } = &mut *pending;
        // A heap event becomes the UAV ranges the heap's views reach now.
        // Every event of a heap expands to the same ranges (read now), and
        // the last one's copies come after, so over, the earlier ones'.
        let last = last_heap_events(events);
        for (i, event) in events.drain(..).enumerate() {
            match event {
                WidenedEvent::Write(write) => writes.push(write),
                WidenedEvent::Heap(heap) => {
                    if last.get(&(std::sync::Arc::as_ptr(&heap) as usize)) == Some(&i) {
                        if let Some(cached) = crate::bindless::unordered_writes(&heap) {
                            writes.extend(cached.iter().cloned());
                        } else {
                            crate::bindless::widened_writes_into(&heap, writes);
                        }
                    }
                }
            }
        }
        if !crate::shadow::WIDENED_ANY.load(Ordering::Acquire) {
            self.widened_writes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .append(writes);
            return;
        }
        let mut ready = self.widened_ready.lock().unwrap_or_else(|e| e.into_inner());
        if writes.is_empty()
            && crate::shadow::widened_all()
                .iter()
                .all(|view| ready.contains(&(view.buffer.as_raw() as usize)))
        {
            return;
        }
        let mut history = self
            .widened_writes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if history.is_empty() && writes.is_empty() {
            return;
        }
        // Writes a failed widening leaves stay for the next barrier.
        let Some(views) = crate::widened::sync(self, &history, writes, &ready) else {
            return;
        };
        history.append(writes);
        ready.extend(views);
    }

    /// The widened history (address, bytes per write), where the history
    /// and the buffer of writes not widened yet are, and whether anything
    /// waits for a barrier (tests).
    #[cfg(test)]
    pub(crate) fn widened_state(&self) -> (Vec<(usize, usize)>, *const u8, *const u8, bool) {
        let history = self
            .widened_writes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let pending = self
            .widened_pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        (
            history.iter().map(|&(_, at, len)| (at, len)).collect(),
            history.as_ptr().cast(),
            pending.writes.as_ptr().cast(),
            !pending.events.is_empty() || !pending.writes.is_empty(),
        )
    }

    /// Moves widened buffers into the unordered state for widening copies.
    pub(crate) fn widen_begin_all(&self, buffers: &[ID3D12Resource]) {
        for buffer in buffers {
            self.widen_state(buffer, BufferState::UnorderedAccess);
        }
    }

    /// Widening copies are complete; later shaders read these buffers.
    pub(crate) fn widen_end_all(&self, buffers: &[ID3D12Resource]) {
        for buffer in buffers {
            self.widen_state(buffer, BufferState::ShaderRead);
        }
    }

    fn widen_state(&self, buffer: &ID3D12Resource, wanted: BufferState) {
        let key = buffer.as_raw() as usize;
        let mut states = self
            .widened_states
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let before = states
            .get(&key)
            .map_or(BufferState::Common, |(_, state)| *state);
        if before == wanted {
            return;
        }
        states.insert(key, (buffer.clone(), wanted));
        drop(states);
        self.keep(buffer);
        self.buffer_barrier(buffer, before, wanted);
    }

    /// Returns widened buffers to common so the CPU can refresh them before
    /// the next submission.
    fn widen_close(&self) {
        let mut history = self
            .widened_writes
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let used = history.len();
        empty_widened(&mut history, used);
        drop(history);
        let mut pending = self
            .widened_pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pending.events.clear();
        empty_widened(&mut pending.writes, used);
        drop(pending);
        self.widened_ready
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let states = std::mem::take(
            &mut *self
                .widened_states
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        for (_, (buffer, before)) in states {
            if before != BufferState::Common {
                self.buffer_barrier(&buffer, before, BufferState::Common);
            }
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with.
    fn prelude(&self, detect_uav_to_srv: bool) -> Option<(ID3D12CommandList, bool)> {
        // Depth textures and their twins first, from their real states and
        // back: the side each first use needs, made newer.
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let copies = crate::twin::at_submission(twins.values());
        drop(twins);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies start from the real states, then the list's moves from
        // them; only after both do they become the states the list leaves.
        let mut uav_to_srv = false;
        let mut moves = || -> Vec<(&ID3D12Resource, TextureState, TextureState)> {
            states
                .values()
                .filter_map(|(first, _, copy)| {
                    let real = copy.state.load(Ordering::Relaxed);
                    (real != *first).then(|| {
                        uav_to_srv |= detect_uav_to_srv
                            && real == D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32
                            && *first & D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE.0 as u32 != 0;
                        (&copy.texture, TextureState(real), TextureState(*first))
                    })
                })
                .collect()
        };
        let left = || {
            for (_, last, copy) in states.values() {
                copy.state.store(*last, Ordering::Relaxed);
            }
        };
        let (clamp_budget, clamp_buffers, pending_clamps) = {
            let clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
            if clamps.pending.is_empty() {
                (0, Vec::new(), Vec::new())
            } else {
                (
                    clamps.budget_gpu,
                    clamps.touched_buffers(),
                    clamps.pending.clone(),
                )
            }
        };
        if copies.is_empty()
            && pending_clamps.is_empty()
            && states
                .values()
                .all(|(first, _, copy)| copy.state.load(Ordering::Relaxed) == *first)
        {
            left();
            return None;
        }
        // The two kinds of prelude below record through this one closure.
        let mut record = |allocator: &ID3D12CommandAllocator,
                          list: &ID3D12GraphicsCommandList,
                          list7: Option<&ID3D12GraphicsCommandList7>,
                          fresh: bool| unsafe {
            // SAFETY: the allocator's last list has run (a pooled one's
            // submission passed its fence; a list's own one ran before the
            // list's reset, and every submission is waited for); the
            // textures are live.
            let raw = RawList(list);
            (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| {
                list.Reset(allocator, None)?;
                for (depth, to_depth) in &copies {
                    let Some(Some(twin)) = depth.twin.get() else {
                        continue;
                    };
                    // From each texture's real state to the copy's and back.
                    let mut back: Vec<(ID3D12Resource, TextureState, TextureState)> = Vec::new();
                    twin.copy(&raw, depth, *to_depth, &mut |t, wanted| {
                        let real = t.state.load(Ordering::Relaxed);
                        let wanted = t.legal_state(wanted.0);
                        (real != wanted).then(|| {
                            back.push((
                                t.texture.clone(),
                                TextureState(wanted),
                                TextureState(real),
                            ));
                            (TextureState(real), TextureState(wanted))
                        })
                    });
                    if !back.is_empty() {
                        let barriers: Vec<_> = back.iter().map(|(r, b, a)| (r, *b, *a)).collect();
                        raw.texture_barriers(&barriers);
                    }
                }
                let barriers = moves();
                if !barriers.is_empty() {
                    raw.texture_barriers(&barriers);
                }
                if !pending_clamps.is_empty() {
                    crate::indirect::record_batch(
                        list,
                        list7,
                        clamp_budget,
                        &clamp_buffers,
                        &pending_clamps,
                        &mut |len| self.scratch(len),
                    );
                }
                list.Close()
            })
        };
        // With `MANGROVE_PRELUDE_POOL=1`: a prelude of the shared pool,
        // given back when this submission has run ([`prelude_pool_sent`]).
        if prelude_pool() {
            let (allocator, list, list7, made) = take_prelude();
            let prelude7 = self.narrow_clamp_sync().then_some(list7.as_ref()).flatten();
            let recorded = record(&allocator, &list, prelude7, made);
            left();
            if let Err(e) = recorded {
                fail(format_args!("a host state prelude did not record ({e})"));
            }
            let out = list.cast::<ID3D12CommandList>().ok();
            PRELUDE_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((allocator, list, list7, u64::MAX));
            return out.map(|list| (list, uav_to_srv));
        }
        let Some((allocator, list)) = self.prelude.as_ref() else {
            fail(format_args!("no host list for a state prelude"));
        };
        let mut allocator = allocator.lock().unwrap_or_else(|e| e.into_inner());
        let fresh = allocator_refresh(&mut allocator, &ALLOCATOR_TRIMS[1]);
        let prelude7 = self.narrow_clamp_sync_prelude();
        let recorded = record(&allocator.0, list, prelude7, fresh);
        drop(allocator);
        left();
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok().map(|list| (list, uav_to_srv))
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if dred_on() {
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps()
                && at < STAMPS - 1
            {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            traced(&what);
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list
                    .SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
        }
    }

    /// With `MANGROVE_GPU_TIMING_CUTS`: whether a draw or dispatch of `key`
    /// (`crate::timing_cuts::key`) belongs in a host list after this one,
    /// which runs another kind or pipeline.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn timed_cuts(&self, (key, compute): (usize, bool)) -> bool {
        let timed = self.timed.lock().unwrap_or_else(|e| e.into_inner());
        crate::timing_cuts::cuts(timed.as_ref(), key, compute)
    }

    /// Counts a draw or dispatch of `key` about to be recorded into the
    /// list, whose kind and pipeline it gives the list if it is the first
    /// (`name`: the pipeline's shaders).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn timed_command(
        &self,
        (key, compute): (usize, bool),
        name: impl FnOnce() -> String,
    ) {
        let mut timed = self.timed.lock().unwrap_or_else(|e| e.into_inner());
        match timed.as_mut() {
            Some(t) => t.commands += 1,
            None => {
                *timed = Some(crate::timing_cuts::Timed {
                    key,
                    compute,
                    commands: 1,
                    name: name(),
                })
            }
        }
    }

    /// Takes back the last [`HostList::timed_command`]: its command went
    /// into the next host list after all (a cut for an indirect clamp).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn timed_command_moved(&self) {
        let mut timed = self.timed.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = timed.as_mut() {
            t.commands = t.commands.saturating_sub(1);
            if t.commands == 0 {
                *timed = None;
            }
        }
    }

    /// Notes a texture the list renders to or writes, in a listed frame.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_target(&self, resource: usize, by: &str) {
        let mut targets = self.targets.lock().unwrap_or_else(|e| e.into_inner());
        if !targets.iter().any(|t| t.0 == resource) {
            targets.push((resource, by.to_owned()));
        }
    }

    /// Notes a pipeline the list binds.
    fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            // Held by the hang note only between a submission and the
            // list's reset, which gives the list a set of its own.
            std::sync::Arc::make_mut(&mut pipelines).insert(name.to_owned());
        }
    }

    /// Keeps `pso` and `root` alive until the list is reset and records `name`,
    /// deduplicated per pipeline pointer until reset.
    /// With [`markers`] on: the commands from here to the next pipeline
    /// bound (or the end of the list) in a marker group named `name`, the
    /// title pipeline's shaders.
    pub(crate) fn mark_pipeline(&self, name: &str) {
        if !markers() {
            return;
        }
        self.end_marker();
        let text: Vec<u16> = name.encode_utf16().chain([0]).collect();
        const UNICODE: u32 = 0;
        // SAFETY: an open list; the text is copied when recorded.
        unsafe {
            self.list
                .BeginEvent(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
        };
        self.marked.store(true, Ordering::Relaxed);
    }

    fn end_marker(&self) {
        if self.marked.swap(false, Ordering::Relaxed) {
            // SAFETY: an open list with the group `mark_pipeline` began.
            unsafe { self.list.EndEvent() };
        }
    }

    pub(crate) fn bind_pipeline(
        &self,
        name: &str,
        pso: &ID3D12PipelineState,
        root: &ID3D12RootSignature,
    ) {
        {
            let mut deferred = self.deferred();
            if !deferred.bound_pipelines.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.defer_title_copy(Step::Copy(dst as usize, src as usize, len));
    }

    /// Moves bytes between overlapping title ranges at submission.
    pub(crate) fn defer_move(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.defer_title_copy(Step::Move(dst as usize, src as usize, len));
    }

    fn defer_title_copy(&self, step: Step) {
        let mut deferred = self.deferred();
        // What the copy writes is the title's again, whatever the list's
        // shaders were declared to write there before it.
        if let Step::Copy(dst, _, len) | Step::Move(dst, _, len) = step {
            deferred.written.remove(dst, dst.saturating_add(len));
        }
        deferred.copies.push(step);
        deferred.has_title_copy = true;
        deferred.refreshed.clear();
        deferred.slots.clear();
        deferred.filled_scratch.clear();
        deferred.snapshots.clear();
        self.changed_deferred();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        deferred.has_footprint_upload = true;
        deferred
            .copies
            .push(Step::Fill(dst as usize, src as usize, len));
    }

    /// Host GPU address of scratch memory holding `len` bytes from `src` as of
    /// submission, reused across draws until a title copy or list reset.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        if let Some(&gpu) = self.deferred().filled_scratch.get(&key) {
            return Some(gpu);
        }
        let (buffer, at, gpu, to) = self.scratch_in(len, 256)?;
        if self.copy_in_place(&buffer, at, src as usize, len as usize) {
            self.deferred().filled_scratch.insert(key, gpu);
            return Some(gpu);
        }
        // `MANGROVE_FILL_AT_CLOSE`: memory the console GPU only reads is
        // copied now, on the recording thread, instead of at submission.
        if self.fill_at_close(to as usize, src as usize, len as usize) {
            self.deferred().filled_scratch.insert(key, gpu);
            return Some(gpu);
        }
        let mut deferred = self.deferred();
        deferred
            .copies
            .push(Step::Fill(to as usize, src as usize, len as usize));
        deferred.filled_scratch.insert(key, gpu);
        Some(gpu)
    }

    /// Scratch memory holding `len` bytes of title memory from `src` as of
    /// this place among the list's steps at submission, for a constant view
    /// in a table (`crate::rewritten`): the buffer and the offset in it,
    /// reused by later passes until a title copy or list reset.
    pub(crate) fn snapshot(&self, src: u64, len: u64) -> Option<(ID3D12Resource, u64)> {
        let key = (src as usize, len as usize);
        if let Some((buffer, at)) = self.deferred().snapshots.get(&key) {
            return Some((buffer.clone(), *at));
        }
        let (buffer, at, _, to) = self.scratch_in(len, 256)?;
        if self.copy_in_place(&buffer, at, src as usize, len as usize) {
            self.deferred().snapshots.insert(key, (buffer.clone(), at));
            crate::rewritten::snapshot_taken(len);
            return Some((buffer, at));
        }
        // `MANGROVE_FILL_AT_CLOSE`: as in [`Self::fill_scratch`]. No title
        // copy can write such memory, so nothing of `crate::rewritten`
        // needs the step either.
        if self.fill_at_close(to as usize, src as usize, len as usize) {
            self.deferred().snapshots.insert(key, (buffer.clone(), at));
            crate::rewritten::snapshot_taken(len);
            return Some((buffer, at));
        }
        let mut deferred = self.deferred();
        deferred
            .copies
            .push(Step::Snapshot(to as usize, src as usize, len as usize));
        deferred.snapshots.insert(key, (buffer.clone(), at));
        crate::rewritten::snapshot_taken(len);
        Some((buffer, at))
    }

    /// `MANGROVE_FILL_AT_CLOSE` (with `MANGROVE_GPU_ACCESS_PROOF=1`): copies
    /// `len` bytes of title memory at `src` into the list's scratch memory at
    /// `to` now, if the console labels `src` GPU execute-read: no shader,
    /// title copy or flight writes it, so no ordering step is needed and the
    /// copy leaves the submission's preparation. Whether the list needs no
    /// fill step. With `=check` it also copies, then leaves a step that
    /// compares the bytes at submission against the close-time copy and counts
    /// differences (the title wrote the constants after recording the draw),
    /// and the caller pushes its fill as before: false then.
    fn fill_at_close(&self, to: usize, src: usize, len: usize) -> bool {
        let mode = crate::gpu_access::fill_mode();
        if mode == crate::gpu_access::Fill::Off || !crate::gpu_access::in_execute_read(src, len) {
            return false;
        }
        copy_mapped(to as *mut u8, src as *const u8, len, false);
        crate::gpu_access::note_filled_at_close(len);
        if mode == crate::gpu_access::Fill::Check {
            self.deferred().copies.push(Step::Host(Box::new(move || {
                crate::gpu_access::check_filled(to, src, len);
            })));
            return false;
        }
        true
    }

    /// A constant view in a table reads `[address, address + len)` in its
    /// buffer's host copy from this place among the list's steps on
    /// (`crate::rewritten`).
    pub(crate) fn defer_constant(&self, address: usize, len: usize) {
        self.deferred().copies.push(Step::Constant(address, len));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset. Whether
    /// the list had not asked for the range since its last title copy.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) -> bool {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        let asked = deferred.refreshed.insert(key);
        if asked {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
        asked
    }

    /// Shaders of the command being recorded write `[address, address +
    /// len)` of `copy`, a host copy over direct title memory: copied back on
    /// the GPU before the next command ([`HostList::flush_direct_backs`]).
    pub(crate) fn note_direct_back(
        &self,
        copy: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        self.deferred()
            .direct_backs
            .push((copy.clone(), address, len));
    }

    /// Before a command, or the list's end: what shaders of the commands
    /// before wrote into host copies over direct title memory goes into the
    /// spans' buffers on the GPU, in the list's order, so that direct readers
    /// after it (a draw reading the vertices a typed view's compute pass
    /// wrote, mt283's faces) see it. The copy's own copy-back at the landing
    /// writes the same bytes again.
    pub(crate) fn flush_direct_backs(&self) {
        let backs = {
            let mut d = self.deferred();
            if d.direct_backs.is_empty() {
                return;
            }
            std::mem::take(&mut d.direct_backs)
        };
        // The copies ordered with the list's dispatches around them: a UAV
        // barrier alone does not order them on D3DMetal
        // ([`HostList::copy_barrier`]).
        self.copy_barrier();
        for (copy, address, len) in backs {
            let (at, end) = (address as u64, (address + len) as u64);
            let Some(span) =
                crate::shadow::find_aliased_covering(at, end).filter(|s| s.is_aliased())
            else {
                crate::direct::note_copy_back(false, len);
                continue;
            };
            // SAFETY: an open list; live buffers holding both ranges.
            unsafe {
                self.list.CopyBufferRegion(
                    &span.buffer,
                    span.offset(at),
                    &copy.buffer,
                    copy.offset(at),
                    len as u64,
                );
            }
            self.keep(&span.buffer);
            self.keep(&copy.buffer);
            crate::direct::note_copy_back(true, len);
        }
        self.copy_barrier();
    }

    /// `[at, at + len)` of host copy `copy` over direct title memory takes
    /// the span's bytes on the GPU, here in the list's order: shaders wrote
    /// them directly after the copy was refreshed on the CPU
    /// (`Shadow::refresh`, `crate::direct::written_recently`).
    pub(crate) fn copy_from_span(
        &self,
        copy: &std::sync::Arc<crate::shadow::Shadow>,
        at: usize,
        len: usize,
    ) {
        let (a, end) = (at as u64, (at + len) as u64);
        let Some(span) = crate::shadow::find_aliased_covering(a, end).filter(|s| s.is_aliased())
        else {
            return;
        };
        let len = (len as u64).min(copy.left(a));
        if len == 0 {
            return;
        }
        self.copy_barrier();
        // SAFETY: an open list; live buffers holding both ranges.
        unsafe {
            self.list.CopyBufferRegion(
                &copy.buffer,
                copy.offset(a),
                &span.buffer,
                span.offset(a),
                len,
            );
        }
        self.copy_barrier();
        self.keep(&copy.buffer);
        self.keep(&span.buffer);
        crate::direct::note_copy_from_span(len);
    }

    /// Brings the buffer range of the view currently in `index` up to date
    /// when the list is submitted, once until a title write intervenes.
    ///
    /// Measuring: one step per slot a table draw reads (the set above keeps
    /// repeats out), timed with the refreshes in `StepRefreshUs`, and a slot
    /// whose buffer is clean adds nothing to the batch.
    pub(crate) fn defer_slot(&self, viewed: &std::sync::Arc<crate::bindless::Viewed>, index: u32) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(viewed) as usize, index);
        if deferred.slots.insert(key) {
            deferred.copies.push(Step::Slot(viewed.clone(), index));
        }
    }

    /// Runs `remake` when the list is submitted, at this place among its
    /// steps: it makes again the slots of a table made afresh that the title
    /// rewrote since the list recorded them, and gives its argument the
    /// buffer ranges their views read, to be brought up to date.
    pub(crate) fn defer_table(
        &self,
        remake: impl Fn(&mut dyn FnMut(&std::sync::Arc<crate::shadow::Shadow>, usize, usize))
        + Send
        + 'static,
    ) {
        self.deferred().copies.push(Step::Table(Box::new(remake)));
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run
    /// (`marked`: the pages they mark).
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
        marked: bool,
    ) {
        let memory = self.memory_writer.load(Ordering::Relaxed);
        {
            let mut deferred = self.deferred();
            deferred.has_gpu_writes = true;
            let step_idx = deferred.copies.len() as u32;
            deferred
                .copies
                .push(Step::GpuWrite(shadow.clone(), address, len, marked, memory));
            deferred.gpu_write_steps.push(step_idx);
            if crate::rewritten::enabled() {
                deferred
                    .written
                    .insert(address, address.saturating_add(len), 0);
            }
        }
        self.clamps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .note_write(address as u64, len as u64);
    }

    /// Notes that the list binds the view write bitmaps: its shaders may
    /// mark what they write ([`Self::marks_writes`]).
    pub(crate) fn note_marks(&self) {
        self.deferred().marks = true;
    }

    /// Notes that the list binds the title-memory write/read mark bitmap.
    pub(crate) fn note_memory_marks(&self) {
        self.deferred().memory_marks = true;
    }

    /// Whether the list declared, so far, that its shaders write a byte of
    /// `[address, address + len)`, with no title copy into that byte since:
    /// a snapshot of constants there, taken before the GPU runs, would miss
    /// what they wrote (`crate::rewritten`).
    pub(crate) fn shader_wrote(&self, address: u64, len: u64) -> bool {
        let (from, to) = (address as usize, address.saturating_add(len) as usize);
        self.deferred().written.overlaps(from, to)
    }

    /// Notes that an earlier command in this list may write arbitrary title
    /// buffers on the GPU (bindless heap UAVs or page-table memory writes).
    pub(crate) fn note_unknown_gpu_write(&self) {
        self.clamps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .note_unknown();
        self.deferred().unknown_other = true;
    }

    /// Notes that an inline indirect clamp was recorded in this list so later
    /// clamps stay inline and charge the list budget in recorded order (and
    /// none joins a clamp group recorded before it).
    pub(crate) fn note_inline_clamp(&self) {
        let mut clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
        clamps.hazard.note_inline();
        clamps.group = None;
    }

    /// Whether an indirect execution reading `[arguments, arguments + len)`
    /// (and optional 4-byte `count`) has no earlier conflicting GPU write or
    /// inline clamp in this list and may be clamped in `prelude`.
    #[cfg(test)]
    pub(crate) fn can_hoist_clamp(&self, arguments: u64, len: u64, count: Option<u64>) -> bool {
        self.clamp_blocker(arguments, len, count).is_none()
    }

    /// What keeps the clamp of an indirect execution reading
    /// `[arguments, arguments + len)` (and the 4-byte `count`) out of
    /// `prelude`: `None` if it may be hoisted there.
    pub(crate) fn clamp_blocker(
        &self,
        arguments: u64,
        len: u64,
        count: Option<u64>,
    ) -> Option<ClampBlock> {
        self.clamps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .hazard
            .blocker(arguments, len, count)
    }

    /// The list was started for a clamp the list before it could not
    /// hoist (`crate::list::cut_for_clamp`).
    pub(crate) fn mark_clamp_cut(&self) {
        self.clamps.lock().unwrap_or_else(|e| e.into_inner()).cut = true;
    }

    /// Whether a clamp this list cannot hoist is worth a new list of its
    /// own: always, unless this list was itself started for a clamp and
    /// took fewer than [`CUT_PAYS`] into its prelude before the next write
    /// blocked one. Such a cut bought nothing over clamping inline (one
    /// compute pass and one restarted render pass either way), and a title
    /// that writes before every execution would cut before every one, so
    /// the rest of the list clamps inline as before.
    pub(crate) fn clamp_cut_pays(&self) -> bool {
        let clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
        !clamps.cut || clamps.pending.len() >= CUT_PAYS
    }

    /// Allocates a 16-byte-aligned slice of `bytes` in this list's hoisted
    /// indirect argument arena and records its prelude clamp.
    pub(crate) fn enqueue_hoisted_clamp(
        &self,
        bytes: u64,
        make: impl FnOnce(u64) -> crate::indirect::PendingClamp,
    ) -> Option<(ID3D12Resource, u64)> {
        let budget_gpu = self.budget()?;
        let host = host()?;
        let mut clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, offset, dst_gpu) =
            clamps
                .arena
                .alloc(host, bytes, "hoisted indirect arguments")?;
        clamps.budget_gpu = budget_gpu;
        clamps.pending.push(make(dst_gpu));
        Some((buffer, offset))
    }

    /// Whether scoped Enhanced Barriers (`MANGROVE_CLAMP_SYNC=1`) are active
    /// for indirect clamps on this list.
    pub(crate) fn narrow_clamp_sync(&self) -> bool {
        crate::indirect::clamp_sync_enabled()
            && self.list7.is_some()
            // With the prelude pool the list keeps no `prelude7`: a pooled
            // prelude carries its own cast, and the record path takes it
            // from the pool.
            && (self.prelude7.is_some() || prelude_pool())
    }

    /// Cached `ID3D12GraphicsCommandList7` for `self.list` when narrow clamp
    /// sync is active.
    pub(crate) fn narrow_clamp_sync_list(&self) -> Option<&ID3D12GraphicsCommandList7> {
        self.narrow_clamp_sync()
            .then_some(self.list7.as_ref())
            .flatten()
    }

    /// Cached `ID3D12GraphicsCommandList7` for `self.prelude.1` when narrow
    /// clamp sync is active.
    pub(crate) fn narrow_clamp_sync_prelude(&self) -> Option<&ID3D12GraphicsCommandList7> {
        self.narrow_clamp_sync()
            .then_some(self.prelude7.as_ref())
            .flatten()
    }

    /// Bump-allocates a disjoint 16-byte-aligned inline argument slice from
    /// this list's inline scratch arena (zero WAR hazard across consecutive
    /// inline clamps in narrow sync mode).
    pub(crate) fn inline_argument_slice(&self, bytes: u64) -> Option<(ID3D12Resource, u64, u64)> {
        let host = host()?;
        let mut arena = self
            .inline_arguments
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        arena.alloc(host, bytes, "inline indirect arguments")
    }

    /// Transitions hoisted indirect argument buffers back to `COMMON` at the
    /// end of `list.list` so the list can be re-submitted or reset cleanly.
    /// Under narrow clamp sync the hoisted ones stay in `COMMON`, as do
    /// group passes' outputs ([`crate::indirect::record_group`]).
    fn hoisted_clamps_close(&self) {
        let narrow = self.narrow_clamp_sync();
        let buffers = {
            let mut clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
            clamps.group = None;
            // The group passes' outputs a pass left readable (none narrow).
            let mut buffers: Vec<ID3D12Resource> = clamps
                .group_chunks
                .iter_mut()
                .filter_map(|c| std::mem::take(&mut c.readable).then(|| c.buffer.clone()))
                .collect();
            if !narrow && !clamps.pending.is_empty() {
                buffers.extend(clamps.touched_buffers());
            }
            buffers
        };
        if buffers.is_empty() {
            return;
        }
        let barriers: smallvec::SmallVec<[(&ID3D12Resource, BufferState, BufferState); 8]> =
            buffers
                .iter()
                .map(|b| (b, BufferState::IndirectArgument, BufferState::Common))
                .collect();
        self.buffer_barriers(&barriers, false);
        crate::indirect::note_barriers(barriers.len());
    }

    /// Resets hoisted clamp tracking after the list finishes running. Returns
    /// opt-in group output buffers for recycling once the command list resets.
    fn reset_hoisted_clamps(&self) -> Vec<GroupChunk> {
        if let Some(Some(budget)) = self.budget.get() {
            let data = budget.data();
            // SAFETY: the list's own mapped budget word; the list is not
            // running. Cleared so a list reset unsubmitted counts nothing.
            let spent = unsafe {
                let word = data as *mut u32;
                let spent = word.read_volatile();
                word.write_volatile(0);
                u64::from(spent)
            };
            if spent > u64::from(crate::indirect::BUDGET / 2) {
                BUDGET_SPENT[0].fetch_add(1, Ordering::Relaxed);
            }
            BUDGET_SPENT[1].fetch_max(spent, Ordering::Relaxed);
        }
        let ((spent_chunks, spent_oversized), group_buffers) = {
            let mut clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
            clamps.pending.clear();
            clamps.budget_gpu = 0;
            clamps.hazard.clear();
            clamps.cut = false;
            // A list reset unclosed ran none of its passes: all common.
            clamps.group = None;
            let group_buffers = if !clamps.group_chunks.is_empty() && clamp_group_pool_enabled() {
                std::mem::take(&mut clamps.group_chunks)
            } else {
                for chunk in &mut clamps.group_chunks {
                    chunk.readable = false;
                }
                let kept = (clamps.group_current + 2).min(clamps.group_chunks.len());
                let spent = clamps.group_chunks.split_off(kept);
                if !spent.is_empty() {
                    release_later(Box::new(spent));
                }
                Vec::new()
            };
            (clamps.group_current, clamps.group_used) = (0, 0);
            (clamps.arena.reset(), group_buffers)
        };
        if !spent_chunks.is_empty() {
            release_later(Box::new(spent_chunks));
        }
        if !spent_oversized.is_empty() {
            release_later(Box::new(spent_oversized));
        }
        group_buffers
    }

    /// Resets the inline indirect argument scratch arena after the list
    /// finishes running, keeping recently used chunks for zero-allocation reuse.
    fn reset_inline_arguments(&self) {
        let (spent_chunks, spent_oversized) = self
            .inline_arguments
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .reset();
        if !spent_chunks.is_empty() {
            release_later(Box::new(spent_chunks));
        }
        if !spent_oversized.is_empty() {
            release_later(Box::new(spent_oversized));
        }
    }

    /// Shaders of the list take views from the heap itself
    /// (`crate::bindless`): what the heap's views reach is brought up to
    /// date at submission (once until a title copy intervenes).
    pub(crate) fn defer_heap(&self, viewed: &std::sync::Arc<crate::bindless::Viewed>) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(viewed) as usize, usize::MAX, 0);
        if deferred.refreshed.insert(key) {
            deferred.has_heaps = true;
            deferred.copies.push(Step::Heap(viewed.clone()));
        }
    }

    /// Extracts pooled clamp-group output buffers, texture readbacks, and
    /// synchronous title-memory holds (such as list-owned `Upload` blocks) for
    /// an overflow list about to be dropped on the release thread instead of
    /// reset.
    pub(crate) fn take_overflow_cleanup(&self) -> OverflowCleanup {
        if let Some(Some(budget)) = self.budget.get() {
            let data = budget.data();
            // SAFETY: the list's own mapped budget word; the list is not
            // running and is uniquely owned before drop.
            let spent = unsafe {
                let word = data as *mut u32;
                let spent = word.read_volatile();
                word.write_volatile(0);
                u64::from(spent)
            };
            if spent > u64::from(crate::indirect::BUDGET / 2) {
                BUDGET_SPENT[0].fetch_add(1, Ordering::Relaxed);
            }
            BUDGET_SPENT[1].fetch_max(spent, Ordering::Relaxed);
        }
        let clamps = {
            let mut clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
            if !clamps.group_chunks.is_empty() && clamp_group_pool_enabled() {
                std::mem::take(&mut clamps.group_chunks)
            } else {
                Vec::new()
            }
        };
        let (backs, holds) = {
            let mut deferred = self.deferred();
            (
                std::mem::take(&mut deferred.texture_backs),
                std::mem::take(&mut deferred.holds),
            )
        };
        OverflowCleanup {
            clamps,
            backs,
            holds,
        }
    }

    /// Shaders of the list read title memory through the page table of
    /// view heap `heap` (`crate::memory::prepare` at submission).
    pub(crate) fn defer_memory(&self, heap: usize) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Memory(heap));
        deferred.memory_keys.push(heap);
    }

    /// After the list has run, before its writes go back: `check` says
    /// whether its shaders read title memory with no copy.
    pub(crate) fn defer_missed(&self, check: impl Fn() -> bool + Send + 'static) {
        self.deferred().missed.push(Box::new(check));
    }

    /// Runs `work` once the list has run (each submission), before its
    /// bottom-of-pipe writes.
    pub(crate) fn defer_after(&self, work: impl Fn() + Send + 'static) {
        self.deferred().after.push(Box::new(work));
    }

    /// A texture copy writes its footprint into title memory `[from, to)`
    /// on landing.
    pub(crate) fn defer_footprint_readback(
        &self,
        (from, to): (usize, usize),
        work: impl Fn() + Send + 'static,
    ) {
        let mut deferred = self.deferred();
        deferred.has_footprint_readback = true;
        deferred.footprint_backs.push((from, to));
        deferred.after.push(Box::new(work));
    }

    pub(crate) fn has_footprint_readback(&self) -> bool {
        self.deferred().has_footprint_readback
    }

    /// A footprint upload the GPU reads from a host copy refreshed when the
    /// list is submitted (`MANGROVE_GPU_UPLOADS`): that refresh reads title
    /// memory during preparation as a fill does, so the list waits, as with
    /// a fill, for a footprint readback before it in the same piece to land.
    pub(crate) fn note_footprint_refresh(&self) {
        self.deferred().has_footprint_upload = true;
    }

    /// CPU title copy, CPU footprint upload, and GPU footprint readback.
    pub(crate) fn copy_ordering(&self) -> (bool, bool, bool) {
        let deferred = self.deferred();
        (
            deferred.has_title_copy,
            deferred.has_footprint_upload,
            deferred.has_footprint_readback,
        )
    }

    /// Keeps `what` alive until the list is reset, as `defer_after` would,
    /// without counting as work after it.
    pub(crate) fn defer_keep(&self, what: impl Send + 'static) {
        self.deferred().holds.push(Box::new(what));
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// A memory value the list waits for before it starts.
    pub(crate) fn defer_wait(&self, wait: crate::hold::ValueWait) {
        self.deferred().waits.push(wait);
    }

    /// The memory values the list waits for before it starts.
    pub(crate) fn waits(&self) -> Vec<crate::hold::ValueWait> {
        self.deferred().waits.clone()
    }

    /// Whether a deferred bottom-of-pipe value write recorded on this list
    /// satisfies `wait` once the list finishes.
    pub(crate) fn will_write(&self, wait: &crate::hold::ValueWait) -> bool {
        let addr = wait.address as usize;
        let need = usize::from(wait.bytes);
        self.deferred()
            .writes
            .iter()
            .rev()
            .find(|&&(at, _, n)| at == addr && n >= need)
            .is_some_and(|&(_, what, _)| match what {
                crate::queue::Written::Value(v) => wait.holds_for(v) == Some(true),
                crate::queue::Written::GpuTimestamp | crate::queue::Written::SystemTimestamp => {
                    false
                }
            })
    }

    /// Summary of deferred CPU/GPU side effects on this list for submission
    /// coalescing (`crate::hold::can_join_batch`).
    pub(crate) fn batch_flags(&self) -> crate::hold::BatchFlags {
        let d = self.deferred();
        let mut flags = crate::hold::BatchFlags {
            has_after: !d.after.is_empty(),
            ..Default::default()
        };
        for step in &d.copies {
            match step {
                Step::Copy(..) | Step::Move(..) => {
                    flags.has_title_copy = true;
                    flags.has_cpu_read = true;
                }
                // A snapshot of constants is title memory read when the
                // list's steps run, as a fill is: what a shader of a segment
                // before it in the piece writes there is not in it.
                Step::Fill(..) | Step::Snapshot(..) => flags.has_cpu_read = true,
                Step::GpuWrite(..) => flags.has_gpu_write = true,
                Step::Texture(..) => flags.has_textures = true,
                // `Constant` notes a read of a host copy, and `Table` makes
                // slots from the title's records and asks for refreshes as
                // `Slot` does: neither holds title memory as it was.
                Step::Refresh(..)
                | Step::Slot(..)
                | Step::Host(_)
                | Step::Heap(_)
                | Step::Memory(_)
                | Step::Constant(..)
                | Step::Table(_) => {}
            }
        }
        flags
    }

    /// Whether nothing has been recorded since the list was made or reset
    /// that a wait recorded now would have to follow: no work, texture
    /// use, bottom-of-pipe write or pipeline (state settings alone carry
    /// over).
    pub(crate) fn is_empty(&self) -> bool {
        let d = self.deferred();
        // held objects count here as before, not for the title-copy boundary
        let has_copies = !d.copies.is_empty() || !d.holds.is_empty();
        !self.has_work(d, has_copies)
    }

    pub(crate) fn has_title_copy(&self) -> bool {
        self.deferred().has_title_copy
    }

    /// Earlier work must complete before a CPU title copy can change what
    /// the GPU reads, or observe what that work writes. Consecutive CPU
    /// title copies already run in order in preparation.
    pub(crate) fn needs_completion_before_title_copy(&self) -> bool {
        let deferred = self.deferred();
        let other_steps = deferred
            .copies
            .iter()
            .any(|step| !matches!(step, Step::Copy(..) | Step::Move(..)));
        self.has_work(deferred, other_steps)
    }

    fn has_work(&self, deferred: std::sync::MutexGuard<'_, Deferred>, has_steps: bool) -> bool {
        let has_work = has_steps
            || !deferred.uploads.is_empty()
            || !deferred.writes.is_empty()
            || !deferred.after.is_empty()
            || !deferred.missed.is_empty();
        drop(deferred);
        has_work
            || !self
                .states
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
            || !self
                .twins
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
            || !self
                .pipelines
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
            || !self
                .clamps
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pending
                .is_empty()
    }

    /// `size` bytes of mapped upload memory for a texture to copy from,
    /// alive until the list is reset: the buffer, the offset in it (a
    /// multiple of 512, as texture copies need) and the CPU pointer. It is
    /// the list's scratch, not a buffer made for each copy (fresh upload
    /// buffers cost ~5 ms per 12.7 MB, run textures8 in `crate::texture`),
    /// except for a copy larger than a chunk.
    pub(crate) fn upload(&self, size: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            let counts = &crate::list::FOOTPRINT_UPLOADS;
            counts[0].fetch_add(1, Relaxed);
            counts[1].fetch_add(size, Relaxed);
            let own = size.max(1).next_multiple_of(256) > SCRATCH_CHUNK;
            counts[2].fetch_add(u64::from(own), Relaxed);
        }
        let (buffer, at, _, data) = self.scratch_in(size, 512)?;
        Some((buffer, at, data))
    }

    /// A mapped readback buffer of `size` bytes, alive until the list is
    /// reset.
    pub(crate) fn readback(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.readback_buffer(size)?;
        name(&buffer, || format!("list readback {size:#x}"));
        self.deferred().uploads.push(buffer.clone());
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (_, _, gpu, data) = self.scratch_in(len, 256)?;
        Some((gpu, data))
    }

    /// `len` bytes of upload memory at a multiple of `align` (a power of
    /// two) until the list is reset: the buffer, the offset in it, the host
    /// GPU address and the CPU pointer.
    fn scratch_in(&self, len: u64, align: u64) -> Option<(ID3D12Resource, u64, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).checked_next_multiple_of(256)?;
        if len > SCRATCH_CHUNK {
            let (buffer, data) = gpu_copies::scratch_buffer(host, len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.deferred().uploads.push(buffer.clone());
            return Some((buffer, 0, gpu, data));
        }
        while let Some(chunk) = s.chunks.get(s.current) {
            if len <= chunk.capacity - s.used.next_multiple_of(align).min(chunk.capacity) {
                break;
            }
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let next = s
                .chunks
                .last()
                .map_or(FIRST_SCRATCH_CHUNK, |c| 2 * c.capacity);
            let capacity = len
                .next_multiple_of(FIRST_SCRATCH_CHUNK)
                .max(next)
                .min(SCRATCH_CHUNK);
            let (buffer, data) = gpu_copies::scratch_buffer(host, capacity)?;
            name(&buffer, || format!("list scratch {capacity:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            #[cfg(feature = "diagnostics")]
            tracing::debug!(target: "mangrove_gpu::scratch", list = ?std::ptr::from_ref(self),
                chunk = s.current, requested = len, capacity, "allocated list scratch");
            s.chunks.push(ScratchChunk {
                buffer,
                mapped: data as usize,
                gpu,
                capacity,
            });
            s.used = 0;
        }
        let chunk = &s.chunks[s.current];
        let at = s.used.next_multiple_of(align);
        let data = (chunk.mapped + at as usize) as *mut u8;
        let result = (chunk.buffer.clone(), at, chunk.gpu + at, data);
        s.used = at + len;
        Some(result)
    }

    /// Starts the next cycle of scratch at the first chunk and gives up
    /// the chunks past the one after the last cycle's last (only after the
    /// list's last submission finished, when the GPU no longer reads them).
    /// A list so keeps what its last cycle needed, and a cycle a little
    /// larger does not allocate again, but a rare peak is not kept for good.
    fn trim_scratch(&self) {
        let spent = {
            let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            let kept = (s.current + 2).min(s.chunks.len());
            let spent = s.chunks.split_off(kept);
            (s.current, s.used) = (0, 0);
            spent
        };
        // Each release is a kernel call, deferred across `bury_lag` submissions.
        if !spent.is_empty() {
            retire_any(spent);
        }
    }

    /// The upload memory the list keeps for its next cycle, in bytes.
    pub(crate) fn scratch_bytes(&self) -> u64 {
        let s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        s.chunks.iter().map(|c| c.capacity).sum()
    }

    /// Gives up all the scratch of a list that is reset and that no title
    /// list or submission uses (`list::SPARE`): the next cycle makes what it
    /// needs again. Released as [`Self::trim_scratch`] releases its chunks.
    pub(crate) fn shed_scratch(&self) {
        let spent = {
            let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
            (s.current, s.used) = (0, 0);
            std::mem::take(&mut s.chunks)
        };
        // Each release is a kernel call, as in [`release_later`].
        if !spent.is_empty() {
            release_later(Box::new(spent));
        }
    }

    /// The host address of the list's indirect-work budget (plus 64 scratch
    /// dwords at bytes 64..320 for the 64-lane clamp), zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let budget = self
            .budget
            .get_or_init(|| Budget::new(budget_pack()))
            .as_ref()?;
        let (data, gpu) = (budget.data(), budget.gpu());
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = data;
            // SAFETY: the list's own mapped word, written before it runs.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                (at as *mut u32).write_volatile(0)
            })));
        }
        Some(gpu)
    }

    /// The indirect-work budget word consumed by the list's last execution.
    #[cfg(test)]
    pub(crate) fn budget_used(&self) -> Option<u32> {
        let budget = self.budget.get()?.as_ref()?;
        let data = budget.data();
        // SAFETY: the list's own mapped budget word, read after execution finishes.
        Some(unsafe { (data as *const u32).read_volatile() })
    }

    /// A draw (`compute` false) or compute work was recorded: a draw after
    /// compute in one host list is counted ([`take_work_switches`]), as the
    /// host ends a render pass for the compute and starts another after it
    /// (D3DMetal does, one Metal encoder each).
    pub(crate) fn note_work(&self, compute: bool) {
        let now = if compute { 2 } else { 1 };
        if self.work.swap(now, Ordering::Relaxed) == 2 && !compute {
            WORK_SWITCHES.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// For an indirect execution about to be recorded whose clamp the
    /// prelude cannot take, reading `[arguments, arguments + len)` of a title
    /// buffer whose host copy is in `source` (at host address `record`): a
    /// seat in the list's open clamp group (`crate::indirect` group passes)
    /// if its pass reads `source` and nothing recorded since the pass writes
    /// what the execution reads, else in a group whose pass is recorded now,
    /// reading `source` and the first of `recent` (the buffers other
    /// executions read lately), and whether it was. `None` if no pass can be
    /// recorded or the record is not where one can read it.
    ///
    /// Only the group recorded last takes executions, and none after an
    /// inline clamp ([`HostList::note_inline_clamp`]) or once a pass is
    /// recorded hoists ([`WriteHazard::note_inline`]): every clamp of the
    /// list charges the budget in recorded order. The execution's job goes
    /// in once it has been recorded ([`HostList::clamp_group_join`]).
    pub(crate) fn clamp_group_seat(
        &self,
        (source, record): (&ID3D12Resource, u64),
        (arguments, len): (u64, u64),
        recent: impl FnOnce() -> Vec<ID3D12Resource>,
    ) -> Option<(GroupSeat, bool)> {
        use crate::indirect::{GROUP_JOBS, GROUP_SOURCES};
        // SAFETY: live buffers.
        let gpu = |b: &ID3D12Resource| unsafe { b.GetGPUVirtualAddress() };
        let at = gpu(source);
        // The pass reads the record as a word of the buffer's (32-bit index).
        // SAFETY: a plain query on a live buffer.
        let end = at.saturating_add(unsafe { source.GetDesc() }.Width);
        let inside = record >= at
            && record.saturating_add(len) <= end
            && (record - at).is_multiple_of(4)
            && (record - at) / 4 <= u64::from(u32::MAX);
        if !inside {
            return None;
        }
        {
            let clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(g) = &clamps.group
                && g.jobs < GROUP_JOBS
                && g.since.blocker(arguments, len, None).is_none()
                && let Some(source) = g.sources.iter().position(|&s| s == at)
            {
                return Some((
                    GroupSeat {
                        pass: g.pass,
                        source,
                    },
                    false,
                ));
            }
        }
        if !at.is_multiple_of(4) || !crate::indirect::group_available() {
            return None;
        }
        let pass = self.open_group(true, |list| {
            let mut sources = [at; GROUP_SOURCES];
            list.keep(source);
            list.bind_sources(&mut sources, 1, recent());
            Some(sources)
        })?;
        Some((GroupSeat { pass, source: 0 }, true))
    }

    /// The execution `seat` was for has been recorded, reading a record of
    /// `kind` and `stride` bytes at host address `record`: its job goes into
    /// the group's table, and the place of its clamped record (a buffer
    /// readable as arguments, the offset in it). `None` if the group is gone
    /// or full, or the record is not where the pass can read it.
    pub(crate) fn clamp_group_join(
        &self,
        seat: &GroupSeat,
        record: u64,
        (kind, stride): (u32, u32),
    ) -> Option<(ID3D12Resource, u64)> {
        use crate::indirect::{GROUP_JOBS, GROUP_SLOT};
        let mut clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
        let group = clamps
            .group
            .as_mut()
            .filter(|g| g.pass == seat.pass && g.jobs < GROUP_JOBS)?;
        let from = record
            .checked_sub(group.sources[seat.source])
            .filter(|b| b.is_multiple_of(4))?
            / 4;
        let from = u32::try_from(from).ok()?;
        let i = group.jobs;
        let to = group.base + u64::from(i * GROUP_SLOT);
        let job = crate::indirect::group_job(seat.source as u32, kind, stride, from, to as u32);
        // SAFETY: the table's own words ([`HostList::clamp_group_seat`]):
        // fewer than `GROUP_JOBS` jobs before this one; the list has not run.
        unsafe {
            let table = group.table as *mut u32;
            let at = table.add(4 + 4 * i as usize);
            for (k, word) in job.into_iter().enumerate() {
                at.add(k).write_volatile(word);
            }
            table.write_volatile(i + 1);
        }
        group.jobs += 1;
        let (chunk, seated) = (group.chunk, group.seated);
        let out = clamps.group_chunks[chunk].buffer.clone();
        drop(clamps);
        crate::indirect::note_grouped();
        if seated {
            crate::indirect::note_seated(true);
        }
        Some((out, to))
    }

    /// The list's argument buffer, at least `bytes` long, common between
    /// its uses (`crate::indirect`).
    pub(crate) fn arguments(&self, bytes: u64) -> Option<ID3D12Resource> {
        let mut arguments = self.arguments.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((b, _)) = arguments.as_ref().filter(|(b, _)| {
            // SAFETY: a plain query on a live buffer.
            unsafe { b.GetDesc() }.Width >= bytes
        }) {
            return Some(b.clone());
        }
        let size = bytes.next_power_of_two().max(1 << 16);
        let (made, _) = host()?.shared_buffer(size)?;
        name(&made, || "indirect arguments".into());
        let live =
            crate::mem_census::Live::new(crate::mem_census::LiveSite::IndirectArguments, size);
        // Commands recorded earlier may still name the smaller one.
        if let Some((old, _)) = arguments.replace((made.clone(), live)) {
            self.keep(&old);
        }
        Some(made)
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        let raw = object.as_raw() as usize;
        let mut deferred = self.deferred();
        if !deferred.kept_ptrs.insert(raw) {
            return;
        }
        match object.cast::<windows::core::IUnknown>() {
            Ok(object) => deferred.kept.push(object),
            Err(_) => {
                deferred.kept_ptrs.remove(&raw);
            }
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    pub(crate) fn alias_source_changed(
        &self,
        view: &ID3D12Resource,
        source: &ID3D12Resource,
    ) -> bool {
        let view = view.as_raw() as usize;
        let source = source.as_raw() as usize;
        self.deferred().texture_aliases.insert(view, source) != Some(source)
    }

    /// Runs `work` on host memory at submission, in order with the copies.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// Brings a texture's staging buffer and host texture `copy` up to date
    /// when the list is submitted (`crate::bindless::uploads`), keeping
    /// both alive until the list is reset.
    pub(crate) fn defer_texture(
        &self,
        staging: std::sync::Arc<crate::texture::Staging>,
        copy: std::sync::Arc<crate::resource::HostTexture>,
    ) {
        let mut deferred = self.deferred();
        deferred.has_textures = true;
        deferred.copies.push(Step::Texture(staging, copy));
    }

    /// Runs the CPU copies recorded before this list's other steps and
    /// returns how many to skip during ordinary preparation.
    fn run_title_copy_prefix(&self, batch: &mut Batch) -> usize {
        let deferred = self.deferred();
        let prefix = deferred
            .copies
            .iter()
            .take_while(|step| matches!(step, Step::Copy(..) | Step::Move(..)))
            .count();
        Self::run_steps(batch, &deferred.copies[..prefix]);
        prefix
    }

    /// Runs the list's submission-time steps after any copy prefix.
    fn run_deferred(&self, batch: &mut Batch, first_step: usize) {
        Self::run_steps(batch, &self.deferred().copies[first_step..]);
    }

    /// Refreshes go into `batch` for merging across lists, which often
    /// view overlapping ranges of the same buffers.
    fn run_steps(batch: &mut Batch, steps: &[Step]) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        batch.constants.next_list();
        // Consecutive table slots of one heap, looked up under one take of
        // its lock (`bindless::refresh_slots`); done before any other step,
        // so the batch sees them in list order.
        let mut slot_run: Option<&std::sync::Arc<crate::bindless::Viewed>> = None;
        let mut slot_indices = std::mem::take(&mut batch.slot_indices);
        let mut locks_saved = 0u64;
        // Functions, not closures: both paths add to `locks_saved` (#851), and
        // under `MANGROVE_SLOT_GROUP=check` the heap named by `run` goes into
        // `records`, so both borrow from the same steps (`'a`).
        fn flush_slots<'a>(
            run: &mut Option<&'a std::sync::Arc<crate::bindless::Viewed>>,
            indices: &mut Vec<u32>,
            batch: &mut Batch,
            locks_saved: &mut u64,
            records: Option<&mut SlotRecords<'a>>,
        ) {
            if let Some(viewed) = run.take()
                && !indices.is_empty()
            {
                let record = records.map(|records| {
                    let at = match records.iter().position(|(h, _)| *h == SameHeap(viewed)) {
                        Some(at) => at,
                        None => {
                            records.push((SameHeap(viewed), Vec::new()));
                            records.len() - 1
                        }
                    };
                    &mut records[at].1
                });
                crate::bindless::refresh_slots_recording(
                    viewed,
                    indices,
                    |s, a, l| batch.add(s, a, l),
                    record,
                );
                *locks_saved += (indices.len() - 1) as u64;
            }
            indices.clear();
        }
        // `MANGROVE_SLOT_GROUP` (`crate::slot_group`): `=1` looks a list's
        // slots of each heap up once before a step that needs today's order
        // and at the list's end; `=check` keeps today's runs and checks them
        // against such lookups.
        let group = crate::slot_group::mode();
        let slot_once_mode = slot_once();
        let overlap = flight::prep_ranges_enabled();
        let rewritten_on = crate::rewritten::enabled();
        let same_copy_mode = same_copy::mode();
        let mut has_ahead = !overlap && flight::has_ahead_footprint();
        let mut groups: crate::slot_group::Groups<SameHeap<'_>> =
            crate::slot_group::Groups::with_spare(std::mem::take(&mut batch.slot_groups_spare));
        let mut records: SlotRecords<'_> = Vec::new();
        let mut step_stats = StepStats::new();
        let mut slots_again = 0u64;
        // `=check`: today's reads since the last barrier, read again under
        // one take per heap.
        fn check_records(records: &mut SlotRecords<'_>) {
            for (SameHeap(viewed), recorded) in records.drain(..) {
                crate::slot_group::took(recorded.len());
                crate::bindless::compare_slots(viewed, &recorded, |differs, then, now| {
                    crate::slot_group::compared(crate::slot_group::classify(differs, then, now));
                });
            }
        }
        fn flush_groups(
            groups: &mut crate::slot_group::Groups<SameHeap<'_>>,
            batch: &mut Batch,
            locks_saved: &mut u64,
        ) {
            groups.drain_with(|SameHeap(viewed), indices| {
                crate::bindless::refresh_slots(viewed, indices, |s, a, l| batch.add(s, a, l));
                *locks_saved += (indices.len() - 1) as u64;
            });
        }
        for step in steps {
            let kind = step_group_kind(step, overlap);
            match group {
                crate::slot_group::Mode::Off => {
                    if kind != crate::slot_group::Kind::Slot {
                        flush_slots(
                            &mut slot_run,
                            &mut slot_indices,
                            batch,
                            &mut locks_saved,
                            None,
                        );
                    }
                }
                crate::slot_group::Mode::On => {
                    if crate::slot_group::barrier(kind) && !groups.is_empty() {
                        flush_groups(&mut groups, batch, &mut locks_saved);
                    }
                }
                crate::slot_group::Mode::Check => {
                    if kind != crate::slot_group::Kind::Slot {
                        flush_slots(
                            &mut slot_run,
                            &mut slot_indices,
                            batch,
                            &mut locks_saved,
                            Some(&mut records),
                        );
                    }
                    if crate::slot_group::barrier(kind) {
                        check_records(&mut records);
                    }
                }
            }
            // Refreshes, slots, tables and constants (tens of thousands a
            // frame, each well under a microsecond) read no clock here: two
            // clock reads cost about what such a step does, a count in
            // microseconds rounds them to nothing, and `StepTimer` samples
            // them one in `SAMPLE_EVERY`.
            #[cfg(feature = "diagnostics")]
            let started = (!matches!(
                step,
                Step::Refresh(..) | Step::Slot(..) | Step::Table(..) | Step::Constant(..)
            ))
            .then(std::time::Instant::now);
            // The preparing report counts the copies' time only (the other
            // steps `continue` before it): they read no clock without
            // diagnostics.
            let copy_started = matches!(
                step,
                Step::Copy(..) | Step::Move(..) | Step::Fill(..) | Step::Snapshot(..)
            )
            .then(std::time::Instant::now);
            // The list-steps line counts every step and samples the high-volume ones.
            let step_kind = match step {
                Step::Copy(..) | Step::Move(..) | Step::Fill(..) | Step::Snapshot(..) => 0,
                Step::Refresh(..) | Step::Constant(..) => 1,
                Step::Slot(..) => 2,
                Step::Host(_) => 3,
                Step::GpuWrite(..) => 4,
                Step::Texture(..) => 5,
                Step::Heap(_) => 6,
                Step::Memory(_) => 7,
                Step::Table(..) => 8,
            };
            let _step = step_stats.start(step_kind);
            #[cfg(feature = "diagnostics")]
            let _timed = started.map(|started| {
                crate::watch::Timed(
                    started,
                    match step {
                        Step::Refresh(..)
                        | Step::Slot(..)
                        | Step::Table(..)
                        | Step::Constant(..) => C::StepRefreshUs,
                        Step::Copy(..) | Step::Move(..) | Step::Fill(..) | Step::Snapshot(..) => {
                            C::StepCopyUs
                        }
                        Step::Host(_) => C::StepWorkUs,
                        Step::GpuWrite(..) => C::StepGpuWriteUs,
                        Step::Texture(..) => C::StepTextureUs,
                        Step::Heap(_) => C::StepHeapUs,
                        Step::Memory(_) => C::StepMemoryUs,
                    },
                )
            });
            let copied = match step {
                // `MANGROVE_SAME_COPIES=skip`: a copy that changes nothing
                // anywhere is left out (`same_copy`).
                &Step::Copy(dst, src, len)
                    if same_copy_mode != same_copy::Mode::Off
                        && same_copy::in_place(dst, src, len)
                        && same_copy_mode == same_copy::Mode::Skip =>
                {
                    0
                }
                &Step::Copy(dst, src, len) | &Step::Move(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    // `MANGROVE_SPEC_PREP=1` behind flights with known
                    // writes: they land first only if the copy meets them.
                    let ahead = flight::before_title_copy(dst, src, len);
                    batch.title_copied(dst, len);
                    // The passes before it that read these bytes as
                    // constants run after it all the same.
                    crate::rewritten::copied(&mut batch.constants, dst, len);
                    if matches!(step, Step::Move(..)) {
                        move_mapped(dst as *mut u8, src as *const u8, len);
                    } else {
                        copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    }
                    if ahead {
                        flight::title_copied_ahead(dst, len);
                    }
                    if crate::shadow::shadow_keep_enabled() {
                        crate::shadow::forget_range(dst, len);
                        for page in crate::watch::alias_pages(dst, len) {
                            crate::shadow::forget_range(
                                page * crate::watch::PAGE,
                                crate::watch::PAGE,
                            );
                        }
                    }
                    len
                }
                &Step::Fill(dst, src, len) | &Step::Snapshot(dst, src, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    flight::before_cpu_read(Some((src, len)));
                    has_ahead = !overlap && flight::has_ahead_footprint();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    if matches!(step, Step::Snapshot(..)) {
                        crate::rewritten::read(&mut batch.constants, src, len, true);
                    }
                    len
                }
                &Step::Constant(address, len) => {
                    crate::rewritten::read(&mut batch.constants, address, len, false);
                    continue;
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Slot(viewed, index) => {
                    let need = match slot_once_mode {
                        SlotOnce::Off => true,
                        SlotOnce::On | SlotOnce::Probe => {
                            if batch
                                .slots_seen
                                .insert((std::ptr::from_ref(viewed.as_ref()) as usize, *index))
                            {
                                true
                            } else {
                                slots_again += 1;
                                slot_once_mode == SlotOnce::Probe
                            }
                        }
                    };
                    if !need {
                        continue;
                    }
                    // `MANGROVE_SPEC_PREP=1`: clean or not, the settle looks
                    // at the slot again ([`Batch::settle`]).
                    if batch.settling()
                        && let Some(log) = batch.settle.as_mut()
                    {
                        log.slots.push((viewed.clone(), *index));
                    }
                    if group == crate::slot_group::Mode::On {
                        groups.push(SameHeap(viewed), *index);
                        continue;
                    }
                    if slot_run.is_some_and(|run| !std::sync::Arc::ptr_eq(run, viewed)) {
                        let check = group == crate::slot_group::Mode::Check;
                        flush_slots(
                            &mut slot_run,
                            &mut slot_indices,
                            batch,
                            &mut locks_saved,
                            check.then_some(&mut records),
                        );
                    }
                    slot_run = Some(viewed);
                    slot_indices.push(*index);
                    continue;
                }
                Step::Table(remake) => {
                    remake(&mut |s, a, l| batch.add(s, a, l));
                    continue;
                }
                Step::Host(work) => {
                    flight::before_cpu_read(None);
                    has_ahead = !overlap && flight::has_ahead_footprint();
                    batch.finish_gpu_writes();
                    work();
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(
                            C::RunUs,
                            started.map_or(0, |s| s.elapsed().as_micros() as u64),
                        );
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len, marked, _) => {
                    // The shaders start from the title's data, which a
                    // snapshot must hold (marked ranges keep none).
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    // With `MANGROVE_PREP_AHEAD=ranges` the write waits only
                    // for a flight that touches it and flushes only its own
                    // copy. Otherwise it is as before: the flight lands
                    // first and every pending refresh is done.
                    if overlap && shadow.is_aliased() {
                        continue;
                    }
                    if overlap && flight::conflicts_gpu_write(key, *address, *len) {
                        batch
                            .deferred_gpu_writes
                            .push((shadow.clone(), *address, *len, *marked));
                        continue;
                    }
                    if has_ahead {
                        flight::before_gpu_write(key, *address, *len);
                        has_ahead = flight::has_ahead_footprint();
                    }
                    if !marked {
                        if overlap {
                            batch.flush_shadow(shadow);
                        } else {
                            batch.flush();
                        }
                    }
                    shadow.writing(*address, *len, *marked);
                    // Constants among these bytes are the shaders' from
                    // here on, which no snapshot holds.
                    if rewritten_on {
                        batch.constants.shader_writes(*address, *len);
                    }
                    continue;
                }
                // Brought up to date before the submission's lists were made.
                Step::Texture(..) => continue,
                Step::Heap(viewed) => {
                    if batch.need_heap(viewed) {
                        // Its clean copies are passed by unasked: the settle
                        // scans it again.
                        if batch.settling()
                            && let Some(log) = batch.settle.as_mut()
                        {
                            log.heaps.push(viewed.clone());
                        }
                        crate::bindless::refresh(viewed, |s, a, l| batch.add(s, a, l));
                    }
                    continue;
                }
                &Step::Memory(heap) => {
                    if batch.need_memory(heap) {
                        // Its clean copies are passed by unasked: the
                        // settle scans it again (`MANGROVE_SPEC_PREP`).
                        if batch.settling()
                            && let Some(log) = batch.settle.as_mut()
                        {
                            log.memories.push(heap);
                        }
                        // A flight in the air may read the table this would
                        // rewrite (`MANGROVE_MEMORY_READS_KNOWN`), or write
                        // title memory at addresses known only at its
                        // landing (`MANGROVE_SPEC_PREP`): landed first.
                        if !crate::memory::prepare(heap, flight::ahead_reads_tables(), |s, a, l| {
                            batch.add(s, a, l)
                        }) {
                            flight::before_table_rewrite();
                            let prepared =
                                crate::memory::prepare(heap, false, |s, a, l| batch.add(s, a, l));
                            debug_assert!(prepared, "a table rewritten");
                        }
                    }
                    continue;
                }
            };
            if let Some(copy_started) = copy_started {
                let us = copy_started.elapsed().as_micros() as u64;
                note_preparing(0, us);
                note_preparing(1, copied as u64);
                let kind = if matches!(step, Step::Fill(..)) { 3 } else { 0 };
                COPY_KINDS[kind].fetch_add(1, Ordering::Relaxed);
                COPY_KINDS[kind + 1].fetch_add(us, Ordering::Relaxed);
                COPY_KINDS[kind + 2].fetch_add(copied as u64, Ordering::Relaxed);
            }
        }
        match group {
            crate::slot_group::Mode::Off => flush_slots(
                &mut slot_run,
                &mut slot_indices,
                batch,
                &mut locks_saved,
                None,
            ),
            crate::slot_group::Mode::On => flush_groups(&mut groups, batch, &mut locks_saved),
            crate::slot_group::Mode::Check => {
                flush_slots(
                    &mut slot_run,
                    &mut slot_indices,
                    batch,
                    &mut locks_saved,
                    Some(&mut records),
                );
                check_records(&mut records);
            }
        }
        batch.slot_groups_spare = groups.into_spare();
        slot_indices.clear();
        batch.slot_indices = slot_indices;
        if locks_saved > 0 {
            SLOT_LOCKS_SAVED.fetch_add(locks_saved, Ordering::Relaxed);
        }
        if slots_again > 0 {
            SLOTS_AGAIN.fetch_add(slots_again, Ordering::Relaxed);
        }
    }
}

/// A view heap compared by identity (`MANGROVE_SLOT_GROUP`).
#[derive(Clone, Copy)]
struct SameHeap<'a>(&'a std::sync::Arc<crate::bindless::Viewed>);

impl PartialEq for SameHeap<'_> {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(self.0, other.0)
    }
}

/// `MANGROVE_SLOT_GROUP=check`: per heap, today's reads since the last
/// barrier (`bindless::refresh_slots_recording`).
type SlotRecords<'a> = Vec<(SameHeap<'a>, Vec<(u32, crate::bindless::SlotKey, [u64; 3])>)>;

/// A step's kind for `crate::slot_group`'s rule.
fn step_group_kind(step: &Step, overlap: bool) -> crate::slot_group::Kind {
    use crate::slot_group::Kind;
    match step {
        Step::Copy(..) => Kind::Copy,
        Step::Move(..) => Kind::Move,
        Step::Fill(..) => Kind::Fill,
        Step::Snapshot(..) => Kind::Snapshot,
        Step::Constant(..) => Kind::Constant,
        Step::Refresh(..) => Kind::Refresh,
        Step::Slot(..) => Kind::Slot,
        Step::Table(_) => Kind::Table,
        Step::Host(_) => Kind::Host,
        Step::GpuWrite(shadow, _, _, marked, _) => {
            if *marked || (overlap && shadow.is_aliased()) {
                Kind::GpuWriteMarked
            } else {
                Kind::GpuWrite
            }
        }
        Step::Texture(..) => Kind::Texture,
        Step::Heap(_) => Kind::Heap,
        Step::Memory(_) => Kind::Memory,
    }
}

/// A submission's refreshes not done yet, as the ranges of each buffer copy
/// asked for (ranges less than [`JOIN`] apart are done as one): done before
/// a step that writes title memory or gives a range to shaders, and before
/// the lists run.
///
/// A copy's ranges brought up to date are not copied again in the
/// submission until a step writes them: every list of a world submission
/// using title memory asks for every copy whole, and the title copies into
/// buffers ~80 times in between. A step that may write anywhere
/// ([`Batch::title_written`]) makes all of them due again, a title copy
/// ([`Batch::title_copied`]) only what it writes. What the title's threads
/// write meanwhile is for later submissions (on the console it would race
/// the GPU).
#[derive(Default)]
struct PtrHasher(u64);

impl std::hash::Hasher for PtrHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
        }
    }
    fn write_usize(&mut self, i: usize) {
        let x = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = x ^ (x >> 32);
    }
}

type PtrMap<V> = std::collections::HashMap<usize, V, std::hash::BuildHasherDefault<PtrHasher>>;

/// Hashes a table slot's `(viewed_ptr, index)` (both words, unlike
/// [`PtrHasher`], which keeps the last).
#[derive(Default)]
struct SlotHasher(u64);

impl std::hash::Hasher for SlotHasher {
    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 29)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn write_u32(&mut self, i: u32) {
        self.write_u64(u64::from(i));
    }
}

type SlotSet = std::collections::HashSet<(usize, u32), std::hash::BuildHasherDefault<SlotHasher>>;

/// What `MANGROVE_SLOT_ONCE` asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SlotOnce {
    /// Every list's table slots asked (the default).
    Off,
    /// Asked again as before, and the asks again counted.
    Probe,
    /// A slot asked once per submission until a title write or copy.
    On,
}

/// `MANGROVE_SLOT_ONCE`: `1` (or `on`) or `probe`.
///
/// Each list asks each table slot its draws read once (`defer_slot`), and
/// a world submission's lists ask the same slots again and again: ~52,000
/// asks a frame, each taking the heap's lock and looking the slot up. What
/// an ask finds changes only with a title write or copy (the heaps were
/// synced before the lists' steps; what the title's threads write meanwhile
/// is for later submissions, as for [`Batch`]'s other sets), so with the
/// switch a submission asks a slot once until then.
fn slot_once() -> SlotOnce {
    #[cfg(test)]
    if let Some(mode) = TEST_SLOT_ONCE.with(std::cell::Cell::get) {
        return mode;
    }
    static MODE: OnceLock<SlotOnce> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("MANGROVE_SLOT_ONCE").ok().as_deref() {
            Some("probe") => SlotOnce::Probe,
            Some(v) if crate::switch::value_is_on(Some(std::ffi::OsStr::new(v))) => SlotOnce::On,
            _ => SlotOnce::Off,
        };
        if mode != SlotOnce::Off {
            tracing::info!(
                ?mode,
                "a submission asks each table slot once until a title write (MANGROVE_SLOT_ONCE)"
            );
        }
        mode
    })
}

#[cfg(test)]
thread_local! {
    /// [`slot_once`] on this test's thread.
    static TEST_SLOT_ONCE: std::cell::Cell<Option<SlotOnce>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod slot_once_tests {
    use super::{Batch, SlotOnce, TEST_SLOT_ONCE};

    fn with_mode(mode: SlotOnce, test: impl FnOnce()) {
        TEST_SLOT_ONCE.with(|m| m.set(Some(mode)));
        test();
        TEST_SLOT_ONCE.with(|m| m.set(None));
    }

    #[test]
    fn a_slot_is_asked_once_until_the_title_writes_or_copies() {
        with_mode(SlotOnce::On, || {
            let mut batch = Batch::default();
            let (a, b) = ((0x1000, 7), (0x1000, 8));
            assert!(batch.need_slot_at(a));
            assert!(batch.need_slot_at(b), "another slot of the heap");
            assert!(!batch.need_slot_at(a), "asked again in the submission");
            assert!(
                batch.need_slot_at((0x2000, 7)),
                "the same index of another heap"
            );
            batch.title_written();
            assert!(
                batch.need_slot_at(a),
                "a title write may change what it finds"
            );
            assert!(!batch.need_slot_at(a));
            // A copy into title memory no copy holds still makes every slot due.
            let mut bytes = vec![0u8; 2 * crate::watch::PAGE];
            batch.title_copied(bytes.as_mut_ptr() as usize, 64);
            assert!(
                batch.need_slot_at(a),
                "a title copy may change what it finds"
            );
        });
    }

    #[test]
    fn probe_and_off_ask_every_time() {
        for mode in [SlotOnce::Probe, SlotOnce::Off] {
            with_mode(mode, || {
                let mut batch = Batch::default();
                assert!(batch.need_slot_at((0x1000, 1)));
                assert!(batch.need_slot_at((0x1000, 1)), "{mode:?} asks again");
            });
        }
    }
}

/// Table slots asked again since the last frame report ([`slot_once`]).
static SLOTS_AGAIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Heap locks avoided by looking up several table slots under one lock.
static SLOT_LOCKS_SAVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct BatchBuffers {
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges)>,
    pending: PtrMap<usize>,
    current: PtrMap<(std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges)>,
    extents: mangrove_formats::extents::Extents,
    pending_extents: mangrove_formats::extents::Extents,
    heaps_seen: Vec<(usize, u64)>,
    memories_seen: Vec<(usize, u64)>,
    slots_seen: SlotSet,
    slot_indices: Vec<u32>,
    slot_groups_spare: Vec<Vec<u32>>,
    constants: crate::rewritten::Reads,
    deferred_gpu_writes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool)>,
}

static BATCH_POOL: Mutex<Vec<BatchBuffers>> = Mutex::new(Vec::new());

#[derive(Default)]
struct Batch {
    /// The ranges still to bring up to date, by copy.
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges)>,
    /// Where each copy's refreshes are in `refreshes`, by copy.
    pending: PtrMap<usize>,
    /// The ranges of each copy brought up to date since the last write that
    /// can have changed them, by copy (held, so that its address names no
    /// other).
    current: PtrMap<(std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges)>,
    /// Totals and the largest ranges refreshed by this submission, for a
    /// bounded diagnostics line. No range contents or view attribution.
    #[cfg(feature = "diagnostics")]
    summary: crate::ranges::RefreshSummary,
    /// Where each copy in `current` sits in memory, by copy: a title copy
    /// reaches by its bytes only the copies that can hold them, not
    /// every copy flushed.
    extents: mangrove_formats::extents::Extents,
    /// As `extents`, for the copies whose refreshes are still pending: a
    /// title copy flushes only the ones its bytes can be in.
    pending_extents: mangrove_formats::extents::Extents,
    /// Bindless heaps (`(viewed_ptr, hull_generation)`) already refreshed
    /// since the last title write or copy.
    heaps_seen: Vec<(usize, u64)>,
    /// Title-memory page tables (`(heap_key, shadow_generation)`) already
    /// prepared since the last title write or copy.
    memories_seen: Vec<(usize, u64)>,
    /// Table slots (`(viewed_ptr, index)`) already asked since the last
    /// title write or copy ([`slot_once`]).
    slots_seen: SlotSet,
    /// Scratch reused by the consecutive table-slot runs of each list.
    slot_indices: Vec<u32>,
    /// Recycled per-heap index vectors for `slot_group::Groups` across lists.
    slot_groups_spare: Vec<Vec<u32>>,
    /// The constant ranges the submission's passes read through tables so
    /// far: a title copy into one reaches passes recorded before it.
    constants: crate::rewritten::Reads,
    /// While the lists' steps run behind a flight whose landing writes
    /// title memory at unknown addresses (`MANGROVE_SPEC_PREP=1`): what the
    /// settle asks again ([`Batch::settle`]).
    settle: Option<SettleLog>,
    /// Declared `Step::GpuWrite` snapshots deferred until after safe refreshes
    /// finish and any conflicting in-flight submission lands.
    deferred_gpu_writes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool)>,
}

/// What [`Batch::settle`] asks again (`MANGROVE_SPEC_PREP=1`), noted while
/// the lists' steps ran behind a flight whose landing writes title memory
/// at addresses known only then.
#[derive(Default)]
struct SettleLog {
    /// Asks through [`Batch::add`] of copies that were clean (copy,
    /// address, bytes).
    asked: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Refreshes done before the landing. Those still pending at the settle
    /// are done after it, and need nothing again.
    flushed: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges)>,
    /// Table slots asked (`Step::Slot`): the refresh passes clean copies by.
    slots: Vec<(std::sync::Arc<crate::bindless::Viewed>, u32)>,
    /// Heaps scanned (`Step::Heap`): the scan passes clean copies by.
    heaps: Vec<std::sync::Arc<crate::bindless::Viewed>>,
    /// Page tables scanned (`Step::Memory`), the same.
    memories: Vec<usize>,
    /// Refreshes of copies with no write tracking, left for the settle.
    deferred: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges)>,
}

/// How far apart a copy's pending ranges may be and still be done as one,
/// the bytes between copied too: a call that copies a range costs about
/// what copying this much does at the 6-7 GB/s testers saw (a guess, not
/// measured).
const JOIN: usize = crate::watch::PAGE;

impl Drop for Batch {
    fn drop(&mut self) {
        self.refreshes.clear();
        self.pending.clear();
        self.current.clear();
        self.extents.clear();
        self.pending_extents.clear();
        self.heaps_seen.clear();
        self.memories_seen.clear();
        self.slots_seen.clear();
        self.constants.clear();
        self.deferred_gpu_writes.clear();
        if self.current.capacity() == 0
            && self.pending.capacity() == 0
            && self.heaps_seen.capacity() == 0
            && self.memories_seen.capacity() == 0
            && self.slot_indices.capacity() == 0
            && self.slot_groups_spare.capacity() == 0
        {
            return;
        }
        let mut pool = BATCH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < 4 {
            pool.push(BatchBuffers {
                refreshes: std::mem::take(&mut self.refreshes),
                pending: std::mem::take(&mut self.pending),
                current: std::mem::take(&mut self.current),
                extents: std::mem::take(&mut self.extents),
                pending_extents: std::mem::take(&mut self.pending_extents),
                heaps_seen: std::mem::take(&mut self.heaps_seen),
                memories_seen: std::mem::take(&mut self.memories_seen),
                slots_seen: std::mem::take(&mut self.slots_seen),
                slot_indices: std::mem::take(&mut self.slot_indices),
                slot_groups_spare: std::mem::take(&mut self.slot_groups_spare),
                constants: std::mem::take(&mut self.constants),
                deferred_gpu_writes: std::mem::take(&mut self.deferred_gpu_writes),
            });
        }
    }
}

impl Batch {
    fn take() -> Self {
        let Some(buffers) = BATCH_POOL.lock().unwrap_or_else(|e| e.into_inner()).pop() else {
            return Self::default();
        };
        Self {
            refreshes: buffers.refreshes,
            pending: buffers.pending,
            current: buffers.current,
            #[cfg(feature = "diagnostics")]
            summary: Default::default(),
            extents: buffers.extents,
            pending_extents: buffers.pending_extents,
            heaps_seen: buffers.heaps_seen,
            memories_seen: buffers.memories_seen,
            slots_seen: buffers.slots_seen,
            slot_indices: buffers.slot_indices,
            slot_groups_spare: buffers.slot_groups_spare,
            constants: buffers.constants,
            deferred_gpu_writes: buffers.deferred_gpu_writes,
            settle: None,
        }
    }

    /// Whether the lists' steps run behind a flight whose landing writes
    /// title memory at unknown addresses (`MANGROVE_SPEC_PREP=1`), still in
    /// the air.
    fn settling(&self) -> bool {
        self.settle.is_some() && flight::ahead_of_unknown()
    }

    /// `MANGROVE_SPEC_PREP=1`, once the flights the lists' steps ran behind
    /// have landed: the clean copies asked and the refreshes done meanwhile
    /// are asked again where they are not clean now (the landing, or the
    /// title, wrote them since), the slots, heaps and page tables scanned
    /// are looked at again (their scans pass clean copies by), and the
    /// refreshes of copies with no write tracking left for now are done.
    /// Returns the copies found written since and the refreshes done here.
    fn settle(&mut self) -> (u64, u64) {
        let Some(log) = self.settle.take() else {
            return (0, 0);
        };
        // Never clean (no write tracking): their refreshes are all done
        // after the landing, below or at the flush.
        let tracked = |s: &crate::shadow::Shadow| s.dirty_bit().is_some();
        // Counted by copy: a world submission's lists ask the same copies
        // again and again.
        let mut again: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for (shadow, address, len) in &log.asked {
            if tracked(shadow) && !shadow.clean() {
                self.ask_again(shadow, *address, *len);
                again.insert(std::sync::Arc::as_ptr(shadow) as usize);
            }
        }
        for (shadow, ranges) in &log.flushed {
            if tracked(shadow) && !shadow.clean() {
                for (from, to) in ranges.iter() {
                    self.ask_again(shadow, from, to - from);
                }
                again.insert(std::sync::Arc::as_ptr(shadow) as usize);
            }
        }
        let again = again.len() as u64;
        // The slots, a run of one heap's at a time (one take of its lock).
        let mut slots = log.slots.as_slice();
        while let Some((viewed, _)) = slots.first() {
            let run = slots
                .iter()
                .take_while(|(v, _)| std::sync::Arc::ptr_eq(v, viewed))
                .count();
            let indices: Vec<u32> = slots[..run].iter().map(|&(_, index)| index).collect();
            crate::bindless::refresh_slots(viewed, &indices, |s, a, l| self.ask_again(s, a, l));
            slots = &slots[run..];
        }
        for viewed in &log.heaps {
            crate::bindless::refresh(viewed, |s, a, l| self.ask_again(s, a, l));
        }
        for &heap in &log.memories {
            // Landed: nothing in the air reads the table now.
            let prepared = crate::memory::prepare(heap, false, |s, a, l| self.ask_again(s, a, l));
            debug_assert!(prepared, "a table rewritten");
        }
        // The refreshes left for now, merged by copy.
        let mut merged: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges)> =
            Vec::new();
        let mut at: PtrMap<usize> = PtrMap::default();
        for (shadow, ranges) in log.deferred {
            let key = std::sync::Arc::as_ptr(&shadow) as usize;
            let i = *at.entry(key).or_insert_with(|| {
                merged.push((shadow.clone(), Default::default()));
                merged.len() - 1
            });
            for (from, to) in ranges.iter() {
                merged[i].1.insert(from, to, JOIN);
            }
        }
        let deferred = merged.len() as u64;
        self.flush_work(merged);
        (again, deferred)
    }

    /// [`Batch::add`] of a range brought up to date before a landing that
    /// may have written it since ([`Batch::settle`]).
    fn ask_again(
        &mut self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        if shadow.clean() {
            return;
        }
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if let Some((_, have)) = self.current.get_mut(&key) {
            have.remove(address, address.saturating_add(len));
        }
        self.add(shadow, address, len);
    }

    fn need_heap(&mut self, viewed: &crate::bindless::Viewed) -> bool {
        let key = (
            std::ptr::from_ref(viewed) as usize,
            viewed.hull_generation(),
        );
        if self.heaps_seen.contains(&key) {
            return false;
        }
        if let Some(entry) = self.heaps_seen.iter_mut().find(|(p, _)| *p == key.0) {
            entry.1 = key.1;
        } else {
            self.heaps_seen.push(key);
        }
        true
    }

    fn need_memory(&mut self, heap: usize) -> bool {
        let key = (heap, crate::shadow::generation());
        if self.memories_seen.contains(&key) {
            return false;
        }
        if let Some(entry) = self.memories_seen.iter_mut().find(|(h, _)| *h == heap) {
            entry.1 = key.1;
        } else {
            self.memories_seen.push(key);
        }
        true
    }
    /// Whether table slot `(viewed_ptr, index)` is to be asked (`false`: it
    /// was since the last title write or copy, and [`slot_once`] leaves the
    /// ask out). Counted in [`SLOTS_AGAIN`].
    #[cfg(test)]
    fn need_slot_at(&mut self, slot: (usize, u32)) -> bool {
        let mode = slot_once();
        if mode == SlotOnce::Off {
            return true;
        }
        if self.slots_seen.insert(slot) {
            return true;
        }
        SLOTS_AGAIN.fetch_add(1, Ordering::Relaxed);
        mode == SlotOnce::Probe
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let _timed = crate::direct::time_ask();
        // A copy over direct title memory shown at two addresses (kept off
        // the arena, `crate::direct::refuses`): the flight in the air may
        // write its pages through the other address, which no write it
        // declared names. Counted (`crate::direct`'s frame line); it is left
        // to the existing landings.
        if !shadow.is_aliased()
            && crate::direct::any_shared()
            && crate::direct::ask_counted()
            && crate::direct::shares(address, len)
        {
            crate::direct::note_shared_refresh();
        }
        // A copy over direct memory is brought up to date on the GPU too,
        // at the head of its submission (`crate::direct::note_refresh`).
        if !shadow.is_aliased()
            && crate::direct::active()
            && crate::direct::copy_sync()
            && crate::direct::covers(address, len)
        {
            crate::direct::note_refresh(shadow, address, len);
        }
        // Nothing to copy: a world submission asks for every copy its heaps'
        // views and page tables reach (~9,000), a few of them written.
        if shadow.clean() {
            // Behind flights writing at unknown addresses: noted for the
            // settle to ask again if they wrote it meanwhile.
            if self.settling()
                && let Some(log) = self.settle.as_mut()
            {
                log.asked.push((shadow.clone(), address, len));
            }
            return;
        }
        let (key, end) = (std::sync::Arc::as_ptr(shadow) as usize, address + len);
        flight::probe_refresh(key, address, len);
        // With `MANGROVE_PREP_AHEAD=ranges` a refresh that meets the flight
        // lands it when the batch is flushed (`flush_work`); otherwise here,
        // as before.
        if !flight::prep_ranges_enabled() {
            flight::before_refresh(key, address, len);
        }
        // Only what is not current: most lists ask for a copy whole, after
        // a title copy took a few bytes of it.
        let empty = crate::ranges::Ranges::default();
        let have = self.current.get(&key).map_or(&empty, |(_, have)| have);
        let mut todo = have.missing(address, end).peekable();
        if todo.peek().is_none() {
            // Already current: what a later list asked again, and what
            // #259 keeps current across its moves.
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::Skipped, 1);
                crate::copystat::add(crate::copystat::C::SkippedBytes, (end - address) as u64);
            }
            return;
        }
        let i = match self.pending.get(&key) {
            Some(&i) => i,
            None => {
                let (start, len) = shadow.range();
                self.pending_extents
                    .flushed(key, start as usize, (start + len) as usize);
                self.refreshes.push((shadow.clone(), Default::default()));
                let i = self.refreshes.len() - 1;
                self.pending.insert(key, i);
                i
            }
        };
        for (from, to) in todo {
            self.refreshes[i].1.insert(from, to, JOIN);
        }
    }

    /// Before a step that may write any title memory: pending refreshes are
    /// done first, and copies are checked again after it.
    fn title_written(&mut self) {
        self.finish_gpu_writes();
        self.flush();
        self.current.clear();
        self.extents.clear();
        self.heaps_seen.clear();
        self.memories_seen.clear();
        self.slots_seen.clear();
    }

    /// As [`Batch::title_written`], before a copy into the title memory
    /// `[at, at + len)`, which `copy_mapped` writes and nothing more: only
    /// what the copy can have changed is checked again after it.
    // shortcut: memory shown at two addresses is what the runtime said it
    // maps twice (`crate::watch::aliased`, as the trackers know it); where
    // it says so, the copy makes everything due again, as it may change
    // bytes any copy holds.
    fn title_copied(&mut self, at: usize, len: usize) {
        if crate::watch::aliased(at, len) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::AliasedCopies, 1);
            return self.title_written();
        }
        let (from, to) = touched(at, at.saturating_add(len));
        if from >= to {
            return;
        }
        // A non-aliased copy still marks its destination shadow dirty, so
        // subsequent `Step::Heap` and `Step::Memory` steps must re-scan to
        // pick up the post-copy bytes.
        self.heaps_seen.clear();
        self.memories_seen.clear();
        self.slots_seen.clear();
        // Flush only pending refreshes whose ranges overlap the destination
        // window; disjoint copies stay queued so they coalesce across lists.
        // The index reaches the copies whose memory can hold the window's
        // bytes; the rest are left queued without a look.
        let mut overlapping = Vec::new();
        let mut stale = 0;
        for key in self.pending_extents.overlapping(from, to) {
            let Some(&i) = self.pending.get(&key) else {
                stale += 1;
                continue;
            };
            let (_, ranges) = &self.refreshes[i];
            if !ranges
                .iter()
                .any(|(r_from, r_to)| r_from < to && r_to > from)
            {
                continue;
            }
            let (shadow, ranges) = self.refreshes.swap_remove(i);
            self.pending.remove(&key);
            if let Some((moved, _)) = self.refreshes.get(i) {
                self.pending
                    .insert(std::sync::Arc::as_ptr(moved) as usize, i);
            }
            overlapping.push((shadow, ranges));
        }
        // The entries of the copies flushed above name nothing pending any
        // more; once they outnumber the live ones, filing the live ones
        // again costs less than walking past the dead ones.
        if stale > self.refreshes.len() {
            self.pending_extents.clear();
            for (shadow, _) in &self.refreshes {
                let (start, len) = shadow.range();
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                self.pending_extents
                    .flushed(key, start as usize, (start + len) as usize);
            }
        }
        if !overlapping.is_empty() {
            self.flush_work(overlapping);
        }
        // Only the copies whose memory the bytes can be in: the rest
        // hold nothing of the window, and what a no-op remove would
        // leave whole it leaves whole.
        for key in self.extents.overlapping(from, to) {
            if let Some((_, have)) = self.current.get_mut(&key) {
                have.remove(from, to);
            }
        }
    }

    /// Flushes only `shadow`'s pending refreshes (if any) without disturbing
    /// other queued shadows.
    fn flush_shadow(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> usize {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let Some(i) = self.pending.remove(&key) else {
            return 0;
        };
        let entry = self.refreshes.swap_remove(i);
        if let Some((moved, _)) = self.refreshes.get(i) {
            self.pending
                .insert(std::sync::Arc::as_ptr(moved) as usize, i);
        }
        self.flush_work(vec![entry])
    }

    /// Lands any conflicting in-flight submission, flushes any remaining
    /// refreshes, and runs deferred `Step::GpuWrite` snapshots.
    fn finish_gpu_writes(&mut self) {
        let writes = std::mem::take(&mut self.deferred_gpu_writes);
        if writes.is_empty() {
            return;
        }
        flight::land_ahead(flight::Early::Overlap);
        self.flush();
        for (shadow, address, len, marked) in writes {
            shadow.writing(address, len, marked);
        }
    }

    /// Does the refreshes; returns the bytes copied.
    fn flush(&mut self) -> usize {
        self.pending.clear();
        self.pending_extents.clear();
        let work = std::mem::take(&mut self.refreshes);
        self.flush_work(work)
    }

    /// Runs `work` refreshes in two phases: non-conflicting copies first
    /// while Flight N is still on the GPU, then landing Flight N once before
    /// any conflicting copies.
    fn flush_work(
        &mut self,
        work: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges)>,
    ) -> usize {
        if work.is_empty() {
            return 0;
        }
        // Behind a flight writing at unknown addresses, copies with no write
        // tracking (copied whole at each refresh, never clean) are brought
        // up to date after it landed ([`Batch::settle`]) instead of twice.
        let work = if self.settling() {
            let (later, now): (Vec<_>, Vec<_>) =
                work.into_iter().partition(|(s, _)| s.dirty_bit().is_none());
            if let Some(log) = self.settle.as_mut() {
                log.deferred.extend(later);
            }
            now
        } else {
            work
        };
        if !flight::has_ahead_footprint() {
            return self.flush_work_now(work);
        }
        let (mut safe, mut conflicting) = (Vec::new(), Vec::new());
        for item in work {
            let key = std::sync::Arc::as_ptr(&item.0) as usize;
            if flight::conflicts_refresh(key, item.1.as_slice()) {
                conflicting.push(item);
            } else {
                safe.push(item);
            }
        }
        // Behind flights writing at unknown addresses, what is refreshed
        // before they landed is noted for the settle, as the clean asks are.
        if self.settling()
            && let Some(log) = self.settle.as_mut()
        {
            log.flushed.extend(safe.iter().cloned());
        }
        let mut total = self.flush_work_now(safe);
        if !conflicting.is_empty() {
            flight::land_ahead(flight::Early::Overlap);
            total += self.flush_work_now(conflicting);
        }
        total
    }

    /// Runs `work` refreshes, recording their covered ranges into `current`
    /// and `extents`; returns the bytes copied.
    fn flush_work_now(
        &mut self,
        work: Vec<(std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges)>,
    ) -> usize {
        if work.is_empty() {
            return 0;
        }
        // Its copies by kind (MANGROVE_REFRESH_KINDS).
        crate::shadow::note_refresh_batch(&work);
        // Its wall time and neighbours (MANGROVE_REFRESH_SPLIT).
        let _batch = crate::refresh_split::batch(
            work.iter()
                .enumerate()
                .flat_map(|(i, (_, ranges))| ranges.as_slice().iter().map(move |&r| (i, r))),
            false,
        );
        #[cfg(feature = "diagnostics")]
        let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::FlushUs);
        let report_refreshes = crate::shadow::refresh_report_enabled();
        let mut total = 0;
        // Charge the frame counters when the batch finishes, not per range.
        let mut total_us: u64 = 0;
        #[cfg(feature = "diagnostics")]
        let mut counted = crate::copystat::hold();
        let mut remaining = crate::shadow::PARALLEL_REFRESH_MIN_BYTES;
        if work.len() >= 2
            && crate::shadow::parallel_copies_enabled()
            && work
                .iter()
                .flat_map(|(_, ranges)| ranges.iter())
                .any(|(from, to)| {
                    remaining = remaining.saturating_sub(to - from);
                    remaining == 0
                })
        {
            crate::refresh_split::count(crate::refresh_split::Count::Parallel, 1);
            type RefreshOut = Vec<(usize, usize, usize, u64)>;
            let results: Vec<Mutex<RefreshOut>> =
                (0..work.len()).map(|_| Mutex::default()).collect();
            crate::texture::in_parallel(work.len(), |i| {
                let (shadow, ranges) = &work[i];
                let collected = ranges.as_slice();
                let started = std::time::Instant::now();
                let copied = shadow.update_ranges(collected);
                // The ranges are copied as one batch, so they are timed as
                // one: its time is the first range's, the others none.
                let us = started.elapsed().as_micros() as u64;
                let mut out = Vec::with_capacity(collected.len());
                for (n, (&(from, to), copied)) in collected.iter().zip(copied).enumerate() {
                    out.push((from, to, copied, if n == 0 { us } else { 0 }));
                }
                *results[i].lock().unwrap_or_else(|e| e.into_inner()) = out;
            });
            for ((shadow, ranges), done) in work.into_iter().zip(results) {
                if ranges.as_slice().is_empty() {
                    continue;
                }
                let key = std::sync::Arc::as_ptr(&shadow) as usize;
                let (start, len) = shadow.range();
                let (_, have) = match self.current.entry(key) {
                    std::collections::hash_map::Entry::Vacant(vacant) => {
                        self.extents
                            .flushed(key, start as usize, (start + len) as usize);
                        vacant.insert((shadow.clone(), Default::default()))
                    }
                    std::collections::hash_map::Entry::Occupied(occupied) => occupied.into_mut(),
                };
                let done = done.into_inner().unwrap_or_else(|e| e.into_inner());
                if report_refreshes {
                    crate::shadow::note_refreshed(
                        &shadow,
                        done.iter().map(|d| d.2).sum(),
                        done.iter().map(|d| d.3).sum(),
                    );
                }
                for (from, to, copied, us) in done {
                    #[cfg(feature = "diagnostics")]
                    {
                        counted.range(from, to - from, us, 0);
                        self.summary.record(
                            from as u64,
                            (to - from) as u64,
                            shadow.gpu(from as u64),
                        );
                    }
                    total_us = total_us.wrapping_add(us);
                    total += copied;
                    let (from, to) = taken(from, to, (start as usize, (start + len) as usize));
                    have.insert(from, to, 0);
                }
            }
            note_preparing(0, total_us);
            note_preparing(1, total as u64);
            return total;
        }
        for (shadow, ranges) in work {
            if ranges.as_slice().is_empty() {
                continue;
            }
            let key = std::sync::Arc::as_ptr(&shadow) as usize;
            let (start, len) = shadow.range();
            let (_, have) = match self.current.entry(key) {
                std::collections::hash_map::Entry::Vacant(vacant) => {
                    self.extents
                        .flushed(key, start as usize, (start + len) as usize);
                    vacant.insert((shadow.clone(), Default::default()))
                }
                std::collections::hash_map::Entry::Occupied(occupied) => occupied.into_mut(),
            };
            let collected = ranges.as_slice();
            let started = std::time::Instant::now();
            let copied = shadow.update_ranges(collected);
            // As above: the batch is timed as one, on its first range.
            let us = started.elapsed().as_micros() as u64;
            if report_refreshes {
                crate::shadow::note_refreshed(&shadow, copied.iter().sum(), us);
            }
            for (n, (&(from, to), copied)) in collected.iter().zip(copied).enumerate() {
                let us = if n == 0 { us } else { 0 };
                #[cfg(feature = "diagnostics")]
                {
                    counted.range(from, to - from, us, 0);
                    self.summary
                        .record(from as u64, (to - from) as u64, shadow.gpu(from as u64));
                }
                total_us = total_us.wrapping_add(us);
                total += copied;
                let (from, to) = taken(from, to, (start as usize, (start + len) as usize));
                have.insert(from, to, 0);
            }
        }
        note_preparing(0, total_us);
        note_preparing(1, total as u64);
        total
    }

    /// Logs one compact line for the submission, if it refreshed title memory.
    #[cfg(feature = "diagnostics")]
    fn log_refreshes(&self, submission: u64, lists: usize) {
        if !self.summary.is_empty() {
            tracing::info!(
                submission,
                lists,
                "title-memory refreshes: {}",
                self.summary
            );
        }
    }
}

/// What a write to title memory `[from, to)` changes in the trackers: the
/// 64 KiB pages it touches, whole (`crate::watch::writing`); just the bytes
/// where nothing is tracked.
fn touched(from: usize, to: usize) -> (usize, usize) {
    let page = crate::watch::PAGE;
    if crate::watch::fault_tracking() {
        (from / page * page, to.div_ceil(page).saturating_mul(page))
    } else {
        (from, to)
    }
}

/// What a refresh of `[from, to)` of the copy of title memory `memory`
/// (where it starts and ends) leaves current: all of it, but with tracking
/// only the pages it took, those it holds whole (the ends of the copy's
/// memory count whole, as `Tracked::take` counts them). A page it holds in
/// part stays changed, and the next request that holds it whole must take
/// it, or copy-back reads it as written by the title and keeps the
/// shaders' writes there out of title memory.
fn taken(from: usize, to: usize, memory: (usize, usize)) -> (usize, usize) {
    let page = crate::watch::PAGE;
    if crate::watch::fault_tracking() {
        (
            if from <= memory.0 {
                from
            } else {
                from.next_multiple_of(page)
            },
            if to >= memory.1 { to } else { to / page * page },
        )
    } else {
        (from, to)
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped takes nothing from its
/// first unmapped page on.
///
/// The copy runs in the kernel (`ReadProcessMemory`), which reports an
/// unmapped page of the source, or of the destination it writes, instead of
/// faulting. Asking `VirtualQuery` first cost about 2 ms per copy in the
/// title's big pools (it walks the page tables to the region's end), which
/// made copies run at 100-200 MB/s; a title destination is asked only once
/// its copy has failed (asked before each, the world's 80 copies per frame
/// cost 60 ms).
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    copy_mapped_inner(dst, src, len, title_dst, false);
}

/// Reads a mapped span of a tracked texture into scratch memory at submission.
pub(crate) fn copy_tracked_texture(dst: &mut [u8], src: *const u8) {
    copy_mapped_inner(dst.as_mut_ptr(), src, dst.len(), false, true);
}

fn copy_mapped_inner(
    dst: *mut u8,
    src: *const u8,
    len: usize,
    title_dst: bool,
    _tracked_texture: bool,
) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    // The kernel writes the destination: it must not be guarded meanwhile.
    let _own = crate::watch::own_write_untold(crate::watch::Own::CopyMapped);
    let _writing = title_dst.then(|| crate::watch::writing(dst as usize, len));
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    // The pages the runtime's table shows (MANGROVE_SOFT_PAGES) are read
    // or written through it, each into the section's own view: the title's
    // side is the source (`write` false, as a texture refresh reads) or
    // the destination (`title_dst`, as a texback tiles in). `None` with
    // the table off or no page of the range in it, and the copy goes as
    // before.
    let (title_at, host, write) = if title_dst {
        (dst as usize, src as *mut u8, true)
    } else {
        (src as usize, dst, false)
    };
    if let Some(ok) = crate::soft::through(title_at, host, len, write, |at, to, n| {
        if write {
            // A title destination the kernel cannot write: the copy ends
            // there, as the whole copy's would (no zeros over it).
            read(to as *const u8, at as *mut u8, n)
        } else {
            copy_around_holes(at, to, n);
            true
        }
    }) {
        #[cfg(feature = "diagnostics")]
        {
            let elapsed_us = moved.elapsed().as_micros() as u64;
            crate::copystat::add(crate::copystat::C::MoveUs, elapsed_us);
            if _tracked_texture {
                crate::copystat::texture_read(len, elapsed_us, ok);
            }
            if !ok {
                crate::copystat::add(crate::copystat::C::Fallbacks, 1);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = ok;
        return;
    }
    let whole = read(src, dst, len);
    #[cfg(feature = "diagnostics")]
    {
        let elapsed_us = moved.elapsed().as_micros() as u64;
        crate::copystat::add(crate::copystat::C::MoveUs, elapsed_us);
        if _tracked_texture {
            crate::copystat::texture_read(len, elapsed_us, whole);
        }
    }
    if whole {
        return;
    }
    // The copy stopped at an unmapped page. One of a title destination ends
    // it: the retries below write the destination themselves (zeros for
    // what cannot be read), and would fault there.
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(test)]
    COPY_MAPPED_FALLBACKS.with(|n| n.set(n.get() + 1));
    #[cfg(feature = "diagnostics")]
    let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::FallbackUs);
    // The whole copy failed. Copy each readable region in one call and
    // zero the holes.
    copy_around_holes(src as usize, dst, len);
}

/// Copies `[src, src + len)` with the kernel's [`read`], zeroing the pieces
/// it refuses. The fallback of [`copy_mapped`], and the plain copy of the
/// pieces [`crate::soft::through`] leaves outside the table: a hole that
/// starts inside a 64 KiB block does not require a faulting read of each
/// remaining 4 KiB page.
fn copy_around_holes(src: usize, dst: *mut u8, len: usize) {
    let end = src + len;
    let mut at = src;
    while at < end {
        let (region_end, readable) = source_region(at);
        let next = region_end.min(end);
        let to = dst.wrapping_add(at - src);
        if !readable {
            // Wine's view of memory can omit host mappings. Keep trying
            // the initial 64 KiB piece before treating the region as a hole.
            let piece = ((at >> 16) + 1).saturating_mul(1 << 16).min(end);
            if read(at as *const u8, to, piece - at) {
                at = piece;
                continue;
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, (next - at) as u64);
            // SAFETY: inside the destination, which is mapped.
            unsafe { to.write_bytes(0, next - at) };
        } else if !read(at as *const u8, to, next - at) {
            // Protection can change after the query. Keep trying smaller
            // pieces and zero only the pages the kernel cannot read.
            for_pieces(at, next - at, 64 << 10, |block, len| {
                let to = dst.wrapping_add(block - src);
                if !read(block as *const u8, to, len) {
                    for_pieces(block, len, 4 << 10, |page, len| {
                        let to = dst.wrapping_add(page - src);
                        if !read(page as *const u8, to, len) {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Unmapped, len as u64);
                            // SAFETY: inside the mapped destination.
                            unsafe { to.write_bytes(0, len) };
                        }
                    });
                }
            });
        }
        at = next;
    }
}

#[cfg(test)]
thread_local! {
    static COPY_MAPPED_FALLBACKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Number of `copy_mapped` calls on the current thread that fell back to
/// piece-by-piece region reads after encountering an unreadable page.
#[cfg(test)]
pub(crate) fn copy_mapped_fallbacks() -> u64 {
    COPY_MAPPED_FALLBACKS.with(std::cell::Cell::get)
}

/// Moves bytes between overlapping title ranges when both are committed.
fn move_mapped(dst: *mut u8, src: *const u8, len: usize) {
    if crate::texture::committed(src, len) && crate::texture::committed(dst, len) {
        let _own = crate::watch::own_write_untold(crate::watch::Own::CopyMapped);
        let _writing = crate::watch::writing(dst as usize, len);
        // SAFETY: both ranges name committed title memory. The copy
        // preserves the source bytes when the ranges overlap.
        unsafe { std::ptr::copy(src, dst, len) };
    }
}

/// The end and readability of the region containing `at`.
fn source_region(at: usize) -> (usize, bool) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    let page_end = (at | 0xfff).saturating_add(1);
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
        return (page_end, false);
    }
    let readable = info.State == MEM_COMMIT
        && info.Protect != 0
        && info.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0;
    let end = (info.BaseAddress as usize)
        .saturating_add(info.RegionSize)
        .max(page_end);
    (end, readable)
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// [`read_into`], reading in place where it can (a guarded read, whose
/// fault on an unmapped page falls back to the kernel, which tells): no
/// system call for memory that is there. Records mode's reads of the title's
/// view records (`crate::records`).
pub(crate) fn read_into_direct(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if crate::texture::direct_read::read_in_place(dst, src) {
        return true;
    }
    read_into(src, dst)
}

/// Whether any page in `[addr, addr + len)` is mapped and readable.
pub(crate) fn has_mapped_memory(addr: u64, len: u64) -> bool {
    if addr == 0 || len == 0 {
        return false;
    }
    let mut probe = [0u8; 4];
    if read_into(addr as *const u8, &mut probe[..len.min(4) as usize]) {
        return true;
    }
    let start = addr as usize;
    let end = start.saturating_add(usize::try_from(len).unwrap_or(usize::MAX));
    let mut at = start;
    while at < end {
        let (region_end, readable) = source_region(at);
        if readable && read_into(at as *const u8, &mut probe[..1]) {
            return true;
        }
        at = region_end.min(end);
    }
    // Wine's VirtualQuery can omit host mappings: probe the tail too
    // (streamed textures often populate lower mips at the end first).
    if len > 4 {
        let tail = end.saturating_sub(4);
        if read_into(tail as *const u8, &mut probe) {
            return true;
        }
    }
    false
}

/// Copies `len` bytes from `src` to `dst` in the kernel: false if a source
/// page is not readable or a destination page not writable (the bytes
/// before that page may have been copied).
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut done = 0;
    // SAFETY: the destination is `len` bytes the caller may write, host
    // memory or title memory; the kernel checks both ranges, and a page it
    // cannot read or write fails the call instead of faulting.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
///
/// Through [`read`]: the kernel refuses an unmapped destination page as it
/// does a source page. `WriteProcessMemory` makes the same copy, but asks
/// for the destination's region first, at `VirtualQuery`'s cost (see
/// [`copy_mapped`]): 0.35 ms for each piece of the world's copy-back, 39 ms
/// per frame.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    let write = |at: usize, n: usize| read(src.wrapping_add(at - dst as usize), at as *mut u8, n);
    if len == 0 || write(dst as usize, len) {
        return;
    }
    // The pages the runtime's table shows (MANGROVE_SOFT_PAGES) take what
    // the shaders wrote through it, each into the section's own view.
    if crate::soft::through(dst as usize, src as *mut u8, len, true, |at, _, n| {
        write(at, n)
    })
    .is_some()
    {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                write(at, n);
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

#[cfg(test)]
mod title_copies {
    use super::{copy_mapped, write_mapped};
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE,
        VirtualAlloc, VirtualFree, VirtualProtect,
    };

    const BLOCK: usize = 64 << 10;

    /// Three reserved blocks, the first and the last committed and filled
    /// with `fill`: title memory with an unmapped block in it.
    fn holed(fill: u8) -> *mut u8 {
        // SAFETY: a fresh reservation; the committed blocks are ours to fill.
        unsafe {
            let base =
                VirtualAlloc(std::ptr::null(), 3 * BLOCK, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            for block in [0, 2] {
                let at = base.add(block * BLOCK);
                assert!(!VirtualAlloc(at.cast(), BLOCK, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.write_bytes(fill, BLOCK);
            }
            base
        }
    }

    fn block<'a>(base: *const u8, n: usize) -> &'a [u8] {
        // SAFETY: tests ask for committed blocks only.
        unsafe { std::slice::from_raw_parts(base.add(n * BLOCK), BLOCK) }
    }

    fn release(base: *mut u8) {
        // SAFETY: a reservation of `holed`.
        assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
    }

    fn pattern() -> Vec<u8> {
        (0..3 * BLOCK).map(|i| (i % 251) as u8 + 1).collect()
    }

    #[test]
    fn title_copies_reach_mapped_destinations_and_stop_at_unmapped_pages() {
        let from = pattern();
        // All mapped: copied, through a destination that was never asked.
        let to = holed(0xee);
        copy_mapped(to, from.as_ptr(), BLOCK, true);
        assert_eq!(block(to, 0), &from[..BLOCK]);
        release(to);
        // An unmapped block in the destination: nothing faults, and nothing
        // arrives from that block on.
        let to = holed(0xee);
        copy_mapped(to, from.as_ptr(), 3 * BLOCK, true);
        assert!(block(to, 2).iter().all(|&b| b == 0xee));
        release(to);
        // An unmapped block in the source reads as zeros.
        let holes = holed(7);
        let mut to = vec![0xeeu8; 3 * BLOCK];
        copy_mapped(to.as_mut_ptr(), holes, 3 * BLOCK, true);
        assert!(to[..BLOCK].iter().all(|&b| b == 7));
        assert!(to[BLOCK..2 * BLOCK].iter().all(|&b| b == 0));
        assert!(to[2 * BLOCK..].iter().all(|&b| b == 7));
        release(holes);
    }

    #[test]
    fn long_unmapped_stretches_read_as_zeros() {
        // 64 reserved blocks: the first and 8 KiB of the second committed,
        // and the last: a hole starting inside a block and spanning many.
        const N: usize = 64;
        let commit = |at: *mut u8, len: usize, fill: u8| {
            // SAFETY: inside the reservation below, ours to fill.
            unsafe {
                assert!(!VirtualAlloc(at.cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.write_bytes(fill, len);
            }
        };
        // SAFETY: a fresh reservation, released below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), N * BLOCK, MEM_RESERVE, PAGE_NOACCESS) };
        let base = base.cast::<u8>();
        assert!(!base.is_null());
        commit(base, BLOCK + (8 << 10), 7);
        // SAFETY: the last block of the reservation.
        commit(unsafe { base.add((N - 1) * BLOCK) }, BLOCK, 9);
        // Neither end aligned.
        let mut to = vec![0xeeu8; N * BLOCK - 200];
        // SAFETY: inside the reservation.
        copy_mapped(
            to.as_mut_ptr(),
            unsafe { base.add(100) },
            N * BLOCK - 200,
            false,
        );
        let (hole, last) = (BLOCK + (8 << 10) - 100, (N - 1) * BLOCK - 100);
        assert!(to[..hole].iter().all(|&b| b == 7));
        assert!(to[hole..last].iter().all(|&b| b == 0));
        assert!(to[last..].iter().all(|&b| b == 9));
        release(base);
    }

    #[test]
    fn protected_holes_inside_a_copy_preserve_the_readable_bytes() {
        const PAGE: usize = 4 << 10;
        // SAFETY: a fresh allocation, filled and protected by this test.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * BLOCK,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast::<u8>()
        };
        assert!(!base.is_null());
        let mut old = 0;
        // SAFETY: these are pages of the allocation above.
        unsafe {
            base.write_bytes(7, 4 * BLOCK);
            for offset in [3 * PAGE, BLOCK + PAGE] {
                assert_ne!(
                    VirtualProtect(base.add(offset).cast(), PAGE, PAGE_NOACCESS, &mut old),
                    0
                );
            }
        }
        let mut to = vec![0xee; 4 * BLOCK - 200];
        copy_mapped(to.as_mut_ptr(), base.wrapping_add(100), to.len(), false);
        for (i, byte) in to.into_iter().enumerate() {
            let page = (i + 100) / PAGE;
            let expected = if [3, BLOCK / PAGE + 1].contains(&page) {
                0
            } else {
                7
            };
            assert_eq!(byte, expected, "byte {i:#x}");
        }
        release(base);
    }

    #[test]
    fn copy_back_writes_mapped_pages_only() {
        let from = pattern();
        let to = holed(0xee);
        write_mapped(to, from.as_ptr(), 3 * BLOCK);
        assert_eq!(block(to, 0), &from[..BLOCK]);
        assert_eq!(block(to, 2), &from[2 * BLOCK..]);
        release(to);
        // Neither aligned nor whole: the bytes around the range stay.
        let to = holed(0xee);
        // SAFETY: inside the first block.
        write_mapped(unsafe { to.add(100) }, from.as_ptr(), BLOCK - 300);
        let first = block(to, 0);
        assert_eq!(first[100..BLOCK - 200], from[..BLOCK - 300]);
        let around = first[..100].iter().chain(&first[BLOCK - 200..]);
        assert!(around.into_iter().all(|&b| b == 0xee));
        // A page that is mapped but not writable is not written either
        // (guarded title blocks are opened before they are copied back).
        let mut old = 0;
        // SAFETY: a committed block of ours.
        let protected =
            unsafe { VirtualProtect(to.add(2 * BLOCK).cast(), BLOCK, PAGE_READONLY, &mut old) };
        assert_ne!(protected, 0);
        // SAFETY: the third block.
        write_mapped(unsafe { to.add(2 * BLOCK) }, from.as_ptr(), BLOCK);
        assert!(block(to, 2).iter().all(|&b| b == 0xee));
        release(to);
    }
}

/// Keeps the backing heap of an in-place title buffer alive
/// (`OpenExistingHeapFromAddress*`); empty for committed buffers
/// (`mach_vm_remap`), which own their own heap.
#[derive(Default)]
pub(crate) struct HostResidency(#[allow(dead_code)] Option<ID3D12Heap>);

pub(crate) fn open_existing_heap_buffer(
    device: &ID3D12Device,
    address: usize,
    len: usize,
) -> Option<TitleBuffer<ID3D12Resource, HostResidency>> {
    use std::ffi::c_void;
    use windows::core::Interface;

    // SAFETY: `address` and `len` are page-aligned and live for the call;
    // D3D12 refuses unsupported hosts with an error HRESULT.
    let heap = unsafe {
        device
            .cast::<ID3D12Device13>()
            .and_then(|d13| d13.OpenExistingHeapFromAddress1(address as *const c_void, len))
            .or_else(|_| {
                device
                    .cast::<ID3D12Device3>()?
                    .OpenExistingHeapFromAddress(address as *const c_void)
            })
            .ok()?
    };

    let mut desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };

    for flags in [
        D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_NONE,
    ] {
        desc.Flags = flags;
        let mut placed: Option<ID3D12Resource> = None;
        // SAFETY: plain placement at offset 0 of a live heap of `len` bytes.
        let made = unsafe {
            device.CreatePlacedResource(
                &heap,
                0,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut placed,
            )
        };
        if let Ok(()) = made
            && let Some(buffer) = placed
        {
            // SAFETY: `buffer` is live.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            if gpu != 0 {
                return Some(TitleBuffer {
                    buffer,
                    cpu: address as *mut u8,
                    offset: 0,
                    gpu,
                    residency: HostResidency(Some(heap)),
                });
            }
        }
    }
    None
}

impl Host {
    pub(crate) fn open_existing_heap_supported(&self) -> bool {
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            if cfg!(feature = "diagnostics") && crate::switch::on("MANGROVE_D3D12_WARP") {
                return false;
            }
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            };
            let page = crate::watch::PAGE;
            // SAFETY: standalone `PAGE`-byte allocation freed below after dropping
            // any opened heap/buffer.
            let ptr = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    page,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            if ptr.is_null() {
                return false;
            }
            let opened = open_existing_heap_buffer(&self.device, ptr as usize, page);
            let ok = opened.is_some();
            drop(opened);
            // SAFETY: `ptr` was allocated with `VirtualAlloc`.
            unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
            if ok {
                tracing::info!("in-place title memory active (OpenExistingHeapFromAddress)");
            }
            ok
        })
    }

    /// Wraps an already-mapped page-aligned title range `[address, address + len)`
    /// directly via `OpenExistingHeapFromAddress*` when supported by the host
    /// (e.g. `mangrove-d3d12`), without remapping the title's virtual pages.
    pub(crate) fn open_existing_buffer(
        &self,
        address: usize,
        len: usize,
    ) -> Option<TitleBuffer<ID3D12Resource, HostResidency>> {
        let page = crate::watch::PAGE;
        if address == 0
            || len < page
            || !address.is_multiple_of(page)
            || !len.is_multiple_of(page)
            || address.checked_add(len).is_none()
        {
            return None;
        }
        self.open_existing_heap_supported()
            .then(|| open_existing_heap_buffer(&self.device, address, len))
            .flatten()
    }
}

impl HostMemory for Host {
    type Buffer = ID3D12Resource;
    type Residency = HostResidency;

    /// A GPU-only buffer of `size` bytes in the copy-destination state.
    #[track_caller]
    fn default_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        crate::mem_census::made("default buffer", size.max(1));
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        made.ok().and(buffer)
    }

    /// A buffer in the upload heap, mapped for writing.
    #[track_caller]
    fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let made = self.mapped_buffer(size, false)?;
        crate::memtel::track(
            &made.0,
            crate::memtel::UPLOAD,
            size.max(1),
            std::panic::Location::caller(),
        );
        Some(made)
    }

    /// A buffer in the readback heap, mapped for reading, in the
    /// copy-destination state.
    #[track_caller]
    fn readback_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let made = self.mapped_buffer(size, true)?;
        crate::memtel::track(
            &made.0,
            crate::memtel::READBACK,
            size.max(1),
            std::panic::Location::caller(),
        );
        Some(made)
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    #[track_caller]
    fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        crate::mem_census::made("shared buffer", size.max(1));
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        #[cfg(feature = "diagnostics")]
        let heap = if self.copies_in_video_memory() {
            D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
                ..Default::default()
            }
        } else {
            heap
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => {
                let buffer = buffer?;
                crate::memtel::track(
                    &buffer,
                    crate::memtel::SHARED,
                    size.max(1),
                    std::panic::Location::caller(),
                );
                Some((buffer, data.cast()))
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    unsafe fn title_buffer(
        &self,
        address: usize,
        len: usize,
        preserve_contents: bool,
    ) -> Option<TitleBuffer<ID3D12Resource, HostResidency>> {
        let page = crate::watch::PAGE;
        if address == 0
            || len < page
            || !address.is_multiple_of(page)
            || !len.is_multiple_of(page)
            || address.checked_add(len).is_none()
        {
            return None;
        }
        if self.open_existing_heap_supported()
            && let Some(tb) = open_existing_heap_buffer(&self.device, address, len)
        {
            return Some(tb);
        }
        // SAFETY: caller upholds `[address, address + len)` alignment and ownership.
        unsafe { crate::alias::remap_title_buffer(self, address, len, preserve_contents) }
    }
}

impl HostPresent for Host {
    type Texture = ID3D12Resource;

    fn present(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
    ) -> Option<bool> {
        Host::present(self, texture, state, overlay, frame)
    }
}

impl HostBackend for Host {
    fn kind(&self) -> BackendKind {
        self.backend
    }
}

fn d3d_buffer_state(state: BufferState) -> D3D12_RESOURCE_STATES {
    match state {
        BufferState::Common => D3D12_RESOURCE_STATE_COMMON,
        BufferState::UnorderedAccess => D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        BufferState::ShaderRead => D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
        BufferState::CopySource => D3D12_RESOURCE_STATE_COPY_SOURCE,
        BufferState::CopyDest => D3D12_RESOURCE_STATE_COPY_DEST,
        BufferState::IndirectArgument => D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    }
}

/// Thin adapter borrowing a raw `ID3D12GraphicsCommandList` (such as
/// `Host::prelude`) so callers like `twin::copy` can record through the host
/// command traits without duplicating the D3D12 list implementations.
struct RawList<'a>(&'a ID3D12GraphicsCommandList);

impl HostCommands for RawList<'_> {
    type Buffer = ID3D12Resource;

    fn copy_buffer(
        &self,
        dst: &ID3D12Resource,
        dst_offset: u64,
        src: &ID3D12Resource,
        src_offset: u64,
        bytes: u64,
    ) {
        // SAFETY: an open command list with live buffers and caller-checked ranges.
        unsafe {
            self.0
                .CopyBufferRegion(dst, dst_offset, src, src_offset, bytes);
        }
    }

    fn copy_whole_buffer(&self, dst: &ID3D12Resource, src: &ID3D12Resource) {
        // SAFETY: an open command list with live buffers.
        unsafe {
            self.0.CopyResource(dst, src);
        }
    }

    fn uav_barrier(&self) {
        // SAFETY: an open command list; global UAV barrier names no resource.
        unsafe {
            self.0.ResourceBarrier(&[uav_barrier()]);
        }
    }

    fn buffer_barriers(
        &self,
        transitions: &[(&ID3D12Resource, BufferState, BufferState)],
        with_uav: bool,
    ) {
        if transitions.is_empty() && !with_uav {
            return;
        }
        if !with_uav && let &[(buffer, before, after)] = transitions {
            if before != after {
                let b = transition(buffer, d3d_buffer_state(before), d3d_buffer_state(after));
                // SAFETY: an open command list and a live buffer.
                unsafe {
                    self.0.ResourceBarrier(&[b]);
                }
            }
            return;
        }
        let mut barriers: smallvec::SmallVec<[D3D12_RESOURCE_BARRIER; 8]> =
            smallvec::SmallVec::with_capacity(transitions.len() + usize::from(with_uav));
        if with_uav {
            barriers.push(uav_barrier());
        }
        for &(buffer, before, after) in transitions {
            if before != after {
                barriers.push(transition(
                    buffer,
                    d3d_buffer_state(before),
                    d3d_buffer_state(after),
                ));
            }
        }
        if !barriers.is_empty() {
            // SAFETY: an open command list and live buffers.
            unsafe {
                self.0.ResourceBarrier(&barriers);
            }
        }
    }

    fn close(&self) {
        // SAFETY: an open command list.
        if let Err(e) = unsafe { self.0.Close() } {
            fail(format_args!("a host command list did not close ({e})"));
        }
    }
}

impl HostCommands for HostList {
    type Buffer = ID3D12Resource;

    fn copy_buffer(
        &self,
        dst: &ID3D12Resource,
        dst_offset: u64,
        src: &ID3D12Resource,
        src_offset: u64,
        bytes: u64,
    ) {
        RawList(&self.list).copy_buffer(dst, dst_offset, src, src_offset, bytes);
    }

    fn copy_whole_buffer(&self, dst: &ID3D12Resource, src: &ID3D12Resource) {
        RawList(&self.list).copy_whole_buffer(dst, src);
    }

    fn uav_barrier(&self) {
        RawList(&self.list).uav_barrier();
    }

    fn buffer_barriers(
        &self,
        transitions: &[(&ID3D12Resource, BufferState, BufferState)],
        with_uav: bool,
    ) {
        RawList(&self.list).buffer_barriers(transitions, with_uav);
    }

    fn close(&self) {
        HostList::close(self);
    }
}

impl HostCompute for RawList<'_> {
    type RootSignature = ID3D12RootSignature;
    type PipelineState = ID3D12PipelineState;

    fn set_compute_root_signature(&self, root: &ID3D12RootSignature) {
        // SAFETY: an open command list and a live root signature.
        unsafe { self.0.SetComputeRootSignature(root) };
    }

    fn set_pipeline_state(&self, pipeline: &ID3D12PipelineState) {
        // SAFETY: an open command list and a live pipeline state.
        unsafe { self.0.SetPipelineState(pipeline) };
    }

    fn set_compute_constants(&self, slot: u32, words: &[u32], offset: u32) {
        if words.is_empty() {
            return;
        }
        // SAFETY: an open command list and `words` covers `words.len()` dwords.
        unsafe {
            self.0.SetComputeRoot32BitConstants(
                slot,
                words.len() as u32,
                words.as_ptr().cast(),
                offset,
            );
        }
    }

    fn set_compute_cbv(&self, slot: u32, gpu_address: u64) {
        // SAFETY: an open command list and a live host GPU buffer address.
        unsafe { self.0.SetComputeRootConstantBufferView(slot, gpu_address) };
    }

    fn set_compute_srv(&self, slot: u32, gpu_address: u64) {
        // SAFETY: an open command list and a live host GPU buffer address.
        unsafe { self.0.SetComputeRootShaderResourceView(slot, gpu_address) };
    }

    fn set_compute_uav(&self, slot: u32, gpu_address: u64) {
        // SAFETY: an open command list and a live host GPU buffer address.
        unsafe { self.0.SetComputeRootUnorderedAccessView(slot, gpu_address) };
    }

    fn dispatch(&self, x: u32, y: u32, z: u32) {
        // SAFETY: an open command list with bound pipeline and root arguments.
        unsafe { self.0.Dispatch(x, y, z) };
    }
}

impl HostCompute for HostList {
    type RootSignature = ID3D12RootSignature;
    type PipelineState = ID3D12PipelineState;

    fn set_compute_root_signature(&self, root: &ID3D12RootSignature) {
        RawList(&self.list).set_compute_root_signature(root);
    }

    fn set_pipeline_state(&self, pipeline: &ID3D12PipelineState) {
        RawList(&self.list).set_pipeline_state(pipeline);
    }

    fn set_compute_constants(&self, slot: u32, words: &[u32], offset: u32) {
        RawList(&self.list).set_compute_constants(slot, words, offset);
    }

    fn set_compute_cbv(&self, slot: u32, gpu_address: u64) {
        RawList(&self.list).set_compute_cbv(slot, gpu_address);
    }

    fn set_compute_srv(&self, slot: u32, gpu_address: u64) {
        RawList(&self.list).set_compute_srv(slot, gpu_address);
    }

    fn set_compute_uav(&self, slot: u32, gpu_address: u64) {
        RawList(&self.list).set_compute_uav(slot, gpu_address);
    }

    fn dispatch(&self, x: u32, y: u32, z: u32) {
        RawList(&self.list).dispatch(x, y, z);
    }
}

fn d3d_copy_location(
    location: &TextureCopyLocation<'_, ID3D12Resource>,
) -> D3D12_TEXTURE_COPY_LOCATION {
    match *location {
        TextureCopyLocation::Subresource { resource, index } => D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the copy command never releases.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: index,
            },
        },
        TextureCopyLocation::PlacedFootprint {
            resource,
            footprint,
        } => D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: footprint.offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT(footprint.format as i32),
                        Width: footprint.width,
                        Height: footprint.height,
                        Depth: footprint.depth,
                        RowPitch: footprint.row_pitch,
                    },
                },
            },
        },
    }
}

impl HostTextures for RawList<'_> {
    type Resource = ID3D12Resource;

    fn texture_barriers(&self, transitions: &[(&ID3D12Resource, TextureState, TextureState)]) {
        if transitions.is_empty() {
            return;
        }
        let barriers: Vec<_> = transitions
            .iter()
            .map(|&(resource, before, after)| {
                transition(
                    resource,
                    D3D12_RESOURCE_STATES(before.0 as i32),
                    D3D12_RESOURCE_STATES(after.0 as i32),
                )
            })
            .collect();
        // SAFETY: an open command list and live textures.
        unsafe {
            self.0.ResourceBarrier(&barriers);
        }
    }

    fn copy_texture_region(
        &self,
        dst: &TextureCopyLocation<'_, ID3D12Resource>,
        x: u32,
        y: u32,
        z: u32,
        src: &TextureCopyLocation<'_, ID3D12Resource>,
        src_box: Option<&TextureBox>,
    ) {
        let dst = d3d_copy_location(dst);
        let src = d3d_copy_location(src);
        let host_box = src_box.map(|b| D3D12_BOX {
            left: b.left,
            top: b.top,
            front: b.front,
            right: b.right,
            bottom: b.bottom,
            back: b.back,
        });
        // SAFETY: an open command list and live resources described by `dst` and `src`.
        unsafe {
            self.0.CopyTextureRegion(
                &dst,
                x,
                y,
                z,
                &src,
                host_box.as_ref().map(std::ptr::from_ref),
            );
        }
    }

    fn copy_texture_resource(&self, dst: &ID3D12Resource, src: &ID3D12Resource) {
        // SAFETY: an open command list and live textures.
        unsafe {
            self.0.CopyResource(dst, src);
        }
    }
}

impl HostTextures for HostList {
    type Resource = ID3D12Resource;

    fn texture_barriers(&self, transitions: &[(&ID3D12Resource, TextureState, TextureState)]) {
        RawList(&self.list).texture_barriers(transitions);
    }

    fn copy_texture_region(
        &self,
        dst: &TextureCopyLocation<'_, ID3D12Resource>,
        x: u32,
        y: u32,
        z: u32,
        src: &TextureCopyLocation<'_, ID3D12Resource>,
        src_box: Option<&TextureBox>,
    ) {
        RawList(&self.list).copy_texture_region(dst, x, y, z, src, src_box);
    }

    fn copy_texture_resource(&self, dst: &ID3D12Resource, src: &ID3D12Resource) {
        RawList(&self.list).copy_texture_resource(dst, src);
    }
}

impl HostGraphics for HostList {
    fn set_primitive_topology(&self, topology: u32) {
        // SAFETY: an open command list.
        unsafe {
            self.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(topology as i32));
        }
    }

    fn set_viewports(&self, viewports: &[Viewport]) {
        let d3d: Vec<_> = viewports
            .iter()
            .map(|v| D3D12_VIEWPORT {
                TopLeftX: v.top_left_x,
                TopLeftY: v.top_left_y,
                Width: v.width,
                Height: v.height,
                MinDepth: v.min_depth,
                MaxDepth: v.max_depth,
            })
            .collect();
        // SAFETY: an open command list.
        unsafe {
            self.list.RSSetViewports(&d3d);
        }
    }

    fn set_scissor_rects(&self, rects: &[HostRect]) {
        let d3d: Vec<_> = rects
            .iter()
            .map(|r| RECT {
                left: r.left,
                top: r.top,
                right: r.right,
                bottom: r.bottom,
            })
            .collect();
        // SAFETY: an open command list.
        unsafe {
            self.list.RSSetScissorRects(&d3d);
        }
    }

    fn set_blend_factor(&self, factor: Option<[f32; 4]>) {
        // SAFETY: an open command list.
        unsafe {
            self.list.OMSetBlendFactor(factor.as_ref());
        }
    }

    fn set_stencil_ref(&self, reference: u32) {
        // SAFETY: an open command list.
        unsafe {
            self.list.OMSetStencilRef(reference);
        }
    }

    fn set_depth_bounds(&self, min: f32, max: f32) {
        if let Some(list) = &self.depth_bounds {
            // SAFETY: the host supports depth bounds and the command list is open.
            unsafe {
                list.OMSetDepthBounds(min, max);
            }
        }
    }

    fn set_vertex_buffers(&self, start_slot: u32, views: &[VertexBufferView]) {
        let d3d: Vec<_> = views
            .iter()
            .map(|v| D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: v.gpu_address,
                SizeInBytes: v.size_bytes,
                StrideInBytes: v.stride_bytes,
            })
            .collect();
        // SAFETY: an open command list; callers keep the referenced buffers alive.
        unsafe {
            self.list
                .IASetVertexBuffers(start_slot, (!d3d.is_empty()).then_some(d3d.as_slice()));
        }
    }

    fn set_index_buffer(&self, view: Option<&IndexBufferView>) {
        let d3d = view.map(|v| D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: v.gpu_address,
            SizeInBytes: v.size_bytes,
            Format: DXGI_FORMAT(v.format as i32),
        });
        // SAFETY: an open command list; callers keep any referenced buffer alive.
        unsafe {
            self.list
                .IASetIndexBuffer(d3d.as_ref().map(std::ptr::from_ref));
        }
    }

    fn draw_instanced(
        &self,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) {
        // SAFETY: an open command list with graphics pipeline state configured.
        unsafe {
            self.list
                .DrawInstanced(vertex_count, instance_count, start_vertex, start_instance);
        }
    }

    fn draw_indexed_instanced(
        &self,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        // SAFETY: an open command list with graphics pipeline and index buffer configured.
        unsafe {
            self.list.DrawIndexedInstanced(
                index_count,
                instance_count,
                start_index,
                base_vertex,
                start_instance,
            );
        }
    }

    fn dispatch_mesh(&self, x: u32, y: u32, z: u32) -> bool {
        let Ok(l6) = self.list.cast::<ID3D12GraphicsCommandList6>() else {
            return false;
        };
        // SAFETY: an open command list supporting `ID3D12GraphicsCommandList6`.
        unsafe {
            l6.DispatchMesh(x, y, z);
        }
        true
    }
}

fn d3d_clear_rects(rects: &[ClearRect]) -> Vec<RECT> {
    rects
        .iter()
        .map(|r| RECT {
            left: r.left,
            top: r.top,
            right: r.right,
            bottom: r.bottom,
        })
        .collect()
}

impl HostRenderTargets for HostList {
    type Resource = ID3D12Resource;
    type RenderTargetView = D3D12_CPU_DESCRIPTOR_HANDLE;
    type DepthStencilView = D3D12_CPU_DESCRIPTOR_HANDLE;
    type CpuView = D3D12_CPU_DESCRIPTOR_HANDLE;
    type GpuView = D3D12_GPU_DESCRIPTOR_HANDLE;

    fn set_render_targets(
        &self,
        rtvs: &[D3D12_CPU_DESCRIPTOR_HANDLE],
        dsv: Option<&D3D12_CPU_DESCRIPTOR_HANDLE>,
    ) {
        // SAFETY: an open command list and fresh views made on the host.
        unsafe {
            self.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.map(std::ptr::from_ref),
            );
        }
    }

    fn clear_render_target_view(
        &self,
        rtv: &D3D12_CPU_DESCRIPTOR_HANDLE,
        color: [f32; 4],
        rects: &[ClearRect],
    ) {
        let d3d = d3d_clear_rects(rects);
        // SAFETY: an open command list and live render-target view.
        unsafe {
            self.list.ClearRenderTargetView(
                *rtv,
                &color,
                (!d3d.is_empty()).then_some(d3d.as_slice()),
            );
        }
    }

    fn clear_depth_stencil_view(
        &self,
        dsv: &D3D12_CPU_DESCRIPTOR_HANDLE,
        clear_flags: u32,
        depth: f32,
        stencil: u8,
        rects: &[ClearRect],
    ) {
        let d3d = d3d_clear_rects(rects);
        // SAFETY: an open command list and live depth-stencil view.
        unsafe {
            self.list.ClearDepthStencilView(
                *dsv,
                D3D12_CLEAR_FLAGS(clear_flags as i32),
                depth,
                stencil,
                (!d3d.is_empty()).then_some(d3d.as_slice()),
            );
        }
    }

    fn clear_unordered_access_view_float(
        &self,
        gpu: &D3D12_GPU_DESCRIPTOR_HANDLE,
        cpu: &D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: &ID3D12Resource,
        values: [f32; 4],
        rects: &[ClearRect],
    ) {
        let d3d = d3d_clear_rects(rects);
        // SAFETY: an open command list and views naming a live resource.
        unsafe {
            self.list
                .ClearUnorderedAccessViewFloat(*gpu, *cpu, resource, &values, &d3d);
        }
    }

    fn clear_unordered_access_view_uint(
        &self,
        gpu: &D3D12_GPU_DESCRIPTOR_HANDLE,
        cpu: &D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: &ID3D12Resource,
        values: [u32; 4],
        rects: &[ClearRect],
    ) {
        let d3d = d3d_clear_rects(rects);
        // SAFETY: an open command list and views naming a live resource.
        unsafe {
            self.list
                .ClearUnorderedAccessViewUint(*gpu, *cpu, resource, &values, &d3d);
        }
    }
}

impl HostExecution for HostList {
    type Buffer = ID3D12Resource;
    type Texture = ID3D12Resource;
    type DescriptorHeap = ID3D12DescriptorHeap;
    type CommandSignature = ID3D12CommandSignature;

    fn set_descriptor_heaps(&self, heaps: &[&ID3D12DescriptorHeap]) {
        let d3d: Vec<_> = heaps.iter().map(|&h| Some(h.clone())).collect();
        // SAFETY: an open command list and shader-visible heaps kept alive by the caller.
        unsafe {
            self.list.SetDescriptorHeaps(&d3d);
        }
    }

    fn execute_indirect(
        &self,
        signature: &ID3D12CommandSignature,
        max_count: u32,
        args: &ID3D12Resource,
        args_offset: u64,
        count: Option<(&ID3D12Resource, u64)>,
    ) {
        // SAFETY: an open command list, cached command signature, and live argument/count buffers.
        unsafe {
            self.list.ExecuteIndirect(
                signature,
                max_count,
                args,
                args_offset,
                count.map(|(buf, _)| buf),
                count.map_or(0, |(_, off)| off),
            );
        }
    }

    fn resolve_subresource(
        &self,
        dst: &ID3D12Resource,
        dst_subresource: u32,
        src: &ID3D12Resource,
        src_subresource: u32,
        format: u32,
        clip_region: Option<(u32, u32)>,
    ) {
        let format = DXGI_FORMAT(format as i32);
        match clip_region {
            None => {
                // SAFETY: an open command list and live resolve textures in matching sizes.
                unsafe {
                    self.list.ResolveSubresource(
                        dst,
                        dst_subresource,
                        src,
                        src_subresource,
                        format,
                    );
                }
            }
            Some((width, height)) => {
                if let Ok(list1) = self.list.cast::<ID3D12GraphicsCommandList1>() {
                    let rect = RECT {
                        left: 0,
                        top: 0,
                        right: width as i32,
                        bottom: height as i32,
                    };
                    // SAFETY: an open `ID3D12GraphicsCommandList1` and live textures.
                    unsafe {
                        list1.ResolveSubresourceRegion(
                            dst,
                            dst_subresource,
                            0,
                            0,
                            src,
                            src_subresource,
                            Some(&rect),
                            format,
                            D3D12_RESOLVE_MODE_AVERAGE,
                        );
                    }
                }
            }
        }
    }
}

impl HostGraphicsBindings for HostList {
    type RootSignature = ID3D12RootSignature;
    type GpuView = D3D12_GPU_DESCRIPTOR_HANDLE;

    fn set_graphics_root_signature(&self, root: &ID3D12RootSignature) {
        // SAFETY: an open command list and a live root signature.
        unsafe { self.list.SetGraphicsRootSignature(root) };
    }

    fn set_graphics_constants(&self, slot: u32, words: &[u32], offset: u32) {
        if words.is_empty() {
            return;
        }
        // SAFETY: an open command list and `words` covers `words.len()` dwords.
        unsafe {
            self.list.SetGraphicsRoot32BitConstants(
                slot,
                words.len() as u32,
                words.as_ptr().cast(),
                offset,
            );
        }
    }

    fn set_graphics_cbv(&self, slot: u32, gpu_address: u64) {
        // SAFETY: an open command list and a live host GPU buffer address.
        unsafe {
            self.list
                .SetGraphicsRootConstantBufferView(slot, gpu_address)
        };
    }

    fn set_graphics_srv(&self, slot: u32, gpu_address: u64) {
        // SAFETY: an open command list and a live host GPU buffer address.
        unsafe {
            self.list
                .SetGraphicsRootShaderResourceView(slot, gpu_address)
        };
    }

    fn set_graphics_uav(&self, slot: u32, gpu_address: u64) {
        // SAFETY: an open command list and a live host GPU buffer address.
        unsafe {
            self.list
                .SetGraphicsRootUnorderedAccessView(slot, gpu_address)
        };
    }

    fn set_graphics_descriptor_table(&self, slot: u32, base: &D3D12_GPU_DESCRIPTOR_HANDLE) {
        // SAFETY: an open command list and a live shader-visible descriptor handle.
        unsafe { self.list.SetGraphicsRootDescriptorTable(slot, *base) };
    }

    fn set_compute_descriptor_table(&self, slot: u32, base: &D3D12_GPU_DESCRIPTOR_HANDLE) {
        // SAFETY: an open command list and a live shader-visible descriptor handle.
        unsafe { self.list.SetComputeRootDescriptorTable(slot, *base) };
    }
}

impl Host {
    /// An unmapped `D3D12_HEAP_TYPE_READBACK` buffer of `size` bytes in
    /// `D3D12_RESOURCE_STATE_COPY_DEST`.
    #[track_caller]
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        crate::mem_census::made("readback buffer", size.max(1));
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffer creation.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, size, "no readback buffer");
                None
            }
        }
    }

    /// A mapped buffer of `size` bytes: upload memory, or (`readback`)
    /// readback memory in the copy-destination state.
    #[track_caller]
    fn mapped_buffer(&self, size: u64, readback: bool) -> Option<(ID3D12Resource, *mut u8)> {
        crate::mem_census::made("mapped buffer", size.max(1));
        let heap = D3D12_HEAP_PROPERTIES {
            Type: if readback {
                D3D12_HEAP_TYPE_READBACK
            } else {
                D3D12_HEAP_TYPE_UPLOAD
            },
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    if readback {
                        D3D12_RESOURCE_STATE_COPY_DEST
                    } else {
                        D3D12_RESOURCE_STATE_GENERIC_READ
                    },
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, readback, "no mapped buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

/// Replaces the title image with a solid color to check the swap chain,
/// command queue and window independently of the title's render output.
#[cfg(feature = "diagnostics")]
fn present_test_pattern() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let enabled = std::env::var("MANGROVE_PRESENT_TEST").is_ok_and(|v| v == "1");
        if enabled {
            tracing::warn!(
                "MANGROVE_PRESENT_TEST is active: presenting solid magenta instead of the title image"
            );
        }
        enabled
    })
}

#[cfg(not(feature = "diagnostics"))]
fn present_test_pattern() -> bool {
    false
}

const BUFFERS: u32 = 2;

/// Number of DXGI swap-chain back buffers: 3 when MetalFX Frame Generation
/// (`MANGROVE_FRAMEGEN=1`) is enabled so an interpolated frame and a real frame
/// can be paced smoothly without stalling, 2 otherwise.
fn swap_buffers() -> u32 {
    if crate::external::mvfg_enabled() {
        // Every generated picture (`MANGROVE_MVFG_FRAMES`) plus the real
        // one, and one spare, as FrameGen's three are for its interpolated
        // and real pair.
        2 + crate::mvfg::count() as u32
    } else if crate::external::framegen_enabled() {
        3
    } else {
        BUFFERS
    }
}

#[derive(Default)]
struct Presentation {
    presenter: Option<Presenter>,
    retry: SwapChainRetry,
}

#[derive(Default)]
struct SwapChainRetry {
    next_attempt: Option<Instant>,
}

impl SwapChainRetry {
    fn ready(&self, now: Instant) -> bool {
        self.next_attempt.is_none_or(|next| now >= next)
    }

    /// A desktop can become presentable again. Keep retrying while limiting
    /// the DXGI calls and warnings during the outage.
    fn attempt<T, E>(
        &mut self,
        now: Instant,
        operation: impl FnOnce() -> Result<T, E>,
    ) -> Option<Result<T, E>> {
        if !self.ready(now) {
            return None;
        }
        let result = operation();
        self.next_attempt = result.is_err().then(|| now + Duration::from_secs(1));
        Some(result)
    }
}

struct Presenter {
    swap_chain: IDXGISwapChain3,
    /// The queue the swap chain presents on.
    queue: ID3D12CommandQueue,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    hwnd: HWND,
    meter: Meter,
    /// The scaling and overlay pass, once tried.
    compositor: Option<std::result::Result<crate::composite::Compositor, ()>>,
    /// The texture the blend pass writes.
    blended: Option<ID3D12Resource>,
    /// Secondary command list for real-frame presentation after an interpolated
    /// frame (`MANGROVE_FRAMEGEN=1`).
    copy_real: Option<HostList>,
    /// MetalFX Frame Generation presenter state, once tried.
    framegen: Option<std::result::Result<crate::framegen::FrameGenPresenter, ()>>,
    /// MVFG frame generation presenter state, once tried; checked before
    /// `framegen`'s, so with both switches set it takes the pair.
    mvfg: Option<std::result::Result<crate::mvfg::MvfgPresenter, ()>>,
}

#[derive(Clone, Copy)]
struct FrameWindow {
    since: Instant,
    frames: u64,
    drawn: u64,
    /// Frame generation's in-between pictures presented.
    generated: u64,
}

struct FrameRates {
    frames: f64,
    fps: f64,
    ms: f64,
    draws: f64,
    /// The pictures shown a second, frame generation's included; `None`
    /// when it presented none.
    shown_fps: Option<f64>,
}

impl FrameWindow {
    /// Advances this window once its own interval has elapsed.
    fn sample(&mut self, next: Self, interval: Duration) -> Option<FrameRates> {
        let elapsed = next.since.duration_since(self.since);
        if elapsed < interval {
            return None;
        }
        let seconds = elapsed.as_secs_f64();
        let frames = (next.frames - self.frames) as f64;
        let draws = (next.drawn - self.drawn) as f64 / frames;
        let generated = next.generated - self.generated;
        *self = next;
        Some(FrameRates {
            frames,
            fps: frames / seconds,
            ms: seconds * 1000.0 / frames,
            draws,
            shown_fps: (generated > 0).then(|| (frames + generated as f64) / seconds),
        })
    }
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
struct Meter {
    frames: u64,
    caption_window: FrameWindow,
    report_window: FrameWindow,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
}

impl Meter {
    fn new() -> Self {
        let start = FrameWindow {
            since: Instant::now(),
            frames: 0,
            drawn: crate::draw::drawn(),
            generated: crate::external::framegen_generated(),
        };
        Meter {
            frames: 0,
            caption_window: start,
            report_window: start,
            caption: None,
        }
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND) {
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "mangrove_gpu::frame", token = crate::frame::current(), "present");
        self.frames += 1;
        crate::caption::presented(hwnd);
        crate::memory::log_frame();
        crate::rewritten::frame();
        crate::watch::frame_end();
        #[cfg(feature = "diagnostics")]
        crate::watch::frame_done();
        let next = FrameWindow {
            since: Instant::now(),
            frames: self.frames,
            drawn: crate::draw::drawn(),
            generated: crate::external::framegen_generated(),
        };
        let Some(caption_rates) = self.caption_window.sample(next, Duration::from_secs(1)) else {
            return;
        };
        if let Some(report) = self.report_window.sample(next, Duration::from_secs(5)) {
            let FrameRates {
                frames: report_frames,
                fps,
                ms,
                draws,
                ..
            } = report;
            let [cpu, gpu] = SUBMISSION_US
                .each_ref()
                .map(|counter| counter.swap(0, Ordering::Relaxed) as f64 / 1000.0 / report_frames);
            let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
                let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
                PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / report_frames
            });
            let [back_ms, back_mb] = [0, 1].map(|i| {
                COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / report_frames
            });
            let dropped = crate::draw::take_dropped() as f64 / report_frames;
            let held = crate::draw::take_held() as f64 / report_frames;
            let indirect = crate::list::take_indirect() as f64 / report_frames;
            let root_views = crate::draw::take_root_view_slots() as f64 / report_frames;
            let [records, counted] =
                crate::indirect::take_records().map(|n| n as f64 / report_frames);
            let [hoisted, inline] =
                crate::indirect::take_clamps().map(|n| n as f64 / report_frames);
            let [anywhere, theirs, after_inline, unbatched, inline_in_place] =
                crate::indirect::take_inline_why().map(|n| n as f64 / report_frames);
            let clamp_cuts = crate::indirect::take_cuts() as f64 / report_frames;
            let [
                passes,
                grouped,
                after_clamp,
                after_unknown,
                over_written,
                in_place,
                prelude_passes,
                prelude_grouped,
            ] = crate::indirect::take_groups().map(|n| n as f64 / report_frames);
            let [barrier_calls, barriers] =
                crate::indirect::take_barriers().map(|n| n as f64 / report_frames);
            crate::indirect::log_named(report_frames);
            crate::indirect::log_whole_pass(report_frames);
            let [seated, seated_grouped] =
                crate::indirect::take_seated().map(|n| n as f64 / report_frames);
            let switches = take_work_switches() as f64 / report_frames;
            let [past_half, most_spent] = take_budget_spent();
            let past_half = past_half as f64 / report_frames;
            let most_spent = most_spent as f64 * 100.0 / f64::from(crate::indirect::BUDGET);
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made; {held:.0} more \
                 held back with the BVH builder, on purpose) and \
                 {indirect:.0} indirect; {root_views:.0} root-view slots/frame; indirect \
                 max records {records:.0}/frame ({counted:.0} under a count; clamps \
                 {hoisted:.0} hoisted ({prelude_grouped:.0} in {prelude_passes:.0} prelude \
                 group passes), {inline:.0} inline: {anywhere:.0} after a write anywhere, \
                 {theirs:.0} after a write of theirs, {after_inline:.0} after an inline one, \
                 {unbatched:.0} unbatched, {inline_in_place:.0} read in place; \
                 {clamp_cuts:.1} host lists started for clamps; {grouped:.0} in {passes:.0} \
                 group passes ({seated_grouped:.0} in {seated:.0} seated at a span's start); \
                 out of the prelude {after_clamp:.0} after a clamp of the list \
                 not in it, {after_unknown:.0} after a write anywhere, {over_written:.0} over \
                 written bytes, {in_place:.0} read in place; {barrier_calls:.0} barrier calls \
                 of {barriers:.0} barriers; {past_half:.1} host lists past half of their \
                 budget, the most {most_spent:.0}% of it); {switches:.0} draws after \
                 compute/frame",
                making = crate::pipeline::making()
            );
            if let Some(line) = crate::watch::causes::report(report_frames) {
                tracing::info!("{line}");
            }
            if let Some(line) = calls::report(report_frames) {
                tracing::info!("{line}");
            }
            tracing::info!(
                "title commands per frame: {}",
                crate::draw::kinds_line(report_frames)
            );
            crate::ray_skip::log(report_frames);
            crate::ambient_estimate::log(report_frames);
            let (fg_interp, fg_real) = crate::external::take_framegen_presented();
            if fg_interp > 0 || fg_real > 0 {
                let mult = (fg_interp + fg_real) as f64 / fg_real.max(1) as f64;
                tracing::info!(
                    "framegen: rendered {fps:.1} fps -> presented {:.1} fps ({fg_interp} interpolated + {fg_real} real, {mult:.2}x)",
                    fps * mult
                );
            }
            let (textures, bytes, used, shared, saved, replaced) =
                crate::resource::texture_counts();
            let (heaps, heap_used, heap_free) = crate::placement::stats();
            tracing::info!(
                "host textures: {textures} ({:.0} MB, {:.0} MB of them used by lists), title textures sharing one {shared} (saving {:.0} MB), replacing one {replaced}; \
                 heaps of textures {heaps} ({:.0} MB used, {:.0} MB free, {} emptied giving up {:.0} MB); \
                 copies between textures of one memory {:.1}/frame, depth twin copies {:.1}/frame",
                bytes as f64 / 1e6,
                used as f64 / 1e6,
                saved as f64 / 1e6,
                heap_used as f64 / 1e6,
                heap_free as f64 / 1e6,
                crate::resource::HEAPS_EMPTIED[0].load(Ordering::Relaxed),
                crate::resource::HEAPS_EMPTIED[1].load(Ordering::Relaxed) as f64 / 1e6,
                crate::texture::ALIAS_COPIES.swap(0, Ordering::Relaxed) as f64 / report_frames,
                crate::twin::COPIES.swap(0, Ordering::Relaxed) as f64 / report_frames,
            );
            crate::texture::log_bytes(report_frames);
            crate::twin::log(report_frames);
            crate::census::log(report_frames);
            crate::draw::table_memo_line(report_frames);
            if let Some(line) = crate::list::defer_line(report_frames) {
                tracing::info!("{line}");
            }
            // How long the threads that ran held work were held by it: a
            // title thread waits there instead of going on with its frame.
            let ms = |us: u64| us as f64 / 1e3 / report_frames;
            let held: Vec<String> = crate::queue::WHY_NAMES
                .iter()
                .zip(crate::queue::take_blocked())
                .map(|(why, [lock, run])| format!("{why} {:.1} + {:.1}", ms(lock), ms(run)))
                .collect();
            tracing::info!(
                "threads held by host GPU work per frame, ms waiting for the queues' lock + \
                 running it: {}",
                held.join(", ")
            );
            // With MANGROVE_ASYNC_SUBMIT=1 / MANGROVE_FLIGHT1=1: what the
            // submit worker did instead, and how long the host GPU waited.
            flight::log_frame(report_frames);
            crate::queue::log_drains(report_frames);
            crate::queue::log_title_lock(report_frames);
            if let Some(line) = crate::descriptor::mirror_defer_line(report_frames) {
                tracing::info!("{line}");
            }
            crate::queue::log_title_gap();
            crate::title_split::log(report_frames);
            crate::cores::log();
            let phases: Vec<String> = PHASE_NAMES
                .iter()
                .zip(take_phases())
                .map(|(name, us)| format!("{name} {:.1}", ms(us)))
                .collect();
            tracing::info!(
                "host preparing per frame by phase, ms: {}",
                phases.join(", ")
            );
            #[cfg(windows)]
            crate::resource::log_evicting(report_frames);
            {
                let n = STEPS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
                let kinds = STEP_NAMES.len();
                let parts: Vec<String> = STEP_NAMES
                    .iter()
                    .enumerate()
                    .map(|(k, name)| {
                        let (count, ms) = (
                            n[k] as f64 / report_frames,
                            n[kinds + k] as f64 / 1e6 / report_frames,
                        );
                        if sampled(k) {
                            format!("{name} {count:.0} (~{ms:.1} ms)")
                        } else {
                            format!("{name} {count:.0} ({ms:.1} ms)")
                        }
                    })
                    .collect();
                tracing::info!(
                    "host list steps per frame (refreshes, slots, shader writes, table textures and snapshot table checks timed one in {SAMPLE_EVERY}; the rest \
                     of the phase is the loop and the steps' bookkeeping): {}",
                    parts.join(", ")
                );
                let again = SLOTS_AGAIN.swap(0, Ordering::Relaxed);
                if slot_once() != SlotOnce::Off {
                    tracing::info!(
                        "table slots asked again in a submission per frame (MANGROVE_SLOT_ONCE {}): {:.0} of {:.0}",
                        if slot_once() == SlotOnce::On {
                            "leaves them out"
                        } else {
                            "probe"
                        },
                        again as f64 / report_frames,
                        n[2] as f64 / report_frames
                    );
                }
                let saved = SLOT_LOCKS_SAVED.swap(0, Ordering::Relaxed);
                tracing::info!(
                    "table slot heap locks avoided per frame: {:.0}",
                    saved as f64 / report_frames
                );
            }
            #[cfg(windows)]
            crate::descriptor::log_sync(report_frames);
            #[cfg(windows)]
            crate::shadow::log_negative(report_frames);
            #[cfg(windows)]
            crate::sync_parallel::log(report_frames);
            crate::shadow::log_refreshed(report_frames);
            log_in_place_whole(report_frames);
            crate::tiled::log_made(report_frames);
            crate::descriptor::host::log_typed_raw(report_frames);
            crate::direct::log_frame(report_frames);
            crate::alias::log_unaliased();
            #[cfg(windows)]
            crate::prep_overlap::log(report_frames);
            {
                let k = COPY_KINDS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
                let per = |n: u64| n as f64 / report_frames;
                let mb = |b: u64| b as f64 / 1e6 / report_frames;
                let [compared, compared_bytes, same, same_bytes, comparing] = same_copy::take();
                // The refreshes are the rest of the copies' line (both
                // counters were taken above, as ms and MB per frame).
                let refresh_ms = (copy_ms - ms(k[1] + k[4])).max(0.0);
                let refresh_mb = (copy_mb - mb(k[2] + k[5])).max(0.0);
                tracing::info!(
                    "host preparing copies per frame: title copies {:.1} ({:.1} MB, {:.1} ms), fills of upload \
                     memory {:.1} ({:.1} MB, {:.1} ms), refreshes of host copies {refresh_mb:.1} MB \
                     {refresh_ms:.1} ms; title copies compared {:.1} ({:.1} MB, {:.1} ms), already in place \
                     {:.1} ({:.1} MB){}",
                    per(k[0]),
                    mb(k[2]),
                    ms(k[1]),
                    per(k[3]),
                    mb(k[5]),
                    ms(k[4]),
                    per(compared),
                    mb(compared_bytes),
                    ms(comparing),
                    per(same),
                    mb(same_bytes),
                    if same_copy::mode() == same_copy::Mode::Skip {
                        ", left out"
                    } else {
                        ""
                    },
                );
                gpu_copies::log_frame(report_frames);
                crate::list::log_gpu_uploads(report_frames);
                // The deferred translation's time by call kind
                // (MANGROVE_TRANSLATE_PROFILE).
                #[cfg(windows)]
                crate::translate_prof::log(report_frames);
            }
            let c = crate::rewritten::take();
            if c.late + c.snapshots + c.left + c.after_shader + c.tables > 0 {
                tracing::info!(
                    "constants a title copy rewrites under a pass: {:.1} snapshots/frame ({:.2} KB/frame), \
                     {:.1} tables/frame made afresh for them ({:.0} host views/frame made in their slots, \
                     {:.2} KB/frame of their records read at submission), \
                     {:.1} reads/frame ran with a later copy's bytes; where a shader's write was declared \
                     over them before the pass, {:.1} reads/frame left in place and {:.1} snapshots/frame taken",
                    c.snapshots as f64 / report_frames,
                    c.bytes as f64 / report_frames / 1e3,
                    c.tables as f64 / report_frames,
                    c.views as f64 / report_frames,
                    c.record_bytes as f64 / report_frames / 1e3,
                    c.late as f64 / report_frames,
                    c.left as f64 / report_frames,
                    c.after_shader as f64 / report_frames,
                );
            }
            #[cfg(feature = "diagnostics")]
            {
                if let Some([(local, budget), (system, system_budget)]) = video_memory() {
                    let (commit, working_set) = process_memory();
                    let [views_total, views_live, views_cbv, views_placed] =
                        crate::descriptor::views_kept();
                    tracing::info!(
                        "video memory: {local:.0} MB of a {budget:.0} MB budget on the card, \
                         {system:.0} MB of {system_budget:.0} MB in system memory; process commit {:.0} MB, \
                         working set {:.0} MB; Rust heap {:.0} MB; placed textures made {:.0} MB; \
                         views {views_live}/{views_total} (cbv {views_cbv}, placed {views_placed}); \
                         list upload memory {} blocks {:.0} MB",
                        commit as f64 / 1e6,
                        working_set as f64 / 1e6,
                        crate::copystat::HEAP_BYTES.load(Ordering::Relaxed) as f64 / 1e6,
                        crate::resource::PLACED_BYTES.load(Ordering::Relaxed) as f64 / 1e6,
                        crate::list::UPLOADS[0].load(Ordering::Relaxed),
                        crate::list::UPLOADS[1].load(Ordering::Relaxed) as f64 / 1e6,
                    );
                }
                crate::shadow::log_held();
                let [gpu, title] =
                    crate::resource::texture_census().map(|r| r.map(|b| b as f64 / 1e6));
                tracing::info!(
                    "host texture MB (used by lists, viewed by heap slots only, neither): GPU-written {:.0} {:.0} {:.0}, \
                     from title memory {:.0} {:.0} {:.0}",
                    gpu[0],
                    gpu[1],
                    gpu[2],
                    title[0],
                    title[1],
                    title[2]
                );
                let (unreached, top, viewed, all, never) = crate::resource::reach_census();
                tracing::info!(
                    "host textures from title memory by the mips shader views reach: {all} textures, {viewed} reached \
                     by a shader view, {top} of them with their most detailed mip unreached; {:.0} MB in mips no view \
                     reaches; {:.0} MB in textures no shader view reached",
                    unreached as f64 / 1e6,
                    never as f64 / 1e6,
                );
                // The memory minute reads the totals; this line logs what
                // changed since the last report, as before.
                let [given, given_bytes, remade, soon] = crate::resource::evictions_reported();
                tracing::info!(
                    "host textures given up: {given} ({:.0} MB); made again after being given up: {remade}, {soon} of them within {} frames",
                    given_bytes as f64 / 1e6,
                    crate::resource::SOON_FRAMES,
                );
                // Window caption updates leave the report counters intact.
                crate::frame::log();
                log_gpu_times(report_frames);
                log_gpu_walls(report_frames);
                crate::copystat::log(report_frames);
                crate::bindless::log(report_frames);
                crate::heap_worker::log(report_frames);
                crate::shadow::log_views(report_frames);
                crate::shadow::log_lookups(report_frames);
                let [n, bytes] =
                    [0, 1].map(|i| crate::list::READ_BACKS[i].swap(0, Ordering::Relaxed));
                if n > 0 {
                    tracing::info!(
                        "texture read backs: {:.1}/frame, {:.1} KB/frame",
                        n as f64 / report_frames,
                        bytes as f64 / report_frames / 1e3
                    );
                }
                let [n, bytes, own] =
                    [0, 1, 2].map(|i| crate::list::FOOTPRINT_UPLOADS[i].swap(0, Ordering::Relaxed));
                if n > 0 {
                    tracing::info!(
                        "buffer to texture copies: {:.1}/frame, {:.1} KB/frame, {:.1}/frame in a buffer of their own",
                        n as f64 / report_frames,
                        bytes as f64 / report_frames / 1e3,
                        own as f64 / report_frames
                    );
                }
                #[cfg(feature = "diagnostics")]
                {
                    let (lists, bytes) = crate::list::spare_scratch();
                    let shed = crate::list::SPARE_SHED.swap(0, Ordering::Relaxed);
                    tracing::info!(
                        "spare host lists: {lists}, keeping {:.1} MB of scratch; {:.1} MB given up since the last line",
                        bytes as f64 / 1e6,
                        shed as f64 / 1e6
                    );
                }
            }
            // By why, with `MANGROVE_DROP_WHY=1` (`crate::pipeline::drop_why`).
            #[cfg(windows)]
            for (why, n) in crate::pipeline::take_drops().iter().take(40) {
                tracing::info!(
                    "dropped {:.1}/frame without a host pipeline: {why}",
                    *n as f64 / report_frames
                );
            }
        }
        let FrameRates {
            fps,
            ms,
            draws,
            shown_fps,
            ..
        } = caption_rates;
        let rates = crate::caption::Rates {
            fps,
            ms,
            draws,
            shown_fps,
        };
        // With the loading status on, its timer shows the frame rate
        // (`crate::caption::start`).
        if crate::caption::publish(rates) {
            return;
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(caption) = &self.caption else { return };
        let text = crate::caption::world_text(&rates, crate::caption::Switches::get().fg_fps);
        let mut text: Vec<u16> = crate::caption::with_stats(caption, &text);
        text.push(0);
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("mangrove-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on), with `overlay` (a
    /// texture and its host state, which it keeps) blended over it when
    /// `MANGROVE_PRESENT_COMPOSITE=1`. `None` if nothing was shown; else, in
    /// diagnostics builds, whether the frame was black.
    pub(crate) fn present(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
    ) -> Option<bool> {
        self.present_with_framegen(
            texture,
            state,
            overlay,
            frame,
            crate::external::take_latest_framegen_snapshot(),
            None,
        )
    }

    pub(crate) fn present_with_framegen(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
        fg_snap: Option<crate::external::FrameGenSnapshot>,
        sdr_alternate: Option<usize>,
    ) -> Option<bool> {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(picture_format) = swap_format(desc.Format) else {
            tracing::warn!(format = desc.Format.0, "cannot present this format");
            return None;
        };
        let test_pattern = present_test_pattern();
        // The overlay with its view format, when it is to be blended in.
        let overlay = (!test_pattern)
            .then_some(overlay)
            .flatten()
            .filter(|_| crate::composite::wanted())
            .and_then(|(o, s)| {
                // SAFETY: a live resource.
                let f = swap_format(unsafe { o.GetDesc() }.Format)?;
                Some((o, s, f))
            });
        let native = (desc.Width as u32, desc.Height);
        let can_sample = desc.SampleDesc.Count == 1
            && desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE == D3D12_RESOURCE_FLAG_NONE
            && (desc.Format == picture_format
                || crate::resource::family(desc.Format.0 as u32) == desc.Format.0 as u32);
        let mut presentation = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let Presentation { presenter, retry } = &mut *presentation;
        // A swap chain presents on the queue it was made with. Once that
        // queue stopped running work and was replaced ([`Host::lost`]), the
        // chain goes first (a window takes one at a time), and a new one is
        // made for the same window on the new queue.
        let queue = self.queue();
        let mut shown = None;
        if presenter.as_ref().is_some_and(|p| p.queue != queue) {
            shown = presenter.take().map(|p| p.hwnd);
        }
        if presenter.is_none() {
            *presenter = match retry.attempt(Instant::now(), || {
                self.presenter(&queue, shown, native.0, native.1, picture_format)
            })? {
                Ok(p) => Some(p),
                Err((step, e)) => {
                    tracing::warn!(error = %e, step, width = native.0, height = native.1, format = picture_format.0, "no swap chain");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        let target = client_size(p.hwnd).unwrap_or(native);
        let size = crate::composite::output_size_for_target(native, target);
        // The grade works on what a UNORM view reads (`swap_format`).
        let grade =
            crate::composite::grade().filter(|_| crate::composite::gradable(picture_format));
        let use_pass =
            !test_pattern && can_sample && (overlay.is_some() || size != native || grade.is_some());
        let (width, height) = if use_pass { size } else { native };
        let format = if use_pass {
            crate::composite::result_format(picture_format)
        } else {
            picture_format
        };
        // The presentation pass and the texture it writes, made on first use.
        let mut blended = None;
        if use_pass {
            if p.compositor.is_none() {
                p.compositor = Some(crate::composite::Compositor::new(&self.device).map_err(|e| {
                    tracing::warn!(error = %e, "the presentation compositor could not be created");
                }));
            }
            if let Some(Ok(compositor)) = &p.compositor {
                let current = p.blended.as_ref().is_some_and(|t| {
                    // SAFETY: a live resource.
                    let d = unsafe { t.GetDesc() };
                    (d.Width, d.Height, d.Format) == (u64::from(width), height, format)
                });
                if !current {
                    p.blended = crate::composite::result_texture(
                        &self.device,
                        u64::from(width),
                        height,
                        format,
                    )
                    .ok();
                }
                if let Some(result) = &p.blended {
                    blended = Some(crate::composite::PresentPass {
                        compositor,
                        target: result.clone(),
                        format,
                        overlay,
                        grade,
                    });
                }
            }
        }
        // If the pass or its output is unavailable, the back buffer must
        // match the original texture before the direct CopyResource below.
        let (width, height, format) = if blended.is_some() {
            (width, height, format)
        } else {
            (native.0, native.1, picture_format)
        };
        // What is presented, whenever it changes: the title's texture in its
        // host format, and the swap chain format it is copied into.
        /// Width, height and format.
        type Shape = (u32, u32, i32);
        static SHOWN: Mutex<Option<(Shape, Shape)>> = Mutex::new(None);
        let shown = Some((
            (native.0, native.1, desc.Format.0),
            (width, height, format.0),
        ));
        let mut last = SHOWN.lock().unwrap_or_else(|e| e.into_inner());
        if *last != shown {
            *last = shown;
            tracing::info!(
                frame,
                width = desc.Width,
                height = desc.Height,
                texture_format = desc.Format.0,
                flags = desc.Flags.0,
                swap_format = format.0,
                output_width = width,
                output_height = height,
                test_pattern,
                "presenting a title texture"
            );
        }
        drop(last);
        // This also covers a swap chain created at the capped size when the
        // blend pass later cannot be built: width, height and format were reset
        // to the title texture's own above, so the buffers are resized to match
        // before the direct copy.
        if (p.width, p.height, p.format) != (width, height, format) {
            let resized = retry.attempt(Instant::now(), || {
                // SAFETY: no back buffer is held; every submission was waited for.
                unsafe {
                    p.swap_chain.ResizeBuffers(
                        swap_buffers(),
                        width,
                        height,
                        format,
                        DXGI_SWAP_CHAIN_FLAG(0),
                    )
                }
            })?;
            match resized {
                Ok(()) => (p.width, p.height, p.format) = (width, height, format),
                Err(e) => {
                    tracing::warn!(error = %e, width, height, format = format.0, "swap chain not resized");
                    return None;
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state as i32);
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            p.copy.reset();
            let list = &p.copy.list;
            if test_pattern {
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
                let rtv = self.rtv(&back, None);
                list.ClearRenderTargetView(rtv, &[1.0, 0.0, 1.0, 1.0], None);
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_PRESENT,
                )]);
                p.copy.close();
                self.execute(&[&p.copy]);
                let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
                p.meter.frame(p.hwnd);
                return Some(false);
            }
            const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
            const COPY: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;
            const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            let prepare_source = |commands: &HostList, picture: &ID3D12Resource, before, after| {
                crate::composite::prepare_present_source(
                    &self.device,
                    commands,
                    (picture, picture_format, before),
                    after,
                    blended.as_ref(),
                )
            };
            let mut real_before = state;
            let mut mark_fg_present = false;
            let fg_source_compatible =
                can_sample && desc.MipLevels == 1 && desc.DepthOrArraySize == 1;
            if crate::external::mvfg_enabled() && fg_source_compatible {
                if p.mvfg.is_none()
                    && let Some(mt) = crate::external::metal_texture(texture)
                {
                    p.mvfg = Some(crate::mvfg::MvfgPresenter::new(mt.device).map_err(|why| {
                        tracing::warn!(%why, "MVFG disabled for this presenter");
                    }));
                }
                if p.copy_real.is_none()
                    && p.mvfg.as_ref().is_some_and(Result::is_ok)
                    && let Ok(list_real) = self.new_list()
                {
                    list_real.close();
                    p.copy_real = Some(list_real);
                }
                let viewport = crate::framegen::Viewport {
                    picture: (native.0, native.1, desc.Format.0, picture_format),
                    canvas: (width, height, format),
                    render: fg_snap.as_ref().map(|snap| snap.render),
                    sdr_alternate,
                };
                if let Some(Ok(mv)) = &mut p.mvfg
                    && let Some((prev_pic, gen_out)) = mv.ensure_surfaces(&self.device, viewport)
                {
                    let snap = fg_snap;
                    let can_gen = mv.has_prev()
                        && snap.as_ref().is_some_and(|s| !s.reset)
                        && p.copy_real.is_some();
                    if can_gen && let (Some(snap), Some(copy_real)) = (snap, &mut p.copy_real) {
                        if state != READ {
                            list.ResourceBarrier(&[transition(texture, state, READ)]);
                        }
                        list.ResourceBarrier(&[transition(
                            &prev_pic,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            READ,
                        )]);
                        let recorded = mv.record_generate(list, texture, &prev_pic, &gen_out, snap);
                        list.ResourceBarrier(&[transition(
                            &prev_pic,
                            READ,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        if state != READ {
                            list.ResourceBarrier(&[transition(texture, READ, state)]);
                        }
                        if recorded {
                            // Every generated picture on its own back buffer
                            // (the swap chain's index only moves at a
                            // `Present`), all copied on the one list.
                            let count_gen = gen_out.len();
                            let buffer_count = p.swap_chain.GetDesc().map_or(0, |d| d.BufferCount);
                            let mut backs = Vec::with_capacity(count_gen);
                            for k in 0..count_gen {
                                let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(
                                    (index + k as u32) % buffer_count.max(1),
                                ) else {
                                    mv.reset_pacing();
                                    return None;
                                };
                                backs.push(back);
                            }
                            for (k, back) in backs.iter().enumerate() {
                                let (generated, generated_after) =
                                    prepare_source(&p.copy, &gen_out[k], UAV, UAV);
                                list.ResourceBarrier(&[transition(
                                    back,
                                    D3D12_RESOURCE_STATE_PRESENT,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                )]);
                                list.CopyResource(back, &generated);
                                list.ResourceBarrier(&[
                                    transition(
                                        back,
                                        D3D12_RESOURCE_STATE_COPY_DEST,
                                        D3D12_RESOURCE_STATE_PRESENT,
                                    ),
                                    transition(&generated, COPY, generated_after),
                                ]);
                            }
                            p.copy.close();
                            if async_submit_enabled() || flight1_enabled() {
                                self.execute_sync(&[&p.copy], &[]);
                            } else {
                                self.execute(&[&p.copy]);
                            }
                            mv.note_frame_ready();
                            // Show the first generated picture on the next
                            // vsync with no minimum-duration delay after the
                            // previous real frame (as the interpolator's),
                            // each picture beyond it paced evenly.
                            for k in 0..count_gen {
                                let pace = if k == 0 { 0.0 } else { mv.picture_pace_secs() };
                                crate::external::present_pace(&p.swap_chain, pace);
                                let _ = p.swap_chain.Present(u32::from(k == 0), DXGI_PRESENT(0));
                                crate::external::note_framegen_presented(true);
                            }

                            // Pass 2: real frame on the next back buffer + update prev_pic.
                            let index2 = p.swap_chain.GetCurrentBackBufferIndex();
                            let Ok(back2) = p.swap_chain.GetBuffer::<ID3D12Resource>(index2) else {
                                mv.reset_pacing();
                                return None;
                            };
                            copy_real.reset();
                            let list2 = &copy_real.list;
                            if state != COPY {
                                list2.ResourceBarrier(&[transition(texture, state, COPY)]);
                            }
                            list2.CopyResource(&prev_pic, texture);
                            // The generated list completed before this compositor heap is reused.
                            let (source, after) = prepare_source(copy_real, texture, COPY, state);
                            list2.ResourceBarrier(&[transition(
                                &back2,
                                D3D12_RESOURCE_STATE_PRESENT,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                            )]);
                            list2.CopyResource(&back2, &source);
                            #[cfg(feature = "diagnostics")]
                            let capture = crate::capture::wanted(frame)
                                .then(|| {
                                    crate::capture::read_back(&self.device, copy_real, &source)
                                })
                                .flatten();
                            #[cfg(feature = "diagnostics")]
                            let probe = crate::capture::probe(&self.device, copy_real, &source);
                            #[cfg(not(feature = "diagnostics"))]
                            let _ = frame;
                            list2.ResourceBarrier(&[
                                transition(&source, COPY, after),
                                transition(
                                    &back2,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_PRESENT,
                                ),
                            ]);
                            copy_real.close();
                            if async_submit_enabled() || flight1_enabled() {
                                self.execute_sync(&[copy_real], &[]);
                            } else {
                                self.execute(&[copy_real]);
                            }
                            #[cfg(feature = "diagnostics")]
                            if let Some((buffer, footprint)) = capture {
                                crate::capture::save_read_back(frame, &buffer, &footprint);
                            }
                            let pace = mv.picture_pace_secs();
                            crate::external::present_pace(&p.swap_chain, pace);
                            let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
                            mv.mark_real_presented();
                            crate::external::note_framegen_presented(false);
                            p.meter.frame(p.hwnd);
                            #[cfg(feature = "diagnostics")]
                            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
                            #[cfg(not(feature = "diagnostics"))]
                            return Some(false);
                        }
                    }
                    // No generated frames this turn (first frame, reset, or no upscaler snapshot):
                    // Seed history from the active picture before scaling or blending the UI.
                    if state != COPY {
                        list.ResourceBarrier(&[transition(texture, state, COPY)]);
                    }
                    list.CopyResource(&prev_pic, texture);
                    real_before = COPY;
                    crate::external::present_pace(&p.swap_chain, 0.0);
                    mv.reset_pacing();
                    mark_fg_present = true;
                    crate::external::note_framegen_presented(false);
                }
            } else if crate::external::framegen_enabled() && fg_source_compatible {
                if p.framegen.is_none()
                    && let Some(mt) = crate::external::metal_texture(texture)
                {
                    p.framegen = Some(crate::framegen::FrameGenPresenter::new(mt.device).map_err(
                        |why| {
                            tracing::warn!(%why, "FrameGen disabled for this presenter");
                        },
                    ));
                }
                if p.copy_real.is_none()
                    && p.framegen.as_ref().is_some_and(Result::is_ok)
                    && let Ok(list_real) = self.new_list()
                {
                    list_real.close();
                    p.copy_real = Some(list_real);
                }
                let viewport = crate::framegen::Viewport {
                    picture: (native.0, native.1, desc.Format.0, picture_format),
                    canvas: (width, height, format),
                    render: fg_snap.as_ref().map(|snap| snap.render),
                    sdr_alternate,
                };
                if let Some(Ok(fg)) = &mut p.framegen
                    && let Some((prev_pic, interp_out)) = fg.ensure_surfaces(&self.device, viewport)
                {
                    let snap = fg_snap;
                    let can_interp = fg.has_prev()
                        && snap.as_ref().is_some_and(|s| !s.reset)
                        && p.copy_real.is_some();
                    if can_interp && let (Some(snap), Some(copy_real)) = (snap, &mut p.copy_real) {
                        if state != READ {
                            list.ResourceBarrier(&[transition(texture, state, READ)]);
                        }
                        list.ResourceBarrier(&[transition(
                            &prev_pic,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            READ,
                        )]);
                        let recorded =
                            fg.record_interpolate(list, texture, &prev_pic, &interp_out, snap);
                        list.ResourceBarrier(&[transition(
                            &prev_pic,
                            READ,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        if state != READ {
                            list.ResourceBarrier(&[transition(texture, READ, state)]);
                        }
                        if recorded {
                            let (generated, generated_after) =
                                prepare_source(&p.copy, &interp_out, UAV, UAV);
                            list.ResourceBarrier(&[transition(
                                &back,
                                D3D12_RESOURCE_STATE_PRESENT,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                            )]);
                            list.CopyResource(&back, &generated);
                            list.ResourceBarrier(&[
                                transition(
                                    &back,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_PRESENT,
                                ),
                                transition(&generated, COPY, generated_after),
                            ]);
                            p.copy.close();
                            if async_submit_enabled() || flight1_enabled() {
                                self.execute_sync(&[&p.copy], &[]);
                            } else {
                                self.execute(&[&p.copy]);
                            }
                            fg.note_frame_ready();
                            // Show the interpolated picture on the next vsync
                            // with no minimum-duration delay after the previous
                            // real frame (interval 1 keeps displaySyncEnabled
                            // steady without toggling layer props).
                            crate::external::present_pace(&p.swap_chain, 0.0);
                            let _ = p.swap_chain.Present(1, DXGI_PRESENT(0));
                            crate::external::note_framegen_presented(true);

                            // Pass 2: real frame on the next back buffer + update prev_pic.
                            let index2 = p.swap_chain.GetCurrentBackBufferIndex();
                            let Ok(back2) = p.swap_chain.GetBuffer::<ID3D12Resource>(index2) else {
                                fg.reset_pacing();
                                return None;
                            };
                            copy_real.reset();
                            let list2 = &copy_real.list;
                            if state != COPY {
                                list2.ResourceBarrier(&[transition(texture, state, COPY)]);
                            }
                            list2.CopyResource(&prev_pic, texture);
                            // The generated list completed before this compositor heap is reused.
                            let (source, after) = prepare_source(copy_real, texture, COPY, state);
                            list2.ResourceBarrier(&[transition(
                                &back2,
                                D3D12_RESOURCE_STATE_PRESENT,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                            )]);
                            list2.CopyResource(&back2, &source);
                            #[cfg(feature = "diagnostics")]
                            let capture = crate::capture::wanted(frame)
                                .then(|| {
                                    crate::capture::read_back(&self.device, copy_real, &source)
                                })
                                .flatten();
                            #[cfg(feature = "diagnostics")]
                            let probe = crate::capture::probe(&self.device, copy_real, &source);
                            #[cfg(not(feature = "diagnostics"))]
                            let _ = frame;
                            list2.ResourceBarrier(&[
                                transition(&source, COPY, after),
                                transition(
                                    &back2,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_PRESENT,
                                ),
                            ]);
                            copy_real.close();
                            if async_submit_enabled() || flight1_enabled() {
                                self.execute_sync(&[copy_real], &[]);
                            } else {
                                self.execute(&[copy_real]);
                            }
                            #[cfg(feature = "diagnostics")]
                            if let Some((buffer, footprint)) = capture {
                                crate::capture::save_read_back(frame, &buffer, &footprint);
                            }
                            let pace = fg.half_frame_pace_secs();
                            crate::external::present_pace(&p.swap_chain, pace);
                            let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
                            fg.mark_real_presented();
                            crate::external::note_framegen_presented(false);
                            p.meter.frame(p.hwnd);
                            #[cfg(feature = "diagnostics")]
                            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
                            #[cfg(not(feature = "diagnostics"))]
                            return Some(false);
                        }
                    }
                    // No interpolated frame this turn (first frame, reset, or no upscaler snapshot):
                    // Seed history from the active picture before scaling or blending the UI.
                    if state != COPY {
                        list.ResourceBarrier(&[transition(texture, state, COPY)]);
                    }
                    list.CopyResource(&prev_pic, texture);
                    real_before = COPY;
                    crate::external::present_pace(&p.swap_chain, 0.0);
                    fg.reset_pacing();
                    mark_fg_present = true;
                    crate::external::note_framegen_presented(false);
                }
            } else if let Some(Ok(fg)) = &mut p.framegen {
                fg.reset_pacing();
            } else if let Some(Ok(mv)) = &mut p.mvfg {
                mv.reset_pacing();
            }
            let (source, after) = prepare_source(&p.copy, texture, real_before, state);
            list.ResourceBarrier(&[transition(
                &back,
                D3D12_RESOURCE_STATE_PRESENT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list.CopyResource(&back, &source);
            #[cfg(test)]
            let present_probe = present_probe::record(self, &p.copy, &back);
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame)
                .then(|| crate::capture::read_back(&self.device, &p.copy, &source))
                .flatten();
            #[cfg(feature = "diagnostics")]
            let probe = crate::capture::probe(&self.device, &p.copy, &source);
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            list.ResourceBarrier(&[
                transition(&source, COPY, after),
                transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ),
            ]);
            p.copy.close();
            // With work queued for the submit worker, PresentX drained it just
            // before (`queue::present`): the copy goes behind the host
            // submission in flight only, ahead of what other threads queued
            // since (the next frame's, as on the console), rather than
            // draining again behind all of it.
            if async_submit_enabled() || flight1_enabled() {
                self.execute_sync(&[&p.copy], &[]);
            } else {
                self.execute(&[&p.copy]);
            }
            #[cfg(test)]
            present_probe::land(present_probe);
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            let _ = p.swap_chain.Present(0, DXGI_PRESENT(0));
            if mark_fg_present {
                if let Some(Ok(fg)) = &mut p.framegen {
                    fg.mark_real_presented();
                } else if let Some(Ok(mv)) = &mut p.mvfg {
                    mv.mark_real_presented();
                }
            }
            p.meter.frame(p.hwnd);
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// A swap chain on `queue` for `shown`, else for the title's window,
    /// else for a window of our own.
    fn presenter(
        &self,
        queue: &ID3D12CommandQueue,
        shown: Option<HWND>,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> Result<Presenter, (&'static str, windows::core::Error)> {
        let hwnd = match shown.or_else(title_window) {
            Some(hwnd) => hwnd,
            None if std::env::var("MANGROVE_WINDOW_SECONDARY").is_ok_and(|v| {
                v == "1"
                    || v.split_once(',').is_some_and(|(x, y)| {
                        x.trim().parse::<i32>().is_ok() && y.trim().parse::<i32>().is_ok()
                    })
            }) =>
            {
                return Err((
                    "secondary title window unavailable",
                    windows::core::Error::empty(),
                ));
            }
            None => window(width, height).map_err(|e| ("window", e))?,
        };
        self.presenter_for_window(queue, hwnd, width, height, format)
    }

    fn presenter_for_window(
        &self,
        queue: &ID3D12CommandQueue,
        hwnd: HWND,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> Result<Presenter, (&'static str, windows::core::Error)> {
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))
                .map_err(|e| ("DXGI factory", e))?;
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: swap_buffers(),
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                ..Default::default()
            };
            let swap_chain = factory
                .CreateSwapChainForHwnd(queue, hwnd, &desc, None, None)
                .and_then(|chain| chain.cast::<IDXGISwapChain3>())
                .map_err(|e| ("swap chain", e))?;
            let copy = self.new_list().map_err(|e| ("copy list", e))?;
            copy.close();
            tracing::info!(
                width,
                height,
                format = format.0,
                buffers = swap_buffers(),
                "presenting to a window"
            );
            Ok(Presenter {
                swap_chain,
                queue: queue.clone(),
                width,
                height,
                format,
                copy,
                hwnd,
                meter: Meter::new(),
                compositor: None,
                blended: None,
                copy_real: None,
                framegen: None,
                mvfg: None,
            })
        }
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// The visible client area, which can differ from the title's render size
/// after a fullscreen transition or a user resize.
fn client_size(hwnd: HWND) -> Option<(u32, u32)> {
    let mut rect = RECT::default();
    // SAFETY: `rect` is a live output rectangle and `hwnd` is our presenter.
    unsafe { GetClientRect(hwnd, &mut rect).ok()? };
    let width = (rect.right - rect.left).max(0) as u32;
    let height = (rect.bottom - rect.top).max(0) as u32;
    (width > 0 && height > 0).then_some((width, height))
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// Diagnostics, `MANGROVE_COPIES_IN_VIDEO_MEMORY`: [`HostMemory::shared_buffer`]s
    /// (host copies of title memory among them) in video memory the CPU maps
    /// (a GPU upload heap, where the host has one), to measure how much of
    /// the GPU's time is shaders reading the copies over the bus. CPU reads
    /// of them (snapshots, copy-backs) become slow: for that measurement only.
    #[cfg(feature = "diagnostics")]
    fn copies_in_video_memory(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            if !crate::switch::on("MANGROVE_COPIES_IN_VIDEO_MEMORY") {
                return false;
            }
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: the query writes its own structure of the given size.
            let ok = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            }
            .is_ok()
                && options.GPUUploadHeapSupported.as_bool();
            tracing::warn!(
                on = ok,
                "host copies of title memory in video memory (diagnostics)"
            );
            ok
        })
    }

    /// 256-byte-aligned GPU VA of a shared zero-filled 64 KiB buffer bound
    /// in place of null, unset, or unmapped direct root CBVs and SRVs.
    pub(crate) fn zero_root_read(&self) -> Option<u64> {
        self.zero_root_read
            .get_or_init(|| {
                let bytes = (crate::watch::PAGE + 256) as u64;
                let (buffer, data) = self.shared_buffer(bytes)?;
                name(&buffer, || "null root read".into());
                // SAFETY: `data` points to `bytes` mapped bytes; `buffer` is live.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress().next_multiple_of(256)
                };
                Some((buffer, gpu))
            })
            .as_ref()
            .map(|&(_, gpu)| gpu)
    }

    /// 256-byte-aligned GPU VA of an isolated 64 KiB throwaway buffer bound
    /// in place of null, unset, or unmapped direct root UAVs so shader writes
    /// never fault or corrupt [`Host::zero_root_read`].
    pub(crate) fn sink_root_uav(&self) -> Option<u64> {
        self.sink_root_uav
            .get_or_init(|| {
                let bytes = (crate::watch::PAGE + 256) as u64;
                let (buffer, data) = self.shared_buffer(bytes)?;
                name(&buffer, || "null root uav sink".into());
                // SAFETY: `data` points to `bytes` mapped bytes; `buffer` is live.
                let gpu = unsafe {
                    std::ptr::write_bytes(data, 0, bytes as usize);
                    buffer.GetGPUVirtualAddress().next_multiple_of(256)
                };
                Some((buffer, gpu))
            })
            .as_ref()
            .map(|&(_, gpu)| gpu)
    }
}

/// Completed host submission count (`Host::execute`).
pub(super) static SUBMISSIONS_DONE: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of completed host submissions so far.
pub(crate) fn submissions_done() -> u64 {
    SUBMISSIONS_DONE.load(Ordering::Acquire)
}

/// The greatest fence landed (its submission's GPU work is done): what the
/// `MANGROVE_GPU_VIEWS_HEAD` miss readbacks wait for — a round's miss list
/// is read once the submission whose head translated it has landed
/// ([`crate::descriptor::host::HostHeap::miss_drain`]).
pub(crate) static LANDED_FENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes a submission's fence as landed ([`LANDED_FENCE`]).
pub(crate) fn note_landed(fence: u64) {
    LANDED_FENCE.fetch_max(fence, Ordering::Relaxed);
}

/// The fence of the submission being prepared — the next head translates
/// what this preparation's sync queues (`MANGROVE_GPU_VIEWS_HEAD` records
/// its miss rounds against it). Set beside every heap sync, which may run
/// on `mangrove-sync-lands` while the worker holds `submitted`.
pub(crate) static PREP_FENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Host submission count when the latest one was handed to the queue
/// (`Host::execute`, Flight-1 and the queue check): stored before its lists
/// go to the queue, under `Host::submitted`.
pub(super) static SUBMISSIONS_BEGUN: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Number of host submissions handed to the queue so far. While it is
/// ahead of [`submissions_done`], the GPU may still run the newest ones.
pub(crate) fn submissions_begun() -> u64 {
    SUBMISSIONS_BEGUN.load(Ordering::Acquire)
}

/// How many host submissions a retired GPU object or recycled command list
/// stays alive after the submission current when it was retired (`16` ~= 2
/// frames; `MANGROVE_BURY_LAG=0` drops right after the current submission).
pub(crate) fn bury_lag() -> u64 {
    #[cfg(test)]
    if let Some(lag) = TEST_BURY_LAG.with(std::cell::Cell::get) {
        return lag;
    }
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        std::env::var("MANGROVE_BURY_LAG")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    })
}

#[cfg(test)]
thread_local! {
    static TEST_BURY_LAG: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_bury_lag<R>(lag: u64, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<u64>);
    impl Drop for Guard {
        fn drop(&mut self) {
            TEST_BURY_LAG.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_BURY_LAG.with(|cell| cell.replace(Some(lag)));
    let _guard = Guard(prev);
    f()
}

struct Retired(
    #[allow(dead_code)] Box<dyn std::any::Any + Send>,
    /// What it counts in the census's queues (zeros with the census off).
    crate::mem_census::Size,
);

/// The census's size of `what` (`MANGROVE_MEM_CENSUS`; zeros while off).
fn census_sized(what: &(dyn std::any::Any + Send)) -> crate::mem_census::Size {
    if crate::mem_census::on() {
        census_size(what)
    } else {
        (0, 0)
    }
}

/// What `what` counts in the census's queues, for the types the host
/// retires and releases: (objects, of them those of a type the census does
/// not know). A retired submission batch counts as one object of an
/// unknown type: what it holds is shared with live objects. No bytes: a
/// description's size is not what an object holds (`crate::mem_census::Size`).
fn census_size(what: &(dyn std::any::Any + Send)) -> crate::mem_census::Size {
    let known = |n: usize| (n as u64, 0);
    if what.is::<ID3D12Resource>() || what.is::<ID3D12Heap>() {
        known(1)
    } else if let Some(v) = what.downcast_ref::<Vec<ID3D12Resource>>() {
        known(v.len())
    } else if let Some(v) = what.downcast_ref::<Vec<ID3D12Heap>>() {
        known(v.len())
    } else if let Some(v) = what.downcast_ref::<Vec<ArgumentChunk>>() {
        known(v.len())
    } else if let Some(v) = what.downcast_ref::<Vec<GroupChunk>>() {
        known(v.len())
    } else if let Some(v) = what.downcast_ref::<Vec<ScratchChunk>>() {
        known(v.len())
    } else if let Some(v) = what.downcast_ref::<Vec<(u64, Retired)>>() {
        retired_size(v)
    } else {
        (1, 1)
    }
}

/// What retired entries count in the census's queues.
fn retired_size(entries: &[(u64, Retired)]) -> crate::mem_census::Size {
    entries
        .iter()
        .fold((0, 0), |(n, u), (_, r)| (n + r.1.0, u + r.1.1))
}

/// An object on its way to the release thread, as the census counts it:
/// it leaves the backlog once dropped there.
struct Counted(
    Option<Box<dyn std::any::Any + Send>>,
    crate::mem_census::Size,
);

impl Drop for Counted {
    fn drop(&mut self) {
        drop(self.0.take());
        crate::mem_census::left(crate::mem_census::Queue::Release, self.1);
    }
}

/// Host GPU objects (`ID3D12Resource`, `ID3D12Heap`, submission batches) kept
/// alive across [`bury_lag`] submissions so D3DMetal/AGX never faults on
/// recently retired virtual addresses.
static RETIRED: Mutex<std::collections::VecDeque<(u64, Retired)>> =
    Mutex::new(std::collections::VecDeque::new());

/// Keeps `resource` alive until [`bury_lag`] host submissions after now.
pub(crate) fn retire(resource: ID3D12Resource) {
    retire_any(resource);
}

/// Keeps `object` alive until [`bury_lag`] host submissions after now, then
/// drops it on the background release thread.
pub(crate) fn retire_any<T: Send + 'static>(object: T) {
    let at = submissions_done();
    let object: Box<dyn std::any::Any + Send> = Box::new(object);
    let size = census_sized(&*object);
    crate::mem_census::waiting(crate::mem_census::Queue::Retired, size);
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((at, Retired(object, size)));
}

/// Releases retired objects whose [`bury_lag`] window has elapsed at
/// `done_submission`.
fn advance_retired(done_submission: u64) {
    let lag = bury_lag();
    let ready: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let n = retired
            .iter()
            .take_while(|(at, _)| at.saturating_add(lag) <= done_submission)
            .count();
        if n == 0 {
            return;
        }
        retired.drain(..n).collect()
    };
    crate::mem_census::left(crate::mem_census::Queue::Retired, retired_size(&ready));
    release_later(Box::new(ready));
}

/// Batched [`retire_any`] under one hold of the retired-resources lock.
/// Boxes the whole vector once rather than boxing each element individually.
pub(crate) fn retire_all<T: Send + 'static>(resources: Vec<T>) {
    if resources.is_empty() {
        return;
    }
    let at = submissions_done();
    // One entry for the whole vector; the census counts its elements when
    // it knows their type (resources, heaps, chunks), else the vector as one
    // object of an unknown type.
    let resources: Box<dyn std::any::Any + Send> = Box::new(resources);
    let size = census_sized(&*resources);
    crate::mem_census::waiting(crate::mem_census::Queue::Retired, size);
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((at, Retired(resources, size)));
}

/// Immediately releases all retired objects (tests).
#[cfg(test)]
pub(crate) fn release_retired() {
    let retired: Vec<(u64, Retired)> = RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .drain(..)
        .collect();
    if !retired.is_empty() {
        crate::mem_census::left(crate::mem_census::Queue::Retired, retired_size(&retired));
        release_later(Box::new(retired));
    }
}

/// Drops `what` on a thread of its own: releasing a D3D12 resource is a
/// kernel call (~5 % of a world frame on the title's submitting thread,
/// run perf1). Only for objects no GPU work in flight uses.
pub(crate) fn release_later(what: Box<dyn std::any::Any + Send>) {
    type Release = std::sync::mpsc::Sender<Box<dyn std::any::Any + Send>>;
    static RELEASE: OnceLock<Release> = OnceLock::new();
    let release = RELEASE.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Box<dyn std::any::Any + Send>>();
        // Without the thread the receiver is gone: sends fail and drop here.
        let _ = std::thread::Builder::new()
            .name("mangrove-release".into())
            .spawn(move || rx.into_iter().for_each(drop));
        tx
    });
    // The census counts it until the release thread has dropped it.
    let what: Box<dyn std::any::Any + Send> = if crate::mem_census::on() {
        let size = census_size(&*what);
        crate::mem_census::waiting(crate::mem_census::Queue::Release, size);
        Box::new(Counted(Some(what), size))
    } else {
        what
    };
    let _ = release.send(what);
}

/// Waits until the release thread has dropped what was sent to it so far
/// (tests that check what a finished submission freed: [`retire_any`]
/// drops it there, after the submission returns).
#[cfg(test)]
pub(crate) fn wait_for_releases() {
    struct Mark(std::sync::mpsc::Sender<()>);
    impl Drop for Mark {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let (tx, rx) = std::sync::mpsc::channel();
    release_later(Box::new(Mark(tx)));
    let _ = rx.recv_timeout(std::time::Duration::from_secs(10));
}

/// Diagnostics: a noted command running a shader `MANGROVE_TRACE_SHADERS`
/// names (hashes, comma-separated) is logged with what it binds: all of
/// them in listed capture frames, the first 500 elsewhere.
#[cfg(feature = "diagnostics")]
fn traced(what: &str) {
    static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if is_traced(what)
        && (crate::capture::listed(crate::queue::presented() + 1)
            || LOGGED.fetch_add(1, Ordering::Relaxed) < 500)
    {
        tracing::info!("traced command: {what}");
    }
}

/// The shader hashes `MANGROVE_TRACE_SHADERS` lists (comma-separated;
/// diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn traced_shaders() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        let v = std::env::var("MANGROVE_TRACE_SHADERS").unwrap_or_default();
        v.split(',')
            .map(str::trim)
            .filter(|h| !h.is_empty())
            .map(str::to_owned)
            .collect()
    })
}

/// Whether `what` names a shader [`traced_shaders`] lists.
#[cfg(feature = "diagnostics")]
pub(crate) fn is_traced(what: &str) -> bool {
    traced_shaders().iter().any(|h| what.contains(h.as_str()))
}

/// Diagnostics, `MANGROVE_GPU_TIMING`: every command of the list during
/// whose run (each list alone) the device was found removed.
fn removed_during(runs: &[&HostList], list: Option<usize>) -> String {
    #[cfg(feature = "diagnostics")]
    if let Some(i) = list {
        let notes = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner());
        let mut text = format!(
            "; removed while list {i} ran alone ({} commands):",
            notes.len()
        );
        for (k, (n, _)) in notes.iter().enumerate() {
            text.push_str(&format!(" [{k}] {n}"));
        }
        return text;
    }
    let _ = (runs, list);
    String::new()
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `MANGROVE_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!(
                    "; list {i} of {}, of its {}: {n}",
                    runs.len(),
                    notes.len()
                ));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
fn in_flight(
    history: &[D3D12_AUTO_BREADCRUMB_OP],
    markers: &[(u32, String)],
    done: usize,
) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done]
        .iter()
        .rposition(barrier)
        .map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    for i in from..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    #[cfg(test)]
    tests::ISSUED.with(|l| {
        l.borrow_mut()
            .push((resource.as_raw() as usize, before.0 as u32, after.0 as u32))
    });
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A barrier that waits for every unordered-access write so far.
pub(crate) fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

/// Records a single Enhanced `D3D12_GLOBAL_BARRIER` on `cmd7`.
///
/// D3DMetal `MPL` does not track buffers bound via root descriptors
/// (`SetComputeRootShaderResourceView`/`SetComputeRootUnorderedAccessView`) or
/// bindless heaps in per-`MTLBuffer` barrier maps; a global barrier routes
/// straight to `MPLCommandList::GlobalBarrierImpl(beforeStage, afterStage)` and
/// honors exact `MPLStage` masks.
pub(crate) unsafe fn global_barrier(
    cmd7: &ID3D12GraphicsCommandList7,
    sync_before: D3D12_BARRIER_SYNC,
    sync_after: D3D12_BARRIER_SYNC,
    access_before: D3D12_BARRIER_ACCESS,
    access_after: D3D12_BARRIER_ACCESS,
) {
    #[cfg(test)]
    tests::GLOBAL_ISSUED.with(|l| l.borrow_mut().push((sync_before.0, sync_after.0)));
    let barrier = D3D12_GLOBAL_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
    };
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 {
            pGlobalBarriers: &barrier,
        },
    };
    // SAFETY: caller guarantees `cmd7` is an open command list; `barrier` lives
    // across the synchronous `Barrier` call.
    unsafe {
        cmd7.Barrier(&[group]);
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("mangrove-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("Mangrove");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("Mangrove"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod batch {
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
            if !crate::watch::aliased(p, 2 * PAGE)
                && crate::shadow::over(p, p + 2 * PAGE).len() == 1
            {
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
}

#[cfg(test)]
mod withholding {
    use crate::backend::HostGpu;

    /// A list in which a program using title memory missed memory: what
    /// that program wrote is withheld from title memory and leaves the
    /// copies at once; what an ordinary program wrote in the same list goes
    /// back and stays in its copy (run light13: the imposter transforms in
    /// the BVH builder's list); an ordinary range overlapping a withheld one
    /// is withheld with it, since its copy-back would take the other's bytes
    /// along.
    #[test]
    fn only_programs_using_title_memory_are_withheld() {
        use crate::watch::PAGE;
        let Some(host) = super::host() else {
            return; // no host GPU here
        };
        let pools = [crate::watch::tests::pool(1), crate::watch::tests::pool(1)];
        for &p in &pools {
            // SAFETY: our pool, not guarded yet.
            unsafe { ((p + 16) as *mut u8).write_volatile(0x11) };
            crate::shadow::register(p, p as u64, PAGE as u64);
        }
        let copies: Vec<_> = pools
            .iter()
            .map(|&p| crate::shadow::find(p as u64, PAGE as u64).unwrap())
            .collect();
        let list = host.new_list().unwrap();
        // (copy, start, bytes, the writer uses title memory, byte written at +0 and +16)
        let writes = [
            (0, 0, 32, false, 0x22),
            (1, 16, 16, true, 0x33),
            (1, 0, 32, false, 0x44),
        ];
        for &(k, at, len, memory, value) in &writes {
            let _writer = list.writer_uses_memory(memory);
            let (copy, address) = (copies[k].clone(), (pools[k] + at) as u64);
            copy.refresh(&list, address, len);
            copy.gpu_writes(&list, address, len, false);
            // The shader's write, after the step that keeps the range's bytes.
            list.defer_host(move || copy.write_host(address, &[value]));
        }
        list.defer_missed(|| true);
        list.close();
        host.execute(&[&list]);
        // SAFETY: bytes of our pools.
        let title = |k: usize, at: usize| unsafe { ((pools[k] + at) as *const u8).read_volatile() };
        let copy = |k: usize, at: usize| {
            copies[k].update(pools[k], PAGE);
            copies[k].read_host((pools[k] + at) as u64, 1)[0] & 0xff
        };
        assert_eq!(
            (title(0, 0), copy(0, 0)),
            (0x22, 0x22),
            "an ordinary program's write goes back and stays"
        );
        assert_eq!(
            (title(1, 16), copy(1, 16)),
            (0x11, 0x11),
            "withheld, then dropped from the copy"
        );
        assert_eq!(
            (title(1, 0), copy(1, 0)),
            (0, 0),
            "overlapping a withheld range: withheld with it"
        );
        for (&p, copy) in pools.iter().zip(copies) {
            crate::shadow::unregister(p, p as u64);
            drop(copy);
            crate::watch::tests::free(p);
        }
    }

    /// `Batch` deduplicates repeat `Step::Heap` and `Step::Memory` walks across
    /// lists in a submission while nothing changed, and re-runs them after
    /// `title_written`, a non-aliased `Step::Copy` (`title_copied`), or a
    /// hull/shadow generation change.
    #[test]
    fn batch_deduplicates_heap_and_memory_steps_until_title_write_or_copy() {
        let Some(host) = super::host() else {
            return;
        };
        let p_src = crate::watch::tests::pool(1);
        let p_dst = crate::watch::tests::pool(1);
        let page = crate::watch::PAGE;

        // Unit check on Batch::need_heap / need_memory / title_written / title_copied / Drop pool.
        let viewed = std::sync::Arc::new(crate::bindless::Viewed::default());
        let mut batch = super::Batch::default();
        assert!(batch.need_heap(&viewed));
        assert!(
            !batch.need_heap(&viewed),
            "repeat heap in same batch skipped"
        );
        assert!(batch.need_memory(0x1000));
        assert!(!batch.need_memory(0x1000), "repeat memory heap skipped");
        batch.title_written();
        assert!(batch.need_heap(&viewed), "re-checked after title_written");
        assert!(batch.need_memory(0x1000), "re-checked after title_written");
        assert!(!batch.need_heap(&viewed));
        assert!(!batch.need_memory(0x1000));
        // Non-aliased title_copied must also clear heaps_seen and memories_seen.
        assert!(!crate::watch::aliased(p_dst, 64));
        batch.title_copied(p_dst, 64);
        assert!(
            batch.need_heap(&viewed),
            "re-checked after non-aliased title_copied"
        );
        assert!(
            batch.need_memory(0x1000),
            "re-checked after non-aliased title_copied"
        );
        // Recycled batch buffers must start with empty seen lists.
        drop(batch);
        let mut recycled = super::Batch::take();
        assert!(recycled.need_heap(&viewed));
        assert!(recycled.need_memory(0x1000));
        drop(recycled);

        // End-to-end check: list 0 has Step::Heap then non-aliased Step::Copy into p_dst;
        // list 1 has Step::Heap and must re-check the heap and pick up the post-Copy bytes.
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
        let buf_desc: [u32; 14] = [1, 0, 0, 0, page as u32, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let res_iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut buf_obj = null;
        assert_eq!(
            crate::resource::create_at_address(
                null,
                p_dst as u64,
                buf_desc.as_ptr().cast(),
                0,
                std::ptr::null(),
                &res_iid,
                &mut buf_obj
            ),
            0
        );
        let srv: [u32; 10] = [39, 1, 0x1688, 0, 0, 0, 16, 0, 1, 0];
        crate::descriptor::create_srv(null, buf_obj, &srv, title_heap.start);
        let heap_host = title_heap.host().expect("host view heap");
        let _ = heap_host.mirror(0, title_heap.start, false);
        let dst_copy = crate::shadow::find(p_dst as u64, page as u64).expect("host copy of p_dst");

        // SAFETY: our pool allocations.
        unsafe {
            (p_src as *mut u32).write_volatile(0xCAFE_BABE);
            (p_dst as *mut u32).write_volatile(0x1111_2222);
        }
        let l0 = host.new_list().unwrap();
        let l1 = host.new_list().unwrap();
        l0.defer_heap(&heap_host.viewed);
        l0.defer_copy(p_dst as *mut u8, p_src as *const u8, 16);
        l1.defer_heap(&heap_host.viewed);
        l0.close();
        l1.close();
        host.execute(&[&l0, &l1]);
        assert_eq!(
            dst_copy.read_host(p_dst as u64, 1)[0],
            0xCAFE_BABE,
            "second list's Step::Heap refreshes bytes written by first list's non-aliased Step::Copy"
        );

        drop(dst_copy);
        crate::object::release_ref(buf_obj);
        crate::object::release_ref(heap);
        crate::watch::tests::free(p_src);
        crate::watch::tests::free(p_dst);
    }
}

#[cfg(test)]
mod heap_events {
    use super::{WidenedEvent, last_heap_events};
    use crate::bindless::Viewed;
    use std::sync::Arc;

    /// A sync expands a heap at its last event only: a later write of the
    /// same heap overrides its earlier ones.
    #[test]
    fn a_heap_is_expanded_at_its_last_event() {
        let (a, b) = (Arc::new(Viewed::default()), Arc::new(Viewed::default()));
        let events = [
            WidenedEvent::Heap(a.clone()),
            WidenedEvent::Heap(b.clone()),
            WidenedEvent::Heap(a.clone()),
        ];
        let last = last_heap_events(&events);
        assert_eq!(last.len(), 2);
        assert_eq!(last.get(&(Arc::as_ptr(&a) as usize)), Some(&2));
        assert_eq!(last.get(&(Arc::as_ptr(&b) as usize)), Some(&1));
    }
}

#[cfg(test)]
mod marks {
    use super::LOST;
    use crate::backend::{HostGpu, HostMemory};
    use std::sync::atomic::Ordering;
    use windows::Win32::Graphics::Direct3D::*;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::s;

    /// A submission that ran shows its number where the CPU reads it, so
    /// that one the host GPU drops can be told apart (#50).
    #[test]
    fn a_submission_that_ran_shows_its_number() {
        let Some(host) = super::host() else {
            return; // no host GPU here
        };
        // Synchronous and without prep-ahead, not while another test runs
        // them: with MANGROVE_PREP_AHEAD even submissions are marked by the
        // second mark list, not by `host.mark()`.
        let _mode = super::flight::ModeGuard::new(false, false);
        let mark = host.mark().expect("the mark list");
        let list = host.new_list().unwrap();
        list.close();
        host.execute(&[&list]);
        // Under the lock the last submission is the last one marked,
        // whatever other tests submitted meanwhile.
        let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // A flight another test left in the air has marked its number before
        // it ran: land it first.
        host.finish_flight_locked(&mut submitted, None, None);
        assert!(
            mark.saw(*submitted),
            "the mark shows submission {}",
            *submitted
        );
    }

    /// Work goes on, on the same fence, once a new queue replaces the
    /// first, and a queue that runs work passes the check.
    #[test]
    fn work_goes_on_on_a_new_queue() {
        let Some(host) = super::host() else {
            return; // no host GPU here
        };
        // Synchronous, and not while another test runs Flight-1: there the
        // submission below returned before it ran, and the check after it
        // failed now and then in the full suite.
        let _mode = super::flight::ModeGuard::new(false, false);
        let mark = host.mark().expect("the mark list");
        let old = host.queue();
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            assert!(host.runs(&mut submitted, mark), "the queue runs work");
            host.replace_queue().unwrap();
            assert!(host.runs(&mut submitted, mark), "the new queue runs work");
        }
        assert!(host.queue() != old, "a new queue");
        let list = host.new_list().unwrap();
        list.close();
        host.execute(&[&list]);
        let submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        assert!(mark.saw(*submitted), "a submission after the change ran");
    }

    /// A draw over a `width` x `height` target whose pixels each loop `n`
    /// times, then write `tag` into their own word of a buffer the CPU reads.
    struct Spin {
        root: ID3D12RootSignature,
        pso: ID3D12PipelineState,
        _target: ID3D12Resource,
        _rtvs: ID3D12DescriptorHeap,
        rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
        buffer: ID3D12Resource,
        words: *const u32,
        width: u32,
        height: u32,
    }

    const SPIN: &str = r#"
RWByteAddressBuffer o : register(u1);
cbuffer c : register(b0) { uint n; uint tag; uint width; }
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
float4 ps(float4 pos : SV_Position) : SV_Target {
    uint id = (uint)pos.y * width + (uint)pos.x;
    uint a = id;
    for (uint i = 0; i < n; i++) { a = a * 1664525u + 1013904223u; }
    o.Store(id * 8 + 4, a);
    o.Store(id * 8, tag);
    return float4(a & 1, 0, 0, 1);
}
"#;

    impl Spin {
        fn new(host: &super::Host, width: u32, height: u32) -> Spin {
            use crate::compute::Param;
            use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
            let blob = |entry: windows::core::PCSTR, target: windows::core::PCSTR| {
                let mut code: Option<ID3DBlob> = None;
                // SAFETY: the source and names outlive the call.
                unsafe {
                    D3DCompile(
                        SPIN.as_ptr().cast(),
                        SPIN.len(),
                        s!("spin"),
                        None,
                        None,
                        entry,
                        target,
                        0,
                        0,
                        &mut code,
                        None,
                    )
                }
                .unwrap();
                code.unwrap()
            };
            let (vs, ps) = (blob(s!("vs"), s!("vs_5_1")), blob(s!("ps"), s!("ps_5_1")));
            // SAFETY: the blobs' own bytes.
            let bytes = |b: &ID3DBlob| unsafe {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: b.GetBufferPointer(),
                    BytecodeLength: b.GetBufferSize(),
                }
            };
            let device = &host.device;
            let root = crate::compute::root_signature(
                device,
                &[
                    Param::Uav { register: 1 },
                    Param::Constants {
                        register: 0,
                        count: 3,
                    },
                ],
            )
            .unwrap();
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                // SAFETY: borrowed for the call.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                VS: bytes(&vs),
                PS: bytes(&ps),
                SampleMask: u32::MAX,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xf;
            desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            // SAFETY: plain object creation with valid descriptions.
            unsafe {
                let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc).unwrap();
                let texture = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(width),
                    Height: height,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                };
                let mut target: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &texture,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        None,
                        &mut target,
                    )
                    .unwrap();
                let target = target.unwrap();
                let rtvs: ID3D12DescriptorHeap = device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                        NumDescriptors: 1,
                        ..Default::default()
                    })
                    .unwrap();
                let rtv = rtvs.GetCPUDescriptorHandleForHeapStart();
                device.CreateRenderTargetView(&target, None, rtv);
                let words = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(width * height) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..Default::default()
                };
                let mut buffer: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_CUSTOM,
                            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &words,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
                let buffer = buffer.unwrap();
                let mut at = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut at)).unwrap();
                Spin {
                    root,
                    pso,
                    _target: target,
                    _rtvs: rtvs,
                    rtv,
                    buffer,
                    words: at.cast_const().cast(),
                    width,
                    height,
                }
            }
        }

        /// Draws; how long the submission took (ms) and how many pixels
        /// wrote `tag`.
        fn draw(&self, host: &super::Host, n: u32, tag: u32) -> (f64, usize) {
            let list = host.new_list().unwrap();
            let l = &list.list;
            // SAFETY: an open list; our pipeline, buffer and target.
            unsafe {
                l.SetPipelineState(&self.pso);
                l.SetGraphicsRootSignature(&self.root);
                l.SetGraphicsRootUnorderedAccessView(0, self.buffer.GetGPUVirtualAddress());
                l.SetGraphicsRoot32BitConstants(1, 3, [n, tag, self.width].as_ptr().cast(), 0);
                l.OMSetRenderTargets(1, Some(&self.rtv), false, None);
                l.RSSetViewports(&[D3D12_VIEWPORT {
                    Width: self.width as f32,
                    Height: self.height as f32,
                    MaxDepth: 1.0,
                    ..Default::default()
                }]);
                l.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                    left: 0,
                    top: 0,
                    right: self.width as i32,
                    bottom: self.height as i32,
                }]);
                l.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                l.DrawInstanced(3, 1, 0, 0);
            }
            list.close();
            let started = std::time::Instant::now();
            host.execute(&[&list]);
            let ms = started.elapsed().as_secs_f64() * 1e3;
            let pixels = (self.width * self.height) as usize;
            // SAFETY: our mapped buffer of 2 words per pixel.
            let ran = (0..pixels)
                .filter(|&i| unsafe { self.words.add(2 * i).read_volatile() } == tag)
                .count();
            (ms, ran)
        }
    }

    /// Under D3DMetal, macOS ends a draw whose every pixel runs long about
    /// 50 ms in, and after some of those the queue ignores all later work
    /// while its fence still completes (#50). The ended
    /// submissions are seen, a new queue replaces the one that stopped, and
    /// a draw after that runs whole. Wine on macOS only, and ignored:
    /// elsewhere these draws would run for seconds or reset the GPU.
    #[test]
    #[ignore]
    fn work_goes_on_after_macos_stops_the_queue() {
        if !crate::under_wine() {
            return;
        }
        let Some(host) = super::host() else {
            return; // no host GPU here
        };
        let (width, height) = (512, 256);
        let pixels = (width * height) as usize;
        let spin = Spin::new(host, width, height);
        let mut tag = 1;
        // A first draw, not timed: on an M1 Max (macOS 15) the first draw
        // took 24.5 ms where a warm one of the same size takes 3.7 ms, so
        // the calibration stopped there, came out about 100 times too slow,
        // and the "4 s" draws ran whole in 43 ms.
        spin.draw(host, 1, tag);
        // Loop passes per millisecond, from a draw of 20 to 40 ms.
        let mut n = 1024u32;
        let per_ms = loop {
            tag += 1;
            let (ms, ran) = spin.draw(host, n, tag);
            assert_eq!(ran, pixels, "a short draw runs whole");
            if ms >= 20.0 {
                break f64::from(n) / ms;
            }
            n *= 2;
        };
        let long = (per_ms * 4000.0).min(f64::from(u32::MAX)) as u32;
        let [lost, queues] = [0, 1].map(|i| LOST[i].load(Ordering::Relaxed));
        // On an M1 Max (macOS 15) the queue stopped after 2 to 30 ended
        // draws (12 runs), each about 260 ms, so 8 tries often fell short.
        for _ in 0..64 {
            tag += 1;
            let (_, ran) = spin.draw(host, long, tag);
            assert_ne!(ran, pixels, "macOS ends a draw of about 4 s");
            if LOST[1].load(Ordering::Relaxed) > queues {
                break;
            }
        }
        assert!(
            LOST[0].load(Ordering::Relaxed) > lost,
            "the ended draws were seen"
        );
        assert!(
            LOST[1].load(Ordering::Relaxed) > queues,
            "a new queue replaced the one that stopped"
        );
        tag += 1;
        assert_eq!(
            spin.draw(host, 4, tag).1,
            pixels,
            "a draw on the new queue runs whole"
        );
    }

    #[test]
    fn census_sizes_retired_entries_from_what_they_counted() {
        let entries = vec![
            (0, super::Retired(Box::new(1u32), (1, 0))),
            (1, super::Retired(Box::new(2u32), (1, 1))),
            (2, super::Retired(Box::new(3u32), (3, 0))),
        ];
        assert_eq!(super::retired_size(&entries), (5, 1));
        assert_eq!(
            super::census_size(&entries),
            (5, 1),
            "a released batch of them"
        );
        assert_eq!(
            super::census_size(&7u64),
            (1, 1),
            "an unknown type counts as such"
        );
        assert_eq!(
            super::census_size(&Vec::<super::ArgumentChunk>::new()),
            (0, 0)
        );
    }

    #[test]
    fn bury_lag_retains_retired_resources_across_submissions() {
        use windows::core::Interface;
        let Some(host) = super::host() else {
            return; // no host GPU here
        };
        let references = |b: &ID3D12Resource| {
            // SAFETY: a live COM object; one reference taken and given back.
            unsafe {
                let raw = b.as_raw();
                let unknown = &*(raw as *const *const windows::core::IUnknown_Vtbl);
                ((**unknown).AddRef)(raw);
                ((**unknown).Release)(raw)
            }
        };
        let wait_released = |b: &ID3D12Resource| {
            let since = std::time::Instant::now();
            while references(b) > 1 && since.elapsed() < std::time::Duration::from_secs(5) {
                std::thread::yield_now();
            }
            references(b)
        };

        let (buf_lag, _) = host.shared_buffer(256).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        super::with_bury_lag(3, || {
            let _quiet = host.quiet();
            // The submission count is global: tests that run at the same
            // time add to it, so retention is checked against the count the
            // retirement could not have been recorded after.
            let before = super::submissions_done();
            super::retire(buf_lag.clone());
            assert!(references(&buf_lag) >= 2, "held by retirement ring");
            drop(_quiet);

            for step in 1..3 {
                list.reset();
                list.close();
                host.execute(&[&list]);
                let passed = super::submissions_done().saturating_sub(before);
                assert!(
                    passed >= 3 || references(&buf_lag) >= 2,
                    "still retained after {step} of 3 lag submissions ({passed} passed)"
                );
            }
            list.reset();
            list.close();
            host.execute(&[&list]);
            assert_eq!(
                wait_released(&buf_lag),
                1,
                "released once 3 submissions passed"
            );
        });

        let (buf_immediate, _) = host.shared_buffer(256).unwrap();
        super::with_bury_lag(0, || {
            super::retire(buf_immediate.clone());
            list.reset();
            list.close();
            host.execute(&[&list]);
            assert_eq!(
                wait_released(&buf_immediate),
                1,
                "MANGROVE_BURY_LAG=0 releases right after the submission"
            );
        });
    }

    /// Background heap-worker staging runs concurrently with `Host::quiet()` /
    /// `HostHeap::new()` and `Host::execute()` without deadlock or lock
    /// inversion (verifies Issue #31 compatibility).
    #[test]
    fn worker_concurrent_with_quiet_heap_creation_does_not_deadlock() {
        let Some(host) = super::host() else {
            return;
        };
        let _worker = crate::heap_worker::EnableForTest::new();
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 32, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let heap_iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &heap_iid, &mut heap),
            0
        );
        let title_heap = crate::descriptor::heap(heap);
        let _ = title_heap.host().expect("host view heap");
        let pool = crate::watch::tests::pool(1);
        // SAFETY: dedicated pool page.
        unsafe { std::ptr::write_bytes(pool as *mut u8, 0x22, crate::watch::PAGE) };
        let placed_res = [3u32, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let mut desc = [0u32; 16];
        (desc[0], desc[1], desc[2], desc[5]) = (28, 4, 0x1688, 1);
        (desc[10], desc[11]) = (pool as u32, (pool >> 32) as u32);
        for i in 0..8u64 {
            crate::descriptor::create_placed_srv(
                null,
                &placed_res,
                &desc,
                title_heap.start + 32 * i,
            );
        }
        assert!(crate::heap_worker::kick(title_heap));
        let quiet_thread = std::thread::spawn(move || {
            for _ in 0..4 {
                let _q = host.quiet();
                let _ = crate::descriptor::host::HostHeap::new(false, 64);
            }
        });
        let list = host.new_list().unwrap();
        for _ in 0..4 {
            list.close();
            host.execute(&[&list]);
            list.reset();
        }
        quiet_thread.join().unwrap();
        crate::object::release_ref(heap);
        crate::watch::tests::free(pool);
    }
}

/// The pipelines a list binds ([`HostList::pipelines`]).
type Pipelines = std::sync::Arc<std::collections::BTreeSet<String>>;

/// The lists the last submission ran (how many, and their pipelines), for a
/// hang's log line (`Host::wait_for`): which work the GPU never finished.
/// Naming them is left to that line: building the names for every
/// submission cost 0.2 ms each under Wine at 100 pipelines a list, 0.6 ms
/// at 300 (benchmark `waiting_on_takes_the_sets`).
static WAITING_ON: Mutex<(usize, Vec<Pipelines>)> = Mutex::new((0, Vec::new()));

/// Empties a list's pipelines at its reset, leaving a set the hang note
/// still holds as it is.
fn reset_pipelines(pipelines: &mut Pipelines) {
    match std::sync::Arc::get_mut(pipelines) {
        Some(set) => set.clear(),
        None => *pipelines = Pipelines::default(),
    }
}

/// Every pipeline name of `sets`, once each and in order.
fn pipeline_names(sets: impl Iterator<Item = Pipelines>) -> std::collections::BTreeSet<String> {
    let mut names = std::collections::BTreeSet::new();
    for set in sets {
        names.extend(set.iter().cloned());
    }
    names
}

#[cfg(test)]
mod waiting_on_tests {
    use super::{Pipelines, pipeline_names, reset_pipelines};
    use std::sync::Arc;

    fn sets(lists: usize, per: usize) -> Vec<Pipelines> {
        (0..lists)
            .map(|l| {
                Arc::new(
                    (0..per)
                        .map(|p| format!("vs_{:016x}_ps_{:016x}", p * 7 + l, p))
                        .collect(),
                )
            })
            .collect()
    }

    #[test]
    fn a_reset_leaves_the_hang_notes_set_whole() {
        let mut list: Pipelines = Arc::new(["a".to_owned(), "b".to_owned()].into());
        let noted = list.clone();
        reset_pipelines(&mut list);
        assert!(list.is_empty());
        assert_eq!(noted.len(), 2, "the note keeps what the submission ran");
        // Unshared, the list's own set is emptied in place.
        let before = Arc::as_ptr(&list);
        Arc::make_mut(&mut list).insert("c".to_owned());
        reset_pipelines(&mut list);
        assert!(list.is_empty());
        assert_eq!(Arc::as_ptr(&list), before);
        assert_eq!(
            pipeline_names([noted, Arc::new(["b".to_owned(), "z".to_owned()].into())].into_iter())
                .into_iter()
                .collect::<Vec<_>>(),
            ["a", "b", "z"]
        );
    }

    /// What noting a submission costs: copying every name (as before) against
    /// taking the sets. `cargo test --release -p mangrove-gpu --lib
    /// waiting_on_takes_the_sets -- --ignored --nocapture`
    #[test]
    #[ignore = "times the hang note of a submission"]
    fn waiting_on_takes_the_sets() {
        for per in [20, 100, 300] {
            let lists = sets(10, per);
            let rounds = 2000;
            let started = std::time::Instant::now();
            let mut total = 0;
            for _ in 0..rounds {
                let names = pipeline_names(lists.iter().cloned());
                total += format!("{} lists, pipelines {names:?}", lists.len()).len();
            }
            let copied = started.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);
            let mut held: Vec<Pipelines> = Vec::new();
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                held.clear();
                held.extend(lists.iter().cloned());
                total += held.len();
            }
            let taken = started.elapsed().as_secs_f64() * 1e6 / f64::from(rounds);
            println!("{per} pipelines a list: names {copied:.1} us, sets {taken:.2} us ({total})");
        }
    }
}

/// `MANGROVE_PHYSICAL_TILES=1`: a title buffer on physical pages that are GPU
/// memory is read in place (`crate::tiled`).
#[cfg(test)]
mod tiled_tests;
