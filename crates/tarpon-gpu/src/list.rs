//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![cfg_attr(not(windows), allow(dead_code))]

use std::mem::offset_of;

#[cfg(windows)]
use crate::backend::HostGpu;
use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
pub(crate) mod defer;
#[cfg(all(test, windows))]
mod defer_work_tests;
#[cfg(windows)]
use defer::Cmd;
#[cfg(all(windows, test))]
pub(crate) use defer::take_stats as defer_stats;
#[cfg(windows)]
pub(crate) use defer::{line as defer_line, replay_line as defer_replay_line, settle};

/// With `TARPON_DEFER_RECORD=1` (`defer`): the call is written down for
/// the list's translation, made from `f(arena)`, and the method returns.
macro_rules! deferred {
    ($this:expr, $f:expr) => {
        #[cfg(windows)]
        if $crate::list::defer::record($this, $f) {
            return Default::default();
        }
    };
}

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (Grand Theft Auto VI asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: Grand Theft Auto VI's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    /// The host lists the calls record into, in order: one, and one more
    /// for every wait the title records after commands ([`wait`]). Shared
    /// with the queues that hold them until their waits hold
    /// (`crate::hold`), so they outlive a list the title releases first.
    #[cfg(windows)]
    hosts: std::sync::Mutex<Vec<std::sync::Arc<crate::host::HostList>>>,
    /// Which of them the calls record into.
    #[cfg(windows)]
    segment: std::sync::atomic::AtomicUsize,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
    /// The calls written down for a later translation (`defer`).
    #[cfg(windows)]
    defer: defer::Deferred,
    /// FrameGen depth+motion snapshot recorded on this list, published in
    /// submission order on `ExecuteCommandLists` and cleared on `Reset`.
    #[cfg(windows)]
    framegen_snapshot: std::sync::Mutex<Option<crate::external::FrameGenSnapshot>>,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Attaches a FrameGen depth+motion snapshot to a title command list until it
/// is reset or released.
#[cfg(windows)]
pub(crate) fn set_framegen_snapshot(this: This, snap: crate::external::FrameGenSnapshot) {
    if this.is_null() {
        return;
    }
    // SAFETY: the caller passes one of our title command lists.
    let slot = unsafe { &(*this.cast::<List>()).framegen_snapshot };
    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(snap);
}

/// Clones any FrameGen snapshot recorded on `this` when the list is submitted.
#[cfg(windows)]
pub(crate) fn clone_framegen_snapshot(this: This) -> Option<crate::external::FrameGenSnapshot> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the caller passes one of our title command lists.
    let slot = unsafe { &(*this.cast::<List>()).framegen_snapshot };
    slot.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
pub(crate) fn with_state(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    let Some(list) = host_list(this) else { return };
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
}

/// The host list a title list's calls record into (its current segment),
/// if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // What was written down is translated first (`defer`).
    settle(this);
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let k = list.segment.load(std::sync::atomic::Ordering::Relaxed);
    let hosts = list.hosts.lock().unwrap_or_else(|e| e.into_inner());
    let current: *const crate::host::HostList = std::sync::Arc::as_ptr(hosts.get(k)?);
    // SAFETY: the list holds this host list until it is reset or released
    // (an `Arc` does not move it), and the title records into a list from
    // one thread at a time.
    Some(unsafe { &*current })
}

/// A title list's host lists, in order: what a submission of it runs.
#[cfg(windows)]
pub(crate) fn segments(this: This) -> Vec<std::sync::Arc<crate::host::HostList>> {
    if this.is_null() {
        return Vec::new();
    }
    settle(this);
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let k = list.segment.load(std::sync::atomic::Ordering::Relaxed);
    let hosts = list.hosts.lock().unwrap_or_else(|e| e.into_inner());
    hosts.iter().take(k + 1).cloned().collect()
}

/// The side-state counts of every host list the title list records into
/// ([`crate::host::HostList::replay_fingerprint`]), without waiting for a
/// translation (the translation itself asks, `TARPON_LIST_REPLAY=check`).
#[cfg(windows)]
pub(crate) fn host_prints(this: This) -> Vec<[u64; 9]> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let k = list.segment.load(std::sync::atomic::Ordering::Relaxed);
    let hosts = list.hosts.lock().unwrap_or_else(|e| e.into_inner());
    hosts
        .iter()
        .take(k + 1)
        .map(|h| h.replay_fingerprint())
        .collect()
}

/// Waits recorded after commands: the title list goes on in a new host
/// list, which runs once the wait holds.
static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Lists reset or released while a queue still held some of their host
/// lists: D3D12 lets a list be reset as soon as it is submitted (Grand
/// Theft Auto VI does, 0-21 times a world frame).
static EARLY_RESETS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Cuts and early resets since the last call (the frame line).
pub(crate) fn take_cuts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (CUTS.swap(0, Relaxed), EARLY_RESETS.swap(0, Relaxed))
}

/// `Wait32BitValueX(address, comparison, reference, mask, flags)` and
/// `Wait64BitValueX(address, comparison, reference, flags)`: the GPU waits
/// until the value compares true. Recorded at the start of the current host
/// list, or, after commands, at the start of a new one the rest of the
/// title list records into (the queue runs each once its waits hold,
/// `crate::hold`); bottom-of-pipe writes recorded before it land when the
/// part before it has run.
extern "system" fn wait32(
    this: This,
    address: u64,
    comparison: u32,
    reference: u32,
    mask: u32,
    _flags: u32,
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::Wait32(
        address, comparison, reference, mask, _flags
    ));
    wait(
        this,
        crate::hold::ValueWait {
            address,
            bytes: 4,
            comparison,
            reference: u64::from(reference),
            mask: u64::from(mask),
        },
    );
}
pub(crate) extern "system" fn wait64(
    this: This,
    address: u64,
    comparison: u32,
    reference: u64,
    _flags: u32,
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::Wait64(
        address, comparison, reference, _flags
    ));
    wait(
        this,
        crate::hold::ValueWait {
            address,
            bytes: 8,
            comparison,
            reference,
            mask: u64::MAX,
        },
    );
}

fn wait(this: This, wait: crate::hold::ValueWait) {
    #[cfg(windows)]
    {
        let Some(current) = host_list(this) else {
            return;
        };
        if !current.is_empty() {
            let Some(next) = next_segment(this) else {
                return;
            };
            CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: the title passes one of our lists.
            let list = unsafe { &*this.cast::<List>() };
            {
                let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
                state.flush_hdr_probe(current);
                current.close();
                state.cut(next);
            }
            next.defer_wait(wait);
            return;
        }
        current.defer_wait(wait);
    }
    #[cfg(not(windows))]
    let _ = (this, wait);
}

/// An indirect execution's clamp cannot run in the current host list's
/// prelude, as a command before it may have written its arguments: the
/// title list goes on in a new host list, as after a wait but with nothing
/// to wait for, so the clamp, and those after it until the next write, run
/// in that list's prelude (`crate::indirect::clamp_cuts_enabled`). The
/// queue runs the host lists in order, so what the commands before wrote
/// is there when the prelude reads it (its batch starts with an unordered
/// access barrier).
///
/// Clamped inline instead, one compute dispatch between two draws, D3DMetal
/// ends the render pass for each and starts another after it: a frame of
/// thousands of indirect draws became thousands of render and compute
/// encoders. Each host list has a budget of its own (`crate::indirect`).
/// False if no new host list could be had: the clamp runs inline.
#[cfg(windows)]
fn cut_for_clamp(this: This) -> bool {
    let Some(current) = host_list(this) else {
        return false;
    };
    let Some(next) = next_segment(this) else {
        return false;
    };
    crate::indirect::note_cut();
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    state.flush_hdr_probe(current);
    current.close();
    state.cut(next);
    next.mark_clamp_cut();
    true
}

/// With `TARPON_GPU_TIMING_CUTS` (diagnostics builds), before a draw or
/// dispatch (`compute`) is recorded: the title list goes on in a new host
/// list where a pipeline that gets lists of its own starts or ends, as
/// [`cut_for_clamp`] moves it on, so that such a timed host list runs one
/// pipeline and its wall time is that pipeline's (`crate::timing_cuts`).
/// The command is counted in the list it goes into. Without a new host
/// list it stays in the current one, under that list's first pipeline.
#[cfg(all(windows, feature = "diagnostics"))]
fn cut_for_timing(this: This, compute: bool) {
    if !crate::host::timing_cuts_on() {
        return;
    }
    let Some(current) = host_list(this) else {
        return;
    };
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let pipeline = list
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .title_pipeline();
    let key = crate::timing_cuts::key(pipeline, compute, crate::host::timing_cut_own(pipeline));
    let mut into = current;
    if current.timed_cuts(key)
        && let Some(next) = next_segment(this)
    {
        let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
        state.flush_hdr_probe(current);
        current.close();
        state.cut(next);
        into = next;
    }
    into.timed_command(key, || crate::pipeline::shaders_of(pipeline as This));
}

#[cfg(all(windows, not(feature = "diagnostics")))]
fn cut_for_timing(_: This, _: bool) {}

/// After [`cut_for_clamp`] moved an indirect execution that
/// [`cut_for_timing`] had counted in `previous` on to a new host list: it
/// is counted there instead.
#[cfg(all(windows, feature = "diagnostics"))]
fn retime_after_clamp_cut(this: This, previous: Option<&crate::host::HostList>, compute: bool) {
    let (Some(previous), Some(current)) = (previous, host_list(this)) else {
        return;
    };
    if !crate::host::timing_cuts_on() || std::ptr::eq(previous, current) {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let pipeline = list
        .state
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .title_pipeline();
    previous.timed_command_moved();
    let key = crate::timing_cuts::key(pipeline, compute, crate::host::timing_cut_own(pipeline));
    current.timed_command(key, || crate::pipeline::shaders_of(pipeline as This));
}

#[cfg(all(windows, not(feature = "diagnostics")))]
fn retime_after_clamp_cut(_: This, _: Option<&crate::host::HostList>, _: bool) {}

/// `TARPON_QUEUE_TIMES=1` (a diagnostic): each host list a title list
/// records into starts with a marker naming the title list's type, the
/// queue its work is for (metadata [`QUEUE_MARKER`], the type as four
/// bytes): Tarpon's D3D12 on Metal times the compute queue's work apart
/// by it (`tarpon_d3d12::queues`). D3DMetal takes it as any marker.
fn queue_times() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_QUEUE_TIMES").is_ok_and(|v| v == "1"))
}

/// The marker's metadata ("VQUE", `tarpon_d3d12::queues::MARKER`).
const QUEUE_MARKER: u32 = 0x5651_5545;

/// Starts `host`, which title list `this` records into from here, with
/// the marker of its type ([`queue_times`]).
#[cfg(windows)]
fn mark_queue(this: This, host: &crate::host::HostList) {
    if !queue_times() {
        return;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    // SAFETY: an open host list; the four bytes are copied when recorded.
    unsafe {
        host.list
            .SetMarker(QUEUE_MARKER, Some(std::ptr::from_ref(&kind).cast()), 4)
    };
}

/// Moves a title list's recording on to its next host list (made, or one
/// it held since an earlier recording, reset then): that host list.
#[cfg(windows)]
fn next_segment<'a>(this: This) -> Option<&'a crate::host::HostList> {
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let k = list.segment.load(std::sync::atomic::Ordering::Relaxed) + 1;
    let mut hosts = list.hosts.lock().unwrap_or_else(|e| e.into_inner());
    if hosts.len() <= k {
        let made = crate::host::host()?.new_list().ok()?;
        hosts.push(std::sync::Arc::new(made));
    }
    list.segment.store(k, std::sync::atomic::Ordering::Relaxed);
    let next: *const crate::host::HostList = std::sync::Arc::as_ptr(&hosts[k]);
    drop(hosts);
    // SAFETY: as in `host_list`.
    let next = unsafe { &*next };
    mark_queue(this, next);
    Some(next)
}

/// Restarts a title list's host slots: every slot a queue still holds
/// (`Arc::strong_count > 1`) is replaced with a fresh list from `make`,
/// the used slots that are kept are reset with `reset`, and the last old
/// held list is returned, left to the queue that holds it (so what the
/// title list owned can wait until it has run). Every replacement is
/// made before any slot is touched: if one `make` fails, `hosts` is left
/// exactly as it was and its error is returned, so a held segment keeps
/// its list and nothing it may still read is dropped early.
#[cfg(any(windows, test))]
fn restart_hosts<T, E>(
    hosts: &mut [std::sync::Arc<T>],
    used: usize,
    mut make: impl FnMut() -> Result<std::sync::Arc<T>, E>,
    mut reset: impl FnMut(&T),
) -> Result<Option<std::sync::Arc<T>>, E> {
    // Prepare every replacement first: a failure here mutates nothing.
    let mut held = Vec::new();
    for (k, h) in hosts.iter().enumerate() {
        if std::sync::Arc::strong_count(h) > 1 {
            held.push((k, make()?));
        }
    }
    // Commit: every replacement exists, so creating one cannot fail from
    // here on (a native reset failure on an unheld slot still goes
    // through `host::fail`).
    let mut left = None;
    let mut fresh = held.into_iter().peekable();
    for (k, h) in hosts.iter_mut().enumerate() {
        if let Some((hk, _)) = fresh.peek()
            && *hk == k
        {
            EARLY_RESETS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tracing::debug!(
                segment = k,
                "a list reset while a queue still holds part of it: that part keeps its own host list"
            );
            let (_, fresh) = fresh.next().unwrap_or_else(|| unreachable!("peeked above"));
            left = Some(std::mem::replace(h, fresh));
        } else if k <= used {
            reset(h);
        }
    }
    Ok(left)
}

/// After the title list's last submission: its host lists start again,
/// and a host list a queue still holds (`crate::hold`) is left to the
/// queue and replaced. The last one left so, which should keep what the
/// title list owned. The replacements are all prepared before the
/// segment or any slot is touched: if one cannot be made, nothing
/// changes and the error is returned.
#[cfg(windows)]
fn restart(this: This) -> Result<Option<std::sync::Arc<crate::host::HostList>>, HRESULT> {
    // SAFETY: the title passes one of our lists.
    let list = unsafe { &*this.cast::<List>() };
    let used = list.segment.load(std::sync::atomic::Ordering::Relaxed);
    let mut hosts = list.hosts.lock().unwrap_or_else(|e| e.into_inner());
    let left = restart_hosts(
        &mut hosts,
        used,
        || {
            let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop();
            if let Some(fresh) = spare {
                Ok(std::sync::Arc::new(fresh.list))
            } else if let Some(host) = crate::host::host() {
                host.new_list().map(std::sync::Arc::new).map_err(|e| {
                    tracing::warn!(error = %e, "no replacement host command list");
                    e.code().0
                })
            } else {
                tracing::warn!("no host command list to replace a held segment");
                Err(crate::object::E_OUTOFMEMORY)
            }
        },
        crate::host::HostList::reset,
    )?;
    list.segment.store(0, std::sync::atomic::Ordering::Relaxed);
    Ok(left)
}

/// Host lists [`restart`] left to a queue, back once they ran: the next
/// ones it hands out (a host list and its allocators are not free to make;
/// Grand Theft Auto VI resets up to 21 lists a frame while they are held).
/// Oldest first: the newest is the one [`restart`] takes.
#[cfg(windows)]
static SPARE: std::sync::Mutex<Vec<Idle>> = std::sync::Mutex::new(Vec::new());

/// A list in [`SPARE`], with when it went idle and the scratch it keeps.
#[cfg(windows)]
struct Idle {
    list: crate::host::HostList,
    at: std::time::Instant,
    bytes: u64,
}

/// The scratch [`SPARE`] keeps in all, at most: the most the texture staging
/// buffers keep (`texture::KEPT_BYTES_MAX`). A list keeps what its last
/// cycle needed and nothing bounded that (64 lists of 12 MB held 764 MB), so
/// the oldest entries give theirs up past this.
#[cfg(windows)]
const SPARE_BYTES: u64 = 256 << 20;

/// Scratch [`shed`] gave up since the last frame-rate line, in bytes
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) static SPARE_SHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The spare lists and the scratch they keep, in bytes (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn spare_scratch() -> (usize, u64) {
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    (spare.len(), spare.iter().map(|i| i.bytes).sum())
}

/// Host lists waiting out [`crate::host::bury_lag`] submissions before their
/// command allocators and kept resources are reset.
#[cfg(windows)]
static AGING: std::sync::Mutex<std::collections::VecDeque<(u64, crate::host::HostList)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

#[cfg(windows)]
const SPARE_KEPT: usize = 64;

/// Overflow lists dropped on `tarpon-release` only after their synchronous
/// `holds` have already been dropped on the landing thread. Drops the unreset
/// command lists before returning any pooled clamp-group or texture-readback
/// buffers so no live command list still references them.
#[cfg(windows)]
struct DropOverflow {
    lists: Vec<crate::host::HostList>,
    clamps: Vec<crate::host::GroupChunk>,
    backs: Vec<crate::texback::Back>,
}

#[cfg(windows)]
impl Drop for DropOverflow {
    fn drop(&mut self) {
        self.lists.clear();
        for back in std::mem::take(&mut self.backs) {
            back.recycle();
        }
        crate::host::recycle_clamp_group_buffers(std::mem::take(&mut self.clamps));
    }
}

/// Resets `ready` lists that fit in [`SPARE`] synchronously and offloads
/// overflow list teardown to `host::release_later` without resetting their
/// command allocators/lists (dropping synchronous title-memory holds first so
/// `shadow::unregister` never races with submission prep).
#[cfg(windows)]
fn finish_recycle(ready: Vec<crate::host::HostList>) {
    if ready.is_empty() {
        return;
    }
    if recycle_later() {
        // `TARPON_RECYCLE_LATER` (on by default): the whole cleanup, the
        // overflow lists' too, on a thread of its own, so a landing is done
        // (and the title's fences signalled) without it; a title thread
        // that wants a list before then makes a new one, as it does when
        // none is spare. The overflow lists' holds were dropped on the
        // landing thread before, and their opening of guarded pages waits
        // for the guards' in-flight operations (90 ms a frame with the
        // copy-back's second view, which leaves pages guarded for it to
        // open). The holds are dropped here as a reset drops them, and
        // before the list goes to the release thread, as before.
        RECYCLING.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let _ = recycle_thread().send(ready);
        return;
    }
    recycle_now(ready);
}

/// [`finish_recycle`] on the thread that does it.
#[cfg(windows)]
fn recycle_now(mut ready: Vec<crate::host::HostList>) {
    let need = {
        let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        SPARE_KEPT.saturating_sub(spare.len())
    };
    if ready.len() > need {
        let _timed = crate::back_split::time(crate::back_split::Part::RecycleOverflow);
        let overflow = ready.split_off(need);
        let mut clamps = Vec::new();
        let mut backs = Vec::new();
        let mut holds = Vec::new();
        for l in &overflow {
            let cleanup = l.take_overflow_cleanup();
            clamps.extend(cleanup.clamps);
            backs.extend(cleanup.backs);
            holds.extend(cleanup.holds);
        }
        drop(holds);
        crate::host::release_later(Box::new(DropOverflow {
            lists: overflow,
            clamps,
            backs,
        }));
    }
    if ready.is_empty() {
        return;
    }
    reset_into_spare(ready);
}

/// `TARPON_RECYCLE_LATER` (on by default, `0` turns it off): see [`finish_recycle`]. The
/// landing's tail (the lists' resets) was 7 ms per real frame of the host GPU
/// idle in the RT world (best-q6-rt) while a preparation landed the flight.
#[cfg(windows)]
fn recycle_later() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on_by_default("TARPON_RECYCLE_LATER"))
}

/// Batches handed to the recycle thread and not reset yet.
#[cfg(windows)]
static RECYCLING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Tests: waits until the recycle thread has reset what it was handed.
#[cfg(all(windows, test))]
pub(crate) fn wait_for_recycles() {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while RECYCLING.load(std::sync::atomic::Ordering::Acquire) > 0 && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[cfg(windows)]
fn recycle_thread() -> &'static std::sync::mpsc::Sender<Vec<crate::host::HostList>> {
    static TX: std::sync::OnceLock<std::sync::mpsc::Sender<Vec<crate::host::HostList>>> =
        std::sync::OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<crate::host::HostList>>();
        let _ = std::thread::Builder::new()
            .name("tarpon-recycle".into())
            .spawn(move || {
                // Background work: below normal, so the submit and
                // preparation threads keep the fastest cores.
                // SAFETY: plain calls on the current thread.
                unsafe {
                    use windows_sys::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                rx.into_iter().for_each(|ready| {
                    recycle_now(ready);
                    RECYCLING.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                })
            });
        tx
    })
}

/// Resets `ready` and keeps what fits in [`SPARE`], the rest goes to the
/// release thread.
#[cfg(windows)]
fn reset_into_spare(ready: Vec<crate::host::HostList>) {
    for l in &ready {
        l.reset();
    }
    let now = std::time::Instant::now();
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let mut overflow = Vec::new();
    for l in ready {
        if spare.len() < SPARE_KEPT {
            let bytes = l.scratch_bytes();
            spare.push(Idle {
                list: l,
                at: now,
                bytes,
            });
        } else {
            overflow.push(l);
        }
    }
    shed(&mut spare, now);
    drop(spare);
    if !overflow.is_empty() {
        crate::host::release_later(Box::new(overflow));
    }
}

/// A host list a queue has run: one no title list holds any more is reset
/// and kept for [`restart`] (after [`crate::host::bury_lag`] submissions).
#[cfg(windows)]
pub(crate) fn recycle(list: std::sync::Arc<crate::host::HostList>) {
    let Ok(list) = std::sync::Arc::try_unwrap(list) else {
        return;
    };
    let lag = crate::host::bury_lag();
    let done = crate::host::submissions_done();
    let ready: Vec<crate::host::HostList> = if lag == 0 {
        vec![list]
    } else {
        let mut aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
        aging.push_back((done, list));
        let n = aging
            .iter()
            .take_while(|(at, _)| at.saturating_add(lag) <= done)
            .count();
        aging.drain(..n).map(|(_, l)| l).collect()
    };
    finish_recycle(ready);
}

/// Batched [`recycle`] for a landed submission's segments: takes [`AGING`]
/// once, resets matured lists that fit in [`SPARE`] synchronously so
/// [`restart`] finds warm spares immediately, and offloads overflow COM
/// teardown to `host::release_later`.
#[cfg(windows)]
pub(crate) fn recycle_batch(lists: Vec<std::sync::Arc<crate::host::HostList>>) {
    let unwrapped: Vec<crate::host::HostList> = lists
        .into_iter()
        .filter_map(|l| std::sync::Arc::try_unwrap(l).ok())
        .collect();
    if unwrapped.is_empty() {
        return;
    }
    let lag = crate::host::bury_lag();
    let done = crate::host::submissions_done();
    let ready: Vec<crate::host::HostList> = if lag == 0 {
        unwrapped
    } else {
        let mut aging = AGING.lock().unwrap_or_else(|e| e.into_inner());
        aging.extend(unwrapped.into_iter().map(|l| (done, l)));
        let n = aging
            .iter()
            .take_while(|(at, _)| at.saturating_add(lag) <= done)
            .count();
        aging.drain(..n).map(|(_, l)| l).collect()
    };
    finish_recycle(ready);
}

/// At each submission: the scratch of spare lists idle past
/// [`crate::recent::WINDOW`] is given up, and of the oldest while the rest
/// keep more than [`SPARE_BYTES`]. A spare list is reset and no title list
/// holds it, so nothing uses its scratch.
#[cfg(windows)]
pub(crate) fn trim_idle() {
    let now = std::time::Instant::now();
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    shed(&mut spare, now);
}

#[cfg(windows)]
fn shed(spare: &mut [Idle], now: std::time::Instant) {
    let n = crate::recent::idle_shed(spare.iter().map(|i| (i.at, i.bytes)), now, SPARE_BYTES);
    for idle in &mut spare[..n] {
        if idle.bytes > 0 {
            idle.list.shed_scratch();
            #[cfg(feature = "diagnostics")]
            SPARE_SHED.fetch_add(idle.bytes, std::sync::atomic::Ordering::Relaxed);
            idle.bytes = 0;
        }
    }
}

/// What a title list owned that the host list a queue still holds, if any,
/// may read: its upload memory (list 0x4a0) and its draw state's dynamic
/// descriptor slots and title-memory page table. Freed once that host list
/// (the list's last held one, so the last to run) is gone.
#[cfg(windows)]
fn leave(
    to: Option<std::sync::Arc<crate::host::HostList>>,
    uploads: Vec<Upload>,
    state: crate::draw::State,
) {
    struct Kept(
        #[allow(dead_code)] Vec<Upload>,
        #[allow(dead_code)] crate::draw::State,
    );
    // SAFETY: only dropped, with the host list, after it has run.
    unsafe impl Send for Kept {}
    if let Some(held) = to {
        held.defer_keep(Kept(uploads, state));
    }
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        hosts: std::sync::Mutex::new(
            crate::host::host()
                .and_then(|h| match h.new_list() {
                    Ok(list) => Some(std::sync::Arc::new(list)),
                    Err(e) => {
                        tracing::warn!(error = %e, "no host command list");
                        None
                    }
                })
                .into_iter()
                .collect(),
        ),
        #[cfg(windows)]
        segment: Default::default(),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::sync::Mutex::new(state)
        },
        #[cfg(windows)]
        defer: Default::default(),
        #[cfg(windows)]
        framegen_snapshot: Default::default(),
    });
    let hr = object::hand_out(LIST, list, iid, &LIST_IIDS, out);
    if hr == S_OK {
        crate::pipeline::bound(pipeline);
        // SAFETY: handed out above.
        #[cfg(windows)]
        defer::pin(unsafe { *out }, pipeline);
    }
    hr
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    // A queue may still hold some of its host lists; they are its own, and
    // the last of them takes what the list owned.
    #[cfg(windows)]
    if !this.is_null() && object::refs(this) == 1 {
        // Its translation reads it.
        settle(this);
        defer::forget(this);
        // SAFETY: the title passes one of our lists.
        let list = unsafe { &*this.cast::<List>() };
        let held = list
            .hosts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .rfind(|h| std::sync::Arc::strong_count(h) > 1)
            .cloned();
        if held.is_some() {
            EARLY_RESETS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tracing::debug!(
                "a list released while a queue still holds part of it: that part runs on its own"
            );
            let uploads =
                std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
            let state = std::mem::take(&mut *list.state.lock().unwrap_or_else(|e| e.into_inner()));
            leave(held, uploads, state);
        }
    }
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    #[cfg(not(windows))]
    let _ = this;
    // A deferring list is translated and closed on the pool (`defer`).
    #[cfg(windows)]
    if !defer::close(this) {
        close_now(this);
    }
    // `TARPON_CRITPATH=1`: when the title had its lists ready.
    #[cfg(windows)]
    crate::timeline::list_closed();
    S_OK
}

#[cfg(windows)]
fn close_now(this: This) {
    if let Some(host) = host_list(this) {
        with_state(this, |list, state| state.flush_hdr_probe(list));
        host.close();
    }
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // `TARPON_CRITPATH=1`: when the title began recording.
    #[cfg(windows)]
    crate::timeline::list_reset();
    #[cfg(windows)]
    {
        // What it recorded is translated first (`defer`); the next
        // recording defers or not as the switch says now.
        settle(this);
        defer::restart(this);
        // The replacements for the held segments are all made before
        // anything is mutated: on failure the list keeps its slots, its
        // segment and its upload memory, and the error goes back.
        let held = match restart(this) {
            Ok(left) => left,
            Err(hr) => return hr,
        };
        if queue_times()
            && let Some(first) = host_list(this)
        {
            mark_queue(this, first);
        }
        // A queue may still hold what the list recorded (`restart`, `leave`).
        // SAFETY: the title passes one of our lists.
        let uploads = unsafe { &(*this.cast::<List>()).uploads };
        let uploads = std::mem::take(&mut *uploads.lock().unwrap_or_else(|e| e.into_inner()));
        // SAFETY: the title passes one of our lists.
        let mut state = unsafe { &(*this.cast::<List>()).state }
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let old = std::mem::take(&mut *state);
        state.reset(pipeline);
        drop(state);
        // SAFETY: the title passes one of our lists.
        let fg_slot = unsafe { &(*this.cast::<List>()).framegen_snapshot };
        let _ = fg_slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        leave(held, uploads, old);
        defer::pin(this, pipeline);
    }
    #[cfg(not(windows))]
    {
        // SAFETY: the title passes one of our lists.
        let uploads = unsafe { &(*this.cast::<List>()).uploads };
        let uploads = std::mem::take(&mut *uploads.lock().unwrap_or_else(|e| e.into_inner()));
        drop(uploads);
        let _ = this;
    }
    crate::pipeline::bound(pipeline);
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before) = list.transition(b.first, wanted)?;
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(crate::host::legal_state(&texture, wanted)),
            })
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// A transition barrier between two read-only states (diagnostics: such a
/// barrier on a buffer orders nothing, but still becomes a global UAV
/// barrier). A transition has the subresource and the state before packed
/// in `second` (low, high 32 bits) and the state after in `last`. States
/// are the PC bits (the console's compression hints are higher); common
/// (none) is not counted, as it may stand for a write the title promoted
/// from.
#[cfg(any(windows, test))]
fn read_only_transition(b: &Barrier) -> bool {
    // Vertex and constant buffer, index buffer, depth read, non-pixel and
    // pixel shader resource, indirect argument, copy source, resolve
    // source, ray tracing acceleration structure read, shading rate source.
    const READ_ONLY: u32 =
        0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000 | 0x40_0000 | 0x100_0000;
    const PC: u32 = 0x01ff_ffff;
    let read_only = |state: u32| {
        let state = state & PC;
        state != 0 && state & !READ_ONLY == 0
    };
    b.kind == 0 && read_only((b.second >> 32) as u32) && read_only(b.last as u32)
}

#[cfg(any(windows, test))]
fn buffer_barrier_skippable(b: &Barrier) -> bool {
    const BEGIN_ONLY: u32 = 1;
    read_only_transition(b) || (b.kind == 0 && (b.flags & BEGIN_ONLY) != 0)
}

#[cfg(any(windows, test))]
fn should_emit_buffer_uav(any_buffer: bool, any_non_skippable: bool, skip_enabled: bool) -> bool {
    if skip_enabled {
        any_non_skippable
    } else {
        any_buffer
    }
}

#[cfg(windows)]
fn barrier_skip_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_BARRIER_SKIP"))
}

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |a| Cmd::Barrier(count, a.values(barriers, count)));
    #[cfg(not(windows))]
    let _ = (this, count, barriers);
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            format!(
                "barrier kinds {:?}",
                barriers.iter().map(|b| b.kind).collect::<Vec<_>>()
            )
        });
        let mut host: Vec<Barrier> = barriers
            .iter()
            .filter_map(|b| host_barrier(list, b))
            .collect();
        // Buffers have host copies, not resources the barrier can name:
        // a barrier on one waits for every shader write before it, unless
        // every buffer barrier in the call is a read-only or split BEGIN_ONLY
        // transition.
        let on_buffer = |b: &Barrier| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
        };
        let any_buffer = barriers.iter().any(on_buffer);
        let has_non_skippable = barriers
            .iter()
            .any(|b| on_buffer(b) && !buffer_barrier_skippable(b));
        let buffer_needs_uav =
            should_emit_buffer_uav(any_buffer, has_non_skippable, barrier_skip_enabled());
        let global_uav = barriers.iter().any(|b| b.kind == 2 && b.first.is_null());
        if buffer_needs_uav {
            host.push(UAV_BARRIER);
        }
        #[cfg(feature = "diagnostics")]
        if any_buffer {
            use crate::copystat::{C, add};
            let (buffers, read_only) = barriers
                .iter()
                .filter(|b| on_buffer(b))
                .fold((0, 0), |(n, r), b| {
                    (n + 1, r + u64::from(read_only_transition(b)))
                });
            add(C::BufferBarriers, buffers);
            add(C::BufferReadOnly, read_only);
            add(C::BufferUav, u64::from(buffer_needs_uav));
            add(C::BufferUavSkippable, u64::from(!has_non_skippable));
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (any_buffer, has_non_skippable);
        if !host.is_empty() {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    host.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    host.len(),
                )
            };
            // SAFETY: an open list and live resources.
            unsafe { list.list.ResourceBarrier(host) };
        }
        if buffer_needs_uav || global_uav {
            list.sync_widened();
            seat_span_gate(this);
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use crate::backend::{HostTextures, TextureState};
    if let Some((texture, before)) = list.transition(resource, state) {
        let state = crate::host::legal_state(&texture, state);
        list.texture_barrier(&texture, TextureState(before), TextureState(state));
    }
}

#[cfg(windows)]
fn host_copy_location<R>(
    resource: &R,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
) -> crate::backend::TextureCopyLocation<'_, R> {
    if kind == 1 {
        crate::backend::TextureCopyLocation::PlacedFootprint {
            resource,
            footprint: footprint.into(),
        }
    } else {
        crate::backend::TextureCopyLocation::Subresource {
            resource,
            index: footprint.offset as u32,
        }
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// Closes the current host segment before a CPU copy whose source can
/// change when that segment lands.
#[cfg(windows)]
fn split_before_cpu_copy(this: This, current: &crate::host::HostList) -> &crate::host::HostList {
    let Some(next) = next_segment(this) else {
        // Submitting the original segment would let the CPU copy overtake it.
        crate::host::fail(format_args!(
            "could not split host command list before a title copy"
        ));
    };
    // SAFETY: this is a live title list passed to one of its methods.
    let list = unsafe { &*this.cast::<List>() };
    let mut state = list.state.lock().unwrap_or_else(|e| e.into_inner());
    state.flush_hdr_probe(current);
    current.close();
    state.cut(next);
    next
}

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// Records a deferred CPU copy at the start of a segment if an earlier
/// command needs to finish first. The queue submits the earlier segment
/// before preparing this copy, even when both were recorded on one list.
#[cfg(windows)]
fn record_title_copy(this: This, dst: *mut u8, src: *const u8, len: usize, overlapping: bool) {
    if len == 0 {
        return;
    }
    let Some(current) = host_list(this) else {
        return;
    };
    // `TARPON_GPU_TITLE_COPIES=1`, and direct title memory: on the GPU in
    // the list's order, with no cut and no landing.
    if current.gpu_title_copy(dst as usize, src as usize, len, overlapping) {
        return;
    }
    let into = if current.needs_completion_before_title_copy() {
        split_before_cpu_copy(this, current)
    } else {
        current
    };
    if overlapping {
        into.defer_move(dst, src, len);
    } else {
        into.defer_copy(dst, src, len);
    }
}

/// Buffer to buffer: both are title memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::CopyBuffer(
        dst, dst_offset, src, src_offset, len
    ));
    #[cfg(windows)]
    if let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        record_title_copy(this, to, from, len as usize, false);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::CopyResource(dst, src));
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            if crate::texture::title_written(&from) {
                crate::texture::upload(list, src, &from);
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            crate::texture::host_writes(list, dst);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            crate::backend::HostTextures::copy_texture_resource(list, &to, &from);
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            record_title_copy(this, to, from, a.min(b) as usize, false);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission; texture to buffer through readback memory
/// ([`read_back`]).
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |a| defer::copy_texture(
        a,
        dst,
        [x, y, z],
        src,
        source_box
    ));
    #[cfg(windows)]
    {
        use crate::backend::{HostTextures, TextureBox};
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(mut list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            if dst.kind == FOOTPRINT && src.kind != FOOTPRINT {
                read_back(list, &dst, [x, y, z], &src, source_box);
            }
            return;
        };
        let mut src_footprint = src.footprint;
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        // A footprint the GPU reads from its buffer's host copy
        // (`TARPON_GPU_UPLOADS=1`): a barrier after the copy too, before
        // what writes there next.
        let mut read_on_gpu = false;
        let src_resource = if src.kind == FOOTPRINT {
            let Some(bytes) = src.footprint.bytes() else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            // The CPU fills staging. An earlier readback's title bytes
            // do not exist until that segment lands.
            if list.has_footprint_readback() {
                list = split_before_cpu_copy(this, list);
            }
            // `TARPON_GPU_UPLOADS=1`: the GPU reads the bytes from their
            // buffer's host copy.
            let (buffer, at) = if let Some(source) = gpu_upload_source(list, data, bytes) {
                read_on_gpu = true;
                source
            } else {
                let Some((buffer, at, staging)) = list.upload(bytes) else {
                    return;
                };
                // Bytes a title copy on the GPU wrote earlier in the list, and
                // direct title memory, are copied on the GPU in the list's order.
                if !list.copy_in_place(&buffer, at, data as usize, bytes as usize) {
                    // The list owns this mapped D3D12 upload buffer. Wine can report
                    // its address as MEM_FREE, so use the host-upload path.
                    list.defer_fill(staging, data, bytes as usize);
                }
                (buffer, at)
            };
            src_footprint.offset = at;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() } + at, bytes));
            }
            buffer
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            if crate::texture::title_written(&texture) {
                crate::texture::upload(list, src.resource, &texture);
            }
            ensure_state(list, src.resource, COPY_SOURCE);
            texture
        };
        ensure_state(list, dst.resource, COPY_DEST);
        crate::texture::host_writes(list, dst.resource);
        let to_location = host_copy_location(&to, dst.kind, dst.footprint);
        let from_location = host_copy_location(&src_resource, src.kind, src_footprint);
        // SAFETY: if non-null, `source_box` points to the caller's `[u32; 6]` box.
        let copy_box = unsafe { source_box.as_ref() }.map(|b| TextureBox {
            left: b[0],
            top: b[1],
            front: b[2],
            right: b[3],
            bottom: b[4],
            back: b[5],
        });
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture.
                let d = unsafe { to.GetDesc() };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {copy_box:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        list.copy_texture_region(&to_location, x, y, z, &from_location, copy_box.as_ref());
        if read_on_gpu {
            gpu_upload_barrier(list, false);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// `TARPON_GPU_UPLOADS=1` (off by default): a buffer footprint copied into
/// a texture is read by the GPU from the buffer's host copy, brought up to
/// date as for a title copy on the GPU reading it, where the title recorded
/// the copy. Otherwise its bytes are copied on the CPU into upload memory
/// when the list is submitted: a read of title memory that waits for the
/// submission in the air to land when its shaders may write there, and that
/// sees the bytes as they are at submission, not at the copy's place among
/// the list's commands.
#[cfg(windows)]
fn gpu_uploads() -> bool {
    #[cfg(test)]
    if GPU_UPLOADS_ON.with(std::cell::Cell::get) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_GPU_UPLOADS");
        if on {
            tracing::info!(
                "buffer footprints copied into textures are read on the GPU from their host copy (TARPON_GPU_UPLOADS=1)"
            );
        }
        on
    })
}

/// Footprint uploads read on the GPU since the last frame report, and those
/// left to the CPU with [`gpu_uploads`] on: no host copy of the bytes, an
/// offset in it not a multiple of the 512 bytes D3D12 asks a placed
/// footprint for, bytes a title copy on the GPU wrote earlier in the list.
#[cfg(windows)]
static GPU_UPLOADS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

#[cfg(all(test, windows))]
thread_local! {
    /// [`gpu_uploads`] on for this thread's lists (tests).
    pub(crate) static GPU_UPLOADS_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The footprint uploads read on the GPU so far (tests).
#[cfg(all(test, windows))]
pub(crate) fn gpu_uploads_read() -> u64 {
    GPU_UPLOADS[0].load(std::sync::atomic::Ordering::Relaxed)
}

/// The frame report's line on [`GPU_UPLOADS`], per frame over `frames`.
#[cfg(windows)]
pub(crate) fn log_gpu_uploads(frames: f64) {
    if !gpu_uploads() {
        return;
    }
    let u = GPU_UPLOADS
        .each_ref()
        .map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "footprint uploads read on the GPU per frame (TARPON_GPU_UPLOADS=1): {:.1}; left to the CPU: no host copy \
         {:.1}, offset off 512 bytes {:.1}, written by a title copy on the GPU earlier in the list {:.1}",
        u[0],
        u[1],
        u[2],
        u[3],
    );
}

/// The host copy holding `len` bytes of title memory at `at` and their
/// offset in it, for a footprint the GPU copies from ([`gpu_uploads`]): the
/// copy is kept by `list`, brought up to date when it is submitted (unless
/// it is title memory read in place), and readable by copies after the
/// barrier recorded here. `None` leaves the upload to the CPU.
#[cfg(windows)]
fn gpu_upload_source(
    list: &crate::host::HostList,
    at: *const u8,
    len: u64,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    const PLACEMENT: u64 = 512;
    if !gpu_uploads() {
        return None;
    }
    let note = |k: usize| {
        GPU_UPLOADS[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    };
    let address = at as u64;
    // A title copy on the GPU earlier in the list wrote some of them: the
    // CPU path copies those on the GPU after it (`copy_in_place`).
    if list.gpu_copied_over(at as usize, len as usize) {
        note(3);
        return None;
    }
    let Some(copy) = crate::shadow::find(address, len).filter(|c| c.left(address) >= len) else {
        note(1);
        return None;
    };
    let offset = copy.offset(address);
    if !offset.is_multiple_of(PLACEMENT) {
        note(2);
        return None;
    }
    if !copy.is_aliased() {
        copy.refresh(list, address, len);
        // That refresh reads title memory when the list is prepared, as a
        // fill does: after a footprint readback earlier in the piece has
        // landed (`queue`'s copy order).
        list.note_footprint_refresh();
    }
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("footprint upload from {address:#x}, {len} bytes, read on the GPU"));
    gpu_upload_barrier(list, true);
    list.keep(&copy.buffer);
    let buffer = copy.buffer.clone();
    list.defer_keep(copy);
    note(0);
    Some((buffer, offset))
}

/// The barrier around a footprint upload read on the GPU ([`gpu_uploads`]):
/// `before` it, what wrote the host copy (shaders, copies) is done; after
/// it, the copy has read it before what writes there next. A global barrier
/// where the host has enhanced barriers, naming those accesses (with
/// `ACCESS_COMMON` there, Windows' D3D12 runtime refused the list: `Close`
/// failed with `E_INVALIDARG`), else a UAV barrier on every resource, as
/// title copies on the GPU have (`HostList::copy_in_place`).
#[cfg(windows)]
fn gpu_upload_barrier(list: &crate::host::HostList, before: bool) {
    use windows::Win32::Graphics::Direct3D12::*;
    match &list.list7 {
        // SAFETY: an open list.
        Some(cmd7) => unsafe {
            let (sync, access) = (
                [
                    D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY,
                    D3D12_BARRIER_SYNC_COPY,
                ],
                [
                    D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
                    D3D12_BARRIER_ACCESS_COPY_SOURCE,
                ],
            );
            let (from, to) = if before { (0, 1) } else { (1, 0) };
            crate::host::global_barrier(cmd7, sync[from], sync[to], access[from], access[to]);
        },
        // SAFETY: an open list.
        None => unsafe { list.list.ResourceBarrier(&[crate::host::uav_barrier()]) },
    }
}

#[cfg(test)]
impl CopyLocation {
    /// A placed footprint in `resource` (tests).
    pub(crate) fn placed(resource: This, footprint: crate::resource::PlacedFootprint) -> Self {
        Self {
            resource,
            kind: 1,
            footprint,
        }
    }
    /// Subresource 0 of `resource` (tests).
    pub(crate) fn whole(resource: This) -> Self {
        Self {
            resource,
            kind: 0,
            footprint: crate::resource::PlacedFootprint::new(0, 0, 0, 0, 0),
        }
    }
}

/// Texture read backs since the last frame-rate line: how many, bytes
/// (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) static READ_BACKS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Buffer footprint to texture copies since the last frame-rate line: how
/// many, bytes, and how many of them were larger than a scratch chunk (a
/// buffer of their own; the rest take the list's scratch) (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) static FOOTPRINT_UPLOADS: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// (texture, buffer) pairs read back so far, each logged once (diagnostics).
#[cfg(feature = "diagnostics")]
static READ_BACK_PAIRS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// Texture to buffer (a read back): the region is copied on the host into
/// readback memory laid out as the title's footprint, and once the list has
/// run its rows go into the title's buffer (the title reads them on the CPU
/// after its fence).
#[cfg(windows)]
pub(crate) fn read_back(
    list: &crate::host::HostList,
    dst: &CopyLocation,
    at: [u32; 3],
    src: &CopyLocation,
    source_box: *const [u32; 6],
) {
    use crate::backend::{HostTextures, TextureBox, TextureCopyLocation};
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_BOX, D3D12_RESOURCE_DIMENSION_TEXTURE3D, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
    };
    macro_rules! refused {
        ($why:literal) => {{
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(concat!("texture to buffer copy refused: ", $why)));
            return;
        }};
    }
    let (Some(host), Some(texture)) = (
        crate::host::host(),
        crate::resource::host_resource(src.resource),
    ) else {
        refused!("no host texture");
    };
    // SAFETY: the title's box (same layout as the host's) or null; a live texture.
    let (b, desc) = unsafe { (source_box.cast::<D3D12_BOX>().as_ref(), texture.GetDesc()) };
    let size = match b {
        Some(b) => [
            b.right.saturating_sub(b.left),
            b.bottom.saturating_sub(b.top),
            b.back.saturating_sub(b.front),
        ],
        None => {
            // A subresource index shares the footprint's first dword.
            let mip = src.footprint.offset as u32 % u32::from(desc.MipLevels.max(1));
            let depth = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                u32::from(desc.DepthOrArraySize)
            } else {
                1
            };
            [
                ((desc.Width >> mip) as u32).max(1),
                (desc.Height >> mip).max(1),
                (depth >> mip).max(1),
            ]
        }
    };
    // The host takes footprints of 256-byte pitches only (as the console).
    if !dst.footprint.row_pitch.is_multiple_of(256) {
        refused!("a row pitch not a multiple of 256");
    }
    // shortcut: depth and stencil planes copy out in typeless formats of
    // their own; refused until a title is seen reading one back.
    if desc.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0 {
        refused!("a depth or stencil texture");
    }
    // The host copies into a footprint only within a buffer that holds all
    // of it, so readback memory spans the footprint, not just the region.
    let (Some(rows), Some(len)) = (dst.footprint.rows(at, size), dst.footprint.bytes()) else {
        refused!("a region outside its footprint");
    };
    let (Some(title), Some((buffer, data))) = (
        buffer_range(dst.resource, dst.footprint.offset, len),
        list.readback(host, len),
    ) else {
        return;
    };
    if crate::texture::title_written(&texture) {
        crate::texture::upload(list, src.resource, &texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut to_footprint = dst.footprint;
    to_footprint.offset = 0;
    let to = TextureCopyLocation::PlacedFootprint {
        resource: &buffer,
        footprint: to_footprint.into(),
    };
    let from = host_copy_location(&texture, src.kind, src.footprint);
    let copy_box = b.map(|b| TextureBox {
        left: b.left,
        top: b.top,
        front: b.front,
        right: b.right,
        bottom: b.bottom,
        back: b.back,
    });
    #[cfg(feature = "diagnostics")]
    {
        let text = || {
            let mem =
                crate::resource::texture_memory(src.resource).map_or(0, |(at, _)| at as usize);
            format!(
                "read back {:?} (mem {mem:#x}, {}x{} f{} sub {}) {size:?} at {at:?} into {:?}+{:#x}, {len} bytes",
                src.resource,
                desc.Width,
                desc.Height,
                desc.Format.0,
                src.footprint.offset as u32,
                dst.resource,
                dst.footprint.offset
            )
        };
        READ_BACKS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        READ_BACKS[1].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
        let pair = (src.resource as usize, dst.resource as usize);
        let mut seen = READ_BACK_PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&pair) {
            seen.push(pair);
            tracing::info!("a texture read back (first of this pair): {}", text());
        }
        list.note_op(text);
    }
    list.copy_texture_region(&to, at[0], at[1], at[2], &from, copy_box.as_ref());
    let (data, title) = (data as usize, title as usize);
    list.defer_footprint_readback((title, title.saturating_add(len as usize)), move || {
        for &(at, n) in &rows {
            let (at, n) = (at as usize, n as usize);
            let _own = crate::watch::own_write(crate::watch::Own::ReadBack);
            let _writing = crate::watch::writing(title + at, n);
            crate::host::write_mapped((title + at) as *mut u8, (data + at) as *const u8, n);
        }
    });
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::Resolve(dst, dst_sub, src, src_sub, format));
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        ensure_state(list, dst, RESOLVE_DEST);
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::host_writes(list, dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: live textures.
        let (a, b) = unsafe { (to.GetDesc(), from.GetDesc()) };
        let clip_region = ((a.Width, a.Height) != (b.Width, b.Height))
            .then_some((a.Width.min(b.Width) as u32, a.Height.min(b.Height)));
        crate::backend::HostExecution::resolve_subresource(
            list,
            &to,
            dst_sub,
            &from,
            src_sub,
            format,
            clip_region,
        );
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

/// A clear the host never did, counted by why: 0 colour clear with no host
/// list, 1 no view recorded at its handle, 2 no host texture, 3 to 5 the same
/// for depth clears. The first of each kind is logged with its handle, then
/// every 4096th.
#[cfg(windows)]
fn clear_lost(why: usize, handle: u64, resource: This) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LOST: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    const WHY: [&str; 3] = ["no host list", "no view at the handle", "no host texture"];
    let n = LOST[why].fetch_add(1, Relaxed) + 1;
    if n == 1 || n.is_multiple_of(4096) {
        tracing::warn!(
            depth = why >= 3,
            why = WHY[why % 3],
            lost = n,
            handle = format_args!("{handle:#x}"),
            resource = ?resource,
            "a clear the host never did"
        );
    }
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |a| defer::clear_rtv(a, handle, color, count, rects));
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return clear_lost(0, handle, std::ptr::null());
        };
        let Some(record) = crate::descriptor::rtv_record(handle) else {
            return clear_lost(1, handle, std::ptr::null());
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return clear_lost(2, handle, record.resource);
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = clear_rects(count, rects);
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(&texture, record.desc().as_ref());
        if let Some((_, before)) = list.transition(record.resource, RENDER_TARGET) {
            crate::backend::HostTextures::texture_barrier(
                list,
                &texture,
                crate::backend::TextureState(before),
                crate::backend::TextureState(RENDER_TARGET),
            );
        }
        crate::backend::HostRenderTargets::clear_render_target_view(list, &rtv, *color, &rects);
        // A clear writes the target too: the phone camera's photo may only be
        // cleared before a copy or a draw, and its pixels must reach title
        // memory all the same (the xmem fork #202).
        list.render_target_written(record.resource);
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

#[cfg(windows)]
fn clear_rects(count: u32, rects: *const Rect) -> Vec<crate::backend::ClearRect> {
    if count == 0 || rects.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes `count` `Rect`s with `{ left, top, right, bottom }`.
    let raw = unsafe { std::slice::from_raw_parts(rects, count as usize) };
    raw.iter()
        .map(|r| crate::backend::ClearRect {
            left: r.left,
            top: r.top,
            right: r.right,
            bottom: r.bottom,
        })
        .collect()
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |a| defer::clear_dsv(
        a, handle, flags, depth, stencil, count, rects
    ));
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return clear_lost(3, handle, std::ptr::null());
        };
        let Some(record) = crate::descriptor::dsv_record(handle) else {
            return clear_lost(4, handle, std::ptr::null());
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return clear_lost(5, handle, record.resource);
        };
        let rects = clear_rects(count, rects);
        const DEPTH_WRITE: u32 = 0x10;
        // Without rectangles a clear of every plane needs none of the older
        // contents (`crate::twin`: a newer twin need not be copied in).
        if rects.is_empty() {
            crate::twin::overwriting(flags, || ensure_state(list, record.resource, DEPTH_WRITE));
        } else {
            ensure_state(list, record.resource, DEPTH_WRITE);
        }
        let dsv = host.dsv(&texture, record.depth_desc().as_ref());
        crate::backend::HostRenderTargets::clear_depth_stencil_view(
            list,
            &dsv,
            flags & 3,
            depth,
            stencil,
            &rects,
        );
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (`copy_mapped`:
/// an unmapped source page reads as zeros). Overlapping ranges move with
/// `memmove` when both ranges are committed.
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::CopyMemory(dst, src, len, _flags));
    #[cfg(windows)]
    if dst != 0 && src != 0 {
        record_title_copy(
            this,
            dst as *mut u8,
            src as *const u8,
            len as usize,
            src.abs_diff(dst) < len,
        );
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::DispatchX(x, y, z, flags));
    #[cfg(windows)]
    state::dispatch_x(this, x, y, z, flags);
    #[cfg(not(windows))]
    {
        let _ = (this, x, y, z, flags);
        count_dispatch();
    }
}

/// `BeginQuery`/`EndQuery(heap, type, index)`: queries are answered when
/// resolved.
extern "system" fn query_mark(_: This, _heap: This, _kind: u32, _index: u32) {}

/// `ResolveQueryData(heap, type, first, count, buffer, offset)`: writes
/// each query's result into the buffer once the list has run. Timestamps
/// (type 2) are the GPU clock then; occlusion counts (0) say a million
/// samples passed and binary occlusion (1) visible, so nothing is culled
/// by a query.
/// shortcut: no query runs on the host GPU; results are plausible values,
/// not measured ones (time spans come out as the submission's length).
extern "system" fn resolve_queries(
    this: This,
    _heap: This,
    kind: u32,
    _first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::ResolveQueries(
        _heap, kind, _first, count, buffer, offset
    ));
    const OCCLUSION: u32 = 0;
    const BINARY: u32 = 1;
    const TIMESTAMP: u32 = 2;
    const PIPELINE_STATISTICS: u32 = 3;
    let Some((data, size)) = crate::resource::buffer_bytes(buffer) else {
        return;
    };
    let (what, bytes) = match kind {
        OCCLUSION => (Written::Value(1 << 20), 8),
        BINARY => (Written::Value(1), 8),
        TIMESTAMP => (Written::GpuTimestamp, 8),
        PIPELINE_STATISTICS => (Written::Value(0), 88),
        _ => (Written::Value(0), 16),
    };
    let Some(end) = offset.checked_add(u64::from(count) * bytes) else {
        return;
    };
    if end > size {
        return;
    }
    for i in 0..u64::from(count) {
        // Wider results are written as 8-byte pieces.
        for piece in 0..bytes / 8 {
            // SAFETY: inside the buffer, checked above.
            let at = unsafe { data.add((offset + i * bytes + piece * 8) as usize) };
            let what = if piece == 0 { what } else { Written::Value(0) };
            defer_write(this, at as u64, what, 8);
        }
    }
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};

extern "system" fn set_pipeline(this: This, pipeline: This) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    #[cfg(windows)]
    defer::pin(this, pipeline);
    #[cfg(windows)]
    crate::pipeline::set_on_a_list(pipeline);
    deferred!(this, |_| Cmd::Pipeline(pipeline));
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    with_state(this, |_, state| state.set_pipeline(pipeline));
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. Host lists order
/// their own work and every submission is waited for, so there is nothing
/// to do.
extern "system" fn sync_top(_: This, flags: u32, control: u32, _address: u64, _size: u64) {
    note_sync(0, flags, control);
}

extern "system" fn sync_bottom(_: This, flags: u32, control: u32, _address: u64, _size: u64) {
    note_sync(1, flags, control);
}

/// Console pipeline syncs the host drops, by top and bottom of the pipe: calls, and those with flags or control
/// set (the fired counter that says whether a title relies on them; `TARPON_D3D12_INDIRECT_SCOPE` is exact
/// only against the title's barriers, not against these).
static SYNCS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

fn note_sync(kind: usize, flags: u32, control: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    SYNCS[kind].fetch_add(1, Relaxed);
    if flags != 0 || control != 0 {
        SYNCS[2 + kind].fetch_add(1, Relaxed);
    }
}

/// `[top, bottom, top with flags or control, bottom with flags or control]` since the last call.
pub(crate) fn take_syncs() -> [u64; 4] {
    std::array::from_fn(|i| SYNCS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    reset(this, allocator, pipeline)
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. Grand Theft Auto VI's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Ok(size) = usize::try_from(size) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(block) = Upload::new(size, align) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the base is already aligned or the block includes alignment padding.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(block);
    at
}

/// Memory [`allocate_upload`] hands out, zeroed, freed when the list is
/// reset. On Windows it lies in [4 GiB, 2^40), where translated shaders
/// find title memory by address (`crate::memory`; the console's GPU
/// addresses have 40 bits), and is a buffer of its own to the host copies
/// (`crate::shadow`), so its copy is exactly it.
struct Upload {
    #[cfg(windows)]
    at: usize,
    #[cfg(windows)]
    len: usize,
    #[cfg(not(windows))]
    block: Vec<u8>,
}

impl Upload {
    #[cfg(windows)]
    fn new(size: usize, align: usize) -> Option<Upload> {
        use windows_sys::Win32::System::{
            Memory::{
                MEM_ADDRESS_REQUIREMENTS, MEM_COMMIT, MEM_EXTENDED_PARAMETER, MEM_RESERVE,
                MemExtendedParameterAddressRequirements, PAGE_READWRITE, VirtualAlloc2,
            },
            SystemInformation::{GetSystemInfo, SYSTEM_INFO},
        };
        static PAGES: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
        let &(page, granularity) = PAGES.get_or_init(|| {
            let mut info = SYSTEM_INFO::default();
            // SAFETY: writable system information structure.
            unsafe { GetSystemInfo(&mut info) };
            (
                info.dwPageSize as usize,
                info.dwAllocationGranularity as usize,
            )
        });
        // With Alignment = 0, VirtualAlloc2 aligns its base to the system
        // allocation granularity. Keep padding only for greater alignments.
        let len = if align <= granularity {
            size.max(1)
        } else {
            size.checked_add(align)?
        };
        let span = len.checked_next_multiple_of(page)?;
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: (1usize << 32) as *mut _,
            HighestEndingAddress: ((1usize << 40) - 1) as *mut _,
            Alignment: 0,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // Watched like the title's pools: copies take only written pages.
        // SAFETY: a fresh allocation; the parameter points at `requirements`,
        // which outlives the call.
        let at = unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null(),
                span,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
                &mut parameter,
                1,
            )
        } as usize;
        if at == 0 {
            return None;
        }
        crate::shadow::register(at, at as u64, len as u64);
        UPLOADS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        UPLOADS[1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
        Some(Upload { at, len })
    }

    #[cfg(not(windows))]
    fn new(size: usize, align: usize) -> Option<Upload> {
        let len = size.checked_add(align)?;
        Some(Upload {
            block: vec![0; len],
        })
    }

    fn start(&self) -> *mut u8 {
        #[cfg(windows)]
        return self.at as *mut u8;
        #[cfg(not(windows))]
        return self.block.as_ptr().cast_mut();
    }
}

#[cfg(windows)]
impl Drop for Upload {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        crate::shadow::unregister(self.at, self.at as u64);
        UPLOADS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        UPLOADS[1].fetch_sub(self.len as u64, std::sync::atomic::Ordering::Relaxed);
        // Not guarded any more: memory allocated here next is new.
        crate::watch::title_memory_remapped(self.at, self.len);
        // SAFETY: our allocation; lists that still use its copy hold that.
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
    }
}

// SAFETY: plain memory, handed out once.
#[cfg(windows)]
unsafe impl Send for Upload {}

/// Live list upload blocks and their bytes (the statistics).
#[cfg(windows)]
pub(crate) static UPLOADS: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline; depth bounds, depth order and shading rate hints): any
/// arguments, nothing returned.
extern "system" fn ignored_state(_: This) {}

extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::DepthBounds(min, max));
    #[cfg(windows)]
    with_state(this, |list, s| s.set_depth_bounds(list, min, max));
    #[cfg(not(windows))]
    let _ = (this, min, max);
}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::Topology(topology));
        with_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::Cmd::Viewports(
            count,
            a.values(viewports, count)
        ));
        with_state(this, |list, s| s.viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::Cmd::Scissors(
            count,
            a.values(rects, count)
        ));
        with_state(this, |list, s| s.scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::Cmd::BlendFactor(a.values(factor, 1)));
        with_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::StencilRef(reference));
        with_state(this, |list, s| s.stencil_ref(list, reference));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::Cmd::Heaps(count, a.values(heaps, count)));
        with_state(this, |_, s| s.set_heaps(items(heaps, count)));
    }
    /// `ClearUnorderedAccessViewUint(GPU handle, CPU handle, resource,
    /// values, rectangle count, rectangles)`.
    pub(super) extern "system" fn clear_unordered_uint(
        this: This,
        _gpu: u64,
        cpu: u64,
        _resource: This,
        values: *const [u32; 4],
        count: u32,
        rects: *const RECT,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::defer::clear_uav(
            a, false, _gpu, cpu, _resource, values, count, rects
        ));
        clear_unordered(this, cpu, values, false, items(rects, count));
    }
    /// `ClearUnorderedAccessViewFloat`, the same with four floats.
    pub(super) extern "system" fn clear_unordered_float(
        this: This,
        _gpu: u64,
        cpu: u64,
        _resource: This,
        values: *const [u32; 4],
        count: u32,
        rects: *const RECT,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::defer::clear_uav(
            a, true, _gpu, cpu, _resource, values, count, rects
        ));
        clear_unordered(this, cpu, values, true, items(rects, count));
    }
    fn clear_unordered(this: This, cpu: u64, values: *const [u32; 4], float: bool, rects: &[RECT]) {
        // SAFETY: the title passes four values (null is tolerated).
        let Some(&values) = (unsafe { values.as_ref() }) else {
            return;
        };
        with_state(this, |list, s| {
            s.clear_unordered(list, cpu, values, float, rects);
        });
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::Table(true, slot, handle));
        with_state(this, |_, s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::Table(false, slot, handle));
        with_state(this, |_, s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::Constant(true, slot, value, offset));
        with_state(this, |_, s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::Constant(false, slot, value, offset));
        with_state(this, |_, s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::Cmd::Constants(
            true,
            slot,
            a.values(values, count),
            count,
            offset
        ));
        with_state(this, |_, s| {
            s.set_constants(true, slot, items(values, count), offset)
        });
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::Cmd::Constants(
            false,
            slot,
            a.values(values, count),
            count,
            offset
        ));
        with_state(this, |_, s| {
            s.set_constants(false, slot, items(values, count), offset)
        });
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::View(true, slot, address));
        with_state(this, |_, s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::View(false, slot, address));
        with_state(this, |_, s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::Cmd::IndexBuffer(a.values(view, 1)));
        // SAFETY: the title passes a view or null.
        with_state(this, |_, s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::Cmd::VertexBuffers(
            start,
            count,
            a.values(views, count)
        ));
        with_state(this, |_, s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |a| super::defer::targets(
            a, count, handles, one_range, depth
        ));
        let handles: Vec<u64> = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            (0..u64::from(count)).map(|i| first + 128 * i).collect()
        } else {
            items(handles, count).to_vec()
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::Draw(
            vertices,
            instances,
            first,
            first_instance
        ));
        super::count_draw();
        super::cut_for_timing(this, false);
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
        // Rectangles whose vertices a title copy on the GPU wrote earlier in
        // the segment are drawn from the next one, prepared once this one
        // ran (`HostList::ask_rects_cut`).
        if let Some(current) = super::host_list(this)
            && current.take_rects_cut()
        {
            super::split_before_cpu_copy(this, current).order_as_title_copy();
            with_state(this, |list, s| {
                s.draw(list, vertices, instances, first, first_instance)
            });
        }
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::Dispatch(x, y, z));
        super::count_dispatch();
        super::cut_for_timing(this, true);
        with_state(this, |list, s| s.dispatch(list, x, y, z));
    }
    /// `DispatchX` with its console flags (`State::dispatch_x`).
    pub(super) fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
        super::count_dispatch();
        super::cut_for_timing(this, true);
        with_state(this, |list, s| s.dispatch_x(list, x, y, z, flags));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6); the title's mesh
    /// programs take `x` groups only.
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::DispatchMesh(x, y, z));
        super::count_draw();
        if y * z != 1 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(x, y, z, "a mesh dispatch with y or z groups"));
        }
        super::cut_for_timing(this, false);
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::DispatchMeshX(
            x, _flags, indirect, _payload
        ));
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        super::cut_for_timing(this, false);
        with_state(this, |list, s| s.dispatch_mesh(list, x));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
        deferred!(this, |_| super::Cmd::DrawIndexed(
            indices,
            instances,
            first,
            base,
            first_instance
        ));
        super::count_draw();
        super::cut_for_timing(this, false);
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as clear_unordered_float;
    pub(super) use super::ignored_state as clear_unordered_uint;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    count_draw();
}

/// The byte range read by the supported single-argument host signatures.
/// Padded records are allowed, but each record must contain its argument.
fn indirect_record_bytes(args: &[[u32; 4]], stride: u32, max: u32) -> Option<u64> {
    let [[kind, ..]] = args else {
        return None;
    };
    let minimum = match *kind {
        0 => 16,            // draw
        1 => 20,            // indexed draw
        2 | 10 | 105 => 12, // dispatch, mesh, single-pass dispatch
        _ => return None,
    };
    (max != 0 && stride >= minimum && stride.is_multiple_of(4))
        .then(|| u64::from(stride) * u64::from(max))
}

/// Validate against the resource named by the call, not just a shadow
/// window which may also cover neighboring or overlapping allocations.
fn indirect_buffer_address(base: u64, width: u64, offset: u64, bytes: u64) -> Option<u64> {
    if bytes == 0 || !offset.is_multiple_of(4) || offset.checked_add(bytes)? > width {
        return None;
    }
    let address = base.checked_add(offset)?;
    address.checked_add(bytes)?;
    Some(address)
}

/// The title bytes of an `ExecuteIndirect`'s records as [`execute_indirect`]
/// finds them, if a clamp group pass can take it
/// (`crate::indirect::groupable`): one record, no count. For a group pass
/// seated at the start of a span (`HostList::seat_span_gate`).
#[cfg(windows)]
fn groupable_records(
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
) -> Option<(u64, u64)> {
    const DISPATCH: u32 = 2;
    const DISPATCH_SINGLE: u32 = 105;
    if !count.is_null() {
        return None;
    }
    let (stride, args) = crate::signature::layout(signature)?;
    let bytes = indirect_record_bytes(args, stride, max)?;
    let [[kind, ..]] = args else {
        return None;
    };
    let kind = if *kind == DISPATCH_SINGLE {
        DISPATCH
    } else {
        *kind
    };
    if !crate::indirect::groupable(kind, stride, max, false) {
        return None;
    }
    let address = crate::resource::buffer_bytes(arguments)
        .and_then(|(p, width)| indirect_buffer_address(p as u64, width, offset, bytes))?;
    Some((address, bytes))
}

#[cfg(windows)]
std::thread_local! {
    /// For the title barrier being translated (`defer`): the records of the
    /// span it opens that a clamp group pass could take
    /// ([`groupable_records`]), if the translation looked ahead.
    static SPAN_AHEAD: std::cell::RefCell<Option<Vec<(u64, u64)>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `f` (a title barrier's translation) with `ahead` as the records of
/// the span the barrier opens ([`SPAN_AHEAD`]).
#[cfg(windows)]
fn with_span_ahead<R>(ahead: Option<Vec<(u64, u64)>>, f: impl FnOnce() -> R) -> R {
    SPAN_AHEAD.with(|a| *a.borrow_mut() = ahead);
    let r = f();
    SPAN_AHEAD.with(|a| a.borrow_mut().take());
    r
}

/// Right after a title barrier that waits for every shader write before
/// it: a clamp group pass for the span it opens, if one is wanted
/// (`HostList::seat_span_gate`, `TARPON_INDIRECT_SPAN_GATE`), from the
/// span's records the list's translation found ahead (`defer`).
#[cfg(windows)]
fn seat_span_gate(this: This) {
    let Some(ahead) = SPAN_AHEAD.with(|a| a.borrow_mut().take()) else {
        return;
    };
    with_state(this, |list, s| {
        if list.seat_span_gate(&ahead) {
            s.forget_host_pipeline();
        }
    });
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. Grand Theft Auto VI's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::Indirect {
        signature,
        max,
        arguments,
        offset,
        count,
        count_offset
    });
    #[cfg(not(windows))]
    let _ = (this, count_offset);
    count_draw();
    if max == 0 {
        return;
    }
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    let address = indirect_record_bytes(args, stride, max).and_then(|bytes| {
        crate::resource::buffer_bytes(arguments)
            .and_then(|(p, width)| indirect_buffer_address(p as u64, width, offset, bytes))
    });
    #[cfg(windows)]
    let counter = crate::resource::buffer_bytes(count)
        .and_then(|(p, width)| indirect_buffer_address(p as u64, width, count_offset, 4));
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE {
            DISPATCH
        } else {
            *kind
        };
        use crate::draw::Indirect;
        let mut outcome = Indirect::NotRun;
        cut_for_timing(this, kind == DISPATCH);
        with_state(this, |list, s| {
            outcome = s.execute_indirect(list, (kind, stride, max), address, counter, true);
        });
        if outcome == Indirect::CutFirst {
            // Clamped inline in the same host list if no new one can be had.
            let previous = host_list(this);
            cut_for_clamp(this);
            retime_after_clamp_cut(this, previous, kind == DISPATCH);
            with_state(this, |list, s| {
                outcome = s.execute_indirect(list, (kind, stride, max), address, counter, false);
            });
        }
        ran = outcome == Indirect::Ran;
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: argument range valid {}, count range valid {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    count_dispatch();
}
/// Added to by every title thread (`crate::read_mostly::Counter`).
static DRAWS: crate::read_mostly::Counter = crate::read_mostly::Counter::new();
static DISPATCHES: crate::read_mostly::Counter = crate::read_mostly::Counter::new();

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

#[cfg(windows)]
fn barrier_groups_scoped_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        crate::switch::value_is_on(std::env::var_os("TARPON_BARRIER_GROUPS_SCOPED").as_deref())
    })
}

/// D3D12 `D3D12_BARRIER_ACCESS` read-only + `NO_ACCESS` bits (excludes `COMMON=0`
/// and all write bits).
const ENHANCED_READ_ONLY: u32 =
    0x1 | 0x2 | 0x4 | 0x20 | 0x40 | 0x400 | 0x1000 | 0x4000 | 0x1_0000 | 0x4_0000 | 0x8000_0000;

fn enhanced_access_read_only(access: u32) -> bool {
    access != 0 && (access & !ENHANCED_READ_ONLY) == 0
}

fn enhanced_header_noop(
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) -> bool {
    sync_before == 0
        || sync_after == 0
        || (enhanced_access_read_only(access_before) && enhanced_access_read_only(access_after))
}

#[derive(Debug, Default, PartialEq, Eq)]
struct GroupAction {
    needed: bool,
    has_texture: bool,
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
}

/// Inspects `D3D12_BARRIER_GROUP` headers (`[kind, num, ptr_lo, ptr_hi]`) to
/// skip pure no-op / read-only buffer/global groups and accumulate exact sync
/// and access masks when scoped enhanced barriers are enabled.
///
/// # Safety
/// Every non-null `ptr` in `groups` must point to `num` valid barrier structs
/// (`16` bytes for `GLOBAL`, `40` bytes for `BUFFER`).
unsafe fn classify_barrier_groups(groups: &[[u32; 4]]) -> GroupAction {
    let mut action = GroupAction::default();
    for &[kind, num, ptr_lo, ptr_hi] in groups {
        if num == 0 {
            continue;
        }
        let ptr = (u64::from(ptr_lo) | (u64::from(ptr_hi) << 32)) as *const u8;
        if ptr.is_null() {
            continue;
        }
        match kind {
            0 | 2 => {
                let stride = if kind == 0 { 16usize } else { 40usize };
                for i in 0..num as usize {
                    // SAFETY: caller guarantees `num` entries of `stride` bytes at `ptr`.
                    let [sb, sa, ab, aa] =
                        unsafe { ptr.add(i * stride).cast::<[u32; 4]>().read_unaligned() };
                    if !enhanced_header_noop(sb, sa, ab, aa) {
                        action.needed = true;
                        action.sync_before |= sb;
                        action.sync_after |= sa;
                        action.access_before |= ab;
                        action.access_after |= aa;
                    }
                }
            }
            _ => {
                action.needed = true;
                action.has_texture = true;
            }
        }
    }
    action
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |a| defer::barrier_groups(a, count, groups));
    #[cfg(windows)]
    if count > 0
        && let Some(list) = host_list(this)
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BARRIER_ACCESS, D3D12_BARRIER_SYNC};
        if groups.is_null() {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GroupCalls, 1);
            crate::backend::HostCommands::uav_barrier(list);
            list.sync_widened();
            seat_span_gate(this);
            return;
        }
        // SAFETY: the title passes `count` groups of 16 bytes: kind, count, pointer.
        let group_slice =
            unsafe { std::slice::from_raw_parts(groups.cast::<[u32; 4]>(), count as usize) };
        #[cfg(feature = "diagnostics")]
        {
            list.note_op(|| {
                format!(
                    "barrier groups {:?}",
                    group_slice.iter().map(|g| (g[0], g[1])).collect::<Vec<_>>()
                )
            });
            crate::copystat::add(
                crate::copystat::C::GroupBarriers,
                group_slice.iter().map(|g| u64::from(g[1])).sum(),
            );
        }
        let skip = barrier_skip_enabled();
        let scoped = barrier_groups_scoped_enabled();
        let action = (skip || scoped).then(|| {
            // SAFETY: `group_slice` comes from a valid title `Barrier` call.
            unsafe { classify_barrier_groups(group_slice) }
        });
        if skip && action.as_ref().is_some_and(|a| !a.needed) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GroupCalls, 1);
        let mut full = false;
        if scoped
            && let Some(action) = action.as_ref()
            && action.needed
            && !action.has_texture
            && let Some(cmd7) = &list.list7
        {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GroupScoped, 1);
            // SAFETY: `cmd7` is an open command list for this submission.
            unsafe {
                crate::host::global_barrier(
                    cmd7,
                    D3D12_BARRIER_SYNC(action.sync_before as i32),
                    D3D12_BARRIER_SYNC(action.sync_after as i32),
                    D3D12_BARRIER_ACCESS(action.access_before as i32),
                    D3D12_BARRIER_ACCESS(action.access_after as i32),
                );
            }
        } else {
            crate::backend::HostCommands::uav_barrier(list);
            full = true;
        }
        list.sync_widened();
        // A scoped barrier may not wait for every shader write.
        if full {
            seat_span_gate(this);
        }
    }
    #[cfg(not(windows))]
    let _ = (this, count, groups);
}

/// The bottom-of-pipe value writes `(address, value, flush, flags)`, 32 and
/// 64 bits: done when the list has run, as the GPU would. Flag 1 writes the
/// GPU timestamp instead (64-bit form), flag 2 the system timestamp.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::Write32(address, value, _flush, _flags));
    defer_write(this, address, Written::Value(u64::from(value)), 4);
}
pub(crate) extern "system" fn write64(
    this: This,
    address: u64,
    value: u64,
    _flush: u32,
    flags: u32,
) {
    let _title_split = crate::title_split::enter(crate::title_split::Kind::List);
    deferred!(this, |_| Cmd::Write64(address, value, _flush, flags));
    const GPU_TIMESTAMP: u32 = 1;
    const SYSTEM_TIMESTAMP: u32 = 2;
    let what = match flags {
        GPU_TIMESTAMP => Written::GpuTimestamp,
        SYSTEM_TIMESTAMP => Written::SystemTimestamp,
        _ => Written::Value(value),
    };
    defer_write(this, address, what, 8);
}

fn defer_write(this: This, address: u64, what: Written, bytes: usize) {
    if address == 0 {
        return;
    }
    #[cfg(windows)]
    if let Some(list) = host_list(this) {
        list.defer_write(address as *mut u8, what, bytes);
        return;
    }
    let _ = this;
    // Without a host GPU nothing runs later: write now.
    what.write(address as *mut u8, bytes);
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 52] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, depth_bounds as *const ()),              // 0x220
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait32 as *const ()),                    // 0x238 (newer 0x248)
    (72, wait64 as *const ()),                    // 0x240 (newer 0x250)
    (73, ignored_state as *const ()),             // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, ignored_state as *const ()),            // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 12] = [
    (53, state::clear_unordered_uint as *const ()), // 0x1a8
    (54, state::clear_unordered_float as *const ()), // 0x1b0
    (55, ignored_state as *const ()),               // 0x1b8 DiscardResource
    (28, query_mark as *const ()),                  // 0xe0 BeginQuery
    (29, query_mark as *const ()),                  // 0xe8 EndQuery
    (30, resolve_queries as *const ()),             // 0xf0
    (78, dispatch_x as *const ()),                  // 0x270
    (98, state::dispatch_mesh_x as *const ()),      // 0x310
    (99, driver_hint as *const ()),                 // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync_top as *const ()),
    (130, sync_bottom as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later (taken here as starting exactly at 0x1d8). Inferred from
/// Grand Theft Auto VI's call shapes: ExecuteIndirect 0x1e8, bottom-of-pipe
/// writes 0x238/0x240, waits 0x248/0x250, depth bounds 0x230, shading rate
/// 0x3f0/0x400, syncs 0x418/0x420, ResetX 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `(group count, groups)`, with 16-byte groups `(type, count, barriers)`
/// and 40-byte buffer barriers (title+0x95e0 builds them). 0x470 `(u64)`,
/// called from Grand Theft Auto VI's state flush with its result unused.
/// shortcut: 0x470's purpose is unknown; ignored until a title shows it
/// matters.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, ignored_state as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));

#[cfg(all(test, windows))]
pub(crate) fn has_newer_table(list: This) -> bool {
    // SAFETY: one of our lists; its first field is the table. The device
    // tests can switch layouts, so use this list's table.
    let table = unsafe { *list.cast::<*const *const ()>() };
    table == NEWER_LIST_FUNCTIONS.0.as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    use crate::backend::HostMemory;
    use crate::object::slot;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tracing::{Event, Metadata, Subscriber, span};

    struct PipelineBinds(Arc<AtomicUsize>);

    impl Subscriber for PipelineBinds {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.is_event()
                && metadata.target() == "tarpon_gpu::pipeline"
                && metadata.fields().field("pipeline").is_some()
                && metadata.fields().field("frame").is_some()
        }

        fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
            unreachable!()
        }

        fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
        fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
        fn enter(&self, _: &span::Id) {}
        fn exit(&self, _: &span::Id) {}

        fn event(&self, event: &Event<'_>) {
            if self.enabled(event.metadata()) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[test]
    fn lists_bind_the_initial_pipeline_on_creation() {
        use crate::pipeline::{ComputeHead, create_compute};

        // A synthetic compute description matching the public ABI.
        #[repr(C)]
        struct ComputeDesc {
            root: This,
            code: *const u8,
            size: usize,
        }

        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let desc = ListDesc {
            kind: 0,
            flags: 0,
            nodes: 0,
            barrier_batch: 0,
        };
        let bytes = [0xa5, 0xb6, 0xc7];
        let compute = ComputeDesc {
            root: null,
            code: bytes.as_ptr(),
            size: bytes.len(),
        };
        let compute = std::ptr::from_ref(&compute).cast::<ComputeHead>();
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let binds = Arc::new(AtomicUsize::new(0));
        let subscriber = tracing::Dispatch::new(PipelineBinds(binds.clone()));

        tracing::dispatcher::with_default(&subscriber, || {
            for console in [false, true] {
                let create = |pipeline, out| {
                    if console {
                        create_list_x(null, &desc, allocator, pipeline, &LIST_IIDS[1], out)
                    } else {
                        create_list(null, 0, 0, allocator, pipeline, &LIST_IIDS[1], out)
                    }
                };
                let mut pipeline = null;
                let mut list = null;
                assert_eq!(
                    create_compute(null, compute, &PAGEABLE_IIDS[0], &mut pipeline),
                    S_OK
                );
                let before = binds.load(Ordering::Relaxed);

                assert_eq!(create(null, &mut list), S_OK);
                assert_eq!(binds.load(Ordering::Relaxed), before);
                assert_eq!(release(list), 0);

                assert_eq!(create(pipeline, &mut list), S_OK);
                assert_eq!(binds.load(Ordering::Relaxed), before + 1);
                assert_eq!(release(list), 0);
                assert_eq!(release(pipeline), 0);
            }
        });
        assert_eq!(release(allocator), 0);
    }

    /// ClearUnorderedAccessViewUint/Float and DiscardResource come before
    /// the methods newer lists insert: the AMD upscaler calls them there.
    ///
    /// Entries are compared with entries of the same tables, not with a
    /// function's address taken here: Rust does not promise a function one
    /// address, and a test binary carried two copies of the empty
    /// `ignored_state` (ThinLTO, `.llvm.*` suffixes), the table naming one
    /// and this test the other, though the entry was right. Every function
    /// a table's initializer names resolves to one symbol in that static.
    #[test]
    fn unordered_access_clears_have_the_same_slots_in_both_layouts() {
        let [older, newer] = [&LIST_FUNCTIONS.0, &NEWER_LIST_FUNCTIONS.0];
        for at in [0x1a8, 0x1b0, 0x1b8] {
            assert!(!older[at / 8].is_null(), "{at:#x}");
            assert_eq!(
                older[at / 8],
                newer[at / 8],
                "{at:#x}: the same method in both layouts"
            );
        }
        for table in [older, newer] {
            // DiscardResource is ignored, as the compute root signature (0x108) is.
            assert_eq!(table[0x1b8 / 8], table[0x108 / 8]);
            // The clears are not (off Windows they are, having no host).
            #[cfg(windows)]
            for at in [0x1a8, 0x1b0] {
                assert_ne!(
                    table[at / 8],
                    table[0x108 / 8],
                    "{at:#x} is a clear, not ignored"
                );
            }
        }
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as Grand Theft Auto VI asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, below 2^40 (where
        // shaders find title memory), gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        #[cfg(windows)]
        assert!((1 << 32..1 << 40).contains(&(p as usize)), "{p:p}");
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(
            allocate_upload(list, 8, 0x30).is_null(),
            "not a power of two"
        );
        assert_eq!(reset(list, allocator, null), S_OK);
        assert!(
            // SAFETY: the list is ours.
            unsafe { &(*list.cast::<List>()).uploads }
                .lock()
                .unwrap()
                .is_empty()
        );
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    #[test]
    fn indirect_single_argument_records_use_their_declared_stride() {
        for (kind, stride) in [(0, 16), (1, 20), (2, 12), (10, 12), (105, 12)] {
            let args = [[kind, 0, 0, 0]];
            assert_eq!(
                indirect_record_bytes(&args, stride, 1),
                Some(u64::from(stride))
            );
            assert_eq!(
                indirect_record_bytes(&args, stride + 4, 3),
                Some(u64::from(stride + 4) * 3)
            );
            assert_eq!(indirect_record_bytes(&args, stride - 4, 1), None);
            assert_eq!(indirect_record_bytes(&args, stride + 1, 1), None);
            assert_eq!(indirect_record_bytes(&args, stride, 0), None);
        }
        assert_eq!(indirect_record_bytes(&[], 12, 1), None);
        assert_eq!(indirect_record_bytes(&[[999, 0, 0, 0]], 12, 1), None);
        assert_eq!(indirect_record_bytes(&[[2, 0, 0, 0]; 2], 24, 1), None);
        let large = u32::MAX - 3;
        assert_eq!(
            indirect_record_bytes(&[[2, 0, 0, 0]], large, u32::MAX),
            Some(u64::from(large) * u64::from(u32::MAX))
        );
    }

    #[test]
    fn indirect_argument_and_count_ranges_stay_inside_the_named_buffer() {
        let base = 0x1000;
        // Three padded 16-byte records at an offset of 16.
        assert_eq!(indirect_buffer_address(base, 64, 16, 48), Some(0x1010));
        assert_eq!(indirect_buffer_address(base, 64, 20, 48), None);
        // The last dword of a count buffer is valid; the next is not.
        assert_eq!(indirect_buffer_address(base, 64, 60, 4), Some(0x103c));
        assert_eq!(indirect_buffer_address(base, 64, 64, 4), None);
        assert_eq!(indirect_buffer_address(base, 63, 60, 4), None);
        assert_eq!(indirect_buffer_address(base, 64, 1, 4), None);
        assert_eq!(indirect_buffer_address(base, 64, 0, 0), None);
        assert_eq!(
            indirect_buffer_address(base, u64::MAX, u64::MAX - 3, 4),
            None
        );
        assert_eq!(indirect_buffer_address(u64::MAX - 3, 64, 4, 4), None);
        assert_eq!(indirect_buffer_address(u64::MAX - 7, 64, 4, 4), None);
    }

    #[test]
    fn indirect_method_keeps_both_console_list_slots() {
        let method = execute_indirect as *const ();
        assert_eq!(list_table(false)[59], method);
        assert_eq!(list_table(true)[61], method);
    }

    /// An offset near `u64::MAX` must not overflow and write outside the
    /// query destination buffer.
    #[test]
    fn resolve_queries_rejects_overflowing_offset() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let buffer = crate::resource::test_buffer(64);
        // Used to overflow `offset + count * 8` (panic in debug, wrap in release).
        resolve_queries(list, null, 0, 0, 2, buffer, u64::MAX - 8);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        for object in [buffer, list, allocator] {
            assert_eq!(release(object), 0);
        }
    }

    /// Transitions between two read-only states are told from those that
    /// write, from common, and from other barrier kinds.
    #[test]
    fn read_only_transitions_need_both_states_read_only() {
        const COMMON: u32 = 0;
        const INDEX: u32 = 0x2;
        const UNORDERED: u32 = 0x8;
        const NON_PIXEL: u32 = 0x40;
        const PIXEL: u32 = 0x80;
        const COPY_DEST: u32 = 0x400;
        const GENERIC_READ: u32 = 0xac3;
        // The console's compression hints live above the PC bits.
        const HINT: u32 = 1 << 26;
        let transition = |kind, before: u32, after: u32| Barrier {
            kind,
            flags: 0,
            first: 8 as This,
            second: 0xffff_ffff | (u64::from(before) << 32),
            last: u64::from(after),
        };
        assert!(read_only_transition(&transition(0, NON_PIXEL, PIXEL)));
        let both = |before, after| read_only_transition(&transition(0, before, after));
        assert!(both(GENERIC_READ, INDEX | PIXEL));
        assert!(both(NON_PIXEL | HINT, PIXEL));
        assert!(!read_only_transition(&transition(0, UNORDERED, PIXEL)));
        assert!(!read_only_transition(&transition(0, PIXEL, UNORDERED)));
        assert!(!read_only_transition(&transition(0, NON_PIXEL, COPY_DEST)));
        assert!(!read_only_transition(&transition(0, COMMON, PIXEL)));
        assert!(!read_only_transition(&transition(0, NON_PIXEL, COMMON)));
        assert!(!read_only_transition(&transition(2, NON_PIXEL, PIXEL)));
        assert!(!read_only_transition(&UAV_BARRIER));
    }

    #[test]
    fn buffer_barrier_skippable_covers_read_only_and_begin_only() {
        let mut split_begin = Barrier {
            kind: 0,
            flags: 1, // BEGIN_ONLY
            first: 8 as This,
            second: 0xffff_ffff | (0x8u64 << 32), // UNORDERED_ACCESS -> PIXEL
            last: 0x80,
        };
        assert!(buffer_barrier_skippable(&split_begin));
        split_begin.flags = 2; // END_ONLY
        assert!(!buffer_barrier_skippable(&split_begin));
        assert!(!buffer_barrier_skippable(&UAV_BARRIER));
        let ro = Barrier {
            kind: 0,
            flags: 0,
            first: 8 as This,
            second: 0xffff_ffff | (0x40u64 << 32),
            last: 0x80,
        };
        assert!(buffer_barrier_skippable(&ro));
    }

    #[test]
    fn enhanced_barrier_groups_filter_noops_and_accumulate_masks() {
        let make_group = |kind: u32, num: u32, ptr: *const u8| -> [u32; 4] {
            let p = ptr as u64;
            [kind, num, p as u32, (p >> 32) as u32]
        };

        // 1. No-op sync=0 and read-only->read-only global & buffer barriers are skipped.
        let global_ro: [[u32; 4]; 2] = [
            [0, 0x4, 0x8, 0x20],    // sync_before == 0 -> no-op
            [0x4, 0x8, 0x20, 0x40], // SHADER_RESOURCE -> CONSTANT_BUFFER/INDEX -> read-only
        ];
        let mut buf_ro = [0u32; 10]; // 40 bytes
        buf_ro[..4].copy_from_slice(&[0x4, 0x8, 0x8000_0000, 0x20]); // NO_ACCESS -> SRV
        let ro_groups = [
            make_group(0, 2, global_ro.as_ptr().cast()),
            make_group(2, 1, buf_ro.as_ptr().cast()),
        ];
        let ro_got = unsafe {
            // SAFETY: valid test arrays.
            classify_barrier_groups(&ro_groups)
        };
        assert_eq!(ro_got, GroupAction::default());

        // 2. Active write->read buffer + global barriers accumulate masks without texture flag.
        let mut buf_rw = [0u32; 10];
        buf_rw[..4].copy_from_slice(&[0x40, 0x20, 0x10, 0x20]); // COMPUTE->PIXEL, UAV->SRV
        let global_rw: [[u32; 4]; 1] = [[0x4, 0x8, 0x10, 0x10]];
        let rw_groups = [
            make_group(2, 1, buf_rw.as_ptr().cast()),
            make_group(0, 1, global_rw.as_ptr().cast()),
        ];
        let rw_got = unsafe {
            // SAFETY: valid test arrays.
            classify_barrier_groups(&rw_groups)
        };
        assert_eq!(
            rw_got,
            GroupAction {
                needed: true,
                has_texture: false,
                sync_before: 0x44,
                sync_after: 0x28,
                access_before: 0x10,
                access_after: 0x30,
            }
        );

        // 3. Texture group conservatively marks needed + has_texture.
        let dummy = [0u32; 16];
        let tex_groups = [make_group(1, 1, dummy.as_ptr().cast())];
        // SAFETY: kind 1 does not dereference pointer in classify_barrier_groups.
        assert!(unsafe { classify_barrier_groups(&tex_groups) }.has_texture);
    }

    #[test]
    fn buffer_uav_skip_is_opt_in() {
        assert!(should_emit_buffer_uav(true, false, false));
        assert!(!should_emit_buffer_uav(true, false, true));
        assert!(should_emit_buffer_uav(true, true, true));
        assert!(!should_emit_buffer_uav(false, false, true));
    }

    /// List-owned upload/scratch memory (`allocate_upload`) submitted on a held
    /// queue must stay mapped and GPU-readable across both an immediate list
    /// `Reset` (while reusing the list for a second distinct upload batch) and
    /// an immediate `Release`, and then be freed once both batches finish on
    /// the host GPU.
    #[cfg(windows)]
    #[test]
    fn allocate_upload_survives_early_reset_and_release_while_held_on_gpu() {
        // The uploads are freed as the host lists are reset: with the bury lag
        // they wait that many submissions, so this checks the lag-free case.
        crate::host::with_bury_lag(0, allocate_upload_survives_early_reset_body);
    }

    #[cfg(windows)]
    fn allocate_upload_survives_early_reset_body() {
        let Some(host) = crate::host::host() else {
            assert!(
                std::env::var_os("TARPON_REQUIRE_GPU_TESTS").is_none(),
                "a real D3D12 device is required to verify held upload lifetime"
            );
            return;
        };
        // Synchronous, and not while another test runs Flight-1: what it
        // checks right after submitting assumes the submission has run.
        let _mode = crate::host::ModeGuard::new(false, false);
        let null = std::ptr::null();
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);

        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 2, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        assert_eq!(
            create_list(null, 0, 2, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let qdesc = crate::queue::QueueDesc::compute();
        let mut queue = null;
        assert_eq!(
            crate::queue::create(null, &qdesc, &crate::queue::QUEUE_IID, &mut queue),
            S_OK
        );

        let (dst1_buf, dst1_cpu) = host.shared_buffer(256).unwrap();
        let (dst2_buf, dst2_cpu) = host.shared_buffer(256).unwrap();
        // SAFETY: newly allocated mapped shared buffers of 256 bytes each.
        unsafe {
            std::ptr::write_bytes(dst1_cpu, 0, 256);
            std::ptr::write_bytes(dst2_cpu, 0, 256);
        }

        let flag = Box::new(std::sync::atomic::AtomicU64::new(0));
        let flag_addr = std::ptr::from_ref(&*flag) as u64;
        const GREATER_EQUAL: u32 = 7;

        // Batch 1: allocate upload memory, write pattern 1, gate on `flag >= 1`,
        // copy upload shadow -> dst1 on the host GPU, submit (held), then Reset immediately.
        let p1 = allocate_upload(list, 256, 64);
        assert!(!p1.is_null() && (p1 as usize).is_multiple_of(64));
        for i in 0..64u32 {
            // SAFETY: 256 bytes were allocated at `p1`.
            unsafe {
                p1.cast::<u32>()
                    .add(i as usize)
                    .write_volatile(0xA1B2_0000 + i)
            };
        }
        let s1 = crate::shadow::find(p1 as u64, 256).expect("upload 1 registered in shadow");
        let r1 = s1.range();
        wait64(list, flag_addr, GREATER_EQUAL, 1, 0);
        {
            let h1 = host_list(list).expect("host list for batch 1");
            s1.refresh(h1, p1 as u64, 256);
            let off1 = (p1 as u64) - s1.range().0;
            // SAFETY: open host list, valid buffers of at least 256 bytes.
            unsafe {
                h1.list
                    .CopyBufferRegion(&dst1_buf, 0, &s1.buffer, off1, 256)
            };
            h1.keep(&dst1_buf);
        }
        drop(s1);
        assert_eq!(close(list), S_OK);
        crate::queue::submit_one(queue, list);

        // Still held: dst1 must still be zero, and resetting `list` must transfer
        // upload 1 to the held HostList rather than freeing it.
        // SAFETY: mapped readback buffer.
        assert_eq!(unsafe { dst1_cpu.cast::<u32>().read_volatile() }, 0);
        assert_eq!(reset(list, allocator, null), S_OK);
        assert!(
            crate::shadow::find(p1 as u64, 256).is_some(),
            "upload 1 must stay registered and mapped after early Reset while held"
        );

        // Batch 2: reuse the SAME command list while Batch 1 is still held,
        // allocate a second distinct upload block, write pattern 2, copy -> dst2,
        // submit (queued behind Batch 1), then Release the list immediately.
        let p2 = allocate_upload(list, 256, 64);
        assert!(!p2.is_null() && p2 != p1 && (p2 as usize).is_multiple_of(64));
        for i in 0..64u32 {
            // SAFETY: 256 bytes were allocated at `p2`.
            unsafe {
                p2.cast::<u32>()
                    .add(i as usize)
                    .write_volatile(0xC3D4_0000 + i)
            };
        }
        let s2 = crate::shadow::find(p2 as u64, 256).expect("upload 2 registered in shadow");
        let r2 = s2.range();
        {
            let h2 = host_list(list).expect("host list for batch 2");
            s2.refresh(h2, p2 as u64, 256);
            let off2 = (p2 as u64) - s2.range().0;
            // SAFETY: open host list, valid buffers of at least 256 bytes.
            unsafe {
                h2.list
                    .CopyBufferRegion(&dst2_buf, 0, &s2.buffer, off2, 256)
            };
            h2.keep(&dst2_buf);
        }
        drop(s2);
        assert_eq!(close(list), S_OK);
        crate::queue::submit_one(queue, list);
        assert_eq!(release(list), 0);
        assert!(
            crate::shadow::find(p1 as u64, 256).is_some()
                && crate::shadow::find(p2 as u64, 256).is_some(),
            "both uploads must stay registered and mapped after early Reset + Release while held"
        );

        // Satisfy the wait and pump: both batches run on the live host GPU.
        flag.store(1, Ordering::Release);
        crate::queue::pump_held(crate::queue::Why::Submission);

        // SAFETY: GPU execution finished synchronously inside pump_held; dst1_cpu is mapped for 64 u32s.
        let got1 = unsafe { std::slice::from_raw_parts(dst1_cpu.cast::<u32>(), 64) };
        // SAFETY: GPU execution finished synchronously inside pump_held; dst2_cpu is mapped for 64 u32s.
        let got2 = unsafe { std::slice::from_raw_parts(dst2_cpu.cast::<u32>(), 64) };
        for i in 0..64u32 {
            assert_eq!(
                got1[i as usize],
                0xA1B2_0000 + i,
                "batch 1 word {i} corrupted"
            );
            assert_eq!(
                got2[i as usize],
                0xC3D4_0000 + i,
                "batch 2 word {i} corrupted"
            );
        }
        // The finished batches, uploads included, are dropped on the
        // release thread, behind what other tests retired.
        crate::host::wait_for_releases();
        // Freed, their addresses can go to a test running beside this one, so
        // only the uploads' own copies must be gone.
        let gone =
            |p: *mut u8, r| crate::shadow::find(p as u64, 256).is_none_or(|s| s.range() != r);
        assert!(
            gone(p1, r1) && gone(p2, r2),
            "both uploads must be unregistered and freed once held lists finish"
        );

        assert_eq!(release(queue), 0);
        assert_eq!(release(allocator), 0);
    }

    #[cfg(windows)]
    #[test]
    fn list_upload_respects_windows_commit_granularity() {
        let (page, granularity) = upload_page_sizes();
        let upload = Upload::new(page, granularity).expect("page-sized upload");
        assert!((upload.start() as usize).is_multiple_of(granularity));
        assert_eq!(upload_commit(upload.start()), page);
        let empty = Upload::new(0, 16).expect("zero-byte upload");
        assert_eq!(upload_commit(empty.start()), page);
        assert!(Upload::new(usize::MAX, 16).is_none());
        assert!(Upload::new(usize::MAX, granularity * 2).is_none());
    }

    #[cfg(windows)]
    fn upload_page_sizes() -> (usize, usize) {
        use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

        let mut info = SYSTEM_INFO::default();
        // SAFETY: writable system information structure.
        unsafe { GetSystemInfo(&mut info) };
        (
            info.dwPageSize as usize,
            info.dwAllocationGranularity as usize,
        )
    }

    #[cfg(windows)]
    fn upload_commit(at: *const u8) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };

        let query = |at| {
            let mut result = MEMORY_BASIC_INFORMATION::default();
            // SAFETY: queries address metadata without accessing its contents.
            let len = unsafe { VirtualQuery(at, &mut result, size_of_val(&result)) };
            assert_eq!(len, size_of_val(&result));
            assert_eq!(result.State, MEM_COMMIT);
            result
        };
        query(query(at.cast()).AllocationBase).RegionSize
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires a real D3D12 device and a GPU readback"]
    fn list_upload_commits_only_its_required_extent() {
        let host = crate::host::host().expect("a real D3D12 device is required");
        let _mode = crate::host::ModeGuard::new(false, false);
        let (page, granularity) = upload_page_sizes();
        let cases = [
            ("page boundary", page, 64, page),
            ("allocation boundary", granularity, granularity, granularity),
            ("partial page", 257, 16, page),
            (
                "large alignment",
                granularity,
                2 * granularity,
                3 * granularity,
            ),
        ];

        let null = std::ptr::null();
        let mut allocator = null;
        let mut list = null;
        let mut queue = null;
        assert_eq!(
            create_allocator(null, 2, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        assert_eq!(
            create_list(null, 0, 2, allocator, null, &LIST_IIDS[1], &mut list),
            S_OK
        );
        let queue_desc = crate::queue::QueueDesc::compute();
        assert_eq!(
            crate::queue::create(null, &queue_desc, &crate::queue::QUEUE_IID, &mut queue),
            S_OK
        );
        let host_list = host_list(list).expect("real command list");
        let useful = cases.iter().map(|(_, bytes, _, _)| bytes).sum::<usize>();
        let (dst, mapped) = host
            .shared_buffer(useful as u64)
            .expect("mapped GPU destination");
        // SAFETY: mapped address of the live destination, of length `useful`.
        unsafe { mapped.write_bytes(0x5a, useful) };
        let mut expected = Vec::with_capacity(useful);
        let mut measured = Vec::new();

        for (n, (case, size, alignment, wanted_commit)) in cases.into_iter().enumerate() {
            let title = allocate_upload(list, size as u64, alignment as u64);
            assert!(!title.is_null(), "{case} must allocate");
            assert!((title as usize).is_multiple_of(alignment));
            assert!((1 << 32..(1 << 40) - size).contains(&(title as usize)));
            let committed = upload_commit(title);
            // SAFETY: the returned aligned upload exposes the requested writable bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(title, size) };
            assert!(bytes.iter().all(|&x| x == 0), "{case} must start zeroed");
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = ((n * 43 + i * 17 + (i / 32)) % 251) as u8;
            }
            let offset = expected.len() as u64;
            expected.extend_from_slice(bytes);
            let shadow =
                crate::shadow::find(title as u64, size as u64).expect("registered title upload");
            let source = title as u64 - shadow.range().0;
            assert!(shadow.refresh(host_list, title as u64, size as u64));
            // SAFETY: the list is open; the exact requested GPU copy ranges fit the retained buffers.
            let backing = unsafe {
                host_list
                    .list
                    .CopyBufferRegion(&dst, offset, &shadow.buffer, source, size as u64);
                shadow.buffer.GetDesc().Width
            };
            let wanted_backing = if alignment <= granularity {
                size
            } else {
                size + alignment
            };
            measured.push((
                case,
                size,
                committed,
                wanted_commit,
                backing,
                wanted_backing.next_multiple_of(1 << 16) as u64,
            ));
        }

        host_list.keep(&dst);
        assert_eq!(close(list), S_OK);
        crate::queue::submit_one(queue, list);
        // SAFETY: synchronous title submission is complete, with the retained destination still mapped.
        let actual = unsafe { std::slice::from_raw_parts(mapped, useful) };
        assert!(actual == expected, "GPU copied different useful bytes");
        // SAFETY: querying the live D3D12 device after submission.
        unsafe { host.device.GetDeviceRemovedReason() }
            .expect("GPU submission completed without device removal");
        eprintln!(
            "Checked {useful} useful GPU bytes, Windows page {page}, allocation granularity {granularity}"
        );
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(queue), 0);
        assert_eq!(release(allocator), 0);

        let mut differs = false;
        for (case, size, committed, wanted_commit, backing, wanted_backing) in measured {
            eprintln!(
                "{case}: useful {size}, committed {committed} (expected {wanted_commit}), D3D12 backing {backing} (expected {wanted_backing})"
            );
            differs |= (committed, backing) != (wanted_commit, wanted_backing);
        }
        assert!(!differs, "upload memory exceeds the required extent");
    }

    /// A stand-in host list for `restart_hosts` (tests).
    struct FakeHost {
        id: u32,
        reset: std::sync::atomic::AtomicBool,
    }

    fn fake_host(id: u32) -> FakeHost {
        FakeHost {
            id,
            reset: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Held slots are replaced with the fresh lists, the used kept slots
    /// are reset, the rest are left alone, and the last held slot's old
    /// list comes back for the queue that holds it.
    #[test]
    fn restart_replaces_held_slots_and_returns_the_last_held_one() {
        let mut hosts: Vec<Arc<FakeHost>> = (0..4).map(|id| Arc::new(fake_host(id))).collect();
        // A queue still holds slots 0 and 2.
        let held0 = hosts[0].clone();
        let held2 = hosts[2].clone();
        let mut next = 100;
        let left = restart_hosts(
            &mut hosts,
            1,
            || -> Result<Arc<FakeHost>, ()> {
                let id = next;
                next += 1;
                Ok(Arc::new(fake_host(id)))
            },
            |h| h.reset.store(true, Ordering::Relaxed),
        )
        .unwrap()
        .unwrap();
        assert!(Arc::ptr_eq(&left, &held2));
        assert_eq!(hosts[0].id, 100, "held slot 0 replaced");
        assert!(
            hosts[1].reset.load(Ordering::Relaxed),
            "used, unheld slot 1 reset"
        );
        assert_eq!(hosts[2].id, 101, "held slot 2 replaced");
        assert!(
            !hosts[3].reset.load(Ordering::Relaxed),
            "past `used`, unheld slot 3 untouched"
        );
        assert_eq!(hosts[3].id, 3);
        // Slot 0's old list is gone (only the queue's clone remains); slot
        // 2's is kept alive by the queue's clone and the returned `left`.
        assert_eq!(Arc::strong_count(&held0), 1);
        assert_eq!(Arc::strong_count(&held2), 2);
    }

    /// If any replacement cannot be made, nothing is mutated: every slot
    /// keeps its list (a held segment keeps the one the queue will still
    /// run), no kept slot is reset, and the error comes back — so the
    /// caller drops no upload memory while a held segment can read it.
    #[test]
    fn restart_failure_leaves_every_slot_untouched() {
        let mut hosts: Vec<Arc<FakeHost>> = (0..3).map(|id| Arc::new(fake_host(id))).collect();
        // Slot identity, snapshotted without holding any of the lists.
        let original: Vec<std::sync::Weak<FakeHost>> = hosts.iter().map(Arc::downgrade).collect();
        // A queue still holds slots 0 and 2; slot 1 is unheld.
        let held0 = hosts[0].clone();
        let held2 = hosts[2].clone();
        assert_eq!(
            hosts.iter().map(Arc::strong_count).collect::<Vec<_>>(),
            [2, 1, 2],
            "slot 0 held, slot 1 unheld, slot 2 held"
        );
        let mut calls = 0;
        let result = restart_hosts(
            &mut hosts,
            2,
            || -> Result<Arc<FakeHost>, ()> {
                calls += 1;
                // The second held slot's (slot 2's) replacement fails.
                if calls < 2 {
                    Ok(Arc::new(fake_host(100 + calls)))
                } else {
                    Err(())
                }
            },
            |h| h.reset.store(true, Ordering::Relaxed),
        );
        assert!(result.is_err());
        assert_eq!(
            calls, 2,
            "every held slot's replacement was attempted first"
        );
        assert!(
            hosts
                .iter()
                .zip(&original)
                .all(|(a, b)| b.upgrade().is_some_and(|o| Arc::ptr_eq(a, &o))),
            "no slot was mutated, not even the one whose replacement was made"
        );
        assert!(
            !hosts.iter().any(|h| h.reset.load(Ordering::Relaxed)),
            "no kept slot was reset"
        );
        assert!(
            !hosts[1].reset.load(Ordering::Relaxed),
            "the unheld slot 1 is not reset on failure"
        );
        assert!(Arc::ptr_eq(&hosts[0], &held0) && Arc::ptr_eq(&hosts[2], &held2));
    }
}
