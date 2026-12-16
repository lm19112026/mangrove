//! Texture staging behind a flight in the air
//! (`TARPON_STAGING_BEHIND=check|1`, off by default).
//!
//! A submission's lists read some textures through tables; their staging
//! (`crate::texture::Staging::refresh`: the pages of title memory that
//! changed, read and detiled on the CPU) runs first in the preparation. Where
//! a texture's title memory meets what a flight in the air writes at its
//! landing, the preparation used to land that flight first
//! (`Early::CpuRead`), so the rest of the preparation (list steps, encoding)
//! ran while the GPU idled. The overlap is real, the work is small: a frame
//! stages about 0.2 MB.
//!
//! With `=1` such textures (the "late" ones) are not staged while the flight
//! is in the air. They are queued on the newest flight in the air with the
//! state each is in on the GPU then; the preparation goes on, and the new
//! flight is launched with the GPU wait for that landing (as for queued
//! fills, [`super::cpu_reads`]). The landing, after its copy-back and its
//! queued fills and before it signals, stages them ([`run`]): the tracker
//! now knows what the copy-back wrote, so the refresh reads exactly the
//! bytes a landing first would have read, and the new flight's GPU starts
//! after the copies.
//!
//! The copies run on a queue of our own, and the landing waits on the CPU for
//! them: the host queue is blocked at the head of the new flight by that very
//! landing wait, so a list given to it now would never run. The list moves
//! each texture it uploads from the state found to the copy destination and
//! back, and leaves the others alone, so the new flight's preludes, which were
//! made from those states at its preparation, stay valid.
//!
//! The textures the heaps of the submission's lists view (bindless reads) that
//! meet the writes are queued the same way (`bindless::collect_checked_work`
//! collects them instead of failing): they are read by shaders of the new
//! flight, which waits for the landing on the GPU, and by nothing else.
//!
//! Anything not placed this way lands the flight, as before: writes at
//! unknown addresses, the heap worker, and a title copy over a queued
//! texture's memory.
//!
//! With `=check` nothing changes: the frame line says how many textures met
//! what the flights write, how many of them had changed pages already, which
//! kinds (dimension and format), how many bytes of memory they cover, and how
//! many preparations were held by staging alone.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::CreateEventW;
use windows::core::Interface;

use crate::backend::{HostGpu, HostTextures, TextureState};
use crate::host::{Host, HostList};

/// The modes of `TARPON_STAGING_BEHIND`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// Counts what would change, changes nothing.
    Check,
    On,
}

/// The mode a value of `TARPON_STAGING_BEHIND` asks for.
pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("check") => Mode::Check,
        Some("0") | Some("") | None => Mode::Off,
        Some(_) => Mode::On,
    }
}

/// Tests: 0 as the environment says, else `1 + Mode as u8`.
#[cfg(test)]
pub(crate) static TEST_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The mode (needs Flight-1 with `TARPON_PREP_AHEAD=ranges`, and
/// `TARPON_FLIGHTS_OVERLAP=1` or `TARPON_CPU_READS_BEHIND=1` for the
/// flight behind to wait for the landing on the GPU).
pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    match TEST_MODE.load(Ordering::Acquire) {
        1 => return Mode::Off,
        2 => return Mode::Check,
        3 => return Mode::On,
        _ => {}
    }
    // The effect ledger carries these reads: `TARPON_FLIGHT_LEDGER` on is as `=1` here.
    if super::ledger::active() {
        return Mode::On;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("TARPON_STAGING_BEHIND").ok().as_deref());
        match mode {
            Mode::Off => {}
            Mode::Check => tracing::info!(
                "TARPON_STAGING_BEHIND=check: texture staging that meets what a flight in the air writes is \
                 counted by kind, nothing changes"
            ),
            Mode::On => tracing::info!(
                "TARPON_STAGING_BEHIND=1: texture staging that meets what a flight in the air writes runs at \
                 its landing; the new flight waits for that landing on the GPU"
            ),
        }
        mode
    })
}

/// `=1`.
pub(crate) fn on() -> bool {
    mode() == Mode::On
}

/// Tests: 0 as the environment says, 1 off, 2 on (`TARPON_STAGING_WRITTEN`).
#[cfg(test)]
pub(crate) static TEST_WRITTEN: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `TARPON_STAGING_WRITTEN=1` (off by default; acts with `=1` of this
/// module's switch or the effect ledger): of the textures a preparation
/// would queue for the landing of the flight in the air, those whose
/// tracked pages had already changed before that landing are staged by the
/// preparation itself, as any other texture, into the new flight's upload
/// list. They are queued all the same, marked so ([`PrepStaged`]): the
/// landing only asks their trackers whether its own writes changed a page
/// since, and only then refreshes them, and detiles the subresources the
/// upload list copies again into the very staging space it copies from
/// ([`crate::texture::Staging::redetile`]); the new flight's GPU, which
/// waits for the landing, copies the bytes as they are after it. What the
/// landing stages is so narrowed to what its own writes changed: the title's
/// stores, streamed bytes and earlier writes are staged before the flight
/// lands, where the GPU is still busy with it.
pub(crate) fn written_only() -> bool {
    #[cfg(test)]
    match TEST_WRITTEN.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::value_is_on(std::env::var_os("TARPON_STAGING_WRITTEN").as_deref());
        if on {
            tracing::info!(
                "TARPON_STAGING_WRITTEN=1: textures already changed before a landing are staged by the preparation; \
                 the landing re-stages only what its own writes changed"
            );
        }
        on
    })
}

/// Tests: leave out the landing's detiling again (to show a test misses
/// nothing without it).
#[cfg(test)]
pub(crate) static TEST_SKIP_REDETILE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Tests: `TARPON_STAGING_WRITTEN`'s counts so far, never reset by a test:
/// staged by the preparation, changed again at the landing, detiled again,
/// failed to.
#[cfg(test)]
pub(crate) fn written_counts() -> [u64; 4] {
    [C::PrepStaged, C::PrepDirty, C::Redetiled, C::RedetileFailed]
        .map(|c| WRITTEN_TOTALS[c as usize - C::PrepStaged as usize].load(Ordering::Acquire))
}

/// The counts of [`written_counts`], kept apart from the frame line's.
#[cfg(test)]
static WRITTEN_TOTALS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A texture the preparation staged itself although the flight in the air
/// may write its memory (`TARPON_STAGING_WRITTEN`): the upload its list
/// copies from, and where that staging space starts in the mapped buffer.
/// Empty until the preparation's refresh gave one (or where it gave none:
/// then nothing of it is copied by the list, and the landing stages it as
/// any queued texture).
#[derive(Default)]
pub(crate) struct PrepStaged(Mutex<Option<(crate::texture::Upload, usize)>>);

impl PrepStaged {
    /// The preparation's upload of the texture.
    pub(crate) fn fill(&self, upload: crate::texture::Upload, data: usize) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some((upload, data));
    }
}

/// A texture whose staging waits for a landing.
#[derive(Clone)]
pub(crate) struct Late {
    pub(crate) staging: Arc<crate::texture::Staging>,
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    /// The state its host texture is in on the GPU when the landing runs
    /// its copies (the state the preparation found it in).
    pub(crate) rest: u32,
    /// The state it is left in once the landing's copies (and, with none,
    /// the transition alone) are done: `rest` for a list's texture, the
    /// state shaders read a heap's texture in for one that was in another
    /// (`TARPON_FLIGHT_LEDGER`; its recorded state is that one already).
    pub(crate) after: u32,
    /// `TARPON_STAGING_WRITTEN`: staged by the preparation too.
    pub(crate) prep: Option<Arc<PrepStaged>>,
    /// `TARPON_GPUSTAGE_CENSUS`: the writer bits meeting this texture (0 with the census off).
    pub(crate) census: u8,
}

impl Late {
    /// The title memory it reads: `(address, bytes)`.
    pub(crate) fn range(&self) -> (usize, usize) {
        self.staging.memory_range()
    }
}

/// Why a preparation's staging lands the flight in the air anyway (the
/// frame line names them).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Held {
    /// The flight writes at addresses known only at its landing.
    Unknown,
    /// The heap worker reads title memory on a thread of its own.
    Worker,
    /// A texture of a heap meets the writes.
    Heaps,
    /// No queue of our own for the copies, or no flight to queue on.
    NoQueue,
}

const HELD: usize = 4;
const HELD_NAMES: [&str; HELD] = [
    "writes at unknown addresses",
    "heap worker",
    "heap textures",
    "no queue",
];

/// Counters, per frame in the line below.
#[derive(Clone, Copy)]
enum C {
    /// Preparations behind a flight with a texture that meets its writes.
    Preps,
    /// Textures that met the writes (declared / only the mark bound).
    Met,
    MetBound,
    /// Of them, with pages that had changed already.
    MetChanged,
    /// Bytes of title memory they cover.
    MetBytes,
    /// Textures queued for a landing.
    Queued,
    /// Landings that ran queued textures, and the textures they ran.
    Landings,
    Run,
    /// Of them, uploaded (pages changed).
    Uploaded,
    /// Subresources and bytes of staging buffer they filled.
    Subs,
    UploadBytes,
    /// Microseconds: refreshes (read + detile), recording and submitting
    /// the copies, waiting for them.
    RefreshUs,
    SubmitUs,
    WaitUs,
    /// Landings that ran the list on the queue of our own.
    Lists,
    /// Textures of heaps queued for a landing (also counted in `Queued`),
    /// and the preparations that queued any.
    HeapQueued,
    HeapPreps,
    /// Queued textures whose pages had changed when the landing asked
    /// (each a refresh; the others are a bit read).
    Dirty,
    /// `TARPON_STAGING_WRITTEN`: textures staged by the preparation and
    /// queued for the landing's look only; of them, changed again by the
    /// time of the landing, and those whose upload list's staging was
    /// detiled again (and could not be: counted, never expected).
    PrepStaged,
    PrepDirty,
    Redetiled,
    RedetileFailed,
    /// Flights launched with a GPU wait for a landing that stages textures
    /// queued on it, and of them those whose bottom-of-pipe writes and marks
    /// ask for no landing or an earlier one (the queued textures alone set
    /// the value waited for).
    QueuedWaits,
    QueuedOnly,
}
const COUNTS: usize = C::QueuedOnly as usize + 1;
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
static HELD_COUNTS: [AtomicU64; HELD] = [const { AtomicU64::new(0) }; HELD];

fn add(c: C, n: u64) {
    COUNTERS[c as usize].fetch_add(n, Ordering::Relaxed);
    #[cfg(test)]
    if (C::PrepStaged as usize..=C::RedetileFailed as usize).contains(&(c as usize)) {
        WRITTEN_TOTALS[c as usize - C::PrepStaged as usize].fetch_add(n, Ordering::AcqRel);
    }
}

/// Per kind (dimension, DXGI format): textures met and bytes covered.
type KindCounts = HashMap<(u8, u32), (u64, u64)>;
static KINDS: Mutex<Option<KindCounts>> = Mutex::new(None);

/// A preparation behind a flight in the air met textures (`met`: those of
/// its lists overlapping the writes) whose staging it would hold.
pub(super) fn note_prep(met: &[&crate::texture::Staging], bound_only: usize, changed_now: usize) {
    add(C::Preps, 1);
    add(C::Met, met.len() as u64);
    add(C::MetBound, bound_only as u64);
    add(C::MetChanged, changed_now as u64);
    let mut kinds = KINDS.lock().unwrap_or_else(|e| e.into_inner());
    let kinds = kinds.get_or_insert_with(HashMap::new);
    for s in met {
        let (_, len) = s.memory_range();
        add(C::MetBytes, len as u64);
        let e = kinds.entry(s.kind()).or_default();
        e.0 += 1;
        e.1 += len as u64;
    }
}

/// A preparation behind a flight in the air met textures a heap views
/// (`met`: those meeting the writes) and queues them for the landing.
pub(super) fn note_heap_prep(met: &[&crate::texture::Staging]) {
    add(C::HeapPreps, 1);
    add(C::HeapQueued, met.len() as u64);
    let mut kinds = KINDS.lock().unwrap_or_else(|e| e.into_inner());
    let kinds = kinds.get_or_insert_with(HashMap::new);
    for s in met {
        let (_, len) = s.memory_range();
        add(C::MetBytes, len as u64);
        let e = kinds.entry(s.kind()).or_default();
        e.0 += 1;
        e.1 += len as u64;
    }
}

/// The staging of this preparation lands the flight anyway, for `why`.
pub(super) fn note_held(why: Held) {
    HELD_COUNTS[why as usize].fetch_add(1, Ordering::Relaxed);
}

/// `n` textures were queued for a landing.
pub(super) fn note_queued(n: usize) {
    add(C::Queued, n as u64);
}

/// `n` textures were staged by the preparation and queued for a look only
/// (`TARPON_STAGING_WRITTEN`).
pub(super) fn note_prep_staged(n: usize) {
    add(C::PrepStaged, n as u64);
}

/// A flight was launched with a GPU wait for a landing with textures queued
/// on it; `only`: its other reasons ask for no landing or an earlier one.
pub(super) fn note_queued_wait(only: bool) {
    add(C::QueuedWaits, 1);
    if only {
        add(C::QueuedOnly, 1);
    }
}

/// The queue of our own, its fence and the list reused for the copies.
struct Aux {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled (landings are serialized).
    value: AtomicU64,
    /// The list of the last landing, closed, to be reset for the next.
    list: Mutex<Option<HostList>>,
}

// SAFETY: D3D12 objects are free-threaded; the event handle is used under the
// landing's lock (one landing at a time) and the list is behind a mutex.
unsafe impl Send for Aux {}
// SAFETY: as above.
unsafe impl Sync for Aux {}

fn aux(host: &Host) -> Option<&'static Aux> {
    static AUX: OnceLock<Option<Aux>> = OnceLock::new();
    AUX.get_or_init(|| {
        // On our D3D12 all queues share one Metal queue and run in the order
        // they were submitted: the copies could not run while the host queue
        // waits at the head of the new flight for this very landing. A
        // compute queue gets a Metal queue of its own with
        // `TARPON_ASYNC_QUEUE=1`.
        //
        // `TARPON_NOLANE_STAGE_PARK=1`: without that Metal queue the copies
        // run on lane 0, in submission order behind the flights in the air,
        // and the flight behind the landing is parked (committed only after
        // the landing), so nothing stands ahead of them that waits for them.
        // The queue is made at startup ([`init_eager`]), never while work is
        // in flight.
        if crate::host::gpu_copies::ours()
            && !crate::host::gpu_copies::async_queue()
            && !super::super::overlap::nolane_stage_park_requested()
        {
            tracing::info!(
                "TARPON_STAGING_BEHIND needs TARPON_ASYNC_QUEUE=1 on our D3D12 (a Metal queue for the staging \
                 copies): the flight in the air lands first, as without the switch"
            );
            return None;
        }
        // SAFETY: plain object creation on our live device.
        let made = (|| unsafe {
            let queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
                // `TARPON_STAGING_LANE=1`: a Metal queue of its own on our
                // D3D12 (the high priority asks for it).
                Priority: if super::super::overlap::staging_lane_asked() {
                    D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0
                } else {
                    D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0
                },
                ..Default::default()
            })?;
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok::<_, windows::core::Error>(Aux {
                queue,
                fence,
                event,
                value: AtomicU64::new(0),
                list: Mutex::new(None),
            })
        })();
        match made {
            Ok(aux) => {
                crate::host::name(&aux.queue, || "texture staging queue".into());
                register_with_d3d12(&aux.queue);
                Some(aux)
            }
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "TARPON_STAGING_BEHIND: no queue of our own for the staging copies; the flight in the air \
                     lands first, as without the switch"
                );
                None
            }
        }
    })
    .as_ref()
}

/// Tells our D3D12 that `queue` is the texture staging queue, whether or not
/// DRED is on (`host::name` calls `SetName` only with it). Without this our
/// D3D12 counts the staging queue's submissions as heads of launches and a
/// park hold holds its copies and their signal back, behind the parked
/// flight the landing releases. Nothing happens where `d3d12.dll` is not
/// ours (no `TarponSetStagingQueue` export).
pub(crate) fn register_with_d3d12(queue: &ID3D12CommandQueue) {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type Set = unsafe extern "system" fn(*mut std::ffi::c_void) -> windows::core::HRESULT;
    // SAFETY: module query with NUL-terminated names; the export has the
    // signature `Set` names.
    let set: Option<Set> = unsafe {
        let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
        if module.is_null() {
            None
        } else {
            GetProcAddress(module, c"TarponSetStagingQueue".as_ptr().cast()).map(|f| std::mem::transmute(f))
        }
    };
    if let Some(set) = set {
        // SAFETY: a live queue of ours.
        let hr = unsafe { set(queue.as_raw()) };
        if hr.is_err() {
            tracing::warn!(?hr, "the texture staging queue was not registered with our D3D12");
        }
    }
}

/// Tests: whether our D3D12 knows the aux queue (made through the real
/// naming path, `aux`) as the staging queue; `None` without the queue or our
/// D3D12.
#[cfg(test)]
pub(crate) fn registered_with_d3d12(host: &Host) -> Option<bool> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type Is = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let aux = aux(host)?;
    // SAFETY: module query with NUL-terminated names; the export has the
    // signature `Is` names.
    let is: Is = unsafe {
        let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
        if module.is_null() {
            return None;
        }
        std::mem::transmute(GetProcAddress(module, c"TarponIsStagingQueue".as_ptr().cast())?)
    };
    // SAFETY: a live queue of ours.
    Some(unsafe { is(aux.queue.as_raw()) } == 1)
}

/// Whether the copies of a landing have a queue to run on (made on first
/// ask).
pub(crate) fn available(host: &Host) -> bool {
    // No second lane: only with the park (`TARPON_NOLANE_STAGE_PARK=1`, in
    // this phase of the A/B toggle) is a landing's staging queued; else the
    // flight in the air lands first, as ever.
    if crate::host::gpu_copies::ours()
        && !crate::host::gpu_copies::async_queue()
        && !super::super::overlap::nolane_stage_park()
    {
        return false;
    }
    aux(host).is_some()
}

/// `TARPON_NOLANE_STAGE_PARK=1`: makes the staging queue now, at startup,
/// before any work is in flight (never lazily under the encoder lock).
pub(crate) fn init_eager(host: &Host) {
    if crate::host::gpu_copies::ours()
        && !crate::host::gpu_copies::async_queue()
        && super::super::overlap::nolane_stage_park_requested()
    {
        let made = aux(host).is_some();
        tracing::info!(made, "TARPON_NOLANE_STAGE_PARK: the staging queue made at startup (lane 0)");
    }
}

/// `TARPON_LEDGER_PREFILTER=1` (off by default; in-run A/B switch).
static LEDGER_PREFILTER: crate::ab::Switch = crate::ab::Switch::new("TARPON_LEDGER_PREFILTER");

/// The items of `all` for which `has_work` holds, in order.
pub(crate) fn keep_live<'a, T>(all: &[&'a T], has_work: impl Fn(&T) -> bool) -> Vec<&'a T> {
    all.iter().copied().filter(|t| has_work(t)).collect()
}

/// Stages the textures a preparation queued for this landing, copies them
/// into their host textures on the queue of our own and waits for them. Called
/// by the landing after its writes are in title memory, before it is
/// signalled.
pub(super) fn run(host: &Host, late: &[&Late]) {
    if late.is_empty() {
        return;
    }
    // `TARPON_LEDGER_PREFILTER=1`: only what can do anything is kept: a
    // texture whose pages may have changed, or one whose state moves. For
    // the rest the refresh would find every tracker clean and the copies and
    // barriers below would have nothing to do, so nothing is cloned or
    // listed for them (about 11,000 of the queued ones in a heavy frame).
    // Read per landing.
    let live: Vec<&Late>;
    let counted = late.len();
    let late = if LEDGER_PREFILTER.on() {
        live = keep_live(late, |l| l.after != l.rest || l.staging.maybe_changed());
        &live[..]
    } else {
        late
    };
    static HANG: crate::hang::Label =
        crate::hang::Label("a landing's texture staging copies on the staging queue");
    let _waits = crate::hang::within(&HANG);
    let started = Instant::now();
    let work: Vec<_> = late
        .iter()
        .map(|l| (l.staging.clone(), l.copy.clone()))
        .collect();
    let dirty: Vec<bool> = late.iter().map(|l| l.staging.maybe_changed()).collect();
    let why_on = crate::watch::dirty_why_on();
    let whys: Vec<crate::watch::Why> = if why_on {
        late.iter().map(|l| l.staging.dirty_why()).collect()
    } else {
        Vec::new()
    };
    let (refreshed, why_us): (Vec<Option<crate::texture::Upload>>, Vec<u64>) = if why_on {
        crate::texture::refresh_all_timed(&work)
    } else {
        (crate::texture::refresh_all(&work), Vec::new())
    };
    if why_on {
        for (i, w) in whys.iter().enumerate() {
            if dirty[i] {
                note_why(*w, refreshed[i].is_some(), why_us[i]);
            }
        }
    }
    super::gpustage_census::landing(
        late,
        &refreshed.iter().map(Option::is_some).collect::<Vec<_>>(),
    );
    add(C::Landings, 1);
    add(C::Run, counted as u64);
    add(C::Dirty, dirty.iter().filter(|&&d| d).count() as u64);
    // `TARPON_STAGING_WRITTEN`: a texture the preparation staged that
    // changed again since. Its upload list (not run yet: the new flight
    // waits on the GPU for this landing) copies the subresources it
    // detiled then; where a subresource the refresh above found changed is
    // among them, they are detiled again, from the memory as it is now, into
    // the space the list copies from. What changed outside them is copied
    // below, before the list runs, as for any queued texture.
    for (i, l) in late.iter().enumerate() {
        let Some(prep) = &l.prep else {
            continue;
        };
        if !dirty[i] {
            continue;
        }
        add(C::PrepDirty, 1);
        let Some(now) = &refreshed[i] else {
            continue;
        };
        let held = prep.0.lock().unwrap_or_else(|e| e.into_inner());
        let Some((upload, data)) = held.as_ref() else {
            continue;
        };
        let meets = upload
            .2
            .iter()
            .any(|&(s, _)| now.2.iter().any(|&(n, _)| n == s));
        #[cfg(test)]
        let meets = meets && !TEST_SKIP_REDETILE.load(Ordering::Acquire);
        if meets {
            if l.staging.redetile(upload, *data) {
                add(C::Redetiled, 1);
            } else {
                // The list may copy bytes from before this landing: the
                // next preparation stages the whole texture again.
                add(C::RedetileFailed, 1);
                l.staging.invalidate();
            }
        }
    }
    add(C::RefreshUs, started.elapsed().as_micros() as u64);
    let uploads: Vec<(usize, &crate::texture::Upload)> = refreshed
        .iter()
        .enumerate()
        .filter_map(|(i, u)| u.as_ref().map(|u| (i, u)))
        .collect();
    let moved = late.iter().any(|l| l.after != l.rest);
    if uploads.is_empty() && !moved {
        return;
    }
    add(C::Uploaded, uploads.len() as u64);
    for &(i, u) in &uploads {
        add(C::Subs, u.2.len() as u64);
        add(C::UploadBytes, late[i].staging.upload_bytes(u));
    }
    let Some(aux) = aux(host) else {
        crate::host::fail(format_args!(
            "texture staging was queued for a landing, but the queue for its copies is gone"
        ));
    };
    let recording = Instant::now();
    let list = {
        let mut slot = aux.list.lock().unwrap_or_else(|e| e.into_inner());
        match slot.take() {
            Some(list) => {
                list.reset();
                list
            }
            None => {
                let Ok(list) = host.new_list() else {
                    crate::host::fail(format_args!("no list for the texture staging copies"));
                };
                list.set_ours();
                list
            }
        }
    };
    let dest = |l: &Late| TextureState(l.copy.legal_state(TextureState::COPY_DEST.0));
    let rest = |l: &Late| TextureState(l.after);
    let before: Vec<_> = uploads
        .iter()
        .filter_map(|&(i, _)| {
            let l = &late[i];
            (TextureState(l.rest) != dest(l))
                .then(|| (&l.copy.texture, TextureState(l.rest), dest(l)))
        })
        .collect();
    list.texture_barriers(&before);
    for &(i, u) in &uploads {
        let l = &late[i];
        crate::texture::record_late_copy(&list, &l.copy, &l.staging, u);
    }
    let uploaded: std::collections::HashSet<usize> = uploads.iter().map(|&(i, _)| i).collect();
    let after: Vec<_> = late
        .iter()
        .enumerate()
        .filter_map(|(i, l)| {
            // Staged: from the copy destination to where it is left; not
            // staged but left elsewhere than found: the transition alone.
            let from = if uploaded.contains(&i) {
                dest(l)
            } else {
                TextureState(l.rest)
            };
            (from != rest(l)).then(|| (&l.copy.texture, from, rest(l)))
        })
        .collect();
    list.texture_barriers(&after);
    list.close();
    let value = aux.value.fetch_add(1, Ordering::AcqRel) + 1;
    // SAFETY: a closed list of ours, our queue and fence.
    let submitted = unsafe {
        match list.list.cast::<ID3D12CommandList>() {
            Ok(l) => {
                aux.queue.ExecuteCommandLists(&[Some(l)]);
                aux.queue
                    .Signal(&aux.fence, value)
                    .and_then(|()| aux.fence.SetEventOnCompletion(value, aux.event))
            }
            Err(e) => Err(e),
        }
    };
    if let Err(e) = submitted {
        crate::host::fail(format_args!(
            "the texture staging copies were not submitted ({e})"
        ));
    }
    add(C::SubmitUs, recording.elapsed().as_micros() as u64);
    add(C::Lists, 1);
    let waiting = Instant::now();
    host.wait_for_fence_on_event(&aux.fence, aux.event, value, 1000);
    add(C::WaitUs, waiting.elapsed().as_micros() as u64);
    *aux.list.lock().unwrap_or_else(|e| e.into_inner()) = Some(list);
}

/// `TARPON_STAGING_DIRTY_WHY`: per [`crate::watch::Why`] (hit, page only,
/// other, unknown): dirty textures at landings, those that uploaded, and the
/// microseconds their refreshes took on their threads.
static WHY_COUNTS: [[AtomicU64; 3]; 4] = [const { [const { AtomicU64::new(0) }; 3] }; 4];

fn note_why(why: crate::watch::Why, uploaded: bool, us: u64) {
    let c = &WHY_COUNTS[why as usize];
    c[0].fetch_add(1, Ordering::Relaxed);
    c[1].fetch_add(u64::from(uploaded), Ordering::Relaxed);
    c[2].fetch_add(us, Ordering::Relaxed);
}

fn log_why(frames: f64) {
    if !crate::watch::dirty_why_on() {
        return;
    }
    let c = WHY_COUNTS.each_ref().map(|r| r.each_ref().map(|a| a.swap(0, Ordering::Relaxed)));
    let skipped = crate::watch::by_bytes_skipped();
    let frames = frames.max(f64::MIN_POSITIVE);
    let n = |i: usize, k: usize| c[i][k] as f64 / frames;
    let ms = |i: usize| c[i][2] as f64 / 1e3 / frames;
    tracing::info!(
        "staging dirty why per frame: hit by run {:.1} ({:.2} ms), page only {:.1} ({:.2} ms), other (fault, alias, \
         opening) {:.1} ({:.2} ms), unknown {:.1} ({:.2} ms); uploaded: hit {:.1}, page only {:.1}, other {:.1}, \
         unknown {:.1}; nothing to upload: hit {:.1}, page only {:.1}, other {:.1}, unknown {:.1}; \
         TARPON_MARK_BY_BYTES left out {:.1} marks",
        n(0, 0),
        ms(0),
        n(1, 0),
        ms(1),
        n(2, 0),
        ms(2),
        n(3, 0),
        ms(3),
        n(0, 1),
        n(1, 1),
        n(2, 1),
        n(3, 1),
        n(0, 0) - n(0, 1),
        n(1, 0) - n(1, 1),
        n(2, 0) - n(2, 1),
        n(3, 0) - n(3, 1),
        skipped as f64 / frames,
    );
}

/// The frame report's line, per frame over `frames`; none with the switch
/// off or nothing to say.
pub(super) fn log(frames: f64) {
    super::gpustage_census::log(frames);
    log_why(frames);
    let counts = COUNTERS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let held = HELD_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let kinds = KINDS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let frames = frames.max(f64::MIN_POSITIVE);
    let per = |c: C| counts[c as usize] as f64 / frames;
    let ms = |c: C| counts[c as usize] as f64 / 1e3 / frames;
    let mb = |n: u64| n as f64 / 1e6 / frames;
    let mut kinds: Vec<_> = kinds.unwrap_or_default().into_iter().collect();
    kinds.sort_by_key(|&(k, (n, _))| (std::cmp::Reverse(n), k));
    let kinds: Vec<String> = kinds
        .iter()
        .take(8)
        .map(|&((dimension, format), (n, bytes))| {
            format!(
                "{}D format {format}: {:.1} ({:.2} MB)",
                dimension,
                n as f64 / frames,
                mb(bytes)
            )
        })
        .collect();
    let held: Vec<String> = (0..HELD)
        .map(|i| format!("{} {:.1}", HELD_NAMES[i], held[i] as f64 / frames))
        .collect();
    tracing::info!(
        "TARPON_STAGING_BEHIND={}: preparations behind flights with textures meeting what they write {:.1}; \
         textures per frame {:.1} (only the mark bound {:.1}; pages already changed {:.1}), covering {:.2} MB; by \
         kind: {}; queued for a landing {:.1} (of them heap textures {:.1} in {:.1} preparations); landings that staged {:.1} ({:.1} textures, {:.1} uploaded: {:.1} \
         subresources, {:.2} MB of staging); CPU cost per frame: refresh {:.2} ms, record and submit {:.2} ms in \
         {:.1} lists, wait for them {:.2} ms; still landing the flight for: {}; landing checks per frame: queued {:.1}, \
         changed when the landing asked {:.1}, uploaded {:.1}; TARPON_STAGING_WRITTEN {}: staged by the preparation \
         instead {:.1}, of them changed again at the landing {:.1}, staging detiled again {:.1} (failed {:.1}, must be \
         0); flights waiting on the GPU for a landing with queued textures {:.1} (for a later landing than any other \
         reason asks, or with none: {:.1})",
        if mode == Mode::On { "1" } else { "check" },
        per(C::Preps),
        per(C::Met),
        per(C::MetBound),
        per(C::MetChanged),
        mb(counts[C::MetBytes as usize]),
        kinds.join(", "),
        per(C::Queued),
        per(C::HeapQueued),
        per(C::HeapPreps),
        per(C::Landings),
        per(C::Run),
        per(C::Uploaded),
        per(C::Subs),
        mb(counts[C::UploadBytes as usize]),
        ms(C::RefreshUs),
        ms(C::SubmitUs),
        per(C::Lists),
        ms(C::WaitUs),
        held.join(", "),
        per(C::Run),
        per(C::Dirty),
        per(C::Uploaded),
        if written_only() { "on" } else { "off" },
        per(C::PrepStaged),
        per(C::PrepDirty),
        per(C::Redetiled),
        per(C::RedetileFailed),
        per(C::QueuedWaits),
        per(C::QueuedOnly),
    );
}

#[cfg(test)]
mod unit {
    use super::*;

    #[test]
    fn the_prefilter_keeps_what_has_work_in_order() {
        let items = [1, 2, 3, 4, 5, 6];
        let refs: Vec<&i32> = items.iter().collect();
        let live = keep_live(&refs, |&n| n % 2 == 0);
        assert_eq!(live, vec![&2, &4, &6]);
        assert!(keep_live(&refs, |_| false).is_empty());
        assert_eq!(keep_live(&refs, |_| true).len(), 6);
    }

    #[test]
    fn the_switch_reads_its_modes() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("")), Mode::Off);
        assert_eq!(parse(Some("check")), Mode::Check);
        assert_eq!(parse(Some(" check ")), Mode::Check);
        assert_eq!(parse(Some("1")), Mode::On);
    }
}
