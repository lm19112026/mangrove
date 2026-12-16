//! Host descriptor heaps behind the title's shader-visible heaps (decision
//! 0007, step 3). Translated shaders index the heaps directly at the
//! title's descriptor positions, so each host heap keeps the title heap's
//! order: slot `i` is made from what the title wrote at slot `i`, when it
//! writes it (view creation and descriptor copies) and again when a draw
//! reads it through a table and finds the slot changed.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

mod quick;
mod slot_keys;
mod view_cache;

/// The heap sync line's part for the view cache (`TARPON_VIEW_CACHE`),
/// per frame over `frames`; `None` while off.
pub(crate) fn view_cache_line(frames: f64) -> Option<String> {
    view_cache::frame_line(frames)
}

/// `TARPON_SYNC_LOOP_SPLIT=1` (off by default): times the parts of the
/// slots' loop of `mirror_synced_batch` (a clock read at each part's end:
/// the loop is slower while it is on, the shares are what it names).
mod loop_split {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;

    pub(super) const NAMES: [&str; 8] = [
        "reading the slots' live records",
        "resolving the key (generation, pin)",
        "null branch",
        "unchanged check",
        "preparing the slot (strides, addresses, made)",
        "making it (template copy / create)",
        "bookkeeping (marks, viewed, kept, finalize)",
        "after the loop (copies, keeping, noting, publishing)",
    ];
    static NS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

    pub(super) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let on = crate::switch::on("TARPON_SYNC_LOOP_SPLIT");
            if on {
                tracing::info!(
                    "the slots' loop of heap syncs is timed by part (TARPON_SYNC_LOOP_SPLIT)"
                );
            }
            on
        })
    }

    pub(super) struct Split {
        on: bool,
        at: Instant,
    }

    impl Split {
        pub(super) fn new() -> Split {
            Split {
                on: on(),
                at: Instant::now(),
            }
        }

        /// Adds the time since the last lap to part `i`.
        #[inline]
        pub(super) fn lap(&mut self, i: usize) {
            if self.on {
                let now = Instant::now();
                NS[i].fetch_add((now - self.at).as_nanos() as u64, Ordering::Relaxed);
                self.at = now;
            }
        }
    }

    pub(super) fn line(frames: f64) -> Option<String> {
        if !on() {
            return None;
        }
        let ms: Vec<f64> = NS
            .iter()
            .map(|c| c.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames.max(1.0))
            .collect();
        let parts: Vec<String> = NAMES
            .iter()
            .zip(&ms)
            .map(|(name, ms)| format!("{name} {ms:.1}"))
            .collect();
        Some(format!(
            "slots' loop by part (TARPON_SYNC_LOOP_SPLIT), ms per frame summed over the sync threads: {}",
            parts.join(", ")
        ))
    }
}

/// The loop split's line, per frame over `frames`; `None` while off.
pub(crate) fn loop_split_line(frames: f64) -> Option<String> {
    loop_split::line(frames)
}
use slot_keys::SlotKeys;
#[cfg(test)]
mod sync_acceptance;

use super::paged::Paged;
use super::{
    VIEW_TAG, View, ViewPin, view_at, view_gen_current, views_at_batch, views_current_into,
    views_forgot,
};
use crate::backend::{
    DescriptorHeapKind, HostDescriptors, HostGpu, HostMemory, SamplerDesc, SrvDesc, SrvView,
    UavDesc, UavView,
};
use crate::host::host;

const SYNC_BLOCK_SLOTS: u32 = 128;
/// The widest span of stale slots a heap sync's batch reads in one call
/// (`live_records`): a page (64 KiB), as when each page was a batch of its
/// own. A batch of a sync's pages reads no more than they did, a page with
/// stale slots a call.
const SPAN_READ_MAX: u64 = 1 << 16;

thread_local! {
    /// True while this thread is inside [`HostHeap::publish`], preventing
    /// `mirror(..., true)` from re-enqueuing the slot being published.
    static PUBLISHING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct PublishingGuard(bool);

impl Drop for PublishingGuard {
    fn drop(&mut self) {
        PUBLISHING.set(self.0);
    }
}

/// Whether due texture slots in [`UploadQueue`] alternate retries and fresh
/// slots 1:1 (`TARPON_FAIR_DUE=0` restores retries-first ordering).
fn fair_due() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_FAIR_DUE").is_none_or(|v| v != "0"))
}

/// Maximum backoff interval in milliseconds for re-checking unmapped slots
/// (`TARPON_RELOOK_MS`, default 20,000 ms).
pub(crate) fn relook_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("TARPON_RELOOK_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(20_000)
    })
}

/// Backoff cap in presented frames for a frame interval `frame_ms` and relook
/// ceiling `relook_ms`.
pub(crate) fn relook_frames(frame_ms: u64, relook_ms: u64) -> u64 {
    (relook_ms / frame_ms.max(1)).clamp(16, 1024)
}

/// Classification of an unmade slot reported by GPU read-marks when the
/// background heap worker is enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnmadeRead {
    None,
    Background,
    Sync,
}

#[derive(Clone, Copy)]
struct QueuedSlot {
    write: u64,
    due_frame: u64,
    looks: u32,
    urgent: bool,
}

/// Queue of shader-visible texture slots waiting for background creation and
/// detiling (`crate::heap_worker`).
///
/// Serves GPU read-marked (`urgent`) slots first, then alternates previously
/// retried slots (`again`, newest write first) 1:1 with never-looked-at slots
/// (`fresh`, alternating newest/oldest write) so streaming backlogs never
/// starve newly visible textures.
/// `TARPON_BINDLESS_FEEDBACK=1` counters, read by the memory minute
/// ([`crate::memline`]) as `slots_parked` and `slots_unparked`: slots parked
/// (their texture let go unread, the queue stopped serving them) and brought
/// back (a shader read the slot or another view was written into it).
pub(crate) static PARKED_SLOTS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`PARKED_SLOTS`] for the memory minute: parked, brought back. Off
/// windows, where the queue does not park: all zero.
#[cfg(windows)]
pub(crate) fn parking_for_minute() -> [u64; 2] {
    use std::sync::atomic::Ordering::Relaxed;
    [PARKED_SLOTS[0].load(Relaxed), PARKED_SLOTS[1].load(Relaxed)]
}

#[cfg(not(windows))]
pub(crate) fn parking_for_minute() -> [u64; 2] {
    [0, 0]
}

#[derive(Default)]
pub(crate) struct UploadQueue {
    next_write: u64,
    slots: HashMap<u32, QueuedSlot>,
    /// `TARPON_BINDLESS_FEEDBACK=1`: a slot let go unread parks with the
    /// view key it showed; [`UploadQueue::due_with`] never serves a parked
    /// slot, and only a write of another view ([`UploadQueue::written`]) or
    /// a shader read ([`UploadQueue::prioritize`]) brings it back.
    parked: BTreeMap<u32, u64>,
}

impl UploadQueue {
    pub(crate) fn written(&mut self, index: u32, frame: u64) {
        // A write of another view brings a parked slot back: `HostHeap::mirror`
        // already answered a write of the parked record with null, so a slot
        // still parked here is being written with a different view.
        self.unpark(index);
        self.next_write += 1;
        self.slots.insert(
            index,
            QueuedSlot {
                write: self.next_write,
                due_frame: frame,
                looks: 0,
                urgent: false,
            },
        );
    }

    pub(crate) fn prioritize(&mut self, indices: &[u32], frame: u64) {
        for &index in indices {
            // The read sweep's evidence: a shader read the slot, so a parked
            // slot comes back to be served.
            self.unpark(index);
            match self.slots.get_mut(&index) {
                Some(entry) => {
                    entry.urgent = true;
                    entry.due_frame = entry.due_frame.min(frame);
                }
                None => {
                    self.next_write += 1;
                    self.slots.insert(
                        index,
                        QueuedSlot {
                            write: self.next_write,
                            due_frame: frame,
                            looks: 0,
                            urgent: true,
                        },
                    );
                }
            }
        }
    }

    #[allow(dead_code)] // hook for urgent bake-source pre-upload
    pub(crate) fn requeue(&mut self, indices: &[u32], frame: u64) {
        for &index in indices {
            if !self.slots.contains_key(&index) {
                self.next_write += 1;
                self.slots.insert(
                    index,
                    QueuedSlot {
                        write: self.next_write,
                        due_frame: frame,
                        looks: 0,
                        urgent: true,
                    },
                );
            }
        }
    }

    #[allow(dead_code)] // hook for urgent bake-source pre-upload
    pub(crate) fn queued(&self, indices: &[u32]) -> Vec<(u32, u64)> {
        indices
            .iter()
            .filter(|&&index| !self.parked.contains_key(&index))
            .filter_map(|&index| self.slots.get(&index).map(|w| (index, w.write)))
            .collect()
    }

    pub(crate) fn remove(&mut self, index: u32) {
        self.slots.remove(&index);
    }

    /// Parks slot `index` with the view key `key` it showed when parked: the
    /// queue stops serving it ([`UploadQueue::due_with`]) until a write of
    /// another view ([`UploadQueue::written`]) or a shader read
    /// ([`UploadQueue::prioritize`]) brings it back.
    /// `TARPON_BINDLESS_FEEDBACK=1`.
    pub(crate) fn park(&mut self, index: u32, key: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.parked.insert(index, key).is_none() {
            PARKED_SLOTS[0].fetch_add(1, Relaxed);
        }
    }

    /// Brings a parked slot back (a shader read it, or another view was
    /// written into it): true when it was parked.
    pub(crate) fn unpark(&mut self, index: u32) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let was = self.parked.remove(&index).is_some();
        if was {
            PARKED_SLOTS[1].fetch_add(1, Relaxed);
        }
        was
    }

    /// The view key slot `index` is parked with, if it is parked.
    pub(crate) fn parked_key(&self, index: u32) -> Option<u64> {
        self.parked.get(&index).copied()
    }

    pub(crate) fn done(&mut self, index: u32, write: u64) {
        if self.slots.get(&index).is_some_and(|w| w.write == write) {
            self.slots.remove(&index);
        }
    }

    pub(crate) fn later(&mut self, index: u32, write: u64, frame: u64, max_wait: u64) {
        if let Some(entry) = self.slots.get_mut(&index)
            && entry.write == write
        {
            entry.looks = entry.looks.saturating_add(1);
            entry.urgent = false;
            let backoff = (1u64 << entry.looks.saturating_sub(1).min(10)).min(max_wait.max(1));
            entry.due_frame = frame.saturating_add(backoff);
        }
    }

    pub(crate) fn due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        self.due_with(frame, max, fair_due())
    }

    pub(crate) fn due_with(&self, frame: u64, max: usize, fair: bool) -> Vec<(u32, u64)> {
        if max == 0 || self.slots.is_empty() {
            return Vec::new();
        }
        let mut urgent: Vec<(u32, u64)> = Vec::new();
        let mut again: Vec<(u32, u64)> = Vec::new();
        let mut fresh: Vec<(u32, u64)> = Vec::new();
        for (&index, w) in &self.slots {
            if !self.parked.is_empty() && self.parked.contains_key(&index) {
                continue;
            }
            if w.due_frame > frame {
                continue;
            }
            if w.urgent {
                urgent.push((index, w.write));
            } else if w.looks > 0 {
                again.push((index, w.write));
            } else {
                fresh.push((index, w.write));
            }
        }
        let newest_first = |a: &(u32, u64), b: &(u32, u64)| b.1.cmp(&a.1);
        urgent.sort_unstable_by(newest_first);
        again.sort_unstable_by(newest_first);
        fresh.sort_unstable_by(newest_first);

        let mut order = Vec::with_capacity(max.min(urgent.len() + again.len() + fresh.len()));
        order.extend(urgent.into_iter().take(max));
        if order.len() >= max {
            return order;
        }
        let remaining = max - order.len();
        let mut fresh_order: Vec<(u32, u64)> = Vec::with_capacity(fresh.len().min(remaining));
        let (mut new, mut old) = (0, fresh.len());
        while new < old && fresh_order.len() < remaining {
            fresh_order.push(fresh[new]);
            new += 1;
            if new < old && fresh_order.len() < remaining {
                old -= 1;
                fresh_order.push(fresh[old]);
            }
        }
        if !fair {
            order.extend(again.into_iter().chain(fresh_order).take(remaining));
            return order;
        }
        let mut again_iter = again.into_iter();
        let mut fresh_iter = fresh_order.into_iter();
        while order.len() < max {
            let (a, b) = (again_iter.next(), fresh_iter.next());
            if a.is_none() && b.is_none() {
                break;
            }
            order.extend(a);
            if order.len() < max {
                order.extend(b);
            }
        }
        order
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
}

/// Pre-populated null descriptor templates in [`StagingHeap`] (slot 0 for
/// sampler heaps; slots `0..17` covering every null SRV/UAV kind for view
/// heaps). Immediately after them sits a contiguous run of
/// [`STAGING_NULL_RUN`] copies of slot 0 so consecutive null clears coalesce
/// into one `CopyDescriptors` range; remaining slots hold per-batch templates
/// for repeated views.
const STAGING_NULL_SLOTS: u32 = 17;
/// Contiguous copies of the canonical null descriptor (slot 0) kept in
/// [`StagingHeap`] for coalesced range copies.
const STAGING_NULL_RUN: u32 = 64;
/// Room for the repeated views of a batch of a heap sync's pages together
/// (`descriptor::sync_batch_slots`, 512 slots by default) plus the canonical
/// null run; past it a repeated view is created for each slot.
const STAGING_TOTAL_SLOTS: u32 = 1_024 + STAGING_NULL_RUN;

fn fast_heap_sync_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

fn fast_heap_sync() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| fast_heap_sync_value(std::env::var_os("TARPON_FAST_HEAP_SYNC").as_deref()))
}

/// Policy for mirroring placed-texture slots during non-draw updates
/// (`TARPON_PLACED_AT_ONCE`, `keep` by default).
///
/// A null slot reads as black: with `0`, the first draws to read a texture
/// the title placed again (streamed in) saw black until the remake landed,
/// some hundred slots a frame in GTA VI's cell (posters and books black in
/// one frame, fine in the next; the frame replays with them, run 62).
/// `all` left none null for draws and the posters whole, but it made every
/// placed texture, read or not: 80,000 host textures and 25 GB at the peak
/// against 13,500 and 7.6 GB (runs 64 and 61). `keep` makes no texture
/// nothing reads and leaves a slot null only where it held no view yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlacedAtOnce {
    /// `0` or `off`: leave placed-texture slots null until a draw or
    /// shader read triggers creation.
    Off,
    /// `1`: make the slot at once when the placed texture's host texture
    /// already exists (creating no new host texture).
    Made,
    /// `keep` (and unset, or anything else): like `1`, and when the new
    /// texture is not made yet, keep any existing host view (and its write
    /// mark) in the slot instead of writing a null view until a shader read
    /// or draw remakes it on demand.
    Keep,
    /// `all`: make every placed-texture slot at once.
    All,
}

impl PlacedAtOnce {
    fn parse(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("0" | "off") => Self::Off,
            Some("1") => Self::Made,
            Some("all") => Self::All,
            _ => Self::Keep,
        }
    }

    fn makes_existing(self) -> bool {
        self != Self::Off
    }
}

#[cfg(test)]
thread_local! {
    static TEST_PLACED_AT_ONCE: std::cell::Cell<Option<PlacedAtOnce>> = const { std::cell::Cell::new(None) };
}

pub(super) fn placed_at_once() -> PlacedAtOnce {
    #[cfg(test)]
    if let Some(mode) = TEST_PLACED_AT_ONCE.get() {
        return mode;
    }
    static MODE: std::sync::OnceLock<PlacedAtOnce> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = PlacedAtOnce::parse(std::env::var("TARPON_PLACED_AT_ONCE").ok().as_deref());
        match mode {
            PlacedAtOnce::Off => tracing::info!(
                "TARPON_PLACED_AT_ONCE=0: placed-texture slots left null until a draw or shader reads them"
            ),
            PlacedAtOnce::Made => tracing::info!(
                "TARPON_PLACED_AT_ONCE=1: making rewritten placed-texture slots at once when their host texture already exists"
            ),
            PlacedAtOnce::Keep => {}
            PlacedAtOnce::All => tracing::info!(
                "TARPON_PLACED_AT_ONCE=all: making every rewritten placed-texture slot at once"
            ),
        }
        mode
    })
}

fn made_at_once(view: &View, mode: PlacedAtOnce) -> bool {
    if !mode.makes_existing() {
        return false;
    }
    let View::Placed(_, resource, desc) = view else {
        return false;
    };
    crate::resource::placed_made(u64::from(desc[10]) | u64::from(desc[11]) << 32, resource)
}

pub(super) fn defer_placed(view: &View, mode: PlacedAtOnce) -> bool {
    is_placed_texture(view) && mode != PlacedAtOnce::All && !made_at_once(view, mode)
}

/// The [`MaterializedView`] of `view` into the staging slot's entry: the row's
/// entry, stride, mark, address, resources and bindless state — what
/// [`crate::descriptor::gpu_views::resolve_or_publish_batch`] publishes, and
/// what both the sync's gather and [`crate::descriptor::gpu_views::
/// drain_pending_rows`] make a row from.
pub(super) fn materialize_view(
    view: &View,
    staging_cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<crate::descriptor::gpu_views::MaterializedView> {
    use crate::descriptor::gpu_views::{self, MaterializedView};
    let (kept, mark) = make_marked(view, staging_cpu);
    let kept = kept?;
    let entry = gpu_views::descriptor_entry(staging_cpu.ptr)?;
    let stride = view_stride(view) | view_kind(view);
    let address = view_address_words(view);
    let resources = view.resources();
    let (seen, seen_epoch) = crate::bindless::resolve_view_entry(view, true);
    let lookup_epoch = buffer_range(view).is_some().then_some(seen_epoch);
    Some(MaterializedView {
        entry,
        stride,
        mark,
        address,
        is_tex: is_texture(view),
        kept,
        resources,
        lookup_epoch,
        seen,
        seen_epoch,
    })
}

/// CPU-only (`D3D12_DESCRIPTOR_HEAP_FLAG_NONE`) staging heap holding null
/// templates (`0..STAGING_NULL_SLOTS`), a contiguous canonical-null run of
/// [`STAGING_NULL_RUN`] copies of slot 0, and scratch template slots for
/// `CopyDescriptors` during batched heap syncs.
struct StagingHeap {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: u32,
    kind: DescriptorHeapKind,
    null_run_start: u32,
    count: u32,
}

impl StagingHeap {
    fn new(sampler: bool, step: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            DescriptorHeapKind::Sampler
        } else {
            DescriptorHeapKind::Resource
        };
        let heap = host
            .create_descriptor_heap(kind, STAGING_TOTAL_SLOTS, false)
            .ok()?;
        // SAFETY: live heap.
        let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        let null_run_start = if sampler { 1 } else { STAGING_NULL_SLOTS };
        let staging = Self {
            _heap: heap,
            start,
            step,
            kind,
            null_run_start,
            count: STAGING_TOTAL_SLOTS,
        };
        if sampler {
            null_sampler(staging.cpu(0));
        } else {
            null_view(staging.cpu(0));
            null_buffer_view(staging.cpu(1));
            for dim in 2..=10u32 {
                let mut words = [0u32; 10];
                words[1] = dim;
                null_like(&words, staging.cpu(dim));
            }
            let buf_uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_UINT,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                ..Default::default()
            };
            let uav_1d = null_uav_desc(Some(D3D12_UAV_DIMENSION_TEXTURE1D.0 as u32));
            let uav_1d_arr = null_uav_desc(Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY.0 as u32));
            let uav_2d_arr = null_uav_desc(Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32));
            let uav_3d = null_uav_desc(Some(D3D12_UAV_DIMENSION_TEXTURE3D.0 as u32));
            let uav_2d = null_uav_desc(None);
            // SAFETY: null resources with explicit descriptions in our staging heap.
            unsafe {
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&buf_uav),
                    staging.cpu(11),
                );
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&uav_1d),
                    staging.cpu(12),
                );
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&uav_1d_arr),
                    staging.cpu(13),
                );
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&uav_2d_arr),
                    staging.cpu(14),
                );
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&uav_3d),
                    staging.cpu(15),
                );
                host.device.CreateUnorderedAccessView(
                    None::<&ID3D12Resource>,
                    None::<&ID3D12Resource>,
                    Some(&uav_2d),
                    staging.cpu(16),
                );
            }
        }
        // Populate `STAGING_NULL_RUN` contiguous copies of slot 0 by doubling.
        let run = staging.cpu(null_run_start);
        host.copy_descriptors_simple(kind, 1, run, staging.cpu(0));
        let mut filled = 1u32;
        while filled < STAGING_NULL_RUN {
            let n = filled.min(STAGING_NULL_RUN - filled);
            host.copy_descriptors_simple(kind, n, staging.cpu(null_run_start + filled), run);
            filled += n;
        }
        Some(staging)
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + index as usize * self.step as usize,
        }
    }

    fn null_run(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.cpu(self.null_run_start)
    }

    fn templates_start(&self) -> u32 {
        self.null_run_start + STAGING_NULL_RUN
    }
}

/// Slot index in [`StagingHeap`] matching [`null_for`] / [`null_view`] /
/// [`null_sampler`].
/// The live records of the slots `stale` names (title addresses by `at`),
/// read through the kernel (`crate::host::read_into`), none for a slot that
/// cannot be read. Read a run at a time: the slots of one span of at most
/// [`SPAN_READ_MAX`] bytes, of a page (64 KiB) when a batch holds the slots
/// of several pages of a heap ([`HostHeap::make_gathered`]), take one read:
/// read a slot at a time it was a call per slot, ~0.5 us each under Wine,
/// most of the batch's time for ~39,000 slots. A run that cannot be read
/// whole is read a slot at a time.
fn live_records(stale: &[(u32, [u32; 3])], at: &impl Fn(u32) -> u64) -> Vec<Option<[u32; 3]>> {
    thread_local! {
        static LIVE_SPAN_BUF: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let record = |raw: &[u8]| {
        [
            u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
        ]
    };
    let mut live = Vec::with_capacity(stale.len());
    LIVE_SPAN_BUF.with(|buf| {
        let mut span = buf.borrow_mut();
        let mut k = 0;
        while k < stale.len() {
            // A run: the slots after the first that lie within the span from it.
            let lo = at(stale[k].0);
            let mut hi = lo + 12;
            let mut end = k + 1;
            while let Some(&(i, _)) = stale.get(end) {
                let a = at(i);
                if a < lo || a + 12 - lo > SPAN_READ_MAX {
                    break;
                }
                hi = hi.max(a + 12);
                end += 1;
            }
            let need = (hi - lo) as usize;
            if span.len() < need {
                span.resize(need, 0);
            }
            let slice = &mut span[..need];
            if crate::host::read_into(lo as *const u8, slice) {
                for &(i, _) in &stale[k..end] {
                    let off = (at(i) - lo) as usize;
                    live.push(Some(record(&slice[off..off + 12])));
                }
            } else {
                for &(i, _) in &stale[k..end] {
                    let mut raw = [0u8; 12];
                    live.push(
                        crate::host::read_into(at(i) as *const u8, &mut raw).then(|| record(&raw)),
                    );
                }
            }
            k = end;
        }
    });
    live
}

fn null_slot_index(sampler: bool, view: Option<&View>) -> u32 {
    if sampler {
        return 0;
    }
    let Some(view) = view else {
        return 0;
    };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => return 1,
        View::Placed(false, resource, _) if resource[0] == 1 => return 1,
        View::Shader(_, Some(desc)) => {
            return if (2..=10).contains(&desc[1]) {
                desc[1]
            } else {
                0
            };
        }
        View::Placed(false, _, desc) => {
            return if (2..=10).contains(&desc[1]) {
                desc[1]
            } else {
                0
            };
        }
        View::Constant(..) => return 1,
        _ => return 0,
    };
    if buffer {
        return 11;
    }
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => 12,
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => 13,
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => 14,
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => 15,
        _ => 16,
    }
}
fn sync_fast_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("TARPON_SYNC_FAST").as_deref() != Some(std::ffi::OsStr::new("0"))
    })
}

/// Whether heap syncs leave a made slot as it is when the title wrote bytes
/// there that are no record of ours (zeros, or its own data between its
/// descriptors): `TARPON_STALE_LEFT=1`. Most slots a sync made were such
/// in a title's world (32,000 of 47,000 a frame in 64bitMango's fork, where
/// leaving them took heap syncs from 35.4 to 23.4 ms a frame), and no draw
/// read one through a table. Left, the slot keeps the view it had: a draw
/// that reads it through a table makes it null then ([`HostHeap::mirror`]
/// finds no record of ours), a title thread writing a view there makes it,
/// and the title writing back the record it was made from costs nothing. A
/// record of ours that names no view (of a released resource) is still
/// made null.
/// shortcut: a shader that takes such a slot from the heap at an index from
/// its data reads the view the slot had, not nothing; and what the slot
/// views stays entered (`crate::bindless`), so its memory is kept current
/// until the slot is written again.
/// `TARPON_STALE_LEFT_FORGET=1` (off by default; with
/// `TARPON_STALE_LEFT=1`): a slot [`stale_left`] leaves is made null by
/// the first heap sync after the view it was made from is forgotten (its
/// resource released), as a slot holding a record of ours is. Left as it
/// was, the slot kept naming the released resource's Metal texture: a title
/// shader taking that index from its data read memory gone on the GPU
/// (`kIOGPUCommandBufferCallbackErrorPageFault` in a render pass, 7-10 s
/// after the ~1000 textures released at the heavy scene's entry, FAULT4
/// 12 Dec). On real hardware the title's zeros there read as nothing.
fn stale_left_forget() -> bool {
    #[cfg(test)]
    {
        tests::STALE_LEFT_FORGET.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("TARPON_STALE_LEFT_FORGET"))
    }
}

fn stale_left() -> bool {
    // Tests choose for themselves, so the tests of making such slots null
    // still run whatever the default.
    #[cfg(test)]
    {
        tests::STALE_LEFT.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("TARPON_STALE_LEFT"))
    }
}

/// Monotonic identity for each [`HostHeap`] so stale dynamic-slot releases
/// targeting a released heap's recycled address never free a newer heap's slots.
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct HostHeap {
    id: u64,
    pub(crate) heap: ID3D12DescriptorHeap,
    cpu: usize,
    step: u32,
    /// Slots mirroring the title's; view heaps have `dynamic` more.
    count: u32,
    /// Dynamic slots past `count` (none in sampler heaps): [`DYNAMIC`]
    /// where the host takes them, else [`MIN_DYNAMIC`].
    dynamic: u32,
    sampler: bool,
    /// The record (view index and generation) each slot was last made from.
    made: SlotKeys,
    /// Lock-free mirror of `made`, including texture views left null until
    /// drawn or evicted: published last under `made` and cleared first, so
    /// heap syncs skip already-synced slots without locking `made` or `VIEWS`.
    synced: Box<[AtomicU64]>,
    /// One bit per slot: whether `made[index] != 0`, so empty slots skip
    /// `made` and `VIEWS` locks during `sync_slots`.
    made_nonzero: Box<[AtomicU64]>,
    /// Per `SYNC_BLOCK_SLOTS` block, the `views_forgot()` epoch last verified.
    block_forgot: Box<[AtomicU64]>,
    /// Per title slot, its record once the slot is made from it and holds
    /// what a draw reads (a texture's view not left null), else 0: what
    /// [`HostHeap::mirror`] finds without the `made` lock, which every
    /// title thread binding or writing views would otherwise wait on. Set
    /// last, under that lock, once the slot is made; cleared first.
    ready: Box<[AtomicU64]>,
    /// CPU-only staging heap for null and repeated-view template copies during
    /// batched heap syncs, created on first use.
    staging: std::sync::OnceLock<Option<StagingHeap>>,
    /// The host resource each slot views, held while the slot does: shaders
    /// index heaps directly, so a slot the title has not rewritten since it
    /// released the resource may still be read, and a freed host resource
    /// read there is a GPU page fault (the console reads stale memory).
    /// With it the view's own copy of title memory, if it has one. Paged:
    /// the title views through a fraction of the slots, and a dense table
    /// of them all was 37.7 MB, written when the heap was made.
    kept: Mutex<Holds>,
    /// The host resource each slot of [`HostHeap::kept`] holds (raw
    /// pointer, 0 for none), written with it under its lock: a draw asks
    /// it for every texture slot it reads ([`HostHeap::needs_remake`]),
    /// from every title thread, and needs no lock for that.
    kept_raw: RawHolds,
    /// Unordered views of textures left null by [`HostHeap::evict`]
    /// (`TARPON_EVICT_HEAP_UAV`), made again by
    /// [`HostHeap::remake_unordered`] once shaders write through heaps.
    nulled_unordered: Mutex<Vec<u32>>,
    /// `TARPON_MIRROR_DEFER=1`: mirrors [`HostHeap::mirror`] queued
    /// while the slot's publication lock was busy, (index, handle) in the
    /// order the title wrote them; the heap's next sync or its release
    /// makes them ([`HostHeap::drain_deferred`]).
    deferred: Mutex<Vec<(u32, u64)>>,
    /// Where the search for free dynamic slots starts, and which are taken
    /// (by lists not yet reset), a bit for each.
    next: Mutex<(u32, Vec<u64>)>,
    /// Slot pairs kept for host copies' views (`crate::memory`), past the
    /// dynamic slots and below the null buffer views: the next never
    /// taken, those given back, and where they end.
    pairs: Mutex<(u32, Vec<u32>)>,
    pairs_end: u32,
    /// Null raw SRV for explicitly bound root descriptors. Its UAV is one slot below.
    null_root_srv: Option<u32>,
    /// View heaps: the view-stride table translated shaders read
    /// (`tarpon_shader::emit::VIEW_STRIDES`), a dword per title slot: the
    /// byte stride of the buffer view there, 0 for none. Mapped at the
    /// address kept beside it.
    strides: Option<(ID3D12Resource, usize)>,
    /// View heaps: the view-mark table translated shaders read
    /// (`tarpon_shader::emit`, "Write marks"), two dwords per slot as the
    /// stride table has one: the mark bit and phase of the unordered buffer
    /// view there, `VIEW_MARK_NONE` for none. Mapped at the address kept
    /// beside it.
    marks: Option<(ID3D12Resource, usize)>,
    /// Per title slot and per dynamic slot (tables made afresh lie there,
    /// and shaders index the view addresses at the slots their tables are
    /// in), the console descriptor's dwords 0-3 as far as the host knows
    /// them (shaders reading a descriptor as data, `crate::memory`;
    /// [`write_address`]): the buffer, its mapping and host address, made on
    /// first use.
    addresses: std::sync::OnceLock<Option<(ID3D12Resource, usize, u64)>>,
    /// `TARPON_GPU_VIEWS_HEAD=1`: the miss ring — four mappable buffers
    /// the head translation's kernel writes the slots it could not make to
    /// (a count, then up to `count` slot indices), one per outstanding round
    /// ([`HostHeap::miss_queue`]'s round writes ring slot `round % MISS_RING`);
    /// read back once the round's submission has landed
    /// ([`HostHeap::miss_drain`]). Made on first use.
    miss_ring: std::sync::OnceLock<Vec<(ID3D12Resource, usize)>>,
    /// `TARPON_GPU_VIEWS_HEAD=1`: the miss ring's next round.
    miss_gen: std::sync::atomic::AtomicU64,
    /// `TARPON_GPU_VIEWS_HEAD=1`: the queued rounds not read back yet —
    /// (round, the fence of the submission whose head translates it, the
    /// round's miss-list capacity; 0: the ring was full, the round has no
    /// miss list).
    miss_inflight: Mutex<Vec<(u64, u64, u32)>>,
    /// What the title slots view that title memory feeds (`crate::bindless`).
    pub(crate) viewed: std::sync::Arc<crate::bindless::Viewed>,
    /// Live widened SRV buffers, by host address, with the number of slots
    /// showing each. Heap-indexing shaders can read any of them.
    widened: Mutex<HashMap<usize, (usize, std::sync::Weak<crate::shadow::Widened>)>>,
    /// Slots queued for background texture upload (`crate::heap_worker`).
    uploads: Mutex<UploadQueue>,
    /// Slots left showing what they showed before, because the texture
    /// their new record views was made while a submission may still run
    /// ([`show_after`]): slot, and the title's handle and record. Made at
    /// the next submission ([`HostHeap::show_held`]).
    held: Mutex<HashMap<u32, (u64, u64)>>,
    /// Slots the view-stride and view-mark tables hold from this heap's
    /// first slot.
    tables: u32,
    /// Records mode (`crate::records`, `TARPON_RECORDS=1`): the canonical
    /// slots past `HEAP_VIEWS`, and what the reserved slots view.
    records: std::sync::OnceLock<Box<RecordsPart>>,
    /// Records mode: where the view addresses are mapped (0: not made),
    /// shared by a view heap and the heap over its canonical slots
    /// ([`HostHeap::records_region`]), which enters its slots there from
    /// `address_base` on (0 for a heap that is no such region).
    address_data: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    address_base: u32,
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
static GPU_RANGES: Mutex<Vec<(u64, u64, u64, bool)>> = Mutex::new(Vec::new());

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!(
                "{:#x} past its end (slot {})",
                va - start - bytes,
                (va - start) / step
            )
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
const PORTABLE_VIEWS: u32 = 1_000_000;

/// Slots past the title's in a view heap, for tables a draw needs made
/// afresh (constant buffers copied per draw). A list holds the slots it
/// took until it is reset (its submissions have run) or released.
/// 2^16 ran out seconds into the world (every world run on an RX 9070 XT,
/// each a device removal shortly after; #59).
const DYNAMIC: u32 = 1 << 18;

/// The dynamic slots of a heap whose host would not take [`DYNAMIC`] more
/// (a capped heap, NVIDIA): the title's slots keep their room first.
const MIN_DYNAMIC: u32 = 1 << 16;

/// `TARPON_GPU_VIEWS_HEAD=1`: the miss ring's buffers. Rounds are queued
/// in order and read back oldest first, so the ring is free when fewer than
/// this many rounds are in flight ([`HostHeap::miss_queue`]).
const MISS_RING: usize = 4;

/// Counts a [`HostHeap::mirror_synced_batch`] into `crate::descriptor::SYNC_STATS` when dropped.
struct MakeTimer(std::time::Instant, u64);

impl Drop for MakeTimer {
    fn drop(&mut self) {
        use crate::descriptor::{SyncStat, sync_stat};
        sync_stat(SyncStat::MakeUs, self.0.elapsed().as_micros() as u64);
        sync_stat(SyncStat::Made, self.1);
    }
}

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            DescriptorHeapKind::Sampler
        } else {
            DescriptorHeapKind::Resource
        };
        let make = |count: u32| host.create_descriptor_heap(kind, count, true);
        // Records mode (`crate::records`, `TARPON_RECORDS=1`): canonical
        // and reserved slots past `HEAP_VIEWS`, which the tables cover too.
        let records = !sampler
            && crate::records::on()
            && count + DYNAMIC <= tarpon_shader::emit::RECORDS_CANON;
        let floor = if records {
            tarpon_shader::emit::RECORDS_BASE
        } else {
            tarpon_shader::emit::HEAP_VIEWS
        };
        // Every slot a shader can index (title slots, also past a capped
        // heap, and dynamic ones): shaders read the table as a root view,
        // which has no bounds, at indices clamped below `HEAP_VIEWS`.
        let strides = (!sampler)
            .then(|| {
                let bytes = u64::from(count.max(floor)) * 4;
                let (buffer, data) = host.upload_buffer(bytes)?;
                // Every stride 0 until a view is made there: upload memory
                // is not cleared, and a shader may index a slot never made.
                // SAFETY: our mapped buffer of `bytes` bytes.
                unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
                Some((buffer, data as usize))
            })
            .flatten();
        let marks = (!sampler)
            .then(|| {
                let bytes = u64::from(count.max(floor)) * 8;
                let (buffer, data) = host.upload_buffer(bytes)?;
                crate::host::name(&buffer, || "view marks".into());
                // Every slot unmarked (all ones) until a view is made there.
                // SAFETY: our mapped buffer of `bytes` bytes.
                unsafe { std::ptr::write_bytes(data, 0xFF, bytes as usize) };
                Some((buffer, data as usize))
            })
            .flatten();
        // Other threads' submissions held off from here until the heap is
        // filled (`Host::quiet`; a title heap's `host` holds them already).
        let _quiet = (!sampler).then(|| host.quiet()).flatten();
        // The larger dynamic range only where the host takes it on top of
        // every title slot; else the smaller one, and the cap after that.
        // Translated shaders clamp their indices below `HEAP_VIEWS` or
        // `HEAP_SAMPLERS`: slots up to there exist and stay null.
        let (views, samplers) = (
            tarpon_shader::emit::HEAP_VIEWS,
            tarpon_shader::emit::HEAP_SAMPLERS,
        );
        let views = if records {
            tarpon_shader::emit::RECORDS_HEAP_VIEWS
        } else {
            views
        };
        let (heap, count, extra) = if sampler {
            match make(count.max(samplers)) {
                Ok(heap) => (heap, count, 0),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        } else if let Ok(heap) = make((count + DYNAMIC).max(views)) {
            (heap, count, DYNAMIC)
        } else {
            // shortcut: a host that caps its heaps below `HEAP_VIEWS` (NVIDIA)
            // faults on an index past them, as before the clamp.
            match make(count + MIN_DYNAMIC) {
                Ok(heap) => (heap, count, MIN_DYNAMIC),
                Err(e) if count + MIN_DYNAMIC > PORTABLE_VIEWS => {
                    // shortcut: descriptors past the host's limit are left
                    // out; a title that reaches them needs remapping.
                    tracing::warn!(error = %e, count, "host view heap capped at {PORTABLE_VIEWS}");
                    (
                        make(PORTABLE_VIEWS).ok()?,
                        PORTABLE_VIEWS - MIN_DYNAMIC,
                        MIN_DYNAMIC,
                    )
                }
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "no host descriptor heap");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let cpu = unsafe { heap.GetCPUDescriptorHandleForHeapStart().ptr };
        let step = host.descriptor_increment(kind);
        tracing::debug!(count, sampler, "host descriptor heap");
        // SAFETY: a live shader-visible heap.
        let (gpu, total) = unsafe {
            (
                heap.GetGPUDescriptorHandleForHeapStart().ptr,
                heap.GetDesc().NumDescriptors,
            )
        };
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push((
            gpu,
            u64::from(total) * u64::from(step),
            u64::from(step),
            sampler,
        ));
        let mut h = HostHeap {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            heap,
            cpu,
            step,
            count,
            dynamic: extra,
            sampler,
            made: SlotKeys::new(count),
            synced: (0..count).map(|_| AtomicU64::new(0)).collect(),
            made_nonzero: (0..(count as usize).div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect(),
            block_forgot: (0..(count as usize).div_ceil(SYNC_BLOCK_SLOTS as usize))
                .map(|_| AtomicU64::new(0))
                .collect(),
            ready: (0..count).map(|_| AtomicU64::new(0)).collect(),
            staging: std::sync::OnceLock::new(),
            kept: Mutex::new(Holds::new((count + extra) as usize, evict_index())),
            kept_raw: RawHolds::new((count + extra) as usize),
            nulled_unordered: Mutex::new(Vec::new()),
            deferred: Mutex::new(Vec::new()),
            next: Mutex::new((0, vec![0; (extra as usize).div_ceil(64)])),
            pairs: Mutex::new((count + extra, Vec::new())),
            null_root_srv: None,
            pairs_end: match tarpon_shader::emit::NULL_BUFFER_VIEW {
                null if !sampler && null > count + extra && null < total => null - 1,
                _ => total,
            },
            strides,
            marks,
            addresses: std::sync::OnceLock::new(),
            miss_ring: std::sync::OnceLock::new(),
            miss_gen: std::sync::atomic::AtomicU64::new(0),
            miss_inflight: Mutex::new(Vec::new()),
            viewed: Default::default(),
            widened: Default::default(),
            uploads: Default::default(),
            held: Default::default(),
            tables: count.max(floor),
            records: std::sync::OnceLock::new(),
            address_data: Default::default(),
            address_base: 0,
        };
        if !sampler {
            crate::bindless::register(&h.viewed);
        }
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Every slot starts
        // null instead.
        let started = std::time::Instant::now();
        if let Err(e) = h.fill_null(kind, total) {
            tracing::warn!(error = %e, "host descriptor heap not made null");
        }
        tracing::debug!(
            ms = started.elapsed().as_millis(),
            "host descriptor heap made null"
        );
        // What shaders read instead of a slot without a buffer view where
        // they take one at a computed index (`tarpon_shader::emit`, "Buffer
        // views at computed heap indices"): a null raw SRV, and UAV below it.
        if !sampler {
            let fixed = tarpon_shader::emit::NULL_BUFFER_VIEW;
            let null = if fixed > count + extra && fixed < total {
                Some(fixed)
            } else {
                tracing::warn!(
                    count,
                    total,
                    "no room for the null buffer views: computed indices of slots without a buffer view read what is there"
                );
                // Root descriptors receive a heap index at bind time and can
                // use a pair inside a capped heap. Keep it for the heap's life.
                h.pair().map(|first| first + 1)
            };
            if let Some(srv) = null {
                h.raw_view_at(srv, None, 0, 0, false);
                h.raw_view_at(srv - 1, None, 0, 0, true);
                h.null_root_srv = Some(srv);
            }
        }
        Some(h)
    }

    /// The GPU address of view slot `index`'s entry (a shader-visible heap on our Metal D3D12, whose
    /// heap start is the address of its first 24-byte entry), for the heaps that have room for the
    /// ray-query slot: those holding the null buffer views at their fixed places.
    pub(crate) fn gpu_slot(&self, index: u32) -> Option<u64> {
        if self.sampler || self.null_root_srv != Some(tarpon_shader::emit::NULL_BUFFER_VIEW) {
            return None;
        }
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart() }.ptr;
        (start != 0).then(|| start + u64::from(index) * u64::from(self.step))
    }

    pub(crate) fn null_root_view(&self, uav: bool) -> Option<u32> {
        self.null_root_srv.map(|srv| srv - u32::from(uav))
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    fn fill_null(&self, kind: DescriptorHeapKind, total: u32) -> windows::core::Result<()> {
        const BLOCK: u32 = 1 << 16;
        let Some(host) = host() else { return Ok(()) };
        let block = host.create_descriptor_heap(kind, BLOCK, false)?;
        // SAFETY: a live heap with capacity `BLOCK`.
        let start = unsafe { block.GetCPUDescriptorHandleForHeapStart() };
        let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + (i * self.step) as usize,
        };
        if self.sampler {
            null_sampler(start);
        } else {
            null_view(start);
        }
        let mut filled = 1;
        while filled < BLOCK {
            let n = filled.min(BLOCK - filled);
            host.copy_descriptors_simple(kind, n, at(filled), start);
            filled += n;
        }
        let mut done = 0;
        while done < total {
            let n = BLOCK.min(total - done);
            host.copy_descriptors_simple(kind, n, self.cpu(done), start);
            done += n;
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

/// A plain point sampler at `at`.
fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    if let Some(host) = host() {
        host.create_null_sampler(at);
    }
}

/// A sampler heap of our own, for the lists that set a root signature whose
/// sampler heap is indexed directly (`SAMPLER_HEAP_DIRECTLY_INDEXED`) while
/// the title binds no sampler heap: D3D12 requires one to be bound first
/// (the debug layer's id 1419), and breaking that rule removes the device on
/// NVIDIA. Slot 0 holds a point sampler, so an indexed read of it returns
/// something defined rather than whatever the memory held.
pub(crate) fn fallback_samplers() -> Option<&'static HostHeap> {
    static HEAP: std::sync::OnceLock<Option<HostHeap>> = std::sync::OnceLock::new();
    HEAP.get_or_init(|| {
        let heap = HostHeap::new(true, 1)?;
        null_sampler(heap.cpu(0));
        Some(heap)
    })
    .as_ref()
}

/// The first of `n` clear bits in a row within `[from, to)` of `taken`
/// (a set of slots, a bit each), if there are any. A word's bits are
/// looked at together.
fn free_run(taken: &[u64], from: usize, to: usize, n: usize) -> Option<usize> {
    let (mut at, mut run) = (from, 0);
    while at < to {
        let room = (64 - at % 64).min(to - at);
        let window = u64::MAX >> (64 - room);
        // Bit p: slot `at + p` is clear.
        let free = !(taken[at / 64] >> (at % 64)) & window;
        // The clear slots from `at` on, which go on a run begun before `at`.
        let lead = ((!free).trailing_zeros() as usize).min(room);
        if run + lead >= n {
            return Some(at - run);
        }
        if n <= 64 {
            let fits = starts(free, n);
            if fits != 0 {
                return Some(at + fits.trailing_zeros() as usize);
            }
        }
        if lead == room {
            run += room;
        } else {
            run = (free << (64 - room)).leading_ones() as usize;
        }
        at += room;
    }
    None
}

/// Bit p set when bits p to p + n - 1 of `free` are all set (n <= 64):
/// runs of 1, 2, 4... bits are joined until they make n.
fn starts(free: u64, n: usize) -> u64 {
    let (mut acc, mut len, mut cur, mut pow, mut rem) = (u64::MAX, 0usize, free, 1usize, n);
    while rem > 0 {
        if rem & 1 == 1 {
            acc = if len == 0 { cur } else { acc & (cur >> len) };
            len += pow;
        }
        rem >>= 1;
        if rem > 0 {
            cur &= cur >> pow;
            pow *= 2;
        }
    }
    acc
}

/// Sets (`on`) or clears the bits of `taken` from `from` to `to`.
fn set_taken(taken: &mut [u64], from: usize, to: usize, on: bool) {
    let mut at = from;
    while at < to {
        let (bit, room) = (at % 64, (64 - at % 64).min(to - at));
        let mask = (u64::MAX >> (64 - room)) << bit;
        if on {
            taken[at / 64] |= mask;
        } else {
            taken[at / 64] &= !mask;
        }
        at += room;
    }
}

impl HostHeap {
    /// `n` consecutive free dynamic slots (view heaps only), taken until
    /// [`HostHeap::release`]: the first's index.
    pub(crate) fn dynamic(&self, n: u32) -> Option<u32> {
        if self.sampler || n == 0 || n > self.dynamic {
            return None;
        }
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let (next, taken) = &mut *guard;
        let n = n as usize;
        // Search from `next` on, then from the start (extending past cursor by
        // n - 1 so contiguous runs crossing the cursor are not missed).
        let cursor = *next as usize;
        let end = self.dynamic as usize;
        let second_end = cursor.saturating_add(n.saturating_sub(1)).min(end);
        let Some(first) =
            free_run(taken, cursor, end, n).or_else(|| free_run(taken, 0, second_end, n))
        else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(n, "no free dynamic descriptor slots: a table is not made")
            });
            return None;
        };
        set_taken(taken, first, first + n, true);
        *next = ((first + n) % self.dynamic as usize) as u32;
        Some(self.count + first as u32)
    }

    /// Two consecutive slots (view heaps only) kept until
    /// [`HostHeap::free_pair`]: past the dynamic slots where the heap has
    /// room (a host copy's views, `crate::memory`, for as long as it
    /// lives), else dynamic ones.
    pub(crate) fn pair(&self) -> Option<u32> {
        if self.sampler {
            return None;
        }
        {
            let mut pairs = self.pairs.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(index) = pairs.1.pop() {
                return Some(index);
            }
            if pairs.0 + 2 <= self.pairs_end {
                pairs.0 += 2;
                return Some(pairs.0 - 2);
            }
        }
        self.dynamic(2)
    }

    /// Gives back a pair [`HostHeap::pair`] returned.
    pub(crate) fn free_pair(&self, index: u32) {
        if index >= self.count + self.dynamic {
            self.pairs
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .1
                .push(index);
        } else {
            self.release(self.id, index, 2);
        }
    }

    /// The title slots this heap has host slots for; fewer than the title's
    /// when the host caps its size.
    pub(crate) fn count(&self) -> u32 {
        self.count
    }

    /// The host heap's interface pointer, borrowed
    /// (`TARPON_GPU_VIEWS_HEAD=check` reads entries through it).
    pub(crate) fn raw_heap(&self) -> *mut std::ffi::c_void {
        windows::core::Interface::as_raw(&self.heap)
    }

    /// Makes title slot `index` from the record at `handle`, as the page
    /// sync does, and lets the view go (`TARPON_GPU_VIEWS_HEAD=check`
    /// makes it in a scratch heap to compare the entry).
    pub(crate) fn check_make(&self, index: u32, handle: u64) {
        let _ = self.mirror(index, handle, false);
    }

    /// This heap's unique identity ([`NEXT_ID`]): dynamic slots are returned
    /// only when the caller's identity matches this heap.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Gives back `n` dynamic slots from `first` (an index [`dynamic`]
    /// returned), only if `id` matches this heap's [`Self::id`].
    ///
    /// [`dynamic`]: HostHeap::dynamic
    pub(crate) fn release(&self, id: u64, first: u32, n: u32) {
        if id != self.id {
            return;
        }
        let Some(at) = first.checked_sub(self.count) else {
            return;
        };
        let mut guard = self.next.lock().unwrap_or_else(|e| e.into_inner());
        let end = (at + n).min(self.dynamic) as usize;
        set_taken(&mut guard.1, at as usize, end, false);
    }

    /// Makes slot `index` (a dynamic one) from `view`; a null view if the
    /// host cannot.
    pub(crate) fn make_at(&self, index: u32, view: &View) {
        let view_is_sampler = is_sampler(view);
        if view_is_sampler != self.sampler {
            warn_heap_mismatch(index, self.sampler, view_is_sampler);
            self.make_null(index);
            return;
        }
        let (kept, mark) = make_marked(view, self.cpu(index));
        if kept.is_none() {
            null_for(view, self.cpu(index));
        }
        self.keep(index, kept.flatten());
        self.set_stride(index, Some(view));
        self.set_mark(index, mark);
        // A table made afresh: shaders reading a view's address there (e.g.
        // the BVH builder's base) index the view addresses at this slot.
        self.note_address(index, Some(view));
    }

    /// Makes slot `index` (a dynamic one) again from `record`, which the
    /// title wrote at the slot's place in its own table after the slot was
    /// made, and returns the view recorded. As [`HostHeap::mirror`] makes a
    /// title slot when it is written and no draw reads it yet: a view of a
    /// texture the title placed itself stays null, and nothing the view
    /// needs is made for it. `half`: the shader the slot was made for moves
    /// halves through it, so a 16-bit float or signed buffer view is made
    /// as its unsigned twin ([`half_view`]), as when the table was made.
    pub(crate) fn remake_at(&self, index: u32, record: [u32; 3], half: bool) -> Option<ViewPin> {
        let [tag, i, generation] = record;
        let Some(view) = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten() else {
            self.make_null(index);
            return None;
        };
        if is_placed_texture(&view) {
            null_for(&view, self.cpu(index));
            self.keep(index, None);
            self.set_stride(index, Some(&view));
            self.set_mark(index, None);
            self.note_address(index, Some(&view));
        } else if let Some(twin) = half.then(|| half_view(&view)).flatten() {
            self.make_at(index, &twin);
        } else {
            self.make_at(index, &view);
        }
        Some(view)
    }

    /// Makes slot `index` (a dynamic one) a raw view, shader resource or
    /// unordered access (`uav`), of `bytes` of `buffer` from byte `first`
    /// (both multiples of 4), which it holds; a null one for no buffer, or
    /// for unordered access to a buffer shaders cannot write.
    pub(crate) fn raw_view_at(
        &self,
        index: u32,
        buffer: Option<&ID3D12Resource>,
        first: u64,
        bytes: u64,
        uav: bool,
    ) {
        let Some(host) = host() else { return };
        let writable = |b: &ID3D12Resource| {
            // SAFETY: a live buffer.
            unsafe { b.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        };
        let buffer = buffer.filter(|&b| !uav || writable(b));
        let (first, elements) = match buffer {
            Some(_) => (
                first / 4,
                (bytes / 4).clamp(1, raw_view_most(raw_views_long())) as u32,
            ),
            // A null view still names its size.
            None => (0, 1),
        };
        host.create_raw_buffer_view(buffer, first, elements, uav, self.cpu(index));
        self.keep(index, buffer.map(|b| (b.clone(), None)));
        self.write_stride(index, 4);
        self.set_mark(index, None);
        // Not a title view: no entry an earlier table left there stays.
        self.note_address(index, None);
    }

    /// Makes slot `index` read nothing: a null view, or a plain sampler.
    pub(crate) fn make_null(&self, index: u32) {
        if self.sampler {
            self.null_sampler(index);
        } else {
            null_view(self.cpu(index));
        }
        self.keep(index, None);
        self.set_stride(index, None);
        self.set_mark(index, None);
        self.note_address(index, None);
        if index < self.count {
            self.viewed.set_by_host(index, None, false);
        }
    }

    /// Enters the byte stride of `view` (0 for none or not a buffer view)
    /// for slot `index` in the view-stride table, with the integer-format
    /// bits of a typed buffer view ([`view_kind`]) and, made raw, its
    /// layout ([`stride_word`]).
    fn set_stride(&self, index: u32, view: Option<&View>) {
        self.write_stride(index, view.map_or(0, stride_word));
    }

    fn write_stride(&self, index: u32, stride: u32) {
        let Some((_, data)) = &self.strides else {
            return;
        };
        if index >= self.tables {
            return;
        }
        // SAFETY: a dword of the mapped table, which has one per slot below
        // `tables`.
        unsafe {
            (*data as *mut u32)
                .add(index as usize)
                .write_volatile(stride)
        };
    }

    /// The view-stride table, for root SRV `VIEW_STRIDES`.
    pub(crate) fn strides(&self) -> Option<&ID3D12Resource> {
        self.strides.as_ref().map(|(buffer, _)| buffer)
    }

    /// Enters slot `index`'s view-mark entry: the mark bit and phase of the
    /// unordered buffer view there ([`crate::shadow::Shadow::mark_entry`]),
    /// none for anything else.
    pub(crate) fn set_mark(&self, index: u32, entry: Option<(u32, u32)>) {
        let Some((_, data)) = &self.marks else { return };
        if index >= self.tables {
            return;
        }
        let entry = entry.unwrap_or((tarpon_shader::emit::VIEW_MARK_NONE, 0));
        // SAFETY: two dwords of the mapped table, which has two per slot
        // below `tables`.
        unsafe {
            let at = (*data as *mut u32).add(2 * index as usize);
            at.write_volatile(entry.0);
            at.add(1).write_volatile(entry.1);
        }
    }

    /// The view-mark table, for the root SRV of shaders marking their writes.
    pub(crate) fn marks(&self) -> Option<&ID3D12Resource> {
        self.marks.as_ref().map(|(buffer, _)| buffer)
    }

    /// Raw pointer tracked in `Holds::by` (`TARPON_EVICT_INDEX`) for slot
    /// `index`: [`HostHeap::evict`] only evicts title slots (`index < count`)
    /// whose held entry has no buffer shadow/widened source (`src.is_none()`),
    /// so skipping dynamic slots and buffer views avoids per-slot `SlotIndex`
    /// hash-map and bitset churn on the 30k+ buffer-view transitions/frame.
    #[inline]
    fn evictable_raw(&self, index: u32, held: Option<&Held>) -> Option<usize> {
        if index >= self.count {
            return None;
        }
        held.and_then(|(r, src)| {
            src.is_none()
                .then(|| windows::core::Interface::as_raw(r) as usize)
        })
    }

    /// GPU virtual addresses of the `(strides, marks, addresses, address_slots)`
    /// side tables for `TarponTranslateViewsAhead`.
    pub(crate) fn side_table_gpu_addrs(&self) -> (u64, u64, u64, u32) {
        let gpu_of = |res: Option<&ID3D12Resource>| -> u64 {
            // SAFETY: live D3D12 buffer resource.
            res.map_or(0, |b| unsafe { b.GetGPUVirtualAddress() })
        };
        let strides = gpu_of(self.strides());
        let marks = gpu_of(self.marks());
        let (addresses, address_slots) = match self.addresses.get() {
            Some(Some((_, _, gpu))) => (*gpu + 16, self.count),
            _ => (0, 0),
        };
        (strides, marks, addresses, address_slots)
    }

    /// `TARPON_GPU_VIEWS_HEAD=1`: the miss ring's buffers, made on first
    /// use — one mappable buffer per outstanding round, a count and up to
    /// `count` slot indices each.
    fn miss_bufs(&self) -> Option<&[(ID3D12Resource, usize)]> {
        let ring = self.miss_ring.get_or_init(|| {
            let mut ring = Vec::with_capacity(MISS_RING);
            if let Some(host) = host() {
                let bytes = (u64::from(self.count) + 1) * 4;
                for _ in 0..MISS_RING {
                    let Some((buffer, data)) = host.upload_buffer(bytes) else {
                        ring.clear();
                        break;
                    };
                    crate::host::name(&buffer, || "view misses".into());
                    // SAFETY: our mapped buffer of `bytes` bytes.
                    unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
                    ring.push((buffer, data as usize));
                }
            }
            ring
        });
        if ring.is_empty() { None } else { Some(ring) }
    }

    /// `TARPON_GPU_VIEWS_HEAD=1`: the miss list of this heap's translation
    /// at the head of the submission of `fence` — its GPU address and its
    /// capacity (0: the ring is full, the kernel leaves the slots it cannot
    /// make as they are). The count word is zeroed and the round recorded
    /// for [`HostHeap::miss_drain`].
    pub(crate) fn miss_queue(&self, fence: u64) -> (u64, u32) {
        let Some(ring) = self.miss_bufs() else {
            return (0, 0);
        };
        let round = self.miss_gen.fetch_add(1, Ordering::Relaxed);
        let mut inflight = self.miss_inflight.lock().unwrap_or_else(|e| e.into_inner());
        // Rounds are queued in order and read back oldest first (a landed
        // round's fence is no older than an earlier round's), so the ring
        // slot is free when fewer than `MISS_RING` rounds are in flight. The
        // ring full, this round gets no miss list and leaves its slot — and
        // the round it would collide with — alone.
        let capacity = if inflight.len() >= MISS_RING {
            0
        } else {
            self.count
        };
        let (buffer, data) = &ring[round as usize % MISS_RING];
        if capacity != 0 {
            let data = *data as *mut u8;
            // SAFETY: our mapped buffer; the count word.
            unsafe { std::ptr::write(data.cast::<u32>(), 0) };
        }
        // SAFETY: live buffer resource.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        inflight.push((round, fence, capacity));
        (gpu, capacity)
    }

    /// `TARPON_GPU_VIEWS_HEAD=1`: the slots of every round whose
    /// submission has landed (`landed`: the greatest fence landed), in the
    /// rounds' order; those rounds are read back and dropped. A round the
    /// ring was full for has no miss list and contributes nothing.
    pub(crate) fn miss_drain(&self, landed: u64) -> Vec<u32> {
        let ready: Vec<(u64, u32)> = {
            let mut inflight = self.miss_inflight.lock().unwrap_or_else(|e| e.into_inner());
            if !inflight.iter().any(|&(_, fence, _)| fence <= landed) {
                return Vec::new();
            }
            let mut ready = Vec::new();
            inflight.retain(|&(round, fence, capacity)| {
                if fence <= landed {
                    ready.push((round, capacity));
                    false
                } else {
                    true
                }
            });
            ready
        };
        let Some(ring) = self.miss_bufs() else {
            return Vec::new();
        };
        let mut slots = Vec::new();
        for (round, capacity) in ready {
            if capacity == 0 {
                continue;
            }
            let (_, data) = &ring[round as usize % MISS_RING];
            let data = *data as *const u32;
            // SAFETY: the round's count word, written by its head dispatch.
            let count = unsafe { *data } as usize;
            for k in 0..count.min(capacity as usize) {
                // SAFETY: the round's miss slots.
                slots.push(unsafe { *data.add(1 + k) });
            }
        }
        slots
    }

    /// Slot `index` now views `resource` (or nothing of the host's).
    fn keep(&self, index: u32, resource: Kept) {
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        // A slot that held nothing and gets nothing is left alone (no page).
        if let Some(slot) = kept.slot(index as usize, resource.is_some()) {
            if slot.is_none() && resource.is_none() {
                return;
            }
            let old_widened = slot.as_ref().and_then(|(_, source)| match source {
                Some(HeldSource::Widened(view, _)) => Some(view.clone()),
                _ => None,
            });
            let new_widened = resource.as_ref().and_then(|(_, source)| match source {
                Some(HeldSource::Widened(view, _)) => Some(view.clone()),
                _ => None,
            });
            let old = std::mem::replace(slot, resource);
            let new = slot
                .as_ref()
                .map(|(r, _)| windows::core::Interface::as_raw(r) as usize);
            let new_evict = self.evictable_raw(index, slot.as_ref());
            kept.moved(index, self.evictable_raw(index, old.as_ref()), new_evict);
            self.kept_raw.set(index as usize, new.unwrap_or(0));
            #[cfg(feature = "diagnostics")]
            let slot = kept
                .slot(index as usize, false)
                .expect("the slot just written");
            self.note_widened(old_widened.as_ref(), false);
            self.note_widened(new_widened.as_ref(), true);
            #[cfg(feature = "diagnostics")]
            if let Some((old, _)) = &old
                && !self.sampler
                && slot.as_ref().map(|s| windows::core::Interface::as_raw(&s.0)) != Some(windows::core::Interface::as_raw(old))
                // SAFETY: a live resource.
                && unsafe { old.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            {
                use windows::core::Interface;
                let left = crate::resource::life::holders(old);
                crate::resource::life::note(
                    old.as_raw() as usize,
                    crate::resource::life::SLOT,
                    u64::from(index),
                    left,
                );
            }
            // Title threads rewrite slots while the GPU runs a submission;
            // one of its shaders may hold the old descriptor (or read the
            // slot at an index from wrong data): what it views is freed
            // only once that work has run.
            if let Some((old, src)) = old {
                if let Some(HeldSource::Shadow(slice)) = src {
                    crate::host::retire_any((old, slice));
                } else {
                    crate::host::retire(old);
                }
            }
        }
    }
}

enum GpuViewOp {
    Null(u32),
    Live {
        index: u32,
        key: u64,
        ready: u64,
        r_idx: usize,
    },
}

/// Preallocated scratch containers reused across `translate_gpu_views` calls
/// to avoid per-sync allocations.
struct GpuViewsScratch {
    unique_keys: Vec<u64>,
    key_to_idx: HashMap<u64, usize, crate::census_maps::Hashing>,
    slot_kidx: Vec<Option<usize>>,
    candidates: Vec<(u32, [u32; 3])>,
    remaining: Vec<(u32, [u32; 3])>,
    active: Vec<(u32, [u32; 3], Option<usize>)>,
    need_key_indices: Vec<usize>,
    key_map: Vec<Option<usize>>,
    batch_keys: Vec<u64>,
    live_candidates: Vec<(u32, [u32; 3])>,
    live_kidx: Vec<Option<usize>>,
    ops: Vec<GpuViewOp>,
    indices: Vec<u32>,
    template_ids: Vec<Option<usize>>,
    template_kept: Vec<Kept>,
    kept_updates: Vec<(u32, KeptUpdate)>,
    again: Vec<u32>,
    retired: Vec<RetiredView>,
}

impl GpuViewsScratch {
    fn new() -> Self {
        Self {
            unique_keys: Vec::new(),
            key_to_idx: HashMap::with_hasher(crate::census_maps::Hashing::Fold),
            slot_kidx: Vec::new(),
            candidates: Vec::new(),
            remaining: Vec::new(),
            active: Vec::new(),
            need_key_indices: Vec::new(),
            key_map: Vec::new(),
            batch_keys: Vec::new(),
            live_candidates: Vec::new(),
            live_kidx: Vec::new(),
            ops: Vec::new(),
            indices: Vec::new(),
            template_ids: Vec::new(),
            template_kept: Vec::new(),
            kept_updates: Vec::new(),
            again: Vec::new(),
            retired: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.unique_keys.clear();
        self.key_to_idx.clear();
        self.slot_kidx.clear();
        self.candidates.clear();
        self.remaining.clear();
        self.active.clear();
        self.need_key_indices.clear();
        self.key_map.clear();
        self.batch_keys.clear();
        self.live_candidates.clear();
        self.live_kidx.clear();
        self.ops.clear();
        self.indices.clear();
        self.template_ids.clear();
        self.template_kept.clear();
        self.kept_updates.clear();
        self.again.clear();
        self.retired.clear();
    }
}

thread_local! {
    static GPU_VIEWS_SCRATCH: std::cell::RefCell<GpuViewsScratch> =
        std::cell::RefCell::new(GpuViewsScratch::new());
}

enum KeptUpdate {
    Clear,
    Template(usize),
}

/// A slot's hold for [`HostHeap::keep_batch_vals`]: its own, or a
/// template's shared within one batch of a heap sync
/// (`TARPON_KEEP_SHARED=1`), cloned only where the slot takes it.
enum KeptVal {
    Own(Kept),
    Shared(std::rc::Rc<Option<Kept>>),
}

impl KeptVal {
    /// What the slot is to hold.
    fn as_kept(&self) -> &Kept {
        match self {
            KeptVal::Own(k) => k,
            KeptVal::Shared(t) => t.as_ref().as_ref().unwrap_or(&None),
        }
    }

    /// What the slot is to hold, its own (a clone of a shared one).
    fn into_kept(self) -> Kept {
        match self {
            KeptVal::Own(k) => k,
            KeptVal::Shared(t) => t.as_ref().clone().flatten(),
        }
    }
}

/// `TARPON_KEEP_SHARED=1`: a heap sync's slots made from a template share
/// its hold until the slot takes it: the `AddRef` of the host resource (one
/// of a few big host buffers every part touches) and the slice's `Arc`
/// clone are made only where the slot did not hold that resource and slice
/// already (most buffer slots move within the same host buffer). The slots
/// end holding the same objects as with a clone each. Off by default.
fn keep_shared_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_KEEP_SHARED");
        if on {
            tracing::info!(
                "a heap sync's slots made from a template share its hold until a slot takes it \
                 (TARPON_KEEP_SHARED=1)"
            );
        }
        on
    })
}

/// `TARPON_KEEP_SHARED=1`: slots made from a template that already held
/// its resource and slice (no clone), and those that took a clone.
static KEPT_SHARED: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `TARPON_KEEP_SHARED=1`: the counts since the last call (frame report).
pub(crate) fn take_kept_shared() -> Option<[u64; 2]> {
    keep_shared_on().then(|| KEPT_SHARED.each_ref().map(|c| c.swap(0, Ordering::Relaxed)))
}

impl HostHeap {
    fn keep_batch_entries(
        &self,
        updates: &mut Vec<(u32, KeptUpdate)>,
        templates: &[Kept],
        retired: &mut Vec<RetiredView>,
    ) {
        if updates.is_empty() {
            return;
        }
        let resolved: Vec<(u32, Kept)> = updates
            .drain(..)
            .filter_map(|(index, update)| {
                let resource = match update {
                    KeptUpdate::Clear => None,
                    KeptUpdate::Template(tid) => templates.get(tid)?.clone(),
                };
                Some((index, resource))
            })
            .collect();
        self.keep_batch(resolved, retired);
    }

    /// Batched [`HostHeap::keep`]: applies all slot updates under one hold of
    /// `self.kept` and pushes displaced host resources into `retired` for the
    /// caller to retire outside locks.
    fn keep_batch(&self, updates: Vec<(u32, Kept)>, retired: &mut Vec<RetiredView>) {
        self.keep_batch_vals(
            updates
                .into_iter()
                .map(|(index, k)| (index, KeptVal::Own(k))),
            retired,
        );
    }

    /// [`HostHeap::keep_batch`] with updates that may share a template's
    /// hold (`TARPON_KEEP_SHARED=1`, [`KeptVal::Shared`]): cloned (an
    /// `AddRef` of the host resource, its slice's `Arc`) only where the slot
    /// does not already hold that resource and slice.
    fn keep_batch_vals(
        &self,
        updates: impl IntoIterator<Item = (u32, KeptVal)>,
        retired: &mut Vec<RetiredView>,
    ) {
        let mut updates = updates.into_iter().peekable();
        if updates.peek().is_none() {
            return;
        }
        let mut widened_changes: Vec<(std::sync::Arc<crate::shadow::Widened>, bool)> = Vec::new();
        {
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            for (index, val) in updates {
                let resource = val.as_kept();
                let Some(slot) = kept.slot(index as usize, resource.is_some()) else {
                    continue;
                };
                if slot.is_none() && resource.is_none() {
                    continue;
                }
                if let Some((_, Some(HeldSource::Widened(view, _)))) = slot.as_ref() {
                    widened_changes.push((view.clone(), false));
                }
                if let Some((_, Some(HeldSource::Widened(view, _)))) = resource.as_ref() {
                    widened_changes.push((view.clone(), true));
                }
                let same_resource = match (slot.as_ref(), resource.as_ref()) {
                    (Some((cur, _)), Some((new, _))) => {
                        windows::core::Interface::as_raw(cur)
                            == windows::core::Interface::as_raw(new)
                    }
                    _ => false,
                };
                if same_resource {
                    if let (Some(cur), Some((_, new_src))) = (slot.as_mut(), resource.as_ref()) {
                        let same_slice = matches!(
                            (&cur.1, new_src),
                            (Some(HeldSource::Buffer), Some(HeldSource::Buffer)) | (None, None)
                        ) || matches!(
                            (&cur.1, new_src),
                            (Some(HeldSource::Shadow(a)), Some(HeldSource::Shadow(b)))
                                if std::sync::Arc::ptr_eq(a, b)
                        );
                        if !same_slice
                            && let Some(HeldSource::Shadow(slice)) =
                                std::mem::replace(&mut cur.1, new_src.clone())
                        {
                            // Different views can share one arena buffer. The
                            // old slice cannot be recycled until the GPU retires it.
                            retired.push((cur.0.clone(), Some(slice)));
                        }
                    }
                    if matches!(val, KeptVal::Shared(_)) {
                        KEPT_SHARED[0].fetch_add(1, Ordering::Relaxed);
                    }
                    continue;
                }
                if matches!(val, KeptVal::Shared(_)) {
                    KEPT_SHARED[1].fetch_add(1, Ordering::Relaxed);
                }
                let old = std::mem::replace(slot, val.into_kept());
                let new = slot
                    .as_ref()
                    .map(|(r, _)| windows::core::Interface::as_raw(r) as usize);
                let new_evict = self.evictable_raw(index, slot.as_ref());
                kept.moved(index, self.evictable_raw(index, old.as_ref()), new_evict);
                self.kept_raw.set(index as usize, new.unwrap_or(0));
                #[cfg(feature = "diagnostics")]
                if let Some((old, _)) = &old
                    && !self.sampler
                    && new != Some(windows::core::Interface::as_raw(old) as usize)
                    // SAFETY: a live resource.
                    && unsafe { old.GetDesc() }.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
                {
                    use windows::core::Interface;
                    let left = crate::resource::life::holders(old);
                    crate::resource::life::note(
                        old.as_raw() as usize,
                        crate::resource::life::SLOT,
                        u64::from(index),
                        left,
                    );
                }
                if let Some((old, src)) = old {
                    let slice = match src {
                        Some(HeldSource::Shadow(slice)) => Some(slice),
                        _ => None,
                    };
                    retired.push((old, slice));
                }
            }
        }
        if !widened_changes.is_empty() {
            let mut widened = self.widened.lock().unwrap_or_else(|e| e.into_inner());
            for (view, add) in widened_changes {
                let key = std::sync::Arc::as_ptr(&view) as usize;
                if add {
                    let entry = widened
                        .entry(key)
                        .or_insert_with(|| (0, std::sync::Arc::downgrade(&view)));
                    entry.0 += 1;
                } else if let Some((count, _)) = widened.get_mut(&key) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        widened.remove(&key);
                    }
                }
            }
        }
    }

    fn note_widened(&self, view: Option<&std::sync::Arc<crate::shadow::Widened>>, add: bool) {
        let Some(view) = view else { return };
        let key = std::sync::Arc::as_ptr(view) as usize;
        let mut widened = self.widened.lock().unwrap_or_else(|e| e.into_inner());
        if add {
            let entry = widened
                .entry(key)
                .or_insert_with(|| (0, std::sync::Arc::downgrade(view)));
            entry.0 += 1;
        } else if let Some((count, _)) = widened.get_mut(&key) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                widened.remove(&key);
            }
        }
    }

    /// Widened SRV buffers a heap-indexing shader may read.
    pub(crate) fn widened_buffers(&self) -> Vec<ID3D12Resource> {
        self.widened
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter_map(|(_, view)| view.upgrade().map(|view| view.buffer.clone()))
            .collect()
    }

    /// The slots' view addresses and the host buffer holding them, made on
    /// first use. The 16-byte header is a null entry with the title and total
    /// slot counts in dwords 2 and 3, so shader loads can check their indices.
    pub(crate) fn view_addresses(&self) -> Option<(&ID3D12Resource, u64)> {
        let made = if let Some(made) = self.addresses.get() {
            made
        } else {
            // Keep publication under the same lock as title-slot updates.
            // A mirror between the snapshot and publication would see no
            // table to update and leave stale metadata in the new buffer.
            let _slots = self.made.all();
            self.addresses.get_or_init(|| {
                let slots = self.address_slots();
                let (buffer, header) = host()?.upload_buffer((u64::from(slots) + 1) * 16)?;
                crate::host::name(&buffer, || "view addresses".into());
                // SAFETY: our live buffer starts with a 16-byte header.
                unsafe {
                    header
                        .cast::<[u32; 4]>()
                        .write_unaligned([0, 0, self.count, slots])
                };
                let data = header as usize + 16;
                for i in 0..self.count {
                    let key = self.made.get(i).unwrap_or(0);
                    let view = (key != 0)
                        .then(|| view_at(key as u32, (key >> 32) as u32))
                        .flatten();
                    write_address(data, i as usize, view.as_deref());
                }
                // Dynamic slots are entered as they are made ([`Self::make_at`]).
                for i in self.count..slots {
                    write_address(data, i as usize, None);
                }
                // Records mode: the canonical slots' entries, entered by
                // their heap from now on ([`HostHeap::note_address`]).
                if let Some(part) = self.records.get() {
                    let region = &part.region;
                    let _slots = region.made.all();
                    self.address_data.store(data, Ordering::Release);
                    for i in 0..region.count {
                        let key = region.made.get(i).unwrap_or(0);
                        if key != 0 {
                            let view = view_at(key as u32, (key >> 32) as u32);
                            write_address(
                                data,
                                (region.address_base + i) as usize,
                                view.as_deref(),
                            );
                        }
                    }
                }
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                Some((buffer, data, gpu))
            })
        };
        made.as_ref().map(|(buffer, _, gpu)| (buffer, *gpu))
    }

    /// Whether dynamic tables made now can also publish their metadata.
    pub(crate) fn has_view_addresses(&self) -> bool {
        matches!(self.addresses.get(), Some(Some(_)))
    }

    /// The slots the view addresses have an entry for: the title's and the
    /// dynamic ones.
    fn address_slots(&self) -> u32 {
        // Records mode: programs index them at canonical slots too.
        if self.records.get().is_some() {
            return tarpon_shader::emit::RECORDS_BASE;
        }
        self.count + self.dynamic
    }

    /// Slot `index` now holds `view` (or no view): its view address.
    fn note_address(&self, index: u32, view: Option<&View>) {
        // Records mode: a canonical slot's entry, in its view heap's table.
        if self.address_base != 0 {
            let data = self.address_data.load(Ordering::Acquire);
            if data != 0 && index < self.count {
                write_address(data, (self.address_base + index) as usize, view);
            }
            return;
        }
        if index < self.address_slots()
            && let Some(Some((_, data, _))) = self.addresses.get()
        {
            write_address(*data, index as usize, view);
        }
    }

    /// The view address entered for slot `index`; none for a slot past the
    /// view addresses' buffer (tests).
    #[cfg(test)]
    pub(crate) fn address_at(&self, index: u32) -> Option<u64> {
        let (_, data, _) = self.addresses.get()?.as_ref()?;
        if index >= self.address_slots() {
            return None;
        }
        // SAFETY: an entry of the mapped view addresses (checked).
        let [lo, hi] =
            unsafe { ((data + 16 * index as usize) as *const [u32; 2]).read_unaligned() };
        Some(u64::from(hi) << 32 | u64::from(lo))
    }

    /// Makes slots `index` and `index + 1` (dynamic ones) a raw shader
    /// resource view and a raw unordered access view of the first `bytes`
    /// (a multiple of 4) of `buffer`, which they hold; null views for no
    /// buffer.
    pub(crate) fn raw_pair_at(
        &self,
        index: u32,
        buffer: Option<&ID3D12Resource>,
        first: u64,
        bytes: u64,
    ) {
        let Some(host) = host() else { return };
        // A buffer view holds at most 2^27 elements (512 MiB raw): the page
        // table names a longer copy in pieces (`crate::memory::pieces`).
        let elements = (bytes / 4).min(1 << 27) as u32;
        let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: first / 4,
                    NumElements: elements,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: first / 4,
                    NumElements: elements,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: slots of our heap; the buffer is live (or none: null views).
        unsafe {
            host.device
                .CreateShaderResourceView(buffer, Some(&srv), self.cpu(index));
            host.device
                .CreateUnorderedAccessView(buffer, None, Some(&uav), self.cpu(index + 1));
        }
        self.keep(index, buffer.map(|b| (b.clone(), None)));
        self.keep(index + 1, buffer.map(|b| (b.clone(), None)));
        self.write_stride(index, 4);
        self.write_stride(index + 1, 4);
        // Writes through these are title memory's, marked in its page table.
        self.set_mark(index, None);
        self.set_mark(index + 1, None);
        // Not a title view: no entry an earlier table left there stays.
        self.note_address(index, None);
        self.note_address(index + 1, None);
    }

    /// The shader-visible handle of slot `index`.
    pub(crate) fn gpu(&self, index: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
        // SAFETY: a live shader-visible heap.
        let start = unsafe { self.heap.GetGPUDescriptorHandleForHeapStart() };
        D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: start.ptr + u64::from(index) * u64::from(self.step),
        }
    }

    fn cpu(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + index as usize * self.step as usize,
        }
    }

    fn set_made_nonzero(&self, index: u32, nonzero: bool) {
        let word = &self.made_nonzero[(index / 64) as usize];
        let mask = 1u64 << (index % 64);
        if nonzero {
            word.fetch_or(mask, Ordering::Release);
        } else {
            word.fetch_and(!mask, Ordering::Release);
        }
    }

    fn made_is_nonzero(&self, index: u32) -> bool {
        let word = self.made_nonzero[(index / 64) as usize].load(Ordering::Acquire);
        (word >> (index % 64)) & 1 != 0
    }

    /// A heap sync of slots `first..last`, whose records are at `start` +
    /// index × `step`: [`HostHeap::mirror`] of each slot whose record
    /// differs from what the slot holds, skipping empty and already-verified
    /// slots locklessly when no views were forgotten.
    #[cfg(test)]
    pub(crate) fn sync_slots(&self, first: u32, last: u32, start: u64, step: u64) {
        self.sync_slots_bytes(first, last, start, step, 0, &[]);
    }

    /// Like [`HostHeap::sync_slots`], reading records that lie inside
    /// `buf` (`[buf_start, buf_start + buf.len())`) without re-reading title memory.
    pub(crate) fn sync_slots_bytes(
        &self,
        first: u32,
        last: u32,
        start: u64,
        step: u64,
        buf_start: u64,
        buf: &[u8],
    ) {
        self.sync_slots_bytes_with(first..last, start, step, buf_start, buf, fast_heap_sync());
    }

    fn staging(&self) -> Option<&StagingHeap> {
        self.staging
            .get_or_init(|| StagingHeap::new(self.sampler, self.step))
            .as_ref()
    }

    fn sync_slots_bytes_with(
        &self,
        slots: std::ops::Range<u32>,
        start: u64,
        step: u64,
        buf_start: u64,
        buf: &[u8],
        fast: bool,
    ) {
        self.sync_slots_bytes_mode(
            slots,
            start,
            step,
            (buf_start, buf),
            fast,
            quick::on(),
            None,
        );
    }

    /// [`HostHeap::sync_slots_bytes`], the slots to make again gathered in
    /// `gathered` (with batched heap syncs) for [`HostHeap::make_gathered`]
    /// to make with those of the sync's other pages.
    #[allow(clippy::too_many_arguments)] // `sync_slots_bytes`' and the gathering
    pub(crate) fn sync_slots_bytes_gathered(
        &self,
        first: u32,
        last: u32,
        start: u64,
        step: u64,
        buf_start: u64,
        buf: &[u8],
        gathered: &mut Vec<(u32, [u32; 3])>,
    ) {
        let fast = fast_heap_sync();
        self.sync_slots_bytes_mode(
            first..last,
            start,
            step,
            (buf_start, buf),
            fast,
            quick::on(),
            Some(gathered),
        );
    }

    /// Makes again the slots [`HostHeap::sync_slots_bytes_gathered`]
    /// gathered (title slot `i` at `start + i * step`), in one batch, and
    /// empties `gathered`.
    #[cfg(test)]
    pub(crate) fn make_gathered(&self, gathered: &mut Vec<(u32, [u32; 3])>, start: u64, step: u64) {
        self.make_gathered_with_gpu(gathered, start, step, None);
    }

    /// Like [`HostHeap::make_gathered`], additionally offloading aliased
    /// constant buffer view records (`kind == 1`) to `TarponTranslateHeapAhead`
    /// when `TARPON_GPU_HEAPS=1` and `records_gpu` is available.
    pub(crate) fn make_gathered_with_gpu(
        &self,
        gathered: &mut Vec<(u32, [u32; 3])>,
        start: u64,
        step: u64,
        records_gpu: Option<u64>,
    ) {
        if gathered.is_empty() {
            return;
        }
        if let Some(records_gpu) = records_gpu
            && !self.sampler
            && crate::descriptor::gpu_views::enabled()
        {
            self.translate_gpu_views(gathered, records_gpu, start, step);
            if gathered.is_empty() {
                return;
            }
        }
        if let Some(records_gpu) = records_gpu
            && !self.sampler
            && crate::descriptor::gpu::enabled()
        {
            self.translate_gpu_constants(gathered, records_gpu, start, step);
            if gathered.is_empty() {
                return;
            }
        }
        let at = |i: u32| start + u64::from(i) * step;
        // `TARPON_SYNC_PARALLEL`: in parts on several threads.
        crate::sync_parallel::make(gathered, |part| {
            if quick::on() && !self.sampler {
                self.mirror_synced_batch::<true>(part, at);
            } else {
                self.mirror_synced_batch::<false>(part, at);
            }
        });
    }

    /// Offloads non-constant views (`kind == 0`, non-deferred `kind == 2`,
    /// and zero/foreign clears) to the GPU via `TarponTranslateViewsAhead`.
    /// Materializes newly seen views once into a staging slot, writes their
    /// `ViewRow` (and `PlacedKey`) via `TarponWriteAhead`, and queues the
    /// translation across the heap and side tables.
    fn translate_gpu_views(
        &self,
        gathered: &mut Vec<(u32, [u32; 3])>,
        records_gpu: u64,
        start: u64,
        step: u64,
    ) {
        use crate::descriptor::gpu::{self, HeapRun};
        use crate::descriptor::gpu_views;
        use crate::descriptor::{KIND_SHIFT, PLACED};

        let started = std::time::Instant::now();
        let at_once = placed_at_once();
        let at = |i: u32| start + u64::from(i) * step;

        let (again, retired) = GPU_VIEWS_SCRATCH.with(|cell| {
            let mut scratch_guard = cell.borrow_mut();
            let s = &mut *scratch_guard;
            s.clear();

            for &(index, record) in gathered.iter() {
                if index >= self.count {
                    s.remaining.push((index, record));
                    continue;
                }
                let [tag, view_i, generation] = record;
                if tag != VIEW_TAG || generation == 0 {
                    s.candidates.push((index, record));
                    s.slot_kidx.push(None);
                    continue;
                }
                let kind = generation >> KIND_SHIFT;
                if kind != 0 && kind != PLACED {
                    s.remaining.push((index, record));
                    continue;
                }
                if kind == 0
                    && (view_i >= gpu_views::KIND0_CAPACITY
                        || !view_gen_current(view_i, generation))
                {
                    s.remaining.push((index, record));
                    continue;
                }
                let key = u64::from(generation) << 32 | u64::from(view_i);
                let next_idx = s.unique_keys.len();
                let kidx = match s.key_to_idx.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => *e.get(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        s.unique_keys.push(key);
                        *e.insert(next_idx)
                    }
                };
                s.candidates.push((index, record));
                s.slot_kidx.push(Some(kidx));
            }

            if s.candidates.is_empty() {
                return (Vec::new(), Vec::new());
            }

            let pins = views_at_batch(&s.unique_keys);
            let eligible: Vec<Option<&View>> = pins
                .iter()
                .map(|pin| {
                    let view = pin.as_deref()?;
                    if is_sampler(view) != self.sampler || defer_placed(view, at_once) {
                        return None;
                    }
                    Some(view)
                })
                .collect();

            s.key_map.resize(s.unique_keys.len(), None);
            let candidate_count = s.candidates.len();
            s.active.reserve(candidate_count);
            for c_idx in 0..candidate_count {
                let (index, record) = s.candidates[c_idx];
                match s.slot_kidx[c_idx] {
                    None => s.active.push((index, record, None)),
                    Some(kidx) => {
                        if eligible[kidx].is_some() {
                            if s.key_map[kidx].is_none() {
                                s.key_map[kidx] = Some(s.need_key_indices.len());
                                s.need_key_indices.push(kidx);
                            }
                            s.active.push((index, record, Some(kidx)));
                        } else {
                            s.remaining.push((index, record));
                        }
                    }
                }
            }

            if s.active.is_empty() {
                return (Vec::new(), Vec::new());
            }

            for &k in &s.need_key_indices {
                s.batch_keys.push(s.unique_keys[k]);
            }
            let (resolved_list, published) = {
                let key_to_idx = &s.key_to_idx;
                let batch_keys = &s.batch_keys;
                gpu_views::resolve_or_publish_batch(batch_keys, |key, staging_cpu| {
                    let kidx = key_to_idx[&key];
                    eligible[kidx].and_then(|view| materialize_view(view, staging_cpu))
                })
            };

            let active_count = s.active.len();
            s.live_candidates.reserve(active_count);
            s.live_kidx.reserve(active_count);
            for a_idx in 0..active_count {
                let (index, record, orig_kidx) = s.active[a_idx];
                if let Some(kidx) = orig_kidx {
                    let r_idx = s.key_map[kidx].expect("mapped");
                    if resolved_list[r_idx].is_none() {
                        s.remaining.push((index, record));
                        continue;
                    }
                }
                s.live_candidates.push((index, record));
                s.live_kidx.push(orig_kidx);
            }

            if s.live_candidates.is_empty() {
                return (Vec::new(), Vec::new());
            }

            let mut fell_back = false;
            {
                let _slots = self.made.all();
                let s = &mut *s;
                let live = live_records(&s.live_candidates, &at);
                let live_len = s.live_candidates.len();
                s.ops.reserve(live_len);
                s.indices.reserve(live_len);
                let mut null_count = 0u64;
                let mut kind0_count = 0u64;
                let mut kind2_count = 0u64;

                for (entry_idx, &live_opt) in live.iter().enumerate() {
                    let (index, snapshot) = s.live_candidates[entry_idx];
                    let Some(live_rec) = live_opt else {
                        continue;
                    };
                    if live_rec != snapshot {
                        s.again.push(index);
                        continue;
                    }
                    match s.live_kidx[entry_idx] {
                        None => {
                            if self.made.get(index) != Some(0) {
                                s.ops.push(GpuViewOp::Null(index));
                                s.indices.push(index);
                                null_count += 1;
                            }
                        }
                        Some(kidx) => {
                            let key = s.unique_keys[kidx];
                            if self.made.get(index) == Some(key) {
                                continue;
                            }
                            let r_idx = s.key_map[kidx].expect("mapped");
                            let row = resolved_list[r_idx].as_ref().expect("resolved");
                            let ready = if row.is_tex && row.kept.is_none() {
                                0
                            } else {
                                key
                            };
                            let kind = ((key >> 32) as u32) >> KIND_SHIFT;
                            if kind == 0 {
                                kind0_count += 1;
                            } else {
                                kind2_count += 1;
                            }
                            s.ops.push(GpuViewOp::Live {
                                index,
                                key,
                                ready,
                                r_idx,
                            });
                            s.indices.push(index);
                        }
                    }
                }

                if !s.ops.is_empty() {
                    if s.indices.windows(2).any(|w| w[0] > w[1]) {
                        s.indices.sort_unstable();
                        s.indices.dedup();
                    }
                    let runs: Vec<HeapRun> = gpu::coalesce_runs(&s.indices);
                    let (strides_gpu, marks_gpu, addresses_gpu, address_slots) =
                        self.side_table_gpu_addrs();
                    if let Some(dying_count) = gpu_views::translate_views_ahead(
                        &self.heap,
                        self.count,
                        records_gpu,
                        step as u32,
                        VIEW_TAG,
                        strides_gpu,
                        marks_gpu,
                        addresses_gpu,
                        address_slots,
                        &runs,
                    ) {
                        s.template_ids.resize(resolved_list.len(), None);
                        s.kept_updates.reserve(s.ops.len());
                        let mut viewed_updates: Vec<(u32, crate::bindless::BatchUpdate<'_>)> =
                            Vec::with_capacity(s.ops.len());
                        let texture_epoch = crate::shadow::lookup_epoch();

                        let mut set_word = usize::MAX;
                        let mut set_mask = 0u64;
                        let mut clr_word = usize::MAX;
                        let mut clr_mask = 0u64;

                        let ops_len = s.ops.len();
                        for o_idx in 0..ops_len {
                            match s.ops[o_idx] {
                                GpuViewOp::Null(index) => {
                                    self.ready[index as usize].store(0, Ordering::Relaxed);
                                    self.synced[index as usize].store(0, Ordering::Relaxed);
                                    self.made.set(index, 0);
                                    let word = (index / 64) as usize;
                                    if word != clr_word {
                                        if clr_word != usize::MAX && clr_mask != 0 {
                                            self.made_nonzero[clr_word]
                                                .fetch_and(!clr_mask, Ordering::Release);
                                        }
                                        clr_word = word;
                                        clr_mask = 0;
                                    }
                                    clr_mask |= 1u64 << (index & 63);
                                    if self.kept(index) {
                                        s.kept_updates.push((index, KeptUpdate::Clear));
                                    }
                                    viewed_updates
                                        .push((index, crate::bindless::BatchUpdate::Clear));
                                }
                                GpuViewOp::Live {
                                    index,
                                    key,
                                    ready,
                                    r_idx,
                                } => {
                                    self.ready[index as usize].store(ready, Ordering::Release);
                                    self.synced[index as usize].store(key, Ordering::Release);
                                    self.made.set(index, key);
                                    let word = (index / 64) as usize;
                                    if word != set_word {
                                        if set_word != usize::MAX && set_mask != 0 {
                                            self.made_nonzero[set_word]
                                                .fetch_or(set_mask, Ordering::Release);
                                        }
                                        set_word = word;
                                        set_mask = 0;
                                    }
                                    set_mask |= 1u64 << (index & 63);

                                    let row = resolved_list[r_idx].as_ref().expect("resolved");
                                    if let Some(tid) = s.template_ids[r_idx] {
                                        s.kept_updates.push((index, KeptUpdate::Template(tid)));
                                    } else if row.kept.is_some() {
                                        let tid = s.template_kept.len();
                                        s.template_kept.push(row.kept.clone());
                                        s.template_ids[r_idx] = Some(tid);
                                        s.kept_updates.push((index, KeptUpdate::Template(tid)));
                                    } else if self.kept(index) {
                                        s.kept_updates.push((index, KeptUpdate::Clear));
                                    }
                                    let epoch = if matches!(
                                        row.seen,
                                        Some(crate::bindless::Seen::Buffer(..))
                                    ) {
                                        row.seen_epoch
                                    } else {
                                        texture_epoch
                                    };
                                    viewed_updates.push((
                                        index,
                                        crate::bindless::BatchUpdate::Quick(&row.seen, epoch),
                                    ));
                                }
                            }
                        }
                        if clr_word != usize::MAX && clr_mask != 0 {
                            self.made_nonzero[clr_word].fetch_and(!clr_mask, Ordering::Release);
                        }
                        if set_word != usize::MAX && set_mask != 0 {
                            self.made_nonzero[set_word].fetch_or(set_mask, Ordering::Release);
                        }
                        if !s.kept_updates.is_empty() {
                            self.keep_batch_entries(
                                &mut s.kept_updates,
                                &s.template_kept,
                                &mut s.retired,
                            );
                        }
                        if !viewed_updates.is_empty() {
                            let retry_start = s.again.len();
                            self.viewed
                                .set_batch_resolved::<true>(&viewed_updates, &mut s.again);
                            for &retry_idx in &s.again[retry_start..] {
                                self.ready[retry_idx as usize].store(0, Ordering::Relaxed);
                                self.synced[retry_idx as usize].store(0, Ordering::Relaxed);
                                self.made.set(retry_idx, u64::MAX);
                                self.set_made_nonzero(retry_idx, true);
                            }
                        }
                        gpu_views::record_stats(
                            s.ops.len() as u64,
                            null_count,
                            kind0_count,
                            kind2_count,
                            runs.len() as u64,
                            published,
                            dying_count as u64,
                            started.elapsed().as_micros() as u64,
                        );
                    } else {
                        fell_back = true;
                    }
                }
            }

            if !fell_back {
                std::mem::swap(gathered, &mut s.remaining);
            }
            (std::mem::take(&mut s.again), std::mem::take(&mut s.retired))
        });

        crate::host::retire_all(retired);
        for index in again {
            self.mirror(index, at(index), false);
        }
    }

    /// Offloads aliased inline CBV slots (`kind == 1`) from `gathered` to the
    /// GPU via `TarponTranslateHeapAhead` (`MODE_CONSTANTS_ONLY`), updating
    /// `strides` (`= 4`), `marks`, `addresses`, `kept`, `viewed`, and
    /// `made`/`synced`/`ready`/`made_nonzero` so the CPU skips descriptor
    /// creation and copies for those slots.
    fn translate_gpu_constants(
        &self,
        gathered: &mut Vec<(u32, [u32; 3])>,
        records_gpu: u64,
        start: u64,
        step: u64,
    ) {
        use crate::descriptor::gpu;

        let started = std::time::Instant::now();
        let ranges = gpu::copy_ranges();
        if ranges.is_empty() {
            return;
        }
        let mut candidates: Vec<(u32, [u32; 3])> = Vec::new();
        let mut remaining: Vec<(u32, [u32; 3])> = Vec::with_capacity(gathered.len());
        for &(index, record) in gathered.iter() {
            let [tag, view, generation] = record;
            if tag == VIEW_TAG
                && index < self.count
                && let Some((addr, size)) = gpu::decode_constant(view, generation)
                && gpu::covered_by_ranges(&ranges, addr, size)
            {
                candidates.push((index, record));
            } else {
                remaining.push((index, record));
            }
        }
        if candidates.is_empty() {
            return;
        }

        let at = |i: u32| start + u64::from(i) * step;
        let addr_data = self
            .addresses
            .get()
            .and_then(Option::as_ref)
            .map(|&(_, data, _)| data);
        let addr_slots = self.address_slots();
        let mut again: Vec<u32> = Vec::new();
        let mut retired: Vec<RetiredView> = Vec::new();
        let mut fell_back = false;

        {
            let _slots = self.made.all();
            let live = live_records(&candidates, &at);
            let mut to_gpu: Vec<(u32, u64)> = Vec::with_capacity(candidates.len());
            for (entry_idx, &(index, snapshot)) in candidates.iter().enumerate() {
                let Some(live) = live[entry_idx] else {
                    continue;
                };
                if live != snapshot {
                    again.push(index);
                    continue;
                }
                let key = u64::from(snapshot[2]) << 32 | u64::from(snapshot[1]);
                if self.made.get(index) == Some(key) {
                    continue;
                }
                to_gpu.push((index, key));
            }
            if !to_gpu.is_empty() {
                let mut indices: Vec<u32> = to_gpu.iter().map(|&(i, _)| i).collect();
                if indices.windows(2).any(|w| w[0] > w[1]) {
                    indices.sort_unstable();
                    indices.dedup();
                }
                let runs = gpu::coalesce_runs(&indices);
                if gpu::translate_constants_ahead(
                    &self.heap,
                    self.count,
                    records_gpu,
                    step as u32,
                    VIEW_TAG,
                    &runs,
                    &ranges,
                ) {
                    let mut kept_clears: Vec<(u32, Kept)> = Vec::new();
                    for &(index, key) in &to_gpu {
                        self.ready[index as usize].store(0, Ordering::Relaxed);
                        self.synced[index as usize].store(0, Ordering::Relaxed);
                        // Critical: CBV raw buffers require stride == 4 even
                        // when overwriting a previous texture slot (stride 0).
                        self.write_stride(index, 4);
                        self.set_mark(index, None);
                        if let Some(data) = addr_data
                            && index < addr_slots
                        {
                            write_buffer_address(data, index as usize, 0, 0);
                        }
                        self.made.set(index, key);
                        if self.kept(index) {
                            kept_clears.push((index, None));
                        }
                    }
                    if !kept_clears.is_empty() {
                        self.keep_batch(kept_clears, &mut retired);
                    }
                    self.viewed.clear_batch(&indices);
                    // Publish made_nonzero bits before synced/ready.
                    let mut set_word = usize::MAX;
                    let mut set_mask = 0u64;
                    for &index in &indices {
                        let word = (index / 64) as usize;
                        if word != set_word {
                            if set_word != usize::MAX && set_mask != 0 {
                                self.made_nonzero[set_word].fetch_or(set_mask, Ordering::Release);
                            }
                            set_word = word;
                            set_mask = 0;
                        }
                        set_mask |= 1u64 << (index & 63);
                    }
                    if set_word != usize::MAX && set_mask != 0 {
                        self.made_nonzero[set_word].fetch_or(set_mask, Ordering::Release);
                    }
                    for &(index, key) in &to_gpu {
                        self.synced[index as usize].store(key, Ordering::Release);
                        self.ready[index as usize].store(key, Ordering::Release);
                    }
                    gpu::record_stats(
                        to_gpu.len() as u64,
                        runs.len() as u64,
                        started.elapsed().as_micros() as u64,
                    );
                } else {
                    fell_back = true;
                }
            }
        }

        crate::host::retire_all(retired);
        if fell_back {
            return;
        }
        *gathered = remaining;
        for index in again {
            self.mirror(index, at(index), false);
        }
    }

    /// Whether the view slot `i` was last made from is forgotten
    /// ([`stale_left_forget`]).
    fn left_view_gone(&self, i: u32) -> bool {
        let synced = self.synced[i as usize].load(Ordering::Acquire);
        synced != 0 && !view_gen_current(synced as u32, (synced >> 32) as u32)
    }

    #[allow(clippy::too_many_arguments)] // the sync's own, and where stale slots go
    fn sync_slots_bytes_mode(
        &self,
        slots: std::ops::Range<u32>,
        start: u64,
        step: u64,
        (buf_start, buf): (u64, &[u8]),
        fast: bool,
        quick_views: bool,
        gather: Option<&mut Vec<(u32, [u32; 3])>>,
    ) {
        let first = slots.start;
        let last = slots.end.min(self.count);
        if first >= last {
            return;
        }
        let at = |i: u32| start + u64::from(i) * step;
        let forgot = views_forgot();
        let b_first = first / SYNC_BLOCK_SLOTS;
        let b_last = (last - 1) / SYNC_BLOCK_SLOTS;
        let buf_end = buf_start.saturating_add(buf.len() as u64);
        let mut legacy_verify = false;

        let left = stale_left();
        let left_forget = left && stale_left_forget();
        if fast {
            let mut local_stale: Vec<(u32, [u32; 3])> = Vec::new();
            let stale: &mut Vec<(u32, [u32; 3])> = match gather {
                Some(gathered) => gathered,
                None => &mut local_stale,
            };
            let all_in_buf = at(first) >= buf_start && at(last - 1).saturating_add(12) <= buf_end;
            let step_usize = step as usize;
            for b in b_first..=b_last {
                let block_verified =
                    self.block_forgot[b as usize].load(Ordering::Acquire) == forgot;
                let s_first = (b * SYNC_BLOCK_SLOTS).max(first);
                let s_last = ((b + 1) * SYNC_BLOCK_SLOTS).min(last);
                // Load `made_nonzero` once per 64-slot word so empty slots avoid
                // per-slot Acquire atomic loads.
                let mut i = s_first;
                while i < s_last {
                    let word_idx = (i / 64) as usize;
                    let word_end = ((word_idx as u32 + 1) * 64).min(s_last);
                    let nonzero_word = self.made_nonzero[word_idx].load(Ordering::Acquire);
                    if all_in_buf {
                        let mut ptr = buf.as_ptr().wrapping_add((at(i) - buf_start) as usize);
                        while i < word_end {
                            // SAFETY: `all_in_buf` checks `[at(first), at(last - 1) + 12)`
                            // lies inside `[buf_start, buf_start + buf.len())`.
                            let record = unsafe { ptr.cast::<[u32; 3]>().read_unaligned() };
                            ptr = ptr.wrapping_add(step_usize);
                            let [tag, view, generation] = record;
                            if tag != VIEW_TAG || generation == 0 {
                                if (nonzero_word >> (i & 63)) & 1 != 0
                                    && (!(left && tag != VIEW_TAG)
                                        || (left_forget
                                            && !block_verified
                                            && self.left_view_gone(i)))
                                {
                                    stale.push((i, record));
                                }
                                i += 1;
                                continue;
                            }
                            let key = u64::from(generation) << 32 | u64::from(view);
                            let synced = self.synced[i as usize].load(Ordering::Acquire);
                            if synced == key {
                                if !block_verified && !view_gen_current(view, generation) {
                                    stale.push((i, record));
                                }
                                i += 1;
                                continue;
                            }
                            if view_gen_current(view, generation)
                                || synced != 0
                                || (nonzero_word >> (i & 63)) & 1 != 0
                            {
                                stale.push((i, record));
                            }
                            i += 1;
                        }
                    } else {
                        while i < word_end {
                            let addr = at(i);
                            let record = if addr >= buf_start && addr.saturating_add(12) <= buf_end
                            {
                                let off = (addr - buf_start) as usize;
                                // SAFETY: `off + 12 <= buf.len()`, unaligned copy of 12 bytes.
                                unsafe { buf.as_ptr().add(off).cast::<[u32; 3]>().read_unaligned() }
                            } else if !buf.is_empty() {
                                let mut raw = [0u8; 12];
                                if !crate::host::read_into(addr as *const u8, &mut raw) {
                                    i += 1;
                                    continue;
                                }
                                [
                                    u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                                    u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
                                    u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
                                ]
                            } else {
                                // SAFETY: direct test path (`sync_slots`) in committed memory.
                                unsafe { (addr as *const [u32; 3]).read_unaligned() }
                            };
                            let [tag, view, generation] = record;
                            if tag != VIEW_TAG || generation == 0 {
                                if (nonzero_word >> (i & 63)) & 1 != 0
                                    && (!(left && tag != VIEW_TAG)
                                        || (left_forget
                                            && !block_verified
                                            && self.left_view_gone(i)))
                                {
                                    stale.push((i, record));
                                }
                                i += 1;
                                continue;
                            }
                            let key = u64::from(generation) << 32 | u64::from(view);
                            let synced = self.synced[i as usize].load(Ordering::Acquire);
                            if synced == key {
                                if !block_verified && !view_gen_current(view, generation) {
                                    stale.push((i, record));
                                }
                                i += 1;
                                continue;
                            }
                            if view_gen_current(view, generation)
                                || synced != 0
                                || (nonzero_word >> (i & 63)) & 1 != 0
                            {
                                stale.push((i, record));
                            }
                            i += 1;
                        }
                    }
                }
            }
            if !local_stale.is_empty() {
                if quick_views && !self.sampler {
                    self.mirror_synced_batch::<true>(&local_stale, at);
                } else {
                    self.mirror_synced_batch::<false>(&local_stale, at);
                }
            }
        } else {
            let legacy_fast = sync_fast_enabled();
            let blocks_verified = legacy_fast
                && (b_first..=b_last)
                    .all(|b| self.block_forgot[b as usize].load(Ordering::Acquire) == forgot);

            let mut stale: Vec<u32> = Vec::new();
            let mut candidates: Vec<(u32, [u32; 3])> = Vec::new();

            for i in first..last {
                let addr = at(i);
                let record = if addr >= buf_start && addr.saturating_add(12) <= buf_end {
                    let off = (addr - buf_start) as usize;
                    // SAFETY: `off + 12 <= buf.len()`, unaligned copy of 12 bytes.
                    unsafe { buf.as_ptr().add(off).cast::<[u32; 3]>().read_unaligned() }
                } else if !buf.is_empty() {
                    let mut raw = [0u8; 12];
                    if !crate::host::read_into(addr as *const u8, &mut raw) {
                        continue;
                    }
                    [
                        u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
                        u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
                        u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
                    ]
                } else {
                    // SAFETY: direct test path (`sync_slots`) in committed memory.
                    unsafe { (addr as *const [u32; 3]).read_unaligned() }
                };
                let [tag, view, generation] = record;
                if tag != VIEW_TAG {
                    let gone = left_forget && !blocks_verified && self.left_view_gone(i);
                    if (!left || gone) && (!legacy_fast || self.made_is_nonzero(i)) {
                        stale.push(i);
                    }
                    continue;
                }
                let key = u64::from(generation) << 32 | u64::from(view);
                if blocks_verified && self.ready[i as usize].load(Ordering::Acquire) == key {
                    continue;
                }
                candidates.push((i, record));
            }

            if !candidates.is_empty() {
                let records: Vec<[u32; 3]> = candidates.iter().map(|&(_, r)| r).collect();
                let mut current = Vec::with_capacity(records.len());
                views_current_into(&records, &mut current);
                let _slots = self.made.all();
                for (&(i, [_, view, generation]), is_current) in candidates.iter().zip(current) {
                    let changed = match self.made.get(i) {
                        Some(m) if is_current => {
                            m != (u64::from(generation) << 32 | u64::from(view))
                        }
                        Some(m) => m != 0,
                        None => true,
                    };
                    if changed {
                        stale.push(i);
                    }
                }
            }

            for i in stale {
                self.mirror(i, at(i), false);
            }
            legacy_verify = legacy_fast;
        }

        if fast || legacy_verify {
            for b in b_first..=b_last {
                let b_start = b * SYNC_BLOCK_SLOTS;
                let b_end = ((b + 1) * SYNC_BLOCK_SLOTS).min(self.count);
                if first <= b_start && last >= b_end {
                    self.block_forgot[b as usize].store(forgot, Ordering::Release);
                }
            }
        }
    }

    /// Mirrors a page's stale slots (`for_draw == false`) under one hold each
    /// of `VIEWS`, `self.made`, `self.kept`, `self.viewed`, and `shadow::READS`,
    /// deduplicating `prepare` and descriptor creation via [`StagingHeap`] +
    /// `CopyDescriptorsSimple`.
    ///
    /// When quick sync is enabled on a view heap, each unique buffer-SRV or
    /// CBV record in the page is resolved once outside `self.made` via
    /// [`quick::resolve`], avoiding repeated shadow and bindless lookups under
    /// `self.made`.
    fn mirror_synced_batch<const QUICK: bool>(
        &self,
        stale: &[(u32, [u32; 3])],
        at: impl Fn(u32) -> u64,
    ) {
        let _making = MakeTimer(std::time::Instant::now(), stale.len() as u64);
        let keying = std::time::Instant::now();
        crate::descriptor::sync_stat(crate::descriptor::SyncStat::Batches, 1);
        struct CachedTemplate {
            src: D3D12_CPU_DESCRIPTOR_HANDLE,
            // Shared by the slots made from it (`TARPON_KEEP_SHARED=1`).
            kept: std::rc::Rc<Option<Kept>>,
            mark: Option<(u32, u32)>,
            quick: bool,
        }

        type KeyIndex = (Vec<u64>, Vec<u32>, Vec<Option<usize>>);

        fn key_index(
            stale: &[(u32, [u32; 3])],
            mut key_to_idx: HashMap<u64, usize, impl std::hash::BuildHasher>,
        ) -> KeyIndex {
            let mut unique_keys: Vec<u64> = Vec::new();
            let mut key_counts: Vec<u32> = Vec::new();
            let mut slot_key_idx: Vec<Option<usize>> = Vec::with_capacity(stale.len());
            for &(_, [tag, view, generation]) in stale {
                if tag == VIEW_TAG && generation != 0 {
                    let key = u64::from(generation) << 32 | u64::from(view);
                    let idx = match key_to_idx.get(&key) {
                        Some(&idx) => {
                            key_counts[idx] += 1;
                            idx
                        }
                        None => {
                            let idx = unique_keys.len();
                            unique_keys.push(key);
                            key_counts.push(1);
                            key_to_idx.insert(key, idx);
                            idx
                        }
                    };
                    slot_key_idx.push(Some(idx));
                } else {
                    slot_key_idx.push(None);
                }
            }

            (unique_keys, key_counts, slot_key_idx)
        }

        let (unique_keys, key_counts, slot_key_idx) = if QUICK {
            key_index(
                stale,
                HashMap::with_capacity_and_hasher(
                    stale.len() / 2,
                    crate::census_maps::Hashing::Fold,
                ),
            )
        } else {
            key_index(stale, HashMap::new())
        };

        use crate::descriptor::{SyncStat as S, sync_stat};
        let lap = |stat: S, since: &mut std::time::Instant| {
            let now = std::time::Instant::now();
            sync_stat(stat, (now - *since).as_micros() as u64);
            *since = now;
        };
        let mut clock = keying;
        lap(S::KeyUs, &mut clock);
        let at_once = placed_at_once();
        let pins = views_at_batch(&unique_keys);
        // Initialize the staging heap before acquiring `self.made`.
        let staging = self.staging();
        let host = host();
        // `TARPON_VIEW_CACHE`: descriptors kept across syncs by record
        // (`view_cache`); a hit takes a template slot here, before preparing.
        let cache = view_cache::Cache::of(self.sampler);
        let mut templates: Vec<Option<CachedTemplate>> =
            (0..unique_keys.len()).map(|_| None).collect();
        // `TARPON_SYNC_PARALLEL`: a part's templates in its own lane.
        let (mut next_template, templates_end) = crate::sync_parallel::templates(
            staging.map_or(
                if self.sampler { 1 } else { STAGING_NULL_SLOTS } + STAGING_NULL_RUN,
                StagingHeap::templates_start,
            ),
            staging.map_or(0, |st| st.count),
        );
        let mut cached: Vec<bool> = vec![false; unique_keys.len()];
        let mut stamps: Vec<Option<view_cache::Stamp>> = Vec::with_capacity(unique_keys.len());
        let mut resolved_bufs: Vec<Option<quick::ResolvedBuffer>> =
            Vec::with_capacity(if QUICK { unique_keys.len() } else { 0 });
        let mut defer: Vec<bool> = Vec::with_capacity(unique_keys.len());
        let mut is_tex: Vec<bool> = Vec::with_capacity(unique_keys.len());
        let mut strides: Vec<u32> = Vec::with_capacity(unique_keys.len());
        for (kidx, pin) in pins.iter().enumerate() {
            if let Some(view) = pin.as_deref() {
                if let (Some(c), Some(st)) = (cache, staging)
                    && next_template < templates_end
                    && let Some(hit) = c.take(unique_keys[kidx], view, st.cpu(next_template))
                {
                    let src = st.cpu(next_template);
                    next_template += 1;
                    strides.push(hit.stride);
                    defer.push(false);
                    is_tex.push(hit.is_tex);
                    if QUICK {
                        resolved_bufs.push(None);
                    }
                    templates[kidx] = Some(CachedTemplate {
                        src,
                        kept: std::rc::Rc::new(hit.kept),
                        mark: hit.mark,
                        quick: false,
                    });
                    cached[kidx] = true;
                    stamps.push(None);
                    continue;
                }
                if QUICK && let Some(resolved_buf) = quick::resolve(view) {
                    strides.push(resolved_buf.stride);
                    defer.push(false);
                    is_tex.push(false);
                    stamps.push(cache.map(|_| view_cache::Stamp::Epoch(resolved_buf.epoch)));
                    resolved_bufs.push(Some(resolved_buf));
                    continue;
                }
                if QUICK {
                    resolved_bufs.push(None);
                }
                let later = defer_placed(view, at_once);
                if !later {
                    prepare(view);
                }
                // Taken after preparing and before making: an epoch only
                // grows, and a texture made again is another one, so a stamp
                // that still holds once the view is made is what it was
                // made from.
                stamps.push(if cache.is_some() && !later {
                    view_cache::stamp_now(view)
                } else {
                    None
                });
                defer.push(later);
                is_tex.push(is_texture(view));
                strides.push(stride_word(view));
            } else {
                if QUICK {
                    resolved_bufs.push(None);
                }
                stamps.push(None);
                defer.push(false);
                is_tex.push(false);
                strides.push(0);
            }
        }

        #[cfg(test)]
        if QUICK {
            quick::run_topology_hook(false);
        }
        lap(S::PrepareUs, &mut clock);

        let mut again: Vec<u32> = Vec::new();
        let mut retired = Vec::with_capacity(stale.len());

        {
            struct CopyQueue {
                dsts: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
                srcs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
                counts: Vec<u32>,
                last_null_end: Option<u32>,
                has_run: bool,
            }
            impl CopyQueue {
                fn with_capacity(cap: usize) -> Self {
                    Self {
                        dsts: Vec::with_capacity(cap),
                        srcs: Vec::with_capacity(cap),
                        counts: Vec::with_capacity(cap),
                        last_null_end: None,
                        has_run: false,
                    }
                }
                #[inline]
                fn push_null(
                    &mut self,
                    index: u32,
                    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
                    null_run_src: D3D12_CPU_DESCRIPTOR_HANDLE,
                ) {
                    if self.last_null_end == Some(index)
                        && let Some(last_count) = self.counts.last_mut()
                        && *last_count < STAGING_NULL_RUN
                    {
                        *last_count += 1;
                        self.last_null_end = Some(index + 1);
                        self.has_run = true;
                    } else {
                        self.dsts.push(dst);
                        self.srcs.push(null_run_src);
                        self.counts.push(1);
                        self.last_null_end = Some(index + 1);
                    }
                }
                #[inline]
                fn push_one(
                    &mut self,
                    dst: D3D12_CPU_DESCRIPTOR_HANDLE,
                    src: D3D12_CPU_DESCRIPTOR_HANDLE,
                ) {
                    self.last_null_end = None;
                    self.dsts.push(dst);
                    self.srcs.push(src);
                    self.counts.push(1);
                }
            }
            // `TARPON_SYNC_PARALLEL`: a part holds its own slots' stripes.
            let _slots = self.made.for_batch();
            let mut kept_updates: Vec<(u32, KeptVal)> = Vec::with_capacity(stale.len());
            let share_kept = keep_shared_on();
            let mut copies = CopyQueue::with_capacity(stale.len());
            let mut viewed_updates: Vec<(u32, crate::bindless::BatchUpdate<'_>)> = if self.sampler {
                Vec::new()
            } else {
                Vec::with_capacity(stale.len())
            };
            let mut forgot_reads: Vec<u32> = Vec::new();
            let mut finalize: Vec<(u32, u64, u64)> = Vec::with_capacity(stale.len());
            // What the slots took, for the frame report's line.
            let (mut unchanged, mut from_template, mut deferred, mut nulled) =
                (0u64, 0u64, 0u64, 0u64);
            // Of the slots made null: over zeros, over a record of ours (a
            // released view's, or of the other heap kind); and of those
            // made, made again from the record they were made null from
            // (`TARPON_VIEW_PROBE=1`).
            let (mut nulled_zeros, mut nulled_records, mut as_before) = (0u64, 0u64, 0u64);
            let probe = crate::descriptor::view_probe();
            let mut created_count = 0u64;
            let mut created: Vec<u64> = Vec::new();
            let mut create_us = 0u64;
            let make_marked = |view: &View,
                               at: D3D12_CPU_DESCRIPTOR_HANDLE,
                               key: u64,
                               create_us: &mut u64,
                               created_count: &mut u64,
                               created: &mut Vec<u64>| {
                let started = std::time::Instant::now();
                let made = make_marked(view, at);
                *create_us += started.elapsed().as_micros() as u64;
                *created_count += 1;
                if probe {
                    created.push(key);
                }
                made
            };
            let create_resolved = |h: &crate::host::Host,
                                   resolved_buf: &quick::ResolvedBuffer,
                                   at: D3D12_CPU_DESCRIPTOR_HANDLE,
                                   key: u64,
                                   create_us: &mut u64,
                                   created_count: &mut u64,
                                   created: &mut Vec<u64>| {
                let started = std::time::Instant::now();
                // SAFETY: live buffer held by `resolved_buf` and slot of our heap.
                unsafe {
                    h.device.CreateShaderResourceView(
                        &resolved_buf.buffer,
                        Some(&resolved_buf.desc),
                        at,
                    );
                }
                *create_us += started.elapsed().as_micros() as u64;
                *created_count += 1;
                if probe {
                    created.push(key);
                }
            };
            let addr_data = self
                .addresses
                .get()
                .and_then(Option::as_ref)
                .map(|&(_, data, _)| data);
            let addr_slots = self.address_slots();
            // The live records of every stale slot, read under `self.made`
            // (`live_records`).
            let mut split = loop_split::Split::new();
            let live = live_records(stale, &at);
            split.lap(0);
            for (entry_idx, &(index, snapshot)) in stale.iter().enumerate() {
                // Re-read live title memory under `self.made`: if a title
                // thread overwrote the slot since the page snapshot (including
                // during `prepare` or `quick::resolve`), defer to `mirror`
                // after dropping locks.
                let Some(live) = live[entry_idx] else {
                    split.lap(1);
                    continue;
                };
                if live != snapshot {
                    again.push(index);
                    split.lap(1);
                    continue;
                }
                let resolved = slot_key_idx[entry_idx].and_then(|kidx| {
                    let [_, view_i, generation] = snapshot;
                    if !view_gen_current(view_i, generation) {
                        return None;
                    }
                    pins[kidx]
                        .as_deref()
                        .filter(|view| is_sampler(view) == self.sampler)
                        .map(|view| (kidx, unique_keys[kidx], view))
                });
                split.lap(1);
                let Some((kidx, key, view)) = resolved else {
                    if self.made.get(index) != Some(0) {
                        nulled += 1;
                        // What the title wrote there, for the report.
                        if snapshot == [0; 3] {
                            nulled_zeros += 1;
                        } else if snapshot[0] == VIEW_TAG {
                            nulled_records += 1;
                        }
                        if probe {
                            crate::descriptor::note_nulled(
                                self.id,
                                index,
                                self.made.get(index).unwrap_or(0),
                            );
                        }
                        self.ready[index as usize].store(0, Ordering::Relaxed);
                        self.synced[index as usize].store(0, Ordering::Relaxed);
                        self.made.set(index, 0);
                        if let (Some(_), Some(st)) = (host, staging) {
                            copies.push_null(index, self.cpu(index), st.null_run());
                        } else if self.sampler {
                            self.null_sampler(index);
                        } else {
                            null_view(self.cpu(index));
                        }
                        self.write_stride(index, 0);
                        self.set_mark(index, None);
                        if let Some(data) = addr_data
                            && index < addr_slots
                        {
                            write_address(data, index as usize, None);
                        }
                        if self.kept(index) {
                            kept_updates.push((index, KeptVal::Own(None)));
                        }
                        if !self.sampler {
                            viewed_updates.push((index, crate::bindless::BatchUpdate::Clear));
                        }
                        finalize.push((index, 0, 0));
                    }
                    split.lap(2);
                    continue;
                };
                if self.made.get(index) == Some(key) {
                    unchanged += 1;
                    split.lap(3);
                    continue;
                }
                if probe && crate::descriptor::made_as_before(self.id, index, key) {
                    as_before += 1;
                }
                let resolved_buf = resolved_bufs
                    .get(kidx)
                    .and_then(Option::as_ref)
                    .filter(|buffer| buffer.current());
                if resolved_buf.is_none() && templates[kidx].as_ref().is_some_and(|t| t.quick) {
                    // The mapping changed since quick preparation. Previously
                    // queued copies still name their staging slot. Later copies
                    // need a new template made from the current mapping.
                    templates[kidx] = None;
                }
                self.ready[index as usize].store(0, Ordering::Relaxed);
                self.synced[index as usize].store(0, Ordering::Relaxed);
                self.write_stride(index, strides[kidx]);
                if let Some(data) = addr_data
                    && index < addr_slots
                {
                    if let Some(resolved_buf) = resolved_buf {
                        write_buffer_address(
                            data,
                            index as usize,
                            resolved_buf.address,
                            resolved_buf.records,
                        );
                    } else {
                        write_address(data, index as usize, Some(view));
                    }
                }
                let later = defer[kidx];
                let keep_old = later && at_once == PlacedAtOnce::Keep && self.kept(index);
                if later {
                    forgot_reads.push(index);
                } else {
                    self.viewed.owed_made(index);
                }
                self.made.set(index, key);
                split.lap(4);

                // `TARPON_KEEP_SHARED=1`: a template's hold, shared.
                let mut shared_kept: Option<std::rc::Rc<Option<Kept>>> = None;
                let (kept, mark) = if later {
                    deferred += 1;
                    if !self.sampler && !keep_old {
                        if let (Some(_), Some(st)) = (host, staging) {
                            let null_slot = null_slot_index(false, Some(view));
                            copies.push_one(self.cpu(index), st.cpu(null_slot));
                        } else {
                            null_for(view, self.cpu(index));
                        }
                    }
                    (None, None)
                } else if let Some(resolved_buf) = resolved_buf {
                    if (key_counts[kidx] >= 2 || cache.is_some())
                        && let (Some(h), Some(st)) = (host, staging)
                    {
                        if let Some(tpl) = &templates[kidx] {
                            from_template += 1;
                            copies.push_one(self.cpu(index), tpl.src);
                            if share_kept {
                                shared_kept = Some(tpl.kept.clone());
                                (None, None)
                            } else {
                                (tpl.kept.as_ref().clone(), None)
                            }
                        } else if next_template < templates_end {
                            let t = next_template;
                            next_template += 1;
                            create_resolved(
                                h,
                                resolved_buf,
                                st.cpu(t),
                                key,
                                &mut create_us,
                                &mut created_count,
                                &mut created,
                            );
                            let k = Some(Some((resolved_buf.buffer.clone(), resolved_buf.held())));
                            let src = st.cpu(t);
                            if let (Some(c), Some(stamp)) = (cache, &stamps[kidx]) {
                                c.keep(
                                    key,
                                    view,
                                    stamp,
                                    src,
                                    k.clone(),
                                    None,
                                    strides[kidx],
                                    is_tex[kidx],
                                    Some(resolved_buf.proof()),
                                );
                            }
                            copies.push_one(self.cpu(index), src);
                            templates[kidx] = Some(CachedTemplate {
                                src,
                                kept: std::rc::Rc::new(k.clone()),
                                mark: None,
                                quick: true,
                            });
                            (k, None)
                        } else {
                            create_resolved(
                                h,
                                resolved_buf,
                                self.cpu(index),
                                key,
                                &mut create_us,
                                &mut created_count,
                                &mut created,
                            );
                            (
                                Some(Some((resolved_buf.buffer.clone(), resolved_buf.held()))),
                                None,
                            )
                        }
                    } else if let Some(h) = host {
                        create_resolved(
                            h,
                            resolved_buf,
                            self.cpu(index),
                            key,
                            &mut create_us,
                            &mut created_count,
                            &mut created,
                        );
                        (
                            Some(Some((resolved_buf.buffer.clone(), resolved_buf.held()))),
                            None,
                        )
                    } else {
                        (None, None)
                    }
                } else if (key_counts[kidx] >= 2 || cache.is_some())
                    && let (Some(_), Some(st)) = (host, staging)
                {
                    if let Some(tpl) = &templates[kidx] {
                        from_template += 1;
                        if cached[kidx] {
                            view_cache::stat(view_cache::SERVED, 1);
                        }
                        copies.push_one(self.cpu(index), tpl.src);
                        if share_kept {
                            shared_kept = Some(tpl.kept.clone());
                            (None, tpl.mark)
                        } else {
                            (tpl.kept.as_ref().clone(), tpl.mark)
                        }
                    } else if next_template < templates_end {
                        let t = next_template;
                        next_template += 1;
                        let (k, m) = make_marked(
                            view,
                            st.cpu(t),
                            key,
                            &mut create_us,
                            &mut created_count,
                            &mut created,
                        );
                        let src = if k.is_none() && !self.sampler {
                            st.cpu(null_slot_index(false, Some(view)))
                        } else {
                            st.cpu(t)
                        };
                        if k.is_some()
                            && let (Some(c), Some(stamp)) = (cache, &stamps[kidx])
                        {
                            c.keep(
                                key,
                                view,
                                stamp,
                                src,
                                k.clone(),
                                m,
                                strides[kidx],
                                is_tex[kidx],
                                None,
                            );
                        }
                        copies.push_one(self.cpu(index), src);
                        templates[kidx] = Some(CachedTemplate {
                            src,
                            kept: std::rc::Rc::new(k.clone()),
                            mark: m,
                            quick: false,
                        });
                        (k, m)
                    } else {
                        let (k, m) = make_marked(
                            view,
                            self.cpu(index),
                            key,
                            &mut create_us,
                            &mut created_count,
                            &mut created,
                        );
                        if k.is_none() && !self.sampler {
                            let null_slot = null_slot_index(false, Some(view));
                            copies.push_one(self.cpu(index), st.cpu(null_slot));
                        }
                        (k, m)
                    }
                } else {
                    let (k, m) = make_marked(
                        view,
                        self.cpu(index),
                        key,
                        &mut create_us,
                        &mut created_count,
                        &mut created,
                    );
                    if k.is_none() && !self.sampler {
                        if let (Some(_), Some(st)) = (host, staging) {
                            let null_slot = null_slot_index(false, Some(view));
                            copies.push_one(self.cpu(index), st.cpu(null_slot));
                        } else {
                            null_for(view, self.cpu(index));
                        }
                    }
                    (k, m)
                };
                split.lap(5);

                if !keep_old {
                    self.set_mark(index, mark);
                }
                // `TARPON_KEEP_SHARED=1`: the template's, as a clone of it
                // would have been.
                let kept_some = kept.is_some() || shared_kept.as_ref().is_some_and(|t| t.is_some());
                if !self.sampler {
                    if let Some(resolved_buf) = resolved_buf
                        && kept_some
                    {
                        viewed_updates.push((
                            index,
                            crate::bindless::BatchUpdate::Quick(
                                &resolved_buf.seen,
                                resolved_buf.epoch,
                            ),
                        ));
                    } else {
                        viewed_updates
                            .push((index, crate::bindless::BatchUpdate::View(view, kept_some)));
                    }
                }
                let kept = match shared_kept {
                    Some(t) => KeptVal::Shared(t),
                    None => KeptVal::Own(kept.flatten()),
                };
                let ready = if is_tex[kidx] && kept.as_kept().is_none() {
                    0
                } else {
                    key
                };
                if !keep_old {
                    kept_updates.push((index, kept));
                }
                finalize.push((index, key, ready));
                split.lap(6);
            }

            lap(S::LoopUs, &mut clock);
            {
                sync_stat(S::Unchanged, unchanged);
                sync_stat(S::Created, created_count);
                sync_stat(S::CreateUs, create_us);
                sync_stat(S::FromTemplate, from_template);
                sync_stat(S::Deferred, deferred);
                sync_stat(S::Nulled, nulled);
                sync_stat(S::NulledZeros, nulled_zeros);
                sync_stat(S::NulledRecords, nulled_records);
                sync_stat(S::AsBefore, as_before);
                if probe {
                    sync_stat(S::SeenBefore, crate::descriptor::seen_before(&created));
                }
            }
            let copying = std::time::Instant::now();
            if !copies.dsts.is_empty()
                && let (Some(h), Some(st)) = (host, staging)
            {
                if copies.has_run {
                    h.copy_descriptor_ranges(st.kind, &copies.dsts, &copies.srcs, &copies.counts);
                } else {
                    h.copy_descriptors(st.kind, &copies.dsts, &copies.srcs);
                }
            }

            sync_stat(S::CopyUs, copying.elapsed().as_micros() as u64);
            clock = std::time::Instant::now();
            self.keep_batch_vals(kept_updates, &mut retired);
            lap(S::KeepUs, &mut clock);
            if !self.sampler {
                #[cfg(test)]
                if QUICK {
                    quick::run_topology_hook(true);
                }
                let retry_start = again.len();
                self.viewed
                    .set_batch_resolved::<QUICK>(&viewed_updates, &mut again);
                let mut retry = again[retry_start..].iter().copied().peekable();
                if QUICK && retry.peek().is_some() {
                    finalize.retain(|&(index, _, _)| {
                        if retry.peek() == Some(&index) {
                            retry.next();
                            // A descriptor has already been copied and kept.
                            // Force the fallback to replace or clear it without
                            // ever publishing the unvalidated record as ready.
                            self.made.set(index, u64::MAX);
                            self.set_made_nonzero(index, true);
                            false
                        } else {
                            true
                        }
                    });
                }
            }
            #[cfg(test)]
            if QUICK {
                sync_acceptance::note_publication(&viewed_updates, &finalize);
            }
            lap(S::ViewedUs, &mut clock);
            crate::shadow::forget_reads(&forgot_reads);
            forgot_reads.iter().for_each(|&slot| self.viewed.owe(slot));
            // Coalesce `made_nonzero` bit updates per 64-slot word (stale indices
            // arrive in ascending order): set nonzero bits before publishing
            // `synced`/`ready`, and clear nonzero bits after clearing them.
            let mut set_word = usize::MAX;
            let mut set_mask = 0u64;
            for &(index, new_synced, _) in &finalize {
                if new_synced == 0 {
                    continue;
                }
                let word = (index / 64) as usize;
                if word != set_word {
                    if set_word != usize::MAX && set_mask != 0 {
                        self.made_nonzero[set_word].fetch_or(set_mask, Ordering::Release);
                    }
                    set_word = word;
                    set_mask = 0;
                }
                set_mask |= 1u64 << (index & 63);
            }
            if set_word != usize::MAX && set_mask != 0 {
                self.made_nonzero[set_word].fetch_or(set_mask, Ordering::Release);
            }
            for &(index, new_synced, new_ready) in &finalize {
                self.synced[index as usize].store(new_synced, Ordering::Release);
                self.ready[index as usize].store(new_ready, Ordering::Release);
            }
            let mut clr_word = usize::MAX;
            let mut clr_mask = 0u64;
            for &(index, new_synced, _) in &finalize {
                if new_synced != 0 {
                    continue;
                }
                let word = (index / 64) as usize;
                if word != clr_word {
                    if clr_word != usize::MAX && clr_mask != 0 {
                        self.made_nonzero[clr_word].fetch_and(!clr_mask, Ordering::Release);
                    }
                    clr_word = word;
                    clr_mask = 0;
                }
                clr_mask |= 1u64 << (index & 63);
            }
            if clr_word != usize::MAX && clr_mask != 0 {
                self.made_nonzero[clr_word].fetch_and(!clr_mask, Ordering::Release);
            }
            lap(S::FinishUs, &mut clock);
            split.lap(7);
        }

        crate::host::retire_all(retired);
        drop(pins);
        lap(S::ReleaseUs, &mut clock);
        for index in again {
            self.mirror(index, at(index), false);
        }
    }

    /// Whether the view made in slot `index` must be made again for a draw
    /// that reads it: a placed texture's view left null is made when a draw
    /// reads the slot through a table (heap syncs revisit it at every
    /// submission), a texture's unordered view left null when the texture was
    /// given up (`TARPON_EVICT_HEAP_UAV`) is made again like a shader view (a
    /// table copying the null slot loses writes), and a later unordered or
    /// renderable view that upgraded the memory's `HostTexture` leaves the
    /// made view on the old one.
    fn needs_remake(&self, index: u32, view: &View, for_draw: bool) -> bool {
        if !for_draw || !(is_texture(view) || is_unordered_texture(view)) {
            return false;
        }
        if self.ready[index as usize].load(Ordering::Acquire) == 0 {
            return true;
        }
        let held = if crate::list_copies::on() {
            Some(self.kept_raw.get(index as usize) as *mut std::ffi::c_void)
                .filter(|p| !p.is_null())
        } else {
            self.kept
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(index as usize)
                .map(|(res, _)| windows::core::Interface::as_raw(res))
        };
        let Some(held) = held else {
            return true;
        };
        is_placed_texture(view)
            && placed_texture(view).is_some_and(|p| {
                let (View::Shader(r, _) | View::Unordered(r, ..)) = p else {
                    return false;
                };
                !copy_holds(r as crate::object::This, held as usize)
            })
    }

    /// Makes host slot `index` from the record the title has at `handle`
    /// if it changed since, and returns the view recorded there, pinned for
    /// as long as the caller uses it. Buffer views are made only for draws
    /// (`for_draw`), which also copy their data: a host copy of a buffer is
    /// made on first use.
    /// Whether host slot `index` already holds the mirrored view currently
    /// named by `handle`, without taking any lock.
    pub(crate) fn slot_ready(&self, index: u32, handle: u64) -> bool {
        let Some(slot) = self.ready.get(index as usize) else {
            return false;
        };
        // SAFETY: `handle` is a descriptor slot in a live title heap.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        tag == VIEW_TAG && key != 0 && slot.load(Ordering::Acquire) == key
    }

    /// `TARPON_MIRROR_DEFER=1`: the mirrors [`HostHeap::mirror`] queued
    /// while the slot's publication lock was busy, in the order the title
    /// wrote them, made now — the heap's next sync (before its written
    /// ranges) or its release does this before anything else it does for
    /// the heap. One pass: an entry whose lock is busy again (a title
    /// thread took it meanwhile) goes back to the queue for the next
    /// pass.
    pub(crate) fn drain_deferred(&self) {
        let queued: Vec<(u32, u64)> = {
            let mut queue = self.deferred.lock().unwrap_or_else(|e| e.into_inner());
            if queue.is_empty() {
                return;
            }
            std::mem::take(&mut *queue)
        };
        crate::descriptor::DEFERRED_MIRRORS[1].fetch_add(queued.len() as u64, Ordering::Relaxed);
        for (index, handle) in queued {
            self.mirror(index, handle, false);
        }
    }

    /// The `TARPON_MIRROR_DEFER` queue, for the descriptor module's test
    /// of the release drain (the fields are private).
    #[cfg(test)]
    pub(crate) fn deferred_for_test(&self) -> &Mutex<Vec<(u32, u64)>> {
        &self.deferred
    }

    pub(crate) fn mirror(&self, index: u32, handle: u64, for_draw: bool) -> Option<ViewPin> {
        if index >= self.count {
            // Diagnostic (NVIDIA heap cap): the highest title slot past the
            // host heap seen so far.
            static HIGHEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if HIGHEST.fetch_max(index, std::sync::atomic::Ordering::Relaxed) < index {
                tracing::warn!(
                    index,
                    count = self.count,
                    for_draw,
                    "title slot past the host heap"
                );
            }
            return None;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        // Generations start at 1, so a made slot's key is never 0.
        let key = u64::from(generation) << 32 | u64::from(i);
        // Made from this record already and readable as it is (what the
        // checks below find under the lock): nothing to make.
        if tag == VIEW_TAG
            && self.ready[index as usize].load(Ordering::Acquire) == key
            && let Some(view) = view_at(i, generation)
            && is_sampler(&view) == self.sampler
            && !self.needs_remake(index, &view, for_draw)
        {
            return Some(view);
        }
        // No view there (never written, another kind of record, or the view
        // of a resource the title released) over a slot already made empty:
        // the lock below would find nothing to read and nothing to change.
        // Tables reach such slots at every draw, and that lock is the
        // heap's one (`TARPON_LIST_FAST`).
        if crate::list_copies::on()
            && self.made.get(index) == Some(0)
            && (tag != VIEW_TAG || view_at(i, generation).is_none())
        {
            return None;
        }
        // `TARPON_MIRROR_DEFER=1`: a copy into a slot already made,
        // while another thread holds the slot's publication lock, is
        // queued instead of waited for; the heap's next sync or release
        // makes the queue first, in order ([`HostHeap::drain_deferred`]).
        // A creation (no slot made yet) mirrors at once: a queued
        // creation could read a slot the title reused meanwhile.
        if crate::descriptor::mirror_defer()
            && !for_draw
            && matches!(self.made.get(index), Some(made) if made != 0)
            && self.made.one_try(index).is_none()
        {
            self.deferred
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((index, handle));
            crate::descriptor::DEFERRED_MIRRORS[0].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        // The stall note: this thread waits for the slot's publication
        // lock (`TARPON_STALL_S`).
        let _note = crate::stall::doing(crate::stall::Doing::SlotLock, u64::from(index));
        let waited = crate::title_split::wait(crate::title_split::Wait::Made);
        let mut slot = self.made.one(index);
        drop(_note);
        drop(waited);
        // A second recorder may have replaced the slot while this thread waited.
        // SAFETY: the caller holds the heap alive until the update completes.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let key = u64::from(generation) << 32 | u64::from(i);
        let view = (tag == VIEW_TAG).then(|| view_at(i, generation)).flatten();
        let Some(view) = view else {
            // Not a view of ours (never written, or of a resource the
            // title released): nothing to read.
            if self.made.get(index) != Some(0) {
                self.ready[index as usize].store(0, Ordering::Relaxed);
                self.synced[index as usize].store(0, Ordering::Relaxed);
                self.made.set(index, 0);
                self.make_null(index);
                self.note_address(index, None);
                self.set_made_nonzero(index, false);
            }
            return None;
        };
        let view_is_sampler = is_sampler(&view);
        if view_is_sampler != self.sampler {
            warn_heap_mismatch(index, self.sampler, view_is_sampler);
            if self.made.get(index) != Some(0) {
                self.ready[index as usize].store(0, Ordering::Relaxed);
                self.made.set(index, 0);
                self.set_made_nonzero(index, false);
                self.make_null(index);
                self.note_address(index, None);
            }
            drop(slot);
            if !self.sampler && crate::heap_worker::on() {
                self.uploads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(index);
            }
            return None;
        }
        // A placed texture's view left null below is made when a draw reads
        // the slot through a table; until then the slot is not made again
        // (heap syncs revisit it at every submission). Also re-mirror if a
        // later unordered or renderable view upgraded the memory's HostTexture.
        let needs_remake = || self.needs_remake(index, &view, for_draw);
        if self.made.get(index) == Some(key) && !needs_remake() {
            return Some(view);
        }
        // `TARPON_BINDLESS_FEEDBACK=1`: the title writing the record the
        // slot was parked with leaves it parked and null (no make, no
        // upload); only a shader read (the sweep's prioritize) or a write of
        // another view brings the slot back.
        if crate::resource::bindless_feedback()
            && self
                .uploads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .parked_key(index)
                == Some(key)
        {
            return None;
        }
        // Shaders index the heap itself (`crate::bindless`): buffer views
        // are made when written.
        // shortcut: views of textures the title placed itself are made
        // when a draw reads them through a table: a host texture (and a
        // staging copy) for each of the ~20,000 the title has views of
        // ran the host out of memory (run b2).
        let at_once = placed_at_once();
        let later = !for_draw && defer_placed(&view, at_once);
        // `TARPON_LIST_FAST`: the host view is made before the slot lock
        // is taken again, in a descriptor of this thread's, and copied into
        // the slot under it. Making it (the texture's host copy asked, its
        // description read, the view written) is most of what a draw did
        // under the heap's one slot lock, which every title thread making
        // slots waits for.
        let mut premade = None;
        if !later {
            // What the view needs (the texture it views, the copy of the
            // memory) is made without the slot lock, which title threads
            // binding and writing views wait on (run evict5).
            drop(slot);
            prepare(&view);
            if !self.sampler && crate::list_copies::on() {
                premade = scratch_view().map(|at| (make_marked(&view, at), at));
            }
            let _note = crate::stall::doing(crate::stall::Doing::SlotLock, u64::from(index));
            let waited = crate::title_split::wait(crate::title_split::Wait::Made);
            slot = self.made.one(index);
            drop(_note);
            drop(waited);
            // The title may have written another record there meanwhile (and
            // another thread made it): that one is the slot's.
            // SAFETY: as above.
            if unsafe { (handle as *const [u32; 3]).read_unaligned() } != [tag, i, generation] {
                drop(slot);
                drop(view);
                return self.mirror(index, handle, for_draw);
            }
            if self.made.get(index) == Some(key) && !needs_remake() {
                return Some(view);
            }
            // Lists already on the GPU read this slot by index: a texture
            // made while they may run is shown once they have ([`show_after`]).
            if !self.sampler && show_after() && fresh_texture(&view) {
                drop(slot);
                self.hold(index, handle, key);
                return Some(view);
            }
        }
        {
            let keep_old = later && at_once == PlacedAtOnce::Keep && self.kept(index);
            self.ready[index as usize].store(0, Ordering::Relaxed);
            self.synced[index as usize].store(0, Ordering::Relaxed);
            self.set_stride(index, Some(&view));
            self.note_address(index, Some(&view));
            if later {
                // Made once a shader reads it (`crate::shadow::take_reads`;
                // records mode: a canonical slot's mark is its number's).
                crate::shadow::forget_read(index);
                self.viewed.owe(index);
            } else {
                self.viewed.owed_made(index);
            }
            self.made.set(index, key);
            self.set_made_nonzero(index, true);
            let (kept, mark) = if later {
                (None, None)
            } else if let Some(((kept, mark), at)) = premade {
                if kept.is_some()
                    && let Some(host) = host()
                {
                    // SAFETY: a slot of our heap and a descriptor of this
                    // thread's, both of views.
                    unsafe {
                        host.device.CopyDescriptorsSimple(
                            1,
                            self.cpu(index),
                            at,
                            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        )
                    };
                }
                (kept, mark)
            } else {
                make_marked(&view, self.cpu(index))
            };
            if !keep_old {
                self.set_mark(index, mark);
            }
            if kept.is_none() && !self.sampler && !keep_old {
                null_for(&view, self.cpu(index));
            }
            if !self.sampler {
                self.viewed.set(index, Some(&view), kept.is_some());
            }
            let kept = kept.flatten();
            // A texture's view left null (or keeping a prior view) is made again when a draw reads it.
            let ready = if is_texture(&view) && kept.is_none() {
                0
            } else {
                key
            };
            if !keep_old {
                self.keep(index, kept);
            }
            self.synced[index as usize].store(key, Ordering::Release);
            self.ready[index as usize].store(ready, Ordering::Release);
        }
        drop(slot);
        if !self.sampler && !PUBLISHING.get() && crate::heap_worker::on() {
            let mut uploads = self.uploads.lock().unwrap_or_else(|e| e.into_inner());
            if !for_draw && is_texture_view(&view) {
                uploads.written(index, crate::queue::presented());
            } else {
                uploads.remove(index);
            }
        }
        Some(view)
    }

    /// Publishes host slot `index` from `handle` if the title slot still holds
    /// record `key`. Called inside `Host::execute` once the texture's upload is
    /// recorded in the submission's upload list (`crate::heap_worker`).
    pub(crate) fn publish(&self, index: u32, handle: u64, key: u64) -> bool {
        if handle == 0 || index >= self.count {
            return false;
        }
        // SAFETY: the handle is a descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if tag != VIEW_TAG || (u64::from(generation) << 32 | u64::from(i)) != key {
            return false;
        }
        let _guard = PublishingGuard(PUBLISHING.replace(true));
        self.mirror(index, handle, true).is_some()
    }

    /// Leaves slot `index` showing what it showed, to be made from the
    /// record `key` at `handle` at the next submission ([`show_after`]).
    fn hold(&self, index: u32, handle: u64, key: u64) {
        let fresh = self
            .held
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(index, (handle, key))
            .is_none();
        if fresh {
            let n = SHOWN_AFTER[0].fetch_add(1, Ordering::Relaxed) + 1;
            if n == 1 {
                tracing::info!(
                    "a heap slot's new texture was made while a submission may still run: \
                     the slot is shown after it (TARPON_SHOW_AFTER=1)"
                );
            }
        }
    }

    /// Makes the slots [`HostHeap::hold`] left as they were, if the title
    /// still has the same record there; returns how many were made. Called
    /// while preparing a submission, when no submission runs any more
    /// (`Host::execute`, after `crate::descriptor::sync_heaps`).
    pub(crate) fn show_held(&self) -> usize {
        let held: Vec<(u32, (u64, u64))> = {
            let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
            if held.is_empty() {
                return 0;
            }
            held.drain().collect()
        };
        let mut shown = 0;
        for (index, (handle, key)) in held {
            // SAFETY: a descriptor slot in the live title heap the caller
            // holds (`SHADER_HEAPS`).
            let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            if tag != VIEW_TAG || (u64::from(generation) << 32 | u64::from(i)) != key {
                // Written again since: that write made (or held) the slot.
                SHOWN_AFTER[2].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if self.mirror(index, handle, true).is_some() {
                shown += 1;
            }
        }
        let n = SHOWN_AFTER[1].fetch_add(shown as u64, Ordering::Relaxed) + shown as u64;
        if shown > 0 && (n == shown as u64 || n / 5000 != (n - shown as u64) / 5000) {
            tracing::info!(
                held = SHOWN_AFTER[0].load(Ordering::Relaxed),
                shown = n,
                rewritten = SHOWN_AFTER[2].load(Ordering::Relaxed),
                "heap slots shown after the submissions that ran while their texture was made \
                 (TARPON_SHOW_AFTER=1), since the start"
            );
        }
        shown
    }

    /// Whether slot `index` waits for [`HostHeap::show_held`] (tests).
    #[cfg(test)]
    pub(crate) fn is_held(&self, index: u32) -> bool {
        self.held
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&index)
    }

    /// Whether slot `index` currently shows a non-null host view made from the
    /// exact record at `handle`.
    pub(crate) fn texture_slot_made_from(&self, index: u32, handle: u64) -> bool {
        if handle == 0 || index >= self.count {
            return false;
        }
        // SAFETY: descriptor slot in title memory.
        let [tag, i, generation] = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        if tag != VIEW_TAG {
            return false;
        }
        let key = u64::from(generation) << 32 | u64::from(i);
        self.ready[index as usize].load(Ordering::Acquire) == key
    }

    pub(crate) fn texture_slots_due(&self, frame: u64, max: usize) -> Vec<(u32, u64)> {
        self.uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .due(frame, max)
    }

    pub(crate) fn texture_slot_done(&self, index: u32, write: u64) {
        self.uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .done(index, write);
    }

    pub(crate) fn texture_slot_later(&self, index: u32, write: u64, frame: u64, max_wait: u64) {
        self.uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .later(index, write, frame, max_wait);
    }

    pub(crate) fn prioritize_texture_slots(&self, indices: &[u32], frame: u64) {
        self.uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .prioritize(indices, frame);
    }

    #[allow(dead_code)] // hook for urgent bake-source pre-upload
    pub(crate) fn requeue_texture_slots(&self, indices: &[u32], frame: u64) {
        self.uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .requeue(indices, frame);
    }

    #[allow(dead_code)] // hook for urgent bake-source pre-upload
    pub(crate) fn texture_slots_queued(&self, indices: &[u32]) -> Vec<(u32, u64)> {
        self.uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queued(indices)
    }

    pub(crate) fn has_queued_textures(&self) -> bool {
        !self
            .uploads
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
    }

    /// The view host slot `index` was made from, in a few words, with the
    /// title and host addresses of a buffer view (diagnostics). "null" for
    /// a slot never made or left null.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn describe_slot(&self, index: u32) -> Option<String> {
        let key = self.made.read(index)?;
        // A view the host could not make leaves a null view, its record
        // noted all the same; it keeps no resource.
        let kept = self
            .kept
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(index as usize)
            .is_some();
        if key == 0 || (!kept && !self.sampler) {
            return Some("null".into());
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        let mut text: String = format!("{view:?}").chars().take(120).collect();
        if let Some((address, len)) = buffer_range(&view) {
            let host = crate::shadow::find(address, len.max(1)).map(|s| s.gpu(address));
            text.push_str(&format!(" title {address:#x}+{len:#x} host {host:#x?}"));
        }
        Some(text)
    }

    /// Title slots viewing one of the host textures `textures` (raw pointers),
    /// which are given up: each gets a null view of its kind and holds the
    /// texture no more (retired until the running submission has run), its
    /// record stays noted so heap syncs leave it, and the next draw reading
    /// it through a table or shader reading it through the heap (its read
    /// mark, cleared) makes it again. Slots past `count` stay made: recorded
    /// lists and host copies already name them, and there is no title record
    /// from which to make them again.
    /// The slots are found by a walk of the heap, once per pass that gives
    /// textures up: a map of each texture's slots, kept at every slot the
    /// title rewrote, cost ~25 us a slot (a texture viewed in thousands of
    /// slots had its list searched each time; 62,000 slots a frame, run
    /// evict3).
    pub(crate) fn evict(&self, textures: &std::collections::HashSet<usize>) {
        // Keep a title slot from being rebound between testing its held texture
        // and clearing the descriptor. Mirroring takes made before kept as well.
        let _slots = self.made.all();
        let slots: Vec<u32> = {
            let kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            let gives_up = |i: usize, k: &Held| {
                i < self.count as usize
                    && k.1.is_none()
                    && textures.contains(&(windows::core::Interface::as_raw(&k.0) as usize))
            };
            match kept.holding(textures) {
                // `TARPON_EVICT_INDEX=1`: the slots holding them, looked up.
                Some(mut slots) => {
                    slots.retain(|&i| {
                        kept.get(i as usize)
                            .is_some_and(|k| gives_up(i as usize, k))
                    });
                    slots.sort_unstable();
                    slots
                }
                // Every slot held, each looked at.
                None => kept
                    .iter()
                    .filter(|&(i, k)| gives_up(i, k))
                    .map(|(i, _)| i as u32)
                    .collect(),
            }
        };
        for index in slots {
            if let Some(ready) = self.ready.get(index as usize) {
                ready.store(0, Ordering::Relaxed);
            }
            let key = self.made.get(index).unwrap_or(0);
            let view = (key != 0)
                .then(|| view_at(key as u32, (key >> 32) as u32))
                .flatten();
            // `TARPON_BINDLESS_FEEDBACK=1`: a texture slot let go unread
            // parks with the record it showed, so the queue stops serving it
            // and a write of that same record leaves it null; the slot comes
            // back only on a shader read or a write of another view.
            if key != 0
                && view.as_ref().is_some_and(|v| is_texture_view(v))
                && crate::resource::bindless_feedback()
            {
                self.uploads
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .park(index, key);
            }
            match &view {
                Some(v) => null_for(v, self.cpu(index)),
                None => null_view(self.cpu(index)),
            }
            self.keep(index, None);
            if index < self.count {
                self.viewed.set_by_host(index, view.as_deref(), false);
                crate::shadow::forget_read(index);
                self.viewed.owe(index);
                if view.as_deref().is_some_and(is_unordered_texture) {
                    self.nulled_unordered
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(index);
                }
            }
        }
    }

    /// Makes again the unordered texture views [`HostHeap::evict`] left
    /// null, the title's heap starting at `start` with `step` bytes a slot:
    /// shaders indexing the heap may write through them now.
    pub(crate) fn remake_unordered(&self, start: u64, step: u64) -> usize {
        let slots = std::mem::take(
            &mut *self
                .nulled_unordered
                .lock()
                .unwrap_or_else(|e| e.into_inner()),
        );
        for &index in &slots {
            {
                let _slot = self.made.one(index);
                self.ready[index as usize].store(0, Ordering::Relaxed);
                self.synced[index as usize].store(0, Ordering::Release);
                self.made.set(index, 0);
                self.set_made_nonzero(index, false);
            }
            self.mirror(index, start + u64::from(index) * step, true);
        }
        slots.len()
    }

    /// The host textures (raw pointers) slots `slots` view.
    pub(crate) fn textures_at(&self, slots: &[u32]) -> Vec<usize> {
        let kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        slots
            .iter()
            .filter_map(|&i| kept.get(i as usize).filter(|k| k.1.is_none()))
            .map(|k| windows::core::Interface::as_raw(&k.0) as usize)
            .collect()
    }

    /// The view of slot `index` if it is a placed texture's left unmade (either
    /// nulled or keeping a prior view under `TARPON_PLACED_AT_ONCE=keep`).
    pub(crate) fn unmade_placed(&self, index: u32) -> Option<View> {
        let key = self.made.read(index)?;
        if key == 0 {
            return None;
        }
        let ready = self.ready.get(index as usize)?.load(Ordering::Acquire) == key;
        let kept = self.kept_raw.get(index as usize) != 0;
        if kept && ready {
            return None;
        }
        let view = view_at(key as u32, (key >> 32) as u32)?;
        is_placed_texture(&view).then(|| (*view).clone())
    }

    /// How `make_read` should handle an unmade slot when `heap_worker::on()`.
    pub(crate) fn unmade_read_kind(&self, index: u32) -> UnmadeRead {
        let Some(key) = self.made.read(index) else {
            return UnmadeRead::None;
        };
        if key == 0 {
            return UnmadeRead::None;
        }
        let Some(ready_slot) = self.ready.get(index as usize) else {
            return UnmadeRead::None;
        };
        let ready = ready_slot.load(Ordering::Acquire) == key;
        let kept = self.kept_raw.get(index as usize) != 0;
        if kept && ready {
            return UnmadeRead::None;
        }
        let Some(view) = view_at(key as u32, (key >> 32) as u32) else {
            return UnmadeRead::None;
        };
        if is_texture_view(&view) {
            UnmadeRead::Background
        } else if is_placed_texture(&view) {
            UnmadeRead::Sync
        } else {
            UnmadeRead::None
        }
    }

    /// A shader read slot `index` through the heap: the texture it views
    /// was used now.
    pub(crate) fn stamp_read(&self, index: u32) {
        let key = self.made.read(index).unwrap_or(0);
        let Some(view) = (key != 0)
            .then(|| view_at(key as u32, (key >> 32) as u32))
            .flatten()
        else {
            return;
        };
        self.stamp_read_view(&view);
    }

    /// Stamps the texture viewed by an already-resolved `view` without
    /// re-reading `self.made` or `VIEWS`.
    pub(crate) fn stamp_read_view(&self, view: &View) {
        let placed = placed_texture(view);
        let current = placed.as_ref().unwrap_or(view);
        if let View::Shader(resource, _) = current
            && let Some(t) = crate::resource::made_copy(*resource as crate::object::This)
        {
            t.stamp();
        }
    }

    /// Whether slot `index` was made from a record (tests).
    #[cfg(test)]
    pub(crate) fn made(&self, index: u32) -> bool {
        self.made.read(index).is_some_and(|key| key != 0)
    }

    /// The key of the record slot `index` was made from (tests).
    #[cfg(test)]
    pub(crate) fn made_key(&self, index: u32) -> Option<u64> {
        self.made.read(index)
    }

    /// Whether slot `index` holds a host view of a resource.
    pub(crate) fn kept(&self, index: u32) -> bool {
        self.kept_raw.get(index as usize) != 0
    }
}

/// Logs `what` the first time it happens.
macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A view description from its words, with the format as the host has it.
fn srv_desc(words: &[u32; 10]) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_SHADER_RESOURCE_VIEW_DESC>()
            .read_unaligned()
    }
}

/// The unsigned integer format with the layout of a 16-bit float or
/// signed integer format (one, two or four channels), if `format` is one.
pub(crate) fn half_format(format: u32) -> Option<u32> {
    match format {
        // R16G16B16A16_FLOAT and _SINT: R16G16B16A16_UINT.
        10 | 14 => Some(12),
        // R16G16_FLOAT and _SINT: R16G16_UINT.
        34 | 38 => Some(36),
        // R16_FLOAT and _SINT: R16_UINT.
        54 | 59 => Some(57),
        _ => None,
    }
}

/// `view` as a shader is shown it where it moves a buffer's 16-bit
/// channels as unsigned integers
/// (`tarpon_shader::emit::HostShader::half_views`): a buffer view in a
/// 16-bit float or signed format, in the unsigned format of the same
/// layout, through which every 16-bit pattern is read and stored as it
/// is. `None` for every other view: the title's own serves (an unsigned
/// one already carries the bits; a texture can only be viewed in the
/// formats it was made for).
pub(crate) fn half_view(view: &View) -> Option<View> {
    // Buffer views: dimension 1 in the title's description of either kind.
    const BUFFER: u32 = 1;
    match view {
        View::Shader(resource, Some(desc)) if desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Shader(*resource, Some(desc)))
        }
        View::Unordered(resource, counter, Some(desc)) if desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Unordered(*resource, *counter, Some(desc)))
        }
        View::Placed(unordered, resource, desc) if resource[0] == BUFFER && desc[1] == BUFFER => {
            let mut desc = *desc;
            desc[0] = half_format(desc[0])?;
            Some(View::Placed(*unordered, *resource, desc))
        }
        _ => None,
    }
}

/// The format of `view`, a buffer view through which a shader moves
/// 16-bit channels as unsigned integers
/// (`tarpon_shader::emit::HostShader::half_views`), if those integers
/// are not what the console gives: a format of wider channels, a
/// normalised one or a signed 8-bit one, whose values the console converts
/// to and from halves. `None` for the formats the integers serve exactly
/// (16 bits a channel of any kind, through [`half_view`] where needed, and
/// unsigned channels of fewer bits) and for any other view.
pub(crate) fn half_inexact(view: &View) -> Option<u32> {
    // Buffer views: dimension 1 in the title's description of either kind.
    const BUFFER: u32 = 1;
    // R16G16B16A16, R16G16 and R16 (float, unsigned, signed), then
    // R10G10B10A2, R8G8B8A8, R8G8 and R8 unsigned.
    const EXACT: [u32; 13] = [10, 12, 14, 34, 36, 38, 54, 57, 59, 25, 30, 50, 62];
    let format = match view {
        View::Shader(_, Some(desc)) | View::Unordered(_, _, Some(desc)) if desc[1] == BUFFER => {
            desc[0]
        }
        View::Placed(_, resource, desc) if resource[0] == BUFFER && desc[1] == BUFFER => desc[0],
        _ => return None,
    };
    (!EXACT.contains(&format)).then_some(format)
}

fn uav_desc(words: &[u32; 10]) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut words = *words;
    words[0] = crate::resource::pc_format(words[0]);
    // SAFETY: 40 bytes in the host's layout.
    unsafe {
        std::ptr::from_ref(&words)
            .cast::<D3D12_UNORDERED_ACCESS_VIEW_DESC>()
            .read_unaligned()
    }
}

fn backend_sampler(desc: &D3D12_SAMPLER_DESC) -> SamplerDesc {
    SamplerDesc {
        filter: desc.Filter.0,
        address_u: desc.AddressU.0,
        address_v: desc.AddressV.0,
        address_w: desc.AddressW.0,
        mip_lod_bias: desc.MipLODBias,
        max_anisotropy: desc.MaxAnisotropy,
        comparison_func: desc.ComparisonFunc.0,
        border_color: desc.BorderColor,
        min_lod: desc.MinLOD,
        max_lod: desc.MaxLOD,
    }
}

/// The most detailed mip a texture view reads (diagnostics,
/// `crate::resource::reach_census`): its `MostDetailedMip`, raised by its
/// `ResourceMinLODClamp`; 0 for views without mips.
#[cfg(feature = "diagnostics")]
fn first_mip(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u32 {
    // SAFETY: each arm reads only the union member matching `desc.ViewDimension`.
    let (most, clamp) = unsafe {
        match desc.ViewDimension {
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let t = desc.Anonymous.Texture1D;
                (t.MostDetailedMip, t.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let t = desc.Anonymous.Texture1DArray;
                (t.MostDetailedMip, t.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let t = desc.Anonymous.Texture2D;
                (t.MostDetailedMip, t.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let t = desc.Anonymous.Texture2DArray;
                (t.MostDetailedMip, t.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let t = desc.Anonymous.Texture3D;
                (t.MostDetailedMip, t.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let t = desc.Anonymous.TextureCube;
                (t.MostDetailedMip, t.ResourceMinLODClamp)
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let t = desc.Anonymous.TextureCubeArray;
                (t.MostDetailedMip, t.ResourceMinLODClamp)
            }
            _ => (0, 0.0),
        }
    };
    most.max(clamp.max(0.0).floor() as u32)
}

fn backend_srv(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> Option<SrvDesc> {
    // SAFETY: each branch reads only the union member matching `desc.ViewDimension`.
    let view = unsafe {
        match desc.ViewDimension {
            D3D12_SRV_DIMENSION_BUFFER => {
                let b = desc.Anonymous.Buffer;
                SrvView::Buffer {
                    first_element: b.FirstElement,
                    num_elements: b.NumElements,
                    structure_byte_stride: b.StructureByteStride,
                    raw: b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
                }
            }
            D3D12_SRV_DIMENSION_TEXTURE1D => {
                let t = desc.Anonymous.Texture1D;
                SrvView::Texture1D {
                    most_detailed_mip: t.MostDetailedMip,
                    mip_levels: t.MipLevels,
                    resource_min_lod_clamp: t.ResourceMinLODClamp,
                }
            }
            D3D12_SRV_DIMENSION_TEXTURE1DARRAY => {
                let t = desc.Anonymous.Texture1DArray;
                SrvView::Texture1DArray {
                    most_detailed_mip: t.MostDetailedMip,
                    mip_levels: t.MipLevels,
                    first_array_slice: t.FirstArraySlice,
                    array_size: t.ArraySize,
                    resource_min_lod_clamp: t.ResourceMinLODClamp,
                }
            }
            D3D12_SRV_DIMENSION_TEXTURE2D => {
                let t = desc.Anonymous.Texture2D;
                SrvView::Texture2D {
                    most_detailed_mip: t.MostDetailedMip,
                    mip_levels: t.MipLevels,
                    plane_slice: t.PlaneSlice,
                    resource_min_lod_clamp: t.ResourceMinLODClamp,
                }
            }
            D3D12_SRV_DIMENSION_TEXTURE2DARRAY => {
                let t = desc.Anonymous.Texture2DArray;
                SrvView::Texture2DArray {
                    most_detailed_mip: t.MostDetailedMip,
                    mip_levels: t.MipLevels,
                    first_array_slice: t.FirstArraySlice,
                    array_size: t.ArraySize,
                    plane_slice: t.PlaneSlice,
                    resource_min_lod_clamp: t.ResourceMinLODClamp,
                }
            }
            D3D12_SRV_DIMENSION_TEXTURE2DMS => SrvView::Texture2DMS,
            D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY => {
                let t = desc.Anonymous.Texture2DMSArray;
                SrvView::Texture2DMSArray {
                    first_array_slice: t.FirstArraySlice,
                    array_size: t.ArraySize,
                }
            }
            D3D12_SRV_DIMENSION_TEXTURE3D => {
                let t = desc.Anonymous.Texture3D;
                SrvView::Texture3D {
                    most_detailed_mip: t.MostDetailedMip,
                    mip_levels: t.MipLevels,
                    resource_min_lod_clamp: t.ResourceMinLODClamp,
                }
            }
            D3D12_SRV_DIMENSION_TEXTURECUBE => {
                let t = desc.Anonymous.TextureCube;
                SrvView::TextureCube {
                    most_detailed_mip: t.MostDetailedMip,
                    mip_levels: t.MipLevels,
                    resource_min_lod_clamp: t.ResourceMinLODClamp,
                }
            }
            D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => {
                let t = desc.Anonymous.TextureCubeArray;
                SrvView::TextureCubeArray {
                    most_detailed_mip: t.MostDetailedMip,
                    mip_levels: t.MipLevels,
                    first_2d_array_face: t.First2DArrayFace,
                    num_cubes: t.NumCubes,
                    resource_min_lod_clamp: t.ResourceMinLODClamp,
                }
            }
            _ => return None,
        }
    };
    Some(SrvDesc {
        format: desc.Format.0 as u32,
        shader_4_component_mapping: desc.Shader4ComponentMapping,
        view,
    })
}

fn backend_uav(desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> Option<UavDesc> {
    // SAFETY: each branch reads only the union member matching `desc.ViewDimension`.
    let view = unsafe {
        match desc.ViewDimension {
            D3D12_UAV_DIMENSION_BUFFER => {
                let b = desc.Anonymous.Buffer;
                UavView::Buffer {
                    first_element: b.FirstElement,
                    num_elements: b.NumElements,
                    structure_byte_stride: b.StructureByteStride,
                    counter_offset_in_bytes: b.CounterOffsetInBytes,
                    raw: b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
                }
            }
            D3D12_UAV_DIMENSION_TEXTURE1D => {
                let t = desc.Anonymous.Texture1D;
                UavView::Texture1D {
                    mip_slice: t.MipSlice,
                }
            }
            D3D12_UAV_DIMENSION_TEXTURE1DARRAY => {
                let t = desc.Anonymous.Texture1DArray;
                UavView::Texture1DArray {
                    mip_slice: t.MipSlice,
                    first_array_slice: t.FirstArraySlice,
                    array_size: t.ArraySize,
                }
            }
            D3D12_UAV_DIMENSION_TEXTURE2D => {
                let t = desc.Anonymous.Texture2D;
                UavView::Texture2D {
                    mip_slice: t.MipSlice,
                    plane_slice: t.PlaneSlice,
                }
            }
            D3D12_UAV_DIMENSION_TEXTURE2DARRAY => {
                let t = desc.Anonymous.Texture2DArray;
                UavView::Texture2DArray {
                    mip_slice: t.MipSlice,
                    first_array_slice: t.FirstArraySlice,
                    array_size: t.ArraySize,
                    plane_slice: t.PlaneSlice,
                }
            }
            D3D12_UAV_DIMENSION_TEXTURE3D => {
                let t = desc.Anonymous.Texture3D;
                UavView::Texture3D {
                    mip_slice: t.MipSlice,
                    first_w_slice: t.FirstWSlice,
                    w_size: t.WSize,
                }
            }
            _ => return None,
        }
    };
    Some(UavDesc {
        format: desc.Format.0 as u32,
        view,
    })
}

/// The byte stride of a buffer view (its element size, at least 1), 0 for
/// other views: what the view-stride table holds for it.
pub(crate) fn view_stride(view: &View) -> u32 {
    let (unordered, words): (bool, &[u32; 10]) = match view {
        // Read as raw buffers (`make`).
        View::Constant(..) => return 4,
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            match desc[..10].try_into() {
                Ok(words) => (*unordered, words),
                Err(_) => return 0,
            }
        }
        _ => return 0,
    };
    // The view dimension: buffer (1) for shader and unordered views alike.
    if words[1] != 1 {
        return 0;
    }
    let element = if unordered {
        let desc = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let buffer = unsafe { desc.Anonymous.Buffer };
        let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        buffer_element(buffer.StructureByteStride, raw, desc.Format.0).unwrap_or(0)
    } else {
        element_size(&srv_desc(words))
    };
    // Nonzero: shaders taking views at computed indices read the null buffer
    // view where the table holds 0 (`tarpon_shader::emit`).
    element.max(1) as u32
}

/// The view-stride table's format-kind bits of a buffer view: a typed view
/// (no structure stride, not raw) of an integer format gets
/// `VIEW_INTEGER`, a signed one also `VIEW_SIGNED`; anything else none.
/// Translated shaders select integer typed-buffer overloads for such views,
/// and pass their 16-bit typed data as bits (`tarpon_shader::emit`, "d16").
fn view_kind(view: &View) -> u32 {
    use tarpon_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            match desc[..10].try_into() {
                Ok(words) => (*unordered, words),
                Err(_) => return 0,
            }
        }
        _ => return 0,
    };
    // Buffer views only (dimension 1); a structured or raw one is no typed view.
    let (format, typed) = if unordered {
        let desc = uav_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        (
            desc.Format.0 as u32,
            typed_buffer(b.StructureByteStride, raw),
        )
    } else {
        let desc = srv_desc(words);
        // SAFETY: a buffer view's union member.
        let b = unsafe { desc.Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
        (
            desc.Format.0 as u32,
            typed_buffer(b.StructureByteStride, raw),
        )
    };
    match (words[1] == 1 && typed)
        .then(|| integer_format(format))
        .flatten()
    {
        Some(true) => VIEW_INTEGER | VIEW_SIGNED,
        Some(false) => VIEW_INTEGER,
        None => 0,
    }
}

/// A view's word in the view-stride table: its stride, the integer bits of
/// a typed view ([`view_kind`]) and, with typed views made raw
/// (`TARPON_TYPED_AS_RAW`), how the shader finds and converts its
/// elements ([`typed_raw_of`]).
pub(crate) fn stride_word(view: &View) -> u32 {
    view_stride(view) | view_kind(view) | typed_raw_of(view).map_or(0, |raw| raw.bits)
}

/// Whether `view` is a typed buffer view (no structure stride, not raw).
fn view_typed(view: &View) -> bool {
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            match desc[..10].try_into() {
                Ok(words) => (*unordered, words),
                Err(_) => return false,
            }
        }
        _ => return false,
    };
    if words[1] != 1 {
        return false;
    }
    // SAFETY: buffer views' union members.
    unsafe {
        if unordered {
            let b = uav_desc(words).Anonymous.Buffer;
            typed_buffer(
                b.StructureByteStride,
                b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0,
            )
        } else {
            let b = srv_desc(words).Anonymous.Buffer;
            typed_buffer(
                b.StructureByteStride,
                b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
            )
        }
    }
}

/// Where a raw view of a typed view may start in its buffer: any dword on
/// our D3D12 and D3DMetal, 16 bytes on other hosts (as [`buffer_srv`]'s
/// structured views made raw).
fn raw_align() -> u64 {
    if crate::shader_cache::under_wine() {
        4
    } else {
        16
    }
}

/// With `TARPON_TYPED_AS_RAW`: the raw view that serves `view`, a typed
/// buffer view (`tarpon_shader::emit::typed_raw_view` of its format,
/// first byte and element count). `None` without the switch, for any
/// other view, and for a typed view the shader cannot read raw (its slot
/// is then null: [`typed_raw_srv`]).
fn typed_raw_of(view: &View) -> Option<tarpon_shader::emit::TypedRawView> {
    if !tarpon_shader::emit::typed_as_raw() || !view_typed(view) {
        return None;
    }
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            (*unordered, desc[..10].try_into().ok()?)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    let (format, count) = unsafe {
        if unordered {
            let desc = uav_desc(words);
            (desc.Format.0, desc.Anonymous.Buffer.NumElements)
        } else {
            let desc = srv_desc(words);
            (desc.Format.0, desc.Anonymous.Buffer.NumElements)
        }
    };
    let (start, _) = buffer_range(view)?;
    tarpon_shader::emit::typed_raw_view(format as u32, start, count, raw_align())
}

/// Typed views made raw since the last report, and those that could not be
/// (null slots), by DXGI format (others in the last counter).
static TYPED_RAW: [AtomicU64; 129] = [const { AtomicU64::new(0) }; 129];
static TYPED_RAW_REFUSED: [AtomicU64; 129] = [const { AtomicU64::new(0) }; 129];

/// Typed views made raw so far (tests).
#[cfg(test)]
pub(crate) fn typed_raw_made() -> u64 {
    TYPED_RAW_TOTAL.load(Ordering::Relaxed)
}
static TYPED_RAW_TOTAL: AtomicU64 = AtomicU64::new(0);

/// A typed view of `count` elements in `format` from `start`, made raw in
/// the slot `at` as [`buffer_srv`] and [`buffer_uav`] make it with
/// `TARPON_TYPED_AS_RAW`: the buffer it is on, whether that is a copy of
/// the view's own, and the view-stride word's bits beside the stride.
#[cfg(test)]
pub(crate) fn typed_raw_for_tests(
    format: i32,
    start: u64,
    count: u32,
    uav: bool,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<(ID3D12Resource, bool, u32)> {
    let bits = tarpon_shader::emit::typed_raw_view(format as u32, start, count, raw_align())?.bits;
    let kept = if uav {
        typed_raw_uav(format, start, count, at)
    } else {
        typed_raw_srv(format, start, count, at)
    };
    let (buffer, held) = kept??;
    Some((buffer, held.is_some(), bits))
}

/// The frame report's line for typed views made raw, per frame over
/// `frames` (none while there are none).
pub(crate) fn log_typed_raw(frames: f64) {
    let take = |counts: &[AtomicU64; 129]| {
        let mut formats: Vec<(usize, u64)> = counts
            .iter()
            .enumerate()
            .map(|(f, n)| (f, n.swap(0, Ordering::Relaxed)))
            .filter(|x| x.1 > 0)
            .collect();
        formats.sort_by_key(|x| std::cmp::Reverse(x.1));
        let total: u64 = formats.iter().map(|x| x.1).sum();
        let by: Vec<String> = formats
            .iter()
            .map(|(f, n)| format!("{f}: {:.1}", *n as f64 / frames))
            .collect();
        (
            total,
            if by.is_empty() {
                "none".to_owned()
            } else {
                by.join(", ")
            },
        )
    };
    let (made, by) = take(&TYPED_RAW);
    let (refused, refused_by) = take(&TYPED_RAW_REFUSED);
    if made == 0 && refused == 0 {
        return;
    }
    tracing::info!(
        "typed views made raw per frame: {:.0} (TARPON_TYPED_AS_RAW; by DXGI format {by}); not made, their slots null: {:.1} (by DXGI format {refused_by})",
        made as f64 / frames,
        refused as f64 / frames
    );
}

/// The raw view of the title memory a typed view of `count` elements in
/// `format` from `start` reads, on the copy holding it (the title buffer's
/// own: no texture buffer and no copy of the view's own): the copy,
/// whether it is the view's own, its first dword and dwords, and where the
/// raw view starts. `None` (a null slot) where the shader cannot read the
/// view raw or no copy holds its dwords.
fn typed_raw_source(
    format: i32,
    start: u64,
    count: u32,
) -> Option<(std::sync::Arc<crate::shadow::Shadow>, bool, u64, u32, u64)> {
    let refused = || {
        TYPED_RAW_REFUSED[(format as usize).min(128)].fetch_add(1, Ordering::Relaxed);
    };
    let Some(raw) = tarpon_shader::emit::typed_raw_view(format as u32, start, count, raw_align())
    else {
        once!(
            format,
            start,
            "typed buffer view not made raw: its format or alignment"
        );
        refused();
        return None;
    };
    if raw.len == 0 {
        refused();
        return None;
    }
    let Some((shadow, own)) = crate::shadow::for_view(raw.start, raw.len, raw_align()) else {
        once!(
            format,
            start,
            count,
            "typed buffer view not made raw: no host copy of its dwords"
        );
        refused();
        return None;
    };
    let first = shadow.offset(raw.start);
    let dwords = (raw.len / 4) as u32;
    if !first.is_multiple_of(4) || !in_buffer(&shadow.buffer, first / 4, dwords, 4) {
        once!(
            format,
            start,
            count,
            "typed buffer view not made raw: off its copy's dwords or past it"
        );
        refused();
        return None;
    }
    TYPED_RAW[(format as usize).min(128)].fetch_add(1, Ordering::Relaxed);
    TYPED_RAW_TOTAL.fetch_add(1, Ordering::Relaxed);
    Some((shadow, own, first / 4, dwords, raw.start))
}

/// [`buffer_srv`] of a typed view with `TARPON_TYPED_AS_RAW`.
fn typed_raw_srv(
    format: i32,
    start: u64,
    count: u32,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let (shadow, own, first, dwords, _) = typed_raw_source(format, start, count)?;
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: first,
                NumElements: dwords,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    let backend_desc = backend_srv(&desc)?;
    host()?.create_srv(Some(&shadow.buffer), Some(&backend_desc), at);
    Some(Some((
        shadow.buffer.clone(),
        own.then(|| HeldSource::Shadow(shadow)),
    )))
}

/// [`buffer_uav`] of a typed view with `TARPON_TYPED_AS_RAW`.
fn typed_raw_uav(
    format: i32,
    start: u64,
    count: u32,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let (shadow, own, first, dwords, raw_start) = typed_raw_source(format, start, count)?;
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: first,
                NumElements: dwords,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    };
    let backend_desc = backend_uav(&desc)?;
    host()?.create_uav(Some(&shadow.buffer), Some(&backend_desc), at);
    // The shader marks from the raw view's start.
    MARK.with(|m| m.set(shadow.mark_entry(raw_start)));
    Some(Some((
        shadow.buffer.clone(),
        own.then(|| HeldSource::Shadow(shadow)),
    )))
}

/// The four-channel host format for a three-channel 32-bit typed SRV.
fn widened_format(format: i32) -> Option<DXGI_FORMAT> {
    match format {
        6 => Some(DXGI_FORMAT_R32G32B32A32_FLOAT),
        7 => Some(DXGI_FORMAT_R32G32B32A32_UINT),
        8 => Some(DXGI_FORMAT_R32G32B32A32_SINT),
        _ => None,
    }
}

/// The fourth component's bits for a widened three-channel SRV. Integer
/// formats must not receive the bit pattern of floating-point 1.0.
fn widened_w(format: i32) -> Option<u32> {
    match format {
        6 => Some(1.0f32.to_bits()),
        7 | 8 => Some(1),
        _ => None,
    }
}

/// Whether `view` is a typed three-channel 32-bit SRV backed by a widened
/// host copy under Wine (not with typed views made raw, [`typed_raw_of`]).
pub(crate) fn three_channel_srv(view: &View) -> bool {
    let words: &[u32; 10] = match view {
        View::Shader(_, Some(desc)) => desc,
        View::Placed(false, resource, desc) if resource[0] == 1 => match desc[..10].try_into() {
            Ok(words) => words,
            Err(_) => return false,
        },
        _ => return false,
    };
    let desc = srv_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    desc.ViewDimension == D3D12_SRV_DIMENSION_BUFFER
        && matches!(desc.Format.0, 6..=8)
        && typed_buffer(buffer.StructureByteStride, raw)
        && !tarpon_shader::emit::typed_as_raw()
}

/// Whether a DXGI format is an integer one, and if so whether signed:
/// `Some(false)` for `UINT`, `Some(true)` for `SINT`, `None` otherwise.
fn integer_format(format: u32) -> Option<bool> {
    match format {
        3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62 => Some(false),
        4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64 => Some(true),
        _ => None,
    }
}

/// Bytes per element of a buffer view: its structure stride if it has one,
/// 4 for a raw view, else its format's element size (`None` if the format
/// has none).
fn buffer_element(stride: u32, raw: bool, format: i32) -> Option<u64> {
    if stride > 0 {
        Some(u64::from(stride))
    } else if raw {
        Some(4)
    } else {
        crate::resource::element(format as u32).map(|(bytes, _)| bytes)
    }
}

/// Whether a buffer view is typed: no structure stride, not raw.
fn typed_buffer(stride: u32, raw: bool) -> bool {
    stride == 0 && !raw
}

/// Bytes per element of a shader resource buffer view, 0 for a format with
/// none.
fn element_size(desc: &D3D12_SHADER_RESOURCE_VIEW_DESC) -> u64 {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let raw = buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
    buffer_element(buffer.StructureByteStride, raw, desc.Format.0).unwrap_or(0)
}

pub(super) fn view_address_words(view: &View) -> [u32; 4] {
    if structure_views()
        && let Some(location) = structure_location(view)
    {
        static FIRST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        if FIRST.swap(false, Ordering::Relaxed) {
            tracing::info!(
                location = format_args!("{location:#x}"),
                "the first acceleration structure view given its address (TARPON_STRUCTURE_VIEWS)"
            );
        }
        return [location as u32, (location >> 32) as u32 & 0xFFFF, 0, 0];
    }
    if let Some(words) = texture_words(view) {
        words
    } else {
        let (address, len) = buffer_range(view).unwrap_or_default();
        let records = if len == 0 {
            0
        } else {
            buffer_records(view).unwrap_or(0)
        };
        [address as u32, (address >> 32) as u32 & 0xFFFF, records, 0]
    }
}

/// `TARPON_STRUCTURE_VIEWS=1` (off by default): a ray-tracing
/// acceleration structure's shader view (dimension 11, made without a
/// resource) gives its view address slot the structure's address. The
/// title's trace programs read that address as the root of the BVH they
/// walk (`tarpon_shader` "View addresses", `emit/lower/bvh.rs`); off,
/// such a view is neither a buffer nor a texture, its slot reads 0 and
/// every ray walks memory at 0 and misses. Only useful with the structures
/// built (`TARPON_BVH_BUILDER=1`) and the ray passes run
/// (`TARPON_RAY_SKIP=0`); with the builder held back it would hand the
/// traces structures that were never built.
fn structure_views() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_STRUCTURE_VIEWS").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!(
                "TARPON_STRUCTURE_VIEWS=1: an acceleration structure's view gives shaders the structure's address"
            );
        }
        on
    })
}

/// The address an acceleration structure's shader view names
/// (`D3D12_SHADER_RESOURCE_VIEW_DESC.RaytracingAccelerationStructure.Location`,
/// dwords 4-5 of the description), if `view` is one and names any.
fn structure_location(view: &View) -> Option<u64> {
    let View::Shader(_, Some(desc)) = view else {
        return None;
    };
    if desc[1] != D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32 {
        return None;
    }
    let location = u64::from(desc[4]) | (u64::from(desc[5]) << 32);
    (location != 0).then_some(location)
}

/// Writes slot `index`'s words into the view addresses at `data` (the
/// caller keeps `index` below [`HostHeap::address_slots`]), 16 bytes a
/// slot: a buffer view's title address and record count, a texture view's
/// size fields ([`texture_words`]), or zeros for anything else.
fn write_address(data: usize, index: usize, view: Option<&View>) {
    let words = view.map_or([0; 4], view_address_words);
    // SAFETY: the mapped view addresses hold 16 bytes per slot.
    unsafe { ((data + 16 * index) as *mut [u32; 4]).write_unaligned(words) };
}

/// A buffer descriptor's dword 2: bytes for a raw view, elements for
/// structured and typed views. Counts outside the field cannot describe
/// a valid buffer view.
fn record_count(elements: u32, raw: bool) -> Option<u32> {
    if raw {
        elements.checked_mul(4)
    } else {
        Some(elements)
    }
}

fn buffer_records(view: &View) -> Option<u32> {
    let (unordered, words): (bool, &[u32; 10]) = match view {
        View::Shader(_, Some(desc)) => (false, desc),
        View::Unordered(_, _, Some(desc)) => (true, desc),
        View::Placed(unordered, resource, desc) if resource[0] == 1 => {
            (*unordered, desc[..10].try_into().ok()?)
        }
        _ => return None,
    };
    if words[1] != 1 {
        return None;
    }
    if unordered {
        // SAFETY: a buffer view's union member.
        let b = unsafe { uav_desc(words).Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        record_count(b.NumElements, raw)
    } else {
        // SAFETY: a buffer view's union member.
        let b = unsafe { srv_desc(words).Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0;
        record_count(b.NumElements, raw)
    }
}

/// Fast path of [`write_address`] for pre-resolved buffer views (never a texture).
fn write_buffer_address(data: usize, index: usize, address: u64, records: u32) {
    let words = [address as u32, (address >> 32) as u32 & 0xFFFF, records, 0];
    // SAFETY: the mapped view addresses hold 16 bytes per title and dynamic
    // slot (below `address_slots`).
    unsafe { ((data + 16 * index) as *mut [u32; 4]).write_unaligned(words) };
}

/// A texture view's console image descriptor dwords 0-3 as far as its size
/// goes: width - 1 and height - 1 of the resource's level 0 (dword 1 bits
/// 30-31, dword 2 bits 0-13 and 14-29), dword 3 an identity swizzle, the
/// view's first and last level (bits 12-15, 16-19) and the image type (bits
/// 28-31). `None` for buffers and samplers.
// shortcut: the address, format and tiling fields read 0 (no translated
// shader reads them: the shader refuses such reads where it can tell),
// and the swizzle is the identity whatever the view's component mapping.
fn texture_words(view: &View) -> Option<[u32; 4]> {
    let (resource, desc, unordered) = match view {
        View::Shader(r, desc) => (
            crate::resource::texture_desc(*r as crate::object::This)?,
            *desc,
            false,
        ),
        View::Unordered(r, _, desc) => (
            crate::resource::texture_desc(*r as crate::object::This)?,
            *desc,
            true,
        ),
        View::Placed(unordered, resource, desc) if resource[0] != 1 => {
            (*resource, desc[..10].try_into().ok(), *unordered)
        }
        _ => return None,
    };
    Some(image_words(&resource, desc.as_ref(), unordered))
}

/// [`texture_words`] of a texture of resource description `resource` (as
/// words) through a view of description `desc` (none: the resource's own).
fn image_words(resource: &[u32; 14], desc: Option<&[u32; 10]>, unordered: bool) -> [u32; 4] {
    let width = u64::from(resource[4]) | u64::from(resource[5]) << 32;
    let height = resource[6];
    let (depth, mips) = (resource[7] & 0xFFFF, resource[7] >> 16);
    let (samples, dimension) = (resource[9], resource[0]);
    // Mip count 0: the whole chain.
    let deepest = if dimension == 4 { depth } else { 1 };
    let chain = 64 - (width.max(u64::from(height)).max(u64::from(deepest)) | 1).leading_zeros();
    let mips = if mips == 0 { chain } else { mips };
    // Image types: 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array,
    // 14 2D MSAA, 15 2D MSAA array.
    let (ty, first, count) = match desc {
        // Shader and unordered view dimensions number alike up to 3D (8).
        Some(d) => {
            let ty = [0, 0, 8, 12, 9, 13, 14, 15, 10, 11, 11]
                .get(d[1] as usize)
                .copied()
                .unwrap_or(0);
            match (unordered, d[1]) {
                (_, 6 | 7) => (ty, 0, 1),
                // An unordered view's one level is its word 2 (`MipSlice`:
                // its union starts at byte 8); word 4 is an array's size or
                // a 3D view's depth. A shader view's first level and count
                // are words 4 and 5 (its union starts at byte 16).
                (true, _) => (ty, d[2], 1),
                (false, _) => (
                    ty,
                    d[4],
                    if d[5] == u32::MAX {
                        mips.saturating_sub(d[4])
                    } else {
                        d[5]
                    },
                ),
            }
        }
        None => {
            let array = depth > 1;
            let ty = match dimension {
                2 if array => 12,
                2 => 8,
                3 if samples > 1 => 14 + u32::from(array),
                3 => 9 + 4 * u32::from(array),
                _ => 10,
            };
            (ty, 0, if unordered { 1 } else { mips })
        }
    };
    let (w, h) = (width.saturating_sub(1) as u32, height.saturating_sub(1));
    let last = first + count.max(1) - 1;
    [
        0,
        (w & 3) << 30,
        (w >> 2 & 0x3FFF) | (h & 0xFFFF) << 14,
        0xFAC | (first & 0xF) << 12 | (last & 0xF) << 16 | ty << 28,
    ]
}

/// The title memory a buffer shader or unordered access view reads: its
/// address and length.
pub(crate) fn buffer_range(view: &View) -> Option<(u64, u64)> {
    let (address, len, _) = buffer_range_and_align(view)?;
    Some((address, len))
}

/// The title memory a buffer shader or unordered access view covers (address,
/// length) and the host-copy byte alignment required by [`buffer_srv`] /
/// [`buffer_uav`] (dword/16-byte aligned when lowered via [`raw_structured`],
/// else element stride).
fn buffer_range_and_align(view: &View) -> Option<(u64, u64, u64)> {
    let (base, words): (u64, &[u32; 10]) = match view {
        View::Shader(r, Some(desc)) => (
            crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64,
            desc,
        ),
        View::Placed(false, resource, desc) if resource[0] == 1 => (
            u64::from(desc[10]) | u64::from(desc[11]) << 32,
            desc[..10].try_into().ok()?,
        ),
        View::Unordered(r, _, Some(desc)) => {
            let base = crate::resource::buffer_bytes(*r as crate::object::This)?.0 as u64;
            return unordered_range_and_align(base, desc);
        }
        View::Placed(true, resource, desc) if resource[0] == 1 => {
            let base = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            return unordered_range_and_align(base, desc[..10].try_into().ok()?);
        }
        _ => return None,
    };
    let desc = srv_desc(words);
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let align = raw_structured_srv_align(
        u64::from(buffer.StructureByteStride),
        buffer.NumElements,
        desc.Format.0,
    )
    .map_or_else(|| element.max(1), |(a, _)| a);
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
        align,
    ))
}

/// The host copy a buffer view's bytes are in (the one its host view
/// reads, [`crate::shadow::for_view`]) and the view's title range.
pub(crate) fn view_copy(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    let (address, len, align) = buffer_range_and_align(view)?;
    if tarpon_shader::emit::typed_as_raw() && view_typed(view) {
        // Made raw: the copy its dwords are in ([`typed_raw_source`]).
        let raw = typed_raw_of(view)?;
        let (shadow, _) = crate::shadow::for_view(raw.start, raw.len, raw_align())?;
        return Some((shadow, address, len));
    }
    let (shadow, _) = crate::shadow::for_view(address, len, align)?;
    Some((shadow, address, len))
}

/// [`buffer_range_and_align`] of an unordered access view of memory at `base`.
fn unordered_range_and_align(base: u64, words: &[u32; 10]) -> Option<(u64, u64, u64)> {
    let desc = uav_desc(words);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { desc.Anonymous.Buffer };
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let element = buffer_element(buffer.StructureByteStride, raw, desc.Format.0)?;
    let align = raw_structured_uav_align(u64::from(buffer.StructureByteStride), buffer.NumElements)
        .map_or_else(|| element.max(1), |(a, _)| a);
    Some((
        base + buffer.FirstElement * element,
        u64::from(buffer.NumElements) * element,
        align,
    ))
}

/// The host resource a slot made by [`make`] views, and the view's own copy
/// of title memory ([`crate::shadow::for_view`]): the slot holds it, so that
/// draws reading the view find and refresh that copy.
pub(super) type Held = (ID3D12Resource, Option<HeldSource>);

/// The fields keep the normal and widened copies alive for as long as the
/// slot shows them.
#[allow(dead_code)]
#[derive(Clone)]
pub(super) enum HeldSource {
    Shadow(std::sync::Arc<crate::shadow::Shadow>),
    /// A widened three-channel view and the normal shadow it reads.
    Widened(
        std::sync::Arc<crate::shadow::Widened>,
        std::sync::Arc<crate::shadow::Shadow>,
    ),
    /// A shared host buffer view (never evicted as a texture by `HostHeap::evict`).
    Buffer,
}

/// What a slot made by [`make`] holds, if anything.
pub(super) type Kept = Option<Held>;

/// `TARPON_EVICT_INDEX=1` (off by default), read when a heap is made.
///
/// The eviction pass gives up host textures (`crate::resource::give_up`)
/// and nulls the heap slots that view them ([`HostHeap::evict`]). Without
/// the switch that looks at every slot each views heap holds, ~9-14 ms a
/// frame in the world (runs T0/T1, S0/S1: the evicting line's "given up");
/// with it, each heap keeps the slots holding each resource, and the pass
/// looks up those of the textures it gives up.
fn evict_index() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_EVICT_INDEX.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_EVICT_INDEX");
        if on {
            tracing::info!("heaps index their slots by the resource held (TARPON_EVICT_INDEX=1)");
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// [`evict_index`] for heaps made on this test's thread.
    static TEST_EVICT_INDEX: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A heap's held resources by slot ([`HostHeap::kept`]) and, with
/// [`evict_index`], the slots holding each resource (by its raw pointer).
/// Read through [`Paged`]; a slot's resource changes only with
/// [`Holds::moved`] following the write.
struct Holds {
    slots: Paged<Held>,
    by: Option<SlotIndex>,
}

/// The host textures (raw pointers) a title texture's host copy is: the
/// copy and its twin's planes, if the twin is settled.
type CopyRaws = (u64, usize, Vec<usize>);

thread_local! {
    /// [`copy_holds`]'s answers on this thread, by title texture, with the
    /// resource's host texture generation read before asking.
    static COPY_RAWS: std::cell::RefCell<
        std::collections::HashMap<usize, CopyRaws, std::hash::BuildHasherDefault<crate::list_copies::PtrHasher>>,
    > = std::cell::RefCell::default();
}

/// Whether host resource `held` (a raw pointer) is title texture `r`'s
/// host copy or a plane of its twin. Asked for every placed texture slot a
/// draw reads ([`HostHeap::needs_remake`]): each thread keeps the answers
/// while the resource's host texture generation stays, so the resource's
/// lock and a reference on its shared host texture are not taken each time.
fn copy_holds(r: crate::object::This, held: usize) -> bool {
    if !crate::list_copies::on() {
        return crate::resource::host_copy(r).is_some_and(|copy| {
            windows::core::Interface::as_raw(&copy.texture) as usize == held
                || copy.twin.get().and_then(Option::as_ref).is_some_and(|t| {
                    t.planes
                        .iter()
                        .any(|p| windows::core::Interface::as_raw(&p.texture) as usize == held)
                })
        });
    }
    let raws = |copy: &crate::resource::HostTexture| -> (usize, Option<Vec<usize>>) {
        let own = windows::core::Interface::as_raw(&copy.texture) as usize;
        let twin = copy.twin.get().map(|t| {
            t.as_ref().map_or_else(Vec::new, |t| {
                t.planes
                    .iter()
                    .map(|p| windows::core::Interface::as_raw(&p.texture) as usize)
                    .collect()
            })
        });
        (own, twin)
    };
    let holds = |own: usize, twin: &[usize]| own == held || twin.contains(&held);
    let generation = crate::resource::host_gen(r);
    let seen = COPY_RAWS.with_borrow(|m| {
        m.get(&(r as usize))
            .filter(|(g, ..)| *g == generation)
            .map(|(_, own, twin)| holds(*own, twin))
    });
    if let Some(answer) = seen {
        return answer;
    }
    let Some(copy) = crate::resource::host_copy(r) else {
        return false;
    };
    let (own, twin) = raws(&copy);
    let answer = holds(own, twin.as_deref().unwrap_or(&[]));
    // A twin not settled yet may still come: asked again next time.
    if let Some(twin) = twin {
        COPY_RAWS.with_borrow_mut(|m| {
            if m.len() >= 16384 {
                m.clear();
            }
            m.insert(r as usize, (generation, own, twin));
        });
    }
    answer
}

/// Slots to a page of [`RawHolds`].
const RAW_PAGE: usize = 256;

/// [`HostHeap::kept_raw`]: a word per slot, read without a lock; pages
/// made when a slot of theirs first holds something.
struct RawHolds(Box<[std::sync::OnceLock<Box<[std::sync::atomic::AtomicUsize]>>]>);

impl RawHolds {
    fn new(len: usize) -> Self {
        Self(
            (0..len.div_ceil(RAW_PAGE))
                .map(|_| std::sync::OnceLock::new())
                .collect(),
        )
    }

    /// Under [`HostHeap::kept`]'s lock.
    fn set(&self, index: usize, raw: usize) {
        let Some(page) = self.0.get(index / RAW_PAGE) else {
            return;
        };
        if raw == 0 && page.get().is_none() {
            return;
        }
        let words = page.get_or_init(|| {
            (0..RAW_PAGE)
                .map(|_| std::sync::atomic::AtomicUsize::new(0))
                .collect()
        });
        words[index % RAW_PAGE].store(raw, Ordering::Release);
    }

    fn get(&self, index: usize) -> usize {
        self.0
            .get(index / RAW_PAGE)
            .and_then(std::sync::OnceLock::get)
            .map_or(0, |words| words[index % RAW_PAGE].load(Ordering::Acquire))
    }
}

impl Holds {
    fn new(len: usize, indexed: bool) -> Self {
        Self {
            slots: Paged::new(len),
            by: indexed.then(SlotIndex::default),
        }
    }

    /// Slot `index` (of [`Paged::slot`]), to write.
    fn slot(&mut self, index: usize, make: bool) -> Option<&mut Option<Held>> {
        self.slots.slot(index, make)
    }

    /// Slot `index` held the resource `old` and now `new` (raw pointers).
    fn moved(&mut self, index: u32, old: Option<usize>, new: Option<usize>) {
        if old != new
            && let Some(by) = &mut self.by
        {
            by.moved(index, old, new);
        }
    }

    /// The slots holding any of `resources` (raw pointers), unsorted;
    /// `None` without the index.
    fn holding(&self, resources: &std::collections::HashSet<usize>) -> Option<Vec<u32>> {
        let by = self.by.as_ref()?;
        let mut out = Vec::new();
        for &r in resources {
            by.extend_slots(r, &mut out);
        }
        Some(out)
    }
}

impl std::ops::Deref for Holds {
    type Target = Paged<Held>;
    fn deref(&self) -> &Paged<Held> {
        &self.slots
    }
}

/// The slots holding each resource (raw pointer): most are held by one or a
/// few (stored inline in [`crate::slot_set::SlotSet::Few`] with no heap
/// allocation), while in a world scene one resource can fill tens or hundreds
/// of thousands (an aliased or arena buffer under every buffer view), which
/// promotes to a paged bitset ([`crate::slot_set::SlotSet::Many`]) so each
/// slot transition is a single bit flip in a 512-byte page with no per-slot
/// hashing. Multiply-and-fold hashing ([`crate::census_maps::Hashing::Fold`])
/// avoids SipHash on internal raw resource pointers.
struct SlotIndex(
    std::collections::HashMap<usize, crate::slot_set::SlotSet, crate::census_maps::Hashing>,
);

impl Default for SlotIndex {
    fn default() -> Self {
        Self(std::collections::HashMap::with_hasher(
            crate::census_maps::Hashing::Fold,
        ))
    }
}

impl SlotIndex {
    fn moved(&mut self, index: u32, old: Option<usize>, new: Option<usize>) {
        if let Some(old) = old
            && let std::collections::hash_map::Entry::Occupied(mut e) = self.0.entry(old)
        {
            e.get_mut().remove(index);
            if e.get().is_empty() {
                e.remove();
            }
        }
        if let Some(new) = new {
            self.0.entry(new).or_default().insert(index);
        }
    }

    fn extend_slots(&self, resource: usize, out: &mut Vec<u32>) {
        if let Some(slots) = self.0.get(&resource) {
            out.extend(slots.iter());
        }
    }

    #[cfg(test)]
    fn slots(&self, resource: usize) -> Vec<u32> {
        let mut out = Vec::new();
        self.extend_slots(resource, &mut out);
        out
    }
}

#[cfg(test)]
mod slot_index_tests {
    use super::SlotIndex;

    #[test]
    fn the_index_follows_what_each_slot_holds() {
        let mut by = SlotIndex::default();
        by.moved(3, None, Some(0xa));
        by.moved(5, None, Some(0xa));
        by.moved(7, None, Some(0xb));
        let sorted = |by: &SlotIndex, r| {
            let mut v = by.slots(r);
            v.sort_unstable();
            v
        };
        assert_eq!(sorted(&by, 0xa), [3, 5]);
        by.moved(3, Some(0xa), Some(0xb));
        assert_eq!(sorted(&by, 0xa), [5], "slot 3 left a");
        assert_eq!(sorted(&by, 0xb), [3, 7]);
        by.moved(5, Some(0xa), None);
        assert!(by.slots(0xa).is_empty(), "nothing holds a");
        assert!(!by.0.contains_key(&0xa), "and it is forgotten");
        by.moved(7, Some(0xb), Some(0xb));
        assert_eq!(sorted(&by, 0xb), [3, 7], "the same again is kept once");
    }

    /// A resource held by thousands of slots (a shadow arena buffer viewed
    /// by every buffer view in a world scene) must not make each move cost
    /// a scan of its slots: with `Vec::position` and `Vec::contains`, about
    /// 11,000 moves a frame took 170-380 ms of a 16 GB M1 Pro's frame.
    #[test]
    fn moves_stay_cheap_when_one_resource_fills_thousands_of_slots() {
        const N: u32 = 10_000;
        let (a, b, c, d) = (0xa, 0xb, 0xc, 0xd);
        // Every slot onto `a`, over to `b` and back: the time of `3 n` moves.
        let moves = |n: u32| {
            let mut by = SlotIndex::default();
            let started = std::time::Instant::now();
            for i in 0..n {
                by.moved(i, None, Some(a));
            }
            for i in 0..n {
                by.moved(i, Some(a), Some(b));
            }
            for i in (0..n).rev() {
                by.moved(i, Some(b), Some(a));
            }
            (by, started.elapsed())
        };
        // Eight times the slots must take about eight times as long, not
        // 64 as a scan of each resource's slots would. A ratio, not a time,
        // so a busy machine (the suite in parallel) does not fail it; the
        // best of three runs of each size takes out one-off stalls.
        let best = |n: u32| (0..3).map(|_| moves(n).1).min().unwrap();
        let (small, large) = (best(4_000), best(32_000));
        let ratio = large.as_secs_f64() / small.as_secs_f64().max(1e-6);
        assert!(
            ratio < 32.0,
            "8x the slots took {ratio:.1}x as long ({small:?} then {large:?})"
        );
        let (mut by, _) = moves(N);
        let mut held = by.slots(a);
        held.sort_unstable();
        assert_eq!(
            held,
            (0..N).collect::<Vec<_>>(),
            "every slot is back on a, once"
        );
        assert!(
            by.slots(b).is_empty() && !by.0.contains_key(&b),
            "b is forgotten"
        );

        by.moved(5, Some(a), Some(a));
        assert_eq!(by.slots(a).len(), N as usize, "the same again is kept once");

        by.moved(N, None, Some(c));
        by.moved(N, Some(c), None);
        assert!(!by.0.contains_key(&c), "the last slot leaving c forgets c");

        by.moved(N + 1, None, Some(d));
        by.moved(7, Some(d), None); // d never held slot 7
        assert_eq!(by.slots(d), [N + 1], "d keeps its own slot");
        assert_eq!(by.slots(a).len(), N as usize, "and a still holds 7");
    }
}

/// An old descriptor's resource and any arena slice it still reads.
type RetiredView = (
    ID3D12Resource,
    Option<std::sync::Arc<crate::shadow::Shadow>>,
);

/// Buffer views refused so far (diagnostics: the first are logged).
#[cfg(feature = "diagnostics")]
static REFUSED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

fn buffer_srv(
    address: u64,
    len: u64,
    mut desc: D3D12_SHADER_RESOURCE_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    let element = element_size(&desc);
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    if element == 0 {
        once!(len, "buffer view of elements without a size");
        return None;
    }
    let typed = typed_buffer(
        buffer.StructureByteStride,
        buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
    );
    if typed && tarpon_shader::emit::typed_as_raw() {
        let start = address + buffer.FirstElement * element;
        return typed_raw_srv(desc.Format.0, start, buffer.NumElements, at);
    }
    let stride = u64::from(buffer.StructureByteStride);
    let raw_struct = raw_structured_srv_align(stride, buffer.NumElements, desc.Format.0);
    // The copy its own bytes are in, its first element counted from there.
    // When `raw_structured` lowers this structured SRV to a raw `R32_TYPELESS`
    // view, only dword (Wine) or 16-byte (native) offset alignment is needed,
    // letting views inside an enclosing zero-copy aliased heap avoid creating
    // separate `exact()` shadow copies.
    let start = address + buffer.FirstElement * element;
    let bytes = u64::from(buffer.NumElements) * element;
    let view_align = raw_struct.map_or(element, |(align, _)| align);
    let typed = typed_buffer(
        buffer.StructureByteStride,
        buffer.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0,
    );
    let Some((shadow, own)) = crate::shadow::for_view_of(start, bytes, view_align, typed) else {
        #[cfg(feature = "diagnostics")]
        if REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::info!(
                start = format_args!("{start:#x}"),
                len,
                element,
                count = buffer.NumElements,
                "refused buffer view: no host copy"
            );
        }
        return None;
    };
    let host = host()?;
    if let Some((align, dwords)) = raw_struct {
        let byte = shadow.offset(start);
        if !byte.is_multiple_of(align) || !in_buffer(&shadow.buffer, byte / 4, dwords, 4) {
            let (first, count, element) = (byte / 4, dwords, 4u64);
            #[cfg(feature = "diagnostics")]
            if REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    first,
                    count,
                    element,
                    "refused buffer view: empty or past its copy"
                );
            }
            once!(
                first,
                count,
                element,
                "buffer view empty or past its host copy"
            );
            return None;
        }
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_SRV {
            FirstElement: byte / 4,
            NumElements: dwords,
            StructureByteStride: 0,
            Flags: D3D12_BUFFER_SRV_FLAG_RAW,
        };
    } else {
        buffer.FirstElement = shadow.offset(start) / element;
        let (first, count) = (buffer.FirstElement, buffer.NumElements);
        if !in_buffer(&shadow.buffer, first, count, element) {
            #[cfg(feature = "diagnostics")]
            if REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
                tracing::info!(
                    start = format_args!("{start:#x}"),
                    first,
                    count,
                    element,
                    "refused buffer view: empty or past its copy"
                );
            }
            once!(
                first,
                count,
                element,
                "buffer view empty or past its host copy"
            );
            return None;
        }
        if crate::under_wine()
            && matches!(desc.Format.0, 6..=8)
            && let Some(w) = widened_w(desc.Format.0)
            && let Some(widened) = shadow.widened(start, u64::from(count) * 12, w)
        {
            desc.Format = widened_format(desc.Format.0).expect("a three-channel format");
            buffer.FirstElement = 0;
            buffer.NumElements = count;
            let backend_desc = backend_srv(&desc)?;
            host.create_srv(Some(&widened.buffer), Some(&backend_desc), at);
            return Some(Some((
                widened.buffer.clone(),
                Some(HeldSource::Widened(widened, shadow.clone())),
            )));
        }
        if stride > 0 && raw_structured() {
            let byte = first * stride;
            once!(
                byte,
                stride,
                "structured buffer view not made raw: unaligned"
            );
        }
    }
    let backend_desc = backend_srv(&desc)?;
    host.create_srv(Some(&shadow.buffer), Some(&backend_desc), at);
    Some(Some((
        shadow.buffer.clone(),
        Some(if own {
            HeldSource::Shadow(shadow)
        } else {
            HeldSource::Buffer
        }),
    )))
}

/// Alignment and dword count when a structured SRV will be lowered to a raw
/// `R32_TYPELESS` view ([`raw_structured`]): scalar and offset-only buffer
/// reads emit `rawBufferLoad` on a raw handle (`tarpon_shader::emit`), which
/// D3D12 leaves undefined on a structured SRV (NVIDIA treats the byte offset as
/// an element index, hanging `WindNew` loops). NVIDIA, WARP and D3DMetal/Metal
/// all read both raw handles and structured handles accurately from a raw view
/// of the same bytes; under Wine any dword-aligned start (`+8B` or `+680B`)
/// works, while native D3D12 requires 16-byte alignment.
fn raw_structured_srv_align(stride: u64, count: u32, format: i32) -> Option<(u64, u32)> {
    if stride == 0
        || !raw_structured()
        || !stride.is_multiple_of(4)
        || (crate::under_wine() && matches!(format, 6..=8))
    {
        return None;
    }
    let bytes = u64::from(count).checked_mul(stride)?;
    let dwords = u32::try_from(bytes / 4).ok()?;
    let align = if crate::shader_cache::under_wine() {
        4
    } else {
        16
    };
    Some((align, dwords))
}

/// Alignment and dword count when a structured UAV will be lowered to a raw
/// `R32_TYPELESS` view under Wine (`tarpon-d3d12` / D3DMetal both serve
/// structured-handle and raw-handle loads, stores, and atomics from a raw UAV
/// of the same bytes, with 4-byte offset alignment, avoiding `exact()` shadow
/// copies and marked copy-backs inside zero-copy aliased heaps).
fn raw_structured_uav_align(stride: u64, count: u32) -> Option<(u64, u32)> {
    if stride == 0
        || !crate::shader_cache::under_wine()
        || !raw_structured()
        || !stride.is_multiple_of(4)
    {
        return None;
    }
    let bytes = u64::from(count).checked_mul(stride)?;
    let dwords = u32::try_from(bytes / 4).ok()?;
    Some((4, dwords))
}

/// Whether structured buffer views are made raw ([`buffer_srv`], and under
/// Wine [`buffer_uav`]): under Wine (D3DMetal / native Metal) and on NVIDIA
/// hosts, both of which serve structured-handle and raw-handle `rawBufferLoad`s
/// from a raw view of the same bytes. `TARPON_RAW_STRUCTURED=0` or `=1`
/// overrides.
fn raw_structured() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = match std::env::var("TARPON_RAW_STRUCTURED").as_deref() {
            Ok("0" | "false" | "off") => false,
            Ok("1" | "true" | "on") => true,
            _ => crate::shader_cache::under_wine() || crate::host::host_vendor() == 0x10DE,
        };
        tracing::info!(on, "structured buffer views made raw");
        on
    })
}

/// Whether `count` elements of `element` bytes from element `first` lie in
/// `buffer`. The console takes a view that is empty or runs past its
/// memory; the host removes the device for one.
fn in_buffer(buffer: &ID3D12Resource, first: u64, count: u32, element: u64) -> bool {
    // SAFETY: a live buffer.
    within(unsafe { buffer.GetDesc() }.Width, first, count, element)
}

fn within(width: u64, first: u64, count: u32, element: u64) -> bool {
    count > 0
        && first
            .saturating_add(u64::from(count))
            .saturating_mul(element)
            <= width
}

/// An unordered access view of title buffer memory at `address` (`len`
/// bytes) on its host copy, as [`buffer_srv`]; false if the copy cannot be
/// written by shaders (upload memory).
/// shortcut: what shaders write stays in the host copy; title memory (and
/// so the CPU, and copies run on the CPU) does not see it.
fn buffer_uav(
    address: u64,
    len: u64,
    mut desc: D3D12_UNORDERED_ACCESS_VIEW_DESC,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Option<Kept> {
    // SAFETY: a buffer view's union member.
    let buffer = unsafe { &mut desc.Anonymous.Buffer };
    let raw = buffer.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
    let element = buffer_element(buffer.StructureByteStride, raw, desc.Format.0).unwrap_or(0);
    if element == 0 {
        once!(len, "unordered buffer view of elements without a size");
        return None;
    }
    let format = desc.Format.0;
    if typed_buffer(buffer.StructureByteStride, raw) && tarpon_shader::emit::typed_as_raw() {
        let start = address + buffer.FirstElement * element;
        return typed_raw_uav(format, start, buffer.NumElements, at);
    }
    let typed_three_channel =
        typed_buffer(buffer.StructureByteStride, raw) && matches!(format, 6..=8);
    // D3DMetal 3.0 reports typed-UAV support for these formats, then tries
    // to make an unsupported three-channel Metal format and aborts inside the
    // void CreateUnorderedAccessView call. D3D12 exposes no D3DMetal version,
    // so keep the Wine-wide guard until 4.0 is characterized. The caller
    // installs a null UAV and keeps no resource or mark.
    if typed_three_channel && crate::under_wine() {
        once!(
            format,
            "three-channel typed unordered buffer view under Wine"
        );
        return None;
    }
    let stride = u64::from(buffer.StructureByteStride);
    let raw_struct = raw_structured_uav_align(stride, buffer.NumElements);
    let start = address + buffer.FirstElement * element;
    let bytes = u64::from(buffer.NumElements) * element;
    let view_align = raw_struct.map_or(element, |(align, _)| align);
    let typed = typed_buffer(buffer.StructureByteStride, raw);
    let (shadow, own) = crate::shadow::for_view_of(start, bytes, view_align, typed)?;
    // SAFETY: a live buffer.
    let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
    if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
        once!("unordered access to a buffer whose host copy shaders cannot write");
        return None;
    }
    if let Some((align, dwords)) = raw_struct {
        let byte = shadow.offset(start);
        if !byte.is_multiple_of(align) || !in_buffer(&shadow.buffer, byte / 4, dwords, 4) {
            let (first, count, element) = (byte / 4, dwords, 4u64);
            once!(
                first,
                count,
                element,
                "unordered buffer view empty or past its host copy"
            );
            return None;
        }
        desc.Format = DXGI_FORMAT_R32_TYPELESS;
        desc.Anonymous.Buffer = D3D12_BUFFER_UAV {
            FirstElement: byte / 4,
            NumElements: dwords,
            StructureByteStride: 0,
            CounterOffsetInBytes: 0,
            Flags: D3D12_BUFFER_UAV_FLAG_RAW,
        };
    } else {
        buffer.FirstElement = shadow.offset(start) / element;
        buffer.CounterOffsetInBytes = 0;
        let (first, count) = (buffer.FirstElement, buffer.NumElements);
        if !in_buffer(&shadow.buffer, first, count, element) {
            once!(
                first,
                count,
                element,
                "unordered buffer view empty or past its host copy"
            );
            return None;
        }
    }
    let host = host()?;
    if typed_three_channel {
        // The COM method has no HRESULT. On native hosts, reject a format
        // the device does not advertise and a device already removed.
        // SAFETY: plain device queries.
        if unsafe { host.device.GetDeviceRemovedReason() }.is_err() || !typed_store(format as u32) {
            once!(
                format,
                "three-channel typed unordered buffer view the host cannot make"
            );
            return None;
        }
    }
    let backend_desc = backend_uav(&desc)?;
    host.create_uav(Some(&shadow.buffer), Some(&backend_desc), at);
    // CreateUnorderedAccessView is void and cannot report failure directly.
    // If it removed the native device, do not keep its descriptor or mark.
    // SAFETY: a plain device query.
    if typed_three_channel && unsafe { host.device.GetDeviceRemovedReason() }.is_err() {
        once!(
            format,
            "device removed making a three-channel typed unordered buffer view"
        );
        return None;
    }
    MARK.with(|m| m.set(shadow.mark_entry(start)));
    Some(Some((
        shadow.buffer.clone(),
        Some(if own {
            HeldSource::Shadow(shadow)
        } else {
            HeldSource::Buffer
        }),
    )))
}

thread_local! {
    /// The view-mark entry of the unordered buffer view [`make`] last made
    /// on this thread ([`make_marked`]).
    static MARK: std::cell::Cell<Option<(u32, u32)>> = const { std::cell::Cell::new(None) };
}

thread_local! {
    /// [`scratch_view`]'s heap.
    static SCRATCH: std::cell::OnceCell<Option<(ID3D12DescriptorHeap, D3D12_CPU_DESCRIPTOR_HANDLE)>> =
        const { std::cell::OnceCell::new() };
}

/// A view descriptor of this thread's, outside any shader-visible heap: a
/// view is made there without a lock, then copied into its slot under it.
fn scratch_view() -> Option<D3D12_CPU_DESCRIPTOR_HANDLE> {
    SCRATCH.with(|s| {
        s.get_or_init(|| {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            };
            // SAFETY: plain creation and a query of the heap made.
            let heap: ID3D12DescriptorHeap =
                unsafe { host()?.device.CreateDescriptorHeap(&desc) }.ok()?;
            // SAFETY: a live heap.
            let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
            Some((heap, at))
        })
        .as_ref()
        .map(|(_, at)| *at)
    })
}

/// [`make`], and the view-mark entry of the view if it is an unordered
/// buffer view whose writes shaders mark (`tarpon_shader::emit`, "Write
/// marks").
fn make_marked(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> (Option<Kept>, Option<(u32, u32)>) {
    MARK.with(|m| m.set(None));
    let kept = make(view, at);
    (kept, MARK.with(std::cell::Cell::take))
}

/// Whether the host can make a shader (or unordered access) view of
/// `texture` in `format` (none: the texture's own). The console allows any
/// view; the host refuses (and removes the device for) views without the
/// resource's permission, of typed depth, and in a format neither of the
/// resource's family nor among the formats it was made castable to
/// (`castable`, `resource::castable`). A view of a typed texture in another
/// format of its family takes the texture's format unless it is castable.
/// shortcut: such a view (sRGB of UNORM, say, on a texture the host made
/// without castable formats) reads without its conversion.
fn fits(
    copy: &crate::resource::HostTexture,
    mut format: Option<&mut DXGI_FORMAT>,
    unordered: bool,
) -> bool {
    use crate::resource::{DEPTH_FORMATS, family};
    // SAFETY: a live resource.
    let d = unsafe { copy.texture.GetDesc() };
    let castable = &copy.castable;
    let allowed = if unordered {
        d.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
    } else {
        d.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
    };
    let own = d.Format.0 as u32;
    if !allowed || DEPTH_FORMATS.iter().any(|&(typed, _)| typed == own) {
        once!(
            unordered,
            format = own,
            flags = d.Flags.0,
            "view the host does not allow"
        );
        return false;
    }
    // Every family has more than one format, its typeless one first.
    let is_typeless = |f: u32| family(f) == f && family(f + 1) == f;
    let typeless = is_typeless(own);
    if let Some(format) = format.as_deref_mut()
        && unordered
        && let Some(&(_, linear)) = crate::resource::SRGB
            .iter()
            .find(|&&(s, _)| s == format.0 as u32)
    {
        format.0 = linear as i32;
    }
    let view = format.as_ref().map_or(0, |f| f.0 as u32);
    // A typed unordered view in a format the host cannot store to
    // (B5G5R5A1_UNORM on NVIDIA) removes the device when made, in the
    // texture's own format too: the slot stays null, its writes dropped.
    // The format checked is the one the view is made in: a typed
    // texture's own unless the requested one is castable (below).
    let typed = if view == 0 || (!typeless && !castable.contains(&view)) {
        own
    } else {
        view
    };
    if unordered && !(view == 0 && typeless) && !typed_store(typed) {
        once!(
            view = typed,
            own,
            "an unordered view in a format the host cannot store"
        );
        return false;
    }
    if view == 0 {
        return !typeless && (!unordered || typed_store(own));
    }
    // A packed 16-bit target made R8G8B8A8_UNORM on this GPU
    // (`resource::target_format`): views name the format it has.
    if let Some(packed) = copy.promoted_from {
        if packed != view {
            return false;
        }
        if let Some(format) = format {
            *format = d.Format;
        }
        return true;
    }
    if DEPTH_FORMATS.iter().any(|&(typed, _)| typed == view) || is_typeless(view) {
        once!(unordered, view, own, "view the host does not allow");
        return false;
    }
    let cast = castable.contains(&view);
    if family(view) != family(own) && !cast {
        once!(view, own, "view format of another family");
        return false;
    }
    let effective = if typeless || cast { view } else { own };
    if unordered && !typed_store(effective) {
        once!(
            view = effective,
            own,
            "an unordered view in a format the host cannot store"
        );
        return false;
    }
    if let Some(format) = format
        && !typeless
        && !cast
    {
        *format = d.Format;
    }
    true
}

/// Whether a view without a description of `resource` (a title texture)
/// may take its host texture's defaults: not when the host texture has
/// another format than the title's (typeless, or shared with a title
/// texture of another format of the same memory).
/// shortcut: such views are null; spell the description out (dimension,
/// mips) if the title makes them.
fn default_view(resource: crate::object::This) -> bool {
    let other = crate::resource::view_format(resource);
    if other.is_some() {
        once!(
            format = other,
            "a view without a description of a texture whose host texture has another format"
        );
    }
    other.is_none()
}

/// Whether the host stores to typed unordered views of `format`.
fn typed_store(format: u32) -> bool {
    static KNOWN: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, ok)) = known.iter().find(|(f, _)| *f == format) {
        return ok;
    }
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: DXGI_FORMAT(format as i32),
        ..Default::default()
    };
    let ok = host().is_some_and(|h| {
        // SAFETY: a plain query into a struct of its size.
        unsafe {
            h.device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        }
        .is_ok()
            && support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
    });
    known.push((format, ok));
    ok
}

/// Makes the host descriptor for `view` at `at` (in any host view heap):
/// the host resource it views, if it can.
pub(crate) fn make_view(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<ID3D12Resource> {
    make(view, at).flatten().map(|k| k.0)
}

/// Makes the host descriptor for `view` at `at`: the host resource it
/// views, or `None` if it cannot.
fn make(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<Kept> {
    let host = host()?;
    let device = &host.device;
    match view {
        &View::Constant(address, size) => {
            // Constant buffers in the title's slots, through the heap itself
            // or a table, are read as raw buffers by translated shaders
            // (`tarpon_shader::emit`, "Constant buffers in the heap"): the
            // console needs 16-byte alignment, a host constant buffer view
            // 256, which most of the title's do not have on the host.
            let shadow = crate::shadow::find(address, u64::from(size))?;
            let bytes = u64::from(size).min(shadow.left(address));
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV {
                        NumElements: (bytes / 4) as u32,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            };
            buffer_srv(address, bytes, desc, at)
        }
        View::Shader(resource, desc) => {
            let resource = *resource as crate::object::This;
            if let Some(copy) = crate::resource::host_copy(resource) {
                copy.viewed
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                let texture = &copy.texture;
                let mut desc = desc.as_ref().map(srv_desc);
                if desc.is_none() && !default_view(resource) {
                    return None;
                }
                if let Some(desc) = desc.as_mut()
                    && desc.Format.0 == 0
                    && let Some(format) = crate::resource::view_format(resource)
                {
                    desc.Format = DXGI_FORMAT(format as i32);
                }
                if !fits(&copy, desc.as_mut().map(|d| &mut d.Format), false) {
                    return None;
                }
                #[cfg(feature = "diagnostics")]
                copy.note_reached(desc.as_ref().map_or(0, first_mip));
                let backend_desc = match desc.as_ref() {
                    Some(d) => Some(backend_srv(d)?),
                    None => None,
                };
                host.create_srv(Some(texture), backend_desc.as_ref(), at);
                Some(Some((texture.clone(), None)))
            } else if let (Some((data, len)), Some(desc)) =
                (crate::resource::buffer_bytes(resource), desc)
            {
                buffer_srv(data as u64, len, srv_desc(desc), at)
            } else {
                None
            }
        }
        View::Unordered(resource, _counter, desc) => {
            let resource = *resource as crate::object::This;
            let Some(copy) = crate::resource::host_copy(resource) else {
                return match (crate::resource::buffer_bytes(resource), desc) {
                    (Some((data, len)), Some(desc)) => {
                        buffer_uav(data as u64, len, uav_desc(desc), at)
                    }
                    _ => None,
                };
            };
            copy.viewed
                .store(true, std::sync::atomic::Ordering::Relaxed);
            // Shaders indexing the heap write through this view without
            // moving the texture to a write state: kept from now on, unless
            // `TARPON_EVICT_HEAP_UAV` lets it go until shaders write
            // through heaps (`crate::resource::evictable`).
            if crate::resource::evict_heap_uav() {
                copy.note_heap_writable();
            } else {
                copy.note_state(0x8);
            }
            let texture = &copy.texture;
            // A depth texture's unordered views write its twin.
            // SAFETY: a live resource.
            if unsafe { texture.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 != 0
            {
                return crate::twin::uav(resource, &copy, desc.as_ref(), at)
                    .map(|twin| Some((twin, None)));
            }
            let mut desc = desc.as_ref().map(uav_desc);
            if desc.is_none() && !default_view(resource) {
                return None;
            }
            if let Some(desc) = desc.as_mut()
                && desc.Format.0 == 0
                && let Some(format) = crate::resource::view_format(resource)
            {
                desc.Format = DXGI_FORMAT(format as i32);
            }
            if !fits(&copy, desc.as_mut().map(|d| &mut d.Format), true) {
                return None;
            }
            let backend_desc = match desc.as_ref() {
                Some(d) => Some(backend_uav(d)?),
                None => None,
            };
            host.create_uav(Some(texture), backend_desc.as_ref(), at);
            Some(Some((texture.clone(), None)))
        }
        View::Sampler(words) => {
            // SAFETY: 13 words in the host's layout.
            let desc = unsafe {
                std::ptr::from_ref(words)
                    .cast::<D3D12_SAMPLER_DESC>()
                    .read_unaligned()
            };
            host.create_sampler(&backend_sampler(&desc), at);
            Some(None)
        }
        View::ConsoleSampler(words) => {
            let desc = crate::sampler::console(words, crate::sampler::aniso_point_mip(device));
            host.create_sampler(&backend_sampler(&desc), at);
            Some(None)
        }
        View::Placed(unordered, resource, desc) => {
            if let Some(view) = placed_texture(view) {
                return make(&view, at);
            }
            const BUFFER: u32 = 1;
            if resource[0] != BUFFER {
                return None;
            }
            // The resource description's width, after the alignment.
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let words: &[u32; 10] = desc[..10].try_into().unwrap_or(&[0; 10]);
            if *unordered {
                buffer_uav(address, len, uav_desc(words), at)
            } else {
                buffer_srv(address, len, srv_desc(words), at)
            }
        }
    }
}

/// Whether `view` is a sampler descriptor (must only be created on a sampler
/// heap, never on a CBV/SRV/UAV heap).
fn is_sampler(view: &View) -> bool {
    matches!(view, View::Sampler(_) | View::ConsoleSampler(_))
}

fn warn_heap_mismatch(index: u32, sampler_heap: bool, sampler_view: bool) {
    static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            index,
            sampler_heap,
            sampler_view,
            "descriptor record kind mismatches host heap type; clearing slot"
        );
    }
}

/// Whether `view` is an unordered view of a resource object's texture.
fn is_unordered_texture(view: &View) -> bool {
    matches!(view, View::Unordered(r, _, _) if crate::resource::texture_memory(*r as crate::object::This).is_some())
}

/// Whether `view` is a view of a texture the title placed in memory itself.
pub(crate) fn is_placed_texture(view: &View) -> bool {
    matches!(view, View::Placed(_, resource, _) if resource[0] != 1)
}

/// Makes what a host view of `view` needs, if it is not made yet: the
/// texture it views (made on first use) or the host copy of the buffer
/// memory it views. The slot's view is then quick to make.
fn prepare(view: &View) {
    #[cfg(test)]
    tests::while_preparing();
    match view {
        View::Placed(..) if is_placed_texture(view) => {
            let _ = placed_texture(view);
        }
        View::Shader(r, _) | View::Unordered(r, _, _)
            if crate::resource::texture_memory(*r as crate::object::This).is_some() =>
        {
            let _ = crate::resource::host_resource(*r as crate::object::This);
        }
        _ => {
            let _ = view_copy(view);
        }
    }
}

/// Whether `view` is a shader view of a texture (one placed in memory, or a
/// resource object's): such a slot left null is made when read.
/// Slots held for [`show_after`] since the start: held, made later, and
/// written again by the title before that.
static SHOWN_AFTER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[cfg(test)]
thread_local! {
    /// Test-only per-thread override for [`show_after`].
    static TEST_SHOW_AFTER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Forces [`show_after`] on or off on this thread (`None`: the switch).
#[cfg(test)]
pub(crate) fn set_show_after(on: Option<bool>) {
    TEST_SHOW_AFTER.set(on);
}

/// Whether a heap slot whose new record views a host texture made while a
/// submission may still run keeps showing what it showed until the next
/// submission (`TARPON_SHOW_AFTER=1`; off by default).
///
/// Lists on the GPU read heap slots by index. Changed at once, a slot shows
/// those lists a texture made after they were handed to the queue: under
/// D3D12 on an RX 7900 XTX every device loss with a page-fault address was at
/// a texture made and shown in the last tenth of a second (ported from
/// avatarmanz's 7900XTX fork's `TARPON_SHOW_AFTER` and
/// `TARPON_SHOW_NEW_LATER`). Here the held slot is made in the next
/// submission's preparation, when no submission runs, and before the
/// uploads of the textures heap slots view are collected.
pub(crate) fn show_after() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SHOW_AFTER.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_SHOW_AFTER"))
}

/// Whether `view` views a host texture made while a submission may still
/// run ([`crate::resource::HostTexture::fresh`]).
fn fresh_texture(view: &View) -> bool {
    if !is_texture(view) {
        return false;
    }
    let resource = match view {
        View::Shader(r, _) => *r,
        _ => match placed_texture(view) {
            Some(View::Shader(r, _)) => r,
            _ => return false,
        },
    };
    crate::resource::host_copy(resource as crate::object::This).is_some_and(|copy| copy.fresh())
}

pub(crate) fn is_texture(view: &View) -> bool {
    is_placed_texture(view)
        || matches!(view, View::Shader(r, _) if crate::resource::texture_memory(*r as crate::object::This).is_some())
}

/// Whether `view` is a read-only (SRV) texture view suitable for background
/// creation and upload (`View::Placed(false, ..)` texture or `View::Shader` of
/// a title texture).
pub(crate) fn is_texture_view(view: &View) -> bool {
    matches!(view, View::Placed(false, resource, _) if resource[0] != 1)
        || matches!(view, View::Shader(r, _) if crate::resource::texture_memory(*r as crate::object::This).is_some())
}

/// A view of a texture the title placed in memory itself, as a view of the
/// resource made for that memory (on first use).
pub(crate) fn placed_texture(view: &View) -> Option<View> {
    const BUFFER: u32 = 1;
    let View::Placed(unordered, resource, desc) = view else {
        return None;
    };
    if resource[0] == BUFFER {
        return None;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    let texture = crate::resource::texture_at(address, resource)?;
    let view_desc = desc[..10].try_into().ok();
    Some(if *unordered {
        View::Unordered(texture as usize, 0, view_desc)
    } else {
        View::Shader(texture as usize, view_desc)
    })
}

/// A null view of the kind `view` is, for a slot whose view the host
/// cannot make: unordered access (to a buffer or a 2D texture) or a shader
/// view. Writes to it are dropped, reads give zeros.
fn null_for(view: &View, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let is_buffer = |r: &usize| crate::resource::buffer_bytes(*r as crate::object::This).is_some();
    // Unordered views: whether a buffer, and the title's view dimension.
    let (buffer, dimension) = match view {
        View::Unordered(r, _, desc) => (
            is_buffer(r) || desc.is_some_and(|d| d[1] == 1),
            desc.map(|d| d[1]),
        ),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        // Shader views of buffers read nothing through a null buffer view:
        // a null 2D view where the shader expects a buffer is a mismatch
        // the hardware does not survive in general (GPU-based validation
        // reports it).
        View::Shader(r, desc) if is_buffer(r) || desc.is_some_and(|d| d[1] == 1) => {
            return null_buffer_view(at);
        }
        View::Placed(false, resource, _) if resource[0] == 1 => return null_buffer_view(at),
        // Textures: a null view of the title's dimension (1D, arrays, 3D,
        // cubes), not always 2D.
        View::Shader(_, Some(desc)) => return null_like(desc, at),
        View::Placed(false, _, desc) => {
            return null_like(desc[..10].try_into().unwrap_or(&[0; 10]), at);
        }
        // Read as raw buffers, as made (`make`).
        View::Constant(..) => return null_buffer_view(at),
        _ => return null_view(at),
    };
    let desc = if buffer {
        D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            ..Default::default()
        }
    } else {
        null_uav_desc(dimension)
    };
    if let Some(backend_desc) = backend_uav(&desc) {
        host.create_uav(None, Some(&backend_desc), at);
    }
}

/// A null texture UAV of the title's view dimension (1D, 1D or 2D arrays,
/// 3D), 2D if it names none: a 2D null view where the shader writes a 3D
/// texture is a mismatch GPU-based validation reports (the world's wind
/// field, CS_CopyWindFieldBeforeUpdateWithSmooth, 2026-11-24).
fn null_uav_desc(dimension: Option<u32>) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let mut desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_UINT,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    match dimension.map(|d| D3D12_UAV_DIMENSION(d as i32)) {
        Some(D3D12_UAV_DIMENSION_TEXTURE1D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE1DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
            desc.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE2DARRAY) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
            desc.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV {
                ArraySize: 1,
                ..Default::default()
            };
        }
        Some(D3D12_UAV_DIMENSION_TEXTURE3D) => {
            desc.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
            desc.Anonymous.Texture3D = D3D12_TEX3D_UAV {
                WSize: u32::MAX,
                ..Default::default()
            };
        }
        _ => {}
    }
    desc
}

/// A buffer view that reads zeros (raw, as translated shaders mostly read
/// buffers).
fn null_buffer_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    host.create_raw_buffer_view(None, 0, 1, false, at);
}

/// A texture view that reads zeros with the dimension (and mip and array
/// counts) of the title's description `words`; 2D if it names none.
fn null_like(words: &[u32; 10], at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    const TEXTURES: std::ops::RangeInclusive<u32> = 2..=10;
    if !TEXTURES.contains(&words[1]) {
        return null_view(at);
    }
    let Some(host) = host() else { return };
    // One mip, one slice or cube, plane 0: fields a null view still checks.
    let mut w = [0u32; 10];
    w[1] = words[1];
    match words[1] {
        6 => {}
        7 => w[5] = 1,
        3 | 5 | 10 => (w[5], w[7]) = (1, 1),
        _ => w[5] = 1,
    }
    let mut desc = srv_desc(&w);
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    if let Some(backend_desc) = backend_srv(&desc) {
        host.create_srv(None, Some(&backend_desc), at);
    }
}

/// A view that reads zeros, for slots whose view the host cannot make.
/// shortcut: slots with no view at all (kind unknown) get this null 2D
/// view; null buffer views there did not stop the world's low-address
/// page faults (2026-11-24, run w10), so they are not the cause.
fn null_view(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    host.create_srv(
        None,
        Some(&SrvDesc {
            format: DXGI_FORMAT_R8G8B8A8_UNORM.0 as u32,
            shader_4_component_mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            view: SrvView::Texture2D {
                most_detailed_mip: 0,
                mip_levels: 1,
                plane_slice: 0,
                resource_min_lod_clamp: 0.0,
            },
        }),
        at,
    );
}

/// The most 32-bit elements a raw view holds ([`HostHeap::raw_view_at`]).
///
/// A root view is a raw view from its copy's first byte, and its shader adds
/// the root address's offset. D3D12 sizes buffer views up to 2^27 elements
/// (512 MiB raw). Under D3DMetal a shader reads zeros past a raw view's end
/// (its loads are bounds-checked), and reads raw views of up to 2 GiB right:
/// on an M5 Pro a 512 MiB view read 600 MiB, 1 GiB, 1.25 GiB and 1.5 GiB in
/// returns zeros, a 2 GiB one read 1.5 GiB in returns the bytes there. A
/// title buffer aliased zero-copy (`crate::alias`) is one host buffer of the
/// region's length, more than 512 MiB for a pool of the title's, so a root
/// view into it more than 512 MiB in read zeros. Under Wine a raw view holds
/// up to 2 GiB.
pub(crate) fn raw_view_most(long: bool) -> u64 {
    if long { (2 << 30) / 4 - 1 } else { 1 << 27 }
}

/// Whether raw views hold up to 2 GiB ([`raw_view_most`]): under Wine, unless
/// `TARPON_RAW_VIEWS_512MIB=1` keeps them at 2^27 elements, as before.
pub(crate) fn raw_views_long() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::under_wine() && !crate::switch::on("TARPON_RAW_VIEWS_512MIB"))
}

/// Records mode (`crate::records`, `TARPON_RECORDS=1`): what a host view
/// heap keeps for it (after lobomfz's xmem fork 37bb30f96, ported to our
/// route: the canonical slots lie in every view heap of ours past
/// `HEAP_VIEWS`, `tarpon_shader::emit::records_abi`).
pub(crate) struct RecordsPart {
    /// The canonical slots and their twins: a heap over this one's slots
    /// from `RECORDS_CANON` on, with its own holds and census, and the
    /// stride and mark tables' entries from `RECORDS_CANON` on.
    pub(crate) region: HostHeap,
    /// The title heap's memory wrapped in place (what the records view
    /// reads), held with what keeps it.
    _title: Option<(ID3D12Resource, crate::host::HostResidency)>,
    /// Records v2: the title heap's cells (what the cells view reads).
    _cells: Option<ID3D12Resource>,
}

/// Records mode: whether `view` is read through a canonical slot (a texture
/// view or a typed buffer view; raw, structured and constant buffer views
/// are read by address, the records ABI).
pub(crate) fn records_canonical(view: &View) -> bool {
    // Records v2: raw and structured buffer views too. Programs pick them
    // from the heap itself by data (mt433: 2,500 to 2,900 draws and
    // dispatches a frame read such buffers by address), and read a view
    // only at a slot: the canonical one the heap's cells name.
    match view {
        View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_) => false,
        _ => crate::records::v2() || records_canonical_always(view),
    }
}

/// [`records_canonical`] whatever the records' version: a texture view or a
/// typed buffer view. The others records v2 adds (raw and structured buffer
/// views) are mostly views of a frame: the title makes some 14,000 to
/// 18,000 new ones a frame (mt477), so their slots are given up as soon as
/// no title slot names them (`records::Canon`, its short-lived slots).
pub(crate) fn records_canonical_always(view: &View) -> bool {
    const BUFFER: u32 = 1;
    match view {
        View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_) => false,
        View::Placed(_, resource, _) if resource[0] == BUFFER => view_typed(view),
        View::Placed(..) => true,
        View::Shader(r, _) | View::Unordered(r, _, _) => {
            crate::resource::buffer_bytes(*r as crate::object::This).is_none() || view_typed(view)
        }
    }
}

/// Records mode: `view`'s word in the view-stride table (stride and integer
/// kind), as a row of the records' rows table carries it.
pub(crate) fn records_stride_word(view: &View) -> u32 {
    view_stride(view) | view_kind(view)
}

impl HostHeap {
    /// Records mode: makes this view heap's canonical slots (a heap over
    /// them, [`RecordsPart::region`]) and its reserved slots: the raw view
    /// over the title heap at `start` of `count` slots, read in place, and
    /// those over the records' rows and places (`tables`: buffer, bytes),
    /// and with records v2 the one over the title heap's cells (`cells`;
    /// a null view without).
    /// The region, or `None` where it cannot (a heap made without the room,
    /// title memory the host cannot read in place).
    pub(crate) fn attach_records(
        &self,
        start: u64,
        count: u32,
        tables: [Option<(&ID3D12Resource, u64)>; 2],
        cells: Option<(&ID3D12Resource, u64)>,
    ) -> Option<&HostHeap> {
        use tarpon_shader::emit::{
            RECORD_SLOTS, RECORDS_BASE, RECORDS_CANON, RECORDS_CELLS, RECORDS_HEAP_VIEWS,
            RECORDS_PLACES, RECORDS_ROWS, RECORDS_VIEW,
        };
        if let Some(made) = self.records.get() {
            return Some(&made.region);
        }
        // SAFETY: a live heap.
        let total = unsafe { self.heap.GetDesc() }.NumDescriptors;
        if self.sampler
            || self.tables < RECORDS_BASE
            || total < RECORDS_HEAP_VIEWS
            || self.count + self.dynamic > RECORDS_CANON
        {
            tracing::error!(
                count = self.count,
                total,
                "records: a view heap without room for canonical slots; its programs read null views"
            );
            return None;
        }
        let host = host()?;
        let made = self.records.get_or_init(|| {
            // The title heap's memory, in place: whole pages around it.
            let page = crate::watch::PAGE as u64;
            let bytes = u64::from(count) * 32;
            let first = start & !(page - 1);
            let end = (start + bytes).next_multiple_of(page);
            // Direct title memory (`crate::direct`): a heap in a span is
            // read through the span's buffer, as every reader of direct
            // memory reads it (the title's writes are in the heap tiles it
            // shows; a remap follows at the next submission). No second
            // host buffer over memory that is a GPU heap's already (#221),
            // and whatever lookups get there (`direct::refuses`): the
            // records view must be the title's own bytes.
            let span = (crate::direct::active()
                && crate::direct::covers(first as usize, (end - first) as usize))
            .then(|| crate::shadow::find_aliased_covering(first, end))
            .flatten()
            .filter(|s| s.is_aliased());
            let (title, at) = match span {
                Some(span) => (
                    Some((span.buffer.clone(), crate::host::HostResidency::default())),
                    span.offset(first),
                ),
                None => (
                    crate::host::open_existing_heap_buffer(&host.device, first as usize, (end - first) as usize)
                        .map(|t| (t.buffer, t.residency)),
                    0,
                ),
            };
            match &title {
                Some((buffer, _)) => {
                    self.reserved_raw(RECORDS_BASE + RECORDS_VIEW, Some(buffer), at + (start - first), bytes)
                }
                None => tracing::error!(
                    start = format_args!("{start:#x}"),
                    count,
                    "records: the title's view heap cannot be read in place; its records read as none"
                ),
            }
            for (k, table) in [RECORDS_ROWS, RECORDS_PLACES].into_iter().zip(tables) {
                let (buffer, bytes) = table.unzip();
                self.reserved_raw(RECORDS_BASE + k, buffer, 0, bytes.unwrap_or(0));
            }
            let (buffer, bytes) = cells.unzip();
            self.reserved_raw(RECORDS_BASE + RECORDS_CELLS, buffer, 0, bytes.unwrap_or(0));
            Box::new(RecordsPart {
                region: self.records_region(2 * RECORD_SLOTS),
                _title: title,
                _cells: buffer.cloned(),
            })
        });
        Some(&made.region)
    }

    /// The canonical slots' heap, if [`HostHeap::attach_records`] made it.
    pub(crate) fn records_region_made(&self) -> Option<&HostHeap> {
        self.records.get().map(|made| &made.region)
    }

    /// A reserved slot (past every canonical one): a raw view of `bytes` of
    /// `buffer` from byte `offset`, or a null raw view. Held by the caller.
    fn reserved_raw(&self, index: u32, buffer: Option<&ID3D12Resource>, offset: u64, bytes: u64) {
        let Some(host) = host() else { return };
        let dwords = (bytes / 4).clamp(1, raw_view_most(raw_views_long())) as u32;
        host.create_raw_buffer_view(buffer, offset / 4, dwords, false, self.cpu(index));
    }

    /// A heap over this one's `count` slots from `RECORDS_CANON` on, for
    /// the canonical slots and their twins: slot `i` of it is slot
    /// `RECORDS_CANON + i` of this one, with the tables' entries there.
    /// No dynamic slots, pairs or view addresses of its own.
    fn records_region(&self, count: u32) -> HostHeap {
        let base = tarpon_shader::emit::RECORDS_CANON as usize;
        let from = |table: &Option<(ID3D12Resource, usize)>, bytes: usize| {
            table
                .as_ref()
                .map(|(buffer, data)| (buffer.clone(), data + base * bytes))
        };
        let h = HostHeap {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            heap: self.heap.clone(),
            cpu: self.cpu + base * self.step as usize,
            step: self.step,
            count,
            dynamic: 0,
            sampler: false,
            made: SlotKeys::new(count),
            synced: (0..count).map(|_| AtomicU64::new(0)).collect(),
            made_nonzero: (0..(count as usize).div_ceil(64))
                .map(|_| AtomicU64::new(0))
                .collect(),
            block_forgot: (0..(count as usize).div_ceil(SYNC_BLOCK_SLOTS as usize))
                .map(|_| AtomicU64::new(0))
                .collect(),
            ready: (0..count).map(|_| AtomicU64::new(0)).collect(),
            staging: std::sync::OnceLock::new(),
            kept: Mutex::new(Holds::new(count as usize, evict_index())),
            kept_raw: RawHolds::new(count as usize),
            nulled_unordered: Mutex::new(Vec::new()),
            deferred: Mutex::new(Vec::new()),
            next: Mutex::new((0, Vec::new())),
            pairs: Mutex::new((count, Vec::new())),
            pairs_end: count,
            null_root_srv: None,
            strides: from(&self.strides, 4),
            marks: from(&self.marks, 8),
            addresses: std::sync::OnceLock::new(),
            miss_ring: std::sync::OnceLock::new(),
            miss_gen: std::sync::atomic::AtomicU64::new(0),
            miss_inflight: Mutex::new(Vec::new()),
            viewed: Default::default(),
            widened: Default::default(),
            uploads: Default::default(),
            held: Default::default(),
            tables: self.tables.saturating_sub(base as u32).min(count),
            records: std::sync::OnceLock::new(),
            address_data: self.address_data.clone(),
            address_base: base as u32,
        };
        crate::bindless::register(&h.viewed);
        h
    }

    /// Records mode: slot `index` made null and made from no record, as
    /// [`HostHeap::mirror`] leaves a slot whose record names no view: what it
    /// held let go, its census entry gone, and its stride and mark cleared.
    pub(crate) fn unmake(&self, index: u32) {
        if index >= self.count {
            return;
        }
        let slot = self.made.one(index);
        self.ready[index as usize].store(0, Ordering::Relaxed);
        self.synced[index as usize].store(0, Ordering::Relaxed);
        self.made.set(index, 0);
        self.set_made_nonzero(index, false);
        self.make_null(index);
        self.note_address(index, None);
        drop(slot);
        if crate::heap_worker::on() {
            self.uploads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(index);
        }
    }

    /// The record (`generation << 32 | index`) slot `index` was last made
    /// from, also where its view is left null until drawn; 0 for none.
    pub(crate) fn synced_key(&self, index: u32) -> u64 {
        self.synced
            .get(index as usize)
            .map_or(0, |key| key.load(Ordering::Acquire))
    }

    /// Records mode, `TARPON_SHOW_AFTER=1`: slot `to`, not made yet, shows
    /// the texture view slot `from` shows until its own is made. The view is
    /// made anew, never copied out of this heap: a shader-visible heap is no
    /// copy source in D3D12 (after lobomfz's xmem fork d9b983dc3 and
    /// 65a32a8b4). Whether it did.
    #[allow(dead_code)] // the records' draw path (R3)
    pub(crate) fn stand_in(&self, to: u32, from: u32) -> bool {
        if self.sampler || to >= self.count || from >= self.count || to == from {
            return false;
        }
        let shown = self.made.get(from).unwrap_or(0);
        if shown == 0 || self.made.get(to).unwrap_or(0) != 0 {
            return false;
        }
        let Some(old) = view_at(shown as u32, (shown >> 32) as u32) else {
            return false;
        };
        if !is_texture_view(&old) {
            return false;
        }
        self.make_at(to, &old);
        true
    }
}

#[cfg(test)]
mod recording_contention;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::tests::MIRROR_TESTS;

    /// An acceleration structure's view (dimension 11) names its
    /// structure's address in dwords 4-5; other views and a zero location
    /// name none (`TARPON_STRUCTURE_VIEWS`).
    #[test]
    fn a_structure_view_names_its_location() {
        let mut desc = [0u32; 10];
        desc[1] = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32;
        desc[4] = 0x5678_9a00;
        desc[5] = 0x12;
        assert_eq!(
            structure_location(&View::Shader(0, Some(desc))),
            Some(0x12_5678_9a00)
        );
        let mut zero = desc;
        zero[4] = 0;
        zero[5] = 0;
        assert_eq!(structure_location(&View::Shader(0, Some(zero))), None);
        let mut buffer = desc;
        buffer[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
        assert_eq!(structure_location(&View::Shader(0, Some(buffer))), None);
        assert_eq!(structure_location(&View::Shader(0, None)), None);
        assert_eq!(structure_location(&View::Unordered(0, 0, Some(desc))), None);
    }

    /// `TARPON_MIRROR_DEFER=1`: a copy into a made slot whose
    /// publication lock another thread holds is queued, in the order the
    /// title wrote them, and [`HostHeap::drain_deferred`] makes the queue
    /// once the lock is free.
    #[test]
    fn a_mirror_is_queued_while_the_slot_lock_is_busy() {
        let _serialized = MIRROR_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        crate::descriptor::TEST_MIRROR_DEFER.store(2, std::sync::atomic::Ordering::Release);
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU here
        };
        let heap = std::sync::Arc::new(heap);
        let [queued, drained] = crate::descriptor::DEFERRED_MIRRORS
            .each_ref()
            .map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed));
        let _ = (queued, drained);
        heap.made.set(0, 42);
        heap.made.set(1, 42);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder_heap = std::sync::Arc::clone(&heap);
        let holder = std::thread::spawn(move || {
            let first = holder_heap.made.one(0);
            ready_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            drop(first);
        });
        ready_rx.recv().unwrap();
        // A view index no test registers, so `view_at` is None and the
        // drain takes the null path (the global views table holds other
        // tests' views at their indices).
        let record = [VIEW_TAG, 100_000, 1];
        let handle = &raw const record as u64;
        assert!(heap.mirror(0, handle, false).is_none());
        assert!(heap.mirror(1, handle, false).is_none());
        assert_eq!(
            *heap.deferred.lock().unwrap_or_else(|e| e.into_inner()),
            [(0, handle), (1, handle)],
            "queued in order while the lock is busy"
        );
        assert!(
            crate::descriptor::DEFERRED_MIRRORS[0].load(std::sync::atomic::Ordering::Relaxed) >= 2
        );
        release_tx.send(()).unwrap();
        holder.join().unwrap();
        heap.drain_deferred();
        assert!(
            heap.deferred
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty(),
            "the queue is made at the drain"
        );
        assert!(
            crate::descriptor::DEFERRED_MIRRORS[1].load(std::sync::atomic::Ordering::Relaxed) >= 2
        );
        crate::descriptor::TEST_MIRROR_DEFER.store(0, std::sync::atomic::Ordering::Release);
    }

    /// With `TARPON_MIRROR_DEFER` off, a mirror waits for the slot's
    /// publication lock as before and queues nothing.
    #[test]
    fn a_mirror_waits_and_queues_nothing_with_the_switch_off() {
        let _serialized = MIRROR_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        crate::descriptor::TEST_MIRROR_DEFER.store(1, std::sync::atomic::Ordering::Release);
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU here
        };
        let heap = std::sync::Arc::new(heap);
        heap.made.set(0, 42);
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder_heap = std::sync::Arc::clone(&heap);
        let holder = std::thread::spawn(move || {
            let first = holder_heap.made.one(0);
            ready_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            drop(first);
        });
        ready_rx.recv().unwrap();
        // A third thread releases the holder: this thread is about to
        // block on the slot's lock, so it cannot release it itself.
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            release_tx.send(()).unwrap();
        });
        let record = [VIEW_TAG, 100_000, 1];
        let handle = &raw const record as u64;
        let started = std::time::Instant::now();
        assert!(heap.mirror(0, handle, false).is_none());
        let waited = started.elapsed();
        releaser.join().unwrap();
        holder.join().unwrap();
        assert!(
            waited >= std::time::Duration::from_millis(25),
            "waited for the lock as before: {waited:?}"
        );
        assert!(
            heap.deferred
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty(),
            "nothing queued with the switch off"
        );
        crate::descriptor::TEST_MIRROR_DEFER.store(0, std::sync::atomic::Ordering::Release);
    }

    #[test]
    fn raw_views_hold_2_gib_under_wine_and_512_mib_elsewhere() {
        assert_eq!(raw_view_most(false), 1 << 27);
        assert_eq!(raw_view_most(true) * 4, (2 << 30) - 4);
    }

    /// A raw view of a host buffer longer than 512 MiB, as a root view into
    /// a region aliased zero-copy is made, reads its words past 512 MiB under
    /// D3DMetal.
    #[test]
    fn a_raw_view_reads_past_512_mib() {
        use crate::backend::{HostGpu, HostMemory};
        use crate::compute::{Param, srv};
        if !crate::under_wine() {
            return;
        }
        let (Some(host), Some(heap)) = (host(), HostHeap::new(false, 2)) else {
            return;
        };
        const DEEP: usize = 600 << 20;
        let (buffer, data) = host.shared_buffer(1 << 30).expect("a 1 GiB buffer");
        // SAFETY: inside the 1 GiB mapping; no GPU use yet.
        unsafe { data.add(DEEP).cast::<u32>().write_volatile(0x600d_f00d) };
        heap.raw_view_at(0, Some(&buffer), 0, 1 << 30, false);
        const READ: &str = "ByteAddressBuffer t : register(t0);\n\
            RWByteAddressBuffer u : register(u0);\n\
            [numthreads(1, 1, 1)] void main() { u.Store(0, t.Load(600 << 20)); }\n";
        let (root, pso) = crate::compute::pipeline(
            READ,
            windows::core::s!("raw view past 512 MiB"),
            0,
            &[Param::Table(&[srv(0, 1)]), Param::Uav { register: 0 }],
        )
        .expect("a pipeline reading the view");
        let (out, out_data) = host.shared_buffer(1 << 16).expect("an output buffer");
        let list = host.new_list().expect("a list");
        // SAFETY: an open list; our heap, pipeline and buffers outlive the
        // waited submission.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(heap.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetComputeRootDescriptorTable(0, heap.gpu(0));
            list.list
                .SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            list.list.SetPipelineState(&pso);
            list.list.Dispatch(1, 1, 1);
        }
        list.keep(&buffer);
        list.keep(&out);
        list.close();
        host.execute(&[&list]);
        // SAFETY: the shader's word, read after its submission ran.
        let word = unsafe { out_data.cast::<u32>().read_volatile() };
        assert_eq!(word, 0x600d_f00d, "the view's word 600 MiB in");
    }

    thread_local! {
        /// Set in a test: heap syncs of its thread leave slots of foreign
        /// bytes as they are, as with `TARPON_STALE_LEFT=1`.
        pub(crate) static STALE_LEFT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        /// Set in a test: as `TARPON_STALE_LEFT_FORGET=1`.
        pub(crate) static STALE_LEFT_FORGET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// With `TARPON_STALE_LEFT=1` and `TARPON_STALE_LEFT_FORGET=1` a
    /// left slot (zeros or the title's own bytes written over our record)
    /// is made null by the first sync after its view's resource is
    /// released; without the second switch it keeps naming it (the FAULT4
    /// page faults). Both the fast and the legacy sync.
    #[test]
    fn left_slots_go_null_once_their_resource_is_released() {
        const SLOTS: u32 = 2_048;
        let srv_desc = [62u32, 1, 0x1688, 0, 0, 0, 256, 0, 0, 0];
        let write = |mem: &mut [u8], slot: usize, words: [u32; 3]| {
            for (k, w) in words.iter().enumerate() {
                mem[slot * 32 + 4 * k..slot * 32 + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
        };
        for (fast, forget_on) in [(false, false), (false, true), (true, false), (true, true)] {
            let Some(host) = HostHeap::new(false, SLOTS) else {
                break; // no host GPU here
            };
            let buffer = crate::resource::test_buffer(256);
            let (ptr, len) = crate::resource::buffer_bytes(buffer).expect("buffer bytes");
            crate::shadow::register(buffer as usize, ptr as u64, len);
            let mut record = [0u32; 3];
            crate::descriptor::create_srv(
                std::ptr::null(),
                buffer,
                &srv_desc,
                record.as_mut_ptr() as u64,
            );
            let mut mem = vec![0u8; SLOTS as usize * 32];
            write(&mut mem, 0, record);
            write(&mut mem, 1, record);
            let sync = |mem: &[u8]| {
                let start = mem.as_ptr() as u64;
                host.sync_slots_bytes_with(0..SLOTS, start, 32, start, mem, fast);
            };
            sync(&mem);
            assert!(host.made(0) && host.made(1), "fast {fast}: made");
            STALE_LEFT.with(|left| left.set(true));
            STALE_LEFT_FORGET.with(|f| f.set(forget_on));
            write(&mut mem, 0, [0, 0, 0]);
            write(&mut mem, 1, [0xdead_beef, 0x1234_5678, 7]);
            sync(&mem);
            assert!(host.made(0) && host.made(1), "fast {fast}: left");
            // The title releases the resource the left slots view.
            crate::descriptor::forget(buffer as usize);
            sync(&mem);
            assert_eq!(
                host.made(0),
                !forget_on,
                "fast {fast} forget {forget_on}: zeros slot"
            );
            assert_eq!(
                host.made(1),
                !forget_on,
                "fast {fast} forget {forget_on}: foreign slot"
            );
            STALE_LEFT.with(|left| left.set(false));
            STALE_LEFT_FORGET.with(|f| f.set(false));
            crate::object::release(buffer);
        }
    }

    /// With `TARPON_STALE_LEFT=1` a heap sync leaves a made slot the title
    /// wrote zeros or other bytes of its own to, and the record written back
    /// costs nothing; a draw reading the slot makes it null, and a record of
    /// ours naming no view is still made null by the sync. Off, the sync
    /// makes the slot null. Both the fast and the legacy sync.
    #[test]
    fn syncs_leave_slots_the_title_wrote_foreign_bytes_to() {
        const SLOTS: u32 = 2_048;
        let srv_desc = [62u32, 1, 0x1688, 0, 0, 0, 256, 0, 0, 0];
        let buffer = crate::resource::test_buffer(256);
        let (ptr, len) = crate::resource::buffer_bytes(buffer).expect("buffer bytes");
        crate::shadow::register(buffer as usize, ptr as u64, len);
        let mut record = [0u32; 3];
        let at = record.as_mut_ptr() as u64;
        crate::descriptor::create_srv(std::ptr::null(), buffer, &srv_desc, at);
        let write = |mem: &mut [u8], slot: usize, words: [u32; 3]| {
            for (k, w) in words.iter().enumerate() {
                mem[slot * 32 + 4 * k..slot * 32 + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
        };
        for fast in [false, true] {
            let Some(host) = HostHeap::new(false, SLOTS) else {
                break; // no host GPU here
            };
            let mut mem = vec![0u8; SLOTS as usize * 32];
            for slot in 0..4 {
                write(&mut mem, slot, record);
            }
            let sync = |mem: &[u8]| {
                let start = mem.as_ptr() as u64;
                host.sync_slots_bytes_with(0..SLOTS, start, 32, start, mem, fast);
            };
            sync(&mem);
            assert!(
                (0..4).all(|i| host.made(i)),
                "fast {fast}: made from the records"
            );
            STALE_LEFT.with(|left| left.set(true));
            write(&mut mem, 0, [0, 0, 0]);
            write(&mut mem, 1, [0xdead_beef, 0x1234_5678, 7]);
            write(&mut mem, 2, [VIEW_TAG, 0, 0]);
            sync(&mem);
            assert!(host.made(0), "fast {fast}: zeros are left");
            assert!(host.made(1), "fast {fast}: other bytes are left");
            assert!(
                !host.made(2),
                "fast {fast}: a record of ours naming no view is made null"
            );
            assert!(host.made(3), "fast {fast}: an unchanged record stays");
            // The record written back: the slot is still made from it.
            write(&mut mem, 0, record);
            sync(&mem);
            assert!(host.made(0), "fast {fast}: written back");
            // A draw reading a left slot makes it null.
            let handle = mem.as_ptr() as u64 + 32;
            assert!(host.mirror(1, handle, true).is_none());
            assert!(
                !host.made(1),
                "fast {fast}: a draw makes the left slot null"
            );
            STALE_LEFT.with(|left| left.set(false));
            write(&mut mem, 3, [0, 0, 0]);
            sync(&mem);
            assert!(!host.made(3), "fast {fast}: off, zeros are made null");
        }
        crate::object::release(buffer);
    }

    /// Typed buffer views of integer formats carry their kind in the
    /// view-stride table; float, normalized, raw and structured ones none.
    #[test]
    fn integer_typed_buffer_views_are_marked_in_the_stride_table() {
        use tarpon_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
        // Format, dimension (buffer), first element, count, stride, counter, flags.
        let uav = |format, stride, flags| {
            View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]))
        };
        assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
        assert_eq!(view_kind(&uav(7, 0, 0)), VIEW_INTEGER, "R32G32B32_UINT");
        assert_eq!(
            view_kind(&uav(8, 0, 0)),
            VIEW_INTEGER | VIEW_SIGNED,
            "R32G32B32_SINT"
        );
        assert_eq!(view_kind(&uav(57, 0, 0)), VIEW_INTEGER, "R16_UINT");
        assert_eq!(
            view_kind(&uav(59, 0, 0)),
            VIEW_INTEGER | VIEW_SIGNED,
            "R16_SINT"
        );
        assert_eq!(
            view_kind(&uav(64, 0, 0)),
            VIEW_INTEGER | VIEW_SIGNED,
            "R8_SINT"
        );
        assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
        assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
        assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
        assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
        // Format, dimension, mapping, first element, count, stride, flags.
        let srv = View::Shader(0, Some([62, 1, 5768, 0, 0, 0, 64, 0, 0, 0]));
        assert_eq!(view_kind(&srv), VIEW_INTEGER, "R8_UINT");
        assert_eq!(
            view_stride(&uav(12, 0, 0)) | view_kind(&uav(12, 0, 0)),
            8 | VIEW_INTEGER
        );
        assert_eq!(widened_format(6), Some(DXGI_FORMAT_R32G32B32A32_FLOAT));
        assert_eq!(widened_format(7), Some(DXGI_FORMAT_R32G32B32A32_UINT));
        assert_eq!(widened_format(8), Some(DXGI_FORMAT_R32G32B32A32_SINT));
        assert_eq!(widened_format(2), None);
        assert_eq!(widened_w(6), Some(0x3f80_0000));
        assert_eq!(widened_w(7), Some(1));
        assert_eq!(widened_w(8), Some(1));
        assert_eq!(widened_w(2), None);
    }

    /// Three-channel 32-bit SRVs are backed by a widened copy on hosts that
    /// read R32G32B32 as R32G32. The copy keeps 12-byte source elements,
    /// supplies w in the source format and follows later title writes.
    #[test]
    fn three_channel_srvs_use_a_widened_refreshed_copy() {
        // (Made raw with `TARPON_TYPED_AS_RAW`: no widened copy.)
        if !crate::under_wine() || tarpon_shader::emit::typed_as_raw() {
            return;
        }
        let Some(host) = host() else { return };
        let p = crate::watch::tests::pool(1);
        let len = 4 * 12;
        let first: [u32; 12] = [
            1000, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009,
        ];
        // SAFETY: 48 bytes of our pool page.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr().cast::<u8>(), p as *mut u8, len) };
        crate::shadow::register(p, p as u64, len as u64);
        let shadow = crate::shadow::find(p as u64, len as u64).expect("a host copy");
        shadow.update(p, len);

        // SAFETY: plain descriptor-heap creation.
        let heap: ID3D12DescriptorHeap = unsafe {
            host.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    ..Default::default()
                })
        }
        .expect("a descriptor heap");
        // SAFETY: a live heap.
        let at = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32G32B32_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    NumElements: 4,
                    ..Default::default()
                },
            },
        };
        let (resource, source) = buffer_srv(p as u64, len as u64, desc, at)
            .expect("a view")
            .expect("a kept view");
        let Some(HeldSource::Widened(widened, _)) = source else {
            panic!("a widened source");
        };
        // SAFETY: a live resource.
        let made = unsafe { resource.GetDesc() };
        assert_eq!(made.Width, 4 * 16);
        let float_one = 0x3f80_0000;
        let want = |w| {
            [
                1000, 2000, 3000, w, 1003, 2003, 3003, w, 1006, 2006, 3006, w, 1009, 2009, 3009, w,
            ]
        };
        assert_eq!(widened.read_host(16), want(float_one));

        // SAFETY: a live heap; each later slot is one descriptor stride on.
        let step = unsafe {
            host.device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        };
        let at_slot = |slot: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: at.ptr + slot * step as usize,
        };
        let (second_resource, second_source) = buffer_srv(p as u64, len as u64, desc, at_slot(1))
            .expect("a second view")
            .expect("a second kept view");
        let Some(HeldSource::Widened(second, _)) = second_source else {
            panic!("a second widened source");
        };
        assert!(
            std::sync::Arc::ptr_eq(&widened, &second),
            "one widened copy per range and w"
        );
        drop((second_resource, second));

        let uint_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32G32B32_UINT,
            ..desc
        };
        let (uint_resource, uint_source) = buffer_srv(p as u64, len as u64, uint_desc, at_slot(2))
            .expect("a uint view")
            .expect("a kept uint view");
        let Some(HeldSource::Widened(uint, _)) = uint_source else {
            panic!("a widened uint source");
        };
        let sint_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32G32B32_SINT,
            ..desc
        };
        let (sint_resource, sint_source) = buffer_srv(p as u64, len as u64, sint_desc, at_slot(3))
            .expect("a sint view")
            .expect("a kept sint view");
        let Some(HeldSource::Widened(sint, _)) = sint_source else {
            panic!("a widened sint source");
        };
        assert!(
            std::sync::Arc::ptr_eq(&uint, &sint),
            "integer formats share their widened copy"
        );
        assert!(
            !std::sync::Arc::ptr_eq(&widened, &uint),
            "float and integer w bits need distinct copies"
        );
        assert_eq!(uint.read_host(16), want(1));
        assert_eq!(sint.read_host(16), want(1));

        let changed = [0x1111_1111, 0x2222_2222, 0x3333_3333];
        // SAFETY: one 12-byte element of our pool page.
        unsafe {
            std::ptr::copy_nonoverlapping(changed.as_ptr().cast::<u8>(), (p + 12) as *mut u8, 12)
        };
        assert!(shadow.update(p, len) > 0, "the title write is copied");
        let changed_want = |w| {
            [
                1000,
                2000,
                3000,
                w,
                0x1111_1111,
                0x2222_2222,
                0x3333_3333,
                w,
                1006,
                2006,
                3006,
                w,
                1009,
                2009,
                3009,
                w,
            ]
        };
        assert_eq!(widened.read_host(16), changed_want(float_one));
        assert_eq!(uint.read_host(16), changed_want(1));
        assert_eq!(sint.read_host(16), changed_want(1));

        drop((
            resource,
            widened,
            uint_resource,
            uint,
            sint_resource,
            sint,
            heap,
            shadow,
        ));
        crate::shadow::unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A placed texture's view the title writes into a heap is left null
    /// and noted once: heap syncs (every submission) pass it by, a draw
    /// reading it through a table makes it.
    #[test]
    fn a_placed_texture_slot_left_null_is_made_once_a_draw_reads_it() {
        // Placed-texture slots stay null until read (`0`), as this test expects;
        // the default `keep` would make one at once when a host texture exists.
        let _placed = PlacedAtOnceGuard::set(PlacedAtOnce::Off);
        if host().is_none() {
            return; // no host GPU here
        }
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
        let host = title_heap.host().expect("a host view heap");
        for _ in 0..2 {
            assert!(host.mirror(0, title_heap.start, false).is_some());
            assert!(host.made(0), "the record is noted");
            assert!(!host.kept(0), "no host texture for it yet");
        }
        assert!(host.mirror(0, title_heap.start, true).is_some());
        assert!(host.kept(0), "made for the draw");
    }

    /// A slot viewing a texture given up (`crate::resource::evict`) holds it
    /// no more: heap syncs pass it by, a draw reading it through a table
    /// makes it again.
    #[test]
    fn a_slot_viewing_a_texture_given_up_is_made_again_when_read() {
        // Placed-texture slots stay null until read (`0`), as this test expects;
        // the default `keep` would make one at once when a host texture exists.
        let _placed = PlacedAtOnceGuard::set(PlacedAtOnce::Off);
        if host().is_none() {
            return; // no host GPU here
        }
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
        let host = title_heap.host().expect("a host view heap");
        assert!(host.mirror(0, title_heap.start, true).is_some());
        assert!(host.kept(0), "made for the draw");
        let texture = crate::resource::texture_at(address, &words).expect("its resource");
        assert!(crate::resource::give_up_now(texture));
        assert!(!host.kept(0), "the slot holds it no more");
        assert!(host.made(0), "its record stays noted");
        assert!(host.mirror(0, title_heap.start, false).is_some());
        assert!(!host.kept(0), "heap syncs pass it by");
        assert!(host.mirror(0, title_heap.start, true).is_some());
        assert!(host.kept(0), "made again for the draw");
        assert!(
            crate::resource::made_copy(texture).is_some(),
            "with a host texture again"
        );
    }

    std::thread_local! {
        /// Work to run while a view's texture is prepared on this thread,
        /// once (tests). Each test thread has its own: tests run at once,
        /// and every test's heap syncs and mirrors pass through `prepare`.
        /// One hook for the process ran a test's work on whichever thread
        /// prepared a view first (the bench's syncs, thousands a second),
        /// so the test went on without waiting for it.
        static WHILE_PREPARING: std::cell::RefCell<Option<crate::descriptor::tests::Work>> =
            const { std::cell::RefCell::new(None) };
    }

    /// Sets the work the next `prepare` on this thread runs.
    pub(super) fn when_preparing(work: impl FnOnce() + Send + 'static) {
        WHILE_PREPARING.set(Some(Box::new(work)));
    }

    /// Whether this thread's `prepare` ran the work set (or none was set).
    pub(super) fn prepared() -> bool {
        WHILE_PREPARING.with_borrow(Option::is_none)
    }

    pub(crate) fn while_preparing() {
        if let Some(work) = WHILE_PREPARING.take() {
            work();
        }
    }

    /// A resource's final release during preparation returns at once, and the
    /// resource stays alive for the make: the view's pin frees it when the
    /// caller drops the view.
    #[test]
    fn a_resource_released_while_its_view_is_prepared_outlives_the_make() {
        if host().is_none() {
            return; // no host GPU here
        }
        let resource = crate::resource::test_buffer(256);
        let mut record = [0u32; 12];
        let at = record.as_mut_ptr() as u64;
        // R8_UINT buffer SRV, all 256 elements.
        let desc = [62, 1, 0x1688, 0, 0, 256, 0, 0, 0, 0];
        crate::descriptor::create_srv(std::ptr::null(), resource, &desc, at);
        let Some(heap) = HostHeap::new(false, 1) else {
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(resource, 0x10)(
                resource,
            );
            return;
        };

        let address = resource as usize;
        let release =
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(resource, 0x10);
        when_preparing(move || {
            // The title's last reference goes while the view is being made.
            // The call must not wait for the make: this very thread is the
            // one making the view, so a wait would never end.
            let released = std::thread::spawn(move || release(address as crate::object::This));
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while !released.is_finished() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the title's release waited for the view's make"
                );
                std::thread::yield_now();
            }
            assert_eq!(released.join().unwrap(), 1, "the pin still holds it");
        });

        let view = heap.mirror(0, at, false).expect("the current view");
        assert!(prepared(), "the prepare ran");
        assert!(heap.made(0), "the view was made from the live resource");
        assert!(
            crate::descriptor::view(at).is_some(),
            "still current while the caller holds the view"
        );
        // The last pin's drop frees the resource and makes its views stale.
        drop(view);
        assert!(
            crate::descriptor::view(at).is_none(),
            "stale once it is freed"
        );
    }

    /// A record the title writes into a slot while another thread prepares
    /// the slot's old record is the one the slot ends up viewing.
    #[test]
    fn a_slot_rewritten_while_its_view_is_prepared_views_the_new_record() {
        // Placed-texture slots stay null until read (`0`), as this test expects;
        // the default `keep` would make one at once when a host texture exists.
        let _placed = PlacedAtOnceGuard::set(PlacedAtOnce::Off);
        if host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 1024, 1, 0, 0, 0, 0, 0];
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
        let s = 960u32;
        let at = title_heap.start + u64::from(s) * 32;
        let memory = vec![0u8; 1 << 17];
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let view_of = |address: u64| {
            let mut view = [0u32; 16];
            view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
            (view[10], view[11]) = (address as u32, (address >> 32) as u32);
            view
        };
        let (first, second) = (memory.as_ptr() as u64, memory.as_ptr() as u64 + (1 << 16));
        crate::descriptor::create_placed_srv(null, &words, &view_of(first), at);
        let host = title_heap.host().expect("a host view heap");
        let (done, waited) = std::sync::mpsc::channel();
        let second_view = view_of(second);
        when_preparing(move || {
            // The title writes the other record into the slot meanwhile.
            std::thread::spawn(move || {
                crate::descriptor::create_placed_srv(std::ptr::null(), &words, &second_view, at);
                done.send(()).unwrap();
            });
            assert!(
                waited
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .is_ok(),
                "the write waits"
            );
        });
        // A draw reads the slot: its first record is prepared.
        assert!(host.mirror(s, at, true).is_some());
        let second_texture = crate::resource::texture_at(second, &words).expect("its resource");
        let raw = windows::core::Interface::as_raw(
            &crate::resource::made_copy(second_texture)
                .expect("made")
                .texture,
        ) as usize;
        assert_eq!(
            host.textures_at(&[s]),
            [raw],
            "the slot views the record written last"
        );
    }

    /// What a view needs is made without the slot lock: another thread
    /// binding a view of the same heap meanwhile is not held up.
    #[test]
    fn views_bound_while_another_slot_gets_its_texture_do_not_wait() {
        // Placed-texture slots stay null until read (`0`), as this test expects;
        // the default `keep` would make one at once when a host texture exists.
        let _placed = PlacedAtOnceGuard::set(PlacedAtOnce::Off);
        if host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 1024, 1, 0, 0, 0, 0, 0];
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
        let (first, second) = (950u32, 951u32);
        let memory = vec![0u8; 1 << 17];
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let slot = |i: u32| title_heap.start + u64::from(i) * 32;
        for (i, at) in [(first, 0u64), (second, 1 << 16)] {
            let address = memory.as_ptr() as u64 + at;
            let mut view = [0u32; 16];
            view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
            (view[10], view[11]) = (address as u32, (address >> 32) as u32);
            crate::descriptor::create_placed_srv(null, &words, &view, slot(i));
        }
        let host = title_heap.host().expect("a host view heap");
        let heap_at = title_heap.start;
        let heap = heap as usize;
        let (done, waited) = std::sync::mpsc::channel();
        when_preparing(move || {
            std::thread::spawn(move || {
                let h = crate::descriptor::heap(heap as crate::object::This);
                h.host()
                    .unwrap()
                    .mirror(second, heap_at + u64::from(second) * 32, true);
                done.send(()).unwrap();
            });
            assert!(
                waited
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .is_ok(),
                "a view bound while another slot's texture is made waits"
            );
        });
        assert!(host.mirror(first, slot(first), true).is_some());
        assert!(prepared(), "the prepare ran");
        assert!(host.kept(first) && host.kept(second), "both made");
    }

    /// The textures of slots shaders read are made without the heaps' lock:
    /// a title thread writing a view meanwhile is not held up by the make.
    #[test]
    fn views_written_while_read_slots_get_their_textures_do_not_wait() {
        // The read slot stays null until read (`0`): with the default `keep`,
        // a host texture another test left at a reused address is made at once.
        let _guard = PlacedAtOnceGuard::set(PlacedAtOnce::Off);
        if host().is_none() {
            return; // no host GPU here
        }
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 1024, 1, 0, 0, 0, 0, 0];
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
        let (read, written) = (900u32, 901u32);
        // A 4x1 RGBA8 texture, linear, in memory of its own, and a 2D view.
        let memory = vec![0u8; 1 << 16];
        let address = memory.as_ptr() as u64;
        let words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let mut view = [0u32; 16];
        view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        (view[10], view[11]) = (address as u32, (address >> 32) as u32);
        let slot = |i: u32| title_heap.start + u64::from(i) * 32;
        crate::descriptor::create_placed_srv(null, &words, &view, slot(read));
        let host = title_heap.host().expect("a host view heap");
        assert!(!host.kept(read), "left null until read");
        let (done, waited) = std::sync::mpsc::channel();
        let at = slot(written);
        *crate::descriptor::tests::WHILE_MAKING.lock().unwrap() = Some((
            read,
            Box::new(move || {
                std::thread::spawn(move || {
                    crate::descriptor::create_placed_srv(std::ptr::null(), &words, &view, at);
                    done.send(()).unwrap();
                });
                assert!(
                    waited
                        .recv_timeout(std::time::Duration::from_secs(5))
                        .is_ok(),
                    "a view written while a read slot's texture is made waits"
                );
            }),
        ));
        crate::descriptor::make_read(&[read]);
        assert!(
            crate::descriptor::tests::WHILE_MAKING
                .lock()
                .unwrap()
                .is_none(),
            "the make ran"
        );
        assert!(host.kept(read), "made for the read");
    }

    /// A heap sync makes the slots whose records the title changed as bytes
    /// (a copy of another slot's record, a record cleared) and passes the
    /// others by.
    #[test]
    fn heap_syncs_make_the_slots_whose_records_changed() {
        if host().is_none() {
            return; // no host GPU here
        }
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
        let start = title_heap.start;
        // A view of no memory: a view of the test's own heap memory would get
        // a host copy whose 4 MiB window the guards may cover (the process
        // heap guarded read-only hung the suite).
        crate::descriptor::create_cbv(null, &[0, 0, 256, 0], start);
        let host = title_heap.host().expect("a host view heap");
        // SAFETY: slots 0 and 1 of the heap's memory, 32 bytes each.
        unsafe { std::ptr::copy_nonoverlapping(start as *const u8, (start + 32) as *mut u8, 32) };
        assert!(!host.made(1), "copied as bytes: not seen yet");
        host.sync_slots(0, 4, start, 32);
        assert!(host.made(0) && host.made(1) && !host.made(2));
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes((start + 32) as *mut u8, 0, 32) };
        host.sync_slots(0, 4, start, 32);
        assert!(
            host.made(0) && !host.made(1),
            "a cleared record leaves its slot"
        );
    }

    /// The world's 16-byte view of 0 elements removed the device.
    #[test]
    fn empty_and_overlong_buffer_views_are_refused() {
        assert!(within(64, 0, 4, 16));
        assert!(within(64, 3, 1, 16));
        assert!(!within(64, 0, 0, 16));
        assert!(!within(64, 3, 2, 16));
        assert!(!within(64, u64::MAX, 1, 16));
    }

    /// A null texture UAV keeps the title's dimension (3D for the world's
    /// wind field), and is 2D when the title names none.
    #[test]
    fn null_uavs_keep_the_titles_dimension() {
        let d = null_uav_desc(Some(8));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture3D.WSize }, u32::MAX);
        let d = null_uav_desc(Some(5));
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        assert_eq!(unsafe { d.Anonymous.Texture2DArray.ArraySize }, 1);
        let dimension = |d| null_uav_desc(d).ViewDimension;
        assert_eq!(dimension(Some(2)), D3D12_UAV_DIMENSION_TEXTURE1D);
        assert_eq!(dimension(Some(4)), D3D12_UAV_DIMENSION_TEXTURE2D);
        assert_eq!(dimension(None), D3D12_UAV_DIMENSION_TEXTURE2D);
        // Multisampled UAVs need a cap; they stay 2D.
        assert_eq!(dimension(Some(6)), D3D12_UAV_DIMENSION_TEXTURE2D);
    }

    /// `TARPON_KEEP_SHARED=1`: slots given a template's shared hold end
    /// holding what a clone each would have left (the same resource, the
    /// template's slice), and a clone is taken only where the slot did not
    /// hold the resource already.
    #[test]
    fn shared_template_holds_leave_the_slots_as_clones_would() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let buffer = || {
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: a plain committed buffer with an output slot here.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: 256,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        };
        let (a, b) = (buffer(), buffer());
        let raw = |r: &ID3D12Resource| windows::core::Interface::as_raw(r) as usize;
        let counts = || KEPT_SHARED.each_ref().map(|c| c.load(Ordering::Relaxed));
        let run = |shared: bool| {
            let heap = HostHeap::new(false, 16)?;
            let mut retired = Vec::new();
            heap.keep_batch(
                vec![
                    (1, Some((a.clone(), None))),
                    (2, Some((b.clone(), None))),
                    (3, Some((a.clone(), Some(HeldSource::Buffer)))),
                ],
                &mut retired,
            );
            let tpl_a: std::rc::Rc<Option<Kept>> = std::rc::Rc::new(Some(Some((a.clone(), None))));
            let tpl_none: std::rc::Rc<Option<Kept>> = std::rc::Rc::new(None);
            let val = |t: &std::rc::Rc<Option<Kept>>| {
                if shared {
                    KeptVal::Shared(t.clone())
                } else {
                    KeptVal::Own(t.as_ref().clone().flatten())
                }
            };
            let before = counts();
            heap.keep_batch_vals(
                vec![
                    (1, val(&tpl_a)),
                    (2, val(&tpl_a)),
                    (3, val(&tpl_a)),
                    (4, val(&tpl_a)),
                    (5, val(&tpl_none)),
                ],
                &mut retired,
            );
            let after = counts();
            let kept = heap.kept.lock().unwrap();
            let slots: Vec<Option<(usize, bool)>> = (1..6)
                .map(|i| {
                    kept.get(i)
                        .map(|(r, s)| (raw(r), matches!(s, Some(HeldSource::Buffer))))
                })
                .collect();
            Some((slots, [after[0] - before[0], after[1] - before[1]]))
        };
        let Some((own, own_counts)) = run(false) else {
            return;
        };
        let (shared, shared_counts) = run(true).expect("a heap");
        let held_a = Some((raw(&a), false));
        assert_eq!(own, [held_a, held_a, held_a, held_a, None], "clones");
        assert_eq!(shared, own, "shared holds end as clones would");
        assert_eq!(own_counts, [0, 0], "nothing shared");
        assert_eq!(
            shared_counts,
            [2, 2],
            "slots 1 and 3 held a already; 2 and 4 took a clone"
        );
    }

    /// A null 3D UAV made on the real device leaves it alive.
    /// `TARPON_EVICT_INDEX=1`: the eviction pass nulls the same slots with
    /// the index as when it looks at every slot, after slots were written
    /// one at a time and in batches, and moved to other resources.
    #[test]
    fn eviction_nulls_the_same_slots_with_the_index() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let buffer = || {
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: a plain committed buffer with an output slot here.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: 256,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        };
        let (a, b) = (buffer(), buffer());
        let raw = |r: &ID3D12Resource| windows::core::Interface::as_raw(r) as usize;
        let mut held = Vec::new();
        for indexed in [false, true] {
            TEST_EVICT_INDEX.with(|i| i.set(Some(indexed)));
            let heap = HostHeap::new(false, 16);
            TEST_EVICT_INDEX.with(|i| i.set(None));
            let Some(heap) = heap else {
                return;
            };
            assert_eq!(heap.kept.lock().unwrap().by.is_some(), indexed);
            heap.keep(1, Some((a.clone(), None)));
            heap.keep(2, Some((a.clone(), None)));
            heap.keep(3, Some((b.clone(), None)));
            heap.keep(2, Some((b.clone(), None))); // moved from a to b
            let mut retired = Vec::new();
            heap.keep_batch(
                vec![(5, Some((a.clone(), None))), (6, Some((a.clone(), None)))],
                &mut retired,
            );
            heap.keep_batch(vec![(6, None)], &mut retired); // a slot let go
            heap.keep(7, Some((a.clone(), None)));
            heap.evict(&std::collections::HashSet::from([raw(&a)]));
            let kept = heap.kept.lock().unwrap();
            let now: Vec<(u32, Option<usize>)> = (1..8)
                .map(|i| (i, kept.get(i as usize).map(|(r, _)| raw(r))))
                .collect();
            held.push(now);
        }
        let none = None;
        assert_eq!(
            held[0],
            [
                (1, none),
                (2, Some(raw(&b))),
                (3, Some(raw(&b))),
                (4, none),
                (5, none),
                (6, none),
                (7, none)
            ],
            "a's slots nulled, b's kept"
        );
        assert_eq!(held[1], held[0], "the same with the index");
    }

    #[test]
    fn evict_index_skips_buffer_and_dynamic_slots_while_evicting_textures() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let make_buf = || {
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain committed buffer for test handle identity.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: 256,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        };
        let (tex_like, buf_like) = (make_buf(), make_buf());
        let raw = |r: &ID3D12Resource| windows::core::Interface::as_raw(r) as usize;
        TEST_EVICT_INDEX.with(|i| i.set(Some(true)));
        let heap = HostHeap::new(false, 16);
        TEST_EVICT_INDEX.with(|i| i.set(None));
        let Some(heap) = heap else {
            return;
        };
        let mut retired = Vec::new();
        heap.keep_batch(
            vec![
                (1, Some((tex_like.clone(), None))),
                (2, Some((buf_like.clone(), Some(HeldSource::Buffer)))),
                (heap.count, Some((tex_like.clone(), None))),
            ],
            &mut retired,
        );
        {
            let kept = heap.kept.lock().unwrap();
            let by = kept.by.as_ref().expect("evict index enabled");
            assert_eq!(by.slots(raw(&tex_like)), [1]);
            assert!(
                by.slots(raw(&buf_like)).is_empty(),
                "shared buffer views must not populate SlotIndex"
            );
        }
        heap.evict(&std::collections::HashSet::from([
            raw(&tex_like),
            raw(&buf_like),
        ]));
        let kept = heap.kept.lock().unwrap();
        assert!(kept.get(1).is_none(), "evictable title slot is nulled");
        assert!(
            kept.get(2).is_some(),
            "buffer view slot is never evicted as a texture"
        );
        assert!(
            kept.get(heap.count as usize).is_some(),
            "dynamic slot is not evicted"
        );
    }

    #[test]
    fn mirror_synced_batch_coalesces_long_null_runs_across_staging_chunk_boundary() {
        const COUNT: u32 = STAGING_NULL_RUN * 2 + 22;
        let Some(heap) = HostHeap::new(false, COUNT + 16) else {
            return;
        };
        let ring = private_memory(65_536);
        let ring_at = ring.as_ptr() as u64;
        let _ = crate::shadow::find(ring_at, 65_536);
        let mut rec = [0u32; 8];
        let desc = [ring_at as u32, (ring_at >> 32) as u32, 256, 0];
        crate::descriptor::create_cbv(std::ptr::null(), &desc, rec.as_mut_ptr() as u64);
        let valid = [rec[0], rec[1], rec[2]];

        let mem = private_memory((COUNT as usize + 16) * 32);
        let start = mem.as_ptr() as u64;
        let write_rec = |mem: &mut [u8], i: u32, r: [u32; 3]| {
            for (k, w) in r.iter().enumerate() {
                mem[i as usize * 32 + 4 * k..i as usize * 32 + 4 * k + 4]
                    .copy_from_slice(&w.to_le_bytes());
            }
        };
        for i in 0..COUNT + 2 {
            write_rec(mem, i, valid);
        }
        let mut gathered = Vec::new();
        heap.sync_slots_bytes_gathered(0, COUNT + 2, start, 32, start, mem, &mut gathered);
        heap.make_gathered(&mut gathered, start, 32);
        for i in 0..COUNT + 2 {
            assert!(heap.made(i), "slot {i} should be populated");
        }

        // Overwrite a contiguous run spanning > 2 * STAGING_NULL_RUN slots with
        // foreign bytes while keeping bookend slots valid.
        for i in 1..=COUNT {
            write_rec(mem, i, [0xDEAD_BEEF, i, 1]);
        }
        heap.sync_slots_bytes_gathered(0, COUNT + 2, start, 32, start, mem, &mut gathered);
        assert_eq!(gathered.len(), COUNT as usize);
        heap.make_gathered(&mut gathered, start, 32);

        assert!(heap.made(0), "leading bookend stays valid");
        assert!(heap.made(COUNT + 1), "trailing bookend stays valid");
        for i in 1..=COUNT {
            assert!(!heap.made(i), "slot {i} must be cleared");
            assert!(!heap.kept(i), "slot {i} must release its held resource");
            assert_eq!(
                heap.viewed.range_at(i),
                None,
                "slot {i} must clear bindless"
            );
        }
    }

    /// The view cache's tests take turns: its counters are process-wide.
    static VIEW_CACHE_TESTS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// `TARPON_VIEW_CACHE` on for this thread while held.
    struct ViewCacheOn;
    impl ViewCacheOn {
        fn new(slots: u32) -> Self {
            view_cache::set_test_slots(Some(slots));
            ViewCacheOn
        }
    }
    impl Drop for ViewCacheOn {
        fn drop(&mut self) {
            view_cache::set_test_slots(None);
        }
    }

    fn view_cache_stat(i: usize) -> u64 {
        view_cache::STATS[i].load(Ordering::Relaxed)
    }

    /// A constant buffer view record over `len` bytes at `at`.
    fn cbv_record(at: u64, len: u32) -> [u32; 3] {
        let mut rec = [0u32; 8];
        let desc = [at as u32, (at >> 32) as u32, len, 0];
        crate::descriptor::create_cbv(std::ptr::null(), &desc, rec.as_mut_ptr() as u64);
        [rec[0], rec[1], rec[2]]
    }

    fn write_record(mem: &mut [u8], i: u32, r: [u32; 3]) {
        for (k, w) in r.iter().enumerate() {
            mem[i as usize * 32 + 4 * k..i as usize * 32 + 4 * k + 4]
                .copy_from_slice(&w.to_le_bytes());
        }
    }

    /// Syncs slots `0..count` of `heap` from `mem` and makes what is stale.
    fn sync_all(heap: &HostHeap, mem: &[u8], count: u32) {
        let start = mem.as_ptr() as u64;
        let mut gathered = Vec::new();
        heap.sync_slots_bytes_gathered(0, count, start, 32, start, mem, &mut gathered);
        heap.make_gathered(&mut gathered, start, 32);
    }

    /// A record made by one sync is copied from the view cache by a later
    /// sync that finds it in another slot, and that slot holds what a
    /// fresh make holds (the same host buffer). Retried a few times: other
    /// tests move the shadow epoch, which (rightly) makes a miss.
    #[test]
    fn the_view_cache_copies_a_record_an_earlier_sync_made() {
        let _turn = VIEW_CACHE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _on = ViewCacheOn::new(64);
        let Some(heap) = HostHeap::new(false, 16) else {
            return;
        };
        if view_cache::Cache::of(false).is_none() {
            return; // no host GPU
        }
        let ring = private_memory(65_536);
        let ring_at = ring.as_ptr() as u64;
        let _ = crate::shadow::find(ring_at, 65_536);
        let r = cbv_record(ring_at, 256);
        let mem = private_memory(16 * 32);
        let mut hit = false;
        for i in 0..8u32 {
            write_record(mem, 2 * i, r);
            sync_all(&heap, mem, 16);
            assert!(heap.made(2 * i), "slot {}", 2 * i);
            let hits = view_cache_stat(view_cache::HITS);
            write_record(mem, 2 * i + 1, r);
            sync_all(&heap, mem, 16);
            assert!(heap.made(2 * i + 1), "slot {}", 2 * i + 1);
            assert_eq!(
                heap.kept_raw.get(2 * i as usize + 1),
                heap.kept_raw.get(2 * i as usize),
                "the cached copy holds what a fresh make holds"
            );
            if view_cache_stat(view_cache::HITS) > hits {
                hit = true;
                break;
            }
        }
        assert!(
            hit,
            "a record made by an earlier sync is copied from the cache"
        );
    }

    /// Once the shadow topology moves (a new loose window here), a kept
    /// buffer view is stale: the next sync makes the slot afresh.
    #[test]
    fn the_view_cache_misses_once_buffer_memory_moved() {
        let _turn = VIEW_CACHE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _on = ViewCacheOn::new(64);
        let Some(heap) = HostHeap::new(false, 8) else {
            return;
        };
        if view_cache::Cache::of(false).is_none() {
            return;
        }
        let ring = private_memory(65_536);
        let ring_at = ring.as_ptr() as u64;
        let _ = crate::shadow::find(ring_at, 65_536);
        let r = cbv_record(ring_at, 512);
        let mem = private_memory(8 * 32);
        write_record(mem, 0, r);
        sync_all(&heap, mem, 8);
        assert!(heap.made(0));
        // Another window of title memory: the epoch moves.
        let other = private_memory(65_536);
        let _ = crate::shadow::find(other.as_ptr() as u64, 64);
        let stale = view_cache_stat(view_cache::STALE);
        let hits = view_cache_stat(view_cache::HITS);
        write_record(mem, 1, r);
        sync_all(&heap, mem, 8);
        assert!(heap.made(1));
        assert_eq!(
            heap.kept_raw.get(1),
            heap.kept_raw.get(0),
            "made afresh, the same buffer"
        );
        assert!(
            view_cache_stat(view_cache::STALE) > stale,
            "a stale stamp is a miss"
        );
        assert_eq!(view_cache_stat(view_cache::HITS), hits, "and no hit");
    }

    /// `TARPON_VIEW_CACHE_REVALIDATE` on or off for this thread while held.
    struct Revalidate;
    impl Revalidate {
        fn new(on: bool) -> Self {
            view_cache::set_test_revalidate(Some(on));
            Revalidate
        }
    }
    impl Drop for Revalidate {
        fn drop(&mut self) {
            view_cache::set_test_revalidate(None);
        }
    }

    /// A registered test buffer, a heap of `slots`, and the record of a
    /// constant buffer view of 64 bytes at `offset` in it. Quick syncs of
    /// slots keep their descriptors in the cache.
    struct Rig {
        heap: HostHeap,
        resource: crate::object::This,
        start: u64,
        record: [u32; 3],
        mem: &'static mut [u8],
    }

    impl Rig {
        fn new(slots: u32) -> Option<Rig> {
            let heap = HostHeap::new(false, slots)?;
            view_cache::Cache::of(false)?;
            let resource = crate::resource::test_buffer(4096);
            let (start, len) = crate::resource::buffer_bytes(resource)?;
            let start = start as u64;
            crate::shadow::register(resource as usize, start, len);
            // Warm: the first lookup of a registered buffer makes its
            // shadow, which moves the epoch (and keeps nothing).
            let _ = crate::shadow::find(start + 256, 64)?;
            let record = cbv_record(start + 256, 64);
            let mem = private_memory(slots as usize * 32);
            Some(Rig {
                heap,
                resource,
                start,
                record,
                mem,
            })
        }

        /// Writes the record into `slot` and syncs all slots, quick.
        fn sync(&mut self, slot: u32) {
            write_record(self.mem, slot, self.record);
            let at = self.mem.as_ptr() as u64;
            self.heap.sync_slots_bytes_mode(
                0..self.heap.count,
                at,
                32,
                (at, &*self.mem),
                true,
                true,
                None,
            );
            assert!(self.heap.made(slot), "slot {slot}");
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            crate::shadow::unregister(self.resource as usize, self.start);
            crate::object::release_ref(self.resource);
        }
    }

    /// An epoch that moves for a buffer elsewhere leaves a kept buffer view
    /// exact: it is resolved again, found on the same shadow, and copied.
    #[test]
    fn revalidation_keeps_a_buffer_view_when_unrelated_memory_registers() {
        let _turn = VIEW_CACHE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _on = ViewCacheOn::new(64);
        let _re = Revalidate::new(true);
        if !crate::needs_metal("a kept view revalidated: not revalidated on the software adapter") {
            return;
        }
        let Some(mut rig) = Rig::new(8) else { return };
        rig.sync(0);
        let other = crate::resource::test_buffer(4096);
        let (other_at, other_len) = crate::resource::buffer_bytes(other).expect("bytes");
        crate::shadow::register(other as usize, other_at as u64, other_len);
        let (kept, hits, stale) = (
            view_cache_stat(view_cache::REVALIDATED),
            view_cache_stat(view_cache::HITS),
            view_cache_stat(view_cache::STALE),
        );
        rig.sync(1);
        assert_eq!(rig.heap.kept_raw.get(1), rig.heap.kept_raw.get(0));
        assert_eq!(
            rig.heap.viewed.range_at(1),
            rig.heap.viewed.range_at(0),
            "the same shadow range"
        );
        assert!(
            view_cache_stat(view_cache::REVALIDATED) > kept,
            "revalidated"
        );
        assert!(view_cache_stat(view_cache::HITS) > hits, "and copied");
        assert_eq!(view_cache_stat(view_cache::STALE), stale, "not a miss");
        crate::shadow::unregister(other as usize, other_at as u64);
        crate::object::release_ref(other);
    }

    /// With revalidation off the same epoch move is a miss, as before.
    #[test]
    fn without_revalidation_an_epoch_move_is_a_miss() {
        let _turn = VIEW_CACHE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _on = ViewCacheOn::new(64);
        let _re = Revalidate::new(false);
        let Some(mut rig) = Rig::new(8) else { return };
        rig.sync(0);
        let other = crate::resource::test_buffer(4096);
        let (other_at, other_len) = crate::resource::buffer_bytes(other).expect("bytes");
        crate::shadow::register(other as usize, other_at as u64, other_len);
        let (kept, stale) = (
            view_cache_stat(view_cache::REVALIDATED),
            view_cache_stat(view_cache::STALE),
        );
        rig.sync(1);
        assert_eq!(view_cache_stat(view_cache::REVALIDATED), kept);
        assert!(
            view_cache_stat(view_cache::STALE) > stale,
            "stats {:?}",
            view_cache::STATS
                .each_ref()
                .map(|c| c.load(Ordering::Relaxed))
        );
        crate::shadow::unregister(other as usize, other_at as u64);
        crate::object::release_ref(other);
    }

    /// A buffer registered inside the view's range (an inner window) changes
    /// what the view resolves to: not kept, made afresh on the inner shadow.
    #[test]
    fn revalidation_drops_a_view_whose_range_resolves_elsewhere() {
        let _turn = VIEW_CACHE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _on = ViewCacheOn::new(64);
        let _re = Revalidate::new(true);
        if !crate::needs_metal("a view made afresh on a second host buffer of the heap") {
            return;
        }
        let Some(mut rig) = Rig::new(8) else { return };
        rig.sync(0);
        let outer = rig.heap.viewed.range_at(0);
        let address = rig.start + 256;
        crate::shadow::register(address as usize, address, 256);
        let inner = crate::shadow::find(address, 64).expect("inner shadow");
        let (kept, stale) = (
            view_cache_stat(view_cache::REVALIDATED),
            view_cache_stat(view_cache::STALE),
        );
        rig.sync(1);
        assert_eq!(
            view_cache_stat(view_cache::REVALIDATED),
            kept,
            "not the same"
        );
        assert!(view_cache_stat(view_cache::STALE) > stale);
        let now = rig.heap.viewed.range_at(1);
        assert_ne!(now, outer);
        assert_eq!(
            now.map(|n| n.0),
            Some(std::sync::Arc::as_ptr(&inner) as usize)
        );
        crate::shadow::unregister(address as usize, address);
    }

    /// The buffer released and another registered at the same address (a
    /// different identity): the kept view is not copied; the slot views the
    /// new one.
    #[test]
    fn revalidation_drops_a_view_whose_buffer_was_released_and_registered_again() {
        let _turn = VIEW_CACHE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let _on = ViewCacheOn::new(64);
        let _re = Revalidate::new(true);
        if !crate::needs_metal("a view made afresh on a second host buffer of the heap") {
            return;
        }
        let Some(mut rig) = Rig::new(8) else { return };
        rig.sync(0);
        let old = rig.heap.viewed.range_at(0);
        crate::shadow::unregister(rig.resource as usize, rig.start);
        let again = crate::resource::test_buffer(4096);
        // The same address range, another resource: a new identity.
        crate::shadow::register(again as usize, rig.start, 4096);
        let (kept, stale) = (
            view_cache_stat(view_cache::REVALIDATED),
            view_cache_stat(view_cache::STALE),
        );
        rig.sync(1);
        assert_eq!(view_cache_stat(view_cache::REVALIDATED), kept);
        assert!(
            view_cache_stat(view_cache::STALE) > stale,
            "stats {:?}",
            view_cache::STATS
                .each_ref()
                .map(|c| c.load(Ordering::Relaxed))
        );
        let now = rig.heap.viewed.range_at(1);
        let found = crate::shadow::find(rig.start + 256, 64).expect("new shadow");
        assert_eq!(
            now.map(|n| n.0),
            Some(std::sync::Arc::as_ptr(&found) as usize)
        );
        assert_ne!(now.map(|n| n.0), old.map(|o| o.0), "another shadow");
        crate::shadow::unregister(again as usize, rig.start);
        crate::object::release_ref(again);
        crate::shadow::register(rig.resource as usize, rig.start, 4096);
    }

    /// With the second chance (`TARPON_VIEW_CACHE_EVICT=clock`) a key that
    /// was copied since it was kept outlives an older one never copied.
    #[test]
    fn the_view_cache_gives_a_copied_key_a_second_chance() {
        let _turn = VIEW_CACHE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = host() else {
            return;
        };
        let Some(cache) = view_cache::Cache::new(false, 2) else {
            return;
        };
        let Some(staging) = StagingHeap::new(
            false,
            host.descriptor_increment(DescriptorHeapKind::Resource),
        ) else {
            return;
        };
        let view = View::Sampler([0; 13]);
        let samplers = view_cache::Stamp::None;
        let keep = |key: u64| {
            cache.keep(
                key,
                &view,
                &samplers,
                staging.cpu(0),
                None,
                None,
                key as u32 * 10,
                false,
                None,
            );
        };
        for clock in [false, true] {
            view_cache::set_test_clock(Some(clock));
            keep(1);
            keep(2);
            // Key 1 is copied; key 3 needs a slot.
            assert!(cache.take(1, &view, staging.cpu(1)).is_some());
            keep(3);
            let survives = cache.take(1, &view, staging.cpu(1)).is_some();
            let second = cache.take(2, &view, staging.cpu(1)).is_some();
            if clock {
                assert!(survives, "copied since kept: a second chance");
                assert!(!second, "never copied: gone");
            } else {
                assert!(!survives, "oldest first, copied or not");
                assert!(second);
            }
            // Empty for the other order.
            for key in [1, 2, 3] {
                cache.drop_key(key);
            }
        }
        view_cache::set_test_clock(None);
    }

    /// A full cache lets its oldest go: each key copies back what was kept
    /// for it, an evicted one is absent.
    #[test]
    fn the_view_cache_evicts_its_oldest_and_keeps_keys_apart() {
        let _turn = VIEW_CACHE_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = host() else {
            return;
        };
        let Some(cache) = view_cache::Cache::new(false, 2) else {
            return;
        };
        let Some(staging) = StagingHeap::new(
            false,
            host.descriptor_increment(DescriptorHeapKind::Resource),
        ) else {
            return;
        };
        let view = View::Sampler([0; 13]);
        let samplers = view_cache::Stamp::None;
        // Three keys, told apart by their stride; samplers stamp nothing.
        for (key, stride) in [(1u64, 10u32), (2, 20), (3, 30)] {
            cache.keep(
                key,
                &view,
                &samplers,
                staging.cpu(0),
                None,
                None,
                stride,
                false,
                None,
            );
        }
        assert_eq!(cache.len(), 2);
        assert!(
            cache.take(1, &view, staging.cpu(1)).is_none(),
            "the oldest went"
        );
        assert_eq!(
            cache.take(2, &view, staging.cpu(1)).map(|h| h.stride),
            Some(20)
        );
        assert_eq!(
            cache.take(3, &view, staging.cpu(1)).map(|h| h.stride),
            Some(30)
        );
        // Kept again under a key: the new one counts.
        cache.keep(
            3,
            &view,
            &samplers,
            staging.cpu(0),
            None,
            None,
            31,
            true,
            None,
        );
        let hit = cache.take(3, &view, staging.cpu(1)).expect("kept");
        assert_eq!((hit.stride, hit.is_tex), (31, true));
        assert_eq!(cache.len(), 2);
        // A frame on, keys whose view is not current (generation 0 here: a
        // released view) are dropped.
        cache.sweep_now();
        assert_eq!(cache.len(), 0, "released keys go once a frame");
        assert!(cache.take(3, &view, staging.cpu(1)).is_none());
    }

    #[test]
    fn null_3d_uav_is_accepted_by_the_device() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let view = View::Unordered(0, 0, Some([28, 8, 0, 0, 0, 0, 0, 0, 0, 0]));
        null_for(&view, heap.cpu(0));
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// A table made afresh lies in dynamic slots, and a shader reading a
    /// view's address (e.g. the BVH builder's base) indexes the view
    /// addresses there: they have an entry for each dynamic slot, entered
    /// whenever the slot is made (a view, null, or a raw view of ours).
    /// Giving a slot back leaves its entry: every table made afresh makes
    /// all its slots. (Hosts whose view heaps are smaller than the title's,
    /// NVIDIA, make such tables; the shader read past the buffer.)
    ///
    /// Any heap size the host takes will do: a title heap of 4 slots leaves
    /// dynamic slots past it either way ([`DYNAMIC`] or [`MIN_DYNAMIC`]).
    #[test]
    fn view_addresses_cover_tables_made_afresh() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let end = heap.count() + heap.dynamic;
        assert!(heap.view_addresses().is_some());
        let first = heap.dynamic(2).unwrap();
        assert!(first >= heap.count() && first + 1 < end);
        // A buffer the title placed at 0xd_6013_e000: 16 elements of 4 bytes.
        let address = 0xd_6013_e000u64;
        let mut resource = [0u32; 14];
        (resource[0], resource[4]) = (1, 64);
        let mut desc = [0u32; 16];
        (desc[1], desc[2], desc[6], desc[7]) = (1, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 16, 4);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        let view = View::Placed(false, resource, desc);
        assert_eq!(buffer_range(&view), Some((address, 64)));
        assert_eq!(heap.address_at(first), Some(0), "not made yet");
        heap.make_at(first, &view);
        assert_eq!(heap.address_at(first), Some(address));
        assert_eq!(heap.address_at(first + 1), Some(0), "not made yet");
        // The last dynamic slot has its entry too.
        heap.make_at(end - 1, &view);
        assert_eq!(heap.address_at(end - 1), Some(address));
        // A slot given back keeps its entry until it is made again; made
        // null, it has its entry cleared.
        heap.release(heap.id(), first, 2);
        assert_eq!(
            heap.address_at(first),
            Some(address),
            "given back, not made"
        );
        heap.make_null(first);
        assert_eq!(heap.address_at(first), Some(0));
        assert_eq!(heap.address_at(end - 1), Some(address), "still made");
        // Raw views of ours (root views, host copies' view pairs) in dynamic
        // slots clear what an earlier table entered there.
        heap.make_at(first, &view);
        heap.raw_view_at(first, None, 0, 0, false);
        assert_eq!(heap.address_at(first), Some(0), "a root view");
        heap.make_at(first, &view);
        heap.make_at(first + 1, &view);
        heap.raw_pair_at(first, None, 0, 0);
        assert_eq!(heap.address_at(first), Some(0), "a view pair");
        assert_eq!(heap.address_at(first + 1), Some(0), "a view pair");
        // Slots past the dynamic ones (host copies' view pairs) have no
        // entry, and nothing is written past the last: a mark there (the
        // buffer's allocation reaches past it) stays.
        assert_eq!(heap.address_at(end), None);
        let host = host().unwrap();
        let (buffer, data, _) = heap.addresses.get().unwrap().as_ref().unwrap();
        // SAFETY: plain queries of a live buffer.
        let (desc, size) = unsafe {
            let desc = buffer.GetDesc();
            let info = host.device.GetResourceAllocationInfo(0, &[desc]);
            (desc, info.SizeInBytes)
        };
        assert_eq!(desc.Width, 16 * (u64::from(end) + 1));
        assert!(size >= desc.Width + 8, "room for the mark");
        let past = (data + 16 * end as usize) as *mut u64;
        let mark = 0x5a5a_5a5a_5a5a_5a5a;
        // SAFETY: mapped memory of the buffer's allocation (checked).
        unsafe { past.write_unaligned(mark) };
        heap.note_address(end, Some(&view));
        // SAFETY: as above.
        assert_eq!(unsafe { past.read_unaligned() }, mark);
        // SAFETY: a plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// Dynamic slots stay taken until given back, and runs do not wrap.
    #[test]
    fn dynamic_slots_are_held_until_released() {
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        // Every index a translated shader can reach exists (clamped below
        // `HEAP_VIEWS`, `HEAP_SAMPLERS`).
        // SAFETY: plain queries of live heaps.
        unsafe {
            assert!(heap.heap.GetDesc().NumDescriptors >= tarpon_shader::emit::HEAP_VIEWS);
            let samplers = HostHeap::new(true, 128).unwrap();
            assert!(samplers.heap.GetDesc().NumDescriptors >= tarpon_shader::emit::HEAP_SAMPLERS);
        }
        // A slot that stops viewing a resource leaves it alive until the GPU
        // work in flight has run (a read of a freed host texture otherwise).
        // SAFETY: a plain committed buffer; one reference taken and given back.
        unsafe {
            let host = host().unwrap();
            let mut buffer: Option<ID3D12Resource> = None;
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .unwrap();
            let buffer = buffer.unwrap();
            let references = |b: &ID3D12Resource| {
                let raw = windows::core::Interface::as_raw(b);
                let unknown = &*(raw as *const *const windows::core::IUnknown_Vtbl);
                ((**unknown).AddRef)(raw);
                ((**unknown).Release)(raw)
            };
            let slot = heap.count + 2;
            heap.raw_view_at(slot, Some(&buffer), 0, 256, false);
            assert_eq!(references(&buffer), 2, "ours and the slot's");
            heap.make_null(slot);
            assert!(references(&buffer) >= 2, "the slot's, retired");
            crate::host::release_retired();
            // Released on a thread of its own.
            let since = std::time::Instant::now();
            while references(&buffer) > 1 && since.elapsed() < std::time::Duration::from_secs(5) {
                std::thread::yield_now();
            }
            assert_eq!(references(&buffer), 1, "ours");
        }
        let a = heap.dynamic(heap.dynamic - 100).unwrap();
        let b = heap.dynamic(60).unwrap();
        assert_eq!((a, b), (4, 4 + heap.dynamic - 100));
        // 40 left at the end: 50 do not fit until something is given back.
        assert_eq!(heap.dynamic(50), None);
        heap.release(heap.id(), a, 50);
        assert_eq!(heap.dynamic(50), Some(4));
        assert_eq!(heap.dynamic(40), Some(4 + heap.dynamic - 40));
    }

    #[test]
    fn free_runs_are_found_across_words() {
        // Slots 0-69, 100-109 and 201-255 taken: free runs 70-99, 110-200
        // and 256-300 (the last one past a word's end, `to` at 301).
        let mut taken = vec![0u64; 5];
        set_taken(&mut taken, 0, 70, true);
        set_taken(&mut taken, 100, 110, true);
        set_taken(&mut taken, 201, 256, true);
        assert_eq!(free_run(&taken, 0, 301, 30), Some(70));
        assert_eq!(free_run(&taken, 0, 301, 31), Some(110));
        assert_eq!(free_run(&taken, 0, 301, 91), Some(110));
        assert_eq!(free_run(&taken, 0, 301, 92), None);
        assert_eq!(free_run(&taken, 0, 200, 91), None, "a run ends before `to`");
        assert_eq!(free_run(&taken, 0, 201, 91), Some(110));
        assert_eq!(free_run(&taken, 120, 301, 81), Some(120));
        assert_eq!(free_run(&taken, 120, 301, 82), None);
        // Every other slot taken: no two clear in a row.
        let alternate = [0x5555_5555_5555_5555u64; 2];
        assert_eq!(free_run(&alternate, 0, 128, 2), None);
        assert_eq!(free_run(&alternate, 0, 128, 1), Some(1));
        assert_eq!(free_run(&alternate, 3, 128, 1), Some(3));
        // A word's last (or first) slot taken ends the run there.
        assert_eq!(free_run(&[1 << 63, 0], 0, 128, 63), Some(0));
        assert_eq!(free_run(&[1 << 63, 0], 0, 128, 64), Some(64));
        assert_eq!(free_run(&[0, 1], 0, 128, 64), Some(0));
        assert_eq!(free_run(&[0, 1], 0, 128, 65), None);
        // Runs longer than a word, from a clear word on.
        assert_eq!(free_run(&[0u64; 2], 10, 128, 118), Some(10));
        assert_eq!(free_run(&[0u64; 2], 10, 128, 119), None);
        assert_eq!(free_run(&[0u64; 2], 10, 128, 100), Some(10));
        // 128-191 is a whole free word between taken ones.
        set_taken(&mut taken, 128, 192, true);
        assert_eq!(free_run(&taken, 0, 301, 45), Some(256));
        assert_eq!(free_run(&taken, 0, 301, 46), None);
        assert_eq!(free_run(&taken, 100, 301, 20), Some(256));
        set_taken(&mut taken, 128, 192, false);
        assert_eq!(free_run(&taken, 128, 301, 64), Some(128));
        set_taken(&mut taken, 128, 192, true);
        assert_eq!(free_run(&taken, 128, 301, 1), Some(192));
    }

    #[test]
    fn dynamic_search_can_find_a_run_across_the_cursor() {
        let Some(heap) = HostHeap::new(false, 4) else {
            eprintln!("no host descriptor heap; skipped");
            return;
        };
        let first = heap.dynamic(1).unwrap();
        let left = heap.dynamic(2).unwrap();
        let right = heap.dynamic(2).unwrap();
        let rest = heap.dynamic(heap.dynamic - 5).unwrap();
        assert_eq!((first, left, right, rest), (4, 5, 7, 9));

        // Reallocating the left half puts the cursor back in the middle.
        heap.release(heap.id(), left, 2);
        assert_eq!(heap.dynamic(2), Some(left));
        heap.release(heap.id(), left, 2);
        heap.release(heap.id(), right, 2);
        assert_eq!(heap.dynamic(4), Some(left));
        assert_eq!(heap.dynamic(1), None);

        // A free slot at each physical end does not form a two-slot range.
        heap.release(heap.id(), first, 1);
        let last = first + heap.dynamic - 1;
        heap.release(heap.id(), last, 1);
        assert_eq!(heap.dynamic(2), None);
    }

    /// A range of dynamic slots is returned only to the heap that allocated it:
    /// a stale release carrying another heap's identity must be a no-op.
    #[test]
    fn dynamic_slots_are_given_back_only_to_the_heap_that_took_them() {
        let Some(a) = HostHeap::new(false, 4) else {
            return; // no host GPU
        };
        let Some(b) = HostHeap::new(false, 4) else {
            return;
        };
        assert_ne!(a.id(), b.id());
        let first = a.dynamic(2).expect("two dynamic slots");
        let rest = a.dynamic(a.dynamic - 2).expect("remaining dynamic slots");
        assert_eq!(rest, first + 2);
        assert_eq!(a.dynamic(1), None, "heap is full");

        // Releasing with another heap's identity must not free A's slots.
        a.release(b.id(), first, 2);
        assert_eq!(
            a.dynamic(1),
            None,
            "foreign heap id must not free A's slots"
        );

        // Releasing with A's own identity gives the range back.
        a.release(a.id(), first, 2);
        assert_eq!(a.dynamic(2), Some(first), "own heap id returns the range");
    }

    /// A texture view's size words are the console image descriptor's
    /// fields: level 0's size of the resource, the view's levels, its type.
    #[test]
    fn a_texture_view_gives_its_image_descriptor_size_fields() {
        // A 1000x600 2D texture of 10 levels, then an array of 6 with the
        // whole chain (mip count 0, 1024 wide: 11 levels).
        let mut texture = [0u32; 14];
        (texture[0], texture[4], texture[6], texture[7], texture[9]) =
            (3, 1000, 600, 1 | 10 << 16, 1);
        let mut array = texture;
        (array[4], array[7]) = (1024, 6);
        let mut view = [0u32; 10];
        // Levels 2-4 of the texture: width - 1 = 999 (0b11_1110_0111).
        (view[1], view[4], view[5]) = (4, 2, 3);
        let words = image_words(&texture, Some(&view), false);
        assert_eq!(
            words,
            [
                0,
                3 << 30,
                249 | 599 << 14,
                0xFAC | 2 << 12 | 4 << 16 | 9 << 28
            ]
        );
        // Its whole chain from level 1.
        (view[4], view[5]) = (1, u32::MAX);
        assert_eq!(
            image_words(&texture, Some(&view), false)[3],
            0xFAC | 1 << 12 | 9 << 16 | 9 << 28
        );
        // An unordered view of level 3 (`MipSlice`, word 2): that level alone.
        let uav = [0, 4, 3, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(
            image_words(&texture, Some(&uav), true)[3],
            0xFAC | 3 << 12 | 3 << 16 | 9 << 28
        );
        // An unordered view of level 2 of six array slices (`ArraySize`,
        // word 4): the level is not the slice count.
        let uav = [0, 5, 2, 1, 6, 0, 0, 0, 0, 0];
        assert_eq!(
            image_words(&array, Some(&uav), true)[3],
            0xFAC | 2 << 12 | 2 << 16 | 13 << 28
        );
        // The array's own view: a 2D array, levels 0-10.
        let words = image_words(&array, None, false);
        assert_eq!(
            words[1..],
            [3 << 30, 255 | 599 << 14, 0xFAC | 10 << 16 | 13 << 28]
        );
    }

    fn placed_memory() -> u64 {
        let layout = std::alloc::Layout::from_size_align(1 << 16, 1 << 16).unwrap();
        // SAFETY: non-zero size and power-of-two alignment; leaked for the test.
        unsafe { std::alloc::alloc_zeroed(layout) as u64 }
    }

    /// `len` zeroed bytes that no other test's memory comes near for the
    /// rest of the run: committed at the start of a reservation of 4 MiB
    /// windows of its own (the windows `crate::shadow` copies loose memory
    /// in), never freed. Memory from the process heap is handed to the next
    /// test at the same address, which finds what the tables keyed by address
    /// keep of the last one's (its placed textures, its views, the window
    /// copies of its memory and their guards), and its memory shares those
    /// windows with the tests running beside it.
    fn private_memory(len: usize) -> &'static mut [u8] {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        const WINDOW: usize = 4 << 20;
        let span = len.next_multiple_of(WINDOW);
        // SAFETY: a fresh reservation, never freed: one window more than
        // `span`, so a whole aligned `span` lies inside it.
        let base =
            unsafe { VirtualAlloc(std::ptr::null(), span + WINDOW, MEM_RESERVE, PAGE_READWRITE) }
                as usize;
        assert_ne!(base, 0, "address space for the test's memory");
        let start = base.next_multiple_of(WINDOW);
        // SAFETY: inside the reservation above.
        let at =
            unsafe { VirtualAlloc(start as *const _, len, MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_eq!(at, start, "the test's memory committed");
        // SAFETY: `len` committed bytes (zeroed), used by the caller alone.
        unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) }
    }

    pub(super) fn placed_tex_desc(width: u64, height: u32, format: u32, flags: u32) -> [u32; 14] {
        [
            3,
            0,
            0,
            0,
            width as u32,
            (width >> 32) as u32,
            height,
            1 | (1 << 16),
            format,
            1,
            0,
            0,
            flags,
            0,
        ]
    }

    fn placed_tex_uav_desc(va: u64, view_format: u32) -> [u32; 16] {
        let mut desc = [0u32; 16];
        desc[0] = view_format;
        desc[1] = 4; // D3D12_UAV_DIMENSION_TEXTURE2D
        desc[10] = va as u32;
        desc[11] = (va >> 32) as u32;
        desc
    }

    pub(super) fn placed_tex_srv_desc(va: u64, view_format: u32) -> [u32; 16] {
        let mut desc = [0u32; 16];
        desc[0] = view_format;
        desc[1] = 4; // D3D12_SRV_DIMENSION_TEXTURE2D
        desc[2] = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        desc[5] = 1; // MipLevels
        desc[10] = va as u32;
        desc[11] = (va >> 32) as u32;
        desc
    }

    #[test]
    fn placed_uav_textures_create_real_host_uavs() {
        // Non-draw updates leave the slots for a draw to make (`0`; the
        // default `keep` makes those whose texture exists at once).
        let _guard = PlacedAtOnceGuard::set(PlacedAtOnce::Off);
        let Some(host) = host() else {
            return;
        };
        let Some(heap) = HostHeap::new(false, 32) else {
            return;
        };
        let _ = host.log_messages();
        let bgrx_uav = typed_store(88);
        let cases = [
            (28u32, 28u32, 4u32, true),     // R8G8B8A8_UNORM
            (27u32, 28u32, 4u32, true),     // R8G8B8A8_TYPELESS -> R8G8B8A8_UNORM
            (29u32, 29u32, 4u32, true),     // R8G8B8A8_UNORM_SRGB -> linear R8G8B8A8_UNORM
            (29u32, 0u32, 4u32, true),      // R8G8B8A8_UNORM_SRGB + UNKNOWN -> linear 28
            (91u32, 91u32, 4u32, true),     // B8G8R8A8_UNORM_SRGB -> linear B8G8R8A8_UNORM
            (91u32, 0u32, 4u32, true),      // B8G8R8A8_UNORM_SRGB + UNKNOWN -> linear 87
            (28u32, 28u32, 0u32, false),    // missing ALLOW_UNORDERED_ACCESS -> null fallback
            (93u32, 93u32, 4u32, bgrx_uav), // B8G8R8X8_UNORM_SRGB -> linear 88 if supported
            (93u32, 0u32, 4u32, bgrx_uav),  // B8G8R8X8_UNORM_SRGB + UNKNOWN -> linear 88
            (92u32, 88u32, 4u32, bgrx_uav), // B8G8R8X8_TYPELESS -> B8G8R8X8_UNORM
            (92u32, 93u32, 4u32, bgrx_uav), // B8G8R8X8_TYPELESS -> B8G8R8X8_UNORM_SRGB
            (86u32, 86u32, 4u32, true),     // B5G5R5A1_UNORM, widened if unsupported
            (115u32, 115u32, 4u32, true),   // B4G4R4A4_UNORM, widened if unsupported
            (40u32, 40u32, 4u32, false),    // D32_FLOAT + UAV flag (no depth flag) -> null fallback
            (55u32, 55u32, 4u32, false),    // D16_UNORM + UAV flag (no depth flag) -> null fallback
            (39u32, 40u32, 4u32, false),    // R32_TYPELESS + D32_FLOAT view -> null fallback
            (53u32, 55u32, 4u32, false),    // R16_TYPELESS + D16_UNORM view -> null fallback
            (27u32, 27u32, 4u32, false),    // R8G8B8A8_TYPELESS + typeless view -> null fallback
        ];
        let mut slots = [[0u32; 8]; 24];
        for (idx, (res_fmt, view_fmt, flags, expect_real)) in cases.into_iter().enumerate() {
            let va = placed_memory();
            let resource = placed_tex_desc(4, 4, res_fmt, flags);
            let desc = placed_tex_uav_desc(va, view_fmt);
            let slot_addr = slots[idx].as_mut_ptr() as u64;
            crate::descriptor::create_placed_uav(std::ptr::null(), &resource, &desc, slot_addr);
            let view = crate::descriptor::view(slot_addr).unwrap();
            assert!(matches!(
                placed_texture(&view),
                Some(View::Unordered(_, 0, Some(_)))
            ));
            assert!(heap.mirror(idx as u32, slot_addr, false).is_some());
            assert!(
                heap.kept.lock().unwrap().get(idx).is_none(),
                "case {idx} mirror(false) should defer host creation"
            );
            let mirrored = heap.mirror(idx as u32, slot_addr, true).unwrap();
            let dyn_slot = heap.count + idx as u32;
            heap.make_at(dyn_slot, &mirrored);
            let kept = heap.kept.lock().unwrap();
            assert_eq!(kept.get(idx).is_some(), expect_real, "case {idx} mirror");
            assert_eq!(
                kept.get(dyn_slot as usize).is_some(),
                expect_real,
                "case {idx} make_at"
            );
        }
        for (offset, (res_fmt, view_fmt, expect_real)) in [
            (39u32, 40u32, false), // R32_TYPELESS + D32_FLOAT SRV -> null fallback
            (53u32, 55u32, false), // R16_TYPELESS + D16_UNORM SRV -> null fallback
            (29u32, 0u32, true),   // R8G8B8A8_UNORM_SRGB + UAV + UNKNOWN SRV -> 29
            (91u32, 0u32, true),   // B8G8R8A8_UNORM_SRGB + UAV + UNKNOWN SRV -> 91
        ]
        .into_iter()
        .enumerate()
        {
            let idx = cases.len() + offset;
            let va = placed_memory();
            let resource = placed_tex_desc(4, 4, res_fmt, 4);
            let desc = placed_tex_srv_desc(va, view_fmt);
            let slot_addr = slots[idx].as_mut_ptr() as u64;
            crate::descriptor::create_placed_srv(std::ptr::null(), &resource, &desc, slot_addr);
            heap.mirror(idx as u32, slot_addr, true).unwrap();
            assert_eq!(
                heap.kept.lock().unwrap().get(idx).is_some(),
                expect_real,
                "srv case {offset}"
            );
        }
        // SAFETY: plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        assert_eq!(host.log_messages(), None);
    }

    /// Wine's D3DMetal aborts while creating these typed UAVs. The production
    /// path must leave a null descriptor, no kept resource and no write mark.
    fn three_channel_uav_falls_back_under_wine(format: DXGI_FORMAT) {
        let Some(host) = host() else { return };
        let Some(heap) = HostHeap::new(false, 4) else {
            return;
        };
        let p = crate::watch::tests::pool(1);
        crate::shadow::register(p, p as u64, 64);
        let mut resource = [0u32; 14];
        resource[0] = 1; // buffer
        resource[4] = 64;
        let mut words = [0u32; 16];
        words[0] = format.0 as u32;
        words[1] = 1; // buffer
        words[4] = 1; // one 12-byte element
        (words[10], words[11]) = (p as u32, (p >> 32) as u32);
        let slot = heap.dynamic(1).expect("a dynamic slot");
        heap.make_at(slot, &View::Placed(true, resource, words));
        assert!(!heap.kept(slot), "a refused UAV keeps no resource");
        let marks = heap.marks.as_ref().expect("the write-mark table").1;
        // SAFETY: two dwords of the mapped table for this live slot.
        let mark =
            unsafe { std::slice::from_raw_parts((marks as *const u32).add(slot as usize * 2), 2) };
        assert_eq!(
            mark,
            [tarpon_shader::emit::VIEW_MARK_NONE, 0],
            "a refused UAV has no write mark"
        );
        assert!(
            // SAFETY: a plain device query.
            unsafe { host.device.GetDeviceRemovedReason() }.is_ok(),
            "the null fallback leaves the device alive"
        );
        crate::shadow::unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// Synthetic hardware characterization: create a typed R32G32B32 UAV,
    /// store one three-component element, and copy the raw bytes back. Wine
    /// exercises the safe fallback instead, because raw creation aborts.
    fn characterize_r32g32b32(format: DXGI_FORMAT, scalar: &str, value: &str, expected: [u32; 3]) {
        // (Typed views made raw are read by translated shaders only:
        // a three-channel view is made raw then, not left null.)
        if tarpon_shader::emit::typed_as_raw() {
            return;
        }
        eprintln!("typed UAV characterization: {format:?}");
        if crate::under_wine() {
            three_channel_uav_falls_back_under_wine(format);
            eprintln!("typed UAV characterization: Wine fallback passed");
            return;
        }
        let Some(host) = host() else {
            eprintln!("typed UAV characterization: no host device");
            return;
        };
        let device = &host.device;
        let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
            Format: format,
            ..Default::default()
        };
        // SAFETY: a plain query into a struct of its size.
        let support_result = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                (&raw mut support).cast(),
                size_of_val(&support) as u32,
            )
        };
        eprintln!(
            "typed UAV characterization: format support {support_result:?}, Support1={:#x}",
            support.Support1.0
        );
        if support_result.is_err()
            || support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 == 0
        {
            eprintln!(
                "typed UAV characterization: host does not advertise typed UAV support; skipped"
            );
            return;
        }
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a plain committed buffer description.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    None,
                    &mut made,
                )
                .unwrap();
        }
        let buffer = made.unwrap();
        // SAFETY: a plain shader-visible descriptor heap.
        let heap: ID3D12DescriptorHeap = unsafe {
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                ..Default::default()
            })
        }
        .unwrap();
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 1,
                    ..Default::default()
                },
            },
        };
        // SAFETY: a live buffer and one slot of our heap.
        unsafe {
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            device.CreateUnorderedAccessView(&buffer, None::<&ID3D12Resource>, Some(&desc), cpu);
        }
        // SAFETY: a plain device query.
        let removed = unsafe { device.GetDeviceRemovedReason() };
        eprintln!("typed UAV characterization: after creation {removed:?}");
        removed.expect("creating the typed UAV leaves the device alive");
        let source = format!(
            "// {format:?}\nRWBuffer<{scalar}3> output : register(u0);\n[numthreads(1, 1, 1)]\nvoid main() {{ output[0] = {scalar}3({value}); }}\n"
        );
        let (root, pso) = crate::compute::pipeline(
            &source,
            windows::core::s!("typed uav characterization"),
            0,
            &[crate::compute::Param::Table(&[crate::compute::uav(0, 1)])],
        )
        .expect("the typed-store shader compiles");
        let list = host.new_list().unwrap();
        let (readback, data) = list.readback(host, 256).unwrap();
        // SAFETY: an open list, live objects, and a descriptor in our heap.
        unsafe {
            let gpu = heap.GetGPUDescriptorHandleForHeapStart();
            list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetComputeRootDescriptorTable(0, gpu);
            list.list.SetPipelineState(&pso);
            list.list.Dispatch(1, 1, 1);
            crate::backend::HostCommands::buffer_barrier(
                &list,
                &buffer,
                crate::backend::BufferState::UnorderedAccess,
                crate::backend::BufferState::CopySource,
            );
            crate::backend::HostCommands::copy_whole_buffer(&list, &readback, &buffer);
        }
        list.close();
        host.execute(&[&list]);
        // SAFETY: execute waited for the copy; the mapped readback is 256 bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), 36) };
        eprintln!("typed UAV characterization: raw readback {bytes:?}");
        let want: Vec<u8> = expected
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        assert_eq!(bytes, want, "typed UAV store/raw readback");
    }

    #[test]
    fn characterize_r32g32b32_float_typed_uav() {
        characterize_r32g32b32(
            DXGI_FORMAT_R32G32B32_FLOAT,
            "float",
            "1.25, -2.5, 3.75",
            [1.25f32.to_bits(), (-2.5f32).to_bits(), 3.75f32.to_bits()],
        );
    }

    #[test]
    fn characterize_r32g32b32_uint_typed_uav() {
        characterize_r32g32b32(
            DXGI_FORMAT_R32G32B32_UINT,
            "uint",
            "0x11223344u, 0x55667788u, 0x99aabbccu",
            [0x1122_3344, 0x5566_7788, 0x99aa_bbcc],
        );
    }

    #[test]
    fn characterize_r32g32b32_sint_typed_uav() {
        characterize_r32g32b32(
            DXGI_FORMAT_R32G32B32_SINT,
            "int",
            "-1, -2, -3",
            [(-1i32) as u32, (-2i32) as u32, (-3i32) as u32],
        );
    }

    #[test]
    fn sync_slots_skips_empty_and_clears_after_forget() {
        use crate::object::{HRESULT, S_OK};
        let Some(host) = HostHeap::new(false, 256) else {
            return;
        };
        let desc: [u32; 14] = [1, 0, 0, 0, 64, 0, 1, 1 | 1 << 16, 0, 1, 0, 0, 0, 0];
        let properties = [1u32, 0, 0, 0, 0];
        let mut resource = std::ptr::null();
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let made: HRESULT = crate::resource::create_committed(
            std::ptr::null(),
            properties.as_ptr().cast(),
            0,
            desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut resource,
        );
        assert_eq!(made, S_OK);

        let mut title_heap = vec![0u8; 256 * 32];
        let start = title_heap.as_ptr() as u64;
        crate::descriptor::create_srv(std::ptr::null(), resource, std::ptr::null(), start);
        host.sync_slots_bytes(0, 128, start, 32, start, &title_heap[..128 * 32]);
        assert!(host.made(0));
        assert!(host.made_is_nonzero(0));
        assert!(!host.made(1));
        assert!(!host.made_is_nonzero(1));

        // Second sync over the verified block keeps slot 0 live and skips empty slots.
        host.sync_slots_bytes(0, 128, start, 32, start, &title_heap[..128 * 32]);
        assert!(host.made(0));

        // Forgetting the resource bumps VIEWS_FORGOT so the verified block re-checks
        // and clears slot 0 even though the title memory bytes didn't change.
        crate::descriptor::forget(resource as usize);
        host.sync_slots_bytes(0, 128, start, 32, start, &title_heap[..128 * 32]);
        assert!(!host.made(0));
        assert!(!host.made_is_nonzero(0));

        crate::object::release(resource);
        let _ = title_heap.as_mut_ptr();
    }

    /// PR #1246 fair queue: previously retried slots and never-looked-at fresh
    /// slots alternate 1:1 (a retried slot first), so a large retry backlog
    /// cannot starve fresh slots; `fair = false` restores retries-first order.
    /// A parked slot is not served; a write of another view or a shader read
    /// brings it back, once (`TARPON_BINDLESS_FEEDBACK=1`).
    #[test]
    fn a_parked_slot_waits_until_a_shader_reads_it() {
        let mut q = UploadQueue::default();
        q.park(9, 7);
        assert!(q.due(1_000, 99).is_empty(), "parked: not served");
        assert!(!q.unpark(8), "not parked");
        assert!(q.unpark(9), "a shader read it");
        assert!(q.due(1_001, 99).is_empty(), "unparked but never queued");
        // A queued slot parked again is held out of the due list until read.
        q.written(9, 2);
        q.park(9, 7);
        assert!(
            q.due(3, 99).iter().all(|&(i, _)| i != 9),
            "parked while queued: not served"
        );
        assert!(q.unpark(9), "the read sweep brings it back");
        let due = q.due(4, 99);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].0, 9);
        assert!(!q.unpark(9), "once");
    }

    #[test]
    fn upload_queue_interleaves_retries_and_fresh_slots() {
        let mut q = UploadQueue::default();
        for i in 0..10u32 {
            q.written(100 + i, 1);
        }
        for i in 0..10u32 {
            let w = q
                .due_with(u64::MAX, 100, true)
                .into_iter()
                .find(|d| d.0 == 100 + i)
                .unwrap()
                .1;
            q.later(100 + i, w, 1, 1);
        }
        for i in 1..4u32 {
            q.written(i, 2);
        }
        let fair: Vec<u32> = q.due_with(10, 6, true).into_iter().map(|d| d.0).collect();
        assert_eq!(fair.len(), 6);
        assert!(fair[0] >= 100, "first slot is a retry: {fair:?}");
        assert!(fair[1] < 100, "second slot is fresh: {fair:?}");
        assert!(fair[2] >= 100, "third slot is a retry: {fair:?}");
        assert!(fair[3] < 100, "fourth slot is fresh: {fair:?}");
        assert_eq!(
            fair.iter().filter(|&&i| i < 100).count(),
            3,
            "all fresh slots reached in pass of 6: {fair:?}"
        );
        let legacy: Vec<u32> = q.due_with(10, 6, false).into_iter().map(|d| d.0).collect();
        assert!(
            legacy.iter().all(|&i| i >= 100),
            "legacy mode puts retries ahead of fresh: {legacy:?}"
        );
    }

    /// Tier-0 read-marked slots preempt retries and fresh slots, `requeue`
    /// restores unqueued slots without disturbing queued ones, and relook
    /// backoff clamps to `(TARPON_RELOOK_MS / frame_ms).clamp(16, 1024)`.
    #[test]
    fn upload_queue_prioritizes_tier0_reads_and_respects_relook_cap() {
        assert_eq!(relook_frames(1000, 20_000), 20);
        assert_eq!(relook_frames(5000, 20_000), 16, "clamps low at 16");
        assert_eq!(relook_frames(1, 20_000), 1024, "clamps high at 1024");
        assert_eq!(relook_frames(250, 20_000), 80);

        let mut q = UploadQueue::default();
        q.written(10, 1);
        q.written(11, 1);
        let w10 = q
            .due_with(1, 10, true)
            .into_iter()
            .find(|d| d.0 == 10)
            .unwrap()
            .1;
        q.later(10, w10, 1, 16);
        // After 1 look, due_frame = 2; after repeated looks, backoff caps at 16.
        for f in [2u64, 4, 8, 16, 32, 64] {
            let w = q.queued(&[10])[0].1;
            q.later(10, w, f, 16);
        }
        assert!(
            !q.due_with(79, 10, true).iter().any(|d| d.0 == 10),
            "capped at +16 frames (due at 80)"
        );
        assert!(q.due_with(80, 10, true).iter().any(|d| d.0 == 10));

        // Tier-0 prioritize puts slot 50 ahead of both retries and fresh slots.
        q.prioritize(&[50], 1);
        let first = q.due_with(80, 3, true);
        assert_eq!(first[0].0, 50, "Tier-0 read-marked slot comes first");

        // `requeue` adds unqueued slot 60 as urgent without resetting slot 11.
        let before11 = q.queued(&[11]);
        q.requeue(&[11, 60], 80);
        assert_eq!(q.queued(&[11]), before11);
        let due = q.due_with(80, 4, true);
        assert_eq!(due[0].0, 60);
        assert_eq!(due[1].0, 50);
    }

    /// PR #1007 publication invariant: a slot published with its matching key
    /// becomes live without re-entering the upload queue, and a stale key is
    /// rejected after the title overwrites the slot.
    #[test]
    fn published_slot_stays_out_of_queue_and_rejects_stale_key() {
        let Some(heap) = HostHeap::new(false, 8) else {
            return; // no host GPU
        };
        let _worker = crate::heap_worker::EnableForTest::new();
        let mem = crate::watch::tests::pool(1);
        let placed = |at: u64| {
            let mut desc = [0u32; 16];
            // RGBA8 4x1 linear, 1 mip
            (desc[0], desc[1], desc[2], desc[5]) = (28, 4, 0x1688, 1);
            (desc[10], desc[11]) = (at as u32, (at >> 32) as u32);
            View::Placed(
                false,
                [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0],
                desc,
            )
        };
        let mut title = [0u32; 8];
        let handle = title.as_mut_ptr() as u64;
        crate::descriptor::record(handle, placed(mem as u64));
        let (_, key1) = crate::descriptor::view_and_key(handle).unwrap();
        assert!(heap.mirror(1, handle, false).is_some());
        assert!(!heap.kept(1), "placed texture starts null until published");
        let due = heap.texture_slots_due(u64::MAX, 8);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].0, 1);
        heap.texture_slot_done(1, due[0].1);
        assert!(heap.publish(1, handle, key1));
        assert!(heap.kept(1), "slot now shows the published texture");
        assert!(
            heap.texture_slots_due(u64::MAX, 8).is_empty(),
            "publish must not re-enqueue the slot"
        );
        // Overwrite the slot with another record: stale `key1` must be rejected.
        crate::descriptor::record(handle, placed((mem + 256) as u64));
        let (_, key2) = crate::descriptor::view_and_key(handle).unwrap();
        assert_ne!(key1, key2);
        assert!(!heap.publish(1, handle, key1));
        crate::watch::tests::free(mem);
    }

    #[test]
    fn fast_heap_sync_env_toggle() {
        use std::ffi::OsStr;
        assert!(fast_heap_sync_value(None));
        assert!(fast_heap_sync_value(Some(OsStr::new("1"))));
        assert!(fast_heap_sync_value(Some(OsStr::new(""))));
        assert!(!fast_heap_sync_value(Some(OsStr::new("0"))));
    }

    pub(in crate::descriptor::host) struct PlacedAtOnceGuard(Option<PlacedAtOnce>);

    impl PlacedAtOnceGuard {
        pub(in crate::descriptor::host) fn set(mode: PlacedAtOnce) -> Self {
            Self(TEST_PLACED_AT_ONCE.replace(Some(mode)))
        }
    }

    impl Drop for PlacedAtOnceGuard {
        fn drop(&mut self) {
            TEST_PLACED_AT_ONCE.set(self.0);
        }
    }

    #[test]
    fn placed_at_once_env_parsing() {
        for off in [Some("0"), Some(" 0 "), Some("off")] {
            assert_eq!(PlacedAtOnce::parse(off), PlacedAtOnce::Off, "{off:?}");
            assert!(!PlacedAtOnce::parse(off).makes_existing());
        }
        // Unset and anything else keep prior views (the default).
        for keep in [
            None,
            Some(""),
            Some("yes"),
            Some("true"),
            Some("2"),
            Some("Keep"),
        ] {
            assert_eq!(PlacedAtOnce::parse(keep), PlacedAtOnce::Keep, "{keep:?}");
        }
        assert_eq!(PlacedAtOnce::parse(Some("1")), PlacedAtOnce::Made);
        assert_eq!(PlacedAtOnce::parse(Some(" 1 ")), PlacedAtOnce::Made);
        assert_eq!(PlacedAtOnce::parse(Some("keep")), PlacedAtOnce::Keep);
        assert_eq!(PlacedAtOnce::parse(Some(" keep ")), PlacedAtOnce::Keep);
        assert_eq!(PlacedAtOnce::parse(Some("all")), PlacedAtOnce::All);
        assert!(
            [PlacedAtOnce::Made, PlacedAtOnce::Keep, PlacedAtOnce::All]
                .iter()
                .all(|m| m.makes_existing())
        );
        if std::env::var_os("TARPON_PLACED_AT_ONCE").is_none() {
            assert_eq!(placed_at_once(), PlacedAtOnce::Keep);
        }
    }

    #[test]
    fn placed_at_once_keep_preserves_prior_view_until_draw_or_read() {
        let Some(host_gpu) = host() else {
            return; // no host GPU here
        };
        let Some(heap) = HostHeap::new(false, 128) else {
            return;
        };
        let _guard = PlacedAtOnceGuard::set(PlacedAtOnce::Keep);

        // Four distinct linear RGBA8 4x1 placed textures in separate addresses.
        let mem = vec![0u8; 4 << 16];
        let base = mem.as_ptr() as u64;
        let addr_a = base;
        let addr_b = base + (1 << 16);
        let addr_c = base + (2 << 16);
        let addr_d = base + (3 << 16);
        let tex_words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let make_view = |addr: u64| {
            let mut v = [0u32; 16];
            v[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
            (v[10], v[11]) = (addr as u32, (addr >> 32) as u32);
            v
        };

        let mut title_heap = vec![0u8; 128 * 32];
        let start = title_heap.as_ptr() as u64;
        let slot_addr = |i: u32| start + u64::from(i) * 32;
        let write_placed = |i: u32, addr: u64| -> u64 {
            let view = make_view(addr);
            crate::descriptor::create_placed_srv(std::ptr::null(), &tex_words, &view, slot_addr(i));
            crate::descriptor::view_and_key(slot_addr(i)).unwrap().1
        };

        // Prime slots 0 and 1 with placed texture A (`for_draw = true` creates its host texture).
        let key_a0 = write_placed(0, addr_a);
        let key_a1 = write_placed(1, addr_a);
        assert!(heap.mirror(0, slot_addr(0), true).is_some());
        assert!(heap.mirror(1, slot_addr(1), true).is_some());
        assert_eq!(heap.ready[0].load(Ordering::Acquire), key_a0);
        assert_eq!(heap.ready[1].load(Ordering::Acquire), key_a1);
        let tex_a = crate::resource::texture_at(addr_a, &tex_words).expect("texture A");
        let raw_a = windows::core::Interface::as_raw(
            &crate::resource::made_copy(tex_a).expect("made A").texture,
        ) as usize;
        assert_eq!(heap.textures_at(&[0]), [raw_a]);
        assert!(crate::resource::placed_made(addr_a, &tex_words));
        assert!(!crate::resource::placed_made(addr_b, &tex_words));

        // Batched sync path (`mirror_synced_batch`): rewrite slot 0 to unmade placed texture B,
        // and write fresh empty slot 2 with unmade placed texture D.
        let key_b = write_placed(0, addr_b);
        let key_d = write_placed(2, addr_d);
        heap.sync_slots_bytes_with(0..128, start, 32, start, &title_heap, true);
        assert!(heap.made(0));
        assert_eq!(heap.synced[0].load(Ordering::Acquire), key_b);
        assert_eq!(heap.ready[0].load(Ordering::Acquire), 0);
        assert!(!heap.slot_ready(0, slot_addr(0)));
        assert!(heap.kept(0), "slot 0 keeps prior host view instead of null");
        assert_eq!(
            heap.textures_at(&[0]),
            [raw_a],
            "slot 0 still shows texture A"
        );
        assert!(
            heap.unmade_placed(0).is_some(),
            "make_read sees unmade kept slot"
        );
        assert_eq!(
            heap.unmade_read_kind(0),
            UnmadeRead::Background,
            "heap_worker sees unmade kept slot"
        );
        assert!(
            !crate::resource::placed_made(addr_b, &tex_words),
            "B not allocated eagerly"
        );
        assert!(heap.made(2));
        assert_eq!(heap.synced[2].load(Ordering::Acquire), key_d);
        assert!(!heap.kept(2), "empty slot with no prior view stays null");

        // Drawing / shader-read remakes slot 0 to texture B cleanly on demand.
        assert!(heap.mirror(0, slot_addr(0), true).is_some());
        let tex_b = crate::resource::texture_at(addr_b, &tex_words).expect("texture B");
        let raw_b = windows::core::Interface::as_raw(
            &crate::resource::made_copy(tex_b).expect("made B").texture,
        ) as usize;
        assert_ne!(raw_a, raw_b);
        assert_eq!(
            heap.textures_at(&[0]),
            [raw_b],
            "slot 0 remade to texture B"
        );
        assert_eq!(heap.ready[0].load(Ordering::Acquire), key_b);
        assert!(heap.unmade_placed(0).is_none());
        assert_eq!(heap.unmade_read_kind(0), UnmadeRead::None);

        // Rewriting slot 0 back to already-made texture A updates immediately on sync (no null frame).
        let key_a_again = write_placed(0, addr_a);
        heap.sync_slots_bytes_with(0..128, start, 32, start, &title_heap, true);
        assert_eq!(
            heap.textures_at(&[0]),
            [raw_a],
            "existing host texture made at once"
        );
        assert_eq!(heap.ready[0].load(Ordering::Acquire), key_a_again);

        // Direct `mirror(..., false)` path: rewrite slot 1 from A to unmade C -> keeps A until draw.
        let key_c = write_placed(1, addr_c);
        assert!(heap.mirror(1, slot_addr(1), false).is_some());
        assert_eq!(heap.synced[1].load(Ordering::Acquire), key_c);
        assert_eq!(heap.ready[1].load(Ordering::Acquire), 0);
        assert_eq!(
            heap.textures_at(&[1]),
            [raw_a],
            "mirror(false) keeps prior view"
        );
        assert!(heap.mirror(1, slot_addr(1), true).is_some());
        let tex_c = crate::resource::texture_at(addr_c, &tex_words).expect("texture C");
        let raw_c = windows::core::Interface::as_raw(
            &crate::resource::made_copy(tex_c).expect("made C").texture,
        ) as usize;
        assert_eq!(
            heap.textures_at(&[1]),
            [raw_c],
            "mirror(true) remakes to texture C"
        );
        assert_eq!(heap.ready[1].load(Ordering::Acquire), key_c);

        // SAFETY: plain device health check.
        assert!(unsafe { host_gpu.device.GetDeviceRemovedReason() }.is_ok());
        let _ = title_heap.as_mut_ptr();
        let _ = mem.as_ptr();
    }

    #[test]
    fn fast_heap_sync_handles_placed_null_duplicates_forget_and_concurrent_rewrite() {
        // Placed-texture slots left null until drawn (`0`): with the default
        // `keep`, a host texture another test left at a reused address is made
        // at once and the slot is kept.
        let _guard = PlacedAtOnceGuard::set(PlacedAtOnce::Off);
        let Some(host) = HostHeap::new(false, 512) else {
            return;
        };
        let make_shadowed_buffer = || {
            let b = crate::resource::test_buffer(256);
            let (ptr, len) = crate::resource::buffer_bytes(b).expect("buffer bytes");
            crate::shadow::register(b as usize, ptr as u64, len);
            b
        };
        let buf_a = make_shadowed_buffer();
        let buf_b = make_shadowed_buffer();

        let mut title_heap = vec![0u8; 512 * 32];
        let start = title_heap.as_ptr() as u64;
        let slot_addr = |i: u32| start + u64::from(i) * 32;
        // R8_UINT buffer SRV, all 256 elements (valid host buffer SRV; word 6 = NumElements).
        let srv_desc = [62u32, 1, 0x1688, 0, 0, 0, 256, 0, 0, 0];

        // 10 duplicate copies of buffer SRV A (exercises template copy via StagingHeap).
        for i in 0..10u32 {
            crate::descriptor::create_srv(std::ptr::null(), buf_a, &srv_desc, slot_addr(i));
        }

        // 10 duplicate copies of a placed 2D texture (left null on sync, ready == 0, synced == key).
        let tex_mem = vec![0u8; 1 << 16];
        let tex_addr = tex_mem.as_ptr() as u64;
        let tex_words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let mut tex_view = [0u32; 16];
        tex_view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        (tex_view[10], tex_view[11]) = (tex_addr as u32, (tex_addr >> 32) as u32);
        for i in 20..30u32 {
            crate::descriptor::create_placed_srv(
                std::ptr::null(),
                &tex_words,
                &tex_view,
                slot_addr(i),
            );
        }

        // First fast sync populates buffer slots via staging template and placed textures via null template.
        host.sync_slots_bytes_with(0..512, start, 32, start, &title_heap, true);
        for i in 0..10u32 {
            assert!(host.made(i), "buffer slot {i} made");
            assert!(host.kept(i), "buffer slot {i} kept");
            assert_ne!(host.synced[i as usize].load(Ordering::Acquire), 0);
            assert_eq!(
                host.ready[i as usize].load(Ordering::Acquire),
                host.synced[i as usize].load(Ordering::Acquire)
            );
        }
        for i in 20..30u32 {
            assert!(host.made(i), "placed texture slot {i} noted");
            assert!(
                !host.kept(i),
                "placed texture slot {i} left null until drawn"
            );
            assert_ne!(host.synced[i as usize].load(Ordering::Acquire), 0);
            assert_eq!(host.ready[i as usize].load(Ordering::Acquire), 0);
        }

        // Second fast sync skips all slots locklessly and preserves placed texture ready == 0.
        host.sync_slots_bytes_with(0..512, start, 32, start, &title_heap, true);
        for i in 20..30u32 {
            assert!(!host.kept(i));
            assert_eq!(host.ready[i as usize].load(Ordering::Acquire), 0);
        }
        // Drawing slot 20 still remakes the placed texture on demand.
        assert!(host.mirror(20, slot_addr(20), true).is_some());
        assert!(host.kept(20), "placed texture made on draw");

        // Forgetting buffer A immediately invalidates all 10 buffer slots on next sync
        // even though title heap bytes did not change.
        crate::descriptor::forget(buf_a as usize);
        host.sync_slots_bytes_with(0..512, start, 32, start, &title_heap, true);
        for i in 0..10u32 {
            assert!(!host.made(i), "forgotten slot {i} cleared");
            assert!(
                !host.made_is_nonzero(i),
                "forgotten slot {i} nonzero bit cleared"
            );
            assert!(!host.kept(i), "forgotten slot {i} no longer kept");
            assert_eq!(host.synced[i as usize].load(Ordering::Acquire), 0);
            assert_eq!(host.ready[i as usize].load(Ordering::Acquire), 0);
        }

        // Concurrent title rewrite during `prepare` leaves the slot holding the latest view.
        let buf_c = make_shadowed_buffer();
        let race_slot = 64u32;
        let race_addr = slot_addr(race_slot);
        crate::descriptor::create_srv(std::ptr::null(), buf_b, &srv_desc, race_addr);
        let buf_c_addr = buf_c as usize;
        let mut expected_c = [0u32; 4];
        crate::descriptor::create_srv(
            std::ptr::null(),
            buf_c,
            &srv_desc,
            expected_c.as_mut_ptr() as u64,
        );
        let expected_c_key = u64::from(expected_c[2]) << 32 | u64::from(expected_c[1]);
        when_preparing(move || {
            crate::descriptor::create_srv(
                std::ptr::null(),
                buf_c_addr as crate::object::This,
                &srv_desc,
                race_addr,
            );
        });
        host.sync_slots_bytes_with(0..128, start, 32, start, &title_heap[..128 * 32], true);
        assert!(prepared());
        assert_eq!(
            host.synced[race_slot as usize].load(Ordering::Acquire),
            expected_c_key,
            "concurrent rewrite during prepare won"
        );
        assert!(host.kept(race_slot));
        // SAFETY: plain device health check after batched CopyDescriptors.
        assert!(unsafe { crate::host::host().unwrap().device.GetDeviceRemovedReason() }.is_ok());

        crate::object::release(buf_a);
        crate::object::release(buf_b);
        crate::object::release(buf_c);
        let _ = title_heap.as_mut_ptr();
        let _ = tex_mem.as_ptr();
    }

    /// Slots made again as a ring of descriptor tables does it: every slot
    /// takes another view each pass. Times a slot made again and prints
    /// where its time goes ("heap slots made again" in the frame report).
    /// `cargo test --release -p tarpon-gpu --lib bench_made_again --
    /// --ignored --nocapture`.
    #[test]
    #[ignore = "times heap slots made again"]
    fn bench_made_again() {
        const SLOTS: u32 = 16_384;
        const PAGE_SLOTS: u32 = 2_048;
        let Some(host) = HostHeap::new(false, SLOTS) else {
            return;
        };
        let srv_desc = [62u32, 1, 0x1688, 0, 0, 0, 256, 0, 0, 0];
        let records: Vec<[u32; 3]> = (0..256)
            .map(|_| {
                let b = crate::resource::test_buffer(256);
                let (ptr, len) = crate::resource::buffer_bytes(b).expect("buffer bytes");
                crate::shadow::register(b as usize, ptr as u64, len);
                let mut rec = [0u32; 3];
                crate::descriptor::create_srv(
                    std::ptr::null(),
                    b,
                    &srv_desc,
                    rec.as_mut_ptr() as u64,
                );
                rec
            })
            .collect();
        let mem = private_memory(SLOTS as usize * 32);
        let start = mem.as_ptr() as u64;
        let write = |mem: &mut [u8], pass: usize| {
            for i in 0..SLOTS as usize {
                let rec = records[(i * 7 + pass * 13) % records.len()];
                for (k, w) in rec.iter().enumerate() {
                    mem[i * 32 + 4 * k..i * 32 + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
                }
            }
        };
        let sync = |mem: &[u8]| {
            for p in 0..SLOTS / PAGE_SLOTS {
                let (first, last) = (p * PAGE_SLOTS, (p + 1) * PAGE_SLOTS);
                let (b0, b1) = (first as usize * 32, last as usize * 32);
                host.sync_slots_bytes_with(
                    first..last,
                    start,
                    32,
                    start + b0 as u64,
                    &mem[b0..b1],
                    true,
                );
            }
        };
        write(mem, 0);
        sync(mem);
        let _ = crate::descriptor::SYNC_STATS
            .each_ref()
            .map(|c| c.swap(0, Ordering::Relaxed));
        let passes = 20;
        let started = std::time::Instant::now();
        for pass in 1..=passes {
            write(mem, pass);
            sync(mem);
        }
        let each = started.elapsed().as_secs_f64() * 1e6 / (passes * SLOTS as usize) as f64;
        let st = crate::descriptor::SYNC_STATS
            .each_ref()
            .map(|c| c.swap(0, Ordering::Relaxed));
        eprintln!(
            "a slot made again: {each:.2} us; made again {}: unchanged {}, created {} ({} us), from a template {}; \
             us: prepare {}, loop {}, copy {}, keep {}, viewed {}, all making {}",
            st[7], st[8], st[9], st[10], st[11], st[16], st[17], st[15], st[18], st[19], st[6]
        );
    }

    /// Heap syncs as a world frame of Grand Theft Auto VI has them (a run on
    /// an M5 Max: 19.8 syncs, 700 pages and 1.43 million slots checked,
    /// 39,911 made again, 57 a page: 26,649 made null, 10,957 copied from a
    /// view made in the same sync, 1,949 views created): 700 pages spread over a heap of
    /// two million slots, each holding constant buffer views into one ring
    /// of constants, of which 57 a page change each sync (to the title's own
    /// bytes, zeros, two times in three, else to another view). Prints a
    /// sync's time per page and per slot made, and where it goes (the frame
    /// report's lines). `tools/macos/test-wine.sh -p tarpon-gpu --release
    /// --lib bench_gta_heap_sync -- --ignored --nocapture`, with the world's
    /// switches (`TARPON_QUICK_SYNC=1 TARPON_CENSUS_FAST=1
    /// TARPON_DISJOINT_SPANS=1`, the m5pro set's); `TARPON_SYNC_BATCH=0`
    /// times a page at a time.
    #[test]
    #[ignore = "times heap syncs as a world frame has them"]
    fn bench_gta_heap_sync() {
        const HEAP_SLOTS: u32 = 1 << 21;
        const PAGE_SLOTS: u32 = 2_048;
        const PAGES: u32 = 700;
        const CHANGED: u32 = 57;
        const RING: usize = 4 << 20;
        let Some(host) = HostHeap::new(false, HEAP_SLOTS) else {
            return;
        };
        let ring = private_memory(RING);
        let ring_at = ring.as_ptr() as u64;
        // The ring's host copy, as one buffer of title memory.
        let _ = crate::shadow::find(ring_at, RING as u64);
        let record = |n: usize| {
            let mut rec = [0u32; 8];
            let address = ring_at + (n % 2048) as u64 * 512;
            let desc = [address as u32, (address >> 32) as u32, 256, 0];
            crate::descriptor::create_cbv(std::ptr::null(), &desc, rec.as_mut_ptr() as u64);
            [rec[0], rec[1], rec[2]]
        };
        let mem = private_memory(HEAP_SLOTS as usize * 32);
        let start = mem.as_ptr() as u64;
        // The heap's pages the title writes, spread over it.
        let pages: Vec<u32> = (0..PAGES)
            .map(|p| (p * 977) % (HEAP_SLOTS / PAGE_SLOTS))
            .collect();
        let put = |mem: &mut [u8], i: usize, rec: [u32; 3]| {
            for (k, w) in rec.iter().enumerate() {
                mem[i * 32 + 4 * k..i * 32 + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
        };
        let mut seed = 0x9e37_79b9_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        for &p in &pages {
            for j in 0..PAGE_SLOTS {
                let i = (p * PAGE_SLOTS + j) as usize;
                put(mem, i, record(i / 3));
            }
        }
        // As `descriptor::sync_heaps` has it: a page's slots made at a time,
        // or with batched syncs a heap's pages' together (`TARPON_SYNC_BATCH`).
        let batched = crate::descriptor::sync_batched();
        let batch_slots = crate::descriptor::sync_batch_slots();
        let sync = |mem: &[u8]| {
            let mut gathered = Vec::new();
            for &p in &pages {
                let (first, last) = (p * PAGE_SLOTS, (p + 1) * PAGE_SLOTS);
                let (b0, b1) = (first as usize * 32, last as usize * 32);
                if batched {
                    host.sync_slots_bytes_gathered(
                        first,
                        last,
                        start,
                        32,
                        start + b0 as u64,
                        &mem[b0..b1],
                        &mut gathered,
                    );
                    if gathered.len() >= batch_slots {
                        host.make_gathered(&mut gathered, start, 32);
                    }
                } else {
                    host.sync_slots_bytes_with(
                        first..last,
                        start,
                        32,
                        start + b0 as u64,
                        &mem[b0..b1],
                        true,
                    );
                }
            }
            host.make_gathered(&mut gathered, start, 32);
        };
        sync(mem);
        let mut change = |mem: &mut [u8]| {
            for &p in &pages {
                for _ in 0..CHANGED {
                    let i = (p * PAGE_SLOTS) as usize + next() % PAGE_SLOTS as usize;
                    let zero = mem[i * 32..i * 32 + 12].iter().all(|&b| b == 0);
                    let rec = if !zero && next() % 3 != 0 {
                        [0; 3]
                    } else {
                        record(next() % 64)
                    };
                    put(mem, i, rec);
                }
            }
        };
        for _ in 0..5 {
            change(mem);
            sync(mem);
        }
        let _ = crate::descriptor::SYNC_STATS
            .each_ref()
            .map(|c| c.swap(0, Ordering::Relaxed));
        let passes: u32 = 20;
        let mut took = std::time::Duration::ZERO;
        for _ in 0..passes {
            change(mem);
            let started = std::time::Instant::now();
            sync(mem);
            took += started.elapsed();
        }
        let st = crate::descriptor::SYNC_STATS
            .each_ref()
            .map(|c| c.swap(0, Ordering::Relaxed));
        let per_page = took.as_secs_f64() * 1e6 / f64::from(passes * PAGES);
        let per_made = took.as_secs_f64() * 1e6 / st[7].max(1) as f64;
        let ms = |us: u64| us as f64 / 1e3 / f64::from(passes);
        let rest = st[6].saturating_sub(st[15] + st[16] + st[17] + st[18] + st[19]);
        let rest = rest.saturating_sub(st[21] + st[22] + st[23]);
        eprintln!(
            "gta-like heap sync (batches of {batch_slots}): {per_page:.1} us a page, {per_made:.2} us a slot made again; per \
             pass {:.0} made in {} batches: unchanged {}, created {}, from a template {}, deferred {}, made null {}; \
             ms a pass: keying {:.2}, prepare {:.2}, loop {:.2}, copy {:.2}, keep {:.2}, noting {:.2}, publishing \
             {:.2}, letting go {:.2}, the rest {:.2}, all making {:.2}, all {:.2}",
            st[7] as f64 / f64::from(passes),
            st[20] / u64::from(passes),
            st[8] / u64::from(passes),
            st[9] / u64::from(passes),
            st[11] / u64::from(passes),
            st[12] / u64::from(passes),
            st[13] / u64::from(passes),
            ms(st[21]),
            ms(st[16]),
            ms(st[17]),
            ms(st[15]),
            ms(st[18]),
            ms(st[19]),
            ms(st[22]),
            ms(st[23]),
            ms(rest),
            ms(st[6]),
            took.as_secs_f64() * 1e3 / f64::from(passes),
        );
    }

    /// A hot heap page at each heap sync (`TARPON_HOT_HEAP_PAGES=1`: every
    /// sync reads it and checks its 2,048 slots; GTA VI's world, mt226:
    /// 9,000 a frame, of whose slots ~6 a page had changed, 11 us a page
    /// reading and checking): today, against `TARPON_HEAP_PAGE_DIFF=1` (only
    /// the slots whose bytes changed since the last sync's read), the page
    /// copied first or compared in place (`TARPON_DIRECT_READS=1`). 256
    /// pages spread over a heap of two million slots, as GTA's; views
    /// forgotten before each sync (the world releases resources every frame,
    /// so the slots' blocks are seldom verified), and with no slot, 1 in 8
    /// pages with 6 slots, and every page with 6 slots changed between syncs:
    /// us a page.
    #[test]
    #[ignore = "times hot heap pages' checks"]
    fn bench_hot_heap_page_checks() {
        const PAGE_SLOTS: u32 = 2_048;
        const HEAP_SLOTS: u32 = 1 << 21;
        const PAGES: u32 = 256;
        const RING: usize = 4 << 20;
        STALE_LEFT.with(|left| left.set(crate::switch::on("TARPON_STALE_LEFT")));
        let Some(host) = HostHeap::new(false, HEAP_SLOTS) else {
            return;
        };
        let ring = private_memory(RING);
        let ring_at = ring.as_ptr() as u64;
        let record = |n: usize| {
            let mut rec = [0u32; 8];
            let address = ring_at + (n % 2048) as u64 * 512;
            let desc = [address as u32, (address >> 32) as u32, 256, 0];
            crate::descriptor::create_cbv(std::ptr::null(), &desc, rec.as_mut_ptr() as u64);
            [rec[0], rec[1], rec[2]]
        };
        let mem = private_memory(HEAP_SLOTS as usize * 32);
        let start = mem.as_ptr() as u64;
        let pages: Vec<u32> = (0..PAGES)
            .map(|p| (p * 977) % (HEAP_SLOTS / PAGE_SLOTS))
            .collect();
        let put = |mem: &mut [u8], i: usize, rec: [u32; 3]| {
            for (k, w) in rec.iter().enumerate() {
                mem[i * 32 + 4 * k..i * 32 + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
        };
        for &p in &pages {
            for j in 0..PAGE_SLOTS {
                let i = (p * PAGE_SLOTS + j) as usize;
                put(mem, i, record(i / 3));
            }
        }
        let mut seed = 0x9e37_79b9_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let page_len = PAGE_SLOTS as usize * 32;
        let mut buf = vec![0u8; page_len];
        let batch = crate::descriptor::sync_batch_slots().max(1);
        // One sync of the pages: today's (0), copied then compared (1),
        // compared in place (2).
        let sync = |mode: u8, snaps: &crate::descriptor::page_diff::Snapshots, buf: &mut [u8]| {
            crate::descriptor::test_views_forgot();
            let mut gathered = Vec::new();
            for &p in &pages {
                let (first, last) = (p * PAGE_SLOTS, (p + 1) * PAGE_SLOTS);
                let at = start as usize + first as usize * 32;
                let mut done = false;
                if mode == 2 {
                    done = snaps.sync_page_in_place(
                        at,
                        at as *const u8,
                        page_len,
                        0,
                        32,
                        |a, b, bytes| {
                            let (f, l) = (first + (a / 32) as u32, first + b.div_ceil(32) as u32);
                            host.sync_slots_bytes_gathered(
                                f,
                                l,
                                start,
                                32,
                                (at + a) as u64,
                                bytes,
                                &mut gathered,
                            );
                        },
                    );
                }
                if !done {
                    let read = if mode == 0 {
                        crate::host::read_into(at as *const u8, buf)
                    } else {
                        crate::host::read_into_direct(at as *const u8, buf)
                    };
                    assert!(read);
                    let bytes: &[u8] = buf;
                    if mode == 0 {
                        host.sync_slots_bytes_gathered(
                            first,
                            last,
                            start,
                            32,
                            at as u64,
                            bytes,
                            &mut gathered,
                        );
                    } else {
                        snaps.sync_page(at, bytes, 0, 32, |a, b| {
                            let (f, l) = (first + (a / 32) as u32, first + b.div_ceil(32) as u32);
                            host.sync_slots_bytes_gathered(
                                f,
                                l,
                                start,
                                32,
                                (at + a) as u64,
                                &bytes[a..b],
                                &mut gathered,
                            );
                        });
                    }
                }
                if gathered.len() >= batch {
                    host.make_gathered(&mut gathered, start, 32);
                }
            }
            host.make_gathered(&mut gathered, start, 32);
        };
        sync(0, &Default::default(), &mut buf);
        eprintln!(
            "hot heap pages at each sync ({PAGES} pages of {PAGE_SLOTS} slots over {HEAP_SLOTS}, views forgotten \
             before each), us a page, making included:"
        );
        for (changed, every) in [(0usize, 1usize), (6, 8), (6, 1)] {
            let mut line = format!("  {changed} slots changed on 1 in {every} pages:");
            for mode in [0u8, 1, 2] {
                let snaps = crate::descriptor::page_diff::Snapshots::default();
                // The snapshots' first read, checked whole.
                if mode > 0 {
                    sync(1, &snaps, &mut buf);
                }
                let passes = 20;
                let mut took = 0.0;
                for _ in 0..passes {
                    for (k, &p) in pages.iter().enumerate() {
                        if k % every != 0 {
                            continue;
                        }
                        for _ in 0..changed {
                            let i = (p * PAGE_SLOTS) as usize + next() % PAGE_SLOTS as usize;
                            let rec = if next() % 3 == 0 {
                                [0; 3]
                            } else {
                                record(next() % 4096)
                            };
                            put(mem, i, rec);
                        }
                    }
                    let started = std::time::Instant::now();
                    sync(mode, &snaps, &mut buf);
                    took += started.elapsed().as_secs_f64() * 1e6;
                }
                let n = f64::from(PAGES) * f64::from(passes);
                line += &format!(
                    " {} {:.2}",
                    ["today", "compared", "compared in place"][mode as usize],
                    took / n
                );
            }
            eprintln!("{line}");
        }
    }

    /// The eviction pass's walk of a heap's held slots ([`HostHeap::evict`])
    /// as a world frame has it (GTA run 72: 10-20 ms a pass that gives
    /// anything up, ~1.5 ms one that gives nothing up): a heap of two
    /// million slots, 1.2 million of them holding one of 9 buffers read in
    /// place (no copy of their own, so each is looked up) and 200,000 one of
    /// 2,000 others, with 15 resources given up a pass, 3 slots each. Then
    /// what the index of `TARPON_EVICT_INDEX=1` costs heap syncs: 40,000
    /// slots let go of and made again a pass, as a world frame's syncs make
    /// them. `run-metal.sh bench_evict_walk --ignored --nocapture`.
    #[test]
    #[ignore = "times the eviction pass's walk of a heap"]
    fn bench_evict_walk() {
        const HEAP_SLOTS: u32 = 1 << 21;
        const HELD: u32 = 1_400_000;
        const PASSES: u32 = 10;
        let Some(host) = host() else {
            return; // no host GPU
        };
        let buffer = || {
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: a plain committed buffer with an output slot here.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: 256,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut buffer,
                    )
                    .unwrap();
            }
            buffer.unwrap()
        };
        let in_place: Vec<ID3D12Resource> = (0..9).map(|_| buffer()).collect();
        let others: Vec<ID3D12Resource> = (0..2_000).map(|_| buffer()).collect();
        let raw = |r: &ID3D12Resource| windows::core::Interface::as_raw(r) as usize;
        for indexed in [false, true] {
            TEST_EVICT_INDEX.with(|i| i.set(Some(indexed)));
            let heap = HostHeap::new(false, HEAP_SLOTS);
            TEST_EVICT_INDEX.with(|i| i.set(None));
            let Some(heap) = heap else {
                return;
            };
            let slot =
                |i: u32| (u64::from(i) * u64::from(HEAP_SLOTS - 64) / u64::from(HELD)) as u32;
            let mut retired = Vec::new();
            let held: Vec<(u32, Kept)> = (0..HELD)
                .map(|i| {
                    let r = if i % 7 == 0 {
                        &others[i as usize % others.len()]
                    } else {
                        &in_place[i as usize % 9]
                    };
                    (slot(i), Some((r.clone(), None)))
                })
                .collect();
            heap.keep_batch(held, &mut retired);
            retired.clear();
            let mut walk = std::time::Duration::ZERO;
            for pass in 0..PASSES {
                let gone: Vec<ID3D12Resource> = (0..15).map(|_| buffer()).collect();
                for (k, r) in gone.iter().enumerate() {
                    for j in 0..3 {
                        heap.keep(
                            slot((pass * 45 + k as u32 * 3 + j) * 997 % HELD) + 1,
                            Some((r.clone(), None)),
                        );
                    }
                }
                let set: std::collections::HashSet<usize> = gone.iter().map(raw).collect();
                let started = std::time::Instant::now();
                heap.evict(&set);
                walk += started.elapsed();
                let kept = heap.kept.lock().unwrap();
                assert!(
                    kept.iter().all(|(_, k)| !set.contains(&raw(&k.0))),
                    "every slot of them nulled"
                );
            }
            // A world frame's syncs: 40,000 slots made null and made again.
            let mut moves = std::time::Duration::ZERO;
            for pass in 0..PASSES {
                let slots: Vec<u32> = (0..40_000u32)
                    .map(|k| slot((pass * 40_000 + k) * 31 % HELD))
                    .collect();
                let started = std::time::Instant::now();
                heap.keep_batch(slots.iter().map(|&s| (s, None)).collect(), &mut retired);
                heap.keep_batch(
                    slots
                        .iter()
                        .map(|&s| (s, Some((in_place[s as usize % 9].clone(), None))))
                        .collect(),
                    &mut retired,
                );
                moves += started.elapsed();
                retired.clear();
            }
            eprintln!(
                "eviction walk (TARPON_EVICT_INDEX={}): {:.2} ms a pass giving up 15 resources among {HELD} held \
                 slots; 40,000 slots let go of and made again: {:.2} ms a pass",
                u8::from(indexed),
                walk.as_secs_f64() * 1e3 / f64::from(PASSES),
                moves.as_secs_f64() * 1e3 / f64::from(PASSES),
            );
        }
    }

    #[test]
    fn the_view_probe_counts_descriptors_an_earlier_sync_created() {
        // Keys no other test makes (generation 0xffff_fff0..).
        let keys: Vec<u64> = (0..4).map(|i| (0xffff_fff0u64 + i) << 32 | 7).collect();
        assert_eq!(crate::descriptor::seen_before(&keys[..2]), 0);
        assert_eq!(
            crate::descriptor::seen_before(&keys),
            2,
            "the first two again"
        );
    }

    /// What a 12-byte read through the kernel costs (one a slot made
    /// again, `mirror_synced_batch`) against reading the page once.
    #[test]
    #[ignore = "times kernel reads of heap records"]
    fn bench_record_reads() {
        let mem = private_memory(1 << 16);
        let rounds = 100_000;
        let mut raw = [0u8; 12];
        let started = std::time::Instant::now();
        for i in 0..rounds {
            assert!(crate::host::read_into(
                mem[(i % 2048) * 32..].as_ptr(),
                &mut raw
            ));
        }
        let each = started.elapsed().as_secs_f64() * 1e6 / rounds as f64;
        let mut page = vec![0u8; 1 << 16];
        let started = std::time::Instant::now();
        for _ in 0..1000 {
            assert!(crate::host::read_into(mem.as_ptr(), &mut page));
        }
        let whole = started.elapsed().as_secs_f64() * 1e6 / 1000.0;
        eprintln!("12-byte kernel read {each:.2} us; a 64 KiB page {whole:.1} us (2,048 records)");
    }

    /// What syncing a heap page the title rewrote with the same records
    /// costs (every slot scanned, none stale), against comparing the page
    /// with its bytes from the last sync. `cargo test --release -p
    /// tarpon-gpu --lib bench_unchanged_page -- --ignored --nocapture`.
    #[test]
    #[ignore = "times a sync of unchanged heap pages"]
    fn bench_unchanged_page_scan_vs_compare() {
        const SLOTS: u32 = 65_536;
        const PAGE_SLOTS: u32 = 2_048;
        let Some(host) = HostHeap::new(false, SLOTS) else {
            return;
        };
        let srv_desc = [62u32, 1, 0x1688, 0, 0, 0, 256, 0, 0, 0];
        let records: Vec<[u32; 3]> = (0..64)
            .map(|_| {
                let b = crate::resource::test_buffer(256);
                let (ptr, len) = crate::resource::buffer_bytes(b).expect("buffer bytes");
                crate::shadow::register(b as usize, ptr as u64, len);
                let mut rec = [0u32; 3];
                crate::descriptor::create_srv(
                    std::ptr::null(),
                    b,
                    &srv_desc,
                    rec.as_mut_ptr() as u64,
                );
                rec
            })
            .collect();
        let mem = private_memory(SLOTS as usize * 32);
        for i in 0..SLOTS as usize {
            let rec = records[i % records.len()];
            for (k, w) in rec.iter().enumerate() {
                mem[i * 32 + 4 * k..i * 32 + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        let start = mem.as_ptr() as u64;
        let sync = |host: &HostHeap| {
            for p in 0..SLOTS / PAGE_SLOTS {
                let (first, last) = (p * PAGE_SLOTS, (p + 1) * PAGE_SLOTS);
                let (b0, b1) = (first as usize * 32, last as usize * 32);
                host.sync_slots_bytes_with(
                    first..last,
                    start,
                    32,
                    start + b0 as u64,
                    &mem[b0..b1],
                    true,
                );
            }
        };
        sync(&host);
        let pages = (SLOTS / PAGE_SLOTS) as usize;
        let rounds = 20;
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            sync(&host);
        }
        let scan = started.elapsed().as_secs_f64() * 1e6 / (rounds * pages) as f64;
        let saved = mem.to_vec();
        let started = std::time::Instant::now();
        let mut same = 0;
        for _ in 0..rounds {
            for p in 0..pages {
                let r = p * 65_536..(p + 1) * 65_536;
                same += usize::from(std::hint::black_box(&mem[r.clone()]) == &saved[r]);
            }
        }
        let compare = started.elapsed().as_secs_f64() * 1e6 / (rounds * pages) as f64;
        assert_eq!(same, rounds * pages);
        eprintln!(
            "unchanged 64 KiB heap page ({PAGE_SLOTS} slots): scan {scan:.1} us, compare {compare:.1} us"
        );
    }

    #[test]
    fn bench_sync_slots_1_5m_fast_vs_legacy() {
        const SLOTS: u32 = 65_536; // 32 x 64 KiB pages (2,048 32-byte slots/page)
        const PASSES: usize = 23; // 23 * 65,536 = 1,507,328 slots scanned
        const PAGE_SLOTS: u32 = 2_048;

        let Some(host_legacy) = HostHeap::new(false, SLOTS) else {
            return;
        };
        let Some(host_fast) = HostHeap::new(false, SLOTS) else {
            return;
        };

        // Valid R8_UINT buffer SRV covering all 256 bytes (word 6 = NumElements).
        let srv_desc = [62u32, 1, 0x1688, 0, 0, 0, 256, 0, 0, 0];

        // 150 distinct buffer resources (10x duplication across active/stale slots),
        // registered with shadow so every buffer SRV creates a real D3D12 view + bindless hull.
        let make_shadowed_buffer = || {
            let b = crate::resource::test_buffer(256);
            let (ptr, len) = crate::resource::buffer_bytes(b).expect("buffer bytes");
            crate::shadow::register(b as usize, ptr as u64, len);
            b
        };
        let buffers: Vec<_> = (0..150).map(|_| make_shadowed_buffer()).collect();
        // Extra resource forgotten after benchmark to verify Views/HostHeap invalidation.
        let ephemeral = make_shadowed_buffer();

        let tex_addr = private_memory(1 << 16).as_ptr() as u64;
        let tex_words: [u32; 14] = [3, 0, 0, 0, 4, 0, 1, 1 | 1 << 16, 28, 1, 0, 0x100, 0, 0];
        let mut placed_records: Vec<[u32; 3]> = Vec::with_capacity(40);
        for k in 0..40u64 {
            let mut view = [0u32; 16];
            view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
            let addr = tex_addr + k * 256;
            (view[10], view[11]) = (addr as u32, (addr >> 32) as u32);
            let mut rec = [0u32; 3];
            crate::descriptor::create_placed_srv(
                std::ptr::null(),
                &tex_words,
                &view,
                rec.as_mut_ptr() as u64,
            );
            placed_records.push(rec);
        }

        let mut buf_records: Vec<[u32; 3]> = Vec::with_capacity(buffers.len());
        for &b in &buffers {
            let mut rec = [0u32; 3];
            crate::descriptor::create_srv(std::ptr::null(), b, &srv_desc, rec.as_mut_ptr() as u64);
            buf_records.push(rec);
        }
        let mut eph_record = [0u32; 3];
        crate::descriptor::create_srv(
            std::ptr::null(),
            ephemeral,
            &srv_desc,
            eph_record.as_mut_ptr() as u64,
        );

        let write_rec = |mem: &mut [u8], slot: usize, rec: [u32; 3]| {
            let off = slot * 32;
            mem[off..off + 4].copy_from_slice(&rec[0].to_le_bytes());
            mem[off + 4..off + 8].copy_from_slice(&rec[1].to_le_bytes());
            mem[off + 8..off + 12].copy_from_slice(&rec[2].to_le_bytes());
        };

        let build_heap = || {
            let mem = private_memory(SLOTS as usize * 32);
            // 10,000 steady-state buffer views (real host SRVs), 20,000 steady-state
            // placed-texture-left-null slots (ready == 0, synced == key), 16 ephemeral
            // slots, remainder empty.
            for i in 0..10_000usize {
                write_rec(mem, i, buf_records[i % 75]);
            }
            for i in 0..20_000usize {
                write_rec(mem, 12_288 + i, placed_records[i % 20]);
            }
            for i in 0..16usize {
                write_rec(mem, 34_816 + i, eph_record);
            }
            mem
        };

        let mem_legacy = build_heap();
        let mem_fast = build_heap();

        let sync_all_pages = |host: &HostHeap, mem: &[u8], fast: bool| {
            let start = mem.as_ptr() as u64;
            for p in 0..(SLOTS / PAGE_SLOTS) {
                let first = p * PAGE_SLOTS;
                let last = first + PAGE_SLOTS;
                let byte_start = first as usize * 32;
                let byte_end = last as usize * 32;
                host.sync_slots_bytes_with(
                    first..last,
                    start,
                    32,
                    start + byte_start as u64,
                    &mem[byte_start..byte_end],
                    fast,
                );
            }
        };

        // Initial warm sync so steady-state slots (including 20,000 placed-left-null) are populated.
        sync_all_pages(&host_legacy, mem_legacy, false);
        sync_all_pages(&host_fast, mem_fast, true);
        assert!(
            host_fast.kept(0),
            "benchmark buffer SRVs are real host views"
        );
        assert!(
            !host_fast.kept(12_288),
            "placed textures remain null on sync"
        );

        // Mutate ~1,700 slots/pass (740 real buffer views of 75 keys + 960 placed-null/cleared)
        // across 23 passes = ~39,100 stale slots + 1,507,328 total scanned slots.
        let mutate_pass = |mem: &mut [u8], pass: usize| {
            let toggle = pass & 1;
            for j in 0..740usize {
                write_rec(mem, 40_960 + j, buf_records[toggle * 75 + (j % 75)]);
            }
            for j in 0..960usize {
                let rec = if toggle == 0 {
                    placed_records[20 + (j % 20)]
                } else {
                    [0, 0, 0]
                };
                write_rec(mem, 45_056 + j, rec);
            }
        };

        // Two extra resources whose views are forgotten mid-run so each pass
        // exercises a real `VIEWS_FORGOT` epoch bump without affecting live slots.
        let bump_legacy = crate::resource::test_buffer(256);
        let bump_fast = crate::resource::test_buffer(256);
        for &r in &[bump_legacy, bump_fast] {
            let mut scratch = [0u32; 4];
            crate::descriptor::create_srv(
                std::ptr::null(),
                r,
                &srv_desc,
                scratch.as_mut_ptr() as u64,
            );
        }

        // Run legacy across 23 passes (1.5M scanned + ~39k stale) with a mid-run forget() epoch bump.
        let t_legacy = std::time::Instant::now();
        for pass in 0..PASSES {
            mutate_pass(mem_legacy, pass);
            if pass == PASSES / 2 {
                crate::descriptor::forget(bump_legacy as usize);
            }
            sync_all_pages(&host_legacy, mem_legacy, false);
        }
        let legacy_ms = t_legacy.elapsed().as_secs_f64() * 1000.0;

        // Run fast across identical 23 passes (1.5M scanned + ~39k stale) with identical forget() epoch bump.
        let t_fast = std::time::Instant::now();
        for pass in 0..PASSES {
            mutate_pass(mem_fast, pass);
            if pass == PASSES / 2 {
                crate::descriptor::forget(bump_fast as usize);
            }
            sync_all_pages(&host_fast, mem_fast, true);
        }
        let fast_ms = t_fast.elapsed().as_secs_f64() * 1000.0;

        // Both heaps' memory took the same writes: records that differ were
        // written by something else, and the heaps' states differ with them.
        if let Some(i) = mem_fast
            .chunks(32)
            .zip(mem_legacy.chunks(32))
            .position(|(f, l)| f != l)
        {
            panic!(
                "slot {i}'s record changed behind the bench: {:?} (fast) vs {:?} (legacy)",
                &mem_fast[i * 32..i * 32 + 12],
                &mem_legacy[i * 32..i * 32 + 12]
            );
        }

        // Verify identical final made/kept state across all 65,536 slots.
        for i in 0..SLOTS {
            assert_eq!(
                host_fast.made(i),
                host_legacy.made(i),
                "made mismatch at slot {i}"
            );
            assert_eq!(
                host_fast.kept(i),
                host_legacy.kept(i),
                "kept mismatch at slot {i}"
            );
        }

        // Now actually forget ephemeral and verify both clear slots 34,816..34,832.
        crate::descriptor::forget(ephemeral as usize);
        sync_all_pages(&host_legacy, mem_legacy, false);
        sync_all_pages(&host_fast, mem_fast, true);
        for i in 34_816..34_832u32 {
            assert!(!host_legacy.made(i));
            assert!(!host_fast.made(i));
            assert!(!host_fast.kept(i));
        }

        let speedup = legacy_ms / fast_ms.max(0.001);
        eprintln!(
            "bench_sync_slots_1_5m_fast_vs_legacy: slots={} stale=~39100 legacy={:.2}ms fast={:.2}ms speedup={:.2}x",
            SLOTS as usize * PASSES,
            legacy_ms,
            fast_ms,
            speedup
        );

        crate::object::release(bump_legacy);
        crate::object::release(bump_fast);
        crate::object::release(ephemeral);
        for b in buffers {
            crate::object::release(b);
        }
    }

    /// Mismatched descriptor kinds (a sampler record in a CBV/SRV/UAV heap or
    /// a CBV/SRV record in a sampler heap) must be cleared/skipped instead of
    /// calling `CreateSampler` / `CreateShaderResourceView` on the wrong heap
    /// handle type.
    #[test]
    fn mismatched_heap_kind_views_are_cleared_not_created() {
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Some(view_heap) = HostHeap::new(false, 4) else {
            return;
        };
        let Some(sampler_heap) = HostHeap::new(true, 4) else {
            return;
        };
        let null = std::ptr::null();
        let sampler_desc: [u32; 13] = [21, 3, 3, 3, 0, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff, 0];
        let mut console_sampler = [0u32; 27];
        console_sampler[6..9].copy_from_slice(&[3, 3, 3]);

        // View heap: valid view in slot 0, then overwritten with sampler records.
        let mut view_slots = [[0u32; 8]; 4];
        let v0 = view_slots[0].as_mut_ptr() as u64;
        let v1 = view_slots[1].as_mut_ptr() as u64;
        crate::descriptor::create_cbv(null, &[0, 0, 256, 0], v0);
        assert!(view_heap.mirror(0, v0, false).is_some());
        assert!(view_heap.made(0));
        assert!(view_heap.made_is_nonzero(0));

        crate::descriptor::create_sampler(null, &sampler_desc, v0);
        assert!(view_heap.mirror(0, v0, false).is_none());
        assert!(!view_heap.made(0));
        assert!(!view_heap.made_is_nonzero(0));

        crate::descriptor::create_sampler_x(null, &console_sampler, v1);
        assert!(view_heap.mirror(1, v1, true).is_none());
        assert!(!view_heap.made(1));

        let dyn_slot = view_heap.dynamic(1).expect("a dynamic slot");
        view_heap.make_at(dyn_slot, &View::Sampler(sampler_desc));
        assert!(!view_heap.kept(dyn_slot));
        view_heap.release(view_heap.id(), dyn_slot, 1);

        // Sampler heap: valid sampler in slot 0, then overwritten with CBV/SRV records.
        let mut sampler_slots = [[0u32; 4]; 4];
        let s0 = sampler_slots[0].as_mut_ptr() as u64;
        let s1 = sampler_slots[1].as_mut_ptr() as u64;
        crate::descriptor::create_sampler(null, &sampler_desc, s0);
        assert!(sampler_heap.mirror(0, s0, false).is_some());
        assert!(sampler_heap.made(0));
        assert!(sampler_heap.made_is_nonzero(0));

        crate::descriptor::create_cbv(null, &[0, 0, 256, 0], s0);
        assert!(sampler_heap.mirror(0, s0, false).is_none());
        assert!(!sampler_heap.made(0));
        assert!(!sampler_heap.made_is_nonzero(0));

        crate::descriptor::create_srv(null, null, std::ptr::null(), s1);
        assert!(sampler_heap.mirror(1, s1, true).is_none());
        assert!(!sampler_heap.made(1));

        // SAFETY: plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// The unsigned twin of a 16-bit float or signed format has its layout,
    /// and only buffer views in such a format are shown as another view.
    #[test]
    fn only_16_bit_float_and_signed_buffer_views_get_an_unsigned_twin() {
        for (format, unsigned) in [(10, 12), (14, 12), (34, 36), (38, 36), (54, 57), (59, 57)] {
            assert_eq!(half_format(format), Some(unsigned));
            assert_eq!(
                crate::resource::element(format),
                crate::resource::element(unsigned),
                "format {format}"
            );
        }
        // The unsigned formats themselves, normalised 16-bit formats, and
        // wider and narrower ones.
        for other in [0, 12, 36, 57, 11, 13, 35, 37, 56, 58, 42, 17, 30, 61] {
            assert_eq!(half_format(other), None, "format {other}");
        }
        const BUFFER: u32 = 1;
        let words = |format: u32, dimension: u32| [format, dimension, 5768, 0, 0, 0, 64, 0, 0, 0];
        // R16G16B16A16_FLOAT: a buffer of halves a program moves as they are.
        assert_eq!(
            half_view(&View::Unordered(7, 0, Some(words(10, BUFFER)))),
            Some(View::Unordered(7, 0, Some(words(12, BUFFER))))
        );
        assert_eq!(
            half_view(&View::Shader(7, Some(words(54, BUFFER)))),
            Some(View::Shader(7, Some(words(57, BUFFER))))
        );
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&words(38, BUFFER));
        placed[10] = 0x1234_0000;
        let mut twin = placed;
        twin[0] = 36;
        let memory = [BUFFER, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        assert_eq!(
            half_view(&View::Placed(true, memory, placed)),
            Some(View::Placed(true, memory, twin))
        );
        // Unsigned 16-bit buffers, texture views (dimension 4: 2D), views
        // without a description, and constant buffers keep their own view.
        assert_eq!(
            half_view(&View::Unordered(7, 0, Some(words(12, BUFFER)))),
            None
        );
        assert_eq!(half_view(&View::Shader(7, Some(words(57, BUFFER)))), None);
        assert_eq!(half_view(&View::Unordered(7, 0, Some(words(10, 4)))), None);
        assert_eq!(half_view(&View::Shader(7, None)), None);
        assert_eq!(half_view(&View::Constant(0x1000, 256)), None);
    }

    /// Buffer views whose values the console would convert to and from halves
    /// are reported by `half_inexact`; 16-bit formats and narrow unsigned
    /// integer formats are not.
    #[test]
    fn views_whose_values_the_console_would_convert_are_named() {
        const BUFFER: u32 = 1;
        let words = |format: u32, dimension: u32| [format, dimension, 5768, 0, 0, 0, 64, 0, 0, 0];
        for exact in [10, 12, 14, 34, 36, 38, 54, 57, 59, 25, 30, 50, 62] {
            let view = View::Unordered(7, 0, Some(words(exact, BUFFER)));
            assert_eq!(half_inexact(&view), None, "format {exact}");
        }
        for inexact in [41, 42, 11, 28, 64, 0] {
            let view = View::Shader(7, Some(words(inexact, BUFFER)));
            assert_eq!(half_inexact(&view), Some(inexact));
        }
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&words(41, BUFFER));
        let memory = [BUFFER, 0, 0, 0, 512, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
        assert_eq!(half_inexact(&View::Placed(true, memory, placed)), Some(41));
        // Not a buffer view.
        assert_eq!(half_inexact(&View::Shader(7, Some(words(41, 4)))), None);
        assert_eq!(half_inexact(&View::Constant(0x1000, 256)), None);
    }

    /// Moving all 65,536 16-bit patterns through an `R16G16B16A16_UINT`
    /// buffer view (the unsigned twin `half_view` gives a 16-bit float view)
    /// preserves every pattern bit-exactly when accessed as unsigned integers.
    #[test]
    fn halves_cross_an_unsigned_buffer_view_unchanged() {
        const MOVES: &str = r#"
RWBuffer<uint4> from : register(u0);
RWBuffer<uint4> to : register(u1);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint4 h = from[id.x] & 0xffff;
    uint low = h.x | h.y << 16;
    uint high = h.z | h.w << 16;
    to[id.x] = uint4(low & 0xffff, low >> 16, high & 0xffff, high >> 16);
}
"#;
        const ELEMENTS: usize = 1 << 14;
        const BYTES: u64 = ELEMENTS as u64 * 8;
        const UNSIGNED: u32 = 12; // R16G16B16A16_UINT
        let Some(host) = host() else {
            return; // no host GPU
        };
        assert_eq!(half_format(10), Some(UNSIGNED));
        let uav_range = [crate::compute::uav(0, 2)];
        let (root, pso) = crate::compute::pipeline(
            MOVES,
            windows::core::s!("half_views_test"),
            0,
            &[crate::compute::Param::Table(&uav_range)],
        )
        .expect("half-views compute pipeline");
        let heap: ID3D12DescriptorHeap = {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            // SAFETY: plain heap creation.
            unsafe { host.device.CreateDescriptorHeap(&desc) }.expect("a view heap")
        };
        let (from, filled) = host.shared_buffer(BYTES).expect("a buffer");
        let (to, result) = host.shared_buffer(BYTES).expect("a buffer");
        // SAFETY: both mappings hold `BYTES` bytes; the views are of live
        // buffers in slots of the heap made above; an open list.
        let unsigned = unsafe {
            let filled = std::slice::from_raw_parts_mut(filled.cast::<u16>(), ELEMENTS * 4);
            for (pattern, half) in filled.iter_mut().enumerate() {
                *half = pattern as u16;
            }
            std::ptr::write_bytes(result, 0xee, BYTES as usize);
            let view = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT(UNSIGNED as i32),
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        NumElements: ELEMENTS as u32,
                        ..Default::default()
                    },
                },
            };
            let start = heap.GetCPUDescriptorHandleForHeapStart();
            let step = host
                .device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize;
            host.device.CreateUnorderedAccessView(
                &from,
                None::<&ID3D12Resource>,
                Some(&view),
                start,
            );
            let second = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + step,
            };
            host.device.CreateUnorderedAccessView(
                &to,
                None::<&ID3D12Resource>,
                Some(&view),
                second,
            );
            let list = host.new_list().expect("a host list");
            list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list
                .SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
            list.list.Dispatch(ELEMENTS as u32 / 64, 1, 1);
            list.close();
            host.execute(&[&list]);
            assert!(
                host.device.GetDeviceRemovedReason().is_ok(),
                "the device, after views in format {UNSIGNED}"
            );
            let result = std::slice::from_raw_parts(result.cast::<u16>(), ELEMENTS * 4);
            (0..=u16::MAX)
                .filter(|&p| result[usize::from(p)] == p)
                .count()
        };
        assert_eq!(
            unsigned, 65_536,
            "patterns unchanged, moved as unsigned integers"
        );
    }

    /// End-to-end test of [`buffer_srv`] converting a structured buffer SRV
    /// (`StructureByteStride = 680`, starting at `FirstElement = 1` = `+680`
    /// bytes, `8 mod 16`) into a raw SRV and reading it through a translated
    /// DXIL compute shader via MUBUF raw byte offset (`0xC4`), SMEM scalar
    /// byte offset (`0xC4`), and MUBUF structured element+field (`[2] + 12`).
    #[test]
    fn structured_buffer_srv_made_raw_reads_byte_and_element_offsets() {
        use crate::pipeline::{Shader, Translated, host::HostPipeline};
        use tarpon_shader::native::{ComputeIo, StageIo};
        use tarpon_shader::{
            Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource,
            emit, io, ir, resource, structure,
        };

        let Some(host) = host() else {
            return;
        };
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_6,
        };
        // SAFETY: valid feature support query.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut sm).cast(),
                size_of_val(&sm) as u32,
            )
        };
        if ok.is_err() || sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
            return;
        }

        let code_words: &[u32] = &[
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (SRV slot 0)
            0xBE86_0301, // s_mov_b32 s6, s1
            0xBE87_0380, // s_mov_b32 s7, 0
            0xF408_0303,
            0xFA00_0000, // s_load_dwordx4 s[12:15], s[6:7], 0x0 (UAV slot 1)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF420_0404,
            0xFA00_00C4, // s_buffer_load_dword s16, s[8:11], 0xC4
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E08_0210, // v_mov_b32 v4, s16
            0xE030_00C4,
            0x8002_0100, // buffer_load_dword v1, off, s[8:11], 0 offset:196
            0x7E04_0282, // v_mov_b32 v2, 2
            0xE030_200C,
            0x8002_0302, // buffer_load_dword v3, v2, s[8:11], 0 idxen offset:12
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xE070_0000,
            0x8003_0100, // buffer_store_dword v1, off, s[12:15], 0 offset:0
            0xE070_0004,
            0x8003_0400, // buffer_store_dword v4, off, s[12:15], 0 offset:4
            0xE070_0008,
            0x8003_0300, // buffer_store_dword v3, off, s[12:15], 0 offset:8
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: (0..2)
                .map(|slot| RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: slot,
                    slot,
                })
                .collect(),
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 680,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 1,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [1, 1, 1],
            }),
            code: code_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut container = vec![0; 32];
        container[..4].copy_from_slice(b"DXBC");
        container[20..24].copy_from_slice(&1u32.to_le_bytes());
        container[24..28].copy_from_slice(&32u32.to_le_bytes());
        let c = Container::parse(&container).unwrap();
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let hs = emit::emit(&c, &native, &p, &st, &io, &res).unwrap();
        let ud_spec = hs.user_data.clone();
        let shader = Shader::for_test(
            "compute",
            Translated {
                host: hs,
                used: native.used,
                used_written: Vec::new(),
                write_unknown: true,
                threads: None,
            },
        );
        let Some(hp) = HostPipeline::new(&[shader], None, |_, _| {}) else {
            panic!("synthetic structured-SRV pipeline");
        };

        // Allocate 8 KiB of title memory (2048 dwords) filled with distinct words.
        let bytes_len = 8192usize;
        let mut backing: Vec<u32> = (0..(bytes_len / 4) as u32)
            .map(|i| 0x2000_0000 + i)
            .collect();
        let mem = backing.as_mut_ptr();
        crate::shadow::register(mem as usize, mem as u64, bytes_len as u64);

        // SAFETY: shader-visible heap with 2 slots.
        let d3d_heap: ID3D12DescriptorHeap = unsafe {
            host.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap()
        };
        // SAFETY: live descriptor heap.
        let cpu = unsafe { d3d_heap.GetCPUDescriptorHandleForHeapStart() };
        // SAFETY: plain device query.
        let step = unsafe {
            host.device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        } as usize;

        // Structured SRV: stride = 680, FirstElement = 1 (+680B = +170 dwords), NumElements = 4.
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 1,
                    NumElements: 4,
                    StructureByteStride: 680,
                    Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        let _kept = buffer_srv(mem as u64, bytes_len as u64, srv_desc, cpu)
            .expect("buffer_srv succeeds")
            .expect("holds shadow buffer");

        let list = host.new_list().unwrap();
        let shadow = crate::shadow::find(mem as u64, bytes_len as u64).expect("registered shadow");
        shadow.refresh(&list, mem as u64, bytes_len as u64);

        let mut uav_buf: Option<ID3D12Resource> = None;
        // SAFETY: valid default UAV buffer description.
        unsafe {
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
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
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut uav_buf,
                )
                .unwrap();
        }
        let uav_buf = uav_buf.unwrap();
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: 8,
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        // SAFETY: valid UAV slot 1.
        unsafe {
            host.device.CreateUnorderedAccessView(
                &uav_buf,
                None,
                Some(&uav_desc),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: cpu.ptr + step,
                },
            );
        }

        let mut ud = vec![0u32; hp.stages[0].user_data.map_or(1, |(_, n)| n as usize)];
        for u in &ud_spec {
            ud[u.index as usize] = 32 * u32::from(u.slot);
        }
        let (readback, rb_ptr) = list.readback(host, 256).unwrap();
        // SAFETY: open list with heap, root signature, constants, and PSO bound.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(d3d_heap.clone())]);
            list.list.SetComputeRootSignature(&hp.root);
            list.list
                .SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.list.SetPipelineState(&hp.pso);
            list.list.Dispatch(1, 1, 1);
            crate::backend::HostCommands::buffer_barrier(
                &list,
                &uav_buf,
                crate::backend::BufferState::UnorderedAccess,
                crate::backend::BufferState::CopySource,
            );
            crate::backend::HostCommands::copy_whole_buffer(&list, &readback, &uav_buf);
        }
        list.close();
        host.execute(&[&list]);

        // SAFETY: GPU execution finished; read 3 dwords from mapped readback.
        let got = unsafe { *rb_ptr.cast::<[u32; 3]>() };
        // SAFETY: plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        crate::shadow::unregister(mem as usize, mem as u64);
        drop(backing);

        let expected = [
            0x2000_0000 + 170 + 49,  // MUBUF raw @ 0xC4
            0x2000_0000 + 170 + 49,  // SMEM scalar raw @ 0xC4
            0x2000_0000 + 170 + 343, // MUBUF structured [2] + 12
        ];
        assert_eq!(got, expected);
    }

    /// End-to-end test that structured SRVs and (under Wine) structured UAVs
    /// placed at a 256-byte-aligned offset that is NOT a multiple of their
    /// `StructureByteStride` (`680`) reuse the parent buffer's host shadow
    /// without allocating an `exact()` copy (`buffer_srv`, `buffer_uav`,
    /// `quick::resolve_buffer`, and `view_copy` all agree), and that raw loads,
    /// structured loads, raw stores, structured stores, and structured atomics
    /// all read and write the exact expected offsets inside the parent buffer.
    #[test]
    fn structured_srv_and_uav_at_unaligned_stride_offset_reuse_parent_shadow() {
        use crate::pipeline::{Shader, Translated, host::HostPipeline};
        use tarpon_shader::native::{ComputeIo, StageIo};
        use tarpon_shader::{
            Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource,
            emit, io, ir, resource, structure,
        };
        use windows::core::Interface;

        let Some(host) = host() else {
            return;
        };
        let mut sm = D3D12_FEATURE_DATA_SHADER_MODEL {
            HighestShaderModel: D3D_SHADER_MODEL_6_6,
        };
        // SAFETY: valid feature support query.
        let ok = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut sm).cast(),
                size_of_val(&sm) as u32,
            )
        };
        if ok.is_err() || sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
            return;
        }

        // Shader: reads SRV (stride 680) via raw MUBUF @ 0xC4, SMEM @ 0xC4,
        // and structured [2]+12; writes UAV (stride 680) via raw MUBUF @ 0xC4,
        // raw MUBUF @ 0xC8 (SMEM value), structured [2]+12, and structured
        // buffer_atomic_add(+7) at [1]+8.
        let code_words: &[u32] = &[
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (SRV slot 0)
            0xBE86_0301, // s_mov_b32 s6, s1
            0xBE87_0380, // s_mov_b32 s7, 0
            0xF408_0303,
            0xFA00_0000, // s_load_dwordx4 s[12:15], s[6:7], 0x0 (UAV slot 1)
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF420_0404,
            0xFA00_00C4, // s_buffer_load_dword s16, s[8:11], 0xC4
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0x7E08_0210, // v_mov_b32 v4, s16
            0xE030_00C4,
            0x8002_0100, // buffer_load_dword v1, off, s[8:11], 0 offset:0xC4
            0x7E04_0282, // v_mov_b32 v2, 2
            0xE030_200C,
            0x8002_0302, // buffer_load_dword v3, v2, s[8:11], 0 idxen offset:12
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0xE070_00C4,
            0x8003_0100, // buffer_store_dword v1, off, s[12:15], 0 offset:0xC4
            0xE070_00C8,
            0x8003_0400, // buffer_store_dword v4, off, s[12:15], 0 offset:0xC8
            0xE070_200C,
            0x8003_0302, // buffer_store_dword v3, v2, s[12:15], 0 idxen offset:12
            0x7E0A_0287, // v_mov_b32 v5, 7
            0x7E0C_0281, // v_mov_b32 v6, 1
            0xE0C8_2008,
            0x8003_0506, // buffer_atomic_add v5, v6, s[12:15], 0 idxen offset:8
            0xBF81_0000, // s_endpgm
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: (0..2)
                .map(|slot| RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: slot,
                    slot,
                })
                .collect(),
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 680,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 680,
                    dwords: 4,
                    user_data: 1,
                    slot: 1,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [1, 1, 1],
            }),
            code: code_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let mut container = vec![0; 32];
        container[..4].copy_from_slice(b"DXBC");
        container[20..24].copy_from_slice(&1u32.to_le_bytes());
        container[24..28].copy_from_slice(&32u32.to_le_bytes());
        let c = Container::parse(&container).unwrap();
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let hs = emit::emit(&c, &native, &p, &st, &io, &res).unwrap();
        let ud_spec = hs.user_data.clone();
        let shader = Shader::for_test(
            "compute",
            Translated {
                host: hs,
                used: native.used,
                used_written: Vec::new(),
                write_unknown: true,
                threads: None,
            },
        );
        let Some(hp) = HostPipeline::new(&[shader], None, |_, _| {}) else {
            panic!("synthetic structured-SRV/UAV pipeline");
        };

        // 16 KiB parent buffer; SRV starts at +256B and UAV starts at +4352B
        // (both 256-byte aligned, neither a multiple of stride 680).
        const BYTES_LEN: usize = 16384;
        const SRV_OFF: usize = 256;
        const UAV_OFF: usize = 4352;
        const STRIDE: u32 = 680;
        const COUNT: u32 = 4;
        let mut backing: Vec<u32> = (0..(BYTES_LEN / 4) as u32)
            .map(|i| 0x3000_0000 + i)
            .collect();
        let mem = backing.as_mut_ptr();
        crate::shadow::register(mem as usize, mem as u64, BYTES_LEN as u64);
        let parent_shadow =
            crate::shadow::find(mem as u64, BYTES_LEN as u64).expect("registered parent shadow");

        // Verify `view_copy` and `quick::resolve` agree with `buffer_srv`
        // and `buffer_uav` on reusing `parent_shadow` (no `exact()` copy).
        let srv_addr = mem as u64 + SRV_OFF as u64;
        let uav_addr = mem as u64 + UAV_OFF as u64;
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: COUNT,
                    StructureByteStride: STRIDE,
                    Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    FirstElement: 0,
                    NumElements: COUNT,
                    StructureByteStride: STRIDE,
                    CounterOffsetInBytes: 0,
                    Flags: D3D12_BUFFER_UAV_FLAG_NONE,
                },
            },
        };
        let mut placed_srv_words = [0u32; 16];
        // SAFETY: `D3D12_SHADER_RESOURCE_VIEW_DESC` is 40 bytes (10 `u32`s) of POD.
        placed_srv_words[..10].copy_from_slice(&unsafe {
            std::ptr::from_ref(&srv_desc)
                .cast::<[u32; 10]>()
                .read_unaligned()
        });
        placed_srv_words[10] = srv_addr as u32;
        placed_srv_words[11] = (srv_addr >> 32) as u32;
        let mut buf_res = [0u32; 14];
        buf_res[0] = 1;
        let srv_view = View::Placed(false, buf_res, placed_srv_words);

        let mut placed_uav_words = [0u32; 16];
        // SAFETY: `D3D12_UNORDERED_ACCESS_VIEW_DESC` is 40 bytes (10 `u32`s) of POD.
        placed_uav_words[..10].copy_from_slice(&unsafe {
            std::ptr::from_ref(&uav_desc)
                .cast::<[u32; 10]>()
                .read_unaligned()
        });
        placed_uav_words[10] = uav_addr as u32;
        placed_uav_words[11] = (uav_addr >> 32) as u32;
        let uav_view = View::Placed(true, buf_res, placed_uav_words);

        if raw_structured_srv_align(u64::from(STRIDE), COUNT, 0).is_some() {
            let (vc_srv, addr, len) = view_copy(&srv_view).expect("view_copy srv");
            assert_eq!(
                (addr, len),
                (srv_addr, u64::from(COUNT) * u64::from(STRIDE))
            );
            assert!(
                std::sync::Arc::ptr_eq(&vc_srv, &parent_shadow),
                "raw-lowered structured SRV view_copy must reuse parent shadow"
            );
            let quick_srv = quick::resolve(&srv_view).expect("quick::resolve");
            assert!(
                !matches!(
                    quick_srv.held(),
                    Some(HeldSource::Shadow(_) | HeldSource::Widened(..))
                ),
                "quick::resolve must not allocate exact() copy"
            );
            assert_eq!(
                quick_srv.buffer.as_raw(),
                parent_shadow.buffer.as_raw(),
                "quick::resolve must reuse parent shadow buffer"
            );
        }
        if raw_structured_uav_align(u64::from(STRIDE), COUNT).is_some() {
            let (vc_uav, addr, len) = view_copy(&uav_view).expect("view_copy uav");
            assert_eq!(
                (addr, len),
                (uav_addr, u64::from(COUNT) * u64::from(STRIDE))
            );
            assert!(
                std::sync::Arc::ptr_eq(&vc_uav, &parent_shadow),
                "raw-lowered structured UAV view_copy must reuse parent shadow"
            );
        }

        // SAFETY: shader-visible heap with 2 slots.
        let d3d_heap: ID3D12DescriptorHeap = unsafe {
            host.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    ..Default::default()
                })
                .unwrap()
        };
        // SAFETY: live descriptor heap.
        let cpu = unsafe { d3d_heap.GetCPUDescriptorHandleForHeapStart() };
        // SAFETY: plain device query.
        let step = unsafe {
            host.device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
        } as usize;

        let srv_kept = buffer_srv(
            srv_addr,
            u64::from(COUNT) * u64::from(STRIDE),
            srv_desc,
            cpu,
        )
        .expect("buffer_srv succeeds")
        .expect("holds shadow buffer");
        if raw_structured_srv_align(u64::from(STRIDE), COUNT, 0).is_some() {
            assert!(
                !matches!(
                    srv_kept.1,
                    Some(HeldSource::Shadow(_) | HeldSource::Widened(..))
                ),
                "buffer_srv must not allocate exact() copy"
            );
            assert_eq!(srv_kept.0.as_raw(), parent_shadow.buffer.as_raw());
        }

        let uav_cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: cpu.ptr + step,
        };
        let uav_kept = buffer_uav(
            uav_addr,
            u64::from(COUNT) * u64::from(STRIDE),
            uav_desc,
            uav_cpu,
        )
        .expect("buffer_uav succeeds")
        .expect("holds uav buffer");
        let uav_resource = uav_kept.0.clone();
        let uav_reused_parent = raw_structured_uav_align(u64::from(STRIDE), COUNT).is_some();
        if uav_reused_parent {
            assert!(
                !matches!(
                    uav_kept.1,
                    Some(HeldSource::Shadow(_) | HeldSource::Widened(..))
                ),
                "buffer_uav must not allocate exact() copy"
            );
            assert_eq!(uav_kept.0.as_raw(), parent_shadow.buffer.as_raw());
        }

        let list = host.new_list().unwrap();
        parent_shadow.refresh(&list, mem as u64, BYTES_LEN as u64);
        if let Some(HeldSource::Shadow(own_srv)) = &srv_kept.1 {
            own_srv.refresh(&list, srv_addr, u64::from(COUNT) * u64::from(STRIDE));
        }
        if let Some(HeldSource::Shadow(own_uav)) = &uav_kept.1 {
            own_uav.refresh(&list, uav_addr, u64::from(COUNT) * u64::from(STRIDE));
        }

        let mut ud = vec![0u32; hp.stages[0].user_data.map_or(1, |(_, n)| n as usize)];
        for u in &ud_spec {
            ud[u.index as usize] = 32 * u32::from(u.slot);
        }
        let (readback_src_off, readback_len) = match &uav_kept.1 {
            Some(HeldSource::Shadow(own_uav)) => (
                own_uav.offset(uav_addr),
                u64::from(COUNT) * u64::from(STRIDE),
            ),
            _ => (0, BYTES_LEN as u64),
        };
        let (readback, rb_ptr) = list.readback(host, readback_len).unwrap();
        // SAFETY: open list with heap, root signature, constants, and PSO bound.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(d3d_heap.clone())]);
            list.list.SetComputeRootSignature(&hp.root);
            list.list
                .SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            list.list.SetPipelineState(&hp.pso);
            list.list.Dispatch(1, 1, 1);
            crate::backend::HostCommands::buffer_barrier(
                &list,
                &uav_resource,
                crate::backend::BufferState::UnorderedAccess,
                crate::backend::BufferState::CopySource,
            );
            list.list
                .CopyBufferRegion(&readback, 0, &uav_resource, readback_src_off, readback_len);
        }
        list.close();
        host.execute(&[&list]);

        // SAFETY: plain device query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());
        // SAFETY: GPU execution finished; readback holds `readback_len / 4` dwords.
        let got = unsafe {
            std::slice::from_raw_parts(rb_ptr.cast::<u32>(), (readback_len / 4) as usize)
        };
        let base_dword = if uav_reused_parent { UAV_OFF / 4 } else { 0 };
        let srv_base_dword = (SRV_OFF / 4) as u32;
        let expect_raw_c4 = 0x3000_0000 + srv_base_dword + (0xC4 / 4);
        let expect_struct_2_12 = 0x3000_0000 + srv_base_dword + (2 * STRIDE + 12) / 4;
        let atomic_initial = 0x3000_0000 + (UAV_OFF as u32 + STRIDE + 8) / 4;

        if uav_reused_parent {
            // Raw-handle stores onto a structured UAV are only defined when
            // `buffer_uav` lowered the structured UAV to a raw view (Wine).
            assert_eq!(
                got[base_dword + (0xC4 / 4)],
                expect_raw_c4,
                "MUBUF raw store @ +0xC4"
            );
            assert_eq!(
                got[base_dword + (0xC8 / 4)],
                expect_raw_c4,
                "SMEM raw value stored @ +0xC8"
            );
        }
        assert_eq!(
            got[base_dword + ((2 * STRIDE + 12) / 4) as usize],
            expect_struct_2_12,
            "MUBUF structured store @ [2]+12"
        );
        assert_eq!(
            got[base_dword + ((STRIDE + 8) / 4) as usize],
            atomic_initial + 7,
            "MUBUF structured atomic_add @ [1]+8"
        );
        if uav_reused_parent {
            // Confirm untouched sentinel before UAV range was not corrupted.
            assert_eq!(got[base_dword - 1], 0x3000_0000 + (base_dword - 1) as u32);
        }

        drop((srv_kept, uav_kept, uav_resource, parent_shadow));
        crate::shadow::unregister(mem as usize, mem as u64);
        drop(backing);
    }

    #[test]
    fn raw_structured_alignment_rejects_unaligned_stride_overflow_and_three_channel_format() {
        assert_eq!(raw_structured_srv_align(0, 4, 0), None);
        assert_eq!(raw_structured_srv_align(6, 4, 0), None);
        assert_eq!(raw_structured_srv_align(680, u32::MAX, 0), None);
        assert_eq!(raw_structured_uav_align(0, 4), None);
        assert_eq!(raw_structured_uav_align(6, 4), None);
        assert_eq!(raw_structured_uav_align(680, u32::MAX), None);
        if crate::under_wine() {
            assert_eq!(raw_structured_srv_align(12, 4, 6), None);
            assert_eq!(raw_structured_srv_align(12, 4, 7), None);
            assert_eq!(raw_structured_srv_align(12, 4, 8), None);
        }
        if raw_structured() {
            let expected_align = if crate::shader_cache::under_wine() {
                4
            } else {
                16
            };
            assert_eq!(
                raw_structured_srv_align(680, 4, 0),
                Some((expected_align, 680))
            );
            if crate::shader_cache::under_wine() {
                assert_eq!(raw_structured_uav_align(680, 4), Some((4, 680)));
            } else {
                assert_eq!(raw_structured_uav_align(680, 4), None);
            }
        } else {
            assert_eq!(raw_structured_srv_align(680, 4, 0), None);
            assert_eq!(raw_structured_uav_align(680, 4), None);
        }
    }

    /// `TARPON_GPU_VIEWS_HEAD=1`: the miss ring — a round's slots are read
    /// back once its fence has landed, in the rounds' order; a round the
    /// ring was full for holds no miss list and contributes nothing.
    #[test]
    fn miss_rounds_read_back_once_landed() {
        let _serialized = MIRROR_TESTS.lock().unwrap_or_else(|e| e.into_inner());
        let Some(heap) = HostHeap::new(false, 4) else {
            return; // no host GPU here
        };
        // Two rounds queued against fences 5 and 9.
        let (first, cap) = heap.miss_queue(5);
        assert_ne!(first, 0, "the ring's buffers are made");
        assert_eq!(cap, heap.count(), "a miss per slot at most");
        let (_, cap) = heap.miss_queue(9);
        assert_eq!(cap, heap.count());
        // The kernel's writes, as the mapped buffers hold them: the first
        // round misses slots 1 and 3, the second slot 2.
        let ring = heap.miss_bufs().expect("the ring");
        let write = |round: usize, slots: &[u32]| {
            let (_, data) = &ring[round % MISS_RING];
            let data = *data as *mut u32;
            // SAFETY: the round's mapped miss list.
            unsafe {
                std::ptr::write(data, slots.len() as u32);
                for (k, &slot) in slots.iter().enumerate() {
                    std::ptr::write(data.add(1 + k), slot);
                }
            }
        };
        write(0, &[1, 3]);
        write(1, &[2]);
        // Before either fence lands: nothing.
        assert!(heap.miss_drain(4).is_empty());
        // The first round's fence landed: its slots, and only its.
        assert_eq!(heap.miss_drain(5), vec![1, 3]);
        // The second still in the air.
        assert!(heap.miss_drain(8).is_empty());
        // Both landed: the second round's slots; nothing left after.
        assert_eq!(heap.miss_drain(9), vec![2]);
        assert!(heap.miss_drain(100).is_empty());
        // The ring full: four more rounds take it, the fifth holds none.
        for fence in 10..14 {
            let (_, cap) = heap.miss_queue(fence);
            assert_eq!(cap, heap.count());
        }
        let (_, cap) = heap.miss_queue(14);
        assert_eq!(cap, 0, "the ring full: no miss list");
        // Their slots still read back once they land, in the rounds' order:
        // rounds 2 to 5 hold ring slots 2, 3, 0 and 1.
        write(2, &[7]);
        write(3, &[8]);
        write(4, &[9]);
        write(5, &[10]);
        assert_eq!(heap.miss_drain(14), vec![7, 8, 9, 10]);
    }
}
