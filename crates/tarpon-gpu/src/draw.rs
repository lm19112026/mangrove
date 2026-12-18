//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, depth bounds, topology, targets) is set on the host
//! list as the title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use tarpon_shader::{ResourceType, RootType, UsedResource};

use crate::backend::{
    HostGraphics, HostGraphicsBindings, HostRect, IndexBufferView, VertexBufferView, Viewport,
};
use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::backend::HostCompute;
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

mod bake_sources;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// Last render target and depth keys set on the host list.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    /// The formats of the views [`State::set_targets`] bound on the host
    /// list: a draw's pipeline is one for them
    /// (`crate::pipeline::host_pipeline_for`).
    target_formats: crate::pipeline::host::TargetFormats,
    /// None leaves the host list's default bounds (0..1) in place.
    depth_bounds: Option<(f32, f32)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    /// Tables made afresh in this list: (table, what it holds) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u64), u32>,
    /// Records mode (`crate::records`): the table slots whose record is
    /// looked at again when this list is submitted ([`State::record_entry`]).
    record_asks: std::collections::HashSet<u64>,
    /// Records v2: the places of the views the stage being bound reads at
    /// heap indices the draw passes it (root parameter, dword offset in its
    /// table: its `USER_RECORD_VIEW` dwords), set before its tables are
    /// gone through ([`State::tables`]).
    record_places: Vec<(u8, u32)>,
    /// Records v2: the heap index found for each of those places
    /// ([`State::record_view`]), for the stage's user data.
    record_bound: Vec<(u8, u32, u32)>,
    /// Records v2: what each table slot's record resolved to in this list:
    /// (slot's address, whether its twin was asked for) → (the record, the
    /// heap index).
    record_index: std::collections::HashMap<(u64, bool), ([u32; 4], u32)>,
    /// Records v2: the slots made in this list for buffer views read
    /// through tables: (view heap, record) → dynamic slot.
    record_slots: std::collections::HashMap<(usize, [u32; 3]), u32>,
    /// The dynamic slots the list holds: title heap, host heap identity
    /// (`HostHeap::id`), first, count; given back when the list is reset or
    /// released.
    dynamic: Vec<(usize, u64, u32, u32)>,
    /// A fresh table of the stage being bound could not be made.
    table_failed: bool,
    /// The tables made afresh for each stage of the pipeline last bound
    /// (root parameter, byte offset in the heap), and of each table made
    /// afresh in this list (by its first dynamic slot) the entries that
    /// read a snapshot and those shown as the unsigned twin of the title's
    /// 16-bit view: the operation list describes the slots a shader reads,
    /// which for such a table are not the title's (diagnostics).
    #[cfg(feature = "diagnostics")]
    bound_fresh: Vec<Vec<(u8, u32)>>,
    #[cfg(feature = "diagnostics")]
    snapshot_entries: std::collections::HashMap<u32, Vec<u32>>,
    #[cfg(feature = "diagnostics")]
    twin_entries: std::collections::HashMap<u32, Vec<u32>>,
    /// The title-memory page table made for this list (`crate::memory`)
    /// and its view heap.
    memory: Option<(usize, crate::memory::Map)>,
    /// Views made for root SRVs and UAVs in this list ([`State::root_view`]):
    /// (view heap, host copy, unordered access) → dynamic slot.
    root_slots: std::collections::HashMap<(usize, usize, bool), u32>,
    /// The run of dynamic slots root views take from (view heap, next
    /// slot, end): taken [`ROOT_VIEW_RUN`] at a time, so that single slots
    /// do not break up the runs fresh tables need.
    root_run: (usize, u32, u32),
    /// What was set straight onto the host list, for the next segment of
    /// the list ([`State::cut`]).
    fixed: Fixed,
    /// Per-list descriptor preparation memo (`TARPON_TABLE_MEMO`): maps a
    /// table entry key to `(descriptor_bytes, deferred_epoch, read_tested_depth, seen)`.
    entry_memo:
        std::collections::HashMap<EntryKey, EntryValue, std::hash::BuildHasherDefault<MemoHasher>>,
    /// Pending RTVs drawn while `TARPON_HDR_PROBE` is active, flushed on
    /// target switch or list close: `(resources, last_pipeline_name)`.
    hdr_rtvs: Option<(Vec<usize>, String)>,
    /// Last `(pipeline_ptr, uav_resource)` probed by a compute dispatch on
    /// this list, collapsing consecutive tile/mip dispatches of the same pass.
    hdr_last_compute: (usize, usize),
}

/// Fast FNV-1a hasher for per-list descriptor memo keys.
#[derive(Default)]
struct MemoHasher(u64);

impl std::hash::Hasher for MemoHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf2_9ce4_8422_2325
        } else {
            self.0
        };
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }

    fn write_u64(&mut self, i: u64) {
        let mut h = if self.0 == 0 {
            0xcbf2_9ce4_8422_2325
        } else {
            self.0
        };
        h ^= i;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        self.0 = h;
    }

    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

/// Key for per-list table-entry memoization: `(handle, kind, tested_depth_resource)`.
type EntryKey = (u64, ResourceType, usize);

/// Value stored in [`State::entry_memo`]: `(descriptor_bytes, deferred_epoch,
/// read_tested_depth, seen)`.
type EntryValue = ([u64; 4], u64, bool, Seen);

/// Decision from [`State::entry_begin`] before preparing a table entry.
enum EntryMemo {
    Off,
    Skip,
    Do {
        key: EntryKey,
        bytes: [u64; 4],
        hit: bool,
        epoch: u64,
        deferred_epoch: u64,
        steps: usize,
        depth_before: (usize, bool),
        depth_hit: bool,
    },
}

/// External state a memoized table entry depended on beyond the command list's
/// `deferred_epoch`: nothing (buffers, constants, samplers), a title texture
/// with its host copy pointer and transition generation, or a placed texture
/// with its host copy pointer and transition generation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seen {
    Nothing,
    /// Title texture, host copy, its transition generation, the resource's
    /// host texture generation read before them.
    Texture(usize, usize, u64, u64),
    Placed(usize, usize, u64, u64),
}

/// Result of checking whether a memoized texture's external state still stands.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CopyStatus {
    Valid,
    Transitioned,
    Replaced,
}

fn table_memo_mode_value(value: Option<&std::ffi::OsStr>) -> u8 {
    match value.and_then(|v| v.to_str()) {
        Some("1") => 1,
        Some("2" | "verify") => 2,
        _ => 0,
    }
}

#[cfg(test)]
thread_local! {
    static TABLE_MEMO_OVERRIDE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
}

/// Scoped test guard to override `TARPON_TABLE_MEMO` on the current thread.
#[cfg(test)]
struct TableMemoGuard(Option<u8>);

#[cfg(test)]
impl TableMemoGuard {
    fn set(mode: u8) -> Self {
        Self(TABLE_MEMO_OVERRIDE.with(|c| c.replace(Some(mode))))
    }
}

#[cfg(test)]
impl Drop for TableMemoGuard {
    fn drop(&mut self) {
        TABLE_MEMO_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// `TARPON_TABLE_MEMO`: `0` off (default), `1` active skip, `2` (or `verify`)
/// verification mode that still runs the full path on hits and counts any
/// epoch, deferred-step, or depth-test mismatch.
fn table_memo() -> u8 {
    #[cfg(test)]
    if let Some(v) = TABLE_MEMO_OVERRIDE.with(std::cell::Cell::get) {
        return v;
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| table_memo_mode_value(std::env::var_os("TARPON_TABLE_MEMO").as_deref()))
}

thread_local! {
    /// Currently bound graphics depth target `(resource, read_by_table)` while
    /// preparing descriptor tables.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((0, false)) };
}

/// A title texture's host copy (0 for none) and its transition generation,
/// with the resource's host texture generation read before them.
fn copy_and_gen(r: usize) -> (usize, u64, u64) {
    let host_gen = crate::resource::host_gen(r as This);
    crate::resource::made_copy(r as This).map_or((0, 0, host_gen), |c| {
        (
            std::sync::Arc::as_ptr(&c) as usize,
            c.transition_gen(),
            host_gen,
        )
    })
}

/// [`copy_and_gen`]'s copy and transition generation if the resource's
/// host texture is the one seen at `host_gen` and `list` holds it
/// (`TARPON_LIST_FAST`): no lock or reference shared with other threads.
/// None: ask [`copy_and_gen`].
fn copy_and_gen_held(list: &HostList, r: usize, host_gen: u64) -> Option<(usize, u64)> {
    if !crate::list_copies::on() || crate::resource::host_gen(r as This) != host_gen {
        return None;
    }
    let copy = list.host_copy_held(r as This)?;
    Some((
        std::sync::Arc::as_ptr(&copy) as usize,
        copy.transition_gen(),
    ))
}

/// Returns what a memoized table entry for `(view, kind, writes)` depends on,
/// or `None` if the entry must not be memoized (writable UAVs whose write step
/// is recorded every time, 3-channel widened SRVs that check `widened_ready`,
/// or aliased textures whose source may be written outside this list).
fn memo_copy(view: &View, kind: ResourceType, writes: bool) -> Option<Seen> {
    if kind == ResourceType::Uav && writes {
        return None;
    }
    if kind == ResourceType::Srv && crate::descriptor::host::three_channel_srv(view) {
        return None;
    }
    let texture = |r: usize| -> Option<(usize, usize, u64, u64)> {
        if crate::resource::buffer_bytes(r as This).is_some() {
            None
        } else {
            let (copy, tgen, host_gen) = copy_and_gen(r);
            Some((r, copy, tgen, host_gen))
        }
    };
    let aliased = |r: usize| crate::resource::alias_source(r as This).is_some();
    match view {
        View::Constant(..) => Some(Seen::Nothing),
        View::Sampler(..) | View::ConsoleSampler(..) => Some(Seen::Nothing),
        View::Shader(r, _) | View::Unordered(r, _, _) => match texture(*r) {
            Some((r, copy, tgen, host_gen)) => {
                (!aliased(r)).then_some(Seen::Texture(r, copy, tgen, host_gen))
            }
            None => Some(Seen::Nothing),
        },
        View::Placed(..) => match crate::descriptor::host::placed_texture(view) {
            Some(View::Shader(r, _) | View::Unordered(r, _, _)) => match texture(r) {
                Some((r, copy, tgen, host_gen)) => {
                    (!aliased(r)).then_some(Seen::Placed(r, copy, tgen, host_gen))
                }
                None => Some(Seen::Nothing),
            },
            Some(_) => None,
            None => Some(Seen::Nothing),
        },
    }
}

/// Checks whether the external resource state observed when `handle` was
/// memoized still stands.
/// With `TARPON_LIST_FAST` (the caller has checked that the slot's record
/// is the one memoized): the record names the same view while its table
/// entry's generation is current, and the host copy is the one the list
/// holds while the resource's host texture generation stands; neither asks
/// a lock other title threads take.
fn copy_stands(list: &HostList, seen: Seen, handle: u64) -> CopyStatus {
    match seen {
        Seen::Nothing => CopyStatus::Valid,
        Seen::Texture(r, copy, tgen, host_gen) => {
            let matches_view = if crate::list_copies::on() {
                crate::descriptor::names_current_entry(handle)
            } else {
                crate::descriptor::view(handle).is_some_and(|view| {
                    matches!(
                        &*view,
                        View::Shader(p, _) | View::Unordered(p, _, _) if *p == r
                    )
                })
            };
            if !matches_view {
                return CopyStatus::Replaced;
            }
            let (cur_copy, cur_gen) = copy_and_gen_held(list, r, host_gen).unwrap_or_else(|| {
                let (copy, tgen, _) = copy_and_gen(r);
                (copy, tgen)
            });
            if cur_copy != copy {
                CopyStatus::Replaced
            } else if cur_gen != tgen {
                CopyStatus::Transitioned
            } else {
                CopyStatus::Valid
            }
        }
        Seen::Placed(r, copy, tgen, host_gen) => {
            let matches_view = crate::descriptor::view(handle).is_some_and(|view| {
                matches!(
                    crate::descriptor::host::placed_texture(&view),
                    Some(View::Shader(p, _) | View::Unordered(p, _, _)) if p == r
                )
            });
            if !matches_view {
                return CopyStatus::Replaced;
            }
            let (cur_copy, cur_gen) = copy_and_gen_held(list, r, host_gen).unwrap_or_else(|| {
                let (copy, tgen, _) = copy_and_gen(r);
                (copy, tgen)
            });
            if cur_copy != copy {
                CopyStatus::Replaced
            } else if cur_gen != tgen {
                CopyStatus::Transitioned
            } else {
                CopyStatus::Valid
            }
        }
    }
}

/// Table memo counters:
/// 0: lookups, 1: hits, 2: verify epoch mismatches, 3: verify deferred_steps
/// mismatches, 4: verify depth mismatches, 5: first-in-list misses, 6: epoch
/// misses, 7: host-copy misses, 8: unmemoized entries.
const MEMO_COUNTERS: usize = 9;
static MEMO: [AtomicU64; MEMO_COUNTERS] = [const { AtomicU64::new(0) }; MEMO_COUNTERS];

#[derive(Default)]
struct MemoCounts([u64; MEMO_COUNTERS]);

impl MemoCounts {
    fn flush(&mut self) {
        for (i, v) in self.0.iter_mut().enumerate() {
            let n = std::mem::take(v);
            if n != 0 {
                MEMO[i].fetch_add(n, Ordering::Relaxed);
            }
        }
    }
}

impl Drop for MemoCounts {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static MEMO_LOCAL: std::cell::RefCell<(MemoCounts, u32)> =
        std::cell::RefCell::new((MemoCounts::default(), 0));
}

fn memo_count(i: usize) {
    MEMO_LOCAL.with_borrow_mut(|(c, n)| {
        c.0[i] += 1;
        *n += 1;
        if *n >= 4096 {
            *n = 0;
            c.flush();
        }
    });
}

fn flush_memo_local() {
    MEMO_LOCAL.with_borrow_mut(|(c, n)| {
        *n = 0;
        c.flush();
    });
}

/// `TARPON_TABLE_SHARE_COUNT=1` (counting only, needs `TARPON_TABLE_MEMO`
/// 1 or 2; D9, cross-list shared tables): of the table entries a list meets
/// for the first time (its own memo misses), how many another list of the
/// same frame already prepared: with the same descriptor bytes (a shared
/// cache could have served them), with other bytes, or none did.
fn share_count_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_TABLE_SHARE_COUNT"))
}

const SHARES: usize = 5;
static SHARE: [AtomicU64; SHARES] = [const { AtomicU64::new(0) }; SHARES];
const SHARE_SHARDS: usize = 64;
type ShareShard = std::collections::HashMap<EntryKey, (u64, usize, [u64; 4])>;
static SHARE_SEEN: [std::sync::Mutex<Option<ShareShard>>; SHARE_SHARDS] =
    [const { std::sync::Mutex::new(None) }; SHARE_SHARDS];

/// What the first sight of `key` in the list `list` says (see
/// [`share_count_on`]): counts 0 first sights, 1 new in the frame, 2 an
/// earlier list of the frame had it with equal bytes, 3 with other bytes,
/// 4 the same list again (it was dropped from its memo).
fn share_count_note(frame: u64, list: usize, key: EntryKey, bytes: [u64; 4]) -> usize {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::hash::BuildHasherDefault::<MemoHasher>::default().build_hasher();
    h.write_u64(key.0);
    let shard = (h.finish() >> 7) as usize % SHARE_SHARDS;
    let mut seen = SHARE_SEEN[shard].lock().unwrap_or_else(|e| e.into_inner());
    let map = seen.get_or_insert_with(Default::default);
    let kind = match map.insert(key, (frame, list, bytes)) {
        Some((f, l, b)) if f == frame => {
            if l == list {
                4
            } else if b == bytes {
                2
            } else {
                3
            }
        }
        _ => 1,
    };
    if map.len() > 1 << 20 {
        map.retain(|_, v| v.0 == frame);
    }
    kind
}

fn share_count(list: usize, key: EntryKey, bytes: [u64; 4]) {
    if !share_count_on() {
        return;
    }
    let kind = share_count_note(crate::frame::current(), list, key, bytes);
    SHARE[0].fetch_add(1, Ordering::Relaxed);
    SHARE[kind].fetch_add(1, Ordering::Relaxed);
}

/// The share line for the frame report (`TARPON_TABLE_SHARE_COUNT=1`).
pub(crate) fn table_share_line(frames: f64) {
    if !share_count_on() {
        return;
    }
    let v: [u64; SHARES] = std::array::from_fn(|i| SHARE[i].swap(0, Ordering::Relaxed));
    if v[0] == 0 {
        return;
    }
    let f = frames.max(1.0);
    tracing::info!(
        "table share (TARPON_TABLE_SHARE_COUNT=1) per frame: {:.0} entries first met in a list; \
         {:.0} ({:.1}%) already prepared by another list of the frame with the same bytes (a shared cache could serve them), \
         {:.0} with other bytes, {:.0} met again by the same list, {:.0} new in the frame",
        v[0] as f64 / f,
        v[2] as f64 / f,
        100.0 * v[2] as f64 / v[0] as f64,
        v[3] as f64 / f,
        v[4] as f64 / f,
        v[1] as f64 / f,
    );
}

#[cfg(test)]
mod share_tests {
    use super::*;

    /// The sight of a key: new, then by another list with equal bytes,
    /// with other bytes, by the same list; another frame starts again.
    #[test]
    fn a_first_sight_says_who_prepared_the_entry_before() {
        let key: EntryKey = (0xFEED_0001, ResourceType::Srv, 0);
        let a = [1, 2, 3, 4];
        let frame = 9_000_001;
        assert_eq!(share_count_note(frame, 1, key, a), 1);
        assert_eq!(share_count_note(frame, 2, key, a), 2);
        assert_eq!(share_count_note(frame, 3, key, [9, 2, 3, 4]), 3);
        assert_eq!(share_count_note(frame, 3, key, [9, 2, 3, 4]), 4);
        assert_eq!(share_count_note(frame + 1, 1, key, a), 1);
    }
}

/// Logs compact per-frame descriptor memo stats when `TARPON_TABLE_MEMO != 0`.
pub(crate) fn table_memo_line(frames: f64) {
    let mode = table_memo();
    if mode == 0 {
        return;
    }
    flush_memo_local();
    let v: [u64; MEMO_COUNTERS] = std::array::from_fn(|i| MEMO[i].swap(0, Ordering::Relaxed));
    let f = frames.max(1.0);
    let hit_pct = 100.0 * v[1] as f64 / v[0].max(1) as f64;
    if mode == 2 {
        tracing::info!(
            "table memo (TARPON_TABLE_MEMO=2) per frame: lookups {:.0}, hits {:.0} ({hit_pct:.1}%), \
             verify mismatches: epoch {:.1}, steps {:.1}, depth {:.1} (must be 0); \
             misses: first {:.0}, epoch {:.0}, copy {:.0}, unmemoized {:.0}",
            v[0] as f64 / f,
            v[1] as f64 / f,
            v[2] as f64 / f,
            v[3] as f64 / f,
            v[4] as f64 / f,
            v[5] as f64 / f,
            v[6] as f64 / f,
            v[7] as f64 / f,
            v[8] as f64 / f,
        );
    } else {
        tracing::info!(
            "table memo (TARPON_TABLE_MEMO=1) per frame: lookups {:.0}, hits {:.0} ({hit_pct:.1}%); \
             misses: first {:.0}, epoch {:.0}, copy {:.0}, unmemoized {:.0}",
            v[0] as f64 / f,
            v[1] as f64 / f,
            v[5] as f64 / f,
            v[6] as f64 / f,
            v[7] as f64 / f,
            v[8] as f64 / f,
        );
    }
}

/// Fixed-function state the title set, as it set it.
#[derive(Default)]
struct Fixed {
    viewports: Option<Vec<D3D12_VIEWPORT>>,
    scissors: Option<Vec<RECT>>,
    blend_factor: Option<Option<[f32; 4]>>,
    stencil_ref: Option<u32>,
    /// Render target and depth view handles.
    targets: Option<(Vec<u64>, u64)>,
    topology: bool,
}

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, id, first, n) in &self.dynamic {
            match (heap, crate::memory::heap()) {
                (MEMORY_HEAP, Some(ours)) => ours.release(id, first, n),
                _ => crate::descriptor::release_dynamic(heap, id, first, n),
            }
        }
    }
}

/// The key of our own view heap (`crate::memory::heap`) among the title's.
const MEMORY_HEAP: usize = crate::memory::OURS;

/// The sampler heap we bind when the title binds none (a value no title heap
/// address takes).
const SAMPLERS_OURS: usize = usize::MAX;

/// Dynamic slots taken at a time for root views (and, records v2, for
/// buffer views read through tables).
const ROOT_VIEW_RUN: u32 = 256;

/// Records v2: slots made for buffer views read through tables
/// ([`State::record_slot`]) since the last report.
static RECORD_VIEW_SLOTS: AtomicU64 = AtomicU64::new(0);

/// Records v2: the slots made for buffer views read through tables since
/// the last call (the records' line).
pub(crate) fn record_view_slots() -> u64 {
    RECORD_VIEW_SLOTS.swap(0, Ordering::Relaxed)
}

/// Records v2, where a draw's views cost on the recording threads since the
/// last report ([`record_view_times`]): views resolved; those the list's
/// memo served; of the slots made, those for constants; then nanoseconds,
/// each view timed: all of [`State::record_view`], and of it the record
/// resolved (`records::entry_named`), a slot made (`State::record_slot`),
/// what the view reads got ready (`readable_entry`).
static RECORD_VIEW_TIMES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`RECORD_VIEW_TIMES`], taken (the records' line).
pub(crate) fn record_view_times() -> [u64; 7] {
    RECORD_VIEW_TIMES
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed))
}

fn record_time(what: usize, since: std::time::Instant) {
    RECORD_VIEW_TIMES[what].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Dynamic slots taken for root views ([`State::root_view`]) since the last
/// call.
pub(crate) fn take_root_view_slots() -> u64 {
    ROOT_VIEW_SLOTS.swap(0, Ordering::Relaxed)
}
static ROOT_VIEW_SLOTS: AtomicU64 = AtomicU64::new(0);

/// Draws recorded on the host GPU since the last frame line.
/// Added to by every title thread (`crate::read_mostly::Counter`).
static DRAWN: crate::read_mostly::Counter = crate::read_mostly::Counter::new();

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// Added to by every title thread (`crate::read_mostly::Counter`).
static DROPPED: crate::read_mostly::Counter = crate::read_mostly::Counter::new();

/// Dispatches of the BVH builder held back on purpose (`pipeline::builder`)
/// since the last call. They are not missing a host pipeline, so the frame
/// line counts them apart from [`take_dropped`].
pub(crate) fn take_held() -> u64 {
    HELD.swap(0, Ordering::Relaxed)
}
static HELD: AtomicU64 = AtomicU64::new(0);

/// Counts a draw or dispatch not run on the host by why
/// ([`crate::pipeline::drop_why`]): the reason [`not_run`] gave, if its
/// pipeline has a host one, else why it has none. In diagnostics builds,
/// also marks the last traced draw as not run and notes it in the list.
fn dropped(list: &HostList, pipeline: usize, kind: &str) {
    let why = NOT_RUN.with(|w| w.replace(""));
    if crate::pipeline::drop_why() {
        if why.is_empty() || crate::pipeline::host_pipeline(pipeline as This).is_none() {
            crate::pipeline::note_drop(pipeline as This, kind);
        } else {
            crate::pipeline::note_why(format!(
                "{kind}: {why} {}",
                crate::pipeline::shaders_of(pipeline as This)
            ));
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        list.note_op(|| {
            format!(
                "DROPPED {kind} ({why}) {}",
                crate::pipeline::shaders_of(pipeline as This)
            )
        });
        if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
            last.push_str(" DROPPED");
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = list;
}

thread_local! {
    /// Why the draw or dispatch this thread last prepared cannot run.
    static NOT_RUN: std::cell::Cell<&'static str> = const { std::cell::Cell::new("") };
}

/// Notes why the draw or dispatch being prepared cannot run ([`dropped`]).
fn not_run(why: &'static str) {
    NOT_RUN.with(|w| w.set(why));
}

/// The title commands counted by kind (and, for measuring only, left out
/// with `TARPON_SKIP_KINDS=<names>`, comma-separated): mesh dispatches,
/// draws, indexed draws, dispatches, then the same four executed
/// indirectly. Leaving a kind out breaks the picture; what the GPU time
/// does without it says what that kind costs the host.
pub(crate) const KINDS: [&str; 8] = [
    "mesh",
    "draw",
    "indexed",
    "dispatch",
    "imesh",
    "idraw",
    "iindexed",
    "idispatch",
];
static KIND_COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The kinds `TARPON_SKIP_KINDS` names, as bits of [`KINDS`].
fn skipped_kinds() -> u32 {
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        let value = std::env::var("TARPON_SKIP_KINDS").unwrap_or_default();
        let mask = value
            .split(',')
            .filter_map(|k| KINDS.iter().position(|n| *n == k.trim()))
            .fold(0, |m, i| m | 1 << i);
        if mask != 0 {
            tracing::warn!(kinds = %value, "TARPON_SKIP_KINDS: leaving these commands out (measuring only)");
        }
        mask
    })
}

/// Counts a command of kind `i` of [`KINDS`]; whether it is left out.
fn kind_skipped(i: usize) -> bool {
    KIND_COUNTS[i].fetch_add(1, Ordering::Relaxed);
    skipped_kinds() & (1 << i) != 0
}

/// Switches between compute dispatches and draws within one host list
/// since the last frame line: D3DMetal ends the render pass for a dispatch
/// and starts another for the next draw, so each switch from a draw to a
/// dispatch and back stores and loads the render targets.
static CLASS_SWITCHES: AtomicU64 = AtomicU64::new(0);

std::thread_local! {
    /// The host list this thread last recorded a command into, and whether
    /// that command was a dispatch.
    static LAST_CLASS: std::cell::Cell<(usize, bool)> = const { std::cell::Cell::new((0, false)) };
}

/// Notes a dispatch (`compute`) or draw recorded into `list`.
fn note_class(list: &HostList, compute: bool) {
    let at = list as *const HostList as usize;
    LAST_CLASS.with(|last| {
        let (was_at, was) = last.replace((at, compute));
        if was_at == at && was != compute {
            CLASS_SWITCHES.fetch_add(1, Ordering::Relaxed);
        }
    });
}

/// The commands per frame by kind since the last call, over `frames`.
pub(crate) fn kinds_line(frames: f64) -> String {
    KINDS
        .iter()
        .zip(&KIND_COUNTS)
        .map(|(n, c)| format!("{n} {:.0}", c.swap(0, Ordering::Relaxed) as f64 / frames))
        .chain(std::iter::once(format!(
            "dispatch/draw switches {:.0}",
            CLASS_SWITCHES.swap(0, Ordering::Relaxed) as f64 / frames
        )))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Dispatches run on the host so far.
/// Added to by every title thread (`crate::read_mostly::Counter`).
static DISPATCHED: crate::read_mostly::Counter = crate::read_mostly::Counter::new();

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture (0 for a null view) and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

fn bind_cache_enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

fn bind_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| bind_cache_enabled_value(std::env::var_os("TARPON_BIND_CACHE").as_deref()))
}

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory. What shaders write through a root UAV goes back
/// to title memory after the submission.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB,
/// other views as 1 MiB (both cut at their buffer's end).
fn root_view(list: &HostList, address: u64, srv: bool, uav: bool) -> Option<u64> {
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv || uav { 1 << 20 } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || uav || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        if uav {
            // A host root descriptor: no heap view, so its writes are not
            // marked.
            shadow.gpu_writes(list, address, len, false);
        }
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The format of a host view of `texture` whose description names
/// `described` (none without a description): that one, or the texture's
/// own, which is what the host gives a view without a format.
fn bound_format(texture: &ID3D12Resource, described: Option<DXGI_FORMAT>) -> u32 {
    match described {
        Some(format) if format.0 != 0 => format.0 as u32,
        // SAFETY: a live texture.
        _ => unsafe { texture.GetDesc() }.Format.0 as u32,
    }
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// A compute pass of ours was recorded into the host list outside a
    /// draw or dispatch (a clamp group pass seated at a span's start,
    /// `HostList::seat_span_gate`): it set a pipeline and a compute root
    /// signature of its own, so the next draw or dispatch sets its own
    /// again.
    pub(crate) fn forget_host_pipeline(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.fixed.topology = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        list.set_primitive_topology(host);
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// Fixed-function state, straight onto the host list (and kept for the
    /// list's next segment).
    pub(crate) fn viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        self.fixed.viewports = Some(viewports.to_vec());
        let host_viewports: Vec<_> = viewports
            .iter()
            .map(|v| Viewport {
                top_left_x: v.TopLeftX,
                top_left_y: v.TopLeftY,
                width: v.Width,
                height: v.Height,
                min_depth: v.MinDepth,
                max_depth: v.MaxDepth,
            })
            .collect();
        list.set_viewports(&host_viewports);
    }

    pub(crate) fn scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.fixed.scissors = Some(rects.to_vec());
        let host_rects: Vec<_> = rects
            .iter()
            .map(|r| HostRect {
                left: r.left,
                top: r.top,
                right: r.right,
                bottom: r.bottom,
            })
            .collect();
        list.set_scissor_rects(&host_rects);
    }

    pub(crate) fn blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.fixed.blend_factor = Some(factor.copied());
        list.set_blend_factor(factor.copied());
    }

    pub(crate) fn stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.fixed.stencil_ref = Some(reference);
        list.set_stencil_ref(reference);
    }

    /// The title list goes on in a fresh host list (a segment after a wait,
    /// `crate::list`): the state it set is given to `list` again.
    ///
    /// Replayed: topology, viewports, scissors, blend factor, stencil
    /// reference, render targets and depth (set at once); heaps, root
    /// signatures, pipelines, root arguments, vertex and index buffers are
    /// set by the next draw or dispatch from what this state holds (the
    /// host caches are cleared). Made again in the new segment, so their
    /// submission-time work (refreshes, uploads) runs with it: fresh tables,
    /// root views and the title-memory page table. Not replayed, as nothing
    /// of it is on the host list: depth bounds and shading rate (ignored),
    /// queries (resolved with plain values), the 0x4a0 upload memory (the
    /// title list's own), texture states and twins (each segment has its
    /// own, made from the real states at its submission). Clears and copies
    /// are commands, recorded once in the segment they belong to.
    pub(crate) fn cut(&mut self, list: &HostList) {
        self.host_state_lost();
        self.fresh_tables.clear();
        self.record_asks.clear();
        self.record_index.clear();
        self.record_slots.clear();
        self.entry_memo.clear();
        self.root_slots.clear();
        self.memory = None;
        let fixed = std::mem::take(&mut self.fixed);
        if fixed.topology {
            self.set_topology(list, self.topology);
        }
        if let Some(v) = &fixed.viewports {
            self.viewports(list, v);
        }
        if let Some(r) = &fixed.scissors {
            self.scissors(list, r);
        }
        if let Some(f) = fixed.blend_factor {
            self.blend_factor(list, f.as_ref());
        }
        if let Some(s) = fixed.stencil_ref {
            self.stencil_ref(list, s);
        }
        if let Some((targets, depth)) = &fixed.targets {
            self.set_targets(list, targets, *depth);
        }
    }

    /// Others recorded into the host list (`crate::external`): its heaps,
    /// root signatures and pipeline are set again before the next draw or
    /// dispatch.
    pub(crate) fn host_state_lost(&mut self) {
        // No title heaps (0) differ from what the host list has, too.
        (self.host_pipeline, self.host_roots, self.host_heaps) = (0, [0; 2], [usize::MAX; 2]);
        self.host_targets = None;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self
            .vertex
            .iter_mut()
            .skip(start as usize)
            .take(count as usize)
        {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        self.fixed.targets = Some((handles.to_vec(), depth));
        let Some(host) = crate::host::host() else {
            return;
        };
        self.targets.clear();
        // The formats of the host views, for the draws' pipelines.
        let mut formats = [0; 9];
        let mut rtv_views = Vec::with_capacity(handles.len());
        let mut rtv_keys = Vec::with_capacity(handles.len());
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(list, record.resource);
            let desc = record.desc();
            if rtv_views.len() < 8 {
                formats[rtv_views.len()] = bound_format(&texture, desc.as_ref().map(|d| d.Format));
            }
            rtv_keys.push((texture.as_raw() as usize, record.key()));
            rtv_views.push((texture, desc));
        }
        if self
            .hdr_rtvs
            .as_ref()
            .is_some_and(|(prev, _)| prev != &self.targets)
        {
            self.flush_hdr_probe(list);
        }
        self.depth = 0;
        let mut dsv_view = None;
        let mut dsv_key = None;
        if let Some(record) = crate::descriptor::dsv_record(depth)
            && let Some(texture) = crate::resource::host_resource(record.resource)
        {
            self.depth = record.resource as usize;
            let desc = record.depth_desc();
            formats[8] = bound_format(&texture, desc.as_ref().map(|d| d.Format));
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(list, record.resource);
            dsv_key = Some((texture.as_raw() as usize, record.key()));
            dsv_view = Some((texture, desc));
        }
        self.target_formats = formats;
        if bind_cache_enabled()
            && self
                .host_targets
                .as_ref()
                .is_some_and(|(r, d)| r == &rtv_keys && d == &dsv_key)
        {
            return;
        }
        let rtvs: Vec<_> = rtv_views
            .iter()
            .map(|(texture, desc)| host.rtv(texture, desc.as_ref()))
            .collect();
        let dsv = dsv_view
            .as_ref()
            .map(|(texture, desc)| host.dsv(texture, desc.as_ref()));
        crate::backend::HostRenderTargets::set_render_targets(list, &rtvs, dsv.as_ref());
        self.host_targets = Some((rtv_keys, dsv_key));
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value, a root
    /// view's address (title memory).
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            // Every lane of every group, unless the dispatch counts threads
            // (`dispatch_x`, which sets it after).
            (_, RootType::Other(tarpon_shader::emit::USER_DISPATCH_THREADS_X)) => 0,
            // Records mode: the first reserved slot of the bound view heap
            // (`State::bind` checked that it has them).
            (_, RootType::Other(tarpon_shader::emit::USER_RECORDS)) => {
                tarpon_shader::emit::RECORDS_BASE
            }
            // Records v2: the heap index the stage's tables found for the
            // view at this place ([`State::record_view`]); 0 for none.
            (_, RootType::Other(tarpon_shader::emit::USER_RECORD_VIEW)) => self
                .record_bound
                .iter()
                .find(|b| (b.0, b.1) == (slot, dword))
                .map_or(0, |b| b.2),
            (Some(Root::View(address)), RootType::Descriptor) if dword < 2 => {
                (address >> (32 * dword)) as u32
            }
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// The host addresses of the bound view heap's title-memory page table
    /// and the list's page bitmap for it, set up on first use (the table
    /// names every host copy at each submission).
    fn memory_map(&mut self, list: &HostList) -> Option<(u64, u64)> {
        let heap = match self.heaps[0] {
            0 => MEMORY_HEAP,
            h => h,
        };
        if let Some((h, map)) = &self.memory
            && *h == heap
        {
            return Some((map.table, map.dirty));
        }
        let map = crate::memory::bind(list, heap)?;
        let out = (map.table, map.dirty);
        self.memory = Some((heap, map));
        Some(out)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// A dword of the user data a pixel program that tests depth bounds
    /// itself reads (`tarpon_shader::emit::USER_DEPTH_BOUNDS`): the heap
    /// index of a view of the depth buffer, then the bounds the title set
    /// (0..1 until it does). Where there is no such view the bounds are
    /// open, as before the test was emulated.
    fn depth_bounds_word(&mut self, dword: u32) -> u32 {
        let (min, max) = self.depth_bounds.unwrap_or((0.0, 1.0));
        let Some(view) = self.depth_bounds_view() else {
            return match dword {
                1 => f32::NEG_INFINITY.to_bits(),
                2 => f32::INFINITY.to_bits(),
                _ => 0,
            };
        };
        match dword {
            0 => view,
            1 => min.to_bits(),
            _ => max.to_bits(),
        }
    }

    /// The bound view heap's slot holding a `Texture2D<float>` view of the
    /// depth buffer bound now, made on first use and kept with the heap.
    /// None for a depth buffer a draw's shader cannot read as one plane of
    /// one sample (several samples, slices or mip levels), without a view
    /// heap, or that the host does not let a shader view.
    fn depth_bounds_view(&mut self) -> Option<u32> {
        use std::collections::HashMap;
        use std::sync::Mutex;
        use windows::Win32::Graphics::Direct3D12::*;
        type Slots = HashMap<(u64, usize, u32), Option<u32>>;
        static SLOTS: Mutex<Option<Slots>> = Mutex::new(None);
        if self.depth == 0 {
            return None;
        }
        // The shader's format for each depth format (D32S8, D32, D24S8, D16).
        let format = match crate::resource::pc_format(self.target_formats[8]) {
            20 => 21,
            40 => 41,
            45 => 46,
            55 => 56,
            _ => return None,
        };
        let host = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten()?;
        let texture = crate::resource::host_resource(self.depth as This)?;
        // SAFETY: a live texture.
        let d = unsafe { texture.GetDesc() };
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || d.SampleDesc.Count != 1
            || d.DepthOrArraySize != 1
            || d.MipLevels != 1
        {
            once!("depth bounds on a depth buffer of several samples, slices or mips: ignored");
            return None;
        }
        let key = (host.id(), texture.as_raw() as usize, format);
        let mut slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        let slots = slots.get_or_insert_with(HashMap::new);
        if let Some(&slot) = slots.get(&key) {
            return slot;
        }
        let slot = host.pair().and_then(|slot| {
            // Format, dimension (2D), component mapping, then mip 0 of 1,
            // plane 0, no clamp.
            let words = [format, 4, 0x1688, 0, 1, 0, 0, 0, 0, 0];
            host.make_at(
                slot,
                &crate::descriptor::View::Shader(self.depth, Some(words)),
            );
            if host.kept(slot) {
                Some(slot)
            } else {
                host.free_pair(slot);
                once!(
                    format,
                    "depth bounds: the host would not make a view of the depth buffer"
                );
                None
            }
        });
        slots.insert(key, slot);
        slot
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some((min, max));
        if list.depth_bounds.is_none() {
            crate::host::warn_depth_bounds();
        }
        self.apply_depth_bounds(list);
    }

    fn apply_depth_bounds(&self, list: &HostList) {
        if let Some((min, max)) = self.depth_bounds {
            list.set_depth_bounds(min, max);
        }
    }

    /// Brings the host list up to date for a draw (`mesh` false) or a mesh
    /// dispatch; false if it cannot run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let Some(p) =
            crate::pipeline::host_pipeline_for(self.pipeline as This, &self.target_formats)
        else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(
                mesh,
                "a draw or mesh dispatch with another kind of pipeline"
            );
            not_run("another kind of pipeline");
            return false;
        }
        if !self.bind(list, p, false) {
            return false;
        }
        // The sky dome the ambient light follows (`crate::ambient`).
        if crate::ambient::on()
            && crate::pipeline::ambient_role(self.pipeline as This) & crate::ambient::DRAWS_SKY != 0
            && let Some(&sky) = self.targets.first()
        {
            crate::ambient::sky_drawn(sky);
        }
        // Vertex buffers the input layout reads.
        let mut views = [VertexBufferView::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some(shadow) = crate::shadow::find(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            *view = VertexBufferView {
                gpu_address: shadow.gpu(v.address),
                size_bytes: v.size,
                stride_bytes: v.stride,
            };
        }
        if count > 0 {
            list.set_vertex_buffers(0, &views[..count]);
        }
        if indexed {
            let v = self.index;
            let Some(shadow) = crate::shadow::find(v.address, u64::from(v.size)) else {
                not_run("index buffer outside title buffers");
                return false;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let view = IndexBufferView {
                gpu_address: shadow.gpu(v.address),
                size_bytes: v.size,
                format: v.format,
            };
            list.set_index_buffer(Some(&view));
        }
        const RENDER_TARGET: u32 = 0x4;
        const DEPTH_WRITE: u32 = 0x10;
        for &t in &self.targets {
            list.render_target_written(t as This);
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::ensure_state(list, self.depth as This, DEPTH_WRITE);
        }
        // A depth copy of ours (`crate::twin`) ran a compute pipeline.
        if list.take_rebind() {
            list.set_pipeline_state(&p.pso);
            (self.host_pipeline, self.host_roots[1]) = (p.pso.as_raw() as usize, 0);
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a table it reads could
    /// not be made.
    fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        // What earlier commands wrote into copies over direct memory goes
        // to the spans first (`HostList::flush_direct_backs`).
        list.flush_direct_backs();
        // What its shaders write is withheld only if the program uses title
        // memory and a list using it misses (`crate::memory::withholding`).
        let _writer = list.writer_uses_memory(p.stages.iter().any(|s| s.memory.is_some()));
        // A depth copy of ours (`crate::twin`) since the last one ran a
        // compute pipeline.
        if list.take_rebind() {
            (self.host_pipeline, self.host_roots[1]) = (0, 0);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them. Title memory's views need a view heap: ours where
        // the title binds none (the BVH builder's dispatches may not).
        let memory_heap = self.heaps[0] == 0
            && p.stages
                .iter()
                .any(|s| s.memory.is_some() || has_root_views(&s.translated().host));
        self.bind_heaps(list, memory_heap);
        // Records mode (`crate::records`): a program reading its views by
        // record needs the bound view heap's canonical and reserved slots.
        let records = crate::records::on()
            && p.stages
                .iter()
                .any(|s| crate::records::program(&s.translated().host));
        if records {
            let region = (self.heaps[0] != 0)
                .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                .flatten()
                .and_then(|h| h.records_region_made());
            if region.is_none() {
                once!("a program reading views by record without a records heap bound: dropped");
                not_run("records without a records heap");
                return false;
            }
        }
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            if compute {
                list.set_compute_root_signature(&p.root);
            } else {
                list.set_graphics_root_signature(&p.root);
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            list.set_pipeline_state(&p.pso);
            // Also reached after the indirect clamp invalidates the pipeline.
            if !compute {
                self.apply_depth_bounds(list);
            }
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
            list.mark_pipeline(&p.name);
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::binding(&p.name);
        // The bound view heap's mark table and the bitmap shaders mark
        // their writes through views in (`crate::shadow::copy_back_marks`).
        let marks = if let Some((table_param, bitmap_param)) = p.marks {
            let heap = match self.heaps[0] {
                0 => crate::memory::heap(),
                h => crate::descriptor::heap(h as This).host(),
            };
            // Shaders using title memory mark in a bitmap of their own, held
            // back while their results are (`crate::memory::withholding`).
            let memory = p.stages.iter().any(|s| s.memory.is_some());
            let (Some(table), Some(bitmap)) = (
                heap.and_then(|h| h.marks()),
                crate::shadow::view_writes(memory),
            ) else {
                once!("a shader marking its writes without a view heap: dropped");
                not_run("write marks without a view heap");
                return false;
            };
            list.keep(table);
            list.note_marks();
            if memory {
                list.note_memory_marks();
            }
            // SAFETY: `table` lives while the list holds it, `bitmap` for good.
            let table = unsafe { table.GetGPUVirtualAddress() };
            if compute {
                list.set_compute_srv(table_param, table);
                list.set_compute_uav(bitmap_param, bitmap);
            } else {
                list.set_graphics_srv(table_param, table);
                list.set_graphics_uav(bitmap_param, bitmap);
            }
            Some((table_param, table, bitmap_param, bitmap))
        } else {
            None
        };
        // Shaders taking views from the heap itself read (or write) views no
        // table names: everything the bound heap's views reach is brought up
        // to date at submission (`crate::bindless`).
        if p.stages.iter().any(|s| s.translated().host.heap) {
            let writes = p.stages.iter().any(|s| s.translated().host.heap_writes);
            if writes {
                list.note_unknown_gpu_write();
            }
            if self.heaps[0] != 0 {
                let title_heap = crate::descriptor::heap(self.heaps[0] as This);
                if let Some(host) = title_heap.host() {
                    list.defer_heap(&host.viewed);
                    for buffer in host.widened_buffers() {
                        list.mark_widened_read(&buffer);
                    }
                    if writes {
                        list.mark_widened_heap(&host.viewed);
                    }
                    // Records mode: what the canonical slots view, and the
                    // buffers read by address get their copies.
                    if records && let Some(viewed) = crate::records::viewed(host) {
                        crate::records::heap_read();
                        list.defer_heap(viewed);
                        for buffer in crate::records::widened_buffers(host) {
                            list.mark_widened_read(&buffer);
                        }
                        if writes {
                            list.mark_widened_heap(viewed);
                        }
                    }
                    if crate::heap_worker::on() {
                        static KICKED_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
                        let frame = crate::queue::presented();
                        if KICKED_FRAME.load(Ordering::Relaxed) != frame
                            && KICKED_FRAME.swap(frame, Ordering::Relaxed) != frame
                        {
                            crate::heap_worker::kick(title_heap);
                        }
                    }
                }
            }
            crate::bindless::note_draw(writes);
        }
        #[cfg(feature = "diagnostics")]
        self.bound_fresh.clear();
        for stage in &p.stages {
            let t = stage.translated();
            self.table_failed = false;
            // The view addresses exist before the stage's tables are made:
            // a table made afresh enters its views' addresses there.
            if stage.view_addresses.is_some() && self.heaps[0] != 0 {
                let _ = crate::descriptor::heap(self.heaps[0] as This)
                    .host()
                    .and_then(|h| h.view_addresses());
            }
            // Records v2: the views the stage reads at heap indices of ours.
            self.record_places.clear();
            self.record_places.extend(
                t.host
                    .user_data
                    .iter()
                    .filter(|u| u.root == RootType::Other(tarpon_shader::emit::USER_RECORD_VIEW))
                    .map(|u| (u.slot, u.dword)),
            );
            let made = self.tables(
                list,
                &t.used,
                &t.used_written,
                t.write_unknown,
                &t.host.half_views,
                compute,
                records && crate::records::program(&t.host),
            );
            // A depth copy of ours made readable a texture the tables hold
            // (`crate::twin`), with a compute pipeline: this one's again
            // (root arguments are set below).
            if list.take_rebind() {
                if compute {
                    list.set_compute_root_signature(&p.root);
                    if let Some((tp, table, bp, bitmap)) = marks {
                        list.set_compute_srv(tp, table);
                        list.set_compute_uav(bp, bitmap);
                    }
                }
                list.set_pipeline_state(&p.pso);
                self.host_pipeline = p.pso.as_raw() as usize;
                self.host_roots[1] = if compute { root } else { 0 };
            }
            if self.table_failed {
                static DROPPED_TABLES: AtomicU64 = AtomicU64::new(0);
                let n = DROPPED_TABLES.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_power_of_two() {
                    tracing::warn!(
                        dropped = n,
                        "a draw or dispatch dropped: no dynamic slots for its tables"
                    );
                }
                not_run("no dynamic slots for its tables");
                return false;
            }
            // Root views a shader reads as title memory: the copies holding
            // their addresses go into the page table.
            let mut roots = Vec::new();
            if let Some((param, _dwords)) = stage.user_data {
                let count = _dwords as usize;
                let mut stack = [0u32; 64];
                let mut overflow = Vec::new();
                let values: &mut [u32] = if count <= stack.len() {
                    &mut stack[..count]
                } else {
                    overflow.resize(count, 0);
                    &mut overflow
                };
                for u in &t.host.user_data {
                    if u.root == RootType::Descriptor
                        && u.dword == 0
                        && let Some(Root::View(address)) =
                            self.roots_ref(compute).get(usize::from(u.slot))
                        && *address != 0
                        && let Some(shadow) = crate::shadow::find(*address, 1)
                    {
                        let uav = t.used.iter().any(|r| {
                            r.slot == u.slot
                                && r.root == RootType::Descriptor
                                && r.kind == ResourceType::Uav
                        });
                        roots.push((*address, uav.then_some(shadow)));
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None if is_root_view_offset(u) => {
                            // Where the root address lies in the copy its view shows.
                            let offset = match self.roots_ref(compute).get(usize::from(u.slot)) {
                                Some(&Root::View(0)) => Some(0),
                                Some(&Root::View(address)) => crate::shadow::find(address, 1)
                                    .and_then(|s| u32::try_from(s.offset(address)).ok()),
                                _ => None,
                            };
                            match offset {
                                Some(offset) => offset,
                                None => {
                                    not_run(
                                        "a root view's offset: no root view, or outside title buffers",
                                    );
                                    return false;
                                }
                            }
                        }
                        None if is_root_view(u) => {
                            let uav = u.dword == tarpon_shader::emit::ROOT_UAV_VIEW;
                            let read_end = t
                                .host
                                .root_srv_bytes
                                .iter()
                                .find_map(|&(slot, end)| (slot == u.slot).then_some(end));
                            match self.root_view(list, compute, u.slot, uav, read_end) {
                                Some((slot, _)) => slot,
                                None => return false,
                            }
                        }
                        None if u.root
                            == RootType::Other(tarpon_shader::emit::USER_DEPTH_BOUNDS) =>
                        {
                            self.depth_bounds_word(u.dword)
                        }
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                if compute {
                    list.set_compute_constants(param, values, 0);
                } else {
                    list.set_graphics_constants(param, values, 0);
                }
            }
            for (views, kind) in [
                (&stage.root_cbvs, 0),
                (&stage.root_srvs, 1),
                (&stage.root_uavs, 2),
            ] {
                for &(slot, param) in views {
                    if kind == 1 && slot == tarpon_shader::emit::VIEW_STRIDES {
                        // The bound view heap's stride table; without one
                        // the shader would read an unbound root view.
                        let heap = (self.heaps[0] != 0)
                            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                            .flatten();
                        let Some(table) = heap.and_then(|h| h.strides()) else {
                            once!("a shader reads view strides without a view heap: dropped");
                            not_run("view strides without a view heap");
                            return false;
                        };
                        list.keep(table);
                        // SAFETY: the table lives while the list holds it.
                        let gpu = unsafe { table.GetGPUVirtualAddress() };
                        if compute {
                            list.set_compute_srv(param, gpu);
                        } else {
                            list.set_graphics_srv(param, gpu);
                        }
                        continue;
                    }
                    let gpu = match self.roots_ref(compute).get(usize::from(slot)) {
                        Some(Root::View(address)) if *address != 0 => {
                            let found = root_view(list, *address, kind == 1, kind == 2);
                            if found.is_none() {
                                once!(
                                    slot,
                                    address = format_args!("{:#x}", *address),
                                    "a shader uses a direct root view outside title memory"
                                );
                            }
                            found
                        }
                        Some(Root::View(_)) => None,
                        _ => {
                            once!(slot, "a shader reads a root view the title did not set");
                            None
                        }
                    };
                    let Some(gpu) = gpu.or_else(|| {
                        let host = crate::host::host()?;
                        if kind == 2 {
                            host.sink_root_uav()
                        } else {
                            host.zero_root_read()
                        }
                    }) else {
                        not_run("no fallback buffer for a null or unmapped root view");
                        return false;
                    };
                    if compute {
                        match kind {
                            0 => list.set_compute_cbv(param, gpu),
                            1 => list.set_compute_srv(param, gpu),
                            _ => list.set_compute_uav(param, gpu),
                        }
                    } else {
                        match kind {
                            0 => list.set_graphics_cbv(param, gpu),
                            1 => list.set_graphics_srv(param, gpu),
                            _ => list.set_graphics_uav(param, gpu),
                        }
                    }
                }
            }
            if let Some(param) = stage.view_addresses {
                let gpu = (self.heaps[0] != 0)
                    .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
                    .flatten()
                    .and_then(|h| h.view_addresses());
                let Some((buffer, gpu)) = gpu else {
                    once!("a shader reading a view's address dropped: no view heap");
                    not_run("view addresses without a view heap");
                    return false;
                };
                list.keep(buffer);
                if compute {
                    list.set_compute_srv(param, gpu);
                } else {
                    list.set_graphics_srv(param, gpu);
                }
            }
            if let Some(param) = stage.memory {
                let Some((table, dirty)) = self.memory_map(list) else {
                    once!("a shader reading title memory dropped: no view heap or page table");
                    not_run("title memory without a view heap or page table");
                    return false;
                };
                crate::memory::note_use(&p.name);
                // What shaders write through a root UAV goes back by its
                // bytes, as through root views ([`root_view`]).
                for (address, shadow) in &roots {
                    if let (Some(shadow), Some((_, map))) = (shadow, &self.memory) {
                        let len = shadow.left(*address).min(1 << 20);
                        shadow.refresh(list, *address, len);
                        shadow.gpu_writes(list, *address, len, false);
                        map.precise(*address, len);
                    }
                }
                if compute {
                    list.set_compute_srv(param, table);
                    if let Some(param) = stage.memory_dirty {
                        list.note_memory_program(stage.memory_stores);
                        list.set_compute_uav(param, dirty);
                    }
                } else {
                    list.set_graphics_srv(param, table);
                    if let Some(param) = stage.memory_dirty {
                        list.note_memory_program(stage.memory_stores);
                        list.set_graphics_uav(param, dirty);
                    }
                }
            }
        }
        if !compute {
            bake_sources::prepare_bake_sources(self, list, p);
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::binding("");
        true
    }

    /// The heap index of a raw view (`uav`: unordered access) of the host
    /// copy holding the root view the title set at root parameter `slot`,
    /// and the root address's byte offset in it: a dynamic slot of the view
    /// heap the shader indexes, made once per list and copy; the range from
    /// the root address brought up to date at submission
    /// (`tarpon_shader::emit`, "Root SRVs and root UAVs"). None if the
    /// draw must be dropped: no root view set, or no dynamic slot.
    /// The copy is brought up to date from the root address to its end: a
    /// shader can follow offsets the root view itself contains. If the
    /// translator proves all read offsets, only the corresponding prefix
    /// needs refreshing. The host view still covers the whole copy.
    /// shortcut: what shaders write through a root UAV goes back to title
    /// memory for 1 MiB from its address, as before the views.
    fn root_view(
        &mut self,
        list: &HostList,
        compute: bool,
        slot: u8,
        uav: bool,
        read_end: Option<u32>,
    ) -> Option<(u32, u32)> {
        let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) else {
            once!(
                slot,
                "a shader reads a root view the title did not set: dropped"
            );
            not_run("a root view the title did not set");
            return None;
        };
        let (key, host) = match self.heaps[0] {
            0 => (MEMORY_HEAP, crate::memory::heap()),
            h => (
                std::ptr::from_ref(crate::descriptor::heap(h as This)) as usize,
                crate::descriptor::heap(h as This).host(),
            ),
        };
        let Some(host) = host else {
            not_run("a root view without a host view heap");
            return None;
        };
        if address == 0 {
            let index = host.null_root_view(uav);
            if index.is_none() {
                not_run("no null root buffer view in the host heap");
            }
            return index.map(|slot| (slot, 0));
        }
        let Some(shadow) = crate::shadow::find(address, 1) else {
            not_run("a root view outside title buffers");
            return None;
        };
        let Some(offset) = u32::try_from(shadow.offset(address)).ok() else {
            not_run("a root view 4 GiB or more into its copy");
            return None;
        };
        let len = shadow.left(address);
        let (refresh_at, refresh_len) = if uav && shadow.marked() {
            shadow.page_range(address, len)
        } else if !uav
            && offset.is_multiple_of(4)
            && let Some(end) = read_end.filter(|&end| offset.checked_add(end).is_some())
        {
            (address, len.min(u64::from(end)))
        } else {
            (address, len)
        };
        shadow.refresh(list, refresh_at, refresh_len);
        if uav {
            // Writes through the view are marked wherever they land in the
            // copy; else declared for 1 MiB.
            let len = if shadow.marked() {
                shadow.left(address)
            } else {
                shadow.left(address).min(1 << 20)
            };
            shadow.gpu_writes(list, address, len, true);
        }
        let copy = std::sync::Arc::as_ptr(&shadow) as usize;
        if let Some(&index) = self.root_slots.get(&(key, copy, uav)) {
            return Some((index, offset));
        }
        let (run_heap, next, end) = self.root_run;
        if run_heap != key || next >= end {
            let Some(first) = host.dynamic(ROOT_VIEW_RUN) else {
                once!("no dynamic slots for root views: dropped");
                not_run("no dynamic slots for root views");
                return None;
            };
            self.dynamic.push((key, host.id(), first, ROOT_VIEW_RUN));
            self.root_run = (key, first, first + ROOT_VIEW_RUN);
        }
        let index = self.root_run.1;
        self.root_run.1 += 1;
        ROOT_VIEW_SLOTS.fetch_add(1, Ordering::Relaxed);
        // To the copy's end in its buffer: `offset` counts from the buffer's start.
        let (start, len) = shadow.range();
        host.raw_view_at(
            index,
            Some(&shadow.buffer),
            0,
            shadow.offset(start + len) & !3,
            uav,
        );
        if uav {
            host.set_mark(index, shadow.mark_entry(shadow.range().0));
        }
        self.root_slots.insert((key, copy, uav), index);
        Some((index, offset))
    }

    /// Gives the host list the title's heaps if it has others.
    /// The heaps a list must have bound before a root signature that indexes
    /// them directly is set: the title's of each kind, and ours for a kind it
    /// binds none of — D3D12 requires a heap of both kinds to be bound before
    /// such a signature (the debug layer's id 1419), and breaking that rule
    /// removes the device on NVIDIA. Compute lists that only read views are
    /// the case: they bind no sampler heap, and every signature we make says
    /// its sampler heap is indexed directly.
    fn wanted(title: [usize; 2], memory_heap: bool) -> [usize; 2] {
        let sampler = if title[1] != 0 {
            title[1]
        } else {
            SAMPLERS_OURS
        };
        let views = if memory_heap { MEMORY_HEAP } else { title[0] };
        [views, sampler]
    }

    /// Gives the host list the title's heaps if it has others.
    fn bind_heaps(&mut self, list: &HostList, memory_heap: bool) {
        let want = Self::wanted(self.heaps, memory_heap);
        if self.host_heaps != want {
            let mut heaps: Vec<ID3D12DescriptorHeap> = self
                .heaps
                .iter()
                .filter(|&&h| h != 0 && h != SAMPLERS_OURS)
                .filter_map(|&h| crate::descriptor::heap(h as This).host())
                .map(|h| h.heap.clone())
                .collect();
            if memory_heap && let Some(h) = crate::memory::heap() {
                heaps.insert(0, h.heap.clone());
            }
            if want[1] == SAMPLERS_OURS {
                match crate::descriptor::fallback_samplers() {
                    Some(h) => {
                        tracing::debug!("the title binds no sampler heap: binding ours");
                        heaps.push(h.heap.clone());
                    }
                    None => {
                        once!("no sampler heap of ours to bind");
                    }
                }
            }
            heaps.iter().for_each(|h| list.keep(h));
            let heap_refs: Vec<_> = heaps.iter().collect();
            crate::backend::HostExecution::set_descriptor_heaps(list, &heap_refs);
            self.host_heaps = want;
            self.host_roots = [0; 2];
        }
    }

    /// `ClearUnorderedAccessViewUint` or `...Float` (`float`): the view the
    /// title made at `cpu` (its CPU handle; the GPU one names the same view
    /// in the bound heap) cleared to `values` on the host, through a
    /// dynamic slot of the bound view heap that the list holds until reset.
    pub(crate) fn clear_unordered(
        &mut self,
        list: &HostList,
        cpu: u64,
        values: [u32; 4],
        float: bool,
        rects: &[RECT],
    ) {
        let Some(view) = crate::descriptor::view(cpu) else {
            once!("an unordered access clear of a slot without a view");
            return;
        };
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        let (Some(heap), Some(host)) = (heap, crate::host::host()) else {
            once!("an unordered access clear without a bound view heap");
            return;
        };
        let Some(visible) = heap.host() else { return };
        let Some(slot) = visible.dynamic(1) else {
            return;
        };
        self.dynamic
            .push((std::ptr::from_ref(heap) as usize, visible.id(), slot, 1));
        visible.make_at(slot, &view);
        let at = host.cpu_view();
        let Some(resource) = crate::descriptor::host::make_view(&view, at) else {
            once!("an unordered access clear of a view the host cannot make");
            return;
        };
        let written = UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        readable(list, &written, &view, false);
        self.bind_heaps(list, false);
        list.keep(&resource);
        let gpu = visible.gpu(slot);
        let clear_rects: Vec<_> = rects
            .iter()
            .map(|r| crate::backend::ClearRect {
                left: r.left,
                top: r.top,
                right: r.right,
                bottom: r.bottom,
            })
            .collect();
        if float {
            crate::backend::HostRenderTargets::clear_unordered_access_view_float(
                list,
                &gpu,
                &at,
                &resource,
                values.map(f32::from_bits),
                &clear_rects,
            );
        } else {
            crate::backend::HostRenderTargets::clear_unordered_access_view_uint(
                list,
                &gpu,
                &at,
                &resource,
                values,
                &clear_rects,
            );
        }
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32) {
        self.dispatch_x(list, x, y, z, 0);
    }

    /// Runs a dispatch with the console's dispatch flags (`DispatchX`), of
    /// which the host follows [`THREAD_DIMENSIONS`]: the counts are then
    /// threads, run as the groups that hold them. Where the last group
    /// along x is a part of one, the pipeline's form whose lanes past the
    /// count leave runs instead (`crate::pipeline::thread_limited`).
    pub(crate) fn dispatch_x(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        if kind_skipped(3) || crate::pipeline::left_out(self.pipeline as This) {
            return;
        }
        note_class(list, true);
        if let Some(hash) = crate::pipeline::traced_dispatch(self.pipeline as This) {
            static N: AtomicU64 = AtomicU64::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 400 {
                tracing::info!(%hash, x, y, z, flags, frame = crate::queue::presented(), "traced dispatch");
            }
        }
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            dropped(list, self.pipeline, "dispatch");
            return;
        }
        // The acceleration-structure builder runs whole or not at all
        // (`pipeline::builder`).
        if crate::pipeline::held_back(self.pipeline as This) {
            once!("a dispatch of the BVH builder held back");
            HELD.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            dropped(list, self.pipeline, "dispatch");
            return;
        }
        // A ray pass with no structure to work on (`TARPON_RAY_SKIP`,
        // `crate::ray_skip`): left out, and counted there, not as dropped.
        if crate::pipeline::ray_pass_left_out(self.pipeline as This) {
            // The list still takes part in the title-memory page table: the Metal builds read geometry through the
            // table's copies (`external::rt_memory`), and a run whose every ray pass is left out until a structure
            // is bound would otherwise never create one (nothing builds, so nothing is ever bound).
            if crate::ray_skip::leftout_map() {
                let _ = self.memory_map(list);
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                format!(
                    "LEFT OUT dispatch {x}x{y}x{z} (TARPON_RAY_SKIP) {}",
                    crate::pipeline::shaders_of(self.pipeline as This)
                )
            });
            return;
        }
        let Some(mut p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            dropped(list, self.pipeline, "dispatch");
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        let threads = [x, y, z];
        let counted = flags & THREAD_DIMENSIONS != 0 && thread_dimensions();
        let size = counted
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        if counted && size.is_none() {
            once!(pipeline = %p.name, "a dispatch counted in threads without the program's group size: run as groups");
        }
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        // The word that tells such a form's lanes how many threads run.
        let mut limit = None;
        if let Some(size) = size {
            let partial = (0..3).any(|i| !threads[i].is_multiple_of(size[i]));
            let limited = (partial && size[1..] == [1, 1])
                .then(|| crate::pipeline::thread_limited(p))
                .flatten();
            note_counted_in_threads(&p.name, threads, size, partial, limited.is_some());
            if let Some(limited) = limited {
                p = limited;
                limit = compute_word(p, tarpon_shader::emit::USER_DISPATCH_THREADS_X);
            }
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            dropped(list, self.pipeline, "dispatch");
            return;
        }
        if let Some((param, word)) = limit {
            list.set_compute_constant(param, threads[0], word);
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(
                format!("dispatch {x}x{y}x{z} (asked {threads:?}, flags {flags:#x})"),
                true,
            )
        });
        #[cfg(feature = "diagnostics")]
        self.probe_small(list, true);
        crate::census::direct(
            &p.name,
            [x, y, z],
            p.stages.first().and_then(|s| s.translated().threads),
        );
        // A program that proves its reads in bounds (`pipeline::bounds_pair`,
        // `TARPON_BOUNDS_PROOF`): its unchecked and checked forms both run,
        // the one the proof does not hold for leaves at once.
        if limit.is_none()
            && let Some((unchecked, checked)) = crate::pipeline::bounds_pair(p)
        {
            for form in [unchecked, checked] {
                if !self.bind(list, form, true) {
                    DROPPED.fetch_add(1, Ordering::Relaxed);
                    dropped(list, self.pipeline, "dispatch");
                    return;
                }
                list.dispatch(x, y, z);
            }
        } else {
            list.dispatch(x, y, z);
        }
        self.probe_hdr_compute(list);
        #[cfg(feature = "diagnostics")]
        self.probe_written(list);
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        list.note_work(true);
        self.ambient(list);
    }

    /// After a dispatch: the stand-in for ray-traced indirect light
    /// (`crate::ambient`, `TARPON_AMBIENT=1`; from Belobug 0603123), if the
    /// program is one it follows. Its pass sets a view heap, a compute root
    /// signature and a pipeline of its own: the title's are set again by the
    /// next draw or dispatch.
    fn ambient(&mut self, list: &HostList) {
        if !crate::ambient::on() {
            return;
        }
        let role = crate::pipeline::ambient_role(self.pipeline as This);
        let estimate = crate::ambient_estimate::roles();
        if role & (crate::ambient::RESOLVES | crate::ambient::ENDS_REFLECTIONS | estimate) == 0 {
            return;
        }
        let Some(stage) =
            crate::pipeline::host_pipeline(self.pipeline as This).and_then(|p| p.stages.first())
        else {
            return;
        };
        // The texture viewed at a place of one of the program's tables, if
        // its code uses that place as `kind`; the view stays pinned while
        // the pass is recorded.
        let image = |kind: ResourceType, (slot, offset): (u8, u32)| {
            stage.translated().used.iter().find(|u| {
                u.kind == kind
                    && u.root == RootType::Table
                    && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let pin = crate::descriptor::view(table + u64::from(offset) * 4)?;
            // A texture the title placed in memory itself: the resource made
            // for that memory.
            let placed = crate::descriptor::host::placed_texture(&pin);
            let texture = match (placed.as_ref().unwrap_or(&pin), kind) {
                (&View::Unordered(r, ..), ResourceType::Uav) => r,
                (&View::Shader(r, _), ResourceType::Srv) => r,
                _ => 0,
            };
            (texture != 0).then_some((pin, texture as This))
        };
        let recorded = if crate::ambient_estimate::on() {
            // The estimate in the constant's place (`TARPON_AMBIENT=estimate`,
            // from avatarmanz 82ca1347).
            use crate::ambient_estimate as estimate;
            if role & estimate::KEEPS != 0 {
                match &image(ResourceType::Uav, estimate::RADIANCE) {
                    Some((_, radiance)) => estimate::keep(list, *radiance),
                    None => {
                        once!(
                            "no ambient estimate: the light visible surfaces send out is not at its place in the table"
                        );
                        false
                    }
                }
            } else if role & estimate::LIGHTS_AIR != 0 {
                // (Nothing unless `TARPON_AMBIENT_AIR` is set.)
                match &image(ResourceType::Uav, estimate::AIR) {
                    Some((_, scattered)) => estimate::air(list, *scattered),
                    None => false,
                }
            } else if role & crate::ambient::RESOLVES != 0 {
                let light = image(ResourceType::Uav, crate::ambient::LIGHT);
                let depth = image(ResourceType::Srv, crate::ambient::DEPTH);
                match &light {
                    Some((_, light)) => estimate::raise(list, *light, depth.as_ref().map(|d| d.1)),
                    None => {
                        once!(
                            "no ambient estimate: the resolve's light image is not at its place in the table"
                        );
                        false
                    }
                }
            } else {
                // The reflections, held to the light around.
                match &image(ResourceType::Uav, crate::ambient::REFLECTIONS) {
                    Some((_, reflections)) => estimate::hold(list, *reflections),
                    None => false,
                }
            }
        } else if role & crate::ambient::RESOLVES != 0 {
            let light = image(ResourceType::Uav, crate::ambient::LIGHT);
            let depth = image(ResourceType::Srv, crate::ambient::DEPTH);
            match &light {
                Some((_, light)) => {
                    crate::ambient::raise(list, *light, depth.as_ref().map(|d| d.1))
                }
                None => {
                    once!(
                        "no ambient light: the resolve's light image is not at its place in the table"
                    );
                    false
                }
            }
        } else {
            // The reflections, held to the light around.
            match &image(ResourceType::Uav, crate::ambient::REFLECTIONS) {
                Some((_, reflections)) => crate::ambient::hold(list, *reflections),
                None => false,
            }
        };
        if recorded {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| "the ambient light's pass (TARPON_AMBIENT)".into());
            self.host_state_lost();
        }
    }

    /// The title pipeline the next draw or dispatch runs (null: none set).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn title_pipeline(&self) -> usize {
        self.pipeline
    }

    /// Flushes any pending RTV probes recorded during `TARPON_HDR_PROBE`.
    pub(crate) fn flush_hdr_probe(&mut self, list: &HostList) {
        let Some((targets, shaders)) = self.hdr_rtvs.take() else {
            return;
        };
        if !crate::hdr_probe::active() {
            return;
        }
        const RENDER_TARGET: u32 = 0x4;
        for resource in targets {
            crate::hdr_probe::probe_texture(list, resource as This, RENDER_TARGET, "rtv", &shaders);
        }
    }

    /// Marks the currently bound RTVs dirty for `TARPON_HDR_PROBE`; zero cost
    /// outside the single targeted world frame.
    fn note_hdr_draw(&mut self) {
        if !crate::hdr_probe::active() || self.targets.is_empty() {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        self.hdr_rtvs = Some((self.targets.clone(), p.name.clone()));
    }

    /// Probes HDR/color UAV textures written by the just-recorded compute
    /// dispatch when `TARPON_HDR_PROBE` is active.
    fn probe_hdr_compute(&mut self, list: &HostList) {
        if !crate::hdr_probe::active() {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        const UNORDERED: u32 = 0x8;
        for stage in &p.stages {
            for u in stage
                .translated()
                .used
                .iter()
                .filter(|u| u.kind == ResourceType::Uav)
            {
                let (RootType::Table, Some(Root::Table(table))) =
                    (u.root, self.compute.get(usize::from(u.slot)))
                else {
                    continue;
                };
                let Some(view) =
                    crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                else {
                    continue;
                };
                let placed = crate::descriptor::host::placed_texture(&view);
                let view = placed.as_ref().unwrap_or(&view);
                let View::Unordered(r, ..) = view else {
                    continue;
                };
                let key = (self.pipeline, *r);
                if self.hdr_last_compute == key {
                    continue;
                }
                self.hdr_last_compute = key;
                crate::hdr_probe::probe_texture(list, *r as This, UNORDERED, "uav", &p.name);
            }
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for (i, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in t.host.user_data.iter().filter(|u| !is_root_view(u)) {
                let v = self.user_value(compute, u.slot, u.root, u.dword);
                // A table made afresh: the shader was given that table's
                // offset, and reads none of the title's slots there.
                if let Some(offset) = self.fresh(i, u.slot).filter(|_| u.root == RootType::Table) {
                    let _ = write!(
                        text,
                        " u{}={offset:#x} [heap {}: table made afresh, the title's at {}]",
                        u.index,
                        offset / 32,
                        v / 32
                    );
                    continue;
                }
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                    // A slot the host never made: what the title's memory
                    // holds there (our record, zeros, or words it wrote itself).
                    if slot == "null" && self.heaps[0] != 0 {
                        let at = crate::descriptor::heap(self.heaps[0] as This).start
                            + u64::from(index) * 32;
                        let mut words = [0u8; 32];
                        if crate::host::read_into(at as *const u8, &mut words) {
                            let w: Vec<u32> = words
                                .chunks(4)
                                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect();
                            let _ = write!(text, " (title words {w:x?}");
                            if let Some(view) = crate::descriptor::view(at) {
                                let _ = write!(text, ": {}", describe(Some(&*view)));
                            }
                            let _ = write!(text, ")");
                        }
                    }
                }
            }
            let viewed = t
                .host
                .user_data
                .iter()
                .filter(|u| is_root_view(u))
                .map(|u| u.slot);
            let slots: std::collections::BTreeSet<u8> = stage
                .root_cbvs
                .iter()
                .chain(&stage.root_srvs)
                .map(|r| r.0)
                .chain(viewed)
                .collect();
            for slot in slots {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    // Its first dwords (a vertex stream header, say).
                    let mut head = [0u8; 16];
                    let head =
                        crate::host::read_into(*address as *const u8, &mut head).then(|| {
                            head.chunks(4)
                                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect::<Vec<_>>()
                        });
                    let _ = write!(
                        text,
                        " root{slot}={address:#x} host {host:x?} head {head:x?}"
                    );
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute, true));
        if !compute {
            let mem =
                |r: usize| crate::resource::texture_memory(r as This).map_or(0, |(p, _)| p as u64);
            let targets: Vec<String> = self
                .targets
                .iter()
                .map(|&t| format!("{t:#x} mem {:#x}", mem(t)))
                .collect();
            let _ = write!(
                text,
                " targets {targets:?} depth {:#x} mem {:#x}",
                self.depth,
                mem(self.depth)
            );
        }
        text
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        if kind_skipped(0) || crate::pipeline::left_out(self.pipeline as This) {
            return;
        }
        note_class(list, false);
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = self.prepare(list, false, true) && list.dispatch_mesh(x, 1, 1);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("mesh {x}"), false));
            self.note_hdr_draw();
            DRAWN.fetch_add(1, Ordering::Relaxed);
            list.note_work(false);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            dropped(list, self.pipeline, "mesh");
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn entry_begin(
        &mut self,
        list: &HostList,
        ready_slot: Option<(&crate::descriptor::host::HostHeap, u32)>,
        handle: u64,
        kind: ResourceType,
    ) -> EntryMemo {
        let mode = table_memo();
        if mode == 0 {
            return EntryMemo::Off;
        }
        // SAFETY: `handle` has been validated as belonging to a live title
        // descriptor heap by the caller.
        let bytes = unsafe { (handle as *const [u64; 4]).read_unaligned() };
        let tested = TESTED_DEPTH.with(std::cell::Cell::get);
        let key = (handle, kind, tested.0);
        let epoch = list.epoch();
        let deferred_epoch = list.deferred_epoch();
        memo_count(0);
        let (hit, depth_hit) = match self.entry_memo.get(&key) {
            None => {
                memo_count(5);
                share_count(list as *const HostList as usize, key, bytes);
                (false, false)
            }
            Some(&(saved_bytes, _, _, _)) if saved_bytes != bytes => {
                memo_count(5);
                (false, false)
            }
            Some(&(_, saved_deferred_epoch, _, _)) if saved_deferred_epoch != deferred_epoch => {
                memo_count(6);
                (false, false)
            }
            Some(&(_, _, depth_hit, seen)) => {
                let slot_ok = ready_slot.is_none_or(|(host, index)| host.slot_ready(index, handle));
                if !slot_ok {
                    memo_count(7);
                    (false, false)
                } else {
                    match copy_stands(list, seen, handle) {
                        CopyStatus::Valid => (true, depth_hit),
                        CopyStatus::Transitioned => {
                            memo_count(6);
                            (false, false)
                        }
                        CopyStatus::Replaced => {
                            memo_count(7);
                            (false, false)
                        }
                    }
                }
            }
        };
        if hit {
            memo_count(1);
            if mode == 1 {
                if depth_hit {
                    TESTED_DEPTH.with(|d| d.set((tested.0, true)));
                }
                return EntryMemo::Skip;
            }
        }
        TESTED_DEPTH.with(|d| d.set((tested.0, false)));
        EntryMemo::Do {
            key,
            bytes,
            hit,
            epoch,
            deferred_epoch,
            steps: list.deferred_steps(),
            depth_before: tested,
            depth_hit,
        }
    }

    fn entry_end(&mut self, list: &HostList, memo: EntryMemo, view: Option<&View>, writes: bool) {
        let EntryMemo::Do {
            key,
            bytes,
            hit,
            epoch,
            deferred_epoch,
            steps,
            depth_before,
            depth_hit,
        } = memo
        else {
            return;
        };
        let depth = TESTED_DEPTH.with(std::cell::Cell::get).1;
        TESTED_DEPTH.with(|d| d.set((depth_before.0, depth_before.1 || depth)));
        if hit {
            if list.epoch() != epoch || list.deferred_epoch() != deferred_epoch {
                memo_count(2);
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 20 {
                    tracing::warn!(
                        handle = format_args!("{:#x}", key.0),
                        kind = ?key.1,
                        tested = format_args!("{:#x}", key.2),
                        ?view,
                        "table memo (verify): remembered entry changed list epoch"
                    );
                }
            }
            if list.deferred_steps() != steps {
                memo_count(3);
                static SAID_STEPS: AtomicU64 = AtomicU64::new(0);
                if SAID_STEPS.fetch_add(1, Ordering::Relaxed) < 20 {
                    tracing::warn!(
                        handle = format_args!("{:#x}", key.0),
                        kind = ?key.1,
                        steps_before = steps,
                        steps_after = list.deferred_steps(),
                        "table memo (verify): remembered entry changed deferred steps"
                    );
                }
            }
            if depth != depth_hit {
                memo_count(4);
                static SAID_DEPTH: AtomicU64 = AtomicU64::new(0);
                if SAID_DEPTH.fetch_add(1, Ordering::Relaxed) < 20 {
                    tracing::warn!(
                        handle = format_args!("{:#x}", key.0),
                        kind = ?key.1,
                        depth_before = depth_hit,
                        depth_after = depth,
                        "table memo (verify): remembered entry changed depth test"
                    );
                }
            }
        }
        if self.entry_memo.len() >= 1 << 16 {
            self.entry_memo.clear();
        }
        match view.and_then(|v| memo_copy(v, key.1, writes)) {
            Some(seen) => {
                self.entry_memo
                    .insert(key, (bytes, list.deferred_epoch(), depth, seen));
            }
            None => {
                memo_count(8);
                self.entry_memo.remove(&key);
            }
        }
    }

    fn table_entry(&mut self, list: &HostList, u: &UsedResource, compute: bool, writes: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        let samplers = heap.samplers();
        let uav_writes = u.kind == ResourceType::Uav && writes;
        let memo = if !uav_writes {
            self.entry_begin(list, Some((host, index)), handle, u.kind)
        } else {
            EntryMemo::Off
        };
        if matches!(memo, EntryMemo::Skip) {
            return;
        }
        let view = host.mirror(index, handle, true);
        if let Some(view) = &view {
            readable_entry(list, u, view, true, writes);
        }
        if !samplers {
            list.defer_slot(&host.viewed, index);
        }
        self.entry_end(list, memo, view.as_deref(), writes);
    }

    /// Records mode (`crate::records`): the table entry `u` of a program
    /// that reads its views by record. The canonical view its record names
    /// is made for the draw (a texture with its host texture), what the view
    /// reads is got ready as for a title slot, and when the list is
    /// submitted the record the slot holds then is looked at again: the
    /// buffer range its view reads is brought up to date, as a `Slot` step
    /// does for a title slot (the title may rewrite the slot in between; a
    /// program reads the record there when it runs). Samplers are made as
    /// without records.
    fn record_entry(&mut self, list: &HostList, u: &UsedResource, compute: bool, writes: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        if heap.samplers() {
            return self.table_entry(list, u, compute, writes);
        }
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        // The draws' memo, as for a title slot: by the record's bytes, with
        // the canonical slot's readiness where the record names one.
        let uav_writes = u.kind == ResourceType::Uav && writes;
        let memo = match crate::records::memo_slot(host, handle) {
            Some(ready) if !uav_writes && !crate::records::checking() => {
                self.entry_begin(list, ready, handle, u.kind)
            }
            _ => EntryMemo::Off,
        };
        if matches!(memo, EntryMemo::Skip) {
            return;
        }
        let view = crate::records::entry(host, index, handle);
        // Records v2: the program finds the slot's view in the heap's cells,
        // which a round wrote; the draw tells the slot it names, as a draw
        // makes a title slot it names.
        if crate::records::v2() {
            crate::records::tell_one(
                std::ptr::from_ref(heap) as usize,
                heap.start,
                heap.count(),
                index,
            );
            if crate::records::why() {
                crate::records::why_named(
                    std::ptr::from_ref(heap) as usize,
                    heap.start,
                    heap.count(),
                    index,
                );
            }
        }
        if let Some(view) = &view {
            readable_entry(list, u, view, true, writes);
            // The pages the program reaches through another copy than the
            // view's own (`crate::records::page_covers`).
            if let Some((own, ..)) = buffer_of(view) {
                for (cover, at, len) in crate::records::page_covers(view, &own)
                    .into_iter()
                    .flatten()
                {
                    // (What a program writes there by address goes back by
                    // the list's page marks, `crate::memory`.)
                    cover.refresh(list, at, len);
                }
            }
        }
        // No table is made afresh for a snapshot of constants: counted.
        if u.kind == ResourceType::Cbv
            && crate::rewritten::any()
            && rewritten_constant(list, handle).is_some()
        {
            crate::records::snapshot_due();
        }
        if self.record_asks.insert(handle) {
            // Records v2: the slot read in place (53,000 of these a frame
            // went through the kernel, 36 ms of the list steps in mt357).
            let direct = crate::records::v2();
            list.defer_table(move |refresh| {
                // Through the kernel: the title unmaps heap pages too.
                let view = if direct {
                    crate::descriptor::view_direct(handle)
                } else {
                    crate::descriptor::view_safe(handle)
                };
                if let Some(view) = view
                    && let Some((shadow, address, len)) = buffer_of(&view)
                    && len > 0
                {
                    refresh(&shadow, address as usize, len as usize);
                    for (cover, at, len) in crate::records::page_covers(&view, &shadow)
                        .into_iter()
                        .flatten()
                    {
                        refresh(&cover, at as usize, len as usize);
                    }
                }
            });
        }
        self.entry_end(list, memo, view.as_deref(), writes);
    }

    /// Records v2 (`crate::records::v2`): the heap index a program reads
    /// the view at `place` (root parameter, dword offset in its table) at,
    /// which the draw passes it in user data; 0 for no view. What the
    /// title's record there names now is what the draw reads, as a table
    /// made afresh holds what its slots held when it was made:
    /// - a texture or typed buffer view: its canonical slot, made for the
    ///   draw with its texture ([`crate::records::entry_named`]); its twin's
    ///   where the program moves halves there (`twin`) and it has one;
    /// - a raw, structured or constant buffer view: a dynamic slot made
    ///   from the view as a table made afresh makes its slots
    ///   (`HostHeap::make_at`), one for each record of a view heap in this
    ///   list ([`State::record_slots`]).
    ///
    /// What the view reads is got ready as for a title slot (`u`: the
    /// used-resource entry naming it). Within a list, the same slot holding
    /// the same record is gone through once (`TARPON_TABLE_MEMO`) and
    /// resolved once.
    fn record_view(
        &mut self,
        list: &HostList,
        place: (u8, u32),
        u: Option<&UsedResource>,
        compute: bool,
        writes: bool,
        twin: bool,
    ) -> u32 {
        use crate::records::Named;
        use tarpon_shader::emit::{RECORDS_CANON, RECORDS_TWINS};
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(place.0)) else {
            return 0;
        };
        let handle = table + u64::from(place.1) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return 0;
        };
        if heap.samplers() {
            return 0;
        }
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return 0;
        };
        if crate::records::why() {
            crate::records::why_named(
                std::ptr::from_ref(heap) as usize,
                heap.start,
                heap.count(),
                index,
            );
        }
        let began = std::time::Instant::now();
        RECORD_VIEW_TIMES[0].fetch_add(1, Ordering::Relaxed);
        let words = crate::records::record_at(handle);
        let key = (handle, twin);
        let uav_writes = u.is_some_and(|u| u.kind == ResourceType::Uav) && writes;
        let memo = match (u, crate::records::memo_slot(host, handle)) {
            (Some(u), Some(ready)) if !uav_writes && !crate::records::checking() => {
                self.entry_begin(list, ready, handle, u.kind)
            }
            _ => EntryMemo::Off,
        };
        let known = self
            .record_index
            .get(&key)
            .filter(|k| k.0 == words)
            .map(|k| k.1);
        if matches!(memo, EntryMemo::Skip)
            && let Some(at) = known
        {
            RECORD_VIEW_TIMES[1].fetch_add(1, Ordering::Relaxed);
            record_time(3, began);
            return at;
        }
        let naming = std::time::Instant::now();
        let (view, named) = crate::records::entry_named(host, index, handle, words);
        record_time(4, naming);
        let at = match (&view, named) {
            (Some(_), Named::Canonical(slot, twinned)) => {
                if twin && twinned {
                    RECORDS_TWINS + slot
                } else {
                    RECORDS_CANON + slot
                }
            }
            (Some(view), Named::Buffer) => match known {
                Some(at) => at,
                None => {
                    let making = std::time::Instant::now();
                    let made = RECORD_VIEW_SLOTS.load(Ordering::Relaxed);
                    let at = self.record_slot(heap, host, [words[0], words[1], words[2]], view);
                    record_time(5, making);
                    if matches!(**view, View::Constant(..))
                        && RECORD_VIEW_SLOTS.load(Ordering::Relaxed) != made
                    {
                        RECORD_VIEW_TIMES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    at
                }
            },
            _ => 0,
        };
        if !matches!(memo, EntryMemo::Skip)
            && let (Some(u), Some(view)) = (u, &view)
        {
            let readying = std::time::Instant::now();
            readable_entry(list, u, view, true, writes);
            record_time(6, readying);
        }
        // No snapshot of constants a title copy rewrites under the pass,
        // as with `TARPON_RECORDS=1`: counted.
        if u.is_some_and(|u| u.kind == ResourceType::Cbv)
            && crate::rewritten::any()
            && rewritten_constant(list, handle).is_some()
        {
            crate::records::snapshot_due();
        }
        if self.record_index.len() >= 1 << 16 {
            self.record_index.clear();
        }
        // (A buffer view that got no slot is tried again by the next draw,
        // which is dropped again if there is still none.)
        if at != 0 || named != Named::Buffer {
            self.record_index.insert(key, (words, at));
        }
        // `TARPON_RECORDS_WHY=1`: whether the slot still holds this record
        // when the list is submitted.
        if crate::records::why() && self.record_asks.insert(handle) {
            list.defer_table(move |_| crate::records::why_settled(handle, words));
        }
        self.entry_end(list, memo, view.as_deref(), writes);
        record_time(3, began);
        at
    }

    /// Records v2: the dynamic slot of this list showing buffer view `view`
    /// (the view record `record` of `heap` names), made on first use as a
    /// table made afresh makes a slot; 0, and the draw dropped
    /// ([`State::table_failed`]), where the heap has no dynamic slot left.
    fn record_slot(
        &mut self,
        heap: &'static crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        record: [u32; 3],
        view: &View,
    ) -> u32 {
        let key = std::ptr::from_ref(heap) as usize;
        if let Some(&index) = self.record_slots.get(&(key, record)) {
            return index;
        }
        let (run_heap, next, end) = self.root_run;
        if run_heap != key || next >= end {
            let Some(first) = host.dynamic(ROOT_VIEW_RUN) else {
                self.table_failed = true;
                return 0;
            };
            self.dynamic.push((key, host.id(), first, ROOT_VIEW_RUN));
            self.root_run = (key, first, first + ROOT_VIEW_RUN);
        }
        let index = self.root_run.1;
        self.root_run.1 += 1;
        RECORD_VIEW_SLOTS.fetch_add(1, Ordering::Relaxed);
        host.make_at(index, view);
        self.record_slots.insert((key, record), index);
        index
    }

    /// The descriptors a shader reads through tables, made from the
    /// title's slots. Constant buffers there are raw views of their data
    /// (translated shaders read them so: the host wants constant buffer
    /// views 256-byte aligned, the console only 16), brought up to date at
    /// submission like other buffer views. Returns the byte offsets of
    /// tables made afresh in dynamic slots, by root parameter.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once.
    ///
    /// `half`: the table descriptors the shader moves sixteen bits a channel
    /// as unsigned integers (`HostShader::half_views`). A table with a 16-bit
    /// float or signed buffer view at one of them is made afresh as well,
    /// with that view in the unsigned format of the same layout
    /// (`descriptor::host::half_view`): the title's own slot keeps the
    /// title's format for shaders that read it as floats.
    ///
    /// A table holding a constant view of bytes a title copy rewrites under
    /// a pass (`crate::rewritten`) is made afresh too, that view on a copy
    /// of the bytes taken at this place among the list's steps: the slots
    /// in place show every pass what the submission's last copy leaves.
    /// Such a table's slots are made again at submission where the title
    /// rewrote them since ([`remake_table`]), as its slots in place are.
    ///
    /// A table with both is made afresh once and holds both: the constants
    /// on their snapshot and the 16-bit view in its unsigned format (no
    /// view is both: a constant view has no twin). The tables made within
    /// the list are told apart by both as well (`crate::fresh`), and where
    /// the title rewrites a slot of it, the slot is made again as it was
    /// made: the twin of a 16-bit view where the shader moves halves. What
    /// follows from each reason, alone or together, is `crate::fresh::Why`.
    ///
    /// `records`: the program reads its views by record ([`State::record_entry`]).
    #[allow(clippy::too_many_arguments)] // the stage's own, and whether it reads by record
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        used: &[UsedResource],
        written: &[bool],
        write_unknown: bool,
        half: &[(u8, u32)],
        compute: bool,
        records: bool,
    ) -> Vec<(u8, u32)> {
        let writes = |u: &UsedResource| -> bool {
            if u.kind != ResourceType::Uav {
                return false;
            }
            if write_unknown || !table_uav_write_skip() {
                return true;
            }
            used.iter()
                .position(|x| std::ptr::eq(x, u))
                .and_then(|i| written.get(i).copied())
                .unwrap_or(true)
        };
        let prev_depth =
            TESTED_DEPTH.with(|d| d.replace((if compute { 0 } else { self.depth }, false)));
        let tables = |u: &&UsedResource| u.root == RootType::Table;
        // Records mode (`crate::records`): the program reads the records the
        // title's own tables hold, so no table is made afresh; each entry's
        // canonical view is made for the draw instead of its title slot.
        if records {
            // Records v2: a view the program reads at a heap index of ours
            // has that index found here; the others are read by record.
            let places = std::mem::take(&mut self.record_places);
            self.record_bound.clear();
            for u in used.iter().filter(tables) {
                let place = (u.slot, u.table_offset_dwords & !7);
                if !places.contains(&place) {
                    self.record_entry(list, u, compute, writes(u));
                } else if !self.record_bound.iter().any(|b| (b.0, b.1) == place) {
                    let at = self.record_view(
                        list,
                        place,
                        Some(u),
                        compute,
                        writes(u),
                        half.contains(&place),
                    );
                    self.record_bound.push((place.0, place.1, at));
                }
            }
            for &place in &places {
                if !self.record_bound.iter().any(|b| (b.0, b.1) == place) {
                    once!(
                        slot = place.0,
                        dword = place.1,
                        "records: a program reads a view at a place of a table no used-resource entry names; made, not got ready"
                    );
                    let at =
                        self.record_view(list, place, None, compute, false, half.contains(&place));
                    self.record_bound.push((place.0, place.1, at));
                }
            }
            self.record_places = places;
            TESTED_DEPTH.with(|d| d.set(prev_depth));
            #[cfg(feature = "diagnostics")]
            self.bound_fresh.push(Vec::new());
            return Vec::new();
        }
        // The tables made afresh, by root parameter, for each of the three
        // reasons (`crate::fresh::Why`): a table may have several.
        let (mut twin, mut capped, mut snapshot): (Vec<u8>, Vec<u8>, Vec<u8>) = Default::default();
        // The view shown in place of the title's at dword `at` of the table
        // in root parameter `slot`, if the shader moves halves there and the
        // title's view is a 16-bit float or signed buffer view.
        let halved = |state: &Self, slot: u8, at: u32| -> Option<View> {
            if !half.contains(&(slot, at)) {
                return None;
            }
            let Some(&Root::Table(table)) = state.roots_ref(compute).get(usize::from(slot)) else {
                return None;
            };
            let view = crate::descriptor::view(table + u64::from(at) * 4)?;
            crate::descriptor::host::half_view(&view)
        };
        for &(slot, at) in half {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let Some(view) = crate::descriptor::view(table + u64::from(at) * 4) else {
                continue;
            };
            if crate::descriptor::host::half_view(&view).is_some() {
                if !twin.contains(&slot) {
                    twin.push(slot);
                }
            } else if let Some(format) = crate::descriptor::host::half_inexact(&view) {
                once!(
                    format,
                    "a shader moves a buffer's 16-bit channels as integers through a view whose values the console converts: they are read and written unconverted"
                );
            }
        }
        // Tables reaching past a host heap smaller than the title's (the
        // host's limit, 1,000,000 views on NVIDIA) are made afresh too: the
        // title's slots there have no host slot of their own.
        for u in used.iter().filter(tables) {
            if capped.contains(&u.slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            let end = table + u64::from(u.table_offset_dwords) * 4;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
                continue;
            };
            if index >= host.count() {
                capped.push(u.slot);
            }
        }
        // Tables holding a constant view that reads a snapshot, whatever
        // else they are made afresh for: a table with a 16-bit view shown
        // as its unsigned twin, or past a capped heap, holds its snapshots
        // in the one table made for it.
        if crate::rewritten::any() {
            for u in used
                .iter()
                .filter(tables)
                .filter(|u| u.kind == ResourceType::Cbv)
            {
                if snapshot.contains(&u.slot) {
                    continue;
                }
                let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot))
                else {
                    continue;
                };
                if self
                    .heap_of(table)
                    .is_some_and(|heap| heap.host().is_some())
                    && rewritten_constant(list, table + u64::from(u.table_offset_dwords) * 4)
                        .is_some()
                {
                    snapshot.push(u.slot);
                }
            }
        }
        let why = |slot: u8| crate::fresh::Why {
            twin: twin.contains(&slot),
            capped: capped.contains(&slot),
            snapshot: snapshot.contains(&slot),
        };
        let mut fresh: Vec<u8> = [twin.as_slice(), &capped, &snapshot].concat();
        fresh.sort_unstable();
        fresh.dedup();
        for u in used.iter().filter(tables) {
            if !fresh.contains(&u.slot) {
                self.table_entry(list, u, compute, writes(u));
            }
        }
        let mut made = Vec::new();
        for slot in fresh {
            let why = why(slot);
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries: Vec<&UsedResource> = used
                .iter()
                .filter(tables)
                .filter(|u| u.slot == slot)
                .collect();
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            let Some(host) = heap.host() else {
                continue;
            };
            // The descriptors the shader moves halves through are made too,
            // and the table reaches them: they may lie past the range starts
            // the entries give (a range of several views names only its first).
            let n = entries
                .iter()
                .map(|u| u.table_offset_dwords / 8 + 1)
                .chain(
                    half.iter()
                        .filter(|&&(s, _)| s == slot)
                        .map(|&(_, at)| at / 8 + 1),
                )
                .max()
                .unwrap_or(1);
            // The constants read as snapshots: entry, scratch buffer, offset
            // in it and bytes. A title copy ends a snapshot, so the passes
            // after it get another, and another table.
            let snapshots: Vec<(u32, ID3D12Resource, u64, u64)> = if crate::rewritten::any() {
                let constants = entries.iter().filter(|u| u.kind == ResourceType::Cbv);
                constants
                    .filter_map(|u| {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        let (address, len) = rewritten_constant(list, handle)?;
                        let (buffer, at) = list.snapshot(address, len)?;
                        Some((u.table_offset_dwords / 8, buffer, at, len))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            // The records the title has at the table's slots now.
            let records: Vec<[u32; 3]> = (0..n)
                .map(|k| {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    unsafe { (at as *const [u32; 3]).read_unaligned() }
                })
                .collect();
            // The table and what its slots hold (`crate::fresh`): the
            // record, whether the shader moves halves there (another table
            // than the same slots made for a shader that reads them in the
            // title's formats) and the snapshot read there.
            let slots: Vec<crate::fresh::Slot> = (0..n)
                .zip(&records)
                .map(|(k, &record)| crate::fresh::Slot {
                    record,
                    half: half.contains(&(slot, k * 8)),
                    snapshot: snapshots
                        .iter()
                        .find(|s| s.0 == k)
                        .map(|(_, buffer, at, _)| (buffer.as_raw() as usize, *at)),
                })
                .collect();
            // A table whose slots are made again where the title rewrites
            // them and one that stays as recorded do not stand for each
            // other (the entries alone do not tell them apart: a table may
            // reach further for a view the shader moves halves through).
            // A table made before the metadata buffer existed has no entry
            // there: it is another table than one made after it.
            let key = (
                table,
                crate::fresh::key(&slots, why.followed()) ^ u64::from(host.has_view_addresses()),
            );
            if let Some(&first) = self.fresh_tables.get(&key) {
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    let w = writes(u);
                    let uav_writes = u.kind == ResourceType::Uav && w;
                    let memo = if !uav_writes {
                        self.entry_begin(list, None, handle, u.kind)
                    } else {
                        EntryMemo::Off
                    };
                    if matches!(memo, EntryMemo::Skip) {
                        continue;
                    }
                    let view = crate::descriptor::view(handle);
                    if let Some(view) = &view {
                        readable_entry(list, u, view, true, w);
                    }
                    self.entry_end(list, memo, view.as_deref(), w);
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = host.dynamic(n) else {
                // A table wanted afresh only for its snapshots has its slots
                // in place: the pass reads those, as before snapshots.
                if why.in_place_without_slots() {
                    for u in &entries {
                        self.table_entry(list, u, compute, writes(u));
                    }
                    continue;
                }
                // Without its fresh table the shader would read the title's
                // slots, which for constant buffer tables hold no constant
                // view: a texture or null descriptor read as a buffer gives
                // a wild address on AMD and the device is removed (#59).
                // The draw or dispatch is dropped instead.
                self.table_failed = true;
                continue;
            };
            self.fresh_tables.insert(key, first);
            self.dynamic
                .push((std::ptr::from_ref(heap) as usize, host.id(), first, n));
            #[cfg(feature = "diagnostics")]
            if !snapshots.is_empty() {
                self.snapshot_entries
                    .insert(first, snapshots.iter().map(|s| s.0).collect());
            }
            #[cfg(feature = "diagnostics")]
            let mut twins: Vec<u32> = Vec::new();
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                if let Some((_, buffer, at, len)) = snapshots.iter().find(|s| s.0 == k) {
                    // As a constant view is made (`crate::descriptor::host`,
                    // `make`): a raw view of its bytes, here the snapshot's.
                    host.raw_view_at(index, Some(buffer), *at, *len, false);
                    continue;
                }
                let used_entry = entries.iter().find(|u| u.table_offset_dwords / 8 == k);
                let view = crate::descriptor::view(table + u64::from(k) * 32);
                match view.as_deref() {
                    Some(view) => {
                        match halved(self, slot, k * 8) {
                            Some(twin) => {
                                host.make_at(index, &twin);
                                #[cfg(feature = "diagnostics")]
                                twins.push(k);
                            }
                            None => host.make_at(index, view),
                        }
                        if let Some(u) = used_entry {
                            readable_entry(list, u, view, true, writes(u));
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used_entry.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            if !twins.is_empty() {
                self.twin_entries.insert(first, twins);
            }
            if why.snapshot {
                crate::rewritten::table_made(u64::from(n));
            }
            // The slots in place would show what the title's records hold
            // when the list is submitted (17b669f): so does this table. A
            // slot the shader moves halves through is made again as it was
            // made here: the twin of a 16-bit view the title has there then.
            if why.followed() {
                let (heap, id) = (std::ptr::from_ref(heap) as usize, host.id());
                let made = std::sync::Mutex::new(records);
                let halves: Vec<bool> = slots.iter().map(|s| s.half).collect();
                list.defer_table(move |refresh| {
                    remake_table((heap, id), table, first, &made, &halves, refresh)
                });
            }
            made.push((slot, first * 32));
        }
        TESTED_DEPTH.with(|d| d.set(prev_depth));
        #[cfg(feature = "diagnostics")]
        self.bound_fresh.push(made.clone());
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_resource(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false, false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// In a listed frame: each small buffer (64 bytes at most) the draw's
    /// tables name, as title memory now and as its host copy when the list
    /// is submitted (before the GPU runs it) and after it has run.
    #[cfg(feature = "diagnostics")]
    fn probe_small(&self, list: &HostList, compute: bool) {
        if !crate::capture::listed(crate::queue::presented() + 1) {
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return;
        };
        for stage in &p.stages {
            for u in &stage.translated().used {
                let (RootType::Table, Some(Root::Table(table))) =
                    (u.root, self.roots_ref(compute).get(usize::from(u.slot)))
                else {
                    continue;
                };
                let Some(view) =
                    crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                else {
                    continue;
                };
                let range = match &*view {
                    View::Constant(address, size) => Some((*address, u64::from(*size))),
                    v => crate::descriptor::host::buffer_range(v),
                };
                let Some((at, len)) = range.filter(|r| r.1 <= 64) else {
                    continue;
                };
                let Some(shadow) = crate::shadow::find(at, len) else {
                    continue;
                };
                let who = format!(
                    "{} {:?} s{}+{} {at:#x}+{len}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                );
                let (s, w) = (shadow.clone(), who.clone());
                list.defer_host(move || tracing::info!(target: "tarpon_gpu::trace", "small {w} at submission: {}", s.peek(at, len)));
                list.defer_after(move || tracing::info!(target: "tarpon_gpu::trace", "small {who} after the list: {}", shadow.peek(at, len)));
            }
        }
    }

    /// In a listed frame, right after a dispatch: each 1D or 3D texture it
    /// writes through a table, read back in the list itself (what the
    /// dispatch left there, before anything later in the frame).
    #[cfg(feature = "diagnostics")]
    fn probe_written(&self, list: &HostList) {
        if !crate::capture::listed(crate::queue::presented() + 1) {
            return;
        }
        let (Some(p), Some(host)) = (
            crate::pipeline::host_pipeline(self.pipeline as This),
            crate::host::host(),
        ) else {
            return;
        };
        for stage in &p.stages {
            for u in stage
                .translated()
                .used
                .iter()
                .filter(|u| u.kind == ResourceType::Uav)
            {
                let (RootType::Table, Some(Root::Table(table))) =
                    (u.root, self.compute.get(usize::from(u.slot)))
                else {
                    continue;
                };
                let Some(view) =
                    crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4)
                else {
                    continue;
                };
                let View::Unordered(r, ..) = &*view else {
                    continue;
                };
                let resource = *r;
                let Some(t) = crate::resource::host_resource(resource as This) else {
                    continue;
                };
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE1D
                    && d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE3D
                {
                    continue;
                }
                const COPY_SOURCE: u32 = 0x800;
                const UNORDERED: u32 = 0x8;
                // All UAV writes done before the copy.
                crate::backend::HostCommands::uav_barrier(list);
                crate::list::ensure_state(list, resource as This, COPY_SOURCE);
                let read = crate::capture::read_back(&host.device, list, &t);
                crate::list::ensure_state(list, resource as This, UNORDERED);
                let Some((buffer, f)) = read else { continue };
                list.keep(&buffer);
                struct Readback(ID3D12Resource);
                // SAFETY: D3D12 objects are free-threaded.
                unsafe impl Send for Readback {}
                // SAFETY: as above.
                unsafe impl Sync for Readback {}
                let buffer = Readback(buffer);
                let who = format!(
                    "{} s{}+{} {resource:#x} {}x{}x{} f{}",
                    stage.shader.hash,
                    u.slot,
                    u.table_offset_dwords,
                    d.Width,
                    d.Height,
                    d.DepthOrArraySize,
                    d.Format.0
                );
                list.defer_after(move || {
                    let mut data = std::ptr::null_mut();
                    // SAFETY: the list has run; the mapping spans the first slice.
                    unsafe {
                        if buffer.0.Map(0, None, Some(&mut data)).is_err() {
                            return;
                        }
                        let n = (f.Footprint.RowPitch * f.Footprint.Height) as usize / 4;
                        let w = std::slice::from_raw_parts(data.cast::<u32>(), n);
                        let set = w.iter().filter(|&&x| x != 0).count();
                        let first: Vec<f32> = w.iter().take(8).map(|&x| f32::from_bits(x)).collect();
                        tracing::info!(target: "tarpon_gpu::trace", "written {who} right after the dispatch: {set} of {n} dwords set, first {first:?}");
                        buffer.0.Unmap(0, None);
                    }
                });
            }
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds). `bound`: the draw's pipeline was bound last ([`State::bind`]),
    /// so the tables made afresh for it are known; before that every table
    /// is described in place.
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool, bound: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for (i, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            for u in &t.used {
                let fresh = if bound { self.fresh(i, u.slot) } else { None };
                let what = (u.root == RootType::Table)
                    .then(|| self.table_read(u, compute, fresh))
                    .flatten()
                    .unwrap_or_else(|| format!("{:?}", u.root));
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    /// The byte offset of the table made afresh for root parameter `slot`
    /// of stage `stage` of the pipeline last bound, if one was
    /// (diagnostics).
    #[cfg(feature = "diagnostics")]
    fn fresh(&self, stage: usize, slot: u8) -> Option<u32> {
        let made = self.bound_fresh.get(stage)?;
        made.iter().find(|m| m.0 == slot).map(|m| m.1)
    }

    /// What a shader reads through table entry `u` (diagnostics): the view
    /// the title has there, and the state of the host slot the shader
    /// reads. In place that is the title's own slot: `slot made` from the
    /// view, `slot null`, or `slot stale` (made from another record). For
    /// a table made afresh at byte offset `fresh` it is a dynamic slot,
    /// made from the view when the pass was recorded: `fresh slot N made`
    /// or `null` (the host could not make the view), after `snapshot` where
    /// the entry reads a snapshot of its constants and `unsigned twin`
    /// where it shows the title's 16-bit view in the unsigned format. None
    /// if no table is set at the root parameter.
    #[cfg(feature = "diagnostics")]
    fn table_read(&self, u: &UsedResource, compute: bool, fresh: Option<u32>) -> Option<String> {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return None;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let view = crate::descriptor::view(handle);
        let mut text = describe(view.as_deref());
        // The title's view words, and whether the host slot the shader
        // reads was made from a view.
        if let Some(View::Shader(_, Some(w)) | View::Unordered(_, _, Some(w))) = view.as_deref() {
            text.push_str(&format!(" words {w:?}"));
        }
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        if let Some(offset) = fresh {
            let (first, k) = (offset / 32, u.table_offset_dwords / 8);
            if self
                .snapshot_entries
                .get(&first)
                .is_some_and(|ks| ks.contains(&k))
            {
                text.push_str(" snapshot");
            }
            if self
                .twin_entries
                .get(&first)
                .is_some_and(|ks| ks.contains(&k))
            {
                text.push_str(" unsigned twin");
            }
            let holds = heap.and_then(|h| h.host()).map(|h| h.kept(first + k));
            text.push_str(&match holds {
                Some(true) => format!(" fresh slot {} made", first + k),
                Some(false) => format!(" fresh slot {} null", first + k),
                None => format!(" fresh slot {} unknown", first + k),
            });
            return Some(text);
        }
        let slot = heap.and_then(|h| {
            let i = handle.checked_sub(h.start)? / 32;
            h.host()?.describe_slot(u32::try_from(i).ok()?)
        });
        let current: String = view
            .as_deref()
            .map(|v| format!("{v:?}"))
            .unwrap_or_default()
            .chars()
            .take(120)
            .collect();
        text.push_str(match slot.as_deref() {
            Some("null") => " slot null",
            Some(s) if s.starts_with(&current) => " slot made",
            Some(_) => " slot stale",
            None => " slot unknown",
        });
        Some(text)
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if kind_skipped(1) || crate::pipeline::left_out(self.pipeline as This) {
            return;
        }
        // Drawn from the title list's next segment
        // (`HostList::ask_rects_cut`).
        if self.rects_after_gpu_copy(list, vertices, first) {
            list.ask_rects_cut();
            return;
        }
        note_class(list, false);
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        // Rectangles: completed by the pipeline's geometry shader, else
        // expanded into vertex buffers of their own.
        let rects = self.topology == RECTANGLES && !self.completes_rectangles();
        let ran = self.prepare(list, false, false)
            && (!rects || self.rectangles(list, vertices, first) || {
                not_run("rectangle vertices outside their buffer");
                false
            });
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            #[cfg(feature = "diagnostics")]
            self.probe_small(list, false);
            list.draw_instanced(count, instances, from, first_instance);
            self.note_hdr_draw();
            DRAWN.fetch_add(1, Ordering::Relaxed);
            list.note_work(false);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            dropped(list, self.pipeline, "draw");
        }
    }

    /// Whether rectangles of vertices `first..first + count` would be
    /// expanded on the CPU from vertices a title copy on the GPU wrote
    /// earlier in `list` (`TARPON_GPU_TITLE_COPIES=1`, direct title memory).
    /// The expansion reads them at submission, before that copy ran
    /// ([`HostList::ask_rects_cut`]). Any bound vertex buffer counts.
    pub(crate) fn rects_after_gpu_copy(&self, list: &HostList, count: u32, first: u32) -> bool {
        if !(crate::direct::active() || crate::host::gpu_title_copies())
            || self.topology != RECTANGLES
            || self.completes_rectangles()
        {
            return false;
        }
        let rects = u64::from(count / 3);
        self.vertex.iter().any(|v| {
            let stride = u64::from(v.stride);
            v.address != 0
                && stride != 0
                && list.gpu_copied_over(
                    (v.address + u64::from(first) * stride) as usize,
                    (rects * 3 * stride) as usize,
                )
        })
    }

    /// Whether the bound pipeline's geometry shader completes rectangles.
    fn completes_rectangles(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rectangles)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) =
            crate::pipeline::host_pipeline_for(self.pipeline as This, &self.target_formats)
        else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host(move || {
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        std::slice::from_raw_parts(from as *const u8, n * 3 * stride),
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = VertexBufferView {
                gpu_address: gpu,
                size_bytes: (rects * 6 * stride as u64) as u32,
                stride_bytes: v.stride,
            };
            list.set_vertex_buffers(slot, &[view]);
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        if kind_skipped(2) || crate::pipeline::left_out(self.pipeline as This) {
            return;
        }
        note_class(list, false);
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        let rects = self.topology == RECTANGLES && !self.completes_rectangles();
        if rects {
            once!("indexed rectangles not drawn");
            not_run("indexed rectangles");
        }
        let ran = !rects && self.prepare(list, true, false);
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            list.draw_indexed_instanced(indices, instances, first, base, first_instance);
            self.note_hdr_draw();
            DRAWN.fetch_add(1, Ordering::Relaxed);
            list.note_work(false);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            dropped(list, self.pipeline, "indexed");
        }
    }
}

/// What [`State::execute_indirect`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Indirect {
    Ran,
    /// Not run on the host (dropped, logged where it was).
    NotRun,
    /// Nothing recorded: go on in a new host list and call again.
    CutFirst,
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    ///
    /// `may_cut`: if the clamp cannot be hoisted into `list`'s prelude
    /// (a command before it may have written the arguments) and a new host
    /// list would let it be, nothing is recorded and [`Indirect::CutFirst`]
    /// asks the caller to go on in one (`crate::list::cut_for_clamp`) and
    /// call again without `may_cut`.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
        may_cut: bool,
    ) -> Indirect {
        match self.execute_indirect_in(list, (kind, stride, max), arguments, count, may_cut) {
            Some(true) => Indirect::Ran,
            Some(false) => Indirect::NotRun,
            None => Indirect::CutFirst,
        }
    }

    /// [`State::execute_indirect`]: whether it ran, `None` for
    /// [`Indirect::CutFirst`].
    fn execute_indirect_in(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
        may_cut: bool,
    ) -> Option<bool> {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This, "indirect");
            list.note_op(|| {
                format!(
                    "DROPPED indirect kind {kind} (skipped) {}",
                    crate::pipeline::shaders_of(self.pipeline as This)
                )
            });
            return Some(false);
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        // Counted (and left out with `TARPON_SKIP_KINDS`) once per title
        // call: the title list calls first with `may_cut`, again without it
        // after a cut.
        if may_cut {
            let i = match kind {
                MESH => Some(4),
                DRAW => Some(5),
                INDEXED => Some(6),
                DISPATCH => Some(7),
                _ => None,
            };
            if i.is_some_and(kind_skipped) || crate::pipeline::left_out(self.pipeline as This) {
                return Some(true);
            }
            note_class(list, kind == DISPATCH);
            if let Some(hash) = crate::pipeline::traced_dispatch(self.pipeline as This) {
                static N: AtomicU64 = AtomicU64::new(0);
                if N.fetch_add(1, Ordering::Relaxed) < 400 {
                    tracing::info!(%hash, kind, stride, max, frame = crate::queue::presented(), "traced indirect execution");
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        let pipeline = self.pipeline as This;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| {
            crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
            list.note_op(|| {
                format!(
                    "DROPPED indirect kind {kind} max {max} ({what}) {}",
                    crate::pipeline::shaders_of(pipeline)
                )
            });
        };
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        // A call with no host pipeline cannot run, and that is the common
        // case while the world builds its pipelines: #400 measures 1 400-1 750
        // indirect calls a frame dropped this way. Drop it here, before the
        // argument refresh and the clamp dispatch, which would otherwise copy
        // the arguments and dispatch a compute shader for records nothing
        // reads. Same order as the `is_skipped` check above, for the same
        // reason.
        if crate::pipeline::held_back(self.pipeline as This) {
            why("the BVH builder held back");
            return Some(false);
        }
        // A ray pass with no structure to work on (`TARPON_RAY_SKIP`,
        // `crate::ray_skip`): left out before its arguments are refreshed
        // and clamped, and counted there, not as a dropped execution.
        if kind == DISPATCH && crate::pipeline::ray_pass_left_out(self.pipeline as This) {
            // (see `dispatch_x`: the page table must exist for the Metal builds)
            if crate::ray_skip::leftout_map() {
                let _ = self.memory_map(list);
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                format!(
                    "LEFT OUT indirect kind {kind} max {max} (TARPON_RAY_SKIP) {}",
                    crate::pipeline::shaders_of(pipeline)
                )
            });
            return Some(true);
        }
        if crate::pipeline::host_pipeline(self.pipeline as This).is_none() {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This, "indirect");
            why("no host pipeline");
            return Some(false);
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find(arguments, len) else {
            why("arguments outside title buffers");
            return Some(false);
        };
        let counter = match count {
            Some(at) => match crate::shadow::find(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return Some(false);
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return Some(false);
        };
        let args_gpu = args.gpu(arguments);
        if !crate::indirect::available() || !args_gpu.is_multiple_of(4) || !stride.is_multiple_of(4)
        {
            why("not bounded (no clamp, or arguments not 4-byte aligned)");
            return Some(false);
        }
        // Decide hoisting before `prepare`/`bind`, which record *this* call's
        // own GPU writes (those only constrain subsequent indirect calls),
        // and before anything of this call is recorded, so a cut leaves
        // nothing of it behind.
        let blocker = if crate::indirect::batch_clamps_enabled() {
            crate::indirect::blocker(list, (arguments, len), count)
        } else {
            None
        };
        let hoist = crate::indirect::batch_clamps_enabled() && blocker.is_none();
        let in_place = blocker == Some(crate::host::ClampBlock::InPlace);
        // Held out of the prelude: clamped in a group pass if one can take
        // it (`crate::indirect::groups_enabled`), a pass recorded here if the
        // group open in the list cannot; else in a new host list if a cut
        // pays; else inline. A seat records nothing when there is none.
        let seat = (!hoist
            && blocker.is_some()
            && !in_place
            && crate::indirect::groups_enabled()
            && crate::indirect::groupable(kind, stride, max, count.is_some()))
        .then(|| {
            crate::indirect::note_source(&args);
            list.clamp_group_seat(
                (&args.buffer, args_gpu),
                (arguments, len),
                crate::indirect::recent_sources,
            )
        })
        .flatten();
        if seat.is_none()
            && !hoist
            && may_cut
            && blocker.is_some()
            && !in_place
            && crate::indirect::clamp_cuts_enabled()
            && list.clamp_cut_pays()
        {
            return None;
        }
        if !hoist {
            crate::indirect::note_held_out(blocker);
        }
        if seat.as_ref().is_some_and(|&(_, opened)| opened) {
            // The pass binds a compute pipeline of its own.
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        args.refresh(list, arguments, len);
        if let Some((s, at)) = &counter {
            s.refresh(list, *at, 4);
        }
        let counted = counter.as_ref().map(|(s, at)| s.gpu(*at));
        let inline_clamped = if hoist || seat.is_some() {
            None
        } else {
            // Bounded first: the inline clamp binds a compute pipeline of its
            // own. It reads the count, so that it stops where execution does.
            let Some((clamped, dst_offset)) =
                crate::indirect::bound(list, args_gpu, (kind, stride, max), counted)
            else {
                why("not bounded (no clamp, or arguments not 4-byte aligned)");
                return Some(false);
            };
            list.note_inline_clamp();
            crate::indirect::note_inline(blocker);
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
            Some((clamped, dst_offset))
        };
        let ran = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || self.completes_rectangles() || {
                    not_run("rectangles");
                    false
                }) && self.prepare(list, kind == INDEXED, false)
            }
            MESH => self.prepare(list, false, true),
            DISPATCH => match crate::pipeline::host_pipeline(self.pipeline as This) {
                Some(p) if p.compute => self.bind(list, p, true),
                _ => false,
            },
            _ => unreachable!("the signature check above admits only these kinds"),
        };
        if !ran {
            if let Some((clamped, _)) = &inline_clamped {
                crate::indirect::done(list, clamped);
            }
            // Indirect calls are counted apart; their reason must not
            // linger for the next direct drop ([`dropped`]).
            #[cfg(not(feature = "diagnostics"))]
            NOT_RUN.with(|w| w.set(""));
            #[cfg(feature = "diagnostics")]
            match crate::pipeline::host_pipeline(self.pipeline as This) {
                None => {
                    crate::pipeline::note_drop(self.pipeline as This, "indirect");
                    list.note_op(|| {
                        format!(
                            "DROPPED indirect kind {kind} (no host pipeline) {}",
                            crate::pipeline::shaders_of(pipeline)
                        )
                    });
                }
                Some(p) => why(&format!(
                    "prepare failed (compute {}, mesh {}): {}",
                    p.compute,
                    p.mesh,
                    NOT_RUN.with(|w| w.replace(""))
                )),
            }
            return Some(false);
        }
        let (clamped, dst_offset, needs_done) = match (inline_clamped, seat) {
            (Some((clamped, dst_offset)), _) => (clamped, dst_offset, true),
            (None, Some((seat, _))) => {
                let Some((clamped, dst_offset)) =
                    list.clamp_group_join(&seat, args_gpu, (kind, stride))
                else {
                    why("not bounded (no place in its clamp group)");
                    return Some(false);
                };
                (clamped, dst_offset, false)
            }
            (None, None) => {
                let record = (Some(&args.buffer), args_gpu);
                let Some((clamped, dst_offset)) =
                    crate::indirect::enqueue_from(list, record, (kind, stride, max), counted)
                else {
                    why("not bounded (no hoisted argument buffer)");
                    return Some(false);
                };
                (clamped, dst_offset, false)
            }
        };
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(
                format!("indirect kind {kind} max {max} at {arguments:#x}"),
                kind == DISPATCH,
            )
        });
        if kind == DISPATCH
            && crate::census::on()
            && let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This)
        {
            crate::census::indirect(&p.name, max);
        }
        crate::backend::HostExecution::execute_indirect(
            list,
            &*signature,
            max,
            &clamped,
            dst_offset,
            counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at))),
        );
        // A listed frame, or any frame for a traced shader: what the records
        // held (after the clamp).
        #[cfg(feature = "diagnostics")]
        {
            let always = !crate::host::traced_shaders().is_empty()
                && crate::host::is_traced(&crate::pipeline::shaders_of(pipeline));
            if always || crate::capture::dump_on() {
                let count = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                let name = crate::pipeline::shaders_of(pipeline);
                crate::capture::read_indirect(
                    list,
                    (&clamped, dst_offset),
                    count,
                    (kind, stride, max),
                    name,
                    always,
                );
            }
        }
        if needs_done {
            crate::indirect::done(list, &clamped);
        }
        if kind == DISPATCH {
            self.probe_hdr_compute(list);
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            list.note_work(true);
            self.ambient(list);
        } else {
            self.note_hdr_draw();
            DRAWN.fetch_add(1, Ordering::Relaxed);
            list.note_work(false);
        }
        Some(true)
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(
    kind: u32,
    stride: u32,
) -> Option<std::mem::ManuallyDrop<ID3D12CommandSignature>> {
    // Each thread keeps the few it was given (every indirect execution of
    // every title thread asked the global lock and took a reference on the
    // shared object); the answer takes no reference of its own: `MADE`
    // keeps them all for good.
    thread_local! {
        static SEEN: std::cell::RefCell<Vec<((u32, u32), usize)>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let borrowed = |raw: usize| {
        // SAFETY: a signature `MADE` holds until the process ends.
        std::mem::ManuallyDrop::new(unsafe {
            ID3D12CommandSignature::from_raw(raw as *mut std::ffi::c_void)
        })
    };
    if let Some(raw) = SEEN.with_borrow(|seen| {
        seen.iter()
            .find(|(k, _)| *k == (kind, stride))
            .map(|&(_, raw)| raw)
    }) {
        return Some(borrowed(raw));
    }
    let made = made_signature(kind, stride)?;
    let raw = made.as_raw() as usize;
    SEEN.with_borrow_mut(|seen| seen.push(((kind, stride), raw)));
    Some(borrowed(raw))
}

/// [`host_signature`] from the shared table, made once.
fn made_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Whether table UAV buffer writebacks are skipped for descriptors a shader
/// never stores to (`TARPON_TABLE_UAV_WRITE_SKIP=0` disables; on by default).
fn table_uav_write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("TARPON_TABLE_UAV_WRITE_SKIP") {
        Some(v) => crate::switch::value_is_on(Some(&v)),
        None => true,
    })
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need. `marked`: a shader's
/// writes through the view mark their pages (every translated shader's do);
/// the host's own (clears) do not.
fn readable(list: &HostList, u: &UsedResource, view: &View, marked: bool) {
    readable_entry(list, u, view, marked, true);
}

fn readable_entry(list: &HostList, u: &UsedResource, view: &View, marked: bool, writes: bool) {
    const SHADER_RESOURCE: u32 = 0x40 | 0x80;
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = buffer_of(view)
        && len > 0
    {
        let uav_writes = u.kind == ResourceType::Uav && writes;
        let (refresh_at, refresh_len) = if uav_writes && marked && shadow.marked() {
            shadow.page_range(address, len)
        } else {
            (address, len)
        };
        let asked = shadow.refresh(list, refresh_at, refresh_len);
        // A title copy into a constant view's bytes later in the submission
        // reaches this pass, which is how such bytes get known.
        if asked && matches!(view, View::Constant(..)) && crate::rewritten::enabled() {
            list.defer_constant(address as usize, len as usize);
        }
        if uav_writes {
            shadow.gpu_writes(list, address, len, marked);
        } else if u.kind == ResourceType::Srv && crate::descriptor::host::three_channel_srv(view) {
            for widened in crate::shadow::widened_in(address as usize, (address + len) as usize) {
                list.mark_widened_read(&widened.buffer);
            }
        }
    }
    match (view, u.kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            if *resource != 0 {
                let tested = TESTED_DEPTH.with(std::cell::Cell::get);
                if tested.0 == *resource {
                    TESTED_DEPTH.with(|d| d.set((*resource, true)));
                }
            }
            // A view of memory the GPU writes through another title texture
            // whose host copy this one could not share reads that copy.
            let copied = crate::resource::alias_source(*resource as This)
                .is_some_and(|a| crate::texture::alias_copy(list, a.get(), *resource as This));
            if !copied
                && let Some(t) = list.host_copy(*resource as This)
                && t.title_written()
            {
                crate::texture::upload(list, *resource as This, &t.texture);
            }
            crate::list::ensure_state(list, *resource as This, SHADER_RESOURCE);
            #[cfg(feature = "diagnostics")]
            if let Some(t) = crate::resource::host_resource(*resource as This) {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(list, *resource as This);
            list.texture_written(*resource as This);
            if writes {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            } else {
                // No shader stores through it (`crate::twin`: a depth
                // texture's twin stays as current as it was).
                crate::twin::reading(|| {
                    crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS)
                });
            }
        }
        _ => {}
    }
}

/// The title memory a buffer view reads and the host copy it is in.
/// Constant buffers (raw views) to their copy's end at most; others in the
/// copy their host view reads.
fn buffer_of(view: &View) -> Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
    match *view {
        View::Constant(address, size) => crate::shadow::find(address, 1).map(|s| {
            let len = u64::from(size).min(s.left(address));
            (s, address, len)
        }),
        _ => crate::descriptor::host::view_copy(view),
    }
}

/// At submission, for a table made afresh for a snapshot (`State::tables`)
/// in the `made.len()` dynamic slots from `first` of the host heap behind
/// the title heap at `heap.0`: each slot whose record at `table` is no
/// longer the one in `made`, which the slot was made from, is made again
/// from the record there now, and the buffer range its view reads is given
/// to `refresh`. The title rewrote such a slot after the pass was recorded;
/// a table in place shows the new view (and a `Slot` step brings its range
/// up to date), so this one does. A constant view rewritten so reads its
/// buffer's host copy like any other: its snapshot was of the view before.
/// `halves`: the slots the shader moves halves through, where a 16-bit
/// float or signed buffer view is made again as its unsigned twin.
///
/// `heap.1` is the identity of the host heap the slots were taken from
/// (`HostHeap::id`): another one behind that address by now (the title
/// released its heap and a later heap took the address) is left alone, as
/// it is when dynamic slots are given back.
fn remake_table(
    heap: (usize, u64),
    table: u64,
    first: u32,
    made: &std::sync::Mutex<Vec<[u32; 3]>>,
    halves: &[bool],
    refresh: &mut dyn FnMut(&std::sync::Arc<crate::shadow::Shadow>, usize, usize),
) {
    let mut made = made.lock().unwrap_or_else(|e| e.into_inner());
    // In one read, through the kernel: the title unmaps heap pages too.
    let mut now = vec![0u8; made.len() * 32];
    if !crate::host::read_into(table as *const u8, &mut now) {
        return;
    }
    crate::rewritten::records_read(now.len() as u64);
    let record = |k: usize| -> [u32; 3] {
        std::array::from_fn(|w| {
            let at = 32 * k + 4 * w;
            u32::from_le_bytes([now[at], now[at + 1], now[at + 2], now[at + 3]])
        })
    };
    if (0..made.len()).all(|k| record(k) == made[k]) {
        return;
    }
    // The views are let go last, outside every lock taken here: a pin may
    // hold the last reference of a resource the title released. No host
    // heap, or another one: the title released the heap, and no one reads
    // its slots.
    let views = crate::descriptor::with_host(heap.0, |host| {
        let mut views = Vec::new();
        if host.id() != heap.1 {
            return views;
        }
        for (k, was) in made.iter_mut().enumerate() {
            let record = record(k);
            if record == *was {
                continue;
            }
            *was = record;
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::info!(
                    "the title rewrote a slot of a table made afresh for a snapshot of constants after its pass \
                     was recorded: such slots are made again when the list is submitted"
                )
            });
            let half = halves.get(k).copied().unwrap_or(false);
            crate::rewritten::slots_remade(1);
            let Some(view) = host.remake_at(first + k as u32, record, half) else {
                continue;
            };
            // None for a texture's view: nothing of it is copied here.
            if let Some((shadow, address, len)) = buffer_of(&view)
                && len > 0
            {
                refresh(&shadow, address as usize, len as usize);
            }
            views.push(view);
        }
        views
    });
    drop(made);
    drop(views);
}

/// The constant view the title has at `handle`, if a pass of `list` is to
/// read a snapshot of it: its address and as many of its bytes as its
/// buffer holds. A title copy rewrites bytes of it under a pass
/// (`crate::rewritten`), and the list declared no write by its shaders over
/// any of them since the last title copy there: what they wrote is in no
/// snapshot, so such constants are read in place.
fn rewritten_constant(list: &HostList, handle: u64) -> Option<(u64, u64)> {
    let view = crate::descriptor::view(handle)?;
    let View::Constant(address, size) = *view else {
        return None;
    };
    // Most constants are not: asked before their buffer is looked up.
    if !crate::rewritten::known(address, u64::from(size)) {
        return None;
    }
    let len = u64::from(size).min(crate::shadow::find(address, 1)?.left(address));
    (len > 0 && crate::rewritten::known(address, len) && !list.shader_wrote(address, len))
        .then_some((address, len))
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_resource(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            // Its console memory: another view of it (a placed one) is
            // another host texture.
            let at = crate::resource::texture_memory(r).map_or(0, |(p, _)| p as u64);
            format!(
                "{}x{} f{} flags {:#x} mem {at:#x}",
                d.Width, d.Height, d.Format.0, d.Flags.0
            )
        })
    };
    // Small buffers (exposure, counters): their title memory now, as floats.
    let small = |range: Option<(u64, u64)>| match range {
        Some((at, len))
            if len <= 64 && crate::texture::committed(at as *const u8, len as usize) =>
        {
            // SAFETY: `len` committed bytes of title memory.
            let b = unsafe { std::slice::from_raw_parts(at as *const u8, len as usize) };
            let f: Vec<f32> = b
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            format!(" = {f:?}")
        }
        _ => String::new(),
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This).unwrap_or_else(|| {
            let range = crate::descriptor::host::buffer_range(v);
            format!("buffer {range:?}{}", small(range))
        }),
        // A buffer has no host texture: its title range, as for a shader view.
        Some(v @ View::Unordered(r, ..)) => texture(*r as This).map_or_else(
            || {
                let range = crate::descriptor::host::buffer_range(v);
                format!("uav buffer {range:?}{}", small(range))
            },
            |t| format!("uav {t}"),
        ),
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are, read
        // through the kernel (asking `VirtualQuery` first cost milliseconds
        // per draw in the title's pools, with every draw noted).
        Some(View::Constant(address, size)) if *size >= 16 => {
            let mut bytes = [0u8; 16];
            if crate::host::read_into(*address as *const u8, &mut bytes) {
                let v: [f32; 4] = std::array::from_fn(|i| {
                    f32::from_le_bytes([0, 1, 2, 3].map(|k| bytes[4 * i + k]))
                });
                format!("Constant({address:#x}, {size}) {v:?}")
            } else {
                format!("Constant({address:#x}, {size})")
            }
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// A user-data entry that takes the heap index of a root view's view.
fn is_root_view(u: &tarpon_shader::emit::UserData) -> bool {
    u.root == RootType::Descriptor && u.dword >= tarpon_shader::emit::ROOT_SRV_VIEW
}

/// Whether `u` is a root view's offset in the copy its view shows: a root
/// descriptor's dword 4. A root constant's dword 4 is a value.
fn is_root_view_offset(u: &tarpon_shader::emit::UserData) -> bool {
    u.root == RootType::Descriptor && u.dword == tarpon_shader::emit::ROOT_VIEW_OFFSET
}

/// Whether a shader reads root views through views the host makes.
fn has_root_views(t: &tarpon_shader::emit::HostShader) -> bool {
    t.user_data.iter().any(is_root_view)
}

/// `DispatchX`'s flag that the counts are threads, not groups (the console's
/// dispatch initiator bit "use thread dimensions"; DexNom's fork bc3cd4b0).
/// Taken for groups, a stage of the ray-tracing structure builder ran up to
/// 64 times its threads and stored over the structures after its own.
const THREAD_DIMENSIONS: u32 = 0x20;

/// `TARPON_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word of `kind` the host
/// computes (`RootType::Other`): the root parameter and its dword there.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let host = &stage.translated().host;
    let word = host
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

/// Logs each pipeline's first dispatch counted in threads: what it asked
/// for, its group, whether the last group is a part of one (`partial`) and
/// whether the form whose lanes past the count leave runs it (`limited`);
/// a part of a group without it runs whole (a warning).
fn note_counted_in_threads(
    name: &str,
    threads: [u32; 3],
    size: [u32; 3],
    partial: bool,
    limited: bool,
) {
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    THREAD_COUNTED.fetch_add(1, Ordering::Relaxed);
    if !SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(name.to_owned())
    {
        return;
    }
    if partial && !limited {
        tracing::warn!(
            pipeline = name,
            ?threads,
            group = ?size,
            "a dispatch counted in threads whose program cannot leave the lanes past the count: its last group runs whole"
        );
    } else {
        tracing::info!(pipeline = name, ?threads, group = ?size, partial, limited, "a dispatch counted in threads");
    }
}

/// Dispatches counted in threads (`DispatchX`) so far.
static THREAD_COUNTED: AtomicU64 = AtomicU64::new(0);

/// Dispatches counted in threads so far.
#[cfg(test)]
pub(crate) fn thread_counted() -> u64 {
    THREAD_COUNTED.load(Ordering::Relaxed)
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

#[cfg(test)]
mod tests {
    mod copy_order;
    mod direct_rects;
    mod flight;
    mod root_scalar;
    mod tracked_rows;

    use super::*;
    use crate::backend::{HostGpu, HostMemory};

    /// A root signature that indexes the heaps directly needs one of each
    /// kind bound before it is set: our sampler heap stands in for a title
    /// that binds none, which a compute list that only reads views does.
    #[test]
    fn a_list_without_a_sampler_heap_gets_ours() {
        // The title binds both: nothing of ours.
        assert_eq!(State::wanted([0x10, 0x20], false), [0x10, 0x20]);
        // Views only: our sampler heap after them.
        assert_eq!(State::wanted([0x10, 0], false), [0x10, SAMPLERS_OURS]);
        // Neither, with title memory's views needed: ours of both kinds.
        assert_eq!(State::wanted([0, 0], true), [MEMORY_HEAP, SAMPLERS_OURS]);
        // A title sampler heap stays whatever the views are.
        assert_eq!(State::wanted([0, 0x20], true), [MEMORY_HEAP, 0x20]);
    }
    use crate::compute::{Param, srv, uav};
    use crate::object::{HRESULT, S_OK};
    use windows::core::s;

    /// A root constant's dword 4 is a value: only a root descriptor's dword
    /// 4 names its view's offset.
    #[test]
    fn only_a_root_descriptors_dword_four_is_a_view_offset() {
        let u = |root, dword| tarpon_shader::emit::UserData {
            index: 0,
            slot: 0,
            root,
            dword,
        };
        let offset = tarpon_shader::emit::ROOT_VIEW_OFFSET;
        assert!(is_root_view_offset(&u(RootType::Descriptor, offset)));
        assert!(!is_root_view_offset(&u(RootType::Constants, offset)));
        assert!(!is_root_view_offset(&u(RootType::Table, offset)));
    }

    /// Reads 16 dwords 64 bytes apart from `offset` past the root view
    /// (heap index in the table) as the translated shaders do: the root
    /// address's offset in the view plus their own.
    const SOURCE: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
cbuffer c : register(b0) { uint root; uint offset; }
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst.Store(id.x * 4, src.Load(root + offset + id.x * 64));
}
"#;

    const MARKED_WRITE_SOURCE: &str = r#"
RWByteAddressBuffer dst : register(u0);
ByteAddressBuffer marks : register(t0);
RWByteAddressBuffer writes : register(u1);
cbuffer c : register(b0) { uint slot; uint byte_offset; uint value; }
[numthreads(1, 1, 1)]
void main() {
    dst.Store(byte_offset, value);
    uint2 m = marks.Load2(slot * 8);
    uint bit = m.x + ((m.y + byte_offset) >> 16);
    uint old;
    writes.InterlockedOr((bit >> 5) * 4, 1u << (bit & 31), old);
}
"#;

    /// The marked write shader's root signature: a table of one unordered
    /// view, the marks, the write bitmap and three constants.
    const MARKED_WRITES: &[Param] = &[
        Param::Table(&[uav(0, 1)]),
        Param::Srv {
            register: 0,
            space: 0,
        },
        Param::Uav { register: 1 },
        Param::Constants {
            register: 0,
            count: 3,
        },
    ];

    /// Whether the host's HLSL compiler builds the marked write shader. Wine's
    /// (vkd3d-shader) fails on its interlocked write to the bitmap, so these
    /// tests skip there.
    fn marked_writes_build() -> bool {
        match crate::compute::pipeline(MARKED_WRITE_SOURCE, s!("root"), 0, MARKED_WRITES) {
            Ok(_) => true,
            Err(e) if crate::under_wine() => {
                eprintln!(
                    "skipped: Wine's HLSL compiler cannot build the marked write shader ({e})"
                );
                false
            }
            Err(e) => panic!("the marked write shader does not build: {e}"),
        }
    }

    fn buffer_at_address(address: u64, bytes: u64) -> This {
        let desc: [u32; 14] = [
            1,
            0,
            0,
            0,
            bytes as u32,
            (bytes >> 32) as u32,
            1,
            1 | 1 << 16,
            0,
            1,
            0,
            1,
            0,
            0,
        ];
        let mut out = std::ptr::null();
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let made = crate::resource::create_at_address(
            std::ptr::null(),
            address,
            desc.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, S_OK);
        out
    }

    fn view_heap(
        count: u32,
    ) -> (
        This,
        &'static crate::descriptor::Heap,
        &'static crate::descriptor::host::HostHeap,
    ) {
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, count, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
            S_OK
        );
        let title_heap = crate::descriptor::heap(heap);
        let heap_host = title_heap.host().expect("a host view heap");
        (heap, title_heap, heap_host)
    }

    fn dispatch_marked_uav(
        list: &HostList,
        heap_host: &crate::descriptor::host::HostHeap,
        (root, pso): &(ID3D12RootSignature, ID3D12PipelineState),
        table_slot: u32,
        mark_slot: u32,
        byte_offset: u32,
        value: u32,
    ) {
        let marks = heap_host.marks().expect("marks table");
        let writes = crate::shadow::view_writes(false).expect("view_writes bitmap");
        // SAFETY: live resource.
        let marks_gpu = unsafe { marks.GetGPUVirtualAddress() };
        list.keep(marks);
        let constants = [mark_slot, byte_offset, value];
        // SAFETY: an open list and live objects.
        unsafe {
            list.list
                .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
            list.list.SetComputeRootSignature(root);
            list.list
                .SetComputeRootDescriptorTable(0, heap_host.gpu(table_slot));
            list.list.SetComputeRootShaderResourceView(1, marks_gpu);
            list.list.SetComputeRootUnorderedAccessView(2, writes);
            list.list
                .SetComputeRoot32BitConstants(3, 3, constants.as_ptr().cast(), 0);
            list.list.SetPipelineState(pso);
            list.list.Dispatch(1, 1, 1);
        }
    }

    /// Sub-64 KiB marked UAV writes must expand `Shadow::refresh` to the
    /// enclosing 64 KiB page so `Tracked::take` guards it before execution
    /// and `copy_back_marks` writes GPU bytes back while keeping neighbor
    /// guest bytes intact.
    #[test]
    fn marked_subpage_uav_writes_copy_back_and_keep_neighbor_bytes() {
        if !marked_writes_build() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let p = crate::watch::tests::pool(1);
        // SAFETY: committed write-watched page of 64 KiB.
        unsafe {
            ((p + 0x100) as *mut u32).write_volatile(0x1122_3344);
            ((p + 0x2000) as *mut u32).write_volatile(0x5566_7788);
        }
        let buf = buffer_at_address(p as u64, crate::watch::PAGE as u64);
        let (_, title_heap, heap_host) = view_heap(8);
        let _ = host.log_messages();

        let uav_desc: [u32; 10] = [39, 1, 1024, 0, 64, 0, 0, 0, 1, 0];
        let slot0 = title_heap.start;
        crate::descriptor::create_uav(std::ptr::null(), buf, std::ptr::null(), &uav_desc, slot0);
        let view = crate::descriptor::view(slot0).expect("subpage uav view");
        let _ = heap_host.mirror(0, slot0, true);

        let shader = compile_cs(MARKED_WRITE_SOURCE, MARKED_WRITES);
        let list = host.new_list().unwrap();
        readable(&list, &used(ResourceType::Uav), &view, true);
        dispatch_marked_uav(&list, heap_host, &shader, 0, 0, 0, 0xDEAD_BEEF);
        list.close();
        host.execute(&[&list]);

        assert_eq!(host.log_messages(), None);
        // SAFETY: bytes inside our page.
        unsafe {
            assert_eq!(((p + 4096) as *const u32).read_volatile(), 0xDEAD_BEEF);
            assert_eq!(((p + 0x100) as *const u32).read_volatile(), 0x1122_3344);
            assert_eq!(((p + 0x2000) as *const u32).read_volatile(), 0x5566_7788);
        }
        crate::shadow::unregister(buf as usize, p as u64);
    }

    /// A title copy to a disjoint offset on the same 64 KiB page while a
    /// sub-64 KiB marked UAV is pending arms `Tracked::saved`, and
    /// `copy_back_marks` 3-way merges GPU, CPU, and pre-existing bytes.
    #[test]
    fn marked_subpage_uav_and_cpu_disjoint_write_three_way_merge() {
        if !marked_writes_build() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let p = crate::watch::tests::pool(1);
        // SAFETY: committed write-watched page of 64 KiB.
        unsafe {
            ((p + 0x100) as *mut u32).write_volatile(0x1122_3344);
        }
        let buf = buffer_at_address(p as u64, crate::watch::PAGE as u64);
        let (_, title_heap, heap_host) = view_heap(8);
        let _ = host.log_messages();

        let uav_desc: [u32; 10] = [39, 1, 1024, 0, 64, 0, 0, 0, 1, 0];
        let slot0 = title_heap.start;
        crate::descriptor::create_uav(std::ptr::null(), buf, std::ptr::null(), &uav_desc, slot0);
        let view = crate::descriptor::view(slot0).expect("subpage uav view");
        let _ = heap_host.mirror(0, slot0, true);

        let cpu_val = 0xCAFE_BABEu32.to_le_bytes();
        let shader = compile_cs(MARKED_WRITE_SOURCE, MARKED_WRITES);
        let list = host.new_list().unwrap();
        readable(&list, &used(ResourceType::Uav), &view, true);
        list.defer_copy((p + 0x2000) as *mut u8, cpu_val.as_ptr(), cpu_val.len());
        dispatch_marked_uav(&list, heap_host, &shader, 0, 0, 0, 0xDEAD_BEEF);
        list.close();
        host.execute(&[&list]);

        assert_eq!(host.log_messages(), None);
        // SAFETY: bytes inside our page.
        unsafe {
            assert_eq!(((p + 4096) as *const u32).read_volatile(), 0xDEAD_BEEF);
            assert_eq!(((p + 0x2000) as *const u32).read_volatile(), 0xCAFE_BABE);
            assert_eq!(((p + 0x100) as *const u32).read_volatile(), 0x1122_3344);
        }
        crate::shadow::unregister(buf as usize, p as u64);
    }

    /// Live GPU regression test covering write-watched (`MEM_WRITE_WATCH`)
    /// pages (unarmed marked UAV + declared UAV) AND a mixed tracked +
    /// untracked (`PAGE_READWRITE`) shadow: when a compute shader writes
    /// `[0..4)` and the CPU writes `[16..20)` right before copy-back, the
    /// CPU's bytes must never be clobbered and untracked plain memory must
    /// stay `PAGE_READWRITE`.
    #[test]
    fn writewatch_and_untracked_uav_copy_back_preserve_cpu_writes() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualQuery,
        };
        let Some(host) = crate::host::host() else {
            return;
        };
        // Single-thread marked UAV shader using SM 5.0 `RWByteAddressBuffer::Store`
        // so Wine's `vkd3d-shader` compiles and runs it live on D3DMetal.
        const LIVE_MARKED_WRITE: &str = r#"
RWByteAddressBuffer dst : register(u0);
RWByteAddressBuffer writes : register(u1);
cbuffer c : register(b0) { uint byte_offset; uint value; uint mark_word_bytes; uint mark_mask; }
[numthreads(1, 1, 1)]
void main() {
    dst.Store(byte_offset, value);
    if (mark_mask != 0) {
        writes.Store(mark_word_bytes, mark_mask);
    }
}
"#;
        const LIVE_PARAMS: &[Param] = &[
            Param::Table(&[uav(0, 1)]),
            Param::Uav { register: 1 },
            Param::Constants {
                register: 0,
                count: 4,
            },
        ];
        let (root, pso) = compile_cs(LIVE_MARKED_WRITE, LIVE_PARAMS);
        let dispatch = |list: &HostList,
                        heap_host: &crate::descriptor::host::HostHeap,
                        table_slot: u32,
                        byte_offset: u32,
                        value: u32,
                        mark_bit: Option<u32>| {
            let writes = crate::shadow::view_writes(false).expect("view_writes bitmap");
            let (mark_word_bytes, mark_mask) = match mark_bit {
                Some(bit) => ((bit >> 5) * 4, 1u32 << (bit & 31)),
                None => (0, 0),
            };
            let constants = [byte_offset, value, mark_word_bytes, mark_mask];
            // SAFETY: an open list and live objects.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list
                    .SetComputeRootDescriptorTable(0, heap_host.gpu(table_slot));
                list.list.SetComputeRootUnorderedAccessView(1, writes);
                list.list
                    .SetComputeRoot32BitConstants(2, 4, constants.as_ptr().cast(), 0);
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(1, 1, 1);
            }
        };
        let (_, title_heap, heap_host) = view_heap(8);
        let _ = host.log_messages();

        // Case 1: Write-watched pool page + unarmed marked UAV (bindless/heap
        // path where `gpu_writes` was NOT declared): CPU write to `[16..20)`
        // before copy-back must NOT be clobbered by `copy_back_marks`.
        let p = crate::watch::tests::pool(1);
        // SAFETY: committed write-watched page of 64 KiB.
        unsafe {
            (p as *mut u32).write_volatile(0x1111_1111);
            ((p + 16) as *mut u32).write_volatile(0x2222_2222);
        }
        let buf_pool = buffer_at_address(p as u64, crate::watch::PAGE as u64);
        let shadow_pool =
            crate::shadow::find(p as u64, crate::watch::PAGE as u64).expect("pool shadow");
        let pool_mark = shadow_pool.mark_entry(p as u64).map(|(bit, _)| bit);
        assert!(
            pool_mark.is_some(),
            "write-watched pool shadow must be marked"
        );
        let uav_at_0: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        let slot0 = title_heap.start;
        crate::descriptor::create_uav(
            std::ptr::null(),
            buf_pool,
            std::ptr::null(),
            &uav_at_0,
            slot0,
        );
        let view0 = crate::descriptor::view(slot0).expect("pool uav view");
        let _ = heap_host.mirror(0, slot0, true);

        let cpu_val = 0xCAFE_BABEu32.to_le_bytes();
        let list = host.new_list().unwrap();
        // Refresh as read-only (no `gpu_writes` arming), then title writes
        // `[16..20)` before the GPU shader writes `[0..4)` and marks the page.
        readable(&list, &used(ResourceType::Srv), &view0, false);
        list.defer_copy((p + 16) as *mut u8, cpu_val.as_ptr(), cpu_val.len());
        dispatch(&list, heap_host, 0, 0, 0xDEAD_BEEF, pool_mark);
        list.close();
        host.execute(&[&list]);
        assert_eq!(host.log_messages(), None);
        // SAFETY: bytes inside our page.
        let cpu_after = unsafe { ((p + 16) as *const u32).read_volatile() };
        assert_eq!(
            cpu_after, 0xCAFE_BABE,
            "unarmed marked copy-back must keep CPU write on write-watched page"
        );

        // Case 2: Write-watched pool page + armed marked UAV: 3-way merge
        // preserves BOTH GPU `[0..4)` and CPU `[16..20)`.
        // SAFETY: committed write-watched page of 64 KiB.
        unsafe {
            (p as *mut u32).write_volatile(0x1111_1111);
            ((p + 16) as *mut u32).write_volatile(0x2222_2222);
        }
        let list_armed = host.new_list().unwrap();
        readable(&list_armed, &used(ResourceType::Uav), &view0, true);
        list_armed.defer_copy((p + 16) as *mut u8, cpu_val.as_ptr(), cpu_val.len());
        dispatch(&list_armed, heap_host, 0, 0, 0xDEAD_BEEF, pool_mark);
        list_armed.close();
        host.execute(&[&list_armed]);
        assert_eq!(host.log_messages(), None);
        // SAFETY: bytes inside our page.
        unsafe {
            assert_eq!(
                (p as *const u32).read_volatile(),
                0xDEAD_BEEF,
                "armed GPU write copied back"
            );
            assert_eq!(
                ((p + 16) as *const u32).read_volatile(),
                0xCAFE_BABE,
                "armed copy-back preserved CPU write"
            );
        }

        // Case 3: Write-watched pool page + declared `gpu_writes(..., false)`
        // (snapshot 3-way merge): both GPU `[0..4)` and CPU `[16..20)` survive.
        // SAFETY: committed write-watched page of 64 KiB.
        unsafe {
            (p as *mut u32).write_volatile(0x1111_1111);
            ((p + 16) as *mut u32).write_volatile(0x2222_2222);
        }
        let list2 = host.new_list().unwrap();
        shadow_pool.refresh(&list2, p as u64, crate::watch::PAGE as u64);
        shadow_pool.gpu_writes(&list2, p as u64, crate::watch::PAGE as u64, false);
        list2.defer_copy((p + 16) as *mut u8, cpu_val.as_ptr(), cpu_val.len());
        dispatch(&list2, heap_host, 0, 0, 0xDEAD_BEEF, None);
        list2.close();
        host.execute(&[&list2]);
        assert_eq!(host.log_messages(), None);
        // SAFETY: bytes inside our page.
        unsafe {
            assert_eq!(
                (p as *const u32).read_volatile(),
                0xDEAD_BEEF,
                "declared GPU write copied back"
            );
            assert_eq!(
                ((p + 16) as *const u32).read_volatile(),
                0xCAFE_BABE,
                "declared copy-back preserved CPU write"
            );
        }
        crate::shadow::unregister(buf_pool as usize, p as u64);

        // Case 4: Mixed tracked (`MEM_WRITE_WATCH`) + untracked plain
        // (`PAGE_READWRITE`) shadow: UAV targets the untracked plain page,
        // GPU writes `[0..4)`, CPU writes `[16..20)` right before copy-back.
        let page = crate::watch::PAGE;
        let (pool, plain) = (0..8)
            .find_map(|_| {
                // SAFETY: fresh reservation released immediately, then two adjacent pages.
                unsafe {
                    let base = VirtualAlloc(std::ptr::null(), 2 * page, MEM_RESERVE, PAGE_READWRITE)
                        as usize;
                    VirtualFree(base as *mut _, 0, MEM_RELEASE);
                    let at = |q: usize, kind: u32| {
                        VirtualAlloc(
                            q as *const _,
                            page,
                            MEM_RESERVE | MEM_COMMIT | kind,
                            PAGE_READWRITE,
                        ) as usize
                    };
                    let (a, b) = (
                        at(base, crate::watch::tests::MEM_WRITE_WATCH),
                        at(base + page, 0),
                    );
                    if base != 0 && a == base && b == base + page {
                        return Some((a, b));
                    }
                    [a, b]
                        .into_iter()
                        .filter(|&q| q != 0)
                        .for_each(crate::watch::tests::free);
                    None
                }
            })
            .expect("two adjacent pages");
        // SAFETY: bytes inside our plain page.
        unsafe {
            (plain as *mut u32).write_volatile(0x1111_1111);
            ((plain + 16) as *mut u32).write_volatile(0x2222_2222);
        }
        let buf_mixed = buffer_at_address(pool as u64, (2 * page) as u64);
        let shadow_mixed =
            crate::shadow::find(pool as u64, (2 * page) as u64).expect("mixed shadow");
        let plain_mark = shadow_mixed.mark_entry(plain as u64).map(|(bit, _)| bit);
        // Raw UAV starting at `plain` (offset `page` = 16384 dwords).
        let uav_plain: [u32; 10] = [39, 1, (page / 4) as u32, 0, 64, 0, 0, 0, 1, 0];
        let slot1 = title_heap.start + 32;
        crate::descriptor::create_uav(
            std::ptr::null(),
            buf_mixed,
            std::ptr::null(),
            &uav_plain,
            slot1,
        );
        let view1 = crate::descriptor::view(slot1).expect("mixed plain uav view");
        let _ = heap_host.mirror(1, slot1, true);

        let list3 = host.new_list().unwrap();
        readable(&list3, &used(ResourceType::Uav), &view1, true);
        list3.defer_copy((plain + 16) as *mut u8, cpu_val.as_ptr(), cpu_val.len());
        dispatch(&list3, heap_host, 1, 0, 0xDEAD_BEEF, plain_mark);
        list3.close();
        host.execute(&[&list3]);
        assert_eq!(host.log_messages(), None);

        // SAFETY: bytes inside our plain page.
        unsafe {
            assert_eq!(
                (plain as *const u32).read_volatile(),
                0xDEAD_BEEF,
                "GPU write on untracked page of mixed shadow must copy back"
            );
            assert_eq!(
                ((plain + 16) as *const u32).read_volatile(),
                0xCAFE_BABE,
                "CPU write on untracked page of mixed shadow must not be clobbered"
            );
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: valid out pointer.
        unsafe { VirtualQuery(plain as *const _, &mut info, size_of_val(&info)) };
        assert_eq!(
            info.Protect, PAGE_READWRITE,
            "untracked plain page must remain PAGE_READWRITE after copy-back"
        );
        crate::shadow::unregister(buf_mixed as usize, pool as u64);
    }

    /// Unaligned and `< 64 KiB` / cross-page `Shadow`s clamp `page_range`
    /// cleanly and copy back marked sub-range UAV writes across the page
    /// boundary without disturbing surrounding title memory.
    #[test]
    fn marked_subpage_uav_unaligned_and_cross_page_shadow_bounds() {
        if !marked_writes_build() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let p = crate::watch::tests::pool(2);
        let shadow_addr = p as u64 + 0xFF00;
        let shadow_len = 0x300u64;
        // Pure `Shadow::page_range` checks: single-page unaligned `< 64 KiB`.
        let small = p as u64 + 0x1000;
        crate::shadow::register(1, small, 0x2000);
        let small_copy = crate::shadow::find(small, 0x2000).expect("small shadow");
        assert_eq!(small_copy.page_range(small + 0x400, 0x100), (small, 0x2000));
        assert_eq!(small_copy.page_range(small, 0), (small, 0));
        assert_eq!(
            small_copy.page_range(small + 0x3000, 0x100),
            (small + 0x2000, 0)
        );
        assert_eq!(
            small_copy.page_range(u64::MAX - 8, 128),
            (small + 0x2000, 0)
        );
        crate::shadow::unregister(1, small);

        // SAFETY: sentinel bytes outside `[shadow_addr, shadow_addr + shadow_len)`.
        unsafe {
            ((p + 0xFE00) as *mut u32).write_volatile(0xA1A2_A3A4);
            ((p + 0x1_0300) as *mut u32).write_volatile(0xB1B2_B3B4);
        }
        let buf = buffer_at_address(shadow_addr, shadow_len);
        let shadow = crate::shadow::find(shadow_addr, shadow_len).expect("cross-page shadow");
        assert_eq!(shadow.page_range(shadow_addr, 0x80), (shadow_addr, 0x100));
        assert_eq!(
            shadow.page_range(p as u64 + 0x1_0000, 0x80),
            (p as u64 + 0x1_0000, 0x200)
        );
        assert_eq!(
            shadow.page_range(shadow_addr + 0x80, 0x100),
            (shadow_addr, shadow_len)
        );

        let (_, title_heap, heap_host) = view_heap(8);
        let _ = host.log_messages();
        // UAV `[p + 0xFF80 .. p + 0x1_0080)` crosses the 64 KiB page boundary.
        let uav_desc: [u32; 10] = [39, 1, 32, 0, 64, 0, 0, 0, 1, 0];
        let slot0 = title_heap.start;
        crate::descriptor::create_uav(std::ptr::null(), buf, std::ptr::null(), &uav_desc, slot0);
        let view = crate::descriptor::view(slot0).expect("cross-page subrange uav");
        let _ = heap_host.mirror(0, slot0, true);

        let shader = compile_cs(MARKED_WRITE_SOURCE, MARKED_WRITES);
        let list = host.new_list().unwrap();
        readable(&list, &used(ResourceType::Uav), &view, true);
        dispatch_marked_uav(&list, heap_host, &shader, 0, 0, 0, 0x1234_5678);
        dispatch_marked_uav(&list, heap_host, &shader, 0, 0, 0x80, 0x9ABC_DEF0);
        list.close();
        host.execute(&[&list]);

        assert_eq!(host.log_messages(), None);
        // SAFETY: bytes inside our 2-page pool.
        unsafe {
            assert_eq!(((p + 0xFF80) as *const u32).read_volatile(), 0x1234_5678);
            assert_eq!(((p + 0x1_0000) as *const u32).read_volatile(), 0x9ABC_DEF0);
            assert_eq!(((p + 0xFE00) as *const u32).read_volatile(), 0xA1A2_A3A4);
            assert_eq!(((p + 0x1_0300) as *const u32).read_volatile(), 0xB1B2_B3B4);
        }
        crate::shadow::unregister(buf as usize, shadow_addr);
    }

    /// Multiple sub-64 KiB marked UAVs and a preceding `Step::Copy` on the
    /// same 64 KiB page within one command list all land in title memory.
    #[test]
    fn marked_subpage_uavs_after_copy_in_same_list() {
        if !marked_writes_build() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let p = crate::watch::tests::pool(1);
        let buf = buffer_at_address(p as u64, crate::watch::PAGE as u64);
        let (_, title_heap, heap_host) = view_heap(8);
        let _ = host.log_messages();

        let uav1_desc: [u32; 10] = [39, 1, 1024, 0, 64, 0, 0, 0, 1, 0];
        let uav2_desc: [u32; 10] = [39, 1, 8192, 0, 64, 0, 0, 0, 1, 0];
        let slot0 = title_heap.start;
        let slot1 = title_heap.start + 32;
        crate::descriptor::create_uav(std::ptr::null(), buf, std::ptr::null(), &uav1_desc, slot0);
        crate::descriptor::create_uav(std::ptr::null(), buf, std::ptr::null(), &uav2_desc, slot1);
        let view1 = crate::descriptor::view(slot0).expect("uav1");
        let view2 = crate::descriptor::view(slot1).expect("uav2");
        let _ = heap_host.mirror(0, slot0, true);
        let _ = heap_host.mirror(1, slot1, true);

        let copy_src = 0x1111_1111u32.to_le_bytes();
        let shader = compile_cs(MARKED_WRITE_SOURCE, MARKED_WRITES);
        let list = host.new_list().unwrap();
        list.defer_copy((p + 0x200) as *mut u8, copy_src.as_ptr(), copy_src.len());
        readable(&list, &used(ResourceType::Uav), &view1, true);
        dispatch_marked_uav(&list, heap_host, &shader, 0, 0, 0, 0x2222_2222);
        readable(&list, &used(ResourceType::Uav), &view2, true);
        dispatch_marked_uav(&list, heap_host, &shader, 1, 1, 0, 0x3333_3333);
        list.close();
        host.execute(&[&list]);

        assert_eq!(host.log_messages(), None);
        // SAFETY: bytes inside our page.
        unsafe {
            assert_eq!(((p + 0x200) as *const u32).read_volatile(), 0x1111_1111);
            assert_eq!(((p + 0x1000) as *const u32).read_volatile(), 0x2222_2222);
            assert_eq!(((p + 0x8000) as *const u32).read_volatile(), 0x3333_3333);
        }
        crate::shadow::unregister(buf as usize, p as u64);
    }

    /// A root UAV bound at a non-64 KiB-aligned offset (`State::root_view`)
    /// and a bindless heap UAV hull (`crate::bindless::refresh`) both expand
    /// their refresh to enclosing 64 KiB page bounds.
    #[test]
    fn marked_unaligned_root_uav_and_bindless_subpage_refresh() {
        if !marked_writes_build() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let p = crate::watch::tests::pool(2);
        // SAFETY: committed write-watched 2-page buffer.
        unsafe {
            ((p + 0x100) as *mut u32).write_volatile(0x1122_3344);
            ((p + 0x1_0100) as *mut u32).write_volatile(0x5566_7788);
        }
        let buf = buffer_at_address(p as u64, (2 * crate::watch::PAGE) as u64);
        let (heap, title_heap, heap_host) = view_heap(8);
        let _ = host.log_messages();

        let shader = compile_cs(MARKED_WRITE_SOURCE, MARKED_WRITES);
        let list = host.new_list().unwrap();
        let mut state = State::default();
        state.set_heaps(&[heap]);
        state.set_view(true, 0, p as u64 + 4096);
        let (index, offset) = state
            .root_view(&list, true, 0, true, None)
            .expect("root uav");
        assert_eq!(offset, 4096);
        dispatch_marked_uav(&list, heap_host, &shader, index, index, offset, 0xBEEF_CAFE);
        list.close();
        host.execute(&[&list]);

        assert_eq!(host.log_messages(), None);
        // SAFETY: bytes inside our 2-page pool.
        unsafe {
            assert_eq!(((p + 4096) as *const u32).read_volatile(), 0xBEEF_CAFE);
            assert_eq!(((p + 0x100) as *const u32).read_volatile(), 0x1122_3344);
            assert_eq!(((p + 0x1_0100) as *const u32).read_volatile(), 0x5566_7788);
        }
        crate::shadow::unregister(buf as usize, p as u64);

        // Bindless refresh expands marked UAV hulls to `page_range` while keeping SRV hulls exact.
        let p2 = crate::watch::tests::pool(1);
        let buf2 = buffer_at_address(p2 as u64, crate::watch::PAGE as u64);
        let uav_desc: [u32; 10] = [39, 1, 1024, 0, 64, 0, 0, 0, 1, 0];
        let srv_desc: [u32; 10] = [39, 1, 0x1688, 0, 2048, 0, 64, 0, 1, 0];
        crate::descriptor::create_uav(
            std::ptr::null(),
            buf2,
            std::ptr::null(),
            &uav_desc,
            title_heap.start + 32,
        );
        crate::descriptor::create_srv(std::ptr::null(), buf2, &srv_desc, title_heap.start + 64);
        let uav_view = crate::descriptor::view(title_heap.start + 32).expect("bindless uav");
        let srv_view = crate::descriptor::view(title_heap.start + 64).expect("bindless srv");
        let viewed = crate::bindless::Viewed::default();
        viewed.set(0, Some(&uav_view), true);
        viewed.set(1, Some(&srv_view), true);
        let mut refreshed = Vec::new();
        crate::bindless::refresh(&viewed, |_, a, l| refreshed.push((a, l)));
        refreshed.sort_unstable();
        assert_eq!(refreshed, vec![(p2, crate::watch::PAGE), (p2 + 8192, 256)]);
        crate::shadow::unregister(buf2 as usize, p2 as u64);
    }

    fn compile() -> (ID3D12RootSignature, ID3D12PipelineState) {
        let constants = Param::Constants {
            register: 0,
            count: 2,
        };
        compile_cs(
            SOURCE,
            &[
                Param::Table(&[srv(0, 1)]),
                Param::Table(&[uav(0, 1)]),
                constants,
            ],
        )
    }

    /// A compute shader with a root signature of `params`.
    fn compile_cs(source: &str, params: &[Param]) -> (ID3D12RootSignature, ID3D12PipelineState) {
        crate::compute::pipeline(source, s!("root"), 0, params).unwrap()
    }

    /// Which pixels of a 64x64 host D32S8 `texture` (title texture `depth`)
    /// pass an EQUAL depth test against a square (two triangles, as the
    /// title's rectangles become) drawn over pixel `k - 1` (row by row) with
    /// z = k times the title's 1/65535 (`0x37800080`), the depth
    /// `VS_TiledLighting` gives draw k: entry `k - 1`.
    fn equal_test_passes(depth: This, texture: &ID3D12Resource) -> Vec<bool> {
        use windows::Win32::Graphics::Direct3D::{Fxc::D3DCompile, ID3DBlob};
        use windows::Win32::Graphics::Dxgi::Common::*;
        const SOURCE: &str = r#"
static const float2 CORNERS[6] = { float2(0, 0), float2(1, 0), float2(0, 1), float2(1, 0), float2(1, 1), float2(0, 1) };
float4 vs(uint v : SV_VertexID) : SV_Position {
    uint i = v / 6;
    float2 p = float2(i % 64, i / 64) + CORNERS[v % 6];
    return float4(p.x / 32.0 - 1.0, 1.0 - p.y / 32.0, (float)(i + 1) * asfloat(0x37800080), 1.0);
}
uint ps() : SV_Target { return 1; }
"#;
        let host = crate::host::host().unwrap();
        let blob = |entry: windows::core::PCSTR, target: windows::core::PCSTR| {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source and names outlive the call.
            unsafe {
                D3DCompile(
                    SOURCE.as_ptr().cast(),
                    SOURCE.len(),
                    s!("equal"),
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
        // The empty root signature, serialized (not embedded in the shader:
        // Wine's HLSL compiler ignores `[RootSignature]`).
        let root = crate::compute::root_signature(&host.device, &[]).unwrap();
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: borrowed for the call.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: bytes(&vs),
            PS: bytes(&ps),
            SampleMask: u32::MAX,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            DSVFormat: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            ..Default::default()
        };
        desc.RTVFormats[0] = DXGI_FORMAT_R32_UINT;
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0xf;
        desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        desc.RasterizerState.DepthClipEnable = true.into();
        desc.DepthStencilState.DepthEnable = true.into();
        desc.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        desc.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
        // SAFETY: a complete description.
        let pso: ID3D12PipelineState =
            unsafe { host.device.CreateGraphicsPipelineState(&desc) }.unwrap();
        let target_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R32_UINT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let mut target: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &target_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                None,
                &mut target,
            )
        }
        .unwrap();
        let target = target.unwrap();
        let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0;
        // SAFETY: outputs for one subresource.
        unsafe {
            host.device.GetCopyableFootprints(
                &target_desc,
                0,
                1,
                0,
                Some(&mut f),
                None,
                None,
                Some(&mut total),
            )
        };
        let (raw, data) = host.shared_buffer(total).unwrap();
        let list = host.new_list().unwrap();
        crate::list::ensure_state(&list, depth, 0x10);
        let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let (rtv, dsv) = (host.rtv(&target, None), host.dsv(texture, Some(&dsv)));
        // SAFETY: an open list; the target in the render target state, the
        // depth texture in the depth write state; copies into our buffer.
        unsafe {
            let l = &list.list;
            l.ClearRenderTargetView(rtv, &[0.0; 4], None);
            l.OMSetRenderTargets(1, Some(&rtv), false, Some(&dsv));
            l.RSSetViewports(&[D3D12_VIEWPORT {
                Width: 64.0,
                Height: 64.0,
                MaxDepth: 1.0,
                ..Default::default()
            }]);
            l.RSSetScissorRects(&[windows::Win32::Foundation::RECT {
                right: 64,
                bottom: 64,
                ..Default::default()
            }]);
            l.SetGraphicsRootSignature(&root);
            l.SetPipelineState(&pso);
            l.IASetPrimitiveTopology(
                windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            );
            l.DrawInstanced(64 * 64 * 6, 1, 0, 0);
            l.ResourceBarrier(&[crate::host::transition(
                &target,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&raw),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: f },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&target),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        list.close();
        host.execute(&[&list]);
        (0..64 * 64)
            .map(|i| {
                // SAFETY: inside the mapped buffer, by the footprint.
                unsafe {
                    (data.add(
                        f.Offset as usize + (i / 64) * f.Footprint.RowPitch as usize + (i % 64) * 4,
                    ) as *const u32)
                        .read()
                        == 1
                }
            })
            .collect()
    }

    /// A title buffer of `bytes` in memory of its own.
    pub(super) fn buffer(bytes: u64) -> This {
        let desc: [u32; 14] = [
            1,
            0,
            0,
            0,
            bytes as u32,
            (bytes >> 32) as u32,
            1,
            1 | 1 << 16,
            0,
            1,
            0,
            1,
            0,
            0,
        ];
        let properties = [1u32, 0, 0, 0, 0];
        let mut out = std::ptr::null();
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
            &mut out,
        );
        assert_eq!(made, S_OK);
        out
    }

    /// Three-channel typed SRVs keep their 12-byte element stride and a
    /// format-correct w through the host descriptor.
    #[test]
    fn three_channel_typed_srvs_reach_shaders_with_their_own_stride() {
        // (Typed views made raw are read by translated shaders only:
        // this test's own typed shader reads nothing through one.)
        if tarpon_shader::emit::typed_as_raw() {
            return;
        }
        if !crate::under_wine() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let (src, dst) = (buffer(4 * 12), buffer(256));
        let (src_bytes, dst_bytes) = (
            crate::resource::buffer_bytes(src).unwrap().0,
            crate::resource::buffer_bytes(dst).unwrap().0,
        );
        let data = [
            1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009,
        ];
        // SAFETY: the source buffer's 48 bytes.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), src_bytes, 48) };
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 2, 1, 0, 0, 0, 0, 0];
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        let uav_words = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        let out = crate::shadow::find(dst_bytes as u64, 256).expect("the output's host copy");
        for (format, kind, w) in [(6, "float", 0x3f80_0000), (7, "uint", 1), (8, "int", 1)] {
            let mut heap = null;
            assert_eq!(
                crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
                S_OK
            );
            let title_heap = crate::descriptor::heap(heap);
            let srv_words = [format, 1, 0x1688, 0, 0, 0, 4, 0, 0, 0];
            crate::descriptor::create_srv(null, src, &srv_words, title_heap.start);
            crate::descriptor::create_uav(null, dst, null, &uav_words, title_heap.start + 32);
            let heap_host = title_heap.host().expect("a host view heap");
            assert!(
                heap_host.made(0) && heap_host.kept(0),
                "the source view is made"
            );
            assert!(
                heap_host.made(1) && heap_host.kept(1),
                "the output view is made"
            );
            let source = format!(
                r#"Buffer<{kind}4> src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    dst.Store4(id.x * 16, asuint(src[id.x]));
}}
"#
            );
            let (root, pso) = compile_cs(
                &source,
                &[Param::Table(&[srv(0, 1)]), Param::Table(&[uav(0, 1)])],
            );
            let list = host.new_list().unwrap();
            // SAFETY: an open list and live objects of ours.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetComputeRootDescriptorTable(0, heap_host.gpu(0));
                list.list.SetComputeRootDescriptorTable(1, heap_host.gpu(1));
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(4, 1, 1);
            }
            list.close();
            crate::shadow::find(src_bytes as u64, 48)
                .expect("the source's host copy")
                .refresh(&list, src_bytes as u64, 48);
            host.execute(&[&list]);
            assert_eq!(
                out.read_host(dst_bytes as u64, 16),
                [
                    1000, 2000, 3000, w, 1003, 2003, 3003, w, 1006, 2006, 3006, w, 1009, 2009,
                    3009, w,
                ],
                "{kind} w"
            );
        }
    }

    /// A widened RGB32 SRV sees a raw UAV write made earlier in the same
    /// submission when the title issues a buffer barrier between them.
    #[test]
    fn a_widened_srv_sees_an_earlier_uav_write_in_the_same_submission() {
        if !crate::under_wine() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let (src, dst) = (buffer(48), buffer(256));
        let (src_bytes, dst_bytes) = (
            crate::resource::buffer_bytes(src).unwrap().0,
            crate::resource::buffer_bytes(dst).unwrap().0,
        );
        let initial = [
            1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009,
        ];
        // SAFETY: the source buffer's 48 bytes.
        unsafe { std::ptr::copy_nonoverlapping(initial.as_ptr().cast::<u8>(), src_bytes, 48) };

        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 5, 1, 0, 0, 0, 0, 0];
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        let mut heap = null;
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
            S_OK
        );
        let title_heap = crate::descriptor::heap(heap);
        // The raw view starts inside the second RGB32 element. Its range is
        // dword-aligned, so it shares the source shadow, while the widening
        // copy has to refresh the whole touched elements.
        let source_raw = [39, 1, 5, 0, 6, 0, 0, 0, 1, 0];
        let output_raw = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        let srv_words = [6, 1, 0x1688, 0, 0, 0, 4, 0, 0, 0];
        crate::descriptor::create_uav(null, src, null, &source_raw, title_heap.start);
        crate::descriptor::create_srv(null, src, &srv_words, title_heap.start + 32);
        crate::descriptor::create_uav(null, dst, null, &output_raw, title_heap.start + 64);
        let first_result = [39, 1, 4, 0, 4, 0, 0, 0, 1, 0];
        crate::descriptor::create_uav(null, dst, null, &first_result, title_heap.start + 128);
        let heap_host = title_heap.host().expect("a host view heap");
        assert!(
            heap_host.made(0) && heap_host.kept(0),
            "the source UAV is made"
        );
        assert!(
            heap_host.made(1) && heap_host.kept(1),
            "the widened SRV is made"
        );
        assert!(
            heap_host.made(2) && heap_host.kept(2),
            "the output UAV is made"
        );
        assert_eq!(
            heap_host.widened_buffers().len(),
            1,
            "one live widened source view"
        );

        let writer = compile_cs(
            r#"
RWByteAddressBuffer src : register(u0);
[numthreads(1, 1, 1)]
void main() { src.Store4(0, uint4(9, 8, 7, 0)); }
"#,
            &[Param::Table(&[uav(0, 1)])],
        );
        let writer_again = compile_cs(
            r#"
RWByteAddressBuffer src : register(u0);
[numthreads(1, 1, 1)]
void main() { src.Store4(0, uint4(4, 5, 6, 7)); }
"#,
            &[Param::Table(&[uav(0, 1)])],
        );
        let reader = compile_cs(
            r#"
Buffer<uint4> src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() { dst.Store4(0, asuint(src[1])); }
"#,
            &[Param::Table(&[srv(0, 1)]), Param::Table(&[uav(0, 1)])],
        );
        let source_copy = crate::shadow::find(src_bytes as u64, 48).expect("the source copy");
        source_copy.update(src_bytes as usize, 48);
        let list = host.new_list().unwrap();
        let source_view = crate::descriptor::view(title_heap.start).expect("the source UAV record");
        readable(&list, &used(ResourceType::Uav), &source_view, false);
        // SAFETY: an open list, live objects and descriptors in our heap.
        unsafe {
            list.list
                .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
            list.list.SetComputeRootSignature(&writer.0);
            list.list.SetComputeRootDescriptorTable(0, heap_host.gpu(0));
            list.list.SetPipelineState(&writer.1);
            list.list.Dispatch(1, 1, 1);
            crate::backend::HostCommands::uav_barrier(&list);
        }
        list.sync_widened();
        // The title makes another RGB32 view after the barrier. Its CPU copy
        // predates the UAV write, so its first read must also consume the
        // writes retained from earlier in this list.
        let late_srv_words = [7, 1, 0x1688, 0, 0, 0, 4, 0, 0, 0];
        crate::descriptor::create_srv(null, src, &late_srv_words, title_heap.start + 96);
        assert!(
            heap_host.made(3) && heap_host.kept(3),
            "the late SRV is made"
        );
        assert_eq!(
            heap_host.widened_buffers().len(),
            2,
            "a distinct late widened view"
        );
        let late_view =
            crate::descriptor::view(title_heap.start + 96).expect("the late SRV record");
        readable(&list, &used(ResourceType::Srv), &late_view, false);
        // SAFETY: the widening copy finished and the descriptors are live.
        unsafe {
            list.list.SetComputeRootSignature(&reader.0);
            list.list.SetComputeRootDescriptorTable(0, heap_host.gpu(3));
            list.list.SetComputeRootDescriptorTable(1, heap_host.gpu(4));
            list.list.SetPipelineState(&reader.1);
            list.list.Dispatch(1, 1, 1);
        }
        // A second write to the same range after the view is current must be
        // pending work, not deduplicated against the retained history.
        readable(&list, &used(ResourceType::Uav), &source_view, false);
        // SAFETY: an open list, live objects and descriptors in our heap.
        unsafe {
            list.list.SetComputeRootSignature(&writer_again.0);
            list.list.SetComputeRootDescriptorTable(0, heap_host.gpu(0));
            list.list.SetPipelineState(&writer_again.1);
            list.list.Dispatch(1, 1, 1);
            crate::backend::HostCommands::uav_barrier(&list);
        }
        list.sync_widened();
        // SAFETY: the second widening copy finished.
        unsafe {
            list.list.SetComputeRootSignature(&reader.0);
            list.list.SetComputeRootDescriptorTable(0, heap_host.gpu(3));
            list.list.SetComputeRootDescriptorTable(1, heap_host.gpu(2));
            list.list.SetPipelineState(&reader.1);
            list.list.Dispatch(1, 1, 1);
        }
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            source_copy.read_host(src_bytes as u64 + 20, 4),
            [4, 5, 6, 7],
            "the second raw UAV write reaches its shadow"
        );
        let out = crate::shadow::find(dst_bytes as u64, 256).expect("the output copy");
        assert_eq!(
            out.read_host(dst_bytes as u64 + 16, 4),
            [1003, 2003, 9, 1],
            "first write"
        );
        assert_eq!(
            out.read_host(dst_bytes as u64, 4),
            [1003, 2003, 4, 1],
            "second write"
        );
    }

    /// A heap-writing draw is sampled at its barrier. A widened view made
    /// after that barrier must see the heap's then-current UAV range.
    #[test]
    fn a_late_widened_view_follows_a_bindless_write() {
        late_widened_view(false, 1);
    }

    /// Same end-to-end widening path with `TARPON_CENSUS_FAST=1`'s cached UAV
    /// snapshot and multiple heap-writing draws before the barrier.
    #[test]
    fn a_late_widened_view_follows_a_bindless_write_with_fast_census() {
        late_widened_view(true, 3);
    }

    fn late_widened_view(fast_census: bool, marks: usize) {
        if !crate::under_wine() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let (src, dst) = (buffer(48), buffer(256));
        let (src_bytes, dst_bytes) = (
            crate::resource::buffer_bytes(src).unwrap().0,
            crate::resource::buffer_bytes(dst).unwrap().0,
        );
        let initial = [
            1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009,
        ];
        // SAFETY: the source buffer's 48 bytes.
        unsafe { std::ptr::copy_nonoverlapping(initial.as_ptr().cast::<u8>(), src_bytes, 48) };

        let old_raw = [39, 1, 0, 0, 12, 0, 0, 0, 1, 0];
        let new_raw = [39, 1, 3, 0, 9, 0, 0, 0, 1, 0];
        let output_raw = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        let old = View::Unordered(src as usize, 0, Some(old_raw));
        let new = View::Unordered(src as usize, 0, Some(new_raw));
        let srv_view = View::Shader(src as usize, Some([7, 1, 0x1688, 0, 0, 0, 4, 0, 0, 0]));
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 3, 1, 0, 0, 0, 0, 0];
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        let mut heap = null;
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
            S_OK
        );
        let title_heap = crate::descriptor::heap(heap);
        crate::descriptor::create_uav(null, src, null, &old_raw, title_heap.start);
        crate::descriptor::create_uav(null, dst, null, &output_raw, title_heap.start + 64);
        let heap_host = title_heap.host().expect("a host view heap");
        let viewed = std::sync::Arc::new(crate::bindless::Viewed::new(fast_census));
        viewed.set(0, Some(&old), true);
        crate::shadow::find(src_bytes as u64, 48)
            .expect("the source copy")
            .update(src_bytes as usize, 48);

        let writer = compile_cs(
            r#"
RWByteAddressBuffer src : register(u0);
[numthreads(1, 1, 1)]
void main() { src.Store4(0, uint4(9, 8, 7, 0)); }
"#,
            &[Param::Table(&[uav(0, 1)])],
        );
        let reader = compile_cs(
            r#"
Buffer<uint4> src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() { dst.Store4(0, asuint(src[1])); }
"#,
            &[Param::Table(&[srv(0, 1)]), Param::Table(&[uav(0, 1)])],
        );
        let list = host.new_list().unwrap();
        list.mark_widened_heap(&viewed);
        // SAFETY: an open list and live descriptors.
        unsafe {
            list.list
                .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
            list.list.SetComputeRootSignature(&writer.0);
            list.list.SetComputeRootDescriptorTable(0, heap_host.gpu(0));
            list.list.SetPipelineState(&writer.1);
            list.list.Dispatch(1, 1, 1);
        }
        // The title rewrites the heap slot before its barrier. Both the GPU
        // descriptor and the range sampled for widening must name the new view.
        crate::descriptor::create_uav(null, src, null, &new_raw, title_heap.start);
        viewed.set(0, Some(&new), true);
        for _ in 1..marks {
            list.mark_widened_heap(&viewed);
        }
        crate::backend::HostCommands::uav_barrier(&list);
        list.sync_widened();
        // The range must be frozen at the barrier even when no widened view
        // exists yet; the title can remove the heap slot before the first SRV.
        viewed.set(0, None, true);
        let srv_words = [7, 1, 0x1688, 0, 0, 0, 4, 0, 0, 0];
        crate::descriptor::create_srv(null, src, &srv_words, title_heap.start + 32);
        readable(&list, &used(ResourceType::Srv), &srv_view, false);
        // SAFETY: the widening copy finished and the descriptors are live.
        unsafe {
            list.list.SetComputeRootSignature(&reader.0);
            list.list.SetComputeRootDescriptorTable(0, heap_host.gpu(1));
            list.list.SetComputeRootDescriptorTable(1, heap_host.gpu(2));
            list.list.SetPipelineState(&reader.1);
            list.list.Dispatch(1, 1, 1);
        }
        list.close();
        host.execute(&[&list]);
        let source = crate::shadow::find(src_bytes as u64, 48).expect("the source copy");
        assert_eq!(source.read_host(src_bytes as u64 + 12, 4), [9, 8, 7, 0]);
        let out = crate::shadow::find(dst_bytes as u64, 256).expect("the output copy");
        assert_eq!(out.read_host(dst_bytes as u64, 4), [9, 8, 7, 1]);
    }

    /// Root UAVs declare their writes outside `readable`; they must refresh a
    /// widened SRV after a barrier just like table UAVs do.
    #[test]
    fn a_root_uav_write_reaches_a_widened_srv_in_the_same_submission() {
        if !crate::under_wine() {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let (src, dst) = (buffer(48), buffer(256));
        let (src_bytes, dst_bytes) = (
            crate::resource::buffer_bytes(src).unwrap().0,
            crate::resource::buffer_bytes(dst).unwrap().0,
        );
        let initial = [
            1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009,
        ];
        // SAFETY: the source buffer's 48 bytes.
        unsafe { std::ptr::copy_nonoverlapping(initial.as_ptr().cast::<u8>(), src_bytes, 48) };

        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 2, 1, 0, 0, 0, 0, 0];
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        let mut heap = null;
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
            S_OK
        );
        let title_heap = crate::descriptor::heap(heap);
        let srv_words = [6, 1, 0x1688, 0, 0, 0, 4, 0, 0, 0];
        let output_raw = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        crate::descriptor::create_srv(null, src, &srv_words, title_heap.start);
        crate::descriptor::create_uav(null, dst, null, &output_raw, title_heap.start + 32);
        let heap_host = title_heap.host().expect("a host view heap");
        let source_view = crate::descriptor::view(title_heap.start).expect("the source SRV");

        let writer = compile_cs(
            r#"
RWByteAddressBuffer src : register(u0);
[numthreads(1, 1, 1)]
void main() { src.Store4(0, uint4(9, 8, 7, 0)); }
"#,
            &[Param::Table(&[uav(0, 1)])],
        );
        let reader = compile_cs(
            r#"
Buffer<float4> src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() { dst.Store4(0, asuint(src[0])); }
"#,
            &[Param::Table(&[srv(0, 1)]), Param::Table(&[uav(0, 1)])],
        );
        let list = host.new_list().unwrap();
        let mut state = State::default();
        state.set_heaps(&[heap]);
        state.set_view(true, 0, src_bytes as u64);
        let (writer_slot, _) = state
            .root_view(&list, true, 0, true, None)
            .expect("a root UAV");
        // SAFETY: an open list, live objects and descriptors in our heap.
        unsafe {
            list.list
                .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
            list.list.SetComputeRootSignature(&writer.0);
            list.list
                .SetComputeRootDescriptorTable(0, heap_host.gpu(writer_slot));
            list.list.SetPipelineState(&writer.1);
            list.list.Dispatch(1, 1, 1);
            crate::backend::HostCommands::uav_barrier(&list);
        }
        list.sync_widened();
        readable(&list, &used(ResourceType::Srv), &source_view, false);
        // SAFETY: the widening copy finished and the descriptors are live.
        unsafe {
            list.list.SetComputeRootSignature(&reader.0);
            list.list.SetComputeRootDescriptorTable(0, heap_host.gpu(0));
            list.list.SetComputeRootDescriptorTable(1, heap_host.gpu(1));
            list.list.SetPipelineState(&reader.1);
            list.list.Dispatch(1, 1, 1);
        }
        list.close();
        host.execute(&[&list]);
        let out = crate::shadow::find(dst_bytes as u64, 256).expect("the output copy");
        assert_eq!(
            out.read_host(dst_bytes as u64, 4),
            [9, 8, 7, 1.0f32.to_bits()]
        );
    }

    /// Root views (`tarpon_shader::emit`, "Root SRVs and root UAVs") through
    /// our device: a raw view of the host copy holding the root address,
    /// brought up to date from there to the copy's end, so data 1.5 MiB past
    /// the root address (past the 1 MiB the old root views brought up to
    /// date) reads right; reads past the copy's end read 0 (a host root
    /// descriptor read whatever lay there). Two root addresses in one copy
    /// share its view.
    #[test]
    fn root_views_reach_their_copy_and_read_zeros_past_it() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let _one = crate::memory::tests::gpu_test_lock();
        const MIB: u64 = 1 << 20;
        let (src, dst) = (buffer(4 * MIB), buffer(256));
        let (src_bytes, _) = crate::resource::buffer_bytes(src).unwrap();
        let (dst_bytes, _) = crate::resource::buffer_bytes(dst).unwrap();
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
            S_OK
        );
        let title_heap = crate::descriptor::heap(heap);
        let uav: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        crate::descriptor::create_uav(null, dst, null, &uav, title_heap.start + 32);
        let heap_host = title_heap.host().expect("a host view heap");
        let (root, pso) = compile();
        let list = host.new_list().unwrap();
        let out = crate::shadow::find(dst_bytes as u64, 256).expect("the output's host copy");
        let src = src_bytes as u64;
        let source = crate::shadow::find(src, 4 * MIB).expect("the input's host copy");
        let sentinel = src + 4 * MIB - 0x400;
        source.write_host(sentinel, &[0x5a; 4]);
        let cases = [
            // Data 1.5 MiB past the root address.
            (
                src + 0x100,
                0x18_0000u32,
                (0..16).map(|k| 0x5000 + k).collect::<Vec<u32>>(),
            ),
            // The copy's last 256 bytes: four lanes inside, the rest past it.
            (
                src + 4 * MIB - 256,
                0,
                (0..16)
                    .map(|k| if k < 4 { 0x7000 + k } else { 0 })
                    .collect(),
            ),
        ];
        for (round, (address, offset, want)) in cases.into_iter().enumerate() {
            if round > 0 {
                list.reset();
            }
            // The title writes after recording, before submitting.
            let mut state = State::default();
            state.set_heaps(&[heap]);
            state.set_view(true, 0, address);
            let read_end = (round == 0).then_some(offset + 15 * 64 + 4);
            let (index, at) = state
                .root_view(&list, true, 0, false, read_end)
                .expect("a root view");
            assert_eq!(
                u64::from(at),
                address - src,
                "the root address's offset in the copy"
            );
            state.set_view(true, 1, address - 0x40);
            let other = state
                .root_view(&list, true, 1, false, Some(4))
                .expect("a root view");
            assert_eq!(other, (index, at - 0x40), "one view per copy");
            let constants = [at, offset];
            // SAFETY: an open list, live objects of ours.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list
                    .SetComputeRootDescriptorTable(0, heap_host.gpu(index));
                list.list.SetComputeRootDescriptorTable(1, heap_host.gpu(1));
                list.list
                    .SetComputeRoot32BitConstants(2, 2, constants.as_ptr().cast(), 0);
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            for k in 0..16u64 {
                let at = address + u64::from(offset) + 64 * k;
                if at + 4 <= src + 4 * MIB {
                    let value = if round == 0 {
                        0x5000 + k as u32
                    } else {
                        0x7000 + k as u32
                    };
                    // SAFETY: inside the title buffer.
                    unsafe { (at as *mut u32).write(value) };
                }
            }
            host.execute(&[&list]);
            assert_eq!(out.read_host(dst_bytes as u64, 16), want, "round {round}");
            assert_eq!(
                source.read_host(sentinel, 1),
                [0x5a5a_5a5a],
                "bytes outside the refresh"
            );
        }

        // Rebind the same slots to a null SRV, then to a null UAV. The
        // previous round left nonzero words in the destination.
        for null_uav in [false, true] {
            list.reset();
            let mut state = State::default();
            state.set_heaps(&[heap]);
            assert!(
                state.root_view(&list, true, 0, false, None).is_none(),
                "unset root"
            );
            state.set_view(true, 0, if null_uav { src + 0x18_0100 } else { 0 });
            state.set_view(true, 1, if null_uav { 0 } else { dst_bytes as u64 });
            let (input, at) = state.root_view(&list, true, 0, false, None).unwrap();
            let (output, out_at) = state.root_view(&list, true, 1, true, None).unwrap();
            assert_ne!(input, output);
            assert_eq!(
                state.root_slots.len(),
                1,
                "only the real buffer needs a dynamic view"
            );
            assert_eq!(out_at, 0);
            if !null_uav {
                assert_eq!(at, 0);
            }
            let constants = [at, 0];
            // SAFETY: all descriptors are in the bound heap and held through execution.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list
                    .SetComputeRootDescriptorTable(0, heap_host.gpu(input));
                list.list
                    .SetComputeRootDescriptorTable(1, heap_host.gpu(output));
                list.list
                    .SetComputeRoot32BitConstants(2, 2, constants.as_ptr().cast(), 0);
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
            assert_eq!(out.read_host(dst_bytes as u64, 16), [0; 16]);
        }
    }

    /// Title memory of `bytes` (64 KiB aligned) for textures at an address.
    fn title_memory(bytes: usize) -> u64 {
        let layout = std::alloc::Layout::from_size_align(bytes, 1 << 16).unwrap();
        // SAFETY: a non-zero size; leaked, as title memory outlives a test.
        unsafe { std::alloc::alloc_zeroed(layout) as u64 }
    }

    /// A 2D resource description as words: size, format, layout, flags.
    fn texture_words(width: u32, height: u32, format: u32, layout: u32, flags: u32) -> [u32; 14] {
        [
            3,
            0,
            0,
            0,
            width,
            0,
            height,
            1 | 1 << 16,
            format,
            1,
            0,
            layout,
            flags,
            0,
        ]
    }

    /// A title texture (resource object) at `address`.
    fn texture_at_address(address: u64, words: &[u32; 14]) -> This {
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out = std::ptr::null();
        let made = crate::resource::create_at_address(
            std::ptr::null(),
            address,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(made, S_OK);
        out
    }

    /// A placed shader view (device 0x230) of a 2D texture at `address`.
    fn placed_view(address: u64, words: [u32; 14]) -> View {
        let mut desc = [0u32; 16];
        desc[..6].copy_from_slice(&[words[8], 4, 0x1688, 0, 0, 1]);
        (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
        View::Placed(false, words, desc)
    }

    fn used(kind: ResourceType) -> UsedResource {
        UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Rewrite {
        Mirrored,
        Copied,
        DuringSubmission,
    }

    /// A table slot rewritten after its draw is recorded must refresh the
    /// buffer its host descriptor names at submission, not the old one.
    #[test]
    fn a_table_slot_rewritten_before_submission_refreshes_its_new_view() {
        for mode in [
            Rewrite::Mirrored,
            Rewrite::Copied,
            Rewrite::DuringSubmission,
        ] {
            check_table_slot_rewrite(mode, false);
        }
    }

    /// The same of a table made afresh because its constants are known as
    /// rewritten under a pass (`crate::rewritten`): its slots are made when
    /// the pass is recorded, and made again at submission from the records
    /// the title has there by then, as a table in place shows them.
    #[test]
    fn a_table_made_afresh_for_a_snapshot_follows_a_slot_rewritten_before_submission() {
        for mode in [
            Rewrite::Mirrored,
            Rewrite::Copied,
            Rewrite::DuringSubmission,
        ] {
            check_table_slot_rewrite(mode, true);
        }
    }

    /// `Copied` leaves the host mirror to the submission's heap sync;
    /// `DuringSubmission` rewrites after that sync, before deferred work.
    /// `known`: the constants the slot names first are known as rewritten
    /// under a pass, so the table is made afresh (unless snapshots are off).
    fn check_table_slot_rewrite(mode: Rewrite, known: bool) {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let known = known && crate::rewritten::enabled();
        let (a, b, out) = (buffer(256), buffer(256), buffer(256));
        let (a_bytes, _) = crate::resource::buffer_bytes(a).unwrap();
        let (b_bytes, _) = crate::resource::buffer_bytes(b).unwrap();
        let (out_bytes, _) = crate::resource::buffer_bytes(out).unwrap();
        let memory = (mode == Rewrite::Copied).then(|| crate::watch::tests::pool(1));
        #[repr(C)]
        struct Extended {
            desc: [u32; 4],
            address: u64,
            size: u64,
        }
        let extended = Extended {
            desc: [0, 4, 1, 0],
            address: memory.map_or(0, |memory| memory as u64),
            size: memory.map_or(0, |_| 4 * 32),
        };
        let mut heap = std::ptr::null();
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        assert_eq!(
            crate::descriptor::create_heap(
                std::ptr::null(),
                std::ptr::from_ref(&extended.desc).cast(),
                &iid,
                &mut heap,
            ),
            S_OK
        );
        let title_heap = crate::descriptor::heap(heap);
        if let Some(memory) = memory {
            assert_eq!(
                title_heap.start, memory as u64,
                "the placed heap starts at its memory"
            );
        }
        let host_heap = title_heap
            .host()
            .unwrap_or_else(|| panic!("a host view heap ({mode:?})"));
        let (a_bytes, b_bytes, out_bytes) = (a_bytes as u64, b_bytes as u64, out_bytes as u64);
        let out_copy = crate::shadow::find(out_bytes, 256).expect("the output's host copy");
        let raw: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        crate::descriptor::create_cbv(
            std::ptr::null(),
            &[a_bytes as u32, (a_bytes >> 32) as u32, 256, 0],
            title_heap.start,
        );
        crate::descriptor::create_uav(
            std::ptr::null(),
            out,
            std::ptr::null(),
            &raw,
            title_heap.start + 32,
        );
        let (root, pso) = compile();
        let b_desc = [b_bytes as u32, (b_bytes >> 32) as u32, 256, 0];
        let list = host.new_list().unwrap();
        if mode == Rewrite::DuringSubmission {
            let handle = title_heap.start;
            list.defer_host(move || {
                crate::descriptor::create_cbv(std::ptr::null(), &b_desc, handle)
            });
        }
        if known {
            // A pass reads the constants at `a` and a title copy of its
            // submission then rewrites them.
            let seen = host.new_list().unwrap();
            let mut state = State::default();
            state.set_heaps(&[heap]);
            state.set_table(true, 0, title_heap.start);
            assert!(
                state
                    .tables(
                        &seen,
                        &[used(ResourceType::Cbv)],
                        &[false],
                        false,
                        &[],
                        true,
                        false
                    )
                    .is_empty()
            );
            let zeros = [0u8; 256];
            seen.defer_copy(a_bytes as *mut u8, zeros.as_ptr(), 256);
            seen.close();
            host.execute(&[&seen]);
            assert!(crate::rewritten::known(a_bytes, 256), "known ({mode:?})");
        }
        let mut state = State::default();
        state.set_heaps(&[heap]);
        state.set_table(true, 0, title_heap.start);
        let kind = if known {
            ResourceType::Cbv
        } else {
            ResourceType::Srv
        };
        let made = state.tables(&list, &[used(kind)], &[false], false, &[], true, false);
        assert_eq!(
            made.is_empty(),
            !known,
            "in place unless its constants are known ({mode:?})"
        );
        // The heap slot the shader's table of constants is at.
        let table = made.first().map_or(0, |&(_, offset)| offset / 32);

        // The title replaces the record after recording, before submission.
        if mode == Rewrite::Copied {
            let mut record = [0u32; 8];
            let at = record.as_mut_ptr() as u64;
            crate::descriptor::create_cbv(std::ptr::null(), &b_desc, at);
            // SAFETY: one 32-byte record in each of our allocations.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    record.as_ptr().cast::<u8>(),
                    title_heap.start as *mut u8,
                    32,
                )
            };
        } else if mode == Rewrite::Mirrored {
            crate::descriptor::create_cbv(std::ptr::null(), &b_desc, title_heap.start);
        }
        // SAFETY: inside the title buffers.
        unsafe {
            (a_bytes as *mut u32).write(0x1111_1111);
            (b_bytes as *mut u32).write(0x2222_2222);
        }
        // SAFETY: an open list and live objects of ours.
        unsafe {
            list.list
                .SetDescriptorHeaps(&[Some(host_heap.heap.clone())]);
            list.list.SetComputeRootSignature(&root);
            list.list
                .SetComputeRootDescriptorTable(0, host_heap.gpu(table));
            list.list.SetComputeRootDescriptorTable(1, host_heap.gpu(1));
            list.list
                .SetComputeRoot32BitConstants(2, 2, [0u32; 2].as_ptr().cast(), 0);
            list.list.SetPipelineState(&pso);
            list.list.Dispatch(1, 1, 1);
        }
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            out_copy.read_host(out_bytes, 1),
            [0x2222_2222],
            "the new descriptor's data ({mode:?}, known {known})"
        );
        assert_eq!(
            crate::object::slot::<extern "system" fn(This) -> u32>(heap, 0x10)(heap),
            0
        );
        if let Some(memory) = memory {
            crate::watch::tests::free(memory);
        }
    }

    /// A table slot the title wrote once (as it writes its materials' tables
    /// at load) keeps its view, a constant buffer view or a placed view,
    /// however many views without a resource object the title makes after it
    /// (the world makes ~5,000 more a second). A view table that freed the
    /// oldest of them past a cap left such a slot null: shaders read zeros
    /// and the world drew black once the cap was reached (#414, ~284 s in).
    /// #414's cap failed this with `TARPON_OWNERLESS_VIEWS=64`.
    #[test]
    fn a_slot_written_once_keeps_its_view_past_newer_ownerless_views() {
        slot_keeps_its_view_past(4096, 0x7ff0_0000_0000);
    }

    /// The same past #414's default cap (2^20), which it failed.
    #[test]
    #[ignore = "makes 2^20 views (~10 s under Wine, ~300 MB kept for the run): run by name"]
    fn a_slot_written_once_keeps_its_view_past_two_to_the_twenty_ownerless_views() {
        slot_keeps_its_view_past((1 << 20) + 64, 0x7e00_0000_0000);
    }

    /// Writes a constant buffer view and a placed buffer view of the same
    /// title buffer once, each into a table of its own, reads both through
    /// a dispatch, makes `newer` constant buffer views of other memory from
    /// address `base` on, and reads both again.
    fn slot_keeps_its_view_past(newer: u64, base: u64) {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let (a, out) = (buffer(256), buffer(256));
        let (a_bytes, _) = crate::resource::buffer_bytes(a).unwrap();
        let (out_bytes, _) = crate::resource::buffer_bytes(out).unwrap();
        let (a_bytes, out_bytes) = (a_bytes as u64, out_bytes as u64);
        let out_copy = crate::shadow::find(out_bytes, 256).expect("the output's host copy");
        let raw: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        // A raw shader view of `a` placed by address: R32_TYPELESS, buffer,
        // the default mapping, 64 elements, raw; then the address.
        let mut placed = [0u32; 16];
        placed[..10].copy_from_slice(&[39, 1, 0x1688, 0, 0, 0, 64, 0, 1, 0]);
        (placed[10], placed[11]) = (a_bytes as u32, (a_bytes >> 32) as u32);
        let buffer_desc: [u32; 14] = [1, 0, 0, 0, 256, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let (root, pso) = compile();
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        // A shader-visible view heap of 4 slots (no memory of its own) for
        // each view: the view in slot 0, the output in slot 1.
        let heaps = [false, true].map(|placed_view| {
            let heap_desc: [u32; 8] = [0, 4, 1, 0, 0, 0, 0, 0];
            let mut heap = null;
            assert_eq!(
                crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut heap),
                S_OK
            );
            let start = crate::descriptor::heap(heap).start;
            if placed_view {
                crate::descriptor::create_placed_srv(null, &buffer_desc, &placed, start);
            } else {
                let desc = [a_bytes as u32, (a_bytes >> 32) as u32, 256, 0];
                crate::descriptor::create_cbv(null, &desc, start);
            }
            crate::descriptor::create_uav(null, out, null, &raw, start + 32);
            heap
        });
        let read = |heap: This, value: u32| {
            let title_heap = crate::descriptor::heap(heap);
            let host_heap = title_heap.host().expect("a host view heap");
            // SAFETY: inside the title buffer.
            unsafe { (a_bytes as *mut u32).write(value) };
            let list = host.new_list().unwrap();
            let mut state = State::default();
            state.set_heaps(&[heap]);
            state.set_table(true, 0, title_heap.start);
            assert!(
                state
                    .tables(
                        &list,
                        &[used(ResourceType::Srv)],
                        &[],
                        true,
                        &[],
                        true,
                        false
                    )
                    .is_empty(),
                "an in-place table"
            );
            // SAFETY: an open list and live objects of ours.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(host_heap.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list.SetComputeRootDescriptorTable(0, host_heap.gpu(0));
                list.list.SetComputeRootDescriptorTable(1, host_heap.gpu(1));
                list.list
                    .SetComputeRoot32BitConstants(2, 2, [0u32; 2].as_ptr().cast(), 0);
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
            out_copy.read_host(out_bytes, 1)[0]
        };
        // The constant buffer view's table, then the placed view's.
        let before = heaps.map(|heap| read(heap, 0x1111_1111));
        assert_eq!(before, [0x1111_1111; 2], "before");
        // Views of other memory, written elsewhere.
        let mut record = [0u32; 8];
        for k in 0..newer {
            let address = base + 256 * k;
            let desc = [address as u32, (address >> 32) as u32, 256, 0];
            crate::descriptor::create_cbv(null, &desc, record.as_mut_ptr() as u64);
        }
        let after = heaps.map(|heap| read(heap, 0x2222_2222));
        assert_eq!(after, [0x2222_2222; 2], "after {newer} newer views");
        for heap in heaps {
            assert_eq!(
                crate::object::slot::<extern "system" fn(This) -> u32>(heap, 0x10)(heap),
                0
            );
        }
    }

    /// Copies the eight dwords of the constants in the table at `t0` into
    /// the buffer in the table at `u0`.
    const CONSTANTS_OUT: &str = r#"
ByteAddressBuffer constants : register(t0);
RWByteAddressBuffer target : register(u0);
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    target.Store(id.x * 4, constants.Load(id.x * 4));
}
"#;

    /// A title keeps one constant buffer and copies new values into it
    /// between the passes of a list: each pass must read what the buffer
    /// held where the title recorded it. The list's copies all run on the
    /// CPU before the GPU runs its first pass, so a pass reading the
    /// buffer's host copy gets what the last copy left; from the submission
    /// after the one that shows this, its table is made afresh and reads a
    /// snapshot (`crate::rewritten`). Switched off, it reads the last copy's
    /// values in every submission.
    ///
    /// Once with the constants in a buffer with a host copy, and under
    /// Rosetta once in title memory a host buffer shares its pages with
    /// (`crate::alias`), where a copy reaches the GPU's bytes as it runs.
    #[test]
    fn a_pass_reads_its_constants_as_they_were_before_a_later_copy_of_its_submission() {
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        let copied = crate::resource::buffer_bytes(buffer(256)).unwrap().0 as u64;
        check_constants_rewritten_under_a_pass(copied);
        if crate::watch::rosetta() {
            let page = crate::watch::tests::pool(1);
            if crate::alias::alias_region(page, crate::watch::PAGE, false) {
                // 16-byte aligned as the console asks, not the host's 256.
                check_constants_rewritten_under_a_pass(page as u64 + 0xcd0);
                crate::alias::unalias_region(page);
            } else {
                eprintln!("skipped: no title memory on a host buffer's pages here");
            }
            crate::watch::tests::free(page);
        }
    }

    fn check_constants_rewritten_under_a_pass(constants: u64) {
        let host = crate::host::host().unwrap();
        let on = crate::rewritten::enabled();
        let targets = [buffer(256), buffer(256), buffer(256)];
        let [first, second, third] =
            targets.map(|b| crate::resource::buffer_bytes(b).unwrap().0 as u64);
        let (heap, title_heap, heap_host) = view_heap(8);
        let null = std::ptr::null();
        crate::descriptor::create_cbv(
            null,
            &[constants as u32, (constants >> 32) as u32, 32, 0],
            title_heap.start,
        );
        let raw: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        for (slot, target) in targets.iter().enumerate() {
            let handle = title_heap.start + 32 * (slot as u64 + 1);
            crate::descriptor::create_uav(null, *target, null, &raw, handle);
        }
        let out = |at: u64| {
            let copy = crate::shadow::find(at, 256).expect("a target's host copy");
            copy.read_host(at, 8)
        };
        let (root, pso) = compile_cs(
            CONSTANTS_OUT,
            &[Param::Table(&[srv(0, 1)]), Param::Table(&[uav(0, 1)])],
        );
        let entry = used(ResourceType::Cbv);
        // Records a pass writing the constants into the target at `slot`;
        // returns the heap slot its table of constants is at.
        let pass = |list: &HostList, state: &mut State, slot: u32| {
            let made = state.tables(
                list,
                std::slice::from_ref(&entry),
                &[],
                true,
                &[],
                true,
                false,
            );
            let table = made.first().map_or(0, |&(_, offset)| offset / 32);
            // SAFETY: an open list and live objects of ours.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list
                    .SetComputeRootDescriptorTable(0, heap_host.gpu(table));
                list.list
                    .SetComputeRootDescriptorTable(1, heap_host.gpu(slot));
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(1, 1, 1);
            }
            table
        };
        let values = |tag: u32| -> [u32; 8] { std::array::from_fn(|k| tag << 8 | k as u32) };
        let copy = |list: &HostList, from: &[u32; 8]| {
            list.defer_copy(constants as *mut u8, from.as_ptr().cast(), 32);
        };
        let list = host.new_list().unwrap();
        // The title's frame, recorded and submitted three times: full-size
        // constants, a pass, half-size constants, two passes.
        for frame in 0..3u32 {
            if frame > 0 {
                list.reset();
            }
            let (full, half) = (values(0x10 + frame), values(0x20 + frame));
            let mut state = State::default();
            state.set_heaps(&[heap]);
            state.set_table(true, 0, title_heap.start);
            copy(&list, &full);
            let a = pass(&list, &mut state, 1);
            copy(&list, &half);
            let b = pass(&list, &mut state, 2);
            let c = pass(&list, &mut state, 3);
            list.close();
            host.execute(&[&list]);
            assert_eq!(out(second), half, "after the last copy (frame {frame})");
            assert_eq!(out(third), half, "after the last copy (frame {frame})");
            if frame == 0 || !on {
                // The submission that shows the range, and every one with
                // snapshots off: tables in place, the last copy's values.
                assert_eq!([a, b, c], [0; 3], "tables in place (frame {frame})");
                assert_eq!(out(first), half, "the last copy's values (frame {frame})");
                assert_eq!(
                    crate::rewritten::known(constants, 32),
                    on,
                    "seen unless off"
                );
                continue;
            }
            assert_eq!(
                out(first),
                full,
                "what the buffer held at the first pass (frame {frame})"
            );
            assert!(
                a != 0 && b != 0 && a != b,
                "a table of its own on each side of the copy"
            );
            assert_eq!(b, c, "one snapshot between two copies");
        }
        // A pass before the first copy of its submission reads what the
        // last submission left.
        list.reset();
        let (left, new) = (values(0x22), values(0x30));
        let mut state = State::default();
        state.set_heaps(&[heap]);
        state.set_table(true, 0, title_heap.start);
        pass(&list, &mut state, 1);
        copy(&list, &new);
        pass(&list, &mut state, 2);
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            out(first),
            if on { left } else { new },
            "before the submission's first copy"
        );
        assert_eq!(out(second), new);
        // SAFETY: the constants' own bytes.
        let title = unsafe { (constants as *const [u32; 8]).read() };
        assert_eq!(title, new, "title memory has the last copy");
    }

    /// With the memo of table entries on (`TARPON_TABLE_MEMO=1`, #462) a
    /// list skips an entry it has prepared since its last title copy.
    /// Whether a table's constants read a snapshot is asked for every pass,
    /// before any entry is looked up: an entry remembered while its table
    /// was read in place does not keep the table in place once the
    /// constants are known as rewritten under a pass. A title copy ends the
    /// list's snapshots and what it remembered together, so the pass after
    /// it gets a snapshot of its own.
    #[test]
    fn a_remembered_table_entry_does_not_stand_for_a_snapshot() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        if !crate::rewritten::enabled() {
            return; // no table is made afresh for a snapshot
        }
        let _memo = TableMemoGuard::set(1);
        flush_memo_local();
        let hits = || local_memo_counts()[1];
        let constants = bytes_of(buffer(256));
        let targets = [buffer(256), buffer(256), buffer(256), buffer(256)];
        let [first, second, third, fourth] = targets.map(bytes_of);
        let (heap, title_heap, heap_host) = view_heap(8);
        let null = std::ptr::null();
        let cbv = |at: u64| [at as u32, (at >> 32) as u32, 32, 0];
        crate::descriptor::create_cbv(null, &cbv(constants), title_heap.start);
        let raw: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        for (slot, target) in targets.iter().enumerate() {
            let handle = title_heap.start + 32 * (slot as u64 + 1);
            crate::descriptor::create_uav(null, *target, null, &raw, handle);
        }
        let (root, pso) = compile_cs(
            CONSTANTS_OUT,
            &[Param::Table(&[srv(0, 1)]), Param::Table(&[uav(0, 1)])],
        );
        let entry = used(ResourceType::Cbv);
        // The writes unknown, so that every entry goes through the memo.
        let tables = |list: &HostList, state: &mut State| {
            state.tables(
                list,
                std::slice::from_ref(&entry),
                &[],
                true,
                &[],
                true,
                false,
            )
        };
        // Records a pass writing the constants into the target at `slot`;
        // returns the heap slot its table of constants is at.
        let pass = |list: &HostList, state: &mut State, slot: u32| {
            let table = tables(list, state)
                .first()
                .map_or(0, |&(_, offset)| offset / 32);
            // SAFETY: an open list and live objects of ours.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
                list.list.SetComputeRootSignature(&root);
                list.list
                    .SetComputeRootDescriptorTable(0, heap_host.gpu(table));
                list.list
                    .SetComputeRootDescriptorTable(1, heap_host.gpu(slot));
                list.list.SetPipelineState(&pso);
                list.list.Dispatch(1, 1, 1);
            }
            table
        };
        let state_at = |table: u64| {
            let mut state = State::default();
            state.set_heaps(&[heap]);
            state.set_table(true, 0, table);
            state
        };
        let (old, new) = (tagged(0xd0), tagged(0xd1));
        // SAFETY: the constants' own bytes.
        unsafe { (constants as *mut [u32; 8]).write(old) };
        let list = host.new_list().unwrap();
        let mut state = state_at(title_heap.start);
        // Two passes in place: the second finds its entry remembered.
        let a = pass(&list, &mut state, 1);
        let before = hits();
        let b = pass(&list, &mut state, 2);
        assert_eq!([a, b], [0, 0], "in place: nothing is known yet");
        assert_eq!(hits(), before + 1, "the second pass's entry was remembered");
        // Another submission shows the range meanwhile: a pass reads the
        // constants and a copy of its submission rewrites them (with the
        // bytes they hold).
        let seen = host.new_list().unwrap();
        assert!(tables(&seen, &mut state_at(title_heap.start)).is_empty());
        seen.defer_copy(constants as *mut u8, old.as_ptr().cast(), 32);
        seen.close();
        host.execute(&[&seen]);
        assert!(crate::rewritten::known(constants, 32), "known from here on");
        // The list has copied nothing since, so its entry is remembered
        // still: the next pass gets its snapshot all the same.
        let c = pass(&list, &mut state, 3);
        assert_ne!(c, 0, "a table of its own past the remembered entry");
        // A copy, then a pass: another snapshot, in another table.
        list.defer_copy(constants as *mut u8, new.as_ptr().cast(), 32);
        let d = pass(&list, &mut state, 4);
        assert!(d != 0 && d != c, "another table after the copy");
        // Something of the list reads the buffer's host copy after the copy,
        // as a pass in place would: it holds the copy's bytes when the GPU
        // runs the list.
        let copy = crate::shadow::find(constants, 32).expect("the constants' host copy");
        assert!(
            copy.refresh(&list, constants, 32),
            "asked again after the copy"
        );
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            host_dwords(third),
            old,
            "the constants as they were at the third pass"
        );
        assert_eq!(host_dwords(fourth), new, "and after the copy");
        // Recorded in place before the range was known: the copy reaches them.
        assert_eq!(host_dwords(first), new);
        assert_eq!(host_dwords(second), new);

        // The memo's verify mode runs the whole path again on a hit and
        // counts what that changed: constants read in place a second time
        // leave no step behind (their read is noted once per refresh asked).
        let _verify = TableMemoGuard::set(2);
        flush_memo_local();
        let plain = bytes_of(buffer(256));
        let handle = title_heap.start + 32 * 5;
        crate::descriptor::create_cbv(null, &cbv(plain), handle);
        let list = host.new_list().unwrap();
        let mut state = state_at(handle);
        assert!(tables(&list, &mut state).is_empty() && tables(&list, &mut state).is_empty());
        let counts = local_memo_counts();
        assert_eq!(
            (counts[1], counts[2], counts[3], counts[4]),
            (1, 0, 0, 0),
            "one hit, and nothing it changed"
        );
        list.close();
    }

    /// Passes that copy the constants their table names into the buffer the
    /// same table names after them (`CONSTANTS_OUT`), which `State::tables`
    /// so declares as written by the pass's shader.
    struct ConstantPasses {
        heap: This,
        title: &'static crate::descriptor::Heap,
        host_heap: &'static crate::descriptor::host::HostHeap,
        root: ID3D12RootSignature,
        pso: ID3D12PipelineState,
        entries: [UsedResource; 2],
    }

    impl ConstantPasses {
        /// With room for `tables` tables of two slots.
        fn new(tables: u32) -> Self {
            let (heap, title, host_heap) = view_heap(2 * tables);
            let (root, pso) = compile_cs(CONSTANTS_OUT, &[Param::Table(&[srv(0, 1), uav(0, 1)])]);
            let target = UsedResource {
                table_offset_dwords: 8,
                ..used(ResourceType::Uav)
            };
            ConstantPasses {
                heap,
                title,
                host_heap,
                root,
                pso,
                entries: [used(ResourceType::Cbv), target],
            }
        }

        /// Table `t`: 32 bytes of constants at `constants`, and `target`.
        fn table(&self, t: u32, constants: u64, target: This) {
            let null = std::ptr::null();
            let at = self.title.start + 64 * u64::from(t);
            crate::descriptor::create_cbv(
                null,
                &[constants as u32, (constants >> 32) as u32, 32, 0],
                at,
            );
            let raw: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
            crate::descriptor::create_uav(null, target, null, &raw, at + 32);
        }

        fn state(&self) -> State {
            let mut state = State::default();
            state.set_heaps(&[self.heap]);
            state
        }

        /// Records a pass through table `t`; whether its table was made
        /// afresh.
        fn pass(&self, list: &HostList, state: &mut State, t: u32) -> bool {
            state.set_table(true, 0, self.title.start + 64 * u64::from(t));
            let made = state.tables(list, &self.entries, &[], true, &[], true, false);
            let table = made.first().map_or(2 * t, |&(_, offset)| offset / 32);
            // SAFETY: an open list and live objects of ours.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(self.host_heap.heap.clone())]);
                list.list.SetComputeRootSignature(&self.root);
                list.list
                    .SetComputeRootDescriptorTable(0, self.host_heap.gpu(table));
                list.list.SetPipelineState(&self.pso);
                list.list.Dispatch(1, 1, 1);
                // What the pass wrote is there for the next one.
                crate::backend::HostCommands::uav_barrier(list);
            }
            !made.is_empty()
        }
    }

    /// A title buffer's address, and eight dwords tagged `tag`.
    fn bytes_of(buffer: This) -> u64 {
        crate::resource::buffer_bytes(buffer).unwrap().0 as u64
    }

    fn tagged(tag: u32) -> [u32; 8] {
        std::array::from_fn(|k| tag << 8 | k as u32)
    }

    fn host_dwords(at: u64) -> Vec<u32> {
        crate::shadow::find(at, 256)
            .expect("a host copy")
            .read_host(at, 8)
    }

    /// A table made afresh for a snapshot of its constants follows every
    /// slot the title rewrites after the pass was recorded, as a table in
    /// place does: here the buffer the pass writes into. The constants'
    /// own slot was not rewritten and keeps its snapshot.
    #[test]
    fn a_table_made_afresh_for_a_snapshot_follows_its_other_slots_too() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        if !crate::rewritten::enabled() {
            return; // no table is made afresh for a snapshot
        }
        let p = ConstantPasses::new(2);
        let x = bytes_of(buffer(256));
        let outs = [buffer(256), buffer(256), buffer(256)];
        let [first, _, late] = outs.map(bytes_of);
        p.table(0, x, outs[0]);
        p.table(1, x, outs[1]);
        let list = host.new_list().unwrap();
        let values = [0x30, 0x31].map(|tag| (tagged(tag), tagged(tag + 0x10)));
        // The fault's shape twice: from the second on the passes read
        // snapshots through tables made afresh.
        for (frame, (full, half)) in values.iter().enumerate() {
            if frame > 0 {
                list.reset();
            }
            let mut state = p.state();
            list.defer_copy(x as *mut u8, full.as_ptr().cast(), 32);
            let fresh = p.pass(&list, &mut state, 0);
            list.defer_copy(x as *mut u8, half.as_ptr().cast(), 32);
            p.pass(&list, &mut state, 1);
            assert_eq!(fresh, frame > 0, "a snapshot from the second on");
            if fresh {
                // The first pass was recorded with `outs[0]` in this slot.
                let raw: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
                crate::descriptor::create_uav(
                    std::ptr::null(),
                    outs[2],
                    std::ptr::null(),
                    &raw,
                    p.title.start + 32,
                );
            }
            list.close();
            host.execute(&[&list]);
        }
        assert_eq!(
            host_dwords(late),
            values[1].0,
            "written where the slot points at submission, from the snapshot"
        );
        assert_eq!(
            host_dwords(first),
            values[0].1,
            "not where it pointed when the pass was recorded"
        );
    }

    /// The frame-rate report counts what the snapshots cost beside their
    /// bytes (`crate::rewritten::take`): the tables made afresh for them,
    /// the host views made in their slots, when the passes are recorded and
    /// again at submission where the title rewrote a slot, and the bytes of
    /// the title's records read for them at submission. A list makes one
    /// table for all its passes through a title table that read the same
    /// snapshot (`crate::fresh`): four passes here, two title tables of two
    /// slots each, two tables.
    #[test]
    fn the_tables_made_afresh_for_snapshots_are_counted_with_their_views_and_records() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        if !crate::rewritten::enabled() {
            return; // no table is made afresh for a snapshot
        }
        let p = ConstantPasses::new(2);
        let x = bytes_of(buffer(256));
        let outs = [buffer(256), buffer(256), buffer(256)];
        p.table(0, x, outs[0]);
        p.table(1, x, outs[1]);
        let list = host.new_list().unwrap();
        let (full, half) = (tagged(0x60), tagged(0x61));
        let mut made = Vec::new();
        for frame in 0..2 {
            if frame > 0 {
                list.reset();
            }
            crate::rewritten::thread_table_counts();
            let mut state = p.state();
            list.defer_copy(x as *mut u8, full.as_ptr().cast(), 32);
            let fresh = [p.pass(&list, &mut state, 0), p.pass(&list, &mut state, 0)];
            list.defer_copy(x as *mut u8, half.as_ptr().cast(), 32);
            p.pass(&list, &mut state, 1);
            p.pass(&list, &mut state, 1);
            assert_eq!(fresh, [frame > 0; 2], "a snapshot from the second on");
            if frame > 0 {
                // A slot of the first table, after its passes were recorded.
                let raw: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
                crate::descriptor::create_uav(
                    std::ptr::null(),
                    outs[2],
                    std::ptr::null(),
                    &raw,
                    p.title.start + 32,
                );
            }
            list.close();
            host.execute(&[&list]);
            made.push(crate::rewritten::thread_table_counts());
        }
        assert_eq!(made[0], [0; 3], "in place before the constants are known");
        assert_eq!(
            made[1],
            [2, 2 * 2 + 1, 2 * 2 * 32],
            "two tables of two slots, one slot made again, their records read once each"
        );
    }

    /// Constants a shader wrote earlier in the submission are on the GPU
    /// only by the time their pass runs: a snapshot taken on the CPU before
    /// the submission runs holds what the last submission left. A pass of
    /// a list that declared such a write before it reads the constants in
    /// place, whatever title copies do to them later in the submission, and
    /// those copies make nothing known (`crate::rewritten`).
    #[test]
    fn a_pass_reads_constants_a_shader_wrote_before_it_in_place() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let p = ConstantPasses::new(2);
        let (source_buffer, x_buffer, out_buffer) = (buffer(256), buffer(256), buffer(256));
        let (source, x, out) = (
            bytes_of(source_buffer),
            bytes_of(x_buffer),
            bytes_of(out_buffer),
        );
        // Table 0: the writer (constants at `source`, into X). Table 1: the
        // reader (constants at X, into `out`).
        p.table(0, source, x_buffer);
        p.table(1, x, out_buffer);
        let list = host.new_list().unwrap();
        for frame in 0..4u32 {
            if frame > 0 {
                list.reset();
            }
            let (written, copied) = (tagged(0x40 + frame), tagged(0x50 + frame));
            let mut state = p.state();
            list.defer_copy(source as *mut u8, written.as_ptr().cast(), 32);
            p.pass(&list, &mut state, 0);
            let fresh = p.pass(&list, &mut state, 1);
            // The title rewrites X after the pass that read it.
            list.defer_copy(x as *mut u8, copied.as_ptr().cast(), 32);
            list.close();
            host.execute(&[&list]);
            assert_eq!(
                host_dwords(out),
                written,
                "what the shader wrote before the pass (frame {frame})"
            );
            assert!(!fresh, "read in place (frame {frame})");
            assert!(
                !crate::rewritten::known(x, 32),
                "nothing made known (frame {frame})"
            );
        }
    }

    /// The same of constants that were known as rewritten under a pass
    /// before a shader began to write them. A list that declares the write
    /// itself takes no snapshot from that recording on. A write declared by
    /// an earlier list of the submission shows when the snapshot is taken:
    /// that one submission reads it, and the constants are read in place
    /// from the next recording on.
    #[test]
    fn known_constants_a_shader_then_writes_are_read_in_place_again() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        if !crate::rewritten::enabled() {
            return; // nothing is known
        }
        for other_list in [false, true] {
            let p = ConstantPasses::new(3);
            let (source_buffer, x_buffer) = (buffer(256), buffer(256));
            let outs = [buffer(256), buffer(256)];
            let (source, x) = (bytes_of(source_buffer), bytes_of(x_buffer));
            let [first, second] = outs.map(bytes_of);
            p.table(0, x, outs[0]);
            p.table(1, x, outs[1]);
            // Table 2: the writer (constants at `source`, into X).
            p.table(2, source, x_buffer);
            let (list, earlier) = (host.new_list().unwrap(), host.new_list().unwrap());
            // The fault's shape twice: X is known, and its passes read
            // snapshots.
            for frame in 0..2u32 {
                if frame > 0 {
                    list.reset();
                }
                let (full, half) = (tagged(0x60 + frame), tagged(0x70 + frame));
                let mut state = p.state();
                list.defer_copy(x as *mut u8, full.as_ptr().cast(), 32);
                let fresh = p.pass(&list, &mut state, 0);
                list.defer_copy(x as *mut u8, half.as_ptr().cast(), 32);
                p.pass(&list, &mut state, 1);
                list.close();
                host.execute(&[&list]);
                assert_eq!(fresh, frame > 0, "a snapshot from the second on");
                assert_eq!(host_dwords(first), if fresh { full } else { half });
                assert_eq!(host_dwords(second), half);
            }
            assert!(crate::rewritten::known(x, 32));
            // Now a shader writes X before the pass that reads it.
            for frame in 0..3u32 {
                list.reset();
                if other_list && frame > 0 {
                    earlier.reset();
                }
                let (written, copied) = (tagged(0x80 + frame), tagged(0x90 + frame));
                let mut state = p.state();
                if other_list {
                    let mut state = p.state();
                    earlier.defer_copy(source as *mut u8, written.as_ptr().cast(), 32);
                    p.pass(&earlier, &mut state, 2);
                    earlier.close();
                } else {
                    list.defer_copy(source as *mut u8, written.as_ptr().cast(), 32);
                    p.pass(&list, &mut state, 2);
                }
                let fresh = p.pass(&list, &mut state, 0);
                list.defer_copy(x as *mut u8, copied.as_ptr().cast(), 32);
                list.close();
                if other_list {
                    host.execute(&[&earlier, &list]);
                } else {
                    host.execute(&[&list]);
                }
                // A list knows what its own shaders write as it is recorded;
                // another list's is seen at the first such submission, whose
                // pass still reads the snapshot recorded for it.
                if other_list && frame == 0 {
                    assert!(fresh, "recorded with a snapshot");
                    assert!(
                        !crate::rewritten::known(x, 32),
                        "seen: in place from here on"
                    );
                    continue;
                }
                assert_eq!(
                    host_dwords(first),
                    written,
                    "what the shader wrote before the pass (frame {frame}, other list {other_list})"
                );
                assert!(
                    !fresh,
                    "read in place (frame {frame}, other list {other_list})"
                );
            }
        }
    }

    /// A title copy over the constants after a shader's declared write
    /// makes them the title's again: it runs on the CPU, so a snapshot
    /// taken after it holds what it left (on the console the copy is a
    /// command between the shader's write and the pass). In place the
    /// shader's write, which runs after every copy of the submission, is
    /// what both passes read.
    #[test]
    fn constants_copied_in_after_a_shaders_write_get_their_snapshot() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let on = crate::rewritten::enabled();
        let p = ConstantPasses::new(3);
        let (source_buffer, x_buffer) = (buffer(256), buffer(256));
        let outs = [buffer(256), buffer(256)];
        let (source, x) = (bytes_of(source_buffer), bytes_of(x_buffer));
        let [first, second] = outs.map(bytes_of);
        p.table(0, x, outs[0]);
        p.table(1, x, outs[1]);
        // Table 2: the writer (constants at `source`, into X).
        p.table(2, source, x_buffer);
        let list = host.new_list().unwrap();
        for frame in 0..3u32 {
            if frame > 0 {
                list.reset();
            }
            let (written, full, half) = (
                tagged(0xa0 + frame),
                tagged(0xb0 + frame),
                tagged(0xc0 + frame),
            );
            let mut state = p.state();
            list.defer_copy(source as *mut u8, written.as_ptr().cast(), 32);
            p.pass(&list, &mut state, 2);
            list.defer_copy(x as *mut u8, full.as_ptr().cast(), 32);
            let fresh = p.pass(&list, &mut state, 0);
            list.defer_copy(x as *mut u8, half.as_ptr().cast(), 32);
            p.pass(&list, &mut state, 1);
            list.close();
            host.execute(&[&list]);
            assert_eq!(
                fresh,
                on && frame > 0,
                "a snapshot from the second on (frame {frame})"
            );
            let (a, b) = if fresh {
                (full, half)
            } else {
                (written, written)
            };
            assert_eq!(host_dwords(first), a, "the first pass (frame {frame})");
            assert_eq!(host_dwords(second), b, "the second pass (frame {frame})");
        }
    }

    /// The operation list describes the slots a pass's shaders read. For a
    /// table made afresh those are dynamic slots, made when the pass was
    /// recorded: it names them, with `snapshot` at the constants read from
    /// one, and says nothing of the title's own slots, which the pass does
    /// not read and nothing has made for it.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn the_operation_list_describes_the_slots_of_a_table_made_afresh() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        if !crate::rewritten::enabled() {
            return; // no table is made afresh for a snapshot
        }
        let p = ConstantPasses::new(2);
        let x = bytes_of(buffer(256));
        let outs = [buffer(256), buffer(256)];
        p.table(0, x, outs[0]);
        p.table(1, x, outs[1]);
        let list = host.new_list().unwrap();
        let (full, half) = (tagged(0xd0), tagged(0xd1));
        // The fault's shape twice: the first pass reads in place, then a
        // snapshot through a table made afresh.
        for frame in 0..2 {
            if frame > 0 {
                list.reset();
            }
            let mut state = p.state();
            list.defer_copy(x as *mut u8, full.as_ptr().cast(), 32);
            let fresh = p.pass(&list, &mut state, 0);
            let made = state.fresh(0, 0);
            let text = p
                .entries
                .each_ref()
                .map(|u| state.table_read(u, true, made).unwrap());
            assert_eq!(fresh, frame > 0);
            match made {
                None => assert!(
                    text.iter().all(|t| t.ends_with(" slot made")),
                    "in place: {text:?}"
                ),
                Some(offset) => {
                    let first = offset / 32;
                    assert!(
                        text[0].ends_with(&format!(" snapshot fresh slot {first} made")),
                        "{text:?}"
                    );
                    assert!(
                        text[1].ends_with(&format!(" fresh slot {} made", first + 1)),
                        "{text:?}"
                    );
                    assert!(!text[1].contains("snapshot"), "{text:?}");
                    // Described in place, as before the pipeline is bound.
                    let in_place = state.table_read(&p.entries[0], true, None).unwrap();
                    assert!(
                        !in_place.contains("fresh") && !in_place.contains("snapshot"),
                        "{in_place}"
                    );
                }
            }
            list.defer_copy(x as *mut u8, half.as_ptr().cast(), 32);
            p.pass(&list, &mut state, 1);
            list.close();
            host.execute(&[&list]);
        }
    }

    /// As `CONSTANTS_OUT`, with the eight elements of the 16-bit buffer in
    /// the same table at `u0` after the constants in the target (now in a
    /// table of its own at `u1`): each as the shader reads it through an
    /// unsigned view, two dwords an element.
    const CONSTANTS_AND_HALVES_OUT: &str = r#"
ByteAddressBuffer constants : register(t0);
RWBuffer<uint4> halves : register(u0);
RWByteAddressBuffer target : register(u1);
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    target.Store(id.x * 4, constants.Load(id.x * 4));
    uint4 h = halves[id.x] & 0xffff;
    target.Store(32 + id.x * 8, h.x | h.y << 16);
    target.Store(36 + id.x * 8, h.z | h.w << 16);
}
"#;

    /// Passes through one title table of two slots, 32 bytes of constants
    /// and a buffer of eight `R16G16B16A16_FLOAT` elements that their shader
    /// moves as integers (`CONSTANTS_AND_HALVES_OUT`): a table with a view
    /// to show as its unsigned twin (#407) and constants a title copy may
    /// rewrite under a pass (`crate::rewritten`). The targets are in the
    /// heap's slots from 2 on.
    struct HalfPasses {
        heap: This,
        title: &'static crate::descriptor::Heap,
        host_heap: &'static crate::descriptor::host::HostHeap,
        root: ID3D12RootSignature,
        pso: ID3D12PipelineState,
        entries: [UsedResource; 2],
    }

    impl HalfPasses {
        /// The descriptor the shader moves halves through: dword 8 of the
        /// table in root parameter 0 (`HostShader::half_views`).
        const MOVED: [(u8, u32); 1] = [(0, 8)];

        fn new(constants: u64, halves: This, targets: &[This]) -> Self {
            let (heap, title, host_heap) = view_heap(2 + targets.len() as u32);
            let tables = [
                Param::Table(&[srv(0, 1), uav(0, 1)]),
                Param::Table(&[uav(1, 1)]),
            ];
            let (root, pso) = compile_cs(CONSTANTS_AND_HALVES_OUT, &tables);
            let null = std::ptr::null();
            crate::descriptor::create_cbv(
                null,
                &[constants as u32, (constants >> 32) as u32, 32, 0],
                title.start,
            );
            let raw: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
            for (slot, target) in targets.iter().enumerate() {
                crate::descriptor::create_uav(
                    null,
                    *target,
                    null,
                    &raw,
                    title.start + 32 * (slot as u64 + 2),
                );
            }
            let moved = UsedResource {
                table_offset_dwords: 8,
                ..used(ResourceType::Uav)
            };
            let p = HalfPasses {
                heap,
                title,
                host_heap,
                root,
                pso,
                entries: [used(ResourceType::Cbv), moved],
            };
            p.view_halves(halves);
            p
        }

        /// The title's view at the table's second slot: eight
        /// `R16G16B16A16_FLOAT` elements of `buffer`.
        fn view_halves(&self, buffer: This) {
            let float: [u32; 10] = [10, 1, 0, 0, 8, 0, 0, 0, 0, 0];
            crate::descriptor::create_uav(
                std::ptr::null(),
                buffer,
                std::ptr::null(),
                &float,
                self.title.start + 32,
            );
        }

        fn state(&self) -> State {
            let mut state = State::default();
            state.set_heaps(&[self.heap]);
            state.set_table(true, 0, self.title.start);
            state
        }

        /// Records a pass into target `target`; returns the heap slot of
        /// the table made afresh for it, which there is always: one.
        fn pass(&self, list: &HostList, state: &mut State, target: u32) -> u32 {
            let made = state.tables(list, &self.entries, &[], true, &Self::MOVED, true, false);
            let [(0, offset)] = made[..] else {
                panic!("one table made afresh for the root parameter, not {made:?}");
            };
            // SAFETY: an open list and live objects of ours.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(self.host_heap.heap.clone())]);
                list.list.SetComputeRootSignature(&self.root);
                list.list
                    .SetComputeRootDescriptorTable(0, self.host_heap.gpu(offset / 32));
                list.list
                    .SetComputeRootDescriptorTable(1, self.host_heap.gpu(2 + target));
                list.list.SetPipelineState(&self.pso);
                list.list.Dispatch(1, 1, 1);
            }
            offset / 32
        }

        /// What a pass left in the target at `at`: the constants it read,
        /// and the sixteen dwords of the 16-bit buffer as it read them.
        fn out(at: u64) -> ([u32; 8], [u32; 16]) {
            let all = crate::shadow::find(at, 256)
                .expect("a target's host copy")
                .read_host(at, 24);
            (all[..8].try_into().unwrap(), all[8..].try_into().unwrap())
        }
    }

    /// Thirty-two 16-bit patterns of every kind of half (NaNs with
    /// payloads, an infinity, a negative zero, denormals, ordinary values),
    /// none of which a conversion to a float and back to an integer leaves
    /// as it is, as the sixteen dwords they lie in.
    fn half_bits(tag: u16) -> [u32; 16] {
        const BITS: [u16; 8] = [
            0x7c01, 0xfc00, 0x8000, 0x0001, 0xffff, 0x3c00, 0x7bff, 0x03ff,
        ];
        let half = |k: usize| u32::from(BITS[k % 8] ^ (k as u16 / 8) << 4 ^ tag);
        std::array::from_fn(|k| half(2 * k) | half(2 * k + 1) << 16)
    }

    /// A table that holds a 16-bit view its shader moves as integers and
    /// constants a title copy rewrites under a pass is made afresh once for
    /// both: the shader reads every 16-bit pattern as it is, through the
    /// unsigned twin, and its constants as they were where its pass was
    /// recorded, from a snapshot. The passes between two title copies share
    /// one such table, the passes after a copy have another, and a shader
    /// that reads the same slots in the title's formats is given neither.
    /// Before the constants are known, and with snapshots off, the one
    /// table of the twin serves every pass.
    #[test]
    fn a_table_with_a_twin_and_a_snapshot_is_made_afresh_once_with_both() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let on = crate::rewritten::enabled();
        let (constants, halves) = (bytes_of(buffer(256)), buffer(256));
        let targets = [buffer(256), buffer(256), buffer(256)];
        let [first, second, third] = targets.map(bytes_of);
        let p = HalfPasses::new(constants, halves, &targets);
        let bits = half_bits(0);
        let list = host.new_list().unwrap();
        // The title's frame, recorded and submitted three times: full-size
        // constants, a pass, half-size constants, two passes. From the
        // second on the constants are known and read from snapshots.
        for frame in 0..3u32 {
            if frame > 0 {
                list.reset();
            }
            let (full, half) = (tagged(0xe0 + frame), tagged(0xf0 + frame));
            let mut state = p.state();
            list.defer_copy(bytes_of(halves) as *mut u8, bits.as_ptr().cast(), 64);
            list.defer_copy(constants as *mut u8, full.as_ptr().cast(), 32);
            let a = p.pass(&list, &mut state, 0);
            // The operation list describes the slots the pass reads.
            #[cfg(feature = "diagnostics")]
            {
                let text = p
                    .entries
                    .each_ref()
                    .map(|u| state.table_read(u, true, Some(a * 32)).unwrap());
                let snapshot = if on && frame > 0 { " snapshot" } else { "" };
                assert!(
                    text[0].ends_with(&format!("{snapshot} fresh slot {a} made")),
                    "{text:?}"
                );
                assert_eq!(text[0].contains("snapshot"), on && frame > 0, "{text:?}");
                assert!(
                    text[1].ends_with(&format!(" unsigned twin fresh slot {} made", a + 1)),
                    "{text:?}"
                );
                assert!(
                    !text[0].contains("twin") && !text[1].contains("snapshot"),
                    "{text:?}"
                );
            }
            list.defer_copy(constants as *mut u8, half.as_ptr().cast(), 32);
            let b = p.pass(&list, &mut state, 1);
            let c = p.pass(&list, &mut state, 2);
            // A shader that reads the two slots in the title's formats.
            let plain = state.tables(&list, &p.entries, &[], true, &[], true, false);
            list.close();
            host.execute(&[&list]);
            for target in [first, second, third] {
                assert_eq!(
                    HalfPasses::out(target).1,
                    bits,
                    "every 16-bit pattern as it is (frame {frame})"
                );
            }
            assert_eq!(b, c, "one table between two copies (frame {frame})");
            assert!(
                plain
                    .iter()
                    .all(|&(_, offset)| ![a, b].contains(&(offset / 32))),
                "not a table with a twin"
            );
            if frame == 0 || !on {
                // The submission that shows the range, and every one with
                // snapshots off: the twin's table serves the three passes.
                // (What constants they read is not this test's: no snapshot
                // is taken.)
                assert_eq!(a, b, "one table for the twin alone (frame {frame})");
                assert!(
                    plain.is_empty(),
                    "in place for the title's formats (frame {frame})"
                );
                continue;
            }
            assert_ne!(
                a, b,
                "a table of its own on each side of the copy (frame {frame})"
            );
            assert_eq!(
                HalfPasses::out(first).0,
                full,
                "what the buffer held at the first pass (frame {frame})"
            );
            assert_eq!(
                HalfPasses::out(second).0,
                half,
                "after the last copy (frame {frame})"
            );
            assert_eq!(
                HalfPasses::out(third).0,
                half,
                "after the last copy (frame {frame})"
            );
            assert_eq!(
                plain.len(),
                1,
                "the snapshot alone for the title's formats (frame {frame})"
            );
        }
    }

    /// Such a table follows the slots the title rewrites after its pass was
    /// recorded, as a table made afresh for a snapshot alone does, and the
    /// slot its shader moves halves through is made again as it was made:
    /// the unsigned twin of the 16-bit view the title has there by then.
    /// The constants' slot was not rewritten and keeps its snapshot.
    #[test]
    fn a_table_with_a_twin_and_a_snapshot_follows_a_slot_rewritten_before_submission() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        if !crate::rewritten::enabled() {
            return; // a table made afresh for a twin alone stays as recorded
        }
        let (constants, halves, later) = (bytes_of(buffer(256)), buffer(256), buffer(256));
        let targets = [buffer(256), buffer(256)];
        let [first, second] = targets.map(bytes_of);
        let p = HalfPasses::new(constants, halves, &targets);
        let (bits, later_bits) = (half_bits(0x0100), half_bits(0x0200));
        let list = host.new_list().unwrap();
        // The fault's shape twice: from the second on the passes read
        // snapshots, each side of the copy through a table of its own.
        for frame in 0..2u32 {
            if frame > 0 {
                list.reset();
            }
            let (full, half) = (tagged(0x100 + frame), tagged(0x110 + frame));
            let mut state = p.state();
            p.view_halves(halves);
            list.defer_copy(bytes_of(halves) as *mut u8, bits.as_ptr().cast(), 64);
            list.defer_copy(bytes_of(later) as *mut u8, later_bits.as_ptr().cast(), 64);
            list.defer_copy(constants as *mut u8, full.as_ptr().cast(), 32);
            let a = p.pass(&list, &mut state, 0);
            list.defer_copy(constants as *mut u8, half.as_ptr().cast(), 32);
            let b = p.pass(&list, &mut state, 1);
            assert_eq!(
                a != b,
                frame > 0,
                "snapshots from the second on (frame {frame})"
            );
            if frame > 0 {
                // Both passes were recorded with `halves` in this slot.
                p.view_halves(later);
            }
            list.close();
            host.execute(&[&list]);
            let read = if frame > 0 { later_bits } else { bits };
            assert_eq!(
                HalfPasses::out(first).1,
                read,
                "the view the slot holds at submission, as its twin (frame {frame})"
            );
            assert_eq!(
                HalfPasses::out(second).1,
                read,
                "the view the slot holds at submission, as its twin (frame {frame})"
            );
            if frame > 0 {
                assert_eq!(
                    HalfPasses::out(first).0,
                    full,
                    "the first pass's snapshot (frame {frame})"
                );
                assert_eq!(
                    HalfPasses::out(second).0,
                    half,
                    "the second pass's snapshot (frame {frame})"
                );
            }
        }
    }

    /// Slots of a shader-visible view heap of ours.
    struct Slots(ID3D12DescriptorHeap, u32);

    impl Slots {
        fn new(n: u32) -> Self {
            let host = crate::host::host().unwrap();
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: n,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            };
            // SAFETY: plain creation.
            let heap = unsafe { host.device.CreateDescriptorHeap(&desc) }.unwrap();
            // SAFETY: a plain query.
            let step = unsafe {
                host.device
                    .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            };
            Slots(heap, step)
        }

        fn make(&self, i: u32, view: &View) {
            // SAFETY: a live heap.
            let mut at = unsafe { self.0.GetCPUDescriptorHandleForHeapStart() };
            at.ptr += (i * self.1) as usize;
            assert!(
                crate::descriptor::host::make_view(view, at).is_some(),
                "slot {i} made"
            );
        }

        fn gpu(&self, i: u32) -> D3D12_GPU_DESCRIPTOR_HANDLE {
            // SAFETY: a live shader-visible heap.
            let mut at = unsafe { self.0.GetGPUDescriptorHandleForHeapStart() };
            at.ptr += u64::from(i * self.1);
            at
        }
    }

    /// Records a dispatch of `pso` over `groups` with the table at slot
    /// `table` as parameter 0 and, if given, root UAV `out` as parameter 1.
    fn run(
        list: &HostList,
        slots: &Slots,
        (root, pso): &(ID3D12RootSignature, ID3D12PipelineState),
        table: u32,
        out: Option<&ID3D12Resource>,
        groups: (u32, u32),
    ) {
        // SAFETY: an open list and live objects.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(slots.0.clone())]);
            list.list.SetComputeRootSignature(root);
            list.list.SetPipelineState(pso);
            list.list.SetComputeRootDescriptorTable(0, slots.gpu(table));
            if let Some(out) = out {
                list.list
                    .SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
            }
            list.list.Dispatch(groups.0, groups.1, 1);
        }
    }

    const READ: &str = r#"
Texture2D<float4> t : register(t0);
RWByteAddressBuffer o : register(u1);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o.Store4((id.y * 64 + id.x) * 16, asuint(t.Load(int3(id.xy, 0))));
}
"#;
    /// The read shaders' root signature: a table of one shader view, and
    /// the output buffer in `u1`.
    const READS: &[Param] = &[Param::Table(&[srv(0, 1)]), Param::Uav { register: 1 }];
    /// The write shaders' root signature: a table of one unordered view.
    const WRITES: &[Param] = &[Param::Table(&[uav(0, 1)])];

    /// One texture memory written through an unordered view of a resource
    /// object in one format and read through a placed view in another: a
    /// castable pair shares one host texture (no copy), a pair of other
    /// shapes over the same bytes (block-compressed against plain) is two,
    /// bridged by a copy at the read.
    #[test]
    fn a_texture_written_in_one_format_reads_in_another_through_a_placed_view() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(4);
        let read = compile_cs(READ, READS);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // Format written and size, what the shader writes, format read and
        // size, the texel expected, whether one host texture.
        type Case = (u32, u32, &'static str, u32, u32, [f32; 4], bool);
        let cases: [Case; 2] = [
            // R32_UINT holding R9G9B9E5 (1, 0.5, 0.25): the sky's tables.
            (
                42,
                64,
                "RWTexture2D<uint> o : register(u0); void put(uint2 p) { o[p] = 256u | 128u << 9 | 64u << 18 | 16u << 27; }",
                67,
                64,
                [1.0, 0.5, 0.25, 1.0],
                true,
            ),
            // R32G32_UINT blocks read as BC1: solid red blocks.
            (
                17,
                16,
                "RWTexture2D<uint2> o : register(u0); void put(uint2 p) { o[p] = uint2(0xF800, 0); }",
                71,
                64,
                [1.0, 0.0, 0.0, 1.0],
                false,
            ),
        ];
        for (round, (written, size, put, format, read_size, want, shared)) in
            cases.into_iter().enumerate()
        {
            let address = title_memory(1 << 20);
            let object = texture_at_address(address, &texture_words(size, size, written, 0x105, 4));
            let view = placed_view(
                address,
                texture_words(read_size, read_size, format, 0x105, 0),
            );
            let Some(View::Shader(placed, _)) = crate::descriptor::host::placed_texture(&view)
            else {
                panic!("round {round}: a placed texture");
            };
            let a = crate::resource::host_copy(object).unwrap();
            let b = crate::resource::host_copy(placed as This).unwrap();
            assert_eq!(
                std::sync::Arc::ptr_eq(&a, &b),
                shared,
                "round {round}: one host texture"
            );
            let unordered = View::Unordered(
                object as usize,
                0,
                Some([written, 4, 0, 0, 0, 0, 0, 0, 0, 0]),
            );
            slots.make(0, &unordered);
            slots.make(1, &view);
            let write = compile_cs(
                &format!(
                    "{put}\n[numthreads(8, 8, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) {{ put(id.xy); }}"
                ),
                WRITES,
            );
            let list = host.new_list().unwrap();
            let copies = crate::texture::ALIAS_COPIES.load(Ordering::Relaxed);
            readable(&list, &used(ResourceType::Uav), &unordered, false);
            run(&list, &slots, &write, 0, None, (size / 8, size / 8));
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(
                &list,
                &slots,
                &read,
                1,
                Some(&out),
                (read_size / 8, read_size / 8),
            );
            list.close();
            host.execute(&[&list]);
            let copied = crate::texture::ALIAS_COPIES.load(Ordering::Relaxed) > copies;
            assert_eq!(
                copied, !shared,
                "round {round}: a copy only where not shared"
            );
            let n = read_size as usize;
            for i in [0usize, 7, n * 9 + 33, n * n - 1] {
                let (x, y) = (i % n, i / n);
                // SAFETY: inside the mapped output.
                let got = unsafe { (data.add((y * 64 + x) * 16) as *const [f32; 4]).read() };
                assert_eq!(got, want, "round {round} texel {x},{y}");
            }
        }
    }

    /// Packed targets and their sampled aliases may have different host
    /// row pitches before promotion is accounted for (5120 vs 10240).
    #[test]
    fn a_packed_target_is_sampled_through_its_placed_view() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ, READS);
        let write = compile_cs(
            r#"
RWTexture2D<float4> target : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) { target[id.xy] = float4(1, 0, 1, 1); }
"#,
            WRITES,
        );
        let expected = [1.0f32, 0.0, 1.0, 1.0];
        let mut samples = Vec::new();
        for format in [86, 115] {
            for flags in [1, 4] {
                let address = title_memory(1 << 20);
                let view = placed_view(address, texture_words(2560, 8, format, 0x105, 0));
                if flags == 4 {
                    // A sampled view created before the target starts in its native format.
                    let Some(View::Shader(early, _)) =
                        crate::descriptor::host::placed_texture(&view)
                    else {
                        panic!("missing initial packed texture");
                    };
                    let native = crate::resource::host_resource(early as This).unwrap();
                    // SAFETY: a live texture.
                    assert_eq!(unsafe { native.GetDesc() }.Format.0 as u32, format);
                }
                let target =
                    texture_at_address(address, &texture_words(2560, 8, format, 0x105, flags));
                let gpu = crate::resource::host_resource(target).expect("host render target");
                let Some(View::Shader(placed, _)) = crate::descriptor::host::placed_texture(&view)
                else {
                    panic!("format {format}, flags {flags}: placed texture missing");
                };
                let sampled =
                    crate::resource::host_resource(placed as This).expect("host sample texture");
                if crate::resource::target_format(format) != format {
                    assert!(
                        crate::descriptor::host::make_view(
                            &View::Shader(placed, None),
                            host.cpu_view()
                        )
                        .is_some()
                    );
                    let other = if format == 86 { 115 } else { 86 };
                    let wrong = View::Shader(placed, Some([other, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0]));
                    assert!(crate::descriptor::host::make_view(&wrong, host.cpu_view()).is_none());
                }
                slots.make(1, &view);
                let list = host.new_list().unwrap();
                if flags == 1 {
                    crate::list::ensure_state(&list, target, 0x4);
                    let rtv = host.rtv(&gpu, None);
                    crate::backend::HostRenderTargets::clear_render_target_view(
                        &list,
                        &rtv,
                        expected,
                        &[],
                    );
                } else {
                    let uav = View::Unordered(
                        target as usize,
                        0,
                        Some([format, 4, 0, 0, 0, 0, 0, 0, 0, 0]),
                    );
                    slots.make(0, &uav);
                    readable(&list, &used(ResourceType::Uav), &uav, false);
                    run(&list, &slots, &write, 0, None, (1, 1));
                }
                let (out, data) = host.shared_buffer(64 * 8 * 16).unwrap();
                readable(&list, &used(ResourceType::Srv), &view, false);
                run(&list, &slots, &read, 1, Some(&out), (1, 1));
                list.close();
                host.execute(&[&list]);
                // SAFETY: execute waits for the single dispatch to fill the mapped output.
                let got = unsafe { data.add((3 * 64 + 5) * 16).cast::<[f32; 4]>().read() };
                // SAFETY: both resources are live.
                let (written_format, sampled_format) =
                    unsafe { (gpu.GetDesc().Format.0, sampled.GetDesc().Format.0) };
                samples.push((format, flags, written_format, sampled_format, got));
            }
        }
        eprintln!("packed target GPU samples {samples:?}");
        assert!(samples.iter().all(|s| s.4 == expected), "{samples:?}");
    }

    /// A texture the title wrote, read through tables by two lists of one
    /// submission, is uploaded once; the next submission uploads it again
    /// only after the title writes it (run perf7 uploaded the same textures
    /// up to 24 times a frame).
    #[test]
    fn a_texture_is_uploaded_once_per_submission_and_only_when_written() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ, READS);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // Runtime memory the change journal follows; RGBA8 64x64, linear.
        let address = crate::watch::tests::pool(1) as u64;
        let object = texture_at_address(address, &texture_words(64, 64, 28, 0x100, 0));
        let mut desc = [0u32; 10];
        desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        let view = View::Shader(object as usize, Some(desc));
        slots.make(0, &view);
        let submit = |byte: Option<u8>| {
            if let Some(byte) = byte {
                // SAFETY: the texture's memory, 256-byte rows of 64 texels.
                unsafe { std::ptr::write_bytes(address as *mut u8, byte, 64 * 64 * 4) };
            }
            let lists = [host.new_list().unwrap(), host.new_list().unwrap()];
            for list in &lists {
                readable(list, &used(ResourceType::Srv), &view, false);
                run(list, &slots, &read, 0, Some(&out), (8, 8));
                list.close();
            }
            let before = crate::texture::uploads(object);
            host.execute(&[&lists[0], &lists[1]]);
            // SAFETY: inside the mapped output.
            let texel = unsafe { (data as *const [f32; 4]).read() };
            (crate::texture::uploads(object) - before, texel[0])
        };
        let (n, x) = submit(Some(0x40));
        assert_eq!(n, 1, "one upload for two lists");
        assert!((x - 64.0 / 255.0).abs() < 1e-6);
        assert_eq!(submit(None).0, 0, "not written: not uploaded");
        let (n, x) = submit(Some(0x80));
        assert_eq!(n, 1, "written: uploaded again");
        assert!((x - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(
            submit(Some(0x80)).0,
            0,
            "the same bytes in a shared page: not uploaded"
        );
    }

    /// A title write into one page of a large mip detiles and copies the
    /// rows of that page alone: the rows written arrive, the other rows
    /// keep what the host texture held.
    #[test]
    fn a_write_into_one_page_uploads_its_rows_alone() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ, READS);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // RGBA8 512x512, one mip, linear, in memory the journal follows.
        let address = crate::watch::tests::pool(32) as u64;
        let object = texture_at_address(address, &texture_words(512, 512, 28, 0x100, 0));
        let (_, desc) = crate::resource::texture_memory(object).unwrap();
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0]
            .layout
            .clone();
        let row = |y: u32| layout.offset(0, 0, y, 0).unwrap() as usize;
        assert_eq!(row(32) % crate::watch::PAGE, 0, "rows 32.. start a page");
        assert!(
            row(64) - row(32) <= crate::watch::PAGE,
            "rows 32..64 within one page"
        );
        // SAFETY: the texture's memory (its layout's size).
        unsafe { std::ptr::write_bytes(address as *mut u8, 0x40, layout.size as usize) };
        let mut view = [0u32; 10];
        view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        let view = View::Shader(object as usize, Some(view));
        slots.make(0, &view);
        let submit = || {
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(&list, &slots, &read, 0, Some(&out), (8, 8));
            list.close();
            let before = crate::texture::copied(object);
            host.execute(&[&list]);
            // SAFETY: inside the mapped output, 64x64 texels of 16 bytes.
            let rows: Vec<f32> = (0..64)
                .map(|y| unsafe { (data as *const [f32; 4]).add(y * 64).read()[0] })
                .collect();
            (crate::texture::copied(object) - before, rows)
        };
        let is = |x: f32, b: u8| (x - f32::from(b) / 255.0).abs() < 1e-6;
        let (n, rows) = submit();
        assert_eq!(n, 1);
        assert!(rows.iter().all(|&x| is(x, 0x40)), "{rows:?}");
        let page = crate::watch::PAGE;
        // SAFETY: one page of the texture's memory, rows 32.. .
        unsafe { std::ptr::write_bytes((address as usize + row(32)) as *mut u8, 0x80, page) };
        let (n, rows) = submit();
        assert_eq!(n, 1);
        for (y, &x) in rows.iter().enumerate() {
            assert!(is(x, if y < 32 { 0x40 } else { 0x80 }), "row {y}: {x}");
        }
        // SAFETY: the first page, rows ..32.
        unsafe { std::ptr::write_bytes(address as *mut u8, 0xc0, page) };
        let (n, rows) = submit();
        assert_eq!(n, 1);
        for (y, &x) in rows.iter().enumerate() {
            assert!(is(x, if y < 32 { 0xc0 } else { 0x80 }), "row {y}: {x}");
        }
    }

    /// A list recorded before another whose host copy writes a texture it
    /// reads, but run after it, reads the host's texels: whether its upload
    /// from title memory is still due is decided when its submission is
    /// made, after the writing list's (`texture::host_writes`), not when it
    /// was recorded.
    #[test]
    fn a_list_run_after_a_host_write_keeps_the_host_texels() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ, READS);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // Runtime memory the change journal follows; RGBA8 64x64, linear.
        let address = crate::watch::tests::pool(1) as u64;
        let object = texture_at_address(address, &texture_words(64, 64, 28, 0x100, 0));
        let mut desc = [0u32; 10];
        desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        let view = View::Shader(object as usize, Some(desc));
        slots.make(0, &view);
        let reading = || {
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(&list, &slots, &read, 0, Some(&out), (8, 8));
            list.close();
            list
        };
        // SAFETY: inside the mapped output.
        let texel = || unsafe { (data as *const [f32; 4]).read() }[0];
        // SAFETY: the texture's memory, 256-byte rows of 64 texels.
        let write =
            |byte: u8| unsafe { std::ptr::write_bytes(address as *mut u8, byte, 64 * 64 * 4) };
        write(0x40);
        host.execute(&[&reading()]);
        assert!(
            (texel() - 64.0 / 255.0).abs() < 1e-6,
            "uploaded: {}",
            texel()
        );
        // The title writes the memory again and a list reading the texture
        // is recorded: its upload is due.
        write(0x80);
        let late = reading();
        // A list recorded after it, holding a host copy into the texture
        // (its mark; what it copies is the host's business), runs first.
        let copying = host.new_list().unwrap();
        crate::texture::host_writes(&copying, object);
        copying.close();
        host.execute(&[&copying]);
        host.execute(&[&late]);
        assert!(
            (texel() - 64.0 / 255.0).abs() < 1e-6,
            "the host's texels kept, not title memory uploaded over them: {}",
            texel()
        );
    }

    /// A texture fed from title memory given up (`resource::evict`) while a
    /// recorded list names it: the list still reads it, and the next use
    /// makes it again with its bytes from title memory.
    #[test]
    fn a_texture_given_up_is_made_again_with_its_bytes_and_recorded_lists_keep_it() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ, READS);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        let address = crate::watch::tests::pool(1) as u64;
        let object = texture_at_address(address, &texture_words(64, 64, 28, 0x100, 0));
        // SAFETY: the texture's memory, 256-byte rows of 64 texels.
        unsafe { std::ptr::write_bytes(address as *mut u8, 0x40, 64 * 64 * 4) };
        let mut desc = [0u32; 10];
        desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        let view = View::Shader(object as usize, Some(desc));
        let record = || {
            slots.make(0, &view);
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(&list, &slots, &read, 0, Some(&out), (8, 8));
            list.close();
            list
        };
        // SAFETY: inside the mapped output.
        let texel = || unsafe { (data as *const [f32; 4]).read() }[0];
        let list = record();
        assert!(
            crate::resource::give_up_now(object),
            "fed from title memory"
        );
        assert!(
            crate::resource::made_copy(object).is_none(),
            "its title texture let go"
        );
        host.execute(&[&list]);
        assert!(
            (texel() - 64.0 / 255.0).abs() < 1e-6,
            "the recorded list read it"
        );
        // SAFETY: inside the mapped output.
        unsafe { std::ptr::write_bytes(data, 0, 16) };
        let list = record();
        host.execute(&[&list]);
        assert!(
            (texel() - 64.0 / 255.0).abs() < 1e-6,
            "made again with its bytes"
        );
        assert_eq!(
            crate::texture::uploads(object),
            1,
            "uploaded into the new one"
        );
    }

    /// A dynamic texture descriptor a recorded list names stays made through
    /// an eviction pass: unlike a title slot, it has no descriptor record
    /// from which to make it again.
    #[test]
    fn a_recorded_list_keeps_its_dynamic_texture_descriptor() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let address = crate::watch::tests::pool(1) as u64;
        let object = texture_at_address(address, &texture_words(64, 64, 42, 0x100, 4));
        let view = View::Unordered(object as usize, 0, Some([42, 4, 0, 0, 0, 0, 0, 0, 0, 0]));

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
            S_OK
        );
        let slots = crate::descriptor::heap(heap)
            .host()
            .expect("a host view heap");
        let dynamic = slots.dynamic(1).expect("a dynamic slot");
        assert!(dynamic >= slots.count(), "past the title's recorded slots");
        slots.make_at(dynamic, &view);
        assert!(slots.kept(dynamic), "made for the list");
        let texture = crate::resource::made_copy(object).expect("its host texture");
        let raw = windows::core::Interface::as_raw(&texture.texture) as usize;

        // A clear through the dynamic descriptor, then a copy of what it left.
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut total = 0;
        // SAFETY: outputs for the texture's one subresource.
        unsafe {
            let desc = texture.texture.GetDesc();
            host.device.GetCopyableFootprints(
                &desc,
                0,
                1,
                0,
                Some(&mut footprint),
                None,
                None,
                Some(&mut total),
            );
        }
        let (readback, data) = host.shared_buffer(total).unwrap();
        let list = host.new_list().unwrap();
        readable(&list, &used(ResourceType::Uav), &view, false);
        let at = host.cpu_view();
        let resource =
            crate::descriptor::host::make_view(&view, at).expect("a matching CPU descriptor");
        let values = [0x1122_3344, 0x5566_7788, 0x99aa_bbcc, 0xddee_ff00];
        // SAFETY: an open list and live objects; the clear names the dynamic slot.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(slots.heap.clone())]);
            list.list
                .ClearUnorderedAccessViewUint(slots.gpu(dynamic), at, &resource, &values, &[]);
        }
        crate::list::ensure_state(&list, object, 0x800);
        // SAFETY: borrowed resources; the copy is recorded before they are released.
        unsafe {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprint,
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        }
        list.close();

        // Force the eviction pass directly: an unordered texture is not a
        // normal candidate, but the dynamic-slot rule applies to every view.
        crate::descriptor::evict(&std::collections::HashSet::from([raw]));
        assert!(
            slots.kept(dynamic),
            "the recorded list's descriptor is retained"
        );
        assert_eq!(
            slots.textures_at(&[dynamic]),
            [raw],
            "still views the held texture"
        );

        host.execute(&[&list]);
        // SAFETY: inside the mapped readback, at the first and last texels.
        unsafe {
            let word = |x: u32, y: u32| {
                (data.add(y as usize * footprint.Footprint.RowPitch as usize + x as usize * 4)
                    as *const u32)
                    .read()
            };
            assert_eq!(
                word(0, 0),
                values[0],
                "the recorded clear used the descriptor"
            );
            assert_eq!(word(63, 63), values[0], "the whole texture was cleared");
        }

        slots.make_null(dynamic);
        slots.release(slots.id(), dynamic, 1);
        drop(list);
        assert_eq!(
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(heap, 0x10)(heap),
            0
        );
        assert_eq!(
            crate::object::slot::<extern "system" fn(crate::object::This) -> u32>(object, 0x10)(
                object
            ),
            0
        );
        drop(texture);
        crate::watch::tests::free(address as usize);
    }

    /// Textures brought up in one submission share staging space (parts
    /// of one upload buffer): each reads its own bytes.
    #[test]
    fn textures_uploaded_together_each_read_their_own_bytes() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ, READS);
        let outs: Vec<_> = (0..2)
            .map(|_| host.shared_buffer(64 * 64 * 16).unwrap())
            .collect();
        let pool = crate::watch::tests::pool(2);
        let views: Vec<View> = (0..2usize)
            .map(|k| {
                let address = (pool + k * crate::watch::PAGE) as u64;
                // SAFETY: the texture's memory in our pool, 256-byte rows of 64 texels.
                unsafe {
                    std::ptr::write_bytes(address as *mut u8, 0x40 * (k as u8 + 1), 64 * 64 * 4)
                };
                let object = texture_at_address(address, &texture_words(64, 64, 28, 0x100, 0));
                let mut desc = [0u32; 10];
                desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
                View::Shader(object as usize, Some(desc))
            })
            .collect();
        let lists: Vec<_> = (0..2usize)
            .map(|k| {
                slots.make(k as u32, &views[k]);
                let list = host.new_list().unwrap();
                readable(&list, &used(ResourceType::Srv), &views[k], false);
                run(&list, &slots, &read, k as u32, Some(&outs[k].0), (8, 8));
                list.close();
                list
            })
            .collect();
        host.execute(&[&lists[0], &lists[1]]);
        for (k, (_, data)) in outs.iter().enumerate() {
            // SAFETY: inside the mapped output.
            let texel = unsafe { (*data as *const [f32; 4]).read() };
            assert!(
                (texel[0] - (0x40 * (k + 1)) as f32 / 255.0).abs() < 1e-6,
                "texture {k}: {}",
                texel[0]
            );
        }
    }

    /// A texture written in a page that holds only its own bytes is uploaded
    /// without hashing them (a movie frame rewritten every frame), so even
    /// the same bytes again are uploaded.
    #[test]
    fn a_texture_owning_its_pages_is_uploaded_on_any_write() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ, READS);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // RGBA8 128x128, linear: one whole 64 KiB page.
        let address = crate::watch::tests::pool(1) as u64;
        let object = texture_at_address(address, &texture_words(128, 128, 28, 0x100, 0));
        let mut desc = [0u32; 10];
        desc[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1]);
        let view = View::Shader(object as usize, Some(desc));
        slots.make(0, &view);
        let submit = |byte: u8| {
            // SAFETY: the texture's memory, one page.
            unsafe { std::ptr::write_bytes(address as *mut u8, byte, crate::watch::PAGE) };
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(&list, &slots, &read, 0, Some(&out), (8, 8));
            list.close();
            let before = crate::texture::uploads(object);
            host.execute(&[&list]);
            // SAFETY: inside the mapped output.
            let texel = unsafe { (data as *const [f32; 4]).read() };
            (crate::texture::uploads(object) - before, texel[0])
        };
        assert_eq!(submit(0x40).0, 1);
        assert_eq!(submit(0x40).0, 1, "its own page written: uploaded");
        let (n, x) = submit(0x80);
        assert_eq!(n, 1);
        assert!(
            (x - 128.0 / 255.0).abs() < 1e-6,
            "a reused staging buffer carries the new bytes: {x}"
        );
    }

    /// A title write into one mip of a texture uploads that mip alone (the
    /// pages of the others did not change), and the others keep their
    /// contents.
    #[test]
    fn a_write_into_one_mip_uploads_that_mip_alone() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let read = compile_cs(READ, READS);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // RGBA8 512x512 with two mips, linear, in memory the journal follows.
        let address = crate::watch::tests::pool(32) as u64;
        let mut words = texture_words(512, 512, 28, 0x100, 0);
        words[7] = 1 | 2 << 16;
        let object = texture_at_address(address, &words);
        let (_, desc) = crate::resource::texture_memory(object).unwrap();
        let layout = crate::resource::texture_layout(&desc).unwrap().planes[0]
            .layout
            .clone();
        let mip1 = layout.mips[1].offset as usize;
        // SAFETY: the texture's memory (its layout's size).
        unsafe { std::ptr::write_bytes(address as *mut u8, 0x40, layout.size as usize) };
        let mut view = [0u32; 10];
        view[..6].copy_from_slice(&[28, 4, 0x1688, 0, 0, 2]);
        let view = View::Shader(object as usize, Some(view));
        slots.make(0, &view);
        let submit = || {
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Srv), &view, false);
            run(&list, &slots, &read, 0, Some(&out), (8, 8));
            list.close();
            let before = crate::texture::copied(object);
            host.execute(&[&list]);
            // SAFETY: inside the mapped output.
            let texel = unsafe { (data as *const [f32; 4]).read() };
            (crate::texture::copied(object) - before, texel[0])
        };
        assert_eq!(submit().0, 2, "both mips at first");
        // SAFETY: mip 1's bytes (256x256 texels of 4 bytes).
        unsafe { std::ptr::write_bytes((address as usize + mip1) as *mut u8, 0x80, 256 * 256 * 4) };
        let (n, x) = submit();
        assert_eq!(n, 1, "mip 1 alone");
        assert!((x - 64.0 / 255.0).abs() < 1e-6, "mip 0 kept: {x}");
    }

    /// A depth texture with stencil (the console's 16-bit depth, the
    /// host's 32-bit float) written through unordered views of its planes,
    /// then read as depth and stencil: the 16-bit depth arrives as the
    /// float the title's shaders compute for it, the stencil as written,
    /// and a draw at that depth passes an EQUAL test. Rendered as depth (a
    /// clear), then used through the unordered view: back in 16 bits.
    #[test]
    fn a_depth_texture_written_through_unordered_views_reads_as_depth() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(4);
        let address = title_memory(1 << 22);
        let depth = texture_at_address(address, &texture_words(64, 64, 118, 0, 2));
        let copy = crate::resource::host_copy(depth).expect("a host depth texture");
        let planes = [
            View::Unordered(depth as usize, 0, Some([56, 4, 0, 0, 0, 0, 0, 0, 0, 0])),
            View::Unordered(depth as usize, 0, Some([62, 4, 0, 1, 0, 0, 0, 0, 0, 0])),
        ];
        slots.make(0, &planes[0]);
        slots.make(1, &planes[1]);
        let reads = [
            View::Shader(depth as usize, Some([119, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0])),
            View::Shader(depth as usize, Some([120, 4, 0x1688, 0, 0, 1, 1, 0, 0, 0])),
        ];
        slots.make(2, &reads[0]);
        slots.make(3, &reads[1]);
        let write = compile_cs(
            r#"
RWTexture2D<float> d : register(u0);
RWTexture2D<uint> s : register(u1);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    d[id.xy] = (1 + id.x + 64 * id.y) * (1.0 / 65535.0);
    s[id.xy] = (id.x ^ id.y) & 0xff;
}
"#,
            &[Param::Table(&[uav(0, 2)])],
        );
        let read = compile_cs(
            r#"
Texture2D<float> d : register(t0);
Texture2D<uint2> s : register(t1);
RWByteAddressBuffer o : register(u1);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    o.Store2((id.y * 64 + id.x) * 8, uint2(asuint(d.Load(int3(id.xy, 0))), s.Load(int3(id.xy, 0)).g));
}
"#,
            &[Param::Table(&[srv(0, 2)]), Param::Uav { register: 1 }],
        );
        let (out, data) = host.shared_buffer(64 * 64 * 8).unwrap();
        // The depth texture's planes as bytes, read back after.
        // SAFETY: a live resource.
        let dd = unsafe { copy.texture.GetDesc() };
        let mut f = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
        let mut total = 0;
        // SAFETY: outputs for two subresources.
        unsafe {
            host.device.GetCopyableFootprints(
                &dd,
                0,
                2,
                0,
                Some(f.as_mut_ptr()),
                None,
                None,
                Some(&mut total),
            )
        };
        let (raw, raw_data) = host.shared_buffer(total).unwrap();
        let list = host.new_list().unwrap();
        for v in &planes {
            readable(&list, &used(ResourceType::Uav), v, false);
        }
        run(&list, &slots, &write, 0, None, (8, 8));
        for v in &reads {
            readable(&list, &used(ResourceType::Srv), v, false);
        }
        assert!(list.take_rebind(), "the conversion ran in the list");
        run(&list, &slots, &read, 2, Some(&out), (8, 8));
        crate::list::ensure_state(&list, depth, 0x800);
        let at = |r: &ID3D12Resource, sub: u32| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the copy does not release.
            pResource: unsafe { std::mem::transmute_copy(r) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: sub,
            },
        };
        let to = |fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&raw) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: fp,
            },
        };
        // SAFETY: an open list, the texture in the copy source state.
        unsafe {
            list.list
                .CopyTextureRegion(&to(f[0]), 0, 0, 0, &at(&copy.texture, 0), None);
            list.list
                .CopyTextureRegion(&to(f[1]), 0, 0, 0, &at(&copy.texture, 1), None);
        }
        list.close();
        host.execute(&[&list]);
        // The title's float for 16-bit value u (its 1/65535 is 0x37800080).
        let float = |u: u32| (u as f32 * f32::from_bits(0x3780_0080)).to_bits();
        for (x, y) in [(0usize, 0usize), (5, 0), (63, 2), (17, 40), (63, 63)] {
            let k = (1 + x + 64 * y) as u32;
            // SAFETY: inside the mapped buffers.
            let [depth_bits, stencil] =
                unsafe { (data.add((y * 64 + x) * 8) as *const [u32; 2]).read() };
            let got = f32::from_bits(depth_bits);
            assert!(
                (got - k as f32 / 65535.0).abs() < 1e-7,
                "depth at {x},{y}: {got}"
            );
            assert_eq!(stencil, ((x ^ y) & 0xff) as u32, "stencil at {x},{y}");
            // SAFETY: inside the mapped buffer, by the footprints.
            let (word, byte) = unsafe {
                (
                    (raw_data
                        .add(f[0].Offset as usize + y * f[0].Footprint.RowPitch as usize + x * 4)
                        as *const u32)
                        .read(),
                    raw_data
                        .add(f[1].Offset as usize + y * f[1].Footprint.RowPitch as usize + x)
                        .read(),
                )
            };
            assert_eq!(word, float(k), "depth at {x},{y}");
            assert_eq!(u32::from(byte), ((x ^ y) & 0xff) as u32);
        }
        // Tested EQUAL against a point at the depth the title's tiled
        // lighting gives value k (k times its 1/65535), as the console's
        // 16-bit depth passes it for every k. In 24-bit depth on the RX 6700
        // XT only k = 258 of 1..=4096 passed.
        let passed = equal_test_passes(depth, &copy.texture);
        let failed: Vec<u32> = (1..=4096).filter(|&k| !passed[k as usize - 1]).collect();
        assert!(failed.is_empty(), "EQUAL fails at {failed:?}");
        // Rendered as depth (a clear of both planes), then used through
        // the unordered view: copied to the twin, converted back. The clear
        // is 0.75 (12582911.25 in 24 bits), not on a rounding tie: D3DMetal
        // rounds float depth down to 24 bits, so a tie such as 0.5
        // (8388607.5) stores 8388607 there and 8388608 on Windows GPUs, and
        // converts to 32767 or 32768.
        list.reset();
        crate::list::ensure_state(&list, depth, 0x10);
        let dsv = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
            ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
            ..Default::default()
        };
        let handle = host.dsv(&copy.texture, Some(&dsv));
        // SAFETY: an open list, the texture in the depth write state.
        unsafe {
            list.list.ClearDepthStencilView(
                handle,
                D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                0.75,
                0x11,
                None,
            )
        };
        readable(&list, &used(ResourceType::Uav), &planes[0], false);
        let twin = copy.twin.get().and_then(Option::as_ref).expect("a twin");
        let mut g = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
        for (p, plane) in twin.planes.iter().enumerate() {
            // SAFETY: a live resource.
            let pd = unsafe { plane.texture.GetDesc() };
            // SAFETY: an output for one subresource.
            unsafe {
                host.device.GetCopyableFootprints(
                    &pd,
                    0,
                    1,
                    f[p].Offset,
                    Some(&mut g[p]),
                    None,
                    None,
                    None,
                )
            };
            if let Some(b) = list.move_texture(plane, 0x800) {
                // SAFETY: an open list.
                unsafe { list.list.ResourceBarrier(&[b]) };
            }
        }
        // SAFETY: an open list, the twin's planes in the copy source state.
        unsafe {
            list.list
                .CopyTextureRegion(&to(g[0]), 0, 0, 0, &at(&twin.planes[0].texture, 0), None);
            list.list
                .CopyTextureRegion(&to(g[1]), 0, 0, 0, &at(&twin.planes[1].texture, 0), None);
        }
        list.close();
        host.execute(&[&list]);
        for (x, y) in [(0usize, 0usize), (63, 63)] {
            // SAFETY: inside the mapped buffer, by the footprints.
            let (half, byte) = unsafe {
                (
                    (raw_data
                        .add(g[0].Offset as usize + y * g[0].Footprint.RowPitch as usize + x * 2)
                        as *const u16)
                        .read(),
                    raw_data
                        .add(g[1].Offset as usize + y * g[1].Footprint.RowPitch as usize + x)
                        .read(),
                )
            };
            assert_eq!(half, 49151, "16-bit depth at {x},{y}");
            assert_eq!(byte, 0x11, "stencil at {x},{y}");
        }
    }

    #[test]
    fn compute_view_marks_rebind_after_depth_twin_conversion() {
        use tarpon_shader::emit::{Options, emit_with};
        use tarpon_shader::native::{ComputeIo, HwStage, NativeProgram, RootParam, StageIo};
        use tarpon_shader::{Container, io, ir, resource, structure};

        let Some(host) = crate::host::host() else {
            return;
        };
        let _ = host.log_messages();

        // Synthetic Wave32 compute shader: loads texel (0, 0) of a 2D depth SRV
        // at table+0 (`s[8:15]`) and stores the float bits to byte offset
        // `0x1_0010` (page 1) of a raw buffer UAV at table+0x20 (`s[16:19]`).
        let code: &[u32] = &[
            0xBE84_0300, // s_mov_b32 s4, s0
            0xBE85_0380, // s_mov_b32 s5, 0
            0xF40C_0202,
            0xFA00_0000, // s_load_dwordx8 s[8:15], s[4:5], 0x0
            0xF408_0402,
            0xFA00_0020, // s_load_dwordx4 s[16:19], s[4:5], 0x20
            0x7E00_0280, // v_mov_b32 v0, 0
            0x7E02_0280, // v_mov_b32 v1, 0
            0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
            0xF000_0108,
            0x0002_0200, // image_load v2, v[0:1], s[8:15] dmask:0x1 dim:2D
            0xBF8C_3F70, // s_waitcnt vmcnt(0)
            0x7E06_02FF,
            0x0001_0010, // v_mov_b32 v3, 0x10010
            0xE070_1000,
            0x8004_0203, // buffer_store_dword v2, v3, s[16:19], 0 offen
            0xBF81_0000, // s_endpgm
        ];
        let used_entries = vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
        ];
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: used_entries.clone(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 3 << 1,
                threads: [1, 1, 1],
            }),
            code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let host_shader = emit_with(
            &Container { parts: Vec::new() },
            &native,
            &p,
            &st,
            &io,
            &res,
            Options {
                view_marks: true,
                uav_size_level0: false,
                ..Options::default()
            },
        )
        .unwrap();
        assert!(host_shader.view_marks);
        let shader = crate::pipeline::Shader::for_test(
            "compute",
            crate::pipeline::Translated {
                host: host_shader,
                used: used_entries,
                used_written: Vec::new(),
                write_unknown: true,
                threads: None,
            },
        );
        let hp = HostPipeline::new(&[shader], None, |_, _| {}).expect("compute host pipeline");
        assert!(hp.marks.is_some());

        // 16-bit console depth-stencil texture (`format = 118`) whose twin
        // requires the compute `converter()` pass when transitioning to SRV.
        let depth_mem = title_memory(1 << 22);
        let depth = texture_at_address(depth_mem, &texture_words(64, 64, 118, 0, 2));

        // 2-page tracked guest buffer (`marks.is_some()`): UAV writes go back
        // only through `VIEW_MARKS` / `VIEW_WRITES` (`copy_back_marks`).
        let pool_ptr = crate::watch::tests::pool(2);
        let buf_words: [u32; 14] = [1, 0, 0, 0, 2 << 16, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 4, 0];
        let dst_buf = texture_at_address(pool_ptr as u64, &buf_words);
        let dst_shadow =
            crate::shadow::find(pool_ptr as u64, 2 << 16).expect("tracked shadow buffer");
        assert!(dst_shadow.marked());

        let null = std::ptr::null();
        let heap_iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        let heap_desc: [u32; 8] = [0, 8, 1, 0, 0, 0, 0, 0];
        let mut heap = null;
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &heap_iid, &mut heap),
            S_OK
        );
        let title_heap = crate::descriptor::heap(heap);
        let depth_srv: [u32; 10] = [119, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
        let raw_uav: [u32; 10] = [39, 1, 0, 0, 32768, 0, 0, 0, 1, 0];
        crate::descriptor::create_srv(null, depth, &depth_srv, title_heap.start);
        crate::descriptor::create_uav(null, dst_buf, null, &raw_uav, title_heap.start + 32);

        // Step 1: Write `49152 / 65535.0` into the 16-bit depth texture's
        // writable twin UAV in the same command list.
        let twin_slots = Slots::new(1);
        let twin_uav = View::Unordered(depth as usize, 0, Some([56, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
        twin_slots.make(0, &twin_uav);
        let write_twin = compile_cs(
            r#"
RWTexture2D<float> d : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    d[id.xy] = 49152.0 / 65535.0;
}
"#,
            WRITES,
        );

        let list = host.new_list().unwrap();
        let copies_before = crate::twin::COPIES.load(Ordering::Relaxed);
        readable(&list, &used(ResourceType::Uav), &twin_uav, false);
        run(&list, &twin_slots, &write_twin, 0, None, (8, 8));

        // Step 2: `State::bind` binds `hp.marks`, then `self.tables` makes
        // `depth` readable as SRV — running `Twin::copy`'s compute converter
        // and triggering `take_rebind()`, which must restore `hp.marks`.
        let mut state = State::default();
        state.set_heaps(&[heap]);
        state.set_table(true, 0, title_heap.start);
        assert!(state.bind(&list, &hp, true));
        assert!(
            crate::twin::COPIES.load(Ordering::Relaxed) > copies_before,
            "depth twin conversion ran during State::bind"
        );
        // SAFETY: open command list with compute pipeline and roots bound.
        unsafe { list.list.Dispatch(1, 1, 1) };
        list.close();
        host.execute(&[&list]);

        assert_eq!(
            host.log_messages(),
            None,
            "D3D12 debug layer error after depth-twin compute rebind"
        );
        // SAFETY: plain device health query.
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        // SAFETY: `pool_ptr` holds 2 pages of live tracked title memory.
        let bits = unsafe { ((pool_ptr + 0x1_0010) as *const u32).read_volatile() };
        let got = f32::from_bits(bits);
        assert!(
            (got - 49152.0 / 65535.0).abs() < 1e-6,
            "marked page 1 copied back converted 16-bit depth: {got} ({bits:#x})"
        );

        type Release = extern "system" fn(This) -> u32;
        let _ = crate::object::slot::<Release>(heap, 0x10)(heap);
        let _ = crate::object::slot::<Release>(dst_buf, 0x10)(dst_buf);
        let _ = crate::object::slot::<Release>(depth, 0x10)(depth);
    }

    /// Unordered-access-only 1D and 3D title textures (the colour grading
    /// bakes: a 4096 R32_FLOAT curve, a 64^3 RGBA16F table) keep what a
    /// dispatch writes through their unordered views, whole (a 3D view of
    /// every depth slice, -1), and a shader view reads it.
    #[test]
    fn unordered_1d_and_3d_textures_keep_their_writes() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(2);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();
        // Description words (dimension, width, height, depth | mips << 16,
        // format), the unordered view's and shader view's words, the
        // shaders' bodies, groups, a texel to check and its value.
        type Case = (
            [u32; 5],
            [u32; 10],
            [u32; 10],
            &'static str,
            &'static str,
            (u32, u32),
            [f32; 4],
        );
        let cases: [Case; 2] = [
            (
                [2, 4096, 1, 1 | 1 << 16, 41],
                [41, 2, 0, 0, 0, 0, 0, 0, 0, 0],
                [41, 2, 0x1688, 0, 0, 1, 0, 0, 0, 0],
                "RWTexture1D<float> o : register(u0); void put(uint3 p) { if (p.y == 0 && p.z == 0) o[p.x] = p.x * 0.25; }",
                "Texture1D<float4> t : register(t0); float4 get(uint3 p) { return t.Load(int2(p.y * 64 + p.x, 0)); }",
                (512, 1),
                [(2 * 64 + 7) as f32 * 0.25, 0.0, 0.0, 1.0],
            ),
            (
                [4, 64, 64, 64 | 1 << 16, 10],
                [10, 8, 0, 0, u32::MAX, 0, 0, 0, 0, 0],
                [10, 8, 0x1688, 0, 0, 1, 0, 0, 0, 0],
                "RWTexture3D<float4> o : register(u0); void put(uint3 p) { o[p] = float4(p, 1) / 64; }",
                "Texture3D<float4> t : register(t0); float4 get(uint3 p) { return t.Load(int4(p.x, p.y, 40, 0)); }",
                (8, 8),
                [7.0 / 64.0, 2.0 / 64.0, 40.0 / 64.0, 1.0 / 64.0],
            ),
        ];
        for (round, (d, uav, srv, put, get, groups, want)) in cases.into_iter().enumerate() {
            let address = title_memory(1 << 22);
            let words = [d[0], 0, 0, 0, d[1], 0, d[2], d[3], d[4], 1, 0, 0, 4, 0];
            let texture = texture_at_address(address, &words);
            let unordered = View::Unordered(texture as usize, 0, Some(uav));
            let shader = View::Shader(texture as usize, Some(srv));
            slots.make(0, &unordered);
            slots.make(1, &shader);
            let write = compile_cs(
                &format!(
                    "{put}\n[numthreads(8, 8, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) {{ for (uint z = 0; z < 64; z++) put(uint3(id.xy, z)); }}"
                ),
                WRITES,
            );
            let read = compile_cs(
                &format!(
                    "{get}\nRWByteAddressBuffer o : register(u1);\n[numthreads(8, 8, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) {{ o.Store4((id.y * 64 + id.x) * 16, asuint(get(id))); }}"
                ),
                READS,
            );
            let list = host.new_list().unwrap();
            readable(&list, &used(ResourceType::Uav), &unordered, false);
            run(&list, &slots, &write, 0, None, groups);
            readable(&list, &used(ResourceType::Srv), &shader, false);
            run(&list, &slots, &read, 1, Some(&out), (8, 8));
            list.close();
            host.execute(&[&list]);
            // SAFETY: inside the mapped output: texel (7, 2) of the read.
            let got = unsafe { (data.add((2 * 64 + 7) * 16) as *const [f32; 4]).read() };
            assert_eq!(got, want, "round {round}");
        }
    }

    #[path = "r16_volume_fixture.rs"]
    mod r16_volume_fixture;

    /// A texture written through an unordered view and copied into a title
    /// buffer (a read back) reaches the buffer's title memory once the
    /// submission has run (#50: the title waited on such a copy).
    #[test]
    fn a_texture_copied_to_a_buffer_reaches_title_memory() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(1);
        let address = title_memory(1 << 22);
        let words = [3, 0, 0, 0, 64, 0, 64, 1 | 1 << 16, 41, 1, 0, 0, 4, 0];
        let texture = texture_at_address(address, &words);
        let unordered = View::Unordered(texture as usize, 0, Some([41, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
        slots.make(0, &unordered);
        let write = compile_cs(
            "RWTexture2D<float> o : register(u0);\n[numthreads(8, 8, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) { o[id.xy] = id.x + id.y * 64; }",
            WRITES,
        );
        let dst = buffer(256 * 64);
        let list = host.new_list().unwrap();
        readable(&list, &used(ResourceType::Uav), &unordered, false);
        run(&list, &slots, &write, 0, None, (8, 8));
        let footprint = crate::resource::PlacedFootprint::new(0, 41, 64, 64, 256);
        let to = crate::list::CopyLocation::placed(dst, footprint);
        let from = crate::list::CopyLocation::whole(texture);
        crate::list::read_back(&list, &to, [0, 0, 0], &from, std::ptr::null());
        list.close();
        host.execute(&[&list]);
        let (bytes, _) = crate::resource::buffer_bytes(dst).unwrap();
        // SAFETY: inside the buffer: texel (7, 2) at a 256-byte pitch.
        let got = unsafe { (bytes.add(2 * 256 + 7 * 4) as *const f32).read() };
        assert_eq!(got, (7 + 2 * 64) as f32);
    }

    /// A structured view the title places off its buffer's elements (the
    /// culling constants at a ring position) is made over a copy of its own
    /// bytes; one on an element views the buffer's copy. Off a dword too:
    /// a view on a dword boundary is lowered to a raw view of the buffer's
    /// copy (`raw_structured_srv_align`, #1074).
    #[test]
    fn structured_views_off_their_buffers_elements_get_their_own_copy() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let src = buffer(1 << 16);
        let (bytes, _) = crate::resource::buffer_bytes(src).unwrap();
        let start = bytes as u64;
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        // Four 456-byte elements placed at `address` (resource and view
        // descriptions as the title passes them to device 0x230).
        let view = |address: u64| {
            let resource: [u32; 14] = [1, 0, 0, 0, 4 * 456, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
            let mut desc = [0u32; 16];
            desc[..10].copy_from_slice(&[0, 1, 5768, 0, 0, 0, 4, 456, 0, 0]);
            (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
            View::Placed(false, resource, desc)
        };
        let width = |address: u64| {
            let made = crate::descriptor::host::make_view(&view(address), at).expect("a view");
            // SAFETY: a live buffer.
            unsafe { made.GetDesc() }.Width
        };
        assert_eq!(
            width(start + 456),
            1 << 16,
            "on an element: the buffer's copy"
        );
        assert_ne!(
            width(start + 102),
            1 << 16,
            "off: a copy of its own bytes (in a shared buffer)"
        );
        let (copy, address, len) = crate::descriptor::host::view_copy(&view(start + 102)).unwrap();
        assert_eq!(
            (copy.range(), address, len),
            ((start + 102, 4 * 456), start + 102, 4 * 456)
        );
        drop(copy);
        // A slot made from the view holds its copy: after more than a
        // thousand other views' copies, draws still find (and refresh) the
        // copy the slot shows; rewritten, the old copy retires after GPU work.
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
            S_OK
        );
        let slots = crate::descriptor::heap(heap)
            .host()
            .expect("a host view heap");
        slots.make_at(0, &view(start + 102));
        let shown = std::sync::Arc::downgrade(
            &crate::descriptor::host::view_copy(&view(start + 102))
                .unwrap()
                .0,
        );
        for k in 1..1200 {
            if (102 + 4 * k) % 456 != 0 {
                crate::descriptor::host::view_copy(&view(start + 102 + 4 * k)).unwrap();
            }
        }
        let found = crate::descriptor::host::view_copy(&view(start + 102))
            .unwrap()
            .0;
        assert!(
            shown
                .upgrade()
                .is_some_and(|s| std::sync::Arc::ptr_eq(&s, &found)),
            "the slot's copy"
        );
        drop(found);
        let list = host.new_list().expect("retirement submission");
        list.close();
        crate::host::with_bury_lag(0, || {
            slots.make_null(0);
            host.execute(&[&list]);
        });
        crate::host::wait_for_releases();
        assert!(shown.upgrade().is_none(), "released after retirement");
    }

    /// With `TARPON_TYPED_AS_RAW=1`, a typed buffer view of title memory is
    /// a raw view of the title buffer's own copy wherever it starts (no
    /// texture buffer, no copy of its own), shader and unordered views
    /// alike, and its view-stride word says how the shader converts it.
    /// Without the switch nothing to check.
    #[test]
    fn typed_views_made_raw_are_their_buffers() {
        use tarpon_shader::emit::typed_raw::{
            VIEW_RAW_LAYOUT_SHIFT, VIEW_RAW_PHASE_SHIFT, VIEW_TYPED_RAW, layout,
        };
        if !tarpon_shader::emit::typed_as_raw() {
            eprintln!("typed views made raw: TARPON_TYPED_AS_RAW=1 is not set; nothing to check");
            return;
        }
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let src = buffer(1 << 16);
        let (bytes, _) = crate::resource::buffer_bytes(src).unwrap();
        let start = bytes as u64;
        let copy = crate::shadow::find(start, 1 << 16).expect("the buffer's copy");
        // SAFETY: a live buffer.
        let writable = unsafe { copy.buffer.GetDesc() }.Flags.0
            & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0
            != 0;
        // SAFETY: a plain CPU-side heap of one view.
        let cpu: ID3D12DescriptorHeap = unsafe {
            host.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 1,
                    ..Default::default()
                })
        }
        .unwrap();
        // SAFETY: a live heap.
        let at = unsafe { cpu.GetCPUDescriptorHandleForHeapStart() };
        let made = crate::descriptor::host::typed_raw_made();
        // R32_UINT 100 bytes in, R16G16B16A16_FLOAT 104 bytes in (off
        // a 16-byte boundary), R16_UINT 6 bytes in (off a dword): the
        // raw view starts on a dword under Wine, 16 bytes elsewhere,
        // and the phase is the rest.
        let align = if crate::under_wine() { 4 } else { 16 };
        for (format, offset, shape) in [
            (42, 100, layout::X32),
            (10, 104, layout::X16 + 3),
            (57, 6, layout::X16),
        ] {
            let phase = ((start + offset) % align) as u32;
            for uav in [false, true] {
                if uav && !writable {
                    continue;
                }
                let (buffer, own, bits) = crate::descriptor::host::typed_raw_for_tests(
                    format,
                    start + offset,
                    16,
                    uav,
                    at,
                )
                .expect("a typed view made raw");
                assert!(
                    buffer == copy.buffer && !own,
                    "format {format}: on the buffer's own copy"
                );
                assert_ne!(bits & VIEW_TYPED_RAW, 0);
                assert_eq!(
                    bits >> VIEW_RAW_PHASE_SHIFT & 0xF,
                    phase,
                    "format {format}: its phase"
                );
                assert_eq!(
                    bits >> VIEW_RAW_LAYOUT_SHIFT & 0xF,
                    shape,
                    "format {format}: its layout"
                );
            }
        }
        assert!(crate::descriptor::host::typed_raw_made() > made);
        // A title's placed typed view (R32_UINT, 16 elements, 100 bytes
        // in) through the standard path: the buffer's copy.
        let resource: [u32; 14] = [1, 0, 0, 0, 1 << 16, 0, 1, 1 | 1 << 16, 0, 1, 0, 1, 0, 0];
        let mut desc = [0u32; 16];
        desc[..10].copy_from_slice(&[42, 1, 5768, 0, 0, 0, 16, 0, 0, 0]);
        (desc[10], desc[11]) = (((start + 100) as u32), ((start + 100) >> 32) as u32);
        let view = View::Placed(false, resource, desc);
        let made = crate::descriptor::host::make_view(&view, at).expect("a view");
        // SAFETY: a live buffer.
        let width = unsafe { made.GetDesc() }.Width;
        assert_eq!(width, 1 << 16, "the buffer's copy");
        assert_ne!(
            crate::descriptor::host::stride_word(&view) & VIEW_TYPED_RAW,
            0
        );
        let (found, address, len) = crate::descriptor::host::view_copy(&view).unwrap();
        assert!(std::sync::Arc::ptr_eq(&found, &copy) && (address, len) == (start + 100, 64));
    }

    #[test]
    fn placed_unordered_textures_write_and_read_back_through_placed_views() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let slots = Slots::new(4);
        let _ = host.log_messages();
        let va1 = title_memory(1 << 20);
        let va2 = title_memory(1 << 20);
        let tex1_res = texture_words(8, 8, 28, 0, 4); // R8G8B8A8_UNORM + UAV
        let tex2_res = texture_words(8, 8, 29, 0, 4); // R8G8B8A8_UNORM_SRGB + UAV
        let placed_uav = |va: u64, res: [u32; 14], view_fmt: u32| {
            let mut desc = [0u32; 16];
            desc[0] = view_fmt;
            desc[1] = 4; // D3D12_UAV_DIMENSION_TEXTURE2D
            (desc[10], desc[11]) = (va as u32, (va >> 32) as u32);
            View::Placed(true, res, desc)
        };
        let uav1 = placed_uav(va1, tex1_res, 28);
        let srv1 = placed_view(va1, tex1_res);
        // DXGI_FORMAT_UNKNOWN (0) on sRGB + UAV resolves through view_format -> linear 28.
        let uav2 = placed_uav(va2, tex2_res, 0);
        let srv2 = placed_view(va2, tex2_res);
        slots.make(0, &uav1);
        slots.make(1, &srv1);
        slots.make(2, &uav2);
        slots.make(3, &srv2);

        let write = compile_cs(
            r#"
RWTexture2D<float4> outTex : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    outTex[id.xy] = float4((id.x + 1.0) / 8.0, (id.y + 1.0) / 8.0, 0.5, 1.0);
}
"#,
            WRITES,
        );
        let copy_srv_to_uav = compile_cs(
            r#"
Texture2D<float4> inTex : register(t0);
RWTexture2D<float4> outTex : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    outTex[id.xy] = inTex.Load(int3(id.xy, 0));
}
"#,
            &[Param::Table(&[srv(0, 1)]), Param::Table(&[uav(0, 1)])],
        );
        let read = compile_cs(READ, READS);
        let (out, data) = host.shared_buffer(64 * 64 * 16).unwrap();

        let list = host.new_list().unwrap();
        readable(&list, &used(ResourceType::Uav), &uav1, false);
        let tex1 = crate::resource::texture_at(va1, &tex1_res).unwrap();
        assert_eq!(
            list.transition(tex1, 0x8).map(|(_, before)| before),
            None,
            "placed UAV moved to UNORDERED_ACCESS"
        );
        run(&list, &slots, &write, 0, None, (1, 1));

        readable(&list, &used(ResourceType::Srv), &srv1, false);
        readable(&list, &used(ResourceType::Uav), &uav2, false);
        assert!(!crate::texture::title_written(
            &crate::resource::host_resource(tex1).unwrap()
        ));
        // SAFETY: an open list and live objects.
        unsafe {
            list.list.SetDescriptorHeaps(&[Some(slots.0.clone())]);
            list.list.SetComputeRootSignature(&copy_srv_to_uav.0);
            list.list.SetPipelineState(&copy_srv_to_uav.1);
            list.list.SetComputeRootDescriptorTable(0, slots.gpu(1));
            list.list.SetComputeRootDescriptorTable(1, slots.gpu(2));
            list.list.Dispatch(1, 1, 1);
        }

        readable(&list, &used(ResourceType::Srv), &srv2, false);
        run(&list, &slots, &read, 3, Some(&out), (1, 1));
        list.close();
        host.execute(&[&list]);

        for (x, y) in [(0usize, 0usize), (3, 5), (7, 7)] {
            // SAFETY: inside the mapped output buffer.
            let got = unsafe { (data.add((y * 64 + x) * 16) as *const [f32; 4]).read() };
            // `srv2` is R8G8B8A8_UNORM_SRGB, so reading back the UNORM bytes written
            // through `uav2` applies sRGB-to-linear decoding on R, G, B.
            let srgb_to_linear = |c: f32| {
                let u = (c * 255.0).round() / 255.0;
                if u <= 0.04045 {
                    u / 12.92
                } else {
                    ((u + 0.055) / 1.055).powf(2.4)
                }
            };
            let want = [
                srgb_to_linear((x as f32 + 1.0) / 8.0),
                srgb_to_linear((y as f32 + 1.0) / 8.0),
                srgb_to_linear(0.5),
                1.0,
            ];
            for ch in 0..4 {
                assert!(
                    (got[ch] - want[ch]).abs() < 0.015,
                    "texel ({x},{y}) ch {ch}: got {got:?}, want {want:?}"
                );
            }
        }
        assert_eq!(host.log_messages(), None);
    }

    #[test]
    fn explicit_and_placed_rgba8_textures_at_one_address_share_compute_writes() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        let null = std::ptr::null();
        let heap_desc: [u32; 8] = [0, 16, 1, 0, 0, 0, 0, 0];
        let mut raw_heap = null;
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        assert_eq!(
            crate::descriptor::create_heap(null, heap_desc.as_ptr().cast(), &iid, &mut raw_heap),
            S_OK
        );
        let title_heap = crate::descriptor::heap(raw_heap);
        let heap_host = title_heap.host().expect("a host view heap");
        let _ = host.log_messages();

        let write = compile_cs(
            r#"
RWTexture2D<unorm float4> outTex : register(u0);
[numthreads(2, 2, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    outTex[id.xy] = float4(64.0 / 255.0, 0.0, 1.0, 1.0);
}
"#,
            WRITES,
        );
        let read_bytes = compile_cs(
            r#"
Texture2D<unorm float4> inTex : register(t0);
RWByteAddressBuffer outBuf : register(u1);
[numthreads(2, 2, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint4 px = uint4(round(inTex.Load(int3(id.xy, 0)) * 255.0));
    outBuf.Store4((id.y * 2 + id.x) * 16, px);
}
"#,
            READS,
        );
        let (out, data) = host.shared_buffer(4 * 16).unwrap();

        // Four pairings at one guest address in a single command list:
        // 0: placed UAV -> placed SRV;
        // 1: explicit address-backed UAV -> placed SRV (same resource desc);
        // 2: placed SRV (`flags = 0`) mirrored before explicit UAV (`flags = 4`) upgrades host copy;
        // 3: explicit SRV (`flags = 0`) created before placed UAV (`flags = 4`) upgrades host copy.
        for case in 0..4u32 {
            let va = title_memory(1 << 20);
            let res_rw = texture_words(2, 2, 28, 0, 4);
            let res_ro = texture_words(2, 2, 28, 0, 0);
            let uav_slot = (2 * case) as u64;
            let srv_slot = uav_slot + 1;
            let uav_handle = title_heap.start + uav_slot * 32;
            let srv_handle = title_heap.start + srv_slot * 32;

            let mut placed_uav = [0u32; 16];
            placed_uav[0] = 28;
            placed_uav[1] = 4;
            (placed_uav[10], placed_uav[11]) = (va as u32, (va >> 32) as u32);

            let mut placed_srv = [0u32; 16];
            placed_srv[0] = 28;
            placed_srv[1] = 4;
            placed_srv[2] = 0x1688;
            placed_srv[5] = 1;
            (placed_srv[10], placed_srv[11]) = (va as u32, (va >> 32) as u32);

            let uav_words: [u32; 10] = [28, 4, 0, 0, 0, 0, 0, 0, 0, 0];
            let srv_words: [u32; 10] = [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];

            let mut kept_obj = std::ptr::null();
            match case {
                0 => {
                    crate::descriptor::create_placed_uav(null, &res_rw, &placed_uav, uav_handle);
                    crate::descriptor::create_placed_srv(null, &res_rw, &placed_srv, srv_handle);
                }
                1 => {
                    kept_obj = texture_at_address(va, &res_rw);
                    crate::descriptor::create_uav(null, kept_obj, null, &uav_words, uav_handle);
                    crate::descriptor::create_placed_srv(null, &res_rw, &placed_srv, srv_handle);
                }
                2 => {
                    crate::descriptor::create_placed_srv(null, &res_ro, &placed_srv, srv_handle);
                    // Pre-mirror the placed SRV before the explicit UAV upgrades the memory's host texture.
                    heap_host.mirror(srv_slot as u32, srv_handle, true).unwrap();
                    kept_obj = texture_at_address(va, &res_rw);
                    crate::descriptor::create_uav(null, kept_obj, null, &uav_words, uav_handle);
                }
                _ => {
                    kept_obj = texture_at_address(va, &res_ro);
                    crate::descriptor::create_srv(null, kept_obj, &srv_words, srv_handle);
                    crate::descriptor::create_placed_uav(null, &res_rw, &placed_uav, uav_handle);
                }
            }

            if case == 1 {
                let placed_v = crate::descriptor::view(srv_handle).unwrap();
                let Some(View::Shader(placed_r, _)) =
                    crate::descriptor::host::placed_texture(&placed_v)
                else {
                    panic!("expected placed texture view");
                };
                assert!(
                    std::sync::Arc::ptr_eq(
                        &crate::resource::host_copy(kept_obj).unwrap(),
                        &crate::resource::host_copy(placed_r as This).unwrap(),
                    ),
                    "case 1 placed SRV shares the explicit texture's host copy"
                );
            }

            // SAFETY: inside the mapped output buffer.
            unsafe { std::ptr::write_bytes(data, 0, 4 * 16) };

            let list = host.new_list().unwrap();
            let uav_view = heap_host.mirror(uav_slot as u32, uav_handle, true).unwrap();
            readable(&list, &used(ResourceType::Uav), &uav_view, false);
            // SAFETY: an open list and live objects.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
                list.list.SetComputeRootSignature(&write.0);
                list.list.SetPipelineState(&write.1);
                list.list
                    .SetComputeRootDescriptorTable(0, heap_host.gpu(uav_slot as u32));
                list.list.Dispatch(1, 1, 1);
            }

            let srv_view = heap_host.mirror(srv_slot as u32, srv_handle, true).unwrap();
            readable(&list, &used(ResourceType::Srv), &srv_view, false);
            // SAFETY: an open list and live objects.
            unsafe {
                list.list
                    .SetDescriptorHeaps(&[Some(heap_host.heap.clone())]);
                list.list.SetComputeRootSignature(&read_bytes.0);
                list.list.SetPipelineState(&read_bytes.1);
                list.list
                    .SetComputeRootDescriptorTable(0, heap_host.gpu(srv_slot as u32));
                list.list
                    .SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);

            for texel in 0..4usize {
                // SAFETY: inside the mapped output buffer.
                let got = unsafe { (data.add(texel * 16) as *const [u32; 4]).read() };
                assert_eq!(got, [64, 0, 255, 255], "case {case} texel {texel}");
            }
            assert_eq!(host.log_messages(), None, "case {case} D3D12 debug errors");
            let _ = kept_obj;
        }
    }

    #[test]
    fn bind_cache_switch_defaults_on_and_disables_with_zero() {
        use std::ffi::OsStr;
        assert!(bind_cache_enabled_value(None));
        assert!(bind_cache_enabled_value(Some(OsStr::new("1"))));
        assert!(!bind_cache_enabled_value(Some(OsStr::new("0"))));
    }

    #[test]
    fn set_targets_caches_keys_and_clears_on_host_state_lost() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let Ok(list) = host.new_list() else { return };
        let mut state = State::default();
        state.set_targets(&list, &[], 0);
        assert!(state.host_targets.is_some());
        let cached = state.host_targets.clone();
        state.set_targets(&list, &[], 0);
        assert_eq!(state.host_targets, cached);
        state.host_state_lost();
        assert!(state.host_targets.is_none());
        list.close();
    }

    /// Direct root CBV/SRV/UAV bindings (`stage.root_cbvs`, `stage.root_srvs`,
    /// `stage.root_uavs`) bind zeroed/sink host buffers instead of leaving
    /// `0x0` or a previous dispatch's stale GPU VA bound when a slot is null,
    /// unset, or outside committed title memory, and shader writes into a null
    /// root UAV never corrupt the shared zero-read fallback buffer.
    #[test]
    fn null_and_unmapped_direct_root_views_bind_safe_fallbacks() {
        use tarpon_shader::emit::{Options, emit_with};
        use tarpon_shader::native::{ComputeIo, HwStage, NativeProgram, StageIo};
        use tarpon_shader::{Container, io, ir, resource, structure};

        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };

        const DIRECT_ROOT_HLSL: &str = r#"
cbuffer RootCbv : register(b0) { uint4 cbv_words; };
StructuredBuffer<uint> root_srv : register(t0);
RWByteAddressBuffer sink_uav : register(u0);
RWByteAddressBuffer out_uav : register(u1);
[numthreads(1, 1, 1)]
void main() {
    uint sum = cbv_words.x + root_srv[0];
    sink_uav.Store(0, 0xdeadbeefu);
    out_uav.Store(0, sum ^ 0x5a5a0000u);
}
"#;
        let params = [
            Param::Cbv {
                register: 0,
                space: 0,
            },
            Param::Srv {
                register: 0,
                space: 0,
            },
            Param::Uav { register: 0 },
            Param::Uav { register: 1 },
        ];
        let (root, pso) =
            crate::compute::pipeline(DIRECT_ROOT_HLSL, s!("direct_roots"), 0, &params)
                .expect("direct root view test pipeline");

        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 4,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [1, 1, 1],
            }),
            code: 0xBF81_0000u32.to_le_bytes().to_vec(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        let host_shader = emit_with(
            &Container { parts: Vec::new() },
            &native,
            &p,
            &st,
            &io,
            &res,
            Options::default(),
        )
        .unwrap();
        let shader = crate::pipeline::Shader::for_test(
            "compute",
            crate::pipeline::Translated {
                host: host_shader,
                used: Vec::new(),
                used_written: Vec::new(),
                write_unknown: true,
                threads: None,
            },
        );
        let hp = HostPipeline {
            compute: true,
            mesh: false,
            pso,
            root,
            stages: vec![crate::pipeline::host::Stage {
                shader,
                user_data: None,
                root_cbvs: vec![(0, 0)],
                root_srvs: vec![(1, 1)],
                root_uavs: vec![(2, 2), (3, 3)],
                memory: None,
                memory_dirty: None,
                memory_stores: false,
                view_addresses: None,
            }],
            rectangles: false,
            slots: 0,
            inputs: Vec::new(),
            name: "direct_roots_test".into(),
            marks: None,
        };

        let cbv_buf = buffer(256);
        let srv_buf = buffer(256);
        let uav_sink_valid = buffer(256);
        let out1 = buffer(256);
        let out2 = buffer(256);
        let out3 = buffer(256);
        let (cbv_ptr, _) = crate::resource::buffer_bytes(cbv_buf).unwrap();
        let (srv_ptr, _) = crate::resource::buffer_bytes(srv_buf).unwrap();
        let (sink_ptr, _) = crate::resource::buffer_bytes(uav_sink_valid).unwrap();
        let (out1_ptr, _) = crate::resource::buffer_bytes(out1).unwrap();
        let (out2_ptr, _) = crate::resource::buffer_bytes(out2).unwrap();
        let (out3_ptr, _) = crate::resource::buffer_bytes(out3).unwrap();

        // SAFETY: inside our 256-byte title buffers.
        unsafe {
            cbv_ptr.cast::<u32>().write_volatile(0x0011_0022);
            srv_ptr.cast::<u32>().write_volatile(0x0033_0044);
            sink_ptr.cast::<u32>().write_volatile(0);
            out1_ptr.cast::<u32>().write_volatile(0);
            out2_ptr.cast::<u32>().write_volatile(0);
            out3_ptr.cast::<u32>().write_volatile(0);
        }

        let list = host.new_list().unwrap();
        let mut state = State::default();

        // Dispatch 1: valid non-zero CBV, SRV, and UAVs bind title shadow VAs.
        state.set_view(true, 0, cbv_ptr as u64);
        state.set_view(true, 1, srv_ptr as u64);
        state.set_view(true, 2, sink_ptr as u64);
        state.set_view(true, 3, out1_ptr as u64);
        assert!(state.bind(&list, &hp, true));
        // SAFETY: bound compute pipeline and root views on open `list`.
        unsafe { list.list.Dispatch(1, 1, 1) };

        // Dispatch 2 on the same command list: slot 0 = null (`0`), slot 1 =
        // invalid address (`0x1000`), slot 2 = null UAV (`0`). Without the fix,
        // `continue;` left Dispatch 1's `cbv_buf` / `srv_buf` / `uav_sink_valid`
        // VAs bound (or faulted on `0x0`).
        state.set_view(true, 0, 0);
        state.set_view(true, 1, 0x1000);
        state.set_view(true, 2, 0);
        state.set_view(true, 3, out2_ptr as u64);
        assert!(state.bind(&list, &hp, true));
        // SAFETY: fallback buffers bound on open `list`.
        unsafe { list.list.Dispatch(1, 1, 1) };

        // Dispatch 3: unset slot 0 (`State::default()`), out-of-user-space
        // slot 1 (`1 << 47`), unset slot 2 -> `zero_root_read` must still read
        // 0 despite Dispatch 2 writing `0xdeadbeef` to `sink_root_uav`.
        let mut fresh_state = State::default();
        fresh_state.set_view(true, 1, 1u64 << 47);
        fresh_state.set_view(true, 3, out3_ptr as u64);
        assert!(fresh_state.bind(&list, &hp, true));
        // SAFETY: fallback buffers bound on open `list`.
        unsafe { list.list.Dispatch(1, 1, 1) };

        list.close();
        host.execute(&[&list]);

        // SAFETY: `execute` waited for the GPU fence and completed copy-back.
        unsafe {
            assert_eq!(
                out1_ptr.cast::<u32>().read_volatile(),
                (0x0011_0022 + 0x0033_0044) ^ 0x5a5a_0000,
                "valid direct root views ran"
            );
            assert_eq!(
                sink_ptr.cast::<u32>().read_volatile(),
                0xdead_beef,
                "Dispatch 2 did not overwrite Dispatch 1's UAV after slot 2 became null, and Dispatch 1 wrote 0xdeadbeef"
            );
            assert_eq!(
                out2_ptr.cast::<u32>().read_volatile(),
                0x5a5a_0000,
                "null CBV + unmapped SRV read zeros instead of stale Dispatch 1 VAs"
            );
            assert_eq!(
                out3_ptr.cast::<u32>().read_volatile(),
                0x5a5a_0000,
                "null UAV writes into sink_root_uav never corrupt zero_root_read"
            );
        }
        assert_eq!(host.log_messages(), None, "no D3D12 debug errors");
    }

    fn local_memo_counts() -> [u64; MEMO_COUNTERS] {
        MEMO_LOCAL.with_borrow(|(c, _)| c.0)
    }

    #[test]
    fn table_memo_mode_parsing() {
        use std::ffi::OsStr;
        assert_eq!(table_memo_mode_value(None), 0);
        assert_eq!(table_memo_mode_value(Some(OsStr::new("0"))), 0);
        assert_eq!(table_memo_mode_value(Some(OsStr::new(""))), 0);
        assert_eq!(table_memo_mode_value(Some(OsStr::new("invalid"))), 0);
        assert_eq!(table_memo_mode_value(Some(OsStr::new("1"))), 1);
        assert_eq!(table_memo_mode_value(Some(OsStr::new("2"))), 2);
        assert_eq!(table_memo_mode_value(Some(OsStr::new("verify"))), 2);
    }

    #[test]
    fn table_memo_skips_repeat_entries_and_verifies_zero_mismatches() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().expect("host command list");
        let p = crate::watch::tests::pool(1);
        let buf = buffer_at_address(p as u64, crate::watch::PAGE as u64);
        let tex_mem = crate::watch::tests::pool(1) as u64;
        let tex = texture_at_address(tex_mem, &texture_words(32, 32, 28, 0x100, 0));
        let (heap_raw, title_heap, _heap_host) = view_heap(8);

        let slot0 = title_heap.start;
        let slot1 = title_heap.start + 32;
        let cbv_desc: [u32; 4] = [p as u32, (p as u64 >> 32) as u32, 256, 0];
        crate::descriptor::create_cbv(std::ptr::null(), &cbv_desc, slot0);
        crate::descriptor::create_srv(std::ptr::null(), tex, std::ptr::null(), slot1);

        let mut state = State::default();
        state.set_heaps(&[heap_raw]);
        state.set_table(false, 0, title_heap.start);
        state.depth = tex as usize;

        let u_cbv = used(ResourceType::Cbv);
        let u_srv = UsedResource {
            table_offset_dwords: 8,
            ..used(ResourceType::Srv)
        };

        // Verify mode (=2): repeat hits run the full path and must report 0
        // epoch, deferred-step, or tested-depth mismatches.
        {
            let _guard = TableMemoGuard::set(2);
            flush_memo_local();
            let prev = TESTED_DEPTH.with(|d| d.replace((tex as usize, false)));

            state.table_entry(&list, &u_cbv, false, false);
            let epoch_after_cbv = list.epoch();
            let steps_after_cbv = list.deferred_steps();
            state.table_entry(&list, &u_cbv, false, false);
            assert_eq!(list.epoch(), epoch_after_cbv);
            assert_eq!(list.deferred_steps(), steps_after_cbv);

            state.table_entry(&list, &u_srv, false, false);
            assert!(
                TESTED_DEPTH.with(std::cell::Cell::get).1,
                "first SRV read marks tested depth"
            );
            let epoch_after_srv = list.epoch();
            let steps_after_srv = list.deferred_steps();
            TESTED_DEPTH.with(|d| d.set((tex as usize, false)));
            state.table_entry(&list, &u_srv, false, false);
            assert!(
                TESTED_DEPTH.with(std::cell::Cell::get).1,
                "verified SRV hit preserves tested depth"
            );
            assert_eq!(list.epoch(), epoch_after_srv);
            assert_eq!(list.deferred_steps(), steps_after_srv);

            let c = local_memo_counts();
            assert_eq!(c[0], 4, "4 lookups");
            assert_eq!(c[1], 2, "2 verify-mode hits");
            assert_eq!(c[2], 0, "0 verify epoch mismatches");
            assert_eq!(c[3], 0, "0 verify deferred_steps mismatches");
            assert_eq!(c[4], 0, "0 verify depth mismatches");
            TESTED_DEPTH.with(|d| d.set(prev));
        }

        // Active skip mode (=1): hits return immediately while preserving
        // `TESTED_DEPTH`.
        {
            let _guard = TableMemoGuard::set(1);
            flush_memo_local();
            let prev = TESTED_DEPTH.with(|d| d.replace((tex as usize, false)));
            let epoch_before = list.epoch();
            let steps_before = list.deferred_steps();

            state.table_entry(&list, &u_srv, false, false);
            assert!(
                TESTED_DEPTH.with(std::cell::Cell::get).1,
                "active skip hit must restore tested depth flag"
            );
            assert_eq!(list.epoch(), epoch_before);
            assert_eq!(list.deferred_steps(), steps_before);

            let c = local_memo_counts();
            assert_eq!(c[0], 1, "1 lookup");
            assert_eq!(c[1], 1, "1 active skip hit");
            TESTED_DEPTH.with(|d| d.set(prev));
        }

        list.close();
        assert!(
            // SAFETY: plain device health query.
            unsafe { host.device.GetDeviceRemovedReason() }.is_ok(),
            "host device must stay alive"
        );
        crate::shadow::unregister(buf as usize, p as u64);
        let release = crate::object::slot::<extern "system" fn(This) -> u32>;
        assert_eq!(release(tex, 0x10)(tex), 0);
        assert_eq!(release(buf, 0x10)(buf), 0);
        assert_eq!(release(heap_raw, 0x10)(heap_raw), 0);
    }

    /// A culling dispatch writes the records of the indirect executions after
    /// it through a table's unordered view, then again before the next
    /// ones: the second write ends the clamp group the first executions
    /// opened (`TARPON_CLAMP_GROUPS`), as its preparation declares it, with
    /// the table memo off and on (`TARPON_TABLE_MEMO=1`: it remembers no
    /// buffer's unordered view, so every such write is declared again).
    #[test]
    fn a_culling_write_through_a_table_ends_the_clamp_group_memo_or_not() {
        let Some(host) = crate::host::host() else {
            return;
        };
        assert!(
            crate::indirect::group_available(),
            "the group pass compiles"
        );
        let p = crate::watch::tests::pool(1);
        let buf = buffer_at_address(p as u64, crate::watch::PAGE as u64);
        let (heap_raw, title_heap, _heap_host) = view_heap(8);
        // A raw view of 64 words at 4 KiB into the buffer: the records.
        let uav_desc: [u32; 10] = [39, 1, 1024, 0, 64, 0, 0, 0, 1, 0];
        crate::descriptor::create_uav(
            std::ptr::null(),
            buf,
            std::ptr::null(),
            &uav_desc,
            title_heap.start,
        );
        let record = p as u64 + 4096;
        let shadow = crate::shadow::find(record, 16).expect("the buffer's copy");
        let u_uav = used(ResourceType::Uav);
        for memo in [0, 1] {
            let _guard = TableMemoGuard::set(memo);
            let list = host.new_list().unwrap();
            let mut state = State::default();
            state.set_heaps(&[heap_raw]);
            state.set_table(true, 0, title_heap.start);
            let seat = |list: &HostList| {
                let at = shadow.gpu(record);
                let (seat, opened) = list
                    .clamp_group_seat((&shadow.buffer, at), (record, 16), Vec::new)
                    .expect("a seat");
                list.clamp_group_join(&seat, at, (0, 16)).expect("a place");
                opened
            };
            // The culling dispatch, then two draws.
            state.table_entry(&list, &u_uav, true, true);
            assert!(
                list.clamp_blocker(record, 16, None).is_some(),
                "memo {memo}: out of the prelude"
            );
            assert!(seat(&list), "memo {memo}: the first draw opens a pass");
            assert!(!seat(&list), "memo {memo}: the next joins it");
            // The culling dispatch again over the same records, then a draw.
            state.table_entry(&list, &u_uav, true, true);
            assert!(
                seat(&list),
                "memo {memo}: a draw after the second write gets a pass of its own"
            );
            list.close();
        }
        crate::shadow::unregister(buf as usize, p as u64);
        let release = crate::object::slot::<extern "system" fn(This) -> u32>;
        assert_eq!(release(buf, 0x10)(buf), 0);
        assert_eq!(release(heap_raw, 0x10)(heap_raw), 0);
        assert_eq!(host.log_messages(), None);
    }

    /// With `TARPON_TABLE_MEMO=1`, a table entry holding a shader view of
    /// no resource (a null view) is remembered with no texture (its host
    /// texture generation is not read through resource 0), and the entry
    /// stands on the next draw.
    #[test]
    fn table_memo_takes_a_null_shader_view() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().expect("host command list");
        let (heap_raw, title_heap, _heap_host) = view_heap(8);
        let srv: [u32; 10] = [28, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
        crate::descriptor::create_srv(std::ptr::null(), std::ptr::null(), &srv, title_heap.start);
        assert!(
            matches!(
                crate::descriptor::view(title_heap.start).as_deref(),
                Some(View::Shader(0, _))
            ),
            "a null shader view in the slot"
        );
        assert_eq!(
            crate::resource::host_gen(std::ptr::null()),
            0,
            "no resource, no host texture"
        );
        let mut state = State::default();
        state.set_heaps(&[heap_raw]);
        state.set_table(false, 0, title_heap.start);
        let u_srv = used(ResourceType::Srv);
        let _guard = TableMemoGuard::set(1);
        flush_memo_local();
        state.table_entry(&list, &u_srv, false, false);
        state.table_entry(&list, &u_srv, false, false);
        let c = local_memo_counts();
        assert_eq!((c[0], c[5]), (2, 1), "looked up twice, missed once");
        list.close();
        let release = crate::object::slot::<extern "system" fn(This) -> u32>;
        assert_eq!(release(heap_raw, 0x10)(heap_raw), 0);
    }

    #[test]
    fn table_memo_invalidates_on_descriptor_change_epoch_bump_stores_and_reset() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().expect("host command list");
        let p = crate::watch::tests::pool(1);
        let buf = buffer_at_address(p as u64, crate::watch::PAGE as u64);
        let (heap_raw, title_heap, _heap_host) = view_heap(8);

        let slot0 = title_heap.start;
        let cbv_a: [u32; 4] = [p as u32, (p as u64 >> 32) as u32, 256, 0];
        let cbv_b: [u32; 4] = [p as u32, (p as u64 >> 32) as u32, 512, 0];
        crate::descriptor::create_cbv(std::ptr::null(), &cbv_a, slot0);

        let mut state = State::default();
        state.set_heaps(&[heap_raw]);
        state.set_table(false, 0, title_heap.start);
        let u_cbv = used(ResourceType::Cbv);

        let _guard = TableMemoGuard::set(1);
        flush_memo_local();

        // Initial miss + repeat hit.
        state.table_entry(&list, &u_cbv, false, false);
        state.table_entry(&list, &u_cbv, false, false);
        let c = local_memo_counts();
        assert_eq!((c[0], c[1], c[5]), (2, 1, 1), "first miss then hit");

        // (a) Descriptor bytes change at the same handle -> miss, including ABA
        // restoration back to `cbv_a`.
        crate::descriptor::create_cbv(std::ptr::null(), &cbv_b, slot0);
        state.table_entry(&list, &u_cbv, false, false);
        let c = local_memo_counts();
        assert_eq!(
            (c[0], c[1], c[5]),
            (3, 1, 2),
            "changed descriptor bytes miss"
        );
        state.table_entry(&list, &u_cbv, false, false);
        assert_eq!(
            local_memo_counts()[1],
            2,
            "updated descriptor hits on repeat"
        );
        crate::descriptor::create_cbv(std::ptr::null(), &cbv_a, slot0);
        state.table_entry(&list, &u_cbv, false, false);
        let c = local_memo_counts();
        assert_eq!(
            (c[0], c[1], c[5]),
            (5, 2, 3),
            "ABA descriptor restoration misses"
        );

        // (b) `list.deferred_epoch()` bump (e.g., deferred copy) -> epoch miss.
        let src = [0x5Au8; 16];
        list.defer_copy(p as *mut u8, src.as_ptr(), src.len());
        state.table_entry(&list, &u_cbv, false, false);
        let c = local_memo_counts();
        assert_eq!(c[6], 1, "deferred_epoch bump causes epoch miss");
        assert_eq!(c[1], 2, "no hit after deferred copy");

        // (c) Texture-only `list.epoch()` bump does NOT invalidate buffer CBVs.
        list.changed_something();
        state.table_entry(&list, &u_cbv, false, false);
        let c = local_memo_counts();
        assert_eq!(c[1], 3, "texture-only epoch bump preserves CBV memo hit");

        // (d) `State::reset` & `HostList::reset` clear `entry_memo` and bump epochs.
        assert!(!state.entry_memo.is_empty());
        let epoch_before_reset = list.epoch();
        let def_epoch_before_reset = list.deferred_epoch();
        state.reset(std::ptr::null());
        list.close();
        list.reset();
        assert!(
            state.entry_memo.is_empty(),
            "State::reset clears entry_memo"
        );
        assert_ne!(
            list.epoch(),
            epoch_before_reset,
            "HostList::reset advances epoch"
        );
        assert_ne!(
            list.deferred_epoch(),
            def_epoch_before_reset,
            "HostList::reset advances deferred_epoch"
        );

        state.set_heaps(&[heap_raw]);
        state.set_table(false, 0, title_heap.start);
        state.table_entry(&list, &u_cbv, false, false);
        assert_eq!(local_memo_counts()[1], 3, "post-reset call misses cleanly");

        list.close();
        assert!(
            // SAFETY: plain device health query.
            unsafe { host.device.GetDeviceRemovedReason() }.is_ok(),
            "host device must stay alive"
        );
        crate::shadow::unregister(buf as usize, p as u64);
        let release = crate::object::slot::<extern "system" fn(This) -> u32>;
        assert_eq!(release(buf, 0x10)(buf), 0);
        assert_eq!(release(heap_raw, 0x10)(heap_raw), 0);
    }

    #[test]
    fn table_memo_hits_for_read_only_entries_and_never_skips_writable_uav() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().expect("host command list");
        let p = crate::watch::tests::pool(1);
        let buf = buffer_at_address(p as u64, crate::watch::PAGE as u64);
        let tex_mem = crate::watch::tests::pool(1) as u64;
        let tex = texture_at_address(tex_mem, &texture_words(32, 32, 28, 0x100, 0));
        let (view_heap_raw, view_title_heap, _view_host) = view_heap(8);

        // Create a shader-visible sampler heap alongside the view heap.
        let null = std::ptr::null();
        let sampler_heap_desc: [u32; 8] = [1, 8, 1, 0, 0, 0, 0, 0];
        let mut sampler_heap_raw = null;
        let iid = crate::object::guid(
            0x8efb471d,
            0x616c,
            0x4f49,
            [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
        );
        assert_eq!(
            crate::descriptor::create_heap(
                null,
                sampler_heap_desc.as_ptr().cast(),
                &iid,
                &mut sampler_heap_raw
            ),
            S_OK
        );
        let sampler_title_heap = crate::descriptor::heap(sampler_heap_raw);

        let slot_cbv = view_title_heap.start;
        let slot_srv = view_title_heap.start + 32;
        let slot_uav = view_title_heap.start + 64;
        let slot_smp = sampler_title_heap.start;

        let cbv_desc: [u32; 4] = [p as u32, (p as u64 >> 32) as u32, 256, 0];
        let uav_desc: [u32; 10] = [39, 1, 0, 0, 64, 0, 0, 0, 1, 0];
        // Valid D3D12_SAMPLER_DESC: Filter=MIN_MAG_MIP_LINEAR (21),
        // AddressU/V/W=CLAMP (3; 0 is invalid and removes the WARP device with
        // DXGI_ERROR_DEVICE_REMOVED), MipLODBias=0, MaxAnisotropy=1,
        // ComparisonFunc=NEVER (1), BorderColor=[0; 4], MinLOD=0, MaxLOD=FLT_MAX.
        let sampler_desc: [u32; 13] = [21, 3, 3, 3, 0, 1, 1, 0, 0, 0, 0, 0, 0x7f7f_ffff];
        crate::descriptor::create_cbv(null, &cbv_desc, slot_cbv);
        crate::descriptor::create_srv(null, tex, std::ptr::null(), slot_srv);
        crate::descriptor::create_uav(null, buf, null, &uav_desc, slot_uav);
        crate::descriptor::create_sampler(null, &sampler_desc, slot_smp);

        let mut state = State::default();
        state.set_heaps(&[view_heap_raw, sampler_heap_raw]);
        state.set_table(false, 0, view_title_heap.start);
        state.set_table(false, 1, sampler_title_heap.start);

        let used_all = [
            used(ResourceType::Cbv),
            UsedResource {
                table_offset_dwords: 8,
                ..used(ResourceType::Srv)
            },
            UsedResource {
                table_offset_dwords: 16,
                ..used(ResourceType::Uav)
            },
            UsedResource {
                slot: 1,
                table_offset_dwords: 0,
                ..used(ResourceType::Sampler)
            },
        ];

        // (1) Read-only entries (CBV, SRV, read-only UAV, Sampler) all memoize
        // and verify with 0 mismatches when `writes == false`.
        {
            let _guard = TableMemoGuard::set(2);
            flush_memo_local();
            let ro = [false, false, false, false];
            state.tables(&list, &used_all, &ro, false, &[], false, false);
            let steps_after_first = list.deferred_steps();
            state.tables(&list, &used_all, &ro, false, &[], false, false);
            assert_eq!(
                list.deferred_steps(),
                steps_after_first,
                "read-only repeat adds no deferred steps"
            );
            let c = local_memo_counts();
            assert_eq!(c[0], 8, "4 entries x 2 calls = 8 lookups");
            assert_eq!(c[1], 4, "all 4 read-only entries hit on repeat");
            assert_eq!((c[2], c[3], c[4]), (0, 0, 0), "zero verify mismatches");
            assert_eq!(c[8], 0, "all 4 read-only entries memoized");
        }

        // (2) Active skip mode: read-only entries hit and skip; writable UAV
        // (`writes == true`) NEVER skips and records `Step::GpuWrite` every time
        // even though the same UAV handle was just memoized as read-only!
        {
            let _guard = TableMemoGuard::set(1);
            flush_memo_local();
            let rw = [false, false, true, false];
            let steps_before = list.deferred_steps();
            state.tables(&list, &used_all, &rw, false, &[], false, false);
            let steps_after_rw1 = list.deferred_steps();
            assert!(
                steps_after_rw1 > steps_before,
                "writable UAV must record a GPU write step on first write"
            );
            state.tables(&list, &used_all, &rw, false, &[], false, false);
            let steps_after_rw2 = list.deferred_steps();
            assert!(
                steps_after_rw2 > steps_after_rw1,
                "writable UAV must never skip and must record a GPU write step on repeat"
            );
            let c = local_memo_counts();
            // Only the 3 non-writing entries (CBV, SRV, Sampler) hit memo (x2 = 6).
            assert_eq!(
                c[0], 6,
                "writable UAV bypasses memo; 3 non-UAV entries looked up twice"
            );
            assert_eq!(c[1], 6, "all 3 non-UAV entries hit in active skip mode");

            // (3) Even when `write_unknown == true`, CBV/SRV/Sampler still memoize
            // while UAVs conservatively bypass memo and record GPU writes.
            let steps_before_unk = list.deferred_steps();
            state.tables(&list, &used_all, &[], true, &[], false, false);
            assert!(
                list.deferred_steps() > steps_before_unk,
                "write_unknown forces UAV write step"
            );
            let c = local_memo_counts();
            assert_eq!(
                c[0], 9,
                "CBV/SRV/Sampler still looked up under write_unknown"
            );
            assert_eq!(c[1], 9, "CBV/SRV/Sampler still hit under write_unknown");
        }

        list.close();
        // validation removals immediately rather than poisoning later tests.
        assert!(
            // SAFETY: plain device health query; catches WARP CreateSampler/view
            unsafe { host.device.GetDeviceRemovedReason() }.is_ok(),
            "host device must stay alive"
        );
        crate::shadow::unregister(buf as usize, p as u64);
        let release = crate::object::slot::<extern "system" fn(This) -> u32>;
        assert_eq!(release(tex, 0x10)(tex), 0);
        assert_eq!(release(buf, 0x10)(buf), 0);
        assert_eq!(release(view_heap_raw, 0x10)(view_heap_raw), 0);
        assert_eq!(release(sampler_heap_raw, 0x10)(sampler_heap_raw), 0);
    }

    #[test]
    fn table_memo_per_texture_transition_invalidation() {
        const COPY_SOURCE: u32 = 0x800;
        const RENDER_TARGET: u32 = 0x4;

        let Some(host) = crate::host::host() else {
            return;
        };
        let list = host.new_list().expect("host command list");
        let mem_a = crate::watch::tests::pool(1) as u64;
        let mem_b = crate::watch::tests::pool(1) as u64;
        // Flags = 1 (ALLOW_RENDER_TARGET) so both can transition cleanly.
        let tex_a = texture_at_address(mem_a, &texture_words(32, 32, 28, 0x100, 1));
        let tex_b = texture_at_address(mem_b, &texture_words(32, 32, 28, 0x100, 1));
        let (heap_raw, title_heap, _heap_host) = view_heap(8);

        let slot_a = title_heap.start;
        crate::descriptor::create_srv(std::ptr::null(), tex_a, std::ptr::null(), slot_a);

        let mut state = State::default();
        state.set_heaps(&[heap_raw]);
        state.set_table(false, 0, title_heap.start);
        let u_a = used(ResourceType::Srv);

        // First call populates memo for `tex_a` in SHADER_RESOURCE.
        {
            let _guard = TableMemoGuard::set(2);
            flush_memo_local();
            state.table_entry(&list, &u_a, false, false);
            assert_eq!(local_memo_counts()[0], 1);
            assert_eq!(local_memo_counts()[1], 0);

            // Transition unrelated `tex_b` twice (first use inserts, second transitions
            // and bumps `list.epoch()` + `tex_b.transition_gen()`, NOT `tex_a`).
            crate::list::ensure_state(&list, tex_b, RENDER_TARGET);
            let epoch_before_b = list.epoch();
            crate::list::ensure_state(&list, tex_b, COPY_SOURCE);
            assert_ne!(
                list.epoch(),
                epoch_before_b,
                "transitioning unrelated tex_b advances list.epoch()"
            );

            // `tex_a` must STILL hit in verify mode with 0 epoch/step/depth mismatches!
            state.table_entry(&list, &u_a, false, false);
            let c = local_memo_counts();
            assert_eq!(c[0], 2, "2 lookups");
            assert_eq!(c[1], 1, "unrelated tex_b transition preserves tex_a hit");
            assert_eq!((c[2], c[3], c[4]), (0, 0, 0), "0 verify mismatches");
            assert_eq!(c[6], 0, "0 transition/epoch misses");
        }

        // Now test active skip mode (=1): another unrelated transition on `tex_b`
        // preserves `tex_a`'s hit, while transitioning `tex_a` itself invalidates it.
        {
            let _guard = TableMemoGuard::set(1);
            flush_memo_local();

            crate::list::ensure_state(&list, tex_b, RENDER_TARGET);
            state.table_entry(&list, &u_a, false, false);
            let c = local_memo_counts();
            assert_eq!(c[0], 1, "1 lookup");
            assert_eq!(
                c[1], 1,
                "active skip hit survives unrelated tex_b transition"
            );

            // Transition `tex_a` itself -> must invalidate `tex_a`'s memo entry!
            crate::list::ensure_state(&list, tex_a, COPY_SOURCE);
            let epoch_before_rebind = list.epoch();
            state.table_entry(&list, &u_a, false, false);
            assert_ne!(
                list.epoch(),
                epoch_before_rebind,
                "re-binding tex_a after miss transitions tex_a back to SHADER_RESOURCE"
            );
            let c = local_memo_counts();
            assert_eq!(c[0], 2, "2 lookups");
            assert_eq!(c[1], 1, "tex_a transition causes miss");
            assert_eq!(c[6], 1, "tex_a transition counted as transition/epoch miss");

            // Repeat bind of `tex_a` hits again now that it is back in SHADER_RESOURCE.
            state.table_entry(&list, &u_a, false, false);
            let c = local_memo_counts();
            assert_eq!(c[0], 3, "3 lookups");
            assert_eq!(
                c[1], 2,
                "tex_a hits again after re-entering SHADER_RESOURCE"
            );
        }

        list.close();
        assert!(
            // SAFETY: plain device health query.
            unsafe { host.device.GetDeviceRemovedReason() }.is_ok(),
            "host device must stay alive"
        );
        let release = crate::object::slot::<extern "system" fn(This) -> u32>;
        assert_eq!(release(tex_a, 0x10)(tex_a), 0);
        assert_eq!(release(tex_b, 0x10)(tex_b), 0);
        assert_eq!(release(heap_raw, 0x10)(heap_raw), 0);
    }

    fn run_shadow_preserve_gpu_write_repro(p: usize, len: usize) {
        let _keep = crate::shadow::KeepGuard::enable();
        let Some(host) = crate::host::host() else {
            return;
        };
        // SAFETY: committed buffer of `len` bytes.
        unsafe {
            (p as *mut u32).write_volatile(0x1111_1111);
            ((p + 0x200) as *mut u32).write_volatile(0x2222_2222);
        }
        let buf = buffer_at_address(p as u64, len as u64);
        let copy = crate::shadow::find(p as u64, len as u64).expect("shadow copy");
        assert!(
            !copy.is_aliased(),
            "test requires a non-aliased shadow buffer"
        );
        let (out_buf, out_data) = host.shared_buffer(256).expect("output buffer");
        // SAFETY: live output buffer.
        let out_gpu = unsafe { out_buf.GetGPUVirtualAddress() };
        // SAFETY: inside mapped output buffer.
        unsafe { std::ptr::write_bytes(out_data, 0, 256) };

        let writer = compile_cs(
            r#"
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() { dst.Store(0, 0xDEADBEEFu); }
"#,
            &[Param::Uav { register: 0 }],
        );
        let reader = compile_cs(
            r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(1, 1, 1)]
void main() {
    dst.Store(0, src.Load(0));
    dst.Store(4, src.Load(0x200));
}
"#,
            &[
                Param::Srv {
                    register: 0,
                    space: 0,
                },
                Param::Uav { register: 0 },
            ],
        );

        // Submission 1: initial refresh uploads CPU values, then GPU writes
        // 0xDEADBEEF to word 0 (kept in shadow, not copied back to CPU).
        let list1 = host.new_list().unwrap();
        copy.refresh(&list1, p as u64, len as u64);
        // SAFETY: open command list and live root/PSO/buffers.
        unsafe {
            list1.list.SetComputeRootSignature(&writer.0);
            list1
                .list
                .SetComputeRootUnorderedAccessView(0, copy.gpu(p as u64));
            list1.list.SetPipelineState(&writer.1);
            list1.list.Dispatch(1, 1, 1);
        }
        list1.close();
        host.execute(&[&list1]);
        assert_eq!(copy.read_host(p as u64, 1), [0xDEAD_BEEF]);
        // SAFETY: committed title memory.
        assert_eq!(unsafe { (p as *const u32).read_volatile() }, 0x1111_1111);

        // Between submissions: sibling CPU write in a different 256-byte piece
        // on the same 64 KiB page marks the page dirty while word 0 stays unchanged.
        // SAFETY: committed title memory.
        unsafe { ((p + 0x200) as *mut u32).write_volatile(0x3333_3333) };

        // Submission 2: refresh runs, then GPU reads both words into `out_buf`.
        let list2 = host.new_list().unwrap();
        copy.refresh(&list2, p as u64, len as u64);
        // SAFETY: open command list and live root/PSO/buffers.
        unsafe {
            list2.list.SetComputeRootSignature(&reader.0);
            list2
                .list
                .SetComputeRootShaderResourceView(0, copy.gpu(p as u64));
            list2.list.SetComputeRootUnorderedAccessView(1, out_gpu);
            list2.list.SetPipelineState(&reader.1);
            list2.list.Dispatch(1, 1, 1);
        }
        list2.close();
        host.execute(&[&list2]);

        // SAFETY: inside mapped output buffer after GPU completion.
        let got = unsafe { std::slice::from_raw_parts(out_data.cast::<u32>(), 2).to_vec() };
        crate::shadow::unregister(buf as usize, p as u64);
        assert_eq!(
            got,
            [0xDEAD_BEEF, 0x3333_3333],
            "GPU write at word 0 must survive refresh when sibling CPU write dirties the same 64 KiB page"
        );
    }

    #[test]
    fn shadow_refresh_preserves_gpu_writes_on_same_tracked_page() {
        let _one = crate::memory::tests::gpu_test_lock();
        let len = crate::watch::PAGE;
        let p = crate::watch::tests::pool(1);
        run_shadow_preserve_gpu_write_repro(p, len);
    }

    #[test]
    fn shadow_refresh_preserves_gpu_writes_on_untracked_buffer() {
        let _one = crate::memory::tests::gpu_test_lock();
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let len = crate::watch::PAGE;
        // SAFETY: fresh plain committed page (untracked by fault tracking).
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        run_shadow_preserve_gpu_write_repro(p, len);
        crate::watch::tests::free(p);
    }
}
