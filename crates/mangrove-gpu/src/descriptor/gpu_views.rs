//! GPU-side SRV/UAV/Null descriptor heap translation via `mangrove-d3d12`'s
//! `MangroveTranslateViewsAhead` + `MangroveWriteAhead` (`MANGROVE_GPU_VIEWS=1`).
//!
//! Each unique live non-constant view (`kind == 0` table entry or `kind == 2`
//! placed view) is materialized once on the CPU into a temporary staging slot,
//! read back via `MangroveDescriptorEntry` (`[u64; 3]`), and published into a
//! persistent GPU `ViewRow` table (plus open-addressed `PlacedKey` table for
//! `kind == 2`) via `MangroveWriteAhead`.
//!
//! Subsequent appearances of that view across any slot or frame hit the CPU row
//! cache directly and translate on the 40-core Metal GPU at the head of the next
//! submission alongside zero/foreign slot clears, updating the heap entries plus
//! `strides`, `marks`, and `addresses` side tables in one compute pass.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use super::gpu::{HeapRange, HeapRun};
use super::host::{Held, Kept};
use crate::backend::HostDescriptors;
use crate::descriptor::{KIND_SHIFT, PLACED};
use crate::shadow::Shadow;

/// Mirrors `mangrove_d3d12::gpu_views::ViewRow` (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ViewRow {
    pub entry: [u64; 3],
    pub generation: u32,
    pub flags: u32,
    pub stride: u32,
    pub mark: [u32; 2],
    pub version: u32,
    pub address: [u32; 4],
}

const _: () = assert!(size_of::<ViewRow>() == 64);

pub(crate) const ROW_LIVE: u32 = 1;
pub(crate) const ROW_DEAD: u32 = 2;

/// Mirrors `mangrove_d3d12::gpu_views::PlacedKey` (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PlacedKey {
    pub payload: u64,
    pub row: u32,
    pub unused: u32,
}

const _: () = assert!(size_of::<PlacedKey>() == 16);

/// Mirrors `mangrove_d3d12::gpu_views::ViewTranslate`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ViewTranslate {
    pub count: u32,
    pub record_stride: u32,
    pub records: u64,
    pub tag: u32,
    pub row_count: u32,
    pub rows: u64,
    pub row_total: u32,
    pub placed_mask: u32,
    pub placed: u64,
    pub strides: u64,
    pub marks: u64,
    pub addresses: u64,
    pub side_slots: u32,
    pub address_slots: u32,
    pub misses: u64,
    pub miss_capacity: u32,
    pub foreign: u32,
}

/// Exact hash function matching `mangrove_d3d12::gpu_views::placed_hash` and
/// `view_translate` in Metal (`build.rs`).
#[inline]
pub(crate) fn placed_hash(payload: u64, mask: u32) -> u32 {
    (payload.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32 & mask
}

/// Capacity for `kind == 0` rows (`VIEWS.list` indices `0..KIND0_CAPACITY`).
pub(crate) const KIND0_CAPACITY: u32 = 262_144;
/// Capacity for `kind == 2` placed rows (`KIND0_CAPACITY..TOTAL_ROWS`).
pub(crate) const PLACED_CAPACITY: u32 = 131_072;
pub(crate) const TOTAL_ROWS: u32 = KIND0_CAPACITY + PLACED_CAPACITY;
/// Power-of-two slots for open-addressed `PlacedKey` hash table (max 64 probes).
pub(crate) const PLACED_HASH_SLOTS: u32 = 262_144;
pub(crate) const PLACED_HASH_MASK: u32 = PLACED_HASH_SLOTS - 1;
/// Capacity of the `HeapRange` table (every live copy of title memory):
/// 4096 ranges, 128 KiB. A title with more copies than this keeps the first
/// 4096 (sorted by address); the rest of its constants miss to the CPU.
pub(crate) const RANGE_SLOTS: u64 = 4096;
const MAX_PLACED_PROBES: u32 = 64;

type TranslateViewsAheadFn = unsafe extern "system" fn(
    heap: *mut c_void,
    desc: *const ViewTranslate,
    runs: *const HeapRun,
    run_count: u32,
    dying: *const [u64; 3],
    dying_count: u32,
) -> i32;

type WriteAheadFn = unsafe extern "system" fn(va: u64, data: *const u8, len: u32) -> i32;
type DescriptorEntryFn = unsafe extern "system" fn(cpu: usize, out: *mut [u64; 3]) -> i32;

struct Api {
    translate: TranslateViewsAheadFn,
    write_ahead: WriteAheadFn,
    descriptor_entry: DescriptorEntryFn,
}

fn probe_api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        if !crate::switch::on("MANGROVE_GPU_VIEWS") {
            return None;
        }
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: `d3d12.dll` is loaded before any host descriptor heap sync.
        let module = unsafe { GetModuleHandleA(c"d3d12.dll".as_ptr().cast()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: valid loaded module and NUL-terminated export names.
        let translate_sym =
            unsafe { GetProcAddress(module, c"MangroveTranslateViewsAhead".as_ptr().cast()) }?;
        // SAFETY: valid loaded module and NUL-terminated export name.
        let write_sym =
            unsafe { GetProcAddress(module, c"MangroveWriteAhead".as_ptr().cast()) }?;
        // SAFETY: valid loaded module and NUL-terminated export name.
        let entry_sym =
            unsafe { GetProcAddress(module, c"MangroveDescriptorEntry".as_ptr().cast()) }?;
        tracing::info!(
            "GPU descriptor views translation active (MANGROVE_GPU_VIEWS=1, MangroveTranslateViewsAhead)"
        );
        Some(Api {
            // SAFETY: exact `MangroveTranslateViewsAhead` ABI exported by `mangrove-d3d12`.
            translate: unsafe {
                std::mem::transmute::<unsafe extern "system" fn() -> isize, TranslateViewsAheadFn>(
                    translate_sym,
                )
            },
            // SAFETY: exact `MangroveWriteAhead` ABI exported by `mangrove-d3d12`.
            write_ahead: unsafe {
                std::mem::transmute::<unsafe extern "system" fn() -> isize, WriteAheadFn>(write_sym)
            },
            // SAFETY: exact `MangroveDescriptorEntry` ABI exported by `mangrove-d3d12`.
            descriptor_entry: unsafe {
                std::mem::transmute::<unsafe extern "system" fn() -> isize, DescriptorEntryFn>(
                    entry_sym,
                )
            },
        })
    })
    .as_ref()
}

static DISABLED_ON_ERROR: AtomicBool = AtomicBool::new(false);

/// Whether `MANGROVE_GPU_VIEWS=1` is enabled and all required `mangrove-d3d12`
/// view-table exports are present.
pub(crate) fn enabled() -> bool {
    !DISABLED_ON_ERROR.load(Ordering::Relaxed) && probe_api().is_some()
}

/// CPU-only scratch materialization output for one unique live view.
pub(super) struct MaterializedView {
    pub entry: [u64; 3],
    pub stride: u32,
    pub mark: Option<(u32, u32)>,
    pub address: [u32; 4],
    pub is_tex: bool,
    pub kept: Kept,
    pub resources: [usize; 2],
    pub lookup_epoch: Option<u64>,
    pub seen: Option<crate::bindless::Seen>,
    pub seen_epoch: u64,
}

/// Cached row metadata kept on the CPU side in sync with GPU `rows_buf`.
#[derive(Clone)]
pub(super) struct CachedRow {
    pub row_idx: u32,
    pub generation: u32,
    pub flags: u32,
    pub version: u32,
    pub entry: [u64; 3],
    pub is_tex: bool,
    pub kept: Kept,
    pub held_raw: usize,
    pub resources: [usize; 2],
    pub lookup_epoch: Option<u64>,
    pub seen: Option<crate::bindless::Seen>,
    pub seen_epoch: u64,
}

impl CachedRow {
    fn from_materialized(row_idx: u32, generation: u32, version: u32, m: MaterializedView) -> Self {
        let held_raw = m
            .kept
            .as_ref()
            .map_or(0, |(r, _)| Interface::as_raw(r) as usize);
        Self {
            row_idx,
            generation,
            flags: ROW_LIVE,
            version,
            entry: m.entry,
            is_tex: m.is_tex,
            kept: m.kept,
            held_raw,
            resources: m.resources,
            lookup_epoch: m.lookup_epoch,
            seen: m.seen,
            seen_epoch: m.seen_epoch,
        }
    }

    pub(crate) fn view_row(
        &self,
        stride: u32,
        mark: Option<(u32, u32)>,
        address: [u32; 4],
    ) -> ViewRow {
        let mark = mark.unwrap_or((mangrove_shader::emit::VIEW_MARK_NONE, 0));
        ViewRow {
            entry: self.entry,
            generation: self.generation,
            flags: self.flags,
            stride,
            mark: [mark.0, mark.1],
            version: self.version,
            address,
        }
    }

    fn resolved(&self) -> ResolvedRow {
        ResolvedRow {
            is_tex: self.is_tex,
            kept: self.kept.clone(),
            seen: self.seen.clone(),
            seen_epoch: self.seen_epoch,
        }
    }
}

/// Resolved row summary returned to `HostHeap::translate_gpu_views`.
#[derive(Clone)]
pub(super) struct ResolvedRow {
    pub is_tex: bool,
    pub kept: Kept,
    pub seen: Option<crate::bindless::Seen>,
    pub seen_epoch: u64,
}

fn held_to_retired(held: Held) -> (ID3D12Resource, Option<Arc<Shadow>>) {
    let (res, src) = held;
    let slice = match src {
        Some(super::host::HeldSource::Shadow(slice)) => Some(slice),
        _ => None,
    };
    (res, slice)
}

/// CPU index/hash mirror backing GPU `rows_buf` and `placed_buf`.
struct CpuMirror {
    kind0: HashMap<u32, CachedRow>,
    kind0_by_resource: HashMap<usize, Vec<u32>>,
    kind0_by_texture: HashMap<usize, Vec<u32>>,
    placed: HashMap<u64, (CachedRow, u32)>,
    placed_by_texture: HashMap<usize, Vec<u64>>,
    placed_slots: Vec<u64>,
    next_placed_row: u32,
    dying: Vec<[u64; 3]>,
}

impl CpuMirror {
    fn new() -> Self {
        Self {
            kind0: HashMap::new(),
            kind0_by_resource: HashMap::new(),
            kind0_by_texture: HashMap::new(),
            placed: HashMap::new(),
            placed_by_texture: HashMap::new(),
            placed_slots: vec![0; PLACED_HASH_SLOTS as usize],
            next_placed_row: KIND0_CAPACITY,
            dying: Vec::new(),
        }
    }

    /// Probes or allocates a slot in the open-addressed `PlacedKey` hash table.
    /// Never overwrites an already-assigned slot's payload so probe chains
    /// stay intact.
    fn find_or_insert_placed_slot(&mut self, payload: u64) -> Option<(u32, bool)> {
        if payload == 0 {
            return None;
        }
        let mut h = placed_hash(payload, PLACED_HASH_MASK);
        for _ in 0..MAX_PLACED_PROBES {
            let cur = self.placed_slots[h as usize];
            if cur == payload {
                return Some((h, false));
            }
            if cur == 0 {
                self.placed_slots[h as usize] = payload;
                return Some((h, true));
            }
            h = (h + 1) & PLACED_HASH_MASK;
        }
        None
    }

    fn kill_row(
        row: &mut CachedRow,
        dying: &mut Vec<[u64; 3]>,
        retired: &mut Vec<(ID3D12Resource, Option<Arc<Shadow>>)>,
    ) -> Option<ViewRow> {
        if row.flags != ROW_LIVE {
            return None;
        }
        row.flags = ROW_DEAD;
        row.version = row.version.wrapping_add(1);
        dying.push(row.entry);
        if let Some(held) = row.kept.take() {
            retired.push(held_to_retired(held));
        }
        row.held_raw = 0;
        Some(ViewRow {
            entry: [0; 3],
            generation: row.generation,
            flags: ROW_DEAD,
            stride: 0,
            mark: [mangrove_shader::emit::VIEW_MARK_NONE, 0],
            version: row.version,
            address: [0; 4],
        })
    }

    fn invalidate_resource(
        &mut self,
        resource: usize,
        retired: &mut Vec<(ID3D12Resource, Option<Arc<Shadow>>)>,
    ) -> Vec<(u32, ViewRow)> {
        let mut updates = Vec::new();
        let Some(indices) = self.kind0_by_resource.remove(&resource) else {
            return updates;
        };
        for idx in indices {
            if let Some(row) = self.kind0.get_mut(&idx)
                && row.resources.contains(&resource)
                && let Some(dead) = Self::kill_row(row, &mut self.dying, retired)
            {
                updates.push((idx, dead));
            }
        }
        updates
    }

    fn invalidate_textures(
        &mut self,
        textures: &HashSet<usize>,
        retired: &mut Vec<(ID3D12Resource, Option<Arc<Shadow>>)>,
    ) -> Vec<(u32, ViewRow)> {
        let mut updates = Vec::new();
        for &raw in textures {
            if let Some(indices) = self.kind0_by_texture.remove(&raw) {
                for idx in indices {
                    if let Some(row) = self.kind0.get_mut(&idx)
                        && row.held_raw == raw
                        && let Some(dead) = Self::kill_row(row, &mut self.dying, retired)
                    {
                        updates.push((idx, dead));
                    }
                }
            }
            if let Some(payloads) = self.placed_by_texture.remove(&raw) {
                for payload in payloads {
                    if let Some((row, _)) = self.placed.get_mut(&payload)
                        && row.held_raw == raw
                        && let Some(dead) = Self::kill_row(row, &mut self.dying, retired)
                    {
                        updates.push((row.row_idx, dead));
                    }
                }
            }
        }
        updates
    }
}

/// GPU-backed persistent view row & placed hash state.
struct GpuViewTable {
    _rows_buf: ID3D12Resource,
    rows_gpu: u64,
    _placed_buf: ID3D12Resource,
    placed_gpu: u64,
    _ranges_buf: ID3D12Resource,
    ranges_gpu: u64,
    /// How many of the table's ranges the kernel may read, and the
    /// `shadow::lookup_epoch` they were built at (rebuilt when it moves).
    ranges_count: u32,
    ranges_epoch: u64,
    _staging_heap: ID3D12DescriptorHeap,
    staging_cpu: usize,
    mirror: CpuMirror,
}

impl GpuViewTable {
    fn new() -> Option<Self> {
        let host = crate::host::host()?;
        let device = &host.device;
        let rows_bytes = u64::from(TOTAL_ROWS) * size_of::<ViewRow>() as u64;
        let placed_bytes = u64::from(PLACED_HASH_SLOTS) * size_of::<PlacedKey>() as u64;
        let make_default_buf = |bytes: u64, label: &str| -> Option<(ID3D12Resource, u64)> {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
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
            let mut resource: Option<ID3D12Resource> = None;
            // SAFETY: valid default UAV buffer description on `host.device`.
            unsafe {
                device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut resource,
                )
            }
            .inspect_err(
                |error| tracing::warn!(%error, label, "failed to create GPU view table buffer"),
            )
            .ok()?;
            let resource = resource?;
            crate::host::name(&resource, || label.into());
            // SAFETY: live resource.
            let gpu = unsafe { resource.GetGPUVirtualAddress() };
            Some((resource, gpu))
        };

        let (rows_buf, rows_gpu) = make_default_buf(rows_bytes, "gpu view rows")?;
        let (placed_buf, placed_gpu) = make_default_buf(placed_bytes, "gpu placed view hash")?;
        let (ranges_buf, ranges_gpu) = make_default_buf(
            RANGE_SLOTS * size_of::<HeapRange>() as u64,
            "gpu constant ranges",
        )?;
        let staging_heap = host
            .create_descriptor_heap(crate::backend::DescriptorHeapKind::Resource, 1, false)
            .inspect_err(|error| tracing::warn!(%error, "failed to create GPU view staging heap"))
            .ok()?;
        // SAFETY: live descriptor heap.
        let staging_cpu = unsafe { staging_heap.GetCPUDescriptorHandleForHeapStart() }.ptr;
        tracing::info!(
            rows_gpu = format_args!("{rows_gpu:#x}"),
            rows_mb = rows_bytes / (1024 * 1024),
            placed_gpu = format_args!("{placed_gpu:#x}"),
            placed_mb = placed_bytes / (1024 * 1024),
            "initialized GPU ViewRow and PlacedKey tables"
        );
        Some(Self {
            _rows_buf: rows_buf,
            rows_gpu,
            _placed_buf: placed_buf,
            placed_gpu,
            _ranges_buf: ranges_buf,
            ranges_gpu,
            ranges_count: 0,
            ranges_epoch: 0,
            _staging_heap: staging_heap,
            staging_cpu,
            mirror: CpuMirror::new(),
        })
    }
}

static TABLE: Mutex<Option<GpuViewTable>> = Mutex::new(None);

fn with_table<R>(f: impl FnOnce(&mut GpuViewTable) -> R) -> Option<R> {
    if !enabled() {
        return None;
    }
    let mut guard = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = GpuViewTable::new();
    }
    guard.as_mut().map(f)
}

fn write_ahead_bytes<T>(api: &Api, gpu_va: u64, value: &T) -> bool {
    let len = size_of::<T>() as u32;
    let ptr = std::ptr::from_ref(value).cast::<u8>();
    // SAFETY: `ptr` points to initialized `T` of size `len` (multiple of 16),
    // and `MangroveWriteAhead` copies synchronously before returning.
    let hr = unsafe { (api.write_ahead)(gpu_va, ptr, len) };
    if hr < 0 {
        DISABLED_ON_ERROR.store(true, Ordering::Relaxed);
        tracing::warn!(
            hr = format_args!("{hr:#x}"),
            gpu_va = format_args!("{gpu_va:#x}"),
            "MangroveWriteAhead failed; disabling MANGROVE_GPU_VIEWS"
        );
        false
    } else {
        true
    }
}

fn read_descriptor_entry(api: &Api, staging_cpu: usize) -> Option<[u64; 3]> {
    let mut out = [0u64; 3];
    // SAFETY: `staging_cpu` is a slot of our CPU-only view staging heap.
    let hr = unsafe { (api.descriptor_entry)(staging_cpu, &mut out) };
    if hr < 0 {
        DISABLED_ON_ERROR.store(true, Ordering::Relaxed);
        tracing::warn!(
            hr = format_args!("{hr:#x}"),
            "MangroveDescriptorEntry failed; disabling MANGROVE_GPU_VIEWS"
        );
        None
    } else {
        Some(out)
    }
}

/// Reads the Metal descriptor entry at `staging_cpu` (already populated by
/// `make_marked`), returning `None` if the export failed.
pub(crate) fn descriptor_entry(staging_cpu: usize) -> Option<[u64; 3]> {
    let api = probe_api()?;
    read_descriptor_entry(api, staging_cpu)
}

/// Looks up or publishes all unique view keys (`key = generation << 32 | index_or_lo`)
/// for a batch, returning `(resolved_rows, rows_published_now, resolved_mask_fail)`.
/// `materialize` is only invoked on cache misses or invalidated buffer epochs,
/// receiving `(key, staging_cpu)` and returning `Some(MaterializedView)` or `None`
/// (if refused / fallback needed).
pub(super) fn resolve_or_publish_batch(
    keys: &[u64],
    mut materialize: impl FnMut(u64, D3D12_CPU_DESCRIPTOR_HANDLE) -> Option<MaterializedView>,
) -> (Vec<Option<ResolvedRow>>, u64) {
    let Some(api) = probe_api() else {
        return (vec![None; keys.len()], 0);
    };
    let mut retired: Vec<(ID3D12Resource, Option<Arc<Shadow>>)> = Vec::new();
    let result = with_table(|table| {
        let staging_cpu = table.staging_cpu;
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: staging_cpu };
        let current_epoch = crate::shadow::lookup_epoch();
        let mut out = Vec::with_capacity(keys.len());
        let mut published = 0u64;

        for &key in keys {
            let view_i = key as u32;
            let generation = (key >> 32) as u32;
            let kind = generation >> KIND_SHIFT;
            if kind == 0 {
                if view_i >= KIND0_CAPACITY {
                    out.push(None);
                    continue;
                }
                if let Some(existing) = table.mirror.kind0.get_mut(&view_i)
                    && existing.flags == ROW_LIVE
                    && existing.generation == generation
                {
                    let epoch_ok = existing.lookup_epoch.is_none_or(|e| e == current_epoch);
                    if epoch_ok {
                        out.push(Some(existing.resolved()));
                        continue;
                    }
                    // Shadow table changed since last check: verify materialized entry.
                    if let Some(m) = materialize(key, handle) {
                        if m.entry == existing.entry && m.held_matches(existing.held_raw) {
                            existing.lookup_epoch = m.lookup_epoch;
                            existing.seen = m.seen;
                            existing.seen_epoch = m.seen_epoch;
                            out.push(Some(existing.resolved()));
                            continue;
                        }
                        if let Some(old) = existing.kept.take() {
                            retired.push(held_to_retired(old));
                        }
                        table.mirror.dying.push(existing.entry);
                        let version = existing.version.wrapping_add(1);
                        let stride = m.stride;
                        let mark = m.mark;
                        let address = m.address;
                        let cached = CachedRow::from_materialized(view_i, generation, version, m);
                        let view_row = cached.view_row(stride, mark, address);
                        let va = table.rows_gpu + u64::from(view_i) * size_of::<ViewRow>() as u64;
                        if !write_ahead_bytes(api, va, &view_row) {
                            out.push(None);
                            continue;
                        }
                        published += 1;
                        let res = cached.resolved();
                        if cached.held_raw != 0 {
                            table
                                .mirror
                                .kind0_by_texture
                                .entry(cached.held_raw)
                                .or_default()
                                .push(view_i);
                        }
                        *existing = cached;
                        out.push(Some(res));
                        continue;
                    }
                    out.push(None);
                    continue;
                }

                let Some(m) = materialize(key, handle) else {
                    out.push(None);
                    continue;
                };
                if let Some(prev) = table.mirror.kind0.get_mut(&view_i) {
                    if prev.flags == ROW_LIVE {
                        table.mirror.dying.push(prev.entry);
                    }
                    if let Some(old) = prev.kept.take() {
                        retired.push(held_to_retired(old));
                    }
                }
                let version = table
                    .mirror
                    .kind0
                    .get(&view_i)
                    .map_or(1, |p| p.version.wrapping_add(1));
                let stride = m.stride;
                let mark = m.mark;
                let address = m.address;
                let cached = CachedRow::from_materialized(view_i, generation, version, m);
                let view_row = cached.view_row(stride, mark, address);
                let va = table.rows_gpu + u64::from(view_i) * size_of::<ViewRow>() as u64;
                if !write_ahead_bytes(api, va, &view_row) {
                    out.push(None);
                    continue;
                }
                for &res_ptr in cached.resources.iter().filter(|&&r| r != 0) {
                    table
                        .mirror
                        .kind0_by_resource
                        .entry(res_ptr)
                        .or_default()
                        .push(view_i);
                }
                if cached.held_raw != 0 {
                    table
                        .mirror
                        .kind0_by_texture
                        .entry(cached.held_raw)
                        .or_default()
                        .push(view_i);
                }
                let res = cached.resolved();
                table.mirror.kind0.insert(view_i, cached);
                published += 1;
                out.push(Some(res));
            } else if kind == PLACED {
                let payload = u64::from(generation & 0x3FFF_FFFF) << 32 | u64::from(view_i);
                if payload == 0 {
                    out.push(None);
                    continue;
                }
                if let Some((existing, _slot)) = table.mirror.placed.get_mut(&payload)
                    && existing.flags == ROW_LIVE
                {
                    let epoch_ok = existing.lookup_epoch.is_none_or(|e| e == current_epoch);
                    if epoch_ok {
                        out.push(Some(existing.resolved()));
                        continue;
                    }
                    if let Some(m) = materialize(key, handle) {
                        if m.entry == existing.entry && m.held_matches(existing.held_raw) {
                            existing.lookup_epoch = m.lookup_epoch;
                            existing.seen = m.seen;
                            existing.seen_epoch = m.seen_epoch;
                            out.push(Some(existing.resolved()));
                            continue;
                        }
                        if let Some(old) = existing.kept.take() {
                            retired.push(held_to_retired(old));
                        }
                        table.mirror.dying.push(existing.entry);
                        let row_idx = existing.row_idx;
                        let version = existing.version.wrapping_add(1);
                        let stride = m.stride;
                        let mark = m.mark;
                        let address = m.address;
                        let cached = CachedRow::from_materialized(row_idx, 0, version, m);
                        let view_row = cached.view_row(stride, mark, address);
                        let va = table.rows_gpu + u64::from(row_idx) * size_of::<ViewRow>() as u64;
                        if !write_ahead_bytes(api, va, &view_row) {
                            out.push(None);
                            continue;
                        }
                        published += 1;
                        let res = cached.resolved();
                        if cached.held_raw != 0 {
                            table
                                .mirror
                                .placed_by_texture
                                .entry(cached.held_raw)
                                .or_default()
                                .push(payload);
                        }
                        *existing = cached;
                        out.push(Some(res));
                        continue;
                    }
                    out.push(None);
                    continue;
                }

                // Allocate or reuse row index for `payload`.
                let existing_row_slot = table
                    .mirror
                    .placed
                    .get(&payload)
                    .map(|(r, slot)| (r.row_idx, r.version.wrapping_add(1), *slot));
                let (row_idx, version, hash_slot, insert_hash) = match existing_row_slot {
                    Some((idx, ver, slot)) => (idx, ver, slot, false),
                    None => {
                        if table.mirror.next_placed_row >= TOTAL_ROWS {
                            out.push(None);
                            continue;
                        }
                        let Some((slot, is_new)) = table.mirror.find_or_insert_placed_slot(payload)
                        else {
                            out.push(None);
                            continue;
                        };
                        let idx = table.mirror.next_placed_row;
                        table.mirror.next_placed_row += 1;
                        (idx, 1, slot, is_new)
                    }
                };
                let Some(m) = materialize(key, handle) else {
                    out.push(None);
                    continue;
                };
                let stride = m.stride;
                let mark = m.mark;
                let address = m.address;
                let cached = CachedRow::from_materialized(row_idx, 0, version, m);
                let view_row = cached.view_row(stride, mark, address);
                let row_va = table.rows_gpu + u64::from(row_idx) * size_of::<ViewRow>() as u64;
                if !write_ahead_bytes(api, row_va, &view_row) {
                    out.push(None);
                    continue;
                }
                if insert_hash {
                    let key_entry = PlacedKey {
                        payload,
                        row: row_idx,
                        unused: 0,
                    };
                    let key_va =
                        table.placed_gpu + u64::from(hash_slot) * size_of::<PlacedKey>() as u64;
                    if !write_ahead_bytes(api, key_va, &key_entry) {
                        out.push(None);
                        continue;
                    }
                }
                if cached.held_raw != 0 {
                    table
                        .mirror
                        .placed_by_texture
                        .entry(cached.held_raw)
                        .or_default()
                        .push(payload);
                }
                let res = cached.resolved();
                table.mirror.placed.insert(payload, (cached, hash_slot));
                published += 1;
                out.push(Some(res));
            } else {
                out.push(None);
            }
        }
        (out, published)
    });

    if !retired.is_empty() {
        crate::host::retire_all(retired);
    }
    result.unwrap_or_else(|| (vec![None; keys.len()], 0))
}

trait HeldMatch {
    fn held_matches(&self, prev_raw: usize) -> bool;
}

impl HeldMatch for MaterializedView {
    fn held_matches(&self, prev_raw: usize) -> bool {
        let cur = self
            .kept
            .as_ref()
            .map_or(0, |(r, _)| Interface::as_raw(r) as usize);
        cur == prev_raw
    }
}

/// Invalidates cached GPU `ViewRow`s for a released title resource.
pub(crate) fn on_resource_forgot(resource: usize) {
    if !enabled() {
        return;
    }
    let Some(api) = probe_api() else {
        return;
    };
    let mut retired = Vec::new();
    let _ = with_table(|table| {
        let updates = table.mirror.invalidate_resource(resource, &mut retired);
        for (row_idx, dead) in updates {
            let va = table.rows_gpu + u64::from(row_idx) * size_of::<ViewRow>() as u64;
            let _ = write_ahead_bytes(api, va, &dead);
        }
    });
    if !retired.is_empty() {
        crate::host::retire_all(retired);
    }
}

/// Invalidates cached GPU `ViewRow`s for evicted host textures (`as_raw`).
pub(crate) fn on_textures_evicted(textures: &HashSet<usize>) {
    if textures.is_empty() || !enabled() {
        return;
    }
    let Some(api) = probe_api() else {
        return;
    };
    let mut retired = Vec::new();
    let _ = with_table(|table| {
        let updates = table.mirror.invalidate_textures(textures, &mut retired);
        for (row_idx, dead) in updates {
            let va = table.rows_gpu + u64::from(row_idx) * size_of::<ViewRow>() as u64;
            let _ = write_ahead_bytes(api, va, &dead);
        }
    });
    if !retired.is_empty() {
        crate::host::retire_all(retired);
    }
}

/// Queues a `MangroveTranslateViewsAhead` dispatch for `heap` across `runs`,
/// draining any pending `dying` entries accumulated on the GPU view table.
#[allow(clippy::too_many_arguments)]
pub(crate) fn translate_views_ahead(
    heap: &ID3D12DescriptorHeap,
    count: u32,
    records_gpu: u64,
    record_stride: u32,
    tag: u32,
    strides_gpu: u64,
    marks_gpu: u64,
    addresses_gpu: u64,
    address_slots: u32,
    runs: &[HeapRun],
) -> Option<usize> {
    let api = probe_api()?;
    if runs.is_empty() || count == 0 || records_gpu == 0 {
        return Some(0);
    }
    with_table(|table| {
        let dying = std::mem::take(&mut table.mirror.dying);
        let desc = ViewTranslate {
            count,
            record_stride,
            records: records_gpu,
            tag,
            row_count: KIND0_CAPACITY,
            rows: table.rows_gpu,
            row_total: TOTAL_ROWS,
            placed_mask: PLACED_HASH_MASK,
            placed: table.placed_gpu,
            strides: strides_gpu,
            marks: marks_gpu,
            addresses: addresses_gpu,
            side_slots: if strides_gpu != 0 || marks_gpu != 0 {
                count
            } else {
                0
            },
            address_slots: if addresses_gpu != 0 { address_slots } else { 0 },
            misses: 0,
            miss_capacity: 0,
            foreign: 0,
        };
        // SAFETY: `heap`, `desc`, `runs`, `dying`, and referenced buffers are
        // valid for this synchronous enqueue call.
        let hr = unsafe {
            (api.translate)(
                heap.as_raw(),
                &desc,
                runs.as_ptr(),
                runs.len() as u32,
                dying.as_ptr(),
                dying.len() as u32,
            )
        };
        if hr < 0 {
            // Put `dying` entries back so CPU cleanup / retry keeps visibility.
            table.mirror.dying = dying;
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    hr = format_args!("{hr:#x}"),
                    count,
                    records_gpu = format_args!("{records_gpu:#x}"),
                    runs = runs.len(),
                    "MangroveTranslateViewsAhead returned error; falling back to CPU"
                );
            });
            None
        } else {
            Some(dying.len())
        }
    })
    .flatten()
}

/// Mirrors `mangrove_d3d12::gpu_views::HeapRunAll` (16 bytes): one run of
/// one heap of a multi-heap translation.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HeapRunAll {
    pub first: u32,
    pub count: u32,
    pub heap: u32,
    pub unused: u32,
}

const _: () = assert!(size_of::<HeapRunAll>() == 16);

/// Mirrors `mangrove_d3d12::gpu_views::HeapTransArg`: one heap's arguments
/// of a multi-heap translation (the heap itself, its records, its side
/// tables and its miss list by GPU address).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct HeapTransArg {
    pub heap: *mut c_void,
    pub records: u64,
    pub strides: u64,
    pub marks: u64,
    pub addresses: u64,
    pub miss: u64,
    pub count: u32,
    pub stride: u32,
    pub tag: u32,
    pub side_slots: u32,
    pub address_slots: u32,
    pub miss_capacity: u32,
    pub flags: u32,
}

const _: () = assert!(size_of::<HeapTransArg>() == 80);

/// `HeapTransArg::flags`: the heap has a strides table.
pub(crate) const HEAP_SIDE_STRIDES: u32 = 1;
/// `HeapTransArg::flags`: the heap has a marks table.
pub(crate) const HEAP_SIDE_MARKS: u32 = 2;
/// `HeapTransArg::flags`: the heap has an addresses table.
pub(crate) const HEAP_SIDE_ADDRESSES: u32 = 4;

type TranslateHeapsAheadFn = unsafe extern "system" fn(
    heaps: *const HeapTransArg,
    heap_count: u32,
    runs: *const HeapRunAll,
    run_count: u32,
    rows: u64,
    row_count: u32,
    row_total: u32,
    placed: u64,
    placed_mask: u32,
    dying: *const [u64; 3],
    dying_count: u32,
    foreign: u32,
    ranges: u64,
    range_count: u32,
) -> i32;

fn probe_heaps_api() -> Option<&'static TranslateHeapsAheadFn> {
    static API: OnceLock<Option<TranslateHeapsAheadFn>> = OnceLock::new();
    API.get_or_init(|| {
        if !crate::switch::on("MANGROVE_GPU_VIEWS_HEAD") {
            return None;
        }
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: `d3d12.dll` is loaded before any host descriptor heap sync.
        let module = unsafe { GetModuleHandleA(c"d3d12.dll".as_ptr().cast()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: valid loaded module and NUL-terminated export name.
        let sym =
            unsafe { GetProcAddress(module, c"MangroveTranslateHeapsAhead".as_ptr().cast()) }?;
        // SAFETY: exact `MangroveTranslateHeapsAhead` ABI exported by `mangrove-d3d12`.
        Some(unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, TranslateHeapsAheadFn>(sym)
        })
    })
    .as_ref()
}

static HEAD_DISABLED_ON_ERROR: AtomicBool = AtomicBool::new(false);

/// Whether `MANGROVE_GPU_VIEWS_HEAD=1` is on and the multi-heap translation
/// export is present (D1 step 2: the heaps a sync writes translate in one
/// dispatch at the next submission's head; with it off, the sync works as
/// `MANGROVE_GPU_VIEWS` alone).
pub(crate) fn head_enabled() -> bool {
    #[cfg(test)]
    if TEST_HEAD.load(Ordering::Acquire) {
        return true;
    }
    !HEAD_DISABLED_ON_ERROR.load(Ordering::Relaxed) && enabled() && probe_heaps_api().is_some()
}

/// Tests: [`head_enabled`] on without the d3d12 API (Wine's DXMT dll exports
/// none of the Mangrove names, so no test reaches the head otherwise).
#[cfg(test)]
pub(crate) static TEST_HEAD: AtomicBool = AtomicBool::new(false);

/// `[heaps, runs, slots, misses, dying, calls, cpu_us, rows, rows_published]`
/// of the head path: the heaps, runs, slots, misses and dying the head's
/// dispatches took, its calls and CPU time, and the view rows queued for
/// [`drain_pending_rows`] and published by it.
static HEAD_STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

pub(crate) fn record_head_stats(heaps: u64, runs: u64, slots: u64, dying: u64, cpu_us: u64) {
    HEAD_STATS[0].fetch_add(heaps, Ordering::Relaxed);
    HEAD_STATS[1].fetch_add(runs, Ordering::Relaxed);
    HEAD_STATS[2].fetch_add(slots, Ordering::Relaxed);
    HEAD_STATS[4].fetch_add(dying, Ordering::Relaxed);
    HEAD_STATS[5].fetch_add(1, Ordering::Relaxed);
    HEAD_STATS[6].fetch_add(cpu_us, Ordering::Relaxed);
}

/// The miss slots read back per frame's heads, for the head line.
pub(crate) fn record_head_misses(misses: u64) {
    HEAD_STATS[3].fetch_add(misses, Ordering::Relaxed);
}

/// The view rows queued by the title's view calls and published by
/// [`drain_pending_rows`], for the head line.
pub(crate) fn record_head_rows(queued: u64, published: u64) {
    HEAD_STATS[7].fetch_add(queued, Ordering::Relaxed);
    HEAD_STATS[8].fetch_add(published, Ordering::Relaxed);
}

pub(crate) fn log_head_stats(frames: f64) {
    let s = HEAD_STATS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if s[5] == 0 && s[7] == 0 && s[8] == 0 {
        return;
    }
    tracing::info!(
        "GPU views translated at heads (MANGROVE_GPU_VIEWS_HEAD=1): {:.0} heaps in {:.1} calls, {:.1} runs, {:.0} slots, {:.0} misses, {:.0} dying, {:.0} rows queued, {:.0} rows published, {:.2} ms CPU",
        s[0] as f64 / frames,
        s[5] as f64 / frames,
        s[1] as f64 / frames,
        s[2] as f64 / frames,
        s[3] as f64 / frames,
        s[4] as f64 / frames,
        s[7] as f64 / frames,
        s[8] as f64 / frames,
        s[6] as f64 / 1e3 / frames,
    );
}

// ---------------------------------------------------------------------------
// The rows made when a view is created (D1 design item 2): the title's view
// call only queues the key, `mangrove-prep-next` publishes the row.

/// The new view keys (`generation << 32 | index`) whose `ViewRow` is not
/// published yet, queued by the title's view calls ([`queue_pending_row`])
/// and made in the background of the submissions ([`drain_pending_rows`]).
static PENDING_ROWS: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// Queues a new view key for [`drain_pending_rows`]; nothing without the head.
pub(crate) fn queue_pending_row(key: u64) {
    if !head_enabled() {
        return;
    }
    HEAD_STATS[7].fetch_add(1, Ordering::Relaxed);
    #[cfg(test)]
    QUEUED_FOR_TEST.fetch_add(1, Ordering::Relaxed);
    let mut queue = PENDING_ROWS.lock().unwrap_or_else(|e| e.into_inner());
    queue.push(key);
}

/// Tests: the rows queued since the start, whatever the drains took — the
/// frame line's counter swapped per frame, this one only grows.
#[cfg(test)]
static QUEUED_FOR_TEST: AtomicU64 = AtomicU64::new(0);

/// Tests: the rows queued since the start ([`QUEUED_FOR_TEST`]).
#[cfg(test)]
pub(crate) fn rows_queued_count_for_test() -> u64 {
    QUEUED_FOR_TEST.load(Ordering::Relaxed)
}

/// Tests: the queued keys, most recent last, without taking them.
#[cfg(test)]
pub(crate) fn pending_rows_for_test() -> Vec<u64> {
    PENDING_ROWS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Publishes the `ViewRow` of every queued new view on the calling thread
/// (`mangrove-prep-next`, in the background of the submissions): the rows go
/// through the one batch lookup and publish, exactly as the sync's would have
/// them. Returns how many it published.
pub(crate) fn drain_pending_rows() -> u64 {
    let mut keys: Vec<u64> = {
        let mut queue = PENDING_ROWS.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *queue)
    };
    keys.sort_unstable();
    keys.dedup();
    if keys.is_empty() {
        return 0;
    }
    let pins = super::views_at_batch(&keys);
    let at_once = super::host::placed_at_once();
    let eligible: Vec<Option<&super::View>> = pins
        .iter()
        .map(|pin| {
            let view = pin.as_deref()?;
            (!super::host::defer_placed(view, at_once)).then_some(view)
        })
        .collect();
    let key_to_idx: HashMap<u64, usize> = keys
        .iter()
        .enumerate()
        .map(|(idx, &key)| (key, idx))
        .collect();
    let (resolved, published) = resolve_or_publish_batch(&keys, |key, staging_cpu| {
        let view = eligible[key_to_idx[&key]]?;
        super::host::materialize_view(view, staging_cpu)
    });
    let _ = resolved;
    record_head_rows(0, published);
    published
}

/// Queues one `MangroveTranslateHeapsAhead` dispatch for every heap at the
/// next submission's head (`MANGROVE_GPU_VIEWS_HEAD=1`): every heap's runs
/// in the one dispatch, through the one shared view table, with the table's
/// dying entries drained. `None` on an API error (the dying entries go back
/// and the heads' heaps fall back to the page sync).
pub(crate) fn translate_heaps_ahead(
    heaps: &[HeapTransArg],
    runs: &[HeapRunAll],
    foreign: u32,
) -> Option<usize> {
    let api = probe_heaps_api()?;
    with_table(|table| {
        // The ranges table follows the shadow registry: rebuilt when
        // `lookup_epoch` moves (a buffer registered, forgotten or remapped),
        // written in queue order before this head's translation.
        let epoch = crate::shadow::lookup_epoch();
        if table.ranges_epoch != epoch {
            let ranges = super::gpu::copy_ranges();
            let count = ranges.len().min(RANGE_SLOTS as usize);
            if let Some(api) = probe_api() {
                let mut written = true;
                for (j, range) in ranges[..count].iter().enumerate() {
                    let va = table.ranges_gpu + j as u64 * size_of::<HeapRange>() as u64;
                    if !write_ahead_bytes(api, va, range) {
                        written = false;
                        break;
                    }
                }
                if written {
                    table.ranges_count = count as u32;
                    table.ranges_epoch = epoch;
                }
            }
        }
        let dying = std::mem::take(&mut table.mirror.dying);
        // SAFETY: `heaps`, `runs` and `dying` are valid for this synchronous
        // enqueue call; the addresses they name are of live buffers.
        let hr = unsafe {
            (api)(
                heaps.as_ptr(),
                heaps.len() as u32,
                runs.as_ptr(),
                runs.len() as u32,
                table.rows_gpu,
                KIND0_CAPACITY,
                TOTAL_ROWS,
                table.placed_gpu,
                PLACED_HASH_MASK,
                dying.as_ptr(),
                dying.len() as u32,
                foreign,
                table.ranges_gpu,
                table.ranges_count,
            )
        };
        if hr < 0 {
            // Put `dying` entries back so the page sync keeps visibility.
            table.mirror.dying = dying;
            HEAD_DISABLED_ON_ERROR.store(true, Ordering::Relaxed);
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    hr = format_args!("{hr:#x}"),
                    heaps = heaps.len(),
                    runs = runs.len(),
                    "MangroveTranslateHeapsAhead returned error; MANGROVE_GPU_VIEWS_HEAD falls back to the page sync"
                );
            });
            None
        } else {
            Some(dying.len())
        }
    })
    .flatten()
}

/// `[total_slots, null_slots, kind0_slots, kind2_slots, runs, published, dying, calls, cpu_us]`.
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

#[allow(clippy::too_many_arguments)]
pub(crate) fn record_stats(
    total: u64,
    nulls: u64,
    kind0: u64,
    kind2: u64,
    runs: u64,
    published: u64,
    dying: u64,
    cpu_us: u64,
) {
    STATS[0].fetch_add(total, Ordering::Relaxed);
    STATS[1].fetch_add(nulls, Ordering::Relaxed);
    STATS[2].fetch_add(kind0, Ordering::Relaxed);
    STATS[3].fetch_add(kind2, Ordering::Relaxed);
    STATS[4].fetch_add(runs, Ordering::Relaxed);
    STATS[5].fetch_add(published, Ordering::Relaxed);
    STATS[6].fetch_add(dying, Ordering::Relaxed);
    STATS[7].fetch_add(1, Ordering::Relaxed);
    STATS[8].fetch_add(cpu_us, Ordering::Relaxed);
}

pub(crate) fn log_stats(frames: f64) {
    let s = STATS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if s[0] == 0 && s[7] == 0 {
        return;
    }
    tracing::info!(
        "GPU views translated per frame (MANGROVE_GPU_VIEWS=1): {:.0} slots (null {:.0}, kind0 {:.0}, kind2 {:.0}) in {:.1} runs ({:.1} calls), {:.0} rows published, {:.0} dying, {:.2} ms CPU",
        s[0] as f64 / frames,
        s[1] as f64 / frames,
        s[2] as f64 / frames,
        s[3] as f64 / frames,
        s[4] as f64 / frames,
        s[7] as f64 / frames,
        s[5] as f64 / frames,
        s[6] as f64 / frames,
        s[8] as f64 / 1e3 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_views_abi_layouts_match_mangrove_d3d12() {
        assert_eq!(size_of::<ViewRow>(), 64);
        assert_eq!(std::mem::offset_of!(ViewRow, entry), 0);
        assert_eq!(std::mem::offset_of!(ViewRow, generation), 24);
        assert_eq!(std::mem::offset_of!(ViewRow, flags), 28);
        assert_eq!(std::mem::offset_of!(ViewRow, stride), 32);
        assert_eq!(std::mem::offset_of!(ViewRow, mark), 36);
        assert_eq!(std::mem::offset_of!(ViewRow, version), 44);
        assert_eq!(std::mem::offset_of!(ViewRow, address), 48);

        assert_eq!(size_of::<PlacedKey>(), 16);
        assert_eq!(std::mem::offset_of!(PlacedKey, payload), 0);
        assert_eq!(std::mem::offset_of!(PlacedKey, row), 8);

        assert_eq!(size_of::<ViewTranslate>(), 96);
        assert_eq!(std::mem::offset_of!(ViewTranslate, records), 8);
        assert_eq!(std::mem::offset_of!(ViewTranslate, rows), 24);
        assert_eq!(std::mem::offset_of!(ViewTranslate, placed), 40);
        assert_eq!(std::mem::offset_of!(ViewTranslate, strides), 48);
        assert_eq!(std::mem::offset_of!(ViewTranslate, marks), 56);
        assert_eq!(std::mem::offset_of!(ViewTranslate, addresses), 64);
        assert_eq!(std::mem::offset_of!(ViewTranslate, misses), 80);
    }

    #[test]
    fn placed_hash_and_open_addressing_preserve_probe_chains() {
        let mut mirror = CpuMirror::new();
        let payloads: Vec<u64> = (1..=32u64).map(|i| (i << 32) | (0x1000 + i * 8)).collect();
        let mut slots = Vec::new();
        for &p in &payloads {
            let (slot, inserted) = mirror.find_or_insert_placed_slot(p).expect("slot");
            assert!(inserted);
            assert_eq!(
                placed_hash(p, PLACED_HASH_MASK) & PLACED_HASH_MASK,
                placed_hash(p, PLACED_HASH_MASK)
            );
            slots.push(slot);
        }
        // Re-probing returns identical slots without re-inserting.
        for (&p, &expected_slot) in payloads.iter().zip(&slots) {
            let (slot, inserted) = mirror.find_or_insert_placed_slot(p).expect("reprobe");
            assert!(!inserted);
            assert_eq!(slot, expected_slot);
        }
        assert_eq!(mirror.find_or_insert_placed_slot(0), None);
    }

    #[test]
    fn invalidate_resource_marks_row_dead_and_queues_dying_entry() {
        let mut mirror = CpuMirror::new();
        let entry = [0x1111_2222_u64, 0x3333_4444_u64, 0x5555_6666_u64];
        mirror.kind0.insert(
            7,
            CachedRow {
                row_idx: 7,
                generation: 9,
                flags: ROW_LIVE,
                version: 1,
                entry,
                is_tex: false,
                kept: None,
                held_raw: 0,
                resources: [0xABCD, 0],
                lookup_epoch: None,
                seen: None,
                seen_epoch: 0,
            },
        );
        mirror.kind0_by_resource.insert(0xABCD, vec![7]);

        let mut retired = Vec::new();
        let updates = mirror.invalidate_resource(0xABCD, &mut retired);
        assert_eq!(updates.len(), 1);
        assert_eq!(updates[0].0, 7);
        assert_eq!(updates[0].1.flags, ROW_DEAD);
        assert_eq!(updates[0].1.generation, 9);
        assert_eq!(updates[0].1.version, 2);
        assert_eq!(mirror.dying, vec![entry]);
        assert!(retired.is_empty());

        // Second invalidation of already-dead row produces no duplicate work.
        assert!(mirror.invalidate_resource(0xABCD, &mut retired).is_empty());
        assert_eq!(mirror.dying, vec![entry]);
    }
}
