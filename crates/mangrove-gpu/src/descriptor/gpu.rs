//! GPU-side descriptor heap translation via `mangrove-d3d12`'s
//! `MangroveTranslateHeapAhead` (`MANGROVE_GPU_HEAPS=1`, Tier A
//! `MODE_CONSTANTS_ONLY`).
//!
//! When active on the native Metal D3D12 host, inline constant buffer view
//! records (`kind == 1`, `VIEW_TAG = "vVIE"`) whose address+size lie inside
//! a zero-copy `ALIASED` region are translated directly on the GPU at the head
//! of the next submission instead of creating/copying host descriptors on the
//! CPU.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::Interface;

use crate::descriptor::{CONSTANT, CONSTANT_ADDRESS_BITS, GENERATION_MASK, KIND_SHIFT};
use crate::shadow::Shadow;

/// `mangrove_d3d12::heaps::HeapRange` (32 bytes): title `[start, end)` mapped to
/// host GPU VA `gpu`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HeapRange {
    pub start: u64,
    pub end: u64,
    pub gpu: u64,
    pub unused: u64,
}

const _: () = assert!(size_of::<HeapRange>() == 32);

/// `mangrove_d3d12::heaps::HeapRun` (8 bytes): contiguous slot run from `first`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct HeapRun {
    pub first: u32,
    pub count: u32,
}

const _: () = assert!(size_of::<HeapRun>() == 8);

/// `mangrove_d3d12::heaps::HeapTranslate` (88 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HeapTranslate {
    pub first: u32,
    pub count: u32,
    pub records: u64,
    pub record_stride: u32,
    pub tag: u32,
    pub rows: u64,
    pub row_count: u32,
    pub range_count: u32,
    pub ranges: u64,
    pub misses: u64,
    pub miss_capacity: u32,
    pub foreign: u32,
    pub runs: u64,
    pub run_count: u32,
    pub run_max: u32,
    pub mode: u32,
    pub unused: u32,
}

const _: () = assert!(size_of::<HeapTranslate>() == 88);

/// `mangrove_d3d12::heaps::MODE_CONSTANTS_ONLY`: leave kind 0/2 slots untouched.
pub(crate) const MODE_CONSTANTS_ONLY: u32 = 1;

type TranslateHeapAheadFn = unsafe extern "system" fn(
    heap: *mut c_void,
    desc: *const HeapTranslate,
    runs: *const HeapRun,
    run_count: u32,
    ranges: *const HeapRange,
    range_count: u32,
) -> i32;

fn probe_fn() -> Option<TranslateHeapAheadFn> {
    static FN: OnceLock<Option<TranslateHeapAheadFn>> = OnceLock::new();
    *FN.get_or_init(|| {
        if !crate::switch::on("MANGROVE_GPU_HEAPS") {
            return None;
        }
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: `d3d12.dll` is already loaded once the host device exists,
        // and both strings are NUL-terminated.
        let module = unsafe { GetModuleHandleA(c"d3d12.dll".as_ptr().cast()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: valid loaded module handle and NUL-terminated export name.
        let sym = unsafe { GetProcAddress(module, c"MangroveTranslateHeapAhead".as_ptr().cast()) }?;
        tracing::info!(
            "GPU descriptor heap constant translation active (MANGROVE_GPU_HEAPS=1, MangroveTranslateHeapAhead)"
        );
        // SAFETY: exact `MangroveTranslateHeapAhead` ABI exported by `mangrove-d3d12`.
        Some(unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, TranslateHeapAheadFn>(sym)
        })
    })
}

/// Whether `MANGROVE_GPU_HEAPS=1` is enabled and `MangroveTranslateHeapAhead` is
/// exported by the active `d3d12.dll`.
pub(crate) fn enabled() -> bool {
    probe_fn().is_some()
}

/// GPU-visible backing of a title descriptor heap's record memory.
pub(crate) enum RecordsBacking {
    /// Already covered by a zero-copy `ALIASED` shadow (no extra Metal buffer).
    Aliased { _shadow: Arc<Shadow>, gpu: u64 },
    /// Wrapped read-only via `OpenExistingHeapFromAddress` + `CreatePlacedResource`.
    Opened {
        _resource: ID3D12Resource,
        _heap: ID3D12Heap,
        gpu: u64,
    },
}

impl RecordsBacking {
    pub(crate) fn gpu(&self) -> u64 {
        match self {
            RecordsBacking::Aliased { gpu, .. } | RecordsBacking::Opened { gpu, .. } => *gpu,
        }
    }

    /// Wraps title descriptor memory `[start, start + size)` for GPU read-only
    /// access by `heap_translate`.
    pub(crate) fn wrap(start: u64, size: u64) -> Option<Self> {
        if start == 0 || size == 0 || !(enabled() || crate::descriptor::gpu_views::enabled()) {
            return None;
        }
        let end = start.checked_add(size)?;
        if let Some(shadow) = crate::shadow::find_aliased_covering(start, end) {
            let gpu = shadow.gpu(start);
            tracing::info!(
                start = format_args!("{start:#x}"),
                size,
                gpu = format_args!("{gpu:#x}"),
                "GPU heap translation using existing aliased shadow for title records"
            );
            return Some(RecordsBacking::Aliased {
                _shadow: shadow,
                gpu,
            });
        }
        let host = crate::host::host()?;
        let page = 4096usize;
        let base = (start as usize) & !(page - 1);
        let mapped_end = (end as usize).next_multiple_of(page);
        let len = mapped_end.checked_sub(base)?;
        if !records_memory_readable(base, len) {
            tracing::warn!(
                start = format_args!("{start:#x}"),
                size,
                "GPU heap translation: title records not wholly committed/readable; staying on CPU"
            );
            return None;
        }
        let device3: ID3D12Device3 = host.device.cast().ok()?;
        // SAFETY: `base` is page-aligned and `[base, base + len)` is committed.
        // `heap_translate` only reads `records`, so read-only / write-watched
        // tracking pages are safe to wrap for GPU reads.
        let heap: ID3D12Heap =
            unsafe { device3.OpenExistingHeapFromAddress(base as *const c_void) }
                .inspect_err(|error| {
                    tracing::warn!(
                        start = format_args!("{start:#x}"),
                        size,
                        %error,
                        "GPU heap translation: OpenExistingHeapFromAddress failed"
                    );
                })
                .ok()?;
        let desc = D3D12_RESOURCE_DESC {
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
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: placing a buffer of `len` bytes at offset 0 of `heap`.
        unsafe {
            host.device.CreatePlacedResource(
                &heap,
                0,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut resource,
            )
        }
        .inspect_err(|error| {
            tracing::warn!(
                start = format_args!("{start:#x}"),
                size,
                %error,
                "GPU heap translation: CreatePlacedResource failed"
            );
        })
        .ok()?;
        let resource = resource?;
        // SAFETY: live placed buffer.
        let gpu = unsafe { resource.GetGPUVirtualAddress() } + (start - base as u64);
        tracing::info!(
            start = format_args!("{start:#x}"),
            size,
            gpu = format_args!("{gpu:#x}"),
            "GPU heap translation wrapped title records via OpenExistingHeapFromAddress"
        );
        Some(RecordsBacking::Opened {
            _resource: resource,
            _heap: heap,
            gpu,
        })
    }
}

/// Verifies `[address, address + len)` is wholly committed and readable
/// (neither `PAGE_NOACCESS` nor `PAGE_GUARD`). `PAGE_READONLY` and
/// `MEM_WRITE_WATCH` are allowed because `heap_translate` only reads `records`.
fn records_memory_readable(address: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    let Some(end) = address.checked_add(len) else {
        return false;
    };
    let mut at = address;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: querying our own address space into a local struct.
        let n = unsafe {
            VirtualQuery(
                at as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if n == 0 || info.State != MEM_COMMIT {
            return false;
        }
        if (info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) != 0 {
            return false;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at {
            return false;
        }
        at = next;
    }
    true
}

/// Decodes an inline constant buffer view record (`kind == 1`) into
/// `(title_address, byte_size)` when its size is at least 4 bytes and a
/// multiple of 4 (matching both `quick::resolve` and `heap_translate`).
#[inline]
pub(crate) fn decode_constant(view: u32, generation: u32) -> Option<(u64, u32)> {
    if generation >> KIND_SHIFT != CONSTANT {
        return None;
    }
    let payload = u64::from(generation & GENERATION_MASK) << 32 | u64::from(view);
    let address = payload & ((1u64 << CONSTANT_ADDRESS_BITS) - 1);
    let code = (payload >> CONSTANT_ADDRESS_BITS) as u32;
    let size = if code >> 14 == 0 {
        code
    } else {
        (code & 0x3fff) << 8
    };
    (size >= 4 && size.is_multiple_of(4)).then_some((address, size))
}

/// Every live copy of title memory as `HeapRange`s: the in-place buffers
/// over watched regions and the host copies, sorted and disjoint
/// ([`shadow::copy_ranges`]). Rebuilt only when `shadow::lookup_epoch` moves
/// (a buffer registered, forgotten or remapped); between rebuilds every
/// caller shares the one table.
pub(crate) fn copy_ranges() -> Vec<HeapRange> {
    static CACHE: std::sync::Mutex<Option<(u64, Vec<HeapRange>)>> = std::sync::Mutex::new(None);
    let epoch = crate::shadow::lookup_epoch();
    let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((cached, ranges)) = guard.as_ref()
        && *cached == epoch
    {
        return ranges.clone();
    }
    let ranges: Vec<HeapRange> = crate::shadow::copy_ranges()
        .into_iter()
        .map(|(start, end, gpu)| HeapRange {
            start,
            end,
            gpu,
            unused: 0,
        })
        .collect();
    *guard = Some((epoch, ranges.clone()));
    ranges
}

/// Whether `[address, address + size)` lies wholly inside one of the sorted
/// disjoint `ranges` (identical binary search to `heap_translate`).
#[inline]
pub(crate) fn covered_by_ranges(ranges: &[HeapRange], address: u64, size: u32) -> bool {
    let Some(end) = address.checked_add(u64::from(size)) else {
        return false;
    };
    let idx = ranges.partition_point(|r| r.start <= address);
    if idx == 0 {
        return false;
    }
    let g = &ranges[idx - 1];
    address >= g.start && end <= g.end
}

/// Coalesces sorted slot indices into contiguous [`HeapRun`]s.
pub(crate) fn coalesce_runs(slots: &[u32]) -> Vec<HeapRun> {
    let mut runs: Vec<HeapRun> = Vec::new();
    for &slot in slots {
        if let Some(last) = runs.last_mut()
            && slot == last.first + last.count
        {
            last.count += 1;
        } else {
            runs.push(HeapRun {
                first: slot,
                count: 1,
            });
        }
    }
    runs
}

/// Per-frame GPU heap translation counters:
/// `[slots, runs, calls, cpu_us]`.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn record_stats(slots: u64, runs: u64, cpu_us: u64) {
    STATS[0].fetch_add(slots, Ordering::Relaxed);
    STATS[1].fetch_add(runs, Ordering::Relaxed);
    STATS[2].fetch_add(1, Ordering::Relaxed);
    STATS[3].fetch_add(cpu_us, Ordering::Relaxed);
}

/// The counters [`record_stats`] keeps, `[slots, runs, calls, cpu_us]`, for
/// tests and reports. [`log_stats`] swaps them to zero at every frame
/// report, so a reading is since the last report or the start.
#[cfg(all(test, windows))]
pub(crate) fn stats() -> [u64; 4] {
    STATS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

pub(crate) fn log_stats(frames: f64) {
    let s = STATS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if s[0] == 0 && s[2] == 0 {
        return;
    }
    tracing::info!(
        "GPU heap constants translated per frame: {:.0} slots in {:.1} runs ({:.1} calls, {:.2} ms CPU)",
        s[0] as f64 / frames,
        s[1] as f64 / frames,
        s[2] as f64 / frames,
        s[3] as f64 / 1e3 / frames,
    );
}

/// Queues a `MODE_CONSTANTS_ONLY` GPU heap translation for `runs` on `heap`
/// at the head of the next submission.
pub(crate) fn translate_constants_ahead(
    heap: &ID3D12DescriptorHeap,
    count: u32,
    records_gpu: u64,
    record_stride: u32,
    tag: u32,
    runs: &[HeapRun],
    ranges: &[HeapRange],
) -> bool {
    let Some(func) = probe_fn() else {
        return false;
    };
    if runs.is_empty() || ranges.is_empty() || count == 0 {
        return false;
    }
    let run_max = runs.iter().map(|r| r.count).max().unwrap_or(0);
    let desc = HeapTranslate {
        first: 0,
        count,
        records: records_gpu,
        record_stride,
        tag,
        rows: 0,
        row_count: 0,
        range_count: 0,
        ranges: 0,
        misses: 0,
        miss_capacity: 0,
        foreign: 1,
        runs: 0,
        run_count: 0,
        run_max,
        mode: MODE_CONSTANTS_ONLY,
        unused: 0,
    };
    // SAFETY: `heap` is live, `desc`, `runs`, and `ranges` are valid for the
    // duration of the call (`MangroveTranslateHeapAhead` copies `runs` and
    // `ranges` immediately), and `records_gpu` is backed by a live buffer.
    let hr = unsafe {
        func(
            heap.as_raw(),
            &desc,
            runs.as_ptr(),
            runs.len() as u32,
            ranges.as_ptr(),
            ranges.len() as u32,
        )
    };
    if hr < 0 {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                hr = format_args!("{hr:#x}"),
                count,
                records_gpu = format_args!("{records_gpu:#x}"),
                runs = runs.len(),
                ranges = ranges.len(),
                "MangroveTranslateHeapAhead returned error; falling back to CPU"
            );
        });
        return false;
    }
    true
}
