//! Views made on the GPU from a view table (`TarponTranslateViewsAhead`,
//! Tarpon's `TARPON_GPU_VIEWS=1`; design-descriptor-heaps.md, steps 3-4).
//!
//! Tarpon makes a row once a view, when it first sees it (`ViewRow`: the
//! entry its view writes, the generation it is current at, and the words
//! translated shaders read per slot beside the entry), and keeps the rows
//! in a buffer of ours. At the head of a submission a kernel of ours
//! (`view_translate`, `build.rs`) reads the title's records where the title
//! wrote them and writes each slot's entry from its row: a record of kind 0
//! names its row by index, one of kind 2 (a view of placed memory named
//! whole) through a hash of its 62 bits (`PlacedKey`). Rows of views whose
//! resource went are dead: their slots read null. Slots left (no row yet,
//! other kinds, zeros with `foreign`) keep what they show, unless it is the
//! entry of a row that died since the last translation (`dying`): no slot
//! keeps naming a resource Tarpon lets go of.
//!
//! The rows and the hash reach that buffer through ordered writes
//! (`TarponWriteAhead`): applied at the head of the next submission, before
//! its translations, so a translation never reads a row half written.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use heaps::{HeapRange, HeapRun};
use submit::Batch;
use tarpon_metal::{
    CmdBase, CmdDispatch, CmdMemoryBarrier, CmdSetBuffer, CmdSetPso, CmdUseResource, Size, compute,
    scope,
};

/// A view table's row (64 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ViewRow {
    /// The converter entry the view writes.
    pub entry: [u64; 3],
    /// The generation a kind-0 record names the row at (unused for kind 2).
    pub generation: u32,
    /// [`ROW_LIVE`], [`ROW_DEAD`].
    pub flags: u32,
    /// The view-stride table's dword for a slot showing it.
    pub stride: u32,
    /// The view-mark table's two dwords.
    pub mark: [u32; 2],
    /// The CPU's count of the row's makings (not read by the kernel).
    pub version: u32,
    /// The view addresses' four dwords.
    pub address: [u32; 4],
}

const _: () = assert!(size_of::<ViewRow>() == 64);

/// `ViewRow::flags`: the row's entry is the view's.
pub const ROW_LIVE: u32 = 1;
/// `ViewRow::flags`: the view's resource went: slots naming it read null.
pub const ROW_DEAD: u32 = 2;

/// An entry of the hash of placed views named whole: the record's 62 bits
/// (never 0) and the row.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PlacedKey {
    pub payload: u64,
    pub row: u32,
    pub unused: u32,
}

const _: () = assert!(size_of::<PlacedKey>() == 16);

/// Where a payload's probe starts in a hash of `mask + 1` entries
/// (linear probing, at most 64 probes).
pub fn placed_hash(payload: u64, mask: u32) -> u32 {
    (payload.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32 & mask
}

/// What [`TarponTranslateViewsAhead`] translates: title slots
/// `0..count` of a shader-visible view heap from records at `records`
/// (slot 0's, `record_stride` bytes apart, a multiple of 4) tagged `tag`;
/// `rows` (GPU address of `row_total` [`ViewRow`]s, the first `row_count`
/// named by kind-0 records' indices), `placed` (GPU address of
/// `placed_mask + 1` [`PlacedKey`]s, 0 for none); the per-slot tables to
/// write beside the entries (GPU addresses, 0 for none): `strides` (a dword
/// a slot) and `marks` (two) for `side_slots` slots, `addresses` (four) for
/// `address_slots`. With `foreign` nonzero, zeros and other bytes leave
/// the slot as it is, else make it null. Misses (records of kind 0 and 2
/// without a live or dead row) go to `misses` (a count, then up to
/// `miss_capacity` slots; 0 for none).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ViewTranslate {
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

/// A views translation queued for the head of the next submission: its
/// buffers, arguments, runs and the dying entries (sorted).
pub(crate) struct Ahead {
    buffers: [(Handle, u64); 8],
    args: [u32; 16],
    runs: Vec<HeapRun>,
    dying: Vec<[u64; 3]>,
}

impl Ahead {
    /// Takes `other`'s runs and dying entries where it translates through
    /// the same buffers with the same arguments: one dispatch at the head.
    fn absorb(&mut self, other: &mut Ahead) -> bool {
        let same = self.buffers == other.buffers && self.args == other.args;
        if same {
            self.runs.append(&mut other.runs);
            self.dying.append(&mut other.dying);
            self.dying.sort_unstable();
            self.dying.dedup();
        }
        same
    }
}

/// The Metal buffer and offset of `va`, which must lie in a buffer of ours
/// with `len` bytes from it; `(0, 0)` for `va` 0.
fn span(va: u64, len: u64) -> Option<(Handle, u64)> {
    if va == 0 {
        return Some((0, 0));
    }
    let (buffer, offset) = buffer_span(va)?;
    let end = buffer_span(va + len.max(1) - 1)?;
    (end.0 == buffer).then_some((buffer, offset))
}

/// Translations queued, their slots, dying entries, for reports and tests.
pub static QUEUED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Queues a views translation of `heap` by `desc` for the head of the
/// next submission (`ExecuteCommandLists`, any queue), after the rows
/// written ahead ([`TarponWriteAhead`]), the slots the CPU wrote since
/// the last one and the constants' translations, before copies out of the
/// heap's slots: `run_count` runs at
/// `runs` (slots counted from 0; none: all `count` slots) and `dying_count`
/// entries at `dying` (rows' entries that died since the last translation:
/// slots left showing one go null). CPU memory, read in the call. The heap
/// must be written in GPU order (`TARPON_HEAP_PATCHES`, `TARPON_GPU_HEAPS`
/// or `TARPON_GPU_VIEWS` when it was made); else, or with arguments that
/// do not hold, `E_INVALIDARG`.
///
/// # Safety
/// `heap` is null or an interface pointer of a descriptor heap; `desc` is
/// null or valid for reading; `runs` and `dying` are null or valid for
/// reading that many. The buffers `desc` names stay alive until the work
/// of the submission that runs it is done.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponTranslateViewsAhead(
    heap: *mut c_void,
    desc: *const ViewTranslate,
    runs: *const HeapRun,
    run_count: u32,
    dying: *const [u64; 3],
    dying_count: u32,
) -> HRESULT {
    if heap.is_null()
        || desc.is_null()
        || (runs.is_null() && run_count != 0)
        || (dying.is_null() && dying_count != 0)
    {
        return E_INVALIDARG;
    }
    // SAFETY: by the caller: an interface pointer, borrowed for the call.
    let Some(heap) = (unsafe { ID3D12DescriptorHeap::from_raw_borrowed(&heap) }) else {
        return E_INVALIDARG;
    };
    let Ok(heap) = heap.cast_object_ref::<Heap>() else {
        return E_INVALIDARG;
    };
    let Some(patched) = &heap.slots.patched else {
        return E_INVALIDARG;
    };
    // SAFETY: by the caller.
    let d = unsafe { *desc };
    // SAFETY: by the caller, that many of each.
    let (runs, dying) = unsafe { (slice(runs, run_count), slice(dying, dying_count)) };
    match ahead(heap, &d, runs, dying) {
        Some(a) => {
            QUEUED[0].fetch_add(1, Ordering::Relaxed);
            QUEUED[1].fetch_add(
                a.runs.iter().map(|r| u64::from(r.count)).sum::<u64>(),
                Ordering::Relaxed,
            );
            QUEUED[2].fetch_add(a.dying.len() as u64, Ordering::Relaxed);
            patched.queue_views(a);
            S_OK
        }
        None => E_INVALIDARG,
    }
}

/// The translation `d` asks of `heap`, if its arguments hold.
fn ahead(heap: &Heap, d: &ViewTranslate, runs: &[HeapRun], dying: &[[u64; 3]]) -> Option<Ahead> {
    let views = heap.desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    if !views || heap.buffer == 0 || d.count == 0 || d.count > heap.desc.NumDescriptors {
        return None;
    }
    if d.record_stride < 12 || !d.record_stride.is_multiple_of(4) || d.records == 0 {
        return None;
    }
    if d.row_count > d.row_total
        || (d.placed != 0 && !(d.placed_mask.wrapping_add(1)).is_power_of_two())
    {
        return None;
    }
    if runs
        .iter()
        .any(|r| u64::from(r.first) + u64::from(r.count) > u64::from(d.count))
    {
        return None;
    }
    let records = span(
        d.records,
        u64::from(d.count - 1) * u64::from(d.record_stride) + 12,
    )?;
    let rows = span(d.rows, u64::from(d.row_total) * size_of::<ViewRow>() as u64)?;
    let placed = span(
        d.placed,
        (u64::from(d.placed_mask) + 1) * size_of::<PlacedKey>() as u64,
    )?;
    let strides = span(d.strides, u64::from(d.side_slots) * 4)?;
    let marks = span(d.marks, u64::from(d.side_slots) * 8)?;
    let addresses = span(d.addresses, u64::from(d.address_slots) * 16)?;
    let misses = span(
        d.misses,
        (u64::from(d.miss_capacity) + 1) * 4 * u64::from(d.misses != 0),
    )?;
    let mut dying = dying.to_vec();
    dying.sort_unstable();
    dying.dedup();
    let runs = if runs.is_empty() {
        vec![HeapRun {
            first: 0,
            count: d.count,
        }]
    } else {
        runs.to_vec()
    };
    Some(Ahead {
        buffers: [
            records,
            rows,
            placed,
            (heap.buffer, 0),
            misses,
            strides,
            marks,
            addresses,
        ],
        args: [
            d.count,
            d.record_stride / 4,
            d.tag,
            if rows.0 == 0 { 0 } else { d.row_count },
            if rows.0 == 0 { 0 } else { d.row_total },
            d.placed_mask,
            d.foreign,
            0,
            if strides.0 == 0 && marks.0 == 0 {
                0
            } else {
                d.side_slots
            },
            if addresses.0 == 0 { 0 } else { d.address_slots },
            0,
            if misses.0 == 0 { 0 } else { d.miss_capacity },
            u32::from(placed.0 != 0),
            u32::from(strides.0 != 0),
            u32::from(marks.0 != 0),
            u32::from(addresses.0 != 0),
        ],
        runs,
        dying,
    })
}

impl patches::Patched {
    /// Queues a views translation for the next submission's head.
    pub(crate) fn queue_views(&self, mut a: Ahead) {
        let mut dirty = self.lock();
        if !dirty
            .views
            .last_mut()
            .is_some_and(|last| last.absorb(&mut a))
        {
            dirty.views.push(a);
        }
        drop(dirty);
        self.note_translated();
    }
}

/// The kernels' pipelines, made once.
fn pipeline(gpu: &Gpu, name: &'static std::ffi::CStr) -> Option<Handle> {
    static PSOS: Mutex<Vec<(&'static std::ffi::CStr, Option<Handle>)>> = Mutex::new(Vec::new());
    let mut made = PSOS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, pso)) = made.iter().find(|(n, _)| *n == name) {
        return pso;
    }
    let pso = kernels::pipeline(gpu, name);
    made.push((name, pso));
    pso
}

/// Slots translated by views translations, for tests and reports.
pub static TRANSLATED: AtomicU64 = AtomicU64::new(0);

/// Encodes the views translations queued for a heap (Metal buffer `heap`)
/// into the batch's compute encoder at a submission's head, their runs and
/// dying entries copied into its memory. `begun`: the heap's write began
/// already (constants were translated before): else it begins here.
/// Whether any was encoded (the caller then goes on behind a barrier and
/// ends the heap's write).
pub(crate) fn encode_ahead(
    batch: &mut Batch,
    queued: &mut [Ahead],
    heap: Handle,
    begun: bool,
) -> bool {
    let gpu = batch.gpu;
    let Some(pso) = pipeline(gpu, c"view_translate") else {
        if !queued.is_empty() {
            eprintln!(
                "tarpon-d3d12: no view_translate kernel (no Metal compiler at build): views left as they are"
            );
        }
        return false;
    };
    let mut any = false;
    for a in queued.iter() {
        let runs = (a.runs.len() * size_of::<HeapRun>()) as u64;
        let dying = (a.dying.len() * 24) as u64;
        let at_dying = runs.max(16).next_multiple_of(256);
        let at_args = (at_dying + dying.max(24)).next_multiple_of(256);
        let Some((buffer, offset, cpu)) = batch.arena.take(gpu, at_args + 64) else {
            return any;
        };
        let mut args = a.args;
        args[7] = a.runs.len() as u32;
        args[10] = a.dying.len() as u32;
        // SAFETY: the bytes just taken: runs, then (256-aligned) the dying
        // entries, then the arguments.
        unsafe {
            std::ptr::copy_nonoverlapping(a.runs.as_ptr().cast::<u8>(), cpu, runs as usize);
            std::ptr::copy_nonoverlapping(
                a.dying.as_ptr().cast::<u8>(),
                cpu.add(at_dying as usize),
                dying as usize,
            );
            cpu.add(at_args as usize)
                .cast::<[u32; 16]>()
                .write_unaligned(args);
        }
        if !begun && !any {
            // Earlier work that bound the heap reads slots this rewrites.
            batch.heap_write_begin(heap);
        }
        let own = (buffer, offset + at_args);
        let or_own = |b: (Handle, u64)| if b.0 == 0 { own } else { b };
        let [
            records,
            rows,
            placed,
            heap_at,
            misses,
            strides,
            marks,
            addresses,
        ] = a.buffers;
        let bound = [
            records,
            or_own(rows),
            or_own(placed),
            heap_at,
            own,
            or_own(misses),
            (buffer, offset),
            or_own(strides),
            or_own(marks),
            or_own(addresses),
            (buffer, offset + at_dying),
        ];
        let width = a.runs.iter().map(|r| r.count).max().unwrap_or(0);
        let height = a.runs.len().max(1) as u64;
        let resident = residency::active();
        batch.encode_compute_helper("gpu views ahead", |chain, earlier| {
            if earlier > 0 {
                chain.push(CmdMemoryBarrier {
                    base: CmdBase::new(compute::MEMORY_BARRIER),
                    scope: scope::BUFFERS | scope::TEXTURES,
                });
            }
            chain.push(CmdSetPso {
                base: CmdBase::new(compute::SET_PSO),
                pso,
                threadgroup_size: Size {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            });
            for (index, (b, at)) in bound.into_iter().enumerate() {
                chain.push(CmdSetBuffer {
                    base: CmdBase::new(compute::SET_BUFFER),
                    buffer: b,
                    offset: at,
                    index: index as u8,
                });
            }
            if !resident {
                let mut used: Vec<Handle> = bound.iter().map(|b| b.0).filter(|&h| h != 0).collect();
                used.sort_unstable();
                used.dedup();
                for resource in used {
                    chain.push(CmdUseResource {
                        base: CmdBase::new(compute::USE_RESOURCE),
                        resource,
                        usage: tarpon_metal::USAGE_READ | tarpon_metal::USAGE_WRITE,
                    });
                }
            }
            chain.push(CmdDispatch {
                base: CmdBase::new(compute::DISPATCH),
                size: Size {
                    width: u64::from(width).div_ceil(64).max(1),
                    height,
                    depth: 1,
                },
            });
        });
        TRANSLATED.fetch_add(
            a.runs.iter().map(|r| u64::from(r.count)).sum::<u64>(),
            Ordering::Relaxed,
        );
        if submit::profile() {
            batch.what = Some(format!(
                "views translation of {} runs, {} dying",
                a.runs.len(),
                a.dying.len()
            ));
        }
        any = true;
    }
    any
}

/// One heap of a multi-heap translation (`HeapTrans`, 80 bytes): what the
/// kernel reaches by GPU address — the title's records, the heap itself
/// (where it writes the slots), the side tables and the miss list — and the
/// arguments that differ per heap.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HeapTrans {
    /// The heap's records (title memory): slot 0's, `stride` bytes apart.
    pub records: u64,
    /// The heap's own buffer: the kernel writes slot `i`'s entry at
    /// `heap + i * 24`.
    pub heap: u64,
    /// The view-stride table (a dword a slot), or 0.
    pub strides: u64,
    /// The view-mark table (two dwords a slot), or 0.
    pub marks: u64,
    /// The view addresses' table (four dwords a slot), or 0.
    pub addresses: u64,
    /// The miss list (a count, then up to `miss_capacity` slots), or 0.
    pub miss: u64,
    /// The heap's slots translated.
    pub count: u32,
    /// Dwords a record takes (the kernel steps a `uint` pointer by it).
    pub stride: u32,
    /// The records' tag.
    pub tag: u32,
    /// The slots the strides and marks tables cover.
    pub side_slots: u32,
    /// The slots the addresses table covers.
    pub address_slots: u32,
    /// The miss list's capacity (0: no miss list).
    pub miss_capacity: u32,
    /// [`HEAP_SIDE_STRIDES`], [`HEAP_SIDE_MARKS`], [`HEAP_SIDE_ADDRESSES`].
    pub flags: u32,
    pub unused: u32,
}

const _: () = assert!(size_of::<HeapTrans>() == 80);

/// `HeapTrans::flags`: the heap has a strides table.
pub const HEAP_SIDE_STRIDES: u32 = 1;
/// `HeapTrans::flags`: the heap has a marks table.
pub const HEAP_SIDE_MARKS: u32 = 2;
/// `HeapTrans::flags`: the heap has an addresses table.
pub const HEAP_SIDE_ADDRESSES: u32 = 4;

/// One run of one heap of a multi-heap translation (`HeapRunAll`, 16 bytes):
/// slots `first..first + count` of `heaps[heap]`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HeapRunAll {
    pub first: u32,
    pub count: u32,
    pub heap: u32,
    pub unused: u32,
}

const _: () = assert!(size_of::<HeapRunAll>() == 16);

/// One heap's arguments of a multi-heap translation: the heap (an interface
/// pointer of a shader-visible view heap, written in GPU order) and the GPU
/// addresses the kernel reaches of it ([`HeapTrans`]).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HeapTransArg {
    /// Null or an interface pointer of a descriptor heap.
    pub heap: *mut c_void,
    /// The heap's records (title memory).
    pub records: u64,
    /// The view-stride table, or 0.
    pub strides: u64,
    /// The view-mark table, or 0.
    pub marks: u64,
    /// The view addresses' table, or 0.
    pub addresses: u64,
    /// The miss list, or 0.
    pub miss: u64,
    /// The slots translated.
    pub count: u32,
    /// Bytes a record takes.
    pub stride: u32,
    /// The records' tag.
    pub tag: u32,
    /// The slots the strides and marks tables cover.
    pub side_slots: u32,
    /// The slots the addresses table covers.
    pub address_slots: u32,
    /// The miss list's capacity (0: none).
    pub miss_capacity: u32,
    /// [`HEAP_SIDE_STRIDES`] | [`HEAP_SIDE_MARKS`] | [`HEAP_SIDE_ADDRESSES`].
    pub flags: u32,
}

/// Multi-heap translations queued, the slots they hold, the heaps they
/// name, for reports and tests.
pub static QUEUED_ALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A multi-heap translation queued for the head of the next submission:
/// every heap of `heaps`, its runs and the dying entries (sorted), through
/// the one shared view table.
pub(crate) struct AheadAll {
    heaps: Vec<HeapTrans>,
    runs: Vec<HeapRunAll>,
    dying: Vec<[u64; 3]>,
    rows: (Handle, u64),
    placed: (Handle, u64),
    ranges: (Handle, u64),
    row_count: u32,
    row_total: u32,
    placed_mask: u32,
    range_count: u32,
    foreign: u32,
}

impl AheadAll {
    /// Takes `other`'s heaps and runs where it translates through the same
    /// view table with the same arguments: one dispatch at the head. The
    /// runs' heap indices are shifted past `self`'s heaps.
    fn absorb(&mut self, other: &mut AheadAll) -> bool {
        let same = self.rows == other.rows
            && self.placed == other.placed
            && self.ranges == other.ranges
            && self.row_count == other.row_count
            && self.row_total == other.row_total
            && self.placed_mask == other.placed_mask
            && self.range_count == other.range_count
            && self.foreign == other.foreign;
        if same {
            let shift = self.heaps.len() as u32;
            self.heaps.append(&mut other.heaps);
            for run in other.runs.iter_mut() {
                run.heap += shift;
            }
            self.runs.append(&mut other.runs);
            self.dying.append(&mut other.dying);
            self.dying.sort_unstable();
            self.dying.dedup();
        }
        same
    }
}

/// Queues one multi-heap views translation for the head of the next
/// submission (`ExecuteCommandLists`, any queue): every run of `runs`
/// translates slots `first..first + count` of `heaps[run.heap]` from its
/// records, through the one view table (`rows`: GPU address of `row_total`
/// [`ViewRow`]s, the first `row_count` named by kind-0 records; `placed`:
/// GPU address of `placed_mask + 1` [`PlacedKey`]s, 0 for none; `ranges`:
/// GPU address of `range_count` [`HeapRange`]s, every live copy of title
/// memory, 0 for none (kind-1 records resolve through them; a constant in
/// no range misses); `dying`:
/// rows' entries that died since the last translation, sorted or not). One
/// dispatch at the head translates every heap written since the last one,
/// and none at all when nothing was queued: the sync of `TARPON_FLIGHT1`
/// hands over page runs, not records. CPU memory (`heaps`, `runs`, `dying`)
/// is read in the call; the buffers the addresses name stay alive until the
/// work of the submission that runs it is done. Every heap must be written
/// in GPU order (`TARPON_HEAP_PATCHES`, as for
/// [`TarponTranslateViewsAhead`]); else, or with arguments that do not
/// hold, `E_INVALIDARG`.
///
/// # Safety
/// `heaps` and `runs` are null or valid for reading that many; `dying` is
/// null or valid for reading that many.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "system" fn TarponTranslateHeapsAhead(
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
) -> HRESULT {
    if heap_count == 0
        || heaps.is_null()
        || heap_count > 256
        || (runs.is_null() && run_count != 0)
        || run_count == 0
        || (dying.is_null() && dying_count != 0)
        || row_count > row_total
        || (placed != 0 && !(placed_mask.wrapping_add(1)).is_power_of_two())
        || span(
            ranges,
            u64::from(range_count) * size_of::<HeapRange>() as u64,
        )
        .is_none()
    {
        return E_INVALIDARG;
    }
    // SAFETY: by the caller, that many of each.
    let (args, runs, dying) = unsafe {
        (
            slice(heaps, heap_count),
            slice(runs, run_count),
            slice(dying, dying_count),
        )
    };
    let mut dying = dying.to_vec();
    dying.sort_unstable();
    dying.dedup();
    let rows = match span(rows, u64::from(row_total) * size_of::<ViewRow>() as u64) {
        Some(s) => s,
        None => return E_INVALIDARG,
    };
    let placed = match span(
        placed,
        (u64::from(placed_mask) + 1) * size_of::<PlacedKey>() as u64,
    ) {
        Some(s) => s,
        None => return E_INVALIDARG,
    };
    let ranges = match span(
        ranges,
        u64::from(range_count) * size_of::<HeapRange>() as u64,
    ) {
        Some(s) => s,
        None => return E_INVALIDARG,
    };
    let mut table: Vec<HeapTrans> = Vec::with_capacity(args.len());
    for a in args {
        if a.heap.is_null() || a.count == 0 || a.records == 0 {
            return E_INVALIDARG;
        }
        // SAFETY: by the caller: an interface pointer, borrowed for the call.
        let Some(heap) = (unsafe { ID3D12DescriptorHeap::from_raw_borrowed(&a.heap) }) else {
            return E_INVALIDARG;
        };
        let Ok(heap) = heap.cast_object_ref::<Heap>() else {
            return E_INVALIDARG;
        };
        if heap.desc.Type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            || heap.buffer == 0
            || heap.gpu == 0
            || a.count > heap.desc.NumDescriptors
            || a.stride < 12
            || !a.stride.is_multiple_of(4)
        {
            return E_INVALIDARG;
        }
        let records_len = u64::from(a.count - 1) * u64::from(a.stride) + 12;
        if span(a.records, records_len).is_none() {
            return E_INVALIDARG;
        }
        let (side_slots, address_slots) = if a.flags & HEAP_SIDE_ADDRESSES != 0 {
            if a.address_slots == 0 || span(a.addresses, u64::from(a.address_slots) * 16).is_none()
            {
                return E_INVALIDARG;
            }
            (a.side_slots, a.address_slots)
        } else {
            (a.side_slots, 0)
        };
        if a.flags & HEAP_SIDE_STRIDES != 0
            && (a.side_slots == 0 || span(a.strides, u64::from(a.side_slots) * 4).is_none())
        {
            return E_INVALIDARG;
        }
        if a.flags & HEAP_SIDE_MARKS != 0
            && (a.side_slots == 0 || span(a.marks, u64::from(a.side_slots) * 8).is_none())
        {
            return E_INVALIDARG;
        }
        if a.miss_capacity != 0 {
            if a.miss == 0 {
                return E_INVALIDARG;
            }
            let len = (u64::from(a.miss_capacity) + 1) * 4;
            if span(a.miss, len).is_none() {
                return E_INVALIDARG;
            }
        }
        table.push(HeapTrans {
            records: a.records,
            heap: heap.gpu,
            strides: a.strides,
            marks: a.marks,
            addresses: a.addresses,
            miss: a.miss,
            count: a.count,
            // The kernel steps a `uint` pointer: the record's size in dwords,
            // as the single-heap translation passes it (`record_stride / 4`).
            stride: a.stride / 4,
            tag: a.tag,
            side_slots,
            address_slots,
            miss_capacity: a.miss_capacity,
            flags: a.flags,
            unused: 0,
        });
    }
    for run in runs {
        if u64::from(run.heap) >= u64::from(heap_count)
            || u64::from(run.first) + u64::from(run.count)
                > u64::from(table[run.heap as usize].count)
        {
            return E_INVALIDARG;
        }
    }
    let mut a = AheadAll {
        runs: runs.to_vec(),
        dying,
        rows,
        placed,
        ranges,
        row_count,
        row_total,
        placed_mask,
        range_count,
        foreign,
        heaps: table,
    };
    QUEUED_ALL[0].fetch_add(1, Ordering::Relaxed);
    QUEUED_ALL[1].fetch_add(
        a.runs.iter().map(|r| u64::from(r.count)).sum::<u64>(),
        Ordering::Relaxed,
    );
    QUEUED_ALL[2].fetch_add(a.heaps.len() as u64, Ordering::Relaxed);
    let mut queue = VIEWS_ALL.lock().unwrap_or_else(|e| e.into_inner());
    if !queue.last_mut().is_some_and(|last| last.absorb(&mut a)) {
        queue.push(a);
    }
    drop(queue);
    S_OK
}

/// Multi-heap translations queued for the next submission's head.
static VIEWS_ALL: Mutex<Vec<AheadAll>> = Mutex::new(Vec::new());

/// Slots translated by multi-heap translations, for tests and reports.
pub static TRANSLATED_ALL: AtomicU64 = AtomicU64::new(0);

/// Encodes the multi-heap translations queued for this submission's head:
/// one dispatch each, every heap's runs in it. Where they join an open
/// compute encoder, a scoped barrier behind what the encoder holds already
/// and one of the heaps' buffers after the translations order them against
/// it; where the encoder is new, the order's fences put it behind all work
/// submitted before (so no heap-write pair of barriers, where every heap's
/// translation had its own). Whether any was encoded (none queued: no
/// dispatch at all).
pub(crate) fn encode_ahead_all(batch: &mut Batch) -> bool {
    let queued = std::mem::take(&mut *VIEWS_ALL.lock().unwrap_or_else(|e| e.into_inner()));
    if queued.is_empty() {
        return false;
    }
    let gpu = batch.gpu;
    let Some(pso) = pipeline(gpu, c"view_translate_all") else {
        eprintln!(
            "tarpon-d3d12: no view_translate_all kernel (no Metal compiler at build): heaps left as they are"
        );
        return false;
    };
    let resident = residency::active();
    let mut any = false;
    for a in queued.iter() {
        let runs_len = (a.runs.len() * size_of::<HeapRunAll>()) as u64;
        let dying_len = (a.dying.len() * 24) as u64;
        let heaps_len = (a.heaps.len() * size_of::<HeapTrans>()) as u64;
        let at_dying = runs_len.max(16).next_multiple_of(256);
        let at_heaps = (at_dying + dying_len.max(24)).next_multiple_of(256);
        let at_args = (at_heaps + heaps_len.max(80)).next_multiple_of(256);
        let Some((buffer, offset, cpu)) = batch.arena.take(gpu, at_args + 64) else {
            return any;
        };
        // SAFETY: the bytes just taken: the runs, then (256-aligned) the
        // dying entries, then the heaps' table, then the arguments.
        unsafe {
            std::ptr::copy_nonoverlapping(a.runs.as_ptr().cast::<u8>(), cpu, runs_len as usize);
            std::ptr::copy_nonoverlapping(
                a.dying.as_ptr().cast::<u8>(),
                cpu.add(at_dying as usize),
                dying_len as usize,
            );
            std::ptr::copy_nonoverlapping(
                a.heaps.as_ptr().cast::<u8>(),
                cpu.add(at_heaps as usize),
                heaps_len as usize,
            );
            cpu.add(at_args as usize)
                .cast::<[u32; 8]>()
                .write_unaligned([
                    a.runs.len() as u32,
                    a.row_total,
                    a.row_count,
                    a.placed_mask,
                    a.dying.len() as u32,
                    a.foreign,
                    u32::from(a.placed.0 != 0),
                    a.range_count,
                ]);
        }
        let args_at = (buffer, offset + at_args);
        let or_args = |b: (Handle, u64)| if b.0 == 0 { args_at } else { b };
        let bound = [
            (buffer, offset + at_heaps),
            (buffer, offset),
            args_at,
            or_args(a.rows),
            or_args(a.placed),
            (buffer, offset + at_dying),
            or_args(a.ranges),
        ];
        let width = a.runs.iter().map(|r| r.count).max().unwrap_or(0);
        let height = a.runs.len().max(1) as u64;
        batch.encode_compute_helper("gpu views ahead all", |chain, earlier| {
            if earlier > 0 {
                chain.push(CmdMemoryBarrier {
                    base: CmdBase::new(compute::MEMORY_BARRIER),
                    scope: scope::BUFFERS | scope::TEXTURES,
                });
            }
            chain.push(CmdSetPso {
                base: CmdBase::new(compute::SET_PSO),
                pso,
                threadgroup_size: Size {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            });
            for (index, (b, at)) in bound.into_iter().enumerate() {
                chain.push(CmdSetBuffer {
                    base: CmdBase::new(compute::SET_BUFFER),
                    buffer: b,
                    offset: at,
                    index: index as u8,
                });
            }
            if !resident {
                let mut used: Vec<Handle> = bound.iter().map(|b| b.0).filter(|&h| h != 0).collect();
                // The heaps' own addresses: the kernel reaches them by
                // address, so residency must know of their buffers.
                for h in a.heaps.iter() {
                    for &va in [h.records, h.heap, h.strides, h.marks, h.addresses, h.miss].iter() {
                        if va != 0
                            && let Some((handle, _)) = buffer_span(va)
                        {
                            used.push(handle);
                        }
                    }
                }
                used.sort_unstable();
                used.dedup();
                for resource in used {
                    chain.push(CmdUseResource {
                        base: CmdBase::new(compute::USE_RESOURCE),
                        resource,
                        usage: tarpon_metal::USAGE_READ | tarpon_metal::USAGE_WRITE,
                    });
                }
            }
            chain.push(CmdDispatch {
                base: CmdBase::new(compute::DISPATCH),
                size: Size {
                    width: u64::from(width).div_ceil(64).max(1),
                    height,
                    depth: 1,
                },
            });
            // The one memory barrier after the translations, scoped to the
            // heaps' buffers: a reader that follows in this encoder waits
            // for what they wrote.
            chain.push(CmdMemoryBarrier {
                base: CmdBase::new(compute::MEMORY_BARRIER),
                scope: scope::BUFFERS,
            });
        });
        TRANSLATED_ALL.fetch_add(
            a.runs.iter().map(|r| u64::from(r.count)).sum::<u64>(),
            Ordering::Relaxed,
        );
        if submit::profile() {
            batch.what = Some(format!(
                "multi-heap views translation of {} heaps, {} runs, {} dying",
                a.heaps.len(),
                a.runs.len(),
                a.dying.len()
            ));
        }
        any = true;
    }
    any
}

/// Writes queued for the next head, by destination buffer: 16-byte items
/// by byte offset (a later write of an offset replaces an earlier one).
static WRITES: Mutex<Vec<(Handle, Items)>> = Mutex::new(Vec::new());

/// 16-byte items by byte offset in their buffer ([`WRITES`]).
type Items = BTreeMap<u64, [u32; 4]>;

/// Bytes written ahead so far, for tests and reports.
pub static WRITTEN: AtomicU64 = AtomicU64::new(0);

/// Writes `len` bytes from `data` at GPU address `va` (in a buffer of ours)
/// at the head of the next submission (`ExecuteCommandLists`, any queue),
/// before the translations queued for it: what the kernels of the
/// translations read (Tarpon's view rows and their hash) changes in queue
/// order, never under a translation that runs. `va` and `len` are
/// multiples of 16; else, or for an address not in one buffer of ours,
/// `E_INVALIDARG`.
///
/// # Safety
/// `data` is null or valid for reading `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponWriteAhead(va: u64, data: *const u8, len: u32) -> HRESULT {
    if va == 0 || data.is_null() || len == 0 || !va.is_multiple_of(16) || !len.is_multiple_of(16) {
        return E_INVALIDARG;
    }
    let Some((buffer, offset)) = span(va, u64::from(len)) else {
        return E_INVALIDARG;
    };
    // SAFETY: by the caller.
    let bytes = unsafe { std::slice::from_raw_parts(data, len as usize) };
    let mut writes = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let at = match writes.iter().position(|(b, _)| *b == buffer) {
        Some(at) => at,
        None => {
            writes.push((buffer, BTreeMap::new()));
            writes.len() - 1
        }
    };
    let items = &mut writes[at].1;
    for (k, chunk) in bytes.as_chunks::<16>().0.iter().enumerate() {
        let mut words = [0u32; 4];
        for (w, b) in words.iter_mut().zip(chunk.as_chunks::<4>().0) {
            *w = u32::from_le_bytes(*b);
        }
        items.insert(offset + 16 * k as u64, words);
    }
    WRITTEN.fetch_add(u64::from(len), Ordering::Relaxed);
    S_OK
}

/// One write item as the kernel reads it.
#[repr(C)]
#[derive(Clone, Copy)]
struct WriteItem {
    offset: u64,
    unused: [u32; 2],
    words: [u32; 4],
}

const _: () = assert!(size_of::<WriteItem>() == 32);

/// Items a dispatch writes at most: one 64 KiB arena chunk's worth.
const PIECE: usize = (64 << 10) / 32 - 1;

/// At the head of a submission, before the heaps' patches and
/// translations: the writes queued since the last one, behind all work
/// submitted before (which may still run translations reading the rows)
/// and ahead of all work after. Without the kernel, written on the CPU.
pub(crate) fn apply_writes(batch: &mut Batch) {
    let queued = std::mem::take(&mut *WRITES.lock().unwrap_or_else(|e| e.into_inner()));
    if queued.is_empty() {
        return;
    }
    let gpu = batch.gpu;
    // No kernel (no Metal compiler at build): no views translation reads
    // them either.
    let Some(pso) = pipeline(gpu, c"buffer_write") else {
        return;
    };
    let first = queued.first().map_or(0, |(b, _)| *b);
    batch.heap_write_begin(first);
    let resident = residency::active();
    for (buffer, items) in &queued {
        let items: Vec<(u64, [u32; 4])> = items.iter().map(|(&o, &w)| (o, w)).collect();
        for chunk in items.chunks(PIECE) {
            let Some((arena, offset, cpu)) = batch.arena.take(gpu, 32 * (chunk.len() as u64 + 1))
            else {
                return;
            };
            // SAFETY: the bytes just taken: a header (the count), then the items.
            unsafe {
                cpu.cast::<u32>().write(chunk.len() as u32);
                let out = cpu.add(32).cast::<WriteItem>();
                for (k, &(o, words)) in chunk.iter().enumerate() {
                    out.add(k).write_unaligned(WriteItem {
                        offset: o,
                        unused: [0; 2],
                        words,
                    });
                }
            }
            let dst_buffer = *buffer;
            let count = chunk.len() as u64;
            batch.encode_compute_helper("gpu views writes", |chain, earlier| {
                if earlier > 0 {
                    chain.push(CmdMemoryBarrier {
                        base: CmdBase::new(compute::MEMORY_BARRIER),
                        scope: scope::BUFFERS,
                    });
                }
                chain.push(CmdSetPso {
                    base: CmdBase::new(compute::SET_PSO),
                    pso,
                    threadgroup_size: Size {
                        width: 64,
                        height: 1,
                        depth: 1,
                    },
                });
                for (index, (b, at)) in [(arena, offset + 32), (dst_buffer, 0), (arena, offset)]
                    .into_iter()
                    .enumerate()
                {
                    chain.push(CmdSetBuffer {
                        base: CmdBase::new(compute::SET_BUFFER),
                        buffer: b,
                        offset: at,
                        index: index as u8,
                    });
                }
                if !resident {
                    for resource in [arena, dst_buffer] {
                        chain.push(CmdUseResource {
                            base: CmdBase::new(compute::USE_RESOURCE),
                            resource,
                            usage: tarpon_metal::USAGE_READ | tarpon_metal::USAGE_WRITE,
                        });
                    }
                }
                chain.push(CmdDispatch {
                    base: CmdBase::new(compute::DISPATCH),
                    size: Size {
                        width: count.div_ceil(64),
                        height: 1,
                        depth: 1,
                    },
                });
            });
        }
    }
    if submit::profile() {
        batch.what = Some("view rows written ahead".into());
    }
    // What follows (translations) reads what these wrote.
    batch.heap_write_end(first);
}

/// Reads entries `first..first + count` of a shader-visible view heap as
/// the GPU sees them (its Metal buffer: what translations and the last
/// head's patches wrote) into `out`. For tests and diagnostics.
///
/// # Safety
/// `heap` is null or an interface pointer of a descriptor heap; `out` is
/// null or valid for writing `count` entries.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponReadHeapEntries(
    heap: *mut c_void,
    first: u32,
    count: u32,
    out: *mut [u64; 3],
) -> HRESULT {
    if heap.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: by the caller: an interface pointer, borrowed for the call.
    let Some(heap) = (unsafe { ID3D12DescriptorHeap::from_raw_borrowed(&heap) }) else {
        return E_INVALIDARG;
    };
    let Ok(heap) = heap.cast_object_ref::<Heap>() else {
        return E_INVALIDARG;
    };
    let end = u64::from(first) + u64::from(count);
    if end > u64::from(heap.desc.NumDescriptors) {
        return E_INVALIDARG;
    }
    let base = match &heap.slots.patched {
        Some(p) => p.metal_cpu(),
        None => heap.slots.cpu,
    };
    for k in 0..count as usize {
        // SAFETY: entries of the heap's memory (checked above); `out` by
        // the caller.
        unsafe {
            let e = ((base + (first as usize + k) * ENTRY) as *const tarpon_metal::DescriptorEntry)
                .read_unaligned();
            out.add(k).write([e.gpu_va, e.texture_view_id, e.metadata]);
        }
    }
    S_OK
}

/// Whether view writes or translations are queued for the next head.
pub(crate) fn queued() -> bool {
    !WRITES.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
        || !VIEWS_ALL.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}
