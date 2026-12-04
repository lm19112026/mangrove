//! Views made on the GPU from a view table (`MangroveTranslateViewsAhead`,
//! Mangrove's `MANGROVE_GPU_VIEWS=1`; design-descriptor-heaps.md, steps 3-4).
//!
//! Mangrove makes a row once a view, when it first sees it (`ViewRow`: the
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
//! keeps naming a resource Mangrove lets go of.
//!
//! The rows and the hash reach that buffer through ordered writes
//! (`MangroveWriteAhead`): applied at the head of the next submission, before
//! its translations, so a translation never reads a row half written.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use heaps::HeapRun;
use submit::Batch;
use mangrove_metal::{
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

/// What [`MangroveTranslateViewsAhead`] translates: title slots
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
/// written ahead ([`MangroveWriteAhead`]), the slots the CPU wrote since
/// the last one and the constants' translations, before copies out of the
/// heap's slots: `run_count` runs at
/// `runs` (slots counted from 0; none: all `count` slots) and `dying_count`
/// entries at `dying` (rows' entries that died since the last translation:
/// slots left showing one go null). CPU memory, read in the call. The heap
/// must be written in GPU order (`MANGROVE_HEAP_PATCHES`, `MANGROVE_GPU_HEAPS`
/// or `MANGROVE_GPU_VIEWS` when it was made); else, or with arguments that
/// do not hold, `E_INVALIDARG`.
///
/// # Safety
/// `heap` is null or an interface pointer of a descriptor heap; `desc` is
/// null or valid for reading; `runs` and `dying` are null or valid for
/// reading that many. The buffers `desc` names stay alive until the work
/// of the submission that runs it is done.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MangroveTranslateViewsAhead(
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
                "mangrove-d3d12: no view_translate kernel (no Metal compiler at build): views left as they are"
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
        batch.encode_compute_helper(|chain, earlier| {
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
                        usage: mangrove_metal::USAGE_READ | mangrove_metal::USAGE_WRITE,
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
/// translations read (Mangrove's view rows and their hash) changes in queue
/// order, never under a translation that runs. `va` and `len` are
/// multiples of 16; else, or for an address not in one buffer of ours,
/// `E_INVALIDARG`.
///
/// # Safety
/// `data` is null or valid for reading `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MangroveWriteAhead(va: u64, data: *const u8, len: u32) -> HRESULT {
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
            batch.encode_compute_helper(|chain, earlier| {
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
                            usage: mangrove_metal::USAGE_READ | mangrove_metal::USAGE_WRITE,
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
pub unsafe extern "system" fn MangroveReadHeapEntries(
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
            let e = ((base + (first as usize + k) * ENTRY)
                as *const mangrove_metal::DescriptorEntry)
                .read_unaligned();
            out.add(k).write([e.gpu_va, e.texture_view_id, e.metadata]);
        }
    }
    S_OK
}
