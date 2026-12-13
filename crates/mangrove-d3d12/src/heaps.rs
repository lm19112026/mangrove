//! A title's descriptor heap translated into a shader-visible heap's
//! entries on the GPU, in the submission that reads it (`MangroveTranslateHeap`,
//! a call of ours beside D3D12's). Mangrove keeps a heap of the converter's
//! entries in step with the records a title writes into its own descriptor
//! memory; on the CPU that is a sync before every submission, slot by slot.
//! Here a kernel of ours (`heap_translate`, `build.rs`) reads the records
//! where the title wrote them and writes each slot's entry: a view table's
//! row for a record naming a table entry (`HeapRow`, made once a view by
//! the CPU), and a constant buffer view named whole in its record through
//! the buffers over title memory (`HeapRange`). What it cannot make it
//! leaves as it is and names in a list of misses, for the CPU. Nothing
//! calls it unless Mangrove does (design: `design-descriptor-heaps.md`).

use super::*;
use mangrove_metal::{
    CmdBase, CmdDispatch, CmdMemoryBarrier, CmdSetBuffer, CmdSetPso, CmdUseResource, Size, compute,
    scope,
};
use submit::Batch;

/// A view table's row: the entry the view writes (its converter
/// `IRDescriptorTableEntry`), the generation it is current at, and flags
/// (bit 0: pending, the CPU makes slots naming it).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeapRow {
    pub entry: [u64; 3],
    pub generation: u32,
    pub flags: u32,
}

const _: () = assert!(size_of::<HeapRow>() == 32);

/// Title memory `[start, end)` read through the buffer at GPU address `gpu`
/// (`start`'s byte); ranges go sorted by `start`, apart.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeapRange {
    pub start: u64,
    pub end: u64,
    pub gpu: u64,
    pub unused: u64,
}

const _: () = assert!(size_of::<HeapRange>() == 32);

/// What [`MangroveTranslateHeap`] translates: slots `first..first + count`
/// of a shader-visible view heap from the records at `records` (the GPU
/// address of slot `first`'s record in a buffer of ours, `record_stride`
/// bytes apart, a multiple of 4), records tagged `tag`, through `row_count`
/// rows at `rows` and `range_count` ranges at `ranges` (GPU addresses in
/// buffers of ours, 0 for none). Misses go to `misses` (a count, then up to
/// `miss_capacity` slots; 0 for none). With `foreign` nonzero, a slot whose
/// record is not ours, zeros included, is left as it is (as Mangrove's sync
/// leaves it with `MANGROVE_STALE_LEFT=1`). With `run_count`
/// runs at `runs` (`HeapRun`s, their first slots counted from `first`, the
/// longest `run_max` slots), only the runs' slots are translated, all in one
/// dispatch (records and heap still from slot `first`; nothing past
/// `first + count` is ever read or written).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct HeapTranslate {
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
    /// [`MODE_CONSTANTS_ONLY`], [`MODE_NULL_OUTSIDE`].
    pub mode: u32,
    pub unused: u32,
}

/// `HeapTranslate::mode`: records of other kinds than a constant buffer
/// view named whole are left, unnamed (the CPU makes them).
pub const MODE_CONSTANTS_ONLY: u32 = 1;
/// `HeapTranslate::mode`: a constant in no range is made null (and named),
/// so that no slot keeps naming a buffer whose range went.
pub const MODE_NULL_OUTSIDE: u32 = 2;

/// A run of slots to translate (`HeapTranslate::runs`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HeapRun {
    pub first: u32,
    pub count: u32,
}

/// A translation as a list holds it: its buffers (Metal buffer, offset)
/// and the kernel's arguments.
#[derive(Debug, Clone)]
pub(crate) struct Translate {
    records: (Handle, u64),
    rows: (Handle, u64),
    ranges: (Handle, u64),
    heap: (Handle, u64),
    misses: (Handle, u64),
    runs: (Handle, u64),
    /// Threads a run (its longest run's slots; all slots without runs).
    width: u32,
    args: [u32; 12],
}

/// The Metal buffer and offset of `va`, which must lie in a buffer of ours
/// with `len` bytes from it; `(0, 0)` for `va` 0 with `len` 0.
fn span(va: u64, len: u64) -> Option<(Handle, u64)> {
    if va == 0 {
        return (len == 0).then_some((0, 0));
    }
    let (buffer, offset) = buffer_span(va)?;
    let end = buffer_span(va + len.max(1) - 1)?;
    (end.0 == buffer).then_some((buffer, offset))
}

/// Records a translation of `heap`'s slots by `desc` into `list`, to run
/// where it stands among the list's commands; the work after it reads the
/// entries it wrote. Invalid arguments (not our list or heap, a range of
/// slots past the heap, buffers not ours) give `E_INVALIDARG` and record
/// nothing.
///
/// # Safety
/// `list` and `heap` are null or interface pointers of a command list and a
/// descriptor heap; `desc` is null or valid for reading. The buffers it
/// names stay alive until the list's work is done, as D3D12 asks of every
/// resource a list uses.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MangroveTranslateHeap(
    list: *mut c_void,
    heap: *mut c_void,
    desc: *const HeapTranslate,
) -> HRESULT {
    if list.is_null() || heap.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: by the caller: interface pointers, borrowed for the call.
    let (list, heap) = unsafe {
        (
            ID3D12CommandList::from_raw_borrowed(&list),
            ID3D12DescriptorHeap::from_raw_borrowed(&heap),
        )
    };
    let (Some(list), Some(heap)) = (list, heap) else {
        return E_INVALIDARG;
    };
    let (Ok(list), Ok(heap)) = (
        list.cast_object_ref::<List>(),
        heap.cast_object_ref::<Heap>(),
    ) else {
        return E_INVALIDARG;
    };
    // SAFETY: by the caller.
    let d = unsafe { *desc };
    match translation(heap, &d) {
        Some(t) => {
            list.push(Cmd::Translate(Box::new(t)));
            S_OK
        }
        None => E_INVALIDARG,
    }
}

/// The translation `d` asks of `heap`, if its arguments hold.
fn translation(heap: &Heap, d: &HeapTranslate) -> Option<Translate> {
    let views = heap.desc.Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    let end = u64::from(d.first) + u64::from(d.count);
    if !views || heap.buffer == 0 || d.count == 0 || end > u64::from(heap.desc.NumDescriptors) {
        return None;
    }
    if d.record_stride < 12 || !d.record_stride.is_multiple_of(4) {
        return None;
    }
    let records = span(
        d.records,
        u64::from(d.count - 1) * u64::from(d.record_stride) + 12,
    )?;
    let rows = span(d.rows, u64::from(d.row_count) * size_of::<HeapRow>() as u64)?;
    let ranges = span(
        d.ranges,
        u64::from(d.range_count) * size_of::<HeapRange>() as u64,
    )?;
    let misses = span(
        d.misses,
        (u64::from(d.miss_capacity) + 1) * 4 * u64::from(d.misses != 0),
    )?;
    let runs = span(d.runs, u64::from(d.run_count) * size_of::<HeapRun>() as u64)?;
    if records.0 == 0 || (d.run_count != 0 && d.run_max == 0) {
        return None;
    }
    Some(Translate {
        records,
        rows,
        ranges,
        heap: (heap.buffer, u64::from(d.first) * ENTRY as u64),
        misses,
        runs,
        width: if d.run_count == 0 {
            d.count
        } else {
            d.run_max.min(d.count)
        },
        args: [
            d.first,
            d.count,
            d.record_stride / 4,
            d.tag,
            if rows.0 == 0 { 0 } else { d.row_count },
            if ranges.0 == 0 { 0 } else { d.range_count },
            d.foreign,
            if misses.0 == 0 { 0 } else { d.miss_capacity },
            d.run_count,
            d.mode,
            0,
            0,
        ],
    })
}

/// A translation of a heap written in GPU order (`patches`), queued for
/// the head of the next submission (`MangroveTranslateHeapAhead`): its runs
/// and ranges as they were when it was queued, copied into that
/// submission's memory there.
pub(crate) struct Ahead {
    t: Translate,
    runs: Vec<HeapRun>,
    ranges: Vec<HeapRange>,
}

impl Ahead {
    /// Takes `other`'s runs where it translates the same slots from the
    /// same records through the same ranges (a sync's batches queue one
    /// each): one dispatch at the head instead of one each, behind a
    /// barrier. Runs that meet write the same entries. Whether it did.
    pub(crate) fn absorb(&mut self, other: &mut Ahead) -> bool {
        let (a, b) = (&self.t, &other.t);
        let same = a.records == b.records
            && a.rows == b.rows
            && a.heap == b.heap
            && a.misses == b.misses
            && a.args[..5] == b.args[..5]
            && a.args[6..8] == b.args[6..8]
            && a.args[9] == b.args[9]
            && self.ranges == other.ranges
            && !self.runs.is_empty()
            && !other.runs.is_empty();
        if same {
            self.runs.append(&mut other.runs);
        }
        same
    }
}

/// Queues a translation of `heap`'s slots by `desc` for the head of the
/// next submission (`ExecuteCommandLists`, any queue), after the slots the
/// CPU wrote since the last one are put in: `run_count` runs at `runs` and
/// `range_count` ranges at `ranges` (CPU memory, read in the call; `desc`'s
/// own runs and ranges are not used). Unlike [`MangroveTranslateHeap`], no
/// list is needed: Mangrove's heap sync queues it while it reads the
/// title's pages, and the translation stays in GPU order with the work
/// before and after. Copies out of such a heap's slots go on the GPU from
/// then on (`patches`). The heap must be written in GPU order
/// (`MANGROVE_HEAP_PATCHES=1` or `MANGROVE_GPU_HEAPS=1` when it was made);
/// else, or with arguments that do not hold, `E_INVALIDARG`.
///
/// # Safety
/// `heap` is null or an interface pointer of a descriptor heap; `desc` is
/// null or valid for reading; `runs` and `ranges` are null or valid for
/// reading that many. The buffers `desc` names stay alive until the work
/// of the submission that runs it is done.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MangroveTranslateHeapAhead(
    heap: *mut c_void,
    desc: *const HeapTranslate,
    runs: *const HeapRun,
    run_count: u32,
    ranges: *const HeapRange,
    range_count: u32,
) -> HRESULT {
    if heap.is_null()
        || desc.is_null()
        || (runs.is_null() && run_count != 0)
        || (ranges.is_null() && range_count != 0)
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
    let mut d = unsafe { *desc };
    (d.runs, d.run_count, d.ranges, d.range_count) = (0, 0, 0, 0);
    let Some(t) = translation(heap, &d) else {
        return E_INVALIDARG;
    };
    // SAFETY: by the caller, that many of each.
    let (runs, ranges) = unsafe {
        (
            slice(runs, run_count).to_vec(),
            slice(ranges, range_count).to_vec(),
        )
    };
    if runs
        .iter()
        .any(|r| u64::from(r.first) + u64::from(r.count) > u64::from(d.count))
    {
        return E_INVALIDARG;
    }
    patched.queue(Ahead { t, runs, ranges });
    S_OK
}

/// Encodes the translations queued for `heap` into the batch's compute
/// encoder at a submission's head, their runs and ranges copied into its
/// memory; the first waits for the work before that bound the heap
/// ([`Batch::heap_write_begin`]). Whether any was encoded (the caller
/// then goes on in the same encoder, behind a barrier, and ends the
/// heap's write).
pub(crate) fn encode_ahead(batch: &mut Batch, queued: &mut [Ahead]) -> bool {
    let gpu = batch.gpu;
    for a in queued.iter_mut() {
        let runs = (a.runs.len() * size_of::<HeapRun>()) as u64;
        let ranges = (a.ranges.len() * size_of::<HeapRange>()) as u64;
        let Some((buffer, offset, cpu)) = batch.arena.take(gpu, runs.max(16) + 256 + ranges) else {
            return false;
        };
        // SAFETY: the bytes just taken: the runs, then (256 bytes on) the
        // ranges.
        unsafe {
            std::ptr::copy_nonoverlapping(a.runs.as_ptr().cast::<u8>(), cpu, runs as usize);
            let at = runs.max(16).next_multiple_of(256);
            std::ptr::copy_nonoverlapping(
                a.ranges.as_ptr().cast::<u8>(),
                cpu.add(at as usize),
                ranges as usize,
            );
            a.t.runs = if a.runs.is_empty() {
                (0, 0)
            } else {
                (buffer, offset)
            };
            a.t.ranges = if a.ranges.is_empty() {
                (0, 0)
            } else {
                (buffer, offset + at)
            };
        }
        let run_max = a.runs.iter().map(|r| r.count).max().unwrap_or(0);
        a.t.args[5] = a.ranges.len() as u32;
        a.t.args[8] = a.runs.len() as u32;
        a.t.width = if a.runs.is_empty() {
            a.t.args[1]
        } else {
            run_max.min(a.t.args[1])
        };
    }
    let mut since = Vec::new();
    let mut any = false;
    for a in queued.iter() {
        encode(batch, &a.t, &mut since, false);
        any = true;
    }
    any
}

/// The kernel's pipeline, made once.
fn pipeline(gpu: &Gpu) -> Option<Handle> {
    static PSO: OnceLock<Option<Handle>> = OnceLock::new();
    *PSO.get_or_init(|| kernels::pipeline(gpu, c"heap_translate"))
}

/// Translations run (their slots), for tests and reports.
pub(crate) static TRANSLATED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether two translations write a slot in common.
fn overlaps(a: &Translate, b: &Translate) -> bool {
    let span = |t: &Translate| (t.heap.1, t.heap.1 + u64::from(t.args[1]) * ENTRY as u64);
    let ((a0, a1), (b0, b1)) = (span(a), span(b));
    a.heap.0 == b.heap.0 && a0 < b1 && b0 < a1
}

/// Encodes `t` into the batch's compute encoder, behind a barrier where a
/// dispatch came before it, and ends the encoder where `last` (no
/// translation follows): what follows waits for the entries (the batch's
/// fence), in any kind of encoder. Translations in a row need no barrier
/// between them unless they write a slot in common: `since` holds those of
/// the row since the last barrier (none: the run starts here), and `t` is
/// added, or starts it again behind a barrier. A sync's pages so share one
/// encoder: one each cost ~10 us of encoding (700 a sync).
pub(crate) fn encode<'a>(
    batch: &mut Batch,
    t: &'a Translate,
    since: &mut Vec<&'a Translate>,
    last: bool,
) {
    let gpu = batch.gpu;
    let Some(pso) = pipeline(gpu) else {
        eprintln!(
            "mangrove-d3d12: no heap_translate kernel (no Metal compiler at build): a heap left as it is"
        );
        return;
    };
    let Some((args, args_at, cpu)) = batch.arena.take(gpu, 48) else {
        return;
    };
    // SAFETY: the 48 bytes just taken.
    unsafe { cpu.cast::<[u32; 12]>().write_unaligned(t.args) };
    // Unbound buffers still need an address: the arguments' own.
    let or_args = |b: (Handle, u64)| if b.0 == 0 { (args, args_at) } else { b };
    if first_of_heap(since, t) {
        // Earlier work that bound the heap reads slots this rewrites.
        batch.heap_write_begin(t.heap.0);
    }
    let apart = !since.is_empty() && !since.iter().any(|b| overlaps(b, t));
    if !apart {
        since.clear();
    }
    since.push(t);
    let bound = [
        t.records,
        or_args(t.rows),
        or_args(t.ranges),
        t.heap,
        (args, args_at),
        or_args(t.misses),
        or_args(t.runs),
    ];
    let resident = residency::active();
    batch.encode_compute_helper("heap translation", |chain, earlier| {
        if earlier > 0 && !apart {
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
        for (index, (buffer, offset)) in bound.into_iter().enumerate() {
            chain.push(CmdSetBuffer {
                base: CmdBase::new(compute::SET_BUFFER),
                buffer,
                offset,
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
                width: u64::from(t.width).div_ceil(64),
                height: u64::from(t.args[8].max(1)),
                depth: 1,
            },
        });
    });
    if submit::profile() {
        batch.what = Some(format!("heap translation of {} slots", t.args[1]));
    }
    TRANSLATED.fetch_add(u64::from(t.args[1]), std::sync::atomic::Ordering::Relaxed);
    // Draws and dispatches after it read the heap: the encoder's end puts
    // the fence between.
    if last {
        // Later work that binds the heap reads what this wrote.
        batch.heap_write_end(t.heap.0);
        since.clear();
    }
}

/// Whether `t` is the first translation of its heap since the row's last
/// barrier: it then waits for the work before it that bound the heap. (A
/// row is one heap's in practice, a sync's dirty pages; the write's end is
/// marked for the row's last heap.)
fn first_of_heap(since: &[&Translate], t: &Translate) -> bool {
    !since.iter().any(|b| b.heap.0 == t.heap.0)
}

/// Reads the entry at `cpu`, a CPU descriptor handle of one of our view
/// heaps, into `out`: what Mangrove makes a view table's row from (a view
/// made once in a CPU-only heap of ours).
///
/// # Safety
/// `out` is null or valid for writing three words.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MangroveDescriptorEntry(cpu: usize, out: *mut [u64; 3]) -> HRESULT {
    if out.is_null() || slot_of(cpu).is_none() {
        return E_INVALIDARG;
    }
    // SAFETY: a slot of one of our heaps, which holds an entry; `out` by
    // the caller.
    unsafe {
        let e = (cpu as *const mangrove_metal::DescriptorEntry).read_unaligned();
        out.write([e.gpu_va, e.texture_view_id, e.metadata]);
    }
    S_OK
}
