//! Shader-visible heaps written in GPU order (`TARPON_HEAP_PATCHES=1`).
//!
//! A shader-visible heap is a shared Metal buffer the GPU reads while work
//! runs. Written in place, a view made for the next submission changes a
//! slot under the submissions still in flight: Tarpon's heap sync makes
//! ~17.5k slots a frame null in GTA (the title reuses heap ranges as rings),
//! and with them in place interiors rendered almost black on the Metal route
//! (a run with Tarpon leaving such slots as they were,
//! `TARPON_STALE_LEFT=1`, was lit; D3DMetal is lit with ~16.7k nulls).
//!
//! With the switch on when a shader-visible heap is made, its CPU handles
//! name memory of the CPU's own (`Slots::cpu`), not the Metal buffer: views
//! and copies land there at once, and the slots they wrote are noted. At
//! the head of the next submission (`ExecuteCommandLists`, any queue) the
//! noted slots' entries are copied into the submission's memory and a
//! kernel of ours (`heap_patch`, `build.rs`) writes them into the Metal
//! buffer, as a write of the heap (`Batch::heap_write_begin`/`end`): after
//! every earlier encoder that bound it, before every later one. Work
//! submitted before a write never sees it; work submitted after always does.
//!
//! What the CPU reads from such a heap (`CopyDescriptors` from its slots,
//! as Tarpon's tables made afresh do, `TarponDescriptorEntry`) is the
//! CPU's memory: the entries as the last write left them, which is what the
//! next submission's work reads once the patches are applied. Translations
//! on the GPU (`heaps.rs`) write the Metal buffer only.

use std::sync::MutexGuard;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use super::*;
use submit::Batch;
use tarpon_metal::{
    CmdBase, CmdDispatch, CmdMemoryBarrier, CmdSetBuffer, CmdSetPso, CmdUseResource, Size, compute,
    scope,
};

/// Whether shader-visible heaps made from now on are written in GPU order
/// (`TARPON_HEAP_PATCHES=1`, or `TARPON_GPU_HEAPS=1` or
/// `TARPON_GPU_VIEWS=1`, whose translations need it). Read at each heap's
/// making.
pub(crate) fn on() -> bool {
    [
        "TARPON_HEAP_PATCHES",
        "TARPON_GPU_HEAPS",
        "TARPON_GPU_VIEWS",
    ]
    .iter()
    .any(|name| std::env::var_os(name).is_some_and(|v| v != "0"))
}

/// A shader-visible heap written in GPU order: its Metal buffer, and the
/// slots written since the last submission.
pub(crate) struct Patched {
    pub buffer: Handle,
    /// The Metal buffer's CPU address (written there only where no kernel
    /// applies the patches).
    cpu: usize,
    dirty: Mutex<Dirty>,
    /// A translation was queued for it (`heaps::TarponTranslateHeapAhead`):
    /// the CPU's memory no longer holds every entry, so copies out of its
    /// slots into its slots go on the GPU.
    translated: std::sync::atomic::AtomicBool,
}

/// Slots written since the last submission: a bit each, and the list of
/// those set, in the order they were first written; those copied from
/// another slot of the heap on the GPU, by their source; translations
/// queued: constants' (`heaps`), then views' (`gpu_views`).
pub(crate) struct Dirty {
    bits: Vec<u64>,
    list: Vec<u32>,
    from: std::collections::HashMap<u32, u32>,
    ahead: Vec<heaps::Ahead>,
    pub(crate) views: Vec<gpu_views::Ahead>,
}

impl Dirty {
    /// Notes slots `first..first + n` as written.
    pub(crate) fn mark(&mut self, first: usize, n: usize) {
        for i in first..first + n {
            let (word, bit) = (i / 64, 1u64 << (i % 64));
            if let Some(w) = self.bits.get_mut(word) {
                if *w & bit == 0 {
                    *w |= bit;
                    self.list.push(i as u32);
                } else if !self.from.is_empty() {
                    self.from.remove(&(i as u32));
                }
            }
        }
    }

    /// Notes slots `dst..dst + n` as copied from `src..src + n` of the same
    /// heap, on the GPU after the head's translations and entries (a source
    /// copied itself since gives its own source).
    fn mark_copied(&mut self, dst: usize, src: usize, n: usize) {
        let from: Vec<u32> = (0..n)
            .map(|k| {
                let s = (src + k) as u32;
                self.from.get(&s).copied().unwrap_or(s)
            })
            .collect();
        self.mark(dst, n);
        for (k, s) in from.into_iter().enumerate() {
            self.from.insert((dst + k) as u32, s);
        }
    }
}

impl Patched {
    pub(crate) fn new(buffer: Handle, cpu: usize, count: usize) -> Patched {
        Patched {
            buffer,
            cpu,
            dirty: Mutex::new(Dirty {
                bits: vec![0; count.div_ceil(64)],
                list: Vec::new(),
                from: std::collections::HashMap::new(),
                ahead: Vec::new(),
                views: Vec::new(),
            }),
            translated: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Queues a translation for the next submission's head.
    pub(crate) fn queue(&self, mut a: heaps::Ahead) {
        let mut dirty = self.lock();
        if !dirty
            .ahead
            .last_mut()
            .is_some_and(|last| last.absorb(&mut a))
        {
            dirty.ahead.push(a);
        }
        drop(dirty);
        self.note_translated();
    }

    /// A translation was queued: copies out of its slots go on the GPU
    /// from now on.
    pub(crate) fn note_translated(&self) {
        self.translated.store(true, Ordering::Relaxed);
    }

    /// The CPU address of the heap's Metal buffer: what the GPU reads.
    pub(crate) fn metal_cpu(&self) -> usize {
        self.cpu
    }

    /// The written slots, held: writes go under it, so a submission's head
    /// never reads an entry half written.
    pub(crate) fn lock(&self) -> MutexGuard<'_, Dirty> {
        self.dirty.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Slots {
    /// Runs `write`, which writes slots `first..first + n` of this heap at
    /// their CPU handles; in a heap written in GPU order, under its lock,
    /// noting them for the next submission.
    pub(crate) fn written(&self, first: usize, n: usize, write: impl FnOnce()) {
        match &self.patched {
            Some(p) => {
                let mut dirty = p.lock();
                write();
                dirty.mark(first, n);
            }
            None => write(),
        }
    }

    /// Runs `copy`, which copies slots `src..src + n` of this heap to
    /// `dst..dst + n` in its CPU memory; in a heap a translation wrote,
    /// the copy is made again on the GPU at the next submission's head,
    /// from what the slots then hold.
    pub(crate) fn copied_within(&self, dst: usize, src: usize, n: usize, copy: impl FnOnce()) {
        match &self.patched {
            Some(p) if p.translated.load(Ordering::Relaxed) => {
                let mut dirty = p.lock();
                copy();
                dirty.mark_copied(dst, src, n);
            }
            _ => self.written(dst, n, copy),
        }
    }
}

/// Patches a dispatch applies at most: one 64 KiB arena chunk's worth.
const PIECE: usize = (64 << 10) / 32 - 1;

/// One slot's entry, as the kernel reads it.
#[repr(C)]
#[derive(Clone, Copy)]
struct HeapPatch {
    slot: u32,
    /// The slot to copy from, `u32::MAX` for `entry`.
    from: u32,
    entry: tarpon_metal::DescriptorEntry,
}

const _: () = assert!(size_of::<HeapPatch>() == 32);

/// Slots written by patches so far, for tests and reports.
pub static PATCHED: AtomicU64 = AtomicU64::new(0);

/// The kernel's pipeline, made once.
fn pipeline(gpu: &Gpu) -> Option<Handle> {
    static PSO: OnceLock<Option<Handle>> = OnceLock::new();
    *PSO.get_or_init(|| kernels::pipeline(gpu, c"heap_patch"))
}

/// At the head of a submission: the slots written since the last one, in
/// every heap written in GPU order, into the heaps' Metal buffers, behind
/// all work submitted before and ahead of all work after.
pub(crate) fn apply(batch: &mut Batch) {
    let heaps: Vec<&'static Slots> = HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .filter(|s| s.patched.is_some())
        .collect();
    for slots in heaps {
        apply_heap(batch, slots);
    }
}

fn apply_heap(batch: &mut Batch, slots: &'static Slots) {
    let Some(p) = &slots.patched else {
        return;
    };
    let gpu = batch.gpu;
    let started = Instant::now();
    let mut dirty = p.lock();
    if dirty.list.is_empty() && dirty.ahead.is_empty() && dirty.views.is_empty() {
        return;
    }
    let n = dirty.list.len();
    let entry = |i: u32| {
        // SAFETY: a slot of the heap's CPU memory (`mark` keeps to it).
        unsafe {
            ((slots.cpu + i as usize * ENTRY) as *const tarpon_metal::DescriptorEntry)
                .read_unaligned()
        }
    };
    // Entries first, then copies out of slots the translations or the
    // entries may have written.
    let (copies, entries): (Vec<u32>, Vec<u32>) =
        dirty.list.iter().partition(|i| dirty.from.contains_key(i));
    // The patches, in the submission's memory: (buffer, offset, count), the
    // entries' pieces then the copies'.
    let mut pieces: Vec<(Handle, u64, u32)> = Vec::new();
    let mut entry_pieces = 0;
    let pso = pipeline(gpu);
    let mut fits = pso.is_some();
    for (group, copy) in [(&entries, false), (&copies, true)] {
        for chunk in group.chunks(PIECE).take_while(|_| fits) {
            let Some((buffer, offset, cpu)) = batch.arena.take(gpu, 32 * (chunk.len() as u64 + 1))
            else {
                fits = false;
                break;
            };
            // SAFETY: the bytes just taken: a header, then a patch a slot.
            unsafe {
                cpu.cast::<u32>().write(chunk.len() as u32);
                let out = cpu.add(32).cast::<HeapPatch>();
                for (k, &i) in chunk.iter().enumerate() {
                    out.add(k).write_unaligned(HeapPatch {
                        slot: i,
                        from: if copy { dirty.from[&i] } else { u32::MAX },
                        entry: entry(i),
                    });
                }
            }
            pieces.push((buffer, offset, chunk.len() as u32));
            entry_pieces += usize::from(!copy);
        }
    }
    let mut ahead = std::mem::take(&mut dirty.ahead);
    let mut views = std::mem::take(&mut dirty.views);
    if !fits {
        // No kernel (no Metal compiler at build) or no memory: in place, as
        // without the switch (translations queued are dropped: the CPU's
        // memory holds what it wrote).
        pieces.clear();
        ahead.clear();
        views.clear();
        if let Some(heap) = heap_cpu(slots) {
            for &i in &dirty.list {
                // SAFETY: a slot of the heap's Metal buffer.
                unsafe {
                    ((heap + i as usize * ENTRY) as *mut tarpon_metal::DescriptorEntry)
                        .write_unaligned(entry(i))
                };
            }
        }
    }
    let Dirty {
        bits, list, from, ..
    } = &mut *dirty;
    for &i in list.iter() {
        bits[i as usize / 64] &= !(1u64 << (i % 64));
    }
    list.clear();
    from.clear();
    drop(dirty);
    PATCHED.fetch_add(n as u64, Ordering::Relaxed);
    submit::add(submit::S::HeapPatches, n as u64);
    // The CPU's entries first, then the translations, then copies out of
    // slots either wrote. Translations read the records as they are when
    // the GPU runs them and write only the kinds they make, so where the
    // CPU wrote a slot whose record is one of those since (a heap's slots
    // made null when it was made, a slot the CPU made before the view's
    // row existed and handed over since), the translation's entry is the
    // slot's; where the record is one the CPU makes, it leaves the slot.
    let pso = pso.filter(|_| !pieces.is_empty());
    let (entries, copies) = pieces.split_at(entry_pieces);
    let mut begun = false;
    if let Some(pso) = pso
        && !entries.is_empty()
    {
        // Earlier work that bound the heap reads the slots these rewrite.
        batch.heap_write_begin(p.buffer);
        begun = true;
        dispatch_pieces(batch, pso, p.buffer, entries);
    }
    // Constants named whole (`heaps`), then views from their rows (they
    // leave constants' records): each translation of a heap in a row
    // begins with the heap's write.
    let constants = heaps::encode_ahead(batch, &mut ahead);
    let views = gpu_views::encode_ahead(batch, &mut views, p.buffer, begun || constants);
    begun |= constants || views;
    submit::add(submit::S::HeapPatchUs, started.elapsed().as_micros() as u64);
    if let Some(pso) = pso
        && !copies.is_empty()
    {
        if !begun {
            batch.heap_write_begin(p.buffer);
            begun = true;
        }
        dispatch_pieces(batch, pso, p.buffer, copies);
    }
    if submit::profile() {
        batch.what = Some(format!("heap patches of {n} slots"));
    }
    if begun {
        // Later work that binds the heap reads what these wrote.
        batch.heap_write_end(p.buffer);
    }
}

/// Dispatches `heap_patch` over `pieces` (buffer, offset, count) of a
/// heap's patches (Metal buffer `heap`) in the batch's compute encoder,
/// behind a barrier where a dispatch came before them in it.
fn dispatch_pieces(batch: &mut Batch, pso: Handle, heap: Handle, pieces: &[(Handle, u64, u32)]) {
    let resident = residency::active();
    for (k, &(buffer, offset, count)) in pieces.iter().enumerate() {
        batch.encode_compute_helper("view patches", |chain, earlier| {
            if k == 0 && earlier > 0 {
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
            for (index, (b, at)) in [(buffer, offset + 32), (heap, 0), (buffer, offset)]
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
                for resource in [buffer, heap] {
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
                    width: u64::from(count).div_ceil(64),
                    height: 1,
                    depth: 1,
                },
            });
        });
    }
}

/// The CPU address of a patched heap's Metal buffer.
fn heap_cpu(slots: &Slots) -> Option<usize> {
    slots.patched.as_ref().map(|p| p.cpu)
}

/// Whether a heap written in GPU order has slots queued for the next head.
pub(crate) fn queued() -> bool {
    HEAPS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(|s| s.patched.as_ref())
        .any(|p| {
            let d = p.lock();
            !(d.list.is_empty() && d.ahead.is_empty() && d.views.is_empty())
        })
}
