//! Encoding a command list's commands for Metal, in order, into the
//! submission's command buffers (`submit::Batch`).

use std::collections::HashMap;

use super::*;
use cmds::Out;
use order::Span;
use submit::{Batch, Open};
use tarpon_metal::render::Chain;
use tarpon_metal::{
    CmdBase, CmdCopyBuffer, CmdCopyBufferToTexture, CmdCopyTextureToBuffer,
    CmdCopyTextureToTexture, CmdDispatch, CmdDispatchIndirect, CmdFillBuffer, CmdMemoryBarrier,
    CmdSetBuffer, CmdSetPso, CmdUseResource, Origin, Size, USAGE_READ, USAGE_SAMPLE, USAGE_WRITE,
    bind, blit, compute, scope,
};

/// Borrowed view of a bound root argument.
#[derive(Clone, Copy)]
pub(crate) enum RootRef<'a> {
    Constants(&'a [u32]),
    Va(u64),
}

/// Owned fallback storage for root parameters `>= 64`.
#[derive(Clone)]
enum ExtraRoot {
    Constants(Vec<u32>),
    Va(u64),
}

/// Reusable storage for one inline root parameter (`0..64`), keeping its
/// `constants` buffer across resets and VA/constant transitions.
#[derive(Default, Clone)]
struct RootSlot {
    is_va: bool,
    va: u64,
    constants: Vec<u32>,
}

/// Flat root-argument table indexed directly by root parameter `0..64` with a
/// bitmask of currently set parameters (O(1) update, O(set bits) iteration,
/// zero `BTreeMap` or `Vec` churn across command lists).
#[derive(Default, Clone)]
pub(crate) struct Roots {
    present: u64,
    slots: Vec<RootSlot>,
    extra: BTreeMap<u32, ExtraRoot>,
}

impl Roots {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.present = 0;
        if !self.extra.is_empty() {
            self.extra.clear();
        }
    }

    #[inline]
    pub(crate) fn set_va(&mut self, param: u32, va: u64) {
        if param < 64 {
            let p = param as usize;
            if self.slots.len() <= p {
                self.slots.resize_with(p + 1, RootSlot::default);
            }
            let slot = &mut self.slots[p];
            slot.is_va = true;
            slot.va = va;
            self.present |= 1u64 << p;
        } else {
            self.extra.insert(param, ExtraRoot::Va(va));
        }
    }

    #[inline]
    pub(crate) fn set_constants(&mut self, param: u32, offset: u32, values: &[u32]) {
        if param < 64 {
            let p = param as usize;
            if self.slots.len() <= p {
                self.slots.resize_with(p + 1, RootSlot::default);
            }
            let mask = 1u64 << p;
            let slot = &mut self.slots[p];
            if self.present & mask == 0 || slot.is_va {
                slot.constants.clear();
                slot.is_va = false;
                self.present |= mask;
            }
            let start = offset as usize;
            let end = start + values.len();
            if slot.constants.len() < end {
                slot.constants.resize(end, 0);
            }
            slot.constants[start..end].copy_from_slice(values);
        } else {
            let entry = self
                .extra
                .entry(param)
                .or_insert_with(|| ExtraRoot::Constants(Vec::new()));
            if !matches!(entry, ExtraRoot::Constants(_)) {
                *entry = ExtraRoot::Constants(Vec::new());
            }
            if let ExtraRoot::Constants(v) = entry {
                let start = offset as usize;
                let end = start + values.len();
                if v.len() < end {
                    v.resize(end, 0);
                }
                v[start..end].copy_from_slice(values);
            }
        }
    }

    /// Calls `f(param, root)` for every currently bound root parameter in
    /// ascending parameter order.
    #[inline]
    pub(crate) fn for_each<'a>(&'a self, mut f: impl FnMut(u32, RootRef<'a>)) {
        let mut mask = self.present;
        while mask != 0 {
            let p = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let slot = &self.slots[p];
            let r = if slot.is_va {
                RootRef::Va(slot.va)
            } else {
                RootRef::Constants(&slot.constants)
            };
            f(p as u32, r);
        }
        for (&param, root) in &self.extra {
            let r = match root {
                ExtraRoot::Constants(v) => RootRef::Constants(v),
                ExtraRoot::Va(va) => RootRef::Va(*va),
            };
            f(param, r);
        }
    }
}

/// Reusable per-list encoding state kept across the lists of one
/// `ExecuteCommandLists` submission to avoid per-list container allocations.
#[derive(Default)]
pub(crate) struct State {
    heaps: Vec<(D3D12_DESCRIPTOR_HEAP_TYPE, Handle, &'static Slots)>,
    pipeline: Option<ID3D12PipelineState>,
    roots: Roots,
    /// The compute roots' generation (`Batch::next_generation`).
    roots_generation: u64,
    gfx: draw::Gfx,
    /// A resource barrier came since the last dispatch.
    barrier: bool,
    /// What set [`State::barrier`] ([`why`]), for the frame line's count of
    /// the memory barriers between dispatches by cause.
    barrier_why: u8,
    /// A geometry pipeline's indirect draws' groups, by command, worked out
    /// on the GPU before the pass they are in ([`geometry_groups`]).
    groups: HashMap<usize, (Handle, u64)>,
    /// `TARPON_EXACT_BARRIERS=1`: the exact dependency barriers between
    /// dispatches ([`exact::Exact`]) — what the dispatches since the last
    /// memory barrier wrote, and a list barrier awaiting the next
    /// dispatch's set.
    exact: exact::Exact,
}

impl State {
    fn reset(&mut self, batch: &mut Batch) {
        self.heaps.clear();
        self.pipeline = None;
        self.roots.clear();
        self.roots_generation = batch.next_generation();
        self.gfx.reset(batch.next_generation());
        // A list starts behind everything before it, its first dispatch
        // behind a barrier too: where encoders are ordered as D3D12 orders
        // them, and where dispatches in one encoder overlap
        // (`TARPON_D3D12_DISPATCH_BARRIERS=d3d12`), whose compute encoder
        // goes on from the list before. Without it there, a list's first
        // dispatch ran beside the last one of the list before and read what
        // that had not written yet (`tests/order.rs`,
        // `later_lists_and_submissions_read_what_earlier_ones_wrote`).
        self.barrier = order::mode() == order::Mode::D3d12 || submit::concurrent_dispatches();
        self.barrier_why = if self.barrier { why::LIST } else { 0 };
        // A new list starts behind everything before it: nothing the exact
        // barriers keep from earlier lists matters, and no earlier list's
        // barrier stands beside this one's dispatches.
        self.exact.clear();
        if !self.groups.is_empty() {
            self.groups.clear();
        }
    }
}

/// What set [`State::barrier`], for [`submit::dispatch_barrier`].
mod why {
    /// A resource barrier of the list.
    pub(super) const BARRIER: u8 = 1;
    /// A UAV clear kept apart from the work around it.
    pub(super) const CLEAR: u8 = 2;
    /// An indirect dispatch, for its records.
    pub(super) const INDIRECT: u8 = 4;
    /// The list's start.
    pub(super) const LIST: u8 = 8;
    /// A barrier naming a buffer this dispatch and one before it bind
    /// (`TARPON_D3D12_NAMED_BARRIERS`).
    pub(super) const NAMED: u8 = 16;
    /// A list's barrier that stands because the dispatch reads or writes
    /// what a dispatch since the last memory barrier wrote
    /// (`TARPON_EXACT_BARRIERS`, [`crate::exact`]).
    pub(super) const EXACT: u8 = 32;
}

/// The first 16 bytes at `offset` in the Metal buffer `buffer`, where the
/// CPU reaches it, for the trace.
fn peek_buffer(buffer: Handle, offset: u64) -> String {
    let va = BUFFERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(_, (_, h))| *h == buffer)
        .map(|(va, _)| *va);
    peek(va.map(|v| v + offset))
}

/// The first 16 bytes of `texture` at `level`, `slice` and `origin`,
/// copied out, for the trace.
fn peek_texture(gpu: &Gpu, texture: Handle, level: u32, slice: u32, origin: [u32; 3]) -> String {
    let Some((b, _, cpu)) = gpu.wm.new_buffer(
        gpu.device,
        16,
        tarpon_metal::STORAGE_SHARED | crate::untracked(),
    ) else {
        return "(no buffer)".into();
    };
    let c = CmdCopyTextureToBuffer {
        base: CmdBase::new(blit::COPY_TEXTURE_TO_BUFFER),
        src: texture,
        slice,
        level,
        origin: origin3(origin),
        size: size3([1, 1, 1]),
        dst: b,
        offset: 0,
        bytes_per_row: 16,
        bytes_per_image: 16,
    };
    run_blit(gpu, &c.base);
    // SAFETY: the buffer's 16 bytes, written by the finished copy.
    let out = format!("{:02x?}", unsafe { std::slice::from_raw_parts(cpu, 16) });
    // SAFETY: our buffer, released once.
    unsafe { (gpu.wm.NSObject_release)(b) };
    out
}

/// The first 16 bytes at GPU address `va`, where the CPU reaches it.
fn peek(va: Option<u64>) -> String {
    match va.and_then(cpu_at) {
        // SAFETY: a CPU-visible buffer's memory, at least 16 bytes in
        // (buffers take whole pages).
        Some(p) => format!("{:02x?}", unsafe { std::slice::from_raw_parts(p, 16) }),
        None => "(not CPU-visible)".into(),
    }
}

/// A line about `cmd` for the trace.
fn describe(cmd: &Cmd) -> String {
    match cmd {
        Cmd::Heaps(h) => format!(
            "heaps {:?}",
            h.iter().map(|(k, b, _)| (k.0, *b)).collect::<Vec<_>>()
        ),
        Cmd::Pipeline(_) => "pipeline".into(),
        Cmd::Constants {
            graphics,
            param,
            offset,
            values,
        } => {
            format!("constants g={graphics} p={param} at {offset} {values:x?}")
        }
        Cmd::Table {
            graphics,
            param,
            gpu,
        } => format!(
            "table g={graphics} p={param} {gpu:#x}, first {:x?}",
            descriptor_at(*gpu).map(|e| (e.gpu_va, e.texture_view_id, e.metadata))
        ),
        Cmd::RootView {
            graphics,
            param,
            va,
        } => format!("root view g={graphics} p={param} {va:#x}"),
        Cmd::Dispatch(g) => format!("dispatch {g:?}"),
        Cmd::CopyBuffer {
            dst,
            dst_offset,
            src,
            src_offset,
            len,
        } => {
            format!("copy buffer {src:#x}+{src_offset:#x} -> {dst:#x}+{dst_offset:#x} {len:#x}")
        }
        Cmd::BufferToTexture {
            src,
            offset,
            row,
            size,
            dst,
            level,
            slice,
            origin,
            ..
        } => format!(
            "buffer {src:#x}+{offset:#x} row {row} -> texture {dst:#x} level {level} slice {slice} at {origin:?} {size:?}, source {}",
            peek_buffer(*src, *offset)
        ),
        Cmd::TextureToBuffer {
            src,
            level,
            slice,
            size,
            dst,
            offset,
            row,
            ..
        } => format!(
            "texture {src:#x} level {level} slice {slice} {size:?} -> buffer {dst:#x}+{offset:#x} row {row}"
        ),
        Cmd::TextureToTexture { src, dst, size, .. } => {
            format!("texture {src:#x} -> texture {dst:#x} {size:?}")
        }
        Cmd::Draw {
            vertices,
            instances,
            ..
        } => format!("draw {vertices}x{instances}"),
        Cmd::DrawIndexed {
            indices, instances, ..
        } => format!("draw indexed {indices}x{instances}"),
        Cmd::DispatchMesh(g) => format!("dispatch mesh {g:?}"),
        Cmd::Indirect { max, offset, .. } => format!("indirect max {max} at {offset:#x}"),
        Cmd::ClearUav { va, len, words, .. } => format!("clear uav {va:#x} {len:#x} {words:x?}"),
        Cmd::Barrier { aliasing, .. } => {
            if *aliasing {
                "barrier (aliasing)".into()
            } else {
                "barrier".into()
            }
        }
        Cmd::Translate(t) => format!("heap translation {t:?}"),
        _ => "state".into(),
    }
}

/// Runs the blit command `c` in a command buffer of its own and waits for
/// it (the trace's look at a texture, after the GPU did all before).
fn run_blit(gpu: &Gpu, c: &CmdBase) {
    let wm = gpu.wm;
    let _encoding = tarpon_metal::encoding::enter();
    // SAFETY: winemetal calls on objects of ours; the command lives on this
    // stack until `encodeCommands` returns; the autorelease pool holds the
    // command buffer and encoder until the work is done.
    unsafe {
        let pool = (wm.NSAutoreleasePool_alloc_init)();
        let cmdbuf = (wm.MTLCommandQueue_commandBuffer)(gpu.queue);
        let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
        (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, c);
        (wm.MTLCommandEncoder_endEncoding)(encoder);
        (wm.MTLCommandBuffer_commit)(cmdbuf);
        (wm.MTLCommandBuffer_waitUntilCompleted)(cmdbuf);
        (wm.NSObject_release)(pool);
    }
}

/// For the trace's looks at what a command wrote: commits what `batch`
/// holds and waits until the GPU did everything committed.
fn trace_finish(batch: &mut Batch) {
    // Clears kept for the next pass first (`TARPON_D3D12_CLEARS_AHEAD`).
    batch.settle_clears(actions::EndWhy::Submit);
    batch.commit();
    submit::wait_idle();
}

/// Why encoding a list can wait for the GPU ([`may_drain`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrainWhy {
    /// `TARPON_D3D12_INDIRECT=cpu`: every `ExecuteIndirect` is read on the CPU.
    IndirectCpu,
    /// An `ExecuteIndirect` with a count buffer of a plain pipeline or a
    /// dispatch (kept off whole: the kernel's own limits decide).
    Counted,
    /// An indirect draw whose pipeline in the list is none or no graphics
    /// pipeline (`draw::counts_on_gpu` is false and it has no geometry).
    NoPlainPipeline,
    /// An indirect draw of a geometry pipeline that the groups' kernel does
    /// not take (`geometry_groups` makes no job for it).
    GeometryNoJob,
    /// The records (or a geometry draw's count) are in no buffer we know.
    NoSpan,
    /// A UAV clear of a buffer the CPU clears (`clear_uav`).
    CpuClear,
}

/// Number of [`DrainWhy`] values.
#[allow(dead_code)]
pub(crate) const DRAIN_WHYS: usize = 6;

/// The pipeline of our kernel that works out a geometry pipeline's groups
/// ([`geometry_groups`]).
fn groups_kernel(gpu: &Gpu) -> Option<Handle> {
    static PSO: OnceLock<Option<Handle>> = OnceLock::new();
    kernel(gpu, &PSO, c"geometry_groups")
}

/// Whether encoding `recorded` can wait for the GPU, or for everything
/// before it to be committed and released (`Batch::drain`, which waits for
/// a hold's release first), and why: an `ExecuteIndirect` the GPU cannot
/// take the records of, and a UAV clear of a buffer the CPU does. Decided
/// from the commands alone, in the direction of "can": each test below is a
/// condition of [`indirect_on_gpu`]'s `false` returns (and of
/// [`geometry_groups`]' jobs, which a geometry pipeline's draws need), or of
/// `clear_uav`'s CPU path, with the state `run` has at the command: a list
/// starts with no pipeline, no heaps and topology 0 (`State::reset`), and
/// only `Pipeline` and `Topology` commands of the list change what these
/// tests read. A submission under a park hold is cut in parts only if no
/// list can drain (`parallel::decide`): a part that waited for the release
/// would wait with the encoder lock the landing's staging batch needs.
pub(crate) fn may_drain(recorded: &Recorded) -> Option<DrainWhy> {
    let mut pipeline: Option<&ID3D12PipelineState> = None;
    let mut topology = D3D_PRIMITIVE_TOPOLOGY(0);
    for cmd in &recorded.cmds {
        match cmd {
            Cmd::Pipeline(p) => pipeline = Some(p),
            Cmd::Topology(t) => topology = *t,
            Cmd::Indirect {
                signature,
                max,
                args,
                offset,
                count,
                count_offset,
            } => {
                let Ok(sig) = signature.cast_object_ref::<indirect::Signature>() else {
                    // Skipped by `run`.
                    continue;
                };
                if !submit::indirect_on_gpu() {
                    return Some(DrainWhy::IndirectCpu);
                }
                let Some(r) = resource::of(Some(args)) else {
                    return Some(DrainWhy::NoSpan);
                };
                if sig.op == indirect::Op::Dispatch || draw::geometry_of(pipeline).is_none() {
                    if sig.op != indirect::Op::Dispatch && !draw::counts_on_gpu(pipeline) {
                        return Some(DrainWhy::NoPlainPipeline);
                    }
                    if count.is_some() {
                        return Some(DrainWhy::Counted);
                    }
                    if buffer_span(r.gpu + *offset).is_none() {
                        return Some(DrainWhy::NoSpan);
                    }
                    continue;
                }
                // A geometry pipeline's draw runs on the GPU only with a job
                // of `geometry_groups` (made at the draw itself: the look
                // ahead starts there, so no barrier can have ended it).
                let words = if sig.op == indirect::Op::DrawIndexed { 5 } else { 4 };
                let stride = u64::from(sig.stride).max(4 * words);
                let fit = r.desc.Width.saturating_sub(*offset).saturating_sub(4 * words) / stride
                    + u64::from(r.desc.Width >= offset + 4 * words);
                let n = u64::from(*max).min(fit);
                let geometry = draw::geometry_of(pipeline);
                let grouped = recorded.has_geometry
                    && geometry.is_some_and(|g| draw::geometry_groups(g, topology).is_some());
                if !grouped
                    || n == 0
                    || !stride.is_multiple_of(4)
                    || gpu().and_then(groups_kernel).is_none()
                {
                    return Some(DrainWhy::GeometryNoJob);
                }
                if buffer_span(r.gpu + *offset).is_none() {
                    return Some(DrainWhy::NoSpan);
                }
                if let Some(c) = count
                    && resource::of(Some(c))
                        .filter(|c| c.desc.Width >= count_offset + 4)
                        .and_then(|c| buffer_span(c.gpu + count_offset))
                        .is_none()
                {
                    return Some(DrainWhy::NoSpan);
                }
            }
            Cmd::ClearUav { resource, va, len, .. } => {
                let Some(r) = resource::of(Some(resource)) else {
                    continue;
                };
                if r.texture != 0 {
                    continue;
                }
                let start = if *va == 0 { 0 } else { va.saturating_sub(r.gpu) };
                let _ = len;
                if (buffer_span(r.gpu + start).is_none() || start % 4 != 0) && !r.cpu.is_null() {
                    return Some(DrainWhy::CpuClear);
                }
            }
            _ => {}
        }
    }
    None
}

/// The part of [`prof`] a command's time goes to.
fn part(cmd: &Cmd) -> prof::P {
    use prof::P;
    match cmd {
        Cmd::Heaps(_)
        | Cmd::Pipeline(_)
        | Cmd::Targets { .. }
        | Cmd::Topology(_)
        | Cmd::Viewports(_)
        | Cmd::Scissors(_)
        | Cmd::VertexBuffers { .. }
        | Cmd::IndexBuffer(_)
        | Cmd::BlendFactor(_)
        | Cmd::StencilRef(_) => P::State,
        Cmd::Constants { .. } | Cmd::Table { .. } | Cmd::RootView { .. } => P::Roots,
        Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::DispatchMesh(_) => P::Draw,
        Cmd::Dispatch(_) => P::Dispatch,
        Cmd::Indirect { signature, .. } => {
            match signature.cast_object_ref::<indirect::Signature>() {
                Ok(sig) if sig.op == indirect::Op::Dispatch => P::IndirectDispatches,
                _ => P::IndirectDraws,
            }
        }
        Cmd::CopyBuffer { .. }
        | Cmd::BufferToTexture { .. }
        | Cmd::TextureToBuffer { .. }
        | Cmd::TextureToTexture { .. } => P::Copy,
        Cmd::ClearColor { .. } | Cmd::ClearDepth { .. } => P::Clear,
        Cmd::ClearUav { .. } => P::ClearUav,
        Cmd::Barrier { .. } => P::Barrier,
        Cmd::Translate(_) | Cmd::Metal(_) | Cmd::Queue(_) | Cmd::Event(_) | Cmd::Discard { .. } => {
            P::Other
        }
    }
}

/// Encodes `recorded` in order into `batch`, reusing `s` across the lists of
/// one submission. Each command opens the encoder it needs (ending the one open
/// before), so only draws and the state they use keep a render pass open.
pub(crate) fn run(recorded: &Recorded, s: &mut State, batch: &mut Batch) {
    let cmds = &recorded.cmds;
    let has_geometry = recorded.has_geometry;
    let gpu = batch.gpu;
    if trace_on() {
        eprintln!("tarpon-d3d12 trace: a list of {} commands", cmds.len());
        for cmd in cmds {
            eprintln!("tarpon-d3d12 trace:   {}", describe(cmd));
        }
    }
    s.reset(batch);
    batch.list_start();
    // A pass open from the list before keeps what it was given, but not
    // the pipeline variant it found for that list's pipeline object.
    if let Open::Render(pass) = &mut batch.open {
        pass.bound.forget_variant();
    }
    let mut scanned = 0;
    // A row of heap translations since its last barrier (`heaps::encode`).
    let mut translations = Vec::new();
    let timed = queues::on();
    // The title's dispatches encoded ahead of the pass they stood in
    // (`dispatches_ahead`), by command.
    let mut hoisted: Vec<usize> = Vec::new();
    let counting = actions::counting();
    // Where the cheap proof runs, a copy of a texture takes it out of the
    // memoryless set as the replay meets it (`actions::note_copy`), instead
    // of a walk of the submission's lists at its start.
    let mark_copies =
        counting && actions::memoryless() && actions::memproof() != actions::Memproof::Off;
    for (at, cmd) in cmds.iter().enumerate() {
        if counting {
            batch.cursor.at = at;
        }
        if mark_copies {
            actions::note_copy(cmd);
        }
        let draw_like = matches!(
            cmd,
            Cmd::Draw { .. }
                | Cmd::DrawIndexed { .. }
                | Cmd::DispatchMesh(_)
                | Cmd::Indirect { .. }
        );
        // `TARPON_D3D12_DISPATCHES_AHEAD`: at a draw that opens a pass.
        if draw_like
            && dispatches_ahead()
            && !matches!(batch.open, Open::Render(_))
            && !matches!(cmd, Cmd::Indirect { signature, .. }
                if signature.cast_object_ref::<indirect::Signature>().is_ok_and(|sig| sig.op == indirect::Op::Dispatch))
        {
            let _t = prof::time(prof::P::Scan);
            hoist_dispatches(gpu, batch, s, cmds, at, &mut hoisted);
        }
        if has_geometry && at >= scanned && draw_like {
            let _t = prof::time(prof::P::Scan);
            let mut groups = std::mem::take(&mut s.groups);
            scanned = geometry_groups(batch, s, cmds, at, &mut groups, &hoisted);
            s.groups = groups;
        }
        let _t = if prof::on() {
            prof::time(part(cmd))
        } else {
            prof::Timer::off()
        };
        match cmd {
            Cmd::Heaps(h) => {
                s.heaps.clear();
                s.heaps.extend_from_slice(h);
            }
            Cmd::Pipeline(p) => s.pipeline = Some(p.clone()),
            Cmd::Constants {
                graphics,
                param,
                offset,
                values,
            } => {
                if *graphics {
                    s.gfx.roots_generation = batch.next_generation();
                    s.gfx.roots.set_constants(*param, *offset, values);
                } else {
                    s.roots_generation = batch.next_generation();
                    s.roots.set_constants(*param, *offset, values);
                }
            }
            Cmd::Table {
                graphics,
                param,
                gpu,
            } => {
                if *graphics {
                    s.gfx.roots_generation = batch.next_generation();
                    s.gfx.roots.set_va(*param, *gpu);
                } else {
                    s.roots_generation = batch.next_generation();
                    s.roots.set_va(*param, *gpu);
                }
            }
            Cmd::RootView {
                graphics,
                param,
                va,
            } => {
                if *graphics {
                    s.gfx.roots_generation = batch.next_generation();
                    s.gfx.roots.set_va(*param, *va);
                } else {
                    s.roots_generation = batch.next_generation();
                    s.roots.set_va(*param, *va);
                }
            }
            Cmd::Dispatch(_) if debug::skip("dispatch") => {}
            // Encoded ahead of the pass it stood in.
            Cmd::Dispatch(_) if hoisted.contains(&at) => {}
            Cmd::Dispatch(groups) => {
                batch.note_title_dispatch(true);
                dispatch(gpu, batch, s, *groups, None);
                if trace_on() {
                    trace_finish(batch);
                    s.roots.for_each(|param, root| {
                        if let RootRef::Va(va) = root {
                            eprintln!(
                                "tarpon-d3d12 trace:   after the dispatch, root {param}: {}",
                                peek(Some(va))
                            );
                        }
                    });
                }
            }
            Cmd::Targets { colors, depth } => {
                s.gfx.colors.clear();
                s.gfx.colors.extend_from_slice(colors);
                s.gfx.depth = *depth;
            }
            Cmd::ClearColor { target, color } => {
                draw::clear(
                    gpu,
                    batch,
                    std::slice::from_ref(target),
                    None,
                    draw::Clear::Color(*color),
                );
            }
            Cmd::ClearDepth {
                target,
                depth,
                stencil,
            } => draw::clear(
                gpu,
                batch,
                &[],
                Some(*target),
                draw::Clear::Depth(*depth, *stencil),
            ),
            Cmd::Topology(t) => s.gfx.topology = *t,
            Cmd::Viewports(v) => {
                s.gfx.viewports.clear();
                s.gfx.viewports.extend_from_slice(v);
            }
            Cmd::Scissors(r) => {
                s.gfx.scissors.clear();
                s.gfx.scissors.extend_from_slice(r);
            }
            Cmd::VertexBuffers { start, views } => {
                for (i, v) in views.iter().enumerate() {
                    s.gfx.set_vb(start + i as u32, *v);
                }
            }
            Cmd::IndexBuffer(ib) => s.gfx.ib = *ib,
            Cmd::BlendFactor(f) => s.gfx.blend = *f,
            Cmd::StencilRef(r) => s.gfx.stencil_ref = *r,
            Cmd::Draw {
                vertices,
                instances,
                first_vertex,
                first_instance,
            } => draw::draw(
                gpu,
                batch,
                s.pipeline.as_ref(),
                &s.heaps,
                &s.gfx,
                draw::Kind::Draw {
                    vertices: *vertices,
                    instances: *instances,
                    first_vertex: *first_vertex,
                    first_instance: *first_instance,
                },
                None,
                None,
            ),
            Cmd::DrawIndexed {
                indices,
                instances,
                first_index,
                base_vertex,
                first_instance,
            } => draw::draw(
                gpu,
                batch,
                s.pipeline.as_ref(),
                &s.heaps,
                &s.gfx,
                draw::Kind::Indexed {
                    indices: *indices,
                    instances: *instances,
                    first_index: *first_index,
                    base_vertex: *base_vertex,
                    first_instance: *first_instance,
                },
                None,
                None,
            ),
            Cmd::DispatchMesh(groups) => draw::draw(
                gpu,
                batch,
                s.pipeline.as_ref(),
                &s.heaps,
                &s.gfx,
                draw::Kind::Mesh(*groups),
                None,
                None,
            ),
            Cmd::CopyBuffer {
                dst,
                dst_offset,
                src,
                src_offset,
                len,
            } => {
                if *len > 0 {
                    let c = CmdCopyBuffer {
                        base: CmdBase::new(blit::COPY_BUFFER_TO_BUFFER),
                        src: *src,
                        src_offset: *src_offset,
                        dst: *dst,
                        dst_offset: *dst_offset,
                        length: *len,
                    };
                    batch.copy(
                        c,
                        || "buffer to buffer".into(),
                        Span::bytes(*src, *src_offset, *len),
                        Span::bytes(*dst, *dst_offset, *len),
                    );
                }
            }
            Cmd::BufferToTexture {
                src,
                offset,
                row,
                image,
                size,
                dst,
                level,
                slice,
                origin,
            } => {
                let c = CmdCopyBufferToTexture {
                    base: CmdBase::new(blit::COPY_BUFFER_TO_TEXTURE),
                    src: *src,
                    src_offset: *offset,
                    bytes_per_row: *row,
                    bytes_per_image: *image,
                    size: size3(*size),
                    dst: *dst,
                    slice: *slice,
                    level: *level,
                    origin: origin3(*origin),
                };
                if submit::enctime() {
                    submit::copy_note(
                        "buffer to texture",
                        rows_extent(*row, *image, *size),
                        *level,
                        *size,
                    );
                }
                batch.copy(
                    c,
                    || "buffer to texture".into(),
                    Span::bytes(*src, *offset, rows_extent(*row, *image, *size)),
                    Span::texels(*dst, *level, *slice, *origin, *size),
                );
                if trace_on() {
                    trace_finish(batch);
                    eprintln!(
                        "tarpon-d3d12 trace:   the texture after it: {}",
                        peek_texture(gpu, *dst, *level, *slice, *origin)
                    );
                }
            }
            Cmd::TextureToBuffer {
                src,
                level,
                slice,
                origin,
                size,
                dst,
                offset,
                row,
                image,
            } => {
                let c = CmdCopyTextureToBuffer {
                    base: CmdBase::new(blit::COPY_TEXTURE_TO_BUFFER),
                    src: *src,
                    slice: *slice,
                    level: *level,
                    origin: origin3(*origin),
                    size: size3(*size),
                    dst: *dst,
                    offset: *offset,
                    bytes_per_row: *row,
                    bytes_per_image: *image,
                };
                if submit::enctime() {
                    submit::copy_note(
                        "texture to buffer",
                        rows_extent(*row, *image, *size),
                        *level,
                        *size,
                    );
                }
                batch.copy(
                    c,
                    || "texture to buffer".into(),
                    Span::texels(*src, *level, *slice, *origin, *size),
                    Span::bytes(*dst, *offset, rows_extent(*row, *image, *size)),
                );
            }
            Cmd::TextureToTexture {
                src,
                src_level,
                src_slice,
                src_origin,
                size,
                dst,
                dst_level,
                dst_slice,
                dst_origin,
                via,
                src_block,
                dst_size,
            } => {
                if *via != 0 {
                    blocks_copy(
                        batch,
                        (*src, *src_level, *src_slice, *src_origin, *size),
                        (*dst, *dst_level, *dst_slice, *dst_origin, *dst_size),
                        *via,
                        *src_block,
                    );
                } else {
                    let c = CmdCopyTextureToTexture {
                        base: CmdBase::new(blit::COPY_TEXTURE_TO_TEXTURE),
                        src: *src,
                        src_slice: *src_slice,
                        src_level: *src_level,
                        src_origin: origin3(*src_origin),
                        src_size: size3(*size),
                        dst: *dst,
                        dst_slice: *dst_slice,
                        dst_level: *dst_level,
                        dst_origin: origin3(*dst_origin),
                    };
                    batch.copy(
                        c,
                        || "texture to texture".into(),
                        Span::texels(*src, *src_level, *src_slice, *src_origin, *size),
                        Span::texels(*dst, *dst_level, *dst_slice, *dst_origin, *size),
                    );
                }
            }
            Cmd::ClearUav {
                resource,
                va,
                len,
                words,
                float,
            } => {
                // Where encoders overlap, a UAV clear is kept apart from the
                // work before and after it, barrier or not.
                let apart = order::mode() == order::Mode::D3d12;
                if apart {
                    batch.end_why = Some(actions::EndWhy::Ours);
                    batch.full_barrier();
                }
                clear_uav(batch, resource, *va, *len, *words, *float);
                if apart {
                    batch.end_why = Some(actions::EndWhy::Ours);
                    batch.full_barrier();
                    s.barrier = true;
                    s.barrier_why |= why::CLEAR;
                }
            }
            Cmd::Indirect {
                signature,
                max,
                args,
                offset,
                count,
                count_offset,
            } => {
                let Ok(sig) = signature.cast_object_ref::<indirect::Signature>() else {
                    continue;
                };
                if sig.op == indirect::Op::Dispatch {
                    batch.note_title_dispatch(false);
                }
                let counted = count.as_ref().map(|c| (c, *count_offset));
                let geometry = if has_geometry {
                    s.groups.get(&at).copied()
                } else {
                    None
                };
                if submit::indirect_on_gpu()
                    && indirect_on_gpu(batch, s, sig, (*max, args, *offset), counted, geometry)
                {
                    continue;
                }
                // Read on the CPU, once the GPU has done what came before.
                let _cpu = prof::time(prof::P::IndirectCpu);
                batch.drain(if count.is_some() {
                    submit::Drain::Counted
                } else if submit::indirect_on_gpu() {
                    submit::Drain::Geometry
                } else {
                    submit::Drain::Indirect
                });
                let records =
                    indirect::records(sig, *max, args, *offset, count.as_ref(), *count_offset);
                submit::add(submit::S::IndirectCpu, records.len() as u64);
                for r in records {
                    let kind = match sig.op {
                        indirect::Op::Dispatch => {
                            if r[0] != 0 && r[1] != 0 && r[2] != 0 {
                                dispatch(gpu, batch, s, [r[0], r[1], r[2]], None);
                            }
                            continue;
                        }
                        indirect::Op::Draw => draw::Kind::Draw {
                            vertices: r[0],
                            instances: r[1],
                            first_vertex: r[2],
                            first_instance: r[3],
                        },
                        indirect::Op::DrawIndexed => draw::Kind::Indexed {
                            indices: r[0],
                            instances: r[1],
                            first_index: r[2],
                            base_vertex: r[3] as i32,
                            first_instance: r[4],
                        },
                        indirect::Op::DispatchMesh => draw::Kind::Mesh([r[0], r[1], r[2]]),
                    };
                    let empty = match kind {
                        draw::Kind::Draw {
                            vertices,
                            instances,
                            ..
                        } => vertices == 0 || instances == 0,
                        draw::Kind::Indexed {
                            indices, instances, ..
                        } => indices == 0 || instances == 0,
                        draw::Kind::Mesh(g) => g.contains(&0),
                    };
                    if !empty {
                        draw::draw(
                            gpu,
                            batch,
                            s.pipeline.as_ref(),
                            &s.heaps,
                            &s.gfx,
                            kind,
                            None,
                            None,
                        );
                    }
                }
            }
            Cmd::Barrier {
                aliasing,
                named,
                transitions,
                after_writes,
                ..
            } => {
                // `TARPON_D3D12_NAMED_BARRIERS=1`: of buffers only root
                // views and indirect arguments reach: it stands before the
                // next dispatch that binds one a dispatch since the last
                // memory barrier bound, and before no other.
                let scoped = !named.is_empty()
                    && crate::named_barriers()
                    && batch.named.complete()
                    && named.iter().all(|n| !crate::maybe_viewed(n.2));
                if *after_writes {
                    submit::add(submit::S::BarriersAfterWrites, 1);
                }
                if scoped {
                    submit::add_kept(submit::S::NamedBarriers, 1);
                    if !batch.named.barrier(named) {
                        submit::add_kept(submit::S::NamedBarriersApart, 1);
                    }
                } else if crate::exact::barriers() {
                    // `TARPON_EXACT_BARRIERS=1`: the decision goes to the
                    // next dispatch (D2 step 2): a memory barrier stands
                    // before it if and only if it reads or writes what a
                    // dispatch since the last memory barrier wrote
                    // ([`crate::exact`]). The title's barrier positions
                    // remain the upper bound.
                    s.exact.pending = true;
                } else if *after_writes || !crate::barrier_scope() {
                    // `TARPON_D3D12_BARRIER_SCOPE=1`: between dispatches
                    // only where it is behind unordered writes (a transition
                    // out of any other state names a resource written, if at
                    // all, in an earlier encoder, which the fence puts first).
                    s.barrier = true;
                    s.barrier_why |= why::BARRIER;
                } else {
                    submit::add_kept(submit::S::BarrierScopeSkipped, 1);
                }
                // `TARPON_COMPUTE_CONCURRENT`: memory two resources share is
                // not told apart by their handles.
                if *aliasing {
                    batch.g2.poison();
                }
                // `TARPON_D3D12_ENCODER_ORDER=exact`: transitions taken by
                // their states.
                if transitions.is_empty() || !order::exact() {
                    batch.barrier_of(*aliasing, transitions);
                } else {
                    batch.transitions(transitions);
                }
            }
            Cmd::Translate(t) => {
                let last = !matches!(cmds.get(at + 1), Some(Cmd::Translate(_)));
                heaps::encode(batch, t, &mut translations, last);
            }
            Cmd::Metal(work) => external::run(batch, work),
            Cmd::Queue(kind) => batch.title_queue(*kind),
            Cmd::Event(event) => batch.names.event(event),
            Cmd::Discard { texture } => batch.discard(*texture),
        }
        // `TARPON_EXACT_BARRIERS=1`: every other command of the list
        // writes memory — a draw, a clear, a copy, indirect work, a heap
        // rewrite, external work — and what it writes is unknown here: it
        // overlaps everything, as an unknown dispatch's set does. The
        // state's commands (bindings, roots, constants, the pipeline, the
        // topologies and view states) write none, and the dispatch's own
        // set joined the union in [`dispatch`].
        if crate::exact::barriers()
            && !matches!(
                cmd,
                Cmd::Heaps(_)
                    | Cmd::Pipeline(_)
                    | Cmd::Constants { .. }
                    | Cmd::Table { .. }
                    | Cmd::RootView { .. }
                    | Cmd::Dispatch(_)
                    | Cmd::Targets { .. }
                    | Cmd::Topology(_)
                    | Cmd::Viewports(_)
                    | Cmd::Scissors(_)
                    | Cmd::VertexBuffers { .. }
                    | Cmd::IndexBuffer(_)
                    | Cmd::BlendFactor(_)
                    | Cmd::StencilRef(_)
                    | Cmd::Barrier { .. }
                    | Cmd::Queue(_)
                    | Cmd::Event(_)
            )
        {
            s.exact.note_other_work();
        }
        if timed && batch.tag == queues::COMPUTE {
            queues::counted(cmd);
        }
    }
    if counting {
        batch.cursor.at = cmds.len();
    }
    batch.list_end();
    // The next list's queue is its own.
    if timed {
        batch.title_queue(0);
    }
}

/// Encodes `ExecuteIndirect`'s `max` records of `sig` from `args` at
/// `offset` as draws or dispatches that take their counts from the records
/// on the GPU; with `count` (a count buffer and its offset), only the first
/// that many run: a kernel of ours copies them out first, the rest as
/// zeros. Whether it could (not for a geometry pipeline's draws, records or
/// a count outside a buffer of ours, or more counted records than
/// [`counted_max`]).
/// A geometry pipeline's draws take their groups from `geometry`
/// ([`GROUPS_RECORD`] a record, made with the count, if any, by
/// [`geometry_groups`]).
fn indirect_on_gpu(
    batch: &mut Batch,
    s: &mut State,
    sig: &indirect::Signature,
    (max, args, offset): (u32, &ID3D12Resource, u64),
    count: Option<(&ID3D12Resource, u64)>,
    geometry: Option<(Handle, u64)>,
) -> bool {
    let gpu = batch.gpu;
    let words: u64 = match sig.op {
        indirect::Op::Dispatch | indirect::Op::DispatchMesh => 3,
        indirect::Op::Draw => 4,
        indirect::Op::DrawIndexed => 5,
    };
    if sig.op != indirect::Op::Dispatch
        && !draw::counts_on_gpu(s.pipeline.as_ref())
        && geometry.is_none()
    {
        return false;
    }
    let Some(r) = resource::of(Some(args)) else {
        return false;
    };
    let mut stride = u64::from(sig.stride).max(4 * words);
    // The records inside the resource, as D3D12 wants them.
    let fit = r
        .desc
        .Width
        .saturating_sub(offset)
        .saturating_sub(4 * words)
        / stride
        + u64::from(r.desc.Width >= offset + 4 * words);
    let n = u64::from(max).min(fit);
    let Some((mut buffer, mut at)) = buffer_span(r.gpu + offset) else {
        return false;
    };
    if n == 0 {
        return true;
    }
    // `TARPON_D3D12_NAMED_BARRIERS=1`: whatever runs from these records
    // (the dispatches, or a kernel of ours that reads them first) binds
    // them and their count.
    if crate::named_barriers() {
        let count_va = count.and_then(|(c, o)| resource::of(Some(c)).map(|c| c.gpu + o));
        for va in [Some(r.gpu + offset), count_va].into_iter().flatten() {
            if sig.op == indirect::Op::Dispatch && batch.named.waits_for(va) {
                s.barrier = true;
                s.barrier_why |= why::NAMED;
            }
            batch.named.bind(va);
        }
    }
    if let Some((c, c_offset)) = count.filter(|_| geometry.is_none()) {
        if n > counted_max() || !stride.is_multiple_of(4) {
            return false;
        }
        let Some(counted) = resource::of(Some(c))
            .filter(|c| c.desc.Width >= c_offset + 4)
            .and_then(|c| buffer_span(c.gpu + c_offset))
        else {
            return false;
        };
        // Dispatches may follow in the kernel's encoder, behind a barrier.
        let end = sig.op != indirect::Op::Dispatch || submit::indirect_own_encoder();
        let Some(out) = count_records(batch, (buffer, at), counted, n, stride, words, end) else {
            return false;
        };
        (buffer, at) = out;
        stride = 4 * words;
    }
    // `TARPON_INDIRECT_MESH_GUARD=1`: the group counts of a mesh dispatch
    // are checked on the GPU before they reach the draw.
    if sig.op == indirect::Op::DispatchMesh
        && geometry.is_none()
        && mesh_guard()
        && stride.is_multiple_of(4)
        && let Some(out) = clamp_records(batch, (buffer, at), n, stride, words)
    {
        (buffer, at) = out;
        stride = 4 * words;
    }
    if sig.op == indirect::Op::Dispatch && order::mode() == order::Mode::D3d12 {
        // The records were likely written by the work just before, barrier
        // or not: where encoders overlap, the dispatches go behind all of
        // it (in the open compute encoder behind a memory barrier, where
        // nothing runs beside it; else in an encoder of their own).
        batch.end_why = Some(actions::EndWhy::Ours);
        batch.behind_all(submit::indirect_own_encoder());
        s.barrier = true;
        s.barrier_why |= why::INDIRECT;
    } else if sig.op == indirect::Op::Dispatch && submit::indirect_own_encoder() {
        // The records were likely written by the dispatch before: an
        // encoder of their own puts the fence between.
        if matches!(batch.open, Open::Compute { dispatches, .. } if dispatches > 0) {
            batch.end_why = Some(actions::EndWhy::Ours);
            batch.full_barrier();
        }
    } else if sig.op == indirect::Op::Dispatch {
        // In the open encoder: behind a memory barrier, barrier or not, where
        // dispatches overlap (`TARPON_D3D12_DISPATCH_BARRIERS=d3d12`), so
        // that records the dispatch before wrote are there.
        // `TARPON_D3D12_INDIRECT_SCOPE=1`: only where a resource barrier
        // came since the last dispatch (or a kernel of ours wrote the
        // records), as D3D12 orders it: records a dispatch wrote are read as
        // arguments only behind a barrier of their buffer.
        if !crate::indirect_scope() {
            s.barrier = true;
            s.barrier_why |= why::INDIRECT;
        } else if !s.barrier {
            // Left out: no barrier of the title's stands before it.
            submit::add_kept(submit::S::IndirectScopeSkipped, 1);
        }
    }
    // `TARPON_D3D12_ICB=1`: the records as one indirect command buffer
    // (`crate::icb`) where the dispatch's pipeline has its twin.
    if sig.op == indirect::Op::Dispatch
        && n >= crate::icb::MIN_RECORDS
        && stride.is_multiple_of(4)
        && crate::icb::enabled(gpu)
        && let Some(threads) = s
            .pipeline
            .as_ref()
            .and_then(|p| p.cast_object_ref::<Pipeline>().ok())
            .filter(|p| p.graphics.is_none() && p.icb_pso != 0)
            .map(|p| p.threads)
        && let Some(icb) = crate::icb::encode(batch, (buffer, at), n, (stride / 4) as u32, threads)
    {
        dispatch_with(gpu, batch, s, [0; 3], None, Some((icb, n)));
        submit::add(submit::S::IndirectGpu, n);
        return true;
    }
    let fast_rest = n > 1 && sig.op != indirect::Op::Dispatch && geometry.is_none();
    let count_loop = if fast_rest { 1 } else { n };
    for i in 0..count_loop {
        let record = Some((buffer, at + i * stride));
        let groups = geometry.map(|(b, o)| (b, o + GROUPS_RECORD * i));
        let none = [0; 3];
        match sig.op {
            indirect::Op::Dispatch => dispatch(gpu, batch, s, none, record),
            indirect::Op::Draw => draw::draw(
                gpu,
                batch,
                s.pipeline.as_ref(),
                &s.heaps,
                &s.gfx,
                draw::Kind::Draw {
                    vertices: 0,
                    instances: 0,
                    first_vertex: 0,
                    first_instance: 0,
                },
                record,
                groups,
            ),
            indirect::Op::DrawIndexed => draw::draw(
                gpu,
                batch,
                s.pipeline.as_ref(),
                &s.heaps,
                &s.gfx,
                draw::Kind::Indexed {
                    indices: 0,
                    instances: 0,
                    first_index: 0,
                    base_vertex: 0,
                    first_instance: 0,
                },
                record,
                groups,
            ),
            indirect::Op::DispatchMesh => draw::draw(
                gpu,
                batch,
                s.pipeline.as_ref(),
                &s.heaps,
                &s.gfx,
                draw::Kind::Mesh(none),
                record,
                None,
            ),
        }
    }
    if fast_rest
        && !draw::draw_indirect_rest(
            gpu,
            batch,
            s.pipeline.as_ref(),
            &s.gfx,
            sig.op,
            buffer,
            at,
            stride,
            n,
        )
    {
        for i in 1..n {
            let record = Some((buffer, at + i * stride));
            let none = [0; 3];
            match sig.op {
                indirect::Op::Draw => draw::draw(
                    gpu,
                    batch,
                    s.pipeline.as_ref(),
                    &s.heaps,
                    &s.gfx,
                    draw::Kind::Draw {
                        vertices: 0,
                        instances: 0,
                        first_vertex: 0,
                        first_instance: 0,
                    },
                    record,
                    None,
                ),
                indirect::Op::DrawIndexed => draw::draw(
                    gpu,
                    batch,
                    s.pipeline.as_ref(),
                    &s.heaps,
                    &s.gfx,
                    draw::Kind::Indexed {
                        indices: 0,
                        instances: 0,
                        first_index: 0,
                        base_vertex: 0,
                        first_instance: 0,
                    },
                    record,
                    None,
                ),
                indirect::Op::DispatchMesh => draw::draw(
                    gpu,
                    batch,
                    s.pipeline.as_ref(),
                    &s.heaps,
                    &s.gfx,
                    draw::Kind::Mesh(none),
                    record,
                    None,
                ),
                indirect::Op::Dispatch => unreachable!(),
            }
        }
    }
    submit::add(submit::S::IndirectGpu, n);
    true
}

/// Counted `ExecuteIndirect` calls of more records than this have them read
/// on the CPU (`TARPON_D3D12_COUNTED_MAX`, 256 by default): each record is
/// encoded, run or not.
fn counted_max() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("TARPON_D3D12_COUNTED_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256)
    })
}

/// The pipeline of our kernel `name` (`kernels`), made once.
fn kernel(
    gpu: &Gpu,
    once: &'static OnceLock<Option<Handle>>,
    name: &'static std::ffi::CStr,
) -> Option<Handle> {
    *once.get_or_init(|| kernels::pipeline(gpu, name))
}

/// The count kernel's pipeline.
fn count_pipeline(gpu: &Gpu) -> Option<Handle> {
    static PSO: OnceLock<Option<Handle>> = OnceLock::new();
    kernel(gpu, &PSO, c"indirect_count")
}

/// Whether D3D12 allows a `DispatchMesh` of `x * y * z` groups: at most
/// 65535 in a dimension and 2^22 in all (what the `indirect_clamp` kernel
/// of `build.rs` checks, word for word).
#[cfg(test)]
const fn mesh_groups_allowed(x: u32, y: u32, z: u32) -> bool {
    x <= 65535 && y <= 65535 && z <= 65535 && (x as u64) * (y as u64) * (z as u64) <= 4_194_304
}

#[cfg(test)]
mod mesh_guard_tests {
    use super::mesh_groups_allowed;

    #[test]
    fn the_guard_keeps_what_d3d12_allows_and_stops_the_rest() {
        // Values the title's own culling writes: small counts, zero, the
        // limits themselves.
        assert!(mesh_groups_allowed(0, 0, 0));
        assert!(mesh_groups_allowed(16, 1, 1));
        assert!(mesh_groups_allowed(65535, 1, 1));
        assert!(mesh_groups_allowed(2048, 2048, 1));
        assert!(!mesh_groups_allowed(4_194_304, 1, 1), "one dimension is 65535 at most");
        assert!(!mesh_groups_allowed(2048, 2048, 2), "2^23 groups");
        // What an argument buffer holds that was never written: halves of a
        // pointer, 0xffffffff words.
        assert!(!mesh_groups_allowed(0x7ffc_1234, 0, 0));
        assert!(!mesh_groups_allowed(10, 0xffff_ffff, 1));
        assert!(!mesh_groups_allowed(1, 1, 65536));
    }
}

/// The clamp kernel's pipeline.
fn clamp_pipeline(gpu: &Gpu) -> Option<Handle> {
    static PSO: OnceLock<Option<Handle>> = OnceLock::new();
    kernel(gpu, &PSO, c"indirect_clamp")
}

/// `TARPON_INDIRECT_MESH_GUARD=1` (off by default): the group counts of a
/// mesh `ExecuteIndirect` go through a kernel of ours first
/// ([`clamp_records`]): a record D3D12 forbids (over 65535 groups in a
/// dimension, over 2^22 in all) runs nothing, and is counted for the report
/// ([`guard_report`]). Valid records are copied as they are, so a valid
/// frame is the same.
pub(crate) fn mesh_guard() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_INDIRECT_MESH_GUARD").is_ok_and(|v| v == "1");
        if on {
            eprintln!("tarpon-d3d12: mesh ExecuteIndirect group counts are checked on the GPU (TARPON_INDIRECT_MESH_GUARD=1)");
        }
        on
    })
}

/// The guard's debug words (shared memory the kernel writes): handle and
/// CPU address; made once.
static GUARD_DEBUG: OnceLock<Option<(Handle, usize)>> = OnceLock::new();

fn guard_debug(gpu: &Gpu) -> Option<(Handle, *mut u32)> {
    GUARD_DEBUG
        .get_or_init(|| {
            let (b, _, cpu) = gpu.wm.new_buffer(gpu.device, 64, tarpon_metal::STORAGE_SHARED)?;
            // SAFETY: 64 fresh bytes.
            unsafe { std::ptr::write_bytes(cpu, 0, 64) };
            residency::add(b);
            Some((b, cpu as usize))
        })
        .map(|(b, cpu)| (b, cpu as *mut u32))
}

/// What the guard has seen, as `(records checked, records over the limit,
/// the last one's groups)`; `None` before the guard ran.
pub(crate) fn guard_report() -> Option<(u32, u32, [u32; 3], u32)> {
    let (_, cpu) = GUARD_DEBUG.get().copied().flatten()?;
    let words = cpu as *const u32;
    // SAFETY: the 64 bytes of the shared debug buffer; words the GPU wrote
    // are read as they are (a race with it shows a number that is one
    // behind, never a wrong kind of thing).
    unsafe {
        let r = |i: usize| std::ptr::read_volatile(words.add(i));
        Some((r(4), r(0), [r(1), r(2), r(3)], r(5)))
    }
}

/// Says, once more each time the count changes, what the guard has seen.
pub(crate) fn guard_poll() {
    static LAST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let Some((checked, bad, groups, at)) = guard_report() else {
        return;
    };
    if bad != LAST.swap(bad, std::sync::atomic::Ordering::Relaxed) {
        eprintln!(
            "tarpon-d3d12: mesh ExecuteIndirect guard: {bad} of {checked} records forbidden by D3D12 (zeroed), the last record #{at}: groups {groups:?}"
        );
    }
}

/// The records of a mesh `ExecuteIndirect` copied by the guard kernel, the
/// forbidden ones zeroed and counted. As [`count_records`]: the new records
/// and where.
fn clamp_records(
    batch: &mut Batch,
    records: (Handle, u64),
    n: u64,
    stride: u64,
    words: u64,
) -> Option<(Handle, u64)> {
    let gpu = batch.gpu;
    let pso = clamp_pipeline(gpu)?;
    let (dbg, _) = guard_debug(gpu)?;
    if order::mode() == order::Mode::D3d12 {
        batch.end_why = Some(actions::EndWhy::Ours);
        batch.full_barrier();
    }
    let (out, out_at, _) = batch.arena.take(gpu, n * words * 4)?;
    let (args, args_at, cpu) = batch.arena.take(gpu, 16)?;
    // SAFETY: the 16 bytes just taken.
    unsafe {
        cpu.cast::<[u32; 4]>()
            .write_unaligned([n as u32, (stride / 4) as u32, words as u32, 0]);
    }
    batch.encode_compute_helper("mesh args guard", |chain, before| {
        if before > 0 {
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
        for (index, (buffer, offset)) in [records, (out, out_at), (args, args_at), (dbg, 0)]
            .into_iter()
            .enumerate()
        {
            chain.push(CmdSetBuffer {
                base: CmdBase::new(compute::SET_BUFFER),
                buffer,
                offset,
                index: index as u8,
            });
        }
        chain.push(CmdDispatch {
            base: CmdBase::new(compute::DISPATCH),
            size: Size {
                width: n.div_ceil(64),
                height: 1,
                depth: 1,
            },
        });
    });
    batch.helper_wrote = true;
    // The draws that read them are behind it, as with the count kernel.
    batch.end_why = Some(actions::EndWhy::Ours);
    batch.full_barrier();
    Some((out, out_at))
}

/// Bytes the geometry groups kernel writes for a record: its object
/// groups (three words and one unused), then for a draw that is not
/// indexed the record with its vertex count made the end of its vertices
/// (`draw::geometry_draw` binds that as the draw's arguments).
pub(crate) const GROUPS_RECORD: u64 = 32;

/// `TARPON_D3D12_DISPATCHES_AHEAD=1` (off by default): the title's direct
/// dispatches that stand among the draws of a pass, with no barrier between
/// the draw that opens the pass and them, are encoded ahead of the pass
/// ([`hoist_dispatches`]), so the pass does not end at them and open again
/// on the same targets (on a tile-based GPU a store and a load of every
/// attachment's touched tiles: 150-350 us a pass at 2560x1440 with six
/// targets on our fork's bench). D3D12 orders a dispatch against draws only
/// across a barrier: with none between them, the dispatch may run before
/// the draws that came before it, and what came before the pass (behind
/// the barriers before it) it still runs after. Draws after it, behind a
/// barrier or not, see what it wrote: it ran before their pass.
pub(crate) fn dispatches_ahead() -> bool {
    dispatches_ahead_level() >= 1
}

/// `TARPON_D3D12_DISPATCHES_AHEAD=2`: as `1`, and the look ahead goes on
/// past transitions of textures the pass does not have attached whose
/// before or after state only passes and copies reach (`order::known_state`;
/// `Cmd::Barrier::transitions`). What such a transition orders a dispatch
/// after is a pass or copy that touched the texture in that state, and none
/// between the pass's opening and the dispatch can (the texture is not
/// attached, a copy ends the look ahead): it ran before the pass. What it
/// orders after it, a pass or copy of the texture, is no dispatch.
pub(crate) fn dispatches_ahead_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(
        || match std::env::var("TARPON_D3D12_DISPATCHES_AHEAD").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            _ if actions::pass_merge() == actions::PassActions::On => 3,
            _ => 0,
        },
    )
}

/// `TARPON_D3D12_DISPATCHES_AHEAD=3` (D4 step 3): as `2`, and the look
/// ahead goes on past barriers that name buffers only (`Cmd::Barrier::
/// buffers_only`), where the buffers a barrier orders unordered writes of
/// ([`Cmd::Barrier::named`]: transitions out of or into `UNORDERED_ACCESS`
/// or `COMMON` and unordered-access barriers) are reached by shaders only
/// through root views (no descriptor ever named them, [`crate::maybe_viewed`])
/// and no root view the dispatch has set lies in one of them
/// ([`roots_in`]). What such a barrier orders a dispatch after is a draw's or
/// dispatch's write of a buffer the dispatch does not reach (no table, no
/// root view of it), so the dispatch may run before the pass's draws; what
/// it orders after the dispatch (a reader of the dispatch's own writes) is
/// behind it still. A barrier of everything, an aliasing one and one that
/// names a texture end the look ahead as before.
pub(crate) fn dispatches_past_buffers() -> bool {
    dispatches_ahead_level() >= 3
}

/// Whether a root view in `roots` lies in one of the address ranges `[from,
/// to)` (a root parameter holding a table's handle is a value in none of a
/// buffer's addresses, or it is a view of the buffer and counts).
pub(crate) fn roots_in(roots: &Roots, ranges: &[(u64, u64, Handle)]) -> bool {
    let mut hit = false;
    roots.for_each(|_, r| {
        if let RootRef::Va(va) = r {
            hit |= ranges.iter().any(|&(from, to, _)| va >= from && va < to);
        }
    });
    hit
}

/// Whether the transitions `t` (none: a barrier of everything) leave the
/// pass over `colors` and `depth` alone: every one is of a texture it does
/// not have attached.
pub(crate) fn transitions_beside(
    t: &[order::Transition],
    colors: &[views::Target],
    depth: Option<&views::Target>,
) -> bool {
    !t.is_empty()
        && t.iter().all(|t| {
            !colors
                .iter()
                .chain(depth)
                .any(|a| textures::base_of(a.texture) == t.handle)
        })
}

/// At the draw `cmds[from]` that opens a pass on the targets of `s`: the
/// title's direct dispatches up to the first barrier (with `=2`, past
/// transitions of textures the pass has not attached), target change,
/// copy, clear or other work (draws and state between them), each with the
/// compute state it was recorded with, encoded now; their commands into
/// `hoisted`. Kept clears stay kept (a dispatch cannot reach a render
/// target without a barrier between).
fn hoist_dispatches(
    gpu: &Gpu,
    batch: &mut Batch,
    s: &mut State,
    cmds: &[Cmd],
    from: usize,
    hoisted: &mut Vec<usize>,
) {
    let mut found = Vec::new();
    // `=3`: the buffers barriers passed order writes of, and the compute
    // roots as the commands since the pass's opening set them.
    let mut passed: Vec<(u64, u64, Handle)> = Vec::new();
    let mut roots = dispatches_past_buffers().then(|| s.roots.clone());
    for (i, cmd) in cmds.iter().enumerate().skip(from) {
        match cmd {
            Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::DispatchMesh(_) => {}
            Cmd::Indirect { signature, .. } => {
                // An indirect dispatch ends it (its records are read when
                // it runs).
                if signature
                    .cast_object_ref::<indirect::Signature>()
                    .map_or(true, |sig| sig.op == indirect::Op::Dispatch)
                {
                    break;
                }
            }
            Cmd::Targets { colors, depth } => {
                if *colors != s.gfx.colors || *depth != s.gfx.depth {
                    break;
                }
            }
            Cmd::Constants {
                graphics: false,
                param,
                offset,
                values,
            } => {
                if let Some(r) = &mut roots {
                    r.set_constants(*param, *offset, values);
                }
            }
            Cmd::Table {
                graphics: false,
                param,
                gpu: va,
            }
            | Cmd::RootView {
                graphics: false,
                param,
                va,
            } => {
                if let Some(r) = &mut roots {
                    r.set_va(*param, *va);
                }
            }
            Cmd::Pipeline(_)
            | Cmd::Constants { .. }
            | Cmd::Table { .. }
            | Cmd::RootView { .. }
            | Cmd::Heaps(_)
            | Cmd::Topology(_)
            | Cmd::Viewports(_)
            | Cmd::Scissors(_)
            | Cmd::VertexBuffers { .. }
            | Cmd::IndexBuffer(_)
            | Cmd::BlendFactor(_)
            | Cmd::StencilRef(_) => {}
            Cmd::Dispatch(groups) => {
                // Behind buffers barriers (`=3`): not where it has a root
                // view in a buffer one of them orders writes of.
                if roots.as_ref().is_some_and(|r| roots_in(r, &passed)) {
                    break;
                }
                found.push((i, *groups));
            }
            Cmd::Barrier { transitions, .. }
                if dispatches_ahead_level() >= 2
                    && transitions_beside(transitions, &s.gfx.colors, s.gfx.depth.as_ref()) => {}
            Cmd::Barrier {
                named,
                buffers_only: true,
                aliasing: false,
                every: false,
                ..
            } if dispatches_past_buffers()
                && named.iter().all(|n| n.2 != 0 && !crate::maybe_viewed(n.2)) =>
            {
                passed.extend(named.iter().copied());
            }
            // A barrier, a copy, a clear, a heap translation, Metal work.
            _ => break,
        }
    }
    let Some(&(last, _)) = found.last() else {
        return;
    };
    let mut sim = State {
        heaps: s.heaps.clone(),
        pipeline: s.pipeline.clone(),
        roots: s.roots.clone(),
        roots_generation: s.roots_generation,
        barrier: s.barrier,
        barrier_why: s.barrier_why,
        // The exact barriers' state travels with the simulation: the
        // hoisted dispatches' decisions and accesses are the list's own,
        // and they are handed back below.
        exact: s.exact.clone(),
        ..Default::default()
    };
    let mut next = found.iter().peekable();
    // The compute state at each, as the commands before it set it.
    batch.kernel_of_ours = true;
    for (i, cmd) in cmds.iter().enumerate().take(last + 1).skip(from) {
        match cmd {
            Cmd::Heaps(h) => {
                sim.heaps.clear();
                sim.heaps.extend_from_slice(h);
            }
            Cmd::Pipeline(p) => sim.pipeline = Some(p.clone()),
            Cmd::Constants {
                graphics: false,
                param,
                offset,
                values,
            } => {
                sim.roots_generation = batch.next_generation();
                sim.roots.set_constants(*param, *offset, values);
            }
            Cmd::Table {
                graphics: false,
                param,
                gpu: va,
            }
            | Cmd::RootView {
                graphics: false,
                param,
                va,
            } => {
                sim.roots_generation = batch.next_generation();
                sim.roots.set_va(*param, *va);
            }
            // `=3`: a barrier the look ahead passed stands between the
            // hoisted dispatches as it stood among the list's (they may
            // reach what the one before wrote).
            Cmd::Barrier { .. } if dispatches_past_buffers() => {
                if crate::exact::barriers() {
                    sim.exact.pending = true;
                } else {
                    sim.barrier = true;
                    sim.barrier_why |= why::BARRIER;
                }
            }
            Cmd::Dispatch(_) if next.peek().is_some_and(|f| f.0 == i) => {
                let (_, groups) = next.next().copied().unwrap_or((i, [0; 3]));
                dispatch(gpu, batch, &mut sim, groups, None);
                hoisted.push(i);
                submit::add_kept(submit::S::DispatchesHoisted, 1);
            }
            _ => {}
        }
    }
    batch.kernel_of_ours = false;
    // The hoisted dispatches' exact decisions and accesses stand for the
    // list's: what the simulation kept is the list's from here on.
    s.exact = sim.exact;
}

/// `TARPON_D3D12_GROUPS_AHEAD=1` (off by default): [`geometry_groups`]
/// looks ahead past resource barriers. A barrier writes nothing, so the
/// records of a draw behind it are what they were ahead of it, unless
/// something between writes them: a dispatch, a copy or a clear, where the
/// look ahead ends as before, or a draw's own shaders through an unordered
/// view, which D3D12 lets a later draw read as records only behind a
/// barrier that names the buffer. So the look ahead goes on past a barrier
/// and ends at the first indirect draw whose records or count lie in a
/// buffer a barrier it passed names (any buffer barrier, whatever its
/// states), at an aliasing barrier, and at an unordered-access barrier
/// naming no resource. Without it every barrier ended the look ahead, and
/// the kernel run for the draws behind it ended the render pass they share
/// with the draws before it: in Grand Theft Auto VI 111 of 195 draw passes
/// a frame opened again on the targets of the pass before, each a store and
/// a load of every attachment.
pub(crate) fn groups_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TARPON_D3D12_GROUPS_AHEAD").is_ok_and(|v| v == "1")
            || actions::pass_merge() == actions::PassActions::On
    })
}

/// Whether the look ahead goes on past a barrier of `buffers` (`aliasing`,
/// `every`: see `Cmd::Barrier`), which it then keeps in `named`.
fn past_barrier(named: &mut Vec<usize>, aliasing: bool, every: bool, buffers: &[usize]) -> bool {
    past_barrier_when(groups_ahead(), named, aliasing, every, buffers)
}

fn past_barrier_when(
    ahead: bool,
    named: &mut Vec<usize>,
    aliasing: bool,
    every: bool,
    buffers: &[usize],
) -> bool {
    if !ahead || aliasing || every {
        return false;
    }
    for b in buffers {
        if !named.contains(b) {
            named.push(*b);
        }
    }
    true
}

/// Before the pass that starts at `cmds[from]`: for each indirect draw of
/// a geometry pipeline in it, its records' mesh groups, worked out on the
/// GPU by a kernel of ours into memory of the batch ([`GROUPS_RECORD`] a record,
/// nothing for records past a count), into `out` by command. The pass runs
/// up to the next compute work, copy or resource barrier (the records are
/// final by then: nothing before that in the pass writes them; past
/// barriers with [`groups_ahead`]); its index is returned. Nothing is encoded, and no pass is ended, where the pass
/// has none of them.
fn geometry_groups(
    batch: &mut Batch,
    s: &State,
    cmds: &[Cmd],
    from: usize,
    out: &mut HashMap<usize, (Handle, u64)>,
    hoisted: &[usize],
) -> usize {
    struct Job {
        at: usize,
        records: (Handle, u64),
        count: Option<(Handle, u64)>,
        n: u64,
        stride: u64,
        per_group: u32,
        overlap: u32,
        /// Not indexed: the records are written out again with their
        /// vertex counts made ends ([`GROUPS_RECORD`]).
        ends: bool,
    }
    let gpu = batch.gpu;
    let mut pipeline = s.pipeline.as_ref();
    let mut topology = s.gfx.topology;
    let mut jobs = Vec::new();
    let mut end = cmds.len();
    // Buffers the barriers looked past name (`past_barrier`).
    let mut named: Vec<usize> = Vec::new();
    for (i, cmd) in cmds.iter().enumerate().skip(from) {
        match cmd {
            Cmd::Pipeline(p) => pipeline = Some(p),
            Cmd::Topology(t) => topology = *t,
            // Encoded ahead of the pass already (`dispatches_ahead`).
            Cmd::Dispatch(_) if hoisted.contains(&i) => {}
            Cmd::Dispatch(_)
            | Cmd::CopyBuffer { .. }
            | Cmd::BufferToTexture { .. }
            | Cmd::TextureToBuffer { .. }
            | Cmd::TextureToTexture { .. }
            | Cmd::ClearUav { .. }
            | Cmd::Translate(_)
            | Cmd::Metal(_) => {
                end = i;
                break;
            }
            // `TARPON_D3D12_GROUPS_AHEAD=1`: a barrier writes nothing; the
            // look ahead goes on past it and stops only at a draw whose
            // records a barrier since names (below).
            Cmd::Barrier {
                aliasing,
                buffers,
                every,
                ..
            } => {
                if !past_barrier(&mut named, *aliasing, *every, buffers) {
                    // What ends the look aheads, for the frame line: a
                    // barrier the switch would pass, or one it must not.
                    let why = if *aliasing || *every {
                        submit::S::GroupsEndedByEvery
                    } else {
                        submit::S::GroupsEndedByBarrier
                    };
                    submit::add(why, 1);
                    end = i;
                    break;
                }
            }
            Cmd::Indirect {
                signature,
                max,
                args,
                offset,
                count,
                count_offset,
            } => {
                let Ok(sig) = signature.cast_object_ref::<indirect::Signature>() else {
                    continue;
                };
                if sig.op == indirect::Op::Dispatch {
                    end = i;
                    break;
                }
                // Its records, or its count, in a buffer a barrier since
                // the pass's start names: they are read behind that
                // barrier, by the look ahead that starts at this draw.
                if !named.is_empty()
                    && [Some(args), count.as_ref()]
                        .into_iter()
                        .flatten()
                        .filter_map(|r| resource::of(Some(r)))
                        .any(|r| named.contains(&(std::ptr::from_ref(r) as usize)))
                {
                    end = i;
                    break;
                }
                let Some(geometry) = draw::geometry_of(pipeline) else {
                    continue;
                };
                let Some((per_group, overlap)) = draw::geometry_groups(geometry, topology) else {
                    continue;
                };
                let words = if sig.op == indirect::Op::DrawIndexed {
                    5
                } else {
                    4
                };
                let Some(r) = resource::of(Some(args)) else {
                    continue;
                };
                let stride = u64::from(sig.stride).max(4 * words);
                let fit = r
                    .desc
                    .Width
                    .saturating_sub(*offset)
                    .saturating_sub(4 * words)
                    / stride
                    + u64::from(r.desc.Width >= offset + 4 * words);
                let n = u64::from(*max).min(fit);
                let Some(records) = buffer_span(r.gpu + offset) else {
                    continue;
                };
                let count_va = resource::of(count.as_ref()).map(|c| c.gpu + count_offset);
                let count = match count {
                    Some(c) => {
                        let Some(span) = resource::of(Some(c))
                            .filter(|c| c.desc.Width >= count_offset + 4)
                            .and_then(|c| buffer_span(c.gpu + count_offset))
                        else {
                            continue;
                        };
                        Some(span)
                    }
                    None => None,
                };
                if n > 0 && stride.is_multiple_of(4) {
                    // `TARPON_D3D12_NAMED_BARRIERS=1`: the kernel binds
                    // the records and their count.
                    if crate::named_barriers() {
                        batch.named.bind(r.gpu + offset);
                        if let Some(va) = count_va {
                            batch.named.bind(va);
                        }
                    }
                    jobs.push(Job {
                        at: i,
                        records,
                        count,
                        n,
                        stride,
                        per_group,
                        overlap,
                        ends: sig.op == indirect::Op::Draw,
                    });
                }
            }
            _ => {}
        }
    }
    let end = end.max(from + 1);
    if jobs.is_empty() || !submit::indirect_on_gpu() {
        return end;
    }
    let Some(pso) = groups_kernel(gpu) else {
        return end;
    };
    // Where encoders overlap, behind what wrote the records.
    if order::mode() == order::Mode::D3d12 {
        batch.end_why = Some(actions::EndWhy::Ours);
        batch.full_barrier();
    }
    submit::add_kept(submit::S::GeometryGroupRuns, 1);
    // It reads the records and writes memory of the batch: clears kept for
    // the next pass stay kept (`TARPON_D3D12_CLEARS_AHEAD`); its encoder is
    // ended below, before anything else is encoded.
    batch.kernel_of_ours = true;
    for job in jobs {
        let Some((groups, groups_at, _)) = batch.arena.take(gpu, job.n * GROUPS_RECORD) else {
            continue;
        };
        let Some((args, args_at, cpu)) = batch.arena.take(gpu, 32) else {
            continue;
        };
        // SAFETY: the 32 bytes just taken.
        unsafe {
            cpu.cast::<[u32; 8]>().write_unaligned([
                job.n as u32,
                (job.stride / 4) as u32,
                job.overlap,
                job.per_group,
                u32::from(job.count.is_some()),
                u32::from(job.ends),
                0,
                0,
            ]);
        }
        // Without a count, the records stand in for it (not read).
        let count = job.count.unwrap_or(job.records);
        batch.encode_compute_helper("geometry groups", |chain, before| {
            if before > 0 {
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
            for (index, (buffer, offset)) in
                [job.records, count, (groups, groups_at), (args, args_at)]
                    .into_iter()
                    .enumerate()
            {
                chain.push(CmdSetBuffer {
                    base: CmdBase::new(compute::SET_BUFFER),
                    buffer,
                    offset,
                    index: index as u8,
                });
            }
            chain.push(CmdDispatch {
                base: CmdBase::new(compute::DISPATCH),
                size: Size {
                    width: job.n.div_ceil(64),
                    height: 1,
                    depth: 1,
                },
            });
        });
        if submit::dispatch_split() {
            batch.what = Some("geometry groups".into());
            batch.end();
        }
        submit::add(submit::S::GeometryGroups, 1);
        out.insert(job.at, (groups, groups_at));
    }
    batch.kernel_of_ours = false;
    // The draws read the groups behind the fence.
    batch.end_why = Some(actions::EndWhy::Ours);
    batch.full_barrier();
    end
}

/// Encodes the kernel that copies the first `count` of `n` records of
/// `words` words, `stride` bytes apart from `records`, together into memory
/// of the batch, the others as zeros; that memory, or `None` without the
/// kernel. With `end`, the encoder is ended after it, so the fence puts
/// what reads the records behind it.
fn count_records(
    batch: &mut Batch,
    records: (Handle, u64),
    count: (Handle, u64),
    n: u64,
    stride: u64,
    words: u64,
    end: bool,
) -> Option<(Handle, u64)> {
    let gpu = batch.gpu;
    let pso = count_pipeline(gpu)?;
    // Where encoders overlap, behind what wrote the records and the count
    // (D3D12 has a barrier there; the title may not).
    if order::mode() == order::Mode::D3d12 {
        batch.end_why = Some(actions::EndWhy::Ours);
        batch.full_barrier();
    }
    let (out, out_at, _) = batch.arena.take(gpu, n * words * 4)?;
    let (args, args_at, cpu) = batch.arena.take(gpu, 16)?;
    // SAFETY: the 16 bytes just taken.
    unsafe {
        cpu.cast::<[u32; 4]>()
            .write_unaligned([n as u32, (stride / 4) as u32, words as u32, 0]);
    }
    batch.encode_compute_helper("count records", |chain, before| {
        if before > 0 {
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
        for (index, (buffer, offset)) in [records, count, (out, out_at), (args, args_at)]
            .into_iter()
            .enumerate()
        {
            chain.push(CmdSetBuffer {
                base: CmdBase::new(compute::SET_BUFFER),
                buffer,
                offset,
                index: index as u8,
            });
        }
        chain.push(CmdDispatch {
            base: CmdBase::new(compute::DISPATCH),
            size: Size {
                width: n.div_ceil(64),
                height: 1,
                depth: 1,
            },
        });
    });
    if submit::dispatch_split() {
        batch.what = Some("ExecuteIndirect count".into());
    }
    // A dispatch after it in the encoder reads the records it wrote.
    batch.helper_wrote = true;
    if end {
        batch.end_why = Some(actions::EndWhy::Ours);
        batch.full_barrier();
    } else if submit::dispatch_split() {
        batch.end();
    }
    submit::add(submit::S::IndirectCounted, 1);
    Some((out, out_at))
}

/// Whether a dispatch with the roots and heaps of `s` reaches none of the
/// textures with a clear kept for the next render pass
/// (`TARPON_D3D12_CLEARS_RUNS=1`; `check` counts and says no). Every
/// slot of every bound heap counts as reached, whether a table names it or
/// not, and a root view that is no buffer of ours may reach anything.
fn dispatch_beside_clears(batch: &Batch, s: &State) -> bool {
    use submit::ClearsRuns;
    let mode = submit::clears_runs();
    if mode == ClearsRuns::Off || batch.pending_clears.is_empty() || batch.kernel_of_ours {
        return false;
    }
    let mut cleared: Vec<Handle> = Vec::new();
    for (t, _) in &batch.pending_clears {
        cleared.push(t.texture);
        cleared.push(textures::base_of(t.texture));
    }
    let mut beside = true;
    s.roots.for_each(|_, r| {
        if let RootRef::Va(va) = r {
            match buffer_span(va) {
                Some((handle, _)) => beside &= !cleared.contains(&handle),
                None => beside = false,
            }
        }
    });
    if beside {
        for &(_, _, slots) in &s.heaps {
            for r in slots.resources.all() {
                if r != 0 && (cleared.contains(&r) || cleared.contains(&textures::base_of(r))) {
                    beside = false;
                    break;
                }
            }
        }
    }
    if beside {
        submit::add_kept(submit::S::ClearsKeptByDispatch, 1);
    }
    beside && mode == ClearsRuns::On
}

/// Encodes a dispatch of the list's compute pipeline into the batch's
/// compute encoder, behind a memory barrier where another came before it.
/// With `indirect`, its groups are the record at that buffer and offset.
fn dispatch(
    gpu: &Gpu,
    batch: &mut Batch,
    s: &mut State,
    groups: [u32; 3],
    indirect: Option<(Handle, u64)>,
) {
    dispatch_with(gpu, batch, s, groups, indirect, None);
}

/// [`dispatch`], or with `icb` (an indirect command buffer and its records
/// encoded, `crate::icb`) the first records of it run instead of the one
/// dispatch: the pipeline's ICB twin and the same bindings.
fn dispatch_with(
    gpu: &Gpu,
    batch: &mut Batch,
    s: &mut State,
    groups: [u32; 3],
    indirect: Option<(Handle, u64)>,
    icb: Option<(Handle, u64)>,
) {
    let Some(p) = s
        .pipeline
        .as_ref()
        .and_then(|p| p.cast_object_ref::<Pipeline>().ok())
        .filter(|p| p.graphics.is_none())
    else {
        stub("Dispatch without a compute pipeline");
        return;
    };
    // `TARPON_D3D12_CLEARS_RUNS`: with clears kept for the next render pass
    // the dispatch cannot reach, they stay kept.
    batch.clears_kept_ok = dispatch_beside_clears(batch, s);
    let encoder = batch.compute_for_dispatch();
    let before = batch.dispatch_in_encoder();
    // `TARPON_D3D12_NAMED_BARRIERS=1`: behind a memory barrier where it
    // binds a buffer a barrier since the last one is about. A new encoder
    // starts behind everything before it.
    let named = crate::named_barriers();
    if named {
        if before == 0 {
            batch.named.clear();
        }
        let mut waits = false;
        s.roots.for_each(|_, r| {
            if let RootRef::Va(va) = r {
                waits |= batch.named.waits_for(va);
            }
        });
        if waits {
            s.barrier = true;
            s.barrier_why |= why::NAMED;
        }
    }
    // `TARPON_EXACT_BARRIERS=1`: a list barrier that came stands before
    // this dispatch if and only if it reads or writes what a dispatch since
    // the last memory barrier wrote (`crate::exact`, D2 step 2). A new
    // encoder starts behind everything before it: nothing kept matters, as
    // for the named barriers.
    let exact_on = crate::exact::barriers();
    if exact_on {
        if before == 0 {
            s.exact.clear();
        }
        // The dispatch's accesses: the buffers its root views name and the
        // resources its tables' slots name. A root view no buffer of ours
        // holds makes the set unknown — it may reach anything.
        let mut set = exact::AccessSet::default();
        s.roots.for_each(|_, r| {
            if let RootRef::Va(va) = r {
                match buffer_span(va) {
                    Some((handle, _)) => set.add(order::Span::whole(handle)),
                    None => set.set_unknown(),
                }
            }
        });
        for &(_, _, slots) in &s.heaps {
            for r in slots.resources.all() {
                if r != 0 {
                    set.add(order::Span::whole(r));
                }
            }
        }
        // Where any barrier stands before this dispatch — the exact one, a
        // named one, the list's start, an indirect dispatch's, or one
        // before every dispatch — everything before is behind it, and the
        // dispatch's own accesses join the union after that: they stand
        // for the dispatches after it, past this one's barrier or not.
        let need = s.exact.dispatch(
            &set,
            s.barrier || batch.helper_wrote || submit::barrier_every_dispatch(),
        );
        if need {
            s.barrier = true;
            s.barrier_why |= why::EXACT;
        }
    }
    let barrier = std::mem::take(&mut s.barrier);
    let barrier_why = std::mem::take(&mut s.barrier_why);
    let resident = residency::active();
    // Where lean, what the encoder has is not given again, and the same
    // pipeline with the same roots takes the same argument buffer.
    let lean = submit::lean() && resident;
    let arguments = prof::time(prof::P::Arguments);
    let key = (std::ptr::from_ref(p) as usize, s.roots_generation);
    let mut used: Vec<(Handle, u32)> = Vec::new();
    let (top, top_offset) = match batch.args[1] {
        Some((pipeline, generation, top, offset)) if lean && (pipeline, generation) == key => {
            (top, offset)
        }
        _ => {
            let Some((top, top_offset, cpu)) = batch.arena.take(gpu, p.args_len) else {
                return;
            };
            write_roots(cpu, p, &s.roots, (!lean).then_some(&mut used));
            if lean {
                batch.args[1] = Some((key.0, key.1, top, top_offset));
            }
            (top, top_offset)
        }
    };
    drop(arguments);
    let size = |s: [u64; 3]| Size {
        width: s[0],
        height: s[1],
        depth: s[2],
    };
    // Where lean, the commands go into the batch's buffers (kept for the
    // encoder's next dispatches where batched), else a chain of their own.
    // `TARPON_ENCODER_LABELS=1`: the encoder is named by the shader.
    batch.name_work(encoder, || p.name.clone());
    batch.trace_work(encoder, "title");
    let batching = lean && submit::batched() && debug::msc(gpu).is_none();
    if lean && !batching {
        batch.compute_scratch.clear();
    }
    let on_mtl4 = batch.mtl4_is(encoder);
    let mut chain = if !lean {
        Out::Chain(Chain::default())
    } else if batching {
        Out::Cmds(&mut batch.compute_pending)
    } else {
        Out::Cmds(&mut batch.compute_scratch)
    };
    let helper = std::mem::take(&mut batch.helper_wrote);
    // `TARPON_G2_COUNT` / `TARPON_COMPUTE_CONCURRENT`: what this dispatch
    // reaches decides whether a memory barrier stands before it (`g2`); our
    // own work and the barriers a UAV clear or indirect records need stay.
    let mut barrier_stands = before > 0 && (barrier || helper || submit::barrier_every_dispatch());
    if crate::g2::tracking() {
        let reach = crate::g2::access(p, &s.roots, &s.heaps, indirect.map(|i| i.0), icb.is_some());
        batch.dep.add(&reach);
        let forced = helper || barrier_why & (why::CLEAR | why::INDIRECT) != 0;
        barrier_stands = batch.g2.decide(&reach, before, barrier_stands, forced) && before > 0;
    }
    if barrier_stands {
        // By cause, the first that holds.
        submit::dispatch_barrier(if helper {
            submit::Cause::Ours
        } else if barrier_why & (why::BARRIER | why::EXACT) != 0 {
            submit::Cause::Barrier
        } else if barrier_why & why::CLEAR != 0 {
            submit::Cause::Clear
        } else if barrier_why & why::INDIRECT != 0 {
            submit::Cause::Indirect
        } else if barrier_why & why::LIST != 0 {
            submit::Cause::List
        } else if barrier_why & why::NAMED != 0 {
            submit::Cause::Named
        } else {
            submit::Cause::Every
        });
        if barrier_why & why::NAMED != 0 {
            submit::add_kept(submit::S::NamedWaits, 1);
        }
        // Everything before is behind it: nothing bound before matters.
        if named {
            batch.named.clear();
        }
        // `TARPON_BARRIER_PRECISE`: on a Metal 4 run, dispatch to dispatch.
        let mut barrier_scope = scope::BUFFERS | scope::TEXTURES;
        if crate::g2::precise() != crate::g2::Mode::Off && on_mtl4 {
            crate::g2::narrowed();
            if crate::g2::precise() == crate::g2::Mode::On {
                barrier_scope |= crate::g2::DISPATCH_ONLY;
            }
        }
        chain.push(CmdMemoryBarrier {
            base: CmdBase::new(compute::MEMORY_BARRIER),
            scope: barrier_scope,
        });
    }
    chain.push(CmdSetPso {
        base: CmdBase::new(compute::SET_PSO),
        pso: if icb.is_some() { p.icb_pso } else { p.pso },
        threadgroup_size: size(p.threads),
    });
    let bound = &mut batch.compute_bound;
    let mut set_buffer = |chain: &mut Out, index: u8, buffer: Handle, offset: u64| {
        if lean {
            let known = &mut bound[usize::from(index)];
            if *known == Some((buffer, offset)) {
                return;
            }
            *known = Some((buffer, offset));
        }
        chain.push(CmdSetBuffer {
            base: CmdBase::new(compute::SET_BUFFER),
            buffer,
            offset,
            index,
        });
    };
    set_buffer(&mut chain, bind::ARGUMENT_BUFFER, top, top_offset);
    for &(kind, buffer, slots) in &s.heaps {
        if buffer == 0 {
            continue;
        }
        let index = if kind == D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER {
            bind::SAMPLER_HEAP
        } else {
            bind::RESOURCE_HEAP
        };
        set_buffer(&mut chain, index, buffer, 0);
        // Through the residency set everything is resident already.
        if resident {
            continue;
        }
        // Tables are read through their address, not the binding.
        used.push((buffer, USAGE_READ));
        let mut seen = HashSet::new();
        for r in slots.resources.all() {
            if r != 0 && seen.insert(r) {
                used.push((r, USAGE_READ | USAGE_WRITE | USAGE_SAMPLE));
            }
        }
    }
    if resident {
        used.clear();
    }
    if named {
        let bound = &mut batch.named;
        s.roots.for_each(|_, r| {
            if let RootRef::Va(va) = r {
                bound.bind(va);
            }
        });
    }
    for (resource, usage) in used {
        chain.push(CmdUseResource {
            base: CmdBase::new(compute::USE_RESOURCE),
            resource,
            usage,
        });
    }
    let groups = groups.map(u64::from);
    match indirect {
        // An indirect command buffer's records run after the chain, below.
        _ if icb.is_some() => {}
        Some((buffer, offset)) => chain.push(CmdDispatchIndirect {
            base: CmdBase::new(compute::DISPATCH_INDIRECT),
            buffer,
            offset,
        }),
        None => chain.push(CmdDispatch {
            base: CmdBase::new(compute::DISPATCH),
            size: size(groups),
        }),
    }
    let msc = debug::msc(gpu);
    let label = msc.map(|_| {
        let groups = match indirect {
            Some((b, o)) => format!("from {b:#x}+{o:#x}"),
            None => format!("{groups:?}"),
        };
        format!(
            "dispatch {} {} groups {groups} {}",
            debug::next(),
            p.name,
            debug::roots(&s.roots)
        )
    });
    if let (Some(m), Some(label)) = (msc, &label) {
        m.push_group(encoder, label);
    }
    match chain {
        Out::Chain(mut chain) => {
            // After what is kept for the encoder, in order.
            batch.flush_compute(encoder);
            if let Some(head) = chain.link() {
                let _t = prof::time(prof::P::DispatchMetal);
                if batch.mtl4_is(encoder) {
                    // D6: the dispatch flies on the batch's Metal 4 run.
                    batch.mtl4_encode(gpu, mtl4::space::COMPUTE, head);
                } else {
                    // SAFETY: a winemetal call on the batch's open encoder; the
                    // chain and what it points to live until it returns.
                    unsafe { (gpu.wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head) };
                }
            }
        }
        Out::Cmds(_) if batching => {
            if batch.compute_pending.len() >= submit::BATCHED {
                batch.flush_compute(encoder);
            }
        }
        Out::Cmds(_) => {
            if let Some(head) = batch.compute_scratch.link() {
                let _t = prof::time(prof::P::DispatchMetal);
                if batch.mtl4_is(encoder) {
                    // D6: the dispatch flies on the batch's Metal 4 run.
                    batch.mtl4_encode(gpu, mtl4::space::COMPUTE, head);
                } else {
                    // SAFETY: a winemetal call on the batch's open encoder; the
                    // commands and what they point to live until it returns.
                    unsafe { (gpu.wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head) };
                }
            }
        }
    }
    // `TARPON_D3D12_ICB=1`: the records, behind everything the chain set.
    if let Some((icb, n)) = icb {
        batch.flush_compute(encoder);
        crate::icb::execute(gpu, encoder, icb, n);
    }
    if let Some(m) = msc {
        m.pop_group(encoder);
    }
    if submit::dispatch_split() {
        batch.what = Some(match indirect {
            Some(_) => format!("{} (groups on the GPU)", p.name),
            None => p.name.clone(),
        });
    }
    if !submit::sync() {
        if submit::dispatch_split() {
            batch.end();
        }
        return;
    }
    // Synchronous: this dispatch ran alone; say what it reached if it failed.
    let Some((status, why)) = batch.end_reporting() else {
        return;
    };
    if debug::victim(&why) {
        eprintln!("tarpon-d3d12: a dispatch ended {status:?}: {why}");
    } else {
        let strays: Vec<String> = s
            .heaps
            .iter()
            .filter(|h| h.0 != D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER && h.1 != 0)
            .map(|h| {
                format!(
                    "{}; {}",
                    debug::stray_entries(h.2),
                    debug::entries_near(h.2, &s.roots)
                )
            })
            .collect();
        eprintln!(
            "tarpon-d3d12: a dispatch ended {status:?}: {why} ({} {}, groups {groups:?}, threads {:?}, argument buffer {} bytes, roots {} {}, {})",
            label.as_deref().unwrap_or("dispatch"),
            p.name,
            p.threads,
            p.args_len,
            debug::constants(&s.roots),
            debug::roots(&s.roots),
            strays.join("; ")
        );
    }
}

/// Writes `roots` into the argument buffer at `cpu` where `p`'s layout puts
/// them, and notes the buffers root views reach in `used`.
/// (`None` where nothing is declared per draw: the buffers are not looked
/// up then).
pub(crate) fn write_roots(
    cpu: *mut u8,
    p: &Pipeline,
    roots: &Roots,
    mut used: Option<&mut Vec<(Handle, u32)>>,
) {
    if let Some((offset, va, buffer)) = p.static_samplers {
        // SAFETY: inside the argument buffer (offset + 8 <= `p.args_len`).
        unsafe { cpu.add(offset as usize).cast::<u64>().write_unaligned(va) };
        if let Some(used) = used.as_deref_mut() {
            used.push((buffer, USAGE_READ));
        }
    }
    roots.for_each(|param, root| {
        let Some(&(offset, size)) = p.args.get(param as usize) else {
            return;
        };
        // SAFETY: inside the argument buffer, which is `p.args_len` long
        // (offset + size <= it).
        unsafe {
            match root {
                RootRef::Constants(v) => {
                    let n = v.len().min(size as usize / 4);
                    std::ptr::copy_nonoverlapping(
                        v.as_ptr().cast::<u8>(),
                        cpu.add(offset as usize),
                        n * 4,
                    );
                }
                RootRef::Va(va) => {
                    cpu.add(offset as usize).cast::<u64>().write_unaligned(va);
                    if let Some(used) = used.as_deref_mut()
                        && let Some(b) = buffer_at(va)
                    {
                        used.push((b, USAGE_READ | USAGE_WRITE));
                    }
                }
            }
        }
    });
}

/// The bytes a copy between a buffer and a texture of `size` texels takes
/// in the buffer, `row` bytes a row and `image` an image (0: rows
/// together); all of it from there where neither is known.
fn rows_extent(row: u32, image: u32, size: [u32; 3]) -> u64 {
    let depth = u64::from(size[2].max(1));
    if image > 0 {
        u64::from(image) * depth
    } else if row > 0 {
        u64::from(row) * u64::from(size[1].max(1)) * depth
    } else {
        u64::MAX / 2
    }
}

fn size3(s: [u32; 3]) -> Size {
    Size {
        width: u64::from(s[0]),
        height: u64::from(s[1]),
        depth: u64::from(s[2]),
    }
}

fn origin3(o: [u32; 3]) -> Origin {
    Origin {
        x: u64::from(o[0]),
        y: u64::from(o[1]),
        z: u64::from(o[2]),
    }
}

/// A texture's region copied into a texture of another block size
/// (`Cmd::TextureToTexture` with `via`, `textures::blocks_copy`): the
/// source's elements (`via` bytes each, `src_block` texels square) into a
/// staging buffer, row by row, and from there into the destination as its
/// own texels (`dst.4`), as D3D12 copies a plain texel into a compressed
/// block or back.
fn blocks_copy(
    batch: &mut Batch,
    src: (Handle, u32, u32, [u32; 3], [u32; 3]),
    dst: (Handle, u32, u32, [u32; 3], [u32; 3]),
    via: u32,
    src_block: u32,
) {
    let gpu = batch.gpu;
    let (s, s_level, s_slice, s_origin, s_size) = src;
    let (d, d_level, d_slice, d_origin, d_size) = dst;
    let columns = s_size[0].div_ceil(src_block.max(1));
    let rows = s_size[1].div_ceil(src_block.max(1));
    let depth = s_size[2].max(1);
    let row = columns * via;
    let image = row * rows;
    let len = u64::from(image) * u64::from(depth);
    if len == 0 {
        return;
    }
    let Some((staging, at, _)) = batch.arena.take(gpu, len) else {
        return;
    };
    let c = CmdCopyTextureToBuffer {
        base: CmdBase::new(blit::COPY_TEXTURE_TO_BUFFER),
        src: s,
        slice: s_slice,
        level: s_level,
        origin: origin3(s_origin),
        size: size3(s_size),
        dst: staging,
        offset: at,
        bytes_per_row: row,
        bytes_per_image: image,
    };
    batch.copy(
        c,
        || "texture to texture of another block, out".into(),
        Span::texels(s, s_level, s_slice, s_origin, s_size),
        Span::bytes(staging, at, len),
    );
    let c = CmdCopyBufferToTexture {
        base: CmdBase::new(blit::COPY_BUFFER_TO_TEXTURE),
        src: staging,
        src_offset: at,
        bytes_per_row: row,
        bytes_per_image: image,
        size: size3(d_size),
        dst: d,
        slice: d_slice,
        level: d_level,
        origin: origin3(d_origin),
    };
    batch.copy(
        c,
        || "texture to texture of another block, in".into(),
        Span::bytes(staging, at, len),
        Span::texels(d, d_level, d_slice, d_origin, d_size),
    );
}

/// Clears a UAV on the GPU: a buffer's range is filled (by bytes where
/// the value's four bytes are one, else copied over from a filled staging
/// buffer); a texture's level 0 is copied over from a filled staging
/// buffer, for formats of 32-bit channels and of four 8-bit ones.
/// A texel of the Metal format `metal` (`bytes` bytes) holding a UAV
/// clear's four values: floats (`ClearUnorderedAccessViewFloat`) converted
/// as D3D12 converts them (to half with rounding to nearest even, to unorm
/// clamped and rounded, to 11- and 10-bit floats by their half's top bits),
/// integers (`ClearUnorderedAccessViewUint`) taken as their low bits, as
/// many channels as the format has. `None` for a format not known here.
pub(crate) fn clear_texel(
    metal: u32,
    bytes: u32,
    words: &[u32; 4],
    float: bool,
) -> Option<Vec<u8>> {
    let f = |i: usize| f32::from_bits(words[i]);
    let unorm = |i: usize, max: f32| -> u32 {
        if float {
            let v = f(i);
            if v.is_nan() {
                0
            } else {
                (v.clamp(0.0, 1.0) * max).round() as u32
            }
        } else {
            words[i] & max as u32
        }
    };
    let half_of = |i: usize| -> u16 { if float { half(f(i)) } else { words[i] as u16 } };
    let halves = |n: usize| {
        (0..n)
            .flat_map(|i| half_of(i).to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let bytes_of = |n: usize, max: f32| (0..n).map(|i| unorm(i, max) as u8).collect::<Vec<u8>>();
    let shorts_of = |n: usize, max: f32| {
        (0..n)
            .flat_map(|i| (unorm(i, max) as u16).to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let t = match (metal, bytes) {
        // 32-bit channels: the values as they are.
        (53..=55, 4) | (103..=105, 8) | (123..=125, 16) => words
            .iter()
            .take(bytes as usize / 4)
            .flat_map(|w| w.to_le_bytes())
            .collect(),
        // RGBA8 and BGRA8.
        (70..=74 | 80 | 81, 4) => {
            let mut t = bytes_of(4, 255.0);
            if matches!(metal, 80 | 81) {
                t.swap(0, 2);
            }
            t
        }
        // R8, RG8 unorm and uint.
        (10 | 13, 1) => bytes_of(1, 255.0),
        (30 | 33, 2) => bytes_of(2, 255.0),
        // R16, RG16, RGBA16 unorm and uint.
        (20 | 23, 2) => shorts_of(1, 65535.0),
        (60 | 63, 4) => shorts_of(2, 65535.0),
        (110 | 113, 8) => shorts_of(4, 65535.0),
        // R16, RG16, RGBA16 float.
        (25, 2) => halves(1),
        (65, 4) => halves(2),
        (115, 8) => halves(4),
        // RGB10A2 unorm.
        (90, 4) => {
            let v = unorm(0, 1023.0)
                | unorm(1, 1023.0) << 10
                | unorm(2, 1023.0) << 20
                | unorm(3, 3.0) << 30;
            v.to_le_bytes().to_vec()
        }
        // R11G11B10 float: integer clears supply packed channel bits.
        // Float clears take the unsigned high bits of each channel's half.
        (92, 4) => {
            let small = |i: usize, bits: u32| -> u32 {
                let mask = (1 << bits) - 1;
                if !float {
                    return words[i] & mask;
                }
                let v = f(i);
                let h = if v.is_nan() || v <= 0.0 { 0 } else { half(v) };
                u32::from(h) >> (15 - bits) & mask
            };
            let v = small(0, 11) | small(1, 11) << 11 | small(2, 10) << 22;
            v.to_le_bytes().to_vec()
        }
        _ => return None,
    };
    Some(t)
}

/// `x` as a half, rounded to nearest even (infinity past the largest).
pub(crate) fn half(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        // Infinity or NaN (a quiet NaN keeps a payload bit).
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // Subnormal half (or zero): the mantissa with its hidden bit,
        // shifted, rounded to nearest even.
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let half_m = m >> shift;
        let rest = m & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        let round = u32::from(rest > halfway || (rest == halfway && half_m & 1 == 1));
        return sign | (half_m + round) as u16;
    }
    let half_m = man >> 13;
    let rest = man & 0x1fff;
    let round = u32::from(rest > 0x1000 || (rest == 0x1000 && half_m & 1 == 1));
    // A carry out of the mantissa moves to the exponent, as it should.
    sign | ((((e as u32) << 10) | half_m) + round) as u16
}

fn clear_uav(
    batch: &mut Batch,
    resource: &ID3D12Resource,
    va: u64,
    len: u64,
    words: [u32; 4],
    float: bool,
) {
    let gpu = batch.gpu;
    let Some(r) = resource::of(Some(resource)) else {
        return;
    };
    if r.texture == 0 {
        let (start, len) = if va == 0 {
            (0, r.desc.Width)
        } else {
            (va.saturating_sub(r.gpu), len)
        };
        let len = len.min(r.desc.Width.saturating_sub(start)) / 4 * 4;
        let Some((buffer, at)) = buffer_span(r.gpu + start).filter(|_| start % 4 == 0) else {
            if r.cpu.is_null() {
                return;
            }
            // Not where a blit fills: on the CPU, once the GPU is done.
            batch.drain(submit::Drain::Clear);
            // SAFETY: inside the buffer's shared memory, which no GPU work
            // uses now (the GPU did all that came before).
            unsafe {
                let p = r.cpu.add(start as usize).cast::<u32>();
                for i in 0..(len / 4) as usize {
                    p.add(i).write_unaligned(words[0]);
                }
            }
            return;
        };
        if len == 0 {
            return;
        }
        let bytes = words[0].to_le_bytes();
        if bytes.iter().all(|&b| b == bytes[0]) {
            let c = CmdFillBuffer {
                base: CmdBase::new(blit::FILL_BUFFER),
                buffer,
                offset: at,
                length: len,
                value: bytes[0],
            };
            batch.copy(
                c,
                || "UAV clear".into(),
                Span::NONE,
                Span::bytes(buffer, at, len),
            );
            return;
        }
        let piece = len.min(1 << 20);
        let Some((staging, staging_at, cpu)) = batch.arena.take(gpu, piece) else {
            return;
        };
        // SAFETY: the `piece` bytes just taken.
        unsafe {
            let p = cpu.cast::<u32>();
            for i in 0..(piece / 4) as usize {
                p.add(i).write_unaligned(words[0]);
            }
        }
        let mut done = 0;
        while done < len {
            let n = piece.min(len - done);
            let c = CmdCopyBuffer {
                base: CmdBase::new(blit::COPY_BUFFER_TO_BUFFER),
                src: staging,
                src_offset: staging_at,
                dst: buffer,
                dst_offset: at + done,
                length: n,
            };
            batch.copy(
                c,
                || "UAV clear".into(),
                Span::bytes(staging, staging_at, n),
                Span::bytes(buffer, at + done, n),
            );
            done += n;
        }
        return;
    }
    let Some(f) = formats::of(r.desc.Format) else {
        return;
    };
    let Some(texel) = clear_texel(f.metal, f.bytes, &words, float) else {
        stub("ClearUnorderedAccessView of a texture of this format");
        return;
    };
    let (w, h) = (r.desc.Width as u32, r.desc.Height.max(1));
    let depth = if r.desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(r.desc.DepthOrArraySize).max(1)
    } else {
        1
    };
    let row = u64::from(w) * u64::from(f.bytes);
    let image = row * u64::from(h);
    let total = image * u64::from(depth);
    let Some((staging, _, cpu)) = gpu.wm.new_buffer(
        gpu.device,
        total,
        tarpon_metal::STORAGE_SHARED | crate::untracked(),
    ) else {
        return;
    };
    // Released once the command buffer is done with it.
    batch.keep(staging);
    // SAFETY: fresh shared memory of at least `total` bytes.
    unsafe {
        for i in 0..(total / u64::from(f.bytes)) as usize {
            std::ptr::copy_nonoverlapping(texel.as_ptr(), cpu.add(i * texel.len()), texel.len());
        }
    }
    for slice in 0..r.slices {
        let c = CmdCopyBufferToTexture {
            base: CmdBase::new(blit::COPY_BUFFER_TO_TEXTURE),
            src: staging,
            src_offset: 0,
            bytes_per_row: row as u32,
            bytes_per_image: image as u32,
            size: size3([w, h, depth]),
            dst: r.texture,
            slice,
            level: 0,
            origin: origin3([0; 3]),
        };
        batch.copy(
            c,
            || "UAV clear".into(),
            Span::whole(staging),
            Span::texels(r.texture, 0, slice, [0; 3], [w, h, depth]),
        );
    }
}

impl List {
    /// Records a UAV clear of the view at `cpu` over `resource`.
    pub(crate) fn clear_uav(
        &self,
        cpu: &D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: Option<&ID3D12Resource>,
        words: [u32; 4],
        float: bool,
        rects: u32,
        _prects: *const RECT,
    ) {
        let Some(resource) = resource else { return };
        if rects > 0 {
            stub("ClearUnorderedAccessView of rectangles (the whole view is cleared)");
        }
        // A buffer view's range, as its entry holds it.
        let (va, len) = if cpu.ptr == 0 {
            (0, 0)
        } else {
            // SAFETY: a CPU descriptor handle of one of our heaps.
            let e = unsafe { (cpu.ptr as *const tarpon_metal::DescriptorEntry).read_unaligned() };
            if e.texture_view_id != 0 && e.metadata >> 63 == 0 {
                (0, 0)
            } else {
                (e.gpu_va, e.metadata & 0xffff_ffff)
            }
        };
        self.push(Cmd::ClearUav {
            resource: resource.clone(),
            va,
            len,
            words,
            float,
        });
    }

    /// Holds an epoch open from the first command recorded until the list is
    /// executed, reset or dropped (`TARPON_GPU_RELEASE_EXACT=1`).
    #[inline]
    fn hold_epoch(&self) {
        if !epochs::lists_enabled() || self.kind == D3D12_COMMAND_LIST_TYPE_BUNDLE {
            return;
        }
        let mut e = self.epoch.lock().unwrap_or_else(|e| e.into_inner());
        if !e.is_open() {
            *e = epochs::Scope::begin_list();
        }
    }

    /// Lets go of the epoch of the recorded commands (the list is executed
    /// and committed, reset or dropped).
    pub(crate) fn release_epoch(&self) {
        if epochs::lists_enabled() {
            *self.epoch.lock().unwrap_or_else(|e| e.into_inner()) = epochs::Scope::none();
        }
    }

    pub(crate) fn push(&self, cmd: Cmd) {
        self.hold_epoch();
        let has_geo = matches!(&cmd, Cmd::Pipeline(p) if draw::geometry_of(Some(p)).is_some());
        let mut rec = self.cmds.lock().unwrap_or_else(|e| e.into_inner());
        let rec = std::sync::Arc::make_mut(&mut rec);
        if has_geo {
            rec.has_geometry = true;
        }
        rec.cmds.push(cmd);
    }
}

impl Fence {
    /// The fence has reached `value`: events waiting for it or less fire.
    ///
    /// The events are set under the fence's lock, so a title that sees the
    /// value (`GetCompletedValue`) and closes an event it gave never has it
    /// set after (by another object of the handle's number). The value for
    /// `GetCompletedValue` without the lock (`fencetime`'s `poll`) follows
    /// once they are set; meanwhile `reaching` sends it to the lock.
    pub(crate) fn reach(&self, value: u64) {
        use std::sync::atomic::Ordering::SeqCst;
        let mut v = self.value.lock().unwrap_or_else(|e| e.into_inner());
        self.reaching.store(true, SeqCst);
        let raised = value > v.0;
        v.0 = v.0.max(value);
        let now = v.0;
        // `TARPON_FENCE_LATENCY`: the title's side is timed from here.
        let set_ns = if raised && fencetime::latency() {
            let t = fencetime::qpc_ns();
            self.set_ns.store(t, SeqCst);
            t
        } else {
            0
        };
        v.1.retain(|&(want, event)| {
            if want <= now {
                // SAFETY: the event the caller gave SetEventOnCompletion.
                let _ = unsafe { windows::Win32::System::Threading::SetEvent(event) };
                if set_ns != 0 {
                    fencetime::event_set(event.0 as isize, set_ns);
                }
                false
            } else {
                true
            }
        });
        self.completed.fetch_max(now, SeqCst);
        self.reaching.store(false, SeqCst);
        if raised {
            crate::fencewake::moved();
        }
    }
}

#[cfg(test)]
mod clear_tests {
    use super::*;

    #[test]
    fn halves_round_to_nearest_even() {
        assert_eq!(half(0.0), 0);
        assert_eq!(half(1.0), 0x3c00);
        assert_eq!(half(-2.0), 0xc000);
        assert_eq!(half(0.5), 0x3800);
        assert_eq!(half(65504.0), 0x7bff);
        assert_eq!(half(65520.0), 0x7c00);
        assert_eq!(half(f32::INFINITY), 0x7c00);
        assert_eq!(half(1.0 + 1.0 / 2048.0), 0x3c00, "a tie to even");
        assert_eq!(half(1.0 + 3.0 / 2048.0), 0x3c02, "a tie to even, up");
        assert_eq!(half(5.960_464_5e-8), 0x0001, "the smallest subnormal");
    }

    #[test]
    fn clear_texels_take_the_formats_encoding() {
        let w = |v: [f32; 4]| v.map(f32::to_bits);
        assert_eq!(
            clear_texel(115, 8, &w([1.0, 0.5, 0.0, 1.0]), true).unwrap(),
            [0x00, 0x3c, 0x00, 0x38, 0, 0, 0x00, 0x3c]
        );
        assert_eq!(
            clear_texel(25, 2, &w([2.0, 0.0, 0.0, 0.0]), true).unwrap(),
            [0x00, 0x40]
        );
        assert_eq!(
            clear_texel(10, 1, &w([1.0, 0.0, 0.0, 0.0]), true).unwrap(),
            [255]
        );
        assert_eq!(
            clear_texel(65, 4, &w([0.0, 0.0, 0.0, 0.0]), true).unwrap(),
            [0; 4]
        );
        assert_eq!(
            clear_texel(23, 2, &[0x1_2345, 0, 0, 0], false).unwrap(),
            [0x45, 0x23]
        );
        // RG11B10: 1.0 is 0x3c0 in 11 bits (half 0x3c00 >> 4) and 0x1e0 in
        // 10 (>> 5).
        let v = u32::from_le_bytes(
            clear_texel(92, 4, &w([1.0, 1.0, 1.0, 0.0]), true)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(v, 0x3c0 | 0x3c0 << 11 | 0x1e0 << 22);
        assert_eq!(
            clear_texel(92, 4, &[0xb80, 0x13c0, 0x5c0, 0], false).unwrap(),
            (0x380u32 | 0x3c0 << 11 | 0x1c0 << 22).to_le_bytes()
        );
        assert!(clear_texel(93, 4, &w([0.0; 4]), true).is_none());
    }

    #[test]
    fn flat_roots_preserve_order_overwrite_and_reset_cleanly() {
        let mut roots = Roots::default();
        roots.set_constants(2, 1, &[0x11, 0x22]);
        roots.set_va(0, 0x1000);
        roots.set_constants(65, 0, &[0x33]);
        roots.set_va(64, 0x2000);
        // Partial overwrite merges into existing constants at param 2.
        roots.set_constants(2, 0, &[0xAA]);

        let snapshot = |r: &Roots| -> Vec<(u32, Result<u64, Vec<u32>>)> {
            let mut out = Vec::new();
            r.for_each(|p, v| match v {
                RootRef::Va(va) => out.push((p, Ok(va))),
                RootRef::Constants(c) => out.push((p, Err(c.to_vec()))),
            });
            out
        };
        assert_eq!(
            snapshot(&roots),
            vec![
                (0, Ok(0x1000)),
                (2, Err(vec![0xAA, 0x11, 0x22])),
                (64, Ok(0x2000)),
                (65, Err(vec![0x33])),
            ]
        );

        // Switching VA -> constants -> VA on the same slot replaces cleanly.
        roots.set_constants(0, 0, &[7, 8]);
        roots.set_va(2, 0x3000);
        assert_eq!(
            snapshot(&roots),
            vec![
                (0, Err(vec![7, 8])),
                (2, Ok(0x3000)),
                (64, Ok(0x2000)),
                (65, Err(vec![0x33])),
            ]
        );

        // Clearing forgets all bindings without dropping slot buffers, and a
        // subsequent constant write does not leak old words.
        roots.clear();
        assert!(snapshot(&roots).is_empty());
        roots.set_constants(0, 1, &[9]);
        assert_eq!(snapshot(&roots), vec![(0, Err(vec![0, 9]))]);
    }
}

#[cfg(test)]
mod groups_ahead_tests {
    use super::past_barrier_when;

    /// The look ahead for a geometry pipeline's groups passes a barrier
    /// only with the switch, never an aliasing one or one of every
    /// unordered access, and keeps the buffers the passed ones name.
    #[test]
    fn the_look_ahead_passes_only_barriers_that_name_what_they_change() {
        let mut named = Vec::new();
        assert!(
            !past_barrier_when(false, &mut named, false, false, &[1]),
            "off: every barrier ends it"
        );
        assert!(named.is_empty());
        assert!(
            past_barrier_when(true, &mut named, false, false, &[]),
            "a texture barrier"
        );
        assert!(past_barrier_when(true, &mut named, false, false, &[7, 9]));
        assert!(past_barrier_when(true, &mut named, false, false, &[9, 11]));
        assert_eq!(named, [7, 9, 11], "each named buffer once");
        assert!(
            !past_barrier_when(true, &mut named, true, false, &[]),
            "aliasing"
        );
        assert!(
            !past_barrier_when(true, &mut named, false, true, &[]),
            "every unordered access"
        );
        assert_eq!(named, [7, 9, 11]);
    }
}
