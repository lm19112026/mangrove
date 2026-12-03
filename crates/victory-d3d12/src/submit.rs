//! Submitting to Metal. The work of one `ExecuteCommandLists` is encoded
//! into few command buffers that are committed without waiting: a run of
//! dispatches shares one compute encoder (a memory barrier between each two),
//! draws to the same targets share one render encoder, and copies in a row
//! share a blit encoder up to a resource barrier or a copy that reads or
//! writes what one before it in there wrote (or writes what it read). Fences
//! waited for at the start of an encoder and updated at its end keep it
//! behind the work before it without a trip through the CPU (resources
//! reached through argument buffers are not tracked by Metal): by default
//! one `MTLFence` keeps each encoder behind everything before it, as the
//! queue's one-at-a-time waits did; `VICTORY_D3D12_ENCODER_ORDER=d3d12`
//! orders them only as D3D12 does, across resource barriers (`order`).
//! A command buffer is committed once it holds
//! [`commit_every`] pieces of work and at the end of the call, so the GPU
//! starts while the rest is encoded. A thread of ours waits for each in
//! order, reports one that failed, keeps its GPU times and releases its
//! memory; fences signalled behind it are reached then.
//!
//! The memory a submission takes for its GPU work (argument buffers, draw
//! parameters, a UAV clear's staging, the groups and records our kernels
//! work out for the work after them) goes back for reuse only once the
//! submission's last command buffer is done: work in a later command
//! buffer of the submission may read what was taken while an earlier one
//! was being encoded. (A GTA run froze on a fence never reached after
//! memory given back with a submission's first command buffer was handed
//! to the work encoded after it while the second still had to read it.)
//!
//! A fence waited for, a signal not reached, a command buffer not done or
//! the encoder lock held for longer than `VICTORY_D3D12_STALL_SECS` (5 by
//! default, 0 turns it off) prints what every queue has pending ([`watch`]).
//!
//! `VICTORY_D3D12_SYNC=1` brings back the old way: every dispatch, pass and
//! copy in a command buffer of its own, waited for at once, and indirect
//! records read on the CPU, so a failure names its dispatch with the heap
//! entries it likely reached.
//!
//! Encoding and committing hold one lock ([`lock`]), so the fence's updates
//! reach Metal in the order its waits were encoded.
//!
//! A hold (`VictoryExecuteHeld`, [`execute_held`]) keeps a submission's
//! command buffers, the signals after it and everything submitted after it
//! uncommitted, in order, until its release (`VictoryRelease`): the
//! submission is encoded while the GPU still runs the work before it, and
//! committed once the caller has done what that work had to finish first.
//! Nothing changes without one.
//!
//! Once a second, a line sums up the work and its times per frame (the
//! frames the swap chains presented in that second).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, MutexGuard};
use std::time::{Duration, Instant};

use super::*;
use victory_metal::render::Chain;
use victory_metal::render::{self as rm, RenderPassInfo};
use victory_metal::{
    CmdBase, CmdFence, CmdFillBuffer, CommandBufferStatus, blit, compute, property,
};

/// Whether every piece of work runs in a command buffer of its own and is
/// waited for (`VICTORY_D3D12_SYNC=1`).
pub(crate) fn sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_D3D12_SYNC").is_ok_and(|v| v == "1"))
}

/// Whether every dispatch, pass and copy goes in a command buffer of its
/// own (committed without waiting) whose GPU time is put down to what it
/// ran: the compute shader, the pass by its targets and first pipeline, or
/// the kind of copy (`VICTORY_D3D12_PROFILE=1`). Every five seconds the
/// most expensive are listed with their GPU time and count per frame.
pub(crate) fn profile() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_D3D12_PROFILE").is_ok_and(|v| v == "1"))
}

/// Dispatches, draws and copies a command buffer takes before it is
/// committed (`VICTORY_D3D12_COMMIT_EVERY`, 256 by default).
fn commit_every() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_D3D12_COMMIT_EVERY")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(256)
    })
}

/// Pieces of work the first command buffer of a submission takes before it
/// is committed (`VICTORY_D3D12_COMMIT_FIRST`, 32 by default), so the GPU
/// starts on it while the rest is encoded.
fn commit_first() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_D3D12_COMMIT_FIRST")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(32)
            .min(commit_every())
    })
}

/// Whether two dispatches in one encoder are always kept apart by a memory
/// barrier, or only where the list had a resource barrier between them
/// (`VICTORY_D3D12_DISPATCH_BARRIERS=d3d12`), as D3D12 orders them.
pub(crate) fn barrier_every_dispatch() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| {
        std::env::var("VICTORY_D3D12_DISPATCH_BARRIERS").map_or(true, |v| v != "d3d12")
    })
}

/// Whether compute encoders let their dispatches overlap
/// (`MTLDispatchTypeConcurrent`): with D3D12's barriers only
/// ([`barrier_every_dispatch`] off), else they run one after another
/// (`MTLDispatchTypeSerial`), where a memory barrier between every two
/// changes nothing. A serial encoder drains the GPU between dispatches,
/// which for GTA's thousands of small ones a frame is most of their time.
pub(crate) fn concurrent_dispatches() -> bool {
    !barrier_every_dispatch()
}

/// Whether `ExecuteIndirect` runs from its records on the GPU where it can
/// (`VICTORY_D3D12_INDIRECT=cpu` reads every record on the CPU, after the
/// GPU finished what came before).
pub(crate) fn indirect_on_gpu() -> bool {
    static GPU: OnceLock<bool> = OnceLock::new();
    *GPU.get_or_init(|| {
        !sync() && std::env::var("VICTORY_D3D12_INDIRECT").map_or(true, |v| v != "cpu")
    })
}

/// Whether an indirect dispatch starts an encoder of its own, so that the
/// fence orders it behind the dispatch that wrote its records, or follows
/// it in the same encoder behind a memory barrier
/// (`VICTORY_D3D12_INDIRECT_ENCODERS=0`; every encoder costs the GPU time).
pub(crate) fn indirect_own_encoder() -> bool {
    static OWN: OnceLock<bool> = OnceLock::new();
    *OWN.get_or_init(|| std::env::var("VICTORY_D3D12_INDIRECT_ENCODERS").map_or(true, |v| v != "0"))
}

/// Whether every copy has a blit encoder of its own
/// (`VICTORY_D3D12_COPY_ENCODERS=each`), rather than copies in a row
/// sharing one ([`Batch::copy`]).
fn copy_encoder_each() -> bool {
    static EACH: OnceLock<bool> = OnceLock::new();
    *EACH.get_or_init(|| std::env::var("VICTORY_D3D12_COPY_ENCODERS").is_ok_and(|v| v == "each"))
}

/// Whether draws and dispatches leave out what their encoder already has
/// (`VICTORY_D3D12_LEAN=1`, off by default): a pipeline, depth-stencil,
/// rasterizer and blend state, viewports, scissors and buffers a render
/// encoder was given by the draw before are not given again, nor the heaps
/// a compute encoder has; and a draw or dispatch of the same pipeline with
/// the same root arguments as the one before it (each record of an
/// `ExecuteIndirect`, most of all) takes the same top-level argument
/// buffer rather than one written afresh. Only with a residency set,
/// where nothing is declared per draw.
pub(crate) fn lean() -> bool {
    lean_level() >= 1
}

/// Whether, besides [`lean`], the draws of a render pass and the
/// dispatches of a compute encoder go to Metal together, a call for many
/// rather than one each (`VICTORY_D3D12_LEAN=2`): they are kept in the
/// open encoder's chain until it ends or holds [`BATCHED`] commands. Not
/// where work is labelled, profiled or waited for one by one.
pub(crate) fn batched() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| lean_level() >= 2 && !sync() && !profile())
}

/// Commands an encoder's chain takes before they go to Metal ([`batched`]).
pub(crate) const BATCHED: usize = 1024;

fn lean_level() -> u32 {
    static LEVEL: OnceLock<u32> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("VICTORY_D3D12_LEAN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// Whether copies in a row share a blit encoder across resource barriers
/// that are not aliasing barriers (`VICTORY_D3D12_COPY_ENCODERS=merge`,
/// which tells copies apart by their regions too, `order::copy_regions`),
/// rather than a barrier ending it. The barrier orders the copies before it
/// against the work after it that touches the same resources: copies after
/// it in the encoder that read or write what one before it wrote (or
/// write what one read) go in an encoder of their own all the same
/// ([`Batch::copy`]), and all other work is in encoders of its own, behind
/// this one. Two resources in the same memory are told apart only by an
/// aliasing barrier, which still ends the encoder.
fn copy_encoders_merge() -> bool {
    static MERGE: OnceLock<bool> = OnceLock::new();
    *MERGE.get_or_init(|| {
        !sync()
            && !profile()
            && std::env::var("VICTORY_D3D12_COPY_ENCODERS")
                .is_ok_and(|v| v.split(',').any(|w| w == "merge"))
    })
}

static ENCODE: Mutex<()> = Mutex::new(());

/// The lock encoding and committing hold.
pub(crate) fn lock() -> MutexGuard<'static, ()> {
    ENCODE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The fence every encoder waits for at its start and updates at its end.
pub(crate) fn fence(gpu: &Gpu) -> Handle {
    static FENCE: OnceLock<Handle> = OnceLock::new();
    *FENCE.get_or_init(|| {
        // SAFETY: a winemetal call on our device.
        let f = unsafe { (gpu.wm.MTLDevice_newFence)(gpu.device) };
        if f == 0 {
            eprintln!("victory-d3d12: no MTLFence: work is waited for one piece at a time");
        }
        let line = format!(
            "victory-d3d12: submission {} (VICTORY_D3D12_SYNC=1 waits for every piece of work), \
             a command buffer after {} pieces of work, then every {}, memory barriers between {} dispatches, \
             indirect records read on the {}, GPU work labelled: {}",
            if sync() || f == 0 {
                "synchronous"
            } else {
                "asynchronous"
            },
            commit_first(),
            commit_every(),
            if barrier_every_dispatch() {
                "all"
            } else {
                "barrier-separated (concurrent)"
            },
            if indirect_on_gpu() {
                "GPU where they can be"
            } else {
                "CPU"
            },
            debug::on(),
        );
        tracing::info!("{line}");
        eprintln!("{line}");
        f
    })
}

/// The encoder open in a [`Batch`].
pub(crate) enum Open {
    None,
    /// With the dispatches encoded in it so far.
    Compute {
        encoder: Handle,
        dispatches: u32,
    },
    Render(draw::Pass),
    /// With what its copies read and wrote.
    Blit {
        encoder: Handle,
        reads: Vec<order::Span>,
        writes: Vec<order::Span>,
    },
}

/// The command buffer being encoded and its open encoder, for one
/// `ExecuteCommandLists`. Dropping it commits what it holds.
pub(crate) struct Batch {
    pub gpu: &'static Gpu,
    pool: Handle,
    cmdbuf: Handle,
    pub open: Open,
    /// Memory of the command buffer's argument buffers and draw parameters.
    pub arena: draw::Arena,
    /// Objects released once the command buffer is done.
    keep: Vec<Handle>,
    work: u32,
    /// Command buffers committed so far.
    committed: u32,
    /// Where GPU work is labelled: the labels and notes of its encoders,
    /// for the report of a command buffer that fails.
    notes: Vec<String>,
    /// What the command buffer ran, where [`profile`]: its GPU time is put
    /// down to it.
    pub what: Option<String>,
    /// A kernel of ours (records counted, geometry groups) wrote what the
    /// next dispatch in the encoder may read: it goes behind a barrier.
    pub helper_wrote: bool,
    /// Where [`lean`]: the top-level argument buffer last written for a
    /// draw (`[0]`) and a dispatch (`[1]`), by its pipeline and root
    /// arguments' generation (`Batch::next_generation`), for the next of the
    /// same to take again: (pipeline, generation, buffer, offset).
    pub args: [Option<(usize, u64, Handle, u64)>; 2],
    /// Where [`lean`]: the converter's draw parameters of an indirect draw
    /// (no counts, only the index type), by index type.
    pub indirect_params: [Option<(Handle, u64)>; 3],
    /// Where [`lean`]: what the open compute encoder has at the
    /// converter's heap and argument buffer indices (`bind`), none known
    /// after a kernel of ours set its own.
    pub compute_bound: [Option<(Handle, u64)>; 3],
    /// Where [`batched`]: dispatches not yet given to the open compute
    /// encoder ([`Batch::flush_compute`]).
    pub compute_pending: cmds::Cmds,
    /// Where [`lean`] and not batched: one dispatch's commands.
    pub compute_scratch: cmds::Cmds,
    /// The same of draws, for the open render encoder.
    pub render_pending: cmds::Cmds,
    pub render_scratch: cmds::Cmds,
    /// Where [`batched`]: blit commands (including wait/update fences) kept
    /// for the open blit encoder ([`Batch::flush_blit`]).
    pub blit_pending: cmds::Cmds,
    /// Reusable buffer of fence handles to wait on when opening an encoder.
    waits_scratch: Vec<Handle>,
    /// Cached `draw::Bound` allocation reused across render passes.
    pub bound_pool: Option<Box<draw::Bound>>,
    /// Per-batch monotonic generation for root-argument deduplication.
    generation: u64,
    /// The fence the open encoder updates at its end (`order`).
    update: Handle,
    /// The command buffer holds recorded Metal work of this label, timed
    /// ([`metal_timed`]).
    timed: Option<Arc<str>>,
    /// A caller reports a failure in detail (`end_reporting`).
    detail: bool,
    failure: Option<(CommandBufferStatus, String)>,
    started: Instant,
    /// The queue (its address) and the submission's number, for the stall
    /// report.
    queue: usize,
    submission: u64,
    _holding: Holding,
    _lock: MutexGuard<'static, ()>,
    /// The title queue type of the work being encoded (`queues`): its
    /// command buffers hold work of no other.
    pub tag: u8,
    /// The lane (`lanes`) whose Metal queue and fence chain it encodes into.
    pub lane: usize,
}

impl Batch {
    /// The batch of one `ExecuteCommandLists` of `lists` lists on `queue`
    /// (its address, which names it in the stall report), on the first lane.
    pub(crate) fn new(gpu: &'static Gpu, queue: usize, lists: usize) -> Batch {
        Self::on_lane(gpu, queue, lists, 0)
    }

    /// As [`Batch::new`], into lane `lane`'s Metal queue (`lanes`).
    pub(crate) fn on_lane(gpu: &'static Gpu, queue: usize, lists: usize, lane: usize) -> Batch {
        // The lock `execute_held` took for the held submission, or our own.
        let lock = HANDED.with(|h| h.borrow_mut().take()).unwrap_or_else(lock);
        let submission = SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1;
        let holding = Holding::begin(format!(
            "submission #{submission} ({lists} lists) on queue {queue:#x}{}",
            if lane != 0 {
                " (second Metal queue)"
            } else {
                ""
            }
        ));
        let _ = fence(gpu);
        // SAFETY: a winemetal call; popped when the batch goes, on this
        // thread, after everything autoreleased into it is done with.
        let pool = unsafe { (gpu.wm.NSAutoreleasePool_alloc_init)() };
        Batch {
            gpu,
            pool,
            cmdbuf: 0,
            open: Open::None,
            arena: draw::Arena::default(),
            keep: Vec::new(),
            work: 0,
            committed: 0,
            notes: Vec::new(),
            what: None,
            helper_wrote: false,
            args: [None; 2],
            indirect_params: [None; 3],
            compute_bound: [None; 3],
            compute_pending: cmds::Cmds::default(),
            compute_scratch: cmds::Cmds::default(),
            render_pending: cmds::Cmds::default(),
            render_scratch: cmds::Cmds::default(),
            blit_pending: cmds::Cmds::default(),
            waits_scratch: Vec::new(),
            bound_pool: None,
            generation: 1,
            update: 0,
            timed: None,
            detail: false,
            failure: None,
            started: Instant::now(),
            queue,
            submission,
            _holding: holding,
            _lock: lock,
            tag: 0,
            lane,
        }
    }

    /// The order its encoders keep (`order`): its lane's.
    fn order(&self) -> MutexGuard<'static, order::Order> {
        order::order_of(self.lane)
    }

    /// The fence this batch's lane's encoders wait for and update (`order`'s
    /// chain, `lanes`).
    fn chain(&self) -> Handle {
        crate::lanes::chain(self.gpu, self.lane)
    }

    fn cmdbuf(&mut self) -> Handle {
        if self.cmdbuf == 0 {
            let _t = prof::time(prof::P::CommandBuffer);
            let (wm, msc) = (self.gpu.wm, debug::msc(self.gpu));
            phase(Phase::CommandBuffer);
            // SAFETY: winemetal calls on our queue; the command buffer comes
            // back autoreleased and is retained until it is done.
            unsafe {
                let queue = crate::lanes::metal_queue(self.gpu, self.lane);
                let c = msc
                    .and_then(|m| m.command_buffer(queue))
                    .unwrap_or_else(|| (wm.MTLCommandQueue_commandBuffer)(queue));
                (wm.NSObject_retain)(c);
                self.cmdbuf = c;
            }
            phase(Phase::Encoding);
            if let Some(m) = msc {
                m.label(self.cmdbuf, &format!("command buffer {}", debug::next()));
            }
            add(S::CommandBuffers, 1);
        }
        self.cmdbuf
    }

    /// Monotonic per-batch generation for root arguments (no atomic traffic;
    /// `Batch::args` lives only for this submission).
    #[inline]
    pub(crate) fn next_generation(&mut self) -> u64 {
        let g = self.generation;
        self.generation += 1;
        g
    }

    /// Whether encoder commands (fences, blits, draws, dispatches) are
    /// batched into per-encoder [`cmds::Cmds`] buffers.
    #[inline]
    pub(crate) fn batching_encoders(&self) -> bool {
        batched() && debug::msc(self.gpu).is_none()
    }

    /// Encodes a helper compute dispatch (heap translation, view patch,
    /// indirect count / geometry groups) into the open compute encoder. When
    /// [`Batch::batching_encoders`], commands append directly to
    /// [`Batch::compute_pending`] so `WAIT_FOR_FENCE`, helper dispatches, and
    /// `UPDATE_FENCE` share a single Wine-to-Metal `encodeCommands` call.
    pub(crate) fn encode_compute_helper(&mut self, encode: impl FnOnce(&mut cmds::Cmds, u32)) {
        let encoder = self.compute_for_dispatch();
        let before = self.dispatch_in_encoder();
        self.compute_bound = [None; 3];
        if self.batching_encoders() {
            encode(&mut self.compute_pending, before);
            if self.compute_pending.len() >= BATCHED {
                self.flush_compute(encoder);
            }
        } else {
            self.flush_compute(encoder);
            self.compute_scratch.clear();
            encode(&mut self.compute_scratch, before);
            if let Some(head) = self.compute_scratch.link() {
                // SAFETY: a winemetal call on our open compute encoder; the
                // commands live until it returns.
                unsafe { (self.gpu.wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head) };
            }
            self.compute_scratch.clear();
        }
    }

    /// The open compute encoder, opened after what is open is ended, for a
    /// dispatch (`exec`), which keeps what the encoder was given in
    /// [`Batch::compute_bound`] and may keep its commands for it
    /// ([`batched`]).
    pub(crate) fn compute_for_dispatch(&mut self) -> Handle {
        if let Open::Compute { encoder, .. } = self.open {
            return encoder;
        }
        add(
            match self.open {
                Open::Blit { .. } => S::ComputeAfterBlit,
                Open::Render(_) => S::ComputeAfterRender,
                _ => S::ComputeAfterNone,
            },
            1,
        );
        self.end();
        let _t = prof::time(prof::P::OpenCompute);
        let cmdbuf = self.cmdbuf();
        let wm = self.gpu.wm;
        // SAFETY: winemetal calls on our command buffer; the encoder is
        // held by the batch's pool until it is ended.
        let encoder =
            unsafe { (wm.MTLCommandBuffer_computeCommandEncoder)(cmdbuf, concurrent_dispatches()) };
        self.begin(encoder, Kind::Compute, false);
        if let Some(m) = debug::msc(self.gpu) {
            let label = format!("compute {}", debug::next());
            m.label(encoder, &label);
            self.notes.push(label);
        }
        add(S::ComputeEncoders, 1);
        self.compute_bound = [None; 3];
        self.open = Open::Compute {
            encoder,
            dispatches: 0,
        };
        encoder
    }

    /// How many dispatches the open compute encoder held before this one,
    /// which it now counts.
    pub(crate) fn dispatch_in_encoder(&mut self) -> u32 {
        self.work += 1;
        add(S::Dispatches, 1);
        match &mut self.open {
            Open::Compute { dispatches, .. } => {
                *dispatches += 1;
                *dispatches - 1
            }
            _ => 0,
        }
    }

    /// A render encoder for `info`, after what is open is ended; the caller
    /// keeps its pass in `open`.
    pub(crate) fn render(&mut self, info: &mut RenderPassInfo) -> Option<Handle> {
        self.end();
        let _t = prof::time(prof::P::OpenRender);
        let cmdbuf = self.cmdbuf();
        // SAFETY: winemetal calls on our command buffer; `info` outlives
        // the call; the encoder is held by the batch's pool until it ends.
        let encoder = unsafe { (self.gpu.wm.MTLCommandBuffer_renderCommandEncoder)(cmdbuf, info) };
        if encoder == 0 {
            return None;
        }
        // Behind everything before it: draws and clears of the same targets
        // are ordered without a barrier in D3D12.
        self.begin(encoder, Kind::Render, true);
        add(S::RenderEncoders, 1);
        Some(encoder)
    }

    /// Notes `n` draws.
    pub(crate) fn drew_many(&mut self, n: u64) {
        self.work += n as u32;
        add(S::Draws, n);
    }

    /// The work encoded next is the title's of queue type `kind`
    /// (`queues`): where that changes between the compute queue's and the
    /// rest, the command buffer so far is committed, so that each holds
    /// work of one.
    pub(crate) fn title_queue(&mut self, kind: u8) {
        let tag = if kind == queues::COMPUTE {
            queues::COMPUTE
        } else {
            0
        };
        if tag != self.tag {
            self.commit();
            self.tag = tag;
        }
    }

    /// Notes a draw.
    pub(crate) fn drew(&mut self) {
        self.drew_many(1);
    }

    /// Runs the blit command `c`, which reads `reads` and writes `writes`, in
    /// the open blit encoder, or in a new one where none is open, a resource
    /// barrier came since, or it reads what a copy in it wrote or writes what
    /// one read or wrote (`VICTORY_D3D12_COPY_ENCODERS=each` gives every copy
    /// its own). When [`Batch::batching_encoders`], consecutive copies in the
    /// same blit encoder are buffered in [`Batch::blit_pending`] and sent to
    /// Metal in one `encodeCommands` call.
    pub(crate) fn copy<C: victory_metal::render::Command + 'static>(
        &mut self,
        c: C,
        label: impl Fn() -> String,
        reads: order::Span,
        writes: order::Span,
    ) {
        let wm = self.gpu.wm;
        let each = copy_encoder_each() || sync() || profile();
        let can_join = !each
            && matches!(&self.open, Open::Blit { reads: r, writes: w, .. }
            if !order::depends(&reads, &writes, r, w));
        // Behind copies since the last barrier that it depends on, which
        // may run beside the work after them (`order`).
        let (conflicts, noted) = if can_join {
            let conflicts = self.order().try_join_copy(reads, writes);
            (conflicts, !conflicts)
        } else {
            (self.order().copy_conflicts(&reads, &writes), false)
        };
        if !can_join || conflicts {
            add(
                match self.open {
                    Open::Blit { .. } => S::BlitAfterBlit,
                    Open::None => S::BlitAfterNone,
                    _ => S::BlitAfterOther,
                },
                1,
            );
            if conflicts {
                self.full_barrier();
            } else {
                self.end();
            }
            let _t = prof::time(prof::P::OpenBlit);
            let cmdbuf = self.cmdbuf();
            // SAFETY: a winemetal call on our command buffer; the encoder is
            // held by the batch's pool until it is ended.
            let encoder = unsafe { (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf) };
            self.begin(encoder, Kind::Blit, false);
            if let Some(m) = debug::msc(self.gpu) {
                let label = format!("copies {}", debug::next());
                m.label(encoder, &label);
                self.notes.push(label);
            }
            add(S::BlitEncoders, 1);
            self.open = Open::Blit {
                encoder,
                reads: Vec::new(),
                writes: Vec::new(),
            };
        }
        let Open::Blit {
            encoder,
            reads: r,
            writes: w,
        } = &mut self.open
        else {
            return;
        };
        r.push(reads);
        w.push(writes);
        let encoder = *encoder;
        if !noted {
            self.order().note_copy(reads, writes);
        }
        if let Some(m) = debug::msc(self.gpu) {
            m.push_group(encoder, &label());
        }
        if profile() {
            self.what = Some(format!("copy {}", label()));
        }
        if self.batching_encoders() && !each {
            self.blit_pending.push(c);
            if self.blit_pending.len() >= BATCHED {
                self.flush_blit(encoder);
            }
        } else {
            self.blit_pending.push(c);
            self.flush_blit(encoder);
        }
        if let Some(m) = debug::msc(self.gpu) {
            m.pop_group(encoder);
        }
        add(S::Copies, 1);
        self.work += 1;
        if each {
            self.end();
        }
    }

    /// Host work on Metal recorded into a list (`VictoryMetalRecord`): `run`
    /// encodes into a command buffer of its own, which has no encoder open,
    /// between the batch's (what came before is committed first, and what
    /// comes after goes in the next), with the fence every encoder of ours
    /// waits for and updates, which its encoders must wait for and update
    /// too. The command buffer's GPU time is kept under `label`
    /// ([`metal_timed`]).
    pub(crate) fn metal(&mut self, label: Option<&Arc<str>>, run: impl FnOnce(Handle, Handle)) {
        // Behind everything before it (where encoders overlap, a join puts
        // it all behind the one fence).
        self.join();
        self.commit();
        let cmdbuf = self.cmdbuf();
        if let (Some(m), Some(label)) = (debug::msc(self.gpu), label) {
            self.notes.push(format!("recorded Metal work: {label}"));
            m.label(cmdbuf, label);
        }
        run(cmdbuf, self.chain());
        self.work += 1;
        add(S::MetalWork, 1);
        if profile() {
            self.what = label.map(|l| l.to_string());
        }
        self.timed = label.cloned();
        self.commit();
    }

    /// Before work that writes the shader-visible heap whose Metal buffer is
    /// `heap` (a heap translation, `heaps::encode`): every encoder before it
    /// that bound the heap is done before the next encoder starts. Shaders
    /// index heaps at will, so any encoder that bound the heap may read any
    /// slot the write rewrites. In a chain of encoders (`order`) ending the
    /// open encoder does it; where encoders overlap
    /// (`VICTORY_D3D12_ENCODER_ORDER=d3d12`) the write waits for all of them,
    /// as after a barrier.
    pub(crate) fn heap_write_begin(&mut self, heap: Handle) {
        let _ = heap;
        // With a second lane, its work so far is done first (`lanes`).
        self.lanes_before();
        // With encoders that overlap (`order`), behind all of them.
        self.full_barrier();
    }

    /// After work that wrote `heap` ([`Batch::heap_write_begin`]): every
    /// encoder after it that binds the heap starts once the write is done:
    /// every encoder after it waits for it, as after a barrier (`order`).
    pub(crate) fn heap_write_end(&mut self, heap: Handle) {
        let _ = heap;
        // With encoders that overlap (`order`), all after it wait for it.
        self.full_barrier();
        // With a second lane, its later work too (`lanes`).
        self.lanes_after();
    }

    /// With a second lane (`lanes`), before work that the other lane's work
    /// must not run beside (a write of a shader-visible heap, which shaders
    /// on either lane index at will): the other lane's work so far is done
    /// first. Nothing without one.
    fn lanes_before(&mut self) {
        if !crate::lanes::active() {
            return;
        }
        let (gpu, lane) = (self.gpu, self.lane);
        let markers = crate::lanes::mark_others(gpu, lane);
        if markers.is_empty() {
            return;
        }
        self.metal(None, |cmdbuf, chain| {
            if let Some(events) = gpu.wm.events.as_ref() {
                for m in &markers {
                    // SAFETY: a winemetal call on our open command buffer, no
                    // encoder open; the other lane's live event.
                    unsafe {
                        (events.MTLCommandBuffer_encodeWaitForEvent)(cmdbuf, m.event, m.value)
                    };
                }
            }
            fence_encoder(gpu, cmdbuf, chain);
        });
    }

    /// With a second lane (`lanes`), after such work: the other lane's later
    /// work waits for it.
    fn lanes_after(&mut self) {
        if !crate::lanes::active() {
            return;
        }
        let (gpu, lane) = (self.gpu, self.lane);
        let mut marker = None;
        self.metal(None, |cmdbuf, chain| {
            marker = crate::lanes::encode_marker(gpu, lane, cmdbuf, chain);
        });
        if let Some(m) = marker {
            crate::lanes::others_wait(gpu, lane, m.event, m.value);
        }
    }

    /// Resource barriers (`aliasing` where one is an aliasing barrier):
    /// copies after them go in a blit encoder of their own (unless
    /// [`copy_encoders_merge`]), and what is encoded after them waits for
    /// everything before them (`order`).
    pub(crate) fn barrier(&mut self, aliasing: bool) {
        add(S::Barriers, 1);
        let blit_stays = !aliasing && copy_encoders_merge();
        self.order_barrier(blit_stays);
    }

    /// A barrier in the order of encoders; an open blit encoder stays open
    /// where `blit_stays` and nothing runs beside it.
    fn order_barrier(&mut self, blit_stays: bool) {
        let blit = matches!(self.open, Open::Blit { .. });
        let can_keep = !blit || blit_stays;
        if self.order().barrier_if_kept(can_keep) {
            self.end();
            self.order().barrier();
        } else if blit {
            add(S::BlitsKept, 1);
        }
    }

    /// Ends the open encoder; what is encoded after it waits for everything
    /// encoded before (as across a resource barrier). For GPU work of ours
    /// that later work reads, or that must run behind all earlier work.
    pub(crate) fn full_barrier(&mut self) {
        self.end();
        self.order().barrier();
    }

    /// What is encoded next waits for everything encoded before, as across
    /// a barrier: the open encoder stays open where nothing runs beside it
    /// and not `own` (the caller puts a memory barrier in it), else it ends.
    pub(crate) fn behind_all(&mut self, own: bool) {
        if own || !matches!(self.open, Open::Compute { .. }) {
            self.full_barrier();
        } else {
            self.order_barrier(false);
        }
    }

    /// A command list starts: with encoders ordered as D3D12 orders them, it
    /// waits for everything before it (as at a barrier).
    pub(crate) fn list_start(&mut self) {
        if order::mode() == order::Mode::D3d12 {
            self.order_barrier(false);
        }
    }

    /// Where encoders overlap (`order`): ends the open encoder and encodes
    /// one behind everything before it that updates the one fence every
    /// encoder waits for in a chain, so that what waits for that fence
    /// (a present, recorded Metal work) is behind all of it.
    fn join(&mut self) {
        if order::mode() != order::Mode::D3d12 {
            return;
        }
        self.end_encoder();
        let chain = self.chain();
        // Without the scratch buffer, everything stays as it is: encoders
        // overlap, and a present may not wait for all of them.
        let Some(scratch) = join_scratch(self.gpu) else {
            return;
        };
        let Some(waits) = self.order().join(chain) else {
            return;
        };
        let wm = self.gpu.wm;
        let cmdbuf = self.cmdbuf();
        // SAFETY: winemetal calls on our command buffer and its new encoder;
        // the chain lives until `encodeCommands` returns.
        unsafe {
            let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
            let mut c = Chain::default();
            for f in waits {
                c.push(CmdFence {
                    base: CmdBase::new(blit::WAIT_FOR_FENCE),
                    fence: f,
                });
            }
            // An encoder with nothing in it may not run its fence commands.
            c.push(CmdFillBuffer {
                base: CmdBase::new(blit::FILL_BUFFER),
                buffer: scratch,
                offset: 0,
                length: 4,
                value: 0,
            });
            c.push(CmdFence {
                base: CmdBase::new(blit::UPDATE_FENCE),
                fence: chain,
            });
            if let Some(head) = c.link() {
                (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head);
            }
            (wm.MTLCommandEncoder_endEncoding)(encoder);
        }
        add(S::Joins, 1);
    }

    /// Keeps `h` alive until the command buffer is done, then releases it.
    pub(crate) fn keep(&mut self, h: Handle) {
        if h != 0 {
            self.keep.push(h);
        }
    }

    /// Gives the open compute encoder `encoder` the dispatches kept for it
    /// ([`batched`]).
    pub(crate) fn flush_compute(&mut self, encoder: Handle) {
        if let Some(head) = self.compute_pending.link() {
            let _t = prof::time(prof::P::DispatchMetal);
            // SAFETY: a winemetal call on the open encoder; the commands and
            // what they point to live until it returns.
            unsafe { (self.gpu.wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head) };
        }
        self.compute_pending.clear();
    }

    /// Gives the open blit encoder `encoder` the blit commands kept for it
    /// ([`batched`]).
    fn flush_blit(&mut self, encoder: Handle) {
        if let Some(head) = self.blit_pending.link() {
            // SAFETY: a winemetal call on the open encoder; the commands live
            // until it returns.
            unsafe { (self.gpu.wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head) };
        }
        self.blit_pending.clear();
    }

    /// Encodes the fence waits a new `encoder` of `kind` starts with (with
    /// `all`, behind everything before it), and notes the fence it updates
    /// at its end (`order`). When [`Batch::batching_encoders`], the wait
    /// commands are buffered at the head of the encoder's pending command
    /// buffer so they ride in the first batched `encodeCommands` call rather
    /// than paying a dedicated Wine-to-Metal call per encoder.
    fn begin(&mut self, encoder: Handle, kind: Kind, all: bool) {
        let chain = self.chain();
        if encoder == 0 {
            return;
        }
        let update = self
            .order()
            .open_into(self.gpu, chain, all, &mut self.waits_scratch);
        self.update = update;
        if self.waits_scratch.is_empty() {
            return;
        }
        add(S::FenceWaits, self.waits_scratch.len() as u64);
        if self.batching_encoders() {
            let dst = match kind {
                Kind::Render => &mut self.render_pending,
                Kind::Compute => &mut self.compute_pending,
                Kind::Blit => &mut self.blit_pending,
            };
            for &fence in &self.waits_scratch {
                match kind {
                    Kind::Render => dst.push(rm::FenceOp {
                        base: CmdBase::new(rm::cmd::WAIT_FOR_FENCE),
                        fence,
                        stages: rm::stage::ALL,
                    }),
                    Kind::Compute => dst.push(CmdFence {
                        base: CmdBase::new(compute::WAIT_FOR_FENCE),
                        fence,
                    }),
                    Kind::Blit => dst.push(CmdFence {
                        base: CmdBase::new(blit::WAIT_FOR_FENCE),
                        fence,
                    }),
                }
            }
            return;
        }
        let wm = self.gpu.wm;
        let scratch = match kind {
            Kind::Render => &mut self.render_scratch,
            Kind::Compute => &mut self.compute_scratch,
            Kind::Blit => &mut self.blit_pending,
        };
        scratch.clear();
        for &fence in &self.waits_scratch {
            match kind {
                Kind::Render => scratch.push(rm::FenceOp {
                    base: CmdBase::new(rm::cmd::WAIT_FOR_FENCE),
                    fence,
                    stages: rm::stage::ALL,
                }),
                Kind::Compute => scratch.push(CmdFence {
                    base: CmdBase::new(compute::WAIT_FOR_FENCE),
                    fence,
                }),
                Kind::Blit => scratch.push(CmdFence {
                    base: CmdBase::new(blit::WAIT_FOR_FENCE),
                    fence,
                }),
            }
        }
        if let Some(head) = scratch.link() {
            // SAFETY: a winemetal call on the new encoder of that kind; the
            // commands live until it returns.
            unsafe {
                match kind {
                    Kind::Render => (wm.MTLRenderCommandEncoder_encodeCommands)(encoder, head),
                    Kind::Compute => (wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head),
                    Kind::Blit => (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head),
                }
            }
        }
        scratch.clear();
    }

    /// Ends the open encoder, if any (and commits, waiting where
    /// [`sync`], or where the command buffer is full).
    pub(crate) fn end(&mut self) {
        if self.end_encoder() {
            self.after_encoder();
        }
    }

    /// Ends the open encoder; whether one was open.
    fn end_encoder(&mut self) -> bool {
        if matches!(self.open, Open::None) {
            self.helper_wrote = false;
            return false;
        }
        let _t = prof::time(prof::P::EndEncoder);
        let wm = self.gpu.wm;
        // The fence orders what comes after the encoder (`order`).
        let f = std::mem::take(&mut self.update);
        self.helper_wrote = false;
        match std::mem::replace(&mut self.open, Open::None) {
            Open::None => return false,
            Open::Compute { encoder, .. } => {
                if f != 0 {
                    self.compute_pending.push(CmdFence {
                        base: CmdBase::new(compute::UPDATE_FENCE),
                        fence: f,
                    });
                }
                self.flush_compute(encoder);
                // SAFETY: winemetal call on our open encoder.
                unsafe { (wm.MTLCommandEncoder_endEncoding)(encoder) };
            }
            Open::Blit { encoder, .. } => {
                if f != 0 {
                    self.blit_pending.push(CmdFence {
                        base: CmdBase::new(blit::UPDATE_FENCE),
                        fence: f,
                    });
                }
                self.flush_blit(encoder);
                // SAFETY: winemetal call on our open encoder.
                unsafe { (wm.MTLCommandEncoder_endEncoding)(encoder) };
            }
            Open::Render(pass) => {
                if f != 0 {
                    self.render_pending.push(rm::FenceOp {
                        base: CmdBase::new(rm::cmd::UPDATE_FENCE),
                        fence: f,
                        stages: rm::stage::ALL,
                    });
                }
                draw::flush(self.gpu, pass.encoder, &mut self.render_pending);
                // SAFETY: winemetal call on our open encoder.
                unsafe { (wm.MTLCommandEncoder_endEncoding)(pass.encoder) };
                if profile() && self.what.is_none() {
                    self.what = Some(format!(
                        "pass {}, first {}",
                        pass.targets(),
                        pass.first.as_deref().unwrap_or("(no draw)")
                    ));
                }
                if let Some(label) = pass.label {
                    self.notes.push(if pass.notes.is_empty() {
                        label
                    } else {
                        format!("{label}, {} draws: {}", pass.draws, pass.notes.join("; "))
                    });
                }
                self.bound_pool = Some(pass.bound);
            }
        }
        self.order().close();
        true
    }

    fn after_encoder(&mut self) {
        // The first one early, so the GPU starts while the rest is encoded.
        let full = if self.committed == 0 {
            commit_first()
        } else {
            commit_every()
        };
        // Not while held: nothing runs before the release, and every
        // command buffer made counts against the queue's (64, `lib.rs`)
        // until done, the held ones too.
        let held = HOLDING.load(Ordering::Relaxed);
        if sync() || profile() || self.chain() == 0 || (self.work >= full && !held) {
            self.commit();
        }
    }

    /// Ends the open encoder and, where it was committed and waited for
    /// ([`sync`]) and failed, gives the failure to the caller to report
    /// instead of reporting it.
    pub(crate) fn end_reporting(&mut self) -> Option<(CommandBufferStatus, String)> {
        self.detail = true;
        self.end();
        self.detail = false;
        self.failure.take()
    }

    /// Commits the command buffer, if any, after ending its encoder. The
    /// batch keeps its memory: work encoded after this may still read it.
    pub(crate) fn commit(&mut self) {
        self.commit_as(false);
    }

    /// Commits the command buffer, if any, after ending its encoder; the
    /// `last` of the batch also takes the batch's memory and what it keeps
    /// alive, given back once it is done (and with it every command buffer
    /// before it), or once those are done where nothing is left to commit.
    fn commit_as(&mut self, last: bool) {
        self.end_encoder();
        let holds = last && (!self.keep.is_empty() || self.arena.holds());
        if self.cmdbuf == 0 && !holds {
            return;
        }
        let mut done = Done {
            cmdbuf: std::mem::take(&mut self.cmdbuf),
            chunks: if last {
                self.arena.take_chunks()
            } else {
                Vec::new()
            },
            keep: if last {
                std::mem::take(&mut self.keep)
            } else {
                Vec::new()
            },
            notes: std::mem::take(&mut self.notes),
            what: self.what.take(),
            timed: self.timed.take(),
            meta: Meta {
                seq: 0,
                submission: self.submission,
                queue: self.queue,
                committed_at: Instant::now(),
                work: self.work,
                last,
                tag: self.tag,
                lane: self.lane as u8,
            },
        };
        self.work = 0;
        // Held back, in order, while a hold lasts (`VictoryExecuteHeld`):
        // committed and sent at its release.
        if !(sync() || self.chain() == 0) {
            let mut h = hold();
            if h.holding {
                if done.cmdbuf != 0 {
                    self.committed += 1;
                }
                h.items.push(Item::Done(done));
                return;
            }
        }
        if done.cmdbuf != 0 {
            done.meta.seq = COMMAND_BUFFERS.fetch_add(1, Ordering::Relaxed) + 1;
            self.committed += 1;
            LAST_COMMIT_US.store(since_start_us(), Ordering::Relaxed);
            ENCODING_COMMITTED.store(u64::from(self.committed), Ordering::Relaxed);
            phase(Phase::Committing);
            let _t = prof::time(prof::P::Commit);
            // SAFETY: a winemetal call on our command buffer.
            unsafe { (self.gpu.wm.MTLCommandBuffer_commit)(done.cmdbuf) };
            phase(Phase::Encoding);
        }
        if sync() || self.chain() == 0 {
            let waited = Instant::now();
            let failure = finish(self.gpu, done, !self.detail);
            add(S::WaitUs, waited.elapsed().as_micros() as u64);
            if self.detail {
                self.failure = failure;
            }
        } else {
            send(done);
        }
    }

    /// Commits, then waits until the GPU has done everything committed so
    /// far (for records read on the CPU). While a hold lasts, what is held
    /// is released first ([`wait_for_release`]).
    pub(crate) fn drain(&mut self, why: Drain) {
        let started = Instant::now();
        self.commit();
        wait_for_release();
        phase(Phase::Draining);
        // Its own lane's work (`lanes`; all of it with one lane). The
        // records it reads were written there, or by the other lane behind
        // a fence this lane waited for on the GPU; waiting for the other
        // lane too could wait for work held on the GPU for a signal this
        // lane has yet to make.
        wait_lane_idle(self.lane);
        phase(Phase::Encoding);
        let (n, us) = match why {
            Drain::Counted => (S::DrainsCounted, S::DrainCountedUs),
            Drain::Geometry => (S::DrainsGeometry, S::DrainGeometryUs),
            Drain::Clear => (S::DrainsClear, S::DrainClearUs),
            Drain::Indirect => (S::DrainsIndirect, S::DrainIndirectUs),
        };
        add(n, 1);
        add(us, started.elapsed().as_micros() as u64);
    }
}

/// What kind of encoder a fence command goes to.
#[derive(Clone, Copy)]
enum Kind {
    Compute,
    Render,
    Blit,
}

/// Four bytes of GPU memory a join's copy fills (an encoder with nothing in
/// it may not run its fence commands).
fn join_scratch(gpu: &Gpu) -> Option<Handle> {
    static SCRATCH: OnceLock<Option<Handle>> = OnceLock::new();
    *SCRATCH.get_or_init(|| {
        gpu.wm
            .new_buffer(gpu.device, 16, victory_metal::STORAGE_PRIVATE)
            .map(|(b, _, _)| b)
    })
}

/// A blit encoder in `cmdbuf` (no encoder open) that waits for `fence` and
/// updates it: behind every encoder before it that updated the fence, and
/// every encoder after it that waits for the fence is behind it (`order`'s
/// chain). Nothing where there is no fence (work is waited for piece by
/// piece then).
pub(crate) fn fence_encoder(gpu: &Gpu, cmdbuf: Handle, fence: Handle) {
    if fence == 0 {
        return;
    }
    let wm = gpu.wm;
    // SAFETY: winemetal calls on our command buffer and its new encoder;
    // the chain lives until `encodeCommands` returns.
    unsafe {
        let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
        let mut c = Chain::default();
        c.push(CmdFence {
            base: CmdBase::new(blit::WAIT_FOR_FENCE),
            fence,
        });
        // An encoder with nothing in it may not run its fence commands.
        if let Some(scratch) = join_scratch(gpu) {
            c.push(CmdFillBuffer {
                base: CmdBase::new(blit::FILL_BUFFER),
                buffer: scratch,
                offset: 0,
                length: 4,
                value: 0,
            });
        }
        c.push(CmdFence {
            base: CmdBase::new(blit::UPDATE_FENCE),
            fence,
        });
        if let Some(head) = c.link() {
            (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head);
        }
        (wm.MTLCommandEncoder_endEncoding)(encoder);
    }
}

/// A command buffer of lane `lane` (`lanes`) apart from any batch: `run`
/// encodes into it (no encoder open) with the lane's chain, then it is
/// committed and handed to the completion thread. Under the encoder lock
/// (the caller's batch holds it), so it reaches the lane's queue in order.
pub(crate) fn side_buffer(gpu: &'static Gpu, lane: usize, run: impl FnOnce(Handle, Handle)) {
    let wm = gpu.wm;
    // SAFETY: winemetal calls on our queue; the command buffer comes back
    // autoreleased into this pool and is retained until it is done.
    let cmdbuf = unsafe {
        let pool = (wm.NSAutoreleasePool_alloc_init)();
        let c = (wm.MTLCommandQueue_commandBuffer)(crate::lanes::metal_queue(gpu, lane));
        if c != 0 {
            (wm.NSObject_retain)(c);
        }
        (wm.NSObject_release)(pool);
        c
    };
    if cmdbuf == 0 {
        return;
    }
    run(cmdbuf, crate::lanes::chain(gpu, lane));
    add(S::CommandBuffers, 1);
    let mut done = Done {
        cmdbuf,
        chunks: Vec::new(),
        keep: Vec::new(),
        notes: Vec::new(),
        what: None,
        timed: None,
        meta: Meta {
            seq: 0,
            submission: 0,
            queue: 0,
            committed_at: Instant::now(),
            work: 0,
            last: false,
            tag: 0,
            lane: lane as u8,
        },
    };
    // Held back, in order, while a hold lasts (`VictoryExecuteHeld`), as a
    // batch's command buffers are: committed and sent at its release.
    {
        let mut h = hold();
        if h.holding {
            h.items.push(Item::Done(done));
            return;
        }
    }
    done.meta.seq = COMMAND_BUFFERS.fetch_add(1, Ordering::Relaxed) + 1;
    done.meta.committed_at = Instant::now();
    // SAFETY: a winemetal call on our command buffer.
    unsafe { (wm.MTLCommandBuffer_commit)(cmdbuf) };
    send(done);
}

/// Why a submission waits for the GPU in the middle ([`Batch::drain`]).
#[derive(Clone, Copy)]
pub(crate) enum Drain {
    /// `ExecuteIndirect` with a count buffer: its records are read on the CPU.
    Counted,
    /// `ExecuteIndirect` of a geometry pipeline's draws.
    Geometry,
    /// `ExecuteIndirect` read on the CPU by choice (`VICTORY_D3D12_INDIRECT=cpu`).
    Indirect,
    /// A UAV clear the CPU does.
    Clear,
}

impl Drop for Batch {
    fn drop(&mut self) {
        // Where encoders overlap, the submission ends behind the one fence.
        self.join();
        self.commit_as(true);
        // SAFETY: the pool this batch pushed, popped once, on its thread.
        unsafe { (self.gpu.wm.NSObject_release)(self.pool) };
        add(S::EncodeUs, self.started.elapsed().as_micros() as u64);
    }
}

/// A committed command buffer and what it holds on to; or, without one
/// (`cmdbuf` 0), the memory of a submission whose command buffers were all
/// committed before, given back once they are done.
struct Done {
    cmdbuf: Handle,
    chunks: Vec<draw::Chunk>,
    keep: Vec<Handle>,
    notes: Vec<String>,
    what: Option<String>,
    timed: Option<Arc<str>>,
    meta: Meta,
}

/// What the stall report says of a command buffer.
#[derive(Clone, Copy)]
struct Meta {
    /// Its number among all command buffers (0: none, memory only).
    seq: u64,
    submission: u64,
    queue: usize,
    committed_at: Instant,
    /// Dispatches, draws and copies in it.
    work: u32,
    /// The submission's last, which gives its memory back.
    last: bool,
    /// The title queue type of its work (`queues`).
    tag: u8,
    /// Its lane (`lanes`).
    lane: u8,
}

// SAFETY: Metal objects may be waited for and released on any thread; the
// chunks' CPU addresses are not touched again.
unsafe impl Send for Done {}

/// A fence signalled behind the work committed before, by `queue` (its
/// address) at `at`.
struct Reach {
    fence: ID3D12Fence,
    value: u64,
    queue: usize,
    at: Instant,
    /// The fence's event's signal was encoded on the GPU (`lanes`): the
    /// reach leaves the event alone.
    encoded: bool,
    /// The lane (`lanes`) whose work it is reached behind: a reach held
    /// while a hold lasts goes to its lane's at the release.
    lane: u8,
}

// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for Reach {}

enum Item {
    Done(Done),
    Reach(Reach),
}

#[derive(Default)]
struct Pending {
    items: VecDeque<Item>,
    /// Command buffers sent and not yet done.
    in_flight: u64,
    /// The tickets of those, in order ([`ticket`]).
    tickets: VecDeque<u64>,
}

const fn no_pending() -> Mutex<Pending> {
    Mutex::new(Pending {
        items: VecDeque::new(),
        in_flight: 0,
        tickets: VecDeque::new(),
    })
}

/// What each lane (`lanes`) has committed and its completion thread has
/// yet to see done, in order: a signal of a queue is reached once its
/// lane's work before it is done.
static PENDING: [Mutex<Pending>; crate::lanes::LANES] =
    [const { no_pending() }; crate::lanes::LANES];

/// Command buffers sent so far, on any lane: each one's ticket.
static SENT: AtomicU64 = AtomicU64::new(0);

/// The tickets done so far, without the lock, for fast retired-object
/// polling in `residency::flush`: every ticket up to it is done, on every
/// lane.
static DONE_TICKET: AtomicU64 = AtomicU64::new(0);

/// What has been sent and is not done yet, if anything: work an object let
/// go now may still be used by ([`done_ticket`]). While a hold lasts, the
/// work it holds is counted as sent too: it is sent at the release, after
/// what was sent before.
pub(crate) fn ticket() -> Option<u64> {
    let held = {
        let h = hold();
        h.items
            .iter()
            .filter(|i| matches!(i, Item::Done(_)))
            .count() as u64
    };
    let any = held > 0 || (0..crate::lanes::count()).any(|l| pending_of(l).in_flight > 0);
    any.then(|| SENT.load(Ordering::Acquire) + held)
}

/// The latest completed submission ticket (lock-free).
#[inline]
pub(crate) fn done_ticket() -> u64 {
    DONE_TICKET.load(Ordering::Acquire)
}

/// Sets [`DONE_TICKET`] to what every lane has done: below the oldest
/// ticket a lane still has in flight, or all sent where none has.
fn note_done_ticket() {
    let sent = SENT.load(Ordering::Acquire);
    let done = (0..crate::lanes::count())
        .filter_map(|l| pending_of(l).tickets.front().map(|t| t - 1))
        .min()
        .unwrap_or(sent);
    DONE_TICKET.fetch_max(done, Ordering::AcqRel);
}

static ARRIVED: [Condvar; crate::lanes::LANES] = [const { Condvar::new() }; crate::lanes::LANES];
static FINISHED: [Condvar; crate::lanes::LANES] = [const { Condvar::new() }; crate::lanes::LANES];

/// The first lane's (the stall report's).
fn pending() -> MutexGuard<'static, Pending> {
    pending_of(0)
}

fn pending_of(lane: usize) -> MutexGuard<'static, Pending> {
    PENDING[lane.min(crate::lanes::LANES - 1)]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

fn send(done: Done) {
    let lane = usize::from(done.meta.lane).min(crate::lanes::LANES - 1);
    waiter(lane);
    let mut p = pending_of(lane);
    p.in_flight += 1;
    let ticket = SENT.fetch_add(1, Ordering::AcqRel) + 1;
    p.tickets.push_back(ticket);
    if done.cmdbuf != 0 {
        IN_FLIGHT_MAX.fetch_max(p.in_flight, Ordering::Relaxed);
    }
    p.items.push_back(Item::Done(done));
    ARRIVED[lane].notify_one();
}

/// Reaches `value` of `fence` once the work committed before is done; asked
/// for by `queue` (its address).
pub(crate) fn signal(queue: usize, fence: &ID3D12Fence, value: u64) -> windows_core::Result<()> {
    signal_from(queue, fence, value, false, 0)
}

/// As [`signal`], for a queue of lane `lane` (`lanes`): once that lane's
/// work before it is done. `encoded`: the fence's event's signal was
/// encoded on the GPU ahead of it (`lanes::signal`), else the reach sets
/// the event too.
pub(crate) fn signal_from(
    queue: usize,
    fence: &ID3D12Fence,
    value: u64,
    encoded: bool,
    lane: usize,
) -> windows_core::Result<()> {
    let f = fence.cast_object_ref::<Fence>()?;
    f.asked.fetch_max(value, Ordering::Relaxed);
    // Behind the held work while a hold lasts.
    {
        let mut h = hold();
        if h.holding {
            h.items.push(Item::Reach(Reach {
                fence: fence.clone(),
                value,
                queue,
                at: Instant::now(),
                encoded,
                lane: lane as u8,
            }));
            return Ok(());
        }
    }
    reach_after(f, fence, queue, value, encoded, lane);
    Ok(())
}

/// Reaches `value` of `fence` (`f`) once the work lane `lane` sent before is
/// done (`encoded`: as [`signal_from`]'s).
fn reach_after(
    f: &Fence,
    fence: &ID3D12Fence,
    queue: usize,
    value: u64,
    encoded: bool,
    lane: usize,
) {
    let lane = lane.min(crate::lanes::LANES - 1);
    let mut p = pending_of(lane);
    if p.in_flight == 0 && p.items.is_empty() {
        drop(p);
        f.reach(value);
        if !encoded {
            f.event_follows(value);
        }
    } else {
        p.items.push_back(Item::Reach(Reach {
            fence: fence.clone(),
            value,
            queue,
            at: Instant::now(),
            encoded,
            lane: lane as u8,
        }));
        ARRIVED[lane].notify_one();
    }
}

/// A submission's command buffers and the fence signals behind them, and
/// everything submitted after it on any queue, held back uncommitted until
/// a release ([`execute_held`], [`release_held`]).
struct Hold {
    holding: bool,
    items: Vec<Item>,
    since: Option<Instant>,
    /// Holds begun so far: the watchdog releases only the one it found
    /// late.
    begun: u64,
    /// The holder of the encoder lock waits for the release (a CPU read
    /// of records, a clear on the CPU, a present, a tile mapping waited
    /// for on the CPU) and touches nothing until then.
    encoder_waiting: bool,
}

static HOLD: Mutex<Hold> = Mutex::new(Hold {
    holding: false,
    items: Vec::new(),
    since: None,
    begun: 0,
    encoder_waiting: false,
});
/// Notified at a release.
static HOLD_RELEASED: Condvar = Condvar::new();
/// [`Hold::holding`], read without the lock where a stale answer costs at
/// most a command buffer more or less ([`Batch::after_encoder`]).
static HOLDING: AtomicBool = AtomicBool::new(false);

fn hold() -> MutexGuard<'static, Hold> {
    HOLD.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    /// The encoder lock [`execute_held`] took for the held submission's
    /// `ExecuteCommandLists` on this thread ([`Batch::new`] takes it).
    static HANDED: std::cell::RefCell<Option<MutexGuard<'static, ()>>> =
        const { std::cell::RefCell::new(None) };
}

/// Before work that needs the GPU to have run what came before (records
/// read on the CPU, a clear on the CPU, a present, a tile mapping waited
/// for on the CPU), by the holder of the encoder lock: while a hold lasts,
/// waits until what is held is released (by the holder, or the watchdog),
/// the lock kept. Never on the thread that releases.
pub(crate) fn wait_for_release() {
    let mut h = hold();
    if !h.holding {
        return;
    }
    h.encoder_waiting = true;
    add(S::HoldWaits, 1);
    let before = PHASE.load(Ordering::Relaxed);
    phase(Phase::HoldWait);
    while h.holding {
        h = HOLD_RELEASED.wait(h).unwrap_or_else(|e| e.into_inner());
    }
    h.encoder_waiting = false;
    drop(h);
    PHASE.store(before, Ordering::Relaxed);
}

/// How long a hold may last before the watchdog releases it.
const HOLD_LIMIT: Duration = Duration::from_secs(2);

/// Runs `execute` (an `ExecuteCommandLists`, of no lists too) as the start
/// of a hold: its command buffers, the signals after them and whatever is
/// submitted after it stay uncommitted until [`release_held`]. The encoder
/// lock is taken first and handed to `execute`'s submission: an encoding
/// under way finishes before the hold begins, so nothing submitted before
/// it is held. False (nothing run) where holds do not work (work waited for
/// piece by piece, the profile's command buffers, a trace, one list at a
/// time) or one lasts already.
pub(crate) fn execute_held(gpu: &'static Gpu, execute: impl FnOnce()) -> bool {
    if sync() || profile() || fence(gpu) == 0 || trace_on() || debug::serial_on() {
        return false;
    }
    // Refused at once while a hold lasts, not after its release.
    if hold().holding {
        return false;
    }
    let encoder = lock();
    {
        let mut h = hold();
        if h.holding {
            return false;
        }
        h.holding = true;
        HOLDING.store(true, Ordering::Relaxed);
        h.since = Some(Instant::now());
        h.begun += 1;
        h.encoder_waiting = false;
    }
    hold_watchdog(gpu);
    add(S::Holds, 1);
    HANDED.with(|h| *h.borrow_mut() = Some(encoder));
    execute();
    // Not taken where `execute` made no submission.
    drop(HANDED.with(|h| h.borrow_mut().take()));
    true
}

/// 0 where no hold lasts, 1 while one does, 2 while one does and the
/// holder of the encoder lock waits for its release (the call it is in
/// returns only after the release).
pub(crate) fn hold_state() -> u32 {
    let h = hold();
    match (h.holding, h.encoder_waiting) {
        (false, _) => 0,
        (true, false) => 1,
        (true, true) => 2,
    }
}

/// Commits what is held, in order, after the residency set took in what was
/// made since; false if nothing was held.
pub(crate) fn release_held(gpu: &Gpu) -> bool {
    release_where(gpu, |_| true)
}

/// [`release_held`] where `which` says the lasting hold is the one meant.
fn release_where(gpu: &Gpu, which: impl FnOnce(&Hold) -> bool) -> bool {
    residency::flush(gpu);
    let mut h = hold();
    if !h.holding || !which(&h) {
        return false;
    }
    h.holding = false;
    HOLDING.store(false, Ordering::Relaxed);
    if let Some(since) = h.since.take() {
        add(S::HeldUs, since.elapsed().as_micros() as u64);
    }
    for item in std::mem::take(&mut h.items) {
        match item {
            Item::Done(mut done) => {
                done.meta.committed_at = Instant::now();
                if done.cmdbuf != 0 {
                    done.meta.seq = COMMAND_BUFFERS.fetch_add(1, Ordering::Relaxed) + 1;
                    LAST_COMMIT_US.store(since_start_us(), Ordering::Relaxed);
                    add(S::HeldBuffers, 1);
                    // SAFETY: a winemetal call on a command buffer whose
                    // encoders were ended before it was held.
                    unsafe { (gpu.wm.MTLCommandBuffer_commit)(done.cmdbuf) };
                }
                send(done);
            }
            Item::Reach(r) => {
                if let Ok(f) = r.fence.cast_object_ref::<Fence>() {
                    reach_after(
                        f,
                        &r.fence,
                        r.queue,
                        r.value,
                        r.encoded,
                        usize::from(r.lane),
                    );
                }
            }
        }
    }
    drop(h);
    HOLD_RELEASED.notify_all();
    true
}

/// The watchdog: a hold that lasts past [`HOLD_LIMIT`] is released (the
/// caller failed to), so the GPU does not wait for good.
fn hold_watchdog(gpu: &'static Gpu) {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("victory-d3d12 hold watch".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_millis(100));
                    let late = {
                        let h = hold();
                        (h.holding && h.since.is_some_and(|since| since.elapsed() > HOLD_LIMIT))
                            .then_some(h.begun)
                    };
                    // That hold only: one begun since is not late.
                    if let Some(begun) = late
                        && release_where(gpu, |h| h.begun == begun)
                    {
                        add(S::HoldsTimedOut, 1);
                        eprintln!("victory-d3d12: a hold lasted over {HOLD_LIMIT:?}: released (VictoryRelease missing)");
                    }
                }
            });
    });
}

/// The most command buffers in flight at once since the last line.
static IN_FLIGHT_MAX: AtomicU64 = AtomicU64::new(0);

/// Waits until every command buffer committed so far, on every lane, is
/// done.
pub(crate) fn wait_idle() {
    for (lane, finished) in FINISHED.iter().enumerate().take(crate::lanes::count()) {
        let mut p = pending_of(lane);
        while p.in_flight > 0 {
            p = finished.wait(p).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Waits until every command buffer lane `lane` (`lanes`) committed so far
/// is done; with one lane, as [`wait_idle`].
fn wait_lane_idle(lane: usize) {
    let lane = lane.min(crate::lanes::LANES - 1);
    let mut p = pending_of(lane);
    while p.in_flight > 0 {
        p = FINISHED[lane].wait(p).unwrap_or_else(|e| e.into_inner());
    }
}

/// The command buffer the completion thread waits for, since when.
struct Current {
    cmdbuf: Handle,
    meta: Meta,
    since: Instant,
}

/// Set (under [`PENDING`]) as a lane's completion thread takes a command
/// buffer, cleared before it is released, so the stall report may ask Metal
/// about it under this lock.
static CURRENT: [Mutex<Option<Current>>; crate::lanes::LANES] =
    [const { Mutex::new(None) }; crate::lanes::LANES];

/// The first lane's (the stall report's).
fn current() -> MutexGuard<'static, Option<Current>> {
    current_of(0)
}

fn current_of(lane: usize) -> MutexGuard<'static, Option<Current>> {
    CURRENT[lane.min(crate::lanes::LANES - 1)]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// `VICTORY_HOST_QOS` (victory-gpu's `cores`, which raises victory-submit
/// and the threads it waits for): the calling thread at
/// `THREAD_PRIORITY_HIGHEST` or above, so the GPU's completions reach the
/// title's fences from the fastest cores.
fn raise_with_host_qos() {
    let on = std::env::var("VICTORY_HOST_QOS").is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off"));
    if !on {
        return;
    }
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
    };
    // SAFETY: the calling thread's own priority.
    unsafe {
        let now = GetThreadPriority(GetCurrentThread());
        if now < THREAD_PRIORITY_HIGHEST.0 {
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        }
    }
}

/// The thread that waits for lane `lane`'s committed command buffers, in
/// order, started once (the second lane's with its first, `lanes`).
fn waiter(lane: usize) {
    static STARTED: [OnceLock<()>; crate::lanes::LANES] =
        [const { OnceLock::new() }; crate::lanes::LANES];
    STARTED[lane].get_or_init(|| {
        if lane == 0 {
            watch();
        }
        std::thread::Builder::new()
            .name(if lane == 0 {
                "victory-d3d12 completion".into()
            } else {
                format!("victory-d3d12 completion {lane}")
            })
            .spawn(move || {
                raise_with_host_qos();
                let Some(gpu) = gpu() else { return };
                loop {
                    let item = {
                        let mut p = pending_of(lane);
                        loop {
                            if let Some(item) = p.items.pop_front() {
                                if let Item::Done(d) = &item
                                    && d.cmdbuf != 0
                                {
                                    *current_of(lane) = Some(Current {
                                        cmdbuf: d.cmdbuf,
                                        meta: d.meta,
                                        since: Instant::now(),
                                    });
                                }
                                break item;
                            }
                            p = ARRIVED[lane].wait(p).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    match item {
                        Item::Done(done) => {
                            finish(gpu, done, true);
                            {
                                let mut p = pending_of(lane);
                                p.in_flight -= 1;
                                p.tickets.pop_front();
                            }
                            note_done_ticket();
                            FINISHED[lane].notify_all();
                        }
                        Item::Reach(Reach {
                            fence,
                            value,
                            encoded,
                            ..
                        }) => {
                            if let Ok(f) = fence.cast_object_ref::<Fence>() {
                                f.reach(value);
                                if !encoded {
                                    f.event_follows(value);
                                }
                            }
                        }
                    }
                }
            })
            .expect("a thread for command buffer completion");
    });
}

/// Waits for `done`'s command buffer, keeps its GPU times, reports it
/// (where `report`) if it failed, and releases it and what it held. Its
/// failure, if any.
fn finish(gpu: &Gpu, done: Done, report: bool) -> Option<(CommandBufferStatus, String)> {
    let wm = gpu.wm;
    // SAFETY: winemetal calls on our retained command buffer, released once
    // here (after the stall report can no longer ask about it); the pool
    // holds what the report autoreleases.
    let failure = (done.cmdbuf != 0)
        .then(|| unsafe {
            let pool = (wm.NSAutoreleasePool_alloc_init)();
            (wm.MTLCommandBuffer_waitUntilCompleted)(done.cmdbuf);
            DONE_SEQ.fetch_max(done.meta.seq, Ordering::Release);
            // At the head of the queue since it was committed or the one
            // before it was seen done, whichever came last.
            let head = {
                let now = since_start_us();
                let before = LAST_DONE_US.swap(now, Ordering::Relaxed);
                let committed =
                    now.saturating_sub(done.meta.committed_at.elapsed().as_micros() as u64);
                Duration::from_micros(now.saturating_sub(before.max(committed)))
            };
            let status = (wm.MTLCommandBuffer_status)(done.cmdbuf);
            let start = (wm.MTLCommandBuffer_property)(done.cmdbuf, property::GPU_START_TIME);
            let end = (wm.MTLCommandBuffer_property)(done.cmdbuf, property::GPU_END_TIME);
            queues::ran(done.meta.tag, start, end);
            queues::lane_ran(done.meta.lane, start, end);
            timeline::finished(timeline::Times {
                submission: done.meta.submission,
                seq: done.meta.seq,
                last: done.meta.last,
                kernel_start: (wm.MTLCommandBuffer_property)(
                    done.cmdbuf,
                    property::KERNEL_START_TIME,
                ),
                kernel_end: (wm.MTLCommandBuffer_property)(done.cmdbuf, property::KERNEL_END_TIME),
                start,
                end,
            });
            let own = gpu_time(start, end);
            note_command_buffer(&done.meta, start, end);
            if let Some(what) = &done.what {
                profiled(what, own);
            }
            if let Some(label) = &done.timed {
                if status == CommandBufferStatus::Completed {
                    metal_timed(label, own);
                }
                // A tile mapping's (`VICTORY_D3D12_TILES`; it keeps only
                // those): a slow one is told with its times.
                if tiles::on() {
                    tiles::reserved::trace::finished(
                        done.cmdbuf,
                        head,
                        Duration::from_nanos(own),
                        Duration::from_nanos(end.saturating_sub(start)),
                        done.meta.committed_at,
                        status == CommandBufferStatus::Completed,
                    );
                }
            }
            let failure = (status != CommandBufferStatus::Completed).then(|| {
                let why = debug::msc(gpu)
                    .and_then(|m| m.report(done.cmdbuf))
                    .or_else(|| wm.command_buffer_error(done.cmdbuf))
                    .unwrap_or_else(|| "no error".into());
                (status, why)
            });
            {
                let mut c = current_of(usize::from(done.meta.lane));
                if c.as_ref().is_some_and(|c| c.cmdbuf == done.cmdbuf) {
                    *c = None;
                }
            }
            (wm.NSObject_release)(done.cmdbuf);
            (wm.NSObject_release)(pool);
            failure
        })
        .flatten();
    if let Some((status, why)) = &failure {
        add(S::Errors, 1);
        if report {
            if debug::victim(why) {
                eprintln!("victory-d3d12: a command buffer ended {status:?}: {why}");
            } else {
                eprintln!(
                    "victory-d3d12: a command buffer ended {status:?}: {why} (its encoders: {}){}",
                    if done.notes.is_empty() {
                        "not labelled, VICTORY_D3D12_GPU_DEBUG is 0".to_string()
                    } else {
                        done.notes.join(" | ")
                    },
                    if sync() {
                        ""
                    } else {
                        "; VICTORY_D3D12_SYNC=1 names the dispatch with the heap entries it reached"
                    }
                );
            }
        }
    }
    draw::recycle(gpu, done.chunks);
    for h in done.keep {
        // SAFETY: an object the command buffer held on to, released once.
        unsafe { (wm.NSObject_release)(h) };
    }
    failure
}

/// `VICTORY_FRAME_BUDGET=1`: each present prints when the command buffers
/// done since the last one were committed, and when the GPU ran them, on
/// the host's performance counter, the clock of victory-gpu's frame
/// timeline (`tools/perf`'s frame timeline merges the two lines).
fn budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRAME_BUDGET").is_some_and(|v| v != "0"))
}

/// The host's performance counter in microseconds.
fn qpc_us() -> u64 {
    use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    static FREQ: OnceLock<u64> = OnceLock::new();
    let freq = *FREQ.get_or_init(|| {
        let mut f = 0i64;
        // SAFETY: plain query.
        let _ = unsafe { QueryPerformanceFrequency(&mut f) };
        f.max(1) as u64
    });
    let mut c = 0i64;
    // SAFETY: plain query.
    let _ = unsafe { QueryPerformanceCounter(&mut c) };
    (u128::from(c as u64) * 1_000_000 / u128::from(freq)) as u64
}

/// Command buffers done since the last present (`VICTORY_FRAME_BUDGET=1`):
/// number, submission, committed (`qpc_us`), GPU start and end (host
/// nanoseconds, Metal's clock).
type CommandBufferTime = (u64, u64, u64, u64, u64);
static COMMAND_BUFFER_TIMES: Mutex<Vec<CommandBufferTime>> = Mutex::new(Vec::new());

/// The least of (seen done on the counter - GPU end on Metal's clock), in
/// nanoseconds: Metal's clock to the counter's, give or take how late the
/// earliest completion was seen.
static CLOCK_OFFSET_NS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(i64::MAX);

fn note_command_buffer(meta: &Meta, start: u64, end: u64) {
    if !budget() || start == 0 || end < start {
        return;
    }
    let seen = qpc_us();
    let committed = seen.saturating_sub(meta.committed_at.elapsed().as_micros() as u64);
    CLOCK_OFFSET_NS.fetch_min(seen as i64 * 1000 - end as i64, Ordering::Relaxed);
    let mut times = COMMAND_BUFFER_TIMES
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if times.len() < 4096 {
        times.push((meta.seq, meta.submission, committed, start, end));
    }
}

/// Prints the command buffers done since the last call
/// (`VICTORY_FRAME_BUDGET=1`): `seq/submission committed>start-end`, in ms
/// on the counter from the line's base.
pub(crate) fn log_command_buffers() {
    if !budget() {
        return;
    }
    let times = std::mem::take(
        &mut *COMMAND_BUFFER_TIMES
            .lock()
            .unwrap_or_else(|e| e.into_inner()),
    );
    let Some(first) = times.iter().map(|t| t.2).min() else {
        return;
    };
    let offset = CLOCK_OFFSET_NS.load(Ordering::Relaxed);
    let on_counter = |ns: u64| (ns as i64 + offset) as f64 / 1e6;
    let base = first as f64 / 1e3;
    let items: Vec<String> = times
        .iter()
        .map(|&(seq, sub, committed, start, end)| {
            format!(
                "{seq}/{sub} {:.1}>{:.1}-{:.1}",
                committed as f64 / 1e3 - base,
                on_counter(start) - base,
                on_counter(end) - base
            )
        })
        .collect();
    eprintln!(
        "victory-d3d12 command buffers (VICTORY_FRAME_BUDGET=1), ms from QPC {base:.3} ms, number/submission \
         committed>GPU start-end: {}",
        items.join(", ")
    );
}

/// The end of the GPU's busy time so far, in host nanoseconds.
static GPU_UNTIL: AtomicU64 = AtomicU64::new(0);

/// Adds a command buffer's GPU time to the busy time; the part of it no
/// command buffer before covered (its own time, as they run one after the
/// other), in nanoseconds.
fn gpu_time(start: u64, end: u64) -> u64 {
    if start == 0 || end <= start {
        return 0;
    }
    add(S::GpuSumNs, end - start);
    let until = GPU_UNTIL.fetch_max(end, Ordering::Relaxed);
    let from = start.max(until);
    let own = end.saturating_sub(from);
    add(S::GpuBusyNs, own);
    own
}

/// Recorded Metal work's GPU time under one label, since its last line.
#[derive(Default)]
struct MetalTime {
    runs: u64,
    ns: u64,
    most: u64,
    /// Since when (`None` before the first run).
    since: Option<Instant>,
}

/// Recorded Metal work's GPU time, by label.
static METAL_TIMES: Mutex<BTreeMap<Arc<str>, MetalTime>> = Mutex::new(BTreeMap::new());

/// Every how many runs of recorded Metal work of one label a line gives
/// its GPU time (`VICTORY_D3D12_METAL_WORK_EVERY`, 300 by default; 0 for
/// none).
fn metal_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_D3D12_METAL_WORK_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(300)
    })
}

/// Adds a run of recorded Metal work labelled `label` that took `ns` of the
/// GPU's own time (its command buffer's part no command buffer before it
/// covered: from where the work before it ended); the first run, then
/// every [`metal_every`] runs, a line with the average and the most, and a
/// line for any run of 100 ms or more.
fn metal_timed(label: &Arc<str>, ns: u64) {
    let every = metal_every();
    if every == 0 {
        return;
    }
    let mut t = METAL_TIMES.lock().unwrap_or_else(|e| e.into_inner());
    let e = t.entry(label.clone()).or_default();
    let first = e.since.is_none();
    let since = *e.since.get_or_insert_with(Instant::now);
    e.runs += 1;
    e.ns += ns;
    e.most = e.most.max(ns);
    // A slow run is said at once, not only in the next summary.
    if !first && ns >= 100_000_000 {
        let line = format!(
            "victory-d3d12: recorded Metal work {label}: a run took {:.1} ms of GPU time",
            ns as f64 / 1e6
        );
        tracing::warn!("{line}");
        eprintln!("{line}");
    }
    if !first && e.runs < every {
        return;
    }
    let (n, sum, most) = (e.runs, e.ns, e.most);
    let secs = since.elapsed().as_secs_f64();
    *e = MetalTime {
        since: Some(Instant::now()),
        ..MetalTime::default()
    };
    drop(t);
    let line = if first {
        format!(
            "victory-d3d12: recorded Metal work {label}: first run, GPU {:.2} ms \
             (a line every {every} runs, VICTORY_D3D12_METAL_WORK_EVERY)",
            ns as f64 / 1e6
        )
    } else {
        format!(
            "victory-d3d12: recorded Metal work {label}: {n} runs in {secs:.1} s, GPU {:.2} ms each, \
             at most {:.2} ms",
            sum as f64 / 1e6 / n as f64,
            most as f64 / 1e6
        )
    };
    tracing::info!("{line}");
    eprintln!("{line}");
}

/// GPU time by what ran ([`profile`]): (command buffers, nanoseconds).
static PROFILE: Mutex<BTreeMap<String, (u64, u64)>> = Mutex::new(BTreeMap::new());

fn profiled(what: &str, ns: u64) {
    let mut p = PROFILE.lock().unwrap_or_else(|e| e.into_inner());
    let e = p.entry(what.to_owned()).or_default();
    e.0 += 1;
    e.1 += ns;
}

/// Lists the work that took the most GPU time since the last list, per
/// frame over `frames` frames, and starts again.
fn report_profile(frames: f64) {
    let taken = std::mem::take(&mut *PROFILE.lock().unwrap_or_else(|e| e.into_inner()));
    if taken.is_empty() {
        return;
    }
    let total: u64 = taken.values().map(|v| v.1).sum();
    let mut v: Vec<(String, (u64, u64))> = taken.into_iter().collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.1.1));
    let mut text = format!(
        "victory-d3d12: GPU time by work, ms per frame over {frames:.0} frames ({:.1} ms in all):",
        total as f64 / 1e6 / frames
    );
    for (what, (n, ns)) in v.iter().take(40) {
        text += &format!(
            "\n  {:8.2} ms {:7.1}x {:8.1} us each  {what}",
            *ns as f64 / 1e6 / frames,
            *n as f64 / frames,
            *ns as f64 / 1e3 / (*n).max(1) as f64
        );
    }
    tracing::info!("{text}");
    eprintln!("{text}");
}

/// What the line once a second counts.
#[derive(Clone, Copy)]
pub(crate) enum S {
    Submissions,
    Lists,
    CommandBuffers,
    RenderEncoders,
    ComputeEncoders,
    BlitEncoders,
    Draws,
    Dispatches,
    Copies,
    MetalWork,
    IndirectGpu,
    IndirectCounted,
    GeometryGroups,
    IndirectCpu,
    DrainsCounted,
    DrainCountedUs,
    DrainsGeometry,
    DrainGeometryUs,
    DrainsIndirect,
    DrainIndirectUs,
    DrainsClear,
    DrainClearUs,
    EncodeUs,
    WaitUs,
    DrawCompiles,
    DrawCompileUs,
    Pipelines,
    PipelineUs,
    /// Of `PipelineUs`: conversions (made or read from the cache), Metal
    /// libraries and functions, and Metal pipeline states (a compute
    /// pipeline's function included).
    ConvertUs,
    FunctionUs,
    PsoUs,
    CacheHits,
    CacheMisses,
    GpuBusyNs,
    GpuSumNs,
    Presents,
    PresentUs,
    /// Of `PresentUs`: asking the layer for a drawable, and waiting for the
    /// encoder lock.
    PresentDrawableUs,
    PresentLockUs,
    /// Presents paced from GPU completion (`VICTORY_PRESENT_PACING=gpu`),
    /// and the least times their drawables were asked to wait.
    PacedPresents,
    PacedUs,
    Barriers,
    BlitsKept,
    FenceWaits,
    Joins,
    BlitAfterBlit,
    BlitAfterOther,
    BlitAfterNone,
    ComputeAfterBlit,
    ComputeAfterRender,
    ComputeAfterNone,
    HeapPatches,
    HeapPatchUs,
    /// Holds (`VictoryExecuteHeld`), the command buffers they held, the
    /// microseconds from a hold's start to its release, encodings that
    /// waited for a release, and holds the watchdog released.
    Holds,
    HeldBuffers,
    HeldUs,
    HoldWaits,
    HoldsTimedOut,
    /// With a second lane (`lanes`): submissions encoded into it, signals of
    /// fences' events encoded, queue waits for them on the GPU, markers set
    /// behind a lane's work, and waits encoded for an event (the queue
    /// waits' and the markers').
    LaneSubmissions,
    LaneSignals,
    LaneFenceWaits,
    LaneMarkers,
    LaneWaits,
    Errors,
}

const COUNTS: usize = S::Errors as usize + 1;
static STATS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Why a memory barrier stands between two dispatches of one compute
/// encoder (`exec::dispatch`), the first that holds.
#[derive(Clone, Copy)]
pub(crate) enum Cause {
    /// A kernel of ours wrote before it.
    Ours,
    /// A resource barrier of the list.
    Barrier,
    /// A UAV clear, kept apart from the work around it.
    Clear,
    /// An indirect dispatch, for its records: always with
    /// `VICTORY_D3D12_INDIRECT_ENCODERS=0`, unless
    /// `VICTORY_D3D12_INDIRECT_SCOPE=1`.
    Indirect,
    /// The list's start.
    List,
    /// Every dispatch goes behind one (`VICTORY_D3D12_DISPATCH_BARRIERS`
    /// other than `d3d12`).
    Every,
}

const CAUSES: usize = Cause::Every as usize + 1;
/// Memory barriers between dispatches by [`Cause`], since the last line.
static DISPATCH_BARRIERS: [AtomicU64; CAUSES] = [const { AtomicU64::new(0) }; CAUSES];
/// The same, never zeroed (`dispatch_barriers_by_cause`, for tests).
static DISPATCH_BARRIERS_EVER: [AtomicU64; CAUSES] = [const { AtomicU64::new(0) }; CAUSES];

/// Counts a memory barrier put between two dispatches of one encoder.
pub(crate) fn dispatch_barrier(cause: Cause) {
    DISPATCH_BARRIERS[cause as usize].fetch_add(1, Ordering::Relaxed);
    DISPATCH_BARRIERS_EVER[cause as usize].fetch_add(1, Ordering::Relaxed);
}

/// The memory barriers between dispatches so far, by [`Cause`] in its
/// order.
pub(crate) fn dispatch_barriers_ever() -> [u64; CAUSES] {
    std::array::from_fn(|i| DISPATCH_BARRIERS_EVER[i].load(Ordering::Relaxed))
}

pub(crate) fn add(s: S, n: u64) {
    STATS[s as usize].fetch_add(n, Ordering::Relaxed);
}

/// Adds the microseconds since `started` to `s`.
pub(crate) fn add_since(s: S, started: Instant) {
    add(s, started.elapsed().as_micros() as u64);
}

/// Notes a pipeline made since `started`. With
/// `VICTORY_D3D12_PIPELINE_DELAY_MS` (for tests), its creation first takes
/// that much longer, as a long shader conversion would.
pub(crate) fn made_pipeline(started: Instant) {
    if let Some(ms) = std::env::var("VICTORY_D3D12_PIPELINE_DELAY_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&ms| ms > 0)
    {
        std::thread::sleep(Duration::from_millis(ms));
    }
    add(S::Pipelines, 1);
    add(S::PipelineUs, started.elapsed().as_micros() as u64);
    // The line also comes while pipelines are made and nothing is submitted
    // (loading, tests), once a second at most as ever.
    report();
}

/// Prints the line for the last second, if a second has passed.
pub(crate) fn report() {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let secs = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let Some(then) = *last else {
            *last = Some(now);
            return;
        };
        let secs = now.duration_since(then).as_secs_f64();
        if secs < 1.0 {
            return;
        }
        *last = Some(now);
        secs
    };
    let v: Vec<u64> = STATS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    let g = |s: S| v[s as usize];
    let presents = g(S::Presents);
    let (per, unit) = if presents > 0 {
        (presents as f64, "frame")
    } else {
        (secs, "second")
    };
    let n = |s: S| g(s) as f64 / per;
    let ms = |s: S, scale: f64| g(s) as f64 / scale / per;
    let drains = |c: S, us: S, what: &str| {
        (g(c) > 0).then(|| format!("{what} {:.1} ({:.1} ms)", n(c), ms(us, 1e3)))
    };
    let waits: Vec<String> = [
        drains(S::DrainsCounted, S::DrainCountedUs, "counted indirect"),
        drains(S::DrainsGeometry, S::DrainGeometryUs, "geometry indirect"),
        drains(S::DrainsIndirect, S::DrainIndirectUs, "indirect on the CPU"),
        drains(S::DrainsClear, S::DrainClearUs, "CPU UAV clears"),
        (g(S::WaitUs) > 0).then(|| format!("synchronous work {:.1} ms", ms(S::WaitUs, 1e3))),
        (g(S::PresentUs) > 0).then(|| {
            format!(
                "presents {:.1} ms (of them {:.1} asking for a drawable, {:.1} waiting for the encoder lock)",
                ms(S::PresentUs, 1e3),
                ms(S::PresentDrawableUs, 1e3),
                ms(S::PresentLockUs, 1e3)
            )
        }),
    ]
    .into_iter()
    .flatten()
    .collect();
    // Heaps written in GPU order (`patches`, `VICTORY_HEAP_PATCHES=1`).
    // Committed buffers made and taken again (`recycle`).
    let buffers = crate::recycle::report(per) + &crate::queues::report(per);
    let paced = if g(S::PacedPresents) > 0 {
        format!(
            "; presents paced from GPU completion {:.1}, at least {:.1} ms apart",
            n(S::PacedPresents),
            g(S::PacedUs) as f64 / 1e3 / g(S::PacedPresents) as f64
        )
    } else {
        String::new()
    };
    // The second lane (`lanes`, `VICTORY_ASYNC_QUEUE=1`).
    let buffers = if crate::lanes::active() {
        buffers
            + &format!(
                "; second Metal queue (VICTORY_ASYNC_QUEUE): {:.1} submissions, fence events signalled {:.1}, \
                 queue waits on the GPU {:.1}, lane markers {:.1}, event waits {:.1}{}",
                n(S::LaneSubmissions),
                n(S::LaneSignals),
                n(S::LaneFenceWaits),
                n(S::LaneMarkers),
                n(S::LaneWaits),
                crate::queues::lanes_report(per)
            )
    } else {
        buffers
    };
    let patched = if g(S::HeapPatches) > 0 {
        format!(
            "; heap slots written at submissions' heads {:.0} ({:.2} ms gathering them)",
            n(S::HeapPatches),
            ms(S::HeapPatchUs, 1e3)
        )
    } else {
        String::new()
    };
    // Holds (`VictoryExecuteHeld`).
    let held = if g(S::Holds) > 0 || g(S::HoldWaits) > 0 || g(S::HoldsTimedOut) > 0 {
        format!(
            "; holds {:.1} ({:.1} command buffers held, {:.2} ms held, {:.0} us a hold), encodings that waited \
             for a release {:.1}, holds the watchdog released {}",
            n(S::Holds),
            n(S::HeldBuffers),
            ms(S::HeldUs, 1e3),
            g(S::HeldUs) as f64 / g(S::Holds).max(1) as f64,
            n(S::HoldWaits),
            g(S::HoldsTimedOut),
        )
    } else {
        String::new()
    };
    let line = format!(
        "victory-d3d12: per {unit} ({presents} presents in {secs:.1} s): {:.1} submissions of {:.1} lists, \
         {:.1} command buffers (at most {} in flight), encoders {:.1} render {:.1} compute {:.1} blit; \
         {:.0} draws, {:.0} dispatches, {:.0} copies, {:.1} recorded Metal work; indirect {:.0} on the GPU ({:.1} calls counted there, {:.1} of geometry pipelines), {:.0} read on the CPU; \
         ms: in ExecuteCommandLists {:.1}, GPU busy {:.1} (command buffers end to end {:.1}); CPU waits \
         for the GPU: {}; pipelines made at a draw {:.1} ({:.1} ms), made {:.1} ({:.1} ms: conversions {:.1}, \
         Metal functions {:.1}, Metal pipeline states {:.1}), shaders converted \
         {:.1} and read from the cache {:.1}; {} failed{paced}{held}{patched}{buffers}",
        n(S::Submissions),
        n(S::Lists),
        n(S::CommandBuffers),
        IN_FLIGHT_MAX.swap(0, Ordering::Relaxed),
        n(S::RenderEncoders),
        n(S::ComputeEncoders),
        n(S::BlitEncoders),
        n(S::Draws),
        n(S::Dispatches),
        n(S::Copies),
        n(S::MetalWork),
        n(S::IndirectGpu),
        n(S::IndirectCounted),
        n(S::GeometryGroups),
        n(S::IndirectCpu),
        ms(S::EncodeUs, 1e3),
        ms(S::GpuBusyNs, 1e6),
        ms(S::GpuSumNs, 1e6),
        if waits.is_empty() {
            "none".to_string()
        } else {
            waits.join(", ")
        },
        n(S::DrawCompiles),
        ms(S::DrawCompileUs, 1e3),
        n(S::Pipelines),
        ms(S::PipelineUs, 1e3),
        ms(S::ConvertUs, 1e3),
        ms(S::FunctionUs, 1e3),
        ms(S::PsoUs, 1e3),
        n(S::CacheMisses),
        n(S::CacheHits),
        g(S::Errors),
    );
    if profile() {
        static SINCE: Mutex<(f64, u64)> = Mutex::new((0.0, 0));
        let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
        since.0 += secs;
        since.1 += presents;
        if since.0 >= 5.0 {
            let frames = if since.1 > 0 { since.1 as f64 } else { since.0 };
            *since = (0.0, 0);
            drop(since);
            report_profile(frames);
        }
    }
    tracing::info!("{line}");
    eprintln!("{line}");
    for line in [
        prof::report(per, unit),
        repeat::report(per, unit, presents > 0),
    ]
    .into_iter()
    .flatten()
    {
        tracing::info!("{line}");
        eprintln!("{line}");
    }
    let encoders = g(S::RenderEncoders) + g(S::ComputeEncoders) + g(S::BlitEncoders);
    let line = timeline::line(unit, per, secs, g(S::GpuBusyNs), encoders);
    tracing::info!("{line}");
    eprintln!("{line}");
    let causes: [f64; CAUSES] =
        std::array::from_fn(|i| DISPATCH_BARRIERS[i].swap(0, Ordering::Relaxed) as f64 / per);
    let line = format!(
        "victory-d3d12: encoders per {unit} ordered {:?}: {:.1} resource barriers ({:.1} with a blit encoder kept open \
         across them), {:.1} fence waits ({:.2} an encoder), {:.1} joins; blit encoders opened after a blit encoder {:.1}, after compute or render work {:.1}, after none \
         open {:.1}; compute encoders after a blit encoder {:.1}, after a render pass {:.1}, after none open {:.1}; \
         memory barriers between dispatches of one encoder {:.1} (VICTORY_D3D12_INDIRECT_SCOPE {}): behind a kernel \
         of ours {:.1}, a resource barrier {:.1}, a UAV clear {:.1}, an indirect dispatch's own {:.1}, a list's start \
         {:.1}, every dispatch {:.1}",
        order::mode(),
        n(S::Barriers),
        n(S::BlitsKept),
        n(S::FenceWaits),
        g(S::FenceWaits) as f64 / encoders.max(1) as f64,
        n(S::Joins),
        n(S::BlitAfterBlit),
        n(S::BlitAfterOther),
        n(S::BlitAfterNone),
        n(S::ComputeAfterBlit),
        n(S::ComputeAfterRender),
        n(S::ComputeAfterNone),
        causes.iter().sum::<f64>(),
        if crate::indirect_scope() { "on" } else { "off" },
        causes[Cause::Ours as usize],
        causes[Cause::Barrier as usize],
        causes[Cause::Clear as usize],
        causes[Cause::Indirect as usize],
        causes[Cause::List as usize],
        causes[Cause::Every as usize],
    );
    tracing::info!("{line}");
    eprintln!("{line}");
}

/// Submissions (`ExecuteCommandLists`) so far, which number them.
static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
/// Command buffers committed so far, which number them.
static COMMAND_BUFFERS: AtomicU64 = AtomicU64::new(0);
/// The number of the last command buffer the GPU finished (they finish in
/// the order they were committed, on our one queue).
static DONE_SEQ: AtomicU64 = AtomicU64::new(0);

/// The number of the last command buffer committed.
pub(crate) fn committed_seq() -> u64 {
    COMMAND_BUFFERS.load(Ordering::Acquire)
}

/// The number of the last command buffer the GPU finished: every one
/// committed up to it is done.
pub(crate) fn done_seq() -> u64 {
    DONE_SEQ.load(Ordering::Acquire)
}
/// Command buffers the submission being encoded committed so far.
static ENCODING_COMMITTED: AtomicU64 = AtomicU64::new(0);

/// Microseconds since the first call.
fn since_start_us() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

/// When the last command buffer was committed ([`since_start_us`]; 0: none
/// yet).
static LAST_COMMIT_US: AtomicU64 = AtomicU64::new(0);
/// When the completion thread last saw a command buffer done
/// ([`since_start_us`]).
static LAST_DONE_US: AtomicU64 = AtomicU64::new(0);

/// What is in flight at one moment, for the lines about slow tile mappings
/// (`tiles::reserved::trace`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Flight {
    /// Command buffers committed and not yet seen done.
    pub in_flight: u64,
    /// The numbers of the last one committed and the last one done.
    pub committed: u64,
    pub done: u64,
    /// Since the last one was committed (`None`: none was).
    pub since_commit: Option<Duration>,
}

impl std::fmt::Display for Flight {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} command buffers in flight (the last committed #{}, the last done #{}), the last commit ",
            self.in_flight, self.committed, self.done
        )?;
        match self.since_commit {
            Some(d) => write!(f, "{:.1} ms before", d.as_secs_f64() * 1e3),
            None => write!(f, "none"),
        }
    }
}

/// What is in flight now.
pub(crate) fn flight() -> Flight {
    let last = LAST_COMMIT_US.load(Ordering::Relaxed);
    Flight {
        in_flight: (0..crate::lanes::count())
            .map(|l| pending_of(l).in_flight)
            .sum(),
        committed: committed_seq(),
        done: done_seq(),
        since_commit: (last != 0)
            .then(|| Duration::from_micros(since_start_us().saturating_sub(last))),
    }
}

/// The command buffers in flight now as the stall report gives them: the
/// one the completion thread waits for and up to `most` behind it.
pub(crate) fn flight_lines(most: usize) -> String {
    let Some(gpu) = gpu() else {
        return String::new();
    };
    let p = pending();
    let mut text = format!("{} command buffers", p.in_flight);
    if let Some(c) = current().as_ref() {
        text += &format!(
            "
    the completion thread waits {:.1} s for {}",
            c.since.elapsed().as_secs_f64(),
            describe(gpu, c.cmdbuf, &c.meta)
        );
    }
    let mut left = 0;
    for (i, item) in p.items.iter().enumerate() {
        if i >= most {
            left += 1;
            continue;
        }
        text += "
    ";
        text += &match item {
            Item::Done(d) => describe(gpu, d.cmdbuf, &d.meta),
            Item::Reach(r) => format!(
                "signal of fence {:#x} to {} (queue {:#x}, {:.1} s ago)",
                r.fence.as_raw() as usize,
                r.value,
                r.queue,
                r.at.elapsed().as_secs_f64()
            ),
        };
    }
    if left > 0 {
        text += &format!(
            "
    and {left} more"
        );
    }
    text
}

/// What the holder of the encoder lock does (cheap to set often).
#[derive(Clone, Copy)]
#[repr(u8)]
pub(crate) enum Phase {
    Encoding,
    CommandBuffer,
    Committing,
    Draining,
    PipelineVariant,
    NextDrawable,
    PresentWait,
    /// Waiting for a hold's release (`VictoryRelease`) before work that
    /// needs the GPU done with what is held ([`wait_for_release`]).
    HoldWait,
}

static PHASE: AtomicU8 = AtomicU8::new(0);

pub(crate) fn phase(p: Phase) {
    PHASE.store(p as u8, Ordering::Relaxed);
}

fn phase_name() -> &'static str {
    match PHASE.load(Ordering::Relaxed) {
        0 => "encoding",
        1 => "asking the queue for a command buffer",
        2 => "committing a command buffer",
        3 => "waiting for the GPU to finish all it was given (a drain)",
        4 => "making a pipeline for a draw's vertex strides",
        5 => "asking the layer for a drawable",
        6 => "waiting for its present to finish",
        _ => {
            "waiting for a hold's release (VictoryRelease) before work that needs the GPU done with what is held"
        }
    }
}

/// Who holds the encoder lock, since when, doing what.
struct Encoding {
    what: String,
    thread: u32,
    since: Instant,
}

static ENCODING: Mutex<Option<Encoding>> = Mutex::new(None);

fn encoding() -> MutexGuard<'static, Option<Encoding>> {
    ENCODING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Notes, for the stall report, what the encoder lock is held for until
/// dropped (taken right after the lock).
pub(crate) struct Holding;

impl Holding {
    pub(crate) fn begin(what: String) -> Holding {
        ENCODING_COMMITTED.store(0, Ordering::Relaxed);
        phase(Phase::Encoding);
        *encoding() = Some(Encoding {
            what,
            // SAFETY: a plain query.
            thread: unsafe { windows::Win32::System::Threading::GetCurrentThreadId() },
            since: Instant::now(),
        });
        Holding
    }
}

impl Drop for Holding {
    fn drop(&mut self) {
        *encoding() = None;
    }
}

/// A fence waited for on the CPU (`SetEventOnCompletion`).
struct FenceWait {
    fence: ID3D12Fence,
    value: u64,
    blocking: bool,
    since: Instant,
}

// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for FenceWait {}

static FENCE_WAITS: Mutex<Vec<FenceWait>> = Mutex::new(Vec::new());

fn fence_waits() -> MutexGuard<'static, Vec<FenceWait>> {
    FENCE_WAITS.lock().unwrap_or_else(|e| e.into_inner())
}

fn completed(fence: &ID3D12Fence) -> u64 {
    // SAFETY: a plain query on a live fence.
    unsafe { fence.GetCompletedValue() }
}

fn asked(fence: &ID3D12Fence) -> u64 {
    fence
        .cast_object_ref::<Fence>()
        .map_or(0, |f| f.asked.load(Ordering::Relaxed))
}

/// Notes that the CPU waits for `value` of `fence` (with no event: blocked
/// in the call). Never with the fence's own lock held.
pub(crate) fn waiting(fence: ID3D12Fence, value: u64, blocking: bool) {
    watch();
    let mut w = fence_waits();
    if w.len() >= 256 {
        w.retain(|x| completed(&x.fence) < x.value);
        if w.len() >= 256 {
            w.remove(0);
        }
    }
    w.push(FenceWait {
        fence,
        value,
        blocking,
        since: Instant::now(),
    });
}

/// A queue's `Wait`, which the GPU does not wait for (the queues' work runs
/// in the order it was submitted), kept for the stall report.
struct QueueWait {
    queue: usize,
    fence: ID3D12Fence,
    value: u64,
    at: Instant,
}

// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for QueueWait {}

static QUEUE_WAITS: Mutex<VecDeque<QueueWait>> = Mutex::new(VecDeque::new());

/// Notes `queue`'s (its address) `Wait` for `value` of `fence`.
pub(crate) fn queue_wait(queue: usize, fence: &ID3D12Fence, value: u64) {
    let mut w = QUEUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    if w.len() >= 16 {
        w.pop_front();
    }
    w.push_back(QueueWait {
        queue,
        fence: fence.clone(),
        value,
        at: Instant::now(),
    });
}

/// Seconds of a stall before it is reported (`VICTORY_D3D12_STALL_SECS`, 5
/// by default, 0: never), read each time so tests can change it.
fn stall_secs() -> u64 {
    std::env::var("VICTORY_D3D12_STALL_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5)
}

/// The thread that reports stalls, started once: every second it looks for
/// the longest of a CPU wait for a fence, a signal not reached, the command
/// buffer the completion thread waits for, and the encoder lock held; one
/// longer than [`stall_secs`] is reported, again at twice the time, and so
/// on until it ends.
pub(crate) fn watch() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("victory-d3d12 stall watch".into())
            .spawn(|| {
                let mut next: Option<u64> = None;
                loop {
                    std::thread::sleep(Duration::from_secs(1));
                    let limit = stall_secs();
                    if limit == 0 {
                        continue;
                    }
                    match longest_stall() {
                        Some((secs, why)) if secs >= limit => {
                            let due = next.unwrap_or(limit);
                            if secs >= due {
                                report_stall(&why, secs);
                                next = Some(secs.max(due) * 2);
                            }
                        }
                        _ => next = None,
                    }
                }
            });
    });
}

/// The longest stall now, in whole seconds, and what it is.
fn longest_stall() -> Option<(u64, String)> {
    let mut longest: Option<(u64, String)> = None;
    let mut consider = |secs: u64, why: &dyn Fn() -> String| {
        if longest.as_ref().is_none_or(|l| secs > l.0) {
            longest = Some((secs, why()));
        }
    };
    {
        let mut w = fence_waits();
        w.retain(|x| completed(&x.fence) < x.value);
        for x in w.iter() {
            consider(x.since.elapsed().as_secs(), &|| {
                format!(
                    "the CPU waited for fence {:#x} to reach {} (completed {})",
                    x.fence.as_raw() as usize,
                    x.value,
                    completed(&x.fence)
                )
            });
        }
    }
    {
        let p = pending();
        let first = p.items.iter().find_map(|i| match i {
            Item::Reach(r) => Some(r),
            Item::Done(_) => None,
        });
        if let Some(r) = first {
            consider(r.at.elapsed().as_secs(), &|| {
                format!(
                    "queue {:#x}'s signal of fence {:#x} to {} was not reached",
                    r.queue,
                    r.fence.as_raw() as usize,
                    r.value
                )
            });
        }
        if let Some(c) = current().as_ref() {
            consider(c.since.elapsed().as_secs(), &|| {
                format!("command buffer #{} was not done", c.meta.seq)
            });
        }
    }
    if let Some(e) = encoding().as_ref() {
        consider(e.since.elapsed().as_secs(), &|| {
            format!("{} held the encoder lock ({})", e.what, phase_name())
        });
    }
    longest
}

/// A command buffer as the stall report gives it.
fn describe(gpu: &Gpu, cmdbuf: Handle, m: &Meta) -> String {
    let whose = format!(
        "queue {:#x}, submission #{}{}",
        m.queue,
        m.submission,
        if m.last { ", its last" } else { "" }
    );
    if cmdbuf == 0 {
        return format!(
            "the memory of the submission ({whose}), given back after the command buffers before"
        );
    }
    let wm = gpu.wm;
    // SAFETY: winemetal queries on a command buffer that is retained while
    // it is pending or the completion thread's (the caller holds the lock
    // that keeps it so).
    let (status, start, end) = unsafe {
        (
            (wm.MTLCommandBuffer_status)(cmdbuf),
            (wm.MTLCommandBuffer_property)(cmdbuf, property::GPU_START_TIME),
            (wm.MTLCommandBuffer_property)(cmdbuf, property::GPU_END_TIME),
        )
    };
    // Metal gives the GPU times once a command buffer is done.
    let state = match status {
        CommandBufferStatus::NotEnqueued | CommandBufferStatus::Enqueued => {
            "not committed".to_string()
        }
        CommandBufferStatus::Committed => {
            "Committed: not yet given to the GPU (behind the work before it)".to_string()
        }
        CommandBufferStatus::Scheduled => {
            "Scheduled: given to the GPU, which runs it or waits inside it".to_string()
        }
        _ if start != 0 && end > start => format!(
            "{status:?}, ran {:.1} ms on the GPU",
            (end - start) as f64 / 1e6
        ),
        _ => format!("{status:?}"),
    };
    format!(
        "command buffer #{} ({whose}): {} pieces of work, committed {:.1} s ago, {state}",
        m.seq,
        m.work,
        m.committed_at.elapsed().as_secs_f64()
    )
}

/// Prints what every queue has pending: the submission being encoded (not
/// committed yet), the command buffer the completion thread waits for, the
/// command buffers and signals behind it in order, the CPU's fence waits and
/// the queues' last waits (none of which the GPU waits for: there are no
/// event waits in the command buffers, only the one `MTLFence` that orders
/// each encoder behind the one before, except in a tile mapping's command
/// buffer, which waits for the tiles event: the mappings in flight are
/// given with where that event is).
fn report_stall(why: &str, secs: u64) {
    let Some(gpu) = gpu() else { return };
    let mut text = format!("victory-d3d12: stalled {secs} s: {why}");
    match encoding().as_ref() {
        Some(e) => {
            text += &format!(
                "\n  encoding (not committed yet): {} on thread {:#x} for {:.1} s, {}, {} of its command buffers committed",
                e.what,
                e.thread,
                e.since.elapsed().as_secs_f64(),
                phase_name(),
                ENCODING_COMMITTED.load(Ordering::Relaxed)
            );
        }
        None => text += "\n  encoding: nothing (the encoder lock is free)",
    }
    {
        let p = pending();
        match current().as_ref() {
            Some(c) => {
                text += &format!(
                    "\n  the completion thread waits {:.1} s for {}",
                    c.since.elapsed().as_secs_f64(),
                    describe(gpu, c.cmdbuf, &c.meta)
                );
            }
            None => text += "\n  the completion thread waits for no command buffer",
        }
        text += &format!(
            "\n  behind it, in order ({} command buffers in flight in all):",
            p.in_flight
        );
        if p.items.is_empty() {
            text += " nothing";
        }
        for item in p.items.iter().take(48) {
            text += "\n    ";
            text += &match item {
                Item::Done(d) => describe(gpu, d.cmdbuf, &d.meta),
                Item::Reach(r) => format!(
                    "signal of fence {:#x} to {} (queue {:#x}, {:.1} s ago; completed {})",
                    r.fence.as_raw() as usize,
                    r.value,
                    r.queue,
                    r.at.elapsed().as_secs_f64(),
                    completed(&r.fence)
                ),
            };
        }
        if p.items.len() > 48 {
            text += &format!("\n    and {} more", p.items.len() - 48);
        }
    }
    {
        let w = fence_waits();
        let open: Vec<&FenceWait> = w.iter().filter(|x| completed(&x.fence) < x.value).collect();
        text += if open.is_empty() {
            "\n  CPU waits for fences: none"
        } else {
            "\n  CPU waits for fences:"
        };
        for x in open.iter().take(32) {
            let (done, asked) = (completed(&x.fence), asked(&x.fence));
            text += &format!(
                "\n    fence {:#x} for {} ({}) for {:.1} s: completed {done}, {}",
                x.fence.as_raw() as usize,
                x.value,
                if x.blocking {
                    "blocked in SetEventOnCompletion"
                } else {
                    "an event"
                },
                x.since.elapsed().as_secs_f64(),
                if asked >= x.value {
                    format!("signals asked up to {asked}")
                } else {
                    format!("no queue or CPU signal asked for it yet (up to {asked})")
                }
            );
        }
    }
    // With no lock of ours held (it looks at the tiles event).
    if tiles::on() {
        text += &tiles::reserved::trace::stall_lines();
    }
    {
        let w = QUEUE_WAITS.lock().unwrap_or_else(|e| e.into_inner());
        if !w.is_empty() {
            text += "\n  the queues' last waits (the GPU runs the queues' work in submission order, not behind these):";
        }
        for x in w.iter() {
            text += &format!(
                "\n    queue {:#x} for fence {:#x} to reach {}, {:.1} s ago (completed {})",
                x.queue,
                x.fence.as_raw() as usize,
                x.value,
                x.at.elapsed().as_secs_f64(),
                completed(&x.fence)
            );
        }
    }
    tracing::warn!("{text}");
    eprintln!("{text}");
}
