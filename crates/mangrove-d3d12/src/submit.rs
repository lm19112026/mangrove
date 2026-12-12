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
//! queue's one-at-a-time waits did; `MANGROVE_D3D12_ENCODER_ORDER=d3d12`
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
//! the encoder lock held for longer than `MANGROVE_D3D12_STALL_SECS` (5 by
//! default, 0 turns it off) prints what every queue has pending ([`watch`]).
//!
//! `MANGROVE_D3D12_SYNC=1` brings back the old way: every dispatch, pass and
//! copy in a command buffer of its own, waited for at once, and indirect
//! records read on the CPU, so a failure names its dispatch with the heap
//! entries it likely reached.
//!
//! Encoding and committing hold one lock ([`lock`]), so the fence's updates
//! reach Metal in the order its waits were encoded. A submission cut into
//! parts encoded on several threads (`parallel`) keeps that order by
//! committing each part's command buffers only after every part before it
//! has committed all of its own ([`Part`]).
//!
//! A hold (`MangroveExecuteHeld`, [`execute_held`]) keeps a submission's
//! command buffers, the signals after it and everything submitted after it
//! uncommitted, in order, until its release (`MangroveRelease`): the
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
use mangrove_metal::render::Chain;
use mangrove_metal::render::{self as rm, RenderPassInfo};
use mangrove_metal::{
    CmdBase, CmdFence, CmdFillBuffer, CommandBufferStatus, blit, compute, property,
};

/// Whether every piece of work runs in a command buffer of its own and is
/// waited for (`MANGROVE_D3D12_SYNC=1`).
pub(crate) fn sync() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MANGROVE_D3D12_SYNC").is_ok_and(|v| v == "1"))
}

/// Whether every dispatch, pass and copy goes in a command buffer of its
/// own (committed without waiting) whose GPU time is put down to what it
/// ran: the compute shader, the pass by its targets and first pipeline, or
/// the kind of copy (`MANGROVE_D3D12_PROFILE=1`). Every five seconds the
/// most expensive are listed with their GPU time and count per frame.
pub(crate) fn profile() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MANGROVE_D3D12_PROFILE").is_ok_and(|v| v == "1"))
}

/// Dispatches, draws and copies a command buffer takes before it is
/// committed (`MANGROVE_D3D12_COMMIT_EVERY`, 256 by default).
fn commit_every() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("MANGROVE_D3D12_COMMIT_EVERY")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(256)
    })
}

/// Pieces of work the first command buffer of a submission takes before it
/// is committed (`MANGROVE_D3D12_COMMIT_FIRST`, 32 by default), so the GPU
/// starts on it while the rest is encoded.
fn commit_first() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("MANGROVE_D3D12_COMMIT_FIRST")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n > 0)
            .unwrap_or(32)
            .min(commit_every())
    })
}

/// Whether two dispatches in one encoder are always kept apart by a memory
/// barrier, or only where the list had a resource barrier between them
/// (`MANGROVE_D3D12_DISPATCH_BARRIERS=d3d12`), as D3D12 orders them.
pub(crate) fn barrier_every_dispatch() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| {
        std::env::var("MANGROVE_D3D12_DISPATCH_BARRIERS").map_or(true, |v| v != "d3d12")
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
/// (`MANGROVE_D3D12_INDIRECT=cpu` reads every record on the CPU, after the
/// GPU finished what came before).
pub(crate) fn indirect_on_gpu() -> bool {
    static GPU: OnceLock<bool> = OnceLock::new();
    *GPU.get_or_init(|| {
        !sync() && std::env::var("MANGROVE_D3D12_INDIRECT").map_or(true, |v| v != "cpu")
    })
}

/// Whether an indirect dispatch starts an encoder of its own, so that the
/// fence orders it behind the dispatch that wrote its records, or follows
/// it in the same encoder behind a memory barrier
/// (`MANGROVE_D3D12_INDIRECT_ENCODERS=0`; every encoder costs the GPU time).
pub(crate) fn indirect_own_encoder() -> bool {
    static OWN: OnceLock<bool> = OnceLock::new();
    *OWN.get_or_init(|| {
        std::env::var("MANGROVE_D3D12_INDIRECT_ENCODERS").map_or(true, |v| v != "0")
    })
}

/// Whether every copy has a blit encoder of its own
/// (`MANGROVE_D3D12_COPY_ENCODERS=each`), rather than copies in a row
/// sharing one ([`Batch::copy`]).
fn copy_encoder_each() -> bool {
    static EACH: OnceLock<bool> = OnceLock::new();
    *EACH.get_or_init(|| std::env::var("MANGROVE_D3D12_COPY_ENCODERS").is_ok_and(|v| v == "each"))
}

/// Whether draws and dispatches leave out what their encoder already has
/// (`MANGROVE_D3D12_LEAN=1`, off by default): a pipeline, depth-stencil,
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
/// rather than one each (`MANGROVE_D3D12_LEAN=2`): they are kept in the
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
        std::env::var("MANGROVE_D3D12_LEAN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// Whether copies in a row share a blit encoder across resource barriers
/// that are not aliasing barriers (`MANGROVE_D3D12_COPY_ENCODERS=merge`,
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
            && std::env::var("MANGROVE_D3D12_COPY_ENCODERS")
                .is_ok_and(|v| v.split(',').any(|w| w == "merge"))
    })
}

/// `MANGROVE_D3D12_CLEARS_RUNS` (off by default; `check` counts only): a
/// copy that reads and writes none of the textures with a clear kept for
/// the next render pass leaves those clears kept, and may fly on a Metal 4
/// run (`MANGROVE_METAL4`) with them kept, rather than making them passes
/// of their own first.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClearsRuns {
    Off,
    Check,
    On,
}

pub(crate) fn clears_runs() -> ClearsRuns {
    static MODE: OnceLock<ClearsRuns> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("MANGROVE_D3D12_CLEARS_RUNS").as_deref() {
            Ok("check") => ClearsRuns::Check,
            Ok("0") | Ok("") | Err(_) => ClearsRuns::Off,
            Ok(_) => ClearsRuns::On,
        },
    )
}

/// `MANGROVE_D3D12_BLIT_CLOSE` (off by default; `check` counts only): a
/// merged blit encoder (`COPY_ENCODERS=merge`) kept across more than
/// `MANGROVE_D3D12_BLIT_KEEP_MAX` barriers (default 32) ends at the next
/// one, so the work after it, the present's fence among it, does not wait
/// on an encoder that spans the frame.
pub(crate) fn blit_close() -> (ClearsRuns, u32) {
    static MODE: OnceLock<(ClearsRuns, u32)> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("MANGROVE_D3D12_BLIT_CLOSE").as_deref() {
            Ok("check") => ClearsRuns::Check,
            Ok("0") | Ok("") | Err(_) => ClearsRuns::Off,
            Ok(_) => ClearsRuns::On,
        };
        let max = std::env::var("MANGROVE_D3D12_BLIT_KEEP_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(32);
        (mode, max)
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
            eprintln!("mangrove-d3d12: no MTLFence: work is waited for one piece at a time");
        }
        let line = format!(
            "mangrove-d3d12: submission {} (MANGROVE_D3D12_SYNC=1 waits for every piece of work), \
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
    /// `MANGROVE_D3D12_CLEARS_AHEAD`: clears of whole targets not yet
    /// encoded (`draw::clear`), in order; no encoder is open while there
    /// are any (but a kernel of ours, [`Batch::kernel_of_ours`]). The next
    /// render pass takes those of its attachments as their load action;
    /// whatever else comes first makes them passes of their own before it
    /// ([`Batch::settle_clears`]).
    pub pending_clears: Vec<(views::Target, draw::Clear)>,
    /// Barriers the open blit encoder has been kept across ([`blit_close`]).
    blit_kept_run: u32,
    /// Set by the dispatch about to take its encoder: the clears kept stay
    /// kept ([`clears_runs`]).
    pub(crate) clears_kept_ok: bool,
    /// A kernel of ours that reads and writes buffers only is being
    /// encoded (a geometry pipeline's groups): the compute encoder it opens
    /// leaves the kept clears kept, and is ended before anything else is
    /// encoded.
    pub kernel_of_ours: bool,
    /// The targets of the last render pass (and whether it only cleared
    /// them), and the kinds of encoder opened since (1 compute, 2 blit),
    /// for the count of passes that open on the same targets again
    /// ([`Batch::note_pass`]).
    last_pass: Option<(Vec<views::Target>, Option<views::Target>, bool)>,
    since_pass: u8,
    /// For the count of passes opened again that only the title's own
    /// direct dispatches broke with no barrier since the pass before opened
    /// (what `MANGROVE_D3D12_DISPATCHES_AHEAD` could encode before that
    /// pass): no barrier since the last pass opened; and the compute since
    /// it (0 none, 1 only such dispatches, 2 anything else). The same with
    /// only transitions of textures that pass has not attached between
    /// (`=2`).
    pass_clean: bool,
    /// Why the next encoder end is (`MANGROVE_G3_COUNT`, `actions::EndWhy`).
    pub(crate) end_why: Option<actions::EndWhy>,
    /// Why the last render pass ended, until the next pass opens.
    last_end_why: actions::EndWhy,
    run_ok: u8,
    pass_beside: bool,
    run_beside: u8,
    /// Textures the title discarded whole since the last compute or blit
    /// encoder or barrier: the next render pass that has one attached at
    /// its size need not load it (`draw::discards`).
    pub discarded: Vec<Handle>,
    /// Where its lists are being encoded (`actions`).
    pub cursor: actions::Cursor,
    /// `MANGROVE_D3D12_NAMED_BARRIERS=1`: what the open compute encoder's
    /// dispatches bound since its last memory barrier ([`Named`]).
    pub named: Named,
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
    /// The names of the open encoder and command buffer
    /// (`MANGROVE_ENCODER_LABELS=1`, [`labels`]).
    pub(crate) names: labels::Names,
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
    /// `MANGROVE_FAULT_TRACE` without `MANGROVE_ENCODER_LABELS`: the kinds
    /// of work the open encoder ran, its label ([`Batch::trace_open`]).
    pub trace_label: Vec<&'static str>,
    /// `MANGROVE_G2_COUNT` / `MANGROVE_COMPUTE_CONCURRENT`: what the open
    /// compute encoder's dispatches since its last memory barrier reached.
    pub g2: crate::g2::Tracker,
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
    /// Where the submission's lists are encoded on several threads
    /// (`parallel`): this part's place among them, and its command buffers
    /// held until the parts before it are committed.
    part: Option<Part>,
    /// The encoding's phase for the hang watch, and the encoder lock: the
    /// submission's own batch holds them; a part after the first does not.
    _holding: Option<Holding>,
    _lock: Option<MutexGuard<'static, ()>>,
    /// The record-time epoch it holds open until it is committed and sent
    /// (`epochs`, `MANGROVE_D3D12_RELEASE_EXACT=1`); none for a part (the
    /// submission's own batch lives until every part is committed).
    _epoch: epochs::Scope,
    /// The title queue type of the work being encoded (`queues`): its
    /// command buffers hold work of no other.
    pub tag: u8,
    /// The lane (`lanes`) whose Metal queue and fence chain it encodes into.
    pub lane: usize,
    /// D6 (`MANGROVE_METAL4`): the batch's Metal 4 run, begun at its first
    /// dispatch or copy while no render pass has been seen (`mtl4::Run`).
    mtl4: Option<mtl4::Run>,
    /// The Metal 4 run failed or was refused, or the batch began behind a
    /// queue's wait for a CPU-signalled fence not reached yet
    /// (`mtl4::hold_runs_for`): the batch's work stays on Metal 3 for good
    /// (`mtl4::failed`).
    mtl4_off: bool,
    /// The batch only waits on the GPU for a fence the CPU signals
    /// (`lanes::wait_cpu`): its command buffer's time is waiting, not work
    /// (`MANGROVE_GPU_WAIT_SPLIT=1`).
    pub(crate) cpu_wait: bool,
    /// A render pass has been opened in this batch: its compute and copy
    /// work stays on Metal 3 too (`mtl4`, D6's rest).
    saw_render: bool,
    /// The process-wide encoding scope it runs in
    /// (`mangrove_metal::encoding`): taken before anything else, left after
    /// its pool is popped and its locks let go, so the process ends with no
    /// submission half encoded (open-bugs H). Last, so dropped last.
    _encoding: mangrove_metal::encoding::Scope,
}

/// A part of a submission encoded beside the others (`parallel`).
pub(crate) struct Part {
    pub gate: Arc<parallel::Gate>,
    pub index: usize,
    /// The submission's last part: its last command buffer is the
    /// submission's (for the GPU timeline).
    pub last: bool,
    /// The parts before it are committed, so its command buffers go to
    /// Metal as they are made.
    turn: bool,
    /// Its command buffers made before then, in order.
    held: Vec<Done>,
    /// The Metal 4 runs' event values of the submission's parts
    /// (`mtl4::PartRuns`), and how many runs this part took.
    runs: Option<Arc<mtl4::PartRuns>>,
    taken: u64,
    /// The end was signalled ([`Part::end`]).
    ended: bool,
}

impl Drop for Part {
    fn drop(&mut self) {
        self.end();
    }
}

impl Part {
    /// The part's end: the Metal 4 queue signals it, behind its commits and
    /// before the part after it begins to commit, and the gate lets the next
    /// part commit. Once; [`Drop`] does it for a part that never got here
    /// (a panic), so a GPU wait for its end always gets its signal.
    pub(crate) fn end(&mut self) {
        if std::mem::replace(&mut self.ended, true) {
            return;
        }
        if let Some(runs) = &self.runs {
            runs.end_of(self.index);
        }
        self.gate.done(self.index);
    }

    pub(crate) fn set_runs(&mut self, runs: Option<Arc<mtl4::PartRuns>>) {
        self.runs = runs;
    }

    pub(crate) fn new(gate: Arc<parallel::Gate>, index: usize, last: bool) -> Part {
        Part {
            gate,
            index,
            last,
            turn: index == 0,
            held: Vec::new(),
            runs: None,
            taken: 0,
            ended: false,
        }
    }
}

impl Batch {
    /// The batch of one `ExecuteCommandLists` of `lists` lists on `queue`
    /// (its address, which names it in the stall report), on the first lane.
    pub(crate) fn new(gpu: &'static Gpu, queue: usize, lists: usize) -> Batch {
        Self::on_lane(gpu, queue, lists, 0)
    }

    /// As [`Batch::new`], into lane `lane`'s Metal queue (`lanes`).
    pub(crate) fn on_lane(gpu: &'static Gpu, queue: usize, lists: usize, lane: usize) -> Batch {
        // First of all: from here to its commit the submission may reach
        // objects that are let go meanwhile ([`epochs`]).
        let epoch = epochs::Scope::begin();
        // While the process ends, a new submission waits here for the end,
        // holding none of our locks.
        let encoding = mangrove_metal::encoding::enter();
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
            pending_clears: Vec::new(),
            blit_kept_run: 0,
            clears_kept_ok: false,
            kernel_of_ours: false,
            last_pass: None,
            since_pass: 0,
            pass_clean: false,
            end_why: None,
            last_end_why: actions::EndWhy::Other,
            run_ok: 0,
            pass_beside: false,
            run_beside: 0,
            discarded: Vec::new(),
            cursor: actions::Cursor::default(),
            named: Named::default(),
            arena: draw::Arena::default(),
            keep: Vec::new(),
            work: 0,
            committed: 0,
            notes: Vec::new(),
            names: labels::Names::default(),
            what: None,
            helper_wrote: false,
            args: [None; 2],
            indirect_params: [None; 3],
            compute_bound: [None; 3],
            trace_label: Vec::new(),
            g2: Default::default(),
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
            part: None,
            _holding: Some(holding),
            _lock: Some(lock),
            _epoch: epoch,
            tag: 0,
            lane,
            mtl4: None,
            // Behind a queue's wait for a CPU-signalled fence not reached
            // yet, the batch's work stays on Metal 3 (`mtl4::hold_runs_for`).
            mtl4_off: mtl4::cpu_waits_pending(),
            cpu_wait: false,
            saw_render: false,
            _encoding: encoding,
        }
    }

    /// A part after the first of the submission `submission` on `queue`'s
    /// lane `lane`, with the submission's queue type `tag`, encoded on a
    /// thread of `parallel` while the caller of `ExecuteCommandLists` holds
    /// the encoder lock: its command buffers are committed in its turn, after
    /// those of the parts before it.
    pub(crate) fn part(
        gpu: &'static Gpu,
        (queue, submission, tag, lane): (usize, u64, u8, usize),
        part: Part,
    ) -> Batch {
        // The worker thread's own encoding scope, as `on_lane`'s is for the
        // caller's: nothing else enters one on these threads (`parallel`'s
        // worker runs bare), so the batch takes it here, before anything
        // else, and the field drops it last (open-bugs H).
        let encoding = mangrove_metal::encoding::enter();
        // SAFETY: as in `on_lane`, on this thread.
        let pool = unsafe { (gpu.wm.NSAutoreleasePool_alloc_init)() };
        Batch {
            gpu,
            pool,
            cmdbuf: 0,
            open: Open::None,
            pending_clears: Vec::new(),
            blit_kept_run: 0,
            clears_kept_ok: false,
            kernel_of_ours: false,
            last_pass: None,
            since_pass: 0,
            pass_clean: false,
            end_why: None,
            last_end_why: actions::EndWhy::Other,
            run_ok: 0,
            pass_beside: false,
            run_beside: 0,
            discarded: Vec::new(),
            cursor: actions::Cursor::default(),
            named: Named::default(),
            arena: draw::Arena::default(),
            keep: Vec::new(),
            work: 0,
            committed: 0,
            notes: Vec::new(),
            names: labels::Names::default(),
            what: None,
            helper_wrote: false,
            args: [None; 2],
            indirect_params: [None; 3],
            compute_bound: [None; 3],
            trace_label: Vec::new(),
            g2: Default::default(),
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
            part: Some(part),
            _holding: None,
            _lock: None,
            _epoch: epochs::Scope::none(),
            tag,
            lane,
            mtl4: None,
            // Behind a queue's wait for a CPU-signalled fence not reached
            // yet, the batch's work stays on Metal 3 (`mtl4::hold_runs_for`).
            mtl4_off: mtl4::cpu_waits_pending(),
            cpu_wait: false,
            saw_render: false,
            _encoding: encoding,
        }
    }

    /// What a part of this submission is encoded for ([`Batch::part`]): the
    /// queue, the submission's number, its queue type and its lane.
    pub(crate) fn part_of(&self) -> (usize, u64, u8, usize) {
        (self.queue, self.submission, self.tag, self.lane)
    }

    /// Makes this batch the first part of a submission encoded on several
    /// threads (`parallel`).
    pub(crate) fn begin_parts(
        &mut self,
        gate: Arc<parallel::Gate>,
        last: bool,
        runs: Option<Arc<mtl4::PartRuns>>,
    ) {
        let mut part = Part::new(gate, 0, last);
        part.runs = runs;
        self.part = Some(part);
    }

    /// Waits until the parts before this one are committed, then commits
    /// what it held: from then on its command buffers go to Metal as they
    /// are made. Before work that needs everything before it committed (a
    /// wait for the GPU, recorded Metal work).
    fn take_turn(&mut self) {
        let Some(part) = self.part.as_mut() else {
            return;
        };
        if part.turn {
            return;
        }
        {
            let _t = prof::time(prof::P::TurnWait);
            part.gate.wait_for(part.index);
        }
        part.turn = true;
        for done in std::mem::take(&mut part.held) {
            self.release(done);
        }
    }

    /// Ends this part: commits what is left in its turn and lets the next
    /// part commit.
    pub(crate) fn finish_part(&mut self) {
        if self.part.is_none() {
            return;
        }
        self.commit_as(true);
        self.take_turn();
        // Its drop signals the end of the part (`Part::end`).
        if let Some(mut part) = self.part.take() {
            part.end();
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

    /// `MANGROVE_FAULT_TRACE` without `MANGROVE_ENCODER_LABELS`: a new
    /// `encoder` of `kind` ("compute", "copies", "pass") gets that label, so
    /// a faulted encoder in the error line says what it is.
    pub(crate) fn trace_open(&mut self, encoder: Handle, kind: &'static str) {
        if !mangrove_metal::va_ledger::tracing() || labels::on() {
            return;
        }
        self.trace_label.clear();
        self.trace_label.push(kind);
        if let Some(m) = self.gpu.msc.filter(|_| encoder != 0 && !self.mtl4_is(encoder)) {
            m.label(encoder, kind);
        }
    }

    /// As [`Batch::trace_open`]: work of `kind` ("title", "helper ...")
    /// ran in the open `encoder`; its label lists each kind once.
    pub(crate) fn trace_work(&mut self, encoder: Handle, kind: &'static str) {
        if !mangrove_metal::va_ledger::tracing()
            || labels::on()
            || self.trace_label.contains(&kind)
        {
            return;
        }
        self.trace_label.push(kind);
        if let Some(m) = self.gpu.msc.filter(|_| encoder != 0 && !self.mtl4_is(encoder)) {
            m.label(encoder, &self.trace_label.join(": "));
        }
    }

    /// `MANGROVE_ENCODER_LABELS=1`: `name` ran in the open `encoder`: its
    /// label and its command buffer's list what they ran, under the title's
    /// open PIX event. Nothing is built or sent with the switch off.
    pub(crate) fn name_work(&mut self, encoder: Handle, name: impl FnOnce() -> String) {
        if !labels::on() {
            return;
        }
        let Some(m) = self.gpu.msc else {
            return;
        };
        let (on_encoder, on_buffer) = self.names.work(&name());
        if let Some(label) = on_encoder.filter(|_| encoder != 0 && !self.mtl4_is(encoder)) {
            m.label(encoder, &label);
        }
        if let Some(label) = on_buffer.filter(|_| self.cmdbuf != 0) {
            m.label(self.cmdbuf, &label);
        }
    }

    fn cmdbuf(&mut self) -> Handle {
        if self.cmdbuf == 0 {
            self.commit_run_first();
            let _t = prof::time(prof::P::CommandBuffer);
            let (wm, msc) = (self.gpu.wm, debug::msc(self.gpu));
            phase(Phase::CommandBuffer);
            // SAFETY: winemetal calls on our queue; the command buffer comes
            // back autoreleased and is retained until it is done.
            unsafe {
                let queue = crate::lanes::metal_queue(self.gpu, self.lane);
                let c = debug::status_msc(self.gpu)
                    .and_then(|m| m.command_buffer(queue))
                    .unwrap_or_else(|| (wm.MTLCommandQueue_commandBuffer)(queue));
                (wm.NSObject_retain)(c);
                self.cmdbuf = c;
                match self
                    .part
                    .as_ref()
                    .and_then(|p| p.runs.as_ref().map(|r| (r, p)))
                {
                    // In a part: the runs of its own and the end of the part
                    // before it (`mtl4::PartRuns`).
                    Some((runs, p)) => {
                        let _t = prof::time(prof::P::RunsWait);
                        runs.wait(self.gpu, c, p.index, p.taken)
                    }
                    None => {
                        let _t = prof::time(prof::P::RunsWait);
                        mtl4::wait_for_runs(self.gpu, queue, c)
                    }
                }
            }
            phase(Phase::Encoding);
            if let Some(m) = msc {
                m.label(self.cmdbuf, &format!("command buffer {}", debug::next()));
            }
            if labels::on() {
                self.names.begin_buffer(debug::next());
            }
            add_kept(S::CommandBuffers, 1);
        }
        self.cmdbuf
    }

    /// D6: a Metal 3 command buffer is begun after the batch's Metal 4 run
    /// took work: the run is committed first, in a commit of its own. A
    /// commit that holds both would commit the Metal 3 command buffer first,
    /// and the work in it that waits for the run's fence updates (a render
    /// pass reading what a dispatch wrote) would not be behind them. With
    /// an encoder open (a pass put off) the run was committed already.
    fn commit_run_first(&mut self) {
        if matches!(self.open, Open::None)
            && self.cmdbuf == 0
            && self.mtl4.as_ref().is_some_and(|run| run.has_work())
        {
            self.commit_as(false);
        }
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

    /// Whether this batch's compute and copy work can fly on a Metal 4 run
    /// (`mtl4`, D6): the switch is on, the converter has the Metal 4 call,
    /// no render pass has been seen and no run failed.
    pub(crate) fn mtl4_ok(&self) -> bool {
        mtl4::enabled()
            && !self.mtl4_off
            && !self.saw_render
            && self.gpu.msc.is_some_and(|m| m.has_mtl4())
    }

    /// Whether `encoder` is this batch's Metal 4 run's open encoder (D6):
    /// its commands go to the run, not to a winemetal encoder.
    pub(crate) fn mtl4_is(&self, encoder: Handle) -> bool {
        self.mtl4
            .as_ref()
            .is_some_and(|run| run.encoder() != 0 && run.encoder() == encoder)
    }

    /// Gives the run's open encoder a chain of `space`'s kind (D6).
    pub(crate) fn mtl4_encode(&mut self, gpu: &Gpu, space: u32, head: *const CmdBase) {
        if let Some(run) = self.mtl4.as_mut() {
            run.encode(gpu, space, head);
        }
    }

    /// The run's open encoder for this batch's next compute or blit encoder
    /// (D6), beginning a run or a commit segment as needed; the second is
    /// whether the encoder was begun now. None where the run cannot serve
    /// (the batch keeps its work on Metal 3, and [`Batch::mtl4_off`]).
    fn mtl4_encoder(&mut self) -> Option<(Handle, bool)> {
        let gpu = self.gpu;
        // The run's work comes after the Metal 3 work before it: that is
        // committed first, in a commit of its own (see
        // [`Batch::commit_run_first`]).
        if self.cmdbuf != 0 && self.mtl4.as_ref().is_none_or(|run| run.encoder() == 0) {
            self.commit();
        }
        if self.mtl4.is_none() {
            self.mtl4 = mtl4::Run::begin(gpu, crate::lanes::metal_queue(gpu, self.lane), self.lane);
            if self.mtl4.is_none() {
                self.mtl4_off = true;
            } else if let Some(p) = self.part.as_ref()
                && let (Some(runs), Some(run)) = (p.runs.as_ref(), self.mtl4.as_mut())
                && p.index > 0
            {
                // Behind the end of the part before it.
                run.start_after(runs.first(p.index));
            }
        }
        let (encoder, fresh) = self.mtl4.as_mut()?.encoder_for(gpu)?;
        if fresh {
            add(S::Mtl4Runs, 1);
        }
        Some((encoder, fresh))
    }

    /// Encodes a helper compute dispatch (heap translation, view patch,
    /// indirect count / geometry groups) into the open compute encoder. When
    /// [`Batch::batching_encoders`], commands append directly to
    /// [`Batch::compute_pending`] so `WAIT_FOR_FENCE`, helper dispatches, and
    /// `UPDATE_FENCE` share a single Wine-to-Metal `encodeCommands` call.
    ///
    /// `what` names the helper in the encoder's label: with
    /// `MANGROVE_ENCODER_LABELS=1` among the encoder's work, with
    /// `MANGROVE_FAULT_TRACE` on an encoder the helper opens (so a faulted
    /// encoder that ran no title work is named in the error).
    pub(crate) fn encode_compute_helper(
        &mut self,
        what: &'static str,
        encode: impl FnOnce(&mut cmds::Cmds, u32),
    ) {
        // Work of ours: not the title's dispatch a look ahead could move.
        (self.run_ok, self.run_beside) = (2, 2);
        let encoder = self.compute_for_dispatch();
        let before = self.dispatch_in_encoder();
        let _ = before;
        if labels::on() {
            self.name_work(encoder, || format!("helper {what}"));
        } else {
            self.trace_work(encoder, what);
        }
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
                unsafe {
                    if let Some(run) = self.mtl4.as_mut() {
                        if run.encoder() == encoder {
                            // D6: the helper's dispatch flies on the run.
                            run.encode(self.gpu, mtl4::space::COMPUTE, head);
                        } else {
                            (self.gpu.wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head);
                        }
                    } else {
                        (self.gpu.wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head);
                    }
                }
            }
            self.compute_scratch.clear();
        }
    }

    /// The open compute encoder, opened after what is open is ended, for a
    /// dispatch (`exec`), which keeps what the encoder was given in
    /// [`Batch::compute_bound`] and may keep its commands for it
    /// ([`batched`]).
    pub(crate) fn compute_for_dispatch(&mut self) -> Handle {
        let kept_ok = std::mem::take(&mut self.clears_kept_ok);
        if let Open::Compute { encoder, .. } = self.open {
            return encoder;
        }
        // D6 (`MANGROVE_METAL4`): while no render pass has been seen and no
        // clear is kept, the dispatches fly on the batch's Metal 4 run
        // instead of a Metal 3 compute encoder of their own.
        if self.mtl4_ok() && (kept_ok || self.pending_clears.is_empty()) {
            match self.mtl4_encoder() {
                Some((encoder, fresh)) => {
                    self.begin(encoder, Kind::Compute, false, &[]);
                    if fresh && let Some(m) = debug::msc(self.gpu) {
                        let label = format!("metal 4 run {}", debug::next());
                        m.label(encoder, &label);
                        self.notes.push(label);
                    }
                    self.open = Open::Compute {
                        encoder,
                        dispatches: 0,
                    };
                    self.compute_bound = [None; 3];
                    return encoder;
                }
                None => self.mtl4_off = true,
            }
        }
        if !kept_ok {
            self.settle_clears(actions::EndWhy::Compute);
        }
        add(
            match self.open {
                Open::Blit { .. } => S::ComputeAfterBlit,
                Open::Render(_) => S::ComputeAfterRender,
                _ => S::ComputeAfterNone,
            },
            1,
        );
        self.end_why = Some(actions::EndWhy::Compute);
        self.end();
        let _t = prof::time(prof::P::OpenCompute);
        let cmdbuf = self.cmdbuf();
        let wm = self.gpu.wm;
        let concurrent = concurrent_dispatches() || crate::g2::concurrent() == crate::g2::Mode::On;
        if concurrent && !concurrent_dispatches() {
            crate::g2::opened_concurrent();
        }
        // SAFETY: winemetal calls on our command buffer; the encoder is held
        // by the batch's pool until it is ended.
        let encoder = unsafe { (wm.MTLCommandBuffer_computeCommandEncoder)(cmdbuf, concurrent) };
        self.begin(encoder, Kind::Compute, false, &[]);
        if let Some(m) = debug::msc(self.gpu) {
            let label = format!("compute {}", debug::next());
            m.label(encoder, &label);
            self.notes.push(label);
        }
        if labels::on() {
            self.names.begin_encoder("compute", debug::next());
        }
        self.trace_open(encoder, "compute");
        add_kept(S::ComputeEncoders, 1);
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
        self.end_why.get_or_insert(actions::EndWhy::Target);
        self.end();
        // D6: from here on the batch's compute and copy work stays on
        // Metal 3 (`mtl4`, D6's rest).
        self.saw_render = true;
        let _t = prof::time(prof::P::OpenRender);
        let cmdbuf = self.cmdbuf();
        // SAFETY: winemetal calls on our command buffer; `info` outlives
        // the call; the encoder is held by the batch's pool until it ends.
        let encoder = unsafe { (self.gpu.wm.MTLCommandBuffer_renderCommandEncoder)(cmdbuf, info) };
        if encoder == 0 {
            return None;
        }
        // Behind everything before it: draws and clears of the same targets
        // are ordered without a barrier in D3D12. `order::exact`: the
        // textures it touches in a known state.
        let touches = touches(info);
        self.begin(encoder, Kind::Render, true, &touches);
        add_kept(S::RenderEncoders, 1);
        Some(encoder)
    }

    /// Opens a render pass of `info` whose encoder is put off until the
    /// pass ends or a draw needs it ([`Batch::pass_encoder`], `actions`):
    /// only where an encoder's commands are kept for it
    /// ([`Batch::batching_encoders`]), its fence waits first among them.
    pub(crate) fn render_later(&mut self, info: &RenderPassInfo) -> bool {
        self.end_why.get_or_insert(actions::EndWhy::Target);
        self.end();
        // D6: as [`Batch::render`], the batch stays on Metal 3.
        self.saw_render = true;
        self.commit_run_first();
        if !self.batching_encoders() {
            return false;
        }
        let touches = touches(info);
        self.begin(0, Kind::Render, true, &touches);
        add_kept(S::RenderEncoders, 1);
        true
    }

    /// The open pass's encoder, made now where it was put off
    /// ([`Batch::render_later`]): where the pass ends (`end`), with what
    /// nothing reads after it left unstored (`actions::ended`); else (a
    /// draw needs it at once) storing every attachment. 0 where Metal
    /// refused it or no pass is open.
    pub(crate) fn pass_encoder(&mut self, end: bool) -> Handle {
        let mut info = match &mut self.open {
            Open::Render(pass) if pass.encoder != 0 => return pass.encoder,
            Open::Render(pass) if end => match pass.info.take() {
                Some(info) => info,
                None => return 0,
            },
            // Kept for the count at its end.
            Open::Render(pass) => match pass.info.as_ref() {
                Some(info) => {
                    pass.early = true;
                    info.clone()
                }
                None => return 0,
            },
            _ => return 0,
        };
        if end && let Open::Render(pass) = &self.open {
            actions::ended(&self.cursor, pass, &mut info, actions::End::Now);
        }
        let cmdbuf = self.cmdbuf();
        let _t = prof::time(prof::P::OpenRender);
        // SAFETY: winemetal calls on our command buffer, on which no other
        // encoder is open (every other one ends the pass first); `info`
        // outlives the call; the encoder is held by the batch's pool until
        // it ends.
        let encoder =
            unsafe { (self.gpu.wm.MTLCommandBuffer_renderCommandEncoder)(cmdbuf, &mut *info) };
        if encoder == 0 {
            eprintln!("mangrove-d3d12: Metal refused a render pass");
        }
        if let Open::Render(pass) = &mut self.open {
            pass.encoder = encoder;
        }
        encoder
    }

    /// `DiscardResource` of a whole `texture` (its own Metal texture).
    pub(crate) fn discard(&mut self, texture: Handle) {
        add(S::Discards, 1);
        if let Open::Render(pass) = &self.open
            && pass
                .colors
                .iter()
                .chain(pass.depth.as_ref())
                .any(|t| textures::base_of(t.texture) == texture)
        {
            // What its open pass stores of it is not needed.
            add(S::DiscardsInPass, 1);
        }
        if !self.discarded.contains(&texture) {
            self.discarded.push(texture);
        }
    }

    /// Whether a copy of `reads` to `writes` may go on with the clears kept
    /// (`MANGROVE_D3D12_CLEARS_RUNS=1`): some are kept, and the copy names
    /// the Metal objects it touches, none of them a cleared texture. In
    /// `check` mode it only counts, and says no.
    fn clears_beside_copy(&mut self, reads: &order::Span, writes: &order::Span) -> bool {
        let mode = clears_runs();
        if mode == ClearsRuns::Off || self.pending_clears.is_empty() || self.kernel_of_ours {
            return false;
        }
        if reads.handle == 0 && writes.handle == 0 {
            return false;
        }
        let beside = self.pending_clears.iter().all(|(t, _)| {
            let base = textures::base_of(t.texture);
            [base, t.texture]
                .iter()
                .all(|h| *h != reads.handle && *h != writes.handle)
        });
        if beside {
            add_kept(S::ClearsKeptByCopy, 1);
        }
        beside && mode == ClearsRuns::On
    }

    /// Clears kept for the next render pass (`MANGROVE_D3D12_CLEARS_AHEAD`)
    /// are made passes of their own now: before anything that is not a
    /// render pass (compute, copies, recorded Metal work, the batch's end),
    /// which may read what they clear. A kernel of ours that reads and
    /// writes buffers only ([`Batch::kernel_of_ours`]) leaves them kept.
    pub(crate) fn settle_clears(&mut self, why: actions::EndWhy) {
        if !self.pending_clears.is_empty() && !self.kernel_of_ours {
            actions::clears_settled(why, self.pending_clears.len());
            draw::flush_clears(self);
        }
    }

    /// A render pass opened on `colors` and `depth` (only clearing them
    /// where `clear`): counts it where it is on exactly the targets of the
    /// pass before it, by what came between (a clear-only pass just before
    /// it, or compute or blit encoders), for the frame line.
    pub(crate) fn note_pass(
        &mut self,
        colors: &[views::Target],
        depth: Option<views::Target>,
        clear: bool,
    ) {
        let (run_ok, run_beside) = (self.run_ok, self.run_beside);
        self.note_pass_again(colors, depth, clear);
        if clear {
            (self.run_ok, self.run_beside) = (run_ok, run_beside);
        } else {
            (self.pass_clean, self.pass_beside) = (true, true);
            (self.run_ok, self.run_beside) = (0, 0);
        }
    }

    /// A dispatch of the title's (`direct`: not an indirect one): whether
    /// it keeps the compute since the last pass one a look ahead could
    /// encode before that pass ([`Batch::note_pass`]).
    pub(crate) fn note_title_dispatch(&mut self, direct: bool) {
        let ok = |run: u8, clean: bool| {
            if run != 2 && direct && clean && self.last_pass.is_some() {
                1
            } else {
                2
            }
        };
        self.run_ok = ok(self.run_ok, self.pass_clean);
        self.run_beside = ok(self.run_beside, self.pass_beside);
    }

    fn note_pass_again(
        &mut self,
        colors: &[views::Target],
        depth: Option<views::Target>,
        clear: bool,
    ) {
        if clear {
            add_kept(S::ClearPasses, 1);
        }
        let between = std::mem::take(&mut self.since_pass);
        let same = self
            .last_pass
            .as_ref()
            .is_some_and(|(c, d, _)| c.as_slice() == colors && *d == depth);
        let was_clear = self.last_pass.as_ref().is_some_and(|p| p.2);
        // Another pass whose targets are all among the last pass's.
        let subset = !same
            && !clear
            && !was_clear
            && !colors.is_empty()
            && self.last_pass.as_ref().is_some_and(|(c, d, _)| {
                colors.iter().all(|t| c.contains(t)) && (depth.is_none() || *d == depth)
            });
        match &mut self.last_pass {
            Some((c, d, cl)) => {
                c.clear();
                c.extend_from_slice(colors);
                (*d, *cl) = (depth, clear);
            }
            None => self.last_pass = Some((colors.to_vec(), depth, clear)),
        }
        if subset {
            actions::subset_next();
        }
        if !same || clear {
            return;
        }
        if was_clear {
            if between == 0 {
                add_kept(S::PassesAfterClear, 1);
            }
            return;
        }
        add_kept(S::PassesReopened, 1);
        actions::reopened(self.last_end_why);
        if between & 1 != 0 {
            add_kept(S::ReopenedAfterCompute, 1);
            if between == 1 && std::mem::take(&mut self.run_ok) == 1 {
                add(S::ReopenedHoistable, 1);
            }
            if between == 1 && std::mem::take(&mut self.run_beside) == 1 {
                add(S::ReopenedHoistableBeside, 1);
            }
        }
        if between & 2 != 0 {
            add_kept(S::ReopenedAfterBlit, 1);
        }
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
    /// one read or wrote (`MANGROVE_D3D12_COPY_ENCODERS=each` gives every copy
    /// its own). When [`Batch::batching_encoders`], consecutive copies in the
    /// same blit encoder are buffered in [`Batch::blit_pending`] and sent to
    /// Metal in one `encodeCommands` call.
    pub(crate) fn copy<C: mangrove_metal::render::Command + 'static>(
        &mut self,
        c: C,
        label: impl Fn() -> String,
        reads: order::Span,
        writes: order::Span,
    ) {
        let kept_beside = self.clears_beside_copy(&reads, &writes);
        if !kept_beside {
            self.settle_clears(actions::EndWhy::Copy);
        }
        let wm = self.gpu.wm;
        let each = copy_encoder_each() || sync() || profile();
        // `order::exact`: the textures it touches, whose pending waits the
        // open encoder must have waited for to take it.
        let touches = copy_touches(&[reads], &[writes]);
        let can_join = !each
            && matches!(&self.open, Open::Blit { reads: r, writes: w, .. }
            if !order::depends(&reads, &writes, r, w))
            && (touches.is_empty() || self.order().open_takes(&touches));
        // Behind copies since the last barrier that it depends on, which
        // may run beside the work after them (`order`).
        let (conflicts, noted) = if can_join {
            let conflicts = self.order().try_join_copy(reads, writes);
            (conflicts, !conflicts)
        } else {
            (self.order().copy_conflicts(&reads, &writes), false)
        };
        if noted {
            // The copy runs on the open blit encoder's commands (`order`).
            add(S::BlitsJoined, 1);
        }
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
                self.end_why = Some(actions::EndWhy::Barrier);
                self.full_barrier();
            } else {
                self.end_why = Some(actions::EndWhy::Copy);
                self.end();
            }
            let _t = prof::time(prof::P::OpenBlit);
            // D6 (`MANGROVE_METAL4`): the copy flies on the batch's Metal 4
            // run where one serves it; its encoder takes the blit commands.
            let encoder = if self.mtl4_ok() && (kept_beside || self.pending_clears.is_empty()) {
                match self.mtl4_encoder() {
                    Some((encoder, _fresh)) => encoder,
                    None => {
                        self.mtl4_off = true;
                        let cmdbuf = self.cmdbuf();
                        // SAFETY: a winemetal call on our command buffer; the
                        // encoder is held by the batch's pool until it ends.
                        unsafe { (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf) }
                    }
                }
            } else {
                let cmdbuf = self.cmdbuf();
                // SAFETY: a winemetal call on our command buffer; the
                // encoder is held by the batch's pool until it is ended.
                unsafe { (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf) }
            };
            self.begin(encoder, Kind::Blit, false, &touches);
            if !self.mtl4_is(encoder) {
                if let Some(m) = debug::msc(self.gpu) {
                    let label = format!("copies {}", debug::next());
                    m.label(encoder, &label);
                    self.notes.push(label);
                }
                if labels::on() {
                    self.names.begin_encoder("copies", debug::next());
                }
                self.trace_open(encoder, "copies");
                add_kept(S::BlitEncoders, 1);
            }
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
        self.name_work(encoder, || format!("copy {}", label()));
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
            self.end_why = Some(actions::EndWhy::Copy);
            self.end();
        }
    }

    /// Host work on Metal recorded into a list (`MangroveMetalRecord`): `run`
    /// encodes into a command buffer of its own, which has no encoder open,
    /// between the batch's (what came before is committed first, and what
    /// comes after goes in the next), with the fence every encoder of ours
    /// waits for and updates, which its encoders must wait for and update
    /// too. The command buffer's GPU time is kept under `label`
    /// ([`metal_timed`]).
    pub(crate) fn metal(&mut self, label: Option<&Arc<str>>, run: impl FnOnce(Handle, Handle)) {
        self.settle_clears(actions::EndWhy::External);
        // Behind everything before it (where encoders overlap, a join puts
        // it all behind the one fence).
        self.join();
        self.commit();
        self.take_turn();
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
    /// (`MANGROVE_D3D12_ENCODER_ORDER=d3d12`) the write waits for all of them,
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
                        events.encode_wait(cmdbuf, m.event, m.value)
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
        self.pass_clean = false;
        self.discarded.clear();
        let blit_stays = !aliasing && copy_encoders_merge();
        self.order_barrier(blit_stays);
    }

    /// A barrier (`transitions`: its transitions where every one is a
    /// texture's with a known state on a side, else none): see
    /// [`Batch::barrier`]; for the count of passes a look ahead past such
    /// transitions could keep, whether it leaves the last pass's targets
    /// alone.
    pub(crate) fn barrier_of(&mut self, aliasing: bool, transitions: &[order::Transition]) {
        let keep = self.pass_beside && self.beside_last_pass(transitions);
        self.barrier(aliasing);
        self.pass_beside = keep;
    }

    /// Whether `transitions` are all of textures the last pass did not have
    /// attached (none: no).
    fn beside_last_pass(&self, transitions: &[order::Transition]) -> bool {
        self.last_pass
            .as_ref()
            .is_some_and(|(c, d, _)| crate::exec::transitions_beside(transitions, c, d.as_ref()))
    }

    /// Transitions `order::exact` takes by their states (none between two
    /// states other work reaches): no barrier of everything; the open
    /// encoder ends only where work after them in it would have to wait for
    /// what it did not.
    pub(crate) fn transitions(&mut self, transitions: &[order::Transition]) {
        add(S::Barriers, 1);
        add(S::ExactBarriers, 1);
        self.pass_clean = false;
        self.discarded.clear();
        self.pass_beside &= self.beside_last_pass(transitions);
        if self.order().transitions(transitions) {
            add(S::ExactEnded, 1);
            self.end_why = Some(actions::EndWhy::Barrier);
            self.end();
        }
    }

    /// A barrier in the order of encoders; an open blit encoder stays open
    /// where `blit_stays` and nothing runs beside it.
    fn order_barrier(&mut self, blit_stays: bool) {
        let blit = matches!(self.open, Open::Blit { .. });
        let mut can_keep = !blit || blit_stays;
        if blit && blit_stays {
            self.blit_kept_run += 1;
            let (mode, max) = blit_close();
            if mode != ClearsRuns::Off && self.blit_kept_run > max {
                add_kept(S::BlitsClosed, 1);
                if mode == ClearsRuns::On {
                    can_keep = false;
                }
                self.blit_kept_run = 0;
            }
        } else if !blit {
            self.blit_kept_run = 0;
        }
        if self.order().barrier_if_kept(can_keep) {
            self.end_why = Some(actions::EndWhy::Barrier);
            self.end();
            self.order().barrier();
        } else if blit {
            add(S::BlitsKept, 1);
        }
    }

    /// A command list ends (`MANGROVE_D3D12_BLIT_CLOSE`): a merged blit
    /// encoder kept open to here does not go on into the next list, so the
    /// frame's last lists (the present's fence behind them) do not wait on
    /// an encoder that spans the frame. `check` counts only.
    pub(crate) fn list_end(&mut self) {
        let (mode, _) = blit_close();
        if mode == ClearsRuns::Off || !matches!(self.open, Open::Blit { .. }) {
            return;
        }
        add_kept(S::BlitsClosedAtList, 1);
        if mode == ClearsRuns::On {
            self.end();
        }
    }

    /// Ends the open encoder; what is encoded after it waits for everything
    /// encoded before (as across a resource barrier). For GPU work of ours
    /// that later work reads, or that must run behind all earlier work.
    pub(crate) fn full_barrier(&mut self) {
        self.end_why.get_or_insert(actions::EndWhy::Barrier);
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
        self.settle_clears(actions::EndWhy::External);
        self.end_why.get_or_insert(actions::EndWhy::External);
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
            unsafe {
                if let Some(run) = self.mtl4.as_mut() {
                    if run.encoder() == encoder {
                        // D6: the chain flies on the Metal 4 run.
                        run.encode(self.gpu, mtl4::space::COMPUTE, head);
                    } else {
                        (self.gpu.wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head);
                    }
                } else {
                    (self.gpu.wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head);
                }
            }
        }
        self.compute_pending.clear();
    }

    /// Gives the open blit encoder `encoder` the blit commands kept for it
    /// ([`batched`]).
    fn flush_blit(&mut self, encoder: Handle) {
        if let Some(head) = self.blit_pending.link() {
            // SAFETY: a winemetal call on the open encoder; the commands live
            // until it returns.
            unsafe {
                if let Some(run) = self.mtl4.as_mut() {
                    if run.encoder() == encoder {
                        // D6: the chain flies on the Metal 4 run.
                        run.encode(self.gpu, mtl4::space::BLIT, head);
                    } else {
                        (self.gpu.wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head);
                    }
                } else {
                    (self.gpu.wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head);
                }
            }
        }
        self.blit_pending.clear();
    }

    /// Encodes the fence waits a new `encoder` of `kind` starts with (with
    /// `all`, behind everything before it), and notes the fence it updates
    /// at its end (`order`). When [`Batch::batching_encoders`], the wait
    /// commands are buffered at the head of the encoder's pending command
    /// buffer so they ride in the first batched `encodeCommands` call rather
    /// than paying a dedicated Wine-to-Metal call per encoder.
    fn begin(&mut self, encoder: Handle, kind: Kind, all: bool, touches: &[Handle]) {
        let chain = self.chain();
        // A pass whose encoder is put off keeps its fence commands with its
        // draws (`render_later`).
        if encoder == 0 && !(self.batching_encoders() && matches!(kind, Kind::Render)) {
            return;
        }
        // Work that may write a discarded texture before its pass.
        if !matches!(kind, Kind::Render) {
            self.discarded.clear();
        }
        self.since_pass |= match kind {
            Kind::Compute => 1,
            Kind::Blit => 2,
            Kind::Render => 0,
        };
        let update = self
            .order()
            .open_into(self.gpu, chain, all, touches, &mut self.waits_scratch);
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
                if let Some(run) = self.mtl4.as_mut() {
                    if run.encoder() == encoder {
                        // D6: the wait flies on the Metal 4 run.
                        run.encode(
                            self.gpu,
                            match kind {
                                Kind::Blit => mtl4::space::BLIT,
                                _ => mtl4::space::COMPUTE,
                            },
                            head,
                        );
                    } else {
                        match kind {
                            Kind::Render => {
                                (wm.MTLRenderCommandEncoder_encodeCommands)(encoder, head)
                            }
                            Kind::Compute => {
                                (wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head)
                            }
                            Kind::Blit => (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head),
                        }
                    }
                } else {
                    match kind {
                        Kind::Render => (wm.MTLRenderCommandEncoder_encodeCommands)(encoder, head),
                        Kind::Compute => {
                            (wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head)
                        }
                        Kind::Blit => (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head),
                    }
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
        let why = self.end_why.take().unwrap_or(actions::EndWhy::Other);
        if matches!(self.open, Open::None) {
            self.helper_wrote = false;
            return false;
        }
        // One cause feeds the G3 counters (`why`) and the G2 ones (`g2_why`).
        let g2_why = match (why, &self.open) {
            (actions::EndWhy::Barrier, _) => crate::g2::Why::Barrier,
            (actions::EndWhy::Compute, Open::Compute { .. })
            | (actions::EndWhy::Copy, Open::Blit { .. })
            | (
                actions::EndWhy::Target | actions::EndWhy::Clear | actions::EndWhy::ClearOnly,
                Open::Render(_),
            ) => crate::g2::Why::Other,
            (
                actions::EndWhy::Compute
                | actions::EndWhy::Copy
                | actions::EndWhy::Target
                | actions::EndWhy::Clear
                | actions::EndWhy::ClearOnly,
                _,
            ) => crate::g2::Why::Switch,
            _ => crate::g2::Why::Other,
        };
        if matches!(self.open, Open::Render(_)) {
            actions::pass_ended(why);
            self.last_end_why = why;
        }
        let _t = prof::time(prof::P::EndEncoder);
        let wm = self.gpu.wm;
        // A pass's encoder put off is made now, knowing what comes after
        // its last draw (`actions`); else what it stored is counted.
        if let Open::Render(pass) = &mut self.open {
            if pass.encoder == 0 {
                self.pass_encoder(true);
            } else if let Some(mut info) = pass.info.take() {
                let end = if pass.early {
                    actions::End::Early
                } else {
                    actions::End::Counted
                };
                actions::ended(&self.cursor, pass, &mut info, end);
            }
        }
        // The fence orders what comes after the encoder (`order`).
        let f = std::mem::take(&mut self.update);
        self.helper_wrote = false;
        match std::mem::replace(&mut self.open, Open::None) {
            Open::None => return false,
            Open::Compute {
                encoder,
                dispatches,
            } => {
                crate::g2::ended(0, dispatches, g2_why);
                if f != 0 {
                    self.compute_pending.push(CmdFence {
                        base: CmdBase::new(compute::UPDATE_FENCE),
                        fence: f,
                    });
                }
                self.flush_compute(encoder);
                if !self.mtl4_is(encoder) {
                    // SAFETY: winemetal call on our open encoder.
                    unsafe { (wm.MTLCommandEncoder_endEncoding)(encoder) };
                }
                // D6: the run's encoder stays open for the next segment;
                // its command buffer ends at the commit.
            }
            Open::Blit { encoder, .. } => {
                crate::g2::ended(1, 0, g2_why);
                if f != 0 {
                    self.blit_pending.push(CmdFence {
                        base: CmdBase::new(blit::UPDATE_FENCE),
                        fence: f,
                    });
                }
                self.flush_blit(encoder);
                if !self.mtl4_is(encoder) {
                    // SAFETY: winemetal call on our open encoder.
                    unsafe { (wm.MTLCommandEncoder_endEncoding)(encoder) };
                }
            }
            Open::Render(pass) => {
                crate::g2::ended(2, 0, g2_why);
                if f != 0 {
                    self.render_pending.push(rm::FenceOp {
                        base: CmdBase::new(rm::cmd::UPDATE_FENCE),
                        fence: f,
                        stages: rm::stage::ALL,
                    });
                }
                if pass.encoder == 0 {
                    // Metal refused it: its draws go nowhere.
                    self.render_pending.clear();
                } else {
                    draw::flush(self.gpu, pass.encoder, &mut self.render_pending);
                    // SAFETY: winemetal call on our open encoder.
                    unsafe { (wm.MTLCommandEncoder_endEncoding)(pass.encoder) };
                }
                if profile() && self.what.is_none() {
                    self.what = Some(format!(
                        "pass {}, first {}",
                        pass.targets(),
                        pass.first.as_deref().unwrap_or("(no draw)")
                    ));
                }
                // The encoder is named by its targets and first pipeline
                // (as the profile keeps it) before it ends.
                if pass.encoder != 0 {
                    self.name_work(pass.encoder, || {
                        format!(
                            "{}, first {}",
                            pass.targets(),
                            pass.first.as_deref().unwrap_or("(no draw)")
                        )
                    });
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
        // The first one early, so the GPU starts while the rest is encoded
        // (not that of a later part, held until the parts before it are in).
        let full = if self.committed == 0 && self.part.as_ref().is_none_or(|p| p.index == 0) {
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
        self.end_why = Some(actions::EndWhy::Submit);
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
        // Kept clears stay kept across a command buffer's end (whatever
        // reads their targets settles them first), not past the batch's.
        if last {
            self.settle_clears(actions::EndWhy::Submit);
        }
        self.end_why.get_or_insert(actions::EndWhy::Submit);
        self.end_encoder();
        // D6: the batch's Metal 4 run commits with this command buffer
        // (its encoder's fence updates are in its chains already).
        let gpu = self.gpu;
        let mut part = self
            .part
            .as_mut()
            .and_then(|p| p.runs.clone().map(|r| (r, p.index, &mut p.taken)));
        let mtl4 = self.mtl4.as_mut().and_then(|run| {
            mtl4::Committed::take(
                run,
                gpu,
                part.as_mut().map(|(r, k, t)| (&**r, *k, &mut **t)),
            )
        });
        let holds = last && (!self.keep.is_empty() || self.arena.holds());
        if self.cmdbuf == 0 && mtl4.is_none() && !holds {
            return;
        }
        // `fencetime`'s `event`: the end of the command buffer's work signals
        // the lane's event, behind its last encoder, which the chain keeps
        // behind every encoder before it (the default order; not with
        // `d3d12`'s, where encoders may overlap). Not in parts (their
        // command buffers are encoded beside each other), nor without a
        // chain.
        let signal = if fencetime::events()
            && mtl4.is_none()
            && self.part.is_none()
            && !sync()
            && self.chain() != 0
            && order::mode() == order::Mode::Chain
        {
            fencetime::encode_end(gpu, self.lane, self.cmdbuf)
        } else {
            0
        };
        let done = Done {
            cmdbuf: std::mem::take(&mut self.cmdbuf),
            mtl4,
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
                // Of a submission in parts, the last part's last.
                last: last && self.part.as_ref().is_none_or(|p| p.last),
                tag: self.tag,
                lane: self.lane as u8,
                commit_ns: 0,
                waiting: self.cpu_wait,
            },
            ticket: 0,
            signal,
        };
        self.work = 0;
        // Held back, in order, while a hold lasts (`MangroveExecuteHeld`):
        // committed and sent at its release.
        if !(sync() || self.chain() == 0) {
            let mut h = hold();
            if h.holding {
                if done.cmdbuf != 0 || done.mtl4.is_some() {
                    self.committed += 1;
                }
                h.items.push(Item::Done(done));
                return;
            }
        }
        if done.cmdbuf != 0 || done.mtl4.is_some() {
            self.committed += 1;
        }
        match self.part.as_mut() {
            // Held until the parts before it are committed.
            Some(part) if !part.turn => {
                if !part.gate.reached(part.index) {
                    part.held.push(done);
                    return;
                }
                self.take_turn();
                self.release(done);
            }
            _ => self.release(done),
        }
    }

    /// Commits `done`'s command buffer (if any) and gives it to the
    /// completion thread, or waits for it where [`sync`].
    fn release(&mut self, mut done: Done) {
        done.meta.committed_at = Instant::now();
        // A run's commit is a command buffer's commit too: it gets its
        // number and counts against the queue until it is done.
        if done.cmdbuf != 0 || done.mtl4.is_some() {
            done.meta.seq = COMMAND_BUFFERS.fetch_add(1, Ordering::Relaxed) + 1;
            LAST_COMMIT_US.store(since_start_us(), Ordering::Relaxed);
            ENCODING_COMMITTED.store(u64::from(self.committed), Ordering::Relaxed);
        }
        if done.cmdbuf != 0 {
            phase(Phase::Committing);
            let _t = prof::time(prof::P::Commit);
            done.meta.commit_ns = fencetime::stamp();
            // SAFETY: a winemetal call on our command buffer.
            unsafe { (self.gpu.wm.MTLCommandBuffer_commit)(done.cmdbuf) };
            phase(Phase::Encoding);
        }
        // D6: the Metal 4 run commits on its queue and signals its event
        // behind its work, before anything waits for it.
        if let Some(mtl4) = done.mtl4.as_ref() {
            mtl4.commit(self.gpu);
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
        // A part's drain waits for the parts before it to be committed.
        self.take_turn();
        wait_for_release();
        phase(Phase::Draining);
        // Its own lane's work (`lanes`; all of it with one lane). The
        // records it reads were written there, or by the other lane behind
        // a fence this lane waited for on the GPU; waiting for the other
        // lane too could wait for work held on the GPU for a signal this
        // lane has yet to make.
        {
            let _t = prof::time(prof::P::DrainWait);
            wait_lane_idle(self.lane);
        }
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

/// The textures (not views) a render pass of `info` attaches, sorted, for
/// the order of encoders (`order::exact`; none otherwise).
fn touches(info: &RenderPassInfo) -> Vec<Handle> {
    if !order::exact() {
        return Vec::new();
    }
    let mut t: Vec<Handle> = info
        .colors
        .iter()
        .map(|c| c.texture)
        .chain([info.depth.texture, info.stencil.texture])
        .filter(|&h| h != 0)
        .map(textures::base_of)
        .collect();
    t.sort_unstable();
    t.dedup();
    t
}

/// `order::exact`: the textures copies of `reads` and `writes` touch (their
/// own Metal objects): none where not exact. Buffers are not tracked by
/// resource (a transition of one is a barrier of everything).
fn copy_touches(reads: &[order::Span], writes: &[order::Span]) -> Vec<Handle> {
    if !order::exact() {
        return Vec::new();
    }
    let mut t: Vec<Handle> = reads
        .iter()
        .chain(writes)
        .map(|s| s.handle)
        .filter(|&h| h != 0)
        .map(textures::base_of)
        .collect();
    t.sort_unstable();
    t.dedup();
    t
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
            .new_buffer(
                gpu.device,
                16,
                mangrove_metal::STORAGE_PRIVATE | crate::untracked(),
            )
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
    add_kept(S::CommandBuffers, 1);
    let mut done = Done {
        cmdbuf,
        mtl4: None,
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
            commit_ns: 0,
            waiting: false,
        },
        ticket: 0,
        signal: 0,
    };
    // Held back, in order, while a hold lasts (`MangroveExecuteHeld`), as a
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
    done.meta.commit_ns = fencetime::stamp();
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
    /// `ExecuteIndirect` read on the CPU by choice (`MANGROVE_D3D12_INDIRECT=cpu`).
    Indirect,
    /// A UAV clear the CPU does.
    Clear,
}

impl Drop for Batch {
    fn drop(&mut self) {
        // Where encoders overlap, the submission ends behind the one fence.
        self.join();
        let first = self._lock.is_some();
        if self.part.is_some() && std::thread::panicking() {
            // A part that panicked commits nothing more; dropping it signals
            // its end (`Part::drop`), so the parts after it and the Metal 4
            // queue's waits for it do not wait for good.
            self.part = None;
        } else if self.part.is_some() {
            self.finish_part();
        } else {
            self.commit_as(true);
        }
        // SAFETY: the pool this batch pushed, popped once, on its thread.
        unsafe { (self.gpu.wm.NSObject_release)(self.pool) };
        add(
            if first { S::EncodeUs } else { S::PartUs },
            self.started.elapsed().as_micros() as u64,
        );
    }
}

/// A committed command buffer and what it holds on to; or, without one
/// (`cmdbuf` 0), the memory of a submission whose command buffers were all
/// committed before, given back once they are done.
struct Done {
    cmdbuf: Handle,
    /// D6 (`MANGROVE_METAL4`): the batch's Metal 4 run's committed command
    /// buffer, committed and signalled at the release; the finish waits for
    /// its work and gives its objects back (`mtl4::Committed`).
    mtl4: Option<mtl4::Committed>,
    chunks: Vec<draw::Chunk>,
    keep: Vec<Handle>,
    notes: Vec<String>,
    what: Option<String>,
    timed: Option<Arc<str>>,
    meta: Meta,
    /// Its ticket ([`ticket`]), given as it is sent.
    ticket: u64,
    /// The value of its lane's shared event it signals at its end
    /// (`fencetime`'s `event`; 0 none).
    signal: u64,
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
    /// Its commit on the counter, just before the call (`fencetime`; 0
    /// unmeasured).
    commit_ns: u64,
    /// It only waits for a CPU-signalled fence (`Batch::cpu_wait`).
    waiting: bool,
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
    /// `fencetime`: the title's `Signal` on the counter (0 unmeasured);
    /// where `MANGROVE_FENCE_EARLY=check` would have placed it (the ticket
    /// of the work it would have waited for, 0 none), and when it could
    /// have been reached (0 not known yet).
    at_ns: u64,
    would_ticket: u64,
    would_ns: u64,
}

// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for Reach {}

impl Reach {
    fn new(fence: &ID3D12Fence, value: u64, queue: usize, encoded: bool, lane: usize) -> Reach {
        Reach {
            fence: fence.clone(),
            value,
            queue,
            at: Instant::now(),
            encoded,
            lane: lane as u8,
            at_ns: fencetime::stamp(),
            would_ticket: 0,
            would_ns: 0,
        }
    }
}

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
    /// The queue and ticket of the work the completion thread took and
    /// waits for (`fencetime`'s `place`): until the GPU is done with it
    /// (`wake`) or it is finished.
    busy: Option<(usize, u64)>,
}

const fn no_pending() -> Mutex<Pending> {
    Mutex::new(Pending {
        items: VecDeque::new(),
        in_flight: 0,
        tickets: VecDeque::new(),
        busy: None,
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

/// `MANGROVE_FAULT_FIX=1` (`mangrove_metal::quarantine`): command buffers
/// sent, and done on every lane.
fn quarantine_clock() -> (u64, u64) {
    (SENT.load(Ordering::Acquire), done_ticket())
}

fn send(mut done: Done) {
    static CLOCK: std::sync::Once = std::sync::Once::new();
    CLOCK.call_once(|| mangrove_metal::quarantine::set_clock(quarantine_clock));
    let lane = usize::from(done.meta.lane).min(crate::lanes::LANES - 1);
    waiter(lane);
    let mut p = pending_of(lane);
    p.in_flight += 1;
    let ticket = SENT.fetch_add(1, Ordering::AcqRel) + 1;
    p.tickets.push_back(ticket);
    done.ticket = ticket;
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
            h.items
                .push(Item::Reach(Reach::new(fence, value, queue, encoded, lane)));
            return Ok(());
        }
    }
    reach_after(f, Reach::new(fence, value, queue, encoded, lane));
    Ok(())
}

/// Reaches `r` (of `f`) once the work its lane sent before is done; with
/// `MANGROVE_FENCE_EARLY=place`, once the work its queue sent before is
/// (`fencetime`).
fn reach_after(f: &Fence, mut r: Reach) {
    let lane = usize::from(r.lane).min(crate::lanes::LANES - 1);
    // Asked before the lane's lock (it asks fences for their values).
    let placing = fencetime::placing() && fencetime::unhindered(r.queue);
    let mut p = pending_of(lane);
    if p.in_flight == 0 && p.items.is_empty() {
        drop(p);
        reach_now(f, &r, None, 0);
        return;
    }
    if placing {
        let seen: Vec<fencetime::Seen> = p.items.iter().map(Item::seen).collect();
        let at = fencetime::slot(
            &seen,
            p.busy.map(|b| b.0),
            r.queue,
            r.fence.as_raw() as usize,
        );
        let ahead = at.is_none_or(|i| i < seen.len());
        if ahead {
            fencetime::add(fencetime::C::Placed);
            fencetime::add_n(fencetime::C::Passed, (seen.len() - at.unwrap_or(0)) as u64);
        }
        if fencetime::early().place {
            match at {
                None => {
                    drop(p);
                    reach_now(f, &r, None, 0);
                    return;
                }
                Some(i) => {
                    p.items.insert(i, Item::Reach(r));
                    ARRIVED[lane].notify_one();
                    return;
                }
            }
        }
        // `check`: where it would have gone: behind the work before that
        // place (or that the thread waits for), else at once.
        if ahead {
            let before = at.and_then(|i| {
                p.items.iter().take(i).rev().find_map(|item| match item {
                    Item::Done(d) => Some(d.ticket),
                    Item::Reach(_) => None,
                })
            });
            match before.or(p.busy.filter(|_| at.is_some()).map(|b| b.1)) {
                Some(t) => r.would_ticket = t,
                None => r.would_ns = fencetime::stamp().max(1),
            }
        }
    }
    p.items.push_back(Item::Reach(r));
    ARRIVED[lane].notify_one();
}

/// Reaches `r`'s value of `f` now, behind the work `guard` says of (None:
/// nothing was in flight), and measures it (`fencetime`).
fn reach_now(f: &Fence, r: &Reach, guard: Option<fencetime::Guard>, reach_ns: u64) {
    let reach_ns = if reach_ns == 0 {
        fencetime::stamp()
    } else {
        reach_ns
    };
    f.reach(r.value);
    if !r.encoded {
        f.event_follows(r.value);
    }
    if fencetime::latency() {
        fencetime::reached(r.at_ns, guard, reach_ns, fencetime::qpc_ns(), r.would_ns);
    }
}

impl Item {
    /// What placing a signal sees of it (`fencetime::slot`).
    fn seen(&self) -> fencetime::Seen {
        match self {
            Item::Done(d) => fencetime::Seen::Work {
                queue: d.meta.queue,
                gpu: d.cmdbuf != 0 || d.mtl4.is_some(),
            },
            Item::Reach(r) => fencetime::Seen::Reach {
                fence: r.fence.as_raw() as usize,
            },
        }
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
    let _t = prof::time(prof::P::ReleaseWait);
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
    // Before the encoder lock: while the process ends, this waits here for
    // the end holding none of our locks (`Batch::on_lane`'s scope nests).
    let _encoding = mangrove_metal::encoding::enter();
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

/// [`release_held`] for the end of the process: without the residency
/// flush, which may itself need Metal work behind the closed encoding gate.
fn release_held_for_exit(gpu: &Gpu) -> bool {
    release_inner(gpu, false, |_| true)
}

/// [`release_held`] where `which` says the lasting hold is the one meant.
fn release_where(gpu: &Gpu, which: impl FnOnce(&Hold) -> bool) -> bool {
    release_inner(gpu, true, which)
}

fn release_inner(gpu: &Gpu, flush: bool, which: impl FnOnce(&Hold) -> bool) -> bool {
    if flush {
        residency::flush(gpu);
    }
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
                // A run's commit is a command buffer's commit too (D6).
                if done.cmdbuf != 0 || done.mtl4.is_some() {
                    done.meta.seq = COMMAND_BUFFERS.fetch_add(1, Ordering::Relaxed) + 1;
                    LAST_COMMIT_US.store(since_start_us(), Ordering::Relaxed);
                    add(S::HeldBuffers, 1);
                }
                if done.cmdbuf != 0 {
                    done.meta.commit_ns = fencetime::stamp();
                    // SAFETY: a winemetal call on a command buffer whose
                    // encoders were ended before it was held.
                    unsafe { (gpu.wm.MTLCommandBuffer_commit)(done.cmdbuf) };
                }
                // D6: as in [`Batch::release`], the run commits and signals.
                if let Some(mtl4) = done.mtl4.as_ref() {
                    mtl4.commit(gpu);
                }
                send(done);
            }
            Item::Reach(r) => {
                let fence = r.fence.clone();
                if let Ok(f) = fence.cast_object_ref::<Fence>() {
                    reach_after(f, r);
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
            .name("mangrove-d3d12 hold watch".into())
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
                        eprintln!("mangrove-d3d12: a hold lasted over {HOLD_LIMIT:?}: released (MangroveRelease missing)");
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

/// [`wait_idle`], for at most `limit`: how many command buffers were still
/// in flight then (0: every one is done).
pub(crate) fn wait_idle_for(limit: Duration) -> u32 {
    let until = Instant::now() + limit;
    let mut left = 0u32;
    for (lane, finished) in FINISHED.iter().enumerate().take(crate::lanes::count()) {
        let mut p = pending_of(lane);
        while p.in_flight > 0 {
            let Some(rest) = until
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero())
            else {
                break;
            };
            p = finished
                .wait_timeout(p, rest)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        left = left.saturating_add(u32::try_from(p.in_flight).unwrap_or(u32::MAX));
    }
    left
}

/// The end of the process lands every flight in the air, for at most
/// `timeout_ms` (`mangrove_metal::encoding::register_landing`): how many
/// command buffers were still in flight then.
pub(crate) unsafe extern "system" fn land_for_exit(timeout_ms: u32) -> u32 {
    let limit = Duration::from_millis(u64::from(timeout_ms));
    if mangrove_metal::quit_drain::enabled() {
        return drain_for_exit(limit.max(mangrove_metal::quit_drain::TOTAL_LIMIT));
    }
    wait_idle_for(limit)
}

/// `MANGROVE_QUIT_DRAIN=1`: a clean GPU exit, after the encoding gate
/// closed. Commits what is held, raises every event a flight may wait for
/// (shared events and the tiles events), waits for the flights in slices,
/// raising again each slice (a wait encoded late is covered), then makes
/// each Metal queue idle with an empty command buffer. Logs what was in
/// flight and for how long. How many flights were left at the end.
fn drain_for_exit(limit: Duration) -> u32 {
    use mangrove_metal::quit_drain::Progress;
    let at = Instant::now();
    let Some(gpu) = gpu() else {
        return wait_idle_for(limit);
    };
    let held = release_held_for_exit(gpu);
    let mut raised = 0usize;
    let mut progress = Progress::default();
    let mut next_report = 0u64;
    loop {
        raised += mangrove_metal::shutdown_signal::signal_all_now();
        raised += tiles::reserved::signal_for_exit(gpu);
        let ms = at.elapsed().as_millis() as u64;
        let left = wait_idle_for(Duration::from_millis(20).min(limit.saturating_sub(at.elapsed())));
        progress.observe(ms, left);
        if left == 0 || at.elapsed() >= limit {
            break;
        }
        if ms >= next_report {
            next_report = ms + 1000;
            eprintln!(
                "mangrove-d3d12: quit drain: {left} flight(s) still in the air after {ms} ms (count unchanged for {} ms)",
                progress.stuck_ms(ms)
            );
            for lane in 0..crate::lanes::count() {
                if let Some(c) = current_of(lane).as_ref() {
                    eprintln!(
                        "mangrove-d3d12: quit drain: lane {lane} waits for command buffer #{} (queue {}, work {}) since {} ms",
                        c.meta.seq,
                        c.meta.queue,
                        c.meta.work,
                        c.since.elapsed().as_millis()
                    );
                }
            }
        }
    }
    let left = progress.left();
    let idle = if left == 0 { queues_idle(gpu, Duration::from_secs(2)) } else { 0 };
    let total = at.elapsed().as_millis();
    eprintln!(
        "mangrove-d3d12: quit drain: held committed={held}, events raised={raised}, flights {} -> {left} (all done after {:?} ms), queues not idle={idle}, total {total} ms{}",
        progress.first(),
        progress.done_ms(),
        if left != 0 { "; EXITING WITH GPU WORK PENDING" } else { "" }
    );
    tracing::info!(held, raised, first = progress.first(), left, idle, total_ms = total as u64, "quit drain");
    left.saturating_add(idle)
}

/// An empty command buffer on each Metal queue, waited for (on a helper
/// thread, at most `limit`): how many queues did not get there. A queue's
/// buffers run in order, so this reaches every buffer committed before,
/// including those this module does not count (present, copies).
fn queues_idle(gpu: &'static Gpu, limit: Duration) -> u32 {
    let mut queues = vec![gpu.queue];
    if let Some(l) = crate::lanes::second() {
        queues.push(l.queue);
    }
    let (tx, rx) = std::sync::mpsc::channel();
    for &q in &queues {
        let tx = tx.clone();
        let _ = std::thread::Builder::new()
            .name("mangrove-d3d12 quit idle".into())
            .spawn(move || {
                // SAFETY: winemetal calls on our live queue; the pool holds
                // the autoreleased command buffer until it is popped.
                unsafe {
                    let pool = (gpu.wm.NSAutoreleasePool_alloc_init)();
                    let cmdbuf = (gpu.wm.MTLCommandQueue_commandBuffer)(q);
                    (gpu.wm.MTLCommandBuffer_commit)(cmdbuf);
                    (gpu.wm.MTLCommandBuffer_waitUntilCompleted)(cmdbuf);
                    (gpu.wm.NSObject_release)(pool);
                }
                let _ = tx.send(());
            });
    }
    drop(tx);
    let until = Instant::now() + limit;
    let mut got = 0u32;
    while let Some(rest) = until.checked_duration_since(Instant::now()) {
        if rx.recv_timeout(rest).is_err() {
            break;
        }
        got += 1;
    }
    (queues.len() as u32).saturating_sub(got)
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

/// `MANGROVE_HOST_QOS` (mangrove-gpu's `cores`, which raises mangrove-submit
/// and the threads it waits for): the calling thread at
/// `THREAD_PRIORITY_HIGHEST` or above, so the GPU's completions reach the
/// title's fences from the fastest cores.
///
/// `MANGROVE_FENCE_EARLY=prio` (`fencetime`): at
/// `THREAD_PRIORITY_TIME_CRITICAL` instead, as the title's presenting
/// thread runs.
fn raise_with_host_qos() {
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY,
        THREAD_PRIORITY_HIGHEST, THREAD_PRIORITY_TIME_CRITICAL,
    };
    let on =
        std::env::var("MANGROVE_HOST_QOS").is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off"));
    let to: THREAD_PRIORITY = if fencetime::early().prio {
        THREAD_PRIORITY_TIME_CRITICAL
    } else if on {
        THREAD_PRIORITY_HIGHEST
    } else {
        return;
    };
    // SAFETY: the calling thread's own priority.
    unsafe {
        let now = GetThreadPriority(GetCurrentThread());
        if now < to.0 {
            let _ = SetThreadPriority(GetCurrentThread(), to);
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
                "mangrove-d3d12 completion".into()
            } else {
                format!("mangrove-d3d12 completion {lane}")
            })
            .spawn(move || {
                raise_with_host_qos();
                let Some(gpu) = gpu() else { return };
                let early = fencetime::early();
                let measure = fencetime::latency() || early.any();
                loop {
                    let item = {
                        let mut p = pending_of(lane);
                        loop {
                            if let Some(item) = p.items.pop_front() {
                                if let Item::Done(d) = &item {
                                    if d.cmdbuf != 0 {
                                        *current_of(lane) = Some(Current {
                                            cmdbuf: d.cmdbuf,
                                            meta: d.meta,
                                            since: Instant::now(),
                                        });
                                    }
                                    p.busy = Some((d.meta.queue, d.ticket));
                                }
                                break item;
                            }
                            p = ARRIVED[lane].wait(p).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    match item {
                        Item::Done(done) => {
                            if measure && (done.cmdbuf != 0 || done.mtl4.is_some()) {
                                ahead_of_finish(gpu, lane, &done, early);
                            }
                            finish(gpu, done, true);
                            {
                                let mut p = pending_of(lane);
                                p.in_flight -= 1;
                                p.tickets.pop_front();
                                p.busy = None;
                            }
                            note_done_ticket();
                            // `MANGROVE_FAULT_FIX=1`: what waited for this
                            // work goes (nothing held: one load).
                            mangrove_metal::quarantine::drain();
                            FINISHED[lane].notify_all();
                        }
                        Item::Reach(r) => {
                            if let Ok(f) = r.fence.cast_object_ref::<Fence>() {
                                let guard = fencetime::latency().then(|| fencetime::guard(lane));
                                reach_now(f, &r, guard, 0);
                            }
                        }
                    }
                }
            })
            .expect("a thread for command buffer completion");
    });
}

/// `fencetime` (`MANGROVE_FENCE_LATENCY`, `MANGROVE_FENCE_EARLY`), on lane
/// `lane`'s completion thread before [`finish`]: waits for `done`'s GPU work
/// (through the lane's event where it signals one), then with `wake`
/// reaches the signals right behind it ahead of its bookkeeping, or with
/// `check` notes when they could have been; and measures.
fn ahead_of_finish(gpu: &Gpu, lane: usize, done: &Done, early: fencetime::Early) {
    let wm = gpu.wm;
    if let Some(m) = &done.mtl4 {
        m.wait(gpu);
    }
    // Seen done through the event, or the command buffer.
    let via_event = done.signal != 0
        && done.cmdbuf != 0
        && (early.event || early.check)
        && fencetime::wait_event(gpu, lane, done.signal, done.cmdbuf);
    if !via_event && done.cmdbuf != 0 {
        // SAFETY: a winemetal call on our retained command buffer (`finish`
        // waits for it again, done at once).
        unsafe { (wm.MTLCommandBuffer_waitUntilCompleted)(done.cmdbuf) };
    }
    let seen = fencetime::stamp();
    let mut woken: Vec<(Reach, u64, u64)> = Vec::new();
    if early.wake {
        let reaches = {
            let mut p = pending_of(lane);
            p.busy = None;
            let seen_items: Vec<fencetime::Seen> = p.items.iter().map(Item::seen).collect();
            let lead = fencetime::leading(&seen_items);
            let mut out = Vec::with_capacity(lead.len());
            for &i in lead.iter().rev() {
                if let Some(Item::Reach(r)) = p.items.remove(i) {
                    out.push(r);
                }
            }
            out.reverse();
            out
        };
        fencetime::add_n(fencetime::C::Woken, reaches.len() as u64);
        for r in reaches {
            if let Ok(f) = r.fence.cast_object_ref::<Fence>() {
                let reach_ns = fencetime::stamp();
                f.reach(r.value);
                if !r.encoded {
                    f.event_follows(r.value);
                }
                let set_ns = fencetime::stamp();
                woken.push((r, reach_ns, set_ns));
            }
        }
    } else if early.check {
        // Where they could have been reached: the signals right behind it,
        // and those `place` would have put behind it.
        let now = seen.max(fencetime::qpc_ns()).max(1);
        let mut p = pending_of(lane);
        let seen_items: Vec<fencetime::Seen> = p.items.iter().map(Item::seen).collect();
        let lead = fencetime::leading(&seen_items);
        for (i, item) in p.items.iter_mut().enumerate() {
            if let Item::Reach(r) = item
                && r.would_ns == 0
                && (r.would_ticket == done.ticket || lead.contains(&i))
            {
                r.would_ns = now;
            }
        }
    }
    if !fencetime::latency() {
        return;
    }
    // The command buffer's times (after its completion: the event may come
    // first).
    let mut gpu_end = 0;
    if done.cmdbuf != 0 {
        // SAFETY: winemetal calls on our retained command buffer.
        unsafe {
            if via_event {
                (wm.MTLCommandBuffer_waitUntilCompleted)(done.cmdbuf);
                fencetime::sample(fencetime::Stage::EventDone, seen, fencetime::qpc_ns());
            }
            gpu_end = (wm.MTLCommandBuffer_property)(done.cmdbuf, property::GPU_END_TIME);
            let kernel_start =
                (wm.MTLCommandBuffer_property)(done.cmdbuf, property::KERNEL_START_TIME);
            fencetime::note_clock(
                done.meta.commit_ns,
                kernel_start,
                if via_event { 0 } else { seen },
                gpu_end,
            );
        }
    }
    let guard = fencetime::Guard {
        gpu_end: fencetime::on_counter(gpu_end),
        seen,
    };
    fencetime::set_guard(lane, guard);
    for (r, reach_ns, set_ns) in woken {
        fencetime::reached(r.at_ns, Some(guard), reach_ns, set_ns, r.would_ns);
    }
}

/// Waits for `done`'s command buffer, keeps its GPU times, reports it
/// (where `report`) if it failed, and releases it and what it held. Its
/// failure, if any.
fn finish(gpu: &Gpu, done: Done, report: bool) -> Option<(CommandBufferStatus, String)> {
    let wm = gpu.wm;
    // D6: a run's command buffer is an MTL4 one: its work is done when its
    // queue's event reaches the commit's value (`mtl4::Committed::wait`),
    // and it has no Metal 3 status, times or error to ask; it and its
    // allocator go back there too (`mtl4::Committed::release`). The
    // bookkeeping below serves the batch's own command buffer, as it did.
    let mtl4 = done.mtl4;
    if let Some(m) = &mtl4 {
        m.wait(gpu);
        DONE_SEQ.fetch_max(done.meta.seq, Ordering::Release);
        if let Some((start, end)) = m.times(gpu) {
            queues::ran(done.meta.tag, start, end);
            queues::lane_ran(done.meta.lane, start, end);
        }
        m.release(gpu);
    }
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
            let own = if done.meta.waiting && wait_split() {
                add(S::GpuLandWaitNs, end.saturating_sub(start));
                0
            } else {
                gpu_time(start, end)
            };
            note_command_buffer(&done.meta, start, end);
            if let Some(what) = &done.what {
                profiled(what, own);
            }
            if let Some(label) = &done.timed {
                if status == CommandBufferStatus::Completed {
                    metal_timed(label, own);
                }
                // A tile mapping's (`MANGROVE_D3D12_TILES`; it keeps only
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
                let why = debug::status_msc(gpu)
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
        if mangrove_metal::va_ledger::enabled() {
            mangrove_metal::va_ledger::mark(&format!(
                "a command buffer ended with an error: lane {} command buffer {} ticket {} submission {} work {} committed {} ms ago; sent {} done ticket {}; {why}",
                done.meta.lane,
                done.meta.seq,
                done.ticket,
                done.meta.submission,
                done.meta.work,
                done.meta.committed_at.elapsed().as_millis(),
                SENT.load(Ordering::Acquire),
                done_ticket(),
            ));
        }
        add(S::Errors, 1);
        if report {
            if debug::victim(why) {
                eprintln!("mangrove-d3d12: a command buffer ended {status:?}: {why}");
            } else {
                eprintln!(
                    "mangrove-d3d12: a command buffer ended {status:?}: {why} (its encoders: {}){}",
                    if done.notes.is_empty() {
                        "not labelled, MANGROVE_D3D12_GPU_DEBUG is 0".to_string()
                    } else {
                        done.notes.join(" | ")
                    },
                    if sync() {
                        ""
                    } else {
                        "; MANGROVE_D3D12_SYNC=1 names the dispatch with the heap entries it reached"
                    }
                );
            }
        }
    }
    draw::recycle(gpu, done.chunks);
    for h in done.keep {
        // An indirect command buffer goes back to the pool (`icb`).
        if crate::icb::give_back(h) {
            continue;
        }
        // SAFETY: an object the command buffer held on to, released once.
        unsafe { (wm.NSObject_release)(h) };
    }
    failure
}

/// `MANGROVE_FRAME_BUDGET=1`: each present prints when the command buffers
/// done since the last one were committed, and when the GPU ran them, on
/// the host's performance counter, the clock of mangrove-gpu's frame
/// timeline (`tools/perf`'s frame timeline merges the two lines).
fn budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MANGROVE_FRAME_BUDGET").is_some_and(|v| v != "0"))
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

/// Command buffers done since the last present (`MANGROVE_FRAME_BUDGET=1`):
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
/// (`MANGROVE_FRAME_BUDGET=1`): `seq/submission committed>start-end`, in ms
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
        "mangrove-d3d12 command buffers (MANGROVE_FRAME_BUDGET=1), ms from QPC {base:.3} ms, number/submission \
         committed>GPU start-end: {}",
        items.join(", ")
    );
}

/// The end of the GPU's busy time so far, in host nanoseconds.
static GPU_UNTIL: AtomicU64 = AtomicU64::new(0);

/// `MANGROVE_GPU_WAIT_SPLIT=1` (off by default, statistics only): the
/// command buffers that only wait on the GPU for a fence the CPU signals
/// (a flight behind a landing) are not counted as GPU busy; their time is
/// reported as waiting at the start.
fn wait_split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MANGROVE_GPU_WAIT_SPLIT").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
    })
}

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
    add_kept(S::GpuBusyNs, own);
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
/// its GPU time (`MANGROVE_D3D12_METAL_WORK_EVERY`, 300 by default; 0 for
/// none).
fn metal_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("MANGROVE_D3D12_METAL_WORK_EVERY")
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
            "mangrove-d3d12: recorded Metal work {label}: a run took {:.1} ms of GPU time",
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
            "mangrove-d3d12: recorded Metal work {label}: first run, GPU {:.2} ms \
             (a line every {every} runs, MANGROVE_D3D12_METAL_WORK_EVERY)",
            ns as f64 / 1e6
        )
    } else {
        format!(
            "mangrove-d3d12: recorded Metal work {label}: {n} runs in {secs:.1} s, GPU {:.2} ms each, \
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
        "mangrove-d3d12: GPU time by work, ms per frame over {frames:.0} frames ({:.1} ms in all):",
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
    /// The Metal 4 runs' command buffers (`MANGROVE_METAL4`, D6): one per
    /// run segment, each on one Metal 4 encoder.
    Mtl4Runs,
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
    /// Command buffers that only wait for a landing's fence, their time
    /// (`MANGROVE_GPU_WAIT_SPLIT=1`: left out of the GPU's busy time).
    GpuLandWaitNs,
    Presents,
    PresentUs,
    /// Of `PresentUs`: asking the layer for a drawable, and waiting for the
    /// encoder lock.
    PresentDrawableUs,
    PresentLockUs,
    /// Presents not waited for (`MANGROVE_D3D12_PRESENT_NO_WAIT`) still
    /// running at the next present: no cadence sample from them.
    PresentsUnread,
    /// Presents paced from GPU completion (`MANGROVE_PRESENT_PACING=gpu`),
    /// and the least times their drawables were asked to wait.
    PacedPresents,
    PacedUs,
    /// Presents whose drawable came late: the period holds across them
    /// (`MANGROVE_PACING_HOLD=1`), or they are counted without holding
    /// (`=check`).
    PacingHeld,
    /// Pacer bookkeeping (`swapchain::pacing`): periods dropped (a run
    /// broken), modelled ready frames held by the pacer and for how long,
    /// the title's drawable wait right after a paced present, and the CPU
    /// nanoseconds all of it took.
    PacerRebuilds,
    PacerHeldFrames,
    PacerHeldUs,
    PacerModelled,
    DrawableAfterPacedUs,
    PacerCpuNs,
    /// Waits other components note (`MangroveFrameNote`): streaming,
    /// flight landings, other; and the CPU the frame statistics took.
    NoteStreamUs,
    NoteLandingUs,
    NoteOtherUs,
    FrameStatsCpuNs,
    /// The native HUD's feed: CPU on the frame's thread, in nanoseconds,
    /// and updates sent (`hud`).
    HudCpuNs,
    HudUpdates,
    Barriers,
    BlitsKept,
    /// Copies that joined an open blit encoder instead of one of their own.
    BlitsJoined,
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
    /// Holds (`MangroveExecuteHeld`), the command buffers they held, the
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
    /// Queue waits on the GPU for a fence only the CPU signals
    /// (`MangroveQueueWaitCpu`: mangrove-gpu's flights behind a landing).
    CpuFenceWaits,
    /// Kernel runs that worked out geometry pipelines' groups (each ends an
    /// open render pass).
    GeometryGroupRuns,
    /// Resource barriers behind unordered writes (`Cmd::Barrier::after_writes`;
    /// only those stand between two dispatches of one encoder with
    /// `MANGROVE_D3D12_BARRIER_SCOPE`).
    BarriersAfterWrites,
    /// Look aheads for them ended by a barrier naming textures or buffers
    /// (`MANGROVE_D3D12_GROUPS_AHEAD` passes it), and by an aliasing one or
    /// one of every unordered access (never passed).
    GroupsEndedByBarrier,
    GroupsEndedByEvery,
    /// Render passes that only clear; draw passes on exactly the targets
    /// of a clear-only pass just before them; draw passes on exactly the
    /// targets of the draw pass before them, with compute or blit encoders
    /// between (by which) ([`Batch::note_pass`]).
    ClearPasses,
    PassesAfterClear,
    PassesReopened,
    ReopenedAfterCompute,
    ReopenedAfterBlit,
    /// Clears a render pass took as its attachments' load action
    /// (`MANGROVE_D3D12_CLEARS_AHEAD`), and kept clears made passes that
    /// share them (`=2`).
    ClearsFolded,
    ClearsMerged,
    /// Copies that left kept clears kept because they touch none of the
    /// cleared textures (`MANGROVE_D3D12_CLEARS_RUNS`; `check` counts them
    /// and settles as before).
    ClearsKeptByCopy,
    /// The same for dispatches (`MANGROVE_D3D12_CLEARS_RUNS`).
    ClearsKeptByDispatch,
    /// Kept blit encoders ended at a barrier because they had been kept
    /// across `MANGROVE_D3D12_BLIT_KEEP_MAX` barriers (`MANGROVE_D3D12_BLIT_CLOSE`;
    /// `check` counts them and keeps).
    BlitsClosed,
    /// The same at the end of a command list (`MANGROVE_D3D12_BLIT_CLOSE`).
    BlitsClosedAtList,
    /// Barriers of named buffers taken per buffer
    /// (`MANGROVE_D3D12_NAMED_BARRIERS`), those of them whose buffers no
    /// dispatch since the last memory barrier had bound, and dispatches put
    /// behind a memory barrier for such a barrier (alone or with another
    /// cause).
    NamedBarriers,
    NamedBarriersApart,
    NamedWaits,
    /// Barriers taken by their states (`order::exact`), and those of them
    /// that ended the open encoder.
    ExactBarriers,
    ExactEnded,
    /// Draw passes opened again behind the title's own direct dispatches
    /// only, with no barrier since the pass before opened; the same with
    /// only transitions of textures that pass had not attached since
    /// (`MANGROVE_D3D12_DISPATCHES_AHEAD=2`); and the title's dispatches
    /// encoded ahead of the pass they stood in (`=1` or `2`).
    ReopenedHoistable,
    ReopenedHoistableBeside,
    DispatchesHoisted,
    /// `DiscardResource`s of whole textures; of them, of an attachment of
    /// the open pass; attachments a pass did not load for one
    /// (`MANGROVE_D3D12_DISCARDS`, else would not need to).
    Discards,
    DiscardsInPass,
    DiscardLoads,
    /// Submissions encoded in parts on several threads (`parallel`), their
    /// parts, and the microseconds the parts after the first took.
    Parallel,
    Parts,
    PartUs,
    /// `ExecuteIndirect` runs taken as an indirect command buffer
    /// (`MANGROVE_D3D12_ICB=1`, D8), and their records.
    IcbRuns,
    IcbRecords,
    Errors,
}

const COUNTS: usize = S::Errors as usize + 1;
static STATS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// The counts [`add_kept`] adds to, never zeroed ([`ever`], for tests).
static EVER: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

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
    /// `MANGROVE_D3D12_INDIRECT_ENCODERS=0`, unless
    /// `MANGROVE_D3D12_INDIRECT_SCOPE=1`.
    Indirect,
    /// The list's start.
    List,
    /// A barrier naming a buffer the dispatch binds, which a dispatch since
    /// the last memory barrier bound (`MANGROVE_D3D12_NAMED_BARRIERS=1`).
    Named,
    /// Every dispatch goes behind one (`MANGROVE_D3D12_DISPATCH_BARRIERS`
    /// other than `d3d12`).
    Every,
}

const CAUSES: usize = Cause::Every as usize + 1;
/// Memory barriers between dispatches by [`Cause`], since the last line.
static DISPATCH_BARRIERS: [AtomicU64; CAUSES] = [const { AtomicU64::new(0) }; CAUSES];
/// The same, never zeroed (`dispatch_barriers_by_cause`, for tests).
static DISPATCH_BARRIERS_EVER: [AtomicU64; CAUSES] = [const { AtomicU64::new(0) }; CAUSES];

/// `MANGROVE_D3D12_NAMED_BARRIERS=1`: for a compute encoder, the addresses
/// its dispatches bound since its last memory barrier (root arguments,
/// indirect records and counts), and the ranges of named buffers a barrier
/// since then is about that one of those dispatches bound. The next
/// dispatch that binds an address in one of those ranges goes behind a
/// memory barrier; a barrier of buffers none of them bound stands between
/// nothing.
#[derive(Default)]
pub(crate) struct Named {
    bound: Vec<u64>,
    pending: Vec<(u64, u64)>,
    /// More addresses were bound than are kept: a barrier of named buffers
    /// is then taken as any other (nothing is forgotten silently).
    over: bool,
}

impl Named {
    /// Addresses kept of the dispatches since a memory barrier.
    const MAX: usize = 4096;

    /// Whether every address bound since the last memory barrier is kept.
    pub(crate) fn complete(&self) -> bool {
        !self.over
    }

    /// A dispatch binds `va`.
    pub(crate) fn bind(&mut self, va: u64) {
        if self.bound.contains(&va) {
            return;
        }
        if self.bound.len() < Self::MAX {
            self.bound.push(va);
        } else {
            self.over = true;
        }
    }

    /// A barrier of the buffers at `ranges` (`[from, to)`): those a
    /// dispatch bound wait for the next dispatch that binds them. Whether
    /// any did.
    pub(crate) fn barrier(&mut self, ranges: &[(u64, u64, Handle)]) -> bool {
        let mut touched = false;
        for &(from, to, _) in ranges {
            if self.bound.iter().any(|&va| va >= from && va < to) {
                touched = true;
                if !self.pending.contains(&(from, to)) {
                    self.pending.push((from, to));
                }
            }
        }
        touched
    }

    /// Whether a dispatch that binds `va` goes behind a memory barrier.
    pub(crate) fn waits_for(&self, va: u64) -> bool {
        self.pending.iter().any(|&(from, to)| va >= from && va < to)
    }

    /// A memory barrier, or a new encoder: everything before is behind it.
    pub(crate) fn clear(&mut self) {
        self.bound.clear();
        self.pending.clear();
        self.over = false;
    }
}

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

/// What `s` has counted since the line last took it.
pub(crate) fn peek(s: S) -> u64 {
    STATS[s as usize].load(Ordering::Relaxed)
}

pub(crate) fn add(s: S, n: u64) {
    STATS[s as usize].fetch_add(n, Ordering::Relaxed);
}

/// [`add`], also to the count kept since the start ([`ever`]).
pub(crate) fn add_kept(s: S, n: u64) {
    add(s, n);
    EVER[s as usize].fetch_add(n, Ordering::Relaxed);
}

/// What [`add_kept`] added to `s` so far.
pub(crate) fn ever(s: S) -> u64 {
    EVER[s as usize].load(Ordering::Relaxed)
}

/// Adds the microseconds since `started` to `s`.
pub(crate) fn add_since(s: S, started: Instant) {
    add(s, started.elapsed().as_micros() as u64);
}

/// Notes a pipeline made since `started`. With
/// `MANGROVE_D3D12_PIPELINE_DELAY_MS` (for tests), its creation first takes
/// that much longer, as a long shader conversion would.
pub(crate) fn made_pipeline(started: Instant) {
    if let Some(ms) = std::env::var("MANGROVE_D3D12_PIPELINE_DELAY_MS")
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
    fencetime::report();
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
    crate::frametimes::counters_reset();
    let v: Vec<u64> = STATS.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    let g = |s: S| v[s as usize];
    let presents = g(S::Presents);
    actions::log_second(presents, secs);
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
                "presents {:.1} ms (of them {:.1} asking for a drawable, {:.1} waiting for the encoder lock){}",
                ms(S::PresentUs, 1e3),
                ms(S::PresentDrawableUs, 1e3),
                ms(S::PresentLockUs, 1e3),
                if g(S::PresentsUnread) > 0 {
                    format!(", {} still running at the next present", g(S::PresentsUnread))
                } else {
                    String::new()
                }
            )
        }),
    ]
    .into_iter()
    .flatten()
    .collect();
    // Heaps written in GPU order (`patches`, `MANGROVE_HEAP_PATCHES=1`).
    // Submissions encoded in parts (`parallel`).
    let parted = if g(S::Parallel) > 0 {
        format!(
            "; encoded on several threads: {:.1} submissions in {:.1} parts, {:.1} ms in the parts after the first",
            n(S::Parallel),
            n(S::Parts),
            ms(S::PartUs, 1e3)
        )
    } else {
        String::new()
    };
    // Committed buffers made and taken again (`recycle`).
    let buffers = crate::recycle::report(per) + &crate::queues::report(per);
    let paced = if g(S::PacedPresents) > 0 {
        let held = if g(S::PacingHeld) > 0 {
            format!(
                "; {:.1} presents whose drawable came late {} the period across them (MANGROVE_PACING_HOLD {})",
                n(S::PacingHeld),
                if crate::swapchain::pacing::hold_mode() == 1 {
                    "held"
                } else {
                    "would have held"
                },
                std::env::var("MANGROVE_PACING_HOLD").unwrap_or_default(),
            )
        } else {
            String::new()
        };
        let free = if crate::swapchain::pacing::free_mode() != 0 {
            use std::sync::atomic::Ordering::Relaxed;
            format!(
                "; MANGROVE_PACING_FREE {}: the title's frame time {:.1} ms, share asked {:.0}%",
                if crate::swapchain::pacing::free_mode() == 1 {
                    "1"
                } else {
                    "check"
                },
                crate::swapchain::FREE_STATE.0.load(Relaxed) as f64 / 1e3,
                crate::swapchain::FREE_STATE.1.load(Relaxed) as f64 / 10.0,
            )
        } else {
            String::new()
        };
        // The pacer's own cost, modelled from the GPU's ends and the asks
        // (display sync is not in it): ready frames it held and for how long
        // per present, the drawable wait right after a paced present (what
        // the title lost to it, at most), periods dropped, and its CPU.
        let cost = format!(
            "; pacer cost (modelled): held {:.2} ms/frame over {:.0}% of {:.1} modelled presents, drawable wait after a paced present {:.2} ms/frame, \
             periods dropped {:.1}/s, pacer bookkeeping {:.2} us/frame{free}",
            g(S::PacerHeldUs) as f64 / 1e3 / per,
            100.0 * g(S::PacerHeldFrames) as f64 / (g(S::PacerModelled) as f64).max(1.0),
            n(S::PacerModelled),
            g(S::DrawableAfterPacedUs) as f64 / 1e3 / per,
            g(S::PacerRebuilds) as f64 / secs,
            g(S::PacerCpuNs) as f64 / 1e3 / per,
        );
        format!(
            "; presents paced from GPU completion {:.1}, at least {:.1} ms apart{held}{cost}",
            n(S::PacedPresents),
            g(S::PacedUs) as f64 / 1e3 / g(S::PacedPresents) as f64
        )
    } else {
        String::new()
    };
    // The second lane (`lanes`, `MANGROVE_ASYNC_QUEUE=1`).
    let buffers = if crate::lanes::active() {
        buffers
            + &format!(
                "; second Metal queue (MANGROVE_ASYNC_QUEUE): {:.1} submissions, fence events signalled {:.1}, \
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
    // Queue waits for a fence the CPU signals (`MangroveQueueWaitCpu`).
    let buffers = if g(S::CpuFenceWaits) > 0 {
        buffers
            + &format!(
                "; queue waits on the GPU for a CPU-signalled fence {:.1}",
                n(S::CpuFenceWaits)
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
    // The Metal 4 runs (`MANGROVE_METAL4`, D6): one command buffer and one
    // encoder per run segment, instead of the compute and blit encoders.
    let mtl4 = if g(S::Mtl4Runs) > 0 {
        format!(
            "; Metal 4 runs {:.1} (D6: one encoder took the run's compute and copy work)",
            n(S::Mtl4Runs)
        )
    } else {
        String::new()
    };
    // The indirect command buffer runs (`MANGROVE_D3D12_ICB`, D8).
    let icb = if g(S::IcbRuns) > 0 {
        format!(
            "; ExecuteIndirect runs as indirect command buffers {:.1} ({:.1} records, D8: one encode kernel and one \
             execute for each)",
            n(S::IcbRuns),
            n(S::IcbRecords)
        )
    } else {
        String::new()
    };
    // Holds (`MangroveExecuteHeld`).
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
    let waitsplit = if wait_split() {
        format!(
            "; waiting at their start for a landing's fence {:.2} ms, not counted as busy",
            ms(S::GpuLandWaitNs, 1e6)
        )
    } else {
        String::new()
    };
    // Frame times of the second and why the long ones were long
    // (`MANGROVE_FRAME_STATS`), with the CPU that took per frame.
    let stats = crate::frametimes::take_line().map_or_else(String::new, |l| {
        format!(
            "{l}; frame statistics {:.2} us/{unit}",
            g(S::FrameStatsCpuNs) as f64 / 1e3 / per
        )
    });
    // The native HUD's feed (`MANGROVE_HUD=native`): its cost on the frame's
    // thread, updates sent, and the main thread's cost of a refresh.
    let hud = if g(S::HudUpdates) > 0 {
        format!(
            "; native HUD {:.2} us/{unit} on the frame's thread ({:.1} updates, {} us a refresh on the main thread, no GPU work)",
            g(S::HudCpuNs) as f64 / 1e3 / per,
            n(S::HudUpdates),
            crate::hud::main_us()
        )
    } else {
        String::new()
    };
    let line = format!(
        "mangrove-d3d12: per {unit} ({presents} presents in {secs:.1} s): {:.1} submissions of {:.1} lists, \
         {:.1} command buffers (at most {} in flight), encoders {:.1} render {:.1} compute {:.1} blit; \
         {:.0} draws, {:.0} dispatches, {:.0} copies, {:.1} recorded Metal work; indirect {:.0} on the GPU ({:.1} calls counted there, {:.1} of geometry pipelines), {:.0} read on the CPU; \
         ms: in ExecuteCommandLists {:.1}, GPU busy {:.1} (command buffers end to end {:.1}{waitsplit}); CPU waits \
         for the GPU: {}; pipelines made at a draw {:.1} ({:.1} ms), made {:.1} ({:.1} ms: conversions {:.1}, \
         Metal functions {:.1}, Metal pipeline states {:.1}), shaders converted \
         {:.1} and read from the cache {:.1}; {} failed{parted}{paced}{held}{patched}{buffers}{mtl4}{icb}{stats}{hud}",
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
        parallel::report(per, unit),
        repeat::report(per, unit, presents > 0),
    ]
    .into_iter()
    .flatten()
    {
        tracing::info!("{line}");
        eprintln!("{line}");
    }
    // The Metal 4 runs (`MANGROVE_METAL4`, D6) are one real encoder each:
    // they count here, not under compute or blit (their segments' opens
    // skip those counters).
    let encoders =
        g(S::RenderEncoders) + g(S::ComputeEncoders) + g(S::BlitEncoders) + g(S::Mtl4Runs);
    let line = timeline::line(unit, per, secs, g(S::GpuBusyNs), encoders);
    tracing::info!("{line}");
    eprintln!("{line}");
    let causes: [f64; CAUSES] =
        std::array::from_fn(|i| DISPATCH_BARRIERS[i].swap(0, Ordering::Relaxed) as f64 / per);
    let line = format!(
        "mangrove-d3d12: encoders per {unit} ordered {:?}: {:.1} resource barriers ({:.1} with a blit encoder kept open \
         across them), {:.1} fence waits ({:.2} an encoder), {:.1} joins; blit encoders opened after a blit encoder {:.1}, after compute or render work {:.1}, after none \
         open {:.1}; compute encoders after a blit encoder {:.1}, after a render pass {:.1}, after none open {:.1}; \
         memory barriers between dispatches of one encoder {:.1} (MANGROVE_D3D12_INDIRECT_SCOPE {}): behind a kernel \
         of ours {:.1}, a resource barrier {:.1}, a UAV clear {:.1}, an indirect dispatch's own {:.1}, a list's start \
         {:.1}, a barrier naming a buffer it binds {:.1}, every dispatch {:.1}; barriers of named buffers taken so \
         {:.1}, {:.1} of them with no dispatch before that bound one (MANGROVE_D3D12_NAMED_BARRIERS {}); barriers \
         taken by their states {:.1}, {:.1} of them ending the open encoder (MANGROVE_D3D12_ENCODER_ORDER exact {}); \
         resource barriers behind unordered writes {:.1} (MANGROVE_D3D12_BARRIER_SCOPE {})",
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
        causes[Cause::Named as usize],
        causes[Cause::Every as usize],
        n(S::NamedBarriers),
        n(S::NamedBarriersApart),
        if crate::named_barriers() { "on" } else { "off" },
        n(S::ExactBarriers),
        n(S::ExactEnded),
        if order::exact() { "on" } else { "off" },
        n(S::BarriersAfterWrites),
        if crate::barrier_scope() { "on" } else { "off" },
    );
    tracing::info!("{line}");
    eprintln!("{line}");
    let line = format!(
        "mangrove-d3d12: render passes per {unit}: {:.1} that only clear, {:.1} draw passes on what the clear-only pass \
         just before cleared, {:.1} on the targets of the draw pass before them again (compute between {:.1}, of it \
         only the title's dispatches with no barrier since the pass before opened {:.1}, with only transitions of \
         other textures {:.1}; copies {:.1}); the title's dispatches encoded ahead of their pass {:.1} \
         (MANGROVE_D3D12_DISPATCHES_AHEAD {}); whole textures discarded {:.1} ({:.1} of them attachments of the open \
         pass), attachments a pass need not load for a discard {:.1} (MANGROVE_D3D12_DISCARDS {}); geometry pipelines' groups worked out in {:.1} kernel runs (MANGROVE_D3D12_GROUPS_AHEAD {}), the look \
         aheads for them ended at a barrier of named resources {:.1}, at an aliasing barrier or one of every unordered \
         access {:.1}; clears taken by the next pass as its load action {:.1}, made passes that share them {:.1} \
         (MANGROVE_D3D12_CLEARS_AHEAD {}); copies that shared an open blit encoder {:.1} \
         (MANGROVE_D3D12_COPY_ENCODERS {}); copies and dispatches that left kept clears kept {:.1} and {:.1} (MANGROVE_D3D12_CLEARS_RUNS), \
         kept blit encoders ended at a barrier {:.1} (MANGROVE_D3D12_BLIT_CLOSE)",
        n(S::ClearPasses),
        n(S::PassesAfterClear),
        n(S::PassesReopened),
        n(S::ReopenedAfterCompute),
        n(S::ReopenedHoistable),
        n(S::ReopenedHoistableBeside),
        n(S::ReopenedAfterBlit),
        n(S::DispatchesHoisted),
        crate::exec::dispatches_ahead_level(),
        n(S::Discards),
        n(S::DiscardsInPass),
        n(S::DiscardLoads),
        if crate::draw::discards() { "on" } else { "off" },
        n(S::GeometryGroupRuns),
        if crate::exec::groups_ahead() {
            "on"
        } else {
            "off"
        },
        n(S::GroupsEndedByBarrier),
        n(S::GroupsEndedByEvery),
        n(S::ClearsFolded),
        n(S::ClearsMerged),
        std::env::var("MANGROVE_D3D12_CLEARS_AHEAD")
            .ok()
            .filter(|_| crate::draw::clears_ahead())
            .unwrap_or_else(|| "off".into()),
        n(S::BlitsJoined),
        std::env::var("MANGROVE_D3D12_COPY_ENCODERS")
            .ok()
            .filter(|_| order::copy_regions())
            .unwrap_or_else(|| "off".into()),
        n(S::ClearsKeptByCopy),
        n(S::ClearsKeptByDispatch),
        n(S::BlitsClosed) + n(S::BlitsClosedAtList),
    );
    tracing::info!("{line}");
    eprintln!("{line}");
    crate::g2::report(per, unit);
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
    /// Waiting for a hold's release (`MangroveRelease`) before work that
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
            "waiting for a hold's release (MangroveRelease) before work that needs the GPU done with what is held"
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
    // Its signals stay behind all work while it waits (`fencetime`).
    if fencetime::placing() {
        fencetime::queue_waits(queue, fence, value);
    }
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

/// Seconds of a stall before it is reported (`MANGROVE_D3D12_STALL_SECS`, 5
/// by default, 0: never), read each time so tests can change it.
fn stall_secs() -> u64 {
    std::env::var("MANGROVE_D3D12_STALL_SECS")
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
            .name("mangrove-d3d12 stall watch".into())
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

/// For mangrove-gpu's hang watchdog (`MANGROVE_HANG_DUMP=1`, through
/// `MangroveHangReport`): whether the encoder lock is held, a hold, each
/// lane's command buffers in flight and signals queued, then the stall
/// report of the first lane (what is encoded, pending, waited for).
pub(crate) fn hang_report() {
    let encoder = match ENCODE.try_lock() {
        Ok(_) => "free".to_string(),
        Err(std::sync::TryLockError::Poisoned(_)) => "poisoned".to_string(),
        Err(std::sync::TryLockError::WouldBlock) => format!("held ({})", phase_name()),
    };
    let lanes: Vec<String> = (0..crate::lanes::count())
        .map(|l| {
            let p = pending_of(l);
            format!(
                "lane {l}: {} command buffers in flight, {} items queued",
                p.in_flight,
                p.items.len()
            )
        })
        .collect();
    eprintln!(
        "mangrove-d3d12 (hang watchdog): the encoder lock {encoder}; hold state {}; {}",
        hold_state(),
        lanes.join("; ")
    );
    report_stall("asked by mangrove-gpu's hang watchdog", 0);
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
    let mut text = format!("mangrove-d3d12: stalled {secs} s: {why}");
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

#[cfg(test)]
mod named_tests {
    use super::Named;

    /// A barrier of named buffers waits for the next dispatch that binds
    /// one of them only where a dispatch since the last memory barrier
    /// bound it; a memory barrier forgets both; past the addresses kept,
    /// nothing is taken per buffer.
    #[test]
    fn a_named_barrier_stands_between_the_dispatches_that_bind_its_buffers() {
        let (x, y) = ((0x1000, 0x2000, 1), (0x8000, 0x9000, 2));
        let mut n = Named::default();
        // Nothing bound X: the barrier stands between nothing.
        n.bind(0x8010);
        assert!(!n.barrier(&[x]));
        assert!(!n.waits_for(0x1000) && !n.waits_for(0x8010));
        // A dispatch bound an address in X: the next one that binds X waits.
        n.bind(0x1ff8);
        assert!(n.barrier(&[x]));
        assert!(n.waits_for(0x1000) && n.waits_for(0x1fff));
        assert!(
            !n.waits_for(0x2000) && !n.waits_for(0x8010),
            "the range's end, and another buffer"
        );
        // Of two named buffers, each by itself.
        assert!(n.barrier(&[x, y]));
        assert!(n.waits_for(0x8fff));
        // A memory barrier: everything before is behind it.
        n.clear();
        assert!(!n.waits_for(0x1000) && !n.barrier(&[x, y]));
        // More addresses than are kept: no longer complete.
        for va in 0..=Named::MAX as u64 {
            n.bind(0x10_0000 + va * 8);
        }
        assert!(!n.complete());
        n.clear();
        assert!(n.complete());
    }
}
