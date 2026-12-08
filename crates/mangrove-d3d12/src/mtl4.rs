//! D6: the title's compute and copy work flies on one Metal 4 compute
//! encoder per run (`MANGROVE_METAL4=1`).
//!
//! A batch ([`super::submit::Batch`]) that has seen no render pass keeps
//! its dispatches and copies in one `MTL4ComputeCommandEncoder` instead of
//! opening a Metal 3 compute or blit encoder per dispatch and copy: the
//! chains the D3D12 side already builds go into the run's encoder (as
//! winemetal's own commands, walked by `mangrovemsc-unix`'s `mtl4`), the
//! encoder fence waits and updates stay `MTLFence` commands in those
//! chains, and the run's command buffer commits on the title queue's
//! `MTL4CommandQueue`, whose `MTLSharedEvent` tells the completion thread
//! when its work is done (`Done`'s `mtl4`).
//!
//! What stays on Metal 3 (D6's rest): everything after a batch's first
//! render pass (`Batch::saw_render`), the texture copies and the render
//! encoders themselves. The run's allocator and command buffer are one per
//! commit segment: committing ends the run's encoder and command buffer
//! and takes them into the `Done`, whose release commits and signals them
//! and whose wait and give back (`Committed::wait`, `Committed::release`)
//! the finish does once its work is done.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use mangrove_metal::{CmdBase, Mtl4Params, mtl4_op};

use super::*;

/// Whether `MANGROVE_METAL4=1`: the compute and copy work of a batch that
/// has seen no render pass flies on one Metal 4 compute encoder per run
/// ([`Run`]).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MANGROVE_METAL4").is_some_and(|v| v != "0"))
}

/// [`Mtl4Params::space`]: which encoder's commands a chain is.
pub(crate) mod space {
    /// The compute encoder's commands (`mangrove_metal::compute`).
    pub(crate) const COMPUTE: u32 = 0;
    /// The blit encoder's commands (`mangrove_metal::blit`).
    pub(crate) const BLIT: u32 = 1;
}

/// The event values signalled so far, on any queue: every run's work
/// signals its queue's event at a value no other run's waits for before
/// ([`Committed::value`]).
static NEXT: AtomicU64 = AtomicU64::new(0);

/// Each queue's last run taken: its Metal queue, its event and the value it
/// signals ([`Committed::take`]). A tile mapping waits for these on the
/// mappings' MTL4 queue ([`mapping_after_runs`]): the runs and the mappings
/// sit on two MTL4 queues, which have no order between them.
static LAST_RUNS: Mutex<Vec<(Handle, Handle, u64)>> = Mutex::new(Vec::new());

/// A Metal 3 command buffer of Metal queue `queue`, just begun, waits for
/// every run taken on that queue so far to be done (D6): the run signals its
/// event behind its work, and a Metal 3 encoder (a render pass reading what
/// a dispatch wrote) is not ordered behind a Metal 4 command buffer by the
/// encoders' fences alone.
pub(crate) fn wait_for_runs(gpu: &Gpu, queue: Handle, cmdbuf: Handle) {
    if !enabled() {
        return;
    }
    let Some(events) = gpu.wm.events.as_ref() else {
        return;
    };
    let runs = LAST_RUNS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for (q, event, value) in runs {
        if q == queue {
            // SAFETY: a winemetal call on our open command buffer, no
            // encoder open; the run queue's live event.
            unsafe { (events.MTLCommandBuffer_encodeWaitForEvent)(cmdbuf, event, value) };
        }
    }
}

/// Before a tile mapping is asked for: the mappings' MTL4 queue waits for
/// every run taken so far to be done, so that the pages change only behind
/// the work before them (D6). Nothing with the switch off.
pub(crate) fn mapping_after_runs(gpu: &Gpu) {
    if !enabled() {
        return;
    }
    let Some(msc) = gpu.msc else {
        return;
    };
    let runs = LAST_RUNS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for (_, event, value) in runs {
        let mut p = Mtl4Params::new(mtl4_op::TILES_WAIT);
        p.queue = gpu.queue;
        p.event = event;
        p.value = value;
        // SAFETY: our live queue and the run queue's live event.
        if let Err(why) = unsafe { msc.mtl4(&mut p) } {
            failed(&format!("mapping after runs: {}", why));
        }
    }
}

/// Queue waits on the GPU for fences only the CPU signals, not reached yet
/// (`MangroveQueueWaitCpu`, `lanes::wait_cpu`): the fence and the value.
/// The wait is an event wait in a Metal 3 command buffer and an encoder
/// behind the lane's chain; a Metal 4 run is not ordered behind it by the
/// chain's fences, so while any is pending the batches begun keep their
/// work on Metal 3 ([`cpu_waits_pending`]).
static CPU_WAITS: Mutex<Vec<(ID3D12Fence, u64)>> = Mutex::new(Vec::new());

/// Whether [`CPU_WAITS`] may hold a wait not reached yet (read without the
/// lock on every batch).
static CPU_WAITING: AtomicBool = AtomicBool::new(false);

/// A queue's work from now on waits on the GPU for `fence` to reach `value`
/// (the CPU signals it): batches keep their work on Metal 3 until it has.
pub(crate) fn hold_runs_for(fence: &ID3D12Fence, value: u64) {
    if !enabled() {
        return;
    }
    let mut waits = CPU_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    waits.push((fence.clone(), value));
    CPU_WAITING.store(true, Ordering::Release);
}

/// Whether a queue's wait for a CPU-signalled fence is not reached yet
/// ([`hold_runs_for`]): a batch begun now keeps its work on Metal 3.
pub(crate) fn cpu_waits_pending() -> bool {
    if !CPU_WAITING.load(Ordering::Acquire) {
        return false;
    }
    let mut waits = CPU_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    waits.retain(|(fence, value)| {
        fence
            .cast_object_ref::<Fence>()
            .is_ok_and(|f| f.value.lock().unwrap_or_else(|e| e.into_inner()).0 < *value)
    });
    let pending = !waits.is_empty();
    if !pending {
        CPU_WAITING.store(false, Ordering::Release);
    }
    pending
}

/// Whether the Metal 4 run was told about once (its failure keeps the
/// batch's work on Metal 3, told once like a `stub`).
static TOLD: AtomicBool = AtomicBool::new(false);

fn failed(why: &str) {
    if !TOLD.swap(true, Ordering::Relaxed) {
        eprintln!("mangrove-d3d12: the Metal 4 run failed, its work stays on Metal 3 ({why})");
    }
}

/// One run: a title queue's Metal 4 objects and the batch's open command
/// buffer and encoder over them ([`super::submit::Batch::mtl4`]). The
/// queue's `MTL4CommandQueue` and event are made on first use and kept per
/// queue by `mangrovemsc-unix`; the allocator, the command buffer and the
/// encoder are the run's own.
pub(crate) struct Run {
    device: Handle,
    /// The Metal queue the run's MTL4 queue and event belong to.
    queue: Handle,
    /// The queue's lane (`lanes`), whose residency set the command buffer
    /// takes.
    lane: usize,
    mtl4: Handle,
    event: Handle,
    /// The run's allocator: one per command buffer (a committed buffer's
    /// memory is its own until it is done), 0 between segments.
    allocator: Handle,
    cmdbuf: Handle,
    encoder: Handle,
    /// Whether the open encoder took any commands (a segment with none is
    /// not committed: its command buffer is given back at once).
    dirty: bool,
    /// The event value the queue's next commit's work must be reached
    /// behind ([`Committed::waited`]), 0 where nothing was signalled yet.
    value: u64,
}

impl Run {
    /// A run on `gpu`'s queue `queue` (lane `lane`'s, whose residency set
    /// the command buffer takes). None where the converter has no Metal 4
    /// call or an op fails: the batch keeps its work on Metal 3.
    pub(crate) fn begin(gpu: &Gpu, queue: Handle, lane: usize) -> Option<Run> {
        let msc = gpu.msc?;
        if !msc.has_mtl4() {
            return None;
        }
        let mut p = Mtl4Params::new(mtl4_op::QUEUE);
        p.device = gpu.device;
        p.queue = queue;
        // SAFETY: the device and the queue are live.
        if let Err(why) = unsafe { msc.mtl4(&mut p) } {
            failed(&format!("queue: {}", why));
            return None;
        }
        let (mtl4, event) = (p.mtl4, p.event);
        let mut p = Mtl4Params::new(mtl4_op::ALLOC);
        p.device = gpu.device;
        // SAFETY: as above.
        if let Err(why) = unsafe { msc.mtl4(&mut p) } {
            failed(&format!("alloc: {}", why));
            return None;
        }
        let allocator = p.allocator;
        // What the batch's chains have made since the last flush (argument
        // buffers' chunks, among them) waits in the pending set, and the
        // command buffer takes the set as it is when it begins: flush what
        // is pending now. [`Run::encode`] flushes again before every chain,
        // because a chain's chunk is made after this run begins.
        if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
            eprintln!("mtl4: run begin, {} pending", residency::pending_len());
        }
        if residency::pending_len() != 0 {
            residency::flush(gpu);
        }
        let mut p = Mtl4Params::new(mtl4_op::BEGIN);
        p.device = gpu.device;
        p.mtl4 = mtl4;
        p.allocator = allocator;
        p.residency = residency::set_of(lane);
        p.residency_b = residency::tiles_set();
        // SAFETY: as above; the command buffer and the encoder come back.
        match unsafe { msc.mtl4(&mut p) } {
            Ok(()) => Some(Run {
                device: gpu.device,
                queue,
                lane,
                mtl4,
                event,
                allocator,
                cmdbuf: p.cmdbuf,
                encoder: p.encoder,
                dirty: false,
                value: 0,
            }),
            Err(why) => {
                failed(&format!("begin: {}", why));
                let mut p = Mtl4Params::new(mtl4_op::RELEASE);
                p.release = allocator;
                // SAFETY: the allocator is live until given back here.
                let _ = unsafe { msc.mtl4(&mut p) };
                None
            }
        }
    }

    /// Whether the run's open command buffer took commands.
    pub(crate) fn has_work(&self) -> bool {
        self.cmdbuf != 0 && self.dirty
    }

    /// The run's open encoder (0 where none is open).
    pub(crate) fn encoder(&self) -> Handle {
        self.encoder
    }

    /// The run's open encoder, and whether it was begun now (a new commit
    /// segment: the batch counts it). None where the encoder could not be
    /// begun.
    pub(crate) fn encoder_for(&mut self, gpu: &Gpu) -> Option<(Handle, bool)> {
        if self.encoder != 0 {
            return Some((self.encoder, false));
        }
        let msc = gpu.msc?;
        if self.allocator == 0 {
            let mut p = Mtl4Params::new(mtl4_op::ALLOC);
            p.device = self.device;
            // SAFETY: the device is live.
            if let Err(why) = unsafe { msc.mtl4(&mut p) } {
                failed(&format!("alloc: {}", why));
                return None;
            }
            self.allocator = p.allocator;
        }
        // As in [`Run::begin`]: what the chains made since the last flush
        // is in the sets before the command buffer takes them.
        if residency::pending_len() != 0 {
            residency::flush(gpu);
        }
        let mut p = Mtl4Params::new(mtl4_op::BEGIN);
        p.device = self.device;
        p.mtl4 = self.mtl4;
        p.allocator = self.allocator;
        p.residency = residency::set_of(self.lane);
        p.residency_b = residency::tiles_set();
        // SAFETY: as above.
        match unsafe { msc.mtl4(&mut p) } {
            Ok(()) => {
                self.cmdbuf = p.cmdbuf;
                self.encoder = p.encoder;
                self.dirty = false;
                Some((self.encoder, true))
            }
            Err(why) => {
                failed(&format!("begin: {}", why));
                // The batch keeps its work on Metal 3 for good: the run is
                // done, so its allocator goes back with it.
                if self.allocator != 0 {
                    let mut p = Mtl4Params::new(mtl4_op::RELEASE);
                    p.release = self.allocator;
                    // SAFETY: the allocator is live until given back here.
                    let _ = unsafe { msc.mtl4(&mut p) };
                    self.allocator = 0;
                }
                None
            }
        }
    }
    /// Gives the open encoder a chain of `space`'s kind: the commands the
    /// batch built for a compute or blit encoder (D6: they fly on the one
    /// Metal 4 encoder).
    pub(crate) fn encode(&mut self, gpu: &Gpu, space: u32, head: *const CmdBase) {
        let Some(msc) = gpu.msc else {
            return;
        };
        if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
            eprintln!(
                "mtl4: encode (space {}, pending {})",
                space,
                residency::pending_len()
            );
        }
        // As in [`Run::begin`]: a chain's argument-buffer chunk made after
        // the run began waits in the pending set. Flush it now — the command
        // buffer takes this same set and commits only later, so the chunk is
        // resident for these commands.
        if residency::pending_len() != 0 {
            residency::flush(gpu);
        }
        let mut p = Mtl4Params::new(mtl4_op::ENCODE);
        p.encoder = self.encoder;
        p.space = space;
        p.cmds = head.cast::<std::ffi::c_void>();
        // SAFETY: the chain and what it points to live until the call
        // returns, as a winemetal `encodeCommands` takes them.
        if let Err(why) = unsafe { msc.mtl4(&mut p) } {
            failed(&format!("encode: {}", why));
        }
        self.dirty = true;
    }

    /// Ends the encoder and the command buffer (the fence updates are in
    /// the chains already); both go to 0.
    fn end(&mut self, gpu: &Gpu) {
        if self.encoder == 0 && self.cmdbuf == 0 {
            return;
        }
        let Some(msc) = gpu.msc else {
            self.cmdbuf = 0;
            self.encoder = 0;
            return;
        };
        let mut p = Mtl4Params::new(mtl4_op::END);
        p.encoder = self.encoder;
        p.cmdbuf = self.cmdbuf;
        // SAFETY: the encoder and the command buffer are live.
        if let Err(why) = unsafe { msc.mtl4(&mut p) } {
            failed(&format!("end: {}", why));
        }
        self.cmdbuf = 0;
        self.encoder = 0;
    }
}

/// A run's committed command buffer and the queue objects it takes with
/// it: `Done` holds it, its release commits and signals it, its wait
/// blocks until the queue's event says its work is done and its give back
/// lets the command buffer and its allocator go.
pub(crate) struct Committed {
    mtl4: Handle,
    event: Handle,
    cmdbuf: Handle,
    allocator: Handle,
    /// The event value the commit's work signals.
    value: u64,
    /// The value the queue waits for before the commit's work (the run's
    /// own previous signal, 0 where there was none).
    waited: u64,
    /// The tiles event value the commit's work waits for, as the last
    /// mapping recorded before it set it ([`tiles::reserved::last_signal`],
    /// 0 where there was none).
    tiles: u64,
    /// The Metal queue whose tile mappings the run is ordered against.
    tiles_queue: Handle,
}

impl Committed {
    /// Ends the run's open encoder and command buffer (if any) and takes
    /// them, with the queue's objects, out of `run`: None where the run
    /// holds nothing to commit (a segment that took no commands gives its
    /// command buffer back at once, its allocator serving the next).
    pub(crate) fn take(run: &mut Run, gpu: &Gpu) -> Option<Committed> {
        if run.cmdbuf == 0 {
            return None;
        }
        if !run.dirty {
            if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
                eprintln!(
                    "mtl4: take, nothing encoded: cmdbuf {} given back",
                    run.cmdbuf
                );
            }
            let cmdbuf = run.cmdbuf;
            run.end(gpu);
            if let Some(msc) = gpu.msc {
                let mut p = Mtl4Params::new(mtl4_op::RELEASE);
                p.release = cmdbuf;
                // SAFETY: the command buffer is live until given back.
                let _ = unsafe { msc.mtl4(&mut p) };
            }
            return None;
        }
        // The command buffer's handle is taken before `end` lets it go: the
        // end ends it and zeroes the run's handle.
        let cmdbuf = run.cmdbuf;
        run.end(gpu);
        let value = NEXT.fetch_add(1, Ordering::Relaxed) + 1;
        if std::env::var_os("MANGROVE_MTL4_TRACE").is_some() {
            eprintln!(
                "mtl4: take (cmdbuf {}, value {}, waited {})",
                cmdbuf, value, run.value
            );
        }
        let committed = Committed {
            mtl4: run.mtl4,
            event: run.event,
            cmdbuf,
            allocator: std::mem::take(&mut run.allocator),
            value,
            waited: run.value,
            tiles: crate::tiles::reserved::last_signal(),
            tiles_queue: gpu.queue,
        };
        {
            let mut last = LAST_RUNS.lock().unwrap_or_else(|e| e.into_inner());
            match last.iter_mut().find(|(_, event, _)| *event == run.event) {
                Some(e) => e.2 = value,
                None => last.push((run.queue, run.event, value)),
            }
        }
        run.value = value;
        run.dirty = false;
        Some(committed)
    }

    /// Commits the command buffer on the queue (the queue reaches its own
    /// previous signal's value first, ordering the runs of one queue) and
    /// signals the queue's event at `value`.
    pub(crate) fn commit(&self, gpu: &Gpu) {
        let Some(msc) = gpu.msc else {
            return;
        };
        if self.tiles != 0 {
            // Behind the tile mapping that set the pages this work reads.
            let mut p = Mtl4Params::new(mtl4_op::WAIT_TILES);
            p.mtl4 = self.mtl4;
            p.queue = self.tiles_queue;
            p.value = self.tiles;
            // SAFETY: the run's queue and our live queue.
            if let Err(why) = unsafe { msc.mtl4(&mut p) } {
                failed(&format!("wait for tiles: {}", why));
            }
        }
        let mut p = Mtl4Params::new(mtl4_op::COMMIT);
        p.mtl4 = self.mtl4;
        p.event = self.event;
        p.cmdbuf = self.cmdbuf;
        p.value = self.waited;
        // SAFETY: the queue and the command buffer are live until the
        // commit takes them.
        if let Err(why) = unsafe { msc.mtl4(&mut p) } {
            failed(&format!("commit: {}", why));
        }
        let mut p = Mtl4Params::new(mtl4_op::SIGNAL);
        p.mtl4 = self.mtl4;
        p.event = self.event;
        p.value = self.value;
        // SAFETY: as above.
        if let Err(why) = unsafe { msc.mtl4(&mut p) } {
            failed(&format!("signal: {}", why));
        }
    }

    /// Waits for the commit's work (the queue's event at `value`, as
    /// `waitUntilCompleted` does for a command buffer).
    pub(crate) fn wait(&self, gpu: &Gpu) {
        let Some(msc) = gpu.msc else {
            return;
        };
        let mut p = Mtl4Params::new(mtl4_op::WAIT);
        p.event = self.event;
        p.value = self.value;
        p.timeout_ms = 10_000;
        // SAFETY: the event is live; the wait slices so a stuck queue is
        // told instead of silent for good.
        while unsafe { msc.mtl4(&mut p) }.is_err() {
            eprintln!("mangrove-d3d12: a Metal 4 run's work is late (its event stayed behind)");
        }
    }

    /// Gives the command buffer and its allocator back, after their work.
    pub(crate) fn release(&self, gpu: &Gpu) {
        let Some(msc) = gpu.msc else {
            return;
        };
        for h in [self.cmdbuf, self.allocator] {
            let mut p = Mtl4Params::new(mtl4_op::RELEASE);
            p.release = h;
            // SAFETY: both are live until given back here.
            let _ = unsafe { msc.mtl4(&mut p) };
        }
    }
}
