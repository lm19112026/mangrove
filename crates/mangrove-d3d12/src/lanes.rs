//! A second Metal queue for D3D12 compute queues (`MANGROVE_ASYNC_QUEUE=1`,
//! off by default).
//!
//! Without the switch every queue encodes into our one `MTLCommandQueue`,
//! each encoder behind the one before (`order`), and `ID3D12CommandQueue::Wait`
//! does nothing on the GPU: the work of all queues runs in the order it was
//! submitted. With it, a queue made as `D3D12_COMMAND_LIST_TYPE_COMPUTE`
//! encodes into a lane of its own, lane 1: a second Metal queue with
//! everything the first has per queue:
//!
//! - its own fence chain (an `MTLFence` orders encoders of one queue only;
//!   `order` keeps an order per lane);
//! - its own residency sets, kept as the first's (`residency`);
//! - the tiles event mangrovemsc keeps per queue (`tiles::reserved`).
//!
//! Between lanes, D3D12's fences hold on the GPU. A fence a queue of another
//! lane waits for gets an `MTLSharedEvent` ([`Fence::gpu`]): every queue
//! signal of the fence from then on is also a signal of the event behind
//! the lane's work so far, and a CPU signal or a queue signal reached on the
//! CPU sets it too (never down). A queue's `Wait` for a value not reached
//! yet, of a fence a queue of the other lane signalled last, is a wait for
//! the event at the head of its lane's next command buffer, followed by an
//! encoder behind the lane's chain, so all of the lane's later work waits
//! for it. Any other wait stays as without the switch (nothing on the GPU):
//! for a fence last signalled by a queue of the same lane, that lane runs
//! its work in submission order (waiting there on the GPU for a value its
//! own later work signals would never end); for one only the CPU signals,
//! or nothing yet, nothing tells which lane signals it next.
//!
//! What orders work of every queue (a tile mapping, a write of a
//! shader-visible heap at a submission's head) orders both lanes: the work
//! before it on the other lane is done first ([`Marker`]), and the other
//! lane's later work waits for it.
//!
//! Encoding and committing still hold the one encoder lock (`submit::lock`).
//! Each lane has a completion thread of its own, which takes the lane's
//! command buffers in the order they were committed: a queue's signal is
//! reached on the CPU once its lane's work before it is done (a fence's
//! event set there wakes the other lane's waits without anything of that
//! lane in between). Tickets (`submit::ticket`, what a release waits for)
//! count command buffers of both lanes: one is done once every lane has
//! done all it sent before.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// Lanes at most: the first queue's and the compute queues'.
pub(crate) const LANES: usize = 2;

/// Whether compute queues get a lane of their own (`MANGROVE_ASYNC_QUEUE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MANGROVE_ASYNC_QUEUE").is_ok_and(|v| v == "1");
        if on {
            tracing::info!("mangrove-d3d12: compute queues encode into a second Metal queue (MANGROVE_ASYNC_QUEUE=1)");
            eprintln!("mangrove-d3d12: compute queues encode into a second Metal queue (MANGROVE_ASYNC_QUEUE=1)");
        }
        on
    })
}

/// A lane's own: its Metal queue, the fence its encoders wait for and update,
/// and an event it signals behind its work for the other lane ([`Marker`]).
pub(crate) struct Lane {
    pub queue: Handle,
    pub chain: Handle,
    pub event: Handle,
    /// The last value asked of `event`.
    next: AtomicU64,
}

// SAFETY: Metal queues, fences and events may be used from any thread.
unsafe impl Send for Lane {}
// SAFETY: as above.
unsafe impl Sync for Lane {}

/// Lane 1, once a compute queue made it (`None` where it could not be).
static SECOND: OnceLock<Option<Lane>> = OnceLock::new();

/// The event lane 0 signals behind its work for lane 1, made with lane 1.
static FIRST_EVENT: OnceLock<(Handle, AtomicU64)> = OnceLock::new();

/// Makes lane 1 if it is not made yet: whether it is there.
pub(crate) fn make(gpu: &'static Gpu) -> bool {
    SECOND
        .get_or_init(|| {
            let events = gpu.wm.events.as_ref()?;
            // SAFETY: winemetal calls on our device.
            let lane = unsafe {
                let queue = (gpu.wm.MTLDevice_newCommandQueue)(gpu.device, crate::queue_depth());
                let chain = (gpu.wm.MTLDevice_newFence)(gpu.device);
                let event = (events.MTLDevice_newSharedEvent)(gpu.device);
                let first = (events.MTLDevice_newSharedEvent)(gpu.device);
                if queue == 0 || chain == 0 || event == 0 || first == 0 || submit::fence(gpu) == 0 {
                    eprintln!("mangrove-d3d12: no second Metal queue (MANGROVE_ASYNC_QUEUE): compute queues share the first");
                    return None;
                }
                let _ = FIRST_EVENT.set((first, AtomicU64::new(0)));
                Lane {
                    queue,
                    chain,
                    event,
                    next: AtomicU64::new(0),
                }
            };
            // The zero tiles the arena's holes show, resident there too.
            tiles::reserved::prime_zeros(gpu, lane.queue);
            tracing::info!("mangrove-d3d12: a second Metal queue for compute queues");
            eprintln!("mangrove-d3d12: a second Metal queue for compute queues (MANGROVE_ASYNC_QUEUE=1)");
            Some(lane)
        })
        .is_some()
}

/// Lane 1, where it was made.
pub(crate) fn second() -> Option<&'static Lane> {
    SECOND.get().and_then(Option::as_ref)
}

/// Whether there is a second lane.
pub(crate) fn active() -> bool {
    second().is_some()
}

/// The lanes there are.
pub(crate) fn count() -> usize {
    if active() { 2 } else { 1 }
}

/// Lane `lane`'s Metal queue.
pub(crate) fn metal_queue(gpu: &Gpu, lane: usize) -> Handle {
    match (lane, second()) {
        (1, Some(l)) => l.queue,
        _ => gpu.queue,
    }
}

/// The fence lane `lane`'s encoders wait for at their start and update at
/// their end (`order`'s chain).
pub(crate) fn chain(gpu: &Gpu, lane: usize) -> Handle {
    match (lane, second()) {
        (1, Some(l)) => l.chain,
        _ => submit::fence(gpu),
    }
}

/// Lane `lane`'s event and the next value to signal on it.
fn next_marker(lane: usize) -> Option<(Handle, u64)> {
    match lane {
        1 => second().map(|l| (l.event, l.next.fetch_add(1, Ordering::Relaxed) + 1)),
        _ => FIRST_EVENT
            .get()
            .map(|(e, n)| (*e, n.fetch_add(1, Ordering::Relaxed) + 1)),
    }
}

/// Where a lane's work so far is done: its event at that value.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Marker {
    pub event: Handle,
    pub value: u64,
}

/// The lanes other than `lane`.
pub(crate) fn others(lane: usize) -> impl Iterator<Item = usize> {
    (0..count()).filter(move |&l| l != lane)
}

/// Encodes into `cmdbuf` of lane `lane` (no encoder open) a signal of the
/// lane's event once every encoder of the lane before it is done: an
/// encoder behind the lane's chain, then the signal. The marker it sets.
/// Under the encoder lock.
pub(crate) fn encode_marker(
    gpu: &Gpu,
    lane: usize,
    cmdbuf: Handle,
    chain: Handle,
) -> Option<Marker> {
    let events = gpu.wm.events.as_ref()?;
    let (event, value) = next_marker(lane)?;
    submit::fence_encoder(gpu, cmdbuf, chain);
    // SAFETY: a winemetal call on our open command buffer, no encoder open.
    unsafe { (events.MTLCommandBuffer_encodeSignalEvent)(cmdbuf, event, value) };
    submit::add(submit::S::LaneMarkers, 1);
    Some(Marker { event, value })
}

/// Encodes into `cmdbuf` (no encoder open) a wait for `marker`, then an
/// encoder behind it that updates `chain`: every later encoder of the lane
/// waits for the marker. Under the encoder lock.
pub(crate) fn encode_wait(gpu: &Gpu, cmdbuf: Handle, chain: Handle, event: Handle, value: u64) {
    let Some(events) = gpu.wm.events.as_ref() else {
        return;
    };
    // SAFETY: a winemetal call on our open command buffer, no encoder open.
    unsafe { events.encode_wait(cmdbuf, event, value) };
    submit::fence_encoder(gpu, cmdbuf, chain);
    submit::add(submit::S::LaneWaits, 1);
}

/// A marker behind everything committed so far on each lane other than
/// `lane`, each in a command buffer of its own on that lane. Under the
/// encoder lock (a `Batch` of `lane` holds it).
pub(crate) fn mark_others(gpu: &'static Gpu, lane: usize) -> Vec<Marker> {
    others(lane)
        .filter_map(|o| {
            let mut marker = None;
            submit::side_buffer(gpu, o, |cmdbuf, chain| {
                marker = encode_marker(gpu, o, cmdbuf, chain);
            });
            marker
        })
        .collect()
}

/// Each lane other than `lane` waits for `event` to reach `value` before its
/// later work, in a command buffer of its own. Under the encoder lock.
pub(crate) fn others_wait(gpu: &'static Gpu, lane: usize, event: Handle, value: u64) {
    for o in others(lane) {
        submit::side_buffer(gpu, o, |cmdbuf, chain| {
            encode_wait(gpu, cmdbuf, chain, event, value)
        });
    }
}

/// The GPU's side of a D3D12 fence between lanes ([`Fence::gpu`]).
#[derive(Default)]
pub(crate) struct FenceGpu {
    /// The event that mirrors the fence on the GPU (0: none yet), made by
    /// the first wait for it from another lane than its signaller's.
    pub event: Handle,
    /// The lane of the queue that signalled the fence last (`None`: the CPU
    /// signalled it last, or nothing did).
    pub last_lane: Option<u8>,
}

impl Fence {
    fn gpu_side(&self) -> std::sync::MutexGuard<'_, FenceGpu> {
        self.gpu.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The fence reached `value` on the CPU (a queue's signal whose event
    /// signal was not encoded, or the CPU's own): its event follows, never
    /// going down.
    pub(crate) fn event_follows(&self, value: u64) {
        let g = self.gpu_side();
        if g.event == 0 {
            return;
        }
        let Some(events) = gpu().and_then(|g| g.wm.events.as_ref()) else {
            return;
        };
        // SAFETY: winemetal calls on our live event.
        unsafe {
            if (events.MTLSharedEvent_signaledValue)(g.event) < value {
                (events.MTLSharedEvent_signalValue)(g.event, value);
            }
        }
    }

    /// The CPU signalled it (`ID3D12Fence::Signal`).
    pub(crate) fn signalled_by_cpu(&self) {
        self.gpu_side().last_lane = None;
    }
}

/// `ID3D12CommandQueue::Signal` of `fence` to `value` on the queue at
/// `queue` (its address) of lane `lane`, with a second lane: where the fence
/// has an event, a command buffer of the lane signals it behind the lane's
/// work so far; then the signal is reached on the CPU as without lanes
/// (`submit::signal`), which sets the event where it was not encoded. Under
/// the encoder lock, so a wait that makes the event meanwhile sees either
/// the encoded signal or this one reached on the CPU ahead of it.
pub(crate) fn signal(
    gpu: &'static Gpu,
    lane: usize,
    queue: usize,
    fence: &ID3D12Fence,
    value: u64,
) -> windows_core::Result<()> {
    let f = fence.cast_object_ref::<Fence>()?;
    let mut batch = submit::Batch::on_lane(gpu, queue, 0, lane);
    let event = {
        let mut g = f.gpu_side();
        g.last_lane = Some(lane as u8);
        g.event
    };
    let mut encoded = false;
    if event != 0
        && let Some(events) = gpu.wm.events.as_ref()
    {
        batch.metal(None, |cmdbuf, chain| {
            submit::fence_encoder(gpu, cmdbuf, chain);
            // SAFETY: a winemetal call on our open command buffer, no
            // encoder open; the event is the fence's, live while it is.
            unsafe { (events.MTLCommandBuffer_encodeSignalEvent)(cmdbuf, event, value) };
            encoded = true;
        });
        submit::add(submit::S::LaneSignals, 1);
    }
    // Committed before the CPU's reach is queued behind it.
    batch.commit();
    let reached = submit::signal_from(queue, fence, value, encoded, lane);
    drop(batch);
    reached
}

/// `ID3D12CommandQueue::Wait` for `value` of `fence` on the queue at `queue`
/// of lane `lane`, with a second lane: whether it waits on the GPU (else the
/// caller does as without lanes). It does where the fence has not reached
/// the value and was last signalled by a queue of the other lane: the
/// fence's event is made (at the value the fence has reached), and the
/// lane's next command buffer waits for it.
pub(crate) fn wait(
    gpu: &'static Gpu,
    lane: usize,
    queue: usize,
    fence: &ID3D12Fence,
    value: u64,
) -> windows_core::Result<bool> {
    let f = fence.cast_object_ref::<Fence>()?;
    let Some(events) = gpu.wm.events.as_ref() else {
        return Ok(false);
    };
    let mut batch = submit::Batch::on_lane(gpu, queue, 0, lane);
    let event = {
        let mut g = f.gpu_side();
        if g.last_lane.is_none_or(|l| usize::from(l) == lane) {
            return Ok(false);
        }
        if g.event == 0 {
            // SAFETY: a winemetal call on our device; the event is the
            // fence's from now on, released with it.
            let e = unsafe { (events.MTLDevice_newSharedEvent)(gpu.device) };
            if e == 0 {
                return Ok(false);
            }
            // What the fence reached so far (a reach meanwhile sets the
            // event once this lock is let go).
            let reached = f.value.lock().unwrap_or_else(|e| e.into_inner()).0;
            // SAFETY: our new event.
            unsafe { (events.MTLSharedEvent_signalValue)(e, reached) };
            g.event = e;
        }
        g.event
    };
    if f.value.lock().unwrap_or_else(|e| e.into_inner()).0 >= value {
        return Ok(true);
    }
    // The lane's Metal 4 runs are on a queue of their own: they wait too.
    crate::mtl4::hold_runs_for_event(metal_queue(gpu, lane), event, value);
    batch.metal(None, |cmdbuf, chain| {
        encode_wait(gpu, cmdbuf, chain, event, value)
    });
    submit::add(submit::S::LaneFenceWaits, 1);
    drop(batch);
    Ok(true)
}

/// `MangroveQueueWaitCpu`: the queue at `queue` (its address) of lane
/// `lane` waits on the GPU until `fence` reaches `value`, for a fence only
/// the CPU signals (`ID3D12Fence::Signal`), on every lane count. Ok(true)
/// where the wait holds on the GPU (or the fence has reached the value);
/// Ok(false) where it cannot (no shared events, or work waited for piece by
/// piece): the caller waits on the CPU instead.
///
/// The fence's event is made as for a wait between lanes ([`wait`]), at the
/// value the fence has reached; the CPU's signals set it from then on
/// (`Fence::event_follows`). The lane's next command buffer waits for the
/// event, then an encoder behind the lane's chain, so every later encoder
/// of the lane waits for it. A Metal 4 run is not ordered behind that wait
/// by the chain's fences, so batches keep their work on Metal 3 until the
/// fence reached the value ([`mtl4::hold_runs_for`]).
pub(crate) fn wait_cpu(
    gpu: &'static Gpu,
    lane: usize,
    queue: usize,
    fence: &ID3D12Fence,
    value: u64,
) -> windows_core::Result<bool> {
    let f = fence.cast_object_ref::<Fence>()?;
    let Some(events) = gpu.wm.events.as_ref() else {
        return Ok(false);
    };
    if submit::sync() || submit::fence(gpu) == 0 {
        return Ok(false);
    }
    let mut batch = submit::Batch::on_lane(gpu, queue, 0, lane);
    let event = {
        let mut g = f.gpu_side();
        if g.event == 0 {
            // SAFETY: a winemetal call on our device; the event is the
            // fence's from now on, released with it.
            let e = unsafe { (events.MTLDevice_newSharedEvent)(gpu.device) };
            if e == 0 {
                return Ok(false);
            }
            // What the fence reached so far (a signal meanwhile sets the
            // event once this lock is let go).
            let reached = f.value.lock().unwrap_or_else(|e| e.into_inner()).0;
            // SAFETY: our new event.
            unsafe { (events.MTLSharedEvent_signalValue)(e, reached) };
            g.event = e;
        }
        g.event
    };
    if f.value.lock().unwrap_or_else(|e| e.into_inner()).0 >= value {
        return Ok(true);
    }
    crate::mtl4::hold_runs_for(fence, value);
    batch.cpu_wait = true;
    batch.metal(None, |cmdbuf, chain| {
        encode_wait(gpu, cmdbuf, chain, event, value)
    });
    submit::add(submit::S::CpuFenceWaits, 1);
    drop(batch);
    submit::queue_wait(queue, fence, value);
    Ok(true)
}

impl Drop for Fence {
    fn drop(&mut self) {
        let event = self.gpu.get_mut().map_or(0, |g| g.event);
        if event != 0
            && let Some(gpu) = gpu()
        {
            mangrove_metal::shutdown_signal::forget_event(event);
            // SAFETY: our event, released once; work that waits for it or
            // signals it keeps it (Metal retains what command buffers name).
            unsafe { (gpu.wm.NSObject_release)(event) };
        }
    }
}
