//! A second Metal queue for D3D12 compute queues (`TARPON_ASYNC_QUEUE=1`,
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
//! - the tiles event tarponmsc keeps per queue (`tiles::reserved`).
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

/// Lanes at most: the first queue's, the compute queues', and the staging
/// lane's ([`STAGING`]).
pub(crate) const LANES: usize = 3;

/// The staging lane (`TARPON_STAGING_LANE=1`, [`staging_wanted`]): a third
/// Metal queue for tarpon-gpu's texture staging copies. It takes part in no
/// ordering between lanes (it is in no [`others`], no marker, no lane-wide
/// wait): a flight's wait for a landing, held on the other lanes, cannot
/// stand ahead of the copies that landing waits for.
pub(crate) const STAGING: usize = 2;

/// Whether compute queues get a lane of their own (`TARPON_ASYNC_QUEUE=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_ASYNC_QUEUE").is_ok_and(|v| v == "1");
        if on {
            tracing::info!("tarpon-d3d12: compute queues encode into a second Metal queue (TARPON_ASYNC_QUEUE=1)");
            eprintln!("tarpon-d3d12: compute queues encode into a second Metal queue (TARPON_ASYNC_QUEUE=1)");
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

/// The staging lane, once made (`None` where it could not be).
static THIRD: OnceLock<Option<Lane>> = OnceLock::new();

/// `TARPON_STAGING_LANE=1` (off by default; needs `TARPON_ASYNC_QUEUE=1`):
/// a compute queue made with `D3D12_COMMAND_QUEUE_PRIORITY_HIGH` gets the
/// staging lane ([`STAGING`]), tarpon-gpu's staging queue asks for it.
pub(crate) fn staging_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on() && std::env::var("TARPON_STAGING_LANE").is_ok_and(|v| v == "1");
        if on {
            tracing::info!("tarpon-d3d12: staging copies get a third Metal queue (TARPON_STAGING_LANE=1)");
            eprintln!("tarpon-d3d12: staging copies get a third Metal queue (TARPON_STAGING_LANE=1)");
        }
        on
    })
}

/// `TARPON_STAGING_LANE_EAGER=1` (diagnostic): the staging lane and its
/// residency sets are made with the compute lane, at the start, not at the
/// first staging copy while the title's work is in flight.
pub(crate) fn staging_eager() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| staging_on() && std::env::var("TARPON_STAGING_LANE_EAGER").is_ok_and(|v| v == "1"))
}

/// Whether a queue of this description gets the staging lane: the switch is
/// on and it is a compute queue of high priority.
pub(crate) fn staging_wanted(desc: &D3D12_COMMAND_QUEUE_DESC) -> bool {
    wants_staging(desc, staging_on())
}

fn wants_staging(desc: &D3D12_COMMAND_QUEUE_DESC, on: bool) -> bool {
    on && desc.Type == D3D12_COMMAND_LIST_TYPE_COMPUTE
        && desc.Priority == D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0
}

/// Makes the staging lane if it is not made yet: whether it is there.
pub(crate) fn make_staging(gpu: &'static Gpu) -> bool {
    if !make(gpu) {
        return false;
    }
    THIRD
        .get_or_init(|| {
            // SAFETY: winemetal calls on our device.
            let lane = unsafe {
                let queue = (gpu.wm.MTLDevice_newCommandQueue)(gpu.device, crate::queue_depth());
                let chain = (gpu.wm.MTLDevice_newFence)(gpu.device);
                let event = gpu
                    .wm
                    .events
                    .as_ref()
                    .map_or(0, |e| (e.MTLDevice_newSharedEvent)(gpu.device));
                if queue == 0 || chain == 0 || event == 0 {
                    eprintln!("tarpon-d3d12: no third Metal queue (TARPON_STAGING_LANE): staging copies share the second");
                    return None;
                }
                Lane {
                    queue,
                    chain,
                    event,
                    next: AtomicU64::new(0),
                }
            };
            tiles::reserved::prime_zeros(gpu, lane.queue);
            tracing::info!("tarpon-d3d12: a third Metal queue for staging copies");
            eprintln!(
                "tarpon-d3d12: a third Metal queue for staging copies (TARPON_STAGING_LANE=1; command buffers in flight now: lane 0 {}, lane 1 {}{})",
                submit::lane_in_flight(0),
                submit::lane_in_flight(1),
                if staging_eager() { "; made at the start, TARPON_STAGING_LANE_EAGER=1" } else { "" }
            );
            Some(lane)
        })
        .is_some()
}

/// The staging lane, where it was made.
pub(crate) fn third() -> Option<&'static Lane> {
    THIRD.get().and_then(Option::as_ref)
}

/// Whether the staging lane is there.
pub(crate) fn staging_active() -> bool {
    third().is_some()
}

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
                    eprintln!("tarpon-d3d12: no second Metal queue (TARPON_ASYNC_QUEUE): compute queues share the first");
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
            tracing::info!("tarpon-d3d12: a second Metal queue for compute queues");
            eprintln!("tarpon-d3d12: a second Metal queue for compute queues (TARPON_ASYNC_QUEUE=1)");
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
    main_count() + usize::from(staging_active())
}

/// The lanes that order against each other (not the staging lane).
fn main_count() -> usize {
    if active() { 2 } else { 1 }
}

/// Lane `lane`'s Metal queue.
pub(crate) fn metal_queue(gpu: &Gpu, lane: usize) -> Handle {
    match (lane, second(), third()) {
        (STAGING, _, Some(l)) => l.queue,
        (1, Some(l), _) => l.queue,
        _ => gpu.queue,
    }
}

/// The fence lane `lane`'s encoders wait for at their start and update at
/// their end (`order`'s chain).
pub(crate) fn chain(gpu: &Gpu, lane: usize) -> Handle {
    match (lane, second(), third()) {
        (STAGING, _, Some(l)) => l.chain,
        (1, Some(l), _) => l.chain,
        _ => submit::fence(gpu),
    }
}

/// Lane `lane`'s event and the next value to signal on it.
fn next_marker(lane: usize) -> Option<(Handle, u64)> {
    match lane {
        STAGING => third().map(|l| (l.event, l.next.fetch_add(1, Ordering::Relaxed) + 1)),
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
    others_in(lane, main_count())
}

/// [`others`] with `main` lanes that order against each other.
fn others_in(lane: usize, main: usize) -> impl Iterator<Item = usize> {
    // The staging lane orders against none, and none against it.
    let n = if lane == STAGING { 0 } else { main };
    (0..n).filter(move |&l| l != lane)
}

#[cfg(test)]
mod staging_tests {
    use super::*;

    #[test]
    fn a_mapping_orders_the_staging_lane_only_with_the_gate() {
        // The staging lane is not made here: nothing to order.
        assert_eq!(mapping_lanes(0, true), Vec::<usize>::new());
        assert_eq!(mapping_lanes(0, false), Vec::<usize>::new());
    }

    #[test]
    fn the_staging_lane_orders_against_no_lane() {
        assert_eq!(others_in(STAGING, 2).count(), 0);
        assert_eq!(others_in(0, 2).collect::<Vec<_>>(), [1]);
        assert_eq!(others_in(1, 2).collect::<Vec<_>>(), [0]);
        assert_eq!(others_in(0, 1).count(), 0);
        const { assert!(STAGING < LANES) };
    }

    #[test]
    fn only_a_high_priority_compute_queue_asks_for_the_staging_lane() {
        let mut d = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert!(!wants_staging(&d, true));
        d.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0;
        assert!(wants_staging(&d, true));
        assert!(!wants_staging(&d, false));
        d.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        assert!(!wants_staging(&d, true));
    }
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
        // Lane 1 behind a queue's wait for a landing on lane 0 only
        // (`TarponQueueWaitCpuOwnLane`): the wait for work behind that wait
        // would stand ahead of the landing's staging copies on lane 1 while
        // the landing waits for them. Held back until the landing is
        // signalled, then encoded ahead of the lane's next work.
        if lane == 0 && o == 1 && own_defer(event, value) {
            continue;
        }
        submit::side_buffer(gpu, o, |cmdbuf, chain| {
            encode_wait(gpu, cmdbuf, chain, event, value)
        });
    }
}

/// A lane-1 wait held back ([`own_defer`]).
struct Deferred {
    event: Handle,
    value: u64,
    /// The landing value the wait stands behind (on lane 0).
    gate: u64,
}

/// What `TarponQueueWaitCpuOwnLane` set: the landing fence and the highest
/// value a queue waits for on lane 0 alone, and the lane-1 waits held back
/// behind it.
#[derive(Default)]
struct Own {
    fence: Option<ID3D12Fence>,
    gate: u64,
    deferred: Vec<Deferred>,
}

// SAFETY: D3D12 fences are free-threaded; Metal events too.
unsafe impl Send for Own {}

static OWN: std::sync::Mutex<Own> = std::sync::Mutex::new(Own {
    fence: None,
    gate: 0,
    deferred: Vec::new(),
});

/// Whether `fence` has reached `value` (the CPU's signals).
fn reached(fence: &ID3D12Fence, value: u64) -> bool {
    fence
        .cast_object_ref::<Fence>()
        .is_ok_and(|f| f.value.lock().unwrap_or_else(|e| e.into_inner()).0 >= value)
}

impl Own {
    fn pending(&self) -> bool {
        self.fence.as_ref().is_some_and(|f| !reached(f, self.gate))
    }
}

/// Whether a wait on lane 0 alone for `fence` can be taken: not while one
/// for another fence is pending (the gate knows one landing fence).
fn own_gate_fits(fence: &ID3D12Fence) -> bool {
    let o = OWN.lock().unwrap_or_else(|e| e.into_inner());
    !o.pending() || o.fence.as_ref().is_some_and(|f| f.as_raw() == fence.as_raw())
}

/// A queue of lane 0 now waits for `value` of `fence` on its lane alone.
/// Under the encoder lock (the wait's batch holds it), so every commit
/// after it sees the gate. [`own_gate_fits`] said yes.
fn own_gate(gpu: &'static Gpu, fence: &ID3D12Fence, value: u64) {
    if !own_pending() {
        // The last gate is reached: what it held back goes first, then the
        // gate is this fence's alone (no fences' values are mixed).
        own_flush_all(gpu);
        let mut o = OWN.lock().unwrap_or_else(|e| e.into_inner());
        o.fence = Some(fence.clone());
        o.gate = value;
    } else {
        let mut o = OWN.lock().unwrap_or_else(|e| e.into_inner());
        o.gate = o.gate.max(value);
    }
    submit::add(submit::S::OwnLaneWaits, 1);
}

/// Encodes every lane-1 wait held back (their gate is reached).
fn own_flush_all(gpu: &'static Gpu) {
    let due = std::mem::take(&mut OWN.lock().unwrap_or_else(|e| e.into_inner()).deferred);
    for d in due {
        submit::side_buffer(gpu, 1, |cmdbuf, chain| {
            encode_wait(gpu, cmdbuf, chain, d.event, d.value)
        });
    }
}

/// Guard: something that must not happen while a wait on lane 0 alone is
/// pending (`batch`: a lane-1 batch of a queue other than the staging
/// queue's; else a lane-1 wait for lane 0's work). Counted, the first 16
/// told loudly.
pub(crate) fn own_stray(batch: bool, what: &str) {
    if !own_pending() {
        return;
    }
    static TOLD: AtomicU64 = AtomicU64::new(0);
    submit::add(
        if batch {
            submit::S::OwnLaneStrayBatches
        } else {
            submit::S::OwnLaneStrayWaits
        },
        1,
    );
    if TOLD.fetch_add(1, Ordering::Relaxed) < 16 {
        eprintln!("tarpon-d3d12: OWN-LANE GUARD: {what} while a wait on lane 0 alone is pending (could deadlock the landing's staging)");
        tracing::error!(what, "own-lane guard hit");
    }
}

/// Whether a wait on lane 0 alone, for a landing not signalled yet, is the
/// gate now: nothing but that landing's staging copies is committed to
/// lane 1 meanwhile.
pub(crate) fn own_pending() -> bool {
    OWN.lock().unwrap_or_else(|e| e.into_inner()).pending()
}

/// Holds back a lane-1 wait for `event` at `value` where the gate is pending;
/// false where it is to be encoded now.
fn own_defer(event: Handle, value: u64) -> bool {
    let mut o = OWN.lock().unwrap_or_else(|e| e.into_inner());
    if !o.pending() {
        return false;
    }
    let gate = o.gate;
    o.deferred.push(Deferred { event, value, gate });
    submit::add(submit::S::OwnLaneDeferred, 1);
    true
}

/// Encodes the lane-1 waits held back whose landing is signalled, ahead of
/// the next work of lane 1. Under the encoder lock; called where a batch of
/// lane 1 begins.
pub(crate) fn own_flush(gpu: &'static Gpu) {
    let due = {
        let mut o = OWN.lock().unwrap_or_else(|e| e.into_inner());
        if o.deferred.is_empty() {
            return;
        }
        let Some(fence) = o.fence.clone() else {
            return;
        };
        let (due, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut o.deferred)
            .into_iter()
            .partition(|d| reached(&fence, d.gate));
        o.deferred = rest;
        due
    };
    for d in due {
        submit::side_buffer(gpu, 1, |cmdbuf, chain| {
            encode_wait(gpu, cmdbuf, chain, d.event, d.value)
        });
    }
}

/// The lanes a tile mapping orders against: the other main lane, and the
/// staging lane where it is made and `gated` (tarpon-gpu holds mappings on
/// the CPU while a landing a flight waits for on the GPU is pending,
/// `TARPON_PIPELAND=mapwait`). The staging lane's copies write and read the
/// textures the mapping maps (title memory is sparse): a copy must not run
/// while its pages are remapped, and one committed after the mapping must
/// see the new mapping. Only the mapping orders it: the staging lane waits
/// for no fence or lane-wide wait, so a mapping behind such a wait cannot
/// close a cycle (the gate commits none while a landing is pending).
pub(crate) fn mapping_lanes(lane: usize, gated: bool) -> Vec<usize> {
    let mut lanes: Vec<usize> = others(lane).collect();
    if gated && staging_active() && lane != STAGING {
        lanes.push(STAGING);
    }
    lanes
}

/// [`mark_others`] for a tile mapping ([`mapping_lanes`]).
pub(crate) fn mark_for_mapping(gpu: &'static Gpu, lane: usize, gated: bool) -> Vec<Marker> {
    mapping_lanes(lane, gated)
        .into_iter()
        .filter_map(|o| {
            let mut marker = None;
            submit::side_buffer(gpu, o, |cmdbuf, chain| {
                marker = encode_marker(gpu, o, cmdbuf, chain);
            });
            marker
        })
        .collect()
}

/// [`others_wait`] for a tile mapping ([`mapping_lanes`]).
pub(crate) fn wait_for_mapping(
    gpu: &'static Gpu,
    lane: usize,
    gated: bool,
    event: Handle,
    value: u64,
) {
    own_stray(false, "a tile mapping's lane-1 wait");
    for o in mapping_lanes(lane, gated) {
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
    if lane == 1 {
        own_stray(false, "a lane-1 queue's wait for a fence lane 0 signalled");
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

/// `TARPON_D3D12_CPU_WAIT_ALL_LANES=1` ([`wait_cpu`]).
fn all_lanes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_D3D12_CPU_WAIT_ALL_LANES").is_ok_and(|v| v == "1");
        if on {
            eprintln!("tarpon-d3d12: a queue's wait for a CPU-signalled fence holds every lane's later work (TARPON_D3D12_CPU_WAIT_ALL_LANES=1)");
        }
        on
    })
}

/// `TarponQueueWaitCpu`: the queue at `queue` (its address) of lane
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
    own_lane: bool,
) -> windows_core::Result<bool> {
    let f = fence.cast_object_ref::<Fence>()?;
    let Some(events) = gpu.wm.events.as_ref() else {
        return Ok(false);
    };
    if submit::sync() || submit::fence(gpu) == 0 {
        return Ok(false);
    }
    let mut batch = submit::Batch::on_lane(gpu, queue, 0, lane);
    // A second landing fence while a gate is pending: nothing is encoded,
    // the caller lands first.
    if own_lane && active() && !own_gate_fits(fence) {
        eprintln!("tarpon-d3d12: TarponQueueWaitCpuOwnLane with a second landing fence while one is pending: refused");
        return Ok(false);
    }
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
    // `TarponQueueWaitCpuOwnLane`: the queue's own lane only. The caller
    // (tarpon-gpu, `TARPON_STAGE_WAIT_OWN_LANE=1`) commits nothing else to
    // lane 1 until this landing is signalled, other than the landing's own
    // staging copies; what our own commits would put ahead of them is held
    // back ([`own_gate`]).
    if own_lane && active() {
        own_gate(gpu, fence, value);
    }
    // `TARPON_D3D12_CPU_WAIT_ALL_LANES=1` (diagnostic): the other lane's
    // later work waits for the same value too, not only the queue's own
    // lane. A landing whose texture staging runs on that lane would wait for
    // work that waits for it (tarpon-gpu then flies the flight on the host
    // queue instead, `stages_upto`): the watchdog lets such a wait go.
    if all_lanes() && active() && !own_lane {
        others_wait(gpu, lane, event, value);
    }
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
            tarpon_metal::shutdown_signal::forget_event(event);
            // SAFETY: our event, released once; work that waits for it or
            // signals it keeps it (Metal retains what command buffers name).
            unsafe { (gpu.wm.NSObject_release)(event) };
        }
    }
}

#[cfg(test)]
mod own_lane_tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;

    /// While a wait on lane 0 alone is pending, a lane-1 wait is held back
    /// (and kept, with its landing value); once the landing fence reaches
    /// the value nothing is held back any more and the held waits are due.
    #[test]
    fn lane_one_waits_are_held_back_until_the_landing_is_signalled() {
        let mut out = std::ptr::null_mut();
        // SAFETY: our own D3D12CreateDevice with a valid out-pointer.
        let hr = unsafe {
            crate::D3D12CreateDevice(
                std::ptr::null_mut(),
                D3D_FEATURE_LEVEL_12_0,
                &ID3D12Device::IID,
                &mut out,
            )
        };
        if hr.is_err() || out.is_null() {
            eprintln!("no Metal device: skipped");
            return;
        }
        // SAFETY: on success `out` is an ID3D12Device we own.
        let device = unsafe { ID3D12Device::from_raw(out) };
        // SAFETY: a plain D3D12 call.
        let fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
        assert!(!own_pending());
        assert!(!own_defer(1, 1), "no gate: encoded now");
        own_gate(gpu().unwrap(), &fence, 5);
        assert!(own_pending());
        assert!(own_defer(7, 1), "held back behind the gate");
        assert!(own_defer(8, 2));
        assert_eq!(OWN.lock().unwrap().deferred.len(), 2);
        assert_eq!(OWN.lock().unwrap().deferred[0].gate, 5);
        // A later gate does not lower the value.
        own_gate(gpu().unwrap(), &fence, 3);
        assert_eq!(OWN.lock().unwrap().gate, 5);
        // SAFETY: our fence.
        unsafe { fence.Signal(4) }.unwrap();
        assert!(own_pending(), "not reached");
        // SAFETY: our fence.
        unsafe { fence.Signal(5) }.unwrap();
        assert!(!own_pending());
        assert!(!own_defer(9, 3), "reached: encoded now");
        let g = OWN.lock().unwrap();
        assert!(g.deferred.iter().all(|d| reached(g.fence.as_ref().unwrap(), d.gate)));
    }
}
