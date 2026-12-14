//! Work a queue holds back (decision 0007, "Queues wait on memory values").
//!
//! The console's lists wait on memory values (`Wait32BitValueX`,
//! `Wait64BitValueX`) that lists on other queues write at their end
//! (`Write32/64BitValueBottomOfPipeX`): Grand Theft Auto VI's four compute
//! queues start each list with a wait for the frame's value of a word that
//! a graphics list writes, and some lists wait again after their first
//! commands. Our submissions run to completion when the title makes them,
//! so a queue here is a FIFO of what the title submitted to it: segments of
//! lists (a list is cut where it waits after commands, `crate::list`), its
//! Signals and its fence Waits, in their order. The head of a queue runs
//! once its waits hold; consecutive heads that may run go to the host GPU
//! together (a piece); after every piece the heads of all queues are tested
//! again until none can move. Order within a queue never changes, only the
//! interleaving across queues.

#![cfg_attr(not(windows), allow(dead_code))]
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// A wait for a memory value, as a list records it: the value at `address`
/// (`bytes` 4 or 8, the 32-bit form masked) compared with `reference` by a
/// D3D12 comparison function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ValueWait {
    pub(crate) address: u64,
    pub(crate) bytes: u8,
    pub(crate) comparison: u32,
    pub(crate) reference: u64,
    pub(crate) mask: u64,
}

/// D3D12 comparison functions (`D3D12_COMPARISON_FUNC`).
const NEVER: u32 = 1;
const LESS: u32 = 2;
pub(crate) const EQUAL: u32 = 3;
const LESS_EQUAL: u32 = 4;
const GREATER: u32 = 5;
const NOT_EQUAL: u32 = 6;
pub(crate) const GREATER_EQUAL: u32 = 7;
const ALWAYS: u32 = 8;

impl ValueWait {
    /// Whether `raw` (masked) compares true against `reference`. Returns `None`
    /// for a comparison function we do not know.
    pub(crate) fn holds_for(&self, raw: u64) -> Option<bool> {
        if !(NEVER..=ALWAYS).contains(&self.comparison) {
            return None;
        }
        let value = raw & self.mask;
        let reference = self.reference;
        Some(match self.comparison {
            NEVER => false,
            LESS => value < reference,
            EQUAL => value == reference,
            LESS_EQUAL => value <= reference,
            GREATER => value > reference,
            NOT_EQUAL => value != reference,
            GREATER_EQUAL => value >= reference,
            _ => true,
        })
    }

    /// Whether it holds with `read` giving the memory's value: `None` for a
    /// comparison we do not know (counted by the caller, taken as holding)
    /// and for memory that cannot be read (taken as not holding).
    pub(crate) fn holds(&self, read: &dyn Fn(u64, u8) -> Option<u64>) -> Option<bool> {
        if !(NEVER..=ALWAYS).contains(&self.comparison) {
            return None;
        }
        let raw = read(self.address, self.bytes)?;
        self.holds_for(raw)
    }
}

/// A flight in the air whose bottom-of-pipe writes satisfy a held segment's
/// wait (`TARPON_EARLY_PUMP=1`, D3 step 0): the host fence its queue
/// signals (`is_async`: the async compute fence, else the main fence) at
/// `queue_fence_value`. The segment may be taken before that flight lands;
/// its piece waits on the fence value at its head, on the GPU, and the new
/// flight's preparation keeps off what the flight writes. D7's second host
/// queue reuses the same rule with the wait on the other queue's fence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InAir {
    pub(crate) is_async: bool,
    pub(crate) queue_fence_value: u64,
}

/// Notes `in_air` for a piece being taken: at most one wait per host queue,
/// at the highest value asked of it (a flight signalling that value reaches
/// every wait for a lower one of the same fence).
fn note_in_air(waits: &mut Vec<InAir>, in_air: InAir) {
    match waits.iter_mut().find(|w| w.is_async == in_air.is_async) {
        Some(w) if w.queue_fence_value < in_air.queue_fence_value => {
            w.queue_fence_value = in_air.queue_fence_value;
        }
        Some(_) => {}
        None => waits.push(in_air),
    }
}

/// `TARPON_EARLY_PUMP=1` (D3 step 0): asks the flights in the air, newest
/// first, for a bottom-of-pipe write that satisfies `wait`, and which fence
/// its queue signals at when that flight lands.
pub(crate) type InAirAsk<'a> = &'a dyn Fn(&ValueWait) -> Option<InAir>;

/// Summary of a segment's deferred CPU/GPU side effects used to avoid merging
/// across submission-phase ordering hazards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BatchFlags {
    /// Writes into title CPU memory during deferred prep (`Step::Copy`, `Step::Move`).
    pub(crate) has_title_copy: bool,
    /// Reads CPU title memory during deferred prep (`Step::Copy`, `Step::Move`, `Step::Fill`,
    /// `Step::Snapshot`).
    pub(crate) has_cpu_read: bool,
    /// Records GPU shader writes to a shadow buffer (`Step::GpuWrite`).
    pub(crate) has_gpu_write: bool,
    /// Runs post-execution callbacks (`defer_after`, e.g., readbacks).
    pub(crate) has_after: bool,
    /// Explicitly uploads title-written textures before deferred prep (`Step::Texture`).
    pub(crate) has_textures: bool,
}

impl BatchFlags {
    pub(crate) fn merge(self, other: Self) -> Self {
        Self {
            has_title_copy: self.has_title_copy || other.has_title_copy,
            has_cpu_read: self.has_cpu_read || other.has_cpu_read,
            has_gpu_write: self.has_gpu_write || other.has_gpu_write,
            has_after: self.has_after || other.has_after,
            has_textures: self.has_textures || other.has_textures,
        }
    }
}

/// Whether a segment with `next` flags can join a non-empty batch with
/// accumulated `existing` flags and `existing_len` segments without exceeding
/// `max_lists` or violating host submission phase ordering:
/// - Explicit texture uploads run before deferred title copies, so a prior
///   title copy or post-execution callback must complete before a later
///   segment uploads textures from title memory.
/// - Deferred CPU reads (`Copy`/`Move`/`Fill`) run before GPU execution and
///   copy-back, so a prior GPU write or post-execution callback must complete
///   before a later segment reads CPU title memory.
pub(crate) fn can_join_batch(
    existing: BatchFlags,
    next: BatchFlags,
    existing_len: usize,
    max_lists: usize,
) -> bool {
    if existing_len >= max_lists {
        return false;
    }
    if (existing.has_title_copy || existing.has_after) && next.has_textures {
        return false;
    }
    if (existing.has_gpu_write || existing.has_after) && next.has_cpu_read {
        return false;
    }
    true
}

/// `TARPON_LEAN_PUMP=1`: the flags one take of the coalesced pump asks of
/// its segments ([`Held::take_ready_with`]'s `can_join`), each segment's
/// computed once and the piece's kept as it grows. Asked naively, every
/// join test folds the flags of the whole piece, each walking all of a
/// segment's deferred steps: a run of `r` segments joining a piece of `p`
/// walks `r * p` segments' steps (a world frame holds ~200 segments of
/// ~300 steps each). Within one take the held segments are closed and the
/// piece only grows (segments are pushed onto it, never taken off), so
/// neither changes under the memo; each take starts a new one.
#[cfg(any(windows, test))]
pub(crate) struct JoinFlags {
    /// Each segment's flags, by its key.
    each: std::cell::RefCell<std::collections::HashMap<usize, BatchFlags>>,
    /// The piece as last asked: its first segment's key, its length, and
    /// the flags of those segments merged.
    piece: std::cell::Cell<Option<(usize, usize, BatchFlags)>>,
    /// Segments' flags computed.
    computed: std::cell::Cell<u64>,
}

#[cfg(any(windows, test))]
impl JoinFlags {
    pub(crate) fn new() -> Self {
        Self {
            each: std::cell::RefCell::new(std::collections::HashMap::new()),
            piece: std::cell::Cell::new(None),
            computed: std::cell::Cell::new(0),
        }
    }

    /// `s`'s flags, computed by `flags` the first time it is asked.
    pub(crate) fn of<S>(
        &self,
        s: &S,
        key: &dyn Fn(&S) -> usize,
        flags: &dyn Fn(&S) -> BatchFlags,
    ) -> BatchFlags {
        let k = key(s);
        if let Some(&f) = self.each.borrow().get(&k) {
            return f;
        }
        let f = flags(s);
        self.computed.set(self.computed.get() + 1);
        self.each.borrow_mut().insert(k, f);
        f
    }

    /// The flags of `piece`'s segments merged: those added since the last
    /// ask of the same piece (the same first segment, no shorter) merged
    /// into what it had then.
    pub(crate) fn piece<S>(
        &self,
        piece: &[(S, bool)],
        key: &dyn Fn(&S) -> usize,
        flags: &dyn Fn(&S) -> BatchFlags,
    ) -> BatchFlags {
        let Some(first) = piece.first().map(|(s, _)| key(s)) else {
            return BatchFlags::default();
        };
        let (mut n, mut merged) = match self.piece.get() {
            Some((at, n, merged)) if at == first && n <= piece.len() => (n, merged),
            _ => (0, BatchFlags::default()),
        };
        for (s, _) in &piece[n..] {
            merged = merged.merge(self.of(s, key, flags));
            n += 1;
        }
        self.piece.set(Some((first, n, merged)));
        merged
    }

    /// Segments' flags computed so far.
    #[cfg(test)]
    pub(crate) fn computed(&self) -> u64 {
        self.computed.get()
    }
}

/// What a queue holds, in its order.
pub(crate) enum Item<S> {
    /// A list segment and the waits at its start.
    Segment(S, Vec<ValueWait>),
    /// A fence Signal: the fence and its value.
    Signal(usize, u64),
    /// A fence Wait: until the fence reaches the value.
    FenceWait(usize, u64),
    /// Work of ours in the queue's order (a page mapping batch): it runs once
    /// everything before it on its queue was handed to the host GPU, and
    /// nothing after it on its queue is taken before it ran. Other queues
    /// are not ordered with it.
    Action(Action),
}

/// What an [`Item::Action`] runs.
pub(crate) type Action = Box<dyn FnOnce() + Send>;

/// What a pump did, for the frame's accounting.
#[derive(Default, Debug, PartialEq, Eq)]
pub(crate) struct Pumped {
    /// Pieces given to the host GPU, and the segments in them.
    pub(crate) pieces: u32,
    pub(crate) segments: u32,
    /// Of those, segments that had waited (not run when submitted): their
    /// queue and how long.
    pub(crate) waited: Vec<(usize, Duration)>,
    /// Waits with a comparison we do not know (taken as holding).
    pub(crate) unknown: u32,
    /// Waits satisfied by an earlier segment's deferred bottom-of-pipe write
    /// in the same coalesced piece.
    pub(crate) coalesced_bop_waits: u32,
    /// Waits satisfied by a bottom-of-pipe write of a flight in the air
    /// (`TARPON_EARLY_PUMP=1`): the segment was taken before that flight
    /// landed and its piece waits on the flight's fence value at its head.
    pub(crate) coalesced_bop_waits_in_air: u32,
    /// Coalesced pieces flushed early because the next ready segment hit a
    /// submission-phase ordering hazard or the batch list cap.
    pub(crate) hazard_splits: u32,
}

/// One ready step popped from [`Held`] so the caller can release the `HELD`
/// lock while running it on the host GPU.
#[cfg(any(windows, test))]
pub(crate) enum Ready<S> {
    /// Ready segments popped as one host submission (from one queue, or
    /// coalesced across queues and bottom-of-pipe dependencies when
    /// `coalesce` is enabled), paired with whether a global UAV barrier must
    /// precede each segment, plus any mid-batch `Item::Signal`s to attach
    /// behind the submission. Every queue in `queues` stays marked running
    /// until [`Held::finish_running`] is called so later submissions and
    /// signals on those queues wait behind it.
    Segments {
        queues: Vec<usize>,
        segments: Vec<(S, bool)>,
        signals: Vec<(usize, u64)>,
        waited: Vec<(usize, Duration)>,
        unknown: u32,
        coalesced_bop_waits: u32,
        /// `TARPON_EARLY_PUMP=1`: waits satisfied by a flight in the air,
        /// as a fence wait for its value at the piece's head.
        coalesced_bop_waits_in_air: u32,
        /// The flights in the air the piece waits for, deduplicated: one wait
        /// per host queue at the highest value asked of it.
        in_air_waits: Vec<InAir>,
        hazard_splits: u32,
    },
    /// A fence signal ready at the head of a queue with no preceding segments.
    Signal { fence: usize, value: u64 },
    /// An [`Item::Action`] at the head of a queue. The queue stays running
    /// until the action returns, so new operations cannot pass it.
    Action { queue: usize, run: Action },
}

/// Every queue's held work.
pub(crate) struct Held<S> {
    queues: Vec<(usize, Fifo<S>)>,
    /// Queues whose work is currently launching or running outside the lock.
    running: Vec<usize>,
}

/// A queue's items, each with when it was pushed and whether it is fresh
/// (not yet found waiting).
type Fifo<S> = VecDeque<(Item<S>, Instant, bool)>;

impl<S> Default for Held<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S> Held<S> {
    pub(crate) const fn new() -> Self {
        Held {
            queues: Vec::new(),
            running: Vec::new(),
        }
    }
}

/// `TARPON_HEAPSYNC_COVER_CHAIN=1` ([`Held::visit_released_with`]): where
/// GPU work already released writes a waited value.
#[cfg(any(windows, test))]
pub(crate) struct Chain<'a, S> {
    /// Whether a segment's deferred bottom-of-pipe writes meet a wait.
    pub(crate) will_write: &'a dyn Fn(&S, &ValueWait) -> bool,
    /// Whether work outside the held queues (a flight in the air, a piece
    /// just taken) writes a value meeting a wait at its bottom of pipe.
    pub(crate) elsewhere: &'a dyn Fn(&ValueWait) -> bool,
}

/// What a release walk found ([`Held::visit_released_with`]).
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Visited {
    /// A segment not seen released is left held back.
    pub(crate) left: bool,
    /// Released with a wait met by a released segment of the queues.
    pub(crate) via_held: u32,
    /// Released with a wait met by work outside the queues.
    pub(crate) via_elsewhere: u32,
}

/// Predicate checking whether a ready segment can join the in-progress coalesced piece.
pub(crate) type CanJoin<'a, S> = &'a dyn Fn(&[(S, bool)], &S) -> bool;

/// The segments the per-queue pump ran as one piece from the head of
/// `items`, a segment: it, then each segment after it with no waits, across
/// fence Waits that already hold, up to the queue's next Signal, segment with
/// waits, or Wait that does not hold.
fn run_from_head<'a, S>(
    items: &'a Fifo<S>,
    fence: &'a dyn Fn(usize) -> u64,
) -> impl Iterator<Item = &'a S> + 'a {
    items
        .iter()
        .enumerate()
        .map_while(move |(i, (item, ..))| match item {
            Item::Segment(s, waits) if i == 0 || waits.is_empty() => Some(Some(s)),
            Item::FenceWait(f, v) if i > 0 && fence(*f) >= *v => Some(None),
            _ => None,
        })
        .flatten()
}

/// Whether the run from the head of `items` ([`run_from_head`]) may join
/// `piece`, `can_join` asked of each of its segments against the piece as
/// it is (not of one another, which the per-queue pump ran together): the
/// count of its segments if so.
fn run_joins<S>(
    items: &Fifo<S>,
    fence: &dyn Fn(usize) -> u64,
    piece: &[(S, bool)],
    can_join: CanJoin<'_, S>,
) -> Option<usize> {
    let mut segments = 0;
    let joins = run_from_head(items, fence).all(|s| {
        segments += 1;
        can_join(piece, s)
    });
    joins.then_some(segments)
}

/// What the pump needs from the outside world.
pub(crate) struct World<'a, S> {
    /// A memory value (address, bytes).
    pub(crate) read: &'a dyn Fn(u64, u8) -> Option<u64>,
    /// A fence's value.
    pub(crate) fence: &'a dyn Fn(usize) -> u64,
    /// Whether a segment's deferred bottom-of-pipe writes satisfy `wait`.
    pub(crate) will_write: &'a dyn Fn(&S, &ValueWait) -> bool,
    /// `TARPON_EARLY_PUMP=1`: whether a flight in the air (asked newest
    /// first) writes a value that satisfies `wait`, and which fence its queue
    /// signals at when it lands. `None` with the switch off.
    pub(crate) in_air_will_write: Option<InAirAsk<'a>>,
    /// Whether `next` can join a non-empty coalesced `piece` without violating
    /// ordering hazards or batch limits.
    pub(crate) can_join: CanJoin<'a, S>,
    /// Whether cross-queue and bottom-of-pipe coalescing is active.
    pub(crate) coalesce: bool,
    /// Runs a piece of `(segment, barrier_before)` pairs in order to
    /// completion, the bottom-of-pipe writes included, waiting on the flights
    /// in the air the piece was taken for (`TARPON_EARLY_PUMP=1`) at its
    /// head.
    pub(crate) run: &'a mut dyn FnMut(Vec<(S, bool)>, Vec<InAir>),
    /// Signals a fence.
    pub(crate) signal: &'a mut dyn FnMut(usize, u64),
}

impl<S> Held<S> {
    /// Appends `item` to `queue`'s FIFO, marked fresh: whether it waited is
    /// decided by its first test.
    pub(crate) fn push(&mut self, queue: usize, item: Item<S>) {
        let now = Instant::now();
        match self.queues.iter_mut().find(|(q, _)| *q == queue) {
            Some((_, items)) => items.push_back((item, now, true)),
            None => self
                .queues
                .push((queue, VecDeque::from([(item, now, true)]))),
        }
    }

    /// Runs every queue's heads that may run, until none can.
    pub(crate) fn pump(&mut self, w: &mut World<S>) -> Pumped {
        if w.coalesce {
            self.pump_coalesced(w)
        } else {
            self.pump_per_queue(w)
        }
    }

    /// Legacy per-queue pump: flushes each queue's consecutive ready segments
    /// separately and flushes before every `Item::Signal`.
    fn pump_per_queue(&mut self, w: &mut World<S>) -> Pumped {
        let mut done = Pumped::default();
        loop {
            let mut moved = false;
            for (queue, items) in &mut self.queues {
                let mut piece = Vec::new();
                loop {
                    let ready = match items.front_mut() {
                        None => false,
                        Some((Item::Segment(_, waits), since, fresh)) => {
                            // Earlier segments of this queue run before its
                            // waits are tested: their bottom-of-pipe writes
                            // can change what the waits read.
                            if !waits.is_empty() && !piece.is_empty() {
                                (w.run)(std::mem::take(&mut piece), Vec::new());
                                done.pieces += 1;
                            }
                            let mut ok = true;
                            for wait in waits.iter() {
                                match wait.holds(w.read) {
                                    Some(true) => {}
                                    Some(false) => ok = false,
                                    None => done.unknown += 1,
                                }
                            }
                            if !ok {
                                *fresh = false;
                            } else if !*fresh {
                                done.waited.push((*queue, since.elapsed()));
                            }
                            ok
                        }
                        // A Signal or Wait keeps its place: the piece before
                        // it runs first.
                        Some((Item::Signal(..) | Item::Action(_), ..)) => {
                            if !piece.is_empty() {
                                (w.run)(std::mem::take(&mut piece), Vec::new());
                                done.pieces += 1;
                            }
                            true
                        }
                        Some((Item::FenceWait(fence, value), _, fresh)) => {
                            let ok = (w.fence)(*fence) >= *value;
                            if !ok {
                                *fresh = false;
                            }
                            ok
                        }
                    };
                    if !ready {
                        break;
                    }
                    moved = true;
                    match items.pop_front().map(|(item, ..)| item) {
                        Some(Item::Segment(s, _)) => {
                            piece.push((s, false));
                            done.segments += 1;
                        }
                        Some(Item::Signal(fence, value)) => (w.signal)(fence, value),
                        Some(Item::Action(act)) => act(),
                        Some(Item::FenceWait(..)) | None => {}
                    }
                }
                if !piece.is_empty() {
                    (w.run)(piece, Vec::new());
                    done.pieces += 1;
                }
            }
            if !moved {
                break;
            }
        }
        self.queues.retain(|(_, items)| !items.is_empty());
        done
    }

    /// Coalesced pump: accumulates ready segments across queues into one host
    /// submission, allowing a segment whose memory waits are satisfied by an
    /// earlier segment's deferred bottom-of-pipe write in the same piece to
    /// join behind a global UAV barrier (subject to `can_join`), and deferring
    /// mid-piece `Item::Signal`s until immediately after the piece completes.
    /// Where the per-queue pump ran the piece first (before a segment with
    /// waits, and before a Signal, deferred here) or the piece holds another
    /// queue's work, `can_join` is asked of the whole run the per-queue pump
    /// kept together from there ([`run_from_head`]): it joins whole or starts
    /// the next piece whole.
    fn pump_coalesced(&mut self, w: &mut World<S>) -> Pumped {
        enum Decision {
            Blocked,
            FlushFirst,
            TakeSegment(bool),
            TakeSignal,
            TakeFenceWait(bool),
            TakeAction,
        }

        let flush = |piece: &mut Vec<(S, bool)>,
                     in_air_waits: &mut Vec<InAir>,
                     pending_signals: &mut Vec<(usize, u64)>,
                     last_queue: &mut Option<usize>,
                     w: &mut World<S>,
                     done: &mut Pumped| {
            if !piece.is_empty() {
                (w.run)(std::mem::take(piece), std::mem::take(in_air_waits));
                done.pieces += 1;
            }
            *last_queue = None;
            for (fence, value) in pending_signals.drain(..) {
                (w.signal)(fence, value);
            }
        };

        let mut done = Pumped::default();
        let mut piece: Vec<(S, bool)> = Vec::new();
        // `TARPON_EARLY_PUMP=1`: the flights in the air the piece waits
        // for, deduplicated (one wait per host queue, [`note_in_air`]).
        let mut in_air_waits: Vec<InAir> = Vec::new();
        let mut pending_signals: Vec<(usize, u64)> = Vec::new();
        let mut last_queue: Option<usize> = None;
        // The queues a Signal of which waits behind the piece: the per-queue
        // pump ran the work before a queue's Signal first, so each later
        // segment of that queue is a join boundary until the piece runs, but
        // for the run asked whole at the first of them.
        let mut signalled: Vec<usize> = Vec::new();
        loop {
            let mut moved = false;
            for (queue, items) in &mut self.queues {
                let mut pending_fence_barrier = false;
                // Segments of a run asked whole at its first that are still
                // to be taken, with no question.
                let mut asked = 0usize;
                loop {
                    let decision = match items.front_mut() {
                        None => Decision::Blocked,
                        Some((Item::Segment(_, waits), since, fresh)) => {
                            let mut ok = true;
                            let mut via_bop = 0u32;
                            let mut via_in_air = 0u32;
                            let mut unknown = 0u32;
                            for wait in waits.iter() {
                                match wait.holds(w.read) {
                                    Some(true) => {}
                                    Some(false) => {
                                        if piece
                                            .iter()
                                            .rev()
                                            .any(|(prev, _)| (w.will_write)(prev, wait))
                                        {
                                            via_bop += 1;
                                        } else if let Some(ask) = w.in_air_will_write
                                            && let Some(in_air) = ask(wait)
                                        {
                                            // `TARPON_EARLY_PUMP=1`: a flight in the
                                            // air writes the value at its landing; the
                                            // piece waits on its fence at its head.
                                            via_bop += 1;
                                            via_in_air += 1;
                                            note_in_air(&mut in_air_waits, in_air);
                                        } else {
                                            ok = false;
                                        }
                                    }
                                    None => unknown += 1,
                                }
                            }
                            // Only check `can_join` when crossing a join boundary: another
                            // queue, a segment with waits (held already or by a BoP write of
                            // the piece), a deferred-signal fence wait, or a deferred Signal of
                            // this queue. The per-queue pump ran the piece first at each of
                            // them but the first. It is asked of the whole run that pump kept
                            // together from there, whose later segments are then taken with no
                            // question: consecutive ready segments on the same queue with
                            // neither a Signal nor a wait between already ran together in one
                            // host submission in legacy mode and must never be shredded by
                            // `can_join`.
                            let is_join_boundary = asked == 0
                                && !piece.is_empty()
                                && (last_queue != Some(*queue)
                                    || !waits.is_empty()
                                    || pending_fence_barrier
                                    || signalled.contains(queue));
                            if !ok {
                                *fresh = false;
                                done.unknown += unknown;
                                Decision::Blocked
                            } else {
                                let waited = (!*fresh).then(|| since.elapsed());
                                let run = if is_join_boundary {
                                    run_joins(items, w.fence, &piece, w.can_join)
                                } else {
                                    Some(asked)
                                };
                                match run {
                                    None => Decision::FlushFirst,
                                    Some(run) => {
                                        asked = run.saturating_sub(1);
                                        if let Some(waited) = waited {
                                            done.waited.push((*queue, waited));
                                        }
                                        done.unknown += unknown;
                                        done.coalesced_bop_waits += via_bop;
                                        done.coalesced_bop_waits_in_air += via_in_air;
                                        let barrier = via_bop > 0
                                            || std::mem::take(&mut pending_fence_barrier);
                                        Decision::TakeSegment(barrier)
                                    }
                                }
                            }
                        }
                        Some((Item::Signal(..), ..)) => Decision::TakeSignal,
                        Some((Item::Action(_), ..)) => Decision::TakeAction,
                        Some((Item::FenceWait(fence, value), _, fresh)) => {
                            let mem_ok = (w.fence)(*fence) >= *value;
                            let pending_ok = !mem_ok
                                && pending_signals
                                    .iter()
                                    .any(|&(f, v)| f == *fence && v >= *value);
                            if !mem_ok && !pending_ok {
                                *fresh = false;
                                Decision::Blocked
                            } else {
                                Decision::TakeFenceWait(pending_ok)
                            }
                        }
                    };
                    match decision {
                        Decision::Blocked => break,
                        Decision::FlushFirst => {
                            done.hazard_splits += 1;
                            flush(
                                &mut piece,
                                &mut in_air_waits,
                                &mut pending_signals,
                                &mut last_queue,
                                w,
                                &mut done,
                            );
                            signalled.clear();
                            pending_fence_barrier = false;
                            moved = true;
                            continue;
                        }
                        Decision::TakeSegment(barrier_before) => {
                            moved = true;
                            if let Some((Item::Segment(s, _), ..)) = items.pop_front() {
                                piece.push((s, barrier_before));
                                last_queue = Some(*queue);
                                done.segments += 1;
                            }
                        }
                        Decision::TakeSignal => {
                            moved = true;
                            if let Some((Item::Signal(fence, value), ..)) = items.pop_front() {
                                if piece.is_empty() {
                                    (w.signal)(fence, value);
                                } else {
                                    pending_signals.push((fence, value));
                                    if !signalled.contains(queue) {
                                        signalled.push(*queue);
                                    }
                                }
                            }
                        }
                        Decision::TakeFenceWait(via_pending) => {
                            moved = true;
                            if via_pending {
                                pending_fence_barrier = true;
                            }
                            items.pop_front();
                        }
                        Decision::TakeAction => {
                            // What was taken before it runs first, its
                            // signals included; nothing joins across it.
                            moved = true;
                            flush(
                                &mut piece,
                                &mut in_air_waits,
                                &mut pending_signals,
                                &mut last_queue,
                                w,
                                &mut done,
                            );
                            signalled.clear();
                            pending_fence_barrier = false;
                            if let Some((Item::Action(act), ..)) = items.pop_front() {
                                act();
                            }
                        }
                    }
                }
            }
            if !moved {
                if piece.is_empty() && pending_signals.is_empty() {
                    break;
                }
                flush(
                    &mut piece,
                    &mut in_air_waits,
                    &mut pending_signals,
                    &mut last_queue,
                    w,
                    &mut done,
                );
                signalled.clear();
            }
        }
        self.queues.retain(|(_, items)| !items.is_empty());
        done
    }

    /// The queues still holding work: (queue, items, how long the head
    /// waited, the head's waits that do not hold).
    pub(crate) fn blocked(
        &self,
        read: &dyn Fn(u64, u8) -> Option<u64>,
    ) -> Vec<(usize, usize, Duration, Vec<ValueWait>)> {
        self.queues
            .iter()
            .filter_map(|(q, items)| {
                let (head, since, _) = items.front()?;
                let unmet = match head {
                    Item::Segment(_, waits) => waits
                        .iter()
                        .filter(|w| w.holds(read) == Some(false))
                        .copied()
                        .collect(),
                    _ => Vec::new(),
                };
                Some((*q, items.len(), since.elapsed(), unmet))
            })
            .collect()
    }

    /// Pops the next ready batch of segments or ready fence signal so the
    /// caller can drop the `HELD` lock before invoking the host GPU.
    /// When `coalesce` is `true`, accumulates ready segments across all
    /// non-running queues (including segments whose memory waits are satisfied
    /// by an earlier segment's deferred bottom-of-pipe writes via `will_write`,
    /// gated at cross-queue / waits / fence-wait boundaries, and after a
    /// deferred Signal of the segment's own queue, by `can_join` asked of the
    /// whole run the per-queue pump kept together from there) and
    /// defers mid-batch `Item::Signal`s into `Ready::Segments::signals`.
    /// `in_air` (`TARPON_EARLY_PUMP=1`, D3 step 0): asks the flights in the
    /// air (newest first) for a segment whose waits do not hold and that no
    /// segment of the piece writes; one that will write a satisfying value
    /// lets the segment be taken, with the piece waiting on that flight's
    /// fence value at its head (`Ready::Segments::in_air_waits`). After
    /// running [`Ready::Segments`] or [`Ready::Action`], the caller must
    /// clear the returned queues with [`Self::finish_running`].
    #[cfg(any(windows, test))]
    pub(crate) fn take_ready_with(
        &mut self,
        read: &dyn Fn(u64, u8) -> Option<u64>,
        fence: &dyn Fn(usize) -> u64,
        will_write: &dyn Fn(&S, &ValueWait) -> bool,
        in_air: Option<InAirAsk<'_>>,
        can_join: CanJoin<'_, S>,
        coalesce: bool,
    ) -> Option<Ready<S>> {
        if !coalesce {
            return self.take_ready_per_queue(read, fence, in_air);
        }
        let mut piece: Vec<(S, bool)> = Vec::new();
        let mut signals: Vec<(usize, u64)> = Vec::new();
        let mut queues_touched: Vec<usize> = Vec::new();
        let mut waited: Vec<(usize, Duration)> = Vec::new();
        let mut unknown = 0u32;
        let mut coalesced_bop_waits = 0u32;
        let mut coalesced_bop_waits_in_air = 0u32;
        // `TARPON_EARLY_PUMP=1`: the flights in the air the piece waits
        // for, deduplicated (one wait per host queue, [`note_in_air`]).
        let mut in_air_waits: Vec<InAir> = Vec::new();
        let mut hazard_splits = 0u32;
        let mut last_queue: Option<usize> = None;
        let mut split_now = false;
        // As in `pump_coalesced`: the queues a Signal of which waits behind
        // the piece, each later segment of which is a join boundary.
        let mut signalled: Vec<usize> = Vec::new();

        let mark_touched = |touched: &mut Vec<usize>, q: usize| {
            if !touched.contains(&q) {
                touched.push(q);
            }
        };

        loop {
            let mut moved = false;
            for (queue, items) in &mut self.queues {
                if self.running.contains(queue) {
                    continue;
                }
                let mut pending_fence_barrier = false;
                let mut popped_pending_waits: Vec<(Item<S>, Instant, bool)> = Vec::new();
                // As in `pump_coalesced`: segments of a run asked whole at its
                // first that are still to be taken.
                let mut asked = 0usize;
                loop {
                    match items.front_mut() {
                        None => break,
                        Some((Item::FenceWait(f, v), _, fresh)) => {
                            let mem_ok = fence(*f) >= *v;
                            let pending_ok =
                                !mem_ok && signals.iter().any(|&(sf, sv)| sf == *f && sv >= *v);
                            if !mem_ok && !pending_ok {
                                *fresh = false;
                                break;
                            }
                            if let Some(entry) = items.pop_front() {
                                if pending_ok {
                                    pending_fence_barrier = true;
                                    popped_pending_waits.push(entry);
                                }
                                moved = true;
                            }
                        }
                        Some((Item::Action(_), ..)) => {
                            // Only at an empty piece: what this queue put in
                            // the piece goes to the host GPU first, and the
                            // queue takes nothing more in this call.
                            if piece.is_empty()
                                && signals.is_empty()
                                && let Some((Item::Action(act), ..)) = items.pop_front()
                            {
                                let queue = *queue;
                                self.running.push(queue);
                                self.queues.retain(|(_, q)| !q.is_empty());
                                return Some(Ready::Action { queue, run: act });
                            }
                            for entry in popped_pending_waits.drain(..).rev() {
                                items.push_front(entry);
                            }
                            break;
                        }
                        Some((Item::Signal(..), ..)) => {
                            if piece.is_empty() && signals.is_empty() {
                                if let Some((Item::Signal(f, v), ..)) = items.pop_front() {
                                    self.queues.retain(|(_, q)| !q.is_empty());
                                    return Some(Ready::Signal { fence: f, value: v });
                                }
                                break;
                            }
                            if let Some((Item::Signal(f, v), ..)) = items.pop_front() {
                                popped_pending_waits.clear();
                                signals.push((f, v));
                                if !signalled.contains(queue) {
                                    signalled.push(*queue);
                                }
                                mark_touched(&mut queues_touched, *queue);
                                moved = true;
                            }
                        }
                        Some((Item::Segment(_, waits), since, fresh)) => {
                            let mut ok = true;
                            let mut via_bop = 0u32;
                            let mut via_in_air = 0u32;
                            let mut seg_unknown = 0u32;
                            for wait in waits.iter() {
                                match wait.holds(read) {
                                    Some(true) => {}
                                    Some(false) => {
                                        if piece
                                            .iter()
                                            .rev()
                                            .any(|(prev, _)| will_write(prev, wait))
                                        {
                                            via_bop += 1;
                                        } else if let Some(ask) = in_air
                                            && let Some(in_air_flight) = ask(wait)
                                        {
                                            // `TARPON_EARLY_PUMP=1`: a flight in
                                            // the air writes the value at its
                                            // landing; the piece waits on its
                                            // fence at its head.
                                            via_bop += 1;
                                            via_in_air += 1;
                                            note_in_air(&mut in_air_waits, in_air_flight);
                                        } else {
                                            ok = false;
                                        }
                                    }
                                    None => seg_unknown += 1,
                                }
                            }
                            let is_join_boundary = asked == 0
                                && !piece.is_empty()
                                && (last_queue != Some(*queue)
                                    || !waits.is_empty()
                                    || pending_fence_barrier
                                    || signalled.contains(queue));
                            if !ok {
                                *fresh = false;
                                unknown += seg_unknown;
                                for entry in popped_pending_waits.drain(..).rev() {
                                    items.push_front(entry);
                                }
                                break;
                            }
                            let waited_for = (!*fresh).then(|| since.elapsed());
                            let run = if is_join_boundary {
                                run_joins(items, fence, &piece, can_join)
                            } else {
                                Some(asked)
                            };
                            let Some(run) = run else {
                                hazard_splits += 1;
                                split_now = true;
                                for entry in popped_pending_waits.drain(..).rev() {
                                    items.push_front(entry);
                                }
                                break;
                            };
                            asked = run.saturating_sub(1);
                            if let Some(waited_for) = waited_for {
                                waited.push((*queue, waited_for));
                            }
                            unknown += seg_unknown;
                            coalesced_bop_waits += via_bop;
                            coalesced_bop_waits_in_air += via_in_air;
                            let barrier_before =
                                via_bop > 0 || std::mem::take(&mut pending_fence_barrier);
                            popped_pending_waits.clear();
                            if let Some((Item::Segment(s, _), ..)) = items.pop_front() {
                                piece.push((s, barrier_before));
                                last_queue = Some(*queue);
                                mark_touched(&mut queues_touched, *queue);
                                moved = true;
                            }
                        }
                    }
                }
                for entry in popped_pending_waits.drain(..).rev() {
                    items.push_front(entry);
                }
                if split_now {
                    break;
                }
            }
            if split_now || !moved {
                break;
            }
        }
        self.queues.retain(|(_, items)| !items.is_empty());
        if !piece.is_empty() {
            for &q in &queues_touched {
                if !self.running.contains(&q) {
                    self.running.push(q);
                }
            }
            return Some(Ready::Segments {
                queues: queues_touched,
                segments: piece,
                signals,
                waited,
                unknown,
                coalesced_bop_waits,
                coalesced_bop_waits_in_air,
                in_air_waits,
                hazard_splits,
            });
        }
        None
    }

    #[cfg(any(windows, test))]
    fn take_ready_per_queue(
        &mut self,
        read: &dyn Fn(u64, u8) -> Option<u64>,
        fence: &dyn Fn(usize) -> u64,
        in_air: Option<InAirAsk<'_>>,
    ) -> Option<Ready<S>> {
        for (queue, items) in &mut self.queues {
            if self.running.contains(queue) {
                continue;
            }
            let mut segments = Vec::new();
            let mut waited = Vec::new();
            let mut unknown = 0u32;
            // `TARPON_EARLY_PUMP=1`: as in the coalesced take, a wait an
            // in-air flight's bottom-of-pipe write satisfies lets its segment
            // go, with the piece waiting on that flight's fence at its head.
            let mut in_air_waits: Vec<InAir> = Vec::new();
            let mut coalesced_bop_waits_in_air = 0u32;
            loop {
                match items.front_mut() {
                    None => break,
                    Some((Item::FenceWait(f, v), _, fresh)) => {
                        if fence(*f) >= *v {
                            items.pop_front();
                            continue;
                        }
                        *fresh = false;
                        break;
                    }
                    Some((Item::Signal(..), ..)) => {
                        if !segments.is_empty() {
                            break;
                        }
                        if let Some((Item::Signal(f, v), ..)) = items.pop_front() {
                            self.queues.retain(|(_, q)| !q.is_empty());
                            return Some(Ready::Signal { fence: f, value: v });
                        }
                        break;
                    }
                    Some((Item::Action(_), ..)) => {
                        if !segments.is_empty() {
                            break;
                        }
                        if let Some((Item::Action(act), ..)) = items.pop_front() {
                            let queue = *queue;
                            self.running.push(queue);
                            self.queues.retain(|(_, q)| !q.is_empty());
                            return Some(Ready::Action { queue, run: act });
                        }
                        break;
                    }
                    Some((Item::Segment(_, waits), since, fresh)) => {
                        let mut ok = true;
                        let mut via_in_air = 0u32;
                        for wait in waits.iter() {
                            match wait.holds(read) {
                                Some(true) => {}
                                Some(false) => {
                                    if let Some(ask) = in_air
                                        && let Some(in_air_flight) = ask(wait)
                                    {
                                        via_in_air += 1;
                                        note_in_air(&mut in_air_waits, in_air_flight);
                                    } else {
                                        ok = false;
                                    }
                                }
                                None => unknown += 1,
                            }
                        }
                        if !ok {
                            *fresh = false;
                            break;
                        }
                        if !*fresh {
                            waited.push((*queue, since.elapsed()));
                        }
                        coalesced_bop_waits_in_air += via_in_air;
                        if let Some((Item::Segment(s, _), ..)) = items.pop_front() {
                            segments.push((s, via_in_air > 0));
                        }
                    }
                }
            }
            if !segments.is_empty() {
                let q = *queue;
                self.running.push(q);
                return Some(Ready::Segments {
                    queues: vec![q],
                    segments,
                    signals: Vec::new(),
                    waited,
                    unknown,
                    coalesced_bop_waits: 0,
                    coalesced_bop_waits_in_air,
                    in_air_waits,
                    hazard_splits: 0,
                });
            }
        }
        self.queues.retain(|(_, items)| !items.is_empty());
        None
    }

    /// Reserves an idle queue while its caller executes an immediate action
    /// outside the lock. The caller must hold the submission drain lock.
    #[cfg(any(windows, test))]
    pub(crate) fn start_if_idle(&mut self, queue: usize) -> bool {
        if self.holds_work(queue) {
            return false;
        }
        self.running.push(queue);
        true
    }

    /// Releases running queues once their batches or actions have been
    /// handed to the host.
    #[cfg(any(windows, test))]
    pub(crate) fn finish_running(&mut self, queues: &[usize]) {
        self.running.retain(|q| !queues.contains(q));
        self.queues.retain(|(_, items)| !items.is_empty());
    }

    /// When the oldest item any queue still holds was pushed (a queue's
    /// front is its oldest; taking an item and putting it back keeps when it
    /// was pushed). What was pushed before that has all been taken: a
    /// present queued before it has its frame's work handed to the host
    /// GPU once its own action has begun (`crate::queue`, frames ahead).
    #[cfg(windows)]
    pub(crate) fn oldest_pushed(&self) -> Option<Instant> {
        self.queues
            .iter()
            .filter_map(|(_, items)| items.front().map(|&(_, at, _)| at))
            .min()
    }

    /// When the oldest list segment any queue still holds was pushed,
    /// wherever it waits in its queue: the title's GPU work, without the
    /// fence waits, Signals and our actions (page mappings, presents)
    /// between its segments (`TARPON_PREPARED_LISTS=1`, `crate::queue`).
    #[cfg(any(windows, test))]
    pub(crate) fn oldest_segment_pushed(&self) -> Option<Instant> {
        self.queues
            .iter()
            .flat_map(|(_, items)| items.iter())
            .filter(|(item, ..)| matches!(item, Item::Segment(..)))
            .map(|&(_, at, _)| at)
            .min()
    }

    /// `TARPON_HEAPSYNC_COVER=1` (`crate::queue`): each queue from its
    /// head, the list segments nothing ahead of them on their queue holds
    /// back and whose own waits hold now, up to the first item that holds
    /// the queue back (a fence Wait not reached, a segment whose waits do
    /// not all hold, or one whose comparison is not known). A segment
    /// `seen` says was released before stands as released: its waits are
    /// not read again. `release` gets each released segment not seen
    /// before. Whether a segment not seen released is left held back.
    #[cfg(any(windows, test))]
    pub(crate) fn visit_released(
        &self,
        read: &dyn Fn(u64, u8) -> Option<u64>,
        fence: &dyn Fn(usize) -> u64,
        seen: &dyn Fn(&S) -> bool,
        release: &mut dyn FnMut(&S),
    ) -> bool {
        self.visit_released_with(read, fence, seen, release, None)
            .left
    }

    /// [`Self::visit_released`], and with `chain`
    /// (`TARPON_HEAPSYNC_COVER_CHAIN=1`) a wait that does not hold yet
    /// counts as met when GPU work already released writes its value at its
    /// bottom of pipe: a segment seen released (on any queue; `seen` must
    /// tell a segment `release` got in this walk), or work outside the held
    /// queues (`Chain::elsewhere`: a flight in the air, a piece just taken).
    /// Such a segment runs once that GPU work has run, with nothing more
    /// from the title, so it is released now. The walk is repeated while it
    /// releases something and something is left (a writer on a queue walked
    /// after its waiter).
    #[cfg(any(windows, test))]
    pub(crate) fn visit_released_with(
        &self,
        read: &dyn Fn(u64, u8) -> Option<u64>,
        fence: &dyn Fn(usize) -> u64,
        seen: &dyn Fn(&S) -> bool,
        release: &mut dyn FnMut(&S),
        chain: Option<&Chain<'_, S>>,
    ) -> Visited {
        let mut out = Visited::default();
        // Bounded: each pass but the last releases at least one segment.
        for _ in 0..8 {
            let mut left = false;
            let mut new = false;
            for (_, items) in &self.queues {
                let mut back = false;
                for (item, ..) in items {
                    match item {
                        Item::Segment(s, waits) => {
                            if seen(s) {
                                continue;
                            }
                            if back {
                                left = true;
                                continue;
                            }
                            // 0: every wait holds now; 1: one met by a
                            // released segment of the queues; 2: one met by
                            // work outside them.
                            let mut how = 0u8;
                            let met = waits.iter().all(|w| match w.holds(read) {
                                Some(true) => true,
                                Some(false) => match chain {
                                    Some(c) if self.released_writes(w, seen, c.will_write) => {
                                        how = how.max(1);
                                        true
                                    }
                                    Some(c) if (c.elsewhere)(w) => {
                                        how = 2;
                                        true
                                    }
                                    _ => false,
                                },
                                None => false,
                            });
                            if met {
                                release(s);
                                new = true;
                                match how {
                                    1 => out.via_held += 1,
                                    2 => out.via_elsewhere += 1,
                                    _ => {}
                                }
                            } else {
                                back = true;
                                left = true;
                            }
                        }
                        Item::FenceWait(f, v) => {
                            if !back && fence(*f) < *v {
                                back = true;
                            }
                        }
                        Item::Signal(..) | Item::Action(_) => {}
                    }
                }
            }
            out.left = left;
            if chain.is_none() || !new || !left {
                break;
            }
        }
        out
    }

    /// `TARPON_HEAPSYNC_COVER_CHAIN=1`: whether a segment of the queues
    /// seen released writes a value meeting `wait` at its bottom of pipe.
    #[cfg(any(windows, test))]
    fn released_writes(
        &self,
        wait: &ValueWait,
        seen: &dyn Fn(&S) -> bool,
        will_write: &dyn Fn(&S, &ValueWait) -> bool,
    ) -> bool {
        self.queues.iter().any(|(_, items)| {
            items.iter().any(|(item, ..)| match item {
                Item::Segment(p, _) => seen(p) && will_write(p, wait),
                _ => false,
            })
        })
    }

    /// Whether no queue holds anything and none is currently running.
    pub(crate) fn is_empty(&self) -> bool {
        self.running.is_empty() && self.queues.is_empty()
    }

    /// Whether `queue` holds anything or is running work outside the lock.
    pub(crate) fn holds_work(&self, queue: usize) -> bool {
        self.running.contains(&queue)
            || self
                .queues
                .iter()
                .any(|(q, items)| *q == queue && !items.is_empty())
    }

    /// Releases work held longer than `limit` at the heads of blocked
    /// queues, as if its waits held: the count of segments forced.
    // shortcut: a safety valve against waits nothing will satisfy (a write
    // we do not emulate), which would hold the title's fences back until
    // its 30 s watchdog ends the run; remove once runs show it never fires.
    pub(crate) fn force_older_than(&mut self, limit: Duration) -> Vec<(usize, Vec<ValueWait>)> {
        let mut forced = Vec::new();
        for (q, items) in &mut self.queues {
            if let Some((Item::Segment(_, waits), since, _)) = items.front_mut()
                && since.elapsed() >= limit
            {
                forced.push((*q, std::mem::take(waits)));
            }
        }
        forced
    }

    /// For the hang watchdog: every held item that names `fence` (a Signal
    /// of it or a Wait for it), as `queue name: #index (of n) what`, with
    /// what stands at its queue's head when that is something else.
    pub(crate) fn mentions(&self, fence: usize, name: &dyn Fn(usize) -> String) -> Vec<String> {
        let mut out = Vec::new();
        for (q, items) in &self.queues {
            for (i, (item, ..)) in items.iter().enumerate() {
                let what = match item {
                    Item::Signal(f, v) if *f == fence => format!("a Signal to {v}"),
                    Item::FenceWait(f, v) if *f == fence => format!("a Wait for {v}"),
                    _ => continue,
                };
                let head = if i == 0 {
                    String::new()
                } else {
                    match &items[0].0 {
                        Item::Segment(..) => ", behind a list segment at the head".to_string(),
                        Item::Signal(f, v) => format!(", behind a Signal of fence {f:#x} to {v}"),
                        Item::FenceWait(f, v) => {
                            format!(", behind a Wait for fence {f:#x} to reach {v}")
                        }
                        Item::Action(_) => ", behind work of ours".to_string(),
                    }
                };
                out.push(format!(
                    "queue {}: #{i} of {} {what}{head}",
                    name(*q),
                    items.len()
                ));
            }
        }
        out
    }

    /// What every queue holds, for the hang watchdog (`TARPON_HANG_DUMP`):
    /// a line per queue that holds items or runs work outside the lock,
    /// with how many items, how long its head has waited and what the head
    /// is (a segment's waits that do not hold; the value a fence Wait wants
    /// and the fence's value now). `name` names a queue. Reads nothing but
    /// `read` and `fence`, takes no lock.
    pub(crate) fn hang_lines(
        &self,
        read: &dyn Fn(u64, u8) -> Option<u64>,
        fence: &dyn Fn(usize) -> u64,
        name: &dyn Fn(usize) -> String,
    ) -> Vec<String> {
        let mut out = Vec::new();
        for (q, items) in &self.queues {
            let running = if self.running.contains(q) {
                ", running work outside the lock"
            } else {
                ""
            };
            let Some((head, since, _)) = items.front() else {
                continue;
            };
            let what = match head {
                Item::Segment(_, waits) => {
                    let unmet: Vec<String> = waits
                        .iter()
                        .filter(|w| w.holds(read) != Some(true))
                        .map(|w| {
                            format!(
                                "{:#x} ({} bytes, now {}) by comparison {} with {:#x} mask {:#x}",
                                w.address,
                                w.bytes,
                                read(w.address, w.bytes).map_or_else(
                                    || "unreadable".to_string(),
                                    |v| format!("{v:#x}")
                                ),
                                w.comparison,
                                w.reference,
                                w.mask
                            )
                        })
                        .collect();
                    if unmet.is_empty() {
                        format!("a list segment, its {} waits hold", waits.len())
                    } else {
                        format!(
                            "a list segment waiting for {} of its {} waits: {}",
                            unmet.len(),
                            waits.len(),
                            unmet.join("; ")
                        )
                    }
                }
                Item::Signal(f, v) => format!("a Signal of fence {f:#x} to {v}"),
                Item::FenceWait(f, v) => {
                    format!("a Wait for fence {f:#x} to reach {v} (now {})", fence(*f))
                }
                Item::Action(_) => "work of ours (page mappings or a present)".to_string(),
            };
            out.push(format!(
                "queue {}: {} held{running}; the head for {:.1} s: {what}",
                name(*q),
                items.len(),
                since.elapsed().as_secs_f64()
            ));
        }
        for q in &self.running {
            if !self.queues.iter().any(|(h, _)| h == q) {
                out.push(format!(
                    "queue {}: nothing held, running work outside the lock",
                    name(*q)
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    /// Memory, fences and a log of what ran, for a recording executor.
    #[derive(Default)]
    struct Fake {
        memory: HashMap<u64, u64>,
        fences: HashMap<usize, u64>,
        log: Vec<String>,
        /// Bottom-of-pipe writes of each segment: (address, value).
        writes: HashMap<&'static str, Vec<(u64, u64)>>,
        /// Per-segment hazard flags for `can_join_batch`.
        flags: HashMap<&'static str, BatchFlags>,
        /// Flights in the air (`TARPON_EARLY_PUMP=1`), oldest first: their
        /// bottom-of-pipe writes and the fence value their queue signals at
        /// their landing. The pump asks them newest first.
        flights: Vec<AirFlight>,
    }

    /// One flight in the air of a [`Fake`]: its bottom-of-pipe writes
    /// (address, value) and the fence it signals at its landing.
    #[derive(Default)]
    struct AirFlight {
        is_async: bool,
        queue_fence_value: u64,
        writes: Vec<(u64, u64)>,
    }

    fn ge(address: u64, reference: u64) -> ValueWait {
        ValueWait {
            address,
            bytes: 8,
            comparison: GREATER_EQUAL,
            reference,
            mask: u64::MAX,
        }
    }

    /// `TARPON_HEAPSYNC_COVER=1`: a segment counts as released when
    /// nothing ahead of it on its queue holds it back and its own waits hold;
    /// one seen released before stands; one behind a fence Wait not reached,
    /// or behind a segment whose waits do not hold, is left back until they
    /// do.
    #[test]
    fn released_segments_are_those_nothing_holds_back() {
        let mut held: Held<&'static str> = Held::new();
        held.push(1, Item::Segment("a", Vec::new()));
        held.push(1, Item::Segment("b", vec![ge(0x100, 2)]));
        held.push(1, Item::Segment("c", Vec::new()));
        held.push(2, Item::Segment("x", Vec::new()));
        held.push(2, Item::FenceWait(7, 3));
        held.push(2, Item::Segment("y", Vec::new()));
        held.push(3, Item::Signal(7, 1));
        held.push(3, Item::Segment("z", vec![ge(0x200, 1)]));
        let memory = RefCell::new(HashMap::from([(0x100u64, 1u64), (0x200, 1)]));
        let fences = RefCell::new(HashMap::from([(7usize, 0u64)]));
        let seen: RefCell<Vec<&'static str>> = RefCell::new(Vec::new());
        let walk = || {
            let read = |a: u64, _| memory.borrow().get(&a).copied();
            let fence = |f: usize| *fences.borrow().get(&f).unwrap_or(&0);
            let mut new = Vec::new();
            let left =
                held.visit_released(&read, &fence, &|s| seen.borrow().contains(s), &mut |s| {
                    new.push(*s)
                });
            seen.borrow_mut().extend(new.iter().copied());
            (new, left)
        };
        // b's wait does not hold: b and c behind it stay back; y is behind
        // the fence Wait; z's wait holds behind a Signal.
        assert_eq!(walk(), (vec!["a", "x", "z"], true));
        // Nothing new: those seen stand, the rest still back.
        assert_eq!(walk(), (Vec::new(), true));
        memory.borrow_mut().insert(0x100, 2);
        assert_eq!(walk(), (vec!["b", "c"], true));
        fences.borrow_mut().insert(7, 3);
        assert_eq!(walk(), (vec!["y"], false));
        // A wait on memory that cannot be read, or a comparison not known,
        // holds its queue back.
        let mut held: Held<&'static str> = Held::new();
        let mut odd = ge(0x300, 0);
        odd.comparison = 99;
        held.push(1, Item::Segment("u", vec![ge(0x400, 0)]));
        held.push(1, Item::Segment("v", Vec::new()));
        held.push(2, Item::Segment("w", vec![odd]));
        let read = |a: u64, _| memory.borrow().get(&a).copied();
        let fence = |_| 0;
        let mut got = Vec::new();
        assert!(held.visit_released(&read, &fence, &|_| false, &mut |s| got.push(*s)));
        assert!(got.is_empty(), "{got:?}");
    }

    /// `TARPON_HEAPSYNC_COVER_CHAIN=1`: a wait not holding yet counts as
    /// met when a released segment (on any queue, also one walked after the
    /// waiter) or work outside the queues writes its value; a writer not
    /// released itself (behind a wait the title meets from the CPU), a value
    /// that does not meet the wait, or no writer at all keep it back. Without
    /// the chain the walk is the plain one.
    #[test]
    fn segments_behind_released_gpu_writes_are_released() {
        let mut held: Held<&'static str> = Held::new();
        // Queue 1: c1 waits for p2's write (queue 2, walked later); d1 behind
        // it has no waits.
        held.push(1, Item::Segment("c1", vec![ge(0x100, 5)]));
        held.push(1, Item::Segment("d1", Vec::new()));
        held.push(2, Item::Segment("p2", Vec::new()));
        // Queue 3: e3 waits for a flight in the air (0x200).
        held.push(3, Item::Segment("e3", vec![ge(0x200, 1)]));
        // Queue 4: g4 waits for a CPU label; h4 waits for g4's write: both back.
        held.push(4, Item::Segment("g4", vec![ge(0x300, 1)]));
        held.push(4, Item::Segment("h4", vec![ge(0x400, 1)]));
        // Queue 5: k5 waits for a value p2 writes too low.
        held.push(5, Item::Segment("k5", vec![ge(0x500, 9)]));
        let writes: HashMap<&str, Vec<(u64, u64)>> = HashMap::from([
            ("p2", vec![(0x100, 5), (0x500, 3)]),
            ("g4", vec![(0x400, 1)]),
        ]);
        let will_write = |s: &&'static str, w: &ValueWait| {
            writes.get(s).is_some_and(|v| {
                v.iter()
                    .rev()
                    .find(|&&(a, _)| a == w.address)
                    .is_some_and(|&(_, value)| w.holds_for(value) == Some(true))
            })
        };
        let elsewhere = |w: &ValueWait| w.address == 0x200;
        let chain = Chain {
            will_write: &will_write,
            elsewhere: &elsewhere,
        };
        let read = |_: u64, _| Some(0u64);
        let fence = |_| 0;
        let seen: RefCell<Vec<&'static str>> = RefCell::new(Vec::new());
        // The plain walk: only p2 (no waits).
        let plain = held.visit_released_with(
            &read,
            &fence,
            &|s| seen.borrow().contains(s),
            &mut |s| seen.borrow_mut().push(*s),
            None,
        );
        assert_eq!(*seen.borrow(), vec!["p2"]);
        assert_eq!(
            plain,
            Visited {
                left: true,
                via_held: 0,
                via_elsewhere: 0
            }
        );
        seen.borrow_mut().clear();
        let chained = held.visit_released_with(
            &read,
            &fence,
            &|s| seen.borrow().contains(s),
            &mut |s| seen.borrow_mut().push(*s),
            Some(&chain),
        );
        // First pass: p2, e3 (in the air); second: c1 (p2 released), d1.
        assert_eq!(*seen.borrow(), vec!["p2", "e3", "c1", "d1"]);
        assert_eq!(
            chained,
            Visited {
                left: true,
                via_held: 1,
                via_elsewhere: 1
            }
        );
        // The CPU label moves: g4, then h4 behind g4's write.
        let read = |a: u64, _| Some(u64::from(a == 0x300));
        let more = held.visit_released_with(
            &read,
            &fence,
            &|s| seen.borrow().contains(s),
            &mut |s| seen.borrow_mut().push(*s),
            Some(&chain),
        );
        assert_eq!(*seen.borrow(), vec!["p2", "e3", "c1", "d1", "g4", "h4"]);
        assert_eq!(
            more,
            Visited {
                left: true,
                via_held: 1,
                via_elsewhere: 0
            }
        );
    }

    fn pump_with(
        held: &mut Held<&'static str>,
        fake: &RefCell<Fake>,
        coalesce: bool,
        max_lists: usize,
    ) -> Pumped {
        let read = |a: u64, _| Some(*fake.borrow().memory.get(&a).unwrap_or(&0));
        let fence = |f: usize| *fake.borrow().fences.get(&f).unwrap_or(&0);
        let will_write = |seg: &&'static str, wait: &ValueWait| {
            fake.borrow()
                .writes
                .get(seg)
                .and_then(|writes| {
                    writes
                        .iter()
                        .rev()
                        .find(|&&(addr, _)| addr == wait.address)
                        .map(|&(_, v)| wait.holds_for(v) == Some(true))
                })
                .unwrap_or(false)
        };
        // `TARPON_EARLY_PUMP=1`: the flights in the air, newest first.
        let in_air_will_write = |wait: &ValueWait| -> Option<InAir> {
            fake.borrow().flights.iter().rev().find_map(|flight| {
                flight
                    .writes
                    .iter()
                    .rev()
                    .find(|&&(addr, _)| addr == wait.address)
                    .filter(|&&(_, v)| wait.holds_for(v) == Some(true))
                    .map(|_| InAir {
                        is_async: flight.is_async,
                        queue_fence_value: flight.queue_fence_value,
                    })
            })
        };
        let can_join = |piece: &[(&'static str, bool)], next: &&'static str| {
            let f = fake.borrow();
            let existing = piece.iter().fold(BatchFlags::default(), |acc, (s, _)| {
                acc.merge(f.flags.get(s).copied().unwrap_or_default())
            });
            let next_flags = f.flags.get(next).copied().unwrap_or_default();
            can_join_batch(existing, next_flags, piece.len(), max_lists)
        };
        let mut run = |segments: Vec<(&'static str, bool)>, in_air_waits: Vec<InAir>| {
            let mut f = fake.borrow_mut();
            if !in_air_waits.is_empty() {
                let waits: Vec<String> = in_air_waits
                    .iter()
                    .map(|w| {
                        format!(
                            "{}:{}",
                            if w.is_async { "async" } else { "main" },
                            w.queue_fence_value
                        )
                    })
                    .collect();
                f.log.push(format!("wait {}", waits.join(",")));
            }
            let mut names = Vec::with_capacity(segments.len());
            for (s, barrier) in &segments {
                for (a, v) in f.writes.get(s).cloned().unwrap_or_default() {
                    f.memory.insert(a, v);
                }
                if *barrier {
                    names.push(format!("|{s}"));
                } else {
                    names.push((*s).to_owned());
                }
            }
            f.log.push(format!("run: {}", names.join(" ")));
        };
        let mut signal = |fence: usize, value: u64| {
            let mut f = fake.borrow_mut();
            f.fences.insert(fence, value);
            f.log.push(format!("signal {fence} {value}"));
        };
        held.pump(&mut World {
            read: &read,
            fence: &fence,
            will_write: &will_write,
            in_air_will_write: Some(&in_air_will_write),
            can_join: &can_join,
            coalesce,
            run: &mut run,
            signal: &mut signal,
        })
    }

    fn pump(held: &mut Held<&'static str>, fake: &RefCell<Fake>) -> Pumped {
        pump_with(held, fake, false, 64)
    }

    fn pump_coalesced(held: &mut Held<&'static str>, fake: &RefCell<Fake>) -> Pumped {
        pump_with(held, fake, true, 64)
    }

    #[test]
    fn comparisons_test_the_masked_value() {
        let read = |_, _| Some(0x1_0000_0005);
        let w = |comparison, reference| ValueWait {
            address: 8,
            bytes: 4,
            comparison,
            reference,
            mask: 0xffff_ffff,
        };
        let expect = [
            (NEVER, false),
            (LESS, false),
            (EQUAL, true),
            (LESS_EQUAL, true),
            (GREATER, false),
            (NOT_EQUAL, false),
            (GREATER_EQUAL, true),
            (ALWAYS, true),
        ];
        for (cmp, holds) in expect {
            assert_eq!(w(cmp, 5).holds(&read), Some(holds), "comparison {cmp}");
            assert_eq!(
                w(cmp, 5).holds_for(0x1_0000_0005),
                Some(holds),
                "holds_for {cmp}"
            );
        }
        assert_eq!(w(LESS, 6).holds(&read), Some(true));
        assert_eq!(w(GREATER, 4).holds(&read), Some(true));
        assert_eq!(w(0, 5).holds(&read), None, "unknown comparison");
        assert_eq!(w(9, 5).holds(&read), None);
        assert_eq!(w(0, 5).holds_for(5), None);
        assert_eq!(w(EQUAL, 5).holds(&|_, _| None), None, "unreadable memory");
    }

    /// A wait is tested after the earlier segments of its own queue ran:
    /// one that sets the value back holds the next segment's wait.
    #[test]
    fn a_wait_reads_what_earlier_segments_of_its_queue_wrote() {
        let fake = RefCell::new(Fake::default());
        fake.borrow_mut().memory.insert(0x100, 1);
        fake.borrow_mut().writes.insert("reset", vec![(0x100, 0)]);
        let eq = |reference| ValueWait {
            address: 0x100,
            bytes: 8,
            comparison: EQUAL,
            reference,
            mask: u64::MAX,
        };
        let mut held = Held::default();
        held.push(1, Item::Segment("reset", vec![]));
        held.push(1, Item::Segment("after", vec![eq(1)]));
        pump(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            ["run: reset"],
            "the wait reads the 0 the reset wrote"
        );
        assert!(held.holds_work(1));
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: reset", "run: after"]);
    }

    /// The compute queue's list waits for a value the graphics queue's list
    /// writes at its end: it runs after it.
    #[test]
    fn a_list_waits_for_another_queues_write() {
        let fake = RefCell::new(Fake::default());
        fake.borrow_mut().writes.insert("draw", vec![(0x100, 7)]);
        let mut held = Held::default();
        held.push(2, Item::Segment("depth", vec![ge(0x100, 7)]));
        let p = pump(&mut held, &fake);
        assert_eq!(
            (p.pieces, p.segments),
            (0, 0),
            "held: the value is not there"
        );
        assert!(held.holds_work(2));
        held.push(1, Item::Segment("draw", vec![]));
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: draw", "run: depth"]);
        assert_eq!((p.pieces, p.segments, p.waited.len()), (2, 2, 1));
        assert_eq!(p.waited[0].0, 2);
        assert!(!held.holds_work(2));
    }

    #[test]
    fn a_wait_that_holds_defers_nothing() {
        let fake = RefCell::new(Fake::default());
        fake.borrow_mut().memory.insert(0x100, 9);
        let mut held = Held::default();
        held.push(2, Item::Segment("a", vec![ge(0x100, 7)]));
        held.push(2, Item::Segment("b", vec![]));
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: a b"], "one piece");
        assert_eq!((p.pieces, p.waited.len()), (1, 0));
    }

    /// A list's second segment waits for a value the other queue writes
    /// after reading what the first segment wrote: the cut is what lets
    /// both make progress.
    #[test]
    fn chained_waits_across_two_queues() {
        let fake = RefCell::new(Fake::default());
        {
            let mut f = fake.borrow_mut();
            f.writes.insert("c1", vec![(0x10, 1)]);
            f.writes.insert("g1", vec![(0x20, 1)]);
            f.writes.insert("c2", vec![(0x30, 1)]);
        }
        let mut held = Held::default();
        // Compute: [wait 0x08][c1, writes 0x10][wait 0x20][c2, writes 0x30].
        held.push(2, Item::Segment("c1", vec![ge(0x08, 1)]));
        held.push(2, Item::Segment("c2", vec![ge(0x20, 1)]));
        // Graphics: [g0, writes 0x08], [wait 0x10][g1, writes 0x20], [wait 0x30][g2].
        held.push(1, Item::Segment("g0", vec![]));
        fake.borrow_mut().writes.insert("g0", vec![(0x08, 1)]);
        held.push(1, Item::Segment("g1", vec![ge(0x10, 1)]));
        held.push(1, Item::Segment("g2", vec![ge(0x30, 1)]));
        let p = pump(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            ["run: g0", "run: c1", "run: g1", "run: c2", "run: g2"]
        );
        assert_eq!(p.pieces, 5, "legacy per-queue mode keeps 5 pieces");
        assert!(held.blocked(&|_, _| Some(0)).is_empty());
    }

    /// Coalesced mode joins the entire cross-queue BoP chain into a single
    /// host submission with a UAV barrier before every BoP-unblocked segment.
    #[test]
    fn coalesced_chained_bop_waits_join_into_one_piece_with_barriers() {
        let fake = RefCell::new(Fake::default());
        {
            let mut f = fake.borrow_mut();
            f.writes.insert("g0", vec![(0x08, 1)]);
            f.writes.insert("c1", vec![(0x10, 1)]);
            f.writes.insert("g1", vec![(0x20, 1)]);
            f.writes.insert("c2", vec![(0x30, 1)]);
        }
        let mut held = Held::default();
        held.push(2, Item::Segment("c1", vec![ge(0x08, 1)]));
        held.push(2, Item::Segment("c2", vec![ge(0x20, 1)]));
        // First pump marks c1 as waiting (not fresh).
        assert_eq!(pump_coalesced(&mut held, &fake).pieces, 0);
        held.push(1, Item::Segment("g0", vec![]));
        held.push(1, Item::Segment("g1", vec![ge(0x10, 1)]));
        held.push(1, Item::Segment("g2", vec![ge(0x30, 1)]));
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: g0 |c1 |g1 |c2 |g2"]);
        assert_eq!(p.pieces, 1);
        assert_eq!(p.segments, 5);
        assert_eq!(p.coalesced_bop_waits, 4);
        assert_eq!(p.hazard_splits, 0);
        assert_eq!(
            p.waited.len(),
            4,
            "c1, g1, c2, g2 each waited once before BoP unblocked them"
        );
        assert!(held.is_empty());
    }

    /// `TARPON_EARLY_PUMP=1` (D3 step 0): a wait a flight in the air's
    /// bottom-of-pipe write satisfies lets its segment go before that flight
    /// lands: the piece waits on the flight's fence value at its head, on
    /// the GPU, and runs behind it (the segment's barrier marks the piece's
    /// head wait).
    #[test]
    fn an_in_air_flight_satisfies_a_wait_and_the_piece_waits_on_its_fence() {
        let fake = RefCell::new(Fake {
            flights: vec![AirFlight {
                is_async: false,
                queue_fence_value: 9,
                writes: vec![(0x1000, 7)],
            }],
            ..Default::default()
        });
        let mut held = Held::default();
        held.push(1, Item::Segment("a", vec![ge(0x1000, 7)]));
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!((p.pieces, p.segments), (1, 1));
        assert_eq!(p.coalesced_bop_waits, 1);
        assert_eq!(p.coalesced_bop_waits_in_air, 1);
        assert_eq!(fake.borrow().log, ["wait main:9", "run: |a"]);
        assert!(held.is_empty());
    }

    /// With no flight in the air, a wait memory and no piece segment
    /// satisfies stays held, as before the switch.
    #[test]
    fn a_wait_no_flight_in_the_air_writes_stays_held() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(1, Item::Segment("a", vec![ge(0x1000, 7)]));
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(
            (p.pieces, p.segments, p.coalesced_bop_waits_in_air),
            (0, 0, 0)
        );
        assert!(fake.borrow().log.is_empty());
        assert!(held.holds_work(1));
    }

    /// A flight in the air that writes the address at a value the wait does
    /// not satisfy leaves it held.
    #[test]
    fn an_in_air_flight_writing_an_unholding_value_stays_held() {
        let fake = RefCell::new(Fake {
            flights: vec![
                // The last write at the address is the one asked: 6 < 7.
                AirFlight {
                    is_async: false,
                    queue_fence_value: 9,
                    writes: vec![(0x1000, 7), (0x1000, 6)],
                },
                // Another address does not satisfy it either.
                AirFlight {
                    is_async: false,
                    queue_fence_value: 10,
                    writes: vec![(0x2000, 7)],
                },
            ],
            ..Default::default()
        });
        let mut held = Held::default();
        held.push(1, Item::Segment("a", vec![ge(0x1000, 7)]));
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(
            (p.pieces, p.segments, p.coalesced_bop_waits_in_air),
            (0, 0, 0)
        );
        assert!(fake.borrow().log.is_empty());
        assert!(held.holds_work(1));
    }

    /// The piece's waits deduplicate to one per host queue at the highest
    /// value asked of it (a flight signalling that value reaches every wait
    /// for a lower one of the same fence), the queues' segments keep their
    /// order, and the async queue's wait stands apart from the main one's.
    #[test]
    fn in_air_waits_dedupe_one_per_host_queue_and_keep_the_order() {
        let fake = RefCell::new(Fake {
            flights: vec![
                AirFlight {
                    is_async: false,
                    queue_fence_value: 5,
                    writes: vec![(0x1000, 7)],
                },
                AirFlight {
                    is_async: false,
                    queue_fence_value: 8,
                    writes: vec![(0x2000, 9)],
                },
                AirFlight {
                    is_async: true,
                    queue_fence_value: 4,
                    writes: vec![(0x3000, 11)],
                },
            ],
            ..Default::default()
        });
        let mut held = Held::default();
        held.push(1, Item::Segment("a", vec![ge(0x1000, 7)]));
        held.push(1, Item::Segment("c", vec![ge(0x2000, 9)]));
        held.push(2, Item::Segment("b", vec![ge(0x3000, 11)]));
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!((p.pieces, p.segments), (1, 3));
        assert_eq!(p.coalesced_bop_waits, 3);
        assert_eq!(p.coalesced_bop_waits_in_air, 3);
        // `a` and `c` wait for the main fence at 5 and 8: one wait at 8.
        // `b` waits for the async fence at 4: its own wait. The piece runs
        // `a` then `c` (one queue, its order) then `b`.
        assert_eq!(fake.borrow().log, ["wait main:8,async:4", "run: |a |c |b"]);
        assert!(held.is_empty());
    }

    /// A submission-phase hazard (e.g., GPU write before CPU read, or title
    /// copy before explicit texture upload) flushes the piece and its deferred
    /// signals before running the conflicting segment.
    #[test]
    fn coalesced_hazard_split_flushes_piece_and_signals_first() {
        let fake = RefCell::new(Fake::default());
        {
            let mut f = fake.borrow_mut();
            f.writes.insert("gpu_prod", vec![(0x100, 1)]);
            f.flags.insert(
                "gpu_prod",
                BatchFlags {
                    has_gpu_write: true,
                    ..Default::default()
                },
            );
            f.flags.insert(
                "cpu_reader",
                BatchFlags {
                    has_cpu_read: true,
                    ..Default::default()
                },
            );
            f.flags.insert(
                "title_copier",
                BatchFlags {
                    has_title_copy: true,
                    ..Default::default()
                },
            );
            f.flags.insert(
                "tex_user",
                BatchFlags {
                    has_textures: true,
                    ..Default::default()
                },
            );
        }
        let mut held = Held::default();
        held.push(2, Item::Segment("cpu_reader", vec![ge(0x100, 1)]));
        held.push(1, Item::Segment("gpu_prod", vec![]));
        held.push(1, Item::Signal(7, 42));
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            ["run: gpu_prod", "signal 7 42", "run: cpu_reader"],
            "hazard split flushed gpu_prod and its deferred signal before cpu_reader"
        );
        assert_eq!(p.pieces, 2);
        assert_eq!(p.hazard_splits, 1);
        assert_eq!(p.coalesced_bop_waits, 0);

        // Title copy followed by explicit texture upload also splits.
        fake.borrow_mut().log.clear();
        held.push(1, Item::Segment("title_copier", vec![]));
        held.push(2, Item::Segment("tex_user", vec![]));
        let p2 = pump_coalesced(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: title_copier", "run: tex_user"]);
        assert_eq!(p2.pieces, 2);
        assert_eq!(p2.hazard_splits, 1);
    }

    /// Batch list cap (`max_lists`) splits oversized coalesced pieces across
    /// queue boundaries without breaking a single queue's own submission.
    #[test]
    fn coalesced_max_lists_cap_splits_piece() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(1, Item::Segment("a", vec![]));
        held.push(1, Item::Segment("b", vec![]));
        held.push(2, Item::Segment("c", vec![]));
        held.push(2, Item::Segment("d", vec![]));
        held.push(3, Item::Segment("e", vec![]));
        let p = pump_with(&mut held, &fake, true, 2);
        assert_eq!(fake.borrow().log, ["run: a b", "run: c d", "run: e"]);
        assert_eq!(p.pieces, 3);
        assert_eq!(p.segments, 5);
        assert_eq!(p.hazard_splits, 2);
    }

    /// Consecutive ready segments on the same queue (e.g., one multi-list
    /// submission containing mixed GPU writes, CPU copies/fills, and texture
    /// uploads) are never split by `can_join`, while a cross-queue BoP-dependent
    /// compute segment still coalesces onto that piece.
    #[test]
    fn coalesced_never_splits_same_queue_consecutive_segments() {
        let fake = RefCell::new(Fake::default());
        {
            let mut f = fake.borrow_mut();
            f.flags.insert(
                "g0",
                BatchFlags {
                    has_gpu_write: true,
                    ..Default::default()
                },
            );
            f.flags.insert(
                "g1",
                BatchFlags {
                    has_title_copy: true,
                    has_cpu_read: true,
                    ..Default::default()
                },
            );
            f.flags.insert(
                "g2",
                BatchFlags {
                    has_textures: true,
                    has_gpu_write: true,
                    ..Default::default()
                },
            );
            f.writes.insert("g2", vec![(0x200, 1)]);
            f.flags.insert(
                "c0",
                BatchFlags {
                    has_gpu_write: true,
                    ..Default::default()
                },
            );
        }
        let mut held = Held::default();
        held.push(2, Item::Segment("c0", vec![ge(0x200, 1)]));
        assert_eq!(pump_coalesced(&mut held, &fake).pieces, 0);
        held.push(1, Item::Segment("g0", vec![]));
        held.push(1, Item::Segment("g1", vec![]));
        held.push(1, Item::Segment("g2", vec![]));
        // Even with max_lists=2, same-queue g0..g2 are never shredded, and with max_lists=64 c0 joins too.
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: g0 g1 g2 |c0"]);
        assert_eq!(p.pieces, 1);
        assert_eq!(p.segments, 4);
        assert_eq!(p.coalesced_bop_waits, 1);
        assert_eq!(p.hazard_splits, 0);

        // Even when a single queue has more segments than `max_lists`, it stays one piece.
        fake.borrow_mut().log.clear();
        held.push(1, Item::Segment("g0", vec![]));
        held.push(1, Item::Segment("g1", vec![]));
        held.push(1, Item::Segment("g2", vec![]));
        let p2 = pump_with(&mut held, &fake, true, 2);
        assert_eq!(fake.borrow().log, ["run: g0 g1 g2"]);
        assert_eq!(p2.pieces, 1);
        assert_eq!(p2.hazard_splits, 0);
    }

    /// Deferred `Item::Signal` stays after its piece completes, while another
    /// queue's `Item::FenceWait` for that pending signal joins behind a barrier.
    #[test]
    fn coalesced_deferred_signal_unblocks_fence_wait_with_barrier() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(1, Item::Segment("work", vec![]));
        held.push(1, Item::Signal(5, 3));
        held.push(1, Item::Segment("more", vec![]));
        held.push(2, Item::FenceWait(5, 3));
        held.push(2, Item::Segment("consumer", vec![]));
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            ["run: work more |consumer", "signal 5 3"]
        );
        assert_eq!(p.pieces, 1);
        assert_eq!(p.segments, 3);
        assert_eq!(fake.borrow().fences.get(&5), Some(&3));
    }

    /// Order within a queue never changes in coalesced mode: a later segment
    /// whose waits hold does not pass a held one on the same queue.
    #[test]
    fn coalesced_preserves_per_queue_fifo_order() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("first", vec![ge(0x100, 1)]));
        held.push(2, Item::Segment("second", vec![]));
        held.push(1, Item::Segment("independent", vec![]));
        let p1 = pump_coalesced(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: independent"]);
        assert_eq!(p1.pieces, 1);
        assert!(held.holds_work(2));
        fake.borrow_mut().memory.insert(0x100, 1);
        let p2 = pump_coalesced(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: independent", "run: first second"]);
        assert_eq!(p2.pieces, 1);
        assert!(held.is_empty());
    }

    /// Order within a queue never changes: a later segment whose waits hold
    /// does not pass a held one.
    #[test]
    fn a_queue_keeps_its_order() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("first", vec![ge(0x100, 1)]));
        held.push(2, Item::Segment("second", vec![]));
        pump(&mut held, &fake);
        assert!(fake.borrow().log.is_empty());
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: first second"]);
    }

    /// A Signal behind held work is delivered after it: the title's fence
    /// (and its memory) does not move before the work ran.
    #[test]
    fn a_signal_waits_for_the_work_before_it() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("work", vec![ge(0x100, 1)]));
        held.push(2, Item::Signal(5, 3));
        held.push(2, Item::Segment("after", vec![]));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().fences.get(&5), None, "not signalled yet");
        fake.borrow_mut().memory.insert(0x100, 1);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: work", "signal 5 3", "run: after"]);
    }

    #[test]
    fn a_fence_wait_holds_its_queue() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::FenceWait(5, 2));
        held.push(2, Item::Segment("after", vec![]));
        pump(&mut held, &fake);
        assert!(fake.borrow().log.is_empty());
        held.push(1, Item::Signal(5, 2));
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["signal 5 2", "run: after"]);
    }

    /// The frame ends with work held: it stays held (and is reported), and
    /// the next frame's write releases it.
    #[test]
    fn work_held_at_the_frames_end_stays_held() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("late", vec![ge(0x100, 2)]));
        held.push(2, Item::Signal(5, 1));
        pump(&mut held, &fake);
        let read = |a: u64, _| Some(*fake.borrow().memory.get(&a).unwrap_or(&0));
        assert!(!held.is_empty());
        let blocked = held.blocked(&read);
        assert_eq!(blocked.len(), 1);
        assert_eq!(
            (blocked[0].0, blocked[0].1, blocked[0].3.clone()),
            (2, 2, vec![ge(0x100, 2)])
        );
        fake.borrow_mut().memory.insert(0x100, 2);
        let p = pump(&mut held, &fake);
        assert_eq!(p.waited.len(), 1);
        assert!(held.is_empty());
        assert_eq!(fake.borrow().log, ["run: late", "signal 5 1"]);
    }

    #[test]
    fn unknown_comparisons_are_counted_and_do_not_hold_work() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        let odd = ValueWait {
            address: 0x100,
            bytes: 4,
            comparison: 12,
            reference: 1,
            mask: 0xffff_ffff,
        };
        held.push(2, Item::Segment("odd", vec![odd]));
        let p = pump(&mut held, &fake);
        assert_eq!((p.segments, p.unknown), (1, 1));
    }

    #[test]
    fn the_valve_releases_only_old_heads() {
        let fake = RefCell::new(Fake::default());
        let mut held = Held::default();
        held.push(2, Item::Segment("stuck", vec![ge(0x100, 1)]));
        assert!(held.force_older_than(Duration::from_secs(60)).is_empty());
        let forced = held.force_older_than(Duration::ZERO);
        assert_eq!(forced, [(2, vec![ge(0x100, 1)])]);
        pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: stuck"]);
    }

    #[test]
    fn batch_flags_and_can_join_enforce_phase_hazards_and_caps() {
        let clean = BatchFlags::default();
        let gpu_write = BatchFlags {
            has_gpu_write: true,
            ..Default::default()
        };
        let title_copy = BatchFlags {
            has_title_copy: true,
            has_cpu_read: true,
            ..Default::default()
        };
        let cpu_read = BatchFlags {
            has_cpu_read: true,
            ..Default::default()
        };
        let after = BatchFlags {
            has_after: true,
            ..Default::default()
        };
        let tex = BatchFlags {
            has_textures: true,
            ..Default::default()
        };

        assert!(can_join_batch(clean, clean, 1, 64));
        assert!(
            can_join_batch(gpu_write, tex, 1, 64),
            "GPU write -> texture upload is safe"
        );
        assert!(
            can_join_batch(gpu_write, gpu_write, 1, 64),
            "GPU write -> GPU write is safe"
        );
        assert!(
            !can_join_batch(gpu_write, cpu_read, 1, 64),
            "GPU write -> CPU read splits"
        );
        assert!(
            !can_join_batch(after, cpu_read, 1, 64),
            "defer_after -> CPU read splits"
        );
        assert!(
            !can_join_batch(title_copy, tex, 1, 64),
            "title copy -> texture upload splits"
        );
        assert!(
            !can_join_batch(after, tex, 1, 64),
            "defer_after -> texture upload splits"
        );
        assert!(!can_join_batch(clean, clean, 64, 64), "cap reached splits");
    }

    thread_local! {
        /// What ran, in order, for tests whose actions log too (an action
        /// is `Send + 'static`, so it cannot borrow a test's `Fake`).
        static ORDER: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    fn logged(what: &str) {
        ORDER.with(|o| o.borrow_mut().push(what.to_owned()));
    }

    fn act(name: &'static str) -> Item<&'static str> {
        Item::Action(Box::new(move || logged(&format!("act {name}"))))
    }

    /// Pumps with no waits, logging pieces and actions to [`ORDER`].
    fn pump_ordered(held: &mut Held<&'static str>, coalesce: bool) -> Vec<String> {
        ORDER.with(|o| o.borrow_mut().clear());
        let read = |_: u64, _| Some(0u64);
        let fence = |_: usize| 0u64;
        let no_write = |_: &&'static str, _: &ValueWait| false;
        let no_in_air = |_: &ValueWait| None;
        let join = |_: &[(&'static str, bool)], _: &&'static str| true;
        let mut run = |segments: Vec<(&'static str, bool)>, _in_air_waits: Vec<InAir>| {
            let names: Vec<&str> = segments.iter().map(|(s, _)| *s).collect();
            logged(&format!("run: {}", names.join(" ")));
        };
        let mut signal = |f: usize, v: u64| logged(&format!("signal {f} {v}"));
        held.pump(&mut World {
            read: &read,
            fence: &fence,
            will_write: &no_write,
            in_air_will_write: Some(&no_in_air),
            can_join: &join,
            coalesce,
            run: &mut run,
            signal: &mut signal,
        });
        ORDER.with(|o| o.borrow().clone())
    }

    /// An action keeps its place in its queue in both pumps: the work before
    /// it runs first, and nothing after it joins that work. Other queues
    /// still join.
    #[test]
    fn an_action_runs_between_its_queues_work() {
        for coalesce in [false, true] {
            let mut held = Held::default();
            held.push(1, Item::Segment("a", vec![]));
            held.push(1, act("map"));
            held.push(1, Item::Segment("b", vec![]));
            let order = pump_ordered(&mut held, coalesce);
            assert_eq!(
                order,
                ["run: a", "act map", "run: b"],
                "coalesce {coalesce}"
            );
            assert!(held.is_empty());
        }
        // A signal before the action is delivered before it.
        let mut held = Held::default();
        held.push(1, Item::Segment("a", vec![]));
        held.push(1, Item::Signal(9, 1));
        held.push(1, act("map"));
        held.push(1, Item::Segment("b", vec![]));
        assert_eq!(
            pump_ordered(&mut held, true),
            ["run: a", "signal 9 1", "act map", "run: b"]
        );
    }

    /// Taken for the submit worker, an action ends its queue's part of a
    /// piece and comes out on its own once that piece was handed over;
    /// coalescing, another queue's ready work still joins the piece. The
    /// work after the action comes next.
    #[test]
    fn take_ready_hands_out_an_action_after_its_queues_work() {
        let read = |_: u64, _| Some(0u64);
        let fence = |_: usize| 0u64;
        let no_write = |_: &&str, _: &ValueWait| false;
        let join = |_: &[(&str, bool)], _: &&str| true;
        for coalesce in [true, false] {
            let mut held = Held::default();
            held.push(1, Item::Segment("a", vec![]));
            held.push(1, act("map"));
            held.push(1, Item::Segment("b", vec![]));
            held.push(2, Item::Segment("c", vec![]));
            let take = |held: &mut Held<&'static str>| {
                held.take_ready_with(&read, &fence, &no_write, None, &join, coalesce)
            };

            let Some(Ready::Segments {
                queues, segments, ..
            }) = take(&mut held)
            else {
                panic!("expected segments first (coalesce {coalesce})");
            };
            let expected: &[(&str, bool)] = if coalesce {
                &[("a", false), ("c", false)]
            } else {
                &[("a", false)]
            };
            assert_eq!(segments, expected);
            assert!(held.holds_work(1), "running until finished");
            // While queue 1 is handed over, its action stays; per queue,
            // queue 2's work comes out on its own.
            match take(&mut held) {
                None => assert!(coalesce),
                Some(Ready::Segments {
                    queues, segments, ..
                }) => {
                    assert!(!coalesce);
                    assert_eq!(segments, [("c", false)]);
                    held.finish_running(&queues);
                }
                Some(_) => {
                    panic!("the action came out while its queue's work was being handed over")
                }
            }
            held.finish_running(&queues);
            let Some(Ready::Action { queue, run }) = take(&mut held) else {
                panic!("expected the action (coalesce {coalesce})");
            };
            assert_eq!(queue, 1);
            assert!(held.holds_work(queue), "running until the action returns");
            assert!(
                take(&mut held).is_none(),
                "the next segment cannot pass the action"
            );
            ORDER.with(|o| o.borrow_mut().clear());
            run();
            held.finish_running(&[queue]);
            assert_eq!(ORDER.with(|o| o.borrow().clone()), ["act map"]);
            let mut rest = Vec::new();
            while let Some(Ready::Segments {
                queues, segments, ..
            }) = take(&mut held)
            {
                rest.extend(segments.into_iter().map(|(s, _)| s));
                held.finish_running(&queues);
            }
            assert_eq!(rest, ["b"], "coalesce {coalesce}");
            assert!(held.is_empty(), "coalesce {coalesce}");
        }
    }

    #[test]
    fn take_ready_marks_queue_running_until_finished() {
        let mut held = Held::default();
        held.push(1, Item::Segment("a", vec![]));
        held.push(1, Item::Signal(9, 1));
        held.push(1, Item::Segment("b", vec![]));
        let read = |_: u64, _| Some(0u64);
        let fence = |_: usize| 0u64;
        let no_write = |_: &&str, _: &ValueWait| false;
        let no_join = |_: &[(&str, bool)], _: &&str| false;

        match held.take_ready_with(&read, &fence, &no_write, None, &no_join, false) {
            Some(Ready::Segments {
                queues, segments, ..
            }) => {
                assert_eq!(queues, [1]);
                assert_eq!(segments, [("a", false)]);
            }
            _ => panic!("expected segments"),
        }
        // Queue 1 is marked running: holds_work stays true and take_ready_with
        // must not pop its queued Signal before finish_running(&[1]).
        assert!(held.holds_work(1));
        assert!(!held.is_empty());
        assert!(
            held.take_ready_with(&read, &fence, &no_write, None, &no_join, false)
                .is_none()
        );

        held.finish_running(&[1]);
        match held.take_ready_with(&read, &fence, &no_write, None, &no_join, false) {
            Some(Ready::Signal { fence: f, value }) => assert_eq!((f, value), (9, 1)),
            _ => panic!("expected signal"),
        }
        match held.take_ready_with(&read, &fence, &no_write, None, &no_join, false) {
            Some(Ready::Segments {
                queues, segments, ..
            }) => {
                assert_eq!(queues, [1]);
                assert_eq!(segments, [("b", false)]);
            }
            _ => panic!("expected trailing segment"),
        }
        held.finish_running(&[1]);
        assert!(!held.holds_work(1));
        assert!(held.is_empty());
    }

    #[test]
    fn take_ready_coalesced_merges_cross_queue_bop_and_deferred_signals() {
        let mut held = Held::default();
        // Queue 2 waits on BoP 0x100 >= 1 written by Queue 1's segment "g1".
        held.push(2, Item::Segment("c1", vec![ge(0x100, 1)]));
        // Queue 3 waits on fence 9 >= 1 signalled after "g1".
        held.push(3, Item::FenceWait(9, 1));
        held.push(3, Item::Segment("c2", vec![]));
        // Queue 1 produces "g1" (writes 0x100 = 1), signals fence 9, then "g2".
        held.push(1, Item::Segment("g1", vec![]));
        held.push(1, Item::Signal(9, 1));
        held.push(1, Item::Segment("g2", vec![]));

        let read = |_: u64, _| Some(0u64);
        let fence = |_: usize| 0u64;
        let will_write = |seg: &&str, wait: &ValueWait| *seg == "g1" && wait.address == 0x100;
        let can_join = |_: &[(&str, bool)], next: &&str| *next != "c2";

        // First coalesced batch picks up Queue 1 ("g1", deferred Signal(9,1), "g2")
        // AND Queue 2 ("c1" via BoP with barrier_before=true), then splits before
        // Queue 3 ("c2") because `can_join` rejects it at the join boundary.
        match held.take_ready_with(&read, &fence, &will_write, None, &can_join, true) {
            Some(Ready::Segments {
                queues,
                segments,
                signals,
                coalesced_bop_waits,
                hazard_splits,
                ..
            }) => {
                assert_eq!(queues, [1, 2]);
                assert_eq!(segments, [("g1", false), ("g2", false), ("c1", true)]);
                assert_eq!(signals, [(9, 1)]);
                assert_eq!(coalesced_bop_waits, 1);
                assert_eq!(hazard_splits, 1);
            }
            _ => panic!("expected coalesced batch"),
        }
        assert!(held.holds_work(1));
        assert!(held.holds_work(2));
        held.finish_running(&[1, 2]);

        // Queue 3's FenceWait(9, 1) was restored when "c2" split out, so "c2"
        // stays blocked until fence 9 actually reaches 1.
        assert!(
            held.take_ready_with(&read, &fence, &will_write, None, &can_join, true)
                .is_none()
        );

        // Once the first batch's signal (9, 1) has landed, Queue 3's "c2" runs.
        let fence_after = |f: usize| if f == 9 { 1 } else { 0 };
        match held.take_ready_with(&read, &fence_after, &will_write, None, &can_join, true) {
            Some(Ready::Segments {
                queues, segments, ..
            }) => {
                assert_eq!(queues, [3]);
                assert_eq!(segments, [("c2", false)]);
            }
            _ => panic!("expected c2 after fence"),
        }
        held.finish_running(&[3]);
        assert!(held.is_empty());
    }

    /// Two submissions of one queue, the title's Signal between them, both
    /// held and ready together. The first holds a shader's writes
    /// (`has_gpu_write`); the second reads title memory when its steps run
    /// (`has_cpu_read`: a copy or a fill). The
    /// per-queue pump runs the first, signals, then runs the second: what
    /// the shader wrote is in title memory when the second is prepared. The
    /// coalesced pump defers the Signal; the second then joins the first's
    /// piece only where `can_join` lets it, which it does not here, so it
    /// is prepared after the first's shaders ran, as before #419.
    #[test]
    fn a_later_submission_of_a_queue_reading_title_memory_is_not_joined_behind_a_shaders_writes() {
        let flags = |fake: &RefCell<Fake>| {
            let mut f = fake.borrow_mut();
            f.flags.insert(
                "writer",
                BatchFlags {
                    has_gpu_write: true,
                    ..Default::default()
                },
            );
            f.flags.insert(
                "fill",
                BatchFlags {
                    has_cpu_read: true,
                    ..Default::default()
                },
            );
        };
        let submissions = |held: &mut Held<&'static str>| {
            held.push(1, Item::Segment("writer", vec![]));
            held.push(1, Item::Signal(5, 1));
            held.push(1, Item::Segment("fill", vec![]));
            held.push(1, Item::Signal(5, 2));
        };
        let apart = ["run: writer", "signal 5 1", "run: fill", "signal 5 2"];

        // As before #419 (`TARPON_COALESCE_PIECES=0`): two pieces.
        let fake = RefCell::new(Fake::default());
        flags(&fake);
        let mut held = Held::default();
        submissions(&mut held);
        let p = pump(&mut held, &fake);
        assert_eq!(fake.borrow().log, apart, "the per-queue pump");
        assert_eq!(p.pieces, 2);

        // Coalesced: the same two pieces are expected, the second's read of
        // title memory coming after the first's shaders ran.
        let fake = RefCell::new(Fake::default());
        flags(&fake);
        let mut held = Held::default();
        submissions(&mut held);
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            apart,
            "the coalesced pump: one piece, and no join asked ({} hazard splits)",
            p.hazard_splits
        );
        assert_eq!((p.pieces, p.hazard_splits), (2, 1));
    }

    /// Flags of the segments of [`a_later_submissions_lists_behind_a_signal_each_ask_the_join`]
    /// and its kin: one whose shaders write, one with neither a read of title
    /// memory nor a write, and one that reads title memory when its steps run.
    fn writer_plain_reader(fake: &RefCell<Fake>) {
        let mut f = fake.borrow_mut();
        let flags = [
            (
                "writer",
                BatchFlags {
                    has_gpu_write: true,
                    ..Default::default()
                },
            ),
            ("plain", BatchFlags::default()),
            (
                "reader",
                BatchFlags {
                    has_cpu_read: true,
                    ..Default::default()
                },
            ),
        ];
        f.flags.extend(flags);
    }

    /// The same where the later submission's first list neither reads title
    /// memory nor writes, and a later list of it reads title memory (a list
    /// that copies is rarely a submission's first). The join is asked
    /// of every list of the queue's run behind its deferred Signal, not the
    /// first alone, and the run joins or not whole: the reader and the list
    /// before it start a piece after the writer's, as the per-queue pump ran
    /// them.
    #[test]
    fn a_later_submissions_lists_behind_a_signal_each_ask_the_join() {
        let fake = RefCell::new(Fake::default());
        writer_plain_reader(&fake);
        let mut held = Held::default();
        held.push(1, Item::Segment("writer", vec![]));
        held.push(1, Item::Signal(5, 1));
        held.push(1, Item::Segment("plain", vec![]));
        held.push(1, Item::Segment("reader", vec![]));
        held.push(1, Item::Signal(5, 2));
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            [
                "run: writer",
                "signal 5 1",
                "run: plain reader",
                "signal 5 2"
            ]
        );
        assert_eq!((p.pieces, p.hazard_splits), (2, 1));

        // Without a Signal between them the two are one submission of the
        // title's as far as the pump knows: never split, as before #419.
        let fake = RefCell::new(Fake::default());
        writer_plain_reader(&fake);
        let mut held = Held::default();
        for s in ["writer", "plain", "reader"] {
            held.push(1, Item::Segment(s, vec![]));
        }
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(fake.borrow().log, ["run: writer plain reader"]);
        assert_eq!((p.pieces, p.hazard_splits), (1, 0));
    }

    /// `take_ready_with`, which the submission worker pumps with (#447),
    /// asks the join behind a deferred Signal of the same queue as the pump
    /// does: the writer goes with the Signal, and the two lists after it are
    /// the next batch, together.
    #[test]
    fn take_ready_asks_the_join_behind_a_signal_of_the_same_queue() {
        let fake = RefCell::new(Fake::default());
        writer_plain_reader(&fake);
        let f = fake.borrow();
        let mut held = Held::default();
        held.push(1, Item::Segment("writer", vec![]));
        held.push(1, Item::Signal(5, 1));
        held.push(1, Item::Segment("plain", vec![]));
        held.push(1, Item::Segment("reader", vec![]));
        held.push(1, Item::Signal(5, 2));
        let read = |_: u64, _| Some(0u64);
        let fence = |_: usize| 0u64;
        let no_write = |_: &&str, _: &ValueWait| false;
        let can_join = |piece: &[(&str, bool)], next: &&str| {
            let existing = piece
                .iter()
                .fold(BatchFlags::default(), |acc, (s, _)| acc.merge(f.flags[s]));
            can_join_batch(existing, f.flags[next], piece.len(), 64)
        };
        let mut batches = Vec::new();
        while let Some(ready) =
            held.take_ready_with(&read, &fence, &no_write, None, &can_join, true)
        {
            match ready {
                Ready::Segments {
                    queues,
                    segments,
                    signals,
                    hazard_splits,
                    ..
                } => {
                    batches.push((segments, signals, hazard_splits));
                    held.finish_running(&queues);
                }
                Ready::Signal { .. } => panic!("no signal stands alone here"),
                Ready::Action { .. } => panic!("no action here"),
            }
        }
        assert_eq!(
            batches,
            [
                (vec![("writer", false)], vec![(5, 1)], 1),
                (vec![("plain", false), ("reader", false)], vec![(5, 2)], 0),
            ]
        );
        assert!(held.is_empty());
    }

    /// Whether, in a log of `Fake`, the piece holding `reader` runs after the
    /// piece holding `writer` (what the shaders wrote is then in title memory
    /// when the reader's steps run).
    fn runs_after(log: &[String], writer: &str, reader: &str) -> bool {
        let piece = |name: &str| {
            log.iter().position(|l| {
                l.strip_prefix("run: ").is_some_and(|names| {
                    names.split(' ').any(|s| s.trim_start_matches('|') == name)
                })
            })
        };
        matches!((piece(writer), piece(reader)), (Some(w), Some(r)) if w < r)
    }

    /// Two lists of one queue, no Signal between them; the second starts with
    /// a wait whose value is already in memory (the title's compute lists
    /// start with one). The per-queue pump runs the work before a segment
    /// with waits first, so the second is prepared after the first's shaders
    /// ran. The coalesced pump and `take_ready_with` took it into the first's
    /// piece with no `can_join` asked, as neither another queue, nor a wait
    /// held by the piece, nor a deferred Signal is between them; a segment
    /// with waits is now a join boundary in both, as it was a place where
    /// the per-queue pump ran the piece first.
    #[test]
    fn a_later_list_of_a_queue_behind_a_wait_that_holds_is_not_joined_behind_a_shaders_writes() {
        let setup = || {
            let fake = RefCell::new(Fake::default());
            {
                let mut f = fake.borrow_mut();
                f.memory.insert(0x100, 1);
                f.flags.insert(
                    "writer",
                    BatchFlags {
                        has_gpu_write: true,
                        ..Default::default()
                    },
                );
                f.flags.insert(
                    "reader",
                    BatchFlags {
                        has_cpu_read: true,
                        ..Default::default()
                    },
                );
            }
            let mut held = Held::default();
            held.push(1, Item::Segment("writer", vec![]));
            held.push(1, Item::Segment("reader", vec![ge(0x100, 1)]));
            (fake, held)
        };

        // The per-queue pump: two pieces.
        let (fake, mut held) = setup();
        let p = pump(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            ["run: writer", "run: reader"],
            "the per-queue pump"
        );
        assert_eq!(p.pieces, 2);

        // `take_ready_with`, coalescing (the submission worker, and the pump
        // under TARPON_FLIGHT1).
        let (fake, mut held) = setup();
        let mut batches: Vec<Vec<(&str, bool)>> = Vec::new();
        {
            let f = fake.borrow();
            let read = |a: u64, _| Some(*f.memory.get(&a).unwrap_or(&0));
            let fence = |_: usize| 0u64;
            let no_write = |_: &&str, _: &ValueWait| false;
            let can_join = |piece: &[(&str, bool)], next: &&str| {
                let existing = piece
                    .iter()
                    .fold(BatchFlags::default(), |acc, (s, _)| acc.merge(f.flags[s]));
                can_join_batch(existing, f.flags[next], piece.len(), 64)
            };
            while let Some(ready) =
                held.take_ready_with(&read, &fence, &no_write, None, &can_join, true)
            {
                if let Ready::Segments {
                    queues, segments, ..
                } = ready
                {
                    batches.push(segments);
                    held.finish_running(&queues);
                }
            }
        }

        // The coalesced pump.
        let (fake, mut held) = setup();
        let p = pump_coalesced(&mut held, &fake);
        let log = fake.borrow().log.clone();
        assert!(
            runs_after(&log, "writer", "reader") && batches.len() == 2,
            "the coalesced pump: {log:?}, {} hazard splits; take_ready_with: {batches:?}",
            p.hazard_splits
        );
    }

    /// A queue waits for a fence that another queue signals behind a segment
    /// whose shaders write; the waiting queue's second list reads title
    /// memory when its steps run. The per-queue pump runs the writer, gives
    /// the Signal, then runs both lists of the waiting queue. The coalesced
    /// pump asked `can_join` of the waiting queue's first list only (another
    /// queue, a fence wait held by a deferred Signal) and took the second
    /// into the piece with no question; it now asks it of both, the run the
    /// per-queue pump kept together.
    #[test]
    fn a_later_list_waiting_on_a_deferred_signal_is_not_joined_behind_a_shaders_writes() {
        let setup = || {
            let fake = RefCell::new(Fake::default());
            writer_plain_reader(&fake);
            let mut held = Held::default();
            held.push(2, Item::FenceWait(5, 1));
            held.push(2, Item::Segment("plain", vec![]));
            held.push(2, Item::Segment("reader", vec![]));
            held.push(1, Item::Segment("writer", vec![]));
            held.push(1, Item::Signal(5, 1));
            (fake, held)
        };
        let (fake, mut held) = setup();
        pump(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            ["run: writer", "signal 5 1", "run: plain reader"],
            "the per-queue pump"
        );

        let (fake, mut held) = setup();
        let p = pump_coalesced(&mut held, &fake);
        let log = fake.borrow().log.clone();
        assert!(
            runs_after(&log, "writer", "reader"),
            "the coalesced pump: {log:?}, {} hazard splits",
            p.hazard_splits
        );
    }

    /// The hardest shape for the join, and the title's: a compute queue whose
    /// lists start with a wait, ready behind another queue's list whose
    /// shaders write. Its first list waits for the value that list writes at
    /// its end and joins it behind a barrier, as before. Its second starts
    /// with a wait that already holds and its shaders write; its third has no
    /// wait and reads title memory (a list that copies). The per-queue
    /// pump ran "g", "c0", then "c1 c2" together. Asking the segment with the
    /// wait alone lets "c2" in behind "g" with no question; asking "c1" and
    /// "c2" each as it comes splits "c1 c2", which that pump kept together.
    /// The run is asked whole at "c1" and starts the next piece whole.
    ///
    /// And where a run asked whole may join, its later lists are not asked
    /// again behind the earlier ones: "c1 c2" behind a Signal joins "a".
    #[test]
    fn a_run_the_per_queue_pump_kept_together_joins_whole_or_starts_the_next_piece_whole() {
        let write = BatchFlags {
            has_gpu_write: true,
            ..Default::default()
        };
        let read = BatchFlags {
            has_cpu_read: true,
            ..Default::default()
        };
        let setup = || {
            let fake = RefCell::new(Fake::default());
            {
                let mut f = fake.borrow_mut();
                f.memory.insert(0x200, 1);
                f.writes.insert("g", vec![(0x100, 1)]);
                f.flags.extend([("g", write), ("c1", write), ("c2", read)]);
            }
            let mut held = Held::default();
            held.push(1, Item::Segment("g", vec![]));
            held.push(2, Item::Segment("c0", vec![ge(0x100, 1)]));
            held.push(2, Item::Segment("c1", vec![ge(0x200, 1)]));
            held.push(2, Item::Segment("c2", vec![]));
            (fake, held)
        };

        let (fake, mut held) = setup();
        let p = pump(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            ["run: g", "run: c0", "run: c1 c2"],
            "the per-queue pump"
        );
        assert_eq!(p.pieces, 3);

        let (fake, mut held) = setup();
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            ["run: g |c0", "run: c1 c2"],
            "the coalesced pump"
        );
        assert_eq!(
            (p.pieces, p.hazard_splits, p.coalesced_bop_waits),
            (2, 1, 1)
        );

        let (fake, mut held) = setup();
        let mut batches = Vec::new();
        {
            let f = fake.borrow();
            let read = |a: u64, _| Some(*f.memory.get(&a).unwrap_or(&0));
            let fence = |_: usize| 0u64;
            let will_write = |s: &&str, w: &ValueWait| *s == "g" && w.address == 0x100;
            let can_join = |piece: &[(&str, bool)], next: &&str| {
                let flags = |s: &str| f.flags.get(s).copied().unwrap_or_default();
                let existing = piece
                    .iter()
                    .fold(BatchFlags::default(), |acc, (s, _)| acc.merge(flags(s)));
                can_join_batch(existing, flags(next), piece.len(), 64)
            };
            while let Some(ready) =
                held.take_ready_with(&read, &fence, &will_write, None, &can_join, true)
            {
                if let Ready::Segments {
                    queues,
                    segments,
                    hazard_splits,
                    ..
                } = ready
                {
                    batches.push((segments, hazard_splits));
                    held.finish_running(&queues);
                }
            }
        }
        assert_eq!(
            batches,
            [
                (vec![("g", false), ("c0", true)], 1),
                (vec![("c1", false), ("c2", false)], 0)
            ],
            "take_ready_with"
        );

        let fake = RefCell::new(Fake::default());
        fake.borrow_mut()
            .flags
            .extend([("c1", write), ("c2", read)]);
        let mut held = Held::default();
        held.push(1, Item::Segment("a", vec![]));
        held.push(1, Item::Signal(5, 1));
        held.push(1, Item::Segment("c1", vec![]));
        held.push(1, Item::Segment("c2", vec![]));
        held.push(1, Item::Signal(5, 2));
        let p = pump_coalesced(&mut held, &fake);
        assert_eq!(
            fake.borrow().log,
            ["run: a c1 c2", "signal 5 1", "signal 5 2"]
        );
        assert_eq!((p.pieces, p.hazard_splits), (1, 0));
    }

    /// What holds a present's frame from counting as prepared with
    /// `TARPON_PREPARED_LISTS=1`: the oldest list segment, wherever it
    /// waits in its queue, and not the fence waits, Signals and actions
    /// pushed before it.
    #[test]
    fn the_oldest_segment_skips_fence_waits_signals_and_actions() {
        let mut held: Held<&'static str> = Held::default();
        // A mapping queue: a fence wait, a page mapping and a Signal, pushed
        // first; then the direct queue's lists.
        held.push(3, Item::FenceWait(9, 1));
        held.push(3, Item::Action(Box::new(|| {})));
        held.push(3, Item::Signal(9, 2));
        let lists = Instant::now();
        held.push(0, Item::Segment("a", vec![]));
        held.push(0, Item::Segment("b", vec![]));
        let after = Instant::now();
        let oldest = held.oldest_segment_pushed().expect("a segment");
        assert!(
            oldest >= lists && oldest <= after,
            "the oldest segment is a list's"
        );
        // A list behind the fence wait on its own queue still counts, when
        // it is older than the others.
        let mut behind: Held<&'static str> = Held::default();
        behind.push(3, Item::FenceWait(9, 1));
        behind.push(3, Item::Segment("c", vec![]));
        let between = Instant::now();
        behind.push(0, Item::Segment("a", vec![]));
        assert!(
            behind
                .oldest_segment_pushed()
                .is_some_and(|at| at <= between)
        );
        // Nothing but actions and fence waits: no segment.
        let mut only: Held<&'static str> = Held::default();
        only.push(1, Item::FenceWait(4, 1));
        only.push(2, Item::Action(Box::new(|| {})));
        assert_eq!(only.oldest_segment_pushed(), None);
    }

    /// A small deterministic generator for the memo tests.
    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *seed >> 33
    }

    fn flags_from(bits: u64) -> BatchFlags {
        BatchFlags {
            has_title_copy: bits & 1 != 0,
            has_cpu_read: bits & 2 != 0,
            has_gpu_write: bits & 4 != 0,
            has_after: bits & 8 != 0,
            has_textures: bits & 16 != 0,
        }
    }

    /// `TARPON_LEAN_PUMP=1`'s memo merges a growing piece as the naive fold
    /// does, starts again for another piece, and computes each segment's
    /// flags once.
    #[test]
    fn join_flags_merge_a_growing_piece_as_the_fold_does_and_compute_each_once() {
        let mut seed = 7;
        for _ in 0..200 {
            let segments: Vec<(usize, BatchFlags)> = (0..24)
                .map(|i| {
                    (
                        100 + i,
                        flags_from((lcg(&mut seed) % 32) & (lcg(&mut seed) % 32)),
                    )
                })
                .collect();
            let of = |s: &usize| segments.iter().find(|(k, _)| k == s).map(|(_, f)| *f);
            let calls = std::cell::Cell::new(0u64);
            let flags = |s: &usize| {
                calls.set(calls.get() + 1);
                of(s).unwrap_or_default()
            };
            let key = |s: &usize| *s;
            let fold = |piece: &[(usize, bool)]| {
                piece.iter().fold(BatchFlags::default(), |acc, (p, _)| {
                    acc.merge(of(p).unwrap())
                })
            };
            let memo = JoinFlags::new();
            let mut piece: Vec<(usize, bool)> = Vec::new();
            for &(s, _) in &segments {
                // Asked several times at one length, as a run's segments
                // are, and for the next candidate.
                for _ in 0..1 + lcg(&mut seed) % 3 {
                    assert_eq!(memo.piece(&piece, &key, &flags), fold(&piece));
                    let _ = memo.of(&s, &key, &flags);
                }
                piece.push((s, false));
            }
            // Another piece (another first segment) starts again.
            let other: Vec<(usize, bool)> =
                segments[5..9].iter().map(|&(s, _)| (s, false)).collect();
            assert_eq!(memo.piece(&other, &key, &flags), fold(&other));
            assert_eq!(
                calls.get(),
                segments.len() as u64,
                "each segment's flags once"
            );
            assert_eq!(memo.computed(), segments.len() as u64);
        }
    }

    /// The coalesced take with the memo's `can_join` takes the same pieces,
    /// in the same order, as with the naive fold (`TARPON_LEAN_PUMP=1`):
    /// three queues of mixed hazards, one waiting for a value another's
    /// segment writes at its bottom of pipe, under several list limits.
    #[test]
    fn lean_join_flags_take_the_same_pieces_as_the_naive_fold() {
        let names: [&'static str; 18] = [
            "a0", "a1", "a2", "a3", "a4", "a5", "b0", "b1", "b2", "b3", "b4", "b5", "c0", "c1",
            "c2", "c3", "c4", "c5",
        ];
        let mut seed = 11;
        for round in 0..60 {
            let mut fake = Fake::default();
            for n in names {
                // Mostly plain, some reading title memory, some writing it.
                let bits = match lcg(&mut seed) % 8 {
                    0 => 2,
                    1 => 4,
                    2 => 8,
                    3 => 16,
                    4 => 1 | 2,
                    _ => 0,
                };
                fake.flags.insert(n, flags_from(bits));
            }
            // Queue c waits for a value b3 writes at its end.
            fake.writes.insert("b3", vec![(0x40, 1)]);
            let fake = RefCell::new(fake);
            let max_lists = 3 + round % 5;
            let take_all = |lean: bool| -> Vec<Vec<&'static str>> {
                let mut held = Held::new();
                for (q, chunk) in names.chunks(6).enumerate() {
                    for (i, &n) in chunk.iter().enumerate() {
                        let waits = if q == 2 && i == 0 {
                            vec![ge(0x40, 1)]
                        } else {
                            Vec::new()
                        };
                        held.push(q + 1, Item::Segment(n, waits));
                    }
                }
                fake.borrow_mut().memory.clear();
                let mut pieces = Vec::new();
                loop {
                    let read = |a: u64, _| Some(*fake.borrow().memory.get(&a).unwrap_or(&0));
                    let fence = |_: usize| 0;
                    let will_write = |seg: &&'static str, wait: &ValueWait| {
                        fake.borrow().writes.get(seg).is_some_and(|w| {
                            w.iter()
                                .any(|&(a, v)| a == wait.address && wait.holds_for(v) == Some(true))
                        })
                    };
                    let flags =
                        |s: &&'static str| fake.borrow().flags.get(s).copied().unwrap_or_default();
                    let key = |s: &&'static str| s.as_ptr() as usize;
                    let memo = JoinFlags::new();
                    let can_join = |piece: &[(&'static str, bool)], next: &&'static str| {
                        if piece.len() >= max_lists {
                            return false;
                        }
                        let (existing, next_flags) = if lean {
                            (memo.piece(piece, &key, &flags), memo.of(next, &key, &flags))
                        } else {
                            let existing = piece
                                .iter()
                                .fold(BatchFlags::default(), |acc, (s, _)| acc.merge(flags(s)));
                            (existing, flags(next))
                        };
                        can_join_batch(existing, next_flags, piece.len(), max_lists)
                    };
                    let Some(Ready::Segments {
                        queues, segments, ..
                    }) = held.take_ready_with(&read, &fence, &will_write, None, &can_join, true)
                    else {
                        break;
                    };
                    for (s, _) in &segments {
                        let writes = fake.borrow().writes.get(s).cloned().unwrap_or_default();
                        for (a, v) in writes {
                            fake.borrow_mut().memory.insert(a, v);
                        }
                    }
                    pieces.push(segments.into_iter().map(|(s, _)| s).collect());
                    held.finish_running(&queues);
                }
                pieces
            };
            let naive = take_all(false);
            assert_eq!(
                naive.iter().map(Vec::len).sum::<usize>(),
                names.len(),
                "everything ran"
            );
            assert_eq!(take_all(true), naive, "round {round}");
        }
    }

    #[test]
    fn hang_lines_name_each_queues_head_and_what_it_waits_for() {
        let mut held: Held<&'static str> = Held::new();
        // Queue 1: a segment whose wait does not hold, then a Signal.
        held.push(1, Item::Segment("a", vec![ge(0x100, 5), ge(0x200, 1)]));
        held.push(1, Item::Signal(0xf0, 9));
        // Queue 2: a fence Wait not reached.
        held.push(2, Item::FenceWait(0xf1, 7));
        // Queue 3: runs work outside the lock with nothing held.
        assert!(held.start_if_idle(3));
        let read = |a: u64, _: u8| match a {
            0x100 => Some(4),
            0x200 => Some(1),
            _ => None,
        };
        let fence = |f: usize| if f == 0xf1 { 6 } else { 0 };
        let name = |q: usize| format!("q{q}");
        let lines = held.hang_lines(&read, &fence, &name);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(
            lines[0].starts_with("queue q1: 2 held; the head for "),
            "{}",
            lines[0]
        );
        assert!(
            lines[0].ends_with(
                "a list segment waiting for 1 of its 2 waits: 0x100 (8 bytes, now 0x4) by \
                 comparison 7 with 0x5 mask 0xffffffffffffffff"
            ),
            "{}",
            lines[0]
        );
        assert!(
            lines[1].starts_with("queue q2: 1 held; ")
                && lines[1].ends_with("a Wait for fence 0xf1 to reach 7 (now 6)"),
            "{}",
            lines[1]
        );
        assert_eq!(
            lines[2],
            "queue q3: nothing held, running work outside the lock"
        );
        // Nothing held and nothing running: no lines.
        let empty: Held<&'static str> = Held::new();
        assert!(empty.hang_lines(&read, &fence, &name).is_empty());
        // The items naming a fence, wherever they stand.
        assert_eq!(
            held.mentions(0xf0, &name),
            vec!["queue q1: #1 of 2 a Signal to 9, behind a list segment at the head".to_string()]
        );
        assert_eq!(
            held.mentions(0xf1, &name),
            vec!["queue q2: #0 of 1 a Wait for 7".to_string()]
        );
        assert!(held.mentions(0xf2, &name).is_empty());
    }
}
