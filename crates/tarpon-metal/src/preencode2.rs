//! Ordering rules for `TARPON_RT_PREENCODE=2`: pieces of ray-tracing work encoded into command buffers of their
//! own ahead of their launch, on a pool thread, with an exact undo on the unix side.
//!
//! This module holds no GPU object (so its tests are plain unit tests). The rules:
//!
//! - The pieces share state (the structures they build and refit, the slots they bind, the leaf arena, the
//!   exact BVH's sidecars), so encoding is a line: the pool encodes in the order pieces are asked, and the
//!   launch takes them in that order. The [`Line`] holds the pre-encodes that were made and are neither
//!   adopted nor aborted, oldest first.
//! - A piece is adopted only from the front of the line, and only when its inputs now are the ones its encode
//!   read ([`Decision`]). Anything else aborts: every outstanding pre-encode, newest first, and only then
//!   is the piece encoded in place, under the lock the pool encodes under, so nothing after it in the line is
//!   encoded before it.
//! - A slot serves one execution of its list ([`Slot`]).

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};

/// Why a piece is not adopted (and so encoded in place).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// Nothing asked for it (not a flight asked for, or its list was not seen).
    NotAsked,
    /// Asked, and the pool had not begun it: taken back.
    NotStarted,
    /// The pre-encode failed, tainted itself or left deferred work open.
    Failed,
    /// Its inputs now are not the ones its encode read.
    InputsDiffer,
    /// An earlier piece's abort took it (it was outstanding when that piece was encoded in place).
    Aborted,
    /// It is not the oldest outstanding pre-encode: the launch order is not the order they were made in.
    OutOfOrder,
    /// The submission is on another lane than the command buffer's.
    Lane,
}

impl Why {
    pub const COUNT: usize = 7;
    pub const NAMES: [&'static str; Self::COUNT] = [
        "not asked",
        "not started",
        "failed",
        "inputs differ",
        "aborted earlier",
        "out of order",
        "other lane",
    ];
}

#[derive(Debug)]
enum State<B> {
    Idle,
    Queued,
    Encoding,
    Ready(B),
    Failed,
    Gone,
}

/// What [`Slot::take`] found.
#[derive(Debug, PartialEq, Eq)]
pub enum Found<B> {
    /// Nothing was asked, or it was taken before.
    NotAsked,
    /// Asked, not begun: now taken back (the pool will skip it).
    NotStarted,
    /// The pre-encode failed.
    Failed,
    /// A pre-encode was made.
    Ready(B),
}

/// One piece of work's pre-encode.
#[derive(Debug)]
pub struct Slot<B> {
    state: Mutex<State<B>>,
    moved: Condvar,
    /// How often the piece was handed back to the pool ([`Slot::requeue`]).
    requeues: std::sync::atomic::AtomicU32,
}

impl<B> Default for Slot<B> {
    fn default() -> Self {
        Self { state: Mutex::new(State::Idle), moved: Condvar::new(), requeues: std::sync::atomic::AtomicU32::new(0) }
    }
}

impl<B> Slot<B> {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State<B>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The launch path asks for the piece to be encoded early. False if it was asked before (or taken).
    pub fn ask(&self) -> bool {
        let mut s = self.lock();
        if matches!(*s, State::Idle) {
            *s = State::Queued;
            true
        } else {
            false
        }
    }

    /// The pool thread is about to encode the piece (call it under the encode lock). False if the piece was
    /// taken back or is not queued.
    pub fn begin(&self) -> bool {
        let mut s = self.lock();
        if matches!(*s, State::Queued) {
            *s = State::Encoding;
            true
        } else {
            false
        }
    }

    /// The pool thread's result: the pre-encode, or None where it failed.
    pub fn finish(&self, result: Option<B>) {
        let mut s = self.lock();
        *s = match result {
            Some(b) => State::Ready(b),
            None => State::Failed,
        };
        self.moved.notify_all();
    }

    /// `TARPON_RT_PREENCODE_REQUEUE`: the pre-encode of the piece was aborted (an earlier piece was encoded in place)
    /// and the piece was not taken by a launch yet: it goes back to `Queued`, so the pool encodes it again, and the
    /// old pre-encode (its bookkeeping, not its command buffer, which the line owns) is returned. None where the
    /// piece is in any other state (taken, being taken, never ready) or was requeued `max` times already.
    pub fn requeue(&self, max: u32) -> Option<B> {
        let mut s = self.lock();
        if !matches!(*s, State::Ready(_)) || self.requeues.load(std::sync::atomic::Ordering::Relaxed) >= max {
            return None;
        }
        self.requeues.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        match std::mem::replace(&mut *s, State::Queued) {
            State::Ready(b) => Some(b),
            _ => unreachable!("checked above"),
        }
    }

    /// How often the piece was requeued.
    pub fn requeued(&self) -> u32 {
        self.requeues.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The launch is at the piece: waits for a pre-encode in progress and takes what there is. The slot is
    /// spent after this.
    pub fn take(&self) -> Found<B> {
        self.take_lending(&mut NoLend, std::time::Duration::from_micros(200)).0
    }

    /// [`Slot::take`], lending while it waits: when the piece is `Encoding`, `hook.begin` is asked (with no lock
    /// of the slot held) until it answers [`Lend::Yes`] or [`Lend::Never`], retrying every `poll` while it
    /// answers [`Lend::Later`]. After a `Yes`, `hook.end` runs once the piece left `Encoding` (again with no lock
    /// of the slot held), before the slot is taken. Also says how long the wait for the pool lasted and whether
    /// it lent.
    pub fn take_lending(&self, hook: &mut dyn LendHook, poll: std::time::Duration) -> (Found<B>, Waited) {
        let mut s = self.lock();
        let mut waited = Waited::default();
        let mut began = None;
        let mut lent = false;
        let mut never = false;
        while matches!(*s, State::Encoding) {
            began.get_or_insert_with(std::time::Instant::now);
            if !lent && !never {
                drop(s);
                match hook.begin() {
                    Lend::Yes => lent = true,
                    Lend::Never => never = true,
                    Lend::Later => {}
                }
                s = self.lock();
                if !matches!(*s, State::Encoding) {
                    break;
                }
                if !lent && !never {
                    s = self.moved.wait_timeout(s, poll).unwrap_or_else(|e| e.into_inner()).0;
                    continue;
                }
            }
            s = self.moved.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        waited.waited = began.map(|b| b.elapsed());
        if lent {
            drop(s);
            hook.end();
            waited.lent = true;
            s = self.lock();
        }
        let found = match std::mem::replace(&mut *s, State::Gone) {
            State::Idle | State::Gone => Found::NotAsked,
            State::Queued => Found::NotStarted,
            State::Failed => Found::Failed,
            State::Ready(b) => Found::Ready(b),
            State::Encoding => unreachable!("waited for above"),
        };
        (found, waited)
    }
}

/// What a lending wait for a pre-encode did.
#[derive(Clone, Copy, Debug, Default)]
pub struct Waited {
    /// How long the piece was `Encoding` while we waited (none: it was not).
    pub waited: Option<std::time::Duration>,
    /// Whether the wait lent.
    pub lent: bool,
}

/// A hook's answer to [`Slot::take_lending`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lend {
    /// Lent: `end` runs after the wait.
    Yes,
    /// Not now (ask again after the poll interval).
    Later,
    /// Not for this wait.
    Never,
}

/// What lends while a slot is waited for (see [`Slot::take_lending`]).
pub trait LendHook {
    fn begin(&mut self) -> Lend;
    fn end(&mut self);
}

struct NoLend;

impl LendHook for NoLend {
    fn begin(&mut self) -> Lend {
        Lend::Never
    }
    fn end(&mut self) {}
}

/// The pre-encodes made and not yet adopted or aborted, oldest first. `E` is what the pool kept of one (its
/// command buffer).
#[derive(Debug)]
pub struct Line<E> {
    inner: Mutex<LineInner<E>>,
}

#[derive(Debug)]
struct LineInner<E> {
    next: u64,
    queue: VecDeque<(u64, E)>,
}

impl<E> Default for Line<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E> Line<E> {
    pub const fn new() -> Self {
        Self { inner: Mutex::new(LineInner { next: 1, queue: VecDeque::new() }) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, LineInner<E>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A pre-encode was made (under the encode lock): its place in the line.
    pub fn push(&self, e: E) -> u64 {
        let mut l = self.lock();
        let seq = l.next;
        l.next += 1;
        l.queue.push_back((seq, e));
        seq
    }

    /// Whether the pre-encode `seq` is outstanding.
    pub fn contains(&self, seq: u64) -> bool {
        self.lock().queue.iter().any(|(s, _)| *s == seq)
    }

    pub fn len(&self) -> usize {
        self.lock().queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether `seq` is the oldest outstanding pre-encode.
    pub fn is_front(&self, seq: u64) -> bool {
        self.lock().queue.front().is_some_and(|(s, _)| *s == seq)
    }

    /// Adopts `seq`: it leaves the line if it is at the front.
    pub fn adopt(&self, seq: u64) -> Option<E> {
        let mut l = self.lock();
        match l.queue.front() {
            Some((s, _)) if *s == seq => l.queue.pop_front().map(|(_, e)| e),
            _ => None,
        }
    }

    /// Aborts everything outstanding: newest first.
    pub fn abort_all(&self) -> Vec<(u64, E)> {
        let mut l = self.lock();
        let mut out: Vec<(u64, E)> = l.queue.drain(..).collect();
        out.reverse();
        out
    }
}

/// What the launch does with a pre-encode it found.
#[derive(Debug, PartialEq, Eq)]
pub enum Decision {
    /// Commit it here.
    Adopt,
    /// Abort everything outstanding, then encode in place.
    Abort(Why),
}

/// Decides for a pre-encode made for `made_lane` at place `seq`, for a submission on `lane` whose piece's
/// inputs now are `equal` to the ones the encode read. `outstanding` says whether `seq` is still in the line
/// and `front` whether it is the oldest one.
pub fn decide(made_lane: usize, lane: usize, equal: bool, outstanding: bool, front: bool) -> Decision {
    if !outstanding {
        Decision::Abort(Why::Aborted)
    } else if made_lane != lane {
        Decision::Abort(Why::Lane)
    } else if !front {
        Decision::Abort(Why::OutOfOrder)
    } else if !equal {
        Decision::Abort(Why::InputsDiffer)
    } else {
        Decision::Adopt
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn a_slot_serves_one_execution() {
        let slot = Slot::<u32>::new();
        assert!(slot.ask());
        assert!(!slot.ask());
        assert!(slot.begin());
        slot.finish(Some(7));
        assert_eq!(slot.take(), Found::Ready(7));
        assert!(!slot.ask());
        assert_eq!(slot.take(), Found::NotAsked);
    }

    #[test]
    fn a_piece_never_asked_or_taken_back_or_failed() {
        let never = Slot::<u32>::new();
        assert_eq!(never.take(), Found::NotAsked);
        let queued = Slot::<u32>::new();
        assert!(queued.ask());
        assert_eq!(queued.take(), Found::NotStarted);
        assert!(!queued.begin(), "the pool skips a piece taken back");
        let failed = Slot::<u32>::new();
        assert!(failed.ask() && failed.begin());
        failed.finish(None);
        assert_eq!(failed.take(), Found::Failed);
    }

    #[test]
    fn the_take_waits_for_a_pre_encode_in_progress() {
        let slot = Slot::new();
        assert!(slot.ask() && slot.begin());
        let s2 = slot.clone();
        let taker = std::thread::spawn(move || s2.take());
        std::thread::sleep(std::time::Duration::from_millis(30));
        slot.finish(Some(9u32));
        assert_eq!(taker.join().unwrap(), Found::Ready(9));
    }

    #[test]
    fn the_line_adopts_from_the_front_only() {
        let line = Line::new();
        let (a, b, c) = (line.push("a"), line.push("b"), line.push("c"));
        assert_eq!((a, b, c), (1, 2, 3));
        assert_eq!(line.adopt(b), None, "not the oldest");
        assert_eq!(line.adopt(a), Some("a"));
        assert_eq!(line.adopt(a), None, "adopted already");
        assert!(line.contains(b) && !line.contains(a));
        assert_eq!(line.adopt(b), Some("b"));
    }

    #[test]
    fn an_in_place_take_with_outstanding_pre_encodes_returns_all_of_them_newest_first() {
        let line = Line::new();
        for e in ["a", "b", "c", "d"] {
            line.push(e);
        }
        assert_eq!(line.adopt(1), Some("a"));
        let aborted = line.abort_all();
        assert_eq!(aborted, vec![(4, "d"), (3, "c"), (2, "b")], "newest first");
        assert!(line.is_empty());
        // Later pieces are made after it; the numbers do not repeat.
        assert_eq!(line.push("e"), 5);
    }

    #[test]
    fn the_decision_names_the_reason_in_order() {
        assert_eq!(decide(0, 0, true, true, true), Decision::Adopt);
        assert_eq!(decide(0, 0, true, false, false), Decision::Abort(Why::Aborted));
        assert_eq!(decide(0, 1, true, true, true), Decision::Abort(Why::Lane));
        assert_eq!(decide(0, 0, true, true, false), Decision::Abort(Why::OutOfOrder));
        assert_eq!(decide(0, 0, false, true, true), Decision::Abort(Why::InputsDiffer));
    }

    /// The pool and the launch: the pool encodes the line's pieces in ask order, each under a lock; the launch
    /// takes a piece back before the pool begins it and encodes it in place under the same lock after taking the
    /// lock before it asks the line. A piece queued behind one encoded in place is never begun before it: the
    /// order the "encodes" are recorded in is the launch order, a thousand times over, against a slow pool.
    #[test]
    fn a_queued_piece_behind_an_in_place_one_is_never_begun_before_it() {
        for round in 0..1000 {
            let lock = Arc::new(Mutex::new(()));
            let log = Arc::new(Mutex::new(Vec::<u32>::new()));
            let slots: Vec<Arc<Slot<u32>>> = (0..3).map(|_| Slot::new()).collect();
            for s in &slots {
                assert!(s.ask());
            }
            // The pool: pieces in ask order, each begun under the lock.
            let pool = {
                let (lock, log, slots) = (lock.clone(), log.clone(), slots.clone());
                let slow = round % 3;
                std::thread::spawn(move || {
                    for (k, s) in slots.iter().enumerate() {
                        let _held = lock.lock().unwrap();
                        if s.begin() {
                            for _ in 0..slow * 20 {
                                std::hint::spin_loop();
                            }
                            log.lock().unwrap().push(k as u32);
                            s.finish(Some(k as u32));
                        }
                    }
                })
            };
            // The launch: piece 0 is not adopted (say its inputs differ): the lock first, then the decision
            // whether the pool began it, then the in-place encode under the lock.
            for (k, s) in slots.iter().enumerate() {
                let held = lock.lock().unwrap();
                let found = s.take();
                match found {
                    // Made by the pool before we got the lock: it is outstanding, so aborted first.
                    Found::Ready(_) => log.lock().unwrap().push(100 + k as u32),
                    _ => log.lock().unwrap().push(10 + k as u32),
                }
                drop(held);
            }
            pool.join().unwrap();
            let log = log.lock().unwrap();
            let at = |v: u32| log.iter().position(|&x| x == v);
            for k in 0..3u32 {
                // Settled once: made by the pool (k, aborted by the launch as 100 + k) or encoded in place (10 + k).
                let made = at(k).is_some();
                let in_place = at(10 + k).is_some();
                assert_ne!(made, in_place, "piece {k} is made or encoded in place, not both: {log:?}");
                // Anything the pool made after an in-place piece began after it.
                if let Some(p) = at(10 + k) {
                    for j in k + 1..3 {
                        assert!(at(j).is_none_or(|q| q > p), "piece {j} was made before piece {k} in place: {log:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_pool_never_begins_a_piece_taken_back() {
        let begun = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let slot = Slot::<u32>::new();
        assert!(slot.ask());
        let found = slot.take();
        assert_eq!(found, Found::NotStarted);
        let (b2, s2, slot2) = (begun.clone(), stop.clone(), slot.clone());
        let pool = std::thread::spawn(move || {
            if slot2.begin() {
                b2.fetch_add(1, Ordering::SeqCst);
            }
            s2.store(true, Ordering::SeqCst);
        });
        pool.join().unwrap();
        assert!(stop.load(Ordering::SeqCst));
        assert_eq!(begun.load(Ordering::SeqCst), 0);
    }

    /// Records the order of `begin`, `end` and the piece's finish.
    struct Rec {
        log: Arc<std::sync::Mutex<Vec<&'static str>>>,
        answers: Vec<Lend>,
    }

    impl LendHook for Rec {
        fn begin(&mut self) -> Lend {
            self.log.lock().unwrap().push("begin");
            if self.answers.len() > 1 { self.answers.remove(0) } else { self.answers[0] }
        }
        fn end(&mut self) {
            self.log.lock().unwrap().push("end");
        }
    }

    #[test]
    fn a_wait_lends_while_the_piece_encodes_and_ends_the_loan_before_the_slot_is_taken() {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let slot = Slot::<u32>::new();
        assert!(slot.ask() && slot.begin());
        let (s2, l2) = (slot.clone(), log.clone());
        let pool = std::thread::spawn(move || {
            // The pool finishes only after the lender asked three times (the third answer is `Yes`): a
            // handshake on the log, not a delay, so a slow or descheduled lender cannot see the piece
            // finished before its loan began.
            while l2.lock().unwrap().iter().filter(|&&x| x == "begin").count() < 3 {
                std::thread::yield_now();
            }
            l2.lock().unwrap().push("finish");
            s2.finish(Some(9));
        });
        let mut hook = Rec { log: log.clone(), answers: vec![Lend::Later, Lend::Later, Lend::Yes] };
        let (found, waited) = slot.take_lending(&mut hook, std::time::Duration::from_micros(100));
        pool.join().unwrap();
        assert_eq!(found, Found::Ready(9));
        assert!(waited.lent && waited.waited.is_some());
        let log = log.lock().unwrap().clone();
        assert_eq!(log.iter().filter(|&&x| x == "end").count(), 1);
        let (finish, end) = (log.iter().position(|&x| x == "finish"), log.iter().position(|&x| x == "end"));
        assert!(finish < end, "the loan ends after the piece left Encoding: {log:?}");
        assert_eq!(log.iter().filter(|&&x| x == "begin").count(), 3, "asked again until it said yes: {log:?}");
    }

    #[test]
    fn a_wait_that_never_lends_ends_nothing_and_a_ready_piece_is_not_waited_for() {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let slot = Slot::<u32>::new();
        assert!(slot.ask() && slot.begin());
        let s2 = slot.clone();
        let pool = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(3));
            s2.finish(Some(1));
        });
        let mut hook = Rec { log: log.clone(), answers: vec![Lend::Never] };
        let (found, waited) = slot.take_lending(&mut hook, std::time::Duration::from_micros(100));
        pool.join().unwrap();
        assert_eq!(found, Found::Ready(1));
        assert!(!waited.lent);
        assert_eq!(*log.lock().unwrap(), vec!["begin"], "asked once, never ended");
        // A piece already ready: no hook call at all.
        let ready = Slot::<u32>::new();
        assert!(ready.ask() && ready.begin());
        ready.finish(Some(2));
        let mut hook = Rec { log: Arc::new(std::sync::Mutex::new(Vec::new())), answers: vec![Lend::Yes] };
        let (found, waited) = ready.take_lending(&mut hook, std::time::Duration::from_micros(100));
        assert_eq!(found, Found::Ready(2));
        assert!(!waited.lent && waited.waited.is_none());
        assert!(hook.log.lock().unwrap().is_empty());
    }
}
