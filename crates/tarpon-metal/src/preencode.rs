//! Ordering and validity rules for `TARPON_RT_PREENCODE=1`: recorded Metal
//! work of the ray-tracing builds encoded into a command buffer of its own
//! ahead of its submission, on a pool thread, and taken at its place in the
//! launch (which commits it in order, so the GPU order is the one of
//! encoding in place).
//!
//! This module holds no GPU object. It is the state machine that decides, per
//! piece of work, whether the early command buffer may stand, so that it runs
//! on a Mac without a GPU and its tests are plain unit tests:
//!
//! - A piece of work has a [`Slot`]. The launch path asks for it ([`Slot::ask`]),
//!   a pool thread encodes it ([`Slot::begin`], [`Slot::finish`]) and the
//!   encode path takes the result at the piece's position ([`Slot::take`]).
//! - The pieces share state on the encode side (the structures they build
//!   and refit, the slots they bind, the group the unix side keeps open).
//!   Encoding in place is therefore a point on one line: the pieces are
//!   encoded in launch order. [`Generation`] keeps that: a pre-encode
//!   remembers the generation when it began and stands only if nothing moved
//!   it since. Every piece encoded in place moves it (`bump`, before it
//!   runs, under the same lock the pool takes while it encodes), so an
//!   early command buffer that stands is one that nothing was encoded
//!   in between with, and a discard cascades to every pre-encode made after
//!   it.
//! - The caller adds its own guard value (page tables, tile mappings and
//!   residency: whatever the encoding read), read when the pre-encode begins
//!   and again at the take; a different value discards it.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// The counter that orders pre-encodes against encodes in place.
#[derive(Debug, Default)]
pub struct Generation(AtomicU64);

impl Generation {
    pub const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    pub fn current(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    /// Something that pre-encodes may not have seen happened (a piece is
    /// encoded in place; a discard; a change of what encoding reads).
    pub fn bump(&self) -> u64 {
        self.0.fetch_add(1, Ordering::AcqRel) + 1
    }
}

/// Why a piece is encoded in place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// Nothing asked for it (the switch was off, or its list was not seen).
    NotAsked,
    /// Asked, and the pool had not begun it: taken back.
    NotStarted,
    /// The pre-encode failed or tainted itself (a skipped piece, a lock busy).
    Failed,
    /// Another piece was encoded in place since it began.
    GenerationMoved,
    /// The guard value (page tables, tile mappings, residency) changed.
    GuardMoved,
    /// The submission is on another lane than the command buffer's.
    Lane,
}

impl Why {
    pub const COUNT: usize = 6;
    pub const NAMES: [&'static str; Self::COUNT] = [
        "not asked",
        "not started",
        "failed",
        "generation moved",
        "guard moved",
        "other lane",
    ];
}

/// What [`Slot::take`] decides.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome<B> {
    /// The early command buffer stands: commit it here.
    Adopt { buf: B, encode_us: u64 },
    /// Encode in place. `discarded` is an early command buffer that must be
    /// dropped (never committed).
    InPlace { why: Why, discarded: Option<B> },
}

#[derive(Debug)]
enum State<B> {
    Idle,
    Queued,
    Encoding,
    Ready { buf: B, generation: u64, guard: u64, lane: usize, encode_us: u64 },
    Failed,
    Gone,
}

/// One piece of work's early command buffer.
#[derive(Debug)]
pub struct Slot<B> {
    state: Mutex<State<B>>,
    moved: Condvar,
}

impl<B> Default for Slot<B> {
    fn default() -> Self {
        Self { state: Mutex::new(State::Idle), moved: Condvar::new() }
    }
}

impl<B> Slot<B> {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State<B>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The launch path asks for the piece to be encoded early. False if it
    /// was asked before (or taken): a slot serves one execution of its list.
    pub fn ask(&self) -> bool {
        let mut s = self.lock();
        if matches!(*s, State::Idle) {
            *s = State::Queued;
            true
        } else {
            false
        }
    }

    /// The pool thread is about to encode the piece: the generation it
    /// encodes against. None if the piece was taken back or is not queued.
    /// Call it under the lock that encodes in place take too.
    pub fn begin(&self, generation: &Generation) -> Option<u64> {
        let mut s = self.lock();
        if matches!(*s, State::Queued) {
            *s = State::Encoding;
            Some(generation.current())
        } else {
            None
        }
    }

    /// The pool thread's result: the buffer with the generation `begin`
    /// returned, the guard it read and the lane it was made for; or None
    /// where the encoding failed.
    pub fn finish(&self, result: Option<(B, u64, u64, usize, u64)>) {
        let mut s = self.lock();
        *s = match result {
            Some((buf, generation, guard, lane, encode_us)) => {
                State::Ready { buf, generation, guard, lane, encode_us }
            }
            None => State::Failed,
        };
        self.moved.notify_all();
    }

    /// The encode path is at the piece: waits for a pre-encode in progress
    /// and decides. `lane` and `guard` are the submission's now. The caller
    /// bumps `generation` for every `InPlace` (before it encodes, under the
    /// encode lock) and not for `Adopt`.
    pub fn take(&self, generation: &Generation, guard: u64, lane: usize) -> Outcome<B> {
        let mut s = self.lock();
        while matches!(*s, State::Encoding) {
            s = self.moved.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        match std::mem::replace(&mut *s, State::Gone) {
            State::Idle => Outcome::InPlace { why: Why::NotAsked, discarded: None },
            State::Queued => Outcome::InPlace { why: Why::NotStarted, discarded: None },
            State::Failed => Outcome::InPlace { why: Why::Failed, discarded: None },
            State::Gone => Outcome::InPlace { why: Why::NotAsked, discarded: None },
            State::Encoding => unreachable!("waited for above"),
            State::Ready { buf, generation: made, guard: seen, lane: made_for, encode_us } => {
                let why = if made_for != lane {
                    Some(Why::Lane)
                } else if made != generation.current() {
                    Some(Why::GenerationMoved)
                } else if seen != guard {
                    Some(Why::GuardMoved)
                } else {
                    None
                };
                match why {
                    None => Outcome::Adopt { buf, encode_us },
                    Some(why) => Outcome::InPlace { why, discarded: Some(buf) },
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready(slot: &Slot<u32>, epoch: &Generation, buf: u32, guard: u64) {
        assert!(slot.ask());
        let at = slot.begin(epoch).expect("queued");
        slot.finish(Some((buf, at, guard, 0, 700)));
    }

    #[test]
    fn a_pre_encode_nothing_moved_stands() {
        let (epoch, slot) = (Generation::new(), Slot::new());
        ready(&slot, &epoch, 7, 11);
        assert_eq!(slot.take(&epoch, 11, 0), Outcome::Adopt { buf: 7, encode_us: 700 });
    }

    #[test]
    fn a_piece_never_asked_is_encoded_in_place() {
        let (epoch, slot) = (Generation::new(), Slot::<u32>::new());
        assert_eq!(
            slot.take(&epoch, 0, 0),
            Outcome::InPlace { why: Why::NotAsked, discarded: None }
        );
    }

    #[test]
    fn a_guard_bump_discards_and_encodes_in_place() {
        let (epoch, slot) = (Generation::new(), Slot::new());
        ready(&slot, &epoch, 7, 11);
        assert_eq!(
            slot.take(&epoch, 12, 0),
            Outcome::InPlace { why: Why::GuardMoved, discarded: Some(7) }
        );
    }

    #[test]
    fn a_lane_change_discards() {
        let (epoch, slot) = (Generation::new(), Slot::new());
        ready(&slot, &epoch, 7, 11);
        assert_eq!(
            slot.take(&epoch, 11, 1),
            Outcome::InPlace { why: Why::Lane, discarded: Some(7) }
        );
    }

    #[test]
    fn a_piece_encoded_in_place_discards_every_pre_encode_made_before_it() {
        let epoch = Generation::new();
        let (a, b) = (Slot::new(), Slot::new());
        ready(&a, &epoch, 1, 5);
        ready(&b, &epoch, 2, 5);
        // Piece `a` is discarded by a guard change and encoded in place,
        // which moves the generation: `b`, made against the state before
        // that, is discarded with it though its own guard is fine.
        assert!(matches!(a.take(&epoch, 6, 0), Outcome::InPlace { why: Why::GuardMoved, .. }));
        epoch.bump();
        assert_eq!(
            b.take(&epoch, 5, 0),
            Outcome::InPlace { why: Why::GenerationMoved, discarded: Some(2) }
        );
    }

    #[test]
    fn adopting_in_order_moves_nothing() {
        let epoch = Generation::new();
        let slots: Vec<_> = (0..4).map(|_| Slot::new()).collect();
        for (i, s) in slots.iter().enumerate() {
            ready(s, &epoch, i as u32, 9);
        }
        for (i, s) in slots.iter().enumerate() {
            assert_eq!(s.take(&epoch, 9, 0), Outcome::Adopt { buf: i as u32, encode_us: 700 });
        }
    }

    #[test]
    fn a_piece_taken_back_before_it_began_is_not_encoded_by_the_pool() {
        let (epoch, slot) = (Generation::new(), Slot::<u32>::new());
        assert!(slot.ask());
        assert_eq!(
            slot.take(&epoch, 0, 0),
            Outcome::InPlace { why: Why::NotStarted, discarded: None }
        );
        assert_eq!(slot.begin(&epoch), None);
    }

    #[test]
    fn a_failed_pre_encode_is_encoded_in_place() {
        let (epoch, slot) = (Generation::new(), Slot::<u32>::new());
        assert!(slot.ask());
        slot.begin(&epoch);
        slot.finish(None);
        assert_eq!(
            slot.take(&epoch, 0, 0),
            Outcome::InPlace { why: Why::Failed, discarded: None }
        );
    }

    #[test]
    fn the_take_waits_for_a_pre_encode_in_progress() {
        let epoch = Arc::new(Generation::new());
        let slot = Slot::new();
        assert!(slot.ask());
        let at = slot.begin(&epoch).unwrap();
        let (s2, g2) = (slot.clone(), epoch.clone());
        let taker = std::thread::spawn(move || s2.take(&g2, 3, 0));
        std::thread::sleep(std::time::Duration::from_millis(30));
        slot.finish(Some((9u32, at, 3, 0, 5)));
        assert_eq!(taker.join().unwrap(), Outcome::Adopt { buf: 9, encode_us: 5 });
    }

    #[test]
    fn a_slot_serves_one_execution() {
        let (epoch, slot) = (Generation::new(), Slot::new());
        ready(&slot, &epoch, 1, 0);
        assert!(!slot.ask());
        let _ = slot.take(&epoch, 0, 0);
        assert!(!slot.ask());
    }

    #[test]
    fn flipping_the_switch_between_flights_is_safe() {
        // Flight 1 asked (switch on), flight 2 not (off), flight 3 asked
        // again. Flight 2's piece is encoded in place and moves the
        // generation, so flight 3's, made before it, is discarded, not
        // adopted out of order.
        let epoch = Generation::new();
        let (f1, f2, f3) = (Slot::new(), Slot::<u32>::new(), Slot::new());
        ready(&f1, &epoch, 1, 0);
        ready(&f3, &epoch, 3, 0);
        assert!(matches!(f1.take(&epoch, 0, 0), Outcome::Adopt { .. }));
        assert!(matches!(f2.take(&epoch, 0, 0), Outcome::InPlace { why: Why::NotAsked, .. }));
        epoch.bump();
        assert!(matches!(
            f3.take(&epoch, 0, 0),
            Outcome::InPlace { why: Why::GenerationMoved, discarded: Some(3) }
        ));
    }
}
