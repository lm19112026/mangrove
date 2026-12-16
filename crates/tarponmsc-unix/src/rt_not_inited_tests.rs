//! Every unix ray-tracing op that reaches the unix side before the first in-place piece has made the state
//! (`INIT`). The game's real order: the world loads, the recorder's first pieces ask for pre-encodes and send the
//! flushes of their groups while there is no title memory source yet, so no piece got as far as `INIT`. None of
//! these may fail in a way the host reads as "turn ray tracing off for the run" (a run of `stack-fg-load` lost
//! ray tracing to `FLUSH_TOPS` answering "ray tracing is not initialised").
//!
//! These tests need no Metal device: they run on a state of their own that nothing initialised.

use crate::rt_call::*;

fn zeroed() -> RtParams {
    // SAFETY: plain numbers and null pointers.
    unsafe { std::mem::zeroed() }
}

fn call(state: &mut Option<State>, op: u32, cmdbuf: u64) -> (Result<(), String>, RtParams) {
    let mut p = zeroed();
    p.op = op;
    p.cmdbuf = cmdbuf;
    p.off = 7;
    // SAFETY: no arrays.
    let r = unsafe { run_in(state, &mut p) };
    (r, p)
}

/// The flushes and the status have nothing to do before `INIT`; every other op answers [`NOT_INITIALISED`]
/// (never another text, which the host would take for a failure). Nothing is created by any of them.
#[test]
fn every_op_before_init_is_a_no_op_or_not_ready_and_never_a_failure() {
    let mut state: Option<State> = None;
    let flushes = [FLUSH, FLUSH_LEAVES, FLUSH_TOPS, STATUS];
    let needs_state =
        [BUILD, RELEASE, ENCODE, ENCODE_TOP, ENCODE_LEAF, ENCODE_INSTANCES, PRE_BEGIN, PRE_END, PRE_ADOPT, PRE_ABORT];
    // Every op code there is below the highest one: a new op added without a line here fails this.
    let all: Vec<u32> = std::iter::once(INIT).chain(flushes).chain(needs_state).collect();
    assert_eq!(all.iter().copied().max(), Some(FLUSH_TOPS));
    for op in 1..=FLUSH_TOPS {
        assert!(all.contains(&op), "op {op} is not covered by the before-INIT test");
    }
    for op in flushes {
        let (r, p) = call(&mut state, op, 0x1000);
        assert_eq!(r, Ok(()), "op {op} before INIT");
        assert_eq!(p.off, 0, "op {op} before INIT does not turn ray tracing off");
    }
    for op in needs_state {
        let (r, _) = call(&mut state, op, 0x1000);
        assert_eq!(r, Err(NOT_INITIALISED.to_string()), "op {op} before INIT is 'not ready', nothing else");
    }
    assert!(state.is_none(), "no op but INIT makes the state");
    assert_eq!(NOT_INITIALISED, "ray tracing is not initialised", "the host matches this text");
}

/// The game's order: the first pieces' pre-encode begin, the group flushes and the top batch flush all come
/// while nothing is initialised, then the first in-place piece's `INIT`, then the flush and pre-encode ops go
/// through as usual. With a device only; without one the order up to `INIT` is still checked.
#[test]
fn the_games_first_ops_before_init_then_init_then_the_flushes_and_a_pre_encode() {
    let mut state: Option<State> = None;
    // The recorder's first pieces with no memory source: begin (not ready), the group's flush, the leaf flush,
    // the top batch flush.
    assert_eq!(call(&mut state, PRE_BEGIN, 0x2000).0, Err(NOT_INITIALISED.to_string()));
    for op in [FLUSH, FLUSH_LEAVES, FLUSH_TOPS] {
        let (r, p) = call(&mut state, op, 0x2000);
        assert_eq!((r, p.off), (Ok(()), 0), "op {op}");
    }
    assert!(state.is_none());
    // (`rig` skips without a ray-tracing device; the order up to INIT is checked either way.)
    let Some(rig) = crate::rt_gather_tests::rig() else {
        return;
    };
    let mut init = zeroed();
    init.op = INIT;
    init.device = rig.device as u64;
    // SAFETY: a live ray-tracing device.
    assert_eq!(unsafe { run_in(&mut state, &mut init) }, Ok(()));
    assert!(state.is_some());
    // After INIT the flushes with nothing kept and a pre-encode of an empty piece work as before.
    for op in [FLUSH, FLUSH_LEAVES, FLUSH_TOPS] {
        let (r, p) = call(&mut state, op, 0x2000);
        assert_eq!((r, p.off), (Ok(()), 0), "op {op} after INIT");
    }
    assert_eq!(call(&mut state, PRE_BEGIN, 0x2000).0, Ok(()));
    assert_eq!(call(&mut state, PRE_END, 0x2000).0, Ok(()));
    assert_eq!(call(&mut state, PRE_ADOPT, 0x2000).0, Ok(()));
}

/// `TARPON_PREENCODE_ASK_EARLY`: the pool begins the pieces of flights ahead of the launch, so many `PRE_BEGIN`s
/// (one per piece, flights ahead of each other) reach the unix side before the first in-place piece ran `INIT`.
/// Each answers "not ready" and creates nothing; no op of the pre-encode sequence turns ray tracing off. This is the
/// order of the early ask point: begin, begin, begin ... (flight N, flight N+1) before any `INIT`, then the
/// launch's in-place pieces.
#[test]
fn early_asks_begin_many_pieces_of_several_flights_before_init_without_ever_failing() {
    let mut state: Option<State> = None;
    for flight in 0..3u64 {
        for piece in 0..4u64 {
            let cmdbuf = 0x3000 + flight * 0x100 + piece;
            let (r, _) = call(&mut state, PRE_BEGIN, cmdbuf);
            assert_eq!(r, Err(NOT_INITIALISED.to_string()), "flight {flight} piece {piece}");
        }
    }
    // The pool then aborts what it never began (the host ignores NOT_INITIALISED for the abort, the unix side
    // answers exactly it) and the end/adopt of a piece that never began: all "not ready", none a failure.
    for op in [PRE_END, PRE_ABORT, PRE_ADOPT] {
        assert_eq!(call(&mut state, op, 0x3000).0, Err(NOT_INITIALISED.to_string()), "op {op}");
    }
    assert!(state.is_none(), "nothing was made by the early begins");
}

/// `TARPON_RT_PREENCODE_REQUEUE`: a piece handed back to the pool meets the unix side again with the ops it
/// used before (no new op): begin, then, where the pieces before it were encoded in place, abort of the earlier
/// attempt and a second begin. Before `INIT` every one of them answers "not ready" and nothing is created; the
/// host reads that as "encode in place", never as a failure.
#[test]
fn a_requeued_piece_meets_a_unix_side_that_is_not_ready_with_no_state_and_no_failure() {
    let mut state: Option<State> = None;
    for round in 0..3u64 {
        let cmdbuf = 0x3000 + round;
        assert_eq!(call(&mut state, PRE_BEGIN, cmdbuf).0, Err(NOT_INITIALISED.to_string()));
        assert_eq!(call(&mut state, PRE_ABORT, cmdbuf).0, Err(NOT_INITIALISED.to_string()));
        // The second attempt after the hand back.
        assert_eq!(call(&mut state, PRE_BEGIN, cmdbuf + 0x100).0, Err(NOT_INITIALISED.to_string()));
        for op in [FLUSH, FLUSH_LEAVES, FLUSH_TOPS] {
            let (r, p) = call(&mut state, op, cmdbuf);
            assert_eq!((r, p.off), (Ok(()), 0), "op {op}");
        }
    }
    assert!(state.is_none(), "nothing made the state");
}
