//! The release gate of the committed-buffer pool (`src/pool_gate.rs`,
//! `TARPON_D3D12_RELEASE_GATE=1`). Plain `std`, so the tests run on any
//! host: the file is compiled into this test directly.

#[path = "../src/pool_gate.rs"]
#[allow(dead_code)]
mod pool_gate;

use pool_gate::{Gate, PENDING, old_rule};

/// Two lanes: lane 0 has command buffers 1..=10 in flight, lane 1 runs 11
/// and finishes first. The highest number seen done is 11, so the old rule
/// takes a buffer released after 10 was committed as free while lane 0
/// still runs 1..=10. The gate waits for the ticket every lane is done up
/// to.
#[test]
fn a_later_lane_finishing_first_does_not_free_the_buffer() {
    let after = 10;
    let done_seq_max = 11;
    assert!(
        old_rule(after, done_seq_max),
        "the hole: the old rule says free"
    );
    let mut g = Gate::at_release(0, Some(10));
    // Lane 0 done up to 0, lane 1 up to 11: every lane is done up to 0.
    assert!(!g.open(0, || unreachable!(), || 0));
    assert!(!g.open(0, || unreachable!(), || 9));
    assert!(g.open(0, || unreachable!(), || 10));
}

#[test]
fn nothing_in_flight_is_free_at_once() {
    let mut g = Gate::at_release(0, None);
    assert_eq!(g.ticket, 0);
    assert!(g.open(0, || unreachable!(), || 0));
}

/// Released while a submission that reaches it is recorded (epoch 5 open):
/// its command buffers are committed after the release, with higher
/// numbers, which the old rule never waits for. The gate waits for the
/// epoch to end, then for the ticket of what was sent by then.
#[test]
fn work_recorded_before_and_sent_after_the_release_is_waited_for() {
    let mut g = Gate::at_release(5, Some(3));
    assert_eq!(g.ticket, PENDING);
    // Epoch 5 still open: closed is 4.
    assert!(!g.open(4, || panic!("no ticket before the epoch ends"), || 100));
    assert_eq!(g.ticket, PENDING);
    // Ended; by then tickets up to 7 were sent.
    assert!(!g.open(5, || Some(7), || 6));
    assert_eq!(g.ticket, 7);
    assert!(g.open(5, || unreachable!(), || 7));
}

#[test]
fn an_epoch_ended_with_nothing_in_flight_opens() {
    let mut g = Gate::at_release(2, Some(1));
    assert!(g.open(3, || None, || 0));
    assert_eq!(g.ticket, 0);
}

#[test]
fn off_by_default() {
    // SAFETY: this test's own process; nothing else reads the switch.
    unsafe { std::env::remove_var("TARPON_D3D12_RELEASE_GATE") };
    assert!(!pool_gate::on());
}
