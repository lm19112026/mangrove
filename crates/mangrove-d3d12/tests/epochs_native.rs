//! The record-time epochs and the limbo list of exact release
//! (`src/epochs.rs`, `MANGROVE_D3D12_RELEASE_EXACT=1`). Plain `std`, so the
//! tests run on any host, not only under Wine: the file is compiled into
//! this test directly.

#[path = "../src/epochs.rs"]
#[allow(dead_code)]
mod epochs;

use epochs::{Epochs, Limbo};

#[test]
fn nothing_open_means_no_mark() {
    let e = Epochs::new();
    assert_eq!(e.mark(), 0);
    let a = e.begin();
    assert_eq!(a, 1);
    assert_eq!(e.mark(), 1);
    e.end(a);
    assert_eq!(e.mark(), 0);
    assert_eq!(e.closed(), 1);
    assert_eq!(e.open_count(), 0);
}

/// The case a plain sent-counter ticket gets wrong: A is recorded, an object
/// is let go, B begins after and ends first. The object must keep waiting
/// until A has ended, not be freed because B (a later epoch) finished.
#[test]
fn later_epoch_ending_first_does_not_release_earlier_work() {
    let e = Epochs::new();
    let a = e.begin();
    let gate = e.mark();
    assert_eq!(gate, a);
    let b = e.begin();
    e.end(b);
    assert!(e.closed() < gate, "A is still open");
    e.end(a);
    assert!(e.closed() >= gate);
    assert_eq!(e.mark(), 0);
}

#[test]
fn closed_follows_the_oldest_open_epoch() {
    let e = Epochs::new();
    let a = e.begin();
    let b = e.begin();
    let c = e.begin();
    e.end(b);
    assert_eq!(e.closed(), 0);
    e.end(a);
    assert_eq!(e.closed(), 2, "A and B ended, C is open");
    e.end(c);
    assert_eq!(e.closed(), 3);
}

#[test]
fn closed_never_goes_back() {
    let e = Epochs::new();
    let a = e.begin();
    e.end(a);
    let b = e.begin();
    assert_eq!(e.closed(), 1);
    e.end(b);
    assert_eq!(e.closed(), 2);
}

#[test]
fn limbo_gives_back_only_what_ended() {
    let mut l: Limbo<&str> = Limbo::new();
    l.push("x", 3);
    l.push("y", 1);
    l.push("z", 2);
    assert!(l.take_ready(0).is_empty());
    assert_eq!(l.take_ready(1), vec!["y"]);
    assert_eq!(l.take_ready(2), vec!["z"]);
    assert_eq!(l.len(), 1);
    assert_eq!(l.take_ready(10), vec!["x"]);
    assert!(l.is_empty());
}

/// Submissions on several threads while another thread lets objects go:
/// an object marked is only ever taken once every epoch up to its mark has
/// ended.
#[test]
fn threads_never_see_an_object_ready_before_its_epochs_ended() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    let e = Arc::new(Epochs::new());
    let ended: Arc<Mutex<Vec<bool>>> = Arc::new(Mutex::new(vec![false; 4001]));
    let stop = Arc::new(AtomicBool::new(false));
    let violations = Arc::new(AtomicU64::new(0));

    let mut workers = Vec::new();
    for _ in 0..4 {
        let (e, ended) = (e.clone(), ended.clone());
        workers.push(std::thread::spawn(move || {
            for _ in 0..1000 {
                let n = e.begin();
                std::thread::yield_now();
                // Noted as ended before the tracker is told: the tracker may
                // be behind this note, never ahead of it.
                ended.lock().unwrap()[n as usize] = true;
                e.end(n);
            }
        }));
    }
    let checker = {
        let (e, ended, stop, violations) =
            (e.clone(), ended.clone(), stop.clone(), violations.clone());
        std::thread::spawn(move || {
            let mut limbo: Limbo<u64> = Limbo::new();
            while !stop.load(Ordering::Relaxed) {
                let gate = e.mark();
                if gate != 0 {
                    limbo.push(gate, gate);
                }
                for g in limbo.take_ready(e.closed()) {
                    let ended = ended.lock().unwrap();
                    if !ended[1..=g as usize].iter().all(|&x| x) {
                        violations.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        })
    };
    for w in workers {
        w.join().unwrap();
    }
    stop.store(true, Ordering::Relaxed);
    checker.join().unwrap();
    assert_eq!(violations.load(Ordering::Relaxed), 0);
    assert_eq!(e.open_count(), 0);
    assert_eq!(e.closed(), 4000);
}

#[test]
fn scope_without_the_switch_is_inert() {
    // `MANGROVE_D3D12_RELEASE_EXACT` is not set in the test environment.
    if std::env::var_os("MANGROVE_D3D12_RELEASE_EXACT").is_some() {
        return;
    }
    let s = epochs::Scope::begin();
    assert_eq!(epochs::mark(), 0);
    assert_eq!(epochs::EPOCHS.open_count(), 0);
    drop(s);
}

#[test]
fn an_epoch_open_for_too_long_is_ended_by_force() {
    use std::time::Duration;
    let e = Epochs::new();
    let list = e.begin_kind("command list");
    let later = e.begin();
    e.end(later);
    assert_eq!(e.closed(), 0, "the list's epoch holds everything after it");
    assert!(e.expire(Duration::from_secs(3600)).is_empty());
    std::thread::sleep(Duration::from_millis(20));
    let gone = e.expire(Duration::from_millis(5));
    assert_eq!(gone.len(), 1);
    assert_eq!((gone[0].0, gone[0].1), (list, "command list"));
    assert_eq!(e.closed(), 2);
    assert_eq!(e.mark(), 0);
    // Ending it afterwards changes nothing.
    e.end(list);
    assert_eq!(e.closed(), 2);
}

/// A list's epoch ends after the batch's that encoded it: an object let go
/// between recording and the submission waits for both.
#[test]
fn a_list_epoch_outlives_the_batch_that_encodes_it() {
    let e = Epochs::new();
    let list = e.begin_kind("command list");
    let gate = e.mark();
    let batch = e.begin();
    e.end(batch);
    assert!(e.closed() < gate, "the list is still open");
    e.end(list);
    assert!(e.closed() >= gate);
}
