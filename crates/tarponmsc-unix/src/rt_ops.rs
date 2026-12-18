//! M9: CPU time and calls per unix op (`TARPON_RT_TOP_SPLIT=1` or `TARPON_RTAS_GAPS=1`; one `OnceLock` read when off),
//! plus the time the state lock was waited for, the sweep, and the report: the parts of a request that no step counter
//! of `rt_split` / `rt_call_split` names.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Op numbers are below 32; these slots follow them.
pub(crate) const LOCK_WAIT: usize = 32;
pub(crate) const SWEEP: usize = 33;
pub(crate) const REPORT: usize = 34;
const SLOTS: usize = 35;

static NS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];
static CALLS: [AtomicU64; SLOTS] = [const { AtomicU64::new(0) }; SLOTS];

const NAMES: [(usize, &str); 20] = [
    (1, "INIT"),
    (2, "BUILD"),
    (3, "RELEASE"),
    (4, "STATUS"),
    (5, "ENCODE"),
    (6, "ENCODE_TOP"),
    (7, "ENCODE_LEAF"),
    (8, "ENCODE_INSTANCES"),
    (9, "FLUSH"),
    (10, "FLUSH_LEAVES"),
    (11, "PRE_BEGIN"),
    (12, "PRE_END"),
    (13, "PRE_ADOPT"),
    (14, "PRE_ABORT"),
    (15, "FLUSH_TOPS"),
    (16, "PRE_ENCODE"),
    (LOCK_WAIT, "lock wait"),
    (SWEEP, "sweep"),
    (REPORT, "report"),
    (0, "other"),
];

pub(crate) fn start() -> Option<Instant> {
    crate::rt_split::on().then(Instant::now)
}

pub(crate) fn add(slot: usize, since: Option<Instant>) {
    if let Some(t) = since {
        let slot = slot.min(SLOTS - 1);
        NS[slot].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        CALLS[slot].fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) fn snapshot() -> ([u64; SLOTS], [u64; SLOTS]) {
    (
        std::array::from_fn(|i| NS[i].load(Ordering::Relaxed)),
        std::array::from_fn(|i| CALLS[i].load(Ordering::Relaxed)),
    )
}

pub(crate) fn reset() {
    for i in 0..SLOTS {
        NS[i].store(0, Ordering::Relaxed);
        CALLS[i].store(0, Ordering::Relaxed);
    }
}

/// The line: per op `calls x us per call = total ms`, ops with calls only.
pub(crate) fn line() -> Option<String> {
    static GATE: crate::rt_split::Throttle = crate::rt_split::Throttle::new();
    if !crate::rt_split::on() {
        return None;
    }
    let (ns, calls) = snapshot();
    if calls.iter().all(|&c| c == 0) || !crate::rt_split::line_due(&GATE) {
        return None;
    }
    let parts: Vec<String> = NAMES
        .iter()
        .filter(|(i, _)| calls[*i] > 0)
        .map(|&(i, n)| format!("{n} {}x{:.1}us={:.1}ms", calls[i], ns[i] as f64 / 1000.0 / calls[i] as f64, ns[i] as f64 / 1e6))
        .collect();
    Some(format!("tarponmsc rt: CPU per unix op, in all (TARPON_RT_TOP_SPLIT; M9): {}", parts.join(", ")))
}
