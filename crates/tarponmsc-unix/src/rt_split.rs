//! `TARPON_RT_TOP_SPLIT=1` (or `TARPON_RTAS_GAPS=1`): CPU time of the steps of one top-level and one bottom-level
//! encode, counted separately. Diagnostics only; off by default, and off it costs one `OnceLock` read per step.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Top level: the two vectors the old path makes from the kept table (title address -> resource id pairs, and the
/// structures for `useResources`).
pub(crate) const T_VEC: usize = 0;
/// Top level, `TARPON_RT_TOP_KEPT_MAP`: looking up the persistent map (and, on a generation change, rebuilding its buffer).
pub(crate) const T_KMAP: usize = 1;
/// Top level: sorting the pairs.
pub(crate) const T_SORT: usize = 2;
/// Top level: laying the sorted pairs out as words.
pub(crate) const T_WORDS: usize = 3;
/// Top level: the map's buffer (the ~70 KB copy).
pub(crate) const T_COPY: usize = 4;
/// Top level: Metal's size query.
pub(crate) const T_SIZE: usize = 5;
/// Top level: the other buffers, the descriptor, the structure allocation.
pub(crate) const T_ALLOC: usize = 6;
/// Top level: `useResources` over the kept structures.
pub(crate) const T_USERES: usize = 7;
/// Top level: the rest of the encode (encoders, dispatch, the build call).
pub(crate) const T_ENCODE: usize = 8;
pub(crate) const T_CALLS: usize = 9;
/// Bottom level: the pooled buffers and the gather words.
pub(crate) const B_BUFFERS: usize = 10;
/// Bottom level: the geometry descriptor objects.
pub(crate) const B_DESCS: usize = 11;
/// Bottom level: Metal's size query.
pub(crate) const B_SIZE: usize = 12;
/// Bottom level: the structure allocation and the scratch.
pub(crate) const B_ALLOC: usize = 13;
/// Bottom level: the encoders.
pub(crate) const B_ENCODE: usize = 14;
pub(crate) const B_CALLS: usize = 15;
pub(crate) const STEPS: usize = 16;

const NAMES: [&str; STEPS] = [
    "top: vectors from the kept table",
    "top: kept map lookup",
    "top: sort",
    "top: words",
    "top: map buffer copy",
    "top: size query",
    "top: buffers, descriptor, structure",
    "top: useResources",
    "top: encode",
    "top: calls",
    "blas: buffers",
    "blas: descriptors",
    "blas: size query",
    "blas: structure, scratch",
    "blas: encode",
    "blas: calls",
];

static US: [AtomicU64; STEPS] = [const { AtomicU64::new(0) }; STEPS];

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let set = |n: &str| std::env::var(n).is_ok_and(|v| v.trim() == "1");
        set("TARPON_RT_TOP_SPLIT") || set("TARPON_RTAS_GAPS")
    })
}

/// A running clock, `None` when the counter is off.
pub(crate) fn start() -> Option<Instant> {
    on().then(Instant::now)
}

/// Adds the time since the clock's last lap to `step` and moves the clock on.
pub(crate) fn lap(step: usize, clock: &mut Option<Instant>) {
    if let Some(c) = clock {
        let now = Instant::now();
        US[step].fetch_add(now.duration_since(*c).as_nanos() as u64, Ordering::Relaxed);
        *c = now;
    }
}

pub(crate) fn count(step: usize) {
    if on() {
        US[step].fetch_add(1, Ordering::Relaxed);
    }
}

/// Nanoseconds per step (calls are plain counts) so far.
pub(crate) fn snapshot() -> [u64; STEPS] {
    std::array::from_fn(|i| US[i].load(Ordering::Relaxed))
}

pub(crate) fn reset() {
    for u in &US {
        u.store(0, Ordering::Relaxed);
    }
}

/// Microseconds per call of each top-level step and of each bottom-level step, from a [`snapshot`].
pub(crate) fn per_call(s: &[u64; STEPS]) -> Vec<(&'static str, f64)> {
    let (tc, bc) = (s[T_CALLS].max(1) as f64, s[B_CALLS].max(1) as f64);
    (0..STEPS)
        .filter(|&i| i != T_CALLS && i != B_CALLS)
        .map(|i| (NAMES[i], s[i] as f64 / 1000.0 / if i < B_BUFFERS { tc } else { bc }))
        .collect()
}

/// Lets a diagnostic line out at most once per `every_ms`: [`Throttle::due`] is true for the first call and then
/// again only when that long has passed (the clock is the caller's, so a test can drive it).
pub(crate) struct Throttle(AtomicU64);

impl Throttle {
    pub const fn new() -> Self {
        Throttle(AtomicU64::new(u64::MAX))
    }

    pub fn due(&self, now_ms: u64, every_ms: u64) -> bool {
        let last = self.0.load(Ordering::Relaxed);
        if last != u64::MAX && now_ms < last.saturating_add(every_ms) {
            return false;
        }
        self.0.compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    }
}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Report lines of the counters come out about once per second (they used to print on every bottom-level request:
/// 571 MB of log in one run).
pub(crate) const LINE_EVERY_MS: u64 = 1000;

/// Lines printed and lines held back by the throttle (the bug fix's own "fired" counter).
pub(crate) static LINES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a counter line may print now; counts it either way.
pub(crate) fn line_due(t: &Throttle) -> bool {
    let due = t.due(now_ms(), LINE_EVERY_MS);
    LINES[usize::from(!due)].fetch_add(1, Ordering::Relaxed);
    due
}

static LINE_GATE: Throttle = Throttle::new();

/// The report line (None when off, nothing was counted, or one came out less than a second ago).
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    if !line_due(&LINE_GATE) {
        return None;
    }
    let s = snapshot();
    if s[T_CALLS] == 0 && s[B_CALLS] == 0 {
        return None;
    }
    let steps: Vec<String> = per_call(&s).iter().map(|(n, us)| format!("{n} {us:.1}")).collect();
    Some(format!(
        "tarponmsc rt: CPU us per call by step (TARPON_RT_TOP_SPLIT; {} top levels, {} bottom levels): {}",
        s[T_CALLS],
        s[B_CALLS],
        steps.join(", ")
    ))
}
