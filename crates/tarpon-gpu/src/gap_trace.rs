//! `TARPON_GAP_TRACE=1` (off by default, diagnostics; wants
//! `TARPON_HITCH_PROF=1` for the preparation's pieces): what fills the GPU's
//! idle time before each host flight, per cause, in ms per frame.
//!
//! Every flight launch knows the three instants the GPU's idle time before
//! it is split at ([`gap`]): `free` (the GPU finished our last work), `asked`
//! (the submit worker began this flight) and `launched` (its command lists
//! went to the host queue). Threads note the pieces of their time as spans
//! (a label, a start and an end) as they pass: the submit worker's
//! preparation by phase ([`crate::hitch`]), its landings by phase, waits for
//! the GPU, `ExecuteCommandLists` and `Present` of the title's threads,
//! the worker's idle wait for work. Reported per frame:
//!
//! - `free` to `asked` (nothing to run): each instant goes to the title's
//!   spans first (a title thread inside our code), then to any other
//!   thread's span (the shortest one: the innermost), and what no span of
//!   ours covers is the title running its own code, or waiting there;
//! - `asked` to `launched` (preparing): the launching thread's spans only,
//!   the shortest first, and what no span covers (unlabelled preparation).
//!
//! The report names the causes by ms per frame of idle time, the longest
//! first, and counts the gaps of 0.5 ms or more.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// What a span is: a `hitch` counter or a site's own label.
#[derive(Clone, Copy)]
pub(crate) enum Label {
    C(crate::hitch::C),
    S(&'static str),
}

impl Label {
    fn text(self) -> String {
        match self {
            Label::C(c) => format!("{c:?}"),
            Label::S(s) => s.to_string(),
        }
    }

    fn title(self) -> bool {
        matches!(self, Label::S(s) if s.starts_with("title"))
    }
}

struct Span {
    thread: u32,
    label: Label,
    start: Instant,
    end: Instant,
}

struct Gap {
    thread: u32,
    free: Instant,
    asked: Instant,
    launched: Instant,
}

static SPANS: Mutex<Vec<Span>> = Mutex::new(Vec::new());
static GAPS: Mutex<Vec<Gap>> = Mutex::new(Vec::new());
static NAMES: Mutex<Vec<(u32, String)>> = Mutex::new(Vec::new());
static NEXT: AtomicU32 = AtomicU32::new(1);

/// Whether the tracer is on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_GAP_TRACE");
        if on {
            tracing::info!(
                "TARPON_GAP_TRACE=1: the GPU's idle time before each flight laid against what the threads were doing"
            );
        }
        on
    })
}

fn thread_id() -> u32 {
    thread_local! {
        static ID: u32 = {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let name = std::thread::current().name().unwrap_or("unnamed").to_string();
            NAMES.lock().unwrap_or_else(|e| e.into_inner()).push((id, name));
            id
        };
    }
    ID.with(|i| *i)
}

/// This thread spent `start` to `end` on `label`.
pub(crate) fn span(label: Label, start: Instant, end: Instant) {
    if !on() || end.saturating_duration_since(start) < Duration::from_micros(30) {
        return;
    }
    let thread = thread_id();
    let mut spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    if spans.len() < 200_000 {
        spans.push(Span {
            thread,
            label,
            start,
            end,
        });
    }
}

/// This thread spent the `d` before now on `label`.
pub(crate) fn lately(label: Label, d: Duration) {
    if on() {
        let now = Instant::now();
        span(label, now.checked_sub(d).unwrap_or(now), now);
    }
}

/// A flight was launched by this thread: the GPU was free from `free`, the
/// flight asked for at `asked`, launched at `launched`.
pub(crate) fn gap(free: Instant, asked: Instant, launched: Instant) {
    if !on() || launched.saturating_duration_since(free) < Duration::from_micros(500) {
        return;
    }
    let thread = thread_id();
    GAPS.lock().unwrap_or_else(|e| e.into_inner()).push(Gap {
        thread,
        free,
        asked,
        launched,
    });
}

/// Splits `[from, to)` among the spans that cover it, each instant to the
/// best one by `rank` (lower wins), and adds the ms to `out` by label text;
/// what no span covers goes to `rest`.
fn attribute(
    from: Instant,
    to: Instant,
    spans: &[&Span],
    rank: impl Fn(&Span) -> (u8, Duration),
    rest: &str,
    out: &mut HashMap<String, f64>,
) {
    if to <= from {
        return;
    }
    let mut cuts = vec![from, to];
    for s in spans {
        for t in [s.start, s.end] {
            if t > from && t < to {
                cuts.push(t);
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let best = spans
            .iter()
            .filter(|s| s.start <= a && s.end >= b)
            .min_by_key(|s| rank(s));
        let ms = b.duration_since(a).as_secs_f64() * 1e3;
        let key = best.map_or_else(|| rest.to_string(), |s| s.label.text());
        *out.entry(key).or_default() += ms;
    }
}

fn top(map: &HashMap<String, f64>, frames: f64, n: usize) -> String {
    let mut v: Vec<(&String, &f64)> = map.iter().collect();
    v.sort_by(|a, b| b.1.total_cmp(a.1));
    v.iter()
        .take(n)
        .map(|(k, ms)| format!("{k} {:.1}", **ms / frames))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The frame report's line, over `frames` frames.
pub(crate) fn log(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let gaps = std::mem::take(&mut *GAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if gaps.is_empty() {
        return;
    }
    let spans = SPANS.lock().unwrap_or_else(|e| e.into_inner());
    let (mut nothing, mut preparing) = (HashMap::new(), HashMap::new());
    let mut by_thread: HashMap<u32, f64> = HashMap::new();
    let (mut total_a, mut total_b) = (0.0, 0.0);
    for g in &gaps {
        let ready = g.asked.max(g.free);
        total_a += ready.saturating_duration_since(g.free).as_secs_f64() * 1e3;
        total_b += g.launched.saturating_duration_since(ready).as_secs_f64() * 1e3;
        *by_thread.entry(g.thread).or_default() +=
            g.launched.saturating_duration_since(ready).as_secs_f64() * 1e3;
        // Nothing to run: the title's spans first, then the others'.
        let around: Vec<&Span> = spans
            .iter()
            .filter(|s| s.end > g.free && s.start < ready)
            .collect();
        attribute(
            g.free,
            ready,
            &around,
            |s| (u8::from(!s.label.title()), s.end.duration_since(s.start)),
            "(no span of ours: the title running its own code or waiting in it)",
            &mut nothing,
        );
        // Preparing: the launching thread's spans.
        let mine: Vec<&Span> = spans
            .iter()
            .filter(|s| s.thread == g.thread && s.end > ready && s.start < g.launched)
            .collect();
        attribute(
            ready,
            g.launched,
            &mine,
            |s| (0, s.end.duration_since(s.start)),
            "(unlabelled)",
            &mut preparing,
        );
    }
    let names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let threads = by_thread
        .iter()
        .map(|(id, ms)| {
            let name = names
                .iter()
                .find(|(i, _)| i == id)
                .map_or("?", |(_, n)| n.as_str());
            format!("{name} {:.1}", ms / frames)
        })
        .collect::<Vec<_>>()
        .join(", ");
    tracing::info!(
        "GPU idle gaps before flights per frame (TARPON_GAP_TRACE=1): {:.1} gaps, {:.1} ms with nothing to run [{}]; {:.1} ms preparing [{}]; preparing threads: {}",
        gaps.len() as f64 / frames,
        total_a / frames,
        top(&nothing, frames, 8),
        total_b / frames,
        top(&preparing, frames, 10),
        threads,
    );
    drop(spans);
    // What can still lie in a later gap: the last two seconds.
    let horizon = Instant::now().checked_sub(Duration::from_secs(2));
    if let Some(h) = horizon {
        SPANS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|s| s.end >= h);
    }
}
