//! `MANGROVE_FLIGHT_TIMELINE=1` (off by default, diagnostics): per frame,
//! when each title submission arrived, how long settling its lists took (the
//! deferred translation, `crate::list::settle`), when it was held, and each
//! host flight's asked / landed / prepared / sent times. All are QPC
//! milliseconds, the clock of mangrove-d3d12's per-present command-buffer
//! line ("ms from QPC …"), so the GPU's idle gaps can be laid against the
//! host steps that fill them. One line per frame, at the held-work report.

use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// Whether the timeline is kept.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MANGROVE_FLIGHT_TIMELINE").is_ok_and(|v| v == "1");
        if on {
            tracing::info!("flight timeline on (MANGROVE_FLIGHT_TIMELINE=1): one line per frame");
        }
        on
    })
}

#[derive(Debug, Clone, Copy)]
enum Event {
    /// A title `ExecuteCommandLists`: its lists, arrival, lists settled,
    /// the queues' lock taken, and its segments held.
    Title {
        lists: u32,
        arrived: f64,
        settled: f64,
        locked: f64,
        held: f64,
    },
    /// A host flight: its fence value, segments, whether on the second
    /// queue, and asked / landed / prepared / sent.
    Flight {
        fence: u64,
        segments: u32,
        second_queue: bool,
        asked: f64,
        landed: f64,
        prepared: f64,
        sent: f64,
    },
}

static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());

fn qpc_ms_now() -> f64 {
    #[cfg(windows)]
    {
        static FREQ: OnceLock<f64> = OnceLock::new();
        let freq = *FREQ.get_or_init(|| {
            let mut f = 0i64;
            // SAFETY: a valid out pointer.
            unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
            f.max(1) as f64
        });
        let mut c = 0i64;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut c) };
        c as f64 * 1e3 / freq
    }
    #[cfg(not(windows))]
    0.0
}

/// `Instant`s as QPC milliseconds: both clocks are read once now, and each
/// instant is placed by its distance from that now.
fn to_qpc(now_qpc: f64, now: Instant, t: Instant) -> f64 {
    now_qpc - now.saturating_duration_since(t).as_secs_f64() * 1e3
}

/// A title submission (`queue::execute`), from its `Instant`s.
pub(crate) fn title(
    lists: u32,
    arrived: Instant,
    settled: Instant,
    locked: Instant,
    held: Instant,
) {
    let (q, now) = (qpc_ms_now(), Instant::now());
    let e = Event::Title {
        lists,
        arrived: to_qpc(q, now, arrived),
        settled: to_qpc(q, now, settled),
        locked: to_qpc(q, now, locked),
        held: to_qpc(q, now, held),
    };
    EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(e);
}

/// A host flight (`host::flight::execute_flight1_on`), from its `Instant`s.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flight(
    fence: u64,
    segments: usize,
    second_queue: bool,
    asked: Instant,
    landed: Instant,
    prepared: Instant,
    sent: Instant,
) {
    let (q, now) = (qpc_ms_now(), Instant::now());
    let e = Event::Flight {
        fence,
        segments: segments as u32,
        second_queue,
        asked: to_qpc(q, now, asked),
        landed: to_qpc(q, now, landed),
        prepared: to_qpc(q, now, prepared),
        sent: to_qpc(q, now, sent),
    };
    EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(e);
}

/// The frame's line: every event since the last report, in order of its
/// first time, relative to the first event (its QPC time is printed once).
pub(crate) fn report(frame: u64) {
    let events = std::mem::take(&mut *EVENTS.lock().unwrap_or_else(|e| e.into_inner()));
    if events.is_empty() {
        return;
    }
    let first = |e: &Event| match *e {
        Event::Title { arrived, .. } => arrived,
        Event::Flight { asked, .. } => asked,
    };
    let base = events.iter().map(first).fold(f64::INFINITY, f64::min);
    let mut events = events;
    events.sort_by(|a, b| first(a).total_cmp(&first(b)));
    let r = |t: f64| t - base;
    let parts: Vec<String> = events
        .iter()
        .map(|e| match *e {
            Event::Title {
                lists,
                arrived,
                settled,
                locked,
                held,
            } => format!(
                "T{lists} {:.1}>{:.1}>{:.1}>{:.1}",
                r(arrived),
                r(settled),
                r(locked),
                r(held)
            ),
            Event::Flight {
                fence,
                segments,
                second_queue,
                asked,
                landed,
                prepared,
                sent,
            } => format!(
                "F{fence}{}x{segments} {:.1}>{:.1}>{:.1}>{:.1}",
                if second_queue { "c" } else { "" },
                r(asked),
                r(landed),
                r(prepared),
                r(sent)
            ),
        })
        .collect();
    tracing::info!(
        frame,
        "flight timeline (MANGROVE_FLIGHT_TIMELINE) from QPC {base:.3} ms: title submissions Tlists \
         arrived>settled>locked>held, flights F<fence>[c on the second queue]x<segments> \
         asked>landed>prepared>sent: {}",
        parts.join(", ")
    );
}
