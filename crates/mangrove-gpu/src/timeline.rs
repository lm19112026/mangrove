//! `MANGROVE_FLIGHT_TIMELINE=1` (off by default, diagnostics): per frame,
//! when each title submission arrived, how long settling its lists took (the
//! deferred translation, `crate::list::settle`), when it was held, and each
//! host flight's asked / landed / prepared / sent times. All are QPC
//! milliseconds, the clock of mangrove-d3d12's per-present command-buffer
//! line ("ms from QPC …"), so the GPU's idle gaps can be laid against the
//! host steps that fill them. One line per frame, at the held-work report.
//!
//! `MANGROVE_CRITPATH=1` (off by default, with the timeline on; counting
//! only, no behaviour change) adds what a frame's critical path needs and
//! the line above leaves out:
//! - each flight's preparation split by the submit worker's phases
//!   (`hitch::C::Prep*`, so it needs `MANGROVE_HITCH_PROF=1`), between its
//!   landed and prepared times, with the rest not in any phase;
//! - each landing: who landed it, when it began, when the GPU was seen done,
//!   when the post-GPU work and the landing signal were done, and its end;
//! - each PresentX: entry, the queues' pump lock taken by its drain, the
//!   drain done, and its return to the title;
//! - per title submission, the title's command lists reset and closed since
//!   the submission before it: how many, the first reset and the last close
//!   (when the title had the next frame's lists ready).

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

/// Whether `MANGROVE_CRITPATH=1` (and the timeline is on).
pub(crate) fn critpath_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MANGROVE_CRITPATH");
        if on && !enabled() {
            tracing::warn!("MANGROVE_CRITPATH=1 needs MANGROVE_FLIGHT_TIMELINE=1: off");
        }
        on && enabled()
    })
}

/// The title's command lists reset and closed since the last title
/// submission (`MANGROVE_CRITPATH=1`): resets, closes, first reset, last
/// close.
struct Lists {
    resets: u32,
    closes: u32,
    first_reset: Option<Instant>,
    last_close: Option<Instant>,
}

static LISTS: Mutex<Lists> = Mutex::new(Lists {
    resets: 0,
    closes: 0,
    first_reset: None,
    last_close: None,
});

/// The title reset one of its command lists (`MANGROVE_CRITPATH=1`).
pub(crate) fn list_reset() {
    if !critpath_on() {
        return;
    }
    let now = Instant::now();
    let mut l = LISTS.lock().unwrap_or_else(|e| e.into_inner());
    l.resets += 1;
    l.first_reset.get_or_insert(now);
}

/// The title closed one of its command lists (`MANGROVE_CRITPATH=1`).
pub(crate) fn list_closed() {
    if !critpath_on() {
        return;
    }
    let now = Instant::now();
    let mut l = LISTS.lock().unwrap_or_else(|e| e.into_inner());
    l.closes += 1;
    l.last_close = Some(now);
}

/// The preparation phases of a flight (`hitch::C::PrepEvicting` ..
/// `PrepOther`), nanoseconds.
pub(crate) const PREP_PHASES: usize = 8;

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
        /// `MANGROVE_CRITPATH=1`: the title's lists reset and closed since
        /// its submission before this one: resets, closes, first reset,
        /// last close (NaN: none).
        lists_since: Option<(u32, u32, f64, f64)>,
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
        /// `MANGROVE_CRITPATH=1`: preparation by phase, ms.
        phases: Option<[f64; PREP_PHASES]>,
    },
    /// `MANGROVE_CRITPATH=1`: a landing (its fence; landed by mangrove-flight
    /// or else by a preparing or draining thread): begun, the GPU seen done,
    /// post-GPU work done, landing signal done, end.
    Landing {
        fence: u64,
        by_flight_thread: bool,
        started: f64,
        gpu_done: f64,
        post_gpu: f64,
        signal: f64,
        end: f64,
    },
    /// `MANGROVE_CRITPATH=1`: a PresentX: entry, the pump lock taken by its
    /// drain (entry when it took none), drain done, return.
    Present {
        enter: f64,
        locked: f64,
        drained: f64,
        returned: f64,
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
    let lists_since = critpath_on().then(|| {
        let mut l = LISTS.lock().unwrap_or_else(|e| e.into_inner());
        let at = |t: Option<Instant>| t.map_or(f64::NAN, |t| to_qpc(q, now, t));
        let taken = (l.resets, l.closes, at(l.first_reset), at(l.last_close));
        *l = Lists {
            resets: 0,
            closes: 0,
            first_reset: None,
            last_close: None,
        };
        taken
    });
    let e = Event::Title {
        lists,
        arrived: to_qpc(q, now, arrived),
        settled: to_qpc(q, now, settled),
        locked: to_qpc(q, now, locked),
        held: to_qpc(q, now, held),
        lists_since,
    };
    EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(e);
}

/// `MANGROVE_CRITPATH=1`: a landing (see [`Event::Landing`]).
pub(crate) fn landing(
    fence: u64,
    by_flight_thread: bool,
    started: Instant,
    gpu_done: Instant,
    post_gpu: Instant,
    signal: Instant,
) {
    let (q, now) = (qpc_ms_now(), Instant::now());
    let e = Event::Landing {
        fence,
        by_flight_thread,
        started: to_qpc(q, now, started),
        gpu_done: to_qpc(q, now, gpu_done),
        post_gpu: to_qpc(q, now, post_gpu),
        signal: to_qpc(q, now, signal),
        end: q,
    };
    EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push(e);
}

/// `MANGROVE_CRITPATH=1`: a PresentX (see [`Event::Present`]); its return
/// is now.
pub(crate) fn present(enter: Instant, locked: Option<Instant>, drained: Option<Instant>) {
    let (q, now) = (qpc_ms_now(), Instant::now());
    let e = Event::Present {
        enter: to_qpc(q, now, enter),
        locked: to_qpc(q, now, locked.unwrap_or(enter)),
        drained: to_qpc(q, now, drained.unwrap_or(enter)),
        returned: q,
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
    phases_ns: Option<[u64; PREP_PHASES]>,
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
        phases: phases_ns.map(|p| p.map(|ns| ns as f64 / 1e6)),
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
        Event::Landing { started, .. } => started,
        Event::Present { enter, .. } => enter,
    };
    // The frame starts at its first title submission or flight, as without
    // MANGROVE_CRITPATH: a landing or present that began in the frame before
    // does not move it.
    let base = events
        .iter()
        .filter(|e| matches!(e, Event::Title { .. } | Event::Flight { .. }))
        .map(first)
        .fold(f64::INFINITY, f64::min);
    let base = if base.is_finite() {
        base
    } else {
        events.iter().map(first).fold(f64::INFINITY, f64::min)
    };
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
                lists_since,
            } => {
                let mut t = format!(
                    "T{lists} {:.1}>{:.1}>{:.1}>{:.1}",
                    r(arrived),
                    r(settled),
                    r(locked),
                    r(held)
                );
                if let Some((resets, closes, first_reset, last_close)) = lists_since {
                    t += &format!(
                        " [lists r{resets} c{closes} {:.1}/{:.1}]",
                        r(first_reset),
                        r(last_close)
                    );
                }
                t
            }
            Event::Flight {
                fence,
                segments,
                second_queue,
                asked,
                landed,
                prepared,
                sent,
                phases,
            } => {
                let mut t = format!(
                    "F{fence}{}x{segments} {:.1}>{:.1}>{:.1}>{:.1}",
                    if second_queue { "c" } else { "" },
                    r(asked),
                    r(landed),
                    r(prepared),
                    r(sent)
                );
                if let Some(p) = phases {
                    let parts: Vec<String> = p.iter().map(|v| format!("{v:.1}")).collect();
                    t += &format!(" [prep {}]", parts.join("/"));
                }
                t
            }
            Event::Landing {
                fence,
                by_flight_thread,
                started,
                gpu_done,
                post_gpu,
                signal,
                end,
            } => format!(
                "L{fence}{} {:.1}/{:.1}/{:.1}/{:.1}/{:.1}",
                if by_flight_thread { "f" } else { "p" },
                r(started),
                r(gpu_done),
                r(post_gpu),
                r(signal),
                r(end)
            ),
            Event::Present {
                enter,
                locked,
                drained,
                returned,
            } => format!(
                "P {:.1}/{:.1}/{:.1}/{:.1}",
                r(enter),
                r(locked),
                r(drained),
                r(returned)
            ),
        })
        .collect();
    tracing::info!(
        frame,
        "flight timeline (MANGROVE_FLIGHT_TIMELINE) from QPC {base:.3} ms: title submissions Tlists \
         arrived>settled>locked>held, flights F<fence>[c on the second queue]x<segments> \
         asked>landed>prepared>sent: {}{}",
        parts.join(", "),
        if critpath_on() {
            "; legend (MANGROVE_CRITPATH: [lists r<resets> c<closes> first reset/last close] since the submission \
             before; [prep evicting/heap sync/uploads/list steps/preludes/refreshes/landing early/other] ms; \
             L<fence><f by mangrove-flight, p by another thread> begun/GPU seen done/post-GPU done/signalled/end; \
             P PresentX entered/pump lock taken/drained/returned)"
        } else {
            ""
        }
    );
}
