//! `TARPON_TITLE_WAITS=1` (off by default, counting only): what the title's
//! fence waits waited for, and who wrote the value it waited for, per frame.
//!
//! The title polls fence words (`mwaitx` patched to a wait, `TARPON_PATCH_AMD`)
//! and sleeps in a poll loop (`sleep-to-event`). `tarpon-loader`'s `amd` keeps
//! every such wait with its times ([`WaitEvent`]); [`crate::fence`] notes
//! every write of a title fence's value with its writer ([`Who`]); the
//! landings note their GPU-done and signal times ([`note_landing`]). The
//! frame report ([`log`]) joins them: per poll of the same word for the same
//! target, the first write that reached the target, who made it and when
//! relative to the poll's start, and for a landing the time from its GPU
//! being done to the write.
//!
//! The question it answers: is the one long pause of the title's frame (after
//! its big list submission) a wait for a value one of our landings writes
//! late (the write comes long after the GPU was done, or only once another
//! landing is done), or is the title waiting for something of its own (no
//! fence wait at that time)?
//!
//! Times are QPC milliseconds, as `TARPON_FLIGHT_TIMELINE`'s, so a poll can
//! be laid on the flight timeline.

use std::sync::Mutex;
use std::time::Instant;

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_TITLE_WAITS"))
}

/// One patched wait of a title thread (`tarpon_loader::amd::WaitEvent`).
#[derive(Clone, Copy, Debug)]
pub struct WaitEvent {
    pub tid: u32,
    pub line: u64,
    pub target: u64,
    pub start: Instant,
    pub end: Instant,
    pub woken: bool,
    /// 0: a patched `mwaitx` wait; 1: the poll's sleep.
    pub kind: u8,
}

/// What the loader keeps: the waits' book since the last call (made, nanoseconds
/// in them, ended by a write), its events, and the events past its cap.
pub struct Snapshot {
    pub book: (u64, u64, u64),
    pub events: Vec<WaitEvent>,
    pub dropped: u64,
}

static SOURCE: std::sync::OnceLock<fn() -> Snapshot> = std::sync::OnceLock::new();

/// Sets where the frame report takes the title's waits from (tarpon-hle sets
/// it from `tarpon_loader::amd`).
pub fn set_source(f: fn() -> Snapshot) {
    let _ = SOURCE.set(f);
}

/// Who wrote a title fence's value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    /// A landing of the host flight whose fence value is given: the title's
    /// Signal queued behind it, delivered at its landing.
    Landing(u64),
    /// The submit worker, a Signal ready behind work that ran.
    Worker,
    /// A pump of held work.
    Pump,
    /// The title's own Signal on a queue that held nothing back.
    CpuSignal,
    Other,
}

#[derive(Clone, Copy)]
struct Write {
    at: Instant,
    line: usize,
    value: u64,
    who: Who,
}

#[derive(Clone, Copy)]
struct Landing {
    done: u64,
    gpu_done: Instant,
    signal: Instant,
    end: Instant,
}

const KEEP: usize = 1 << 14;
static WRITES: Mutex<Vec<Write>> = Mutex::new(Vec::new());
static LANDINGS: Mutex<Vec<Landing>> = Mutex::new(Vec::new());

/// A title fence's value at address `line` was written.
pub(crate) fn note_write(line: usize, value: u64, who: Who) {
    let mut w = WRITES.lock().unwrap_or_else(|e| e.into_inner());
    if w.len() < KEEP {
        w.push(Write {
            at: Instant::now(),
            line,
            value,
            who,
        });
    }
}

/// A flight (its fence value `done`) landed: the GPU was done at `gpu_done`,
/// its title signals were delivered at `signal`, and it ends now.
pub(crate) fn note_landing(done: u64, gpu_done: Instant, signal: Instant) {
    let mut l = LANDINGS.lock().unwrap_or_else(|e| e.into_inner());
    if l.len() < KEEP {
        l.push(Landing {
            done,
            gpu_done,
            signal,
            end: Instant::now(),
        });
    }
}

/// The title's test for a fence word: the difference's bit 55 clear.
fn reached(value: u64, target: u64) -> bool {
    value.wrapping_sub(target) & (1 << 55) == 0
}

/// Waits of one thread on one word for one target, a poll: from the first
/// wait's start to the last wait's end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Poll {
    pub tid: u32,
    pub line: u64,
    pub target: u64,
    pub start: Instant,
    pub end: Instant,
    pub waits: u32,
    pub woken: u32,
}

/// Waits of the same thread, word and target that start within this of the
/// last one's end are one poll (the title tests the value between them).
const SAME_POLL: std::time::Duration = std::time::Duration::from_millis(3);

/// The polls of `events` (patched `mwaitx` waits only), longest first.
pub(crate) fn polls(events: &[WaitEvent]) -> Vec<Poll> {
    let mut ev: Vec<&WaitEvent> = events.iter().filter(|e| e.kind == 0).collect();
    ev.sort_by_key(|e| (e.tid, e.line, e.target, e.start));
    let mut out: Vec<Poll> = Vec::new();
    for e in ev {
        if let Some(p) = out.last_mut()
            && p.tid == e.tid
            && p.line == e.line
            && p.target == e.target
            && e.start.saturating_duration_since(p.end) <= SAME_POLL
        {
            p.end = p.end.max(e.end);
            p.waits += 1;
            p.woken += u32::from(e.woken);
            continue;
        }
        out.push(Poll {
            tid: e.tid,
            line: e.line,
            target: e.target,
            start: e.start,
            end: e.end,
            waits: 1,
            woken: u32::from(e.woken),
        });
    }
    out.sort_by_key(|p| std::cmp::Reverse(p.end.saturating_duration_since(p.start)));
    out
}

/// Who wrote what a poll waited for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Cause {
    /// A write of the fence reached the target: who, and the write's time
    /// relative to the poll's start (ms).
    Write { who: Who, at_ms: f64 },
    /// The word is no fence of ours that was written in the window (title
    /// memory, written by a copy-back, or a write outside the window): the
    /// landing that ended nearest the poll's end, and its end relative to the
    /// poll's start (ms).
    Landing { done: u64, end_ms: f64 },
    /// Nothing known.
    Unknown,
}

fn ms_between(a: Instant, b: Instant) -> f64 {
    if b >= a {
        b.duration_since(a).as_secs_f64() * 1e3
    } else {
        -(a.duration_since(b).as_secs_f64() * 1e3)
    }
}

/// What ended `poll`: the first write of its word that reached its target
/// at or before the poll's end (a millisecond of slack), else the landing that
/// ended nearest its end (within 5 ms).
fn cause(poll: &Poll, writes: &[Write], landings: &[Landing]) -> Cause {
    let slack = std::time::Duration::from_millis(1);
    let first = writes
        .iter()
        .filter(|w| w.line as u64 == poll.line && reached(w.value, poll.target))
        .filter(|w| w.at <= poll.end + slack && w.at + std::time::Duration::from_millis(200) >= poll.start)
        .min_by_key(|w| w.at);
    if let Some(w) = first {
        return Cause::Write {
            who: w.who,
            at_ms: ms_between(poll.start, w.at),
        };
    }
    let near = landings
        .iter()
        .map(|l| (l, ms_between(poll.end, l.end).abs()))
        .filter(|&(_, d)| d <= 5.0)
        .min_by(|a, b| a.1.total_cmp(&b.1));
    match near {
        Some((l, _)) => Cause::Landing {
            done: l.done,
            end_ms: ms_between(poll.start, l.end),
        },
        None => Cause::Unknown,
    }
}

#[cfg(not(windows))]
pub(crate) fn log(_frames: f64) -> Option<()> {
    None
}

#[cfg(windows)]
/// The frame report: the book of the patched waits, the longest polls and
/// who wrote their values. `None` while off or without a source.
pub(crate) fn log(frames: f64) -> Option<()> {
    if !on() {
        return None;
    }
    let source = SOURCE.get()?;
    let snap = source();
    let writes = std::mem::take(&mut *WRITES.lock().unwrap_or_else(|e| e.into_inner()));
    let landings = std::mem::take(&mut *LANDINGS.lock().unwrap_or_else(|e| e.into_inner()));
    let (n, ns, woken) = snap.book;
    let sleeps: Vec<&WaitEvent> = snap.events.iter().filter(|e| e.kind == 1).collect();
    let sleep_ms: f64 = sleeps
        .iter()
        .map(|e| e.end.saturating_duration_since(e.start).as_secs_f64() * 1e3)
        .sum();
    let polls = polls(&snap.events);
    let poll_ms = |p: &Poll| p.end.saturating_duration_since(p.start).as_secs_f64() * 1e3;
    tracing::info!(
        "title fence waits per frame (TARPON_TITLE_WAITS=1; patched mwaitx waits from amd::take_waits): {:.1} waits, {:.2} ms, {:.1} ended by a write and {:.1} by their time; poll sleeps {:.1} ({:.2} ms); {:.1} polls ({:.2} ms), {:.1} fence writes noted, {:.1} landings, events dropped past the cap {}",
        n as f64 / frames,
        ns as f64 / 1e6 / frames,
        woken as f64 / frames,
        n.saturating_sub(woken) as f64 / frames,
        sleeps.len() as f64 / frames,
        sleep_ms / frames,
        polls.len() as f64 / frames,
        polls.iter().map(poll_ms).sum::<f64>() / frames,
        writes.len() as f64 / frames,
        landings.len() as f64 / frames,
        snap.dropped,
    );
    // By writer: polls ended by a landing's write, and how late the write came
    // after the GPU was done (summed over the window).
    let (q, now) = (crate::timeline::qpc_ms_now(), Instant::now());
    let mut by = [(0u32, 0.0f64); 5];
    let mut late_ms = 0.0;
    let mut late_n = 0u32;
    for p in &polls {
        let c = cause(p, &writes, &landings);
        let k = match c {
            Cause::Write { who: Who::Landing(_), .. } => 0,
            Cause::Write { who: Who::Worker, .. } => 1,
            Cause::Write { who: Who::Pump, .. } => 2,
            Cause::Write { who: Who::CpuSignal | Who::Other, .. } => 3,
            _ => 4,
        };
        by[k].0 += 1;
        by[k].1 += poll_ms(p);
        if let Cause::Write { who: Who::Landing(done), at_ms } = c
            && let Some(l) = landings.iter().find(|l| l.done == done)
        {
            // The write's time against the GPU being done.
            let at = p.start + std::time::Duration::from_secs_f64(at_ms.max(0.0) / 1e3);
            late_ms += ms_between(l.gpu_done, at);
            late_n += 1;
        }
    }
    tracing::info!(
        "title polls by who wrote the value, polls (ms) per frame: a landing {:.1} ({:.2}), the submit worker {:.1} ({:.2}), a pump {:.1} ({:.2}), a title Signal or other {:.1} ({:.2}), no write seen (title memory or unknown) {:.1} ({:.2}); landing writes came {:.2} ms after the GPU was done on average over {} polls",
        by[0].0 as f64 / frames,
        by[0].1 / frames,
        by[1].0 as f64 / frames,
        by[1].1 / frames,
        by[2].0 as f64 / frames,
        by[2].1 / frames,
        by[3].0 as f64 / frames,
        by[3].1 / frames,
        by[4].0 as f64 / frames,
        by[4].1 / frames,
        if late_n == 0 { 0.0 } else { late_ms / f64::from(late_n) },
        late_n,
    );
    for p in polls.iter().take(8) {
        if poll_ms(p) < 1.0 {
            break;
        }
        let c = cause(p, &writes, &landings);
        let what = match c {
            Cause::Write { who, at_ms } => {
                let extra = match who {
                    Who::Landing(done) => landings
                        .iter()
                        .find(|l| l.done == done)
                        .map(|l| {
                            format!(
                                ", GPU done {:+.2} ms, signals delivered {:+.2} ms, landing ends {:+.2} ms",
                                ms_between(p.start, l.gpu_done),
                                ms_between(p.start, l.signal),
                                ms_between(p.start, l.end)
                            )
                        })
                        .unwrap_or_default(),
                    _ => String::new(),
                };
                format!("value reached by {who:?} at {at_ms:+.2} ms{extra}")
            }
            Cause::Landing { done, end_ms } => {
                format!("no fence write seen: the landing of flight fence {done} ends {end_ms:+.2} ms (title memory word?)")
            }
            Cause::Unknown => "no write and no landing near its end".to_string(),
        };
        tracing::info!(
            "title poll: thread {:#x} word {:#x} target {} from qpc {:.2} ms for {:.2} ms ({} waits, {} ended by a write): {}",
            p.tid,
            p.line,
            p.target,
            crate::timeline::to_qpc(q, now, p.start),
            poll_ms(p),
            p.waits,
            p.woken,
            what
        );
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn ev(tid: u32, line: u64, target: u64, at: Instant, from: u64, to: u64, woken: bool) -> WaitEvent {
        WaitEvent {
            tid,
            line,
            target,
            start: at + Duration::from_millis(from),
            end: at + Duration::from_millis(to),
            woken,
            kind: 0,
        }
    }

    #[test]
    fn waits_of_one_word_and_target_close_together_are_one_poll() {
        let t = Instant::now();
        let events = [
            ev(1, 0x10, 5, t, 0, 1, false),
            ev(1, 0x10, 5, t, 2, 3, false),
            ev(1, 0x10, 5, t, 4, 30, true),
            // Another target, another poll; a long gap, another poll.
            ev(1, 0x10, 6, t, 31, 32, true),
            ev(1, 0x10, 5, t, 100, 101, true),
            // Another thread.
            ev(2, 0x10, 5, t, 0, 2, true),
        ];
        let p = polls(&events);
        assert_eq!(p.len(), 4);
        assert_eq!(p[0].waits, 3);
        assert_eq!(p[0].woken, 1);
        assert_eq!(p[0].end.duration_since(p[0].start), Duration::from_millis(30));
    }

    #[test]
    fn a_polls_value_is_credited_to_the_first_write_that_reached_it() {
        let t = Instant::now();
        let poll = polls(&[ev(1, 0x10, 5, t, 10, 50, true)])[0];
        let w = |at: u64, line: usize, value: u64, who: Who| Write {
            at: t + Duration::from_millis(at),
            line,
            value,
            who,
        };
        let writes = [
            // Another word, a value below the target, then the one that counts, and a later one.
            w(20, 0x20, 9, Who::Pump),
            w(30, 0x10, 4, Who::Worker),
            w(49, 0x10, 5, Who::Landing(7)),
            w(50, 0x10, 6, Who::CpuSignal),
        ];
        match cause(&poll, &writes, &[]) {
            Cause::Write { who, at_ms } => {
                assert_eq!(who, Who::Landing(7));
                assert!((at_ms - 39.0).abs() < 1e-6, "{at_ms}");
            }
            other => panic!("{other:?}"),
        }
        // Title memory: no write of the word, the landing that ended near the poll's end.
        let landing = Landing {
            done: 3,
            gpu_done: t + Duration::from_millis(20),
            signal: t + Duration::from_millis(48),
            end: t + Duration::from_millis(51),
        };
        match cause(&poll, &[], &[landing]) {
            Cause::Landing { done, end_ms } => {
                assert_eq!(done, 3);
                assert!((end_ms - 41.0).abs() < 1e-6);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(cause(&poll, &[], &[]), Cause::Unknown);
    }
}
