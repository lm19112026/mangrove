//! A ledger of every Metal buffer, placement heap, sparse buffer and texture
//! this process makes and lets go, with GPU address range and time, and of
//! every sparse-buffer mapping call. It answers "which allocation held this
//! GPU address, and what happened to it just before the GPU address fault":
//! look the faulting address of the `gpuEvent-wine-*.ips` report up with
//! `scratch/dev-push/fault2-lookup.py`. Lines are `HH:MM:SS.mmm` (UTC, as the
//! run log's) then the event.
//!
//! Two ways to keep it, both off by default:
//! - `TARPON_VA_LEDGER=<path>`: every line written to `<path>-<pid>.log`
//!   as it happens, flushed every 200 ms and at every command buffer error
//!   ([`mark`]). Formatting and file writes on every allocation change the
//!   timing: seven runs with it on 11 Dec did not fault.
//! - `TARPON_FAULT_TRACE=1` or `=<path>`: the events go into a ring in
//!   memory (no formatting, no I/O while the game runs) and are written out
//!   only at the first command buffer error: the ring (the last
//!   [`RING`] events), the `MARK` line and every allocation still live,
//!   to `<path>-<pid>.log`, or with `1` the last [`STDERR_LINES`] events to
//!   standard error (the run log).
//!
//! `TARPON_FAULT_FIX=1` ([`crate::quarantine`]) needs the counts too: the
//! ledger then tracks without logging.

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Events the ring keeps (`TARPON_FAULT_TRACE`).
pub const RING: usize = 32_768;
/// Events written to standard error with `TARPON_FAULT_TRACE=1`.
pub const STDERR_LINES: usize = 3_000;

struct Live {
    kind: &'static str,
    gpu: u64,
    len: u64,
    refs: i64,
}

/// One ring event (`TARPON_FAULT_TRACE`): kept as data, formatted only
/// when written out.
#[derive(Clone, Debug, PartialEq)]
enum Ev {
    New {
        kind: &'static str,
        h: u64,
        gpu: u64,
        len: u64,
    },
    Texture {
        kind: &'static str,
        h: u64,
        id: u64,
        len: u64,
        format: u32,
        width: u32,
        height: u32,
    },
    Free {
        kind: &'static str,
        h: u64,
        gpu: u64,
        len: u64,
    },
    Map {
        h: u64,
        gpu: u64,
        len: u64,
        maps: u32,
        unmaps: u32,
        first_map: (u64, u64),
        first_unmap: (u64, u64),
    },
    Text(String),
}

struct Sink {
    out: Option<std::io::BufWriter<std::fs::File>>,
    flushed: Instant,
    live: HashMap<u64, Live>,
    /// `TARPON_FAULT_TRACE`: the last events, with their time (µs since
    /// [`Sink::start`]).
    ring: Option<VecDeque<(u64, Ev)>>,
    /// Where the ring goes at the first error: a path prefix, or standard
    /// error.
    ring_path: Option<String>,
    marked: bool,
    start: Instant,
    /// Wall time at [`Sink::start`], µs since the epoch (for the stamps).
    start_wall_us: u64,
}

fn wall_us() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_micros() as u64
}

fn var(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|v| !v.is_empty() && v != "0")
}

fn sink() -> Option<&'static Mutex<Sink>> {
    static SINK: OnceLock<Option<Mutex<Sink>>> = OnceLock::new();
    SINK.get_or_init(|| {
        let ledger = var("TARPON_VA_LEDGER");
        let trace = var("TARPON_FAULT_TRACE");
        let fix = crate::quarantine::on();
        if ledger.is_none() && trace.is_none() && !fix {
            return None;
        }
        let out = ledger.and_then(|path| {
            std::fs::File::create(format!("{path}-{}.log", std::process::id()))
                .ok()
                .map(std::io::BufWriter::new)
        });
        if let Some(t) = &trace {
            eprintln!(
                "tarpon-metal: TARPON_FAULT_TRACE: allocations and frees kept in a ring of {RING} events, written {} at the first command buffer error",
                if t == "1" {
                    "to standard error".to_string()
                } else {
                    format!("to {t}-{}.log", std::process::id())
                }
            );
        }
        Some(Mutex::new(Sink {
            out,
            flushed: Instant::now(),
            live: HashMap::new(),
            ring: trace.as_ref().map(|_| VecDeque::with_capacity(RING)),
            ring_path: trace.filter(|t| t != "1"),
            marked: false,
            start: Instant::now(),
            start_wall_us: wall_us(),
        }))
    })
    .as_ref()
}

/// Whether the ledger tracks allocations (any of its switches, or
/// `TARPON_FAULT_FIX=1`).
pub fn enabled() -> bool {
    sink().is_some()
}

/// Whether `TARPON_FAULT_TRACE` is on (command buffers then report their
/// encoders' execution status).
pub fn tracing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| var("TARPON_FAULT_TRACE").is_some())
}

/// `HH:MM:SS.mmm` (UTC) of `wall` µs since the epoch.
fn stamp_of(wall: u64) -> String {
    let s = wall / 1_000_000 % 86_400;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        s / 3600,
        s / 60 % 60,
        s % 60,
        wall / 1000 % 1000
    )
}

fn text(e: &Ev) -> String {
    match e {
        Ev::New { kind, h, gpu, len } => {
            format!(
                "new {kind} h={h:#x} va={gpu:#x}..{:#x} len={len:#x}",
                gpu + len
            )
        }
        Ev::Texture {
            kind,
            h,
            id,
            len,
            format,
            width,
            height,
        } => {
            format!("new {kind} h={h:#x} id={id:#x} {width}x{height} fmt={format} ~{len:#x} bytes")
        }
        Ev::Free { kind, h, gpu, len } => {
            if *gpu == 0 {
                format!("free {kind} h={h:#x} ~{len:#x} bytes")
            } else {
                format!(
                    "free {kind} h={h:#x} va={gpu:#x}..{:#x} len={len:#x}",
                    gpu + len
                )
            }
        }
        Ev::Map {
            h,
            gpu,
            len,
            maps,
            unmaps,
            first_map,
            first_unmap,
        } => format!(
            "map sparse h={h:#x} va={gpu:#x}..{:#x} map_runs={maps} [{}+{}] unmap_runs={unmaps} [{}+{}] (pages of 64 KiB)",
            gpu + len,
            first_map.0,
            first_map.1,
            first_unmap.0,
            first_unmap.1
        ),
        Ev::Text(t) => t.clone(),
    }
}

fn line(s: &mut Sink, e: Ev) {
    if let Some(ring) = &mut s.ring {
        if ring.len() == RING {
            ring.pop_front();
        }
        ring.push_back((s.start.elapsed().as_micros() as u64, e.clone()));
    }
    if let Some(out) = &mut s.out {
        let _ = writeln!(out, "{} {}", stamp_of(wall_us()), text(&e));
        if s.flushed.elapsed().as_millis() > 200 {
            let _ = out.flush();
            s.flushed = Instant::now();
        }
    }
}

fn logging(s: &Sink) -> bool {
    s.out.is_some() || s.ring.is_some()
}

/// A Metal object `handle` of `kind` came to be, at GPU address `gpu`.
pub fn created(kind: &'static str, handle: u64, gpu: u64, len: u64) {
    let Some(sink) = sink() else { return };
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    s.live.insert(
        handle,
        Live {
            kind,
            gpu,
            len,
            refs: 1,
        },
    );
    if logging(&s) {
        line(
            &mut s,
            Ev::New {
                kind,
                h: handle,
                gpu,
                len,
            },
        );
    }
}

/// A texture (no GPU address): `id` is its gpu resource id, `len` an estimate.
pub fn created_texture(
    kind: &'static str,
    handle: u64,
    id: u64,
    len: u64,
    format: u32,
    width: u32,
    height: u32,
) {
    let Some(sink) = sink() else { return };
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    s.live.insert(
        handle,
        Live {
            kind,
            gpu: 0,
            len,
            refs: 1,
        },
    );
    if logging(&s) {
        line(
            &mut s,
            Ev::Texture {
                kind,
                h: handle,
                id,
                len,
                format,
                width,
                height,
            },
        );
    }
}

/// `handle` was retained (a count of ours only).
pub fn retained(handle: u64) {
    let Some(sink) = sink() else { return };
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(l) = s.live.get_mut(&handle) {
        l.refs += 1;
    }
}

/// `handle` was released once: when our count reaches zero, the object is
/// logged as gone (Metal's own holds may keep it a little longer), and its
/// length is returned (what [`crate::quarantine`] holds back).
pub fn released(handle: u64) -> Option<u64> {
    let sink = sink()?;
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    let l = s.live.get_mut(&handle)?;
    l.refs -= 1;
    if l.refs > 0 {
        return None;
    }
    let (kind, gpu, len) = (l.kind, l.gpu, l.len);
    s.live.remove(&handle);
    if logging(&s) {
        line(
            &mut s,
            Ev::Free {
                kind,
                h: handle,
                gpu,
                len,
            },
        );
    }
    Some(len)
}

/// A free text event (a mapping call, a fault).
pub fn event(args: std::fmt::Arguments) {
    let Some(sink) = sink() else { return };
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    if logging(&s) {
        line(&mut s, Ev::Text(args.to_string()));
    }
}

/// A sparse-buffer mapping call on `buffer`: its address range and the page
/// ranges it unmaps and maps.
pub fn mapping(buffer: u64, ops: &[(u64, u64, u64)], unmaps: &[(u64, u64)]) {
    let Some(sink) = sink() else { return };
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    if !logging(&s) {
        return;
    }
    let (gpu, len) = s.live.get(&buffer).map_or((0, 0), |l| (l.gpu, l.len));
    let first_map = ops.first().map_or((0, 0), |&(p, _, n)| (p, n));
    let first_unmap = unmaps.first().copied().unwrap_or((0, 0));
    line(
        &mut s,
        Ev::Map {
            h: buffer,
            gpu,
            len,
            maps: ops.len() as u32,
            unmaps: unmaps.len() as u32,
            first_map,
            first_unmap,
        },
    );
}

/// Whether sparse mappings are worth reporting ([`mapping`]).
pub fn mapping_wanted() -> bool {
    sink().is_some_and(|s| logging(&s.lock().unwrap_or_else(|e| e.into_inner())))
}

/// The ring's lines and the live allocations, as written at the first error.
fn dump_lines(s: &Sink, what: &str, now_us: u64, limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let Some(ring) = &s.ring else { return out };
    let skip = ring.len().saturating_sub(limit);
    for (at, e) in ring.iter().skip(skip) {
        out.push(format!("{} {}", stamp_of(s.start_wall_us + at), text(e)));
    }
    out.push(format!(
        "{} MARK {what}",
        stamp_of(s.start_wall_us + now_us)
    ));
    out
}

fn live_lines(s: &Sink, stamp: &str) -> Vec<String> {
    let mut live: Vec<(&u64, &Live)> = s.live.iter().collect();
    live.sort_by_key(|(h, l)| (l.gpu, **h));
    live.into_iter()
        .map(|(h, l)| {
            if l.gpu == 0 {
                format!(
                    "{stamp} live {} h={h:#x} ~{:#x} bytes refs={}",
                    l.kind, l.len, l.refs
                )
            } else {
                format!(
                    "{stamp} live {} h={h:#x} va={:#x}..{:#x} len={:#x} refs={}",
                    l.kind,
                    l.gpu,
                    l.gpu + l.len,
                    l.len,
                    l.refs
                )
            }
        })
        .collect()
}

/// Flushes the file and notes `what` (a command buffer error). With
/// `TARPON_FAULT_TRACE`, the first one writes the ring out.
pub fn mark(what: &str) {
    let Some(sink) = sink() else { return };
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(out) = &mut s.out {
        let _ = writeln!(out, "{} MARK {what}", stamp_of(wall_us()));
        let _ = out.flush();
    }
    if s.ring.is_none() || s.marked {
        return;
    }
    s.marked = true;
    let now = s.start.elapsed().as_micros() as u64;
    let held = crate::quarantine::held();
    match s.ring_path.clone() {
        Some(path) => {
            let file = format!("{path}-{}.log", std::process::id());
            let stamp = stamp_of(s.start_wall_us + now);
            let mut lines = dump_lines(&s, what, now, RING);
            lines.extend(live_lines(&s, &stamp));
            let written = std::fs::File::create(&file).and_then(|f| {
                let mut w = std::io::BufWriter::new(f);
                for l in &lines {
                    writeln!(w, "{l}")?;
                }
                w.flush()
            });
            eprintln!(
                "tarpon-metal: FAULT_TRACE: {} events, {} live allocations{} written to {file}{}",
                s.ring.as_ref().map_or(0, VecDeque::len),
                s.live.len(),
                held.map_or(String::new(), |(n, b)| format!(
                    ", {n} held back by TARPON_FAULT_FIX ({} MB)",
                    b >> 20
                )),
                written
                    .err()
                    .map_or(String::new(), |e| format!(" (failed: {e})"))
            );
        }
        None => {
            let lines = dump_lines(&s, what, now, STDERR_LINES);
            let mut e = std::io::stderr().lock();
            let _ = writeln!(
                e,
                "tarpon-metal: FAULT_TRACE begin ({} of {} events, {} live allocations)",
                lines.len() - 1,
                s.ring.as_ref().map_or(0, VecDeque::len),
                s.live.len()
            );
            for l in &lines {
                let _ = writeln!(e, "FAULT_TRACE {l}");
            }
            let _ = writeln!(e, "tarpon-metal: FAULT_TRACE end");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_without_the_variables() {
        assert!(!super::enabled());
        assert!(!super::tracing());
    }

    fn ring_sink() -> Sink {
        Sink {
            out: None,
            flushed: Instant::now(),
            live: HashMap::new(),
            ring: Some(VecDeque::new()),
            ring_path: None,
            marked: false,
            start: Instant::now(),
            start_wall_us: 3_600_000_000 + 1_500,
        }
    }

    #[test]
    fn ring_lines_read_as_the_ledger_file() {
        let mut s = ring_sink();
        line(
            &mut s,
            Ev::New {
                kind: "sparse",
                h: 0x10,
                gpu: 0x1000,
                len: 0x100,
            },
        );
        line(
            &mut s,
            Ev::Free {
                kind: "sparse",
                h: 0x10,
                gpu: 0x1000,
                len: 0x100,
            },
        );
        let lines = dump_lines(&s, "an error", 0, 10);
        assert_eq!(lines.len(), 3);
        // The stamp is the wall time of the event, the rest the file's text.
        assert!(
            lines[0].starts_with("01:00:00.001 new sparse h=0x10 va=0x1000..0x1100"),
            "{}",
            lines[0]
        );
        assert!(lines[1].contains(" free sparse h=0x10 va=0x1000..0x1100 len=0x100"));
        assert!(lines[2].contains(" MARK an error"));
    }

    #[test]
    fn ring_keeps_the_last_events() {
        let mut s = ring_sink();
        for i in 0..(RING as u64 + 5) {
            line(
                &mut s,
                Ev::New {
                    kind: "buffer",
                    h: i,
                    gpu: i,
                    len: 1,
                },
            );
        }
        let ring = s.ring.as_ref().unwrap();
        assert_eq!(ring.len(), RING);
        assert_eq!(
            ring.front().unwrap().1,
            Ev::New {
                kind: "buffer",
                h: 5,
                gpu: 5,
                len: 1
            }
        );
        // Standard error takes only the newest.
        let lines = dump_lines(&s, "x", 0, 2);
        assert_eq!(lines.len(), 3);
        assert!(lines[1].contains(&format!("h={:#x}", RING as u64 + 4)));
    }

    #[test]
    fn live_lines_sorted_by_address() {
        let mut s = ring_sink();
        s.live.insert(
            2,
            Live {
                kind: "buffer",
                gpu: 0x2000,
                len: 0x10,
                refs: 1,
            },
        );
        s.live.insert(
            1,
            Live {
                kind: "sparse",
                gpu: 0x1000,
                len: 0x10,
                refs: 2,
            },
        );
        let l = live_lines(&s, "t");
        assert_eq!(
            l[0],
            "t live sparse h=0x1 va=0x1000..0x1010 len=0x10 refs=2"
        );
        assert_eq!(
            l[1],
            "t live buffer h=0x2 va=0x2000..0x2010 len=0x10 refs=1"
        );
    }
}
