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
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Events the ring keeps (`TARPON_FAULT_TRACE`).
pub const RING: usize = 32_768;
/// Events written to standard error with `TARPON_FAULT_TRACE=1`.
pub const STDERR_LINES: usize = 3_000;

#[derive(Clone)]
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

/// A set of page numbers as sorted, disjoint, non-adjacent runs
/// (start -> end, end exclusive).
#[derive(Default, Debug, Clone, PartialEq)]
pub(crate) struct Pages(std::collections::BTreeMap<u64, u64>);

impl Pages {
    /// Adds `[start, start + count)`.
    pub(crate) fn insert(&mut self, start: u64, count: u64) {
        if count == 0 {
            return;
        }
        let mut lo = start;
        let mut hi = start.saturating_add(count);
        // A run that begins at or before `lo` and reaches it: merge.
        if let Some((&s, &e)) = self.0.range(..=lo).next_back()
            && e >= lo
        {
            lo = s;
            hi = hi.max(e);
        }
        // Runs that begin inside or right behind the new one: merge.
        let behind: Vec<(u64, u64)> = self.0.range(lo..=hi).map(|(&s, &e)| (s, e)).collect();
        for (s, e) in behind {
            self.0.remove(&s);
            hi = hi.max(e);
        }
        self.0.insert(lo, hi);
    }

    /// Takes `[start, start + count)` out.
    pub(crate) fn remove(&mut self, start: u64, count: u64) {
        if count == 0 {
            return;
        }
        let lo = start;
        let hi = start.saturating_add(count);
        let touched: Vec<(u64, u64)> = self
            .0
            .range(..hi)
            .rev()
            .take_while(|&(_, &e)| e > lo)
            .map(|(&s, &e)| (s, e))
            .collect();
        for (s, e) in touched {
            self.0.remove(&s);
            if s < lo {
                self.0.insert(s, lo);
            }
            if e > hi {
                self.0.insert(hi, e);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn contains(&self, page: u64) -> bool {
        self.0
            .range(..=page)
            .next_back()
            .is_some_and(|(_, &e)| page < e)
    }

    pub(crate) fn runs(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn pages(&self) -> u64 {
        self.0.iter().map(|(s, e)| e - s).sum()
    }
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

/// Shards of the live-allocation table: a creation, a retain or a release
/// of two different objects takes two different locks, so the ledger does
/// not make the allocating threads wait for each other (a ledger behind one
/// lock hid the load-time fault it was made to catch: every traced run was
/// clean, six of seven untraced ones faulted).
const SHARDS: usize = 64;

#[derive(Default)]
struct Shard {
    live: HashMap<u64, Live>,
    /// The pages (of 64 KiB, as the mapping calls count them) each sparse
    /// buffer shows a heap tile on now, kept while the ledger is logging
    /// ([`mapping`]) and written out at the first error: a faulting address
    /// is then told to lie in a mapped page, or in one that never was or
    /// no longer is.
    mapped: HashMap<u64, Pages>,
}

type Ring = Arc<Mutex<VecDeque<(u64, Ev)>>>;

struct Ledger {
    shards: Vec<Mutex<Shard>>,
    /// `TARPON_VA_LEDGER`: every line to a file (one lock, only for it).
    out: Mutex<Option<(std::io::BufWriter<std::fs::File>, Instant)>>,
    has_out: bool,
    /// `TARPON_FAULT_TRACE`: the events of each thread in a ring of its own
    /// (a push under the thread's own lock, nothing shared), merged by time
    /// when the first error writes them out.
    tracing: bool,
    rings: Mutex<Vec<Ring>>,
    /// Where the rings go at the first error: a path prefix, or standard
    /// error.
    ring_path: Option<String>,
    marked: AtomicBool,
    start: Instant,
    /// Wall time at [`Ledger::start`], µs since the epoch (for the stamps).
    start_wall_us: u64,
}

thread_local! {
    static MY_RING: RefCell<Option<Ring>> = const { RefCell::new(None) };
}

fn shard_of(handle: u64) -> usize {
    ((handle >> 4) ^ (handle >> 12)) as usize % SHARDS
}

impl Ledger {
    fn shard(&self, handle: u64) -> std::sync::MutexGuard<'_, Shard> {
        self.shards[shard_of(handle)]
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn logging(&self) -> bool {
        self.has_out || self.tracing
    }

    fn now_us(&self) -> u64 {
        self.start.elapsed().as_micros() as u64
    }

    /// Notes an event: in this thread's ring, and in the file.
    fn emit(&self, e: Ev) {
        let at = self.now_us();
        if self.has_out {
            let mut o = self.out.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((w, flushed)) = o.as_mut() {
                let _ = writeln!(w, "{} {}", stamp_of(wall_us()), text(&e));
                if flushed.elapsed().as_millis() > 200 {
                    let _ = w.flush();
                    *flushed = Instant::now();
                }
            }
        }
        if self.tracing {
            MY_RING.with(|r| {
                let mut r = r.borrow_mut();
                let ring = r.get_or_insert_with(|| {
                    let ring: Ring = Arc::new(Mutex::new(VecDeque::with_capacity(RING)));
                    self.rings
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(ring.clone());
                    ring
                });
                let mut ring = ring.lock().unwrap_or_else(|e| e.into_inner());
                if ring.len() == RING {
                    ring.pop_front();
                }
                ring.push_back((at, e));
            });
        }
    }

    /// Every thread's events, by time.
    fn events(&self) -> Vec<(u64, Ev)> {
        let rings = self.rings.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut all: Vec<(u64, Ev)> = Vec::new();
        for r in rings {
            all.extend(r.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned());
        }
        all.sort_by_key(|(at, _)| *at);
        all
    }

    fn live_all(&self) -> Vec<(u64, Live)> {
        let mut v = Vec::new();
        for s in &self.shards {
            let s = s.lock().unwrap_or_else(|e| e.into_inner());
            v.extend(s.live.iter().map(|(h, l)| (*h, l.clone())));
        }
        v
    }

    fn mapped_all(&self) -> Vec<(u64, Pages)> {
        let mut v = Vec::new();
        for s in &self.shards {
            let s = s.lock().unwrap_or_else(|e| e.into_inner());
            v.extend(s.mapped.iter().map(|(h, p)| (*h, p.clone())));
        }
        v
    }
}

impl Ledger {
    fn new(out: Option<std::io::BufWriter<std::fs::File>>, trace: Option<String>) -> Ledger {
        Ledger {
            shards: (0..SHARDS).map(|_| Mutex::new(Shard::default())).collect(),
            has_out: out.is_some(),
            out: Mutex::new(out.map(|w| (w, Instant::now()))),
            tracing: trace.is_some(),
            rings: Mutex::new(Vec::new()),
            ring_path: trace.filter(|t| t != "1"),
            marked: AtomicBool::new(false),
            start: Instant::now(),
            start_wall_us: wall_us(),
        }
    }

    fn created(&self, kind: &'static str, handle: u64, gpu: u64, len: u64) {
        self.shard(handle).live.insert(
            handle,
            Live {
                kind,
                gpu,
                len,
                refs: 1,
            },
        );
        if self.logging() {
            self.emit(Ev::New {
                kind,
                h: handle,
                gpu,
                len,
            });
        }
    }

    fn retained(&self, handle: u64) {
        if let Some(live) = self.shard(handle).live.get_mut(&handle) {
            live.refs += 1;
        }
    }

    fn released(&self, handle: u64) -> Option<u64> {
        let (kind, gpu, len) = {
            let mut s = self.shard(handle);
            let live = s.live.get_mut(&handle)?;
            live.refs -= 1;
            if live.refs > 0 {
                return None;
            }
            let gone = (live.kind, live.gpu, live.len);
            s.live.remove(&handle);
            s.mapped.remove(&handle);
            gone
        };
        if self.logging() {
            self.emit(Ev::Free {
                kind,
                h: handle,
                gpu,
                len,
            });
        }
        Some(len)
    }
}

fn ledger() -> Option<&'static Ledger> {
    static LEDGER: OnceLock<Option<Ledger>> = OnceLock::new();
    LEDGER
        .get_or_init(|| {
            let file = var("TARPON_VA_LEDGER");
            let trace = var("TARPON_FAULT_TRACE");
            let fix = crate::quarantine::on();
            if file.is_none() && trace.is_none() && !fix {
                return None;
            }
            let out = file.and_then(|path| {
                std::fs::File::create(format!("{path}-{}.log", std::process::id()))
                    .ok()
                    .map(std::io::BufWriter::new)
            });
            if let Some(t) = &trace {
                eprintln!(
                    "tarpon-metal: TARPON_FAULT_TRACE: allocations and frees kept in a ring of {RING} events per thread, written {} at the first command buffer error",
                    if t == "1" {
                        "to standard error".to_string()
                    } else {
                        format!("to {t}-{}.log", std::process::id())
                    }
                );
            }
            Some(Ledger::new(out, trace))
        })
        .as_ref()
}

/// Whether the ledger tracks allocations (any of its switches, or
/// `TARPON_FAULT_FIX=1`).
pub fn enabled() -> bool {
    ledger().is_some()
}

/// Whether `TARPON_FAULT_TRACE` is on.
pub fn tracing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| var("TARPON_FAULT_TRACE").is_some())
}

/// Whether command buffers report their encoders' execution status and
/// encoders are labelled for the trace: `TARPON_FAULT_TRACE` on, unless
/// `TARPON_FAULT_TRACE_ENCODERS=0` keeps the allocation rings alone (the
/// status changes how Metal tracks encoders, and every run with it, with
/// the ledger or with GPU_DEBUG, was clean while the same runs without it
/// faulted).
pub fn encoder_status() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        tracing() && std::env::var("TARPON_FAULT_TRACE_ENCODERS").map_or(true, |v| v != "0")
    })
}

/// A Metal object `handle` of `kind` came to be, at GPU address `gpu`.
pub fn created(kind: &'static str, handle: u64, gpu: u64, len: u64) {
    if let Some(l) = ledger() {
        l.created(kind, handle, gpu, len);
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
    let Some(l) = ledger() else { return };
    l.shard(handle).live.insert(
        handle,
        Live {
            kind,
            gpu: 0,
            len,
            refs: 1,
        },
    );
    if l.logging() {
        l.emit(Ev::Texture {
            kind,
            h: handle,
            id,
            len,
            format,
            width,
            height,
        });
    }
}

/// `handle` was retained (a count of ours only).
pub fn retained(handle: u64) {
    if let Some(l) = ledger() {
        l.retained(handle);
    }
}

/// `handle` was released once: when our count reaches zero, the object is
/// logged as gone (Metal's own holds may keep it a little longer), and its
/// length is returned (what [`crate::quarantine`] holds back).
pub fn released(handle: u64) -> Option<u64> {
    ledger()?.released(handle)
}

/// A free text event (a mapping call, a fault).
pub fn event(args: std::fmt::Arguments) {
    let Some(l) = ledger() else { return };
    if l.logging() {
        l.emit(Ev::Text(args.to_string()));
    }
}

/// A sparse-buffer mapping call on `buffer`: its address range and the page
/// ranges it unmaps and maps.
pub fn mapping(buffer: u64, ops: &[(u64, u64, u64)], unmaps: &[(u64, u64)]) {
    let Some(l) = ledger() else { return };
    if !l.logging() {
        return;
    }
    let (gpu, len) = {
        let mut s = l.shard(buffer);
        let (gpu, len) = s.live.get(&buffer).map_or((0, 0), |l| (l.gpu, l.len));
        // Unmaps first, then the maps in order, as the call applies them.
        let pages = s.mapped.entry(buffer).or_default();
        for &(page, count) in unmaps {
            pages.remove(page, count);
        }
        for &(page, _, count) in ops {
            pages.insert(page, count);
        }
        (gpu, len)
    };
    let first_map = ops.first().map_or((0, 0), |&(p, _, n)| (p, n));
    let first_unmap = unmaps.first().copied().unwrap_or((0, 0));
    l.emit(Ev::Map {
        h: buffer,
        gpu,
        len,
        maps: ops.len() as u32,
        unmaps: unmaps.len() as u32,
        first_map,
        first_unmap,
    });
}

/// Whether sparse mappings are worth reporting ([`mapping`]).
pub fn mapping_wanted() -> bool {
    ledger().is_some_and(Ledger::logging)
}

/// The ring's lines (the newest `limit` of `events`) and the MARK line.
fn dump_lines(
    events: &[(u64, Ev)],
    start_wall_us: u64,
    what: &str,
    now_us: u64,
    limit: usize,
) -> Vec<String> {
    let skip = events.len().saturating_sub(limit);
    let mut out: Vec<String> = events
        .iter()
        .skip(skip)
        .map(|(at, e)| format!("{} {}", stamp_of(start_wall_us + at), text(e)))
        .collect();
    out.push(format!("{} MARK {what}", stamp_of(start_wall_us + now_us)));
    out
}

fn live_lines(live: &[(u64, Live)], stamp: &str) -> Vec<String> {
    let mut live: Vec<&(u64, Live)> = live.iter().collect();
    live.sort_by_key(|(h, l)| (l.gpu, *h));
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

/// What each live sparse buffer showed mapped at the first error, as
/// `mapped sparse h=.. va=..: P pages in R runs [first+count ...]` (the
/// first [`MAPPED_RUNS`] runs; a buffer past them is lookup-able only by
/// its count, so the cap is high).
fn mapped_lines(live: &[(u64, Live)], mapped: &[(u64, Pages)], stamp: &str) -> Vec<String> {
    let info: HashMap<u64, &Live> = live.iter().map(|(h, l)| (*h, l)).collect();
    let mut bufs: Vec<&(u64, Pages)> = mapped.iter().collect();
    bufs.sort_by_key(|(h, _)| (info.get(h).map_or(0, |l| l.gpu), *h));
    bufs.into_iter()
        .filter_map(|(h, pages)| {
            let l = info.get(h)?;
            let runs: Vec<String> = pages
                .0
                .iter()
                .take(MAPPED_RUNS)
                .map(|(a, e)| format!("{a}+{}", e - a))
                .collect();
            Some(format!(
                "{stamp} mapped {} h={h:#x} va={:#x}..{:#x}: {} pages in {} runs [{}{}]",
                l.kind,
                l.gpu,
                l.gpu + l.len,
                pages.pages(),
                pages.runs(),
                runs.join(" "),
                if pages.runs() > MAPPED_RUNS { " ..." } else { "" }
            ))
        })
        .collect()
}

/// Runs of a sparse buffer's mapped pages written out.
pub const MAPPED_RUNS: usize = 8192;

/// Flushes the file and notes `what` (a command buffer error). With
/// `TARPON_FAULT_TRACE`, the first one writes the rings out.
pub fn mark(what: &str) {
    let Some(l) = ledger() else { return };
    {
        let mut o = l.out.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((w, _)) = o.as_mut() {
            let _ = writeln!(w, "{} MARK {what}", stamp_of(wall_us()));
            let _ = w.flush();
        }
    }
    if !l.tracing || l.marked.swap(true, Ordering::AcqRel) {
        return;
    }
    let now = l.now_us();
    let held = crate::quarantine::held();
    let events = l.events();
    let live = l.live_all();
    let mapped = l.mapped_all();
    let stamp = stamp_of(l.start_wall_us + now);
    match l.ring_path.clone() {
        Some(path) => {
            let file = format!("{path}-{}.log", std::process::id());
            let mut lines = dump_lines(&events, l.start_wall_us, what, now, RING);
            lines.extend(live_lines(&live, &stamp));
            lines.extend(mapped_lines(&live, &mapped, &stamp));
            let written = std::fs::File::create(&file).and_then(|f| {
                let mut w = std::io::BufWriter::new(f);
                for line in &lines {
                    writeln!(w, "{line}")?;
                }
                w.flush()
            });
            eprintln!(
                "tarpon-metal: FAULT_TRACE: {} events, {} live allocations{} written to {file}{}",
                events.len().min(RING),
                live.len(),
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
            let lines = dump_lines(&events, l.start_wall_us, what, now, STDERR_LINES);
            let mut e = std::io::stderr().lock();
            let _ = writeln!(
                e,
                "tarpon-metal: FAULT_TRACE begin ({} of {} events, {} live allocations)",
                lines.len() - 1,
                events.len(),
                live.len()
            );
            for line in &lines {
                let _ = writeln!(e, "FAULT_TRACE {line}");
            }
            for line in mapped_lines(&live, &mapped, &stamp) {
                let _ = writeln!(e, "FAULT_TRACE {line}");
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

    fn traced() -> Ledger {
        let mut l = Ledger::new(None, Some("1".into()));
        l.start_wall_us = 3_600_000_000 + 1_500;
        l
    }

    #[test]
    fn ring_lines_read_as_the_ledger_file() {
        let l = traced();
        l.created("sparse", 0x10, 0x1000, 0x100);
        l.released(0x10);
        let ev = l.events();
        let lines = dump_lines(&ev, l.start_wall_us, "an error", 0, 10);
        assert_eq!(lines.len(), 3);
        assert!(
            lines[0].starts_with("01:00:00.001 new sparse h=0x10 va=0x1000..0x1100")
                || lines[0].starts_with("01:00:00.002 new sparse h=0x10 va=0x1000..0x1100"),
            "{}",
            lines[0]
        );
        assert!(lines[1].contains(" free sparse h=0x10 va=0x1000..0x1100 len=0x100"));
        assert!(lines[2].contains(" MARK an error"));
    }

    #[test]
    fn a_thread_keeps_the_last_events() {
        let l = traced();
        for i in 0..(RING as u64 + 5) {
            l.created("buffer", i, i, 1);
        }
        let ev = l.events();
        assert_eq!(ev.len(), RING);
        assert_eq!(
            ev.first().unwrap().1,
            Ev::New {
                kind: "buffer",
                h: 5,
                gpu: 5,
                len: 1
            }
        );
        // Standard error takes only the newest.
        let lines = dump_lines(&ev, l.start_wall_us, "x", 0, 2);
        assert_eq!(lines.len(), 3);
        assert!(lines[1].contains(&format!("h={:#x}", RING as u64 + 4)));
    }

    #[test]
    fn counts_of_retains_decide_when_an_object_is_gone() {
        let l = traced();
        l.created("buffer", 0x20, 0x2000, 0x10);
        l.retained(0x20);
        assert_eq!(l.released(0x20), None);
        assert_eq!(l.released(0x20), Some(0x10));
        // Unknown, or already gone: nothing.
        assert_eq!(l.released(0x20), None);
        assert_eq!(l.released(0x99), None);
        assert!(l.live_all().is_empty());
    }

    #[test]
    fn threads_allocating_together_lose_nothing_and_share_no_lock() {
        // Eight threads make and let go of 4000 objects each, handles
        // interleaved over the shards, as the title's threads do in a load.
        let l = std::sync::Arc::new(traced());
        let threads: Vec<_> = (0..8u64)
            .map(|t| {
                let l = l.clone();
                std::thread::spawn(move || {
                    for i in 0..4000u64 {
                        let h = 0x1_0000 + (t * 4000 + i) * 0x40;
                        l.created("buffer", h, h * 4, 0x10000);
                        l.retained(h);
                        assert_eq!(l.released(h), None);
                        if i % 2 == 0 {
                            assert_eq!(l.released(h), Some(0x10000));
                        }
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        // Half stay live, each with one reference.
        let live = l.live_all();
        assert_eq!(live.len(), 8 * 2000);
        assert!(live.iter().all(|(_, x)| x.refs == 1));
        // Every thread's ring holds its own events; merged they are by time.
        let ev = l.events();
        assert_eq!(l.rings.lock().unwrap().len(), 8);
        assert!(ev.windows(2).all(|w| w[0].0 <= w[1].0));
        let news = ev.iter().filter(|(_, e)| matches!(e, Ev::New { .. })).count();
        let frees = ev.iter().filter(|(_, e)| matches!(e, Ev::Free { .. })).count();
        // A ring keeps 32768 per thread: 4000 + 2000 each fits whole.
        assert_eq!((news, frees), (8 * 4000, 8 * 2000));
    }

    fn runs(p: &Pages) -> Vec<(u64, u64)> {
        p.0.iter().map(|(&s, &e)| (s, e)).collect()
    }

    #[test]
    fn pages_merge_runs_that_touch_or_overlap() {
        let mut p = Pages::default();
        p.insert(10, 5);
        p.insert(20, 5);
        assert_eq!(runs(&p), [(10, 15), (20, 25)]);
        p.insert(15, 2);
        p.insert(22, 1);
        assert_eq!(runs(&p), [(10, 17), (20, 25)]);
        p.insert(16, 5);
        assert_eq!(runs(&p), [(10, 25)]);
        assert_eq!(p.pages(), 15);
        p.insert(5, 5);
        assert_eq!(runs(&p), [(5, 25)]);
        p.insert(7, 0);
        assert_eq!(runs(&p), [(5, 25)]);
    }

    #[test]
    fn pages_remove_cuts_runs() {
        let mut p = Pages::default();
        p.insert(0, 100);
        p.remove(10, 10);
        assert_eq!(runs(&p), [(0, 10), (20, 100)]);
        p.remove(5, 20);
        assert_eq!(runs(&p), [(0, 5), (25, 100)]);
        p.insert(30, 0);
        p.remove(0, 1000);
        assert!(runs(&p).is_empty());
        assert!(!p.contains(0));
        p.insert(50, 10);
        p.remove(0, 50);
        p.remove(60, 5);
        assert_eq!(runs(&p), [(50, 60)]);
    }

    #[test]
    fn pages_contains_is_by_run() {
        let mut p = Pages::default();
        p.insert(8, 4);
        assert!(!p.contains(7));
        assert!(p.contains(8));
        assert!(p.contains(11));
        assert!(!p.contains(12));
    }

    #[test]
    fn mapped_lines_name_the_pages_each_sparse_buffer_shows() {
        let live = vec![(
            1u64,
            Live {
                kind: "sparse",
                gpu: 0x10_0000_0000,
                len: 0x8000_0000,
                refs: 1,
            },
        )];
        let mut p = Pages::default();
        p.insert(0, 16);
        p.insert(100, 4);
        // A buffer already let go shows nothing.
        let mapped = vec![(1u64, p), (2u64, Pages::default())];
        let l = mapped_lines(&live, &mapped, "t");
        assert_eq!(l.len(), 1);
        assert_eq!(
            l[0],
            "t mapped sparse h=0x1 va=0x1000000000..0x1080000000: 20 pages in 2 runs [0+16 100+4]"
        );
    }

    #[test]
    fn live_lines_sorted_by_address() {
        let live = vec![
            (
                2u64,
                Live {
                    kind: "buffer",
                    gpu: 0x2000,
                    len: 0x10,
                    refs: 1,
                },
            ),
            (
                1u64,
                Live {
                    kind: "sparse",
                    gpu: 0x1000,
                    len: 0x10,
                    refs: 2,
                },
            ),
        ];
        let l = live_lines(&live, "t");
        assert_eq!(l[0], "t live sparse h=0x1 va=0x1000..0x1010 len=0x10 refs=2");
        assert_eq!(l[1], "t live buffer h=0x2 va=0x2000..0x2010 len=0x10 refs=1");
    }
}
