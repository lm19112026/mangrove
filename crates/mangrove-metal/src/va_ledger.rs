//! `MANGROVE_VA_LEDGER=<path>` (off by default): a log of every Metal buffer,
//! placement heap and sparse buffer this process makes and lets go, with GPU
//! address range and time, and of every sparse-buffer mapping call. It
//! answers "which allocation held this GPU address, and what happened to it
//! just before the GPU address fault": look the faulting address of the
//! `gpuEvent-wine-*.ips` report up with `scratch/dev-push/fault2-lookup.py`.
//! Lines are `HH:MM:SS.mmm` (UTC, as the run log's) then the event. The file
//! is `<path>-<pid>.log`, flushed every 200 ms and at every command buffer
//! error ([`mark`]).

use std::collections::HashMap;
use std::io::Write;
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct Live {
    kind: &'static str,
    gpu: u64,
    len: u64,
    refs: i64,
}

struct Sink {
    out: std::io::BufWriter<std::fs::File>,
    flushed: Instant,
    live: HashMap<u64, Live>,
}

fn sink() -> Option<&'static Mutex<Sink>> {
    static SINK: OnceLock<Option<Mutex<Sink>>> = OnceLock::new();
    SINK.get_or_init(|| {
        let path = std::env::var("MANGROVE_VA_LEDGER").ok()?;
        if path.is_empty() || path == "0" {
            return None;
        }
        let file = std::fs::File::create(format!("{path}-{}.log", std::process::id())).ok()?;
        Some(Mutex::new(Sink {
            out: std::io::BufWriter::new(file),
            flushed: Instant::now(),
            live: HashMap::new(),
        }))
    })
    .as_ref()
}

/// Whether the ledger is on.
pub fn enabled() -> bool {
    sink().is_some()
}

fn stamp() -> String {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let s = d.as_secs() % 86_400;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        s / 3600,
        s / 60 % 60,
        s % 60,
        d.subsec_millis()
    )
}

fn line(s: &mut Sink, text: std::fmt::Arguments) {
    let _ = writeln!(s.out, "{} {}", stamp(), text);
    if s.flushed.elapsed().as_millis() > 200 {
        let _ = s.out.flush();
        s.flushed = Instant::now();
    }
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
    line(
        &mut s,
        format_args!("new {kind} h={handle:#x} va={gpu:#x}..{:#x} len={len:#x}", gpu + len),
    );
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
    line(
        &mut s,
        format_args!("new {kind} h={handle:#x} id={id:#x} {width}x{height} fmt={format} ~{len:#x} bytes"),
    );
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
/// logged as gone (Metal's own holds may keep it a little longer).
pub fn released(handle: u64) {
    let Some(sink) = sink() else { return };
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    let Some(l) = s.live.get_mut(&handle) else {
        return;
    };
    l.refs -= 1;
    if l.refs <= 0 {
        let (kind, gpu, len) = (l.kind, l.gpu, l.len);
        s.live.remove(&handle);
        if gpu == 0 {
            line(&mut s, format_args!("free {kind} h={handle:#x} ~{len:#x} bytes"));
        } else {
            line(
                &mut s,
                format_args!("free {kind} h={handle:#x} va={gpu:#x}..{:#x} len={len:#x}", gpu + len),
            );
        }
    }
}

/// A free text event (a mapping call, a fault).
pub fn event(args: std::fmt::Arguments) {
    let Some(sink) = sink() else { return };
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    line(&mut s, args);
}

/// A sparse-buffer mapping call on `buffer`: its address range and the page
/// ranges it unmaps and maps.
pub fn mapping(buffer: u64, ops: &[(u64, u64, u64)], unmaps: &[(u64, u64)]) {
    let Some(sink) = sink() else { return };
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    let (gpu, len) = s.live.get(&buffer).map_or((0, 0), |l| (l.gpu, l.len));
    let pages = |v: &[(u64, u64)]| {
        v.iter()
            .take(6)
            .map(|&(p, n)| format!("{p}+{n}"))
            .collect::<Vec<_>>()
            .join(",")
    };
    let maps: Vec<(u64, u64)> = ops.iter().map(|&(p, _, n)| (p, n)).collect();
    line(
        &mut s,
        format_args!(
            "map sparse h={buffer:#x} va={gpu:#x}..{:#x} map_runs={} [{}] unmap_runs={} [{}] (pages of 64 KiB)",
            gpu + len,
            ops.len(),
            pages(&maps),
            unmaps.len(),
            pages(unmaps)
        ),
    );
}

/// Flushes the file and notes `what` (a command buffer error).
pub fn mark(what: &str) {
    let Some(sink) = sink() else { return };
    let mut s = sink.lock().unwrap_or_else(|e| e.into_inner());
    line(&mut s, format_args!("MARK {what}"));
    let _ = s.out.flush();
}

#[cfg(test)]
mod tests {
    #[test]
    fn off_without_the_variable() {
        assert!(!super::enabled());
    }
}
