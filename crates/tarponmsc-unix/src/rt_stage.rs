//! `TARPON_RT_STAGE_TIMES=1` (diagnostics, off by default): GPU time of every Metal encoder of the ray-tracing
//! work by stage name (gather, Metal bottom-level build/refit, exact flatten/build/leaves, leaf directory, top level,
//! instance words, ...), from timestamp counter samples at the start and end of each encoder. The command buffers
//! belong to the host, so nothing can be committed per stage: the samples are read once their command buffer has
//! completed ([`poll`], called from the call's sweep) and summed per stage; [`line`] says them once a few seconds.
//! Off, or on a device without stage-boundary sampling, every `open_*` is the plain encoder.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Instant;

use crate::objc::{Id, objc_getClass};

#[repr(C)]
#[derive(Clone, Copy)]
struct NsRange {
    location: u64,
    length: u64,
}

struct Pend {
    cmdbuf: Id,
    index: u64,
    label: &'static str,
    /// An acceleration structure encoder (otherwise a compute encoder).
    accel: bool,
}

/// One encoder read back: its command buffer, start and end ticks, stage and kind.
struct Enc {
    cb: Id,
    start: u64,
    end: u64,
    label: &'static str,
    accel: bool,
}

/// What `TARPON_RTAS_GAPS=1` keeps of one command buffer whose encoders were all sampled.
struct Rec {
    start_s: f64,
    end_s: f64,
    first: u64,
    last: u64,
    encoders: u64,
    /// Sum of the gaps between its encoders, in ticks.
    gap_ticks: u128,
    /// The gaps between an encoder and the next one of the other kind (compute <-> acceleration structure).
    kind_change: (u64, u128),
    same_kind: (u64, u128),
}

/// Gaps by (previous stage, next stage): (count, ticks).
type PairGaps = HashMap<(&'static str, &'static str), (u64, u128)>;

struct Timer {
    device: Id,
    buffer: Id,
    samples: u64,
    next: u64,
    pending: Vec<Pend>,
    /// Per stage: GPU ticks and encoders since the last line.
    totals: HashMap<&'static str, (u128, u64)>,
    base: (Instant, u64),
    said: Instant,
    /// Command buffer decomposition since the last line (see [`Decomp`]).
    decomp: Decomp,
    /// `TARPON_RTAS_GAPS`: per command buffer records and the gaps by stage pair since the last line.
    recs: Vec<Rec>,
    pairs: PairGaps,
}

/// Where the GPU wall time of the command buffers went (from the encoders' own timestamps and the command
/// buffers' GPU start and end): kernel time inside encoders, gaps between consecutive encoders of one command
/// buffer (`stalls`: the gaps of at least `STALL_TICKS`, counted apart), and the rest (before the first encoder
/// starts and after the last ends).
#[derive(Default)]
struct Decomp {
    cbs: u64,
    wall_s: f64,
    busy: u128,
    span: u128,
    gaps: u128,
    /// Every gap between consecutive encoders of one command buffer, in ticks (capped).
    gap_list: Vec<u64>,
    /// Per command buffer: GPU start and end (seconds), first encoder start and last encoder end (ticks).
    cb_list: Vec<(f64, f64, u64, u64)>,
    encoders: u64,
}

// SAFETY: Metal objects used under the lock.
unsafe impl Send for Timer {}

static TIMER: Mutex<Option<Option<Timer>>> = Mutex::new(None);

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// `TARPON_RT_STAGE_TIMES=1`: the per-stage line.
fn stage_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_on("TARPON_RT_STAGE_TIMES"))
}

/// `TARPON_RTAS_GAPS=1`: the gap breakdown line (diagnostics only, off by default).
fn gaps_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_on("TARPON_RTAS_GAPS"))
}

/// Encoders are sampled when either line is wanted.
fn on() -> bool {
    stage_on() || gaps_on()
}

const SAMPLES: u64 = 2048;

unsafe fn gpu_now(device: Id) -> u64 {
    let (mut cpu, mut gpu) = (0u64, 0u64);
    // SAFETY: two out values.
    unsafe {
        send!(device, c"sampleTimestamps:gpuTimestamp:", &raw mut cpu => *mut u64, &raw mut gpu => *mut u64; -> ());
    }
    gpu
}

unsafe fn make(device: Id) -> Option<Timer> {
    // SAFETY: Metal calls with their signatures on a live device.
    unsafe {
        if send!(device, c"supportsCounterSampling:", 0u64 => u64; -> u8) == 0 {
            eprintln!("tarponmsc rt: TARPON_RT_STAGE_TIMES: the device cannot sample counters at stage boundaries");
            return None;
        }
        let sets = send!(device, c"counterSets"; -> Id);
        if sets.is_null() {
            return None;
        }
        let n = send!(sets, c"count"; -> u64);
        let mut set: Id = std::ptr::null_mut();
        for i in 0..n {
            let s = send!(sets, c"objectAtIndex:", i => u64; -> Id);
            let name = send!(s, c"name"; -> Id);
            let p = send!(name, c"UTF8String"; -> *const std::ffi::c_char);
            if !p.is_null() && std::ffi::CStr::from_ptr(p).to_bytes() == b"timestamp" {
                set = s;
            }
        }
        if set.is_null() {
            eprintln!("tarponmsc rt: TARPON_RT_STAGE_TIMES: no timestamp counter set");
            return None;
        }
        let d = send!(send!(objc_getClass(c"MTLCounterSampleBufferDescriptor".as_ptr()), c"alloc"; -> Id), c"init"; -> Id);
        send!(d, c"setCounterSet:", set => Id; -> ());
        send!(d, c"setStorageMode:", 0u64 => u64; -> ());
        send!(d, c"setSampleCount:", SAMPLES => u64; -> ());
        let mut err: Id = std::ptr::null_mut();
        let buffer = send!(device, c"newCounterSampleBufferWithDescriptor:error:", d => Id, &raw mut err => *mut Id; -> Id);
        if buffer.is_null() {
            let text = if err.is_null() {
                String::new()
            } else {
                let p = send!(send!(err, c"localizedDescription"; -> Id), c"UTF8String"; -> *const std::ffi::c_char);
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            };
            eprintln!("tarponmsc rt: TARPON_RT_STAGE_TIMES: the sample buffer was not made: {text}");
            return None;
        }
        Some(Timer {
            device,
            buffer,
            samples: SAMPLES,
            next: 0,
            pending: Vec::new(),
            totals: HashMap::new(),
            base: (Instant::now(), gpu_now(device)),
            said: Instant::now(),
            decomp: Decomp::default(),
            recs: Vec::new(),
            pairs: HashMap::new(),
        })
    }
}

unsafe fn open(cmdbuf: Id, label: &'static str, accel: bool) -> Id {
    // SAFETY: Metal calls with their signatures; the command buffer is open with no encoder.
    unsafe {
        let plain = |c: Id| {
            if accel {
                send!(c, c"accelerationStructureCommandEncoder"; -> Id)
            } else {
                send!(c, c"computeCommandEncoder"; -> Id)
            }
        };
        track(cmdbuf);
        if !on() {
            return plain(cmdbuf);
        }
        let mut g = TIMER.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            let device = send!(cmdbuf, c"device"; -> Id);
            *g = Some(make(device));
        }
        let Some(Some(t)) = g.as_mut() else {
            return plain(cmdbuf);
        };
        let index = t.next % t.samples;
        if index + 2 > t.samples {
            t.next += 1;
            drop(g);
            return plain(cmdbuf);
        }
        t.next += 2;
        let pd = if accel {
            send!(objc_getClass(c"MTLAccelerationStructurePassDescriptor".as_ptr()), c"accelerationStructurePassDescriptor"; -> Id)
        } else {
            send!(objc_getClass(c"MTLComputePassDescriptor".as_ptr()), c"computePassDescriptor"; -> Id)
        };
        let atts = send!(pd, c"sampleBufferAttachments"; -> Id);
        let att = send!(atts, c"objectAtIndexedSubscript:", 0u64 => u64; -> Id);
        send!(att, c"setSampleBuffer:", t.buffer => Id; -> ());
        send!(att, c"setStartOfEncoderSampleIndex:", index => u64; -> ());
        send!(att, c"setEndOfEncoderSampleIndex:", index + 1 => u64; -> ());
        let enc = if accel {
            send!(cmdbuf, c"accelerationStructureCommandEncoderWithDescriptor:", pd => Id; -> Id)
        } else {
            send!(cmdbuf, c"computeCommandEncoderWithDescriptor:", pd => Id; -> Id)
        };
        if enc.is_null() {
            drop(g);
            return plain(cmdbuf);
        }
        send!(cmdbuf, c"retain"; -> Id);
        t.pending.push(Pend {
            cmdbuf,
            index,
            label,
            accel,
        });
        enc
    }
}

/// The command buffers the ray-tracing work was encoded into (always on, cheap): their GPU start and end times
/// once they completed, so the work outside the title's own queue shows up in the log (and a HUD row).
struct Cbs {
    last: Id,
    /// Pending command buffers with the time (seconds, the GPU clock's) of their last RT request.
    pending: Vec<Id>,
    touched: Vec<f64>,
    /// Seconds from the last RT request of a command buffer to its GPU start (the commit follows the request at once).
    lead: Vec<f64>,
    /// (start, end) in seconds of the command buffers completed since the last line.
    done: Vec<(f64, f64)>,
    said: Instant,
}

// SAFETY: Metal objects used under the lock.
unsafe impl Send for Cbs {}

static CBS: Mutex<Option<Cbs>> = Mutex::new(None);

/// Last published figures, in microseconds per second: (wall = union of the command buffers' intervals, sum of
/// their lengths, command buffers per second x 100).
pub static AS_LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

unsafe extern "C" {
    fn clock_gettime_nsec_np(clock: u32) -> u64;
}

/// Seconds on the clock the command buffers' GPU times use (mach absolute time).
fn now_s() -> f64 {
    // SAFETY: a libc call; 8 is CLOCK_UPTIME_RAW.
    unsafe { clock_gettime_nsec_np(8) as f64 * 1e-9 }
}

unsafe fn track(cmdbuf: Id) {
    let mut g = CBS.lock().unwrap_or_else(|e| e.into_inner());
    let c = g.get_or_insert_with(|| Cbs {
        last: std::ptr::null_mut(),
        pending: Vec::new(),
        touched: Vec::new(),
        lead: Vec::new(),
        done: Vec::new(),
        said: Instant::now(),
    });
    if c.last == cmdbuf {
        if let Some(t) = c.touched.last_mut() {
            *t = now_s();
        }
        return;
    }
    c.last = cmdbuf;
    c.touched.push(now_s());
    // SAFETY: retained until read.
    unsafe {
        send!(cmdbuf, c"retain"; -> Id);
    }
    c.pending.push(cmdbuf);
}

fn poll_cbs() {
    let mut g = CBS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = g.as_mut() else { return };
    let mut i = 0;
    // SAFETY: our retained command buffers.
    unsafe {
        while i < c.pending.len() {
            let cb = c.pending[i];
            let st = send!(cb, c"status"; -> u64);
            if st != 4 && st != 5 {
                i += 1;
                continue;
            }
            c.pending.swap_remove(i);
            let touched = c.touched.swap_remove(i);
            if st == 4 {
                let (a, e) = (send!(cb, c"GPUStartTime"; -> f64), send!(cb, c"GPUEndTime"; -> f64));
                if e > a && a > 0.0 {
                    c.done.push((a, e));
                    c.lead.push(a - touched);
                }
            }
            if c.last == cb {
                c.last = std::ptr::null_mut();
            }
            send!(cb, c"release"; -> ());
        }
    }
}

/// The command buffer `cmdbuf` is dropped without ever being committed (an aborted pre-encode): the references
/// kept to read its times once it completed (which it never will) are released. Left alone they kept the
/// command buffer alive for good, and with it a slot of its queue: a few hundred aborts and the queue's
/// `commandBuffer` call blocked for ever.
///
/// # Safety
/// `cmdbuf` was never committed.
pub unsafe fn forget(cmdbuf: Id) {
    // SAFETY: the references this module took.
    unsafe {
        {
            let mut g = CBS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(c) = g.as_mut() {
                if c.last == cmdbuf {
                    c.last = std::ptr::null_mut();
                }
                let mut i = 0;
                while i < c.pending.len() {
                    if c.pending[i] == cmdbuf {
                        c.pending.swap_remove(i);
                        send!(cmdbuf, c"release"; -> ());
                    } else {
                        i += 1;
                    }
                }
            }
        }
        let mut g = TIMER.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Some(t)) = g.as_mut() {
            let mut i = 0;
            while i < t.pending.len() {
                if t.pending[i].cmdbuf == cmdbuf {
                    t.pending.swap_remove(i);
                    send!(cmdbuf, c"release"; -> ());
                } else {
                    i += 1;
                }
            }
        }
    }
}

/// `RT AS GPU ms/s (wall, sum)` since the last line, at most every 5 s.
pub fn as_line() -> Option<String> {
    poll_cbs();
    let mut g = CBS.lock().unwrap_or_else(|e| e.into_inner());
    let c = g.as_mut()?;
    if c.said.elapsed().as_secs_f64() < 5.0 || c.done.is_empty() {
        return None;
    }
    let secs = c.said.elapsed().as_secs_f64();
    c.said = Instant::now();
    let mut v = std::mem::take(&mut c.done);
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut wall, mut sum) = (0.0f64, 0.0f64);
    let mut cur = v[0];
    for &(a, e) in &v {
        sum += e - a;
        if a <= cur.1 {
            cur.1 = cur.1.max(e);
        } else {
            wall += cur.1 - cur.0;
            cur = (a, e);
        }
    }
    wall += cur.1 - cur.0;
    let n = v.len();
    let mut lead = std::mem::take(&mut c.lead);
    lead.sort_by(|a, b| a.total_cmp(b));
    let lead_text = if lead.is_empty() {
        String::new()
    } else {
        let mean = lead.iter().sum::<f64>() / lead.len() as f64;
        format!(
            "; last RT request to GPU start (command buffer queued behind earlier work): median {:.2} ms, mean {:.2} ms, p90 {:.2} ms",
            lead[lead.len() / 2] * 1e3,
            mean * 1e3,
            lead[lead.len() * 9 / 10] * 1e3
        )
    };
    let (w, s) = (wall * 1e3 / secs, sum * 1e3 / secs);
    use std::sync::atomic::Ordering::Relaxed;
    AS_LAST[0].store((w * 1e3) as u64, Relaxed);
    AS_LAST[1].store((s * 1e3) as u64, Relaxed);
    AS_LAST[2].store((n as f64 / secs * 100.0) as u64, Relaxed);
    Some(format!(
        "tarponmsc rt: RT AS GPU ms per second (wall = command buffers' start to end, merged: {w:.1}; sum of their lengths: {s:.1}; {n} command buffers, {:.1}/s; the title's own HUD GPU row does not count them){lead_text}",
        n as f64 / secs
    ))
}

/// A compute encoder of `cmdbuf` for the stage `label`.
///
/// # Safety
/// `cmdbuf` is an open command buffer with no encoder open.
pub unsafe fn compute(cmdbuf: Id, label: &'static str) -> Id {
    // SAFETY: by the caller.
    unsafe { open(cmdbuf, label, false) }
}

/// An acceleration structure encoder of `cmdbuf` for the stage `label`.
///
/// # Safety
/// As [`compute`].
pub unsafe fn accel(cmdbuf: Id, label: &'static str) -> Id {
    // SAFETY: by the caller.
    unsafe { open(cmdbuf, label, true) }
}

/// Reads the samples of the command buffers that completed.
pub fn poll() {
    if !on() {
        return;
    }
    let mut g = TIMER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(t)) = g.as_mut() else { return };
    let mut i = 0;
    // Encoders (start, end) of the completed command buffers, with their command buffer and wall.
    let mut done: Vec<Enc> = Vec::new();
    // SAFETY: our retained command buffers and sample buffer.
    unsafe {
        while i < t.pending.len() {
            let st = send!(t.pending[i].cmdbuf, c"status"; -> u64);
            if st != 4 && st != 5 {
                i += 1;
                continue;
            }
            let p = t.pending.swap_remove(i);
            if st == 4 {
                let data = send!(t.buffer, c"resolveCounterRange:", NsRange { location: p.index, length: 2 } => NsRange; -> Id);
                if !data.is_null() && send!(data, c"length"; -> u64) >= 16 {
                    let b = send!(data, c"bytes"; -> *const u64);
                    let (a, e) = (*b, *b.add(1));
                    if a != u64::MAX && e != u64::MAX && e >= a {
                        let v = t.totals.entry(p.label).or_insert((0, 0));
                        v.0 += u128::from(e - a);
                        v.1 += 1;
                        done.push(Enc {
                            cb: p.cmdbuf,
                            start: a,
                            end: e,
                            label: p.label,
                            accel: p.accel,
                        });
                    }
                }
            }
            send!(p.cmdbuf, c"release"; -> ());
        }
        done.sort_by_key(|d| (d.cb as usize, d.start));
        let mut k = 0;
        while k < done.len() {
            let cb = done[k].cb;
            let mut j = k;
            while j < done.len() && done[j].cb == cb {
                j += 1;
            }
            let group = &done[k..j];
            // The command buffer's own wall, from its GPU start and end (its first encoder's sample may have been
            // taken after its last pending encoder was read: only whole command buffers count).
            let (ws, we) = (send!(cb, c"GPUStartTime"; -> f64), send!(cb, c"GPUEndTime"; -> f64));
            if we > ws && ws > 0.0 {
                let d = &mut t.decomp;
                d.cbs += 1;
                d.wall_s += we - ws;
                d.encoders += group.len() as u64;
                let first = group.iter().map(|x| x.start).min().unwrap_or(0);
                let last = group.iter().map(|x| x.end).max().unwrap_or(0);
                d.span += u128::from(last - first);
                if d.cb_list.len() < 100_000 {
                    d.cb_list.push((ws, we, first, last));
                }
                let mut cur_end = group[0].start;
                let mut prev: Option<&Enc> = None;
                let mut rec = Rec {
                    start_s: ws,
                    end_s: we,
                    first,
                    last,
                    encoders: group.len() as u64,
                    gap_ticks: 0,
                    kind_change: (0, 0),
                    same_kind: (0, 0),
                };
                for x in group {
                    d.busy += u128::from(x.end - x.start);
                    if x.start > cur_end {
                        let gap = x.start - cur_end;
                        d.gaps += u128::from(gap);
                        if d.gap_list.len() < 200_000 {
                            d.gap_list.push(gap);
                        }
                        if gaps_on() {
                            rec.gap_ticks += u128::from(gap);
                            if let Some(pv) = prev {
                                let e = t.pairs.entry((pv.label, x.label)).or_insert((0, 0));
                                e.0 += 1;
                                e.1 += u128::from(gap);
                                let kind = if pv.accel != x.accel { &mut rec.kind_change } else { &mut rec.same_kind };
                                kind.0 += 1;
                                kind.1 += u128::from(gap);
                            }
                        }
                    }
                    cur_end = cur_end.max(x.end);
                    prev = Some(x);
                }
                if gaps_on() && t.recs.len() < 100_000 {
                    t.recs.push(rec);
                }
            }
            k = j;
        }
    }
}

/// Gaps between two encoders of a command buffer of at least this long (microseconds) count as stalls.
const STALL_US: f64 = 200.0;

/// The per-stage census since the last line, at most every 5 s (None: nothing to say yet).
pub fn line() -> Option<String> {
    if !on() {
        return None;
    }
    poll();
    let mut g = TIMER.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(t)) = g.as_mut() else { return None };
    if t.said.elapsed().as_secs_f64() < 5.0 || t.totals.is_empty() {
        return None;
    }
    // SAFETY: a live device.
    let gpu = unsafe { gpu_now(t.device) };
    let wall_ns = t.base.0.elapsed().as_nanos() as f64;
    let ticks = gpu.saturating_sub(t.base.1) as f64;
    let ns_per_tick = if ticks > 0.0 { wall_ns / ticks } else { 1.0 };
    let secs = t.said.elapsed().as_secs_f64();
    let mut rows: Vec<(&'static str, f64, u64)> = t
        .totals
        .iter()
        .map(|(k, (ticks, n))| (*k, *ticks as f64 * ns_per_tick / 1e6, *n))
        .collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    t.totals.clear();
    t.said = Instant::now();
    let all: f64 = rows.iter().map(|r| r.1).sum();
    let text: Vec<String> = rows
        .iter()
        .map(|(k, ms, n)| format!("{k}: {:.1} ms/s over {:.0} encoders/s ({:.0} us each)", ms / secs, *n as f64 / secs, ms * 1000.0 / (*n).max(1) as f64))
        .collect();
    let d = std::mem::take(&mut t.decomp);
    let recs = std::mem::take(&mut t.recs);
    let pairs = std::mem::take(&mut t.pairs);
    let gaps_text = if gaps_on() { gaps_report(&recs, &pairs, ns_per_tick, secs) } else { None };
    let tick_ms = ns_per_tick / 1e6;
    let per = |x: u128| x as f64 * tick_ms / secs;
    let decomp = if d.cbs == 0 {
        String::new()
    } else {
        let wall = d.wall_s * 1e3 / secs;
        let (busy, gaps, span) = (per(d.busy), per(d.gaps), per(d.span));
        // The command buffers' clock and the encoders' ticks differ by an unknown offset: the one that leaves no
        // command buffer with an encoder before its start (the command buffer with the least lead has none).
        let k = ns_per_tick * 1e-9;
        let offset = d.cb_list.iter().map(|c| c.0 - c.2 as f64 * k).fold(f64::MIN, f64::max);
        let (mut lead, mut tail) = (0.0f64, 0.0f64);
        for c in &d.cb_list {
            lead += (c.2 as f64 * k + offset - c.0).max(0.0);
            tail += (c.1 - (c.3 as f64 * k + offset)).max(0.0);
        }
        let (lead, tail) = (lead * 1e3 / secs, tail * 1e3 / secs);
        let limit = (STALL_US * 1e3 / ns_per_tick) as u64;
        let (stalls, stall_gaps) = d.gap_list.iter().filter(|&&g| g >= limit).fold((0u64, 0u128), |a, &g| (a.0 + 1, a.1 + u128::from(g)));
        format!(
            "; command buffers with every encoder sampled: {} ({:.1}/s, {:.1} encoders each): wall {:.1} ms/s = encoder time {:.1} + gaps between encoders {:.1} (of them {} gaps of at least {:.0} us: {:.1}) + before the first and after the last encoder {:.1} (span {:.1}; E: before the first {:.1}, after the last {:.1}, the command buffer with the least lead has none by definition)",
            d.cbs,
            d.cbs as f64 / secs,
            d.encoders as f64 / d.cbs as f64,
            wall,
            busy,
            gaps,
            stalls,
            STALL_US,
            per(stall_gaps),
            wall - span,
            span,
            lead,
            tail
        )
    };
    let stage_text = stage_on().then(|| {
        format!(
            "tarponmsc rt: GPU time by stage (TARPON_RT_STAGE_TIMES, {:.1} ms/s in all): {}{}",
            all / secs,
            text.join("; "),
            decomp
        )
    });
    match (stage_text, gaps_text) {
        (Some(a), Some(b)) => Some(format!("{a}\n{b}")),
        (a, b) => a.or(b),
    }
}

/// Test: [`line`] now, whatever the time since the last one (the accumulators are cleared).
#[cfg(test)]
pub(crate) fn line_now() -> Option<String> {
    {
        let mut g = TIMER.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(Some(t)) = g.as_mut() {
            t.said = Instant::now()
                .checked_sub(std::time::Duration::from_secs(6))
                .unwrap_or_else(Instant::now);
        }
    }
    line()
}

/// Command buffers whose start is within this many seconds of the previous one's end follow it directly.
const CHAINED_S: f64 = 30e-6;

/// `TARPON_RTAS_GAPS=1`: the line that says where the time of the acceleration structure command buffers that no
/// encoder covers sits: before the first encoder (lead), after the last (tail), and between encoders, by pair of
/// stages, by change of encoder kind, and by whether the command buffer directly follows another one of ours.
fn gaps_report(recs: &[Rec], pairs: &PairGaps, ns_per_tick: f64, secs: f64) -> Option<String> {
    if recs.is_empty() {
        return None;
    }
    let k = ns_per_tick * 1e-9;
    let ms = |ticks: u128| ticks as f64 * ns_per_tick / 1e6;
    // The command buffers' clock and the encoders' ticks differ by an unknown offset: the one that leaves no
    // command buffer with an encoder before its start.
    let offset = recs.iter().map(|r| r.start_s - r.first as f64 * k).fold(f64::MIN, f64::max);
    let mut order: Vec<usize> = (0..recs.len()).collect();
    order.sort_by(|&a, &b| recs[a].start_s.total_cmp(&recs[b].start_s));
    let n = recs.len() as f64;
    let (mut wall, mut lead, mut tail, mut between) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut enc_sum, mut enc_max) = (0u64, 0u64);
    let (mut kind_change, mut same_kind) = ((0u64, 0u128), (0u64, 0u128));
    // [chained, other]: (command buffers, lead s, tail s, between s, wall s)
    let mut pos = [(0u64, 0.0f64, 0.0f64, 0.0f64, 0.0f64); 2];
    let mut prev_end = f64::MIN;
    for &i in &order {
        let r = &recs[i];
        let l = (r.first as f64 * k + offset - r.start_s).max(0.0);
        let t = (r.end_s - (r.last as f64 * k + offset)).max(0.0);
        let b = r.gap_ticks as f64 * k;
        wall += r.end_s - r.start_s;
        lead += l;
        tail += t;
        between += b;
        enc_sum += r.encoders;
        enc_max = enc_max.max(r.encoders);
        kind_change.0 += r.kind_change.0;
        kind_change.1 += r.kind_change.1;
        same_kind.0 += r.same_kind.0;
        same_kind.1 += r.same_kind.1;
        let c = usize::from(r.start_s - prev_end > CHAINED_S);
        pos[c].0 += 1;
        pos[c].1 += l;
        pos[c].2 += t;
        pos[c].3 += b;
        pos[c].4 += r.end_s - r.start_s;
        prev_end = prev_end.max(r.end_s);
    }
    let mut rows: Vec<_> = pairs.iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1.1));
    let pair_text: Vec<String> = rows
        .iter()
        .take(8)
        .map(|(p, (c, t))| format!("{} -> {} {:.2} ms/s ({} x {:.0} us)", p.0, p.1, ms(*t) / secs, c, ms(*t) * 1e3 / (*c).max(1) as f64))
        .collect();
    let per = |c: u64, s: f64| if c == 0 { 0.0 } else { s * 1e6 / c as f64 };
    let name = ["directly after another of our command buffers", "not directly after one of ours (title or other work, or idle, before it)"];
    let pos_text: Vec<String> = (0..2)
        .map(|c| {
            let p = pos[c];
            format!(
                "{}: {} CBs, per CB lead {:.0} us, between {:.0} us, tail {:.0} us (wall {:.0} us)",
                name[c],
                p.0,
                per(p.0, p.1),
                per(p.0, p.3),
                per(p.0, p.2),
                per(p.0, p.4)
            )
        })
        .collect();
    let kind = |x: (u64, u128)| format!("{:.2} ms/s over {} gaps ({:.0} us each)", ms(x.1) / secs, x.0, ms(x.1) * 1e3 / x.0.max(1) as f64);
    Some(format!(
        "tarponmsc rt: RT AS gaps per second (TARPON_RTAS_GAPS): {:.1} CBs/s, wall {:.1} ms/s, {:.1} encoders per CB (max {}): lead {:.2} ms/s ({:.0} us per CB), tail {:.2} ms/s ({:.0} us per CB), between encoders {:.2} ms/s ({:.0} us per CB); between by (previous stage -> next stage): {}; by kind: compute<->accel {}, same kind {}; by position: {}",
        n / secs,
        wall * 1e3 / secs,
        enc_sum as f64 / n,
        enc_max,
        lead * 1e3 / secs,
        lead * 1e6 / n,
        tail * 1e3 / secs,
        tail * 1e6 / n,
        between * 1e3 / secs,
        between * 1e6 / n,
        pair_text.join("; "),
        kind(kind_change),
        kind(same_kind),
        pos_text.join("; ")
    ))
}
