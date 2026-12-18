//! Buffers of committed resources made again rather than anew.
//!
//! A committed buffer is a shared `MTLBuffer` made with
//! `newBufferWithLength:options:`, which Metal hands out zero-filled, as
//! D3D12 wants a committed resource (short of
//! `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`): the CPU need not fill it again
//! ([`cpu_zero`]; it did, which faulted in and wrote every page of every
//! new buffer on the thread that made it, ~25 ms a GTA frame across the
//! translate threads, the submit worker and the texture workers).
//!
//! With `TARPON_D3D12_BUFFER_POOL=1`, a committed buffer released goes to
//! a pool by its length instead of back to Metal (and out of the residency
//! set, a commit of the set each), and the next committed buffer of that
//! length or a little less takes it again: the Metal object, its GPU
//! address, its pages already in and still in the residency set. It goes
//! back into the pool only once the GPU has finished every command buffer
//! committed before its release (D3D12 does not let a resource be
//! released while work that uses it may still run, so this is a margin),
//! and is then zeroed (what its uses could have written) on a thread of
//! ours, so that whoever takes it finds it zeroed as a new one, at no cost.
//! A buffer taken before that thread got to it is zeroed by the taker,
//! unless D3D12 lets it be (`D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`). At most
//! `TARPON_D3D12_BUFFER_POOL_MB` (256) are kept; the longest unused go
//! back to Metal first. The frame line counts buffers made, taken again
//! and given back.
//!
//! `TARPON_D3D12_BUFFER_SITES=1` (a diagnostic) notes where each committed
//! buffer is made, by the return addresses of its caller's stack, and every
//! five seconds lists the places that made the most, with their thread, as
//! addresses to symbolize against the run's own `tarpon.exe`.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Condvar;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::*;

/// Whether new committed buffers are zero-filled by the CPU as well
/// (`TARPON_D3D12_CPU_ZERO=1`), as before Metal's zero-fill was relied on.
pub(crate) fn cpu_zero() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_D3D12_CPU_ZERO").is_ok_and(|v| v == "1"))
}

/// Whether released committed buffers are kept for the next of their
/// length (`TARPON_D3D12_BUFFER_POOL=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_D3D12_BUFFER_POOL").is_ok_and(|v| v == "1"))
}

/// Bytes the pool keeps at most (`TARPON_D3D12_BUFFER_POOL_MB`, 256).
fn cap() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("TARPON_D3D12_BUFFER_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(256)
            << 20
    })
}

/// A buffer of ours: Metal buffer, GPU and CPU address, its length as made
/// (16 KiB pages), and the most of it a use could have written.
#[derive(Clone, Copy)]
pub(crate) struct Kept {
    pub buffer: Handle,
    pub va: u64,
    pub cpu: *mut u8,
    pub len: u64,
    dirty: u64,
}

/// A released buffer, with the command buffers committed before its
/// release (`submit::committed_seq`), and under
/// `TARPON_D3D12_RELEASE_GATE=1` what it exactly waits for
/// (`pool_gate`).
struct Released {
    kept: Kept,
    after: u64,
    gate: Option<crate::pool_gate::Gate>,
    /// Counted in `pool_gate::LANE_DEFERRED` already.
    counted: bool,
    at: Instant,
}

/// What the GPU has done, read outside the pool's lock (`submit::ticket`
/// takes the submission locks): the highest command buffer seen done, and
/// for the gate the epochs ended, then the ticket of what was sent by
/// then, then the ticket every lane is done up to.
#[derive(Clone, Copy)]
struct Clock {
    done_seq: u64,
    closed: u64,
    ticket: Option<u64>,
    done_ticket: u64,
}

fn clock() -> Clock {
    let done_seq = submit::done_seq();
    if !crate::pool_gate::on() {
        return Clock {
            done_seq,
            closed: 0,
            ticket: None,
            done_ticket: 0,
        };
    }
    // In this order, as `residency::promotion` reads them.
    let closed = epochs::EPOCHS.closed();
    let ticket = submit::ticket();
    let done_ticket = submit::done_ticket();
    Clock {
        done_seq,
        closed,
        ticket,
        done_ticket,
    }
}

/// Whether the GPU is done with `r`: the old rule (the command buffers
/// committed before the release are at most the highest seen done, on any
/// lane), or under `TARPON_D3D12_RELEASE_GATE=1` the gate (every lane
/// done with the work sent before, and with the work recorded before and
/// sent after).
fn ready(r: &mut Released, c: &Clock) -> bool {
    let old = crate::pool_gate::old_rule(r.after, c.done_seq);
    let Some(g) = r.gate.as_mut() else {
        return old;
    };
    let open = g.open(c.closed, || c.ticket, || c.done_ticket);
    if old && !open && !r.counted {
        r.counted = true;
        crate::pool_gate::LANE_DEFERRED.fetch_add(1, Ordering::Relaxed);
    }
    open
}

#[derive(Default)]
struct Pool {
    /// Released, not yet zeroed: oldest first.
    dirty: VecDeque<Released>,
    /// Zeroed and free, by length; each list oldest first.
    clean: BTreeMap<u64, VecDeque<(Kept, Instant)>>,
    /// Bytes in both.
    bytes: u64,
    /// The buffers committed resources hold, which go to the pool when
    /// released (not those over memory of a heap or the title), with their
    /// lengths as made and the bytes a use left that may not be zero.
    ours: HashMap<Handle, (u64, u64)>,
}

// SAFETY: Metal buffers may be used and released on any thread; their CPU
// addresses are written by whoever holds the buffer alone.
unsafe impl Send for Pool {}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);
static ZEROED: Condvar = Condvar::new();

fn with<R>(f: impl FnOnce(&mut Pool) -> R) -> R {
    let mut p = POOL.lock().unwrap_or_else(|e| e.into_inner());
    f(p.get_or_insert_with(Pool::default))
}

/// Buffers made new, taken again (of them zeroed by the taker) and given
/// back to Metal, since the last line.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static TAKEN: AtomicU64 = AtomicU64::new(0);
pub(crate) static TAKEN_DIRTY: AtomicU64 = AtomicU64::new(0);
pub(crate) static GIVEN_BACK: AtomicU64 = AtomicU64::new(0);
pub(crate) static MADE_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes the zeroing thread zeroed, and the nanoseconds it took.
pub(crate) static ZEROED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static ZEROED_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static ZEROED_BYTES_TOTAL: AtomicU64 = AtomicU64::new(0);
pub(crate) static ZEROED_NS_TOTAL: AtomicU64 = AtomicU64::new(0);
/// Since the start, for tests and benches: made, taken again.
pub(crate) static MADE_TOTAL: AtomicU64 = AtomicU64::new(0);
pub(crate) static TAKEN_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Whether committed buffers' places are noted (`TARPON_D3D12_BUFFER_SITES=1`).
fn sites_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_D3D12_BUFFER_SITES").is_ok_and(|v| v == "1"))
}

/// The return addresses a place is told apart by.
const SITE_FRAMES: usize = 14;

/// Committed buffers made by place: (thread, return addresses) to
/// (buffers, bytes).
type Sites = HashMap<(String, [usize; SITE_FRAMES]), (u64, u64)>;
static SITES: Mutex<Option<Sites>> = Mutex::new(None);

/// Notes the place a committed buffer of `width` bytes is made
/// ([`sites_on`]).
pub(crate) fn note_site(width: u64) {
    if !sites_on() {
        return;
    }
    windows_core::link!("kernel32.dll" "system" fn RtlCaptureStackBackTrace(framestoskip: u32, framestocapture: u32, backtrace: *mut *mut core::ffi::c_void, backtracehash: *mut u32) -> u16);
    let mut frames = [std::ptr::null_mut(); SITE_FRAMES];
    // SAFETY: room for as many frames as asked for.
    let n = unsafe {
        RtlCaptureStackBackTrace(
            2,
            SITE_FRAMES as u32,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let mut key = [0usize; SITE_FRAMES];
    for (k, f) in key.iter_mut().zip(&frames[..usize::from(n)]) {
        *k = *f as usize;
    }
    let thread = std::thread::current()
        .name()
        .map(|t| t.trim_end_matches(|c: char| c.is_ascii_digit()).to_owned())
        .unwrap_or_default();
    let mut s = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = s
        .get_or_insert_with(HashMap::new)
        .entry((thread, key))
        .or_default();
    e.0 += 1;
    e.1 += width;
}

/// The places that made the most committed buffers since the last list,
/// per `per` ([`sites_on`]).
fn sites_report(per: f64) -> Option<String> {
    let taken = SITES.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let mut all: Vec<_> = taken.into_iter().collect();
    all.sort_by_key(|e| std::cmp::Reverse(e.1.1));
    let items: Vec<String> = all
        .iter()
        .take(12)
        .map(|((thread, frames), (n, bytes))| {
            let at: Vec<String> = frames
                .iter()
                .take_while(|&&f| f != 0)
                .map(|f| format!("{f:#x}"))
                .collect();
            format!(
                "{:.1} ({:.2} MB) on {thread}: {}",
                *n as f64 / per,
                *bytes as f64 / per / (1 << 20) as f64,
                at.join(" < ")
            )
        })
        .collect();
    Some(format!(
        "tarpon-d3d12: committed buffers made per frame by place (TARPON_D3D12_BUFFER_SITES, return addresses): {}",
        items.join(" | ")
    ))
}

/// A buffer of `width` bytes from the pool, zeroed unless `zeroed` is false,
/// or `None`: one made for `width` up to a quarter longer, free and (for a
/// zeroed one) taken off the GPU.
pub(crate) fn take(width: u64, zeroed: bool) -> Option<Kept> {
    if !on() {
        return None;
    }
    let len = width.max(1).next_multiple_of(16 << 10);
    let most = len + len / 4;
    let c = clock();
    let found = with(|p| {
        let key = p
            .clean
            .range(len..=most)
            .find(|(_, v)| !v.is_empty())
            .map(|(&k, _)| k);
        if let Some(k) = key {
            let list = p.clean.get_mut(&k)?;
            let (kept, _) = list.pop_front()?;
            if list.is_empty() {
                p.clean.remove(&k);
            }
            p.bytes -= kept.len;
            return Some((kept, false));
        }
        // One the GPU is done with that the zeroing thread has not got to.
        let i = p
            .dirty
            .iter_mut()
            .position(|r| (len..=most).contains(&r.kept.len) && ready(r, &c))?;
        let r = p.dirty.remove(i)?;
        p.bytes -= r.kept.len;
        Some((r.kept, true))
    });
    let (mut kept, dirty) = found?;
    TAKEN.fetch_add(1, Ordering::Relaxed);
    TAKEN_TOTAL.fetch_add(1, Ordering::Relaxed);
    if dirty {
        TAKEN_DIRTY.fetch_add(1, Ordering::Relaxed);
        if zeroed {
            // SAFETY: the buffer's own memory, `dirty` bytes of it at most.
            unsafe { std::ptr::write_bytes(kept.cpu, 0, kept.dirty.min(kept.len) as usize) };
        }
    }
    // What may not be zero now: this use's bytes, and those of the last
    // use where it was left as it was.
    kept.dirty = if dirty && !zeroed {
        kept.dirty.max(width)
    } else {
        width
    };
    with(|p| p.ours.insert(kept.buffer, (kept.len, kept.dirty)));
    Some(kept)
}

/// Notes a buffer made for a committed resource of `width` bytes, which
/// goes to the pool when released.
pub(crate) fn made(buffer: Handle, width: u64) {
    MADE.fetch_add(1, Ordering::Relaxed);
    MADE_TOTAL.fetch_add(1, Ordering::Relaxed);
    MADE_BYTES.fetch_add(width, Ordering::Relaxed);
    if on() {
        // As `Winemetal::new_buffer` makes shared buffers: whole pages.
        let len = width.max(1).next_multiple_of(16 << 10);
        with(|p| p.ours.insert(buffer, (len, width)));
    }
}

/// Takes back a committed resource's buffer, released: whether the pool
/// keeps it (else the caller takes it out of the residency set and
/// releases it).
pub(crate) fn give(buffer: Handle, va: u64, cpu: *mut u8, width: u64) -> bool {
    if !on() || cpu.is_null() {
        return false;
    }
    let gate = crate::pool_gate::on()
        .then(|| crate::pool_gate::Gate::at_release(epochs::mark(), submit::ticket()));
    let kept = with(|p| {
        let Some((len, dirty)) = p.ours.remove(&buffer) else {
            return false;
        };
        // One that would push out a quarter of the pool goes back to Metal.
        if len > cap() / 4 {
            return false;
        }
        p.bytes += len;
        p.dirty.push_back(Released {
            kept: Kept {
                buffer,
                va,
                cpu,
                len,
                dirty: dirty.max(width),
            },
            after: submit::committed_seq(),
            gate,
            counted: false,
            at: Instant::now(),
        });
        true
    });
    if kept {
        zeroer();
        ZEROED.notify_one();
    }
    kept
}

/// The pool's buffers to give back to Metal, longest unused first, until
/// it keeps at most [`cap`].
fn over(p: &mut Pool, c: &Clock) -> Vec<Handle> {
    let mut out = Vec::new();
    while p.bytes > cap() {
        // The oldest of the clean ones, else of the dirty ones the GPU is
        // done with.
        let oldest = p
            .clean
            .iter()
            .filter_map(|(&k, v)| v.front().map(|(_, at)| (*at, k)))
            .min();
        if let Some((_, k)) = oldest {
            let list = p.clean.get_mut(&k).expect("listed");
            let (kept, _) = list.pop_front().expect("listed");
            if list.is_empty() {
                p.clean.remove(&k);
            }
            p.bytes -= kept.len;
            out.push(kept.buffer);
            continue;
        }
        match p.dirty.iter_mut().position(|r| ready(r, c)) {
            Some(i) => {
                let r = p.dirty.remove(i).expect("found");
                p.bytes -= r.kept.len;
                out.push(r.kept.buffer);
            }
            None => break,
        }
    }
    out
}

/// The thread that zeroes released buffers once the GPU is done with them,
/// and gives back to Metal what the pool cannot keep; started once.
fn zeroer() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let spawned = std::thread::Builder::new()
            .name("tarpon-d3d12 recycle".into())
            .spawn(|| {
                let Some(gpu) = gpu() else { return };
                loop {
                    // The oldest released buffer the GPU is done with.
                    let (next, spare) = {
                        let mut c = clock();
                        let mut g = POOL.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            let p = g.get_or_insert_with(Pool::default);
                            let spare = over(p, &c);
                            let ready = p.dirty.front_mut().is_some_and(|r| ready(r, &c));
                            if ready || !spare.is_empty() {
                                let next = if ready { p.dirty.pop_front() } else { None };
                                if let Some(r) = &next {
                                    // Out of the counts while zeroed (put back after).
                                    p.bytes -= r.kept.len;
                                }
                                break (next, spare);
                            }
                            // Not yet: the GPU's work goes on; look again soon.
                            let wait = if p.dirty.is_empty() {
                                Duration::from_millis(250)
                            } else {
                                Duration::from_millis(1)
                            };
                            g = ZEROED
                                .wait_timeout(g, wait)
                                .unwrap_or_else(|e| e.into_inner())
                                .0;
                            if crate::pool_gate::on() {
                                // The gate's clock takes the submission
                                // locks: read without the pool's.
                                drop(g);
                                c = clock();
                                g = POOL.lock().unwrap_or_else(|e| e.into_inner());
                            } else {
                                c = clock();
                            }
                        }
                    };
                    for h in spare {
                        give_back(gpu, h);
                    }
                    let Some(r) = next else { continue };
                    let kept = r.kept;
                    let started = Instant::now();
                    let n = kept.dirty.min(kept.len);
                    // SAFETY: the buffer's own memory, which nothing uses now.
                    unsafe { std::ptr::write_bytes(kept.cpu, 0, n as usize) };
                    let ns = started.elapsed().as_nanos() as u64;
                    ZEROED_BYTES.fetch_add(n, Ordering::Relaxed);
                    ZEROED_NS.fetch_add(ns, Ordering::Relaxed);
                    ZEROED_BYTES_TOTAL.fetch_add(n, Ordering::Relaxed);
                    ZEROED_NS_TOTAL.fetch_add(ns, Ordering::Relaxed);
                    with(|p| {
                        p.bytes += kept.len;
                        p.clean
                            .entry(kept.len)
                            .or_default()
                            .push_back((Kept { dirty: 0, ..kept }, r.at));
                    });
                }
            });
        if spawned.is_err() {
            eprintln!(
                "tarpon-d3d12: no thread to zero released buffers: they are zeroed when taken"
            );
        }
    });
}

/// A buffer the pool does not keep, out of the residency set and back to
/// Metal.
fn give_back(gpu: &Gpu, h: Handle) {
    GIVEN_BACK.fetch_add(1, Ordering::Relaxed);
    // Out of the set and released once the work sent before is done
    // (#1004).
    residency::release(gpu, h);
}

/// The line's part: buffers made, taken again and given back since the
/// last, per `per`.
/// The release gate's counts since the start (`TARPON_D3D12_RELEASE_GATE=1`;
/// empty where it is off).
fn gate_report() -> String {
    if !crate::pool_gate::on() {
        return String::new();
    }
    format!(
        "; release gate: pending objects deferred {}, pool buffers deferred for a lane {} (TARPON_D3D12_RELEASE_GATE)",
        crate::pool_gate::PENDING_DEFERRED.load(Ordering::Relaxed),
        crate::pool_gate::LANE_DEFERRED.load(Ordering::Relaxed)
    )
}

pub(crate) fn report(per: f64) -> String {
    // The places, every five lines.
    if sites_on() {
        static LINES: Mutex<(u32, f64)> = Mutex::new((0, 0.0));
        let mut l = LINES.lock().unwrap_or_else(|e| e.into_inner());
        l.0 += 1;
        l.1 += per;
        if l.0 >= 5 {
            let frames = l.1;
            *l = (0, 0.0);
            drop(l);
            if let Some(line) = sites_report(frames) {
                tracing::info!("{line}");
                eprintln!("{line}");
            }
        }
    }
    let made = MADE.swap(0, Ordering::Relaxed) as f64 / per;
    let bytes = MADE_BYTES.swap(0, Ordering::Relaxed) as f64 / per / (1 << 20) as f64;
    let taken = TAKEN.swap(0, Ordering::Relaxed) as f64 / per;
    let dirty = TAKEN_DIRTY.swap(0, Ordering::Relaxed) as f64 / per;
    let back = GIVEN_BACK.swap(0, Ordering::Relaxed) as f64 / per;
    if !on() {
        return format!(
            "; committed buffers made {made:.1} ({bytes:.1} MB){}",
            gate_report()
        );
    }
    let (kept, mb) = with(|p| {
        (
            p.dirty.len() + p.clean.values().map(VecDeque::len).sum::<usize>(),
            p.bytes as f64 / (1 << 20) as f64,
        )
    });
    let gate = gate_report();
    let zeroed = ZEROED_BYTES.swap(0, Ordering::Relaxed) as f64 / per / (1 << 20) as f64;
    let zero_ms = ZEROED_NS.swap(0, Ordering::Relaxed) as f64 / per / 1e6;
    format!(
        "; committed buffers made {made:.1} ({bytes:.1} MB), taken again {taken:.1} ({dirty:.1} zeroed by the taker), \
         given back {back:.1}, kept {kept} ({mb:.0} MB, TARPON_D3D12_BUFFER_POOL), zeroed beside {zeroed:.1} MB in {zero_ms:.2} ms{gate}"
    )
}
