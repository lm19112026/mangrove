//! Slow tile mappings told where they wait (in two GTA runs a
//! mapping's command buffer took 5.4 and 5.7 s of GPU time in the loading
//! phase, the ones behind it seconds each, then a GPU timeout).
//!
//! A mapping's command buffer ([`super::mapped`]) waits twice on the queue's
//! tiles event: the MTL4 queue waits for `after`, which the command buffer
//! signals once the work before it is done (not with `NO_HAZARD`), and the
//! command buffer waits for `signal`, which the MTL4 queue sets once it has
//! mapped. Every mapping in flight is kept here from its commit until its
//! command buffer is done. A thread looks at the event while one is older
//! than [`WATCH_AFTER`] (never for the mappings that take their usual
//! fraction of a millisecond), every [`EVERY`], and notes when it reached
//! `after` and `signal`. A mapping at the head of our queue (every command
//! buffer before it done) for
//! [`slow`] or more is told at once, with the event's value (which says
//! which of the two waits it is in) and what is in flight, and again with
//! its times once it is done, as is one whose command buffer took that
//! much GPU time. With the first line a command buffer on a Metal queue of
//! its own is timed ([`probe`]): it tells a GPU or driver that runs nothing
//! from one that runs work while our queue waits.
//! `MANGROVE_D3D12_TILES_SLOW_MS` sets [`slow`] (100 by default, 0 turns the
//! lines and the thread off).

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::{Api, Handle};
use crate::submit;

/// A mapping in flight.
pub(crate) struct Trace {
    /// Its number among the mappings made.
    pub number: u64,
    /// Its command buffer on our queue (names it until it is done).
    pub cmdbuf: Handle,
    /// The D3D12 queue it was asked on (its address).
    pub d3d12_queue: usize,
    /// Our Metal queue, whose tiles event orders it.
    pub queue: Handle,
    pub api: &'static dyn Api,
    /// The sparse buffer.
    pub buffer: Handle,
    /// Tiles it changes, in how many runs onto heap tiles and unmapped.
    pub tiles: usize,
    pub ops: usize,
    /// Of them, runs of one page (a page onto a heap tile other pages show
    /// too is a run of its own: direct memory's zeros).
    pub single: usize,
    pub unmaps: usize,
    pub no_hazard: bool,
    /// The event values: what the MTL4 queue waits for (unless
    /// `no_hazard`) and what it sets once it has mapped.
    pub after: u64,
    pub signal: u64,
    /// The event's value when the mapping was encoded.
    pub event: u64,
    /// What was in flight just before its command buffer was committed.
    pub before: submit::Flight,
    pub committed: Instant,
    /// When the event was first seen at `after` and at `signal`, from the
    /// commit ([`EVERY`] apart at best, and only looked for from
    /// [`WATCH_AFTER`] on).
    pub reached_after: Option<Duration>,
    pub reached_signal: Option<Duration>,
    /// The number of its command buffer among all committed.
    pub seq: u64,
    /// Since when it was seen at the head of our queue (every command
    /// buffer before it done).
    pub head: Option<Instant>,
    /// Told while in flight.
    pub told: bool,
}

/// Mappings in flight, in the order they were committed.
static TRACES: Mutex<VecDeque<Trace>> = Mutex::new(VecDeque::new());
static BEGUN: Condvar = Condvar::new();

/// A mapping older than this is watched.
const WATCH_AFTER: Duration = Duration::from_millis(20);
/// How often the event is looked at while one is.
const EVERY: Duration = Duration::from_millis(5);

/// A mapping this slow is told (`MANGROVE_D3D12_TILES_SLOW_MS`, 100 ms by
/// default); `None`: nothing is told or watched.
fn slow() -> Option<Duration> {
    static SLOW: OnceLock<Option<Duration>> = OnceLock::new();
    *SLOW.get_or_init(|| {
        let ms = std::env::var("MANGROVE_D3D12_TILES_SLOW_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(100);
        (ms > 0).then(|| Duration::from_millis(ms))
    })
}

fn traces() -> std::sync::MutexGuard<'static, VecDeque<Trace>> {
    TRACES.lock().unwrap_or_else(|e| e.into_inner())
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Lines told so far: every one up to 200, then every 50th.
fn tell(line: &str) {
    static TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = TOLD.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 200 || n.is_multiple_of(50) {
        tracing::warn!("{line}");
        eprintln!("{line}");
    }
}

/// A mapping's command buffer was committed.
pub(crate) fn begin(trace: Trace) {
    if slow().is_none() || trace.cmdbuf == 0 {
        return;
    }
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("mangrove-d3d12 tile mappings watch".into())
            .spawn(watch);
    });
    traces().push_back(trace);
    BEGUN.notify_one();
}

impl Trace {
    /// What it maps and waits for.
    fn what(&self) -> String {
        format!(
            "mapping #{} (queue {:#x}, sparse buffer {:#x}: {} tiles in {} runs onto heap tiles ({} of one page) and {} unmapped{}; the MTL4 queue {} and sets it to {}; the event was at {} when it was encoded)",
            self.number,
            self.d3d12_queue,
            self.buffer,
            self.tiles,
            self.ops,
            self.single,
            self.unmaps,
            if self.no_hazard { ", NO_HAZARD" } else { "" },
            if self.no_hazard {
                "waits for nothing".to_string()
            } else {
                format!("waits for the tiles event to reach {}", self.after)
            },
            self.signal,
            self.event
        )
    }

    /// Where the event shows it to be, with the event at `value` now.
    fn state(&self, value: u64) -> String {
        let seen = |at: Option<Duration>| {
            at.map_or_else(
                || "at a time not seen".to_string(),
                |d| format!("{:.0} ms after the commit", ms(d)),
            )
        };
        if value >= self.signal {
            format!(
                "the event is at {value}: the MTL4 queue has mapped ({}), the command buffer's wait for {} has not let it go on",
                seen(self.reached_signal),
                self.signal
            )
        } else if self.no_hazard || value >= self.after {
            format!(
                "the event is at {value}: {}, the MTL4 queue has not mapped and set it to {} yet",
                if self.no_hazard {
                    "it waits for nothing".to_string()
                } else {
                    format!(
                        "the command buffer signalled {} ({})",
                        self.after,
                        seen(self.reached_after)
                    )
                },
                self.signal
            )
        } else {
            format!(
                "the event is at {value}: the command buffer has not signalled {} yet (it does behind the work before it)",
                self.after
            )
        }
    }
}

/// The thread: notes when the event reaches each watched mapping's values,
/// and tells a mapping that is slow at the head of the queue.
fn watch() {
    let Some(slow) = slow() else { return };
    loop {
        // (Our queue, its calls) of the mappings old enough to watch.
        let watched = {
            let mut t = traces();
            loop {
                match t.front().map(|f| f.committed.elapsed()) {
                    None => t = BEGUN.wait(t).unwrap_or_else(|e| e.into_inner()),
                    Some(age) if age < WATCH_AFTER => {
                        t = BEGUN
                            .wait_timeout(t, WATCH_AFTER - age)
                            .unwrap_or_else(|e| e.into_inner())
                            .0;
                    }
                    Some(_) => break,
                }
            }
            t.front().map(|f| (f.queue, f.api))
        };
        let Some((queue, api)) = watched else {
            continue;
        };
        // A unix call: outside the lock.
        let value = api.reached(queue);
        let line = {
            let mut t = traces();
            for x in t.iter_mut().filter(|x| x.queue == queue) {
                let age = x.committed.elapsed();
                if x.reached_after.is_none() && !x.no_hazard && value >= x.after {
                    x.reached_after = Some(age);
                }
                if x.reached_signal.is_none() && value >= x.signal {
                    x.reached_signal = Some(age);
                }
            }
            let behind = t.len().saturating_sub(1);
            // Behind work that runs it is not slow: only at the head.
            let done = submit::done_seq();
            if let Some(f) = t.front_mut()
                && f.head.is_none()
                && done + 1 >= f.seq
            {
                f.head = Some(Instant::now());
            }
            t.front_mut()
                .filter(|f| !f.told && f.head.is_some_and(|h| h.elapsed() >= slow))
                .map(|f| {
                    f.told = true;
                    format!(
                        "mangrove-d3d12: tile mappings: {} is not done {:.0} ms after its commit, at the head of the queue for {:.0} ms of them: {}; {} mappings behind it; before its commit: {}",
                        f.what(),
                        ms(f.committed.elapsed()),
                        ms(f.head.map_or(Duration::ZERO, |h| h.elapsed())),
                        f.state(value),
                        behind,
                        f.before
                    )
                })
        };
        if let Some(line) = line {
            // The command buffers in flight now: outside our lock (the
            // stall report takes them the other way round).
            tell(&format!(
                "{line}\n  in flight now: {}",
                submit::flight_lines(6)
            ));
            probe();
        }
        std::thread::sleep(EVERY);
    }
}

/// Mappings done since the last [`times`]: how many, their time at the head
/// of the queue in all and at most (microseconds), and how many were slow.
static TIMES: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Mappings done since the last call: how many, the milliseconds each was
/// at the head of the queue (from its commit, or from when the command
/// buffer before it was done, to its end) on average and at most, and how
/// many of them took [`slow`] or more.
pub(crate) fn times() -> (u64, f64, f64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [n, sum, most, slow] = [0, 1, 2, 3].map(|i| TIMES[i].swap(0, Relaxed));
    (
        n,
        if n == 0 {
            0.0
        } else {
            sum as f64 / 1e3 / n as f64
        },
        most as f64 / 1e3,
        slow,
    )
}

/// A mapping was waited for on the CPU for `took` (`MANGROVE_D3D12_TILES_CPU_WAIT=1`;
/// `reached`: the event got there): counted with the others, and told with
/// `what` if it was slow or was given up.
pub(crate) fn waited_on_cpu(took: Duration, reached: bool, what: &str) {
    let Some(slow) = slow() else { return };
    {
        use std::sync::atomic::Ordering::Relaxed;
        let us = took.as_micros() as u64;
        TIMES[0].fetch_add(1, Relaxed);
        TIMES[1].fetch_add(us, Relaxed);
        TIMES[2].fetch_max(us, Relaxed);
        TIMES[3].fetch_add(u64::from(took >= slow), Relaxed);
    }
    if took >= slow || !reached {
        tell(&format!(
            "mangrove-d3d12: tile mappings: a mapping waited for on the CPU took {:.1} ms{} ({what})",
            ms(took),
            if reached {
                ""
            } else {
                " and was GIVEN UP: the work after it goes on without it"
            }
        ));
        probe();
    }
}

/// While a mapping is slow: a command buffer on a Metal queue of its own
/// (four bytes filled in a buffer of its own; nothing of ours waits for it
/// and it waits for nothing), timed on a thread of its own, which tells how
/// long the GPU took for it. Within a millisecond or so, the GPU and its
/// driver run work and only our queue waits (on the tiles event); as slow
/// as the mapping, the GPU or its driver holds everything up, whatever the
/// mapping waits for. One at a time.
fn probe() {
    static BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    use std::sync::atomic::Ordering::AcqRel;
    if BUSY.swap(true, AcqRel) {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("mangrove-d3d12 tile mappings probe".into())
        .spawn(|| {
            let line = match probed() {
                Some((took, gpu, completed)) => format!(
                    "mangrove-d3d12: tile mappings: meanwhile a command buffer on a queue of its own (a fill of four bytes) took {:.1} ms from its commit to its end seen, {:.2} ms of them on the GPU (the rest before the GPU started it or before we were told){}",
                    ms(took),
                    ms(gpu),
                    if completed { "" } else { " and FAILED" }
                ),
                None => "mangrove-d3d12: tile mappings: no command buffer on a queue of its own could be made to compare".to_string(),
            };
            tell(&line);
            BUSY.store(false, std::sync::atomic::Ordering::Release);
        });
    if spawned.is_err() {
        BUSY.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// [`probe`]'s command buffer: how long it took from its commit until it
/// was seen done, its GPU time, and whether it completed.
fn probed() -> Option<(Duration, Duration, bool)> {
    use mangrove_metal::render::Chain;
    use mangrove_metal::{CmdBase, CmdFillBuffer, CommandBufferStatus, blit};
    let gpu = crate::gpu()?;
    let wm = gpu.wm;
    // The queue and the buffer, made once and kept.
    static OWN: OnceLock<Option<(Handle, Handle)>> = OnceLock::new();
    let (queue, buffer) = (*OWN.get_or_init(|| {
        // SAFETY: winemetal calls on our device.
        let queue = unsafe { (wm.MTLDevice_newCommandQueue)(gpu.device, 4) };
        let buffer = wm
            .new_buffer(gpu.device, 16, mangrove_metal::STORAGE_PRIVATE)
            .map(|(b, _, _)| b)?;
        (queue != 0).then_some((queue, buffer))
    }))?;
    let _encoding = mangrove_metal::encoding::enter();
    // SAFETY: winemetal calls on our own queue, its new command buffer and
    // encoder; the chain lives until `encodeCommands` returns; the pool
    // holds the autoreleased command buffer until it is done.
    unsafe {
        let pool = (wm.NSAutoreleasePool_alloc_init)();
        let cmdbuf = (wm.MTLCommandQueue_commandBuffer)(queue);
        if cmdbuf == 0 {
            (wm.NSObject_release)(pool);
            return None;
        }
        let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
        let mut c = Chain::default();
        c.push(CmdFillBuffer {
            base: CmdBase::new(blit::FILL_BUFFER),
            buffer,
            offset: 0,
            length: 4,
            value: 0,
        });
        if let Some(head) = c.link() {
            (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head);
        }
        (wm.MTLCommandEncoder_endEncoding)(encoder);
        let committed = Instant::now();
        (wm.MTLCommandBuffer_commit)(cmdbuf);
        (wm.MTLCommandBuffer_waitUntilCompleted)(cmdbuf);
        let took = committed.elapsed();
        let gpu = Duration::from_nanos(
            (wm.MTLCommandBuffer_property)(cmdbuf, mangrove_metal::property::GPU_END_TIME)
                .saturating_sub((wm.MTLCommandBuffer_property)(
                    cmdbuf,
                    mangrove_metal::property::GPU_START_TIME,
                )),
        );
        let completed = (wm.MTLCommandBuffer_status)(cmdbuf) == CommandBufferStatus::Completed;
        (wm.NSObject_release)(pool);
        Some((took, gpu, completed))
    }
}

/// The command buffer `cmdbuf` of a mapping is done: it was at the head of
/// the queue for `head`, took `own` of the GPU's time (its part no command
/// buffer before it covered), `gpu` from its GPU start to its GPU end, and
/// was committed at `committed`. A slow one is told with its times.
pub(crate) fn finished(
    cmdbuf: Handle,
    head: Duration,
    own: Duration,
    gpu: Duration,
    committed: Instant,
    completed: bool,
) {
    let Some(slow) = slow() else { return };
    {
        use std::sync::atomic::Ordering::Relaxed;
        let us = head.as_micros() as u64;
        TIMES[0].fetch_add(1, Relaxed);
        TIMES[1].fetch_add(us, Relaxed);
        TIMES[2].fetch_max(us, Relaxed);
        TIMES[3].fetch_add(u64::from(head >= slow), Relaxed);
    }
    let trace = {
        let mut t = traces();
        let Some(at) = t.iter().position(|x| x.cmdbuf == cmdbuf) else {
            return;
        };
        t.remove(at)
    };
    let Some(trace) = trace else { return };
    if !(trace.told || head >= slow || own >= slow) {
        return;
    }
    let total = committed.elapsed();
    let seen = |at: Option<Duration>| {
        at.map_or_else(
            || format!("not seen (it was there by {:.0} ms)", ms(total)),
            |d| format!("seen at {:.0} ms", ms(d)),
        )
    };
    tell(&format!(
        "mangrove-d3d12: tile mappings: {} took {:.1} ms from its commit to its end, {:.1} ms of them at the head of the queue{}: on the GPU from {:.1} ms ({:.1} ms there, {:.1} ms of them its own); the event at {}: {}; at {}: {}; before its commit: {}",
        trace.what(),
        ms(total),
        ms(head),
        if completed {
            ""
        } else {
            " (its command buffer FAILED)"
        },
        ms(total.saturating_sub(gpu)),
        ms(gpu),
        ms(own),
        trace.after,
        if trace.no_hazard {
            "not waited for".to_string()
        } else {
            seen(trace.reached_after)
        },
        trace.signal,
        seen(trace.reached_signal),
        trace.before
    ));
}

/// For the stall report: the mappings in flight and where the event is.
pub(crate) fn stall_lines() -> String {
    let (first, count) = {
        let t = traces();
        (t.front().map(|f| (f.queue, f.api)), t.len())
    };
    let Some((queue, api)) = first else {
        return "\n  tile mappings in flight: none".to_string();
    };
    let value = api.reached(queue);
    let t = traces();
    let mut text = format!("\n  tile mappings in flight: {count}, the tiles event is at {value}");
    for x in t.iter().take(4) {
        text += &format!(
            "\n    {}, committed {:.1} s ago: {}",
            x.what(),
            x.committed.elapsed().as_secs_f64(),
            x.state(value)
        );
    }
    if t.len() > 4 {
        text += &format!("\n    and {} more", t.len() - 4);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(no_hazard: bool) -> Trace {
        Trace {
            number: 7,
            cmdbuf: 1,
            d3d12_queue: 0x10,
            queue: 2,
            api: super::super::tests::Stub::new(),
            buffer: 3,
            tiles: 5,
            ops: 4,
            single: 3,
            unmaps: 1,
            no_hazard,
            after: 21,
            signal: 22,
            event: 20,
            before: submit::Flight {
                in_flight: 2,
                committed: 9,
                done: 7,
                since_commit: Some(Duration::from_millis(3700)),
            },
            committed: Instant::now(),
            reached_after: Some(Duration::from_millis(40)),
            reached_signal: None,
            seq: 10,
            head: None,
            told: false,
        }
    }

    /// The event's value says which wait a slow mapping is in.
    #[test]
    fn the_events_value_names_the_wait() {
        let t = trace(false);
        assert!(
            t.state(20).contains("has not signalled 21 yet"),
            "{}",
            t.state(20)
        );
        assert!(
            t.state(21)
                .contains("signalled 21 (40 ms after the commit), the MTL4 queue has not mapped"),
            "{}",
            t.state(21)
        );
        assert!(
            t.state(22).contains(
                "the MTL4 queue has mapped (at a time not seen), the command buffer's wait for 22"
            ),
            "{}",
            t.state(22)
        );
        let n = trace(true);
        assert!(
            n.state(20)
                .contains("it waits for nothing, the MTL4 queue has not mapped"),
            "{}",
            n.state(20)
        );
        let what = t.what();
        assert!(
            what.contains("mapping #7")
                && what
                    .contains("5 tiles in 4 runs onto heap tiles (3 of one page) and 1 unmapped"),
            "{what}"
        );
        assert!(
            what.contains(
                "waits for the tiles event to reach 21 and sets it to 22; the event was at 20"
            ),
            "{what}"
        );
        assert!(t.before.to_string().contains("2 command buffers in flight (the last committed #9, the last done #7), the last commit 3700.0 ms before"), "{}", t.before);
    }

    /// The comparison command buffer runs on a queue of its own.
    #[test]
    fn the_probe_runs_beside_our_queue() {
        if crate::gpu().is_none() {
            eprintln!("no Metal device: skipped");
            return;
        }
        let (took, gpu, completed) = probed().expect("a command buffer on a queue of its own");
        eprintln!(
            "the probe took {:.2} ms, {:.3} ms on the GPU",
            ms(took),
            ms(gpu)
        );
        assert!(gpu <= took);
        assert!(completed);
        assert!(took < Duration::from_secs(2), "{took:?}");
    }
}
