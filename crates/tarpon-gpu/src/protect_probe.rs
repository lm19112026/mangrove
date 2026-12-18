//! Protect probe (`TARPON_PROTECT_PROBE=1` or `=2`, off by default; counting only).
//!
//! The refresh's guard pass makes about 240 one-page `VirtualProtect` calls a
//! frame, and a call takes 0.1 ms in one session and 0.5 ms (up to 90 ms) in
//! another. This probe times every call (the call itself, not the wait for
//! our protect-syscall lock), buckets the time by duration and by the kind of
//! the calling thread, and for each call of 1 ms or more counts what ran at
//! the same time:
//! - (a) one of our write-fault handlers;
//! - (b) an `ExecuteCommandLists` of ours (`tarpon-launch`, or the landing's
//!   own launch);
//! - (c) a park hold (`parkheld::in_air`);
//! - (d) another of our `VirtualQuery` / `GetWriteWatch` calls;
//! - (e) the page's kind: soft, a runtime view, or plain.
//!
//! "At the same time" means at the call's start or its end. One line per
//! frame report ([`log`]) carries the buckets, the shares and the three
//! longest calls. Nothing here changes what the process does; with the switch
//! off every entry point is one `OnceLock` read.
//!
//! `TARPON_PROTECT_PROBE=2` (probe v2) adds, on top of all of the above:
//! - (f) the page kind of every call, so the line gives the base rate per
//!   kind and duration bucket;
//! - (g) the QPC start and end (the timeline's clock) of up to 8 calls of
//!   10 ms or more per report, chosen evenly over the report's window;
//! - (h) our Mach VM calls, (i) ray-tracing unix calls and (j) xmem map and
//!   unmap calls in progress, counted in the unix library's shared counters
//!   (`tarpon_metal::protprobe`), because the three live in other DLLs;
//! - the thread's CPU time against the call's wall time for every call of
//!   1 ms or more (CPU well below wall: blocked; CPU near wall: busy in the
//!   syscall or Rosetta);
//! - a leaf sampler: while a call of the `tarpon-ledger` thread runs 5 ms or
//!   more, a watcher thread on the unix side stops that one thread for
//!   microseconds, up to 3 times per call, and reads its leaf and callers
//!   (`tarponmsc-unix`'s `protprobe`). The report counts the leaf symbols
//!   and the share in a mutex wait, in `mprotect` on a CPU, in `mprotect`
//!   waiting in the kernel, and elsewhere; for a mutex wait it also names
//!   the likely holders (other threads inside `ntdll.so`'s `virtual.c`
//!   functions, as `leaf<-function`).
//!   A whole-process `sample` is not used: it stalls the game.

#![cfg_attr(not(windows), allow(dead_code))]
use std::cell::Cell;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

/// The probe's version: 0 off, 1 (`TARPON_PROTECT_PROBE=1`) the timing and
/// the flags, 2 (`=2`) with the page kinds, the timestamps, the shared
/// counters, CPU against wall time and the leaf sampler.
pub(crate) fn mode() -> u8 {
    #[cfg(test)]
    {
        let forced = TEST_MODE.load(Ordering::SeqCst);
        if forced != NO_TEST_MODE {
            return forced;
        }
    }
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var_os("TARPON_PROTECT_PROBE") {
            Some(v) if v == "2" => 2,
            v if crate::switch::value_is_on(v.as_deref()) => 1,
            _ => 0,
        };
        if mode > 0 {
            tracing::info!("timing every guard VirtualProtect (TARPON_PROTECT_PROBE={mode})");
        }
        mode
    })
}

/// Whether the probe is on (`TARPON_PROTECT_PROBE=1` or `=2`).
pub(crate) fn on() -> bool {
    mode() >= 1
}

/// Whether probe v2 is on (`TARPON_PROTECT_PROBE=2`).
pub(crate) fn v2() -> bool {
    mode() >= 2
}

/// Tests force the mode for the whole process (they run one at a time).
#[cfg(test)]
static TEST_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(NO_TEST_MODE);
#[cfg(test)]
const NO_TEST_MODE: u8 = 255;

/// Duration buckets: below 0.1 ms, below 1 ms, below 10 ms, 10 ms and more.
pub(crate) const BUCKETS: usize = 4;
const BUCKET_NAMES: [&str; BUCKETS] = ["<0.1", "<1", "<10", ">=10"];

/// The bucket of a call that took `ns` nanoseconds.
pub(crate) fn bucket(ns: u64) -> usize {
    match ns {
        0..100_000 => 0,
        100_000..1_000_000 => 1,
        1_000_000..10_000_000 => 2,
        _ => 3,
    }
}

/// The kinds of calling thread.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// `tarpon-ledger`, the ledger helper that runs the refreshes.
    Ledger = 0,
    /// `tarpon-launch`.
    Launch = 1,
    /// A flight's own thread (`tarpon-flight*`).
    Flight = 2,
    /// Preparation, sync, translate and submit threads.
    Prep = 3,
    /// Any other thread of ours with a name.
    Other = 4,
    /// Unnamed threads (the title's, and the landing when it runs on one).
    Title = 5,
}
pub(crate) const KINDS: usize = 6;
const KIND_NAMES: [&str; KINDS] = [
    "ledger",
    "launch",
    "flight",
    "prep/sync",
    "other",
    "title/unnamed",
];

/// The kind a thread named `name` has.
pub(crate) fn kind_of(name: Option<&str>) -> Kind {
    match name {
        None | Some("main") => Kind::Title,
        Some("tarpon-ledger") => Kind::Ledger,
        Some("tarpon-launch") => Kind::Launch,
        Some(n) if n.starts_with("tarpon-flight") => Kind::Flight,
        Some(n)
            if [
                "tarpon-prep",
                "tarpon-sync",
                "tarpon-translate",
                "tarpon-submit",
            ]
            .iter()
            .any(|p| n.starts_with(p)) =>
        {
            Kind::Prep
        }
        Some(_) => Kind::Other,
    }
}

thread_local! {
    static KIND: Cell<Option<Kind>> = const { Cell::new(None) };
}

/// The calling thread's kind (looked up once per thread).
pub(crate) fn this_kind() -> Kind {
    KIND.with(|k| {
        k.get().unwrap_or_else(|| {
            let kind = kind_of(std::thread::current().name());
            k.set(Some(kind));
            kind
        })
    })
}

/// What runs now, by kind of activity.
#[derive(Default)]
pub(crate) struct Live {
    faults: AtomicU32,
    execute: AtomicU32,
    vm: AtomicU32,
}

/// What ran at the same time as a call: the counts (a), (b), (d) and the
/// park holds (c), and with probe v2 the shared (h) Mach VM calls, (i)
/// ray-tracing unix calls and (j) xmem map calls.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Sample {
    pub faults: u32,
    pub execute: u32,
    pub park: u64,
    pub vm: u32,
    pub mach: u32,
    pub rt: u32,
    pub xmem: u32,
}

impl Sample {
    /// What ran in either of two samples.
    pub(crate) fn either(self, other: Sample) -> Sample {
        Sample {
            faults: self.faults.max(other.faults),
            execute: self.execute.max(other.execute),
            park: self.park.max(other.park),
            vm: self.vm.max(other.vm),
            mach: self.mach.max(other.mach),
            rt: self.rt.max(other.rt),
            xmem: self.xmem.max(other.xmem),
        }
    }
    fn any(self) -> bool {
        self.faults > 0
            || self.execute > 0
            || self.park > 0
            || self.vm > 0
            || self.mach > 0
            || self.rt > 0
            || self.xmem > 0
    }
    /// With the shared counters' values (Mach, ray tracing, xmem).
    pub(crate) fn with_shared(self, shared: [u32; 3]) -> Sample {
        Sample {
            mach: shared[0],
            rt: shared[1],
            xmem: shared[2],
            ..self
        }
    }
}

impl Live {
    const fn new() -> Self {
        Self {
            faults: AtomicU32::new(0),
            execute: AtomicU32::new(0),
            vm: AtomicU32::new(0),
        }
    }
    pub(crate) fn sample(&self, park: u64) -> Sample {
        Sample {
            faults: self.faults.load(Ordering::Relaxed),
            execute: self.execute.load(Ordering::Relaxed),
            park,
            vm: self.vm.load(Ordering::Relaxed),
            ..Sample::default()
        }
    }
}

static LIVE: Live = Live::new();

/// Counts an activity while it lives.
pub(crate) struct Active(Option<&'static AtomicU32>);

impl Active {
    fn begin(counter: &'static AtomicU32) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        Self(Some(counter))
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        if let Some(c) = self.0 {
            c.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Around one of our write-fault handlers.
pub(crate) fn fault() -> Active {
    if on() {
        Active::begin(&LIVE.faults)
    } else {
        Active(None)
    }
}

/// Around an `ExecuteCommandLists` of ours.
pub(crate) fn execute() -> Active {
    if on() {
        Active::begin(&LIVE.execute)
    } else {
        Active(None)
    }
}

/// Around one of our `VirtualQuery` / `GetWriteWatch` calls.
pub(crate) fn vm_call() -> Active {
    if on() {
        Active::begin(&LIVE.vm)
    } else {
        Active(None)
    }
}

/// The unix library's shared counters (probe v2).
fn shared() -> Option<&'static tarpon_metal::protprobe::Counters> {
    if v2() {
        tarpon_metal::protprobe::shared_counters()
    } else {
        None
    }
}

/// Around one of our Mach VM calls (probe v2; counted in the shared block).
pub(crate) fn mach() -> tarpon_metal::protprobe::Active {
    shared().map_or(tarpon_metal::protprobe::Active::none(), |c| {
        tarpon_metal::protprobe::Active::begin(&c.mach)
    })
}

/// Around one of our ray-tracing calls (probe v2).
pub(crate) fn rt() -> tarpon_metal::protprobe::Active {
    shared().map_or(tarpon_metal::protprobe::Active::none(), |c| {
        tarpon_metal::protprobe::Active::begin(&c.rt)
    })
}

/// What is running now, with the shared counters when probe v2 is on.
fn sample_now(park: u64) -> Sample {
    let s = LIVE.sample(park);
    match shared() {
        Some(c) => s.with_shared(c.sample()),
        None => s,
    }
}

/// The kind of page a call guarded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PageKind {
    Soft = 0,
    View = 1,
    Plain = 2,
}
const PAGE_NAMES: [&str; 3] = ["soft", "view", "plain"];

/// One slow call, kept for the longest-three list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Slow {
    pub ns: u64,
    pub kind: Kind,
    pub with: Sample,
    pub page: PageKind,
}

/// The slow calls' buckets (1-10 ms, 10 ms and more).
const SLOW: usize = 2;
/// How many `with` flags there are: (a) fault, (b) execute, (c) park, (d) VM,
/// (h) Mach, (i) RT, (j) xmem.
const FLAGS: usize = 7;
/// Calls of 10 ms or more whose timestamps one report lists.
pub(crate) const STAMPS: usize = 8;
/// A stop of the sampled thread that takes this long means it was on a CPU.
const ON_CPU_STOP_NS: u64 = 500_000;

/// What one sample of the ledger thread showed, as text.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SampleView {
    /// `thread_info`'s run state (1 running, 3 waiting, ...).
    pub state: u32,
    /// How long stopping the thread took.
    pub stop_ns: u64,
    /// The leaf first, then the callers, as `symbol@image`.
    pub frames: Vec<String>,
}

/// What probe v2 knows of a call beyond its length.
#[derive(Clone, Debug, Default)]
pub(crate) struct Ext {
    /// The call's start in the timeline's QPC milliseconds.
    pub start_ms: f64,
    /// The thread's CPU time over the call, when measured.
    pub cpu_ns: Option<u64>,
    pub samples: Vec<SampleView>,
    /// Holder candidates (`leaf<-ntdll function`, threads).
    pub holders: Vec<(String, u32)>,
}

/// What a sample says the thread was doing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    /// Waiting for a lock (`__psynch_mutexwait`, `pthread_mutex_lock`, ...).
    MutexWait = 0,
    /// In `mprotect` and on a CPU (running, or the stop waited for it).
    MprotectOnCpu = 1,
    /// In `mprotect` and waiting in the kernel.
    MprotectWaiting = 2,
    /// Anywhere else (Rosetta's frames resolve to none).
    Other = 3,
}
const CLASS_NAMES: [&str; 4] = [
    "mutex wait",
    "mprotect on a CPU",
    "mprotect waiting in the kernel",
    "other",
];

/// Whether a frame is a wait for a lock.
pub(crate) fn mutex_frame(frame: &str) -> bool {
    [
        "psynch_mutexwait",
        "pthread_mutex_lock",
        "lock_wait",
        "ulock_wait",
    ]
    .iter()
    .any(|p| frame.contains(p))
}

/// What a sample's frames, run state and stop time say.
pub(crate) fn classify(v: &SampleView) -> Class {
    if v.frames.iter().take(3).any(|f| mutex_frame(f)) {
        Class::MutexWait
    } else if v
        .frames
        .first()
        .is_some_and(|f| f.contains("mprotect") || f.contains("vm_protect"))
    {
        if matches!(v.state, 3 | 4) && v.stop_ns < ON_CPU_STOP_NS {
            Class::MprotectWaiting
        } else {
            Class::MprotectOnCpu
        }
    } else {
        Class::Other
    }
}

/// The share of CPU time in the wall time that counts as busy / blocked.
const BUSY_AT: f64 = 0.8;
const BLOCKED_AT: f64 = 0.2;

/// CPU against wall time of the calls of one slow bucket.
#[derive(Default, Clone, Copy)]
struct CpuStat {
    calls: u64,
    cpu_ns: u64,
    wall_ns: u64,
    /// CPU at least 80 % of wall, in between, at most 20 %.
    busy: u64,
    mixed: u64,
    blocked: u64,
}

/// One call of 10 ms or more, with its timestamps.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stamped {
    pub start_ms: f64,
    pub end_ms: f64,
    pub kind: Kind,
    pub page: PageKind,
    pub with: Sample,
    /// CPU time as a share of the call's wall time, when measured.
    pub cpu_share: Option<f64>,
    /// The first sample's class and leaf, when there was one.
    pub leaf: Option<(Class, String)>,
}

/// What the probe counted since the last report.
#[derive(Default)]
pub(crate) struct Tally {
    calls: [[u64; BUCKETS]; KINDS],
    ns: [u64; KINDS],
    /// Slow calls: all, and with each of the flags non-zero, with none, by page.
    slow: [u64; SLOW],
    with: [[u64; FLAGS]; SLOW],
    alone: [u64; SLOW],
    page: [[u64; 3]; SLOW],
    top: Vec<Slow>,
    /// Probe v2: set once a call came with its extras.
    v2: bool,
    /// Probe v2: all calls by page kind and bucket, and their time.
    page_calls: [[u64; BUCKETS]; 3],
    page_ns: [u64; 3],
    cpu: [CpuStat; SLOW],
    /// Calls with samples, samples taken, by class, by run state (0-5).
    sampled_calls: u64,
    samples: u64,
    class: [u64; 4],
    state: [u64; 6],
    leaves: Vec<(String, u64)>,
    holders: Vec<(String, u64)>,
    surveys: u64,
    /// Calls of 10 ms or more seen, and up to [`STAMPS`] of them kept.
    seen10: u64,
    stamps: Vec<Stamped>,
    rng: u64,
}

fn bump(list: &mut Vec<(String, u64)>, name: &str, by: u64) {
    if let Some(e) = list.iter_mut().find(|e| e.0 == name) {
        e.1 += by;
    } else {
        list.push((name.to_string(), by));
    }
}

impl Tally {
    /// Records one call. `sample` and `page` are asked for only when the call
    /// took 1 ms or more.
    pub(crate) fn record(
        &mut self,
        kind: Kind,
        ns: u64,
        sample: impl FnOnce() -> Sample,
        page: impl FnOnce() -> PageKind,
    ) {
        self.record_inner(kind, ns, sample, page, None::<fn() -> Ext>);
    }

    /// Records one call with probe v2's extras: the page kind is counted for
    /// every call, `ext` is asked for only when the call took 1 ms or more.
    pub(crate) fn record_ext(
        &mut self,
        kind: Kind,
        ns: u64,
        sample: impl FnOnce() -> Sample,
        page: impl FnOnce() -> PageKind,
        ext: impl FnOnce() -> Ext,
    ) {
        self.record_inner(kind, ns, sample, page, Some(ext));
    }

    fn record_inner<E: FnOnce() -> Ext>(
        &mut self,
        kind: Kind,
        ns: u64,
        sample: impl FnOnce() -> Sample,
        page: impl FnOnce() -> PageKind,
        ext: Option<E>,
    ) {
        let b = bucket(ns);
        self.calls[kind as usize][b] += 1;
        self.ns[kind as usize] += ns;
        let mut page = Some(page);
        let mut known_page = None;
        if ext.is_some() {
            let pk = page.take().map_or(PageKind::Plain, |p| p());
            self.v2 = true;
            self.page_calls[pk as usize][b] += 1;
            self.page_ns[pk as usize] += ns;
            known_page = Some(pk);
        }
        if b < 2 {
            return;
        }
        let with = sample();
        let page = known_page.unwrap_or_else(|| page.take().map_or(PageKind::Plain, |p| p()));
        let s = b - 2;
        self.slow[s] += 1;
        for (i, hit) in [
            with.faults > 0,
            with.execute > 0,
            with.park > 0,
            with.vm > 0,
            with.mach > 0,
            with.rt > 0,
            with.xmem > 0,
        ]
        .into_iter()
        .enumerate()
        {
            self.with[s][i] += u64::from(hit);
        }
        self.alone[s] += u64::from(!with.any());
        self.page[s][page as usize] += 1;
        self.top.push(Slow {
            ns,
            kind,
            with,
            page,
        });
        self.top.sort_by_key(|a| std::cmp::Reverse(a.ns));
        self.top.truncate(3);
        if let Some(ext) = ext {
            self.record_slow_ext(kind, ns, s, with, page, ext());
        }
    }

    fn record_slow_ext(
        &mut self,
        kind: Kind,
        ns: u64,
        s: usize,
        with: Sample,
        page: PageKind,
        e: Ext,
    ) {
        let mut cpu_share = None;
        if let Some(cpu) = e.cpu_ns {
            let c = &mut self.cpu[s];
            let ratio = cpu as f64 / ns.max(1) as f64;
            c.calls += 1;
            c.cpu_ns += cpu;
            c.wall_ns += ns;
            if ratio >= BUSY_AT {
                c.busy += 1;
            } else if ratio <= BLOCKED_AT {
                c.blocked += 1;
            } else {
                c.mixed += 1;
            }
            cpu_share = Some(ratio);
        }
        let mut first = None;
        if !e.samples.is_empty() {
            self.sampled_calls += 1;
        }
        for v in &e.samples {
            self.samples += 1;
            let class = classify(v);
            self.class[class as usize] += 1;
            self.state[(v.state as usize).min(5)] += 1;
            let leaf = v.frames.first().map_or("?", String::as_str);
            bump(&mut self.leaves, leaf, 1);
            first.get_or_insert((class, leaf.to_string()));
        }
        if !e.holders.is_empty() {
            self.surveys += 1;
        }
        for (name, n) in &e.holders {
            bump(&mut self.holders, name, u64::from(*n));
        }
        if s == 1 {
            let stamp = Stamped {
                start_ms: e.start_ms,
                end_ms: e.start_ms + ns as f64 / 1e6,
                kind,
                page,
                with,
                cpu_share,
                leaf: first,
            };
            self.seen10 += 1;
            if self.stamps.len() < STAMPS {
                self.stamps.push(stamp);
            } else {
                // Reservoir: every call of the report is equally likely to stay.
                self.rng = self
                    .rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let j = (self.rng >> 33) % self.seen10;
                if (j as usize) < STAMPS {
                    self.stamps[j as usize] = stamp;
                }
            }
        }
    }

    /// The report lines over `frames` frames, and the tally cleared; empty
    /// when no call was timed. The first is probe v1's line, with the
    /// shared counters' shares added when v2 ran; probe v2 adds up to three.
    pub(crate) fn take_lines(&mut self, frames: f64) -> Vec<String> {
        let all: u64 = self.calls.iter().flatten().sum();
        if all == 0 {
            return Vec::new();
        }
        let mut t = std::mem::take(self);
        let mut lines = vec![t.main_line(frames, all)];
        if t.v2 {
            lines.push(t.pages_line(frames));
            lines.push(t.sampler_line(frames));
            if let Some(l) = t.stamps_line() {
                lines.push(l);
            }
        }
        lines
    }

    /// The report lines without clearing the tally (tests).
    #[cfg(test)]
    fn clone_lines(&mut self, frames: f64) -> Vec<String> {
        let all: u64 = self.calls.iter().flatten().sum();
        let mut lines = vec![self.main_line(frames, all)];
        if self.v2 {
            lines.push(self.pages_line(frames));
            lines.push(self.sampler_line(frames));
            lines.extend(self.stamps_line());
        }
        lines
    }

    /// The report line over `frames` frames, and the tally cleared; `None`
    /// when no call was timed.
    #[cfg(test)]
    pub(crate) fn take_line(&mut self, frames: f64) -> Option<String> {
        self.take_lines(frames).into_iter().next()
    }

    fn main_line(&mut self, frames: f64, all: u64) -> String {
        let t = &*self;
        let per = |n: u64| n as f64 / frames;
        let kinds: Vec<String> = (0..KINDS)
            .filter(|&k| t.calls[k].iter().sum::<u64>() > 0)
            .map(|k| {
                let c = &t.calls[k];
                let buckets: Vec<String> = (0..BUCKETS)
                    .map(|b| format!("{} {:.1}", BUCKET_NAMES[b], per(c[b])))
                    .collect();
                format!(
                    "{} {:.1} ms [{}]",
                    KIND_NAMES[k],
                    t.ns[k] as f64 / frames / 1e6,
                    buckets.join(", ")
                )
            })
            .collect();
        let slow: Vec<String> = ["1-10 ms", ">=10 ms"]
            .iter()
            .enumerate()
            .filter(|&(s, _)| t.slow[s] > 0)
            .map(|(s, name)| {
                let n = t.slow[s] as f64;
                let pct = |v: u64| 100.0 * v as f64 / n;
                let extra = if t.v2 {
                    format!(
                        ", with Mach VM call {:.0}%, with RT unix call {:.0}%, with xmem map {:.0}%",
                        pct(t.with[s][4]),
                        pct(t.with[s][5]),
                        pct(t.with[s][6]),
                    )
                } else {
                    String::new()
                };
                format!(
                    "{name}: {} calls, with fault handler {:.0}%, with ExecuteCommandLists {:.0}%, \
                     with park hold {:.0}%, with our VM call {:.0}%{extra}, with none {:.0}%; pages soft {}, view {}, plain {}",
                    t.slow[s],
                    pct(t.with[s][0]),
                    pct(t.with[s][1]),
                    pct(t.with[s][2]),
                    pct(t.with[s][3]),
                    pct(t.alone[s]),
                    t.page[s][0],
                    t.page[s][1],
                    t.page[s][2],
                )
            })
            .collect();
        let top: Vec<String> = t
            .top
            .iter()
            .map(|c| {
                let extra = if t.v2 {
                    format!(
                        ", mach {}, rt {}, xmem {}",
                        c.with.mach, c.with.rt, c.with.xmem
                    )
                } else {
                    String::new()
                };
                format!(
                    "{:.1} ms {} (faults {}, execute {}, park {}, vm {}{extra}, {} page)",
                    c.ns as f64 / 1e6,
                    KIND_NAMES[c.kind as usize],
                    c.with.faults,
                    c.with.execute,
                    c.with.park,
                    c.with.vm,
                    PAGE_NAMES[c.page as usize],
                )
            })
            .collect();
        format!(
            "protect probe per frame: {:.0} VirtualProtect calls; by thread kind: {}; calls of 1 ms or more: {}; \
             longest three: {} (TARPON_PROTECT_PROBE={})",
            per(all),
            kinds.join("; "),
            if slow.is_empty() {
                "none".into()
            } else {
                slow.join("; ")
            },
            if top.is_empty() {
                "none".into()
            } else {
                top.join("; ")
            },
            if self.v2 { 2 } else { 1 },
        )
    }

    /// (f): every call by page kind and duration bucket.
    fn pages_line(&self, frames: f64) -> String {
        let per = |n: u64| n as f64 / frames;
        let kinds: Vec<String> = (0..3)
            .map(|k| {
                let c = &self.page_calls[k];
                let buckets: Vec<String> = (0..BUCKETS)
                    .map(|b| format!("{} {:.1}", BUCKET_NAMES[b], per(c[b])))
                    .collect();
                format!(
                    "{} {:.1} calls, {:.1} ms [{}]",
                    PAGE_NAMES[k],
                    per(c.iter().sum()),
                    self.page_ns[k] as f64 / frames / 1e6,
                    buckets.join(", ")
                )
            })
            .collect();
        format!(
            "protect probe v2 page kinds, all calls per frame: {} (TARPON_PROTECT_PROBE=2)",
            kinds.join("; ")
        )
    }

    /// CPU against wall time, the samples and the holders.
    fn sampler_line(&self, frames: f64) -> String {
        let per = |n: u64| n as f64 / frames;
        let cpu: Vec<String> = ["1-10 ms", ">=10 ms"]
            .iter()
            .enumerate()
            .filter(|&(s, _)| self.cpu[s].calls > 0)
            .map(|(s, name)| {
                let c = &self.cpu[s];
                format!(
                    "{name}: {} calls, CPU {:.0}% of wall (busy {}, mixed {}, blocked {})",
                    c.calls,
                    100.0 * c.cpu_ns as f64 / c.wall_ns.max(1) as f64,
                    c.busy,
                    c.mixed,
                    c.blocked
                )
            })
            .collect();
        let samples = if self.samples == 0 {
            "no samples".to_string()
        } else {
            let n = self.samples as f64;
            let classes: Vec<String> = (0..4)
                .map(|i| {
                    format!(
                        "{} {:.0}%",
                        CLASS_NAMES[i],
                        100.0 * self.class[i] as f64 / n
                    )
                })
                .collect();
            let mut leaves = self.leaves.clone();
            leaves.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let leaves: Vec<String> = leaves
                .iter()
                .take(8)
                .map(|(name, c)| format!("{name} {:.2}", per(*c)))
                .collect();
            format!(
                "{} samples on {} calls ({:.1} per frame): {}; leaves per frame: {}; run state running {}, waiting {}, other {}",
                self.samples,
                self.sampled_calls,
                per(self.samples),
                classes.join(", "),
                leaves.join(", "),
                self.state[1],
                self.state[3] + self.state[4],
                self.state[0] + self.state[2] + self.state[5],
            )
        };
        let holders = if self.holders.is_empty() {
            "none named".to_string()
        } else {
            let mut h = self.holders.clone();
            h.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            let list: Vec<String> = h
                .iter()
                .take(6)
                .map(|(name, c)| format!("{name} {c}"))
                .collect();
            format!("{} (over {} surveys)", list.join(", "), self.surveys)
        };
        format!(
            "protect probe v2 sampler: thread CPU vs wall: {}; ledger leaf samples: {}; holders at mutex waits (other threads inside ntdll.so virtual.c functions, leaf<-function): {} (TARPON_PROTECT_PROBE=2)",
            if cpu.is_empty() {
                "none".into()
            } else {
                cpu.join("; ")
            },
            samples,
            holders,
        )
    }

    /// (g): up to [`STAMPS`] calls of 10 ms or more with their QPC times.
    fn stamps_line(&mut self) -> Option<String> {
        if self.stamps.is_empty() {
            return None;
        }
        self.stamps
            .sort_by(|a, b| a.start_ms.total_cmp(&b.start_ms));
        let list: Vec<String> = self
            .stamps
            .iter()
            .map(|c| {
                let cpu = c
                    .cpu_share
                    .map_or("cpu n/a".to_string(), |r| format!("cpu {:.0}%", 100.0 * r));
                let leaf = c
                    .leaf
                    .as_ref()
                    .map_or("no sample".to_string(), |(k, l)| format!("{} {l}", CLASS_NAMES[*k as usize]));
                format!(
                    "{:.2}-{:.2} ms qpc ({:.1} ms) {} {} page, {cpu}, {leaf}, faults {} execute {} park {} vm {} mach {} rt {} xmem {}",
                    c.start_ms,
                    c.end_ms,
                    c.end_ms - c.start_ms,
                    KIND_NAMES[c.kind as usize],
                    PAGE_NAMES[c.page as usize],
                    c.with.faults,
                    c.with.execute,
                    c.with.park,
                    c.with.vm,
                    c.with.mach,
                    c.with.rt,
                    c.with.xmem,
                )
            })
            .collect();
        Some(format!(
            "protect probe v2 slow calls (>=10 ms; {} in the report, {} shown, evenly over the window): {} (TARPON_PROTECT_PROBE=2)",
            self.seen10,
            self.stamps.len(),
            list.join("; ")
        ))
    }
}

static TALLY: Mutex<Option<Tally>> = Mutex::new(None);

/// The tally, under its lock.
fn with_tally<R>(f: impl FnOnce(&mut Tally) -> R) -> R {
    let mut g = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Tally::default))
}

/// Times a call of `f` (the `VirtualProtect` of the page `page`) when the
/// probe is on; just calls it when off.
pub(crate) fn timed<T>(page: usize, f: impl FnOnce() -> T) -> T {
    match mode() {
        0 => f(),
        1 => timed_v1(page, f),
        _ => timed_v2(page, f),
    }
}

fn timed_v1<T>(page: usize, f: impl FnOnce() -> T) -> T {
    let kind = this_kind();
    let park = || crate::host::park_hold_in_air();
    let before = LIVE.sample(park());
    let at = std::time::Instant::now();
    let out = f();
    let ns = at.elapsed().as_nanos() as u64;
    with_tally(|t| {
        t.record(
            kind,
            ns,
            || before.either(LIVE.sample(park())),
            || page_kind(page),
        )
    });
    out
}

/// The calling thread's side of the unix sampler (probe v2): the ledger
/// thread brackets its calls with the watcher's slot, the others only read
/// their CPU time.
#[cfg(windows)]
mod unix {
    use std::cell::Cell;
    use tarpon_metal::protprobe as pp;

    #[derive(Clone, Copy)]
    enum Reg {
        Unset,
        /// No unix probe call (an older tarponmsc).
        No,
        /// Brackets the calls with the watcher's slot.
        Slot(u32),
        /// Reads the CPU time only.
        CpuOnly,
    }

    thread_local! {
        static REG: Cell<Reg> = const { Cell::new(Reg::Unset) };
    }

    /// A call begun on this thread.
    pub(super) struct Span {
        slot: Option<u32>,
        cpu0: Option<u64>,
    }

    pub(super) fn begin(ledger: bool) -> Span {
        let reg = match REG.with(Cell::get) {
            Reg::Unset => {
                let reg = if ledger {
                    pp::register(true).map_or(Reg::No, Reg::Slot)
                } else if pp::cpu_now().is_some() {
                    Reg::CpuOnly
                } else {
                    Reg::No
                };
                REG.with(|r| r.set(reg));
                reg
            }
            reg => reg,
        };
        match reg {
            Reg::Slot(s) => Span {
                slot: Some(s),
                cpu0: pp::begin(s),
            },
            Reg::CpuOnly => Span {
                slot: None,
                cpu0: pp::cpu_now(),
            },
            _ => Span {
                slot: None,
                cpu0: None,
            },
        }
    }

    /// What the call's end brings: the CPU time spent, the samples, the
    /// holders.
    pub(super) fn end(span: &Span) -> (Option<u64>, Vec<super::SampleView>, Vec<(String, u32)>) {
        let (cpu1, samples, holders) = match span.slot {
            Some(s) => match pp::end(s) {
                Some(e) => (Some(e.cpu_ns), e.samples, e.holders),
                None => (None, Vec::new(), Vec::new()),
            },
            None if span.cpu0.is_some() => (pp::cpu_now(), Vec::new(), Vec::new()),
            None => (None, Vec::new(), Vec::new()),
        };
        let cpu = cpu1.zip(span.cpu0).map(|(a, b)| a.saturating_sub(b));
        let views = samples
            .iter()
            .map(|s| super::SampleView {
                state: s.state,
                stop_ns: s.suspend_ns,
                frames: (0..s.n_frames as usize)
                    .map(|i| s.frame(i).to_string())
                    .collect(),
            })
            .collect();
        (cpu, views, holders)
    }
}

#[cfg(not(windows))]
mod unix {
    pub(super) struct Span;
    pub(super) fn begin(_ledger: bool) -> Span {
        Span
    }
    pub(super) fn end(_span: &Span) -> (Option<u64>, Vec<super::SampleView>, Vec<(String, u32)>) {
        (None, Vec::new(), Vec::new())
    }
}

fn timed_v2<T>(page: usize, f: impl FnOnce() -> T) -> T {
    let kind = this_kind();
    let park = || crate::host::park_hold_in_air();
    let before = sample_now(park());
    let span = unix::begin(kind == Kind::Ledger);
    let at = std::time::Instant::now();
    let out = f();
    let wall = at.elapsed();
    let ns = wall.as_nanos() as u64;
    let (cpu_ns, samples, holders) = unix::end(&span);
    let after = sample_now(park());
    let pk = page_kind(page);
    with_tally(|t| {
        t.record_ext(
            kind,
            ns,
            || before.either(after),
            || pk,
            || {
                // Placed like the timeline's own events: both clocks read
                // once, the start by its distance from now.
                let (q, now) = (crate::timeline::qpc_ms_now(), std::time::Instant::now());
                Ext {
                    start_ms: crate::timeline::to_qpc(q, now, at),
                    cpu_ns,
                    samples,
                    holders,
                }
            },
        )
    });
    out
}

fn page_kind(page: usize) -> PageKind {
    const PAGE: usize = 4096;
    if crate::soft::any(page * PAGE, (page + 1) * PAGE) {
        PageKind::Soft
    } else if crate::views::region_end(page).is_some() {
        PageKind::View
    } else {
        PageKind::Plain
    }
}

/// The frame report's lines over `frames` frames.
pub(crate) fn log(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let lines = with_tally(|t| t.take_lines(frames));
    for line in lines {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buckets_split_at_the_edges() {
        assert_eq!(bucket(0), 0);
        assert_eq!(bucket(99_999), 0);
        assert_eq!(bucket(100_000), 1);
        assert_eq!(bucket(999_999), 1);
        assert_eq!(bucket(1_000_000), 2);
        assert_eq!(bucket(9_999_999), 2);
        assert_eq!(bucket(10_000_000), 3);
        assert_eq!(bucket(u64::MAX), 3);
    }

    #[test]
    fn thread_kinds_follow_the_names() {
        assert_eq!(kind_of(Some("tarpon-ledger")), Kind::Ledger);
        assert_eq!(kind_of(Some("tarpon-launch")), Kind::Launch);
        assert_eq!(kind_of(Some("tarpon-flight-3")), Kind::Flight);
        assert_eq!(kind_of(Some("tarpon-prep-next")), Kind::Prep);
        assert_eq!(kind_of(Some("tarpon-sync-par")), Kind::Prep);
        assert_eq!(kind_of(Some("tarpon-heap")), Kind::Other);
        assert_eq!(kind_of(None), Kind::Title);
        assert_eq!(kind_of(Some("main")), Kind::Title);
    }

    fn quiet() -> Sample {
        Sample::default()
    }

    #[test]
    fn fast_calls_count_without_sampling() {
        let mut t = Tally::default();
        t.record(
            Kind::Ledger,
            50_000,
            || panic!("sampled"),
            || panic!("asked"),
        );
        t.record(
            Kind::Ledger,
            500_000,
            || panic!("sampled"),
            || panic!("asked"),
        );
        assert_eq!(t.calls[Kind::Ledger as usize], [1, 1, 0, 0]);
        assert_eq!(t.ns[Kind::Ledger as usize], 550_000);
        assert_eq!(t.slow, [0, 0]);
        assert!(t.top.is_empty());
    }

    #[test]
    fn slow_calls_count_what_ran_with_them() {
        let mut t = Tally::default();
        let faults = Sample {
            faults: 2,
            ..quiet()
        };
        let both = Sample {
            execute: 1,
            park: 1,
            ..quiet()
        };
        t.record(Kind::Ledger, 2_000_000, || faults, || PageKind::Plain);
        t.record(Kind::Ledger, 3_000_000, || both, || PageKind::View);
        t.record(Kind::Title, 40_000_000, quiet, || PageKind::Soft);
        assert_eq!(t.slow, [2, 1]);
        assert_eq!(t.with[0], [1, 1, 1, 0, 0, 0, 0]);
        assert_eq!(t.with[1], [0; FLAGS]);
        assert_eq!(t.alone, [0, 1]);
        assert_eq!(t.page[0], [0, 1, 1]);
        assert_eq!(t.page[1], [1, 0, 0]);
        let ns: Vec<u64> = t.top.iter().map(|c| c.ns).collect();
        assert_eq!(ns, [40_000_000, 3_000_000, 2_000_000]);
    }

    #[test]
    fn only_the_three_longest_are_kept() {
        let mut t = Tally::default();
        for ms in [5, 1, 9, 3, 20, 2] {
            t.record(Kind::Ledger, ms * 1_000_000, quiet, || PageKind::Plain);
        }
        let ns: Vec<u64> = t.top.iter().map(|c| c.ns / 1_000_000).collect();
        assert_eq!(ns, [20, 9, 5]);
    }

    #[test]
    fn the_line_reports_and_clears() {
        let mut t = Tally::default();
        assert!(t.take_line(1.0).is_none());
        t.record(Kind::Ledger, 50_000, quiet, || PageKind::Plain);
        t.record(
            Kind::Ledger,
            12_000_000,
            || Sample {
                faults: 1,
                ..quiet()
            },
            || PageKind::Plain,
        );
        let line = t.take_line(2.0).unwrap();
        assert!(line.contains("1 VirtualProtect calls"), "{line}");
        assert!(
            line.contains("ledger 6.0 ms [<0.1 0.5, <1 0.0, <10 0.0, >=10 0.5]"),
            "{line}"
        );
        assert!(
            line.contains(">=10 ms: 1 calls, with fault handler 100%"),
            "{line}"
        );
        assert!(line.contains("12.0 ms ledger (faults 1"), "{line}");
        assert!(t.take_line(2.0).is_none());
    }

    #[test]
    fn activities_count_while_they_live_and_across_threads() {
        static C: AtomicU32 = AtomicU32::new(0);
        let live = Live::new();
        assert_eq!(live.sample(0), Sample::default());
        let a = Active::begin(&C);
        let b = Active::begin(&C);
        assert_eq!(C.load(Ordering::Relaxed), 2);
        drop(a);
        assert_eq!(C.load(Ordering::Relaxed), 1);
        // Held on other threads while this one samples.
        let (up_tx, up_rx) = std::sync::mpsc::channel();
        let (down_tx, down_rx) = std::sync::mpsc::channel::<()>();
        let down_rx = std::sync::Mutex::new(down_rx);
        std::thread::scope(|s| {
            for _ in 0..3 {
                let up = up_tx.clone();
                let down = &down_rx;
                s.spawn(move || {
                    let _on = Active::begin(&C);
                    up.send(()).unwrap();
                    let _ = down.lock().unwrap().recv();
                });
            }
            for _ in 0..3 {
                up_rx.recv().unwrap();
            }
            assert_eq!(C.load(Ordering::Relaxed), 4);
            drop(down_tx);
        });
        assert_eq!(C.load(Ordering::Relaxed), 1);
        drop(b);
        assert_eq!(C.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn samples_combine_start_and_end() {
        let start = Sample {
            faults: 1,
            ..quiet()
        };
        let end = Sample {
            vm: 2,
            park: 1,
            ..quiet()
        };
        let both = start.either(end);
        assert_eq!(
            both,
            Sample {
                faults: 1,
                park: 1,
                vm: 2,
                ..quiet()
            }
        );
        assert!(both.any());
        assert!(!quiet().any());
    }

    #[test]
    fn the_live_counters_show_in_a_sample() {
        let live = Live::new();
        live.faults.fetch_add(1, Ordering::Relaxed);
        live.vm.fetch_add(2, Ordering::Relaxed);
        assert_eq!(
            live.sample(3),
            Sample {
                faults: 1,
                park: 3,
                vm: 2,
                ..quiet()
            }
        );
    }

    /// The tests that force the mode share it and the tally with each other
    /// (process globals): one at a time, so that they also pass when the
    /// tests run in parallel (CI on a real Windows).
    static SERIAL: Mutex<()> = Mutex::new(());

    /// Forces the probe's mode while it lives.
    struct Mode(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
    impl Mode {
        fn set(mode: u8) -> Mode {
            let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            TEST_MODE.store(mode, Ordering::SeqCst);
            with_tally(|t| *t = Tally::default());
            Mode(guard)
        }
    }
    impl Drop for Mode {
        fn drop(&mut self) {
            TEST_MODE.store(NO_TEST_MODE, Ordering::SeqCst);
        }
    }

    fn snapshot<R>(f: impl FnOnce(&Tally) -> R) -> R {
        with_tally(|t| f(t))
    }

    /// A thread of the given name (the probe sorts threads by name).
    fn on_thread<R: Send>(name: &str, f: impl FnOnce() -> R + Send) -> R {
        std::thread::scope(|s| {
            std::thread::Builder::new()
                .name(name.into())
                .spawn_scoped(s, f)
                .unwrap()
                .join()
                .unwrap()
        })
    }

    fn sleeps(ms: u64) -> impl FnOnce() {
        move || std::thread::sleep(std::time::Duration::from_millis(ms))
    }

    /// The unix side needs a tarponmsc with the probe's call (a Wine that
    /// has `protocol 4`). Skipped visibly where there is no Wine, and so no
    /// tarponmsc, to ask (a real Windows); under a Wine without the call the
    /// test fails, as it can run there.
    fn needs_unix_probe() -> bool {
        if !crate::under_wine() {
            crate::skipped_gpu_test("needs Wine's tarponmsc for the probe's unix side: not running under Wine");
            return false;
        }
        assert!(
            tarpon_metal::Msc::get().is_some_and(|m| m.has_protprobe()),
            "this Wine's tarponmsc has no protect probe call (needs the wine-tiles-protprobe2 clone)"
        );
        true
    }

    fn ext(start_ms: f64) -> impl FnOnce() -> Ext {
        move || Ext {
            start_ms,
            ..Ext::default()
        }
    }

    // ---- (f) page kinds ----

    #[test]
    fn every_call_is_counted_by_page_kind_and_bucket() {
        let mut t = Tally::default();
        let calls = [
            (PageKind::Plain, 20_000),
            (PageKind::Plain, 30_000),
            (PageKind::View, 50_000),
            (PageKind::View, 400_000),
            (PageKind::View, 3_000_000),
            (PageKind::Soft, 12_000_000),
            (PageKind::Plain, 90_000),
        ];
        for (k, ns) in calls {
            t.record_ext(Kind::Ledger, ns, quiet, || k, ext(1.0));
        }
        assert_eq!(t.page_calls[PageKind::Plain as usize], [3, 0, 0, 0]);
        assert_eq!(t.page_calls[PageKind::View as usize], [1, 1, 1, 0]);
        assert_eq!(t.page_calls[PageKind::Soft as usize], [0, 0, 0, 1]);
        assert_eq!(t.page_ns[PageKind::Plain as usize], 140_000);
        // The base rate of 1 ms or more is the slow pages over all pages.
        assert_eq!(t.page[0], [0, 1, 0]);
        assert_eq!(t.page[1], [1, 0, 0]);
        let lines = t.take_lines(1.0);
        assert!(
            lines[1].contains("plain 3.0 calls, 0.1 ms [<0.1 3.0"),
            "{}",
            lines[1]
        );
        assert!(
            lines[1].contains("view 3.0 calls, 3.5 ms [<0.1 1.0, <1 1.0, <10 1.0, >=10 0.0]"),
            "{}",
            lines[1]
        );
        assert!(lines[1].contains("soft 1.0 calls, 12.0 ms"), "{}", lines[1]);
    }

    #[test]
    fn v1_counts_the_page_of_slow_calls_only() {
        let mut t = Tally::default();
        t.record(Kind::Ledger, 20_000, quiet, || panic!("asked"));
        t.record(Kind::Ledger, 2_000_000, quiet, || PageKind::View);
        assert_eq!(t.page_calls, [[0; BUCKETS]; 3]);
        assert_eq!(t.page[0], [0, 1, 0]);
        let lines = t.take_lines(1.0);
        assert_eq!(lines.len(), 1, "no v2 lines for v1: {lines:?}");
        assert!(lines[0].contains("(TARPON_PROTECT_PROBE=1)"));
    }

    #[test]
    fn a_real_call_on_a_plain_page_is_counted_as_plain() {
        let _m = Mode::set(2);
        assert_eq!(timed(0x1234_5678, || 5), 5);
        let (plain, view, soft) = snapshot(|t| {
            (
                t.page_calls[PageKind::Plain as usize][0],
                t.page_calls[PageKind::View as usize][0],
                t.page_calls[PageKind::Soft as usize][0],
            )
        });
        assert_eq!((plain, view, soft), (1, 0, 0));
    }

    // ---- (g) timestamps ----

    #[test]
    fn stamps_are_ordered_and_span_the_call() {
        let mut t = Tally::default();
        // Recorded out of order, as threads finish.
        for (start, ms) in [(300.0, 12), (100.0, 40), (200.0, 10)] {
            t.record_ext(
                Kind::Ledger,
                ms * 1_000_000,
                quiet,
                || PageKind::View,
                ext(start),
            );
        }
        let lines = t.take_lines(1.0);
        let stamps = lines.last().unwrap();
        assert!(
            stamps.contains("slow calls (>=10 ms; 3 in the report, 3 shown"),
            "{stamps}"
        );
        let at = |needle: &str| {
            stamps
                .find(needle)
                .unwrap_or_else(|| panic!("{needle} in {stamps}"))
        };
        assert!(at("100.00-140.00 ms qpc (40.0 ms)") < at("200.00-210.00 ms qpc (10.0 ms)"));
        assert!(at("200.00-210.00") < at("300.00-312.00 ms qpc (12.0 ms)"));
    }

    #[test]
    fn at_most_eight_stamps_are_kept_and_fast_calls_have_none() {
        let mut t = Tally::default();
        for i in 0..100 {
            t.record_ext(
                Kind::Ledger,
                15_000_000,
                quiet,
                || PageKind::View,
                ext(f64::from(i) * 20.0),
            );
        }
        t.record_ext(Kind::Ledger, 9_000_000, quiet, || PageKind::View, ext(5.0));
        assert_eq!(t.seen10, 100);
        assert_eq!(t.stamps.len(), STAMPS);
        for s in &t.stamps {
            assert!((s.end_ms - s.start_ms - 15.0).abs() < 1e-9, "{s:?}");
        }
        // Spread over the window, not the first eight.
        assert!(
            t.stamps.iter().any(|s| s.start_ms > 400.0),
            "{:?}",
            t.stamps
        );
        let lines = t.take_lines(1.0);
        let last = lines.last().unwrap();
        assert!(last.contains("100 in the report, 8 shown"), "{last}");
        let starts: Vec<f64> = last
            .split("ms qpc (")
            .take(8)
            .map(|p| p.rsplit([' ', ';']).next().unwrap().trim_end_matches('-'))
            .filter_map(|n| n.split('-').next()?.parse().ok())
            .collect();
        assert!(starts.windows(2).all(|w| w[0] <= w[1]), "{starts:?}");
    }

    #[test]
    fn real_timestamps_lie_within_the_clock_reads_around_the_calls() {
        let _m = Mode::set(2);
        let before = crate::timeline::qpc_ms_now();
        for _ in 0..3 {
            timed(7, sleeps(12));
        }
        let after = crate::timeline::qpc_ms_now();
        let stamps = snapshot(|t| t.stamps.clone());
        assert_eq!(stamps.len(), 3, "{stamps:?}");
        let mut last_end = before;
        for s in &stamps {
            assert!(
                s.start_ms >= before - 1.0 && s.end_ms <= after + 1.0,
                "{s:?} in [{before}, {after}]"
            );
            assert!(s.end_ms - s.start_ms >= 11.5, "a 12 ms call: {s:?}");
            assert!(
                s.start_ms >= last_end - 1.0,
                "in order, no overlap: {s:?} after {last_end}"
            );
            last_end = s.end_ms;
        }
        // The calls ended no later than the second read; sorted in the line.
        let line = with_tally(|t| t.take_lines(1.0));
        assert!(
            line.last()
                .unwrap()
                .contains("(>=10 ms; 3 in the report, 3 shown")
        );
    }

    // ---- (h)-(j) the shared counters ----

    #[test]
    fn shared_counters_count_across_threads_and_show_in_samples() {
        let _m = Mode::set(2);
        if !needs_unix_probe() {
            return;
        }
        assert_eq!(
            sample_now(0).mach + sample_now(0).rt + sample_now(0).xmem,
            0
        );
        let (up_tx, up_rx) = std::sync::mpsc::channel();
        let (down_tx, down_rx) = std::sync::mpsc::channel::<()>();
        let down_rx = Mutex::new(down_rx);
        std::thread::scope(|s| {
            for _ in 0..3 {
                let up = up_tx.clone();
                let down = &down_rx;
                s.spawn(move || {
                    let _mach = mach();
                    let _rt = rt();
                    let c = shared().unwrap();
                    let _xmem = tarpon_metal::protprobe::Active::begin(&c.xmem);
                    up.send(()).unwrap();
                    let _ = down.lock().unwrap().recv();
                });
            }
            for _ in 0..3 {
                up_rx.recv().unwrap();
            }
            let now = sample_now(0);
            assert_eq!((now.mach, now.rt, now.xmem), (3, 3, 3));
            // A slow call that starts while they run sees them.
            timed(9, sleeps(11));
            drop(down_tx);
        });
        let now = sample_now(0);
        assert_eq!((now.mach, now.rt, now.xmem), (0, 0, 0));
        let (with, alone) = snapshot(|t| (t.with[1], t.alone[1]));
        assert_eq!(
            with[4..7],
            [1, 1, 1],
            "(h), (i), (j) seen by the slow call: {with:?}"
        );
        assert_eq!(alone, 0);
        let line = with_tally(|t| t.take_lines(1.0))[0].clone();
        assert!(
            line.contains("with Mach VM call 100%, with RT unix call 100%, with xmem map 100%"),
            "{line}"
        );
    }

    // ---- the sampler ----

    #[test]
    fn a_ledger_call_blocked_in_a_held_mutex_reports_a_mutex_wait_and_little_cpu() {
        let _m = Mode::set(2);
        if !needs_unix_probe() {
            return;
        }
        tarpon_metal::protprobe::configure(2_000_000, 200);
        on_thread("tarpon-ledger", || {
            assert!(timed(11, || tarpon_metal::protprobe::test_call(true, 40)));
        });
        let (class, leaves, cpu, sampled_calls) =
            snapshot(|t| (t.class, t.leaves.clone(), t.cpu[1], t.sampled_calls));
        assert_eq!(sampled_calls, 1, "{leaves:?}");
        assert!(
            class[Class::MutexWait as usize] >= 1,
            "{class:?} {leaves:?}"
        );
        assert!(
            leaves.iter().any(|(n, _)| n.contains("psynch_mutexwait")),
            "{leaves:?}"
        );
        assert_eq!(cpu.calls, 1);
        assert_eq!(
            cpu.blocked, 1,
            "CPU well below wall: {} of {} ns",
            cpu.cpu_ns, cpu.wall_ns
        );
        let lines = with_tally(|t| t.take_lines(1.0));
        eprintln!("{}", lines.join("\n"));
        let sampler = &lines[2];
        assert!(sampler.contains("mutex wait"), "{sampler}");
        assert!(sampler.contains("blocked 1"), "{sampler}");
        assert!(
            lines[3].contains("mutex wait __psynch_mutexwait"),
            "{}",
            lines[3]
        );
    }

    #[test]
    fn a_ledger_call_spinning_in_syscalls_reports_cpu_near_wall() {
        let _m = Mode::set(2);
        if !needs_unix_probe() {
            return;
        }
        tarpon_metal::protprobe::configure(2_000_000, 200);
        on_thread("tarpon-ledger", || {
            assert!(timed(12, || tarpon_metal::protprobe::test_call(false, 40)));
        });
        let (class, cpu) = snapshot(|t| (t.class, t.cpu[1]));
        eprintln!("{}", with_tally(|t| t.clone_lines(1.0)).join("\n"));
        assert_eq!(cpu.calls, 1);
        assert_eq!(
            cpu.busy, 1,
            "CPU near wall: {} of {} ns",
            cpu.cpu_ns, cpu.wall_ns
        );
        assert!(cpu.cpu_ns as f64 >= 0.8 * cpu.wall_ns as f64);
        assert_eq!(
            class[Class::MutexWait as usize],
            0,
            "a spinning thread is no mutex wait: {class:?}"
        );
        assert!(class.iter().sum::<u64>() >= 1, "sampled");
    }

    #[test]
    fn fast_calls_are_not_sampled_and_other_threads_only_read_cpu() {
        let _m = Mode::set(2);
        if !needs_unix_probe() {
            return;
        }
        on_thread("tarpon-ledger", || {
            for _ in 0..50 {
                timed(13, || ());
            }
        });
        assert_eq!(snapshot(|t| (t.samples, t.sampled_calls)), (0, 0));
        // A thread that is not the ledger: CPU against wall for a sleep.
        on_thread("some-title-thread", || timed(14, sleeps(15)));
        let (samples, cpu) = snapshot(|t| (t.samples, t.cpu[1]));
        assert_eq!(samples, 0, "only the ledger thread is sampled");
        assert_eq!((cpu.calls, cpu.blocked), (1, 1));
    }

    #[test]
    fn classes_follow_the_frames_the_state_and_the_stop_time() {
        let v = |state, stop_ns, frames: &[&str]| SampleView {
            state,
            stop_ns,
            frames: frames.iter().map(|f| f.to_string()).collect(),
        };
        assert_eq!(
            classify(&v(
                3,
                5_000,
                &["__psynch_mutexwait", "_pthread_mutex_firstfit_lock_wait"]
            )),
            Class::MutexWait
        );
        assert_eq!(
            classify(&v(
                3,
                5_000,
                &["__mprotect", "NtProtectVirtualMemory@ntdll.so"]
            )),
            Class::MprotectWaiting
        );
        assert_eq!(
            classify(&v(1, 5_000, &["__mprotect"])),
            Class::MprotectOnCpu
        );
        assert_eq!(
            classify(&v(3, 4_000_000, &["__mprotect"])),
            Class::MprotectOnCpu,
            "a long stop means it was on a CPU"
        );
        assert_eq!(classify(&v(1, 5_000, &["?", "?"])), Class::Other);
        assert_eq!(
            classify(&v(1, 5_000, &["mmap", "x", "y", "pthread_mutex_lock"])),
            Class::Other,
            "only the first three frames"
        );
        assert_eq!(classify(&v(1, 0, &[])), Class::Other);
    }

    #[test]
    fn leaves_holders_and_classes_are_reported_per_frame() {
        let mut t = Tally::default();
        let wait = SampleView {
            state: 3,
            stop_ns: 4_000,
            frames: vec![
                "__psynch_mutexwait".into(),
                "_pthread_mutex_firstfit_lock_wait".into(),
            ],
        };
        let mp = SampleView {
            state: 3,
            stop_ns: 4_000,
            frames: vec!["__mprotect".into()],
        };
        t.record_ext(
            Kind::Ledger,
            30_000_000,
            quiet,
            || PageKind::View,
            || Ext {
                start_ms: 10.0,
                cpu_ns: Some(1_000_000),
                samples: vec![wait.clone(), wait.clone(), mp],
                holders: vec![("__mprotect<-NtMapViewOfSection".into(), 1)],
            },
        );
        let lines = t.take_lines(2.0);
        let s = &lines[2];
        assert!(s.contains("3 samples on 1 calls (1.5 per frame): mutex wait 67%, mprotect on a CPU 0%, mprotect waiting in the kernel 33%, other 0%"), "{s}");
        assert!(
            s.contains("leaves per frame: __psynch_mutexwait 1.00, __mprotect 0.50"),
            "{s}"
        );
        assert!(
            s.contains("__mprotect<-NtMapViewOfSection 1 (over 1 surveys)"),
            "{s}"
        );
        assert!(
            s.contains(">=10 ms: 1 calls, CPU 3% of wall (busy 0, mixed 0, blocked 1)"),
            "{s}"
        );
        assert!(
            lines[3].contains("cpu 3%, mutex wait __psynch_mutexwait"),
            "{}",
            lines[3]
        );
    }

    #[test]
    fn off_does_nothing() {
        let _m = Mode::set(0);
        let before = LIVE.sample(0);
        {
            let _f = fault();
            let _e = execute();
            let _v = vm_call();
            let _mach = mach();
            let _rt = rt();
            assert_eq!(LIVE.sample(0), before);
            assert!(shared().is_none(), "no shared counters when off");
        }
        assert_eq!(timed(1, || 7), 7);
        let empty = snapshot(|t| {
            t.calls.iter().flatten().sum::<u64>() + t.page_calls.iter().flatten().sum::<u64>()
        });
        assert_eq!(empty, 0, "nothing recorded");
        assert!(with_tally(|t| t.take_lines(1.0)).is_empty());
    }

    #[test]
    fn v1_makes_no_unix_calls_and_no_v2_lines() {
        let _m = Mode::set(1);
        assert_eq!(timed(1, sleeps(2)), ());
        let lines = with_tally(|t| t.take_lines(1.0));
        assert_eq!(lines.len(), 1);
        assert!(!lines[0].contains("Mach VM"));
        assert!(shared().is_none());
    }
}
