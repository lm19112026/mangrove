//! `MANGROVE_TITLE_SPLIT=1`: the time the title's own threads spend in our
//! code, by what they called, for all of them and for the thread that calls
//! Present. Counting only; off by default.
//!
//! A frame is the title's own time plus the present's hold. The hold is
//! counted already ("threads held by host GPU work"); this splits the first
//! term where it is ours:
//!
//! - **list calls**: the command-list methods (`crate::list`), timed one
//!   call in [`every`] per thread and scaled by it. About 10,000 a frame, so
//!   a clock pair on each would be counted as the title's own time.
//! - **view calls**: views made and copied by the title (`crate::descriptor`
//!   `create_*`, `copy*`), sampled the same way. Inside a sampled call the
//!   waits for the views' table lock (read and write), the shader-visible
//!   heaps' lock and a heap's `made` lock are timed too, scaled alike.
//! - **faults**: writes to guarded title memory our handler takes
//!   (`crate::watch`), every one timed, split by whether the page lies in a
//!   shader-visible descriptor heap.
//!
//! Threads are told apart by a slot taken at their first call; threads of
//! ours (named `mangrove…` or `dstorage…`) take none. The thread that
//! presents is found by fact: the slot with the most presents since the last
//! report. Faults on a thread that has no slot yet count under "others": the
//! exception handler takes no name lookup (it may allocate).
//!
//! A fault inside a timed list or view call counts in both (it is rare: our
//! calls seldom write guarded title memory).
//!
//! A second line names the call sites the sampled time went to
//! (`file:line` of the method that entered, by its share), so that the list
//! calls' time can be told apart by method.
//!
//! The line also states the counter's own cost: the clock pairs taken times
//! the cost of an empty pair, measured once at start.

use std::cell::Cell;
use std::panic::Location;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_TITLE_SPLIT"))
}

/// One call in this many of each kind is timed on each thread
/// (`MANGROVE_TITLE_SPLIT_EVERY`, 16).
fn every() -> u32 {
    static EVERY: OnceLock<u32> = OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("MANGROVE_TITLE_SPLIT_EVERY")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(16)
            .max(1)
    })
}

/// What a title thread called.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    List = 0,
    View = 1,
}
const KINDS: usize = 2;

/// Waits timed inside a sampled view call.
#[derive(Clone, Copy)]
pub(crate) enum Wait {
    ViewsRead = 0,
    ViewsWrite = 1,
    Heaps = 2,
    Made = 3,
}
const WAITS: usize = 4;

/// Thread slots; the last one takes every thread past it and the faults of
/// threads without a slot.
const THREADS: usize = 64;
const OTHERS: usize = THREADS - 1;
/// A thread of ours, or not looked at yet.
const OURS: usize = usize::MAX;
const UNSET: usize = usize::MAX - 1;

struct Slot {
    calls: [AtomicU64; KINDS],
    samples: [AtomicU64; KINDS],
    /// Scaled nanoseconds.
    ns: [AtomicU64; KINDS],
    waits: [AtomicU64; WAITS],
    wait_samples: AtomicU64,
    faults: AtomicU64,
    fault_ns: AtomicU64,
    heap_faults: AtomicU64,
    heap_fault_ns: AtomicU64,
    presents: AtomicU64,
    /// 0 unnamed, 1 `title-main`, 2 another name.
    named: AtomicU8,
}

impl Slot {
    const fn new() -> Self {
        Self {
            calls: [const { AtomicU64::new(0) }; KINDS],
            samples: [const { AtomicU64::new(0) }; KINDS],
            ns: [const { AtomicU64::new(0) }; KINDS],
            waits: [const { AtomicU64::new(0) }; WAITS],
            wait_samples: AtomicU64::new(0),
            faults: AtomicU64::new(0),
            fault_ns: AtomicU64::new(0),
            heap_faults: AtomicU64::new(0),
            heap_fault_ns: AtomicU64::new(0),
            presents: AtomicU64::new(0),
            named: AtomicU8::new(0),
        }
    }
}

static SLOTS: [Slot; THREADS] = [const { Slot::new() }; THREADS];

/// A call site's sampled time, for all threads together.
struct Site {
    at: AtomicPtr<Location<'static>>,
    samples: AtomicU64,
    /// Scaled nanoseconds.
    ns: AtomicU64,
}

/// More than the methods that enter (about 80); a site past them is dropped.
const SITES: usize = 256;
static SITE_TABLE: [Site; SITES] = [const {
    Site {
        at: AtomicPtr::new(std::ptr::null_mut()),
        samples: AtomicU64::new(0),
        ns: AtomicU64::new(0),
    }
}; SITES];

/// The table entry of the call site `at`, taking a free one at its first
/// sample: open addressing from the location's address.
fn site(at: &'static Location<'static>) -> Option<&'static Site> {
    let key = std::ptr::from_ref(at).cast_mut();
    let start = (key as usize >> 3) % SITES;
    for i in 0..SITES {
        let site = &SITE_TABLE[(start + i) % SITES];
        let seen = site.at.load(Relaxed);
        if seen == key {
            return Some(site);
        }
        if seen.is_null() {
            match site.at.compare_exchange(seen, key, Relaxed, Relaxed) {
                Ok(_) => return Some(site),
                Err(other) if other == key => return Some(site),
                Err(_) => {}
            }
        }
    }
    None
}

/// The sampled sites since the last call, busiest first: location, scaled
/// nanoseconds and samples.
fn take_sites() -> Vec<(&'static Location<'static>, u64, u64)> {
    let mut sites: Vec<_> = SITE_TABLE
        .iter()
        .filter_map(|s| {
            let at = s.at.load(Relaxed);
            let (ns, samples) = (s.ns.swap(0, Relaxed), s.samples.swap(0, Relaxed));
            // SAFETY: only `&'static Location`s are stored.
            (!at.is_null() && samples > 0).then(|| (unsafe { &*at.cast_const() }, ns, samples))
        })
        .collect();
    sites.sort_by_key(|&(_, ns, _)| std::cmp::Reverse(ns));
    sites
}

/// The sites' report: the busiest `most`, in ms and calls a frame.
fn sites_line(
    sites: &[(&'static Location<'static>, u64, u64)],
    frames: f64,
    most: usize,
) -> String {
    let all: u64 = sites.iter().map(|s| s.1).sum();
    let named: Vec<String> = sites
        .iter()
        .take(most)
        .map(|&(at, ns, samples)| {
            let file = at.file().rsplit(['/', '\\']).next().unwrap_or("?");
            format!(
                "{file}:{} {:.1} ms ({:.0} calls)",
                at.line(),
                ns as f64 / 1e6 / frames,
                samples as f64 * f64::from(every()) / frames
            )
        })
        .collect();
    format!(
        "{:.1} ms sampled over {} sites: {}",
        all as f64 / 1e6 / frames,
        sites.len(),
        named.join(", ")
    )
}
static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Local {
    slot: Cell<usize>,
    depth: Cell<u32>,
    calls: [Cell<u32>; KINDS],
    sampling: Cell<bool>,
}

thread_local! {
    static LOCAL: Local = const {
        Local {
            slot: Cell::new(UNSET),
            depth: Cell::new(0),
            calls: [const { Cell::new(0) }; KINDS],
            sampling: Cell::new(false),
        }
    };
}

/// Whether a thread of this name is ours.
pub(crate) fn ours(name: Option<&str>) -> bool {
    name.is_some_and(|n| n.starts_with("mangrove") || n.starts_with("dstorage"))
}

/// This thread's slot, taken at its first call ([`OURS`] for ours).
fn slot(l: &Local) -> usize {
    let s = l.slot.get();
    if s != UNSET {
        return s;
    }
    let current = std::thread::current();
    let name = current.name();
    let s = if ours(name) {
        OURS
    } else {
        let s = NEXT.fetch_add(1, Relaxed).min(OTHERS);
        let named = match name {
            None => 0,
            Some("title-main") => 1,
            Some(_) => 2,
        };
        SLOTS[s].named.store(named, Relaxed);
        s
    };
    l.slot.set(s);
    s
}

/// A call of ours on a title thread, timed when sampled (see the file).
#[must_use]
pub(crate) struct Span {
    slot: usize,
    kind: usize,
    start: Option<Instant>,
    /// Where the timed call entered.
    at: Option<&'static Location<'static>>,
}

impl Span {
    const NONE: Self = Self {
        slot: OURS,
        kind: 0,
        start: None,
        at: None,
    };
}

/// Enters a call of `kind`; time it by keeping the span until it returns.
#[inline]
#[track_caller]
pub(crate) fn enter(kind: Kind) -> Span {
    // A title thread of ours, raised the first time it enters
    // (`MANGROVE_TITLE_PRIORITY`).
    crate::title_priority::seen();
    if !on() {
        return Span::NONE;
    }
    enter_on(kind as usize, Location::caller())
}

fn enter_on(kind: usize, at: &'static Location<'static>) -> Span {
    LOCAL.with(|l| {
        let s = slot(l);
        if s == OURS {
            return Span::NONE;
        }
        let depth = l.depth.get();
        l.depth.set(depth + 1);
        SLOTS[s].calls[kind].fetch_add(1, Relaxed);
        // A call inside another of ours is in that one's time already.
        if depth > 0 {
            return Span {
                slot: s,
                kind,
                start: None,
                at: None,
            };
        }
        let n = l.calls[kind].get().wrapping_add(1);
        l.calls[kind].set(n);
        if !n.is_multiple_of(every()) {
            return Span {
                slot: s,
                kind,
                start: None,
                at: None,
            };
        }
        l.sampling.set(true);
        Span {
            slot: s,
            kind,
            start: Some(Instant::now()),
            at: Some(at),
        }
    })
}

impl Drop for Span {
    fn drop(&mut self) {
        if self.slot == OURS {
            return;
        }
        let ns = self.start.map(|t| t.elapsed().as_nanos() as u64);
        LOCAL.with(|l| {
            l.depth.set(l.depth.get().saturating_sub(1));
            if ns.is_some() {
                l.sampling.set(false);
            }
        });
        if let Some(ns) = ns {
            let slot = &SLOTS[self.slot];
            slot.ns[self.kind].fetch_add(ns * u64::from(every()), Relaxed);
            slot.samples[self.kind].fetch_add(1, Relaxed);
            if let Some(site) = self.at.and_then(site) {
                site.ns.fetch_add(ns * u64::from(every()), Relaxed);
                site.samples.fetch_add(1, Relaxed);
            }
        }
    }
}

/// A wait inside a sampled view call.
#[must_use]
pub(crate) struct WaitSpan {
    slot: usize,
    wait: usize,
    start: Option<Instant>,
}

/// Starts timing `wait` if this thread is inside a sampled call; the wait is
/// over when the span is dropped (right after the lock is had).
#[inline]
pub(crate) fn wait(wait: Wait) -> WaitSpan {
    let none = WaitSpan {
        slot: OURS,
        wait: 0,
        start: None,
    };
    if !on() {
        return none;
    }
    LOCAL.with(|l| {
        let s = l.slot.get();
        if s >= THREADS || !l.sampling.get() {
            return none;
        }
        WaitSpan {
            slot: s,
            wait: wait as usize,
            start: Some(Instant::now()),
        }
    })
}

impl Drop for WaitSpan {
    fn drop(&mut self) {
        if let Some(t) = self.start {
            let slot = &SLOTS[self.slot];
            slot.waits[self.wait]
                .fetch_add(t.elapsed().as_nanos() as u64 * u64::from(every()), Relaxed);
            slot.wait_samples.fetch_add(1, Relaxed);
        }
    }
}

/// A write fault our handler takes, at `at`, every one timed.
#[must_use]
pub(crate) struct FaultSpan {
    slot: usize,
    heap: bool,
    start: Option<Instant>,
}

/// Starts timing the fault at `at` (the exception handler's thread).
#[inline]
pub(crate) fn fault(at: usize) -> FaultSpan {
    if !on() {
        return FaultSpan {
            slot: OURS,
            heap: false,
            start: None,
        };
    }
    // No slot taken here: that may allocate (the thread's name).
    let s = LOCAL.with(|l| l.slot.get());
    let s = match s {
        OURS => {
            return FaultSpan {
                slot: OURS,
                heap: false,
                start: None,
            };
        }
        UNSET => OTHERS,
        s => s,
    };
    FaultSpan {
        slot: s,
        heap: in_heap(at as u64),
        start: Some(Instant::now()),
    }
}

impl Drop for FaultSpan {
    fn drop(&mut self) {
        if let Some(t) = self.start {
            let ns = t.elapsed().as_nanos() as u64;
            let slot = &SLOTS[self.slot];
            slot.faults.fetch_add(1, Relaxed);
            slot.fault_ns.fetch_add(ns, Relaxed);
            if self.heap {
                slot.heap_faults.fetch_add(1, Relaxed);
                slot.heap_fault_ns.fetch_add(ns, Relaxed);
            }
        }
    }
}

/// The shader-visible descriptor heaps' memory, copied for the fault path
/// (which takes no lock): `(start, end)`, [`HEAP_COUNT`] of them.
const HEAPS: usize = 32;
static HEAP_RANGES: [[AtomicU64; 2]; HEAPS] = [const { [const { AtomicU64::new(0) }; 2] }; HEAPS];
static HEAP_COUNT: AtomicUsize = AtomicUsize::new(0);

/// The heaps registered now (`crate::descriptor`, under its heaps' write
/// lock, so calls do not overlap): `(start, end, heap)`.
pub(crate) fn set_heaps(heaps: &[(u64, u64, usize)]) {
    if !on() {
        return;
    }
    let n = heaps.len().min(HEAPS);
    // Shrink first, so a reader never sees a range half written.
    HEAP_COUNT.store(n.min(HEAP_COUNT.load(Relaxed)), Relaxed);
    for (range, &(start, end, _)) in HEAP_RANGES.iter().zip(heaps) {
        range[0].store(start, Relaxed);
        range[1].store(end, Relaxed);
    }
    HEAP_COUNT.store(n, std::sync::atomic::Ordering::Release);
}

fn in_heap(at: u64) -> bool {
    let n = HEAP_COUNT.load(std::sync::atomic::Ordering::Acquire);
    HEAP_RANGES[..n]
        .iter()
        .any(|r| (r[0].load(Relaxed)..r[1].load(Relaxed)).contains(&at))
}

/// The title presents on this thread (`crate::queue`).
pub(crate) fn presented() {
    // The presenting thread is a title thread like any other
    // (`MANGROVE_TITLE_PRIORITY`).
    crate::title_priority::seen();
    crate::title_priority::presenting();
    if !on() {
        return;
    }
    LOCAL.with(|l| {
        let s = slot(l);
        if s < THREADS {
            SLOTS[s].presents.fetch_add(1, Relaxed);
        }
    });
}

/// Nanoseconds of an empty clock pair, measured once.
fn pair_ns() -> f64 {
    static NS: OnceLock<f64> = OnceLock::new();
    *NS.get_or_init(|| {
        // The fastest of eight batches: what a pair costs when nothing else
        // gets in its way.
        (0..8)
            .map(|_| {
                let begun = Instant::now();
                for _ in 0..4096 {
                    std::hint::black_box(Instant::now().elapsed());
                }
                begun.elapsed().as_nanos() as f64 / 4096.0
            })
            .fold(f64::INFINITY, f64::min)
    })
}

/// One slot's counts, taken (and cleared) for a report.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Taken {
    calls: [u64; KINDS],
    samples: [u64; KINDS],
    ns: [u64; KINDS],
    waits: [u64; WAITS],
    wait_samples: u64,
    faults: u64,
    fault_ns: u64,
    heap_faults: u64,
    heap_fault_ns: u64,
    presents: u64,
}

impl Taken {
    fn take(slot: &Slot) -> Self {
        let swap = |a: &AtomicU64| a.swap(0, Relaxed);
        Self {
            calls: slot.calls.each_ref().map(swap),
            samples: slot.samples.each_ref().map(swap),
            ns: slot.ns.each_ref().map(swap),
            waits: slot.waits.each_ref().map(swap),
            wait_samples: swap(&slot.wait_samples),
            faults: swap(&slot.faults),
            fault_ns: swap(&slot.fault_ns),
            heap_faults: swap(&slot.heap_faults),
            heap_fault_ns: swap(&slot.heap_fault_ns),
            presents: swap(&slot.presents),
        }
    }

    fn add(&mut self, o: &Self) {
        for k in 0..KINDS {
            self.calls[k] += o.calls[k];
            self.samples[k] += o.samples[k];
            self.ns[k] += o.ns[k];
        }
        for w in 0..WAITS {
            self.waits[w] += o.waits[w];
        }
        self.wait_samples += o.wait_samples;
        self.faults += o.faults;
        self.fault_ns += o.fault_ns;
        self.heap_faults += o.heap_faults;
        self.heap_fault_ns += o.heap_fault_ns;
        self.presents += o.presents;
    }

    fn ours_ns(&self) -> u64 {
        self.ns.iter().sum::<u64>() + self.fault_ns
    }

    fn pairs(&self) -> u64 {
        self.samples.iter().sum::<u64>() + self.wait_samples + self.faults
    }

    /// `list …, views …, faults …` per frame.
    fn line(&self, frames: f64) -> String {
        let ms = |ns: u64| ns as f64 / 1e6 / frames;
        let n = |c: u64| c as f64 / frames;
        format!(
            "list calls {:.0} ({:.1} ms), view calls {:.0} ({:.1} ms; waiting for the views' table read {:.1}, \
             write {:.1}, the heaps' lock {:.1}, a heap's made lock {:.1}), faults {:.0} ({:.1} ms; on descriptor \
             heap pages {:.0}, {:.1} ms)",
            n(self.calls[0]),
            ms(self.ns[0]),
            n(self.calls[1]),
            ms(self.ns[1]),
            ms(self.waits[0]),
            ms(self.waits[1]),
            ms(self.waits[2]),
            ms(self.waits[3]),
            n(self.faults),
            ms(self.fault_ns),
            n(self.heap_faults),
            ms(self.heap_fault_ns),
        )
    }
}

/// The thread that presented most, of `taken` (index, presents, threads that
/// presented at all).
fn presenter(taken: &[Taken]) -> Option<(usize, u64, usize)> {
    let presenting = taken.iter().filter(|t| t.presents > 0).count();
    taken
        .iter()
        .enumerate()
        .max_by_key(|(_, t)| t.presents)
        .filter(|(_, t)| t.presents > 0)
        .map(|(i, t)| (i, t.presents, presenting))
}

/// The frame report's line, per frame of `frames`.
pub(crate) fn log(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let taken: Vec<Taken> = SLOTS.iter().map(Taken::take).collect();
    let mut all = Taken::default();
    for t in &taken {
        all.add(t);
    }
    let named = |i: usize| match SLOTS[i].named.load(Relaxed) {
        1 => "title-main",
        2 => "named",
        _ => "unnamed",
    };
    let render = match presenter(&taken) {
        Some((i, presents, presenting)) => format!(
            "the thread that presents (slot {i}, {}, {presents} of {} presents, {presenting} thread(s) presented): {}",
            named(i),
            all.presents,
            taken[i].line(frames)
        ),
        None => "no present seen".to_owned(),
    };
    // The three busiest other threads, by our time on them.
    let mut busiest: Vec<usize> = (0..THREADS).filter(|&i| taken[i].ours_ns() > 0).collect();
    busiest.sort_by_key(|&i| std::cmp::Reverse(taken[i].ours_ns()));
    let busiest: Vec<String> = busiest
        .iter()
        .take(4)
        .map(|&i| {
            format!(
                "slot {i} ({}) {:.1} ms",
                named(i),
                taken[i].ours_ns() as f64 / 1e6 / frames
            )
        })
        .collect();
    let pairs = all.pairs();
    tracing::info!(
        "title threads in our code per frame (MANGROVE_TITLE_SPLIT=1; list and view calls timed one in {} and scaled, \
         faults all): all title threads: {}; {}; busiest threads, our ms: {}; threads seen {}; own cost: {:.0} clock \
         pairs a frame at {:.0} ns = {:.2} ms",
        every(),
        all.line(frames),
        render,
        busiest.join(", "),
        NEXT.load(Relaxed).min(THREADS),
        pairs as f64 / frames,
        pair_ns(),
        pairs as f64 * pair_ns() / 1e6 / frames,
    );
    tracing::info!(
        "title threads in our code per frame, by the method that entered (MANGROVE_TITLE_SPLIT=1; all title threads, \
         scaled): {}",
        sites_line(&take_sites(), frames, 16)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn our_threads_take_no_slot() {
        assert!(ours(Some("mangrove-submit")));
        assert!(ours(Some("dstorage 3")));
        assert!(!ours(Some("title-main")));
        assert!(!ours(None));
    }

    #[test]
    fn the_presenter_is_the_thread_with_most_presents() {
        let mut taken = vec![Taken::default(); 4];
        assert_eq!(presenter(&taken), None);
        taken[1].presents = 3;
        taken[2].presents = 57;
        assert_eq!(presenter(&taken), Some((2, 57, 2)));
    }

    #[test]
    fn a_report_line_is_per_frame() {
        let t = Taken {
            calls: [9_800, 2_400],
            ns: [20_000_000, 4_000_000],
            faults: 1_200,
            fault_ns: 18_000_000,
            heap_faults: 300,
            heap_fault_ns: 5_000_000,
            ..Taken::default()
        };
        let line = t.line(2.0);
        assert!(
            line.starts_with("list calls 4900 (10.0 ms), view calls 1200 (2.0 ms;"),
            "{line}"
        );
        assert!(
            line.contains("faults 600 (9.0 ms; on descriptor heap pages 150, 2.5 ms)"),
            "{line}"
        );
        assert_eq!(t.ours_ns(), 42_000_000);
    }

    #[test]
    fn taking_clears_and_sums() {
        let slot = Slot::new();
        slot.calls[0].store(5, Relaxed);
        slot.faults.store(2, Relaxed);
        slot.samples[1].store(1, Relaxed);
        let t = Taken::take(&slot);
        assert_eq!((t.calls[0], t.faults, t.pairs()), (5, 2, 3));
        assert_eq!(Taken::take(&slot), Taken::default());
        let mut sum = t;
        sum.add(&t);
        assert_eq!(sum.calls[0], 10);
    }

    #[test]
    fn heap_ranges_tell_heap_pages() {
        // `set_heaps` is a no-op with the switch off, so fill the table as
        // it would.
        HEAP_RANGES[0][0].store(0x1000, Relaxed);
        HEAP_RANGES[0][1].store(0x3000, Relaxed);
        HEAP_COUNT.store(1, Relaxed);
        assert!(in_heap(0x1000) && in_heap(0x2fff));
        assert!(!in_heap(0x3000) && !in_heap(0xfff));
        HEAP_COUNT.store(0, Relaxed);
    }

    #[test]
    fn sites_are_kept_apart_and_reported_busiest_first() {
        let a = Location::caller();
        let b = Location::caller();
        let (first, second) = (site(a).unwrap(), site(b).unwrap());
        assert!(!std::ptr::eq(first, second));
        assert!(std::ptr::eq(site(a).unwrap(), first));
        first.ns.fetch_add(2_000_000, Relaxed);
        first.samples.fetch_add(1, Relaxed);
        second.ns.fetch_add(6_000_000, Relaxed);
        second.samples.fetch_add(3, Relaxed);
        let sites: Vec<_> = take_sites()
            .into_iter()
            .filter(|s| std::ptr::eq(s.0, a) || std::ptr::eq(s.0, b))
            .collect();
        assert_eq!(sites.len(), 2);
        assert!(std::ptr::eq(sites[0].0, b), "the busiest site comes first");
        let line = sites_line(&sites, 2.0, 16);
        assert!(
            line.starts_with("4.0 ms sampled over 2 sites: title_split.rs:"),
            "{line}"
        );
        assert!(
            line.contains(" 3.0 ms (") && line.contains(" 1.0 ms ("),
            "{line}"
        );
        // Taken: nothing is left for the next report.
        assert!(
            take_sites()
                .iter()
                .all(|s| !std::ptr::eq(s.0, a) && !std::ptr::eq(s.0, b))
        );
    }

    #[test]
    fn spans_do_nothing_with_the_switch_off() {
        // The switch is read once; the test binary runs without it.
        if on() {
            return;
        }
        let s = enter(Kind::List);
        assert_eq!(s.slot, OURS);
        drop(s);
        let f = fault(0x1000);
        assert!(f.start.is_none());
    }
}
