//! `MANGROVE_WAIT_SITES=1|spin` (off by default): which title code blocks, on
//! what, and for how long.
//!
//! The title's waits go to the host directly (`kernel32` and the `synch` API
//! sets are passed through), so nothing here sees them unless we bind them.
//! With the switch set, [`modules::wait_hooks`](crate::modules) binds the
//! blocking calls of those DLLs (`WaitForSingleObject(Ex)`,
//! `WaitForMultipleObjects(Ex)`, `SignalObjectAndWait`, `Sleep(Ex)`,
//! `WaitOnAddress`, `SleepConditionVariable{CS,SRW}`, `EnterCriticalSection`,
//! `AcquireSRWLock{Exclusive,Shared}`): each calls the host's function, times
//! it, and when it blocked for at least [`Config::min`] (1 ms, or
//! `MANGROVE_WAIT_SITES_MIN_US`) notes it here with the title code that
//! called it, the kind of object waited on and the thread's name
//! (`MANGROVE_THREAD_NAMES=1` gives the title's threads names that are the
//! same in every run). With the switch off the hooks are not bound at all,
//! and [`enabled`] is one relaxed load.
//!
//! Waits that never reach these calls (a title that imports `ntdll`'s `Nt*`
//! calls, or spins on memory) are not seen. `spin` adds a sampler for the
//! spins: ten times a second every title thread is stopped just long enough
//! to read its instruction pointer (`mangrove_loader::title_spin`'s way), and
//! a thread that sat in one 256-byte stretch of title code for most of a
//! second is noted as `spin` (this also names a short hot loop that does real
//! work; the function the tool prints tells which).
//!
//! Once a second one summary line and the top sites are logged, as
//! `key=value` words the tool in `tools/title/wait-sites` reads:
//!
//! ```text
//! wait-sites sec=3 frames=9 waits=57 wait_ms=312.4 per_frame_ms=34.7 kinds=fence-event:20.1,sleep:9.0
//! wait-site sec=3 rank=1 site=game.exe+0x1234 kind=fence-event thread=title-7ff61234 n=9 total_ms=180.2 max_ms=33.1 per_frame_ms=20.0 up=game.exe+0x2222,game.exe+0x3333
//! ```
//!
//! `kinds` are milliseconds per frame by kind; `up` are the next two title
//! frames above the site (the caller's callers), `-` when none.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, Once};
use std::time::Duration;

/// What a title thread waited on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// An event our D3D12 sets when a fence reaches the value it was given
    /// with.
    FenceEvent,
    /// Any other event (the title's own).
    TitleEvent,
    Semaphore,
    /// A mutex (`Mutant`).
    Mutex,
    /// A thread or process handle (a join).
    Join,
    /// A timer, file, completion port or other handle.
    Handle,
    /// A wait on several handles at once, where which one ended it is not
    /// known.
    Multiple,
    CriticalSection,
    /// A slim reader/writer lock.
    Srw,
    Sleep,
    /// `WaitOnAddress`.
    Address,
    /// `SleepConditionVariable*`.
    Condition,
    /// Title code that stayed in one place without calling a wait (`spin`).
    Spin,
}

impl Kind {
    /// The word the log and the tool use.
    pub fn name(self) -> &'static str {
        match self {
            Kind::FenceEvent => "fence-event",
            Kind::TitleEvent => "title-event",
            Kind::Semaphore => "semaphore",
            Kind::Mutex => "mutex",
            Kind::Join => "join",
            Kind::Handle => "handle",
            Kind::Multiple => "multiple",
            Kind::CriticalSection => "critical-section",
            Kind::Srw => "srw-lock",
            Kind::Sleep => "sleep",
            Kind::Address => "address",
            Kind::Condition => "condition",
            Kind::Spin => "spin",
        }
    }

    /// The kind for a kernel object's type name (`NtQueryObject`'s
    /// `TypeName`), `fence` when its handle is one our D3D12 gave to a
    /// fence.
    pub fn of_object(type_name: &str, fence: bool) -> Kind {
        match type_name {
            "Event" if fence => Kind::FenceEvent,
            "Event" => Kind::TitleEvent,
            "Semaphore" => Kind::Semaphore,
            "Mutant" => Kind::Mutex,
            "Thread" | "Process" => Kind::Join,
            _ => Kind::Handle,
        }
    }
}

/// The mode `MANGROVE_WAIT_SITES` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    /// The hooked waits.
    Waits,
    /// The hooked waits and the sampler for spins.
    Spin,
}

impl Mode {
    pub fn parse(value: Option<&str>) -> Mode {
        match value.map(str::trim) {
            None | Some("" | "0" | "off") => Mode::Off,
            Some("spin") => Mode::Spin,
            Some(_) => Mode::Waits,
        }
    }
}

/// The mode, read once: 0 not read yet, then 1 + the mode.
static MODE: AtomicU8 = AtomicU8::new(0);

fn mode() -> Mode {
    match MODE.load(Ordering::Relaxed) {
        0 => {
            let mode = Mode::parse(std::env::var("MANGROVE_WAIT_SITES").ok().as_deref());
            MODE.store(1 + mode as u8, Ordering::Relaxed);
            mode
        }
        1 => Mode::Off,
        2 => Mode::Waits,
        _ => Mode::Spin,
    }
}

/// Whether `MANGROVE_WAIT_SITES` is set: one relaxed load once it was read.
#[inline]
pub fn enabled() -> bool {
    MODE.load(Ordering::Relaxed) != 1 && mode() != Mode::Off
}

/// The shortest wait that is noted (`MANGROVE_WAIT_SITES_MIN_US`, 1000).
pub fn min_wait() -> Duration {
    static MIN: std::sync::OnceLock<Duration> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        let us = std::env::var("MANGROVE_WAIT_SITES_MIN_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(1000);
        Duration::from_micros(us)
    })
}

/// How many sites a second's list shows.
const TOP: usize = 16;

/// One site's waits within the window: the title code that called, what it
/// waited on, and on which thread.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    site: u64,
    kind: Kind,
    thread: String,
}

#[derive(Clone, Debug, Default)]
struct Stat {
    n: u64,
    total_us: u64,
    max_us: u64,
    /// The two title frames above the site, at its first wait.
    up: [u64; 2],
}

/// The waits since the last summary.
#[derive(Debug, Default)]
pub struct Window {
    sites: HashMap<Key, Stat>,
}

/// The spaces of a thread name go; the log's words are split at them.
fn word(name: &str) -> String {
    if name.is_empty() {
        return "-".to_owned();
    }
    name.chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect()
}

impl Window {
    /// One wait of `wait` at title address `site` (0: none known), whose
    /// callers above it are `up`.
    pub fn note(&mut self, site: u64, up: [u64; 2], kind: Kind, thread: &str, wait: Duration) {
        let us = wait.as_micros().min(u128::from(u64::MAX)) as u64;
        let stat = self
            .sites
            .entry(Key {
                site,
                kind,
                thread: thread.to_owned(),
            })
            .or_default();
        if stat.n == 0 {
            stat.up = up;
        }
        stat.n += 1;
        stat.total_us += us;
        stat.max_us = stat.max_us.max(us);
    }

    /// The summary line and the top sites' lines for second `sec` over
    /// `frames` frames, and the window empty again. `locate` names an
    /// address as `module+0xrva`. No lines when nothing waited.
    pub fn report(&mut self, sec: u64, frames: u64, locate: &dyn Fn(u64) -> String) -> Vec<String> {
        let sites = std::mem::take(&mut self.sites);
        if sites.is_empty() {
            return Vec::new();
        }
        let per_frame = |us: u64| us as f64 / 1e3 / frames.max(1) as f64;
        let waits: u64 = sites.values().map(|s| s.n).sum();
        let total: u64 = sites.values().map(|s| s.total_us).sum();
        let mut by_kind: HashMap<Kind, u64> = HashMap::new();
        for (k, s) in &sites {
            *by_kind.entry(k.kind).or_default() += s.total_us;
        }
        let mut kinds: Vec<_> = by_kind.into_iter().collect();
        kinds.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let kinds: Vec<String> = kinds
            .iter()
            .map(|(k, us)| format!("{}:{:.1}", k.name(), per_frame(*us)))
            .collect();
        let mut lines = vec![format!(
            "wait-sites sec={sec} frames={frames} waits={waits} wait_ms={:.1} per_frame_ms={:.1} kinds={}",
            total as f64 / 1e3,
            per_frame(total),
            kinds.join(",")
        )];
        let mut rows: Vec<_> = sites.into_iter().collect();
        rows.sort_by(|a, b| {
            b.1.total_us
                .cmp(&a.1.total_us)
                .then(a.0.site.cmp(&b.0.site))
                .then(a.0.thread.cmp(&b.0.thread))
        });
        for (rank, (k, s)) in rows.iter().take(TOP).enumerate() {
            let place = |a: u64| if a == 0 { "-".to_owned() } else { locate(a) };
            lines.push(format!(
                "wait-site sec={sec} rank={} site={} kind={} thread={} n={} total_ms={:.1} max_ms={:.1} per_frame_ms={:.1} up={},{}",
                rank + 1,
                place(k.site),
                k.kind.name(),
                word(&k.thread),
                s.n,
                s.total_us as f64 / 1e3,
                s.max_us as f64 / 1e3,
                per_frame(s.total_us),
                place(s.up[0]),
                place(s.up[1]),
            ));
        }
        lines
    }
}

static WINDOW: Mutex<Option<Window>> = Mutex::new(None);

/// Notes a wait that blocked for `wait` (at least [`min_wait`]).
pub fn note(site: u64, up: [u64; 2], kind: Kind, thread: &str, wait: Duration) {
    start_reporter();
    WINDOW
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Window::default)
        .note(site, up, kind, thread, wait);
}

/// One thread's instruction pointers over a window, for [`spins`].
pub type History = HashMap<u32, Vec<u64>>;

/// How close two instruction pointers are to count as one place.
const SPIN_BUCKET: u64 = 256;

/// The threads that stayed in one place: for each thread with at least
/// `min_samples` samples in title code, the place (a [`SPIN_BUCKET`] stretch)
/// holding at least 60 % of them, as (thread, the most sampled address in it,
/// samples there), the busiest first.
pub fn spins(history: &History, min_samples: usize) -> Vec<(u32, u64, usize)> {
    let mut out = Vec::new();
    for (&tid, rips) in history {
        if rips.len() < min_samples {
            continue;
        }
        let mut buckets: HashMap<u64, Vec<u64>> = HashMap::new();
        for &rip in rips {
            buckets.entry(rip / SPIN_BUCKET).or_default().push(rip);
        }
        let Some((_, hits)) = buckets
            .into_iter()
            .max_by_key(|(bucket, hits)| (hits.len(), std::cmp::Reverse(*bucket)))
        else {
            continue;
        };
        if hits.len() < min_samples || hits.len() * 5 < rips.len() * 3 {
            continue;
        }
        let mut counts: HashMap<u64, usize> = HashMap::new();
        for &rip in &hits {
            *counts.entry(rip).or_default() += 1;
        }
        let rip = counts
            .into_iter()
            .max_by_key(|&(rip, n)| (n, std::cmp::Reverse(rip)))
            .map_or(0, |(rip, _)| rip);
        out.push((tid, rip, hits.len()));
    }
    out.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    out
}

/// How often the spin sampler reads the threads.
const SAMPLE_EVERY: Duration = Duration::from_millis(100);

fn start_reporter() {
    static START: Once = Once::new();
    START.call_once(|| {
        let spawned = std::thread::Builder::new()
            .name("mangrove-wait-sites".to_owned())
            .spawn(reporter);
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "wait-sites: no reporter thread");
        }
    });
}

#[cfg(windows)]
fn locate(address: u64) -> String {
    mangrove_loader::locate(address as usize)
}

#[cfg(not(windows))]
fn locate(address: u64) -> String {
    format!("{address:#x}")
}

fn reporter() {
    let mut sec = 0u64;
    let mut frames_before = mangrove_gpu::queue::frames_presented();
    let mut history = History::new();
    let mut last = std::time::Instant::now();
    let spin = mode() == Mode::Spin;
    loop {
        if spin {
            for _ in 0..(1000 / SAMPLE_EVERY.as_millis()) {
                std::thread::sleep(SAMPLE_EVERY);
                #[cfg(windows)]
                for (tid, rip) in mangrove_loader::title_spin::sample_threads() {
                    if mangrove_loader::in_title_image(rip as usize) {
                        history.entry(tid).or_default().push(rip);
                    }
                }
            }
        } else {
            std::thread::sleep(Duration::from_secs(1));
        }
        sec += 1;
        let elapsed = last.elapsed();
        last = std::time::Instant::now();
        for (tid, rip, hits) in spins(&history, 5) {
            #[cfg(windows)]
            let name = mangrove_loader::title_spin::thread_name(tid);
            #[cfg(not(windows))]
            let name = String::new();
            let name = if name.is_empty() {
                format!("tid-{tid}")
            } else {
                name
            };
            let wait = SAMPLE_EVERY * hits as u32;
            WINDOW
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(Window::default)
                .note(rip, [0, 0], Kind::Spin, &name, wait.min(elapsed));
        }
        history.clear();
        let frames_now = mangrove_gpu::queue::frames_presented();
        let frames = frames_now.saturating_sub(frames_before);
        frames_before = frames_now;
        let lines = WINDOW
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(Window::default)
            .report(sec, frames, &locate);
        for line in lines {
            tracing::info!("{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    fn at(a: u64) -> String {
        format!("game.exe+{a:#x}")
    }

    #[test]
    fn the_switch_reads_off_waits_and_spin() {
        assert_eq!(Mode::parse(None), Mode::Off);
        assert_eq!(Mode::parse(Some("")), Mode::Off);
        assert_eq!(Mode::parse(Some("0")), Mode::Off);
        assert_eq!(Mode::parse(Some("off")), Mode::Off);
        assert_eq!(Mode::parse(Some("1")), Mode::Waits);
        assert_eq!(Mode::parse(Some("spin")), Mode::Spin);
    }

    #[test]
    fn an_object_type_names_the_kind() {
        assert_eq!(Kind::of_object("Event", true), Kind::FenceEvent);
        assert_eq!(Kind::of_object("Event", false), Kind::TitleEvent);
        assert_eq!(Kind::of_object("Semaphore", false), Kind::Semaphore);
        assert_eq!(Kind::of_object("Mutant", false), Kind::Mutex);
        assert_eq!(Kind::of_object("Thread", false), Kind::Join);
        assert_eq!(Kind::of_object("Process", false), Kind::Join);
        assert_eq!(Kind::of_object("IoCompletion", false), Kind::Handle);
        // Only an event can be a fence's.
        assert_eq!(Kind::of_object("Semaphore", true), Kind::Semaphore);
    }

    #[test]
    fn kind_names_are_distinct_words() {
        let all = [
            Kind::FenceEvent,
            Kind::TitleEvent,
            Kind::Semaphore,
            Kind::Mutex,
            Kind::Join,
            Kind::Handle,
            Kind::Multiple,
            Kind::CriticalSection,
            Kind::Srw,
            Kind::Sleep,
            Kind::Address,
            Kind::Condition,
            Kind::Spin,
        ];
        let mut names: Vec<_> = all.iter().map(|k| k.name()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), all.len());
        assert!(names.iter().all(|n| !n.contains(char::is_whitespace)));
    }

    #[test]
    fn a_window_sums_by_site_kind_and_thread_and_ranks_by_total() {
        let mut w = Window::default();
        w.note(
            0x1234,
            [0x2222, 0x3333],
            Kind::FenceEvent,
            "title-aaa",
            ms(20),
        );
        w.note(0x1234, [0x9, 0x9], Kind::FenceEvent, "title-aaa", ms(10));
        w.note(0x5000, [0, 0], Kind::Sleep, "render worker", ms(3));
        // The same site on another thread is its own row.
        w.note(0x1234, [0, 0], Kind::FenceEvent, "title-bbb", ms(1));
        let lines = w.report(3, 2, &|a| at(a));
        assert_eq!(
            lines[0],
            "wait-sites sec=3 frames=2 waits=4 wait_ms=34.0 per_frame_ms=17.0 kinds=fence-event:15.5,sleep:1.5"
        );
        assert_eq!(
            lines[1],
            "wait-site sec=3 rank=1 site=game.exe+0x1234 kind=fence-event thread=title-aaa n=2 total_ms=30.0 max_ms=20.0 per_frame_ms=15.0 up=game.exe+0x2222,game.exe+0x3333"
        );
        assert!(
            lines[2].contains("rank=2 site=game.exe+0x5000 kind=sleep thread=render_worker n=1")
        );
        assert!(lines[2].ends_with("up=-,-"), "{}", lines[2]);
        assert!(lines[3].contains("rank=3") && lines[3].contains("thread=title-bbb"));
        assert_eq!(lines.len(), 4);
        // The window starts again empty.
        assert!(w.report(4, 2, &|a| at(a)).is_empty());
    }

    #[test]
    fn no_frames_counts_as_one_so_a_second_still_reads() {
        let mut w = Window::default();
        w.note(0x10, [0, 0], Kind::Sleep, "t", ms(5));
        let lines = w.report(1, 0, &|a| at(a));
        assert!(
            lines[0].contains("frames=0 waits=1 wait_ms=5.0 per_frame_ms=5.0"),
            "{}",
            lines[0]
        );
    }

    #[test]
    fn only_the_top_sites_are_listed() {
        let mut w = Window::default();
        for i in 0..40u64 {
            w.note(0x100 + i, [0, 0], Kind::Handle, "t", ms(1 + i));
        }
        let lines = w.report(1, 1, &|a| at(a));
        assert_eq!(lines.len(), 1 + TOP);
        // The longest wait first.
        assert!(lines[1].contains("site=game.exe+0x127 "), "{}", lines[1]);
        assert!(lines[0].contains("waits=40"));
    }

    #[test]
    fn a_thread_that_stays_in_one_place_is_a_spin() {
        let mut h = History::new();
        // Thread 1: nine of ten samples within one 256-byte stretch, six at
        // the same address.
        h.insert(
            1,
            vec![
                0x1000, 0x1010, 0x1010, 0x1010, 0x1010, 0x1010, 0x1010, 0x10f0, 0x10f0, 0x9000,
            ],
        );
        // Thread 2: moving about.
        h.insert(2, (0..10).map(|i| 0x4000 + i * 0x1000).collect());
        // Thread 3: too few samples.
        h.insert(3, vec![0x2000; 3]);
        // Thread 4: the place holds half of the samples only.
        h.insert(
            4,
            [
                vec![0x3000; 5],
                (0..5).map(|i| 0x8000 + i * 0x1000).collect(),
            ]
            .concat(),
        );
        let found = spins(&h, 5);
        assert_eq!(found, vec![(1, 0x1010, 9)]);
    }

    #[test]
    fn a_spin_in_two_places_of_equal_weight_is_not_one() {
        let mut h = History::new();
        h.insert(7, [vec![0x100; 5], vec![0x900; 5]].concat());
        assert!(spins(&h, 5).is_empty());
    }

    #[test]
    fn the_threshold_and_the_cheap_check_exist() {
        assert!(min_wait() >= Duration::from_micros(1));
        // Reading the mode twice gives the same answer.
        assert_eq!(enabled(), enabled());
    }
}
