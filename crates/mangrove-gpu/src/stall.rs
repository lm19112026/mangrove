//! What our threads are waiting for when the title stops making frames.
//!
//! After larp-tracy's `stall.rs` (the Marvisak/VIctory sibling, closer to
//! us than BareMetalVI): each thread that waits at one of our locks or for
//! the card notes what it waits for in a slot of its own ([`doing`]: a
//! word, an argument, and since when), and puts back what it noted before
//! when the wait ends. The noting is a few atomic stores into the thread's
//! own cache line, made only where a thread is about to block (a lock
//! found held, a flight waited on), so it costs nothing on the paths that
//! do not wait.
//!
//! A thread of ours ([`start`], `mangrove-stall`) looks at the frame count
//! ([`crate::frame::current`]) every 100 ms. When no frame has begun for
//! `MANGROVE_STALL_S` seconds (0, the default: never — the notes and the
//! watcher stay off) it says, once per stall and again at three times it
//! (what moved between the two tells a slow wait from a stuck one): every
//! slot that is not idle — the thread (its id and name), what it waits
//! for, and for how long — and the state of the two pump locks it can look
//! at without waiting (`SUBMIT_DRAIN`, `HELD`: held or free, and the
//! thread that last took each, [`took`]).
//!
//! The P3 story reads here: the 95.6 ms a frame is the submit worker
//! waiting for `SUBMIT_DRAIN` while a present holds it. When a run stops
//! making frames, this says who waits for whom — a title thread, the
//! worker, a sync, or the card — instead of only that a frame was long.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

/// What a thread is doing, as noted in its slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub(crate) enum Doing {
    /// Nothing noted (running, or never waited).
    Nothing = 0,
    /// A kept thread with nothing to do.
    Idle,
    /// Waiting for the queues' pump lock (`crate::queue`'s `SUBMIT_DRAIN`).
    DrainLock,
    /// Waiting for the held work's lock (`crate::queue`'s `HELD`).
    HeldLock,
    /// Waiting for a descriptor slot's publication lock
    /// (`crate::descriptor::host::HostHeap`'s `made`, a stripe or the
    /// batch writer over all of them).
    SlotLock,
    /// Waiting for the shader-visible heaps' lock
    /// (`crate::descriptor::SHADER_HEAPS`).
    HeapsLock,
    /// Waiting for the GPU to be idle around a view heap's fill
    /// (`Host::quiet`).
    Quiet,
    /// Waiting for the card (a flight's landing, a fence).
    CardWait,
}

impl Doing {
    fn from(n: u32) -> Doing {
        const ALL: [Doing; 8] = [
            Doing::Nothing,
            Doing::Idle,
            Doing::DrainLock,
            Doing::HeldLock,
            Doing::SlotLock,
            Doing::HeapsLock,
            Doing::Quiet,
            Doing::CardWait,
        ];
        ALL.get(n as usize).copied().unwrap_or(Doing::Nothing)
    }
}

/// Threads with a slot at most; later ones note nothing.
const SLOTS: usize = 64;

/// A cache line of its own: only its thread writes it, and a slot shared
/// a line with two others before (each store of one thread took the line
/// from the others).
#[repr(align(64))]
struct Slot {
    /// The thread's id (0: free).
    thread: AtomicU32,
    what: AtomicU32,
    arg: AtomicU64,
    /// Milliseconds since the process's clock began, as [`COARSE`] had it.
    since: AtomicU64,
}

static SLOT: [Slot; SLOTS] = [const {
    Slot {
        thread: AtomicU32::new(0),
        what: AtomicU32::new(0),
        arg: AtomicU64::new(0),
        since: AtomicU64::new(0),
    }
}; SLOTS];

/// The process's clock in milliseconds ([`now_ms`]) as the thread that
/// watches for stalls last read it (every 100 ms): what a note stores,
/// with no clock read of its own.
static COARSE: AtomicU64 = AtomicU64::new(0);

/// [`COARSE`], or the clock itself while nothing keeps it (the watching
/// thread not started, or `MANGROVE_STALL_S=0`).
fn coarse() -> u64 {
    match COARSE.load(Relaxed) {
        0 => now_ms(),
        at => at,
    }
}

static TAKEN: AtomicU32 = AtomicU32::new(0);

thread_local! {
    /// This thread's slot (`u32::MAX`: none yet; `SLOTS`: none left).
    static MINE: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
}

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

fn slot() -> Option<&'static Slot> {
    let i = MINE.try_with(|m| {
        if m.get() == u32::MAX {
            let i = TAKEN.fetch_add(1, Relaxed).min(SLOTS as u32);
            if (i as usize) < SLOTS {
                SLOT[i as usize].thread.store(thread_id(), Relaxed);
            }
            m.set(i);
        }
        m.get()
    });
    i.ok().and_then(|i| SLOT.get(i as usize))
}

/// What [`doing`] returns: puts the slot back as it was when dropped.
pub(crate) struct Noted(Option<(u32, u64, u64)>);

impl Drop for Noted {
    fn drop(&mut self) {
        if let (Some((what, arg, since)), Some(s)) = (self.0, slot()) {
            s.what.store(what, Relaxed);
            s.arg.store(arg, Relaxed);
            s.since.store(since, Relaxed);
        }
    }
}

/// Notes in this thread's slot that it is doing `what` (at `arg`) until
/// what this returns is dropped: plain stores into the thread's own cache
/// line, the time from [`COARSE`]. With `MANGROVE_STALL_S=0` nothing is
/// noted and the stores are skipped.
pub(crate) fn doing(what: Doing, arg: u64) -> Noted {
    if after_s() == 0 {
        return Noted(None);
    }
    let Some(s) = slot() else {
        return Noted(None);
    };
    let before = (
        s.what.load(Relaxed),
        s.arg.load(Relaxed),
        s.since.load(Relaxed),
    );
    s.arg.store(arg, Relaxed);
    s.since.store(coarse(), Relaxed);
    s.what.store(what as u32, Relaxed);
    Noted(Some(before))
}

/// The lock `which` ([`LOCK_NAMES`]) was last taken by, and when
/// ([`COARSE`]).
pub(crate) static TAKER: [[AtomicU64; 2]; 2] = [const { [const { AtomicU64::new(0) }; 2] }; 2];

/// [`LOCK_NAMES`]' order: the two pump locks' state is said on a stall.
pub(crate) const LOCK_NAMES: [&str; 2] = ["the queues' pump lock", "the held work's lock"];

/// This thread took lock `which` of [`TAKER`]. Stored only where it
/// changes: a thread that takes the lock again and again within the same
/// tenth of a second reads the line and leaves it shared.
pub(crate) fn took(which: usize) {
    let (thread, at) = (u64::from(thread_id()), coarse());
    if TAKER[which][0].load(Relaxed) != thread {
        TAKER[which][0].store(thread, Relaxed);
    }
    if TAKER[which][1].load(Relaxed) != at {
        TAKER[which][1].store(at, Relaxed);
    }
}

/// The seconds without a new frame after which the stall is said
/// (`MANGROVE_STALL_S`, 0 by default: never, and nothing is noted).
fn after_s() -> u64 {
    static S: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("MANGROVE_STALL_S")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// Starts the thread that watches for stalls, once (`MANGROVE_STALL_S=0`:
/// no watcher and no notes, [`doing`] notes nothing).
pub(crate) fn start() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if after_s() == 0 {
        return;
    }
    ONCE.call_once(|| {
        COARSE.store(now_ms(), Relaxed);
        let _ = std::thread::Builder::new()
            .name("mangrove-stall".into())
            .spawn(|| {
                let mut frame = crate::frame::current();
                let mut since = std::time::Instant::now();
                // Said at the time, and once more at three times it (what
                // moved between the two tells a slow wait from a stuck one).
                let mut said = 0;
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    COARSE.store(now_ms(), Relaxed);
                    let now = crate::frame::current();
                    if now != frame {
                        (frame, since, said) = (now, std::time::Instant::now(), 0);
                        continue;
                    }
                    let s = since.elapsed().as_secs();
                    if (said == 0 && s >= after_s()) || (said == 1 && s >= 3 * after_s()) {
                        said += 1;
                        say(&format!("no frame begun for {s} s (frame {frame})"));
                    }
                }
            });
    });
}

/// The name a thread was given (`SetThreadDescription`), if any.
fn name_of(thread: u32) -> String {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
    };
    // SAFETY: a handle opened and closed here; the description is the
    // system's string, freed with `LocalFree`.
    unsafe {
        let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, thread);
        if handle.is_null() {
            return String::new();
        }
        let mut text: *mut u16 = std::ptr::null_mut();
        let ok = GetThreadDescription(handle, &mut text) >= 0 && !text.is_null();
        let mut name = String::new();
        if ok {
            let mut n = 0;
            while *text.add(n) != 0 && n < 256 {
                n += 1;
            }
            name = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
            windows_sys::Win32::Foundation::LocalFree(text.cast());
        }
        CloseHandle(handle);
        name
    }
}

/// Says what every thread with a slot is waiting for, and the two pump
/// locks' state, under `why`.
pub(crate) fn say(why: &str) {
    let now = now_ms();
    let taken = (TAKEN.load(Relaxed) as usize).min(SLOTS);
    let mut lines = Vec::new();
    let mut idle = 0;
    for s in &SLOT[..taken] {
        let what = Doing::from(s.what.load(Relaxed));
        match what {
            Doing::Nothing => continue,
            Doing::Idle => {
                idle += 1;
                continue;
            }
            _ => {}
        }
        let thread = s.thread.load(Relaxed);
        let arg = s.arg.load(Relaxed);
        lines.push(format!(
            "thread {thread} \"{}\": {what:?} at {arg:#x} for {} ms",
            name_of(thread),
            now.saturating_sub(s.since.load(Relaxed))
        ));
    }
    // The two pump locks: held or free, looked at without waiting (a
    // `try_lock` that succeeds takes and gives the lock straight back),
    // and who last took each.
    let state = |which: usize, held: bool| {
        let (t, at) = (TAKER[which][0].load(Relaxed), TAKER[which][1].load(Relaxed));
        format!(
            "{} {} (last taken by thread {t} \"{}\" {} ms ago)",
            LOCK_NAMES[which],
            if held { "held" } else { "free" },
            name_of(t as u32),
            now.saturating_sub(at)
        )
    };
    let drain_held = crate::queue::drain_lock_held();
    let held_held = crate::queue::held_lock_held();
    let head = format!(
        "stall: {why}; {} threads of ours noted a wait ({idle} more idle); {}",
        lines.len(),
        state(0, drain_held),
    );
    tracing::warn!("{head}");
    tracing::warn!("stall: {}", state(1, held_held));
    for line in &lines {
        tracing::warn!("  stall: {line}");
    }
}
