//! `TARPON_HANG_DUMP=1` (off by default): a watchdog for freezes in which
//! the title stops submitting and nothing says why.
//!
//! Our threads mark where they wait, what they hold and what they are in
//! ([`waits`], [`lock`], [`within`]) at the locks and waits a frame goes
//! through: the queues' drain and held-work locks, `Host::submitted`, the
//! flight state's waits, the launch worker, the heap syncs' gate
//! (`TARPON_PREP_OVERLAP`) and parts (`TARPON_SYNC_PARALLEL`), the
//! landing, texture readbacks, the title-memory guards, direct memory's
//! mapping batches and the host GPU fence waits. A mark is a slot in a
//! fixed table, taken and given back with a few atomics; off, a mark costs
//! one load.
//!
//! When neither a host submission nor a present happened for
//! [`QUIET`] while the game runs, the watchdog logs every mark (thread,
//! name, what, for how long), the state of the queues and flights as far as
//! it can be read without waiting for a lock, and our D3D12's own state
//! (`TarponHangReport`): so the next freeze names its cause. Again every
//! [`AGAIN`] while it lasts.

#![cfg_attr(not(windows), allow(dead_code))]
use std::sync::OnceLock;
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// What a mark names: a `static` of the caller's, so a slot holds one
/// pointer.
pub(crate) struct Label(pub(crate) &'static str);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum Kind {
    Waits = 1,
    Holds = 2,
    Within = 3,
}

struct Slot {
    label: AtomicPtr<Label>,
    kind: AtomicU8,
    thread: AtomicU32,
    since_ms: AtomicU64,
}

const SLOTS: usize = 1024;

static TABLE: [Slot; SLOTS] = [const {
    Slot {
        label: AtomicPtr::new(std::ptr::null_mut()),
        kind: AtomicU8::new(0),
        thread: AtomicU32::new(0),
        since_ms: AtomicU64::new(0),
    }
}; SLOTS];

/// Where the next search for a free slot starts.
static NEXT: AtomicUsize = AtomicUsize::new(0);

/// No progress for this long while the game runs: a dump.
pub(crate) const QUIET: Duration = Duration::from_secs(10);
/// While it lasts, a dump again this often.
const AGAIN: Duration = Duration::from_secs(60);

/// Tests: marks are kept whatever the switch says.
#[cfg(test)]
pub(crate) static TEST_ON: AtomicBool = AtomicBool::new(false);

/// `TARPON_HANG_DUMP=1`.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if TEST_ON.load(Ordering::Relaxed) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_HANG_DUMP");
        if on {
            tracing::info!(
                quiet_s = QUIET.as_secs(),
                "hang watchdog: with no host submission and no present for a while, every lock and wait \
                 our threads are in is logged (TARPON_HANG_DUMP=1)"
            );
        }
        on
    })
}

fn epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn now_ms() -> u64 {
    epoch().elapsed().as_millis() as u64
}

#[cfg(windows)]
fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

#[cfg(not(windows))]
fn thread_id() -> u32 {
    0
}

/// A mark in the table, given back when dropped.
#[must_use]
pub(crate) struct Mark(usize);

impl Mark {
    const NONE: Mark = Mark(usize::MAX);

    /// The wait is over: the mark says the thread holds what it waited for,
    /// from now on.
    pub(crate) fn acquired(&self) {
        if let Some(slot) = TABLE.get(self.0) {
            slot.kind.store(Kind::Holds as u8, Ordering::Relaxed);
            slot.since_ms.store(now_ms(), Ordering::Release);
        }
    }
}

impl Drop for Mark {
    fn drop(&mut self) {
        if let Some(slot) = TABLE.get(self.0) {
            slot.label.store(std::ptr::null_mut(), Ordering::Release);
        }
    }
}

fn mark(kind: Kind, label: &'static Label) -> Mark {
    if !on() {
        return Mark::NONE;
    }
    let ptr = std::ptr::from_ref(label).cast_mut();
    let start = NEXT.fetch_add(1, Ordering::Relaxed);
    for k in 0..SLOTS {
        let i = (start + k) % SLOTS;
        let slot = &TABLE[i];
        if slot.label.load(Ordering::Relaxed).is_null()
            && slot
                .label
                .compare_exchange(
                    std::ptr::null_mut(),
                    ptr,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
        {
            slot.kind.store(kind as u8, Ordering::Relaxed);
            slot.thread.store(thread_id(), Ordering::Relaxed);
            slot.since_ms.store(now_ms(), Ordering::Release);
            return Mark(i);
        }
    }
    Mark::NONE
}

/// The calling thread waits for `label` until the mark is dropped (or
/// [`Mark::acquired`]).
pub(crate) fn waits(label: &'static Label) -> Mark {
    mark(Kind::Waits, label)
}

/// The calling thread is in `label` until the mark is dropped.
pub(crate) fn within(label: &'static Label) -> Mark {
    mark(Kind::Within, label)
}

/// A mutex taken with a mark: waiting for it, then holding it.
pub(crate) struct Locked<'a, T> {
    guard: std::sync::MutexGuard<'a, T>,
    _mark: Mark,
}

impl<T> std::ops::Deref for Locked<'_, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.guard
    }
}

impl<T> std::ops::DerefMut for Locked<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.guard
    }
}

/// Locks `mutex` (a poisoned one too), marked as waiting for, then holding,
/// `label`.
pub(crate) fn lock<'a, T>(mutex: &'a std::sync::Mutex<T>, label: &'static Label) -> Locked<'a, T> {
    let mark = waits(label);
    let guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
    mark.acquired();
    Locked { guard, _mark: mark }
}

// ---------------------------------------------------------------------------
// Progress and the watchdog.

/// When the last host submission or present happened ([`progress`]), in
/// milliseconds since the first mark; 0: none yet.
static LAST: AtomicU64 = AtomicU64::new(0);

/// A host submission was handed to the GPU, or a frame presented.
pub(crate) fn progress() {
    if !on() {
        return;
    }
    LAST.store(now_ms().max(1), Ordering::Relaxed);
    start();
}

fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("tarpon hang watch".into())
            .spawn(watch);
    });
}

fn watch() {
    let mut dumped_for = 0u64;
    let mut dumped_at = 0u64;
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let last = LAST.load(Ordering::Relaxed);
        let now = now_ms();
        if last == 0 || now.saturating_sub(last) < QUIET.as_millis() as u64 {
            continue;
        }
        if dumped_for == last && now.saturating_sub(dumped_at) < AGAIN.as_millis() as u64 {
            continue;
        }
        dumped_for = last;
        dumped_at = now;
        dump(Duration::from_millis(now - last));
    }
}

/// One line of the dump per mark, oldest first.
fn marks() -> Vec<String> {
    let now = now_ms();
    let mut found: Vec<(u64, String)> = Vec::new();
    for slot in &TABLE {
        let label = slot.label.load(Ordering::Acquire);
        if label.is_null() {
            continue;
        }
        let since = slot.since_ms.load(Ordering::Acquire);
        let thread = slot.thread.load(Ordering::Relaxed);
        let kind = match slot.kind.load(Ordering::Relaxed) {
            1 => "waits for",
            2 => "holds",
            _ => "is in",
        };
        // SAFETY: labels are statics.
        let what = unsafe { (*label).0 };
        found.push((
            since,
            format!(
                "  thread {thread:#x} ({}) {kind} {what} for {:.1} s",
                thread_name(thread),
                now.saturating_sub(since) as f64 / 1e3
            ),
        ));
    }
    found.sort_by_key(|(since, _)| *since);
    found.into_iter().map(|(_, line)| line).collect()
}

/// Logs what every marked thread waits for, holds and is in, and the
/// states that can be read without waiting.
pub(crate) fn dump(quiet: Duration) {
    let mut text = format!(
        "hang watchdog (TARPON_HANG_DUMP): no host submission and no present for {:.1} s; marks, oldest first:",
        quiet.as_secs_f64()
    );
    for line in marks() {
        text.push('\n');
        text += &line;
    }
    for state in states() {
        text += "\n  ";
        text += &state;
    }
    tracing::error!("{text}");
    eprintln!("{text}");
    d3d12_report();
    let reporters = REPORTERS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for report in reporters {
        report();
    }
    let stacks = STACK_REPORTERS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if stacks.is_empty() {
        return;
    }
    // Cold compiles under way (a shader set that changed: every shader is cold, the
    // pool makes them for seconds): the quiet is the title waiting for them, not a
    // freeze, and suspending the pool's threads to read their stacks once left
    // pipeline making stuck for good (the g1-all run of 15 Dec). The next dump,
    // after [`AGAIN`], looks again; it unwinds once the pool makes nothing for a
    // while.
    #[cfg(windows)]
    if let Some(queued) = crate::pipeline::being_made() {
        let text = format!(
            "hang watchdog: no host submission and no present for {:.1} s while {queued} pipelines are being made (cold compiles under way); no thread stacks this time",
            quiet.as_secs_f64()
        );
        tracing::warn!("{text}");
        eprintln!("{text}");
        return;
    }
    for report in stacks {
        report();
    }
}

/// What a dump runs after the reporters, unless pipelines are being made (the
/// thread stacks: they suspend threads).
static STACK_REPORTERS: std::sync::Mutex<Vec<fn()>> = std::sync::Mutex::new(Vec::new());

/// Adds `report` to what a hang dump runs when no pipelines are being made
/// (a reporter that suspends threads to read them).
pub fn add_stack_reporter(report: fn()) {
    STACK_REPORTERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(report);
}

/// What every dump runs after its own lines: other crates' reports, such
/// as the loader's read of the title's spinning threads (`TARPON_HANG_SPIN`).
static REPORTERS: std::sync::Mutex<Vec<fn()>> = std::sync::Mutex::new(Vec::new());

/// Adds `report` to what every hang dump runs (`TARPON_HANG_DUMP=1`).
pub fn add_reporter(report: fn()) {
    REPORTERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(report);
}

/// The states of the queues, flights and syncs, read without waiting.
fn states() -> Vec<String> {
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut out = Vec::new();
    #[cfg(windows)]
    {
        out.push(crate::queue::hang_state());
        if let Some(host) = crate::host::host() {
            out.push(host.hang_state());
        }
        out.push(crate::host::flight_hang_state());
        out.push(crate::prep_overlap::hang_state());
    }
    out
}

/// Our D3D12's own state (`TarponHangReport`, printed by it), where it is
/// the host's.
#[cfg(windows)]
fn d3d12_report() {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: plain module queries; the export takes nothing and returns
    // nothing.
    unsafe {
        let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
        if module.is_null() {
            return;
        }
        if let Some(f) = GetProcAddress(module, c"TarponHangReport".as_ptr().cast()) {
            let f: unsafe extern "system" fn() = std::mem::transmute(f);
            f();
        }
    }
}

#[cfg(not(windows))]
fn d3d12_report() {}

/// A thread's name (its description), if it has one.
#[cfg(windows)]
fn thread_name(id: u32) -> String {
    use windows_sys::Win32::Foundation::{CloseHandle, LocalFree};
    use windows_sys::Win32::System::Threading::{
        GetThreadDescription, OpenThread, THREAD_QUERY_LIMITED_INFORMATION,
    };
    // SAFETY: plain queries on a thread handle we open and close; the
    // description is freed with `LocalFree` as the call asks.
    unsafe {
        let handle = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, id);
        if handle.is_null() {
            return String::new();
        }
        let mut name: *mut u16 = std::ptr::null_mut();
        let hr = GetThreadDescription(handle, &mut name);
        CloseHandle(handle);
        if hr < 0 || name.is_null() {
            return String::new();
        }
        let mut len = 0;
        while *name.add(len) != 0 && len < 256 {
            len += 1;
        }
        let out = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
        LocalFree(name.cast());
        out
    }
}

#[cfg(not(windows))]
fn thread_name(_id: u32) -> String {
    String::new()
}

/// Tests: the marks as the dump gives them.
#[cfg(test)]
pub(crate) fn marks_for_test() -> Vec<String> {
    marks()
}

/// `what` of a mutex for the dump, without waiting: `held` while another
/// thread has it, else what `f` reads of it.
pub(crate) fn try_state<T>(
    mutex: &std::sync::Mutex<T>,
    what: &str,
    f: impl FnOnce(&T) -> String,
) -> String {
    match mutex.try_lock() {
        Ok(g) => format!("{what}: free ({})", f(&g)),
        Err(std::sync::TryLockError::Poisoned(e)) => {
            format!("{what}: poisoned ({})", f(&e.into_inner()))
        }
        Err(std::sync::TryLockError::WouldBlock) => format!("{what}: held"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static L: Label = Label("a test lock");

    /// The tests share the switch and the table: one at a time.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn marks_name_their_thread_and_go_when_dropped() {
        let _serial = serial();
        TEST_ON.store(true, Ordering::Relaxed);
        let m = std::sync::Mutex::new(5u32);
        {
            let g = lock(&m, &L);
            assert_eq!(*g, 5);
            assert!(
                marks_for_test()
                    .iter()
                    .any(|l| l.contains("holds a test lock")),
                "{:?}",
                marks_for_test()
            );
        }
        assert!(!marks_for_test().iter().any(|l| l.contains("a test lock")));
        let w = waits(&L);
        assert!(
            marks_for_test()
                .iter()
                .any(|l| l.contains("waits for a test lock"))
        );
        drop(w);
        TEST_ON.store(false, Ordering::Relaxed);
    }

    static REPORTED: AtomicBool = AtomicBool::new(false);

    fn note_report() {
        REPORTED.store(true, Ordering::SeqCst);
    }

    /// Another crate's reporter runs after the dump's own lines.
    #[test]
    fn a_dump_runs_the_reporters_added() {
        let _serial = serial();
        add_reporter(note_report);
        dump(Duration::from_secs(11));
        assert!(REPORTED.load(Ordering::SeqCst));
    }

    /// A dump with marks held reads every state without waiting and
    /// returns (our D3D12's report too, where it is loaded).
    #[test]
    fn a_dump_with_marks_held_returns() {
        let _serial = serial();
        TEST_ON.store(true, Ordering::Relaxed);
        let m = std::sync::Mutex::new(());
        let held = lock(&m, &L);
        let waiting = within(&L);
        dump(Duration::from_secs(12));
        drop((held, waiting));
        TEST_ON.store(false, Ordering::Relaxed);
    }
}
