//! Encoding scopes, process-wide, so the process can end without a thread
//! in the middle of encoding Metal work (open-bugs H, 5 Dec 2026).
//!
//! An encoder lives in the autorelease pool of the thread that made it
//! until that pool is popped. When a thread is ended while it encodes
//! (the quit file's `TerminateThread`, or `ExitProcess` ending the other
//! threads), Wine's `abort_thread` exits it through `pthread_exit`, whose
//! TLS cleanup pops its pools: an encoder not yet ended is released
//! without `endEncoding`, Metal asserts ("Command encoder released without
//! endEncoding") and calls `abort()`, and Wine's signal handler never
//! returns from that on a dying thread. The process then spins with a
//! drawable's IOSurface held; the WindowServer blocked 32 s on it, its
//! watchdog killed it, and the whole GUI session went (07:30, 5 Dec).
//!
//! Every scope that encodes (an `ExecuteCommandLists` submission, a
//! present, a MetalFX or frame-generation dispatch) runs inside an
//! [`Encoding`]: the gate below, and the scope's own autorelease pool,
//! popped when the scope ends, after its encoders are ended. Ending the
//! process first [`close`]s the gate: scopes under way finish, and a thread
//! that would start one waits there for the end instead (no new title
//! submission is encoded). Then the flights in the air land ([`land`]),
//! and only then are threads ended.
//!
//! Our D3D12 (`d3d12.dll`) and Tarpon itself are separate modules, each
//! with its own copy of this crate's statics, so the gate's state is in a
//! small section shared by name within the process, which every module
//! maps.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::{Handle, Winemetal};

/// The gate's state, one per process.
#[repr(C)]
struct Shared {
    /// Threads inside an encoding scope (each counted once, at its
    /// outermost scope).
    active: AtomicU32,
    /// 1 once the process is ending: no new scope starts.
    closing: AtomicU32,
    /// A module's `extern "system" fn(timeout_ms: u32) -> u32` that lands
    /// every flight it has in the air and says how many were left (0: none
    /// registered).
    land: AtomicUsize,
    /// Features the GPU guard dropped (bits of `gpu_guard::feature`).
    degraded: AtomicU32,
}

/// The process's gate: the section named after the process, mapped once
/// per module (and never unmapped); our own static outside Windows, or if
/// the section cannot be made.
fn shared() -> &'static Shared {
    static FALLBACK: Shared = Shared {
        active: AtomicU32::new(0),
        closing: AtomicU32::new(0),
        land: AtomicUsize::new(0),
        degraded: AtomicU32::new(0),
    };
    #[cfg(windows)]
    {
        static MAPPED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let at = *MAPPED.get_or_init(map_shared);
        if at != 0 {
            // SAFETY: a mapping of at least `size_of::<Shared>()` bytes,
            // zeroed when made, alive for the process's life; its fields are
            // atomics, so every module may use it at once.
            return unsafe { &*(at as *const Shared) };
        }
    }
    &FALLBACK
}

/// Maps the process's section, `Local\tarpon-encoding-<pid>`: its address,
/// 0 if it cannot be made.
#[cfg(windows)]
fn map_shared() -> usize {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, PAGE_READWRITE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    // SAFETY: plain query.
    let pid = unsafe { GetCurrentProcessId() };
    let name: Vec<u16> = format!("Local\\tarpon-encoding-{pid}")
        .encode_utf16()
        .chain([0])
        .collect();
    // SAFETY: a page-file section of a few bytes, opened if another module
    // made it first; the handle stays open for the process's life, so the
    // section does too.
    unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE,
            0,
            size_of::<Shared>() as u32,
            name.as_ptr(),
        );
        if section.is_null() {
            return 0;
        }
        MapViewOfFile(section, FILE_MAP_ALL_ACCESS, 0, 0, size_of::<Shared>()).Value as usize
    }
}

/// Drops `features` (process-wide); true if one was not dropped before.
pub(crate) fn degrade(features: u32) -> bool {
    shared().degraded.fetch_or(features, Ordering::SeqCst) & features != features
}

/// The features dropped so far.
pub(crate) fn degraded_mask() -> u32 {
    shared().degraded.load(Ordering::Relaxed)
}

std::thread_local! {
    /// This thread's scopes, nested.
    static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// One thread inside an encoding scope, until dropped ([`enter`]). It
/// stays on the thread that entered (not `Send`): the nesting is counted
/// per thread.
#[must_use = "the scope ends when this is dropped"]
pub struct Scope(std::marker::PhantomData<*const ()>);

/// Enters an encoding scope. While the process is ending ([`close`]), a
/// thread outside any scope waits here for the end and never returns; a
/// scope inside another always goes on, so the outer one can finish.
pub fn enter() -> Scope {
    let depth = DEPTH.with(std::cell::Cell::get);
    if depth == 0 {
        let s = shared();
        // Counted before the gate is read, and the gate set before the
        // count is read (both sequentially consistent): either this thread
        // sees the gate closed and backs out, or the closer sees it inside.
        s.active.fetch_add(1, Ordering::SeqCst);
        if s.closing.load(Ordering::SeqCst) != 0 {
            s.active.fetch_sub(1, Ordering::SeqCst);
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
    }
    DEPTH.with(|d| d.set(depth + 1));
    Scope(std::marker::PhantomData)
}

impl Drop for Scope {
    fn drop(&mut self) {
        let depth = DEPTH.with(std::cell::Cell::get).saturating_sub(1);
        DEPTH.with(|d| d.set(depth));
        if depth == 0 {
            shared().active.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Threads inside an encoding scope now.
pub fn active() -> u32 {
    shared().active.load(Ordering::SeqCst)
}

/// Whether the process is ending ([`close`]).
pub fn closing() -> bool {
    shared().closing.load(Ordering::SeqCst) != 0
}

/// Closes the gate for the end of the process: no scope starts any more,
/// and this waits up to `limit` for those under way to end. How many were
/// still inside one then (0: none, the process may end).
///
/// Call it from a thread outside any scope.
pub fn close(limit: Duration) -> u32 {
    let s = shared();
    s.closing.store(1, Ordering::SeqCst);
    let until = Instant::now() + limit;
    loop {
        let left = s.active.load(Ordering::SeqCst);
        if left == 0 || Instant::now() >= until {
            return left;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// What [`register_landing`] takes: lands every flight in the air within
/// `timeout_ms` and returns how many were left.
pub type Landing = unsafe extern "system" fn(timeout_ms: u32) -> u32;

/// The module that submits Metal work (our D3D12) says how its flights in
/// the air land, for [`land`].
pub fn register_landing(landing: Landing) {
    shared().land.store(landing as usize, Ordering::SeqCst);
}

/// Lands every flight in the air, waiting up to `limit`: how many were
/// left, `None` if no module registered a landing.
pub fn land(limit: Duration) -> Option<u32> {
    let at = shared().land.load(Ordering::SeqCst);
    if at == 0 {
        return None;
    }
    // SAFETY: a function registered by a module of this process, which
    // stays loaded until it ends, of the type `Landing`.
    let landing = unsafe { std::mem::transmute::<usize, Landing>(at) };
    // SAFETY: as above.
    Some(unsafe { landing(limit.as_millis().min(u128::from(u32::MAX)) as u32) })
}

/// An encoding scope with an autorelease pool of its own: [`enter`]ed and
/// the pool pushed when made; the pool popped, then the scope left, when
/// dropped. Encoders made inside are ended before it ends.
#[must_use = "the scope ends when this is dropped"]
pub struct Encoding {
    wm: &'static Winemetal,
    pool: Handle,
    _scope: Scope,
}

impl Encoding {
    /// Enters a scope and pushes its pool, on this thread.
    pub fn begin(wm: &'static Winemetal) -> Self {
        let scope = enter();
        // SAFETY: a winemetal call; the pool is popped on this thread when
        // the scope ends.
        let pool = unsafe { (wm.NSAutoreleasePool_alloc_init)() };
        Encoding {
            wm,
            pool,
            _scope: scope,
        }
    }
}

impl Drop for Encoding {
    fn drop(&mut self) {
        // SAFETY: the pool this scope pushed, popped once, on its thread.
        unsafe { (self.wm.NSObject_release)(self.pool) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The gate's arithmetic on one thread: nested scopes count once, and
    /// a closed gate is open again for the next test.
    fn reset() {
        let s = shared();
        s.closing.store(0, Ordering::SeqCst);
        s.land.store(0, Ordering::SeqCst);
    }

    #[test]
    fn nested_scopes_count_once_and_end_with_the_outermost() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let before = active();
        let outer = enter();
        assert_eq!(active(), before + 1);
        let inner = enter();
        assert_eq!(active(), before + 1, "a nested scope counts once");
        drop(inner);
        assert_eq!(active(), before + 1);
        drop(outer);
        assert_eq!(active(), before);
    }

    /// Closing waits for a scope under way to end; a thread that comes to
    /// the gate after it closed never gets in; a scope nested in one under
    /// way still does.
    #[test]
    fn closing_waits_for_scopes_and_keeps_new_ones_out() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let (inside, entered) = std::sync::mpsc::channel();
        let (finish, finished) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            let outer = enter();
            inside.send(()).unwrap();
            finished.recv().unwrap();
            // The gate is closed now: a nested scope still goes on.
            let nested = enter();
            drop(nested);
            drop(outer);
        });
        entered.recv().unwrap();
        let closer = std::thread::spawn(|| close(Duration::from_secs(10)));
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            closing() && !closer.is_finished(),
            "waits for the scope under way"
        );
        // A thread arriving now stays out.
        let (came, got_in) = std::sync::mpsc::channel();
        let late = std::thread::spawn(move || {
            let _scope = enter();
            let _ = came.send(());
        });
        finish.send(()).unwrap();
        worker.join().unwrap();
        assert_eq!(closer.join().unwrap(), 0, "every scope ended");
        assert!(
            got_in.recv_timeout(Duration::from_millis(200)).is_err(),
            "the late thread waits"
        );
        assert!(!late.is_finished());
        // (The late thread stays parked; the process ends it.)
        std::mem::forget(late);
        reset();
    }

    /// Closing gives up after its limit and says how many are still inside.
    #[test]
    fn closing_gives_up_after_its_limit() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let before = active();
        let scope = enter();
        let at = Instant::now();
        assert_eq!(close(Duration::from_millis(30)), before + 1);
        assert!(at.elapsed() >= Duration::from_millis(30));
        drop(scope);
        reset();
    }

    /// A registered landing is called with the limit in milliseconds.
    #[test]
    fn landing_calls_the_registered_module() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        assert_eq!(land(Duration::from_secs(1)), None);
        static ASKED: AtomicU32 = AtomicU32::new(0);
        unsafe extern "system" fn landing(timeout_ms: u32) -> u32 {
            ASKED.store(timeout_ms, Ordering::SeqCst);
            3
        }
        register_landing(landing);
        assert_eq!(land(Duration::from_millis(1500)), Some(3));
        assert_eq!(ASKED.load(Ordering::SeqCst), 1500);
        reset();
    }

    /// The gate is process-wide state: these tests take turns.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
}
