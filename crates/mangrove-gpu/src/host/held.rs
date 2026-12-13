//! Held launches (`MANGROVE_LAUNCH_HELD=1`, off by default). A host
//! submission prepared behind flights in the air whose shaders mark their
//! writes must not run before those flights have landed: their landing
//! takes the write marks whole (`Early::Marks`). Without the switch the
//! submitting thread lands them first and only then gives the new flight
//! to the queue, so its encoding (our D3D12's `ExecuteCommandLists`) waits
//! for the GPU and the GPU then waits for the encoding. With it, the flight
//! is launched **held** on `mangrove-launch`: our D3D12 encodes it now and
//! commits it only once released (`MangroveExecuteHeld`, `MangroveRelease`,
//! crates/mangrove-d3d12). Whichever thread lands the last flight ahead of
//! it (`mangrove-flight`, or the submitting thread where it lands them)
//! arms what its shaders may write unmarked, after that landing disarmed
//! it, and releases it. The GPU runs the same work in the same order; what
//! moves is the encoding, which overlaps the flights ahead.
//!
//! This module: the switch, the bindings to our D3D12's calls, where a
//! held launch's hold stands ([`HeldLaunch`]) and the frame report's line.
//! The flight side launches held and releases (`flight`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{ID3D12CommandList, ID3D12CommandQueue};
use windows::core::{HRESULT, Interface};

/// Whether a flight that would land the flights ahead of it before its
/// launch because it marks its writes is launched held instead
/// (`MANGROVE_LAUNCH_HELD=1`). Needs `MANGROVE_ASYNC_LAUNCH=1` (the hold
/// begins and the flight is encoded on `mangrove-launch`, while the
/// submitting thread goes on), Flight-1 with `MANGROVE_PREP_AHEAD` (flights
/// prepared behind others), heaps written in place (no
/// `MANGROVE_HEAP_PATCHES`, `MANGROVE_GPU_HEAPS`, `MANGROVE_GPU_VIEWS`: they
/// put the heap writes made at a landing at the next submission's head,
/// which a held one was before) and our D3D12 ([`calls`]).
pub(crate) fn launch_held_enabled() -> bool {
    #[cfg(test)]
    match TEST_LAUNCH_HELD.load(Ordering::Acquire) {
        1 => return false,
        2 => return calls().is_some(),
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("MANGROVE_LAUNCH_HELD");
        if !asked {
            return false;
        }
        let patched = ["MANGROVE_HEAP_PATCHES", "MANGROVE_GPU_HEAPS", "MANGROVE_GPU_VIEWS"]
            .iter()
            .any(|name| std::env::var_os(name).is_some_and(|v| v != "0"));
        let needs = super::flight::async_launch_enabled()
            && super::flight::flight1_enabled()
            && super::flight::prep_ahead_enabled()
            && !patched
            && calls().is_some();
        if needs {
            tracing::info!(
                "a flight whose shaders mark their writes is launched held behind the flights ahead and released \
                 once they landed (MANGROVE_LAUNCH_HELD=1)"
            );
        } else {
            tracing::warn!(
                "MANGROVE_LAUNCH_HELD needs MANGROVE_ASYNC_LAUNCH=1, Flight-1 with MANGROVE_PREP_AHEAD, heaps written \
                 in place (no MANGROVE_HEAP_PATCHES, MANGROVE_GPU_HEAPS, MANGROVE_GPU_VIEWS) and our D3D12 \
                 (MangroveExecuteHeld): off"
            );
        }
        needs
    })
}

/// Tests: 0 as the environment says, 1 off, 2 on (where our D3D12 holds).
#[cfg(test)]
pub(crate) static TEST_LAUNCH_HELD: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

type ExecuteHeld = unsafe extern "system" fn(
    *mut std::ffi::c_void,
    *const Option<ID3D12CommandList>,
    u32,
) -> HRESULT;
type Release = unsafe extern "system" fn(*mut std::ffi::c_void) -> HRESULT;
type HoldState = unsafe extern "system" fn() -> u32;

/// Our D3D12's hold calls (crates/mangrove-d3d12: `MangroveExecuteHeld`,
/// `MangroveRelease`, `MangroveHoldState`); `None` where the host D3D12 is
/// not ours.
struct Calls {
    held: ExecuteHeld,
    release: Release,
    state: HoldState,
}

fn calls() -> Option<&'static Calls> {
    static FOUND: OnceLock<Option<Calls>> = OnceLock::new();
    FOUND
        .get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            // SAFETY: plain module queries with NUL-terminated names; each
            // export has the signature its type names.
            unsafe {
                let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
                if module.is_null() {
                    return None;
                }
                let held = GetProcAddress(module, c"MangroveExecuteHeld".as_ptr().cast())?;
                let release = GetProcAddress(module, c"MangroveRelease".as_ptr().cast())?;
                let state = GetProcAddress(module, c"MangroveHoldState".as_ptr().cast())?;
                Some(Calls {
                    held: std::mem::transmute::<unsafe extern "system" fn() -> isize, ExecuteHeld>(
                        held,
                    ),
                    release: std::mem::transmute::<unsafe extern "system" fn() -> isize, Release>(
                        release,
                    ),
                    state: std::mem::transmute::<unsafe extern "system" fn() -> isize, HoldState>(
                        state,
                    ),
                })
            }
        })
        .as_ref()
}

/// Whether a flight may be launched held now: our D3D12's calls are there
/// and no hold of its lasts (one at a time).
pub(crate) fn available() -> bool {
    let Some(c) = calls() else {
        return false;
    };
    // SAFETY: our D3D12's export, no arguments.
    unsafe { (c.state)() == 0 }
}

/// Begins a hold of our D3D12 on `queue` with no lists: whatever is
/// executed and signalled after it stays uncommitted until [`release`].
/// False where our D3D12 refused (or is not there): nothing held.
pub(crate) fn begin(queue: &ID3D12CommandQueue) -> bool {
    let Some(c) = calls() else {
        return false;
    };
    // SAFETY: our queue; no lists.
    unsafe { (c.held)(queue.as_raw(), std::ptr::null(), 0) == HRESULT(0) }
}

/// Releases the hold [`begin`] began: what it held is committed in order.
/// False where nothing was held (the watchdog released it).
pub(crate) fn release(queue: &ID3D12CommandQueue) -> bool {
    let Some(c) = calls() else {
        return false;
    };
    // SAFETY: our queue.
    unsafe { (c.release)(queue.as_raw()) == HRESULT(0) }
}

/// Where a held launch's hold stands, between `mangrove-launch` (which begins
/// it, [`HeldLaunch::begun`]) and the thread that lands the flights ahead
/// (which releases it, [`HeldLaunch::release`]).
#[derive(Default)]
pub(crate) struct HeldLaunch {
    state: Mutex<Hold>,
    changed: Condvar,
}

/// [`HeldLaunch`]'s state.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Hold {
    /// `mangrove-launch` has yet to begin the hold.
    #[default]
    Unasked,
    /// Our D3D12 holds the flight and what follows it until the release.
    Holding,
    /// Our D3D12 refused: `mangrove-launch` waits for the release before it
    /// gives the flight to the queue (slower, as exact).
    Refused,
    /// The flights ahead landed and it was armed: released.
    Released,
}

impl HeldLaunch {
    fn lock(&self) -> std::sync::MutexGuard<'_, Hold> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `mangrove-launch` began the hold (`holding`) or our D3D12 refused it.
    pub(crate) fn begun(&self, holding: bool) {
        *self.lock() = if holding {
            Hold::Holding
        } else {
            Hold::Refused
        };
        self.changed.notify_all();
    }

    /// Refused: `mangrove-launch` waits here for the release.
    pub(crate) fn wait_released(&self) {
        let mut s = self.lock();
        while *s != Hold::Released {
            s = self.changed.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The flights ahead landed and it was armed: waits until
    /// `mangrove-launch` began the hold (or was refused), marks it released
    /// and says where it stood. `Holding`: our D3D12's hold is the caller's
    /// to release; `Refused`: `mangrove-launch` goes on now.
    pub(crate) fn release(&self) -> Hold {
        let mut s = self.lock();
        while *s == Hold::Unasked {
            s = self.changed.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        let was = *s;
        *s = Hold::Released;
        drop(s);
        self.changed.notify_all();
        was
    }
}

/// The frame report's counts: flights launched held, of them refused by
/// our D3D12; released by `mangrove-flight` and by the submitting thread;
/// holds the watchdog had released; and the microseconds from the GPU done
/// with the flights ahead to the release (the landing and the arming).
#[derive(Clone, Copy)]
pub(crate) enum Count {
    Held,
    Refused,
    ByFinisher,
    ByWorker,
    TimedOut,
    GapUs,
}

static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) fn add(c: Count, n: u64) {
    COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// The counts, for tests.
#[cfg(test)]
pub(crate) fn counts() -> [u64; 6] {
    COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

/// The frame report's line, per frame over `frames` (none without held
/// launches since the last).
pub(crate) fn log(frames: f64) {
    let c = COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if c.iter().all(|&n| n == 0) {
        return;
    }
    let per = |n: u64| n as f64 / frames;
    let released = c[Count::ByFinisher as usize] + c[Count::ByWorker as usize];
    tracing::info!(
        "held launches (MANGROVE_LAUNCH_HELD=1) per frame: {:.1} launched held ({:.1} refused by our D3D12, \
         launched once released), {:.1} released (by the flight finisher {:.1}, by the submitting thread {:.1}; \
         {:.1} found released by the watchdog); from the GPU done with the flights ahead to the release {:.2} ms \
         ({:.0} us a release)",
        per(c[Count::Held as usize]),
        per(c[Count::Refused as usize]),
        per(released),
        per(c[Count::ByFinisher as usize]),
        per(c[Count::ByWorker as usize]),
        per(c[Count::TimedOut as usize]),
        c[Count::GapUs as usize] as f64 / 1e3 / frames,
        c[Count::GapUs as usize] as f64 / released.max(1) as f64,
    );
}
