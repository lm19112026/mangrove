//! Step 1b of the pipelined landing (`MANGROVE_PIPELAND=mapwait`): the gate
//! our D3D12 asks before it commits a tile mapping (`tiles::reserved`).
//!
//! A flight launched behind a landing waits for it on the GPU
//! (`super::overlap::gpu_wait`). A mapping ordered on the GPU waits for the
//! work committed before it, so for such a flight, hence for its landing;
//! where that landing's staging copies run on the second lane behind the
//! mapping's wait, or need the encoder lock a mapping waited for on the CPU
//! holds, nothing can go first (`crate::pipeland`'s wait graph: a window of
//! three). So a mapping first waits here, on the CPU, holding none of our
//! D3D12's locks, until every landing a GPU wait was announced for has
//! signalled, and our D3D12 asks again under the encoder lock (where
//! nothing else is committed), waiting again if a launch announced a wait
//! meanwhile. Then the mapping waits for GPU work alone.
//!
//! The landings it waits for take `Host::land` only (step 1a.4, which
//! `mapwait` turns on), so a hand-off holding `Host::submitted` may wait. A
//! thread that holds `Host::land` or is landing does not wait (the landing
//! may need it), counted. The overlap watchdog bounds every wait: it
//! signals a landing a GPU wait was pending for 3 s, which ends this wait
//! too.
//!
//! Our D3D12 is told the gate once, at the first announced wait (before it,
//! no wait exists to look for): `MangroveSetMappingGate`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::pipeland::{self, Mapping};

static LOCK: Mutex<()> = Mutex::new(());
static MOVED: Condvar = Condvar::new();
static REGISTERED: AtomicBool = AtomicBool::new(false);

static HANG_MAPWAIT: crate::hang::Label = crate::hang::Label(
    "a tile mapping's wait for the landings flights in the air wait for (MANGROVE_PIPELAND=mapwait)",
);

type Gate = unsafe extern "system" fn(u32) -> u32;
type SetGate = unsafe extern "system" fn(Option<Gate>) -> u32;

/// A launch is about to take a GPU wait for the landing of `value`: our
/// D3D12 gets the gate first (once).
pub(super) fn announce(value: u64) {
    register();
    pipeland::announce(value);
}

/// Whether our D3D12 took the gate.
#[cfg(test)]
pub(crate) fn registered() -> bool {
    REGISTERED.load(Ordering::Acquire)
}

/// Tells our D3D12 the gate, once; told where it is not ours.
fn register() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain module queries with NUL-terminated names; the export
        // has the signature its type names.
        let set = unsafe {
            let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
            if module.is_null() {
                None
            } else {
                GetProcAddress(module, c"MangroveSetMappingGate".as_ptr().cast()).map(|f| {
                    std::mem::transmute::<unsafe extern "system" fn() -> isize, SetGate>(f)
                })
            }
        };
        // SAFETY: our D3D12's export; the gate lives as long as the process.
        let ok = set.is_some_and(|set| unsafe { set(Some(gate)) } == 1);
        REGISTERED.store(ok, Ordering::Release);
        if ok {
            tracing::info!(
                "MANGROVE_PIPELAND=mapwait: tile mappings wait on the CPU for the landings flights in the air wait for"
            );
        } else {
            tracing::warn!(
                "MANGROVE_PIPELAND=mapwait: the host D3D12 has no MangroveSetMappingGate: tile mappings do not wait"
            );
        }
    });
}

/// A landing signalled: a mapping waiting may go.
pub(super) fn moved() {
    if !pipeland::config().mapwait {
        return;
    }
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    MOVED.notify_all();
}

fn may_go() -> bool {
    pipeland::mapping_may_go(pipeland::announced(), super::overlap::landed_value())
}

/// The gate: 1 where the mapping may be committed. With `wait` (before our
/// D3D12 takes the encoder lock) it waits until it may; without (under the
/// encoder lock) it only looks: 0, and our D3D12 lets the lock go and asks
/// again with `wait`. Our D3D12 calls it.
extern "system" fn gate(wait: u32) -> u32 {
    if !pipeland::config().mapwait {
        return 1;
    }
    if super::flight::holds_land() || super::LANDS_ALONE.with(std::cell::Cell::get) {
        if wait != 0 {
            pipeland::note_mapping(Mapping::Lander, 0);
        }
        return 1;
    }
    if may_go() {
        if wait != 0 {
            pipeland::note_mapping(Mapping::AtOnce, 0);
        }
        return 1;
    }
    if wait == 0 {
        pipeland::note_mapping(Mapping::Again, 0);
        return 0;
    }
    let started = Instant::now();
    let _within = crate::hang::within(&HANG_MAPWAIT);
    let mut tell = Duration::from_secs(2);
    let mut g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    while !may_go() {
        // Timed: a landing forced by the watchdog notifies too, but a
        // missed one costs 2 ms only.
        g = MOVED
            .wait_timeout(g, Duration::from_millis(2))
            .unwrap_or_else(|e| e.into_inner())
            .0;
        if started.elapsed() >= tell {
            tracing::warn!(
                announced = pipeland::announced(),
                landed = super::overlap::landed_value(),
                "MANGROVE_PIPELAND=mapwait: a tile mapping has waited {} s for a landing",
                tell.as_secs()
            );
            tell *= 2;
        }
    }
    drop(g);
    pipeland::note_mapping(Mapping::Waited, started.elapsed().as_micros() as u64);
    1
}
