//! Feeds the native HUD (`MANGROVE_HUD=native`, the default): a macOS panel
//! over the game window that our D3D12 (`mangrove-d3d12`'s `hud`) hands to
//! the Mac side. The D3D12 knows the frame times, the GPU's time and the
//! pacer; this tells it what only the host knows (`MangroveHudFacts`: whether
//! the native HUD is wanted, the pictures frame generation made, its mode),
//! and asks whether the panel is up (`MangroveHudStatus`) so the overlay can
//! fall back to the in-frame HUD where it is not.
//!
//! Where the host D3D12 is not ours (no export) the status is "unavailable"
//! at once. One export lookup per process; per frame four relaxed stores in
//! the callee and one in the overlay.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use mangrove_core::overlay;

/// How long the panel may take to come up before the in-frame HUD takes
/// over (the Mac side tries for a few seconds: the window may not exist yet).
const PATIENCE: Duration = Duration::from_secs(20);

type Facts = unsafe extern "system" fn(u32, u64, u32, u32);
type Status = unsafe extern "system" fn() -> u32;

struct Exports {
    facts: Facts,
    status: Status,
}

fn exports() -> Option<&'static Exports> {
    static EXPORTS: OnceLock<Option<Exports>> = OnceLock::new();
    EXPORTS
        .get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            type Raw = unsafe extern "system" fn() -> isize;
            // SAFETY: plain module queries with NUL-terminated names; the
            // exports have the signatures `Facts` and `Status` name.
            unsafe {
                let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
                if module.is_null() {
                    return None;
                }
                let facts = GetProcAddress(module, c"MangroveHudFacts".as_ptr().cast())?;
                let status = GetProcAddress(module, c"MangroveHudStatus".as_ptr().cast())?;
                Some(Exports {
                    facts: std::mem::transmute::<Raw, Facts>(facts),
                    status: std::mem::transmute::<Raw, Status>(status),
                })
            }
        })
        .as_ref()
}

/// One rendered frame was presented: tells the D3D12 what the host knows
/// and takes its answer to the overlay. `fg_mode` is the overlay's name
/// (`MVFG`, `MetalFX`, `off`).
pub fn frame(generated: u64, fg_mode: &str, fg_per_frame: u32) {
    static FIRST: OnceLock<Instant> = OnceLock::new();
    let first = *FIRST.get_or_init(Instant::now);
    let Some(e) = exports() else {
        overlay::set_native_state(overlay::NATIVE_UNAVAILABLE);
        return;
    };
    let mode = match fg_mode {
        "MVFG" => 1,
        "MetalFX" => 2,
        _ => 0,
    };
    let wanted = overlay::native_wanted();
    // SAFETY: our D3D12's export: four relaxed stores.
    unsafe { (e.facts)(u32::from(wanted), generated, mode, fg_per_frame) };
    if !wanted {
        return;
    }
    // SAFETY: our D3D12's export: one relaxed load.
    let state = match unsafe { (e.status)() } {
        1 => overlay::NATIVE_UP,
        2 => overlay::NATIVE_UNAVAILABLE,
        _ if first.elapsed() > PATIENCE => overlay::NATIVE_UNAVAILABLE,
        _ => overlay::NATIVE_PENDING,
    };
    overlay::set_native_state(state);
}
