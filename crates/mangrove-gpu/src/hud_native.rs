//! Feeds the native HUD (`MANGROVE_HUD=native`, the default): a macOS panel
//! over the game window that our D3D12 (`mangrove-d3d12`'s `hud`) hands to
//! the Mac side. The D3D12 knows the frame times, the GPU's time and the
//! pacer; this tells it what only the host knows (`MangroveHudFacts`: whether
//! the native HUD is wanted, the pictures frame generation made, its mode;
//! `MangroveHudOptions`: the panel's corner and detail from the settings),
//! and asks whether the panel is up (`MangroveHudStatus`).
//!
//! The panel is the only HUD: nothing of it is ever drawn into the game's
//! frame. Where it cannot be put up (the host D3D12 is not ours, no Mac side
//! call, no window) nothing is shown and the reason is logged once. The
//! old values of `MANGROVE_HUD` (`compact`, `full`, `1`, `on`) mean `native`;
//! that is logged once too.
//!
//! One export lookup per process; per frame a few relaxed stores in the
//! callee and one relaxed load.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use mangrove_core::overlay;

/// How long the panel may take to come up before it is given up on (the Mac
/// side tries for a few seconds: the window may not exist yet).
const PATIENCE: Duration = Duration::from_secs(20);

type Facts = unsafe extern "system" fn(u32, u64, u32, u32);
type Status = unsafe extern "system" fn() -> u32;
type Options = unsafe extern "system" fn(u32, u32);

struct Exports {
    facts: Facts,
    status: Status,
    /// Absent from an older D3D12: the panel keeps the environment's corner
    /// and detail.
    options: Option<Options>,
    why: Option<Status>,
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
                let options = GetProcAddress(module, c"MangroveHudOptions".as_ptr().cast());
                let why = GetProcAddress(module, c"MangroveHudWhy".as_ptr().cast());
                Some(Exports {
                    facts: std::mem::transmute::<Raw, Facts>(facts),
                    status: std::mem::transmute::<Raw, Status>(status),
                    options: options.map(|f| std::mem::transmute::<Raw, Options>(f)),
                    why: why.map(|f| std::mem::transmute::<Raw, Status>(f)),
                })
            }
        })
        .as_ref()
}

/// What became of the panel, for the log: `Some(reason)` once it is known
/// that it cannot be.
fn why_not(e: Option<&Exports>) -> &'static str {
    // SAFETY: our D3D12's export: one relaxed load.
    match e.and_then(|e| e.why).map(|f| unsafe { f() }) {
        None if e.is_none() => "the host D3D12 is not Mangrove's (no HUD export)",
        Some(1) => "the Mac side (mangrovemsc) has no HUD call; reinstall it",
        Some(2) => "a call to the Mac side failed (see the line above)",
        Some(3) => "the panel could not be attached to the window's view",
        _ => "the panel did not come up in time (no window or view yet)",
    }
}

/// Logs once that the panel cannot be and nothing is shown.
fn gone(e: Option<&Exports>) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            reason = why_not(e),
            "the native HUD is not available: no HUD is shown (the in-frame HUD was removed)"
        );
    });
}

/// One rendered frame was presented: tells the D3D12 what the host knows
/// and watches whether the panel came up. `fg_mode` is the overlay's name
/// (`MVFG`, `MetalFX`, `off`).
pub fn frame(generated: u64, fg_mode: &str, fg_per_frame: u32) {
    static FIRST: OnceLock<Instant> = OnceLock::new();
    static LEGACY: std::sync::Once = std::sync::Once::new();
    let first = *FIRST.get_or_init(Instant::now);
    LEGACY.call_once(|| {
        if let Some(value) = overlay::legacy_hud() {
            tracing::info!(
                value,
                "MANGROVE_HUD={value} named the removed in-frame HUD; it now means native (the macOS panel)"
            );
        }
    });
    let wanted = overlay::native_wanted();
    let Some(e) = exports() else {
        if wanted {
            gone(None);
        }
        return;
    };
    let mode = match fg_mode {
        "MVFG" => 1,
        "MetalFX" => 2,
        _ => 0,
    };
    // SAFETY: our D3D12's exports: a few relaxed stores.
    unsafe {
        (e.facts)(u32::from(wanted), generated, mode, fg_per_frame);
        if let Some(options) = e.options {
            let (corner, minimal) = overlay::native_options();
            options(corner, u32::from(minimal));
        }
    }
    if !wanted {
        return;
    }
    // SAFETY: our D3D12's export: one relaxed load.
    match unsafe { (e.status)() } {
        2 => gone(Some(e)),
        1 => {}
        _ if first.elapsed() > PATIENCE => gone(Some(e)),
        _ => {}
    }
}
