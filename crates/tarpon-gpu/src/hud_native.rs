//! Feeds the native HUD (`TARPON_HUD=native`, the default): a macOS panel
//! over the game window that our D3D12 (`tarpon-d3d12`'s `hud`) hands to
//! the Mac side. The D3D12 knows the frame times, the GPU's time and the
//! pacer; this tells it what only the host knows (`TarponHudFacts`: whether
//! the native HUD is wanted, the pictures frame generation made, its mode;
//! `TarponHudOptions`: the panel's corner and detail from the settings),
//! and asks whether the panel is up (`TarponHudStatus`).
//!
//! The panel is the only HUD: nothing of it is ever drawn into the game's
//! frame. Where it cannot be put up (the host D3D12 is not ours, no Mac side
//! call, no window) nothing is shown and the reason is logged once. The
//! old values of `TARPON_HUD` (`compact`, `full`, `1`, `on`) mean `native`;
//! that is logged once too.
//!
//! One export lookup per process; per frame a few relaxed stores in the
//! callee and one relaxed load; twice a second the picture rows
//! (`hud_info`).

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use tarpon_core::overlay;

/// How long the panel may take to come up before it is given up on (the Mac
/// side tries for a few seconds: the window may not exist yet).
const PATIENCE: Duration = Duration::from_secs(20);

type Facts = unsafe extern "system" fn(u32, u64, u32, u32);
type Status = unsafe extern "system" fn() -> u32;
type Options = unsafe extern "system" fn(u32, u32);
/// `TarponHudInfo(text, len)`: the picture rows' text.
type Info = unsafe extern "system" fn(*const u8, u32);

struct Exports {
    facts: Facts,
    status: Status,
    /// Absent from an older D3D12: the panel keeps the environment's corner
    /// and detail.
    options: Option<Options>,
    why: Option<Status>,
    /// Absent from an older D3D12: the panel has no picture rows.
    info: Option<Info>,
    /// Absent from an older D3D12: its HUD cannot tell generated presents
    /// from rendered ones.
    next_generated: Option<unsafe extern "system" fn()>,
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
                let facts = GetProcAddress(module, c"TarponHudFacts".as_ptr().cast())?;
                let status = GetProcAddress(module, c"TarponHudStatus".as_ptr().cast())?;
                let options = GetProcAddress(module, c"TarponHudOptions".as_ptr().cast());
                let why = GetProcAddress(module, c"TarponHudWhy".as_ptr().cast());
                let info = GetProcAddress(module, c"TarponHudInfo".as_ptr().cast());
                let next_generated =
                    GetProcAddress(module, c"TarponNextPresentGenerated".as_ptr().cast());
                Some(Exports {
                    facts: std::mem::transmute::<Raw, Facts>(facts),
                    status: std::mem::transmute::<Raw, Status>(status),
                    options: options.map(|f| std::mem::transmute::<Raw, Options>(f)),
                    why: why.map(|f| std::mem::transmute::<Raw, Status>(f)),
                    info: info.map(|f| std::mem::transmute::<Raw, Info>(f)),
                    next_generated: next_generated
                        .map(|f| std::mem::transmute::<Raw, unsafe extern "system" fn()>(f)),
                })
            }
        })
        .as_ref()
}

/// The next swap chain present is one of frame generation's in-between
/// pictures, not a rendered frame: the HUD counts it apart. Call right
/// before that `Present`.
pub fn next_present_generated() {
    if let Some(f) = exports().and_then(|e| e.next_generated) {
        // SAFETY: our D3D12's export: one relaxed store.
        unsafe { f() };
    }
}

/// What became of the panel, for the log: `Some(reason)` once it is known
/// that it cannot be.
fn why_not(e: Option<&Exports>) -> &'static str {
    // SAFETY: our D3D12's export: one relaxed load.
    match e.and_then(|e| e.why).map(|f| unsafe { f() }) {
        None if e.is_none() => "the host D3D12 is not Tarpon's (no HUD export)",
        Some(1) => "the Mac side (tarponmsc) has no HUD call; reinstall it",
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
                "TARPON_HUD={value} named the removed in-frame HUD; it now means native (the macOS panel)"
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
    // The picture rows, twice a second at most.
    if let (Some(info), Some(rows)) = (e.info, crate::hud_info::rows_if_due()) {
        // SAFETY: our D3D12's export: copies `len` bytes.
        unsafe { info(rows.as_ptr(), rows.len() as u32) };
    }
    // SAFETY: our D3D12's export: one relaxed load.
    match unsafe { (e.status)() } {
        2 => gone(Some(e)),
        1 => {}
        _ if first.elapsed() > PATIENCE => gone(Some(e)),
        _ => {}
    }
}
