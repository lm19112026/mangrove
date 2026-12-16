//! What the native HUD says about the picture besides its frame times (see
//! `tarpon_core::hud_facts` for the rows and their wording): assembles a
//! [`Snapshot`] from state that already exists (the HDR switches, the
//! present canvas, the ray tracing counters, the guard, memory) and hands
//! the encoded rows to the D3D12 side ([`TarponHudInfo`]).
//!
//! Called from the per-frame HUD hook but runs at most twice a second; the
//! display's EDR headroom (a winemetal call) once every two seconds. Nothing
//! here touches the GPU or the game's frame.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use tarpon_core::hud_facts::{self, Guard, Hdr, Snapshot};

/// How often the rows are rebuilt.
const PERIOD: Duration = Duration::from_millis(500);
/// How often the screen's EDR headroom is read.
const EDR_PERIOD: Duration = Duration::from_secs(2);

struct Slow {
    at: Option<Instant>,
    edr: Option<(f32, f32)>,
}

static SLOW: Mutex<Slow> = Mutex::new(Slow {
    at: None,
    edr: None,
});
static LAST: Mutex<Option<Instant>> = Mutex::new(None);
static WARNED: AtomicBool = AtomicBool::new(false);

fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// The main screen's EDR headroom, now and potential, read every
/// [`EDR_PERIOD`].
fn edr(now: Instant) -> Option<(f32, f32)> {
    let mut s = SLOW.lock().unwrap_or_else(|e| e.into_inner());
    if s.at.is_none_or(|t| now.duration_since(t) >= EDR_PERIOD) {
        s.at = Some(now);
        s.edr = tarpon_metal::present::Present::get().map(|p| {
            let d = p.primary_display();
            (d.maximum_edr, d.maximum_potential_edr)
        });
    }
    s.edr
}

/// The Wine's name and version, read once.
fn wine() -> &'static str {
    static WINE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    WINE.get_or_init(|| {
        use std::ffi::{CStr, c_char};
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        let loader = std::env::var("WINELOADER").unwrap_or_default();
        // SAFETY: ntdll is loaded; `wine_get_version` returns a static string.
        let version = unsafe {
            GetProcAddress(
                GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
                c"wine_get_version".as_ptr().cast(),
            )
            .map(|f| {
                let f: unsafe extern "C" fn() -> *const c_char = std::mem::transmute(f);
                let p = f();
                if p.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                }
            })
            .unwrap_or_default()
        };
        hud_facts::wine_name(&loader, &version)
    })
}

/// The snapshot now.
pub(crate) fn assemble(now: Instant) -> Snapshot {
    let asked = hud_facts::asked();
    let [picture, canvas, client] = hud_facts::present();
    let (render, output) = tarpon_core::overlay::resolution();
    // The upscaler's own dispatch knows the sizes best; before it ran, what
    // the loader worked out.
    let (render, output) = match (render, output) {
        (Some(r), Some(o)) => (Some(r), Some(o)),
        _ => (asked.render, asked.output.or(picture)),
    };
    let upscaler = tarpon_core::overlay::upscaler().or(match asked.upscaler {
        6 => Some("the title's own".to_owned()),
        7 => Some("FidelityFX (title)".to_owned()),
        _ => None,
    });
    let hdr = match crate::present_hdr::mode() {
        crate::present_hdr::Mode::Off => Hdr::Off,
        crate::present_hdr::Mode::Pq => Hdr::Pq,
    };
    let guard = match tarpon_metal::gpu_guard::mode() {
        tarpon_metal::gpu_guard::Mode::Off => Guard::Off,
        tarpon_metal::gpu_guard::Mode::Watch => Guard::Watch,
        tarpon_metal::gpu_guard::Mode::Full => Guard::Full,
    };
    let ambient = if crate::ambient::on() {
        match std::env::var("TARPON_AMBIENT")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("" | "1" | "on") | None => "on".to_owned(),
            Some(v) => v.to_owned(),
        }
    } else {
        String::new()
    };
    let memory =
        crate::host::video_memory_bytes().map(|[local, shared]| [local.0, local.1, shared.0]);
    let ray_counts = crate::ray_skip::hud_counts();
    Snapshot {
        render,
        output,
        upscaler,
        picture,
        canvas,
        client,
        present_scale: crate::composite::present_scale(),
        hdr,
        space: crate::present_hdr::shown_space(),
        nits: crate::present_hdr::nits(),
        edr: edr(now),
        builder_asked: crate::pipeline::builder::asked(),
        builder_runs: crate::pipeline::builder::running_now(),
        metal_rt: env_on("TARPON_RT_METAL") && env_on("TARPON_RT_METAL_BUILD"),
        rt: hud_facts::rt_tally(),
        as_gpu: hud_facts::as_gpu(),
        ray_skip: crate::ray_skip::on(),
        rt_query: env_on("TARPON_RT_QUERY"),
        exact_bvh: env_on("TARPON_RT_EXACT_BVH"),
        rays_ran: ray_counts.0,
        rays_left: ray_counts.1,
        lowered: ray_counts.2,
        guard,
        tripped: tarpon_metal::gpu_guard::degraded(tarpon_metal::gpu_guard::feature::ALL),
        ambient,
        float_rules: tarpon_shader::emit::floatrules::floatrules(),
        memory,
        commit: hud_facts::commit_or_unknown(option_env!("TARPON_COMMIT")).to_owned(),
        wine: wine().to_owned(),
    }
}

/// Whether the rows are due, and notes that they were taken.
fn due(now: Instant) -> bool {
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|t| now.duration_since(t) < PERIOD) {
        return false;
    }
    *last = Some(now);
    true
}

/// The rows' text if they are due now (at most every [`PERIOD`]).
pub(crate) fn rows_if_due() -> Option<Vec<u8>> {
    let now = Instant::now();
    if !due(now) {
        return None;
    }
    let rows = hud_facts::encode(&hud_facts::lines(&assemble(now)));
    if rows.is_empty() && !WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!("the native HUD's picture rows came out empty");
    }
    Some(rows)
}
