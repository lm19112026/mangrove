//! Metal pipeline states kept on disk across runs
//! (`MANGROVE_D3D12_PIPELINE_ARCHIVE=<folder>`, off by default): each
//! pipeline is looked up in the `MTLBinaryArchive`s earlier runs wrote, and
//! one Metal has to compile is added to this run's, which a thread of ours
//! writes once pipelines stop coming for a while (`mangrovemsc-unix`'s
//! `archive`, where the archives and their checks live).
//!
//! Metal's own cache did not keep a converted GTA shader's pipeline from
//! one run to the next: each compiled again, ~0.2–0.4 s (up to ~1.9 s), and
//! a compute dispatch the title waits for waited that long. Found in an
//! archive, a pipeline takes ~0.1 ms. What is found is the pipeline Metal
//! compiled for the same functions and description, so the GPU runs the same
//! code; a changed shader or state is not found and compiles as before.
//!
//! The folder is a Windows path (`Z:\Users\…`) or a unix one. Unset, empty
//! or `0`, nothing here runs and pipelines are made as before.
//! `MANGROVE_D3D12_PIPELINE_ARCHIVE_MB` bounds what is kept (4096 MB; the
//! newest shards). Pipelines made while the switch is on are written 5 s
//! after the last of a burst (`MANGROVE_D3D12_PIPELINE_ARCHIVE_QUIET_S`), or
//! 60 s after the first unwritten one, whichever comes first, when the
//! last device is released, and when Mangrove saves its pipeline cache at the
//! end of a run or a pre-build (`MangrovePipelineArchiveWrite`).
//!
//! Why the compile is not deferred to the pipeline's first use: Mangrove makes
//! its pipelines on worker threads of its own, and draws and dispatches wait
//! for them there; a `CreatePipelineState` that returned before Metal had
//! compiled would move that wait into the encoding of the submission that
//! first uses it, holding up every list behind it, for the same time.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The switch's value, if it is on.
fn wanted() -> Option<String> {
    let v = std::env::var("MANGROVE_D3D12_PIPELINE_ARCHIVE").ok()?;
    let v = v.trim();
    (!v.is_empty() && v != "0").then(|| v.to_string())
}

/// The folder, as a unix path, or `None` with the switch off.
fn folder() -> Option<std::ffi::CString> {
    let v = wanted()?;
    let v = v.as_str();
    if v.starts_with('/') {
        return std::ffi::CString::new(v).ok();
    }
    unix_path(v).or_else(|| {
        eprintln!("mangrove-d3d12: no unix path for the pipeline archive folder {v}; no archive");
        None
    })
}

/// Wine's unix path of the Windows path `path` (`wine_get_unix_file_name`).
fn unix_path(path: &str) -> Option<std::ffi::CString> {
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    use windows::Win32::System::Memory::{GetProcessHeap, HEAP_FLAGS, HeapFree};
    type ToUnix = unsafe extern "C" fn(*const u16) -> *mut std::ffi::c_char;
    let wide: Vec<u16> = path.encode_utf16().chain(Some(0)).collect();
    // SAFETY: kernel32's Wine export with its signature: it takes a
    // NUL-terminated wide path and hands back a string of the process heap
    // (or null), freed here once copied.
    unsafe {
        let kernel32 = GetModuleHandleW(windows_core::w!("kernel32.dll")).ok()?;
        let f = GetProcAddress(kernel32, windows_core::s!("wine_get_unix_file_name"))?;
        let f: ToUnix = std::mem::transmute::<unsafe extern "system" fn() -> isize, ToUnix>(f);
        let s = f(wide.as_ptr());
        if s.is_null() {
            return None;
        }
        let out = std::ffi::CStr::from_ptr(s).to_owned();
        if let Ok(heap) = GetProcessHeap() {
            let _ = HeapFree(heap, HEAP_FLAGS(0), Some(s.cast_const().cast()));
        }
        Some(out)
    }
}

/// The archive's mangrovemsc, once it opened (the switch is on and this
/// mangrovemsc keeps archives); opened at the first pipeline.
pub(crate) fn on(gpu: &Gpu) -> Option<&'static Msc> {
    static OPEN: OnceLock<Option<&'static Msc>> = OnceLock::new();
    *OPEN.get_or_init(|| {
        let dir = folder()?;
        let Some(msc) = gpu.msc.filter(|m| m.archives()) else {
            eprintln!(
                "mangrove-d3d12: this mangrovemsc keeps no pipeline archive \
                 (tools/macos/build-mangrovemsc.sh); pipelines are made as before"
            );
            return None;
        };
        let budget = std::env::var("MANGROVE_D3D12_PIPELINE_ARCHIVE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let started = std::time::Instant::now();
        // SAFETY: our live device.
        match unsafe { msc.archive_open(gpu.device, &dir, budget) } {
            Ok(s) => {
                eprintln!(
                    "mangrove-d3d12: pipeline archive {}: {} shards looked up in ({} removed), opened in {} ms",
                    s.folder,
                    s.shards,
                    s.removed,
                    started.elapsed().as_millis()
                );
                writer(msc);
                Some(msc)
            }
            Err(why) => {
                eprintln!("mangrove-d3d12: no pipeline archive ({why}); pipelines are made as before");
                None
            }
        }
    })
}

/// A thread of ours that writes what was added once pipelines stop coming
/// for 5 s (`MANGROVE_D3D12_PIPELINE_ARCHIVE_QUIET_S`), or 12 times that
/// after the first unwritten one.
fn writer(msc: &'static Msc) {
    let quiet_ms = std::env::var("MANGROVE_D3D12_PIPELINE_ARCHIVE_QUIET_S")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&s| s > 0)
        .unwrap_or(5)
        .saturating_mul(1000);
    let spawned = std::thread::Builder::new()
        .name("mangrove-d3d12-archive".into())
        .spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(1));
                write(msc, quiet_ms, quiet_ms.saturating_mul(12));
            }
        });
    if let Err(e) = spawned {
        eprintln!("mangrove-d3d12: no pipeline archive writer ({e}); written when the device goes");
    }
}

/// Writes what was added (see [`Msc::archive_write`]) and says so.
fn write(msc: &Msc, quiet_ms: u64, max_age_ms: u64) {
    match msc.archive_write(quiet_ms, max_age_ms) {
        Ok(s) if s.written > 0 => eprintln!(
            "mangrove-d3d12: pipeline archive: {} pipelines written ({:.1} MB, {} ms); so far {} found ({:.2} ms each), {} compiled ({:.0} ms each), {} added{}",
            s.written,
            s.written_bytes as f64 / 1e6,
            s.write_ms,
            s.hits,
            s.hit_us as f64 / 1e3 / s.hits.max(1) as f64,
            s.misses,
            s.miss_us as f64 / 1e3 / s.misses.max(1) as f64,
            s.added,
            if s.add_failures > 0 {
                format!(", {} not added", s.add_failures)
            } else {
                String::new()
            }
        ),
        Ok(_) => {}
        Err(why) => eprintln!("mangrove-d3d12: pipeline archive not written: {why}"),
    }
}

/// Devices made by `D3D12CreateDevice` and not released yet.
static DEVICES: AtomicU64 = AtomicU64::new(0);

/// `D3D12CreateDevice` made a device.
pub(crate) fn device_made() {
    DEVICES.fetch_add(1, Ordering::AcqRel);
}

/// A device was released: the last one writes what was added, now (an
/// early write is only an early write: what comes after it is written by
/// the next).
pub(crate) fn device_released() {
    let last =
        DEVICES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)) == Ok(1);
    if last && let Some(msc) = opened() {
        write(msc, 0, 0);
    }
}

/// Writes what was added now, if the archive is open: Mangrove asks as a
/// run or a pre-build ends (`MangrovePipelineArchiveWrite`), which ends the
/// process without releasing the device.
pub(crate) fn write_at_end() {
    if let Some(msc) = opened() {
        write(msc, 0, 0);
    }
}

/// The archive's mangrovemsc if it was opened already (no open here; nothing
/// at all with the switch off).
fn opened() -> Option<&'static Msc> {
    wanted()?;
    gpu()?
        .msc
        .filter(|m| m.archives())
        .filter(|m| m.archive_state().is_ok())
}

/// The counts so far, with the archive on.
pub fn state() -> Option<mangrove_metal::ArchiveState> {
    opened()?.archive_state().ok()
}

/// Writes what was added now (for tests), with the archive on.
pub fn write_now() -> Option<mangrove_metal::ArchiveState> {
    opened()?.archive_write(0, 0).ok()
}

/// A compute pipeline of the metallib `bytes`' `main` through the archive.
pub(crate) fn compute(
    msc: &Msc,
    gpu: &Gpu,
    bytes: &[u8],
    entry: &std::ffi::CStr,
    hint: Option<mangrove_metal::tghint::Hint>,
) -> Result<Handle, String> {
    let f = gpu.wm.function(gpu.device, bytes, entry)?;
    // SAFETY: our live device and function; the pipeline keeps what it
    // needs of the function, released here as winemetal's call releases it.
    unsafe {
        let made = msc.archived_compute(gpu.device, f, hint);
        (gpu.wm.NSObject_release)(f);
        made.map(|(pso, _)| pso)
    }
}

/// The render pipeline `p` describes: through the archive with it on, else
/// as ever ([`Msc::render_pipeline`]).
///
/// # Safety
/// As [`Msc::render_pipeline`].
pub(crate) unsafe fn render(
    gpu: &Gpu,
    msc: &Msc,
    p: &mut mangrove_metal::render::PipelineParams,
) -> Result<Handle, String> {
    // SAFETY: by the caller.
    unsafe {
        match on(gpu) {
            Some(a) => a.archived_render(p).map(|(pso, _)| pso),
            None => msc.render_pipeline(p),
        }
    }
}
