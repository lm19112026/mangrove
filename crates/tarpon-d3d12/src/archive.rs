//! Metal pipeline states kept on disk across runs
//! (`TARPON_D3D12_PIPELINE_ARCHIVE=<folder>`, off by default): each
//! pipeline is looked up in the `MTLBinaryArchive`s earlier runs wrote, and
//! one Metal has to compile is added to this run's, which a thread of ours
//! writes once pipelines stop coming for a while (`tarponmsc-unix`'s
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
//! `TARPON_D3D12_PIPELINE_ARCHIVE_MB` bounds what is kept (4096 MB; the
//! newest shards). Pipelines made while the switch is on are written 5 s
//! after the last of a burst (`TARPON_D3D12_PIPELINE_ARCHIVE_QUIET_S`), or
//! 60 s after the first unwritten one, whichever comes first, when the
//! last device is released, and when Tarpon saves its pipeline cache at the
//! end of a run or a pre-build (`TarponPipelineArchiveWrite`).
//!
//! The subfolder's name carries the converter target's tag and the
//! threadgroup-hint and shader-optimisation tags (`tarponmsc-unix`'s
//! `archive`), so pipelines made under different settings do not share
//! shards. The process's env is mirrored into the C environ the unix
//! library reads before the archive opens (Wine hands the env block to the
//! PEB, and an env a parent set programmatically is in the PEB and not in
//! the C environ, which the unix library reads).
//! `TARPON_D3D12_PIPELINE_ARCHIVE_CHECK=1` (or `check`) looks the
//! archive up in and runs every counter, and writes nothing (no writer
//! thread, nothing at the end): a run that measures the archive without
//! changing its folder. At the end of a run the log says once what the
//! archive did, whether or not anything was written (a run that finds every
//! pipeline adds and writes nothing, and would say nothing at all).
//!
//! Why the compile is not deferred to the pipeline's first use: Tarpon makes
//! its pipelines on worker threads of its own, and draws and dispatches wait
//! for them there; a `CreatePipelineState` that returned before Metal had
//! compiled would move that wait into the encoding of the submission that
//! first uses it, holding up every list behind it, for the same time.

use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

/// The switch's value, if it is on.
fn wanted() -> Option<String> {
    let v = std::env::var("TARPON_D3D12_PIPELINE_ARCHIVE").unwrap_or_default();
    wanted_from(&v, prewarm(), || {
        let dir = crate::cache::dir()?;
        let mut name = dir.file_name()?.to_os_string();
        name.push("-archive");
        let folder = dir.with_file_name(name);
        std::fs::create_dir_all(&folder).ok()?;
        folder.to_str().map(str::to_string)
    })
}

/// `TARPON_PREWARM=1`: the archive is on without its own switch, in a folder
/// beside the converted shaders' (`<cache>-archive`), so every pipeline Metal
/// compiled in any run is found in the next one instead of compiled again.
fn prewarm() -> bool {
    std::env::var("TARPON_PREWARM").is_ok_and(|v| v.trim() == "1")
}

/// The archive's folder for the switch's value `v`: its own value if it names
/// one, none for `0`, and with `prewarm` and no value the `default` folder.
fn wanted_from(v: &str, prewarm: bool, default: impl FnOnce() -> Option<String>) -> Option<String> {
    let v = v.trim();
    match v {
        "0" => None,
        "" => prewarm.then(default).flatten(),
        _ => Some(v.to_string()),
    }
}

/// `TARPON_D3D12_PIPELINE_ARCHIVE_CHECK`: the archive is opened and looked
/// in and every counter runs, and nothing is written (a run that measures the
/// archive without changing its folder).
fn checking() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TARPON_D3D12_PIPELINE_ARCHIVE_CHECK")
            .ok()
            .is_some_and(|v| v == "1" || v == "check")
    })
}

/// The folder, as a unix path, or `None` with the switch off.
fn folder() -> Option<std::ffi::CString> {
    let v = wanted()?;
    let v = v.as_str();
    if v.starts_with('/') {
        return std::ffi::CString::new(v).ok();
    }
    unix_path(v).or_else(|| {
        eprintln!("tarpon-d3d12: no unix path for the pipeline archive folder {v}; no archive");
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

/// Mirrors this process's env into the C environ the unix library reads:
/// Wine hands a process's env block to its PEB, and an env a parent set
/// programmatically (a launcher, a test) is in the PEB and not in the C
/// environ — which the unix library's env reads use (the archive's folder
/// keys on them, and so does the conversion). Once a process, before the
/// archive opens; an older tarponmsc without the call mirrors nothing
/// (the first entry is refused, and the loop stops).
fn mirror_env(msc: &Msc) {
    static MIRRORED: OnceLock<()> = OnceLock::new();
    MIRRORED.get_or_init(|| {
        for (k, v) in std::env::vars() {
            if msc.set_env(&k, &v).is_err() {
                break;
            }
        }
    });
}

/// The archive's tarponmsc, once it opened (the switch is on and this
/// tarponmsc keeps archives); opened at the first pipeline.
pub(crate) fn on(gpu: &Gpu) -> Option<&'static Msc> {
    static OPEN: OnceLock<Option<&'static Msc>> = OnceLock::new();
    *OPEN.get_or_init(|| {
        let dir = folder()?;
        let Some(msc) = gpu.msc.filter(|m| m.archives()) else {
            eprintln!(
                "tarpon-d3d12: this tarponmsc keeps no pipeline archive \
                 (tools/macos/build-tarponmsc.sh); pipelines are made as before"
            );
            return None;
        };
        mirror_env(msc);
        let budget = std::env::var("TARPON_D3D12_PIPELINE_ARCHIVE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let started = std::time::Instant::now();
        // SAFETY: our live device.
        match unsafe { msc.archive_open(gpu.device, &dir, budget) } {
            Ok(s) => {
                eprintln!(
                    "tarpon-d3d12: pipeline archive {}: {} shards looked up in ({} removed), opened in {} ms{}",
                    s.folder,
                    s.shards,
                    s.removed,
                    started.elapsed().as_millis(),
                    if checking() {
                        " (check mode: nothing written)"
                    } else {
                        ""
                    },
                );
                if !checking() {
                    writer(msc);
                }
                Some(msc)
            }
            Err(why) => {
                eprintln!("tarpon-d3d12: no pipeline archive ({why}); pipelines are made as before");
                None
            }
        }
    })
}

/// A thread of ours that writes what was added once pipelines stop coming
/// for 5 s (`TARPON_D3D12_PIPELINE_ARCHIVE_QUIET_S`), or 12 times that
/// after the first unwritten one.
fn writer(msc: &'static Msc) {
    let quiet_ms = std::env::var("TARPON_D3D12_PIPELINE_ARCHIVE_QUIET_S")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&s| s > 0)
        .unwrap_or(5)
        .saturating_mul(1000);
    let spawned = std::thread::Builder::new()
        .name("tarpon-d3d12-archive".into())
        .spawn(move || {
            loop {
                std::thread::sleep(Duration::from_secs(1));
                write(msc, quiet_ms, quiet_ms.saturating_mul(12));
            }
        });
    if let Err(e) = spawned {
        eprintln!("tarpon-d3d12: no pipeline archive writer ({e}); written when the device goes");
    }
}

/// Writes what was added (see [`Msc::archive_write`]) and says so. With the
/// check switch on, nothing is written: the run only measures.
fn write(msc: &Msc, quiet_ms: u64, max_age_ms: u64) {
    if checking() {
        return;
    }
    match msc.archive_write(quiet_ms, max_age_ms) {
        Ok(s) if s.written > 0 => eprintln!(
            "tarpon-d3d12: pipeline archive: {} pipelines written ({:.1} MB, {} ms); so far {} found ({:.2} ms each), {} compiled ({:.0} ms each), {} added{}",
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
        Err(why) => eprintln!("tarpon-d3d12: pipeline archive not written: {why}"),
    }
}

/// Devices made by `D3D12CreateDevice` and not released yet.
static DEVICES: AtomicU64 = AtomicU64::new(0);

/// Whether the end-of-run summary was said: once a process, at the first of
/// the last device's release and the run's end that comes.
static SUMMARISED: AtomicBool = AtomicBool::new(false);

/// Says what the archive did in this process, whether or not anything was
/// written: a run that finds every pipeline adds and writes nothing, and
/// without this it would say nothing at all.
fn summary(msc: &Msc) {
    if SUMMARISED.swap(true, Ordering::AcqRel) {
        return;
    }
    if let Ok(s) = msc.archive_state() {
        eprintln!(
            "tarpon-d3d12: pipeline archive {} {} found ({:.2} ms each), {} compiled ({:.0} ms each), {} added{}{}",
            if checking() {
                "looked up in, nothing written (check mode):"
            } else {
                "used:"
            },
            s.hits,
            s.hit_us as f64 / 1e3 / s.hits.max(1) as f64,
            s.misses,
            s.miss_us as f64 / 1e3 / s.misses.max(1) as f64,
            s.added,
            if s.add_failures > 0 {
                format!(", {} not added", s.add_failures)
            } else {
                String::new()
            },
            if s.pending > 0 && !checking() {
                format!(", {} added but not written", s.pending)
            } else {
                String::new()
            },
        );
    }
}

/// `D3D12CreateDevice` made a device.
pub(crate) fn device_made() {
    DEVICES.fetch_add(1, Ordering::AcqRel);
}

/// A device was released: the last one writes what was added, now (an
/// early write is only an early write: what comes after it is written by
/// the next), and says what the archive did.
pub(crate) fn device_released() {
    let last =
        DEVICES.fetch_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1)) == Ok(1);
    if last && let Some(msc) = opened() {
        write(msc, 0, 0);
        summary(msc);
    }
}

/// Writes what was added now, if the archive is open: Tarpon asks as a
/// run or a pre-build ends (`TarponPipelineArchiveWrite`), which ends the
/// process without releasing the device. Says what the archive did, too.
pub(crate) fn write_at_end() {
    if let Some(msc) = opened() {
        write(msc, 0, 0);
        summary(msc);
    }
}

/// The archive's tarponmsc if it was opened already (no open here; nothing
/// at all with the switch off).
fn opened() -> Option<&'static Msc> {
    wanted()?;
    gpu()?
        .msc
        .filter(|m| m.archives())
        .filter(|m| m.archive_state().is_ok())
}

/// The counts so far, with the archive on.
pub fn state() -> Option<tarpon_metal::ArchiveState> {
    opened()?.archive_state().ok()
}

/// Writes what was added now (for tests), with the archive on; with the
/// check switch on, nothing is written and the counts are returned.
pub fn write_now() -> Option<tarpon_metal::ArchiveState> {
    let msc = opened()?;
    if checking() {
        return msc.archive_state().ok();
    }
    msc.archive_write(0, 0).ok()
}

/// A compute pipeline of the metallib `bytes`' `main` through the archive.
pub(crate) fn compute(
    msc: &Msc,
    gpu: &Gpu,
    bytes: &[u8],
    entry: &std::ffi::CStr,
    hint: Option<tarpon_metal::tghint::Hint>,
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
    p: &mut tarpon_metal::render::PipelineParams,
) -> Result<Handle, String> {
    // SAFETY: by the caller.
    unsafe {
        match on(gpu) {
            Some(a) => a.archived_render(p).map(|(pso, _)| pso),
            None => msc.render_pipeline(p),
        }
    }
}

#[cfg(test)]
mod prewarm_tests {
    use super::wanted_from;

    #[test]
    fn the_archive_follows_its_own_switch_first() {
        assert_eq!(
            wanted_from("/a", true, || Some("/d".into())),
            Some("/a".into())
        );
        assert_eq!(wanted_from("0", true, || Some("/d".into())), None);
        assert_eq!(wanted_from("", false, || Some("/d".into())), None);
        assert_eq!(
            wanted_from("", true, || Some("/d".into())),
            Some("/d".into())
        );
        assert_eq!(wanted_from("", true, || None), None);
    }
}
