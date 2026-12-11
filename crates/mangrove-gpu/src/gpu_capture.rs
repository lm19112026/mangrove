//! Metal's GPU capture of a presented frame (`MANGROVE_GPU_CAPTURE`, P-E2):
//! `winemetal`'s `MTLCaptureManager` with a GPU trace document as the
//! destination, the `.gputrace` for per-shader cost and live edits in Xcode,
//! written to the folder the switch names (outside any repo, as the frame
//! recorder's captures are, `docs/replay.md`). The capture starts when a file
//! `go` appears in that folder, as the recorder's does (`replay::snap`), and
//! runs for the switch's `frames` presented frames: the present whose `go` is
//! already there starts it, the `frames` presents after that one are captured
//! and the next stops it. Metal's capture layer needs `MTL_CAPTURE_ENABLED=1`
//! in the process environment at launch to write the document: under Wine a
//! `set_var` from the process itself reaches the Windows environment, not the
//! unix one Metal's `getenv` reads, so the switch's own test skips without it
//! at launch. `MANGROVE_GPU_CAPTURE=check` reports the manager and the device
//! without capturing.
//!
//! The drive is the queue's pump at each present (`queue`): a presented frame
//! counts, shown or not, as the recorder's own presents do. Off by default:
//! without the switch `present` is one environment check per presented frame
//! and nothing else.

#[cfg(any(windows, test))]
use std::path::PathBuf;
#[cfg(windows)]
use std::sync::OnceLock;

#[cfg(windows)]
use mangrove_metal::{CaptureInfo, ConstMemoryPointer, Handle, Winemetal, capture};
#[cfg(windows)]
use std::ffi::CString;
#[cfg(windows)]
use std::path::Path;
#[cfg(windows)]
use std::sync::Mutex;

/// What `MANGROVE_GPU_CAPTURE` asks for.
#[cfg(any(windows, test))]
#[derive(Debug, PartialEq)]
pub enum Mode {
    /// Report the capture manager and the device; capture nothing.
    Check,
    /// Capture `frames` presented frames into `dir`, as `dir/frame.gputrace`.
    Capture { dir: PathBuf, frames: u64 },
}

/// The name of the capture's document inside the folder.
#[cfg(windows)]
const TRACE: &str = "frame.gputrace";

/// The mode from `MANGROVE_GPU_CAPTURE`, parsed once.
#[cfg(windows)]
pub fn mode() -> Option<&'static Mode> {
    static MODE: OnceLock<Option<Mode>> = OnceLock::new();
    MODE.get_or_init(parse_env).as_ref()
}

#[cfg(windows)]
fn parse_env() -> Option<Mode> {
    let value = std::env::var_os("MANGROVE_GPU_CAPTURE")?;
    let Some(value) = value.into_string().ok() else {
        tracing::warn!("gpu capture: MANGROVE_GPU_CAPTURE is not text; ignoring it");
        return None;
    };
    parse(&value)
}

/// Parses the switch's value: `<folder>` or `check`, each with an optional
/// `;frames=<n>` (one frame by default, one where `<n>` is not a number or
/// none at all). `;` separates the folder from the frames, so a folder with
/// a `;` in its name is not expressible.
#[cfg(any(windows, test))]
fn parse(value: &str) -> Option<Mode> {
    let mut parts = value.split(';');
    let head = parts.next().unwrap_or_default().trim();
    let mut frames = 1;
    for part in parts {
        match part.trim().strip_prefix("frames=") {
            Some(n) => match n.trim().parse::<u64>() {
                Ok(n) => frames = n.max(1),
                Err(_) => {
                    tracing::warn!("gpu capture: frames={n:?} is not a number; capturing one frame")
                }
            },
            None => tracing::warn!("gpu capture: ignoring {part:?}"),
        }
    }
    match head {
        "check" => Some(Mode::Check),
        "" => {
            tracing::warn!("gpu capture: no folder and no check in {value:?}; ignoring it");
            None
        }
        _ => Some(Mode::Capture {
            dir: PathBuf::from(head),
            frames,
        }),
    }
}

/// Where a capture is: waiting for its `go` file, capturing with `left`
/// presented frames to go, or done (finished, or never started: no
/// winemetal, no manager, folder lost).
#[cfg(windows)]
enum Stage {
    Waiting {
        go: PathBuf,
        out: PathBuf,
        frames: u64,
    },
    Capturing {
        left: u64,
        out: PathBuf,
        manager: Handle,
        device: Handle,
    },
    Done,
}

/// The stage a capture folder starts at: the folder made, or `None` where it
/// cannot be made (the warning says why, and the capture stays off).
#[cfg(windows)]
fn waiting(dir: &Path, frames: u64) -> Option<Mutex<Stage>> {
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!("gpu capture: {} cannot be made: {e}", dir.display());
        return None;
    }
    Some(Mutex::new(Stage::Waiting {
        go: dir.join("go"),
        out: dir.join(TRACE),
        frames,
    }))
}

#[cfg(windows)]
fn stage() -> &'static Mutex<Stage> {
    static STAGE: OnceLock<Mutex<Stage>> = OnceLock::new();
    STAGE.get_or_init(|| match mode() {
        Some(Mode::Capture { dir, frames }) => {
            waiting(dir, *frames).unwrap_or_else(|| Mutex::new(Stage::Done))
        }
        _ => Mutex::new(Stage::Done),
    })
}

/// Reads the switch and reports it, at the device's making (`host`), before
/// anything is captured.
#[cfg(windows)]
pub fn from_env() {
    match mode() {
        None => {}
        Some(Mode::Check) => {
            let Some(wm) = Winemetal::get() else {
                tracing::info!("gpu capture check: winemetal is not there");
                return;
            };
            // SAFETY: winemetal calls; the manager is the process's own, and
            // the device is released once the report is made.
            let manager = unsafe { (wm.MTLCaptureManager_sharedCaptureManager)() };
            let device = wm.default_device();
            tracing::info!(
                manager,
                device,
                capture_enabled = ?std::env::var("MTL_CAPTURE_ENABLED").ok(),
                "gpu capture check: the destinations are developer tools and a gpu trace document"
            );
            if let Some(device) = device {
                // SAFETY: the device is this report's own reference.
                unsafe { (wm.NSObject_release)(device) };
            }
        }
        Some(Mode::Capture { .. }) => {
            let stage = stage().lock().unwrap_or_else(|e| e.into_inner());
            if let Stage::Waiting { go, out, frames } = &*stage {
                if std::env::var("MTL_CAPTURE_ENABLED").ok().as_deref() != Some("1") {
                    tracing::warn!(
                        "gpu capture: MTL_CAPTURE_ENABLED is not 1 in the process environment; Metal's capture layer may not write the trace"
                    );
                }
                tracing::info!(
                    frames,
                    go = %go.display(),
                    out = %out.display(),
                    "gpu capture: waiting for the go file; the frames after it go to the trace"
                );
            }
        }
    }
}

/// The queue's pump, at each presented frame (shown or not): the capture's
/// frame count. Without the switch or in check mode this is one environment
/// check and nothing else.
#[cfg(windows)]
pub fn present(frame: u64) {
    if !matches!(mode(), Some(Mode::Capture { .. })) {
        return;
    }
    let mut stage = stage().lock().unwrap_or_else(|e| e.into_inner());
    let next = match &mut *stage {
        Stage::Waiting { go, out, frames } => {
            // As the recorder asks (`replay::snap`): the `go` file's
            // presence, asked by opening it.
            if std::fs::File::open(go).is_err() {
                return;
            }
            Some(start(frame, out, *frames))
        }
        Stage::Capturing {
            left,
            out,
            manager,
            device,
        } => {
            *left = left.saturating_sub(1);
            (*left == 0).then(|| stop(out, *manager, *device))
        }
        Stage::Done => return,
    };
    if let Some(next) = next {
        *stage = next;
    }
}

/// Wine's unix path of the Windows path `path` (`wine_get_unix_file_name`,
/// the conversion the pipeline archive uses, `mangrove-d3d12`'s
/// `archive::unix_path`): the unix side of winemetal turns the capture's
/// path into a file URL, and a Windows path's backslashes are file-name
/// characters there, not separators.
#[cfg(windows)]
fn unix_path(path: &str) -> Option<CString> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    type ToUnix = unsafe extern "system" fn(*const u16) -> *mut std::ffi::c_char;
    let wide: Vec<u16> = path.encode_utf16().chain(Some(0)).collect();
    // SAFETY: kernel32's Wine export with its signature: it takes a
    // NUL-terminated wide path and hands back a NUL-terminated string of
    // the process heap (or null), copied here; the string itself is left
    // to the heap, as the audio quit's own call to it does.
    unsafe {
        let name: Vec<u16> = "kernel32.dll".encode_utf16().chain(Some(0)).collect();
        let kernel32 = GetModuleHandleW(name.as_ptr());
        if kernel32.is_null() {
            return None;
        }
        let f = GetProcAddress(kernel32, c"wine_get_unix_file_name".as_ptr().cast())?;
        let f: ToUnix = std::mem::transmute::<unsafe extern "system" fn() -> isize, ToUnix>(f);
        let s = f(wide.as_ptr());
        if s.is_null() {
            return None;
        }
        Some(std::ffi::CStr::from_ptr(s).to_owned())
    }
}

/// The capture starts: the manager, the device and the document's path go
/// into `startCapture`. Its boolean is not winemetal's to give (the unix side
/// leaves the call's result out of the return), so the document after the
/// stop is the proof of a start.
#[cfg(windows)]
fn start(frame: u64, out: &Path, frames: u64) -> Stage {
    let Some(wm) = Winemetal::get() else {
        tracing::warn!("gpu capture: winemetal is not there; no capture");
        return Stage::Done;
    };
    // SAFETY: winemetal calls on the process's own manager and device.
    let manager = unsafe { (wm.MTLCaptureManager_sharedCaptureManager)() };
    if manager == 0 {
        tracing::warn!("gpu capture: the capture manager is not there; no capture");
        return Stage::Done;
    }
    let Some(device) = wm.default_device() else {
        tracing::warn!("gpu capture: no Metal device; no capture");
        return Stage::Done;
    };
    let Some(path) = unix_path(&out.to_string_lossy()) else {
        tracing::warn!(
            "gpu capture: {} has no unix path; no capture",
            out.display()
        );
        // SAFETY: the device is released once made.
        unsafe { (wm.NSObject_release)(device) };
        return Stage::Done;
    };
    let mut info = CaptureInfo {
        capture_object: device,
        output_url: ConstMemoryPointer {
            ptr: path.as_ptr().cast(),
        },
        destination: capture::GPU_TRACE_DOCUMENT,
    };
    // SAFETY: a winemetal call; `info` and `path` outlive it, and the unix
    // side reads the path inside the call. Its result is left out: the unix
    // side does not carry the call's boolean back, so the document after the
    // stop is the proof of a start.
    unsafe {
        (wm.MTLCaptureManager_startCapture)(manager, &mut info);
    }
    tracing::info!(frame, frames, out = %out.display(), "gpu capture: started");
    Stage::Capturing {
        left: frames,
        out: out.to_path_buf(),
        manager,
        device,
    }
}

/// Whether the capture's document is there. The GPU trace document is Metal's
/// package: a folder of parts (`capture`, `index`, `metadata`, `store…`)
/// whose own size means nothing, or, where Metal writes one, a file with
/// bytes. Either, there.
#[cfg(windows)]
pub fn trace_is_there(out: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(out) else {
        return false;
    };
    if meta.is_dir() {
        std::fs::read_dir(out)
            .map(|rd| rd.count() > 0)
            .unwrap_or(false)
    } else {
        meta.len() > 0
    }
}

/// The capture stops: Metal writes the document at the stop, and the
/// document after the stop is the proof that the whole thing worked
/// ([`trace_is_there`], as `startCapture`'s boolean is not winemetal's to
/// give).
#[cfg(windows)]
fn stop(out: &Path, manager: Handle, device: Handle) -> Stage {
    let Some(wm) = Winemetal::get() else {
        return Stage::Done;
    };
    // SAFETY: winemetal calls; the device is this capture's own reference
    // and goes with it.
    unsafe {
        (wm.MTLCaptureManager_stopCapture)(manager);
        (wm.NSObject_release)(device);
    }
    let there = trace_is_there(out);
    if there {
        tracing::info!(out = %out.display(), "gpu capture: stopped; the trace is there")
    } else {
        tracing::warn!(out = %out.display(), "gpu capture: stopped; the trace is not there");
    }
    Stage::Done
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_read_once_and_means_what_it_says() {
        assert_eq!(parse(""), None);
        assert_eq!(parse(";frames=3"), None);
        assert_eq!(parse("check"), Some(Mode::Check));
        assert_eq!(parse("check;frames=3"), Some(Mode::Check));
        assert_eq!(
            parse("/tmp/capture"),
            Some(Mode::Capture {
                dir: "/tmp/capture".into(),
                frames: 1
            })
        );
        assert_eq!(
            parse("/tmp/capture;frames=7"),
            Some(Mode::Capture {
                dir: "/tmp/capture".into(),
                frames: 7
            })
        );
        assert_eq!(
            parse("/tmp/capture;frames=0"),
            Some(Mode::Capture {
                dir: "/tmp/capture".into(),
                frames: 1
            })
        );
        assert_eq!(
            parse("/tmp/capture;frames=abc"),
            Some(Mode::Capture {
                dir: "/tmp/capture".into(),
                frames: 1
            })
        );
        assert_eq!(
            parse("/tmp/capture;junk"),
            Some(Mode::Capture {
                dir: "/tmp/capture".into(),
                frames: 1
            })
        );
    }
}
