//! `MANGROVE_MP`: the multiplayer client behind an environment variable.
//!
//! `MANGROVE_MP=<path of mm_client.dll>;<args>` — the args pass through to
//! `mm_init` verbatim (they may contain `;`, e.g.
//! `server=192.168.1.20:30120;name=leon`). When the variable is unset,
//! nothing happens and nothing is logged.
//!
//! When set, the DLL loads with `LoadLibraryExW`, `mm_init`/`mm_tick`/
//! `mm_shutdown` resolve with `GetProcAddress`, one static
//! [`MangroveMpApi`] is built, and `mm_init` runs. [`wrap`] then puts the
//! per-frame tick and the pad injection on the title's input poll (T10);
//! the overlay text falls back to the log until the present path grows a
//! text hook (T11, see `docs/questions.md`).
//!
//! The title runs on Windows (under Wine on the Mac), so the loader and the
//! `VirtualQuery`-based `read`/`write` are `cfg(windows)`; the wrapper's
//! call site in `gameinput` stays platform-free, and on a non-Windows host
//! nothing loads and [`wrap`] passes the source through.

use std::sync::OnceLock;

use super::gameinput::{KeyState, PadState, Source};

#[cfg(windows)]
use mangrove_mp_api::{API_VERSION, MangroveMpApi, MpPad};
#[cfg(windows)]
use std::sync::Mutex;
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The parsed `MANGROVE_MP` value: the DLL path and the args text.
#[derive(Clone, Debug, PartialEq)]
pub struct MpArgs {
    /// Everything before the first `;`.
    pub dll: String,
    /// Everything after it, verbatim (empty when there was no `;`).
    pub args: String,
}

/// Splits `MANGROVE_MP` at its first `;`.
pub fn parse_mp_env(value: &str) -> MpArgs {
    match value.split_once(';') {
        Some((dll, args)) => MpArgs {
            dll: dll.trim().to_string(),
            args: args.to_string(),
        },
        None => MpArgs {
            dll: value.trim().to_string(),
            args: String::new(),
        },
    }
}

/// The title image's base, set from `run.rs` before [`init`].
static IMAGE_BASE: OnceLock<u64> = OnceLock::new();

/// Hands the API table its `image_base`.
pub fn set_image_base(base: u64) {
    let _ = IMAGE_BASE.set(base);
}

/// The API table's `image_base` entry.
#[cfg(windows)]
extern "C" fn image_base() -> u64 {
    IMAGE_BASE.get().copied().unwrap_or(0)
}

/// The loaded client; set once by [`load_and_init`], read by [`wrap`] and
/// [`tick_once`].
#[cfg(windows)]
struct Mp {
    /// Kept for later tasks (T19 adds the v2 table entries); nothing reads
    /// it yet.
    #[allow(dead_code)]
    api: MangroveMpApi,
    tick: mangrove_mp_api::MmTickFn,
    /// `mm_init` returned 0; only then does anything tick.
    inited: bool,
    /// `mm_shutdown`; nothing calls it yet (the process exit ends the
    /// client anyway), T19 will wire it.
    #[allow(dead_code)]
    shutdown: mangrove_mp_api::MmShutdownFn,
    /// The pad MM set for slot 0; `None` gives the real pad back.
    pad: Mutex<Option<MpPad>>,
    overlay: Mutex<String>,
    last_ticked: AtomicU64,
    first_ticked: AtomicBool,
}

#[cfg(windows)]
static MP: OnceLock<Mp> = OnceLock::new();

/// Whether the client loaded (Windows) or cannot (every other host).
#[cfg(windows)]
fn mp_loaded() -> bool {
    MP.get().is_some()
}

#[cfg(not(windows))]
fn mp_loaded() -> bool {
    false
}

/// Reads `MANGROVE_MP`, loads the DLL and calls `mm_init`. Any failure is
/// one `tracing::warn!` line and the game continues without MM.
pub fn init() {
    let value = match std::env::var("MANGROVE_MP") {
        Ok(value) => value,
        Err(_) => return,
    };
    if value.trim().is_empty() {
        tracing::warn!(target: "mm", "MANGROVE_MP is set but empty");
        return;
    }
    let parsed = parse_mp_env(&value);
    #[cfg(windows)]
    load_and_init(&parsed);
    #[cfg(not(windows))]
    {
        let _ = parsed;
        tracing::warn!(target: "mm", "MANGROVE_MP is set; this host cannot load the client DLL");
    }
}

/// Loads the DLL, builds the table, calls `mm_init` (T09).
#[cfg(windows)]
fn load_and_init(parsed: &MpArgs) {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW};

    let wide: Vec<u16> = parsed.dll.encode_utf16().chain(Some(0)).collect();
    // SAFETY: `wide` is a NUL-terminated path; loading the DLL runs its
    // CRT, which no title code depends on yet.
    let module = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0) };
    if module.is_null() {
        tracing::warn!(
            target: "mm",
            "LoadLibraryExW({}) failed: {}",
            parsed.dll,
            std::io::Error::last_os_error()
        );
        return;
    }
    // SAFETY: `module` is a loaded module; `c"..."` is a NUL-terminated
    // name; the return is `None` when the export is absent.
    let init_addr = unsafe { GetProcAddress(module, c"mm_init".as_ptr() as *const u8) };
    let Some(init_addr) = init_addr else {
        tracing::warn!(target: "mm", "mm_client.dll has no mm_init");
        return;
    };
    // SAFETY: as above for `mm_tick`.
    let tick_addr = unsafe { GetProcAddress(module, c"mm_tick".as_ptr() as *const u8) };
    let Some(tick_addr) = tick_addr else {
        tracing::warn!(target: "mm", "mm_client.dll has no mm_tick");
        return;
    };
    // SAFETY: as above for `mm_shutdown`.
    let shutdown_addr = unsafe { GetProcAddress(module, c"mm_shutdown".as_ptr() as *const u8) };
    let Some(shutdown_addr) = shutdown_addr else {
        tracing::warn!(target: "mm", "mm_client.dll has no mm_shutdown");
        return;
    };
    // SAFETY: the addresses are plain `extern "C"` functions of exactly
    // the signatures `MmInitFn`/`MmTickFn`/`MmShutdownFn`; function
    // pointers are word-sized on every target we build.
    let init_fn: mangrove_mp_api::MmInitFn = unsafe { std::mem::transmute(init_addr) };
    // SAFETY: as above for `mm_tick`.
    let tick_fn: mangrove_mp_api::MmTickFn = unsafe { std::mem::transmute(tick_addr) };
    // SAFETY: as above for `mm_shutdown`.
    let shutdown_fn: mangrove_mp_api::MmShutdownFn = unsafe { std::mem::transmute(shutdown_addr) };

    let api = MangroveMpApi {
        version: API_VERSION,
        size: std::mem::size_of::<MangroveMpApi>() as u32,
        image_base,
        read,
        write,
        world_frame,
        set_pad,
        overlay_text,
        log,
    };
    // SAFETY: `api` outlives the call; `parsed.args` is UTF-8 of
    // `args.len()` bytes (a dangling pointer with length 0 is fine).
    let code = unsafe { init_fn(&api, parsed.args.as_ptr(), parsed.args.len()) };
    if code != 0 {
        tracing::warn!(target: "mm", "mm_init returned {code}; the game runs without MM");
    } else {
        tracing::info!(target: "mm", "init ok api v{API_VERSION}");
    }
    let _ = MP.set(Mp {
        api,
        tick: tick_fn,
        inited: code == 0,
        shutdown: shutdown_fn,
        pad: Mutex::new(None),
        overlay: Mutex::new(String::new()),
        last_ticked: AtomicU64::new(u64::MAX),
        first_ticked: AtomicBool::new(false),
    });
}

/// The client's `world_frame` entry: the title's presented world frame.
#[cfg(windows)]
extern "C" fn world_frame() -> u64 {
    mangrove_gpu::bench::world_frame()
}

/// The client's `log` entry.
#[cfg(windows)]
extern "C" fn log(text: *const u8, len: usize) {
    let text = str_of(text, len);
    tracing::info!(target: "mm", "{}", text);
}

/// The client's `overlay_text` entry. T11: the present path has no text
/// hook yet, so a change goes to the log instead (see `docs/questions.md`).
#[cfg(windows)]
extern "C" fn overlay_text(text: *const u8, len: usize) {
    let text = str_of(text, len);
    let Some(mp) = MP.get() else { return };
    let Ok(mut current) = mp.overlay.lock() else {
        return;
    };
    if *current != text {
        *current = text.clone();
        tracing::info!(target: "mm", "overlay: {text}");
    }
}

/// The client's `set_pad` entry: slot 0's pad on the next poll.
#[cfg(windows)]
extern "C" fn set_pad(pad: *const MpPad, active: bool) {
    let Some(mp) = MP.get() else { return };
    let Ok(mut slot) = mp.pad.lock() else { return };
    *slot = if active && !pad.is_null() {
        // SAFETY: the client writes a whole `MpPad` and keeps it alive for
        // the call.
        Some(unsafe { *pad })
    } else {
        None
    };
}

/// The client's `read` entry: copies `len` bytes at `addr` into `out`.
#[cfg(windows)]
extern "C" fn read(addr: u64, out: *mut u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if !range_ok(addr, len, readable) {
        return false;
    }
    // SAFETY: `range_ok` proved `[addr, addr + len)` committed and
    // readable; `out` is the client's buffer of at least `len` bytes.
    unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out, len) };
    true
}

/// The client's `write` entry: writes `len` bytes from `data` to `addr`.
#[cfg(windows)]
extern "C" fn write(addr: u64, data: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    if !range_ok(addr, len, writable) {
        return false;
    }
    // SAFETY: `range_ok` proved `[addr, addr + len)` committed and
    // read/write-copyable (never execute); `data` has at least `len` bytes.
    unsafe { std::ptr::copy_nonoverlapping(data, addr as *mut u8, len) };
    true
}

/// The page protect bits a read accepts.
#[cfg(windows)]
fn readable(protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{
        PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    protect != PAGE_NOACCESS
        && protect
            & (PAGE_READONLY
                | PAGE_READWRITE
                | PAGE_WRITECOPY
                | PAGE_EXECUTE
                | PAGE_EXECUTE_READ
                | PAGE_EXECUTE_READWRITE
                | PAGE_EXECUTE_WRITECOPY)
            != 0
}

/// The page protect bits a write accepts: title data, never execute.
#[cfg(windows)]
fn writable(protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, PAGE_WRITECOPY};
    protect & (PAGE_READWRITE | PAGE_WRITECOPY) != 0
}

/// Walks `[addr, addr + len)` with `VirtualQuery`: every region it touches
/// must be committed and pass `keep` (its `Protect`).
#[cfg(windows)]
fn range_ok(addr: u64, len: usize, keep: impl Fn(u32) -> bool) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut cursor = addr;
    let end = addr.saturating_add(len as u64);
    while cursor < end {
        // SAFETY: zeroing a `MEMORY_BASIC_INFORMATION` is plain; `info` is
        // filled by the query below.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is `size_of::<MEMORY_BASIC_INFORMATION>()` bytes;
        // `cursor` is a valid title address (the title is resident).
        let got = unsafe {
            VirtualQuery(
                cursor as *const std::ffi::c_void,
                &mut info,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || info.State != MEM_COMMIT || !keep(info.Protect) {
            return false;
        }
        cursor += (info.RegionSize as u64).max(1);
    }
    true
}

#[cfg(windows)]
fn str_of(text: *const u8, len: usize) -> String {
    if len == 0 || text.is_null() {
        return String::new();
    }
    // SAFETY: the client passes UTF-8 of `len` bytes.
    String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(text, len) }).into_owned()
}

/// The thread the first tick runs on (T10 logs it; T19 cares).
#[cfg(windows)]
fn current_thread() -> String {
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    // SAFETY: a plain query of the calling thread.
    format!("GetCurrentThreadId={}", unsafe { GetCurrentThreadId() })
}

/// Ticks the client once per world frame. Several polls of one frame tick
/// once; the first tick logs the frame and the thread.
#[cfg(windows)]
fn tick_once() {
    let Some(mp) = MP.get() else { return };
    if !mp.inited {
        return;
    }
    let w = mangrove_gpu::bench::world_frame();
    // Only the thread that swaps a new frame in calls mm_tick.
    if mp.last_ticked.swap(w, Ordering::AcqRel) == w {
        return;
    }
    // SAFETY: `mp.tick` is the DLL's mm_tick; it runs on the poll thread,
    // which is the title's input poll (T10).
    unsafe { (mp.tick)(w) };
    if !mp.first_ticked.swap(true, Ordering::AcqRel) {
        tracing::info!(
            target: "mm",
            "first tick world_frame={w} thread={}",
            current_thread()
        );
    }
}

#[cfg(not(windows))]
fn tick_once() {}

/// Puts the tick and the pad injection on the title's input poll (T10).
/// When MM is not loaded, the source passes through unchanged.
pub(crate) fn wrap(source: Box<dyn Source>) -> Box<dyn Source> {
    if mp_loaded() {
        Box::new(MmWrap { inner: source })
    } else {
        source
    }
}

/// The pad MM set for slot 0, if any (a locked-out `Mp` reads as none).
#[cfg(windows)]
fn mm_pad() -> Option<mangrove_mp_api::MpPad> {
    MP.get()
        .and_then(|mp| mp.pad.lock().ok().and_then(|pad| *pad))
}

#[cfg(not(windows))]
fn mm_pad() -> Option<mangrove_mp_api::MpPad> {
    None
}

fn pad_to_state(pad: &mangrove_mp_api::MpPad) -> PadState {
    PadState {
        buttons: pad.buttons,
        left_trigger: pad.left_trigger,
        right_trigger: pad.right_trigger,
        left_x: pad.left_x,
        left_y: pad.left_y,
        right_x: pad.right_x,
        right_y: pad.right_y,
    }
}

struct MmWrap {
    inner: Box<dyn Source>,
}

impl Source for MmWrap {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        tick_once();
        if slot == 0
            && let Some(pad) = mm_pad()
        {
            return Some(pad_to_state(&pad));
        }
        self.inner.pad(slot)
    }

    fn keys(&mut self) -> Vec<KeyState> {
        self.inner.keys()
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn scripted_keys(&mut self) -> Vec<KeyState> {
        self.inner.scripted_keys()
    }

    fn rumble(&mut self, slot: usize, low: u16, high: u16) {
        self.inner.rumble(slot, low, high)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_at_the_first_semicolon() {
        let parsed = parse_mp_env(r"Z:\games\mm_client.dll;server=127.0.0.1:30120;name=leon");
        assert_eq!(parsed.dll, r"Z:\games\mm_client.dll");
        assert_eq!(parsed.args, "server=127.0.0.1:30120;name=leon");
    }

    #[test]
    fn no_semicolon_means_no_args() {
        let parsed = parse_mp_env("mm_client.dll");
        assert_eq!(parsed.dll, "mm_client.dll");
        assert_eq!(parsed.args, "");
    }

    #[test]
    fn empty_value() {
        let parsed = parse_mp_env("");
        assert_eq!(
            parsed,
            MpArgs {
                dll: String::new(),
                args: String::new()
            }
        );
    }

    struct FakeSource;

    impl Source for FakeSource {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            (slot == 0).then(|| PadState {
                buttons: 7,
                ..Default::default()
            })
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _slot: usize, _low: u16, _high: u16) {}
    }

    #[test]
    fn wrap_passes_through_without_mm() {
        // The client is not loaded in this process: wrap must not change
        // behaviour.
        assert!(!mp_loaded());
        let mut wrapped = wrap(Box::new(FakeSource));
        assert_eq!(wrapped.pad(0).map(|p| p.buttons), Some(7));
        assert_eq!(wrapped.pad(1), None);
    }

    #[test]
    fn mm_wrap_forwards_when_mm_is_unset() {
        // MmWrap with no MP entry: every method must reach the inner source.
        let mut wrapped = MmWrap {
            inner: Box::new(FakeSource),
        };
        assert_eq!(wrapped.pad(0).map(|p| p.buttons), Some(7));
        assert!(wrapped.keys().is_empty());
        wrapped.rumble(0, 1, 2);
    }
}
