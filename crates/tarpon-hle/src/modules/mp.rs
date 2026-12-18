//! `TARPON_MP`: the multiplayer client behind an environment variable.
//!
//! `TARPON_MP=<path of mm_client.dll>;<args>` — the args pass through to
//! `mm_init` verbatim (they may contain `;`, e.g.
//! `server=192.0.2.20:30120;name=player1`). When the variable is unset,
//! nothing happens and nothing is logged.
//!
//! When set, the DLL loads with `LoadLibraryExW`, `mm_init`/`mm_tick`/
//! `mm_shutdown` resolve with `GetProcAddress`, one static
//! [`TarponMpApi`] is built, and `mm_init` runs. [`wrap`] then puts the
//! per-frame tick and the pad injection on the title's input poll (T10);
//! the overlay text goes to the HUD one line per source (`hud_line`, through
//! `tarpon_core::overlay::set_line`).
//!
//! The title runs on Windows (under Wine on the Mac), so the loader and the
//! `VirtualQuery`-based `read`/`write` are `cfg(windows)`; the wrapper's
//! call site in `gameinput` stays platform-free, and on a non-Windows host
//! nothing loads and [`wrap`] passes the source through.

use std::sync::OnceLock;

use super::gameinput::{KeyState, PadState, Source};

#[cfg(windows)]
use std::sync::Mutex;
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
#[cfg(windows)]
use tarpon_mp_api::{API_VERSION, MpPad, TarponMpApi};
#[cfg(windows)]
use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS;

/// The parsed `TARPON_MP` value: the DLL path and the args text.
#[derive(Clone, Debug, PartialEq)]
pub struct MpArgs {
    /// Everything before the first `;`.
    pub dll: String,
    /// Everything after it, verbatim (empty when there was no `;`).
    pub args: String,
}

/// Splits `TARPON_MP` at its first `;`.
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
    api: TarponMpApi,
    tick: tarpon_mp_api::MmTickFn,
    /// `mm_init` returned 0; only then does anything tick.
    inited: bool,
    /// `mm_shutdown`; nothing calls it yet (the process exit ends the
    /// client anyway), T19 will wire it.
    #[allow(dead_code)]
    shutdown: tarpon_mp_api::MmShutdownFn,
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

/// Reads `TARPON_MP`, loads the DLL and calls `mm_init`. Any failure is
/// one `tracing::warn!` line and the game continues without MM.
pub fn init() {
    let value = match std::env::var("TARPON_MP") {
        Ok(value) => value,
        Err(_) => return,
    };
    if value.trim().is_empty() {
        tracing::warn!(target: "mm", "TARPON_MP is set but empty");
        return;
    }
    let parsed = parse_mp_env(&value);
    #[cfg(windows)]
    load_and_init(&parsed);
    #[cfg(not(windows))]
    {
        let _ = parsed;
        tracing::warn!(target: "mm", "TARPON_MP is set; this host cannot load the client DLL");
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
    let init_fn: tarpon_mp_api::MmInitFn = unsafe { std::mem::transmute(init_addr) };
    // SAFETY: as above for `mm_tick`.
    let tick_fn: tarpon_mp_api::MmTickFn = unsafe { std::mem::transmute(tick_addr) };
    // SAFETY: as above for `mm_shutdown`.
    let shutdown_fn: tarpon_mp_api::MmShutdownFn = unsafe { std::mem::transmute(shutdown_addr) };

    let api = TarponMpApi {
        version: API_VERSION,
        size: std::mem::size_of::<TarponMpApi>() as u32,
        image_base,
        read,
        write,
        world_frame,
        set_pad,
        overlay_text,
        log,
        detour,
    };
    // SAFETY: `api` outlives the call; `parsed.args` is UTF-8 of
    // `args.len()` bytes (a dangling pointer with length 0 is fine).
    let code = unsafe { init_fn(&api, parsed.args.as_ptr(), parsed.args.len()) };
    if code != 0 {
        // Ask the DLL why (optional export; absent in older builds, which
        // are usually the cause: a stale mm_client.dll with another API
        // version).
        // SAFETY: `module` is loaded; the name is NUL-terminated.
        let reason = unsafe { GetProcAddress(module, c"mm_last_error".as_ptr() as *const u8) }
            .map(|addr| {
                // SAFETY: the export has exactly the `MmLastErrorFn` signature.
                let f: tarpon_mp_api::MmLastErrorFn = unsafe { std::mem::transmute(addr) };
                let mut buf = [0u8; 512];
                // SAFETY: `buf` is valid for its length.
                let n = unsafe { f(buf.as_mut_ptr(), buf.len()) };
                String::from_utf8_lossy(&buf[..n.min(buf.len())]).into_owned()
            })
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| {
                format!("(no mm_last_error export: stale mm_client.dll? host API v{API_VERSION})")
            });
        tracing::warn!(target: "mm", "mm_init returned {code}: {reason}; the game runs without MM");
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
    tarpon_gpu::bench::world_frame()
}

/// The client's `log` entry.
#[cfg(windows)]
extern "C" fn log(text: *const u8, len: usize) {
    let text = str_of(text, len);
    tracing::info!(target: "mm", "{}", text);
}

/// The trampoline pool (T19 step 2): one 64 KiB page below the image,
/// within rel32 reach, bump-allocated by every detour (the same shape as
/// `tarpon_loader::amd::patch`'s pool).
#[cfg(windows)]
const POOL_SIZE: usize = 1 << 16;

/// The detour thunk's bytes (T19 step 2); the hook slot follows it.
///
/// Builds a [`tarpon_mp_api::NativeCall`] on its own stack frame
/// (site + the four fastcall registers), calls the hook through a pointer
/// slot (the hook lives in mm_client.dll, possibly beyond rel32 reach),
/// then jumps to the trampoline (the copied original bytes + jump back).
/// Frame: 72 bytes = 40-byte call block at `[rsp+32, rsp+72)` + 32 bytes
/// of shadow space below it; the stack stays 16-byte aligned for the call.
#[cfg(windows)]
const THUNK_LEN: usize = 72;

/// The hook address slot (8 bytes) right after the thunk.
#[cfg(windows)]
const SLOT_AT: usize = THUNK_LEN;

#[cfg(windows)]
struct Pool {
    /// 0 when the allocation failed.
    base: u64,
    used: usize,
}

#[cfg(windows)]
static POOL: OnceLock<Mutex<Pool>> = OnceLock::new();

/// Reserves `need` bytes of the trampoline pool; `None` when the pool is
/// gone or full.
#[cfg(windows)]
fn pool_take(need: usize) -> Option<u64> {
    let mut pool = POOL
        .get_or_init(|| {
            let base = alloc_pool();
            Mutex::new(Pool { base, used: 0 })
        })
        .lock()
        .ok()?;
    if pool.base == 0 || pool.used + need > POOL_SIZE {
        return None;
    }
    let at = pool.base + pool.used as u64;
    pool.used += need;
    Some(at)
}

/// Allocates the trampoline pool below the image (like `amd::patch`).
#[cfg(windows)]
fn alloc_pool() -> u64 {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };
    let Some(base) = IMAGE_BASE.get() else {
        return 0;
    };
    for step in 1..32000u64 {
        let Some(want) = base.checked_sub(step << 16) else {
            break;
        };
        // SAFETY: a reservation at a hint; failure returns null.
        let p = unsafe {
            VirtualAlloc(
                want as *const std::ffi::c_void,
                POOL_SIZE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_EXECUTE_READWRITE,
            )
        };
        if !p.is_null() {
            return p as u64;
        }
    }
    tracing::warn!(target: "mm", "detour: no memory near the image for the trampoline pool");
    0
}

/// The client's `detour` entry (T19 step 2, API v2): see
/// [`tarpon_mp_api::MmDetourFn`].
#[cfg(windows)]
unsafe extern "C" fn detour(
    rva: u32,
    expected: *const u8,
    expected_len: usize,
    hook: tarpon_mp_api::MmHookFn,
) -> u64 {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let Some(base) = IMAGE_BASE.get() else {
        return 0;
    };
    let site = base + u64::from(rva);
    // 1. Byte check: the site must hold the expected bytes (the wrong
    // build fails here instead of patching blindly). `expected_len == 0`
    // (or a null pointer) skips the check.
    if expected_len > 0 && !expected.is_null() {
        let mut buf = vec![0u8; expected_len];
        if !read(site, buf.as_mut_ptr(), expected_len) {
            tracing::warn!(target: "mm", "detour rva {rva:#x}: the site is not readable");
            return 0;
        }
        // SAFETY: the caller passes `expected_len` readable bytes.
        let want = unsafe { std::slice::from_raw_parts(expected, expected_len) };
        if buf != want {
            tracing::warn!(
                target: "mm",
                "detour rva {rva:#x}: the site's bytes differ; not this build"
            );
            return 0;
        }
    }
    if expected_len < 5 {
        // The site patch is a 5-byte rel32 jump; the copy must cover it.
        tracing::warn!(target: "mm", "detour rva {rva:#x}: len {expected_len} < 5");
        return 0;
    }
    // 2. The thunk + hook slot + trampoline (the copy + the jump back).
    let need = THUNK_LEN + 8 + expected_len + 5;
    let Some(at) = pool_take(need) else {
        return 0;
    };
    let thunk = at;
    let slot = at + SLOT_AT as u64;
    let trampoline = at + (SLOT_AT + 8) as u64;
    // 3. The thunk (see [`THUNK_LEN`]): the call block at [rsp+0x20]
    // holds the site and the four fastcall registers; the hook is called
    // through the slot (its DLL may be beyond rel32 reach).
    let mut code: Vec<u8> = Vec::with_capacity(THUNK_LEN);
    code.extend_from_slice(&[0x48, 0x81, 0xEC, 0x48, 0x00, 0x00, 0x00]); // sub rsp, 0x48
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&site.to_ne_bytes()); // mov rax, site
    code.extend_from_slice(&[0x48, 0x89, 0x84, 0x24, 0x20, 0x00, 0x00, 0x00]); // [rsp+0x20] <- rax
    code.extend_from_slice(&[0x48, 0x89, 0x8C, 0x24, 0x28, 0x00, 0x00, 0x00]); // [rsp+0x28] <- rcx
    code.extend_from_slice(&[0x48, 0x89, 0x94, 0x24, 0x30, 0x00, 0x00, 0x00]); // [rsp+0x30] <- rdx
    code.extend_from_slice(&[0x4C, 0x89, 0x84, 0x24, 0x38, 0x00, 0x00, 0x00]); // [rsp+0x38] <- r8
    code.extend_from_slice(&[0x4C, 0x89, 0x8C, 0x24, 0x40, 0x00, 0x00, 0x00]); // [rsp+0x40] <- r9
    code.extend_from_slice(&[0x48, 0x8D, 0x8C, 0x24, 0x20, 0x00, 0x00, 0x00]); // lea rcx, [rsp+0x20]
    code.push(0xFF);
    code.push(0x15);
    let rel_at = thunk + code.len() as u64;
    let rel = (slot as i64 - (rel_at + 4) as i64) as i32;
    code.extend_from_slice(&rel.to_ne_bytes()); // call [rip+slot]
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x48]); // add rsp, 0x48
    code.push(0xE9);
    let rel_at = thunk + code.len() as u64;
    let rel = (trampoline as i64 - (rel_at + 4) as i64) as i32;
    code.extend_from_slice(&rel.to_ne_bytes()); // jmp trampoline
    debug_assert_eq!(code.len(), THUNK_LEN);
    // 4. The trampoline: the copied original bytes + the jump back.
    let mut tramp: Vec<u8> = Vec::with_capacity(expected_len + 5);
    // SAFETY: the site holds `expected_len` readable code bytes (checked
    // above, or no check was asked for).
    tramp.extend_from_slice(unsafe { std::slice::from_raw_parts(site as *const u8, expected_len) });
    tramp.push(0xE9);
    let rel_at = trampoline + tramp.len() as u64;
    let back = site + expected_len as u64;
    let rel = (back as i64 - (rel_at + 4) as i64) as i32;
    tramp.extend_from_slice(&rel.to_ne_bytes());
    // 5. Copy both into the pool (it is RWX already).
    let hook_addr = hook as usize;
    // SAFETY: the pool page is committed RWX from `at` for `need` bytes;
    // `code` and `tramp` hold at most their capacities.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), thunk as *mut u8, code.len());
        std::ptr::copy_nonoverlapping(hook_addr.to_ne_bytes().as_ptr(), slot as *mut u8, 8);
        std::ptr::copy_nonoverlapping(tramp.as_ptr(), trampoline as *mut u8, tramp.len());
    }
    // 6. Patch the site: jmp rel32 to the thunk.
    let mut patch = [0xE9u8, 0, 0, 0, 0];
    let rel = (thunk as i64 - (site as i64 + 5)) as i32;
    patch[1..].copy_from_slice(&rel.to_ne_bytes());
    let mut old = 0u32;
    // SAFETY: the title's code, RWX for the moment of the write, before
    // any title thread runs (the plan: detour from mm_init).
    let ok = unsafe {
        VirtualProtect(
            site as *const std::ffi::c_void,
            5,
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) != 0
    };
    if ok {
        // SAFETY: the site is writable for this moment; `patch` is 5 bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(patch.as_ptr(), site as *mut u8, 5);
            VirtualProtect(site as *const std::ffi::c_void, 5, old, &mut old);
            FlushInstructionCache(GetCurrentProcess(), site as *const std::ffi::c_void, 5);
            FlushInstructionCache(GetCurrentProcess(), at as *const std::ffi::c_void, need);
        }
        tracing::info!(
            target: "mm",
            "detour rva {rva:#x}: site {site:#x} -> thunk {thunk:#x}, trampoline {trampoline:#x}"
        );
        trampoline
    } else {
        tracing::warn!(target: "mm", "detour rva {rva:#x}: VirtualProtect failed");
        0
    }
}

/// How many HUD lines the overlay path can show: the HUD
/// (`tarpon_core::overlay::set_line`) keeps at most eight sources.
pub const OVERLAY_SOURCES: usize = 8;

/// Splits the client's overlay text (lines separated by `\n`, at most
/// [`OVERLAY_SOURCES`] used) into one `(source, line)` pair per HUD
/// source `mp0..mp7`. Unused sources come back with an empty line, which
/// removes them from the HUD (so a shrinking overlay leaves nothing
/// behind). Longer texts are cut at eight lines.
pub fn overlay_sources(text: &str) -> Vec<(String, String)> {
    let mut lines = text.lines();
    (0..OVERLAY_SOURCES)
        .map(|i| {
            let line = lines.next().unwrap_or("").trim().to_string();
            (format!("mp{i}"), line)
        })
        .collect()
}

/// Puts one overlay line on the screen (T11): the HUD's text API
/// (`tarpon_core::overlay::set_line`) shows it below the HUD's own lines
/// (nothing is drawn while `TARPON_HUD=off`). An empty `line` removes the
/// source. A changed, non-empty line is logged as well.
#[cfg(windows)]
fn hud_line(source: &str, line: &str) {
    if !line.is_empty() {
        tracing::info!(target: "mm", "overlay {source}: {line}");
    }
    tarpon_core::overlay::set_line(source, line);
}

/// The client's `overlay_text` entry (T11): the text goes to the HUD one
/// line per source ([`overlay_sources`] -> [`hud_line`]); an unchanged
/// text does nothing.
#[cfg(windows)]
extern "C" fn overlay_text(text: *const u8, len: usize) {
    let text = str_of(text, len);
    let Some(mp) = MP.get() else { return };
    let Ok(mut current) = mp.overlay.lock() else {
        return;
    };
    if *current != text {
        *current = text.clone();
        for (source, line) in overlay_sources(&text) {
            hud_line(&source, &line);
        }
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
    copy_between(addr, out, len, false);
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
    copy_between(addr, data as *mut u8, len, true);
    true
}

/// Copies `len` bytes between `addr` and `out` with the decommit repair
/// armed. The title's streaming thread releases pages while a snapshot
/// copies them — `range_ok` saw them committed, the copy found them
/// reserved (the R5 crash) — so an access violation here re-commits the
/// faulting region and the access is made again. Faults while no copy is
/// armed keep their old path (the crash reporter).
#[cfg(windows)]
fn copy_between(addr: u64, out: *mut u8, len: usize, write: bool) {
    install_repair();
    REPAIR.with(|r| r.set(true));
    if write {
        // SAFETY: `range_ok` proved `[addr, addr + len)` committed and
        // read/write-copyable (never execute); `out` has at least `len`
        // bytes. A page the title releases mid-copy is re-committed by
        // `repair_fault`, so the copy cannot fault the thread away.
        unsafe { std::ptr::copy_nonoverlapping(out, addr as *mut u8, len) };
    } else {
        // SAFETY: as above for the read direction; `out` is the client's
        // buffer of at least `len` bytes.
        unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out, len) };
    }
    REPAIR.with(|r| r.set(false));
}

#[cfg(windows)]
thread_local! {
    /// Whether a client copy runs on this thread: `repair_fault` only
    /// takes faults while it is set.
    static REPAIR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Installs the repair handler once, ahead of the crash reporter's (the
/// gpu crates install theirs the same way).
#[cfg(windows)]
fn install_repair() {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler;
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        // SAFETY: `repair_fault` is a valid handler; priority 1 puts it
        // first in the chain.
        unsafe { AddVectoredExceptionHandler(1, Some(repair_fault)) };
    });
}

/// The repair handler: while a copy is armed, an access violation is
/// answered by making the faulting page accessible again — a released or
/// reserved range is committed whole (fresh pages read as zero, what the
/// title had streamed out), a committed but blocked page is made
/// readable — and the access is made again. Everything else — an unarmed
/// fault, a page no step can open, a non-violation — passes on to the
/// next handler. The decisions go to the `mm` log: a run whose handler
/// passed its fault showed the whole-region commit alone can miss.
#[cfg(windows)]
unsafe extern "system" fn repair_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc,
        VirtualProtect, VirtualQuery,
    };
    // x64 page granularity: `VirtualQuery`'s region sizes are multiples
    // of it, and the faulting address rounds down to its page.
    const PAGE: usize = 4096;
    // SAFETY: the system passes the exception being dispatched.
    let rec = unsafe { &*(*info).ExceptionRecord };
    if rec.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || !REPAIR.with(|r| r.get()) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let addr = rec.ExceptionInformation[1];
    // SAFETY: zeroing a `MEMORY_BASIC_INFORMATION` is plain; the query
    // below fills it.
    let mut query: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `addr` is the faulting title address; the query fills
    // `query` with its region.
    let got = unsafe {
        VirtualQuery(
            addr as *const std::ffi::c_void,
            &mut query,
            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    if got == 0 {
        tracing::info!(target: "mm", "repair: no region at {addr:#x}: pass on");
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // A range still reserved (decommitted) is committed with MEM_COMMIT
    // alone: MEM_RESERVE over an existing reservation is refused. A free
    // range (released by the title) needs both.
    let kind = if query.State == MEM_RESERVE {
        MEM_COMMIT
    } else {
        MEM_COMMIT | MEM_RESERVE
    };
    let commit = |base: *const std::ffi::c_void, size: usize| {
        // SAFETY: `base`/`size` name a range of the title's address space
        // (the query's region or the faulting page); a commit that cannot
        // be satisfied returns null and the handler passes the fault on.
        unsafe { !VirtualAlloc(base, size, kind, PAGE_READWRITE).is_null() }
    };
    let page = (addr & !(PAGE - 1)) as *const std::ffi::c_void;
    if query.State != MEM_COMMIT {
        // A released or reserved range: commit it whole (one fault fixes
        // every page of it), else the faulting page alone (a whole-region
        // commit can fail inside a bigger reservation).
        if commit(query.BaseAddress, query.RegionSize) {
            tracing::info!(
                target: "mm",
                "repair: committed region {:#x}+{:#x} at {addr:#x}",
                query.BaseAddress as u64,
                query.RegionSize,
            );
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if commit(page, PAGE) {
            tracing::info!(target: "mm", "repair: committed page at {addr:#x}");
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        tracing::info!(
            target: "mm",
            "repair: region {:#x}+{:#x} stayed free at {addr:#x}: pass on",
            query.BaseAddress as u64,
            query.RegionSize,
        );
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let mut old: u32 = 0;
    // SAFETY: `query`'s region is committed; making the faulting page
    // readable/writable opens a blocked (no-access) one for the copy.
    let opened = unsafe { VirtualProtect(page, PAGE, PAGE_READWRITE, &mut old) } != 0;
    if opened {
        tracing::info!(
            target: "mm",
            "repair: protect {:#x} -> READWRITE at {addr:#x}",
            old,
        );
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    tracing::info!(target: "mm", "repair: protect failed at {addr:#x}: pass on");
    EXCEPTION_CONTINUE_SEARCH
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
        // `RegionSize` counts from the region base (the page that holds
        // `cursor`), not from `cursor`, so step from the base; stepping from
        // `cursor` skips the start of the next region.
        let next = (info.BaseAddress as u64).saturating_add(info.RegionSize as u64);
        cursor = next.max(cursor + 1);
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
    let w = tarpon_gpu::bench::world_frame();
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
fn mm_pad() -> Option<tarpon_mp_api::MpPad> {
    MP.get()
        .and_then(|mp| mp.pad.lock().ok().and_then(|pad| *pad))
}

#[cfg(not(windows))]
fn mm_pad() -> Option<tarpon_mp_api::MpPad> {
    None
}

fn pad_to_state(pad: &tarpon_mp_api::MpPad) -> PadState {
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

/// Slot `slot`'s pad: MM's when it set one (`mm`), else the inner
/// source's. With `read_host`, the inner source's pad is read even when
/// MM's is served (and dropped), as the title's own reads of a real pad do.
fn serve_pad(
    inner: &mut dyn Source,
    slot: usize,
    mm: Option<tarpon_mp_api::MpPad>,
    read_host: bool,
) -> Option<PadState> {
    match mm {
        Some(pad) => {
            if read_host {
                let _ = inner.pad(slot);
            }
            Some(pad_to_state(&pad))
        }
        None => inner.pad(slot),
    }
}

/// `TARPON_MP_READ_HOST_PAD=1` (a diagnostic, off by default): while MM
/// serves slot 0's pad (the autopilot), the host pad in that slot is still
/// read every poll, as in a session with a real pad; the boat-start freeze
/// of 13 Dec came only with a real pad read while it rumbled.
fn read_host_pad() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_MP_READ_HOST_PAD").is_some_and(|v| v == "1"))
}

struct MmWrap {
    inner: Box<dyn Source>,
}

impl Source for MmWrap {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        tick_once();
        let mm = if slot == 0 { mm_pad() } else { None };
        serve_pad(&mut *self.inner, slot, mm, read_host_pad())
    }

    fn keys(&mut self) -> Vec<KeyState> {
        self.inner.keys()
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn scripted_keys(&mut self) -> Vec<KeyState> {
        self.inner.scripted_keys()
    }

    fn kbm(&mut self) -> Option<super::gameinput::KbmHost> {
        self.inner.kbm()
    }

    fn rumble(&mut self, slot: usize, low: u16, high: u16) {
        self.inner.rumble(slot, low, high)
    }

    fn rumbler(&self) -> super::gameinput::Rumbler {
        self.inner.rumbler()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_at_the_first_semicolon() {
        let parsed = parse_mp_env(r"Z:\games\mm_client.dll;server=127.0.0.1:30120;name=player1");
        assert_eq!(parsed.dll, r"Z:\games\mm_client.dll");
        assert_eq!(parsed.args, "server=127.0.0.1:30120;name=player1");
    }

    /// A full Windows path as Wine passes it, with two args.
    #[test]
    fn r1_value_splits() {
        let v = r"Z:\Users\me\tarpon-multiplayer\target\x86_64-pc-windows-gnullvm\release\mm_client.dll;server=127.0.0.1:30120;name=test";
        let parsed = parse_mp_env(v);
        assert_eq!(
            parsed.dll,
            r"Z:\Users\me\tarpon-multiplayer\target\x86_64-pc-windows-gnullvm\release\mm_client.dll"
        );
        assert_eq!(parsed.args, "server=127.0.0.1:30120;name=test");
    }

    #[test]
    fn no_semicolon_means_no_args() {
        let parsed = parse_mp_env("mm_client.dll");
        assert_eq!(parsed.dll, "mm_client.dll");
        assert_eq!(parsed.args, "");
    }

    /// The overlay text becomes one pair per HUD source; unused sources
    /// are empty (they clear), extra lines are cut, blanks are trimmed.
    #[test]
    fn overlay_text_splits_into_hud_sources() {
        let pairs = overlay_sources("MM connected\n  net: rtt 40 ms \nclock");
        assert_eq!(pairs.len(), OVERLAY_SOURCES);
        assert_eq!(pairs[0], ("mp0".to_string(), "MM connected".to_string()));
        assert_eq!(pairs[1].1, "net: rtt 40 ms");
        assert_eq!(pairs[2].1, "clock");
        assert!(pairs[3..].iter().all(|(_, l)| l.is_empty()));
        assert_eq!(pairs[7].0, "mp7");
        let long: String = (0..12).map(|i| format!("l{i}\n")).collect();
        let pairs = overlay_sources(&long);
        assert_eq!(pairs.len(), OVERLAY_SOURCES);
        assert_eq!(pairs[7].1, "l7");
        assert!(overlay_sources("").iter().all(|(_, l)| l.is_empty()));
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

    /// `TARPON_MP_READ_HOST_PAD=1`: MM's pad is served either way; the
    /// host pad is read beside it only with the switch.
    #[test]
    fn the_host_pad_is_read_beside_mms_only_when_asked() {
        struct Counting(u32);
        impl Source for Counting {
            fn pad(&mut self, _slot: usize) -> Option<PadState> {
                self.0 += 1;
                Some(PadState {
                    buttons: 7,
                    ..Default::default()
                })
            }
            fn keys(&mut self) -> Vec<KeyState> {
                Vec::new()
            }
            fn rumble(&mut self, _slot: usize, _low: u16, _high: u16) {}
        }
        let mm = tarpon_mp_api::MpPad {
            buttons: 3,
            ..Default::default()
        };
        let mut host = Counting(0);
        assert_eq!(
            serve_pad(&mut host, 0, Some(mm), false).map(|p| p.buttons),
            Some(3)
        );
        assert_eq!(host.0, 0);
        assert_eq!(
            serve_pad(&mut host, 0, Some(mm), true).map(|p| p.buttons),
            Some(3)
        );
        assert_eq!(host.0, 1);
        assert_eq!(
            serve_pad(&mut host, 0, None, false).map(|p| p.buttons),
            Some(7)
        );
        assert_eq!(host.0, 2);
    }

    /// The decommit repair: a page the title releases while a copy runs
    /// is re-committed (zeros) and the copy completes, instead of the
    /// fault killing the thread (the R5 snapshot crash).
    #[cfg(windows)]
    #[test]
    fn copy_between_recommits_a_released_page() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };
        const PAGE: usize = 4096;
        // SAFETY: the test owns the allocation; two pages, the second
        // decommitted below, like the title's streaming thread does.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        assert!(!base.is_null());
        let mut src = [0u8; 2 * PAGE];
        for (i, byte) in src.iter_mut().enumerate() {
            *byte = (i % 251) as u8;
        }
        // SAFETY: the allocation is `2 * PAGE` readable/writable bytes.
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), base as *mut u8, 2 * PAGE) };
        let second = (base as usize + PAGE) as *mut std::ffi::c_void;
        // SAFETY: decommitting the second page (the fault the repair takes).
        let decommitted = unsafe { VirtualFree(second, PAGE, MEM_DECOMMIT) };
        assert_ne!(decommitted, 0);
        let mut got = [0u8; 2 * PAGE];
        // SAFETY: reading across both pages; the handler re-commits the
        // released one, so the copy runs to its end.
        copy_between(base as u64, got.as_mut_ptr(), 2 * PAGE, false);
        assert_eq!(&got[..PAGE], &src[..PAGE]);
        assert!(got[PAGE..].iter().all(|&b| b == 0));
        // SAFETY: releasing the allocation (the repair re-committed page two).
        let released = unsafe { VirtualFree(base, 0, MEM_RELEASE) };
        assert_ne!(released, 0);
    }
}
