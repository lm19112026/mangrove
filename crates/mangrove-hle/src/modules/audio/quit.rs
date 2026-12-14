//! Ending the title gently from outside: `MANGROVE_QUIT_FILE=<path>`.
//!
//! Measurement runs used to end the title with a signal. Wine's audio
//! (winecoreaudio, beneath MMDevAPI) starts a CoreAudio output unit when an
//! audio client is initialized and stops and disposes of it only when the
//! client's last reference goes, so a killed title leaves its units running
//! for CoreAudio to clean up after the process is gone. After every such
//! end a Bluetooth headset went silent until it was connected again.
//!
//! With `MANGROVE_QUIT_FILE` set, a thread of ours looks for that file five
//! times a second (`Z:\...`, or a Mac path starting with `/`). Once it is
//! there:
//! 0. no thread is left in the middle of encoding Metal work
//!    (`mangrove_metal::encoding`): new submissions and presents wait at the
//!    gate, those under way finish, and the flights in the air land. A
//!    thread ended while it encodes leaves an encoder that was never ended
//!    in its autorelease pool; Metal then asserts on the dying thread, the
//!    process hangs holding a drawable, and the WindowServer's watchdog
//!    killed the whole GUI session over it (open-bugs H, 5 Dec 2026);
//! 1. every other thread of the process is ended, as `ExitProcess` ends
//!    them, so that nothing uses the audio clients any more;
//! 2. every audio client of MMDevAPI's in this process (the title's own,
//!    the ones behind its spatial streams, capture as well as render) has
//!    its remaining references released, and Wine stops its CoreAudio unit
//!    and disposes of it;
//! 3. the process ends with exit code 0 (`NtTerminateProcess` on itself).
//!
//! Nothing else runs on the way out (no title routine, no cache written),
//! as when the run was killed. Should closing a stream wait on a lock an
//! ended thread held, a watchdog ends the process after [`DEADLINE`].
//!
//! The live clients are known through MMDevAPI's `IAudioClient3` method
//! table, which all its clients share: its `Initialize`,
//! `InitializeSharedAudioStream` and `Release` are pointed at ours before
//! the title runs. Without the variable none of this happens.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{OsStr, c_void};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, mpsc};
use std::time::{Duration, Instant};

use windows::Win32::Media::Audio::{
    DEVICE_STATE_ACTIVE, IAudioCaptureClient, IAudioClient, IAudioClient3, IMMDeviceEnumerator,
    MMDeviceEnumerator, WAVEFORMATEX, eCapture, eRender,
};
use windows::Win32::System::Com::{
    CLSCTX_ALL, COINIT_MULTITHREADED, CoCreateInstance, CoInitializeEx,
};
use windows::core::{GUID, HRESULT, Interface};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, HMODULE, WAIT_OBJECT_0};
use windows_sys::Win32::Storage::FileSystem::{
    DeleteFileW, GetFileAttributesW, INVALID_FILE_ATTRIBUTES, WriteFile,
};
use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_PIN,
    GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW, GetModuleHandleExW,
    GetModuleHandleW, GetProcAddress,
};
use windows_sys::Win32::System::Memory::{
    GetProcessHeap, HeapLock, PAGE_READWRITE, VirtualProtect,
};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThreadId, GetThreadId, THREAD_QUERY_LIMITED_INFORMATION,
    THREAD_SYNCHRONIZE, THREAD_TERMINATE, TerminateProcess, TerminateThread, WaitForSingleObject,
};
use windows_sys::core::{s, w};

/// Names the file that ends the title.
pub const VARIABLE: &str = "MANGROVE_QUIT_FILE";

/// How often the file is looked for.
const POLL: Duration = Duration::from_millis(200);

/// How long closing the streams may take before the process ends without.
pub const DEADLINE: Duration = Duration::from_secs(5);

/// How long the Metal work being encoded may take to finish, and the flights
/// in the air to land, before threads are ended anyway.
const ENCODING_LIMIT: Duration = Duration::from_secs(3);
const LANDING_LIMIT: Duration = Duration::from_secs(3);

// Slots of the `IAudioClient3` method table.
const RELEASE: usize = 2;
const INITIALIZE: usize = 3;
const GET_SERVICE: usize = 14;
const INITIALIZE_SHARED: usize = 20;

type Release = unsafe extern "system" fn(*mut c_void) -> u32;
type Initialize = unsafe extern "system" fn(
    *mut c_void,
    i32,
    u32,
    i64,
    i64,
    *const WAVEFORMATEX,
    *const GUID,
) -> HRESULT;
type InitializeShared =
    unsafe extern "system" fn(*mut c_void, u32, u32, *const WAVEFORMATEX, *const GUID) -> HRESULT;
type GetService = unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT;
type NtGetNextThread = unsafe extern "system" fn(HANDLE, HANDLE, u32, u32, u32, *mut HANDLE) -> i32;

/// MMDevAPI's own methods, which ours call.
struct Originals {
    release: Release,
    initialize: Initialize,
    initialize_shared: Option<InitializeShared>,
}

static ORIGINALS: OnceLock<Originals> = OnceLock::new();

fn originals() -> &'static Originals {
    ORIGINALS
        .get()
        .expect("the method table is patched only once the originals are kept")
}

/// An initialized client: it has a CoreAudio unit running.
#[derive(Clone, Copy)]
struct Stream {
    client: usize,
    capture: bool,
}

/// Every initialized client still alive.
static STREAMS: Mutex<Vec<Stream>> = Mutex::new(Vec::new());

/// The thread ending the process. It holds [`STREAMS`], so its own
/// releases leave the list alone.
static QUITTER: AtomicU32 = AtomicU32::new(0);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Clients with a running unit (for tests).
pub fn tracked() -> usize {
    lock(&STREAMS).len()
}

/// Method `index` of a COM object.
///
/// # Safety
/// `object` is a live COM object whose table has that slot.
unsafe fn method(object: *mut c_void, index: usize) -> usize {
    // SAFETY: as the caller promises.
    unsafe { *(*object.cast::<*const usize>()).add(index) }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    let original = originals().release;
    // SAFETY: plain query.
    if QUITTER.load(Ordering::Relaxed) == unsafe { GetCurrentThreadId() } {
        // SAFETY: MMDevAPI's Release on its own client.
        return unsafe { original(this) };
    }
    // Held across the call: a client freed here cannot be replaced by a new
    // one at the same address before it is off the list.
    let mut streams = lock(&STREAMS);
    // SAFETY: MMDevAPI's Release on its own client.
    let left = unsafe { original(this) };
    if left == 0 {
        streams.retain(|s| s.client != this as usize);
    }
    left
}

unsafe extern "system" fn initialize(
    this: *mut c_void,
    mode: i32,
    flags: u32,
    duration: i64,
    period: i64,
    format: *const WAVEFORMATEX,
    session: *const GUID,
) -> HRESULT {
    // SAFETY: the caller's arguments, passed on.
    let hr =
        unsafe { (originals().initialize)(this, mode, flags, duration, period, format, session) };
    if hr.is_ok() {
        opened(this, format, flags);
    }
    hr
}

unsafe extern "system" fn initialize_shared(
    this: *mut c_void,
    flags: u32,
    period: u32,
    format: *const WAVEFORMATEX,
    session: *const GUID,
) -> HRESULT {
    let original = originals()
        .initialize_shared
        .expect("patched only for an IAudioClient3 table");
    // SAFETY: the caller's arguments, passed on.
    let hr = unsafe { original(this, flags, period, format, session) };
    if hr.is_ok() {
        opened(this, format, flags);
    }
    hr
}

/// `client` has just been initialized: its unit runs until it is released.
fn opened(client: *mut c_void, format: *const WAVEFORMATEX, flags: u32) {
    let capture = captures(client);
    let (rate, channels) = if format.is_null() {
        (0, 0)
    } else {
        // SAFETY: the format the client has just been initialized with.
        let format = unsafe { format.read_unaligned() };
        (format.nSamplesPerSec, format.nChannels)
    };
    tracing::info!(
        flow = if capture { "capture" } else { "render" },
        rate,
        channels,
        flags = format_args!("{flags:#x}"),
        caller = %callers(),
        "audio stream opened (the quit file closes it)"
    );
    let mut streams = lock(&STREAMS);
    if !streams.iter().any(|s| s.client == client as usize) {
        streams.push(Stream {
            client: client as usize,
            capture,
        });
    }
}

/// Whether `client` captures (a microphone, or loopback of an output).
fn captures(client: *mut c_void) -> bool {
    let mut service = std::ptr::null_mut();
    // SAFETY: MMDevAPI's GetService on its own initialized client; the
    // capture client it hands out is released at once (through its own
    // table, which reaches `release` while `STREAMS` is free).
    unsafe {
        let get: GetService = std::mem::transmute(method(client, GET_SERVICE));
        if get(client, &IAudioCaptureClient::IID, &mut service).is_err() || service.is_null() {
            return false;
        }
        let release: Release = std::mem::transmute(method(service, RELEASE));
        release(service);
    }
    true
}

/// Where an initialization came from: the first frames outside Mangrove.
fn callers() -> String {
    let mut frames = [std::ptr::null_mut(); 12];
    // SAFETY: room for the frames asked for; module lookups only read.
    unsafe {
        let n = RtlCaptureStackBackTrace(
            1,
            frames.len() as u32,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        );
        let ours = GetModuleHandleW(std::ptr::null());
        frames[..usize::from(n)]
            .iter()
            .filter(|&&frame| {
                let mut module: HMODULE = std::ptr::null_mut();
                GetModuleHandleExW(
                    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                        | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                    frame as *const u16,
                    &mut module,
                ) == 0
                    || module != ours
            })
            .take(4)
            .map(|&frame| mangrove_loader::locate(frame as usize))
            .collect::<Vec<_>>()
            .join(" < ")
    }
}

/// The file name of `module`.
fn module_name(module: HMODULE) -> String {
    let mut path = [0u16; 260];
    // SAFETY: the buffer's length is passed.
    let n = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&path[..n.min(path.len())]);
    path.rsplit(['\\', '/'])
        .next()
        .unwrap_or_default()
        .to_owned()
}

/// Points MMDevAPI's client table at ours, learning it from a client of
/// the first endpoint that makes one (an output if there is one). No
/// stream is opened.
fn track() -> Result<(), String> {
    // SAFETY: COM on this thread of ours; the objects are MMDevAPI's.
    unsafe {
        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
        let enumerator: IMMDeviceEnumerator =
            CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                .map_err(|e| format!("no device enumerator: {e}"))?;
        for flow in [eRender, eCapture] {
            let Ok(devices) = enumerator.EnumAudioEndpoints(flow, DEVICE_STATE_ACTIVE) else {
                continue;
            };
            for i in 0..devices.GetCount().unwrap_or(0) {
                let Ok(device) = devices.Item(i) else {
                    continue;
                };
                if let Ok(client) = device.Activate::<IAudioClient>(CLSCTX_ALL, None) {
                    return patch(&client);
                }
            }
        }
    }
    Err("no audio endpoint makes a client".into())
}

/// Puts our methods into `client`'s table, which every client of MMDevAPI's
/// shares.
fn patch(client: &IAudioClient) -> Result<(), String> {
    let this = client.as_raw();
    // SAFETY: a live client: its first word is its method table.
    let table = unsafe { *this.cast::<*mut usize>() };
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks the table's module up and pins it, so that the table
    // stays where it is while clients are alive.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
            table as *const u16,
            &mut module,
        )
    } != 0;
    let name = if found {
        module_name(module)
    } else {
        String::new()
    };
    if !name.eq_ignore_ascii_case("mmdevapi.dll") {
        return Err(format!(
            "the audio client's methods are not MMDevAPI's ({name:?})"
        ));
    }
    let three = client.cast::<IAudioClient3>().is_ok();
    let slots = if three {
        INITIALIZE_SHARED + 1
    } else {
        GET_SERVICE + 1
    };
    // SAFETY: MMDevAPI's table, with the slots of IAudioClient(3); each
    // holds a method of that signature.
    let originals = unsafe {
        Originals {
            release: std::mem::transmute::<usize, Release>(*table.add(RELEASE)),
            initialize: std::mem::transmute::<usize, Initialize>(*table.add(INITIALIZE)),
            initialize_shared: three.then(|| {
                std::mem::transmute::<usize, InitializeShared>(*table.add(INITIALIZE_SHARED))
            }),
        }
    };
    if ORIGINALS.set(originals).is_err() {
        return Ok(());
    }
    let size = slots * size_of::<usize>();
    let mut was = 0;
    // SAFETY: the table's own pages, made writable for the stores and given
    // their protection back. Nothing calls through them yet: the title has
    // not started, and the stores are single aligned words.
    unsafe {
        if VirtualProtect(table.cast(), size, PAGE_READWRITE, &mut was) == 0 {
            return Err("the method table cannot be written".into());
        }
        table
            .add(RELEASE)
            .write_volatile(release as *const () as usize);
        table
            .add(INITIALIZE)
            .write_volatile(initialize as *const () as usize);
        if three {
            table
                .add(INITIALIZE_SHARED)
                .write_volatile(initialize_shared as *const () as usize);
        }
        VirtualProtect(table.cast(), size, was, &mut was);
    }
    Ok(())
}

/// `value` as Windows functions take it: a Mac path (`/Users/...`) through
/// Wine's `\\?\unix\` prefix, anything else as it is. NUL-terminated.
fn host_path(value: &OsStr) -> Vec<u16> {
    let text = value.to_string_lossy();
    let text = match text.strip_prefix('/') {
        Some(rest) => format!("\\\\?\\unix\\{}", rest.replace('/', "\\")),
        None => text.into_owned(),
    };
    text.encode_utf16().chain(Some(0)).collect()
}

fn exists(path: &[u16]) -> bool {
    // SAFETY: a NUL-terminated path.
    unsafe { GetFileAttributesW(path.as_ptr()) != INVALID_FILE_ATTRIBUTES }
}

/// A line on standard error past std's lock, which the ending thread holds.
fn raw_line(text: &str) {
    use std::os::windows::io::AsRawHandle;
    let mut written = 0;
    // SAFETY: our standard error handle and a buffer of the given length.
    unsafe {
        WriteFile(
            std::io::stderr().as_raw_handle(),
            text.as_ptr(),
            text.len() as u32,
            &mut written,
            std::ptr::null_mut(),
        )
    };
}

/// With `MANGROVE_QUIT_FILE` set: tracks the audio clients and watches for
/// the file, which then ends the title gently. Returns once the clients are
/// tracked, before the title runs.
pub fn start() {
    if mangrove_metal::shutdown_signal::enabled() {
        // SAFETY: registers a handler of the right type.
        unsafe { windows_sys::Win32::System::Console::SetConsoleCtrlHandler(Some(ctrl), 1) };
    }
    let Some(value) = std::env::var_os(VARIABLE).filter(|v| !v.is_empty()) else {
        return;
    };
    let file = value.to_string_lossy().into_owned();
    let path = host_path(&value);
    if exists(&path) {
        // SAFETY: a NUL-terminated path.
        unsafe { DeleteFileW(path.as_ptr()) };
        tracing::info!(file, "removed a quit file left from an earlier run");
    }
    let (ready, armed) = mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("mangrove quit file".into())
        .spawn(move || {
            let _ = ready.send(track());
            loop {
                std::thread::sleep(POLL);
                if exists(&path) {
                    quit(&path);
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(file, "quit file not watched: {e}");
        return;
    }
    match armed.recv_timeout(Duration::from_secs(10)) {
        Ok(Ok(())) => tracing::info!(
            file,
            "quit file watched: once it exists, the audio streams are closed and the title ends"
        ),
        Ok(Err(why)) => tracing::warn!(
            file,
            why,
            "quit file watched, but no audio stream is tracked: the title just ends"
        ),
        Err(_) => tracing::warn!(
            file,
            "audio setup took over 10 s; the quit file is watched once it is done"
        ),
    }
}

/// Console control events (Wine maps SIGINT to Ctrl-C; a close or logoff too):
/// the shared events are raised so no GPU work stays blocked, then the default
/// handling ends the process. A plain SIGTERM that Wine turns straight into a
/// process kill reaches no handler: the harness sends the quit file first.
unsafe extern "system" fn ctrl(_event: u32) -> i32 {
    mangrove_metal::shutdown_signal::signal_all_now();
    0
}

/// Ends every thread of this process but those in `keep`, until none is left.
fn end_other_threads(keep: &[u32]) -> usize {
    // SAFETY: ntdll's export, of the documented signature.
    let next: NtGetNextThread = unsafe {
        let Some(found) = GetProcAddress(GetModuleHandleW(w!("ntdll.dll")), s!("NtGetNextThread"))
        else {
            return 0;
        };
        std::mem::transmute::<unsafe extern "system" fn() -> isize, NtGetNextThread>(found)
    };
    let access = THREAD_TERMINATE | THREAD_SYNCHRONIZE | THREAD_QUERY_LIMITED_INFORMATION;
    let mut ended = 0;
    // New threads may start while others end; a few passes catch them.
    for _ in 0..16 {
        let mut found = 0;
        let mut thread: HANDLE = std::ptr::null_mut();
        loop {
            let mut following: HANDLE = std::ptr::null_mut();
            // SAFETY: handles of our own process's threads, each closed once
            // the next is had.
            unsafe {
                let status = next(GetCurrentProcess(), thread, access, 0, 0, &mut following);
                if !thread.is_null() {
                    CloseHandle(thread);
                }
                if status != 0 {
                    break;
                }
                thread = following;
                let gone = WaitForSingleObject(thread, 0) == WAIT_OBJECT_0;
                if !gone && !keep.contains(&GetThreadId(thread)) && TerminateThread(thread, 0) != 0
                {
                    found += 1;
                }
            }
        }
        ended += found;
        if found == 0 {
            break;
        }
    }
    ended
}

/// Before any thread is ended: closes the encoding gate and waits for the
/// Metal work being encoded, then lands the flights in the air
/// (`mangrove_metal::encoding`). How many threads were still encoding, and
/// how many command buffers were still in flight (`None`: no module
/// submits Metal work). Before the log and the heap are held, which a
/// thread finishing its encoding may need.
fn settle_metal() -> (u32, Option<u32>) {
    // MANGROVE_SHUTDOWN_SIGNAL_ALL: no flight stays blocked on a shared event
    // value that the threads about to stop would have signalled. Before the
    // gate (encoders in progress may wait for it) and again after it (waits
    // encoded meanwhile), then the flights land.
    let early = mangrove_metal::shutdown_signal::signal_all_now();
    let encoding = mangrove_metal::encoding::close(ENCODING_LIMIT);
    let late = mangrove_metal::shutdown_signal::signal_all_now();
    if early + late != 0 {
        tracing::info!(early, late, "quit: shared events raised to their largest pending wait");
    }
    // MANGROVE_QUIT_DRAIN lands the flights with its own, longer total limit.
    let flights = mangrove_metal::encoding::land(if mangrove_metal::quit_drain::enabled() {
        mangrove_metal::quit_drain::TOTAL_LIMIT
    } else {
        LANDING_LIMIT
    });
    if encoding != 0 {
        tracing::warn!(
            encoding,
            "quit: threads still encoding Metal work after {ENCODING_LIMIT:?}; ending them anyway"
        );
    }
    if flights.is_some_and(|n| n != 0) {
        tracing::warn!(
            flights,
            "quit: command buffers still in flight after {LANDING_LIMIT:?}"
        );
    }
    (encoding, flights)
}

/// Releases `client` until it is gone; how many references that took.
fn release_all(client: usize) -> u32 {
    let release = originals().release;
    let mut n = 0;
    while n < 1 << 16 {
        n += 1;
        // SAFETY: MMDevAPI's client, which nothing else uses any more: its
        // last release stops its CoreAudio unit and disposes of it.
        if unsafe { release(client as *mut c_void) } == 0 {
            break;
        }
    }
    n
}

/// The quit file is there: ends the other threads, closes every stream and
/// ends the process with exit code 0.
fn quit(path: &[u16]) -> ! {
    let at = Instant::now();
    // SAFETY: plain calls; a NUL-terminated path.
    let me = unsafe {
        DeleteFileW(path.as_ptr());
        GetCurrentThreadId()
    };
    // Before any thread ends: the rumble thread sends the motors' stop.
    crate::modules::gameinput::stop_rumbles();
    let (encoding, flights) = settle_metal();
    let mut keep = vec![me];
    let (sender, started) = mpsc::channel();
    let watchdog = std::thread::Builder::new()
        .name("mangrove quit watchdog".into())
        .spawn(move || {
            // SAFETY: plain query.
            let _ = sender.send(unsafe { GetCurrentThreadId() });
            std::thread::sleep(DEADLINE);
            raw_line(
                "Mangrove: quit: closing the audio streams took over 5 s; ending without them\n",
            );
            // SAFETY: ends this process.
            unsafe { TerminateProcess(GetCurrentProcess(), 0) };
        });
    if watchdog.is_ok() {
        keep.extend(started.recv().ok());
    }
    // What closing the streams takes, held before any thread is ended, so
    // that none of those holds it: the list (a release under way finishes
    // first), standard error (the log) and the process heap (MMDevAPI
    // frees into it). The other threads never get them back.
    let streams = lock(&STREAMS);
    QUITTER.store(me, Ordering::Relaxed);
    let log = std::io::stderr().lock();
    // SAFETY: locks the process heap for this thread, which may still use it.
    unsafe { HeapLock(GetProcessHeap()) };
    let capture = streams.iter().filter(|s| s.capture).count();
    tracing::info!(
        streams = streams.len(),
        capture,
        "quit file seen: ending the title gently"
    );
    let mut ended = 0;
    if !streams.is_empty() {
        ended = end_other_threads(&keep);
        // A thread ends when its signal lands.
        std::thread::sleep(Duration::from_millis(50));
        for stream in streams.iter() {
            let references = release_all(stream.client);
            tracing::info!(
                flow = if stream.capture { "capture" } else { "render" },
                references,
                "audio stream closed"
            );
        }
    }
    raw_line(&format!(
        "Mangrove: quit: {encoding} thread(s) still encoding Metal work, {} flight(s) in the air; {} audio stream(s) closed ({capture} capture), {ended} threads ended, {} ms; exiting with 0\n",
        flights.map_or_else(|| "no".to_owned(), |n| n.to_string()),
        streams.len(),
        at.elapsed().as_millis()
    ));
    drop(log);
    // SAFETY: ends this process with exit code 0.
    unsafe { TerminateProcess(GetCurrentProcess(), 0) };
    loop {
        std::thread::sleep(Duration::from_secs(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read};
    use windows::Win32::Foundation::PROPERTYKEY;
    use windows::Win32::Media::Audio::{
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
        IAudioRenderClient, IMMDevice, eConsole,
    };
    use windows::Win32::System::Com::STGM_READ;

    #[test]
    fn mac_paths_go_through_wines_unix_prefix() {
        let wide = |p: &str| String::from_utf16_lossy(&host_path(OsStr::new(p)));
        assert_eq!(wide("/Users/a/q"), "\\\\?\\unix\\Users\\a\\q\0");
        assert_eq!(wide("Z:\\Users\\a\\q"), "Z:\\Users\\a\\q\0");
    }

    /// Under Wine, the file the `\\?\unix\` form names is the Mac file.
    #[test]
    fn a_mac_path_names_the_file() {
        type UnixName = unsafe extern "system" fn(*const u16) -> *mut i8;
        // SAFETY: Wine's export, if there is one.
        let Some(unix_name) = (unsafe {
            GetProcAddress(
                GetModuleHandleW(w!("kernel32.dll")),
                s!("wine_get_unix_file_name"),
            )
        }) else {
            return;
        };
        // SAFETY: as above.
        let unix_name: UnixName = unsafe { std::mem::transmute(unix_name) };
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("quit");
        std::fs::write(&file, b"").unwrap();
        let dos: Vec<u16> = file
            .as_os_str()
            .to_string_lossy()
            .encode_utf16()
            .chain(Some(0))
            .collect();
        // SAFETY: a NUL-terminated name; Wine returns a NUL-terminated
        // string (left to the process heap).
        let mac = unsafe { std::ffi::CStr::from_ptr(unix_name(dos.as_ptr())) }
            .to_string_lossy()
            .into_owned();
        assert!(mac.starts_with('/'), "{mac}");
        assert!(exists(&host_path(OsStr::new(&mac))), "{mac}");
        std::fs::remove_file(&file).unwrap();
        assert!(!exists(&host_path(OsStr::new(&mac))), "{mac}");
    }

    /// `PKEY_Device_FriendlyName`.
    const FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
        fmtid: GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
        pid: 14,
    };

    /// A render endpoint to play silence on: the one whose name holds
    /// `MANGROVE_QUIT_TEST_ENDPOINT`, else the built-in speakers, never the
    /// default output (a headset, say) unless named.
    fn quiet_endpoint(enumerator: &IMMDeviceEnumerator) -> Option<(IMMDevice, String)> {
        let wanted = std::env::var("MANGROVE_QUIT_TEST_ENDPOINT").ok();
        // SAFETY: plain COM queries; the id string is freed by the process.
        unsafe {
            let default = enumerator
                .GetDefaultAudioEndpoint(eRender, eConsole)
                .and_then(|d| d.GetId())
                .ok()
                .and_then(|id| id.to_string().ok());
            let devices = enumerator
                .EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)
                .ok()?;
            for i in 0..devices.GetCount().ok()? {
                let Ok(device) = devices.Item(i) else {
                    continue;
                };
                let id = device.GetId().ok().and_then(|id| id.to_string().ok());
                let name = device
                    .OpenPropertyStore(STGM_READ)
                    .and_then(|store| store.GetValue(&FRIENDLY_NAME))
                    .map(|value| value.to_string())
                    .unwrap_or_default();
                let fits = match &wanted {
                    Some(wanted) => name.contains(wanted.as_str()),
                    None => {
                        id != default
                            && ["Speaker", "Lautsprecher"].iter().any(|n| name.contains(n))
                    }
                };
                if fits {
                    return Some((device, name));
                }
            }
        }
        None
    }

    /// An initialized and started event-driven render client on `device`.
    fn render_client(device: &IMMDevice) -> (IAudioClient, HANDLE) {
        // SAFETY: plain COM calls on live objects; the mix format is
        // MMDevAPI's own allocation, left to the process.
        unsafe {
            let client: IAudioClient = device.Activate(CLSCTX_ALL, None).unwrap();
            let format = client.GetMixFormat().unwrap();
            client
                .Initialize(
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_EVENTCALLBACK,
                    200_000,
                    0,
                    format,
                    None,
                )
                .unwrap();
            let event = windows_sys::Win32::System::Threading::CreateEventW(
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
            );
            client
                .SetEventHandle(windows::Win32::Foundation::HANDLE(event))
                .unwrap();
            (client, event)
        }
    }

    /// A process of its own for `the_quit_file_closes_the_streams_and_ends_the_process`:
    /// arms the quit file, plays silence through a client a thread keeps
    /// feeding (as the title's mixer does), keeps other threads busy, and
    /// waits to be ended.
    #[test]
    #[ignore = "run by the_quit_file_closes_the_streams_and_ends_the_process, in a process of its own"]
    fn quit_child() {
        start();
        // SAFETY: COM on this thread; the clients are MMDevAPI's.
        unsafe {
            let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
            let enumerator: IMMDeviceEnumerator =
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL).unwrap();
            match quiet_endpoint(&enumerator) {
                None => println!("quit child: no quiet endpoint, no stream"),
                Some((device, name)) => {
                    println!("quit child: silence on {name}");
                    let (client, event) = render_client(&device);
                    let feeder = client.as_raw() as usize;
                    let event = event as usize;
                    std::mem::forget(client);
                    std::thread::spawn(move || {
                        let raw = feeder as *mut c_void;
                        let client = IAudioClient::from_raw_borrowed(&raw).unwrap();
                        let render: IAudioRenderClient = client.GetService().unwrap();
                        let size = client.GetBufferSize().unwrap();
                        client.Start().unwrap();
                        loop {
                            WaitForSingleObject(event as HANDLE, 100);
                            let free = size - client.GetCurrentPadding().unwrap_or(size);
                            if free > 0 && render.GetBuffer(free).is_ok() {
                                let _ =
                                    render.ReleaseBuffer(free, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32);
                            }
                        }
                    });
                    println!("quit child: tracked {}", tracked());
                    // A client its owner releases leaves the list.
                    let (other, _) = render_client(&device);
                    println!("quit child: tracked {}", tracked());
                    drop(other);
                    println!("quit child: tracked {}", tracked());
                }
            }
        }
        for _ in 0..4 {
            std::thread::spawn(|| {
                loop {
                    std::hint::black_box(vec![0u8; 4096]);
                }
            });
        }
        std::thread::sleep(Duration::from_millis(500));
        println!("quit child ready");
        std::thread::sleep(Duration::from_secs(30));
        println!("quit child: still running");
        std::process::exit(3);
    }

    /// A process of its own for the quit tests that end a process while it
    /// encodes Metal work (open-bugs H): arms the quit file and keeps a
    /// thread encoding, each compute encoder open for 300 ms as a long
    /// submission's is, inside the encoding gate (`mangrove_metal::encoding`)
    /// or, with `MANGROVE_TEST_UNGATED`, without it. With
    /// `MANGROVE_TEST_END_THREADS` it does not wait for the quit file but
    /// ends its other threads itself, mid-encoder, as the quit does where
    /// audio streams are open (the game's case): the gate settled first
    /// ([`settle_metal`]) unless ungated, then [`end_other_threads`].
    #[test]
    #[ignore = "run by the quit tests that end a process while it encodes, in a process of its own"]
    fn encoding_child() {
        start();
        let gated = std::env::var_os("MANGROVE_TEST_UNGATED").is_none();
        let Some((wm, device)) =
            mangrove_metal::Winemetal::get().and_then(|wm| Some((wm, wm.default_device()?)))
        else {
            println!("encoding child: no Metal");
            std::process::exit(4);
        };
        // SAFETY: a winemetal call on the device.
        let queue = unsafe { (wm.MTLDevice_newCommandQueue)(device, 4) };
        let (open, opened) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            loop {
                let scope = gated.then(|| mangrove_metal::encoding::Encoding::begin(wm));
                // SAFETY: winemetal calls on our queue, its command buffer and
                // encoder; ungated, a pool of our own holds them.
                unsafe {
                    let pool = if gated {
                        0
                    } else {
                        (wm.NSAutoreleasePool_alloc_init)()
                    };
                    let cmdbuf = (wm.MTLCommandQueue_commandBuffer)(queue);
                    let encoder = (wm.MTLCommandBuffer_computeCommandEncoder)(cmdbuf, false);
                    let _ = open.send(());
                    std::thread::sleep(Duration::from_millis(300));
                    (wm.MTLCommandEncoder_endEncoding)(encoder);
                    (wm.MTLCommandBuffer_commit)(cmdbuf);
                    if pool != 0 {
                        (wm.NSObject_release)(pool);
                    }
                }
                drop(scope);
            }
        });
        opened.recv().unwrap();
        println!("encoding child ready (gated {gated})");
        if std::env::var_os("MANGROVE_TEST_END_THREADS").is_some() {
            // Mid-way through an encoder held open.
            std::thread::sleep(Duration::from_millis(100));
            // SAFETY: plain query.
            let me = unsafe { GetCurrentThreadId() };
            let (encoding, _) = if gated { settle_metal() } else { (0, None) };
            let ended = end_other_threads(&[me]);
            // Whether the encoding thread is gone. (Ended with an encoder
            // open, it aborts in its TLS cleanup on Metal's assertion, which
            // goes to the process's unix standard error, not to this one;
            // Wine counts the thread ended either way.)
            use std::os::windows::io::AsRawHandle;
            // SAFETY: the thread's own handle, kept open by `worker`.
            let gone = unsafe { WaitForSingleObject(worker.as_raw_handle() as HANDLE, 3000) }
                == WAIT_OBJECT_0;
            raw_line(&format!(
                "encoding child: {encoding} thread(s) still encoding, {ended} threads ended, the encoding thread gone {gone}; exiting with 0\n"
            ));
            // SAFETY: ends this process.
            unsafe { TerminateProcess(GetCurrentProcess(), 0) };
        }
        std::thread::sleep(Duration::from_secs(30));
        println!("encoding child: still running");
        std::process::exit(3);
    }

    /// Runs [`encoding_child`] (gated or not), asks it to quit while its
    /// thread has an encoder open (by the quit file, or `end_threads`: it ends
    /// its threads itself), and gives back its exit code (`None`: no exit
    /// within 10 s, so it was ended), its output and its errors.
    fn quit_while_encoding(gated: bool, end_threads: bool) -> (Option<i32>, String, String) {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("quit");
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "modules::audio::quit::tests::encoding_child",
                "--ignored",
                "--nocapture",
            ])
            .env(VARIABLE, &file)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if !gated {
            command.env("MANGROVE_TEST_UNGATED", "1");
        }
        if end_threads {
            command.env("MANGROVE_TEST_END_THREADS", "1");
        }
        let mut child = command.spawn().unwrap();
        let (lines, received) = mpsc::channel();
        let stdout = child.stdout.take().unwrap();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let _ = lines.send(line);
            }
        });
        let mut stderr = child.stderr.take().unwrap();
        let errors = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        });
        let mut seen = Vec::new();
        while !seen
            .iter()
            .any(|l: &String| l.contains("encoding child ready") || l.contains("no Metal"))
        {
            match received.recv_timeout(Duration::from_secs(120)) {
                Ok(line) => seen.push(line),
                Err(_) => {
                    let _ = child.kill();
                    panic!("the child never got ready: {seen:?}");
                }
            }
        }
        // Mid-way through an encoder held open.
        std::thread::sleep(Duration::from_millis(100));
        let asked = Instant::now();
        if !end_threads {
            std::fs::write(&file, b"").unwrap();
        }
        let code = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status.code();
            }
            if asked.elapsed() > Duration::from_secs(10) {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        seen.extend(received.try_iter());
        (code, seen.join("\n"), errors.join().unwrap())
    }

    /// The quit file ends a process whose thread is encoding Metal work
    /// cleanly: the encoding under way finishes, the thread waits at the
    /// gate, and the process exits with 0 and no Metal assertion
    /// ("Command encoder released without endEncoding", open-bugs H).
    #[test]
    fn the_quit_waits_for_metal_encoding_and_exits_cleanly() {
        let (code, out, errors) = quit_while_encoding(true, false);
        println!("{out}\n{errors}");
        if out.contains("no Metal") {
            return;
        }
        assert_eq!(code, Some(0), "{out}\n{errors}");
        assert!(
            errors.contains("Mangrove: quit: 0 thread(s) still encoding Metal work"),
            "{errors}"
        );
    }

    /// Ending the other threads, as the quit does where audio streams are
    /// open (the game's case: `TerminateThread`, which Wine carries out
    /// through `pthread_exit` and the thread's TLS cleanup), with one of them
    /// mid-encoder: the gate settled first, the encoder under way is ended,
    /// the thread waits at the gate, and the process exits with 0 and no
    /// Metal assertion.
    #[test]
    fn threads_ended_after_the_gate_settles_leave_no_open_encoder() {
        let (code, out, errors) = quit_while_encoding(true, true);
        println!("{out}\n{errors}");
        if out.contains("no Metal") {
            return;
        }
        assert_eq!(code, Some(0), "{out}\n{errors}");
        assert!(
            errors.contains("encoding child: 0 thread(s) still encoding"),
            "{errors}"
        );
        assert!(errors.contains("the encoding thread gone true"), "{errors}");
    }

    /// The same without the gate reproduces open-bugs H, for the eye: the
    /// thread is ended with an encoder open, and Metal asserts on the dying
    /// thread ("-[_MTLCommandEncoder dealloc]:134: failed assertion `Command
    /// encoder released without endEncoding'", then `abort()` there). The
    /// assertion goes to the process's unix standard error, which Wine does
    /// not hand to the pipe this test reads: look for it in the test run's
    /// output (`tools/macos/test-wine.sh`), and for its absence in the runs
    /// of the two tests above. Here the child's own `TerminateProcess` still
    /// ends the process; in the game the aborting thread spun in Wine's
    /// signal handler and the process hung. Run by name.
    #[test]
    #[ignore = "shows open-bugs H's assertion in the run's output: run by name"]
    fn an_encoder_open_at_quit_without_the_gate_asserts() {
        let (code, out, errors) = quit_while_encoding(false, true);
        println!("{out}\n{errors}\nexit {code:?}");
        println!("Metal's assertion, if any, is above in the run's output (unix standard error)");
    }

    /// The quit file ends a process playing audio with exit code 0 within
    /// a second or so, its stream closed; a stale one does not end it at start.
    #[test]
    fn the_quit_file_closes_the_streams_and_ends_the_process() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("quit");
        std::fs::write(&file, b"").unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "modules::audio::quit::tests::quit_child",
                "--ignored",
                "--nocapture",
            ])
            .env(VARIABLE, &file)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        let (lines, received) = mpsc::channel();
        let stdout = child.stdout.take().unwrap();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                let _ = lines.send(line);
            }
        });
        let mut stderr = child.stderr.take().unwrap();
        let errors = std::thread::spawn(move || {
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        });
        let mut seen = Vec::new();
        while !seen.iter().any(|l: &String| l.contains("quit child ready")) {
            match received.recv_timeout(Duration::from_secs(120)) {
                Ok(line) => seen.push(line),
                Err(_) => {
                    let _ = child.kill();
                    panic!("the child never got ready: {seen:?}");
                }
            }
        }
        assert!(!file.exists(), "a stale quit file is removed at start");
        let asked = Instant::now();
        std::fs::write(&file, b"").unwrap();
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if asked.elapsed() > Duration::from_secs(10) {
                let _ = child.kill();
                panic!("no exit 10 s after the quit file: {seen:?}");
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let took = asked.elapsed();
        seen.extend(received.try_iter());
        let errors = errors.join().unwrap();
        println!(
            "{}\n{errors}\nended {took:?} after the quit file",
            seen.join("\n")
        );
        assert_eq!(status.code(), Some(0), "{errors}");
        assert!(!file.exists(), "the quit file is removed");
        let streams = if seen.iter().any(|l| l.contains("no quiet endpoint")) {
            0
        } else {
            let tracked: Vec<&str> = seen
                .iter()
                .filter_map(|l| l.strip_prefix("quit child: tracked "))
                .collect();
            assert_eq!(tracked, ["1", "2", "1"], "{seen:?}");
            1
        };
        assert!(
            errors.contains(&format!("{streams} audio stream(s) closed (0 capture)")),
            "{errors}"
        );
        assert!(took < Duration::from_secs(3), "{took:?}");
    }
}
