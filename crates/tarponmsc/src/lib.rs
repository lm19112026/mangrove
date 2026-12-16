//! The Windows side of `tarponmsc` (#221, `docs/backend.md`): a Wine
//! builtin DLL (`tarponmsc.dll`) whose exports reach Apple's Metal
//! Shader Converter (and the Metal calls winemetal lacks) on the Mac side (`crates/tarponmsc-unix`, Wine's
//! `tarponmsc.so`) through a Wine unix call. `tarpon-metal` loads it at run
//! time, as it does `winemetal`.
//!
//! The unix call: this module's handle comes from `NtQueryVirtualMemory`
//! with Wine's `MemoryWineUnixFuncs` class (which answers only for builtin
//! modules, so `tools/macos/build-tarponmsc.sh` marks the DLL with
//! `winebuild --builtin`), and calls go through ntdll's
//! `__wine_unix_call_dispatcher`, as Wine's own `WINE_UNIX_CALL` does.

#![cfg(windows)]

use std::ffi::c_void;
use std::sync::OnceLock;

/// Wine's `MemoryWineUnixFuncs` (`MEMORY_INFORMATION_CLASS`).
const MEMORY_WINE_UNIX_FUNCS: u32 = 1000;
/// `STATUS_DLL_NOT_FOUND`: no unix library behind this DLL.
const NOT_CONNECTED: i32 = 0xC000_0135_u32 as i32;

type Dispatcher = unsafe extern "system" fn(u64, u32, *mut c_void) -> i32;

/// The unix library's handle and Wine's dispatcher, or `None` outside Wine
/// or without `tarponmsc.so`.
fn unix() -> Option<(u64, Dispatcher)> {
    static UNIX: OnceLock<Option<(u64, Dispatcher)>> = OnceLock::new();
    *UNIX.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            GetModuleHandleA, GetModuleHandleExA, GetProcAddress,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        type Query = unsafe extern "system" fn(
            *mut c_void,
            *const c_void,
            u32,
            *mut c_void,
            usize,
            *mut usize,
        ) -> i32;
        // SAFETY: Win32 calls with NUL-terminated names and out-pointers that
        // outlive them; the two ntdll symbols have the types given (Wine's
        // `NtQueryVirtualMemory` and its `__wine_unix_call_dispatcher`
        // variable, a pointer to the dispatcher).
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            let query = GetProcAddress(ntdll, c"NtQueryVirtualMemory".as_ptr().cast())?;
            let dispatcher = GetProcAddress(ntdll, c"__wine_unix_call_dispatcher".as_ptr().cast())?;
            let mut module = std::ptr::null_mut();
            let flags = GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
            if GetModuleHandleExA(flags, (unix as *const ()).cast(), &mut module) == 0 {
                eprintln!("tarponmsc: no module handle for the DLL itself (GetModuleHandleExA failed)");
                return None;
            }
            let query: Query =
                std::mem::transmute::<unsafe extern "system" fn() -> isize, Query>(query);
            let mut handle = 0u64;
            let status = query(
                GetCurrentProcess(),
                module as *const c_void,
                MEMORY_WINE_UNIX_FUNCS,
                (&raw mut handle).cast(),
                size_of::<u64>(),
                std::ptr::null_mut(),
            );
            if status != 0 || handle == 0 {
                eprintln!("tarponmsc: no unix library behind this DLL (NtQueryVirtualMemory status {status:#x}, handle {handle:#x}): tarponmsc.so is missing from this Wine's lib/wine/x86_64-unix, does not load, or the DLL was not made a builtin with winebuild --builtin");
                return None;
            }
            let slot = dispatcher as *const Dispatcher;
            Some((handle, slot.read()))
        }
    })
}

fn call(code: u32, params: *mut c_void) -> i32 {
    match unix() {
        // SAFETY: Wine's dispatcher with our handle; `params` is the caller's.
        Some((handle, dispatch)) => unsafe { dispatch(handle, code, params) },
        None => NOT_CONNECTED,
    }
}

/// Converts one DXIL container: `params` is a `ConvertParams`
/// (`crates/tarponmsc-unix`). 0 on success.
///
/// # Safety
/// `params` points to a `ConvertParams` whose inputs are valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_convert(params: *mut c_void) -> i32 {
    call(0, params)
}

/// Frees what [`tarpon_msc_convert`] handed out in `params`.
///
/// # Safety
/// `params` is the one a successful conversion filled.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_release(params: *mut c_void) -> i32 {
    call(1, params)
}

/// Makes a Metal render pipeline: `params` is a `PipelineParams`
/// (`crates/tarponmsc-unix`), whose `pso` is the new pipeline state on
/// success (0 returned).
///
/// # Safety
/// `params` points to a `PipelineParams` whose Metal objects are live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_pipeline(params: *mut c_void) -> i32 {
    call(2, params)
}

/// Applies a batch of changes to a queue's residency set: `params` is a
/// `ResidencyParams` (`crates/tarponmsc-unix`). 0 on success.
///
/// # Safety
/// `params` points to a `ResidencyParams` whose Metal objects and arrays
/// are live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_residency(params: *mut c_void) -> i32 {
    call(3, params)
}

/// Command buffers that record encoder status, labels, debug groups and
/// reports of failed command buffers: `params` is a `DebugParams`
/// (`crates/tarponmsc-unix`). 0 on success.
///
/// # Safety
/// `params` points to a `DebugParams` whose objects and strings are live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_debug(params: *mut c_void) -> i32 {
    call(4, params)
}

/// Converts one stage of a pipeline with a geometry shader: `params` is a
/// `ConvertExParams` (`crates/tarponmsc-unix`). 0 on success.
///
/// # Safety
/// `params` points to a `ConvertExParams` whose inputs are valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_convert_ex(params: *mut c_void) -> i32 {
    call(5, params)
}

/// Frees what [`tarpon_msc_convert_ex`] handed out in `params`.
///
/// # Safety
/// `params` is the one a successful conversion filled.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_release_ex(params: *mut c_void) -> i32 {
    call(6, params)
}

/// The size and alignment Metal gives a resource in a heap: `params` is a
/// `SizeParams` (`crates/tarponmsc-unix`). 0 on success.
///
/// # Safety
/// `params` points to a `SizeParams` whose device is live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_size_and_align(params: *mut c_void) -> i32 {
    call(7, params)
}

/// A Metal library compiled from its source: `params` is a `SourceParams`
/// (`crates/tarponmsc-unix`), whose `library` is the new library on
/// success (0 returned).
///
/// # Safety
/// `params` points to a `SourceParams` whose device is live and whose
/// source is NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_library_from_source(params: *mut c_void) -> i32 {
    call(8, params)
}

/// The pipeline archive (`TARPON_D3D12_PIPELINE_ARCHIVE`), unix call 9:
/// `params` is an `ArchiveParams` (`crates/tarponmsc-unix`'s `archive`).
/// 0 on success.
///
/// # Safety
/// `params` points to an `ArchiveParams` whose device and folder are live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_archive(params: *mut c_void) -> i32 {
    call(9, params)
}

/// Makes a pipeline with the archive, unix call 10: `params` is an
/// `ArchivedParams` (`crates/tarponmsc-unix`'s `archive`). 0 on success.
///
/// # Safety
/// `params` points to an `ArchivedParams` whose Metal objects are live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_archived_pipeline(params: *mut c_void) -> i32 {
    call(10, params)
}

/// Metal 4 placement heaps, placement sparse buffers and their mappings,
/// unix call 11: `params` is a `TilesParams` (`crates/tarponmsc-unix`'s
/// `tiles`), whose `op` says what to do. 0 on success.
///
/// # Safety
/// `params` points to a `TilesParams` whose Metal objects and arrays are
/// live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_tiles(params: *mut c_void) -> i32 {
    call(11, params)
}

/// Metal 4 command encoding for the title's compute and copy work (D6),
/// unix call 12: `params` is an `Mtl4Params` (`crates/tarponmsc-unix`'s
/// `mtl4`), whose `op` says what to do. 0 on success.
///
/// # Safety
/// `params` points to an `Mtl4Params` whose Metal objects and command chain
/// are live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_mtl4(params: *mut c_void) -> i32 {
    call(12, params)
}

/// Indirect command buffers for `ExecuteIndirect`'s dispatches (D8), unix
/// call 13: `params` is an `IcbParams` (`crates/tarponmsc-unix`'s `icb`),
/// whose `op` says what to do. 0 on success.
///
/// # Safety
/// `params` points to an `IcbParams` whose Metal objects are live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_icb(params: *mut c_void) -> i32 {
    call(13, params)
}

/// Mirrors one env entry into the C environ the unix library reads, unix
/// call 14: `params` is a `SetEnvParams` (`crates/tarponmsc-unix`'s
/// `archive`). 0 on success.
///
/// # Safety
/// `params` points to a `SetEnvParams` whose strings are live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_set_env(params: *mut c_void) -> i32 {
    call(14, params)
}

/// Per-thread CPU times for the thread census, unix call 15: `params` is a
/// `ThreadCpuParams` (`crates/tarponmsc-unix`'s `thread_cpu`). 0 on
/// success.
///
/// # Safety
/// `params` points to a `ThreadCpuParams` whose thread array is live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_thread_cpu(params: *mut c_void) -> i32 {
    call(15, params)
}

/// The native HUD, unix call 16: `params` is a `HudParams`
/// (`crates/tarponmsc-unix`'s `hud`), whose `op` says what to do (attach
/// the panel over a Metal view's window, update its figures, take it down).
/// 0 on success.
///
/// # Safety
/// `params` points to a `HudParams` whose stats pointer, if any, is live.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_hud(params: *mut c_void) -> i32 {
    call(16, params)
}

/// Ray tracing on Metal's acceleration structures, unix call 17: `params`
/// is an `RtParams` (`crates/tarponmsc-unix`'s `rt_call`), whose `op` says
/// what to do (make the state, build a structure from geometry read through
/// title addresses, release one, report). 0 on success.
///
/// # Safety
/// `params` points to an `RtParams` whose arrays are live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_rt(params: *mut c_void) -> i32 {
    call(17, params)
}

/// Textures made without GPU-optimized contents, unix call 18: `params` is
/// a `PlainTextureParams` (`crates/tarponmsc-unix`'s `plain`). 0 on success.
///
/// # Safety
/// `params` points to a `PlainTextureParams` live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_plain_texture(params: *mut c_void) -> i32 {
    call(18, params)
}

/// The protect probe (`TARPON_PROTECT_PROBE=2`), unix call 19: `params` is
/// a `ProbeParams` (`crates/tarponmsc-unix`'s `protprobe`), whose `op` says
/// what to do (register the calling thread, bracket a call, read the CPU
/// time, give the shared counters). 0 on success.
///
/// # Safety
/// `params` points to a `ProbeParams` live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn tarpon_msc_protprobe(params: *mut c_void) -> i32 {
    call(19, params)
}

/// The protocol word (`tarpon_metal::MSC_PROTOCOL`): 1 up to unix call 16
/// (the HUD), 2 with call 17 (ray tracing), 3 with call 18 (plain
/// textures), 4 with call 19 (the protect probe). Callers log it against
/// their own.
#[unsafe(no_mangle)]
pub extern "system" fn tarpon_msc_protocol() -> u32 {
    4
}
