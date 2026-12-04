//! The Windows side of `mangrovefx` (#221): a Wine builtin DLL
//! (`mangrovefx.dll`) whose one export reaches MetalFX's frame interpolator
//! on the Mac side (`crates/mangrovefx-unix`, `mangrovefx.so`) through a Wine
//! unix call; `mangrove_metal::interpolator` has the calls and their
//! parameters. It is not installed into Wine:
//! `tools/macos/build-mangrovefx.sh` lays the pair out in a folder of its own
//! (`x86_64-windows/mangrovefx.dll`, marked builtin, and
//! `x86_64-unix/mangrovefx.so`) that `WINEDLLPATH` names, so Wine loads the
//! DLL as a builtin and its unix library from beside it.
//!
//! The unix call, as `mangrovemsc` makes its own: this module's handle comes
//! from `NtQueryVirtualMemory` with Wine's `MemoryWineUnixFuncs` class
//! (which answers only for builtin modules), and calls go through ntdll's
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
/// or without `mangrovefx.so`.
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
                return None;
            }
            let slot = dispatcher as *const Dispatcher;
            Some((handle, slot.read()))
        }
    })
}

/// Makes call `code` (`mangrove_metal::interpolator::code`) with `params`,
/// its parameter type; Wine's `NTSTATUS`, `STATUS_DLL_NOT_FOUND` without the
/// unix library.
///
/// # Safety
/// `params` points to the parameters of `code`, valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn mangrove_fx_call(code: u32, params: *mut c_void) -> i32 {
    match unix() {
        // SAFETY: Wine's dispatcher with our handle; `params` is the caller's.
        Some((handle, dispatch)) => unsafe { dispatch(handle, code, params) },
        None => NOT_CONNECTED,
    }
}
