//! `dxgi.dll` for Mangrove's D3D12 on Metal (#221, `docs/backend.md`):
//! `MANGROVE_HOST=metal` loads it, with `crates/mangrove-d3d12`'s `d3d12.dll`,
//! in place of D3DMetal's.
//!
//! Mangrove makes its swap chains with `IDXGIFactory2::CreateSwapChainForHwnd`
//! on its D3D12 queue. A swap chain's buffers are textures of that D3D12 and
//! its presents run on that D3D12's Metal queue, so the factory, the adapter
//! and the swap chains live in `d3d12.dll` (`mangrove_d3d12::dxgi`), and this
//! DLL only forwards DXGI's factory exports there. A `d3d12.dll` that is not
//! ours (D3DMetal's) has nothing to forward to: the factory is then refused.

#![cfg(windows)]

use std::ffi::c_void;
use std::sync::OnceLock;

use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
use windows_sys::core::{GUID, HRESULT};

/// `DXGI_ERROR_UNSUPPORTED`.
const UNSUPPORTED: HRESULT = 0x887A_0004_u32 as HRESULT;
/// `E_NOINTERFACE`.
const NO_INTERFACE: HRESULT = 0x8000_4002_u32 as HRESULT;
const S_OK: HRESULT = 0;

type Create = unsafe extern "system" fn(u32, *const GUID, *mut *mut c_void) -> HRESULT;

/// `MangroveCreateDXGIFactory2` of the `d3d12.dll` this process loads.
fn create() -> Option<Create> {
    static CREATE: OnceLock<Option<Create>> = OnceLock::new();
    *CREATE.get_or_init(|| {
        // SAFETY: a NUL-terminated name; the module stays loaded for the
        // process (it is never freed).
        let module = unsafe { LoadLibraryA(c"d3d12.dll".as_ptr().cast()) };
        // SAFETY: a module we loaded and a NUL-terminated name.
        let f = (!module.is_null())
            .then(|| unsafe {
                GetProcAddress(module, c"MangroveCreateDXGIFactory2".as_ptr().cast())
            })
            .flatten();
        if f.is_none() {
            eprintln!(
                "mangrove-dxgi: d3d12.dll is not Mangrove's (mangrove-d3d12): no DXGI factory"
            );
        }
        // SAFETY: that export has `Create`'s signature (mangrove_d3d12::dxgi).
        f.map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, Create>(f) })
    })
}

/// # Safety
/// As `CreateDXGIFactory2`: `riid` is a valid IID and `out` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn CreateDXGIFactory2(
    flags: u32,
    riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    match create() {
        // SAFETY: by the caller.
        Some(f) => unsafe { f(flags, riid, out) },
        None => UNSUPPORTED,
    }
}

/// # Safety
/// As [`CreateDXGIFactory2`].
#[unsafe(no_mangle)]
pub unsafe extern "system" fn CreateDXGIFactory1(
    riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: by the caller.
    unsafe { CreateDXGIFactory2(0, riid, out) }
}

/// # Safety
/// As [`CreateDXGIFactory2`].
#[unsafe(no_mangle)]
pub unsafe extern "system" fn CreateDXGIFactory(
    riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    // SAFETY: by the caller.
    unsafe { CreateDXGIFactory2(0, riid, out) }
}

/// No DXGI debug layer.
///
/// # Safety
/// `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn DXGIGetDebugInterface1(
    _flags: u32,
    _riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: by the caller.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    NO_INTERFACE
}

/// Adapters are never removed here.
#[unsafe(no_mangle)]
pub extern "system" fn DXGIDeclareAdapterRemovalSupport() -> HRESULT {
    S_OK
}
