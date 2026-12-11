//! What a title patch of kind `sleep-to-event` calls in place of `Sleep(n)`
//! (`MANGROVE_TITLE_PATCHES`, `mangrove-loader`'s `title_patches`): the title
//! polls a condition between sleeps; this returns as soon as one of our
//! fences reached a new value, or when the time is up. The title tests its
//! condition again after it, as after any `Sleep`.

use std::ffi::c_void;
use std::sync::OnceLock;

/// Whether `MANGROVE_TITLE_PATCHES` is set: our fences then tell this module
/// when they move.
pub fn wanted() -> bool {
    std::env::var("MANGROVE_TITLE_PATCHES").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
}

/// The epoch word of our D3D12 DLL (`MangroveFenceEpoch`), once it is loaded
/// with the switch on; `None` before and where the title uses another D3D12.
fn d3d12_epoch() -> Option<*const u32> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    static WORD: OnceLock<usize> = OnceLock::new();
    if let Some(&w) = WORD.get() {
        return (w != 0).then_some(w as *const u32);
    }
    let name: Vec<u16> = "d3d12.dll\0".encode_utf16().collect();
    // SAFETY: a lookup in a loaded module; the export's signature is ours.
    let word = unsafe {
        let module = GetModuleHandleW(name.as_ptr());
        if module.is_null() {
            return None;
        }
        match GetProcAddress(module, c"MangroveFenceEpoch".as_ptr().cast()) {
            Some(f) => std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                extern "system" fn() -> *const u32,
            >(f)(),
            None => std::ptr::null(),
        }
    };
    // Cached once the DLL is there, found or not.
    let _ = WORD.set(word as usize);
    (!word.is_null()).then_some(word)
}

/// `Sleep(ms)` that a fence reaching a value ends early.
pub extern "system" fn poll_sleep(ms: u32) {
    mangrove_loader::amd::sleep_until_fence_moves(d3d12_epoch(), ms);
}

/// The function's address, for the patches.
pub fn address() -> usize {
    poll_sleep as extern "system" fn(u32) as *const c_void as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    #[test]
    fn a_poll_without_a_fence_move_sleeps_its_time() {
        let t = Instant::now();
        poll_sleep(20);
        assert!(
            t.elapsed() >= Duration::from_millis(15),
            "{:?}",
            t.elapsed()
        );
    }

    #[test]
    fn a_fence_move_ends_a_poll_early() {
        mangrove_gpu::fence::on_moved(mangrove_loader::amd::fence_moved);
        let started = Instant::now();
        let waker = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(30));
            mangrove_loader::amd::fence_moved();
        });
        poll_sleep(5000);
        waker.join().unwrap();
        assert!(
            started.elapsed() < Duration::from_millis(2000),
            "{:?}",
            started.elapsed()
        );
    }
}
