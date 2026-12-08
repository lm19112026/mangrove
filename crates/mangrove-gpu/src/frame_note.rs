//! Tells our D3D12's per-frame line how long a frame waited for something
//! only this crate (or the host's DirectStorage) sees, so the line can name
//! the cause of a long frame (`MangroveFrameNote`, `MANGROVE_FRAME_STATS`).
//! Where the host D3D12 is not ours the call finds no export and does
//! nothing. One export lookup per process, one relaxed add in the callee.

use std::sync::OnceLock;
use std::time::Duration;

/// What the wait was for (the callee's `kind`).
#[derive(Clone, Copy)]
pub enum Kind {
    /// A DirectStorage read the title polls for.
    Streaming = 1,
    /// A flight in the air landing before the next could be prepared.
    Landing = 2,
    Other = 3,
}

type Note = unsafe extern "system" fn(u32, u64);

fn call() -> Option<Note> {
    static CALL: OnceLock<Option<Note>> = OnceLock::new();
    *CALL.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain module queries with NUL-terminated names; the export
        // has the signature `Note` names.
        unsafe {
            let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
            if module.is_null() {
                return None;
            }
            let call = GetProcAddress(module, c"MangroveFrameNote".as_ptr().cast())?;
            Some(std::mem::transmute::<
                unsafe extern "system" fn() -> isize,
                Note,
            >(call))
        }
    })
}

/// The frame waited `waited` for `kind` (waits under 50 µs are not noted).
pub fn note(kind: Kind, waited: Duration) {
    let micros = waited.as_micros() as u64;
    if micros < 50 {
        return;
    }
    if let Some(call) = call() {
        // SAFETY: our D3D12's export, a relaxed counter add.
        unsafe { call(kind as u32, micros) };
    }
}
