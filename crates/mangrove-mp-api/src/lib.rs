//! The C-ABI table Mangrove hands to mm_client.dll. Versioned; append
//! fields only.
//!
//! This crate is the canonical copy and lives in the Mangrove workspace. The
//! multiplayer repository keeps a byte-identical copy of `src/lib.rs`; run
//! `tools/check-mp-api-sync.sh` after changing either.
//! Version 2 (T19) appends `detour`: patch the game's code at an RVA so
//! every call runs a hook first and then the original bytes (copied into
//! a trampoline within +/-2 GiB, jump back).

pub const API_VERSION: u32 = 2;

/// One gamepad slot, as the title sees it.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct MpPad {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

/// One call of a detoured function (T19 step 2). The detour thunk captures
/// the x64 fastcall argument registers into [`NativeCall::args`]; a hook
/// reads them, stores what it needs and returns the value the original
/// function would have returned (the thunk discards it and runs the
/// original anyway).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeCall {
    /// The detoured function's address (image base + the detour's rva).
    pub site: u64,
    /// rcx, rdx, r8 and r9 at the call, in that order.
    pub args: [u64; 4],
}

/// A hook over one detoured function. `call` points at a [`NativeCall`]
/// the thunk owns for the duration of the call.
pub type MmHookFn = unsafe extern "C" fn(call: *const NativeCall) -> u64;

/// Patches the title's code at `image_base + rva` (T19 step 2):
///
/// - the bytes at the site must equal `expected[0..expected_len]`
///   (a mismatch means the wrong build; the detour fails);
/// - the first `len` bytes are copied into a trampoline page within
///   +/-2 GiB (so a rel32 jump reaches), followed by a jump back to
///   `site + len`; `len` must end on an instruction boundary (the caller
///   gets it from `iced-x86` in `find-natives`);
/// - the site is rewritten to jump to a thunk that calls `hook` with the
///   captured registers and then runs the trampoline.
///
/// Returns the trampoline's address, or 0 on failure (no memory near the
/// image, byte mismatch, or `len` too small for a rel32 jump). Rip-relative
/// instructions inside the copied bytes are NOT relocated; `find-natives`
/// reports how many the first `len` bytes contain so the caller can avoid
/// them or accept the skew.
pub type MmDetourFn =
    unsafe extern "C" fn(rva: u32, expected: *const u8, expected_len: usize, hook: MmHookFn) -> u64;

/// The context one RAGE native receives (T19 step 3): the native reads
/// `argc` 8-byte arguments from `args` and writes its result to `*ret`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NativeCtx {
    /// Where the native writes its result.
    pub ret: *mut u64,
    /// How many entries of `args` are valid.
    pub argc: u32,
    /// The argument block: `argc` 8-byte values.
    pub args: *const u64,
}

/// The table Mangrove builds once and hands to `mm_init`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MangroveMpApi {
    pub version: u32,
    /// `size_of::<MangroveMpApi>()` as Mangrove built it.
    pub size: u32,
    pub image_base: extern "C" fn() -> u64,
    /// Copies `len` bytes at `addr` into `out`; false if any byte is not
    /// readable.
    pub read: extern "C" fn(addr: u64, out: *mut u8, len: usize) -> bool,
    /// Writes; false if any byte is not writable. Only title data, never
    /// code.
    pub write: extern "C" fn(addr: u64, data: *const u8, len: usize) -> bool,
    pub world_frame: extern "C" fn() -> u64,
    /// Pad slot 0 seen by the title on the next poll; `active == false`
    /// gives the real pad back.
    pub set_pad: extern "C" fn(pad: *const MpPad, active: bool),
    /// Up to 8 lines of UTF-8 (the HUD shows eight sources), `\n`-separated, drawn at the top left of
    /// the shown image.
    pub overlay_text: extern "C" fn(text: *const u8, len: usize),
    pub log: extern "C" fn(text: *const u8, len: usize),
    /// v2 (T19): the code patcher. A v1 table has no such field; clients
    /// check `version >= 2` (and `size`) before calling it.
    pub detour: MmDetourFn,
}

/// Exported by mm_client.dll.
pub type MmInitFn =
    unsafe extern "C" fn(api: *const MangroveMpApi, args: *const u8, args_len: usize) -> i32; // 0 = ok
pub type MmTickFn = unsafe extern "C" fn(world_frame: u64);
pub type MmShutdownFn = unsafe extern "C" fn();
/// Optional export: copies the last error text (UTF-8, at most `cap` bytes)
/// into `buf` and returns its full length; 0 when there is none. The host
/// calls it when `mm_init` fails. Older DLLs lack it; the host must cope.
pub type MmLastErrorFn = unsafe extern "C" fn(buf: *mut u8, cap: usize) -> usize;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// The recorded table size on a 64-bit target; a changed layout fails
    /// `size_is_stable` until this constant is updated on purpose. v2
    /// (T19) appends `detour` at offset 64: 64 -> 72 bytes.
    const API_SIZE: usize = 72;

    #[test]
    fn size_is_stable() {
        assert_eq!(std::mem::size_of::<MangroveMpApi>(), API_SIZE);
        assert_eq!(std::mem::size_of::<MpPad>(), 28);
        assert_eq!(std::mem::size_of::<NativeCall>(), 40);
        assert_eq!(std::mem::size_of::<NativeCtx>(), 24);
        // The C side reads fields by offset; the order is part of the ABI.
        assert_eq!(std::mem::offset_of!(MangroveMpApi, version), 0);
        assert_eq!(std::mem::offset_of!(MangroveMpApi, size), 4);
        assert_eq!(std::mem::offset_of!(MangroveMpApi, image_base), 8);
        assert_eq!(std::mem::offset_of!(MangroveMpApi, read), 16);
        assert_eq!(std::mem::offset_of!(MangroveMpApi, write), 24);
        assert_eq!(std::mem::offset_of!(MangroveMpApi, world_frame), 32);
        assert_eq!(std::mem::offset_of!(MangroveMpApi, set_pad), 40);
        assert_eq!(std::mem::offset_of!(MangroveMpApi, overlay_text), 48);
        assert_eq!(std::mem::offset_of!(MangroveMpApi, log), 56);
        assert_eq!(std::mem::offset_of!(MangroveMpApi, detour), 64);
    }

    /// `NativeCtx` is the RAGE-native context (T19 step 3): the plan pins
    /// `ret` first, then `argc`, then the argument pointer; the argument
    /// block itself lives outside (32 slots of 8 bytes).
    #[test]
    fn native_ctx_layout() {
        assert_eq!(std::mem::offset_of!(NativeCtx, ret), 0);
        assert_eq!(std::mem::offset_of!(NativeCtx, argc), 8);
        assert_eq!(std::mem::offset_of!(NativeCtx, args), 16);
        assert_eq!(std::mem::offset_of!(NativeCall, site), 0);
        assert_eq!(std::mem::offset_of!(NativeCall, args), 8);
    }
}
