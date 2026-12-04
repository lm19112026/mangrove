//! Host work on Metal in the command lists of Mangrove's own `d3d12.dll`
//! (`crates/mangrove-d3d12`, `MANGROVE_HOST=metal`): the two private exports
//! through which a host library that needs Metal itself (MetalFX, for the
//! title's FidelityFX upscaler) reaches that D3D12's objects, as
//! `mangrove_gpu::external` hands out D3D12's.
//!
//! - [`TEXTURE`]: the Metal texture behind one of its `ID3D12Resource`s.
//! - [`RECORD`]: work recorded into one of its command lists, run where it
//!   was recorded when a queue executes the list: on a Metal command buffer
//!   of its own, with no encoder open, between the submission's (committed
//!   after, without waiting). The callback encodes and does not commit.
//!   The submission's encoders are ordered by one `MTLFence`, waited for at
//!   each encoder's start and updated at its end (resources reached through
//!   argument buffers are not tracked by Metal); the callback is given it
//!   and must do the same with every encoder it opens (a MetalFX scaler
//!   does both with the fence it is given), or what it reads may not be
//!   written yet and what comes after may read what it has not written.
//!   The DLL keeps the command buffer's GPU time under the work's label.
//!
//! - [`PRESENT_PACE`]: a swap chain's drawables shown no sooner than a given
//!   time after each other (frame generation's pacing).
//!
//! They return an `HRESULT`: `E_NOINTERFACE` for an object of another
//! D3D12, `E_INVALIDARG` for a buffer.

use std::ffi::{CStr, c_void};

use crate::Handle;

/// `HRESULT MangroveMetalTexture(ID3D12Resource *, MangroveMetalTexture *)`.
pub const TEXTURE: &CStr = c"MangroveMetalTexture";
/// `HRESULT MangroveMetalRecord(ID3D12GraphicsCommandList *, const MangroveMetalWork *)`.
pub const RECORD: &CStr = c"MangroveMetalRecord";

/// `HRESULT MangrovePresentPace(IDXGISwapChain *, double seconds)`: from the
/// next present on, each drawable is shown synced to the display and no
/// sooner than `seconds` after the one before it; 0 turns that off.
pub const PRESENT_PACE: &CStr = c"MangrovePresentPace";

/// A resource's Metal texture, valid while the resource lives (not
/// retained for the caller), on `device`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Texture {
    pub device: Handle,
    pub texture: Handle,
    /// `WMTPixelFormat` (`MTLPixelFormat`'s values).
    pub pixel_format: u32,
    pub width: u32,
    pub height: u32,
    /// `WMTTextureUsage` bits ([`crate::texture_usage`]).
    pub usage: u32,
}

/// Work for [`RECORD`]. The list owns it from the call on: it calls `run`
/// each time a queue executes the list (`ctx`, the Metal command buffer,
/// the fence that orders the submission's encoders, 0 where there is none
/// and each piece of work is waited for), and `release` once, when the list
/// is reset or released (or at once if the call fails). `label` (UTF-8,
/// NUL-terminated, or null) names the work in the DLL's log of its GPU
/// time; it is copied during the call.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Work {
    pub run: unsafe extern "system" fn(ctx: *mut c_void, command_buffer: Handle, fence: Handle),
    pub release: unsafe extern "system" fn(ctx: *mut c_void),
    pub ctx: *mut c_void,
    pub label: *const std::ffi::c_char,
}

pub type TextureFn = unsafe extern "system" fn(resource: *mut c_void, out: *mut Texture) -> i32;
pub type RecordFn = unsafe extern "system" fn(list: *mut c_void, work: *const Work) -> i32;
pub type PresentPaceFn = unsafe extern "system" fn(swapchain: *mut c_void, seconds: f64) -> i32;

const _: () = {
    assert!(size_of::<Texture>() == 32);
    assert!(size_of::<Work>() == 32);
};
