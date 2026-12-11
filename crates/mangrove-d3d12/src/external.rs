//! Our private exports for host work on Metal (`mangrove_metal::external`):
//! the Metal texture of one of our resources, and Metal work recorded into
//! one of our command lists. Mangrove's MetalFX upscaler (`mangrove-hle`'s
//! `fidelityfx::metalfx`) is their user.

use std::sync::Arc;

use super::*;
use mangrove_metal::external::{Texture, Work};

/// Work a list runs on a command buffer of the queue's, released with the
/// list's commands; and its label, for the log of its GPU time.
pub(crate) struct Recorded(Work, Option<Arc<str>>);

// SAFETY: the recorder's promise (`mangrove_metal::external`): its context
// may be run and released from the thread that executes the list.
unsafe impl Send for Recorded {}
// SAFETY: as above; `run` is only called by the executing queue.
unsafe impl Sync for Recorded {}

impl Drop for Recorded {
    fn drop(&mut self) {
        // SAFETY: the recorder's release, once, for its context.
        unsafe { (self.0.release)(self.0.ctx) };
    }
}

/// Runs `work` where its list has it in `batch`: in a command buffer of
/// its own between the batch's, its encoders behind the batch's fence.
pub(crate) fn run(batch: &mut submit::Batch, work: &Recorded) {
    // SAFETY: the recorder's contract: it encodes into the command buffer
    // without committing it, every encoder behind the fence.
    batch.metal(work.1.as_ref(), |cmdbuf, fence| unsafe {
        (work.0.run)(work.0.ctx, cmdbuf, fence)
    });
}

/// `MangroveMetalTexture`: the Metal texture behind `resource`, one of our
/// textures.
///
/// # Safety
/// `resource` is null or a live `ID3D12Resource`; `out` is null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MangroveMetalTexture(
    resource: *mut c_void,
    out: *mut Texture,
) -> HRESULT {
    if resource.is_null() || out.is_null() {
        return E_POINTER;
    }
    let Some(gpu) = gpu() else {
        return E_FAIL;
    };
    // SAFETY: by the caller.
    let r = unsafe { ID3D12Resource::from_raw_borrowed(&resource) };
    let Some(r) = resource::of(r) else {
        return E_NOINTERFACE;
    };
    if r.texture == 0 {
        return E_INVALIDARG;
    }
    let texture = Texture {
        device: gpu.device,
        texture: r.texture,
        pixel_format: r.format,
        width: r.desc.Width as u32,
        height: r.desc.Height,
        usage: textures::effective_usage(&r.desc, r.format),
    };
    // SAFETY: by the caller.
    unsafe { out.write(texture) };
    S_OK
}

/// `MangroveMetalRecord`: `work` goes into `list`, one of our command lists,
/// after what it has recorded so far.
///
/// # Safety
/// `list` is null or a live `ID3D12GraphicsCommandList`; `work` is null or
/// a [`Work`] whose functions keep the contract of
/// `mangrove_metal::external`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn MangroveMetalRecord(list: *mut c_void, work: *const Work) -> HRESULT {
    if work.is_null() {
        return E_POINTER;
    }
    // SAFETY: by the caller; from here on the work is ours to release.
    let work = unsafe { work.read() };
    let label = (!work.label.is_null()).then(|| {
        // SAFETY: by the caller, a NUL-terminated string for the call.
        let text = unsafe { std::ffi::CStr::from_ptr(work.label) };
        Arc::<str>::from(text.to_string_lossy())
    });
    let work = Recorded(work, label);
    if list.is_null() {
        return E_POINTER;
    }
    // SAFETY: by the caller.
    let l = unsafe { ID3D12GraphicsCommandList::from_raw_borrowed(&list) };
    let Some(l) = l.and_then(|l| l.cast_object_ref::<List>().ok()) else {
        return E_NOINTERFACE;
    };
    l.push(Cmd::Metal(Arc::new(work)));
    S_OK
}
