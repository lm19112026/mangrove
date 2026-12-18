//! Our private exports for host work on Metal (`tarpon_metal::external`):
//! the Metal texture of one of our resources, and Metal work recorded into
//! one of our command lists. Tarpon's MetalFX upscaler (`tarpon-hle`'s
//! `fidelityfx::metalfx`) is their user.

use std::sync::Arc;

use super::*;
use tarpon_metal::external::{Texture, Work};

/// Work a list runs on a command buffer of the queue's, released with the
/// list's commands; and its label, for the log of its GPU time.
pub(crate) struct Recorded {
    work: Work,
    label: Option<Arc<str>>,
    /// A piece of the ray-tracing builds (`preencode`).
    rt: bool,
    /// Its command buffer encoded ahead of the launch, if asked for.
    pub(crate) pre: crate::preencode::EarlySlot,
    /// `TARPON_RT_PREENCODE_PROBE`: its inputs written down at each ask point (counting only).
    pub(crate) probe: crate::rtprobe::Asks,
}

impl Recorded {
    fn new(work: Work, label: Option<Arc<str>>) -> Self {
        let rt = label.as_deref().is_some_and(tarpon_metal::external::is_rt_label);
        Self { work, label, rt, pre: Default::default(), probe: Default::default() }
    }

    pub(crate) fn work(&self) -> &Work {
        &self.work
    }

    /// Whether `TARPON_RT_PREENCODE` may encode this piece ahead.
    pub(crate) fn is_rt(&self) -> bool {
        self.rt
    }
}

// SAFETY: the recorder's promise (`tarpon_metal::external`): its context
// may be run and released from the thread that executes the list.
unsafe impl Send for Recorded {}
// SAFETY: as above; `run` is only called by the executing queue.
unsafe impl Sync for Recorded {}

impl Drop for Recorded {
    fn drop(&mut self) {
        // SAFETY: the recorder's release, once, for its context.
        unsafe { (self.work.release)(self.work.ctx) };
    }
}

/// Runs `work` where its list has it in `batch`: in a command buffer of
/// its own between the batch's, its encoders behind the batch's fence.
pub(crate) fn run(batch: &mut submit::Batch, work: &Recorded) {
    // SAFETY: the recorder's contract: it encodes into the command buffer
    // without committing it, every encoder behind the fence.
    batch.metal_early(work.label.as_ref(), work.rt.then_some(work), |cmdbuf, fence| unsafe {
        if work.rt {
            // `TARPON_RT_PREENCODE_PROBE` (counting only): the inputs right before the encode in place.
            crate::rtprobe::in_place(work, fence != 0);
        }
        (work.work.run)(work.work.ctx, cmdbuf, fence)
    });
}

/// `TarponMetalTexture`: the Metal texture behind `resource`, one of our
/// textures.
///
/// # Safety
/// `resource` is null or a live `ID3D12Resource`; `out` is null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponMetalTexture(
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

/// `TarponMetalBuffer`: the Metal buffer behind `resource`, one of our
/// buffers (`E_INVALIDARG` for a texture). Inert: nothing calls it unless
/// `TARPON_RT_METAL_BUILD=1`.
///
/// # Safety
/// `resource` is null or a live `ID3D12Resource`; `out` is null or
/// writable.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponMetalBuffer(
    resource: *mut c_void,
    out: *mut tarpon_metal::external::Buffer,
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
    if r.buffer == 0 || r.texture != 0 {
        return E_INVALIDARG;
    }
    let buffer = tarpon_metal::external::Buffer {
        device: gpu.device,
        buffer: r.buffer,
        base: r.base,
        gpu: r.gpu,
        size: r.desc.Width,
    };
    // SAFETY: by the caller.
    unsafe { out.write(buffer) };
    S_OK
}

/// `TarponMetalResident`: a Metal allocation joins (`add` 1) or leaves the
/// queue's residency set. Inert: only the ray-query path calls it.
///
/// # Safety
/// `handle` is a live Metal allocation.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponMetalResident(handle: u64, add: u32) -> HRESULT {
    let Some(gpu) = gpu() else {
        return E_FAIL;
    };
    if add != 0 {
        crate::residency::add(handle);
    } else {
        crate::residency::leave(gpu, handle);
    }
    S_OK
}

/// `TarponMetalRecord`: `work` goes into `list`, one of our command lists,
/// after what it has recorded so far.
///
/// # Safety
/// `list` is null or a live `ID3D12GraphicsCommandList`; `work` is null or
/// a [`Work`] whose functions keep the contract of
/// `tarpon_metal::external`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponMetalRecord(list: *mut c_void, work: *const Work) -> HRESULT {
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
    let work = Recorded::new(work, label);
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
