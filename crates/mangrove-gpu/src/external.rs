//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX upscaler, MetalFX upscaler,
//! and MetalFX frame generation): the host device, a title texture's host copy
//! in the state the library is told, the host list itself, private Metal
//! interop exports of `mangrove-d3d12`, and the frame-generation snapshot ring.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::core::Interface;

use crate::object::Object;

/// The host D3D12 device, created on first use; `None` without a host GPU.
pub fn host_device() -> Option<ID3D12Device> {
    crate::host::host().map(|h| h.device.clone())
}

/// A title texture's host copy, moved to the host resource `state` in the
/// title list `list`, and the state it is in: `state` without the bits the
/// host copy cannot take (see `host::legal_state`). What the list records
/// next finds it there and must leave it there. The list holds the texture
/// until it is reset. `None` for a buffer, or without a host list.
pub fn host_texture(
    list: *const Object,
    resource: *const Object,
    state: u32,
) -> Option<(ID3D12Resource, u32)> {
    let host = crate::list::host_list(list)?;
    let texture = crate::resource::host_resource(resource)?.clone();
    crate::list::ensure_state(host, resource, state);
    let state = crate::host::legal_state(&texture, state);
    Some((texture, state))
}

/// Runs `f` with the host list behind the title list `list` (open for
/// recording); `None` without one. What `f` binds (descriptor heaps, root
/// signatures, pipeline) is replaced before the list's next draw or
/// dispatch.
pub fn record<R>(
    list: *const Object,
    f: impl FnOnce(&ID3D12GraphicsCommandList) -> R,
) -> Option<R> {
    let mut out = None;
    crate::list::with_state(list, |host, state| {
        out = Some(f(&host.list));
        state.host_state_lost();
    });
    out
}

/// Private exports of Mangrove's native Metal `d3d12.dll`.
struct MetalExports {
    texture: mangrove_metal::external::TextureFn,
    record: mangrove_metal::external::RecordFn,
    present_pace: Option<mangrove_metal::external::PresentPaceFn>,
}

fn metal_exports() -> Option<&'static MetalExports> {
    static EXPORTS: OnceLock<Option<MetalExports>> = OnceLock::new();
    EXPORTS
        .get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            // Ensure host device / d3d12.dll is loaded.
            let _ = host_device()?;
            // SAFETY: `d3d12.dll` is loaded and names are NUL-terminated.
            let module = unsafe { GetModuleHandleA(c"d3d12.dll".as_ptr().cast()) };
            if module.is_null() {
                return None;
            }
            // SAFETY: valid module handle and NUL-terminated export name.
            let texture = unsafe {
                GetProcAddress(module, mangrove_metal::external::TEXTURE.as_ptr().cast())
            }
            .map(|f| {
                // SAFETY: exact `MangroveMetalTexture` ABI exported by `mangrove-d3d12`.
                unsafe {
                    std::mem::transmute::<
                        unsafe extern "system" fn() -> isize,
                        mangrove_metal::external::TextureFn,
                    >(f)
                }
            })?;
            // SAFETY: valid module handle and NUL-terminated export name.
            let record =
                unsafe { GetProcAddress(module, mangrove_metal::external::RECORD.as_ptr().cast()) }
                    .map(|f| {
                        // SAFETY: exact `MangroveMetalRecord` ABI exported by `mangrove-d3d12`.
                        unsafe {
                            std::mem::transmute::<
                                unsafe extern "system" fn() -> isize,
                                mangrove_metal::external::RecordFn,
                            >(f)
                        }
                    })?;
            // SAFETY: valid module handle and NUL-terminated export name.
            let present_pace = unsafe {
                GetProcAddress(
                    module,
                    mangrove_metal::external::PRESENT_PACE.as_ptr().cast(),
                )
            }
            .map(|f| {
                // SAFETY: exact `MangrovePresentPace` ABI exported by `mangrove-d3d12`.
                unsafe {
                    std::mem::transmute::<
                        unsafe extern "system" fn() -> isize,
                        mangrove_metal::external::PresentPaceFn,
                    >(f)
                }
            });
            Some(MetalExports {
                texture,
                record,
                present_pace,
            })
        })
        .as_ref()
}

/// Whether the active `d3d12.dll` exports `MangroveMetalTexture` and
/// `MangroveMetalRecord` (i.e. `--host metal`).
pub fn metal_record_supported() -> bool {
    metal_exports().is_some()
}

/// Queries the underlying Metal texture of a host `ID3D12Resource`.
pub fn metal_texture(resource: &ID3D12Resource) -> Option<mangrove_metal::external::Texture> {
    let exports = metal_exports()?;
    let mut out = mangrove_metal::external::Texture::default();
    // SAFETY: live resource pointer and writable stack struct.
    let hr = unsafe { (exports.texture)(resource.as_raw(), &mut out) };
    (hr >= 0 && out.texture != 0).then_some(out)
}

/// Records Metal work directly into a host `ID3D12GraphicsCommandList`.
/// Ownership of `work.ctx` transfers to the command list (which always calls
/// `work.release`, including on error).
pub fn metal_record(
    list: &ID3D12GraphicsCommandList,
    work: &mangrove_metal::external::Work,
) -> bool {
    let Some(exports) = metal_exports() else {
        // SAFETY: caller expects `release` on failure just like `MangroveMetalRecord`.
        unsafe { (work.release)(work.ctx) };
        return false;
    };
    // SAFETY: live host list and valid `Work` contract.
    let hr = unsafe { (exports.record)(list.as_raw(), work) };
    hr >= 0
}

/// Sets display pacing (`presentDrawable:afterMinimumDuration:`) on a
/// `mangrove-d3d12` swap chain; `0.0` disables pacing.
pub fn present_pace(swap_chain: &IDXGISwapChain3, seconds: f64) -> bool {
    let Some(pace) = metal_exports().and_then(|e| e.present_pace) else {
        return false;
    };
    // SAFETY: live swap chain interface pointer.
    unsafe { pace(swap_chain.as_raw().cast::<c_void>(), seconds) >= 0 }
}

/// Encodes a Metal blit texture-to-texture copy of `size` from `(0, 0)` of
/// `src` to `(0, 0)` of `dst`, properly ordered with `fence`.
///
/// # Safety
/// `cmdbuf` has no encoder open; `fence` is 0 or a live `MTLFence`; `src` and
/// `dst` are live Metal textures of compatible format and at least `size`.
pub unsafe fn encode_blit_copy(
    wm: &mangrove_metal::Winemetal,
    cmdbuf: mangrove_metal::Handle,
    fence: mangrove_metal::Handle,
    src: mangrove_metal::Handle,
    dst: mangrove_metal::Handle,
    size: [u32; 2],
) {
    use mangrove_metal::{CmdBase, CmdCopyTextureToTexture, CmdFence, Origin, Size, blit};
    let mut update = CmdFence {
        base: CmdBase::new(blit::UPDATE_FENCE),
        fence,
    };
    let mut copy = CmdCopyTextureToTexture {
        base: CmdBase::new(blit::COPY_TEXTURE_TO_TEXTURE),
        src,
        src_slice: 0,
        src_level: 0,
        src_origin: Origin::default(),
        src_size: Size {
            width: u64::from(size[0].max(1)),
            height: u64::from(size[1].max(1)),
            depth: 1,
        },
        dst,
        dst_slice: 0,
        dst_level: 0,
        dst_origin: Origin::default(),
    };
    if fence != 0 {
        copy.base.next.ptr = (&raw const update.base).cast();
    }
    let mut wait = CmdFence {
        base: CmdBase::new(blit::WAIT_FOR_FENCE),
        fence,
    };
    wait.base.next.ptr = (&raw const copy.base).cast();
    let head = if fence != 0 { &wait.base } else { &copy.base };
    // SAFETY: by caller; commands live on this stack through `encodeCommands`.
    unsafe {
        let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
        (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head);
        (wm.MTLCommandEncoder_endEncoding)(encoder);
    }
    let _ = &mut update;
}

/// Whether MVFG frame generation (`MANGROVE_MVFG=1`) is requested and
/// supported by the active Metal host. It is checked first: with both it and
/// `MANGROVE_FRAMEGEN` set, MVFG's own generation takes the pair (the host
/// logs that once).
pub fn mvfg_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("MANGROVE_MVFG");
        if asked && !metal_record_supported() {
            tracing::warn!(
                "MANGROVE_MVFG=1 requested, but native Metal host exports are unavailable"
            );
            return false;
        }
        if asked {
            tracing::info!("MVFG frame generation enabled (MANGROVE_MVFG=1)");
        }
        asked
    })
}

/// Whether MVFG generates pictures now: it was enabled at the start and the
/// in-game menu has not turned it off.
pub fn mvfg_active() -> bool {
    mvfg_enabled() && mangrove_core::overlay::registry().get_bool(mangrove_core::overlay::Id::Mvfg)
}

/// Whether MetalFX Frame Generation generates pictures now: enabled at the
/// start and not turned off in the menu.
pub fn framegen_active() -> bool {
    framegen_enabled()
        && mangrove_core::overlay::registry().get_bool(mangrove_core::overlay::Id::Framegen)
}

/// Whether MetalFX Frame Generation (`MANGROVE_FRAMEGEN=1`) is requested and
/// supported by the active Metal host.
pub fn framegen_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("MANGROVE_FRAMEGEN");
        if asked && !metal_record_supported() {
            tracing::warn!(
                "MANGROVE_FRAMEGEN=1 requested, but native Metal host exports are unavailable"
            );
            return false;
        }
        if asked {
            tracing::info!("MetalFX Frame Generation enabled (MANGROVE_FRAMEGEN=1)");
        }
        asked
    })
}

/// Packed depth + motion-vector snapshot and camera metadata handed off from
/// `fidelityfx::ffxDispatch` to `Host::present` for frame interpolation.
#[derive(Clone)]
pub struct FrameGenSnapshot {
    /// Monotone generation assigned when the command list carrying this
    /// snapshot is submitted (`ExecuteCommandLists`), or directly pushed.
    pub generation: u64,
    pub snapshot: Arc<mangrove_metal::framegen::Owned>,
    pub render: [u32; 2],
    pub motion_scale: [f32; 2],
    pub jitter: [f32; 2],
    pub frame_ms: f32,
    pub near: f32,
    pub far: f32,
    pub fov_radians: f32,
    pub reset: bool,
    pub depth_reversed: bool,
}

const FG_POOL_LIMIT: usize = 8;
const FG_RING_LIMIT: usize = 8;

static NEXT_FG_GENERATION: AtomicU64 = AtomicU64::new(1);
static FG_RING: Mutex<VecDeque<FrameGenSnapshot>> = Mutex::new(VecDeque::new());

struct SnapshotPool {
    render: [u32; 2],
    slots: Vec<Arc<mangrove_metal::framegen::Owned>>,
}

static FG_POOL: Mutex<Option<SnapshotPool>> = Mutex::new(None);

/// Acquires a reusable RGBA32Float snapshot texture of `render` size from a
/// small ring pool (allocating lazily up to [`FG_POOL_LIMIT`] textures so
/// queued async presents never overwrite an in-flight snapshot).
pub fn acquire_framegen_snapshot(
    wm: &mangrove_metal::Winemetal,
    device: mangrove_metal::Handle,
    render: [u32; 2],
) -> Option<Arc<mangrove_metal::framegen::Owned>> {
    let mut guard = FG_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pool = match guard.as_mut() {
        Some(p) if p.render == render => p,
        _ => {
            *guard = Some(SnapshotPool {
                render,
                slots: Vec::with_capacity(FG_POOL_LIMIT),
            });
            guard.as_mut().unwrap()
        }
    };
    for slot in &pool.slots {
        if Arc::strong_count(slot) == 1 {
            return Some(slot.clone());
        }
    }
    let tex = Arc::new(mangrove_metal::framegen::new_snapshot(wm, device, render)?);
    if pool.slots.len() < FG_POOL_LIMIT {
        pool.slots.push(tex.clone());
    }
    Some(tex)
}

/// Attaches a packed snapshot to the title command `list` that recorded its
/// pack pass, so it is published into the handoff ring only when that list is
/// submitted (`ExecuteCommandLists`) and cleared if the list is reset first.
pub fn attach_framegen_snapshot(list: *const Object, snap: FrameGenSnapshot) {
    if list.is_null() {
        let _ = push_framegen_snapshot(snap);
    } else {
        crate::list::set_framegen_snapshot(list, snap);
    }
}

/// Pushes a submitted snapshot into the handoff ring with a fresh monotone
/// generation and returns that generation.
pub fn push_framegen_snapshot(mut snap: FrameGenSnapshot) -> u64 {
    let generation = NEXT_FG_GENERATION.fetch_add(1, Ordering::Relaxed);
    snap.generation = generation;
    let mut ring = FG_RING.lock().unwrap_or_else(|e| e.into_inner());
    while ring.len() >= FG_RING_LIMIT {
        ring.pop_front();
    }
    ring.push_back(snap);
    generation
}

/// Takes the most recent submitted snapshot for a `PresentX` call and drains
/// any older unconsumed snapshots from the ring.
pub fn take_latest_framegen_snapshot() -> Option<FrameGenSnapshot> {
    let mut ring = FG_RING.lock().unwrap_or_else(|e| e.into_inner());
    let latest = ring.pop_back();
    ring.clear();
    latest
}

/// Counters of frames presented by FrameGen: `[interpolated, real]`.
static FG_PRESENTED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// In-between pictures FrameGen presented since the start (the window
/// caption's pictures a second, `crate::caption`).
static FG_GENERATED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_framegen_presented(interpolated: bool) {
    FG_PRESENTED[usize::from(!interpolated)].fetch_add(1, Ordering::Relaxed);
    if interpolated {
        FG_GENERATED.fetch_add(1, Ordering::Relaxed);
    }
}

/// In-between pictures FrameGen presented since the start.
pub(crate) fn framegen_generated() -> u64 {
    FG_GENERATED.load(Ordering::Relaxed)
}

pub(crate) fn take_framegen_presented() -> (u64, u64) {
    (
        FG_PRESENTED[0].swap(0, Ordering::Relaxed),
        FG_PRESENTED[1].swap(0, Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_snapshot(
        jitter_x: f32,
        reset: bool,
    ) -> (FrameGenSnapshot, Arc<mangrove_metal::framegen::Owned>) {
        let owned = Arc::new(mangrove_metal::framegen::Owned(0));
        let snap = FrameGenSnapshot {
            generation: 0,
            snapshot: owned.clone(),
            render: [1280, 720],
            motion_scale: [1.0, 1.0],
            jitter: [jitter_x, 0.25],
            frame_ms: 16.6,
            near: 0.1,
            far: 1000.0,
            fov_radians: 1.0,
            reset,
            depth_reversed: true,
        };
        (snap, owned)
    }

    #[test]
    fn framegen_ring_assigns_monotone_generations_and_drains_completely() {
        let _ = take_latest_framegen_snapshot();
        let (s1, o1) = dummy_snapshot(0.1, false);
        let (s2, o2) = dummy_snapshot(0.2, true);
        let g1 = push_framegen_snapshot(s1);
        let g2 = push_framegen_snapshot(s2);
        assert!(
            g2 > g1,
            "generations must increase monotonically ({g1} -> {g2})"
        );

        let taken = take_latest_framegen_snapshot().expect("latest snapshot");
        assert_eq!(taken.generation, g2);
        assert_eq!(taken.jitter[0], 0.2);
        assert!(taken.reset);
        // Older snapshot was drained and released; ring does not retain entries.
        assert_eq!(Arc::strong_count(&o1), 1);
        assert!(take_latest_framegen_snapshot().is_none());
        drop(taken);
        assert_eq!(Arc::strong_count(&o2), 1);
    }
}
