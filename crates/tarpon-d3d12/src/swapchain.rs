//! DXGI swap chains on our D3D12 (#221): buffers are our textures, and a
//! present shows the current one in a `CAMetalLayer` that winemetal puts in
//! the window's client area (`CreateMetalViewFromHWND`).
//!
//! - **Present** takes the layer's next drawable, copies the back buffer
//!   into it (a blit where the layer takes the buffer's pixel format, else
//!   `present_convert`, a compute pass: a layer has no RGBA8), presents it
//!   from the same command buffer and waits, as the queue waits for every
//!   submission. The drawables are the layer's (two or three); the buffers
//!   rotate as DXGI's flip model says.
//! - **Sync interval** 0 shows the drawable at once (`displaySyncEnabled`
//!   off), 1 at the next refresh, n > 1 no sooner than n refreshes of 60 Hz
//!   after the last.
//! - **Paced presents** ([`TarponPresentPace`], Tarpon's frame
//!   generation): each drawable is shown, synced to the display, no sooner
//!   than a given time after the one before it, whatever the interval.
//! - **The encoder lock** (`submit::lock`): a present holds it from before
//!   it asks the layer for a drawable until its command buffer is done, so
//!   no other thread submits while a present blocks. With
//!   `TARPON_D3D12_PRESENT_UNLOCKED=1` ([`unlocked`]) it asks for the
//!   drawable before it takes the lock and gives the lock back once its
//!   command buffer is committed, before it waits for it.
//! - **Paced from GPU completion** (`TARPON_PRESENT_PACING=gpu`, off by
//!   default, `pacing`): presents the interval shows at once are shown no
//!   sooner than the period at which the GPU finished the presents before.
//! - **Frame latency**: a swap chain made with the waitable flag hands out a
//!   semaphore that each finished present releases.
//! - **Colour space**: `SetColorSpace1` sets the layer's (sRGB, BT.2020,
//!   HDR10's PQ with extended range, scRGB); HDR metadata is accepted.
//! - **Readback** for tests and for `TARPON_METAL_PRESENT_CHECK=1`: each
//!   present can also copy the drawable into a shared buffer
//!   ([`TarponPresentReadback`]). `TARPON_METAL_DUMP_EVERY=n` with
//!   `TARPON_METAL_DUMP_DIR=<folder>` writes every n-th present there as a
//!   BMP.
//! - **Headless** (`TARPON_METAL_PRESENT=headless`): no layer and nothing
//!   shown; a present only rotates the buffers and releases the latency
//!   semaphore, so frame rates measure the frame without presentation. The
//!   copy for a readback or a dump then goes to a texture of ours in the
//!   layer's format, by the same blit or pass.

use super::*;
use tarpon_metal::present::{
    COMPUTE_DISPATCH_THREADS, COMPUTE_SET_TEXTURE, CmdDispatchThreads, CmdSetTexture, LayerProps,
    Present, color_space, layer_format,
};
use tarpon_metal::{
    CmdBase, CmdCopyTextureToBuffer, CmdCopyTextureToTexture, CmdFence, CmdSetPso, Origin, Size,
    blit, compute,
};
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateSemaphoreW, GetCurrentProcess, ReleaseSemaphore};
use windows::Win32::UI::WindowsAndMessaging::GetClientRect;

pub(crate) mod pacing;
use pacing::Pacing;

#[implement(IDXGISwapChain4)]
pub struct SwapChain {
    queue: ID3D12CommandQueue,
    device: ID3D12Device2,
    hwnd: HWND,
    /// The window's Metal view and its layer (0 when headless).
    view: Handle,
    layer: Handle,
    /// The frame-latency semaphore (null without the waitable flag).
    waitable: HANDLE,
    state: Mutex<State>,
}

struct State {
    desc: DXGI_SWAP_CHAIN_DESC1,
    buffers: Vec<ID3D12Resource>,
    index: u32,
    presents: u32,
    props: LayerProps,
    latency: u32,
    readback: Option<Readback>,
    /// Which presents are copied out once armed: every `every`-th (0: none).
    every: u32,
    /// Where copied presents are written as BMPs.
    dump: Option<std::path::PathBuf>,
    /// Headless: the texture copies go to, as (texture, width, height,
    /// format).
    offscreen: Option<(Handle, u32, u32, u32)>,
    /// Seconds a drawable stays at least before the next one is shown
    /// ([`TarponPresentPace`]): `None` when frame generation asked for
    /// nothing (the interval's or the GPU pacer's ask applies), `Some(0.0)`
    /// for "show at once" (the interpolated picture,
    /// `TARPON_FG_PACE_EXACT`), `Some(x)` for `x` seconds.
    pace: Option<f64>,
    /// `TARPON_PRESENT_PACING`, as it was when the swap chain was made.
    pacing: Pacing,
    /// The last present not waited for (`TARPON_D3D12_PRESENT_NO_WAIT`):
    /// read at the next present.
    pending: Option<PendingPresent>,
}

/// A present's command buffer committed without waiting for it
/// ([`present_no_wait`]), retained until the next present reads how it
/// ended and when.
struct PendingPresent {
    wm: &'static tarpon_metal::Winemetal,
    cmdbuf: Handle,
    /// Its present's number.
    n: u32,
    /// Whether its end is a sample of the GPU's cadence (`pacing`): shown
    /// at once by its interval, its drawable not late.
    sample: bool,
    /// Whether its drawable came late (shown at once by its interval, past
    /// the pacing bound): no sample, but kept in the run with a hold.
    late: bool,
    /// How long its drawable was asked to wait after the one before, seconds.
    asked: f64,
}

/// The free period (microseconds) and share (thousandths) at the last present,
/// for the line (`TARPON_PACING_FREE`).
pub(crate) static FREE_STATE: (std::sync::atomic::AtomicU64, std::sync::atomic::AtomicU64) = (
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
);

/// Counts one modelled present held `held` seconds by the pacer; `book` is
/// when its bookkeeping began.
fn note_held(held: f64, book: std::time::Instant) {
    submit::add(submit::S::PacerModelled, 1);
    if held > 0.0005 {
        submit::add(submit::S::PacerHeldFrames, 1);
        submit::add(submit::S::PacerHeldUs, (held * 1e6) as u64);
    }
    submit::add(submit::S::PacerCpuNs, book.elapsed().as_nanos() as u64);
}

impl Drop for PendingPresent {
    fn drop(&mut self) {
        // SAFETY: the command buffer we retained, released once.
        unsafe { (self.wm.NSObject_release)(self.cmdbuf) };
    }
}

/// `TARPON_D3D12_PRESENT_NO_WAIT=1` (off by default): a present waits for
/// its command buffer only where it reads what it did (a frame copied out,
/// a headless target). Otherwise it returns once committed, and the next
/// present reads how it ended and its GPU end time (for
/// `TARPON_PRESENT_PACING=gpu`). The wait held the order of submissions
/// until the GPU had run the whole frame, so the presenting title thread
/// prepared nothing meanwhile. The layer's few drawables bound how far
/// ahead the CPU runs; work after the present still waits for its fence.
/// From Zebeast's 0f8b25006 (M1 Max, Metal route: median 225 -> 213 ms,
/// picture unchanged).
fn present_no_wait() -> bool {
    static SW: crate::ab::Switch = crate::ab::Switch::new("TARPON_D3D12_PRESENT_NO_WAIT");
    static ANNOUNCED: OnceLock<()> = OnceLock::new();
    let on = SW.on();
    if on {
        ANNOUNCED.get_or_init(|| {
            eprintln!(
                "tarpon-d3d12: presents return once committed; the next present reads how the last one ended \
                 (TARPON_D3D12_PRESENT_NO_WAIT=1)"
            );
        });
    }
    on
}

/// The last presented drawable's pixels, once armed.
struct Readback {
    buffer: Handle,
    cpu: *mut u8,
    len: usize,
    frame: PresentedFrame,
}

/// What [`TarponPresentReadback`] tells about the frame it copied out.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct PresentedFrame {
    pub width: u32,
    pub height: u32,
    /// The drawable's `MTLPixelFormat`.
    pub format: u32,
    pub bytes_per_row: u32,
    /// Which present (counting from 1) the pixels are of; 0 for none yet.
    pub present: u32,
    /// 1 when every pixel's colour is zero.
    pub black: u32,
    /// How long the drawable was asked to wait after the one before was
    /// shown (`presentDrawable:afterMinimumDuration:`), in microseconds; 0
    /// for a plain present.
    pub min_duration_us: u32,
}

/// How a back buffer of `format` reaches the layer: the layer's pixel
/// format and the format the buffer is read as (`None`: a blit copies it).
fn path(format: DXGI_FORMAT) -> Option<(u32, Option<DXGI_FORMAT>)> {
    Some(match format {
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_TYPELESS => {
            (layer_format::BGRA8_UNORM, None)
        }
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => (layer_format::BGRA8_UNORM_SRGB, None),
        DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R10G10B10A2_TYPELESS => {
            (layer_format::RGB10A2_UNORM, None)
        }
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_TYPELESS => {
            (layer_format::RGBA16_FLOAT, None)
        }
        // The bytes as they are: an sRGB buffer's are already encoded, and
        // the layer shows them as sRGB.
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
        | DXGI_FORMAT_R8G8B8A8_TYPELESS
            if kernels::library().is_ok() =>
        {
            (layer_format::BGRA8_UNORM, Some(DXGI_FORMAT_R8G8B8A8_UNORM))
        }
        _ => return None,
    })
}

/// Bytes per pixel of a layer format.
fn layer_bytes(format: u32) -> u32 {
    if format == layer_format::RGBA16_FLOAT {
        8
    } else {
        4
    }
}

/// The swap chain `CreateSwapChainForHwnd` (and `CreateSwapChain`) make for
/// `device`, which must be one of our queues.
pub(crate) fn create(
    device: Option<&windows_core::IUnknown>,
    hwnd: HWND,
    desc: &DXGI_SWAP_CHAIN_DESC1,
) -> windows_core::Result<IDXGISwapChain1> {
    let invalid = || windows_core::Error::from(DXGI_ERROR_INVALID_CALL);
    let queue: ID3D12CommandQueue = device.ok_or_else(invalid)?.cast().map_err(|_| invalid())?;
    let ours = queue.cast_object_ref::<Queue>().map_err(|_| {
        eprintln!("tarpon-d3d12: a swap chain for a command queue that is not ours");
        windows_core::Error::from(DXGI_ERROR_UNSUPPORTED)
    })?;
    if hwnd.is_invalid() || desc.BufferCount < 2 || desc.BufferCount > 16 {
        return Err(invalid());
    }
    let Some((layer_format, _)) = path(desc.Format) else {
        eprintln!("tarpon-d3d12: no swap chain of {:?} on Metal", desc.Format);
        if let (
            DXGI_FORMAT_R8G8B8A8_UNORM
            | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB
            | DXGI_FORMAT_R8G8B8A8_TYPELESS,
            Err(why),
        ) = (desc.Format, kernels::library())
        {
            eprintln!("tarpon-d3d12: no present kernel: {why}");
        }
        return Err(invalid());
    };
    let (gpu, present) = (
        ours.device.cast_object_ref::<Device>()?.gpu,
        Present::get().ok_or_else(invalid)?,
    );
    let mut desc = *desc;
    (desc.Width, desc.Height) = window_size(hwnd, desc.Width, desc.Height);
    let headless = headless();
    let (mut view, mut layer) = (0, 0);
    if !headless {
        // SAFETY: a winemetal call for a window of this process.
        view =
            unsafe { (present.CreateMetalViewFromHWND)(hwnd.0 as isize, gpu.device, &mut layer) };
        if view == 0 || layer == 0 {
            eprintln!("tarpon-d3d12: no Metal view in window {hwnd:?}");
            return Err(E_FAIL.into());
        }
    }
    let mut props = LayerProps::default();
    // SAFETY: our layer; `props` outlives the calls.
    unsafe {
        if !headless {
            (present.MetalLayer_getProps)(layer, &mut props);
        }
        props.device = gpu.device;
        props.opaque = true;
        // Blits, the compute pass and readbacks reach the drawables.
        props.framebuffer_only = false;
        props.display_sync_enabled = true;
        props.pixel_format = layer_format;
        props.drawable_width = f64::from(desc.Width);
        props.drawable_height = f64::from(desc.Height);
        if props.contents_scale <= 0.0 {
            props.contents_scale = 1.0;
        }
        if !headless {
            (present.MetalLayer_setProps)(layer, &props);
            (present.MetalLayer_setColorSpace)(layer, color_space::SRGB);
        }
    }
    let waitable = if desc.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0 as u32 != 0
    {
        // SAFETY: a new unnamed semaphore.
        unsafe { CreateSemaphoreW(None, 3, 16, windows_core::PCWSTR::null()) }.unwrap_or_default()
    } else {
        HANDLE::default()
    };
    let check = std::env::var("TARPON_METAL_PRESENT_CHECK").is_ok_and(|v| v == "1");
    let (every, dump) = dumps();
    let chain = SwapChain {
        queue: queue.clone(),
        device: ours.device.clone(),
        hwnd,
        view,
        layer,
        waitable,
        state: Mutex::new(State {
            desc,
            buffers: Vec::new(),
            index: 0,
            presents: 0,
            props,
            latency: 3,
            readback: None,
            every: if check { 1 } else { every },
            dump,
            offscreen: None,
            pace: None,
            pacing: Pacing::from_env(),
            pending: None,
        }),
    };
    {
        let mut s = chain.state.lock().unwrap_or_else(|e| e.into_inner());
        s.buffers = chain.buffers(gpu, &s.desc)?;
        if s.every != 0 {
            arm(gpu, &mut s);
        }
    }
    tracing::info!(
        width = desc.Width,
        height = desc.Height,
        format = desc.Format.0,
        buffers = desc.BufferCount,
        headless,
        "tarpon-d3d12: swap chain on a Metal layer"
    );
    let chain: IDXGISwapChain4 = chain.into();
    chain.cast()
}

/// `TARPON_METAL_PRESENT=headless`: presents show nothing.
fn headless() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_METAL_PRESENT").is_ok_and(|v| v == "headless");
        if on {
            eprintln!("tarpon-d3d12: TARPON_METAL_PRESENT=headless: presents show nothing");
        }
        on
    })
}

/// `TARPON_D3D12_PRESENT_UNLOCKED=1`: a present asks the layer for its
/// drawable before it takes the encoder lock, and gives the lock back once
/// its command buffer is committed, before it waits for that buffer. Off,
/// a present holds the lock from before it asks for the drawable until its
/// command buffer is done, and every other thread's `ExecuteCommandLists`
/// (the submit worker's next frame too) waits for as long as the layer has
/// no drawable free.
///
/// The present's copy still waits for the encoder fence, so it runs behind
/// the work committed before it, and updates it, so the work committed
/// after it runs behind it, as before, when that work could only be
/// committed once the present was done.
fn unlocked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_D3D12_PRESENT_UNLOCKED").is_ok_and(|v| v == "1");
        if on {
            eprintln!(
                "tarpon-d3d12: presents ask for their drawable before the encoder lock and wait for their \
                 command buffer after it (TARPON_D3D12_PRESENT_UNLOCKED=1)"
            );
        }
        on
    })
}

/// `TARPON_METAL_DUMP_EVERY` and `TARPON_METAL_DUMP_DIR` (a Windows path,
/// or a Mac one, which is on Wine's Z:): (every n-th present, the folder).
fn dumps() -> (u32, Option<std::path::PathBuf>) {
    let every = std::env::var("TARPON_METAL_DUMP_EVERY")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(0);
    if every == 0 {
        return (0, None);
    }
    let Ok(dir) = std::env::var("TARPON_METAL_DUMP_DIR") else {
        eprintln!("tarpon-d3d12: TARPON_METAL_DUMP_EVERY needs TARPON_METAL_DUMP_DIR; no dumps");
        return (0, None);
    };
    let dir = if dir.starts_with('/') {
        format!("Z:{}", dir.replace('/', "\\"))
    } else {
        dir
    };
    let dir = std::path::PathBuf::from(dir);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("tarpon-d3d12: no dump folder {}: {e}", dir.display());
        return (0, None);
    }
    (every, Some(dir))
}

/// `width` x `height`, or the window's client size where they are 0.
fn window_size(hwnd: HWND, width: u32, height: u32) -> (u32, u32) {
    if width != 0 && height != 0 {
        return (width, height);
    }
    let mut rect = RECT::default();
    // SAFETY: a window handle and our rectangle.
    let _ = unsafe { GetClientRect(hwnd, &mut rect) };
    let w = if width != 0 {
        width
    } else {
        (rect.right - rect.left).max(1) as u32
    };
    let h = if height != 0 {
        height
    } else {
        (rect.bottom - rect.top).max(1) as u32
    };
    (w, h)
}

/// Starts copying each present's drawable out (once per swap chain).
fn arm(gpu: &Gpu, s: &mut State) {
    let bpp = layer_bytes(s.props.pixel_format);
    let len = s.desc.Width as usize * s.desc.Height as usize * bpp as usize;
    if s.readback.as_ref().is_some_and(|r| r.len == len) {
        return;
    }
    if let Some(old) = s.readback.take() {
        // SAFETY: our buffer, released once.
        unsafe { (gpu.wm.NSObject_release)(old.buffer) };
    }
    if let Some((buffer, _, cpu)) = gpu.wm.new_buffer(
        gpu.device,
        len as u64,
        tarpon_metal::STORAGE_SHARED | crate::untracked(),
    ) {
        s.readback = Some(Readback {
            buffer,
            cpu,
            len,
            frame: PresentedFrame::default(),
        });
    }
}

impl SwapChain {
    /// The buffers of `desc`, as render-target textures of ours.
    fn buffers(
        &self,
        gpu: &'static Gpu,
        desc: &DXGI_SWAP_CHAIN_DESC1,
    ) -> windows_core::Result<Vec<ID3D12Resource>> {
        let mut flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        if desc.BufferUsage.0 & DXGI_USAGE_UNORDERED_ACCESS.0 != 0 {
            flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        }
        let resource = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(desc.Width),
            Height: desc.Height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: desc.Format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: flags,
            ..Default::default()
        };
        (0..desc.BufferCount)
            .map(|_| {
                resource::committed(gpu, &resource, D3D12_HEAP_FLAG_NONE, self.device.clone())
                    .map(Into::into)
            })
            .collect()
    }

    fn present(&self, interval: u32, flags: DXGI_PRESENT) -> HRESULT {
        // The host's mark for this present (frame generation's in-between
        // picture), taken first so no early return leaves it for the next.
        let generated = crate::hud::take_generated();
        if flags.0 & DXGI_PRESENT_TEST.0 != 0 {
            return S_OK;
        }
        if !generated {
            crate::depgraph::present();
        }
        // The whole present is an encoding scope (`tarpon_metal::encoding`):
        // while the process ends, a present waits here, before any lock, and
        // one under way finishes before any thread is ended (open-bugs H).
        let _encoding = tarpon_metal::encoding::enter();
        let (Some(gpu), Some(present)) = (gpu(), Present::get()) else {
            return DXGI_ERROR_DEVICE_REMOVED;
        };
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let n = s.presents + 1;
        let copy_out = s.readback.is_some() && s.every != 0 && n.is_multiple_of(s.every);
        if self.layer == 0 && !copy_out {
            return self.advance(&mut s);
        }
        let sync = interval > 0 || s.pace.is_some_and(|p| p > 0.0);
        if self.layer != 0 && s.props.display_sync_enabled != sync {
            s.props.display_sync_enabled = sync;
            // SAFETY: our layer.
            unsafe { (present.MetalLayer_setProps)(self.layer, &s.props) };
        }
        let Some(back) = resource::of(s.buffers.get(s.index as usize)) else {
            return DXGI_ERROR_INVALID_CALL;
        };
        let (w, h) = (s.desc.Width, s.desc.Height);
        let layer_format = s.props.pixel_format;
        let convert = path(s.desc.Format).and_then(|(_, read)| read);
        let source = match convert {
            Some(read) => textures::as_format(back, read),
            None => back.texture,
        };
        let size = Size {
            width: u64::from(w),
            height: u64::from(h),
            depth: 1,
        };
        let bpp = layer_bytes(layer_format);
        let wm = gpu.wm;
        let headless_target = if self.layer == 0 {
            offscreen(gpu, &mut s, w, h, layer_format, convert.is_some())
        } else {
            0
        };
        // How long the drawable waits after the one before was shown, in
        // seconds: frame generation's pace, a sync interval over 1, or the
        // period of the GPU's completions (`TARPON_PRESENT_PACING=gpu`) for
        // a present the interval shows at once; 0 for a plain present.
        let gpu_timed = !s.pace.is_some_and(|p| p > 0.0) && interval <= 1;
        let entered = std::time::Instant::now();
        frametimes::present(entered, generated);
        let period = s.pacing.period();
        let pacer = if let Some(p) = s.pace.filter(|p| *p > 0.0) {
            (1, p * 1000.0)
        } else if interval <= 1 && s.pace == Some(0.0) {
            // Frame generation's "show at once": no GPU pacer ask.
            (1, 0.0)
        } else if let Some(p) = period {
            (1, p * 1000.0)
        } else if pacing::free_mode() != 0 {
            (2, 0.0)
        } else {
            (0, 0.0)
        };
        crate::hud::present(
            std::ptr::from_ref(self) as usize,
            self.view,
            entered,
            pacer,
            generated,
        );
        if gpu_timed
            && pacing::free_mode() != 0
            && let Some(cadence) = s.pacing.cadence()
        {
            cadence.free_enter(entered);
            submit::add(submit::S::PacerCpuNs, entered.elapsed().as_nanos() as u64);
        }
        let min_duration = asked_duration(s.pace, interval, s.pacing.period());
        // The GPU's end of the present's command buffer (host nanoseconds),
        // and how long its drawable took to come.
        let mut end = 0;
        // This present's command buffer, retained when not waited for
        // (`present_no_wait`).
        let mut unwaited: Handle = 0;
        let drawable_wait;
        let started = std::time::Instant::now();
        let unlocked = unlocked();
        // SAFETY: a winemetal call; the pool is released below, after the
        // work is done.
        let pool = unsafe { (wm.NSAutoreleasePool_alloc_init)() };
        // Unlocked, the drawable is asked for before the encoder lock: the
        // layer hands one out only once one is free.
        let early = (unlocked && self.layer != 0).then(|| {
            // SAFETY: our layer; the drawable is autoreleased into `pool`.
            let drawable = unsafe { (present.MetalLayer_nextDrawable)(self.layer) };
            submit::add_since(submit::S::PresentDrawableUs, started);
            (drawable, started.elapsed())
        });
        // Behind the work submitted before: its encoders wait for the fence
        // that work updates, committed in order (`submit`).
        let locking = std::time::Instant::now();
        // The present's copy reads the back buffer until it is committed
        // (`epochs`, `TARPON_D3D12_RELEASE_EXACT=1`).
        let _epoch = epochs::Scope::begin();
        let mut order = Some(submit::lock());
        submit::add_since(submit::S::PresentLockUs, locking);
        let mut holding = Some(submit::Holding::begin(format!(
            "a present of swap chain {:#x}",
            std::ptr::from_ref(self) as usize
        )));
        // Behind what is held too (`TarponExecuteHeld`): committed at once,
        // the present would run before it.
        submit::wait_for_release();
        let fence = submit::fence(gpu);
        let wait = |kind: u16, next: *const CmdBase| CmdFence {
            base: CmdBase {
                next: tarpon_metal::ConstMemoryPointer { ptr: next.cast() },
                ..CmdBase::new(kind)
            },
            fence,
        };
        // Unlocked, the work committed after the present goes behind its
        // copy all the same: the copy's encoder updates the fence too.
        let update = |kind: u16| CmdFence {
            base: CmdBase::new(kind),
            fence,
        };
        // SAFETY: winemetal calls on our objects. The command buffer, the
        // drawable, its texture and the encoders come back autoreleased:
        // this thread's pool holds them until the work is done. Commands
        // live on this stack until `encodeCommands` returns.
        let shown = unsafe {
            let drawable = match early {
                Some((drawable, waited)) => {
                    drawable_wait = waited;
                    drawable
                }
                None if self.layer != 0 => {
                    submit::phase(submit::Phase::NextDrawable);
                    let asking = std::time::Instant::now();
                    let drawable = (present.MetalLayer_nextDrawable)(self.layer);
                    drawable_wait = asking.elapsed();
                    submit::add_since(submit::S::PresentDrawableUs, asking);
                    drawable
                }
                None => {
                    drawable_wait = std::time::Duration::ZERO;
                    0
                }
            };
            submit::phase(submit::Phase::Encoding);
            let target = if drawable != 0 {
                (present.MetalDrawable_texture)(drawable)
            } else {
                headless_target
            };
            if target != 0 {
                let cmdbuf = (wm.MTLCommandQueue_commandBuffer)(gpu.queue);
                match convert {
                    None => {
                        let mut copy = CmdCopyTextureToTexture {
                            base: CmdBase::new(blit::COPY_TEXTURE_TO_TEXTURE),
                            src: source,
                            src_slice: 0,
                            src_level: 0,
                            src_origin: Origin::default(),
                            src_size: size,
                            dst: target,
                            dst_slice: 0,
                            dst_level: 0,
                            dst_origin: Origin::default(),
                        };
                        let last = update(blit::UPDATE_FENCE);
                        if unlocked && fence != 0 {
                            copy.base.next.ptr = (&raw const last.base).cast();
                        }
                        let first = wait(blit::WAIT_FOR_FENCE, &raw const copy.base);
                        let head = if fence == 0 { &copy.base } else { &first.base };
                        let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
                        (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head);
                        (wm.MTLCommandEncoder_endEncoding)(encoder);
                    }
                    Some(_) => {
                        let Some(pso) = convert_pipeline(gpu) else {
                            (wm.NSObject_release)(pool);
                            return DXGI_ERROR_INVALID_CALL;
                        };
                        let last = update(compute::UPDATE_FENCE);
                        let mut dispatch = CmdDispatchThreads {
                            base: CmdBase::new(COMPUTE_DISPATCH_THREADS),
                            size,
                        };
                        if unlocked && fence != 0 {
                            dispatch.base.next.ptr = (&raw const last.base).cast();
                        }
                        let mut dst = CmdSetTexture {
                            base: CmdBase::new(COMPUTE_SET_TEXTURE),
                            texture: target,
                            index: 1,
                        };
                        dst.base.next.ptr = (&raw const dispatch).cast();
                        let mut src = CmdSetTexture {
                            base: CmdBase::new(COMPUTE_SET_TEXTURE),
                            texture: source,
                            index: 0,
                        };
                        src.base.next.ptr = (&raw const dst).cast();
                        let mut set_pso = CmdSetPso {
                            base: CmdBase::new(tarpon_metal::compute::SET_PSO),
                            pso,
                            threadgroup_size: Size {
                                width: 16,
                                height: 16,
                                depth: 1,
                            },
                        };
                        set_pso.base.next.ptr = (&raw const src).cast();
                        let first = wait(compute::WAIT_FOR_FENCE, &raw const set_pso.base);
                        let head = if fence == 0 {
                            &set_pso.base
                        } else {
                            &first.base
                        };
                        let encoder = (wm.MTLCommandBuffer_computeCommandEncoder)(cmdbuf, false);
                        (wm.MTLComputeCommandEncoder_encodeCommands)(encoder, head);
                        (wm.MTLCommandEncoder_endEncoding)(encoder);
                    }
                }
                if let Some(r) = s.readback.as_ref().filter(|_| copy_out) {
                    let copy = CmdCopyTextureToBuffer {
                        base: CmdBase::new(blit::COPY_TEXTURE_TO_BUFFER),
                        src: target,
                        slice: 0,
                        level: 0,
                        origin: Origin::default(),
                        size,
                        dst: r.buffer,
                        offset: 0,
                        bytes_per_row: w * bpp,
                        bytes_per_image: w * h * bpp,
                    };
                    let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
                    (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, &copy.base);
                    (wm.MTLCommandEncoder_endEncoding)(encoder);
                }
                if drawable == 0 {
                    // Headless: nothing to show.
                } else if min_duration > 0.0 {
                    (present.MTLCommandBuffer_presentDrawableAfterMinimumDuration)(
                        cmdbuf,
                        drawable,
                        min_duration,
                    );
                } else {
                    (present.MTLCommandBuffer_presentDrawable)(cmdbuf, drawable);
                }
                (wm.MTLCommandBuffer_commit)(cmdbuf);
                if unlocked {
                    // Committed in its order: what is submitted next goes
                    // behind it without waiting for it here.
                    drop(holding.take());
                    drop(order.take());
                } else {
                    submit::phase(submit::Phase::PresentWait);
                }
                if present_no_wait() && !copy_out && drawable != 0 {
                    // Read at the next present, not waited for here.
                    (wm.NSObject_retain)(cmdbuf);
                    unwaited = cmdbuf;
                } else {
                    (wm.MTLCommandBuffer_waitUntilCompleted)(cmdbuf);
                    let status = (wm.MTLCommandBuffer_status)(cmdbuf);
                    if status == tarpon_metal::CommandBufferStatus::Completed {
                        end = (wm.MTLCommandBuffer_property)(
                            cmdbuf,
                            tarpon_metal::property::GPU_END_TIME,
                        );
                    } else {
                        eprintln!("tarpon-d3d12: a present ended {status:?}");
                    }
                }
            }
            (wm.NSObject_release)(pool);
            target != 0
        };
        drop(holding);
        drop(order);
        residency::drain(gpu);
        crate::exec::guard_poll();
        submit::add(submit::S::PresentUs, started.elapsed().as_micros() as u64);
        let shown_drawable = shown && self.layer != 0;
        if shown_drawable && gpu_timed && min_duration > 0.0 {
            submit::add(submit::S::PacedPresents, 1);
            submit::add(submit::S::PacedUs, (min_duration * 1e6) as u64);
        }
        if gpu_timed && let Pacing::Gpu(cadence) = &mut s.pacing {
            let book = std::time::Instant::now();
            if shown_drawable {
                let late = drawable_wait >= pacing::DRAWABLE_WAIT;
                if pacing::free_mode() != 0 {
                    cadence.free_leave(entered, drawable_wait.as_secs_f64(), late);
                    let (period, share) = cadence.free_state();
                    FREE_STATE
                        .0
                        .store((period * 1e6) as u64, std::sync::atomic::Ordering::Relaxed);
                    FREE_STATE.1.store(
                        (share * 1000.0) as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                if cadence.asked_before {
                    submit::add(
                        submit::S::DrawableAfterPacedUs,
                        drawable_wait.as_micros() as u64,
                    );
                }
                cadence.asked_before = min_duration > 0.0;
            } else {
                cadence.asked_before = false;
            }
            submit::add(submit::S::PacerCpuNs, book.elapsed().as_nanos() as u64);
        }
        // The period held across a late present (`TARPON_PACING_HOLD`),
        // read once; the late present's GPU end keeps the cadence's run.
        let hold = pacing::hold_mode();
        // The present before, not waited for: how it ended, and its sample
        // of the cadence, if it is done. One still running a frame later
        // gives none (nothing waits for it).
        if let Some(before) = s.pending.take() {
            // SAFETY: winemetal calls on the command buffer it retains.
            let status = unsafe { (before.wm.MTLCommandBuffer_status)(before.cmdbuf) };
            match status {
                tarpon_metal::CommandBufferStatus::Completed => {
                    // SAFETY: as above.
                    let at = unsafe {
                        (before.wm.MTLCommandBuffer_property)(
                            before.cmdbuf,
                            tarpon_metal::property::GPU_END_TIME,
                        )
                    };
                    if let Pacing::Gpu(cadence) = &mut s.pacing
                        && at != 0
                    {
                        if before.sample || before.late {
                            let book = std::time::Instant::now();
                            let held = cadence.model_held(at as f64 / 1e9, before.asked);
                            note_held(held, book);
                        }
                        if before.sample {
                            cadence.record(u64::from(before.n), at as f64 / 1e9);
                        } else if before.late && hold != 0 {
                            submit::add(submit::S::PacingHeld, 1);
                            if hold == 1 {
                                cadence.note_missed(u64::from(before.n), at as f64 / 1e9);
                            }
                        }
                    }
                }
                tarpon_metal::CommandBufferStatus::Error => {
                    eprintln!("tarpon-d3d12: a present ended {status:?}");
                }
                _ => submit::add(submit::S::PresentsUnread, 1),
            }
        }
        // A present the interval shows at once is a sample of the GPU's
        // cadence, unless its drawable was late (`pacing`); a late one is
        // kept in the run with a hold, its end noted but not sampled.
        let sample = shown_drawable && gpu_timed && drawable_wait < pacing::DRAWABLE_WAIT;
        let late = shown_drawable && gpu_timed && drawable_wait >= pacing::DRAWABLE_WAIT;
        if unwaited != 0 {
            s.pending = Some(PendingPresent {
                wm: gpu.wm,
                cmdbuf: unwaited,
                n,
                sample,
                late,
                asked: min_duration,
            });
        } else if let Pacing::Gpu(cadence) = &mut s.pacing {
            if (sample || late) && end != 0 {
                let book = std::time::Instant::now();
                let held = cadence.model_held(end as f64 / 1e9, min_duration);
                note_held(held, book);
            }
            if sample && end != 0 {
                cadence.record(u64::from(n), end as f64 / 1e9);
            } else if late && hold != 0 {
                submit::add(submit::S::PacingHeld, 1);
                if hold == 1 {
                    cadence.note_missed(u64::from(n), end as f64 / 1e9);
                }
            }
        }
        if shown && copy_out {
            let presents = n;
            let dump = s.dump.clone();
            if let Some(r) = s.readback.as_mut() {
                // SAFETY: the shared buffer the finished copy wrote, `len` bytes.
                let pixels = unsafe { std::slice::from_raw_parts(r.cpu, r.len) };
                r.frame = PresentedFrame {
                    width: w,
                    height: h,
                    format: layer_format,
                    bytes_per_row: w * bpp,
                    present: presents,
                    black: u32::from(black(pixels, layer_format)),
                    min_duration_us: if self.layer != 0 {
                        (min_duration * 1e6).round() as u32
                    } else {
                        0
                    },
                };
                if let Some(dir) = dump {
                    write_bmp(&dir, &r.frame, pixels);
                } else if presents.is_power_of_two() {
                    tracing::info!(
                        present = presents,
                        black = r.frame.black == 1,
                        "tarpon-d3d12: presented"
                    );
                }
            }
        } else if !shown {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                eprintln!("tarpon-d3d12: no drawable within a second; frames are skipped")
            });
        }
        self.advance(&mut s)
    }

    /// The end of every present: the next buffer, and one more frame let
    /// through the latency semaphore.
    fn advance(&self, s: &mut State) -> HRESULT {
        s.presents += 1;
        submit::add(submit::S::Presents, 1);
        submit::report();
        repeat::frame();
        actions::log_frame();
        submit::log_command_buffers();
        s.index = (s.index + 1) % s.desc.BufferCount;
        if !self.waitable.is_invalid() {
            // SAFETY: our semaphore.
            let _ = unsafe { ReleaseSemaphore(self.waitable, 1, None) };
        }
        S_OK
    }

    fn resize(
        &self,
        count: u32,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows_core::Result<()> {
        let (Some(gpu), Some(present)) = (gpu(), Present::get()) else {
            return Err(DXGI_ERROR_DEVICE_REMOVED.into());
        };
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut desc = s.desc;
        if count != 0 {
            desc.BufferCount = count;
        }
        if format != DXGI_FORMAT_UNKNOWN {
            desc.Format = format;
        }
        (desc.Width, desc.Height) = window_size(self.hwnd, width, height);
        let (layer_format, _) =
            path(desc.Format).ok_or(windows_core::Error::from(DXGI_ERROR_INVALID_CALL))?;
        if !(2..=16).contains(&desc.BufferCount) {
            return Err(DXGI_ERROR_INVALID_CALL.into());
        }
        // The old buffers go first: DXGI asks that nothing else holds them.
        s.buffers.clear();
        s.buffers = self.buffers(gpu, &desc)?;
        s.desc = desc;
        s.index = 0;
        s.props.pixel_format = layer_format;
        s.props.drawable_width = f64::from(desc.Width);
        s.props.drawable_height = f64::from(desc.Height);
        if self.layer != 0 {
            // SAFETY: our layer.
            unsafe { (present.MetalLayer_setProps)(self.layer, &s.props) };
        }
        if s.readback.is_some() {
            arm(gpu, &mut s);
        }
        Ok(())
    }
}

/// Headless: the texture of ours copies go to, at `width` x `height` in the
/// layer format `format`, made again when those change. A present whose
/// format converts writes it from a compute kernel (`shader_written`); a
/// plain one only copies into it.
fn offscreen(
    gpu: &Gpu,
    s: &mut State,
    width: u32,
    height: u32,
    format: u32,
    shader_written: bool,
) -> Handle {
    if let Some((t, w, h, f)) = s.offscreen {
        if (w, h, f) == (width, height, format) {
            return t;
        }
        // SAFETY: our texture, released once; the last copy into it was waited for.
        unsafe { (gpu.wm.NSObject_release)(t) };
        s.offscreen = None;
    }
    use tarpon_metal::{TextureInfo, texture_type, texture_usage};
    let mut usage = texture_usage::SHADER_READ | texture_usage::RENDER_TARGET;
    let tight = textures::usage_tight();
    if shader_written || tight == textures::Tight::Off {
        usage |= texture_usage::SHADER_WRITE;
    } else {
        let verb = if tight == textures::Tight::On {
            "drops"
        } else {
            "would drop"
        };
        eprintln!(
            "tarpon-d3d12: texture usage tight: the swapchain's offscreen: {verb} ShaderWrite \
             (a plain present only copies into it, no shader writes it)"
        );
    }
    let mut info = TextureInfo {
        pixel_format: format,
        width,
        height,
        depth: 1,
        array_length: 1,
        bits: TextureInfo::bits(texture_type::D2, 1, 1, usage),
        options: tarpon_metal::STORAGE_PRIVATE | crate::untracked(),
        ..Default::default()
    };
    // SAFETY: a winemetal call; `info` outlives it.
    let t = unsafe { (gpu.wm.MTLDevice_newTexture)(gpu.device, &mut info) };
    if t != 0 {
        s.offscreen = Some((t, width, height, format));
    }
    t
}

/// Writes `pixels` (a copied present, as `frame` says) into `dir` as a
/// 32-bit top-down BMP, `present-<n>.bmp`.
fn write_bmp(dir: &std::path::Path, frame: &PresentedFrame, pixels: &[u8]) {
    let (w, h) = (frame.width as usize, frame.height as usize);
    let size = w * h * 4;
    let mut file = Vec::with_capacity(54 + size);
    file.extend_from_slice(b"BM");
    file.extend_from_slice(&((54 + size) as u32).to_le_bytes());
    file.extend_from_slice(&[0; 4]);
    file.extend_from_slice(&54u32.to_le_bytes());
    file.extend_from_slice(&40u32.to_le_bytes());
    file.extend_from_slice(&(w as i32).to_le_bytes());
    file.extend_from_slice(&(-(h as i32)).to_le_bytes());
    file.extend_from_slice(&1u16.to_le_bytes());
    file.extend_from_slice(&32u16.to_le_bytes());
    file.extend_from_slice(&[0; 24]);
    let row = frame.bytes_per_row as usize;
    for y in 0..h {
        let line = &pixels[y * row..y * row + row];
        match frame.format {
            layer_format::RGB10A2_UNORM => {
                for p in line.as_chunks::<4>().0 {
                    let v = u32::from_le_bytes(*p);
                    let ch = |shift: u32| (((v >> shift) & 0x3ff) >> 2) as u8;
                    file.extend_from_slice(&[ch(20), ch(10), ch(0), 255]);
                }
            }
            layer_format::RGBA16_FLOAT => {
                for p in line.as_chunks::<8>().0 {
                    let ch = |i: usize| {
                        let linear =
                            half(u16::from_le_bytes([p[2 * i], p[2 * i + 1]])).clamp(0.0, 1.0);
                        // scRGB is linear; the file is sRGB.
                        let srgb = if linear <= 0.003_130_8 {
                            linear * 12.92
                        } else {
                            1.055 * linear.powf(1.0 / 2.4) - 0.055
                        };
                        (srgb * 255.0 + 0.5) as u8
                    };
                    file.extend_from_slice(&[ch(2), ch(1), ch(0), 255]);
                }
            }
            _ => file.extend_from_slice(&line[..w * 4]),
        }
    }
    let path = dir.join(format!("present-{:06}.bmp", frame.present));
    match std::fs::write(&path, file) {
        Ok(()) => {
            tracing::info!(path = %path.display(), black = frame.black == 1, "tarpon-d3d12: present dumped")
        }
        Err(e) => eprintln!("tarpon-d3d12: {}: {e}", path.display()),
    }
}

/// An IEEE half as an `f32`.
fn half(h: u16) -> f32 {
    let (sign, exp, frac) = (
        (h >> 15) as u32,
        ((h >> 10) & 0x1f) as u32,
        (h & 0x3ff) as u32,
    );
    let magnitude = match exp {
        0 => frac as f32 * (1.0 / 16_777_216.0),
        31 => f32::INFINITY,
        e => f32::from_bits(((e + 112) << 23) | (frac << 13)),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// Whether every pixel of `pixels` (in layer format `format`) has no colour.
fn black(pixels: &[u8], format: u32) -> bool {
    match format {
        layer_format::RGBA16_FLOAT => pixels.as_chunks::<8>().0.iter().all(|p| p[..6] == [0; 6]),
        layer_format::RGB10A2_UNORM => pixels
            .as_chunks::<4>()
            .0
            .iter()
            .all(|p| u32::from_le_bytes(*p) & 0x3fff_ffff == 0),
        _ => pixels.as_chunks::<4>().0.iter().all(|p| p[..3] == [0; 3]),
    }
}

/// `present_convert`'s pipeline, made once.
fn convert_pipeline(gpu: &Gpu) -> Option<Handle> {
    static PSO: OnceLock<Option<Handle>> = OnceLock::new();
    *PSO.get_or_init(|| kernels::pipeline(gpu, c"present_convert"))
}

impl Drop for SwapChain {
    fn drop(&mut self) {
        let s = self.state.get_mut().unwrap_or_else(|e| e.into_inner());
        s.buffers.clear();
        if let (Some(r), Some(gpu)) = (s.readback.take(), gpu()) {
            // SAFETY: our buffer, released once.
            unsafe { (gpu.wm.NSObject_release)(r.buffer) };
        }
        if let (Some((t, ..)), Some(gpu)) = (s.offscreen.take(), gpu()) {
            // SAFETY: our texture, released once.
            unsafe { (gpu.wm.NSObject_release)(t) };
        }
        // The native HUD's panel is in this view's window: it goes first.
        crate::hud::detach(std::ptr::from_ref(self) as usize);
        if let Some(present) = Present::get().filter(|_| self.view != 0) {
            // SAFETY: our view, released once; the layer goes with it.
            unsafe { (present.ReleaseMetalView)(self.view) };
        }
        if !self.waitable.is_invalid() {
            // SAFETY: our handle, closed once.
            let _ = unsafe { CloseHandle(self.waitable) };
        }
    }
}

/// Test hook: copies the last presented drawable of `swapchain` (one of
/// ours) into `pixels` (`len` bytes, rows of `bytes_per_row`) and describes
/// it in `frame`. The first call arms the copy for the presents after it
/// and returns `S_FALSE`, as does every call before such a present; a
/// buffer too small gives `E_INVALIDARG` with `frame` filled in.
///
/// # Safety
/// `swapchain` is a live DXGI swap chain; `pixels` is null or writable for
/// `len` bytes; `frame` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponPresentReadback(
    swapchain: *mut c_void,
    pixels: *mut u8,
    len: usize,
    frame: *mut PresentedFrame,
) -> HRESULT {
    // SAFETY: by the caller, a live interface pointer.
    let Some(unknown) = (unsafe { windows_core::IUnknown::from_raw_borrowed(&swapchain) }) else {
        return E_POINTER;
    };
    let Ok(chain) = unknown.cast_object_ref::<SwapChain>() else {
        return E_NOINTERFACE;
    };
    let Some(gpu) = gpu() else { return E_FAIL };
    let mut s = chain.state.lock().unwrap_or_else(|e| e.into_inner());
    if s.readback.is_none() || s.every != 1 {
        s.every = 1;
        arm(gpu, &mut s);
        return if s.readback.is_some() {
            S_FALSE
        } else {
            E_OUTOFMEMORY
        };
    }
    let r = s.readback.as_ref().expect("armed above");
    if !frame.is_null() {
        // SAFETY: by the caller.
        unsafe { frame.write(r.frame) };
    }
    if r.frame.present == 0 {
        return S_FALSE;
    }
    let size = r.frame.bytes_per_row as usize * r.frame.height as usize;
    if !pixels.is_null() {
        if len < size {
            return E_INVALIDARG;
        }
        // SAFETY: `size` bytes of the readback buffer into the caller's.
        unsafe { std::ptr::copy_nonoverlapping(r.cpu, pixels, size) };
    }
    S_OK
}

/// `TarponPresentPace`: from the next present of `swapchain` (one of ours)
/// on, each drawable is shown synced to the display and no sooner than
/// `seconds` after the one before it was shown (Metal's
/// `presentDrawable:afterMinimumDuration:`), whatever the sync interval; 0
/// goes back to the interval's presents, but exactly 0 (default,
/// `TARPON_FG_PACE_EXACT`) shows the picture at once, and a negative value
/// clears the pace. Tarpon's frame
/// generation paces its pictures between the title's with it.
///
/// # Safety
/// `swapchain` is null or a live DXGI swap chain.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponPresentPace(swapchain: *mut c_void, seconds: f64) -> HRESULT {
    // SAFETY: by the caller, a live interface pointer.
    let Some(unknown) = (unsafe { windows_core::IUnknown::from_raw_borrowed(&swapchain) }) else {
        return E_POINTER;
    };
    let Ok(chain) = unknown.cast_object_ref::<SwapChain>() else {
        return E_NOINTERFACE;
    };
    let pace = stored_pace(seconds, fg_pace_exact());
    chain.state.lock().unwrap_or_else(|e| e.into_inner()).pace = pace;
    S_OK
}

/// What a present asks the layer to wait after the one before, seconds:
/// frame generation's pace when it set one, a sync interval over 1, the
/// "show at once" of a pace of exactly 0 (the interpolated picture), else
/// the GPU pacer's period (0 for none).
fn asked_duration(pace: Option<f64>, interval: u32, period: Option<f64>) -> f64 {
    match pace {
        Some(p) if p > 0.0 => p,
        _ if interval > 1 => f64::from(interval) / 60.0,
        Some(_) => 0.0,
        None => period.unwrap_or(0.0),
    }
}

/// The stored pace for a [`TarponPresentPace`] call. A positive pace is
/// that pace. Exactly 0 is "show at once" (`Some(0.0)`) unless `exact` is
/// off (`TARPON_FG_PACE_EXACT=0`), where it clears the pace as it always
/// did. A negative or non-finite value always clears it: frame generation
/// gave none this turn, so the interval and the GPU pacer apply.
fn stored_pace(seconds: f64, exact: bool) -> Option<f64> {
    if seconds.is_finite() && seconds > 0.0 {
        Some(seconds.min(1.0))
    } else if seconds == 0.0 && exact {
        Some(0.0)
    } else {
        None
    }
}

/// `TARPON_FG_PACE_EXACT` (default on; `TARPON_AB` may toggle it per frame):
/// frame generation's pace of 0 means "show at once", not "ask the GPU
/// pacer". `0` restores the old behaviour.
fn fg_pace_exact() -> bool {
    static AB: crate::ab::ValueSwitch = crate::ab::ValueSwitch::new("TARPON_FG_PACE_EXACT");
    let env = u64::from(std::env::var("TARPON_FG_PACE_EXACT").map_or(true, |v| v != "0"));
    AB.get(env) != 0
}

dxgi::no_private_data!(SwapChain_Impl);

impl IDXGIDeviceSubObject_Impl for SwapChain_Impl {
    fn GetDevice(&self, riid: *const GUID, out: *mut *mut c_void) -> windows_core::Result<()> {
        // A D3D12 swap chain's device is the queue it was made for.
        hand_out(self.queue.clone(), riid, out)
    }
}

impl IDXGISwapChain_Impl for SwapChain_Impl {
    fn Present(&self, interval: u32, flags: DXGI_PRESENT) -> HRESULT {
        self.present(interval, flags)
    }
    fn GetBuffer(
        &self,
        index: u32,
        riid: *const GUID,
        out: *mut *mut c_void,
    ) -> windows_core::Result<()> {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let buffer = s
            .buffers
            .get(index as usize)
            .cloned()
            .ok_or(windows_core::Error::from(DXGI_ERROR_INVALID_CALL))?;
        drop(s);
        hand_out(buffer, riid, out)
    }
    fn SetFullscreenState(
        &self,
        _: windows_core::BOOL,
        _: windows_core::Ref<IDXGIOutput>,
    ) -> windows_core::Result<()> {
        // Windowed only: the Mac's full screen is the window's.
        Ok(())
    }
    fn GetFullscreenState(
        &self,
        fullscreen: *mut windows_core::BOOL,
        target: windows_core::OutRef<IDXGIOutput>,
    ) -> windows_core::Result<()> {
        if !fullscreen.is_null() {
            // SAFETY: by the caller.
            unsafe { fullscreen.write(false.into()) };
        }
        let _ = target.write(None);
        Ok(())
    }
    fn GetDesc(&self) -> windows_core::Result<DXGI_SWAP_CHAIN_DESC> {
        let d = self.state.lock().unwrap_or_else(|e| e.into_inner()).desc;
        Ok(DXGI_SWAP_CHAIN_DESC {
            BufferDesc: DXGI_MODE_DESC {
                Width: d.Width,
                Height: d.Height,
                Format: d.Format,
                ..Default::default()
            },
            SampleDesc: d.SampleDesc,
            BufferUsage: d.BufferUsage,
            BufferCount: d.BufferCount,
            OutputWindow: self.hwnd,
            Windowed: true.into(),
            SwapEffect: d.SwapEffect,
            Flags: d.Flags,
        })
    }
    fn ResizeBuffers(
        &self,
        count: u32,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        _: &DXGI_SWAP_CHAIN_FLAG,
    ) -> windows_core::Result<()> {
        self.resize(count, width, height, format)
    }
    fn ResizeTarget(&self, _: *const DXGI_MODE_DESC) -> windows_core::Result<()> {
        Ok(())
    }
    fn GetContainingOutput(&self) -> windows_core::Result<IDXGIOutput> {
        Err(DXGI_ERROR_UNSUPPORTED.into())
    }
    fn GetFrameStatistics(&self, stats: *mut DXGI_FRAME_STATISTICS) -> windows_core::Result<()> {
        // SAFETY: by the caller.
        let stats = unsafe { stats.as_mut() }.ok_or(windows_core::Error::from(E_INVALIDARG))?;
        let presents = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .presents;
        *stats = DXGI_FRAME_STATISTICS {
            PresentCount: presents,
            PresentRefreshCount: presents,
            SyncRefreshCount: presents,
            ..Default::default()
        };
        Ok(())
    }
    fn GetLastPresentCount(&self) -> windows_core::Result<u32> {
        Ok(self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .presents)
    }
}

impl IDXGISwapChain1_Impl for SwapChain_Impl {
    fn GetDesc1(&self) -> windows_core::Result<DXGI_SWAP_CHAIN_DESC1> {
        Ok(self.state.lock().unwrap_or_else(|e| e.into_inner()).desc)
    }
    fn GetFullscreenDesc(&self) -> windows_core::Result<DXGI_SWAP_CHAIN_FULLSCREEN_DESC> {
        Ok(DXGI_SWAP_CHAIN_FULLSCREEN_DESC {
            Windowed: true.into(),
            ..Default::default()
        })
    }
    fn GetHwnd(&self) -> windows_core::Result<HWND> {
        Ok(self.hwnd)
    }
    fn GetCoreWindow(&self, _: *const GUID, _: *mut *mut c_void) -> windows_core::Result<()> {
        Err(DXGI_ERROR_INVALID_CALL.into())
    }
    fn Present1(
        &self,
        interval: u32,
        flags: DXGI_PRESENT,
        _: *const DXGI_PRESENT_PARAMETERS,
    ) -> HRESULT {
        self.present(interval, flags)
    }
    fn IsTemporaryMonoSupported(&self) -> windows_core::BOOL {
        false.into()
    }
    fn GetRestrictToOutput(&self) -> windows_core::Result<IDXGIOutput> {
        Err(DXGI_ERROR_NOT_FOUND.into())
    }
    fn SetBackgroundColor(&self, _: *const DXGI_RGBA) -> windows_core::Result<()> {
        Ok(())
    }
    fn GetBackgroundColor(&self) -> windows_core::Result<DXGI_RGBA> {
        Ok(DXGI_RGBA::default())
    }
    fn SetRotation(&self, rotation: DXGI_MODE_ROTATION) -> windows_core::Result<()> {
        if rotation == DXGI_MODE_ROTATION_IDENTITY || rotation == DXGI_MODE_ROTATION_UNSPECIFIED {
            Ok(())
        } else {
            Err(DXGI_ERROR_UNSUPPORTED.into())
        }
    }
    fn GetRotation(&self) -> windows_core::Result<DXGI_MODE_ROTATION> {
        Ok(DXGI_MODE_ROTATION_IDENTITY)
    }
}

impl IDXGISwapChain2_Impl for SwapChain_Impl {
    fn SetSourceSize(&self, width: u32, height: u32) -> windows_core::Result<()> {
        let d = self.state.lock().unwrap_or_else(|e| e.into_inner()).desc;
        if width == 0 || height == 0 || width > d.Width || height > d.Height {
            return Err(DXGI_ERROR_INVALID_CALL.into());
        }
        stub("IDXGISwapChain2::SetSourceSize (the whole buffer is shown)");
        Ok(())
    }
    fn GetSourceSize(&self, width: *mut u32, height: *mut u32) -> windows_core::Result<()> {
        let d = self.state.lock().unwrap_or_else(|e| e.into_inner()).desc;
        // SAFETY: by the caller.
        unsafe {
            if let Some(w) = width.as_mut() {
                *w = d.Width;
            }
            if let Some(h) = height.as_mut() {
                *h = d.Height;
            }
        }
        Ok(())
    }
    fn SetMaximumFrameLatency(&self, latency: u32) -> windows_core::Result<()> {
        if !(1..=16).contains(&latency) {
            return Err(DXGI_ERROR_INVALID_CALL.into());
        }
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.waitable.is_invalid() && latency > s.latency {
            // SAFETY: our semaphore.
            let _ = unsafe { ReleaseSemaphore(self.waitable, (latency - s.latency) as i32, None) };
        }
        s.latency = latency;
        Ok(())
    }
    fn GetMaximumFrameLatency(&self) -> windows_core::Result<u32> {
        Ok(self.state.lock().unwrap_or_else(|e| e.into_inner()).latency)
    }
    fn GetFrameLatencyWaitableObject(&self) -> HANDLE {
        if self.waitable.is_invalid() {
            return HANDLE::default();
        }
        // The caller closes what it gets, as with DXGI's: a handle of its own.
        let mut own = HANDLE::default();
        // SAFETY: our semaphore, duplicated within this process.
        let _ = unsafe {
            let process = GetCurrentProcess();
            DuplicateHandle(
                process,
                self.waitable,
                process,
                &mut own,
                0,
                false,
                DUPLICATE_SAME_ACCESS,
            )
        };
        own
    }
    fn SetMatrixTransform(&self, _: *const DXGI_MATRIX_3X2_F) -> windows_core::Result<()> {
        Err(DXGI_ERROR_INVALID_CALL.into())
    }
    fn GetMatrixTransform(&self, _: *mut DXGI_MATRIX_3X2_F) -> windows_core::Result<()> {
        Err(DXGI_ERROR_INVALID_CALL.into())
    }
}

impl IDXGISwapChain3_Impl for SwapChain_Impl {
    fn GetCurrentBackBufferIndex(&self) -> u32 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).index
    }
    fn CheckColorSpaceSupport(&self, space: DXGI_COLOR_SPACE_TYPE) -> windows_core::Result<u32> {
        let format = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .desc
            .Format;
        let fits = match space {
            DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709 => true,
            DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020
            | DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P2020 => {
                format == DXGI_FORMAT_R10G10B10A2_UNORM || format == DXGI_FORMAT_R16G16B16A16_FLOAT
            }
            DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709 => format == DXGI_FORMAT_R16G16B16A16_FLOAT,
            _ => false,
        };
        let shown = dxgi::color_space(space)
            .zip(Present::get())
            .is_some_and(|(cs, p)| {
                // SAFETY: a plain query.
                unsafe { (p.CGColorSpace_checkColorSpaceSupported)(cs) }
            });
        Ok(if fits && shown {
            DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32
        } else {
            0
        })
    }
    fn SetColorSpace1(&self, space: DXGI_COLOR_SPACE_TYPE) -> windows_core::Result<()> {
        if self.CheckColorSpaceSupport(space)? == 0 {
            return Err(DXGI_ERROR_UNSUPPORTED.into());
        }
        let (cs, present) = dxgi::color_space(space)
            .zip(Present::get())
            .ok_or(windows_core::Error::from(DXGI_ERROR_UNSUPPORTED))?;
        // SAFETY: our layer.
        if !unsafe { (present.MetalLayer_setColorSpace)(self.layer, cs) } {
            return Err(DXGI_ERROR_UNSUPPORTED.into());
        }
        tracing::info!(space = space.0, "tarpon-d3d12: swap chain colour space");
        Ok(())
    }
    fn ResizeBuffers1(
        &self,
        count: u32,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        _: &DXGI_SWAP_CHAIN_FLAG,
        _: *const u32,
        _: *const Option<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        self.resize(count, width, height, format)
    }
}

impl IDXGISwapChain4_Impl for SwapChain_Impl {
    fn SetHDRMetaData(
        &self,
        _: DXGI_HDR_METADATA_TYPE,
        _: u32,
        _: *const c_void,
    ) -> windows_core::Result<()> {
        // The layer tone-maps to the display's own range (extended range is
        // on for PQ and scRGB): mastering metadata changes nothing there.
        Ok(())
    }
}

#[cfg(test)]
mod pace_tests {
    use super::{asked_duration, stored_pace};

    /// The GPU pacer's ask in free mode at a clamped 250 ms frame time and
    /// 90 % share (vsum-load: "at least 225.0 ms apart").
    const PACER: Option<f64> = Some(0.225);

    #[test]
    fn the_interpolated_present_asks_zero_and_is_not_delayed_by_the_pacer_period() {
        let pace = stored_pace(0.0, true);
        assert_eq!(pace, Some(0.0));
        assert_eq!(asked_duration(pace, 1, PACER), 0.0);
        assert_eq!(asked_duration(pace, 1, None), 0.0);
    }

    #[test]
    fn the_real_present_asks_the_half_frame_pace() {
        let pace = stored_pace(0.126, true);
        assert_eq!(pace, Some(0.126));
        assert_eq!(asked_duration(pace, 0, PACER), 0.126);
        // Capped at a second as before.
        assert_eq!(stored_pace(5.0, true), Some(1.0));
    }

    #[test]
    fn pacing_without_frame_generation_is_unchanged() {
        assert_eq!(asked_duration(None, 1, PACER), 0.225);
        assert_eq!(asked_duration(None, 1, None), 0.0);
        assert_eq!(asked_duration(None, 2, PACER), 2.0 / 60.0);
        // Frame generation gave none this turn (negative): the pacer applies.
        assert_eq!(stored_pace(-1.0, true), None);
        assert_eq!(stored_pace(f64::NAN, true), None);
        assert_eq!(asked_duration(stored_pace(-1.0, true), 1, PACER), 0.225);
    }

    #[test]
    fn fg_pace_exact_off_gives_the_old_behaviour() {
        // Old: 0 cleared the pace and the pacer's period applied.
        let pace = stored_pace(0.0, false);
        assert_eq!(pace, None);
        assert_eq!(asked_duration(pace, 1, PACER), 0.225);
        // Positive paces and negatives are the same either way.
        assert_eq!(stored_pace(0.126, false), Some(0.126));
        assert_eq!(stored_pace(-1.0, false), None);
    }
}
