//! Presentation on Tarpon's D3D12 on Metal (#221), as Tarpon presents:
//! a window, a device and queue from `d3d12.dll`, a factory from
//! `dxgi.dll`, `CreateSwapChainForHwnd` on the queue, back buffers written
//! by command lists, `Present`, and the drawable read back through
//! `d3d12.dll`'s test hook (`TarponPresentReadback`).
//!
//! Needs this checkout's `d3d12.dll` and `dxgi.dll` beside the test, a Wine
//! with winemetal and tarponmsc, and both DLLs loaded as native, which
//! `tools/macos/test-metal.sh` arranges:
//!
//! ```sh
//! tools/macos/test-metal.sh tarpon-dxgi --test present
//! ```
//!
//! Elsewhere (D3DMetal's DLLs, Windows) every test says so and passes;
//! `TARPON_METAL_REQUIRED=1` makes that a failure.

#![cfg(windows)]

use std::ffi::c_void;
use std::sync::Mutex;

use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::*;
use windows::Win32::System::Threading::WaitForSingleObject;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows_core::{HRESULT, Interface, s, w};

/// `tarpon_d3d12::swapchain::PresentedFrame`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct PresentedFrame {
    width: u32,
    height: u32,
    format: u32,
    bytes_per_row: u32,
    present: u32,
    black: u32,
    min_duration_us: u32,
}

type Readback =
    unsafe extern "system" fn(*mut c_void, *mut u8, usize, *mut PresentedFrame) -> HRESULT;

/// `MTLPixelFormat`s of the drawables.
const BGRA8: u32 = 80;
const RGB10A2: u32 = 90;
const RGBA16F: u32 = 115;

/// One window and one GPU at a time.
static SERIAL: Mutex<()> = Mutex::new(());

struct Gpu {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    rtvs: ID3D12DescriptorHeap,
    readback: Readback,
    hwnd: HWND,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // SAFETY: our window.
        let _ = unsafe { DestroyWindow(self.hwnd) };
    }
}

extern "system" fn window_proc(hwnd: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    // SAFETY: the arguments Windows passed.
    unsafe { DefWindowProcW(hwnd, message, w, l) }
}

/// Lets the window's messages through, as a title's message loop does.
fn pump() {
    let mut msg = MSG::default();
    // SAFETY: plain message calls on this thread's queue.
    unsafe {
        while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
}

/// Our D3D12 and DXGI, or `None` (said why) where they are not loaded.
fn gpu() -> Option<Gpu> {
    // SAFETY: plain module queries.
    let readback = unsafe {
        GetModuleHandleA(s!("d3d12.dll"))
            .ok()
            .and_then(|m| GetProcAddress(m, s!("TarponPresentReadback")))
    };
    let Some(readback) = readback else {
        let why = "d3d12.dll is not tarpon-d3d12's (build it and run with WINEDLLOVERRIDES=\"d3d12,dxgi=n\")";
        assert!(std::env::var("TARPON_METAL_REQUIRED").is_err(), "{why}");
        eprintln!("{why}: skipped");
        return None;
    };
    // SAFETY: the export has `Readback`'s signature (tarpon_d3d12::swapchain).
    let readback =
        unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, Readback>(readback) };
    // SAFETY: plain object creation.
    unsafe {
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("a device");
        let device = device.expect("a device");
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None::<&ID3D12PipelineState>,
            )
            .expect("a list");
        list.Close().expect("closed");
        let rtvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 4,
                ..Default::default()
            })
            .expect("an RTV heap");
        let instance = GetModuleHandleW(None).expect("this module");
        let class = w!("tarpon-present-test");
        RegisterClassW(&WNDCLASSW {
            lpfnWndProc: Some(window_proc),
            hInstance: HINSTANCE(instance.0),
            lpszClassName: class,
            ..Default::default()
        });
        let hwnd = CreateWindowExW(
            WS_EX_NOACTIVATE,
            class,
            w!("tarpon-d3d12 present test"),
            WS_OVERLAPPEDWINDOW,
            40,
            40,
            200,
            150,
            None,
            None,
            Some(HINSTANCE(instance.0)),
            None,
        )
        .expect("a window");
        let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
        pump();
        Some(Gpu {
            device,
            queue,
            allocator,
            list,
            rtvs,
            readback,
            hwnd,
        })
    }
}

fn factory() -> IDXGIFactory4 {
    // SAFETY: plain object creation.
    unsafe { CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) }.expect("our factory")
}

fn swap_chain(
    gpu: &Gpu,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    flags: u32,
) -> IDXGISwapChain3 {
    let desc = DXGI_SWAP_CHAIN_DESC1 {
        Width: width,
        Height: height,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        BufferCount: 2,
        SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        Flags: flags,
        ..Default::default()
    };
    // SAFETY: our queue and window; as Tarpon makes its swap chain.
    unsafe {
        let factory: IDXGIFactory2 = factory().cast().expect("IDXGIFactory2");
        factory
            .CreateSwapChainForHwnd(&gpu.queue, gpu.hwnd, &desc, None, None)
            .and_then(|c| c.cast::<IDXGISwapChain3>())
            .expect("a swap chain on our queue")
    }
}

impl Gpu {
    /// Records `record` into the list, runs it and waits (the queue waits).
    fn run(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: our list and queue; every submission was waited for.
        unsafe {
            self.allocator.Reset().expect("reset");
            self.list
                .Reset(&self.allocator, None::<&ID3D12PipelineState>)
                .expect("reset");
            record(&self.list);
            self.list.Close().expect("closed");
            self.queue
                .ExecuteCommandLists(&[Some(self.list.cast().expect("a command list"))]);
        }
    }

    /// Clears `target` to `color` through a render-target view.
    fn clear(&self, target: &ID3D12Resource, color: [f32; 4]) {
        // SAFETY: our heap and a live resource.
        unsafe {
            let rtv = self.rtvs.GetCPUDescriptorHandleForHeapStart();
            self.device.CreateRenderTargetView(target, None, rtv);
            self.run(|list| {
                list.ResourceBarrier(&[transition(
                    target,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
                list.ClearRenderTargetView(rtv, &color, None);
                list.ResourceBarrier(&[transition(
                    target,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_PRESENT,
                )]);
            });
        }
    }

    /// Clears the current back buffer of `chain` to `color` and presents it.
    fn clear_and_present(&self, chain: &IDXGISwapChain3, color: [f32; 4]) {
        // SAFETY: our swap chain.
        unsafe {
            let back: ID3D12Resource = chain
                .GetBuffer(chain.GetCurrentBackBufferIndex())
                .expect("a back buffer");
            self.clear(&back, color);
            chain.Present(0, DXGI_PRESENT(0)).ok().expect("presented");
        }
        pump();
    }

    /// The last presented drawable of `chain`: its description and pixels.
    fn presented(&self, chain: &IDXGISwapChain3) -> (PresentedFrame, Vec<u8>) {
        let mut frame = PresentedFrame::default();
        // SAFETY: our swap chain and a frame to fill.
        let hr = unsafe { (self.readback)(chain.as_raw(), std::ptr::null_mut(), 0, &mut frame) };
        assert!(hr.is_ok(), "readback: {hr:?}");
        let mut pixels = vec![0u8; (frame.bytes_per_row * frame.height) as usize];
        // SAFETY: as above, into a buffer of the size the frame says.
        let hr = unsafe {
            (self.readback)(
                chain.as_raw(),
                pixels.as_mut_ptr(),
                pixels.len(),
                &mut frame,
            )
        };
        assert_eq!(hr, S_OK, "a presented frame to read back");
        (frame, pixels)
    }

    /// Arms the readback of `chain`'s presents.
    fn arm(&self, chain: &IDXGISwapChain3) {
        // SAFETY: our swap chain.
        let hr = unsafe {
            (self.readback)(
                chain.as_raw(),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(hr, S_FALSE, "armed");
    }
}

fn transition(
    r: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: borrowed for the barrier's lifetime, as windows-rs samples do.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
    }
}

/// Every pixel of `pixels` is `expected`.
fn all(pixels: &[u8], expected: &[u8]) -> bool {
    pixels.chunks_exact(expected.len()).all(|p| p == expected)
}

#[test]
fn the_factory_names_the_device_adapter() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    // SAFETY: plain DXGI queries, as Tarpon's host makes them.
    unsafe {
        let luid = gpu.device.GetAdapterLuid();
        let adapter: IDXGIAdapter3 = factory()
            .EnumAdapterByLuid(luid)
            .expect("the device's adapter by LUID");
        let desc = adapter.GetDesc1().expect("a description");
        let name = String::from_utf16_lossy(&desc.Description);
        assert!(name.starts_with("Apple"), "adapter {name}");
        assert_eq!(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32, 0);
        assert!(
            desc.DedicatedVideoMemory > 0,
            "video memory, as tarpon-shader's hardware adapter wants"
        );
        let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        adapter
            .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
            .expect("video memory info");
        assert!(info.Budget > 0, "{info:?}");
        assert!(
            factory().EnumWarpAdapter::<IDXGIAdapter>().is_err(),
            "no WARP on a Mac"
        );
    }
}

#[test]
fn cleared_back_buffers_are_presented_frame_after_frame() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    // RGBA8 has no layer format: these frames go through the compute pass.
    let chain = swap_chain(&gpu, 64, 48, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
    gpu.arm(&chain);
    let colors: [([f32; 4], [u8; 4]); 4] = [
        ([1.0, 0.2, 0.6, 1.0], [153, 51, 255, 255]),
        ([0.0, 1.0, 0.0, 1.0], [0, 255, 0, 255]),
        ([0.2, 0.0, 1.0, 1.0], [255, 0, 51, 255]),
        ([0.0, 0.0, 0.0, 1.0], [0, 0, 0, 255]),
    ];
    for (n, (color, bgra)) in colors.into_iter().enumerate() {
        // SAFETY: our swap chain.
        let index = unsafe { chain.GetCurrentBackBufferIndex() };
        assert_eq!(index, n as u32 % 2, "the buffers take turns");
        gpu.clear_and_present(&chain, color);
        let (frame, pixels) = gpu.presented(&chain);
        assert_eq!((frame.width, frame.height, frame.format), (64, 48, BGRA8));
        assert_eq!(frame.present, n as u32 + 1);
        assert!(
            all(&pixels, &bgra),
            "frame {n}: {:?} where {bgra:?} was cleared",
            &pixels[..4]
        );
        assert_eq!(
            frame.black == 1,
            bgra[..3] == [0, 0, 0],
            "frame {n}'s black flag"
        );
    }
    // SAFETY: our swap chain.
    assert_eq!(unsafe { chain.GetLastPresentCount() }.expect("a count"), 4);
}

/// The native HUD (`TARPON_HUD=native`): nothing happens until the host
/// speaks (`TarponHudFacts`), then the Mac side puts its panel over the
/// window (`TarponHudStatus` says 1 once it is up), and the panel goes when
/// the host turns it off. Needs the Wine's tarponmsc to have the HUD call
/// (unix call 16): status 2 means it has not.
#[test]
fn the_native_hud_panel_comes_up_over_the_window_and_goes_when_turned_off() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    type Facts = unsafe extern "system" fn(u32, u64, u32, u32);
    type Status = unsafe extern "system" fn() -> u32;
    // SAFETY: plain module queries; the exports have these signatures.
    let (facts, status): (Facts, Status) = unsafe {
        let module = GetModuleHandleA(s!("d3d12.dll")).expect("our d3d12.dll");
        (
            std::mem::transmute::<unsafe extern "system" fn() -> isize, Facts>(
                GetProcAddress(module, s!("TarponHudFacts")).expect("TarponHudFacts"),
            ),
            std::mem::transmute::<unsafe extern "system" fn() -> isize, Status>(
                GetProcAddress(module, s!("TarponHudStatus")).expect("TarponHudStatus"),
            ),
        )
    };
    let chain = swap_chain(&gpu, 64, 48, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
    let present_for = |millis: u64| {
        let until = std::time::Instant::now() + std::time::Duration::from_millis(millis);
        while std::time::Instant::now() < until {
            gpu.clear_and_present(&chain, [0.1, 0.4, 0.2, 1.0]);
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
    };
    let wait_for = |want: u32| {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(15);
        loop {
            gpu.clear_and_present(&chain, [0.1, 0.4, 0.2, 1.0]);
            std::thread::sleep(std::time::Duration::from_millis(40));
            // SAFETY: a relaxed load.
            let now = unsafe { status() };
            assert_ne!(
                now, 2,
                "the panel cannot be: tarponmsc has no HUD call, or no window"
            );
            if now == want || std::time::Instant::now() > until {
                return now;
            }
        }
    };
    // The host has not spoken (or has just said no): no panel.
    // SAFETY: relaxed stores.
    unsafe { facts(0, 0, 0, 0) };
    present_for(600);
    // SAFETY: a relaxed load.
    assert_eq!(unsafe { status() }, 0, "no panel before the host speaks");
    // SAFETY: relaxed stores.
    unsafe { facts(1, 0, 1, 1) };
    assert_eq!(wait_for(1), 1, "the panel comes up");
    // The menu's corner and detail: a change takes the panel down and puts
    // it up again with them (the call is absent from an older d3d12.dll).
    // SAFETY: plain module query; the export has this signature.
    let options: Option<unsafe extern "system" fn(u32, u32)> = unsafe {
        let module = GetModuleHandleA(s!("d3d12.dll")).expect("our d3d12.dll");
        GetProcAddress(module, s!("TarponHudOptions"))
            .map(|f| std::mem::transmute::<unsafe extern "system" fn() -> isize, _>(f))
    };
    let options = options.expect("TarponHudOptions");
    // SAFETY: relaxed stores.
    unsafe { options(0, 0) };
    present_for(600);
    assert_eq!(wait_for(1), 1, "up with the host's first options");
    // SAFETY: relaxed stores.
    unsafe { options(3, 1) };
    assert_eq!(wait_for(0), 0, "the panel goes down for new options");
    assert_eq!(wait_for(1), 1, "and comes up again with them");
    // SAFETY: relaxed stores.
    unsafe { facts(0, 0, 0, 0) };
    assert_eq!(wait_for(0), 0, "the panel goes when the HUD is off");
    // SAFETY: relaxed stores.
    unsafe { facts(1, 0, 0, 0) };
    assert_eq!(wait_for(1), 1, "and comes again");
    drop(chain);
}

/// The native HUD is no work in the game's frame: the same presents make the
/// same encoders and command buffers whether the panel is up or not, and take
/// no more CPU on the presenting thread than a few tens of microseconds.
#[test]
fn the_native_hud_adds_no_encoders_or_command_buffers_to_the_present_path() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    type Facts = unsafe extern "system" fn(u32, u64, u32, u32);
    type Status = unsafe extern "system" fn() -> u32;
    type Totals = unsafe extern "system" fn(*mut u64);
    // SAFETY: plain module queries; the exports have these signatures.
    let (facts, status, totals) = unsafe {
        let module = GetModuleHandleA(s!("d3d12.dll")).expect("our d3d12.dll");
        let raw = |name| GetProcAddress(module, name).expect("an export");
        (
            std::mem::transmute::<unsafe extern "system" fn() -> isize, Facts>(raw(s!(
                "TarponHudFacts"
            ))),
            std::mem::transmute::<unsafe extern "system" fn() -> isize, Status>(raw(s!(
                "TarponHudStatus"
            ))),
            std::mem::transmute::<unsafe extern "system" fn() -> isize, Totals>(raw(s!(
                "TarponEncoderTotals"
            ))),
        )
    };
    let chain = swap_chain(&gpu, 64, 48, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
    let read = || {
        let mut t = [0u64; 6];
        // SAFETY: room for six.
        unsafe { totals(t.as_mut_ptr()) };
        t
    };
    const N: u32 = 150;
    // Frames on this thread: encoders and command buffers per present, and
    // the time `Present` takes on it.
    let run = || {
        let before = read();
        let mut present = std::time::Duration::ZERO;
        for _ in 0..N {
            gpu.clear_and_present(&chain, [0.3, 0.2, 0.5, 1.0]);
            std::thread::sleep(std::time::Duration::from_millis(5));
            let t = std::time::Instant::now();
            // SAFETY: our swap chain.
            unsafe { chain.Present(0, DXGI_PRESENT(0)).ok().expect("presented") };
            present += t.elapsed();
        }
        let after = read();
        let presents = (after[5] - before[5]) as f64;
        let per = std::array::from_fn::<f64, 4, _>(|i| (after[i] - before[i]) as f64 / presents);
        let hud_us = (after[4] - before[4]) as f64 / 1e3 / presents;
        (per, present.as_secs_f64() * 1e3 / f64::from(N), hud_us)
    };
    let panel = |on: bool| {
        // SAFETY: relaxed stores.
        unsafe { facts(u32::from(on), 0, 1, 1) };
        let until = std::time::Instant::now() + std::time::Duration::from_secs(15);
        // SAFETY: a relaxed load.
        while (unsafe { status() } == 1) != on && std::time::Instant::now() < until {
            gpu.clear_and_present(&chain, [0.3, 0.2, 0.5, 1.0]);
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        // SAFETY: a relaxed load.
        let up = unsafe { status() } == 1;
        assert_eq!(up, on, "the panel is {}", if on { "up" } else { "down" });
    };
    panel(false);
    run(); // warm up
    // Off, on, off, on: the display's cadence moves the present times about.
    let mut rounds = Vec::new();
    for on in [false, true, false, true] {
        panel(on);
        rounds.push((on, run()));
    }
    for (on, (per, ms, hud_us)) in &rounds {
        eprintln!(
            "panel {}: per present render/compute/blit encoders, command buffers {per:.3?}; \
             Present() {ms:.3} ms; the HUD's own CPU {hud_us:.2} us a present",
            if *on { "up" } else { "down" }
        );
    }
    let (_, (base, ..)) = rounds[0];
    for (_, (per, _, hud_us)) in &rounds {
        for i in 0..4 {
            assert!(
                (per[i] - base[i]).abs() < 0.01,
                "counter {i}: {} against {}",
                per[i],
                base[i]
            );
        }
        assert!(
            *hud_us < 100.0,
            "the HUD takes {hud_us} us a present on the frame's thread"
        );
    }
    drop(chain);
}

/// Presents whose result nothing reads: with
/// `TARPON_D3D12_PRESENT_NO_WAIT=1` (run this file with it set) they
/// return once committed and the next present reads how each ended. Frames
/// presented that way still count and show, and the next present read back
/// (which waits) holds the right picture.
#[test]
fn presents_not_waited_for_still_show_and_count() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let chain = swap_chain(&gpu, 64, 48, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
    for _ in 0..6 {
        gpu.clear_and_present(&chain, [0.2, 0.0, 1.0, 1.0]);
    }
    gpu.arm(&chain);
    gpu.clear_and_present(&chain, [0.0, 1.0, 0.0, 1.0]);
    let (frame, pixels) = gpu.presented(&chain);
    assert_eq!(frame.present, 7);
    assert!(all(&pixels, &[0, 255, 0, 255]), "{:?}", &pixels[..4]);
    // SAFETY: our swap chain.
    assert_eq!(unsafe { chain.GetLastPresentCount() }.expect("a count"), 7);
}

#[test]
fn a_copied_picture_is_presented_as_tarpon_presents() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let chain = swap_chain(&gpu, 32, 32, DXGI_FORMAT_B8G8R8A8_UNORM, 0);
    gpu.arm(&chain);
    // A picture of its own, copied into the back buffer with CopyResource
    // (host.rs's present), so BGRA8 is one blit to the drawable.
    // SAFETY: plain object creation and recording on our list.
    unsafe {
        let mut picture: Option<ID3D12Resource> = None;
        gpu.device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_DEFAULT,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: 32,
                    Height: 32,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_PRESENT,
                None,
                &mut picture,
            )
            .expect("a picture");
        let picture = picture.expect("a picture");
        gpu.clear(&picture, [0.2, 0.6, 1.0, 1.0]);
        let back: ID3D12Resource = chain
            .GetBuffer(chain.GetCurrentBackBufferIndex())
            .expect("a back buffer");
        gpu.run(|list| list.CopyResource(&back, &picture));
        chain
            .Present(1, DXGI_PRESENT(0))
            .ok()
            .expect("presented with vsync");
    }
    let (frame, pixels) = gpu.presented(&chain);
    assert_eq!((frame.width, frame.height, frame.format), (32, 32, BGRA8));
    assert!(all(&pixels, &[255, 153, 51, 255]), "{:?}", &pixels[..4]);
}

#[test]
fn resizing_changes_size_and_format_and_hdr10_presents() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let chain = swap_chain(&gpu, 64, 48, DXGI_FORMAT_B8G8R8A8_UNORM, 0);
    gpu.arm(&chain);
    gpu.clear_and_present(&chain, [1.0, 0.0, 0.0, 1.0]);
    // SAFETY: no back buffer is held; every submission was waited for.
    unsafe {
        chain
            .ResizeBuffers(2, 96, 40, DXGI_FORMAT_UNKNOWN, DXGI_SWAP_CHAIN_FLAG(0))
            .expect("resized");
        let desc = chain.GetDesc1().expect("a description");
        assert_eq!(
            (desc.Width, desc.Height, desc.Format),
            (96, 40, DXGI_FORMAT_B8G8R8A8_UNORM)
        );
        assert_eq!(chain.GetCurrentBackBufferIndex(), 0);
        let back: ID3D12Resource = chain.GetBuffer(1).expect("a back buffer");
        let d = back.GetDesc();
        assert_eq!((d.Width, d.Height), (96, 40));
    }
    gpu.clear_and_present(&chain, [0.0, 0.2, 1.0, 1.0]);
    let (frame, pixels) = gpu.presented(&chain);
    assert_eq!((frame.width, frame.height), (96, 40));
    assert!(all(&pixels, &[255, 51, 0, 255]), "{:?}", &pixels[..4]);

    // HDR10, as the title's plane 0 of the HDR10/SDR pair (#826) is shown:
    // R10G10B10A2 buffers in BT.2020 with PQ.
    // SAFETY: as above.
    unsafe {
        chain
            .ResizeBuffers(
                0,
                0,
                0,
                DXGI_FORMAT_R10G10B10A2_UNORM,
                DXGI_SWAP_CHAIN_FLAG(0),
            )
            .expect("resized to HDR10's format");
        let desc = chain.GetDesc1().expect("a description");
        assert_eq!(desc.Format, DXGI_FORMAT_R10G10B10A2_UNORM);
        let mut client = RECT::default();
        GetClientRect(gpu.hwnd, &mut client).expect("the client area");
        assert_eq!(
            (desc.Width, desc.Height),
            (client.right as u32, client.bottom as u32),
            "0 x 0 is the window's size"
        );
        let pq = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
        let support = chain.CheckColorSpaceSupport(pq).expect("a support query");
        assert_ne!(
            support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32,
            0,
            "HDR10 presents"
        );
        chain.SetColorSpace1(pq).expect("HDR10's colour space");
        let sdr_only = chain
            .CheckColorSpaceSupport(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709)
            .expect("a query");
        assert_eq!(sdr_only, 0, "scRGB needs float buffers");
        chain
            .ResizeBuffers(0, 48, 32, DXGI_FORMAT_UNKNOWN, DXGI_SWAP_CHAIN_FLAG(0))
            .expect("resized");
    }
    gpu.clear_and_present(&chain, [1.0, 0.0, 0.0, 1.0]);
    let (frame, pixels) = gpu.presented(&chain);
    assert_eq!((frame.width, frame.height, frame.format), (48, 32, RGB10A2));
    assert!(
        all(&pixels, &0xC000_03FFu32.to_le_bytes()),
        "{:?}",
        &pixels[..4]
    );
    assert_eq!(frame.black, 0);

    // scRGB on half floats at the same size, back to sRGB after.
    // SAFETY: as above.
    unsafe {
        chain
            .ResizeBuffers(
                0,
                48,
                32,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
                DXGI_SWAP_CHAIN_FLAG(0),
            )
            .expect("resized to half floats");
        chain
            .SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709)
            .expect("scRGB");
    }
    gpu.clear_and_present(&chain, [0.5, 0.25, 1.0, 1.0]);
    let (frame, pixels) = gpu.presented(&chain);
    assert_eq!((frame.width, frame.height, frame.format), (48, 32, RGBA16F));
    let half: Vec<u8> = [0x3800u16, 0x3400, 0x3C00, 0x3C00]
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect();
    assert!(all(&pixels, &half), "{:?}", &pixels[..8]);
    // SAFETY: as above.
    unsafe { chain.SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709) }.expect("back to sRGB");
}

#[test]
fn the_frame_latency_object_lets_every_frame_through() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let flag = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0 as u32;
    let chain = swap_chain(&gpu, 32, 32, DXGI_FORMAT_B8G8R8A8_UNORM, flag);
    // SAFETY: our swap chain and its semaphore.
    unsafe {
        let chain2: IDXGISwapChain2 = chain.cast().expect("IDXGISwapChain2");
        chain2
            .SetMaximumFrameLatency(1)
            .expect("a latency of one frame");
        assert_eq!(chain2.GetMaximumFrameLatency().expect("the latency"), 1);
        let waitable = chain2.GetFrameLatencyWaitableObject();
        assert!(!waitable.is_invalid(), "a waitable object");
        // Each frame waits as a title's loop does, then renders and presents.
        for n in 0..6 {
            assert_eq!(
                WaitForSingleObject(waitable, 2000),
                WAIT_OBJECT_0,
                "frame {n} let through"
            );
            gpu.clear_and_present(&chain, [0.0, 0.0, 1.0, 1.0]);
        }
        assert_eq!(chain.GetLastPresentCount().expect("a count"), 6);
        // The handle is the caller's to close, as DXGI's is.
        let _ = CloseHandle(waitable);
    }
}

#[test]
fn every_nth_present_is_dumped_as_a_bitmap() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("tarpon-present-dumps-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // SAFETY: the tests run one at a time (`SERIAL`), and the swap chain
    // reads these as it is made.
    unsafe {
        std::env::set_var("TARPON_METAL_DUMP_EVERY", "2");
        std::env::set_var("TARPON_METAL_DUMP_DIR", &dir);
    }
    let chain = swap_chain(&gpu, 40, 24, DXGI_FORMAT_R8G8B8A8_UNORM, 0);
    // SAFETY: as above.
    unsafe {
        std::env::remove_var("TARPON_METAL_DUMP_EVERY");
        std::env::remove_var("TARPON_METAL_DUMP_DIR");
    }
    for n in 0..4 {
        let color = if n % 2 == 0 {
            [0.0, 0.0, 1.0, 1.0]
        } else {
            [1.0, 0.2, 0.0, 1.0]
        };
        gpu.clear_and_present(&chain, color);
    }
    let mut dumped: Vec<_> = std::fs::read_dir(&dir)
        .expect("the dump folder")
        .map(|e| {
            e.expect("an entry")
                .file_name()
                .into_string()
                .expect("a name")
        })
        .collect();
    dumped.sort();
    assert_eq!(dumped, ["present-000002.bmp", "present-000004.bmp"]);
    let bmp = std::fs::read(dir.join("present-000004.bmp")).expect("the dump");
    assert_eq!(bmp.len(), 54 + 40 * 24 * 4);
    assert_eq!(&bmp[..2], b"BM");
    // Top-down BGRA: the fourth present was cleared to (1, 0.2, 0, 1).
    assert!(all(&bmp[54..], &[0, 51, 255, 255]), "{:?}", &bmp[54..58]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// `tarpon_d3d12::swapchain::TarponPresentPace`.
type Pace = unsafe extern "system" fn(*mut c_void, f64) -> HRESULT;

/// D3D12 objects handed to a second thread: they are free-threaded.
struct Shared<T>(T);
// SAFETY: as said.
unsafe impl<T> Send for Shared<T> {}

/// A queue's work waited for through a fence of its own.
struct Waited {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
}

impl Waited {
    fn new(device: &ID3D12Device, queue: Option<ID3D12CommandQueue>) -> Waited {
        // SAFETY: plain object creation.
        unsafe {
            let queue = queue.unwrap_or_else(|| {
                device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
                    .expect("a queue")
            });
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .expect("an allocator");
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &allocator,
                    None::<&ID3D12PipelineState>,
                )
                .expect("a list");
            list.Close().expect("closed");
            let fence: ID3D12Fence = device
                .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                .expect("a fence");
            Waited {
                queue,
                allocator,
                list,
                fence,
                value: 0,
            }
        }
    }

    /// Records and submits; how long `ExecuteCommandLists` took and how
    /// long it was from before it until the GPU had run the work.
    fn run(
        &mut self,
        record: impl FnOnce(&ID3D12GraphicsCommandList),
    ) -> (std::time::Duration, std::time::Duration) {
        // SAFETY: our list, queue and fence; the last submission was waited for.
        unsafe {
            self.allocator.Reset().expect("reset");
            self.list
                .Reset(&self.allocator, None::<&ID3D12PipelineState>)
                .expect("reset");
            record(&self.list);
            self.list.Close().expect("closed");
            self.value += 1;
            let started = std::time::Instant::now();
            self.queue
                .ExecuteCommandLists(&[Some(self.list.cast().expect("a command list"))]);
            let executed = started.elapsed();
            self.queue
                .Signal(&self.fence, self.value)
                .expect("a signal");
            while self.fence.GetCompletedValue() < self.value {
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(5),
                    "the work did not finish"
                );
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
            (executed, started.elapsed())
        }
    }
}

/// A present that waits for a drawable holds no submission
/// (`TARPON_D3D12_PRESENT_UNLOCKED=1`): one thread submits work every
/// 10 ms on the swap chain's queue, as the submit worker does with a
/// frame's work (`TARPON_ASYNC_SUBMIT=1`); a second thread shows two
/// pictures every 80 ms, each paced 36 ms (`TarponPresentPace`, as frame
/// generation paces its pictures), from a queue of its own. The display
/// rounds each pace up to a refresh, so two take more than the frame, the
/// layer's drawables run out and a present waits for one.
///
/// With the switch, each submission takes about as long as with no
/// presents at all, and as many fit in the same time. Without it, a
/// present holds the encoder lock while it waits for its drawable and the
/// submissions wait with it: the test then only says how long they took.
#[test]
fn a_present_waiting_for_its_drawable_holds_no_submission() {
    use std::time::{Duration, Instant};
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let unlocked = std::env::var("TARPON_D3D12_PRESENT_UNLOCKED").is_ok_and(|v| v == "1");
    // SAFETY: a plain module query; the export has `Pace`'s signature.
    let pace = unsafe {
        let f = GetModuleHandleA(s!("d3d12.dll"))
            .ok()
            .and_then(|m| GetProcAddress(m, s!("TarponPresentPace")))
            .expect("TarponPresentPace");
        std::mem::transmute::<unsafe extern "system" fn() -> isize, Pace>(f)
    };
    const FRAME: Duration = Duration::from_millis(80);
    const PACE: Duration = Duration::from_millis(36);
    const EVERY: Duration = Duration::from_millis(10);
    const FRAMES: u32 = 40;
    let chain = swap_chain(&gpu, 640, 360, DXGI_FORMAT_B8G8R8A8_UNORM, 0);
    // The frame's work: a target of its own cleared a few times.
    let target: ID3D12Resource = {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            gpu.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    None,
                    &mut r,
                )
                .expect("a target");
        }
        r.expect("a target")
    };
    // SAFETY: our heap and live resources.
    let (target_rtv, back_rtv) = unsafe {
        let first = gpu.rtvs.GetCPUDescriptorHandleForHeapStart();
        let step = gpu
            .device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
            as usize;
        let at = |n: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: first.ptr + n * step,
        };
        gpu.device.CreateRenderTargetView(&target, None, at(1));
        (at(1), at(2))
    };
    let mut title = Waited::new(&gpu.device, Some(gpu.queue.clone()));
    // The frame's work for `FRAMES` frames: each submission's times.
    let work = |title: &mut Waited| -> Vec<(Duration, Duration)> {
        let start = Instant::now();
        let mut times = Vec::new();
        let mut n = 0u32;
        while start.elapsed() < FRAME * FRAMES {
            times.push(title.run(|list| {
                for k in 0..4 {
                    let c = (n + k) as f32 / 512.0;
                    // SAFETY: our list and view.
                    unsafe { list.ClearRenderTargetView(target_rtv, &[c, 0.5, 0.25, 1.0], None) };
                }
            }));
            n += 1;
            if let Some(left) = (EVERY * n).checked_sub(start.elapsed()) {
                std::thread::sleep(left);
            }
            pump();
        }
        times
    };
    let stats = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], v[v.len() * 95 / 100], v[v.len() - 1])
    };
    let ms = |times: &[(Duration, Duration)], which: fn(&(Duration, Duration)) -> Duration| {
        stats(times.iter().map(|t| which(t).as_secs_f64() * 1e3).collect())
    };
    let alone = work(&mut title);

    // The presenting thread: two pictures a frame, each cleared into the
    // back buffer on a queue of its own and waited for, then presented,
    // paced; how long each `Present` took.
    let ours = Shared((gpu.device.clone(), chain.clone()));
    let presenter = std::thread::spawn(move || {
        let ours = ours;
        let (device, chain) = &ours.0;
        let mut own = Waited::new(device, None);
        let start = Instant::now();
        let mut took = Vec::new();
        for frame in 0..FRAMES {
            for k in 0..2u32 {
                // SAFETY: our swap chain, views and the export's contract.
                unsafe {
                    let back: ID3D12Resource = chain
                        .GetBuffer(chain.GetCurrentBackBufferIndex())
                        .expect("a back buffer");
                    device.CreateRenderTargetView(&back, None, back_rtv);
                    own.run(|list| {
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_PRESENT,
                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                        )]);
                        let c = [frame as f32 / FRAMES as f32, k as f32, 0.5, 1.0];
                        list.ClearRenderTargetView(back_rtv, &c, None);
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_RENDER_TARGET,
                            D3D12_RESOURCE_STATE_PRESENT,
                        )]);
                    });
                    assert_eq!(pace(chain.as_raw(), PACE.as_secs_f64()), S_OK);
                    let presenting = Instant::now();
                    chain.Present(0, DXGI_PRESENT(0)).ok().expect("presented");
                    took.push(presenting.elapsed().as_secs_f64() * 1e3);
                }
            }
            if let Some(left) = (FRAME * (frame + 1)).checked_sub(start.elapsed()) {
                std::thread::sleep(left);
            }
        }
        // SAFETY: our swap chain; back to unpaced presents.
        assert_eq!(unsafe { pace(chain.as_raw(), 0.0) }, S_OK);
        took
    });
    let beside = work(&mut title);
    let took = presenter.join().expect("the presenting thread");

    let done = |t: &(Duration, Duration)| t.1;
    let call = |t: &(Duration, Duration)| t.0;
    let (a, b) = (ms(&alone, done), ms(&beside, done));
    let (ca, cb) = (ms(&alone, call), ms(&beside, call));
    let p = stats(took);
    eprintln!(
        "TARPON_D3D12_PRESENT_UNLOCKED={}: a submission every {EVERY:?}, ms from ExecuteCommandLists to its work \
         done (median, 95th percentile, longest): alone {:.2}, {:.2}, {:.2} ({} submissions); beside two presents \
         paced {PACE:?} every {FRAME:?} {:.2}, {:.2}, {:.2} ({}); in ExecuteCommandLists alone {:.2}, {:.2}, {:.2}, \
         beside {:.2}, {:.2}, {:.2}; a Present took {:.1}, {:.1}, {:.1}",
        u8::from(unlocked),
        a.0,
        a.1,
        a.2,
        alone.len(),
        b.0,
        b.1,
        b.2,
        beside.len(),
        ca.0,
        ca.1,
        ca.2,
        cb.0,
        cb.1,
        cb.2,
        p.0,
        p.1,
        p.2,
    );
    if unlocked {
        assert!(
            b.0 <= a.0 + 1.5 && b.1 <= a.1 + 4.0,
            "the submissions took longer beside the presents: {b:?} against {a:?} alone"
        );
        assert!(
            beside.len() * 100 >= alone.len() * 97,
            "fewer submissions fitted beside the presents: {} against {}",
            beside.len(),
            alone.len()
        );
    }
}

#[test]
fn gpu_pacing_shows_drawables_the_period_of_gpu_completions_apart() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    let colors: [([f32; 4], [u8; 4]); 2] = [
        ([1.0, 0.0, 0.0, 1.0], [0, 0, 255, 255]),
        ([0.0, 0.0, 1.0, 1.0], [255, 0, 0, 255]),
    ];
    // Frames about 40 ms apart, as a title's frames are.
    let spacing = std::time::Duration::from_millis(40);
    let run = |chain: &IDXGISwapChain3, frames: usize| -> Vec<u32> {
        gpu.arm(chain);
        (0..frames)
            .map(|n| {
                let (color, bgra) = colors[n % 2];
                gpu.clear_and_present(chain, color);
                let (frame, pixels) = gpu.presented(chain);
                assert_eq!(frame.present, n as u32 + 1);
                assert!(
                    all(&pixels, &bgra),
                    "frame {n}: {:?} where {bgra:?} was cleared",
                    &pixels[..4]
                );
                std::thread::sleep(spacing);
                frame.min_duration_us
            })
            .collect()
    };
    // Without the switch every present is a plain one.
    let chain = swap_chain(&gpu, 32, 32, DXGI_FORMAT_B8G8R8A8_UNORM, 0);
    let plain = run(&chain, 4);
    assert_eq!(plain, [0; 4], "unpaced without TARPON_PRESENT_PACING");
    drop(chain);

    // SAFETY: the tests run one at a time (`SERIAL`), and the swap chain
    // reads the switch as it is made.
    unsafe { std::env::set_var("TARPON_PRESENT_PACING", "gpu") };
    let chain = swap_chain(&gpu, 32, 32, DXGI_FORMAT_B8G8R8A8_UNORM, 0);
    // SAFETY: as above.
    unsafe { std::env::remove_var("TARPON_PRESENT_PACING") };
    let paced = run(&chain, 8);
    eprintln!("least durations asked, us: {paced:?}");
    // Two presents ended give the first period, so the first two are
    // plain. A present whose drawable came late is left out of the
    // cadence, and the pacing then starts again from two more.
    assert_eq!(paced[..2], [0, 0], "no period before two completions");
    let asked: Vec<u32> = paced.iter().copied().filter(|&us| us != 0).collect();
    assert!(
        asked.len() >= 3,
        "most presents after the second were paced: {paced:?}"
    );
    // The period follows the frames' spacing (40 ms and the frame's own
    // work), within the bounds BareMetalVI gave it (1/240 s to 250 ms).
    for us in asked {
        assert!((35_000..=250_000).contains(&us), "{us} us in {paced:?}");
    }
}

#[test]
fn frame_generations_pace_of_zero_shows_at_once_and_is_not_delayed_by_the_gpu_pacer() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = gpu() else { return };
    // SAFETY: plain module query.
    let pace = unsafe {
        GetModuleHandleA(s!("d3d12.dll"))
            .ok()
            .and_then(|m| GetProcAddress(m, s!("TarponPresentPace")))
    }
    .expect("d3d12.dll exports TarponPresentPace");
    // SAFETY: the export has this signature (tarpon_d3d12::swapchain).
    let pace = unsafe {
        std::mem::transmute::<
            unsafe extern "system" fn() -> isize,
            unsafe extern "system" fn(*mut c_void, f64) -> HRESULT,
        >(pace)
    };
    let spacing = std::time::Duration::from_millis(40);
    // SAFETY: the tests run one at a time (`SERIAL`), and the swap chain
    // reads the switch as it is made.
    unsafe { std::env::set_var("TARPON_PRESENT_PACING", "gpu") };
    let chain = swap_chain(&gpu, 32, 32, DXGI_FORMAT_B8G8R8A8_UNORM, 0);
    // SAFETY: as above.
    unsafe { std::env::remove_var("TARPON_PRESENT_PACING") };
    gpu.arm(&chain);
    let mut n = 0usize;
    // One present with the pace set as `seconds` (None: not called), the
    // least duration it asked, in microseconds.
    let mut present = |seconds: Option<f64>| -> u32 {
        if let Some(seconds) = seconds {
            // SAFETY: our live swap chain.
            let hr = unsafe { pace(chain.as_raw(), seconds) };
            assert!(hr.is_ok(), "TarponPresentPace({seconds}): {hr:?}");
        }
        let color = if n.is_multiple_of(2) {
            [1.0, 0.0, 0.0, 1.0]
        } else {
            [0.0, 0.0, 1.0, 1.0]
        };
        n += 1;
        gpu.clear_and_present(&chain, color);
        let (frame, _) = gpu.presented(&chain);
        std::thread::sleep(spacing);
        frame.min_duration_us
    };
    // Plain presents give the pacer a period.
    let plain: Vec<u32> = (0..6).map(|_| present(None)).collect();
    let period = plain[5];
    assert!(
        period >= 35_000,
        "the pacer asks a period after plain presents: {plain:?}"
    );
    // The interpolated picture: at once, whatever the pacer would ask.
    assert_eq!(
        present(Some(0.0)),
        0,
        "pace 0 shows at once (TARPON_FG_PACE_EXACT on)"
    );
    // The real picture: the half-frame pace.
    assert_eq!(present(Some(0.126)), 126_000);
    // A real picture's present is no cadence sample (and its pace may make a
    // later drawable late), so plain presents give the pacer its period back.
    let rebuild = |present: &mut dyn FnMut(Option<f64>) -> u32| {
        let rebuilt: Vec<u32> = (0..12)
            .map(|_| present(None))
            .take_while(|&us| us < 35_000)
            .collect();
        assert!(rebuilt.len() < 12, "the period came back: {rebuilt:?}");
    };
    rebuild(&mut present);
    // A negative pace clears it: the pacer's ask applies again.
    let cleared = present(Some(-1.0));
    assert!(
        cleared >= 35_000,
        "cleared pace gives the pacer's ask back: {cleared}"
    );
    rebuild(&mut present);
    // Restored behaviour: 0 clears the pace, as before the switch.
    // SAFETY: as above.
    unsafe { std::env::set_var("TARPON_FG_PACE_EXACT", "0") };
    let old_zero = present(Some(0.0));
    let old_real = present(Some(0.126));
    // SAFETY: as above.
    unsafe { std::env::remove_var("TARPON_FG_PACE_EXACT") };
    eprintln!(
        "period {period} us; cleared {cleared}; with TARPON_FG_PACE_EXACT=0: pace 0 asked {old_zero}, real {old_real}"
    );
    assert!(
        old_zero >= 35_000,
        "TARPON_FG_PACE_EXACT=0: pace 0 falls to the pacer as it did: {old_zero}"
    );
    assert_eq!(old_real, 126_000);
}
