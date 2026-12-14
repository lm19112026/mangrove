use super::*;
use crate::backend::{
    HostRenderTargets, HostTextures, TextureCopyLocation, TextureFootprint, TextureState,
};
use crate::object::{S_OK, This};
use std::sync::atomic::AtomicBool;

const SIZE: u32 = 16;
const PITCH: u32 = 256;

// Only enabled in the isolated fixture. Queued presents land on the worker.
static ARMED: AtomicBool = AtomicBool::new(false);
static PIXELS: Mutex<Vec<[u8; 4]>> = Mutex::new(Vec::new());

fn whole(resource: &ID3D12Resource) -> TextureCopyLocation<'_, ID3D12Resource> {
    TextureCopyLocation::Subresource { resource, index: 0 }
}

fn footprint(
    resource: &ID3D12Resource,
    format: DXGI_FORMAT,
) -> TextureCopyLocation<'_, ID3D12Resource> {
    TextureCopyLocation::PlacedFootprint {
        resource,
        footprint: TextureFootprint {
            offset: 0,
            format: format.0 as u32,
            width: SIZE,
            height: SIZE,
            depth: 1,
            row_pitch: PITCH,
        },
    }
}

pub(super) fn record(host: &Host, list: &HostList, back: &ID3D12Resource) -> Option<usize> {
    ARMED.load(Ordering::Acquire).then(|| {
        let (readback, data) = list
            .readback(host, u64::from(SIZE * PITCH))
            .expect("mapped readback");
        // SAFETY: live back buffer description query.
        let d = unsafe { back.GetDesc() };
        assert_eq!((d.Width, d.Height), (u64::from(SIZE), SIZE));
        assert!(matches!(
            d.Format,
            DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM
        ));
        list.texture_barrier(back, TextureState::COPY_DEST, TextureState::COPY_SOURCE);
        list.copy_texture_region(&footprint(&readback, d.Format), 0, 0, 0, &whole(back), None);
        list.texture_barrier(back, TextureState::COPY_SOURCE, TextureState::COPY_DEST);
        data as usize
    })
}

pub(super) fn land(data: Option<usize>) {
    if let Some(data) = data {
        let mut pixels = PIXELS.lock().unwrap();
        pixels.clear();
        for y in 0..SIZE {
            for x in 0..SIZE {
                // SAFETY: the completed readback's mapped pitched rows.
                pixels.push(unsafe {
                    ((data + (y * PITCH + 4 * x) as usize) as *const [u8; 4]).read()
                });
            }
        }
    }
}

struct Texture {
    title: This,
}

impl Texture {
    fn new(host: &Host, format: DXGI_FORMAT, color: [f32; 4], displayable: bool) -> Self {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(SIZE),
            Height: SIZE,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let flags = if displayable {
            D3D12_HEAP_FLAG_ALLOW_DISPLAY.0 as u32
        } else {
            0
        };
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut title = std::ptr::null();
        // The title's plain heap/resource descriptions have the same layout.
        assert_eq!(
            crate::resource::create_committed(
                std::ptr::null(),
                (&raw const heap).cast(),
                flags,
                (&raw const desc).cast(),
                0,
                std::ptr::null(),
                &iid,
                &mut title,
            ),
            S_OK
        );
        let resource =
            crate::resource::host_resource(title).expect("D3D12 copy of the title texture");
        // SAFETY: plain live resource description.
        assert_eq!(unsafe { resource.GetDesc().Format }, format);
        let list = host.new_list().expect("actual D3D12 clear list");
        const RENDER: TextureState = TextureState(D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32);
        let rtv = host.rtv(&resource, None);
        list.texture_barrier(&resource, TextureState::COMMON, RENDER);
        list.clear_render_target_view(&rtv, color, &[]);
        list.texture_barrier(&resource, RENDER, TextureState::COMMON);
        list.close();
        host.execute(&[&list]);
        Self { title }
    }
}

impl Drop for Texture {
    fn drop(&mut self) {
        crate::object::release_ref(self.title);
    }
}

#[test]
#[ignore = "requires a real D3D12 device and windowed swap-chain readback"]
fn hdr_alternate_views_are_presented_without_blending() {
    const CHILD: &str = "MANGROVE_TEST_PRESENT_HDR_CHILD";
    let Ok(which) = std::env::var(CHILD) else {
        let mut failed = false;
        for which in ["default", "0", "1", "queued"] {
            let queued = if which == "queued" { "1" } else { "0" };
            let mut command = std::process::Command::new(std::env::current_exe().unwrap());
            command
                .args([
                    "--ignored",
                    "--exact",
                    "host::present_probe::hdr_alternate_views_are_presented_without_blending",
                    "--nocapture",
                ])
                .env(CHILD, which)
                .env("MANGROVE_PRESENT_COMPOSITE", "1")
                .env("MANGROVE_PRESENT_QUEUED", queued)
                .env("MANGROVE_ASYNC_SUBMIT", queued)
                .env("MANGROVE_FLIGHT1", queued)
                .env_remove("MANGROVE_PRESENT_MAX")
                .env_remove("MANGROVE_PRESENT_TEST");
            if matches!(which, "default" | "queued") {
                command.env_remove("MANGROVE_PRESENT_PLANE");
            } else {
                command.env("MANGROVE_PRESENT_PLANE", which);
            }
            let result = command.output().unwrap();
            let out = String::from_utf8_lossy(&result.stdout);
            let err = String::from_utf8_lossy(&result.stderr);
            eprintln!("{which} child exited with {}\n{out}{err}", result.status);
            failed |= !result.status.success() || !out.contains("1 passed");
        }
        assert!(!failed, "documented HDR10/SDR alternate-view cases failed");
        return;
    };

    let host = host().expect("a real D3D12 device is required to verify queue presentation");
    let rgba8 = DXGI_FORMAT_R8G8B8A8_UNORM;
    let rgb10 = DXGI_FORMAT_R10G10B10A2_UNORM;
    let bgra8 = DXGI_FORMAT_B8G8R8A8_UNORM;
    let hdr = Texture::new(host, rgb10, [1., 0., 0., 1.], true);
    let sdr = Texture::new(host, rgba8, [0., 1., 1., 1.], true);
    let sample_sdr = Texture::new(
        host,
        DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        [0., 1., 1., 1.],
        true,
    );
    let ui = Texture::new(host, rgba8, [0., 0., 1., 1.], false);
    let mixed = Texture::new(host, rgba8, [0., 1., 1., 1.], false);
    let red = (1023_u32 | (3 << 30)).to_le_bytes();
    let cyan = [0, 255, 255, 255];
    // SAFETY: this test owns a small hidden Win32 window on the current thread.
    let hwnd = unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("STATIC"),
            w!("Mangrove synthetic alternate views"),
            WS_POPUP,
            0,
            0,
            SIZE as i32,
            SIZE as i32,
            None,
            None,
            None,
            None,
        )
    }
    .expect("a hidden DXGI window");
    let presenter = host
        .presenter_for_window(&host.queue(), hwnd, SIZE, SIZE, rgba8)
        .unwrap();
    host.presenter.lock().unwrap().presenter = Some(presenter);
    ARMED.store(true, Ordering::Release);

    let check_rect = |label, resources: &[This], spaces: &[u64], format, want, full_rect| {
        PIXELS.lock().unwrap().clear();
        crate::queue::present_planes_for_test(resources, spaces, which == "queued", full_rect);
        // SAFETY: plain status query on the live D3D12 device.
        unsafe { host.device.GetDeviceRemovedReason() }.unwrap();
        let found = host
            .presenter
            .lock()
            .unwrap()
            .presenter
            .as_ref()
            .unwrap()
            .format;
        let actual = PIXELS.lock().unwrap();
        assert_eq!(
            actual.len(),
            (SIZE * SIZE) as usize,
            "real back-buffer pixels required"
        );
        let wrong = actual.iter().filter(|&&p| p != want).count();
        eprintln!(
            "{which} {label}: format {} expected {}, wrong {wrong}/{}, first {:?}, expected {want:?}",
            found.0,
            format,
            actual.len(),
            actual[0]
        );
        found.0 == format && wrong == 0
    };
    let check = |label, resources: &[This], spaces: &[u64], format, want| {
        check_rect(label, resources, spaces, format, want, true)
    };
    const SDR: u64 = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709.0 as u64;
    const HDR: u64 = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020.0 as u64;
    assert!(check("single SDR", &[sdr.title], &[SDR], rgba8.0, cyan));
    assert!(check("single HDR", &[hdr.title], &[HDR], rgb10.0, red));
    let ordinary = if which == "1" { cyan } else { [0, 0, 255, 255] };
    assert!(check(
        "two SDR UI planes",
        &[sdr.title, ui.title],
        &[SDR, SDR],
        rgba8.0,
        ordinary
    ));
    let (legacy_format, legacy_pixel) = if which == "1" {
        (rgba8, [255, 0, 0, 255])
    } else {
        let cyan_rgb10 = ((1023_u32 << 10) | (1023 << 20) | (3 << 30)).to_le_bytes();
        (rgb10, cyan_rgb10)
    };
    for (label, color_space) in [
        ("zero color space", 0),
        ("unknown color space", u32::MAX as u64),
    ] {
        assert!(check(
            label,
            &[hdr.title, sdr.title],
            &[color_space, SDR],
            legacy_format.0,
            legacy_pixel
        ));
    }
    assert!(check(
        "mixed same-size UI",
        &[hdr.title, mixed.title],
        &[HDR, SDR],
        legacy_format.0,
        legacy_pixel
    ));
    assert!(check_rect(
        "missing source rectangle",
        &[hdr.title, sdr.title],
        &[HDR, SDR],
        legacy_format.0,
        legacy_pixel,
        false,
    ));
    let (format, pixel) = if which == "0" {
        (rgb10, red)
    } else {
        (rgba8, cyan)
    };
    let alternate = check(
        "alternate views",
        &[hdr.title, sdr.title],
        &[HDR, SDR],
        format.0,
        pixel,
    );
    let (format, pixel) = if which == "0" {
        (rgb10, red)
    } else {
        (bgra8, [255, 255, 0, 255])
    };
    let sample = check(
        "Xbox sample BGRA alternate",
        &[hdr.title, sample_sdr.title],
        &[HDR, SDR],
        format.0,
        pixel,
    );
    assert!(
        alternate && sample,
        "each alternate must present the selected buffer"
    );
    ARMED.store(false, Ordering::Release);
    host.presenter.lock().unwrap().presenter.take();
    // SAFETY: the swap chain has been released and we own the window.
    unsafe { DestroyWindow(hwnd) }.unwrap();
}

/// `MANGROVE_PRESENT_HDR=pq`: the HDR10 plane is shown (not its SDR copy for
/// game DVR), unblended, in its own format, and the swap chain is set to its
/// colour space; an SDR plane after it sets the swap chain back to SDR.
#[test]
#[ignore = "requires a real D3D12 device and windowed swap-chain readback"]
fn hdr_presentation_shows_the_hdr10_plane_in_its_colour_space() {
    const CHILD: &str = "MANGROVE_TEST_PRESENT_PQ_CHILD";
    if std::env::var(CHILD).is_err() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "host::present_probe::hdr_presentation_shows_the_hdr10_plane_in_its_colour_space",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("MANGROVE_PRESENT_HDR", "pq")
            .env("MANGROVE_PRESENT_COMPOSITE", "1")
            .env("MANGROVE_PRESENT_QUEUED", "0")
            .env_remove("MANGROVE_PRESENT_PLANE")
            .env_remove("MANGROVE_PRESENT_MAX")
            .env_remove("MANGROVE_PRESENT_TEST")
            .output()
            .unwrap();
        let out = String::from_utf8_lossy(&result.stdout);
        let err = String::from_utf8_lossy(&result.stderr);
        eprintln!("pq child exited with {}\n{out}{err}", result.status);
        assert!(result.status.success() && out.contains("1 passed"));
        return;
    }
    assert_eq!(crate::present_hdr::mode(), crate::present_hdr::Mode::Pq);
    let host = host().expect("a real D3D12 device is required to verify queue presentation");
    let rgba8 = DXGI_FORMAT_R8G8B8A8_UNORM;
    let rgb10 = DXGI_FORMAT_R10G10B10A2_UNORM;
    let hdr = Texture::new(host, rgb10, [1., 0., 0., 1.], true);
    let sdr = Texture::new(host, rgba8, [0., 1., 1., 1.], true);
    let mixed = Texture::new(host, rgba8, [0., 1., 1., 1.], false);
    let red = (1023_u32 | (3 << 30)).to_le_bytes();
    let cyan = [0, 255, 255, 255];
    // SAFETY: this test owns a small hidden Win32 window on the current thread.
    let hwnd = unsafe {
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("STATIC"),
            w!("Mangrove synthetic HDR10 planes"),
            WS_POPUP,
            0,
            0,
            SIZE as i32,
            SIZE as i32,
            None,
            None,
            None,
            None,
        )
    }
    .expect("a hidden DXGI window");
    let presenter = host
        .presenter_for_window(&host.queue(), hwnd, SIZE, SIZE, rgba8)
        .unwrap();
    host.presenter.lock().unwrap().presenter = Some(presenter);
    ARMED.store(true, Ordering::Release);
    const SDR: u64 = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709.0 as u64;
    const HDR: u64 = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020.0 as u64;
    let check = |label, resources: &[This], spaces: &[u64], format: DXGI_FORMAT, want, space| {
        PIXELS.lock().unwrap().clear();
        crate::queue::present_planes_for_test(resources, spaces, false, true);
        let (found, shown_space, supported) = {
            let p = host.presenter.lock().unwrap();
            let p = p.presenter.as_ref().unwrap();
            // What SetColorSpace1 asks before it sets the layer's.
            // SAFETY: a plain query on our swap chain.
            let supported = unsafe {
                p.swap_chain
                    .CheckColorSpaceSupport(DXGI_COLOR_SPACE_TYPE(p.space))
            }
            .is_ok_and(|f| f & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT.0 as u32 != 0);
            (p.format, p.space, supported)
        };
        let actual = PIXELS.lock().unwrap();
        let wrong = actual.iter().filter(|&&p| p != want).count();
        eprintln!(
            "pq {label}: format {} expected {}, space {shown_space} expected {space} (supported {supported}), wrong {wrong}/{}",
            found.0,
            format.0,
            actual.len()
        );
        actual.len() == (SIZE * SIZE) as usize
            && supported
            && found == format
            && wrong == 0
            && shown_space == space
    };
    let mut ok = check("single HDR10", &[hdr.title], &[HDR], rgb10, red, 12);
    ok &= check("SDR", &[sdr.title], &[SDR], rgba8, cyan, 0);
    ok &= check(
        "HDR10 with its SDR copy",
        &[hdr.title, sdr.title],
        &[HDR, SDR],
        rgb10,
        red,
        12,
    );
    ok &= check("SDR again", &[sdr.title], &[SDR], rgba8, cyan, 0);
    ok &= check(
        "HDR10 with a same-size UI plane: not blended",
        &[hdr.title, mixed.title],
        &[HDR, SDR],
        rgb10,
        red,
        12,
    );
    ARMED.store(false, Ordering::Release);
    host.presenter.lock().unwrap().presenter.take();
    // SAFETY: the swap chain has been released and we own the window.
    unsafe { DestroyWindow(hwnd) }.unwrap();
    assert!(ok, "HDR presentation cases failed");
}
