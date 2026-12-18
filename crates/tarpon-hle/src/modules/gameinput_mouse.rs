//! The mouse of keyboard and mouse play (Windows/Wine side): raw motion on a
//! thread of its own, and the cursor grab.
//!
//! * Raw input is read through a message-only window on its own thread, so no
//!   mouse message ever reaches a title thread; every queued packet is taken
//!   in one go and added to two atomics (`tarpon_core::kbm::mouse`). Motion
//!   is counted only while the cursor is grabbed.
//! * The grab clips the cursor to one pixel in the middle of the game window:
//!   Wine then reports every move as relative, without loss at the screen's
//!   edge. It belongs to the front window, needs no permission, and ends by
//!   itself when the app loses focus.
//! * The grab is freed on focus loss, F10, the title's menus, Command, the
//!   window closing, a panic and at quit (`release_all`).
//! * Under Wine's RetinaMode relative motion is doubled; the value is read,
//!   logged and divided by, with the remainder kept, so the sensitivity does
//!   not change with the mode.

use std::sync::Once;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicIsize, Ordering};

use tarpon_core::kbm::engine::mouse_button;
use tarpon_core::kbm::mouse::mouse;
use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::UI::Input::{
    GetRawInputBuffer, GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER,
    RID_INPUT, RIDEV_INPUTSINK, RIM_TYPEMOUSE, RegisterRawInputDevices,
};
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

static CAPTURED: AtomicBool = AtomicBool::new(false);
static WINDOW: AtomicIsize = AtomicIsize::new(0);
/// The clipped pixel, to see when the window moved.
static CLIP: [AtomicI32; 2] = [AtomicI32::new(i32::MIN), AtomicI32::new(i32::MIN)];
/// Wine's RetinaMode doubles relative motion: 2, else 1.
static DIVISOR: AtomicI32 = AtomicI32::new(1);
static START: Once = Once::new();
static HOOK: Once = Once::new();

const CLASS: &[u16] = &[
    b'T' as u16,
    b'a' as u16,
    b'r' as u16,
    b'p' as u16,
    b'o' as u16,
    b'n' as u16,
    b'R' as u16,
    b'a' as u16,
    b'w' as u16,
    b'M' as u16,
    b'o' as u16,
    b'u' as u16,
    b's' as u16,
    b'e' as u16,
    0,
];

pub(super) fn captured() -> bool {
    CAPTURED.load(Ordering::Acquire)
}

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Whether Wine's Mac driver has RetinaMode on.
fn retina_on() -> bool {
    use windows_sys::Win32::System::Registry::{HKEY_CURRENT_USER, RRF_RT_REG_SZ, RegGetValueW};
    let key = wide("Software\\Wine\\Mac Driver");
    let name = wide("RetinaMode");
    let mut buf = [0u16; 8];
    let mut len = std::mem::size_of_val(&buf) as u32;
    // SAFETY: room for `len` bytes; a missing value just fails.
    let rc = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            key.as_ptr(),
            name.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buf.as_mut_ptr().cast(),
            &mut len,
        )
    };
    rc == 0 && matches!(buf[0], 0x79 | 0x59 | 0x31) // y, Y, 1
}

/// Starts the raw input thread (once).
pub(super) fn start() {
    START.call_once(|| {
        let retina = retina_on();
        DIVISOR.store(if retina { 2 } else { 1 }, Ordering::Relaxed);
        tracing::info!(
            retina_mode = retina,
            "mouse: raw input starts; Wine's RetinaMode {} (motion divided by {})",
            if retina { "is on" } else { "is off" },
            if retina { 2 } else { 1 }
        );
        let spawned = std::thread::Builder::new()
            .name("tarpon raw mouse".into())
            .spawn(raw_thread);
        if let Err(e) = spawned {
            tracing::warn!("mouse: no raw input thread ({e}); no mouse look");
        }
    });
}

fn raw_thread() {
    // SAFETY: a window class and a message-only window of our own, a
    // message loop on this thread.
    unsafe {
        let instance = GetModuleHandleW(std::ptr::null());
        let class = wm::WNDCLASSW {
            lpfnWndProc: Some(raw_proc),
            hInstance: instance,
            lpszClassName: CLASS.as_ptr(),
            ..std::mem::zeroed()
        };
        wm::RegisterClassW(&class);
        let window = wm::CreateWindowExW(
            0,
            CLASS.as_ptr(),
            CLASS.as_ptr(),
            0,
            0,
            0,
            0,
            0,
            wm::HWND_MESSAGE,
            std::ptr::null_mut(),
            instance,
            std::ptr::null(),
        );
        if window.is_null() {
            tracing::warn!("mouse: no raw input window; no mouse look");
            return;
        }
        let device = RAWINPUTDEVICE {
            usUsagePage: 1,
            usUsage: 2,
            dwFlags: RIDEV_INPUTSINK,
            hwndTarget: window,
        };
        if RegisterRawInputDevices(&device, 1, size_of::<RAWINPUTDEVICE>() as u32) == 0 {
            tracing::warn!("mouse: raw input was not registered; no mouse look");
            return;
        }
        let mut message: wm::MSG = std::mem::zeroed();
        while wm::GetMessageW(&mut message, std::ptr::null_mut(), 0, 0) > 0 {
            wm::DispatchMessageW(&message);
        }
    }
}

/// A raw packet's worth, taken apart.
#[derive(Default)]
struct Residue {
    x: i32,
    y: i32,
}

thread_local! {
    static RESIDUE: std::cell::RefCell<Residue> = const { std::cell::RefCell::new(Residue { x: 0, y: 0 }) };
    /// Small wheel steps (trackpad, Magic Mouse) add up to notches.
    static NOTCHES: std::cell::RefCell<tarpon_core::kbm::mouse::Notches> =
        std::cell::RefCell::new(tarpon_core::kbm::mouse::Notches::default());
}

/// Adds one mouse packet: motion while grabbed (divided by the Retina
/// factor, the remainder kept), buttons and wheel always.
fn take_packet(ri: &RAWINPUT) {
    if ri.header.dwType != RIM_TYPEMOUSE {
        return;
    }
    // SAFETY: the type says it is a mouse packet.
    let m = unsafe { ri.data.mouse };
    // SAFETY: the same union is read as its button-flags view, which every mouse packet fills.
    let m_bits = unsafe { m.Anonymous.Anonymous };
    let flags = m_bits.usButtonFlags;
    for (down, up, bit) in [
        (0x1u16, 0x2u16, mouse_button::LEFT),
        (0x4, 0x8, mouse_button::RIGHT),
        (0x10, 0x20, mouse_button::MIDDLE),
        (0x40, 0x80, mouse_button::X1),
        (0x100, 0x200, mouse_button::X2),
    ] {
        if flags & down != 0 {
            mouse().set_button(bit, true);
        }
        if flags & up != 0 {
            mouse().set_button(bit, false);
        }
    }
    if flags & 0x400 != 0 {
        let delta = i32::from(m_bits.usButtonData as i16);
        let notches = NOTCHES.with(|n| n.borrow_mut().add(delta));
        if notches != 0 {
            mouse().add_wheel(notches);
        }
    }
    // MOUSE_MOVE_ABSOLUTE (1): not relative, not motion we can use.
    if m.usFlags & 1 == 0 && captured() {
        let div = DIVISOR.load(Ordering::Relaxed).max(1);
        RESIDUE.with(|r| {
            let mut r = r.borrow_mut();
            let (x, y) = (r.x + m.lLastX, r.y + m.lLastY);
            (r.x, r.y) = (x % div, y % div);
            mouse().add(x / div, y / div);
        });
    }
}

#[repr(C, align(8))]
struct Buffer([u8; 8192]);

unsafe extern "system" fn raw_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == wm::WM_INPUT {
        let mut buf = Buffer([0; 8192]);
        let mut size = buf.0.len() as u32;
        // SAFETY: room for `size` bytes; the handle comes with the message.
        let got = unsafe {
            GetRawInputData(
                lparam as HRAWINPUT,
                RID_INPUT,
                buf.0.as_mut_ptr().cast(),
                &mut size,
                size_of::<RAWINPUTHEADER>() as u32,
            )
        };
        if got != u32::MAX && size as usize >= size_of::<RAWINPUTHEADER>() {
            // SAFETY: filled by the call, 8-aligned.
            take_packet(unsafe { &*(buf.0.as_ptr().cast::<RAWINPUT>()) });
        }
        // Everything else already queued, in one go.
        loop {
            let mut size = buf.0.len() as u32;
            // SAFETY: room for `size` bytes.
            let n = unsafe {
                GetRawInputBuffer(
                    buf.0.as_mut_ptr().cast(),
                    &mut size,
                    size_of::<RAWINPUTHEADER>() as u32,
                )
            };
            if n == 0 || n == u32::MAX {
                break;
            }
            let mut at = 0usize;
            for _ in 0..n {
                if at + size_of::<RAWINPUTHEADER>() > buf.0.len() {
                    break;
                }
                // SAFETY: the system filled `n` packets, each 8-aligned.
                let ri = unsafe { &*(buf.0.as_ptr().add(at).cast::<RAWINPUT>()) };
                take_packet(ri);
                let step = (ri.header.dwSize as usize + 7) & !7;
                if step == 0 {
                    break;
                }
                at += step;
            }
        }
    }
    // SAFETY: the default handling for our window.
    unsafe { wm::DefWindowProcW(hwnd, msg, wparam, lparam) }
}

/// The foreground window, when it is one of ours.
fn ours() -> Option<HWND> {
    let mut process = 0;
    // SAFETY: plain queries.
    unsafe {
        let hwnd = wm::GetForegroundWindow();
        wm::GetWindowThreadProcessId(hwnd, &mut process);
        (!hwnd.is_null() && process == GetCurrentProcessId()).then_some(hwnd)
    }
}

/// The picture's middle, and its rectangle, in screen pixels.
fn client(hwnd: HWND) -> Option<RECT> {
    let mut r = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    let mut origin = POINT { x: 0, y: 0 };
    // SAFETY: plain queries on a window of ours.
    unsafe {
        if wm::GetClientRect(hwnd, &mut r) == 0
            || windows_sys::Win32::Graphics::Gdi::ClientToScreen(hwnd, &mut origin) == 0
        {
            return None;
        }
    }
    let (w, h) = (r.right - r.left, r.bottom - r.top);
    (w > 0 && h > 0).then_some(RECT {
        left: origin.x,
        top: origin.y,
        right: origin.x + w,
        bottom: origin.y + h,
    })
}

fn clip_to_middle(rect: &RECT) {
    let (cx, cy) = ((rect.left + rect.right) / 2, (rect.top + rect.bottom) / 2);
    let pixel = RECT {
        left: cx,
        top: cy,
        right: cx + 1,
        bottom: cy + 1,
    };
    // SAFETY: plain calls with a valid rectangle.
    unsafe {
        wm::ClipCursor(&pixel);
        wm::SetCursorPos(cx, cy);
    }
    CLIP[0].store(cx, Ordering::Relaxed);
    CLIP[1].store(cy, Ordering::Relaxed);
}

/// Grabs or frees the cursor. Frees always work; a grab only for our
/// foreground window.
pub(super) fn set_capture(grab: bool) {
    if !grab {
        release_all();
        return;
    }
    let Some(hwnd) = ours() else { return };
    let Some(rect) = client(hwnd) else { return };
    HOOK.call_once(|| {
        // A panic anywhere frees the cursor before the message goes out.
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            release_all();
            previous(info);
        }));
    });
    WINDOW.store(hwnd as isize, Ordering::Relaxed);
    mouse().discard();
    clip_to_middle(&rect);
    CAPTURED.store(true, Ordering::Release);
    tracing::info!("mouse: grabbed");
}

/// Frees the cursor (idempotent; safe from any thread, a panic hook and quit).
pub(super) fn release_all() {
    if CAPTURED.swap(false, Ordering::AcqRel) {
        // SAFETY: a null rectangle frees the clip.
        unsafe { wm::ClipCursor(std::ptr::null()) };
        mouse().discard();
        tracing::info!("mouse: freed");
    }
}

/// While grabbed: the clip must still be the one pixel at the window's
/// middle. The system's own answer is compared, not what we stored: another
/// program (or the title) can have replaced it, and the window can have moved
/// or changed display.
pub(super) fn maintain() {
    let Some(hwnd) = ours() else { return };
    let Some(rect) = client(hwnd) else { return };
    let (cx, cy) = ((rect.left + rect.right) / 2, (rect.top + rect.bottom) / 2);
    let mut now = RECT {
        left: 0,
        top: 0,
        right: 0,
        bottom: 0,
    };
    // SAFETY: a plain query into a rectangle of ours.
    let got = unsafe { wm::GetClipCursor(&mut now) } != 0;
    let want = RECT {
        left: cx,
        top: cy,
        right: cx + 1,
        bottom: cy + 1,
    };
    let same = now.left == want.left
        && now.top == want.top
        && now.right == want.right
        && now.bottom == want.bottom;
    if !got || !same {
        clip_to_middle(&rect);
    }
}

/// Brings the stored mouse buttons back to what the system says is down: a
/// release outside our window never reached us.
pub(super) fn resync_buttons() {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
    // What we hold, BEFORE the system is asked: a press arriving in between
    // is not in it and is kept.
    let seen = mouse().buttons();
    let mut truth = 0u8;
    for (vk, bit) in [
        (0x01, mouse_button::LEFT),
        (0x02, mouse_button::RIGHT),
        (0x04, mouse_button::MIDDLE),
        (0x05, mouse_button::X1),
        (0x06, mouse_button::X2),
    ] {
        // SAFETY: a plain query.
        if unsafe { GetAsyncKeyState(vk) } < 0 {
            truth |= bit;
        }
    }
    mouse().resync_buttons(seen, truth);
}

/// The pointer is over the picture of our window.
pub(super) fn cursor_inside() -> bool {
    let Some(hwnd) = ours() else { return false };
    let Some(r) = client(hwnd) else { return false };
    let mut p = POINT { x: 0, y: 0 };
    // SAFETY: a plain query.
    unsafe { wm::GetCursorPos(&mut p) };
    p.x >= r.left && p.x < r.right && p.y >= r.top && p.y < r.bottom
}
