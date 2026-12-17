//! `TARPON_HIDE_IDLE_CURSOR` (#1212; on unless set to `0`): hides the
//! cursor once it has rested over the game picture of the active window,
//! as video players do. The title takes no mouse input (GameInput is
//! polled, and its mouse is not served), so nothing needs the cursor there.
//!
//! Ported from BareMetalVI's `BAREMETAL_IDLE_CURSOR_HIDE` (#875, by
//! `bulbulogludemir`, GPL-3.0): `REST` and [`should_hide`] are theirs. It
//! is a lead from BareMetalVI #812, not verified: there, on an M5 Max,
//! windowed runs with the cursor visible over the picture dropped the GPU
//! to its idle clock about 95 s into the world (310 to 340 ms a frame),
//! and a run with the cursor parked in the menu bar did not (132 to
//! 139 ms). Their guess is that a cursor over the layer makes WindowServer
//! composite every frame.
//!
//! BareMetalVI's host asks AppKit (`setHiddenUntilMouseMoves:`). Here the
//! window is Wine's, so the stand-in's thread looks where the cursor is
//! four times a second, and once it has rested long enough calls
//! `SetCursor(NULL)`, which Wine's Mac driver turns into `[NSCursor hide]`
//! while the cursor is over the window. The window's `WM_SETCURSOR` keeps
//! it hidden until it moves; then the default procedure shows the class
//! cursor again, as on any window.

use std::cell::RefCell;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
use windows_sys::Win32::UI::WindowsAndMessaging as wm;

/// The switch.
const SWITCH: &str = "TARPON_HIDE_IDLE_CURSOR";

/// How long the cursor rests before it is hidden.
const REST: Duration = Duration::from_millis(1500);

/// How often the stand-in's thread looks where the cursor is, in ms.
const LOOK_MS: u32 = 250;

/// The stand-in's timer for it.
const TIMER: usize = 0x7650;

/// Where the cursor rests and since when, and whether it was hidden.
#[derive(Debug)]
struct IdleCursor {
    at: (i32, i32),
    since: Instant,
    hidden: bool,
}

impl IdleCursor {
    fn new(now: Instant) -> Self {
        Self {
            at: (i32::MIN, i32::MIN),
            since: now,
            hidden: false,
        }
    }

    /// Notes where the cursor is. A move restarts the rest, and the cursor
    /// shows again; returns whether it moved.
    fn note(&mut self, at: (i32, i32), now: Instant) -> bool {
        let moved = at != self.at;
        if moved {
            (self.at, self.since, self.hidden) = (at, now, false);
        }
        moved
    }

    /// A look on the timer: notes where the cursor is, and whether to hide
    /// it now ([`should_hide`]).
    fn look(&mut self, at: (i32, i32), over_active: bool, now: Instant) -> bool {
        self.note(at, now);
        let hide = should_hide(over_active, self.hidden, now - self.since);
        if hide {
            self.hidden = true;
        }
        hide
    }

    /// `WM_SETCURSOR` over the picture: whether the cursor stays hidden
    /// (it was hidden and has not moved since).
    fn stays_hidden(&mut self, at: (i32, i32), now: Instant) -> bool {
        !self.note(at, now) && self.hidden
    }
}

/// Whether to hide the cursor: it rests over the picture of the active window and is not hidden
/// already. While the mouse is captured the window has hidden the cursor and it never moves.
fn should_hide(over_active: bool, hidden: bool, rested: Duration) -> bool {
    over_active && !hidden && rested >= REST
}

thread_local! {
    /// The cursor over this thread's stand-in, while the switch is on.
    static CURSOR: RefCell<Option<IdleCursor>> = const { RefCell::new(None) };
}

/// The switch's value: on unless `0` (or `off`, `false`, `no`).
fn on(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|off| v.eq_ignore_ascii_case(off))
    })
}

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var(SWITCH).ok();
        let on = on(value.as_deref());
        if on {
            tracing::info!(
                "the cursor hides after {} ms at rest over the game window ({SWITCH}=0 keeps it)",
                REST.as_millis()
            );
        }
        on
    })
}

/// Starts looking after the cursor over `window`, a stand-in made on this
/// thread, if the switch is on.
pub(super) fn watch(window: HWND) {
    if window.is_null() || !enabled() {
        return;
    }
    CURSOR.with(|c| *c.borrow_mut() = Some(IdleCursor::new(Instant::now())));
    // SAFETY: this thread's window; its messages come to `message`.
    unsafe { wm::SetTimer(window, TIMER, LOOK_MS, None) };
}

/// The stand-in's messages about the cursor, handled first: `Some` with the
/// result where it took one.
pub(super) fn message(hwnd: HWND, message: u32, wparam: WPARAM, lparam: LPARAM) -> Option<LRESULT> {
    match message {
        wm::WM_TIMER if wparam == TIMER => {
            let at = cursor()?;
            look(at, over_active(hwnd, at), Instant::now());
            Some(0)
        }
        // Keyboard and mouse play holds the cursor: the window shows none.
        wm::WM_SETCURSOR
            if (lparam & 0xFFFF) as u32 == wm::HTCLIENT
                && crate::modules::gameinput::cursor_grabbed() =>
        {
            // SAFETY: plain call, as `WM_SETCURSOR` asks of the window.
            unsafe { wm::SetCursor(std::ptr::null_mut()) };
            Some(1)
        }
        wm::WM_SETCURSOR if (lparam & 0xFFFF) as u32 == wm::HTCLIENT => {
            let at = cursor()?;
            let hidden = CURSOR.with(|c| {
                c.borrow_mut()
                    .as_mut()
                    .is_some_and(|c| c.stays_hidden(at, Instant::now()))
            });
            // SAFETY: plain call, as `WM_SETCURSOR` asks of the window.
            hidden.then(|| unsafe {
                wm::SetCursor(std::ptr::null_mut());
                1
            })
        }
        _ => None,
    }
}

/// A look on the timer: hides the cursor if it has rested at `at` over the
/// active picture long enough; returns whether it did.
fn look(at: (i32, i32), over_active: bool, now: Instant) -> bool {
    let hide = CURSOR.with(|c| {
        c.borrow_mut()
            .as_mut()
            .is_some_and(|c| c.look(at, over_active, now))
    });
    if hide {
        // SAFETY: plain call; the cursor is over this thread's window.
        unsafe { wm::SetCursor(std::ptr::null_mut()) };
    }
    hide
}

#[cfg(test)]
thread_local! {
    /// Where tests put the cursor, in place of the real one.
    static AT: std::cell::Cell<Option<(i32, i32)>> = const { std::cell::Cell::new(None) };
}

/// Where the cursor is on the screen.
fn cursor() -> Option<(i32, i32)> {
    #[cfg(test)]
    if let Some(at) = AT.with(std::cell::Cell::get) {
        return Some(at);
    }
    let mut at = POINT::default();
    // SAFETY: `at` receives the position.
    (unsafe { wm::GetCursorPos(&mut at) } != 0).then_some((at.x, at.y))
}

/// Whether `hwnd` is the active window and the screen point `at` is over
/// its picture (its client area), with no window of ours in front.
fn over_active(hwnd: HWND, (x, y): (i32, i32)) -> bool {
    let at = POINT { x, y };
    // SAFETY: plain queries of our window; the outputs are ours.
    unsafe {
        if wm::GetForegroundWindow() != hwnd || wm::WindowFromPoint(at) != hwnd {
            return false;
        }
        let (mut client, mut p) = (RECT::default(), at);
        if wm::GetClientRect(hwnd, &mut client) == 0 || ScreenToClient(hwnd, &mut p) == 0 {
            return false;
        }
        (client.left..client.right).contains(&p.x) && (client.top..client.bottom).contains(&p.y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// BareMetalVI's `a_cursor_hides_once_after_resting_over_the_active_window`.
    #[test]
    fn a_cursor_hides_once_after_resting_over_the_active_window() {
        let ms = Duration::from_millis;
        assert!(should_hide(true, false, REST));
        assert!(
            !should_hide(true, false, REST - ms(1)),
            "not rested long enough"
        );
        assert!(
            !should_hide(false, false, REST + ms(1)),
            "outside the picture or inactive"
        );
        assert!(
            !should_hide(true, true, REST + ms(1)),
            "hidden already until it moves"
        );
    }

    #[test]
    fn a_move_shows_the_cursor_and_starts_the_rest_again() {
        let t = Instant::now();
        let ms = Duration::from_millis;
        let mut c = IdleCursor::new(t);
        assert!(!c.look((10, 10), true, t), "it just came");
        assert!(!c.look((10, 10), true, t + REST - ms(1)));
        assert!(
            !c.look((10, 10), false, t + REST),
            "not over the active picture"
        );
        assert!(c.look((10, 10), true, t + REST), "rested over it");
        assert!(!c.look((10, 10), true, t + REST * 2), "hidden once");
        assert!(c.stays_hidden((10, 10), t + REST * 2), "not moved");
        assert!(!c.stays_hidden((11, 10), t + REST * 3), "moved: shown");
        assert!(!c.look((11, 10), true, t + REST * 4 - ms(1)));
        assert!(c.look((11, 10), true, t + REST * 4), "rested again");
    }

    #[test]
    fn the_switch_is_on_unless_turned_off() {
        for value in [None, Some(""), Some("1"), Some("on")] {
            assert!(on(value), "{value:?}");
        }
        for value in ["0", " 0 ", "off", "OFF", "false", "no"] {
            assert!(!on(Some(value)), "{value}");
        }
    }

    extern "system" fn test_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
        if let Some(result) = message(hwnd, msg, wparam, lparam) {
            return result;
        }
        // SAFETY: the default handling for our window.
        unsafe { wm::DefWindowProcW(hwnd, msg, wparam, lparam) }
    }

    /// A window as the stand-in is (its class cursor the arrow, `message`
    /// before the default procedure), never shown, so the real cursor is
    /// never over it: the cursor this thread asks for changes, and nothing
    /// on the screen does.
    #[test]
    fn the_window_keeps_a_hidden_cursor_hidden_until_it_moves() {
        use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
        use windows_sys::core::w;
        // SAFETY: our class and window on this thread; every message below
        // is handled before `SendMessageW` returns.
        unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            let arrow = wm::LoadCursorW(std::ptr::null_mut(), wm::IDC_ARROW);
            assert!(!arrow.is_null());
            let class = wm::WNDCLASSEXW {
                cbSize: size_of::<wm::WNDCLASSEXW>() as u32,
                lpfnWndProc: Some(test_proc),
                hInstance: instance,
                hCursor: arrow,
                lpszClassName: w!("Tarpon.idle-cursor-test"),
                ..std::mem::zeroed()
            };
            wm::RegisterClassExW(&class);
            let hwnd = wm::CreateWindowExW(
                0,
                class.lpszClassName,
                w!("idle cursor"),
                wm::WS_OVERLAPPEDWINDOW,
                0,
                0,
                64,
                64,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                instance,
                std::ptr::null(),
            );
            assert!(!hwnd.is_null());
            let set_cursor = |hit: u32| {
                wm::SendMessageW(
                    hwnd,
                    wm::WM_SETCURSOR,
                    hwnd as WPARAM,
                    (hit | (wm::WM_MOUSEMOVE << 16)) as LPARAM,
                )
            };
            let rest = |at: (i32, i32)| {
                AT.with(|a| a.set(Some(at)));
                let since = Instant::now() - REST;
                CURSOR.with(|c| {
                    let mut cursor = IdleCursor::new(since);
                    cursor.note(at, since);
                    *c.borrow_mut() = Some(cursor);
                });
            };
            let hidden = || CURSOR.with(|c| c.borrow().as_ref().is_some_and(|c| c.hidden));

            // Rested over the active picture: the timer's look hides it.
            rest((20, 30));
            wm::SetCursor(arrow);
            assert!(look((20, 30), true, Instant::now()));
            assert!(wm::GetCursor().is_null(), "hidden by the look");

            // The system asks again while it rests: it stays hidden.
            assert_eq!(set_cursor(wm::HTCLIENT), 1);
            assert!(wm::GetCursor().is_null(), "hidden while it rests");

            // It moves: shown again through the default procedure, with the
            // class cursor. (What that returns differs: TRUE on Windows, 0
            // under Wine.)
            AT.with(|a| a.set(Some((21, 30))));
            set_cursor(wm::HTCLIENT);
            assert_eq!(wm::GetCursor(), arrow, "shown once it moves");
            assert!(!hidden());

            // A look on the timer where the window is not the active one
            // (this one is never shown) leaves the cursor shown, however
            // long it rests.
            rest((21, 30));
            assert_eq!(wm::SendMessageW(hwnd, wm::WM_TIMER, TIMER, 0), 0);
            assert_eq!(wm::GetCursor(), arrow);
            assert!(!hidden());

            // With the switch off there is no state, and the default
            // procedure has every message.
            AT.with(|a| a.set(None));
            CURSOR.with(|c| *c.borrow_mut() = None);
            wm::SetCursor(std::ptr::null_mut());
            set_cursor(wm::HTCLIENT);
            assert_eq!(wm::GetCursor(), arrow);
            wm::DestroyWindow(hwnd);
        }
    }
}
