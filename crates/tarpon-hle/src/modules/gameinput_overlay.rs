//! The overlay's input: the combination and keys that open the menu, and the
//! hiding of every pad and key from the title while it is open.
//!
//! A wrapper around the host source (outermost, over the script and
//! multiplayer wrappers), so what the title sees is what the menu left.
//!
//! * Controller: both bumpers and both stick clicks together open and close
//!   the menu. In the menu: D-pad to move and change, A to change, B to close.
//! * Keyboard: F10 opens and closes it, F9 cycles the HUD (off, compact,
//!   full), F8 shows and hides the log console, PgUp and PgDn scroll it; arrows, Enter and Backspace or Esc work in the menu like the pad.

use super::{
    A, B, DOWN, KeyState, LEFT, LEFT_SHOULDER, LEFT_STICK, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, Source, UP,
};
use tarpon_core::overlay::{self, Held};

const VK_BACK: u8 = 0x08;
const VK_RETURN: u8 = 0x0D;
const VK_ESCAPE: u8 = 0x1B;
const VK_LEFT: u8 = 0x25;
const VK_UP: u8 = 0x26;
const VK_RIGHT: u8 = 0x27;
const VK_DOWN: u8 = 0x28;
const VK_PRIOR: u8 = 0x21;
const VK_NEXT: u8 = 0x22;
const VK_F8: u8 = 0x77;
const VK_F9: u8 = 0x78;
const VK_F10: u8 = 0x79;

const CHORD: u32 = LEFT_SHOULDER | RIGHT_SHOULDER | LEFT_STICK | RIGHT_STICK;

/// A stick or trigger past this counts as touched (the game stays shielded
/// until it is let go).
const TOUCHED: f32 = 0.5;

pub(super) fn wrap(source: Box<dyn Source>) -> Box<dyn Source> {
    Box::new(Overlay {
        inner: source,
        buttons: 0,
        touched: false,
        hide: false,
    })
}

struct Overlay {
    inner: Box<dyn Source>,
    /// The buttons of every pad in the poll under way, and whether a stick
    /// or trigger is in use.
    buttons: u32,
    touched: bool,
    /// Whether the title sees nothing: decided by the last poll's keys.
    hide: bool,
}

/// What the menu reads from one poll.
pub(super) fn held(buttons: u32, touched: bool, keys: &[KeyState]) -> Held {
    let key = |vk: u8| keys.iter().any(|k| k.virtual_key == vk);
    Held {
        up: buttons & UP != 0 || key(VK_UP),
        down: buttons & DOWN != 0 || key(VK_DOWN),
        left: buttons & LEFT != 0 || key(VK_LEFT),
        right: buttons & RIGHT != 0 || key(VK_RIGHT),
        a: buttons & A != 0 || key(VK_RETURN),
        b: buttons & B != 0 || key(VK_BACK) || key(VK_ESCAPE),
        chord: buttons & CHORD == CHORD,
        menu_key: key(VK_F10),
        hud_key: key(VK_F9),
        console_key: key(VK_F8),
        page_up: key(VK_PRIOR),
        page_down: key(VK_NEXT),
        any: buttons != 0 || touched || !keys.is_empty(),
    }
}

fn touched(pad: &PadState) -> bool {
    [
        pad.left_trigger,
        pad.right_trigger,
        pad.left_x,
        pad.left_y,
        pad.right_x,
        pad.right_y,
    ]
    .iter()
    .any(|v| v.abs() > TOUCHED)
}

impl Source for Overlay {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        if slot == 0 {
            self.buttons = 0;
            self.touched = false;
        }
        let pad = self.inner.pad(slot)?;
        self.buttons |= pad.buttons;
        self.touched |= touched(&pad);
        Some(if self.hide { PadState::default() } else { pad })
    }

    fn keys(&mut self) -> Vec<KeyState> {
        let keys = self.inner.keys();
        self.hide = overlay::input(&held(self.buttons, self.touched, &keys));
        if self.hide { Vec::new() } else { keys }
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn scripted_keys(&mut self) -> Vec<KeyState> {
        self.inner.scripted_keys()
    }

    fn kbm(&mut self) -> Option<super::KbmHost> {
        self.inner.kbm()
    }

    fn rumble(&mut self, slot: usize, low: u16, high: u16) {
        self.inner.rumble(slot, low, high);
    }

    fn rumbler(&self) -> super::Rumbler {
        self.inner.rumbler()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        buttons: u32,
        keys: Vec<KeyState>,
    }

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            (slot == 0).then(|| PadState {
                buttons: self.buttons,
                left_x: 1.0,
                ..PadState::default()
            })
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.keys.clone()
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16) {}
    }

    fn key(vk: u8) -> KeyState {
        KeyState {
            virtual_key: vk,
            ..KeyState::default()
        }
    }

    #[test]
    fn buttons_and_keys_map_to_the_menus_input() {
        let h = held(A | UP, false, &[]);
        assert!(h.a && h.up && !h.b && !h.down && !h.chord && h.any);
        let h = held(0, false, &[key(VK_ESCAPE), key(VK_DOWN), key(VK_F10)]);
        assert!(h.b && h.down && h.menu_key && !h.hud_key && h.any);
        assert!(held(0, false, &[key(VK_F9)]).hud_key);
        let h = held(0, false, &[key(VK_F8), key(VK_PRIOR)]);
        assert!(h.console_key && h.page_up && !h.page_down);
        assert!(held(0, false, &[key(VK_NEXT)]).page_down);
        assert!(held(0, false, &[key(VK_RETURN)]).a);
        assert!(held(0, false, &[key(VK_BACK)]).b);
        // The chord needs all four, and none alone is it.
        assert!(held(CHORD, false, &[]).chord);
        for missing in [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_STICK, RIGHT_STICK] {
            assert!(!held(CHORD & !missing, false, &[]).chord);
        }
        // Nothing pressed: nothing held, unless a stick is in use.
        assert!(!held(0, false, &[]).any);
        assert!(held(0, true, &[]).any);
    }

    #[test]
    fn a_pad_is_touched_by_a_big_deflection_only() {
        assert!(!touched(&PadState {
            left_x: 0.2,
            right_y: -0.4,
            ..PadState::default()
        }));
        assert!(touched(&PadState {
            right_trigger: 0.9,
            ..PadState::default()
        }));
        assert!(touched(&PadState {
            left_y: -0.8,
            ..PadState::default()
        }));
    }

    #[test]
    fn the_title_sees_the_pad_until_the_menu_opens_and_after_it_closes() {
        let mut w = wrap(Box::new(Fake {
            buttons: A,
            keys: vec![],
        }));
        // Before: the pad passes through, stick and all.
        let p = w.pad(0).unwrap();
        assert_eq!((p.buttons, p.left_x), (A, 1.0));
        assert!(w.keys().is_empty());
        // F10 opens the menu (the keys of this poll are the opening press).
        let mut w = wrap(Box::new(Fake {
            buttons: 0,
            keys: vec![key(VK_F10)],
        }));
        w.pad(0);
        assert!(w.keys().is_empty(), "the opening key is not passed on");
        assert!(overlay::menu_open());
        // Open: the pad is neutral, other slots stay empty, no keys.
        let p = w.pad(0).unwrap();
        assert_eq!(p, PadState::default());
        assert!(w.pad(1).is_none());
        assert!(w.keys().is_empty());
        // F10 again (a fresh press) closes it; the wrapper is rebuilt with the
        // key up in between.
        let mut up = wrap(Box::new(Fake {
            buttons: 0,
            keys: vec![],
        }));
        up.pad(0);
        up.keys();
        let mut down = wrap(Box::new(Fake {
            buttons: 0,
            keys: vec![key(VK_F10)],
        }));
        down.pad(0);
        down.keys();
        assert!(!overlay::menu_open());
    }
}
