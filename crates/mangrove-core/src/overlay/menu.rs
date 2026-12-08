//! The menu: its state machine, the input that drives it, and its screen.

use super::registry::{Applied, DEFS, Id, Registry, Scope};
use super::screen::{Screen, color};

/// A press the menu understands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Key {
    Up,
    Down,
    Left,
    Right,
    /// A: change the entry (or choose it).
    Accept,
    /// B: close.
    Back,
}

/// What a press did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    Nothing,
    Changed(Id, Applied),
    Closed,
    /// Scroll the log console by this many rows (positive: older).
    Scroll(i32),
    /// Write the console's lines to a file.
    SaveConsole,
}

/// The entries: one per setting, then console focus, console save and close.
pub const ENTRIES: usize = DEFS.len() + 3;
const FOCUS: usize = DEFS.len();
const SAVE: usize = DEFS.len() + 1;
const CLOSE: usize = DEFS.len() + 2;

const IDS: [Id; DEFS.len()] = [
    Id::Hud,
    Id::HudCorner,
    Id::HudDetail,
    Id::Mvfg,
    Id::MvfgFrames,
    Id::Framegen,
    Id::TitleFgFps,
    Id::PresentComposite,
    Id::ConsoleCapture,
    Id::ConsoleShow,
    Id::ConsoleLevel,
    Id::ConsoleTarget,
    Id::ConsolePause,
];

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Menu {
    pub open: bool,
    pub cursor: usize,
    /// The log console has the D-pad: up and down scroll it.
    pub focus: bool,
}

impl Menu {
    pub fn open(&mut self) {
        self.open = true;
    }

    /// One press while open; a closed menu ignores everything.
    pub fn press(&mut self, registry: &Registry, key: Key) -> Effect {
        if !self.open {
            return Effect::Nothing;
        }
        if self.focus {
            return match key {
                Key::Up => Effect::Scroll(1),
                Key::Down => Effect::Scroll(-1),
                Key::Left => Effect::Scroll(10),
                Key::Right => Effect::Scroll(-10),
                Key::Accept | Key::Back => {
                    self.focus = false;
                    Effect::Nothing
                }
            };
        }
        let setting = IDS.get(self.cursor).copied();
        match key {
            Key::Up => {
                self.cursor = (self.cursor + ENTRIES - 1) % ENTRIES;
                Effect::Nothing
            }
            Key::Down => {
                self.cursor = (self.cursor + 1) % ENTRIES;
                Effect::Nothing
            }
            Key::Left | Key::Right | Key::Accept => match setting {
                Some(id) => {
                    let step = if key == Key::Left { -1 } else { 1 };
                    Effect::Changed(id, registry.step(id, step))
                }
                None if key == Key::Accept => match self.cursor {
                    FOCUS => {
                        self.focus = true;
                        Effect::Nothing
                    }
                    SAVE => Effect::SaveConsole,
                    _ => {
                        self.open = false;
                        Effect::Closed
                    }
                },
                None => Effect::Nothing,
            },
            Key::Back => {
                self.open = false;
                Effect::Closed
            }
        }
    }

    /// The menu as a screen.
    pub fn screen(&self, registry: &Registry) -> Screen {
        const COLS: u16 = 60;
        let mut s = Screen::new(COLS, ENTRIES as u16 + 9);
        s.put(0, 0, "MANGROVE MENU", color::WHITE, 0);
        s.put(
            0,
            1,
            "D-pad/arrows: move, change   A/Enter: change   B/Esc: close",
            color::GRAY,
            0,
        );
        for (i, id) in IDS.iter().enumerate() {
            let row = 3 + i as u16;
            let selected = i == self.cursor;
            let bg = if selected {
                color::SELECT
            } else {
                color::PANEL
            };
            if selected {
                s.fill_row(row, bg);
            }
            let def = &DEFS[*id as usize];
            let (now, pending) = registry.text(*id);
            s.put(0, row, if selected { ">" } else { " " }, color::WHITE, bg);
            s.put(2, row, def.label, color::WHITE, bg);
            let value = match pending {
                Some(p) => format!("{now} -> {p} after restart"),
                None => now,
            };
            let tint = match (def.scope, registry.pending(*id)) {
                (_, Some(_)) => color::ORANGE,
                (Scope::Restart, _) => color::YELLOW,
                _ => color::GREEN,
            };
            let at = COLS.saturating_sub(value.chars().count() as u16);
            s.put(at, row, &value, tint, bg);
        }
        let action_row = 3 + DEFS.len() as u16;
        for (i, label) in [
            (FOCUS, "Console: D-pad scrolls it (B returns)"),
            (SAVE, "Console: save to ~/Library/Logs"),
            (CLOSE, "Close menu"),
        ] {
            let row = action_row + (i - FOCUS) as u16;
            let bg = if self.cursor == i {
                color::SELECT
            } else {
                color::PANEL
            };
            if self.cursor == i {
                s.fill_row(row, bg);
            }
            s.put(2, row, label, color::WHITE, bg);
        }
        let note = action_row + 4;
        if self.focus {
            s.put(
                0,
                note - 1,
                "CONSOLE FOCUS: up/down scroll, left/right page, A/B return",
                color::CYAN,
                0,
            );
        } else if let Some(saved) = super::console::last_save() {
            let saved: String = saved.chars().take(usize::from(COLS)).collect();
            s.put(0, note - 1, &saved, color::CYAN, 0);
        }
        s.put(
            0,
            note,
            "Orange: waits for the next start (saved on close).",
            color::GRAY,
            0,
        );
        s.put(
            0,
            note + 1,
            "Yellow: only changes at the next start.",
            color::GRAY,
            0,
        );
        s.put(
            0,
            note + 2,
            "The game's own graphics settings are not here.",
            color::GRAY,
            0,
        );
        s
    }
}

/// The buttons and keys the menu reads, as of one poll.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Held {
    pub up: bool,
    pub down: bool,
    pub left: bool,
    pub right: bool,
    pub a: bool,
    pub b: bool,
    /// The controller combination that opens the menu: both bumpers and both
    /// stick clicks.
    pub chord: bool,
    /// The keyboard key that opens the menu (F10).
    pub menu_key: bool,
    /// The keyboard key that cycles the HUD (F9).
    pub hud_key: bool,
    /// The keyboard key that shows and hides the log console (F8).
    pub console_key: bool,
    /// Page up and page down on the keyboard: scroll the console.
    pub page_up: bool,
    pub page_down: bool,
    /// Whether anything at all on a pad or the keyboard is pressed or
    /// deflected: the game is shielded from input until all is released.
    pub any: bool,
}

/// What the input asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    ToggleMenu,
    CycleHud,
    ToggleConsole,
    /// Scroll the console (positive: older), whether or not the menu is open.
    Scroll(i32),
    Press(Key),
}

/// First repeat after a held direction, then the period.
const REPEAT_FIRST_MS: u64 = 400;
const REPEAT_MS: u64 = 110;

/// Turns polls into events: edges for every button, repeats for the D-pad,
/// and the shield that keeps the closing press away from the game.
#[derive(Debug, Clone, Default)]
pub struct Nav {
    before: Held,
    /// When each direction (up, down, left, right) is next due to repeat.
    due: [Option<u64>; 4],
    /// Set when the menu closed: input stays hidden from the game until
    /// everything is released.
    shield: bool,
}

impl Nav {
    /// Polls at `now_ms`; `open` is whether the menu is open now. Returns the
    /// events, and whether the game must see no input.
    pub fn update(&mut self, now_ms: u64, held: &Held, open: bool) -> (Vec<Event>, bool) {
        let mut events = Vec::new();
        let rose = |now: bool, before: bool| now && !before;
        if rose(held.chord, self.before.chord) || rose(held.menu_key, self.before.menu_key) {
            events.push(Event::ToggleMenu);
        }
        if rose(held.hud_key, self.before.hud_key) {
            events.push(Event::CycleHud);
        }
        if rose(held.console_key, self.before.console_key) {
            events.push(Event::ToggleConsole);
        }
        if rose(held.page_up, self.before.page_up) {
            events.push(Event::Scroll(10));
        }
        if rose(held.page_down, self.before.page_down) {
            events.push(Event::Scroll(-10));
        }
        if open {
            let dirs = [
                (held.up, self.before.up, Key::Up),
                (held.down, self.before.down, Key::Down),
                (held.left, self.before.left, Key::Left),
                (held.right, self.before.right, Key::Right),
            ];
            for (i, (now, before, key)) in dirs.into_iter().enumerate() {
                if !now {
                    self.due[i] = None;
                } else if !before {
                    events.push(Event::Press(key));
                    self.due[i] = Some(now_ms + REPEAT_FIRST_MS);
                } else if let Some(at) = self.due[i]
                    && now_ms >= at
                {
                    events.push(Event::Press(key));
                    self.due[i] = Some(now_ms + REPEAT_MS);
                }
            }
            if rose(held.a, self.before.a) {
                events.push(Event::Press(Key::Accept));
            }
            if rose(held.b, self.before.b) {
                events.push(Event::Press(Key::Back));
            }
        } else {
            self.due = [None; 4];
        }
        self.before = *held;
        let hide = open || self.shield;
        (events, hide)
    }

    /// The menu was closed (or opened) by an event this poll: shield the
    /// game from what is still held.
    pub fn set_shield(&mut self, held: &Held) {
        self.shield = held.any;
    }

    /// Whether the shield is up, after a poll that found `held`.
    pub fn refresh_shield(&mut self, held: &Held) {
        if !held.any {
            self.shield = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn registry(vars: &[(&str, &str)]) -> Registry {
        let map: HashMap<String, String> = vars
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect();
        Registry::from_lookup(|n| map.get(n).cloned())
    }

    #[test]
    fn a_closed_menu_ignores_presses() {
        let r = registry(&[("MANGROVE_HUD", "off")]);
        let mut m = Menu::default();
        assert_eq!(m.press(&r, Key::Accept), Effect::Nothing);
        assert_eq!(r.get(Id::Hud), 0);
    }

    #[test]
    fn the_cursor_wraps_over_the_settings_and_the_close_entry() {
        let r = registry(&[]);
        let mut m = Menu::default();
        m.open();
        m.press(&r, Key::Up);
        assert_eq!(m.cursor, ENTRIES - 1);
        m.press(&r, Key::Down);
        assert_eq!(m.cursor, 0);
        for _ in 0..ENTRIES {
            m.press(&r, Key::Down);
        }
        assert_eq!(m.cursor, 0);
    }

    #[test]
    fn left_right_and_accept_change_the_selected_setting() {
        let r = registry(&[("MANGROVE_HUD", "off")]);
        let mut m = Menu::default();
        m.open();
        assert_eq!(
            m.press(&r, Key::Right),
            Effect::Changed(Id::Hud, Applied::Live)
        );
        assert_eq!(r.get(Id::Hud), 1);
        m.press(&r, Key::Accept);
        assert_eq!(r.get(Id::Hud), 0, "native and off go round");
        m.press(&r, Key::Left);
        assert_eq!(r.get(Id::Hud), 1);
        m.press(&r, Key::Down);
        assert_eq!(
            m.press(&r, Key::Right),
            Effect::Changed(Id::HudCorner, Applied::Live)
        );
        assert_eq!(r.get(Id::HudCorner), 1);
        m.press(&r, Key::Down);
        m.press(&r, Key::Accept);
        assert_eq!(r.get(Id::HudDetail), 1);
        m.press(&r, Key::Down);
        // The fourth entry is MVFG, off at the start: on needs a restart.
        assert_eq!(
            m.press(&r, Key::Accept),
            Effect::Changed(Id::Mvfg, Applied::Restart)
        );
        assert!(!r.get_bool(Id::Mvfg));
        assert_eq!(r.pending(Id::Mvfg), Some(1));
    }

    #[test]
    fn b_and_the_close_entry_close_the_menu() {
        let r = registry(&[]);
        let mut m = Menu::default();
        m.open();
        assert_eq!(m.press(&r, Key::Back), Effect::Closed);
        assert!(!m.open);
        m.open();
        m.press(&r, Key::Up);
        assert_eq!(
            m.press(&r, Key::Right),
            Effect::Nothing,
            "left and right do nothing on Close"
        );
        assert!(m.open);
        assert_eq!(m.press(&r, Key::Accept), Effect::Closed);
        assert!(!m.open);
    }

    #[test]
    fn the_screen_shows_every_setting_the_cursor_and_restart_notes() {
        let r = registry(&[]);
        let mut m = Menu::default();
        m.open();
        r.set(Id::Mvfg, 1);
        r.set(Id::Hud, 0);
        let s = m.screen(&r);
        let text = s.text();
        assert_eq!(text[0], "MANGROVE MENU");
        assert!(
            text[3].starts_with("> HUD") && text[3].ends_with("off"),
            "{}",
            text[3]
        );
        assert!(
            text[6].contains("Frame generation (MVFG)")
                && text[6].ends_with("off -> on after restart")
        );
        assert!(text.iter().any(|l| l.contains("Close menu")));
        assert!(
            text.iter()
                .any(|l| l.contains("graphics settings are not here"))
        );
        // The selected row has the highlight behind its first cell.
        assert_eq!(
            s.cells[3 * usize::from(s.cols)] >> 12 & 15,
            u32::from(color::SELECT)
        );
        assert_eq!(s.cells[4 * usize::from(s.cols)] >> 12 & 15, 0);
    }

    fn held(f: impl Fn(&mut Held)) -> Held {
        let mut h = Held::default();
        f(&mut h);
        h.any = true;
        h
    }

    #[test]
    fn the_chord_and_the_key_toggle_on_their_rising_edge_only() {
        let mut n = Nav::default();
        let chord = held(|h| h.chord = true);
        assert_eq!(n.update(0, &chord, false).0, [Event::ToggleMenu]);
        assert!(
            n.update(8, &chord, false).0.is_empty(),
            "holding it again does nothing"
        );
        n.update(16, &Held::default(), false);
        assert_eq!(
            n.update(24, &held(|h| h.menu_key = true), false).0,
            [Event::ToggleMenu]
        );
        assert_eq!(
            n.update(32, &held(|h| h.hud_key = true), false).0,
            [Event::CycleHud]
        );
    }

    #[test]
    fn buttons_press_once_and_the_dpad_repeats_after_a_pause() {
        let mut n = Nav::default();
        let down = held(|h| h.down = true);
        assert_eq!(n.update(0, &down, true).0, [Event::Press(Key::Down)]);
        assert!(n.update(100, &down, true).0.is_empty());
        assert!(n.update(399, &down, true).0.is_empty());
        assert_eq!(n.update(400, &down, true).0, [Event::Press(Key::Down)]);
        assert!(n.update(500, &down, true).0.is_empty());
        assert_eq!(n.update(510, &down, true).0, [Event::Press(Key::Down)]);
        // Released: the repeat is gone and a new press is a first press.
        n.update(520, &Held::default(), true);
        assert_eq!(n.update(530, &down, true).0, [Event::Press(Key::Down)]);
        let a = held(|h| h.a = true);
        assert_eq!(n.update(540, &a, true).0, [Event::Press(Key::Accept)]);
        assert!(n.update(2000, &a, true).0.is_empty(), "A does not repeat");
        assert_eq!(
            n.update(2008, &held(|h| h.b = true), true).0,
            [Event::Press(Key::Back)]
        );
    }

    #[test]
    fn a_closed_menu_makes_no_press_events() {
        let mut n = Nav::default();
        let (events, hide) = n.update(0, &held(|h| h.a = true), false);
        assert!(events.is_empty());
        assert!(!hide);
    }

    #[test]
    fn the_game_is_shielded_while_open_and_until_the_closing_press_is_released() {
        let mut n = Nav::default();
        let b = held(|h| h.b = true);
        assert!(n.update(0, &b, true).1, "open: hidden");
        // The press closed the menu; B is still down.
        n.set_shield(&b);
        let (_, hide) = n.update(8, &b, false);
        assert!(hide, "still held: hidden");
        n.refresh_shield(&b);
        assert!(n.update(16, &b, false).1);
        n.refresh_shield(&Held::default());
        assert!(
            !n.update(24, &Held::default(), false).1,
            "released: the game sees input again"
        );
    }

    #[test]
    fn the_console_entries_focus_scroll_save_and_return() {
        let r = registry(&[]);
        let mut m = Menu::default();
        m.open();
        for _ in 0..DEFS.len() {
            m.press(&r, Key::Down);
        }
        assert_eq!(m.cursor, DEFS.len());
        // Accept on the focus entry: the D-pad now scrolls and stays open.
        assert_eq!(m.press(&r, Key::Accept), Effect::Nothing);
        assert!(m.focus);
        assert_eq!(m.press(&r, Key::Up), Effect::Scroll(1));
        assert_eq!(m.press(&r, Key::Down), Effect::Scroll(-1));
        assert_eq!(m.press(&r, Key::Left), Effect::Scroll(10));
        assert_eq!(m.press(&r, Key::Right), Effect::Scroll(-10));
        assert_eq!(m.cursor, DEFS.len(), "scrolling does not move the cursor");
        assert!(
            m.screen(&r)
                .text()
                .iter()
                .any(|l| l.contains("CONSOLE FOCUS"))
        );
        assert_eq!(m.press(&r, Key::Back), Effect::Nothing);
        assert!(
            !m.focus && m.open,
            "B returns from the focus, the menu stays"
        );
        // The next entry saves.
        m.press(&r, Key::Down);
        assert_eq!(m.press(&r, Key::Accept), Effect::SaveConsole);
        assert!(m.open);
    }

    #[test]
    fn the_console_settings_change_live_and_page_keys_scroll_without_the_menu() {
        let r = registry(&[("MANGROVE_CONSOLE_LEVEL", "info")]);
        assert_eq!(r.get(Id::ConsoleLevel), 2);
        assert_eq!(r.set(Id::ConsoleTarget, 2), Applied::Live);
        assert_eq!(r.get(Id::ConsoleTarget), 2);
        assert!(!r.get_bool(Id::ConsoleCapture));
        let mut n = Nav::default();
        let (events, _) = n.update(0, &held(|h| h.page_up = true), false);
        assert_eq!(events, [Event::Scroll(10)]);
        let (events, _) = n.update(8, &held(|h| h.console_key = true), false);
        assert_eq!(events, [Event::ToggleConsole]);
    }
}
