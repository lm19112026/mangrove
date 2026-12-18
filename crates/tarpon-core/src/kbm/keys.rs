//! Physical key positions.
//!
//! A key is its scan code (`0xE0xx` when extended), which follows the
//! key's place on the board: on a German layout the cap marked Y sits where a
//! US board has Z, and has the same scan code as that Z. Names are the US
//! positions (`KeyZ` is the Z of a US board, the Y cap of a German one).
//! Mouse buttons and the wheel are keys too, in their own range.

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key(pub u16);

impl Key {
    pub const MOUSE_LEFT: Key = Key(0x1001);
    pub const MOUSE_RIGHT: Key = Key(0x1002);
    pub const MOUSE_MIDDLE: Key = Key(0x1003);
    pub const MOUSE_X1: Key = Key(0x1004);
    pub const MOUSE_X2: Key = Key(0x1005);
    pub const WHEEL_UP: Key = Key(0x1010);
    pub const WHEEL_DOWN: Key = Key(0x1011);
    pub const ESCAPE: Key = Key(0x01);
    pub const F5: Key = Key(0x3F);
    pub const F6: Key = Key(0x40);
    pub const F10: Key = Key(0x44);
    pub const ALT_LEFT: Key = Key(0x38);
    pub const ALT_RIGHT: Key = Key(0xE038);

    /// The key for a scan code as the host reports it. `None` for zero
    /// (unknown) and anything past the table's range.
    pub fn from_scan(scan: u32) -> Option<Key> {
        let k = match scan {
            0x01..=0x58 => scan as u16,
            0xE000..=0xE0FF if (scan & 0xFF) != 0 => scan as u16,
            _ => return None,
        };
        Some(Key(k))
    }

    /// From a host key state: the scan code, or, when the host gave none,
    /// the US position of a letter or digit by its virtual key.
    pub fn from_host(scan: u32, virtual_key: u8) -> Option<Key> {
        // Wine's Mac driver marks only the right Ctrl and right Alt as
        // extended: Up arrives as scan 0x48, the same as numpad 8. The
        // virtual key tells them apart: these exist only on the grey
        // cluster (numpad 8 is VK_NUMPAD8 while NumLock is on), and the
        // left and right Shift, Ctrl and Alt have their own virtual keys.
        // Where the host's scan-to-key tables return the first match (left
        // Ctrl for right Ctrl), the virtual key still names the right one.
        if let Some(k) = extended_by_virtual_key(virtual_key) {
            return Some(k);
        }
        Key::from_scan(scan).or_else(|| match virtual_key {
            b'A'..=b'Z' => NAMES
                .iter()
                .find(|(n, _)| {
                    n.len() == 4 && n.as_bytes()[3] == virtual_key && n.starts_with("Key")
                })
                .map(|(_, k)| Key(*k)),
            b'1'..=b'9' => Some(Key(u16::from(virtual_key - b'1') + 0x02)),
            b'0' => Some(Key(0x0B)),
            _ => None,
        })
    }

    /// Every keyboard key with a name (no mouse buttons or wheel).
    pub fn keyboard_names() -> impl Iterator<Item = (&'static str, Key)> {
        NAMES
            .iter()
            .filter(|(_, k)| *k < 0x1000)
            .map(|(n, k)| (*n, Key(*k)))
    }

    pub fn is_mouse(self) -> bool {
        (0x1000..0x1100).contains(&self.0)
    }

    /// `KeyW`, `Digit1`, `Space`, `Mouse1`, `WheelUp`, `sc:0x15`, ... (case
    /// does not matter).
    pub fn parse(name: &str) -> Option<Key> {
        let name = name.trim();
        if let Some(hex) = name
            .strip_prefix("sc:")
            .or_else(|| name.strip_prefix("SC:"))
        {
            let v = u32::from_str_radix(hex.trim().trim_start_matches("0x"), 16).ok()?;
            return Key::from_scan(v);
        }
        NAMES
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, k)| Key(*k))
    }

    /// The name, for log lines.
    pub fn name(self) -> String {
        NAMES
            .iter()
            .find(|(_, k)| *k == self.0)
            .map_or_else(|| format!("sc:{:#x}", self.0), |(n, _)| (*n).to_owned())
    }
}

/// Keys the virtual key names exactly: the grey cluster (PgUp .. Down, Insert,
/// Delete) and the left/right modifiers.
fn extended_by_virtual_key(vk: u8) -> Option<Key> {
    let scan = match vk {
        0x21 => 0xE049, // PageUp
        0x22 => 0xE051, // PageDown
        0x23 => 0xE04F, // End
        0x24 => 0xE047, // Home
        0x25 => 0xE04B, // Left
        0x26 => 0xE048, // Up
        0x27 => 0xE04D, // Right
        0x28 => 0xE050, // Down
        0x2D => 0xE052, // Insert
        0x2E => 0xE053, // Delete
        0xA0 => 0x2A,   // ShiftLeft
        0xA1 => 0x36,   // ShiftRight
        0xA2 => 0x1D,   // ControlLeft
        0xA3 => 0xE01D, // ControlRight
        0xA4 => 0x38,   // AltLeft
        0xA5 => 0xE038, // AltRight (AltGr on some layouts)
        _ => return None,
    };
    Some(Key(scan))
}

const NAMES: &[(&str, u16)] = &[
    ("Escape", 0x01),
    ("Digit1", 0x02),
    ("Digit2", 0x03),
    ("Digit3", 0x04),
    ("Digit4", 0x05),
    ("Digit5", 0x06),
    ("Digit6", 0x07),
    ("Digit7", 0x08),
    ("Digit8", 0x09),
    ("Digit9", 0x0A),
    ("Digit0", 0x0B),
    ("Minus", 0x0C),
    ("Equal", 0x0D),
    ("Backspace", 0x0E),
    ("Tab", 0x0F),
    ("KeyQ", 0x10),
    ("KeyW", 0x11),
    ("KeyE", 0x12),
    ("KeyR", 0x13),
    ("KeyT", 0x14),
    ("KeyY", 0x15),
    ("KeyU", 0x16),
    ("KeyI", 0x17),
    ("KeyO", 0x18),
    ("KeyP", 0x19),
    ("BracketLeft", 0x1A),
    ("BracketRight", 0x1B),
    ("Enter", 0x1C),
    ("ControlLeft", 0x1D),
    ("KeyA", 0x1E),
    ("KeyS", 0x1F),
    ("KeyD", 0x20),
    ("KeyF", 0x21),
    ("KeyG", 0x22),
    ("KeyH", 0x23),
    ("KeyJ", 0x24),
    ("KeyK", 0x25),
    ("KeyL", 0x26),
    ("Semicolon", 0x27),
    ("Quote", 0x28),
    ("Backquote", 0x29),
    ("ShiftLeft", 0x2A),
    ("Backslash", 0x2B),
    ("KeyZ", 0x2C),
    ("KeyX", 0x2D),
    ("KeyC", 0x2E),
    ("KeyV", 0x2F),
    ("KeyB", 0x30),
    ("KeyN", 0x31),
    ("KeyM", 0x32),
    ("Comma", 0x33),
    ("Period", 0x34),
    ("Slash", 0x35),
    ("ShiftRight", 0x36),
    ("AltLeft", 0x38),
    ("Space", 0x39),
    ("CapsLock", 0x3A),
    ("F1", 0x3B),
    ("F2", 0x3C),
    ("F3", 0x3D),
    ("F4", 0x3E),
    ("F5", 0x3F),
    ("F6", 0x40),
    ("F7", 0x41),
    ("F8", 0x42),
    ("F9", 0x43),
    ("F10", 0x44),
    ("IntlBackslash", 0x56),
    ("F11", 0x57),
    ("F12", 0x58),
    ("ControlRight", 0xE01D),
    ("AltRight", 0xE038),
    ("Home", 0xE047),
    ("ArrowUp", 0xE048),
    ("PageUp", 0xE049),
    ("ArrowLeft", 0xE04B),
    ("ArrowRight", 0xE04D),
    ("End", 0xE04F),
    ("ArrowDown", 0xE050),
    ("PageDown", 0xE051),
    ("Insert", 0xE052),
    ("Delete", 0xE053),
    ("Mouse1", 0x1001),
    ("Mouse2", 0x1002),
    ("Mouse3", 0x1003),
    ("Mouse4", 0x1004),
    ("Mouse5", 0x1005),
    ("WheelUp", 0x1010),
    ("WheelDown", 0x1011),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_scan_codes_agree() {
        assert_eq!(Key::parse("KeyW"), Some(Key(0x11)));
        assert_eq!(Key::parse("keyw"), Some(Key(0x11)));
        assert_eq!(Key::parse("sc:0x15"), Some(Key(0x15)));
        assert_eq!(Key::parse("sc:0xE048"), Some(Key(0xE048)));
        assert_eq!(Key::parse("Mouse1"), Some(Key::MOUSE_LEFT));
        assert_eq!(Key::parse("Banana"), None);
        assert_eq!(Key::parse("sc:zz"), None);
        assert_eq!(Key::parse("sc:0x0"), None);
        assert_eq!(Key::parse("sc:0xFFFFFFFF"), None);
        assert_eq!(Key(0x11).name(), "KeyW");
        let mut seen = std::collections::BTreeSet::new();
        for (n, k) in NAMES {
            assert!(seen.insert(*k), "{n} repeats a code");
            assert_eq!(Key::parse(n), Some(Key(*k)), "{n}");
        }
    }

    #[test]
    fn a_german_y_cap_and_a_us_z_are_the_same_position() {
        // German layout: the Y cap has VK 'Y' and the scan code of a US Z.
        let german = Key::from_host(0x2C, b'Y');
        let us = Key::from_host(0x2C, b'Z');
        assert_eq!(german, us);
        assert_eq!(german, Key::parse("KeyZ"));
        // The scan code decides, never the virtual key.
        assert_ne!(Key::from_host(0x15, b'Z'), us);
        // Without a scan code a letter falls back to its US position.
        assert_eq!(Key::from_host(0, b'W'), Key::parse("KeyW"));
        assert_eq!(Key::from_host(0, 0xFF), None);
    }

    #[test]
    fn arrows_survive_a_host_that_marks_nothing_extended() {
        // Wine on the Mac: Up is scan 0x48 and VK_UP, no 0xE0 prefix.
        assert_eq!(Key::from_host(0x48, 0x26), Key::parse("ArrowUp"));
        assert_eq!(Key::from_host(0x4B, 0x25), Key::parse("ArrowLeft"));
        assert_eq!(Key::from_host(0x53, 0x2E), Key::parse("Delete"));
        assert_eq!(Key::from_host(0x47, 0x24), Key::parse("Home"));
        // A host that does mark them gives the same keys.
        assert_eq!(Key::from_host(0xE048, 0x26), Key::parse("ArrowUp"));
        // Numpad 8 shares scan 0x48 but is not the arrow.
        assert_ne!(Key::from_host(0x48, 0x68), Key::parse("ArrowUp"));
        assert_eq!(Key::from_host(0x48, 0x68), Some(Key(0x48)));
        // Every one of the ten maps to a named key.
        for vk in [0x21u8, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E] {
            let k = Key::from_host(0x40, vk).unwrap();
            assert!(NAMES.iter().any(|(_, c)| *c == k.0), "{vk:#x}");
        }
    }

    #[test]
    fn left_and_right_modifiers_follow_their_virtual_keys_whatever_scan_the_host_gives() {
        // A host that returns the first match for the scan code: 0x1D for
        // both Ctrls, 0x38 for both Alts.
        assert_eq!(Key::from_host(0x1D, 0xA2), Key::parse("ControlLeft"));
        assert_eq!(Key::from_host(0x1D, 0xA3), Key::parse("ControlRight"));
        assert_eq!(Key::from_host(0x38, 0xA4), Key::parse("AltLeft"));
        assert_eq!(Key::from_host(0x38, 0xA5), Key::parse("AltRight"));
        assert_eq!(Key::from_host(0x2A, 0xA0), Key::parse("ShiftLeft"));
        assert_eq!(Key::from_host(0x2A, 0xA1), Key::parse("ShiftRight"));
        // The generic modifier virtual keys fall back to the scan code.
        assert_eq!(Key::from_host(0x1D, 0x11), Key::parse("ControlLeft"));
    }
}
