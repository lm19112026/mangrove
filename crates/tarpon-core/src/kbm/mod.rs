//! Keyboard and mouse play (`TARPON_KBM=1`), as pure logic.
//!
//! Nothing here touches the host: the parts that do (raw input, the cursor)
//! live in `tarpon-hle` and call into these.

pub mod bindings;
pub mod engine;
pub mod keys;
pub mod mouse;
pub mod pad;
pub mod ramp;

use std::sync::OnceLock;

/// What `TARPON_KBM` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Today's behaviour, byte for byte.
    Off,
    /// Keys, buttons and menus through the virtual pad; the mouse drives
    /// the right stick.
    Pad,
}

/// The value of `TARPON_KBM`: unset, empty, `0`, `off` or `false` is off,
/// `1` (or `on`, `true`, `pad`) keyboard and mouse as a pad. Anything else is
/// off, with the text returned as the error.
pub fn parse_mode(value: Option<&str>) -> Result<Mode, String> {
    let Some(v) = value.map(str::trim) else {
        return Ok(Mode::Off);
    };
    match v.to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" => Ok(Mode::Off),
        "1" | "on" | "true" | "pad" => Ok(Mode::Pad),
        _ => Err(v.to_owned()),
    }
}

/// The mode with the unattended-run rule applied: `TARPON_KEYS` or
/// `TARPON_KEYS_FILE` set keeps it off.
pub fn resolve_mode(kbm: Option<&str>, keys_script: bool) -> (Mode, Option<String>) {
    match parse_mode(kbm) {
        Ok(Mode::Off) => (Mode::Off, None),
        Ok(_) if keys_script => (
            Mode::Off,
            Some("TARPON_KBM stays off: TARPON_KEYS or TARPON_KEYS_FILE is set".into()),
        ),
        Ok(mode) => (mode, None),
        Err(v) => (
            Mode::Off,
            Some(format!("TARPON_KBM={v:?} is not 0 or 1; it stays off")),
        ),
    }
}

/// The mode of this process, read once. Off costs one `OnceLock` read.
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let kbm = std::env::var("TARPON_KBM").ok();
        let script = ["TARPON_KEYS", "TARPON_KEYS_FILE"]
            .iter()
            .any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()));
        let (mode, note) = resolve_mode(kbm.as_deref(), script);
        if let Some(note) = note {
            tracing::info!("{note}");
        }
        mode
    })
}

/// Whether keyboard and mouse play is on at all.
pub fn enabled() -> bool {
    mode() != Mode::Off
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_asked_for() {
        for off in [None, Some(""), Some("0"), Some(" off "), Some("false")] {
            assert_eq!(parse_mode(off), Ok(Mode::Off), "{off:?}");
        }
        assert_eq!(parse_mode(Some("1")), Ok(Mode::Pad));
        assert!(parse_mode(Some("2")).is_err());
        assert!(parse_mode(Some("3")).is_err());
        assert!(parse_mode(Some("yes please")).is_err());
    }

    #[test]
    fn an_unattended_script_keeps_it_off() {
        let (mode, note) = resolve_mode(Some("1"), true);
        assert_eq!(mode, Mode::Off);
        assert!(note.is_some());
        assert_eq!(resolve_mode(Some("1"), false), (Mode::Pad, None));
        assert_eq!(resolve_mode(None, true), (Mode::Off, None));
        assert_eq!(resolve_mode(Some("junk"), false).0, Mode::Off);
    }
}
