//! The runtime registry of the settings the menu changes.
//!
//! Each setting is an environment variable read once at the start (the same
//! rules its old `OnceLock` read had) and held in an atomic, so the menu can
//! change it while the title runs. Without the menu the values are the
//! environment's and never change. A change that cannot take effect while
//! running (see [`Scope`]) waits as a pending value for the next start, which
//! [`crate::settings`] keeps in the config file.

use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

/// How a setting's value is written and read.
#[derive(Debug, Clone, Copy)]
pub enum Kind {
    /// 0 or 1. `default_on`: on unless the variable is `0`; else on when it
    /// is set and not `0` (as `crate::switch` in `mangrove-gpu` reads them).
    Bool { default_on: bool },
    /// One of `names` (the value is the index), by name ignoring case, or by
    /// an alias. An unknown value is `default`.
    Choice {
        names: &'static [&'static str],
        aliases: &'static [(&'static str, i64)],
        default: i64,
    },
    /// A whole number; out of range is clamped, unparsable is `default`.
    Int { min: i64, max: i64, default: i64 },
}

/// When a changed value takes effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// At once.
    Live,
    /// At once when not above the value the run started with (what was
    /// built at the start stays enough); above it needs a restart.
    NotAboveStart,
    /// Only at the next start.
    Restart,
}

/// One setting.
#[derive(Debug, Clone, Copy)]
pub struct Def {
    /// The environment variable, which is also the key in the config file.
    pub env: &'static str,
    pub label: &'static str,
    pub kind: Kind,
    pub scope: Scope,
}

/// The settings, in the menu's order. [`Id`] indexes this table.
pub const DEFS: &[Def] = &[
    Def {
        env: "MANGROVE_HUD",
        label: "HUD",
        kind: Kind::Choice {
            names: &["off", "native"],
            // The in-frame HUD (`compact`, `full`) is gone; its names still
            // read, as the native one (see [`legacy_hud_value`]).
            aliases: &[
                ("0", 0),
                ("false", 0),
                ("1", 1),
                ("2", 1),
                ("on", 1),
                ("true", 1),
                ("compact", 1),
                ("full", 1),
            ],
            default: 1,
        },
        scope: Scope::Live,
    },
    Def {
        env: "MANGROVE_HUD_CORNER",
        label: "HUD corner",
        kind: Kind::Choice {
            names: &["tl", "tr", "bl", "br"],
            aliases: &[
                ("top-left", 0),
                ("0", 0),
                ("top-right", 1),
                ("1", 1),
                ("bottom-left", 2),
                ("2", 2),
                ("bottom-right", 3),
                ("3", 3),
            ],
            default: 0,
        },
        scope: Scope::Live,
    },
    Def {
        env: "MANGROVE_HUD_DETAIL",
        label: "HUD detail",
        kind: Kind::Choice {
            names: &["full", "min"],
            aliases: &[],
            default: 0,
        },
        scope: Scope::Live,
    },
    Def {
        env: "MANGROVE_MVFG",
        label: "Frame generation (MVFG)",
        kind: Kind::Bool { default_on: false },
        scope: Scope::NotAboveStart,
    },
    Def {
        env: "MANGROVE_MVFG_FRAMES",
        label: "MVFG generated per frame",
        kind: Kind::Int {
            min: 1,
            max: 3,
            default: 1,
        },
        scope: Scope::NotAboveStart,
    },
    Def {
        env: "MANGROVE_FRAMEGEN",
        label: "Frame generation (MetalFX)",
        kind: Kind::Bool { default_on: false },
        scope: Scope::NotAboveStart,
    },
    Def {
        env: "MANGROVE_TITLE_FG_FPS",
        label: "Shown fps in the title bar",
        kind: Kind::Bool { default_on: true },
        scope: Scope::Live,
    },
    Def {
        env: "MANGROVE_PRESENT_COMPOSITE",
        label: "Blend UI plane in present",
        kind: Kind::Bool { default_on: true },
        scope: Scope::Restart,
    },
    Def {
        env: "MANGROVE_CONSOLE",
        label: "Log console capture",
        kind: Kind::Bool { default_on: false },
        scope: Scope::Live,
    },
    Def {
        env: "MANGROVE_CONSOLE_SHOW",
        label: "Log console panel (F8)",
        kind: Kind::Bool { default_on: false },
        scope: Scope::Live,
    },
    Def {
        env: "MANGROVE_CONSOLE_LEVEL",
        label: "Console level",
        kind: Kind::Choice {
            names: &["error", "warn", "info"],
            aliases: &[],
            default: 1,
        },
        scope: Scope::Live,
    },
    Def {
        env: "MANGROVE_CONSOLE_TARGET",
        label: "Console info lines from",
        kind: Kind::Choice {
            names: &["all", "mm", "gpu", "d3d12", "hle", "loader"],
            aliases: &[],
            default: 0,
        },
        scope: Scope::Live,
    },
    Def {
        env: "MANGROVE_CONSOLE_PAUSE",
        label: "Console paused",
        kind: Kind::Bool { default_on: false },
        scope: Scope::Live,
    },
];

/// The settings, indexing [`DEFS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum Id {
    Hud,
    HudCorner,
    HudDetail,
    Mvfg,
    MvfgFrames,
    Framegen,
    TitleFgFps,
    PresentComposite,
    ConsoleCapture,
    ConsoleShow,
    ConsoleLevel,
    ConsoleTarget,
    ConsolePause,
}

/// What a change did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Applied {
    /// It is in effect.
    Live,
    /// It waits for the next start.
    Restart,
}

const NONE: i64 = i64::MIN;

pub struct Registry {
    /// `MANGROVE_HUD`'s text when it named the removed in-frame HUD.
    legacy_hud: Option<String>,
    current: [AtomicI64; DEFS.len()],
    start: [i64; DEFS.len()],
    pending: [AtomicI64; DEFS.len()],
    touched: [AtomicBool; DEFS.len()],
}

/// What `MANGROVE_HUD` held when it is one of the removed in-frame HUD's
/// values (`compact`, `full`, `1`, `on`, ...): the text, for the host to log
/// once. `native`, `off` and unset give `None`.
pub fn legacy_hud_value(text: Option<&str>) -> Option<String> {
    let t = text?.trim();
    ["compact", "full", "1", "2", "on", "true"]
        .iter()
        .any(|v| v.eq_ignore_ascii_case(t))
        .then(|| t.to_owned())
}

/// The value a variable's text means for `def`.
pub fn parse(def: &Def, text: Option<&str>) -> i64 {
    let text = text.map(str::trim);
    match def.kind {
        Kind::Bool { default_on } => {
            let off = text == Some("0");
            i64::from(if default_on {
                !off
            } else {
                text.is_some() && !off
            })
        }
        Kind::Choice {
            names,
            aliases,
            default,
        } => text
            .and_then(|t| {
                names
                    .iter()
                    .position(|n| n.eq_ignore_ascii_case(t))
                    .map(|i| i as i64)
                    .or_else(|| {
                        aliases
                            .iter()
                            .find(|(a, _)| a.eq_ignore_ascii_case(t))
                            .map(|&(_, v)| v)
                    })
            })
            .unwrap_or(default),
        Kind::Int { min, max, default } => text
            .and_then(|t| t.parse::<i64>().ok())
            .map_or(default, |v| v.clamp(min, max)),
    }
}

/// How `value` reads in the menu.
pub fn show(def: &Def, value: i64) -> String {
    match def.kind {
        Kind::Bool { .. } => if value != 0 { "on" } else { "off" }.to_owned(),
        Kind::Choice { names, .. } => names
            .get(value as usize)
            .map_or_else(|| value.to_string(), |n| (*n).to_owned()),
        Kind::Int { .. } => value.to_string(),
    }
}

/// How `value` is written to the config file: the text its variable would
/// carry.
pub fn to_env(def: &Def, value: i64) -> String {
    match def.kind {
        Kind::Bool { .. } => if value != 0 { "1" } else { "0" }.to_owned(),
        _ => show(def, value),
    }
}

impl Registry {
    /// Reads every setting's variable through `lookup`.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Self {
        let start: [i64; DEFS.len()] =
            std::array::from_fn(|i| parse(&DEFS[i], lookup(DEFS[i].env).as_deref()));
        Self {
            legacy_hud: legacy_hud_value(lookup("MANGROVE_HUD").as_deref()),
            current: start.map(AtomicI64::new),
            start,
            pending: [const { AtomicI64::new(NONE) }; DEFS.len()],
            touched: [const { AtomicBool::new(false) }; DEFS.len()],
        }
    }

    /// From the process environment.
    pub fn from_env() -> Self {
        Self::from_lookup(|name| std::env::var(name).ok())
    }

    /// `MANGROVE_HUD`'s text when it was one of the removed in-frame HUD's
    /// values, which now mean `native`.
    pub fn legacy_hud(&self) -> Option<&str> {
        self.legacy_hud.as_deref()
    }

    pub fn get(&self, id: Id) -> i64 {
        self.current[id as usize].load(Ordering::Relaxed)
    }

    pub fn get_bool(&self, id: Id) -> bool {
        self.get(id) != 0
    }

    /// The value the run started with.
    pub fn start(&self, id: Id) -> i64 {
        self.start[id as usize]
    }

    /// The value waiting for the next start, if it is not the running one.
    pub fn pending(&self, id: Id) -> Option<i64> {
        let v = self.pending[id as usize].load(Ordering::Relaxed);
        (v != NONE).then_some(v)
    }

    pub fn any_pending(&self) -> bool {
        (0..DEFS.len()).any(|i| self.pending[i].load(Ordering::Relaxed) != NONE)
    }

    /// Sets `value` (clamped into the setting's range).
    pub fn set(&self, id: Id, value: i64) -> Applied {
        let i = id as usize;
        let def = &DEFS[i];
        let value = match def.kind {
            Kind::Bool { .. } => i64::from(value != 0),
            Kind::Choice { names, .. } => value.clamp(0, names.len() as i64 - 1),
            Kind::Int { min, max, .. } => value.clamp(min, max),
        };
        self.touched[i].store(true, Ordering::Relaxed);
        let live = match def.scope {
            Scope::Live => true,
            Scope::NotAboveStart => value <= self.start[i],
            Scope::Restart => value == self.start[i],
        };
        if live {
            self.current[i].store(value, Ordering::Relaxed);
            self.pending[i].store(NONE, Ordering::Relaxed);
            Applied::Live
        } else {
            self.pending[i].store(value, Ordering::Relaxed);
            // A not-above-start setting keeps what it has until restart.
            Applied::Restart
        }
    }

    /// Moves the value one step: a switch flips, a choice goes round, a
    /// number stops at its ends. The step starts from the pending value when
    /// there is one (what the menu shows).
    pub fn step(&self, id: Id, direction: i32) -> Applied {
        let i = id as usize;
        let from = self.pending(id).unwrap_or_else(|| self.get(id));
        let next = match DEFS[i].kind {
            Kind::Bool { .. } => i64::from(from == 0),
            Kind::Choice { names, .. } => {
                (from + i64::from(direction.signum())).rem_euclid(names.len() as i64)
            }
            Kind::Int { min, max, .. } => (from + i64::from(direction.signum())).clamp(min, max),
        };
        self.set(id, next)
    }

    /// What the menu shows for a setting: the value in effect and, when a
    /// restart is needed to change it, the value waiting.
    pub fn text(&self, id: Id) -> (String, Option<String>) {
        let def = &DEFS[id as usize];
        (
            show(def, self.get(id)),
            self.pending(id).map(|v| show(def, v)),
        )
    }

    /// The settings the menu changed, as (variable, text) for the config
    /// file: the pending value when there is one, else the running one.
    pub fn changes(&self) -> Vec<(&'static str, String)> {
        DEFS.iter()
            .enumerate()
            .filter(|&(i, _)| self.touched[i].load(Ordering::Relaxed))
            .map(|(i, def)| {
                let p = self.pending[i].load(Ordering::Relaxed);
                let v = if p != NONE {
                    p
                } else {
                    self.current[i].load(Ordering::Relaxed)
                };
                (def.env, to_env(def, v))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn with(vars: &[(&str, &str)]) -> Registry {
        let map: HashMap<String, String> = vars
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect();
        Registry::from_lookup(|name| map.get(name).cloned())
    }

    #[test]
    fn the_table_matches_the_ids() {
        assert_eq!(DEFS[Id::Hud as usize].env, "MANGROVE_HUD");
        assert_eq!(
            DEFS[Id::PresentComposite as usize].env,
            "MANGROVE_PRESENT_COMPOSITE"
        );
        assert_eq!(Id::ConsolePause as usize, DEFS.len() - 1);
        assert_eq!(
            DEFS[Id::PresentComposite as usize].env,
            "MANGROVE_PRESENT_COMPOSITE"
        );
        let mut names: Vec<_> = DEFS.iter().map(|d| d.env).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), DEFS.len());
    }

    #[test]
    fn unset_variables_give_the_defaults() {
        let r = with(&[]);
        assert_eq!(r.get(Id::Hud), 1, "the native HUD is on by default");
        assert_eq!(r.get(Id::HudCorner), 0);
        assert_eq!(r.get(Id::HudDetail), 0);
        assert_eq!(r.legacy_hud(), None);
        assert!(!r.get_bool(Id::Mvfg));
        assert_eq!(r.get(Id::MvfgFrames), 1);
        assert!(r.get_bool(Id::TitleFgFps));
        assert!(r.get_bool(Id::PresentComposite));
        assert!(!r.any_pending());
        assert!(r.changes().is_empty());
    }

    #[test]
    fn the_environment_reads_as_the_old_switches_did() {
        // Off-by-default switches: set and not 0.
        for (value, on) in [("1", true), ("0", false), ("", true), ("yes", true)] {
            assert_eq!(
                with(&[("MANGROVE_MVFG", value)]).get_bool(Id::Mvfg),
                on,
                "{value}"
            );
        }
        // On-by-default: anything but 0.
        for (value, on) in [("1", true), ("0", false), ("", true)] {
            assert_eq!(
                with(&[("MANGROVE_TITLE_FG_FPS", value)]).get_bool(Id::TitleFgFps),
                on
            );
        }
        // Frames: clamped, junk is the default.
        for (value, n) in [("2", 2), ("9", 3), ("0", 1), ("x", 1), (" 3 ", 3)] {
            assert_eq!(
                with(&[("MANGROVE_MVFG_FRAMES", value)]).get(Id::MvfgFrames),
                n,
                "{value}"
            );
        }
        // HUD: native and off; the removed in-frame HUD's values read as
        // native; junk is the default (native).
        for (value, n) in [
            ("1", 1),
            ("full", 1),
            ("Compact", 1),
            ("on", 1),
            ("Native", 1),
            ("off", 0),
            ("0", 0),
            ("what", 1),
        ] {
            assert_eq!(with(&[("MANGROVE_HUD", value)]).get(Id::Hud), n, "{value}");
        }
        // Only the removed values are remembered, to be logged once.
        for (value, legacy) in [
            ("full", true),
            ("Compact", true),
            ("1", true),
            ("on", true),
            ("native", false),
            ("off", false),
            ("0", false),
            ("what", false),
        ] {
            assert_eq!(
                with(&[("MANGROVE_HUD", value)]).legacy_hud().is_some(),
                legacy,
                "{value}"
            );
        }
        // The native panel's corner and detail.
        for (value, n) in [("tl", 0), ("TR", 1), ("bottom-left", 2), ("3", 3), ("x", 0)] {
            assert_eq!(
                with(&[("MANGROVE_HUD_CORNER", value)]).get(Id::HudCorner),
                n,
                "{value}"
            );
        }
        assert_eq!(
            with(&[("MANGROVE_HUD_DETAIL", "min")]).get(Id::HudDetail),
            1
        );
        assert_eq!(with(&[("MANGROVE_HUD_DETAIL", "x")]).get(Id::HudDetail), 0);
    }

    #[test]
    fn a_live_setting_changes_at_once() {
        let r = with(&[]);
        assert_eq!(r.set(Id::Hud, 0), Applied::Live);
        assert_eq!(r.get(Id::Hud), 0);
        assert_eq!(r.step(Id::Hud, 1), Applied::Live);
        assert_eq!(r.get(Id::Hud), 1);
        r.step(Id::Hud, 1);
        assert_eq!(r.get(Id::Hud), 0, "a choice goes round");
        r.step(Id::Hud, -1);
        assert_eq!(r.get(Id::Hud), 1);
        assert_eq!(r.step(Id::HudCorner, 1), Applied::Live);
        assert_eq!(r.get(Id::HudCorner), 1);
        assert_eq!(r.step(Id::HudDetail, 1), Applied::Live);
        assert_eq!(r.get(Id::HudDetail), 1);
        assert!(!r.any_pending());
    }

    #[test]
    fn not_above_start_may_go_down_live_and_up_to_the_start() {
        let r = with(&[("MANGROVE_MVFG", "1"), ("MANGROVE_MVFG_FRAMES", "2")]);
        assert_eq!(r.set(Id::Mvfg, 0), Applied::Live);
        assert!(!r.get_bool(Id::Mvfg));
        assert_eq!(
            r.set(Id::Mvfg, 1),
            Applied::Live,
            "back to what it started as"
        );
        assert_eq!(r.set(Id::MvfgFrames, 1), Applied::Live);
        assert_eq!(r.get(Id::MvfgFrames), 1);
        assert_eq!(r.set(Id::MvfgFrames, 2), Applied::Live);
        assert_eq!(r.set(Id::MvfgFrames, 3), Applied::Restart);
        assert_eq!(r.get(Id::MvfgFrames), 2, "the run keeps what it has");
        assert_eq!(r.pending(Id::MvfgFrames), Some(3));
        assert_eq!(
            r.text(Id::MvfgFrames),
            ("2".to_owned(), Some("3".to_owned()))
        );
    }

    #[test]
    fn a_setting_that_started_off_needs_a_restart_to_come_on() {
        let r = with(&[]);
        assert_eq!(r.set(Id::Mvfg, 1), Applied::Restart);
        assert!(!r.get_bool(Id::Mvfg));
        assert_eq!(r.pending(Id::Mvfg), Some(1));
        assert!(r.any_pending());
        // Back to off cancels the wait.
        assert_eq!(r.set(Id::Mvfg, 0), Applied::Live);
        assert_eq!(r.pending(Id::Mvfg), None);
        assert!(!r.any_pending());
    }

    #[test]
    fn a_restart_setting_never_changes_the_running_value() {
        let r = with(&[]);
        assert_eq!(r.step(Id::PresentComposite, 1), Applied::Restart);
        assert!(r.get_bool(Id::PresentComposite));
        assert_eq!(r.pending(Id::PresentComposite), Some(0));
        // The next step starts from what is shown: back to on, no longer pending.
        assert_eq!(r.step(Id::PresentComposite, 1), Applied::Live);
        assert_eq!(r.pending(Id::PresentComposite), None);
    }

    #[test]
    fn changes_are_what_the_config_file_keeps() {
        let r = with(&[]);
        r.set(Id::Hud, 0);
        r.set(Id::Mvfg, 1);
        r.set(Id::PresentComposite, 0);
        r.set(Id::MvfgFrames, 1);
        assert_eq!(
            r.changes(),
            [
                ("MANGROVE_HUD", "off".to_owned()),
                ("MANGROVE_MVFG", "1".to_owned()),
                ("MANGROVE_MVFG_FRAMES", "1".to_owned()),
                ("MANGROVE_PRESENT_COMPOSITE", "0".to_owned()),
            ]
        );
        // What it writes reads back to the same values.
        for (env, text) in r.changes() {
            let i = DEFS.iter().position(|d| d.env == env).unwrap();
            let again = parse(&DEFS[i], Some(&text));
            let want = r.pending[i].load(Ordering::Relaxed);
            let want = if want == NONE {
                r.current[i].load(Ordering::Relaxed)
            } else {
                want
            };
            assert_eq!(again, want, "{env}");
        }
    }

    #[test]
    fn out_of_range_values_are_clamped() {
        let r = with(&[]);
        r.set(Id::Hud, 99);
        assert_eq!(r.get(Id::Hud), 1);
        r.set(Id::Hud, -5);
        assert_eq!(r.get(Id::Hud), 0);
        r.set(Id::TitleFgFps, 7);
        assert_eq!(r.get(Id::TitleFgFps), 1);
    }
}
