//! Actions, their keys per situation, and the settings file.
//!
//! The file binds **actions** to physical keys; which pad element an action
//! becomes depends on the situation (on foot, in a vehicle, in a menu: the
//! right trigger is fire on foot and throttle in a car) and on the title's
//! control scheme (`scheme =`). The pad table below is provisional where the
//! note marks it so: it is a table to be confirmed in play, not a fact.

use super::keys::Key;
use super::pad::button::*;

/// The situation a layout is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Ctx {
    Foot,
    Vehicle,
    Menu,
}

impl Ctx {
    pub const ALL: [Ctx; 3] = [Ctx::Foot, Ctx::Vehicle, Ctx::Menu];

    pub fn section(self) -> &'static str {
        match self {
            Ctx::Foot => "on_foot",
            Ctx::Vehicle => "vehicle",
            Ctx::Menu => "menu",
        }
    }
}

/// The title's control scheme, for the buttons that differ between schemes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scheme {
    /// The title's default: A sprints, X jumps.
    Default,
    /// The other one: L3 sprints, A jumps.
    Alternate,
}

impl Scheme {
    pub fn parse(s: &str) -> Option<Scheme> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" | "1" => Some(Scheme::Default),
            "alternate" | "alt" | "2" => Some(Scheme::Alternate),
            _ => None,
        }
    }
}

/// What an action puts on the virtual pad.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Out {
    Button(u32),
    LeftX(f32),
    LeftY(f32),
    LeftTrigger(f32),
    RightTrigger(f32),
    RightX(f32),
    RightY(f32),
}

macro_rules! actions {
    ($($v:ident = $n:literal),* $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Action { $($v),* }
        impl Action {
            pub const ALL: &'static [Action] = &[$(Action::$v),*];
            pub fn name(self) -> &'static str { match self { $(Action::$v => $n),* } }
            pub fn from_name(s: &str) -> Option<Action> {
                let s = s.trim();
                Action::ALL.iter().copied().find(|a| a.name().eq_ignore_ascii_case(s))
            }
        }
    };
}

actions! {
    MoveForward = "move_forward", MoveBack = "move_back", MoveLeft = "move_left", MoveRight = "move_right",
    Sprint = "sprint", Crouch = "crouch", Jump = "jump", Reload = "reload", Interact = "interact",
    EnterVehicle = "enter_vehicle", Throw = "throw", Melee = "melee", Cover = "cover",
    WeaponWheel = "weapon_wheel", CameraChange = "camera_change", LookBehind = "look_behind",
    ChangeShoulder = "change_shoulder", Map = "map", Pause = "pause", Fire = "fire", Aim = "aim",
    Throttle = "throttle", Brake = "brake", SteerLeft = "steer_left", SteerRight = "steer_right",
    Handbrake = "handbrake", Horn = "horn", Lights = "lights", Radio = "radio",
    HalfThrottle = "half_throttle", Detach = "detach", ExitVehicle = "exit_vehicle",
    DpadUp = "dpad_up", DpadDown = "dpad_down", DpadLeft = "dpad_left", DpadRight = "dpad_right",
    Accept = "accept", Back = "back", ShoulderLeft = "shoulder_left", ShoulderRight = "shoulder_right",
    TriggerLeft = "trigger_left", TriggerRight = "trigger_right",
    PitchUp = "pitch_up", PitchDown = "pitch_down",
    LookLeft = "look_left", LookRight = "look_right", LookUp = "look_up", LookDown = "look_down",
    PadX = "pad_x", PadA = "pad_a", PadY = "pad_y", PadB = "pad_b", PadLb = "pad_lb", PadRb = "pad_rb",
}

impl Action {
    /// Whether a vehicle or menu layout takes this action over from the
    /// on-foot layout when it does not bind it itself.
    fn inherited(self) -> bool {
        use Action::*;
        matches!(
            self,
            Pause
                | Map
                | CameraChange
                | LookBehind
                | Accept
                | Back
                | DpadUp
                | DpadDown
                | DpadLeft
                | DpadRight
                | PadX
                | PadA
                | PadY
                | PadB
                | PadLb
                | PadRb
        )
    }

    /// The pad element in `ctx` under `scheme`, if the action means
    /// something there.
    pub fn out(self, ctx: Ctx, scheme: Scheme) -> Option<Out> {
        use Action::*;
        let alt = scheme == Scheme::Alternate;
        // Everywhere the same.
        let common = match self {
            Pause => Some(Out::Button(MENU)),
            Map => Some(Out::Button(VIEW)),
            DpadUp => Some(Out::Button(UP)),
            DpadDown => Some(Out::Button(DOWN)),
            DpadLeft => Some(Out::Button(LEFT)),
            DpadRight => Some(Out::Button(RIGHT)),
            Accept => Some(Out::Button(A)),
            Back => Some(Out::Button(B)),
            ShoulderLeft => Some(Out::Button(LEFT_SHOULDER)),
            ShoulderRight => Some(Out::Button(RIGHT_SHOULDER)),
            TriggerLeft => Some(Out::LeftTrigger(1.0)),
            TriggerRight => Some(Out::RightTrigger(1.0)),
            PadX => Some(Out::Button(X)),
            PadA => Some(Out::Button(A)),
            PadY => Some(Out::Button(Y)),
            PadB => Some(Out::Button(B)),
            PadLb => Some(Out::Button(LEFT_SHOULDER)),
            PadRb => Some(Out::Button(RIGHT_SHOULDER)),
            _ => None,
        };
        if common.is_some() {
            return common;
        }
        match ctx {
            Ctx::Menu => None,
            Ctx::Foot => match self {
                LookLeft => Some(Out::RightX(-1.0)),
                LookRight => Some(Out::RightX(1.0)),
                LookUp => Some(Out::RightY(1.0)),
                LookDown => Some(Out::RightY(-1.0)),
                MoveForward => Some(Out::LeftY(1.0)),
                MoveBack => Some(Out::LeftY(-1.0)),
                MoveLeft => Some(Out::LeftX(-1.0)),
                MoveRight => Some(Out::LeftX(1.0)),
                Sprint => Some(Out::Button(if alt { LEFT_STICK } else { A })),
                Jump => Some(Out::Button(if alt { A } else { X })),
                Crouch => Some(Out::Button(if alt { RIGHT_STICK } else { LEFT_STICK })),
                Reload => Some(Out::Button(if alt { X } else { B })),
                Melee => Some(Out::Button(if alt { B } else { RIGHT_STICK })),
                Interact | EnterVehicle => Some(Out::Button(Y)),
                Throw | Cover => Some(Out::Button(RIGHT_SHOULDER)),
                WeaponWheel => Some(Out::Button(LEFT_SHOULDER)),
                CameraChange => Some(Out::Button(LEFT)),
                LookBehind => Some(Out::Button(DOWN)),
                ChangeShoulder => Some(Out::Button(RIGHT)),
                Fire => Some(Out::RightTrigger(1.0)),
                Aim => Some(Out::LeftTrigger(1.0)),
                _ => None,
            },
            Ctx::Vehicle => match self {
                Throttle => Some(Out::RightTrigger(1.0)),
                // A cap on the throttle, not a throttle: the engine applies it.
                HalfThrottle => None,
                Brake => Some(Out::LeftTrigger(1.0)),
                // Aircraft pitch, motorcycle lean: the left stick's other
                // axis. Which vehicle uses what is for the per-vehicle
                // layouts; no key is bound by default.
                PitchUp => Some(Out::LeftY(1.0)),
                PitchDown => Some(Out::LeftY(-1.0)),
                LookLeft => Some(Out::RightX(-1.0)),
                LookRight => Some(Out::RightX(1.0)),
                LookUp => Some(Out::RightY(1.0)),
                LookDown => Some(Out::RightY(-1.0)),
                SteerLeft => Some(Out::LeftX(-1.0)),
                SteerRight => Some(Out::LeftX(1.0)),
                Handbrake => Some(Out::Button(RIGHT_SHOULDER)),
                Horn => Some(Out::Button(LEFT_STICK)),
                Lights => Some(Out::Button(LEFT)),
                Radio => Some(Out::Button(LEFT_SHOULDER)),
                Detach => Some(Out::Button(DOWN)),
                ExitVehicle => Some(Out::Button(Y)),
                CameraChange => Some(Out::Button(RIGHT_STICK)),
                LookBehind => Some(Out::Button(RIGHT_STICK)),
                _ => None,
            },
        }
    }
}

/// The default keys of each situation: physical positions.
fn defaults(ctx: Ctx) -> &'static [(Action, &'static [&'static str])] {
    use Action::*;
    match ctx {
        Ctx::Foot => &[
            (MoveForward, &["KeyW"]),
            (MoveBack, &["KeyS"]),
            (MoveLeft, &["KeyA"]),
            (MoveRight, &["KeyD"]),
            (Sprint, &["ShiftLeft"]),
            (Crouch, &["ControlLeft"]),
            (Jump, &["Space"]),
            (Reload, &["KeyR"]),
            (Interact, &["KeyE"]),
            (EnterVehicle, &["KeyF"]),
            (Throw, &["KeyG"]),
            (Melee, &["Mouse3"]),
            (Cover, &["KeyQ"]),
            (WeaponWheel, &["Tab"]),
            (CameraChange, &["KeyV"]),
            (LookBehind, &["KeyC"]),
            (ChangeShoulder, &["KeyX"]),
            (Map, &["KeyM"]),
            (Pause, &["Escape"]),
            (Fire, &["Mouse1"]),
            (Aim, &["Mouse2"]),
            // The menu keys work in every layout.
            (Accept, &["Enter"]),
            (Back, &["Backspace"]),
            (DpadUp, &["ArrowUp"]),
            (DpadDown, &["ArrowDown"]),
            (DpadLeft, &["ArrowLeft"]),
            (DpadRight, &["ArrowRight"]),
            (PadX, &["Insert"]),
            (PadA, &["Delete"]),
            (PadY, &["Home"]),
            (PadB, &["End"]),
            (PadLb, &["PageUp"]),
            (PadRb, &["PageDown"]),
        ],
        Ctx::Vehicle => &[
            (Throttle, &["KeyW"]),
            (Brake, &["KeyS"]),
            (SteerLeft, &["KeyA"]),
            (SteerRight, &["KeyD"]),
            (Handbrake, &["Space"]),
            (Horn, &["KeyN"]),
            (Lights, &["KeyH"]),
            (Radio, &["KeyR"]),
            (ExitVehicle, &["KeyF"]),
            (HalfThrottle, &["ShiftLeft"]),
            (Detach, &["KeyT"]),
        ],
        Ctx::Menu => &[
            (DpadUp, &["ArrowUp", "KeyW", "WheelUp"]),
            (DpadDown, &["ArrowDown", "KeyS", "WheelDown"]),
            (DpadLeft, &["ArrowLeft", "KeyA"]),
            (DpadRight, &["ArrowRight", "KeyD"]),
            (Accept, &["Enter", "Mouse1"]),
            (Back, &["Backspace", "Mouse2"]),
            (Pause, &["Escape"]),
            (ShoulderLeft, &["KeyQ"]),
            (ShoulderRight, &["KeyE"]),
            (TriggerLeft, &["KeyZ"]),
            (TriggerRight, &["KeyX"]),
            (PadY, &["Mouse3"]),
        ],
    }
}

/// Mouse and ramp numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Tuning {
    /// Factors on the mouse's stick push while aiming and in a vehicle.
    pub aim_factor: f32,
    pub vehicle_factor: f32,
    pub invert_y: bool,
    /// Counts per second that push the right stick fully (stick form).
    pub stick_full_cps: f32,
    /// Seconds to rise to full and to return to centre.
    pub steer_rise: f32,
    pub steer_fall: f32,
    pub throttle_rise: f32,
    pub throttle_fall: f32,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning {
            aim_factor: 0.6,
            vehicle_factor: 1.0,
            invert_y: false,
            stick_full_cps: 2500.0,
            steer_rise: 0.18,
            steer_fall: 0.09,
            throttle_rise: 0.12,
            throttle_fall: 0.06,
        }
    }
}

/// The settings: layouts per situation, scheme and tuning.
#[derive(Clone, Debug)]
pub struct Settings {
    pub scheme: Scheme,
    pub tuning: Tuning,
    /// Per situation: the keys of each action, as bound after the file.
    binds: [Vec<(Action, Vec<Key>)>; 3],
}

fn idx(ctx: Ctx) -> usize {
    match ctx {
        Ctx::Foot => 0,
        Ctx::Vehicle => 1,
        Ctx::Menu => 2,
    }
}

/// The largest file we read; more is a mistake.
pub const MAX_FILE: usize = 64 * 1024;

impl Default for Settings {
    fn default() -> Self {
        let binds = Ctx::ALL.map(|ctx| {
            defaults(ctx)
                .iter()
                .map(|(a, keys)| (*a, keys.iter().filter_map(|k| Key::parse(k)).collect()))
                .collect()
        });
        Settings {
            scheme: Scheme::Default,
            tuning: Tuning::default(),
            binds,
        }
    }
}

fn num(v: &str, lo: f32, hi: f32) -> Option<f32> {
    let n: f32 = v.trim().parse().ok()?;
    (n.is_finite() && (lo..=hi).contains(&n)).then_some(n)
}

fn flag(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

impl Settings {
    /// Reads the settings file. Never fails: a line it cannot use is
    /// reported in the returned notes and the default stays, so a broken file
    /// never leaves the player without controls.
    pub fn parse(text: &str) -> (Settings, Vec<String>) {
        let mut s = Settings::default();
        let mut notes = Vec::new();
        if text.len() > MAX_FILE {
            notes.push(format!("file is over {MAX_FILE} bytes; defaults used"));
            return (s, notes);
        }
        let mut section = String::new();
        // A situation's own list starts from the defaults and is edited.
        for (n, raw) in text.lines().enumerate() {
            let at = n + 1;
            let line = raw.trim().trim_start_matches('\u{feff}');
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            if line.len() > 512 {
                notes.push(format!("line {at}: too long, ignored"));
                continue;
            }
            if let Some(name) = line.strip_prefix('[') {
                let Some(name) = name.strip_suffix(']') else {
                    notes.push(format!("line {at}: unclosed section, ignored"));
                    section.clear();
                    continue;
                };
                section = name.trim().to_ascii_lowercase();
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                notes.push(format!("line {at}: not `name = value`, ignored"));
                continue;
            };
            let (key, value) = (key.trim().to_ascii_lowercase(), value.trim());
            match section.as_str() {
                "general" => match key.as_str() {
                    "scheme" => match Scheme::parse(value) {
                        Some(v) => s.scheme = v,
                        None => notes.push(format!("line {at}: unknown scheme {value:?}")),
                    },
                    _ => notes.push(format!("line {at}: unknown setting {key:?}")),
                },
                "mouse" => s.mouse_setting(&key, value, at, &mut notes),
                "ramps" => s.ramp_setting(&key, value, at, &mut notes),
                sec => match Ctx::ALL.iter().find(|c| c.section() == sec) {
                    Some(&ctx) => s.bind(ctx, &key, value, at, &mut notes),
                    None => notes.push(format!("line {at}: unknown section [{sec}], ignored")),
                },
            }
        }
        (s, notes)
    }

    fn mouse_setting(&mut self, key: &str, v: &str, at: usize, notes: &mut Vec<String>) {
        let t = &mut self.tuning;
        let ok = match key {
            "aim" | "aim_factor" => num(v, 0.05, 10.0).map(|n| t.aim_factor = n),
            "vehicle" | "vehicle_factor" => num(v, 0.05, 10.0).map(|n| t.vehicle_factor = n),
            "stick_full_cps" => num(v, 100.0, 50_000.0).map(|n| t.stick_full_cps = n),
            "invert_y" => flag(v).map(|b| t.invert_y = b),
            _ => {
                notes.push(format!("line {at}: unknown mouse setting {key:?}"));
                return;
            }
        };
        if ok.is_none() {
            notes.push(format!(
                "line {at}: bad value {v:?} for {key}; default kept"
            ));
        }
    }

    fn ramp_setting(&mut self, key: &str, v: &str, at: usize, notes: &mut Vec<String>) {
        let t = &mut self.tuning;
        // Milliseconds in the file.
        let ms = |v: &str| num(v, 10.0, 5000.0).map(|n| n / 1000.0);
        let ok = match key {
            "steering_rise" => ms(v).map(|n| t.steer_rise = n),
            "steering_fall" => ms(v).map(|n| t.steer_fall = n),
            "throttle_rise" => ms(v).map(|n| t.throttle_rise = n),
            "throttle_fall" => ms(v).map(|n| t.throttle_fall = n),
            _ => {
                notes.push(format!("line {at}: unknown ramp {key:?}"));
                return;
            }
        };
        if ok.is_none() {
            notes.push(format!(
                "line {at}: bad value {v:?} for {key}; default kept"
            ));
        }
    }

    fn bind(&mut self, ctx: Ctx, name: &str, value: &str, at: usize, notes: &mut Vec<String>) {
        let Some(action) = Action::from_name(name) else {
            notes.push(format!("line {at}: unknown action {name:?}, ignored"));
            return;
        };
        let mut keys = Vec::new();
        for part in value.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            if part.eq_ignore_ascii_case("none") {
                continue;
            }
            match Key::parse(part) {
                Some(k) if !keys.contains(&k) => keys.push(k),
                Some(_) => {}
                None => {
                    notes.push(format!("line {at}: unknown key {part:?}, ignored"));
                }
            }
        }
        if keys.is_empty() && !value.trim().eq_ignore_ascii_case("none") && !value.trim().is_empty()
        {
            notes.push(format!("line {at}: no usable key for {name}; default kept"));
            return;
        }
        // A key goes to one action in a situation: the first one to claim it
        // keeps it, the later claim is dropped with a note.
        let list = &mut self.binds[idx(ctx)];
        let mut kept = Vec::new();
        for k in keys {
            if let Some((other, _)) = list.iter().find(|(a, ks)| *a != action && ks.contains(&k)) {
                notes.push(format!(
                    "line {at}: {} is already {} in [{}]; not given to {name}",
                    k.name(),
                    other.name(),
                    ctx.section()
                ));
            } else {
                kept.push(k);
            }
        }
        if kept.is_empty() && !value.trim().eq_ignore_ascii_case("none") && !value.trim().is_empty()
        {
            notes.push(format!(
                "line {at}: every key of {name} is taken; default kept"
            ));
            return;
        }
        match list.iter_mut().find(|(a, _)| *a == action) {
            Some((_, ks)) => *ks = kept,
            None => list.push((action, kept)),
        }
    }

    /// A commented file with every default, for the first start.
    pub fn template() -> String {
        let d = Settings::default();
        let mut t = String::from(
            "# Tarpon keyboard and mouse controls (read when TARPON_KBM=1).\n\
             # Keys are physical positions of a US board: KeyZ is the Y cap on a German one.\n\
             # Several keys: `jump = Space, KeyB`. `none` unbinds. Also `sc:0x15` (scan code).\n\
             # A key goes to one action per section; F6 cycles auto (= on_foot), on_foot, vehicle, menu.\n\
             # The file is read again when it changes; a line that is wrong is logged and skipped.\n\n\
             [general]\n\
             # default: A sprints, X jumps.  alternate: L3 sprints, A jumps.\n\
             scheme = default\n\n",
        );
        for ctx in Ctx::ALL {
            t += &format!("[{}]\n", ctx.section());
            for (a, ks) in &d.binds[idx(ctx)] {
                let keys: Vec<String> = ks.iter().map(|k| k.name()).collect();
                t += &format!("{} = {}\n", a.name(), keys.join(", "));
            }
            t.push('\n');
        }
        let m = &d.tuning;
        t += &format!(
            "[mouse]\n# Factors on the mouse's stick push while aiming and in a vehicle.\naim = {}\nvehicle = {}\ninvert_y = false\n# Counts per second that push the stick fully (stick form).\nstick_full_cps = {}\n\n\
             [ramps]\n# Milliseconds from centre to full and back.\nsteering_rise = {}\nsteering_fall = {}\nthrottle_rise = {}\nthrottle_fall = {}\n",
            m.aim_factor,
            m.vehicle_factor,
            m.stick_full_cps,
            m.steer_rise * 1000.0,
            m.steer_fall * 1000.0,
            m.throttle_rise * 1000.0,
            m.throttle_fall * 1000.0
        );
        t
    }

    /// The key to action table of a situation, with what it takes over from
    /// the on-foot layout (keys it does not bind itself).
    pub fn table(&self, ctx: Ctx) -> Vec<(Key, Action)> {
        let own: Vec<(Key, Action)> = self.binds[idx(ctx)]
            .iter()
            .flat_map(|(a, ks)| ks.iter().map(move |k| (*k, *a)))
            .collect();
        if ctx == Ctx::Foot {
            return own;
        }
        let mut all = own.clone();
        for (a, ks) in &self.binds[idx(Ctx::Foot)] {
            if !a.inherited() {
                continue;
            }
            // Not when this situation binds the action itself.
            if self.binds[idx(ctx)]
                .iter()
                .any(|(b, k)| b == a && !k.is_empty())
            {
                continue;
            }
            for k in ks {
                if !own.iter().any(|(ok, _)| ok == k) {
                    all.push((*k, *a));
                }
            }
        }
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: &str) -> Key {
        Key::parse(n).unwrap()
    }

    fn action_of(s: &Settings, ctx: Ctx, k: &str) -> Option<Action> {
        s.table(ctx)
            .iter()
            .find(|(x, _)| *x == key(k))
            .map(|(_, a)| *a)
    }

    #[test]
    fn defaults_have_no_key_with_two_actions_in_a_situation() {
        let s = Settings::default();
        for ctx in Ctx::ALL {
            let t = s.table(ctx);
            for (i, (k, a)) in t.iter().enumerate() {
                for (k2, a2) in &t[i + 1..] {
                    assert!(
                        k != k2 || a == a2,
                        "{:?}: {} is {} and {}",
                        ctx,
                        k.name(),
                        a.name(),
                        a2.name()
                    );
                }
            }
        }
    }

    #[test]
    fn w_is_forward_on_foot_and_throttle_in_a_vehicle() {
        let s = Settings::default();
        assert_eq!(action_of(&s, Ctx::Foot, "KeyW"), Some(Action::MoveForward));
        assert_eq!(action_of(&s, Ctx::Vehicle, "KeyW"), Some(Action::Throttle));
        assert_eq!(
            Action::MoveForward.out(Ctx::Foot, Scheme::Default),
            Some(Out::LeftY(1.0))
        );
        assert_eq!(
            Action::Throttle.out(Ctx::Vehicle, Scheme::Default),
            Some(Out::RightTrigger(1.0))
        );
        // Foot actions mean nothing in a vehicle, and the other way round.
        assert_eq!(Action::MoveForward.out(Ctx::Vehicle, Scheme::Default), None);
        assert_eq!(Action::Throttle.out(Ctx::Foot, Scheme::Default), None);
        // A vehicle takes over the pause key, not the walking keys.
        assert_eq!(action_of(&s, Ctx::Vehicle, "Escape"), Some(Action::Pause));
        assert_eq!(action_of(&s, Ctx::Vehicle, "KeyG"), None);
    }

    #[test]
    fn the_stick_outputs_the_layouts_need_exist_and_are_unbound_by_default() {
        use Action::*;
        assert_eq!(
            PitchUp.out(Ctx::Vehicle, Scheme::Default),
            Some(Out::LeftY(1.0))
        );
        assert_eq!(
            PitchDown.out(Ctx::Vehicle, Scheme::Default),
            Some(Out::LeftY(-1.0))
        );
        assert_eq!(
            LookLeft.out(Ctx::Foot, Scheme::Default),
            Some(Out::RightX(-1.0))
        );
        assert_eq!(
            LookUp.out(Ctx::Vehicle, Scheme::Default),
            Some(Out::RightY(1.0))
        );
        assert_eq!(LookLeft.out(Ctx::Menu, Scheme::Default), None);
        // Pitch is no on-foot action.
        assert_eq!(PitchUp.out(Ctx::Foot, Scheme::Default), None);
        // Nothing is bound to them until a layout says so, and the file can.
        let s = Settings::default();
        for ctx in Ctx::ALL {
            for (_, a) in s.table(ctx) {
                assert!(!matches!(
                    a,
                    PitchUp | PitchDown | LookLeft | LookRight | LookUp | LookDown
                ));
            }
        }
        let (s, notes) = Settings::parse("[vehicle]\npitch_up = ArrowUp\nlook_left = KeyJ\n");
        assert!(notes.is_empty(), "{notes:?}");
        let table = s.table(Ctx::Vehicle);
        assert!(
            table
                .iter()
                .any(|(k, a)| *a == PitchUp && Some(*k) == Key::parse("ArrowUp"))
        );
        assert!(
            table
                .iter()
                .any(|(k, a)| *a == LookLeft && Some(*k) == Key::parse("KeyJ"))
        );
    }

    #[test]
    fn on_foot_the_mouse_still_fires_and_aims() {
        let t = Settings::default().table(Ctx::Foot);
        let out = |k: &str| {
            let key = Key::parse(k).unwrap();
            t.iter()
                .find(|(b, _)| *b == key)
                .and_then(|(_, a)| a.out(Ctx::Foot, Scheme::Default))
        };
        assert_eq!(out("Mouse1"), Some(Out::RightTrigger(1.0)));
        assert_eq!(out("Mouse2"), Some(Out::LeftTrigger(1.0)));
    }

    #[test]
    fn no_mouse_button_moves_a_trigger_in_a_vehicle() {
        let s = Settings::default();
        let table = s.table(Ctx::Vehicle);
        for (key, action) in &table {
            if key.is_mouse() {
                let out = action.out(Ctx::Vehicle, Scheme::Default);
                assert!(
                    !matches!(out, Some(Out::LeftTrigger(_) | Out::RightTrigger(_))),
                    "{} would move a trigger",
                    action.name()
                );
            }
        }
        assert_eq!(Action::Fire.out(Ctx::Vehicle, Scheme::Default), None);
        assert_eq!(Action::Aim.out(Ctx::Vehicle, Scheme::Default), None);
    }

    #[test]
    fn the_scheme_changes_sprint_and_jump_only_where_it_should() {
        use Action::*;
        let d = |a: Action| a.out(Ctx::Foot, Scheme::Default);
        let a = |a: Action| a.out(Ctx::Foot, Scheme::Alternate);
        assert_eq!(d(Sprint), Some(Out::Button(A)));
        assert_eq!(d(Jump), Some(Out::Button(X)));
        assert_eq!(a(Sprint), Some(Out::Button(LEFT_STICK)));
        assert_eq!(a(Jump), Some(Out::Button(A)));
        assert_eq!(d(Fire), a(Fire));
        // No two foot actions share a button inside one scheme, except the
        // pairs meant to (interact and enter, throw and cover).
        for scheme in [Scheme::Default, Scheme::Alternate] {
            let mut seen: Vec<(Out, Action)> = Vec::new();
            for act in [
                Sprint,
                Jump,
                Crouch,
                Reload,
                Melee,
                Interact,
                Cover,
                WeaponWheel,
            ] {
                let o = act.out(Ctx::Foot, scheme).unwrap();
                if let Some((_, other)) = seen.iter().find(|(x, _)| *x == o) {
                    assert!(
                        matches!((act, *other), (Cover, _) | (Interact, _)),
                        "{scheme:?}: {} and {}",
                        act.name(),
                        other.name()
                    );
                }
                seen.push((o, act));
            }
        }
    }

    #[test]
    fn the_file_rebinds_by_position() {
        let (s, notes) = Settings::parse(
            "[general]\nscheme = alt\n[on_foot]\njump = KeyB, sc:0x2A\n[mouse]\naim = 0.4\ninvert_y = yes\n",
        );
        assert_eq!(notes.len(), 1, "{notes:?}");
        assert_eq!(s.scheme, Scheme::Alternate);
        assert_eq!(action_of(&s, Ctx::Foot, "KeyB"), Some(Action::Jump));
        // The old key is free.
        assert_eq!(action_of(&s, Ctx::Foot, "Space"), None);
        // sc:0x2A is ShiftLeft, which was sprint: the claim is dropped.
        assert_eq!(action_of(&s, Ctx::Foot, "ShiftLeft"), Some(Action::Sprint));
        assert_eq!(s.tuning.aim_factor, 0.4);
        assert!(s.tuning.invert_y);
    }

    #[test]
    fn a_broken_file_keeps_the_defaults_and_says_why() {
        let bad = "garbage\n[on_foot\njump = Banana\nfly = KeyP\n[nowhere]\nx = y\n[mouse]\naim = -3\naim = nan\ninvert_y = maybe\n[ramps]\nsteering_rise = 99999\n[general]\nscheme = 7\n";
        let (s, notes) = Settings::parse(bad);
        assert!(notes.len() >= 6, "{notes:?}");
        let d = Settings::default();
        assert_eq!(s.tuning, d.tuning);
        assert_eq!(s.scheme, d.scheme);
        for ctx in Ctx::ALL {
            assert_eq!(s.table(ctx), d.table(ctx));
        }
    }

    #[test]
    fn hostile_input_is_refused_not_crashed_on() {
        let big = "a = b\n".repeat(20_000);
        let (s, notes) = Settings::parse(&big);
        assert_eq!(notes.len(), 1);
        assert_eq!(s.table(Ctx::Foot), Settings::default().table(Ctx::Foot));
        let long = format!("[on_foot]\njump = {}\n", "KeyA, ".repeat(200));
        let (_, notes) = Settings::parse(&long);
        assert_eq!(notes.len(), 1);
        let _ = Settings::parse("\u{feff}[on_foot]\r\njump = Space\r\n\0\0\n=\n[=]\n");
        // "none" unbinds.
        let (s, notes) = Settings::parse("[on_foot]\ncrouch = none\n");
        assert!(notes.is_empty());
        assert_eq!(action_of(&s, Ctx::Foot, "ControlLeft"), None);
    }

    #[test]
    fn the_template_reads_back_as_the_defaults() {
        let (s, notes) = Settings::parse(&Settings::template());
        assert!(notes.is_empty(), "{notes:?}");
        let d = Settings::default();
        assert_eq!(s.tuning, d.tuning);
        for ctx in Ctx::ALL {
            let (mut a, mut b) = (s.table(ctx), d.table(ctx));
            a.sort_by_key(|(k, a)| (k.0, a.name()));
            b.sort_by_key(|(k, a)| (k.0, a.name()));
            assert_eq!(a, b);
        }
    }

    #[test]
    fn two_actions_on_one_key_in_a_file_keep_the_first() {
        let (s, notes) = Settings::parse("[on_foot]\nreload = KeyE\n");
        assert_eq!(notes.len(), 2, "{notes:?}");
        assert_eq!(action_of(&s, Ctx::Foot, "KeyE"), Some(Action::Interact));
        // Reload keeps its default key.
        assert_eq!(action_of(&s, Ctx::Foot, "KeyR"), Some(Action::Reload));
    }
}
