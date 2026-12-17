//! The engine: held keys and mouse in, one virtual pad out, every poll.
//!
//! Pure: the caller (the input hub) brings time, keys, focus and mouse
//! counts and carries out what the engine asks for (grabbing or freeing the
//! cursor). Nothing here locks, allocates per poll beyond small vectors, or
//! reads the title.

use super::Mode;
use super::bindings::{Action, Ctx, Out, Scheme, Settings};
use super::keys::Key;
use super::pad::{PadOut, lift_pair};
use super::ramp::{Averager, Ramp};

/// Mouse button bits of [`Frame::buttons`].
pub mod mouse_button {
    pub const LEFT: u8 = 1;
    pub const RIGHT: u8 = 2;
    pub const MIDDLE: u8 = 4;
    pub const X1: u8 = 8;
    pub const X2: u8 = 16;
}

/// One poll's input.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame<'a> {
    pub now_us: u64,
    /// Keyboard keys held (no mouse keys).
    pub keys: &'a [Key],
    /// The game window is the active one.
    pub focused: bool,
    /// The in-game menu (F10) is open and takes all input.
    pub overlay_open: bool,
    /// [`mouse_button`] bits.
    pub buttons: u8,
    /// Wheel notches since the last poll, up positive.
    pub wheel: i32,
    /// Mouse counts for the stick form since the last poll.
    pub dx: i32,
    pub dy: i32,
    /// The cursor is over the window's picture (for the grabbing click).
    pub cursor_inside: bool,
}

/// What the poll decided.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Output {
    pub pad: PadOut,
    /// `Some(true)`: grab the cursor now; `Some(false)`: free it now.
    pub capture: Option<bool>,
    /// The layout in force.
    pub ctx: Option<Ctx>,
}

/// The most the throttle gives while the half-throttle key is held.
const HALF_THROTTLE: f32 = 0.5;
const WHEEL_HOLD_US: u64 = 60_000;
/// A gap between polls longer than this is not simulated: ramps and averages
/// move by at most this much.
const MAX_STEP: f32 = 0.05;

pub struct Engine {
    mode: Mode,
    scheme: Scheme,
    tuning: super::bindings::Tuning,
    tables: [Vec<(Key, Action)>; 3],
    over: Option<Ctx>,
    last_us: Option<u64>,
    active: bool,
    blocked: Vec<Key>,
    raw_prev: Vec<Key>,
    captured: bool,
    /// The left button went down to grab: it is not a shot.
    swallow_left: bool,
    prev_buttons: u8,
    wheel_until: [u64; 2],
    steer: Ramp,
    pitch: Ramp,
    left_trigger: Ramp,
    right_trigger: Ramp,
    avg: [Averager; 6],
}

fn table_index(ctx: Ctx) -> usize {
    match ctx {
        Ctx::Foot => 0,
        Ctx::Vehicle => 1,
        Ctx::Menu => 2,
    }
}

impl Engine {
    pub fn new(mode: Mode, settings: &Settings) -> Engine {
        Engine {
            mode,
            scheme: settings.scheme,
            tuning: settings.tuning.clone(),
            tables: Ctx::ALL.map(|c| settings.table(c)),
            over: None,
            last_us: None,
            active: false,
            blocked: Vec::new(),
            raw_prev: Vec::new(),
            captured: false,
            swallow_left: false,
            prev_buttons: 0,
            wheel_until: [0; 2],
            steer: Ramp::default(),
            pitch: Ramp::default(),
            left_trigger: Ramp::default(),
            right_trigger: Ramp::default(),
            avg: Default::default(),
        }
    }

    /// New layouts, scheme and tuning from a reloaded file; what is held
    /// and where the mouse is stay as they are.
    pub fn set_settings(&mut self, settings: &Settings) {
        self.scheme = settings.scheme;
        self.tuning = settings.tuning.clone();
        self.tables = Ctx::ALL.map(|c| settings.table(c));
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Whether F6 forced a layout (false: auto).
    pub fn forced(&self) -> bool {
        self.over.is_some()
    }

    /// The grab was asked for and could not be made: the engine counts the
    /// mouse as free, so the next click asks again.
    pub fn grab_failed(&mut self) {
        self.captured = false;
        self.swallow_left = false;
    }

    /// The engine is live: focused, no menu, no Command. Neutral otherwise.
    pub fn active(&self) -> bool {
        self.active
    }

    /// The mouse and ramp numbers in force.
    pub fn tuning(&self) -> &super::bindings::Tuning {
        &self.tuning
    }

    /// The mouse is grabbed.
    pub fn captured(&self) -> bool {
        self.captured
    }

    /// The layout in force: the F6 override, else on foot.
    pub fn ctx(&self) -> Ctx {
        self.over.unwrap_or(Ctx::Foot)
    }

    /// The title read a reading: averages count from here.
    pub fn handed(&mut self) {
        for a in &mut self.avg {
            a.restart();
        }
    }

    fn neutral(&mut self) {
        self.steer.reset();
        self.pitch.reset();
        self.left_trigger.reset();
        self.right_trigger.reset();
        self.avg = Default::default();
    }

    fn release(&mut self, out: &mut Output) {
        if self.captured {
            self.captured = false;
            out.capture = Some(false);
        }
    }

    pub fn poll(&mut self, f: &Frame<'_>) -> Output {
        let mut out = Output::default();
        let dt = match self.last_us.replace(f.now_us) {
            Some(prev) => (f.now_us.saturating_sub(prev) as f32 / 1e6).min(MAX_STEP),
            None => 0.0,
        };
        let alt = f.keys.contains(&Key::ALT_LEFT) || f.keys.contains(&Key::ALT_RIGHT);
        let active = f.focused && !f.overlay_open && !alt;
        let prev_buttons = std::mem::replace(&mut self.prev_buttons, f.buttons);
        if !active {
            // Focus lost, the menu open, or Command down: neutral at once,
            // the cursor free, nothing carried over.
            self.release(&mut out);
            if self.active {
                self.active = false;
                self.neutral();
            }
            self.raw_prev = f.keys.to_vec();
            self.swallow_left = false;
            out.ctx = Some(self.ctx());
            return out;
        }
        if !self.active {
            // Back (or opened for the first time): whatever is held now stays
            // dead until it has been let go once.
            self.active = true;
            self.blocked = f.keys.to_vec();
            if f.buttons & mouse_button::LEFT != 0 {
                self.swallow_left = true;
            }
            self.blocked.extend(Self::button_keys(f.buttons));
        }
        // Edges of the keys that steer the engine itself, blocked or not.
        let rising = |k: Key| f.keys.contains(&k) && !self.raw_prev.contains(&k);
        if rising(Key::F6) {
            self.over = match self.over {
                None => Some(Ctx::Foot),
                Some(Ctx::Foot) => Some(Ctx::Vehicle),
                Some(Ctx::Vehicle) => Some(Ctx::Menu),
                Some(Ctx::Menu) => None,
            };
            tracing::info!(
                "keyboard and mouse layout: {}",
                match self.over {
                    None => "auto",
                    Some(c) => c.section(),
                }
            );
        }
        let release_key = rising(Key::F5) || rising(Key::ESCAPE);
        self.raw_prev = f.keys.to_vec();
        self.blocked
            .retain(|k| f.keys.contains(k) || Self::button_keys(f.buttons).contains(k));
        let ctx = self.ctx();
        // Capture: a click into the window grabs, it is not a shot.
        let left_down = f.buttons & mouse_button::LEFT != 0;
        let left_rose = left_down && prev_buttons & mouse_button::LEFT == 0;
        if !left_down {
            self.swallow_left = false;
        }
        if self.captured && (release_key || ctx == Ctx::Menu) {
            self.release(&mut out);
        } else if !self.captured && left_rose && ctx != Ctx::Menu && f.cursor_inside {
            self.captured = true;
            self.swallow_left = true;
            out.capture = Some(true);
        }
        // The wheel is a tap of 60 ms per notch.
        if f.wheel > 0 {
            self.wheel_until[0] = f.now_us + WHEEL_HOLD_US;
        } else if f.wheel < 0 {
            self.wheel_until[1] = f.now_us + WHEEL_HOLD_US;
        }
        let mouse_live = self.captured || ctx == Ctx::Menu;
        let mut held: Vec<Key> = f.keys.to_vec();
        if mouse_live {
            held.extend(Self::button_keys(f.buttons));
            if self.swallow_left {
                held.retain(|k| *k != Key::MOUSE_LEFT);
            }
            if f.now_us < self.wheel_until[0] {
                held.push(Key::WHEEL_UP);
            }
            if f.now_us < self.wheel_until[1] {
                held.push(Key::WHEEL_DOWN);
            }
        }
        held.retain(|k| !self.blocked.contains(k));
        // Targets from the keys.
        let mut buttons = 0;
        let (mut lx, mut ly, mut lt, mut rt) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
        let (mut kx, mut ky) = (0.0_f32, 0.0_f32);
        let mut capped = false;
        for k in &held {
            for (bound, action) in &self.tables[table_index(ctx)] {
                if bound != k {
                    continue;
                }
                if ctx == Ctx::Vehicle && *action == Action::HalfThrottle {
                    capped = true;
                }
                match action.out(ctx, self.scheme) {
                    Some(Out::Button(b)) => buttons |= b,
                    Some(Out::LeftX(v)) => lx += v,
                    Some(Out::LeftY(v)) => ly += v,
                    Some(Out::LeftTrigger(v)) => lt = lt.max(v),
                    Some(Out::RightTrigger(v)) => rt = rt.max(v),
                    Some(Out::RightX(v)) => kx += v,
                    Some(Out::RightY(v)) => ky += v,
                    None => {}
                }
            }
        }
        if capped {
            rt = rt.min(HALF_THROTTLE);
        }
        lx = lx.clamp(-1.0, 1.0);
        ly = ly.clamp(-1.0, 1.0);
        if ctx == Ctx::Foot {
            let len = lx.hypot(ly);
            if len > 1.0 {
                lx /= len;
                ly /= len;
            }
        }
        // Analogue feel in a vehicle only; walking and menus are direct.
        let t = &self.tuning;
        if ctx == Ctx::Vehicle {
            self.steer.step(lx, dt, t.steer_rise, t.steer_fall);
            self.pitch.step(ly, dt, t.steer_rise, t.steer_fall);
            ly = self.pitch.value;
            self.left_trigger
                .step(lt, dt, t.throttle_rise, t.throttle_fall);
            self.right_trigger
                .step(rt, dt, t.throttle_rise, t.throttle_fall);
            (lx, lt, rt) = (
                self.steer.value,
                self.left_trigger.value,
                self.right_trigger.value,
            );
        } else {
            self.steer.value = lx;
            self.pitch.value = ly;
            self.left_trigger.value = lt;
            self.right_trigger.value = rt;
        }
        // The mouse as the right stick.
        let (mut rx, mut ry) = (0.0_f32, 0.0_f32);
        if self.captured && ctx != Ctx::Menu && dt > 0.0 {
            let aiming = f.buttons & mouse_button::RIGHT != 0 && !self.swallow_left;
            let factor = if ctx == Ctx::Vehicle {
                t.vehicle_factor
            } else if aiming {
                t.aim_factor
            } else {
                1.0
            };
            let per = factor / (t.stick_full_cps * dt.max(0.001));
            rx = (f.dx as f32 * per).clamp(-1.0, 1.0);
            let sign = if t.invert_y { 1.0 } else { -1.0 };
            ry = (sign * f.dy as f32 * per).clamp(-1.0, 1.0);
        }
        // Keys on the right stick join the mouse: the pair is cut to the
        // circle by the lift below.
        rx = (rx + kx.clamp(-1.0, 1.0)).clamp(-1.0, 1.0);
        ry = (ry + ky.clamp(-1.0, 1.0)).clamp(-1.0, 1.0);
        // Average since the title's last read, then over the dead zone.
        let values = [lx, ly, rx, ry, lt, rt];
        for (a, v) in self.avg.iter_mut().zip(values) {
            a.add(v, dt);
        }
        let g = |i: usize| self.avg[i].get();
        let (left_x, left_y) = lift_pair(g(0), g(1));
        let (right_x, right_y) = lift_pair(g(2), g(3));
        out.pad = PadOut {
            buttons,
            left_x,
            left_y,
            right_x,
            right_y,
            left_trigger: g(4).clamp(0.0, 1.0),
            right_trigger: g(5).clamp(0.0, 1.0),
        };
        out.ctx = Some(ctx);
        out
    }

    fn button_keys(buttons: u8) -> Vec<Key> {
        [
            (mouse_button::LEFT, Key::MOUSE_LEFT),
            (mouse_button::RIGHT, Key::MOUSE_RIGHT),
            (mouse_button::MIDDLE, Key::MOUSE_MIDDLE),
            (mouse_button::X1, Key::MOUSE_X1),
            (mouse_button::X2, Key::MOUSE_X2),
        ]
        .into_iter()
        .filter(|(bit, _)| buttons & bit != 0)
        .map(|(_, k)| k)
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::pad::{DEAD_ZONE, button};
    use super::*;

    fn engine() -> Engine {
        Engine::new(Mode::Pad, &Settings::default())
    }

    fn key(n: &str) -> Key {
        Key::parse(n).unwrap()
    }

    /// `reads`: the title reads a reading at every poll (averages restart).
    struct Rig {
        e: Engine,
        t: u64,
        reads: bool,
    }

    impl Rig {
        fn new() -> Rig {
            Rig {
                e: engine(),
                t: 1_000_000,
                reads: true,
            }
        }
        fn poll(&mut self, keys: &[Key], buttons: u8, focused: bool, overlay: bool) -> Output {
            self.t += 10_000;
            if self.reads {
                self.e.handed();
            }
            self.e.poll(&Frame {
                now_us: self.t,
                keys,
                focused,
                overlay_open: overlay,
                buttons,
                cursor_inside: true,
                ..Default::default()
            })
        }
        fn go(&mut self, keys: &[Key]) -> Output {
            self.poll(keys, 0, true, false)
        }
    }

    #[test]
    fn w_walks_on_foot_and_drives_in_a_vehicle() {
        let mut r = Rig::new();
        r.go(&[]);
        let o = r.go(&[key("KeyW")]);
        assert_eq!(o.pad.left_y, 1.0);
        assert_eq!((o.pad.left_trigger, o.pad.right_trigger), (0.0, 0.0));
        // F6 once: on foot (forced), twice: vehicle.
        for _ in 0..2 {
            r.go(&[key("F6")]);
            r.go(&[]);
        }
        assert_eq!(r.e.ctx(), Ctx::Vehicle);
        let mut o = Output::default();
        for _ in 0..40 {
            o = r.go(&[key("KeyW")]);
        }
        assert_eq!(o.pad.left_y, 0.0, "no left stick for W in a vehicle");
        assert_eq!(o.pad.right_trigger, 1.0);
    }

    fn into_vehicle(r: &mut Rig) {
        r.go(&[]);
        for _ in 0..2 {
            r.go(&[key("F6")]);
            r.go(&[]);
        }
        assert_eq!(r.e.ctx(), Ctx::Vehicle);
    }

    #[test]
    fn shift_caps_the_throttle_and_alone_gives_none() {
        let mut r = Rig::new();
        into_vehicle(&mut r);
        let mut o = Output::default();
        for _ in 0..60 {
            o = r.go(&[key("KeyW"), key("ShiftLeft")]);
        }
        assert!(
            (o.pad.right_trigger - 0.5).abs() < 1e-3,
            "{}",
            o.pad.right_trigger
        );
        // Shift alone is not a throttle.
        let mut r = Rig::new();
        into_vehicle(&mut r);
        for _ in 0..60 {
            o = r.go(&[key("ShiftLeft")]);
        }
        assert_eq!(o.pad.right_trigger, 0.0);
        // W alone is full.
        for _ in 0..60 {
            o = r.go(&[key("KeyW")]);
        }
        assert_eq!(o.pad.right_trigger, 1.0);
    }

    #[test]
    fn the_mouse_buttons_move_no_trigger_in_a_vehicle() {
        let mut r = Rig::new();
        // Grab on foot, then switch to a vehicle with the mouse captured.
        r.go(&[]);
        assert_eq!(
            r.poll(&[], mouse_button::LEFT, true, false).capture,
            Some(true)
        );
        r.poll(&[], 0, true, false);
        for _ in 0..2 {
            r.go(&[key("F6")]);
            r.go(&[]);
        }
        assert_eq!(r.e.ctx(), Ctx::Vehicle);
        assert!(r.e.captured());
        let mut o = Output::default();
        for _ in 0..40 {
            o = r.poll(&[], mouse_button::LEFT | mouse_button::RIGHT, true, false);
        }
        assert_eq!((o.pad.left_trigger, o.pad.right_trigger), (0.0, 0.0));
    }

    #[test]
    fn keys_on_the_right_stick_and_pitch_ramps_in_a_vehicle() {
        let s = Settings::parse("[on_foot]\nlook_right = KeyL\n[vehicle]\npitch_up = KeyI\n").0;
        let mut r = Rig {
            e: Engine::new(Mode::Pad, &s),
            t: 1_000_000,
            reads: true,
        };
        r.go(&[]);
        let o = r.go(&[key("KeyL")]);
        assert!(o.pad.right_x > 0.99 && o.pad.right_y == 0.0, "{:?}", o.pad);
        into_vehicle(&mut r);
        // Pitch ramps like steering: the first poll is a small fraction.
        let o = r.go(&[key("KeyI")]);
        assert!(
            o.pad.left_y > DEAD_ZONE && o.pad.left_y < 0.4,
            "{}",
            o.pad.left_y
        );
        let mut o = Output::default();
        for _ in 0..40 {
            o = r.go(&[key("KeyI")]);
        }
        assert_eq!(o.pad.left_y, 1.0);
        // Neutral again once let go and long enough.
        for _ in 0..40 {
            o = r.go(&[]);
        }
        assert_eq!(o.pad.left_y, 0.0);
    }

    #[test]
    fn a_german_y_cap_and_a_us_z_press_do_the_same() {
        use super::super::keys::Key as K;
        let german = K::from_host(0x2C, b'Y').unwrap();
        let us = K::from_host(0x2C, b'Z').unwrap();
        let mut a = Rig::new();
        let mut b = Rig::new();
        for r in [&mut a, &mut b] {
            for _ in 0..3 {
                r.go(&[key("F6")]);
                r.go(&[]);
            }
            assert_eq!(r.e.ctx(), Ctx::Menu);
        }
        let oa = a.go(&[german]);
        let ob = b.go(&[us]);
        assert_eq!(oa.pad, ob.pad);
        assert_eq!(oa.pad.left_trigger, 1.0);
    }

    #[test]
    fn a_vehicle_ramps_and_walking_does_not() {
        let mut r = Rig::new();
        r.go(&[]);
        assert_eq!(r.go(&[key("KeyD")]).pad.left_x, 1.0);
        for _ in 0..2 {
            r.go(&[key("F6")]);
            r.go(&[]);
        }
        r.go(&[]);
        let o = r.go(&[key("KeyD")]);
        // After one 10 ms poll of an 180 ms rise: a twentieth, lifted.
        assert!(
            o.pad.left_x > DEAD_ZONE && o.pad.left_x < 0.4,
            "{}",
            o.pad.left_x
        );
    }

    #[test]
    fn focus_loss_is_neutral_at_once_and_held_keys_wait_for_a_release() {
        let mut r = Rig::new();
        r.go(&[]);
        // Grab with a click, then hold W and the left button.
        let o = r.poll(&[], mouse_button::LEFT, true, false);
        assert_eq!(o.capture, Some(true));
        let o = r.poll(&[key("KeyW")], 0, true, false);
        assert_eq!(o.pad.left_y, 1.0);
        let o = r.poll(&[key("KeyW")], mouse_button::LEFT, true, false);
        assert_eq!(o.pad.right_trigger, 1.0);
        // Focus lost: neutral, cursor freed.
        let o = r.poll(&[key("KeyW")], mouse_button::LEFT, false, false);
        assert!(o.pad.is_neutral());
        assert_eq!(o.capture, Some(false));
        assert!(!r.e.captured());
        // Back with both still held: nothing until released.
        let o = r.poll(&[key("KeyW")], mouse_button::LEFT, true, false);
        assert!(o.pad.is_neutral(), "{:?}", o.pad);
        let o = r.poll(&[key("KeyW")], mouse_button::LEFT, true, false);
        assert!(o.pad.is_neutral());
        let o = r.poll(&[], 0, true, false);
        assert!(o.pad.is_neutral());
        let o = r.poll(&[key("KeyW")], 0, true, false);
        assert_eq!(o.pad.left_y, 1.0);
    }

    #[test]
    fn the_overlay_takes_everything_and_gives_nothing_back_late() {
        let mut r = Rig::new();
        r.go(&[]);
        r.poll(&[], mouse_button::LEFT, true, false);
        r.poll(&[], 0, true, false);
        let o = r.poll(&[key("KeyW"), key("KeyD")], mouse_button::RIGHT, true, true);
        assert!(o.pad.is_neutral());
        assert_eq!(o.capture, Some(false));
        // Closed while W is still down: dead until released.
        let o = r.poll(&[key("KeyW")], 0, true, false);
        assert!(o.pad.is_neutral());
        let o = r.poll(&[], 0, true, false);
        assert!(o.pad.is_neutral());
        assert_eq!(r.poll(&[key("KeyW")], 0, true, false).pad.left_y, 1.0);
    }

    #[test]
    fn command_acts_like_losing_focus() {
        let mut r = Rig::new();
        r.go(&[]);
        assert_eq!(r.go(&[key("KeyW")]).pad.left_y, 1.0);
        let o = r.go(&[key("KeyW"), key("AltLeft")]);
        assert!(o.pad.is_neutral());
    }

    #[test]
    fn the_click_that_grabs_is_not_a_shot_and_menus_free_the_mouse() {
        let mut r = Rig::new();
        r.go(&[]);
        let o = r.poll(&[], mouse_button::LEFT, true, false);
        assert_eq!(o.capture, Some(true));
        assert_eq!(o.pad.right_trigger, 0.0, "swallowed");
        let o = r.poll(&[], mouse_button::LEFT, true, false);
        assert_eq!(o.pad.right_trigger, 0.0, "still the same click");
        let o = r.poll(&[], 0, true, false);
        assert_eq!(o.capture, None);
        assert_eq!(
            r.poll(&[], mouse_button::LEFT, true, false)
                .pad
                .right_trigger,
            1.0
        );
        // Esc frees the mouse (and pauses).
        r.poll(&[], 0, true, false);
        let o = r.poll(&[key("Escape")], 0, true, false);
        assert_eq!(o.capture, Some(false));
        assert_eq!(o.pad.buttons & button::MENU, button::MENU);
        // Not captured: a click grabs again; a click does not shoot first.
        let o = r.poll(&[], mouse_button::LEFT, true, false);
        assert_eq!(o.capture, Some(true));
        // F6 to the menu situation frees it.
        r.poll(&[], 0, true, false);
        for _ in 0..3 {
            r.go(&[key("F6")]);
            r.go(&[]);
        }
        assert!(!r.e.captured());
    }

    #[test]
    fn mouse_motion_turns_the_right_stick_only_while_grabbed() {
        let mut r = Rig::new();
        let look = |r: &mut Rig, dx, dy, buttons| {
            r.t += 10_000;
            r.e.handed();
            r.e.poll(&Frame {
                now_us: r.t,
                focused: true,
                buttons,
                dx,
                dy,
                cursor_inside: true,
                ..Default::default()
            })
        };
        look(&mut r, 0, 0, 0);
        assert!(look(&mut r, 50, 50, 0).pad.is_neutral(), "not grabbed");
        look(&mut r, 0, 0, mouse_button::LEFT);
        look(&mut r, 0, 0, 0);
        let o = look(&mut r, 100, -100, 0);
        // A full diagonal is a full push of the stick: length one.
        assert!(o.pad.right_x > 0.7 && o.pad.right_y > 0.7, "{:?}", o.pad);
        // Up on the mouse is up on the stick, down is down.
        let o = look(&mut r, 0, 100, 0);
        assert!(o.pad.right_y < 0.0);
        // Nothing moved: nothing pushed.
        assert_eq!(look(&mut r, 0, 0, 0).pad.right_x, 0.0);
    }

    #[test]
    fn a_short_tap_in_a_long_frame_is_a_quarter_of_the_push() {
        let mut r = Rig::new();
        r.go(&[]);
        r.reads = false;
        r.e.handed();
        let mut o = Output::default();
        let w = [key("KeyW")];
        for i in 0..20 {
            o = r.go(if i < 5 { &w[..] } else { &[] });
        }
        let want = lift_pair(0.25, 0.0).0;
        assert!(
            (o.pad.left_y - want).abs() < 0.03,
            "{} vs {want}",
            o.pad.left_y
        );
    }
}
