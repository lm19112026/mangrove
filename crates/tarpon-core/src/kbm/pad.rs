//! The virtual pad's values, and how two pads merge.

/// Gamepad buttons. The bits are the ones `tarpon-hle`'s `gameinput` uses
/// (it asserts so).
pub mod button {
    pub const MENU: u32 = 0x1;
    pub const VIEW: u32 = 0x2;
    pub const A: u32 = 0x4;
    pub const B: u32 = 0x8;
    pub const X: u32 = 0x10;
    pub const Y: u32 = 0x20;
    pub const UP: u32 = 0x40;
    pub const DOWN: u32 = 0x80;
    pub const LEFT: u32 = 0x100;
    pub const RIGHT: u32 = 0x200;
    pub const LEFT_SHOULDER: u32 = 0x400;
    pub const RIGHT_SHOULDER: u32 = 0x800;
    pub const LEFT_STICK: u32 = 0x1000;
    pub const RIGHT_STICK: u32 = 0x2000;
}

/// A pad: triggers 0 to 1, sticks -1 to 1 (up positive).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PadOut {
    pub buttons: u32,
    pub left_trigger: f32,
    pub right_trigger: f32,
    pub left_x: f32,
    pub left_y: f32,
    pub right_x: f32,
    pub right_y: f32,
}

impl PadOut {
    pub fn is_neutral(&self) -> bool {
        *self == PadOut::default()
    }
}

/// The title's dead zone as a stick's length (about 0.24): output is lifted
/// over it, or the first quarter of a key's travel does nothing.
pub const DEAD_ZONE: f32 = 0.24;

/// Lifts a nonzero axis value over the dead zone, keeping its sign and the
/// full value at 1.
pub fn lift(v: f32) -> f32 {
    if v == 0.0 || !v.is_finite() {
        return 0.0;
    }
    let m = v.abs().min(1.0);
    v.signum() * (DEAD_ZONE + (1.0 - DEAD_ZONE) * m)
}

/// Lifts a stick as a pair: the length goes over the dead zone, the
/// direction stays. (Lifting each axis alone bends a mostly-sideways push
/// towards the diagonal.)
pub fn lift_pair(x: f32, y: f32) -> (f32, f32) {
    let len = x.hypot(y);
    if len == 0.0 || !len.is_finite() {
        return (0.0, 0.0);
    }
    // Past a length of one the pair is cut to the circle (lift(1) is 1).
    let s = lift(len.min(1.0)) / len;
    (x * s, y * s)
}

fn push(v: (f32, f32)) -> f32 {
    v.0.hypot(v.1)
}

/// Merges `extra` (keys and mouse) into `base` (a connected pad): buttons add
/// up, each stick is taken as a pair from the source pushed further (the pad
/// on a tie), each trigger takes the larger. A pushed pad is never
/// overridden by one mouse count.
pub fn merge(base: PadOut, extra: PadOut) -> PadOut {
    let (lx, ly) = if push((extra.left_x, extra.left_y)) > push((base.left_x, base.left_y)) {
        (extra.left_x, extra.left_y)
    } else {
        (base.left_x, base.left_y)
    };
    let (rx, ry) = if push((extra.right_x, extra.right_y)) > push((base.right_x, base.right_y)) {
        (extra.right_x, extra.right_y)
    } else {
        (base.right_x, base.right_y)
    };
    PadOut {
        buttons: base.buttons | extra.buttons,
        left_trigger: base.left_trigger.max(extra.left_trigger),
        right_trigger: base.right_trigger.max(extra.right_trigger),
        left_x: lx,
        left_y: ly,
        right_x: rx,
        right_y: ry,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pushed_pad_stick_survives_one_mouse_count() {
        let pad = PadOut {
            right_x: 0.9,
            right_y: -0.3,
            ..Default::default()
        };
        let mouse = PadOut {
            right_x: 0.01,
            right_y: 0.0,
            ..Default::default()
        };
        let m = merge(pad, mouse);
        assert_eq!((m.right_x, m.right_y), (0.9, -0.3));
        // And the other way round: a bigger push wins as a pair.
        let m = merge(mouse, pad);
        assert_eq!((m.right_x, m.right_y), (0.9, -0.3));
    }

    #[test]
    fn buttons_add_and_triggers_take_the_larger() {
        let a = PadOut {
            buttons: button::A,
            left_trigger: 0.3,
            right_trigger: 1.0,
            ..Default::default()
        };
        let b = PadOut {
            buttons: button::B,
            left_trigger: 0.8,
            right_trigger: 0.0,
            ..Default::default()
        };
        let m = merge(a, b);
        assert_eq!(m.buttons, button::A | button::B);
        assert_eq!((m.left_trigger, m.right_trigger), (0.8, 1.0));
        assert_eq!(merge(a, PadOut::default()), a);
    }

    #[test]
    fn lifting_a_pair_keeps_its_direction() {
        for (x, y) in [(0.5f32, 0.01f32), (0.3, -0.3), (-0.02, 0.4), (0.0, 0.1)] {
            let (a, b) = lift_pair(x, y);
            assert!(
                (a.hypot(b) - lift(x.hypot(y))).abs() < 1e-5,
                "length {x} {y}"
            );
            let before = y.atan2(x);
            let after = b.atan2(a);
            assert!(
                (before - after).abs() < 1e-4,
                "angle {x} {y}: {before} {after}"
            );
        }
        assert_eq!(lift_pair(0.0, 0.0), (0.0, 0.0));
        // Full push on one axis stays full; a corner is cut to the circle.
        assert_eq!(lift_pair(1.0, 0.0), (1.0, 0.0));
        let (a, b) = lift_pair(1.0, 1.0);
        assert!((a.hypot(b) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn lifting_keeps_zero_sign_and_full_travel() {
        assert_eq!(lift(0.0), 0.0);
        assert_eq!(lift(1.0), 1.0);
        assert_eq!(lift(-1.0), -1.0);
        assert!(lift(0.001) >= DEAD_ZONE);
        assert!(lift(-0.5) < -DEAD_ZONE && lift(-0.5) > -1.0);
        assert_eq!(lift(f32::NAN), 0.0);
    }
}
