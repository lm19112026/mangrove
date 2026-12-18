//! `TARPON_LOD_DISTANCE=<metres>` (off by default): how far the title draws
//! its detailed models, made longer than its 1,000 m.
//!
//! The title turns the settings' `lodScale` (0..1, from +0xd4 of the live
//! settings, `settings.xml` `advancedGraphics`) into a distance in the
//! function +0x5edebc0 (game_scarlett_master.exe 1.0.2.1, image offsets):
//! `clamp(lodScale, 0, 1) * 950 + 50` metres, stored at +0x6b520b0. Since the
//! scale is clamped, no setting goes past 1,000 m, and the title stores 1.0
//! into the scale again some time into a run, so a changed setting does not
//! stay either. Here the 950 (a float the instruction at +0x5edebd3 loads
//! from the read-only data, which other code loads too) is read from a
//! float of ours instead, in the padding after the code: `metres - 50`, so
//! that the title's own 1.0 gives `metres`. The other readers of the 950 are
//! not touched. What it costs: the models of the middle detail levels are
//! drawn farther out, so more draws and more to stream (the pools of the
//! title are sized for 1,000 m; `TARPON_QUALITY`'s `+object_detail_distance`
//! is the other half, which this does not need).
//!
//! The instruction is compared byte for byte first, and so is the padding
//! the constant goes in; a build that differs is left alone, and said so.
//! Plain std in its logic, so its tests run everywhere.

/// The switch.
pub const SWITCH: &str = "TARPON_LOD_DISTANCE";

/// `vmovss xmm1, [rip + 0x2939ed]` in the distance function: the 950.
pub const LOAD: u32 = 0x05ed_ebd3;
pub const LOAD_BYTES: [u8; 8] = [0xc5, 0xfa, 0x10, 0x0d, 0xed, 0x39, 0x29, 0x00];
/// Padding at the end of the title's code (`int3`s; the divide-clamp
/// trampoline of [`crate::resolution`] has the first 16 bytes).
pub const CAVE: u32 = 0x05f4_0976;
pub const CAVE_BYTES: [u8; 4] = [0xcc; 4];

/// Metres the switch's value asks for: 1,000 to 8,000 (the title's own is
/// 1,000), else `None` and said why.
pub fn parse(spec: &str) -> Option<f32> {
    let v: f32 = spec.trim().parse().ok()?;
    (v.is_finite() && (1000.0..=8000.0).contains(&v)).then_some(v)
}

/// The instruction's replacement for `metres`: the same load, pointed at the
/// float in the cave.
pub fn load_code() -> [u8; 8] {
    let mut c = LOAD_BYTES;
    let rel = (i64::from(CAVE) - (i64::from(LOAD) + 8)) as i32;
    c[4..8].copy_from_slice(&rel.to_le_bytes());
    c
}

/// The float the cave holds: what is added to 50 m.
pub fn cave_value(metres: f32) -> [u8; 4] {
    (metres - 50.0).to_le_bytes()
}

/// Puts the patch in the image mapped at `base`: the line to log.
#[cfg(windows)]
pub fn patch(base: u64, metres: f32) -> Result<String, String> {
    // The constant first (nothing reads it yet), then the load that reaches it.
    if !crate::patch::patch_code(base, CAVE, &CAVE_BYTES, &cave_value(metres)) {
        return Err("the padding for the constant is not what this build has".into());
    }
    if !crate::patch::patch_code(base, LOAD, &LOAD_BYTES, &load_code()) {
        // Put the padding back so that nothing is half done.
        let _ = crate::patch::patch_code(base, CAVE, &cave_value(metres), &CAVE_BYTES);
        return Err("the distance function's load is not what this build has".into());
    }
    Ok(format!(
        "detailed models are drawn to {metres} m (the title's own 1000), load at +{LOAD:#x} reads the constant at +{CAVE:#x}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_range_is_1000_to_8000() {
        assert_eq!(parse("2000"), Some(2000.0));
        assert_eq!(parse(" 1000 "), Some(1000.0));
        for bad in ["", "999", "8001", "x", "nan", "inf"] {
            assert_eq!(parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn the_load_keeps_its_opcode_and_reaches_the_cave() {
        let c = load_code();
        assert_eq!(c[..4], LOAD_BYTES[..4]);
        let rel = i32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        assert_eq!(i64::from(LOAD) + 8 + i64::from(rel), i64::from(CAVE));
    }

    #[test]
    fn the_constant_is_the_distance_less_50() {
        assert_eq!(f32::from_le_bytes(cave_value(2000.0)), 1950.0);
    }

    #[test]
    fn the_cave_is_clear_of_the_divide_trampoline() {
        // crate::resolution::DIV_TRAMP is 16 bytes at 0x5f40966.
        const { assert!(CAVE >= 0x05f4_0966 + 16) };
    }
}
