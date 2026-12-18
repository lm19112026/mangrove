//! `TARPON_SHADER_OPT`: exact translator shortcuts and two diagnostics,
//! one bit mask, off by default. Every shortcut gives bit-identical results
//! to the translation without it (the sites say why); the diagnostics do
//! not and are never play settings.
//!
//! The value is a comma-separated list of names (`quad`, `barriers`, ...), a
//! decimal number or a `0x` hexadecimal one, or `all` (every exact shortcut,
//! no diagnostic). The translation differs, so the shader cache keys on the
//! mask ([`Features::OPT`](super::Features::OPT) names the programs a bit
//! can change).

#[cfg(test)]
use std::cell::Cell;

/// Quad permutations (`DPP` quad_perm, `ds_swizzle` in quad mode) with a
/// constant pattern read once, or through one quad operation, instead of
/// four reads and four selects (`Lower::quad_perm`).
pub const QUAD: u32 = 1 << 0;
/// Each `s_barrier` gets the device-memory fence only where a buffer or
/// image write can reach it and an access can follow it
/// (`barriers::fence_plan`), where the default fences every barrier of a
/// program that writes anywhere.
pub const BARRIERS: u32 = 1 << 1;
/// Every exact shortcut.
pub const ALL_EXACT: u32 = QUAD | BARRIERS;
/// Diagnostic, not exact: reads of heap textures set no read mark. The host
/// leaves such views null, so a run shows the cost of the marks only (one
/// replay for a cost measurement), never what a game needs.
pub const READ_MARKS_STUB: u32 = 1 << 16;
/// Read marks of every lane, without the wave coalescing of
/// `Lower::mark_lead`: the same bits end up set (a lane that reads a stale 0
/// only ORs again; helper lanes mark what their quad's lanes read), for an
/// A/B of the coalescing's own cost.
pub const READ_MARKS_LANES: u32 = 1 << 17;

/// Diagnostic, not exact: the candidate loop (`rtcand`) answers "no leaf" for every candidate, a pure miss for the
/// walk. Also `TARPON_RT_CAND_NOLEAF=1`.
pub const CAND_NOLEAF: u32 = 1 << 18;

/// The candidate loop counts which structures it reads (`rtslots::read_count`).
pub const RT_COUNT: u32 = 1 << 19;

const NAMES: &[(&str, u32)] = &[
    ("cand_noleaf", CAND_NOLEAF),
    ("rt_count", RT_COUNT),
    ("quad", QUAD),
    ("barriers", BARRIERS),
    ("read_marks_stub", READ_MARKS_STUB),
    ("read_marks_lanes", READ_MARKS_LANES),
];

/// The mask `value` names; an unknown name is an error.
pub fn parse(value: &str) -> Result<u32, String> {
    let value = value.trim();
    if value.is_empty() || value == "0" {
        return Ok(0);
    }
    if value == "all" {
        return Ok(ALL_EXACT);
    }
    if let Some(hex) = value.strip_prefix("0x") {
        return u32::from_str_radix(hex, 16).map_err(|e| format!("{value}: {e}"));
    }
    if let Ok(n) = value.parse::<u32>() {
        return Ok(n);
    }
    let mut mask = 0;
    for name in value.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        match NAMES.iter().find(|(n, _)| *n == name) {
            Some(&(_, bit)) => mask |= bit,
            None => return Err(format!("unknown shader option {name:?}")),
        }
    }
    Ok(mask)
}

/// The run's mask (`TARPON_SHADER_OPT`).
pub fn shader_opt() -> u32 {
    #[cfg(test)]
    if let Some(mask) = TEST_OPT.with(Cell::get) {
        return mask;
    }
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| {
        let mask = match std::env::var("TARPON_SHADER_OPT") {
            Ok(v) => parse(&v).unwrap_or_else(|e| {
                eprintln!("TARPON_SHADER_OPT ignored: {e}");
                0
            }),
            Err(_) => 0,
        };
        let noleaf =
            std::env::var("TARPON_RT_CAND_NOLEAF").is_ok_and(|v| v != "0" && !v.is_empty());
        mask | if noleaf { CAND_NOLEAF } else { 0 }
            | if crate::rtslots::read_count() { RT_COUNT } else { 0 }
    })
}

/// Whether `bit` is on ([`shader_opt`]).
pub fn opt(bit: u32) -> bool {
    shader_opt() & bit != 0
}

/// How a `quad_perm` pattern reads its quad.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuadShape {
    /// Every lane reads this lane (0 to 3) of its quad.
    Broadcast(u32),
    /// Every lane reads its neighbour across X (0), Y (1) or the diagonal
    /// (2): the lane index xor 1, 2 or 3 (`DXIL QuadOpKind`).
    Across(u8),
}

/// The shape of a `quad_perm` control `pattern` (lane `i` reads lane
/// `pattern >> 2i & 3`), if it is a broadcast or a swap.
pub fn quad_shape(pattern: u8) -> Option<QuadShape> {
    let pick = |lane: u32| u32::from(pattern >> (2 * lane) & 3);
    if (1..4).all(|lane| pick(lane) == pick(0)) {
        return Some(QuadShape::Broadcast(pick(0)));
    }
    (1..4u32)
        .find(|&x| (0..4).all(|lane| pick(lane) == lane ^ x))
        .map(|x| QuadShape::Across(x as u8 - 1))
}

#[cfg(test)]
std::thread_local! {
    static TEST_OPT: Cell<Option<u32>> = const { Cell::new(None) };
}

/// Runs `f` with [`shader_opt`] as `mask` on this thread.
#[cfg(test)]
pub(crate) fn with_shader_opt<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_OPT.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(TEST_OPT.with(|c| c.replace(Some(mask))));
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_numbers_and_all_parse() {
        assert_eq!(parse(""), Ok(0));
        assert_eq!(parse("0"), Ok(0));
        assert_eq!(parse("quad"), Ok(QUAD));
        assert_eq!(parse("quad, barriers"), Ok(QUAD | BARRIERS));
        assert_eq!(parse("3"), Ok(3));
        assert_eq!(parse("0x10002"), Ok(READ_MARKS_STUB | BARRIERS));
        assert_eq!(parse("all"), Ok(ALL_EXACT));
        assert!(parse("nope").is_err());
        // `all` holds no diagnostic.
        assert_eq!(ALL_EXACT & (READ_MARKS_STUB | READ_MARKS_LANES), 0);
    }

    /// The shapes name exactly the permutations `quad_pick` computes: for
    /// every one of the 256 patterns, the lane a shape reads is the lane the
    /// pattern gives.
    #[test]
    fn quad_shapes_match_the_pattern_for_all_256_controls() {
        let (mut broadcast, mut across) = (0, 0);
        for pattern in 0..=255u8 {
            let Some(shape) = quad_shape(pattern) else {
                continue;
            };
            for lane in 0..4u32 {
                let wanted = u32::from(pattern >> (2 * lane) & 3);
                let read = match shape {
                    QuadShape::Broadcast(l) => l,
                    QuadShape::Across(kind) => lane ^ (u32::from(kind) + 1),
                };
                assert_eq!(read, wanted, "pattern {pattern:#x} lane {lane}");
            }
            match shape {
                QuadShape::Broadcast(_) => broadcast += 1,
                QuadShape::Across(_) => across += 1,
            }
        }
        assert_eq!((broadcast, across), (4, 3));
        assert_eq!(quad_shape(0xB1), Some(QuadShape::Across(0)));
        assert_eq!(quad_shape(0x4E), Some(QuadShape::Across(1)));
        assert_eq!(quad_shape(0x1B), Some(QuadShape::Across(2)));
        assert_eq!(quad_shape(0xE4), None);
    }

    #[test]
    fn the_test_override_nests_and_restores() {
        assert_eq!(with_shader_opt(QUAD, || with_shader_opt(0, shader_opt)), 0);
        assert_eq!(with_shader_opt(QUAD, shader_opt), QUAD);
    }
}
