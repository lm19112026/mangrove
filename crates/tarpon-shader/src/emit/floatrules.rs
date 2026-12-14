//! `TARPON_SHADER_FLOATRULES`: drop console float rules the translation
//! emulates with integer code (12 Dec 2026). Off by default. NOT exact: a dropped rule
//! gives the host's IEEE result where the console's rule would differ.
//!
//! The value is a bit mask (decimal or `0x` hexadecimal) or a
//! comma-separated list of names:
//! - 1 `legacy`: the legacy multiply (`v_mul_legacy_f32`, and the zero rule
//!   of `v_fma_legacy_f32` / `v_mad_legacy_f32`) is the plain product, so
//!   `0 * inf` is NaN instead of +0, a denormal factor is not read as 0, and
//!   a zero product keeps its sign;
//! - 2 `flush`: float operands are not flushed (a denormal operand stays a
//!   denormal in max/min/med3, conversions and the legacy fused multiply-add);
//! - 4 `order`: a maximum or minimum of two zeros is the host's (either
//!   zero), not the console's ordering of -0 below +0.
//!
//! The INTOPS replays (intops-2026-12-12.md section 7) found no changed output
//! word on any of eight captured frames, and ~1.7 ms of light-frame GPU time
//! (all three). The shader cache keys on the mask
//! ([`Features::FLOATRULES`](super::Features::FLOATRULES) names the programs
//! a bit can change).

#[cfg(test)]
use std::cell::Cell;

/// The legacy multiply's zero rule is dropped.
pub const LEGACY: u32 = 1 << 0;
/// The denormal flush of float operands is dropped.
pub const FLUSH: u32 = 1 << 1;
/// The ordering of two zeros in a maximum or minimum is dropped.
pub const ORDER: u32 = 1 << 2;
/// Every rule.
pub const ALL: u32 = LEGACY | FLUSH | ORDER;

const NAMES: &[(&str, u32)] = &[
    ("legacy", LEGACY),
    ("flush", FLUSH),
    ("order", ORDER),
    ("all", ALL),
];

/// The mask `value` names; an unknown name or bit is an error.
pub fn parse(value: &str) -> Result<u32, String> {
    let value = value.trim();
    let mask = if let Some(hex) = value.strip_prefix("0x") {
        u32::from_str_radix(hex, 16).map_err(|e| format!("{value}: {e}"))?
    } else if value.is_empty() {
        0
    } else if let Ok(n) = value.parse::<u32>() {
        n
    } else {
        let mut mask = 0;
        for name in value.split(',').map(str::trim).filter(|n| !n.is_empty()) {
            match NAMES.iter().find(|(n, _)| *n == name) {
                Some(&(_, bit)) => mask |= bit,
                None => return Err(format!("unknown float rule {name:?}")),
            }
        }
        mask
    };
    if mask & !ALL != 0 {
        return Err(format!(
            "{value}: bits {:#x} name no float rule",
            mask & !ALL
        ));
    }
    Ok(mask)
}

/// The run's mask (`TARPON_SHADER_FLOATRULES`).
pub fn floatrules() -> u32 {
    #[cfg(test)]
    if let Some(mask) = TEST_MASK.with(Cell::get) {
        return mask;
    }
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| match std::env::var("TARPON_SHADER_FLOATRULES") {
        Ok(v) => parse(&v).unwrap_or_else(|e| {
            eprintln!("TARPON_SHADER_FLOATRULES ignored: {e}");
            0
        }),
        Err(_) => 0,
    })
}

/// Whether the rule `bit` is dropped ([`floatrules`]). Notes
/// [`Features::FLOATRULES`](super::Features::FLOATRULES) for the program
/// being translated: the caller is a site the bit can change, whatever its
/// value.
pub(crate) fn dropped(bit: u32) -> bool {
    super::features::note(super::Features::FLOATRULES);
    floatrules() & bit != 0
}

#[cfg(test)]
std::thread_local! {
    static TEST_MASK: Cell<Option<u32>> = const { Cell::new(None) };
}

/// Runs `f` with [`floatrules`] as `mask` on this thread.
#[cfg(test)]
pub(crate) fn with_floatrules<R>(mask: u32, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<u32>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_MASK.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(TEST_MASK.with(|c| c.replace(Some(mask))));
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_and_names_parse() {
        assert_eq!(parse(""), Ok(0));
        assert_eq!(parse("0"), Ok(0));
        assert_eq!(parse("7"), Ok(ALL));
        assert_eq!(parse("6"), Ok(FLUSH | ORDER));
        assert_eq!(parse("0x1"), Ok(LEGACY));
        assert_eq!(parse("flush, order"), Ok(FLUSH | ORDER));
        assert_eq!(parse("all"), Ok(ALL));
        assert!(parse("8").is_err());
        assert!(parse("fast").is_err());
    }
}
