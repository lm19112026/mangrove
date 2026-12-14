//! `TARPON_SHADER_INTOPS`: fewer integer instructions in the translated
//! code (INTOPS, 12 Dec 2026). Off by default.
//!
//! The value is a level (`1`, `2`, ...: each level is a set of exact
//! rewrites, see [`level_mask`]), a comma-separated list of names, a `0x`
//! hexadecimal mask, or `all` (every exact rewrite). Every exact rewrite
//! gives bit-identical results to the translation without it (the sites say
//! why). Bits from 16 up are diagnostics that are NOT exact: they take an
//! emulation out to measure what it costs (an upper bound), and are never
//! play settings. The translation differs, so the shader cache keys on the
//! mask ([`Features::INTOPS`](super::Features::INTOPS) names the programs a
//! bit can change).

#[cfg(test)]
use std::cell::Cell;

/// A float operand that is known to have no denormal bits (a constant that
/// is not a denormal, the result of a flush, of an integer conversion, of a
/// rounding to a whole number, of a maximum or minimum of such values, ...)
/// is not flushed again (`Lower::ftz`): the flush of such a value is the
/// identity.
pub const KNOWN_FLUSHED: u32 = 1 << 0;
/// A normalized code's float with the divisor known only at run time
/// (`Lower::norm_quotient_by`, typed views made raw): the small quotient
/// `floor(a * r / d)` (at most 15) from a float multiply by the rounded
/// reciprocal of `d` and a truncation, not an integer division. Exact: the
/// estimate's error is below 2^-19 and the quotient's fraction is at least
/// `1 / d` away from a whole number (the tests check every code).
pub const NORM_NO_DIV: u32 = 1 << 1;
/// A maximum or minimum of two operands not known to be flushed
/// (`Lower::max_min`) flushes its result once instead of both operands, and
/// orders two zeros where both exponents are 0. Exact: where both are zeros
/// or denormals the result is the ordered zero of their signs, as before;
/// otherwise the host's FMax/FMin picks the same operand of the raw values
/// as of the flushed ones (a denormal lies between -0 and the smallest
/// normal of its sign, and a NaN loses either way), so flushing the pick is
/// flushing the result.
pub const LATE_FLUSH: u32 = 1 << 2;

/// Diagnostic, not exact: the legacy multiply is a plain multiply.
pub const DIAG_LEGACY: u32 = 1 << 16;
/// Diagnostic, not exact: no denormal flush of float operands (`ftz`).
pub const DIAG_FTZ: u32 = 1 << 17;
/// Diagnostic, not exact: no ordering of two zeros in a maximum or minimum
/// (the host's FMax/FMin gives either zero).
pub const DIAG_ORDER: u32 = 1 << 18;

/// Every exact rewrite.
pub const ALL_EXACT: u32 = KNOWN_FLUSHED | NORM_NO_DIV | LATE_FLUSH;

const NAMES: &[(&str, u32)] = &[
    ("flushed", KNOWN_FLUSHED),
    ("norm_no_div", NORM_NO_DIV),
    ("late_flush", LATE_FLUSH),
    ("diag_legacy", DIAG_LEGACY),
    ("diag_ftz", DIAG_FTZ),
    ("diag_order", DIAG_ORDER),
];

/// The exact rewrites of level `n`: 1 known-flushed operands, 2 adds the
/// normalized codes without integer division, 3 the late flush of maxima
/// and minima. Levels past the last give every exact rewrite.
pub fn level_mask(n: u32) -> u32 {
    match n {
        0 => 0,
        1 => KNOWN_FLUSHED,
        2 => KNOWN_FLUSHED | NORM_NO_DIV,
        _ => ALL_EXACT,
    }
}

/// The mask `value` names; an unknown name is an error. A plain decimal
/// number is a level ([`level_mask`]).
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
        return Ok(level_mask(n));
    }
    let mut mask = 0;
    for name in value.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        if let Ok(n) = name.parse::<u32>() {
            mask |= level_mask(n);
            continue;
        }
        match NAMES.iter().find(|(n, _)| *n == name) {
            Some(&(_, bit)) => mask |= bit,
            None => return Err(format!("unknown integer-op rewrite {name:?}")),
        }
    }
    Ok(mask)
}

/// The run's mask (`TARPON_SHADER_INTOPS`).
pub fn intops() -> u32 {
    #[cfg(test)]
    if let Some(mask) = TEST_MASK.with(Cell::get) {
        return mask;
    }
    static MASK: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MASK.get_or_init(|| match std::env::var("TARPON_SHADER_INTOPS") {
        Ok(v) => parse(&v).unwrap_or_else(|e| {
            eprintln!("TARPON_SHADER_INTOPS ignored: {e}");
            0
        }),
        Err(_) => 0,
    })
}

/// Whether `bit` is on ([`intops`]). Notes [`Features::INTOPS`] for the
/// program being translated: the caller is a site the bit can change,
/// whatever its value.
pub(crate) fn on(bit: u32) -> bool {
    super::features::note(super::Features::INTOPS);
    intops() & bit != 0
}

#[cfg(test)]
std::thread_local! {
    static TEST_MASK: Cell<Option<u32>> = const { Cell::new(None) };
}

/// Runs `f` with [`intops`] as `mask` on this thread.
#[cfg(test)]
pub(crate) fn with_intops<R>(mask: u32, f: impl FnOnce() -> R) -> R {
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
    fn levels_names_and_masks_parse() {
        assert_eq!(parse(""), Ok(0));
        assert_eq!(parse("0"), Ok(0));
        assert_eq!(parse("1"), Ok(KNOWN_FLUSHED));
        assert_eq!(parse("2"), Ok(KNOWN_FLUSHED | NORM_NO_DIV));
        assert_eq!(parse("3"), Ok(ALL_EXACT));
        assert_eq!(parse("9"), Ok(ALL_EXACT));
        assert_eq!(parse("all"), Ok(ALL_EXACT));
        assert_eq!(
            parse("flushed, norm_no_div"),
            Ok(KNOWN_FLUSHED | NORM_NO_DIV)
        );
        assert_eq!(parse("1,diag_ftz"), Ok(KNOWN_FLUSHED | DIAG_FTZ));
        assert_eq!(parse("0x10000"), Ok(DIAG_LEGACY));
        assert!(parse("fast").is_err());
        // No level turns a diagnostic on.
        for n in 0..8 {
            assert_eq!(level_mask(n) & !ALL_EXACT, 0);
        }
    }
}

#[cfg(test)]
mod quotient_tests {
    /// `NORM_NO_DIV` (`Lower::small_quotient`): for every code `a < d` of
    /// every width the typed views made raw decode at run time, the float
    /// estimate `trunc(f32(a * r) * f32(1 / d))` is the integer division's
    /// `floor(a * r / d)`, on IEEE f32 multiplies as every host has.
    #[test]
    fn the_small_quotient_is_the_division_for_every_code() {
        for w in [2u32, 7, 8, 10, 15, 16] {
            let d = (1u64 << w) - 1;
            let r = ((1u64 << 32) % d) as u32;
            let rd = 1.0f32 / d as f32;
            for a in 0..d as u32 {
                let t = a * r;
                let want = t / d as u32;
                let got = (t as f32 * rd) as u32;
                assert_eq!(got, want, "width {w} code {a}");
            }
        }
    }
}
