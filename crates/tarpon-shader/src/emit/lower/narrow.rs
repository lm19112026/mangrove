//! An f32 narrowed to an f16 to nearest even in few operations
//! ([`Lower::narrow16_even`]): used by [`Lower::narrow16`] for all
//! nearest-even 16-bit results and by `typed_raw` for typed views' half
//! channels.

use super::{Bin, Lower, V, pred};

impl Lower<'_> {
    /// An f32 narrowed to an f16 to nearest even, with the bits of the long
    /// form [`Self::narrow16`] takes to nearest even for every input
    /// ([`model`]). A normal half is rounded on the bits, the exponent's
    /// rebasing and the rounding bias in one addition (a mantissa rounded
    /// up carries into the exponent; from 65520 on, infinity included, the
    /// result reaches 0x7C00, infinity). A denormal half (below 2^-14) is
    /// the low bits of `|f| + 0.5` in f32: the ulp of 0.5 is 2^-24, the
    /// smallest half's, so the addition (IEEE, to nearest even, as DXIL's
    /// `fadd` is on every host) does the rounding, and an f32 denormal,
    /// flushed by the host or not, gives a zero. A NaN keeps the top of its
    /// payload, quieted.
    pub(super) fn narrow16_even(&mut self, f: V) -> V {
        let c = self.cur;
        let x = self.as_int(f);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k13, k16) = (k(self, 13), k(self, 16));
        let t = self.s.m.bin(c, Bin::LShr, x, k16);
        let m = k(self, 0x8000);
        let sign = self.s.m.bin(c, Bin::And, t, m);
        let m = k(self, 0x7FFF_FFFF);
        let a = self.s.m.bin(c, Bin::And, x, m);
        // Normal halves: (a - (112 << 23) + 0xFFF + odd) >> 13.
        let top = self.s.m.bin(c, Bin::LShr, a, k13);
        let one = k(self, 1);
        let odd = self.s.m.bin(c, Bin::And, top, one);
        let bias = k(self, BIAS);
        let up = self.s.m.bin(c, Bin::Add, a, bias);
        let up = self.s.m.bin(c, Bin::Add, up, odd);
        let normal = self.s.m.bin(c, Bin::LShr, up, k13);
        let inf = k(self, 0x7C00);
        let over = self.s.m.cmp(c, pred::IUGE, normal, inf);
        let normal = self.s.m.select(c, over, inf, normal);
        // Denormal halves: |f| + 0.5, less the bits of 0.5.
        let fa = self.as_float(a);
        let half = self.s.m.f32(HALF);
        let sum = self.s.m.bin(c, Bin::Add, fa, half);
        let sum = self.as_int(sum);
        let half = k(self, HALF);
        let den = self.s.m.bin(c, Bin::Sub, sum, half);
        let min_normal = k(self, MIN_NORMAL);
        let small = self.s.m.cmp(c, pred::IULT, a, min_normal);
        let r = self.s.m.select(c, small, den, normal);
        // A NaN: `a >> 13` holds 0x3FC00 and the payload's top ten bits.
        let infinity = k(self, 0x7F80_0000);
        let is_nan = self.s.m.cmp(c, pred::IUGT, a, infinity);
        let quiet = k(self, 0x7E00);
        let nan = self.s.m.bin(c, Bin::Or, top, quiet);
        let low15 = k(self, 0x7FFF);
        let nan = self.s.m.bin(c, Bin::And, nan, low15);
        let r = self.s.m.select(c, is_nan, nan, r);
        self.s.m.bin(c, Bin::Or, r, sign)
    }
}

/// The exponent's rebasing (-(112 << 23)) and the rounding bias (0xFFF).
const BIAS: u32 = 0x0FFF_u32.wrapping_sub(0x3800_0000);
/// 0.5 in f32.
const HALF: u32 = 0x3F00_0000;
/// 2^-14 in f32, the smallest normal half.
const MIN_NORMAL: u32 = 0x3880_0000;

/// [`Lower::narrow16_even`] on the CPU: the half of the f32 with bits `x`.
#[cfg(test)]
pub(in crate::emit) fn model(x: u32) -> u32 {
    let sign = (x >> 16) & 0x8000;
    let a = x & 0x7FFF_FFFF;
    let top = a >> 13;
    let normal = (a.wrapping_add(BIAS).wrapping_add(top & 1) >> 13).min(0x7C00);
    let den = (f32::from_bits(a) + f32::from_bits(HALF))
        .to_bits()
        .wrapping_sub(HALF);
    let r = if a < MIN_NORMAL { den } else { normal };
    let r = if a > 0x7F80_0000 {
        (top | 0x7E00) & 0x7FFF
    } else {
        r
    };
    r | sign
}

#[cfg(test)]
mod tests {
    use super::model;

    /// Edges by value: nearest even at the ties, the largest finite half
    /// and the overflow to infinity, the smallest denormal and below.
    #[test]
    fn edges_round_to_nearest_even() {
        let h = |f: f32| model(f.to_bits());
        assert_eq!(h(1.0), 0x3C00);
        assert_eq!(h(-2.0), 0xC000);
        assert_eq!(h(65504.0), 0x7BFF);
        assert_eq!(h(65519.996), 0x7BFF);
        assert_eq!(h(65520.0), 0x7C00);
        assert_eq!(h(f32::INFINITY), 0x7C00);
        assert_eq!(h(f32::NEG_INFINITY), 0xFC00);
        assert_eq!(model(0x7FC0_0001), 0x7E00);
        assert_eq!(model(0xFFA0_2000), 0xFF01);
        // 1 + 2^-11 is a tie between 1 and 1 + 2^-10: to the even 1.
        assert_eq!(h(1.0 + 2f32.powi(-11)), 0x3C00);
        assert_eq!(h(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02);
        assert_eq!(h(2f32.powi(-24)), 0x0001);
        assert_eq!(h(2f32.powi(-25)), 0x0000);
        assert_eq!(h(1.5 * 2f32.powi(-25)), 0x0001);
        assert_eq!(h(1.5 * 2f32.powi(-24)), 0x0002);
        assert_eq!(h(-2f32.powi(-15)), 0x8200);
        assert_eq!(model(0x0000_0001), 0x0000);
        assert_eq!(model(0x8000_0001), 0x8000);
        // Just below 2^-14 rounds up to the smallest normal.
        assert_eq!(h(2f32.powi(-14) - 2f32.powi(-30)), 0x0400);
    }

    /// Reference bitwise f32 -> f16 round-to-nearest-even model (the long
    /// shift-and-mask form `Lower::narrow16` previously emitted).
    fn reference_rne(x: u32) -> u32 {
        let sign = (x >> 16) & 0x8000;
        let a = x & 0x7FFF_FFFF;
        let rebased = a.wrapping_sub(0x3800_0000);
        let lsb = (rebased >> 13) & 1;
        let up = rebased.wrapping_add(0xFFF).wrapping_add(lsb);
        let mut normal = (up >> 13).min(0x7C00);
        if a == 0x7F80_0000 {
            normal = 0x7C00;
        }
        let e = a >> 23;
        let s = 126u32.wrapping_sub(e).min(31);
        let mant = if e == 0 {
            0
        } else {
            (a & 0x7F_FFFF) | 0x80_0000
        };
        let q = mant >> s;
        let s1 = s.wrapping_sub(1);
        let half = (mant >> (s1 & 31)) & 1;
        let below = (1u32 << (s1 & 31)).wrapping_sub(1);
        let rest = u32::from((mant & below) != 0);
        let den = q.wrapping_add(half & (rest | (q & 1)));
        let r = if a < 0x3880_0000 { den } else { normal };
        let r = if a > 0x7F80_0000 {
            ((a >> 13) & 0x3FF) | 0x7E00
        } else {
            r
        };
        r | sign
    }

    /// `model` matches the bitwise RNE reference across all 1,024 subnormal
    /// midpoints (±1 f32 ULP, both signs), normal midpoints in every f16
    /// exponent, overflow/denormal/NaN edges, and pseudorandom f32 patterns.
    #[test]
    fn narrow16_even_matches_reference_rne_on_edges_midpoints_and_samples() {
        let check = |x: u32| {
            assert_eq!(
                model(x),
                reference_rne(x),
                "mismatch at f32 bits 0x{x:08x} ({:?})",
                f32::from_bits(x)
            );
        };
        // All 1,024 f16 subnormal midpoints (k + 0.5) * 2^-24 at ±1 f32 ULP,
        // both signs.
        for k in 0u32..1024 {
            let mid = ((k as f32) + 0.5) * 2f32.powi(-24);
            let bits = mid.to_bits();
            for sign in [0u32, 0x8000_0000] {
                for delta in [-1i32, 0, 1] {
                    check(bits.wrapping_add_signed(delta) | sign);
                }
            }
        }
        // Normal f16 midpoints in every f16 exponent (-14..=15) at ±1 f32 ULP.
        for exp in 1u32..=30 {
            let f32_exp = (exp + 112) << 23;
            for mant in [0u32, 1, 2, 0x1FF, 0x200, 0x3FE, 0x3FF] {
                let mid = f32_exp | (mant << 13) | 0x1000;
                for sign in [0u32, 0x8000_0000] {
                    for delta in [-1i32, 0, 1] {
                        check(mid.wrapping_add_signed(delta) | sign);
                    }
                }
            }
        }
        // Special values: zeros, f32 denormals, overflow threshold, inf, NaNs.
        for &mag in &[
            0x0000_0000u32,
            0x0000_0001,
            0x0040_0000,
            0x007F_FFFF,
            0x0080_0000,
            0x3300_0000, // 2^-25
            0x3380_0000, // 2^-24
            0x387F_FFFF,
            0x3880_0000, // 2^-14
            0x477F_EFFF,
            0x477F_F000, // 65520.0 -> inf
            0x477F_FFFF,
            0x4780_0000, // 65536.0
            0x7F7F_FFFF, // f32::MAX
            0x7F80_0000, // inf
            0x7F80_0001, // sNaN low payload
            0x7F80_2000, // sNaN top payload bit 0
            0x7FA0_2000, // sNaN with payload
            0x7FC0_0000, // canonical qNaN
            0x7FC0_0001, // qNaN low payload
            0x7FFF_FFFF, // qNaN max payload
        ] {
            check(mag);
            check(mag | 0x8000_0000);
        }
        // Deterministic xorshift32 sweep across the full 32-bit space.
        let mut state = 0x9E37_79B9u32;
        for _ in 0..100_000 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            check(state);
        }
    }
}
