//! Integer-op rewrites of the float emulation (`TARPON_SHADER_INTOPS`,
//! [`super::super::intops`]; INTOPS, 12 Dec 2026). Each exact rewrite gives
//! the bits the default lowering gives, on any input; the reasons are at
//! the rewrites. The diagnostics (bits 16 up) do not, and exist only to
//! measure what an emulation costs.

use super::super::floatrules::{self as fr, FLUSH, LEGACY, ORDER};
use super::super::intops::{
    self as io, DIAG_FTZ, DIAG_LEGACY, DIAG_ORDER, KNOWN_FLUSHED, LATE_FLUSH, NORM_NO_DIV,
};
use super::*;

impl Lower<'_> {
    /// `f` itself where flushing it on its bits ([`Lower::ftz`]) needs no
    /// code: with [`KNOWN_FLUSHED`], a value that cannot hold denormal bits
    /// (`Module::no_denormal`: the flush of such a value is the identity,
    /// it selects `f` wherever the exponent is not 0, and where it is 0 the
    /// value is a zero, whose sign bits are the value), and under the
    /// diagnostic [`DIAG_FTZ`] every value.
    pub(super) fn ftz_needless(&mut self, f: V) -> Option<V> {
        let (dropped, diag) = (fr::dropped(FLUSH), io::on(DIAG_FTZ));
        if dropped || diag {
            return Some(f);
        }
        (io::on(KNOWN_FLUSHED) && self.s.m.no_denormal(f)).then_some(f)
    }

    /// The legacy multiply ([`Lower::legacy_mul`]) of host product `m`
    /// under the diagnostic [`DIAG_LEGACY`] (the plain product: NOT exact);
    /// `None`: the default form. The exact other forms tried (a joint
    /// `umin` test, float compares and selects, `fmin` of the magnitudes)
    /// were 1.4-12 % slower on the GPU than the default's integer test
    /// (INTOPS note, section 3), so there is no exact rewrite here.
    pub(super) fn legacy_mul_intops(&mut self, m: V) -> Option<V> {
        self.legacy_needless().then_some(m)
    }

    /// Whether the legacy zero rule is dropped: `TARPON_SHADER_FLOATRULES`
    /// bit [`LEGACY`] or the diagnostic [`DIAG_LEGACY`] (both NOT exact).
    pub(super) fn legacy_needless(&mut self) -> bool {
        let (dropped, diag) = (fr::dropped(LEGACY), io::on(DIAG_LEGACY));
        dropped || diag
    }

    /// [`Lower::max_min`] with [`LATE_FLUSH`]: the result flushed once
    /// instead of both operands (the proof is at [`LATE_FLUSH`]); `None`
    /// where the switch is off or an operand is known flushed (then the
    /// default with [`KNOWN_FLUSHED`] is as short).
    pub(super) fn max_min_late(&mut self, max: bool, a: V, b: V) -> Option<V> {
        let rules = fr::dropped(FLUSH) | fr::dropped(ORDER);
        if !io::on(LATE_FLUSH) || io::on(DIAG_FTZ) || io::on(DIAG_ORDER) || rules {
            return None;
        }
        if io::on(KNOWN_FLUSHED) && (self.s.m.no_denormal(a) || self.s.m.no_denormal(b)) {
            return None;
        }
        let c = self.cur;
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        let r = self.ftz(r);
        let (ia, ib) = (self.as_int(a), self.as_int(b));
        let either = self.s.m.bin(c, Bin::Or, ia, ib);
        let exponent = self.s.m.i32(0x7F80_0000);
        let either = self.s.m.bin(c, Bin::And, either, exponent);
        let zero = self.s.m.i32(0);
        let zeros = self.s.m.cmp(c, pred::EQ, either, zero);
        // Of two zeros (or denormals), +0 unless both are negative (max),
        // -0 unless neither is (min).
        let op = if max { Bin::And } else { Bin::Or };
        let sign = self.s.m.bin(c, op, ia, ib);
        let sign_bit = self.s.m.i32(0x8000_0000);
        let sign = self.s.m.bin(c, Bin::And, sign, sign_bit);
        let signed = self.as_float(sign);
        Some(self.s.m.select(c, zeros, signed, r))
    }

    /// Whether the ordering of two zeros in [`Lower::max_min_flushed`] is
    /// dropped: `TARPON_SHADER_FLOATRULES` bit [`ORDER`] or the diagnostic
    /// [`DIAG_ORDER`] (both NOT exact).
    pub(super) fn order_needless(&mut self) -> bool {
        let (dropped, diag) = (fr::dropped(ORDER), io::on(DIAG_ORDER));
        dropped || diag
    }

    /// Whether [`NORM_NO_DIV`] is on (a normalized code's site).
    pub(super) fn norm_no_div(&mut self) -> bool {
        io::on(NORM_NO_DIV)
    }

    /// `floor(t / d)` for `t = a * r`, `d = 2^w - 1` known only at run
    /// time (`r = 2^32 mod d`: 1, 4 or 16 for the widths 2, 7, 8, 10, 15,
    /// 16; `rd` the f32 nearest to `1 / d`), where [`NORM_NO_DIV`] asks:
    /// `trunc(f32(t) * rd)`, else `None` (the integer division).
    ///
    /// Exact wherever the caller uses the quotient (`0 <= a < d`; a code at
    /// or past the top is replaced by 1.0, a format that is not normalized
    /// discards it): `t < 16 * 2^16` converts exactly; the product's
    /// relative error is below 2^-23, so its error below 16 * 2^-23 =
    /// 2^-19; `t / d` is a whole number only for `t = 0` (`d` is odd, `r` a
    /// power of two, `a < d`), else at least `1 / d >= 2^-16` from one, so
    /// the truncation is the floor. The tests check every code of every
    /// width against the integer division.
    pub(super) fn small_quotient(&mut self, t: V, rd: V) -> Option<V> {
        if !io::on(NORM_NO_DIV) {
            return None;
        }
        let c = self.cur;
        let f = self.s.m.cast(c, Cast::UiToFp, t, self.s.t.f32);
        let q = self.s.m.bin(c, Bin::Mul, f, rd);
        Some(self.s.m.cast(c, Cast::FpToUi, q, self.s.t.i32))
    }
}
