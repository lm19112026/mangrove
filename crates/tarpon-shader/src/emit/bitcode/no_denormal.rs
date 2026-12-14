//! Which float values provably carry no denormal bits (INTOPS,
//! `TARPON_SHADER_INTOPS`): the console reads f32 denormals as zeros of
//! their sign, and the lowering flushes an operand on its bits before the
//! operations that need it (`Lower::ftz`). The flush of a value without
//! denormal bits is the identity, so it can go.

use super::{Cast, Const, Module, Op, V};

/// How far [`Module::no_denormal`] follows operands.
const DEPTH: u8 = 8;

/// `dx.op.unary.f32` opcodes whose result is a whole number whatever the
/// operand (round to nearest even, floor, ceil, truncate): a whole number
/// is never a denormal.
const WHOLE: [i64; 4] = [26, 27, 28, 29];

/// `dx.op.binary.f32` maximum and minimum: the result is one of the
/// operands (or a NaN).
const MAX_MIN: [i64; 2] = [35, 36];

impl Module {
    /// Whether the f32 value `v` can never hold denormal bits (exponent 0
    /// with a mantissa): a float constant that is not a denormal, an
    /// integer converted to float (a whole number), a rounding to a whole
    /// number, a maximum or minimum or select of such values, a bitcast of
    /// an `i32` that is itself such a value's bits. Anything else (loads,
    /// arithmetic, whose result the host may leave denormal) is not known.
    pub(crate) fn no_denormal(&self, v: V) -> bool {
        self.no_denormal_at(v, DEPTH)
    }

    fn no_denormal_at(&self, v: V, depth: u8) -> bool {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(bits) => !is_denormal(bits),
                // An `i32` reached through a bitcast: the float's bits.
                Const::Int(x) => !is_denormal(x as u32),
                _ => false,
            },
            V::Inst(i) => {
                if depth == 0 {
                    return false;
                }
                let d = depth - 1;
                match &self.insts[i as usize].op {
                    Op::Cast(Cast::UiToFp | Cast::SiToFp, _) => true,
                    Op::Cast(Cast::Bitcast, x) => self.no_denormal_at(*x, d),
                    // A flush on the bits (`Lower::ftz`, the output modifier's):
                    // `x` only where its exponent is not 0, else `a`.
                    Op::Select(c, a, b) if self.exponent_zero_test(*c) == Some(*b) => {
                        self.sign_of(*a) == Some(*b) || self.no_denormal_at(*a, d)
                    }
                    // The ordering of two zeros (`Lower::max_min_flushed`): where
                    // both operands are zeros, the and/or of their bits is one.
                    Op::Select(c, a, b) if self.both_zero_pick(*c, *a) => {
                        self.no_denormal_at(*b, d)
                    }
                    Op::Select(_, a, b) => self.no_denormal_at(*a, d) && self.no_denormal_at(*b, d),
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        let code = args.first().and_then(|&c| self.int_value(c));
                        match (name, code) {
                            ("dx.op.unary.f32", Some(c)) if WHOLE.contains(&c) => true,
                            ("dx.op.binary.f32", Some(c)) if MAX_MIN.contains(&c) => {
                                args[1..].iter().all(|&a| self.no_denormal_at(a, d))
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }
}

impl Module {
    /// `x` if `c` is `(x & 0x7F80_0000) == 0` (the exponent-zero test of
    /// the bits `x`).
    fn exponent_zero_test(&self, c: V) -> Option<V> {
        let V::Inst(i) = c else { return None };
        let Op::Cmp(super::pred::EQ, e, zero) = self.insts[i as usize].op else {
            return None;
        };
        if self.int_value(zero) != Some(0) {
            return None;
        }
        let V::Inst(e) = e else { return None };
        match self.insts[e as usize].op {
            Op::Bin(super::Bin::And, x, m) if self.int_value(m) == Some(0x7F80_0000) => Some(x),
            _ => None,
        }
    }

    /// Whether `c` is `((x | y) & 0x7FFF_FFFF) == 0` (both bits zeros) and
    /// `s` the bits `x & y` or `x | y` (as a float): then `s` is a zero
    /// where `c` holds.
    fn both_zero_pick(&self, c: V, s: V) -> bool {
        let V::Inst(i) = c else { return false };
        let Op::Cmp(super::pred::EQ, e, zero) = self.insts[i as usize].op else {
            return false;
        };
        if self.int_value(zero) != Some(0) {
            return false;
        }
        let V::Inst(e) = e else { return false };
        let Op::Bin(super::Bin::And, either, m) = self.insts[e as usize].op else {
            return false;
        };
        if self.int_value(m) != Some(0x7FFF_FFFF) {
            return false;
        }
        let V::Inst(either) = either else {
            return false;
        };
        let Op::Bin(super::Bin::Or, x, y) = self.insts[either as usize].op else {
            return false;
        };
        let s = match s {
            V::Inst(j) => match self.insts[j as usize].op {
                Op::Cast(Cast::Bitcast, inner) => inner,
                _ => s,
            },
            _ => s,
        };
        let V::Inst(j) = s else { return false };
        matches!(self.insts[j as usize].op,
            Op::Bin(super::Bin::And | super::Bin::Or, p, q)
                if (p, q) == (x, y) || (p, q) == (y, x))
    }

    /// `x` if `s` is `x & 0x8000_0000` (the sign of the bits `x`: a zero).
    fn sign_of(&self, s: V) -> Option<V> {
        let V::Inst(i) = s else { return None };
        match self.insts[i as usize].op {
            Op::Bin(super::Bin::And, x, m)
                if self.int_value(m).map(|v| v as u32) == Some(0x8000_0000) =>
            {
                Some(x)
            }
            _ => None,
        }
    }
}

/// Whether the f32 bits are a denormal (exponent 0, mantissa not 0).
fn is_denormal(bits: u32) -> bool {
    bits & 0x7F80_0000 == 0 && bits & 0x007F_FFFF != 0
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Bin, pred};
    use super::*;

    /// A float the analysis knows nothing about: the bits of a sum.
    fn unknown(m: &mut Module, b: usize) -> V {
        let (x, y) = (m.i32(0x3F80_0000), m.i32(1));
        let s = m.bin(b, Bin::Add, x, y);
        let f = m.float();
        m.cast(b, Cast::Bitcast, s, f)
    }

    /// `Lower::ftz`'s flush of `f` on its bits.
    fn ftz(m: &mut Module, b: usize, f: V) -> V {
        let i = m.int(32);
        let x = m.cast(b, Cast::Bitcast, f, i);
        let (exp, sign, zero) = (m.i32(0x7F80_0000), m.i32(0x8000_0000), m.i32(0));
        let e = m.bin(b, Bin::And, x, exp);
        let den = m.cmp(b, pred::EQ, e, zero);
        let s = m.bin(b, Bin::And, x, sign);
        let r = m.select(b, den, s, x);
        let ft = m.float();
        m.cast(b, Cast::Bitcast, r, ft)
    }

    #[test]
    fn flushes_conversions_roundings_and_constants_are_known() {
        let mut m = Module::default();
        let b = m.new_block();
        let x = unknown(&mut m, b);
        assert!(!m.no_denormal(x));
        let flushed = ftz(&mut m, b, x);
        assert!(m.no_denormal(flushed));
        // The flush of a flush, and a select of known values.
        let twice = ftz(&mut m, b, flushed);
        assert!(m.no_denormal(twice));
        let (one, denormal) = (m.f32(1.0f32.to_bits()), m.f32(1));
        assert!(m.no_denormal(one) && !m.no_denormal(denormal));
        let minus_zero = m.f32(0x8000_0000);
        assert!(m.no_denormal(minus_zero));
        let c = m.cmp(b, pred::OLT, x, one);
        let pick = m.select(b, c, flushed, one);
        assert!(m.no_denormal(pick));
        let wrong = m.select(b, c, x, one);
        assert!(!m.no_denormal(wrong));
        let bad = m.select(b, c, denormal, flushed);
        assert!(!m.no_denormal(bad));
        // Integer conversions and roundings to whole numbers.
        let i = m.int(32);
        let n = m.cast(b, Cast::FpToSi, x, i);
        let ft = m.float();
        let back = m.cast(b, Cast::SiToFp, n, ft);
        assert!(m.no_denormal(back));
        let i32t = m.int(32);
        let unary_ty = m.func_ty(ft, vec![i32t, ft]);
        let unary = m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let floor_code = m.i32(27);
        let floor = m.call(b, unary, vec![floor_code, x]);
        assert!(m.no_denormal(floor));
        let sqrt_code = m.i32(24);
        let sqrt = m.call(b, unary, vec![sqrt_code, flushed]);
        assert!(!m.no_denormal(sqrt));
        // A maximum of known values is known; of an unknown one, not.
        let binary_ty = m.func_ty(ft, vec![i32t, ft, ft]);
        let binary = m.function("dx.op.binary.f32", binary_ty, Some(Attr::ReadNone), false);
        let max_code = m.i32(35);
        let max = m.call(b, binary, vec![max_code, flushed, back]);
        assert!(m.no_denormal(max));
        let max_unknown = m.call(b, binary, vec![max_code, flushed, x]);
        assert!(!m.no_denormal(max_unknown));
        // Arithmetic may leave a denormal on the host.
        let product = m.bin(b, Bin::Mul, flushed, back);
        assert!(!m.no_denormal(product));
    }

    /// The two zeros' ordering of a maximum (`Lower::max_min_flushed`) of
    /// flushed operands keeps the result flushed; of unknown ones, not.
    #[test]
    fn the_ordering_of_two_zeros_is_known() {
        let mut m = Module::default();
        let b = m.new_block();
        let (x, y) = (unknown(&mut m, b), unknown(&mut m, b));
        let order = |m: &mut Module, a: V, c: V| {
            let ft = m.float();
            let i32t = m.int(32);
            let binary_ty = m.func_ty(ft, vec![i32t, ft, ft]);
            let binary = m.function("dx.op.binary.f32", binary_ty, Some(Attr::ReadNone), false);
            let code = m.i32(35);
            let r = m.call(b, binary, vec![code, a, c]);
            let (ia, ic) = (
                m.cast(b, Cast::Bitcast, a, i32t),
                m.cast(b, Cast::Bitcast, c, i32t),
            );
            let either = m.bin(b, Bin::Or, ia, ic);
            let magnitude = m.i32(0x7FFF_FFFF);
            let either = m.bin(b, Bin::And, either, magnitude);
            let zero = m.i32(0);
            let zeros = m.cmp(b, pred::EQ, either, zero);
            let sign = m.bin(b, Bin::And, ia, ic);
            let signed = m.cast(b, Cast::Bitcast, sign, ft);
            m.select(b, zeros, signed, r)
        };
        let (fx, fy) = (ftz(&mut m, b, x), ftz(&mut m, b, y));
        let known = order(&mut m, fx, fy);
        assert!(m.no_denormal(known));
        let not_known = order(&mut m, x, y);
        assert!(!m.no_denormal(not_known));
    }
}
