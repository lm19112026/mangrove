//! Signed overflow of scalar adds and subtracts, which `s_add_i32` and
//! `s_sub_i32` leave in SCC, moved out of `lower.rs` to keep it under the
//! size limit.

use super::*;

impl<'a> Lower<'a> {
    /// Whether `r`, the 32-bit sum (or with `sub` the difference) of `a`
    /// and `b` in block `c`, overflowed as signed numbers: for a sum, its
    /// sign differs from both inputs; for a difference, the operands differ
    /// in sign and the result's sign differs from `a`'s.
    pub(super) fn signed_overflow(&mut self, c: usize, a: V, b: V, r: V, sub: bool) -> V {
        let m = &mut self.s.m;
        let first = m.bin(c, Bin::Xor, if sub { b } else { r }, a);
        let second = m.bin(
            c,
            Bin::Xor,
            if sub { r } else { b },
            if sub { a } else { r },
        );
        let signs = m.bin(c, Bin::And, first, second);
        let zero = m.i32(0);
        m.cmp(c, pred::SLT, signs, zero)
    }
}
