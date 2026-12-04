//! `v_fma_f16` and `v_fmac_f16` as one native `half` multiply-add
//! ([`super::super::f16_fma`], `MANGROVE_SHADER_F16_FMA=1`, off by default).
//! Ported from BareMetalVI's `Lower::fma16_native` (#708, #759, by `5ame-24`,
//! GPL-3.0).

use super::*;

impl Lower<'_> {
    /// `v_fma_f16` and `v_fmac_f16` as one native `half` multiply-add: each
    /// source's 16 bits as a `half` (`abs` clears and `neg` flips the sign
    /// bit, as the console's modifiers do, so NaNs keep their bits), one
    /// `dx.op.tertiary.f16` FMad, `dx.op.unary.f16` Saturate for `clamp`, and
    /// the result's bits written to the destination's half. Rounded once, as
    /// the console's fused multiply-add is, where the host fuses the FMad
    /// (Metal does: `semantics_tests::native_half_multiply_adds_round_once`);
    /// the f32 path computes the same bits in about fifty operations
    /// ([`Self::fma_f16`]). The module then declares native 16-bit types
    /// (`bitcode::Uses::native16`). An output modifier is refused, as on the
    /// f32 path.
    // Guess (BareMetalVI #708): the console's MODE could flush f16
    // denormals; this keeps them in and out, as RDNA2's default mode does and
    // as the f32 path already does.
    pub(super) fn fma16_native(
        &mut self,
        inst: &Inst,
        name: &str,
        guard: Option<V>,
    ) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        if v.omod != 0 {
            return Err("an output modifier on a 16-bit operation");
        }
        let c = self.cur;
        let (i16t, f16t) = (self.s.m.int(16), self.s.m.half());
        let mut halves = [None; 3];
        for (k, half) in halves.iter_mut().enumerate() {
            let bits = if k == 2 && name == "v_fmac_f16" {
                self.fmac16_accumulator(inst)?
            } else {
                let mut x = self.half_src(inst, k)?;
                if v.abs >> k & 1 != 0 {
                    let magnitude = self.s.m.i32(0x7FFF);
                    x = self.s.m.bin(c, Bin::And, x, magnitude);
                }
                if v.neg >> k & 1 != 0 {
                    let sign = self.s.m.i32(0x8000);
                    x = self.s.m.bin(c, Bin::Xor, x, sign);
                }
                x
            };
            let bits = self.s.m.cast(c, Cast::Trunc, bits, i16t);
            *half = Some(self.s.m.cast(c, Cast::Bitcast, bits, f16t));
        }
        let [Some(a), Some(b), Some(acc)] = halves else {
            unreachable!()
        };
        let mut r = self
            .s
            .op(c, "tertiary.f16", Attr::ReadNone, f16t, 46, &[a, b, acc]);
        if v.clamp {
            r = self.s.op(c, "unary.f16", Attr::ReadNone, f16t, 7, &[r]);
        }
        let bits = self.s.m.cast(c, Cast::Bitcast, r, i16t);
        let i32t = self.s.t.i32;
        let bits = self.s.m.cast(c, Cast::ZExt, bits, i32t);
        self.write_half(inst, bits, guard)
    }

    /// The accumulator of `v_fmac_f16` in the low 16 bits (the rest 0): the
    /// destination's half that is written (op_sel bit 3 picks the high one).
    pub(super) fn fmac16_accumulator(&mut self, inst: &Inst) -> Result<V, Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg, .. }) = v.dst else {
            return Err("an accumulator");
        };
        let c = self.cur;
        let x = self.i32_of(inst.read(Reg::V(reg)).ok_or("an accumulator")?)?;
        let x = if v.opsel >> 3 & 1 != 0 {
            let k16 = self.s.m.i32(16);
            self.s.m.bin(c, Bin::LShr, x, k16)
        } else {
            x
        };
        let m = self.s.m.i32(0xFFFF);
        Ok(self.s.m.bin(c, Bin::And, x, m))
    }
}
