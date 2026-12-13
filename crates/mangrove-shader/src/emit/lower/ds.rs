//! LDS (thread-group shared memory) and the cross-lane DS instructions,
//! a child module so it shares the emitter's state.

use super::*;

impl<'a> Lower<'a> {
    /// LDS (thread-group shared memory), `ds_swizzle` and `ds_bpermute`.
    pub(super) fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *gds {
            return Err("GDS");
        }
        let name = inst.name();
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        if name == "ds_nop" {
            return Ok(());
        }
        if name == "ds_swizzle_b32" {
            // Bit 15 set: each lane of a quad picks a lane of it; else lanes
            // of each group of 32 combine their index with and/or/xor masks.
            let quad = offset & 0x8000 != 0
                || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4;
            // Mesh: host quads are threads 4n..4n+3 of a 1D group, as the
            // console's, so quad-local swizzles read through quad operations.
            let mesh_quad = self.s.mesh.is_some() && quad;
            if !mesh_quad {
                self.cross_lane(quad)?;
            }
            // The source sits in the address field.
            let x = self.vgprs(inst, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            let lane = self.lane_index();
            let k = |l: &mut Self, v: u32| l.s.m.i32(v);
            let src = if offset & 0x8000 != 0 {
                let (three, one) = (k(self, 3), k(self, 1));
                let sel = self.s.m.bin(c, Bin::And, lane, three);
                let sh = self.s.m.bin(c, Bin::Shl, sel, one);
                let pattern = k(self, offset & 0xFF);
                let pick = self.s.m.bin(c, Bin::LShr, pattern, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, three);
                let not3 = k(self, !3);
                let base = self.s.m.bin(c, Bin::And, lane, not3);
                self.s.m.bin(c, Bin::Or, base, pick)
            } else {
                let and = k(self, offset & 0x1F | !0x1F);
                let or = k(self, offset >> 5 & 0x1F);
                let xor = k(self, offset >> 10 & 0x1F);
                let t = self.s.m.bin(c, Bin::And, lane, and);
                let t = self.s.m.bin(c, Bin::Or, t, or);
                self.s.m.bin(c, Bin::Xor, t, xor)
            };
            let use_quad = mesh_quad || self.helpers_read(quad);
            let src_ok = self.src_lane_active(inst, src, guard, mesh_quad);
            let quad_pattern = (offset & 0x8000 != 0).then_some((offset & 0xFF) as u8);
            let mut r = if use_quad {
                match quad_pattern.and_then(|pattern| self.quad_perm(x, pattern)) {
                    Some(r) => r,
                    None => self.quad_pick(x, src),
                }
            } else {
                let safe_src = match src_ok {
                    Some(ok) => self.s.m.select(c, ok, src, lane),
                    None => src,
                };
                self.read_lane(x, safe_src)
            };
            if let Some(ok) = src_ok {
                let zero = k(self, 0);
                r = self.s.m.select(c, ok, r, zero);
            }
            let reg = dst_reg.ok_or("a swizzle result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name == "ds_permute_b32" {
            // Each active lane sends `data` to the lane its address plus the
            // offset names in dwords, within its 32-lane half (RDNA2 ISA
            // section 10.4.4: wave64 permutes lanes 0..31 and 32..63
            // independently); 0 where no active lane sends. When two send
            // to one lane, the higher lane wins. Ported from
            // trustno1-coder's NVIDIA fork 63e485876 (fuzeofficial).
            self.cross_lane(false)?;
            let addr_op = addr.as_ref().ok_or("a permute address")?;
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let me = self.lane_index();
            let k = |l: &mut Self, v: u32| l.s.m.i32(v);
            let z = k(self, 0);
            let rotation = self
                .permute_rotation_delta(b, inst, addr_op, offset)
                .and_then(|delta| {
                    // Use the mask's own ballot in native wave32 (exact even
                    // if a backend if-converts a structurised branch, just as
                    // `ds_bpermute_b32` does); in `halves` `permute_rotation_delta`
                    // already requires `self.step[b]`, so a local ballot of the
                    // guard is exact without crossing halves.
                    let lo = if !self.halves {
                        self.exec_ballot(inst).map(|(lo, _)| lo)?
                    } else {
                        let on = guard.unwrap_or_else(|| self.s.m.bool(true));
                        let i32t = self.s.t.i32;
                        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                        let ballot =
                            self.s
                                .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
                        self.s.m.extract(c, ballot, 0)
                    };
                    Some((delta, lo))
                });
            let r = if let Some((delta, lo)) = rotation {
                // Proven bijection `to = (src + delta) & 31` on a full 32-lane
                // half: gather directly from the unique sender
                // `src = (me - delta) & 31` with a single `waveReadLaneAt`.
                let src = if delta == 0 {
                    me
                } else {
                    let shift = k(self, (32 - delta) & 31);
                    let k31 = k(self, 31);
                    let s = self.s.m.bin(c, Bin::Add, me, shift);
                    self.s.m.bin(c, Bin::And, s, k31)
                };
                let one = k(self, 1);
                let bit = self.s.m.bin(c, Bin::LShr, lo, src);
                let bit = self.s.m.bin(c, Bin::And, bit, one);
                let running = self.s.m.cmp(c, pred::NE, bit, z);
                let safe_src = self.s.m.select(c, running, src, me);
                let v = self.read_lane(x, safe_src);
                self.s.m.select(c, running, v, z)
            } else {
                let a = self.vgprs(inst, addr_op, 1)?[0];
                let (o, two, k31) = (k(self, offset), k(self, 2), k(self, 31));
                let at = self.s.m.bin(c, Bin::Add, a, o);
                let to = self.s.m.bin(c, Bin::LShr, at, two);
                let mut to = self.s.m.bin(c, Bin::And, to, k31);
                // In halves the host wave is the half, and its lane index is
                // already within it.
                let host_wave64 = self.x.native.wave64 && !self.halves;
                if host_wave64 {
                    let hi = k(self, !31);
                    let base = self.s.m.bin(c, Bin::And, me, hi);
                    to = self.s.m.bin(c, Bin::Or, base, to);
                }
                let on = guard.unwrap_or_else(|| self.s.m.bool(true));
                let i32t = self.s.t.i32;
                let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                let ballot = self
                    .s
                    .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
                let (lo, hi) = (
                    self.s.m.extract(c, ballot, 0),
                    self.s.m.extract(c, ballot, 1),
                );
                let off = self.s.m.bool(false);
                let mut r = z;
                let lanes = if host_wave64 { 64 } else { 32 };
                for src in 0..lanes {
                    let ks = k(self, src);
                    let word = if src < 32 { lo } else { hi };
                    let bit = k(self, 1u32 << (src & 31));
                    let m = self.s.m.bin(c, Bin::And, word, bit);
                    let running = self.s.m.cmp(c, pred::NE, m, z);
                    let t = self.read_lane(to, ks);
                    let v = self.read_lane(x, ks);
                    let eq = self.s.m.cmp(c, pred::EQ, t, me);
                    let hit = self.s.m.select(c, running, eq, off);
                    r = self.s.m.select(c, hit, v, r);
                }
                r
            };
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name == "ds_bpermute_b32" {
            // Each lane reads `data` of the lane its address plus the offset
            // names in dwords within its own 32-lane half (RDNA 2 ISA,
            // section 10.4.4: wave64 permutes lanes 0..31 and 32..63
            // independently); 0 from a lane EXEC leaves out.
            self.cross_lane(false)?;
            let a = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let k = |l: &mut Self, v: u32| l.s.m.i32(v);
            let (o, two, mask31) = (k(self, offset), k(self, 2), k(self, 31));
            let at = self.s.m.bin(c, Bin::Add, a, o);
            let lane = self.s.m.bin(c, Bin::LShr, at, two);
            let within_half = self.s.m.bin(c, Bin::And, lane, mask31);
            // In halves the host wave is the half, and its lane index is
            // already within it.
            let lane = if self.x.native.wave64 && !self.halves {
                let me = self.lane_index();
                let not31 = k(self, !31);
                let base = self.s.m.bin(c, Bin::And, me, not31);
                self.s.m.bin(c, Bin::Or, base, within_half)
            } else {
                within_half
            };
            let r = self.read_lane(x, lane);
            let exec = if self.console_lanes && !self.halves {
                self.exec_ballot(inst)
            } else {
                None
            };
            let (lo, hi) = match exec {
                Some(xy) => xy,
                None => {
                    let on = guard.unwrap_or_else(|| self.s.m.bool(true));
                    let i32t = self.s.t.i32;
                    let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
                    let ballot = self
                        .s
                        .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[on]);
                    (
                        self.s.m.extract(c, ballot, 0),
                        self.s.m.extract(c, ballot, 1),
                    )
                }
            };
            let running = self.lane_bit_of(c, lane, lo, hi);
            let z = k(self, 0);
            let r = self.s.m.select(c, running, r, z);
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if self.s.lds_dwords == 0 {
            return Err("LDS the program does not allocate");
        }
        let a = self.vgprs(inst, addr.as_ref().ok_or("an LDS address")?, 1)?[0];
        // shortcut: LDS addresses are taken as aligned to what they access.
        // The address is `addr + offset` in 32 bits (it wraps: LLVM folds a
        // base below 0 and an offset on GFX7 and later). Each dword comes
        // with whether it lies inside the program's LDS:
        // out-of-bounds console accesses read 0 and drop writes, and the
        // host index is clamped so it never leaves the group-shared array.
        let dword = |l: &mut Self, bytes: u32| -> (V, V) {
            let c = l.cur;
            let o = l.s.m.i32(bytes);
            let at = l.s.m.bin(c, Bin::Add, a, o);
            let two = l.s.m.i32(2);
            let index = l.s.m.bin(c, Bin::LShr, at, two);
            let n = l.s.m.i32(l.s.lds_dwords);
            let inside = l.s.m.cmp(c, pred::IULT, index, n);
            let zero = l.s.m.i32(0);
            let index = l.s.m.select(c, inside, index, zero);
            let lds = l.s.lds();
            (l.s.m.element(c, lds, index), inside)
        };
        // A lane accesses when its guard holds and the dword is inside.
        let on = |l: &mut Self, inside: V| -> V {
            match guard {
                Some(g) => l.s.m.bin(l.cur, Bin::And, g, inside),
                None => inside,
            }
        };
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            let scale = 4 * w * if n.contains("st64") { 64 } else { 1 };
            vec![
                (u32::from(*offset0) * scale, w),
                (u32::from(*offset1) * scale, w),
            ]
        };
        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                // A byte or half, extended (`_d16`: into the low half,
                // `_d16_hi`: the high half, the other half kept).
                let (bits, signed) = match rest.trim_end_matches("_hi").trim_end_matches("_d16") {
                    "_u8" => (8, false),
                    "_i8" => (8, true),
                    "_u16" => (16, false),
                    "_i16" => (16, true),
                    _ => return Err("an LDS read of bytes or halves"),
                };
                let reg = dst_reg.ok_or("an LDS read result")?;
                let (p, inside) = dword(self, offset);
                let x = self.s.m.load(c, p);
                let zero = self.s.m.i32(0);
                let x = self.s.m.select(c, inside, x, zero);
                let sh = self.lds_shift(a, offset);
                let x = self.s.m.bin(c, Bin::LShr, x, sh);
                let left = self.s.m.i32(32 - bits);
                let x = self.s.m.bin(c, Bin::Shl, x, left);
                let x = self
                    .s
                    .m
                    .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, left);
                let x = if rest.contains("_d16") {
                    let old = match inst.read(Reg::V(reg)) {
                        Some(o) => self.i32_of(o)?,
                        None => self.s.m.i32(0),
                    };
                    let hi = rest.ends_with("_hi");
                    let keep = self.s.m.i32(if hi { 0xFFFF } else { 0xFFFF_0000 });
                    let old = self.s.m.bin(c, Bin::And, old, keep);
                    let x = if hi {
                        let k16 = self.s.m.i32(16);
                        self.s.m.bin(c, Bin::Shl, x, k16)
                    } else {
                        let low = self.s.m.i32(0xFFFF);
                        self.s.m.bin(c, Bin::And, x, low)
                    };
                    self.s.m.bin(c, Bin::Or, old, x)
                } else {
                    x
                };
                self.write(inst, Reg::V(reg), x, guard);
                return Ok(());
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            let mut n = 0;
            for (off, w) in elements {
                for k in 0..w {
                    let (p, inside) = dword(self, off + 4 * k);
                    let x = self.s.m.load(self.cur, p);
                    let zero = self.s.m.i32(0);
                    let x = self.s.m.select(self.cur, inside, x, zero);
                    self.write(inst, Reg::V(reg + n), x, guard);
                    n += 1;
                }
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                // A byte or half (`_d16_hi`: the high half of the data) into
                // its dword through atomics, so lanes writing the other parts
                // of the dword keep theirs.
                // shortcut: lanes writing the same part in one instruction
                // leave the OR of theirs (the console keeps one).
                let bits = match rest.trim_end_matches("_d16_hi") {
                    "_b8" => 8,
                    "_b16" => 16,
                    _ => return Err("an LDS write of bytes or halves"),
                };
                let x = self.vgprs(inst, data.first().ok_or("an LDS write")?, 1)?[0];
                let x = if rest.ends_with("_d16_hi") {
                    let k16 = self.s.m.i32(16);
                    self.s.m.bin(c, Bin::LShr, x, k16)
                } else {
                    x
                };
                let mask = self.s.m.i32((1 << bits) - 1);
                let x = self.s.m.bin(c, Bin::And, x, mask);
                let sh = self.lds_shift(a, offset);
                let set = self.s.m.bin(c, Bin::Shl, x, sh);
                let part = self.s.m.bin(c, Bin::Shl, mask, sh);
                let ones = self.s.m.i32(u32::MAX);
                let keep = self.s.m.bin(c, Bin::Xor, part, ones);
                let (p, inside) = dword(self, offset);
                let g = on(self, inside);
                let at = self.begin_guarded(Some(g));
                use crate::emit::bitcode::Rmw;
                self.s.m.atomic(self.cur, Rmw::And, p, keep);
                self.s.m.atomic(self.cur, Rmw::Or, p, set);
                self.end_guarded(at, &[]);
                return Ok(());
            };
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            for (off, x) in stores {
                let (p, inside) = dword(self, off);
                let g = on(self, inside);
                let at = self.begin_guarded(Some(g));
                self.s.m.store(self.cur, p, x);
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        // Atomics: the old value returns with `_rtn`.
        let op = name
            .strip_prefix("ds_")
            .map(|n| n.replace("_rtn", ""))
            .ok_or("an LDS operation")?;
        use crate::emit::bitcode::Rmw;
        let rmw = match op.as_str() {
            "add_u32" => Some(Rmw::Add),
            // (a compare-exchange loop below: the card's compiler refuses an atomic
            // subtraction on LDS, and an addition of the negated data too)
            "sub_u32" => None,
            "and_b32" => Some(Rmw::And),
            "or_b32" => Some(Rmw::Or),
            "xor_b32" => Some(Rmw::Xor),
            "min_i32" => Some(Rmw::Min),
            "max_i32" => Some(Rmw::Max),
            "min_u32" => Some(Rmw::UMin),
            "max_u32" => Some(Rmw::UMax),
            "wrxchg_b32" => Some(Rmw::Xchg),
            "cmpst_b32" => None,
            _ => return Err("an LDS operation"),
        };
        let v0 = self.vgprs(inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
        let v1 = match data.get(1) {
            Some(d) => Some(self.vgprs(inst, d, 1)?[0]),
            None => None,
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| (r, v)));
        let outside = match old_reg {
            Some((_, v)) => self.i32_of(v).unwrap_or(self.s.m.i32(0)),
            None => self.s.m.i32(0),
        };
        let (p, inside) = dword(self, offset);
        // Lanes the guard leaves out keep the old register; lanes outside
        // the LDS read 0.
        let zero = self.s.m.i32(0);
        let outside = match guard {
            Some(g) => self.s.m.select(self.cur, g, zero, outside),
            None => zero,
        };
        let g = on(self, inside);
        let at = self.begin_guarded(Some(g));
        let r = match rmw {
            None if op == "sub_u32" => self.lds_sub(p, v0),
            Some(op) => self.s.m.atomic(self.cur, op, p, v0),
            // Compare with data0, store data1.
            None => self
                .s
                .m
                .cmpxchg(self.cur, p, v0, v1.ok_or("an LDS compare")?),
        };
        let r = self.end_guarded(at, &[(r, outside)])[0];
        if let Some(reg) = dst_reg {
            self.write(inst, Reg::V(reg), r, None);
        }
        Ok(())
    }

    /// If `ds_permute_b32` at `inst` is proven to send every active lane `l`
    /// in its 32-lane half to `(l + delta) & 31` for a compile-time constant
    /// `delta`, returns `Some(delta)`.
    ///
    /// Requires an effective 32-lane host wave, a 1D compute threadgroup whose
    /// size fills both host and console waves without a partial-group dispatch
    /// limit, and a phi-free, unmodified VALU chain proving
    /// `addr ≡ 4 * tid.x + base_bytes (mod 128)` whose producers' `EXEC` masks
    /// cover `inst`'s `EXEC`.
    fn permute_rotation_delta(
        &self,
        b: usize,
        inst: &Inst,
        addr_op: &Operand,
        offset: u32,
    ) -> Option<u32> {
        if self.s.wave_size != Some(32) || (self.x.native.wave64 && !self.halves) {
            return None;
        }
        if self.s.mesh.is_some() || !self.console_lanes || self.x.st.limited {
            return None;
        }
        if self.halves {
            if !self.step.get(b).copied().unwrap_or(false) {
                return None;
            }
        } else {
            // `exec_ballot` emits `waveActiveBallot` in the block defining
            // `EXEC`. Require that block to be convergent so backend
            // if-conversion cannot hoist the ballot across an enclosing
            // divergent branch (e.g. a `v_cmpx` guard nested inside a branch).
            let exec_lo = inst.read(Reg::S(EXEC))?;
            let exec_b = self.def_block.get(&exec_lo).copied().unwrap_or(0);
            if !barriers::in_step(self.x.p, self.x.st)
                .get(exec_b)
                .copied()
                .unwrap_or(false)
            {
                return None;
            }
        }
        let [gx, 1, 1] = self.s.threads? else {
            return None;
        };
        let console_wave = if self.x.native.wave64 { 64 } else { 32 };
        if gx == 0 || !gx.is_multiple_of(console_wave) {
            return None;
        }
        let Operand::Vector { reg, .. } = *addr_op else {
            return None;
        };
        let addr_val = inst.read(Reg::V(reg))?;
        let tid_x = self
            .x
            .io
            .inputs
            .iter()
            .find(|&&(_, kind)| kind == crate::io::Input::ThreadIdInGroup(0))?
            .0;
        let cons_exec = self.exec_pair(inst)?;
        let base_bytes = self.addr_is_four_times_tid_x(addr_val, tid_x, cons_exec, 4)?;
        Some((base_bytes.wrapping_add(offset) >> 2) & 31)
    }

    fn exec_pair(&self, inst: &Inst) -> Option<(Value, Option<Value>)> {
        let lo = inst.read(Reg::S(EXEC))?;
        let hi = if self.x.native.wave64 {
            Some(inst.read(Reg::S(EXEC + 1))?)
        } else {
            None
        };
        Some((lo, hi))
    }

    fn entry_exec_pair(&self) -> Option<(Value, Option<Value>)> {
        let lo = self.x.p.inputs.iter().find(|&&(r, _)| r == Reg::S(EXEC))?.1;
        let hi = if self.x.native.wave64 {
            Some(
                self.x
                    .p
                    .inputs
                    .iter()
                    .find(|&&(r, _)| r == Reg::S(EXEC + 1))?
                    .1,
            )
        } else {
            None
        };
        Some((lo, hi))
    }

    /// True when `prod` at `(prod_b, prod_i)` is guaranteed to have run in
    /// every lane active under `cons_exec`.
    fn exec_covers_consumer(
        &self,
        prod_b: usize,
        prod_i: usize,
        prod: &Inst,
        cons_exec: (Value, Option<Value>),
    ) -> bool {
        let Some(pe) = self.exec_pair(prod) else {
            return false;
        };
        if pe == cons_exec {
            return true;
        }
        if prod_b == 0 && self.x.p.blocks[0].preds.is_empty() && Some(pe) == self.entry_exec_pair()
        {
            return true;
        }
        let mut cur = cons_exec;
        for _ in 0..4 {
            let Some((sb, si, narrow)) = self.def_site(cur.0) else {
                return false;
            };
            if sb != prod_b || si <= prod_i {
                return false;
            }
            if let Some(hi) = cur.1 {
                let Some((hb, hi_idx, _)) = self.def_site(hi) else {
                    return false;
                };
                if (hb, hi_idx) != (sb, si) {
                    return false;
                }
            }
            let n = narrow.name();
            if !(matches!(n, "s_and_saveexec_b32" | "s_and_saveexec_b64")
                || n.starts_with("v_cmpx_"))
            {
                return false;
            }
            let Some(prev) = self.exec_pair(narrow) else {
                return false;
            };
            if prev == pe {
                return true;
            }
            cur = prev;
        }
        false
    }

    fn unmodified_valu(inst: &Inst) -> Option<&crate::gfx10::Valu> {
        let Fields::Valu(v) = &inst.fields else {
            return None;
        };
        (v.abs == 0 && v.neg == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none())
            .then_some(v)
    }

    fn valu_const(op: &Operand) -> Option<u32> {
        match *op {
            Operand::Const(c) => crate::resource::inline(c),
            Operand::Literal(x) => Some(x),
            _ => None,
        }
    }

    fn vgpr_read(inst: &Inst, op: &Operand) -> Option<Value> {
        let Operand::Vector { reg, .. } = *op else {
            return None;
        };
        inst.read(Reg::V(reg))
    }

    fn vgpr_and_const(inst: &Inst, s0: &Operand, s1: &Operand) -> Option<(Value, u32)> {
        if let Some(c) = Self::valu_const(s0) {
            Some((Self::vgpr_read(inst, s1)?, c))
        } else {
            let c = Self::valu_const(s1)?;
            Some((Self::vgpr_read(inst, s0)?, c))
        }
    }

    /// Proves `v ≡ (tid.x + k) mod 32` for a compile-time constant `k`.
    fn tid_x_plus_const(
        &self,
        v: Value,
        tid_x: Value,
        cons_exec: (Value, Option<Value>),
        depth: u8,
    ) -> Option<u32> {
        if v == tid_x {
            return Some(0);
        }
        if depth == 0 {
            return None;
        }
        let (pb, pi, prod) = self.def_site(v)?;
        if !self.exec_covers_consumer(pb, pi, prod, cons_exec) {
            return None;
        }
        let valu = Self::unmodified_valu(prod)?;
        match prod.name() {
            "v_mov_b32" => {
                let s0 = Self::vgpr_read(prod, valu.src.first()?)?;
                self.tid_x_plus_const(s0, tid_x, cons_exec, depth - 1)
            }
            "v_and_b32" => {
                let (src, mask) = Self::vgpr_and_const(prod, valu.src.first()?, valu.src.get(1)?)?;
                if mask & 31 != 31 {
                    return None;
                }
                self.tid_x_plus_const(src, tid_x, cons_exec, depth - 1)
            }
            "v_add_nc_u32" => {
                let (src, k) = Self::vgpr_and_const(prod, valu.src.first()?, valu.src.get(1)?)?;
                let k0 = self.tid_x_plus_const(src, tid_x, cons_exec, depth - 1)?;
                Some(k0.wrapping_add(k) & 31)
            }
            _ => None,
        }
    }

    /// Proves `v ≡ (4 * tid.x + base_bytes) mod 128` for a compile-time
    /// constant `base_bytes`.
    fn addr_is_four_times_tid_x(
        &self,
        v: Value,
        tid_x: Value,
        cons_exec: (Value, Option<Value>),
        depth: u8,
    ) -> Option<u32> {
        if depth == 0 {
            return None;
        }
        let (pb, pi, prod) = self.def_site(v)?;
        if !self.exec_covers_consumer(pb, pi, prod, cons_exec) {
            return None;
        }
        let valu = Self::unmodified_valu(prod)?;
        match prod.name() {
            "v_mov_b32" => {
                let s0 = Self::vgpr_read(prod, valu.src.first()?)?;
                self.addr_is_four_times_tid_x(s0, tid_x, cons_exec, depth - 1)
            }
            "v_lshlrev_b32" => {
                let sh = Self::valu_const(valu.src.first()?)?;
                if sh != 2 {
                    return None;
                }
                let src = Self::vgpr_read(prod, valu.src.get(1)?)?;
                let k = self.tid_x_plus_const(src, tid_x, cons_exec, depth - 1)?;
                Some(k << 2)
            }
            "v_lshl_add_u32" => {
                let src = Self::vgpr_read(prod, valu.src.first()?)?;
                let sh = Self::valu_const(valu.src.get(1)?)?;
                let add = Self::valu_const(valu.src.get(2)?)?;
                if sh != 2 {
                    return None;
                }
                let k = self.tid_x_plus_const(src, tid_x, cons_exec, depth - 1)?;
                Some((k << 2).wrapping_add(add))
            }
            "v_add_nc_u32" => {
                let (src, add) = Self::vgpr_and_const(prod, valu.src.first()?, valu.src.get(1)?)?;
                let base = self.addr_is_four_times_tid_x(src, tid_x, cons_exec, depth - 1)?;
                Some(base.wrapping_add(add))
            }
            _ => None,
        }
    }
}
