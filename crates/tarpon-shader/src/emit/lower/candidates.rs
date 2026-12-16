//! The candidate loop's pseudo-instructions (`crate::rtcand`): begin, next, node, commit.

use super::{Lower, Val, Why};
use crate::emit::bitcode::{Attr, Bin, Cast, V, pred};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg};
use crate::rtcand::{
    BEGIN, CAND_DEN, CAND_INST, CAND_LEAF, CAND_T, CAND_U, CAND_V, COMMIT, HANDLE, NEXT, NODE,
    NODE_BASE, NODE_KEY,
};

const NONE: u32 = 0xFFFF_FFFF;

impl Lower<'_> {
    pub(super) fn candidate_op(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let name = inst.name();
        if name.starts_with(BEGIN) {
            self.cand_begin(inst, b, i)
        } else if name.starts_with(NEXT) {
            self.cand_next(inst, b, i)
        } else if name.starts_with(NODE) {
            self.cand_node(inst, b, i)
        } else if name.starts_with(COMMIT) {
            self.cand_commit(inst, b, i)
        } else {
            Err("a candidate-loop operation that is not emitted yet")
        }
    }

    fn cand_read(&mut self, inst: &Inst, reg: Reg) -> Result<V, Why> {
        let v = inst.read(reg).ok_or("a candidate-loop operand")?;
        self.i32_of(v)
    }

    /// The address registers of the site this pseudo-instruction stands for (dwords in order).
    fn site_regs(inst: &Inst) -> Vec<u8> {
        let Fields::Image { addr, .. } = &inst.fields else {
            return Vec::new();
        };
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        regs
    }

    /// The top-level structure's view handle and whether the walk's base address (`key`) names a bound structure
    /// (`crate::rtslots`): a key that is not found traces slot 0 with an extent of 0 (no hit), see `cand_begin`.
    fn cand_tlas(&mut self, key: Option<V>) -> (V, Option<V>) {
        let c = self.cur;
        match key {
            None => {
                let slot = self.s.m.i32(crate::emit::TLAS_VIEW);
                (self.s.heap_handle(c, slot, false, false, (16, 0)), None)
            }
            Some(base) => {
                let (index, found) = self.tlas_resolve(base);
                let c = self.cur;
                let top = self.s.m.i32(crate::emit::TLAS_VIEW);
                let slot = self.s.m.bin(c, Bin::Sub, top, index);
                (
                    self.s.heap_handle(c, slot, false, false, (16, 0)),
                    Some(found),
                )
            }
        }
    }

    fn cand_begin(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let regs = Self::site_regs(inst);
        let first = regs
            .len()
            .checked_sub(10)
            .ok_or("a ray without its operands")?;
        let mut f = [self.s.m.f32(0); 10];
        for (k, x) in f.iter_mut().enumerate() {
            let v = regs.get(first + k).and_then(|&r| inst.read(Reg::V(r)));
            let v = match v {
                Some(v) => v,
                None if k >= 7 => continue,
                None => return Err("a ray operand of the candidate loop"),
            };
            let w = self.i32_of(v)?;
            *x = self.as_float(w);
        }
        let (extent, o, d) = (f[0], [f[1], f[2], f[3]], [f[4], f[5], f[6]]);
        let key = inst
            .reads
            .iter()
            .find(|(reg, _)| matches!(reg, Reg::V(n) if !regs.contains(n)))
            .map(|r| r.1);
        let key = match key {
            Some(v) => Some(self.i32_of(v)?),
            None => None,
        };
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let i32t = self.s.t.i32;
        // Every triangle is a candidate: the title's own leaf code decides opacity. The alpha-exact form
        // (`TARPON_RT_ALPHA`) says so with `FORCE_NON_OPAQUE` (0x2) whatever the Metal structure holds for its
        // geometry and instances; the default form keeps the flag word it always had (0x40).
        let flags = self.s.m.i32(if inst.name() == crate::rtcand::BEGIN_ALPHA {
            0x2
        } else {
            0x40
        });
        let zero = self.s.m.i32(0);
        let query = self.s.op(
            c,
            "allocateRayQuery",
            Attr::NoUnwind,
            i32t,
            178,
            &[flags, zero],
        );
        let at = self.begin_guarded(guard);
        let _c = self.cur;
        let (tlas, found) = self.cand_tlas(key);
        // A base that no bound structure has: nothing to hit (an extent of 0).
        let extent = match found {
            Some(found) => {
                let c = self.cur;
                let none = self.s.m.f32(0);
                self.s.m.select(c, found, extent, none)
            }
            None => extent,
        };
        let c = self.cur;
        let (no_flags, mask) = (self.s.m.i32(0), self.s.m.i32(0xFF));
        let tmin = self.s.m.f32(0);
        let void = self.s.t.void;
        self.s.op(
            c,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            179,
            &[
                query, tlas, no_flags, mask, o[0], o[1], o[2], tmin, d[0], d[1], d[2], extent,
            ],
        );
        self.end_guarded(at, &[]);
        self.write(inst, HANDLE, query, None);
        let none = self.s.m.i32(NONE);
        self.write(inst, CAND_T, none, None);
        // Registers only the loop defines: zero for a round that never runs.
        for w in inst.writes.iter().skip(2) {
            let z = self.s.m.i32(0);
            self.write(inst, w.0, z, None);
        }
        Ok(())
    }

    /// `TARPON_RT_READ_COUNT`: marks the counter word of the directory `d` (when `ok`) and of the top-level `slot`
    /// read. A word is loaded first and written (an or of 1) only while 0, so a structure read all frame costs one
    /// load a candidate, not an atomic.
    fn count_read(&mut self, slot: V, d: V, ok: V) {
        let heap = self.s.m.i32(crate::emit::LEAF_TABLE_VIEW);
        let c = self.cur;
        let uav = self.s.heap_handle(c, heap, false, false, (11 | 0x1000, 0));
        let c = self.cur;
        let (mul, sixteen, zero, one, two) = (
            self.s.m.i32(0x9E37_79B1),
            self.s.m.i32(16),
            self.s.m.i32(0),
            self.s.m.i32(1),
            self.s.m.i32(2),
        );
        let h = self.s.m.bin(c, Bin::Mul, d, mul);
        let idx = self.s.m.bin(c, Bin::LShr, h, sixteen);
        let base = self.s.m.i32(crate::rtslots::COUNT_BASE);
        let sbase = self.s.m.i32(crate::rtslots::COUNT_SLOTS_BASE);
        let word_d = self.s.m.bin(c, Bin::Add, base, idx);
        let word_s = self.s.m.bin(c, Bin::Add, sbase, slot);
        for word in [word_d, word_s] {
            let c = self.cur;
            let have = self.leaf_word(uav, word);
            let c2 = self.cur;
            let _ = c;
            let unread = self.s.m.cmp(c2, pred::EQ, have, zero);
            let go = self.s.m.bin(c2, Bin::And, unread, ok);
            let at = self.begin_guarded(Some(go));
            let c3 = self.cur;
            let byte = self.s.m.bin(c3, Bin::Shl, word, two);
            let undef = self.s.m.undef(self.s.t.i32);
            // `atomicBinOp` 2 = or.
            self.atomic_bin_op(c3, &[uav, two, byte, undef, undef, one]);
            self.end_guarded(at, &[]);
        }
    }

    /// A raw 32-bit word of the leaf table.
    pub(super) fn leaf_word(&mut self, table: V, word: V) -> V {
        let c = self.cur;
        let two = self.s.m.i32(2);
        let off = self.s.m.bin(c, Bin::Shl, word, two);
        let (u, mask, align) = (
            self.s.m.undef(self.s.t.i32),
            self.s.m.i8(1),
            self.s.m.i32(4),
        );
        let r = self.raw_buffer_load(c, &[table, off, u, mask, align]);
        let x = self.s.m.extract(c, r, 0);
        self.as_int(x)
    }

    fn cand_next(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let q = self.cand_read(inst, HANDLE)?;
        let key = match inst.read(NODE_KEY) {
            Some(v) => Some(self.i32_of(v)?),
            None => None,
        };
        let guard = self.guard(b, i)?;
        self.cross_lane(false)?;
        let at = self.begin_guarded(guard);
        let c = self.cur;
        let i1 = self.s.m.int(1);
        let has = self
            .s
            .op(c, "rayQuery_Proceed", Attr::NoUnwind, i1, 180, &[q]);
        let inner = self.begin_guarded(Some(has));
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let scalar_i32 = |l: &mut Self, code: u32| {
            l.s.op(
                l.cur,
                "rayQuery_StateScalar.i32",
                Attr::ReadOnly,
                i32t,
                code,
                &[q],
            )
        };
        let instance = scalar_i32(self, 201);
        let geometry = scalar_i32(self, 203);
        let primitive = scalar_i32(self, 204);
        let t = self.s.op(
            c,
            "rayQuery_StateScalar.f32",
            Attr::ReadOnly,
            f32t,
            199,
            &[q],
        );
        let front = self
            .s
            .op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[q]);
        let (comp0, comp1) = (self.s.m.i8(0), self.s.m.i8(1));
        let u = self.s.op(
            c,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32t,
            193,
            &[q, comp0],
        );
        let v = self.s.op(
            c,
            "rayQuery_StateVector.f32",
            Attr::ReadOnly,
            f32t,
            193,
            &[q, comp1],
        );
        // The instance pointer: the top level's instance nodes sit from byte 64, 128 bytes each (`rtrefl::instance_pointer`).
        let c = self.cur;
        let four = self.s.m.i32(4);
        let shifted = self.s.m.bin(c, Bin::Shl, instance, four);
        let fourteen = self.s.m.i32(14);
        let inst_ptr = self.s.m.bin(c, Bin::Add, shifted, fourteen);
        // The leaf pointer from the leaf table.
        let slot = self.s.m.i32(crate::emit::LEAF_TABLE_VIEW);
        let table = self.s.heap_handle(c, slot, false, false, (11, 0));
        // Word index of the instance: the top level's slot (a near and a far structure do not clash) times the
        // instance capacity, plus the instance index (the host's `INSTANCE_CAP`).
        let slot_index = match key {
            Some(base) => self.tlas_resolve(base).0,
            None => self.s.m.i32(0),
        };
        let c = self.cur;
        let cap_bits = self.s.m.i32(crate::rtslots::INSTANCE_CAP.trailing_zeros());
        let based = self.s.m.bin(c, Bin::Shl, slot_index, cap_bits);
        let word = self.s.m.bin(c, Bin::Add, based, instance);
        let d = self.leaf_word(table, word);
        let at_geometry = self.s.m.bin(self.cur, Bin::Add, d, geometry);
        let first = self.leaf_word(table, at_geometry);
        let at_leaf = self.s.m.bin(self.cur, Bin::Add, first, primitive);
        let leaf = self.leaf_word(table, at_leaf);
        let c = self.cur;
        // A leaf the table does not hold (an instance, geometry or primitive the host never filled: those words read
        // 0, or past the table's end 0) is not a leaf: the title's code would read whatever bytes sit at a made-up
        // pointer. Valid leaf pointers are type 0 or 1 past the 64-byte header (>= 8) and below 2^30.
        // The host allocates every directory and leaf-entry run from `rtslots::DIR_BASE` up, so a smaller word is
        // an unfilled one; an instance index past `INSTANCE_CAP` would read another slot's words.
        let base = self.s.m.i32(crate::rtslots::DIR_BASE);
        let cap = self.s.m.i32(crate::rtslots::INSTANCE_CAP);
        let (d_ok, first_ok, inst_ok) = (
            self.s.m.cmp(c, pred::IUGE, d, base),
            self.s.m.cmp(c, pred::IUGE, first, base),
            self.s.m.cmp(c, pred::IULT, instance, cap),
        );
        let d_ok = self.s.m.bin(c, Bin::And, d_ok, inst_ok);
        if crate::emit::shader_opt::opt(crate::emit::shader_opt::RT_COUNT) {
            self.count_read(slot_index, d, d_ok);
        }
        let c = self.cur;
        let eight = self.s.m.i32(8);
        let span = self.s.m.i32(0x3FFF_FFF8);
        let rel = self.s.m.bin(c, Bin::Sub, leaf, eight);
        let in_range = self.s.m.cmp(c, pred::IULT, rel, span);
        let table_ok = self.s.m.bin(c, Bin::And, d_ok, first_ok);
        let leaf_ok = self.s.m.bin(c, Bin::And, table_ok, in_range);
        let no_leaf = self.s.m.i32(NONE);
        let leaf = self.s.m.select(c, leaf_ok, leaf, no_leaf);
        // Diagnostic (`TARPON_RT_CAND_NOLEAF=1`): no candidate has a leaf, a pure miss for the walk.
        crate::emit::features::note(crate::emit::features::Features::OPT);
        let leaf = if crate::emit::shader_opt::opt(crate::emit::shader_opt::CAND_NOLEAF) {
            no_leaf
        } else {
            leaf
        };
        let (plus, minus) = (self.s.m.i32(0x3F80_0000), self.s.m.i32(0xBF80_0000));
        let den = self.s.m.select(c, front, plus, minus);
        let (t_bits, u_bits, v_bits) = (self.as_int(t), self.as_int(u), self.as_int(v));
        let none = self.s.m.i32(NONE);
        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(0x3F80_0000);
        let r = self.end_guarded(
            inner,
            &[
                (inst_ptr, none),
                (leaf, none),
                (t_bits, none),
                (u_bits, zero),
                (v_bits, zero),
                (den, one),
            ],
        );
        let no = self.s.m.bool(false);
        let r1 = self.end_guarded(
            at,
            &[
                (r[0], none),
                (r[1], none),
                (r[2], none),
                (r[3], zero),
                (r[4], zero),
                (r[5], one),
                (has, no),
            ],
        );
        let c = self.cur;
        let any = self
            .s
            .op(c, "waveAnyTrue", Attr::NoUnwind, i1, 113, &[r1[6]]);
        for (reg, x) in [CAND_INST, CAND_LEAF, CAND_T, CAND_U, CAND_V, CAND_DEN]
            .into_iter()
            .zip(r1.iter().copied())
        {
            self.write(inst, reg, x, None);
        }
        if let Some(new) = inst.write(Reg::Scc) {
            self.set(Some(new), Val::Bit(any));
        }
        Ok(())
    }

    fn cand_node(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let regs = Self::site_regs(inst);
        let dynamic = inst.name().ends_with("dyn");
        let c = self.cur;
        // The node pointer relative to its structure, and whether the walk is at the top level.
        #[allow(unused_assignments)]
        let mut leaf_address: Option<V> = None;
        let (n, top) = if dynamic {
            if regs.len() != 12 {
                return Err("a dynamic candidate node of the 32-bit form");
            }
            let lo = {
                let v = inst
                    .read(Reg::V(regs[0]))
                    .ok_or("a candidate node without its address")?;
                self.i32_of(v)?
            };
            let base = self.cand_read(inst, NODE_BASE)?;
            let key = self.cand_read(inst, NODE_KEY)?;
            // The walk's address: `(base << 5) + pointer`, in 8-byte units.
            let five = self.s.m.i32(5);
            let shifted = self.s.m.bin(c, Bin::Shl, base, five);
            let n = self.s.m.bin(c, Bin::Sub, lo, shifted);
            let top = self.s.m.cmp(c, pred::EQ, base, key);
            // The node's byte address: the walk's address is in 8-byte units, its low three bits the type.
            let hi = {
                let v = inst
                    .read(Reg::V(regs[1]))
                    .ok_or("a candidate node without its address")?;
                self.i32_of(v)?
            };
            let i64t = self.s.m.int(64);
            let (lo64, hi64) = (
                self.s.m.cast(c, Cast::ZExt, lo, i64t),
                self.s.m.cast(c, Cast::ZExt, hi, i64t),
            );
            let k32 = self.s.m.int_const(i64t, 32);
            let hi64 = self.s.m.bin(c, Bin::Shl, hi64, k32);
            let units = self.s.m.bin(c, Bin::Or, hi64, lo64);
            let k3 = self.s.m.int_const(i64t, 3);
            let not7 = self.s.m.int_const(i64t, !7);
            let aligned = self.s.m.bin(c, Bin::And, units, not7);
            leaf_address = Some(self.s.m.bin(c, Bin::Shl, aligned, k3));
            (n, top)
        } else {
            if regs.len() != 11 {
                return Err("a candidate node of the 64-bit form");
            }
            let v = inst
                .read(Reg::V(regs[0]))
                .ok_or("a candidate node without its pointer")?;
            let n = self.i32_of(v)?;
            let top = self.s.m.bool(inst.name().ends_with("top"));
            // The structure's base from the site's descriptor (`va >> 8`: dword 0 and the low byte of dword 1).
            let Fields::Image {
                rsrc: Operand::Scalar { code, .. },
                ..
            } = &inst.fields
            else {
                return Err("a candidate node without its descriptor");
            };
            let (d0, d1) = (
                inst.read(Reg::S(*code)).ok_or("a descriptor dword")?,
                inst.read(Reg::S(*code + 1)).ok_or("a descriptor dword")?,
            );
            let (d0, d1) = (self.i32_of(d0)?, self.i32_of(d1)?);
            let i64t = self.s.m.int(64);
            let ff = self.s.m.i32(0xFF);
            let d1 = self.s.m.bin(c, Bin::And, d1, ff);
            let (lo64, hi64) = (
                self.s.m.cast(c, Cast::ZExt, d0, i64t),
                self.s.m.cast(c, Cast::ZExt, d1, i64t),
            );
            let k32 = self.s.m.int_const(i64t, 32);
            let hi64 = self.s.m.bin(c, Bin::Shl, hi64, k32);
            let base = self.s.m.bin(c, Bin::Or, hi64, lo64);
            let k8 = self.s.m.int_const(i64t, 8);
            let base = self.s.m.bin(c, Bin::Shl, base, k8);
            let not7 = self.s.m.i32(!7);
            let aligned = self.s.m.bin(c, Bin::And, n, not7);
            let ptr64 = self.s.m.cast(c, Cast::ZExt, aligned, i64t);
            let k3 = self.s.m.int_const(i64t, 3);
            let bytes = self.s.m.bin(c, Bin::Shl, ptr64, k3);
            leaf_address = Some(self.s.m.bin(c, Bin::Add, base, bytes));
            (n, top)
        };
        let inst_ptr = self.cand_read(inst, CAND_INST)?;
        let leaf = self.cand_read(inst, CAND_LEAF)?;
        let (t, u, v, den) = (
            self.cand_read(inst, CAND_T)?,
            self.cand_read(inst, CAND_U)?,
            self.cand_read(inst, CAND_V)?,
            self.cand_read(inst, CAND_DEN)?,
        );
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let none = self.s.m.i32(NONE);
        let seven = self.s.m.i32(7);
        let ty = self.s.m.bin(c, Bin::And, n, seven);
        let one_i = self.s.m.i32(1);
        let half = self.s.m.bin(c, Bin::LShr, ty, one_i);
        let two = self.s.m.i32(2);
        let is_box = self.s.m.cmp(c, pred::EQ, half, two);
        let four = self.s.m.i32(4);
        let is_tri = self.s.m.cmp(c, pred::IULT, ty, four);
        let valid = self.s.m.cmp(c, pred::NE, leaf, none);
        let child = self.s.m.select(c, top, inst_ptr, leaf);
        let first = self.s.m.select(c, valid, child, none);
        // A triangle result: only for the candidate's own leaf, in the bottom level.
        let is_leaf = self.s.m.cmp(c, pred::EQ, n, leaf);
        let hit = self.s.m.bin(c, Bin::And, is_leaf, valid);
        let (tf, uf, vf, df) = (
            self.as_float(t),
            self.as_float(u),
            self.as_float(v),
            self.as_float(den),
        );
        let mul = |l: &mut Self, x: V| {
            let r = l.s.m.bin(l.cur, Bin::Mul, x, df);
            l.as_int(r)
        };
        // Metal reports the weights (w1, w2) of the original triangle's vertices 1 and 2; the title's leaf code reads the
        // weights of the 2nd and 3rd vertex of the tested triple, through the leaf's id nibble (`I | J << 2`).
        let want = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, hit, g),
            None => hit,
        };
        let at = self.begin_guarded(Some(want));
        let id_word = {
            let a = leaf_address.ok_or("a candidate node without its address")?;
            let (words, _) = self.raw_load(a, 60, 1);
            words[0]
        };
        let c2 = self.cur;
        let eight = self.s.m.i32(8);
        let seven_i = self.s.m.i32(7);
        let t_type = self.s.m.bin(c2, Bin::And, n, seven_i);
        let shift = self.s.m.bin(c2, Bin::Mul, t_type, eight);
        let shifted_id = self.s.m.bin(c2, Bin::LShr, id_word, shift);
        let fifteen = self.s.m.i32(0xF);
        let nibble = self.s.m.bin(c2, Bin::And, shifted_id, fifteen);
        let three = self.s.m.i32(3);
        let (ci, two_i) = (self.s.m.bin(c2, Bin::And, nibble, three), self.s.m.i32(2));
        let jj = self.s.m.bin(c2, Bin::LShr, nibble, two_i);
        let cj = self.s.m.bin(c2, Bin::And, jj, three);
        let one_f_ = self.s.m.f32(0x3F80_0000);
        let w3 = {
            let a = self.s.m.bin(c2, Bin::Sub, one_f_, uf);
            self.s.m.bin(c2, Bin::Sub, a, vf)
        };
        let mut x = [uf; 3];
        for (m, slot) in x.iter_mut().enumerate() {
            let mk = self.s.m.i32(m as u32);
            let is_i = self.s.m.cmp(c2, pred::EQ, ci, mk);
            let is_j = self.s.m.cmp(c2, pred::EQ, cj, mk);
            let other = self.s.m.select(c2, is_j, vf, w3);
            *slot = self.s.m.select(c2, is_i, uf, other);
        }
        let (u_t, v_t) = (self.as_int(x[1]), self.as_int(x[2]));
        let zero_i = self.s.m.i32(0);
        let r = self.end_guarded(at, &[(u_t, zero_i), (v_t, zero_i)]);
        let c = self.cur;
        let (u_f, v_f) = (self.as_float(r[0]), self.as_float(r[1]));
        let mul2 = |l: &mut Self, x: V| {
            let r = l.s.m.bin(l.cur, Bin::Mul, x, df);
            l.as_int(r)
        };
        let _ = c;
        let (t_num, u_num, v_num) = (mul(self, tf), mul2(self, u_f), mul2(self, v_f));
        let _ = (uf, vf);
        let (inf, one_f, zero) = (
            self.s.m.i32(0x7F80_0000),
            self.s.m.i32(0x3F80_0000),
            self.s.m.i32(0),
        );
        let tri = [
            self.s.m.select(c, hit, t_num, inf),
            self.s.m.select(c, hit, den, one_f),
            self.s.m.select(c, hit, u_num, zero),
            self.s.m.select(c, hit, v_num, zero),
        ];
        let boxed = [first, none, none, none];
        let mut out = Vec::new();
        for k in 0..4 {
            let other = self.s.m.select(c, is_tri, tri[k], none);
            out.push(self.s.m.select(c, is_box, boxed[k], other));
        }
        for (k, w) in inst.writes.iter().enumerate().take(4) {
            self.write(inst, w.0, out[k], guard);
        }
        Ok(())
    }

    fn cand_commit(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let q = self.cand_read(inst, HANDLE)?;
        let prev = self.cand_read(inst, CAND_T)?;
        let extent_reg = inst
            .reads
            .iter()
            .map(|r| r.0)
            .find(|r| *r != HANDLE && *r != CAND_T)
            .ok_or("a commit without the extent")?;
        let extent = self.cand_read(inst, extent_reg)?;
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let none = self.s.m.i32(NONE);
        let same = self.s.m.cmp(c, pred::EQ, extent, prev);
        let real = self.s.m.cmp(c, pred::NE, prev, none);
        let accepted = self.s.m.bin(c, Bin::And, same, real);
        let cond = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, accepted, g),
            None => accepted,
        };
        let at = self.begin_guarded(Some(cond));
        let c = self.cur;
        let void = self.s.t.void;
        self.s.op(
            c,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            void,
            182,
            &[q],
        );
        self.end_guarded(at, &[]);
        Ok(())
    }
}
