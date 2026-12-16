//! The image instruction's lowering body (split out of `lower.rs`, which
//! the repository's file-size limit caps; no behaviour change).

use super::*;

impl Lower<'_> {
    pub(super) fn image_op(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            dmask,
            dim,
            unorm,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *tfe || *lwe {
            return Err("an image access with tfe or lwe");
        }
        let name = inst.name();
        if crate::rtcand::is_candidate_op(name) {
            return self.candidate_op(inst, b, i);
        }
        if crate::rtlower::is_query(name) {
            return self.bvh_query(inst, b, i);
        }
        if name.starts_with("image_bvh") {
            return self.bvh(inst, b, i);
        }
        // A load or sample with no channel enabled returns the first.
        let dmask = if *dmask == 0 { &1 } else { dmask };
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let (kind, coords) = match dim {
            0 => (1, 1),
            1 => (2, 2),
            2 => (4, 3),
            // Sampled (face coordinates and face, see `cube_direction`) or
            // sized only; `TextureCubeArray` (kind 9) when the program uses
            // the cube slice.
            3 if name.starts_with("image_sample")
                || name.starts_with("image_gather")
                || name == "image_get_resinfo" =>
            {
                (
                    if self.cube_arrays.contains(&site) {
                        9
                    } else {
                        5
                    },
                    3,
                )
            }
            4 => (6, 2),
            5 => (7, 3),
            _ => return Err("an image dimension (cube loads or MSAA)"),
        };
        // Address VGPRs in order.
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        // With a16, two 16-bit components per VGPR, low half first, after
        // the offset, bias and compare value, which keep a VGPR each (an f16
        // bias in its low half).
        let extra = name
            .strip_prefix("image_sample")
            .or_else(|| name.strip_prefix("image_gather4"))
            .map_or(0, |rest| {
                rest.split('_')
                    .filter(|t| matches!(*t, "o" | "b" | "c"))
                    .count()
            });
        let addr_val = |l: &mut Self, k: usize| -> Result<V, Why> {
            let packed = *a16 && k >= extra;
            let r = *regs
                .get(if packed { extra + (k - extra) / 2 } else { k })
                .ok_or("an image address")?;
            let v = inst.read(Reg::V(r)).ok_or("an image address")?;
            let x = l.i32_of(v)?;
            if !packed {
                return Ok(x);
            }
            let c = l.cur;
            let half = (k - extra) as u32 % 2;
            let (sh, mask) = (l.s.m.i32(16 * half), l.s.m.i32(0xFFFF));
            let x = l.s.m.bin(c, Bin::LShr, x, sh);
            Ok(l.s.m.bin(c, Bin::And, x, mask))
        };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked image")?;
        let store = name.starts_with("image_store");
        let uav = store
            || self
                .used_kind(src)
                .is_some_and(|u| u.kind == ResourceType::Uav);
        let props = (kind | if uav { 0x1000 } else { 0 }, 0x409);
        if let Some(op) = name.strip_prefix("image_atomic_") {
            // DXIL's atomic operations on a 32-bit integer texture UAV; the
            // old value returns with glc. Sub is the add of the negation.
            let code = match op {
                "add" | "sub" => 0,
                "and" => 1,
                "or" => 2,
                "xor" => 3,
                "smin" => 4,
                "smax" => 5,
                "umin" => 6,
                "umax" => 7,
                "swap" => 8,
                "cmpswap" => u32::MAX,
                _ => return Err(name),
            };
            let Fields::Image { cache, .. } = &inst.fields else {
                unreachable!()
            };
            // 16-bit coordinates (a16) are read as `addr_val` reads them.
            if *d16 {
                return Err("a 16-bit image atomic");
            }
            // dmask: the data dwords (cmpswap: twice the value's); two per
            // value is a 64-bit atomic (an R32G32_UINT view, low dword in R).
            let values = if code == u32::MAX { 2 } else { 1 };
            let wide = match dmask.count_ones() / values {
                1 => false,
                2 => true,
                _ => return Err("an image atomic of more than two dwords"),
            };
            if wide {
                // A 64-bit image atomic: the atomic-lock switches change it.
                features::note(Features::ATOMICS);
            }
            let n = if wide { 2 } else { 1 };
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image atomic data");
            };
            let vals = self.vgprs(inst, data, values as u8 * n)?;
            let i64t = self.s.m.int(64);
            // Value k of the data: one dword, or two as an i64.
            let value_at = |l: &mut Self, k: usize| -> V {
                if !wide {
                    return vals[k];
                }
                let lo = l.s.m.cast(c, Cast::ZExt, vals[2 * k], i64t);
                let hi = l.s.m.cast(c, Cast::ZExt, vals[2 * k + 1], i64t);
                let k32 = l.s.m.int_const(i64t, 32);
                let hi = l.s.m.bin(c, Bin::Shl, hi, k32);
                l.s.m.bin(c, Bin::Or, lo, hi)
            };
            let mut value = value_at(self, 0);
            if op == "sub" {
                let z = if wide {
                    self.s.m.int_const(i64t, 0)
                } else {
                    self.s.m.i32(0)
                };
                value = self.s.m.bin(c, Bin::Sub, z, value);
            }
            let mut old = Vec::new();
            for k in 0..n {
                old.push(match inst.read(Reg::V(reg + k)) {
                    Some(v) if cache.glc => self.i32_of(v)?,
                    _ => self.s.m.i32(0),
                });
            }
            let minmax = matches!(op, "umax" | "umin" | "smax" | "smin");
            if wide
                && self.x.atomic_locks
                && self.x.racy_minmax
                && minmax
                && !cache.glc
                && !self.s.pixel
            {
                // [`Parts::racy_minmax`]: read, compare, write only if it
                // moves the texel, no lock and no fence.
                self.s.flags |= flags::TYPED_UAV_LOADS | flags::INT64;
                let h = self.handle(site, src, false, (kind | 0x1000 | 0x4000, 0x205))?;
                let at = self.begin_guarded(guard);
                let b = self.cur;
                let mut args = vec![h, iu];
                args.extend(&cs);
                args.extend([iu, iu, iu]);
                let r = self.s.op(
                    b,
                    "textureLoad.i32",
                    Attr::ReadOnly,
                    self.s.t.res_ret_i32,
                    66,
                    &args,
                );
                let lo = self.s.m.extract(b, r, 0);
                let hi = self.s.m.extract(b, r, 1);
                let l64 = self.s.m.cast(b, Cast::ZExt, lo, i64t);
                let h64 = self.s.m.cast(b, Cast::ZExt, hi, i64t);
                let k32 = self.s.m.int_const(i64t, 32);
                let h64 = self.s.m.bin(b, Bin::Shl, h64, k32);
                let now = self.s.m.bin(b, Bin::Or, l64, h64);
                let p = match op {
                    "umax" => pred::IUGT,
                    "umin" => pred::IULT,
                    "smax" => pred::SGT,
                    _ => pred::SLT,
                };
                let moves = self.s.m.cmp(b, p, value, now);
                let store = self.s.m.new_block();
                let after = self.s.m.new_block();
                self.s.m.terminate(b, Term::CondBr(moves, store, after));
                let nlo = self.s.m.cast(store, Cast::Trunc, value, self.s.t.i32);
                let nhi = self.s.m.bin(store, Bin::LShr, value, k32);
                let nhi = self.s.m.cast(store, Cast::Trunc, nhi, self.s.t.i32);
                let mut args = vec![h];
                args.extend(&cs);
                // DXIL stores all four channels; an R32G32 view keeps two.
                args.extend([nlo, nhi, nlo, nhi, self.s.m.i8(0xF)]);
                self.s.op(
                    store,
                    "textureStore.i32",
                    Attr::NoUnwind,
                    self.s.t.void,
                    67,
                    &args,
                );
                self.s.m.terminate(store, Term::Br(after));
                self.cur = after;
                let r = self.end_guarded(at, &[(lo, old[0]), (hi, old[1])]);
                let _ = r;
                return Ok(());
            }
            if wide && self.x.atomic_locks {
                let compare = (code == u32::MAX).then(|| value_at(self, 1));
                let h = self.handle(site, src, false, (kind | 0x1000 | 0x4000, 0x205))?;
                // The umax reduction (#240), before anything locks and
                // before the guarded region: the ballot of the guard is
                // taken where the guard is live — inside, a ballot of the
                // branch's own condition is not exact under D3DMetal. A
                // glc-set umax reads its old value, so it cannot reduce.
                let (value, not_rep) = if self.x.atomic_umax
                    && self.x.atomic_lock_rounds
                    && op == "umax"
                    && !cache.glc
                {
                    let bit = guard.unwrap_or_else(|| self.s.m.bool(true));
                    let four = self
                        .s
                        .m
                        .named_struct("dx.types.fouri32", vec![self.s.t.i32; 4]);
                    let present =
                        self.s
                            .op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
                    let present = self.s.m.extract(c, present, 0);
                    let me = self.s.op(
                        c,
                        "waveGetLaneIndex",
                        Attr::ReadNone,
                        self.s.t.i32,
                        111,
                        &[],
                    );
                    self.reduce_umax(present, &cs, coords, me, vals[0], vals[1])
                } else {
                    (value, self.s.m.bool(false))
                };
                let at = self.begin_guarded(guard);
                let (lo, hi) = self.locked_atomic64(h, &cs, coords, op, value, compare, not_rep);
                let r = self.end_guarded(at, &[(lo, old[0]), (hi, old[1])]);
                if cache.glc {
                    for (k, x) in (0..).zip(r) {
                        self.write(inst, Reg::V(reg + k), x, None);
                    }
                }
                return Ok(());
            }
            if wide {
                // SM 6.6's 64-bit atomics on typed resources in the heap: the
                // host device must support both (D3D12 options 9 and 11).
                self.s.flags |= flags::INT64 | flags::ATOMIC64_TYPED | flags::ATOMIC64_HEAP;
            }
            let h = self.handle(site, src, false, (kind | 0x1000, 0x105))?;
            let at = self.begin_guarded(guard);
            let (ty, suffix) = if wide {
                (i64t, "i64")
            } else {
                (self.s.t.i32, "i32")
            };
            let mut args = vec![h];
            let r = if code == u32::MAX {
                // cmpswap: data is (new, compare).
                args.extend(cs);
                let (new, compare) = (value, value_at(self, 1));
                args.extend([compare, new]);
                self.s.op(
                    self.cur,
                    &format!("atomicCompareExchange.{suffix}"),
                    Attr::NoUnwind,
                    ty,
                    79,
                    &args,
                )
            } else {
                args.push(self.s.m.i32(code));
                args.extend(cs);
                args.push(value);
                self.s.op(
                    self.cur,
                    &format!("atomicBinOp.{suffix}"),
                    Attr::NoUnwind,
                    ty,
                    78,
                    &args,
                )
            };
            let r = if wide {
                let (lo, hi) = self.split64(r);
                vec![lo, hi]
            } else {
                vec![r]
            };
            let inside: Vec<_> = r.into_iter().zip(old).collect();
            let r = self.end_guarded(at, &inside);
            if cache.glc {
                for (k, x) in (0..).zip(r) {
                    self.write(inst, Reg::V(reg + k), x, None);
                }
            }
            return Ok(());
        }
        if store {
            if name == "image_store_mip" {
                // The level (the address after the coordinates) counts from
                // the descriptor's base level. shortcut: a host UAV views a
                // single level, taken to be that base level (the one the
                // title made the view for). Level 0 is the view's own;
                // another would need a view per level, which the title's
                // heap does not hold, so it stops the program, as does a
                // level known only when the program runs.
                let r = *regs
                    .get(if *a16 { coords / 2 } else { coords })
                    .ok_or("an image address")?;
                let v = inst.read(Reg::V(r)).ok_or("an image address")?;
                let x = self.i32_of(v)?;
                let level = self.s.m.int_value(x).map(|w| {
                    let w = w as u32;
                    if *a16 {
                        w >> (16 * (coords as u32 % 2)) & 0xFFFF
                    } else {
                        w
                    }
                });
                if level != Some(0) {
                    return Err("an image store to a mip level other than 0 or unknown");
                }
            } else if name != "image_store" {
                return Err(name);
            }
            // shortcut: stores are taken to be to a float format (the
            // console converts by the view's format).
            let iu = self.s.m.undef(self.s.t.i32);
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let Operand::Vector { reg, .. } = *data else {
                return Err("image store data");
            };
            // The data VGPRs hold the enabled channels only, in channel
            // order. The console writes the others as 0 (the ISA guides'
            // DMASK: "missing components get 0"; LLVM trims zero channels
            // from image stores on the same grounds), so the host's store
            // writes all four: DXIL's validator wants typed UAV stores to
            // write every channel (with a 0xF mask) anyway.
            // One word put together from bit fields and written to all four
            // channels is a packed texel for a 32-bit integer view (the TAA
            // resolve's R9G9B9E5 into R32_UINT): the console writes its bits.
            // Through the float store, words whose bits read as a NaN came out
            // 0 on NVIDIA (black splotches in the opening; ported from
            // trustno1-coder's NVIDIA fork 033c372cb).
            if *dmask == 0xF
                && !*d16
                && let Some(word) = self.packed_word(inst, reg)
            {
                let x = self.i32_of(word)?;
                let h = self.handle(site, src, false, (kind | 0x1000, 0x405))?;
                let at = self.begin_guarded(guard);
                let mut args = vec![h];
                args.extend(cs);
                args.extend([x; 4]);
                args.push(self.s.m.i8(0xF));
                let void = self.s.t.void;
                self.s.op(
                    self.cur,
                    "textureStore.i32",
                    Attr::NoUnwind,
                    void,
                    67,
                    &args,
                );
                self.end_guarded(at, &[]);
                return Ok(());
            }
            let zero = self.s.m.f32(0);
            let mut vals = vec![zero; 4];
            for (k, ch) in (0..4u8).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                let k = k as u8;
                // d16: two f16 channels per VGPR, low half first.
                let r = if *d16 { k / 2 } else { k };
                let v = inst.read(Reg::V(reg + r)).ok_or("image store data")?;
                vals[usize::from(ch)] = if *d16 {
                    let mut x = self.i32_of(v)?;
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(self.cur, Bin::LShr, x, k16);
                    }
                    self.f16_to_f32(self.cur, x)
                } else {
                    self.float_of(v)?
                };
            }
            let h = self.handle(site, src, false, props)?;
            let at = self.begin_guarded(guard);
            let mut args = vec![h];
            args.extend(cs);
            args.extend(vals);
            args.push(self.s.m.i8(0xF));
            let void = self.s.t.void;
            self.s.op(
                self.cur,
                "textureStore.f32",
                Attr::NoUnwind,
                void,
                67,
                &args,
            );
            self.end_guarded(at, &[]);
            return Ok(());
        }
        let (op, sample) = match name {
            "image_sample" | "image_sample_o" => (60, true),
            "image_sample_lz" | "image_sample_l" => (62, true),
            "image_sample_b" => (61, true),
            "image_sample_c_lz" => (65, true),
            "image_sample_d" | "image_sample_d_cl" => (63, true),
            "image_get_lod" if self.s.pixel => (81, true),
            // Implicit derivatives: pixel shaders only.
            "image_sample_c" if self.s.pixel => (64, true),
            "image_gather4" | "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_l"
            | "image_gather4_l_o" => (73, true),
            "image_load" | "image_load_mip" => (66, false),
            "image_get_resinfo" => (72, false),
            _ => return Err(name),
        };
        if op == 72 {
            // Width, height, depth or layers, levels (per dmask) of the level
            // in the first address: DXIL's dimensions; a channel DXIL leaves
            // out reads 1 (UAVs: one level).
            let h = self.handle(site, src, false, props)?;
            if uav {
                // A size query on a writable view: the level-0 switch asks
                // for level 0.
                features::note(Features::UAV_SIZE);
            }
            let mip = if uav && self.x.uav_size_level0 {
                self.s.m.i32(0)
            } else if uav {
                self.s.m.undef(self.s.t.i32)
            } else {
                addr_val(self, 0)?
            };
            let i32t = self.s.t.i32;
            let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
            let d = self
                .s
                .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, mip]);
            let one = self.s.m.i32(1);
            let present = match kind {
                1 => [true, false, false, true],
                2 | 5 | 6 => [true, true, false, true],
                _ => [true, true, true, true],
            };
            let Operand::Vector { reg, .. } = *data else {
                return Err("an image result");
            };
            for (k, ch) in (0..4u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                let mut x = if ch == 3 && uav || !present[ch as usize] {
                    one
                } else {
                    self.s.m.extract(c, d, ch)
                };
                if kind == 9 && ch == 2 {
                    // D3D reports cubes; the console's `resinfo` counts faces.
                    let six = self.s.m.i32(6);
                    x = self.s.m.bin(c, Bin::Mul, x, six);
                }
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        if uav && op != 66 {
            return Err("sampling a UAV");
        }
        let h = self.handle(site, src, false, props)?;
        let fu = self.s.m.undef(self.s.t.f32);
        let iu = self.s.m.undef(self.s.t.i32);
        let r = if sample {
            let ss = self
                .descriptors
                .get(&(site, true))
                .copied()
                .ok_or("an untracked sampler")?;
            if matches!(name, "image_gather4_l" | "image_gather4_l_o") {
                if *a16 || *d16 || *unorm || kind != 2 {
                    return Err(
                        "a gather at a level of 16-bit values, texel coordinates or not 2D",
                    );
                }
                let n = 3 + usize::from(name.ends_with("_o"));
                let a = (0..n)
                    .map(|k| addr_val(self, k))
                    .collect::<Result<Vec<_>, _>>()?;
                let lod = inst.read(Reg::V(regs[n - 1])).ok_or("an image address")?;
                return self.gather_at_level(inst, h, ss, &a, lod, guard);
            }
            // Comparison: the reference value is the first address after
            // the bias, and the sampler is a comparison sampler.
            let cmp = matches!(op, 64 | 65);
            if cmp && (*a16 || dmask.count_ones() != 1) {
                return Err("a comparison sample of 16-bit coordinates or several channels");
            }
            let sh = self.handle(site, ss, true, (14 | if cmp { 0x8000 } else { 0 }, 0))?;
            // Texel offsets (`_o`) come first: x in bits 0-5, y in 8-13,
            // signed (programmable offsets: gathers only).
            let offset_word = name.ends_with("_o");
            let first =
                usize::from(offset_word) + usize::from(name == "image_sample_b") + usize::from(cmp);
            // Coordinates the size divides (not the array slice); explicit
            // gradients (x then y) come before the coordinates.
            let spatial = coords - usize::from(kind == 6 || kind == 7);
            // (A cube's are two per direction, on the face.)
            let grads = match op {
                63 if matches!(kind, 5 | 9) => 4,
                63 => 2 * spatial,
                _ => 0,
            };
            let mut cs = vec![fu; 4];
            // With a16, sampling coordinates and LOD are f16.
            let to_float = |l: &mut Self, x: V| {
                if *a16 {
                    l.f16_to_f32(l.cur, x)
                } else {
                    l.as_float(x)
                }
            };
            // A level query takes no array slice (the code may pass anything
            // there, e.g. an unwritten register).
            let read = if op == 81 { spatial } else { coords };
            for (k, slot) in cs.iter_mut().enumerate().take(read) {
                let x = addr_val(self, first + grads + k)?;
                *slot = to_float(self, x);
            }
            if matches!(kind, 5 | 9) {
                if *unorm || op == 81 {
                    return Err("a cube sample with texel coordinates or a level query");
                }
                let (dir, slice) = self.cube_direction(cs[0], cs[1], cs[2], kind == 9);
                if let Some(slice) = slice {
                    cs[3] = slice;
                }
                cs[..3].copy_from_slice(&dir);
                if let Some(slice) = slice {
                    cs[3] = slice;
                }
            }
            if *unorm {
                // Texel coordinates: divided by the size of level 0.
                let i32t = self.s.t.i32;
                let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                let z = self.s.m.i32(0);
                let d = self
                    .s
                    .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                for (k, slot) in cs.iter_mut().enumerate().take(spatial) {
                    let n = self.s.m.extract(c, d, k as u32);
                    let n = self.s.m.cast(c, Cast::UiToFp, n, self.s.t.f32);
                    *slot = self.s.m.bin(c, Bin::SDiv, *slot, n);
                }
            }
            if op == 81 {
                // The clamped then the unclamped level of detail. An array's
                // slice is not part of the coordinates here: the host's
                // `calculateLOD` wants it undef (a 2D array's third
                // coordinate, a 1D array's second and third).
                let (x0, x1, x2) = match kind {
                    6 => (cs[0], fu, fu),
                    7 => (cs[0], cs[1], fu),
                    _ => (cs[0], cs[1], cs[2]),
                };
                let Operand::Vector { reg, .. } = *data else {
                    return Err("an image result");
                };
                let f32t = self.s.t.f32;
                for (k, ch) in (0..2u32).filter(|ch| dmask >> ch & 1 != 0).enumerate() {
                    let clamped = self.s.m.bool(ch == 0);
                    let lod = self.s.op(
                        c,
                        "calculateLOD.f32",
                        Attr::ReadOnly,
                        f32t,
                        81,
                        &[h, sh, x0, x1, x2, clamped],
                    );
                    let x = self.as_int(lod);
                    self.write(inst, Reg::V(reg + k as u8), x, guard);
                }
                return Ok(());
            }
            let offsets = if matches!(kind, 5 | 9) {
                0
            } else {
                (coords - usize::from(kind == 6 || kind == 7)).min(3)
            };
            let zero = self.s.m.i32(0);
            let mut os = vec![iu; 3];
            for o in os.iter_mut().take(offsets) {
                *o = zero;
            }
            let mut args = vec![h, sh];
            args.extend(&cs);
            match op {
                60 => {
                    if offset_word {
                        // DXIL takes immediate offsets in -8..=7; the
                        // console's are 6-bit and may be computed.
                        let w = addr_val(self, 0)?;
                        let w = self
                            .s
                            .m
                            .int_value(w)
                            .ok_or("a sample offset that is not constant")?
                            as u32;
                        for (k, o) in os.iter_mut().enumerate().take(offsets) {
                            let x = (w >> (8 * k) & 0x3F) as i32;
                            let x = if x >= 32 { x - 64 } else { x };
                            if !(-8..=7).contains(&x) {
                                return Err("a sample offset past -8..7");
                            }
                            *o = self.s.m.i32(x as u32);
                        }
                    }
                    args.extend(&os);
                    args.push(fu);
                    self.s
                        .op(c, "sample.f32", Attr::ReadOnly, self.s.t.res_ret, 60, &args)
                }
                61 => {
                    let bias = addr_val(self, 0)?;
                    let bias = to_float(self, bias);
                    if self.x.native.stage == HwStage::Cs {
                        // A biased sample in compute: `TARPON_BIAS_AS_GRADIENTS`
                        // runs it as a gradient sample.
                        features::note(Features::BIAS);
                    }
                    if self.x.bias_as_gradients && self.x.native.stage == HwStage::Cs {
                        // D3DMetal ignores SampleBias in compute shaders
                        // (found by nickorlabs, #30). Scale explicit quad
                        // gradients by 2^bias instead:
                        // log2(rho * 2^bias) = log2(rho) + bias.
                        let scale = self.unary(21, bias);
                        let mut gradients = vec![fu; 6];
                        for k in 0..spatial {
                            let dx = self.unary(83, cs[k]);
                            let dy = self.unary(84, cs[k]);
                            gradients[k] = self.s.m.bin(c, Bin::Mul, dx, scale);
                            gradients[3 + k] = self.s.m.bin(c, Bin::Mul, dy, scale);
                        }
                        args.extend(&os);
                        args.extend(gradients);
                        args.push(fu);
                        self.s.op(
                            c,
                            "sampleGrad.f32",
                            Attr::ReadOnly,
                            self.s.t.res_ret,
                            63,
                            &args,
                        )
                    } else {
                        args.extend(&os);
                        args.extend([bias, fu]);
                        self.s.op(
                            c,
                            "sampleBias.f32",
                            Attr::ReadOnly,
                            self.s.t.res_ret,
                            61,
                            &args,
                        )
                    }
                }
                63 if matches!(kind, 5 | 9) => {
                    // A cube's gradients are the face's: ds, dt per step in x,
                    // then in y, in face coordinates (a face spans 1). The level
                    // the hardware picks from them, isotropically: log2 of the
                    // longer gradient in texels of a face, then the clamp.
                    // shortcut: sampled at that level, so a sampler's
                    // anisotropy is lost and its LOD bias comes after the
                    // clamp (the console adds it before); D3D12 cube sampling
                    // takes 3D gradients only. Upgrade if cube lookups blur or
                    // a biased sampler meets a binding clamp.
                    let mut g = [fu; 4];
                    for (k, x) in g.iter_mut().enumerate() {
                        let v = addr_val(self, first + k)?;
                        *x = to_float(self, v);
                    }
                    let i32t = self.s.t.i32;
                    let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
                    let z = self.s.m.i32(0);
                    let d = self
                        .s
                        .op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, z]);
                    let w = self.s.m.extract(c, d, 0);
                    let w = self.s.m.cast(c, Cast::UiToFp, w, self.s.t.f32);
                    let mut len2 = [fu; 2];
                    for (k, l) in len2.iter_mut().enumerate() {
                        let a = self.s.m.bin(c, Bin::Mul, g[2 * k], g[2 * k]);
                        let b = self.s.m.bin(c, Bin::Mul, g[2 * k + 1], g[2 * k + 1]);
                        *l = self.s.m.bin(c, Bin::Add, a, b);
                    }
                    // FMax, Log (base 2): 0.5 log2(max(|dx|², |dy|²) w²).
                    let m = self.binary(35, len2[0], len2[1]);
                    let w2 = self.s.m.bin(c, Bin::Mul, w, w);
                    let m = self.s.m.bin(c, Bin::Mul, m, w2);
                    let half = self.s.m.f32(0.5f32.to_bits());
                    let l = self.unary(23, m);
                    let mut lod = self.s.m.bin(c, Bin::Mul, l, half);
                    if name.ends_with("_cl") {
                        let x = addr_val(self, first + grads + coords)?;
                        let clamp = to_float(self, x);
                        lod = self.binary(35, lod, clamp);
                    }
                    args.extend(&os);
                    args.push(lod);
                    self.s.op(
                        c,
                        "sampleLevel.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        62,
                        &args,
                    )
                }
                63 => {
                    // With a16 each direction's gradients start a VGPR.
                    if *a16 && spatial % 2 == 1 {
                        return Err("16-bit gradients of a 1D or 3D image");
                    }
                    let mut g = vec![fu; 6];
                    for k in 0..spatial {
                        let x = addr_val(self, first + k)?;
                        g[k] = to_float(self, x);
                        let y = addr_val(self, first + spatial + k)?;
                        g[3 + k] = to_float(self, y);
                    }
                    args.extend(&os);
                    args.extend(g);
                    // `_cl`: the least level of detail, after the coordinates.
                    let clamp = if name.ends_with("_cl") {
                        let x = addr_val(self, first + grads + coords)?;
                        to_float(self, x)
                    } else {
                        fu
                    };
                    args.push(clamp);
                    self.s.op(
                        c,
                        "sampleGrad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        63,
                        &args,
                    )
                }
                64 | 65 => {
                    let reference = addr_val(self, first - 1)?;
                    let reference = self.as_float(reference);
                    args.extend(&os);
                    args.push(reference);
                    let name = if op == 64 {
                        args.push(fu);
                        "sampleCmp.f32"
                    } else {
                        "sampleCmpLevelZero.f32"
                    };
                    self.s
                        .op(c, name, Attr::ReadOnly, self.s.t.res_ret, op, &args)
                }
                62 => {
                    let lod = if name == "image_sample_l" {
                        let x = addr_val(self, coords)?;
                        to_float(self, x)
                    } else {
                        self.s.m.f32(0)
                    };
                    args.extend(&os);
                    args.push(lod);
                    self.s.op(
                        c,
                        "sampleLevel.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        62,
                        &args,
                    )
                }
                _ => {
                    if name == "image_gather4" {
                        return Err("a gather with implicit level");
                    }
                    if dmask.count_ones() != 1 {
                        return Err("a gather of several channels");
                    }
                    if offset_word && matches!(kind, 5 | 9) {
                        return Err("a cube gather with an offset");
                    }
                    if offset_word {
                        let w = addr_val(self, 0)?;
                        for (k, at) in [(0, 26), (1, 18)] {
                            // Bits at..at+5 sign-extended: shift up, then down.
                            let left = self.s.m.i32(at);
                            let t = self.s.m.bin(c, Bin::Shl, w, left);
                            let k26 = self.s.m.i32(26);
                            os[k] = self.s.m.bin(c, Bin::AShr, t, k26);
                        }
                    }
                    args.extend(&os[..2]);
                    args.push(self.s.m.i32(dmask.trailing_zeros()));
                    self.s.op(
                        c,
                        "textureGather.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        73,
                        &args,
                    )
                }
            }
        } else {
            let mut cs = vec![iu; 3];
            for (k, slot) in cs.iter_mut().enumerate().take(coords) {
                *slot = addr_val(self, k)?;
            }
            let mip = if name == "image_load_mip" {
                addr_val(self, coords)?
            } else if uav {
                // Our declarations have four channels.
                self.s.flags |= flags::TYPED_UAV_LOADS;
                iu
            } else {
                self.s.m.i32(0)
            };
            let mut args = vec![h, mip];
            args.extend(&cs);
            args.extend([iu, iu, iu]);
            self.s.op(
                c,
                "textureLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                66,
                &args,
            )
        };
        let Operand::Vector { reg, .. } = *data else {
            return Err("an image result");
        };
        let channels: Vec<u32> = if op == 73 {
            vec![0, 1, 2, 3]
        } else {
            (0..4).filter(|ch| dmask >> ch & 1 != 0).collect()
        };
        let mut xs = Vec::new();
        for ch in channels {
            let x = self.s.m.extract(c, r, ch);
            xs.push(if *d16 {
                // shortcut: d16 results are taken as floats (rounded to
                // nearest even); integer formats would keep 16 bits.
                self.f32_to_f16(c, x)
            } else {
                self.as_int(x)
            });
        }
        if *d16 {
            // Two channels per VGPR, low half first (an odd last high half 0).
            let k16 = self.s.m.i32(16);
            xs = xs
                .chunks(2)
                .map(|p| match *p {
                    [lo, hi] => {
                        let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                        self.s.m.bin(c, Bin::Or, lo, hi)
                    }
                    _ => p[0],
                })
                .collect();
        }
        for (k, x) in xs.into_iter().enumerate() {
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }
}
