//! `TARPON_SHADER_INTOPS` (INTOPS): a synthetic program of the float
//! operations whose operands the lowering flushes (maximum, minimum, the
//! legacy multiply), lowered with and without the rewrites and run by
//! the reference interpreter: the rewrites take instructions out and store
//! the same bits, zeros, denormals and their signs included.

use super::bitcode::eval::{Env, Group, GroupRun, run_group};
use super::floatrules::{self, with_floatrules};
use super::intops::{ALL_EXACT, KNOWN_FLUSHED, LATE_FLUSH, level_mask, with_intops};
use super::shc_tests::{PROLOGUE, S_ENDPGM, lowered_variant, native, store};

/// VOP1 `op vdst, src0` (`src0` 256 + n: `v<n>`).
const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | vdst << 17 | op << 9 | src0
}

/// VOP2 `op vdst, src0, v<vsrc1>`.
const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
    op << 25 | vdst << 17 | vsrc1 << 9 | src0
}

const V: u32 = 256;
const LITERAL: u32 = 255;
const V_CVT_F32_U32: u32 = 0x06;
const V_CVT_F32_I32: u32 = 0x05;
const V_MUL_LEGACY_F32: u32 = 0x07;
const V_MUL_F32: u32 = 0x08;
const V_MIN_F32: u32 = 0x0F;
const V_MAX_F32: u32 = 0x10;
const V_SUB_F32: u32 = 0x04;

/// Per thread `l`: floats from its id (some of them denormals and negative
/// zeros), then maxima, minima and legacy products over known and
/// unknown operands; v4 to v15 stored at `l * 64`.
fn flushes() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0086,                         // v_lshlrev_b32 v16, 6, v0
        vop1(V_CVT_F32_U32, 1, V),           // v1 = f32(l): known
        vop2(V_MUL_F32, 3, 240, 1),          // v3 = 0.5 * v1: unknown
        vop2(V_MAX_F32, 4, V + 3, 1),        // v4 = max(v3, v1)
        vop2(V_MAX_F32, 5, V + 4, 1),        // v5 = max(v4, v1): both known
        vop2(V_MIN_F32, 6, V + 5, 3),        // v6 = min(v5, v3)
        vop2(V_MUL_LEGACY_F32, 7, V + 6, 1), // v7 = v6 *legacy v1
        vop1(V_CVT_F32_I32, 8, V),           // v8 = f32(l): known
        vop2(V_MAX_F32, 8, V + 8, 7),        // v8 = max(v8, v7)
        vop2(V_MAX_F32, 9, V + 8, 3),        // v9 = max(v8, v3)
        vop2(V_MUL_F32, 10, LITERAL, 1),     // v10 = 2^-100 * v1
        0x0D80_0000,
        vop2(V_MUL_F32, 11, LITERAL, 10), // v11 = 2^-40 * v10: denormals
        0x2B80_0000,
        vop2(V_SUB_F32, 12, 128, 11), // v12 = 0 - v11: negative denormals, -0
        vop2(V_MAX_F32, 13, V + 12, 11), // v13 = max(v12, v11)
        vop2(V_MIN_F32, 14, V + 13, 12), // v14 = min(v13, v12)
        vop1(V_CVT_F32_I32, 2, V),    // v2 = f32(l)
        vop2(V_MUL_LEGACY_F32, 15, V + 12, 2), // v15 = v12 *legacy v2
        vop2(V_MAX_F32, 15, V + 15, 14), // v15 = max(v15, v14)
    ]);
    for (slot, vdata) in (4u8..16).enumerate() {
        w.extend(store(vdata, 4 * slot as u32));
    }
    w.push(S_ENDPGM);
    w
}

fn run(l: &super::lower::Lowered, threads: u32, seed: u64) -> GroupRun {
    run_group(
        &l.module,
        &Env::default(),
        &Group {
            threads: [threads, 1, 1],
            wave: 32,
            seed,
            skip_barriers: false,
        },
    )
    .expect("runs")
}

/// The rewrites store what the default lowering stores, with fewer
/// instructions; the default is unchanged by the switch's being read.
#[test]
fn known_flushed_operands_store_the_same_bits_with_fewer_instructions() {
    let words = flushes();
    for (wave64, threads) in [(true, 64u32), (true, 128), (false, 64)] {
        let n = native(&words, wave64, threads, 0);
        let base = with_intops(0, || lowered_variant(&n, 0)).expect("base");
        let want = run(&base, threads, 1);
        assert!(!want.out.is_empty());
        // Denormals and a negative zero do reach the stores.
        let stored: Vec<u32> = want.out.values().copied().collect();
        assert!(stored.contains(&0x8000_0000), "no negative zero stored");
        for mask in [KNOWN_FLUSHED, LATE_FLUSH, ALL_EXACT] {
            let l = with_intops(mask, || lowered_variant(&n, 0)).expect("rewritten");
            let (b, r) = (base.module.written_shape().1, l.module.written_shape().1);
            assert!(
                r < b,
                "{wave64} {threads} {mask:#x}: {r} instructions, not fewer than {b}"
            );
            for seed in 0..3 {
                assert_eq!(
                    run(&l, threads, seed).out,
                    want.out,
                    "{wave64} {threads} {mask:#x} seed {seed}"
                );
            }
        }
    }
}

/// `LATE_FLUSH`'s identity on the host's float rules, for every pair of a
/// set of values with every class (zeros, denormals, normals, infinities,
/// NaN, both signs): the default (flush both, FMax/FMin, order two zeros on
/// the flushed bits) and the late form (FMax/FMin of the raw values,
/// flushed; two exponent-0 operands give the ordered zero) give the same
/// bits.
#[test]
fn the_late_flush_of_a_maximum_is_the_default() {
    let ftz = |x: u32| {
        if x & 0x7F80_0000 == 0 {
            x & 0x8000_0000
        } else {
            x
        }
    };
    let host = |max: bool, a: u32, b: u32| {
        let (a, b) = (f32::from_bits(a), f32::from_bits(b));
        (if max { a.max(b) } else { a.min(b) }).to_bits()
    };
    let default = |max: bool, a: u32, b: u32| {
        let (a, b) = (ftz(a), ftz(b));
        let r = host(max, a, b);
        if (a | b) & 0x7FFF_FFFF == 0 {
            if max { a & b } else { a | b }
        } else {
            r
        }
    };
    let late = |max: bool, a: u32, b: u32| {
        let r = ftz(host(max, a, b));
        if (a | b) & 0x7F80_0000 == 0 {
            (if max { a & b } else { a | b }) & 0x8000_0000
        } else {
            r
        }
    };
    let mut values = vec![
        0u32,
        1,
        2,
        0x0040_0000,
        0x007F_FFFF,
        0x0080_0000,
        0x0080_0001,
        0x3F80_0000,
        0x7F7F_FFFF,
        0x7F80_0000,
        0x7FC0_0000,
        0x7F80_0001,
    ];
    values.extend(values.clone().iter().map(|v| v | 0x8000_0000));
    for &a in &values {
        for &b in &values {
            for max in [true, false] {
                let (d, l) = (default(max, a, b), late(max, a, b));
                let nan = |x: u32| x & 0x7F80_0000 == 0x7F80_0000 && x & 0x007F_FFFF != 0;
                assert!(
                    d == l || nan(d) && nan(l),
                    "max {max} {a:#x} {b:#x}: {d:#x} vs {l:#x}"
                );
            }
        }
    }
}

/// Per thread `l`: `x = f32(l) + 1` (a normal float, never 0, a denormal or
/// infinite), then legacy products, maxima and minima of such values; v4 to
/// v9 stored at `l * 64`. No dropped float rule can change these.
fn normals() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([
        0x3420_0086,                         // v_lshlrev_b32 v16, 6, v0
        vop1(V_CVT_F32_U32, 1, V),           // v1 = f32(l)
        vop2(0x03, 1, 242, 1),               // v1 = 1.0 + v1
        vop2(V_MUL_F32, 3, 240, 1),          // v3 = 0.5 * v1
        vop2(V_MAX_F32, 4, V + 3, 1),        // v4 = max(v3, v1)
        vop2(V_MIN_F32, 5, V + 4, 3),        // v5 = min(v4, v3)
        vop2(V_MUL_LEGACY_F32, 6, V + 5, 1), // v6 = v5 *legacy v1
        vop2(V_MUL_LEGACY_F32, 7, V + 6, 3), // v7 = v6 *legacy v3
        vop2(V_SUB_F32, 8, V + 7, 1),        // v8 = v7 - v1
        vop2(V_MAX_F32, 9, V + 8, 5),        // v9 = max(v8, v5)
    ]);
    for (slot, vdata) in (4u8..10).enumerate() {
        w.extend(store(vdata, 4 * slot as u32));
    }
    w.push(S_ENDPGM);
    w
}

/// `TARPON_SHADER_FLOATRULES`: each dropped rule takes instructions out
/// (alone and on top of INTOPS level 2: the two switches are independent);
/// on operands no rule can see (normal, finite,
/// non-zero) the stores are the console's; on the program with denormals
/// and zeros the dropped flush does change stores (the switch is not exact).
#[test]
fn dropped_float_rules_take_instructions_out() {
    for (l2, (wave64, threads)) in [0, level_mask(2)]
        .into_iter()
        .flat_map(|m| [(m, (true, 64u32)), (m, (false, 64))])
    {
        for (name, words) in [("flushes", flushes()), ("normals", normals())] {
            let n = native(&words, wave64, threads, 0);
            let base = with_intops(l2, || lowered_variant(&n, 0)).expect("base");
            let want = run(&base, threads, 1);
            let base_size = base.module.written_shape().1;
            for bits in [
                floatrules::LEGACY,
                floatrules::FLUSH,
                floatrules::ORDER,
                6,
                floatrules::ALL,
            ] {
                let l = with_intops(l2, || with_floatrules(bits, || lowered_variant(&n, 0)))
                    .expect("dropped");
                let size = l.module.written_shape().1;
                assert!(
                    size < base_size,
                    "{name} {wave64} intops {l2} rules {bits}: {size} instructions, not fewer than {base_size}"
                );
                let got = run(&l, threads, 1);
                if name == "normals" {
                    assert_eq!(
                        got.out, want.out,
                        "{name} {wave64} {bits}: normal operands changed"
                    );
                } else if bits & floatrules::FLUSH != 0 {
                    assert_ne!(
                        got.out, want.out,
                        "{name} {wave64} {bits}: denormals not seen"
                    );
                }
            }
        }
    }
}
