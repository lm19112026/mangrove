//! Wider ray-tracing work-list records (`TARPON_RT_ENTRY_WIDE`, on by default
//! since 15 Dec 2026: at native 4K the title's 16-bit entries overflow below
//! pixel row ~1092 and the lower half lost its ray-traced light; `=0` turns
//! the patch off).
//!
//! The title's ray-tracing passes build a list of records, one per lane of a
//! 128-lane work entry, as `(lane << 16) | entry` (the producers divide the
//! thread id by 128 for the entry, and mask it for the lane). The entry
//! field is 16 bits wide, so it wraps at 65,536 entries. At 8x8 pixels an
//! entry that is 2^22 pixels, which the console's ray-tracing resolution
//! stays below and a native 4K render does not: from the entry 65,536 on
//! (a horizontal edge at 50.6 percent of the height at 3840x2160) the
//! consumers read the wrong entry's data.
//!
//! The patch moves the lane up to bit 18, and the entry mask to match, in the
//! producers and in every consumer. The code is found by its structure, not
//! by a program hash, because the consumers are a few hundred programs (one
//! per work class) with the same decode:
//!
//! * consumer: `buffer_load_format_x vR`, then `v_lshrrev_b32 vH, 16, vR` and
//!   `v_and_b32 vL, 0xffff, vR` side by side, and later `v_lshl_add_u32 _, vL,
//!   7, vH` (entry * 128 + lane). Pixel-position lists have the same shifts
//!   and mask, but no use as an entry and lane, and stay as they are.
//! * producer: `v_lshl_or_b32 _, vLane, 16, vEntry` where `vLane` is the
//!   thread id masked with 0x7f and `vEntry` that id shifted right by 7,
//!   stored by `buffer_store_format_xyzw` right after.
//!
//! The translation differs, so the shader cache keys on the switch.

use crate::gfx10::{self, Fields, Instruction, Operand};

/// Bit the lane starts at in a wide record.
pub const LANE_SHIFT: u32 = 18;
/// The entry's mask in a wide record.
pub const ENTRY_MASK: u32 = (1 << LANE_SHIFT) - 1;

/// Inline constant operand codes of 16, 18 and 7.
const C16: u32 = 128 + 16;
const C18: u32 = 128 + LANE_SHIFT;
const C7: u8 = 128 + 7;

/// Whether the records are wide (`TARPON_RT_ENTRY_WIDE`, on unless `=0`).
pub fn rt_entry_wide() -> bool {
    #[cfg(test)]
    if let Some(enabled) = TEST_WIDE.with(|c| c.get()) {
        return enabled;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_RT_ENTRY_WIDE").is_none_or(|v| v != "0"))
}

#[cfg(test)]
std::thread_local! {
    static TEST_WIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with [`rt_entry_wide`] as `enabled` on this thread.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn with_rt_entry_wide<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST_WIDE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(TEST_WIDE.with(|c| c.replace(Some(enabled))));
    f()
}

fn vgpr(o: &Operand) -> Option<u8> {
    match o {
        Operand::Vector { reg, dwords: 1 } => Some(*reg),
        _ => None,
    }
}

fn valu(i: &Instruction, wave64: bool) -> Option<(Option<u8>, Vec<Operand>)> {
    match i.fields(wave64) {
        Fields::Valu(v) => Some((v.dst.as_ref().and_then(vgpr), v.src)),
        _ => None,
    }
}

fn set_word(code: &mut [u8], at: usize, word: u32) {
    code[at..at + 4].copy_from_slice(&word.to_le_bytes());
}

/// Patches the records of the code to the wide layout; returns how many
/// instructions it changed (0 when the program has no such records).
pub fn patch(code: &mut [u8], wave64: bool) -> usize {
    let Ok(list) = gfx10::decode(code) else {
        return 0;
    };
    let mut changed = 0;
    let name = |i: &Instruction| i.name().unwrap_or("");
    for (n, shr) in list.iter().enumerate() {
        // Consumer: the shift, with the mask beside it.
        if name(shr) == "v_lshrrev_b32" && shr.encoding == gfx10::Encoding::Vop2 {
            let Some((Some(hi), src)) = valu(shr, wave64) else {
                continue;
            };
            let [
                Operand::Const(c),
                Operand::Vector {
                    reg: rec,
                    dwords: 1,
                },
            ] = src[..]
            else {
                continue;
            };
            if u32::from(c) != C16 {
                continue;
            }
            let lo_at = (n.saturating_sub(3)..(n + 4).min(list.len())).find(|&j| {
                let i = &list[j];
                name(i) == "v_and_b32"
                    && i.encoding == gfx10::Encoding::Vop2
                    && matches!(
                        valu(i, wave64),
                        Some((Some(_), s)) if s[..] == [
                            Operand::Literal(0xffff),
                            Operand::Vector { reg: rec, dwords: 1 },
                        ]
                    )
            });
            let Some(j) = lo_at else { continue };
            let Some((Some(lo), _)) = valu(&list[j], wave64) else {
                continue;
            };
            // The record comes from a typed buffer load just before.
            let loaded = list[n.saturating_sub(8)..n].iter().any(|i| {
                name(i) == "buffer_load_format_x"
                    && matches!(i.fields(wave64), Fields::Buffer { data: Some(Operand::Vector { reg, .. }), .. } if reg == rec)
            });
            // Used as entry * 128 + lane.
            let used = list[n + 1..(n + 80).min(list.len())].iter().any(|i| {
                name(i) == "v_lshl_add_u32"
                    && matches!(valu(i, wave64), Some((_, s)) if s[..] == [
                        Operand::Vector { reg: lo, dwords: 1 },
                        Operand::Const(C7),
                        Operand::Vector { reg: hi, dwords: 1 },
                    ])
            });
            if loaded && used {
                let w = shr.words[0] & !0x1FF | C18;
                set_word(code, shr.offset, w);
                set_word(code, list[j].offset + 4, ENTRY_MASK);
                changed += 2;
            }
            continue;
        }
        // Producer: the record built from the thread id.
        if name(shr) == "v_lshl_or_b32" {
            let Some((_, src)) = valu(shr, wave64) else {
                continue;
            };
            let [
                Operand::Vector {
                    reg: lane,
                    dwords: 1,
                },
                Operand::Const(c),
                Operand::Vector {
                    reg: entry,
                    dwords: 1,
                },
            ] = src[..]
            else {
                continue;
            };
            if u32::from(c) != C16 {
                continue;
            }
            let before = &list[n.saturating_sub(400)..n];
            let lane_masked = before.iter().any(|i| {
                name(i) == "v_and_b32"
                    && matches!(valu(i, wave64), Some((Some(d), s))
                        if d == lane && s.first() == Some(&Operand::Literal(0x7f)))
            });
            let entry_shifted = before.iter().any(|i| {
                name(i) == "v_lshrrev_b32"
                    && matches!(valu(i, wave64), Some((Some(d), s))
                        if d == entry && s.first() == Some(&Operand::Const(128 + 7)))
            });
            let stored = list[n + 1..(n + 20).min(list.len())]
                .iter()
                .any(|i| name(i) == "buffer_store_format_xyzw");
            if lane_masked && entry_shifted && stored {
                let w = shr.words[1] & !(0x1FF << 9) | C18 << 9;
                set_word(code, shr.offset + 4, w);
                changed += 1;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn vop2(op: u32, vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        op << 25 | vdst << 17 | vsrc1 << 9 | src0
    }

    const fn vop3(op: u32, vdst: u32, s0: u32, s1: u32, s2: u32) -> [u32; 2] {
        [0xD400_0000 | op << 16 | vdst, s0 | s1 << 9 | s2 << 18]
    }

    /// MUBUF `buffer_load_format_x v0, v4, s[0:3], 0 idxen`.
    const LOAD: [u32; 2] = [0x38 << 26 | 1 << 13, 0x80 << 24 | 4];
    /// MUBUF `buffer_store_format_xyzw v[0:3], v4, s[0:3], 0 idxen`.
    const STORE: [u32; 2] = [0x38 << 26 | 7 << 18 | 1 << 13, 0x80 << 24 | 4];

    fn bytes(words: &[u32]) -> Vec<u8> {
        words
            .iter()
            .copied()
            .chain([0xBF81_0000])
            .flat_map(u32::to_le_bytes)
            .collect()
    }

    fn words(code: &[u8]) -> Vec<u32> {
        code.chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// A consumer: load, split, use as `entry * 128 + lane`.
    fn consumer(shift: u32) -> Vec<u32> {
        let [a, b] = vop3(0x346, 7, 256, 128 + 7, 256 + 3);
        let mut w = vec![LOAD[0], LOAD[1]];
        w.push(vop2(0x16, 3, shift, 0));
        w.extend([vop2(0x1b, 0, 255, 0), 0xffff]);
        w.extend([a, b]);
        w
    }

    #[test]
    fn a_consumer_decodes_the_wide_record() {
        let mut code = bytes(&consumer(128 + 16));
        assert_eq!(patch(&mut code, false), 2);
        let w = words(&code);
        assert_eq!(w[2] & 0x1FF, 128 + LANE_SHIFT);
        assert_eq!(w[4], ENTRY_MASK);
        // Patching leaves the rest alone.
        let before = words(&bytes(&consumer(128 + 16)));
        assert_eq!(w[..2], before[..2]);
        assert_eq!(w[5..], before[5..]);
    }

    #[test]
    fn a_pixel_list_split_is_left_alone() {
        // Same load and split, but no use as entry and lane.
        let mut w = consumer(128 + 16);
        w.truncate(5);
        let mut code = bytes(&w);
        let before = code.clone();
        assert_eq!(patch(&mut code, false), 0);
        assert_eq!(code, before);
    }

    #[test]
    fn a_producer_packs_the_wide_record() {
        let [a, b] = vop3(0x36f, 0, 256 + 2, 128 + 16, 256 + 1);
        let mut w = vec![vop2(0x1b, 2, 255, 5), 0x7f, vop2(0x16, 1, 128 + 7, 5), a, b];
        w.extend(STORE);
        let mut code = bytes(&w);
        assert_eq!(patch(&mut code, false), 1);
        assert_eq!(words(&code)[4] >> 9 & 0x1FF, 128 + LANE_SHIFT);
    }
}
