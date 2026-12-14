//! What a container's translation can depend on, one bit per translator
//! option (`MANGROVE_SHADER_KEYS=per-shader`; `mangrove-gpu`'s shader cache
//! keys its entries on it): the bits are noted while a program is lowered,
//! at the sites where an option changes the translation, whatever the option
//! says. A note is the container's own: it does not depend on the options'
//! values, so a run with different options notes the same bits, and an entry
//! keyed on the options the container names stays the same for the options
//! it does not name.
//!
//! The notes are a thread's own: a translation runs on one thread (the
//! pipeline workers translate one program at a time), and
//! [`scoped`] collects the bits of one translation. Under-reporting is the
//! only fault: a bit a site misses lets a later run serve the old
//! translation for an option the program does carry. Over-reporting only
//! costs a translation where an option change need not have touched it.

use std::cell::Cell;

/// What one container's translation can depend on ([`note`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Features(pub u32);

impl Features {
    /// No option noted.
    pub const EMPTY: Self = Self(0);
    /// `v_fma_f16` or `v_fmac_f16` to nearest even: `MANGROVE_SHADER_F16_FMA`
    /// changes their lowering (`lower`, "16-bit multiply-adds").
    pub const F16_FMA: Self = Self(1 << 0);
    /// A reciprocal (`v_rcp_f32`, `v_rcp_iflag_f32`, `v_rcp_f16`) or a `1 / f`
    /// division: `MANGROVE_SHADER_FAST_RCP` changes it (`Lower::reciprocal`).
    pub const RCP: Self = Self(1 << 1);
    /// A typed buffer view (DXIL resource kind 11): `MANGROVE_TYPED_AS_RAW`
    /// makes the host's view raw and converts in the shader
    /// (`lower::typed_raw`).
    pub const TYPED_RAW: Self = Self(1 << 2);
    /// A 64-bit image atomic: the atomic-lock switches
    /// (`MANGROVE_ATOMIC_LOCKS`, `_ROUNDS`, `_UMAX`, `_RACY`) change it.
    pub const ATOMICS: Self = Self(1 << 3);
    /// A biased sample in a compute program: `MANGROVE_BIAS_AS_GRADIENTS`
    /// runs it as a gradient sample.
    pub const BIAS: Self = Self(1 << 4);
    /// A wave64 program: `MANGROVE_NARROW_WAVES`, `MANGROVE_LITERAL_HALVES`
    /// and the halves-rendezvous and halves-meet switches change it.
    pub const WAVE64: Self = Self(1 << 5);
    /// A group larger than one host wave with the room for the wave ticket:
    /// `MANGROVE_THREAD_TICKET` changes the thread ids
    /// (`lower::halves::relabelled_flat`).
    pub const TICKET: Self = Self(1 << 6);
    /// A size query on an image: `MANGROVE_UAV_SIZE_LEVEL0` asks for level 0.
    pub const UAV_SIZE: Self = Self(1 << 7);
    /// Title memory read through a root view: `MANGROVE_BVH_BOUNDS` bounds
    /// the access (`Lower::root_near`).
    pub const ROOT_VIEW: Self = Self(1 << 8);
    /// A site `MANGROVE_SHADER_OPT` can change ([`super::shader_opt`]): a
    /// quad permutation, a group barrier in a program that writes buffers
    /// or images, a read mark.
    pub const OPT: Self = Self(1 << 9);
    /// A site `MANGROVE_SHADER_INTOPS` can change ([`super::intops`]): a
    /// legacy multiply, a denormal flush, a normalized code's float.
    pub const INTOPS: Self = Self(1 << 10);
    /// A site `MANGROVE_SHADER_FLOATRULES` can change
    /// ([`super::floatrules`]): a legacy multiply or fused multiply-add, a
    /// denormal flush, a maximum or minimum.
    pub const FLOATRULES: Self = Self(1 << 11);

    /// Whether every bit of `other` is in `self`.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// The bits of both.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::ops::BitOr for Features {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

std::thread_local! {
    static NOTED: Cell<Features> = const { Cell::new(Features::EMPTY) };
}

/// Notes one feature of the program being translated on this thread.
pub(crate) fn note(f: Features) {
    NOTED.with(|noted| noted.set(noted.get().union(f)));
}

/// Runs `f` with no feature noted, and gives what was noted during it. A
/// nested `scoped` (none today) keeps its own notes; this one's notes before
/// it come back after.
pub(crate) fn scoped<R>(f: impl FnOnce() -> R) -> (R, Features) {
    NOTED.with(|noted| {
        let previous = noted.replace(Features::EMPTY);
        let out = f();
        let collected = noted.get();
        noted.set(previous);
        (out, collected)
    })
}

/// The features noted so far on this thread (tests).
#[cfg(test)]
pub(crate) fn noted() -> Features {
    NOTED.with(|noted| noted.get())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `scoped` collects what `note` adds during it and nothing before.
    #[test]
    fn scoped_collects_the_noted_features_and_resets() {
        note(Features::RCP);
        assert_eq!(noted(), Features::RCP);
        let (out, features) = scoped(|| {
            note(Features::F16_FMA);
            note(Features::F16_FMA);
            7
        });
        assert_eq!(out, 7);
        assert_eq!(features, Features::F16_FMA);
        // The previous notes are back, and the next translation starts empty.
        assert_eq!(noted(), Features::RCP);
        let (_, again) = scoped(|| {});
        assert_eq!(again, Features::EMPTY);
    }

    /// The bits are independent and `contains`/`union` compose.
    #[test]
    fn features_are_independent_bits() {
        let a = Features::WAVE64 | Features::ATOMICS;
        assert!(a.contains(Features::WAVE64));
        assert!(a.contains(Features::ATOMICS));
        assert!(!a.contains(Features::BIAS));
        assert_eq!(
            a.union(Features::BIAS),
            Features::WAVE64 | Features::ATOMICS | Features::BIAS
        );
        assert_eq!(Features::EMPTY.union(a), a);
        assert!(Features::EMPTY.contains(Features::EMPTY));
    }

    use crate::emit::{lower, typed_buffer_tests, with_f16_fma};

    /// `v_fma_f16 v0, v1, v2, v3` (the VALU tests' fixture).
    const F16_FMA: &[u32] = &[0xD74B_0000, 0x101 | 0x102 << 9 | 0x103 << 18];
    /// `v_add_f16 v0, v1, v2`: a 16-bit op that is no multiply-add.
    const V_ADD_F16: &[u32] = &[0x6400_0501];
    /// `v_rcp_f32 v0, v1`.
    const RCP: &[u32] = &[0x7E00_5501];

    /// The sites note their feature whatever the option says: a container's
    /// features are its own, not the run's.
    #[test]
    fn the_sites_note_their_features_whatever_the_options_say() {
        for on in [true, false] {
            let (_, f) = with_f16_fma(on, || {
                scoped(|| lower::tests::lower_valu(F16_FMA).expect("lowered"))
            });
            assert!(f.contains(Features::F16_FMA), "noted with the switch {on}");
        }
        let (_, plain) = scoped(|| lower::tests::lower_valu(V_ADD_F16).expect("lowered"));
        assert_eq!(plain, Features::EMPTY, "no other op is noted");
        let (_, rcp) = scoped(|| lower::tests::lower_valu(RCP).expect("lowered"));
        assert!(rcp.contains(Features::RCP));
        assert!(!rcp.contains(Features::F16_FMA));
        // A typed buffer view (the typed-buffer tests' round trip).
        let (_, typed) = scoped(typed_buffer_tests::lowered);
        assert!(typed.contains(Features::TYPED_RAW));
    }

    /// A wave64 program notes WAVE64 whatever the host's options say: the
    /// narrow-waves, literal-halves and halves switches key on it.
    #[test]
    fn a_wave64_program_notes_wave64() {
        let (_, f) = scoped(|| lower::tests::lower_valu_wave64(V_ADD_F16).expect("lowered"));
        assert!(f.contains(Features::WAVE64));
        let (_, w32) = scoped(|| lower::tests::lower_valu(V_ADD_F16).expect("lowered"));
        assert!(!w32.contains(Features::WAVE64));
    }

    /// A program whose only buffer views are raw: `MANGROVE_TYPED_AS_RAW`
    /// changes nothing in it (its word is the view's own), so its features
    /// stay empty and its key stays.
    #[test]
    fn a_raw_view_only_program_is_unchanged_by_typed_as_raw() {
        use crate::emit::typed_raw::with_typed_as_raw;
        let off = with_typed_as_raw(false, || lower::tests::lower_valu(V_ADD_F16).unwrap());
        let on = with_typed_as_raw(true, || lower::tests::lower_valu(V_ADD_F16).unwrap());
        assert_eq!(off.dxil, on.dxil, "raw-only program");
        assert_eq!(off.view_addresses, on.view_addresses);
    }
}
