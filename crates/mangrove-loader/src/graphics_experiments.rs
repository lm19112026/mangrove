//! Two opt-in, build-specific graphics experiments, applied before title
//! threads start. Only the mapped image changes; the user's files and the
//! prepared image cache stay untouched. Neither experiment is a graphics
//! preset: arena capacity is not committed RAM, and one light-property
//! reader does not cover all shadow rendering.

#[cfg(any(windows, test))]
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

#[derive(Debug, Clone, Copy)]
pub enum Experiment {
    ShaderArena420Mib,
    SuppressLightShadowBits,
}

pub const ALL: [Experiment; 2] = [
    Experiment::ShaderArena420Mib,
    Experiment::SuppressLightShadowBits,
];

#[cfg(any(windows, test))]
struct Site {
    rva: u32,
    original: &'static [u8],
    replacement: &'static [u8],
    guards: &'static [(u32, &'static [u8])],
}

impl Experiment {
    pub const fn switch(self) -> &'static str {
        match self {
            Self::ShaderArena420Mib => "MANGROVE_SHADER_ARENA_420MIB",
            Self::SuppressLightShadowBits => "MANGROVE_SUPPRESS_LIGHT_SHADOW_BITS",
        }
    }

    pub const fn effect(self) -> &'static str {
        match self {
            Self::ShaderArena420Mib => {
                "shader-context arena capacity request forced to 420 MiB (stock selects 900 or 420 MiB; RAM savings unverified)"
            }
            Self::SuppressLightShadowBits => {
                "light-property reader skips setting mask 0x140 (global shadow coverage unverified)"
            }
        }
    }

    #[cfg(any(windows, test))]
    fn site(self) -> Site {
        match self {
            Self::ShaderArena420Mib => Site {
                rva: 0x0374_f3a6,
                original: &[0xbe, 0x00, 0x00, 0x40, 0x38],
                replacement: &[0xbe, 0x00, 0x00, 0x40, 0x1a],
                // The selector, both size immediates, and conditional move.
                guards: &[(
                    0x0374_f39a,
                    &[
                        0x80, 0x3d, 0x7f, 0x05, 0x88, 0x05, 0x00, 0xb8, 0x00, 0x00, 0x40, 0x1a,
                        0xbe, 0x00, 0x00, 0x40, 0x38, 0xb2, 0x01, 0x48, 0x0f, 0x45, 0xf0,
                    ],
                )],
            },
            Self::SuppressLightShadowBits => Site {
                rva: 0x0578_f1a8,
                original: &[0x77, 0x35],
                replacement: &[0x90, 0x90],
                guards: &[
                    // Comparison followed by the branch to the mask setter.
                    (
                        0x0578_f1a0,
                        &[0xc5, 0xf8, 0x2e, 0x05, 0x34, 0x7d, 0x83, 0x00, 0x77, 0x35],
                    ),
                    (0x0578_f1df, &[0x81, 0x4e, 0x40, 0x40, 0x01, 0x00, 0x00]),
                ],
            },
        }
    }
}

/// Only an explicit `1` enables an experiment, including in release builds.
pub fn enabled(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Checks identity and every range before asking for any mapped bytes.
/// Keeping the reader separate lets tests use synthetic signatures without
/// loading a title or allocating a whole image.
#[cfg(any(windows, test))]
fn validate<'a>(
    site: &Site,
    build: &str,
    size: usize,
    mut read: impl FnMut(usize, usize) -> &'a [u8],
) -> Result<(), &'static str> {
    if build != BUILD {
        return Err("not the supported original build");
    }
    if site.original.len() != site.replacement.len() {
        return Err("replacement length differs");
    }
    for (rva, len) in std::iter::once((site.rva, site.original.len()))
        .chain(site.guards.iter().map(|(rva, bytes)| (*rva, bytes.len())))
    {
        if (rva as usize).checked_add(len).is_none_or(|end| end > size) {
            return Err("patch or signature outside the mapped image");
        }
    }
    for &(rva, expected) in site.guards {
        if read(rva as usize, expected.len()) != expected {
            return Err("instruction signature differs; image left unchanged");
        }
    }
    if read(site.rva as usize, site.original.len()) != site.original {
        return Err("patch bytes differ; image left unchanged");
    }
    Ok(())
}

/// Applies one experiment to the mapped image, checking the pristine file's
/// build hash, image bounds, surrounding instructions, and original bytes.
///
/// # Safety
/// `base` and `size` must describe the live mapped title image. The guarded
/// code ranges must be readable and no title threads may have started.
#[cfg(windows)]
pub unsafe fn apply(
    base: usize,
    size: usize,
    build: &str,
    experiment: Experiment,
) -> Result<(), &'static str> {
    base.checked_add(size)
        .ok_or("mapped image address overflows")?;
    let site = experiment.site();
    validate(&site, build, size, |rva, len| {
        // SAFETY: validate checks identity and all bounds before this read;
        // the caller guarantees a live readable image with no title threads.
        unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len) }
    })?;
    if crate::patch_code(base as u64, site.rva, site.original, site.replacement) {
        Ok(())
    } else {
        Err("patch bytes changed or code could not be made writable")
    }
}

/// Reads the two environment switches independently and reports each
/// requested experiment's outcome. Unset or `0` leaves its code alone.
///
/// # Safety
/// The mapped-image and pre-thread requirements of [`apply`] hold.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize, build: &str) {
    for experiment in ALL {
        let switch = experiment.switch();
        let value = std::env::var(switch).ok();
        if enabled(value.as_deref()) {
            // SAFETY: the caller supplies the same mapped image and has
            // not started title threads; experiments have disjoint sites.
            match unsafe { apply(base, size, build, experiment) } {
                Ok(()) => println!(
                    "graphics experiment {switch}: applied; {}",
                    experiment.effect()
                ),
                Err(why) => println!("graphics experiment {switch}: not applied; {why}"),
            }
        } else if value.as_deref().is_some_and(|v| v != "0") {
            println!("graphics experiment {switch}: ignored; expected 1 (on) or 0 (off)");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn original_bytes(site: &Site, at: usize, len: usize) -> &[u8] {
        if at == site.rva as usize && len == site.original.len() {
            return site.original;
        }
        site.guards
            .iter()
            .find_map(|(rva, bytes)| (*rva as usize == at && bytes.len() == len).then_some(*bytes))
            .unwrap()
    }

    #[test]
    fn experiments_require_explicit_opt_in() {
        assert!(enabled(Some("1")));
        for value in [
            None,
            Some("0"),
            Some(""),
            Some("true"),
            Some("all"),
            Some(" 1 "),
        ] {
            assert!(!enabled(value));
        }
    }

    #[test]
    fn unknown_build_and_short_image_are_rejected_before_memory_reads() {
        for experiment in ALL {
            let site = experiment.site();
            assert!(
                validate(&site, "another build", usize::MAX, |_, _| panic!(
                    "must not read"
                ))
                .is_err()
            );
            let end = site
                .guards
                .iter()
                .map(|(rva, bytes)| *rva as usize + bytes.len())
                .max()
                .unwrap();
            assert!(validate(&site, BUILD, end - 1, |_, _| panic!("must not read")).is_err());
            assert!(validate(&site, BUILD, end, |at, len| original_bytes(&site, at, len)).is_ok());
        }
    }

    #[test]
    fn every_signature_and_the_patch_bytes_must_match() {
        for experiment in ALL {
            let site = experiment.site();
            let size = 0x0b06_d000;
            assert!(validate(&site, BUILD, size, |at, len| original_bytes(&site, at, len)).is_ok());
            for &(bad_rva, bytes) in site.guards {
                let mut changed = bytes.to_vec();
                changed[0] ^= 1;
                assert!(
                    validate(&site, BUILD, size, |at, len| {
                        if at == bad_rva as usize {
                            &changed
                        } else {
                            original_bytes(&site, at, len)
                        }
                    })
                    .is_err()
                );
            }
            assert!(
                validate(&site, BUILD, size, |at, len| {
                    if at == site.rva as usize {
                        site.replacement
                    } else {
                        original_bytes(&site, at, len)
                    }
                })
                .is_err(),
                "already patched images are refused"
            );
        }
    }

    #[test]
    fn edits_change_only_the_intended_capacity_and_conditional_branch() {
        let arena = Experiment::ShaderArena420Mib.site();
        let mut context = arena.guards[0].1.to_vec();
        let at = (arena.rva - arena.guards[0].0) as usize;
        context[at..at + arena.original.len()].copy_from_slice(arena.replacement);
        let size = |at| u32::from_le_bytes(context[at..at + 4].try_into().unwrap());
        assert_eq!(
            size(8),
            420 * 1024 * 1024,
            "conditional capacity remains 420 MiB"
        );
        assert_eq!(
            size(at + 1),
            420 * 1024 * 1024,
            "default capacity becomes 420 MiB"
        );
        assert_eq!(
            context
                .iter()
                .zip(arena.guards[0].1)
                .filter(|(a, b)| a != b)
                .count(),
            1
        );

        let shadows = Experiment::SuppressLightShadowBits.site();
        let branch_target = shadows.rva + 2 + u32::from(shadows.original[1]);
        assert_eq!(
            branch_target, shadows.guards[1].0,
            "original branch reaches the guarded mask setter"
        );
        assert_eq!(shadows.replacement, &[0x90, 0x90]);
        assert!(
            arena.rva as usize + arena.original.len() < shadows.rva as usize,
            "independent patch sites"
        );
    }
}
