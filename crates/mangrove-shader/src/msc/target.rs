//! What the converter is told about the GPU it generates for
//! (`MANGROVE_MSC_TARGET`, off by default).
//!
//! Left alone the converter generates code for its own defaults (macOS
//! 15.0.0, no minimum GPU family); its header says a newer target "may
//! enable the compiler to emit MetalIR further optimized". The switch sets
//! the minimum GPU family (`IRCompilerSetMinimumGPUFamily`, an
//! `MTLGPUFamily`: `AppleN` is 1000 + N) and the deployment target
//! (`IRCompilerSetMinimumDeploymentTarget`, macOS), and
//! `MANGROVE_MSC_TARGET_CHECK=1` converts every program both ways, uses the
//! target's result and counts how many conversions change (a summary line
//! every 64 conversions and for each changed program's digest), so a run
//! learns what the target changes before any timing is compared.
//!
//! The value is a comma-separated list: `apple10` (any `appleN`, N from 4
//! to 20), `macos` (the running macOS's major version, `.0.0`) or
//! `macos=27.0.0`, or `1` for `apple10,macos`. Nothing else is accepted
//! (the switch is ignored with a message). The running OS is the ceiling for
//! the deployment target: a newer one gives libraries Metal will not load.
//! A target changes the converted library, so a pipeline archive carries it
//! in its folder name ([`Target::tag`]).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Converted;

/// A target: the minimum GPU family and macOS version, each optional.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Target {
    /// `IRGPUFamily` (an `MTLGPUFamily`: `AppleN` is 1000 + N).
    pub family: Option<u32>,
    /// The deployment target's major, minor and patch.
    pub macos: Option<[u32; 3]>,
}

impl Target {
    /// The converter's own defaults: nothing set.
    pub const DEFAULT: Target = Target {
        family: None,
        macos: None,
    };

    /// Whether nothing is set.
    pub fn is_default(&self) -> bool {
        *self == Self::DEFAULT
    }

    /// `value` as a target; `running` is the running macOS's major version,
    /// which `macos` without a version takes.
    pub fn parse(value: &str, running: Option<u32>) -> Result<Target, String> {
        let value = value.trim();
        if value.is_empty() || value == "0" {
            return Ok(Self::DEFAULT);
        }
        let value = if value == "1" { "apple10,macos" } else { value };
        let mut target = Self::DEFAULT;
        for part in value.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            if let Some(n) = part.strip_prefix("apple") {
                let n: u32 = n.parse().map_err(|_| format!("bad GPU family {part:?}"))?;
                if !(4..=20).contains(&n) {
                    return Err(format!("GPU family {part:?} out of range"));
                }
                target.family = Some(1000 + n);
            } else if part == "macos" {
                let major = running.ok_or("the running macOS version is not known")?;
                target.macos = Some([major, 0, 0]);
            } else if let Some(v) = part.strip_prefix("macos=") {
                let mut it = v.split('.').map(|x| x.parse::<u32>());
                let mut next = |required: bool| match it.next() {
                    Some(Ok(n)) => Ok(n),
                    None if !required => Ok(0),
                    _ => Err(format!("bad macOS version {part:?}")),
                };
                let version = [next(true)?, next(false)?, next(false)?];
                if it.next().is_some() {
                    return Err(format!("bad macOS version {part:?}"));
                }
                if let Some(major) = running
                    && version[0] > major
                {
                    return Err(format!(
                        "macOS {} is newer than the running macOS {major}: Metal would not load the libraries",
                        version[0]
                    ));
                }
                target.macos = Some(version);
            } else {
                return Err(format!("unknown target {part:?}"));
            }
        }
        Ok(target)
    }

    /// A tag for a folder name: empty for the default.
    pub fn tag(&self) -> String {
        let mut tag = String::new();
        if let Some(f) = self.family {
            tag.push_str(&format!("-fam{f}"));
        }
        if let Some([a, b, c]) = self.macos {
            tag.push_str(&format!("-os{a}.{b}.{c}"));
        }
        tag
    }
}

/// `v` as the deployment target's string.
pub(super) fn version_text([a, b, c]: [u32; 3]) -> String {
    format!("{a}.{b}.{c}")
}

/// The running macOS's major version (`kern.osproductversion`).
fn running_macos() -> Option<u32> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                old: *mut std::ffi::c_void,
                old_len: *mut usize,
                new: *mut std::ffi::c_void,
                new_len: usize,
            ) -> i32;
        }
        let mut buf = [0u8; 32];
        let mut len = buf.len();
        // SAFETY: a NUL-terminated name and a buffer of `len` bytes.
        let ok = unsafe {
            sysctlbyname(
                c"kern.osproductversion".as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        } == 0;
        if !ok {
            return None;
        }
        let text = String::from_utf8_lossy(&buf[..len.min(buf.len())]);
        text.trim_matches('\0').split('.').next()?.parse().ok()
    }
    #[cfg(not(target_os = "macos"))]
    None
}

/// The run's target (`MANGROVE_MSC_TARGET`).
pub fn wanted() -> Target {
    static TARGET: OnceLock<Target> = OnceLock::new();
    *TARGET.get_or_init(|| match std::env::var("MANGROVE_MSC_TARGET") {
        Ok(v) => Target::parse(&v, running_macos()).unwrap_or_else(|e| {
            eprintln!("MANGROVE_MSC_TARGET ignored: {e}");
            Target::DEFAULT
        }),
        Err(_) => Target::DEFAULT,
    })
}

/// The tag of [`wanted`]'s target, for names of caches and archives.
pub fn tag() -> String {
    wanted().tag()
}

/// Whether every conversion runs both ways (`MANGROVE_MSC_TARGET_CHECK=1`).
pub fn check_mode() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MANGROVE_MSC_TARGET_CHECK").is_some_and(|v| v == "1"))
}

/// Counts of the check mode's conversions.
#[derive(Default)]
struct Counts {
    identical: AtomicU64,
    changed: AtomicU64,
    refused: AtomicU64,
    unloadable: AtomicU64,
    bytes_default: AtomicU64,
    bytes_target: AtomicU64,
}

fn counts() -> &'static Counts {
    static COUNTS: OnceLock<Counts> = OnceLock::new();
    COUNTS.get_or_init(Counts::default)
}

/// How a target's conversion compares with the default's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// The same library and reflection.
    Identical,
    /// A different library or reflection.
    Changed,
    /// The target's conversion failed where the default's did not.
    Refused,
    /// Both failed.
    BothFailed,
}

/// Compares the target's conversion with the default's.
pub fn compare(default: &Result<Converted, String>, target: &Result<Converted, String>) -> Verdict {
    match (default, target) {
        (Ok(d), Ok(t)) => {
            if d.metallib == t.metallib && d.reflection == t.reflection && d.stage_in == t.stage_in
            {
                Verdict::Identical
            } else {
                Verdict::Changed
            }
        }
        (Ok(_), Err(_)) => Verdict::Refused,
        _ => Verdict::BothFailed,
    }
}

/// A short digest of a library for the log (FNV-1a, 64 bits).
fn digest(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Counts one program's two conversions and logs what changed.
pub(super) fn record(default: &Result<Converted, String>, target: &Result<Converted, String>) {
    let c = counts();
    let verdict = compare(default, target);
    match verdict {
        Verdict::Identical => {
            c.identical.fetch_add(1, Ordering::Relaxed);
        }
        Verdict::Changed => {
            c.changed.fetch_add(1, Ordering::Relaxed);
        }
        Verdict::Refused => {
            c.refused.fetch_add(1, Ordering::Relaxed);
        }
        Verdict::BothFailed => {}
    }
    if let (Ok(d), Ok(t)) = (default, target) {
        c.bytes_default
            .fetch_add(d.metallib.len() as u64, Ordering::Relaxed);
        c.bytes_target
            .fetch_add(t.metallib.len() as u64, Ordering::Relaxed);
        if verdict == Verdict::Changed {
            eprintln!(
                "msc target check: changed {:016x} -> {:016x} ({} -> {} bytes)",
                digest(&d.metallib),
                digest(&t.metallib),
                d.metallib.len(),
                t.metallib.len()
            );
        }
    }
    if verdict == Verdict::Refused {
        eprintln!("msc target check: the target's conversion was refused");
    }
    let total = c.identical.load(Ordering::Relaxed)
        + c.changed.load(Ordering::Relaxed)
        + c.refused.load(Ordering::Relaxed);
    if total.is_multiple_of(64) {
        eprintln!(
            "msc target check {}: {} identical, {} changed, {} refused, {} unloadable; library bytes {} -> {}",
            wanted().tag(),
            c.identical.load(Ordering::Relaxed),
            c.changed.load(Ordering::Relaxed),
            c.refused.load(Ordering::Relaxed),
            c.unloadable.load(Ordering::Relaxed),
            c.bytes_default.load(Ordering::Relaxed),
            c.bytes_target.load(Ordering::Relaxed),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv(lib: &[u8]) -> Result<Converted, String> {
        Ok(Converted {
            stage: 6,
            metallib: lib.to_vec(),
            reflection: "{}".into(),
            stage_in: Vec::new(),
        })
    }

    #[test]
    fn values_parse_to_targets() {
        let run = Some(27);
        assert_eq!(Target::parse("", run), Ok(Target::DEFAULT));
        assert_eq!(Target::parse("0", run), Ok(Target::DEFAULT));
        let both = Target {
            family: Some(1010),
            macos: Some([27, 0, 0]),
        };
        assert_eq!(Target::parse("1", run), Ok(both));
        assert_eq!(Target::parse("apple10,macos", run), Ok(both));
        assert_eq!(
            Target::parse("apple9", run),
            Ok(Target {
                family: Some(1009),
                macos: None
            })
        );
        assert_eq!(
            Target::parse("macos=26.2", run).map(|t| t.macos),
            Ok(Some([26, 2, 0]))
        );
        assert!(
            Target::parse("macos=28.0.0", run).is_err(),
            "newer than the OS"
        );
        assert!(Target::parse("apple2", run).is_err());
        assert!(Target::parse("applex", run).is_err());
        assert!(Target::parse("metal3", run).is_err());
        assert!(Target::parse("macos", None).is_err());
        assert!(Target::parse("macos=1.2.3.4", run).is_err());
    }

    #[test]
    fn the_tag_is_empty_only_for_the_default() {
        assert_eq!(Target::DEFAULT.tag(), "");
        let t = Target {
            family: Some(1010),
            macos: Some([27, 0, 0]),
        };
        assert_eq!(t.tag(), "-fam1010-os27.0.0");
        assert_ne!(
            t.tag(),
            Target {
                family: Some(1010),
                macos: None
            }
            .tag()
        );
        assert_eq!(version_text([27, 0, 0]), "27.0.0");
    }

    #[test]
    fn conversions_compare_as_identical_changed_or_refused() {
        let a = conv(b"MTLBaaaa");
        assert_eq!(compare(&a, &conv(b"MTLBaaaa")), Verdict::Identical);
        assert_eq!(compare(&a, &conv(b"MTLBaaab")), Verdict::Changed);
        assert_eq!(compare(&a, &Err("no".into())), Verdict::Refused);
        assert_eq!(
            compare(&Err("x".into()), &Err("y".into())),
            Verdict::BothFailed
        );
        let mut other = conv(b"MTLBaaaa").unwrap();
        other.reflection = "{\"a\":1}".into();
        assert_eq!(compare(&a, &Ok(other)), Verdict::Changed);
        assert_ne!(digest(b"a"), digest(b"b"));
    }
}
