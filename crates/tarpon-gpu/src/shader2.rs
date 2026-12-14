//! Per-program translation variants (`TARPON_SHADER2`, SHC lane S7).
//!
//! `TARPON_SHADER2=1` lets a program the allow-list names be translated
//! as a variant of the lowering ([`tarpon_shader::emit::halves_exchange`])
//! instead of the established form; `TARPON_SHADER2=check` logs what would
//! change and changes nothing. Unset (or `0`), nothing here runs: the
//! translation, the cache keys and the pipelines are what they were.
//!
//! The allow-list is a text file outside the repository
//! (`TARPON_SHADER2_ALLOW=<file>`), one program a line:
//!
//! ```text
//! <digest> <variant> [<variant digest>]   # note
//! ```
//!
//! `<digest>` is the 16 hex digits of the program's translation as the
//! established lowering makes it (the shader dumps' file names, bytes 4 to 12
//! of the DXIL container), `<variant>` one of `exchange`, `ticket`, `halves2`
//! (both) or the variant's bits as a number, and the optional `<variant
//! digest>` the digest the variant's own DXIL has, which the pipeline hook
//! (`tarpon-d3d12`'s `pipeline.rs`) recognises to log which pipelines run
//! a variant. Lines starting with `#` and blank lines are skipped; a digest
//! may be a prefix of at least 8 digits.
//!
//! What keeps a variant out of everything else: the variant's bits are part
//! of its translation's cache key ([`crate::shader_cache`], with the
//! translator's source hash in every key), the pipeline caches key on the
//! DXIL bytes themselves, and a variant whose translation fails or whose
//! interface (everything the host binds) differs from the base's is dropped
//! for the base, logged once per program.

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

use tarpon_shader::emit::HostShader;

/// How `TARPON_SHADER2` is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off,
    On,
    Check,
}

/// What `TARPON_SHADER2`'s value means.
pub fn mode_of(value: Option<&str>) -> Mode {
    match value {
        Some("1") => Mode::On,
        Some("check") => Mode::Check,
        _ => Mode::Off,
    }
}

/// The run's mode.
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var("TARPON_SHADER2").ok().as_deref()))
}

/// Whether the selection runs at all (`1` or `check`).
pub fn enabled() -> bool {
    mode() != Mode::Off
}

/// Whether the run only says what would change.
pub fn checking() -> bool {
    mode() == Mode::Check
}

/// One allow-list line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variant {
    /// The base translation's digest (or its prefix).
    pub digest: String,
    /// The name as written.
    pub name: String,
    /// `tarpon_shader::emit::Options::halves_exchange`.
    pub bits: u8,
    /// The variant translation's own digest, if the line gives it.
    pub variant_digest: Option<String>,
}

/// The lines of an allow-list; a line that does not parse is returned with
/// its number, and skipped.
pub fn parse(text: &str) -> (Vec<Variant>, Vec<(usize, String)>) {
    let (mut lines, mut bad) = (Vec::new(), Vec::new());
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut words = line.split_whitespace();
        let (Some(digest), Some(name)) = (words.next(), words.next()) else {
            bad.push((n + 1, line.to_owned()));
            continue;
        };
        let hex =
            |s: &str| s.len() >= 8 && s.len() <= 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
        let variant_digest = words.next().map(str::to_ascii_lowercase);
        let ok = hex(digest) && variant_digest.as_deref().is_none_or(hex) && words.next().is_none();
        match tarpon_shader::emit::halves_exchange::parse(name) {
            Some(bits) if ok => lines.push(Variant {
                digest: digest.to_ascii_lowercase(),
                name: name.to_owned(),
                bits,
                variant_digest,
            }),
            _ => bad.push((n + 1, line.to_owned())),
        }
    }
    (lines, bad)
}

/// The allow-list of the run (`TARPON_SHADER2_ALLOW`), read once.
fn list() -> &'static [Variant] {
    static LIST: OnceLock<Vec<Variant>> = OnceLock::new();
    LIST.get_or_init(|| {
        let Some(path) = std::env::var_os("TARPON_SHADER2_ALLOW") else {
            tracing::warn!("TARPON_SHADER2 is set without TARPON_SHADER2_ALLOW: no program changes");
            return Vec::new();
        };
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) => {
                tracing::warn!(path = %std::path::Path::new(&path).display(), error = %e, "the TARPON_SHADER2 allow-list does not read: no program changes");
                return Vec::new();
            }
        };
        let (lines, bad) = parse(&text);
        for (n, line) in bad {
            tracing::warn!(line = n, text = line, "TARPON_SHADER2 allow-list line skipped");
        }
        tracing::info!(
            programs = lines.len(),
            mode = ?mode(),
            "TARPON_SHADER2 allow-list read"
        );
        lines
    })
}

/// The 16-digit digest of a translation (`debug::digest` of `tarpon-d3d12`).
pub fn digest_of(dxil: &[u8]) -> String {
    dxil.get(4..12)
        .unwrap_or_default()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The variant the allow-list gives the program whose established
/// translation is `base`, if any.
pub fn variant_of(base: &HostShader) -> Option<Variant> {
    let digest = digest_of(&base.dxil);
    list()
        .iter()
        .find(|v| digest.starts_with(&v.digest))
        .cloned()
}

/// How `TARPON_HANDLE_REMAT` is set: descriptor handles made where they
/// are used instead of once in the entry block
/// ([`tarpon_shader::emit::halves_exchange::REMAT_HANDLES`]), a pure
/// re-placement that cuts register spills of the programs with many
/// descriptors (compile-only: 851796ad 1440 to 816 bytes, 8eba287a 848 to
/// 464). Unset or `0`: off.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Remat {
    Off,
    /// `1`: every compute program.
    Compute,
    /// `all`: every program.
    All,
    /// Digests (prefixes of at least 8 hex digits), separated by commas.
    Programs(Vec<String>),
}

/// What `TARPON_HANDLE_REMAT`'s value means.
pub fn remat_of(value: Option<&str>) -> Remat {
    match value.map(str::trim) {
        None | Some("") | Some("0") => Remat::Off,
        Some("1") => Remat::Compute,
        Some("all") => Remat::All,
        Some(list) => {
            let digests: Vec<String> = list
                .split(',')
                .map(|d| d.trim().to_ascii_lowercase())
                .filter(|d| d.len() >= 8 && d.bytes().all(|b| b.is_ascii_hexdigit()))
                .collect();
            if digests.is_empty() {
                Remat::Off
            } else {
                Remat::Programs(digests)
            }
        }
    }
}

/// The run's `TARPON_HANDLE_REMAT`.
pub fn remat_handles() -> Remat {
    static REMAT: OnceLock<Remat> = OnceLock::new();
    REMAT
        .get_or_init(|| remat_of(std::env::var("TARPON_HANDLE_REMAT").ok().as_deref()))
        .clone()
}

/// Whether the program whose established translation is `base` is made with
/// its handles placed where they are used.
pub fn remat_wanted(base: &HostShader) -> bool {
    match remat_handles() {
        Remat::Off => false,
        Remat::Compute => base.stage == tarpon_shader::native::HwStage::Cs,
        Remat::All => true,
        Remat::Programs(list) => {
            let digest = digest_of(&base.dxil);
            list.iter().any(|d| digest.starts_with(d.as_str()))
        }
    }
}

/// Whether `variant` binds what `base` binds: the host's pipelines are made
/// from the translation's interface, and a variant that changes any of it
/// is not a drop-in.
pub fn same_interface(base: &HostShader, variant: &HostShader) -> bool {
    let strip = |h: &HostShader| HostShader {
        dxil: Vec::new(),
        ..h.clone()
    };
    strip(base) == strip(variant)
}

fn once(key: String) -> bool {
    static SAID: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    SAID.lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new)
        .insert(key)
}

/// Logs once per program that its variant is made (`check`: would be).
pub fn chosen(variant: &Variant, base: &HostShader, made: &HostShader) {
    let (from, to) = (digest_of(&base.dxil), digest_of(&made.dxil));
    if once(format!("{from}/{to}")) {
        tracing::info!(
            base = from,
            variant = to,
            name = variant.name,
            bits = variant.bits,
            applied = !checking(),
            "TARPON_SHADER2: a program translated as its variant"
        );
    }
}

/// Logs once per program that its variant was not used, and why.
pub fn refused(variant: &Variant, why: &str) {
    if once(format!("refused {}", variant.digest)) {
        tracing::warn!(
            digest = variant.digest,
            name = variant.name,
            why,
            "TARPON_SHADER2: the variant is not used, the program keeps its translation"
        );
    }
}

/// The pipeline hook: logs once that the pipeline made of the DXIL `dxil`
/// is a variant the allow-list gave a variant digest for. A no-op unless
/// `TARPON_SHADER2` is on.
pub fn note_pipeline(dxil: &[u8]) {
    if mode() != Mode::On {
        return;
    }
    let digest = digest_of(dxil);
    if let Some(v) = list().iter().find(|v| {
        v.variant_digest
            .as_deref()
            .is_some_and(|d| digest.starts_with(d))
    }) && once(format!("pipeline {digest}"))
    {
        tracing::info!(
            pipeline = digest,
            name = v.name,
            base = v.digest,
            "TARPON_SHADER2: this pipeline runs a variant"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_off_unless_set() {
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some("0")), Mode::Off);
        assert_eq!(mode_of(Some("")), Mode::Off);
        assert_eq!(mode_of(Some("1")), Mode::On);
        assert_eq!(mode_of(Some("check")), Mode::Check);
    }

    #[test]
    fn the_remat_switch_is_off_unless_set() {
        assert_eq!(remat_of(None), Remat::Off);
        assert_eq!(remat_of(Some("0")), Remat::Off);
        assert_eq!(remat_of(Some("1")), Remat::Compute);
        assert_eq!(remat_of(Some("all")), Remat::All);
        assert_eq!(
            remat_of(Some("851796ad, 8eba287a250f9446,zz")),
            Remat::Programs(vec!["851796ad".into(), "8eba287a250f9446".into()])
        );
        assert_eq!(remat_of(Some("zz")), Remat::Off);
    }

    #[test]
    fn allow_list_lines_parse_and_bad_ones_are_named() {
        let text = "# comment\n\nC12BB660aaaa1111 exchange   # note\n\
                    528e8589deadbeef halves2 0123456789abcdef\n\
                    81f27f10 ticket\nzzzz exchange\n81f27f10 nonsense\n81f27f10aaaa1111 3\n";
        let (lines, bad) = parse(text);
        assert_eq!(lines.len(), 4, "{lines:?}");
        assert_eq!(lines[0].digest, "c12bb660aaaa1111");
        assert_eq!(lines[0].bits, 1);
        assert_eq!(lines[1].bits, 7);
        assert_eq!(lines[1].variant_digest.as_deref(), Some("0123456789abcdef"));
        assert_eq!(bad.iter().map(|b| b.0).collect::<Vec<_>>(), vec![6, 7]);
        assert_eq!(lines[2].bits, 2);
        assert_eq!(lines[3].bits, 3);
    }
}
