//! `TARPON_SHADER2` at the pipeline hook (`pipeline.rs`, where `hand`
//! already picks per digest): the selection itself is made where the
//! program is translated (`tarpon-gpu`'s `shader2`, which has the
//! allow-list's rules); here a pipeline made of a variant's DXIL is
//! recognised by the variant digest an allow-list line may give
//! (`<digest> <variant> <variant digest>`), and logged once. Off unless
//! `TARPON_SHADER2=1`; changes nothing either way, and the pipeline
//! caches key on the DXIL bytes, so a variant never shares an entry with
//! the program it replaces.

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

/// (base digest, variant name, variant digest) per allow-list line that
/// gives a variant digest.
fn known() -> &'static [(String, String, String)] {
    static KNOWN: OnceLock<Vec<(String, String, String)>> = OnceLock::new();
    KNOWN.get_or_init(|| {
        if std::env::var("TARPON_SHADER2").as_deref() != Ok("1") {
            return Vec::new();
        }
        let Some(path) = std::env::var_os("TARPON_SHADER2_ALLOW") else {
            return Vec::new();
        };
        let text = std::fs::read_to_string(path).unwrap_or_default();
        text.lines()
            .filter_map(|line| {
                let mut w = line.split('#').next()?.split_whitespace();
                Some((
                    w.next()?.to_owned(),
                    w.next()?.to_owned(),
                    w.next()?.to_ascii_lowercase(),
                ))
            })
            .collect()
    })
}

/// Logs once that the pipeline of the DXIL `dxil` runs a variant the
/// allow-list names.
pub(crate) fn note(dxil: &[u8]) {
    if known().is_empty() {
        return;
    }
    let digest = crate::debug::digest(dxil);
    let digest = digest.as_str();
    let Some((base, name, _)) = known().iter().find(|k| digest.starts_with(&k.2)) else {
        return;
    };
    static SAID: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let first = SAID
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::new)
        .insert(digest.to_owned());
    if first {
        tracing::info!(pipeline = digest, base = %base, variant = %name, "TARPON_SHADER2: this pipeline runs a variant");
    }
}
