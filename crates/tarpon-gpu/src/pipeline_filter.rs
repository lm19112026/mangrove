//! Opt-in policy for leaving selected shader containers untranslated.
//!
//! The embedding application installs full BLAKE3 hashes before creating any
//! title pipelines. This module has no environment-variable behavior and is
//! available in release builds on every target.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

struct Entry {
    reason: String,
    #[cfg_attr(not(windows), allow(dead_code))]
    reported: AtomicBool,
}

type Filter = HashMap<[u8; 32], Entry>;

static FILTER: OnceLock<Filter> = OnceLock::new();

fn build_filter(entries: Vec<([u8; 32], String)>) -> Result<Filter, &'static str> {
    let mut filter = Filter::with_capacity(entries.len());
    for (hash, reason) in entries {
        if reason.is_empty() {
            return Err("pipeline filter labels must not be empty");
        }
        if filter
            .insert(
                hash,
                Entry {
                    reason,
                    reported: AtomicBool::new(false),
                },
            )
            .is_some()
        {
            return Err("duplicate shader hash in pipeline filter");
        }
    }
    Ok(filter)
}

/// Installs full BLAKE3 shader-container hashes to omit and their app-facing
/// labels. Install once, before creating pipelines. A second call is an error.
pub fn install(entries: Vec<([u8; 32], String)>) -> Result<(), &'static str> {
    let filter = build_filter(entries)?;
    FILTER
        .set(filter)
        .map_err(|_| "pipeline filter already installed")
}

/// The installed label for a full shader-container hash, if selected.
#[inline]
pub fn reason(hash: &[u8; 32]) -> Option<&'static str> {
    FILTER.get()?.get(hash).map(|entry| entry.reason.as_str())
}

/// Logs the first runtime match for each unique selected container.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn note_match(hash: &[u8; 32]) {
    let Some(entry) = FILTER.get().and_then(|filter| filter.get(hash)) else {
        return;
    };
    if !entry.reported.swap(true, Ordering::Relaxed) {
        let full = hash.iter().map(|b| format!("{b:02x}")).collect::<String>();
        tracing::info!(hash = %full, reason = %entry.reason, "shader container omitted by pipeline filter");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup<'a>(filter: &'a Filter, hash: &[u8; 32]) -> Option<&'a str> {
        filter.get(hash).map(|entry| entry.reason.as_str())
    }

    #[test]
    fn lookup_uses_all_32_hash_bytes() {
        let mut filter = Filter::new();
        let mut selected = [0; 32];
        selected[31] = 0xA5;
        filter.insert(
            selected,
            Entry {
                reason: "test flag".into(),
                reported: AtomicBool::new(false),
            },
        );

        let mut same_prefix_different_hash = selected;
        same_prefix_different_hash[31] ^= 1;
        assert_eq!(lookup(&filter, &selected), Some("test flag"));
        assert_eq!(lookup(&filter, &same_prefix_different_hash), None);
    }

    #[test]
    fn rejects_duplicate_hashes_and_empty_labels_without_global_state() {
        let entries = [([7; 32], "one".to_owned()), ([7; 32], "two".to_owned())];
        assert!(matches!(
            build_filter(entries.into()),
            Err("duplicate shader hash in pipeline filter")
        ));
        assert!(matches!(
            build_filter(vec![([0; 32], String::new())]),
            Err("pipeline filter labels must not be empty")
        ));
    }
}
