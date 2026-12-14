//! Pre-rename names: the project was called mangrove, its switches `MANGROVE_*`.

/// For every `MANGROVE_X` in the environment whose `TARPON_X` is not set,
/// sets `TARPON_X` to its value. Returns the old names that were used (sorted).
///
/// Call first in `main`, before anything reads the environment and while the
/// process has a single thread.
pub fn migrate_env() -> Vec<String> {
    let mut used = Vec::new();
    let vars: Vec<(String, std::ffi::OsString)> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v)))
        .collect();
    for (key, value) in vars {
        let Some(rest) = key.strip_prefix("MANGROVE_") else {
            continue;
        };
        let new = format!("TARPON_{rest}");
        if std::env::var_os(&new).is_none() {
            // SAFETY: called at the start of `main`, single-threaded.
            unsafe { std::env::set_var(&new, value) };
            used.push(key);
        }
    }
    used.sort();
    used
}

/// The one log line for the old names used (`None` when none).
pub fn notice(used: &[String]) -> Option<String> {
    (!used.is_empty()).then(|| {
        format!(
            "MANGROVE_* switches are read as TARPON_*; please rename: {}",
            used.join(", ")
        )
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn notice_lists_names() {
        assert_eq!(super::notice(&[]), None);
        let n = super::notice(&["MANGROVE_A".into()]).unwrap();
        assert!(n.ends_with("MANGROVE_A"), "{n}");
    }
}
