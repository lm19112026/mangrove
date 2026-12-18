//! Startup check: one WARN line naming every `TARPON_*` variable set in the
//! process that no code reads, so a switch a build lacks (or a misspelt one)
//! does not pass silently.

include!(concat!(env!("OUT_DIR"), "/known_env.rs"));

/// The set `TARPON_*` names (and the `MANGROVE_*` ones, as `TARPON_*`, which
/// `migrate_env` has copied) that are not in `known`, sorted.
pub fn unknown<'a>(set: impl IntoIterator<Item = &'a str>, known: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = set
        .into_iter()
        .filter(|n| n.starts_with("TARPON_") && !known.contains(n))
        .map(str::to_string)
        .collect();
    out.sort();
    out.dedup();
    out
}

/// Logs the warning, if any variable is unknown.
pub fn warn() {
    let vars: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .collect();
    let unknown = unknown(vars.iter().map(String::as_str), KNOWN);
    if !unknown.is_empty() {
        let text = format!(
            "{} TARPON_* variable(s) set that no code in this build reads (ignored): {}",
            unknown.len(),
            unknown.join(", ")
        );
        tracing::warn!("{text}");
        eprintln!("WARN {text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_nothing_reads_are_listed_and_known_ones_are_not() {
        let known = ["TARPON_A", "TARPON_B"];
        let set = ["TARPON_B", "TARPON_ZZ", "PATH", "TARPON_ZZ", "TARPON_AA"];
        assert_eq!(unknown(set, &known), ["TARPON_AA", "TARPON_ZZ"]);
    }

    #[test]
    fn the_source_reads_the_switches_this_check_cares_about() {
        for n in ["TARPON_COPY_BACK_ALIAS", "TARPON_DEFER_RT_WORK", "TARPON_STAGE_WAIT_OWN_LANE", "TARPON_AB"] {
            assert!(KNOWN.contains(&n), "{n}");
        }
    }
}
