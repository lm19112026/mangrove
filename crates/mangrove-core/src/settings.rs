//! What the in-game menu keeps between runs.
//!
//! The config file (see [`crate::config`]) gets one more table, written and
//! rewritten by the menu between two marker lines and nowhere else, so
//! everything else in the file stays as the user wrote it:
//!
//! ```toml
//! # BEGIN mangrove in-game menu (rewritten by the menu; environment variables win)
//! [overlay_switches]
//! MANGROVE_HUD = "off"
//! # END mangrove in-game menu
//! ```
//!
//! At the start, [`apply_to_env`] gives each variable in the table that the
//! environment does not set to the process, so every switch reads it as if it
//! had been set in the environment.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::overlay::registry::DEFS;

const BEGIN: &str =
    "# BEGIN mangrove in-game menu (rewritten by the menu; environment variables win)";
const END: &str = "# END mangrove in-game menu";

/// The config file the menu writes: `MANGROVE_CONFIG`, else `./mangrove.toml`.
pub fn config_path() -> PathBuf {
    std::env::var_os("MANGROVE_CONFIG")
        .filter(|v| !v.is_empty())
        .map_or_else(|| PathBuf::from("mangrove.toml"), PathBuf::from)
}

#[derive(serde::Deserialize, Default)]
struct Table {
    #[serde(default)]
    overlay_switches: BTreeMap<String, String>,
}

/// The saved switches in `text`, only the ones the menu knows.
pub fn parse(text: &str) -> BTreeMap<String, String> {
    let table: Table = toml::from_str(text).unwrap_or_default();
    table
        .overlay_switches
        .into_iter()
        .filter(|(k, _)| DEFS.iter().any(|d| d.env == k))
        .collect()
}

/// `text` with the menu's block holding `saved`, the rest untouched.
pub fn rewrite(text: &str, saved: &BTreeMap<String, String>) -> String {
    let (before, after) = match (text.find(BEGIN), text.find(END)) {
        (Some(b), Some(e)) if b < e => {
            let end = e + END.len();
            let end = text[end..].find('\n').map_or(text.len(), |n| end + n + 1);
            (&text[..b], &text[end..])
        }
        _ => (text, ""),
    };
    let mut out = before.to_owned();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    if !out.is_empty() && !out.ends_with("\n\n") && before.len() == text.len() {
        out.push('\n');
    }
    out.push_str(BEGIN);
    out.push_str("\n[overlay_switches]\n");
    for (k, v) in saved {
        out.push_str(&format!("{k} = \"{}\"\n", v.replace(['"', '\\'], "")));
    }
    out.push_str(END);
    out.push('\n');
    out.push_str(after);
    out
}

/// Reads the saved switches of the config file; none when it has none or
/// cannot be read.
pub fn load(path: &Path) -> BTreeMap<String, String> {
    std::fs::read_to_string(path).map_or_else(|_| BTreeMap::new(), |t| parse(&t))
}

/// Merges `changes` into the config file's block and writes the file.
pub fn save_to(path: &Path, changes: &[(&str, String)]) -> std::io::Result<()> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e),
    };
    let mut saved = parse(&text);
    for (k, v) in changes {
        saved.insert((*k).to_owned(), v.clone());
    }
    let new = rewrite(&text, &saved);
    if new != text {
        std::fs::write(path, new)?;
    }
    Ok(())
}

/// [`save_to`] for the config file, logging a failure.
pub fn save(changes: &[(&str, String)]) {
    let path = config_path();
    match save_to(&path, changes) {
        Ok(()) => {
            tracing::info!(path = %path.display(), count = changes.len(), "menu settings saved")
        }
        Err(e) => tracing::warn!(path = %path.display(), error = %e, "menu settings not saved"),
    }
}

/// Gives the process the saved switches its environment lacks and returns
/// them (`name`, `value`) for the caller to log. Call first in `main`, before
/// logging starts and before any other thread runs.
pub fn apply_to_env() -> Vec<(String, String)> {
    let mut applied = Vec::new();
    for (k, v) in load(&config_path()) {
        if std::env::var_os(&k).is_none() {
            // SAFETY: called at the start of `main`, while the process has a
            // single thread.
            unsafe { std::env::set_var(&k, &v) };
            applied.push((k, v));
        }
    }
    applied
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|&(k, v)| (k.to_owned(), v.to_owned()))
            .collect()
    }

    #[test]
    fn an_empty_file_gets_just_the_block() {
        let text = rewrite("", &map(&[("MANGROVE_HUD", "full")]));
        assert_eq!(
            text,
            format!("{BEGIN}\n[overlay_switches]\nMANGROVE_HUD = \"full\"\n{END}\n")
        );
        assert_eq!(parse(&text), map(&[("MANGROVE_HUD", "full")]));
    }

    #[test]
    fn the_users_text_stays_and_the_block_is_replaced_in_place() {
        let user = "# my paths\n[paths]\ngame_dir = 'D:\\game'\n";
        let once = rewrite(user, &map(&[("MANGROVE_HUD", "full")]));
        assert!(once.starts_with(user));
        let twice = rewrite(
            &once,
            &map(&[("MANGROVE_HUD", "off"), ("MANGROVE_MVFG", "1")]),
        );
        assert!(twice.starts_with(user));
        assert_eq!(twice.matches(BEGIN).count(), 1);
        assert_eq!(
            parse(&twice),
            map(&[("MANGROVE_HUD", "off"), ("MANGROVE_MVFG", "1")])
        );
        // Text the user added after the block survives a rewrite.
        let tail = format!("{twice}[extra]\nx = 1\n");
        let third = rewrite(&tail, &map(&[("MANGROVE_HUD", "compact")]));
        assert!(third.ends_with("[extra]\nx = 1\n"));
        assert_eq!(parse(&third), map(&[("MANGROVE_HUD", "compact")]));
        // And the whole file is still valid for the real config's reader.
        let _: toml::Table = toml::from_str(&third).unwrap();
    }

    #[test]
    fn unknown_keys_and_broken_files_read_as_nothing() {
        assert!(parse("[overlay_switches]\nMANGROVE_NOT_A_SETTING = \"1\"\n").is_empty());
        assert!(parse("this is = = not toml").is_empty());
        assert!(parse("[paths]\ngame_dir = 'x'\n").is_empty());
    }

    #[test]
    fn saving_merges_with_what_was_saved_and_writes_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mangrove.toml");
        save_to(&path, &[("MANGROVE_HUD", "compact".to_owned())]).unwrap();
        save_to(
            &path,
            &[
                ("MANGROVE_MVFG", "1".to_owned()),
                ("MANGROVE_HUD", "full".to_owned()),
            ],
        )
        .unwrap();
        assert_eq!(
            load(&path),
            map(&[("MANGROVE_HUD", "full"), ("MANGROVE_MVFG", "1")])
        );
        // A restart reads them back to the values the menu showed.
        let hud = DEFS.iter().find(|d| d.env == "MANGROVE_HUD").unwrap();
        assert_eq!(
            crate::overlay::registry::parse(
                hud,
                load(&path).get("MANGROVE_HUD").map(String::as_str)
            ),
            1,
            "the removed in-frame value reads as native"
        );
        // Saving what is there changes nothing on disk.
        let before = std::fs::read(&path).unwrap();
        save_to(&path, &[("MANGROVE_MVFG", "1".to_owned())]).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), before);
    }

    #[test]
    fn a_missing_file_loads_as_nothing() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load(&dir.path().join("none.toml")).is_empty());
    }

    #[test]
    fn values_cannot_break_out_of_their_quotes() {
        let text = rewrite("", &map(&[("MANGROVE_HUD", "a\"b\\c")]));
        assert!(toml::from_str::<toml::Table>(&text).is_ok());
    }
}
