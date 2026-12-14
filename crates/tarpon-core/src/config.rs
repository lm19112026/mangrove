//! Where the user's files live.
//!
//! Resolution order for each value: environment variable, then the config
//! file (`TARPON_CONFIG`, else `./tarpon.toml`), then the default.
//! See `tarpon.example.toml` at the repository root.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::policy::{ensure_outside_repo, resolve as resolve_path};

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of Grand Theft Auto VI.
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data. Always outside the repository.
    pub cache_dir: PathBuf,
    /// What titles write and must keep (persistent local storage). Never
    /// inside the cache, which may be deleted at any time.
    pub data_dir: PathBuf,
    /// Other titles used to exercise platform-level code.
    pub test_titles: Vec<PathBuf>,
    /// The user's copy of AMD FidelityFX for PC (the folder with its
    /// upscaler DLL), which replaces a title's console build.
    pub fidelityfx_dir: Option<PathBuf>,
    /// The config file that was read, if any.
    pub source: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default)]
    paths: FilePaths,
    /// Written by the in-game menu (see [`crate::settings`]); read by
    /// `settings::apply_to_env`, not here.
    #[serde(default)]
    #[allow(dead_code)]
    overlay_switches: std::collections::BTreeMap<String, String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FilePaths {
    game_dir: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    data_dir: Option<PathBuf>,
    #[serde(default)]
    test_titles: Vec<PathBuf>,
    fidelityfx_dir: Option<PathBuf>,
}

impl Config {
    /// Loads configuration from the environment and the config file.
    pub fn load() -> Result<Self> {
        Self::load_from(&default_config_path(), |k| std::env::var_os(k))
    }

    fn load_from(
        default_path: &Path,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<Self> {
        let explicit = explicit_config_path(&env);
        let path = explicit.as_deref().unwrap_or(default_path);
        let (source, parsed) = match std::fs::symlink_metadata(path) {
            Err(err) if err.kind() == ErrorKind::NotFound => {
                anyhow::ensure!(
                    explicit.is_none(),
                    "TARPON_CONFIG points at {}, which does not exist",
                    path.display()
                );
                (None, FileConfig::default())
            }
            result => {
                let metadata = result.with_context(|| format!("checking {}", path.display()))?;
                // Follow links, but don't treat a dangling link as a missing optional file.
                let metadata = if metadata.is_symlink() {
                    std::fs::metadata(path)
                        .with_context(|| format!("resolving {}", path.display()))?
                } else {
                    metadata
                };
                anyhow::ensure!(
                    metadata.is_file(),
                    "{} is not a regular file",
                    path.display()
                );
                let text = std::fs::read_to_string(path)
                    .with_context(|| format!("reading {}", path.display()))?;
                let parsed: FileConfig =
                    toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
                (Some(path.to_path_buf()), parsed)
            }
        };
        Self::resolve(parsed.paths, source, env)
    }

    fn resolve(
        file: FilePaths,
        source: Option<PathBuf>,
        env: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Result<Self> {
        let env_path = |k: &str| env(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let test_titles = match env("TARPON_TEST_TITLES") {
            Some(v) if !v.is_empty() => std::env::split_paths(&v)
                .filter(|p| !p.as_os_str().is_empty())
                .collect(),
            _ => file.test_titles,
        };
        let cache_dir = env_path("TARPON_CACHE_DIR")
            .or(file.cache_dir)
            .map_or_else(|| default_dir(env_path, "cache"), Ok)?;
        let data_dir = env_path("TARPON_DATA_DIR")
            .or(file.data_dir)
            .map_or_else(|| default_dir(env_path, "data"), Ok)?;
        ensure_data_outside_cache(&data_dir, &cache_dir)?;
        Ok(Config {
            game_dir: env_path("TARPON_GAME_DIR").or(file.game_dir),
            cache_dir,
            data_dir,
            test_titles,
            fidelityfx_dir: env_path("TARPON_FIDELITYFX_DIR").or(file.fidelityfx_dir),
            source,
        })
    }

    /// Returns `<cache>/<sub>`, creating it, after checking the asset policy.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking the asset policy.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        let dir = self.data_dir.join(sub);
        ensure_data_outside_cache(&dir, &self.cache_dir)?;
        subdir(&self.data_dir, sub)
    }
}

/// Persistent title data must survive cache cleanup, so `data_dir` may not
/// be the cache directory or inside it. Both paths go through the
/// longest-existing-prefix resolver first, so symlinks and not-yet-created
/// leaf directories are handled; `starts_with` then compares components, so
/// a sibling like `cache-backup` is accepted.
fn ensure_data_outside_cache(data_dir: &Path, cache_dir: &Path) -> Result<()> {
    let resolved_data =
        resolve_path(data_dir).with_context(|| format!("resolving {}", data_dir.display()))?;
    let resolved_cache =
        resolve_path(cache_dir).with_context(|| format!("resolving {}", cache_dir.display()))?;
    // Wine can keep the caller's spelling when canonicalizing an existing path.
    // Ask the filesystem whether the ancestor at the cache depth is the cache.
    let ancestor: PathBuf = resolved_data
        .components()
        .take(resolved_cache.components().count())
        .collect();
    if resolved_data.starts_with(&resolved_cache)
        || (resolved_cache.try_exists()?
            && ancestor.try_exists()?
            && same_file::is_same_file(&ancestor, &resolved_cache)?)
    {
        anyhow::bail!(
            "data_dir {} (resolved {}) is equal to or inside cache_dir {} (resolved {}); \
             cache cleanup may delete it, so persistent title saves would be lost — \
             keep data_dir outside cache_dir",
            data_dir.display(),
            resolved_data.display(),
            cache_dir.display(),
            resolved_cache.display()
        );
    }
    Ok(())
}

/// The config file explicitly named by the environment, if any. An empty
/// `TARPON_CONFIG` means unset, like the other path variables.
fn explicit_config_path(env: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    env("TARPON_CONFIG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// `./tarpon.toml`; the pre-rename `./mangrove.toml` while only that exists.
pub fn default_config_path() -> PathBuf {
    let new = PathBuf::from("tarpon.toml");
    let old = PathBuf::from("mangrove.toml");
    if !new.exists() && old.exists() {
        old
    } else {
        new
    }
}

/// `%LOCALAPPDATA%/tarpon/<name>` (elsewhere the XDG or home cache); the
/// old `mangrove` directory is used while the new one does not exist.
fn default_dir(env_path: impl Fn(&str) -> Option<PathBuf>, name: &str) -> Result<PathBuf> {
    let base = env_path("LOCALAPPDATA")
        .or_else(|| env_path("XDG_CACHE_HOME"))
        .or_else(|| env_path("HOME").map(|home| home.join(".cache")))
        .context("cannot determine a user directory; set TARPON_CACHE_DIR and TARPON_DATA_DIR")?;
    let dir = base.join("tarpon").join(name);
    // Existing installs keep working: use the pre-rename directory until
    // the new one exists.
    let legacy = base.join("mangrove").join(name);
    if !dir.exists() && legacy.exists() {
        return Ok(legacy);
    }
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn isolated_paths(dir: &Path) -> impl Fn(&str) -> Option<OsString> {
        move |key| match key {
            "TARPON_CACHE_DIR" => Some(dir.join("cache").into_os_string()),
            "TARPON_DATA_DIR" => Some(dir.join("data").into_os_string()),
            _ => None,
        }
    }

    #[test]
    fn default_config_path_cannot_be_a_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("tarpon.toml");
        std::fs::create_dir(&path).unwrap();

        let error = Config::load_from(&path, |_| None).unwrap_err().to_string();
        assert!(error.contains("tarpon.toml"), "{error}");
        assert!(error.contains("not a regular file"), "{error}");
    }

    #[test]
    fn default_user_directories_skip_empty_environment_values() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let xdg = tmp.path().join("xdg");
        for (xdg_env, expected_root) in [
            (OsString::new(), home.join(".cache")),
            (xdg.clone().into_os_string(), xdg),
        ] {
            let env = |key: &str| match key {
                "LOCALAPPDATA" => Some(OsString::new()),
                "XDG_CACHE_HOME" => Some(xdg_env.clone()),
                "HOME" => Some(home.clone().into_os_string()),
                _ => None,
            };
            let cfg = Config::load_from(&tmp.path().join("tarpon.toml"), env).unwrap();
            assert_eq!(cfg.cache_dir, expected_root.join("tarpon").join("cache"));
            assert_eq!(cfg.data_dir, expected_root.join("tarpon").join("data"));
        }
    }

    #[test]
    fn missing_default_user_directory_is_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let env = |key: &str| match key {
            "HOME" | "LOCALAPPDATA" | "XDG_CACHE_HOME" => Some(OsString::new()),
            _ => None,
        };
        let error = Config::load_from(&tmp.path().join("tarpon.toml"), env)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("cannot determine a user directory"),
            "{error}"
        );
    }

    #[test]
    fn explicit_config_path_cannot_be_a_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("custom.toml");
        std::fs::create_dir(&path).unwrap();
        let env = |k: &str| (k == "TARPON_CONFIG").then(|| path.clone().into_os_string());

        let error = Config::load_from(&tmp.path().join("tarpon.toml"), env)
            .unwrap_err()
            .to_string();
        assert!(error.contains("custom.toml"), "{error}");
        assert!(error.contains("not a regular file"), "{error}");
    }

    #[test]
    fn missing_default_config_is_optional() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("tarpon.toml");
        let cfg = Config::load_from(&path, isolated_paths(tmp.path())).unwrap();
        assert!(cfg.source.is_none());
    }

    #[test]
    fn missing_explicit_config_does_not_fall_back_to_default() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("custom.toml");
        let default = tmp.path().join("tarpon.toml");
        std::fs::write(&default, "[paths]\n").unwrap();
        let env = |k: &str| (k == "TARPON_CONFIG").then(|| path.clone().into_os_string());

        let error = Config::load_from(&default, env).unwrap_err().to_string();
        assert!(
            error.contains("TARPON_CONFIG") && error.contains("custom.toml"),
            "{error}"
        );
        assert!(error.contains("does not exist"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn default_config_can_link_to_a_regular_file() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("tarpon.toml");
        std::fs::write(
            tmp.path().join("shared.toml"),
            "[paths]\ngame_dir = 'my-game'\n",
        )
        .unwrap();
        std::os::unix::fs::symlink("shared.toml", &path).unwrap();

        let cfg = Config::load_from(&path, isolated_paths(tmp.path())).unwrap();
        assert_eq!(cfg.source, Some(path));
        assert_eq!(cfg.game_dir, Some(PathBuf::from("my-game")));
    }

    #[cfg(unix)]
    #[test]
    fn dangling_default_config_link_is_not_treated_as_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("tarpon.toml");
        std::os::unix::fs::symlink("missing.toml", &path).unwrap();

        let error = Config::load_from(&path, |_| None).unwrap_err().to_string();
        assert!(
            error.contains("resolving") && error.contains("tarpon.toml"),
            "{error}"
        );
    }

    #[test]
    fn environment_overrides_file() {
        let tmp = tempfile::tempdir().unwrap();
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            cache_dir: Some("cache-from-file".into()),
            data_dir: Some(tmp.path().join("data")),
            ..Default::default()
        };
        let env = |k: &str| (k == "TARPON_GAME_DIR").then(|| OsString::from("from-env"));
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-env"));
        assert_eq!(cfg.cache_dir, PathBuf::from("cache-from-file"));
    }

    #[test]
    fn empty_env_values_are_ignored() {
        let tmp = tempfile::tempdir().unwrap();
        let defaults = isolated_paths(tmp.path());
        let file = FilePaths {
            game_dir: Some("from-file".into()),
            ..Default::default()
        };
        let env = |k: &str| {
            (k == "TARPON_GAME_DIR")
                .then(OsString::new)
                .or_else(|| defaults(k))
        };
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.game_dir.unwrap(), PathBuf::from("from-file"));
    }

    #[test]
    fn empty_test_titles_env_is_ignored() {
        let tmp = tempfile::tempdir().unwrap();
        let defaults = isolated_paths(tmp.path());
        let file = FilePaths {
            test_titles: vec!["from-file".into()],
            ..Default::default()
        };
        let env = |k: &str| {
            (k == "TARPON_TEST_TITLES")
                .then(OsString::new)
                .or_else(|| defaults(k))
        };
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(cfg.test_titles, vec![PathBuf::from("from-file")]);
    }

    #[test]
    fn test_titles_env_splits_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let defaults = isolated_paths(tmp.path());
        let value = std::env::join_paths(["first", "second"]).unwrap();
        let file = FilePaths::default();
        let env = |k: &str| {
            (k == "TARPON_TEST_TITLES")
                .then(|| value.clone())
                .or_else(|| defaults(k))
        };
        let cfg = Config::resolve(file, None, env).unwrap();
        assert_eq!(
            cfg.test_titles,
            vec![PathBuf::from("first"), PathBuf::from("second")]
        );
    }

    #[test]
    fn empty_config_env_is_ignored() {
        let empty = |k: &str| (k == "TARPON_CONFIG").then(OsString::new);
        assert_eq!(explicit_config_path(empty), None);
        let set = |k: &str| (k == "TARPON_CONFIG").then(|| OsString::from("custom.toml"));
        assert_eq!(
            explicit_config_path(set),
            Some(PathBuf::from("custom.toml"))
        );
    }

    #[test]
    fn example_config_parses() {
        let text = include_str!("../../../tarpon.example.toml");
        let parsed: FileConfig = toml::from_str(text).unwrap();
        assert!(parsed.paths.game_dir.is_some());
    }

    #[test]
    fn cache_inside_repo_is_refused() {
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("cache");
        let cfg = Config {
            cache_dir: inside,
            ..Default::default()
        };
        assert!(cfg.cache_subdir("x").is_err());
    }

    #[test]
    fn data_inside_repo_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let inside = Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let cfg = Config {
            cache_dir: tmp.path().join("cache"),
            data_dir: inside,
            ..Default::default()
        };
        let err = cfg.data_subdir("x").unwrap_err();
        assert!(err.downcast_ref::<crate::PolicyError>().is_some(), "{err}");
    }

    #[test]
    fn persistent_data_stays_outside_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = tmp.path().join("cache");
        let data = tmp.path().join("data");
        std::fs::create_dir_all(&cache).unwrap();
        std::fs::create_dir_all(&data).unwrap();

        let resolve_with = |cache_dir: PathBuf, data_dir: PathBuf| {
            Config::resolve(
                FilePaths {
                    cache_dir: Some(cache_dir),
                    data_dir: Some(data_dir),
                    ..Default::default()
                },
                None,
                |_: &str| None,
            )
        };

        // Equal roots are rejected.
        assert!(resolve_with(cache.clone(), cache.clone()).is_err());

        // A data_dir nested inside cache_dir is rejected, and the error names both paths.
        let nested = cache.join("saves");
        let err = resolve_with(cache.clone(), nested.clone()).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(&cache.display().to_string()), "{msg}");
        assert!(msg.contains(&nested.display().to_string()), "{msg}");

        // A symlink alias pointing into the cache is rejected, even behind `missing/..`.
        #[cfg(unix)]
        {
            let alias = tmp.path().join("alias");
            std::os::unix::fs::symlink(&cache, &alias).unwrap();
            assert!(resolve_with(cache.clone(), alias).is_err());
            let via_parent = tmp
                .path()
                .join("missing")
                .join("..")
                .join("alias")
                .join("saves");
            assert!(resolve_with(cache.clone(), via_parent.clone()).is_err());
            let cache_via_parent = tmp.path().join("missing").join("..").join("alias");
            assert!(resolve_with(cache_via_parent, cache.join("saves")).is_err());
        }

        // On case-insensitive volumes, differently cased roots that did not exist at
        // resolve time are still caught before `data_subdir` creates persistent storage.
        let probe_upper = tmp.path().join("CaseProbe");
        std::fs::create_dir(&probe_upper).unwrap();
        if tmp.path().join("caseprobe").exists() {
            let new_cache = tmp.path().join("NewCache");
            let new_data = tmp.path().join("newcache");
            let cfg = resolve_with(new_cache.clone(), new_data).unwrap();
            cfg.cache_subdir("shaders").unwrap();
            assert!(cfg.data_subdir("saves").is_err());
            assert!(!new_cache.join("saves").exists());
        } else {
            let lower = tmp.path().join("caseprobe");
            std::fs::create_dir(&lower).unwrap();
            let cfg = resolve_with(probe_upper, lower.clone()).unwrap();
            assert_eq!(cfg.data_subdir("saves").unwrap(), lower.join("saves"));
        }

        // If cache_dir lives inside data_dir, a data_subdir landing inside cache_dir is rejected.
        let nested_cache = data.join("00000000");
        let cfg = resolve_with(nested_cache.clone(), data.clone()).unwrap();
        assert!(cfg.data_subdir("00000000/storage").is_err());
        assert!(!nested_cache.join("storage").exists());

        // Sibling directories are accepted, even one named like the cache.
        assert!(resolve_with(cache.clone(), data.clone()).is_ok());
        let sibling = tmp.path().join("cache-backup");
        assert!(resolve_with(cache.clone(), sibling).is_ok());
    }
}
