//! `MANGROVE_THREAD_QOS=<role=class,...>` (off by default, D5 / P-A3): the
//! class of the title's render and submit threads, by role, set the first
//! time the thread enters our code (where `title_priority` looks at it).
//!
//! A QoS class cannot be given to a Wine thread: the wineserver sets each
//! thread's Mach policies, after which `pthread_set_qos_class_self_np` fails
//! (`cores.rs`). What Wine maps is the Windows priority, and that is what the
//! class names stand for:
//!
//! | class | Windows priority |
//! |---|---|
//! | `user-interactive` | `TIME_CRITICAL` (15, a fixed Mach priority) |
//! | `user-initiated` | `HIGHEST` (2: keeps the fastest cores' speed under load) |
//! | `default` | `NORMAL` (0) |
//! | `utility` | `BELOW_NORMAL` (-1) |
//! | `background` | `LOWEST` (-2) |
//!
//! The roles are the ones of `MANGROVE_TITLE_PRIORITY_ROLES` (`main`: the
//! title's first thread; `present`: the thread that calls Present; `other`:
//! every other title thread that enters our code, the recording and job
//! threads); a single thread is named by its start address as the thread
//! census shows it (`@7ff61234` or `title-7ff61234`, from
//! `MANGROVE_THREAD_CENSUS=1`/`MANGROVE_THREAD_NAMES=1`) and beats its role;
//! `keep` leaves a role or thread as the title set it. Example:
//! `MANGROVE_THREAD_QOS=present=user-interactive,other=user-initiated,@7ff61234=keep`.
//!
//! The value is not limited by `title_priority`'s budget of raised threads,
//! and wins over `MANGROVE_TITLE_PRIORITY` for a thread it names: promote one
//! role at a time and measure after each (B-run: 13 raised threads ran 130 ms
//! instead of 111). Our own threads (`mangrove-*`) are never touched. Each
//! thread set is logged once.
#![allow(dead_code)]

use std::sync::OnceLock;

use crate::title_priority::Role;

/// A class, as `pthread_set_qos_class_np` names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    UserInteractive,
    UserInitiated,
    Default,
    Utility,
    Background,
}

impl Class {
    pub fn parse(word: &str) -> Option<Class> {
        Some(match word.trim() {
            "user-interactive" | "interactive" => Class::UserInteractive,
            "user-initiated" | "initiated" => Class::UserInitiated,
            "default" => Class::Default,
            "utility" => Class::Utility,
            "background" => Class::Background,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Class::UserInteractive => "user-interactive",
            Class::UserInitiated => "user-initiated",
            Class::Default => "default",
            Class::Utility => "utility",
            Class::Background => "background",
        }
    }

    /// The Windows thread priority Wine maps to it.
    pub fn priority(self) -> i32 {
        match self {
            Class::UserInteractive => 15,
            Class::UserInitiated => 2,
            Class::Default => 0,
            Class::Utility => -1,
            Class::Background => -2,
        }
    }
}

/// What the value says: per role and per thread (by start address) a class,
/// or `None` for `keep`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Spec {
    roles: Vec<(Role, Option<Class>)>,
    threads: Vec<(u64, Option<Class>)>,
}

impl Spec {
    /// The entries of `text` and what could not be read of it (each such
    /// entry is skipped).
    pub fn parse(text: &str) -> (Spec, Vec<String>) {
        let mut spec = Spec::default();
        let mut problems = Vec::new();
        for entry in text.split(',').map(str::trim).filter(|e| !e.is_empty()) {
            let Some((key, value)) = entry.split_once('=') else {
                problems.push(format!("{entry:?}: not role=class"));
                continue;
            };
            let class = match value.trim() {
                "keep" => None,
                v => match Class::parse(v) {
                    Some(c) => Some(c),
                    None => {
                        problems.push(format!("{entry:?}: unknown class {v:?}"));
                        continue;
                    }
                },
            };
            let key = key.trim();
            match key {
                "main" => spec.roles.push((Role::Main, class)),
                "present" => spec.roles.push((Role::Present, class)),
                "other" => spec.roles.push((Role::Other, class)),
                _ => {
                    let hex = key
                        .strip_prefix('@')
                        .or_else(|| key.strip_prefix("title-"))
                        .map(|h| h.trim_start_matches("0x"));
                    match hex.and_then(|h| u64::from_str_radix(h, 16).ok()) {
                        Some(start) => spec.threads.push((start, class)),
                        None => problems.push(format!("{entry:?}: unknown role or thread")),
                    }
                }
            }
        }
        (spec, problems)
    }

    pub fn is_empty(&self) -> bool {
        self.roles.is_empty() && self.threads.is_empty()
    }

    /// What the spec says for a thread of `role` that started at `start`:
    /// `None` where it names neither, `Some(None)` for `keep`.
    pub fn target(&self, role: Role, start: u64) -> Option<Option<Class>> {
        if start != 0
            && let Some(&(_, c)) = self.threads.iter().find(|(s, _)| *s == start)
        {
            return Some(c);
        }
        self.roles.iter().find(|(r, _)| *r == role).map(|&(_, c)| c)
    }
}

/// The spec of `MANGROVE_THREAD_QOS`, read once (problems are logged then).
pub(crate) fn spec() -> &'static Spec {
    #[cfg(test)]
    if let Some(s) = TEST_SPEC.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        // Leaked: a test's own settings live for the process.
        return Box::leak(Box::new(s.clone()));
    }
    static SPEC: OnceLock<Spec> = OnceLock::new();
    SPEC.get_or_init(|| {
        let Ok(text) = std::env::var("MANGROVE_THREAD_QOS") else {
            return Spec::default();
        };
        let (spec, problems) = Spec::parse(&text);
        for p in problems {
            tracing::warn!("MANGROVE_THREAD_QOS: {p}");
        }
        if !spec.is_empty() {
            tracing::info!(?spec, "MANGROVE_THREAD_QOS: title threads' classes by role");
        }
        spec
    })
}

/// A test's own spec, in place of the environment's.
#[cfg(test)]
pub(crate) static TEST_SPEC: std::sync::Mutex<Option<Spec>> = std::sync::Mutex::new(None);

/// Whether the switch names anything.
#[inline]
pub(crate) fn enabled() -> bool {
    !spec().is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_map_to_wine_priorities() {
        let all = [
            ("user-interactive", 15),
            ("user-initiated", 2),
            ("default", 0),
            ("utility", -1),
            ("background", -2),
        ];
        for (name, priority) in all {
            let c = Class::parse(name).unwrap();
            assert_eq!(c.name(), name);
            assert_eq!(c.priority(), priority, "{name}");
        }
        assert_eq!(Class::parse("interactive"), Some(Class::UserInteractive));
        assert_eq!(Class::parse("realtime"), None);
    }

    #[test]
    fn a_value_is_read_entry_by_entry() {
        let (spec, problems) = Spec::parse(
            "present=user-interactive, other=user-initiated,main=keep,@7ff61234=utility,title-0xabc=keep,bogus,other2=default,x=nonsense,@zz=default,",
        );
        assert_eq!(spec.roles.len(), 3);
        assert_eq!(spec.threads.len(), 2);
        assert_eq!(problems.len(), 4, "{problems:?}");
        assert!(problems[0].contains("not role=class"));
        assert!(problems.iter().any(|p| p.contains("unknown class")));
        assert!(
            problems
                .iter()
                .any(|p| p.contains("unknown role or thread"))
        );
        assert!(Spec::parse("").0.is_empty());
    }

    #[test]
    fn a_thread_beats_its_role_and_keep_is_an_answer() {
        let (spec, _) = Spec::parse(
            "present=user-interactive,other=user-initiated,main=keep,@7ff61234=background",
        );
        // A role's own class.
        assert_eq!(
            spec.target(Role::Present, 1),
            Some(Some(Class::UserInteractive))
        );
        assert_eq!(
            spec.target(Role::Other, 1),
            Some(Some(Class::UserInitiated))
        );
        // `keep`: named, nothing to set.
        assert_eq!(spec.target(Role::Main, 1), Some(None));
        // The thread's own entry wins, whatever its role.
        assert_eq!(
            spec.target(Role::Other, 0x7ff6_1234),
            Some(Some(Class::Background))
        );
        assert_eq!(
            spec.target(Role::Present, 0x7ff6_1234),
            Some(Some(Class::Background))
        );
        // No start known: no thread match.
        assert_eq!(
            spec.target(Role::Other, 0),
            Some(Some(Class::UserInitiated))
        );
        // A role the value does not name.
        let (only, _) = Spec::parse("present=default");
        assert_eq!(only.target(Role::Other, 5), None);
        assert_eq!(Spec::default().target(Role::Main, 5), None);
    }
}
