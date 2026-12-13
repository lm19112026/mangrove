//! The threadgroup-size hint (`MANGROVE_TG_HINT`, off by default).
//!
//! Compute pipelines are made without `maxTotalThreadsPerThreadgroup`, so
//! Metal's compiler budgets registers for 1024 threads and spills. A shader
//! knows its threadgroup size (DXIL `numthreads`, in the converter's
//! reflection): the hint tells Metal, and says when the size is a whole
//! number of SIMD groups.
//!
//! `MANGROVE_TG_HINT=1` sets it; `check` only logs, once per pipeline, what
//! it would set and changes nothing; anything else is off.

use std::sync::OnceLock;

/// What the switch says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Off,
    On,
    Check,
}

/// The SIMD width the multiple-of-width flag is judged against (Apple GPUs).
pub const SIMD_WIDTH: u32 = 32;

/// The most threads Metal takes in a threadgroup.
pub const MAX_THREADS: u64 = 1024;

/// A threadgroup-size hint for one pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hint {
    /// `maxTotalThreadsPerThreadgroup`: x * y * z.
    pub max_threads: u32,
    /// `threadGroupSizeIsMultipleOfThreadExecutionWidth`.
    pub multiple_of_width: bool,
}

/// The mode `value` (the switch's text, if set) names.
pub fn parse(value: Option<&str>) -> Mode {
    match value {
        Some("1") => Mode::On,
        Some("check") => Mode::Check,
        _ => Mode::Off,
    }
}

/// The run's mode (`MANGROVE_TG_HINT`), read once.
pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        combine(
            std::env::var("MANGROVE_TG_HINT").ok().as_deref(),
            std::env::var("MANGROVE_REG_BUDGET").ok().as_deref(),
        )
    })
}

/// `MANGROVE_REG_BUDGET=check|1` (off by default) is the register-budget
/// switch for converted pipelines: it asks for the same thing as
/// `MANGROVE_TG_HINT`, the pipeline's own threadgroup size as
/// `maxTotalThreadsPerThreadgroup`. Metal budgets registers per thread for
/// the largest group a pipeline may be dispatched with (1024 without the
/// hint), so a shader of 64 threads that spills at 1024 gets sixteen times
/// the registers. A group can never be given less than the shader's own
/// `numthreads`, so that size is the smallest budget there is. The older
/// switch wins where both are set.
pub fn combine(hint: Option<&str>, budget: Option<&str>) -> Mode {
    match parse(hint) {
        Mode::Off => parse(budget),
        m => m,
    }
}

/// Pipelines (by a piece of their label, a shader digest) left without the
/// hint: `MANGROVE_REG_BUDGET_SKIP=<digest>,<digest>` (a shader that runs
/// slower with it).
pub fn skipped(label: &str) -> bool {
    static SKIP: OnceLock<Vec<String>> = OnceLock::new();
    SKIP.get_or_init(|| {
        std::env::var("MANGROVE_REG_BUDGET_SKIP")
            .map(|v| {
                v.split(',')
                    .map(|d| d.trim().to_string())
                    .filter(|d| !d.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    })
    .iter()
    .any(|d| label.contains(d.as_str()))
}

/// The hint for a shader of `threads` (x, y, z), or `None` when the size is
/// empty or past what Metal takes (a pipeline is then made as ever).
pub fn hint_for(threads: [u64; 3]) -> Option<Hint> {
    let total = threads[0]
        .checked_mul(threads[1])
        .and_then(|n| n.checked_mul(threads[2]))?;
    if total == 0 || total > MAX_THREADS {
        return None;
    }
    let max_threads = total as u32;
    Some(Hint {
        max_threads,
        multiple_of_width: max_threads.is_multiple_of(SIMD_WIDTH),
    })
}

/// What to set on the pipeline of `label` with `threads` under `mode`: the
/// hint with the switch on; nothing with it off; with `check` nothing too,
/// after saying (to stderr) what it would set.
pub fn plan(mode: Mode, label: &str, threads: Option<[u64; 3]>) -> Option<Hint> {
    if mode == Mode::Off {
        return None;
    }
    let hint = threads.and_then(hint_for);
    if mode != Mode::Check && skipped(label) {
        return None;
    }
    if mode == Mode::Check {
        match (threads, hint) {
            (Some(t), Some(h)) => eprintln!(
                "mangrove: tg-hint check: {label} threads {}x{}x{} would set max {} multiple-of-width {}",
                t[0], t[1], t[2], h.max_threads, h.multiple_of_width
            ),
            (Some(t), None) => eprintln!(
                "mangrove: tg-hint check: {label} threads {}x{}x{} would set nothing (out of range)",
                t[0], t[1], t[2]
            ),
            (None, _) => {
                eprintln!("mangrove: tg-hint check: {label} has no known threadgroup size")
            }
        }
        return None;
    }
    hint
}

/// [`plan`] under the run's mode.
pub fn plan_run(label: &str, threads: Option<[u64; 3]>) -> Option<Hint> {
    plan(mode(), label, threads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_one_or_check() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("")), Mode::Off);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some("check")), Mode::Check);
    }

    #[test]
    fn the_size_is_the_product_and_the_flag_a_whole_simd_group() {
        let h = hint_for([8, 8, 1]).unwrap();
        assert_eq!((h.max_threads, h.multiple_of_width), (64, true));
        let h = hint_for([4, 4, 4]).unwrap();
        assert_eq!((h.max_threads, h.multiple_of_width), (64, true));
        let h = hint_for([1, 1, 1]).unwrap();
        assert_eq!((h.max_threads, h.multiple_of_width), (1, false));
        let h = hint_for([48, 1, 1]).unwrap();
        assert_eq!((h.max_threads, h.multiple_of_width), (48, false));
        let h = hint_for([1024, 1, 1]).unwrap();
        assert_eq!((h.max_threads, h.multiple_of_width), (1024, true));
    }

    #[test]
    fn an_empty_or_oversized_group_gets_no_hint() {
        assert_eq!(hint_for([0, 8, 8]), None);
        assert_eq!(hint_for([32, 32, 2]), None);
        assert_eq!(hint_for([u64::MAX, 2, 1]), None);
    }

    #[test]
    fn the_register_budget_switch_asks_for_the_hint() {
        assert_eq!(combine(None, None), Mode::Off);
        assert_eq!(combine(None, Some("1")), Mode::On);
        assert_eq!(combine(None, Some("check")), Mode::Check);
        assert_eq!(combine(Some("check"), Some("1")), Mode::Check);
        assert_eq!(combine(Some("0"), Some("1")), Mode::On);
    }

    #[test]
    fn only_the_switch_on_sets_anything() {
        let t = Some([8, 8, 1]);
        assert_eq!(plan(Mode::Off, "x", t), None);
        assert_eq!(plan(Mode::Check, "x", t), None);
        assert_eq!(plan(Mode::On, "x", t).map(|h| h.max_threads), Some(64));
        assert_eq!(plan(Mode::On, "x", None), None);
    }
}
