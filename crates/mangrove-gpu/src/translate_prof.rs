//! Where the deferred translation spends its time, by call kind
//! (`MANGROVE_TRANSLATE_PROFILE=1`, off by default): every command the
//! translation threads replay (`list::defer::replay`) is timed by the title
//! method it stands for (`list::defer::NAMES`, the watchdog's report), with
//! its count and summed nanoseconds, and one line follows the frame report
//! with the ms per frame of each kind and of the whole. The eight
//! `mangrove-translate-*` threads' 107 ms a frame (mt781) are what the line
//! breaks down; D9's steps 2 and 3 start with the kinds at its top.
//!
//! Every timed command reads the clock twice; the line says what that costs.
//! The kinds are counted where they are translated, whether a pool thread or
//! the list's own thread runs the translation ([`crate::list::defer::settle`]).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::time::Instant;

use super::list::defer::NAMES;

const PARTS: usize = NAMES.len();

/// The switch's test override: unset, on, off.
static TEST: AtomicU8 = AtomicU8::new(0);

/// Whether the commands are timed.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    match TEST.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => *ON.get_or_init(|| crate::switch::on("MANGROVE_TRANSLATE_PROFILE")),
    }
}

/// Runs `f` with the switch on or off, whatever the environment says (the
/// tests' way to see both).
#[cfg(test)]
pub(crate) fn with<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            TEST.store(self.0, Ordering::Relaxed);
        }
    }
    let _restore = Restore(TEST.swap(u8::from(!enabled) + 1, Ordering::Relaxed));
    f()
}

/// A command's translation, timed until dropped (nothing where [`on`] is
/// off).
pub(crate) struct Timer(Option<(u8, Instant)>);

#[inline]
pub(crate) fn time(code: u8) -> Timer {
    Timer(on().then(|| (code, Instant::now())))
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some((code, started)) = self.0 {
            NS[code as usize].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            COUNT[code as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
}

static NS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static COUNT: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];

/// What two reads of the clock cost, in ns (measured once).
fn clock_ns() -> f64 {
    static NS: OnceLock<f64> = OnceLock::new();
    *NS.get_or_init(|| {
        let started = Instant::now();
        let mut last = started;
        for _ in 0..10_000 {
            last = std::hint::black_box(Instant::now());
        }
        (last - started).as_nanos() as f64 / 10_000.0 * 2.0
    })
}

/// The line of the translated commands since the last, per `frames`
/// frames, or `None` where nothing was timed.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !on() {
        return None;
    }
    let mut parts = Vec::new();
    let (mut timed_ns, mut timed_count) = (0u64, 0u64);
    for (i, name) in NAMES.iter().enumerate() {
        let ns = NS[i].swap(0, Ordering::Relaxed);
        let n = COUNT[i].swap(0, Ordering::Relaxed);
        timed_ns += ns;
        timed_count += n;
        if n > 0 {
            parts.push(format!(
                "{name} {:.2} ({:.0}, {:.2} us each)",
                ns as f64 / 1e6 / frames,
                n as f64 / frames,
                ns as f64 / 1e3 / n as f64
            ));
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(format!(
        "mangrove-gpu: deferred translation by call kind, ms per frame (count, us each; MANGROVE_TRANSLATE_PROFILE): {}; the total {:.2} ms per frame over {:.0} calls; the clock read twice costs {:.0} ns, {:.2} ms per frame of it",
        parts.join(", "),
        timed_ns as f64 / 1e6 / frames,
        timed_count as f64 / frames,
        clock_ns(),
        timed_count as f64 * clock_ns() / 1e6 / frames
    ))
}

/// The frame report's line, per frame over `frames` frames.
pub(crate) fn log(frames: f64) {
    if let Some(line) = line(frames) {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The timers count by their kind and the line names them; with the
    /// switch off the timers count nothing; the totals are the kinds' sums.
    #[test]
    fn the_line_names_the_kinds_that_were_translated() {
        with(true, || {
            // Two DrawInstanced (code 0) and one Dispatch (code 2).
            drop(time(0));
            drop(time(0));
            drop(time(2));
            let line = line(1.0).expect("a line where commands were timed");
            assert!(line.contains("DrawInstanced"), "{line}");
            assert!(line.contains("Dispatch"), "{line}");
            assert!(!line.contains("SetPipelineState"), "{line}");
            assert!(line.contains("over 3 calls"), "{line}");
            assert!(line.contains("the total"), "{line}");
        });
        // With the switch off the timers count nothing, and nothing is
        // timed: no line.
        with(false, || {
            drop(time(0));
            drop(time(0));
            drop(time(2));
            assert!(line(1.0).is_none());
        });
        // And on again: only what is timed now is counted (the line took
        // the earlier ones).
        with(true, || {
            drop(time(0));
            let line = line(1.0).expect("a line again");
            assert!(line.contains("DrawInstanced"), "{line}");
            assert!(line.contains("over 1 calls"), "{line}");
            assert!(!line.contains("Dispatch"), "{line}");
        });
    }
}
