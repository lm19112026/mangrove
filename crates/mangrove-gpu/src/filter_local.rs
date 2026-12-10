//! The take's runtime-page filter asks the process before it asks Wine
//! (`MANGROVE_FILTER_LOCAL_FIRST=1`, `crate::watch`): the pure decision and
//! its counters, apart from `watch` (Windows only) so that they run in the
//! native tests.

use std::sync::atomic::{AtomicU64, Ordering};

/// Runs the filter answered without a system call, and their pages.
pub(crate) static LOCAL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Takes and clears the counters: runs, pages.
pub(crate) fn take_counts() -> [u64; 2] {
    [
        LOCAL[0].swap(0, Ordering::Relaxed),
        LOCAL[1].swap(0, Ordering::Relaxed),
    ]
}

/// Whether the pages `[first, first + n)` are one runtime pool. With
/// `local_first` what this process knows alone answers before `watched` (a
/// system call) is asked: title memory read in place (`in_place`), or pages
/// the runtime's table shows (`soft`, whole run). The truth value of the
/// in-place case is the same either way (an `||`); with the switch off the
/// pages of the table are not answered here at all (they went to
/// `VirtualQuery`, which called them the runtime's: free or reserved).
pub(crate) fn runtime_run(
    first: usize,
    n: usize,
    local_first: bool,
    in_place: impl Fn(usize, usize) -> bool,
    soft: impl Fn(usize, usize) -> bool,
    mut watched: impl FnMut(usize, usize) -> bool,
) -> bool {
    if local_first {
        if n > 0 && (in_place(first, n) || soft(first, n)) {
            if crate::refresh_cost::on() {
                LOCAL[0].fetch_add(1, Ordering::Relaxed);
                LOCAL[1].fetch_add(n as u64, Ordering::Relaxed);
            }
            return true;
        }
        watched(first, n)
    } else {
        watched(first, n) || in_place(first, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With `MANGROVE_FILTER_LOCAL_FIRST` the runs this process knows (title
    /// memory read in place, pages the table shows) are answered without a
    /// system call; unknown runs still ask, and the answers are the ones
    /// the old order gave for in-place memory.
    #[test]
    fn runtime_run_asks_what_the_process_knows_before_the_system() {
        let (in_place, soft) = (
            |f: usize, n: usize| f >= 100 && f + n <= 200,
            |f: usize, n: usize| f >= 300 && f + n <= 400,
        );
        let calls = std::cell::Cell::new(0);
        let ask = |first: usize, n: usize, local_first: bool| {
            runtime_run(first, n, local_first, in_place, soft, |f, n| {
                calls.set(calls.get() + 1);
                f >= 500 && f + n <= 600
            })
        };
        assert!(ask(120, 10, true) && ask(320, 4, true) && ask(510, 3, true));
        assert!(!ask(150, 100, true) && !ask(0, 1, true) && !ask(0, 0, true));
        // Two answered locally; asked: 510, 150..250, 0, 0..0.
        assert_eq!(calls.get(), 4);
        calls.set(0);
        // Off: the system is asked first; the table's pages are not its
        // concern (they went to `VirtualQuery`).
        assert!(ask(120, 10, false) && ask(510, 3, false));
        assert!(!ask(320, 4, false));
        assert_eq!(calls.get(), 3);
    }
}
