//! Guard pass without the guard lock for pages already guarded
//! (`MANGROVE_GUARD_FAST=1`, off by default).
//!
//! A copy's refresh takes the process's guard lock to commit pages that
//! are read-only and quiet already (no `VirtualProtect` to make), and the
//! lock set the pace of the refreshes: in the intro's steady world, for
//! 5.7 ms a frame every refresh thread was waiting at it. With the switch, a copy whose
//! whole changed pages all read `READY` here commits them without the lock:
//! under its own changed lock (and its saved bytes'), each page whose word
//! is still the word read before is cleared; a page whose word moved stays
//! changed and goes the locked way in the same call.
//!
//! The word: bit 0 `READY` (the page is guarded, not being guarded, opened
//! or written by the kernel, and every page showing the same memory is
//! guarded too), bits 1-31 an epoch that only grows. The epoch is 31 bits
//! and wraps; a wrap could only bite if one page changed 2^31 times between
//! a commit's two reads of its word, which are microseconds apart. `READY` is set only
//! under the guard lock, where the guard pass found the page so; every
//! change that can break it clears `READY` and moves the epoch, under the
//! guard lock, before anything else touches the page (`crate::watch`). The
//! fault handler opens a page (clearing its word) before it marks the page
//! changed in the copies holding it, under each copy's changed lock: so the
//! fast commit either sees the new word and leaves the page changed, or
//! clears it before the fault marks it again.
//!
//! `MANGROVE_GUARD_FAST_CHECK=1` compares, after the copy, each page
//! committed fast that is still guarded and clean with title memory, under
//! the guard lock (mismatches must be 0). `MANGROVE_GUARD_FAST_SHADOW=1`
//! checks, under the guard lock, that a page committed fast whose word has
//! not moved is one the locked pass would have found guarded already
//! (disagreements must be 0). Unset, nothing changes; a once-line names the
//! switches, a frame report line counts.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};

/// The switches: (G on, check, shadow).
fn switches() -> (bool, bool, bool) {
    static ON: OnceLock<(bool, bool, bool)> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MANGROVE_GUARD_FAST");
        let check = on && crate::switch::on("MANGROVE_GUARD_FAST_CHECK");
        let shadow = on && crate::switch::on("MANGROVE_GUARD_FAST_SHADOW");
        if on {
            tracing::info!(
                check,
                shadow,
                "pages already guarded are committed without the guard lock (MANGROVE_GUARD_FAST=1; checked: {check}, shadowed: {shadow})"
            );
        }
        (on, check, shadow)
    })
}

/// Whether G is on (`MANGROVE_GUARD_FAST=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    switches().0
}

/// Whether pages committed fast are compared after the copy.
pub(crate) fn check_on() -> bool {
    switches().1
}

/// Whether pages committed fast are checked against the locked pass.
pub(crate) fn shadow_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_SHADOW.with(std::cell::Cell::get) {
        return on;
    }
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    switches().2
}

#[cfg(test)]
thread_local! {
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_SHADOW: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Turns the shadow check alone on or off for this test thread, over
/// [`set_for_test`] (`None`: as G is). The shadow check takes the guard lock,
/// so a test that commits fast while another thread holds it turns it off.
#[cfg(test)]
pub(crate) fn set_shadow_for_test(on: Option<bool>) {
    TEST_SHADOW.with(|c| c.set(on));
}

/// Turns G (and its shadow) on or off for this test thread (`None`: from the
/// environment).
#[cfg(test)]
pub(crate) fn set_for_test(on: Option<bool>) {
    TEST_ON.with(|c| c.set(on));
}

// ---------------------------------------------------------------- the words

/// Pages per leaf of the word table (64 KiB guard pages: a leaf covers 4 GiB).
const LEAF: usize = 1 << 16;
/// The table's leaves, by page number / [`LEAF`] (48-bit addresses).
static TOP: [AtomicPtr<AtomicU32>; 1 << 16] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; 1 << 16];
/// The `READY` bit of a word.
pub(crate) const READY: u32 = 1;
/// Leaves allocated: the table's memory is this x 256 KiB.
static LEAVES: AtomicU64 = AtomicU64::new(0);

fn leaf(page: usize, create: bool) -> Option<&'static [AtomicU32]> {
    let top = TOP.get(page / LEAF)?;
    let mut p = top.load(Ordering::Acquire);
    if p.is_null() {
        if !create {
            return None;
        }
        let fresh: Box<[AtomicU32]> = (0..LEAF).map(|_| AtomicU32::new(0)).collect();
        let fresh = Box::into_raw(fresh).cast::<AtomicU32>();
        match top.compare_exchange(
            std::ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                LEAVES.fetch_add(1, Ordering::Relaxed);
                p = fresh;
            }
            Err(other) => {
                // SAFETY: ours, never published: it goes back as it was made.
                drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(fresh, LEAF)) });
                p = other;
            }
        }
    }
    // SAFETY: a published leaf of `LEAF` words, never freed.
    Some(unsafe { std::slice::from_raw_parts(p, LEAF) })
}

/// Page `page`'s word (0 when it never was `READY`).
pub(crate) fn word(page: usize) -> u32 {
    leaf(page, false).map_or(0, |l| l[page % LEAF].load(Ordering::Acquire))
}

/// Page `page` may no longer be `READY` (under the guard lock): clears the
/// bit and moves the epoch.
pub(crate) fn unready(page: usize) {
    if let Some(l) = leaf(page, false) {
        let _ = l[page % LEAF].fetch_update(Ordering::AcqRel, Ordering::Acquire, |w| {
            Some((w & !READY).wrapping_add(2))
        });
    }
}

/// Page `page` is `READY` (under the guard lock, where the guard pass found
/// it so).
pub(crate) fn ready(page: usize) {
    if let Some(l) = leaf(page, true) {
        l[page % LEAF].fetch_or(READY, Ordering::AcqRel);
    }
}

// ---------------------------------------------------------------- the counts

#[derive(Clone, Copy)]
pub(crate) enum Count {
    /// Copies whose whole changed pages were all `READY`: committed fast.
    Fast = 0,
    /// Pages so committed.
    FastPages = 1,
    /// Pages whose word moved between the reads: left to the locked way.
    Raced = 2,
    /// Copies with a page not `READY`: the locked way.
    Locked = 3,
    /// Pages checked against the locked pass ([`shadow_on`]), and those it
    /// would not have found guarded already: must be 0.
    Shadowed = 4,
    Disagreed = 5,
    /// Pages compared with title memory after the copy ([`check_on`]), and
    /// those that differ: must be 0.
    Compared = 6,
    Mismatches = 7,
}

const COUNTS: usize = 8;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn count(what: Count, n: u64) {
    if n > 0 {
        COUNT[what as usize].fetch_add(n, Ordering::Relaxed);
        #[cfg(test)]
        TEST_COUNT.with(|c| c[what as usize].set(c[what as usize].get() + n));
    }
}

#[cfg(test)]
thread_local! {
    static TEST_COUNT: [std::cell::Cell<u64>; COUNTS] = const { [const { std::cell::Cell::new(0) }; COUNTS] };
}

/// A count since this test thread started.
#[cfg(test)]
pub(crate) fn counted(what: Count) -> u64 {
    TEST_COUNT.with(|c| c[what as usize].get())
}

/// A page committed fast differs from title memory: logged, the first ten.
pub(crate) fn mismatch(page: usize, at: usize) {
    count(Count::Mismatches, 1);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 10 {
        tracing::warn!(
            page = format_args!("{page:#x}"),
            at = format_args!("{at:#x}"),
            "a page committed without the guard lock differs from title memory while guarded and clean (MANGROVE_GUARD_FAST_CHECK)"
        );
    }
}

/// The frame report's line over `frames` frames.
pub(crate) fn log(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    // Raced pages, disagreements and mismatches are rare: whole counts over
    // the report, so that one is never rounded away in a per-frame figure.
    let n: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed));
    let c = |w: Count| n[w as usize] as f64 / frames;
    tracing::info!(
        "guard pass without the lock per frame: {:.0} copies committed fast ({:.0} pages; {} pages raced to the locked way in the report), \
         {:.0} copies the locked way; shadowed {:.0} pages, {} disagreeing in the report (must be 0); compared {:.0} pages, \
         {} differing from title memory in the report (must be 0); word table {} leaves ({} KiB) (MANGROVE_GUARD_FAST)",
        c(Count::Fast),
        c(Count::FastPages),
        n[Count::Raced as usize],
        c(Count::Locked),
        c(Count::Shadowed),
        n[Count::Disagreed as usize],
        c(Count::Compared),
        n[Count::Mismatches as usize],
        LEAVES.load(Ordering::Relaxed),
        LEAVES.load(Ordering::Relaxed) * (LEAF as u64 * 4 / 1024),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_moves_whenever_ready_can_break_and_never_comes_back() {
        // A page far from any other test's (the table is the process's).
        let page = (1 << 31) + 12_345;
        assert_eq!(word(page), 0, "never ready: no leaf, word 0");
        unready(page);
        assert_eq!(word(page), 0, "nothing to clear where there is no leaf");
        ready(page);
        let w0 = word(page);
        assert_eq!(w0 & READY, READY);
        unready(page);
        let w1 = word(page);
        assert_eq!(w1 & READY, 0);
        ready(page);
        let w2 = word(page);
        assert_eq!(w2 & READY, READY);
        assert_ne!(w2, w0, "ready again, but not the word a reader saw before");
        unready(page);
        unready(page);
        assert_eq!(word(page), w2 - 1 + 4, "the epoch moves at each change");
    }
}
