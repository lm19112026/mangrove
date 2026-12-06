//! The software page table of streamed memory (`MANGROVE_SOFT_PAGES`).
//!
//! The runtime's side of the table is `mangrove_hle`'s xmem module: the
//! page-mapping copies of the queue (`CopyPageMappingsBatchX`) go into a
//! table of ours instead of Wine views, page by page, with no system call
//! (ReVIctory, `victory-hle/src/modules/xmem/soft.rs`). This is the GPU
//! side of it:
//!
//! - [`use_soft_pages`] installs what the runtime gives: [`SoftHooks::read_write`]
//!   copies between title memory and host memory through the table (into the
//!   section's own view, never the title's address), and [`SoftHooks::fault`]
//!   maps a page a processor access touched;
//! - [`SOFT`] holds the bits of the pages the table shows, so the hot paths
//!   (`copy_mapped`, `write_mapped`, the guards' fault handler) ask once
//!   whether a range is the table's and go on as before when it is not;
//! - [`through`] is that copy hook: the table's pages through the runtime's
//!   `read_write`, the others through the caller's own copy;
//! - [`title_memory_soft`] is told of each change of the table, as of a
//!   mapping.
//!
//! The policy on top of the table (the stamps of the texture refreshes, the
//! coming waits of the uploads, the quiet proofs) is not ported yet: with
//! them off, [`soft_told`] is false and the runtime tells nothing more than
//! the mapping changes.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering};

/// 64 KiB, as the title's pages are.
const PAGE: usize = 64 << 10;

/// What the runtime gives: the copies through its table and the fault that
/// maps a touched page.
pub struct SoftHooks {
    /// Copies between title memory at `title` (within one page) and host
    /// memory at `host` (`write`: into title memory), through the section's
    /// own view of the page the table shows there. False if it shows none
    /// (the caller copies as before).
    pub read_write: fn(usize, *mut u8, usize, bool) -> bool,
    /// An access to `at` faulted (`write`: a write): whether the runtime
    /// mapped the page its table shows there, so that the access can be
    /// made again. Called first by the guards' fault handler.
    pub fault: fn(usize, bool, usize) -> bool,
}

/// `MANGROVE_SOFT_PAGES`: 0 off (the default), 1 the page-mapping copies go
/// into the table, 2 also the title's own maps into its page pool (level 2
/// is not ported yet: it reads as 1).
pub fn soft_pages_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = match std::env::var("MANGROVE_SOFT_PAGES").as_deref() {
            Ok("1") => 1,
            Ok("2") => 1,
            _ => 0,
        };
        if level > 0 {
            tracing::info!(
                level,
                "page-mapping copies go into a table of ours, pages mapped when touched (MANGROVE_SOFT_PAGES)"
            );
        }
        level
    })
}

static HOOKS: OnceLock<SoftHooks> = OnceLock::new();

/// Installs what the runtime's table gives ([`SoftHooks`]).
pub fn use_soft_pages(hooks: SoftHooks) {
    let _ = HOOKS.set(hooks);
}

/// Bits per 64 KiB page, in pieces of 4 GiB made when first needed and
/// never let go (as ReVIctory's `victory-gpu` `Bits`).
struct Bits([AtomicPtr<Piece>; PIECES]);
type Piece = [AtomicU64; WORDS];
const WORDS: usize = 1 << 10;
/// 128 TiB of address space.
const PIECES: usize = 1 << 15;

impl Bits {
    const fn new() -> Bits {
        Bits([const { AtomicPtr::new(std::ptr::null_mut()) }; PIECES])
    }

    fn piece(&self, word: usize, make: bool) -> Option<&Piece> {
        let place = self.0.get(word / WORDS)?;
        if place.load(Ordering::Acquire).is_null() {
            if !make {
                return None;
            }
            let piece = Box::into_raw(Box::new([const { AtomicU64::new(0) }; WORDS]));
            if place
                .compare_exchange(
                    std::ptr::null_mut(),
                    piece,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_err()
            {
                // SAFETY: made just now; another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        // SAFETY: a piece made above or by another thread, never freed.
        unsafe { place.load(Ordering::Acquire).as_ref() }
    }

    fn set(&self, page: usize, on: bool) {
        let word = page / 64;
        if let Some(piece) = self.piece(word, on) {
            let bit = 1u64 << (page % 64);
            if on {
                piece[word % WORDS].fetch_or(bit, Ordering::SeqCst);
            } else {
                piece[word % WORDS].fetch_and(!bit, Ordering::SeqCst);
            }
        }
    }

    fn get(&self, page: usize) -> bool {
        self.word(page / 64) >> (page % 64) & 1 != 0
    }

    /// The bits of 64 pages (from page `word * 64` on): 0 where none was
    /// set.
    fn word(&self, word: usize) -> u64 {
        self.piece(word, false)
            .map_or(0, |p| p[word % WORDS].load(Ordering::Acquire))
    }

    /// Whether a page of `[first, last)` is set.
    fn any_in(&self, first: usize, last: usize) -> bool {
        let last = last.min(PIECES * WORDS * 64);
        if first >= last {
            return false;
        }
        let (mut word, end) = (first / 64, (last - 1) / 64);
        while word <= end {
            // (Pieces of 4 GiB never made have no bit set: skipped whole.)
            let Some(piece) = self.piece(word, false) else {
                word = (word / WORDS + 1) * WORDS;
                continue;
            };
            if piece[word % WORDS].load(Ordering::Acquire) & of_word(word, first, last) != 0 {
                return true;
            }
            word += 1;
        }
        false
    }
}

/// The bits of `[first, last)` of word `word`.
fn of_word(word: usize, first: usize, last: usize) -> u64 {
    let low = first.saturating_sub(word * 64).min(64);
    let high = last.saturating_sub(word * 64).min(64);
    if low >= high {
        0
    } else {
        (u64::MAX >> (64 - (high - low))) << low
    }
}

/// The pages the runtime's table shows.
static SOFT: Bits = Bits::new();
/// Whether the table ever showed a page: the hot paths' way out.
static ANY: AtomicBool = AtomicBool::new(false);

/// Read through the table, written through it, faulted pages, pages taken
/// out of it, nanoseconds in mapping touched pages. For the 5 s line.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// What the table did since the last asking (read, written, faulted pages,
/// pages taken out, time spent mapping touched pages).
pub fn soft_counts() -> [u64; 5] {
    std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed))
}

/// Whether `[at, at + len)` holds any page the table shows.
pub fn any(at: usize, end: usize) -> bool {
    ANY.load(Ordering::Acquire) && SOFT.any_in(at / PAGE, end.div_ceil(PAGE))
}

/// Copies between title memory `[at, at + len)` and host memory at `host`
/// (`write`: into title memory): the pages the table shows through it, the
/// others with `plain(at, host, len)` (false: the caller's copy failed
/// there). Whether every byte was copied; `None` if no page of the range is
/// the table's (the caller copies as before).
pub fn through(
    at: usize,
    host: *mut u8,
    len: usize,
    write: bool,
    mut plain: impl FnMut(usize, *mut u8, usize) -> bool,
) -> Option<bool> {
    let end = at.checked_add(len)?;
    if len == 0 || !any(at, end) {
        return None;
    }
    let hooks = HOOKS.get()?;
    let mut ok = true;
    // A run of pages not the table's, copied in one go.
    let mut run: Option<usize> = None;
    let mut piece = at;
    while piece < end {
        let next = ((piece / PAGE + 1) * PAGE).min(end);
        if SOFT.get(piece / PAGE) {
            if let Some(from) = run.take() {
                ok &= plain(from, host.wrapping_add(from - at), piece - from);
            }
            let host_at = host.wrapping_add(piece - at);
            let done = (hooks.read_write)(piece, host_at, next - piece, write);
            COUNTS[usize::from(write)].fetch_add(1, Ordering::Relaxed);
            if !done {
                // Not the table's any more (unmapped meanwhile): as a page
                // that is not there.
                ok &= plain(piece, host_at, next - piece);
            }
        } else if run.is_none() {
            run = Some(piece);
        }
        piece = next;
    }
    if let Some(from) = run {
        ok &= plain(from, host.wrapping_add(from - at), end - from);
    }
    Some(ok)
}

/// An access to `at` faulted (`write`: a write): whether the runtime mapped
/// the page its table shows there, so that the access can be made again.
pub fn fault(at: usize, write: bool, pc: usize) -> bool {
    if !ANY.load(Ordering::Acquire) {
        return false;
    }
    let Some(hooks) = HOOKS.get() else {
        return false;
    };
    let done = (hooks.fault)(at, write, pc);
    if done {
        COUNTS[2].fetch_add(1, Ordering::Relaxed);
    }
    done
}

/// The runtime's table shows `[at, at + len)` (whole pages) from now on
/// (`soft`), or no longer (unmapped, or mapped by a fault: ordinary memory
/// again).
pub fn title_memory_soft(at: usize, len: usize, soft: bool) {
    if len == 0 {
        return;
    }
    if soft {
        ANY.store(true, Ordering::Release);
    }
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        SOFT.set(page, soft);
    }
}

/// A fault mapped a view at `[at, at + len)`: ordinary view memory from now
/// on (the table no longer shows the pages), read-write, and the GPU side's
/// guards look at the new view, as of any mapping
/// ([`crate::watch::title_memory_remapped`]).
pub fn title_memory_soft_mapped(at: usize, len: usize) {
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        SOFT.set(page, false);
    }
    crate::watch::title_memory_remapped(at, len);
}

/// Whether the table's changes are told so that nothing read of a page
/// before all was told counts as what was there. The stamps that make it so
/// are not ported yet, so nothing is told: as at the runtime's first build
/// of the table. (The upstream `VICTORY_SOFT_TOLD`.)
pub fn soft_told() -> bool {
    false
}

/// The 5 s line of what the table did, or `None` with the table off and
/// nothing ever shown by it.
pub fn line(secs: f64) -> Option<String> {
    if soft_pages_level() == 0 && !ANY.load(Ordering::Acquire) {
        return None;
    }
    let [read, written, faulted, taken, fault_ns] = soft_counts();
    Some(format!(
        "soft pages: {read} pages read through the table, {written} written through it, \
         {faulted} touched pages mapped, {taken} taken out of it, {:.1} ms mapping touched pages",
        fault_ns as f64 / 1e6 / secs.max(1e-9),
    ))
}

#[cfg(test)]
#[path = "soft_tests.rs"]
mod tests;
