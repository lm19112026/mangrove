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
//! The policy on top of the table: [`title_memory_coming`] marks the pages
//! DirectStorage writes into (the runtime's writes through its own views),
//! and the texture refreshes defer a texture whose bytes are coming in
//! (`MANGROVE_COMING_WAITS`, on by default). The stamps and the quiet proofs
//! are not ported yet: with them off, [`soft_told`] is false and the runtime
//! tells nothing more than the mapping changes.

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

/// `MANGROVE_SOFT_PAGES`: 0 off, 1 (the default) the page-mapping copies go
/// into the table, 2 also the title's own maps into its page pool
/// (`XMemMapPhysicalPages`, `…Scatter`).
pub fn soft_pages_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = match std::env::var("MANGROVE_SOFT_PAGES").as_deref() {
            Ok("0") => 0,
            Ok("2") => 2,
            _ => 1,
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

    /// Whether every page of `[first, last)` is set (false for none).
    fn all_in(&self, first: usize, last: usize) -> bool {
        if first >= last || last > PIECES * WORDS * 64 {
            return false;
        }
        let (mut word, end) = (first / 64, (last - 1) / 64);
        while word <= end {
            let want = of_word(word, first, last);
            if self.word(word) & want != want {
                return false;
            }
            word += 1;
        }
        true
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
/// out of it, nanoseconds in mapping touched pages, uploads that read while
/// bytes were coming in, uploads deferred for bytes coming in. For the 5 s
/// line.
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// What the table did since the last asking (read, written, faulted pages,
/// pages taken out, time spent mapping touched pages, the two coming
/// counts of [`COMING_READ`]).
pub fn soft_counts() -> [u64; 7] {
    let mut out = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    out[5] = COMING_READ[0].swap(0, Ordering::Relaxed);
    out[6] = COMING_READ[1].swap(0, Ordering::Relaxed);
    out
}

/// Whether `[at, at + len)` holds any page the table shows.
pub fn any(at: usize, end: usize) -> bool {
    ANY.load(Ordering::Acquire) && SOFT.any_in(at / PAGE, end.div_ceil(PAGE))
}

/// Whether every page of `[at, end)` is one the table shows (no view at
/// any address there, so nothing for the host to say about it).
pub(crate) fn all(at: usize, end: usize) -> bool {
    ANY.load(Ordering::Acquire) && SOFT.all_in(at / PAGE, end.div_ceil(PAGE))
}

/// Whether the table ever showed a page (the guards' way out of asking
/// page by page).
pub(crate) fn soft_any() -> bool {
    ANY.load(Ordering::Acquire)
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
    // A view of the runtime's from now on (`MANGROVE_HITCH_FIX=3`).
    crate::views::title_view_mapped(at, len);
}

/// The pages bytes are coming into ([`title_memory_coming`]), each with how
/// many writes are under way, and their bits.
static COMING: std::sync::Mutex<std::collections::BTreeMap<usize, u32>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
static COMING_BITS: Bits = Bits::new();
/// Monotonic counter incremented on every [`title_memory_coming`], so texture
/// readers detect a write that started and finished during a read without
/// taking a lock on the common path.
static COMING_SEQ: AtomicU64 = AtomicU64::new(0);
/// Recent `(first_page, last_page, seq)` spans started by
/// [`title_memory_coming`], and where the next one goes.
type Recent = ([(usize, usize, u64); 64], usize);
static COMING_RECENT: std::sync::Mutex<Recent> = std::sync::Mutex::new(([(0, 0, 0); 64], 0));

/// Bytes are being written into title memory until this goes
/// ([`title_memory_coming`]).
pub struct Coming(Vec<(usize, usize)>);

/// The runtime is about to write the bytes of the ranges `ranges` (address,
/// bytes: every address that shows them) through a view of its own, which no
/// guard sees, and tells of them once they are there. Until what this returns
/// is dropped (after that telling) a copy read there is not known to be what
/// is there: it may hold half of them.
pub fn title_memory_coming(ranges: &[(usize, usize)]) -> Coming {
    let ranges: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.1 > 0)
        .map(|&(at, len)| (at / PAGE, at.saturating_add(len).div_ceil(PAGE)))
        .collect();
    if !ranges.is_empty() {
        let mut coming = COMING.lock().unwrap_or_else(|e| e.into_inner());
        for &(first, last) in &ranges {
            for page in first..last {
                *coming.entry(page).or_default() += 1;
                COMING_BITS.set(page, true);
            }
        }
        let seq = COMING_SEQ.fetch_add(1, Ordering::AcqRel) + 1;
        let mut recent = COMING_RECENT.lock().unwrap_or_else(|e| e.into_inner());
        for &(first, last) in &ranges {
            let slot = recent.1;
            recent.0[slot] = (first, last, seq);
            recent.1 = (slot + 1) & 63;
        }
    }
    Coming(ranges)
}

impl Drop for Coming {
    fn drop(&mut self) {
        let mut coming = COMING.lock().unwrap_or_else(|e| e.into_inner());
        for &(first, last) in &self.0 {
            for page in first..last {
                if let Some(n) = coming.get_mut(&page) {
                    *n -= 1;
                    if *n == 0 {
                        coming.remove(&page);
                        COMING_BITS.set(page, false);
                    }
                }
            }
        }
    }
}

/// Whether bytes are coming into a page of `[start, end)`.
pub(crate) fn coming(start: usize, end: usize) -> bool {
    COMING_BITS.any_in(start / PAGE, end.div_ceil(PAGE))
}

/// Snapshot of [`COMING_SEQ`] before reading title memory for a texture
/// upload.
pub(crate) fn coming_seq() -> u64 {
    COMING_SEQ.load(Ordering::Acquire)
}

/// Whether bytes are currently coming into `[start, end)` or began coming
/// into any page of `[start, end)` after `before` ([`coming_seq`]).
pub(crate) fn coming_since(start: usize, end: usize, before: u64) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if COMING_BITS.any_in(first, last) {
        return true;
    }
    let now = COMING_SEQ.load(Ordering::Acquire);
    if now == before {
        return false;
    }
    if now.saturating_sub(before) > 64 {
        return true;
    }
    let recent = COMING_RECENT.lock().unwrap_or_else(|e| e.into_inner());
    recent
        .0
        .iter()
        .any(|&(f, l, seq)| seq > before && f < last && l > first)
}

/// Since the start: uploads of textures that read their memory while bytes
/// were coming into pages of it, and looks of the texture pass that waited
/// for that (`MANGROVE_COMING_WAITS`).
pub(crate) static COMING_READ: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// An upload reads `[at, at + len)`: counted if bytes are coming there.
pub(crate) fn read_coming(at: usize, len: usize) {
    if coming(at, at.saturating_add(len)) {
        let n = COMING_READ[0].fetch_add(1, Ordering::Relaxed);
        if n < 24 {
            tracing::info!(
                at = format_args!("{at:#x}"),
                bytes = len,
                "a texture read for its upload while bytes were coming into pages of its memory (MANGROVE_COMING_WAITS)"
            );
        }
    }
}

/// Whether the texture pass and upload refresh defer a texture whose memory
/// bytes are actively coming in from DirectStorage (`MANGROVE_COMING_WAITS`;
/// on by default, `0` turns it off).
pub(crate) fn coming_waits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("MANGROVE_COMING_WAITS").is_none_or(|v| v != "0"))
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
    let [
        read,
        written,
        faulted,
        taken,
        fault_ns,
        coming_reads,
        deferred,
    ] = soft_counts();
    Some(format!(
        "soft pages: {read} pages read through the table, {written} written through it, \
         {faulted} touched pages mapped, {taken} taken out of it, {:.1} ms mapping touched pages, \
         {coming_reads} uploads read while bytes were coming in, {deferred} deferred for them",
        fault_ns as f64 / 1e6 / secs.max(1e-9),
    ))
}

#[cfg(test)]
#[path = "soft_tests.rs"]
mod tests;
