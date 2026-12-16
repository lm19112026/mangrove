//! Direct title memory (`TARPON_DIRECT_MEMORY=1`, off by default), after
//! lobomfz's xmem fork 37bb30f96 (`um.rs`: title memory in the driver's
//! pools, one GPU address arena that mirrors the title window).
//!
//! The title's GPU memory lies in CPU-visible GPU heaps, and its own
//! addresses show those heaps:
//!
//! - memory `XMemVirtualAlloc` commits read-write gets heaps of its own, and
//!   the title's range is remapped onto them ([`back`]);
//! - physical pages already live in heaps (`crate::alias::PhysicalHeap`, one
//!   per section) whose pages the title's views show
//!   (`PhysicalHeap::alias_view`).
//!
//! One reserved buffer, the arena, mirrors the title window in title order:
//! its 64 KiB tile at title address `a` is the heap tile that `a` shows.
//! Every mapping and unmapping of physical pages is passed on ([`retiled`]),
//! as are commits and releases. The arena's tiles follow at the next host
//! submission handed to the queue ([`take`] at the hand-off, [`apply`] just
//! before its lists), so a remap is seen by the next submission and not by
//! one in the air. A page that shows nothing reads a tile of zeros: an
//! unmapped sparse tile is not reliable on Metal (the GPU went on reading
//! the old tile, spike B5), so holes are mapped over and nothing is
//! unmapped. A page never mapped reads zero and is left alone.
//!
//! Each run of title memory the arena mirrors (a span: a committed
//! allocation, or a reservation for physical pages) is a zero-copy host
//! copy (`Shadow::new_aliased`) over the arena, registered with the
//! in-place buffers (`crate::shadow::register_aliased`). So views,
//! page tables, refreshes, copy-backs and settles treat it as memory read
//! in place: nothing is refreshed, copied back or settled, and what shaders
//! write the title reads after the fence.
//!
//! One heap tile mirrored at two title addresses (a physical page shown
//! twice) is not coherent on Metal when the GPU writes through one and reads
//! through the other (spike B4, as #221). Lookups of ranges over such pages
//! do not get the arena ([`refuses`]) and keep today's copies. Page tables
//! still name the whole span; reads through a shared page by address are
//! counted.
//!
//! The other switches, all off by default:
//! - `TARPON_DIRECT_WINDOWS=1`: one reserved buffer per fixed title-address
//!   window (`TARPON_DIRECT_WINDOW_MB`, 2048) instead of one per allocation
//!   piece (`TARPON_DIRECT_PIECE_MB`, 2048), so ranges over allocations
//!   side by side read one buffer ([`windows`]);
//! - `TARPON_DIRECT_LAZY_UNMAP=1`: an unmap leaves the old tile mapped
//!   until the page maps again or its tile is mapped elsewhere
//!   ([`lazy_unmap`]);
//! - `TARPON_DIRECT_ALIASES=1`: pages shown twice stay on the arena, and a
//!   submission whose shaders may write them is waited for before the next
//!   one runs ([`aliases_on_arena`]);
//! - `TARPON_DIRECT_CANON=count` and `TARPON_DIRECT_CANON_LOWEST=1`: counts
//!   of what one mapping per tile would serve, for the frame report;
//! - `TARPON_DIRECT_HEAP_MB` (half the memory) and
//!   `TARPON_DIRECT_MAP_CHUNK` (1024 tiles a mapping call) as limits.
//!
//! Below 32 GiB of memory `TARPON_DIRECT_MEMORY=1` stays off (its heaps are
//! wired whole once resident); `force` turns it on anyway.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

use crate::alias::PhysicalHeap;
use crate::watch::PAGE;

/// The title addresses direct memory takes: from 4 MiB up to the console's
/// widest (47 bits). Each span has a reserved buffer of its own, so no
/// arena size bounds them. Page tables reach 2^40
/// (`tarpon_formats::pagetable`), the title's whole 40-bit range: Grand
/// Theft Auto VI's 1.3 GB pool lay at 0x75_7556_0000, above 2^37, which
/// the arena of 128 GiB did not reach (a GTA run).
pub(crate) const SPACE: (usize, usize) = (4 << 20, 1 << 47);

/// The most bytes one heap behind an allocation holds: a longer allocation
/// is backed by several.
const HEAP_MOST: usize = 1 << 30;

/// What an arena page maps to: a heap and a tile index in it.
type Mapped<H> = (H, u32);

/// A heap as the book knows it: by its interface pointer.
#[derive(Clone, Debug)]
pub(crate) struct Heap(ID3D12Heap);

impl PartialEq for Heap {
    fn eq(&self, other: &Heap) -> bool {
        self.0 == other.0
    }
}

impl Eq for Heap {}

impl std::hash::Hash for Heap {
    fn hash<S: std::hash::Hasher>(&self, state: &mut S) {
        use windows::core::Interface;
        (self.0.as_raw() as usize).hash(state);
    }
}

/// A run of arena pages that the next batch maps, either to consecutive tiles
/// of one heap or to zeros. `fresh` means the pages showed nothing before (never
/// mapped, or zeros), so no work in the air reads anything there that the
/// mapping could change (`D3D12_TILE_MAPPING_FLAG_NO_HAZARD`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Run<H> {
    Tiles {
        page: usize,
        heap: H,
        tile: u32,
        count: u32,
        fresh: bool,
    },
    Zeros {
        page: usize,
        count: u32,
    },
}

/// The arena's bookkeeping, in pages (title address / [`PAGE`]): the spans
/// it mirrors, what each page maps as of the last batch taken, and the
/// changes since. Generic over the heap's identity so that its rules are
/// tested without a GPU.
pub(crate) struct Book<H> {
    /// Spans: first page → pages.
    spans: BTreeMap<usize, usize>,
    /// As of the last batch taken, the page maps a tile (`Some`), or zeros
    /// (`None`). A page that was never mapped is not here.
    shown: HashMap<usize, Option<Mapped<H>>>,
    /// Changes not taken yet, in order, each numbered (`seq`): a
    /// submission takes those made before the title submitted it
    /// ([`Book::mark`]). Within a batch the last change of a page wins: the
    /// batch runs before the work after it, so only its result counts.
    pending: std::collections::VecDeque<(u64, usize, Option<Mapped<H>>)>,
    /// The last pending change of each page, and its number.
    last: HashMap<usize, (u64, Option<Mapped<H>>)>,
    /// The last change's number.
    seq: u64,
    /// Pages a span's buffer holds at most: a span longer than that has
    /// one buffer per piece of it, and runs stop at the pieces' starts.
    piece: usize,
    /// Buffers are title-address windows ([`Book::set_windowed`]).
    windowed: bool,
    /// With windows: first pages of the spans mirrored by buffers of their
    /// own, one a piece from their start, as without windows
    /// ([`Book::set_own`], [`whole_commits`]). No window maps their pages.
    own: std::collections::BTreeSet<usize>,
    /// The lowest page showing a tile is its first showing
    /// ([`canon_lowest`]), and pages that stopped being first because a
    /// lower one showed their tile (taken by `retiled`).
    lowest: bool,
    pub(crate) moved: Vec<usize>,
    /// Unmaps leave the old tile mapped ([`lazy_unmap`]): the pages whose
    /// pending change to nothing is such an unmap, the pages left mapping a
    /// tile they no longer show, and those tiles' pages.
    lazy: bool,
    lazy_pending: std::collections::HashSet<usize>,
    stale: HashMap<usize, Mapped<H>>,
    stale_tile: HashMap<Mapped<H>, usize>,
    /// Counted for the frame report: unmaps left mapped, stale pages mapped
    /// to zeros as their tile went elsewhere, maps found already there.
    pub(crate) lazy_counts: [u64; 3],
    /// The parts of the [`Snapshot`] changed since it last took them
    /// ([`PART_SPANS`], [`PART_SHARED`], [`PART_FOREIGN`], [`PART_OTHERS`],
    /// [`PART_BACKED`]).
    pub(crate) dirty: u8,
    /// [`Book::shared`] and [`Book::foreign`] as disjoint runs (first page
    /// -> end page), and the pages shown twice that are not the first to
    /// show their tile: kept up to date page by page, so that the snapshot
    /// copies runs, not pages (in a GTA run, rebuilding it from the pages took
    /// 11 ms, 45 times a frame while loading).
    shared_runs: BTreeMap<usize, usize>,
    foreign_runs: BTreeMap<usize, usize>,
    others_runs: BTreeMap<usize, usize>,
    /// Pages that stopped showing a tile they were the first to show while
    /// another page still shows it (with one mapping per tile at its first
    /// showing, the tile would move): counted for the frame report.
    pub(crate) moves: u64,
    /// The pages each tile is shown at, counting pending changes.
    users: HashMap<Mapped<H>, Vec<usize>>,
    /// Pages whose tile is shown at another page too.
    shared: std::collections::BTreeSet<usize>,
    /// Pages the title shows memory at that is in no GPU heap (a section
    /// whose heap could not be made): the arena cannot mirror them.
    foreign: std::collections::BTreeSet<usize>,
}

impl<H> Default for Book<H> {
    fn default() -> Self {
        Book {
            spans: BTreeMap::new(),
            shown: HashMap::new(),
            pending: std::collections::VecDeque::new(),
            last: HashMap::new(),
            seq: 0,
            piece: usize::MAX,
            windowed: false,
            own: std::collections::BTreeSet::new(),
            lowest: false,
            moved: Vec::new(),
            lazy: false,
            lazy_pending: std::collections::HashSet::new(),
            stale: HashMap::new(),
            stale_tile: HashMap::new(),
            lazy_counts: [0; 3],
            dirty: 0,
            shared_runs: BTreeMap::new(),
            foreign_runs: BTreeMap::new(),
            others_runs: BTreeMap::new(),
            moves: 0,
            users: HashMap::new(),
            shared: std::collections::BTreeSet::new(),
            foreign: std::collections::BTreeSet::new(),
        }
    }
}

impl<H: Clone + Eq + std::hash::Hash> Book<H> {
    /// The span holding pages `[first, first + n)`, if one holds all of
    /// them: its first page and length.
    pub(crate) fn span_of(&self, first: usize, n: usize) -> Option<(usize, usize)> {
        let (&s, &len) = self.spans.range(..=first).next_back()?;
        (first + n.max(1) <= s + len).then_some((s, len))
    }

    fn overlaps(&self, first: usize, n: usize) -> bool {
        self.spans
            .range(..first + n)
            .next_back()
            .is_some_and(|(&s, &len)| s + len > first)
    }

    /// Mirrors pages `[first, first + n)` from now on; they read zeros
    /// until mapped. Refused where a span is already.
    pub(crate) fn add_span(&mut self, first: usize, n: usize) -> bool {
        if n == 0 || self.overlaps(first, n) {
            return false;
        }
        self.spans.insert(first, n);
        self.dirty |= PART_SPANS;
        for page in first..first + n {
            self.set(page, None);
        }
        true
    }

    /// Stops mirroring every span over pages `[first, first + n)`: their
    /// pages map zeros at the next batch (what they mapped goes with it).
    /// Returns the spans removed.
    #[cfg(test)]
    pub(crate) fn remove_spans(&mut self, first: usize, n: usize) -> Vec<(usize, usize)> {
        self.remove_spans_own(first, n)
            .into_iter()
            .map(|(s, len, _)| (s, len))
            .collect()
    }

    /// [`Book::remove_spans`], each span with whether it had buffers of
    /// its own ([`Book::set_own`]).
    pub(crate) fn remove_spans_own(&mut self, first: usize, n: usize) -> Vec<(usize, usize, bool)> {
        let gone: Vec<(usize, usize)> = self
            .spans
            .range(..first + n.max(1))
            .filter(|&(&s, &len)| s + len > first)
            .map(|(&s, &len)| (s, len))
            .collect();
        let mut out = Vec::with_capacity(gone.len());
        for &(s, len) in &gone {
            self.spans.remove(&s);
            let own = self.own.remove(&s);
            self.dirty |= PART_SPANS;
            for page in s..s + len {
                self.set(page, None);
            }
            out.push((s, len, own));
        }
        out
    }

    /// With windows: span `first` is mirrored by buffers of its own, one a
    /// piece from its start, as without windows, and no window maps its
    /// pages ([`whole_commits`]). Set right after the span is added, before
    /// any batch takes its pages, and only where [`Book::windows_clear`].
    pub(crate) fn set_own(&mut self, first: usize) {
        if self.windowed && self.spans.contains_key(&first) && self.own.insert(first) {
            self.dirty |= PART_SPANS;
        }
    }

    /// The span with buffers of its own ([`Book::set_own`]) that holds page
    /// `page`: its first page and length.
    fn own_span(&self, page: usize) -> Option<(usize, usize)> {
        if self.own.is_empty() {
            return None;
        }
        self.span_of(page, 1).filter(|(f, _)| self.own.contains(f))
    }

    /// Whether page `page` is read through buffers of its span's own
    /// ([`Book::set_own`]), not through a window.
    pub(crate) fn owns(&self, page: usize) -> bool {
        self.own_span(page).is_some()
    }

    /// Whether a span with buffers of its own lies over any of pages
    /// `[first, last)`.
    fn own_over(&self, first: usize, last: usize) -> bool {
        !self.own.is_empty()
            && self.own.iter().any(|f| {
                self.spans
                    .get(f)
                    .is_some_and(|&n| *f < last && first < f + n)
            })
    }

    /// Whether no window maps a tile at pages `[first, first + n)` as of
    /// the last batch (nor keeps one there, unmapped lazily): a span there
    /// can take buffers of its own ([`Book::set_own`]) without a tile left
    /// in a window that the next batch would not unmap (the window's zeros
    /// for a span let go just before are still pending until a batch).
    pub(crate) fn windows_clear(&self, first: usize, n: usize) -> bool {
        (first..first + n)
            .all(|p| !matches!(self.shown.get(&p), Some(Some(_))) && !self.stale.contains_key(&p))
    }

    /// With windows: whether a run of a batch stops before page `page`: at
    /// a window's start, or for a span with buffers of its own
    /// ([`Book::set_own`]), at its start, at each of its pieces and past
    /// its end.
    fn window_edge(&self, page: usize) -> bool {
        if let Some((f, _)) = self.own_span(page) {
            return (page - f).is_multiple_of(self.piece);
        }
        page.is_multiple_of(self.piece) || (page > 0 && self.own_span(page - 1).is_some())
    }

    /// Pages from `first` on show `tiles` (`None`: nothing) from now on,
    /// where a span mirrors them. Returns how many pages that was.
    pub(crate) fn show(&mut self, first: usize, tiles: &[Option<Mapped<H>>]) -> usize {
        let mut done = 0;
        for (k, tile) in tiles.iter().enumerate() {
            let page = first + k;
            if self.span_of(page, 1).is_some() {
                self.set(page, tile.clone());
                // An unmap of the title's: with lazy unmaps, the tile stays
                // mapped on the GPU ([`Book::take`]).
                if self.lazy && tile.is_none() {
                    self.lazy_pending.insert(page);
                } else {
                    self.lazy_pending.remove(&page);
                }
                done += 1;
            }
        }
        done
    }

    /// Unmaps leave the old tile mapped ([`lazy_unmap`]).
    pub(crate) fn set_lazy(&mut self, on: bool) {
        self.lazy = on;
    }

    /// The lowest showing of a tile is its first ([`canon_lowest`]).
    pub(crate) fn set_lowest(&mut self, on: bool) {
        self.lowest = on;
    }

    /// What page `page` will map once the pending changes are taken.
    fn will_map(&self, page: usize) -> Option<&Mapped<H>> {
        match self.last.get(&page) {
            Some((_, next)) => next.as_ref(),
            // Left mapping a tile it no longer shows (a lazy unmap): nothing.
            None if self.stale.contains_key(&page) => None,
            None => self.shown.get(&page).and_then(Option::as_ref),
        }
    }

    /// Page `p` is shown twice (or no longer): [`Book::shared`] and its runs.
    fn set_shared(&mut self, p: usize, on: bool) {
        let changed = if on {
            self.shared.insert(p)
        } else {
            self.shared.remove(&p)
        };
        if changed {
            if on {
                run_insert(&mut self.shared_runs, p);
            } else {
                run_remove(&mut self.shared_runs, p);
            }
            self.dirty |= PART_SHARED;
        }
    }

    /// The pages showing `tile`: all but the first are other showings
    /// ([`Book::others_runs`]).
    fn fix_others(&mut self, tile: &Mapped<H>) {
        let Some(pages) = self.users.get(tile) else {
            return;
        };
        let n = pages.len();
        let pages: Vec<usize> = pages.clone();
        for (i, p) in pages.into_iter().enumerate() {
            let changed = if n > 1 && i > 0 {
                run_insert(&mut self.others_runs, p)
            } else {
                run_remove(&mut self.others_runs, p)
            };
            if changed {
                self.dirty |= PART_OTHERS;
            }
        }
    }

    fn set(&mut self, page: usize, tile: Option<Mapped<H>>) {
        let old = self.will_map(page).cloned();
        if let Some(old) = &old
            && let Some(pages) = self.users.get_mut(old)
        {
            if pages.first() == Some(&page) && pages.len() > 1 && tile.as_ref() != Some(old) {
                self.moves += 1;
            }
            pages.retain(|&p| p != page);
            let alone = match pages.len() {
                0 => {
                    self.users.remove(old);
                    None
                }
                1 => Some(pages[0]),
                _ => None,
            };
            if let Some(q) = alone {
                self.set_shared(q, false);
            }
            self.set_shared(page, false);
        }
        if run_remove(&mut self.others_runs, page) {
            self.dirty |= PART_OTHERS;
        }
        if let Some(t) = &tile {
            let lowest = self.lowest;
            let pages = self.users.entry(t.clone()).or_default();
            if lowest {
                // Kept by address: the lowest showing is the first.
                let at = pages.partition_point(|&p| p < page);
                if at == 0 && !pages.is_empty() {
                    self.moved.push(pages[0]);
                }
                pages.insert(at, page);
            } else {
                pages.push(page);
            }
            let pages = self.users.get(t).expect("just put");
            if pages.len() > 1 {
                let all: Vec<usize> = pages.clone();
                for p in all {
                    self.set_shared(p, true);
                }
            }
        }
        if let Some(old) = &old {
            self.fix_others(old);
        }
        if let Some(t) = &tile {
            self.fix_others(t);
        }
        self.seq += 1;
        self.last.insert(page, (self.seq, tile.clone()));
        self.pending.push_back((self.seq, page, tile));
    }

    /// With every tile read through its first showing: whether pages
    /// `[first, last)` would read one contiguous run of one span piece, and
    /// whether that run lies elsewhere (`TARPON_DIRECT_CANON=count`).
    fn canon_run(&self, first: usize, last: usize) -> (bool, bool) {
        let shift_of = |p: usize| -> isize {
            if !self.shared.contains(&p) {
                return 0;
            }
            self.will_map(p)
                .and_then(|t| self.users.get(t))
                .and_then(|u| u.first())
                .map_or(0, |&f| f as isize - p as isize)
        };
        let s = shift_of(first);
        if (first + 1..last).any(|p| shift_of(p) != s) {
            return (false, false);
        }
        let (a, b) = ((first as isize + s) as usize, (last as isize + s) as usize);
        let one = self
            .span_of(a, b - a)
            .is_some_and(|(f, _)| (a - f) / self.piece == (b - 1 - f) / self.piece);
        (one, one && s != 0)
    }

    /// Whether any of pages `[first, first + n)` shows a tile another page
    /// shows too.
    pub(crate) fn shares(&self, first: usize, n: usize) -> bool {
        // A range query: lookups ask over views of many pages, thousands a
        // frame (GTA's list steps).
        !self.shared.is_empty() && self.shared.range(first..first + n.max(1)).next().is_some()
    }

    /// The mark of the changes made so far: a batch taken up to it
    /// ([`Book::take`]) leaves later ones.
    #[cfg(test)]
    pub(crate) fn mark(&self) -> u64 {
        self.seq + 1
    }

    /// Pages from `first` on show memory in no GPU heap (`foreign`), or
    /// no longer.
    pub(crate) fn set_foreign(&mut self, first: usize, n: usize, on: bool) {
        for p in first..first + n {
            let changed = if on {
                self.foreign.insert(p)
            } else {
                self.foreign.remove(&p)
            };
            if changed {
                if on {
                    run_insert(&mut self.foreign_runs, p);
                } else {
                    run_remove(&mut self.foreign_runs, p);
                }
                self.dirty |= PART_FOREIGN;
            }
        }
    }

    /// Spans' buffers hold `pages` pages at most ([`Book::piece`]).
    pub(crate) fn set_piece(&mut self, pages: usize) {
        self.piece = pages.max(1);
    }

    /// Buffers are title-address windows of [`Book::piece`] pages
    /// ([`windows`]), not pieces of each span.
    pub(crate) fn set_windowed(&mut self, on: bool) {
        self.windowed = on;
    }

    /// The first page of the piece of its span page `page` lies in (with
    /// windows, of its window).
    pub(crate) fn piece_of(&self, page: usize) -> Option<usize> {
        // A window holds its pages whether a span is there or not (pages
        // of a span let go map zeros through it: their heaps go), but for
        // those of a span with buffers of its own while it lives.
        if self.windowed {
            if let Some((f, _)) = self.own_span(page) {
                return Some(f + (page - f) / self.piece * self.piece);
            }
            return Some(page / self.piece * self.piece);
        }
        let (first, _) = self.span_of(page, 1)?;
        Some(first + (page - first) / self.piece * self.piece)
    }

    /// Whether every page of `[first, last)` lies in a span (spans side by
    /// side included).
    pub(crate) fn all_in_spans(&self, first: usize, last: usize) -> bool {
        let mut at = first;
        while at < last {
            let Some((&f, &n)) = self.spans.range(..=at).next_back() else {
                return false;
            };
            if at >= f + n {
                return false;
            }
            at = f + n;
        }
        true
    }

    /// Whether pages `[first, last)` read through one buffer: one piece of
    /// one span, or with windows, one window with every page in a span
    /// (one piece of a span with buffers of its own, [`Book::set_own`]).
    #[cfg(test)]
    pub(crate) fn one_buffer(&self, first: usize, last: usize) -> bool {
        if self.windowed {
            if let Some((f, n)) = self.own_span(first) {
                return last <= f + n && (first - f) / self.piece == (last - 1 - f) / self.piece;
            }
            return first / self.piece == (last - 1) / self.piece
                && self.all_in_spans(first, last)
                && !self.own_over(first, last);
        }
        self.span_of(first, last - first)
            .is_some_and(|(f, _)| (first - f) / self.piece == (last - 1 - f) / self.piece)
    }

    /// Whether changes wait for the next batch.
    pub(crate) fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// The pending changes before mark `upto` (all of them: `None`) as runs
    /// (none across the start of a span: each span has a buffer of its
    /// own), and the tiles no page maps once they ran (held until the work
    /// before them is done). Pages never mapped that stay zeros are left
    /// alone.
    pub(crate) fn take(&mut self, upto: Option<u64>) -> (Vec<Run<H>>, Vec<Mapped<H>>) {
        let upto = upto.unwrap_or(u64::MAX);
        let mut pending: BTreeMap<usize, Option<Mapped<H>>> = BTreeMap::new();
        while self.pending.front().is_some_and(|&(seq, ..)| seq < upto) {
            let (seq, page, tile) = self.pending.pop_front().expect("checked");
            if self.last.get(&page).is_some_and(|&(s, _)| s == seq) {
                self.last.remove(&page);
            }
            pending.insert(page, tile);
        }
        // Lazy unmaps: a page left mapping a tile that is now mapped at
        // another page in this batch maps zeros in it too, so no tile is at
        // two offsets when the GPU runs again (spike B4).
        if !self.stale_tile.is_empty() {
            let mut zero = Vec::new();
            for (page, next) in &pending {
                if let Some(t) = next
                    && let Some(&s) = self.stale_tile.get(t)
                    && s != *page
                    && !pending.contains_key(&s)
                {
                    zero.push(s);
                }
            }
            for s in zero {
                self.lazy_pending.remove(&s);
                pending.insert(s, None);
                self.lazy_counts[1] += 1;
            }
        }
        let mut runs: Vec<Run<H>> = Vec::new();
        let mut gone = Vec::new();
        for (page, next) in pending {
            let lazy = next.is_none() && self.lazy_pending.remove(&page);
            let before = self.shown.get(&page);
            if before == Some(&next) || (before.is_none() && next.is_none()) {
                // Mapped again onto the tile it still showed: already there.
                if let Some(Some(t)) = before
                    && self.stale.get(&page) == Some(t)
                {
                    self.stale_tile.remove(t);
                    self.stale.remove(&page);
                    self.lazy_counts[2] += 1;
                }
                continue;
            }
            if lazy && let Some(Some(old)) = before {
                // Left mapped: nothing on the GPU until the page maps again
                // or its tile goes elsewhere.
                let old = old.clone();
                self.stale_tile.insert(old.clone(), page);
                self.stale.insert(page, old);
                self.lazy_counts[0] += 1;
                continue;
            }
            if let Some(old) = self.stale.remove(&page) {
                self.stale_tile.remove(&old);
            }
            // Under `TARPON_DIRECT_FRESH_NO_HAZARD=1` (with exact release)
            // only a page that never showed anything in this book is fresh:
            // one that shows zeros after an unmap may still be read through
            // its old tile by work in the air ([`fresh_no_hazard`]).
            let fresh = if fresh_no_hazard() {
                before.is_none()
            } else {
                !matches!(before, Some(Some(_)))
            };
            if let Some(Some(old)) = self.shown.insert(page, next.clone()) {
                gone.push(old);
            }
            let boundary = if self.windowed {
                self.window_edge(page)
            } else {
                self.spans.contains_key(&page)
                    || self
                        .span_of(page, 1)
                        .is_some_and(|(f, _)| (page - f).is_multiple_of(self.piece))
            };
            let joins = |last: Option<&mut Run<H>>| -> bool {
                match (last, &next) {
                    (
                        Some(Run::Tiles {
                            page: p,
                            heap,
                            tile,
                            count,
                            fresh: f,
                        }),
                        Some((h, t)),
                    ) if *p + *count as usize == page
                        && !boundary
                        && heap == h
                        && *tile + *count == *t
                        && *f == fresh =>
                    {
                        *count += 1;
                        true
                    }
                    (Some(Run::Zeros { page: p, count }), None)
                        if *p + *count as usize == page && !boundary =>
                    {
                        *count += 1;
                        true
                    }
                    _ => false,
                }
            };
            if !joins(runs.last_mut()) {
                runs.push(match next {
                    Some((heap, tile)) => Run::Tiles {
                        page,
                        heap,
                        tile,
                        count: 1,
                        fresh,
                    },
                    None => Run::Zeros { page, count: 1 },
                });
            }
        }
        // A tile still mapped at another page after the batch stays held
        // by that page.
        gone.retain(|t| !self.users.contains_key(t));
        (runs, gone)
    }
}

/// Whether direct title memory is on (`TARPON_DIRECT_MEMORY=1`) and the
/// host can do it: title addresses remapped onto GPU heaps
/// (`crate::alias`, Rosetta), reserved buffers, a tile of zeros.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_DIRECT.with(std::cell::Cell::get) {
        return on && ready();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("TARPON_DIRECT_MEMORY").ok();
        let ram = crate::alias::total_ram_bytes();
        if !decide(asked.as_deref(), ram) {
            if asked.as_deref().is_some_and(|v| v != "0") {
                tracing::warn!(
                    ram_gib = ram.map(|b| b >> 30),
                    "TARPON_DIRECT_MEMORY=1 asked below 32 GiB of memory: off (its GPU heaps are wired whole once resident; TARPON_DIRECT_MEMORY=force turns it on)"
                );
            }
            return false;
        }
        let on = ready();
        if on {
            tracing::info!(
                "title memory lies in GPU heaps, mirrored in title order by reserved buffers (TARPON_DIRECT_MEMORY=1)"
            );
        } else {
            tracing::warn!("TARPON_DIRECT_MEMORY=1 asked, but this host cannot remap title memory onto GPU heaps or make reserved buffers: off");
        }
        on
    })
}

/// The least memory direct title memory turns on with: its GPU heaps are
/// wired whole once resident (spike A3: +4.6 GB for 4.5 GiB). GTA held
/// 11.7 GB of them in the world next to a process of ~20 GB, so
/// 32 GiB, above the aliasing of title buffers' 20 GiB (`crate::alias`).
/// Wine reports a 32 GB Mac as one page short of 32 GiB (#1121), so the test
/// allows up to 1 GiB less.
const LEAST_RAM: u64 = 32 << 30;
const RAM_SLACK: u64 = 1 << 30;

/// Whether `TARPON_DIRECT_MEMORY`'s value turns it on with `ram` bytes of
/// memory: unset or `0` off (the default comes from a GTA A/B), `force` on,
/// anything else on with at least [`LEAST_RAM`].
fn decide(value: Option<&str>, ram: Option<u64>) -> bool {
    match value {
        None | Some("0") => false,
        Some("force") => true,
        Some(_) => ram.is_some_and(|r| r + RAM_SLACK > LEAST_RAM),
    }
}

#[cfg(test)]
thread_local! {
    /// [`enabled`] on this test's thread.
    pub(crate) static TEST_DIRECT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn ready() -> bool {
    crate::alias::supported().is_some() && reserved_buffers() && zeros().is_some()
}

/// `TARPON_DIRECT_FRESH_NO_HAZARD=1` (off by default): with exact release
/// (`TARPON_GPU_RELEASE_EXACT=1`, which takes `NO_HAZARD` off every arena
/// mapping) runs over pages that never showed anything in the book are mapped
/// `D3D12_TILE_MAPPING_FLAG_NO_HAZARD` again, so our D3D12 does not drain every
/// command buffer committed so far before them (`TARPON_D3D12_TILES_CPU_WAIT=2`).
/// Exact: no work in the air can read such a page through an old tile (there
/// was none), and no object of ours retired in limbo names it (it was never
/// mapped); the title's own work cannot read memory it has not committed yet.
/// Pages that show zeros after an unmap are no longer fresh under it: work in
/// the air may still read them through their old tile.
pub(crate) fn fresh_no_hazard() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FRESH_NO_HAZARD.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_DIRECT_FRESH_NO_HAZARD");
        if on {
            tracing::info!(
                "TARPON_DIRECT_FRESH_NO_HAZARD=1: arena runs over pages never shown before are mapped without a hazard (no drain of the work before them)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// [`fresh_no_hazard`] on this test's thread.
    pub(crate) static TEST_FRESH_NO_HAZARD: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Arena `UpdateTileMappings` groups since the last report: mapped
/// `NO_HAZARD`, mapped behind the work before them (drained); ns of batches
/// with only `NO_HAZARD` groups, ns of batches with a drained one.
static FRESH_GROUPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The tile of zeros holes map (one heap of one tile, made once). Shaders
/// writing into a hole (a title bug, or an unmap racing its work) write it:
/// the frame report finds that and zeroes it again ([`log_frame`]).
fn zeros() -> Option<&'static PhysicalHeap> {
    static ZERO: OnceLock<Option<PhysicalHeap>> = OnceLock::new();
    ZERO.get_or_init(|| {
        let heap = PhysicalHeap::new(&crate::host::host()?.device, PAGE).ok()?;
        // SAFETY: the heap's own CPU view of one page.
        unsafe { (heap.cpu_address() as *mut u8).write_bytes(0, PAGE) };
        Some(heap)
    })
    .as_ref()
}

/// A reserved buffer `len` bytes long, unordered views allowed.
fn reserved_buffer(len: usize) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len as u64,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation with an output slot on this stack.
    unsafe {
        host.device
            .CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)
    }
    .ok()?;
    buffer
}

/// Whether the host makes reserved buffers (asked once).
fn reserved_buffers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| reserved_buffer(PAGE).is_some())
}

/// Whether `[at, at + len)` lies in the title addresses direct memory takes.
fn in_window(at: usize, len: usize) -> bool {
    at >= SPACE.0 && at.checked_add(len).is_some_and(|end| end <= SPACE.1)
}

/// What a batch let go of, held until host submission `.0` is done: the
/// heaps of tiles no page maps, the heaps of released allocations, the
/// buffers of spans let go.
type Retired = (u64, Vec<ID3D12Heap>, Vec<PhysicalHeap>, Vec<ID3D12Resource>);

/// Mapping calls of a batch ([`apply`]): (buffer, heap, fresh, zeros) and
/// their regions (tile in the buffer, tile in the heap, count).
type Group = (ID3D12Resource, ID3D12Heap, bool, bool, Vec<(u32, u32, u32)>);

/// The arena's state, the heaps behind committed allocations, and what
/// waits for the work before it to be done before it goes.
struct State {
    book: Book<Heap>,
    /// Each span's reserved buffer and its GPU address, by first page.
    buffers: BTreeMap<usize, (ID3D12Resource, u64)>,
    /// With windows, the buffers of spans with buffers of their own
    /// ([`Book::set_own`]), by first page: apart from the windows', which
    /// stay when their spans go and may start at the same page.
    own_buffers: BTreeMap<usize, (ID3D12Resource, u64)>,
    /// Buffers of spans let go since the last batch.
    let_go_buffers: Vec<ID3D12Resource>,
    /// Heaps backing committed allocations, by the allocation's address.
    backs: BTreeMap<usize, Vec<PhysicalHeap>>,
    /// Heaps of allocations released since the last batch.
    let_go: Vec<PhysicalHeap>,
    /// Held until submission `.0` is done.
    retired: Vec<Retired>,
}

impl State {
    /// Stops mirroring the spans over pages `[first, first + n)`: their
    /// buffers go once the work before the next batch is done. Each span
    /// with whether it had buffers of its own ([`Book::set_own`]).
    fn unspan(&mut self, first: usize, n: usize) -> Vec<(usize, usize, bool)> {
        let gone = self.book.remove_spans_own(first, n);
        for &(f, pages, own) in &gone {
            if self.book.windowed && !own {
                // Windows stay; the span's pages map zeros at the next batch.
                DIRECT_BYTES.fetch_sub((pages * PAGE) as u64, Ordering::Relaxed);
                continue;
            }
            // Buffers of its own go (with windows, its pages map zeros
            // through the windows at the next batch, which never mapped
            // anything else there).
            let buffers = if own {
                &mut self.own_buffers
            } else {
                &mut self.buffers
            };
            let pieces: Vec<usize> = buffers.range(f..f + pages).map(|(&k, _)| k).collect();
            if !pieces.is_empty() {
                DIRECT_BYTES.fetch_sub((pages * PAGE) as u64, Ordering::Relaxed);
            }
            for k in pieces {
                if let Some((buffer, _)) = buffers.remove(&k) {
                    self.let_go_buffers.push(buffer);
                }
            }
        }
        gone
    }

    /// The buffer of the span holding page `page`, and the page it starts at.
    fn buffer_of(&self, page: usize) -> Option<(ID3D12Resource, usize)> {
        let first = self.book.piece_of(page)?;
        let buffers = if self.book.owns(page) {
            &self.own_buffers
        } else {
            &self.buffers
        };
        buffers.get(&first).map(|(b, _)| (b.clone(), first))
    }
}

/// What lookups ask of direct memory's state, one `Arc` a part: rebuilt by
/// the first lookup after a part changed ([`STALE`], [`PARTS`]), which
/// copies only the parts that changed, each kept as disjoint runs. Read
/// through a per-thread copy of the `Arc` ([`with_local`]): a lookup costs
/// a generation check and range queries, no lock (a GTA run: 47k lookups a
/// frame took 17 ms through the state's and the typed ranges' locks).
#[derive(Default, Clone)]
struct Snapshot {
    /// Spans: first page -> pages.
    spans: std::sync::Arc<BTreeMap<usize, usize>>,
    /// First pages of spans of committed memory (heaps of their own).
    backed: std::sync::Arc<std::collections::BTreeSet<usize>>,
    /// Pages shown twice, pages showing memory in no heap, and pages shown
    /// twice that are not the first to show their tile, as disjoint runs:
    /// first page -> end page.
    shared: std::sync::Arc<BTreeMap<usize, usize>>,
    foreign: std::sync::Arc<BTreeMap<usize, usize>>,
    others: std::sync::Arc<BTreeMap<usize, usize>>,
    /// [`TYPED`]: start -> end (bytes), disjoint.
    typed: std::sync::Arc<BTreeMap<usize, usize>>,
    /// With [`windows`]: the spans merged where they lie side by side, and
    /// the pages a window holds (0 without). Spans with buffers of their own
    /// are not in the runs: no window reads them ([`Book::set_own`]).
    runs: std::sync::Arc<BTreeMap<usize, usize>>,
    window_pages: usize,
    /// With [`windows`]: first pages of the spans with buffers of their own.
    own: std::sync::Arc<std::collections::BTreeSet<usize>>,
}

/// The parts of the [`Snapshot`] (bits of [`Book::dirty`] and [`PARTS`]).
const PART_SPANS: u8 = 1;
const PART_SHARED: u8 = 2;
const PART_FOREIGN: u8 = 4;
const PART_OTHERS: u8 = 8;
const PART_BACKED: u8 = 16;
const PART_TYPED: u8 = 32;
const PART_ALL: u8 = 63;

/// Parts changed since the last rebuild took them.
static PARTS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(PART_ALL);

/// `parts` of the [`Snapshot`] changed: the next lookup rebuilds them.
fn parts_changed(parts: u8) {
    PARTS.fetch_or(parts, Ordering::AcqRel);
    let seq = CHANGES.fetch_add(1, Ordering::AcqRel) + 1;
    MY_CHANGE.with(|c| c.set(seq));
    // Memory made or let go, and typed ranges: every thread's lookups see
    // them at once (rare against mappings, whose changes wait for the
    // next submission, [`snapshot_behind`]).
    if parts & !(PART_SHARED | PART_OTHERS | PART_FOREIGN) != 0 {
        CHANGES_AT_MARK.fetch_max(seq, Ordering::AcqRel);
        // With windows no buffer comes or goes with the memory: lookups
        // found before (the window over memory let go, a copy over memory
        // made direct now) are made again.
        if windows() && parts & (PART_SPANS | PART_BACKED) != 0 {
            crate::shadow::lookups_moved();
        }
    }
    mark_stale();
}

/// Changes of the snapshot's parts so far ([`parts_changed`]).
static CHANGES: AtomicU64 = AtomicU64::new(0);
/// [`CHANGES`] when the title last submitted ([`mark`]): lookups made for
/// a submission see every change made before it.
static CHANGES_AT_MARK: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// The last change this thread made ([`CHANGES`]): its own lookups see it.
    static MY_CHANGE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Whether the snapshot must be rebuilt before a lookup: it misses a
/// change made before the title's last submission, or one this thread
/// made. Changes the title makes while preparations of the submissions
/// before run (GTA's loading: ~250 mappings a frame, 1,158 rebuilds a
/// frame) wait for the next submission's lookups, all in one rebuild.
fn snapshot_behind() -> bool {
    if !STALE.load(Ordering::Acquire) {
        return false;
    }
    let need = CHANGES_AT_MARK
        .load(Ordering::Acquire)
        .max(MY_CHANGE.with(std::cell::Cell::get));
    SNAPSHOT_AT.load(Ordering::Acquire) < need || SNAPSHOT_GEN.load(Ordering::Acquire) == 0
}

/// [`CHANGES`] the current snapshot holds.
static SNAPSHOT_AT: AtomicU64 = AtomicU64::new(0);

/// Puts page `p` into the disjoint runs `m`; whether it was not there.
fn run_insert(m: &mut BTreeMap<usize, usize>, p: usize) -> bool {
    if m.range(..=p).next_back().is_some_and(|(_, &e)| p < e) {
        return false;
    }
    let (mut start, mut end) = (p, p + 1);
    if let Some((&s, &e)) = m.range(..p).next_back()
        && e == p
    {
        start = s;
        m.remove(&s);
    }
    if let Some(e) = m.remove(&(p + 1)) {
        end = e;
    }
    m.insert(start, end);
    true
}

/// Takes page `p` out of the disjoint runs `m`; whether it was there.
fn run_remove(m: &mut BTreeMap<usize, usize>, p: usize) -> bool {
    let Some((&s, &e)) = m.range(..=p).next_back() else {
        return false;
    };
    if p >= e {
        return false;
    }
    m.remove(&s);
    if s < p {
        m.insert(s, p);
    }
    if p + 1 < e {
        m.insert(p + 1, e);
    }
    true
}

/// Puts `[a, b)` into the disjoint runs `m`, merged with those it touches;
/// whether anything of it was not there.
fn runs_add(m: &mut BTreeMap<usize, usize>, a: usize, b: usize) -> bool {
    if a >= b || m.range(..=a).next_back().is_some_and(|(_, &e)| e >= b) {
        return false;
    }
    let touching: Vec<usize> = m
        .range(..=b)
        .rev()
        .take_while(|&(_, &e)| e >= a)
        .map(|(&s, _)| s)
        .collect();
    let (mut start, mut end) = (a, b);
    for s in touching {
        if let Some(e) = m.remove(&s) {
            start = start.min(s);
            end = end.max(e);
        }
    }
    m.insert(start, end);
    true
}

/// Takes `[a, b)` out of the disjoint runs `m`; whether any of it was there.
fn runs_cut(m: &mut BTreeMap<usize, usize>, a: usize, b: usize) -> bool {
    let over: Vec<(usize, usize)> = m
        .range(..b)
        .rev()
        .take_while(|&(_, &e)| e > a)
        .map(|(&s, &e)| (s, e))
        .collect();
    for &(s, e) in &over {
        m.remove(&s);
        if s < a {
            m.insert(s, a);
        }
        if e > b {
            m.insert(b, e);
        }
    }
    !over.is_empty()
}

/// Disjoint runs `[start, end)` holding every value of `points` (pages).
#[cfg(test)]
fn runs_of(points: &std::collections::BTreeSet<usize>) -> BTreeMap<usize, usize> {
    let mut out = BTreeMap::new();
    for &p in points {
        run_insert(&mut out, p);
    }
    out
}

/// Whether a disjoint run of `runs` overlaps `[start, end)`.
fn overlaps_runs(runs: &BTreeMap<usize, usize>, start: usize, end: usize) -> bool {
    !runs.is_empty()
        && runs
            .range(..end)
            .next_back()
            .is_some_and(|(_, &e)| e > start)
}

/// What a lookup over a range learns of it ([`classify`]).
const IN_SPAN: u8 = 1;
const WHOLE: u8 = 2;
const SHARED_PAGES: u8 = 4;
const FOREIGN_PAGES: u8 = 8;
const TYPED_BYTES_OVER: u8 = 16;
const BACKED: u8 = 32;
const OTHER_SHOWINGS: u8 = 64;
const IN_WINDOW: u8 = 128;

impl Snapshot {
    /// [`IN_SPAN`] (its first page lies in a span), [`WHOLE`] (all of it
    /// does, in one span), [`SHARED_PAGES`] (asked of ranges outside the
    /// spans too: [`shares`]), [`OTHER_SHOWINGS`], [`FOREIGN_PAGES`],
    /// [`TYPED_BYTES_OVER`], [`BACKED`] for bytes `[start, end)`.
    fn classify(&self, start: usize, end: usize) -> u8 {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE).max(start / PAGE + 1));
        let shared = overlaps_runs(&self.shared, first, last);
        let mut c = if shared { SHARED_PAGES } else { 0 };
        let Some((f, n)) = self.span_of(first) else {
            return c;
        };
        c |= IN_SPAN;
        // With windows: in one window, every page in spans (side by side).
        let one_window =
            self.window_pages > 0 && first / self.window_pages == (last - 1) / self.window_pages;
        if one_window
            && self
                .runs
                .range(..=first)
                .next_back()
                .is_some_and(|(_, &e)| e >= last)
        {
            c |= IN_WINDOW;
        }
        // In one span (and, with windows, in one of its parts, unless it
        // has buffers of its own: then as without windows).
        if last <= f + n
            && (self.window_pages == 0
                || one_window
                || (!self.own.is_empty() && self.own.contains(&f)))
        {
            c |= WHOLE;
        }
        if self.backed.contains(&f) {
            c |= BACKED;
        }
        if shared && overlaps_runs(&self.others, first, last) {
            c |= OTHER_SHOWINGS;
        }
        if overlaps_runs(&self.foreign, first, last) {
            c |= FOREIGN_PAGES;
        }
        if overlaps_runs(&self.typed, start, end.max(start + 1)) {
            c |= TYPED_BYTES_OVER;
        }
        c
    }

    /// The span holding page `page`: its first page and length.
    fn span_of(&self, page: usize) -> Option<(usize, usize)> {
        let (&f, &n) = self.spans.range(..=page).next_back()?;
        (page < f + n).then_some((f, n))
    }

    /// Whether a span over pages `[first, last)` is a reservation for
    /// physical pages (not [`Snapshot::backed`]).
    fn reserved_over(&self, first: usize, last: usize) -> bool {
        let before = self.span_of(first).map(|(f, _)| f);
        before
            .into_iter()
            .chain(self.spans.range(first..last).map(|(&f, _)| f))
            .any(|f| !self.backed.contains(&f))
    }
}

/// Whether a page of `[at, at + len)` lies in a reservation the arena
/// mirrors for physical pages (`XMemVirtualAlloc` placeholders, [`span`]),
/// rather than in committed memory backed by heaps of its own ([`back`]):
/// `crate::watch` leaves such pages to the rules it has for views and
/// placeholders (`TARPON_DIRECT_TEXTURES_TRACKED`).
pub(crate) fn reserved_over(at: usize, len: usize) -> bool {
    if !started() || len == 0 {
        return false;
    }
    let (first, last) = (at / PAGE, (at + len).div_ceil(PAGE));
    with_local(|l| {
        l.snapshot
            .as_deref()
            .is_some_and(|s| s.reserved_over(first, last))
    })
}

static SNAPSHOT: std::sync::RwLock<Option<std::sync::Arc<Snapshot>>> = std::sync::RwLock::new(None);
/// Classifications asked and found in the threads' memos since the last
/// report (added up every 1024 a thread).
static MEMO_COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Lookups by function since the last report, counted when timed
/// ([`TIMED_ONE_IN`]): refuses, covers, shares.
static LOOKUP_KINDS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SNAPSHOT_GEN: AtomicU64 = AtomicU64::new(0);

/// A thread's copy of the [`Snapshot`] and what its lookups found in it
/// ([`classify`]), by range, until the snapshot changes.
struct Local {
    generation: u64,
    snapshot: Option<std::sync::Arc<Snapshot>>,
    /// Classifications asked and found in the memo, added to
    /// [`MEMO_COUNTS`] every 1024.
    asked: u64,
    found: u64,
    /// Direct-mapped by the range's hash: (start, end, generation, class).
    memo: Vec<(usize, usize, u64, u8)>,
}

/// Ranges a thread's memo holds: a frame asks about 16,000 different ones
/// (a GTA run: with 1024, a third of 18,000 lookups were found, and the
/// lookups took 13 ms a frame).
const MEMO: usize = 1 << 16;

thread_local! {
    static LOCAL_SNAPSHOT: std::cell::RefCell<Local> =
        const { std::cell::RefCell::new(Local { generation: 0, snapshot: None, asked: 0, found: 0, memo: Vec::new() }) };
}

/// Whether the [`Snapshot`] misses changes: the next lookup rebuilds it.
static STALE: AtomicBool = AtomicBool::new(true);
/// One rebuild at a time.
static REBUILDING: std::sync::Mutex<()> = std::sync::Mutex::new(());
/// Rebuilds since the last report: count and nanoseconds.
static REBUILDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn mark_stale() {
    STALE.store(true, Ordering::Release);
}

/// Rebuilds the [`Snapshot`] from the state and [`TYPED`], if stale. Not
/// under the state's write lock (as lookups never are).
fn rebuild() {
    let _one = REBUILDING.lock().unwrap_or_else(|e| e.into_inner());
    // Cleared first: a change made while building marks it again.
    if !STALE.swap(false, Ordering::AcqRel) {
        return;
    }
    let t = std::time::Instant::now();
    // Every change up to here set its parts before it was counted.
    let at = CHANGES.load(Ordering::Acquire);
    let prev = SNAPSHOT.read().unwrap_or_else(|e| e.into_inner()).clone();
    let mut parts = PARTS.swap(0, Ordering::AcqRel);
    let mut snap = match &prev {
        Some(p) => Snapshot::clone(p),
        None => {
            parts = PART_ALL;
            Snapshot::default()
        }
    };
    {
        let state = STATE.read().unwrap_or_else(|e| e.into_inner());
        let take = |part: u8| parts & part != 0;
        match state.as_ref() {
            Some(st) => {
                if take(PART_SPANS) {
                    snap.spans = std::sync::Arc::new(st.book.spans.clone());
                    if st.book.windowed {
                        let mut runs = BTreeMap::new();
                        for (&f, &n) in st.book.spans.iter() {
                            if !st.book.own.contains(&f) {
                                runs_add(&mut runs, f, f + n);
                            }
                        }
                        snap.runs = std::sync::Arc::new(runs);
                        snap.window_pages = st.book.piece;
                        snap.own = std::sync::Arc::new(st.book.own.clone());
                    }
                }
                if take(PART_BACKED) {
                    snap.backed = std::sync::Arc::new(st.backs.keys().map(|&a| a / PAGE).collect());
                }
                if take(PART_SHARED) {
                    snap.shared = std::sync::Arc::new(st.book.shared_runs.clone());
                }
                if take(PART_FOREIGN) {
                    snap.foreign = std::sync::Arc::new(st.book.foreign_runs.clone());
                }
                if take(PART_OTHERS) {
                    snap.others = std::sync::Arc::new(st.book.others_runs.clone());
                }
            }
            None => {
                let typed = snap.typed.clone();
                snap = Snapshot {
                    typed,
                    ..Snapshot::default()
                };
            }
        }
    }
    if parts & PART_TYPED != 0 {
        snap.typed = std::sync::Arc::new(TYPED.read().unwrap_or_else(|e| e.into_inner()).clone());
    }
    *SNAPSHOT.write().unwrap_or_else(|e| e.into_inner()) = Some(std::sync::Arc::new(snap));
    SNAPSHOT_AT.fetch_max(at, Ordering::AcqRel);
    SNAPSHOT_GEN.fetch_add(1, Ordering::Release);
    // Lookups found under the snapshot before are made again under this one.
    crate::shadow::lookups_moved();
    REBUILDS[0].fetch_add(1, Ordering::Relaxed);
    REBUILDS[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// This thread's [`Local`], its snapshot the latest.
fn with_local<R>(f: impl FnOnce(&mut Local) -> R) -> R {
    if snapshot_behind() {
        rebuild();
    }
    let generation = SNAPSHOT_GEN.load(Ordering::Acquire);
    LOCAL_SNAPSHOT.with(|l| {
        let mut l = l.borrow_mut();
        if l.generation != generation || l.snapshot.is_none() {
            l.snapshot = SNAPSHOT.read().unwrap_or_else(|e| e.into_inner()).clone();
            l.generation = generation;
        }
        f(&mut l)
    })
}

/// What the latest [`Snapshot`] says of bytes `[start, end)`
/// ([`Snapshot::classify`]), from this thread's memo when it was asked
/// before under the same snapshot: lookups ask the same ranges again and
/// again within a frame.
fn classify(start: usize, end: usize) -> u8 {
    with_local(|l| {
        // The fields apart: the snapshot borrowed, not its `Arc` cloned (a
        // counter all threads would share).
        let Local {
            generation,
            snapshot,
            memo,
            asked,
            found,
        } = l;
        let generation = *generation;
        *asked += 1;
        if *asked >= 1024 {
            MEMO_COUNTS[0].fetch_add(*asked, Ordering::Relaxed);
            MEMO_COUNTS[1].fetch_add(*found, Ordering::Relaxed);
            (*asked, *found) = (0, 0);
        }
        let Some(snap) = snapshot.as_deref() else {
            return 0;
        };
        if memo.is_empty() {
            *memo = vec![(0, 0, u64::MAX, 0); MEMO];
        }
        let mut h = (start as u64) ^ (end as u64).rotate_left(29);
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let slot = &mut memo[(h >> 48) as usize & (MEMO - 1)];
        if slot.0 == start && slot.1 == end && slot.2 == generation {
            *found += 1;
            return slot.3;
        }
        let c = snap.classify(start, end);
        *slot = (start, end, generation, c);
        c
    })
}

/// Read-mostly: lookups on every translation thread read it
/// ([`with_state_read`]); changes write it.
static STATE: std::sync::RwLock<Option<State>> = std::sync::RwLock::new(None);
/// Whether [`State::book`] holds changes not taken yet, or heaps wait to
/// be let go.
static PENDING: AtomicBool = AtomicBool::new(false);

/// Whether the arena's state exists (anything was ever mirrored): with
/// the switch off, never, and the hooks return at once.
static STARTED: AtomicBool = AtomicBool::new(false);
/// Whether some page shows a tile another page shows too.
static SHARED: AtomicBool = AtomicBool::new(false);

fn started() -> bool {
    STARTED.load(Ordering::Acquire)
}

/// Whether the arena mirrors anything (ever did): then title work runs on
/// the host queue its changes are ordered on, not on a second one.
pub(crate) fn active() -> bool {
    started()
}

/// Reads the state, if any (lookups: [`refuses`], [`covers`], [`shares`],
/// [`mark`]), with other readers at once.
fn with_state_read<R>(f: impl FnOnce(&State) -> R) -> Option<R> {
    let guard = STATE.read().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map(f)
}

fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut guard = STATE.write().unwrap_or_else(|e| e.into_inner());
    let state = guard.get_or_insert_with(|| State {
        book: {
            let mut b = Book::default();
            b.set_piece(piece_bytes() / PAGE);
            b.set_windowed(windows());
            b.set_lazy(lazy_unmap());
            b.set_lowest(canon_lowest());
            b
        },
        buffers: BTreeMap::new(),
        own_buffers: BTreeMap::new(),
        let_go_buffers: Vec::new(),
        backs: BTreeMap::new(),
        let_go: Vec::new(),
        retired: Vec::new(),
    });
    STARTED.store(true, Ordering::Release);
    // Switches tests set per thread, asked at every change.
    state.book.set_lazy(lazy_unmap());
    state.book.set_lowest(canon_lowest());
    let r = f(state);
    let parts = std::mem::take(&mut state.book.dirty);
    if parts != 0 {
        parts_changed(parts);
    }

    SHARED.store(!state.book.shared.is_empty(), Ordering::Release);
    // Held heaps are let go at a later batch, empty if need be.
    PENDING.store(
        state.book.has_pending()
            || !REFRESHES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_empty()
            || WROTE_SHARED.load(Ordering::Acquire) > WAITED.load(Ordering::Acquire)
            || !state.let_go.is_empty()
            || !state.let_go_buffers.is_empty()
            || !state.retired.is_empty(),
        Ordering::Release,
    );
    r
}

/// Zeroes the tile of zeros again if shaders wrote into a hole (a title
/// bug, or an unmap racing its work): checked at each hand-off and at the
/// frame report, so later holes read zeros from the next submission on.
fn rezero() {
    if let Some(z) = zeros() {
        // SAFETY: the zero heap's CPU view of one page; a racing GPU write
        // there is a hole's, whose bytes nobody may rely on.
        let words =
            unsafe { std::slice::from_raw_parts_mut(z.cpu_address() as *mut u64, PAGE / 8) };
        if words.iter().any(|&w| w != 0) {
            words.fill(0);
            note(5, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("shaders wrote into unmapped title memory (the arena's tile of zeros): zeroed again"));
        }
    }
}

/// Tests: the arena as if never used (its spans released by the test), so
/// that later tests on the thread pool see the hooks off again.
#[cfg(test)]
pub(crate) fn reset_for_tests() {
    let mut guard = STATE.write().unwrap_or_else(|e| e.into_inner());
    if guard
        .as_ref()
        .is_some_and(|s| s.book.spans.is_empty() && s.backs.is_empty())
    {
        *guard = None;
        // The windows' buffers went with the state.
        WINDOW_VIEWS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        TYPED.write().unwrap_or_else(|e| e.into_inner()).clear();
        TYPED_ANY.store(false, Ordering::Release);
        parts_changed(PART_ALL);
        STARTED.store(false, Ordering::Release);
        SHARED.store(false, Ordering::Release);
        PENDING.store(false, Ordering::Release);
    }
}

/// Counts since the last frame report: batches applied, runs in them,
/// tiles mapped, tiles mapped to zeros, lookups refused over shared pages.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// Bytes of title memory committed direct (spans of committed memory and
/// reservations for physical pages) alive, and committed not direct over
/// the run (`not_direct`), for the frame report.
static DIRECT_BYTES: AtomicU64 = AtomicU64::new(0);
static NOT_DIRECT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Title memory of `len` bytes was committed with the switch on but could
/// not be made direct (`tarpon-hle`'s `XMemVirtualAlloc`): counted.
pub fn not_direct(len: usize) {
    NOT_DIRECT_BYTES.fetch_add(len as u64, Ordering::Relaxed);
}

/// Lookups since the last report over pages showing memory in no GPU heap
/// (kept their copies).
static FOREIGN_LOOKUPS: AtomicU64 = AtomicU64::new(0);

/// The title shows memory in no GPU heap at `[at, at + len)` (`tarpon-hle`:
/// a section of physical pages without a heap), or (`on` false) no longer:
/// the arena cannot mirror it, so lookups there keep their copies.
pub fn foreign(at: usize, len: usize, on: bool) {
    if !started() {
        return;
    }
    with_state(|s| s.book.set_foreign(at / PAGE, len.div_ceil(PAGE), on));
}

/// Shader writes declared into host copies over direct memory since the
/// last report: count and bytes.
static COPY_WRITES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Shaders write `len` bytes of a host copy over direct memory.
pub(crate) fn note_copy_write(len: u64) {
    COPY_WRITES[0].fetch_add(1, Ordering::Relaxed);
    COPY_WRITES[1].fetch_add(len, Ordering::Relaxed);
}

/// [`note_copy_write`] of `[at, at + len)`, counted by why its copy is not
/// the span ([`WHY`]); `own`: a view's own copy ([`crate::shadow`]'s
/// copies of views off their elements).
pub(crate) fn note_copy_write_over(at: usize, len: u64, own: bool) {
    note_copy_write(len);
    let i = match why(classify(at, at + len as usize)) {
        4 if !own => 5,
        i => i,
    };
    COPY_WRITES_WHY[i][0].fetch_add(1, Ordering::Relaxed);
    COPY_WRITES_WHY[i][1].fetch_add(len, Ordering::Relaxed);
}

/// Why a lookup over direct memory keeps a copy, from its classification:
/// typed views' ranges, other showings (pages shown twice that are not the
/// first to show their tile), pages shown twice otherwise, memory in no
/// heap, none of these (another reason: a range past its span).
const WHY: [&str; 6] = [
    "typed views' ranges",
    "other showings",
    "pages shown twice",
    "memory in no heap",
    "none of these: views' own copies (off their elements)",
    "none of these: buffers and windows (a lookup across spans or pieces)",
];

fn why(c: u8) -> usize {
    if c & TYPED_BYTES_OVER != 0 {
        0
    } else if c & OTHER_SHOWINGS != 0 {
        1
    } else if c & SHARED_PAGES != 0 {
        2
    } else if c & FOREIGN_PAGES != 0 {
        3
    } else {
        4
    }
}

/// Shader writes into copies over direct memory since the last report, by
/// [`WHY`] (count, bytes); lookups refused, by [`WHY`].
static COPY_WRITES_WHY: [[AtomicU64; 2]; 6] = [const { [const { AtomicU64::new(0) }; 2] }; 6];
static REFUSED_WHY: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The frame report's line on why lookups over direct memory keep copies.
fn log_why(frames: f64) {
    let refused: Vec<String> = WHY
        .iter()
        .zip(REFUSED_WHY.iter())
        .map(|(w, c)| format!("{w} {:.1}", c.swap(0, Ordering::Relaxed) as f64 / frames))
        .collect();
    let writes: Vec<String> = WHY
        .iter()
        .zip(COPY_WRITES_WHY.iter())
        .map(|(w, c)| {
            format!(
                "{w} {:.1} ({:.1} MB)",
                c[0].swap(0, Ordering::Relaxed) as f64 / frames,
                c[1].swap(0, Ordering::Relaxed) as f64 / frames / 1e6
            )
        })
        .collect();
    tracing::info!(
        "direct memory per frame: lookups refused (copies) by why: {}; shader writes into copies over direct memory by why: {}",
        refused.join(", "),
        writes.join(", ")
    );
    if aliases_on_arena() {
        tracing::info!(
            "direct memory per frame: the launching thread waited {:.2} ms on the CPU for submissions writing pages shown twice (the arena line's event boundaries)",
            BOUNDARY_NS.swap(0, Ordering::Relaxed) as f64 / frames / 1e6
        );
    }
}

/// The host's lookups in direct memory's state ([`refuses`], [`covers`],
/// [`shares`]) since the last report: how many, and nanoseconds in them.
static LOOKUP_TIME: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The preparation's refresh asks (`Batch::add` in `crate::host`) while
/// the arena is in use: how many, and nanoseconds in them, whatever they
/// do (the "refreshes" phase's overhead per ask).
static ASK_TIME: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Times a lookup into [`LOOKUP_TIME`], or an ask into [`ASK_TIME`] (only
/// once the arena is in use).
pub(crate) struct Timed(Option<std::time::Instant>, &'static [AtomicU64; 2]);

/// One call in [`TIMED_ONE_IN`] is timed, and counts for that many: the
/// clock under Wine and Rosetta is not free (112k calls a frame, two clock
/// reads and two shared counters each, in a GTA run).
const TIMED_ONE_IN: u64 = 64;

thread_local! {
    static TICKS: std::cell::Cell<[u64; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// Whether this call of timer `which` is timed ([`TIMED_ONE_IN`]).
fn sampled(which: usize) -> bool {
    started()
        && TICKS.with(|t| {
            let mut v = t.get();
            v[which] = v[which].wrapping_add(1);
            t.set(v);
            v[which].is_multiple_of(TIMED_ONE_IN)
        })
}

impl Timed {
    /// Times a lookup of `kind` (0 refuses, 1 covers, 2 shares).
    fn start(kind: usize) -> Timed {
        let timed = sampled(0);
        if timed {
            LOOKUP_KINDS[kind].fetch_add(TIMED_ONE_IN, Ordering::Relaxed);
        }
        Timed(timed.then(std::time::Instant::now), &LOOKUP_TIME)
    }
}

/// Times a refresh ask ([`ASK_TIME`]).
pub(crate) fn time_ask() -> Timed {
    Timed(sampled(1).then(std::time::Instant::now), &ASK_TIME)
}

impl Drop for Timed {
    fn drop(&mut self) {
        if let Some(t) = self.0 {
            self.1[0].fetch_add(TIMED_ONE_IN, Ordering::Relaxed);
            self.1[1].fetch_add(
                t.elapsed().as_nanos() as u64 * TIMED_ONE_IN,
                Ordering::Relaxed,
            );
        }
    }
}

/// GPU copy-backs of host copies' writes into the spans since the last
/// report (`HostList::flush_direct_backs`, `TARPON_DIRECT_COPY_SYNC`):
/// done (count, bytes), and left out across two pieces (count).
static COPY_BACKS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A host copy's writes went into a span on the GPU (`done`), or could not
/// (a range across two pieces).
pub(crate) fn note_copy_back(done: bool, len: usize) {
    if done {
        COPY_BACKS[0].fetch_add(1, Ordering::Relaxed);
        COPY_BACKS[1].fetch_add(len as u64, Ordering::Relaxed);
    } else {
        COPY_BACKS[2].fetch_add(1, Ordering::Relaxed);
    }
}

/// Copies refreshed on the GPU from the spans since the last report
/// (`refresh_on_gpu`, `TARPON_DIRECT_COPY_SYNC`).
static GPU_REFRESHES: AtomicU64 = AtomicU64::new(0);

/// Copies from the spans into host copies since the last report
/// (`HostList::copy_from_span`, `TARPON_DIRECT_MIRROR`): count and bytes.
static FROM_SPANS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy took `len` bytes from a span on the GPU.
pub(crate) fn note_copy_from_span(len: u64) {
    FROM_SPANS[0].fetch_add(1, Ordering::Relaxed);
    FROM_SPANS[1].fetch_add(len, Ordering::Relaxed);
}

/// Direct writes declared lately (shaders writing a span through its own
/// buffer): the submission number handed over when declared, and the range.
/// A host copy over those bytes asked after them reads them from the span on
/// the GPU (`Shadow::refresh`): its CPU refresh at the preparation came
/// before they ran. Kept until eight submissions after.
static RECENT_WRITES: std::sync::Mutex<std::collections::VecDeque<(u64, usize, usize)>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
static RECENT_ANY: AtomicBool = AtomicBool::new(false);

/// Whether direct writes asked after are taken from the spans on the GPU
/// (`TARPON_DIRECT_MIRROR=1`, off): every ask over direct memory then
/// looks through the writes of eight submissions.
fn mirror() -> bool {
    #[cfg(test)]
    if TEST_MIRROR.with(std::cell::Cell::get) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_DIRECT_MIRROR"))
}

#[cfg(test)]
thread_local! {
    /// The mirror on in this thread's asks ([`mirror`]).
    pub(crate) static TEST_MIRROR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Shaders write `[at, at + len)` of a span directly ([`RECENT_WRITES`]).
pub(crate) fn note_direct_write(at: usize, len: usize) {
    if len == 0 || !mirror() {
        return;
    }
    let mut r = RECENT_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let begun = crate::host::submissions_begun();
    let done = crate::host::submissions_done();
    while r.front().is_some_and(|&(b, ..)| b + 8 < done) {
        r.pop_front();
    }
    if r.len() >= 4096 {
        r.pop_front();
    }
    r.push_back((begun, at, at.saturating_add(len)));
    RECENT_ANY.store(true, Ordering::Release);
}

/// The part of `[at, at + len)` direct writes declared lately cover (from
/// their lowest start to their highest end within it), if any.
pub(crate) fn written_recently(at: usize, len: usize) -> Option<(usize, usize)> {
    if !RECENT_ANY.load(Ordering::Acquire) || len == 0 {
        return None;
    }
    let end = at.saturating_add(len);
    let done = crate::host::submissions_done();
    let r = RECENT_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let (mut lo, mut hi) = (usize::MAX, 0);
    for &(b, s, e) in r.iter() {
        if b + 8 >= done && s < end && at < e {
            lo = lo.min(s.max(at));
            hi = hi.max(e.min(end));
        }
    }
    (lo < hi).then_some((lo, hi))
}

/// Whether host copies over direct memory are kept in step with the spans
/// on the GPU (`TARPON_DIRECT_COPY_SYNC=1`, off): what shaders write into
/// such a copy is copied into the span before the list's next command
/// (`HostList::flush_direct_backs`), and the copies a submission reads are
/// refreshed from the spans at its head ([`note_refresh`]). Off by default:
/// a typed view's declared write is its whole range, and in GTA (mt287)
/// that was 48 GB of copies a frame, each splitting a pass.
pub(crate) fn copy_sync() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_COPY_SYNC.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_DIRECT_COPY_SYNC"))
}

#[cfg(test)]
thread_local! {
    /// [`copy_sync`] on this test's thread.
    pub(crate) static TEST_COPY_SYNC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Host copies over direct memory (typed views' copies of their own,
/// copies of pages shown twice) that a submission being prepared reads:
/// refreshed on the CPU at its preparation, which earlier work still in the
/// air may write through the spans after. So they are refreshed again on
/// the GPU, from the spans, at the head of the submission, after all work
/// before it in the queue's order (the mirror of
/// `HostList::flush_direct_backs`). A direct write earlier in the same
/// submission is not covered yet.
static REFRESHES: std::sync::Mutex<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>> =
    std::sync::Mutex::new(Vec::new());

/// Lists of copies' GPU refreshes, held until their submission is done.
static REFRESH_LISTS: std::sync::Mutex<Vec<(u64, crate::host::HostList)>> =
    std::sync::Mutex::new(Vec::new());

/// A submission being prepared reads `[at, at + len)` of host copy `copy`
/// over direct memory ([`REFRESHES`]).
pub(crate) fn note_refresh(copy: &std::sync::Arc<crate::shadow::Shadow>, at: usize, len: usize) {
    REFRESHES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((copy.clone(), at, len));
    PENDING.store(true, Ordering::Release);
}

/// Copies `refreshes` (host copies over direct memory) from the spans on
/// `queue`, as a list of their own ahead of submission `value`'s lists.
fn refresh_on_gpu(
    queue: &ID3D12CommandQueue,
    value: u64,
    refreshes: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)],
) {
    use crate::backend::HostGpu;
    use windows::core::Interface;
    let Some(host) = crate::host::host() else {
        return;
    };
    let Ok(list) = host.new_list() else { return };
    let mut n = 0u64;
    let mut seen = std::collections::HashSet::new();
    for (copy, at, len) in refreshes {
        let key = (std::sync::Arc::as_ptr(copy) as usize, *at, *len);
        if !seen.insert(key) {
            continue;
        }
        let (a, end) = (*at as u64, (*at + *len) as u64);
        let Some(span) = crate::shadow::find_aliased_covering(a, end).filter(|s| s.is_aliased())
        else {
            continue;
        };
        let len = (*len as u64).min(copy.left(a));
        // SAFETY: an open list; live buffers holding both ranges.
        unsafe {
            list.list.CopyBufferRegion(
                &copy.buffer,
                copy.offset(a),
                &span.buffer,
                span.offset(a),
                len,
            );
        }
        list.keep(&copy.buffer);
        list.keep(&span.buffer);
        n += 1;
    }
    crate::backend::HostCommands::close(&list);
    if n > 0 {
        // SAFETY: a closed list of ours, on the host queue.
        unsafe { queue.ExecuteCommandLists(&[list.list.cast().ok()]) };
        GPU_REFRESHES.fetch_add(n, Ordering::Relaxed);
    }
    let done = crate::host::submissions_done();
    let mut lists = REFRESH_LISTS.lock().unwrap_or_else(|e| e.into_inner());
    lists.retain(|(v, _)| *v > done);
    lists.push((value, list));
}

/// Refreshes of copies over pages shown twice since the last report.
static SHARED_REFRESHES: AtomicU64 = AtomicU64::new(0);

fn note(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Ordering::Relaxed);
}

/// The frame report's line for the arena, per frame over `frames`.
pub(crate) fn log_frame(frames: f64) {
    if !started() {
        return;
    }
    rezero();
    log_why(frames);
    {
        let [nh, dr, nh_ns, dr_ns] = FRESH_GROUPS
            .each_ref()
            .map(|c| c.swap(0, Ordering::Relaxed));
        tracing::info!(
            "title memory arena mapping calls per frame (TARPON_DIRECT_FRESH_NO_HAZARD {}): without a hazard {:.2}, behind the work before them (drained) {:.2}; CPU ms per frame of batches with only hazard-free calls {:.2}, with a drained call {:.2}",
            if fresh_no_hazard() { "on" } else { "off" },
            nh as f64 / frames,
            dr as f64 / frames,
            nh_ns as f64 / 1e6 / frames,
            dr_ns as f64 / 1e6 / frames,
        );
    }
    let lazy = with_state(|s| std::mem::take(&mut s.book.lazy_counts));
    let c = COUNTS
        .each_ref()
        .map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "title memory arena per frame: {:.1} batches, {:.1} runs, {:.0} tiles mapped, {:.0} to zeros; {:.1} lookups over pages shown twice ({:.1} refreshes of copies of them, {:.1} event boundaries), {:.2} holes written; lookups over memory in no heap {:.1}; shader writes into host copies over direct memory {:.1} ({:.2} MB), copied into the spans on the GPU {:.1} ({:.2} MB, {:.1} across pieces left out); lookups in its state {:.0} taking {:.2} ms, refresh asks {:.0} taking {:.2} ms; copies refreshed from the spans on the GPU {:.1}; taken off direct for typed views {:.2} MB; copies taking direct writes from the spans {:.1} ({:.2} MB); lookup state rebuilt {:.1} times taking {:.3} ms; heaps mapped for the first time {:.1}; windows made {} (TARPON_DIRECT_WINDOWS{}); unmaps left mapped {:.1}, of them mapped to zeros as their tile went elsewhere {:.1}, maps found already there {:.1} (TARPON_DIRECT_LAZY_UNMAP{}); lookups by refuses {:.0}, covers {:.0}, shares {:.0}, found in the threads' memos {:.0}%; lookups over pages shown twice that one mapping per tile would serve (TARPON_DIRECT_CANON=count): in place {:.1} ({:.2} MB), through one run elsewhere {:.1} ({:.2} MB), neither {:.1} ({:.2} MB), tiles moved {:.1}; GPU heaps alive {} MB (wired whole once resident); title memory direct {} MB, committed not direct {} MB over the run",
        c[0],
        c[1],
        c[2],
        c[3],
        c[4],
        SHARED_REFRESHES.swap(0, Ordering::Relaxed) as f64 / frames,
        BOUNDARIES.swap(0, Ordering::Relaxed) as f64 / frames,
        c[5],
        FOREIGN_LOOKUPS.swap(0, Ordering::Relaxed) as f64 / frames,
        COPY_WRITES[0].swap(0, Ordering::Relaxed) as f64 / frames,
        COPY_WRITES[1].swap(0, Ordering::Relaxed) as f64 / frames / 1e6,
        COPY_BACKS[0].swap(0, Ordering::Relaxed) as f64 / frames,
        COPY_BACKS[1].swap(0, Ordering::Relaxed) as f64 / frames / 1e6,
        COPY_BACKS[2].swap(0, Ordering::Relaxed) as f64 / frames,
        LOOKUP_TIME[0].swap(0, Ordering::Relaxed) as f64 / frames,
        LOOKUP_TIME[1].swap(0, Ordering::Relaxed) as f64 / frames / 1e6,
        ASK_TIME[0].swap(0, Ordering::Relaxed) as f64 / frames,
        ASK_TIME[1].swap(0, Ordering::Relaxed) as f64 / frames / 1e6,
        GPU_REFRESHES.swap(0, Ordering::Relaxed) as f64 / frames,
        TYPED_BYTES.swap(0, Ordering::Relaxed) as f64 / frames / 1e6,
        FROM_SPANS[0].swap(0, Ordering::Relaxed) as f64 / frames,
        FROM_SPANS[1].swap(0, Ordering::Relaxed) as f64 / frames / 1e6,
        REBUILDS[0].swap(0, Ordering::Relaxed) as f64 / frames,
        REBUILDS[1].swap(0, Ordering::Relaxed) as f64 / frames / 1e6,
        FIRST_HEAPS.swap(0, Ordering::Relaxed) as f64 / frames,
        WINDOWS_MADE.load(Ordering::Relaxed),
        if windows() { "=1" } else { " off" },
        lazy[0] as f64 / frames,
        lazy[1] as f64 / frames,
        lazy[2] as f64 / frames,
        if lazy_unmap() { "=1" } else { " off" },
        LOOKUP_KINDS[0].swap(0, Ordering::Relaxed) as f64 / frames,
        LOOKUP_KINDS[1].swap(0, Ordering::Relaxed) as f64 / frames,
        LOOKUP_KINDS[2].swap(0, Ordering::Relaxed) as f64 / frames,
        {
            let (a, f) = (
                MEMO_COUNTS[0].swap(0, Ordering::Relaxed),
                MEMO_COUNTS[1].swap(0, Ordering::Relaxed),
            );
            if a == 0 {
                0.0
            } else {
                f as f64 * 100.0 / a as f64
            }
        },
        CANON[0][0].swap(0, Ordering::Relaxed) as f64 / frames,
        CANON[0][1].swap(0, Ordering::Relaxed) as f64 / frames / 1e6,
        CANON[1][0].swap(0, Ordering::Relaxed) as f64 / frames,
        CANON[1][1].swap(0, Ordering::Relaxed) as f64 / frames / 1e6,
        CANON[2][0].swap(0, Ordering::Relaxed) as f64 / frames,
        CANON[2][1].swap(0, Ordering::Relaxed) as f64 / frames / 1e6,
        STATE
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .map_or(0, |s| std::mem::take(&mut s.book.moves)) as f64
            / frames,
        crate::alias::HEAP_BYTES.load(Ordering::Relaxed) >> 20,
        DIRECT_BYTES.load(Ordering::Relaxed) >> 20,
        NOT_DIRECT_BYTES.load(Ordering::Relaxed) >> 20
    );
}

/// The most bytes one buffer of a span holds (`TARPON_DIRECT_PIECE_MB`,
/// 2 GiB by default): a longer span has a reserved buffer per piece, and
/// a range across two pieces keeps its copy. Views of a span of many GiB
/// read wrong through one buffer in GTA (a black picture, the GPU
/// 5-15 times slower); the reference cuts its window into 2 GiB strides
/// too (um.rs `STRIDE`).
fn piece_bytes() -> usize {
    static ON: OnceLock<usize> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var(if windows() {
            "TARPON_DIRECT_WINDOW_MB"
        } else {
            "TARPON_DIRECT_PIECE_MB"
        })
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&mb| mb >= 1)
        .map_or(2 << 30, |mb| (mb << 20).next_multiple_of(PAGE))
    })
}

/// Whether direct title memory is mirrored in fixed title-address windows
/// (`TARPON_DIRECT_WINDOWS=1`; `TARPON_DIRECT_WINDOW_MB`, 2048 by
/// default): one reserved buffer of [`piece_bytes`] over each window any
/// span touches, made once, its pages the title's pages at their offset in
/// the window, holes reading zeros. Allocations make no buffer of their
/// own, and a range over spans side by side reads one buffer when it stays
/// in one window (a GTA run: lookups across allocations kept copies, and their
/// writes, 1.9 GB a frame). Windows do not overlap: one page in two buffers
/// would be one tile at two sparse offsets (spike B4).
pub(crate) fn windows() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WINDOWS.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_DIRECT_WINDOWS"))
}

#[cfg(test)]
thread_local! {
    /// Tests: [`windows`] on this thread (for the arena state made on it).
    pub(crate) static TEST_WINDOWS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Tests: [`whole_commits`] on this thread.
    pub(crate) static TEST_WHOLE_COMMITS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests: the bytes a window holds ([`piece_bytes`]), and whether the arena
/// state on this thread is windowed (made after [`TEST_WINDOWS`] was set).
#[cfg(test)]
pub(crate) fn window_bytes_for_tests() -> usize {
    piece_bytes()
}

#[cfg(test)]
pub(crate) fn windowed_for_tests() -> bool {
    with_state(|s| s.book.windowed)
}

/// With [`windows`]: whether title memory `XMemVirtualAlloc` commits across
/// a window line is mirrored whole, by reserved buffers of its own, one per
/// [`piece_bytes`] from its start as without windows, its pages in no
/// window (`TARPON_DIRECT_WHOLE_COMMITS=1`; off by default). Off, the line
/// cuts it: its parts on either side are read through two windows, and a
/// title buffer across the line can be read in place through neither, so
/// its first lookup gives it a host copy for the run. Where the line falls
/// depends on where the title's commit lands, which varies from run to run:
/// Grand Theft Auto VI's 2.2 GB commit took the line 1,368 MB in, in most
/// runs, and 540 MB in, in one, cutting a 90 MB buffer
/// 506-596 MB in, which table and heap views read: 284 MB of refreshes and
/// 18 MB of copy-backs a frame, the world's median 120 ms against 89. With
/// the switch the cuts lie at the commit's own 2 GiB marks, the same in
/// every run (as before windows: no large copy). Lookups
/// across the commit's own edges into memory beside it keep copies, as
/// without windows. Only memory committed where no window maps a tile yet
/// ([`Book::windows_clear`]); reservations for physical pages stay in the
/// windows.
pub(crate) fn whole_commits() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_WHOLE_COMMITS.with(std::cell::Cell::get) {
        return on && windows();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = windows() && crate::switch::on("TARPON_DIRECT_WHOLE_COMMITS");
        if on {
            tracing::info!(
                "direct title memory: commits across a window line are mirrored whole by buffers of their own (TARPON_DIRECT_WHOLE_COMMITS=1)"
            );
        }
        on
    })
}

/// With [`windows`]: the window lines inside `[at, at + len)`, as offsets
/// from `at`.
fn lines_in(at: usize, len: usize) -> Vec<usize> {
    if !windows() || len == 0 {
        return Vec::new();
    }
    let window = piece_bytes();
    (at / window + 1..=(at + len - 1) / window)
        .map(|w| w * window - at)
        .collect()
}

/// Committed memory (`committed`) or a reservation for physical pages
/// `[at, at + len)` that window lines cut: said in the log (the first 64),
/// with where the lines fall in it and whether it got buffers of its own
/// ([`whole_commits`]), so that a run shows where its title buffers can be
/// cut.
fn tell_lines(at: usize, len: usize, lines: &[usize], committed: bool, own: bool) {
    static TOLD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
    if lines.is_empty() || TOLD[usize::from(committed)].fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    let lines: Vec<String> = lines.iter().map(|l| format!("+{} MB", l >> 20)).collect();
    let what = if committed {
        "committed memory"
    } else {
        "a reservation for physical pages"
    };
    let then = if own {
        "mirrored whole by buffers of its own, cut at its own 2 GiB marks (TARPON_DIRECT_WHOLE_COMMITS=1)"
    } else if committed && whole_commits() {
        "cut by the lines: a window still maps tiles over it"
    } else if committed {
        "cut by the lines: a title buffer across one keeps a host copy (TARPON_DIRECT_WHOLE_COMMITS=1 mirrors such memory whole)"
    } else {
        "cut by the lines: a title buffer across one keeps a host copy"
    };
    tracing::info!(
        at = format_args!("{at:#x}"),
        mb = len >> 20,
        lines = %lines.join(", "),
        "direct memory: {what} across window lines, {then}"
    );
}

/// A host copy was made of title buffer `[start, start + len)`: where all
/// of it lies in direct memory, said in the log (the first 64 of a MiB or
/// more), with the window lines it crosses, so that a run shows why.
pub(crate) fn copied_over_spans(start: u64, len: u64) {
    if !started() || len < 1 << 20 {
        return;
    }
    let (at, len) = (start as usize, len as usize);
    let (first, last) = (at / PAGE, (at + len).div_ceil(PAGE));
    let Some(own) = with_state_read(|s| {
        s.book
            .all_in_spans(first, last)
            .then(|| s.book.own_over(first, last))
    })
    .flatten() else {
        return;
    };
    static TOLD: AtomicU64 = AtomicU64::new(0);
    if TOLD.fetch_add(1, Ordering::Relaxed) >= 64 {
        return;
    }
    let lines: Vec<String> = lines_in(at, len)
        .iter()
        .map(|l| format!("+{} MB", l >> 20))
        .collect();
    tracing::info!(
        start = format_args!("{start:#x}"),
        mb = len >> 20,
        lines = %lines.join(", "),
        own,
        "direct memory: a title buffer all in direct memory copied to the host: no one buffer holds it (across window lines, a piece, or spans side by side{})",
        if whole_commits() { "" } else { "; TARPON_DIRECT_WHOLE_COMMITS=1 mirrors commits across window lines whole" }
    );
}

/// The windows' buffers over `[at, at + len)` that are not made yet, made
/// ([`windows`]), and the span's part in each window registered with the
/// in-place buffers: a host copy over the window's buffer at the span's
/// offset, so that everything that asks the in-place buffers (trackers,
/// textures, page tables) sees the span as before. A lookup over spans side
/// by side in one window reads the window's own view ([`window_over`]).
/// False if the host makes no buffer.
fn register_windows(at: usize, len: usize) -> bool {
    let window = piece_bytes();
    let (first, last) = (at / window, (at + len).div_ceil(window));
    for w in first..last {
        let base = w * window;
        let have = with_state(|s| s.buffers.get(&(base / PAGE)).cloned());
        let (buffer, gpu) = match have {
            Some(b) => b,
            None => {
                let Some(buffer) = reserved_buffer(window) else {
                    return false;
                };
                crate::host::name(&buffer, || {
                    format!("direct title memory window {base:#x}+{window:#x}")
                });
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                let kept = with_state(|s| {
                    s.buffers
                        .entry(base / PAGE)
                        .or_insert((buffer, gpu))
                        .clone()
                });
                let view = crate::shadow::Shadow::new_aliased(
                    kept.0.clone(),
                    base as *mut u8,
                    kept.1,
                    base as u64,
                    window as u64,
                    0,
                );
                view.set_sparse();
                WINDOW_VIEWS
                    .write()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(base / PAGE, view);
                WINDOWS_MADE.fetch_add(1, Ordering::Relaxed);
                kept
            }
        };
        // The span's part in this window.
        let (a, b) = (at.max(base), (at + len).min(base + window));
        let part = crate::shadow::Shadow::new_aliased(
            buffer,
            a as *mut u8,
            gpu + (a - base) as u64,
            a as u64,
            (b - a) as u64,
            (a - base) as u64,
        );
        part.set_sparse();
        crate::shadow::register_aliased(part);
    }
    true
}

/// Each window's own view of its whole buffer, by its first page
/// ([`register_windows`]): what a lookup over spans side by side reads.
static WINDOW_VIEWS: std::sync::RwLock<BTreeMap<usize, std::sync::Arc<crate::shadow::Shadow>>> =
    std::sync::RwLock::new(BTreeMap::new());

/// With [`windows`]: the window's view a lookup of `[start, end)` reads when
/// every page of it lies in spans and in one window (spans side by side:
/// no in-place buffer of one span holds it), if any.
pub(crate) fn window_over(start: u64, end: u64) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    if !windows() || !started() || end <= start {
        return None;
    }
    if classify(start as usize, end as usize) & IN_WINDOW == 0 {
        return None;
    }
    let w = start as usize / piece_bytes() * piece_bytes() / PAGE;
    WINDOW_VIEWS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&w)
        .cloned()
}

/// The starts of a span's parts ([`register_windows`]): its start, and each
/// window base inside it.
fn span_parts(at: usize, len: usize) -> Vec<usize> {
    let window = piece_bytes();
    let mut parts = vec![at];
    let mut next = (at / window + 1) * window;
    while next < at + len {
        parts.push(next);
        next += window;
    }
    parts
}

/// Whether the first showing of a tile is the lowest page showing it
/// (`TARPON_DIRECT_CANON_LOWEST=1`; else the first to show it), for the
/// counts of `TARPON_DIRECT_CANON=count` and the frame report's "other
/// showings": a second region showing a first one's tiles is then one run
/// of other showings, whatever order the title mapped their pages in (a
/// GTA run: a lookup of 800 pages mixed first and second showings).
pub(crate) fn canon_lowest() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LOWEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_DIRECT_CANON_LOWEST"))
}

#[cfg(test)]
thread_local! {
    /// Tests: [`canon_lowest`] for the arena state made on this thread.
    pub(crate) static TEST_LOWEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the title's unmaps leave the old tile mapped on the GPU
/// (`TARPON_DIRECT_LAZY_UNMAP=1`, after lobomfz's xmem fork's lazy
/// mappings): an unmapped page keeps reading its last tile until it is
/// mapped again (skipped where it maps the same tile, "already there") or
/// its tile is mapped at another page, when it maps zeros in the same
/// batch, so no tile is at two offsets when the GPU runs (spike B4).
/// Releases still map zeros: their heaps are let go. What read the page
/// after the unmap read zeros before and reads the old bytes now: the title
/// unmapped it, so any read of it is its own bug (on the console, a GPU
/// page fault). In a GTA run, the batch before a stall mapped 2,277 of 2,410 tiles
/// to zeros.
pub(crate) fn lazy_unmap() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_LAZY.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_DIRECT_LAZY_UNMAP"))
}

#[cfg(test)]
thread_local! {
    /// Tests: [`lazy_unmap`] for the arena state made on this thread.
    pub(crate) static TEST_LAZY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests: unmaps left mapped, stale pages zeroed, maps already there.
#[cfg(test)]
pub(crate) fn lazy_counts_for_tests() -> [u64; 3] {
    with_state(|s| s.book.lazy_counts)
}

/// Windows made so far ([`register_windows`]).
static WINDOWS_MADE: AtomicU64 = AtomicU64::new(0);

/// A span's reserved buffers over title memory `[at, at + len)`, one a
/// piece ([`piece_bytes`]), and the host copy over each (registered with
/// the in-place buffers); false if the host makes none. Their tiles are
/// mapped by the batches. With [`windows`], the windows over it instead.
fn register_span(at: usize, len: usize) -> bool {
    if windows() {
        if !register_windows(at, len) {
            return false;
        }
        DIRECT_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        return true;
    }
    let Some(made) = piece_buffers(at, len) else {
        return false;
    };
    with_state(|s| {
        for (start, _, buffer, gpu) in &made {
            s.buffers.insert(start / PAGE, (buffer.clone(), *gpu));
        }
    });
    register_pieces(made, len);
    true
}

/// A span's piece buffers: (start, length, buffer, GPU address).
type Pieces = Vec<(usize, usize, ID3D12Resource, u64)>;

/// Reserved buffers over title memory `[at, at + len)`, one a piece
/// ([`piece_bytes`]); none if the host makes none.
fn piece_buffers(at: usize, len: usize) -> Option<Pieces> {
    let piece = piece_bytes();
    let mut made = Vec::new();
    let mut off = 0;
    while off < len {
        let part = (len - off).min(piece);
        let buffer = reserved_buffer(part)?;
        let start = at + off;
        crate::host::name(&buffer, || {
            format!("direct title memory {start:#x}+{part:#x}")
        });
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        made.push((start, part, buffer, gpu));
        off += part;
    }
    Some(made)
}

/// The host copy over each of a span's piece buffers (`len` bytes in all),
/// registered with the in-place buffers, once the state holds the buffers.
fn register_pieces(made: Pieces, len: usize) {
    for (start, part, buffer, gpu) in made {
        let shadow = crate::shadow::Shadow::new_aliased(
            buffer,
            start as *mut u8,
            gpu,
            start as u64,
            part as u64,
            0,
        );
        // A reserved buffer: on our D3D12 a Metal sparse buffer, of which
        // Metal makes no texture buffer, so typed views of it read copies
        // of their own (`shadow::for_view_of`; GTA's black picture
        // without it).
        shadow.set_sparse();
        crate::shadow::register_aliased(shadow);
    }
    DIRECT_BYTES.fetch_add(len as u64, Ordering::Relaxed);
}

/// Title memory `[at, at + len)` (whole pages, in the title window, in one
/// arena piece) is mirrored from now on: a reservation for physical pages
/// (`XMemVirtualAlloc` placeholders), which reads zeros until pages are
/// mapped there ([`retiled`]). False if it is not.
pub fn span(at: usize, len: usize) -> bool {
    if !enabled() || !at.is_multiple_of(PAGE) || len == 0 || !len.is_multiple_of(PAGE) {
        return false;
    }
    if !in_window(at, len) {
        return false;
    }
    if !with_state(|s| s.book.add_span(at / PAGE, len / PAGE)) {
        return false;
    }
    if !register_span(at, len) {
        with_state(|s| s.unspan(at / PAGE, len / PAGE));
        return false;
    }
    tell_lines(at, len, &lines_in(at, len), false, false);
    true
}

/// Remaps `[at, at + len)` onto fresh anonymous memory (a commit's zeros):
/// what a backing that failed half way leaves behind.
fn restore_anonymous(at: usize, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    // SAFETY: a fresh allocation of ours, released below; its pages stay
    // mapped at `at` after the remap.
    unsafe {
        let fresh = VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        ) as usize;
        if fresh == 0 {
            return;
        }
        let _ = crate::alias::remap(at, fresh, len);
        VirtualFree(fresh as *mut _, 0, MEM_RELEASE);
    }
}

/// Title memory `[at, at + len)` that `XMemVirtualAlloc` just committed
/// read-write (whole pages, unwritten yet) is backed by GPU heaps: the
/// title's range is remapped onto them, and the arena maps their tiles: a
/// span of its own. True and nothing done if a span holds it already (a
/// commit again); false (nothing changed) if it cannot be.
pub fn back(at: usize, len: usize) -> bool {
    if !enabled() || !at.is_multiple_of(PAGE) || len == 0 || !len.is_multiple_of(PAGE) {
        return false;
    }
    if !in_window(at, len) {
        return false;
    }
    let (first, n) = (at / PAGE, len / PAGE);
    // In a span already: committed again (spans of reservations for
    // physical pages take no commits), which keeps what it holds.
    match with_state(|s| (s.book.span_of(first, n), s.book.overlaps(first, n))) {
        (Some(_), _) => return true,
        (None, true) => return false,
        (None, false) => {}
    }
    let Some(host) = crate::host::host() else {
        return false;
    };
    if !heap_room(len) {
        return false;
    }
    let mut heaps = Vec::new();
    let mut off = 0;
    while off < len {
        let part = (len - off).min(HEAP_MOST);
        match PhysicalHeap::new(&host.device, part) {
            Ok(heap) => heaps.push(heap),
            Err(error) => {
                tracing::warn!(at = format_args!("{at:#x}"), len, %error, "no GPU heap for direct title memory; keeping it as before");
                return false;
            }
        }
        off += part;
    }
    let mut off = 0;
    for (i, heap) in heaps.iter().enumerate() {
        let part = (len - off).min(HEAP_MOST);
        // SAFETY: the title's fresh commit, which nothing reads or writes
        // yet; the heap outlives the view (held in `backs` until released).
        if !unsafe { heap.alias_view(at + off, 0, part) } {
            tracing::warn!(
                at = format_args!("{:#x}", at + off),
                part,
                "remapping title memory onto a GPU heap failed; keeping it as before"
            );
            if i > 0 {
                restore_anonymous(at, off);
            }
            return false;
        }
        off += part;
    }
    let tiles: Vec<Option<Mapped<Heap>>> = heaps
        .iter()
        .flat_map(|h| (0..(h.len() / PAGE) as u32).map(move |t| Some((Heap(h._heap.clone()), t))))
        .collect();
    // Across a window line: mirrored whole by buffers of its own, with the
    // switch, where no window maps a tile over it yet. Decided with the
    // span, its buffers in the state with it, before any batch takes its
    // pages (a batch maps runs only where their buffer is there).
    let lines = lines_in(at, len);
    let pieces = if !lines.is_empty() && whole_commits() {
        piece_buffers(at, len)
    } else {
        None
    };
    let added = with_state(|s| {
        let own = pieces.is_some() && s.book.windows_clear(first, n);
        if !s.book.add_span(first, n) {
            return None;
        }
        if own {
            s.book.set_own(first);
            for (start, _, buffer, gpu) in pieces.iter().flatten() {
                s.own_buffers.insert(start / PAGE, (buffer.clone(), *gpu));
            }
        }
        s.book.show(first, &tiles);
        s.backs.insert(at, heaps);
        s.book.dirty |= PART_BACKED;
        Some(own)
    });
    let Some(own) = added else {
        restore_anonymous(at, len);
        return false;
    };
    let registered = match pieces {
        Some(pieces) if own => {
            register_pieces(pieces, len);
            true
        }
        _ => register_span(at, len),
    };
    if !registered {
        with_state(|s| {
            s.unspan(first, n);
            if let Some(h) = s.backs.remove(&at) {
                s.let_go.extend(h);
            }
        });
        restore_anonymous(at, len);
        return false;
    }
    tell_lines(at, len, &lines, true, own);
    true
}

/// The title releases the allocation at `at` (`len` bytes, 0: the whole
/// allocation as the host knows it): the spans in it are no longer
/// mirrored, their pages map zeros at the next batch, and the heaps behind
/// them go once the work before that batch is done.
pub fn released(at: usize, len: usize) {
    if at == 0 || !started() {
        return;
    }
    let len = if len == 0 {
        crate::watch::allocation_len(at).max(PAGE)
    } else {
        len
    };
    let gone = with_state(|s| {
        let gone = s.unspan(at / PAGE, len.div_ceil(PAGE));
        let backed: Vec<usize> = s.backs.range(at..at + len).map(|(&a, _)| a).collect();
        for a in backed {
            if let Some(h) = s.backs.remove(&a) {
                s.book.dirty |= PART_BACKED;
                s.let_go.extend(h);
            }
        }
        gone
    });
    let piece = piece_bytes();
    for (first, pages, own) in gone {
        let (start, end) = (first * PAGE, (first + pages) * PAGE);
        // With windows, the span's parts in its windows (the windows stay),
        // unless it had buffers of its own ([`Book::set_own`]).
        let parts: Vec<usize> = if windows() && !own {
            span_parts(start, end - start)
        } else {
            (start..end).step_by(piece).collect()
        };
        for at in parts {
            crate::shadow::unregister_aliased(at as u64);
        }
    }
    // What typed views used there was the released memory: a new
    // allocation at the address is direct again at once (GTA reuses them).
    forget_typed(at, len);
}

/// The title decommits `[at, at + len)` (`VirtualFree` with
/// `MEM_DECOMMIT`; `len` 0: the whole allocation at `at`). What of it is
/// committed direct memory keeps its pages, zeroed as a commit again would
/// find them: Wine decommits by mapping fresh memory of its own there,
/// which is no longer the heap the arena maps (#1013's spike, B3 in Wine).
/// Returns the parts left for the caller to decommit (all of the range
/// when none of it is direct).
pub fn decommitting(at: usize, len: usize) -> Vec<(usize, usize)> {
    // Windows' granularity of a decommit: the 4 KiB pages the range touches.
    const SYSTEM_PAGE: usize = 4 << 10;
    let whole = || vec![(at, len)];
    if at == 0 || !started() {
        return whole();
    }
    let backed: Vec<(usize, usize)> = with_state_read(|s| {
        s.backs
            .range(..at.saturating_add(len.max(1)))
            .map(|(&a, heaps)| (a, heaps.iter().map(PhysicalHeap::len).sum::<usize>()))
            .filter(|&(a, l)| a + l > at)
            .collect()
    })
    .unwrap_or_default();
    let from = at & !(SYSTEM_PAGE - 1);
    let to = if len == 0 {
        match backed.iter().find(|&&(a, _)| a == at) {
            Some(&(a, l)) => a + l,
            None => return whole(),
        }
    } else {
        at.saturating_add(len).next_multiple_of(SYSTEM_PAGE)
    };
    let kept: Vec<(usize, usize)> = backed
        .iter()
        .filter_map(|&(a, l)| {
            let (x, y) = (from.max(a), to.min(a + l));
            (x < y).then_some((x, y))
        })
        .collect();
    if kept.is_empty() {
        return whole();
    }
    for &(a, b) in &kept {
        // Plain aligned 8-byte stores where not zero yet: the first one
        // into a guarded page faults, and Rosetta resumes those.
        for page in (a..b).step_by(SYSTEM_PAGE) {
            let words = page as *mut u64;
            let n = SYSTEM_PAGE / 8;
            // SAFETY: committed direct memory (a heap's pages) the title is
            // decommitting, so it writes nothing there now.
            if (0..n).all(|k| unsafe { words.add(k).read_volatile() } == 0) {
                continue;
            }
            for k in 0..n {
                // SAFETY: as above.
                unsafe { words.add(k).write_volatile(0) };
            }
        }
    }
    if len == 0 {
        return Vec::new();
    }
    let mut rest = Vec::new();
    let mut next = from;
    for &(a, b) in &kept {
        if a > next {
            rest.push((next, a - next));
        }
        next = next.max(b);
    }
    if next < to {
        rest.push((next, to - next));
    }
    rest
}

/// The title's memory `[at, at + len)` now shows `tiles` (one per page;
/// `None` nothing): the arena maps them at the next batch, where it
/// mirrors that memory.
pub(crate) fn retiled(at: usize, len: usize, tiles: &[Option<crate::alias::Tile>]) {
    if !at.is_multiple_of(PAGE) || !started() {
        return;
    }
    let n = (len / PAGE).min(tiles.len());
    let mapped: Vec<Option<Mapped<Heap>>> = tiles[..n]
        .iter()
        .map(|t| t.as_ref().map(|t| (Heap(t.heap.clone()), t.index)))
        .collect();
    let shared_before = with_state(|s| {
        let before = s.book.shares(at / PAGE, n);
        s.book.show(at / PAGE, &mapped);
        // A lower page now shows a tile first ([`canon_lowest`]): only the
        // counts look at which showing is first here.
        s.book.moved.clear();
        before != s.book.shares(at / PAGE, n)
    });
    // Lookups over pages that are shown twice now (or no longer) are made again.
    if shared_before {
        crate::shadow::lookups_moved();
    }
}

/// Whether a lookup of `[start, end)` must not use the span over the arena
/// holding it: some page of it shows a tile another page shows too (spike B4).
pub(crate) fn refuses(start: u64, end: u64) -> bool {
    let _timed = Timed::start(0);
    let refused = refuses_timed(start, end);
    if refused {
        REFUSED_WHY[why(classify(start as usize, end as usize))].fetch_add(1, Ordering::Relaxed);
    }
    refused
}

fn refuses_timed(start: u64, end: u64) -> bool {
    if !started() {
        return false;
    }
    let c = classify(start as usize, end as usize);
    // In-place memory that is not direct (our D3D12's wraps) is not ours.
    if c & IN_SPAN == 0 {
        return false;
    }
    let (shared, foreign) = (c & SHARED_PAGES != 0, c & FOREIGN_PAGES != 0);
    let (first, last) = (
        start as usize / PAGE,
        (end as usize).div_ceil(PAGE).max(start as usize / PAGE + 1),
    );
    if shared {
        note(4, 1);
        if canon_count() {
            let (one, moved) =
                with_state_read(|s| s.book.canon_run(first, last)).unwrap_or((false, false));
            let len = end.saturating_sub(start);
            let i = if !one {
                2
            } else if moved {
                1
            } else {
                0
            };
            CANON[i][0].fetch_add(1, Ordering::Relaxed);
            CANON[i][1].fetch_add(len, Ordering::Relaxed);
        }
    }
    if foreign {
        FOREIGN_LOOKUPS.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    if c & TYPED_BYTES_OVER != 0 {
        return true;
    }
    // Pages shown twice keep copies unless they stay on the arena.
    shared && !aliases_on_arena()
}

/// Whether pages shown at two addresses stay on the arena: one heap tile
/// mapped at each address's offset, as the reference shows one pool page at
/// every address (`TARPON_DIRECT_ALIASES=1`; off by default until measured: off keeps them off it, with host
/// copies). A GPU write through one offset and a read through another are
/// coherent only across an event boundary (spike B4): a submission whose
/// shaders may write such pages has the next one wait for it on the GPU
/// ([`launched`]).
pub(crate) fn aliases_on_arena() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ALIASES.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_DIRECT_ALIASES"))
}

#[cfg(test)]
thread_local! {
    /// [`aliases_on_arena`] on this test's thread.
    pub(crate) static TEST_ALIASES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether some page shows a tile another page shows too.
pub(crate) fn any_shared() -> bool {
    SHARED.load(Ordering::Acquire)
}

/// The last host submission whose shaders may write pages shown twice
/// (0: none), and the last one a later submission waited for on the GPU.
static WROTE_SHARED: AtomicU64 = AtomicU64::new(0);
static WAITED: AtomicU64 = AtomicU64::new(0);
/// Event boundaries put in since the last frame report, and the time the
/// launching thread waited on the CPU for the submissions before them.
static BOUNDARIES: AtomicU64 = AtomicU64::new(0);
static BOUNDARY_NS: AtomicU64 = AtomicU64::new(0);

/// Host submission `value` was handed over; `writes_shared`: its shaders
/// may write pages shown at two addresses (`HostList::writes_shared_direct`).
/// The next submission then waits for it on the GPU before it runs
/// ([`take`]).
pub(crate) fn launched(value: u64, writes_shared: bool) {
    if writes_shared && aliases_on_arena() {
        WROTE_SHARED.fetch_max(value, Ordering::AcqRel);
        PENDING.store(true, Ordering::Release);
    }
}

/// Whether some page of `[at, at + len)` shows a tile another page shows
/// too (cheap when none does).
pub(crate) fn shares(at: usize, len: usize) -> bool {
    let _timed = Timed::start(2);
    if !SHARED.load(Ordering::Acquire) {
        return false;
    }
    classify(at, at + len.max(1)) & SHARED_PAGES != 0
}

/// A host copy over pages shown twice was brought up to date while a flight
/// may write them through the other address (counted).
pub(crate) fn note_shared_refresh() {
    SHARED_REFRESHES.fetch_add(ASKS_ONE_IN, Ordering::Relaxed);
}

/// Refresh asks look whether their copy lies over pages shown twice (a
/// count for the frame report) once in this many, counting for that many
/// (65k asks a frame in GTA); every time in tests.
const ASKS_ONE_IN: u64 = if cfg!(test) { 1 } else { 16 };

/// Whether this refresh ask counts pages shown twice ([`ASKS_ONE_IN`]).
pub(crate) fn ask_counted() -> bool {
    if ASKS_ONE_IN == 1 {
        return true;
    }
    thread_local! {
        static N: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }
    N.with(|n| {
        let v = n.get().wrapping_add(1);
        n.set(v);
        v.is_multiple_of(ASKS_ONE_IN)
    })
}

/// Whether all of `[at, at + len)` is mirrored by the arena.
pub(crate) fn covers(at: usize, len: usize) -> bool {
    let _timed = Timed::start(1);
    if !started() {
        return false;
    }
    classify(at, at + len.max(1)) & WHOLE != 0
}

/// The arena changes a host submission (number `value`) waits for: taken
/// at its hand-off, in hand-off order, and applied on its queue just
/// before its lists ([`apply`]).
pub(crate) struct Batch {
    /// Runs, each with its span's buffer and the page it starts at. Runs
    /// over spans let go since are left out: their buffers go.
    runs: Vec<(ID3D12Resource, usize, Run<Heap>)>,
    gone: Vec<ID3D12Heap>,
    let_go: Vec<PhysicalHeap>,
    let_go_buffers: Vec<ID3D12Resource>,
    value: u64,
    /// The earlier submission this one waits for on the GPU first: it may
    /// have written pages shown twice that this one reads through another
    /// address (spike B4).
    wait: Option<u64>,
    /// Host copies over direct memory the submission reads, brought up to
    /// date on the GPU from the spans before its lists
    /// ([`crate::direct::note_refresh`]).
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
}

/// The title submits lists now (`crate::queue`): the lookups made for them
/// see every change of the arena's made before ([`snapshot_behind`]).
pub(crate) fn submitting() {
    if !started() {
        return;
    }
    CHANGES_AT_MARK.fetch_max(CHANGES.load(Ordering::Acquire), Ordering::AcqRel);
}

/// The changes not taken yet, for host submission `value` (every change
/// made before its hand-off); `None` if there are none.
pub(crate) fn take(value: u64) -> Option<Batch> {
    static HANG: crate::hang::Label =
        crate::hang::Label("direct memory's mapping batch before a submission");
    let _batch = crate::hang::within(&HANG);
    if started() {
        rezero();
    }
    if !PENDING.load(Ordering::Acquire) {
        return None;
    }
    let wrote = WROTE_SHARED.load(Ordering::Acquire);
    let wait = (wrote != 0 && wrote < value && WAITED.fetch_max(wrote, Ordering::AcqRel) < wrote)
        .then_some(wrote);
    let batch = with_state(|s| {
        let (runs, gone) = s.book.take(None);
        let runs = runs
            .into_iter()
            .filter_map(|run| {
                let page = match &run {
                    Run::Tiles { page, .. } | Run::Zeros { page, .. } => *page,
                };
                let (buffer, first) = s.buffer_of(page)?;
                Some((buffer, first, run))
            })
            .collect();
        Batch {
            runs,
            gone: gone.into_iter().map(|(h, _)| h.0).collect(),
            let_go: std::mem::take(&mut s.let_go),
            let_go_buffers: std::mem::take(&mut s.let_go_buffers),
            value,
            wait,
            refreshes: Vec::new(),
        }
    });
    let mut batch = batch;
    batch.refreshes = std::mem::take(&mut *REFRESHES.lock().unwrap_or_else(|e| e.into_inner()));
    Some(batch)
}

/// `TARPON_DIRECT_WAIT_GPU=1` (with `TARPON_D3D12_WAIT_BOUNDARY=1`): the
/// wait for the writer of pages shown twice is the queue's event boundary
/// on the GPU (our D3D12's `Wait`, `tiles::reserved::boundary`), not a CPU
/// spin on the host fence. The spin held the launching thread until the
/// flight before it was done (44 ms a call in the boat save).
fn boundary_replaces_cpu_wait() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let ask = crate::switch::on("TARPON_DIRECT_WAIT_GPU");
        let boundary = std::env::var("TARPON_D3D12_WAIT_BOUNDARY").ok();
        let on = replaces_cpu_wait(ask, boundary.as_deref());
        if ask && !on {
            tracing::warn!(
                "TARPON_DIRECT_WAIT_GPU=1 needs TARPON_D3D12_WAIT_BOUNDARY=1 (the GPU-side event boundary): the CPU wait stays"
            );
        } else if on {
            tracing::info!(
                "TARPON_DIRECT_WAIT_GPU=1: a submission behind a writer of pages shown twice waits on the GPU (event boundary), not on the CPU"
            );
        }
        on
    })
}

/// `TARPON_D3D12_WAIT_BOUNDARY=cond`: our D3D12 puts a boundary at the
/// title's `Wait`s only where tiles have two addresses, and this module's own
/// waits for writers of shown-twice pages stay CPU waits.
fn boundary_cond() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_D3D12_WAIT_BOUNDARY").is_ok_and(|v| v == "cond"))
}

/// Whether the event boundary stands in for the CPU wait: asked for, and our
/// D3D12 puts the boundary at every `Wait` (`=1`).
fn replaces_cpu_wait(ask: bool, boundary: Option<&str>) -> bool {
    ask && boundary == Some("1")
}

/// Maps `batch` on `queue`, in the queue's order before the work handed to
/// it next: one `UpdateTileMappings` per span buffer and heap, runs over
/// fresh pages marked as hazard free. Then lets go of what earlier batches
/// held whose submissions are done.
pub(crate) fn apply(queue: &ID3D12CommandQueue, batch: Batch) {
    use windows::core::Interface;
    if let Some(v) = batch.wait
        && let Some(host) = crate::host::host()
    {
        // `TARPON_D3D12_WAIT_BOUNDARY=cond`: the writer of pages shown twice
        // is waited for on the CPU below (the documented coherent way), and
        // this `Wait` is left out, so no event boundary is put in for it:
        // the boundary of `cond` is for the title's own waits.
        if !boundary_cond() {
            // SAFETY: our fence; the queue waits for a value it signals.
            let _ = unsafe { queue.Wait(host.submission_fence(), v) };
        }
        // Our D3D12 holds nothing back for a queue's Wait, and on Metal a
        // write through one address of a tile is read through another only
        // once the writer is done as the CPU sees it (or behind an event;
        // `tiles.rs`'s "written through the heap's placed buffer, read
        // through the reserved buffer in the same list: stale"): waited
        // for here.
        if aliases_on_arena() && !boundary_replaces_cpu_wait() {
            let started = std::time::Instant::now();
            // SAFETY: our fence.
            while unsafe { host.submission_fence().GetCompletedValue() } < v
                && started.elapsed().as_secs() < 10
            {
                std::thread::yield_now();
            }
            BOUNDARY_NS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        BOUNDARIES.fetch_add(1, Ordering::Relaxed);
    }
    let zero = zeros().and_then(|z| z.tile(0));
    // (buffer, heap, fresh, zeros) → regions (tile in the buffer, tile in
    // the heap, count).
    let mut groups: Vec<Group> = Vec::new();
    let (mut tiles, mut zeros) = (0u64, 0u64);
    for (buffer, first, run) in &batch.runs {
        let (page, heap, tile, count, fresh, is_zero) = match run {
            Run::Tiles {
                page,
                heap,
                tile,
                count,
                fresh,
            } => (*page, heap.0.clone(), *tile, *count, *fresh, false),
            Run::Zeros { page, count } => {
                let Some(z) = &zero else { continue };
                (*page, z.heap.clone(), z.index(), *count, false, true)
            }
        };
        if is_zero {
            zeros += u64::from(count);
        } else {
            tiles += u64::from(count);
        }
        let x = (page - first) as u32;
        match groups
            .iter_mut()
            .find(|g| g.0 == *buffer && g.1 == heap && g.2 == fresh && g.3 == is_zero)
        {
            Some(g) => g.4.push((x, tile, count)),
            None => groups.push((buffer.clone(), heap, fresh, is_zero, vec![(x, tile, count)])),
        }
    }
    // Heaps whose tiles this batch maps for the first time (a placement
    // heap is wired whole once the GPU uses it, spike A3: the first mapping
    // of a heap may wait for that; a GTA run's GPU timeout).
    let mut first_heaps: Vec<(usize, u64, u64)> = Vec::new();
    {
        let mut seen = MAPPED_HEAPS.lock().unwrap_or_else(|e| e.into_inner());
        for (_, heap, _, is_zero, regions) in &groups {
            let key = heap.as_raw() as usize;
            if !*is_zero && seen.insert(key) {
                // SAFETY: a live heap.
                let size = unsafe { heap.GetDesc() }.SizeInBytes;
                first_heaps.push((key, size, regions.iter().map(|r| u64::from(r.2)).sum()));
            }
        }
    }
    let largest = groups
        .iter()
        .flat_map(|g| g.4.iter().map(|r| r.2))
        .max()
        .unwrap_or(0);
    let started = std::time::Instant::now();
    let mut calls = 0u32;
    for (buffer, heap, fresh, is_zero, regions) in &groups {
        // At most `map_chunk` tiles a call: a run longer than that is cut.
        let chunk = map_chunk();
        let mut cut: Vec<(u32, u32, u32)> = Vec::with_capacity(regions.len());
        for &(x, t, n) in regions {
            let mut done = 0;
            while done < n {
                let k = (n - done).min(chunk);
                cut.push((x + done, if *is_zero { t } else { t + done }, k));
                done += k;
            }
        }
        let mut calls_of: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new()];
        let mut in_call = 0u32;
        for r in cut {
            if in_call + r.2 > chunk && !calls_of.last().is_some_and(Vec::is_empty) {
                calls_of.push(Vec::new());
                in_call = 0;
            }
            in_call += r.2;
            calls_of.last_mut().unwrap().push(r);
        }
        for regions in &calls_of {
            calls += 1;
            let starts: Vec<D3D12_TILED_RESOURCE_COORDINATE> = regions
                .iter()
                .map(|&(x, _, _)| D3D12_TILED_RESOURCE_COORDINATE {
                    X: x,
                    ..Default::default()
                })
                .collect();
            let sizes: Vec<D3D12_TILE_REGION_SIZE> = regions
                .iter()
                .map(|&(_, _, n)| D3D12_TILE_REGION_SIZE {
                    NumTiles: n,
                    ..Default::default()
                })
                .collect();
            let flags: Vec<D3D12_TILE_RANGE_FLAGS> = regions
                .iter()
                .map(|_| {
                    if *is_zero {
                        D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE
                    } else {
                        D3D12_TILE_RANGE_FLAG_NONE
                    }
                })
                .collect();
            let offsets: Vec<u32> = regions.iter().map(|&(_, t, _)| t).collect();
            let counts: Vec<u32> = regions.iter().map(|&(_, _, n)| n).collect();
            let n = regions.len() as u32;
            // SAFETY: regions of a live reserved buffer onto a live heap's
            // tiles (held by the book or this batch until done).
            unsafe {
                queue.UpdateTileMappings(
                    buffer,
                    n,
                    Some(starts.as_ptr()),
                    Some(sizes.as_ptr()),
                    heap,
                    n,
                    Some(flags.as_ptr()),
                    Some(offsets.as_ptr()),
                    Some(counts.as_ptr()),
                    if *fresh && (!crate::release_exact::enabled() || fresh_no_hazard()) {
                        D3D12_TILE_MAPPING_FLAG_NO_HAZARD
                    } else {
                        D3D12_TILE_MAPPING_FLAG_NONE
                    },
                );
            }
        }
    }
    let took = started.elapsed();
    {
        // Calls with and without NO_HAZARD (`TARPON_DIRECT_FRESH_NO_HAZARD`):
        // our D3D12 drains every committed command buffer before a call
        // without it (`TARPON_D3D12_TILES_CPU_WAIT=2`).
        let suppressed = crate::release_exact::enabled() && !fresh_no_hazard();
        let no_hazard = groups.iter().filter(|g| g.2 && !g.3 && !suppressed).count() as u64;
        let drained = groups.len() as u64 - no_hazard;
        FRESH_GROUPS[0].fetch_add(no_hazard, Ordering::Relaxed);
        FRESH_GROUPS[1].fetch_add(drained, Ordering::Relaxed);
        let k = if drained > 0 { 3 } else { 2 };
        FRESH_GROUPS[k].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }
    crate::slow_frames::add(
        crate::slow_frames::Counter::MapBatch,
        took.as_nanos() as u64,
    );
    if tiles + zeros >= MAP_LOG_TILES || took.as_millis() >= 20 || !first_heaps.is_empty() {
        let heaps: Vec<String> = first_heaps
            .iter()
            .map(|&(h, size, n)| format!("{h:#x} ({} MB, {n} tiles)", size >> 20))
            .collect();
        tracing::warn!(
            "direct memory: a mapping batch before submission {}: {} runs, {} tiles, {} to zeros, the longest run {} tiles, {} calls (at most {} tiles each), {:.2} ms on the CPU; heaps mapped for the first time: {}",
            batch.value,
            batch.runs.len(),
            tiles,
            zeros,
            largest,
            calls,
            map_chunk(),
            took.as_secs_f64() * 1e3,
            if heaps.is_empty() {
                "none".to_string()
            } else {
                heaps.join(", ")
            }
        );
    }
    if !first_heaps.is_empty() {
        FIRST_HEAPS.fetch_add(first_heaps.len() as u64, Ordering::Relaxed);
    }
    if !batch.refreshes.is_empty() {
        refresh_on_gpu(queue, batch.value, &batch.refreshes);
    }
    if !batch.runs.is_empty() {
        note(0, 1);
    }
    note(1, batch.runs.len() as u64);
    note(2, tiles);
    note(3, zeros);
    let done = crate::host::submissions_done();
    // `TARPON_DIRECT_RETIRE_EXACT=1`: what this batch lets go (heaps taken
    // out of mappings, heaps of released allocations, buffers of spans let
    // go) goes through the host's retire path, not the "submission `value`
    // is done" rule below. Work prepared against the arena as it was before
    // the change, but launched after this batch's submission, names those
    // buffers by GPU address; the rule frees them once submission `value`
    // is done, behind that work. The retire path waits for every
    // submission being prepared (`TARPON_GPU_RELEASE_EXACT=1`'s spans).
    let mut batch = batch;
    if retire_exact()
        && (!batch.gone.is_empty() || !batch.let_go.is_empty() || !batch.let_go_buffers.is_empty())
    {
        RETIRE_EXACT_BATCHES.fetch_add(1, Ordering::Relaxed);
        RETIRE_EXACT_BUFFERS.fetch_add(batch.let_go_buffers.len() as u64, Ordering::Relaxed);
        RETIRE_EXACT_HEAPS.fetch_add(
            (batch.gone.len() + batch.let_go.len()) as u64,
            Ordering::Relaxed,
        );
        crate::host::retire_any((
            std::mem::take(&mut batch.gone),
            std::mem::take(&mut batch.let_go),
            std::mem::take(&mut batch.let_go_buffers),
        ));
        log_retire_exact();
    }
    let gone = with_state(|s| {
        if !batch.gone.is_empty() || !batch.let_go.is_empty() || !batch.let_go_buffers.is_empty() {
            s.retired
                .push((batch.value, batch.gone, batch.let_go, batch.let_go_buffers));
        }
        let (gone, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut s.retired)
            .into_iter()
            .partition(|r| r.0 <= done);
        s.retired = kept;
        gone
    });
    // The heaps and buffers go outside the lock.
    drop(gone);
}

/// `TARPON_DIRECT_RETIRE_EXACT=1` (off by default): see [`apply`]. Use it
/// with `TARPON_GPU_RELEASE_EXACT=1`, whose spans it waits for.
fn retire_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_DIRECT_RETIRE_EXACT");
        if on {
            tracing::info!(
                spans = crate::release_exact::enabled(),
                "TARPON_DIRECT_RETIRE_EXACT=1: what direct memory lets go waits like the other retired objects (every submission prepared meanwhile)"
            );
        }
        on
    })
}

static RETIRE_EXACT_BATCHES: AtomicU64 = AtomicU64::new(0);
static RETIRE_EXACT_BUFFERS: AtomicU64 = AtomicU64::new(0);
static RETIRE_EXACT_HEAPS: AtomicU64 = AtomicU64::new(0);

/// One line every 5 s of what [`apply`] handed to the retire path.
fn log_retire_exact() {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    if last.is_some_and(|t| now.duration_since(t).as_secs() < 5) {
        return;
    }
    *last = Some(now);
    drop(last);
    tracing::info!(
        batches = RETIRE_EXACT_BATCHES.load(Ordering::Relaxed),
        buffers = RETIRE_EXACT_BUFFERS.load(Ordering::Relaxed),
        heaps = RETIRE_EXACT_HEAPS.load(Ordering::Relaxed),
        "direct memory retire exact: batches, span buffers and heaps handed to the retire path so far"
    );
}

#[cfg(test)]
thread_local! {
    /// Tests: [`map_chunk`] for batches applied on this thread.
    pub(crate) static TEST_MAP_CHUNK: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Heaps whose tiles a batch mapped already, by pointer ([`apply`]).
static MAPPED_HEAPS: std::sync::Mutex<std::collections::BTreeSet<usize>> =
    std::sync::Mutex::new(std::collections::BTreeSet::new());
/// Heaps first mapped since the last report.
static FIRST_HEAPS: AtomicU64 = AtomicU64::new(0);
/// A batch of this many tiles or more is logged ([`apply`]).
const MAP_LOG_TILES: u64 = 4096;

/// Tiles one `UpdateTileMappings` call maps at most
/// (`TARPON_DIRECT_MAP_CHUNK`, 1024 by default): a longer batch is cut
/// into calls, a longer run into regions.
fn map_chunk() -> u32 {
    #[cfg(test)]
    if let Some(n) = TEST_MAP_CHUNK.with(std::cell::Cell::get) {
        return n;
    }
    static ON: OnceLock<u32> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TARPON_DIRECT_MAP_CHUNK")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(1024)
    })
}

/// Ranges of direct memory typed views read or write, merged into disjoint
/// ones: start → end. Lookups
/// over them keep host copies ([`refuses`]), so typed views and every other
/// reader and writer of those bytes share one copy, exact as on the base
/// path. A range stays so until its memory is released ([`forget_typed`]).
/// (It was held for 120 frames after its last typed view; but lookups over
/// a range off direct are not refused, so its typed views never renewed
/// the hold, and the range came back to direct memory while still viewed.)
static TYPED: std::sync::RwLock<BTreeMap<usize, usize>> = std::sync::RwLock::new(BTreeMap::new());
/// Typed ranges kept at most: past that all are forgotten (and asked again).
const TYPED_MOST: usize = 1 << 16;
/// Whether [`TYPED`] holds anything (cheap check).
static TYPED_ANY: AtomicBool = AtomicBool::new(false);

/// A typed view over direct memory `[at, at + len)` is asked for: the range
/// is not direct from now on (until released). Whether it was direct until
/// now (lookups made before are asked again: `shadow::lookups_moved`).
pub(crate) fn typed_view(at: usize, len: usize) -> bool {
    if !typed_off_direct() || !started() || !covers(at, len) {
        return false;
    }
    let end = at.saturating_add(len.max(1));
    let mut t = TYPED.write().unwrap_or_else(|e| e.into_inner());
    if t.len() >= TYPED_MOST {
        t.clear();
    }
    let known = !runs_add(&mut t, at, end);
    if !known {
        TYPED_ANY.store(true, Ordering::Release);
        parts_changed(PART_TYPED);
    }
    drop(t);
    if !known {
        TYPED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        crate::shadow::lookups_moved();
    }
    !known
}

/// Ranges typed views used over `[at, at + len)` are forgotten: the memory
/// was released, and a new allocation there is not what they viewed.
fn forget_typed(at: usize, len: usize) {
    if !TYPED_ANY.load(Ordering::Acquire) {
        return;
    }
    let end = at.saturating_add(len.max(1));
    let mut t = TYPED.write().unwrap_or_else(|e| e.into_inner());
    let changed = runs_cut(&mut t, at, end);
    TYPED_ANY.store(!t.is_empty(), Ordering::Release);
    drop(t);
    if changed {
        parts_changed(PART_TYPED);
        crate::shadow::lookups_moved();
    }
}

/// Bytes of direct memory taken off it because typed views use them, since
/// the last report.
static TYPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether ranges typed views use leave direct memory
/// (`TARPON_DIRECT_TYPED_OFF`, on unless `0`).
fn typed_off_direct() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on_by_default("TARPON_DIRECT_TYPED_OFF"))
}

/// The most bytes of GPU heaps direct memory keeps alive
/// (`TARPON_DIRECT_HEAP_MB`; half the computer's memory by default):
/// they are wired whole once resident (spike A3), so past it new title
/// memory is not direct (counted as "committed not direct") and new
/// sections of physical pages keep their copies. GTA held 11.7 GB of them
/// in the world.
fn heap_budget() -> u64 {
    static ON: OnceLock<u64> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TARPON_DIRECT_HEAP_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|mb| mb << 20)
            .unwrap_or_else(|| crate::alias::total_ram_bytes().map_or(8 << 30, |r| r / 2))
    })
}

/// Whether `len` bytes more of GPU heaps fit [`heap_budget`].
pub(crate) fn heap_room(len: usize) -> bool {
    let alive = crate::alias::HEAP_BYTES.load(Ordering::Relaxed);
    let room = alive + len as u64 <= heap_budget();
    if !room {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                alive_mb = alive >> 20,
                budget_mb = heap_budget() >> 20,
                "direct title memory: GPU heaps at their budget; new title memory keeps copies (TARPON_DIRECT_HEAP_MB)"
            );
        });
    }
    room
}

/// Lookups over pages shown twice since the last report that would read
/// directly if each tile were mapped once, at its first showing
/// (`TARPON_DIRECT_CANON=count`): through the range itself, through one
/// contiguous run elsewhere, neither (count and bytes each).
static CANON: [[AtomicU64; 2]; 3] = [const { [const { AtomicU64::new(0) }; 2] }; 3];

/// `TARPON_DIRECT_CANON=count`: lookups over pages shown twice are counted
/// by whether reading each tile through one showing would serve them.
fn canon_count() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_DIRECT_CANON").is_ok_and(|v| v == "count"))
}

/// [`take`] and [`apply`] at once, for a submission handed to `queue`
/// where it is launched.
pub(crate) fn launching(queue: &ID3D12CommandQueue, value: u64) {
    if let Some(batch) = take(value) {
        apply(queue, batch);
    }
}

/// Tests: batches of heaps still held for work in the air.
#[cfg(test)]
pub(crate) fn retired_for_tests() -> usize {
    with_state(|s| s.retired.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiles(heap: u32, from: u32, n: u32) -> Vec<Option<Mapped<u32>>> {
        (from..from + n).map(|t| Some((heap, t))).collect()
    }

    #[test]
    fn the_gpu_wait_needs_the_boundary() {
        assert!(!replaces_cpu_wait(false, Some("1")));
        assert!(!replaces_cpu_wait(true, None));
        assert!(!replaces_cpu_wait(true, Some("0")));
        assert!(replaces_cpu_wait(true, Some("1")));
        assert!(!replaces_cpu_wait(true, Some("cond")), "cond leaves the CPU wait");
    }

    #[test]
    fn the_switch_wants_enough_memory_unless_forced() {
        const GIB: u64 = 1 << 30;
        assert!(!decide(None, Some(128 * GIB)), "off by default");
        assert!(!decide(Some("0"), Some(128 * GIB)));
        assert!(decide(Some("1"), Some(128 * GIB)));
        assert!(decide(Some("1"), Some(32 * GIB)));
        assert!(
            decide(Some("1"), Some(32 * GIB - 4096)),
            "a 32 GB Mac under Wine"
        );
        assert!(
            !decide(Some("1"), Some(24 * GIB)),
            "24 GB Macs: GTA's 11.7 GB of heaps are wired"
        );
        assert!(
            !decide(Some("1"), Some(18 * GIB)),
            "18 GB Macs: its heaps are wired"
        );
        assert!(!decide(Some("1"), None));
        assert!(decide(Some("force"), Some(8 * GIB)));
    }

    #[test]
    fn runs_take_and_give_pages_and_ranges() {
        let mut m = BTreeMap::new();
        assert!(run_insert(&mut m, 5) && run_insert(&mut m, 7) && run_insert(&mut m, 6));
        assert!(!run_insert(&mut m, 6), "there already");
        assert_eq!(m, BTreeMap::from([(5, 8)]), "merged");
        assert!(run_remove(&mut m, 6) && !run_remove(&mut m, 6));
        assert_eq!(m, BTreeMap::from([(5, 6), (7, 8)]), "split");
        let mut r = BTreeMap::new();
        assert!(runs_add(&mut r, 10, 20) && runs_add(&mut r, 30, 40) && runs_add(&mut r, 18, 31));
        assert_eq!(r, BTreeMap::from([(10, 40)]));
        assert!(!runs_add(&mut r, 12, 39), "covered");
        assert!(runs_cut(&mut r, 15, 25) && !runs_cut(&mut r, 16, 24));
        assert_eq!(r, BTreeMap::from([(10, 15), (25, 40)]));
        assert!(
            overlaps_runs(&r, 14, 16) && !overlaps_runs(&r, 15, 25) && overlaps_runs(&r, 24, 26)
        );
    }

    /// The book's runs of pages shown twice, in no heap and shown other than
    /// first stay what its pages say through any changes.
    #[test]
    fn the_books_runs_follow_its_pages() {
        let mut b: Book<u32> = Book::default();
        b.add_span(0, 64);
        let mut x = 12345u64;
        for _ in 0..2000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let page = (x % 64) as usize;
            let tile = ((x >> 8) % 12) as u32;
            match (x >> 16) % 4 {
                0 => {
                    b.set(page, None);
                }
                1 => b.set_foreign(
                    page,
                    1 + (x >> 20) as usize % 3,
                    (x >> 24).is_multiple_of(2),
                ),
                _ => b.set(page, Some((0, tile))),
            }
            assert_eq!(b.shared_runs, runs_of(&b.shared));
            assert_eq!(b.foreign_runs, runs_of(&b.foreign));
            let others: std::collections::BTreeSet<usize> = b
                .shared
                .iter()
                .copied()
                .filter(|&p| {
                    b.will_map(p)
                        .and_then(|t| b.users.get(t))
                        .and_then(|u| u.first())
                        != Some(&p)
                })
                .collect();
            assert_eq!(b.others_runs, runs_of(&others));
        }
    }

    #[test]
    fn a_new_span_maps_nothing_until_pages_are_shown() {
        let mut b: Book<u32> = Book::default();
        assert!(b.add_span(100, 8));
        // Never mapped: read zero as they are, no tile operation.
        assert_eq!(b.take(None), (vec![], vec![]));
        assert!(!b.add_span(104, 8), "overlapping span refused");
        assert!(b.add_span(108, 4));
        assert_eq!(b.span_of(101, 3), Some((100, 8)));
        assert_eq!(b.span_of(106, 4), None, "across two spans");
    }

    #[test]
    fn fresh_no_hazard_takes_only_pages_never_shown() {
        let fresh_of = |runs: &[Run<u32>]| -> Vec<bool> {
            runs.iter()
                .filter_map(|r| match r {
                    Run::Tiles { fresh, .. } => Some(*fresh),
                    Run::Zeros { .. } => None,
                })
                .collect()
        };
        for on in [false, true] {
            TEST_FRESH_NO_HAZARD.with(|c| c.set(Some(on)));
            let mut b: Book<u32> = Book::default();
            b.add_span(0, 8);
            // Never shown: fresh either way.
            b.show(0, &tiles(5, 1, 1));
            assert_eq!(fresh_of(&b.take(None).0), vec![true], "switch {on}");
            // Unmapped (zeros, not lazy), then mapped again onto another tile:
            // work in the air may still read the old tile through the page.
            b.show(0, &[None]);
            assert_eq!(b.take(None).0, vec![Run::Zeros { page: 0, count: 1 }]);
            b.show(0, &tiles(5, 2, 1));
            assert_eq!(
                fresh_of(&b.take(None).0),
                vec![!on],
                "a page that showed zeros is fresh only without the switch"
            );
            // A page showing a tile is never fresh.
            b.show(0, &tiles(5, 3, 1));
            assert_eq!(fresh_of(&b.take(None).0), vec![false], "switch {on}");
        }
        TEST_FRESH_NO_HAZARD.with(|c| c.set(None));
    }

    #[test]
    fn lazy_unmaps_map_zeros_only_when_the_tile_moves() {
        let mut b: Book<u32> = Book::default();
        b.set_lazy(true);
        b.add_span(0, 8);
        b.show(0, &tiles(5, 1, 1));
        b.take(None);
        b.show(0, &[None]);
        let (runs, gone) = b.take(None);
        assert_eq!(runs, vec![], "an unmap maps nothing");
        assert!(gone.is_empty(), "the tile stays held");
        assert_eq!(b.lazy_counts, [1, 0, 0]);
        assert_eq!(b.will_map(0), None, "the page shows nothing");
        // Its tile mapped at page 3: page 0 maps zeros in the same batch.
        b.show(3, &tiles(5, 1, 1));
        let (runs, _) = b.take(None);
        assert_eq!(
            runs,
            vec![
                Run::Zeros { page: 0, count: 1 },
                Run::Tiles {
                    page: 3,
                    heap: 5,
                    tile: 1,
                    count: 1,
                    fresh: true
                }
            ]
        );
        assert_eq!(b.lazy_counts, [1, 1, 0]);
        // Unmapped and mapped again onto the same tile: nothing to do.
        b.show(3, &[None]);
        b.take(None);
        b.show(3, &tiles(5, 1, 1));
        assert_eq!(b.take(None).0, vec![], "already there");
        assert_eq!(b.lazy_counts, [2, 1, 1]);
        // A release still maps zeros.
        b.show(3, &[None]);
        b.take(None);
        b.remove_spans(0, 8);
        assert_eq!(b.take(None).0, vec![Run::Zeros { page: 3, count: 1 }]);
    }

    #[test]
    fn the_lowest_page_showing_a_tile_is_first_with_canon_lowest() {
        let mut b: Book<u32> = Book::default();
        b.set_lowest(true);
        b.add_span(0, 8);
        b.show(4, &tiles(2, 0, 1));
        b.show(6, &tiles(2, 0, 1));
        assert_eq!(b.users.get(&(2, 0)).map(|u| u[0]), Some(4));
        assert!(b.moved.is_empty());
        b.show(1, &tiles(2, 0, 1));
        assert_eq!(
            b.users.get(&(2, 0)).map(|u| u[0]),
            Some(1),
            "the lowest first"
        );
        assert_eq!(b.moved, vec![4], "page 4 was first");
        let others: Vec<usize> = (0..8)
            .filter(|&p| overlaps_runs(&b.others_runs, p, p + 1))
            .collect();
        assert_eq!(others, vec![4, 6]);
    }

    #[test]
    fn windows_hold_pages_by_address() {
        let mut b: Book<u32> = Book::default();
        b.set_piece(4);
        b.set_windowed(true);
        b.add_span(2, 2);
        b.add_span(4, 3);
        b.show(2, &tiles(1, 0, 5));
        // One run across the two spans up to the window at page 4.
        assert_eq!(
            b.take(None).0,
            vec![
                Run::Tiles {
                    page: 2,
                    heap: 1,
                    tile: 0,
                    count: 2,
                    fresh: true
                },
                Run::Tiles {
                    page: 4,
                    heap: 1,
                    tile: 2,
                    count: 3,
                    fresh: true
                }
            ]
        );
        assert_eq!(b.piece_of(5), Some(4));
        assert!(
            b.one_buffer(4, 7) && !b.one_buffer(3, 5) && !b.one_buffer(5, 8),
            "in one window, all in spans"
        );
        assert!(b.all_in_spans(2, 7) && !b.all_in_spans(1, 3));
    }

    /// A span across a window line with buffers of its own
    /// (`TARPON_DIRECT_WHOLE_COMMITS=1`): its pages are one buffer from its
    /// start, whatever the line; the windows hold the spans beside it; a
    /// batch's runs stop at its edges; let go, its pages map zeros through
    /// the windows again.
    #[test]
    fn a_span_with_buffers_of_its_own_is_not_cut_by_a_window_line() {
        let mut b: Book<u32> = Book::default();
        b.set_piece(4);
        b.set_windowed(true);
        // Pages 2..6 across the line at 4; page 6 beside it, in the window at 4.
        assert!(b.windows_clear(2, 4));
        b.add_span(2, 4);
        b.set_own(2);
        b.add_span(6, 1);
        b.show(2, &tiles(1, 0, 5));
        assert!(b.owns(2) && b.owns(5) && !b.owns(6));
        assert_eq!(
            (b.piece_of(3), b.piece_of(4), b.piece_of(5)),
            (Some(2), Some(2), Some(2)),
            "its own buffer from its start"
        );
        assert_eq!(b.piece_of(6), Some(4), "the window beside it");
        assert!(b.one_buffer(3, 6), "across the line: one buffer, its own");
        assert!(
            !b.one_buffer(5, 7) && !b.one_buffer(4, 7),
            "into the span beside it: two buffers"
        );
        assert!(b.one_buffer(6, 7));
        // Without windows' runs over its pages: one run in its own buffer,
        // one in the window beside it, though the heap's tiles go on.
        assert_eq!(
            b.take(None).0,
            vec![
                Run::Tiles {
                    page: 2,
                    heap: 1,
                    tile: 0,
                    count: 4,
                    fresh: true
                },
                Run::Tiles {
                    page: 6,
                    heap: 1,
                    tile: 4,
                    count: 1,
                    fresh: true
                }
            ]
        );
        // Its own pieces from its start (2 pages each now).
        b.set_piece(2);
        assert_eq!((b.piece_of(3), b.piece_of(4)), (Some(2), Some(4)));
        assert!(!b.one_buffer(3, 5));
        b.set_piece(4);
        // Let go: no longer its own, and the window takes its zeros.
        assert_eq!(b.remove_spans_own(2, 1), vec![(2, 4, true)]);
        assert!(!b.owns(3));
        assert_eq!(b.piece_of(3), Some(0));
        assert!(!b.windows_clear(2, 4), "its tiles until a batch maps zeros");
        let (runs, gone) = b.take(None);
        assert_eq!(
            runs,
            vec![
                Run::Zeros { page: 2, count: 2 },
                Run::Zeros { page: 4, count: 2 }
            ]
        );
        assert_eq!(gone.len(), 4);
        assert!(b.windows_clear(2, 4), "zeros there now");
        // Not set without windows, nor over no span.
        let mut plain: Book<u32> = Book::default();
        plain.set_piece(4);
        plain.add_span(2, 4);
        plain.set_own(2);
        b.set_own(9);
        assert!(!plain.owns(2) && !b.owns(9));
    }

    /// What lookups ask of a span with buffers of its own: all of it in
    /// one span (as without windows), none of it in a window.
    #[test]
    fn a_span_with_buffers_of_its_own_is_whole_and_in_no_window() {
        let snap = Snapshot {
            spans: std::sync::Arc::new([(2, 4), (6, 1)].into_iter().collect()),
            runs: std::sync::Arc::new([(6, 7)].into_iter().collect()),
            window_pages: 4,
            own: std::sync::Arc::new([2].into_iter().collect()),
            ..Snapshot::default()
        };
        let c = snap.classify(3 * PAGE, 5 * PAGE);
        assert!(
            c & WHOLE != 0 && c & IN_WINDOW == 0,
            "across the line in its own buffer"
        );
        let c = snap.classify(5 * PAGE, 7 * PAGE);
        assert!(
            c & WHOLE == 0 && c & IN_WINDOW == 0,
            "into the span beside it"
        );
        let c = snap.classify(6 * PAGE, 6 * PAGE + 16);
        assert!(
            c & WHOLE != 0 && c & IN_WINDOW != 0,
            "the span beside it, in its window"
        );
    }

    #[test]
    fn consecutive_tiles_of_one_heap_make_one_run() {
        let mut b: Book<u32> = Book::default();
        b.add_span(0, 16);
        b.show(2, &tiles(7, 10, 4));
        b.show(6, &tiles(7, 14, 2));
        b.show(8, &tiles(9, 0, 1));
        let (runs, gone) = b.take(None);
        assert_eq!(
            runs,
            vec![
                Run::Tiles {
                    page: 2,
                    heap: 7,
                    tile: 10,
                    count: 6,
                    fresh: true
                },
                Run::Tiles {
                    page: 8,
                    heap: 9,
                    tile: 0,
                    count: 1,
                    fresh: true
                },
            ]
        );
        assert!(gone.is_empty());
        // Nothing changed: nothing to do.
        b.show(2, &tiles(7, 10, 4));
        assert_eq!(b.take(None).0, vec![]);
    }

    #[test]
    fn runs_stop_at_span_boundaries() {
        let mut b: Book<u32> = Book::default();
        b.add_span(6, 2);
        b.add_span(8, 2);
        b.show(6, &tiles(1, 0, 4));
        let (runs, _) = b.take(None);
        assert_eq!(
            runs,
            vec![
                Run::Tiles {
                    page: 6,
                    heap: 1,
                    tile: 0,
                    count: 2,
                    fresh: true
                },
                Run::Tiles {
                    page: 8,
                    heap: 1,
                    tile: 2,
                    count: 2,
                    fresh: true
                },
            ]
        );
    }

    #[test]
    fn an_unmapped_page_maps_zeros_and_its_tile_is_let_go_after_the_batch() {
        let mut b: Book<u32> = Book::default();
        b.add_span(0, 4);
        b.show(0, &tiles(3, 0, 4));
        b.take(None);
        b.show(1, &[None, None]);
        let (runs, gone) = b.take(None);
        assert_eq!(runs, vec![Run::Zeros { page: 1, count: 2 }]);
        assert_eq!(gone, vec![(3, 1), (3, 2)]);
        // Mapped again over zeros: no hazard with work that read zeros.
        b.show(1, &tiles(4, 0, 1));
        assert_eq!(
            b.take(None).0,
            vec![Run::Tiles {
                page: 1,
                heap: 4,
                tile: 0,
                count: 1,
                fresh: true
            }]
        );
        // A remap over a tile is not fresh: work in the air may read it.
        b.show(1, &tiles(5, 0, 1));
        let (runs, gone) = b.take(None);
        assert_eq!(
            runs,
            vec![Run::Tiles {
                page: 1,
                heap: 5,
                tile: 0,
                count: 1,
                fresh: false
            }]
        );
        assert_eq!(gone, vec![(4, 0)]);
    }

    #[test]
    fn the_last_change_before_a_batch_wins() {
        let mut b: Book<u32> = Book::default();
        b.add_span(0, 2);
        b.show(0, &tiles(1, 0, 1));
        b.show(0, &[None]);
        b.show(0, &tiles(2, 5, 1));
        assert_eq!(
            b.take(None).0,
            vec![Run::Tiles {
                page: 0,
                heap: 2,
                tile: 5,
                count: 1,
                fresh: true
            }]
        );
        // Mapped and unmapped again before a batch: never mapped as far as
        // the GPU knows, so nothing to do.
        b.show(1, &tiles(1, 0, 1));
        b.show(1, &[None]);
        assert_eq!(b.take(None).0, vec![]);
    }

    #[test]
    fn a_batch_takes_only_the_changes_before_its_mark() {
        let mut b: Book<u32> = Book::default();
        b.add_span(0, 4);
        b.show(0, &tiles(1, 0, 1));
        let first = b.mark();
        // After the title submitted: for the next submission.
        b.show(0, &tiles(2, 0, 1));
        b.show(1, &tiles(2, 1, 1));
        let second = b.mark();
        assert_eq!(
            b.take(Some(first)).0,
            vec![Run::Tiles {
                page: 0,
                heap: 1,
                tile: 0,
                count: 1,
                fresh: true
            }]
        );
        assert!(b.has_pending());
        let (runs, gone) = b.take(Some(second));
        assert_eq!(
            runs,
            vec![
                Run::Tiles {
                    page: 0,
                    heap: 2,
                    tile: 0,
                    count: 1,
                    fresh: false
                },
                Run::Tiles {
                    page: 1,
                    heap: 2,
                    tile: 1,
                    count: 1,
                    fresh: true
                },
            ]
        );
        assert_eq!(gone, vec![(1, 0)]);
        assert!(!b.has_pending());
    }

    #[test]
    fn runs_stop_at_the_pieces_of_a_long_span() {
        let mut b: Book<u32> = Book::default();
        b.set_piece(4);
        b.add_span(10, 10);
        b.show(12, &tiles(1, 0, 6));
        assert_eq!(b.piece_of(13), Some(10));
        assert_eq!(b.piece_of(14), Some(14));
        assert_eq!(
            b.take(None).0,
            vec![
                Run::Tiles {
                    page: 12,
                    heap: 1,
                    tile: 0,
                    count: 2,
                    fresh: true
                },
                Run::Tiles {
                    page: 14,
                    heap: 1,
                    tile: 2,
                    count: 4,
                    fresh: true
                },
            ]
        );
    }

    #[test]
    fn pages_outside_spans_are_not_mirrored() {
        let mut b: Book<u32> = Book::default();
        b.add_span(10, 2);
        assert_eq!(b.show(9, &tiles(1, 0, 4)), 2);
        assert_eq!(
            b.take(None).0,
            vec![Run::Tiles {
                page: 10,
                heap: 1,
                tile: 1,
                count: 2,
                fresh: true
            }]
        );
    }

    #[test]
    fn a_tile_shown_at_two_pages_marks_both_shared_until_one_goes() {
        let mut b: Book<u32> = Book::default();
        b.add_span(0, 8);
        b.show(0, &tiles(1, 0, 2));
        assert!(!b.shares(0, 8));
        b.show(5, &tiles(1, 1, 1));
        assert!(b.shares(1, 1) && b.shares(5, 1));
        assert!(!b.shares(0, 1), "page 0's tile is its own");
        b.take(None);
        // Unmapped at one of them: the other is its own again, and the
        // tile is still mapped there, so not let go.
        b.show(5, &[None]);
        assert!(!b.shares(0, 8));
        let (_, gone) = b.take(None);
        assert!(gone.is_empty(), "tile (1, 1) still mapped at page 1");
    }

    #[test]
    fn removing_a_span_maps_zeros_where_it_mapped_tiles() {
        let mut b: Book<u32> = Book::default();
        b.add_span(0, 4);
        b.show(0, &tiles(1, 0, 2));
        b.take(None);
        assert_eq!(b.remove_spans(1, 1), vec![(0, 4)]);
        let (runs, gone) = b.take(None);
        assert_eq!(runs, vec![Run::Zeros { page: 0, count: 2 }]);
        assert_eq!(gone, vec![(1, 0), (1, 1)]);
        assert_eq!(b.span_of(0, 1), None);
        // The pages may be mirrored again.
        assert!(b.add_span(0, 4));
    }
}
