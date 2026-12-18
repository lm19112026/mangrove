//! A software page table for streamed memory (`TARPON_SOFT_PAGES`).
//!
//! The title streams its textures by having the GPU copy mappings into its
//! tiled heap (`CopyPageMappingsBatchX` from its page pool). On the console
//! a page-mapping copy changes the GPU's page tables only: "CPU page tables
//! are unmodified by this API" (the GDK's `CopyPageMappingsX` remarks). The
//! title's processor never reads or writes a copy's destination; what does
//! here is ours: texture refreshes, the kernel's copies of title memory,
//! what shaders wrote put back.
//!
//! Under Wine every mapped page is a `MapViewOfFile3` of its own and every
//! unmapping an `UnmapViewOfFile2`: system calls that wait for the process's
//! one address-space lock, about 200 µs a page with the guard-lock waits
//! around them (open-bugs G: ~160 pages a frame, ~34 ms of the submit
//! worker's frame). With the switch a copy's destination pages are only
//! noted here, page by page (the physical page each shows), in the call,
//! with no system call:
//!
//! - our GPU side reads and writes them through this table
//!   ([`tarpon_gpu::soft_through`], [`read_write`]: into the section's own
//!   view, never the address), and is told of each change as of a mapping
//!   (`title_memory_unmapping`, `_remapped`, `_aliased`, `_soft`);
//! - a processor access to such a page (anyone's: a title thread's, or ours
//!   in place) faults, and the page is mapped then ([`fault`], one
//!   `MapViewOfFile3`); a later change of a page so mapped unmaps it;
//! - the copies of the queue cost nothing: no view churn, no wait for the
//!   address-space lock.
//!
//! `TARPON_SOFT_PAGES=2` would also take the title's own maps into its
//! page pool this way; level 1 (the copies) is what the 64 ms open-world
//! mapping pain needs, and what is ported first (ReVIctory,
//! `victory-hle/src/modules/xmem/soft.rs`; the aside/scatter maps, the
//! coming waits and the stamps of the texture refreshes are not ported yet).
//!
//! What makes it sound (as ReVIctory's):
//! - nothing is mapped at an address whose old view is not gone: a map there
//!   unmaps it ([`apply`]), and so does every other way of mapping there
//!   ([`take`], [`freed`]);
//! - a page in the table that nothing maps yet faults, whoever touches it
//!   ([`fault`]), and it is mapped, or waited for, then;
//! - the arena and the tiled heaps are retiled as of any mapping
//!   ([`physical_retiled`], [`direct_foreign`]), so the GPU reads the new
//!   pages at the next submission's hand-off.

use std::cell::Cell;
use std::collections::BTreeMap;
#[cfg(test)]
use std::sync::atomic::AtomicU8;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, RwLock};

use windows_sys::Win32::System::Memory::{
    MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEMORY_BASIC_INFORMATION,
    MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3, PAGE_NOACCESS, PAGE_READWRITE, UnmapViewOfFile2,
    VirtualFree, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

use super::{PAGE, Physical, Slice, View};

/// `TARPON_SOFT_PAGES`: 0 off, 1 page-mapping copies, 2 also the title's
/// maps into its page pool (not ported yet: reads as 1).
pub(super) fn level() -> u8 {
    #[cfg(test)]
    {
        let test = TEST_LEVEL.load(Ordering::Relaxed);
        if test != u8::MAX {
            return test;
        }
        // The other tests of the module count the Wine views of the copies:
        // the table is off for them unless a test turns it on.
        0
    }
    #[cfg(not(test))]
    tarpon_gpu::soft_pages_level()
}

/// Tests put a level of their own here (the environment's is read once).
#[cfg(test)]
static TEST_LEVEL: AtomicU8 = AtomicU8::new(u8::MAX);

/// A page the table shows: its physical page, whether a view of it is
/// mapped at the address (a fault asked for it), and whether the placeholder
/// there is the page's own (no cut needed to map it).
struct Entry {
    slice: Slice,
    mapped: bool,
    own: bool,
    /// A thread maps it now, with no lock held ([`map_now`]): nobody changes
    /// the entry until it is done ([`free_of`]).
    busy: bool,
}

/// The pages the table shows, by address. Taken after [`super::PHYSICAL`]:
/// the GPU side is never told anything with it held.
static TABLE: LazyLock<RwLock<BTreeMap<usize, Entry>>> = LazyLock::new(Default::default);
/// Whether the table ever showed a page: the hot paths' way out.
static ANY: AtomicBool = AtomicBool::new(false);

fn table() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Entry>> {
    TABLE.read().unwrap_or_else(|e| e.into_inner())
}

struct TableMut(std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Entry>>);

impl std::ops::Deref for TableMut {
    type Target = BTreeMap<usize, Entry>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for TableMut {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

thread_local! {
    /// This thread holds [`TABLE`] for a change: a fault now is not one to
    /// take here (it would wait for itself).
    static CHANGING: Cell<bool> = const { Cell::new(false) };
}

/// How many of the table's pages are mapped by a fault now, and how long
/// one took: the waits' diagnosis (as ReVIctory's `MAPPING_NOW`).
static MAPPING_NOW: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Since the last line, by index: 0 pages changed in the table, 1 of them
/// left as they were (the same page), 2 page-mapping copies done in the
/// table, 4 faults that mapped a page, 5 nanoseconds in them, 6 pages
/// unmapped because the table changed them after a fault, 7 views of before
/// taken away for the table, 8 pages handed back to ordinary mapping (the
/// title mapped or freed them itself), 9 pages mapped before a kernel write
/// into them, 10 faults on pages the table showed and could not map, 11
/// faults of the title's own code (its image), 12 reads through the table
/// answered with zeros because the page was never committed anywhere, 31
/// pages mapped before a kernel read of them.
static COUNTS: [AtomicU64; 32] = [const { AtomicU64::new(0) }; 32];

fn count(i: usize, n: u64) {
    if n != 0 {
        COUNTS[i].fetch_add(n, Ordering::Relaxed);
    }
}

/// A wait that took that long, for the diagnosis (as ReVIctory's `Slow`).
struct Slow {
    since: std::time::Instant,
    said: bool,
    what: &'static str,
}

impl Slow {
    fn new(what: &'static str) -> Slow {
        Slow {
            since: std::time::Instant::now(),
            said: false,
            what,
        }
    }

    /// Gives the other thread a turn.
    fn turn(&mut self, at: usize) {
        if !self.said && self.since.elapsed().as_millis() >= 100 {
            self.said = true;
            tracing::warn!(
                at = format_args!("{at:#x}"),
                mapping = MAPPING_NOW.load(Ordering::SeqCst),
                "{}: has waited for 100 ms for a thread that maps a page; it goes on waiting",
                self.what
            );
        }
        std::thread::yield_now();
    }
}

/// The table, for a change of the pages `at`: none of them being mapped by
/// another thread ([`Entry::busy`]).
fn free_of(at: impl Iterator<Item = usize> + Clone) -> TableMut {
    let mut slow = Slow::new("a change of the table");
    loop {
        let table = table_mut();
        let Some(busy) = at.clone().find(|at| table.get(at).is_some_and(|e| e.busy)) else {
            return table;
        };
        drop(table);
        slow.turn(busy);
    }
}

fn table_mut() -> TableMut {
    TableMut(TABLE.write().unwrap_or_else(|e| e.into_inner()))
}

/// The title's reservations that can take physical pages (placeholders):
/// base and bytes.
static RESERVED: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

/// `XMemVirtualAlloc` made the placeholder reservation `[at, at + len)`.
pub(super) fn reserved(at: usize, len: usize) {
    if level() == 0 {
        return;
    }
    RESERVED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(at, len);
}

/// The reservation holding `at`: base and bytes.
fn reservation(at: usize) -> Option<(usize, usize)> {
    let reserved = RESERVED.lock().unwrap_or_else(|e| e.into_inner());
    reserved
        .range(..=at)
        .next_back()
        .filter(|(base, r)| at < *base + *r)
        .map(|(&base, &len)| (base, len))
}

/// Whether `[at, at + len)` lies inside one of the title's placeholder
/// reservations, or is a page the table shows: memory of the title's whether
/// or not a view of it is mapped yet (the bounds guard of the ray-tracing
/// builder asks).
pub(crate) fn covers(at: usize, len: usize) -> bool {
    reservation(at).is_some_and(|(base, r)| at.saturating_add(len) <= base + r)
        || (len <= PAGE && slice_at(at).is_some())
}

/// What is shown at `at` now: the table's page, or a view's.
fn shown(physical: &Physical, at: usize) -> Option<Slice> {
    slice_at(at).or_else(|| super::slice_at(physical, at))
}

/// What the table shows at `at` (page-aligned or not).
pub(super) fn slice_at(at: usize) -> Option<Slice> {
    if !ANY.load(Ordering::Acquire) {
        return None;
    }
    table().get(&(at - at % PAGE)).map(|e| e.slice.clone())
}

/// Whether the table shows a page of `[base, base + len)`.
fn shows(base: usize, len: usize) -> bool {
    ANY.load(Ordering::Acquire)
        && len > 0
        && table()
            .range(base - base % PAGE..base.saturating_add(len))
            .next()
            .is_some()
}

fn hooks() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tarpon_gpu::use_soft_pages(tarpon_gpu::SoftHooks { read_write, fault });
    });
}

/// The title's own map of `slices` (one page each, in order) at `base`
/// (`TARPON_SOFT_PAGES=2`): noted in the table, no view, mapped when
/// touched. False (nothing done, the caller maps as before) with the level
/// below 2, or if the range is not inside one of the title's placeholder
/// reservations (a touched page could not be mapped there).
pub(super) fn maps(physical: &mut Physical, base: usize, slices: &[Slice]) -> bool {
    if level() < 2 || slices.is_empty() || !base.is_multiple_of(PAGE) {
        return false;
    }
    let len = slices.len() * PAGE;
    match reservation(base) {
        Some((at, size)) if base + len <= at + size => {}
        _ => return false,
    }
    count(2, 1);
    let wanted: Vec<(usize, Option<Slice>)> = slices
        .iter()
        .enumerate()
        // A view of the same page there already stays as it is.
        .filter(|(k, s)| !super::shows(physical, base + k * PAGE, s))
        .map(|(k, s)| (base + k * PAGE, Some(s.clone())))
        .collect();
    if !wanted.is_empty() {
        apply(physical, wanted);
    }
    true
}

/// One page-mapping copy `(to, from, len)` in the table, in the call;
/// `None` if it is not on whole pages (done as before then). `from` 0
/// unmaps.
pub(super) fn copies(to: usize, from: usize, len: usize) -> Option<bool> {
    line_timer::tick();
    if level() == 0
        || len == 0
        || !len.is_multiple_of(PAGE)
        || !to.is_multiple_of(PAGE)
        || (from != 0 && !from.is_multiple_of(PAGE))
    {
        return None;
    }
    count(2, 1);
    let mut physical = super::physical();
    let mut ok = true;
    let wanted: Vec<(usize, Option<Slice>)> = (0..len)
        .step_by(PAGE)
        .map(|k| {
            let slice = if from == 0 {
                None
            } else {
                match shown(&physical, from + k) {
                    Some(slice) => Some(slice),
                    None => {
                        // Not the title's (and not the table's): as the old
                        // path's unknown page.
                        tracing::warn!(
                            page = from + k,
                            "a page-mapping copy of the table's: unknown page"
                        );
                        ok = false;
                        None
                    }
                }
            };
            (to + k, slice)
        })
        .collect();
    apply(&mut physical, wanted);
    drop(physical);
    Some(ok)
}

/// Puts `wanted` (page address, what it is to show) into the table, in
/// order (the last of an address counts), unmapping the views of before and
/// telling the GPU side as of a mapping. With [`super::PHYSICAL`] held.
fn apply(physical: &mut Physical, wanted: Vec<(usize, Option<Slice>)>) {
    hooks();
    // The last asked of each page, in the order first asked.
    let mut last: BTreeMap<usize, Option<Slice>> = BTreeMap::new();
    let mut order: Vec<usize> = Vec::with_capacity(wanted.len());
    for (at, slice) in wanted {
        if last.insert(at, slice).is_none() {
            order.push(at);
        }
    }
    // Views of before there go (one cut at a time: a view of many pages is
    // mapped again around them, as the title's own unmapping does).
    for &at in &order {
        let viewed = physical
            .views
            .range(..=at)
            .next_back()
            .is_some_and(|(base, (size, _))| at < base + size);
        if viewed {
            super::unmap(physical, at, PAGE);
            count(7, 1);
        }
    }
    let same = |e: &Entry, s: &Slice| {
        Arc::ptr_eq(&e.slice.section, &s.section) && e.slice.index == s.index
    };
    // What changes, with what was shown before (for the notes).
    let mut changed: Vec<(usize, Option<Slice>, Option<Slice>)> = Vec::with_capacity(order.len());
    {
        let mut table = free_of(order.iter().copied());
        CHANGING.with(|c| c.set(true));
        for &at in &order {
            let want = last.remove(&at).flatten();
            let before = table.get(&at);
            if let (Some(e), Some(s)) = (before, &want)
                && same(e, s)
            {
                count(1, 1);
                continue;
            }
            // Nothing there before, nothing after (a view of before, if any,
            // went above).
            if before.is_none() && want.is_none() {
                continue;
            }
            // A page mapped by a fault: unmapped first, its placeholder its own.
            let mut own = physical.holes.remove(&at) == Some(PAGE);
            if let Some(e) = before {
                own |= e.own;
                if e.mapped {
                    tarpon_gpu::title_memory_soft(at, PAGE, false);
                    own = unmap_for_good(at) == Unmapped::Own;
                    count(6, 1);
                }
            }
            let old = match &want {
                Some(slice) => table
                    .insert(
                        at,
                        Entry {
                            slice: slice.clone(),
                            mapped: false,
                            own,
                            busy: false,
                        },
                    )
                    .map(|e| e.slice),
                None => {
                    if own {
                        physical.holes.insert(at, PAGE);
                    }
                    table.remove(&at).map(|e| e.slice)
                }
            };
            // (Only atomic bits on the GPU side: nothing it locks.)
            tarpon_gpu::title_memory_soft(at, PAGE, want.is_some());
            changed.push((at, old, want));
        }
        if !table.is_empty() {
            ANY.store(true, Ordering::Release);
        }
        CHANGING.with(|c| c.set(false));
    }
    count(0, changed.len() as u64);
    // The notes, as for a mapping (`super::finish_map`); runs of addresses
    // told at once, as their guards' lock is waited for each time.
    let all_runs: Vec<(usize, usize)> = runs(order.iter().copied());
    let shown_runs: Vec<(usize, usize)> = runs(
        changed
            .iter()
            .filter(|c| c.2.is_some())
            .map(|c| c.0)
            .collect::<Vec<_>>()
            .into_iter(),
    );
    {
        let mut shown_map = super::shown_mut();
        for (at, old, new) in &changed {
            if let Some(old) = old {
                shown_map.forget(*at, PAGE, old);
            }
            if let Some(new) = new {
                let aliased = shown_map.note(*at, PAGE, new);
                for (at, others) in aliased {
                    // Pages shown elsewhere already: guarded here too if
                    // they are there (as the old path's mapping does).
                    tarpon_gpu::title_memory_aliased(at, &others);
                }
            }
        }
    }
    for (at, n) in all_runs {
        let _going = tarpon_gpu::title_memory_unmapping(at, n * PAGE);
    }
    for &(at, n) in &shown_runs {
        tarpon_gpu::title_memory_remapped(at, n * PAGE);
    }
    // Copies of title buffers reading these pages in place map them now, as
    // does the arena of direct title memory (as [`super::finish_map`]).
    for (at, _, new) in &changed {
        let Some(slice) = new else {
            if tarpon_gpu::physical_tiles() || tarpon_gpu::direct_memory() {
                tarpon_gpu::physical_retiled(*at, PAGE, &[None; 1]);
            }
            if tarpon_gpu::direct_memory() {
                tarpon_gpu::direct_foreign(*at, PAGE, false);
            }
            continue;
        };
        if tarpon_gpu::direct_memory() {
            tarpon_gpu::direct_foreign(*at, PAGE, slice.section.shared.is_none());
        }
        if tarpon_gpu::physical_tiles() || tarpon_gpu::direct_memory() {
            let tiles: Option<tarpon_gpu::Tile> = slice
                .section
                .shared
                .as_ref()
                .and_then(|shared| shared.tile(slice.index * PAGE));
            tarpon_gpu::physical_retiled(*at, PAGE, &[tiles]);
        }
    }
}

/// The runs of consecutive addresses of `addresses`.
fn runs(addresses: impl Iterator<Item = usize>) -> Vec<(usize, usize)> {
    let mut addresses: Vec<usize> = addresses.collect();
    addresses.sort_unstable();
    addresses.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for at in addresses {
        match runs.last_mut() {
            Some((base, n)) if *base + *n * PAGE == at => *n += 1,
            _ => runs.push((at, 1)),
        }
    }
    runs
}

/// What became of a view that was to be unmapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unmapped {
    /// Its placeholder is the page's own now.
    Own,
    /// There is no view at the address (any more).
    Gone,
    /// Windows would not: the view is there, and no access to it is allowed.
    Stays,
}

/// Unmaps the view at `at`, trying a few times; if it cannot, it is made
/// untouchable and that is said: the title would find the old page there
/// otherwise, and go on with its bytes (as ReVIctory's).
fn unmap_for_good(at: usize) -> Unmapped {
    let mut error = std::io::Error::from_raw_os_error(0);
    for k in 0..3 {
        if k > 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if unmap_view(at) {
            return Unmapped::Own;
        }
        error = std::io::Error::last_os_error();
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, std::mem::size_of_val(&info)) };
        if n != 0 && info.Type != windows_sys::Win32::System::Memory::MEM_MAPPED {
            return Unmapped::Gone;
        }
    }
    let mut old = 0;
    // SAFETY: a view of ours that nothing is to read or write any more.
    let barred = unsafe { VirtualProtect(at as *const _, PAGE, PAGE_NOACCESS, &mut old) } != 0;
    static SAID: AtomicU64 = AtomicU64::new(0);
    let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
    if n <= 32 || n.is_power_of_two() {
        tracing::warn!(
            n,
            at = format_args!("{at:#x}"),
            %error,
            barred,
            "a view the table unmapped could not be unmapped: tried again by who maps there; until then an access there faults"
        );
    }
    Unmapped::Stays
}

/// Unmaps the view a fault mapped at `at`, leaving its placeholder: whether
/// that is the page's own now.
fn unmap_view(at: usize) -> bool {
    // SAFETY: a view a fault mapped; it becomes a placeholder again.
    unsafe {
        UnmapViewOfFile2(
            GetCurrentProcess(),
            MEMORY_MAPPED_VIEW_ADDRESS {
                Value: at as *mut _,
            },
            MEM_PRESERVE_PLACEHOLDER,
        ) != 0
    }
}

/// Before `[base, base + len)` is mapped or unmapped some other way (the
/// title's own maps, the copies done as before): the table no longer shows
/// its pages, and pages a fault mapped are unmapped. With
/// [`super::PHYSICAL`] held.
pub(super) fn take(physical: &mut Physical, base: usize, len: usize) {
    if level() == 0 || !shows(base, len) {
        return;
    }
    let first = base - base % PAGE;
    let taken: Vec<(usize, Entry)> = {
        let mut slow = Slow::new("pages taken out of the table");
        let mut table = loop {
            let table = table_mut();
            let Some(busy) = table
                .range(first..base + len)
                .find(|(_, e)| e.busy)
                .map(|(&at, _)| at)
            else {
                break table;
            };
            drop(table);
            slow.turn(busy);
        };
        CHANGING.with(|c| c.set(true));
        let at: Vec<usize> = table.range(first..base + len).map(|(&at, _)| at).collect();
        let taken = at
            .into_iter()
            .filter_map(|at| {
                table.remove(&at).map(|mut e| {
                    if e.mapped {
                        tarpon_gpu::title_memory_soft(at, PAGE, false);
                        e.own = unmap_for_good(at) == Unmapped::Own;
                        count(6, 1);
                    }
                    tarpon_gpu::title_memory_soft(at, PAGE, false);
                    (at, e)
                })
            })
            .collect();
        CHANGING.with(|c| c.set(false));
        taken
    };
    count(8, taken.len() as u64);
    for (at, e) in taken {
        if e.own {
            physical.holes.insert(at, PAGE);
        }
        super::shown_mut().forget(at, PAGE, &e.slice);
        if tarpon_gpu::physical_tiles() || tarpon_gpu::direct_memory() {
            tarpon_gpu::physical_retiled(at, PAGE, &[None; 1]);
        }
        if tarpon_gpu::direct_memory() {
            tarpon_gpu::direct_foreign(at, PAGE, false);
        }
        let _going = tarpon_gpu::title_memory_unmapping(at, PAGE);
    }
}

/// `[base, base + len)` is freed (`len` 0: the whole reservation at
/// `base`): the table forgets it, unmapping what faults mapped.
pub(super) fn freed(base: usize, len: usize) {
    if level() == 0 {
        return;
    }
    let len = if len == 0 {
        match reservation(base) {
            Some((at, bytes)) if at == base => {
                RESERVED
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&base);
                bytes
            }
            _ => return,
        }
    } else {
        len
    };
    if !shows(base, len) {
        return;
    }
    let mut physical = super::physical();
    take(&mut physical, base, len);
}

/// The kernel is about to write title memory `[at, at + len)` (a file read):
/// it does not fault, so the pages of it the table shows are mapped first.
pub(crate) fn before_kernel_write(at: usize, len: usize) {
    before_kernel(at, len, 9);
}

fn before_kernel(at: usize, len: usize, counted: usize) {
    if level() == 0 || !shows(at, len) {
        return;
    }
    let pages: Vec<usize> = table()
        .range(at - at % PAGE..at.saturating_add(len))
        .filter(|e| !e.1.mapped)
        .map(|(&page, _)| page)
        .collect();
    for page in pages {
        if map_now(page) {
            count(counted, 1);
        }
    }
}

/// Whether what DirectStorage writes to an address goes straight into the
/// pages the table shows there (`TARPON_SOFT_WRITE_PAGES`, on with the
/// table, `0` turns it off), instead of having each page mapped first
/// ([`before_kernel_write`]). In ReVIctory's play-20261128-205700 that mapped
/// 300 to 3,000 pages a second, each a system call or two and an unmapping
/// later; nobody had touched them and, as far as the faults say, hardly
/// anybody did after. (Only the environment's choice is remembered: the
/// default follows [`level`], which the tests put of their own.)
fn writes_pages() -> bool {
    static ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let override_ =
        ENV.get_or_init(|| std::env::var_os("TARPON_SOFT_WRITE_PAGES").map(|v| v != "0"));
    override_.unwrap_or(level() > 0)
}

/// The pages behind a destination ([`behind`]), held.
pub(crate) struct Behind {
    at: usize,
    slices: Vec<Slice>,
    within: usize,
    len: usize,
}

/// The pages the table shows at `[at, at + len)`, if it shows all of them
/// and none is mapped (nor being mapped) at its address.
pub(crate) fn behind(at: usize, len: usize) -> Option<Behind> {
    if len == 0 || !writes_pages() {
        return None;
    }
    behind_now(at, len)
}

fn behind_now(at: usize, len: usize) -> Option<Behind> {
    let first = at - at % PAGE;
    let end = at.checked_add(len)?;
    let table = table();
    let mut slices = Vec::with_capacity(end.div_ceil(PAGE) - first / PAGE);
    for page in (first..end).step_by(PAGE) {
        slices.push(
            table
                .get(&page)
                .filter(|e| !e.mapped && !e.busy)?
                .slice
                .clone(),
        );
    }
    Some(Behind {
        at,
        slices,
        within: at - first,
        len,
    })
}

impl Behind {
    /// Whether the address shows the same pages still (mapped there by now
    /// or not): what was written is where the title looks for it. (By its
    /// protocol it leaves a destination alone until the request is done;
    /// said aloud and written again at the address if not, as for a page
    /// list that changes.)
    pub(crate) fn still(&self) -> bool {
        let first = self.at - self.within;
        let table = table();
        let same = self.slices.iter().enumerate().all(|(k, slice)| {
            table.get(&(first + k * PAGE)).is_some_and(|e| {
                Arc::ptr_eq(&e.slice.section, &slice.section) && e.slice.index == slice.index
            })
        });
        drop(table);
        if !same {
            static SAID: AtomicU64 = AtomicU64::new(0);
            let n = SAID.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                tracing::warn!(
                    n,
                    at = format_args!("{:#x}", self.at),
                    len = self.len,
                    "dstorage: what an address shows changed while the pages behind it were \
                     written; written at the address too"
                );
            }
        }
        same
    }

    /// Runs `fill` on the bytes, in place if the pages are consecutive ones,
    /// else on a buffer that is copied into them; tells who looks at the
    /// addresses that show them. `None`: the host failed (nothing was told).
    pub(crate) fn write<E>(
        &self,
        fill: impl FnOnce(&mut [u8]) -> Result<usize, E>,
    ) -> Option<Result<(), E>> {
        let runs = runs_of(self.slices.iter());
        let slices: Vec<Option<Slice>> = self.slices.iter().cloned().map(Some).collect();
        let _coming = coming(&slices, self.within, self.len);
        let filled = match window_of(&runs, self.within, self.len) {
            Some(mut window) => fill(window.bytes()).map(drop),
            None => {
                let mut data = vec![0; self.len];
                match fill(&mut data) {
                    Ok(n) => {
                        if !write_runs(&runs, self.within, &data[..n]) {
                            return None;
                        }
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            }
        };
        tell_written(&shown_of(&slices, self.within, self.len));
        count(13, self.slices.len() as u64);
        Some(filled)
    }
}

/// A window on the bytes of one run, in place.
struct Window {
    view: View,
    within: usize,
    len: usize,
}

impl Window {
    fn bytes(&mut self) -> &mut [u8] {
        let (within, len) = (self.within, self.len);
        &mut self.view.bytes()[within..within + len]
    }
}

/// [`Behind::write`]'s in-place window, if the runs are one run.
fn window_of(runs: &[(Slice, usize)], within: usize, len: usize) -> Option<Window> {
    let [(slice, n)] = runs else {
        return None;
    };
    Some(Window {
        view: View::map(slice, *n)?,
        within,
        len,
    })
}

/// Writes `data` (from `within` on) into the runs' pages through views of
/// the sections: false if a view could not be mapped.
fn write_runs(runs: &[(Slice, usize)], mut within: usize, data: &[u8]) -> bool {
    let mut done = 0;
    for (slice, n) in runs {
        let Some(mut view) = View::map(slice, *n) else {
            return false;
        };
        let k = (n * PAGE - within).min(data.len() - done);
        view.bytes()[within..within + k].copy_from_slice(&data[done..done + k]);
        (within, done) = (0, done + k);
    }
    true
}

/// `slices` as runs of consecutive ones of one section: each run's first
/// and its length in pages.
fn runs_of<'a>(slices: impl Iterator<Item = &'a Slice>) -> Vec<(Slice, usize)> {
    let mut runs: Vec<(Slice, usize)> = Vec::new();
    for slice in slices {
        match runs.last_mut() {
            Some((first, n))
                if Arc::ptr_eq(&first.section, &slice.section)
                    && slice.index == first.index + *n =>
            {
                *n += 1;
            }
            _ => runs.push((slice.clone(), 1)),
        }
    }
    runs
}

/// The title addresses that show bytes `[offset, offset + len)` of
/// `slices`, byte for byte, as runs (address, bytes) in address order: a
/// write to the pages through a view of our own ([`window_of`],
/// [`write_runs`]) lands there too, and nothing that watches those addresses
/// sees it.
fn shown_of(slices: &[Option<Slice>], offset: usize, len: usize) -> Vec<(usize, usize)> {
    let end = offset + len;
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    let shown = super::shown();
    for (i, slice) in slices.iter().enumerate() {
        let Some(slice) = slice else { continue };
        // The bytes of this page that the write covers.
        let lo = if i == 0 { offset } else { 0 };
        let Some(hi) = end.checked_sub(i * PAGE).map(|hi| hi.min(PAGE)) else {
            continue;
        };
        if hi <= lo {
            continue;
        }
        let mut at = Vec::new();
        shown.push_at(Arc::as_ptr(&slice.section) as usize, slice.index, &mut at);
        pieces.extend(at.into_iter().map(|at| (at + lo, hi - lo)));
    }
    drop(shown);
    pieces.sort_unstable();
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (at, bytes) in pieces {
        match runs.last_mut() {
            Some((start, n)) if *start + *n == at => *n += bytes,
            _ => runs.push((at, bytes)),
        }
    }
    runs
}

/// Tells who looks at the addresses that show the written bytes, as the page
/// list's write tells ([`super::report_written`]).
fn tell_written(shown: &[(usize, usize)]) {
    for &(at, bytes) in shown {
        drop(tarpon_gpu::kernel_will_write(at, bytes));
    }
}

/// The addresses `slices` show at (from `within` on, `len` bytes) marked as
/// memory bytes come into ([`tarpon_gpu::title_memory_coming`]), for as
/// long as what is returned lives. (ReVIctory gates this on its
/// `VICTORY_SOFT_TOLD`; this port has no stamps, and the marking stands on
/// the table alone.)
fn coming(slices: &[Option<Slice>], within: usize, len: usize) -> Option<tarpon_gpu::Coming> {
    if level() == 0 {
        return None;
    }
    let began = std::time::Instant::now();
    let coming = tarpon_gpu::title_memory_coming(&shown_of(slices, within, len));
    count(15, began.elapsed().as_nanos() as u64);
    Some(coming)
}

/// [`coming`], of a page list's bytes: the addresses that show `pages`
/// marked as memory bytes come into, for as long as what is returned lives.
/// (`offset` goes unused: the mark is per page, and every page the list
/// names gets at least one byte of the write.)
pub(crate) fn coming_into(
    pages: &[usize],
    _offset: usize,
    len: usize,
) -> Option<tarpon_gpu::Coming> {
    if level() == 0 || len == 0 {
        return None;
    }
    let began = std::time::Instant::now();
    let shown: Vec<(usize, usize)> = super::shown_at(pages)
        .into_iter()
        .map(|at| (at, PAGE))
        .collect();
    let coming = tarpon_gpu::title_memory_coming(&shown);
    count(15, began.elapsed().as_nanos() as u64);
    Some(coming)
}

/// An access to `at` faulted (`write`: a write): whether the table's page
/// there is mapped now, so that the access can be made again.
fn fault(at: usize, write: bool, pc: usize) -> bool {
    line_timer::tick();
    if CHANGING.with(|c| c.get()) || !ANY.load(Ordering::Acquire) {
        return false;
    }
    let page = at - at % PAGE;
    // Mapped already (another thread was first, or a guard of the GPU side
    // made it read-only): not ours.
    if table().get(&page).is_none_or(|e| e.mapped) {
        return false;
    }
    let started = std::time::Instant::now();
    // (A panic goes no further than here, what is above is Windows'; and it
    // is tried once more, the access would end the title.)
    let done = std::panic::catch_unwind(|| map_now(page)).unwrap_or_else(|_| {
        tracing::error!(
            at = format_args!("{at:#x}"),
            "mapping a page the title touched panicked: tried again"
        );
        std::panic::catch_unwind(|| map_now(page)).unwrap_or(false)
    });
    if done {
        count(4, 1);
        count(5, started.elapsed().as_nanos() as u64);
        let title = title_offset(pc);
        if title.is_some() {
            count(11, 1);
        }
        // The first ones said, by who touched the page: the title's code
        // (its image) or ours.
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
            let by = match title {
                Some(offset) => format!("title+{offset:#x}"),
                None => format!("{pc:#x} (not the title's code)"),
            };
            tracing::info!(
                at = format_args!("{at:#x}"),
                write,
                by,
                "a page shown by the table of streamed pages was touched and mapped (TARPON_SOFT_PAGES)"
            );
        }
    } else {
        count(10, 1);
    }
    done
}

/// `pc`'s offset in the title's main image, if it lies in it.
fn title_offset(pc: usize) -> Option<usize> {
    static IMAGE: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    let &(base, size) = IMAGE
        .get_or_init(|| {
            let base = crate::runtime::main_image()?;
            // SAFETY: a mapped PE image: its DOS header's offset of the NT
            // headers, and the optional header's `SizeOfImage` (0x50 into
            // them).
            let size = unsafe {
                let nt =
                    base + (base as *const u8).add(0x3c).cast::<u32>().read_unaligned() as usize;
                (nt as *const u8).add(0x50).cast::<u32>().read_unaligned() as usize
            };
            Some((base, size))
        })
        .as_ref()?;
    (base..base + size).contains(&pc).then(|| pc - base)
}

/// This thread maps the page at `page` ([`fault`]): the entry's mark, until
/// it is done or (a panic) gives up.
fn map_now(page: usize) -> bool {
    // The system calls with no lock held (a cut, a map: 0.2 ms and more at
    // times, and our GPU side reads through the table 100,000 times a
    // second), the entry marked: who would change it waits ([`free_of`]),
    // and so does who wants it mapped too.
    let mut slow = Slow::new("the mapping of a page");
    let (slice, own, mut mapping) = loop {
        let mut table = table_mut();
        let Some(e) = table.get_mut(&page) else {
            return false;
        };
        if e.mapped {
            return true;
        }
        if !e.busy {
            e.busy = true;
            MAPPING_NOW.fetch_add(1, Ordering::SeqCst);
            break (e.slice.clone(), e.own, Mapping { page, done: false });
        }
        drop(table);
        slow.turn(page);
    };
    // From the moment the view is there any thread of the title's may write
    // it, with no fault, and the GPU side is told of the view only after:
    // until it is, what was read of the page at its other addresses is not
    // known to be what is there.
    CHANGING.with(|c| c.set(true));
    let done = show(page, PAGE, &slice, own) || show(page, PAGE, &slice, false);
    CHANGING.with(|c| c.set(false));
    if done {
        // Ordinary view memory from now on (guarded and asked as such), and
        // writable: the same bytes guarded at other views are looked at
        // again.
        tarpon_gpu::title_memory_soft_mapped(page, PAGE);
    }
    mapping.done = done;
    drop(mapping);
    done
}

/// This thread maps the page at `page` ([`map_now`]): the entry's mark, and
/// the count of those that map, until it is done or (a panic) gives up. A
/// mark that stays would have every call of the title's there wait for ever.
struct Mapping {
    page: usize,
    done: bool,
}

impl Drop for Mapping {
    fn drop(&mut self) {
        MAPPING_NOW.fetch_sub(1, Ordering::SeqCst);
        let mut table = table_mut();
        if let Some(e) = table.get_mut(&self.page) {
            e.busy = false;
            if self.done {
                e.mapped = true;
                e.own = true;
            }
        }
    }
}

/// The system calls of a fault's mapping; `own`: the placeholder at `base`
/// is `PAGE` long already (as ReVIctory's `show`: no view bookkeeping, no
/// retile — the GPU side reads through the table, and the view is there for
/// whoever touched the page).
fn show(base: usize, len: usize, slice: &Slice, own: bool) -> bool {
    let map_view = || {
        // SAFETY: maps the section over a placeholder; acts only on one.
        unsafe {
            MapViewOfFile3(
                slice.section.handle,
                GetCurrentProcess(),
                base as *const _,
                (slice.index * PAGE) as u64,
                len,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        }
    };
    let mut view = if own {
        map_view()
    } else {
        MEMORY_MAPPED_VIEW_ADDRESS {
            Value: std::ptr::null_mut(),
        }
    };
    if view.Value as usize != base {
        // SAFETY: splits an enclosing placeholder around `[base, base + len)`.
        let _ = unsafe { VirtualFree(base as *mut _, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) };
        view = map_view();
    }
    if view.Value as usize != base {
        tracing::warn!(
            address = format_args!("{base:#x}"),
            len,
            error = %std::io::Error::last_os_error(),
            "mapping a touched page failed (not a placeholder?)"
        );
        return false;
    }
    if !slice.section.commit_shown(slice.index, base, len) {
        // SAFETY: the view just mapped, back to a placeholder.
        unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
        return false;
    }
    true
}

/// Copies between title memory at `title` (inside one page) and host memory
/// at `host` (`write`: into title memory), through the section's own view of
/// the page the table shows there. False if it shows none (the caller
/// copies as before).
fn read_write(title: usize, host: *mut u8, len: usize, write: bool) -> bool {
    let page = title - title % PAGE;
    let within = title - page;
    if within + len > PAGE {
        return false;
    }
    let slice = {
        let table = table();
        let Some(e) = table.get(&page) else {
            return false;
        };
        e.slice.clone()
    };
    let committed = super::on_wine()
        || slice
            .section
            .committed
            .get(slice.index / 64)
            .is_some_and(|word| word.load(Ordering::Acquire) >> (slice.index % 64) & 1 != 0);
    if !write && !committed {
        // Never written anywhere: zeros.
        count(12, 1);
        // SAFETY: the caller's `len` writable bytes.
        unsafe { host.write_bytes(0, len) };
        return true;
    }
    let Some(mut view) = View::map(&slice, 1) else {
        return false;
    };
    let at = view.bytes().as_mut_ptr();
    // SAFETY: the view holds `len` committed read-write bytes of the slice's
    // page, `within + len <= PAGE`, and the caller's bytes.
    unsafe {
        if write {
            std::ptr::copy_nonoverlapping(host, at.add(within), len);
        } else {
            std::ptr::copy_nonoverlapping(at.add(within), host, len);
        }
    }
    true
}

/// The 5 s line of what the table did, or `None` with the table off and
/// nothing ever shown by it.
pub(super) fn line(secs: f64) -> Option<String> {
    if level() == 0 && !ANY.load(Ordering::Acquire) {
        return None;
    }
    let gpu = tarpon_gpu::soft_counts();
    let n: [f64; 32] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed) as f64);
    Some(format!(
        "soft pages per {secs:.0} s: {:.1} pages changed, {:.1} copies in the table, \
         {:.1} touched pages mapped ({:.2} ms), {:.1} pages unmapped after a fault, \
         {:.1} views of before taken away, {:.1} handed back to ordinary mapping, \
         {:.1} pages read through the GPU side, {:.1} written through it, \
         {:.1} pages written straight into ({:.2} ms marking the pages bytes come into)",
        n[0] / secs,
        n[2] / secs,
        n[4] / secs,
        n[5] / 1e6 / secs,
        n[6] / secs,
        n[7] / secs,
        n[8] / secs,
        gpu[0] as f64 / secs,
        gpu[1] as f64 / secs,
        n[13] / secs,
        n[15] / 1e6 / secs,
    ))
}

/// The 5 s timer of [`line`], as [`super::map_count`]'s: called from the
/// table's hot paths.
mod line_timer {
    use super::*;

    static START: LazyLock<std::time::Instant> = LazyLock::new(std::time::Instant::now);
    static LAST: AtomicU64 = AtomicU64::new(0);
    static LOGGING: AtomicBool = AtomicBool::new(false);

    pub(super) fn tick() {
        if level() == 0 && !ANY.load(Ordering::Acquire) {
            return;
        }
        let now = START.elapsed().as_millis() as u64;
        let last = LAST.load(Ordering::Relaxed);
        if now < last + 5000 || LOGGING.swap(true, Ordering::Acquire) {
            return;
        }
        LAST.store(now, Ordering::Release);
        if let Some(line) = line(5.0) {
            tracing::info!("{line}");
        }
        LOGGING.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::*;
    // (The one name the two `use`s above share: the table's, not the
    // old path's `slice_at`.)
    use super::slice_at;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};

    /// One at a time: the tests share the table, the reservations and the
    /// level. The level goes back to the environment's (unset in the tests:
    /// off) when the test ends, a failed one too, and the table empties, so
    /// the tests of the old path around them see the table as off.
    struct Soft {
        _alone: std::sync::MutexGuard<'static, ()>,
    }

    impl Soft {
        fn new() -> Soft {
            Soft::level(1)
        }

        fn level(level: u8) -> Soft {
            static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
            let alone = ALONE.lock().unwrap_or_else(|e| e.into_inner());
            TEST_LEVEL.store(level, Ordering::Relaxed);
            Soft { _alone: alone }
        }
    }

    impl Drop for Soft {
        fn drop(&mut self) {
            TEST_LEVEL.store(u8::MAX, Ordering::Relaxed);
            TABLE.write().unwrap_or_else(|e| e.into_inner()).clear();
            ANY.store(false, Ordering::Relaxed);
            RESERVED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    /// Physical pages, a pool reservation with them mapped, and a
    /// destination reservation; the table on.
    fn setup() -> (Vec<usize>, *mut c_void, *mut c_void) {
        let mut pages = [0usize; 3];
        let mut n = 3;
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        assert_eq!(n, 3);
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (pool, dest) = (reserve(), reserve());
        assert!(!pool.is_null() && !dest.is_null());
        assert_eq!(XMemMapPhysicalPages(pool, 3, pages.as_ptr()), pool);
        (pages.to_vec(), pool, dest)
    }

    /// The state of `[at, at + PAGE)`.
    fn query(at: usize) -> MEMORY_BASIC_INFORMATION {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, std::mem::size_of_val(&info)) };
        assert_ne!(n, 0);
        info
    }

    /// The copies go into the table with no view mapped, read through the
    /// section's view, and a touch maps the page where it was touched.
    #[test]
    fn copies_record_read_and_faults_map() {
        let _soft = Soft::new();
        let (pages, pool, dest) = setup();
        let at = |p: *mut c_void, page: usize| p.wrapping_byte_add(page * PAGE);
        // SAFETY: the pool's pages are mapped read-write.
        unsafe {
            at(pool, 0).cast::<u8>().write(7);
            at(pool, 2).cast::<u8>().write(9);
        }
        assert_eq!(copies(dest as usize, pool as usize, 3 * PAGE), Some(true));
        // The table shows the destination; no view is mapped there.
        assert!(slice_at(dest as usize).is_some());
        assert_eq!(query(dest as usize).State, MEM_RESERVE);
        // Reads go through the table: the section's own view, not the
        // address (a page mapped nowhere is zeros).
        let mut out = [0u8; PAGE];
        assert!(read_write(dest as usize, out.as_mut_ptr(), PAGE, false));
        assert_eq!(out[0], 7);
        assert!(read_write(
            dest as usize + 2 * PAGE,
            out.as_mut_ptr(),
            1,
            false
        ));
        assert_eq!(out[0], 9);
        // A touch maps the page there, and the access can be made again.
        assert!(fault(dest as usize, false, 0));
        assert_eq!(query(dest as usize).State, MEM_COMMIT);
        // SAFETY: the fault mapped a read-write view of the page.
        assert_eq!(unsafe { dest.cast::<u8>().read() }, 7);
        // The same copy again: the page is the same, and stays mapped.
        assert_eq!(copies(dest as usize, pool as usize, 3 * PAGE), Some(true));
        assert_eq!(query(dest as usize).State, MEM_COMMIT);
        // A different source page: the faulted view goes, the table shows
        // the new page (a touch maps the new one).
        assert_eq!(
            copies(dest as usize, at(pool, 2) as usize, PAGE),
            Some(true)
        );
        assert_eq!(query(dest as usize).State, MEM_RESERVE);
        assert!(slice_at(dest as usize).is_some());
        assert!(fault(dest as usize, false, 0));
        // SAFETY: the fault mapped a read-write view of the new page.
        assert_eq!(unsafe { dest.cast::<u8>().read() }, 9);
        assert_eq!(
            page_table().pages[&pages[2]].index,
            slice_at(dest as usize).expect("the table shows it").index
        );
    }

    /// The title's own map over a table address takes the pages out (and
    /// the free forgets them).
    #[test]
    fn the_old_path_takes_and_frees() {
        let _soft = Soft::new();
        let (pages, pool, dest) = setup();
        assert_eq!(copies(dest as usize, pool as usize, 3 * PAGE), Some(true));
        assert!(slice_at(dest as usize).is_some());
        // The title's own map over the same addresses.
        assert_eq!(XMemMapPhysicalPages(dest, 3, pages.as_ptr()), dest);
        assert_eq!(query(dest as usize).State, MEM_COMMIT);
        assert!(slice_at(dest as usize).is_none(), "taken out of the table");
        // Copies over them again: the views go, the table takes over.
        assert_eq!(copies(dest as usize, pool as usize, 3 * PAGE), Some(true));
        assert_eq!(query(dest as usize).State, MEM_RESERVE);
        // The free of the reservation forgets what the table shows.
        freed(dest as usize, 0);
        assert!(slice_at(dest as usize).is_none());
    }

    /// An unmapping copy (`from` 0) takes the pages out of the table.
    #[test]
    fn an_unmapping_copy_takes_the_pages_out() {
        let _soft = Soft::new();
        let (_pages, pool, dest) = setup();
        assert_eq!(copies(dest as usize, pool as usize, 2 * PAGE), Some(true));
        assert!(slice_at(dest as usize).is_some());
        assert_eq!(copies(dest as usize, 0, 2 * PAGE), Some(true));
        assert!(slice_at(dest as usize).is_none());
        assert_eq!(query(dest as usize).State, MEM_RESERVE);
    }

    /// The pages behind a destination are written in place through the
    /// section's view (`TARPON_SOFT_WRITE_PAGES`): the bytes land where
    /// the title looks for them, and a page mapped there or one the table
    /// does not show is no longer behind.
    #[test]
    fn behind_writes_the_pages_in_place() {
        let _soft = Soft::new();
        let (_pages, pool, dest) = setup();
        assert_eq!(copies(dest as usize, pool as usize, 2 * PAGE), Some(true));
        let pages = behind(dest as usize, 2 * PAGE).expect("the table shows them");
        assert!(pages.still());
        let filled = pages
            .write(
                |out| -> Result<usize, crate::modules::xgameruntime::HRESULT> {
                    assert_eq!(out.len(), 2 * PAGE);
                    out[0] = 5;
                    out[PAGE] = 6;
                    Ok(out.len())
                },
            )
            .expect("the pages were written");
        assert!(filled.is_ok());
        assert!(pages.still());
        // A read through the table sees them: the section's view holds the
        // bytes the write put there.
        let mut out = [0u8; PAGE];
        assert!(read_write(dest as usize, out.as_mut_ptr(), PAGE, false));
        assert_eq!(out[0], 5);
        assert!(read_write(
            dest as usize + PAGE,
            out.as_mut_ptr(),
            PAGE,
            false
        ));
        assert_eq!(out[0], 6);
        // Consecutive slices of one section are one run (the in-place path).
        let first = slice_at(dest as usize).expect("shown");
        let second = slice_at(dest as usize + PAGE).expect("shown");
        let grouped = runs_of([first, second].iter());
        assert_eq!(grouped.len(), 1);
        assert_eq!(grouped[0].1, 2);
        // A page mapped there is no longer behind (a fault maps it).
        assert!(fault(dest as usize, false, 0));
        assert!(behind(dest as usize, PAGE).is_none());
        // Nor is a page the table does not show.
        assert!(behind(dest as usize + 2 * PAGE, PAGE).is_none());
    }

    /// Pages behind a destination of two sections: not one run, so they are
    /// written through a buffer, run by run, and land where the title looks
    /// for them.
    #[test]
    fn behind_writes_the_runs_of_several_sections() {
        let _soft = Soft::new();
        let alloc = || {
            let mut page = [0usize; 1];
            let mut n = 1;
            assert_eq!(XMemAllocatePhysicalPages(0, &mut n, page.as_mut_ptr()), 1);
            page[0]
        };
        let (a, b) = (alloc(), alloc());
        let reserve = || {
            XMemVirtualAlloc(
                std::ptr::null_mut(),
                PAGE,
                MEM_RESERVE | PAGES_64K,
                0,
                PAGE_READWRITE,
            )
        };
        let (pool, pool2, dest) = (reserve(), reserve(), reserve());
        assert!(!pool.is_null() && !pool2.is_null() && !dest.is_null());
        assert_eq!(XMemMapPhysicalPages(pool, 1, [a].as_ptr()), pool);
        assert_eq!(XMemMapPhysicalPages(pool2, 1, [b].as_ptr()), pool2);
        assert_eq!(copies(dest as usize, pool as usize, PAGE), Some(true));
        assert_eq!(
            copies(dest as usize + PAGE, pool2 as usize, PAGE),
            Some(true)
        );
        let behind = behind(dest as usize, 2 * PAGE).expect("the table shows them");
        let filled = behind
            .write(
                |out| -> Result<usize, crate::modules::xgameruntime::HRESULT> {
                    out[0] = 5;
                    out[PAGE] = 6;
                    Ok(out.len())
                },
            )
            .expect("the runs were written");
        assert!(filled.is_ok());
        let mut out = [0u8; PAGE];
        assert!(read_write(dest as usize, out.as_mut_ptr(), PAGE, false));
        assert_eq!(out[0], 5);
        assert!(read_write(
            dest as usize + PAGE,
            out.as_mut_ptr(),
            PAGE,
            false
        ));
        assert_eq!(out[0], 6);
    }

    /// [`coming_into`] marks the pages bytes come into while it lives
    /// (`TARPON_COMING_WAITS`), of a page list as well as of a
    /// destination's own slices.
    #[test]
    fn coming_marks_what_is_written() {
        let _soft = Soft::new();
        let (pages, pool, dest) = setup();
        assert_eq!(copies(dest as usize, pool as usize, PAGE), Some(true));
        assert!(coming_into(&pages, 0, PAGE).is_some());
        let behind = behind(dest as usize, PAGE).expect("the table shows it");
        let filled = behind
            .write(
                |out| -> Result<usize, crate::modules::xgameruntime::HRESULT> {
                    out[0] = 1;
                    Ok(out.len())
                },
            )
            .expect("written");
        assert!(filled.is_ok());
        // The write told the addresses that show them: a read there is not
        // what was there before (the guard's copy reads the new bytes).
        let mut out = [0u8; PAGE];
        assert!(read_write(dest as usize, out.as_mut_ptr(), PAGE, false));
        assert_eq!(out[0], 1);
    }

    /// Level 2: the title's own maps are noted in the table, no view; a
    /// touch maps the page, a remap shows the new page's bytes, and an
    /// unmap takes the page out.
    #[test]
    fn the_titles_own_maps_go_into_the_table_at_level_2() {
        let _soft = Soft::level(2);
        let (pages, pool, dest) = setup();
        let (pool_at, dest_at) = (pool as usize, dest as usize);
        // `setup` mapped the pool at level 2: no view, in the table.
        assert!(slice_at(pool_at).is_some());
        assert_eq!(query(pool_at).State, MEM_RESERVE);
        // The bytes are there through the table, and a touch maps them.
        let byte = |k: u8| [k; 16];
        let mut one = byte(7);
        assert!(read_write(pool_at, one.as_mut_ptr(), 16, true));
        let mut out = [0u8; 16];
        assert!(read_write(pool_at, out.as_mut_ptr(), 16, false));
        assert_eq!(out, byte(7));
        assert!(fault(pool_at, false, 0));
        assert_eq!(query(pool_at).State, MEM_COMMIT);
        // SAFETY: the fault mapped a read-write view of the page.
        assert_eq!(unsafe { pool.cast::<u8>().read() }, 7);
        // The same map again keeps the mapped page.
        assert_eq!(XMemMapPhysicalPages(pool, 1, pages.as_ptr()), pool);
        assert_eq!(query(pool_at).State, MEM_COMMIT);
        // Another page there: the view goes, the new page's bytes are seen
        // through the same address after a touch.
        let mut other = byte(9);
        assert!(read_write(pool_at + PAGE, other.as_mut_ptr(), 16, true));
        assert_eq!(XMemMapPhysicalPages(pool, 1, pages[1..].as_ptr()), pool);
        assert_eq!(query(pool_at).State, MEM_RESERVE);
        assert!(read_write(pool_at, out.as_mut_ptr(), 16, false));
        assert_eq!(out, byte(9), "read through the table: the new page");
        assert!(fault(pool_at, false, 0));
        // SAFETY: as above.
        assert_eq!(unsafe { pool.cast::<u8>().read() }, 9);
        // A copy from the pool pages (the title's flow) sees the table's
        // pages as its sources.
        assert_eq!(copies(dest_at, pool_at, 3 * PAGE), Some(true));
        assert!(read_write(dest_at, out.as_mut_ptr(), 16, false));
        assert_eq!(out, byte(9));
        // Scatter goes the same way.
        let addresses = [
            pool.wrapping_byte_add(PAGE),
            pool.wrapping_byte_add(2 * PAGE),
        ];
        assert_eq!(
            XMemMapPhysicalPagesScatter(addresses.as_ptr(), 2, pages.as_ptr()),
            1
        );
        assert_eq!(query(pool_at + PAGE).State, MEM_RESERVE);
        assert!(slice_at(pool_at + 2 * PAGE).is_some());
        // An unmap takes the pages out of the table.
        assert_eq!(XMemMapPhysicalPages(pool, 3, std::ptr::null()), pool);
        assert!(slice_at(pool_at).is_none());
        assert!(slice_at(pool_at + PAGE).is_none());
        // Outside the reservations of ours: not the table's (the old path).
        let mut physical = physical();
        let slices: Vec<Slice> = vec![page_table().pages[&pages[0]].clone()];
        assert!(!maps(&mut physical, 0x7d00_0000_0000, &slices));
    }

    /// Below level 2 the title's own maps map views as before.
    #[test]
    fn the_titles_own_maps_map_views_at_level_1() {
        let _soft = Soft::new();
        let (_pages, pool, _dest) = setup();
        assert!(slice_at(pool as usize).is_none());
        assert_eq!(query(pool as usize).State, MEM_COMMIT);
    }
}
