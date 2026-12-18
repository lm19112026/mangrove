//! Which title memory changed since a host copy took it (decision 0007,
//! "Copies of title memory" and "Change tracking"). Each host copy of title
//! memory (`crate::shadow`) and each texture's staging (`crate::texture`)
//! tracks its memory ([`Tracked`]): the 64 KiB pages it has not taken since
//! they last changed. Taking pages makes their blocks read-only (guards);
//! the first write to a guarded block faults into our vectored handler,
//! which gives write access back and marks the block changed in every copy
//! holding it. Writers that do not fault say so: our own and the kernel's
//! writes into title memory ([`writing`], before they write), and the
//! runtime mapping or unmapping memory ([`title_memory_remapped`]). So
//! bringing a copy up to date costs what changed since, not how much memory
//! it covers: no system call for memory nobody wrote.
//!
//! Only the runtime's GPU memory is tracked: its write-watched pools, its
//! physical-page views and their placeholders. Other memory a copy takes
//! (the C heap, where the kernel writes system call results into buffers a
//! guard would make fail) is copied whole every time.
//!
//! Blocks that cannot be made read-only (placeholders, nothing mapped)
//! read as zeros and count as taken: only a mapping changes them, which the
//! runtime reports.
//!
//! Physical pages may be mapped at several addresses (the title fills
//! pages through a pool view and maps them into its heaps), so a write at
//! one is a change at all of them: the runtime says where else memory is
//! mapped whenever it maps it ([`title_memory_aliased`]); taking a page
//! guards every address showing it, and a write at any of them marks the
//! trackers at all. (Asking the runtime at each take instead waited for
//! its lock, which the title's page mappings hold: 4 s per world frame.)
//! DirectStorage writing pages through views of the runtime's own reports
//! the addresses showing them as written.
//!
//! shortcut: a system call writing into a guarded block fails; the known
//! ones (file reads, DirectStorage) open their blocks first. Memory freed
//! and allocated again while a tracker holds it is not seen.
//!
//! Under Rosetta (Wine on macOS) memory is tracked only when asked for, with
//! the stores Rosetta cannot resume rewritten at load time: see
//! [`fault_tracking`].

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, RwLock};

/// Whether title writes may fault into a tracker: the guards here and the
/// write watch of the runtime's pools (`tarpon_hle`'s `XMemVirtualAlloc`,
/// which Wine emulates with page protection). Every store that hits a
/// tracked page must be resumed after the fault. Rosetta cannot resume
/// some: it prints `unexpectedly need to EmulateForward on a synchronous
/// exception` and the process hangs (issue #1). On macOS 27
/// those are AVX masked stores that start in writable memory and end in a
/// protected page, and `vcvtps2ph` stores anywhere in one; the loader
/// rewrites both as plain stores whenever tracking runs under Rosetta
/// ([`stores_need_patching`]). Earlier Rosetta also stops on a plain 32-byte
/// `vmovups` across pages (macOS 26.6, #1), and #144 hung on an M1 with
/// both switches on, so under Rosetta tracking stays off unless
/// `TARPON_FAULT_TRACKING=1` asks for it. Without tracking, copies take
/// their memory whole every time, as they do for memory that is not the
/// runtime's (tens of GB per world frame, #50). `0` turns tracking off
/// anywhere. Tests keep it on: their stores do not cross pages.
pub fn fault_tracking() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        decide(
            std::env::var("TARPON_FAULT_TRACKING").ok().as_deref(),
            cfg!(test) || !rosetta(),
        )
    });
    *ON
}

/// Whether tracking runs under Rosetta, so the stores Rosetta cannot resume
/// after a fault must be rewritten at load time (`tarpon_loader::masked`).
pub fn stores_need_patching() -> bool {
    fault_tracking() && rosetta()
}

/// `fault_tracking` from the variable's value and the default.
fn decide(var: Option<&str>, default: bool) -> bool {
    match var {
        Some("1") => true,
        Some("0") => false,
        _ => default,
    }
}

/// Whether x86-64 code here runs under Rosetta: Wine on macOS, whose
/// x86-64 Wine only runs that way on the Apple silicon Macs D3DMetal needs.
pub fn rosetta() -> bool {
    use std::ffi::{CStr, c_char};
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type HostVersion = unsafe extern "C" fn(*mut *const c_char, *mut *const c_char);
    // SAFETY: ntdll is always loaded and both names end with a NUL. Wine's
    // `wine_get_host_version` (cdecl, two out pointers) sets them to static
    // strings: the host's `uname` system name and release.
    unsafe {
        let Some(f) = GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_host_version".as_ptr().cast(),
        ) else {
            return false;
        };
        let f: HostVersion = std::mem::transmute(f);
        let (mut sysname, mut release) = (std::ptr::null(), std::ptr::null());
        f(&mut sysname, &mut release);
        !sysname.is_null() && CStr::from_ptr(sysname) == c"Darwin"
    }
}

/// The unit tracked and copied: 64 KiB, the console's page. Finer units
/// made the checks of the world's big buffers cost more than the copies
/// they saved.
pub(crate) const PAGE: usize = 64 << 10;

/// The pages a tracker has not taken since they changed, what it saves of
/// pages it armed, its bit in [`DIRTY`] (none: always taken as dirty),
/// whether it is a host buffer copy's (the only trackers [`retake`] marks),
/// any pages retaken/remapped whose baseline hashes must be discarded, the
/// bytes `[start, end)` it tracks, and whether it is a descriptor heap's
/// ([`track_heap`]).
struct Changed(
    Mutex<BTreeSet<usize>>,
    Mutex<Saved>,
    Option<u32>,
    bool,
    std::sync::atomic::AtomicBool,
    Mutex<BTreeSet<usize>>,
    (usize, usize),
    bool,
    // `TARPON_STAGING_DIRTY_WHY`: what made the tracker dirty since it was last clean (`WHY_*` bits).
    std::sync::atomic::AtomicU8,
);

/// A bit per tracker, set while it holds changed pages: set and cleared
/// under the tracker's lock, read without one ([`Tracked::clean`]). Dense,
/// so that a submission asking about every copy its heaps reach (~14,000)
/// reads a few KB instead of a cache line per copy.
static DIRTY: [AtomicU64; DIRTY_WORDS] = [const { AtomicU64::new(0) }; DIRTY_WORDS];
const DIRTY_WORDS: usize = 1 << 14;

/// Bits of [`DIRTY`] given back, and the first never handed out.
static FREE_BITS: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));

fn dirty_bit() -> Option<u32> {
    let mut free = FREE_BITS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(bit) = free.0.pop() {
        return Some(bit);
    }
    let bit = free.1;
    (bit < (DIRTY_WORDS * 64) as u32).then(|| {
        free.1 += 1;
        bit
    })
}

fn set_dirty(bit: Option<u32>, dirty: bool) {
    if let Some(bit) = bit {
        let (word, mask) = (&DIRTY[bit as usize / 64], 1u64 << (bit % 64));
        if dirty {
            word.fetch_or(mask, Ordering::Release);
        } else {
            word.fetch_and(!mask, Ordering::Release);
        }
    }
}

/// A bit per tracker, set while a list holds a write its landing makes into
/// the tracker's memory on the CPU ([`landing_writes`]): the tracker counts
/// as changed meanwhile, whatever its pages say, as [`DIRTY`]'s bit would.
static LANDING: [AtomicU64; DIRTY_WORDS] = [const { AtomicU64::new(0) }; DIRTY_WORDS];

/// How many holds each set bit of [`LANDING`] has.
static LANDING_HOLDS: Mutex<std::collections::BTreeMap<u32, u32>> =
    Mutex::new(std::collections::BTreeMap::new());

/// The tracker with bit `bit` counts as changed while it is held (`on`, once
/// per hold) for a write a landing makes into its memory on the CPU (a
/// bottom-of-pipe write, a texture read back into a buffer:
/// `TARPON_BOTTOM_OF_PIPE_KNOWN`, `TARPON_READ_BACK_KNOWN`), and as its
/// pages say once every hold let go (`!on`). A preparation behind the
/// flight making that write passes no such copy by unasked (a refresh ask,
/// a heap's or page table's scan), so the copy is asked wherever it is
/// reached and the refresh lands the flight first where it meets the
/// write; the write itself marks its page changed when it lands.
pub(crate) fn landing_writes(bit: u32, on: bool) {
    let Some(word) = LANDING.get(bit as usize / 64) else {
        return;
    };
    let mask = 1u64 << (bit % 64);
    let mut holds = LANDING_HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    if on {
        let n = holds.entry(bit).or_insert(0);
        *n += 1;
        if *n == 1 {
            word.fetch_or(mask, Ordering::Release);
        }
    } else if let Some(n) = holds.get_mut(&bit) {
        *n -= 1;
        if *n == 0 {
            holds.remove(&bit);
            word.fetch_and(!mask, Ordering::Release);
        }
    }
}

/// Whether the tracker with bit `bit` holds no changed page (see
/// [`Tracked::clean`]) and no landing holds a write into its memory
/// ([`landing_writes`]).
pub(crate) fn clean_bit(bit: Option<u32>) -> bool {
    bit.is_some_and(|bit| {
        let (word, mask) = (bit as usize / 64, 1u64 << (bit % 64));
        (DIRTY[word].load(Ordering::Acquire) | LANDING[word].load(Ordering::Acquire)) & mask == 0
    })
}

/// One 64-tracker word of [`DIRTY`], for callers scanning many trackers at
/// once: with the trackers held for a landing's write ([`LANDING`]).
pub(crate) fn dirty_word(word: usize) -> u64 {
    DIRTY.get(word).map_or(0, |w| w.load(Ordering::Acquire))
        | LANDING.get(word).map_or(0, |w| w.load(Ordering::Acquire))
}

impl Drop for Changed {
    fn drop(&mut self) {
        if let Some(bit) = self.2 {
            set_dirty(Some(bit), false);
            FREE_BITS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .0
                .push(bit);
        }
    }
}

/// Pages (page numbers) whose bytes a tracker keeps when they are first
/// written after it took them, and those bytes: while shaders may be
/// writing its copy of them, what it held before (`crate::shadow`'s
/// copy-back of marked pages), with what the copy took of the page since
/// laid over them ([`Tracked::refreshed`]). The pages are armed by owner
/// (`crate::pipeland::owners`: one owner unless `TARPON_PIPELAND=owners`).
#[derive(Default)]
struct Saved {
    arming: crate::pipeland::owners::Arming,
    bytes: std::collections::HashMap<usize, Box<[u8]>>,
}

impl Saved {
    /// Whether page `page` is armed (by any owner).
    fn armed(&self, page: usize) -> bool {
        self.arming.armed(page)
    }
}

impl Changed {
    /// `pages` were taken: anything saved of them is stale.
    fn taken_many(&self, pages: &[usize]) {
        if pages.is_empty() {
            return;
        }
        let mut saved = self.1.lock().unwrap_or_else(|e| e.into_inner());
        if !saved.bytes.is_empty() {
            for &page in pages {
                saved.bytes.remove(&page);
            }
        }
    }

    /// Page `page` is about to change for the first time since it was
    /// taken: its bytes now, if armed for it.
    fn save(&self, page: usize) {
        let mut saved = self.1.lock().unwrap_or_else(|e| e.into_inner());
        if !saved.armed(page) || saved.bytes.contains_key(&page) {
            return;
        }
        let mut bytes = vec![0u8; PAGE].into_boxed_slice();
        if crate::host::read_into((page * PAGE) as *const u8, &mut bytes) {
            saved.bytes.insert(page, bytes);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SavedPages, 1);
        }
    }
}

/// Byte runs `[start, end)` in order.
pub(crate) type Runs = Vec<(usize, usize)>;

fn split_runs(pages: &[usize], from: usize, to: usize, unmapped: &[usize]) -> (Runs, Runs) {
    let (mut copy, mut zero): (Runs, Runs) = (Vec::new(), Vec::new());
    for &page in pages {
        let (a, b) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
        let runs = if unmapped.binary_search(&page).is_ok() {
            &mut zero
        } else {
            &mut copy
        };
        match runs.last_mut() {
            Some((_, end)) if *end == a => *end = b,
            _ => runs.push((a, b)),
        }
    }
    (copy, zero)
}

/// Title memory a host copy or texture staging takes: bytes `[start, end)`.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    changed: Arc<Changed>,
    /// Parts of the range on pages that are not the runtime's memory (in
    /// order): not tracked, copied whole at each use ([`Tracked::untracked`]).
    untracked: Vec<(usize, usize)>,
}

/// State of a page currently being transitioned to `PAGE_READONLY` outside
/// [`GUARDS`].
#[derive(Clone, Copy)]
struct GuardOp {
    /// Identifies the owning `protect_with_aliases` batch.
    op_id: u64,
    /// A concurrent write fault, kernel write, remap, or tracker drop raced
    /// with this transition: do not commit the page as taken, and reopen it to
    /// `PAGE_READWRITE` if `VirtualProtect(PAGE_READONLY)` succeeded.
    reopen: bool,
    /// A concurrent alias write or `retake` raced with this transition: keep
    /// the page read-only if `VirtualProtect(PAGE_READONLY)` succeeded, but do
    /// not clear the page from the caller's dirty set.
    skip_commit: bool,
}

struct Guards {
    /// Blocks (pages) we made read-only.
    protected: BTreeSet<usize>,
    /// Blocks currently being transitioned to `PAGE_READONLY` outside
    /// [`GUARDS`]. Removed only by the owning batch once it re-acquires
    /// [`GUARDS`]; any cancelled page is moved atomically into `opening`
    /// before releasing [`GUARDS`] to reopen it.
    guarding: BTreeMap<usize, GuardOp>,
    next_guard_op: u64,
    /// Page runs `[first, last)` currently being transitioned to
    /// `PAGE_READWRITE` outside [`GUARDS`].
    opening: Vec<(usize, usize)>,
    /// The trackers holding each page.
    holders: BTreeMap<usize, Vec<Arc<Changed>>>,
    /// Pages `[first, last)` of writes the guards do not see that are under
    /// way ([`Writing`]): not guarded until they end, or the write fails.
    busy: Vec<(usize, usize)>,
    /// Pages showing the same physical pages elsewhere, both ways, as the
    /// runtime told when it mapped them: a write at one marks the others,
    /// with no question to the runtime (whose lock its page mappings hold
    /// for long).
    alias_of: BTreeMap<usize, Vec<usize>>,
    /// Hot pages ([`hot_heap_pages`]): written again so soon after they
    /// were guarded that they are left open, changed in every tracker
    /// holding them, so every heap sync checks their slots; by the frame
    /// they went hot, and cooled [`hot_cool`] frames after
    /// ([`frame_end`]).
    hot: BTreeMap<usize, u32>,
    /// The frame ([`frame_end`]) each guarded page was last opened by a
    /// write ([`hot_heap_pages`]): a second within a frame or in two frames
    /// running makes it hot.
    opened_in: BTreeMap<usize, u32>,
    /// The frame ([`frame_end`]) each guarded page was last opened by the
    /// title's stores, with [`gpu_writes_guarded`]: shaders' writes open
    /// such a page as before ([`notify_written`]).
    stored_in: BTreeMap<usize, u32>,
    /// Pages a tracker took while nothing was committed there (they read as
    /// zeros and cannot be guarded): the title committing the memory later
    /// is no mapping the runtime reports ([`title_memory_committed_seen`]).
    unmapped_taken: BTreeSet<usize>,
    /// Tracked pages written this frame and the frame before (diagnostics).
    #[cfg(feature = "diagnostics")]
    written: BTreeSet<usize>,
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet<usize>,
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BTreeSet::new(),
    guarding: BTreeMap::new(),
    next_guard_op: 1,
    opening: Vec::new(),
    holders: BTreeMap::new(),
    busy: Vec::new(),
    alias_of: BTreeMap::new(),
    hot: BTreeMap::new(),
    opened_in: BTreeMap::new(),
    stored_in: BTreeMap::new(),
    unmapped_taken: BTreeSet::new(),
    #[cfg(feature = "diagnostics")]
    written: BTreeSet::new(),
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet::new(),
});

/// Wakes threads waiting for an unlocked `VirtualProtect(..., PAGE_READONLY)`
/// transition (and any cancellation reopen) to finish on a page.
static GUARDING_CV: Condvar = Condvar::new();
/// Wakes threads waiting for an unlocked `VirtualProtect(..., PAGE_READWRITE)`
/// transition to finish on a page.
static OPENING_CV: Condvar = Condvar::new();
/// Serializes unlocked `VirtualProtect(..., PAGE_READONLY)` / `VirtualQuery`
/// batches across parallel refresh workers so they do not stampede Wine's
/// `virtual_mutex` while write-fault handlers remain completely independent of
/// it. Never acquired while holding [`GUARDS`], and [`GUARDS`] is never
/// acquired while holding this lock.
///
/// Why it exists (checked against the code and notes, 9 Dec 2026): purely a
/// throttle. Wine's `virtual_mutex` already serializes every `VirtualProtect`,
/// `VirtualQuery` and `GetWriteWatch` of the process, so this lock adds no
/// exclusion any state depends on: the pages of a batch are marked in
/// `Guards::guarding` (a different, authoritative record) before the lock is
/// taken, and the filter only reads. The old scope covered the filter
/// (`GetWriteWatch` / `VirtualQuery` probes) and every `VirtualProtect` of a
/// take. With `TARPON_PROTECT_FILTER_FREE=1` the filter runs before the lock;
/// with `TARPON_PROTECT_LOCK_PER_CALL=1` the lock covers one
/// `VirtualProtect` call at a time (and no filter). `TARPON_REFRESH_COST=1`
/// itemizes the holders ([`crate::refresh_cost::ProtectSite`]).
static PROTECT_SYSCALL: Mutex<()> = Mutex::new(());

/// `TARPON_PROTECT_FILTER_FREE=1` (off by default): a take's runtime-page
/// filter runs before taking [`PROTECT_SYSCALL`], not under it.
fn protect_filter_free() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_PROTECT_FILTER_FREE"))
}

/// `TARPON_PROTECT_LOCK_PER_CALL=1` (off by default): [`PROTECT_SYSCALL`]
/// is held around each single `VirtualProtect` call only, so other takes
/// interleave between runs and the filter never runs under it.
fn protect_lock_per_call() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_PROTECT_LOCK_PER_CALL"))
}

/// Number of virtual pages currently recorded in [`ALIAS_MIRROR`] so unaliased
/// reads can skip locking entirely.
static ALIAS_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Chunk size for coarse alias prefiltering (`1 << 8 = 256` pages = 16 MiB).
const ALIAS_CHUNK_SHIFT: u32 = 8;

/// Read-mostly incremental mirror of [`Guards::alias_of`] with an O(log M)
/// per-chunk reference count map (`chunks`). Lock ordering is strictly
/// `GUARDS -> ALIAS_MIRROR`; readers acquire only `ALIAS_MIRROR.read()` and never
/// touch [`GUARDS`].
struct AliasMirror {
    map: BTreeMap<usize, Vec<usize>>,
    chunks: BTreeMap<usize, u32>,
    /// `map` as runs, kept up to date page by page: `first -> (last, deltas)`
    /// where every page `p` in `[first, last)` shows the same memory as the
    /// pages `p + delta` for each delta (sorted). A mapping of a long range
    /// at another address is one run however many pages it has, and the
    /// flights' footprints walk runs, not pages (35 ms a frame in the 4K
    /// boat save when they walked pages, and when the run held one delta
    /// each, because the pages shown at several addresses had to be walked).
    runs: BTreeMap<usize, (usize, Arc<[isize]>)>,
}

/// Page refreshes of the run view, and the microseconds they took.
pub(crate) static ALIAS_RUNS_BUILT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl AliasMirror {
    /// Makes the run view say what `map` says of `page`.
    fn refresh_runs(&mut self, page: usize) {
        let started = std::time::Instant::now();
        if let Some((&first, (last, deltas))) = self.runs.range(..=page).next_back()
            && *last > page
        {
            let (last, deltas) = (*last, deltas.clone());
            self.runs.remove(&first);
            if first < page {
                self.runs.insert(first, (page, deltas.clone()));
            }
            if page + 1 < last {
                self.runs.insert(page + 1, (last, deltas));
            }
        }
        if let Some(links) = self.map.get(&page).filter(|l| !l.is_empty()) {
            let mut deltas: Vec<isize> =
                links.iter().map(|&o| o as isize - page as isize).collect();
            deltas.sort_unstable();
            let (mut first, mut last) = (page, page + 1);
            let mut shared: Arc<[isize]> = deltas.into();
            if let Some((&pf, (pl, pd))) = self.runs.range(..page).next_back()
                && *pl == page
                && **pd == *shared
            {
                shared = pd.clone();
                first = pf;
                self.runs.remove(&pf);
            }
            if let Some((nl, nd)) = self.runs.get(&(page + 1))
                && **nd == *shared
            {
                last = *nl;
                self.runs.remove(&(page + 1));
            }
            self.runs.insert(first, (last, shared));
        }
        ALIAS_RUNS_BUILT[0].fetch_add(1, Ordering::Relaxed);
        ALIAS_RUNS_BUILT[1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    fn insert_link(&mut self, x: usize, y: usize) {
        let links = self.map.entry(x).or_default();
        if links.is_empty() {
            *self.chunks.entry(x >> ALIAS_CHUNK_SHIFT).or_insert(0) += 1;
        }
        if !links.contains(&y) {
            links.push(y);
        }
        self.refresh_runs(x);
    }

    fn dec_chunk(&mut self, page: usize) {
        let chunk = page >> ALIAS_CHUNK_SHIFT;
        if let Some(count) = self.chunks.get_mut(&chunk) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.chunks.remove(&chunk);
            }
        }
    }

    fn remove_page(&mut self, page: usize) {
        let Some(others) = self.map.remove(&page) else {
            return;
        };
        self.dec_chunk(page);
        self.refresh_runs(page);
        for other in others {
            let empty = if let Some(links) = self.map.get_mut(&other) {
                links.retain(|&p| p != page);
                links.is_empty()
            } else {
                false
            };
            if empty {
                self.map.remove(&other);
                self.dec_chunk(other);
            }
            self.refresh_runs(other);
        }
    }

    fn overlaps_chunks(&self, first: usize, last: usize) -> bool {
        if first >= last {
            return false;
        }
        let c0 = first >> ALIAS_CHUNK_SHIFT;
        let c1 = (last - 1) >> ALIAS_CHUNK_SHIFT;
        if c0 == c1 {
            self.chunks.contains_key(&c0)
        } else {
            self.chunks.range(c0..=c1).next().is_some()
        }
    }
}

static ALIAS_MIRROR: RwLock<AliasMirror> = RwLock::new(AliasMirror {
    map: BTreeMap::new(),
    chunks: BTreeMap::new(),
    runs: BTreeMap::new(),
});

thread_local! {
    /// Whether this thread holds the guard lock. A guarded block it faults
    /// on then is one the lock's own work touched (#50: an allocation made
    /// under the lock landed in a guarded block of the host heap, which
    /// title XMem blocks share), and taking the lock again would hang it.
    static HOLDING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Blocks opened by faults taken under the guard lock, for its next holder
/// to mark changed (0: free slot). Fixed: the handler must not allocate.
static OPENED_UNDER_LOCK: [std::sync::atomic::AtomicUsize; 64] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 64];

/// Whether any block waits in them: the next holder of the lock scans
/// [`OPENED_UNDER_LOCK`] only when one was opened, not on every take. Only
/// touched while the lock is held, so a clear scan leaves no block behind.
static OPENED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records `page` in [`OPENED_UNDER_LOCK`] for the current or next holder of
/// [`GUARDS`] to mark changed. Lock-free and allocation-free.
// shortcut: with all 64 slots taken the block stays open without being marked
// (counted); a bigger table if that shows up.
fn note_opened_under_lock(page: usize) {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed, Release};
    if OPENED_UNDER_LOCK
        .iter()
        .any(|s| s.compare_exchange(0, page, AcqRel, Relaxed).is_ok())
    {
        OPENED.store(true, Release);
    } else {
        static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        LOST.fetch_add(1, Relaxed);
    }
}

thread_local! {
    /// `TARPON_GUARD_FAST_CHECK`: the pages this thread's refresh committed
    /// without the guard lock, for the compare after its copy.
    static FAST_COMMITTED: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The pages this thread committed without the guard lock since the last
/// call (`TARPON_GUARD_FAST_CHECK`).
pub(crate) fn take_fast_committed() -> Vec<usize> {
    FAST_COMMITTED.with_borrow_mut(std::mem::take)
}

/// A fault on the block `page` by the thread holding the guard lock: write
/// access back now, marked changed before the lock is released.
// shortcut: assumes a read-only block this thread writes while holding the
// lock is one of ours.
fn open_under_lock(page: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut old = 0;
    // SAFETY: a block of this process; fails harmlessly if it is gone.
    unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) };
    note_opened_under_lock(page);
}

/// The guard lock, held while this lives. With diagnostics, timed for the
/// line that took it ([`held_times`]).
struct Held {
    guard: Option<std::sync::MutexGuard<'static, Guards>>,
    #[cfg(feature = "diagnostics")]
    since: std::time::Instant,
    #[cfg(feature = "diagnostics")]
    line: u32,
}

/// `TARPON_GUARD_FAST`: pages that may no longer be `READY`, and every
/// page showing the same memory as one of them (under the guard lock, before
/// the change touches them).
fn unready(g: &Guards, pages: impl IntoIterator<Item = usize>) {
    if !crate::guard_fast::on() {
        return;
    }
    for page in pages {
        crate::guard_fast::unready(page);
        for &other in g.alias_of.get(&page).into_iter().flatten() {
            crate::guard_fast::unready(other);
        }
    }
}

/// Whether page `page` is as the guard pass finds a page guarded already:
/// guarded, not being guarded, opened or written by the kernel, and every
/// page showing the same memory guarded and quiet too (under the guard lock).
fn ready_now(g: &Guards, page: usize) -> bool {
    let quiet = |p: usize| {
        g.protected.contains(&p)
            && !g.guarding.contains_key(&p)
            && !is_opening(g, p)
            && !is_busy(g, p)
    };
    quiet(page)
        && g.alias_of
            .get(&page)
            .is_none_or(|links| links.iter().all(|&a| quiet(a)))
}

/// Tests: forgets the guard bookkeeping of pages `[first, last)` that an
/// earlier test left when it freed the memory without the guards knowing
/// (Windows gives a freed range to the next allocation at once): a stale
/// `protected` page is skipped by `protect`, so the new allocation would
/// stay writable and its writes go unseen (#31).
#[cfg(test)]
pub(crate) fn forget_stale_pages_for_test(first: usize, last: usize) {
    let mut g = guards();
    for page in first..last {
        g.protected.remove(&page);
        g.hot.remove(&page);
        g.opened_in.remove(&page);
        g.stored_in.remove(&page);
        if let Some(others) = g.alias_of.remove(&page) {
            for other in others {
                if let Some(back) = g.alias_of.get_mut(&other) {
                    back.retain(|&x| x != page);
                }
            }
        }
    }
}

/// The pages of `[from, to)` (within a tracker's `[start, end)`) a take
/// guards whole: `[first, end)` in pages. A range edge inside a page leaves
/// that page out unless it is the tracker's own edge.
fn whole_bounds(from: usize, to: usize, start: usize, end: usize) -> (usize, usize) {
    let first_whole = if from == start {
        from / PAGE
    } else {
        from.div_ceil(PAGE)
    };
    let end_whole = if to == end {
        to.div_ceil(PAGE)
    } else {
        to / PAGE
    };
    (first_whole, end_whole)
}

/// `TARPON_HITCH_FIX`: guards `pages` (sorted, deduplicated; the whole
/// changed pages of the trackers a batch of texture refreshes is about to
/// take) in one pass: one [`GUARDS`] hold, one `PROTECT_SYSCALL` hold, the
/// runtime-page filter over the union and one `VirtualProtect` a contiguous
/// run. Nothing is committed: the pages stay changed in every tracker, and
/// each take that follows finds them guarded and commits them without a
/// system call, as it does a page another tracker of the same memory took
/// first. A write in between faults and marks the page again, as a write
/// between a take and its read does.
pub(crate) fn guard_ahead(pages: &[usize]) {
    if pages.is_empty() || !fault_tracking() {
        return;
    }
    let started = crate::hitch::now();
    let mut g = guards();
    protect_with_aliases(
        &mut g,
        pages,
        &[],
        true,
        None,
        crate::refresh_cost::ProtectSite::TakeMany,
        |_| {},
    );
    drop(g);
    crate::hitch::since(crate::hitch::C::GuardAhead, started);
    crate::hitch::add(crate::hitch::C::GuardAheadPages, pages.len() as u64);
}

#[track_caller]
fn guards() -> Held {
    let guard = GUARDS.lock().unwrap_or_else(|e| e.into_inner());
    HOLDING.with(|h| h.set(true));
    let mut held = Held {
        guard: Some(guard),
        #[cfg(feature = "diagnostics")]
        since: std::time::Instant::now(),
        #[cfg(feature = "diagnostics")]
        line: std::panic::Location::caller().line(),
    };
    held.drain_opened_under_lock();
    held
}

impl Held {
    fn record_hold_segment(&mut self) {
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            let us = self.since.elapsed().as_micros() as u64;
            let line = u64::from(self.line);
            if let Some(slot) = HELD.iter().find(|s| {
                s[0].load(Relaxed) == line
                    || s[0].compare_exchange(0, line, Relaxed, Relaxed).is_ok()
            }) {
                slot[1].fetch_add(us, Relaxed);
                slot[2].fetch_max(us, Relaxed);
            }
        }
    }

    /// Reconciles any pages opened by re-entrant faults while [`GUARDS`] was
    /// held, without calling `VirtualProtect` or releasing [`GUARDS`].
    fn drain_opened_under_lock(&mut self) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        while OPENED.load(Acquire) && OPENED.swap(false, AcqRel) {
            for slot in &OPENED_UNDER_LOCK {
                let page = slot.swap(0, AcqRel);
                if page != 0 {
                    self.protected.remove(&page);
                    unready(self, [page]);
                    if let Some(op) = self.guarding.get_mut(&page) {
                        op.reopen = true;
                        op.skip_commit = true;
                    }
                    let others: Vec<usize> = self
                        .alias_of
                        .get(&page)
                        .into_iter()
                        .flatten()
                        .copied()
                        .collect();
                    cancel_guarding_aliases(self, &others);
                    mark_changed(self, page, page + 1, false);
                    for alias in others {
                        mark_changed(self, alias, alias + 1, false);
                    }
                    // A re-entrant fault is a write opening the page: it
                    // counts toward going hot ([`note_opened`]).
                    note_opened(self, &[page]);
                }
            }
        }
    }

    /// Releases [`GUARDS`] for the duration of `f` (used around `VirtualProtect`,
    /// `VirtualQuery`, and `GetWriteWatch` syscalls) and re-acquires it
    /// afterwards.
    fn unlock_for<R>(&mut self, f: impl FnOnce() -> R) -> R {
        self.drain_opened_under_lock();
        self.record_hold_segment();
        drop(self.guard.take());
        HOLDING.with(|h| h.set(false));
        let out = f();
        // Retaking the lock and draining what opened meanwhile (refreshes only).
        let _t = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Relock);
        let guard = GUARDS.lock().unwrap_or_else(|e| e.into_inner());
        HOLDING.with(|h| h.set(true));
        self.guard = Some(guard);
        #[cfg(feature = "diagnostics")]
        {
            self.since = std::time::Instant::now();
        }
        self.drain_opened_under_lock();
        out
    }

    /// Waits on `cv`, clearing [`HOLDING`] and hold-time accounting while
    /// [`GUARDS`] is released.
    fn wait(&mut self, cv: &'static Condvar) {
        static HANG: crate::hang::Label = crate::hang::Label(
            "a wait for title-memory guards in progress (watch: pages being guarded or opened)",
        );
        let _waits = crate::hang::within(&HANG);
        self.drain_opened_under_lock();
        self.record_hold_segment();
        let guard = self.guard.take().expect("held until dropped");
        HOLDING.with(|h| h.set(false));
        let guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        HOLDING.with(|h| h.set(true));
        self.guard = Some(guard);
        #[cfg(feature = "diagnostics")]
        {
            self.since = std::time::Instant::now();
        }
        self.drain_opened_under_lock();
    }
}

impl std::ops::Deref for Held {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        self.guard.as_ref().expect("held until dropped")
    }
}

impl std::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Guards {
        self.guard.as_mut().expect("held until dropped")
    }
}

/// Per line taking the guard lock: the line, microseconds held in all, the
/// longest hold (no allocation: the fault handler takes the lock).
#[cfg(feature = "diagnostics")]
static HELD: [[std::sync::atomic::AtomicU64; 3]; 16] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 16];

impl Drop for Held {
    fn drop(&mut self) {
        if self.guard.is_some() {
            self.drain_opened_under_lock();
            self.record_hold_segment();
            drop(self.guard.take());
            HOLDING.with(|h| h.set(false));
        }
    }
}

/// Since the last call, per line of this file taking the guard lock: (line,
/// milliseconds held, longest hold in milliseconds), most held first.
#[cfg(feature = "diagnostics")]
pub(crate) fn held_times() -> Vec<(u64, f64, f64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out: Vec<(u64, f64, f64)> = HELD
        .iter()
        .filter(|s| s[0].load(Relaxed) != 0)
        .map(|s| {
            (
                s[0].load(Relaxed),
                s[1].swap(0, Relaxed) as f64 / 1e3,
                s[2].swap(0, Relaxed) as f64 / 1e3,
            )
        })
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

fn is_busy(g: &Guards, page: usize) -> bool {
    g.busy.iter().any(|&(a, b)| (a..b).contains(&page))
}

fn is_opening(g: &Guards, page: usize) -> bool {
    g.opening.iter().any(|&(a, b)| (a..b).contains(&page))
}

fn overlaps_opening(g: &Guards, first: usize, last: usize) -> bool {
    first < last && g.opening.iter().any(|&(a, b)| a < last && first < b)
}

/// Prevents any in-flight `protect_with_aliases` on `others` (or their
/// aliases) from clearing tracker dirty state when it re-acquires [`GUARDS`],
/// without reopening their read-only guards.
fn cancel_guarding_aliases(g: &mut Guards, others: &[usize]) {
    if g.guarding.is_empty() || others.is_empty() {
        return;
    }
    for &alias in others {
        if let Some(op) = g.guarding.get_mut(&alias) {
            op.skip_commit = true;
        }
        if let Some(hop) = g.alias_of.get(&alias) {
            for &p in hop {
                if let Some(op) = g.guarding.get_mut(&p) {
                    op.skip_commit = true;
                }
            }
        }
    }
}

/// (page, other page) for the pages (page numbers) showing the same memory
/// as `pages` elsewhere.
fn aliases(g: &Guards, pages: &[usize]) -> Vec<(usize, usize)> {
    pages
        .iter()
        .flat_map(|&p| {
            g.alias_of
                .get(&p)
                .into_iter()
                .flatten()
                .map(move |&a| (p, a))
        })
        .collect()
}

/// Tracks `[start, start + len)` if it is the runtime's GPU memory (every
/// page changed at first); `None` for other memory, and with `views` false
/// for anything but its write-watched pools (physical-page views are
/// written through other views showing the same pages: the title fills
/// streamed textures and video planes through a pool view and maps the
/// pages into its tiled heap, where a guard sees none of it).
///
/// Only the pages of the range that are such memory are tracked; the rest is
/// never guarded and is copied whole at each use, as memory with no tracker.
/// (Textures' staging tracks with [`track_texture`].)
#[cfg(test)]
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, false, false, false)
}

/// [`track`] for a texture's staging (`crate::texture`): with
/// [`direct_textures_tracked`], title memory read in place (direct title
/// memory, `crate::direct`, which the runtime commits unwatched) counts as
/// the runtime's too, and its pages are guarded like a watched pool's.
pub(crate) fn track_texture(start: usize, len: usize) -> Option<Tracked> {
    track_as(start, len, true, false, false, direct_textures_tracked())
}

/// [`track`] for a shader-visible descriptor heap (named so by
/// [`others_over`]).
pub(crate) fn track_heap(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, false, true, false)
}

/// [`track`] for a host buffer copy: what shaders write lands in it, so a
/// [`retake`] of its memory marks it.
pub(crate) fn track_copy(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, true, false, false)
}

/// `TARPON_DIRECT_TEXTURES_TRACKED=1` (off by default; with fault
/// tracking): a texture over title memory read in place (`crate::direct`'s
/// spans, which `XMemVirtualAlloc` commits without a write watch) is
/// tracked by guards on its pages, as one in a watched pool is, instead of
/// being left untracked. Untracked, its whole memory is read and compared
/// with a kept copy of it at every host submission that may sample it
/// (`crate::texture`'s compared refresh): Grand Theft Auto VI's world
/// compared 320-480 MB a frame so with direct title memory on (the frame
/// line's "textures ... MB"), against 6-30 MB on the line whose in-place
/// memory was guarded. Shaders' writes there reach the trackers as for any
/// in-place memory (the view-write marks and declared ranges at the
/// landing, `notify_written`); the kernel's and our own writes open the
/// guards first (`writing`), as for watched memory. Only textures' trackers
/// take it: heaps and host copies keep their memory as before.
pub(crate) fn direct_textures_tracked() -> bool {
    #[cfg(test)]
    if let Some(on) = DIRECT_TEXTURES_TRACKED_TEST.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = fault_tracking() && crate::switch::on("TARPON_DIRECT_TEXTURES_TRACKED");
        if on {
            tracing::info!(
                "textures over title memory read in place are tracked by guards on their pages (TARPON_DIRECT_TEXTURES_TRACKED=1)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// [`direct_textures_tracked`] for the test on this thread (`None`: as
    /// the environment says).
    pub(crate) static DIRECT_TEXTURES_TRACKED_TEST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// Whether `[first, first + n)` (pages) lies in title memory read in place
/// that [`direct_textures_tracked`] has textures' trackers guard: the take's
/// filter keeps such pages as it keeps a watched pool's. Only those
/// trackers hold such pages ([`runtime_pages`] gives them no other), so the
/// filter keeps no page it refused before for any other tracker.
/// Reservations for physical pages that direct title memory mirrors are
/// left to the rules for views and placeholders, as before.
fn guards_in_place(first: usize, n: usize) -> bool {
    let (at, len) = (first * PAGE, n * PAGE);
    direct_textures_tracked()
        && crate::shadow::in_place_covers(at as u64, (at + len) as u64)
        && !crate::direct::reserved_over(at, len)
}

/// `TARPON_FILTER_LOCAL_FIRST=1` (off by default): the runtime-page filter
/// and `runtime_pages` ask what this process knows before they ask Wine.
/// Each `GetWriteWatch` / `VirtualQuery` takes Wine's `virtual_mutex`, which
/// the title's mapping calls and the faults that chain to Wine take too; in
/// the heavy scene ~380 + ~250 of them a frame cost ~125 ms of thread time
/// (n143), and they answered pages the runtime already knows: title memory
/// read in place ([`guards_in_place`], whose `GetWriteWatch` always fails,
/// that memory not being write-watched) and pages the table shows (no view
/// there, so `VirtualQuery` only said "free or reserved", which counts as the
/// runtime's).
fn filter_local_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| fault_tracking() && crate::switch::on("TARPON_FILTER_LOCAL_FIRST"))
}

/// [`runtime_run`] with the real answers.
fn runtime_run_now(first: usize, n: usize) -> bool {
    let local_first = filter_local_first();
    crate::filter_local::runtime_run(
        first,
        n,
        local_first,
        guards_in_place,
        |first, n| crate::soft::all(first * PAGE, first.saturating_add(n).saturating_mul(PAGE)),
        |first, n| {
            crate::refresh_cost::protect_filter_call(false);
            crate::hitch::add(crate::hitch::C::FilterCalls, 1);
            write_watched_range(first * PAGE, n * PAGE)
        },
    )
}

fn track_as(
    start: usize,
    len: usize,
    views: bool,
    copy: bool,
    heap: bool,
    in_place: bool,
) -> Option<Tracked> {
    if len == 0 || !fault_tracking() {
        return None;
    }
    let end = start + len;
    let pages = runtime_pages(start, end, views, in_place);
    if pages.is_empty() {
        return None;
    }
    install();
    // The rest of the range, as byte runs.
    let mut untracked: Vec<(usize, usize)> = Vec::new();
    let mut at = start;
    for &page in pages.iter().chain([&usize::MAX]) {
        let (a, b) = (
            (page.saturating_mul(PAGE)).max(start).min(end),
            (page.saturating_add(1).saturating_mul(PAGE)).min(end),
        );
        if at < a {
            untracked.push((at, a));
        }
        at = at.max(b);
    }
    // A tracker with untracked parts is never clean: no bit.
    let bit = if untracked.is_empty() {
        dirty_bit()
    } else {
        None
    };
    set_dirty(bit, true);
    let changed = Arc::new(Changed(
        Mutex::new(pages.iter().copied().collect()),
        Mutex::default(),
        bit,
        copy,
        std::sync::atomic::AtomicBool::new(false),
        Mutex::default(),
        (start, end),
        heap,
        std::sync::atomic::AtomicU8::new(0),
    ));
    let mut g = guards();
    for &page in &pages {
        g.holders.entry(page).or_default().push(changed.clone());
    }
    // A texture over a hot page would be uploaded at each use; a heap's
    // takes over one re-check its slots at each sync, which
    // `TARPON_HOT_HEAP_PAGES=1` accepts.
    if !copy && !(heap && heap_hot_allowed(pages[0])) && !g.hot.is_empty() {
        for &page in &pages {
            cool(&mut g, page, page + 1);
        }
    }
    drop(g);
    Some(Tracked {
        start,
        end,
        changed,
        untracked,
    })
}

/// Whether every byte of `[at, at + len)` lies in a single write-watched pool
/// (one lookup).
fn write_watched_range(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    if len == 0 {
        return false;
    }
    let _probe = crate::protect_probe::vm_call();
    let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
    // SAFETY: room for one answer; no reset, so nothing changes.
    unsafe {
        GetWriteWatch(
            0,
            at as *const _,
            len,
            (&raw mut found).cast(),
            &mut count,
            &mut granularity,
        ) == 0
    }
}

/// The pages of `[start, end)` that are the runtime's GPU memory: a
/// write-watched pool, or (with `views`) anything but plain committed memory
/// and images (views, placeholders, nothing mapped yet). Decided for every
/// region the range covers, and a page touching any other memory is left
/// out: a range can run past its allocation (a 4 MiB window of memory
/// outside buffers, `crate::shadow`), and when the first page alone decided,
/// a window starting in free memory had the process heap's pages after it
/// guarded; the heap's own code then faulted while holding its lock, and the
/// guard handler waited for the guard lock, whose holder waited for the heap
/// lock (the crate's tests hung).
///
/// With `in_place` ([`track_texture`]), whole pages of title memory read in
/// place ([`guards_in_place`]) are the runtime's too: plain committed memory
/// to `VirtualQuery`, but the runtime's pools all the same.
///
/// shortcut: memory free or reserved when the range is tracked counts as the
/// runtime's; another allocator committing it before the first take would
/// have it guarded.
fn runtime_pages(start: usize, end: usize, views: bool, in_place: bool) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_IMAGE, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // One pool holds it all (the common case; asking `VirtualQuery` costs
    // milliseconds in the runtime's big pools).
    let in_place_pool = || in_place && guards_in_place(first, last - first);
    let watched_pool = || write_watched_range(start & !(4096 - 1), end - (start & !(4096 - 1)));
    // In-process answer first when asked to; the `||` makes the value the
    // same either way.
    let local_first = filter_local_first();
    let pool =
        (local_first && in_place_pool()) || watched_pool() || (!local_first && in_place_pool());
    if pool {
        return (first..last).collect();
    }
    let (mut runtime, mut other) = (
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
    );
    let mut at = start & !(4096 - 1);
    while at < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            break;
        }
        let next = (info.BaseAddress as usize + info.RegionSize)
            .max(at + 1)
            .min(end);
        let (p, q) = (at / PAGE, next.div_ceil(PAGE));
        let ours = write_watched_range(at, next - at)
            || in_place && guards_in_place(p, q - p)
            || views
                && info.Type != MEM_IMAGE
                && !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        (if ours { &mut runtime } else { &mut other }).extend(p..q);
        at = next;
    }
    runtime.difference(&other).copied().collect()
}

impl Drop for Tracked {
    /// Pages no tracker holds any more get write access back, so that the
    /// guard set never names memory freed and allocated again; unless another
    /// mapping of the page is held: the guard here is that tracker's too (it
    /// was set when that tracker took its page), and with it opened a write
    /// here went unseen there.
    fn drop(&mut self) {
        let mut g = guards();
        let mut free = Vec::new();
        for page in self.start / PAGE..self.end.div_ceil(PAGE) {
            if let Some(holders) = g.holders.get_mut(&page) {
                holders.retain(|c| !Arc::ptr_eq(c, &self.changed));
                if holders.is_empty() {
                    g.holders.remove(&page);
                    free.push(page);
                }
            }
        }
        let mut to_open = Vec::new();
        let mut wait_guarding = Vec::new();
        let mut wait_opening = Vec::new();
        for page in free {
            let watched_elsewhere = g
                .alias_of
                .get(&page)
                .is_some_and(|o| o.iter().any(|p| g.holders.contains_key(p)));
            if !watched_elsewhere {
                g.hot.remove(&page);
                g.opened_in.remove(&page);
                g.stored_in.remove(&page);
                if g.protected.remove(&page) {
                    to_open.push(page);
                }
                unready(&g, [page]);
                if let Some(op) = g.guarding.get_mut(&page) {
                    op.reopen = true;
                    op.skip_commit = true;
                    wait_guarding.push(page);
                } else if is_opening(&g, page) {
                    wait_opening.push(page);
                }
            }
        }
        open_sorted_pages(&mut g, &to_open);
        while wait_guarding.iter().any(|p| g.guarding.contains_key(p)) {
            g.wait(&GUARDING_CV);
        }
        while wait_guarding
            .iter()
            .chain(&wait_opening)
            .any(|&p| is_opening(&g, p))
        {
            g.wait(&OPENING_CV);
        }
    }
}

/// Coalesces sorted `pages` (already removed from `g.protected`/`g.guarding`)
/// into contiguous runs and calls `VirtualProtect(..., PAGE_READWRITE)`
/// outside [`GUARDS`], holding [`Guards::opening`] across the syscalls so
/// concurrent takes and faults serialize cleanly on only those pages.
fn open_sorted_pages(g: &mut Held, pages: &[usize]) {
    if pages.is_empty() {
        return;
    }
    // An opened page is no longer guarded and quiet, whichever path opens
    // it (TARPON_GUARD_FAST), before its protection changes.
    unready(g, pages.iter().copied());
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + 1 {
            j += 1;
        }
        runs.push((pages[i], pages[j - 1] + 1));
        i = j;
    }
    g.opening.extend(runs.iter().copied());
    let opened = g.unlock_for(|| {
        use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
        debug_assert!(
            !HOLDING.with(std::cell::Cell::get),
            "VirtualProtect(PAGE_READWRITE) must not run while holding GUARDS"
        );
        let mut count = 0u64;
        for &(first, last) in &runs {
            let mut old = 0;
            if last - first == 1 {
                // SAFETY: a block we made read-only (fails harmlessly if gone).
                unsafe {
                    VirtualProtect((first * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old)
                };
                count += 1;
                continue;
            }
            // SAFETY: blocks we made read-only.
            if unsafe {
                VirtualProtect(
                    (first * PAGE) as *const _,
                    (last - first) * PAGE,
                    PAGE_READWRITE,
                    &mut old,
                )
            } != 0
            {
                count += (last - first) as u64;
            } else {
                for page in first..last {
                    // SAFETY: as above.
                    unsafe {
                        VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old)
                    };
                    count += 1;
                }
            }
        }
        count
    });
    for run in &runs {
        if let Some(pos) = g.opening.iter().position(|r| r == run) {
            g.opening.swap_remove(pos);
        }
    }
    OPENING_CV.notify_all();
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::OpenPages, opened);
    #[cfg(not(feature = "diagnostics"))]
    let _ = opened;
}

impl Tracked {
    /// Takes the changed pages of `[from, to)`: guards them (writes from
    /// now on mark them again) and returns the byte ranges to copy, cut to
    /// `[from, to)`, in order. A page whose part in the tracked memory lies
    /// only partly in `[from, to)` is copied in part and stays changed.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (copy, zero) = self.take_split(from, to);
        let mut runs: Vec<(usize, usize)> = copy.into_iter().chain(zero).collect();
        runs.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        for (a, b) in runs {
            match merged.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => merged.push((a, b)),
            }
        }
        merged
    }

    /// Requeues the tracked pages returned by `take` when their copy could
    /// not be staged. Writes since the take stay in the set too.
    pub(crate) fn retry(&self, taken: &[(usize, usize)]) {
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        for &(from, to) in taken {
            changed.extend(from / PAGE..to.div_ceil(PAGE));
        }
        set_dirty(self.changed.2, !changed.is_empty());
    }

    /// Drains any retaken or remapped pages overlapping `[from, to)` so a host
    /// buffer copy discards cached baseline piece hashes before refreshing.
    pub(crate) fn take_retaken(&self, from: usize, to: usize) -> Runs {
        if !self.changed.4.load(Ordering::Acquire) {
            return Vec::new();
        }
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let mut retaken = self.changed.5.lock().unwrap_or_else(|e| e.into_inner());
        let pages: Vec<usize> = retaken
            .range(from / PAGE..to.div_ceil(PAGE))
            .copied()
            .collect();
        for &p in &pages {
            retaken.remove(&p);
        }
        if retaken.is_empty() {
            self.changed.4.store(false, Ordering::Release);
        }
        drop(retaken);
        let mut runs: Runs = Vec::new();
        for p in pages {
            let (a, b) = ((p * PAGE).max(from), ((p + 1) * PAGE).min(to));
            match runs.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => runs.push((a, b)),
            }
        }
        runs
    }

    /// [`Tracked::take_split`] of several ranges at once: one split pair per
    /// range, in order, with the process's guard lock taken once for all of
    /// them instead of once a range (a copy of many ranges took it as many
    /// times). A page two ranges share is taken by the first of them, as the
    /// first of as many calls would have taken it, leaving the others to see
    /// it changed no more.
    pub(crate) fn take_split_many(&self, ranges: &[(usize, usize)]) -> Vec<(Runs, Runs)> {
        if let &[(from, to)] = ranges {
            return vec![self.take_split(from, to)];
        }
        let pages_t = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Pages);
        let clipped: Vec<(usize, usize)> = ranges
            .iter()
            .map(|&(from, to)| (from.max(self.start), to.min(self.end)))
            .collect();
        let pages: Vec<Vec<usize>> = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            drop(waited);
            clipped
                .iter()
                .map(|&(from, to)| {
                    if from >= to {
                        return Vec::new();
                    }
                    changed
                        .range(from / PAGE..to.div_ceil(PAGE))
                        .copied()
                        .collect()
                })
                .collect()
        };
        if pages.iter().all(Vec::is_empty) {
            return vec![(Vec::new(), Vec::new()); ranges.len()];
        }
        // Any range that covers a whole page already includes that page in
        // its snapshot. Partial occurrences in other ranges add no aliases.
        let whole: Vec<usize> = clipped
            .iter()
            .zip(&pages)
            .flat_map(|(&(from, to), pages)| {
                pages.iter().copied().filter(move |&p| {
                    (p * PAGE).max(self.start) >= from && ((p + 1) * PAGE).min(self.end) <= to
                })
            })
            .collect();
        drop(pages_t);
        let mut unmapped = Vec::new();
        let mut out: Vec<(Runs, Runs)> = Vec::with_capacity(ranges.len());
        // Pages already guarded, committed without the guard lock (TARPON_GUARD_FAST).
        let (mut committed, whole) = if crate::guard_fast::on() {
            self.commit_ready(&whole)
        } else {
            (Vec::new(), whole)
        };
        if whole.is_empty() {
            let _runs = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Runs);
            for (i, &(from, to)) in clipped.iter().enumerate() {
                out.push(split_runs(&pages[i], from, to, &unmapped));
            }
            return out;
        }
        // Every address showing the same pages is guarded too. A write in
        // between marks them changed again; the copy, made after, has it.
        #[cfg(feature = "diagnostics")]
        let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
        let mut g = {
            let _t = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::GuardWait);
            guards()
        };
        #[cfg(feature = "diagnostics")]
        drop(waited);
        // A sorted list, not a set: one allocation instead of a node a page
        // (VIne 665f4ead5c).
        committed.reserve(whole.len());
        protect_with_aliases(
            &mut g,
            &whole,
            &[],
            true,
            Some(&mut unmapped),
            crate::refresh_cost::ProtectSite::TakeMany,
            |pages| {
                let _t = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Commit);
                let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for &page in pages {
                    changed.remove(&page);
                    committed.push(page);
                }
                set_dirty(self.changed.2, !changed.is_empty());
                drop(changed);
                self.changed.taken_many(pages);
            },
        );
        {
            let _t = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Unlock);
            drop(g);
        }
        let _runs = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Runs);
        unmapped.sort_unstable();
        unmapped.dedup();
        committed.sort_unstable();
        committed.dedup();
        // Pages a range took whole, which later ranges leave out: nothing
        // is allocated until a range takes one, and the last range takes
        // none for nobody after it (VIne 665f4ead5c).
        let mut taken: HashSet<usize> = HashSet::new();
        let last = clipped.len().saturating_sub(1);
        for (i, &(from, to)) in clipped.iter().enumerate() {
            let left: Vec<usize>;
            let range_pages: &[usize] = if taken.is_empty() {
                &pages[i]
            } else {
                left = pages[i]
                    .iter()
                    .copied()
                    .filter(|p| !taken.contains(p))
                    .collect();
                &left
            };
            // Partial pages are copied but stay dirty for a later request.
            if i < last && !committed.is_empty() {
                for &p in range_pages {
                    if (p * PAGE).max(self.start) >= from
                        && ((p + 1) * PAGE).min(self.end) <= to
                        && committed.binary_search(&p).is_ok()
                    {
                        taken.insert(p);
                    }
                }
            }
            out.push(split_runs(range_pages, from, to, &unmapped));
        }
        out
    }

    /// `TARPON_HITCH_FIX`: the changed pages of `[from, to)` that
    /// [`Tracked::take_split`] would guard (whole pages of the range, as it
    /// picks them), appended to `out`. Takes only this tracker's changed lock;
    /// nothing changes.
    pub(crate) fn whole_changed(&self, from: usize, to: usize, out: &mut Vec<usize>) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to || self.clean() {
            return;
        }
        let pages: Vec<usize> = {
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            changed
                .range(from / PAGE..to.div_ceil(PAGE))
                .copied()
                .collect()
        };
        let (first_whole, end_whole) = whole_bounds(from, to, self.start, self.end);
        out.extend(
            pages
                .into_iter()
                .filter(|&p| p >= first_whole && p < end_whole),
        );
    }

    /// [`Tracked::take`], the runs on pages with nothing mapped apart: they
    /// read as zeros, with no copy to try (each such page cost a dozen
    /// failing kernel reads, 7-30 ms a frame in run perf4).
    pub(crate) fn take_split(&self, from: usize, to: usize) -> (Runs, Runs) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to || self.clean() {
            return (Vec::new(), Vec::new());
        }
        crate::refresh_split::count_in_refresh(crate::refresh_split::Count::Single, 1);
        let pages_t = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Pages);
        let pages: Vec<usize> = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            drop(waited);
            changed
                .range(from / PAGE..to.div_ceil(PAGE))
                .copied()
                .collect()
        };
        // The sorted dirty pages can only be partial at either edge.
        let (first_whole, end_whole) = whole_bounds(from, to, self.start, self.end);
        let first = pages.partition_point(|&p| p < first_whole);
        let end = first + pages[first..].partition_point(|&p| p < end_whole);
        let whole = &pages[first..end];
        drop(pages_t);
        let mut unmapped = Vec::new();
        // Pages already guarded, committed without the guard lock (TARPON_GUARD_FAST).
        let rest;
        let whole = if crate::guard_fast::on() {
            rest = self.commit_ready(whole).1;
            &rest[..]
        } else {
            whole
        };
        if !whole.is_empty() {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let mut g = {
                let _t =
                    crate::refresh_split::time_in_refresh(crate::refresh_split::Part::GuardWait);
                guards()
            };
            #[cfg(feature = "diagnostics")]
            drop(waited);
            // This is the only call under this guard. The protection
            // routine already checks its current aliases before unlocking.
            protect_with_aliases(
                &mut g,
                whole,
                &[],
                true,
                Some(&mut unmapped),
                crate::refresh_cost::ProtectSite::Take,
                |taken| {
                    let _t =
                        crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Commit);
                    let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                    for &page in taken {
                        changed.remove(&page);
                    }
                    set_dirty(self.changed.2, !changed.is_empty());
                    drop(changed);
                    self.changed.taken_many(taken);
                },
            );
            let _t = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Unlock);
            drop(g);
        }
        let _runs = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Runs);
        unmapped.sort_unstable();
        split_runs(&pages, from, to, &unmapped)
    }

    /// `TARPON_GUARD_FAST`: commits whole pages `whole` without the guard
    /// lock if every one reads `READY`: under this tracker's changed lock and
    /// then its saved bytes' (the nesting `taken_many` keeps), each page whose
    /// word is still the word read first is cleared from both. Returns the
    /// pages so committed and those left to the locked way (all of them when
    /// one was not `READY`; else those whose word moved meanwhile).
    ///
    /// The fault handler clears a page's word under the guard lock before it
    /// marks the page changed in each tracker, under that tracker's changed
    /// lock: a page this clears either kept its word through the clearing
    /// (and a later fault marks it again after), or is left changed.
    fn commit_ready(&self, whole: &[usize]) -> (Vec<usize>, Vec<usize>) {
        use crate::guard_fast::{Count, READY, count, word};
        if whole.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let words: Vec<u32> = whole.iter().map(|&p| word(p)).collect();
        if words.iter().any(|w| w & READY == 0) {
            count(Count::Locked, 1);
            return (Vec::new(), whole.to_vec());
        }
        let (mut committed, mut left) = (Vec::with_capacity(whole.len()), Vec::new());
        {
            let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            for (&page, &w0) in whole.iter().zip(&words) {
                if word(page) == w0 {
                    changed.remove(&page);
                    saved.bytes.remove(&page);
                    committed.push((page, w0));
                } else {
                    left.push(page);
                }
            }
            set_dirty(self.changed.2, !changed.is_empty());
        }
        count(Count::Fast, 1);
        count(Count::FastPages, committed.len() as u64);
        count(Count::Raced, left.len() as u64);
        if crate::guard_fast::shadow_on() {
            // Each page committed whose word did not move since must be one
            // the locked pass finds guarded already.
            let g = guards();
            for &(page, w0) in &committed {
                if word(page) == w0 {
                    count(Count::Shadowed, 1);
                    if !ready_now(&g, page) {
                        count(Count::Disagreed, 1);
                    }
                }
            }
        }
        let committed: Vec<usize> = committed.into_iter().map(|(p, _)| p).collect();
        if crate::guard_fast::check_on() {
            FAST_COMMITTED.with_borrow_mut(|f| f.extend(committed.iter().copied()));
        }
        (committed, left)
    }

    /// `f(page)` for each of `pages` that is guarded, clean in this tracker,
    /// tracked, and not being guarded, opened or written by the kernel: all
    /// under the guard lock, so no title write lands while `f` reads it
    /// (`TARPON_GUARD_FAST_CHECK`).
    pub(crate) fn for_guarded_clean(&self, pages: &[usize], mut f: impl FnMut(usize)) {
        if pages.is_empty() {
            return;
        }
        let g = guards();
        let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        for &p in pages {
            if g.protected.contains(&p)
                && !g.guarding.contains_key(&p)
                && !is_opening(&g, p)
                && !is_busy(&g, p)
                && !changed.contains(&p)
                && !self.is_untracked(p)
            {
                f(p);
            }
        }
    }

    /// What shaders wrote went into title memory `runs` (`(at, len)`)
    /// through a second view of the pages (`TARPON_COPY_BACK_ALIAS`,
    /// [`crate::alias_write`]), whose guards were not touched: every other
    /// tracker holding the pages is marked changed, and the pages showing
    /// the same memory elsewhere in all of them, with every guard left on.
    /// This tracker's own bits for `runs` stay as they are: the copy it
    /// belongs to was made equal to the pages by this very write, and a
    /// title write (which faults into the guards) sets them as ever.
    ///
    /// Called twice around the write: `before` first (the trackers armed for
    /// a page keep its bytes before the write lands), then after it (a take
    /// that read the pages meanwhile does not keep them as clean).
    pub(crate) fn written_aside(&self, runs: &[(usize, usize)], before: bool) {
        self.written_aside_with(runs, before, mark_by_bytes());
    }

    /// [`Tracked::written_aside`] with `TARPON_MARK_BY_BYTES` as `exact`
    /// says (read per call: a flip between the two calls around a write only
    /// makes the second call mark what the first left out).
    pub(crate) fn written_aside_with(&self, runs: &[(usize, usize)], before: bool, exact: bool) {
        if runs.is_empty() {
            return;
        }
        let mut g = guards();
        let heaps = !before
            && crate::prep_overlap::skip_on()
            && runs.iter().any(|&(at, len)| {
                len != 0 && meets_heaps(&g, at / PAGE, at.saturating_add(len).div_ceil(PAGE))
            });
        let mut others: Vec<usize> = Vec::new();
        for &(at, len) in runs {
            if len == 0 {
                continue;
            }
            let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
            if g.holders.range(first..last).next().is_none()
                && (g.alias_of.is_empty() || g.alias_of.range(first..last).next().is_none())
            {
                continue;
            }
            if !before && !g.guarding.is_empty() {
                // A take guarding these pages meanwhile may have read them
                // before the write: it must not clear what is marked now.
                for (_, op) in g.guarding.range_mut(first..last) {
                    op.skip_commit = true;
                }
            }
            if !g.alias_of.is_empty() {
                others.extend(
                    g.alias_of
                        .range(first..last)
                        .flat_map(|(_, o)| o.iter().copied()),
                );
                if !before && !others.is_empty() {
                    cancel_guarding_aliases(&mut g, &others);
                }
            }
            let bytes = Bytes {
                run: Some((at, at.saturating_add(len))),
                exact,
                whole: &[],
            };
            mark_changed_except(&mut g, first, last, before, &self.changed, bytes);
            for &page in &others {
                mark_changed(&mut g, page, page + 1, before);
            }
            others.clear();
        }
        if heaps {
            crate::prep_overlap::host_wrote_heaps(false);
        }
    }

    /// `TARPON_STAGING_DIRTY_WHY`: what marked this tracker since it was
    /// last clean, as [`Why`] (the bits are cleared by the read).
    pub(crate) fn why_take(&self) -> Why {
        let bits = self.changed.8.swap(0, Ordering::Relaxed);
        if bits & WHY_HIT != 0 {
            Why::Hit
        } else if bits & WHY_OTHER != 0 {
            Why::Other
        } else if bits & WHY_PAGE != 0 {
            Why::PageOnly
        } else {
            Why::Unknown
        }
    }

    /// Whether page `page` (a page number) changed since it was taken.
    pub(crate) fn changed(&self, page: usize) -> bool {
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&page)
    }

    /// The caller made pages (page numbers) of its copy equal to title
    /// memory itself (what shaders wrote went back): taken and guarded.
    /// Untracked pages (never guarded) are skipped.
    pub(crate) fn taken(&self, pages: &[usize]) {
        let tracked_pages: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|&p| !self.is_untracked(p))
            .collect();
        if tracked_pages.is_empty() {
            return;
        }
        let mut g = guards();
        let others = aliases(&g, &tracked_pages);
        protect_with_aliases(
            &mut g,
            &tracked_pages,
            &others,
            true,
            None,
            crate::refresh_cost::ProtectSite::Taken,
            |taken| {
                {
                    let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                    for &page in taken {
                        changed.remove(&page);
                    }
                    set_dirty(self.changed.2, !changed.is_empty());
                }
                self.changed.taken_many(taken);
            },
        );
    }

    /// Whether any byte of page `page` (a page number) lies in the tracker's
    /// untracked parts (never guarded, copied whole at each use).
    pub(crate) fn is_untracked(&self, page: usize) -> bool {
        let (a, b) = (
            page.saturating_mul(PAGE),
            page.saturating_add(1).saturating_mul(PAGE),
        );
        self.untracked.iter().any(|&(u, v)| u < b && a < v)
    }

    /// Whether no page changed since it was taken: then [`Tracked::take`]
    /// finds nothing, and asking costs no lock. A write racing this answer
    /// is found by the next asking, as one racing a take.
    pub(crate) fn clean(&self) -> bool {
        clean_bit(self.changed.2)
    }

    /// The tracker's bit for [`clean_bit`], for callers that ask about
    /// many trackers at once without touching each (none: never clean).
    pub(crate) fn bit(&self) -> Option<u32> {
        self.changed.2
    }

    /// The parts of `[from, to)` that are not tracked (see
    /// [`Tracked::untracked`] field): to be copied whole at each use.
    pub(crate) fn untracked(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.untracked
            .iter()
            .map(|&(a, b)| (a.max(from), b.min(to)))
            .filter(|&(a, b)| a < b)
            .collect()
    }

    /// Shaders may write the copy's bytes `[from, to)` until [`Tracked::disarm`]:
    /// pages there written next after they were taken have their bytes kept
    /// first ([`Tracked::saved`]).
    #[cfg(test)]
    pub(crate) fn arm(&self, from: usize, to: usize) {
        self.arm_for(from, to, crate::pipeland::owners::ALL);
    }

    /// [`Tracked::arm`] for `owner` (`crate::pipeland::owners`): until a
    /// disarm of it or a later owner.
    pub(crate) fn arm_for(&self, from: usize, to: usize, owner: u64) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from < to {
            self.changed
                .1
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .arming
                .arm(owner, from / PAGE, to.div_ceil(PAGE));
        }
    }

    /// Page `page` (a page number) needs no saving any more: its copy-back
    /// is under way.
    #[cfg(test)]
    pub(crate) fn unarm(&self, page: usize) {
        self.unarm_for(page, crate::pipeland::owners::ALL);
    }

    /// [`Tracked::unarm`] for the owners up to `upto`, whose copy-back it
    /// is: an owner after them that armed the page keeps it armed.
    pub(crate) fn unarm_for(&self, page: usize, upto: u64) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        saved.arming.unarm(page, upto);
    }

    /// No shader writes the copy any more: nothing is armed or kept.
    #[cfg(test)]
    pub(crate) fn disarm(&self) {
        self.disarm_upto(crate::pipeland::owners::ALL);
    }

    /// [`Tracked::disarm`] for the owners up to `upto` (landed): what later
    /// owners armed stays armed, and the bytes kept of the pages they arm
    /// stay kept (a page's bytes from before the title's first write since
    /// it was taken, whoever armed it). With one owner ([`ALL`]) nothing is
    /// left, as before.
    ///
    /// [`ALL`]: crate::pipeland::owners::ALL
    pub(crate) fn disarm_upto(&self, upto: u64) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        saved.arming.disarm(upto);
        if saved.arming.is_empty() {
            saved.bytes.clear();
        } else {
            let Saved { arming, bytes } = &mut *saved;
            bytes.retain(|&page, _| arming.armed(page));
        }
    }

    /// The bytes page `page` (a page number) held when it was first written
    /// since it was taken, if it was armed then (and so changed), with what
    /// the copy took of it since: the copy's bytes before the submission.
    pub(crate) fn saved(&self, page: usize) -> Option<Box<[u8]>> {
        self.changed
            .1
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bytes
            .remove(&page)
    }

    /// The copy took `bytes` at title address `from`: any saved bytes of pages
    /// it covers take them too, so marked copy-back neither takes a partial
    /// refresh for the GPU's nor drops a shader write back to the pre-fault byte.
    pub(crate) fn refreshed(&self, from: usize, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.bytes.is_empty() {
            return;
        }
        let to = from + bytes.len();
        for page in from / PAGE..to.div_ceil(PAGE) {
            if let Some(before) = saved.bytes.get_mut(&page) {
                let (a, b) = (from.max(page * PAGE), to.min((page + 1) * PAGE));
                before[a - page * PAGE..b - page * PAGE]
                    .copy_from_slice(&bytes[a - from..b - from]);
            }
        }
    }
}

/// Makes `pages` read-only where not already (in runs, with [`GUARDS`]
/// released across syscalls), and returns those now guarded or with nothing
/// mapped (taken either way); a page that is mapped but cannot be guarded or
/// was concurrently opened/cancelled is left out (it stays changed).
fn protect(g: &mut Held, pages: &[usize]) -> Vec<usize> {
    protect_with_aliases(
        g,
        pages,
        &[],
        false,
        None,
        crate::refresh_cost::ProtectSite::Remap,
        |_| {},
    )
}

/// Guards `primary` (and, when `check_aliases` is true, every alias mapping of
/// each primary page) in a single unlocked `VirtualProtect` / `VirtualQuery` /
/// `GetWriteWatch` pass, committing tracker dirty-set clears atomically under
/// [`GUARDS`] via `on_commit` before releasing [`GUARDS`] to reopen any
/// concurrently cancelled pages.
fn protect_with_aliases(
    g: &mut Held,
    primary: &[usize],
    alias_pairs: &[(usize, usize)],
    check_aliases: bool,
    mut unmapped_pages: Option<&mut Vec<usize>>,
    site: crate::refresh_cost::ProtectSite,
    mut on_commit: impl FnMut(&[usize]),
) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
    };
    if primary.is_empty() {
        return Vec::new();
    }
    // The parts below count inside a refresh only (TARPON_REFRESH_SPLIT).
    use crate::refresh_split::{Count, Part, count_in_refresh, time_in_refresh};
    let partition_t = time_in_refresh(Part::Partition);
    #[cfg(test)]
    tests::PASSES.with(|n| n.set(n.get() + 1));

    let mut prim: Vec<usize> = primary.to_vec();
    prim.sort_unstable();
    prim.dedup();

    // Partition into pages already fully guarded (which we commit immediately
    // under `GUARDS` before unlocking, so a concurrent fault while unlocked is
    // never lost) and pages that need at least one unlocked `VirtualProtect`.
    let mut already_ready = Vec::new();
    let mut pending_prim = Vec::new();
    let mut candidates = Vec::new();

    for &p in &prim {
        if is_busy(g, p) || is_opening(g, p) || g.guarding.contains_key(&p) {
            continue;
        }
        // Hot, or shown hot elsewhere: left open and changed
        // ([`hot_heap_pages`]).
        if hot_blocked(g, p) {
            continue;
        }
        let mut alias_blocked = false;
        let mut all_aliases_protected = true;
        if check_aliases && let Some(links) = g.alias_of.get(&p) {
            for &a in links {
                if is_busy(g, a) || is_opening(g, a) || g.guarding.contains_key(&a) {
                    alias_blocked = true;
                    break;
                }
                if !g.protected.contains(&a) {
                    all_aliases_protected = false;
                }
            }
        }
        if alias_blocked {
            continue;
        }
        if g.protected.contains(&p) && all_aliases_protected {
            already_ready.push(p);
            continue;
        }
        pending_prim.push(p);
        if !g.protected.contains(&p) {
            candidates.push(p);
        }
        if check_aliases && let Some(links) = g.alias_of.get(&p) {
            for &a in links {
                if !g.protected.contains(&a) {
                    candidates.push(a);
                }
            }
        }
    }
    if check_aliases {
        for &(p, a) in alias_pairs {
            if pending_prim.binary_search(&p).is_ok()
                && !g.protected.contains(&a)
                && !is_busy(g, a)
                && !is_opening(g, a)
                && !g.guarding.contains_key(&a)
            {
                candidates.push(a);
            }
        }
    }

    drop(partition_t);
    if crate::guard_fast::on() {
        // Found guarded already; with aliases unchecked (`protect`) a page
        // may still show memory an unguarded alias writes: asked again.
        for &p in &already_ready {
            if ready_now(g, p) {
                crate::guard_fast::ready(p);
            }
        }
    }
    causes::protect_asked(already_ready.len(), candidates.len());
    if !already_ready.is_empty() {
        on_commit(&already_ready);
    }
    count_in_refresh(Count::AlreadyGuarded, already_ready.len() as u64);
    let mut all_taken = already_ready;

    let partition_t = time_in_refresh(Part::Partition);
    candidates.sort_unstable();
    candidates.dedup();
    count_in_refresh(Count::Candidates, candidates.len() as u64);
    if candidates.is_empty() {
        return all_taken;
    }

    unready(g, candidates.iter().copied());
    let op_id = g.next_guard_op;
    g.next_guard_op = g.next_guard_op.wrapping_add(1).max(1);
    for &page in &candidates {
        g.guarding.insert(
            page,
            GuardOp {
                op_id,
                reopen: false,
                skip_commit: false,
            },
        );
    }

    // Only the runtime's GPU memory is guarded. A tracked range can start in
    // free or reserved memory and run on into the host's own pages (#50).
    // Filter and `VirtualProtect` run completely outside `GUARDS`, preserving
    // contiguous `GetWriteWatch` batching (#510) and uncommitted-region skips
    // (#523).
    drop(partition_t);
    let (succeeded, unmapped_found, soft_found) = g.unlock_for(|| {
        // `TARPON_HITCH_FIX=3`: held per `VirtualProtect` (the filter
        // asks Wine only about pages that are no view of the runtime's).
        let (filter_free, per_call) = (
            protect_filter_free(),
            protect_lock_per_call() || crate::hitch::local_filter(),
        );
        let lock_syscall = || {
            let _t = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::ProtectLock);
            crate::refresh_cost::lock_protect(&PROTECT_SYSCALL, site)
        };
        // Default: the lock covers filter and protect loop. FILTER_FREE: the
        // loop only. PER_CALL: one `VirtualProtect` at a time.
        let _syscall_all = (!filter_free && !per_call).then(lock_syscall);
        #[cfg(feature = "diagnostics")]
        let _timed = Timed(std::time::Instant::now(), crate::copystat::C::ProtectUs);
        debug_assert!(
            !HOLDING.with(std::cell::Cell::get),
            "VirtualProtect(PAGE_READONLY) must not run while holding GUARDS"
        );
        let set = |from: usize, to: usize| {
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::ProtectCalls, 1);
                crate::copystat::add(crate::copystat::C::ProtectPages, (to - from) as u64);
            }
            #[cfg(test)]
            tests::PROTECTS.with(|n| n.set(n.get() + 1));
            let mut old = 0;
            crate::refresh_split::count_in_refresh(crate::refresh_split::Count::ProtectCalls, 1);
            crate::refresh_split::count_in_refresh(
                crate::refresh_split::Count::ProtectPages,
                (to - from) as u64,
            );
            let _call_lock = per_call.then(lock_syscall);
            let _t = crate::refresh_split::time_in_refresh(crate::refresh_split::Part::Protect);
            // SAFETY: title memory; only its protection changes.
            let ok = crate::protect_probe::timed(from, || unsafe {
                VirtualProtect(
                    (from * PAGE) as *const _,
                    (to - from) * PAGE,
                    PAGE_READONLY,
                    &mut old,
                ) != 0
            });
            causes::protected(ok.then_some(to - from));
            crate::hitch::add(crate::hitch::C::ProtectCalls, 1);
            if !ok {
                crate::hitch::add(crate::hitch::C::ProtectFailed, 1);
            }
            ok
        };
        let unmapped_region = |page: usize| -> Option<usize> {
            let _probe = crate::protect_probe::vm_call();
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let n =
                unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
            if n == 0 {
                return Some(page + 1);
            }
            if info.State != MEM_COMMIT {
                let end = ((info.BaseAddress as usize).saturating_add(info.RegionSize) / PAGE)
                    .max(page + 1);
                return Some(end);
            }
            None
        };

        let filter_t = time_in_refresh(Part::Filter);
        let empty = BTreeSet::new();
        // Title memory read in place that textures' trackers hold
        // (`TARPON_DIRECT_TEXTURES_TRACKED`) is guarded as a watched
        // pool's: plain committed memory to `query_runtime_region`, which
        // refusing it left those trackers never clean.
        let ask = |pages: &[usize]| {
            filter_runtime_pages(pages, &empty, runtime_run_now, |page| {
                crate::refresh_cost::protect_filter_call(true);
                crate::hitch::add(crate::hitch::C::FilterCalls, 1);
                query_runtime_region(page)
            })
        };
        // `TARPON_HITCH_FIX=3`: soft pages and the pages of views the
        // runtime mapped are answered without Wine (`crate::views`), the
        // rest asked as before.
        let (filtered, ends) = if crate::hitch::local_filter() {
            let (known, unknown) = crate::views::split_known(&candidates, |page| {
                crate::soft::any(page * PAGE, (page + 1) * PAGE)
            });
            let asked = if unknown.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                ask(&unknown)
            };
            crate::views::merge(known, asked)
        } else {
            ask(&candidates)
        };
        drop(filter_t);
        let _syscall_loop = (filter_free && !per_call).then(lock_syscall);

        let _loop_t = time_in_refresh(Part::ProtectLoop);
        let mut ok = BTreeSet::new();
        let mut unmapped_out = Vec::new();
        let mut run_taken = Vec::with_capacity(filtered.len());
        // A page the runtime's table shows (`crate::soft`,
        // TARPON_SOFT_PAGES) has no view at its address: nothing there
        // to protect, and not unmapped either (it holds bytes, read
        // through the table). Taken as it is; the table's changes, a fault
        // that maps it and the writes the runtime tells of mark it changed.
        let mut soft_out = Vec::new();
        let (filtered, ends): (Vec<usize>, Vec<usize>) = if crate::soft::soft_any() {
            filtered
                .into_iter()
                .zip(ends)
                .filter(|&(page, _)| {
                    let soft = crate::soft::any(page * PAGE, (page + 1) * PAGE);
                    if soft {
                        soft_out.push(page);
                    }
                    !soft
                })
                .unzip()
        } else {
            (filtered, ends)
        };
        let mut i = 0;
        while i < filtered.len() {
            let first = i;
            while i + 1 < filtered.len()
                && filtered[i + 1] == filtered[i] + 1
                && filtered[i + 1] < ends[first]
            {
                i += 1;
            }
            let run = &filtered[first..=i];
            i += 1;
            protect_run_pages(
                run,
                &mut ok,
                &mut run_taken,
                &mut unmapped_out,
                set,
                unmapped_region,
            );
        }
        (ok, unmapped_out, soft_out)
    });

    let reconcile_t = time_in_refresh(Part::Reconcile);
    // Reconcile under `GUARDS`: any candidate marked `reopen` (or now
    // busy/opening) was concurrently faulted, written, remapped, or dropped
    // while unlocked and must be reopened to `PAGE_READWRITE` before waking
    // `GUARDING_CV`. Any candidate marked `skip_commit` stays dirty.
    let mut reopen_set = BTreeSet::new();
    let mut skip_commit_set = BTreeSet::new();
    for &page in &candidates {
        if let Some(&op) = g.guarding.get(&page)
            && op.op_id == op_id
        {
            g.guarding.remove(&page);
            if op.reopen || is_busy(g, page) || is_opening(g, page) {
                reopen_set.insert(page);
                skip_commit_set.insert(page);
            } else if op.skip_commit {
                skip_commit_set.insert(page);
            }
        } else {
            reopen_set.insert(page);
            skip_commit_set.insert(page);
        }
    }

    let mut reopen_cancelled = Vec::new();
    for &page in &succeeded {
        if reopen_set.contains(&page) {
            reopen_cancelled.push(page);
        } else {
            g.protected.insert(page);
        }
    }
    let unmapped_ok: BTreeSet<usize> = unmapped_found
        .into_iter()
        .filter(|p| !skip_commit_set.contains(p))
        .collect();

    let soft_ok: BTreeSet<usize> = soft_found
        .into_iter()
        .filter(|p| !skip_commit_set.contains(p))
        .collect();

    let mut newly_taken = Vec::with_capacity(pending_prim.len());
    for &p in &pending_prim {
        if skip_commit_set.contains(&p)
            || is_busy(g, p)
            || is_opening(g, p)
            || g.guarding.contains_key(&p)
        {
            continue;
        }
        let p_unmapped = unmapped_ok.contains(&p);
        if !g.protected.contains(&p) && !p_unmapped && !soft_ok.contains(&p) {
            continue;
        }
        if check_aliases
            && let Some(links) = g.alias_of.get(&p)
            && links.iter().any(|a| {
                skip_commit_set.contains(a)
                    || is_busy(g, *a)
                    || is_opening(g, *a)
                    || g.guarding.contains_key(a)
                    || (!g.protected.contains(a)
                        && !unmapped_ok.contains(a)
                        && !soft_ok.contains(a))
            })
        {
            continue;
        }
        newly_taken.push(p);
        if p_unmapped {
            note_unmapped_taken(g, p);
        }
        if p_unmapped && let Some(out) = unmapped_pages.as_deref_mut() {
            out.push(p);
        }
    }

    drop(reconcile_t);
    // Commit tracker state atomically under `GUARDS` before `open_sorted_pages`
    // unlocks `GUARDS` to reopen cancelled pages: otherwise a newly guarded
    // page in `newly_taken` could fault and reopen while unlocked, only for
    // the caller to clear its dirty flag afterwards.
    if !newly_taken.is_empty() {
        if crate::guard_fast::on() {
            for &p in &newly_taken {
                if ready_now(g, p) {
                    crate::guard_fast::ready(p);
                }
            }
        }
        on_commit(&newly_taken);
        all_taken.extend(newly_taken);
    }

    if !reopen_cancelled.is_empty() {
        count_in_refresh(Count::Reopened, reopen_cancelled.len() as u64);
        let _t = time_in_refresh(Part::Reopen);
        unready(g, reopen_cancelled.iter().copied());
        open_sorted_pages(g, &reopen_cancelled);
    }
    GUARDING_CV.notify_all();
    all_taken
}

/// Guards a contiguous run of unprotected pages, falling back to per-page
/// protection on failure and skipping whole uncommitted `VirtualQuery` regions
/// without probing each unmapped page individually under `Guards`.
fn protect_run_pages(
    run: &[usize],
    protected: &mut BTreeSet<usize>,
    taken: &mut Vec<usize>,
    unmapped_pages: &mut Vec<usize>,
    mut set: impl FnMut(usize, usize) -> bool,
    mut unmapped_region: impl FnMut(usize) -> Option<usize>,
) {
    if set(run[0], run[run.len() - 1] + 1) {
        protected.extend(run);
        taken.extend(run);
        return;
    }
    let mut unmapped_until = 0usize;
    for &page in run {
        if page < unmapped_until {
            taken.push(page);
            unmapped_pages.push(page);
            continue;
        }
        if set(page, page + 1) {
            protected.insert(page);
            taken.push(page);
        } else if let Some(end) = unmapped_region(page) {
            taken.push(page);
            unmapped_pages.push(page);
            unmapped_until = end;
        }
    }
}

/// Asks `VirtualQuery` for the region containing `page` and whether it is
/// runtime memory (anything other than plain committed private memory, since
/// write-watched pools are already handled by `write_watched_range`).
fn query_runtime_region(page: usize) -> Option<(usize, usize, bool)> {
    let _probe = crate::protect_probe::vm_call();
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
    if n == 0 {
        return None;
    }
    let yes = !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
    let (base, size) = (info.BaseAddress as usize, info.RegionSize);
    // In our pages, rounded inward so the region never claims a page it
    // only shares.
    let (a, b) = (
        base.div_ceil(PAGE).min(page),
        ((base + size) / PAGE).max(page + 1),
    );
    Some((a, b, yes))
}

/// Filters `pages` to those already guarded or in the runtime's GPU memory,
/// returning each kept page together with the exclusive end of its known
/// region.
///
/// Contiguous unprotected runs are probed as a whole with `watched_range`
/// (one `GetWriteWatch` call for an entire write-watched pool run instead of
/// one per page under the global `Guards` lock, #460). When a run crosses a
/// pool boundary, an exponential + binary search finds the exact prefix in
/// `O(log n)` calls without falling back to `VirtualQuery` on the pool.
fn filter_runtime_pages(
    pages: &[usize],
    protected: &BTreeSet<usize>,
    mut watched_range: impl FnMut(usize, usize) -> bool,
    mut query_region: impl FnMut(usize) -> Option<(usize, usize, bool)>,
) -> (Vec<usize>, Vec<usize>) {
    let mut out_pages = Vec::with_capacity(pages.len());
    let mut out_ends = Vec::with_capacity(pages.len());
    let mut last: Option<(usize, usize, bool)> = None;
    let mut i = 0;
    while i < pages.len() {
        if protected.contains(&pages[i]) {
            out_pages.push(pages[i]);
            out_ends.push(usize::MAX);
            i += 1;
            continue;
        }
        // Gather a maximal contiguous ascending run of unprotected pages.
        let first = i;
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + 1 && !protected.contains(&pages[j]) {
            j += 1;
        }
        let run = &pages[first..j];
        i = j;

        let mut k = 0;
        while k < run.len() {
            let p = run[k];
            let rem = run.len() - k;
            if let Some((a, b, yes)) = last
                && (a..b).contains(&p)
            {
                let take = (b - p).min(rem);
                if yes {
                    out_pages.extend_from_slice(&run[k..k + take]);
                    out_ends.extend(std::iter::repeat_n(b, take));
                }
                k += take;
                continue;
            }
            // Fast path: the entire remaining run lies in one write-watched pool.
            if watched_range(p, rem) {
                let end = p + rem;
                out_pages.extend_from_slice(&run[k..]);
                out_ends.extend(std::iter::repeat_n(end, rem));
                last = Some((p, end, true));
                break;
            }
            // If the run starts in a write-watched pool and crosses a boundary,
            // find the exact watched prefix in O(log rem) probes so we neither
            // call VirtualQuery on a pool nor probe page by page.
            if rem > 1 && watched_range(p, 1) {
                let mut lo = 1usize;
                let mut hi = 2usize.min(rem);
                while hi < rem && watched_range(p, hi) {
                    lo = hi;
                    hi = (hi * 2).min(rem);
                }
                while lo + 1 < hi {
                    let mid = lo + (hi - lo) / 2;
                    if watched_range(p, mid) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let end = p + lo;
                out_pages.extend_from_slice(&run[k..k + lo]);
                out_ends.extend(std::iter::repeat_n(end, lo));
                k += lo;
                continue;
            }
            if let Some((a, b, yes)) = query_region(p) {
                last = Some((a, b, yes));
                let take = b.saturating_sub(p).max(1).min(rem);
                if yes {
                    out_pages.extend_from_slice(&run[k..k + take]);
                    out_ends.extend(std::iter::repeat_n(b, take));
                }
                k += take;
            } else {
                k += 1;
            }
        }
    }
    (out_pages, out_ends)
}

/// Pages `[first, last)` changed, and so the pages showing the same memory
/// elsewhere: gives write access back where we guarded them (outside
/// [`GUARDS`]) and marks them in every tracker holding them. True if one of
/// `[first, last)` was guarded.
fn changed(g: &mut Held, first: usize, last: usize, save: bool, why: Open) -> bool {
    let to_open: Vec<usize> = g.protected.range(first..last).copied().collect();
    causes::opened(why, to_open.len());
    for &page in &to_open {
        g.protected.remove(&page);
    }
    for (_, op) in g.guarding.range_mut(first..last) {
        op.reopen = true;
        op.skip_commit = true;
    }
    let guarded = !to_open.is_empty();
    // The title's stores opened these pages: with shaders' writes leaving
    // the guards on, a page the title is writing is still opened by them.
    if matches!(why, Open::Fault) && to_open.first().is_some_and(|&p| gpu_writes_guarded_at(p)) {
        let now = FRAME.load(Ordering::Relaxed);
        for &page in &to_open {
            g.stored_in.insert(page, now);
        }
    }
    let others: Vec<usize> = g
        .alias_of
        .range(first..last)
        .flat_map(|(_, o)| o.iter().copied())
        .collect();
    unready(g, to_open.iter().copied().chain(others.iter().copied()));
    cancel_guarding_aliases(g, &others);
    #[cfg(feature = "diagnostics")]
    {
        let held = others.iter().filter(|p| g.holders.contains_key(p)).count();
        crate::copystat::add(crate::copystat::C::AliasMarks, held as u64);
    }
    // Every page's bytes are saved before any is opened: once a page is
    // open, a write by another thread lands without a fault, and a save
    // after it would keep that write as the page's old bytes.
    mark_changed(g, first, last, save);
    // The pages showing the same memory are marked, not opened: nothing
    // writes through them now, and opening them only made the next take
    // guard them again, one Wine call each (two thirds of all protection
    // changes in #50's world).
    for page in others {
        mark_changed(g, page, page + 1, save);
    }
    // A mapping is no write: only writes can make a page hot. Nor do the
    // shaders' writes going back into title memory: they land in place
    // whatever the guards (GTA run 86: pages shaders wrote every frame went
    // hot and were copied by every submission asking for them).
    if !to_open.is_empty() && !matches!(why, Open::Remap | Open::Own(Own::CopyBack)) {
        note_opened(g, &to_open);
    }
    // `TARPON_HEAPSYNC_COVER=1`: a write of ours (or a mapping) into a
    // descriptor heap's memory, marked: the next preparations need a sync
    // that takes it. The title's own stores are its lists' (`Open::Fault`).
    if !matches!(why, Open::Fault) && crate::prep_overlap::skip_on() && meets_heaps(g, first, last)
    {
        crate::prep_overlap::host_wrote_heaps(false);
    }
    open_sorted_pages(g, &to_open);
    guarded
}

/// `TARPON_MARK_BY_BYTES=1` (off by default; in-run A/B switch): a write of
/// bytes we know exactly (the copy-back's spans, [`Tracked::written_aside`],
/// [`notify_written_runs`]) marks a texture's tracker changed only where the
/// bytes written meet the bytes it tracks, not merely a page it holds (a
/// page holds the end of one texture and the start of the next). Read per
/// call, never cached. Trackers of host buffer copies and descriptor heaps,
/// pages a write opens, pages showing the same memory elsewhere and every
/// fault (a CPU write) stay page-granular.
static MARK_BY_BYTES: crate::ab::Switch = crate::ab::Switch::new("TARPON_MARK_BY_BYTES");

/// [`MARK_BY_BYTES`] now.
pub(crate) fn mark_by_bytes() -> bool {
    MARK_BY_BYTES.on()
}

/// `TARPON_STAGING_DIRTY_WHY` bits of [`Changed`]'s why field: a write
/// whose bytes meet the tracker's, one that met only a page it holds, and
/// a mark with no byte range (a fault, an alias, an opening, a retake).
const WHY_HIT: u8 = 1;
const WHY_PAGE: u8 = 2;
const WHY_OTHER: u8 = 4;

/// Why a tracker is dirty ([`Tracked::why_take`]): written bytes met its
/// own, a write met only a page it holds, some other marking (a fault, an
/// alias, an opening), or none seen (marked when it was made).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Why {
    Hit = 0,
    PageOnly = 1,
    Other = 2,
    Unknown = 3,
}

/// `TARPON_STAGING_DIRTY_WHY=1` (diagnostic, env only): trackers keep why
/// they became dirty ([`Tracked::why_take`]).
pub(crate) fn dirty_why_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_STAGING_DIRTY_WHY"))
}

/// Marks that `TARPON_MARK_BY_BYTES` left out, since the last read of [`by_bytes_skipped`].
static BY_BYTES_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// Marks of a texture's tracker left out for bytes that missed it, taken.
pub(crate) fn by_bytes_skipped() -> u64 {
    BY_BYTES_SKIPPED.swap(0, Ordering::Relaxed)
}

/// Whether the bytes `[at, end)` meet those tracker `c` tracks on page `page`.
fn run_meets(c: &Changed, page: usize, at: usize, end: usize) -> bool {
    let (start, stop) = c.6;
    at.max(start).max(page * PAGE) < end.min(stop).min((page + 1) * PAGE)
}

/// The bytes a marking wrote, when known: `run` is `[at, end)`; `exact`:
/// trackers that miss them are left alone, except on the pages `whole`
/// (sorted), which stay page-granular.
#[derive(Clone, Copy)]
struct Bytes<'a> {
    run: Option<(usize, usize)>,
    exact: bool,
    whole: &'a [usize],
}

const NO_BYTES: Bytes<'static> = Bytes { run: None, exact: false, whole: &[] };

/// The holders' loop of marking: pages `[first, last)` changed in every
/// tracker holding them but `except`; `save`: trackers armed for a page keep
/// its bytes first. With `bytes.exact`, a texture's tracker over a page
/// that none of the bytes written meet is not marked: its bytes did not
/// change.
fn mark_holders(
    g: &mut Guards,
    first: usize,
    last: usize,
    save: bool,
    except: Option<&Arc<Changed>>,
    bytes: Bytes,
) {
    let why = dirty_why_on();
    let mut skipped = 0u64;
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders {
            if except.is_some_and(|e| Arc::ptr_eq(c, e)) {
                continue;
            }
            let kind = match bytes.run {
                None => WHY_OTHER,
                Some((at, end)) if run_meets(c, page, at, end) => WHY_HIT,
                Some(_) => WHY_PAGE,
            };
            if kind == WHY_PAGE
                && bytes.exact
                && !c.3
                && !c.7
                && bytes.whole.binary_search(&page).is_err()
            {
                skipped += 1;
                continue;
            }
            let first_write = {
                let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
                set_dirty(c.2, true);
                if why {
                    if set.is_empty() {
                        c.8.store(kind, Ordering::Relaxed);
                    } else {
                        c.8.fetch_or(kind, Ordering::Relaxed);
                    }
                }
                set.insert(page)
            };
            if first_write && save {
                c.save(page);
            }
        }
        #[cfg(feature = "diagnostics")]
        g.written.insert(page);
    }
    if skipped != 0 {
        BY_BYTES_SKIPPED.fetch_add(skipped, Ordering::Relaxed);
    }
}

/// Marks pages `[first, last)` changed in every tracker holding them,
/// leaving their protection as it is. With `save`, before the write lands:
/// trackers armed for a page they had taken keep its bytes.
fn mark_changed(g: &mut Guards, first: usize, last: usize, save: bool) {
    mark_changed_bytes(g, first, last, save, NO_BYTES);
}

/// [`mark_changed`] for a write of known bytes ([`Bytes`]).
fn mark_changed_bytes(g: &mut Guards, first: usize, last: usize, save: bool, bytes: Bytes) {
    // `TARPON_DESCRIPTOR_STORES`: the adopted view heap, watched by no
    // tracker, has its slots there marked (by a title store's fault: not
    // with `TARPON_STORE_MARKS_ONLY`, `port_descriptors::marks_only`).
    #[cfg(windows)]
    crate::port_descriptors::pages_changed(
        first.saturating_mul(PAGE),
        last.saturating_mul(PAGE),
        STORE_FAULT.with(std::cell::Cell::get),
    );
    mark_holders(g, first, last, save, None, bytes);
}

/// [`mark_changed`], except in the tracker `except`.
fn mark_changed_except(
    g: &mut Guards,
    first: usize,
    last: usize,
    save: bool,
    except: &Arc<Changed>,
    bytes: Bytes,
) {
    #[cfg(windows)]
    crate::port_descriptors::pages_changed(
        first.saturating_mul(PAGE),
        last.saturating_mul(PAGE),
        false,
    );
    mark_holders(g, first, last, save, Some(except), bytes);
}

/// At each presented frame (diagnostics): counts the tracked pages written
/// in it, and those written the frame before too.
#[cfg(feature = "diagnostics")]
pub(crate) fn frame_done() {
    let mut g = guards();
    let written = std::mem::take(&mut g.written);
    let again = written.intersection(&g.written_before).count();
    crate::copystat::add(crate::copystat::C::WrittenPages, written.len() as u64);
    crate::copystat::add(crate::copystat::C::WrittenAgain, again as u64);
    g.written_before = written;
}

/// A write into title memory the guards do not see, under way: its pages
/// stay open (a tracker taking them meanwhile would guard them, and the
/// kernel's write would fail) until it is dropped, which marks them changed
/// once more.
#[must_use = "the write must happen while this lives"]
pub struct Writing {
    first: usize,
    last: usize,
}

impl Drop for Writing {
    fn drop(&mut self) {
        // An unmapping with tracking off: nothing was noted.
        if self.first == self.last {
            return;
        }
        let mut g = guards();
        if let Some(i) = g.busy.iter().position(|&r| r == (self.first, self.last)) {
            g.busy.swap_remove(i);
        }
        changed(
            &mut g,
            self.first,
            self.last,
            false,
            Open::Own(causes::own()),
        );
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler) or another write the
/// guards do not see: opens its guarded blocks, marks them changed and
/// keeps them open while the result lives. The runtime calls it (as
/// `kernel_will_write`) around the title's kernel reads into its own
/// memory and DirectStorage's writes to addresses.
pub fn writing(at: usize, len: usize) -> Writing {
    // The length is the title's (`fread`'s size times count, saturated).
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    g.busy.push((first, last));
    unready(&g, first..last);
    causes::own_bytes(len);
    loop {
        changed(&mut g, first, last, true, Open::Own(causes::own()));
        if g.guarding.range(first..last).next().is_some() {
            g.wait(&GUARDING_CV);
            continue;
        }
        if overlaps_opening(&g, first, last) {
            g.wait(&OPENING_CV);
            continue;
        }
        break;
    }
    Writing { first, last }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new, and read-write.
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    remapped(&mut g, first, last);
    let cancelled_ops: Vec<(usize, u64)> = g
        .guarding
        .range(first..last)
        .filter(|(_, op)| op.reopen)
        .map(|(&p, op)| (p, op.op_id))
        .collect();
    while cancelled_ops
        .iter()
        .any(|&(p, id)| g.guarding.get(&p).is_some_and(|op| op.op_id == id))
    {
        g.wait(&GUARDING_CV);
    }
    drop(g);
    crate::shadow::forget_range(at, len);
}

/// Before title memory `[at, at + len)` is unmapped or freed (`len` 0: the
/// whole allocation at `at`, as `VirtualFree` with `MEM_RELEASE` frees):
/// as [`title_memory_remapped`], and its pages stay unguarded until the
/// result is dropped, after the memory went.
///
/// A page guarded while it goes stays in the guard set after it went.
/// Memory allocated at that address later (the title's pools are freed
/// and allocated again; nothing tells the guards of an allocation) then
/// counts as guarded already and is never made read-only: its writes go
/// unseen, and copies of it keep stale bytes. So the runtime calls this
/// around its unmappings and the title's frees, and a tracker taking the
/// pages meanwhile leaves them changed, as during a kernel write.
pub fn title_memory_unmapping(at: usize, len: usize) -> Writing {
    // Texture readbacks into the memory are dropped while it is still
    // mapped, with or without the guards (`crate::texback::unmapping`).
    crate::texback::unmapping(at, len);
    if !fault_tracking() || at == 0 {
        return Writing { first: 0, last: 0 };
    }
    let len = if len == 0 { allocation_len(at) } else { len };
    // No view of the runtime's from now on: the filter asks Wine again
    // (`TARPON_HITCH_FIX=3`, `crate::views`).
    crate::views::title_view_gone(at, len);
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    g.busy.push((first, last));
    unready(&g, first..last);
    loop {
        remapped(&mut g, first, last);
        if g.guarding.range(first..last).next().is_some() {
            g.wait(&GUARDING_CV);
            continue;
        }
        if overlaps_opening(&g, first, last) {
            g.wait(&OPENING_CV);
            continue;
        }
        break;
    }
    drop(g);
    crate::shadow::forget_range(at, len);
    Writing { first, last }
}

/// The bytes of the allocation that starts at `at`: its regions while they
/// share that allocation base (guarded and open pages are regions of their
/// own). 0 if nothing is allocated there.
pub(crate) fn allocation_len(at: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut len = 0usize;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((at + len) as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.AllocationBase as usize != at || info.RegionSize == 0 {
            return len;
        }
        len += info.RegionSize;
    }
}

/// [`title_memory_remapped`] of pages `[first, last)`, under the guard lock.
fn remapped(g: &mut Held, first: usize, last: usize) {
    forget_unmapped_taken(g, first, last);
    unready(g, first..last);
    // What it showed is gone already: nothing to keep.
    changed(g, first, last, false, Open::Remap);
    mark_retaken(g, first, last);
    // What it showed is not what it shows now: its links go, both ways.
    let stale: Vec<usize> = g.alias_of.range(first..last).map(|(&p, _)| p).collect();
    if !stale.is_empty() {
        for &page in &stale {
            for other in g.alias_of.remove(&page).unwrap_or_default() {
                if let Some(links) = g.alias_of.get_mut(&other) {
                    links.retain(|&p| p != page);
                    if links.is_empty() {
                        g.alias_of.remove(&other);
                    }
                }
            }
        }
        let mut mirror = ALIAS_MIRROR.write().unwrap_or_else(|e| e.into_inner());
        for page in stale {
            mirror.remove_page(page);
        }
        ALIAS_COUNT.store(mirror.map.len(), Ordering::Release);
    }
}

/// Number of entries of `Guards::unmapped_taken`, readable without the lock
/// (the commit hook skips the lock while it is zero).
static UNMAPPED_TAKEN: AtomicUsize = AtomicUsize::new(0);

/// A tracker took page `page` as unmapped (nothing committed there).
fn note_unmapped_taken(g: &mut Guards, page: usize) {
    if g.unmapped_taken.insert(page) {
        UNMAPPED_TAKEN.store(g.unmapped_taken.len(), Ordering::Relaxed);
    }
}

/// Pages `[first, last)` are mapped or changed now: no longer "taken as
/// unmapped".
fn forget_unmapped_taken(g: &mut Guards, first: usize, last: usize) {
    if g.unmapped_taken.is_empty() {
        return;
    }
    let gone: Vec<usize> = g.unmapped_taken.range(first..last).copied().collect();
    for page in gone {
        g.unmapped_taken.remove(&page);
    }
    UNMAPPED_TAKEN.store(g.unmapped_taken.len(), Ordering::Relaxed);
}

/// `TARPON_COMMIT_SEEN=1` (off by default).
fn commit_seen_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_COMMIT_SEEN");
        if on {
            tracing::info!(
                "the title committing memory a tracker took as unmapped counts as a mapping (TARPON_COMMIT_SEEN=1)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// [`commit_seen_on`] for the test on this thread.
    pub(crate) static COMMIT_SEEN_TEST: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// The title committed memory `[at, at + len)` (`XMemVirtualAlloc` with
/// `MEM_COMMIT`, after a decommit or over a reservation). A tracker that
/// took pages there while nothing was committed read them as zeros and
/// could not guard them; the runtime reports mappings, not commits, so the
/// title's first writes after the commit (a movie decoder filling planes
/// whose textures were made over decommitted pool memory) went unseen and
/// the textures stayed blank. With `TARPON_COMMIT_SEEN=1` those pages count
/// as mapped now ([`title_memory_remapped`]). Pages nobody took unmapped
/// cost one atomic load; otherwise one lookup under the guard lock.
pub fn title_memory_committed_seen(at: usize, len: usize) {
    #[cfg(test)]
    let on = COMMIT_SEEN_TEST
        .with(std::cell::Cell::get)
        .unwrap_or_else(commit_seen_on);
    #[cfg(not(test))]
    let on = commit_seen_on();
    if !on || len == 0 || UNMAPPED_TAKEN.load(Ordering::Relaxed) == 0 || !fault_tracking() {
        return;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let hit = {
        let g = guards();
        g.unmapped_taken.range(first..last).next().is_some()
    };
    if hit {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
            tracing::info!(
                at = format_args!("{at:#x}"),
                len,
                "TARPON_COMMIT_SEEN: memory committed over pages a tracker took as unmapped; they count as mapped"
            );
        }
        title_memory_remapped(at, len);
    }
}

/// Reports GPU shader writes into aliased title memory `[at, at + len)` so
/// any other trackers over those pages (such as textures' staging) know they
/// changed and re-upload on next use. Fast-paths out when no tracker or alias
/// covers the range.
///
/// With [`gpu_writes_guarded`], the trackers holding the pages (and the
/// pages showing their memory elsewhere) are marked changed and their
/// guards stay on: nothing on the CPU writes the pages now, so opening them
/// only made the next take guard them again, two Wine calls a page under
/// its lock on memory, which the title's faults wait for too.
pub(crate) fn notify_written(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    notify_written_runs(&[(at, len)]);
}

/// Batched [`notify_written`] across multiple `(at, len)` runs under a single
/// [`GUARDS`] lock hold and a single [`open_sorted_pages`] pass.
pub(crate) fn notify_written_runs(runs: &[(usize, usize)]) {
    notify_written_runs_with(runs, mark_by_bytes());
}

/// [`notify_written_runs`] with `TARPON_MARK_BY_BYTES` as `exact` says (only
/// the pages that stay guarded are marked by bytes; a page opened here is
/// marked for every holder, as its guard is gone).
pub(crate) fn notify_written_runs_with(runs: &[(usize, usize)], exact: bool) {
    if runs.is_empty() {
        return;
    }
    // `TARPON_DESCRIPTOR_STORES`: as in [`mark_changed`], also where no
    // tracker holds the pages.
    #[cfg(windows)]
    if crate::port_descriptors::any() {
        for &(at, len) in runs {
            crate::port_descriptors::pages_changed(at, at.saturating_add(len), false);
        }
    }
    let mut g = guards();
    // `TARPON_HEAPSYNC_COVER=1`: whether these writes reach a descriptor
    // heap's memory; told once they are marked (below).
    let heaps = crate::prep_overlap::skip_on()
        && runs.iter().any(|&(at, len)| {
            len != 0 && meets_heaps(&g, at / PAGE, at.saturating_add(len).div_ceil(PAGE))
        });
    if g.holders.is_empty() && g.alias_of.is_empty() {
        if heaps {
            crate::prep_overlap::host_wrote_heaps(false);
        }
        return;
    }
    let why = Open::Own(causes::own());
    let now = FRAME.load(Ordering::Relaxed);
    let mut to_open: Vec<usize> = Vec::new();
    let mut others: Vec<usize> = Vec::new();
    for &(at, len) in runs {
        if len == 0 {
            continue;
        }
        let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
        if g.holders.range(first..last).next().is_none()
            && (g.alias_of.is_empty() || g.alias_of.range(first..last).next().is_none())
        {
            continue;
        }
        causes::own_bytes(len);
        let open_start = to_open.len();
        if gpu_writes_guarded_at(first) {
            if !g.guarding.is_empty() {
                for (_, op) in g.guarding.range_mut(first..last) {
                    op.skip_commit = true;
                }
            }
            // Pages the title's stores opened this frame or the last are
            // opened as before: the title is likely to write them again before
            // the next take, and a fault would cost its thread more than the
            // opening costs here.
            if !g.protected.is_empty() && !g.stored_in.is_empty() {
                to_open.extend(g.protected.range(first..last).copied().filter(|p| {
                    g.stored_in
                        .get(p)
                        .is_some_and(|f| f.saturating_add(1) >= now)
                }));
                for &page in &to_open[open_start..] {
                    g.protected.remove(&page);
                }
            }
            causes::opened(why, to_open.len() - open_start);
            if !g.protected.is_empty() {
                causes::kept_guarded(g.protected.range(first..last).count());
            }
            if !g.alias_of.is_empty() {
                others.extend(
                    g.alias_of
                        .range(first..last)
                        .flat_map(|(_, o)| o.iter().copied()),
                );
                if !others.is_empty() {
                    cancel_guarding_aliases(&mut g, &others);
                }
            }
            // `to_open[open_start..]` (sorted): pages opened above; every
            // holder of one is marked, its guard being gone.
            let bytes = Bytes {
                run: Some((at, at.saturating_add(len))),
                exact,
                whole: &to_open[open_start..],
            };
            mark_changed_bytes(&mut g, first, last, false, bytes);
            for &page in &others {
                mark_changed(&mut g, page, page + 1, false);
            }
            others.clear();
        } else {
            if !g.protected.is_empty() {
                to_open.extend(g.protected.range(first..last).copied());
                for &page in &to_open[open_start..] {
                    g.protected.remove(&page);
                }
            }
            causes::opened(why, to_open.len() - open_start);
            if !g.guarding.is_empty() {
                for (_, op) in g.guarding.range_mut(first..last) {
                    op.reopen = true;
                    op.skip_commit = true;
                }
            }
            if !g.alias_of.is_empty() {
                others.extend(
                    g.alias_of
                        .range(first..last)
                        .flat_map(|(_, o)| o.iter().copied()),
                );
                if !others.is_empty() {
                    cancel_guarding_aliases(&mut g, &others);
                    #[cfg(feature = "diagnostics")]
                    {
                        let held = others.iter().filter(|p| g.holders.contains_key(p)).count();
                        crate::copystat::add(crate::copystat::C::AliasMarks, held as u64);
                    }
                }
            }
            mark_changed(&mut g, first, last, false);
            for &page in &others {
                mark_changed(&mut g, page, page + 1, false);
            }
            others.clear();
        }
    }
    if heaps {
        crate::prep_overlap::host_wrote_heaps(false);
    }
    if !to_open.is_empty() {
        to_open.sort_unstable();
        to_open.dedup();
        open_sorted_pages(&mut g, &to_open);
    }
}

/// `TARPON_HEAPSYNC_COVER=1`: whether pages `[first, last)`, or the pages
/// showing the same memory elsewhere, hold a descriptor heap's memory: a
/// heap's tracker holds one ([`track_heap`]), or the adopted view heap
/// (`TARPON_DESCRIPTOR_STORES`, watched by no tracker) lies there.
fn meets_heaps(g: &Guards, first: usize, last: usize) -> bool {
    if first >= last {
        return false;
    }
    let heap = |p: &usize| {
        g.holders
            .get(p)
            .is_some_and(|h| h.iter().any(|c| !c.3 && c.7))
    };
    let adopted = |first: usize, last: usize| {
        #[cfg(windows)]
        {
            crate::port_descriptors::meets(first.saturating_mul(PAGE), last.saturating_mul(PAGE))
        }
        #[cfg(not(windows))]
        {
            let _ = (first, last);
            false
        }
    };
    g.holders
        .range(first..last)
        .any(|(_, h)| h.iter().any(|c| !c.3 && c.7))
        || adopted(first, last)
        || g.alias_of
            .range(first..last)
            .any(|(_, others)| others.iter().any(|p| heap(p) || adopted(*p, *p + 1)))
}

/// Pages `[first, last)` were written where no guard sees it (by shaders):
/// marked changed in every tracker holding them, and the pages showing the
/// same memory elsewhere too, with their protection left as it is. A take
/// guarding one of them now keeps its guard but leaves it changed. A
/// guarded page then stays guarded: the title's next write still faults,
/// and the next take copies it with no protection call (its guard is there
/// already); except the guarded pages `open` (sorted), which are opened, as
/// [`changed`] opens them.
#[cfg(test)]
fn mark_written_guarded(g: &mut Held, first: usize, last: usize, open: &[usize], why: Open) {
    for (_, op) in g.guarding.range_mut(first..last) {
        op.skip_commit = true;
    }
    for page in open {
        g.protected.remove(page);
    }
    unready(g, open.iter().copied());
    causes::opened(why, open.len());
    causes::kept_guarded(g.protected.range(first..last).count());
    let others: Vec<usize> = g
        .alias_of
        .range(first..last)
        .flat_map(|(_, o)| o.iter().copied())
        .collect();
    cancel_guarding_aliases(g, &others);
    mark_changed(g, first, last, false);
    for page in others {
        mark_changed(g, page, page + 1, false);
    }
    open_sorted_pages(g, open);
}

/// Whether shaders' writes into title memory leave the guards of the pages
/// they mark on (`TARPON_GPU_WRITES_GUARDED=1`, off by default):
/// [`notify_written`]. In Grand Theft Auto VI's world, shaders' writes into
/// in-place memory marked 2,300-3,000 host copies' pages a frame, and each
/// guarded one was opened at the landing (a Wine call, ~50 us with the
/// title's faults about) only to be guarded again at its copy's next take.
pub(crate) fn gpu_writes_guarded() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = fault_tracking() && crate::switch::on("TARPON_GPU_WRITES_GUARDED");
        if on {
            tracing::info!(
                "shaders' writes into title memory mark the copies of its pages and leave their guards on (TARPON_GPU_WRITES_GUARDED=1)"
            );
        }
        on
    })
}

/// Page ranges `[first, last)` where tests have shaders' writes leave the
/// guards on ([`gpu_writes_guarded`]): tests share the guards.
#[cfg(test)]
pub(crate) static GPU_GUARDED_TEST_PAGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// [`gpu_writes_guarded`] for a write starting at page `page`.
fn gpu_writes_guarded_at(page: usize) -> bool {
    #[cfg(test)]
    {
        GPU_GUARDED_TEST_PAGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(a, b)| (a..b).contains(&page))
    }
    #[cfg(not(test))]
    {
        let _ = page;
        gpu_writes_guarded()
    }
}

/// Presented frames ([`frame_end`]), for [`Guards::stored_in`].
static FRAME: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

/// After each presented frame: counts it, and every eighth frame forgets
/// the title's stores older than the frame before ([`Guards::stored_in`])
/// and cools the pages hot for [`hot_cool`] frames ([`hot_heap_pages`]).
pub(crate) fn frame_end() {
    let now = FRAME.fetch_add(1, Ordering::Relaxed) + 1;
    if !(gpu_writes_guarded() || hot_heap_pages() || cfg!(test)) || !now.is_multiple_of(8) {
        return;
    }
    let cool = hot_cool();
    let mut g = guards();
    g.stored_in.retain(|_, f| f.saturating_add(1) >= now);
    g.hot.retain(|_, since| since.saturating_add(cool) > now);
    g.opened_in.retain(|_, f| f.saturating_add(1) >= now);
}

/// Frames after which a hot page is guarded again.
fn hot_cool() -> u32 {
    static COOL: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *COOL.get_or_init(|| {
        std::env::var("TARPON_HOT_PAGES_COOL")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &u32| n > 0)
            .unwrap_or(30)
    })
}

/// Whether pages written again soon after they were guarded go hot where a
/// shader-visible descriptor heap's tracker holds them, with host buffer
/// copies or alone (`TARPON_HOT_HEAP_PAGES=1`, off by default; textures'
/// staging still keeps a page guarded). Grand Theft Auto VI's title
/// threads write its descriptor tables into 64 KiB chunks of the heap every
/// frame (run mt98: a footer node at the end of each chunk, +0x18849c and
/// +0x2474afc, and the tables' own stores and copies): each first write of a
/// frame faulted. A hot heap page stays open and changed, so every heap
/// sync checks its slots (about 5 us a page) instead of the title thread
/// taking a fault (25-90 us).
pub(crate) fn hot_heap_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = fault_tracking() && crate::switch::on("TARPON_HOT_HEAP_PAGES");
        if on {
            tracing::info!(
                cool = hot_cool(),
                "descriptor heap pages written again soon after they were guarded are left open and checked at \
                 each heap sync (TARPON_HOT_HEAP_PAGES=1)"
            );
        }
        on
    })
}

/// Page ranges `[first, last)` where tests let heap pages go hot.
#[cfg(test)]
pub(crate) static HOT_HEAP_TEST_PAGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// [`hot_heap_pages`] for page `page`.
fn heap_hot_allowed(page: usize) -> bool {
    #[cfg(test)]
    {
        HOT_HEAP_TEST_PAGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|&(a, b)| (a..b).contains(&page))
    }
    #[cfg(not(test))]
    {
        let _ = page;
        hot_heap_pages()
    }
}

/// Whether a take must leave page `page` changed for [`hot_heap_pages`]: it,
/// or a page showing its memory elsewhere, is hot (a write there would go
/// unseen here).
fn hot_blocked(g: &Guards, page: usize) -> bool {
    !g.hot.is_empty()
        && (g.hot.contains_key(&page)
            || g.alias_of
                .get(&page)
                .is_some_and(|o| o.iter().any(|a| g.hot.contains_key(a))))
}

/// Whether only host buffer copies hold page `page` and the pages showing
/// its memory elsewhere.
fn only_copies(g: &Guards, page: usize) -> bool {
    let copies = |p: &usize| g.holders.get(p).is_none_or(|h| h.iter().all(|c| c.3));
    copies(&page) && g.alias_of.get(&page).is_none_or(|o| o.iter().all(copies))
}

/// Whether page `page` may go hot by who holds it and the pages showing its
/// memory elsewhere: host buffer copies and descriptor heaps, with a heap
/// among them ([`hot_heap_pages`]).
fn hot_holders(g: &Guards, page: usize) -> bool {
    if !heap_hot_allowed(page) {
        return false;
    }
    let pages =
        || std::iter::once(page).chain(g.alias_of.get(&page).into_iter().flatten().copied());
    let holders = || pages().flat_map(|p| g.holders.get(&p).into_iter().flatten());
    holders().all(|c| c.3 || c.7) && holders().any(|c| c.7)
}

/// Guarded pages `pages` are being opened by a write: a page opened twice
/// within a frame or in two frames running goes hot ([`hot_heap_pages`]).
fn note_opened(g: &mut Guards, pages: &[usize]) {
    let now = FRAME.load(Ordering::Relaxed);
    for &page in pages {
        if !heap_hot_allowed(page) {
            continue;
        }
        let again = g
            .opened_in
            .insert(page, now)
            .is_some_and(|f| f.saturating_add(1) >= now);
        if again && !g.hot.contains_key(&page) && hot_holders(g, page) {
            g.hot.insert(page, now);
        }
    }
}

/// Pages `[first, last)` and those showing their memory elsewhere are no
/// longer hot: a tracker other than a host copy's holds one, or they show
/// other memory now.
fn cool(g: &mut Guards, first: usize, last: usize) {
    if g.hot.is_empty() {
        return;
    }
    let mut pages: Vec<usize> = g.hot.range(first..last).map(|(&p, _)| p).collect();
    pages.extend(
        g.alias_of
            .range(first..last)
            .flat_map(|(_, o)| o.iter().copied()),
    );
    for page in pages {
        g.hot.remove(&page);
    }
}

/// What shaders wrote into host copies of `[at, at + len)` is dropped:
/// every host buffer copy holding the memory takes it from title memory
/// again at its next refresh (the pages count as changed in each, aliases
/// too). Title memory itself did not change, so its guards stay (opened page
/// by page, they cost ~15 % of the submitting thread at each frame end, run
/// perf15), and other trackers (textures' staging, heaps) are left alone:
/// shaders' writes never reach them (marked, textures over withheld ranges
/// were uploaded again for nothing: 19 % of the uploads, run evict3).
pub(crate) fn retake(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut g = guards();
    for (_, op) in g.guarding.range_mut(first..last) {
        op.skip_commit = true;
    }
    let others: Vec<usize> = g
        .alias_of
        .range(first..last)
        .flat_map(|(_, o)| o.iter().copied())
        .collect();
    cancel_guarding_aliases(&mut g, &others);
    mark_copies(&g, first, last);
    for &page in &others {
        mark_copies(&g, page, page + 1);
    }
    drop(g);
    crate::shadow::forget_range(at, len);
    for page in others {
        crate::shadow::forget_range(page * PAGE, PAGE);
    }
}

/// Marks pages `[first, last)` as retaken in every host buffer copy's tracker
/// holding them so cached baseline piece hashes are discarded before refresh.
fn mark_retaken(g: &Guards, first: usize, last: usize) {
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders.iter().filter(|c| c.3) {
            let mut set = c.5.lock().unwrap_or_else(|e| e.into_inner());
            set.insert(page);
            c.4.store(true, Ordering::Release);
        }
    }
}

/// Pages `[first, last)` count as changed in every host buffer copy's
/// tracker holding them.
fn mark_copies(g: &Guards, first: usize, last: usize) {
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders.iter().filter(|c| c.3) {
            let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
            set_dirty(c.2, true);
            set.insert(page);
            drop(set);
            let mut retaken = c.5.lock().unwrap_or_else(|e| e.into_inner());
            retaken.insert(page);
            c.4.store(true, Ordering::Release);
        }
    }
}

/// The runtime mapped the page at `at` where `others` show it already: the
/// pages are linked both ways, and if we guard it there, it is guarded here
/// too (a write through the new mapping must not go unseen by the trackers
/// there).
pub fn title_memory_aliased(at: usize, others: &[usize]) {
    if others.is_empty() {
        return;
    }
    let mut g = guards();
    let page = at / PAGE;
    {
        let mut mirror = ALIAS_MIRROR.write().unwrap_or_else(|e| e.into_inner());
        for &other in others {
            for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
                let links = g.alias_of.entry(x).or_default();
                if !links.contains(&y) {
                    links.push(y);
                }
                mirror.insert_link(x, y);
                crate::guard_fast::unready(x);
                crate::guard_fast::unready(y);
            }
        }
        ALIAS_COUNT.store(mirror.map.len(), Ordering::Release);
    }
    // Hot pages stay hot only while host buffer copies alone hold them.
    if !g.hot.is_empty() && !only_copies(&g, page) {
        cool(&mut g, page, page + 1);
    }
    // If the new mapping cannot be guarded (a write the guards do not see is
    // under way through it), the page is changed; its bytes now may hold that
    // write already, so nothing is saved of them.
    let need_guard = others.iter().any(|&o| {
        let op = o / PAGE;
        g.protected.contains(&op) || g.guarding.contains_key(&op)
    });
    if need_guard && protect(&mut g, &[page]).is_empty() {
        changed(&mut g, page, page + 1, false, Open::Remap);
    }
}

/// Whether a page of `[at, at + len)` is shown elsewhere too, as the
/// runtime told when it mapped it (tracked or not): a write here changes
/// the bytes there. Asked at submission, by a batch of refreshes that
/// keeps what a copy into title memory cannot have changed; checks the
/// incremental [`ALIAS_MIRROR`] without taking [`GUARDS`].
pub(crate) fn aliased(at: usize, len: usize) -> bool {
    if len == 0 || ALIAS_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mirror = ALIAS_MIRROR.read().unwrap_or_else(|e| e.into_inner());
    mirror.overlaps_chunks(first, last) && mirror.map.range(first..last).next().is_some()
}

/// Alias pages (page numbers) mapping the same physical memory as `[at, at + len)`.
pub(crate) fn alias_pages(at: usize, len: usize) -> Vec<usize> {
    if len == 0 || ALIAS_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mirror = ALIAS_MIRROR.read().unwrap_or_else(|e| e.into_inner());
    if !mirror.overlaps_chunks(first, last) {
        return Vec::new();
    }
    mirror
        .map
        .range(first..last)
        .flat_map(|(_, o)| o.iter().copied())
        .collect()
}

/// [`alias_pages`] as sorted, joined byte ranges `[from, to)`: a big aliased
/// write is a few ranges (runs of pages that alias runs of pages), not one
/// entry per page.
#[cfg(test)]
pub(crate) fn alias_spans(at: usize, len: usize) -> Vec<(usize, usize)> {
    alias_spans_of(&[(at, at.saturating_add(len))])
}

/// [`alias_spans`] of many byte ranges `[from, to)` at once (one lock, one
/// view, one sort): the footprints of flights have thousands of them.
pub(crate) fn alias_spans_of(spans: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if spans.is_empty() || ALIAS_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mirror = ALIAS_MIRROR.read().unwrap_or_else(|e| e.into_inner());
    let (out, met) = alias_spans_in(&mirror, spans);
    drop(mirror);
    ALIAS_RUNS_BUILT[2].fetch_add(met, Ordering::Relaxed);
    out
}

/// [`alias_spans_of`] on `mirror`, with the number of runs (times shifts)
/// it met. Every shifted range goes into one list that is sorted once: a
/// footprint meets 100k runs a call with as many distinct shifts, so
/// anything per shift (lists, a merge by shifts) is quadratic or worse
/// (n70: 745 ms a frame for a merge of per-shift lists).
fn alias_spans_in(mirror: &AliasMirror, spans: &[(usize, usize)]) -> (Vec<(usize, usize)>, u64) {
    let mut pages: Vec<(usize, usize)> = Vec::new();
    for &(at, to) in spans {
        if to <= at {
            continue;
        }
        let (first, last) = (at / PAGE, to.div_ceil(PAGE));
        let before = mirror
            .runs
            .range(..first)
            .next_back()
            .filter(|(_, r)| r.0 > first);
        for (&from, (to, deltas)) in before.into_iter().chain(mirror.runs.range(first..last)) {
            let (from, to) = (from.max(first), (*to).min(last));
            for &delta in deltas.iter() {
                pages.push((
                    (from as isize + delta) as usize,
                    (to as isize + delta) as usize,
                ));
            }
        }
    }
    let met = pages.len() as u64;
    pages.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(pages.len().min(1 << 12));
    for (from, to) in pages {
        let (from, to) = (from.saturating_mul(PAGE), to.saturating_mul(PAGE));
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    (out, met)
}

/// The index of the first of `queries` (byte ranges `[from, to)`) whose alias
/// ranges (what [`alias_spans_of`] would give for it) share a byte with
/// `target`, sorted, merged, page-aligned byte ranges. Exact as expanding
/// and testing, but nothing is built: a footprint with ~100k alias runs is
/// asked "does this range alias a write" per query, with one lock for all.
pub(crate) fn alias_first_meeting(
    queries: &[(usize, usize)],
    target: &[(usize, usize)],
) -> Option<usize> {
    if queries.is_empty() || target.is_empty() || ALIAS_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let mirror = ALIAS_MIRROR.read().unwrap_or_else(|e| e.into_inner());
    alias_first_meeting_in(&mirror, queries, target)
}

/// [`alias_first_meeting`] on `mirror`; no allocation.
fn alias_first_meeting_in(
    mirror: &AliasMirror,
    queries: &[(usize, usize)],
    target: &[(usize, usize)],
) -> Option<usize> {
    let (low, high) = (target.first()?.0, target.last()?.1);
    queries.iter().position(|&(at, to)| {
        if to <= at {
            return false;
        }
        let (first, last) = (at / PAGE, to.div_ceil(PAGE));
        if !mirror.overlaps_chunks(first, last) {
            return false;
        }
        let before = mirror
            .runs
            .range(..first)
            .next_back()
            .filter(|(_, r)| r.0 > first);
        before
            .into_iter()
            .chain(mirror.runs.range(first..last))
            .any(|(&from, (to, deltas))| {
                let (from, to) = (from.max(first), (*to).min(last));
                deltas.iter().any(|&delta| {
                    let x = ((from as isize + delta).max(0) as usize).saturating_mul(PAGE);
                    let y = ((to as isize + delta).max(0) as usize).saturating_mul(PAGE);
                    // Cheap bounds before the search.
                    x < high && y > low && {
                        let i = target.partition_point(|&(_, end)| end <= x);
                        target.get(i).is_some_and(|&(start, _)| start < y && x < y)
                    }
                })
            })
    })
}

/// Alias links `(page, linked_pages)` for pages in `[at, at + len)` under
/// one read lock on [`ALIAS_MIRROR`], without taking [`GUARDS`].
pub(crate) fn alias_links(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if len == 0 || ALIAS_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mirror = ALIAS_MIRROR.read().unwrap_or_else(|e| e.into_inner());
    if !mirror.overlaps_chunks(first, last) {
        return Vec::new();
    }
    mirror
        .map
        .range(first..last)
        .map(|(&p, o)| (p, o.clone()))
        .collect()
}

/// Whether a tracker other than a host buffer copy's (a texture's staging)
/// holds a page of `[at, at + len)` or a page showing the same memory
/// elsewhere: what writes there and does not fault must tell it before it
/// reads them. (A host copy's tracker is told when the copy is written.)
pub(crate) fn tracked_by_others(at: usize, len: usize) -> bool {
    tracked_by(at, len, |c| !c.3)
}

/// [`tracked_by_others`] of descriptor heaps' trackers alone (named so by
/// [`track_heap`]), a texture's staging left out
/// (`TARPON_MAP_OVER_TEXTURES`, `crate::queue::direct_only`).
pub(crate) fn tracked_by_heaps(at: usize, len: usize) -> bool {
    tracked_by(at, len, |c| !c.3 && c.7)
}

/// Whether a tracker `which` picks holds a page of `[at, at + len)` or a
/// page showing the same memory elsewhere.
fn tracked_by(at: usize, len: usize, which: impl Fn(&Changed) -> bool) -> bool {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let g = guards();
    let other = |p: &usize| g.holders.get(p).is_some_and(|h| h.iter().any(|c| which(c)));
    (first..last).any(|p| other(&p))
        || g.alias_of
            .range(first..last)
            .any(|(_, others)| others.iter().any(other))
}

/// The trackers other than host buffer copies' that hold a page of
/// `[at, at + len)` or of a page showing the same memory elsewhere (what
/// [`tracked_by_others`] finds): the bytes each tracks, as `[start, end)`,
/// whether it is a descriptor heap's, and whether those bytes share one
/// with the range (on the page that shows it: an alias's bytes are taken at
/// the same offset in its page). Trackers take whole 64 KiB pages, so a
/// texture's staging over one end of a page holds the page while bytes
/// elsewhere on it are no texel of it.
pub(crate) fn others_over(at: usize, len: usize) -> Vec<(usize, usize, bool, bool)> {
    let end = at.saturating_add(len);
    let (first, last) = (at / PAGE, end.div_ceil(PAGE));
    let g = guards();
    let mut found: Vec<(usize, usize, bool, bool)> = Vec::new();
    let mut note = |page: usize, from: usize, to: usize| {
        for c in g.holders.get(&page).into_iter().flatten().filter(|c| !c.3) {
            let (start, stop) = c.6;
            let hit = start < to && from < stop;
            match found.iter_mut().find(|f| (f.0, f.1) == (start, stop)) {
                Some(f) => f.3 |= hit,
                None => found.push((start, stop, c.7, hit)),
            }
        }
    };
    for page in first..last {
        let (from, to) = (at.max(page * PAGE), end.min((page + 1) * PAGE));
        note(page, from, to);
        for &other in g.alias_of.get(&page).into_iter().flatten() {
            let shift = |x: usize| x - page * PAGE + other * PAGE;
            note(other, shift(from), shift(to));
        }
    }
    found
}

thread_local! {
    /// Whether this thread is in a title store's fault ([`handle_write_fault`]).
    static STORE_FAULT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`STORE_FAULT`] set for as long as it lives, as it was after.
struct StoreFault(bool);

impl StoreFault {
    fn begin() -> Self {
        Self(STORE_FAULT.with(|s| s.replace(true)))
    }
}

impl Drop for StoreFault {
    fn drop(&mut self) {
        STORE_FAULT.with(|s| s.set(self.0));
    }
}

/// Handles a write access violation at `at`. Returns `true` when execution
/// should resume (`EXCEPTION_CONTINUE_EXECUTION`), `false` when the fault does
/// not belong to our guards (`EXCEPTION_CONTINUE_SEARCH`).
fn handle_write_fault(at: usize) -> bool {
    let _title_split = crate::title_split::fault(at);
    // `TARPON_STORE_MARKS_ONLY`: what this fault marks changed is a title
    // store's ([`mark_changed`]).
    let _store = StoreFault::begin();
    let page = at / PAGE;
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), crate::copystat::C::HandlerUs);
    if HOLDING.with(|h| h.get()) {
        if read_only(at) {
            open_under_lock(page);
            return true;
        }
        // Another thread's `open_sorted_pages` can concurrently restore
        // `PAGE_READWRITE` outside `GUARDS` before `read_only(at)` runs.
        if writable(at) {
            note_opened_under_lock(page);
            return true;
        }
        return false;
    }
    let mut g = guards();
    let mut waited_opening = false;
    let mut cancelled_guard = false;
    while is_opening(&g, page) || g.guarding.contains_key(&page) {
        if is_opening(&g, page) {
            waited_opening = true;
            g.wait(&OPENING_CV);
        } else {
            mark_changed(&mut g, page, page + 1, true);
            let others: Vec<usize> = g
                .alias_of
                .get(&page)
                .into_iter()
                .flatten()
                .copied()
                .collect();
            cancel_guarding_aliases(&mut g, &others);
            for alias in others {
                mark_changed(&mut g, alias, alias + 1, true);
            }
            if let Some(op) = g.guarding.get_mut(&page) {
                op.reopen = true;
                op.skip_commit = true;
                cancelled_guard = true;
            }
            g.wait(&GUARDING_CV);
        }
    }
    if changed(&mut g, page, page + 1, true, Open::Fault) {
        drop(g);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardFaults, 1);
        return true;
    }
    if waited_opening {
        drop(g);
        return true;
    }
    // Check `writable(at)` while still holding `GUARDS` so a concurrent
    // `protect_with_aliases` cannot flip `page` back to `PAGE_READONLY`
    // between dropping `GUARDS` and querying the page's protection, which
    // would otherwise turn a stale fault on an already-opened guarded page
    // into an unhandled access violation.
    let handled = writable(at);
    drop(g);
    #[cfg(feature = "diagnostics")]
    if cancelled_guard && handled {
        crate::copystat::add(crate::copystat::C::GuardFaults, 1);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = cancelled_guard;
    handled
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        let _probe = crate::protect_probe::fault();
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        // A page the runtime's table shows and nothing maps yet
        // (`crate::soft`, TARPON_SOFT_PAGES): mapped now, and the access
        // made again. A read fault included: the title and our own copies
        // read streamed pages in place.
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && r.ExceptionInformation[0] <= WRITE
            && crate::soft::fault(
                r.ExceptionInformation[1],
                r.ExceptionInformation[0] == WRITE,
                r.ExceptionAddress as usize,
            )
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        if handle_write_fault(r.ExceptionInformation[1]) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed memory that is read-only, as our guards make
/// it (ignoring cache-modifier flags, rejecting `PAGE_GUARD`).
fn read_only(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READONLY, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Protect & PAGE_GUARD == 0
        && info.Protect & 0xff == PAGE_READONLY
}

/// Whether `at` is committed read-write memory now (ignoring cache-modifier
/// flags, rejecting `PAGE_GUARD`).
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_READWRITE,
        VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Protect & PAGE_GUARD == 0
        && matches!(info.Protect & 0xff, PAGE_READWRITE | PAGE_EXECUTE_READWRITE)
}

/// Adds the time since it was made to a counter when dropped (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) struct Timed(pub(crate) std::time::Instant, pub(crate) crate::copystat::C);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        let c = std::mem::replace(&mut self.1, crate::copystat::C::Submissions);
        crate::copystat::add(c, self.0.elapsed().as_micros() as u64);
    }
}

#[cfg(test)]
mod gpu_mark_tests;

#[cfg(test)]
mod hot_heap_tests;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_fault_under_the_guard_lock_does_not_hang() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        install();
        // SAFETY: a fresh block of our own.
        let block = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!block.is_null());
        let mut old = 0;
        assert_ne!(
            // SAFETY: as above.
            unsafe { VirtualProtect(block.cast(), PAGE, PAGE_READONLY, &mut old) },
            0
        );
        {
            let _g = guards();
            // SAFETY: inside the block; the handler gives write access back.
            unsafe { block.add(100).write_volatile(7) };
        }
        // SAFETY: as above.
        assert_eq!(unsafe { block.add(100).read_volatile() }, 7);
        assert!(writable(block as usize));
        drop(guards());
        assert!(
            OPENED_UNDER_LOCK
                .iter()
                .all(|s| s.load(std::sync::atomic::Ordering::Relaxed) != block as usize / PAGE)
        );
        // SAFETY: allocated above.
        assert_ne!(unsafe { VirtualFree(block.cast(), 0, MEM_RELEASE) }, 0);
    }

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualAlloc2,
        VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    pub(crate) const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn fault_tracking_follows_the_variable() {
        assert!(decide(Some("1"), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(!decide(Some("yes"), false));
        // Tests keep tracking on, under Rosetta too.
        assert!(fault_tracking() || std::env::var("TARPON_FAULT_TRACKING").as_deref() == Ok("0"));
    }

    #[test]
    fn tracking_is_opt_in_under_rosetta() {
        // The variable decides when it is set; otherwise tracking is on
        // except under Rosetta (`fault_tracking`'s default is `!rosetta()`).
        assert!(decide(Some("1"), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(!decide(Some("2"), false));
        // Stores are patched exactly when tracking runs under Rosetta.
        assert_eq!(stores_need_patching(), fault_tracking() && rosetta());
    }

    /// Address requirements for memory in [4 GiB, 2^40), where the runtime places
    /// title memory (memory below 4 GiB made a guard test fail on Windows).
    pub(crate) fn below_2_40() -> windows_sys::Win32::System::Memory::MEM_ADDRESS_REQUIREMENTS {
        windows_sys::Win32::System::Memory::MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: (1usize << 32) as *mut _,
            HighestEndingAddress: ((1usize << 40) - 1) as *mut _,
            Alignment: 0,
        }
    }

    /// The extended parameter that carries `requirements`.
    pub(crate) fn address_parameter(
        requirements: &mut windows_sys::Win32::System::Memory::MEM_ADDRESS_REQUIREMENTS,
    ) -> windows_sys::Win32::System::Memory::MEM_EXTENDED_PARAMETER {
        use windows_sys::Win32::System::Memory::{
            MEM_EXTENDED_PARAMETER, MemExtendedParameterAddressRequirements,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = std::ptr::from_mut(requirements).cast();
        parameter
    }

    /// A write-watched allocation of `pages` pages (as the runtime's pools),
    /// on a 64 KiB boundary (the allocation granularity), below 2^40.
    pub(crate) fn pool(pages: usize) -> usize {
        // Below 2^40, where the runtime places title memory and where the
        // page table reaches. A plain `VirtualAlloc(null, ..)` lands above
        // that on a Windows with high-entropy address space layout
        // randomization (a CI runner), and a copy there reads as missing to
        // a shader; Wine happens to hand out low addresses.
        let mut requirements = below_2_40();
        let mut parameter = address_parameter(&mut requirements);
        // SAFETY: a fresh allocation, freed by the test; the parameter
        // points at `requirements`, which outlives the call.
        let p = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
                &mut parameter,
                1,
            )
        } as usize;
        assert!(p != 0 && p.is_multiple_of(PAGE));
        assert!(p + pages * PAGE <= 1 << 40, "memory below 2^40");
        // An earlier test's copies over this reused address are not ours.
        crate::shadow::drop_copies_over_for_test(p, p + pages * PAGE);
        super::forget_stale_pages_for_test(p / PAGE, (p + pages * PAGE).div_ceil(PAGE));
        p
    }

    /// Frees a test's allocation at `p`, unless the guards still guard or
    /// hold a page of it: then it stays allocated, as the other tests'
    /// pools do.
    ///
    /// A copy that a batch, a page table or a widened view still holds
    /// keeps its tracker after the test drops its own handle. Freed under
    /// it, the pages stayed in `protected`, and a test running at the same
    /// time that was given the same address got them unguarded:
    /// [`protect`] skips a page it has guarded already, so the new
    /// allocation stayed writable and its writes went unseen (#31: a guard
    /// test failed in 7 of 150 full runs on an M5 Pro, whichever drew the
    /// address; 2 of 300 with this). The title's own memory does not go
    /// this way: the runtime tells the guards when it unmaps it
    /// ([`title_memory_remapped`]).
    pub(crate) fn free(p: usize) {
        if still_watched(p) {
            return;
        }
        // SAFETY: an allocation of ours.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Whether the guards guard or hold a page of the allocation at `p`.
    fn still_watched(p: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // The allocation's length: its regions, while they start from `p`
        // (guarded and open pages are regions of their own).
        let mut len = 0;
        loop {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let n = unsafe { VirtualQuery((p + len) as *const _, &mut info, size_of_val(&info)) };
            if n == 0 || info.AllocationBase as usize != p || info.RegionSize == 0 {
                break;
            }
            len += info.RegionSize;
        }
        let (first, last) = (p / PAGE, (p + len).div_ceil(PAGE));
        let g = guards();
        g.protected.range(first..last).next().is_some()
            || g.guarding.range(first..last).next().is_some()
            || overlaps_opening(&g, first, last)
            || g.holders.range(first..last).next().is_some()
    }

    /// Everything is changed at first; after taking, only what is written
    /// (by faults, or reported) is, and every tracker of a page sees it.
    /// A tracked range that starts in reserved memory and runs into plain
    /// committed memory (the host's, as the process heap was in #50) never
    /// makes that memory read-only; it is left out of the tracker instead
    /// (copied whole at each use, so the tracker is never clean).
    #[test]
    fn plain_committed_memory_is_never_guarded() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualQuery,
        };
        // SAFETY: plain reservation and commit of our own memory.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) }
            as usize;
        assert_ne!(base, 0);
        // The last two blocks committed as plain private memory.
        assert!(
            // SAFETY: inside our reservation.
            !unsafe {
                VirtualAlloc(
                    (base + 2 * PAGE) as *const _,
                    2 * PAGE,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            }
            .is_null()
        );
        let t = track(base, 4 * PAGE, true).expect("reserved memory counts as runtime memory");
        assert!(!t.is_untracked(base / PAGE) && !t.is_untracked(base / PAGE + 1));
        assert!(t.is_untracked(base / PAGE + 2) && t.is_untracked(base / PAGE + 3));
        let _ = t.take(base, base + 4 * PAGE);
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery((base + 2 * PAGE) as *const _, &mut info, size_of_val(&info)) };
        assert_eq!(info.Protect, PAGE_READWRITE, "still writable");
        assert!(
            !t.changed(base / PAGE + 2) && !t.changed(base / PAGE + 3),
            "not tracked"
        );
        assert_eq!(
            t.untracked(base, base + 4 * PAGE),
            [(base + 2 * PAGE, base + 4 * PAGE)],
            "copied whole"
        );
        assert!(!t.clean(), "never clean");
        // SAFETY: writable, so no fault.
        unsafe { ((base + 2 * PAGE + 8) as *mut u8).write_volatile(1) };
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn writes_mark_every_tracker_of_their_page() {
        let p = pool(4);
        let a = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        assert!(!a.clean() && !b.clean(), "changed at first");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)]);
        assert!(a.clean() && !b.clean());
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 3 * PAGE)]);
        assert!(a.take(p, p + 4 * PAGE).is_empty() && b.take(p, p + 4 * PAGE).is_empty());
        assert!(a.clean() && b.clean());
        // SAFETY: committed pages of ours, now read-only: the handler opens
        // the block; the second write needs no fault.
        unsafe {
            ((p + PAGE + 8) as *mut u8).write_volatile(1);
            ((p + PAGE + 9) as *mut u8).write_volatile(2);
        }
        assert!(!a.clean() && !b.clean(), "a write is seen by every tracker");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        assert!(a.clean());
        // `a` guarded it again; `b` still has it changed.
        assert!(b.changed(p / PAGE + 1));
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: as above: a fault again, for both.
        unsafe { ((p + PAGE + 10) as *mut u8).write_volatile(3) };
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        drop(writing(p + 3 * PAGE + 5, 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + 3 * PAGE, p + 4 * PAGE)]);
        title_memory_remapped(p, PAGE);
        assert!(a.changed(p / PAGE) && !a.changed(p / PAGE + 1));
        drop((a, b));
        free(p);
    }

    /// A range running from free memory over another allocation into a pool
    /// (a 4 MiB window of memory outside buffers) tracks the pool's pages
    /// and leaves the other allocation alone: taking guards the pool only.
    #[test]
    fn a_range_over_foreign_memory_guards_only_the_runtimes() {
        use windows_sys::Win32::System::Memory::{
            MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery,
        };
        // This test tracks a mostly free address range. In the parallel suite,
        // other tests can map their views in its holes even after both of our
        // allocations succeed. Keep those views out of this address space.
        const CHILD: &str = "TARPON_TEST_FOREIGN_WINDOW_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = "watch::tests::a_range_over_foreign_memory_guards_only_the_runtimes";
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("run foreign-window test in a child");
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "foreign-window child {}: {stdout}{}",
                result.status,
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        const WINDOW: usize = 4 << 20;
        // In a free 4 MiB-aligned window: plain committed memory (as the
        // process heap's) 1 MiB in, a pool 2 MiB in.
        let (base, foreign, pool) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations in the window it left free, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * WINDOW, MEM_RESERVE, PAGE_READWRITE)
                        as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let base = p.next_multiple_of(WINDOW);
                    let at = |offset: usize, kind: u32| {
                        VirtualAlloc(
                            (base + offset) as *const _,
                            PAGE,
                            MEM_RESERVE | MEM_COMMIT | kind,
                            PAGE_READWRITE,
                        ) as usize
                    };
                    let (foreign, pool) = (at(1 << 20, 0), at(2 << 20, MEM_WRITE_WATCH));
                    if p != 0 && foreign == base + (1 << 20) && pool == base + (2 << 20) {
                        return Some((base, foreign, pool));
                    }
                    [foreign, pool]
                        .into_iter()
                        .filter(|&q| q != 0)
                        .for_each(free);
                    None
                }
            })
            .expect("a free window");
        let t = track(base, WINDOW, true).expect("the pool is tracked");
        let taken = t.take(base, base + WINDOW);
        assert!(
            taken.iter().any(|&(a, b)| a <= pool && pool + PAGE <= b),
            "{taken:x?}"
        );
        assert!(
            !taken
                .iter()
                .any(|&(a, b)| a < foreign + PAGE && foreign < b),
            "{taken:x?}"
        );
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(
            protection(foreign),
            PAGE_READWRITE,
            "the other allocation is not"
        );
        drop(t);
        free(foreign);
        free(pool);
    }

    /// A tracker's dirty bit goes back when it goes, and the next tracker
    /// starts dirty on it (everything changed at first).
    #[test]
    fn a_new_tracker_starts_dirty_on_a_bit_given_back() {
        let p = pool(1);
        let a = track(p, PAGE, true).expect("tracked");
        assert_eq!(a.take(p, p + PAGE).len(), 1);
        assert!(a.clean() && clean_bit(a.bit()));
        drop(a);
        let b = track(p, PAGE, true).expect("tracked");
        assert!(!b.clean() && !clean_bit(b.bit()));
        assert!(!clean_bit(None), "no bit: never clean");
        drop(b);
        free(p);
    }

    /// A tracker held for a landing's write (`landing_writes`) is not clean
    /// while any hold is left, whatever its pages say, its word shows it to
    /// scans, and a take finding nothing changes neither.
    #[test]
    fn a_tracker_held_for_a_landing_is_not_clean_until_every_hold_let_go() {
        let p = pool(1);
        let t = track(p, PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p, p + PAGE).len(), 1);
        let bit = t.bit().expect("a bit");
        let word = |b: u32| dirty_word(b as usize / 64) & 1 << (b % 64) != 0;
        assert!(t.clean() && !word(bit));
        landing_writes(bit, true);
        landing_writes(bit, true);
        assert!(!t.clean() && !clean_bit(Some(bit)) && word(bit), "held");
        assert!(t.take(p, p + PAGE).is_empty(), "no page changed");
        assert!(!t.clean(), "still held after a take");
        landing_writes(bit, false);
        assert!(!t.clean(), "one hold left");
        landing_writes(bit, false);
        assert!(t.clean() && !word(bit), "as its pages say");
        drop(t);
        free(p);
    }

    /// A page with nothing mapped is taken as zeros: `take_split` lists it
    /// apart from the pages to copy.
    #[test]
    fn unmapped_pages_are_taken_apart() {
        // SAFETY: a fresh write-watched reservation of two pages, the first
        // committed; freed below.
        let p = unsafe {
            let p = VirtualAlloc(
                std::ptr::null(),
                2 * PAGE,
                MEM_RESERVE | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            ) as usize;
            assert_ne!(p, 0);
            assert_ne!(
                VirtualAlloc(p as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize,
                0
            );
            p
        };
        let t = track(p, 2 * PAGE, true).expect("tracked");
        assert_eq!(
            t.take_split(p, p + 2 * PAGE),
            (vec![(p, p + PAGE)], vec![(p + PAGE, p + 2 * PAGE)])
        );
        assert!(t.take(p, p + 2 * PAGE).is_empty(), "both taken");
        drop(t);
        free(p);
    }

    /// A page only partly in the range asked is copied in part and stays
    /// changed; edge pages count whole when the tracked part is covered.
    #[test]
    fn partial_pages_stay_changed() {
        let p = pool(3);
        let t = track(p + 100, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take(p + 100, p + PAGE + 10), [(p + 100, p + PAGE + 10)]);
        assert!(!t.changed(p / PAGE) && t.changed(p / PAGE + 1));
        assert!(!t.clean(), "a page taken in part stays changed");
        assert_eq!(t.take(p, p + 3 * PAGE), [(p + PAGE, p + 2 * PAGE + 100)]);
        assert!(t.take(p, p + 3 * PAGE).is_empty());
        assert!(t.clean());
        drop(t);
        free(p);
    }

    #[test]
    fn batched_partial_ranges_match_sequential_takes() {
        let p = pool(3);
        let ranges = [
            (p + 100, p + PAGE + 10),
            (p + PAGE + 20, p + 2 * PAGE),
            (p + PAGE, p + 3 * PAGE),
            (p, p),
            (p, p + 3 * PAGE),
        ];
        let sequential = track(p, 3 * PAGE, true).expect("tracked");
        let expected: Vec<_> = ranges
            .iter()
            .map(|&(a, b)| sequential.take_split(a, b))
            .collect();
        drop(sequential);
        let batched = track(p, 3 * PAGE, true).expect("tracked");
        assert_eq!(batched.take_split_many(&ranges), expected);
        assert!(
            batched.clean(),
            "the final range takes the remaining partial page"
        );
        drop(batched);
        free(p);
    }

    #[test]
    fn a_later_whole_range_guards_its_alias_after_a_partial_take() {
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};

        let (a, b) = twin_views(2);
        let tracked = track(a, 2 * PAGE, true).expect("views are tracked");
        let ranges = [
            (a + PAGE / 2, a + PAGE),
            (a + PAGE, a + 2 * PAGE),
            (a, a + PAGE),
        ];
        assert_eq!(
            tracked.take_split_many(&ranges),
            ranges.map(|range| (vec![range], vec![])),
        );
        assert!(tracked.clean());
        // SAFETY: write through the second view of the first tracked page.
        unsafe { (b as *mut u8).write_volatile(1) };
        assert_eq!(tracked.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
        drop(tracked);
        for view in [a, b] {
            let unmapping = title_memory_unmapping(view, 2 * PAGE);
            // SAFETY: these views belong to the fixture and the tracker is gone.
            let unmapped = unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
            assert_ne!(unmapped, 0);
            drop(unmapping);
        }
    }

    /// `TARPON_GUARD_FAST` (with its shadow check): two copies on one
    /// guard page. The first take guards it (a pass); the second copy then
    /// commits it without the guard lock (no pass), the shadow check agreeing.
    /// A title write opens the page: neither copy's take is fast then, the
    /// first guards it again, and the second commits fast again.
    #[test]
    fn a_page_guarded_already_is_committed_without_the_guard_lock() {
        use crate::guard_fast::{Count, counted};
        crate::guard_fast::set_for_test(Some(true));
        let p = pool(1);
        let half = PAGE / 2;
        let a = track(p, half, true).expect("pool memory is tracked");
        let b = track(p + half, half, true).expect("pool memory is tracked");
        let passes = || PASSES.with(std::cell::Cell::get);
        let (fast, disagreed) = (counted(Count::Fast), counted(Count::Disagreed));
        PASSES.with(|n| n.set(0));
        assert_eq!(a.take_split(p, p + half), (vec![(p, p + half)], Vec::new()));
        assert_eq!(passes(), 1, "the first copy guards the page");
        assert_eq!(
            b.take_split(p + half, p + PAGE),
            (vec![(p + half, p + PAGE)], Vec::new())
        );
        assert_eq!(passes(), 1, "the second commits it without a pass");
        assert_eq!(counted(Count::Fast), fast + 1);
        assert!(a.clean() && b.clean());
        // SAFETY: a byte of our pool (the guarded page faults into the handler).
        unsafe { ((p + 8) as *mut u8).write_volatile(1) };
        assert!(!a.clean() && !b.clean());
        assert_eq!(
            crate::guard_fast::word(p / PAGE) & crate::guard_fast::READY,
            0,
            "the fault cleared READY"
        );
        assert_eq!(
            b.take_split(p + half, p + PAGE),
            (vec![(p + half, p + PAGE)], Vec::new())
        );
        assert_eq!(
            passes(),
            2,
            "not READY: the locked way, which guards it again"
        );
        assert_eq!(a.take_split(p, p + half), (vec![(p, p + half)], Vec::new()));
        assert_eq!(passes(), 2, "READY again: fast");
        assert_eq!(counted(Count::Fast), fast + 2);
        assert_eq!(
            counted(Count::Disagreed),
            disagreed,
            "the locked pass agrees each time"
        );
        drop((a, b));
        free(p);
        crate::guard_fast::set_for_test(None);
    }

    /// `TARPON_GUARD_FAST`: a fault taken by the guard lock's holder opens
    /// the page at once (`open_under_lock`), but `READY` is cleared only when
    /// the holder drains it. Inside that window a second copy commits the page
    /// without the lock and copies it; the holder writes again, then drains.
    /// The drain marks the page changed in every copy after that fast commit,
    /// so both copies read it again, and the commit after the drain goes the
    /// locked way. Thread counts only (`PASSES`): the global ones are shared.
    #[test]
    fn a_fast_commit_inside_an_under_lock_open_is_read_again_after_the_drain() {
        use crate::guard_fast::{READY, word};
        crate::guard_fast::set_for_test(Some(true));
        let p = pool(1);
        let half = PAGE / 2;
        let a = track(p, half, true).expect("pool memory is tracked");
        let b = track(p + half, half, true).expect("pool memory is tracked");
        let read = |at: usize, len: usize| -> Vec<u8> {
            let mut v = vec![0u8; len];
            // SAFETY: bytes of our pool, readable while guarded.
            unsafe { std::ptr::copy_nonoverlapping(at as *const u8, v.as_mut_ptr(), len) };
            v
        };
        let passes = || PASSES.with(std::cell::Cell::get);
        PASSES.with(|n| n.set(0));
        assert_eq!(a.take_split(p, p + half), (vec![(p, p + half)], Vec::new()));
        assert_eq!(passes(), 1, "the first copy guards the page");
        assert!(
            a.clean() && !b.clean(),
            "the second copy has not taken its half yet"
        );
        assert_ne!(word(p / PAGE) & READY, 0, "guarded and quiet: READY");

        let g = guards();
        // SAFETY: a byte of the second copy's half; the holder faults on it.
        unsafe { ((p + half + 8) as *mut u8).write_volatile(1) };
        assert_ne!(
            word(p / PAGE) & READY,
            0,
            "the window: open, and READY until the drain"
        );
        let (tx, rx) = std::sync::mpsc::channel();
        let b_ref = &b;
        let (runs, in_window, passes_there, clean_there) = std::thread::scope(|s| {
            let second = s.spawn(move || {
                // The shadow check would wait for the holder's guard lock
                // after the fast commit: off on this thread.
                crate::guard_fast::set_for_test(Some(true));
                crate::guard_fast::set_shadow_for_test(Some(false));
                let runs = b_ref.take_split(p + half, p + PAGE);
                let copy = read(p + half, half);
                let done = (runs, PASSES.with(std::cell::Cell::get), b_ref.clean());
                let _ = tx.send(copy);
                crate::guard_fast::set_shadow_for_test(None);
                crate::guard_fast::set_for_test(None);
                done
            });
            // A take that went for the guard lock would wait for this holder.
            let in_window = rx.recv_timeout(std::time::Duration::from_secs(10));
            // SAFETY: the same half, open since the fault: the holder writes again.
            unsafe { ((p + half + 16) as *mut u8).write_volatile(2) };
            drop(g);
            let (runs, passes_there, clean_there) = second.join().expect("the second copy's take");
            (runs, in_window, passes_there, clean_there)
        });
        let shadow_b =
            in_window.expect("the second copy committed inside the window without the guard lock");
        assert_eq!(runs, (vec![(p + half, p + PAGE)], Vec::new()));
        assert_eq!(
            passes_there, 0,
            "committed fast: no pass on the second copy's thread"
        );
        assert!(
            clean_there,
            "the fast commit cleared the second copy's change"
        );
        assert_ne!(
            shadow_b,
            read(p + half, half),
            "its copy misses the holder's second write"
        );

        assert_eq!(word(p / PAGE) & READY, 0, "the drain cleared READY");
        assert!(
            !a.clean() && !b.clean(),
            "the drain marked the page changed in both copies after the fast commit"
        );
        assert_eq!(
            b.take_split(p + half, p + PAGE),
            (vec![(p + half, p + PAGE)], Vec::new())
        );
        assert_eq!(
            passes(),
            2,
            "not READY: the commit after the drain goes the locked way"
        );
        let shadow_b = read(p + half, half);
        assert_eq!(a.take_split(p, p + half), (vec![(p, p + half)], Vec::new()));
        assert_eq!(
            passes(),
            2,
            "guarded again by that pass: the first copy commits fast"
        );
        let shadow_a = read(p, half);
        assert!(a.clean() && b.clean());
        assert_eq!(
            (shadow_a, shadow_b),
            (read(p, half), read(p + half, half)),
            "both copies equal memory"
        );
        assert_eq!(
            read(p + half + 8, 9),
            [1, 0, 0, 0, 0, 0, 0, 0, 2],
            "with both of the holder's writes"
        );
        drop((a, b));
        free(p);
        crate::guard_fast::set_for_test(None);
    }

    /// `TARPON_HITCH_FIX`: pages guarded ahead stay changed, the takes
    /// that follow return the same runs with no protect call of their own,
    /// and a write between the guard and the take is still seen.
    #[test]
    fn guarded_ahead_pages_are_taken_without_a_protect_and_writes_count() {
        let p = pool(4);
        let a = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + 2 * PAGE, 2 * PAGE, true).expect("pool memory is tracked");
        let mut pages = Vec::new();
        a.whole_changed(p, p + 2 * PAGE, &mut pages);
        b.whole_changed(p + 2 * PAGE, p + 4 * PAGE, &mut pages);
        assert_eq!(pages, (p / PAGE..p / PAGE + 4).collect::<Vec<_>>());
        PROTECTS.with(|n| n.set(0));
        guard_ahead(&pages);
        assert_eq!(PROTECTS.with(std::cell::Cell::get), 1, "one run, one call");
        assert!(!a.clean() && !b.clean(), "guarding ahead commits nothing");
        // SAFETY: a byte of our pool; the guarded page faults into the
        // handler, which opens it and marks it changed again.
        unsafe { ((p + 3 * PAGE + 8) as *mut u8).write_volatile(7) };
        PROTECTS.with(|n| n.set(0));
        assert_eq!(
            a.take_split(p, p + 2 * PAGE),
            (vec![(p, p + 2 * PAGE)], Vec::new())
        );
        assert_eq!(PROTECTS.with(std::cell::Cell::get), 0, "already guarded");
        assert!(a.clean());
        assert_eq!(
            b.take_split(p + 2 * PAGE, p + 4 * PAGE).0,
            vec![(p + 2 * PAGE, p + 4 * PAGE)]
        );
        assert!(b.clean());
        drop((a, b));
        free(p);
    }

    #[test]
    fn take_split_many_batches_contiguous_ranges_into_one_protect() {
        let p = pool(8);
        let tracked = track(p, 8 * PAGE, true).expect("pool memory is tracked");
        let ranges: Vec<(usize, usize)> =
            (0..8).map(|i| (p + i * PAGE, p + (i + 1) * PAGE)).collect();
        PROTECTS.with(|n| n.set(0));
        let got = tracked.take_split_many(&ranges);
        assert_eq!(
            got,
            ranges
                .iter()
                .map(|&(a, b)| (vec![(a, b)], Vec::new()))
                .collect::<Vec<_>>(),
        );
        assert!(tracked.clean());
        assert_eq!(PROTECTS.with(std::cell::Cell::get), 1);
        drop(tracked);
        free(p);
    }

    /// Pages of the ranges armed keep their bytes from before the first
    /// write after they were taken, whichever overlapping ranges armed
    /// them; a page unarmed keeps none until it is armed again, and none
    /// does once the tracker is disarmed.
    #[test]
    fn armed_ranges_keep_their_pages_bytes_from_before_the_first_write() {
        let p = pool(4);
        let t = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let all = || t.take(p, p + 4 * PAGE);
        // SAFETY: (every write below) a byte of our pool; a guarded page
        // faults into the handler, which saves it first where it is armed.
        let write = |page: usize, value: u8| unsafe {
            ((p + page * PAGE + 8) as *mut u8).write_volatile(value)
        };
        let saved = |page: usize| t.saved(p / PAGE + page).map(|bytes| bytes[8]);
        all();
        write(0, 1);
        assert_eq!(saved(0), None, "nothing armed yet");
        all();
        // Bytes 100 of page 0 to 1 of page 2: pages 0 to 2, page 3 not.
        t.arm(p + 100, p + 2 * PAGE + 1);
        t.arm(p + PAGE, p + 2 * PAGE);
        t.arm(p + PAGE + 5, p + 2 * PAGE + 1);
        t.unarm(p / PAGE + 1);
        for page in 0..4 {
            write(page, 2);
        }
        assert_eq!(
            [saved(0), saved(1), saved(2), saved(3)],
            [Some(1), None, Some(0), None]
        );
        assert_eq!(saved(0), None, "handed out once");
        all();
        // Armed again by a range holding it.
        t.arm(p + PAGE, p + 2 * PAGE);
        write(1, 3);
        write(1, 4);
        assert_eq!(saved(1), Some(2), "from before the first write");
        t.disarm();
        all();
        write(2, 5);
        assert_eq!(saved(2), None, "disarmed");
        drop(t);
        free(p);
    }

    /// Runs armed that touch or overlap merge into one, so a page's check
    /// stays a search however many sub-ranges are armed; pages unarmed in
    /// them stay unarmed until a range holding them is armed again.
    #[test]
    fn adjacent_and_overlapping_armed_runs_coalesce() {
        use crate::pipeland::owners::Runs as Saved;
        let mut s = Saved::default();
        // Adjacent: [2k, 2k + 2) end to end, in order and out of it.
        for k in 0..200 {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        let mut s = Saved::default();
        for k in (0..200).rev() {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        // Overlapping, nested and disjoint.
        let mut s = Saved::default();
        s.arm(10, 20);
        s.arm(15, 25);
        assert_eq!(s.armed, [(10, 25)]);
        s.arm(12, 14);
        assert_eq!(s.armed, [(10, 25)], "nested");
        s.arm(40, 50);
        s.arm(0, 5);
        assert_eq!(s.armed, [(0, 5), (10, 25), (40, 50)], "disjoint, sorted");
        s.arm(5, 10);
        assert_eq!(s.armed, [(0, 25), (40, 50)], "touching both sides");
        s.arm(30, 35);
        s.arm(20, 45);
        assert_eq!(s.armed, [(0, 50)], "spanning several");
        s.arm(60, 70);
        s.arm(55, 55);
        assert_eq!(s.armed, [(0, 50), (60, 70)], "an empty run arms nothing");
        assert!(s.armed(0) && s.armed(49) && !s.armed(50) && !s.armed(59));
        assert!(s.armed(60) && s.armed(69) && !s.armed(70) && !s.armed(1000));
        // Unarmed pages stay out of a merged run until armed again.
        s.unarmed.insert(45);
        s.unarmed.insert(65);
        s.arm(50, 60);
        assert_eq!(s.armed, [(0, 70)]);
        assert!(!s.armed(45) && !s.armed(65) && s.armed(55));
        s.arm(44, 46);
        assert!(s.armed(45) && !s.armed(65));
        s.arm(0, 70);
        assert!(s.armed(65) && s.unarmed.is_empty());
    }

    /// Plain committed memory (the C heap) is not tracked; reserved memory
    /// is, reads as taken, and changes when the runtime maps it.
    #[test]
    fn heap_memory_is_not_tracked_and_placeholders_wait_for_mappings() {
        let plain = vec![0u8; 2 * PAGE];
        assert!(track(plain.as_ptr() as usize, plain.len(), true).is_none());
        // SAFETY: a reservation of ours, freed below.
        let r = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) }
            as usize;
        assert_ne!(r, 0);
        let t = track(r, 2 * PAGE, true).expect("reserved memory is tracked");
        assert_eq!(t.take(r, r + 2 * PAGE).len(), 1, "copied once (as zeros)");
        assert!(t.take(r, r + 2 * PAGE).is_empty());
        title_memory_remapped(r, PAGE);
        assert_eq!(t.take(r, r + 2 * PAGE), [(r, r + PAGE)]);
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(r as *mut _, 0, MEM_RELEASE) };
    }

    /// Memory the title commits after a tracker took it while reserved
    /// (read as zeros, unguardable) is written unseen: the first take after
    /// the commit finds nothing. With `TARPON_COMMIT_SEEN` the commit counts
    /// as a mapping and the take copies the pages; a commit elsewhere costs
    /// the tracker nothing.
    #[test]
    fn a_commit_over_pages_taken_unmapped_is_seen_only_with_the_switch() {
        use windows_sys::Win32::System::Memory::MEM_COMMIT;
        for on in [false, true] {
            COMMIT_SEEN_TEST.with(|c| c.set(Some(on)));
            // SAFETY: a reservation of ours, freed below.
            let r = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) }
                as usize;
            assert_ne!(r, 0);
            let t = track(r, 4 * PAGE, true).expect("reserved memory is tracked");
            assert_eq!(t.take(r, r + 4 * PAGE).len(), 1, "copied once (as zeros)");
            assert!(t.take(r, r + 4 * PAGE).is_empty());
            // Another range committing elsewhere changes nothing here.
            title_memory_committed_seen(r + 64 * PAGE, PAGE);
            assert!(t.take(r, r + 4 * PAGE).is_empty());
            // The title commits the second and third pages and writes them.
            // SAFETY: inside our reservation.
            let p = unsafe {
                VirtualAlloc((r + PAGE) as *const _, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE)
            };
            assert_eq!(p as usize, r + PAGE);
            title_memory_committed_seen(r + PAGE, 2 * PAGE);
            // SAFETY: committed above.
            unsafe { ((r + PAGE + 100) as *mut u8).write_volatile(7) };
            let taken = t.take(r, r + 4 * PAGE);
            if on {
                assert_eq!(taken, [(r + PAGE, r + 3 * PAGE)], "the commit is a mapping");
                // Guarded now: the next write is seen as any other.
                // SAFETY: committed above.
                unsafe { ((r + PAGE + 200) as *mut u8).write_volatile(8) };
                let again = t.take(r, r + 4 * PAGE);
                assert!(
                    again.first().is_some_and(|&(a, _)| a == r + PAGE),
                    "{again:?}"
                );
            } else {
                assert!(taken.is_empty(), "the write went unseen: {taken:?}");
            }
            drop(t);
            // SAFETY: our reservation.
            unsafe { VirtualFree(r as *mut _, 0, MEM_RELEASE) };
            COMMIT_SEEN_TEST.with(|c| c.set(None));
        }
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as changed.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * PAGE) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        assert_ne!(view, 0);
        assert!(
            track(view, 2 * PAGE, false).is_none(),
            "views only where asked"
        );
        let t = track(view, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + 2 * PAGE)]); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        let write = writing(view + 100, 13);
        // A tracker taking the page meanwhile leaves it open.
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        assert!(read(&mut file));
        drop(write);
        assert_eq!(
            // SAFETY: the bytes just read.
            unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) },
            b"from the disk"
        );
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        drop(t);
        // As the runtime does before it unmaps: the guards let go of the
        // view's pages. Dropping the tracker opens a page only when nothing
        // else holds it; otherwise the pages stayed in the guard set after
        // the unmap, and memory a test running at the same time was given
        // there counted as guarded already, so its writes went unseen (#31).
        title_memory_remapped(view, 2 * PAGE);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// `pages` pages of a fresh pagefile section mapped twice (as the
    /// title's pool view and tiled heap show the same physical pages),
    /// reported as the runtime does when it maps them.
    pub(crate) fn twin_views(pages: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, MapViewOfFile3};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let len = pages * PAGE;
        // SAFETY: a pagefile section mapped read-write twice; the test
        // keeps both views.
        let (a, b) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            // Both below 2^40 (see `pool`).
            let map = || {
                let mut requirements = below_2_40();
                let mut parameter = address_parameter(&mut requirements);
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    std::ptr::null(),
                    0,
                    len,
                    0,
                    PAGE_READWRITE,
                    &mut parameter,
                    1,
                )
                .Value as usize
            };
            (map(), map())
        };
        assert!(a != 0 && b != 0);
        for k in (0..len).step_by(PAGE) {
            title_memory_aliased(b + k, &[a + k]);
        }
        (a, b)
    }

    thread_local! {
        /// `VirtualProtect` calls this thread made in `protect`.
        pub(super) static PROTECTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        /// Guard passes ([`super::protect_with_aliases`] calls with pages).
        pub(super) static PASSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// `single` views of one page each side by side, as the runtime's page
    /// mappings make them, then one view of `single` pages: the address of
    /// the first, and of the long one.
    fn views_side_by_side(single: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let len = 2 * single * PAGE;
        // SAFETY: a pagefile section and a placeholder of our own, split
        // and filled with views of the section; the test keeps them.
        unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let base = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(base, 0);
            let map = |at: usize, offset: usize, n: usize| {
                VirtualFree(
                    at as *mut _,
                    n * PAGE,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    at as *const _,
                    offset as u64,
                    n * PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, at);
            };
            for k in 0..single {
                map(base + k * PAGE, k * PAGE, 1);
            }
            let long = base + single * PAGE;
            map(long, single * PAGE, single);
            (base, long)
        }
    }

    /// Guarding pages of separate views takes one call per view, not a
    /// call over all of them that fails first and then one per page.
    #[test]
    fn takes_guard_one_view_per_call() {
        let calls = || PROTECTS.with(std::cell::Cell::get);
        // Four one-page views and a four-page view, taken together.
        let (base, _) = views_side_by_side(4);
        let t = track(base, 8 * PAGE, true).expect("views are tracked");
        let before = calls();
        assert_eq!(t.take(base, base + 8 * PAGE), [(base, base + 8 * PAGE)]);
        assert_eq!(calls() - before, 5);
        assert!((0..8).all(|k| read_only(base + k * PAGE)));
        drop(t);
        // Each kind alone, written after: the guards catch it.
        let (base, long) = views_side_by_side(4);
        for (at, want) in [(base, 4), (long, 1)] {
            let t = track(at, 4 * PAGE, true).expect("views are tracked");
            let before = calls();
            assert_eq!(t.take(at, at + 4 * PAGE), [(at, at + 4 * PAGE)]);
            assert_eq!(calls() - before, want, "calls for the views at {at:#x}");
            for k in 0..4 {
                assert!(read_only(at + k * PAGE), "page {k} at {at:#x} guarded");
            }
            // Guarded, they mark the tracker when written.
            // SAFETY: a page of the views; the handler opens it.
            unsafe { ((at + 2 * PAGE + 8) as *mut u8).write_volatile(1) };
            assert!(t.changed(at / PAGE + 2));
            assert!(!t.changed(at / PAGE + 1));
        }
    }

    /// A write through another mapping of the same pages marks the tracker
    /// (the guard there faults, the runtime says where else it is mapped);
    /// so does a write the runtime reports at the other mapping.
    #[test]
    fn writes_through_another_mapping_mark_the_tracker() {
        let (a, b) = twin_views(2);
        let t = track(a, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        // SAFETY: the second view of the pages, guarded by the take.
        unsafe { ((b + PAGE + 4) as *mut u32).write_volatile(7) };
        assert!(
            read_only(a + PAGE),
            "marked, still guarded: no call to guard it again"
        );
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        // SAFETY: the tracked view, which shows the write.
        assert_eq!(unsafe { ((a + PAGE + 4) as *const u32).read_volatile() }, 7);
        drop(writing(b, 8));
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + 2 * PAGE).is_empty());
        // A third mapping made later starts guarded, so its writes count.
        let (c, _) = twin_views(1);
        title_memory_aliased(c, &[a]);
        // SAFETY: a view of ours (another section: only the tracking
        // takes it for `a`'s pages here).
        unsafe { (c as *mut u32).write_volatile(1) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
    }

    /// Pages are reported aliased while the runtime says they are shown
    /// twice, and not after either mapping changes.
    #[test]
    fn aliased_pages_are_found_by_range() {
        let (a, b) = twin_views(3);
        assert!(
            aliased(a, 1) && aliased(b + 2 * PAGE + 5, 10),
            "either view, any byte"
        );
        assert!(aliased(a + PAGE - 1, 2), "a range that reaches a page");
        assert!(!aliased(a, 0), "no bytes");
        let plain = pool(1);
        assert!(!aliased(plain, PAGE));
        free(plain);
        // One page shown once only again: its link goes, the others stay.
        title_memory_remapped(b + PAGE, PAGE);
        assert!(!aliased(a + PAGE, PAGE) && !aliased(b + PAGE, PAGE));
        assert!(aliased(a, PAGE) && aliased(b + 2 * PAGE, PAGE));
        assert!(aliased(a, usize::MAX), "no overflow");
    }

    /// A tracker of one mapping going away leaves the guard its page shares
    /// with a tracker of another mapping, so a write there still counts (it
    /// was opened, and the pages it went unseen in stayed clean).
    #[test]
    fn a_tracker_dropped_on_one_mapping_leaves_the_other_guarded() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        let u = track(b, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert_eq!(u.take(b, b + PAGE), [(b, b + PAGE)]);
        drop(u);
        // SAFETY: the second view, guarded for `t`'s page too.
        unsafe { ((b + 4) as *mut u32).write_volatile(7) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
    }

    /// A retake has every copy of the memory, and of its other mappings,
    /// take it again, and leaves it guarded: a later write still counts.
    #[test]
    fn a_retake_marks_the_copies_and_keeps_the_guard() {
        use windows_sys::Win32::System::Memory::{
            MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery,
        };
        let protection = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        let (a, b) = twin_views(2);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track_copy(b, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        retake(a + PAGE + 16, 32);
        // Marked in both copies, the second mapping's too, still guarded.
        assert!(!t.clean() && !u.clean());
        assert!(t.changed((a + PAGE) / PAGE) && u.changed((b + PAGE) / PAGE));
        assert!(!t.changed(a / PAGE));
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        assert_eq!(protection(b + PAGE), PAGE_READONLY);
        // Taken again (the copies re-copy that page), then guarded and clean.
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        // SAFETY: the second view, guarded all along.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        // A retake while marked and guarded, then a drop: nothing breaks.
        retake(a, 2 * PAGE);
        drop(u);
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert!(t.clean());
    }

    /// A retake marks host buffer copies holding the memory, not other
    /// trackers of it (a texture's staging): shaders' writes reach only the
    /// copies. A title write still marks both.
    #[test]
    fn a_retake_marks_buffer_copies_alone() {
        let p = pool(2);
        let copy = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        let texture = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert_eq!(texture.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        retake(p + PAGE, 16);
        assert!(copy.changed(p / PAGE + 1), "the copy takes it again");
        assert!(
            !texture.changed(p / PAGE + 1) && texture.clean(),
            "the texture's tracker is left alone"
        );
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: a page of our pool, guarded: the handler opens it.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(
            copy.changed(p / PAGE + 1) && texture.changed(p / PAGE + 1),
            "a title write marks both"
        );
    }

    /// A write under way on another mapping of a page keeps the page open
    /// there, so taking the page (or marking it taken) through its tracked
    /// mapping must leave it changed and keep what was saved of it; aliasing
    /// a busy mapping to a guarded one must mark the guarded page changed.
    #[test]
    fn a_busy_alias_leaves_the_page_changed_and_keeps_saved_bytes() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        t.arm(a, a + PAGE);
        let write = writing(b, 16);
        assert!(t.changed(a / PAGE));
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.changed(a / PAGE), "take must leave the page changed");
        t.taken(&[a / PAGE]);
        assert!(t.changed(a / PAGE), "taken must leave the page changed");
        // SAFETY: the second view of the page, kept open by `write`.
        unsafe { (b as *mut u32).write_volatile(0x1234) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        drop(write);
        let saved = t.saved(a / PAGE).expect("saved bytes survive");
        assert_eq!(&saved[..4], &[0, 0, 0, 0]);
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + PAGE).is_empty(), "taken once the write ended");
        let (c, _) = twin_views(1);
        let busy_c = writing(c, 16);
        title_memory_aliased(c, &[a]);
        assert!(
            t.changed(a / PAGE),
            "aliasing a busy page marks the tracked one"
        );
        drop(busy_c);
    }

    /// Memory given up while a tracker holds it guarded (a pool page
    /// decommitted here; the title frees and allocates its pools again,
    /// which no one tells the guards of) is guarded when it comes back: the
    /// guard goes with it, and a take while it goes leaves it unguarded. A
    /// guard set that still named the page would skip it as guarded already,
    /// and the new memory's writes would go unseen.
    #[test]
    fn memory_given_up_under_a_guard_is_guarded_when_it_comes_back() {
        use windows_sys::Win32::System::Memory::MEM_DECOMMIT;
        let p = pool(2);
        let page = p + PAGE;
        let t = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert!(read_only(page));
        let going = title_memory_unmapping(page, PAGE);
        assert!(writable(page), "given up: no guard while it goes");
        assert_eq!(
            t.take(p, p + 2 * PAGE),
            [(page, p + 2 * PAGE)],
            "changed, and taken"
        );
        assert!(writable(page), "a take while it goes guards nothing");
        // SAFETY: the second page of our pool; the reservation stays.
        let freed = unsafe { VirtualFree(page as *mut _, PAGE, MEM_DECOMMIT) };
        assert_ne!(freed, 0);
        drop(going);
        // SAFETY: the same page of our reservation, committed again.
        let back =
            unsafe { VirtualAlloc(page as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_eq!(back, page);
        assert_eq!(t.take(p, p + 2 * PAGE), [(page, p + 2 * PAGE)]);
        assert!(read_only(page), "the memory that came back is guarded");
        // SAFETY: a byte of the page, guarded: the handler opens it.
        unsafe { ((page + 8) as *mut u8).write_volatile(1) };
        assert!(t.changed(page / PAGE), "and its writes are seen");
        drop(t);
        free(p);
    }

    /// With length 0, the whole allocation at the address goes (as
    /// `VirtualFree` with `MEM_RELEASE` frees it).
    #[test]
    fn unmapping_with_no_length_takes_the_whole_allocation() {
        let p = pool(3);
        let t = track(p, 3 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p, p + 3 * PAGE), [(p, p + 3 * PAGE)]);
        let going = title_memory_unmapping(p, 0);
        assert!((0..3).all(|k| writable(p + k * PAGE)));
        assert_eq!(t.take(p, p + 3 * PAGE), [(p, p + 3 * PAGE)]);
        drop(going);
        drop(t);
        free(p);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        drop(writing(top, PAGE));
        title_memory_remapped(top, usize::MAX);
    }

    /// `Tracked::taken` must never guard pages outside the tracker's runtime
    /// pages (such as plain committed memory inside a wider shadow window).
    #[test]
    fn taken_never_guards_untracked_pages() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualQuery,
        };
        // SAFETY: plain reservation and commit of our own memory.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) }
            as usize;
        assert_ne!(base, 0);
        assert!(
            // SAFETY: inside our reservation.
            !unsafe {
                VirtualAlloc(
                    (base + 2 * PAGE) as *const _,
                    2 * PAGE,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            }
            .is_null()
        );
        let t = track(base, 4 * PAGE, true).expect("reserved memory counts as runtime memory");
        assert!(!t.is_untracked(base / PAGE) && !t.is_untracked(base / PAGE + 1));
        assert!(t.is_untracked(base / PAGE + 2) && t.is_untracked(base / PAGE + 3));
        let _ = t.take(base, base + 4 * PAGE);
        t.taken(&[base / PAGE + 2, base / PAGE + 3]);
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery((base + 2 * PAGE) as *const _, &mut info, size_of_val(&info)) };
        assert_eq!(
            info.Protect, PAGE_READWRITE,
            "untracked plain memory must stay writable"
        );
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    /// A contiguous run inside one write-watched pool is checked with a single
    /// `GetWriteWatch` range probe instead of one per page (#460), and a run
    /// crossing a pool boundary splits in `O(log n)` probes without querying
    /// `VirtualQuery` on the pool.
    #[test]
    fn filter_runtime_pages_batches_watched_runs_and_splits_boundaries() {
        let protected = BTreeSet::new();

        // Single pool of 4096 pages: 1 watched_range call, 0 query_region calls.
        let pages: Vec<usize> = (100..4196).collect();
        let (mut watch_calls, mut query_calls) = (0usize, 0usize);
        let (kept, ends) = filter_runtime_pages(
            &pages,
            &protected,
            |first, count| {
                watch_calls += 1;
                first >= 100 && first + count <= 4196
            },
            |_| {
                query_calls += 1;
                None
            },
        );
        assert_eq!(watch_calls, 1);
        assert_eq!(query_calls, 0);
        assert_eq!(kept, pages);
        assert!(ends.iter().all(|&e| e == 4196));

        // Mixed run: pool A [0..1000), plain private [1000..1500), view [1500..2000).
        let mixed: Vec<usize> = (0..2000).collect();
        let (mut watch_calls, mut query_calls) = (0usize, 0usize);
        let (kept, ends) = filter_runtime_pages(
            &mixed,
            &protected,
            |first, count| {
                watch_calls += 1;
                first < 1000 && first + count <= 1000
            },
            |p| {
                query_calls += 1;
                if (1000..1500).contains(&p) {
                    Some((1000, 1500, false))
                } else if (1500..2000).contains(&p) {
                    Some((1500, 2000, true))
                } else {
                    None
                }
            },
        );
        assert!(
            watch_calls <= 32,
            "expected O(log n) probes, got {watch_calls}"
        );
        assert_eq!(query_calls, 2, "one query per non-pool region");
        let expected: Vec<usize> = (0..1000).chain(1500..2000).collect();
        assert_eq!(kept, expected);
        assert!(ends[..1000].iter().all(|&e| e == 1000));
        assert!(ends[1000..].iter().all(|&e| e == 2000));
    }

    /// When a bulk `VirtualProtect` fails on a run containing uncommitted pages,
    /// `protect_run_pages` skips the rest of each uncommitted `VirtualQuery`
    /// region without calling `VirtualProtect` or `VirtualQuery` on every
    /// unmapped page individually.
    #[test]
    fn protect_run_pages_skips_uncommitted_regions_without_per_page_probes() {
        let run: Vec<usize> = (100..164).collect(); // 64 pages
        let mut protected = BTreeSet::new();
        let mut taken = Vec::new();
        let mut unmapped_pages = Vec::new();
        let (mut protect_calls, mut query_calls) = (0usize, 0usize);

        // Pages 100..110 are committed; 110..164 are one uncommitted reservation.
        protect_run_pages(
            &run,
            &mut protected,
            &mut taken,
            &mut unmapped_pages,
            |from, to| {
                protect_calls += 1;
                to <= 110 && from >= 100
            },
            |page| {
                query_calls += 1;
                (page >= 110).then_some(164)
            },
        );

        // 1 bulk call + 10 committed per-page calls + 1 failing call at 110 = 12.
        assert_eq!(protect_calls, 12);
        assert_eq!(
            query_calls, 1,
            "one VirtualQuery for the whole uncommitted tail"
        );
        assert_eq!(taken, run);
        assert_eq!(protected, (100..110).collect::<BTreeSet<_>>());
        assert_eq!(unmapped_pages, (110..164).collect::<Vec<_>>());
    }

    /// Stale write faults (where another thread already restored `PAGE_READWRITE`
    /// before the fault handler ran, both outside and inside `HOLDING`) must
    /// resume execution and mark tracked pages dirty, while genuinely
    /// non-writable or `PAGE_GUARD` pages must remain unhandled.
    #[test]
    fn stale_write_fault_and_protection_flags_handled_cleanly() {
        use windows_sys::Win32::System::Memory::{
            PAGE_EXECUTE_READWRITE, PAGE_GUARD, PAGE_NOACCESS, PAGE_NOCACHE, PAGE_READONLY,
            VirtualProtect,
        };
        let p = pool(1);
        let t = track(p, PAGE, true).expect("pool memory is tracked");
        assert_eq!(t.take(p, p + PAGE), [(p, p + PAGE)]);
        assert!(read_only(p));
        assert!(!t.changed(p / PAGE));

        // Simulate another thread opening the page before a racing thread
        // enters the fault handler.
        {
            let mut g = guards();
            assert!(g.protected.remove(&(p / PAGE)));
            open_sorted_pages(&mut g, &[p / PAGE]);
        }
        assert!(writable(p));
        assert!(
            handle_write_fault(p + 0x488),
            "stale fault on opened tracked page must resume execution"
        );
        assert!(
            t.changed(p / PAGE),
            "stale fault on tracked page must mark tracker dirty"
        );

        // Stale fault while `HOLDING == true` on an already-writable page must
        // also resume execution and queue the page for marking on lock release.
        assert_eq!(t.take(p, p + PAGE), [(p, p + PAGE)]);
        {
            let mut g = guards();
            assert!(g.protected.remove(&(p / PAGE)));
            open_sorted_pages(&mut g, &[p / PAGE]);
            assert!(
                handle_write_fault(p + 0x488),
                "stale fault under HOLDING on writable page must resume"
            );
        }
        assert!(
            t.changed(p / PAGE),
            "re-entrant stale fault must drain and mark tracker dirty on lock drop"
        );

        // Negative controls: genuinely non-writable pages must stay unhandled.
        // SAFETY: fresh reserved page owned by this test, freed below.
        let unmapped =
            unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(unmapped, 0);
        assert!(!handle_write_fault(unmapped + 16));
        {
            let _g = guards();
            assert!(!handle_write_fault(unmapped + 16));
        }
        assert_ne!(
            // SAFETY: reservation allocated above.
            unsafe { VirtualFree(unmapped as *mut _, 0, MEM_RELEASE) },
            0
        );

        // Protection-flag matrix on a private scratch page.
        // SAFETY: fresh private page owned by this test, freed below.
        let scratch = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(scratch, 0);
        let set_prot = |prot: u32| {
            let mut old = 0;
            // SAFETY: `scratch` is a live committed private page.
            unsafe { VirtualProtect(scratch as *const _, PAGE, prot, &mut old) != 0 }
        };
        assert!(set_prot(PAGE_NOACCESS));
        assert!(!writable(scratch) && !read_only(scratch));
        assert!(!handle_write_fault(scratch + 8));

        assert!(set_prot(PAGE_READONLY));
        assert!(read_only(scratch) && !writable(scratch));
        assert!(!handle_write_fault(scratch + 8));

        if set_prot(PAGE_READWRITE | PAGE_NOCACHE) {
            assert!(writable(scratch));
        }
        assert!(set_prot(PAGE_EXECUTE_READWRITE));
        assert!(writable(scratch));
        assert!(set_prot(PAGE_READWRITE | PAGE_GUARD));
        assert!(!writable(scratch) && !read_only(scratch));
        assert!(set_prot(PAGE_READWRITE));
        // SAFETY: private page allocated above.
        assert_ne!(unsafe { VirtualFree(scratch as *mut _, 0, MEM_RELEASE) }, 0);

        drop(t);
        free(p);
    }

    /// Concurrent writers hammering real hardware faults, `Tracked::take_split`,
    /// and `watch::writing` must never lose a CPU write or re-protect a busy
    /// page while `Writing` is held.
    #[test]
    fn concurrent_writers_take_and_writing_never_lose_updates() {
        use std::sync::atomic::AtomicBool;

        const PAGES: usize = 6;
        let p = pool(PAGES);
        let t = track(p, PAGES * PAGE, true).expect("pool memory is tracked");
        let _ = t.take(p, p + PAGES * PAGE);
        let shadow = Mutex::new(vec![0u8; PAGES * PAGE]);
        let done = AtomicBool::new(false);

        let sync_into_shadow = |shadow: &Mutex<Vec<u8>>| {
            let (copy, zero) = t.take_split(p, p + PAGES * PAGE);
            assert!(zero.is_empty(), "all pool pages are committed");
            if copy.is_empty() {
                return;
            }
            let mut dst = shadow.lock().unwrap_or_else(|e| e.into_inner());
            for (from, to) in copy {
                // SAFETY: `[from, to)` lies inside our live committed pool `p`.
                let src = unsafe { std::slice::from_raw_parts(from as *const u8, to - from) };
                dst[from - p..to - p].copy_from_slice(src);
            }
        };

        std::thread::scope(|s| {
            // Taker continuously re-guards and refreshes the shadow copy.
            let shadow_ref = &shadow;
            let done_ref = &done;
            s.spawn(move || {
                while !done_ref.load(Ordering::Acquire) {
                    sync_into_shadow(shadow_ref);
                    std::thread::yield_now();
                }
            });

            // Kernel-writer continuously opens the last page via `writing` and
            // asserts it stays writable across concurrent `take_split` calls.
            s.spawn(move || {
                let busy_addr = p + (PAGES - 1) * PAGE;
                for iter in 0..80usize {
                    let guard = writing(busy_addr, PAGE);
                    assert!(
                        writable(busy_addr),
                        "busy page must stay writable while Writing is held"
                    );
                    // SAFETY: inside our committed pool; `guard` holds it open.
                    unsafe { ((busy_addr + (iter % 1024)) as *mut u8).write_volatile(iter as u8) };
                    assert!(
                        writable(busy_addr),
                        "concurrent take_split must not re-protect a busy page"
                    );
                    drop(guard);
                    std::thread::yield_now();
                }
            });

            // Three writer threads fault across pages 0..PAGES-1.
            let writers: Vec<_> = (0..3usize)
                .map(|worker| {
                    s.spawn(move || {
                        for iter in 0..150usize {
                            let page_idx = (iter + worker) % (PAGES - 1);
                            let off = (worker * 16 + (iter % 64) * 64) % (PAGE - 8);
                            let addr = p + page_idx * PAGE + off;
                            let val = ((worker as u64 + 1) << 32) | (iter as u64 + 1);
                            // SAFETY: aligned 8-byte slot inside our live pool;
                            // each worker owns disjoint offsets (`worker * 16`).
                            unsafe { (addr as *mut u64).write_volatile(val) };
                        }
                    })
                })
                .collect();

            for w in writers {
                w.join().expect("writer thread panicked");
            }
            done.store(true, Ordering::Release);
        });

        // Final take must observe every write made while concurrent takes ran.
        sync_into_shadow(&shadow);
        let dst = shadow.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `p` is our live committed pool and no writer is running now.
        let live = unsafe { std::slice::from_raw_parts(p as *const u8, PAGES * PAGE) };
        assert_eq!(
            &dst[..],
            live,
            "shadow copy missed at least one concurrent CPU write"
        );

        drop(t);
        free(p);
    }

    /// Stale write faults racing with continuous unlocked re-protection must
    /// never return unhandled.
    #[test]
    fn concurrent_stale_faults_and_reprotect_never_go_unhandled() {
        use std::sync::atomic::AtomicBool;

        let p = pool(2);
        let t = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        let _ = t.take(p, p + 2 * PAGE);
        let done = AtomicBool::new(false);

        std::thread::scope(|s| {
            let t_ref = &t;
            let done_ref = &done;
            s.spawn(move || {
                while !done_ref.load(Ordering::Acquire) {
                    let _ = t_ref.take(p, p + 2 * PAGE);
                    std::thread::yield_now();
                }
            });
            let writers: Vec<_> = (0..3usize)
                .map(|worker| {
                    s.spawn(move || {
                        for iter in 0..150usize {
                            let off = (iter * 64 + worker * 8) % PAGE;
                            // SAFETY: live 2-page pool owned by this test.
                            unsafe { ((p + off) as *mut u8).write_volatile(iter as u8) };
                            assert!(
                                handle_write_fault(p + PAGE + off),
                                "concurrent fault handler on tracked page must never return unhandled"
                            );
                        }
                    })
                })
                .collect();
            for w in writers {
                w.join().expect("writer thread panicked");
            }
            done.store(true, Ordering::Release);
        });

        drop(t);
        free(p);
    }

    /// Copy-back preservation under unlocked guards:
    /// - an armed page written by CPU keeps exact pre-write bytes in `saved()`,
    /// - an unarmed page written by CPU stays `changed()` with no `saved()`,
    /// - `taken()` racing with concurrent CPU writes never leaves a writable
    ///   page invisible (`!changed()`).
    #[test]
    fn concurrent_armed_copy_back_preserves_cpu_writes_and_saved_baselines() {
        use std::sync::atomic::AtomicBool;

        let p = pool(3);
        let t = track_copy(p, 3 * PAGE, true).expect("pool memory is tracked");

        // Seed distinct pre-write bytes on pages 0 and 1, then guard them.
        // SAFETY: live pool pages owned by this test.
        unsafe {
            ((p + 16) as *mut u32).write_volatile(0xAAAA_1111);
            ((p + PAGE + 16) as *mut u32).write_volatile(0xBBBB_2222);
        }
        assert_eq!(t.take(p, p + 3 * PAGE), [(p, p + 3 * PAGE)]);

        // Arm pages 0 and 1, then unarm page 1 (simulating copy-back setup).
        t.arm(p, p + 2 * PAGE);
        t.unarm(p / PAGE + 1);

        // CPU writes both pages while armed/unarmed.
        // SAFETY: live pool pages; handler saves page 0 before opening it.
        unsafe {
            ((p + 16) as *mut u32).write_volatile(0xDEAD_BEEF);
            ((p + PAGE + 16) as *mut u32).write_volatile(0xCAFE_BABE);
        }
        let saved0 = t
            .saved(p / PAGE)
            .expect("armed page must save pre-write bytes");
        assert_eq!(
            u32::from_le_bytes(saved0[16..20].try_into().unwrap()),
            0xAAAA_1111,
            "saved baseline must capture pre-write bytes before PAGE_READWRITE"
        );
        assert!(t.changed(p / PAGE));
        assert!(
            t.saved(p / PAGE + 1).is_none(),
            "unarmed page saves nothing"
        );
        assert!(
            t.changed(p / PAGE + 1),
            "unarmed page written by CPU must stay changed so copy-back keeps CPU bytes"
        );

        // Race `taken()` against a concurrent CPU writer on page 2: a writable
        // page must NEVER be left invisible (`!t.changed()`).
        let page2 = p / PAGE + 2;
        let done = AtomicBool::new(false);
        std::thread::scope(|s| {
            let done_ref = &done;
            s.spawn(move || {
                let mut v = 1u32;
                while !done_ref.load(Ordering::Acquire) {
                    // SAFETY: live pool page owned by this test.
                    unsafe { ((p + 2 * PAGE + 32) as *mut u32).write_volatile(v) };
                    v = v.wrapping_add(1);
                }
            });
            for _ in 0..120 {
                t.taken(&[page2]);
                // Under `GUARDS`, check the fundamental invariant: if page 2 is
                // not guarded (not in `protected`), it MUST be marked changed.
                let g = guards();
                let guarded = g.protected.contains(&page2);
                let dirty = t.changed(page2);
                drop(g);
                assert!(
                    guarded || dirty,
                    "a writable page must never be invisible to Tracked::changed"
                );
            }
            done.store(true, Ordering::Release);
        });

        drop(t);
        free(p);
    }

    /// Concurrent writes through an alias mapping racing with unlocked
    /// `protect_with_aliases` on the primary tracker must never miss an update.
    #[test]
    fn concurrent_alias_writes_and_take_never_miss_updates() {
        use std::sync::atomic::AtomicBool;

        let (a, b) = twin_views(2);
        let t = track(a, 2 * PAGE, true).expect("views are tracked");
        let _ = t.take(a, a + 2 * PAGE);
        let shadow = Mutex::new(vec![0u8; 2 * PAGE]);
        let done = AtomicBool::new(false);

        let sync = |shadow: &Mutex<Vec<u8>>| {
            let runs = t.take(a, a + 2 * PAGE);
            if runs.is_empty() {
                return;
            }
            let mut dst = shadow.lock().unwrap_or_else(|e| e.into_inner());
            for (from, to) in runs {
                // SAFETY: `[from, to)` lies inside our mapped view `a`.
                let src = unsafe { std::slice::from_raw_parts(from as *const u8, to - from) };
                dst[from - a..to - a].copy_from_slice(src);
            }
        };

        std::thread::scope(|s| {
            let shadow_ref = &shadow;
            let done_ref = &done;
            s.spawn(move || {
                while !done_ref.load(Ordering::Acquire) {
                    sync(shadow_ref);
                    std::thread::yield_now();
                }
            });
            for iter in 0..150usize {
                let page_idx = iter % 2;
                let off = (iter * 16) % (PAGE - 8);
                // SAFETY: write through alias view `b`; backed by same section as `a`.
                unsafe {
                    ((b + page_idx * PAGE + off) as *mut u64).write_volatile(iter as u64 + 1)
                };
            }
            done.store(true, Ordering::Release);
        });

        sync(&shadow);
        let dst = shadow.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `a` is our live mapped view and no writer is running now.
        let live = unsafe { std::slice::from_raw_parts(a as *const u8, 2 * PAGE) };
        assert_eq!(
            &dst[..],
            live,
            "shadow copy missed at least one concurrent write through alias view"
        );

        drop(t);
        title_memory_remapped(a, 2 * PAGE);
        title_memory_remapped(b, 2 * PAGE);
    }

    /// The run view says, page by page, what the map says, whatever the
    /// order of changes, and neighbouring pages with the same shifts are one
    /// run.
    #[test]
    fn alias_mirror_runs_follow_random_links_and_removals() {
        fn empty() -> AliasMirror {
            AliasMirror {
                map: BTreeMap::new(),
                chunks: BTreeMap::new(),
                runs: BTreeMap::new(),
            }
        }
        fn check(m: &AliasMirror) {
            let mut from_runs: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
            let mut prev: Option<(usize, &Arc<[isize]>)> = None;
            for (&first, (last, deltas)) in &m.runs {
                assert!(first < *last && !deltas.is_empty());
                if let Some((end, d)) = prev {
                    assert!(first >= end, "runs overlap");
                    assert!(!(first == end && **d == **deltas), "runs not joined");
                }
                prev = Some((*last, deltas));
                for p in first..*last {
                    let mut links: Vec<usize> =
                        deltas.iter().map(|d| (p as isize + d) as usize).collect();
                    links.sort_unstable();
                    from_runs.insert(p, links);
                }
            }
            let mut sorted = m.map.clone();
            for l in sorted.values_mut() {
                l.sort_unstable();
            }
            assert_eq!(from_runs, sorted);
        }
        let mut m = empty();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for step in 0..4000 {
            let x = 1000 + next(60);
            if next(4) == 0 {
                m.remove_page(x);
            } else {
                // Mostly a constant shift (runs), sometimes another address.
                let y = if next(5) == 0 {
                    2000 + next(60)
                } else {
                    x + 5000
                };
                let z = x + 9000;
                m.insert_link(x, y);
                m.insert_link(y, x);
                if next(3) == 0 {
                    m.insert_link(x, z);
                    m.insert_link(z, x);
                }
            }
            if step % 7 == 0 {
                check(&m);
            }
        }
        check(&m);
        for p in 1000..1060 {
            m.remove_page(p);
            check(&m);
        }
    }

    /// The merge of sorted shift lists gives what sorting every range does,
    /// on random maps and footprints (sorted or not).
    #[test]
    fn alias_spans_merge_equals_the_sort_of_every_range() {
        let mut m = AliasMirror {
            map: BTreeMap::new(),
            chunks: BTreeMap::new(),
            runs: BTreeMap::new(),
        };
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for _ in 0..300 {
            let x = 100 + next(400);
            let shift = [7000usize, 9000, 13000][next(3)];
            for z in [x + shift, x + shift * 2].into_iter().take(1 + next(2)) {
                m.insert_link(x, z);
                m.insert_link(z, x);
            }
        }
        let reference = |spans: &[(usize, usize)]| {
            let mut pages: Vec<(usize, usize)> = Vec::new();
            for &(at, to) in spans {
                let (first, last) = (at / PAGE, to.div_ceil(PAGE));
                for p in first..last {
                    pages.extend(m.map.get(&p).into_iter().flatten().map(|&o| (o, o + 1)));
                }
            }
            pages.sort_unstable();
            let mut out: Vec<(usize, usize)> = Vec::new();
            for (f, t) in pages {
                let (f, t) = (f * PAGE, t * PAGE);
                match out.last_mut() {
                    Some(l) if f <= l.1 => l.1 = l.1.max(t),
                    _ => out.push((f, t)),
                }
            }
            out
        };
        for round in 0..400 {
            let mut spans: Vec<(usize, usize)> = (0..1 + next(6))
                .map(|_| {
                    let at = (50 + next(500)) * PAGE + next(PAGE);
                    (at, at + 1 + next(40 * PAGE))
                })
                .collect();
            if round % 2 == 0 {
                spans.sort_unstable();
                let mut joined: Vec<(usize, usize)> = Vec::new();
                for s in spans {
                    match joined.last_mut() {
                        Some(l) if s.0 < l.1 => l.1 = l.1.max(s.1),
                        _ => joined.push(s),
                    }
                }
                spans = joined;
            }
            assert_eq!(alias_spans_in(&m, &spans).0, reference(&spans), "{spans:?}");
        }
    }

    /// `alias_first_meeting_in` answers as expanding the aliases and testing
    /// the ranges does, on random maps (symmetric links) and queries.
    #[test]
    fn alias_first_meeting_matches_the_expanded_aliases() {
        let mut m = AliasMirror {
            map: BTreeMap::new(),
            chunks: BTreeMap::new(),
            runs: BTreeMap::new(),
        };
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for _ in 0..250 {
            let x = 100 + next(400);
            let shift = [7000usize, 9000, 13000][next(3)];
            let len = 1 + next(6);
            for i in 0..len {
                for z in [x + i + shift, x + i + shift * 2]
                    .into_iter()
                    .take(1 + next(2))
                {
                    m.insert_link(x + i, z);
                    m.insert_link(z, x + i);
                }
            }
        }
        let mut hits = 0;
        for _ in 0..3000 {
            let query = |next: &mut dyn FnMut(usize) -> usize| {
                let pool = if next(2) == 0 {
                    50 + next(550)
                } else {
                    6900 + next(14000)
                };
                let at = pool * PAGE + next(PAGE);
                (at, at + 1 + next(8 * PAGE))
            };
            let queries: Vec<(usize, usize)> = (0..1 + next(4)).map(|_| query(&mut next)).collect();
            let mut target: Vec<(usize, usize)> = (0..1 + next(5))
                .map(|_| {
                    let shift = [0usize, 7000, 9000, 13000, 14000, 18000, 26000][next(7)];
                    let at = (50 + next(550) + shift) * PAGE;
                    (at, at + (1 + next(60)) * PAGE)
                })
                .collect();
            target.sort_unstable();
            let mut joined: Vec<(usize, usize)> = Vec::new();
            for t in target {
                match joined.last_mut() {
                    Some(l) if t.0 <= l.1 => l.1 = l.1.max(t.1),
                    _ => joined.push(t),
                }
            }
            let expected = queries.iter().position(|q| {
                let a = alias_spans_in(&m, &[*q]).0;
                a.iter().any(|&(f, t)| {
                    let i = joined.partition_point(|&(_, e)| e <= f);
                    joined.get(i).is_some_and(|&(s, _)| s < t)
                })
            });
            hits += expected.is_some() as usize;
            assert_eq!(
                alias_first_meeting_in(&m, &queries, &joined),
                expected,
                "{queries:?} {joined:?}"
            );
        }
        assert!(
            hits > 100 && hits < 2900,
            "the test must see both answers: {hits}"
        );
    }

    /// Questions to a game-sized mirror (100k runs) cost far less than the
    /// expansion: a batch of small queries and one over every run.
    #[test]
    fn alias_first_meeting_is_fast_with_100k_runs() {
        let mut m = AliasMirror {
            map: BTreeMap::new(),
            chunks: BTreeMap::new(),
            runs: BTreeMap::new(),
        };
        let runs = 100_000usize;
        for i in 0..runs {
            let first = 1000 + i * 4;
            let delta = 10_000_000 + (i * 7919) as isize;
            m.runs.insert(first, (first + 2, Arc::from(vec![delta])));
            *m.chunks.entry(first >> ALIAS_CHUNK_SHIFT).or_insert(0) += 1;
        }
        // 100k target ranges that none of the shifted runs meet.
        let target: Vec<(usize, usize)> = (0..runs)
            .map(|i| ((i * 2 + 1) * PAGE, (i * 2 + 2) * PAGE))
            .collect();
        let small: Vec<(usize, usize)> = (0..1000)
            .map(|i| ((1000 + i * 400) * PAGE, (1002 + i * 400) * PAGE))
            .collect();
        let started = std::time::Instant::now();
        for q in &small {
            assert!(alias_first_meeting_in(&m, std::slice::from_ref(q), &target).is_none());
        }
        let small_took = started.elapsed();
        let started = std::time::Instant::now();
        let all = [(1000 * PAGE, (1000 + runs * 4) * PAGE)];
        assert!(alias_first_meeting_in(&m, &all, &target).is_none());
        let all_took = started.elapsed();
        assert!(
            small_took < std::time::Duration::from_millis(20),
            "1000 small queries: {small_took:?}"
        );
        assert!(
            all_took < std::time::Duration::from_millis(100),
            "one query over 100k runs: {all_took:?}"
        );
    }

    /// A footprint meeting 100k runs, each with a shift of its own, is made
    /// in well under a second (a merge by shifts took 745 ms a frame).
    #[test]
    fn alias_spans_of_many_runs_with_distinct_shifts_is_fast() {
        let mut m = AliasMirror {
            map: BTreeMap::new(),
            chunks: BTreeMap::new(),
            runs: BTreeMap::new(),
        };
        let runs = 100_000usize;
        for i in 0..runs {
            // Runs of 2 pages with a gap, each shifted by its own amount.
            let first = 1000 + i * 4;
            let delta = 10_000_000 + (i * 7919) as isize;
            m.runs.insert(first, (first + 2, Arc::from(vec![delta])));
        }
        let spans = [(1000 * PAGE, (1000 + runs * 4) * PAGE)];
        let started = std::time::Instant::now();
        let (out, met) = alias_spans_in(&m, &spans);
        assert_eq!(met, runs as u64);
        assert!(!out.is_empty());
        assert!(
            started.elapsed() < std::time::Duration::from_secs(2),
            "{} ms for {runs} runs",
            started.elapsed().as_millis()
        );
    }

    #[test]
    fn alias_mirror_chunks_track_insert_gap_and_remap() {
        let mut m = AliasMirror {
            map: BTreeMap::new(),
            chunks: BTreeMap::new(),
            runs: BTreeMap::new(),
        };
        let c0_p0 = 1usize << ALIAS_CHUNK_SHIFT;
        let c0_p2 = c0_p0 + 2;
        let c2_p0 = 3usize << ALIAS_CHUNK_SHIFT;
        m.insert_link(c0_p0, c2_p0);
        m.insert_link(c2_p0, c0_p0);
        m.insert_link(c0_p2, c2_p0 + 2);
        m.insert_link(c2_p0 + 2, c0_p2);
        assert_eq!(m.chunks.get(&(c0_p0 >> ALIAS_CHUNK_SHIFT)), Some(&2));
        assert_eq!(m.chunks.get(&(c2_p0 >> ALIAS_CHUNK_SHIFT)), Some(&2));
        assert!(m.overlaps_chunks(c0_p0, c0_p0 + 1));
        assert!(m.overlaps_chunks(c0_p0 + 1, c0_p2 + 1));
        assert!(!m.overlaps_chunks(
            2usize << ALIAS_CHUNK_SHIFT,
            (2usize << ALIAS_CHUNK_SHIFT) + 4
        ));

        m.remove_page(c0_p0);
        assert_eq!(m.chunks.get(&(c0_p0 >> ALIAS_CHUNK_SHIFT)), Some(&1));
        assert_eq!(m.chunks.get(&(c2_p0 >> ALIAS_CHUNK_SHIFT)), Some(&1));
        assert!(!m.map.contains_key(&c2_p0));

        let a = pool(3);
        let b = pool(3);
        let unrelated = pool(2);
        title_memory_aliased(a, &[b]);
        title_memory_aliased(a + 2 * PAGE, &[b + 2 * PAGE]);

        assert!(aliased(a, PAGE));
        assert!(aliased(b, PAGE));
        assert!(!aliased(a + PAGE, PAGE));
        assert!(!aliased(unrelated, 2 * PAGE));
        assert_eq!(alias_pages(a, PAGE), vec![b / PAGE]);
        assert_eq!(alias_pages(b + 2 * PAGE, PAGE), vec![(a + 2 * PAGE) / PAGE]);
        assert_eq!(alias_links(a, 3 * PAGE).len(), 2);
        // The same pages as byte ranges, consecutive ones joined.
        // Many consecutive pages aliasing consecutive pages are one range
        // (the run view), a page with several links is on its own.
        let (c, d) = (pool(40), pool(40));
        for i in 0..40 {
            title_memory_aliased(c + i * PAGE, &[d + i * PAGE]);
        }
        assert_eq!(alias_spans(c, 40 * PAGE), vec![(d, d + 40 * PAGE)]);
        assert_eq!(
            alias_spans(c + 5 * PAGE, 3 * PAGE),
            vec![(d + 5 * PAGE, d + 8 * PAGE)]
        );
        assert_eq!(
            alias_spans(c + 5 * PAGE + 8, 4),
            vec![(d + 5 * PAGE, d + 6 * PAGE)]
        );
        // The span is what `alias_pages` says, page by page.
        let pages: Vec<usize> = alias_pages(c, 40 * PAGE);
        let mut by_page: Vec<(usize, usize)> =
            pages.iter().map(|p| (p * PAGE, (p + 1) * PAGE)).collect();
        by_page.sort_unstable();
        assert_eq!(by_page.first().copied().map(|f| f.0), Some(d));
        assert_eq!(by_page.len(), 40);
        // A change is seen by the cached view.
        title_memory_remapped(c, 10 * PAGE);
        assert_eq!(
            alias_spans(c, 40 * PAGE),
            vec![(d + 10 * PAGE, d + 40 * PAGE)]
        );
        title_memory_remapped(c, 40 * PAGE);
        title_memory_remapped(d, 40 * PAGE);
        assert!(alias_spans(c, 40 * PAGE).is_empty());
        free(c);
        free(d);
        assert_eq!(alias_spans(a, PAGE), vec![(b, b + PAGE)]);
        assert_eq!(
            alias_spans(a, 3 * PAGE),
            vec![(b, b + PAGE), (b + 2 * PAGE, b + 3 * PAGE)]
        );

        title_memory_remapped(a, PAGE);
        assert!(!aliased(a, PAGE));
        assert!(!aliased(b, PAGE));
        assert!(aliased(a + 2 * PAGE, PAGE));

        title_memory_remapped(a, 3 * PAGE);
        title_memory_remapped(b, 3 * PAGE);
        assert!(!aliased(a + 2 * PAGE, PAGE));
        assert!(alias_pages(a, 3 * PAGE).is_empty());

        free(a);
        free(b);
        free(unrelated);
    }
}

/// Why guarded pages were opened ([`changed`]).
#[derive(Clone, Copy)]
pub(crate) enum Open {
    /// The title wrote a guarded page ([`handle_write_fault`]).
    Fault,
    /// The runtime mapped or unmapped title memory, or an alias could not
    /// be guarded.
    Remap,
    /// Our own write into title memory, which the guards do not see.
    Own(Own),
}

/// Whose write into title memory opens its guards ([`writing`],
/// [`notify_written`]), as the caller tells by [`own_write`]; untold, the
/// runtime's (the title's kernel reads into its memory, DirectStorage).
#[derive(Clone, Copy)]
pub(crate) enum Own {
    /// A kernel read or DirectStorage write (`kernel_will_write`).
    Kernel,
    /// What shaders wrote going back into title memory once a submission
    /// ran (`crate::shadow`'s copy-back and merge).
    CopyBack,
    /// A texture read back into the title's buffer (`crate::list::read_back`).
    ReadBack,
    /// A copy into title memory on the CPU (`crate::host::copy_mapped`).
    CopyMapped,
}

/// Marks the writes into title memory this thread makes until the result
/// drops as `own`'s (`TARPON_GUARD_CAUSES`).
pub(crate) fn own_write(own: Own) -> causes::OwnWrite {
    causes::OwnWrite::new(own)
}

/// [`own_write`] unless a caller up the stack told the cause already (a
/// copy-back that copies through [`crate::host::copy_mapped`] stays a
/// copy-back).
pub(crate) fn own_write_untold(own: Own) -> causes::OwnWrite {
    let told = causes::own();
    causes::OwnWrite::new(if matches!(told, Own::Kernel) {
        own
    } else {
        told
    })
}

/// Guard opens by cause, real protections against pages only counted, and
/// flights, a frame (`TARPON_GUARD_CAUSES=1`). Counting only.
pub(crate) mod causes {
    use super::{Open, Own};
    use std::cell::Cell;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Whether the frame report gives the guard-cause line.
    pub(crate) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("TARPON_GUARD_CAUSES"))
    }

    thread_local! {
        static OWN: Cell<Own> = const { Cell::new(Own::Kernel) };
    }

    /// Restores the thread's earlier [`Own`] when dropped.
    pub(crate) struct OwnWrite(Own);

    impl OwnWrite {
        pub(super) fn new(own: Own) -> Self {
            Self(OWN.with(|c| c.replace(own)))
        }
    }

    impl Drop for OwnWrite {
        fn drop(&mut self) {
            OWN.with(|c| c.set(self.0));
        }
    }

    pub(super) fn own() -> Own {
        OWN.with(Cell::get)
    }

    /// Fault, remap, then each [`Own`].
    const CAUSES: usize = 6;

    fn index(why: Open) -> usize {
        match why {
            Open::Fault => 0,
            Open::Remap => 1,
            Open::Own(o) => 2 + o as usize,
        }
    }

    /// Per cause: calls that opened pages, and pages opened.
    static OPENS: [[AtomicU64; 2]; CAUSES] = [const { [const { AtomicU64::new(0) }; 2] }; CAUSES];
    /// Per [`Own`]: bytes written.
    static OWN_BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    /// Pages asked to be guarded that already were; pages that needed a
    /// protection change; `VirtualProtect` calls that succeeded, the pages
    /// they guarded, and calls that failed.
    static PROTECT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
    static FLIGHTS: AtomicU64 = AtomicU64::new(0);
    /// Guarded pages shaders' writes marked and left guarded
    /// (`TARPON_GPU_WRITES_GUARDED`).
    static KEPT: AtomicU64 = AtomicU64::new(0);

    pub(super) fn opened(why: Open, pages: usize) {
        if pages > 0 {
            let o = &OPENS[index(why)];
            o[0].fetch_add(1, Ordering::Relaxed);
            o[1].fetch_add(pages as u64, Ordering::Relaxed);
        }
    }

    pub(super) fn kept_guarded(pages: usize) {
        KEPT.fetch_add(pages as u64, Ordering::Relaxed);
    }

    pub(super) fn own_bytes(len: usize) {
        OWN_BYTES[own() as usize].fetch_add(len as u64, Ordering::Relaxed);
    }

    pub(super) fn protect_asked(already: usize, changing: usize) {
        PROTECT[0].fetch_add(already as u64, Ordering::Relaxed);
        PROTECT[1].fetch_add(changing as u64, Ordering::Relaxed);
    }

    /// One `VirtualProtect(PAGE_READONLY)`: the pages it guarded, or none
    /// when it failed.
    pub(super) fn protected(pages: Option<usize>) {
        match pages {
            Some(n) => {
                PROTECT[2].fetch_add(1, Ordering::Relaxed);
                PROTECT[3].fetch_add(n as u64, Ordering::Relaxed);
            }
            None => {
                PROTECT[4].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// A flight was launched (`crate::host::flight`).
    pub(crate) fn flight() {
        FLIGHTS.fetch_add(1, Ordering::Relaxed);
    }

    /// Counts per frame.
    struct Taken {
        opens: [[f64; 2]; CAUSES],
        own_mb: [f64; 4],
        protect: [f64; 5],
        flights: f64,
        kept: f64,
    }

    fn take(frames: f64) -> Taken {
        let per = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / frames;
        Taken {
            opens: OPENS.each_ref().map(|o| o.each_ref().map(per)),
            own_mb: OWN_BYTES.each_ref().map(|a| per(a) / f64::from(1u32 << 20)),
            protect: PROTECT.each_ref().map(per),
            flights: per(&FLIGHTS),
            kept: per(&KEPT),
        }
    }

    fn line(t: &Taken) -> String {
        let [fault, remap, kernel, back, read, mapped] = t.opens;
        let [kernel_mb, back_mb, read_mb, mapped_mb] = t.own_mb;
        let [already, changing, calls, pages, failed] = t.protect;
        let per_flight = if t.flights > 0.0 {
            pages / t.flights
        } else {
            0.0
        };
        format!(
            "guard opens per frame (calls, pages): title write faults {:.0}, {:.0}; our copy-back {:.0}, {:.0} \
             ({back_mb:.1} MB written); read-backs {:.0}, {:.0} ({read_mb:.1} MB); CPU copies into title memory \
             {:.0}, {:.0} ({mapped_mb:.1} MB); kernel and DirectStorage writes {:.0}, {:.0} ({kernel_mb:.1} MB); \
             remaps {:.0}, {:.0}; guarding: {already:.0} pages already guarded, {changing:.0} to guard, \
             VirtualProtect {calls:.0} calls for {pages:.0} pages ({failed:.0} failed), {per_flight:.1} pages \
             a flight over {:.1} flights; {:.0} pages shaders wrote left guarded (TARPON_GPU_WRITES_GUARDED)",
            fault[0],
            fault[1],
            back[0],
            back[1],
            read[0],
            read[1],
            mapped[0],
            mapped[1],
            kernel[0],
            kernel[1],
            remap[0],
            remap[1],
            t.flights,
            t.kept,
        )
    }

    /// The frame report's guard-cause line over `frames` frames, or none
    /// when off; the counts are cleared either way.
    pub(crate) fn report(frames: f64) -> Option<String> {
        let t = take(frames.max(1.0));
        on().then(|| line(&t))
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// The line names every cause's calls and pages, the MB of our own
        /// writes, and the pages guarded a flight.
        #[test]
        fn guard_cause_line_names_each_cause_and_the_pages_guarded_a_flight() {
            let mut opens = [[0.0; 2]; CAUSES];
            opens[index(Open::Fault)] = [1230.0, 1230.0];
            opens[index(Open::Own(Own::CopyBack))] = [40.0, 300.0];
            let t = Taken {
                opens,
                own_mb: [0.0, 18.5, 0.0, 0.0],
                protect: [3600.0, 1500.0, 900.0, 1500.0, 0.0],
                flights: 30.0,
                kept: 120.0,
            };
            let l = line(&t);
            assert!(
                l.contains(
                    "title write faults 1230, 1230; our copy-back 40, 300 (18.5 MB written)"
                ),
                "{l}"
            );
            assert!(
                l.contains("3600 pages already guarded, 1500 to guard"),
                "{l}"
            );
            assert!(
                l.contains(
                    "VirtualProtect 900 calls for 1500 pages (0 failed), 50.0 pages a flight"
                ),
                "{l}"
            );
            assert!(l.contains("120 pages shaders wrote left guarded"), "{l}");
        }

        /// A marked write restores the thread's earlier cause.
        #[test]
        fn own_write_restores_the_cause_before_it() {
            assert!(matches!(own(), Own::Kernel));
            {
                let _back = super::super::own_write(Own::CopyBack);
                assert!(matches!(own(), Own::CopyBack));
                {
                    let _read = super::super::own_write(Own::ReadBack);
                    assert!(matches!(own(), Own::ReadBack));
                }
                assert!(matches!(own(), Own::CopyBack));
            }
            assert!(matches!(own(), Own::Kernel));
        }
    }
}
