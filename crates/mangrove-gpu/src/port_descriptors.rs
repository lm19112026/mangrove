//! Descriptor store hooks (`MANGROVE_DESCRIPTOR_STORES=1`, off by default; a
//! port of "renderer port 2" after lobomfz's xmem fork 37bb30f96,
//! `crates/mangrove-gpu/src/port_descriptors.rs`).
//!
//! Grand Theft Auto VI copies descriptor records into its placed
//! shader-visible view heap as bytes, so the heap syncs look for them on
//! the heap's pages: guarded after each take, each first write of a page
//! faults on a title thread (some 110-190 a frame, 4.8-8.7 ms in the
//! handler), and each sync reads and compares every slot of the pages
//! written.
//!
//! With the switch, the title's own writers mark the slots they write in
//! the maps here (`mangrove_loader::descriptor_sites`: its six record stores,
//! its 128-byte table copy, its two `memcpy` calls of tables, and its data
//! and struct writers into the heap's memory), as do the title's `memcpy`,
//! `memmove` and `memset` of the host's C runtime (`mangrove_hle`'s `crt`
//! module), our own calls writing records ([`mark`]) and every write the
//! write tracking hears of on those pages without a fault of the heap's own
//! (stores on pages other trackers guard, other addresses showing the same
//! memory, kernel and DirectStorage writes, mappings, shaders' writes;
//! [`pages_changed`]). The first placed view heap made after every site was
//! patched is adopted: its pages are not watched or guarded, and a heap
//! sync takes the marked slots ([`take`]) instead of the pages written.
//!
//! `MANGROVE_DESCRIPTOR_STORES=count`: as `1`, and the patched writers count
//! their runs for the frame report line.

use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU8, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Mutex, OnceLock, RwLock};

/// Bytes of a view heap's slot.
const SLOT: u64 = 32;

/// Slots a byte of the map of chunks stands for (4 KiB of records).
const CHUNK: usize = 128;

/// Counters of runs of the patched writers (`descriptor_sites::RUNS`): the
/// six record stores, the 128-byte copy, the data writers.
const RUNS: usize = 8;

/// What the patched title code reads (`mangrove_loader::descriptor_sites`'s
/// `MARKS_LEN` bytes): the heap's first byte, its length in bytes (0: none),
/// the map of slots, the map of chunks of [`CHUNK`] slots; whether the
/// patched writers count their runs (`=count`), and those counts.
#[repr(C)]
pub(crate) struct Marks {
    start: AtomicU64,
    len: AtomicU64,
    slots: AtomicPtr<AtomicU8>,
    chunks: AtomicPtr<AtomicU8>,
    counting: AtomicU64,
    runs: [AtomicU64; RUNS],
}

const _: () = assert!(size_of::<Marks>() == 40 + 8 * RUNS);

static MARKS: Marks = Marks {
    start: AtomicU64::new(0),
    len: AtomicU64::new(0),
    slots: AtomicPtr::new(std::ptr::null_mut()),
    chunks: AtomicPtr::new(std::ptr::null_mut()),
    counting: AtomicU64::new(0),
    runs: [const { AtomicU64::new(0) }; RUNS],
};

/// What `MANGROVE_DESCRIPTOR_STORES` asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// `1` (or any other value but `0` and `count`).
    On,
    /// `count`: as `On`, the patched writers' runs counted.
    Count,
}

fn mode_of(value: Option<&std::ffi::OsStr>) -> Mode {
    match value {
        None => Mode::Off,
        Some(v) if v == "0" => Mode::Off,
        Some(v) if v == "count" => Mode::Count,
        Some(_) => Mode::On,
    }
}

fn mode() -> Mode {
    #[cfg(test)]
    if let Some(mode) = TEST_MODE.with(std::cell::Cell::get) {
        return mode;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| mode_of(std::env::var_os("MANGROVE_DESCRIPTOR_STORES").as_deref()))
}

#[cfg(test)]
thread_local! {
    /// The mode for a test's own thread (`None`: the variable's).
    pub(crate) static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
}

/// Whether `MANGROVE_DESCRIPTOR_STORES` asks for the hooks: the launcher
/// patches the title's sites, and the title's C runtime copies are bound to
/// wrappers that mark.
pub fn asked() -> bool {
    mode() != Mode::Off
}

/// Where the patched code's cells are, for `mangrove_loader::descriptor_sites`.
pub fn marks_address() -> usize {
    std::ptr::from_ref(&MARKS) as usize
}

/// Whether every site of the title was patched (told by the launcher).
static HOOKED: AtomicBool = AtomicBool::new(false);
/// The sites patched, of how many (for the frame report).
static SITES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Told by the launcher: `patched` of the title's `of` sites mark their
/// slots. Only with all of them is a heap adopted (a writer left alone
/// would go unseen).
pub fn hooked(patched: usize, of: usize) {
    SITES[0].store(patched as u64, Relaxed);
    SITES[1].store(of as u64, Relaxed);
    HOOKED.store(patched == of && of > 0, Release);
    if patched != of {
        tracing::warn!(
            patched,
            of,
            "MANGROVE_DESCRIPTOR_STORES: not every writer of the title's descriptor records could be \
             patched; its heap is tracked by its pages as before"
        );
    }
}

/// Whether a heap may be adopted: asked for, and every site patched.
#[cfg(not(test))]
fn working() -> bool {
    asked() && HOOKED.load(Acquire)
}

/// In tests: asked for on the test's own thread ([`TEST_MODE`]).
#[cfg(test)]
fn working() -> bool {
    TEST_MODE.with(std::cell::Cell::get).is_some()
}

/// The adopted heap.
struct Adopted {
    token: u64,
    start: u64,
    count: usize,
    slots: &'static [AtomicU8],
    chunks: &'static [AtomicU8],
    /// Runs of slots marked whole (`[first, end)` by first), for copies of
    /// [`CHUNK`] slots or more.
    spans: Mutex<std::collections::BTreeMap<u32, u32>>,
}

static ADOPTED: RwLock<Option<Adopted>> = RwLock::new(None);
static TOKENS: AtomicU64 = AtomicU64::new(1);
/// The most slots a heap adopted so far had.
static MAPPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether the adopted heap is told by the marks alone ([`marks_only`] when
/// it was adopted).
static MARKS_ONLY: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// [`marks_only`] for the heaps a test's own thread adopts (`None`: as
    /// the variables say).
    pub(crate) static TEST_MARKS_ONLY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the hooks' marks are the only source of the adopted heap's
/// written slots (`MANGROVE_STORE_MARKS_ONLY=1`, off by default; implied by
/// records v2, `MANGROVE_RECORDS=2`): a title store the write tracking hears
/// of as a fault on a page some other tracker guards marks nothing.
///
/// The adopted heap lies in the frame allocator's memory, which holds the
/// title's per-frame data between its descriptor tables. Buffers there have
/// host copies, whose trackers guard the pages: each first store into such a
/// page faulted, and the notice marked all 2,048 slots of the page (in a
/// Grand Theft Auto VI world: 116 notices a frame, 239,206 of the 248,596
/// slots a frame's syncs checked). Every writer of view records is hooked
/// and marks its slots itself (a check that tracked the heap's pages beside
/// the marks found the records no mark told of to be data over dead
/// records), so those notices tell of data. The writes no hook can see (the
/// kernel's, mappings, shaders') mark as before.
pub(crate) fn marks_only() -> bool {
    #[cfg(test)]
    if let Some(only) = TEST_MARKS_ONLY.with(std::cell::Cell::get) {
        return only;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_STORE_MARKS_ONLY")) || crate::records::v2()
}

/// Whether the adopted heap's page notices of title stores are left to the
/// hooks ([`marks_only`], decided when it was adopted).
pub(crate) fn told_by_marks_only() -> bool {
    MARKS_ONLY.load(Relaxed)
}

/// A placed shader-visible view heap of `count` slots at `start`: adopted
/// if no other is and the hooks work. Its token, for [`let_go`].
pub(crate) fn adopt(start: u64, count: u32) -> Option<u64> {
    if !working() || count == 0 {
        return None;
    }
    let mut adopted = ADOPTED.write().unwrap_or_else(|e| e.into_inner());
    if let Some(other) = adopted.as_ref() {
        tracing::info!(
            start = format_args!("{start:#x}"),
            count,
            adopted = format_args!("{:#x}", other.start),
            "descriptor stores: another placed view heap, tracked by its pages as before"
        );
        return None;
    }
    let count = count as usize;
    let leak =
        |n: usize| -> &'static [AtomicU8] { Box::leak((0..n).map(|_| AtomicU8::new(0)).collect()) };
    // Never freed: a store of the title's may be marking while the heap goes
    // (a few MB at most, once per heap adopted). As long as every map before
    // it: a store that read an earlier heap's length with this heap's map
    // stays inside it.
    let room = MAPPED.fetch_max(count, Relaxed).max(count);
    let slots = leak(room);
    let chunks = leak(room.div_ceil(CHUNK));
    MARKS.slots.store(slots.as_ptr().cast_mut(), Release);
    MARKS.chunks.store(chunks.as_ptr().cast_mut(), Release);
    MARKS.start.store(start, Release);
    MARKS
        .counting
        .store(u64::from(mode() == Mode::Count), Relaxed);
    // Last: code that sees the length sees the rest.
    MARKS.len.store(count as u64 * SLOT, Release);
    let token = TOKENS.fetch_add(1, Relaxed);
    // Every slot is marked to begin with: the first sync checks them all, as
    // a tracker's first take finds every page changed.
    let spans = Mutex::new(std::collections::BTreeMap::from([(0, count as u32)]));
    // Decided here, on the thread making the heap: a notice comes from a
    // fault's handler.
    let only = marks_only();
    MARKS_ONLY.store(only, Relaxed);
    *adopted = Some(Adopted {
        token,
        start,
        count,
        slots,
        chunks,
        spans,
    });
    tracing::info!(
        start = format_args!("{start:#x}"),
        count,
        "descriptor stores: the view heap's slots are told by the title's writers and our calls, \
         not looked for on its pages{}",
        if only {
            "; title stores other trackers' pages hear of mark nothing (the marks alone)"
        } else {
            ""
        }
    );
    Some(token)
}

/// The heap adopted with `token` goes: nothing more is marked for it.
pub(crate) fn let_go(token: u64) {
    let mut adopted = ADOPTED.write().unwrap_or_else(|e| e.into_inner());
    if adopted.as_ref().is_some_and(|a| a.token == token) {
        MARKS.len.store(0, Release);
        MARKS.counting.store(0, Relaxed);
        let start = adopted.take().map_or(0, |a| a.start);
        tracing::info!(
            start = format_args!("{start:#x}"),
            "descriptor stores: the adopted view heap went"
        );
    }
}

/// The adopted heap's start, if one is.
pub(crate) fn adopted_start() -> Option<u64> {
    (MARKS.len.load(Acquire) != 0).then(|| MARKS.start.load(Relaxed))
}

/// Whether a heap is adopted (one load).
#[inline]
pub(crate) fn any() -> bool {
    MARKS.len.load(Relaxed) != 0
}

/// Our calls' marks, title copies' and host copies' (calls, slots), what
/// the write tracking heard of (notices, slots), since the last report.
static OURS: AtomicU64 = AtomicU64::new(0);
static TITLE_COPIES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static HOST_COPIES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static NOTICES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Marks the slot at `handle` (a record our own call wrote), if it lies in
/// the adopted heap.
#[inline]
pub(crate) fn mark(handle: u64) {
    let len = MARKS.len.load(Acquire);
    if len == 0 {
        return;
    }
    let at = handle.wrapping_sub(MARKS.start.load(Relaxed));
    if at >= len {
        return;
    }
    let slot = (at / SLOT) as usize;
    // SAFETY: the maps are leaked, as long as the length says.
    unsafe {
        (*MARKS.slots.load(Relaxed).add(slot)).store(1, Release);
        let chunk = &*MARKS.chunks.load(Relaxed).add(slot / CHUNK);
        if chunk.load(Relaxed) == 0 {
            chunk.store(1, Release);
        }
    }
    OURS.fetch_add(1, Relaxed);
}

/// Marks every slot of the adopted heap with a byte in `[to, to + n)`: how
/// many.
pub(crate) fn mark_range(to: u64, n: u64) -> u64 {
    let len = MARKS.len.load(Acquire);
    if len == 0 || n == 0 {
        return 0;
    }
    let start = MARKS.start.load(Relaxed);
    let (lo, hi) = (
        to.max(start),
        to.saturating_add(n).min(start.saturating_add(len)),
    );
    if lo >= hi {
        return 0;
    }
    let adopted = ADOPTED.read().unwrap_or_else(|e| e.into_inner());
    let Some(a) = adopted.as_ref().filter(|a| a.start == start) else {
        return 0;
    };
    let first = ((lo - start) / SLOT) as usize;
    let end = ((hi - start).div_ceil(SLOT) as usize).min(a.count);
    if first >= end {
        return 0;
    }
    if end - first >= CHUNK {
        let (mut lo, mut hi) = (first as u32, end as u32);
        let mut spans = a.spans.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((&s, &e)) = spans.range(..=lo).next_back()
            && e >= lo
        {
            if e >= hi {
                return (end - first) as u64;
            }
            spans.remove(&s);
            lo = s;
        }
        while let Some((&s, &e)) = spans.range(lo..=hi).next() {
            spans.remove(&s);
            hi = hi.max(e);
        }
        spans.insert(lo, hi);
        return (end - first) as u64;
    }
    for chunk in first / CHUNK..=(end - 1) / CHUNK {
        let (lo, hi) = ((chunk * CHUNK).max(first), ((chunk + 1) * CHUNK).min(end));
        for slot in &a.slots[lo..hi] {
            slot.store(1, Release);
        }
        a.chunks[chunk].store(1, Release);
    }
    (end - first) as u64
}

/// Title stores' page notices left to the hooks ([`marks_only`]) since the
/// last report: notices, and the slots they would have marked.
static LEFT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The adopted heap's slots with a byte in `[from, to)` (no lock taken).
fn slots_in(from: u64, to: u64) -> u64 {
    let len = MARKS.len.load(Acquire);
    let start = MARKS.start.load(Relaxed);
    let (lo, hi) = (from.max(start), to.min(start.saturating_add(len)));
    if len == 0 || lo >= hi {
        return 0;
    }
    (hi - start).div_ceil(SLOT) - (lo - start) / SLOT
}

/// Whether `[from, to)` holds a byte of the adopted heap (no lock taken).
pub(crate) fn meets(from: usize, to: usize) -> bool {
    from < to && slots_in(from as u64, to as u64) != 0
}

/// A write into title memory `[from, to)` the write tracking heard of
/// (`crate::watch`'s pages marked changed, a kernel write, a mapping, a
/// shader's write; `stores`: a title store's fault on a page some tracker
/// guards): the adopted heap's slots there are marked.
///
/// Not with the marks alone ([`marks_only`]) for `stores`: the hooked
/// writers marked what they wrote of records, and what else the title stores
/// there is its data; those notices are counted ([`log`]).
#[inline]
pub(crate) fn pages_changed(from: usize, to: usize, stores: bool) {
    if !any() || from >= to {
        return;
    }
    if stores && MARKS_ONLY.load(Relaxed) {
        let n = slots_in(from as u64, to as u64);
        if n != 0 {
            LEFT[0].fetch_add(1, Relaxed);
            LEFT[1].fetch_add(n, Relaxed);
        }
        return;
    }
    let n = mark_range(from as u64, (to - from) as u64);
    if n != 0 {
        NOTICES[0].fetch_add(1, Relaxed);
        NOTICES[1].fetch_add(n, Relaxed);
    }
}

/// The title's `memcpy`, `memmove` or `memset` of the host's C runtime
/// wrote `[to, to + n)` (`mangrove_hle`'s wrappers, after the copy): the
/// adopted heap's slots there are marked.
#[inline]
pub fn copied(to: usize, n: usize) {
    if !any() {
        return;
    }
    let marked = mark_range(to as u64, n as u64);
    if marked != 0 {
        HOST_COPIES[0].fetch_add(1, Relaxed);
        HOST_COPIES[1].fetch_add(marked, Relaxed);
    }
}

/// The title's own `memcpy`, whose calls in the frame allocator's table
/// copiers call [`title_copy`] instead.
static TITLE_MEMCPY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

type Copy = unsafe extern "system" fn(*mut u8, *const u8, usize) -> *mut u8;

/// The function the title's patched `memcpy` calls go to, with the title's
/// `memcpy` at `real` behind it.
pub fn title_copy_hook(real: usize) -> usize {
    TITLE_MEMCPY.store(real, Release);
    title_copy as unsafe extern "system" fn(*mut u8, *const u8, usize) -> *mut u8 as usize
}

/// A table copy of the title's by its own `memcpy`: done by it, then every
/// slot of the adopted heap the copy wrote a byte of is marked (a slot the
/// copy made something else than a record must be made again too).
///
/// # Safety
/// Called by the title's code as its `memcpy`.
unsafe extern "system" fn title_copy(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the title's `memcpy`, noted before the title ran.
    let real: Copy = unsafe { std::mem::transmute::<usize, Copy>(TITLE_MEMCPY.load(Acquire)) };
    // SAFETY: the title's copy, by the function it asked for.
    let out = unsafe { real(to, from, n) };
    let marked = mark_range(to as u64, n as u64);
    if marked != 0 {
        TITLE_COPIES[0].fetch_add(1, Relaxed);
        TITLE_COPIES[1].fetch_add(marked, Relaxed);
    }
    out
}

/// Since the last report: slots taken, runs, takings, nanoseconds taking.
static TAKEN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The marked slots of the adopted heap at `start`, each mark cleared, as
/// sorted runs `(first, count)`; `None` if it is not the adopted heap.
pub(crate) fn take(start: u64) -> Option<Vec<(u32, u32)>> {
    let began = std::time::Instant::now();
    let adopted = ADOPTED.read().unwrap_or_else(|e| e.into_inner());
    let a = adopted.as_ref().filter(|a| a.start == start)?;
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for (c, chunk) in a.chunks[..a.count.div_ceil(CHUNK)].iter().enumerate() {
        if chunk.load(Relaxed) == 0 {
            continue;
        }
        // Cleared before its slots are read: a mark set meanwhile sets it again.
        chunk.swap(0, AcqRel);
        let first = c * CHUNK;
        for (i, slot) in a.slots[first..(first + CHUNK).min(a.count)]
            .iter()
            .enumerate()
        {
            if slot.load(Relaxed) == 0 || slot.swap(0, AcqRel) == 0 {
                continue;
            }
            let index = (first + i) as u32;
            match runs.last_mut() {
                Some((at, len)) if *at + *len == index => *len += 1,
                _ => runs.push((index, 1)),
            }
        }
    }
    let spans = std::mem::take(&mut *a.spans.lock().unwrap_or_else(|e| e.into_inner()));
    if !spans.is_empty() {
        runs.extend(spans.into_iter().map(|(first, end)| (first, end - first)));
        runs.sort_unstable();
        runs.dedup_by(|next, prev| {
            if next.0 > prev.0 + prev.1 {
                return false;
            }
            prev.1 = prev.1.max(next.0 + next.1 - prev.0);
            true
        });
    }
    let n: u64 = runs.iter().map(|&(_, n)| u64::from(n)).sum();
    TAKEN[0].fetch_add(n, Relaxed);
    TAKEN[1].fetch_add(runs.len() as u64, Relaxed);
    TAKEN[2].fetch_add(1, Relaxed);
    TAKEN[3].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    Some(runs)
}

/// The frame report's line, per frame over `frames`.
pub(crate) fn log(frames: f64) {
    if !asked() {
        return;
    }
    let [slots, runs, takings, ns] = TAKEN.each_ref().map(|c| c.swap(0, Relaxed));
    let ours = OURS.swap(0, Relaxed);
    let [title_calls, title_slots] = TITLE_COPIES.each_ref().map(|c| c.swap(0, Relaxed));
    let [host_calls, host_slots] = HOST_COPIES.each_ref().map(|c| c.swap(0, Relaxed));
    let [notices, noticed] = NOTICES.each_ref().map(|c| c.swap(0, Relaxed));
    let [left, left_slots] = LEFT.each_ref().map(|c| c.swap(0, Relaxed));
    let per = |n: u64| n as f64 / frames;
    let adopted = ADOPTED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|a| (a.start, a.count));
    let Some((start, count)) = adopted else {
        tracing::info!(
            "descriptor stores (MANGROVE_DESCRIPTOR_STORES): no view heap adopted ({} of {} sites \
             patched); heaps tracked by their pages as before",
            SITES[0].load(Relaxed),
            SITES[1].load(Relaxed)
        );
        return;
    };
    let counted = if mode() == Mode::Count {
        let r = MARKS.runs.each_ref().map(|c| c.swap(0, Relaxed));
        format!(
            "; the patched writers ran: stores {:.0}/{:.0}/{:.0}/{:.0}/{:.0}/{:.0}, the 128-byte \
             copy {:.0}, the data writers {:.0}",
            per(r[0]),
            per(r[1]),
            per(r[2]),
            per(r[3]),
            per(r[4]),
            per(r[5]),
            per(r[6]),
            per(r[7])
        )
    } else {
        String::new()
    };
    let only = if told_by_marks_only() {
        format!(
            "; the marks alone (MANGROVE_STORE_MARKS_ONLY=1 or MANGROVE_RECORDS=2): {:.1} notices of title stores on \
             pages other trackers guard marked nothing ({:.0} slots left unchecked)",
            per(left),
            per(left_slots)
        )
    } else {
        String::new()
    };
    tracing::info!(
        "descriptor stores per frame (MANGROVE_DESCRIPTOR_STORES, heap at {start:#x} of {count} \
         slots): {:.0} slots taken in {:.0} runs by {:.1} syncs, {:.3} ms taking; marked by our \
         calls {:.0}, by the title's table memcpy {:.1} calls ({:.0} slots), by the C runtime's \
         memcpy/memmove/memset {:.1} calls ({:.0} slots), by writes the tracking heard of {:.1} \
         ({:.0} slots){only}{counted}",
        per(slots),
        per(runs),
        per(takings),
        ns as f64 / 1e6 / frames,
        per(ours),
        per(title_calls),
        per(title_slots),
        per(host_calls),
        per(host_slots),
        per(notices),
        per(noticed),
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The adopted heap is one for the process: its tests one at a time.
    pub(crate) static SERIAL: Mutex<()> = Mutex::new(());

    /// A test's mode on its thread, back to the variable's when dropped,
    /// with any heap still adopted let go of (a test that failed holding it
    /// must not fail the ones after it).
    pub(crate) struct ModeFor;

    impl ModeFor {
        pub(crate) fn on() -> Self {
            TEST_MODE.with(|m| m.set(Some(Mode::On)));
            Self
        }

        /// [`ModeFor::on`], the heaps adopted on this thread told by the
        /// marks alone ([`marks_only`]) or not.
        pub(crate) fn marks_only(only: bool) -> Self {
            TEST_MARKS_ONLY.with(|m| m.set(Some(only)));
            Self::on()
        }
    }

    impl Drop for ModeFor {
        fn drop(&mut self) {
            TEST_MODE.with(|m| m.set(None));
            TEST_MARKS_ONLY.with(|m| m.set(None));
            if std::thread::panicking() {
                let token = ADOPTED
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .as_ref()
                    .map(|a| a.token);
                if let Some(token) = token {
                    let_go(token);
                }
            }
        }
    }

    #[test]
    fn the_variable_picks_the_mode() {
        use std::ffi::OsStr;
        assert_eq!(mode_of(None), Mode::Off);
        assert_eq!(mode_of(Some(OsStr::new("0"))), Mode::Off);
        assert_eq!(mode_of(Some(OsStr::new("1"))), Mode::On);
        assert_eq!(mode_of(Some(OsStr::new("count"))), Mode::Count);
    }

    #[test]
    fn marks_layout_is_what_the_patched_code_reads() {
        assert_eq!(
            size_of::<Marks>(),
            mangrove_loader::descriptor_sites::MARKS_LEN
        );
        assert_eq!(std::mem::offset_of!(Marks, start), 0);
        assert_eq!(std::mem::offset_of!(Marks, len), 8);
        assert_eq!(std::mem::offset_of!(Marks, slots), 16);
        assert_eq!(std::mem::offset_of!(Marks, chunks), 24);
        assert_eq!(std::mem::offset_of!(Marks, counting), 32);
        assert_eq!(std::mem::offset_of!(Marks, runs), 40);
        assert_eq!(RUNS, mangrove_loader::descriptor_sites::RUNS);
        assert_eq!(CHUNK, mangrove_loader::descriptor_sites::CHUNK);
        assert_eq!(SLOT as usize, mangrove_loader::descriptor_sites::SLOT);
    }

    /// Marks as the patched code makes them (a slot's byte, its chunk's).
    fn store(slot: usize) {
        let a = ADOPTED.read().unwrap();
        let a = a.as_ref().unwrap();
        a.slots[slot].store(1, Release);
        a.chunks[slot / CHUNK].store(1, Release);
    }

    /// A heap adopted begins with every slot marked, as a tracker begins
    /// with every page changed; then only what was marked since.
    #[test]
    fn an_adopted_heap_is_taken_whole_first() {
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _on = ModeFor::on();
        let start = 0x3000_0000u64;
        let token = adopt(start, 1000).unwrap();
        assert!(adopt(start + 0x10_0000, 10).is_none(), "one heap at a time");
        assert_eq!(take(start).unwrap(), [(0, 1000)]);
        assert_eq!(take(start).unwrap(), []);
        let_go(token);
        assert!(!any());
    }

    /// A copy marks the slots it wrote a byte of in the adopted heap, and
    /// nothing outside it; large ones as spans.
    #[test]
    fn a_copy_marks_the_slots_it_wrote() {
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _on = ModeFor::on();
        let start = 0x2000_0000u64;
        let token = adopt(start, 1000).unwrap();
        take(start);
        assert_eq!(mark_range(start + 32 * 10 + 16, 64), 3); // slots 10, 11, 12
        assert_eq!(mark_range(start - 64, 64), 0);
        assert_eq!(mark_range(start - 16, 32), 1); // slot 0
        assert_eq!(mark_range(start + 32 * 999, 4096), 1); // slot 999, the last
        assert_eq!(mark_range(start + 32 * 20, 0), 0);
        assert_eq!(take(start).unwrap(), [(0, 1), (10, 3), (999, 1)]);
        // Spans, merged with each other and with single marks.
        assert_eq!(mark_range(start + 32 * 300, 32 * 200), 200);
        assert_eq!(mark_range(start + 32 * 400, 32 * 150), 150);
        assert_eq!(mark_range(start + 32 * 320, 32 * 140), 140);
        store(299);
        store(600);
        copied((start + 32 * 700) as usize, 32);
        pages_changed(
            (start + 32 * 800) as usize,
            (start + 32 * 802) as usize,
            false,
        );
        // 300..500, 400..550 and 320..460 are one span, 299 joins it.
        assert_eq!(
            take(start).unwrap(),
            [(299, 251), (600, 1), (700, 1), (800, 2)]
        );
        let_go(token);
        assert_eq!(mark_range(start, 32), 0);
    }

    /// With the marks alone, a title store the write tracking hears of (a
    /// fault on a page another tracker guards) marks nothing and is counted;
    /// the hooks' marks, the copies' and the writes no hook can see (the
    /// kernel's, mappings, shaders') mark as before. Without the switch the
    /// store's notice marks its whole page.
    #[test]
    fn with_the_marks_alone_a_title_stores_page_notice_marks_nothing() {
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let start = 0x5000_0000u64;
        let page = |n: u64| {
            (
                (start + n * 65536) as usize,
                (start + (n + 1) * 65536) as usize,
            )
        };
        for only in [false, true] {
            let _on = ModeFor::marks_only(only);
            let token = adopt(start, 8192).unwrap();
            assert_eq!(told_by_marks_only(), only);
            take(start);
            LEFT[0].store(0, Relaxed);
            LEFT[1].store(0, Relaxed);
            // A hooked store and a copy on the page a title store faults on.
            store(2050);
            copied((start + 32 * 2100) as usize, 64);
            pages_changed(page(1).0, page(1).1, true);
            // A write no hook sees, on another page.
            pages_changed(page(3).0, page(3).0 + 96, false);
            let taken = take(start).unwrap();
            if only {
                assert_eq!(taken, [(2050, 1), (2100, 2), (6144, 3)], "the marks alone");
                assert_eq!(
                    [LEFT[0].load(Relaxed), LEFT[1].load(Relaxed)],
                    [1, 2048],
                    "the notice counted"
                );
            } else {
                assert_eq!(taken, [(2048, 2048), (6144, 3)], "the store's page whole");
                assert_eq!(LEFT[0].load(Relaxed), 0);
            }
            // Outside the heap nothing is counted.
            pages_changed((start - 65536) as usize, start as usize, true);
            assert_eq!(LEFT[0].load(Relaxed), u64::from(only));
            let_go(token);
        }
        assert!(!told_by_marks_only() || !any());
    }

    /// Slots marked as the stores mark them, and by our calls, come out once
    /// each, as runs; outside the heap nothing is marked; a heap let go of is
    /// not taken, and another token lets nothing go.
    #[test]
    fn marked_slots_are_taken_once_as_runs() {
        let _one = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _on = ModeFor::on();
        let start = 0x1000_0000u64;
        let token = adopt(start, 1000).unwrap();
        take(start);
        store(5);
        mark(start + 6 * 32 + 7);
        mark(start + 300 * 32);
        store(999);
        mark(start - 32);
        mark(start + 1000 * 32);
        assert_eq!(take(start).unwrap(), [(5, 2), (300, 1), (999, 1)]);
        assert_eq!(take(start).unwrap(), []);
        assert!(take(start + 32).is_none());
        let_go(token + 1000);
        assert!(any(), "another token lets nothing go");
        let_go(token);
        mark(start + 5 * 32);
        assert!(take(start).is_none());
        assert_eq!(MARKS.len.load(Relaxed), 0);
    }
}
