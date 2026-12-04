//! Records mode, the host's core (`MANGROVE_RECORDS=1`, off by default): after
//! lobomfz's xmem fork 37bb30f96 (`crates/mangrove-gpu/src/records.rs`, records
//! mode as reworked there in 0989c1607 and 2773fdfa6), ported by concept to our
//! route.
//!
//! Programs translated in records mode read a view from the record the title's
//! heap holds where they would take a descriptor (`descriptor::record`:
//! `[tag, first, second, hint]`), in place, and find it through what this
//! module keeps (`mangrove_shader::emit::records_abi`, the records ABI note):
//! - **Canonical slots** ([`Canon`]): one host view per distinct key `(first,
//!   second)` of a texture view or a typed buffer view, made once, in every
//!   view heap of ours past `HEAP_VIEWS` (`HostHeap::attach_records`). A
//!   record's hint (word 3) names the slot its key had when it was written.
//! - **Places** ([`Places`]): where programs find a key's slot; two places a
//!   key (cuckoo hashing, `record_places`).
//! - **Rows** ([`Rows`]): raw, structured and constant buffer views by table
//!   entry and by shape: title address, stride, length and, for entries, the
//!   generation they are current at.
//! - Per title view heap, which canonical slot each title slot names: a slot
//!   no title slot named for long is given up ([`Canon::reclaim`]).
//!
//! The CPU's work for a submission is a round ([`round`]): for each title slot
//! the title wrote, a look at its record (the hint, else one hash lookup).
//!
//! Exactness, stricter than the fork:
//! - A place goes only from empty to a key or from a key to empty, each in one
//!   16-byte store, and programs read a place in one 16-byte load: a reader sees
//!   it before or after, never torn. A key moves to its other place (cuckoo)
//!   only by being copied there first and leaving its old place once every
//!   submission that may read it has finished ([`Fences`]): a published key is
//!   always in one of its places, and no place changes from one key to another
//!   under a submission.
//! - A canonical slot is given up in steps, each once every submission that may
//!   have seen the step before has finished: unpublished (its places and its
//!   key), then made null with its holds let go, then free for another key. No
//!   submission reads a slot showing another key's view than the one it found
//!   it by.
//! - A row is written in one store; a kind-0 record's row holds only at its
//!   generation (`check`), so a stale record reads nothing.
//! - What cannot be published at once (both places taken while a move goes on,
//!   every slot held) reads null and is counted ([`line`]).

//!
//! The host's use of it (piece R3 of the plan):
//! - A draw or dispatch of a records program makes the canonical views of
//!   the records its tables hold ([`entry`]) and gets [`RECORDS_BASE`] as its
//!   `USER_RECORDS` dword; a program taking views from the heap itself has
//!   every view the title's heap names made as it is told ([`heap_read`]).
//! - Each heap sync is a round over what the title wrote ([`tell`], from the
//!   descriptor store marks for the adopted heap, which then needs no slots
//!   of its own made; from the page syncs' changed records and our view
//!   calls for the others), ended by [`round_end`].
//! - Eviction and views held back reach the canonical slots
//!   ([`evict`], [`remake_unordered`], [`show_held`]).
//! - `MANGROVE_RECORDS=check` ([`checking`]) keeps the title slots made as
//!   without records and counts the table entries a draw finds otherwise
//!   through its record ([`line`]).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use mangrove_shader::emit::{
    RECORD_CELL_TWIN, RECORD_PLACES, RECORD_ROW_STRIDE_MAX, RECORD_ROW_STRIDE_SHIFT, RECORD_SLOTS,
    RECORD_TAG, RECORDS_CANON, RECORDS_ENTRIES, RECORDS_TWINS, VIEW_INTEGER, VIEW_SIGNED,
    VIEW_STRIDE_BITS, record_places,
};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::descriptor::View;
use crate::descriptor::host::{
    HostHeap, half_view, records_canonical, records_canonical_always, records_stride_word,
};
use crate::shadow::Shadow;

/// A record's hint (word 3) for a buffer view.
pub(crate) const HINT_BUFFER: u32 = 1 << 31;
/// The canonical slot in a record's hint.
const HINT_SLOT: u32 = RECORD_SLOTS - 1;
/// Shape rows made (of the `RECORDS_SHAPES` a record can name): a shape past
/// them reads zeros.
const SHAPE_ROWS: u32 = 1 << 18;
/// Key shards of the canonical slots.
const SHARDS: usize = 64;
/// Title slots a required round looks at again, per heap, whether written
/// or not (the audit): every slot is seen again within `count / AUDIT` rounds.
const AUDIT: u32 = 8192;
/// Steps (presented frames) a short-lived slot rests unnamed before it is
/// given up ([`Canon::reclaim_short`]).
const SHORT_REST: u32 = 4;
/// A slot's holds while it is being given up.
const BUSY: u32 = 1 << 30;
/// How far a cuckoo move searches for a free place.
const KICKS: u32 = 8;
/// Host submissions that may be prepared ahead of the last one begun (two
/// preparers).
const AHEAD: u64 = 2;

/// Whether records mode runs in this process: asked for
/// (`mangrove_shader::emit::records_on`, `MANGROVE_RECORDS=1`), and the host
/// takes a view heap with the canonical slots and reads title memory in
/// place. Decided once; when the host cannot, translations are told too.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    #[cfg(test)]
    match TEST_ALL.load(Relaxed) {
        0 => {}
        mode => return mode >= 2,
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !mangrove_shader::emit::records_on() {
            return false;
        }
        let can = probe();
        if !can {
            mangrove_shader::emit::set_records_on(false);
        }
        can
    })
}

#[cfg(test)]
thread_local! {
    static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Records v2 (`MANGROVE_RECORDS=2`, with [`on`]): what records mode costs is
/// paid per draw, not per shader invocation, and no more on the CPU than the
/// records the title wrote (the records v2 note). So far:
/// - the rounds are told of the adopted heap's slots by the store hooks'
///   marks alone (`crate::port_descriptors::marks_only`);
/// - a list's look at a table's record when it is submitted reads the slot
///   in place (`crate::descriptor::view_direct`);
/// - a view at a fixed place of a table is read at the heap index the draw
///   passes for it in user data (`crate::draw`, `State::record_view`): its
///   canonical slot, or for a buffer view a slot made for the list. The
///   program reads it as it reads a host slot without records; what the
///   record names is settled as the draw is recorded;
/// - a texture or typed buffer view a program picks by data is found in one
///   load, from the cells of its title view heap ([`Titled::shown`]): what
///   the last round saw each title slot name.
pub(crate) fn v2() -> bool {
    #[cfg(test)]
    if TEST_V2.load(Relaxed) {
        return on();
    }
    // The translator's own answer: programs are translated to match.
    mangrove_shader::emit::records_v2() && on()
}

/// Tests: records v2 for every thread of the process, where records mode
/// is on ([`force`]).
#[cfg(test)]
static TEST_V2: AtomicBool = AtomicBool::new(false);

/// Tests: records v2 with records mode on, or as the variable says again.
#[cfg(test)]
pub(crate) fn force_v2(v2: bool) {
    TEST_V2.store(v2, Relaxed);
    // Translations follow (each test's program has bytes of its own).
    mangrove_shader::emit::set_records_v2(
        v2 || std::env::var_os("MANGROVE_RECORDS").is_some_and(|v| v == "2"),
    );
}

/// Tests: records mode for every thread of the process (0: as the variable
/// says; 1: off; 2: on; 3: on, checked), and the submission the host's
/// fences count as finished at most (a test's submissions "in the air").
#[cfg(test)]
static TEST_ALL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
static TEST_HELD: AtomicU64 = AtomicU64::new(u64::MAX);

/// Tests: records mode on (`check`: checked) or off for the whole process,
/// translations included; `None`: as the variable says again.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>, check: bool) {
    let mode = match on {
        None => 0,
        Some(false) => 1,
        Some(true) => 2 + u8::from(check),
    };
    TEST_ALL.store(mode, Relaxed);
    match on {
        Some(on) => mangrove_shader::emit::set_records_on(on),
        None => mangrove_shader::emit::set_records_on(
            std::env::var_os("MANGROVE_RECORDS").is_some_and(|v| v != "0"),
        ),
    }
}

/// Tests: the host's submissions past `done` count as still in the air
/// (`None`: as the host says again).
#[cfg(test)]
pub(crate) fn hold_submissions(done: Option<u64>) {
    TEST_HELD.store(done.unwrap_or(u64::MAX), Release);
}

/// Tests: what the frame line would report of `what` so far ("told",
/// "checked", "different", "reused", "made").
#[cfg(test)]
pub(crate) fn stat(what: &str) -> u64 {
    let at = match what {
        "told" => TOLD,
        "checked" => CHECKED,
        "different" => DIFFERENT,
        "reused" => REUSED,
        "made" => MADE,
        _ => panic!("no such count"),
    };
    STATS[at].load(Relaxed)
}

/// Tests: runs `f` with records mode on or off on this thread.
#[cfg(test)]
pub(crate) fn with_on<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Back(Option<bool>);
    impl Drop for Back {
        fn drop(&mut self) {
            TEST_ON.with(|c| c.set(self.0));
        }
    }
    let _back = Back(TEST_ON.with(|c| c.replace(Some(on))));
    f()
}

/// Why records mode cannot run on this host, if it cannot:
/// - The host D3D12 is not Mangrove's own on Metal (`crates/mangrove-d3d12`,
///   `MANGROVE_HOST=metal`). Programs read places and rows of 16 bytes, which
///   the CPU rewrites while they run, and the records' exactness rests on
///   each such load seeing one store whole. D3D12 does not promise that.
///   Apple silicon, where the CPU and GPU share memory and a program loads
///   16 bytes at once, keeps them whole (the race test in `records::tests`).
///   Windows' software D3D12 (WARP) tore them: a lookup found another key's
///   slot.
/// - The host makes no view heap of `RECORDS_HEAP_VIEWS` slots.
/// - The host cannot read title memory in place (D3DMetal).
pub(crate) fn unable() -> Option<&'static str> {
    use crate::backend::{DescriptorHeapKind, HostDescriptors};
    let Some(host) = crate::host::host() else {
        return Some("no host GPU");
    };
    if !crate::host::gpu_copies::ours() {
        return Some(
            "the host D3D12 is not Mangrove's own on Metal, and D3D12 does not promise that a \
             program's 16-byte load sees the CPU's 16-byte store whole",
        );
    }
    let views = mangrove_shader::emit::RECORDS_HEAP_VIEWS;
    if host
        .create_descriptor_heap(DescriptorHeapKind::Resource, views, true)
        .is_err()
    {
        return Some("the host makes no view heap of RECORDS_HEAP_VIEWS slots");
    }
    if !host.open_existing_heap_supported() {
        return Some("the host cannot read title memory in place");
    }
    None
}

/// Whether records mode can run on this host ([`unable`]); says why not.
fn probe() -> bool {
    if let Some(why) = unable() {
        tracing::error!("records: {why}; records mode stays off");
        return false;
    }
    tracing::info!(
        slots = RECORD_SLOTS,
        places = RECORD_PLACES,
        "records: programs read the title's view records in place (MANGROVE_RECORDS=1)"
    );
    if crate::descriptor::gpu_views::enabled() || crate::heap_worker::on() {
        tracing::warn!(
            "records: not combined with MANGROVE_GPU_VIEWS or the heap worker; their slots are the title's, which records programs do not read"
        );
    }
    true
}

/// The key of a record's words `(first, second)`.
pub(crate) fn key_of(first: u32, second: u32) -> u64 {
    u64::from(second) << 32 | u64::from(first)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// What a frame's records did ([`line`]).
static STATS: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];
const TOLD: usize = 0;
const MOVED: usize = 1;
const MADE: usize = 2;
const LATE: usize = 3;
const HINTED: usize = 4;
const FREED: usize = 5;
const REUSED: usize = 6;
const UNPLACED: usize = 7;
const PLACED_LATE: usize = 8;
const KICKED: usize = 9;
const FULL: usize = 10;
const ROWLESS: usize = 11;
const FORGOTTEN: usize = 12;
const ROUNDS: usize = 13;
const CHECKED: usize = 14;
const DIFFERENT: usize = 15;
const UNSNAPPED: usize = 16;

fn count(what: usize, n: u64) -> u64 {
    STATS[what].fetch_add(n, Relaxed)
}

/// How far host submissions have come, for the steps that wait until every
/// submission that may have read something has finished.
#[derive(Clone)]
pub(crate) enum Fences {
    Host,
    /// Tests: `[horizon, done]`, set by the test.
    #[cfg(test)]
    Test(Arc<[AtomicU64; 2]>),
}

impl Fences {
    /// The last submission that may read what programs find now: those
    /// begun, and those being prepared.
    fn horizon(&self) -> u64 {
        match self {
            Fences::Host => crate::host::submissions_begun() + AHEAD,
            #[cfg(test)]
            Fences::Test(f) => f[0].load(Acquire),
        }
    }

    /// The submissions finished: every one numbered up to this.
    fn done(&self) -> u64 {
        match self {
            #[cfg(test)]
            Fences::Host => crate::host::submissions_done().min(TEST_HELD.load(Acquire)),
            #[cfg(not(test))]
            Fences::Host => crate::host::submissions_done(),
            #[cfg(test)]
            Fences::Test(f) => f[1].load(Acquire),
        }
    }
}

/// A row of 16 bytes, aligned so one store writes it.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
struct Row16([u32; 4]);

/// Writes `words` at `to` (16-byte aligned) in one store.
fn store16(to: *mut Row16, words: [u32; 4]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a 16-byte aligned row of a live table; one SSE store.
    unsafe {
        let v = std::mem::transmute::<[u32; 4], std::arch::x86_64::__m128i>(words);
        std::ptr::write_volatile(to.cast::<std::arch::x86_64::__m128i>(), v);
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: as above.
    unsafe {
        std::ptr::write_volatile(to, Row16(words));
    }
}

/// Reads the 16 bytes at `from` (16-byte aligned) in one load.
#[cfg_attr(not(test), allow(dead_code))] // the tests' own
fn load16(from: *const Row16) -> [u32; 4] {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: a 16-byte aligned row of a live table; one SSE load.
    unsafe {
        let v = std::ptr::read_volatile(from.cast::<std::arch::x86_64::__m128i>());
        std::mem::transmute::<std::arch::x86_64::__m128i, [u32; 4]>(v)
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: as above.
    unsafe {
        std::ptr::read_volatile(from).0
    }
}

/// Writes a record at `handle` (a view slot), in one store where the slot is
/// aligned to 16 bytes (programs read it in one load).
pub(crate) fn store_record(handle: u64, words: [u32; 4]) {
    if handle.is_multiple_of(16) {
        store16(handle as *mut Row16, words);
    } else {
        // SAFETY: the handle is a view slot, 32 bytes.
        unsafe { (handle as *mut [u32; 4]).write_unaligned(words) };
    }
}

/// A table programs read (places, rows): rows of 16 bytes in an upload
/// buffer, written by the CPU one row at a time in one store.
pub(crate) struct Table {
    buffer: Option<ID3D12Resource>,
    data: usize,
    rows: usize,
    _own: Option<Box<[Row16]>>,
}

// SAFETY: the rows are written in single stores by whoever owns the entry
// (under the owner's lock); the buffer is a COM object of the host's.
unsafe impl Send for Table {}
// SAFETY: as above.
unsafe impl Sync for Table {}

impl Table {
    /// `rows` rows of zeros: in an upload buffer programs read where `gpu`
    /// (`None` without one), else in memory of ours (tests).
    pub(crate) fn new(rows: usize, gpu: bool, name: &'static str) -> Option<Table> {
        let bytes = rows * 16;
        if gpu {
            let host = crate::host::host()?;
            use crate::backend::HostMemory;
            let Some((buffer, data)) = host.upload_buffer(bytes as u64) else {
                tracing::error!(mb = bytes >> 20, "records: no buffer for {name}");
                return None;
            };
            crate::host::name(&buffer, || format!("records: {name}"));
            assert_eq!(data as usize % 16, 0, "an upload buffer is aligned");
            // SAFETY: our mapped buffer of `bytes` bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes) };
            return Some(Table {
                buffer: Some(buffer),
                data: data as usize,
                rows,
                _own: None,
            });
        }
        let own = vec![Row16::default(); rows].into_boxed_slice();
        Some(Table {
            buffer: None,
            data: own.as_ptr() as usize,
            rows,
            _own: Some(own),
        })
    }

    /// Writes row `at` in one store.
    fn put(&self, at: usize, words: [u32; 4]) {
        if at < self.rows {
            store16((self.data + at * 16) as *mut Row16, words);
        }
    }

    /// Writes dword `at` (four to a row) in one store.
    fn put_dword(&self, at: usize, word: u32) {
        if at < self.rows * 4 {
            // SAFETY: an aligned dword of a live table of ours.
            unsafe { &*((self.data + at * 4) as *const AtomicU32) }.store(word, Release);
        }
    }

    /// Dword `at` (tests).
    #[cfg(test)]
    pub(crate) fn dword(&self, at: usize) -> u32 {
        if at < self.rows * 4 {
            // SAFETY: as in `put_dword`.
            unsafe { &*((self.data + at * 4) as *const AtomicU32) }.load(Acquire)
        } else {
            0
        }
    }

    /// Row `at`, read in one load.
    #[cfg_attr(not(test), allow(dead_code))] // the tests' own
    pub(crate) fn get(&self, at: usize) -> [u32; 4] {
        if at < self.rows {
            load16((self.data + at * 16) as *const Row16)
        } else {
            [0; 4]
        }
    }

    /// The buffer programs read, and its bytes.
    pub(crate) fn view(&self) -> Option<(&ID3D12Resource, u64)> {
        Some((self.buffer.as_ref()?, (self.rows * 16) as u64))
    }
}

/// The places table: for each key, the canonical slot programs find it at, in
/// one of its two places (`record_places`): `[first, second, slot, twin]` as
/// heap indices.
pub(crate) struct Places {
    table: Table,
    mask: usize,
    /// The canonical slot number at each place (0: empty), the CPU's copy.
    held: Box<[AtomicU32]>,
    moving: Mutex<Moving>,
}

#[derive(Default)]
struct Moving {
    /// Places a moved key leaves once every submission that may read them
    /// has finished: (until, place, slot).
    leaving: VecDeque<(u64, usize, u32)>,
    /// Keys with no place yet.
    waiting: Vec<Waiting>,
}

struct Waiting {
    key: u64,
    slot: u32,
    /// The horizon of the last move started for it (0: none).
    moved: u64,
}

impl Places {
    /// Places in `table` (a power of two of them).
    pub(crate) fn new(table: Table) -> Places {
        let rows = table.rows;
        assert!(rows.is_power_of_two(), "places: a power of two");
        Places {
            mask: rows - 1,
            held: (0..rows).map(|_| AtomicU32::new(0)).collect(),
            table,
            moving: Mutex::new(Moving::default()),
        }
    }

    /// The two places `key` may sit in.
    fn of(&self, key: u64) -> [usize; 2] {
        record_places(key as u32, (key >> 32) as u32).map(|p| p as usize & self.mask)
    }

    /// A place's words: the key, the slot's heap index and its twin's.
    pub(crate) fn words(key: u64, slot: u32, twin: bool) -> [u32; 4] {
        let at = RECORDS_CANON + slot;
        [
            key as u32,
            (key >> 32) as u32,
            at,
            if twin { RECORDS_TWINS + slot } else { at },
        ]
    }

    fn put(&self, at: usize, key: u64, slot: u32, twin: bool) {
        self.table.put(at, Self::words(key, slot, twin));
        self.held[at].store(slot, Release);
    }

    fn clear(&self, at: usize) {
        self.table.put(at, [0; 4]);
        self.held[at].store(0, Release);
    }

    /// The canonical slot `key` is published at (programs find it there),
    /// 0 for none.
    pub(crate) fn find(&self, c: &Canon, key: u64) -> u32 {
        for at in self.of(key) {
            let slot = self.held[at].load(Acquire);
            if slot != 0 && c.key_of_slot(slot) == key {
                return slot;
            }
        }
        0
    }

    /// Publishes `key` at canonical slot `slot`: in a free place of its two;
    /// else a move starts towards one and the key waits
    /// ([`Places::advance`]). Whether it is published now.
    fn insert(&self, c: &Canon, key: u64, slot: u32) -> bool {
        let mut m = lock(&self.moving);
        if self.try_put(c, key, slot) {
            return true;
        }
        let moved = if self.start_move(&mut m, c, key) {
            c.fences.horizon()
        } else {
            0
        };
        m.waiting.push(Waiting { key, slot, moved });
        false
    }

    /// `key` at `slot` in a free place of its two (or there already).
    fn try_put(&self, c: &Canon, key: u64, slot: u32) -> bool {
        let places = self.of(key);
        if places.iter().any(|&at| self.held[at].load(Acquire) == slot) {
            return true;
        }
        for at in places {
            if self.held[at].load(Acquire) == 0 {
                self.put(at, key, slot, c.twinned(slot));
                return true;
            }
        }
        false
    }

    /// One step of a cuckoo move towards a free place for `key`: on the
    /// shortest way from its places to a free one, the last key is copied
    /// into that free place; it leaves its old one later
    /// ([`Places::advance`]). Whether one started.
    fn start_move(&self, m: &mut Moving, c: &Canon, key: u64) -> bool {
        let mut seen = HashSet::new();
        let mut queue = VecDeque::new();
        for at in self.of(key) {
            if seen.insert(at) {
                queue.push_back((at, 0));
            }
        }
        while let Some((at, depth)) = queue.pop_front() {
            let slot = self.held[at].load(Acquire);
            let moved = c.key_of_slot(slot);
            if slot == 0 || moved == 0 {
                continue;
            }
            let [x, y] = self.of(moved);
            let other = if x == at { y } else { x };
            if other == at || m.leaving.iter().any(|&(_, p, s)| p == at && s == slot) {
                continue;
            }
            match self.held[other].load(Acquire) {
                0 => {
                    self.put(other, moved, slot, c.twinned(slot));
                    m.leaving.push_back((c.fences.horizon(), at, slot));
                    count(KICKED, 1);
                    return true;
                }
                s if s == slot => {}
                _ if depth < KICKS && seen.insert(other) => queue.push_back((other, depth + 1)),
                _ => {}
            }
        }
        false
    }

    /// `key`, published at `slot`, is published no more.
    fn remove(&self, key: u64, slot: u32) {
        let mut m = lock(&self.moving);
        for at in self.of(key) {
            if self.held[at].load(Acquire) == slot {
                self.clear(at);
            }
        }
        m.waiting.retain(|w| w.slot != slot);
    }

    /// Moves go on: a moved key leaves its old place once every submission
    /// that may read it there has finished, and waiting keys take the places
    /// freed (or start moves of their own).
    fn advance(&self, c: &Canon) {
        let done = c.fences.done();
        let mut m = lock(&self.moving);
        while let Some(&(until, at, slot)) = m.leaving.front() {
            if until > done {
                break;
            }
            m.leaving.pop_front();
            let key = c.key_of_slot(slot);
            if key == 0 || self.held[at].load(Acquire) != slot {
                continue;
            }
            // Left only while the key is in its other place too.
            let [x, y] = self.of(key);
            let other = if x == at { y } else { x };
            if self.held[other].load(Acquire) == slot {
                self.clear(at);
            }
        }
        for mut w in std::mem::take(&mut m.waiting) {
            if c.key_of_slot(w.slot) != w.key {
                continue;
            }
            if self.try_put(c, w.key, w.slot) {
                count(PLACED_LATE, 1);
                continue;
            }
            if w.moved <= done && self.start_move(&mut m, c, w.key) {
                w.moved = c.fences.horizon();
            }
            m.waiting.push(w);
        }
    }

    /// Keys waiting for a place, and places a moved key is still to leave.
    pub(crate) fn pending(&self) -> (usize, usize) {
        let m = lock(&self.moving);
        (m.waiting.len(), m.leaving.len())
    }

    /// Tests: the place row programs read at `at`.
    #[cfg(test)]
    pub(crate) fn row(&self, at: usize) -> [u32; 4] {
        self.table.get(at)
    }

    /// The places' buffer, and its bytes.
    pub(crate) fn view(&self) -> Option<(&ID3D12Resource, u64)> {
        self.table.view()
    }
}

#[derive(Clone, Copy)]
struct Grave {
    slot: u32,
    until: u64,
    /// 1: unpublished, to be made null; 2: null, to be freed.
    step: u8,
}

/// The canonical slots: one host view per distinct key of a texture or
/// typed buffer view, in every records heap (`HostHeap::attach_records`).
pub(crate) struct Canon {
    slots: u32,
    /// Each slot's key (0: none, or given up).
    keys: Box<[AtomicU64]>,
    /// Whether a slot has a twin (`half_view`) at `RECORD_SLOTS + slot`.
    twins: Box<[AtomicBool]>,
    /// Title slots naming each slot (with `BUSY` while it is given up).
    refs: Box<[AtomicU32]>,
    /// The step ([`Canon::step`]) each slot was last named at.
    named: Box<[AtomicU32]>,
    /// Records v2: slots of views that mostly live a frame (raw and
    /// structured buffer views, `records_canonical_always` is false for
    /// them): given up [`SHORT_REST`] steps after the last title slot let
    /// go of them, not after two audits of every heap.
    short: Box<[AtomicBool]>,
    /// Short-lived slots no title slot names, with the step that was found
    /// at: looked at again by [`Canon::reclaim_short`].
    idle: Mutex<VecDeque<(u32, u32)>>,
    /// Each slot's record, `[tag, first, second, slot]`, which the records
    /// heaps make it from (`HostHeap::mirror` reads it as the title's).
    records: Box<[[AtomicU32; 4]]>,
    shards: Box<[Mutex<HashMap<u64, u32>>]>,
    /// The next slot never taken.
    next: AtomicU32,
    free: Mutex<VecDeque<u32>>,
    graves: Mutex<VecDeque<Grave>>,
    cursor: AtomicU32,
    /// Required rounds so far.
    step: AtomicU32,
    pub(crate) places: Places,
    /// The records heaps' canonical slots (`HostHeap` regions, raw).
    regions: RwLock<Vec<usize>>,
    fences: Fences,
    /// A program takes views from the heap itself ([`heap_read`]): the
    /// buffers it may read by address get their host copies as a round is
    /// told of them.
    heap_read: AtomicBool,
}

impl Canon {
    /// `slots` canonical slots (slot 0 is none) and `places`.
    pub(crate) fn new(slots: u32, places: Places, fences: Fences) -> Canon {
        let cells = |n: u32| (0..n).map(|_| AtomicU32::new(0)).collect::<Box<[_]>>();
        Canon {
            slots,
            keys: (0..slots).map(|_| AtomicU64::new(0)).collect(),
            twins: (0..slots).map(|_| AtomicBool::new(false)).collect(),
            refs: cells(slots),
            named: cells(slots),
            short: (0..slots).map(|_| AtomicBool::new(false)).collect(),
            idle: Mutex::new(VecDeque::new()),
            records: (0..slots)
                .map(|_| [const { AtomicU32::new(0) }; 4])
                .collect(),
            shards: (0..SHARDS).map(|_| Mutex::new(HashMap::new())).collect(),
            next: AtomicU32::new(1),
            free: Mutex::new(VecDeque::new()),
            graves: Mutex::new(VecDeque::new()),
            cursor: AtomicU32::new(1),
            step: AtomicU32::new(1),
            places,
            regions: RwLock::new(Vec::new()),
            fences,
            heap_read: AtomicBool::new(false),
        }
    }

    fn shard(&self, key: u64) -> &Mutex<HashMap<u64, u32>> {
        &self.shards[(key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize % SHARDS]
    }

    /// The key slot `slot` holds (0: none).
    pub(crate) fn key_of_slot(&self, slot: u32) -> u64 {
        self.keys.get(slot as usize).map_or(0, |k| k.load(Acquire))
    }

    fn twinned(&self, slot: u32) -> bool {
        self.twins
            .get(slot as usize)
            .is_some_and(|t| t.load(Acquire))
    }

    /// Where slot `slot`'s record is, as a handle `HostHeap::mirror` reads.
    fn handle(&self, slot: u32) -> u64 {
        self.records[slot as usize].as_ptr() as u64
    }

    fn now(&self) -> u32 {
        self.step.load(Relaxed)
    }

    /// The slot published for `key`, if any (tests, and what a round finds).
    #[cfg_attr(not(test), allow(dead_code))] // the tests' own
    pub(crate) fn slot_of(&self, key: u64) -> u32 {
        lock(self.shard(key)).get(&key).copied().unwrap_or(0)
    }

    fn take(&self) -> Option<u32> {
        if let Some(slot) = lock(&self.free).pop_front() {
            count(REUSED, 1);
            return Some(slot);
        }
        let slot = self.next.fetch_add(1, AcqRel);
        if slot < self.slots {
            return Some(slot);
        }
        self.next.store(self.slots, Release);
        None
    }

    /// The canonical slot of `key` (the record words of `view`, a texture or
    /// typed buffer view), made and published if it has none: its key and
    /// record set, then its places. Its view is made later
    /// ([`Canon::make`]). 0 when every slot is held.
    pub(crate) fn slot_for(&self, key: u64, view: &View) -> u32 {
        let mut map = lock(self.shard(key));
        if let Some(&slot) = map.get(&key) {
            self.named[slot as usize].store(self.now(), Relaxed);
            return slot;
        }
        let Some(slot) = self.take() else {
            if count(FULL, 1) == 0 {
                tracing::error!("records: every canonical slot is held; views new since read null");
            }
            return 0;
        };
        let s = slot as usize;
        // (No twin with typed views made raw, `MANGROVE_TYPED_AS_RAW`: the
        // shader takes the halves from the raw view itself and asks for none.)
        let twin = half_view(view).is_some() && !mangrove_shader::emit::typed_as_raw();
        self.twins[s].store(twin, Release);
        self.named[s].store(self.now(), Relaxed);
        let short = !records_canonical_always(view);
        self.short[s].store(short, Release);
        if short {
            // (Named by no title slot yet: one a draw alone names stays so.)
            lock(&self.idle).push_back((slot, self.now()));
        }
        for (cell, word) in
            self.records[s]
                .iter()
                .zip([RECORD_TAG, key as u32, (key >> 32) as u32, slot])
        {
            cell.store(word, Relaxed);
        }
        self.keys[s].store(key, Release);
        map.insert(key, slot);
        // Published under the key's shard: giving the key up waits for it.
        if !self.places.insert(self, key, slot) && count(UNPLACED, 1) == 0 {
            tracing::warn!(
                key = format_args!("{key:#x}"),
                slot,
                "records: a key waits for a place (both taken); it reads null until a move frees one"
            );
        }
        count(MADE, 1);
        slot
    }

    /// The canonical slot record `words` names: the hint's if that slot holds
    /// its key, else the one its key has, else one made for it if it names a
    /// current view read through canonical slots. 0 for none.
    pub(crate) fn resolve(&self, words: &[u32; 4]) -> u32 {
        let key = key_of(words[1], words[2]);
        let hint = words[3] & HINT_SLOT;
        if hint != 0 && self.key_of_slot(hint) == key {
            count(HINTED, 1);
            return hint;
        }
        if let Some(&slot) = lock(self.shard(key)).get(&key) {
            return slot;
        }
        let Some(view) = crate::descriptor::view_of(words[1], words[2]) else {
            return 0;
        };
        if !records_canonical(&view) {
            return 0;
        }
        count(LATE, 1);
        self.slot_for(key, &view)
    }

    /// One more title slot names `slot`, if it still holds `key`.
    fn hold(&self, slot: u32, key: u64) -> bool {
        let refs = &self.refs[slot as usize];
        if refs.fetch_add(1, AcqRel) < BUSY && self.key_of_slot(slot) == key {
            return true;
        }
        refs.fetch_sub(1, AcqRel);
        false
    }

    fn release(&self, slot: u32) {
        if let Some(refs) = self.refs.get(slot as usize) {
            self.named[slot as usize].store(self.now(), Relaxed);
            if refs.fetch_sub(1, AcqRel) == 1 && self.short[slot as usize].load(Acquire) {
                lock(&self.idle).push_back((slot, self.now()));
            }
        }
    }

    /// The short-lived slots no title slot has named for [`SHORT_REST`]
    /// steps are given up, as [`Canon::reclaim`] gives up the others after
    /// its rest. A record still naming one (in a slot no round was told
    /// of, or read by a draw) gets a slot anew when it is next resolved;
    /// what a submission in the air reads stays until it has finished
    /// ([`Canon::advance`]).
    pub(crate) fn reclaim_short(&self) {
        let now = self.now();
        loop {
            let slot = {
                let mut idle = lock(&self.idle);
                match idle.front() {
                    Some(&(_, at)) if now.saturating_sub(at) >= SHORT_REST => {
                        idle.pop_front().map(|e| e.0)
                    }
                    _ => None,
                }
            };
            let Some(slot) = slot else { break };
            let key = self.key_of_slot(slot);
            if key == 0
                || !self.short[slot as usize].load(Acquire)
                || self.refs[slot as usize].load(Acquire) != 0
            {
                continue;
            }
            // Named since (a draw resolved it): looked at again later.
            let named = self.named[slot as usize].load(Relaxed);
            if now.saturating_sub(named) < SHORT_REST {
                lock(&self.idle).push_back((slot, named));
                continue;
            }
            let mut map = lock(self.shard(key));
            if self.key_of_slot(slot) != key
                || self.refs[slot as usize]
                    .compare_exchange(0, BUSY, AcqRel, Acquire)
                    .is_err()
            {
                continue;
            }
            map.remove(&key);
            self.unpublish(slot, key);
        }
    }

    /// Title slot `cell` holds the record `words`: the canonical slot it
    /// names held while it does, the one it named before let go, and the
    /// slot's view made where it is not yet.
    pub(crate) fn told(&self, cell: &AtomicU32, words: &[u32; 4]) {
        count(TOLD, 1);
        let ours = words[0] == RECORD_TAG && words[2] != 0;
        let old = cell.load(Acquire);
        if !ours && old == 0 {
            return;
        }
        let key = key_of(words[1], words[2]);
        let mut slot = if ours { self.resolve(words) } else { 0 };
        if slot != 0 && slot == old {
            self.named[slot as usize].store(self.now(), Relaxed);
            self.make(slot, key, false);
            return;
        }
        // A buffer read by address through the heap itself: its host copy
        // exists from now on (the page table names the copies there are).
        if ours && slot == 0 && words[3] & HINT_BUFFER != 0 && self.heap_read.load(Relaxed) {
            copy_made(words);
        }
        let mut tries = 0;
        while slot != 0 && !self.hold(slot, key) {
            tries += 1;
            slot = if tries < 4 { self.resolve(words) } else { 0 };
        }
        let was = cell.swap(slot, AcqRel);
        if was != 0 {
            self.release(was);
        }
        count(MOVED, 1);
        if slot != 0 {
            self.make(slot, key, false);
        }
    }

    /// Slot `slot` (holding `key`) made in every records heap where it is not
    /// yet made from it; `for_draw`: also a texture left null until drawn
    /// (`HostHeap::mirror`). Its twin made with it.
    pub(crate) fn make(&self, slot: u32, key: u64, for_draw: bool) {
        let regions = self.regions.read().unwrap_or_else(|e| e.into_inner());
        for &at in regions.iter() {
            // SAFETY: regions are registered while their heap lives
            // ([`detach`] takes the lock we hold).
            let region = unsafe { &*(at as *const HostHeap) };
            self.make_in(region, slot, key, for_draw);
        }
    }

    fn make_in(&self, region: &HostHeap, slot: u32, key: u64, for_draw: bool) {
        if !for_draw && region.synced_key(slot) == key {
            return;
        }
        let made = region.mirror(slot, self.handle(slot), for_draw);
        if self.twinned(slot)
            && let Some(twin) = made.as_deref().and_then(half_view)
        {
            region.make_at(RECORD_SLOTS + slot, &twin);
        }
    }

    /// Slot `slot`, whose key is unpublished, made null in every records heap
    /// and its record cleared.
    fn null(&self, slot: u32) {
        let s = slot as usize;
        for cell in &self.records[s] {
            cell.store(0, Relaxed);
        }
        let regions = self.regions.read().unwrap_or_else(|e| e.into_inner());
        for &at in regions.iter() {
            // SAFETY: as in `make`.
            let region = unsafe { &*(at as *const HostHeap) };
            region.unmake(slot);
            if self.twinned(slot) {
                region.unmake(RECORD_SLOTS + slot);
            }
        }
    }

    /// `key` at `slot` (taken out of its shard, with the shard's lock held)
    /// is given up: no longer published; the slot waits ([`Canon::advance`]).
    fn unpublish(&self, slot: u32, key: u64) {
        self.places.remove(key, slot);
        self.keys[slot as usize].store(0, Release);
        let until = self.fences.horizon();
        lock(&self.graves).push_back(Grave {
            slot,
            until,
            step: 1,
        });
        count(FREED, 1);
    }

    /// Up to `most` slots looked at from where the last call stopped: those
    /// no title slot names that were not named for `rest` steps are given up.
    pub(crate) fn reclaim(&self, most: u32, rest: u32) {
        let end = self.next.load(Acquire).min(self.slots);
        if end <= 1 {
            return;
        }
        let now = self.now();
        let aged = |slot: u32| now.saturating_sub(self.named[slot as usize].load(Relaxed));
        for _ in 0..most.min(end - 1) {
            let mut slot = self.cursor.fetch_add(1, Relaxed);
            if slot == 0 || slot >= end {
                self.cursor.store(2, Relaxed);
                slot = 1;
            }
            let key = self.key_of_slot(slot);
            if key == 0 || self.refs[slot as usize].load(Acquire) != 0 || aged(slot) < rest {
                continue;
            }
            let mut map = lock(self.shard(key));
            if self.key_of_slot(slot) != key
                || aged(slot) < rest
                || self.refs[slot as usize]
                    .compare_exchange(0, BUSY, AcqRel, Acquire)
                    .is_err()
            {
                continue;
            }
            map.remove(&key);
            self.unpublish(slot, key);
        }
    }

    /// The view `key` names is gone (its resource released): its slot is
    /// given up, whoever names it.
    pub(crate) fn forgotten(&self, key: u64) {
        let mut map = lock(self.shard(key));
        let Some(slot) = map.remove(&key) else {
            return;
        };
        self.refs[slot as usize].fetch_add(BUSY, AcqRel);
        self.unpublish(slot, key);
        count(FORGOTTEN, 1);
    }

    /// Steps waiting for submissions go on: moves, and slots given up (made
    /// null once every submission that may have found them has finished,
    /// free once every one that may have read them null has, and no title
    /// slot names them any more).
    pub(crate) fn advance(&self) {
        self.places.advance(self);
        let done = self.fences.done();
        let mut later = Vec::new();
        let mut graves = lock(&self.graves);
        while let Some(&grave) = graves.front() {
            if grave.until > done {
                break;
            }
            graves.pop_front();
            let slot = grave.slot;
            if grave.step == 1 {
                self.null(slot);
                later.push(Grave {
                    until: self.fences.horizon(),
                    step: 2,
                    ..grave
                });
            } else if self.refs[slot as usize]
                .compare_exchange(BUSY, 0, AcqRel, Acquire)
                .is_ok()
            {
                self.twins[slot as usize].store(false, Release);
                lock(&self.free).push_back(slot);
            } else {
                later.push(Grave {
                    until: self.fences.horizon(),
                    ..grave
                });
            }
        }
        graves.extend(later);
    }

    /// Records heap `region` (canonical slots of a view heap of ours) made
    /// from now on; every slot published so far made in it.
    pub(crate) fn attach(&self, region: &HostHeap) {
        let mut regions = self.regions.write().unwrap_or_else(|e| e.into_inner());
        let at = std::ptr::from_ref(region) as usize;
        if regions.contains(&at) {
            return;
        }
        regions.push(at);
        drop(regions);
        let end = self.next.load(Acquire).min(self.slots);
        for slot in 1..end {
            let key = self.key_of_slot(slot);
            if key != 0 {
                self.make_in(region, slot, key, false);
            }
        }
    }

    /// Records heap `region` goes (its view heap is released).
    pub(crate) fn detach(&self, region: &HostHeap) {
        let at = std::ptr::from_ref(region) as usize;
        self.regions
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&r| r != at);
    }

    /// Slots taken so far, free again, and waiting to be.
    pub(crate) fn held(&self) -> (u32, usize, usize) {
        (
            self.next.load(Relaxed).min(self.slots),
            lock(&self.free).len(),
            lock(&self.graves).len(),
        )
    }

    /// Title slots naming `slot` (tests).
    #[cfg(test)]
    pub(crate) fn refs(&self, slot: u32) -> u32 {
        self.refs[slot as usize].load(Acquire)
    }

    /// Tests: one step later (a required round).
    #[cfg(test)]
    pub(crate) fn tick(&self) {
        self.step.fetch_add(1, Relaxed);
    }
}

static CANON: OnceLock<Option<Canon>> = OnceLock::new();

/// The process's canonical slots, made on first use (records mode only).
pub(crate) fn canon() -> Option<&'static Canon> {
    CANON
        .get_or_init(|| {
            let table = Table::new(
                RECORD_PLACES as usize,
                true,
                "places of the canonical slots",
            )?;
            Some(Canon::new(RECORD_SLOTS, Places::new(table), Fences::Host))
        })
        .as_ref()
}

/// The rows table: raw, structured and constant buffer views by table entry
/// (row `i`) and by shape (row `RECORDS_ENTRIES + n`), `[address low,
/// address bits 32-47 | stride << 16 | integer flags, length, check]`.
pub(crate) struct Rows {
    table: Table,
    shapes: u32,
}

/// The process's rows, made on first use (records mode only).
pub(crate) fn rows() -> Option<&'static Rows> {
    static ROWS: OnceLock<Option<Rows>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let table = Table::new(
            (RECORDS_ENTRIES + SHAPE_ROWS) as usize,
            true,
            "rows of buffer views",
        )?;
        Some(Rows {
            table,
            shapes: SHAPE_ROWS,
        })
    })
    .as_ref()
}

impl Rows {
    /// The rows' buffer, and its bytes.
    pub(crate) fn view(&self) -> Option<(&ID3D12Resource, u64)> {
        self.table.view()
    }

    /// Tests: row `at`.
    #[cfg(test)]
    pub(crate) fn row(&self, at: usize) -> [u32; 4] {
        self.table.get(at)
    }
}

/// A buffer view's title range: a constant buffer view's, a whole buffer's,
/// or what its description says.
fn range(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Constant(address, size) => Some((*address, u64::from(*size))),
        View::Shader(r, None) | View::Unordered(r, _, None) => {
            let (data, len) = crate::resource::buffer_bytes(*r as crate::object::This)?;
            Some((data as u64, len))
        }
        _ => crate::descriptor::host::buffer_range(view),
    }
}

/// The copies a program reading buffer view `view` by its record reaches
/// its first and last 64 KiB page through, where that is not the view's
/// own copy `own`, each with the part of the view's range in the page.
///
/// The page table gives each page to one copy: one holding all of it
/// before one holding part (`crate::memory`). A buffer that starts or ends
/// inside a page another buffer shares has no claim on that page (mt357:
/// such buffers read zeros or another copy's bytes by record), so a copy
/// holding the whole page is asked for — the buffer around both, or a
/// window — which takes the page, and the draw brings it up to date as it
/// does the view's own. `None` where the own copy holds the page whole, or
/// nothing can be made over it (unmapped beside the buffer: the page stays
/// with whichever copy came first; `MANGROVE_RECORDS_WHY=1` counts those).
pub(crate) fn page_covers(view: &View, own: &Arc<Shadow>) -> [Option<(Arc<Shadow>, u64, u64)>; 2] {
    const PAGE: u64 = 1 << 16;
    let mut out = [None, None];
    if records_canonical(view) {
        return out;
    }
    let Some((address, len)) = range(view) else {
        return out;
    };
    let Some(end) = address.checked_add(len) else {
        return out;
    };
    if len == 0 {
        return out;
    }
    let (start, held) = own.range();
    let own_end = start + held;
    let (first, last) = (address & !(PAGE - 1), (end - 1) & !(PAGE - 1));
    for (n, page) in [first, last].into_iter().enumerate() {
        if (n == 1 && last == first) || (start <= page && page + PAGE <= own_end) {
            continue;
        }
        let Some(cover) = crate::shadow::find(page, PAGE) else {
            continue;
        };
        if Arc::ptr_eq(&cover, own) {
            continue;
        }
        let from = address.max(page);
        out[n] = Some((cover, from, end.min(page + PAGE) - from));
    }
    out
}

/// The row of buffer view `view` (zeros for anything else), `check` its last
/// word.
pub(crate) fn row_of(view: &View, check: u32) -> [u32; 4] {
    let Some((address, len)) = range(view) else {
        return [0; 4];
    };
    let word = records_stride_word(view);
    let stride = match view {
        View::Constant(..) => 4,
        _ => word & VIEW_STRIDE_BITS,
    };
    if stride > RECORD_ROW_STRIDE_MAX || address >> 48 != 0 {
        if count(ROWLESS, 1) == 0 {
            tracing::warn!(
                address = format_args!("{address:#x}"),
                stride,
                "records: a buffer view no row can hold; read by record it reads nothing"
            );
        }
        return [0; 4];
    }
    let high = (address >> 32) as u32 & 0xFFFF;
    let flags = word & (VIEW_INTEGER | VIEW_SIGNED);
    [
        address as u32,
        high | stride << RECORD_ROW_STRIDE_SHIFT | flags,
        len.min(u64::from(u32::MAX)) as u32,
        check,
    ]
}

/// Records mode, `descriptor::record`: the hint (record word 3) of a view
/// written with words `(first, second)`: its canonical slot (made and
/// published now, before the record is written) for a texture or typed
/// buffer view, with [`HINT_BUFFER`] for a buffer view.
pub(crate) fn describe(view: &View, first: u32, second: u32) -> u32 {
    let buffer = match view {
        View::Constant(..) => true,
        View::Placed(_, resource, _) => resource[0] == 1,
        View::Shader(r, _) | View::Unordered(r, _, _) => {
            crate::resource::buffer_bytes(*r as crate::object::This).is_some()
        }
        View::Sampler(_) | View::ConsoleSampler(_) => return 0,
    };
    let slot = if records_canonical(view) {
        canon().map_or(0, |c| c.slot_for(key_of(first, second), view))
    } else {
        0
    };
    slot | if buffer { HINT_BUFFER } else { 0 }
}

/// Records mode, `descriptor::record`: table entry `i` now holds `view` at
/// `generation` (`None`: it was freed): its row.
pub(crate) fn entry_made(i: u32, generation: u32, view: Option<&View>) {
    if i >= RECORDS_ENTRIES - 1 {
        return;
    }
    if let Some(rows) = rows() {
        rows.table.put(
            i as usize,
            view.map_or([0; 4], |view| row_of(view, generation)),
        );
    }
}

/// Records mode: shape `n` is new; `view` is a view of that shape at
/// address 0. Its row, written once, before any record names it.
pub(crate) fn shape_made(n: u32, view: &View) {
    let Some(rows) = rows() else { return };
    if n >= rows.shapes {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                n,
                "records: more shapes than rows; views of the later ones read nothing"
            );
        });
        return;
    }
    rows.table
        .put((RECORDS_ENTRIES + n) as usize, row_of(view, 0));
}

/// Records mode, `descriptor::forget`: views `(i, generation)` are gone with
/// their resource: their rows cleared, their canonical slots given up.
pub(crate) fn forgotten(gone: &[(u32, u32)]) {
    for &(i, _) in gone {
        entry_made(i, 0, None);
    }
    if let Some(c) = canon() {
        for &(i, generation) in gone {
            c.forgotten(key_of(i, generation));
        }
    }
}

/// Records mode, `Heap::host`: host view heap `host` behind the title's view
/// heap `at` (its first slot at `start`, `count` slots) gets its canonical
/// and reserved slots; with records v2 the heap's cells among them.
pub(crate) fn attach(host: &HostHeap, at: usize, start: u64, count: u32) {
    let (Some(c), Some(rows)) = (canon(), rows()) else {
        tracing::error!("records: no tables; programs of this heap read null views");
        return;
    };
    let t = titled(at, start, count);
    let cells = t.shown.as_ref().and_then(Table::view);
    if v2() && cells.is_none() {
        tracing::error!(
            "records: no buffer for a view heap's cells; views its programs pick by data read null"
        );
    }
    if let Some(region) = host.attach_records(start, count, [rows.view(), c.places.view()], cells) {
        c.attach(region);
    }
}

/// `Heap::drop`: host view heap `host` goes, and with it what the title heap
/// `at`'s slots named (whether records mode is on here or not: the heap may
/// have been made where it was).
pub(crate) fn detach(at: usize, host: Option<&HostHeap>) {
    let Some(Some(c)) = CANON.get() else { return };
    if let Some(region) = host.and_then(HostHeap::records_region_made) {
        c.detach(region);
    }
    title_heap_gone(c, at);
}

/// The title view heap `at` is gone: what its slots named is let go.
fn title_heap_gone(c: &Canon, at: usize) {
    let gone = {
        let mut titled = TITLED.write().unwrap_or_else(|e| e.into_inner());
        let found = titled.iter().position(|t| t.at == at);
        found.map(|n| titled.swap_remove(n))
    };
    if let Some(t) = gone {
        for cell in t.cells.iter() {
            let slot = cell.swap(0, AcqRel);
            if slot != 0 {
                c.release(slot);
            }
        }
    }
}

/// A title view heap's slots: the canonical slot each names (0: none).
struct Titled {
    at: usize,
    start: u64,
    cells: Box<[AtomicU32]>,
    /// Records v2: the cells programs read (`emit::records_abi`), one dword
    /// a title slot: what `cells` holds, as the heap index of the canonical
    /// slot and whether it has a twin. Written after each change of a cell
    /// ([`Titled::tell`]).
    shown: Option<Table>,
    /// `MANGROVE_RECORDS_WHY=1` with records v2: for each title slot, 1 while
    /// it holds a constant buffer view's record that no draw's table has
    /// named, 2 once one has ([`why_named`]).
    constants: Option<Box<[std::sync::atomic::AtomicU8]>>,
    audited: AtomicU32,
}

/// [`why`] with records v2: constant buffer views' records told, and those
/// of them replaced without a draw's table ever having named their slot.
static WHY_CONSTANTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`why`] with records v2: a draw's table names title slot `index` of the
/// view heap `at` (its first slot at `start`, `count` slots).
pub(crate) fn why_named(at: usize, start: u64, count: u32, index: u32) {
    let t = titled(at, start, count);
    if let Some(state) = t.constants.as_ref().and_then(|c| c.get(index as usize)) {
        let _ = state.compare_exchange(1, 2, Relaxed, Relaxed);
    }
}

impl Titled {
    /// Title slot `i` holds the record `words` ([`Canon::told`]); the cell
    /// programs read follows.
    fn tell(&self, c: &Canon, i: usize, words: &[u32; 4]) {
        let Some(cell) = self.cells.get(i) else {
            return;
        };
        c.told(cell, words);
        // `MANGROVE_RECORDS_WHY=1`: a constant buffer view no table named
        // while its slot held it may have been picked from the heap by
        // data, where records v2 reads it as null (an upper bound: a table
        // written and never drawn with counts too).
        if let Some(state) = self.constants.as_ref().and_then(|s| s.get(i)) {
            let constant = words[0] == RECORD_TAG && words[2] >> 30 == 1;
            WHY_CONSTANTS[0].fetch_add(u64::from(constant), Relaxed);
            if state.swap(u8::from(constant), Relaxed) == 1 {
                WHY_CONSTANTS[1].fetch_add(1, Relaxed);
            }
        }
        let Some(shown) = &self.shown else { return };
        // Until what is shown is what the cell holds: another thread may
        // tell the same slot.
        loop {
            let slot = cell.load(Acquire);
            shown.put_dword(i, cell_word(c, slot));
            if cell.load(Acquire) == slot {
                break;
            }
        }
    }
}

/// The cell programs read for a title slot naming canonical slot `slot`
/// (0: none): the slot's heap index, and the twin bit.
fn cell_word(c: &Canon, slot: u32) -> u32 {
    match slot {
        0 => 0,
        slot => (RECORDS_CANON + slot) | if c.twinned(slot) { RECORD_CELL_TWIN } else { 0 },
    }
}

/// Tests: the cell programs read for title slot `index` of the view heap
/// `at` (its first slot at `start`, `count` slots); `None` without cells.
#[cfg(test)]
pub(crate) fn shown_cell(at: usize, start: u64, count: u32, index: u32) -> Option<u32> {
    titled(at, start, count)
        .shown
        .as_ref()
        .map(|t| t.dword(index as usize))
}

static TITLED: RwLock<Vec<Arc<Titled>>> = RwLock::new(Vec::new());

fn titled(at: usize, start: u64, count: u32) -> Arc<Titled> {
    {
        let titled = TITLED.read().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = titled
            .iter()
            .find(|t| t.at == at && t.start == start && t.cells.len() == count as usize)
        {
            return t.clone();
        }
    }
    let mut titled = TITLED.write().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = titled
        .iter()
        .find(|t| t.at == at && t.start == start && t.cells.len() == count as usize)
    {
        return t.clone();
    }
    let t = Arc::new(Titled {
        at,
        start,
        cells: (0..count).map(|_| AtomicU32::new(0)).collect(),
        // Records v2: from the first, so that every change of a cell is
        // shown (4 bytes a title slot: 5 MB for a heap of 1,245,184 slots).
        shown: v2()
            .then(|| {
                Table::new(
                    (count as usize).div_ceil(4).max(1),
                    true,
                    "cells of a title view heap",
                )
            })
            .flatten(),
        constants: (v2() && why()).then(|| {
            (0..count)
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect()
        }),
        audited: AtomicU32::new(0),
    });
    titled.push(t.clone());
    t
}

/// A title view heap a round looks at: the heap (its address, as the
/// heap registry has it), its first slot's address, its slots, and the runs
/// of slots `(first, n)` the title wrote since the last round.
#[cfg_attr(not(test), allow(dead_code))] // the tests' own
pub(crate) struct Told<'a> {
    pub(crate) at: usize,
    pub(crate) start: u64,
    pub(crate) count: u32,
    pub(crate) runs: &'a [(u32, u32)],
}

/// A round of the records: each heap's written slots looked at (the
/// canonical slot each names held, made where it is not yet), and with
/// `audit` the next [`AUDIT`] slots of each heap too; then slots no title
/// slot named for two audits of every heap are given up, and the steps that
/// wait for submissions go on.
#[cfg_attr(not(test), allow(dead_code))] // the tests' own
pub(crate) fn round(heaps: &[Told], audit: bool) {
    let Some(c) = canon() else { return };
    round_in(c, heaps, audit);
}

/// [`round`] over canonical slots `c`.
#[cfg_attr(not(test), allow(dead_code))] // the tests' own
pub(crate) fn round_in(c: &Canon, heaps: &[Told], audit: bool) {
    let mut sweep = 0;
    for heap in heaps {
        let t = titled(heap.at, heap.start, heap.count);
        let tell = |first: u32, n: u32| tell_run(c, &t, first, n);
        for &(first, n) in heap.runs {
            tell(first, n);
        }
        if audit && heap.count != 0 {
            let first = t.audited.load(Relaxed) % heap.count;
            let n = AUDIT.min(heap.count - first);
            t.audited.store((first + n) % heap.count, Relaxed);
            tell(first, n);
            sweep += heap.count.div_ceil(AUDIT) + 1;
        }
    }
    if audit && sweep != 0 {
        c.step.fetch_add(1, Relaxed);
        c.reclaim(AUDIT, 2 * sweep + 2);
    }
    c.advance();
}

/// Title slots `first..first + n` of `t` told: read through the kernel in
/// pieces (the heap's pages may be guarded), each record looked at.
fn tell_run(c: &Canon, t: &Titled, first: u32, n: u32) {
    const PIECE: u32 = 2048;
    let end = first.saturating_add(n).min(t.cells.len() as u32);
    let mut bytes = vec![0u8; PIECE.min(end.saturating_sub(first)) as usize * 32];
    let mut at = first;
    while at < end {
        let k = PIECE.min(end - at);
        let piece = &mut bytes[..k as usize * 32];
        if !crate::host::read_into_direct((t.start + u64::from(at) * 32) as *const u8, piece) {
            piece.fill(0);
        }
        for (j, slot) in piece.as_chunks::<32>().0.iter().enumerate() {
            let word = |w: usize| {
                u32::from_le_bytes(slot[4 * w..4 * w + 4].try_into().unwrap_or_default())
            };
            t.tell(c, (at as usize) + j, &[word(0), word(1), word(2), word(3)]);
        }
        at += k;
    }
}

/// The frame report's line of the records, per frame over `frames` frames.
pub(crate) fn line(frames: f64) {
    why_line(frames);
    let s: Vec<f64> = STATS
        .iter()
        .map(|s| s.swap(0, Relaxed) as f64 / frames)
        .collect();
    let Some(c) = canon() else { return };
    let (taken, free, graves) = c.held();
    let (waiting, leaving) = c.places.pending();
    if s[UNSNAPPED] != 0.0 {
        tracing::info!(
            "records per frame: {:.1} table constants read in place where the slot route reads a snapshot",
            s[UNSNAPPED]
        );
    }
    if checking() || s[DIFFERENT] != 0.0 {
        tracing::info!(
            "records check per frame (MANGROVE_RECORDS=check): {:.0} table entries compared with their title slots, {:.2} different",
            s[CHECKED],
            s[DIFFERENT],
        );
    }
    if v2() {
        let t = crate::draw::record_view_times().map(|n| n as f64 / frames);
        tracing::info!(
            "records v2 per frame: {:.0} slots made for buffer views that draws read through tables (one for each \
             record of a list; {:.0} of them for constants; textures and typed views are read at their canonical \
             slots); on the recording threads {:.0} views resolved, {:.0} served by the list's memo, {:.1} ms in all: \
             {:.1} resolving records, {:.1} making slots, {:.1} getting what the views read ready",
            crate::draw::record_view_slots() as f64 / frames,
            t[2],
            t[0],
            t[1],
            t[3] / 1e6,
            t[4] / 1e6,
            t[5] / 1e6,
            t[6] / 1e6,
        );
    }
    tracing::info!(
        "records per frame: {:.1} rounds, {:.0} title slots told, {:.0} named another slot; {:.1} canonical slots made ({:.1} when a round found a record first, {:.1} reused), {:.0} found by hint; {:.1} given up ({:.1} with their view); {:.2} keys without a place at once ({:.2} placed later, {:.2} moves); {:.2} new keys with every slot held; {:.2} buffer views without a row; {taken} slots taken, {free} free, {graves} on their way, {waiting} keys waiting for a place, {leaving} moves under way",
        s[ROUNDS],
        s[TOLD],
        s[MOVED],
        s[MADE],
        s[LATE],
        s[REUSED],
        s[HINTED],
        s[FREED],
        s[FORGOTTEN],
        s[UNPLACED],
        s[PLACED_LATE],
        s[KICKED],
        s[FULL],
        s[ROWLESS],
    );
}

/// `MANGROVE_RECORDS=check`: records mode with the title slots made as
/// without it, and each table entry a draw reads compared with what its
/// record finds ([`entry`], [`line`]).
pub(crate) fn checking() -> bool {
    #[cfg(test)]
    match TEST_ALL.load(Relaxed) {
        0 => {}
        mode => return mode == 3,
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MANGROVE_RECORDS").is_ok_and(|v| v == "check")) && on()
}

/// Whether the syncs still make the title slots of a heap whose writes they
/// are told of: without records mode, and with `=check`.
pub(crate) fn title_slots_made() -> bool {
    !on() || checking()
}

/// Whether a pipeline's stage translated to `host` reads its views by
/// record: it asks for the `USER_RECORDS` dword, or (records v2) for the
/// heap index of a view at a fixed place of a table (`USER_RECORD_VIEW`).
pub(crate) fn program(host: &mangrove_shader::emit::HostShader) -> bool {
    use mangrove_shader::RootType;
    use mangrove_shader::emit::{USER_RECORD_VIEW, USER_RECORDS};
    host.user_data
        .iter()
        .any(|u| matches!(u.root, RootType::Other(USER_RECORDS | USER_RECORD_VIEW)))
}

/// The host copy of the buffer the record `words` names is made if it is
/// not yet.
fn copy_made(words: &[u32; 4]) {
    if let Some(view) = crate::descriptor::view_of(words[1], words[2]) {
        let _ = crate::bindless::seen(&view);
    }
}

/// `MANGROVE_RECORDS_WHY=1` (counting only): what records programs may read
/// wrongly, counted where the host can see it ([`why_line`]).
pub(crate) fn why() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_RECORDS_WHY")) && on()
}

/// [`why`]'s counters: table entries looked at; entries holding no record
/// of ours (the shader reads null); texture or typed views with no
/// canonical slot (null); buffers looked at (one in eight); of them, those
/// whose first or last page a page table gives to a copy that does not
/// hold the buffer's part of it, and their bytes; of them, pages no table names at
/// all; canonical slots whose read marks came back, and those of them that
/// had no view made until then.
static WHY: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static WHY_SAID: AtomicU64 = AtomicU64::new(0);

/// A used table entry a records program's draw reads, for [`why`].
fn why_entry(index: u32, words: &[u32; 4], view: Option<&View>, canonical: bool, slot: u32) {
    WHY[0].fetch_add(1, Relaxed);
    let Some(view) = view else {
        WHY[1].fetch_add(1, Relaxed);
        return;
    };
    if canonical {
        if slot == 0 {
            WHY[2].fetch_add(1, Relaxed);
        }
        return;
    }
    // One buffer entry in eight: the lookups cost.
    if !WHY[0].load(Relaxed).is_multiple_of(8) {
        return;
    }
    let Some((address, len)) = range(view) else {
        return;
    };
    if len == 0 {
        return;
    }
    WHY[3].fetch_add(1, Relaxed);
    let Some(own) = crate::shadow::find(address, len) else {
        return;
    };
    let mut other = false;
    let mut none = false;
    for at in [address, address + len - 1] {
        for owner in crate::memory::owners_at(at) {
            let from = address.max(at & !0xFFFF);
            let to = (address + len).min((at | 0xFFFF) + 1);
            match owner {
                Some(o) if Arc::ptr_eq(&o, &own) => {}
                // Another copy that holds the buffer's part of the page
                // (the one `page_covers` asked for, or the buffer around).
                Some(o) if o.range().0 <= from && to <= o.range().0 + o.range().1 => {}
                Some(o) => {
                    other = true;
                    if WHY_SAID.fetch_add(1, Relaxed) < 12 {
                        let (os, ol) = o.range();
                        let (ms, ml) = own.range();
                        tracing::info!(
                            "records why: title slot {index} (record {:#x} {:#x}) names a buffer at {address:#x}+{len:#x}; its lookup's copy is {ms:#x}+{ml:#x} (in place: {}), the page table reads {at:#x} from the copy {os:#x}+{ol:#x} (in place: {})",
                            words[1],
                            words[2],
                            own.is_aliased(),
                            o.is_aliased()
                        );
                    }
                }
                None => none = true,
            }
        }
    }
    if other {
        WHY[4].fetch_add(1, Relaxed);
        WHY[5].fetch_add(len, Relaxed);
    }
    if none {
        WHY[6].fetch_add(1, Relaxed);
    }
}

/// [`why`] with records v2: table records looked at again when their list
/// was submitted, and those the title rewrote since a draw of the list
/// settled what they name ([`why_settled`]).
static WHY_SETTLED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// [`why`], records v2, at a list's submission: a draw of the list read the
/// record `words` at `handle` as it was recorded and passed its program the
/// view it named then. Counted where the slot holds another record by now:
/// the slot route (and `MANGROVE_RECORDS=1`) would show the draw that one.
pub(crate) fn why_settled(handle: u64, words: [u32; 4]) {
    let mut raw = [0u8; 16];
    if !crate::host::read_into_direct(handle as *const u8, &mut raw) {
        return;
    }
    WHY_SETTLED[0].fetch_add(1, Relaxed);
    let now: [u32; 4] = std::array::from_fn(|w| {
        u32::from_le_bytes([raw[4 * w], raw[4 * w + 1], raw[4 * w + 2], raw[4 * w + 3]])
    });
    // (The hint is the host's own word: a slot written again with the same
    // view may carry another.)
    if now[..3] != words[..3] && WHY_SETTLED[1].fetch_add(1, Relaxed) < 12 {
        tracing::info!(
            "records why: the title rewrote the table slot at {handle:#x} between a draw's recording and its \
             list's submission: {:#x} {:#x} {:#x} then, {:#x} {:#x} {:#x} now",
            words[0],
            words[1],
            words[2],
            now[0],
            now[1],
            now[2]
        );
    }
}

/// [`why`]'s line, per frame over `frames`.
fn why_line(frames: f64) {
    if !why() || frames <= 0.0 {
        return;
    }
    if v2() {
        let [seen, rewritten] = WHY_SETTLED.each_ref().map(|c| c.swap(0, Relaxed));
        let [constants, unnamed] = WHY_CONSTANTS.each_ref().map(|c| c.swap(0, Relaxed));
        tracing::info!(
            "records v2 why per frame (MANGROVE_RECORDS_WHY=1): {:.0} constant buffer views' records told; {:.1} of \
             them were replaced without a draw's table having named their slot (the most a program can have picked \
             from the heap by data, where records v2 reads a constant buffer view as null; tables written and never \
             drawn with count too)",
            constants as f64 / frames,
            unnamed as f64 / frames,
        );
        tracing::info!(
            "records v2 why per frame (MANGROVE_RECORDS_WHY=1): {:.0} table records looked at again when their list was \
             submitted, {:.2} rewritten since a draw settled what they name (those draws read the view recorded, the \
             slot route would show the new one)",
            seen as f64 / frames,
            rewritten as f64 / frames,
        );
    }
    let c: [u64; 9] = std::array::from_fn(|i| WHY[i].swap(0, Relaxed));
    let f = |n: u64| n as f64 / frames;
    tracing::info!(
        "records why per frame (MANGROVE_RECORDS_WHY=1): {:.0} table entries of draws looked at (not those a list's memo served); {:.1} hold no record of ours (read null), {:.1} texture or typed views have no canonical slot (read null); of {:.0} buffers looked at (one in eight), {:.1} ({:.2} MB) have their first or last page read by address from a copy that does not hold their part of it, {:.1} have a page no table names; canonical slots read through the heap {:.0}, {:.1} of them had no view until their read marks came back",
        f(c[0]),
        f(c[1]),
        f(c[2]),
        f(c[3]),
        f(c[4]),
        c[5] as f64 / frames / 1e6,
        f(c[6]),
        f(c[7]),
        f(c[8]),
    );
}

/// The record at `handle` (a view slot of a live title heap).
pub(crate) fn record_at(handle: u64) -> [u32; 4] {
    // SAFETY: a descriptor slot of a live heap, 32 bytes.
    unsafe { (handle as *const [u32; 4]).read_unaligned() }
}

/// A draw or dispatch of a records program reads the view at `handle`, a
/// slot of a table in the title heap behind `host` (its slot `index`
/// there): the canonical slot its record names is made for the draw, in
/// that heap, with its texture; the view, pinned. None for a slot holding
/// no view of ours.
pub(crate) fn entry(
    host: &HostHeap,
    index: u32,
    handle: u64,
) -> Option<crate::descriptor::ViewPin> {
    entry_named(host, index, handle, record_at(handle)).0
}

/// What a table slot's record names for the program reading it
/// ([`entry_named`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Named {
    /// No view of ours, or one with no canonical slot to be had.
    Nothing,
    /// A texture or typed buffer view: its canonical slot, and whether the
    /// slot has a twin.
    Canonical(u32, bool),
    /// A raw, structured or constant buffer view.
    Buffer,
}

/// [`entry`] of the record `words` read at `handle`, and what it names:
/// records v2 passes the program the heap index to read the view at
/// (`crate::draw`, `State::record_view`).
pub(crate) fn entry_named(
    host: &HostHeap,
    index: u32,
    handle: u64,
    words: [u32; 4],
) -> (Option<crate::descriptor::ViewPin>, Named) {
    if words[0] != RECORD_TAG {
        if why() {
            why_entry(index, &words, None, false, 0);
        }
        return (None, Named::Nothing);
    }
    let Some(view) = crate::descriptor::view_of(words[1], words[2]) else {
        if why() {
            why_entry(index, &words, None, false, 0);
        }
        return (None, Named::Nothing);
    };
    let key = key_of(words[1], words[2]);
    let canonical = records_canonical(&view);
    let mut slot = 0;
    if canonical && let Some(c) = canon() {
        slot = c.resolve(&words);
        // A draw names it now: a short-lived slot rests from here on.
        if slot != 0 {
            c.named[slot as usize].store(c.now(), Relaxed);
        }
        if slot != 0
            && let Some(region) = host.records_region_made()
        {
            c.make_in(region, slot, key, true);
        }
    }
    if why() {
        why_entry(index, &words, Some(&view), canonical, slot);
    }
    if checking() {
        count(CHECKED, 1);
        // The slot route's view of the same entry.
        let _ = host.mirror(index, handle, true);
        let found = canon().map_or(0, |c| c.places.find(c, key));
        let made = host.records_region_made().map_or(0, |r| r.synced_key(slot));
        let same = if canonical {
            slot != 0 && found == slot && made == key && host.synced_key(index) == key
        } else {
            slot == 0 && host.synced_key(index) == key
        };
        if !same && count(DIFFERENT, 1) == 0 {
            tracing::error!(
                index,
                key = format_args!("{key:#x}"),
                slot,
                found,
                made = format_args!("{made:#x}"),
                title = format_args!("{:#x}", host.synced_key(index)),
                "records check: a table entry's record finds another view than its title slot holds"
            );
        }
    }
    let named = match (canonical, slot) {
        (true, 0) => Named::Nothing,
        (true, slot) => Named::Canonical(slot, canon().is_some_and(|c| c.twinned(slot))),
        (false, _) => Named::Buffer,
    };
    (Some(view), named)
}

/// A pass of a records program reads constants through a table that the
/// slot route would show it as a snapshot (a title copy rewrites them under
/// a pass, `crate::rewritten`): a records program reads them at their
/// address when it runs, so it sees what the copies before it left only
/// where they run on the GPU in the list's order
/// (`MANGROVE_GPU_TITLE_COPIES`, title memory in place); else what the
/// submission's last copy leaves. Counted ([`line`]).
pub(crate) fn snapshot_due() {
    if count(UNSNAPPED, 1) == 0 {
        tracing::warn!(
            "records: a pass reads constants a title copy rewrites under it; it reads them in place, not a snapshot \
             (exact only where the copy runs on the GPU in the list's order)"
        );
    }
}

/// For a draw's memo of the table entry at `handle` (`MANGROVE_TABLE_MEMO`):
/// the canonical slot of the heap behind `host` its record names, whose
/// readiness the memo checks as it does a title slot's; `Some(None)` for a
/// buffer read by address (no slot to check); `None` where the record tells
/// neither at a glance (the entry is then gone through each time).
pub(crate) fn memo_slot(host: &HostHeap, handle: u64) -> Option<Option<(&HostHeap, u32)>> {
    let words = record_at(handle);
    if words[0] != RECORD_TAG {
        return None;
    }
    let slot = words[3] & HINT_SLOT;
    if slot == 0 {
        return (words[3] & HINT_BUFFER != 0).then_some(None);
    }
    let c = canon()?;
    let region = host.records_region_made()?;
    (c.key_of_slot(slot) == key_of(words[1], words[2])).then_some(Some((region, slot)))
}

/// A program taking views from the heap itself is bound: from now on the
/// buffers the title's heaps name that programs read by address get their
/// host copies as a round is told of them, and those named so far get
/// theirs now (once). Textures are made when the program's read marks come
/// back ([`make_read`]).
pub(crate) fn heap_read() {
    let Some(c) = canon() else { return };
    if c.heap_read.swap(true, AcqRel) {
        return;
    }
    tracing::info!(
        "records: a program takes views from the heap itself; buffers the title's heaps name get their copies as they are written"
    );
    let titled = TITLED.read().unwrap_or_else(|e| e.into_inner()).clone();
    for t in titled {
        buffers_of(&t, 0, t.cells.len() as u32);
    }
}

/// The buffers read by address that title slots `first..first + n` of `t`
/// name get their host copies ([`heap_read`]).
fn buffers_of(t: &Titled, first: u32, n: u32) {
    const PIECE: u32 = 2048;
    let end = first.saturating_add(n).min(t.cells.len() as u32);
    let mut bytes = vec![0u8; PIECE as usize * 32];
    let mut at = first;
    while at < end {
        let k = PIECE.min(end - at);
        let piece = &mut bytes[..k as usize * 32];
        if crate::host::read_into((t.start + u64::from(at) * 32) as *const u8, piece) {
            for slot in piece.as_chunks::<32>().0 {
                let word = |w: usize| {
                    u32::from_le_bytes(slot[4 * w..4 * w + 4].try_into().unwrap_or_default())
                };
                if word(0) == RECORD_TAG && word(2) != 0 && word(3) & HINT_BUFFER != 0 {
                    copy_made(&[word(0), word(1), word(2), word(3)]);
                }
            }
        }
        at += k;
    }
}

/// One round at a time: a second waits for the first to have made what it
/// was told of.
static ROUND: Mutex<()> = Mutex::new(());

/// Held by a heap sync while it tells the records what the title wrote
/// (none without records mode).
pub(crate) fn round_guard() -> Option<MutexGuard<'static, ()>> {
    on().then(|| lock(&ROUND))
}

/// Title slots `first..first + n` of the view heap `at` (its first slot at
/// `start`, `slots` slots) were written since the last round: the canonical
/// slot each names held and made. Called with the heaps' registry held.
pub(crate) fn tell(at: usize, start: u64, slots: u32, first: u32, n: u32) {
    let Some(c) = canon() else { return };
    tell_run(c, &titled(at, start, slots), first, n);
}

/// [`tell`] of the one slot `index`, read in place (a heap in memory of
/// ours, written through a view call).
pub(crate) fn tell_one(at: usize, start: u64, slots: u32, index: u32) {
    let Some(c) = canon() else { return };
    let t = titled(at, start, slots);
    if (index as usize) < t.cells.len() {
        t.tell(c, index as usize, &record_at(start + u64::from(index) * 32));
    }
}

/// The frame the heaps were last audited in.
static AUDITED: AtomicU64 = AtomicU64::new(u64::MAX);

/// The end of a heap sync's round: once a presented frame the audit of
/// every view heap (the next slots of each looked at again, slots no title
/// slot names given up); always the steps that wait for submissions.
pub(crate) fn round_end() {
    let Some(c) = canon() else { return };
    count(ROUNDS, 1);
    let frame = crate::queue::presented();
    if AUDITED.swap(frame, AcqRel) == frame {
        c.advance();
        return;
    }
    let mut sweep = 0;
    // Under the registry's lock: none of the heaps is released meanwhile.
    crate::descriptor::view_heaps_each(|at, start, slots, _| {
        if slots == 0 {
            return;
        }
        let t = titled(at, start, slots);
        let first = t.audited.load(Relaxed) % slots;
        let n = AUDIT.min(slots - first);
        t.audited.store((first + n) % slots, Relaxed);
        tell_run(c, &t, first, n);
        sweep += slots.div_ceil(AUDIT) + 1;
    });
    if sweep != 0 {
        c.step.fetch_add(1, Relaxed);
        c.reclaim(AUDIT, 2 * sweep + 2);
        c.reclaim_short();
    }
    c.advance();
}

/// Every records heap's canonical slots viewing one of the host textures
/// `textures` (raw pointers) are left null, made again when a draw reads
/// them or a round is told of them (`crate::descriptor::evict`). Their keys
/// stay published: programs read the null view meanwhile, as through a
/// title slot.
pub(crate) fn evict(textures: &std::collections::HashSet<usize>) {
    let Some(Some(c)) = CANON.get() else { return };
    let regions = c.regions.read().unwrap_or_else(|e| e.into_inner());
    for &at in regions.iter() {
        // SAFETY: as in `Canon::make`.
        unsafe { &*(at as *const HostHeap) }.evict(textures);
    }
}

/// Every records heap's unordered texture views left null by an eviction
/// are made again (`crate::descriptor::remake_unordered`). How many.
pub(crate) fn remake_unordered() -> usize {
    let Some(Some(c)) = CANON.get() else { return 0 };
    let regions = c.regions.read().unwrap_or_else(|e| e.into_inner());
    let mut made = 0;
    for &at in regions.iter() {
        // SAFETY: as in `Canon::make`. The slots' records lie 16 bytes
        // apart from slot 0's (texture views have no twin slot).
        made += unsafe { &*(at as *const HostHeap) }.remake_unordered(c.handle(0), 16);
    }
    made
}

/// Every records heap's canonical slots left as they were while a
/// submission ran are made (`crate::descriptor::show_held`).
pub(crate) fn show_held() {
    let Some(Some(c)) = CANON.get() else { return };
    let regions = c.regions.read().unwrap_or_else(|e| e.into_inner());
    for &at in regions.iter() {
        // SAFETY: as in `Canon::make`.
        unsafe { &*(at as *const HostHeap) }.show_held();
    }
}

/// The host textures (raw pointers) canonical slots `slots` view, in every
/// records heap: what programs read through the heap itself since the last
/// eviction pass (their read marks are canonical slot numbers).
pub(crate) fn textures_at(slots: &[u32], into: &mut HashSet<usize>) {
    let Some(Some(c)) = CANON.get() else { return };
    let regions = c.regions.read().unwrap_or_else(|e| e.into_inner());
    for &at in regions.iter() {
        // SAFETY: as in `Canon::make`.
        into.extend(unsafe { &*(at as *const HostHeap) }.textures_at(slots));
    }
}

/// Programs read texture views at canonical slots `slots` through the heap
/// itself (their read marks, `crate::shadow::take_reads`): the views left
/// null there (textures the title placed itself, textures given up) are
/// made in every records heap, and what they view stamped as used. The
/// placed textures are made first, several at a time.
pub(crate) fn make_read(slots: &[u32]) {
    let Some(Some(c)) = CANON.get() else { return };
    let regions = c.regions.read().unwrap_or_else(|e| e.into_inner());
    // SAFETY: as in `Canon::make`.
    let regions: Vec<&HostHeap> = regions
        .iter()
        .map(|&at| unsafe { &*(at as *const HostHeap) })
        .collect();
    let placed: Vec<View> = regions
        .iter()
        .flat_map(|r| slots.iter().filter_map(|&s| r.unmade_placed(s)))
        .collect();
    crate::texture::in_parallel(placed.len(), |i| {
        let _ = crate::descriptor::host::placed_texture(&placed[i]);
    });
    for &slot in slots {
        let key = c.key_of_slot(slot);
        if slot == 0 || key == 0 {
            continue;
        }
        if why() {
            WHY[7].fetch_add(1, Relaxed);
            if regions.iter().any(|r| !r.kept(slot)) {
                WHY[8].fetch_add(1, Relaxed);
            }
        }
        for region in &regions {
            c.make_in(region, slot, key, true);
            region.stamp_read(slot);
        }
    }
}

/// A records heap of the view heap behind `host`, for a list whose programs
/// take views from the heap itself: what its canonical slots view.
pub(crate) fn viewed(host: &HostHeap) -> Option<&std::sync::Arc<crate::bindless::Viewed>> {
    host.records_region_made().map(|region| &region.viewed)
}

/// The widened buffers the canonical slots of the view heap behind `host`
/// show.
pub(crate) fn widened_buffers(host: &HostHeap) -> Vec<ID3D12Resource> {
    host.records_region_made()
        .map_or_else(Vec::new, HostHeap::widened_buffers)
}

#[cfg(test)]
mod tests;
