//! Constants a title copy rewrites under a pass.
//!
//! A list's work on title memory (its buffer copies, the refreshes of host
//! copies) runs on the CPU when the list is submitted, in recorded order,
//! and all of it before the GPU runs any command of the submission
//! (`crate::host`, `run_deferred`). A buffer's host copy so has one content
//! for the whole submission: what the last copy into it left. On the
//! console a copy is a command and runs between the passes it was recorded
//! between. A title that keeps one small constant buffer and copies new
//! values into it between two passes of a list (a picture's size for the
//! full-size passes, then half of it for the half-size ones) had both
//! passes read the later values here: the full-size passes wrote a quarter
//! of their targets.
//!
//! A root constant view not aligned for the host reads a copy of its bytes
//! taken at its place among the list's steps (`HostList::fill_scratch`). A
//! constant view in a table reads its buffer's host copy, through the heap
//! slot every pass naming that table reads: to give one pass other bytes
//! its table is made afresh in slots of its own, with the constant view on
//! a snapshot (`crate::draw`, `tables`). Those slots are made when the pass
//! is recorded; a slot in place shows what the title's record holds when
//! the list is submitted, so the ones the title rewrote in between are made
//! again then (`crate::draw`, `remake_table`; a constant view rewritten so
//! reads its buffer's host copy, the snapshot being of the view before).
//!
//! A table made afresh costs slots and a copy per pass, and which passes
//! need one is known only once the later copy is recorded, so it is
//! learnt: while a submission's steps run, [`Reads`] holds the constant
//! ranges its passes read through tables, and a title copy that then
//! writes one of them enters the bytes they share in [`Known`]. A title
//! records the same frame again and again; from the next recording on, a
//! constant view of such bytes gets its snapshot. The submission that
//! shows a range first is not helped: its reads are counted ([`take`]). A
//! range no submission shows any more is forgotten ([`frame`]), and a
//! buffer no copy rewrites under a pass costs nothing but the note of its
//! range.
//!
//! A snapshot is taken on the CPU when the list is submitted, before the
//! GPU runs any pass of the submission, and from title memory: bytes a
//! shader of the same submission writes before the pass are not in it.
//! Constants can be such bytes (an unordered view of the same buffer), so
//! a range is left in place, as before snapshots, where a write is declared
//! over any byte of it before the pass (`Step::GpuWrite`: the range of an
//! unordered buffer view a table names, 1 MiB from a root view's address)
//! and no title copy has written that byte since: a copy runs on the CPU
//! like a snapshot, so what it leaves is in both.
//! A list knows its own declarations as it records, and asks for no
//! snapshot then (`HostList::shader_wrote`). Those of the submission's
//! earlier lists show when its steps run ([`Shader::Earlier`]): the range
//! is then left in place from the next recording on, for as long as
//! submissions show such a write before a read of it ([`Known::exclude`]),
//! and the snapshot already recorded for the pass is counted. The declared
//! ranges are whole views, so the shader may not write the constants at
//! all: a later copy then reaches the pass as before snapshots, which is
//! counted when the copy comes ([`Reached::left`]).
//!
//! A submission, in all of this, is the host's: the lists given to the
//! host GPU in one call, whose steps all run before the first command of
//! any of them (`Host::execute_with_barriers`, where [`Reads`] lives in the
//! `Batch`). It can be more than one of the title's: held work joins the
//! ready segments of several queues, and segments that waited for a value
//! an earlier one writes at its end, into one piece (`crate::hold`,
//! `pump_coalesced`). A copy the title submitted later, or on another
//! queue, then runs before a pass it submitted earlier: it is learnt, and
//! the pass given a snapshot, like a copy of the pass's own list. What is
//! joined depends on what is ready when the pump runs, so a range may show
//! in some frames only; it is kept [`KEEP_FRAMES`] frames at least, and a
//! snapshot no later copy of its piece rewrites holds the bytes its
//! buffer's host copy would.
//! A list holding a snapshot reads title memory when its steps run, and
//! says so where pieces are joined (`HostList::batch_flags`, as for a
//! fill): across queues, across a wait (held by the piece or already), and
//! behind a Signal of its own queue, where the pump of before joining ran
//! the work before first, it does not follow a segment whose shaders
//! write, their writes being in title memory only once that segment has
//! run. The join is asked there of the whole run of the queue that pump
//! ran as one piece, so a list later in the run is asked too. The segments
//! of one queue with neither a Signal nor a wait between them were one
//! piece before and are still; there a write before a snapshot is found as
//! above ([`Shader::Earlier`]).
//! shortcut: with `MANGROVE_COALESCE_PIECES=0` under `MANGROVE_FLIGHT1` or
//! `MANGROVE_ASYNC_SUBMIT`, the submission worker's batches of one queue
//! take a segment whose waits hold with the segments before it (#447); a
//! write before a snapshot there is found the same way.
//! shortcut: a write through a view the shader takes from the heap at an
//! index it computes declares no range and is not seen here.
//! shortcut: other buffer views in tables, a root constant view aligned
//! for the host, root shader resource views, vertex and index buffers read
//! their buffer's host copy with no snapshot, so a title copy between two
//! passes reaches the earlier one there too.

#![cfg_attr(not(windows), allow(dead_code))]

use std::ffi::OsStr;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::ranges::Ranges;

fn enabled_value(value: Option<&OsStr>) -> bool {
    value != Some(OsStr::new("0"))
}

/// Whether passes get snapshots of the constants a title copy rewrites
/// under them (`MANGROVE_SNAPSHOT_CONSTANTS`, on unless `0`). Off, nothing is
/// noted either.
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| enabled_value(std::env::var_os("MANGROVE_SNAPSHOT_CONSTANTS").as_deref()))
}

/// The constant ranges the passes of one submission read through tables so
/// far, in the order of its steps, and the bytes its shaders were declared
/// to write so far.
#[derive(Default)]
pub(crate) struct Reads {
    /// Where each range starts and ends, whether the pass reads a snapshot
    /// of it (else its buffer's host copy), and whether a write by a shader
    /// was declared over a byte of it before the pass.
    reads: Vec<(usize, usize, bool, bool)>,
    /// What the submission's earlier lists declared written, and what the
    /// list whose steps run now has so far.
    earlier: Ranges,
    own: Ranges,
}

/// Whether a write by a shader was declared over a constant range before
/// the pass that reads it, in the same submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shader {
    No,
    /// By the pass's own list, which so recorded the pass to read in place.
    Own,
    /// By an earlier list, which the pass's list could not know of.
    Earlier,
}

/// What a title copy tells about the reads before it ([`Reads::copied`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reached {
    /// Reads whose bytes it made known.
    pub(crate) learnt: u64,
    /// Those of them with no snapshot: their passes run with the copy's
    /// bytes.
    pub(crate) late: u64,
    /// Reads left in place after a shader's declared write: their passes
    /// run with the copy's bytes wherever the shader did not write.
    pub(crate) left: u64,
}

impl Reads {
    /// Clears all tracked reads and shader-write ranges while retaining buffer capacity.
    pub(crate) fn clear(&mut self) {
        self.reads.clear();
        self.earlier.clear();
        self.own.clear();
    }

    /// The steps of the submission's next list run from here on.
    pub(crate) fn next_list(&mut self) {
        if self.own.as_slice().is_empty() {
            return;
        }
        for &(from, to) in self.own.as_slice() {
            self.earlier.insert(from, to, 0);
        }
        self.own.clear();
    }

    /// Shaders of the list write `[at, at + len)` from here on (what a list
    /// declares: the whole range of a view).
    pub(crate) fn shader_writes(&mut self, at: usize, len: usize) {
        self.own.insert(at, at.saturating_add(len), 0);
    }

    /// A pass reads `[address, address + len)` as constants. Returns
    /// whether a shader's write was declared over a byte of it before: a
    /// snapshot would miss what the shader wrote.
    pub(crate) fn read(&mut self, address: usize, len: usize, snapshot: bool) -> Shader {
        let end = address.saturating_add(len);
        let shader = if self.earlier.overlaps(address, end) {
            Shader::Earlier
        } else if self.own.overlaps(address, end) {
            Shader::Own
        } else {
            Shader::No
        };
        if len > 0 {
            self.reads
                .push((address, end, snapshot, shader != Shader::No));
        }
        shader
    }

    /// A title copy writes `[at, at + len)` now and reaches no read
    /// ([`Reads::copied`] otherwise): the bytes are the title's again.
    fn title_wrote(&mut self, at: usize, len: usize) {
        let end = at.saturating_add(len);
        self.earlier.remove(at, end);
        self.own.remove(at, end);
    }

    /// Whether a copy into `[at, at + len)` writes bytes a pass read.
    fn reached(&self, at: usize, len: usize) -> bool {
        let end = at.saturating_add(len);
        self.reads
            .iter()
            .any(|&(from, to, ..)| from < end && at < to)
    }

    /// A title copy writes `[at, at + len)` now, after the reads so far:
    /// the bytes it shares with each become `known`, unless a shader's
    /// write was declared over the read before it, and the read is taken
    /// out (the next copy into it tells nothing new). The bytes it writes
    /// are the title's again, whatever shaders were declared to write
    /// there before: the copy runs on the CPU like a snapshot.
    pub(crate) fn copied(&mut self, at: usize, len: usize, known: &mut Known) -> Reached {
        let end = at.saturating_add(len);
        self.earlier.remove(at, end);
        self.own.remove(at, end);
        let mut reached = Reached::default();
        self.reads.retain(|&(from, to, snapshot, shader)| {
            if from >= end || at >= to {
                return true;
            }
            if shader {
                reached.left += u64::from(!snapshot);
            } else {
                known.learn(from.max(at), to.min(end));
                reached.learnt += 1;
                reached.late += u64::from(!snapshot);
            }
            false
        });
        reached
    }
}

/// The bytes title copies rewrote under a pass, and the constant ranges
/// read after a shader's declared write of the same submission: of each,
/// those the submissions since the last [`Known::age`] showed, and those
/// the ones before it did.
pub(crate) struct Known {
    now: Ranges,
    before: Ranges,
    shader_now: Ranges,
    shader_before: Ranges,
}

impl Known {
    pub(crate) const fn new() -> Self {
        Known {
            now: Ranges::new(),
            before: Ranges::new(),
            shader_now: Ranges::new(),
            shader_before: Ranges::new(),
        }
    }

    fn learn(&mut self, from: usize, to: usize) {
        self.now.insert(from, to, 0);
    }

    /// A pass read `[address, address + len)` as constants after a write by
    /// a shader of an earlier list of its submission was declared over a
    /// byte of it ([`Shader::Earlier`]): no snapshot of it from here on.
    pub(crate) fn exclude(&mut self, address: usize, len: usize) {
        self.shader_now
            .insert(address, address.saturating_add(len), 0);
    }

    /// Whether [`Known::exclude`] of the range would change nothing until
    /// the next [`Known::age`].
    fn excluded_now(&self, address: usize, len: usize) -> bool {
        let end = address.saturating_add(len);
        self.shader_now.missing(address, end).next().is_none()
    }

    /// Whether a constant view of `[address, address + len)` is to read a
    /// snapshot: a copy rewrote some of its bytes under a pass, and none of
    /// them is excluded ([`Known::exclude`]).
    pub(crate) fn holds(&self, address: usize, len: usize) -> bool {
        let end = address.saturating_add(len);
        (self.now.overlaps(address, end) || self.before.overlaps(address, end))
            && !(self.shader_now.overlaps(address, end)
                || self.shader_before.overlaps(address, end))
    }

    /// Forgets what no submission showed since the call before this one;
    /// whether no rewritten bytes are left, and no excluded ranges.
    fn age(&mut self) -> (bool, bool) {
        self.before = std::mem::replace(&mut self.now, Ranges::new());
        self.shader_before = std::mem::replace(&mut self.shader_now, Ranges::new());
        (
            self.before.iter().next().is_none(),
            self.shader_before.iter().next().is_none(),
        )
    }
}

static KNOWN: RwLock<Known> = RwLock::new(Known::new());
/// Whether [`KNOWN`] may hold rewritten bytes (most titles never fill it).
static ANY: AtomicBool = AtomicBool::new(false);
/// Whether [`KNOWN`] may hold excluded ranges.
static EXCLUDED: AtomicBool = AtomicBool::new(false);

/// Presented frames between two [`Known::age`]: a range lives this long
/// after the last submission that showed it, at least.
const KEEP_FRAMES: u64 = 64;

/// Since the last [`take`]: reads that ran with a later copy's bytes,
/// snapshots taken and their bytes, reads left in place after a shader's
/// declared write that a later copy rewrote, snapshots taken after such a
/// write, the tables made afresh for snapshots, the host views made in
/// their slots, and the bytes of the title's records read for them at
/// submission.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const LATE: usize = 0;
const SNAPSHOTS: usize = 1;
const BYTES: usize = 2;
const LEFT: usize = 3;
const AFTER_SHADER: usize = 4;
const TABLES: usize = 5;
const VIEWS: usize = 6;
const RECORD_BYTES: usize = 7;

/// Whether a constant view of `len` bytes at `address` in a table is to
/// read a snapshot (asked when its pass is recorded).
pub(crate) fn known(address: u64, len: u64) -> bool {
    ANY.load(Ordering::Relaxed)
        && KNOWN
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .holds(address as usize, len as usize)
}

/// Whether anything is known (a table without a known constant is not
/// looked into).
pub(crate) fn any() -> bool {
    ANY.load(Ordering::Relaxed)
}

/// At submission, in the order of its steps: a pass reads `[address,
/// address + len)` as constants, in a snapshot taken at this step
/// (`snapshot`) or in its buffer's host copy. After a write by a shader of
/// an earlier list of the submission declared over a byte of it, the range
/// gets no snapshot from the next recording on; a snapshot already taken
/// for this pass may miss what the shader wrote, and is counted.
pub(crate) fn read(reads: &mut Reads, address: usize, len: usize, snapshot: bool) {
    if reads.read(address, len, snapshot) != Shader::Earlier {
        return;
    }
    let excluded = KNOWN
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .excluded_now(address, len);
    if !excluded {
        KNOWN
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .exclude(address, len);
        EXCLUDED.store(true, Ordering::Relaxed);
    }
    if snapshot {
        COUNTS[AFTER_SHADER].fetch_add(1, Ordering::Relaxed);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(
                at = format_args!("{address:#x}"),
                bytes = len,
                "a pass read a snapshot of constants that a shader of an earlier list of its submission may have \
                 written: such constants are read in place from the next recording on"
            )
        });
    }
}

/// At submission, before a title copy into `[at, at + len)` is done: what
/// it tells about the `reads` of the submission so far.
pub(crate) fn copied(reads: &mut Reads, at: usize, len: usize) {
    if !reads.reached(at, len) {
        reads.title_wrote(at, len);
        return;
    }
    let reached = {
        let mut known = KNOWN.write().unwrap_or_else(|e| e.into_inner());
        reads.copied(at, len, &mut known)
    };
    COUNTS[LEFT].fetch_add(reached.left, Ordering::Relaxed);
    if reached.left > 0 {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::info!(
                at = format_args!("{at:#x}"),
                bytes = len,
                "a title copy rewrites constants a pass of the same submission read through a table after a \
                 write by a shader was declared over them: such constants are left in place, with no snapshot"
            )
        });
    }
    if reached.learnt == 0 {
        return;
    }
    ANY.store(true, Ordering::Relaxed);
    COUNTS[LATE].fetch_add(reached.late, Ordering::Relaxed);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(
            at = format_args!("{at:#x}"),
            bytes = len,
            "a title copy rewrites constants a pass of the same submission read through a table: \
             passes reading such constants get a snapshot of them from now on \
             (MANGROVE_SNAPSHOT_CONSTANTS=0 turns this off)"
        )
    });
}

/// A snapshot of `bytes` was taken for a pass.
pub(crate) fn snapshot_taken(bytes: u64) {
    COUNTS[SNAPSHOTS].fetch_add(1, Ordering::Relaxed);
    COUNTS[BYTES].fetch_add(bytes, Ordering::Relaxed);
}

/// A table holding a snapshot was made afresh in `slots` dynamic slots, a
/// host view made in each (`crate::draw`, `tables`).
pub(crate) fn table_made(slots: u64) {
    add_table_counts([1, slots, 0]);
}

/// At submission, `bytes` of the title's records at a table made afresh
/// for a snapshot were read (`crate::draw`, `remake_table`).
pub(crate) fn records_read(bytes: u64) {
    add_table_counts([0, 0, bytes]);
}

/// At submission, `views` slots of a table made afresh for a snapshot were
/// made again where the title rewrote them (`crate::draw`, `remake_table`).
pub(crate) fn slots_remade(views: u64) {
    add_table_counts([0, views, 0]);
}

/// Adds tables made afresh, host views made in their slots and bytes of
/// their records read.
fn add_table_counts(add: [u64; 3]) {
    for (i, n) in [TABLES, VIEWS, RECORD_BYTES].into_iter().zip(add) {
        COUNTS[i].fetch_add(n, Ordering::Relaxed);
    }
    #[cfg(test)]
    THREAD_TABLES.with(|t| t.set(std::array::from_fn(|i| t.get()[i] + add[i])));
}

#[cfg(test)]
thread_local! {
    /// [`add_table_counts`] of this thread since its last
    /// [`thread_table_counts`]: tests run at once, and share [`COUNTS`].
    static THREAD_TABLES: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// The tables made afresh for snapshots, the host views made in their
/// slots and the bytes of their records read, on this thread since the
/// last call (tests).
#[cfg(test)]
pub(crate) fn thread_table_counts() -> [u64; 3] {
    THREAD_TABLES.with(|t| t.replace([0; 3]))
}

/// What [`take`] returns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Constant ranges passes read through tables that a later title copy
    /// of their submission rewrote with no snapshot taken: the passes ran
    /// with the later bytes.
    pub(crate) late: u64,
    /// Snapshots taken, and their bytes.
    pub(crate) snapshots: u64,
    pub(crate) bytes: u64,
    /// Such ranges left in place because a write by a shader was declared
    /// over them before the pass: it ran with the later bytes wherever the
    /// shader did not write.
    pub(crate) left: u64,
    /// Snapshots a pass read after a write by a shader of an earlier list
    /// of its submission was declared over their bytes: they may miss it.
    pub(crate) after_shader: u64,
    /// Tables made afresh for snapshots, the host views made in their slots
    /// (when their passes were recorded, and again at submission where the
    /// title rewrote a slot), and the bytes of the title's records read for
    /// them at submission.
    pub(crate) tables: u64,
    pub(crate) views: u64,
    pub(crate) record_bytes: u64,
}

/// The counts since the last call.
pub(crate) fn take() -> Counts {
    let [
        late,
        snapshots,
        bytes,
        left,
        after_shader,
        tables,
        views,
        record_bytes,
    ] = [
        LATE,
        SNAPSHOTS,
        BYTES,
        LEFT,
        AFTER_SHADER,
        TABLES,
        VIEWS,
        RECORD_BYTES,
    ]
    .map(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    Counts {
        late,
        snapshots,
        bytes,
        left,
        after_shader,
        tables,
        views,
        record_bytes,
    }
}

/// A frame was presented: every [`KEEP_FRAMES`], what no submission showed
/// since the last time is forgotten.
pub(crate) fn frame() {
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    if !(any() || EXCLUDED.load(Ordering::Relaxed))
        || !(FRAMES.fetch_add(1, Ordering::Relaxed) + 1).is_multiple_of(KEEP_FRAMES)
    {
        return;
    }
    let mut known = KNOWN.write().unwrap_or_else(|e| e.into_inner());
    let (none_known, none_excluded) = known.age();
    if none_known {
        ANY.store(false, Ordering::Relaxed);
    }
    if none_excluded {
        EXCLUDED.store(false, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const X: (usize, usize) = (0x1000, 32);
    const Y: (usize, usize) = (0x2000, 256);
    const Z: (usize, usize) = (0x3000, 64);

    /// One submission's steps, in order.
    enum Step {
        /// A pass reads constants through a table.
        Pass((usize, usize)),
        /// A title copy writes a range.
        Copy((usize, usize)),
        /// A write by the shaders of the passes from here on is declared.
        Write((usize, usize)),
        /// The submission's next list begins.
        Next,
    }
    use Step::{Copy, Next, Pass, Write};

    /// What a submission's passes read, and what its copies told.
    #[derive(Debug, Default, PartialEq, Eq)]
    struct Ran {
        /// Which passes read a snapshot.
        snapshots: Vec<bool>,
        reached: Reached,
        /// Snapshots read after a write an earlier list declared.
        after_shader: u64,
    }

    /// Records a submission's lists and runs their steps as `crate::draw`
    /// and `crate::host` do. A pass reads a snapshot when its range is
    /// known as it is recorded (before the submission) and its own list
    /// declared no write over it so far, else its buffer's host copy; a
    /// read after a write an earlier list declared excludes its range.
    fn run(known: &mut Known, steps: &[Step]) -> Ran {
        // What `HostList` keeps of its own declarations as it records.
        let mut own = Ranges::new();
        let mut snapshots = Vec::new();
        for step in steps {
            match *step {
                Pass((at, len)) => {
                    snapshots.push(known.holds(at, len) && !own.overlaps(at, at + len))
                }
                Write((at, len)) => own.insert(at, at + len, 0),
                Next => own = Ranges::new(),
                Copy((at, len)) => own.remove(at, at + len),
            }
        }
        let (mut reads, mut pass) = (Reads::default(), 0);
        let mut ran = Ran::default();
        reads.next_list();
        for step in steps {
            match *step {
                Pass((at, len)) => {
                    if reads.read(at, len, snapshots[pass]) == Shader::Earlier {
                        known.exclude(at, len);
                        ran.after_shader += u64::from(snapshots[pass]);
                    }
                    pass += 1;
                }
                Copy((at, len)) => {
                    let reached = reads.copied(at, len, known);
                    ran.reached.learnt += reached.learnt;
                    ran.reached.late += reached.late;
                    ran.reached.left += reached.left;
                }
                Write((at, len)) => reads.shader_writes(at, len),
                Next => reads.next_list(),
            }
        }
        ran.snapshots = snapshots;
        ran
    }

    /// [`run`]: which passes read a snapshot and how many reads ran with a
    /// later copy's bytes.
    fn submit(known: &mut Known, steps: &[Step]) -> (Vec<bool>, u64) {
        let ran = run(known, steps);
        (ran.snapshots, ran.reached.late)
    }

    /// The fault's shape: constants copied in, a pair of passes, constants
    /// copied in again, another pair (a pair notes its range once). The
    /// first submission shows it and is not helped (the first pair's read
    /// is late); every later one gives both pairs a snapshot, and nothing
    /// else gets one.
    #[test]
    fn passes_before_a_later_copy_of_their_submission_get_a_snapshot_from_the_next_on() {
        let mut known = Known::new();
        let frame = [
            Copy(X),
            Pass(X),
            Copy(X),
            Pass(X),
            Pass(Y),
            Copy(Z),
            Pass(Z),
        ];
        assert_eq!(
            submit(&mut known, &frame),
            (vec![false; 4], 1),
            "seen, not helped yet"
        );
        assert!(known.holds(X.0, X.1));
        for _ in 0..3 {
            let (snapshots, late) = submit(&mut known, &frame);
            assert_eq!(late, 0, "no pass runs with later bytes");
            assert_eq!(
                snapshots,
                [true, true, false, false],
                "the rewritten constants' passes, before the copy between them and after it"
            );
        }
        // Y is read and never copied into; Z is copied into before its only pass.
        assert!(!known.holds(Y.0, Y.1) && !known.holds(Z.0, Z.1));
    }

    #[test]
    fn a_copy_tells_only_about_the_passes_before_it_in_its_own_submission() {
        let mut known = Known::new();
        // Copy first, then the pass: nothing to learn.
        assert_eq!(submit(&mut known, &[Copy(X), Pass(X)]), (vec![false], 0));
        assert!(!known.holds(X.0, X.1));
        // The pass in one submission, the copy in the next: the GPU ran between them.
        assert_eq!(submit(&mut known, &[Pass(X)]), (vec![false], 0));
        assert_eq!(submit(&mut known, &[Copy(X)]), (vec![], 0));
        assert!(!known.holds(X.0, X.1));
        // The pass of one list, the copy of a later list of the same submission.
        assert_eq!(
            submit(&mut known, &[Pass(X), Pass(Y), Copy(X)]),
            (vec![false, false], 1)
        );
        assert!(known.holds(X.0, X.1) && !known.holds(Y.0, Y.1));
    }

    #[test]
    fn a_read_counts_once_however_many_copies_follow() {
        let mut known = Known::new();
        assert_eq!(
            submit(&mut known, &[Pass(X), Copy(X), Copy(X), Copy(X)]).1,
            1
        );
        // Two passes noted apart (a copy elsewhere between them), both before the copy.
        let mut known = Known::new();
        assert_eq!(
            submit(&mut known, &[Pass(X), Copy(Y), Pass(X), Copy(X)]).1,
            2
        );
    }

    #[test]
    fn what_is_known_is_the_bytes_a_pass_read_and_a_copy_then_wrote() {
        let mut known = Known::new();
        // A copy over the second half of a 256-byte constant range and beyond.
        submit(&mut known, &[Pass(Y), Copy((Y.0 + 128, 4096))]);
        assert!(known.holds(Y.0, Y.1), "the view that was read");
        assert!(known.holds(Y.0 + 192, 16), "a view of bytes inside both");
        assert!(!known.holds(Y.0, 128), "a view of the half no copy wrote");
        assert!(
            !known.holds(Y.0 + 256, 64),
            "copied, read by no pass before"
        );
        assert!(!known.holds(Y.0 + 128, 0), "no bytes");
        // Next to a known range is not in it.
        let mut known = Known::new();
        submit(&mut known, &[Pass(X), Copy(X)]);
        assert!(!known.holds(X.0 + X.1, 32) && !known.holds(X.0 - 32, 32));
        assert!(known.holds(X.0 + X.1 - 1, 32) && known.holds(X.0 - 31, 32));
    }

    #[test]
    fn a_range_is_kept_while_submissions_show_it_and_forgotten_after() {
        let mut known = Known::new();
        submit(&mut known, &[Pass(X), Copy(X), Pass(Z), Copy(Z)]);
        assert!(!known.age().0, "kept through one ageing");
        assert!(known.holds(X.0, X.1) && known.holds(Z.0, Z.1));
        // X shows again, as snapshots now; Z does not.
        assert_eq!(
            submit(&mut known, &[Pass(X), Copy(X), Pass(Z)]),
            (vec![true, true], 0)
        );
        assert!(!known.age().0);
        assert!(known.holds(X.0, X.1), "shown since the ageing before");
        assert!(!known.holds(Z.0, Z.1), "not shown since: forgotten");
        assert!(known.age().0, "nothing shown since the last ageing");
        assert!(!known.holds(X.0, X.1));
    }

    /// Constants a shader of the pass's own list was declared to write
    /// before the pass (the whole range of a view over any byte of them):
    /// read in place in every submission, and a later copy makes nothing
    /// known; its reaching the pass is counted.
    #[test]
    fn constants_a_shader_of_the_list_wrote_before_their_pass_get_no_snapshot() {
        let mut known = Known::new();
        let frame = [Write((X.0 - 64, 256)), Pass(X), Copy(X), Pass(Y), Copy(Y)];
        for _ in 0..3 {
            let ran = run(&mut known, &frame);
            assert_eq!(ran.snapshots, [false, false]);
            assert_eq!(
                ran.reached,
                Reached {
                    learnt: 1,
                    late: 1,
                    left: 1
                },
                "X left in place, Y learnt"
            );
            assert!(!known.holds(X.0, X.1));
            // Y is read after the write too, but the write is not over it.
            known = Known::new();
        }
        // A write declared after the pass is not before it.
        let mut known = Known::new();
        run(&mut known, &[Pass(X), Write(X), Copy(X)]);
        assert!(known.holds(X.0, X.1));
    }

    /// Known constants that a shader of the same list then begins to write
    /// before one of their passes: that pass reads in place from its first
    /// recording on, the pass before the write keeps its snapshot, and the
    /// range stays known.
    #[test]
    fn a_list_takes_no_snapshot_after_its_own_shaders_write() {
        let mut known = Known::new();
        submit(&mut known, &[Pass(X), Copy(X)]);
        assert!(known.holds(X.0, X.1));
        for _ in 0..3 {
            let ran = run(&mut known, &[Pass(X), Write(X), Pass(X), Copy(X)]);
            assert_eq!(ran.snapshots, [true, false], "before the write, after it");
            assert_eq!(ran.after_shader, 0);
            assert_eq!(ran.reached.late, 0);
            assert!(
                known.holds(X.0, X.1),
                "the pass before the write shows it still"
            );
        }
    }

    /// The same of a write an earlier list of the submission declares: the
    /// pass's list cannot know of it as it records, so the first such
    /// submission reads a snapshot (counted); the range is read in place
    /// from the next recording on, for as long as submissions show the
    /// write before a read of it.
    #[test]
    fn a_write_declared_by_an_earlier_list_ends_the_snapshots_of_its_bytes() {
        let mut known = Known::new();
        submit(&mut known, &[Pass(X), Copy(X)]);
        let frame = [Write(X), Next, Pass(X), Copy(X)];
        let ran = run(&mut known, &frame);
        assert_eq!(
            (ran.snapshots, ran.after_shader),
            (vec![true], 1),
            "recorded with a snapshot"
        );
        assert!(!known.holds(X.0, X.1), "excluded");
        for _ in 0..3 {
            let ran = run(&mut known, &frame);
            assert_eq!((ran.snapshots, ran.after_shader), (vec![false], 0));
            assert_eq!(ran.reached.left, 1, "the copy reaches it, in place");
            assert!(!known.holds(X.0, X.1));
            known.age();
        }
        // A pass of a list before the writer's reads in place too: the
        // range is excluded whole.
        let ran = run(
            &mut known,
            &[Pass(X), Copy(X), Next, Write(X), Next, Pass(X), Copy(X)],
        );
        assert_eq!(ran.snapshots, [false, false]);
        assert_eq!(
            ran.reached.late, 1,
            "counted as running with the later bytes"
        );
        // Once no submission shows the write before a read, the exclusion
        // ages out and the copies make the range known again.
        known.age();
        submit(&mut known, &[Pass(X), Copy(X)]);
        assert!(!known.holds(X.0, X.1), "excluded through one ageing");
        known.age();
        assert_eq!(
            submit(&mut known, &[Pass(X), Copy(X), Pass(X)]).0,
            [true, true]
        );
    }

    /// A title copy over the constants after a shader's declared write
    /// makes them the title's again: it runs on the CPU, so a snapshot
    /// taken after it holds what it left. A coarse declaration early in a
    /// list (1 MiB from a root view's address, say) so does not end the
    /// snapshots of constants the title copies in before each pass.
    #[test]
    fn a_title_copy_after_a_shaders_write_makes_the_bytes_the_titles_again() {
        for earlier_list in [false, true] {
            let mut known = Known::new();
            let mut frame = vec![Write((X.0 - 0x800, 1 << 20))];
            if earlier_list {
                frame.push(Next);
            }
            frame.extend([Copy(X), Pass(X), Copy(X), Pass(X)]);
            let ran = run(&mut known, &frame);
            assert_eq!(ran.snapshots, [false, false]);
            assert_eq!(
                (ran.reached.late, ran.reached.left),
                (1, 0),
                "learnt as without the write"
            );
            for _ in 0..3 {
                let ran = run(&mut known, &frame);
                assert_eq!(ran.snapshots, [true, true], "earlier list {earlier_list}");
                assert_eq!(
                    (ran.after_shader, ran.reached.late, ran.reached.left),
                    (0, 0, 0)
                );
            }
        }
        // A copy over half of them leaves the other half the shader's.
        let mut known = Known::new();
        let ran = run(&mut known, &[Write(Y), Copy((Y.0, 128)), Pass(Y), Copy(Y)]);
        assert_eq!((ran.reached.learnt, ran.reached.left), (0, 1));
        assert!(!known.holds(Y.0, Y.1));
    }

    /// A range next to a declared write is not written.
    #[test]
    fn a_declared_write_next_to_constants_leaves_them_their_snapshot() {
        let mut known = Known::new();
        submit(&mut known, &[Pass(X), Copy(X)]);
        // As measured: 16 bytes bound for unordered access right after 32
        // bytes of constants, and one ending where they begin.
        let frame = [
            Write((X.0 + X.1, 16)),
            Write((X.0 - 16, 16)),
            Next,
            Write((X.0 + X.1, 16)),
            Pass(X),
            Copy(X),
        ];
        for _ in 0..3 {
            let ran = run(&mut known, &frame);
            assert_eq!((ran.snapshots, ran.after_shader), (vec![true], 0));
            assert!(known.holds(X.0, X.1));
        }
    }

    #[test]
    fn the_switch_defaults_on_and_disables_with_zero() {
        assert!(enabled_value(None));
        assert!(enabled_value(Some(OsStr::new("1"))));
        assert!(!enabled_value(Some(OsStr::new("0"))));
    }
}
