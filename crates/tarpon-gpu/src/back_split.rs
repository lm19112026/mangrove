//! Copy-back split (`TARPON_BACK_SPLIT=1`, off by default; counting only).
//!
//! After a flight's GPU work, its copy-back puts what shaders wrote into
//! title memory. This module counts, per frame:
//! - the copy-back's parts: reading title memory (`ReadProcessMemory`),
//!   comparing and merging, writing back, and opening and guarding pages;
//! - the pieces it checked, of them those the GPU changed and those written
//!   back, and the bytes written of the bytes read;
//! - the landings' whole post-GPU time (fence seen to landed);
//! - its own cost: the clock pairs it took, times one empty pair's time.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Whether the copy-back is split (`TARPON_BACK_SPLIT=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_BACK_SPLIT");
        if on {
            tracing::info!("splitting the copy-back by part (TARPON_BACK_SPLIT=1)");
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// [`on`] on this test's thread.
    static TEST_ON: Cell<Option<bool>> = const { Cell::new(None) };
}

/// A part of the copy-back ([`time`]).
#[derive(Clone, Copy)]
pub(crate) enum Part {
    /// Reading title memory (`crate::host::read_into`).
    Read = 0,
    /// Comparing the copy with its bytes before and merging both writers'.
    Compare = 1,
    /// Writing back into title memory (`crate::host::write_mapped`).
    Write = 2,
    /// Opening pages for our write and guarding them again
    /// (`crate::watch::writing` and its drop, `Tracked::taken`).
    Guard = 3,
    /// `copy_back_marks_upto` as a whole (a landing's marked pages).
    Marks = 4,
    /// The landing's tail: dropping the upload list.
    TailUploads = 5,
    /// The landing's tail: `list::recycle_batch`.
    TailRecycle = 6,
    /// The landing's tail: waiting for the flight state's lock.
    TailLock = 7,
    /// The landing's tail: title fence signals, wake-ups, ledger.
    TailSignals = 8,
    /// Inside the recycle: the synchronous cleanup of lists past the spare
    /// list's size (holds dropped, copies unregistered).
    RecycleOverflow = 9,
    /// Inside the marked copy-back's page loop: un-arming the page and
    /// looking at what it saved.
    MarkedBook = 10,
    /// The page loop: the checksums of the copy's pages.
    MarkedSums = 11,
    /// The page loop: the snapshot the declared copy-backs compare with.
    MarkedSnapshot = 12,
    /// The page loop: the widened views over the pages.
    MarkedWidened = 13,
    /// A landing's declared copy-backs (`copy_back_for`) as a whole.
    Declared = 14,
    /// A landing's texture read-backs (`texback::land`).
    TexBacks = 15,
    /// A landing's `after` actions.
    After = 16,
    /// A landing's marks taken apart from the copy-back (`take_reads_for`,
    /// the views made for what shaders read).
    ReadsFor = 17,
}

const PARTS: usize = 18;

/// What the copy-back counts ([`count`]).
#[derive(Clone, Copy)]
pub(crate) enum Count {
    /// `read_into` calls on title memory.
    ReadCalls = 0,
    /// `write_mapped` calls.
    WriteCalls = 1,
    /// Pieces (64 KiB at most) checked: against the copy's snapshot for
    /// declared writes (before any title read, so pieces the GPU did not
    /// touch count too), after reading title memory for marked and single
    /// pages. Not a base for what a merge saves: that is [`Count::BytesRead`].
    Compared = 2,
    /// Of them, pieces where the copy differs from its bytes before (the
    /// GPU wrote there); for marked pages, those with anything to write.
    GpuChanged = 3,
    /// Of them, pieces with bytes written back.
    Written = 4,
    /// Bytes checked.
    BytesCompared = 5,
    /// Bytes in the spans written back.
    BytesWritten = 6,
    /// Reads that do not continue the one before on this thread: the calls
    /// left if contiguous reads were made as one ([`read`]).
    ReadRuns = 7,
    /// Bytes of title memory read ([`read`]).
    BytesRead = 8,
    /// Spans written through the second, always-writable view of their pages
    /// (`TARPON_COPY_BACK_ALIAS=1`): no opening, no re-guarding.
    AliasSpans = 9,
    /// Spans the alias could not write (not a view's pages): written by the
    /// opening path.
    AliasFallbacks = 10,
}

const COUNTS: usize = 11;

/// Nanoseconds per [`Part`] since the last report.
static PART_NS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
/// Per [`Count`], since the last report.
static COUNT_N: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Landings: nanoseconds from the fence seen to landed, and their number.
static LAND: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Clock pairs [`Timed`] took since the last report: the counter's own cost
/// is these times [`pair_ns`].
static PAIRS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Where this thread's last read of title memory ended ([`read`]).
    static LAST_READ_END: Cell<usize> = const { Cell::new(0) };
}

/// Nanoseconds one empty clock pair takes here: the fastest of 8 batches of
/// 4,096, measured once.
fn pair_ns() -> f64 {
    static NS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *NS.get_or_init(|| {
        const N: u32 = 4096;
        (0..8)
            .map(|_| {
                let batch = Instant::now();
                for _ in 0..N {
                    let t = Instant::now();
                    std::hint::black_box(t.elapsed().as_nanos());
                }
                batch.elapsed().as_nanos() as f64 / f64::from(N)
            })
            .fold(f64::INFINITY, f64::min)
    })
}

/// Times one [`Part`] until dropped; nothing when the switch is off.
pub(crate) struct Timed(Option<(Instant, Part)>);

pub(crate) fn time(part: Part) -> Timed {
    Timed(on().then(|| (Instant::now(), part)))
}

impl Drop for Timed {
    fn drop(&mut self) {
        if let Some((at, part)) = self.0 {
            PART_NS[part as usize].fetch_add(at.elapsed().as_nanos() as u64, Ordering::Relaxed);
            PAIRS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Adds `n` to `what`.
pub(crate) fn count(what: Count, n: u64) {
    if on() {
        COUNT_N[what as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// A read of title memory `[at, at + len)`: counted, and counted as a new
/// run unless it starts where this thread's last one ended.
pub(crate) fn read(at: usize, len: usize) {
    if !on() {
        return;
    }
    COUNT_N[Count::ReadCalls as usize].fetch_add(1, Ordering::Relaxed);
    COUNT_N[Count::BytesRead as usize].fetch_add(len as u64, Ordering::Relaxed);
    if LAST_READ_END.with(|e| e.replace(at + len)) != at {
        COUNT_N[Count::ReadRuns as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// A flight has landed; its fence was seen at `gpu_done`.
pub(crate) fn landing_done(gpu_done: Instant) {
    if !on() {
        return;
    }
    LAND[0].fetch_add(gpu_done.elapsed().as_nanos() as u64, Ordering::Relaxed);
    LAND[1].fetch_add(1, Ordering::Relaxed);
}

/// The frame report's line, per frame over `frames` frames.
pub(crate) fn log(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let per = |n: u64| n as f64 / frames;
    let part = PART_NS.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let n = COUNT_N.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let land = LAND.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let pairs = PAIRS.swap(0, Ordering::Relaxed);
    let us_each = |ns: u64, calls: u64| {
        if calls == 0 {
            0.0
        } else {
            ns as f64 / 1e3 / calls as f64
        }
    };
    let pc = |a: u64, b: u64| {
        if b == 0 {
            0.0
        } else {
            100.0 * a as f64 / b as f64
        }
    };
    let [read, compare, write, guard, marks, tail_uploads, tail_recycle, tail_lock, tail_signals, recycle_overflow, m_book, m_sums, m_snapshot, m_widened, declared, tex_backs, after, reads_for] = part;
    let [
        read_calls,
        write_calls,
        compared,
        gpu_changed,
        written,
        bytes_compared,
        bytes_written,
        read_runs,
        bytes_read,
        alias_spans,
        alias_fallbacks,
    ] = n;
    tracing::info!(
        "copy-back per frame, ms: reading title memory {:.1} ({:.0} calls in {:.0} contiguous runs, {:.1} µs a \
         call, {:.1} MB), comparing and merging {:.1}, writing back {:.1} ({:.0} calls, {:.1} µs a call), opening \
         and guarding pages {:.1}; landings' post-GPU work {:.1} ({:.1} landings); pieces checked {:.0} ({:.1} MB), \
         the GPU changed {:.0} ({:.0} %), written back {:.0}; bytes written (first to last differing byte of a \
         piece) {:.1} % of the bytes read; own cost {:.0} clock pairs = {:.2} ms (TARPON_BACK_SPLIT=1)",
        ms(read),
        per(read_calls),
        per(read_runs),
        us_each(read, read_calls),
        bytes_read as f64 / 1e6 / frames,
        ms(compare),
        ms(write),
        per(write_calls),
        us_each(write, write_calls),
        ms(guard),
        ms(land[0]),
        per(land[1]),
        per(compared),
        bytes_compared as f64 / 1e6 / frames,
        per(gpu_changed),
        pc(gpu_changed, compared),
        per(written),
        pc(bytes_written, bytes_read),
        per(pairs),
        per(pairs) * pair_ns() / 1e6,
    );
    tracing::info!(
        "landing parts per frame, ms: marked copy-back as a whole {:.1}; tail: upload list dropped {:.1}, \
         lists recycled {:.1} (of it the overflow cleanup {:.1}, on the recycle thread with TARPON_RECYCLE_LATER), flight state lock waited {:.1}, title fences signalled {:.1} (TARPON_BACK_SPLIT=1); \
         inside the marked copy-back's page loop: un-arming and saved bytes {:.1}, page checksums {:.1}, snapshot {:.1}, widened views {:.1}; \
         beside it: declared copy-backs {:.1}, texture read-backs {:.1}, after actions {:.1}, reads and views for shaders {:.1}",
        ms(marks),
        ms(tail_uploads),
        ms(tail_recycle),
        ms(recycle_overflow),
        ms(tail_lock),
        ms(tail_signals),
        ms(m_book),
        ms(m_sums),
        ms(m_snapshot),
        ms(m_widened),
        ms(declared),
        ms(tex_backs),
        ms(after),
        ms(reads_for),
    );
    if alias_spans + alias_fallbacks > 0 {
        tracing::info!(
            "copy-back alias per frame: {:.0} spans written through the second view, {:.0} spans \
             through the opening path (TARPON_COPY_BACK_ALIAS=1)",
            per(alias_spans),
            per(alias_fallbacks),
        );
    }
    #[cfg(windows)]
    if let Some((checked, mismatches)) = crate::alias_write::take_check() {
        tracing::info!(
            "copy-back alias check per frame: {:.0} spans read back through the title's view, {mismatches} bytes-different spans in all since the last line (TARPON_COPY_BACK_ALIAS=check)",
            checked as f64 / frames,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_reads_count_as_one_run() {
        TEST_ON.with(|o| o.set(Some(true)));
        let runs = || COUNT_N[Count::ReadRuns as usize].load(Ordering::Relaxed);
        let calls = || COUNT_N[Count::ReadCalls as usize].load(Ordering::Relaxed);
        let bytes = || COUNT_N[Count::BytesRead as usize].load(Ordering::Relaxed);
        let (r0, c0, b0) = (runs(), calls(), bytes());
        let base = 0x7f00_0000_0000usize;
        read(base, 0x10000);
        read(base + 0x10000, 0x10000);
        read(base + 0x30000, 0x8000);
        assert_eq!(calls() - c0, 3);
        assert_eq!(runs() - r0, 2, "the third read leaves a gap");
        assert_eq!(bytes() - b0, 0x28000);
        TEST_ON.with(|o| o.set(None));
    }

    #[test]
    fn an_empty_clock_pair_costs_something_small() {
        let ns = pair_ns();
        assert!(ns > 0.0 && ns < 10_000.0, "{ns} ns a pair");
    }

    #[test]
    fn nothing_is_timed_with_the_switch_off() {
        TEST_ON.with(|o| o.set(Some(false)));
        let before = PAIRS.load(Ordering::Relaxed);
        drop(time(Part::Write));
        assert!(time(Part::Read).0.is_none());
        assert_eq!(PAIRS.load(Ordering::Relaxed), before, "no pair counted");
        TEST_ON.with(|o| o.set(None));
    }
}
