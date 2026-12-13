//! How the host's submissions reach the queue (`MANGROVE_QUEUE_CALLS=1`):
//! native `ExecuteCommandLists` calls a frame by path, the lists they carry
//! by kind, and the splits at deferred UAV-to-SRV preludes asked for, made
//! and left out. Counting only: D3DMetal turns each call into one or more
//! Metal command buffers, and a Metal System Trace of the same run gives
//! their number, so the two together say how many a call and a list cost.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Whether the frame report gives the queue-call line.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_QUEUE_CALLS"))
}

/// Which submission path made a native call.
#[derive(Clone, Copy)]
pub(crate) enum Path {
    /// A flight launched by the submit worker (`host::flight`).
    Flight,
    /// A submission run and waited for on the calling thread.
    Sync,
    /// The mark alone, asking whether the queue still runs work.
    Mark,
}

/// The kinds of list a prepared submission holds.
#[derive(Clone, Copy)]
pub(crate) enum Kind {
    /// The title's own host lists.
    Title,
    /// Transition preludes in front of them.
    Prelude,
    /// Of those, preludes that move a texture from UAV to a shader-read
    /// state (where `MANGROVE_GPU_SPLIT_UAV_SRV_PRELUDE` splits).
    UavToSrv,
    /// Coalesced UAV barrier lists.
    Barrier,
    /// The heaps' and textures' upload list.
    Upload,
}

/// Why a split asked for at a UAV-to-SRV prelude was left out.
#[derive(Clone, Copy)]
pub(crate) enum LeftOut {
    /// No mark to see the call fail by.
    NoMark,
    /// Another flight was still in the air (split marks are shared).
    Behind,
    /// The split marks could not be made.
    NoMarks,
}

const PATHS: usize = 3;
const KINDS: usize = 5;
const LEFT_OUT: usize = 3;

static CALLS: [AtomicU64; PATHS] = [const { AtomicU64::new(0) }; PATHS];
static CALL_LISTS: [AtomicU64; PATHS] = [const { AtomicU64::new(0) }; PATHS];
static SUBMISSIONS: [AtomicU64; PATHS] = [const { AtomicU64::new(0) }; PATHS];
static LISTS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
static SPLITS_ASKED: AtomicU64 = AtomicU64::new(0);
static SPLITS_LEFT_OUT: [AtomicU64; LEFT_OUT] = [const { AtomicU64::new(0) }; LEFT_OUT];

/// One native `ExecuteCommandLists` call of `lists` lists.
pub(crate) fn call(path: Path, lists: usize) {
    CALLS[path as usize].fetch_add(1, Ordering::Relaxed);
    CALL_LISTS[path as usize].fetch_add(lists as u64, Ordering::Relaxed);
}

/// One submission sent on `path` (one or more native calls, then a signal).
pub(crate) fn submission(path: Path) {
    SUBMISSIONS[path as usize].fetch_add(1, Ordering::Relaxed);
    crate::hang::progress();
}

/// `n` lists of `kind` in a prepared submission.
pub(crate) fn lists(kind: Kind, n: usize) {
    if n > 0 {
        LISTS[kind as usize].fetch_add(n as u64, Ordering::Relaxed);
    }
}

/// `n` splits a prepared submission asked for.
pub(crate) fn splits_asked(n: usize) {
    if n > 0 {
        SPLITS_ASKED.fetch_add(n as u64, Ordering::Relaxed);
    }
}

/// `n` asked-for splits left out, and why.
pub(crate) fn splits_left_out(why: LeftOut, n: usize) {
    if n > 0 {
        SPLITS_LEFT_OUT[why as usize].fetch_add(n as u64, Ordering::Relaxed);
    }
}

/// Counts per frame.
struct Taken {
    calls: [f64; PATHS],
    call_lists: [f64; PATHS],
    submissions: [f64; PATHS],
    lists: [f64; KINDS],
    asked: f64,
    left_out: [f64; LEFT_OUT],
}

/// The counts since the last call, per frame over `frames` frames, cleared.
fn take(frames: f64) -> Taken {
    let per = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / frames;
    Taken {
        calls: CALLS.each_ref().map(per),
        call_lists: CALL_LISTS.each_ref().map(per),
        submissions: SUBMISSIONS.each_ref().map(per),
        lists: LISTS.each_ref().map(per),
        asked: per(&SPLITS_ASKED),
        left_out: SPLITS_LEFT_OUT.each_ref().map(per),
    }
}

fn line(t: &Taken) -> String {
    let [fc, sc, mc] = t.calls;
    let [fl, sl, ml] = t.call_lists;
    let [fs, ss, ms] = t.submissions;
    let [title, prelude, uav_srv, barrier, upload] = t.lists;
    let [no_mark, behind, no_marks] = t.left_out;
    let made = t.asked - no_mark - behind - no_marks;
    format!(
        "host queue calls per frame: {:.1} (flights {fs:.1} in {fc:.1} calls of {fl:.1} lists, \
         sync {ss:.1} in {sc:.1} calls of {sl:.1} lists, marks alone {ms:.1} in {mc:.1} calls of \
         {ml:.1}); lists prepared {title:.1} title, {prelude:.1} preludes ({uav_srv:.1} UAV to \
         SRV), {barrier:.1} barrier, {upload:.1} upload; splits at UAV-to-SRV preludes asked \
         {:.1}, made {made:.1}, left out {no_mark:.1} with no mark, {behind:.1} behind a flight, \
         {no_marks:.1} with no split marks",
        fc + sc + mc,
        t.asked,
    )
}

/// The frame report's queue-call line over `frames` frames, or none when
/// off; the counts are cleared either way.
pub(crate) fn report(frames: f64) -> Option<String> {
    let t = take(frames.max(1.0));
    on().then(|| line(&t))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line names each path's submissions, calls and lists, the lists
    /// by kind, and takes the splits left out from those asked for.
    #[test]
    fn queue_calls_line_names_paths_kinds_and_splits() {
        let t = Taken {
            calls: [2.5, 0.5, 0.0],
            call_lists: [13.0, 1.5, 0.0],
            submissions: [2.0, 0.5, 0.0],
            lists: [4.0, 2.0, 1.0, 0.0, 0.5],
            asked: 1.0,
            left_out: [0.0, 1.0, 0.0],
        };
        let l = line(&t);
        assert!(l.starts_with("host queue calls per frame: 3.0 "), "{l}");
        assert!(l.contains("flights 2.0 in 2.5 calls of 13.0 lists"), "{l}");
        assert!(l.contains("sync 0.5 in 0.5 calls of 1.5 lists"), "{l}");
        assert!(
            l.contains("4.0 title, 2.0 preludes (1.0 UAV to SRV), 0.0 barrier, 0.5 upload"),
            "{l}"
        );
        assert!(
            l.contains("asked 1.0, made 0.0, left out 0.0 with no mark, 1.0 behind a flight"),
            "{l}"
        );
    }
}
