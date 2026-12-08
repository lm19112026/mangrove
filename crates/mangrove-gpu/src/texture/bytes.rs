//! What texture refreshes read and stage, per frame (`MANGROVE_TEXTURE_BYTES=1`,
//! off by default). The frame line's "textures ... MB" counts the bytes a
//! refresh read: for a texture with no tracker, its whole memory at every
//! refresh that compares it with the copy it keeps, changed or not; for a
//! tracked one, only the bytes of the pages that changed. Neither is what
//! reaches the host GPU. This line splits it: the compared refreshes (and of
//! them those over title memory read in place, which
//! `MANGROVE_DIRECT_TEXTURES_TRACKED` lets the guards track), the tracked
//! reads, and the bytes detiled into staging for the host textures.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the counts are kept (`MANGROVE_TEXTURE_BYTES=1`).
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_TEXTURE_BYTES"))
}

/// [`COUNTS`]' entries.
#[derive(Clone, Copy)]
enum C {
    Compared,
    ComparedBytes,
    InPlace,
    InPlaceBytes,
    Changed,
    Read,
    ReadBytes,
    Staged,
    StagedBytes,
    MadeTracked,
    MadeUntracked,
    MadeInPlace,
}

const N: usize = C::MadeInPlace as usize + 1;

/// The parts of a texture refresh's upload work that [`time`] splits
/// (`MANGROVE_TEXTURE_BYTES=1`; no diagnostics feature needed).
#[derive(Clone, Copy)]
pub(super) enum Part {
    /// Reading the changed title pages (taking them, copying them).
    Read,
    /// Hashing spans to see whether they changed.
    Hash,
    /// Taking staging space (`staging_space`, a chunk's lock, new chunks).
    Space,
    /// The CPU detile into staging.
    Detile,
    /// Recording the copies of the staged bytes into the host texture.
    Copies,
}

const PARTS: usize = Part::Copies as usize + 1;
const PART_NAMES: [&str; PARTS] = [
    "reading changed pages",
    "hashing",
    "taking staging space",
    "detiling",
    "recording copies",
];

/// Nanoseconds and calls of each part since the last frame report. The
/// refreshes run on several threads (the texture workers, the submit
/// worker), so the sums are thread time, not elapsed time.
static PART_NS: [[AtomicU64; 2]; PARTS] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; PARTS];

/// Times a part until dropped; nothing with the counts off.
pub(super) struct Timer(Option<(Part, std::time::Instant)>);

pub(super) fn time(part: Part) -> Timer {
    Timer(on().then(|| (part, std::time::Instant::now())))
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some((part, started)) = self.0.take() {
            let p = &PART_NS[part as usize];
            p[0].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            p[1].fetch_add(1, Relaxed);
        }
    }
}

/// Since the last frame report.
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Relaxed);
}

/// An untracked texture's `size` bytes compared with its kept copy; whether
/// its memory is read in place, and whether the compare found a change.
pub(super) fn compared(size: usize, in_place: bool, changed: bool) {
    if !on() {
        return;
    }
    add(C::Compared, 1);
    add(C::ComparedBytes, size as u64);
    if in_place {
        add(C::InPlace, 1);
        add(C::InPlaceBytes, size as u64);
    }
    if changed {
        add(C::Changed, 1);
    }
}

/// A tracked texture's refresh read `bytes` of the pages that changed.
pub(super) fn tracked_read(bytes: usize) {
    if !on() {
        return;
    }
    add(C::Read, 1);
    add(C::ReadBytes, bytes as u64);
}

/// A detile wrote `bytes` into staging (the rows of the subresources it
/// detiled), to be copied into a host texture.
pub(super) fn staged(bytes: u64) {
    if !on() {
        return;
    }
    add(C::Staged, 1);
    add(C::StagedBytes, bytes);
}

/// A texture's staging was made: tracked, or not (and then whether over
/// memory read in place).
pub(super) fn made(tracked: bool, in_place: bool) {
    if !on() {
        return;
    }
    add(
        if tracked {
            C::MadeTracked
        } else if in_place {
            C::MadeInPlace
        } else {
            C::MadeUntracked
        },
        1,
    );
}

/// The frame report's line, per frame over `frames`; nothing with the
/// switch off.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let c = COUNTS.each_ref().map(|a| a.swap(0, Relaxed));
    let parts: Vec<String> = PART_NS
        .iter()
        .zip(PART_NAMES)
        .map(|(p, name)| {
            let (ns, calls) = (p[0].swap(0, Relaxed), p[1].swap(0, Relaxed));
            format!(
                "{name} {:.2} ms ({:.1} calls)",
                ns as f64 / 1e6 / frames,
                calls as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "texture upload work per frame, thread time summed over the workers (MANGROVE_TEXTURE_BYTES=1): {}",
        parts.join(", ")
    );
    let n = |k: C| c[k as usize] as f64 / frames;
    let mb = |k: C| c[k as usize] as f64 / 1e6 / frames;
    tracing::info!(
        "texture refreshes per frame (MANGROVE_TEXTURE_BYTES=1): compared whole with their kept copy (no \
         tracker) {:.1} for {:.1} MB, {:.1} of them changed; of them over title memory read in place {:.1} \
         for {:.1} MB (MANGROVE_DIRECT_TEXTURES_TRACKED {}); tracked, read where their pages changed {:.1} \
         for {:.1} MB; detiled into staging for the host textures {:.1} times, {:.1} MB; stagings made \
         {:.1} tracked, {:.1} untracked over memory read in place, {:.1} untracked elsewhere",
        n(C::Compared),
        mb(C::ComparedBytes),
        n(C::Changed),
        n(C::InPlace),
        mb(C::InPlaceBytes),
        if crate::watch::direct_textures_tracked() {
            "on"
        } else {
            "off"
        },
        n(C::Read),
        mb(C::ReadBytes),
        n(C::Staged),
        mb(C::StagedBytes),
        n(C::MadeTracked),
        n(C::MadeInPlace),
        n(C::MadeUntracked),
    );
}
