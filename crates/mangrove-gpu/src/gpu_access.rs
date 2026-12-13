//! The console's GPU-access labels of title memory
//! (`MANGROVE_GPU_ACCESS=1`, off by default).
//!
//! The protection word of `XMemVirtualAlloc` carries, above the host's bits
//! (`0x1ff`), what the console GPU may do with the memory: the HLE used to drop
//! those bits when it made the host reservation. With the switch it tells
//! them here ([`record`]) and takes them back when the memory is released
//! ([`forget`]), so the table holds only memory the title has now.
//!
//! The label that proves something is "GPU execute-read" (bit
//! [`EXECUTE_READ`] set, [`READ_WRITE`] clear): memory the console GPU only
//! reads, so no shader of ours writes it. `MANGROVE_GPU_ACCESS_PROOF=1`
//! (implies the labels) uses that in D3: a preparation that reads such memory
//! on the CPU has nothing to wait for in a flight in the air, whatever that
//! flight writes elsewhere ([`proves_unwritten`], `host::flight`'s
//! `before_cpu_read` and `conflicts_refresh`). The proof is only as good as
//! the label: `MANGROVE_GPU_ACCESS_CENSUS=1` logs every distinct protection
//! word with the sizes it came with, to confirm on the title that only the
//! memory meant (the transient pool) carries execute-read before the proof is
//! trusted.

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The console's GPU execute-read bit of a protection word.
pub const EXECUTE_READ: u32 = 0x8000;
/// The console's GPU read-write bit.
pub const READ_WRITE: u32 = 0x2000;

/// Reservations and their labels: start -> (length, protection word).
static LABELS: RwLock<BTreeMap<usize, (usize, u32)>> = RwLock::new(BTreeMap::new());

/// Labels recorded and ranges proved since the start (the frame report).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Tests: labels and proof on, whatever the environment says.
#[cfg(test)]
pub(crate) static TEST_FORCE: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Tests: [`fill_mode`] as 0 the environment, else `Fill` as `u8 + 1`.
#[cfg(test)]
pub(crate) static TEST_FILL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `MANGROVE_FILL_AT_CLOSE`: what a constant fill from memory labelled
/// execute-read does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fill {
    /// At submission, in the preparation, as always.
    Off,
    /// When the list is closed (`=1`).
    Close,
    /// `=check`: at close and in the preparation as well, which compares the
    /// bytes and counts those that differ.
    Check,
}

/// [`Fill`] for the value of `MANGROVE_FILL_AT_CLOSE` and whether
/// `MANGROVE_GPU_ACCESS_PROOF` is on (the switch is effective only with it).
pub fn parse_fill(value: Option<&str>, proof: bool) -> Fill {
    match value.map(str::trim) {
        _ if !proof => Fill::Off,
        Some("check") => Fill::Check,
        Some("" | "0" | "off") | None => Fill::Off,
        Some(_) => Fill::Close,
    }
}

/// The mode of this run (`MANGROVE_FILL_AT_CLOSE=1|check`, off by default,
/// effective only with `MANGROVE_GPU_ACCESS_PROOF=1`).
pub fn fill_mode() -> Fill {
    #[cfg(test)]
    match TEST_FILL.load(Ordering::Acquire) {
        0 => {}
        1 => return Fill::Off,
        2 => return Fill::Close,
        _ => return Fill::Check,
    }
    static MODE: std::sync::OnceLock<Fill> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = std::env::var("MANGROVE_FILL_AT_CLOSE").ok();
        let mode = parse_fill(asked.as_deref(), proof_on());
        if asked.is_some() && mode == Fill::Off && !proof_on() {
            tracing::warn!("MANGROVE_FILL_AT_CLOSE needs MANGROVE_GPU_ACCESS_PROOF=1: off");
        }
        mode
    })
}

#[cfg(windows)]
/// A constant fill was made at close (`len` bytes).
pub(crate) fn note_filled_at_close(len: usize) {
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    COUNTS[3].fetch_add(len as u64, Ordering::Relaxed);
}

#[cfg(any(windows, test))]
/// `MANGROVE_FILL_AT_CLOSE=check`, at submission: the bytes the close-time
/// copy at `dst` holds against title memory at `src` now; a difference is
/// counted and the first few are logged. The title wrote the constants after
/// the list was closed, which would make the fill at close wrong.
pub(crate) fn check_filled(dst: usize, src: usize, len: usize) -> bool {
    COUNTS[4].fetch_add(1, Ordering::Relaxed);
    // SAFETY: `dst` is the list's own scratch (alive until it is reset),
    // `src` title memory the title keeps while the list is submitted.
    let same = unsafe {
        std::slice::from_raw_parts(dst as *const u8, len)
            == std::slice::from_raw_parts(src as *const u8, len)
    };
    if !same {
        let n = COUNTS[5].fetch_add(1, Ordering::Relaxed);
        if n < 5 {
            tracing::warn!(
                src = format_args!("{src:#x}"),
                len,
                "MANGROVE_FILL_AT_CLOSE=check: the bytes changed between the list's close and its submission"
            );
        }
    }
    same
}

fn asked(name: &str, cell: &std::sync::OnceLock<bool>) -> bool {
    *cell.get_or_init(|| crate::switch::on(name))
}

/// Whether the labels are kept (`MANGROVE_GPU_ACCESS=1`, or the proof or the
/// census, which need them).
pub fn on() -> bool {
    #[cfg(test)]
    if TEST_FORCE.load(Ordering::Acquire) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_GPU_ACCESS") || proof_on() || census_on())
}

/// `MANGROVE_GPU_ACCESS_PROOF=1`: [`proves_unwritten`] answers.
pub fn proof_on() -> bool {
    #[cfg(test)]
    if TEST_FORCE.load(Ordering::Acquire) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    asked("MANGROVE_GPU_ACCESS_PROOF", &ON)
}

fn census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    asked("MANGROVE_GPU_ACCESS_CENSUS", &ON)
}

/// Keeps `protect` (the title's whole protection word) for
/// `[at, at + len)`, over any label there before.
pub fn record(at: usize, len: usize, protect: u32) {
    if !on() || len == 0 {
        return;
    }
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    if census_on() {
        static SEEN: std::sync::Mutex<BTreeMap<u32, u64>> = std::sync::Mutex::new(BTreeMap::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let n = seen.entry(protect).or_insert(0);
        *n += 1;
        if *n <= 3 {
            tracing::info!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                protect = format_args!("{protect:#x}"),
                gpu_bits = format_args!("{:#x}", protect & !0x1ff),
                "gpu access census (MANGROVE_GPU_ACCESS_CENSUS=1)"
            );
        }
    }
    let mut labels = LABELS.write().unwrap_or_else(|e| e.into_inner());
    set(&mut labels, at, len, protect);
}

/// Replaces the labels over `[at, at + len)` by one word, cutting entries it
/// partly covers.
fn set(labels: &mut BTreeMap<usize, (usize, u32)>, at: usize, len: usize, protect: u32) {
    remove(labels, at, len);
    labels.insert(at, (len, protect));
}

/// Takes `[at, at + len)` out of the labels, keeping the parts of entries
/// that lie outside it.
fn remove(labels: &mut BTreeMap<usize, (usize, u32)>, at: usize, len: usize) {
    let end = at.saturating_add(len);
    let hit: Vec<usize> = labels
        .range(..end)
        .filter(|&(&s, &(l, _))| s.saturating_add(l) > at)
        .map(|(&s, _)| s)
        .collect();
    for s in hit {
        let (l, word) = labels.remove(&s).expect("listed");
        let e = s.saturating_add(l);
        if s < at {
            labels.insert(s, (at - s, word));
        }
        if e > end {
            labels.insert(end, (e - end, word));
        }
    }
}

/// The memory at `at` is released: `len` 0 is the whole reservation that
/// starts there (a release names no size).
pub fn forget(at: usize, len: usize) {
    if !on() {
        return;
    }
    let mut labels = LABELS.write().unwrap_or_else(|e| e.into_inner());
    let len = if len == 0 {
        labels.get(&at).map_or(0, |&(l, _)| l)
    } else {
        len
    };
    if len > 0 {
        remove(&mut labels, at, len);
    }
}

/// The protection word of the one entry that holds all of `[at, at + len)`.
pub fn label(at: usize, len: usize) -> Option<u32> {
    let labels = LABELS.read().unwrap_or_else(|e| e.into_inner());
    let (&start, &(l, word)) = labels.range(..=at).next_back()?;
    (at.saturating_add(len) <= start.saturating_add(l)).then_some(word)
}

/// Whether `[at, at + len)` lies wholly in memory labelled GPU execute-read
/// and not read-write.
pub fn in_execute_read(at: usize, len: usize) -> bool {
    label(at, len).is_some_and(|w| w & EXECUTE_READ != 0 && w & READ_WRITE == 0)
}

/// `MANGROVE_GPU_ACCESS_PROOF=1`: whether no shader writes `[at, at + len)`,
/// by its label, so a CPU read of it conflicts with no flight in the air.
pub fn proves_unwritten(at: usize, len: usize) -> bool {
    if !proof_on() || len == 0 {
        return false;
    }
    let proved = in_execute_read(at, len);
    if proved {
        COUNTS[1].fetch_add(1, Ordering::Relaxed);
    }
    proved
}

#[cfg(windows)]
/// The frame report's line; none with the labels off.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !on() {
        return None;
    }
    let n = COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let kept = LABELS.read().unwrap_or_else(|e| e.into_inner());
    let exec = kept
        .values()
        .filter(|&&(_, w)| w & EXECUTE_READ != 0 && w & READ_WRITE == 0)
        .count();
    Some(format!(
        "console GPU-access labels (MANGROVE_GPU_ACCESS=1): {} reservations kept, {exec} execute-read; per frame \
         {:.2} recorded, {:.2} CPU reads proved unwritten by a flight's writes (MANGROVE_GPU_ACCESS_PROOF {}); \
         constant fills at list close (MANGROVE_FILL_AT_CLOSE {:?}) {:.2} of {:.0} bytes, checked at submission {:.2}, \
         bytes changed since the close {:.2}",
        kept.len(),
        n[0] as f64 / frames.max(f64::MIN_POSITIVE),
        n[1] as f64 / frames.max(f64::MIN_POSITIVE),
        if proof_on() { "on" } else { "off" },
        fill_mode(),
        n[2] as f64 / frames.max(f64::MIN_POSITIVE),
        n[3] as f64 / frames.max(f64::MIN_POSITIVE),
        n[4] as f64 / frames.max(f64::MIN_POSITIVE),
        n[5] as f64 / frames.max(f64::MIN_POSITIVE),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fresh() -> BTreeMap<usize, (usize, u32)> {
        BTreeMap::new()
    }

    /// A range is proved only inside one entry that is execute-read and not
    /// read-write; a label set over part of an entry cuts it, and a release
    /// takes the labels with it.
    #[test]
    fn labels_cut_and_prove_only_what_they_name() {
        let mut l = fresh();
        set(&mut l, 0x1000, 0x4000, 0x8404);
        set(&mut l, 0x9000, 0x1000, 0x2004);
        let word = |l: &BTreeMap<usize, (usize, u32)>, at: usize, len: usize| {
            let (&s, &(n, w)) = l.range(..=at).next_back()?;
            (at + len <= s + n).then_some(w)
        };
        assert_eq!(word(&l, 0x1000, 0x4000), Some(0x8404));
        assert_eq!(word(&l, 0x2000, 0x10), Some(0x8404));
        assert_eq!(word(&l, 0x4ff0, 0x20), None, "crosses the end of the entry");
        assert_eq!(word(&l, 0x9000, 8), Some(0x2004));
        // A plain commit in the middle splits the entry in three.
        set(&mut l, 0x2000, 0x1000, 0x4);
        assert_eq!(word(&l, 0x1000, 0x1000), Some(0x8404));
        assert_eq!(word(&l, 0x2000, 0x1000), Some(0x4));
        assert_eq!(word(&l, 0x3000, 0x2000), Some(0x8404));
        assert_eq!(word(&l, 0x1800, 0x1000), None, "spans two entries");
        remove(&mut l, 0x1000, 0x4000);
        assert_eq!(word(&l, 0x1000, 8), None);
        assert_eq!(l.len(), 1);
    }

    /// The execute-read test: the bit set, read-write clear.
    #[test]
    fn only_execute_read_without_write_is_unwritten() {
        let ok = |w: u32| w & EXECUTE_READ != 0 && w & READ_WRITE == 0;
        assert!(ok(0x8404));
        assert!(!ok(0x8000 | 0x2000));
        assert!(!ok(0x2004));
        assert!(!ok(0x4));
    }

    /// With the switches off nothing is kept and nothing is proved.
    #[test]
    fn off_by_default_keeps_and_proves_nothing() {
        if on() {
            return; // the environment asks for the labels
        }
        record(0x7000_0000, 0x1000, 0x8404);
        assert_eq!(label(0x7000_0000, 8), None);
        assert!(!proves_unwritten(0x7000_0000, 8));
    }

    /// `MANGROVE_FILL_AT_CLOSE`: only with the proof switch, `1` fills at
    /// close, `check` also at submission, anything off leaves it as before.
    #[test]
    fn the_fill_mode_needs_the_proof_switch() {
        assert_eq!(parse_fill(Some("1"), false), Fill::Off);
        assert_eq!(parse_fill(Some("check"), false), Fill::Off);
        assert_eq!(parse_fill(Some("1"), true), Fill::Close);
        assert_eq!(parse_fill(Some("check"), true), Fill::Check);
        assert_eq!(parse_fill(Some("0"), true), Fill::Off);
        assert_eq!(parse_fill(None, true), Fill::Off);
    }

    /// The check counts bytes that changed between the close and the
    /// submission, and none when they are the same.
    #[test]
    fn the_check_counts_only_changed_bytes() {
        let src = vec![7u8; 64];
        let mut dst = src.clone();
        let before = COUNTS[5].load(Ordering::Relaxed);
        assert!(check_filled(
            dst.as_ptr() as usize,
            src.as_ptr() as usize,
            64
        ));
        dst[13] = 1;
        assert!(!check_filled(
            dst.as_ptr() as usize,
            src.as_ptr() as usize,
            64
        ));
        assert_eq!(COUNTS[5].load(Ordering::Relaxed) - before, 1);
    }
}
