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
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn asked(name: &str, cell: &std::sync::OnceLock<bool>) -> bool {
    *cell.get_or_init(|| crate::switch::on(name))
}

/// Whether the labels are kept (`MANGROVE_GPU_ACCESS=1`, or the proof or the
/// census, which need them).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_GPU_ACCESS") || proof_on() || census_on())
}

/// `MANGROVE_GPU_ACCESS_PROOF=1`: [`proves_unwritten`] answers.
pub fn proof_on() -> bool {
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
         {:.2} recorded, {:.2} CPU reads proved unwritten by a flight's writes (MANGROVE_GPU_ACCESS_PROOF {})",
        kept.len(),
        n[0] as f64 / frames.max(f64::MIN_POSITIVE),
        n[1] as f64 / frames.max(f64::MIN_POSITIVE),
        if proof_on() { "on" } else { "off" },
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
}
