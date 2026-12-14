//! `MANGROVE_SLICE=1` (off by default): a host submission taken while no
//! flight is in the air runs as growing slices (flights of their own, in
//! order) instead of one flight, so the GPU starts after the preparation of
//! the first slice only and the next slices are prepared behind it.
//!
//! Exact: the slices are the segments of the piece in the same order, each
//! with the barrier flag it had; this is what the queue already does for
//! copy-ordered parts and what the uncoalesced pump did before segments were
//! joined. A cut is only made in front of a segment with no barrier flag: a
//! flag is set where the segment waits on an earlier segment's deferred
//! bottom-of-pipe write inside the piece, or behind a fence barrier, and such
//! a dependency never crosses a cut.

use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MANGROVE_SLICE");
        if on {
            tracing::info!(
                "a host submission taken with no flight in the air runs as growing slices (MANGROVE_SLICE=1)"
            );
        }
        on
    })
}

/// Pieces cut, and the slices they became.
static COUNTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The indices at which a piece of `barriers.len()` segments is cut into
/// slices of growing size: the first holds about an eighth of the segments,
/// each next about twice the one before, the cut moved forward to the next
/// segment without a barrier flag. Empty when the piece stays whole.
pub(crate) fn cuts(barriers: &[bool]) -> Vec<usize> {
    let n = barriers.len();
    let mut out = Vec::new();
    if n < 4 {
        return out;
    }
    let mut size = (n / 8).max(1);
    let mut at = 0usize;
    loop {
        let mut cut = at + size;
        while cut < n && barriers[cut] {
            cut += 1;
        }
        // The rest is not worth a flight of its own when it is no larger
        // than the slice just cut.
        if cut >= n || n - cut <= size {
            break;
        }
        out.push(cut);
        at = cut;
        size *= 2;
    }
    out
}

/// Runs `segments` through `run` whole, or in slices.
pub(crate) fn run_sliced<T>(
    segments: Vec<T>,
    barriers: Vec<bool>,
    mut run: impl FnMut(Vec<T>, Vec<bool>),
) {
    let cuts = cuts(&barriers);
    if cuts.is_empty() {
        run(segments, barriers);
        return;
    }
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(cuts.len() as u64 + 1, Ordering::Relaxed);
    let mut segs = segments.into_iter();
    let mut bars = barriers.into_iter();
    let mut start = 0;
    for end in cuts {
        run(
            segs.by_ref().take(end - start).collect(),
            bars.by_ref().take(end - start).collect(),
        );
        start = end;
    }
    run(segs.collect(), bars.collect());
}

pub(crate) fn line(frames: f64) -> Option<String> {
    let [pieces, slices] = COUNTS.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    (enabled() && pieces > 0).then(|| {
        format!(
            "MANGROVE_SLICE=1: pieces cut per frame {:.1}, into {:.1} slices",
            pieces as f64 / frames,
            slices as f64 / frames
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(barriers: &[bool]) {
        let cuts = cuts(barriers);
        let mut last = 0;
        for &c in &cuts {
            assert!(c > last && c < barriers.len());
            assert!(!barriers[c], "a cut in front of a barrier flag");
            last = c;
        }
        let parts: Vec<(Vec<usize>, Vec<bool>)> = {
            let mut out = Vec::new();
            run_sliced((0..barriers.len()).collect(), barriers.to_vec(), |s, b| {
                out.push((s, b))
            });
            out
        };
        let flat: Vec<usize> = parts.iter().flat_map(|p| p.0.clone()).collect();
        let flags: Vec<bool> = parts.iter().flat_map(|p| p.1.clone()).collect();
        assert_eq!(flat, (0..barriers.len()).collect::<Vec<_>>());
        assert_eq!(flags, barriers);
    }

    #[test]
    fn small_pieces_stay_whole() {
        assert!(cuts(&[false; 3]).is_empty());
        check(&[false; 3]);
    }

    #[test]
    fn long_piece_grows() {
        let c = cuts(&[false; 70]);
        assert_eq!(c, vec![8, 24]);
        check(&[false; 70]);
    }

    #[test]
    fn never_cuts_before_a_flag() {
        let mut b = vec![false; 70];
        b[8..30].fill(true);
        assert_eq!(cuts(&b), vec![30, 46]);
        check(&b);
        let all = vec![true; 70];
        assert!(cuts(&all).is_empty());
        check(&all);
    }

    #[test]
    fn order_and_flags_survive_any_pattern() {
        for n in 0..200usize {
            let b: Vec<bool> = (0..n).map(|i| (i * 7 + n) % 5 == 0).collect();
            check(&b);
        }
    }
}
