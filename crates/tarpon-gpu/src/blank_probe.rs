//! Plain 8-bit textures that were uploaded blank (video planes) and are
//! looked at again while their tracker says nothing changed
//! (`TARPON_BLANK_PROBE=1`, off by default).
//!
//! A movie's planes (Y, U, V as `R8_UNORM`, U and V half the size of Y) are
//! uploaded as all zeros when the title makes them, long before its decoder
//! writes the first frame. Zero planes convert to solid green
//! (Y = U = V = 0 gives 0, 135, 0), so a plane whose first content the
//! tracker never reports stays green for as long as it is sampled. A
//! tracked texture is not read while its tracker is clean; this reads a few
//! 64-byte pieces of one that was blank at its last upload, spread over its
//! memory, and makes it refresh whole when one is not zero.
//!
//! Cost: nothing with the switch off. On, a tracked texture of one byte an
//! element and at least [`MIN_BYTES`] that was blank at its last upload
//! costs [`POINTS`] small reads of title memory at each refresh that finds
//! its tracker clean; any other texture one comparison.
//!
//! shortcut: a write that misses all [`POINTS`] pieces is found by the
//! tracker or not at all. Plain std, so the tests run everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

/// Smallest texture (bytes of its memory) that counts as a plane: a movie's
/// chroma planes at 640x360 are 230 KB; glyph atlases and masks are smaller
/// or have other element sizes.
pub(crate) const MIN_BYTES: u64 = 192 << 10;

/// Pieces read from a blank texture's memory, spread over it.
pub(crate) const POINTS: usize = 8;

/// Bytes of one piece.
pub(crate) const PIECE: usize = 64;

/// Whether `TARPON_BLANK_PROBE` is on (`1`).
pub(crate) fn value_is_on(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

#[cfg(test)]
thread_local! {
    /// A test's own answer for [`on`] on its thread.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// [`value_is_on`] for the environment, read once.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| value_is_on(std::env::var_os("TARPON_BLANK_PROBE").as_deref()))
}

/// Whether a texture of `element_bytes` bytes an element, `block` texels
/// to a block side and `bytes` of memory may be a video plane.
pub(crate) fn candidate(element_bytes: u32, block: u32, bytes: u64) -> bool {
    element_bytes == 1 && block == 1 && bytes >= MIN_BYTES
}

/// Whether `bytes` are all zero.
pub(crate) fn all_zero(bytes: &[u8]) -> bool {
    // Wide words first: the whole of a plane is read once, at its upload.
    // SAFETY: any bytes are valid u64s.
    let (head, words, tail) = unsafe { bytes.align_to::<u64>() };
    head.iter().all(|&b| b == 0) && words.iter().all(|&w| w == 0) && tail.iter().all(|&b| b == 0)
}

/// The offsets (from the start of the memory) of the [`POINTS`] pieces of a
/// span `[first, end)`: the first, the last, and the rest evenly between,
/// every one aligned down to [`PIECE`] and wholly inside the span. Empty
/// for a span shorter than a piece.
pub(crate) fn points(first: usize, end: usize) -> Vec<usize> {
    if end < first.saturating_add(PIECE) {
        return Vec::new();
    }
    let last = end - PIECE;
    (0..POINTS)
        .map(|i| {
            let at = first + (last - first) * i / (POINTS - 1);
            // Aligned down, but not below the span's start.
            (at & !(PIECE - 1)).max(first)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_off_unless_asked_for() {
        assert!(!value_is_on(None));
        assert!(!value_is_on(Some("0".as_ref())));
        assert!(!value_is_on(Some("".as_ref())));
        assert!(value_is_on(Some("1".as_ref())));
    }

    #[test]
    fn only_big_one_byte_textures_are_planes() {
        assert!(candidate(1, 1, 2 << 20));
        assert!(candidate(1, 1, MIN_BYTES));
        assert!(!candidate(1, 1, MIN_BYTES - 1));
        // Colour, 4 bytes, block-compressed (one byte a block is BC4's 8
        // bytes, never 1, but a block side other than 1 says it anyway).
        assert!(!candidate(4, 1, 8 << 20));
        assert!(!candidate(1, 4, 8 << 20));
    }

    #[test]
    fn zero_is_found_anywhere_in_the_bytes() {
        let mut v = vec![0u8; 1000];
        assert!(all_zero(&v));
        assert!(all_zero(&[]));
        for at in [0, 1, 7, 8, 500, 997, 999] {
            v[at] = 1;
            assert!(!all_zero(&v), "{at}");
            // And a view that starts off the word boundary.
            assert!(!all_zero(&v[at.min(3)..]), "{at}");
            v[at] = 0;
        }
    }

    #[test]
    fn the_pieces_are_spread_over_the_span_and_inside_it() {
        let p = points(0, 1 << 20);
        assert_eq!(p.len(), POINTS);
        assert_eq!(p[0], 0);
        assert_eq!(*p.last().unwrap(), (1 << 20) - PIECE);
        assert!(p.windows(2).all(|w| w[0] < w[1]));
        assert!(p.iter().all(|&a| a % PIECE == 0));
        // A span that does not start on a piece keeps its pieces inside.
        let p = points(100, 100_000);
        assert!(p.iter().all(|&a| a >= 100 && a + PIECE <= 100_000), "{p:?}");
        // Short spans: one piece fits exactly; less gives none.
        assert_eq!(points(5, 5 + PIECE).len(), POINTS);
        assert!(points(5, 5 + PIECE - 1).is_empty());
        assert!(points(0, 0).is_empty());
    }
}
