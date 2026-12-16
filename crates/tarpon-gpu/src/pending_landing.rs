//! What a preparation behind a flight in the air has put off to that
//! flight's landing (`TARPON_REFRESH_BEHIND=1`, the ledger of
//! `host::flight`), so that nothing else in the preparation, or the launch,
//! goes on as if it had been done.
//!
//! - **Ranges**: the refresh of a host copy queued on the flight's landing is
//!   counted done at once (`Batch::note_flushed`), but the copy's bytes are
//!   the old ones until the landing. A declared shader write over such a
//!   range took its `before` snapshot of those old bytes (the host copy it
//!   diffs against at the copy-back), and the bytes the landing then
//!   refreshed all looked written by the shaders: put back over title
//!   memory at the copy-back, over what the title wrote after the landing's
//!   copy. A write over a range put off is put off with it
//!   ([`overlaps`]), as one that meets what the flight writes is.
//! - **Fences**: the flights a preparation queued something on. The launch
//!   that follows must wait for the newest of them on the GPU, or land it
//!   first ([`must_land`]); a launch that did neither (a path that cleared
//!   its wait, a flight the wait value does not reach) read the copies
//!   before the landing refreshed them.
//!
//! Plain `std`; the decisions are tested everywhere.

use std::collections::HashMap;
use std::sync::Mutex;

type PutOff = HashMap<usize, Vec<(usize, usize)>>;

static RANGES: Mutex<Option<PutOff>> = Mutex::new(None);

thread_local! {
    /// Fences of the flights this thread's preparation queued something on.
    static FENCES: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn ranges<R>(f: impl FnOnce(&mut PutOff) -> R) -> R {
    let mut g = RANGES.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(HashMap::new))
}

/// `ranges` of the copy `key` are put off to a landing.
pub(crate) fn add(key: usize, put_off: &[(usize, usize)]) {
    if put_off.is_empty() {
        return;
    }
    ranges(|m| m.entry(key).or_default().extend_from_slice(put_off));
}

/// The landing refreshed `done` of the copy `key`: what they cover is no
/// longer put off.
pub(crate) fn remove(key: usize, done: &[(usize, usize)]) {
    ranges(|m| {
        if let Some(v) = m.get_mut(&key) {
            v.retain(|&(f, t)| !done.iter().any(|&(df, dt)| df <= f && t <= dt));
            if v.is_empty() {
                m.remove(&key);
            }
        }
    });
}

/// Whether `[from, to)` of the copy `key` meets a range put off.
pub(crate) fn overlaps(key: usize, from: usize, to: usize) -> bool {
    ranges(|m| {
        m.get(&key)
            .is_some_and(|v| v.iter().any(|&(f, t)| f < to && from < t))
    })
}

/// This preparation queued something on the flight of `fence`.
pub(crate) fn note_fence(fence: u64) {
    FENCES.with(|f| f.borrow_mut().push(fence));
}

/// The newest flight this preparation queued something on, forgotten.
pub(crate) fn take_newest_fence() -> Option<u64> {
    FENCES.with(|f| std::mem::take(&mut *f.borrow_mut()).into_iter().max())
}

/// Whether a launch with GPU wait `wait` (the landing signal now at `landed`)
/// must land first: it queued something on the flight of `need`, which has not
/// landed and which the wait does not reach.
pub(crate) fn must_land(need: Option<u64>, wait: Option<u64>, landed: u64) -> bool {
    need.is_some_and(|n| n > landed && wait.is_none_or(|w| w < n))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_over_a_refresh_put_off_is_put_off_with_it() {
        let key = 0x1000;
        add(key, &[(100, 200), (400, 500)]);
        assert!(overlaps(key, 150, 160));
        assert!(overlaps(key, 190, 250));
        assert!(!overlaps(key, 200, 400));
        assert!(!overlaps(0x2000, 150, 160), "another copy");
        // The landing refreshed the first range: only the second is put off.
        remove(key, &[(100, 200)]);
        assert!(!overlaps(key, 150, 160));
        assert!(overlaps(key, 450, 460));
        remove(key, &[(0, 1000)]);
        assert!(!overlaps(key, 450, 460));
    }

    #[test]
    fn a_launch_lands_first_when_its_wait_does_not_reach_what_it_queued_on() {
        // Nothing queued, or already landed: no.
        assert!(!must_land(None, None, 5));
        assert!(!must_land(Some(5), None, 5));
        // Queued on flight 7, not landed: the wait must be at 7 or more.
        assert!(must_land(Some(7), None, 5));
        assert!(must_land(Some(7), Some(6), 5));
        assert!(!must_land(Some(7), Some(7), 5));
        assert!(!must_land(Some(7), Some(9), 5));
    }

    #[test]
    fn the_newest_flight_queued_on_is_taken_once() {
        note_fence(3);
        note_fence(9);
        note_fence(5);
        assert_eq!(take_newest_fence(), Some(9));
        assert_eq!(take_newest_fence(), None);
    }
}
