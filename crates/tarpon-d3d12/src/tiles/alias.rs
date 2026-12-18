//! Which heap tiles can be reached through two addresses at this moment
//! (`TARPON_D3D12_WAIT_BOUNDARY=cond`, [`super::reserved::boundary_for_wait`]).
//!
//! On Metal a heap tile written through one address (the heap's own Metal
//! buffer, which every buffer placed in the heap is a window into, or a page
//! of a sparse buffer that maps it) is read stale through another by work
//! submitted right after, unless an event sits between the two (`tests/tiles.rs`).
//! A tile with one address cannot show that. So the queue's `Wait` needs the
//! event boundary only while some tile has two:
//!
//! - it is mapped at two pages of reserved buffers (`mapped >= 2`), or
//! - it is mapped at one page and a buffer placed in its heap covers it
//!   (`mapped >= 1 && placed >= 1`).
//!
//! Buffers placed in one heap are windows into the same Metal buffer, so
//! several of them over a tile are one address (`placed` counts them, only
//! to know when the last is gone).
//!
//! Every way a tile gets or loses a view goes through [`map_changed`]
//! (a reserved buffer's mapping table changes; `copy` and `update` both end
//! there), [`reserved_dropped`] (a reserved buffer with its table), and
//! [`placed_added`] / [`placed_removed`] (a placed buffer made / dropped). A
//! mapping is also an event boundary of its own (`reserved::mapped`: signal
//! and wait on the tiles event around the page changes), so a tile that
//! loses its second address was ordered when it did.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

type Handle = u64;

#[derive(Default, Clone, Copy)]
struct Views {
    /// Pages of reserved buffers that show the tile.
    mapped: u32,
    /// Buffers placed in the heap that cover the tile.
    placed: u32,
}

impl Views {
    fn aliased(self) -> bool {
        self.mapped >= 2 || (self.mapped >= 1 && self.placed >= 1)
    }
    fn is_empty(self) -> bool {
        self.mapped == 0 && self.placed == 0
    }
}

#[derive(Default)]
struct State {
    tiles: HashMap<(Handle, u64), Views>,
    /// Tiles for which [`Views::aliased`] holds.
    aliased: u64,
    /// Of them, mapped twice or more / mapped and placed.
    twice: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// [`State::aliased`] for a read without the lock.
static ALIASED: AtomicU64 = AtomicU64::new(0);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let r = f(s.get_or_insert_with(State::default));
    ALIASED.store(s.as_ref().map_or(0, |s| s.aliased), Ordering::Release);
    r
}

impl State {
    fn edit(&mut self, key: (Handle, u64), change: impl FnOnce(&mut Views)) {
        let e = self.tiles.entry(key).or_default();
        let before = *e;
        change(e);
        let after = *e;
        if after.is_empty() {
            self.tiles.remove(&key);
        }
        if before.aliased() {
            self.aliased -= 1;
            if before.mapped >= 2 {
                self.twice -= 1;
            }
        }
        if after.aliased() {
            self.aliased += 1;
            if after.mapped >= 2 {
                self.twice += 1;
            }
        }
    }
}

/// Tiles that have two addresses now (a read without the lock).
pub(crate) fn aliased() -> u64 {
    ALIASED.load(Ordering::Acquire)
}

/// A page of a reserved buffer showed heap tile `old` and now shows `new`
/// (`(Metal heap, tile)`; `None` for unmapped).
pub(crate) fn map_changed(old: Option<(Handle, u32)>, new: Option<(Handle, u32)>) {
    if old == new {
        return;
    }
    with(|s| {
        if let Some((h, t)) = old {
            s.edit((h, u64::from(t)), |v| v.mapped = v.mapped.saturating_sub(1));
        }
        if let Some((h, t)) = new {
            s.edit((h, u64::from(t)), |v| v.mapped += 1);
        }
    });
}

/// A reserved buffer with these mapped tiles is gone.
pub(crate) fn reserved_dropped(tiles: impl Iterator<Item = (Handle, u32)>) {
    let tiles: Vec<_> = tiles.collect();
    if tiles.is_empty() {
        return;
    }
    with(|s| {
        for (h, t) in tiles {
            s.edit((h, u64::from(t)), |v| v.mapped = v.mapped.saturating_sub(1));
        }
    });
}

/// A buffer is placed in `heap` over `len` bytes from `offset`.
pub(crate) fn placed_added(heap: Handle, offset: u64, len: u64) {
    let (first, last) = tile_range(offset, len);
    with(|s| {
        for t in first..=last {
            s.edit((heap, t), |v| v.placed += 1);
        }
    });
}

/// The buffer [`placed_added`] noted is gone.
pub(crate) fn placed_removed(heap: Handle, offset: u64, len: u64) {
    let (first, last) = tile_range(offset, len);
    with(|s| {
        for t in first..=last {
            s.edit((heap, t), |v| v.placed = v.placed.saturating_sub(1));
        }
    });
}

fn tile_range(offset: u64, len: u64) -> (u64, u64) {
    let tile = super::TILE;
    (offset / tile, (offset + len.max(1) - 1) / tile)
}

/// (tiles at two addresses, of them mapped twice or more).
pub(crate) fn counts() -> (u64, u64) {
    with(|s| (s.aliased, s.twice))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reset() {
        *STATE.lock().unwrap_or_else(|e| e.into_inner()) = None;
        ALIASED.store(0, Ordering::Release);
    }

    #[test]
    fn a_tile_with_one_address_is_not_aliased() {
        let _g = TEST.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        map_changed(None, Some((1, 5)));
        assert_eq!(aliased(), 0);
        placed_added(2, 0, 3 * super::super::TILE);
        assert_eq!(aliased(), 0, "another heap");
        map_changed(Some((1, 5)), None);
        assert_eq!(counts(), (0, 0));
    }

    #[test]
    fn mapped_twice_or_mapped_and_placed_is_aliased() {
        let _g = TEST.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        map_changed(None, Some((1, 5)));
        map_changed(None, Some((1, 5)));
        assert_eq!(counts(), (1, 1));
        map_changed(Some((1, 5)), None);
        assert_eq!(aliased(), 0);
        // Placed over tiles 4..=6 (offset 4 tiles, 3 tiles long): tile 5 is mapped and placed.
        placed_added(1, 4 * super::super::TILE, 3 * super::super::TILE);
        assert_eq!(counts(), (1, 0));
        // A second placed buffer over it is the same address.
        placed_added(1, 5 * super::super::TILE, 1);
        assert_eq!(aliased(), 1);
        placed_removed(1, 4 * super::super::TILE, 3 * super::super::TILE);
        assert_eq!(aliased(), 1);
        placed_removed(1, 5 * super::super::TILE, 1);
        assert_eq!(aliased(), 0);
        reserved_dropped([(1u64, 5u32)].into_iter());
        assert_eq!(counts(), (0, 0));
        assert!(STATE.lock().unwrap().as_ref().unwrap().tiles.is_empty());
    }

    #[test]
    fn a_remap_moves_the_count() {
        let _g = TEST.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        placed_added(1, 0, 2 * super::super::TILE);
        map_changed(None, Some((1, 0)));
        assert_eq!(aliased(), 1);
        map_changed(Some((1, 0)), Some((1, 7)));
        assert_eq!(aliased(), 0, "tile 7 is not placed");
        map_changed(Some((1, 7)), Some((1, 1)));
        assert_eq!(aliased(), 1);
    }

    static TEST: Mutex<()> = Mutex::new(());
}
