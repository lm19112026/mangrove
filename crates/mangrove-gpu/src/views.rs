//! The views the runtime mapped into title memory, as it told
//! (`MANGROVE_HITCH_FIX=3`): the tracker take's runtime-page filter answers
//! a page of such a view without asking Wine.
//!
//! The filter (`crate::watch`) asks, before a take guards pages, whether
//! they are the runtime's GPU memory, and where the region holding each
//! ends (a `VirtualProtect` cannot span two views): `GetWriteWatch` twice
//! and `VirtualQuery` once for a page of a view, each under Wine's
//! `virtual_mutex` and, today, under our `PROTECT_SYSCALL` lock, which the
//! other texture workers wait for. In the hitches of the heavy scene that is
//! ~570 calls a frame. For a view the runtime mapped (`xmem`'s physical-page
//! views, a soft page mapped by a fault) the answer is known here: it is
//! the runtime's memory (`VirtualQuery` says `MEM_MAPPED`, not committed
//! private memory) until it is unmapped, and every unmapping of the
//! runtime's is told first (`title_memory_unmapping`, which the guard set
//! relies on already). A commit of plain memory there is told too
//! (`title_memory_committed`). What is not known here is asked as before.
//!
//! Exact: the answers are the ones the calls give (a view is not committed
//! private memory). A region ends where the view ends, so a run of the
//! protect loop never spans two views (one `VirtualProtect` cannot); within
//! a view it may span pages of another protection (`VirtualQuery`'s regions
//! end there), which one `VirtualProtect` changes all the same, and a call
//! that fails is retried page by page as before. Which pages a take guards,
//! when, and what it commits do not change; nothing is guarded ahead of a
//! take (none of `MANGROVE_HITCH_FIX=1`'s path).

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicBool, Ordering};

const PAGE: usize = 64 << 10;

/// The views the runtime mapped: first page -> end page (exclusive). No two
/// overlap.
static VIEWS: RwLock<BTreeMap<usize, usize>> = RwLock::new(BTreeMap::new());
/// Whether a view was ever told (the filter's way out).
static ANY: AtomicBool = AtomicBool::new(false);

/// Removes `[first, last)` from `map`, trimming views that overlap it.
fn cut(map: &mut BTreeMap<usize, usize>, first: usize, last: usize) {
    let hit: Vec<(usize, usize)> = map
        .range(..last)
        .rev()
        .take_while(|&(_, &e)| e > first)
        .map(|(&a, &e)| (a, e))
        .collect();
    for (a, e) in hit {
        map.remove(&a);
        if a < first {
            map.insert(a, first);
        }
        if e > last {
            map.insert(last, e);
        }
    }
}

fn mapped_pages(first: usize, last: usize) {
    if first >= last {
        return;
    }
    let mut map = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    cut(&mut map, first, last);
    map.insert(first, last);
    ANY.store(true, Ordering::Release);
}

fn gone_pages(first: usize, last: usize) {
    if first >= last || !ANY.load(Ordering::Acquire) {
        return;
    }
    let mut map = VIEWS.write().unwrap_or_else(|e| e.into_inner());
    cut(&mut map, first, last);
}

/// The runtime mapped a view of physical pages at `[at, at + len)` (whole
/// pages): the runtime's memory until told otherwise.
pub fn title_view_mapped(at: usize, len: usize) {
    if len == 0 || !crate::hitch::local_filter() {
        return;
    }
    mapped_pages(at / PAGE, at.saturating_add(len).div_ceil(PAGE));
}

/// `[at, at + len)` is about to be unmapped or freed, or plain memory was
/// committed there: no view of the runtime's (asked again from now on).
pub fn title_view_gone(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    gone_pages(at / PAGE, at.saturating_add(len).div_ceil(PAGE));
}

/// If `page` is in a view the runtime mapped: the end (exclusive, in pages)
/// of the view.
pub(crate) fn region_end(page: usize) -> Option<usize> {
    if !ANY.load(Ordering::Acquire) {
        return None;
    }
    let map = VIEWS.read().unwrap_or_else(|e| e.into_inner());
    map.range(..=page)
        .next_back()
        .and_then(|(_, &end)| (page < end).then_some(end))
}

/// Splits sorted `pages` into those answered here (with their regions'
/// ends, `soft` pages too: the runtime's table, no view, nothing to ask) and
/// the rest, which the caller asks Wine about.
pub(crate) fn split_known(
    pages: &[usize],
    soft: impl Fn(usize) -> bool,
) -> (Vec<(usize, usize)>, Vec<usize>) {
    let mut known = Vec::with_capacity(pages.len());
    let mut unknown = Vec::new();
    for &page in pages {
        if soft(page) {
            known.push((page, page + 1));
        } else if let Some(end) = region_end(page) {
            known.push((page, end));
        } else {
            unknown.push(page);
        }
    }
    crate::hitch::add(crate::hitch::C::FilterLocal, known.len() as u64);
    (known, unknown)
}

/// Merges the pages answered here with the filter's answer for the rest
/// (both sorted by page): pages and their regions' ends, sorted.
pub(crate) fn merge(
    known: Vec<(usize, usize)>,
    asked: (Vec<usize>, Vec<usize>),
) -> (Vec<usize>, Vec<usize>) {
    let mut pages = Vec::with_capacity(known.len() + asked.0.len());
    let mut ends = Vec::with_capacity(pages.capacity());
    let mut a = known.into_iter().peekable();
    let mut b = asked.0.into_iter().zip(asked.1).peekable();
    loop {
        let take_a = match (a.peek(), b.peek()) {
            (Some(x), Some(y)) => x.0 <= y.0,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        let (p, e) = if take_a { a.next() } else { b.next() }.expect("peeked");
        pages.push(p);
        ends.push(e);
    }
    (pages, ends)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Page numbers far apart from other tests' (the map is process-wide).
    const BASE: usize = 0x7_3000_0000 / PAGE;

    /// A view's pages answer with the view's end; the next view is a region
    /// of its own; a page of no view is not answered; a view mapped over
    /// part of another replaces that part.
    #[test]
    fn regions_end_where_the_view_ends() {
        gone_pages(BASE, BASE + 20);
        mapped_pages(BASE, BASE + 4);
        mapped_pages(BASE + 4, BASE + 6);
        assert_eq!(region_end(BASE), Some(BASE + 4));
        assert_eq!(region_end(BASE + 3), Some(BASE + 4));
        assert_eq!(region_end(BASE + 4), Some(BASE + 6));
        assert_eq!(region_end(BASE + 6), None);
        mapped_pages(BASE + 10, BASE + 16);
        mapped_pages(BASE + 12, BASE + 13);
        assert_eq!(region_end(BASE + 10), Some(BASE + 12));
        assert_eq!(region_end(BASE + 12), Some(BASE + 13));
        assert_eq!(region_end(BASE + 13), Some(BASE + 16));
    }

    /// An unmapping (or a commit) clears the pages: asked again; the rest of
    /// a view cut in the middle keeps its own region.
    #[test]
    fn gone_pages_are_asked_again() {
        gone_pages(BASE + 100, BASE + 120);
        mapped_pages(BASE + 100, BASE + 108);
        gone_pages(BASE + 102, BASE + 104);
        assert_eq!(region_end(BASE + 100), Some(BASE + 102));
        assert_eq!(region_end(BASE + 102), None);
        assert_eq!(region_end(BASE + 103), None);
        assert_eq!(region_end(BASE + 104), Some(BASE + 108));
        gone_pages(BASE + 90, BASE + 200);
        assert_eq!(region_end(BASE + 100), None);
        assert_eq!(region_end(BASE + 107), None);
    }

    /// Soft pages and views are answered here, the rest is left to ask; the
    /// merge keeps page order with each page's end.
    #[test]
    fn known_and_asked_pages_merge_in_order() {
        gone_pages(BASE + 200, BASE + 220);
        mapped_pages(BASE + 204, BASE + 207);
        let pages: Vec<usize> = (BASE + 200..BASE + 210).collect();
        let (known, unknown) = split_known(&pages, |p| p == BASE + 201);
        assert_eq!(
            known,
            vec![
                (BASE + 201, BASE + 202),
                (BASE + 204, BASE + 207),
                (BASE + 205, BASE + 207),
                (BASE + 206, BASE + 207)
            ]
        );
        assert_eq!(
            unknown,
            vec![
                BASE + 200,
                BASE + 202,
                BASE + 203,
                BASE + 207,
                BASE + 208,
                BASE + 209
            ]
        );
        // The filter keeps some of the rest (as Wine answered).
        let asked = (vec![BASE + 200, BASE + 208], vec![BASE + 201, BASE + 210]);
        let (p, e) = merge(known, asked);
        assert_eq!(
            p,
            vec![
                BASE + 200,
                BASE + 201,
                BASE + 204,
                BASE + 205,
                BASE + 206,
                BASE + 208
            ]
        );
        assert_eq!(
            e,
            vec![
                BASE + 201,
                BASE + 202,
                BASE + 207,
                BASE + 207,
                BASE + 207,
                BASE + 210
            ]
        );
    }
}
