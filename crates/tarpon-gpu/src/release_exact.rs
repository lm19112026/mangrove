//! Exact release above our D3D12 (`TARPON_GPU_RELEASE_EXACT=1`, off by
//! default).
//!
//! Our D3D12 (`TARPON_D3D12_RELEASE_EXACT=1`) lets an object go once every
//! command buffer it recorded, encoded or batched while the object was
//! reachable has completed; it can only see work that exists as commands in
//! one of its lists or batches. Work of this layer that is prepared but not
//! yet there (a submission being prepared, launched on the launch thread,
//! in the air) can still name objects by raw handle, address or arena run,
//! and what this layer keeps for the GPU past its own release (retired
//! objects, arena runs of host copies, widened views) was counted in
//! submissions from the last one *done*, not from the last one begun.
//!
//! A [`Span`] is held from the start of a submission's preparation until it
//! has landed. It is an epoch of our D3D12 too (`TarponEpochBegin`), so a
//! COM release inside it waits there as well. What this layer retires
//! ([`Retiring`]) while any span is open waits in limbo until every span
//! begun before has ended, and then takes the ticket of the newest
//! submission begun by then ([`ticket`]), which covers everything those
//! spans prepared.
//!
//! The tracker and the queue are plain `std`: their tests run on any host.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{BTreeSet, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Whether this layer's release is exact (`TARPON_GPU_RELEASE_EXACT=1`).
pub(crate) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_GPU_RELEASE_EXACT");
        if on {
            tracing::info!(
                "objects this layer lets go wait for every submission prepared, launched or in the air while they \
                 were reachable (TARPON_GPU_RELEASE_EXACT=1)"
            );
        }
        on
    })
}

/// The open spans and the counters; [`Spans::mark`] and [`Spans::closed`]
/// are lock-free.
pub(crate) struct Spans {
    open: Mutex<BTreeSet<u64>>,
    next: AtomicU64,
    closed: AtomicU64,
}

impl Spans {
    pub(crate) const fn new() -> Spans {
        Spans {
            open: Mutex::new(BTreeSet::new()),
            next: AtomicU64::new(0),
            closed: AtomicU64::new(0),
        }
    }

    /// Begins a span (numbers start at 1).
    pub(crate) fn begin(&self) -> u64 {
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        let s = self.next.load(Ordering::Relaxed) + 1;
        open.insert(s);
        self.next.store(s, Ordering::Release);
        s
    }

    /// Ends span `s`.
    pub(crate) fn end(&self, s: u64) {
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        open.remove(&s);
        let closed = match open.iter().next() {
            Some(&oldest) => oldest - 1,
            None => self.next.load(Ordering::Relaxed),
        };
        self.closed.fetch_max(closed, Ordering::AcqRel);
    }

    /// 0 where nothing is open; else the span an object let go now waits
    /// for ([`Spans::closed`] reaching it).
    #[inline]
    pub(crate) fn mark(&self) -> u64 {
        let n = self.next.load(Ordering::Acquire);
        if self.closed.load(Ordering::Acquire) >= n {
            0
        } else {
            n
        }
    }

    /// Every span up to the returned one has ended.
    #[inline]
    pub(crate) fn closed(&self) -> u64 {
        self.closed.load(Ordering::Acquire)
    }
}

/// The process's spans.
pub(crate) static SPANS: Spans = Spans::new();

/// The submission number an object let go now is counted from: the newest
/// begun, or the newest done where that is ahead (never: a submission is
/// begun before it is done). Counting from the last one *done*, as the
/// plain way does, lets the object go after `lag` more of them are done
/// while the GPU is further behind than `lag` begun ones.
pub(crate) fn ticket(done: u64, begun: u64) -> u64 {
    done.max(begun)
}

/// Objects waiting to be let go: in limbo until the spans open at their
/// retirement have ended, then counted in submissions from the ticket they
/// took ([`Retiring::promote`]), and let go once that many more are done
/// ([`Retiring::take_due`]).
pub(crate) struct Retiring<T> {
    limbo: Vec<(T, u64)>,
    ready: VecDeque<(u64, T)>,
}

impl<T> Default for Retiring<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Retiring<T> {
    pub(crate) const fn new() -> Retiring<T> {
        Retiring {
            limbo: Vec::new(),
            ready: VecDeque::new(),
        }
    }

    /// Retires `item`: with `gate` (from [`Spans::mark`]) not 0 into limbo,
    /// else counted from `ticket` at once.
    pub(crate) fn retire(&mut self, item: T, gate: u64, ticket: u64) {
        if gate != 0 {
            self.limbo.push((item, gate));
        } else {
            self.ready.push_back((ticket, item));
        }
    }

    /// Takes out of limbo what waited for spans up to `closed`.
    pub(crate) fn take_gated(&mut self, closed: u64) -> Vec<T> {
        if self.limbo.iter().all(|i| i.1 > closed) {
            return Vec::new();
        }
        let mut gated = Vec::new();
        let mut keep = Vec::with_capacity(self.limbo.len());
        for (item, gate) in self.limbo.drain(..) {
            if gate <= closed {
                gated.push(item);
            } else {
                keep.push((item, gate));
            }
        }
        self.limbo = keep;
        gated
    }

    /// Moves what waited for spans up to `closed` to the ready queue, with
    /// `ticket` (read after `closed`, so it covers their submissions).
    /// Returns how many.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn promote(&mut self, closed: u64, ticket: u64) -> usize {
        let gated = self.take_gated(closed);
        let n = gated.len();
        for item in gated {
            self.ready.push_back((ticket, item));
        }
        n
    }

    /// Takes what is due at `done` submissions: counted from a ticket that
    /// `lag` more submissions have passed.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn take_due(&mut self, done: u64, lag: u64) -> Vec<T> {
        let n = self
            .ready
            .iter()
            .take_while(|(at, _)| at.saturating_add(lag) <= done)
            .count();
        self.ready.drain(..n).map(|(_, item)| item).collect()
    }

    /// Everything, due or not (tests).
    #[cfg(test)]
    pub(crate) fn take_all(&mut self) -> Vec<T> {
        let mut all: Vec<T> = self.ready.drain(..).map(|(_, i)| i).collect();
        all.extend(self.limbo.drain(..).map(|(i, _)| i));
        all
    }

    pub(crate) fn limbo_len(&self) -> usize {
        self.limbo.len()
    }
}

/// A span of the submission being prepared, launched and in the air: held
/// from the start of its preparation until it has landed. Also an epoch of
/// our D3D12, where that has them.
pub(crate) struct Span {
    id: u64,
    external: u64,
}

impl Span {
    /// Begins a span where the release is exact; `None` otherwise.
    pub(crate) fn begin() -> Option<Span> {
        if !enabled() {
            return None;
        }
        // Ours first: an object let go between the two waits for ours
        // (the epoch of our D3D12 only gates its own releases).
        let id = SPANS.begin();
        Some(Span {
            id,
            external: external::begin(),
        })
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        external::end(self.external);
        SPANS.end(self.id);
    }
}

/// Our D3D12's epoch exports (`TarponEpochBegin`, `TarponEpochEnd`).
mod external {
    #[cfg(windows)]
    type Begin = unsafe extern "system" fn() -> u64;
    #[cfg(windows)]
    type End = unsafe extern "system" fn(u64);

    #[cfg(windows)]
    fn calls() -> Option<&'static (Begin, End)> {
        use std::sync::OnceLock;
        static FOUND: OnceLock<Option<(Begin, End)>> = OnceLock::new();
        FOUND
            .get_or_init(|| {
                use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
                // SAFETY: plain module queries with NUL-terminated names;
                // each export has the signature its type names.
                unsafe {
                    let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
                    if module.is_null() {
                        return None;
                    }
                    let begin = GetProcAddress(module, c"TarponEpochBegin".as_ptr().cast())?;
                    let end = GetProcAddress(module, c"TarponEpochEnd".as_ptr().cast())?;
                    Some((
                        std::mem::transmute::<unsafe extern "system" fn() -> isize, Begin>(begin),
                        std::mem::transmute::<unsafe extern "system" fn() -> isize, End>(end),
                    ))
                }
            })
            .as_ref()
    }

    /// An epoch of our D3D12 (0: none, it is not ours or has none).
    pub(super) fn begin() -> u64 {
        #[cfg(windows)]
        if let Some((begin, _)) = calls() {
            // SAFETY: our D3D12's export, no arguments.
            return unsafe { begin() };
        }
        0
    }

    pub(super) fn end(epoch: u64) {
        if epoch == 0 {
            return;
        }
        #[cfg(windows)]
        if let Some((_, end)) = calls() {
            // SAFETY: our D3D12's export, an epoch it handed out.
            unsafe { end(epoch) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_open_counts_from_the_ticket_at_once() {
        let spans = Spans::new();
        let mut q = Retiring::new();
        assert_eq!(spans.mark(), 0);
        q.retire("a", spans.mark(), ticket(3, 7));
        assert!(q.take_due(7, 2).is_empty());
        assert_eq!(q.take_due(9, 2), vec!["a"]);
    }

    /// The plain way counts from the last submission done: with the GPU 20
    /// behind, the object goes after 16 more are done, while the work that
    /// names it is still in the air.
    #[test]
    fn the_ticket_counts_from_the_newest_begun_not_from_the_last_done() {
        assert_eq!(ticket(10, 30), 30);
        let mut plain = Retiring::new();
        plain.retire("x", 0, 10);
        assert_eq!(
            plain.take_due(26, 16),
            vec!["x"],
            "freed with 4 still in the air"
        );
        let mut exact = Retiring::new();
        exact.retire("x", 0, ticket(10, 30));
        assert!(exact.take_due(26, 16).is_empty());
        assert!(exact.take_due(45, 16).is_empty());
        assert_eq!(exact.take_due(46, 16), vec!["x"]);
    }

    #[test]
    fn an_open_span_holds_the_object_until_it_ended_and_then_counts_from_what_it_began() {
        let spans = Spans::new();
        let mut q = Retiring::new();
        let s = spans.begin();
        // Submission 5 is being prepared under `s`; 4 is the newest begun.
        q.retire("held", spans.mark(), ticket(2, 4));
        assert_eq!(q.limbo_len(), 1);
        assert_eq!(q.promote(spans.closed(), 4), 0);
        // The span's work begins as number 5 and lands.
        spans.end(s);
        assert_eq!(q.promote(spans.closed(), ticket(5, 5)), 1);
        assert!(q.take_due(5, 0).len() == 1, "counted from 5, not from 4");
    }

    #[test]
    fn a_later_span_ending_first_does_not_free_what_an_earlier_one_holds() {
        let spans = Spans::new();
        let mut q = Retiring::new();
        let a = spans.begin();
        q.retire(1u32, spans.mark(), 0);
        let b = spans.begin();
        spans.end(b);
        assert_eq!(q.promote(spans.closed(), 9), 0, "A is still open");
        spans.end(a);
        assert_eq!(q.promote(spans.closed(), 9), 1);
        assert_eq!(spans.mark(), 0);
    }

    #[test]
    fn what_was_retired_after_a_span_ended_does_not_wait_for_newer_ones() {
        let spans = Spans::new();
        let mut q = Retiring::new();
        let a = spans.begin();
        spans.end(a);
        let b = spans.begin();
        // Let go while only B is open: it waits for B (its work may
        // include the object), not for later spans.
        q.retire("x", spans.mark(), 0);
        let c = spans.begin();
        spans.end(c);
        assert_eq!(q.promote(spans.closed(), 3), 0);
        spans.end(b);
        assert_eq!(q.promote(spans.closed(), 3), 1);
    }

    #[test]
    fn threads_never_see_an_object_ready_before_its_spans_ended() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;
        let spans = Arc::new(Spans::new());
        let q = Arc::new(Mutex::new(Retiring::<u64>::new()));
        let ended = Arc::new(Mutex::new(BTreeSet::new()));
        let bad = Arc::new(AtomicBool::new(false));
        let workers: Vec<_> = (0..4)
            .map(|_| {
                let (spans, q, ended, bad) = (spans.clone(), q.clone(), ended.clone(), bad.clone());
                std::thread::spawn(move || {
                    for _ in 0..500 {
                        let s = spans.begin();
                        let gate = spans.mark();
                        // The gate is the newest span handed out by now: every
                        // span up to it must have ended before it is ready.
                        q.lock().unwrap().retire(gate, gate, 1);
                        std::thread::yield_now();
                        ended.lock().unwrap().insert(s);
                        spans.end(s);
                        let ready = {
                            let mut q = q.lock().unwrap();
                            q.promote(spans.closed(), 1);
                            q.take_due(1, 0)
                        };
                        let done = ended.lock().unwrap();
                        for g in ready {
                            if !(1..=g).all(|x| done.contains(&x)) {
                                bad.store(true, Ordering::Relaxed);
                            }
                        }
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        assert!(!bad.load(Ordering::Relaxed));
    }
}
