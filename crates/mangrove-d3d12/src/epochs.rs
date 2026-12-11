//! Record-time epochs for exact release (`MANGROVE_D3D12_RELEASE_EXACT=1`).
//!
//! [`submit::ticket`](crate::submit) counts command buffers that were sent
//! (committed): work still being encoded or batched, not yet committed, is
//! invisible to it, so an object let go while such work reaches it was
//! released at once when nothing was in flight. An epoch is handed out when a
//! submission begins to be recorded (before anything is encoded) and ends when
//! the submission is committed and sent (or dropped). An object let go with
//! epochs open waits in limbo until every epoch begun before the release has
//! ended; only then does it take the ordinary ticket of what was sent, which
//! then includes all the work that could reference it.
//!
//! This file is plain `std`, so the tracker and the limbo list are tested on
//! any host (`tests/epochs_native.rs`).

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// The open epochs and the counters. Beginning and ending take a short lock;
/// [`Epochs::mark`] and [`Epochs::closed`] are lock-free.
pub struct Epochs {
    open: Mutex<BTreeSet<u64>>,
    /// The epoch last handed out.
    next: AtomicU64,
    /// Every epoch up to this one has ended.
    closed: AtomicU64,
}

impl Default for Epochs {
    fn default() -> Self {
        Self::new()
    }
}

impl Epochs {
    pub const fn new() -> Epochs {
        Epochs {
            open: Mutex::new(BTreeSet::new()),
            next: AtomicU64::new(0),
            closed: AtomicU64::new(0),
        }
    }

    /// Begins an epoch (numbers start at 1).
    pub fn begin(&self) -> u64 {
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        let e = self.next.load(Ordering::Relaxed) + 1;
        open.insert(e);
        self.next.store(e, Ordering::Release);
        e
    }

    /// Ends epoch `e`.
    pub fn end(&self, e: u64) {
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        open.remove(&e);
        let closed = match open.iter().next() {
            Some(&oldest) => oldest - 1,
            None => self.next.load(Ordering::Relaxed),
        };
        self.closed.fetch_max(closed, Ordering::AcqRel);
    }

    /// 0 where nothing is open; otherwise the epoch an object let go now has
    /// to wait for ([`Epochs::closed`] reaching it).
    #[inline]
    pub fn mark(&self) -> u64 {
        let n = self.next.load(Ordering::Acquire);
        if self.closed.load(Ordering::Acquire) >= n { 0 } else { n }
    }

    /// Every epoch up to the returned one has ended.
    #[inline]
    pub fn closed(&self) -> u64 {
        self.closed.load(Ordering::Acquire)
    }

    /// Epochs open now (for tests and reports).
    pub fn open_count(&self) -> usize {
        self.open.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// Things let go while epochs were open, each with the epoch it waits for.
pub struct Limbo<T> {
    items: Vec<(T, u64)>,
}

impl<T> Default for Limbo<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Limbo<T> {
    pub const fn new() -> Limbo<T> {
        Limbo { items: Vec::new() }
    }

    pub fn push(&mut self, item: T, gate: u64) {
        self.items.push((item, gate));
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Takes out what waited for epochs up to `closed` (in the order pushed).
    pub fn take_ready(&mut self, closed: u64) -> Vec<T> {
        if self.items.iter().all(|i| i.1 > closed) {
            return Vec::new();
        }
        let mut ready = Vec::new();
        let mut keep = Vec::with_capacity(self.items.len());
        for (item, gate) in self.items.drain(..) {
            if gate <= closed {
                ready.push(item);
            } else {
                keep.push((item, gate));
            }
        }
        self.items = keep;
        ready
    }
}

/// The process-wide tracker.
pub static EPOCHS: Epochs = Epochs::new();

/// Number of objects in limbo anywhere, read without a lock to skip the
/// promotion where there is none.
pub static IN_LIMBO: AtomicU64 = AtomicU64::new(0);

/// Whether release is exact (`MANGROVE_D3D12_RELEASE_EXACT=1`, off by default).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("MANGROVE_D3D12_RELEASE_EXACT").is_ok_and(|v| !v.is_empty() && v != "0");
        if on {
            eprintln!(
                "mangrove-d3d12: objects let go wait for all work recorded before, batched or not yet sent \
                 (MANGROVE_D3D12_RELEASE_EXACT=1)"
            );
        }
        on
    })
}

/// An epoch for the life of the value (0, none, where release is not exact).
pub struct Scope(u64);

impl Scope {
    pub fn begin() -> Scope {
        Scope(if enabled() { EPOCHS.begin() } else { 0 })
    }

    pub const fn none() -> Scope {
        Scope(0)
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if self.0 != 0 {
            EPOCHS.end(self.0);
        }
    }
}

/// The epoch an object let go now waits for (0: none).
#[inline]
pub fn mark() -> u64 {
    if enabled() { EPOCHS.mark() } else { 0 }
}
