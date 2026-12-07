//! A reader-writer lock for tables every title thread reads at once and
//! that are seldom written (`crate::descriptor`'s view table: read for
//! every slot a draw binds, written when a view is first seen or its
//! resource released).
//!
//! `std::sync::RwLock` counts its readers in one word, which every read
//! writes twice: with five title threads recording draws, that word moves
//! between their cores on every table entry. Here each thread counts its
//! reads in a slot of its own ([`SLOTS`] cache lines, threads spread over
//! them), and a writer raises a flag and waits until every slot is empty.
//! Readers that find the flag raised wait on the writers' mutex.
//!
//! Like `std::sync::RwLock`, a thread must not read again while it reads
//! (a writer waiting in between would wait for it forever), nor write
//! while it reads.
//!
//! `read` and `write` return a `Result` that is never an error, so call
//! sites written for `std::sync::RwLock` (`.unwrap_or_else(|e|
//! e.into_inner())`) stay as they are.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};

/// Reader slots: more than the threads that read at once.
const SLOTS: usize = 64;

/// One cache line (128 bytes on Apple's cores) per slot.
#[repr(align(128))]
struct Slot(AtomicUsize);

pub(crate) struct ReadMostly<T> {
    /// Held by the writer for the whole write; readers that met `writing`
    /// wait on it.
    writers: std::sync::Mutex<()>,
    writing: AtomicBool,
    readers: [Slot; SLOTS],
    value: UnsafeCell<T>,
}

// SAFETY: readers share `&T` (so `T: Sync`), a writer has it alone and may
// be on another thread than the one that made it (so `T: Send`).
unsafe impl<T: Send + Sync> Sync for ReadMostly<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Send for ReadMostly<T> {}

/// The error `read` and `write` never return.
pub(crate) struct Never<G>(G);

impl<G> Never<G> {
    pub(crate) fn into_inner(self) -> G {
        self.0
    }
}

thread_local! {
    static SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
}

static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);

static HANG_READERS: crate::hang::Label =
    crate::hang::Label("a read-mostly table's write, for its readers to finish (VIEWS, slot keys)");
static HANG_WRITER: crate::hang::Label =
    crate::hang::Label("a read-mostly table's read, for its writer to finish (VIEWS, slot keys)");

/// The calling thread's reader slot.
fn slot() -> usize {
    SLOT.with(|s| {
        let mut i = s.get();
        if i == usize::MAX {
            i = NEXT_SLOT.fetch_add(1, Relaxed) % SLOTS;
            s.set(i);
        }
        i
    })
}

pub(crate) struct ReadGuard<'a, T> {
    lock: &'a ReadMostly<T>,
    slot: usize,
}

pub(crate) struct WriteGuard<'a, T> {
    lock: &'a ReadMostly<T>,
    _writers: std::sync::MutexGuard<'a, ()>,
}

impl<T> ReadMostly<T> {
    pub(crate) const fn new(value: T) -> Self {
        ReadMostly {
            writers: std::sync::Mutex::new(()),
            writing: AtomicBool::new(false),
            readers: [const { Slot(AtomicUsize::new(0)) }; SLOTS],
            value: UnsafeCell::new(value),
        }
    }

    /// Whether a writer holds the lock or waits to: a reader that finds it
    /// raised knows a write is under way without waiting for it
    /// (`SlotKeys::one_try` for `MANGROVE_MIRROR_DEFER`).
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn writing(&self) -> bool {
        self.writing.load(Relaxed)
    }

    pub(crate) fn read(&self) -> Result<ReadGuard<'_, T>, Never<ReadGuard<'_, T>>> {
        let slot = slot();
        let count = &self.readers[slot].0;
        loop {
            // Counted, then the flag; the writer raises the flag, then
            // reads the counts (both sequentially consistent): one of the
            // two sees the other.
            count.fetch_add(1, SeqCst);
            if !self.writing.load(SeqCst) {
                return Ok(ReadGuard { lock: self, slot });
            }
            count.fetch_sub(1, SeqCst);
            // Until the writer is done.
            let _waits = crate::hang::waits(&HANG_WRITER);
            drop(self.writers.lock().unwrap_or_else(|e| e.into_inner()));
        }
    }

    pub(crate) fn write(&self) -> Result<WriteGuard<'_, T>, Never<WriteGuard<'_, T>>> {
        let writers = self.writers.lock().unwrap_or_else(|e| e.into_inner());
        self.writing.store(true, SeqCst);
        // Marked once it yields: a reader that never ends its read (one
        // that waits for something while it reads) shows here in the hang
        // watchdog's dump (`MANGROVE_HANG_DUMP=1`), as the 7 Dec freezes
        // did not.
        let mut waits = None;
        for s in &self.readers {
            let mut spins = 0u32;
            while s.0.load(SeqCst) != 0 {
                spins += 1;
                if spins < 64 {
                    std::hint::spin_loop();
                } else {
                    waits.get_or_insert_with(|| crate::hang::waits(&HANG_READERS));
                    std::thread::yield_now();
                }
            }
        }
        drop(waits);
        Ok(WriteGuard {
            lock: self,
            _writers: writers,
        })
    }
}

impl<T> std::ops::Deref for ReadGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: counted as a reader: no writer has the value.
        unsafe { &*self.lock.value.get() }
    }
}

impl<T> Drop for ReadGuard<'_, T> {
    fn drop(&mut self) {
        self.lock.readers[self.slot].0.fetch_sub(1, SeqCst);
    }
}

impl<T> std::ops::Deref for WriteGuard<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: the only writer, with every reader gone.
        unsafe { &*self.lock.value.get() }
    }
}

impl<T> std::ops::DerefMut for WriteGuard<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: as in `deref`.
        unsafe { &mut *self.lock.value.get() }
    }
}

impl<T> Drop for WriteGuard<'_, T> {
    fn drop(&mut self) {
        // Before the writers' mutex goes (the field drops after this).
        self.lock.writing.store(false, SeqCst);
    }
}

/// A count every title thread adds to (draws recorded, for the frame
/// report): a word per reader slot, so adding writes a line of the
/// thread's own, not one all of them move between their cores. Read and
/// taken as the sum of the slots. Its methods have `AtomicU64`'s names, so
/// a static of that type can become one without its call sites changing.
pub(crate) struct Counter([Slot; SLOTS]);

impl Counter {
    pub(crate) const fn new() -> Self {
        Counter([const { Slot(AtomicUsize::new(0)) }; SLOTS])
    }

    /// Adds `n`; the slot's count before it (not the total).
    pub(crate) fn fetch_add(&self, n: u64, _: std::sync::atomic::Ordering) -> u64 {
        self.0[slot()].0.fetch_add(n as usize, Relaxed) as u64
    }

    /// The total.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub(crate) fn load(&self, _: std::sync::atomic::Ordering) -> u64 {
        self.0.iter().map(|s| s.0.load(Relaxed) as u64).sum()
    }

    /// The total, leaving `to` (0: each slot is taken whole).
    pub(crate) fn swap(&self, to: u64, _: std::sync::atomic::Ordering) -> u64 {
        let taken = self.0.iter().map(|s| s.0.swap(0, Relaxed) as u64).sum();
        self.0[0].0.fetch_add(to as usize, Relaxed);
        taken
    }
}

#[cfg(test)]
mod tests {
    use super::ReadMostly;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    #[test]
    fn readers_see_whole_writes_only() {
        static TABLE: ReadMostly<(u64, u64)> = ReadMostly::new((0, 0));
        static TORN: AtomicU64 = AtomicU64::new(0);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..20_000 {
                        let t = TABLE.read().unwrap_or_else(|e| e.into_inner());
                        if t.0 != t.1 {
                            TORN.fetch_add(1, Relaxed);
                        }
                    }
                });
            }
            scope.spawn(|| {
                for n in 1..=2_000u64 {
                    let mut t = TABLE.write().unwrap_or_else(|e| e.into_inner());
                    t.0 = n;
                    std::hint::spin_loop();
                    t.1 = n;
                }
            });
        });
        assert_eq!(TORN.load(Relaxed), 0);
        assert_eq!(
            *TABLE.read().unwrap_or_else(|e| e.into_inner()),
            (2_000, 2_000)
        );
    }

    #[test]
    fn counts_add_up_over_threads() {
        use std::sync::atomic::Ordering::Relaxed;
        static COUNT: super::Counter = super::Counter::new();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..1000 {
                        COUNT.fetch_add(1, Relaxed);
                    }
                });
            }
        });
        assert_eq!(COUNT.load(Relaxed), 8000);
        assert_eq!(COUNT.swap(0, Relaxed), 8000);
        assert_eq!(COUNT.load(Relaxed), 0);
    }
}
