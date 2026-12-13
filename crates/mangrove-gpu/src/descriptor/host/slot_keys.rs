use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::read_mostly::{ReadGuard, ReadMostly, WriteGuard};

const STRIPES: usize = 64;

/// Host publication keys. Recorders can publish independent stripes in
/// parallel. Batch publication and eviction exclude all recorders with one
/// lock so their descriptor copies and retention updates stay batched.
pub(super) struct SlotKeys {
    locks: PublicationLocks,
    keys: Box<[AtomicU64]>,
}

enum PublicationLocks {
    Single(Mutex<()>),
    Striped(Box<Stripes>),
}

struct Stripes {
    /// Read by every recorder for every slot it publishes, from every title
    /// thread: a reader count of its own per thread (`crate::read_mostly`),
    /// not one word they all write.
    bulk: ReadMostly<()>,
    slots: [Mutex<()>; STRIPES],
}

pub(super) enum SlotGuard<'a> {
    Single {
        _lock: MutexGuard<'a, ()>,
    },
    Bulk {
        _bulk: WriteGuard<'a, ()>,
    },
    Striped {
        _stripe: MutexGuard<'a, ()>,
        _bulk: ReadGuard<'a, ()>,
    },
    /// A part of a batch (`MANGROVE_SYNC_PARALLEL`, `crate::sync_parallel`):
    /// the stripes of its slots.
    Lane {
        _stripes: Vec<MutexGuard<'a, ()>>,
        _bulk: ReadGuard<'a, ()>,
    },
}

impl SlotKeys {
    pub(super) fn new(count: u32) -> Self {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| {
            let on = crate::switch::on("MANGROVE_SLOT_STRIPES");
            if on {
                tracing::info!(
                    stripes = STRIPES,
                    "descriptor slots are published under striped locks (MANGROVE_SLOT_STRIPES=1)"
                );
            }
            on
        });
        let locks = if enabled {
            PublicationLocks::Striped(Box::new(Stripes {
                bulk: ReadMostly::new(()),
                slots: [const { Mutex::new(()) }; STRIPES],
            }))
        } else {
            PublicationLocks::Single(Mutex::new(()))
        };
        Self {
            locks,
            keys: (0..count).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    pub(super) fn one(&self, index: u32) -> SlotGuard<'_> {
        match &self.locks {
            PublicationLocks::Single(lock) => SlotGuard::Single {
                _lock: lock_one(lock),
            },
            PublicationLocks::Striped(stripes) => {
                let bulk = stripes
                    .bulk
                    .read()
                    .unwrap_or_else(|error| error.into_inner());
                let stripe = &stripes.slots[crate::sync_parallel::stripe(index) as usize];
                SlotGuard::Striped {
                    _stripe: lock_one(stripe),
                    _bulk: bulk,
                }
            }
        }
    }

    /// [`SlotKeys::one`] without waiting: `None` when the writer over all
    /// of them is under way, or the slot's stripe is taken by another
    /// thread. `MANGROVE_MIRROR_DEFER` queues the mirror instead of
    /// waiting ([`HostHeap::mirror`]'s queue).
    pub(super) fn one_try(&self, index: u32) -> Option<SlotGuard<'_>> {
        match &self.locks {
            PublicationLocks::Single(lock) => {
                let stripe = match lock.try_lock() {
                    Ok(stripe) => stripe,
                    Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => return None,
                };
                Some(SlotGuard::Single { _lock: stripe })
            }
            PublicationLocks::Striped(stripes) => {
                // A batch's write over all of them is under way: every
                // single-slot publication waits for it.
                if stripes.bulk.writing() {
                    return None;
                }
                let bulk = stripes
                    .bulk
                    .read()
                    .unwrap_or_else(|error| error.into_inner());
                let stripe = &stripes.slots[crate::sync_parallel::stripe(index) as usize];
                let stripe = match stripe.try_lock() {
                    Ok(stripe) => stripe,
                    Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                    Err(std::sync::TryLockError::WouldBlock) => return None,
                };
                Some(SlotGuard::Striped {
                    _stripe: stripe,
                    _bulk: bulk,
                })
            }
        }
    }

    pub(super) fn all(&self) -> SlotGuard<'_> {
        match &self.locks {
            PublicationLocks::Single(lock) => SlotGuard::Single {
                _lock: lock.lock().unwrap_or_else(|error| error.into_inner()),
            },
            PublicationLocks::Striped(stripes) => SlotGuard::Bulk {
                _bulk: stripes
                    .bulk
                    .write()
                    .unwrap_or_else(|error| error.into_inner()),
            },
        }
    }

    /// What a batch holds while it makes its slots: [`SlotKeys::all`], or
    /// for a part of one made beside the others (`crate::sync_parallel`)
    /// only the stripes its slots are in, taken in order.
    pub(super) fn for_batch(&self) -> SlotGuard<'_> {
        match (&self.locks, crate::sync_parallel::lane()) {
            (PublicationLocks::Striped(stripes), Some((lane, parts))) => {
                debug_assert_eq!(crate::sync_parallel::STRIPES as usize, STRIPES);
                let bulk = stripes
                    .bulk
                    .read()
                    .unwrap_or_else(|error| error.into_inner());
                let held = (0..STRIPES)
                    .filter(|s| *s as u32 % parts == lane)
                    .map(|s| lock_one(&stripes.slots[s]))
                    .collect();
                SlotGuard::Lane {
                    _stripes: held,
                    _bulk: bulk,
                }
            }
            _ => self.all(),
        }
    }

    pub(super) fn read(&self, index: u32) -> Option<u64> {
        let _slot = self.one(index);
        self.get(index)
    }

    /// Reads the key while holding the corresponding publication guard.
    pub(super) fn get(&self, index: u32) -> Option<u64> {
        self.keys
            .get(index as usize)
            .map(|key| key.load(Ordering::Relaxed))
    }

    /// Sets the key while holding the corresponding publication guard.
    pub(super) fn set(&self, index: u32, value: u64) {
        self.keys[index as usize].store(value, Ordering::Relaxed);
    }
}

#[inline]
fn lock_one(lock: &Mutex<()>) -> MutexGuard<'_, ()> {
    #[cfg(test)]
    if let Some(guard) = super::recording_contention::lock(lock) {
        return guard;
    }
    lock.lock().unwrap_or_else(|error| error.into_inner())
}
