//! `TARPON_RT_SIZE_CACHE=1`: Metal's acceleration structure size queries cached by the shape of the descriptor.
//!
//! The answer depends on the descriptor's layout (counts, formats, strides, flags) and never on buffer identity or
//! offsets, so the key holds exactly those and nothing else. A hit is used for sizing only: it never skips a build
//! or says that the geometry is unchanged. `TARPON_RT_SIZE_CACHE=verify` (environment) asks Metal on every hit as well
//! and keeps Metal's answer when they differ (counted in [`Stats::mismatches`]).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::objc::Id;
use crate::rt::{Sizes, sizes_for};

/// Entries kept; the map is cleared when it overflows.
pub(crate) const LIMIT: usize = 8192;
/// Capacity a thread's scratch vector keeps for the next use.
pub(crate) const SCRATCH_KEEP_BYTES: usize = 256 << 10;

/// The shape a bottom-level geometry descriptor is made with in `rt_gather::prepare_build` (everything it sets
/// that Metal could size by; the buffers and their offsets are not part of it).
pub(crate) const BLAS_INDEX_TYPE: u32 = 1;
pub(crate) const BLAS_VERTEX_STRIDE: u32 = 12;
pub(crate) const BLAS_VERTEX_FORMAT: u32 = 0;
/// `MTLAccelerationStructureUsageRefit`.
pub(crate) const BLAS_USAGE: u32 = 1;
/// A top level: `MTLAccelerationStructureInstanceDescriptorTypeIndirect` and its stride.
pub(crate) const TOP_DESC_TYPE: u32 = 3;
pub(crate) const TOP_USAGE: u32 = 0;

static ON: AtomicBool = AtomicBool::new(false);

/// Set at every request from its flag bit.
pub(crate) fn set_on(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub mismatches: u64,
    pub clears: u64,
}

#[derive(Default)]
struct Cache {
    map: HashMap<Vec<u32>, Sizes>,
    stats: Stats,
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

fn verify() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TARPON_RT_SIZE_CACHE").is_ok_and(|v| v.trim() == "verify"))
}

/// The key of a bottom level: usage and, per geometry, its triangle count and every flag set on it.
pub(crate) fn blas_key(geoms: impl Iterator<Item = (u32, bool)>) -> Vec<u32> {
    let mut k = vec![1, BLAS_USAGE, 0];
    for (triangles, opaque) in geoms {
        // triangle count, index type, vertex stride, vertex format, opaque, transform matrix buffer present.
        k.extend_from_slice(&[triangles, BLAS_INDEX_TYPE, BLAS_VERTEX_STRIDE, BLAS_VERTEX_FORMAT, u32::from(opaque), 1]);
    }
    k[2] = ((k.len() - 3) / 6) as u32;
    k
}

/// The key of a top level of `count` instances.
pub(crate) fn top_key(count: u32, stride: u64) -> Vec<u32> {
    vec![2, TOP_USAGE, TOP_DESC_TYPE, stride as u32, count]
}

/// `sizes_for(device, desc)`, answered from the cache when the switch is on and `key` was seen. `key` describes
/// `desc`'s layout (see [`blas_key`], [`top_key`]).
///
/// # Safety
/// `device` and `desc` are live and `key` is the layout of `desc`.
pub(crate) unsafe fn sizes_keyed(device: Id, desc: Id, key: impl FnOnce() -> Vec<u32>) -> Sizes {
    // SAFETY: by the caller.
    unsafe {
        if !on() {
            return sizes_for(device, desc);
        }
        let key = key();
        let cached = {
            let mut g = CACHE.lock().unwrap_or_else(|e| e.into_inner());
            let c = g.get_or_insert_with(Cache::default);
            let s = c.map.get(&key).copied();
            if s.is_some() {
                c.stats.hits += 1;
            }
            s
        };
        if let Some(s) = cached {
            if verify() {
                let live = sizes_for(device, desc);
                if (live.structure, live.build_scratch, live.refit_scratch) != (s.structure, s.build_scratch, s.refit_scratch) {
                    CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(|c| c.stats.mismatches += 1);
                    return live;
                }
            }
            return s;
        }
        let live = sizes_for(device, desc);
        let mut g = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        let c = g.get_or_insert_with(Cache::default);
        c.stats.misses += 1;
        if c.map.len() >= LIMIT {
            c.map.clear();
            c.stats.clears += 1;
        }
        c.map.insert(key, live);
        live
    }
}

pub(crate) fn stats() -> Stats {
    CACHE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or_else(Stats::default, |c| c.stats)
}

/// Empties the cache and its counters (tests).
#[cfg(test)]
pub(crate) fn clear() {
    *CACHE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

/// The report line.
pub(crate) fn line() -> Option<String> {
    static GATE: crate::rt_split::Throttle = crate::rt_split::Throttle::new();
    let s = stats();
    if s.hits + s.misses > 0 && !crate::rt_split::line_due(&GATE) {
        return None;
    }
    (s.hits + s.misses > 0).then(|| {
        format!(
            "tarponmsc rt: size queries (TARPON_RT_SIZE_CACHE): {} answered from the cache, {} asked of Metal, {} cache clears, {} verify mismatches",
            s.hits, s.misses, s.clears, s.mismatches
        )
    })
}

thread_local! {
    static SCRATCH: RefCell<Vec<Id>> = const { RefCell::new(Vec::new()) };
}

/// This thread's reusable vector of objects, empty (a fresh one when it is in use: nested use falls back).
pub(crate) fn scratch_take() -> Vec<Id> {
    SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

/// Gives the vector back (cleared) unless it grew past [`SCRATCH_KEEP_BYTES`].
pub(crate) fn scratch_put(mut v: Vec<Id>) {
    v.clear();
    if v.capacity() * size_of::<Id>() <= SCRATCH_KEEP_BYTES {
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            if s.capacity() < v.capacity() {
                *s = v;
            }
        });
    }
}
