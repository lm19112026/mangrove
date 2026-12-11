//! `MANGROVE_GPU_VIEWS_HEAD=check`: the head's translation proves itself.
//!
//! The head (`MANGROVE_GPU_VIEWS_HEAD=1`) makes the slots a sync wrote on
//! the GPU. With `check`, each head also samples some of its slots and
//! remembers the records they were made from. Once the head's submission
//! has landed, the same records are made on the CPU, the way the page sync
//! makes them, into a scratch heap of the same size, and the entry the GPU
//! left in the real heap is compared with the CPU's, field by field.
//!
//! What is left out, so that a difference means a difference:
//! - slots the head left to the CPU (its miss list, drained at the landing);
//! - slots whose record the title rewrote since the head (the real slot is
//!   another view's by now);
//! - the texture view id: two views of one texture are two ids, so only
//!   "both have one" or "neither has" compares.
//!
//! A mismatch is logged with the heap, the slot, the record and both
//! entries; the frame report's line counts them (must be 0).

#[cfg(windows)]
use std::collections::HashMap;
#[cfg(windows)]
use std::ffi::c_void;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(windows)]
use std::sync::{Arc, Mutex};

#[cfg(windows)]
use super::host::HostHeap;

/// Whether `MANGROVE_GPU_VIEWS_HEAD=check` is set.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled_from(std::env::var("MANGROVE_GPU_VIEWS_HEAD").ok().as_deref()))
}

fn enabled_from(value: Option<&str>) -> bool {
    value.map(str::trim) == Some("check")
}

/// How many slots of one heap a head samples.
const SAMPLE: usize = 24;
/// How many heads wait for their landing at most.
#[cfg(windows)]
const PENDING_MAX: usize = 64;
/// How many mismatches are logged one by one.
#[cfg(windows)]
const LOGGED: u64 = 200;

/// Up to `n` slots of `runs` (first slot, end slot), spread evenly over
/// all of them in order.
fn sample(runs: &[(u32, u32)], n: usize) -> Vec<u32> {
    let total: u64 = runs
        .iter()
        .map(|&(a, b)| u64::from(b.saturating_sub(a)))
        .sum();
    if total == 0 || n == 0 {
        return Vec::new();
    }
    let take = (n as u64).min(total);
    let mut out = Vec::with_capacity(take as usize);
    for k in 0..take {
        // The k-th of `take` evenly spaced positions in 0..total.
        let mut at = k * total / take;
        for &(a, b) in runs {
            let len = u64::from(b.saturating_sub(a));
            if at < len {
                out.push(a + at as u32);
                break;
            }
            at -= len;
        }
    }
    out
}

/// One heap's runs in a head: (heap address, title start, step, runs).
#[cfg(windows)]
pub(crate) type HeadRuns = (usize, u64, u64, Vec<(u32, u32)>);

/// One head's sample of one heap, waiting for the head to land.
#[cfg(windows)]
struct Pending {
    heap: usize,
    fence: u64,
    start: u64,
    step: u64,
    slots: Vec<(u32, [u32; 3])>,
}

#[cfg(windows)]
static PENDING: Mutex<Vec<Pending>> = Mutex::new(Vec::new());

/// The CPU-made twin of a heap, by the heap's address.
#[cfg(windows)]
static SCRATCH: Mutex<Option<HashMap<usize, Arc<HostHeap>>>> = Mutex::new(None);

/// `[heads checked, slots compared, equal, skipped (rewritten or missed), mismatches]`.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// At a head's queueing: samples `runs` of the heap at `heap` (title slots
/// from `start`, `step` bytes apart) and remembers their records, to be
/// compared once `fence` has landed.
#[cfg(windows)]
pub(crate) fn queue(heap: usize, fence: u64, start: u64, step: u64, runs: &[(u32, u32)]) {
    let slots: Vec<(u32, [u32; 3])> = sample(runs, SAMPLE)
        .into_iter()
        .filter_map(|slot| {
            let mut bytes = [0u8; 12];
            let at = start + u64::from(slot) * step;
            crate::host::read_into(at as *const u8, &mut bytes).then(|| {
                let word =
                    |k: usize| u32::from_le_bytes(bytes[k * 4..k * 4 + 4].try_into().expect("4"));
                (slot, [word(0), word(1), word(2)])
            })
        })
        .collect();
    if slots.is_empty() {
        return;
    }
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if pending.len() >= PENDING_MAX {
        pending.remove(0);
    }
    pending.push(Pending {
        heap,
        fence,
        start,
        step,
        slots,
    });
}

/// What two entries say: equal, or the first field that differs (0 the
/// buffer address, 1 the texture view, 2 the metadata). The texture view id
/// compares as present or absent.
fn classify(gpu: [u64; 3], cpu: [u64; 3]) -> Option<usize> {
    if gpu[0] != cpu[0] {
        return Some(0);
    }
    if (gpu[1] == 0) != (cpu[1] == 0) {
        return Some(1);
    }
    if gpu[2] != cpu[2] {
        return Some(2);
    }
    None
}

#[cfg(windows)]
type ReadFn = unsafe extern "system" fn(*mut c_void, u32, u32, *mut [u64; 3]) -> i32;

/// The d3d12 export that reads the heap entries back (`MangroveReadHeapEntries`).
#[cfg(windows)]
fn read_api() -> Option<ReadFn> {
    static API: OnceLock<Option<ReadFn>> = OnceLock::new();
    *API.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: `d3d12.dll` is loaded before any host descriptor heap sync.
        let module = unsafe { GetModuleHandleA(c"d3d12.dll".as_ptr().cast()) };
        if module.is_null() {
            return None;
        }
        // SAFETY: valid loaded module and NUL-terminated export name.
        let sym = unsafe { GetProcAddress(module, c"MangroveReadHeapEntries".as_ptr().cast()) }?;
        // SAFETY: the export's ABI, as `mangrove-d3d12` declares it.
        Some(unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, ReadFn>(sym) })
    })
}

#[cfg(windows)]
fn entry(heap: &HostHeap, slot: u32) -> Option<[u64; 3]> {
    let api = read_api()?;
    let mut out = [0u64; 3];
    // SAFETY: our heap, borrowed for the call; `slot` is below its count.
    let hr = unsafe { api(heap.raw_heap(), slot, 1, &mut out) };
    (hr >= 0).then_some(out)
}

/// After the host heaps' miss rounds landed up to `landed`: compares every
/// pending head's sample whose submission has landed. `owed` is each
/// heap's slots the heads left to the CPU: (title start, heap address,
/// step, slots).
#[cfg(windows)]
pub(crate) fn drain(landed: u64, owed: &[(u64, usize, u64, Vec<u32>)]) {
    let ready: Vec<Pending> = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let (ready, waiting): (Vec<_>, Vec<_>) = std::mem::take(&mut *pending)
            .into_iter()
            .partition(|p| p.fence <= landed);
        *pending = waiting;
        ready
    };
    for p in ready {
        // SAFETY: the heap is listed by the sync that queued this sample;
        // one that went since is skipped by its address missing below.
        let heaps = super::SHADER_HEAPS
            .read()
            .unwrap_or_else(|e| e.into_inner());
        if !heaps.iter().any(|&(s, _, h)| (s, h) == (p.start, p.heap)) {
            continue;
        }
        // SAFETY: listed under the lock we hold, so not yet dropped.
        let heap = unsafe { &*(p.heap as *const super::Heap) };
        let Some(Some(host)) = heap.host.get() else {
            continue;
        };
        let missed: std::collections::HashSet<u32> = owed
            .iter()
            .filter(|o| o.1 == p.heap)
            .flat_map(|o| o.3.iter().copied())
            .collect();
        let scratch = {
            let mut map = SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
            let map = map.get_or_insert_with(Default::default);
            match map.get(&p.heap) {
                Some(s) if s.count() == host.count() => s.clone(),
                _ => match HostHeap::new(false, host.count()) {
                    Some(s) => {
                        let s = Arc::new(s);
                        map.insert(p.heap, s.clone());
                        s
                    }
                    None => continue,
                },
            }
        };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        for &(slot, record) in &p.slots {
            let at = p.start + u64::from(slot) * p.step;
            // SAFETY: a slot of the title's heap, listed above.
            let now = unsafe { (at as *const [u32; 3]).read_unaligned() };
            if now != record || missed.contains(&slot) {
                STATS[3].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            scratch.check_make(slot, at);
            let (Some(gpu), Some(cpu)) = (entry(host, slot), entry(&scratch, slot)) else {
                STATS[3].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            STATS[1].fetch_add(1, Ordering::Relaxed);
            match classify(gpu, cpu) {
                None => {
                    STATS[2].fetch_add(1, Ordering::Relaxed);
                }
                Some(field) => {
                    if STATS[4].fetch_add(1, Ordering::Relaxed) < LOGGED {
                        tracing::warn!(
                            heap = format_args!("{:#x}", p.heap),
                            slot,
                            ?record,
                            field,
                            gpu = ?gpu,
                            cpu = ?cpu,
                            "GPU views head check: the head left another entry than the CPU makes"
                        );
                    }
                }
            }
        }
    }
}

/// The frame report's line (`MANGROVE_GPU_VIEWS_HEAD=check`).
pub(crate) fn line(frames: f64) -> Option<String> {
    if !enabled() {
        return None;
    }
    let [heaps, compared, equal, skipped, bad] =
        std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed));
    if heaps == 0 && skipped == 0 {
        return None;
    }
    Some(format!(
        "GPU views head check (MANGROVE_GPU_VIEWS_HEAD=check) per frame: {:.1} heap samples, {:.0} slots compared, {:.0} equal, {:.0} left out (rewritten since, or owed to the CPU), {:.1} MISMATCHES (must be 0; each is logged)",
        heaps as f64 / frames,
        compared as f64 / frames,
        equal as f64 / frames,
        skipped as f64 / frames,
        bad as f64 / frames,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_the_word_check() {
        assert!(enabled_from(Some("check")));
        assert!(!enabled_from(Some("1")));
        assert!(!enabled_from(None));
    }

    /// The sample takes slots spread over every run, in order, at most `n`,
    /// each inside a run.
    #[test]
    fn the_sample_spreads_over_the_runs() {
        assert!(sample(&[], 8).is_empty());
        assert!(sample(&[(5, 5)], 8).is_empty());
        assert_eq!(sample(&[(10, 14)], 8), vec![10, 11, 12, 13]);
        let runs = [(0, 100), (1000, 1100)];
        let s = sample(&runs, 4);
        assert_eq!(s, vec![0, 50, 1000, 1050]);
        let many = sample(&runs, SAMPLE);
        assert_eq!(many.len(), SAMPLE);
        assert!(many.windows(2).all(|w| w[0] < w[1]));
        assert!(
            many.iter()
                .all(|&x| (0..100).contains(&x) || (1000..1100).contains(&x))
        );
    }

    /// Entries compare field by field; the texture view id by presence.
    #[test]
    fn entries_compare_field_by_field() {
        let a = [0x1000, 0, 0x55];
        assert_eq!(classify(a, a), None);
        assert_eq!(classify(a, [0x2000, 0, 0x55]), Some(0));
        assert_eq!(classify(a, [0x1000, 0, 0x56]), Some(2));
        // Two views of one texture are two ids: equal.
        assert_eq!(classify([0, 7, 9], [0, 8, 9]), None);
        // One has a view and the other none.
        assert_eq!(classify([0, 7, 9], [0, 0, 9]), Some(1));
    }
}
