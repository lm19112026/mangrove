//! A stress test of the heap syncs' locks with the switches of a play
//! session (`MANGROVE_PREP_OVERLAP`, `MANGROVE_SYNC_PARALLEL`, striped slot
//! keys, quick syncs): the submit worker's syncs and `mangrove-prep-next`'s
//! beside title threads that write records into the heap as bytes and make
//! views through calls, a thread that makes and drops shader-visible heaps,
//! and one that gives textures up, makes read slots and shows held ones.
//! Each thread counts its rounds; when one stops for [`STALL`], the hang
//! watchdog's marks (`crate::hang`) say where every thread is, and the
//! process ends (a deadlock would keep the harness waiting for good).
//!
//! Ignored: run it alone, with the switches in the environment, e.g.
//! `MANGROVE_SYNC_PARALLEL=4 MANGROVE_SLOT_STRIPES=1 MANGROVE_QUICK_SYNC=1
//! MANGROVE_TEST_STRESS_SECS=30 ... --ignored --exact descriptor::tests::hang_stress_tests::<name>`.

use super::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// A thread that has not counted a round for this long is stuck.
const STALL: Duration = Duration::from_secs(8);

struct Rand(u64);
impl Rand {
    fn next(&mut self) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 as usize
    }
}

/// The threads' names, in the order of their round counters.
const NAMES: [&str; 6] = [
    "the submit worker (syncs, kicks)",
    "title thread writing records as bytes 1",
    "title thread writing records as bytes 2",
    "title thread making views through calls",
    "a thread making and dropping shader-visible heaps",
    "a thread giving textures up, making read slots, showing held ones",
];

#[test]
#[ignore = "a stress test of the heap syncs' locks with a play session's switches"]
fn heap_syncs_beside_title_writes_heap_churn_and_evictions_never_stall() {
    let _serial = crate::prep_overlap::test_serial();
    crate::hang::TEST_ON.store(true, Ordering::Relaxed);
    const SLOTS: u32 = 1 << 16;
    const RING: usize = 4 << 20;
    let secs: u64 = std::env::var("MANGROVE_TEST_STRESS_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let page = crate::watch::PAGE;
    let pages = SLOTS as usize * 32 / page;
    let memory = crate::watch::tests::pool(pages);
    let ring = crate::watch::tests::pool(RING / page);
    crate::shadow::register(ring, ring as u64, RING as u64);
    let h = owner(
        HeapDesc {
            kind: VIEWS_KIND,
            count: SLOTS,
            flags: SHADER_VISIBLE,
            nodes: 1,
        },
        Placement {
            address: memory as u64,
            size: u64::from(SLOTS) * 32,
        },
    );
    if heap(h.0).host().is_none() {
        crate::shadow::unregister(ring, ring as u64);
        return; // no host GPU here
    }
    let cpu = slot::<extern "system" fn(This) -> u64>(h.0, 0x48)(h.0);
    eprintln!(
        "stress: {secs} s, sync parts {} (MANGROVE_SYNC_PARALLEL={:?}, MANGROVE_SLOT_STRIPES={:?}), slot heap at \
         {memory:#x} (CPU handles from {cpu:#x})",
        crate::sync_parallel::threads(),
        std::env::var("MANGROVE_SYNC_PARALLEL"),
        std::env::var("MANGROVE_SLOT_STRIPES"),
    );
    // Constant buffer views into the ring: records of ours, as the title
    // copies them into its heap.
    let records: Arc<Vec<[u32; 3]>> = Arc::new(
        (0..4096usize)
            .map(|n| {
                let address = ring as u64 + (n % 8192) as u64 * 512;
                let mut rec = [0u32; 8];
                create_cbv(
                    std::ptr::null(),
                    &[address as u32, (address >> 32) as u32, 256, 0],
                    rec.as_mut_ptr() as u64,
                );
                [rec[0], rec[1], rec[2]]
            })
            .collect(),
    );
    crate::prep_overlap::TEST_OVERLAP.store(true, Ordering::Release);
    let done = Arc::new(AtomicBool::new(false));
    let rounds: Arc<[AtomicU64; 6]> = Arc::new([const { AtomicU64::new(0) }; 6]);
    let mut threads = Vec::new();
    // The submit worker: a sync at each submission, the next one's begun on
    // mangrove-prep-next, then the rest of its preparing.
    {
        let (done, rounds) = (done.clone(), rounds.clone());
        threads.push(std::thread::spawn(move || {
            while !done.load(Ordering::Acquire) {
                sync_heaps();
                crate::prep_overlap::kick();
                let spin = Instant::now();
                while spin.elapsed() < Duration::from_micros(400) {
                    std::hint::spin_loop();
                }
                rounds[0].fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    // Title threads writing records as bytes.
    for t in 0..2 {
        let (done, rounds, records) = (done.clone(), rounds.clone(), records.clone());
        threads.push(std::thread::spawn(move || {
            let mut r = Rand(0x9e37_79b9 + t as u64);
            while !done.load(Ordering::Acquire) {
                for _ in 0..256 {
                    let i = r.next() % SLOTS as usize;
                    let k = r.next() % records.len();
                    // SAFETY: slot `i` of the heap's memory (guarded pages are
                    // opened by our handler).
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            records[k].as_ptr().cast::<u8>(),
                            (memory + i * 32) as *mut u8,
                            12,
                        );
                    }
                }
                rounds[1 + t].fetch_add(1, Ordering::Relaxed);
                std::thread::yield_now();
            }
        }));
    }
    // A title thread making views through calls into the heap.
    {
        let (done, rounds) = (done.clone(), rounds.clone());
        threads.push(std::thread::spawn(move || {
            let mut r = Rand(0x2545_f491);
            while !done.load(Ordering::Acquire) {
                for _ in 0..64 {
                    let i = (r.next() % SLOTS as usize) as u64;
                    let address = ring as u64 + (r.next() % 8192) as u64 * 512;
                    create_cbv(
                        std::ptr::null(),
                        &[address as u32, (address >> 32) as u32, 256, 0],
                        cpu + i * 32,
                    );
                }
                rounds[3].fetch_add(1, Ordering::Relaxed);
                std::thread::yield_now();
            }
        }));
    }
    // Shader-visible heaps made and dropped (the heaps' list written).
    {
        let (done, rounds) = (done.clone(), rounds.clone());
        threads.push(std::thread::spawn(move || {
            let small = crate::watch::tests::pool(1);
            while !done.load(Ordering::Acquire) {
                let other = owner(
                    HeapDesc {
                        kind: VIEWS_KIND,
                        count: (page / 32) as u32,
                        flags: SHADER_VISIBLE,
                        nodes: 1,
                    },
                    Placement {
                        address: small as u64,
                        size: page as u64,
                    },
                );
                std::thread::sleep(Duration::from_millis(2));
                drop(other);
                rounds[4].fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    // Textures given up, read slots made, held slots shown.
    {
        let (done, rounds) = (done.clone(), rounds.clone());
        threads.push(std::thread::spawn(move || {
            let mut r = Rand(0x1234_5678);
            let gone = std::collections::HashSet::from([0x7fff_0000_usize]);
            while !done.load(Ordering::Acquire) {
                evict(&gone);
                let read: Vec<u32> = (0..16)
                    .map(|_| (r.next() % SLOTS as usize) as u32)
                    .collect();
                make_read(&read);
                show_held();
                rounds[5].fetch_add(1, Ordering::Relaxed);
                std::thread::sleep(Duration::from_millis(1));
            }
        }));
    }
    // Watch: every thread counts a round at least every `STALL`.
    let started = Instant::now();
    let mut seen = [0u64; 6];
    let mut moved = [Instant::now(); 6];
    while started.elapsed() < Duration::from_secs(secs) {
        std::thread::sleep(Duration::from_millis(100));
        for (n, c) in rounds.iter().enumerate() {
            let v = c.load(Ordering::Relaxed);
            if v != seen[n] {
                (seen[n], moved[n]) = (v, Instant::now());
            } else if moved[n].elapsed() > STALL {
                let mut text = format!(
                    "stress: {} counted no round for {:?} after {:.1} s; rounds {seen:?}; marks:",
                    NAMES[n],
                    STALL,
                    started.elapsed().as_secs_f64()
                );
                for line in crate::hang::marks_for_test() {
                    text += "\n";
                    text += &line;
                }
                text += "\n  ";
                text += &crate::prep_overlap::hang_state();
                eprintln!("{text}");
                // The stuck threads would keep the harness waiting.
                std::process::exit(101);
            }
        }
    }
    done.store(true, Ordering::Release);
    for t in threads {
        t.join().expect("a stress thread");
    }
    crate::prep_overlap::TEST_OVERLAP.store(false, Ordering::Release);
    sync_heaps();
    eprintln!(
        "stress: done after {:.1} s; rounds {seen:?}",
        started.elapsed().as_secs_f64()
    );
    drop(h);
    crate::shadow::unregister(ring, ring as u64);
    crate::hang::TEST_ON.store(false, Ordering::Relaxed);
}
