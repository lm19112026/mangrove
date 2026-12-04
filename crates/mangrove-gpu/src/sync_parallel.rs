//! A heap sync's slots made on several threads (`MANGROVE_SYNC_PARALLEL=<n>`,
//! off by default).
//!
//! A heap sync gathers the slots whose records changed and makes them in
//! batches (`HostHeap::make_gathered_with_gpu`, `descriptor::host`). In a
//! world frame of Grand Theft Auto VI that was ~46,000-50,000 slots, made by
//! the submit worker alone in 51-60 ms, while the translation threads idled
//! at 12-15 %.
//!
//! With the switch a batch is split by the slots' publication stripe
//! (`SlotKeys`, `MANGROVE_SLOT_STRIPES=1`) into `n` parts, and each part is
//! made on its own thread (`mangrove-sync-par`, the syncing thread making
//! one). A part holds the stripes of its own slots (stripe `s` with
//! `s % n` its lane) instead of all of them, so parts never wait for each
//! other there and a title thread making a view waits only for the part that
//! holds its slot's stripe. Each part writes its descriptor templates into
//! its own lane of the staging heap. What the parts share they take as a
//! batch does: a heap's census (`bindless::Viewed`, noting) is taken by one
//! part at a time, the kept table, the retire list. The slots are the ones
//! the sync gathered (none made twice); a part publishes its slots as a
//! batch does, and the sync returns once every part has, so a submission
//! sees all of them, as before. Parts of one batch are disjoint slots, so
//! the order they publish in changes no slot's value, and the census counts
//! the same.
//!
//! With the switch a stripe is a block of [`BLOCK`] slots in a row rather
//! than every 64th slot, so a part writes runs of neighbouring entries of the
//! per-slot tables instead of sharing their cache lines with the others.
//!
//! Batches are `n` times larger with the switch (`MANGROVE_SYNC_BATCH` slots
//! a part). Without striped slot keys the parts would take the one
//! publication lock in turn: the switch is then left off. The part threads
//! are raised with the submit worker they help (`MANGROVE_CORES=auto`,
//! `MANGROVE_HOST_QOS`; `crate::cores::Role::SyncPart`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Gathered slots: index and record.
pub(crate) type Gathered = Vec<(u32, [u32; 3])>;

/// The publication stripes of a heap's slot keys (`SlotKeys`).
pub(crate) const STRIPES: u32 = 64;

/// Slots in a row that share a stripe while the switch is on.
const BLOCK: u32 = 64;

/// The publication stripe of slot `index` (`SlotKeys`): `index % 64`, as
/// without the switch, or with it blocks of [`BLOCK`] slots in a row, so a
/// part's slots are runs of neighbours: parts taking every 64th slot wrote
/// the same cache lines of every per-slot table (the slots' keys, strides,
/// marks, the descriptors themselves) from different cores.
pub(crate) fn stripe(index: u32) -> u32 {
    if blocks() {
        index / BLOCK % STRIPES
    } else {
        index % STRIPES
    }
}

fn blocks() -> bool {
    #[cfg(test)]
    match TEST_BLOCKS.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    threads() >= 2
}

/// Tests: stripes of single slots (1) or of blocks (2), else as the switch.
#[cfg(test)]
pub(crate) static TEST_BLOCKS: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `MANGROVE_SYNC_PARALLEL=<n>`: threads making a batch's slots (the syncing
/// thread included), a power of two from 2 to 8 (larger values take 8,
/// others the power of two below); unset, `0` or `1`: off.
pub(crate) fn threads() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        let n = parse(std::env::var("MANGROVE_SYNC_PARALLEL").ok().as_deref());
        if n > 1 && !crate::switch::on("MANGROVE_SLOT_STRIPES") {
            tracing::warn!(
                "MANGROVE_SYNC_PARALLEL needs MANGROVE_SLOT_STRIPES=1 (the parts hold their own stripes): left off"
            );
            return 0;
        }
        if n > 1 {
            tracing::info!(
                threads = n,
                "heap syncs make their slots on several threads (MANGROVE_SYNC_PARALLEL)"
            );
        }
        n
    })
}

fn parse(value: Option<&str>) -> u32 {
    let n = value
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0)
        .min(8);
    if n < 2 {
        0
    } else {
        1 << (31 - n.leading_zeros())
    }
}

/// A pool of `parts - 1` threads, made once for each `parts` (one in a run;
/// tests ask for others).
fn pool_of(parts: u32) -> Option<&'static rayon::ThreadPool> {
    static POOLS: std::sync::Mutex<Vec<(u32, Option<&'static rayon::ThreadPool>)>> =
        std::sync::Mutex::new(Vec::new());
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, pool)) = pools.iter().find(|(n, _)| *n == parts) {
        return pool;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(parts as usize - 1)
        .thread_name(|i| format!("mangrove-sync-par {i}"))
        // As the submit worker they help: raised with it.
        .start_handler(|_| crate::cores::started(crate::cores::Role::SyncPart))
        .build()
        .ok()
        .map(|pool| &*Box::leak(Box::new(pool)));
    pools.push((parts, pool));
    pool
}

thread_local! {
    /// The part of a batch this thread makes, of how many (`make`).
    static LANE: std::cell::Cell<Option<(u32, u32)>> = const { std::cell::Cell::new(None) };
}

/// The part of a batch this thread is making (`(lane, parts)`), if any:
/// it holds the stripes `s` with `s % parts == lane` ([`STRIPES`]).
pub(crate) fn lane() -> Option<(u32, u32)> {
    LANE.with(std::cell::Cell::get)
}

fn with_lane<R>(lane: u32, parts: u32, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<(u32, u32)>);
    impl Drop for Reset {
        fn drop(&mut self) {
            LANE.with(|l| l.set(self.0));
        }
    }
    let _reset = Reset(LANE.with(|l| l.replace(Some((lane, parts)))));
    f()
}

/// The slots a sync gathers before making them: `base` (`MANGROVE_SYNC_BATCH`)
/// for each part.
pub(crate) fn batch_slots(base: usize) -> usize {
    match threads() {
        0 => base,
        n => base.saturating_mul(n as usize),
    }
}

/// The staging slots a batch's templates may take, `first..count` whole, or
/// this part's lane of them.
pub(crate) fn templates(first: u32, count: u32) -> (u32, u32) {
    match lane() {
        Some((lane, parts)) if count > first => {
            let each = (count - first) / parts;
            (first + lane * each, first + (lane + 1) * each)
        }
        _ => (first, count),
    }
}

/// Makes the `gathered` slots with `make` (the batch's making on the host),
/// on [`threads`] threads when the switch is on, and empties `gathered`. A
/// part never splits again.
pub(crate) fn make(gathered: &mut Gathered, make: impl Fn(&mut Gathered) + Sync) {
    if lane().is_some() {
        make(gathered);
        gathered.clear();
        return;
    }
    make_in_parts(gathered, threads(), make);
}

/// [`make`] in `parts` parts (fewer than 2, or fewer than two slots a part:
/// on this thread, whole).
pub(crate) fn make_in_parts(
    gathered: &mut Gathered,
    parts: u32,
    make: impl Fn(&mut Gathered) + Sync,
) {
    let pool = (parts >= 2 && gathered.len() >= 2 * parts as usize)
        .then(|| pool_of(parts))
        .flatten();
    let Some(pool) = pool else {
        make(gathered);
        gathered.clear();
        return;
    };
    let started = std::time::Instant::now();
    let mut split: Vec<Gathered> = (0..parts)
        .map(|_| Vec::with_capacity(gathered.len() / parts as usize + 1))
        .collect();
    for &slot in gathered.iter() {
        split[(stripe(slot.0) % parts) as usize].push(slot);
    }
    gathered.clear();
    let busy = AtomicU64::new(0);
    static HANG_PART: crate::hang::Label =
        crate::hang::Label("a part of a heap sync's slots (MANGROVE_SYNC_PARALLEL)");
    static HANG_PARTS: crate::hang::Label =
        crate::hang::Label("a heap sync's parts, made beside it (MANGROVE_SYNC_PARALLEL)");
    let _parts = crate::hang::within(&HANG_PARTS);
    let timed = |lane: u32, part: &mut Gathered| {
        let began = std::time::Instant::now();
        let _part = crate::hang::within(&HANG_PART);
        with_lane(lane, parts, || make(part));
        busy.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    };
    let (first, rest) = split.split_at_mut(1);
    pool.in_place_scope(|scope| {
        for (i, part) in rest.iter_mut().enumerate() {
            let timed = &timed;
            scope.spawn(move |_| timed(i as u32 + 1, part));
        }
        timed(0, &mut first[0]);
    });
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(busy.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// Batches made in parts, their wall nanoseconds, the parts' summed.
static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The frame report's line, per frame over `frames`.
pub(crate) fn log(frames: f64) {
    if threads() < 2 {
        return;
    }
    let s = STATS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    tracing::info!(
        "heap slots made on {} threads per frame (MANGROVE_SYNC_PARALLEL): {:.1} batches in {:.1} ms, the parts \
         {:.1} ms together (the \"making them\" and \"heap slots made again\" times are the parts' summed)",
        threads(),
        s[0] as f64 / frames,
        s[1] as f64 / 1e6 / frames,
        s[2] as f64 / 1e6 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptor::host::HostHeap;

    /// Constant buffer views into `ring` (registered title memory), records
    /// of ours as the title copies them into its heap: `n` of them, `[tag,
    /// view, generation]`.
    fn records(ring: u64, n: usize) -> Vec<[u32; 3]> {
        (0..n)
            .map(|k| {
                let mut rec = [0u32; 8];
                let address = ring + (k % 8192) as u64 * 512;
                crate::descriptor::create_cbv(
                    std::ptr::null(),
                    &[address as u32, (address >> 32) as u32, 256, 0],
                    rec.as_mut_ptr() as u64,
                );
                [rec[0], rec[1], rec[2]]
            })
            .collect()
    }

    fn put(mem: &mut [u8], i: usize, rec: [u32; 3]) {
        for (k, w) in rec.iter().enumerate() {
            mem[i * 32 + 4 * k..i * 32 + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    struct Rand(u64);
    impl Rand {
        fn next(&mut self) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 as usize
        }
    }

    /// Syncs `pages` (of `page_slots` slots) of `mem` into `host` (title slot
    /// `i` at `start + 32 i`), the slots gathered made in `parts` parts.
    fn sync(host: &HostHeap, mem: &[u8], pages: &[u32], page_slots: u32, parts: u32) {
        let start = mem.as_ptr() as u64;
        let mut gathered = Vec::new();
        for &p in pages {
            let (first, last) = (p * page_slots, (p + 1) * page_slots);
            let (b0, b1) = (first as usize * 32, last as usize * 32);
            host.sync_slots_bytes_gathered(
                first,
                last,
                start,
                32,
                start + b0 as u64,
                &mem[b0..b1],
                &mut gathered,
            );
        }
        make_in_parts(&mut gathered, parts, |part| {
            host.make_gathered(part, start, 32)
        });
        assert!(gathered.is_empty(), "every gathered slot made");
    }

    /// Made in parts, every slot holds the view of the last record written
    /// to it, as made whole: over slots changed again and again, many of
    /// them the same view (templates), some made null; with stripes of
    /// single slots and of blocks.
    #[test]
    fn parts_make_each_slot_from_its_last_record() {
        const SLOTS: u32 = 1 << 15;
        const PAGE_SLOTS: u32 = 2_048;
        const RING: usize = 4 << 20;
        let ring = crate::watch::tests::pool(RING / crate::watch::PAGE);
        crate::shadow::register(ring, ring as u64, RING as u64);
        struct Reset(usize);
        impl Drop for Reset {
            fn drop(&mut self) {
                TEST_BLOCKS.store(0, Ordering::Relaxed);
                crate::shadow::unregister(self.0, self.0 as u64);
            }
        }
        let _reset = Reset(ring);
        for blocks in [1u8, 2] {
            TEST_BLOCKS.store(blocks, Ordering::Relaxed);
            let (Some(whole), Some(in_parts)) =
                (HostHeap::new(false, SLOTS), HostHeap::new(false, SLOTS))
            else {
                return; // no host GPU here
            };
            let recs = records(ring as u64, 300);
            let mut mem = vec![0u8; SLOTS as usize * 32];
            let mut rand = Rand(0x2545_f491 + u64::from(blocks));
            let pages: Vec<u32> = (0..SLOTS / PAGE_SLOTS).collect();
            for round in 0..6 {
                for _ in 0..12_000 {
                    let i = rand.next() % SLOTS as usize;
                    let rec = if rand.next().is_multiple_of(5) {
                        [0; 3]
                    } else {
                        recs[rand.next() % recs.len()]
                    };
                    put(&mut mem, i, rec);
                }
                sync(&whole, &mem, &pages, PAGE_SLOTS, 1);
                sync(&in_parts, &mem, &pages, PAGE_SLOTS, 4);
                for i in 0..SLOTS {
                    assert_eq!(
                        in_parts.made_key(i),
                        whole.made_key(i),
                        "blocks {blocks}, round {round}: slot {i} made in parts as made whole"
                    );
                    assert_eq!(
                        in_parts.kept(i),
                        whole.kept(i),
                        "blocks {blocks}, round {round}: slot {i} holds as made whole"
                    );
                }
            }
        }
    }

    /// A heap sync's making, as a world frame of Grand Theft Auto VI has it
    /// (`bench_gta_heap_sync`'s: 700 pages of a heap of two million slots, 57
    /// slots a page changed a sync, two in three to zeros, else to another
    /// constant buffer view), whole and in 2, 4 and 8 parts. Prints the ms a
    /// sync. `... --lib bench_sync_parallel -- --ignored --nocapture` with
    /// `MANGROVE_SLOT_STRIPES=1` (without the stripes the parts take the one
    /// publication lock in turn) and the heap-sync switches of a run.
    #[test]
    #[ignore = "times a heap sync's making in parts"]
    fn bench_sync_parallel() {
        const SLOTS: u32 = 1 << 21;
        const PAGE_SLOTS: u32 = 2_048;
        const PAGES: u32 = 700;
        const CHANGED: usize = 57;
        const RING: usize = 4 << 20;
        let ring = crate::watch::tests::pool(RING / crate::watch::PAGE);
        crate::shadow::register(ring, ring as u64, RING as u64);
        let Some(host) = HostHeap::new(false, SLOTS) else {
            crate::shadow::unregister(ring, ring as u64);
            return;
        };
        TEST_BLOCKS.store(2, Ordering::Relaxed);
        let recs = records(ring as u64, 2048);
        let mut mem = vec![0u8; SLOTS as usize * 32];
        let pages: Vec<u32> = (0..PAGES)
            .map(|p| (p * 977) % (SLOTS / PAGE_SLOTS))
            .collect();
        for &p in &pages {
            for j in 0..PAGE_SLOTS {
                let i = (p * PAGE_SLOTS + j) as usize;
                put(&mut mem, i, recs[i / 3 % recs.len()]);
            }
        }
        let mut rand = Rand(0x9e37_79b9);
        let mut change = |mem: &mut [u8]| {
            for &p in &pages {
                for _ in 0..CHANGED {
                    let i = (p * PAGE_SLOTS) as usize + rand.next() % PAGE_SLOTS as usize;
                    let zero = mem[i * 32..i * 32 + 12].iter().all(|&b| b == 0);
                    let rec = if !zero && !rand.next().is_multiple_of(3) {
                        [0; 3]
                    } else {
                        recs[rand.next() % 64]
                    };
                    put(mem, i, rec);
                }
            }
        };
        let made = || {
            crate::descriptor::SYNC_STATS[crate::descriptor::SyncStat::Made as usize]
                .load(Ordering::Relaxed)
        };
        sync(&host, &mem, &pages, PAGE_SLOTS, 1);
        for _ in 0..3 {
            change(&mut mem);
            sync(&host, &mem, &pages, PAGE_SLOTS, 1);
        }
        for round in 0..2 {
            for parts in [1u32, 2, 4, 8] {
                let passes = 10;
                let mut took = std::time::Duration::ZERO;
                let before = made();
                for _ in 0..passes {
                    change(&mut mem);
                    let started = std::time::Instant::now();
                    sync(&host, &mem, &pages, PAGE_SLOTS, parts);
                    took += started.elapsed();
                }
                let slots = made().saturating_sub(before) as f64 / f64::from(passes);
                eprintln!(
                    "heap sync made in {parts} part(s), round {round}: {:.1} ms a sync of {slots:.0} slots made \
                     again ({:.2} us a slot)",
                    took.as_secs_f64() * 1e3 / f64::from(passes),
                    took.as_secs_f64() * 1e6 / f64::from(passes) / slots.max(1.0),
                );
            }
        }
        TEST_BLOCKS.store(0, Ordering::Relaxed);
        drop(host);
        crate::shadow::unregister(ring, ring as u64);
    }

    #[test]
    fn threads_are_a_power_of_two_up_to_eight() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("1")), 0);
        assert_eq!(parse(Some("2")), 2);
        assert_eq!(parse(Some("3")), 2);
        assert_eq!(parse(Some("6")), 4);
        assert_eq!(parse(Some("64")), 8);
    }

    #[test]
    fn each_part_takes_its_own_lane_of_staging() {
        assert_eq!(
            templates(17, 1024),
            (17, 1024),
            "the whole staging outside a part"
        );
        let lanes: Vec<_> = (0..4)
            .map(|l| with_lane(l, 4, || templates(17, 1024)))
            .collect();
        for w in lanes.windows(2) {
            assert!(w[0].1 <= w[1].0, "lanes do not overlap: {lanes:?}");
        }
        assert!(lanes.iter().all(|&(a, b)| a >= 17 && b <= 1024 && a < b));
    }

    #[test]
    fn a_stripe_is_a_slot_or_a_block_of_slots() {
        TEST_BLOCKS.store(1, Ordering::Relaxed);
        assert_eq!((stripe(0), stripe(1), stripe(64), stripe(65)), (0, 1, 0, 1));
        TEST_BLOCKS.store(2, Ordering::Relaxed);
        assert_eq!(
            (stripe(0), stripe(63), stripe(64), stripe(64 * 64)),
            (0, 0, 1, 0)
        );
        TEST_BLOCKS.store(0, Ordering::Relaxed);
    }
}
