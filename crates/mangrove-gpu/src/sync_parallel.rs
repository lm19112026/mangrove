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
//!
//! # `MANGROVE_SYNC_PARTS` (off by default; with `MANGROVE_SYNC_PARALLEL`)
//!
//! Above, a batch is cut into as many parts as there are threads, one
//! each, so the sync waits for the slowest thread: with eight threads on an
//! M5 Max (six Super cores, of which the chain's other threads need three)
//! the parts ran twice as long each (mt339, mt341: the wall time of four,
//! for twice the processor time), and `MANGROVE_CORES` raised none of the
//! seven, because they do not all fit the fastest cores. And of the
//! worker's own syncs (mt359: 6.7 a frame, 15.2 ms of its 72 with 5.0 ms
//! waiting for a sync ahead in progress) 4.1 ran on `mangrove-sync-lands`, a
//! thread at normal priority two thirds of its time on Performance cores.
//!
//! With `MANGROVE_SYNC_PARTS=auto` (or a number of pool threads, and
//! `/<lanes>`: [`Scheme`]):
//!
//! - The threads take a batch's parts from a queue ([`Queue`]). A batch can be cut into
//!   more parts than threads (up to [`Scheme::lanes`] lanes, at least
//!   [`CHUNK`] slots each: [`parts_for`]), so a part on a slow core holds
//!   up one chunk, not a thread's share; `auto` keeps as many parts as
//!   threads (see [`Scheme::of`] for what more cost in the bench).
//! - The pool is as many raised threads as fit the fastest cores beside the
//!   rest of the chain (`cores::sync_fit`, `mangrove-sync-par`), and, when
//!   more are asked for than fit, helpers at the priority they start with
//!   (`mangrove-sync-help`). A helper never takes one of the last chunks,
//!   as many as there are fast threads on the batch: at half their speed
//!   or better its chunk is done before theirs, so the sync does not wait
//!   for a helper. `auto` has none: the parts slow each other down on what
//!   they share (the reference counts of what a slot views, the kept
//!   table), more than a helper adds.
//! - A thread that has nothing to do but wait for the sync in progress
//!   makes chunks of it ([`help_until`]): the worker at the gate
//!   (`prep_overlap::one_at_a_time`: the sync ahead took the ranges it needs,
//!   so it cannot go first, but it can help finish), and
//!   `mangrove-prep-next` once the worker's own sync has begun
//!   (`prep_overlap`). So the worker's sync is made by the raised parts,
//!   the syncing thread and `mangrove-prep-next`, and helped by the others.
//!
//! The slots made are the same: a part is still the slots of the stripes
//! `s % parts == lane`, whoever makes it, and each is made once (the parts
//! take the heap's census one at a time, as without the switch).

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

/// `MANGROVE_SYNC_PARTS`: the pool and the lanes of the chunk queue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Scheme {
    /// Threads of the pool (the syncing thread is one more).
    pub pool: u32,
    /// Of them `mangrove-sync-par`: raised by `MANGROVE_CORES`' plan.
    pub raised: u32,
    /// And `mangrove-sync-help`: as started, never taking a batch's last
    /// chunks.
    pub helpers: u32,
    /// The most parts a batch is cut into (a power of two).
    pub lanes: u32,
}

/// The most lanes: a lane holds `64 / lanes` stripes ([`STRIPES`]).
const MAX_LANES: u32 = 32;

/// The most pool threads.
const MAX_POOL: u32 = 15;

impl Scheme {
    /// From what the switch asks (`pool`, `lanes`: `None` for the
    /// machine's), `MANGROVE_SYNC_PARALLEL`'s `threads`, the Mac's cores if
    /// known, whether `MANGROVE_CORES` raises the chain (`raising`) and
    /// `MANGROVE_PREP_OVERLAP`.
    ///
    /// The machine's pool (`auto`): `MANGROVE_SYNC_PARALLEL`'s threads, as
    /// many of them as fit the fastest level beside the rest of the chain
    /// (three on an M5 Max), and no helper: in `bench_sync_queued` (one
    /// title buffer under every view, the hardest case for the counts the
    /// parts share) a slot cost 1.1 us on each of four threads and 2.5 on
    /// each of eight with four helpers (5.3 on a helper), so a sync took
    /// 24.7 ms instead of 12.6. A number asks for that many threads: those
    /// that fit are raised, the others help. Without the cores, or with
    /// nothing raised, the threads are alike, none a helper.
    /// The lanes: `threads` while the threads on a batch are no more (parts
    /// as without the switch: eight lanes for four threads cost 10-15 % in
    /// that bench, 16.4 ms a sync against 12.6 with ~2 ms of the bench's
    /// drift, and help only where threads are unlike); with more threads,
    /// twice their number as a power of two, at most 16.
    pub(crate) fn of(
        pool: Option<u32>,
        lanes: Option<u32>,
        threads: u32,
        layout: Option<&crate::darwin::Layout>,
        raising: bool,
        overlap: bool,
    ) -> Self {
        let fit = layout
            .filter(|_| raising)
            .map(|l| crate::cores::sync_fit(l, overlap));
        let pool = pool
            .unwrap_or_else(|| threads.saturating_sub(1).min(fit.unwrap_or(u32::MAX)))
            .clamp(1, MAX_POOL);
        let raised = fit.map_or(pool, |fit| fit.min(pool));
        let lanes = lanes
            .unwrap_or_else(|| {
                if pool < threads {
                    threads
                } else {
                    (2 * (pool + 1)).next_power_of_two().min(16)
                }
            })
            .clamp(threads.max(2), MAX_LANES);
        Self {
            pool,
            raised,
            helpers: pool - raised,
            // The power of two below, as `threads` is one.
            lanes: 1 << (31 - lanes.leading_zeros()),
        }
    }

    /// The threads a batch never waits for a helper behind: the syncing
    /// thread and the raised parts.
    fn fast(&self) -> usize {
        1 + self.raised as usize
    }
}

/// What `MANGROVE_SYNC_PARTS` asks for: `None` off (unset, empty, `0`,
/// `off`); else the pool's threads (`auto` or `on`: `None`, the machine's;
/// a number: that many, a word not understood the machine's) and after a
/// `/` the lanes (`None` without: the machine's).
fn parse_parts(value: Option<&str>) -> Option<(Option<u32>, Option<u32>)> {
    let value = value?.trim();
    let (pool, lanes) = match value.split_once('/') {
        Some((pool, lanes)) => (
            pool.trim(),
            lanes.trim().parse::<u32>().ok().filter(|&n| n >= 2),
        ),
        None => (value, None),
    };
    match pool {
        "" | "0" | "off" => None,
        "auto" | "on" => Some((None, lanes)),
        n => Some((n.parse::<u32>().ok().filter(|&n| n >= 1), lanes)),
    }
}

/// `MANGROVE_SYNC_PARTS`: the scheme, if the switch is on (and
/// `MANGROVE_SYNC_PARALLEL` is, which it sits on).
pub(crate) fn scheme() -> Option<&'static Scheme> {
    static S: OnceLock<Option<Scheme>> = OnceLock::new();
    S.get_or_init(|| {
        let (pool, lanes) = parse_parts(std::env::var("MANGROVE_SYNC_PARTS").ok().as_deref())?;
        let threads = threads();
        if threads < 2 {
            tracing::warn!("MANGROVE_SYNC_PARTS needs MANGROVE_SYNC_PARALLEL (2 or more, with MANGROVE_SLOT_STRIPES=1): left off");
            return None;
        }
        let scheme = Scheme::of(
            pool,
            lanes,
            threads,
            crate::darwin::layout(),
            crate::cores::cores_switch() == crate::cores::Cores::Auto,
            crate::prep_overlap::on(),
        );
        tracing::info!(
            "heap syncs' parts come from a queue of chunks (MANGROVE_SYNC_PARTS): {}",
            scheme.text()
        );
        Some(scheme)
    })
    .as_ref()
}

impl Scheme {
    /// "mangrove-sync-par x3 (raised with MANGROVE_CORES), mangrove-sync-help
    /// x4 (as started), up to 16 parts a batch".
    fn text(&self) -> String {
        format!(
            "mangrove-sync-par x{} (raised with MANGROVE_CORES=auto), mangrove-sync-help x{} (as started; never a \
             batch's last {} chunks), up to {} parts a batch of {} slots or more each",
            self.raised,
            self.helpers,
            self.fast(),
            self.lanes,
            CHUNK
        )
    }
}

/// Whether heap syncs' parts come from the queue (`MANGROVE_SYNC_PARTS`).
pub(crate) fn queued() -> bool {
    scheme().is_some()
}

/// The fewest slots of a part with `MANGROVE_SYNC_PARTS`, while the batch
/// has them: a part's own cost (its tables, its stripes' locks, its shard
/// of the census, the descriptor copy call) is that of ~10-20 slots.
pub(crate) const CHUNK: usize = 96;

/// The parts a batch of `len` slots is cut into with `MANGROVE_SYNC_PARTS`:
/// none (0: made whole on the syncing thread) below `2 * least` slots, as
/// without the switch; else a power of two, [`CHUNK`] slots or more each,
/// from `least` (`MANGROVE_SYNC_PARALLEL`'s threads) to `lanes`.
pub(crate) fn parts_for(len: usize, least: u32, lanes: u32) -> u32 {
    if least < 2 || len < 2 * least as usize {
        return 0;
    }
    let by_size = (len / CHUNK).max(1);
    let by_size = 1u32 << (usize::BITS - 1 - by_size.leading_zeros()).min(30);
    by_size.clamp(least, lanes.max(least))
}

/// Who takes a chunk.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Class {
    /// `mangrove-sync-par`.
    Raised = 0,
    /// `mangrove-sync-help`.
    Helper = 1,
    /// The thread whose sync it is.
    Syncing = 2,
    /// A thread waiting for that sync ([`help_until`]).
    Guest = 3,
}

const CLASSES: usize = 4;

thread_local! {
    /// What this thread takes chunks as: a pool thread its kind, any other
    /// the syncing thread's (a guest while it helps).
    static CLASS: std::cell::Cell<Class> = const { std::cell::Cell::new(Class::Syncing) };
}

/// A batch's chunks (or a comparison's blocks), `0..n`, each taken once.
/// A helper takes one only while more than `reserve` are left.
pub(crate) struct Queue {
    next: std::sync::atomic::AtomicUsize,
    n: usize,
    reserve: usize,
}

impl Queue {
    pub(crate) fn new(n: usize, reserve: usize) -> Self {
        Self {
            next: std::sync::atomic::AtomicUsize::new(0),
            n,
            reserve,
        }
    }

    /// The next chunk for a thread of `class`, if it gets one.
    pub(crate) fn take(&self, class: Class) -> Option<usize> {
        if class != Class::Helper {
            // Past `n` the counter only grows by the threads that look.
            let i = self.next.fetch_add(1, Ordering::AcqRel);
            return (i < self.n).then_some(i);
        }
        let mut i = self.next.load(Ordering::Acquire);
        loop {
            if i >= self.n || self.n - i <= self.reserve {
                return None;
            }
            match self
                .next
                .compare_exchange_weak(i, i + 1, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return Some(i),
                Err(now) => i = now,
            }
        }
    }
}

/// The scheme's threads.
pub(crate) struct Crew {
    pool: crate::fork::Pool,
    /// The chunks a helper leaves at a batch's end ([`Scheme::fast`]).
    reserve: usize,
}

impl Crew {
    /// `raised` threads `<name>-par k` ([`Class::Raised`]) and `helpers`
    /// threads `<name>-help k` ([`Class::Helper`]); helpers leave a
    /// batch's last `reserve` chunks.
    pub(crate) fn new(name: &str, raised: usize, helpers: usize, reserve: usize) -> Option<Self> {
        let name = name.to_owned();
        let pool = crate::fork::Pool::new_each(
            move |k| {
                if k < raised {
                    format!("{name}-par {k}")
                } else {
                    format!("{name}-help {}", k - raised)
                }
            },
            raised + helpers,
            move |k| {
                if k < raised {
                    CLASS.with(|c| c.set(Class::Raised));
                    crate::cores::started(crate::cores::Role::SyncPart);
                } else {
                    CLASS.with(|c| c.set(Class::Helper));
                    crate::cores::started(crate::cores::Role::SyncHelp);
                }
            },
        )
        .ok()?;
        Some(Self { pool, reserve })
    }

    /// Runs `f(i)` for each `i` below `n`, the crew's threads, this one and
    /// guests taking them from a [`Queue`]; returns once all ran. What each
    /// class took, and how long this thread waited for the others once the
    /// queue was empty, in ns.
    pub(crate) fn run(&self, n: usize, f: impl Fn(usize, Class) + Sync) -> ([u64; CLASSES], u64) {
        let queue = Queue::new(n, self.reserve);
        let taken = [const { AtomicU64::new(0) }; CLASSES];
        let started = std::time::Instant::now();
        // When this thread's first look found the queue empty, ns + 1.
        let emptied = AtomicU64::new(0);
        // Each thread on it takes chunks until none is left for it.
        self.pool.each_thread(|| {
            let class = CLASS.with(std::cell::Cell::get);
            while let Some(i) = queue.take(class) {
                f(i, class);
                taken[class as usize].fetch_add(1, Ordering::Relaxed);
            }
            if class == Class::Syncing {
                let _ = emptied.compare_exchange(
                    0,
                    started.elapsed().as_nanos() as u64 + 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                );
            }
        });
        // A pool that was busy (a nested or second caller) ran it all here.
        let all = started.elapsed().as_nanos() as u64;
        let waited = match emptied.load(Ordering::Relaxed) {
            0 => 0,
            at => all.saturating_sub(at - 1),
        };
        (taken.each_ref().map(|t| t.load(Ordering::Relaxed)), waited)
    }
}

/// The scheme's crew, made at the first batch.
fn crew() -> Option<&'static Crew> {
    static CREW: OnceLock<Option<Crew>> = OnceLock::new();
    CREW.get_or_init(|| {
        let s = scheme()?;
        let crew = Crew::new(
            "mangrove-sync",
            s.raised as usize,
            s.helpers as usize,
            s.fast(),
        );
        MADE.store(crew.is_some(), Ordering::Release);
        crew
    })
    .as_ref()
}

/// Whether [`crew`] made its threads: a guest looks only then.
static MADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A thread with nothing to do until `done` gives something (the gate of
/// the sync in progress, the next kick) makes chunks of the batches posted
/// meanwhile, as a guest of the crew; polls `done` in between, without a
/// system call. `None` after `limit` without it (the caller then waits as
/// it would have), or at once without `MANGROVE_SYNC_PARTS`.
pub(crate) fn help_until<T>(
    limit: std::time::Duration,
    done: impl FnMut() -> Option<T>,
) -> Option<T> {
    if !MADE.load(Ordering::Acquire) {
        return None;
    }
    help_crew_until(crew()?, limit, done)
}

/// [`help_until`] as a guest of `crew`.
pub(crate) fn help_crew_until<T>(
    crew: &Crew,
    limit: std::time::Duration,
    mut done: impl FnMut() -> Option<T>,
) -> Option<T> {
    let started = std::time::Instant::now();
    let mut seen = u64::MAX;
    loop {
        if let Some(t) = done() {
            return Some(t);
        }
        let was = CLASS.with(|c| c.replace(Class::Guest));
        let helped = crew.pool.help(&mut seen);
        CLASS.with(|c| c.set(was));
        if !helped {
            for _ in 0..32 {
                std::hint::spin_loop();
            }
            if started.elapsed() > limit {
                return None;
            }
        }
    }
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
fn pool_of(parts: u32) -> Option<&'static Pool> {
    static POOLS: std::sync::Mutex<Vec<(u32, Option<&'static Pool>)>> =
        std::sync::Mutex::new(Vec::new());
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, pool)) = pools.iter().find(|(n, _)| *n == parts) {
        return pool;
    }
    // As the submit worker they help: raised with it (MANGROVE_CORES,
    // MANGROVE_HOST_QOS).
    let started = || crate::cores::started(crate::cores::Role::SyncPart);
    let pool = if crate::fork::on() {
        crate::fork::Pool::new("mangrove-sync-par", parts as usize - 1, started)
            .ok()
            .map(Pool::Own)
    } else {
        rayon::ThreadPoolBuilder::new()
            .num_threads(parts as usize - 1)
            .thread_name(|i| format!("mangrove-sync-par {i}"))
            .start_handler(move |_| started())
            .build()
            .ok()
            .map(Pool::Rayon)
    }
    .map(|pool| &*Box::leak(Box::new(pool)));
    pools.push((parts, pool));
    pool
}

/// The helpers: rayon's, or ours that sleep when idle (`crate::fork`,
/// `MANGROVE_POOL_WAITS=1`).
enum Pool {
    Rayon(rayon::ThreadPool),
    Own(crate::fork::Pool),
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
    if let Some(scheme) = scheme() {
        match crew() {
            Some(crew) => make_queued(gathered, crew, threads(), scheme.lanes, make),
            None => {
                make(gathered);
                gathered.clear();
            }
        }
        return;
    }
    make_in_parts(gathered, threads(), make);
}

/// [`make`] with `MANGROVE_SYNC_PARTS`: the batch cut into
/// [`parts_for`]`(len, least, lanes)` parts by the slots' stripes, taken
/// from a queue by `crew`'s threads, this one and guests.
pub(crate) fn make_queued(
    gathered: &mut Gathered,
    crew: &Crew,
    least: u32,
    lanes: u32,
    make: impl Fn(&mut Gathered) + Sync,
) {
    let parts = parts_for(gathered.len(), least, lanes);
    if parts < 2 {
        make(gathered);
        gathered.clear();
        return;
    }
    let started = std::time::Instant::now();
    let mut split: Vec<Gathered> = (0..parts)
        .map(|_| Vec::with_capacity(gathered.len() / parts as usize + 1))
        .collect();
    for &slot in gathered.iter() {
        split[(stripe(slot.0) % parts) as usize].push(slot);
    }
    gathered.clear();
    // Each lane's part taken once, by whichever thread takes its chunk.
    let split: Vec<std::sync::Mutex<Gathered>> =
        split.into_iter().map(std::sync::Mutex::new).collect();
    let stats = &QUEUED[usize::from(crate::prep_overlap::is_ahead())];
    let busy = AtomicU64::new(0);
    let _parts = crate::hang::within(&HANG_PARTS);
    let (taken, waited) = crew.run(parts as usize, |lane, class| {
        let mut part = split[lane].lock().unwrap_or_else(|e| e.into_inner());
        let slots = part.len() as u64;
        let began = std::time::Instant::now();
        let _part = crate::hang::within(&HANG_PART);
        with_lane(lane as u32, parts, || make(&mut part));
        let took = began.elapsed().as_nanos() as u64;
        busy.fetch_add(took, Ordering::Relaxed);
        stats.busy_ns[class as usize].fetch_add(took, Ordering::Relaxed);
        stats.slots[class as usize].fetch_add(slots, Ordering::Relaxed);
    });
    let wall = started.elapsed().as_nanos() as u64;
    stats.batches.fetch_add(1, Ordering::Relaxed);
    stats.batch_ns.fetch_add(wall, Ordering::Relaxed);
    stats.waited_ns.fetch_add(waited, Ordering::Relaxed);
    for (sum, n) in stats.chunks.iter().zip(taken) {
        sum.fetch_add(n, Ordering::Relaxed);
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(wall, Ordering::Relaxed);
    STATS[2].fetch_add(busy.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// What the queue did since the last report, for the worker's own syncs
/// (0) and the syncs ahead (1).
struct Queued {
    /// Syncs, and their wall ns ([`sync_wall`]).
    syncs: AtomicU64,
    sync_ns: AtomicU64,
    /// Batches made from the queue, their wall ns, and of it the syncing
    /// thread waiting for the others' last chunks.
    batches: AtomicU64,
    batch_ns: AtomicU64,
    waited_ns: AtomicU64,
    /// By [`Class`]: chunks taken, their slots, their ns.
    chunks: [AtomicU64; CLASSES],
    slots: [AtomicU64; CLASSES],
    busy_ns: [AtomicU64; CLASSES],
}

impl Queued {
    const fn new() -> Self {
        Self {
            syncs: AtomicU64::new(0),
            sync_ns: AtomicU64::new(0),
            batches: AtomicU64::new(0),
            batch_ns: AtomicU64::new(0),
            waited_ns: AtomicU64::new(0),
            chunks: [const { AtomicU64::new(0) }; CLASSES],
            slots: [const { AtomicU64::new(0) }; CLASSES],
            busy_ns: [const { AtomicU64::new(0) }; CLASSES],
        }
    }
}

static QUEUED: [Queued; 2] = [Queued::new(), Queued::new()];

/// Times a heap sync for the queue's report line (`descriptor::sync_heaps_held`);
/// nothing without `MANGROVE_SYNC_PARTS`.
pub(crate) struct SyncWall(Option<(std::time::Instant, usize)>);

pub(crate) fn sync_wall() -> SyncWall {
    SyncWall(queued().then(|| {
        (
            std::time::Instant::now(),
            usize::from(crate::prep_overlap::is_ahead()),
        )
    }))
}

impl Drop for SyncWall {
    fn drop(&mut self) {
        if let Some((started, which)) = self.0.take() {
            QUEUED[which].syncs.fetch_add(1, Ordering::Relaxed);
            QUEUED[which]
                .sync_ns
                .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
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
    let _parts = crate::hang::within(&HANG_PARTS);
    let timed = |lane: u32, part: &mut Gathered| {
        let began = std::time::Instant::now();
        let _part = crate::hang::within(&HANG_PART);
        with_lane(lane, parts, || make(part));
        busy.fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    };
    match pool {
        Pool::Rayon(pool) => {
            let (first, rest) = split.split_at_mut(1);
            pool.in_place_scope(|scope| {
                for (i, part) in rest.iter_mut().enumerate() {
                    let timed = &timed;
                    scope.spawn(move |_| timed(i as u32 + 1, part));
                }
                timed(0, &mut first[0]);
            });
        }
        Pool::Own(pool) => {
            // Each lane's part taken once, by whichever thread runs it.
            let split: Vec<std::sync::Mutex<Gathered>> =
                split.into_iter().map(std::sync::Mutex::new).collect();
            pool.for_each(parts as usize, |lane| {
                let mut part = split[lane].lock().unwrap_or_else(|e| e.into_inner());
                timed(lane as u32, &mut part);
            });
        }
    }
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(busy.load(Ordering::Relaxed), Ordering::Relaxed);
}

/// What a hang dump names a heap sync's parts by.
static HANG_PART: crate::hang::Label =
    crate::hang::Label("a part of a heap sync's slots (MANGROVE_SYNC_PARALLEL)");
static HANG_PARTS: crate::hang::Label =
    crate::hang::Label("a heap sync's parts, made beside it (MANGROVE_SYNC_PARALLEL)");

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
    if let Some(scheme) = scheme() {
        let lines: Vec<String> = QUEUED.iter().map(|q| queued_text(q, frames)).collect();
        tracing::info!(
            "heap syncs' parts from a queue per frame (MANGROVE_SYNC_PARTS: {}): the worker's own syncs {}; the syncs \
             ahead (mangrove-prep-next's) {}",
            scheme.text(),
            lines[0],
            lines[1],
        );
    }
}

/// One kind of syncs in the queue's report line, counters taken.
fn queued_text(q: &Queued, frames: f64) -> String {
    let take = |a: &AtomicU64| a.swap(0, Ordering::Relaxed);
    let per = |n: u64| n as f64 / frames;
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let names = [
        "raised parts",
        "helpers",
        "the syncing thread",
        "threads waiting for the sync",
    ];
    let (chunks, slots, busy) = (
        q.chunks.each_ref().map(take),
        q.slots.each_ref().map(take),
        q.busy_ns.each_ref().map(take),
    );
    let by: Vec<String> = (0..CLASSES)
        .map(|c| {
            format!(
                "{} {:.1} ({:.0} slots, {:.2} us a slot)",
                names[c],
                per(chunks[c]),
                per(slots[c]),
                if slots[c] > 0 {
                    busy[c] as f64 / 1e3 / slots[c] as f64
                } else {
                    0.0
                }
            )
        })
        .collect();
    format!(
        "{:.1} in {:.1} ms, their slots in {:.1} batches in {:.1} ms ({:.1} ms of it the syncing thread waiting \
         for the others' last chunks), chunks taken by {}",
        per(take(&q.syncs)),
        ms(take(&q.sync_ns)),
        per(take(&q.batches)),
        ms(take(&q.batch_ns)),
        ms(take(&q.waited_ns)),
        by.join(", "),
    )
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

    #[test]
    fn the_parts_switch_reads_its_forms() {
        for off in [None, Some(""), Some("0"), Some(" off ")] {
            assert_eq!(parse_parts(off), None);
        }
        assert_eq!(parse_parts(Some("auto")), Some((None, None)));
        assert_eq!(parse_parts(Some(" on ")), Some((None, None)));
        assert_eq!(parse_parts(Some("3")), Some((Some(3), None)));
        assert_eq!(parse_parts(Some("7/16")), Some((Some(7), Some(16))));
        assert_eq!(parse_parts(Some("auto / 8")), Some((None, Some(8))));
        assert_eq!(
            parse_parts(Some("auto/1")),
            Some((None, None)),
            "lanes below two: the machine's"
        );
        assert_eq!(parse_parts(Some("many")), Some((None, None)));
        assert_eq!(parse_parts(Some("0/16")), None);
    }

    fn layout(levels: &[(&str, u32)]) -> crate::darwin::Layout {
        crate::darwin::Layout {
            levels: levels
                .iter()
                .map(|&(name, cores)| crate::darwin::Level {
                    name: name.into(),
                    cores,
                })
                .collect(),
        }
    }

    #[test]
    fn the_scheme_is_counted_from_the_macs_cores() {
        let m5max = layout(&[("Super", 6), ("Performance", 12)]);
        // The machine's: the three part threads MANGROVE_SYNC_PARALLEL=4
        // has, raised beside the worker and the overlap helper; parts as
        // without the switch. With eight threads four: as many fit.
        let s = Scheme::of(None, None, 4, Some(&m5max), true, true);
        assert_eq!(
            s,
            Scheme {
                pool: 3,
                raised: 3,
                helpers: 0,
                lanes: 4
            }
        );
        assert_eq!(
            Scheme::of(None, None, 8, Some(&m5max), true, true),
            Scheme {
                pool: 4,
                raised: 4,
                helpers: 0,
                lanes: 8
            }
        );
        // Seven asked for: four raised, three helping, sixteen lanes.
        let s = Scheme::of(Some(7), None, 4, Some(&m5max), true, true);
        assert_eq!(
            s,
            Scheme {
                pool: 7,
                raised: 4,
                helpers: 3,
                lanes: 16
            }
        );
        assert_eq!(s.fast(), 5);
        // What cores::Plan::of_split raises of that pool.
        let plan = crate::cores::Plan::of_split(&m5max, s.pool, true);
        assert!(
            plan.raised
                .contains(&(crate::cores::Role::SyncPart, s.raised))
        );
        assert_eq!(plan.helping, [(crate::cores::Role::SyncHelp, s.helpers)]);
        // Asked for: three threads, all raised, eight lanes; eleven, four
        // raised still; lanes asked for are a power of two, `threads` or more.
        assert_eq!(
            Scheme::of(Some(3), Some(8), 4, Some(&m5max), true, true),
            Scheme {
                pool: 3,
                raised: 3,
                helpers: 0,
                lanes: 8
            }
        );
        assert_eq!(
            Scheme::of(Some(11), Some(24), 4, Some(&m5max), true, true),
            Scheme {
                pool: 11,
                raised: 4,
                helpers: 7,
                lanes: 16
            }
        );
        assert_eq!(
            Scheme::of(Some(3), Some(2), 8, Some(&m5max), true, true).lanes,
            8
        );
        assert_eq!(
            Scheme::of(Some(99), Some(999), 4, Some(&m5max), true, true).pool,
            MAX_POOL
        );
        assert_eq!(
            Scheme::of(Some(99), Some(999), 4, Some(&m5max), true, true).lanes,
            MAX_LANES
        );
        // Without the overlap helper a fifth part would fit; the
        // machine's stays with the threads MANGROVE_SYNC_PARALLEL has.
        assert_eq!(
            Scheme::of(None, None, 4, Some(&m5max), true, false),
            Scheme {
                pool: 3,
                raised: 3,
                helpers: 0,
                lanes: 4
            }
        );
        assert_eq!(
            Scheme::of(Some(7), None, 4, Some(&m5max), true, false),
            Scheme {
                pool: 7,
                raised: 5,
                helpers: 2,
                lanes: 16
            }
        );
        // Nothing raised (MANGROVE_CORES not auto), or the cores unknown:
        // the threads MANGROVE_SYNC_PARALLEL has, alike.
        for layout in [Some(&m5max), None] {
            let raising = layout.is_none();
            assert_eq!(
                Scheme::of(None, None, 4, layout, raising, true),
                Scheme {
                    pool: 3,
                    raised: 3,
                    helpers: 0,
                    lanes: 4
                }
            );
        }
        // Four fast cores and efficiency cores only below: one raised, no
        // helper; two fast cores: beside the worker and the overlap helper
        // none fits, so the one thread helps; without the overlap it fits.
        let small = layout(&[("Performance", 4), ("Efficiency", 6)]);
        assert_eq!(
            Scheme::of(None, None, 2, Some(&small), true, true),
            Scheme {
                pool: 1,
                raised: 1,
                helpers: 0,
                lanes: 2
            }
        );
        let two = layout(&[("Performance", 2), ("Efficiency", 4)]);
        assert_eq!(
            Scheme::of(None, None, 2, Some(&two), true, true),
            Scheme {
                pool: 1,
                raised: 0,
                helpers: 1,
                lanes: 2
            }
        );
        assert_eq!(
            Scheme::of(None, None, 2, Some(&two), true, false),
            Scheme {
                pool: 1,
                raised: 1,
                helpers: 0,
                lanes: 2
            }
        );
    }

    #[test]
    fn a_batch_is_cut_by_its_size() {
        // Below twice the least parts: whole, as without the switch.
        assert_eq!(parts_for(7, 4, 16), 0);
        assert_eq!(parts_for(0, 4, 16), 0);
        assert_eq!(parts_for(100, 1, 16), 0);
        // The least parts while chunks would be small.
        assert_eq!(parts_for(8, 4, 16), 4);
        assert_eq!(parts_for(4 * CHUNK, 4, 16), 4);
        assert_eq!(parts_for(8 * CHUNK - 1, 4, 16), 4);
        // A power of two, CHUNK slots or more each, up to the lanes.
        assert_eq!(parts_for(8 * CHUNK, 4, 16), 8);
        assert_eq!(parts_for(16 * CHUNK, 4, 16), 16);
        assert_eq!(parts_for(1 << 20, 4, 16), 16);
        assert_eq!(parts_for(1 << 20, 8, 4), 8, "never fewer than the least");
        for len in 0..5_000 {
            let p = parts_for(len, 4, 32);
            assert!(
                p == 0 || (p.is_power_of_two() && (4..=32).contains(&p)),
                "{len}: {p}"
            );
            assert!(p <= 4 || len / p as usize >= CHUNK, "{len}: {p}");
        }
    }

    #[test]
    fn a_queue_hands_each_chunk_out_once_and_keeps_the_last_from_helpers() {
        // Ten chunks, the last four not for helpers.
        let q = Queue::new(10, 4);
        let mut got = Vec::new();
        for _ in 0..6 {
            got.push(q.take(Class::Helper).unwrap());
        }
        assert_eq!(got, [0, 1, 2, 3, 4, 5]);
        assert_eq!(q.take(Class::Helper), None, "four left: not a helper's");
        assert_eq!(q.take(Class::Raised), Some(6));
        assert_eq!(q.take(Class::Helper), None);
        assert_eq!(q.take(Class::Syncing), Some(7));
        assert_eq!(q.take(Class::Guest), Some(8));
        assert_eq!(q.take(Class::Raised), Some(9));
        for class in [Class::Raised, Class::Helper, Class::Syncing, Class::Guest] {
            assert_eq!(q.take(class), None);
        }
        // Fewer chunks than the reserve: helpers take nothing.
        let q = Queue::new(3, 4);
        assert_eq!(q.take(Class::Helper), None);
        assert_eq!(q.take(Class::Syncing), Some(0));
        // None at all.
        let q = Queue::new(0, 0);
        assert_eq!(q.take(Class::Helper), None);
        assert_eq!(q.take(Class::Raised), None);
        // Taken from many threads at once: each chunk once, and no helper
        // one of the last `reserve`.
        for (n, reserve, helpers, others) in [
            (1000usize, 4usize, 4, 4),
            (64, 64, 3, 2),
            (5, 2, 6, 1),
            (300, 0, 5, 0),
        ] {
            let q = Queue::new(n, reserve);
            let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            let by_helper: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
            std::thread::scope(|scope| {
                for t in 0..helpers + others {
                    let (q, hits, by_helper) = (&q, &hits, &by_helper);
                    scope.spawn(move || {
                        let class = if t < helpers {
                            Class::Helper
                        } else {
                            Class::Raised
                        };
                        while let Some(i) = q.take(class) {
                            hits[i].fetch_add(1, Ordering::Relaxed);
                            if class == Class::Helper {
                                by_helper[i].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    });
                }
            });
            let last = n.saturating_sub(reserve);
            for i in 0..n {
                let h = hits[i].load(Ordering::Relaxed);
                // What helpers leave, the others take (if there are any).
                assert!(
                    h == 1 || (h == 0 && others == 0 && i >= last),
                    "{n}/{reserve}: chunk {i} taken {h} times"
                );
                assert!(
                    i < last || by_helper[i].load(Ordering::Relaxed) == 0,
                    "{n}/{reserve}: chunk {i} by a helper"
                );
            }
        }
    }

    /// Ends a test's guest thread when the test ends, however it does.
    struct Stop<'a>(&'a std::sync::atomic::AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }

    /// A crew runs every index once, whoever takes it: helpers none of the
    /// last, nothing at all with fewer chunks than they leave; with more
    /// threads than chunks; with a guest looking for chunks all the while.
    #[test]
    fn a_crew_runs_each_chunk_once_whoever_takes_it() {
        for (raised, helpers, reserve) in [
            (3usize, 4usize, 4usize),
            (1, 2, 64),
            (0, 3, 1),
            (7, 0, 8),
            (2, 0, 0),
        ] {
            let crew = Crew::new("crew test", raised, helpers, reserve).unwrap();
            let stop = std::sync::atomic::AtomicBool::new(false);
            let by = [const { AtomicU64::new(0) }; CLASSES];
            std::thread::scope(|scope| {
                let _stop = Stop(&stop);
                scope.spawn(|| {
                    while !stop.load(Ordering::Acquire) {
                        let _ =
                            help_crew_until(&crew, std::time::Duration::from_micros(200), || {
                                stop.load(Ordering::Acquire).then_some(())
                            });
                    }
                });
                for round in 0..150 {
                    let n = match round % 5 {
                        0 => 1,
                        1 => 2,
                        2 => 16,
                        3 => 33,
                        _ => 1 + round,
                    };
                    let hits: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
                    let (taken, _waited) = crew.run(n, |i, class| {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                        assert!(
                            class != Class::Helper || n - i > reserve,
                            "a helper took chunk {i} of {n}"
                        );
                        for _ in 0..500 {
                            std::hint::spin_loop();
                        }
                    });
                    assert!(
                        hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                        "round {round}"
                    );
                    assert_eq!(
                        taken.iter().sum::<u64>(),
                        n as u64,
                        "round {round}: {taken:?}"
                    );
                    if helpers == 0 || n <= reserve {
                        assert_eq!(taken[Class::Helper as usize], 0);
                    }
                    if raised == 0 {
                        assert_eq!(taken[Class::Raised as usize], 0);
                    }
                    for (sum, t) in by.iter().zip(taken) {
                        sum.fetch_add(t, Ordering::Relaxed);
                    }
                }
            });
            let by = by.each_ref().map(|b| b.load(Ordering::Relaxed));
            assert!(by[Class::Syncing as usize] > 0, "{by:?}");
            eprintln!(
                "crew {raised} raised + {helpers} helpers, last {reserve} kept from helpers: chunks by class {by:?}"
            );
        }
    }

    /// [`sync`], the slots gathered made from `crew`'s queue.
    fn sync_queued(
        host: &HostHeap,
        mem: &[u8],
        pages: &[u32],
        page_slots: u32,
        crew: &Crew,
        least: u32,
        lanes: u32,
    ) {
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
        make_queued(&mut gathered, crew, least, lanes, |part| {
            host.make_gathered(part, start, 32)
        });
        assert!(gathered.is_empty());
    }

    /// `MANGROVE_SYNC_PARTS`: made from the queue, every slot holds the view
    /// of the last record written to it, as made whole on one thread: with
    /// raised parts and helpers and sixteen lanes; with helpers that take
    /// nothing (fewer chunks than they leave); with more threads than
    /// chunks and thirty-two lanes; and a guest making chunks meanwhile.
    /// Over rounds that change many slots, a few on some pages only (parts
    /// of uneven size, empty ones), and fewer than a batch is cut for.
    #[test]
    fn queued_parts_make_each_slot_from_its_last_record() {
        const SLOTS: u32 = 1 << 15;
        const PAGE_SLOTS: u32 = 2_048;
        const RING: usize = 4 << 20;
        let ring = crate::watch::tests::pool(RING / crate::watch::PAGE);
        crate::shadow::register(ring, ring as u64, RING as u64);
        let heap = || HostHeap::new(false, SLOTS);
        // (raised, helpers, chunks kept from helpers, least parts, lanes).
        let schemes = [
            (3usize, 4usize, 4usize, 4u32, 16u32),
            (1, 2, 64, 2, 8),
            (7, 0, 8, 4, 32),
        ];
        let whole = heap();
        let queued: Vec<Option<HostHeap>> = schemes.iter().map(|_| heap()).collect();
        let (Some(whole), true) = (whole, queued.iter().all(Option::is_some)) else {
            crate::shadow::unregister(ring, ring as u64);
            return; // no host GPU here
        };
        let queued: Vec<HostHeap> = queued.into_iter().flatten().collect();
        let crews: Vec<Crew> = schemes
            .iter()
            .enumerate()
            .map(|(k, s)| Crew::new(&format!("queue test {k}"), s.0, s.1, s.2).unwrap())
            .collect();
        let recs = records(ring as u64, 300);
        let mut mem = vec![0u8; SLOTS as usize * 32];
        let mut rand = Rand(0x2545_f491);
        let pages: Vec<u32> = (0..SLOTS / PAGE_SLOTS).collect();
        let stop = std::sync::atomic::AtomicBool::new(false);
        let _ = QUEUED
            .each_ref()
            .map(|q| q.chunks.each_ref().map(|c| c.swap(0, Ordering::Relaxed)));
        std::thread::scope(|scope| {
            let _stop = Stop(&stop);
            // A thread waiting for a sync in progress, as the worker at the gate.
            scope.spawn(|| {
                while !stop.load(Ordering::Acquire) {
                    for crew in &crews {
                        let _ =
                            help_crew_until(crew, std::time::Duration::from_micros(100), || {
                                stop.load(Ordering::Acquire).then_some(())
                            });
                    }
                }
            });
            for round in 0..12 {
                // Changes all over; on three pages; on one page's first
                // block of slots (one stripe: one part has them all); five.
                let (changes, over): (usize, Box<dyn Fn(usize) -> usize>) = match round % 4 {
                    0 => (12_000, Box::new(|r| r % SLOTS as usize)),
                    1 => (
                        700,
                        Box::new(|r| {
                            (r % 3) * 5 * PAGE_SLOTS as usize + (r / 3) % PAGE_SLOTS as usize
                        }),
                    ),
                    2 => (60, Box::new(|r| 7 * PAGE_SLOTS as usize + r % 64)),
                    _ => (5, Box::new(|r| r % SLOTS as usize)),
                };
                for _ in 0..changes {
                    let i = over(rand.next());
                    let rec = if rand.next().is_multiple_of(5) {
                        [0; 3]
                    } else {
                        recs[rand.next() % recs.len()]
                    };
                    put(&mut mem, i, rec);
                }
                sync(&whole, &mem, &pages, PAGE_SLOTS, 1);
                for ((host, crew), s) in queued.iter().zip(&crews).zip(&schemes) {
                    sync_queued(host, &mem, &pages, PAGE_SLOTS, crew, s.3, s.4);
                    for i in 0..SLOTS {
                        assert_eq!(
                            host.made_key(i),
                            whole.made_key(i),
                            "round {round}, scheme {s:?}: slot {i} made from the queue as made whole"
                        );
                        assert_eq!(
                            host.kept(i),
                            whole.kept(i),
                            "round {round}, scheme {s:?}: slot {i} holds as made whole"
                        );
                    }
                }
            }
        });
        let chunks = QUEUED[0]
            .chunks
            .each_ref()
            .map(|c| c.load(Ordering::Relaxed));
        eprintln!("chunks by raised parts, helpers, the syncing thread, guests: {chunks:?}");
        assert!(
            chunks.iter().sum::<u64>() > 0,
            "batches were made from the queue"
        );
        drop((whole, queued));
        crate::shadow::unregister(ring, ring as u64);
    }

    /// A heap sync's making as `bench_sync_parallel` has it (700 pages of a
    /// heap of two million slots, 57 slots a page changed a sync), in four
    /// even parts as `MANGROVE_SYNC_PARALLEL=4` makes it and from the queue
    /// of `MANGROVE_SYNC_PARTS` with several crews. Prints the ms a sync.
    /// `... --exact sync_parallel::tests::bench_sync_queued --ignored
    /// --nocapture` with the best set's switches and `MANGROVE_CORES=auto`
    /// (the parts raised, this thread as the submit worker).
    #[test]
    #[ignore = "times a heap sync's making from the queue of parts"]
    fn bench_sync_queued() {
        const SLOTS: u32 = 1 << 21;
        const PAGE_SLOTS: u32 = 2_048;
        const PAGES: u32 = 700;
        const CHANGED: usize = 57;
        const RING: usize = 4 << 20;
        crate::cores::started(crate::cores::Role::Submit);
        let ring = crate::watch::tests::pool(RING / crate::watch::PAGE);
        crate::shadow::register(ring, ring as u64, RING as u64);
        let host = HostHeap::new(false, SLOTS);
        let Some(host) = host else {
            crate::shadow::unregister(ring, ring as u64);
            return;
        };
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
                        recs[rand.next() % recs.len()]
                    };
                    put(mem, i, rec);
                }
            }
        };
        // A sync in batches of `batch` slots, as `descriptor::sync_heaps_held` gathers them.
        let sync_batches = |mem: &[u8], batch: usize, make: &dyn Fn(&mut Gathered)| {
            let start = mem.as_ptr() as u64;
            let mut gathered = Vec::new();
            for &p in &pages {
                let (first, last) = (p * PAGE_SLOTS, (p + 1) * PAGE_SLOTS);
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
                if gathered.len() >= batch {
                    make(&mut gathered);
                }
            }
            make(&mut gathered);
        };
        TEST_BLOCKS.store(2, Ordering::Relaxed);
        let start = mem.as_ptr() as u64;
        sync_batches(&mem, 2048, &|g| host.make_gathered(g, start, 32));
        // (raised, helpers, lanes); `None`: four even parts.
        let crews: Vec<(usize, usize, u32, Crew)> = [
            (3usize, 0usize, 8u32),
            (3, 4, 16),
            (3, 8, 16),
            (7, 0, 16),
            (3, 4, 32),
        ]
        .into_iter()
        .map(|(r, h, lanes)| {
            (
                r,
                h,
                lanes,
                Crew::new(&format!("bench {r}+{h}"), r, h, 1 + r).unwrap(),
            )
        })
        .collect();
        for round in 0..3 {
            for which in 0..=crews.len() {
                let passes = 12;
                let mut took = std::time::Duration::ZERO;
                let _ = QUEUED[0]
                    .chunks
                    .each_ref()
                    .map(|c| c.swap(0, Ordering::Relaxed));
                let _ = QUEUED[0].waited_ns.swap(0, Ordering::Relaxed);
                let slots = QUEUED[0]
                    .slots
                    .each_ref()
                    .map(|c| c.swap(0, Ordering::Relaxed));
                let busy = QUEUED[0]
                    .busy_ns
                    .each_ref()
                    .map(|c| c.swap(0, Ordering::Relaxed));
                let _ = (slots, busy);
                for _ in 0..passes {
                    change(&mut mem);
                    let started = std::time::Instant::now();
                    match which.checked_sub(1) {
                        None => sync_batches(&mem, 2048, &|g| {
                            make_in_parts(g, 4, |part| host.make_gathered(part, start, 32))
                        }),
                        Some(k) => {
                            let (_, _, lanes, crew) = &crews[k];
                            sync_batches(&mem, 2048, &|g| {
                                make_queued(g, crew, 4, *lanes, |part| {
                                    host.make_gathered(part, start, 32)
                                })
                            })
                        }
                    }
                    took += started.elapsed();
                }
                let ms = took.as_secs_f64() * 1e3 / f64::from(passes);
                match which.checked_sub(1) {
                    None => eprintln!(
                        "round {round}: four even parts (MANGROVE_SYNC_PARALLEL=4): {ms:.2} ms a sync"
                    ),
                    Some(k) => {
                        let (r, h, lanes, _) = &crews[k];
                        let chunks = QUEUED[0]
                            .chunks
                            .each_ref()
                            .map(|c| c.swap(0, Ordering::Relaxed));
                        let slots = QUEUED[0]
                            .slots
                            .each_ref()
                            .map(|c| c.swap(0, Ordering::Relaxed));
                        let busy = QUEUED[0]
                            .busy_ns
                            .each_ref()
                            .map(|c| c.swap(0, Ordering::Relaxed));
                        let us: Vec<String> = (0..CLASSES)
                            .map(|c| {
                                format!(
                                    "{:.2}",
                                    if slots[c] > 0 {
                                        busy[c] as f64 / 1e3 / slots[c] as f64
                                    } else {
                                        0.0
                                    }
                                )
                            })
                            .collect();
                        eprintln!(
                            "round {round}: queue, {r} raised + {h} helpers, {lanes} lanes: {ms:.2} ms a sync; chunks a \
                             sync by raised/helpers/syncing/guests {:?}, us a slot {}; waiting for the others' last \
                             chunks {:.2} ms a sync",
                            chunks.map(|c| c / passes as u64),
                            us.join("/"),
                            QUEUED[0].waited_ns.swap(0, Ordering::Relaxed) as f64
                                / 1e6
                                / f64::from(passes),
                        );
                    }
                }
            }
        }
        TEST_BLOCKS.store(0, Ordering::Relaxed);
        drop(host);
        crate::shadow::unregister(ring, ring as u64);
    }
}
