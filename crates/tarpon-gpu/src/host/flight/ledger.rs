//! The effect ledger of a flight (`TARPON_FLIGHT_LEDGER=check|1`, off by
//! default): part 3 of the structural CPU design (flight model, steps 3.1
//! and 3.2).
//!
//! A preparation behind a flight in the air must not read or write what that
//! flight changes at its landing. Where it would, it does not land the
//! flight (a landing by the preparing thread, a GPU idle); it records the
//! *effect* here, on the newest flight in the air. The landing thread of
//! that flight runs the ledger ([`activate`]) after its copy-back and marks
//! and before its landing is signalled, and the new flight's queue waits on
//! the GPU for that signal. That is the order a landing first produces,
//! made by another thread, so the GPU waits only for the activation.
//!
//! Effect kinds ([`Kind`]):
//! - [`Effect::Read`]: a `Step::Fill` / `Step::Snapshot` copy of title memory
//!   into the list's upload scratch (P-A7, [`super::cpu_reads`]).
//! - [`Effect::Stage`]: the staging of a texture of a list (P-A8) or of a
//!   heap view (ENGINE7, `STAGING_BEHIND=1`), with its copies on the staging
//!   queue ([`super::staging_behind`]).
//!
//! The holds that are still named landings (the preparation still lands the
//! flight for them) are counted by [`note_hold`]: heap first reads, marks,
//! page tables, texture read-backs, unknown reach. Each is the next kind.
//! ENGINE7/8 carry over unchanged under their own switches
//! (`MARKS_LAND_WAIT`, `TEXTURE_BACK_KNOWN`, `SPLIT_LANDED_WAIT`,
//! `MARKS_LAND_TABLES`): where a flight can be launched behind with the GPU
//! wait for the landing of the flight ahead, no ledger is needed, as nothing
//! of it runs before that landing.
//!
//! Exactness. Every entry records the *epoch* it was queued at: the number of
//! flights that had landed or been under way when it was queued, counting the
//! flight it is queued on. At activation the number of landed flights must be
//! exactly that epoch: no later effect is applied, no earlier one missing
//! (the stale-read detector, [`stale`]). With `=check` each queued read is
//! also made a second way, after the first, and the bytes compared
//! (`differences`); a landing's copy of title memory is the same either way
//! unless the title wrote it meanwhile, which the line then shows.
//!
//! With `=1` the ledger carries fills, snapshots and staging as if
//! `TARPON_CPU_READS_BEHIND=1` and `TARPON_STAGING_BEHIND=1` were set
//! (they are not read when this is on); with them on but this off the same
//! ledger runs, counting nothing.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{cpu_reads, staging_behind};

/// The modes of `TARPON_FLIGHT_LEDGER`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// As `On`, and every queued read is repeated and compared.
    Check,
    On,
}

/// The mode a value of `TARPON_FLIGHT_LEDGER` asks for.
pub(crate) fn parse(value: Option<&str>) -> Mode {
    match value.map(str::trim) {
        Some("check") => Mode::Check,
        Some("0") | Some("") | None => Mode::Off,
        Some(_) => Mode::On,
    }
}

/// Tests: 0 as the environment says, else `1 + Mode as u8`.
#[cfg(test)]
pub(crate) static TEST_MODE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The mode (needs Flight-1 with `TARPON_PREP_AHEAD=ranges` to matter).
pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    match TEST_MODE.load(Ordering::Acquire) {
        1 => return Mode::Off,
        2 => return Mode::Check,
        3 => return Mode::On,
        _ => {}
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("TARPON_FLIGHT_LEDGER").ok().as_deref());
        match mode {
            Mode::Off => {}
            Mode::Check => tracing::info!(
                "TARPON_FLIGHT_LEDGER=check: fills, snapshots and texture staging that meet what a flight in the \
                 air writes run at its landing (the effect ledger); each read is repeated and compared"
            ),
            Mode::On => tracing::info!(
                "TARPON_FLIGHT_LEDGER=1: fills, snapshots and texture staging that meet what a flight in the \
                 air writes run at its landing (the effect ledger); the new flight waits for it on the GPU"
            ),
        }
        mode
    })
}

/// Not off.
pub(crate) fn active() -> bool {
    mode() != Mode::Off
}

/// Whether the ledger repeats and compares its reads.
pub(crate) fn check() -> bool {
    mode() == Mode::Check
}

/// An effect, by kind (the frame line's rows).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    Fill,
    Snapshot,
    TextureStage,
    /// The arming of the pages a flight's shaders write undeclared.
    Arm,
    /// The declared writes of a flight (`Shadow::writing`: the bytes kept
    /// or the pages armed) into a host copy the flight ahead writes too.
    Writing,
    /// Refreshes of host copies over what the flight ahead writes.
    Refresh,
}

const KINDS: usize = 6;
const NAMES: [&str; KINDS] = [
    "fills",
    "snapshots",
    "texture staging",
    "armings",
    "declared writes",
    "refreshes",
];

/// A declared write of a host copy: (copy, address, bytes, marked).
pub(crate) type DeclaredWrite = (std::sync::Arc<crate::shadow::Shadow>, usize, usize, bool);

/// The arming a flight waiting for the landing of the flight ahead leaves
/// for that landing (`Effect::Arm`): the copies its shaders may write are
/// armed after the copy-back of the flight ahead and before its landing is
/// signalled, so no copy is armed by two flights, whatever both reach.
pub(crate) struct ArmWork {
    pub(crate) segments: Vec<std::sync::Arc<crate::host::HostList>>,
    pub(crate) heaps: Vec<std::sync::Arc<crate::bindless::Viewed>>,
    /// Where the copies armed go, for the new flight to disarm when it lands.
    pub(crate) sink: std::sync::Arc<std::sync::Mutex<Vec<std::sync::Arc<crate::shadow::Shadow>>>>,
    /// The new flight's fence value: the owner of what it arms
    /// (`crate::pipeland::owners`).
    pub(crate) flight: u64,
}

/// What a preparation left for a landing.
pub(crate) enum Effect {
    /// Title memory into the scratch of the list.
    Read(cpu_reads::Kind, cpu_reads::Queued),
    /// A texture staged and copied.
    Stage(staging_behind::Late),
    /// The arming of the new flight.
    Arm(ArmWork),
    /// Declared writes of the new flight into copies the flight ahead
    /// writes, with their owner (`crate::host::preparing_owner`).
    Writing(u64, Vec<DeclaredWrite>),
    /// Refreshes of host copies over memory the flight ahead writes
    /// (`TARPON_REFRESH_BEHIND=1`): the bytes are copied from title
    /// memory after its copy-back.
    Refresh(Vec<RefreshWork>),
}

/// A host copy and the title ranges to bring up to date in it.
pub(crate) type RefreshWork = (std::sync::Arc<crate::shadow::Shadow>, crate::ranges::Ranges);

impl Effect {
    fn kind(&self) -> Kind {
        match self {
            Effect::Read(cpu_reads::Kind::Snapshot, _) => Kind::Snapshot,
            Effect::Read(..) => Kind::Fill,
            Effect::Stage(_) => Kind::TextureStage,
            Effect::Arm(_) => Kind::Arm,
            Effect::Writing(..) => Kind::Writing,
            Effect::Refresh(_) => Kind::Refresh,
        }
    }

    /// The title memory it reads: `(address, bytes)`.
    pub(crate) fn source(&self) -> (usize, usize) {
        match self {
            Effect::Read(_, q) => (q.src, q.len),
            Effect::Stage(l) => l.range(),
            Effect::Arm(_) | Effect::Writing(..) | Effect::Refresh(_) => (0, 0),
        }
    }
}

/// An effect and the epoch it was queued at.
pub(crate) struct Entry {
    pub(crate) effect: Effect,
    /// Flights landed or landing when it was queued, plus the flights in the
    /// air ahead of the one it is queued on: the count of landed flights it
    /// must run at.
    pub(crate) epoch: u64,
}

/// What the preparations behind a flight left for its landing.
#[derive(Default)]
pub(crate) struct Ledger {
    entries: Vec<Entry>,
    /// The (staging, host texture) pairs queued: a texture viewed by many
    /// heap slots is staged once (a second staging of the same pair finds
    /// every page unchanged and does nothing).
    staged: std::collections::HashSet<(usize, usize)>,
}

impl Ledger {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether a texture staging is queued (it runs on the second lane at
    /// the landing).
    pub(crate) fn has_stages(&self) -> bool {
        !self.staged.is_empty()
    }

    /// Whether an effect other than a texture staging is queued (a read, an
    /// arming, declared writes, a refresh).
    pub(crate) fn has_others(&self) -> bool {
        self.entries
            .iter()
            .any(|e| !matches!(e.effect, Effect::Stage(_)))
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// Queues `effect`; false (nothing queued) for a staging of a pair
    /// already queued on this ledger.
    pub(crate) fn push(&mut self, effect: Effect, epoch: u64) -> bool {
        if let Effect::Stage(l) = &effect
            && !self.staged.insert((
                std::sync::Arc::as_ptr(&l.staging) as usize,
                std::sync::Arc::as_ptr(&l.copy) as usize,
            ))
        {
            return false;
        }
        self.entries.push(Entry { effect, epoch });
        true
    }

    /// Whether an effect reads title memory `[from, to)`.
    pub(crate) fn reads_overlap(&self, from: usize, to: usize) -> bool {
        self.entries.iter().any(|e| {
            let (at, len) = e.effect.source();
            at < to && from < at.saturating_add(len)
        })
    }

    /// The title memory its reads and stagings read (`[at, at + len)`), for
    /// the preparation's checks while its flight is landing (step 1a.4).
    pub(crate) fn sources(&self) -> Vec<(usize, usize)> {
        self.entries
            .iter()
            .map(|e| e.effect.source())
            .filter(|&(_, len)| len > 0)
            .collect()
    }

    /// Drops the staging (run early by the mark probe of a landing: it must
    /// not run again), keeps the reads (which run again after it).
    pub(crate) fn drop_stages(&mut self) {
        self.entries
            .retain(|e| matches!(e.effect, Effect::Read(..)));
    }

    #[cfg(test)]
    pub(crate) fn stages(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| matches!(e.effect, Effect::Stage(_)))
            .count()
    }

    /// Its effects by kind (`TARPON_PIPELAND=count`).
    pub(crate) fn kind_counts(&self) -> crate::pipeland::LedgerKinds {
        let mut k = crate::pipeland::LedgerKinds::default();
        for e in &self.entries {
            match e.effect.kind() {
                Kind::Snapshot | Kind::Fill => k.reads += 1,
                Kind::TextureStage => k.stages += 1,
                Kind::Arm => k.arms += 1,
                Kind::Writing => k.writings += 1,
                Kind::Refresh => k.refreshes += 1,
            }
        }
        k
    }

    #[cfg(test)]
    pub(crate) fn kinds(&self) -> Vec<Kind> {
        self.entries.iter().map(|e| e.effect.kind()).collect()
    }
}

/// Flights landed so far: the epoch the next landing runs its ledger at.
/// Bumped by [`landed`], under the lock that clears `landing`.
static LANDED: AtomicU64 = AtomicU64::new(0);

/// The epoch an effect queued now on the newest flight in the air is run at:
/// `ahead` flights in the air before it, `landing` whether one is landing.
pub(crate) fn epoch_for(ahead: usize, landing: bool) -> u64 {
    LANDED.load(Ordering::Acquire) + u64::from(landing) + ahead as u64
}

/// A flight finished landing (its ledger has run).
pub(super) fn landed() {
    LANDED.fetch_add(1, Ordering::AcqRel);
}

#[derive(Clone, Copy)]
enum C {
    /// Landings that ran a ledger, effects run, bytes of title memory they
    /// read.
    Landings,
    Effects,
    Bytes,
    /// Microseconds the activations took (all kinds).
    Us,
    /// Stale reads: an effect run at another epoch than it was queued for.
    Stale,
    /// `=check`: reads repeated, and those whose bytes differed.
    Rechecked,
    Differences,
    /// `TARPON_LEDGER_OVERLAP=1`: landings whose refreshes ran beside the
    /// staging, and microseconds the landing waited for them after its
    /// staging.
    OverlapRuns,
    OverlapWaitUs,
    /// Preparations that queued an effect (counted at queueing).
    Queued,
}
const COUNTS: usize = C::Queued as usize + 1;
static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Per [`Kind`]: effects run, microseconds.
static BY_KIND: [[AtomicU64; 2]; KINDS] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; KINDS];
/// Queued, per kind.
static QUEUED_KIND: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

fn add(c: C, n: u64) {
    COUNTERS[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// The kind of an effect about to be queued (counted by
/// [`note_queued_kind`] once the ledger took it).
pub(super) fn note_probe(effect: &Effect) -> Kind {
    effect.kind()
}

/// An effect of `kind` was queued.
pub(super) fn note_queued_kind(kind: Kind) {
    if active() {
        QUEUED_KIND[kind as usize].fetch_add(1, Ordering::Relaxed);
        add(C::Queued, 1);
    }
}

/// Repeated reads compared and those that differed, since the last report
/// (tests).
#[cfg(test)]
pub(crate) fn checks() -> (u64, u64) {
    (
        COUNTERS[C::Rechecked as usize].load(Ordering::Relaxed),
        COUNTERS[C::Differences as usize].load(Ordering::Relaxed),
    )
}

/// Effects run since the last report (tests).
#[cfg(test)]
pub(crate) fn effects_run() -> u64 {
    COUNTERS[C::Effects as usize].load(Ordering::Relaxed)
}

/// Stale reads so far since the last report (tests, and the line).
#[cfg(test)]
pub(crate) fn stale() -> u64 {
    COUNTERS[C::Stale as usize].load(Ordering::Relaxed)
}

/// Landings of flights that the preparing thread made, by the name of the
/// hold ([`super::Early`]): the named holds that remain.
static HOLDS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

/// Early reasons by name; the index is `Early as usize`.
const HOLD_NAMES: [&str; 16] = [
    "not quiet",
    "eviction",
    "view remake",
    "barrier lists",
    "heap fill",
    "title copies",
    "write marks of the new one",
    "no second mark",
    "what it writes",
    "CPU reads",
    "page tables it reads",
    "first reads it may make (heap owing)",
    "its run done",
    "bottom-of-pipe writes read in place, no GPU wait",
    "the settle of its writes at unknown addresses",
    "unnamed",
];

/// A preparation landed the flights in the air for `why`.
pub(super) fn note_hold(why: super::Early) {
    if active() {
        HOLDS[(why as usize).min(HOLDS.len() - 1)].fetch_add(1, Ordering::Relaxed);
    }
}

/// Texture read-back holds, by what kept the write unknown (kept off
/// `TARPON_TEXTURE_BACK_KNOWN`): the list was not closed yet, the switch
/// is off, a range sits over aliased memory.
static BACK_HOLDS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const BACK_NAMES: [&str; 4] = [
    "list not closed (read-backs still wanted)",
    "switch off",
    "title range aliased (a host copy over aliased pages)",
    "title range shown at two addresses (aliased overlap)",
];

/// Why a texture read-back kept a flight from launching behind (`which`:
/// 0 not closed, 1 switch off, 2 aliased copy, 3 aliased overlap).
pub(crate) fn note_back_hold(which: usize) {
    if active() {
        BACK_HOLDS[which.min(3)].fetch_add(1, Ordering::Relaxed);
    }
}

/// Runs the ledger of the flight landing now (fence value `landing`): the
/// copies of title memory into scratch, the staging of textures. Called by
/// the landing after its writes are in title memory and before it is
/// signalled. Entries are run in the order they were queued.
pub(super) fn activate(host: &super::Host, ledger: &Ledger) {
    if ledger.is_empty() {
        return;
    }
    let on = active();
    let started = std::time::Instant::now();
    let epoch = LANDED.load(Ordering::Acquire);
    let mut bytes = 0u64;
    // Reads first, in order; staging after them (as before the ledger: a
    // staging reads whole textures, a fill reads constants).
    let reads: Vec<(cpu_reads::Queued, u64)> = ledger
        .entries
        .iter()
        .filter_map(|e| match &e.effect {
            Effect::Read(_, q) => Some((*q, e.epoch)),
            Effect::Stage(_) | Effect::Arm(_) | Effect::Writing(..) | Effect::Refresh(_) => None,
        })
        .collect();
    let stages: Vec<&staging_behind::Late> = ledger
        .entries
        .iter()
        .filter_map(|e| match &e.effect {
            Effect::Stage(l) => Some(l),
            Effect::Read(..) | Effect::Arm(_) | Effect::Writing(..) | Effect::Refresh(_) => None,
        })
        .collect();
    if on {
        let stale = ledger.entries.iter().filter(|e| e.epoch != epoch).count();
        if stale > 0 {
            add(C::Stale, stale as u64);
            debug_assert!(
                false,
                "{stale} effects of a landing were queued for another epoch than {epoch}"
            );
        }
    }
    let time = |kind: Kind, f: &mut dyn FnMut()| {
        let t = std::time::Instant::now();
        f();
        if on {
            BY_KIND[kind as usize][1].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    };
    if !reads.is_empty() {
        let plain: Vec<cpu_reads::Queued> = reads.iter().map(|(q, _)| *q).collect();
        // Kinds, for the counts.
        let (mut fills, mut snaps) = (0u64, 0u64);
        for e in &ledger.entries {
            match e.effect.kind() {
                Kind::Fill => fills += 1,
                Kind::Snapshot => snaps += 1,
                Kind::TextureStage | Kind::Arm | Kind::Writing | Kind::Refresh => {}
            }
        }
        time(Kind::Fill, &mut || cpu_reads::run(&plain));
        bytes += plain.iter().map(|q| q.len as u64).sum::<u64>();
        if on {
            BY_KIND[Kind::Fill as usize][0].fetch_add(fills, Ordering::Relaxed);
            BY_KIND[Kind::Snapshot as usize][0].fetch_add(snaps, Ordering::Relaxed);
        }
        if check() {
            for q in &plain {
                // The second way: read the source again now, after the first
                // copy, and compare with what the scratch holds.
                // SAFETY: both ranges were valid for the copy just made.
                let (a, b) = unsafe {
                    (
                        std::slice::from_raw_parts(q.dst as *const u8, q.len),
                        std::slice::from_raw_parts(q.src as *const u8, q.len),
                    )
                };
                add(C::Rechecked, 1);
                if a != b {
                    add(C::Differences, 1);
                }
            }
        }
    }
    // `TARPON_LEDGER_OVERLAP=1`: the refreshes below run on the ledger
    // helper while this thread stages the textures; both are done before the
    // declared writes and armings, as without it ([`overlap`]).
    let beside = if !stages.is_empty() && overlap() {
        let work: Vec<Vec<RefreshWork>> = ledger
            .entries
            .iter()
            .filter_map(|e| match &e.effect {
                Effect::Refresh(work) => Some(work.clone()),
                _ => None,
            })
            .collect();
        (!work.is_empty()).then(|| helper_run(move || run_refreshes(work.iter(), on)))
    } else {
        None
    };
    if !stages.is_empty() {
        let count = stages.len();
        time(Kind::TextureStage, &mut || {
            staging_behind::run(host, &stages)
        });
        if on {
            BY_KIND[Kind::TextureStage as usize][0].fetch_add(count as u64, Ordering::Relaxed);
        }
    }
    // The refreshes of host copies over what this landing wrote
    // (`TARPON_REFRESH_BEHIND=1`): copied from title memory now, after the
    // copy-back, before the declared writes of the flights behind it.
    match beside {
        Some(done) => {
            add(C::OverlapRuns, 1);
            let waiting = std::time::Instant::now();
            done.wait();
            add(C::OverlapWaitUs, waiting.elapsed().as_micros() as u64);
        }
        None => run_refreshes(
            ledger.entries.iter().filter_map(|e| match &e.effect {
                Effect::Refresh(work) => Some(work),
                _ => None,
            }),
            on,
        ),
    }
    // The declared writes of flights waiting for this landing: the bytes
    // kept or pages armed now, after the copy-back of this flight.
    let mut writings = 0u64;
    for e in &ledger.entries {
        if let Effect::Writing(owner, list) = &e.effect {
            let t = std::time::Instant::now();
            for (shadow, address, len, marked) in list {
                shadow.writing_for(*address, *len, *marked, *owner);
            }
            if crate::refresh_verify::on()
                && let Some((shadow, address, _, _)) = list.first()
            {
                crate::refresh_verify::note_ran(crate::refresh_verify::key_of(
                    std::sync::Arc::as_ptr(shadow) as usize ^ 0x5752,
                    *address,
                    list.len(),
                ));
            }
            writings += 1;
            if on {
                BY_KIND[Kind::Writing as usize][1]
                    .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
    if on && writings > 0 {
        BY_KIND[Kind::Writing as usize][0].fetch_add(writings, Ordering::Relaxed);
    }
    // The armings of flights waiting for this landing: their copies are
    // armed now, after everything this landing wrote into them.
    let mut armings = 0u64;
    for e in &ledger.entries {
        if let Effect::Arm(work) = &e.effect {
            let t = std::time::Instant::now();
            let armed = super::arm_undeclared(&work.segments, &work.heaps, work.flight);
            *work.sink.lock().unwrap_or_else(|e| e.into_inner()) = armed;
            armings += 1;
            if on {
                BY_KIND[Kind::Arm as usize][1]
                    .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
    if on && armings > 0 {
        BY_KIND[Kind::Arm as usize][0].fetch_add(armings, Ordering::Relaxed);
    }
    if on {
        add(C::Landings, 1);
        add(C::Effects, ledger.len() as u64);
        add(C::Bytes, bytes);
        add(C::Us, started.elapsed().as_micros() as u64);
    }
}

/// The refreshes of host copies queued for a landing, in order, each timed
/// and counted when `on`.
fn run_refreshes<'a>(work: impl Iterator<Item = &'a Vec<RefreshWork>>, on: bool) {
    let mut refreshes = 0u64;
    for work in work {
        let t = std::time::Instant::now();
        for (shadow, ranges) in work {
            shadow.update_ranges(ranges.as_slice());
            crate::pending_landing::remove(
                std::sync::Arc::as_ptr(shadow) as usize,
                ranges.as_slice(),
            );
            if crate::refresh_verify::on() {
                let (checked, explained, unexplained, first) =
                    shadow.verify_ranges(ranges.as_slice());
                if unexplained > 0 {
                    crate::refresh_verify::tell(&format!(
                        "DIFFERS: after its landing copied them, the copy {:#x} differs from title memory in {unexplained} bytes of pages the write tracking says are unchanged ({explained} more in pages changed since; {checked} bytes checked), first at {:#x}",
                        std::sync::Arc::as_ptr(shadow) as usize,
                        first.unwrap_or(0)
                    ));
                } else if explained > 0 {
                    crate::refresh_verify::note_explained(explained as u64);
                }
            }
        }
        if crate::refresh_verify::on()
            && let Some((shadow, ranges)) = work.first()
        {
            crate::refresh_verify::note_ran(crate::refresh_verify::key_of(
                std::sync::Arc::as_ptr(shadow) as usize,
                ranges.as_slice().first().map_or(0, |r| r.0),
                work.len(),
            ));
        }
        refreshes += 1;
        if on {
            BY_KIND[Kind::Refresh as usize][1]
                .fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
    if on && refreshes > 0 {
        BY_KIND[Kind::Refresh as usize][0].fetch_add(refreshes, Ordering::Relaxed);
    }
}

/// `TARPON_LEDGER_OVERLAP=1` (off by default; in-run A/B switch, read per
/// landing): at a landing whose ledger holds both texture staging and
/// refreshes of host copies, the refreshes run on a helper thread of their
/// own while the landing thread stages the textures, and the landing waits
/// for both before the declared writes, the armings and its signal (a
/// flight behind waits on the GPU for that signal).
///
/// Exact: both only read title memory (after this landing's copy-back, done
/// before either starts, and with `TARPON_COPY_BACK_ALIAS` its marks too)
/// and write disjoint objects: the staging writes the textures' staging
/// space and records their copies on the staging queue, the refreshes write
/// the host copies' bytes and clear `TARPON_REFRESH_BEHIND`'s pending
/// ranges (`pending_landing`, a lock of its own). Each takes its own
/// tracker's changed pages, and the page guards they share are made for
/// concurrent takes (title threads and the refresh pool fault and take
/// beside them). Nothing that runs after them starts before both are done.
static LEDGER_OVERLAP: crate::ab::Switch = crate::ab::Switch::new("TARPON_LEDGER_OVERLAP");

/// [`LEDGER_OVERLAP`] now.
pub(crate) fn overlap() -> bool {
    LEDGER_OVERLAP.on()
}

/// A job handed to the ledger helper: done once [`Done::wait`] returns.
pub(crate) struct Done(std::sync::Arc<DoneState>);

#[derive(Default)]
struct DoneState {
    /// `Some` once the job ended: its panic, if it panicked.
    ended: std::sync::Mutex<Option<Option<Box<dyn std::any::Any + Send>>>>,
    cv: std::sync::Condvar,
}

impl Done {
    /// Waits for the job; a panic in it is raised again here.
    pub(crate) fn wait(self) {
        static HANG: crate::hang::Label =
            crate::hang::Label("a landing's refreshes on the ledger helper");
        let _waits = crate::hang::within(&HANG);
        let mut ended = self.0.ended.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(result) = ended.take() {
                if let Some(panic) = result {
                    std::panic::resume_unwind(panic);
                }
                return;
            }
            ended = self.0.cv.wait(ended).unwrap_or_else(|e| e.into_inner());
        }
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// Runs `job` on the ledger helper thread (started on first use); on this
/// thread, before returning, where there is none.
fn helper_run(job: impl FnOnce() + Send + 'static) -> Done {
    static HELPER: OnceLock<Option<std::sync::Mutex<std::sync::mpsc::Sender<Job>>>> =
        OnceLock::new();
    let helper = HELPER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        match std::thread::Builder::new()
            .name("tarpon-ledger".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job();
                }
            }) {
            Ok(_) => Some(std::sync::Mutex::new(tx)),
            Err(error) => {
                tracing::warn!(%error, "TARPON_LEDGER_OVERLAP: no ledger helper thread; refreshes stay on the landing");
                None
            }
        }
    });
    let state = std::sync::Arc::new(DoneState::default());
    let mine = state.clone();
    let wrapped: Job = Box::new(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job)).err();
        *mine.ended.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
        mine.cv.notify_all();
    });
    let sent = match helper {
        Some(tx) => tx.lock().unwrap_or_else(|e| e.into_inner()).send(wrapped),
        None => Err(std::sync::mpsc::SendError(wrapped)),
    };
    if let Err(std::sync::mpsc::SendError(job)) = sent {
        // No helper: run here, in order.
        job();
    }
    Done(state)
}

/// Runs `beside` on the helper while `first` runs here, then waits for it
/// (`overlap` false: `first`, then `beside` here).
#[cfg(test)]
fn run_beside(overlap: bool, beside: impl FnOnce() + Send + 'static, first: impl FnOnce()) {
    if overlap {
        let done = helper_run(beside);
        first();
        done.wait();
    } else {
        first();
        beside();
    }
}

/// The frame report's line, per frame over `frames`; none with the switch
/// off.
pub(super) fn log(frames: f64, landed_by_preparing: f64) {
    let per = |n: u64| n as f64 / frames.max(f64::MIN_POSITIVE);
    let counts = COUNTERS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let by_kind = BY_KIND.each_ref().map(|k| {
        [
            k[0].swap(0, Ordering::Relaxed),
            k[1].swap(0, Ordering::Relaxed),
        ]
    });
    let queued = QUEUED_KIND.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let holds = HOLDS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let backs = BACK_HOLDS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let kinds: Vec<String> = (0..KINDS)
        .map(|k| {
            format!(
                "{} queued {:.1}, run {:.1} in {:.2} ms",
                NAMES[k],
                per(queued[k]),
                per(by_kind[k][0]),
                by_kind[k][1] as f64 / 1e3 / frames.max(f64::MIN_POSITIVE),
            )
        })
        .collect();
    let named: Vec<String> = holds
        .iter()
        .enumerate()
        .filter(|&(_, &n)| n > 0)
        .map(|(i, &n)| format!("{} {:.1}", HOLD_NAMES[i], per(n)))
        .collect();
    let named_backs: Vec<String> = backs
        .iter()
        .enumerate()
        .filter(|&(_, &n)| n > 0)
        .map(|(i, &n)| format!("{} {:.1}", BACK_NAMES[i], per(n)))
        .collect();
    tracing::info!(
        "TARPON_FLIGHT_LEDGER={}: effects queued per frame {:.1} ({}); landings that ran a ledger {:.1}, effects \
         run {:.1}, {:.2} MB of title memory read by fills and snapshots (staging uploads: see the staging line), {:.2} ms per frame at landing; stale reads {} (must be 0); \
         repeated reads compared {:.1}, with a difference {:.1}; landings by a preparing thread {:.1} ({}), \
         of them for: {}; texture read-backs kept a flight from launching behind: {}",
        if mode == Mode::On { "1" } else { "check" },
        per(counts[C::Queued as usize]),
        kinds.join(", "),
        per(counts[C::Landings as usize]),
        per(counts[C::Effects as usize]),
        counts[C::Bytes as usize] as f64 / 1e6 / frames.max(f64::MIN_POSITIVE),
        counts[C::Us as usize] as f64 / 1e3 / frames.max(f64::MIN_POSITIVE),
        counts[C::Stale as usize],
        per(counts[C::Rechecked as usize]),
        per(counts[C::Differences as usize]),
        landed_by_preparing,
        if mode == Mode::On {
            "must be 0"
        } else {
            "check lands as without the ledger; =1 must have 0"
        },
        if named.is_empty() {
            "none".to_string()
        } else {
            named.join(", ")
        },
        if named_backs.is_empty() {
            "none".to_string()
        } else {
            named_backs.join(", ")
        },
    );
    if LEDGER_OVERLAP.requested() {
        tracing::info!(
            "TARPON_LEDGER_OVERLAP: landings whose refreshes ran beside the texture staging {:.1} per frame, the \
             landing waiting for them after its staging {:.3} ms per frame",
            per(counts[C::OverlapRuns as usize]),
            counts[C::OverlapWaitUs as usize] as f64 / 1e3 / frames.max(f64::MIN_POSITIVE),
        );
    }
}

#[cfg(test)]
mod unit {
    use super::*;

    #[test]
    fn the_switch_reads_its_modes() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("")), Mode::Off);
        assert_eq!(parse(Some("check")), Mode::Check);
        assert_eq!(parse(Some(" check ")), Mode::Check);
        assert_eq!(parse(Some("1")), Mode::On);
    }

    #[test]
    fn the_helper_runs_jobs_and_raises_their_panics() {
        let ran = std::sync::Arc::new(AtomicU64::new(0));
        let r = ran.clone();
        helper_run(move || {
            r.fetch_add(1, Ordering::AcqRel);
        })
        .wait();
        assert_eq!(ran.load(Ordering::Acquire), 1);
        let caught = std::panic::catch_unwind(|| {
            helper_run(|| panic!("a refresh failed")).wait();
        });
        assert!(caught.is_err());
        // The helper lives on after a panicking job.
        let r = ran.clone();
        helper_run(move || {
            r.fetch_add(1, Ordering::AcqRel);
        })
        .wait();
        assert_eq!(ran.load(Ordering::Acquire), 2);
    }

    /// With the overlap both run at once (each sees the other started),
    /// and both are done when it returns; without, the staging first, then
    /// the refreshes, never together.
    #[test]
    fn the_overlap_runs_both_together_and_ends_both_before_it_returns() {
        for overlap in [true, false] {
            let started = std::sync::Arc::new(AtomicU64::new(0));
            let done = std::sync::Arc::new(AtomicU64::new(0));
            let saw_other = std::sync::Arc::new(AtomicU64::new(0));
            let job = |name: u64| {
                let (started, done, saw_other) = (started.clone(), done.clone(), saw_other.clone());
                move || {
                    started.fetch_add(1, Ordering::AcqRel);
                    let until = std::time::Instant::now() + std::time::Duration::from_millis(150);
                    while std::time::Instant::now() < until && started.load(Ordering::Acquire) < 2 {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    if started.load(Ordering::Acquire) == 2 {
                        saw_other.fetch_add(name, Ordering::AcqRel);
                    }
                    done.fetch_add(1, Ordering::AcqRel);
                }
            };
            run_beside(overlap, job(1), job(10));
            assert_eq!(done.load(Ordering::Acquire), 2, "both done (overlap {overlap})");
            let seen = saw_other.load(Ordering::Acquire);
            if overlap {
                assert_eq!(seen, 11, "each saw the other running");
            } else {
                // The first ran alone (and timed out); the second saw it done.
                assert_eq!(seen, 1, "run one after the other");
            }
        }
    }

    #[test]
    fn a_panic_in_the_refreshes_beside_the_staging_is_raised_after_the_staging_ran() {
        let staged = std::sync::Arc::new(AtomicU64::new(0));
        let s = staged.clone();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_beside(
                true,
                || panic!("a refresh failed"),
                move || {
                    s.fetch_add(1, Ordering::AcqRel);
                },
            );
        }));
        assert!(caught.is_err());
        assert_eq!(staged.load(Ordering::Acquire), 1);
    }

    #[test]
    fn the_epoch_counts_the_flights_ahead() {
        let base = LANDED.load(Ordering::Acquire);
        assert_eq!(epoch_for(0, false), base);
        assert_eq!(epoch_for(0, true), base + 1);
        assert_eq!(epoch_for(2, true), base + 3);
    }

    #[test]
    fn a_ledger_finds_overlapping_reads() {
        let mut l = Ledger::default();
        assert!(l.is_empty());
        l.push(
            Effect::Read(
                cpu_reads::Kind::Fill,
                cpu_reads::Queued {
                    dst: 0x1000,
                    src: 0x40000,
                    len: 16,
                },
            ),
            0,
        );
        assert!(l.reads_overlap(0x40008, 0x40010));
        assert!(!l.reads_overlap(0x40010, 0x40020));
        assert_eq!(l.kinds(), vec![Kind::Fill]);
    }
}
