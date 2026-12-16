//! Pipelined landing (`TARPON_PIPELAND`, off by default).
//!
//! A flight prepared behind one in the air may have to wait on the GPU for
//! that flight's landing (`host::flight`, `TARPON_FLIGHTS_OVERLAP=1`).
//! Three things decide the value it waits for, and the wait is their
//! maximum:
//!
//! - [`BOP`]: a flight in the air writes bottom-of-pipe values into memory
//!   read in place (`Writes::is_in_place`): its landing writes them;
//! - [`QUEUED`]: the newest flight in the air runs effects at its landing
//!   that preparations behind it queued (`ledger`: title-memory reads,
//!   texture staging, armings, declared writes, refreshes);
//! - [`MARKS`]: the flight marks its writes and stays behind a landing
//!   (`TARPON_MARKS_LAND_WAIT=1`).
//!
//! The landing does its work in this order: GPU done, post-GPU work
//! (copy-back, marks, the bottom-of-pipe writes, read-backs), disarming,
//! the ledger's effects, then the landing signal the waits are for.
//!
//! Step 0 (`TARPON_PIPELAND=count`): nothing changes. Per frame it counts
//! the GPU waits a launch takes, by the reasons that set the value it waits
//! for ("binding") and the ones that were there at a lower value, and for
//! every landing some flight waits for: the time from the GPU being done
//! to the end of the post-GPU work, and from there to the signal (the part
//! a wait for bottom-of-pipe words alone would not need), with the ledger's
//! effects by kind. It answers whether signalling those words first (a
//! second fence after the post-GPU work) is worth building.
//!
//! Step 1a.1 (`TARPON_PIPELAND=visible`): the flight that is landing
//! stays visible to the preparation's decisions (`host::flight`'s
//! `LandingView`): the window and slot choice, the GPU wait for in-place
//! bottom-of-pipe writes, the union of the writes to keep off, the reason a
//! flight is not prepared behind. While landings hold `Host::submitted`
//! (until step 1a.4) a preparation never runs during a landing, so nothing
//! changes; [`met_landing`] counts every time a preparation did meet one
//! (expected 0), and the places that would have to wait for it (a ledger
//! push with no flight but the landing one to queue on).
//!
//! Step 1a.2 (`TARPON_PIPELAND=owners`): what a host copy keeps while
//! shaders may write it (armed pages, declared ranges, snapshots, the
//! once-per-submission compare) belongs to the flight that declared it
//! ([`owners`]): a landing ends its own and older flights' and leaves a
//! later flight's alone. Off, every flight is one owner, as before. With
//! `visible`, a marking flight never stays behind the landing flight (it
//! may be taking the marks; it lands it first, that is: waits for it).
//!
//! Step 1a.3, first part (no switch, a no-op until step 1a.4): a landing
//! that holds no `Host::submitted` leaves the probe of a lost mark to the
//! next holder (`host::flight`'s `LOST_DEFERRED`).
//!
//! Step 1a.4 (`TARPON_PIPELAND=landlock`, turns `visible` and `owners`
//! on with it): landings take a lock of their own, `Host::land` (lock
//! order `Host::submitted` -> `Host::land` -> our D3D12's encoder lock).
//! `tarpon-flight` lands with it alone, beside a preparation holding
//! `Host::submitted`; every other landing path holds `Host::submitted` and
//! takes it too, so it waits for a landing under way. What 1a.1 counted
//! becomes a wait for that landing ([`Wait`]): the window's
//! [`Window::AfterLanding`], a ledger push with only the landing flight
//! ahead (its caller lands as ever, that is: waits), the late arm, a page
//! mapping's `land_through`. [`landlock_line`] counts landings made beside
//! a preparation and every such wait.
//!
//! Step 1b (`TARPON_PIPELAND=mapwait`, turns `landlock` on with it): a
//! tile mapping (our D3D12's `tiles::reserved`, at a hand-off that maps the
//! arena's changes, or any other `UpdateTileMappings`) first waits on the
//! CPU, holding none of our D3D12's locks, until every landing a GPU wait
//! of a flight was taken for has signalled ([`mapping_may_go`]), and looks
//! again under the encoder lock (where nothing else is committed): our
//! D3D12 calls back into tarpon-gpu for it (`host::mapwait`). A mapping
//! ordered on the GPU waits for the work committed before it; with a flight
//! in the air that waits on the GPU for a landing whose staging copies run
//! on the second lane behind the mapping, that is a cycle across the lanes
//! at a window of three ([`waits`]). Nothing waits at a window of two: the
//! flight in the air there waits only for a landing that has signalled
//! before the next one is prepared. [`mapwait_line`] counts the mappings
//! and their waits.
//!
//! Step 1c: `TARPON_MAX_FLIGHTS` above 2 only with `landlock` and
//! `mapwait` ([`flights_allowed`]), up to the window of four the wait graph
//! proves; refused (2) otherwise.
//!
//! The decision logic and the counters are plain std, so their tests run
//! everywhere; `host::flight` calls them.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The wait graph of the flight chain: the acyclicity proofs of each step.
#[cfg(test)]
mod waits;

/// Step 1a.2: what a host copy keeps for shaders writing it, by flight.
pub(crate) mod owners;

/// A flight in the air writes bottom-of-pipe values into memory read in place.
pub(crate) const BOP: u8 = 1;
/// The newest flight in the air runs effects at its landing that
/// preparations behind it queued.
pub(crate) const QUEUED: u8 = 2;
/// The flight marks its writes and waits for the newest landing.
pub(crate) const MARKS: u8 = 4;
/// Reason masks (three bits).
const MASKS: usize = 8;

/// What `TARPON_PIPELAND` turns on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Config {
    /// Step 0: counters only.
    pub(crate) count: bool,
    /// Step 1a.1: the landing flight stays visible to the preparation.
    pub(crate) visible: bool,
    /// Step 1a.2: host copies keep armed pages, declared ranges and
    /// snapshots per flight (`owners`).
    pub(crate) owners: bool,
    /// Step 1a.4: `tarpon-flight` lands under the landing lock alone,
    /// beside the preparation (needs `visible` and `owners`, which it turns
    /// on).
    pub(crate) landlock: bool,
    /// Step 1b: a tile mapping first waits on the CPU for the landings the
    /// flights in the air wait for on the GPU (needs `landlock`, which it
    /// turns on).
    pub(crate) mapwait: bool,
    /// PIPELAND2 (`shown`): a preparation behind flights whose written pages
    /// a host copy shows ([`crate::host::flight::Unknown::CopyShown`]) does
    /// not land them (the settle of `TARPON_COPY_SHOWN_SETTLE`): it queues
    /// the refresh of those copies on the newest flight's ledger, run at its
    /// landing after the copy-backs, and its launch waits for that landing
    /// on the GPU. Needs `TARPON_FLIGHT_LEDGER` and
    /// `TARPON_REFRESH_BEHIND`; independent of the other parts.
    pub(crate) shown: bool,
}

impl Config {
    pub(crate) fn any(self) -> bool {
        self.count || self.visible || self.owners || self.landlock || self.mapwait || self.shown
    }
}

/// A value of `TARPON_PIPELAND`: a list of parts separated by `,` or `+`
/// (`count`); `1` is `count`. Unknown parts are left out (and told).
pub(crate) fn parse(value: Option<&str>) -> (Config, Vec<String>) {
    let mut c = Config::default();
    let mut unknown = Vec::new();
    let Some(v) = value else {
        return (c, unknown);
    };
    for part in v.split([',', '+']).map(str::trim).filter(|p| !p.is_empty()) {
        match part {
            "0" | "off" => {}
            "1" | "count" => c.count = true,
            "visible" => c.visible = true,
            "owners" => c.owners = true,
            "landlock" => c.landlock = true,
            "mapwait" => c.mapwait = true,
            "shown" => c.shown = true,
            other => unknown.push(other.to_owned()),
        }
    }
    // A mapping that waits for landings on the CPU may hold
    // `Host::submitted` (a hand-off on the submit worker): the landings must
    // not need it.
    if c.mapwait {
        c.landlock = true;
    }
    // A landing beside the preparation is exact only with the landing
    // flight visible to it and the host copies kept per flight.
    if c.landlock {
        c.visible = true;
        c.owners = true;
    }
    (c, unknown)
}

/// Tests: `0` as the environment says, else `1 + bits` (bit 0 count, bit 1
/// visible, bit 2 owners, bit 3 landlock, which needs bits 1 and 2, bit 4
/// mapwait, which needs bits 1 to 3, bit 5 shown).
#[cfg(test)]
pub(crate) static TEST_CONFIG: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The switch as the environment sets it (read once).
pub(crate) fn config() -> Config {
    #[cfg(test)]
    {
        let t = TEST_CONFIG.load(Ordering::Acquire);
        if t != 0 {
            let bits = t - 1;
            return Config {
                count: bits & 1 != 0,
                visible: bits & 2 != 0,
                owners: bits & 4 != 0,
                landlock: bits & 8 != 0,
                mapwait: bits & 16 != 0,
                shown: bits & 32 != 0,
            };
        }
    }
    static C: OnceLock<Config> = OnceLock::new();
    *C.get_or_init(|| {
        let raw = std::env::var("TARPON_PIPELAND").ok();
        let (c, unknown) = parse(raw.as_deref());
        if !unknown.is_empty() {
            tracing::warn!(?unknown, "TARPON_PIPELAND: parts not known, left out");
        }
        if c.any() {
            tracing::info!(?c, "TARPON_PIPELAND: pipelined landing ({c:?})");
        }
        c
    })
}

/// What the sliding window decides before a preparation takes a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Window {
    /// The slot is free and the window has room.
    Free,
    /// The oldest flight in the air lands first (its fence value).
    LandFirst(u64),
    /// The flight that is landing must be done first (its fence value):
    /// the window is full with it, or it owns the slot.
    AfterLanding(u64),
}

/// The window's decision for a preparation that takes `next_slot`, with
/// `limit` flights at most: `landing` the slot and fence value of the
/// flight that is landing (if visible), `flights` those of the flights in
/// the air, oldest first. The landing flight counts as in the air until it
/// signals: its slot's mark, lists and uploads are still in use.
pub(crate) fn window(
    limit: usize,
    next_slot: usize,
    landing: Option<(usize, u64)>,
    flights: &[(usize, u64)],
) -> Window {
    let count = flights.len() + usize::from(landing.is_some());
    let slot_busy = |(s, _): &(usize, u64)| *s == next_slot;
    if let Some(l) = landing
        && (slot_busy(&l) || (count >= limit && flights.is_empty()))
    {
        return Window::AfterLanding(l.1);
    }
    if count >= limit || flights.iter().any(slot_busy) {
        // The oldest flight in the air lands first; with the landing one
        // taking the window's room, it is the one after it.
        return flights
            .first()
            .map_or(Window::Free, |f| Window::LandFirst(f.1));
    }
    Window::Free
}

/// Where a preparation met the landing flight (step 1a.1's counters).
#[derive(Clone, Copy)]
pub(crate) enum Met {
    /// The window or slot choice.
    Window,
    /// The flights ahead (writes, waits, why not behind).
    Ahead,
    /// A ledger push with only the landing flight ahead: it would have to
    /// wait for that landing (step 1a.4).
    Push,
}
static MET: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A preparation met the flight that is landing.
pub(crate) fn met_landing(where_: Met) {
    MET[where_ as usize].fetch_add(1, Ordering::Relaxed);
}

/// The frame line of step 1a.1, or `None` with it off; the counters start
/// again.
pub(crate) fn visible_line(frames: f64) -> Option<String> {
    let m = MET.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if !config().visible {
        return None;
    }
    let f = frames.max(f64::MIN_POSITIVE);
    Some(format!(
        "pipelined landing (TARPON_PIPELAND=visible): preparations that met a landing flight per frame: in the \
         window {:.2}, among the flights ahead {:.2}, at a ledger push with only it ahead {:.2} (0 while landings \
         hold Host::submitted)",
        m[0] as f64 / f,
        m[1] as f64 / f,
        m[2] as f64 / f,
    ))
}

/// Where a holder of `Host::submitted` waited for a landing under way
/// beside it (step 1a.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// The window: the landing flight owns the slot, or fills the window.
    Window,
    /// A landing path (`finish_flight_locked`, hence `land_ahead` after a
    /// ledger push with only the landing flight ahead, `quiet`, a
    /// synchronous submission, the window's landing of the next flight).
    Land,
    /// The late arm of a flight that waits on the GPU for the landing flight.
    LateArm,
    /// A page mapping that lands the flights through a value.
    Through,
}
const WAITS_AT: usize = 4;
/// Per [`Wait`]: waits, microseconds.
static LOCK_WAITS: [[AtomicU64; 2]; WAITS_AT] =
    [const { [const { AtomicU64::new(0) }; 2] }; WAITS_AT];
/// Landings `tarpon-flight` made under the landing lock alone; of them,
/// those that began while another thread held `Host::submitted`; lost
/// marks' probes left to the next holder; view heaps made during such a
/// landing while a preparation held `Host::submitted`.
static BESIDE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// A holder of `Host::submitted` waited `us` microseconds at `at` for a
/// landing under way.
pub(crate) fn note_lock_wait(at: Wait, us: u64) {
    let row = &LOCK_WAITS[at as usize];
    row[0].fetch_add(1, Ordering::Relaxed);
    row[1].fetch_add(us, Ordering::Relaxed);
}

/// What [`BESIDE`] counts.
#[derive(Clone, Copy)]
pub(crate) enum Beside {
    /// A landing under the landing lock alone.
    Landing,
    /// Of them, one that began while `Host::submitted` was held elsewhere.
    WhilePreparing,
    /// A lost mark's probe left to the next holder of `Host::submitted`.
    LostDeferred,
    /// A view heap made during such a landing with `Host::submitted` held
    /// elsewhere (`Host::quiet` could not hold submissions off).
    HeapMade,
}

/// Counts one [`Beside`].
pub(crate) fn note_beside(what: Beside) {
    BESIDE[what as usize].fetch_add(1, Ordering::Relaxed);
}

/// Tests: the counters of 1a.1 ([`Met`]: window, ahead, push), of the
/// waits at `at`, and of [`Beside`] `what`, read without starting again.
#[cfg(test)]
pub(crate) fn met_counts() -> [u64; 3] {
    MET.each_ref().map(|c| c.load(Ordering::Relaxed))
}
#[cfg(test)]
pub(crate) fn lock_waits(at: Wait) -> u64 {
    LOCK_WAITS[at as usize][0].load(Ordering::Relaxed)
}
#[cfg(test)]
pub(crate) fn beside(what: Beside) -> u64 {
    BESIDE[what as usize].load(Ordering::Relaxed)
}

/// The frame line of step 1a.4, or `None` with it off; the counters start
/// again.
pub(crate) fn landlock_line(frames: f64) -> Option<String> {
    let w = LOCK_WAITS
        .each_ref()
        .map(|r| r.each_ref().map(|c| c.swap(0, Ordering::Relaxed)));
    let b = BESIDE.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if !config().landlock {
        return None;
    }
    let f = frames.max(f64::MIN_POSITIVE);
    let wait = |i: usize| {
        format!(
            "{:.2} ({:.2} ms)",
            w[i][0] as f64 / f,
            w[i][1] as f64 / 1e3 / f
        )
    };
    Some(format!(
        "pipelined landing per frame (TARPON_PIPELAND=landlock): landings by tarpon-flight under the landing \
         lock alone {:.2}, of them begun while Host::submitted was held elsewhere {:.2}; waits of a holder of \
         Host::submitted for a landing under way: window {}, landing paths {}, late arm {}, land_through {}; lost \
         probes deferred {}, view heaps made beside a preparation {}",
        b[0] as f64 / f,
        b[1] as f64 / f,
        wait(Wait::Window as usize),
        wait(Wait::Land as usize),
        wait(Wait::LateArm as usize),
        wait(Wait::Through as usize),
        b[2],
        b[3],
    ))
}

/// The highest flight value a launch announced a GPU wait for the landing
/// of, before it took the wait (step 1b): from then on a mapping looks at
/// it. Raised only, so it may stay above a wait that was refused (whose
/// caller landed that flight first: the landing comes all the same).
static ANNOUNCED: AtomicU64 = AtomicU64::new(0);

/// A launch is about to take a GPU wait for the landing of flight `value`.
pub(crate) fn announce(value: u64) {
    ANNOUNCED.fetch_max(value, Ordering::AcqRel);
}

/// The highest value [`announce`]d.
pub(crate) fn announced() -> u64 {
    ANNOUNCED.load(Ordering::Acquire)
}

/// Step 1b: a tile mapping may be committed now: every landing a GPU wait
/// was announced for (`announced`, the highest) has signalled (`landed`,
/// the highest signalled; landings signal in order). Then nothing committed
/// before the mapping waits on the GPU for a landing still to come, so the
/// mapping waits for GPU work alone.
pub(crate) fn mapping_may_go(announced: u64, landed: u64) -> bool {
    announced <= landed
}

/// Step 1c: the window `TARPON_MAX_FLIGHTS` asks for (`asked`, already at
/// least 2), as `config` allows it, and why it was cut where it was. Above
/// 2 only with `landlock` and `mapwait` (without either the wait graph
/// finds a cycle at three); at most [`PROVEN_WINDOW`].
pub(crate) fn flights_allowed(asked: usize, config: Config) -> (usize, Option<&'static str>) {
    if asked <= 2 {
        return (asked, None);
    }
    if !(config.landlock && config.mapwait) {
        return (
            2,
            Some(
                "refused: above 2 only with TARPON_PIPELAND=landlock,mapwait (a GPU wait cycle across the lanes otherwise)",
            ),
        );
    }
    if asked > PROVEN_WINDOW {
        return (
            PROVEN_WINDOW,
            Some("cut to 4: the wait graph proves windows up to 4"),
        );
    }
    (asked, None)
}

/// The largest window the wait graph proves acyclic with steps 1a.4 and 1b.
pub(crate) const PROVEN_WINDOW: usize = 4;

/// What step 1b's gate saw ([`note_mapping`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mapping {
    /// Every announced landing had signalled.
    AtOnce,
    /// It waited on the CPU for a landing first.
    Waited,
    /// Under the encoder lock a landing announced meanwhile had not
    /// signalled: it let the lock go and waited again.
    Again,
    /// Asked on a thread that holds the landing lock or is landing: not
    /// waited for (the landing it would wait for may need this thread).
    Lander,
}
/// Per [`Mapping`]: count; [`MAPPING_US`] the microseconds waited.
static MAPPINGS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
static MAPPING_US: AtomicU64 = AtomicU64::new(0);

/// Counts one look of the gate at `what`, `us` microseconds waited.
pub(crate) fn note_mapping(what: Mapping, us: u64) {
    MAPPINGS[what as usize].fetch_add(1, Ordering::Relaxed);
    MAPPING_US.fetch_add(us, Ordering::Relaxed);
}

/// Tests: [`MAPPINGS`] at `what`, without starting again.
#[cfg(test)]
pub(crate) fn mappings(what: Mapping) -> u64 {
    MAPPINGS[what as usize].load(Ordering::Relaxed)
}

/// The frame line of step 1b, or `None` with it off; the counters start
/// again.
pub(crate) fn mapwait_line(frames: f64) -> Option<String> {
    let m = MAPPINGS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let us = MAPPING_US.swap(0, Ordering::Relaxed);
    if !config().mapwait {
        return None;
    }
    let f = frames.max(f64::MIN_POSITIVE);
    Some(format!(
        "pipelined landing per frame (TARPON_PIPELAND=mapwait): tile mappings that went at once {:.2}, waited on the \
         CPU for a landing {:.2} ({:.2} ms), waited again after a look under the encoder lock {:.2}, asked by a lander \
         and not waited {:.2} (waits are 0 at a window of two)",
        m[Mapping::AtOnce as usize] as f64 / f,
        m[Mapping::Waited as usize] as f64 / f,
        us as f64 / 1e3 / f,
        m[Mapping::Again as usize] as f64 / f,
        m[Mapping::Lander as usize] as f64 / f,
    ))
}

/// PIPELAND2 `shown`: what happened to the preparations behind flights whose
/// written pages a host copy shows ([`ShownAt`]), since the last frame report.
static SHOWN: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// [`SHOWN`]'s counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShownAt {
    /// A preparation queued the shown copies' refresh on the newest flight
    /// at its start, and did not settle.
    Queued,
    /// Copies queued at the start (a preparation may queue several).
    QueuedCopies,
    /// Copies queued again by the look after the lists' steps (a copy made
    /// or asked meanwhile).
    AgainQueued,
    /// Copies refreshed at that look itself: the flights had landed
    /// meanwhile (and the ledger refresh ran at that landing).
    AgainNow,
    /// The push found no flight in the air (only a landing one, or none):
    /// the preparation settled as without the part.
    Settled,
    /// Microseconds spent finding the shown copies.
    FindUs,
    /// Microseconds the look after the lists' steps waited for a landing
    /// under way (push failed with one landing beside).
    WaitUs,
}

/// Counts `n` at `at`.
pub(crate) fn note_shown(at: ShownAt, n: u64) {
    SHOWN[at as usize].fetch_add(n, Ordering::Relaxed);
}

/// Tests: [`SHOWN`] at `at`, without starting again.
#[cfg(test)]
pub(crate) fn shown_count(at: ShownAt) -> u64 {
    SHOWN[at as usize].load(Ordering::Relaxed)
}

/// What a preparation behind flights in the air does about a host copy
/// showing pages they write (PIPELAND2 `shown`), from the unknown-write bits
/// of their footprint (`bits`), the bit of
/// [`crate::host::flight::Unknown::CopyShown`] (`shown_bit`), whether the
/// part and the ledger's refreshes are on, and whether the queue push found
/// a flight in the air. `true`: the bit is taken out of the footprint (the
/// refresh is queued, nothing settles); `false`: as without the part (it
/// settles, or lands them first). Only a footprint whose sole unknown is the
/// shown copy is ever queued: every other unknown write has addresses known
/// only at the landing, which no refresh queued now could name.
pub(crate) fn shown_queues(
    bits: u8,
    shown_bit: u8,
    on: bool,
    refresh_behind: bool,
    pushed: impl FnOnce() -> bool,
) -> bool {
    on && refresh_behind && bits != 0 && bits == shown_bit && pushed()
}

/// The frame line of PIPELAND2 `shown`, or `None` with it off; the counters
/// start again.
pub(crate) fn shown_line(frames: f64) -> Option<String> {
    let n = SHOWN.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if !config().shown {
        return None;
    }
    let f = frames.max(f64::MIN_POSITIVE);
    let per = |at: ShownAt| n[at as usize] as f64 / f;
    Some(format!(
        "pipelined landing per frame (TARPON_PIPELAND=shown): preparations behind flights whose written pages a host \
         copy shows that queued the copies' refresh on the newest flight instead of landing it {:.2} ({:.2} copies), \
         copies queued again after the lists' steps {:.2}, refreshed then because the flights had landed {:.2}, \
         preparations that settled as before (no flight in the air to queue on) {:.2}; finding the copies {:.3} ms, \
         waiting for a landing under way at the second look {:.3} ms",
        per(ShownAt::Queued),
        per(ShownAt::QueuedCopies),
        per(ShownAt::AgainQueued),
        per(ShownAt::AgainNow),
        per(ShownAt::Settled),
        per(ShownAt::FindUs) / 1e3,
        per(ShownAt::WaitUs) / 1e3,
    ))
}

/// The value a launch waits for and why: from the three reasons' values
/// (each `None` where it does not apply), the maximum, the mask of the
/// reasons at that maximum (binding) and the mask of all present. `None`
/// where no reason applies.
pub(crate) fn binding(
    bop: Option<u64>,
    queued: Option<u64>,
    marks: Option<u64>,
) -> Option<(u64, u8, u8)> {
    let parts = [(bop, BOP), (queued, QUEUED), (marks, MARKS)];
    let v = parts.iter().filter_map(|p| p.0).max()?;
    let mut bind = 0;
    let mut present = 0;
    for (value, bit) in parts {
        if let Some(x) = value {
            present |= bit;
            if x == v {
                bind |= bit;
            }
        }
    }
    Some((v, bind, present))
}

/// Per binding mask: waits taken, of them already met at the decision,
/// waits with a lower other reason present.
static WAITS: [[AtomicU64; 3]; MASKS] = [const { [const { AtomicU64::new(0) }; 3] }; MASKS];

/// Per waiters' binding mask (the union of the masks of the flights that
/// wait for it): landings, microseconds GPU done -> post-GPU end, post-GPU
/// end -> signal, and the ledger's effects run then by kind
/// ([`LedgerKinds`]).
static LANDINGS: [[AtomicU64; 3 + KINDS]; MASKS] =
    [const { [const { AtomicU64::new(0) }; 3 + KINDS] }; MASKS];

/// Per binding mask of the FIRST launch that waited for a landing (the one that bound it first), landings counted
/// (`TARPON_PIPELAND=count`): which reason makes a landing necessary, where several launches waited for it.
static FIRST_BIND: [AtomicU64; MASKS] = [const { AtomicU64::new(0) }; MASKS];

/// Landings no flight waits for: count and microseconds GPU done -> signal.
static UNWAITED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The ledger's effects by kind at a landing.
const KINDS: usize = 5;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LedgerKinds {
    pub(crate) reads: u64,
    pub(crate) stages: u64,
    pub(crate) arms: u64,
    pub(crate) writings: u64,
    pub(crate) refreshes: u64,
}

impl LedgerKinds {
    fn array(self) -> [u64; KINDS] {
        [
            self.reads,
            self.stages,
            self.arms,
            self.writings,
            self.refreshes,
        ]
    }
}

/// A launch took (or will take) a GPU wait for a landing: `bind` and
/// `present` from [`binding`], `met` where that landing was done already.
pub(crate) fn note_wait(bind: u8, present: u8, met: bool) {
    if !config().count {
        return;
    }
    let row = &WAITS[usize::from(bind & 7)];
    row[0].fetch_add(1, Ordering::Relaxed);
    if met {
        row[1].fetch_add(1, Ordering::Relaxed);
    }
    if present & !bind != 0 {
        row[2].fetch_add(1, Ordering::Relaxed);
    }
}

/// A landing signalled: `waiters` the union of the binding masks of the
/// flights that registered a wait for it (0: none), the microseconds from
/// the GPU done to the end of its post-GPU work and from there to its
/// signal, and its ledger's effects.
pub(crate) fn note_landing(waiters: u8, first: u8, to_post_us: u64, after_post_us: u64, kinds: LedgerKinds) {
    if !config().count {
        return;
    }
    if waiters != 0 {
        FIRST_BIND[usize::from(first & 7)].fetch_add(1, Ordering::Relaxed);
    }
    if waiters == 0 {
        UNWAITED[0].fetch_add(1, Ordering::Relaxed);
        UNWAITED[1].fetch_add(to_post_us + after_post_us, Ordering::Relaxed);
        return;
    }
    let row = &LANDINGS[usize::from(waiters & 7)];
    row[0].fetch_add(1, Ordering::Relaxed);
    row[1].fetch_add(to_post_us, Ordering::Relaxed);
    row[2].fetch_add(after_post_us, Ordering::Relaxed);
    for (i, n) in kinds.array().into_iter().enumerate() {
        row[3 + i].fetch_add(n, Ordering::Relaxed);
    }
}

fn mask_name(m: usize) -> String {
    if m == 0 {
        return "none".into();
    }
    let mut parts = Vec::new();
    if m & usize::from(BOP) != 0 {
        parts.push("bop");
    }
    if m & usize::from(QUEUED) != 0 {
        parts.push("queued");
    }
    if m & usize::from(MARKS) != 0 {
        parts.push("marks");
    }
    parts.join("+")
}

/// The frame line over `frames`, or `None` with the counters off or empty;
/// the counters start again.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !config().count {
        return None;
    }
    let f = frames.max(f64::MIN_POSITIVE);
    let waits: Vec<[u64; 3]> = WAITS
        .iter()
        .map(|r| r.each_ref().map(|c| c.swap(0, Ordering::Relaxed)))
        .collect();
    let lands: Vec<[u64; 3 + KINDS]> = LANDINGS
        .iter()
        .map(|r| r.each_ref().map(|c| c.swap(0, Ordering::Relaxed)))
        .collect();
    let unwaited = UNWAITED.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let first: Vec<u64> = FIRST_BIND.iter().map(|c| c.swap(0, Ordering::Relaxed)).collect();
    let total: u64 = waits.iter().map(|w| w[0]).sum();
    let mut w_parts = Vec::new();
    for (m, w) in waits.iter().enumerate() {
        if w[0] == 0 {
            continue;
        }
        w_parts.push(format!(
            "{} {:.2} (met at once {:.2}, with a lower other reason {:.2})",
            mask_name(m),
            w[0] as f64 / f,
            w[1] as f64 / f,
            w[2] as f64 / f
        ));
    }
    let mut l_parts = Vec::new();
    for (m, l) in lands.iter().enumerate() {
        if l[0] == 0 {
            continue;
        }
        let n = l[0] as f64;
        l_parts.push(format!(
            "{} {:.2}/frame: GPU done -> post-GPU end {:.2} ms, post-GPU end -> signal {:.2} ms per frame \
             ({:.2} / {:.2} ms each; effects each: reads {:.1}, stagings {:.1}, armings {:.1}, declared writes {:.1}, \
             refreshes {:.1})",
            mask_name(m),
            n / f,
            l[1] as f64 / 1e3 / f,
            l[2] as f64 / 1e3 / f,
            l[1] as f64 / 1e3 / n,
            l[2] as f64 / 1e3 / n,
            l[3] as f64 / n,
            l[4] as f64 / n,
            l[5] as f64 / n,
            l[6] as f64 / n,
            l[7] as f64 / n,
        ));
    }
    if total == 0 && l_parts.is_empty() && unwaited[0] == 0 {
        return None;
    }
    Some(format!(
        "pipelined landing per frame (TARPON_PIPELAND=count): GPU waits for a landing {:.2}, by the reasons \
         that set the value: {}; landings waited for, by their waiters' reasons: {}; the reason that bound each \
         landing first (the first launch to wait for it): {}; landings no flight waited \
         for {:.2}/frame, {:.2} ms per frame GPU done -> signal",
        total as f64 / f,
        if w_parts.is_empty() {
            "none".into()
        } else {
            w_parts.join(", ")
        },
        if l_parts.is_empty() {
            "none".into()
        } else {
            l_parts.join("; ")
        },
        {
            let parts: Vec<String> = first
                .iter()
                .enumerate()
                .filter(|&(_, &n)| n > 0)
                .map(|(m, &n)| format!("{} {:.2}", mask_name(m), n as f64 / f))
                .collect();
            if parts.is_empty() { "none".to_string() } else { parts.join(", ") }
        },
        unwaited[0] as f64 / f,
        unwaited[1] as f64 / 1e3 / f,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counters are global: one test at a time touches them.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct On(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);
    impl On {
        fn count() -> On {
            let g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            TEST_CONFIG.store(2, Ordering::Release);
            let _ = line(1.0);
            On(g)
        }
    }
    impl Drop for On {
        fn drop(&mut self) {
            let _ = line(1.0);
            TEST_CONFIG.store(0, Ordering::Release);
        }
    }

    /// Without a landing flight the window decides as before: the oldest
    /// lands first when the window is full or owns the slot.
    #[test]
    fn window_without_a_landing_flight_is_unchanged() {
        assert_eq!(window(2, 1, None, &[]), Window::Free);
        assert_eq!(window(2, 1, None, &[(0, 4)]), Window::Free);
        assert_eq!(window(2, 0, None, &[(0, 4)]), Window::LandFirst(4));
        assert_eq!(window(2, 0, None, &[(1, 5), (0, 6)]), Window::LandFirst(5));
        assert_eq!(window(3, 2, None, &[(0, 6), (1, 7)]), Window::Free);
        assert_eq!(
            window(3, 2, None, &[(0, 6), (1, 7), (2, 5)]),
            Window::LandFirst(6)
        );
    }

    /// The landing flight holds its slot and its room in the window until
    /// it signals; a decision never names it to be landed again.
    #[test]
    fn the_landing_flight_holds_its_slot_and_room() {
        // Its slot: wait for it.
        assert_eq!(
            window(3, 0, Some((0, 3)), &[(1, 4)]),
            Window::AfterLanding(3)
        );
        // The window full with it and one in the air: the one in the air
        // lands first (never the landing one).
        assert_eq!(window(2, 0, Some((1, 3)), &[(2, 4)]), Window::LandFirst(4));
        // Full with it alone: wait for it.
        assert_eq!(window(1, 0, Some((1, 3)), &[]), Window::AfterLanding(3));
        // Room left and its slot not taken: free.
        assert_eq!(window(3, 2, Some((0, 3)), &[(1, 4)]), Window::Free);
        for limit in 1..4 {
            for next in 0..4 {
                for n in 0..3 {
                    let flights: Vec<(usize, u64)> =
                        (0..n).map(|i| ((i + 1) % 4, 10 + i as u64)).collect();
                    let d = window(limit, next, Some((0, 9)), &flights);
                    assert_ne!(d, Window::LandFirst(9), "{limit} {next} {flights:?}");
                }
            }
        }
    }

    #[test]
    fn the_visible_line_counts_what_met_a_landing() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_CONFIG.store(3, Ordering::Release);
        let _ = visible_line(1.0);
        met_landing(Met::Push);
        met_landing(Met::Push);
        let l = visible_line(2.0).expect("a line");
        assert!(l.contains("only it ahead 1.00"), "{l}");
        TEST_CONFIG.store(1, Ordering::Release);
        assert_eq!(visible_line(1.0), None);
        TEST_CONFIG.store(0, Ordering::Release);
    }

    #[test]
    fn parse_lists_parts_and_tells_unknown_ones() {
        assert_eq!(parse(None).0, Config::default());
        assert_eq!(parse(Some("0")).0, Config::default());
        assert!(parse(Some("1")).0.count);
        assert!(parse(Some("count")).0.count);
        assert!(parse(Some("count,visible")).0.visible);
        assert!(!parse(Some("count")).0.visible);
        let c = parse(Some("count+visible+owners")).0;
        assert!(c.owners && c.visible && c.count);
        assert!(!parse(Some("visible")).0.owners);
        // The landing lock brings the two parts it needs.
        let c = parse(Some("landlock")).0;
        assert!(c.landlock && c.visible && c.owners && !c.count);
        assert!(!parse(Some("count,visible,owners")).0.landlock);
        // The mapping's wait brings the landing lock (and what it needs).
        let c = parse(Some("mapwait")).0;
        assert!(c.mapwait && c.landlock && c.visible && c.owners && !c.count);
        assert!(!parse(Some("landlock")).0.mapwait);
        // PIPELAND2's part brings nothing with it, and nothing brings it.
        let c = parse(Some("shown")).0;
        assert!(c.shown && !c.landlock && !c.visible && !c.owners && !c.count && !c.mapwait);
        assert!(!parse(Some("count,visible,owners,landlock,mapwait")).0.shown);
        assert!(
            parse(Some("count,visible,owners,landlock,mapwait,shown"))
                .0
                .shown
        );
        let (c, unknown) = parse(Some("count, nope"));
        assert!(c.count);
        assert_eq!(unknown, vec!["nope".to_owned()]);
    }

    /// PIPELAND2 `shown`: only a footprint whose sole unknown write is the
    /// shown copy is queued, and only with the part, the ledger's refreshes
    /// and a flight to queue on; the push is not tried otherwise.
    #[test]
    fn only_a_shown_copy_alone_is_queued() {
        let shown = 1u8 << 5;
        let tried = std::cell::Cell::new(0);
        let push = |ok: bool| {
            let tried = &tried;
            move || {
                tried.set(tried.get() + 1);
                ok
            }
        };
        assert!(shown_queues(shown, shown, true, true, push(true)));
        assert_eq!(tried.get(), 1);
        // No flight in the air to queue on: settles as before.
        assert!(!shown_queues(shown, shown, true, true, push(false)));
        assert_eq!(tried.get(), 2);
        // Another unknown with it (addresses known only at the landing).
        for other in 0..5u8 {
            assert!(!shown_queues(
                shown | (1 << other),
                shown,
                true,
                true,
                push(true)
            ));
        }
        // Nothing unknown: nothing to queue.
        assert!(!shown_queues(0, shown, true, true, push(true)));
        // Part off, or no ledger refreshes.
        assert!(!shown_queues(shown, shown, false, true, push(true)));
        assert!(!shown_queues(shown, shown, true, false, push(true)));
        assert_eq!(tried.get(), 2, "the push is tried only where it may queue");
    }

    /// The `shown` line: none with the part off; per frame, the counters
    /// start again.
    #[test]
    fn the_shown_line_counts_per_frame() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_CONFIG.store(1 + 32, Ordering::Release);
        let _ = shown_line(1.0);
        note_shown(ShownAt::Queued, 4);
        note_shown(ShownAt::QueuedCopies, 6);
        note_shown(ShownAt::Settled, 2);
        let l = shown_line(2.0).expect("on");
        assert!(
            l.contains("instead of landing it 2.00 (3.00 copies)"),
            "{l}"
        );
        assert!(
            l.contains("settled as before (no flight in the air to queue on) 1.00"),
            "{l}"
        );
        let l = shown_line(1.0).expect("on");
        assert!(l.contains("instead of landing it 0.00"), "{l}");
        TEST_CONFIG.store(1, Ordering::Release);
        assert!(shown_line(1.0).is_none());
        TEST_CONFIG.store(0, Ordering::Release);
    }

    /// Step 1b's gate: a mapping goes once every announced landing has
    /// signalled; announcing only raises.
    #[test]
    fn a_mapping_goes_once_every_announced_landing_signalled() {
        assert!(mapping_may_go(0, 0));
        assert!(mapping_may_go(5, 5));
        assert!(mapping_may_go(5, 9));
        assert!(!mapping_may_go(6, 5));
        let before = announced();
        announce(before + 3);
        announce(before + 1);
        assert_eq!(announced(), before + 3);
    }

    /// Step 1c: a window above two only with the landing lock and the
    /// mapping's wait, and at most the proven four.
    #[test]
    fn more_than_two_flights_need_landlock_and_mapwait() {
        let both = parse(Some("mapwait")).0;
        let lock = parse(Some("landlock")).0;
        for asked in [2usize, 3, 4] {
            assert_eq!(flights_allowed(asked, Config::default()).0, 2);
            assert_eq!(flights_allowed(asked, lock).0, 2);
            assert_eq!(flights_allowed(asked, both), (asked, None));
        }
        assert!(
            flights_allowed(3, lock)
                .1
                .is_some_and(|w| w.contains("refused"))
        );
        assert_eq!(flights_allowed(8, both).0, PROVEN_WINDOW);
        assert!(flights_allowed(8, both).1.is_some());
        assert_eq!(flights_allowed(2, Config::default()), (2, None));
    }

    /// The line of step 1b counts by what the gate saw, only with it on.
    #[test]
    fn the_mapwait_line_counts_by_what_the_gate_saw() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_CONFIG.store(1 + 16 + 8 + 4 + 2, Ordering::Release);
        let _ = mapwait_line(1.0);
        note_mapping(Mapping::AtOnce, 0);
        note_mapping(Mapping::Waited, 3_000);
        note_mapping(Mapping::Waited, 1_000);
        let l = mapwait_line(2.0).expect("a line");
        assert!(l.contains("went at once 0.50"), "{l}");
        assert!(
            l.contains("waited on the CPU for a landing 1.00 (2.00 ms)"),
            "{l}"
        );
        TEST_CONFIG.store(1 + 8 + 4 + 2, Ordering::Release);
        assert_eq!(mapwait_line(1.0), None);
        TEST_CONFIG.store(0, Ordering::Release);
    }

    #[test]
    fn binding_is_the_maximum_and_names_every_reason_at_it() {
        assert_eq!(binding(None, None, None), None);
        assert_eq!(binding(Some(5), None, None), Some((5, BOP, BOP)));
        assert_eq!(
            binding(Some(5), Some(5), None),
            Some((5, BOP | QUEUED, BOP | QUEUED))
        );
        assert_eq!(
            binding(Some(4), Some(5), None),
            Some((5, QUEUED, BOP | QUEUED))
        );
        assert_eq!(
            binding(Some(6), Some(5), Some(2)),
            Some((6, BOP, BOP | QUEUED | MARKS))
        );
        assert_eq!(binding(None, None, Some(3)), Some((3, MARKS, MARKS)));
    }

    #[test]
    fn the_landlock_line_counts_waits_by_site() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_CONFIG.store(1 + 8 + 4 + 2, Ordering::Release);
        let _ = landlock_line(1.0);
        assert!(config().landlock && config().visible && config().owners);
        note_beside(Beside::Landing);
        note_beside(Beside::Landing);
        note_beside(Beside::WhilePreparing);
        note_lock_wait(Wait::Window, 1000);
        note_lock_wait(Wait::LateArm, 3000);
        note_lock_wait(Wait::LateArm, 1000);
        let l = landlock_line(2.0).expect("a line");
        assert!(
            l.contains(
                "lock alone 1.00, of them begun while Host::submitted was held elsewhere 0.50"
            ),
            "{l}"
        );
        assert!(l.contains("window 0.50 (0.50 ms)"), "{l}");
        assert!(l.contains("late arm 1.00 (2.00 ms)"), "{l}");
        assert!(l.contains("landing paths 0.00 (0.00 ms)"), "{l}");
        // Off: no line, and the counters start again.
        TEST_CONFIG.store(1 + 4 + 2, Ordering::Release);
        note_lock_wait(Wait::Land, 5);
        assert_eq!(landlock_line(1.0), None);
        TEST_CONFIG.store(1 + 8 + 4 + 2, Ordering::Release);
        assert!(
            landlock_line(1.0)
                .expect("a line")
                .contains("landing paths 0.00")
        );
        TEST_CONFIG.store(0, Ordering::Release);
    }

    #[test]
    fn counters_off_leave_no_line() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        TEST_CONFIG.store(1, Ordering::Release);
        note_wait(BOP, BOP, false);
        note_landing(BOP, BOP, 100, 200, LedgerKinds::default());
        assert_eq!(line(1.0), None);
        TEST_CONFIG.store(0, Ordering::Release);
    }

    #[test]
    fn the_line_splits_waits_and_landings_by_reason() {
        let _on = On::count();
        note_wait(BOP, BOP, false);
        note_wait(BOP, BOP | QUEUED, true);
        note_wait(QUEUED, QUEUED, false);
        note_landing(
            BOP,
            BOP | QUEUED,
            1000,
            3000,
            LedgerKinds {
                arms: 1,
                ..Default::default()
            },
        );
        note_landing(0, 0, 500, 500, LedgerKinds::default());
        let l = line(2.0).expect("a line");
        assert!(l.contains("GPU waits for a landing 1.50"), "{l}");
        assert!(
            l.contains("bop 1.00 (met at once 0.50, with a lower other reason 0.50)"),
            "{l}"
        );
        assert!(l.contains("queued 0.50 (met at once 0.00"), "{l}");
        assert!(
            l.contains(
                "bop 0.50/frame: GPU done -> post-GPU end 0.50 ms, post-GPU end -> signal 1.50 ms"
            ),
            "{l}"
        );
        assert!(l.contains("armings 1.0"), "{l}");
        assert!(l.contains("(the first launch to wait for it): bop+queued 0.50"), "{l}");
        assert!(
            l.contains("landings no flight waited for 0.50/frame, 0.50 ms"),
            "{l}"
        );
        // The counters start again.
        assert_eq!(line(1.0), None);
    }
}

/// The newest flight in the air with effects queued on its landing, as
/// `(fence value, queued textures)`; flights are given oldest first.
pub(crate) fn queued_landing(
    flights: impl DoubleEndedIterator<Item = (u64, bool, bool)>,
) -> Option<(u64, bool)> {
    flights
        .rev()
        .find(|&(_, queued, _)| queued)
        .map(|(v, _, stages)| (v, stages))
}

#[cfg(test)]
mod queued_landing_tests {
    use super::queued_landing;

    #[test]
    fn an_effect_queued_on_an_older_flight_is_waited_for_by_a_flight_behind_a_newer_one() {
        // F1 holds a queued refresh (run at its landing); F2, behind it,
        // queued nothing of its own. A flight prepared behind both reads
        // what that refresh makes visible: it waits for F1's landing, not
        // for none (the newest flight's ledger alone said none).
        let air = [(10u64, true, true), (11, false, false)];
        assert_eq!(queued_landing(air.into_iter()), Some((10, true)));
        // The newest with effects wins.
        let air = [(10u64, true, false), (11, true, false), (12, false, false)];
        assert_eq!(queued_landing(air.into_iter()), Some((11, false)));
        // None queued: no wait.
        let air = [(10u64, false, false), (11, false, false)];
        assert_eq!(queued_landing(air.into_iter()), None);
        assert_eq!(queued_landing(std::iter::empty()), None);
    }
}

/// `TARPON_REFRESH_BEHIND_PARTS` (diagnostic): which of the two things
/// `TARPON_REFRESH_BEHIND=1` does run: `defer` (conflicting refreshes
/// queued on the landing), `shown` (the shown copies' refresh queued, with
/// `TARPON_PIPELAND=shown`), unset or anything else both. Returns
/// `(defer, shown)`.
pub(crate) fn refresh_behind_parts(value: Option<&str>) -> (bool, bool) {
    match value.map(str::trim) {
        Some("defer") => (true, false),
        Some("shown") => (false, true),
        _ => (true, true),
    }
}

#[cfg(test)]
mod refresh_behind_parts_tests {
    use super::refresh_behind_parts;

    #[test]
    fn the_parts_switch_picks_one_half_or_both() {
        assert_eq!(refresh_behind_parts(None), (true, true));
        assert_eq!(refresh_behind_parts(Some("defer")), (true, false));
        assert_eq!(refresh_behind_parts(Some(" shown ")), (false, true));
        assert_eq!(refresh_behind_parts(Some("both")), (true, true));
    }
}
