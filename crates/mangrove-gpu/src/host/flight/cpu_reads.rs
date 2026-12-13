//! CPU reads of title memory behind a flight in the air
//! (`MANGROVE_CPU_READS_BEHIND=check|1`, off by default).
//!
//! The preparation of a flight launched behind another reads title memory on
//! the CPU: copies of constants and footprints into the list's upload
//! scratch (`Step::Fill`, `Step::Snapshot`), host steps, texture staging.
//! Where such a read overlaps what the flight in the air writes at its
//! landing, the preparation landed that flight first (`Early::CpuRead`), so
//! the GPU idled while the next flight was prepared and encoded. The
//! overlap is mostly a bound, not a fact: a flight whose shaders mark their
//! writes writes, for the preparation behind it, every copy that owns mark
//! bits (`Writes::behind`), and which pages it really wrote is known only
//! when its landing takes the marks.
//!
//! With `=1` a `Fill`/`Snapshot` that meets such a flight is not run now: it
//! is queued on the newest flight in the air and run by its landing, right
//! after its copy-back and before the landing fence is signalled; the new
//! flight waits on the GPU for that landing (`super::super::overlap`,
//! `MangroveQueueWaitCpu`). The copy reads title memory after everything
//! the flight wrote there, exactly as after a landing first, and nothing
//! reads its scratch before it. A host step with a declared footprint
//! ([`Touch`]) lands the flight only if it really touches what the flight
//! owns. Anything the rules cannot place lands the flight, as before: a
//! write of a queued read's source (a title copy), a host step of unknown
//! footprint, texture staging, writes at unknown addresses.
//!
//! With `=check` nothing changes: the frame line says which reads met the
//! flights in the air, by kind, whether the overlap is with a span the
//! flight declared or only with the mark bound, and how many preparations
//! the rules of `=1` would have kept behind.

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::Writes;

/// The modes of `MANGROVE_CPU_READS_BEHIND`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// Counts what would change, changes nothing.
    Check,
    On,
}

/// The mode a value of `MANGROVE_CPU_READS_BEHIND` asks for.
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

/// The mode (needs Flight-1 with `MANGROVE_PREP_AHEAD=ranges` to matter).
pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    match TEST_MODE.load(Ordering::Acquire) {
        1 => return Mode::Off,
        2 => return Mode::Check,
        3 => return Mode::On,
        _ => {}
    }
    // The effect ledger carries these reads: `MANGROVE_FLIGHT_LEDGER` on is as `=1` here.
    if super::ledger::active() {
        return Mode::On;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("MANGROVE_CPU_READS_BEHIND").ok().as_deref());
        match mode {
            Mode::Off => {}
            Mode::Check => tracing::info!(
                "MANGROVE_CPU_READS_BEHIND=check: CPU reads of title memory behind flights in the air are \
                 counted by kind, nothing changes"
            ),
            Mode::On => tracing::info!(
                "MANGROVE_CPU_READS_BEHIND=1: fills and snapshots behind a flight in the air run at its landing; \
                 the new flight waits for that landing on the GPU"
            ),
        }
        mode
    })
}

/// `=1`.
pub(crate) fn on() -> bool {
    mode() == Mode::On
}

/// Not off.
pub(crate) fn active() -> bool {
    mode() != Mode::Off
}

/// What a host step (`Step::Host`) touches, declared where it is queued.
/// Anything undeclared is [`Touch::Unknown`]: it may read or write what a
/// flight in the air owns, so it lands the flight first.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum Touch {
    #[default]
    Unknown,
    /// Memory of the CPU's own bookkeeping that no landing reads or writes
    /// and no GPU work uses.
    Nothing,
    /// One word of the list's indirect-work budget (its address): the GPU
    /// of a flight in the air that holds that list uses it.
    Budget(usize),
    /// Reads title memory `[address, address + bytes)` and writes memory of
    /// the list's own that no flight in the air uses.
    Reads(usize, usize),
}

/// A read of title memory by the preparation, as the report counts them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// `Step::Fill`: title memory into the list's upload scratch.
    Fill,
    /// `Step::Snapshot`: constants as of this place in the steps.
    Snapshot,
    /// A host step of [`Touch::Nothing`].
    HostNothing,
    /// A host step of [`Touch::Budget`].
    HostBudget,
    /// A host step of [`Touch::Reads`].
    HostReads,
    /// A host step of [`Touch::Unknown`].
    HostUnknown,
    /// A texture's staging reads title memory the flight writes.
    TextureStaging,
    /// Textures of heaps: the scan or the heap worker could not be proven
    /// disjoint from what the flight writes.
    TextureHeaps,
}

const KINDS: usize = Kind::TextureHeaps as usize + 1;
const NAMES: [&str; KINDS] = [
    "fills",
    "snapshots",
    "host steps touching nothing",
    "host steps on the budget word",
    "host steps reading a range",
    "host steps of unknown footprint",
    "texture staging",
    "texture heap scans",
];

/// How a read relates to what the flights in the air write.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Meets {
    /// Nothing they write.
    No,
    /// A range they declared, a bottom-of-pipe write or another landing
    /// write of known address.
    Declared,
    /// Only the mark bound: a copy their shaders may mark.
    Bound,
    /// They write title memory at addresses known only at the landing.
    Unknown,
}

/// A counter per kind and way to meet.
#[derive(Default)]
struct Cell([AtomicU64; 3]);

static EVENTS: [Cell; KINDS] =
    [const { Cell([AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)]) }; KINDS];
/// Reads that landed the flight in the air, by kind (what the first hit of
/// a preparation did, both modes).
static LANDED: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];
/// Preparations behind a flight with known writes, ones some read of each
/// kind met, and the ones a rule of `=1` would still hold.
static PREPS: [AtomicU64; KINDS + 2] = [const { AtomicU64::new(0) }; KINDS + 2];
const PREP_ALL: usize = KINDS;
const PREP_HELD: usize = KINDS + 1;
/// Reads queued for a landing, their bytes and the microseconds the
/// landings spent on them; landings that ran some; queued reads that landed
/// the flight first because a later step wrote their source.
static QUEUED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const Q_READS: usize = 0;
const Q_BYTES: usize = 1;
const Q_US: usize = 2;
const Q_LANDINGS: usize = 3;
const Q_WRITTEN: usize = 4;

/// A read queued for the landing of a flight in the air.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Queued {
    pub(crate) dst: usize,
    pub(crate) src: usize,
    pub(crate) len: usize,
}

/// What a preparation behind a flight remembers for the check.
struct Prep {
    /// What the flights in the air write, as the preparation first met it.
    writes: Writes,
    /// Kinds some read of this preparation met.
    met: u32,
    /// Kinds `=1` would still land the flight for.
    held: u32,
}

thread_local! {
    static PREP: RefCell<Option<Prep>> = const { RefCell::new(None) };
}

/// A preparation behind flights whose writes are `writes` starts.
pub(super) fn begin(writes: Option<&Writes>) {
    if !active() {
        return;
    }
    PREP.with(|p| {
        *p.borrow_mut() = writes.map(|w| Prep {
            writes: w.clone(),
            met: 0,
            held: 0,
        });
    });
}

/// The preparation is done: its reads are tallied.
pub(super) fn end() {
    let Some(p) = PREP.with(|p| p.borrow_mut().take()) else {
        return;
    };
    PREPS[PREP_ALL].fetch_add(1, Ordering::Relaxed);
    for (kind, count) in PREPS.iter().enumerate().take(KINDS) {
        if p.met & (1 << kind) != 0 {
            count.fetch_add(1, Ordering::Relaxed);
        }
    }
    if p.held != 0 {
        PREPS[PREP_HELD].fetch_add(1, Ordering::Relaxed);
    }
}

/// How `[address, address + len)` (all title memory with `None`) relates to
/// what the flight this thread prepares behind writes. [`Meets::No`] where
/// there is none. With `unknown` landing writes ([`Writes::unknown`]) every
/// read meets them.
pub(super) fn meets(writes: &Writes, range: Option<(usize, usize)>) -> Meets {
    if writes.unknown != 0 {
        return Meets::Unknown;
    }
    let Some((address, len)) = range else {
        return Meets::Bound;
    };
    let end = address.saturating_add(len);
    if !writes.overlaps(address, end) {
        Meets::No
    } else if super::spans_overlap(&writes.exact, address, end) {
        Meets::Declared
    } else {
        Meets::Bound
    }
}

/// A read of kind `kind` (`range`: its title memory) is made while this
/// thread prepares behind a flight in the air. Counted, with what `=1`
/// would do with it; the first [`NAMED`] are named. `label` names the
/// caller.
pub(super) fn note(kind: Kind, range: Option<(usize, usize)>, label: &'static str) {
    let Some((met, held)) = PREP.with(|p| {
        let mut p = p.borrow_mut();
        let p = p.as_mut()?;
        let met = meets(&p.writes, range);
        if met == Meets::No {
            return None;
        }
        let slot = kind as usize;
        EVENTS[slot].0[met as usize - 1].fetch_add(1, Ordering::Relaxed);
        p.met |= 1 << slot;
        // What `=1` does with it: a fill or snapshot is queued unless the
        // flight writes at unknown addresses; a host step lands the flight
        // by its declared footprint (the budget word and a declared read
        // are decided where they are made, [`note_hold`]).
        let held = match kind {
            Kind::Fill | Kind::Snapshot => met == Meets::Unknown,
            Kind::TextureStaging => !super::staging_behind::on(),
            Kind::HostUnknown | Kind::TextureHeaps => true,
            Kind::HostNothing | Kind::HostBudget | Kind::HostReads => false,
        };
        if held {
            p.held |= 1 << slot;
        }
        Some((met, held))
    }) else {
        return;
    };
    static NAMED_SO_FAR: AtomicU64 = AtomicU64::new(0);
    if NAMED_SO_FAR.fetch_add(1, Ordering::Relaxed) < NAMED {
        let (address, len) = range.unwrap_or((0, 0));
        tracing::info!(
            kind = NAMES[kind as usize],
            caller = label,
            range = format_args!("{address:#x}+{len:#x}"),
            meets = ?met,
            held_by_rules_of_1 = held,
            "MANGROVE_CPU_READS_BEHIND: a CPU read of title memory behind a flight in the air meets what it writes \
             (the first {NAMED} are named)"
        );
    }
}

/// A host step of [`Kind::HostBudget`] / [`Kind::HostReads`] met a flight
/// in the air whose lists use that word / whose writes include that range:
/// `=1` would land it.
pub(super) fn note_hold(kind: Kind) {
    PREP.with(|p| {
        if let Some(p) = p.borrow_mut().as_mut() {
            p.held |= 1 << kind as usize;
        }
    });
}

/// A read of `kind` landed the flight in the air.
pub(super) fn note_landed(kind: Kind) {
    if active() {
        LANDED[kind as usize].fetch_add(1, Ordering::Relaxed);
    }
}

/// Queued reads were written over by a later step of the preparation: the
/// flight lands first, which runs them.
pub(super) fn note_source_written() {
    QUEUED[Q_WRITTEN].fetch_add(1, Ordering::Relaxed);
}

/// A landing ran `reads` queued reads of `bytes` in `us` microseconds.
pub(super) fn note_run(reads: usize, bytes: usize, us: u64) {
    QUEUED[Q_READS].fetch_add(reads as u64, Ordering::Relaxed);
    QUEUED[Q_BYTES].fetch_add(bytes as u64, Ordering::Relaxed);
    QUEUED[Q_US].fetch_add(us, Ordering::Relaxed);
    QUEUED[Q_LANDINGS].fetch_add(1, Ordering::Relaxed);
}

/// Runs the queued reads of a landed flight: the copy of title memory into
/// the scratch of the flight behind it. Called by the landing after its
/// writes are done and before the landing is signalled.
pub(super) fn run(reads: &[Queued]) {
    if reads.is_empty() {
        return;
    }
    let started = std::time::Instant::now();
    let mut bytes = 0;
    for r in reads {
        crate::host::copy_mapped(r.dst as *mut u8, r.src as *const u8, r.len, false);
        bytes += r.len;
    }
    note_run(reads.len(), bytes, started.elapsed().as_micros() as u64);
}

/// How many reads are named in the log.
const NAMED: u64 = 24;

/// The frame report's line, per frame over `frames`; none with the switch
/// off or nothing to say.
pub(super) fn log(frames: f64) {
    let per = |n: u64| n as f64 / frames.max(f64::MIN_POSITIVE);
    let events = EVENTS
        .each_ref()
        .map(|c| [0, 1, 2].map(|i| c.0[i].swap(0, Ordering::Relaxed)));
    let landed = LANDED.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let preps = PREPS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let queued = QUEUED.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let by_kind: Vec<String> = (0..KINDS)
        .map(|k| {
            format!(
                "{} {:.1} (declared {:.1}, mark bound only {:.1}, unknown landing writes {:.1}; \
                 preparations {:.1}; landed the flight {:.1})",
                NAMES[k],
                per(events[k].iter().sum()),
                per(events[k][0]),
                per(events[k][1]),
                per(events[k][2]),
                per(preps[k]),
                per(landed[k]),
            )
        })
        .collect();
    tracing::info!(
        "MANGROVE_CPU_READS_BEHIND={}: CPU reads of title memory that met what a flight in the air writes, per frame: \
         {}; preparations behind flights with known writes {:.1}, of them a rule of =1 would still hold {:.1}; \
         queued for a landing: {:.1} reads, {:.2} MB, {:.2} ms per frame in {:.1} landings; queued reads whose \
         source a later step wrote, landed first {:.1}",
        if mode == Mode::On { "1" } else { "check" },
        by_kind.join(", "),
        per(preps[PREP_ALL]),
        per(preps[PREP_HELD]),
        per(queued[Q_READS]),
        queued[Q_BYTES] as f64 / 1e6 / frames.max(f64::MIN_POSITIVE),
        queued[Q_US] as f64 / 1e3 / frames.max(f64::MIN_POSITIVE),
        per(queued[Q_LANDINGS]),
        per(queued[Q_WRITTEN]),
    );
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
    fn a_read_meets_the_declared_writes_before_the_bound() {
        let mut w = Writes::default();
        w.span(0x10000, 0x20000);
        w.exact = vec![(0x10000, 0x20000)];
        w.span(0x40000, 0x80000);
        w.seal();
        assert_eq!(meets(&w, Some((0x18000, 16))), Meets::Declared);
        assert_eq!(meets(&w, Some((0x50000, 16))), Meets::Bound);
        assert_eq!(meets(&w, Some((0x30000, 16))), Meets::No);
        assert_eq!(meets(&w, None), Meets::Bound);
        w.unknown = 1;
        assert_eq!(meets(&w, Some((0x30000, 16))), Meets::Unknown);
    }
}
