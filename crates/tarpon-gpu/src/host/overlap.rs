//! Overlapping flights behind bottom-of-pipe writes into memory read in
//! place (`TARPON_FLIGHTS_OVERLAP=1|check`, off by default).
//!
//! A list's bottom-of-pipe writes (`HostList::defer_write`) are made on the
//! CPU when its flight lands. With `TARPON_BOTTOM_OF_PIPE_KNOWN` such a
//! write into a host copy is a known landing write, so the next flight is
//! prepared behind it; one into memory read in place (a zero-copy copy over
//! title memory, `crate::alias`, or a page shown there at another address)
//! is not: shaders of a flight launched behind it would read the title's
//! bytes before the landing changed them. So the next flight is prepared
//! only after that landing, and the GPU idles while it is prepared and
//! encoded (`flights launched per frame ... a bottom-of-pipe write into a
//! host copy` in the frame report).
//!
//! With `=1` such a write is known too: its bytes are a span the
//! preparation behind it keeps off (a CPU read there lands it first), the
//! host copies over them that are not read in place are held as for any
//! known landing write, and the flight behind it is launched with a wait on
//! the GPU for the landing: each landing signals a fence of ours on the CPU
//! once its writes are done ([`landed`]), and the queue waits for that
//! fence's value before the new flight's lists ([`gpu_wait`]: our D3D12's
//! `TarponQueueWaitCpu`, D3D12's `Wait` elsewhere). The GPU runs the same
//! work in the same order; preparation and encoding move ahead of the
//! landing. A wait still pending after [`STUCK`] once the GPU finished the
//! flight it waits for is let go by the watchdog with an error line (a
//! landing that cannot finish while the GPU waits would otherwise hang).
//!
//! With `=check` nothing changes: the frame line counts the flights that
//! were kept off by such writes alone and would have been prepared behind
//! them, and the milliseconds they waited for that landing first.
//!
//! Both name the first [`NAMED`] such writes (address, bytes, kind, and the
//! copy or region that reads them in place) and count them per frame.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FENCE_FLAG_NONE, ID3D12CommandQueue, ID3D12Fence,
};
use windows::core::{HRESULT, Interface};

use super::Host;

/// `TARPON_FLIGHTS_OVERLAP`'s modes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// Counts what would change, changes nothing.
    Check,
    On,
}

/// The mode a value of `TARPON_FLIGHTS_OVERLAP` asks for.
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

/// The mode (needs Flight-1 with `TARPON_PREP_AHEAD=ranges` and
/// `TARPON_BOTTOM_OF_PIPE_KNOWN`, or `TARPON_FLY_BEHIND=1`, to matter).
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
        let mode = parse(std::env::var("TARPON_FLIGHTS_OVERLAP").ok().as_deref());
        match mode {
            Mode::Off => {}
            Mode::Check => tracing::info!(
                "TARPON_FLIGHTS_OVERLAP=check: flights kept off by bottom-of-pipe writes into memory read in \
                 place are counted, nothing changes"
            ),
            Mode::On => tracing::info!(
                "TARPON_FLIGHTS_OVERLAP=1: a bottom-of-pipe write into memory read in place is a known landing \
                 write; the flight behind it waits for that landing on the GPU"
            ),
        }
        if mode != Mode::Off && !super::flight::Known::BottomOfPipe.on() {
            tracing::warn!(
                "TARPON_FLIGHTS_OVERLAP needs TARPON_BOTTOM_OF_PIPE_KNOWN (or TARPON_FLY_BEHIND=1) with \
                 TARPON_PREP_AHEAD=ranges: nothing to overlap"
            );
        }
        mode
    })
}

/// Whether a queue's wait for a landing holds the other lane's later work
/// too (`TARPON_D3D12_CPU_WAIT_ALL_LANES`, the switch our D3D12 reads): on
/// where `TARPON_REFRESH_BEHIND` is on, `=0` turns it off, `=1` turns it on.
/// Without it a flight launched with a GPU wait for a landing only held its
/// own lane, and its work on the other lane could run before the landing's
/// refresh and copy-back (the GPU fault of the first world submissions).
/// A landing that stages textures does that staging on the other lane,
/// behind such a wait it could never run, so a flight that would wait for
/// one lands it first on the CPU instead (no wait, no deadlock).
///
/// Decided at the first launch decision, before any such wait is encoded;
/// where it is on by default the variable is set for our D3D12.
pub(crate) fn lane_wide_wait() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let var = std::env::var("TARPON_D3D12_CPU_WAIT_ALL_LANES").ok();
            let on = match var.as_deref().map(str::trim) {
                Some("0") => false,
                Some("1") => true,
                _ => super::flight::refresh_behind(),
            };
            if on && var.as_deref().map(str::trim) != Some("1") {
                // SAFETY: set once, before the wait that reads it in our
                // D3D12 is encoded; the process environment is the Windows one.
                unsafe { std::env::set_var("TARPON_D3D12_CPU_WAIT_ALL_LANES", "1") };
                tracing::info!("TARPON_D3D12_CPU_WAIT_ALL_LANES on (TARPON_REFRESH_BEHIND is on; =0 turns it off)");
            }
            on
        })
    }
}

/// Whether our D3D12 made the staging lane (`TARPON_STAGING_LANE=1`): the
/// texture staging copies of a landing run on a Metal queue of their own,
/// so no wait of a flight for that landing, on either other lane, stands
/// ahead of them. Asked each time (the lane is made with the staging queue,
/// after the first launches): until it is there, the flights that wait for
/// landings with staging are landed first, as without it.
pub(crate) fn staging_lane_active() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        static CALL: OnceLock<Option<unsafe extern "system" fn() -> u32>> = OnceLock::new();
        let call = CALL.get_or_init(|| {
            // SAFETY: plain module queries with NUL-terminated names; the
            // export has the signature its type names.
            unsafe {
                let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
                if module.is_null() {
                    return None;
                }
                let f = GetProcAddress(module, c"TarponStagingLane".as_ptr().cast())?;
                Some(std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "system" fn() -> u32,
                >(f))
            }
        });
        // SAFETY: a plain query of our D3D12.
        call.is_some_and(|f| unsafe { f() } == 1)
    }
}

/// `TARPON_STAGING_LANE=1`, as our D3D12 reads it (the staging queue asks
/// for the lane with a high priority).
pub(crate) fn staging_lane_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_STAGING_LANE"))
}

/// `TARPON_STAGING_LANE_STAGES_ONLY=1`: with the staging lane, only a
/// landing that stages textures and has no other effect is waited for on the
/// GPU; one with others besides is landed first (or waited for on the CPU).
pub(crate) fn staging_stages_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_STAGING_LANE_STAGES_ONLY"))
}

/// The highest landing a launch decided to wait for on the GPU, noted when
/// it is decided (before the wait is encoded, [`lane_blocks_staging`]).
static LANE_WAIT_DECIDED: AtomicU64 = AtomicU64::new(0);

/// A launch decided to wait on the GPU for the landing of `value`.
pub(crate) fn note_lane_wait(value: u64) {
    LANE_WAIT_DECIDED.fetch_max(value, Ordering::AcqRel);
}

/// Whether texture staging can still be queued on the flight of fence value
/// `y` (in the air): not where a flight waits on the GPU for a landing at or
/// after `y` with the wait held on every lane (the lane-wide wait,
/// [`lane_wide_wait`]; without the staging lane): the staging copies run at
/// the landing of `y`, on the second lane behind that wait, which waits for
/// that landing. True where they cannot.
pub(crate) fn lane_blocks_staging(y: u64) -> bool {
    lane_wide_wait()
        && !staging_lane_active()
        && LANE_WAIT_DECIDED.load(Ordering::Acquire) >= y
        && GLOBAL.value() < y
}

/// `TARPON_LANDED_CPU_WAIT=1` (off by default; needs the lane-wide wait,
/// `TARPON_ASYNC_LAUNCH=1` and `TARPON_PIPELAND=landlock`, else it does
/// nothing): a flight behind a landing that stages textures no longer has
/// that landing landed first by the preparing thread; its launch waits for
/// the landing on the CPU, on the launch worker, while `tarpon-flight` lands
/// the flights in the air. The lists reach the queue after the landing, as
/// after a landing first (the staging copies cannot stand behind a wait that
/// waits for them), and the preparing thread goes on with the next
/// submission instead of standing in the landing.
pub(crate) fn landed_cpu_wait() -> bool {
    #[cfg(test)]
    {
        test_nolane()
    }
    #[cfg(not(test))]
    {
        // Read through the A/B toggle (`TARPON_AB=TARPON_LANDED_CPU_WAIT`):
        // each launch decision sees the phase as it stands between frames.
        static SW: crate::ab::Switch = crate::ab::Switch::new("TARPON_LANDED_CPU_WAIT");
        static COND: OnceLock<bool> = OnceLock::new();
        let cond = *COND.get_or_init(|| {
            let cfg = crate::pipeland::config();
            let on = lane_wide_wait() && super::flight::async_launch_enabled() && cfg.landlock;
            if SW.requested() {
                tracing::info!(
                    on,
                    "TARPON_LANDED_CPU_WAIT=1: a launch behind a landing that stages textures waits for it on the CPU (needs the lane-wide wait, async launch, PIPELAND=landlock)"
                );
            }
            on
        });
        cond && SW.on()
    }
}

/// `TARPON_STAGE_WAIT_OWN_LANE=1` (off by default; toggled by `TARPON_AB`):
/// a flight behind a landing that stages textures on lane 1 takes its GPU
/// wait for that landing on lane 0 alone and is committed at once, instead
/// of landing that flight first on the CPU (`Early::InPlace`). The old
/// protection (the other lane's later work must not run before the landing's
/// refresh and copy-back) is kept by commit order: every later launch that
/// would commit to lane 1 is parked until the landing is signalled
/// (`flight::submit_launch`), and our D3D12 holds back the lane-1 waits its
/// own commits would put ahead of the landing's staging copies. Needs the
/// lane-wide wait (else nothing lands first), async launch, `mapwait` (a tile
/// mapping would wait behind the wait for lane 1), no staging lane, and our
/// D3D12's export; otherwise it does nothing.
pub(crate) fn stage_wait_own_lane() -> bool {
    #[cfg(test)]
    {
        false
    }
    #[cfg(not(test))]
    {
        static SW: crate::ab::Switch = crate::ab::Switch::new("TARPON_STAGE_WAIT_OWN_LANE");
        static COND: OnceLock<bool> = OnceLock::new();
        let cond = *COND.get_or_init(|| {
            let cfg = crate::pipeland::config();
            let on = lane_wide_wait()
                && super::flight::async_launch_enabled()
                && cfg.mapwait
                && !staging_lane_active()
                && wait_cpu_call(c"TarponQueueWaitCpuOwnLane").is_some();
            if SW.requested() {
                tracing::info!(
                    on,
                    "TARPON_STAGE_WAIT_OWN_LANE=1: a flight behind a landing that stages textures waits for it on lane 0 alone and is committed at once; launches that would commit to lane 1 park until that landing (needs the lane-wide wait, async launch, PIPELAND=mapwait, no staging lane, TarponQueueWaitCpuOwnLane)"
                );
            }
            on
        });
        cond && SW.on()
    }
}

/// `TARPON_NOLANE_STAGE_PARK=1` named in the environment or in `TARPON_AB`
/// (see [`nolane_stage_park`]); read once, at startup, by the eager making
/// of the staging queue ([`super::flight::staging_behind::init_eager`]).
pub(crate) fn nolane_stage_park_requested() -> bool {
    #[cfg(test)]
    {
        test_nolane()
    }
    #[cfg(not(test))]
    {
        NOLANE_STAGE_PARK.requested() && LANDED_CPU_WAIT_SW.requested()
    }
}

/// Tests: `TARPON_NOLANE_STAGE_PARK` (0: off, 2: on, with
/// `TARPON_LANDED_CPU_WAIT`; only on our D3D12 without a second lane).
#[cfg(test)]
pub(crate) static TEST_NOLANE_PARK: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
fn test_nolane() -> bool {
    TEST_NOLANE_PARK.load(Ordering::Acquire) == 2
        && super::gpu_copies::ours()
        && !super::gpu_copies::async_queue()
}

#[cfg(not(test))]
static NOLANE_STAGE_PARK: crate::ab::Switch = crate::ab::Switch::new("TARPON_NOLANE_STAGE_PARK");
#[cfg(not(test))]
static LANDED_CPU_WAIT_SW: crate::ab::Switch = crate::ab::Switch::new("TARPON_LANDED_CPU_WAIT");

/// `TARPON_NOLANE_STAGE_PARK=1` (off by default; needs
/// `TARPON_LANDED_CPU_WAIT=1`, so the lane-wide wait, async launch and
/// `PIPELAND=landlock`; only without a second Metal lane, no
/// `TARPON_ASYNC_QUEUE=1`, and without `TARPON_LAUNCH_HELD`): the staging
/// copies of a landing run on a compute queue made at startup, which shares
/// lane 0 with the host queue (our D3D12 runs the queues' command buffers in
/// the order they were submitted). A flight behind a landing that stages
/// textures is parked (the existing `TARPON_LANDED_CPU_WAIT` path) and only
/// committed after the landing, so lane 0 holds, in this order: the flights
/// in the air, the landing's staging copies, the parked flight. The
/// preparing thread no longer stands in the landing. No GPU wait for such a
/// landing is ever encoded (the guard [`Count::NolaneGpuWait`] counts one).
///
/// Read through the A/B toggle: a flip between frames is safe. With it off
/// nothing new is queued (`staging_behind::available`); stages queued before
/// the flip run at their landing on the queue made at startup, and a flight
/// behind them lands them first as without the switch.
pub(crate) fn nolane_stage_park() -> bool {
    #[cfg(test)]
    {
        test_nolane()
    }
    #[cfg(not(test))]
    {
        static COND: OnceLock<bool> = OnceLock::new();
        let cond = *COND.get_or_init(|| {
            let on = nolane_stage_park_requested()
                && super::gpu_copies::ours()
                && !super::gpu_copies::async_queue()
                && !super::held::launch_held_enabled();
            if NOLANE_STAGE_PARK.requested() {
                tracing::info!(
                    on,
                    "TARPON_NOLANE_STAGE_PARK=1: texture staging copies on lane 0 (queue made at startup); a flight behind a landing that stages parks until it (needs TARPON_LANDED_CPU_WAIT, our D3D12 without TARPON_ASYNC_QUEUE, no TARPON_LAUNCH_HELD)"
                );
            }
            on
        });
        cond && NOLANE_STAGE_PARK.on() && landed_cpu_wait()
    }
}

/// Waits on the CPU until the landed value of `t` reaches `value`; false
/// where `limit` passed first (the wait is let go, as the watchdog lets a GPU
/// wait go). The landing signals from `tarpon-flight` or a preparation.
pub(crate) fn wait_landed(t: &Tracker, value: u64, limit: Duration) -> bool {
    let start = Instant::now();
    while t.value() < value {
        if start.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_micros(50));
    }
    true
}

/// A parked launch waited for the landing of `value` for too long
/// ([`super::flight::release_parked`]): the landing is taken as done, as the
/// watchdog does for a GPU wait. An error, never part of a normal run.
pub(crate) fn let_go(value: u64) {
    add(Count::Forced, 1);
    // Every thread's waits and the state of our D3D12, to name the cycle.
    crate::hang::dump(STUCK);
    GLOBAL.land(value);
    tracing::error!(
        value,
        "TARPON_LANDED_CPU_WAIT: a landing did not come in 3 s: let go"
    );
}

/// [`wait_landed`] on the global landing fence, counted and told on a
/// let-go.
pub(crate) fn cpu_wait_landed(value: u64) {
    if GLOBAL.value() >= value {
        add(Count::Landed, 1);
        return;
    }
    add(Count::CpuWaits, 1);
    if !wait_landed(&GLOBAL, value, STUCK) {
        add(Count::Forced, 1);
        GLOBAL.land(value);
        tracing::error!(
            value,
            "TARPON_LANDED_CPU_WAIT: a landing did not come in {} s: let go",
            STUCK.as_secs()
        );
    }
}

/// Tests: `TARPON_SPLIT_LANDED_WAIT` (0: as the environment, 1: off, 2: on).
#[cfg(test)]
pub(crate) static TEST_SPLIT_WAIT: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// `TARPON_SPLIT_LANDED_WAIT=1` (off by default; needs
/// `TARPON_FLIGHTS_OVERLAP=1` or the other switches that wait for a
/// landing on the GPU): a flight cut over both host queues
/// (`TARPON_ASYNC_QUEUE`) waits for the landing it is behind on the GPU
/// like one on a single queue, instead of landing it first on the CPU. The
/// wait is taken on the host queue ahead of the cut's first step; every step
/// of the second queue follows a hand-off the host queue signals after it
/// (`split::plan`), so no list of either queue runs before the landing.
pub(crate) fn split_landed_wait() -> bool {
    #[cfg(test)]
    match TEST_SPLIT_WAIT.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_SPLIT_LANDED_WAIT");
        if on {
            tracing::info!(
                "TARPON_SPLIT_LANDED_WAIT=1: a flight cut over both host queues waits on the GPU for the landing \
                 it is behind, ahead of its first step"
            );
        }
        on
    })
}

/// `=1`: bottom-of-pipe writes into memory read in place are known.
pub(crate) fn on() -> bool {
    mode() == Mode::On
}

/// `=check`.
pub(crate) fn check() -> bool {
    mode() == Mode::Check
}

/// Why a bottom-of-pipe write's bytes are read in place.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum InPlace {
    /// A zero-copy host copy (`Shadow::is_aliased`) holds them: `copy` is
    /// its title range (start, bytes).
    Copy {
        /// At another address showing the same memory
        /// (`crate::watch::alias_pages`), not at the write's own.
        elsewhere: bool,
        copy: (u64, u64),
    },
    /// A zero-copy region aliased onto a host buffer overlaps them
    /// (`crate::shadow::has_aliased_overlap`); the region if one covers
    /// them whole.
    Overlap {
        elsewhere: bool,
        region: Option<(u64, u64)>,
    },
}

impl InPlace {
    fn slot(self) -> usize {
        match self {
            Self::Copy {
                elsewhere: false, ..
            } => 0,
            Self::Copy {
                elsewhere: true, ..
            } => 1,
            Self::Overlap {
                elsewhere: false, ..
            } => 2,
            Self::Overlap {
                elsewhere: true, ..
            } => 3,
        }
    }
}

/// The frame line's counts.
#[derive(Clone, Copy)]
pub(crate) enum Count {
    /// Bottom-of-pipe writes into memory read in place met when a flight was
    /// launched, by [`InPlace::slot`] (four).
    Writes,
    /// `=check`: flights kept off by such writes alone, which would have
    /// been prepared behind them, and the microseconds they waited for the
    /// landing first.
    Would = 4,
    WouldUs,
    /// `=1`: flights prepared behind such writes; of them launched with a
    /// wait on the GPU for the landing (not landed yet when it was taken),
    /// launched after it had landed anyway, and landed first on the CPU
    /// (no GPU wait here, a launch split over two queues).
    Behind,
    GpuWaits,
    Landed,
    LandedFirst,
    /// Microseconds from the GPU done with a flight to its landing signal
    /// (what a flight waiting behind it idles on the GPU), and landings.
    LandingUs,
    Landings,
    /// Waits the watchdog let go.
    Forced,
    /// Of the flights prepared behind a landing to wait for: those cut over
    /// both host queues that took the wait on the GPU
    /// (`TARPON_SPLIT_LANDED_WAIT=1`), those cut over both queues that
    /// landed it first for being cut, and those landed first for no GPU wait
    /// here.
    SplitWaits,
    SplitLanded,
    NoWaitLanded,
    /// Flights that would have flown whole on the second host queue, flown
    /// on the host queue instead because the landing they wait for stages
    /// textures on the second lane.
    StagingHostQueue,
    /// Flights to cut over both host queues that wait for a landing that
    /// stages textures on the second lane, and of those the ones flown whole
    /// on the host queue instead (`TARPON_CUT_STAGING_WHOLE=1`).
    CutWithStages,
    CutWhole,
    /// Launches that waited for a landing on the CPU, on the launch worker
    /// (`TARPON_LANDED_CPU_WAIT=1`).
    CpuWaits,
    /// Texture stagings not queued on the newest flight because a lane-wide
    /// GPU wait for a landing at or after it stands ahead of the staging lane.
    StagingBlocked,
    /// Launch jobs parked for their own landing (`TARPON_LANDED_CPU_WAIT=1`),
    /// jobs parked only behind an earlier parked job (launches keep their
    /// order), and the microseconds parked jobs spent parked (both kinds).
    Parked,
    HeldBehind,
    ParkedUs,
    /// Flights behind a landing that stages textures and has other effects
    /// too, with the staging lane on.
    StagingMixed,
    /// `TARPON_STAGE_WAIT_OWN_LANE=1`: flights that took a GPU wait for a
    /// landing that stages textures on lane 0 alone instead of landing it
    /// first (decisions), the waits taken so, and the launches parked for
    /// the lane-1 gate (jobs that would commit to lane 1 before that
    /// landing).
    OwnLaneDecided,
    OwnLaneWaits,
    OwnLaneGated,
    /// `TARPON_NOLANE_STAGE_PARK=1`: flights parked behind a landing that
    /// stages textures on lane 0 (no second lane), and the guard: flights
    /// behind such a landing that were given a GPU wait instead. Must be 0.
    NolaneParks,
    NolaneGpuWait,
}

const COUNTS: usize = Count::NolaneGpuWait as usize + 1;

/// Tests: `TARPON_CUT_STAGING_WHOLE` (0: as the environment, 1: off, 2: on).
#[cfg(test)]
pub(crate) static TEST_CUT_WHOLE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `TARPON_CUT_STAGING_WHOLE=1` (off by default; with
/// `TARPON_SPLIT_LANDED_WAIT=1`): a flight that would be cut over both
/// host queues and waits for a landing that stages textures on the second
/// lane flies whole on the host queue behind the GPU wait, instead of
/// landing that flight first on the CPU.
pub(crate) fn cut_staging_whole() -> bool {
    #[cfg(test)]
    match TEST_CUT_WHOLE.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_CUT_STAGING_WHOLE"))
}

static COUNTERS: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn add(c: Count, n: u64) {
    COUNTERS[c as usize].fetch_add(n, Ordering::Relaxed);
}

/// Tests: the counts as they are.
#[cfg(test)]
pub(crate) fn counts() -> [u64; COUNTS] {
    COUNTERS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

/// How many such writes are named in the log.
const NAMED: u64 = 24;

/// A bottom-of-pipe write of `bytes` at `at` storing `what`, whose bytes are
/// read in place for `why`, met when its flight was launched: counted, and
/// the first [`NAMED`] named. Nothing with the switch off.
pub(crate) fn note_in_place(at: usize, bytes: usize, what: crate::queue::Written, why: InPlace) {
    if mode() == Mode::Off {
        return;
    }
    COUNTERS[Count::Writes as usize + why.slot()].fetch_add(1, Ordering::Relaxed);
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if SEEN.fetch_add(1, Ordering::Relaxed) >= NAMED {
        return;
    }
    let kind = match what {
        crate::queue::Written::Value(_) => "a value",
        crate::queue::Written::GpuTimestamp => "the GPU clock",
        crate::queue::Written::SystemTimestamp => "the CPU clock",
    };
    let (read_by, range, elsewhere) = match why {
        InPlace::Copy { elsewhere, copy } => ("a zero-copy host copy", Some(copy), elsewhere),
        InPlace::Overlap { elsewhere, region } => (
            "a zero-copy region aliased onto a host buffer",
            region,
            elsewhere,
        ),
    };
    let range = range.map_or_else(
        || "(not one region)".to_owned(),
        |(start, len)| format!("{start:#x}+{len:#x}"),
    );
    tracing::info!(
        write = format_args!("{at:#x}+{bytes}"),
        kind,
        read_by,
        range,
        shown_elsewhere = elsewhere,
        "a flight's bottom-of-pipe write lands in memory read in place (TARPON_FLIGHTS_OVERLAP; the first {NAMED} \
         are named)"
    );
}

/// Our fence each landing signals on the CPU once its writes are done, and
/// its D3D12's queue wait for it on the GPU.
struct Landed {
    fence: ID3D12Fence,
    /// Our D3D12's `TarponQueueWaitCpu` (`None`: D3D12's `Wait` holds on
    /// the GPU for a CPU signal there).
    ours: Option<WaitCpu>,
    /// Our D3D12's `TarponQueueWaitCpuOwnLane` (`TARPON_STAGE_WAIT_OWN_LANE`).
    own_lane: Option<WaitCpu>,
}

// SAFETY: D3D12 fences are free-threaded.
unsafe impl Send for Landed {}
// SAFETY: as above.
unsafe impl Sync for Landed {}

type WaitCpu =
    unsafe extern "system" fn(*mut std::ffi::c_void, *mut std::ffi::c_void, u64) -> HRESULT;

/// What the landings have done, and the fence that tells the GPU: the value
/// is recorded whether or not the fence exists yet, and the fence is brought
/// up to it when it is made, so a wait for a landing that came before the
/// first wait was taken is met (a flight waiting for a landing no signal
/// would ever repeat hung the GPU: n12-all-warm).
pub(crate) struct Tracker {
    fence: OnceLock<Option<Landed>>,
    /// The highest flight value a landing has finished.
    landed: AtomicU64,
    /// The highest value the fence was signalled to.
    signalled: AtomicU64,
    /// Held while the fence is signalled, which keeps its values rising.
    signalling: std::sync::Mutex<()>,
}

impl Tracker {
    pub(crate) const fn new() -> Self {
        Self {
            fence: OnceLock::new(),
            landed: AtomicU64::new(0),
            signalled: AtomicU64::new(0),
            signalling: std::sync::Mutex::new(()),
        }
    }

    /// The fence, made on first use and brought up to the landings so far.
    fn fence(&self, host: &Host) -> Option<&Landed> {
        let l = self
            .fence
            .get_or_init(|| {
                // SAFETY: a plain fence creation on our device.
                let fence: ID3D12Fence =
                    match unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) } {
                        Ok(f) => f,
                        Err(e) => {
                            tracing::warn!(error = %e, "TARPON_FLIGHTS_OVERLAP: no landing fence, flights land first");
                            return None;
                        }
                    };
                Some(Landed {
                    fence,
                    ours: wait_cpu_call(c"TarponQueueWaitCpu"),
                    own_lane: wait_cpu_call(c"TarponQueueWaitCpuOwnLane"),
                })
            })
            .as_ref()?;
        // A landing that finished while the fence was not there yet only
        // recorded its value: signal it now (and again for one that raced
        // with the first signal: each landing records, then looks for the
        // fence, which is set before this runs).
        self.flush(l);
        Some(l)
    }

    /// Signals the fence up to the highest landed value.
    fn flush(&self, l: &Landed) {
        if self.landed.load(Ordering::Acquire) <= self.signalled.load(Ordering::Acquire) {
            return;
        }
        let _held = self.signalling.lock().unwrap_or_else(|e| e.into_inner());
        let v = self.landed.load(Ordering::Acquire);
        if v > self.signalled.load(Ordering::Acquire) {
            // SAFETY: a CPU signal of our fence.
            match unsafe { l.fence.Signal(v) } {
                Ok(()) => self.signalled.store(v, Ordering::Release),
                Err(e) => {
                    tracing::error!(error = %e, value = v, "TARPON_FLIGHTS_OVERLAP: the landing fence was not signalled");
                }
            }
        }
    }

    /// The landing of flight `value` is done: recorded, and signalled if the
    /// fence exists. False where a later value was recorded already.
    pub(crate) fn land(&self, value: u64) -> bool {
        let raised = self.landed.fetch_max(value, Ordering::AcqRel) < value;
        if let Some(Some(l)) = self.fence.get() {
            self.flush(l);
        }
        raised
    }

    /// The highest landed value.
    pub(crate) fn value(&self) -> u64 {
        self.landed.load(Ordering::Acquire)
    }

    /// The highest value the fence was signalled to (its CPU signal done:
    /// after [`Tracker::land`] returns, it has the value landed).
    pub(crate) fn signalled(&self) -> u64 {
        self.signalled.load(Ordering::Acquire)
    }

    /// Before a flight's lists are given to `queue`: the queue waits on the
    /// GPU until the flight of `value` has landed. False where it did not
    /// (no fence, or the queue refused it).
    #[allow(dead_code)]
    pub(crate) fn wait(&self, host: &Host, queue: &ID3D12CommandQueue, value: u64) -> bool {
        self.wait_on(host, queue, value, false)
    }

    /// [`Tracker::wait`], holding the queue's own lane alone where `own_lane`
    /// (`TarponQueueWaitCpuOwnLane`; false where our D3D12 has no such call).
    pub(crate) fn wait_on(
        &self,
        host: &Host,
        queue: &ID3D12CommandQueue,
        value: u64,
        own_lane: bool,
    ) -> bool {
        let Some(l) = self.fence(host) else {
            return false;
        };
        // The fence has every landing so far: one of `value` or later makes
        // the wait pointless.
        if self.value() >= value {
            return true;
        }
        if own_lane {
            let Some(call) = l.own_lane else {
                return false;
            };
            // SAFETY: our queue and fence, live.
            return (unsafe { call(queue.as_raw(), l.fence.as_raw(), value) }) == HRESULT(0);
        }
        match l.ours {
            // SAFETY: our queue and fence, live.
            Some(call) => (unsafe { call(queue.as_raw(), l.fence.as_raw(), value) }) == HRESULT(0),
            // SAFETY: a plain queue wait on our fence.
            None => unsafe { queue.Wait(&l.fence, value) }.is_ok(),
        }
    }

    /// Tests: the fence's completed value (0 without a fence).
    #[cfg(test)]
    pub(crate) fn completed(&self) -> u64 {
        self.fence
            .get()
            .and_then(Option::as_ref)
            // SAFETY: a plain query.
            .map_or(0, |l| unsafe { l.fence.GetCompletedValue() })
    }

    /// Tests: makes the fence now.
    #[cfg(test)]
    pub(crate) fn make(&self, host: &Host) -> bool {
        self.fence(host).is_some()
    }
}

static GLOBAL: Tracker = Tracker::new();

/// The highest flight value a queue waits for on the GPU ([`gpu_wait`]).
static WAITED_VALUE: AtomicU64 = AtomicU64::new(0);

fn landed_fence(host: &Host) -> Option<&'static Landed> {
    GLOBAL.fence(host)
}

/// Our D3D12's `TarponQueueWaitCpu` (or `TarponQueueWaitCpuOwnLane`), where
/// the host D3D12 is ours.
fn wait_cpu_call(name: &std::ffi::CStr) -> Option<WaitCpu> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: plain module queries with NUL-terminated names; the export
    // has the signature its type names.
    unsafe {
        let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
        if module.is_null() {
            return None;
        }
        let call = GetProcAddress(module, name.as_ptr().cast())?;
        Some(std::mem::transmute::<
            unsafe extern "system" fn() -> isize,
            WaitCpu,
        >(call))
    }
}

/// Whether a flight may wait on the GPU for a landing ([`gpu_wait`]): the
/// landing fence is there, and our D3D12 (if it is ours) takes such waits
/// on the GPU (asked once, for a value the fence has).
pub(crate) fn gpu_wait_available(host: &Host) -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        let Some(l) = landed_fence(host) else {
            return false;
        };
        let ok = match l.ours {
            // SAFETY: our queue and fence, live; a value the fence has.
            Some(call) => (unsafe { call(host.queue().as_raw(), l.fence.as_raw(), 0) }) == HRESULT(0),
            None => true,
        };
        if !ok {
            tracing::warn!(
                "TARPON_FLIGHTS_OVERLAP: our D3D12 takes no queue waits for a CPU signal on the GPU here: flights \
                 behind such writes land them first"
            );
        }
        ok
    })
}

/// Before a flight's lists are given to `queue`: the queue waits on the GPU
/// until the flight of value `value` (and every one before it) has landed.
/// False where the wait was not taken (the caller has landed it first, as
/// [`gpu_wait_available`] said); true where it was, or the flight has landed.
pub(crate) fn gpu_wait(host: &Host, queue: &ID3D12CommandQueue, value: u64) -> bool {
    gpu_wait_on(host, queue, value, false)
}

/// [`gpu_wait`] on the queue's own lane alone (`own_lane`,
/// `TARPON_STAGE_WAIT_OWN_LANE=1`): the caller commits nothing else to the
/// other lane until the landing is signalled ([`super::flight`]'s gate).
pub(crate) fn gpu_wait_on(host: &Host, queue: &ID3D12CommandQueue, value: u64, own_lane: bool) -> bool {
    let landed_already = GLOBAL.value() >= value;
    // Step 1b (`TARPON_PIPELAND=mapwait`): announced before the wait can
    // be committed, so a tile mapping that looks under the encoder lock
    // sees every wait committed before it.
    if !landed_already && crate::pipeland::config().mapwait {
        super::mapwait::announce(value);
    }
    let taken = GLOBAL.wait_on(host, queue, value, own_lane);
    if landed_already && taken {
        add(Count::Landed, 1);
        return true;
    }
    if taken {
        add(Count::GpuWaits, 1);
        if own_lane {
            add(Count::OwnLaneWaits, 1);
        }
        WAITED_VALUE.fetch_max(value, Ordering::AcqRel);
        watchdog();
    } else {
        static TOLD: AtomicU64 = AtomicU64::new(0);
        if TOLD.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::error!(
                value,
                "TARPON_FLIGHTS_OVERLAP: a queue wait for a landing was refused; the flight runs without it \
                 (the first 8 are told)"
            );
        }
    }
    taken
}

/// After a flight's landing (its CPU writes done): the landing fence takes
/// its value, which lets the flights waiting for it run on the GPU.
/// `gpu_done`: when the GPU was done with it. Nothing with the switch off.
pub(crate) fn landed(value: u64, gpu_done: Instant) {
    if !on() && !super::flight::cpu_reads::on() && !super::flight::staging_behind::on() {
        return;
    }
    // Landings are in order; a value the watchdog signalled ahead stays.
    let raised = GLOBAL.land(value);
    // The launches parked for this landing go on (`TARPON_LANDED_CPU_WAIT`).
    super::flight::release_parked();
    if !raised {
        return;
    }
    super::mapwait::moved();
    add(Count::Landings, 1);
    add(Count::LandingUs, gpu_done.elapsed().as_micros() as u64);
}

/// How long a GPU wait for a landing may stay pending while that landing
/// does not move before the watchdog lets it go.
const STUCK: Duration = Duration::from_secs(3);

/// What the watchdog decides for a pending wait: the highest value waited
/// for, the highest landed, and since when the landed value has not moved
/// while a wait was pending.
pub(crate) fn stuck(waited: u64, landed: u64, still_since: Option<Instant>, now: Instant) -> bool {
    waited > landed && still_since.is_some_and(|s| now.saturating_duration_since(s) >= STUCK)
}

/// Starts the watchdog once: every 100 ms, a wait pending while the landed
/// value stood still for [`STUCK`] is let go (the fence signalled to the
/// value waited for, with an error line).
fn watchdog() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("tarpon-overlap-watch".into())
            .spawn(|| {
                let mut last = (0u64, None::<Instant>);
                loop {
                    std::thread::sleep(Duration::from_millis(100));
                    let (waited, landed) = (
                        WAITED_VALUE.load(Ordering::Acquire),
                        GLOBAL.value(),
                    );
                    let now = Instant::now();
                    if waited <= landed {
                        last = (landed, None);
                        continue;
                    }
                    if last.0 != landed || last.1.is_none() {
                        last = (landed, Some(now));
                    }
                    if stuck(waited, landed, last.1, now) {
                        // Before the landing is let go: the state to read.
                        crate::hang::dump(STUCK);
                    }
                    if stuck(waited, landed, last.1, now) && GLOBAL.land(waited) {
                        super::flight::release_parked();
                        super::mapwait::moved();
                        add(Count::Forced, 1);
                        tracing::error!(
                            waited,
                            landed,
                            "TARPON_FLIGHTS_OVERLAP: a flight waited on the GPU for a landing that did not come \
                             in {} s: let go (it may read bottom-of-pipe bytes from before that landing)",
                            STUCK.as_secs()
                        );
                        last = (waited, None);
                    }
                }
            });
    });
}

/// The frame report's line, per frame over `frames`; none with the switch
/// off.
pub(crate) fn log(frames: f64) {
    let c = COUNTERS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    let mode = mode();
    if mode == Mode::Off {
        return;
    }
    let per = |i: usize| c[i] as f64 / frames.max(f64::MIN_POSITIVE);
    let w = Count::Writes as usize;
    let writes = format!(
        "bottom-of-pipe writes into memory read in place per frame {:.1} (in a zero-copy host copy {:.1}, at \
         another address of one {:.1}; in a zero-copy region {:.1}, at another address of one {:.1})",
        per(w) + per(w + 1) + per(w + 2) + per(w + 3),
        per(w),
        per(w + 1),
        per(w + 2),
        per(w + 3),
    );
    let line = match mode {
        Mode::Check => format!(
            "TARPON_FLIGHTS_OVERLAP=check: {writes}; flights kept off by them alone that would have been \
             prepared behind them {:.1}, waiting {:.2} ms per frame for their landing first",
            per(Count::Would as usize),
            c[Count::WouldUs as usize] as f64 / 1e3 / frames.max(f64::MIN_POSITIVE),
        ),
        _ => {
            let landings = c[Count::Landings as usize];
            format!(
                "TARPON_FLIGHTS_OVERLAP=1: {writes}; flights prepared behind them {:.1}: launched with a GPU wait \
                 for the landing {:.1}, after it had landed {:.1}, landed it first on the CPU {:.1}; from the GPU \
                 done with a flight to its landing signal {:.2} ms per landing ({} landings); waits let go by the \
                 watchdog {}; of the flights prepared behind them, cut over both host queues: waiting on the GPU \
                 {:.1}, landed first for being cut {:.1} (TARPON_SPLIT_LANDED_WAIT {}); landed first for no GPU \
                 wait here {:.1}; flown on the host queue instead of the second one for a landing that stages on it {:.1}; \
                 cut flights behind a landing with staging {:.1}, flown whole instead of cut for it {:.1} \
                 (TARPON_CUT_STAGING_WHOLE {}); launches that waited for a landing on the CPU {:.1} \
                 (TARPON_LANDED_CPU_WAIT {}); stagings not queued behind a lane-wide wait {:.1}; \
                 launch jobs parked for their landing {:.1}, held behind a parked one {:.1}, ms parked {:.1} per frame, {:.2} per job; \
                 flights behind a landing with stagings and other effects {:.1} (TARPON_STAGING_LANE_STAGES_ONLY {}); \
                 flights that waited for a staging landing on lane 0 alone {:.1} (waits taken {:.1}), launches parked by the lane-1 gate {:.1} (TARPON_STAGE_WAIT_OWN_LANE {}); \
                 TARPON_NOLANE_STAGE_PARK {}: flights parked behind a staging landing in no-lane {:.1} per frame, \
                 GUARD flights behind a staging landing given a GPU wait in no-lane {} (must be 0)",
                per(Count::Behind as usize),
                per(Count::GpuWaits as usize),
                per(Count::Landed as usize),
                per(Count::LandedFirst as usize),
                c[Count::LandingUs as usize] as f64 / 1e3 / landings.max(1) as f64,
                landings,
                c[Count::Forced as usize],
                per(Count::SplitWaits as usize),
                per(Count::SplitLanded as usize),
                if split_landed_wait() { "on" } else { "off" },
                per(Count::NoWaitLanded as usize),
                per(Count::StagingHostQueue as usize),
                per(Count::CutWithStages as usize),
                per(Count::CutWhole as usize),
                if cut_staging_whole() { "on" } else { "off" },
                per(Count::CpuWaits as usize),
                if landed_cpu_wait() { "on" } else { "off" },
                per(Count::StagingBlocked as usize),
                per(Count::Parked as usize),
                per(Count::HeldBehind as usize),
                c[Count::ParkedUs as usize] as f64 / 1e3 / frames.max(f64::MIN_POSITIVE),
                c[Count::ParkedUs as usize] as f64
                    / 1e3
                    / (c[Count::Parked as usize] + c[Count::HeldBehind as usize]).max(1) as f64,
                per(Count::StagingMixed as usize),
                if staging_stages_only() { "on" } else { "off" },
                per(Count::OwnLaneDecided as usize),
                per(Count::OwnLaneWaits as usize),
                per(Count::OwnLaneGated as usize),
                if stage_wait_own_lane() { "on" } else { "off" },
                if nolane_stage_park() { "on" } else { "off" },
                per(Count::NolaneParks as usize),
                c[Count::NolaneGpuWait as usize],
            )
        }
    };
    tracing::info!("{line}");
}

/// Microseconds as a `Duration`'s, for the check's count.
pub(crate) fn add_wait(waited: Duration) {
    add(Count::WouldUs, waited.as_micros() as u64);
}

/// The highest flight value a landing signalled (tests; `TARPON_PIPELAND`).
pub(crate) fn landed_value() -> u64 {
    GLOBAL.value()
}

/// The highest landing value the landing fence was signalled to on the CPU
/// (what a wait on the GPU sees). After a landing's [`landed`] has returned,
/// it has that landing's value, where the fence exists.
pub(crate) fn signalled_value() -> u64 {
    GLOBAL.signalled()
}

#[cfg(test)]
mod unit {
    use super::*;

    #[test]
    fn a_cpu_wait_ends_with_the_landing_or_the_limit() {
        let t = std::sync::Arc::new(Tracker::new());
        assert!(wait_landed(&t, 0, Duration::from_millis(1)));
        // Not landed: let go at the limit.
        assert!(!wait_landed(&t, 3, Duration::from_millis(20)));
        // Landed beside the wait.
        let t2 = t.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            t2.land(3);
        });
        assert!(wait_landed(&t, 3, Duration::from_secs(5)));
        h.join().unwrap();
    }

    #[test]
    fn the_switch_reads_its_modes() {
        assert_eq!(parse(None), Mode::Off);
        assert_eq!(parse(Some("0")), Mode::Off);
        assert_eq!(parse(Some("")), Mode::Off);
        assert_eq!(parse(Some("check")), Mode::Check);
        assert_eq!(parse(Some(" check ")), Mode::Check);
        assert_eq!(parse(Some("1")), Mode::On);
        assert_eq!(parse(Some("on")), Mode::On);
    }

    #[test]
    fn reasons_take_their_own_slots() {
        let slots = [
            InPlace::Copy {
                elsewhere: false,
                copy: (0, 1),
            },
            InPlace::Copy {
                elsewhere: true,
                copy: (0, 1),
            },
            InPlace::Overlap {
                elsewhere: false,
                region: None,
            },
            InPlace::Overlap {
                elsewhere: true,
                region: Some((0, 1)),
            },
        ]
        .map(InPlace::slot);
        assert_eq!(slots, [0, 1, 2, 3]);
        assert!(Count::Writes as usize + 3 < Count::Would as usize);
    }

    #[test]
    fn the_watchdog_lets_go_only_of_a_wait_whose_landing_stood_still() {
        let t = Instant::now();
        let later = t + STUCK;
        assert!(!stuck(5, 5, Some(t), later), "nothing pending");
        assert!(!stuck(6, 5, None, later), "the landing just moved");
        assert!(!stuck(6, 5, Some(t), t + STUCK / 2), "not long enough");
        assert!(stuck(6, 5, Some(t), later));
    }
}
