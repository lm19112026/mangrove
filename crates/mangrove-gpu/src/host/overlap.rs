//! Overlapping flights behind bottom-of-pipe writes into memory read in
//! place (`MANGROVE_FLIGHTS_OVERLAP=1|check`, off by default).
//!
//! A list's bottom-of-pipe writes (`HostList::defer_write`) are made on the
//! CPU when its flight lands. With `MANGROVE_BOTTOM_OF_PIPE_KNOWN` such a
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
//! `MangroveQueueWaitCpu`, D3D12's `Wait` elsewhere). The GPU runs the same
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

/// `MANGROVE_FLIGHTS_OVERLAP`'s modes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// Counts what would change, changes nothing.
    Check,
    On,
}

/// The mode a value of `MANGROVE_FLIGHTS_OVERLAP` asks for.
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

/// The mode (needs Flight-1 with `MANGROVE_PREP_AHEAD=ranges` and
/// `MANGROVE_BOTTOM_OF_PIPE_KNOWN`, or `MANGROVE_FLY_BEHIND=1`, to matter).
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
        let mode = parse(std::env::var("MANGROVE_FLIGHTS_OVERLAP").ok().as_deref());
        match mode {
            Mode::Off => {}
            Mode::Check => tracing::info!(
                "MANGROVE_FLIGHTS_OVERLAP=check: flights kept off by bottom-of-pipe writes into memory read in \
                 place are counted, nothing changes"
            ),
            Mode::On => tracing::info!(
                "MANGROVE_FLIGHTS_OVERLAP=1: a bottom-of-pipe write into memory read in place is a known landing \
                 write; the flight behind it waits for that landing on the GPU"
            ),
        }
        if mode != Mode::Off && !super::flight::Known::BottomOfPipe.on() {
            tracing::warn!(
                "MANGROVE_FLIGHTS_OVERLAP needs MANGROVE_BOTTOM_OF_PIPE_KNOWN (or MANGROVE_FLY_BEHIND=1) with \
                 MANGROVE_PREP_AHEAD=ranges: nothing to overlap"
            );
        }
        mode
    })
}

/// Tests: `MANGROVE_SPLIT_LANDED_WAIT` (0: as the environment, 1: off, 2: on).
#[cfg(test)]
pub(crate) static TEST_SPLIT_WAIT: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// `MANGROVE_SPLIT_LANDED_WAIT=1` (off by default; needs
/// `MANGROVE_FLIGHTS_OVERLAP=1` or the other switches that wait for a
/// landing on the GPU): a flight cut over both host queues
/// (`MANGROVE_ASYNC_QUEUE`) waits for the landing it is behind on the GPU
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
        let on = crate::switch::on("MANGROVE_SPLIT_LANDED_WAIT");
        if on {
            tracing::info!(
                "MANGROVE_SPLIT_LANDED_WAIT=1: a flight cut over both host queues waits on the GPU for the landing \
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
    /// (`MANGROVE_SPLIT_LANDED_WAIT=1`), those cut over both queues that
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
    /// on the host queue instead (`MANGROVE_CUT_STAGING_WHOLE=1`).
    CutWithStages,
    CutWhole,
}

const COUNTS: usize = Count::CutWhole as usize + 1;

/// Tests: `MANGROVE_CUT_STAGING_WHOLE` (0: as the environment, 1: off, 2: on).
#[cfg(test)]
pub(crate) static TEST_CUT_WHOLE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `MANGROVE_CUT_STAGING_WHOLE=1` (off by default; with
/// `MANGROVE_SPLIT_LANDED_WAIT=1`): a flight that would be cut over both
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
    *ON.get_or_init(|| crate::switch::on("MANGROVE_CUT_STAGING_WHOLE"))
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
        "a flight's bottom-of-pipe write lands in memory read in place (MANGROVE_FLIGHTS_OVERLAP; the first {NAMED} \
         are named)"
    );
}

/// Our fence each landing signals on the CPU once its writes are done, and
/// its D3D12's queue wait for it on the GPU.
struct Landed {
    fence: ID3D12Fence,
    /// Our D3D12's `MangroveQueueWaitCpu` (`None`: D3D12's `Wait` holds on
    /// the GPU for a CPU signal there).
    ours: Option<WaitCpu>,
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
                            tracing::warn!(error = %e, "MANGROVE_FLIGHTS_OVERLAP: no landing fence, flights land first");
                            return None;
                        }
                    };
                Some(Landed {
                    fence,
                    ours: wait_cpu_call(),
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
                    tracing::error!(error = %e, value = v, "MANGROVE_FLIGHTS_OVERLAP: the landing fence was not signalled");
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

    /// Before a flight's lists are given to `queue`: the queue waits on the
    /// GPU until the flight of `value` has landed. False where it did not
    /// (no fence, or the queue refused it).
    pub(crate) fn wait(&self, host: &Host, queue: &ID3D12CommandQueue, value: u64) -> bool {
        let Some(l) = self.fence(host) else {
            return false;
        };
        // The fence has every landing so far: one of `value` or later makes
        // the wait pointless.
        if self.value() >= value {
            return true;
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

/// Our D3D12's `MangroveQueueWaitCpu`, where the host D3D12 is ours.
fn wait_cpu_call() -> Option<WaitCpu> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: plain module queries with NUL-terminated names; the export
    // has the signature its type names.
    unsafe {
        let module = GetModuleHandleA(c"d3d12.dll".as_ptr().cast());
        if module.is_null() {
            return None;
        }
        let call = GetProcAddress(module, c"MangroveQueueWaitCpu".as_ptr().cast())?;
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
                "MANGROVE_FLIGHTS_OVERLAP: our D3D12 takes no queue waits for a CPU signal on the GPU here: flights \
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
    let landed_already = GLOBAL.value() >= value;
    // Step 1b (`MANGROVE_PIPELAND=mapwait`): announced before the wait can
    // be committed, so a tile mapping that looks under the encoder lock
    // sees every wait committed before it.
    if !landed_already && crate::pipeland::config().mapwait {
        super::mapwait::announce(value);
    }
    let taken = GLOBAL.wait(host, queue, value);
    if landed_already && taken {
        add(Count::Landed, 1);
        return true;
    }
    if taken {
        add(Count::GpuWaits, 1);
        WAITED_VALUE.fetch_max(value, Ordering::AcqRel);
        watchdog();
    } else {
        static TOLD: AtomicU64 = AtomicU64::new(0);
        if TOLD.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::error!(
                value,
                "MANGROVE_FLIGHTS_OVERLAP: a queue wait for a landing was refused; the flight runs without it \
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
    if !GLOBAL.land(value) {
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
            .name("mangrove-overlap-watch".into())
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
                    if stuck(waited, landed, last.1, now) && GLOBAL.land(waited) {
                        super::mapwait::moved();
                        add(Count::Forced, 1);
                        tracing::error!(
                            waited,
                            landed,
                            "MANGROVE_FLIGHTS_OVERLAP: a flight waited on the GPU for a landing that did not come \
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
            "MANGROVE_FLIGHTS_OVERLAP=check: {writes}; flights kept off by them alone that would have been \
             prepared behind them {:.1}, waiting {:.2} ms per frame for their landing first",
            per(Count::Would as usize),
            c[Count::WouldUs as usize] as f64 / 1e3 / frames.max(f64::MIN_POSITIVE),
        ),
        _ => {
            let landings = c[Count::Landings as usize];
            format!(
                "MANGROVE_FLIGHTS_OVERLAP=1: {writes}; flights prepared behind them {:.1}: launched with a GPU wait \
                 for the landing {:.1}, after it had landed {:.1}, landed it first on the CPU {:.1}; from the GPU \
                 done with a flight to its landing signal {:.2} ms per landing ({} landings); waits let go by the \
                 watchdog {}; of the flights prepared behind them, cut over both host queues: waiting on the GPU \
                 {:.1}, landed first for being cut {:.1} (MANGROVE_SPLIT_LANDED_WAIT {}); landed first for no GPU \
                 wait here {:.1}; flown on the host queue instead of the second one for a landing that stages on it {:.1}; \
                 cut flights behind a landing with staging {:.1}, flown whole instead of cut for it {:.1} \
                 (MANGROVE_CUT_STAGING_WHOLE {})",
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
            )
        }
    };
    tracing::info!("{line}");
}

/// Microseconds as a `Duration`'s, for the check's count.
pub(crate) fn add_wait(waited: Duration) {
    add(Count::WouldUs, waited.as_micros() as u64);
}

/// The highest flight value a landing signalled (tests; `MANGROVE_PIPELAND`).
pub(crate) fn landed_value() -> u64 {
    GLOBAL.value()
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
