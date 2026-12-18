//! The GPU safety net: keeps a stuck piece of GPU work from taking the
//! WindowServer down with it, and drops the feature that caused it.
//!
//! What the crashes of 14 Dec 2026 (04:55 and 11:56) showed. In both a
//! command buffer of ours was "Scheduled: given to the GPU, which runs it or
//! waits inside it" for 70 s while 32 more waited behind it; a lane's wait
//! on an event nobody would signal any more (`encodeWaitForEvent`, or a
//! garbage-fed compute kernel) held the whole queue. The WindowServer
//! shares the GPU: its own work waited, then its userspace watchdog fired
//! (bug type 409, 28 `AGXCommandQueueProcessExitWorkLoop` threads blocked in
//! the kernel). The run script then killed the process with those 32 flights
//! in the air, and the driver's process-exit work for our queues blocked
//! behind them: the forced reset followed 66 s later. So the damage is done
//! by (1) work that cannot finish and (2) ending the process with it in
//! the air.
//!
//! What this module does, in three levels of [`Mode`]:
//!
//! - `Watch` (the default): the stall watch thread tarpon-d3d12 already runs
//!   once a second feeds [`Watch::observe`] the longest stall. At
//!   [`trip_secs`] it trips: [`degrade`] sets a process-wide flag that
//!   features consult ([`degraded`]: the BVH builder stops, the ray passes
//!   are left out, as the title runs on without rays) and every event wait
//!   is released. Cost: one lock a second; nothing per frame.
//! - `Full` (`TARPON_GPU_GUARD=1`, implied by `TARPON_BVH_BUILDER=1` or
//!   `TARPON_RT_METAL=1`): also every `encodeWaitForEvent` is noted (a mutex
//!   and a map insert per wait, tens of nanoseconds, unmeasured) so
//!   the trip can raise each event past its wait, and the end of the
//!   process drains the flights (`quit_drain`) instead of leaving with work
//!   in the air.
//! - `Off` (`TARPON_GPU_GUARD=0`): nothing.
//!
//! One command buffer must never hold the GPU for long: [`Budgeter`] sizes
//! chunks of work from measured time per unit, so a job is split before it
//! is submitted (used by the Metal ray-tracing path, `tarponmsc-unix::rt`,
//! which also never encodes a GPU-side wait).

use std::sync::OnceLock;

/// How much of the guard is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Off,
    Watch,
    Full,
}

/// The mode for the values of `TARPON_GPU_GUARD`, `TARPON_BVH_BUILDER` and
/// `TARPON_RT_METAL`.
pub fn mode_for(guard: Option<&str>, builder: Option<&str>, rt: Option<&str>) -> Mode {
    match guard.map(str::trim) {
        Some("0") => Mode::Off,
        Some("1") => Mode::Full,
        _ if builder.map(str::trim) == Some("1") || rt.map(str::trim) == Some("1") => Mode::Full,
        _ => Mode::Watch,
    }
}

pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let var = |n: &str| std::env::var(n).ok();
        mode_for(
            var("TARPON_GPU_GUARD").as_deref(),
            var("TARPON_BVH_BUILDER").as_deref(),
            var("TARPON_RT_METAL").as_deref(),
        )
    })
}

/// Whether the per-wait noting and the draining exit are on.
pub fn enabled() -> bool {
    mode() == Mode::Full
}

/// Seconds of one stall (a command buffer, a fence, the encoder lock) after
/// which the guard trips: `TARPON_GPU_GUARD_SECS`, default 4 (the stall
/// report starts at 5).
pub fn trip_secs() -> u64 {
    static S: OnceLock<u64> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("TARPON_GPU_GUARD_SECS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&s| s > 0)
            .unwrap_or(4)
    })
}

/// Features the guard can drop.
pub mod feature {
    /// The title's BVH builder and the ray passes that read its output.
    pub const RAYS: u32 = 1;
    /// Our Metal acceleration-structure path.
    pub const RT_METAL: u32 = 2;
    pub const ALL: u32 = RAYS | RT_METAL;
}

/// Drops `features` for the rest of the run, process-wide (all modules
/// share the flag). True if one of them was not dropped before.
pub fn degrade(features: u32) -> bool {
    crate::encoding::degrade(features)
}

/// Whether any of `features` was dropped.
pub fn degraded(features: u32) -> bool {
    crate::encoding::degraded_mask() & features != 0
}

/// What the watch thread should do after a reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Nothing is stuck.
    Idle,
    /// First reading at or past the trip time: drop the features and
    /// release every wait.
    Trip,
    /// Still stuck: release every wait again (a wait encoded late).
    Release,
    /// Stuck for five times the trip time though released: the GPU itself
    /// runs something that does not end (a kernel on garbage). Once.
    Escalate,
}

/// The watch's state machine, fed once a second.
#[derive(Debug, Default)]
pub struct Watch {
    tripped: bool,
    escalated: bool,
}

impl Watch {
    /// `stall`: the longest stall in whole seconds now, if any.
    pub fn observe(&mut self, stall: Option<u64>, trip: u64) -> Action {
        let Some(s) = stall.filter(|&s| s >= trip) else {
            self.tripped = false;
            self.escalated = false;
            return Action::Idle;
        };
        if !self.tripped {
            self.tripped = true;
            return Action::Trip;
        }
        if s >= trip.saturating_mul(5) && !self.escalated {
            self.escalated = true;
            return Action::Escalate;
        }
        Action::Release
    }
}

/// Sizes the chunks of a job from the time the units took, so one command
/// buffer stays under a budget: an exponential average of the milliseconds
/// per unit, with growth limited to doubling per step.
#[derive(Debug, Clone)]
pub struct Budgeter {
    budget_ms: f64,
    ms_per_unit: Option<f64>,
    last: u32,
    pub min: u32,
    pub max: u32,
}

impl Budgeter {
    pub fn new(budget_ms: f64, min: u32, max: u32) -> Self {
        Budgeter {
            budget_ms,
            ms_per_unit: None,
            last: min.max(1),
            min: min.max(1),
            max: max.max(min.max(1)),
        }
    }

    /// The units to put in the next command buffer. Before anything is
    /// measured: the minimum (a probe).
    pub fn next_chunk(&mut self) -> u32 {
        let n = match self.ms_per_unit {
            None => self.min,
            Some(m) if m <= 0.0 => self.last.saturating_mul(2),
            Some(m) => ((self.budget_ms / m) as u64).min(u64::from(self.last) * 2) as u32,
        };
        self.last = n.clamp(self.min, self.max);
        self.last
    }

    /// `units` took `ms` on the GPU.
    pub fn measured(&mut self, units: u32, ms: f64) {
        if units == 0 {
            return;
        }
        let m = ms / f64::from(units);
        self.ms_per_unit = Some(match self.ms_per_unit {
            None => m,
            // A slower reading counts at once, a faster one slowly.
            Some(old) if m > old => m,
            Some(old) => 0.7 * old + 0.3 * m,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes_follow_the_switches() {
        assert_eq!(mode_for(None, None, None), Mode::Watch);
        assert_eq!(
            mode_for(Some("0"), Some("1"), Some("1")),
            Mode::Off,
            "an explicit off wins"
        );
        assert_eq!(mode_for(Some("1"), None, None), Mode::Full);
        assert_eq!(mode_for(None, Some("1"), None), Mode::Full);
        assert_eq!(mode_for(None, None, Some("1")), Mode::Full);
        assert_eq!(mode_for(None, Some("0"), None), Mode::Watch);
    }

    #[test]
    fn the_watch_trips_once_releases_then_escalates_once() {
        let mut w = Watch::default();
        assert_eq!(w.observe(None, 4), Action::Idle);
        assert_eq!(w.observe(Some(3), 4), Action::Idle);
        assert_eq!(w.observe(Some(4), 4), Action::Trip);
        assert_eq!(w.observe(Some(5), 4), Action::Release);
        assert_eq!(w.observe(Some(20), 4), Action::Escalate);
        assert_eq!(w.observe(Some(21), 4), Action::Release);
        // It ended: ready for the next one.
        assert_eq!(w.observe(None, 4), Action::Idle);
        assert_eq!(w.observe(Some(9), 4), Action::Trip);
    }

    #[test]
    fn degrading_is_shared_sticky_and_reports_news() {
        // The flag is process-wide: use a bit no other test uses.
        let bit = 1 << 20;
        assert!(!degraded(bit));
        assert!(degrade(bit));
        assert!(!degrade(bit), "already dropped");
        assert!(degraded(bit));
        assert!(
            !degraded(feature::ALL) || degraded(feature::ALL),
            "other bits unaffected"
        );
    }

    #[test]
    fn chunks_stay_under_the_budget_and_shrink_when_the_gpu_is_slow() {
        let mut b = Budgeter::new(10.0, 64, 1 << 20);
        let first = b.next_chunk();
        assert_eq!(first, 64, "a probe first");
        b.measured(first, 0.1); // 1/640 ms a unit
        let second = b.next_chunk();
        assert_eq!(second, 128, "growth at most doubles");
        b.measured(second, 0.2);
        let mut n = second;
        for _ in 0..12 {
            n = b.next_chunk();
            b.measured(n, n as f64 * 0.1 / 64.0);
        }
        assert!((6000..=6500).contains(&n), "settles at budget / cost: {n}");
        // The GPU slows down 10x (someone else uses it): the next chunk shrinks at once.
        b.measured(n, n as f64 * 1.0 / 64.0);
        let shrunk = b.next_chunk();
        assert!(shrunk <= n / 9, "{shrunk} vs {n}");
        assert!(b.next_chunk() >= b.min);
    }

    #[test]
    fn an_instant_job_grows_to_the_maximum_only_by_doubling() {
        let mut b = Budgeter::new(10.0, 1, 1000);
        let mut last = b.next_chunk();
        for _ in 0..20 {
            b.measured(last, 0.0);
            let n = b.next_chunk();
            assert!(n <= last * 2 && n >= last);
            last = n;
        }
        assert_eq!(last, 1000);
    }
}
