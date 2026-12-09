//! Where `ExecuteCommandLists` spends its time, by part
//! (`MANGROVE_D3D12_ENCODE_PROFILE=1`, off by default): each command of a
//! list by its kind, and inside them what goes to Metal (opening and ending
//! encoders, command buffers, commits, the `encodeCommands` call of a draw
//! or dispatch) and what is ours (argument buffers, pipeline variants). A
//! line follows the per-second one with the ms per frame of each part. The
//! parts nest (a draw's time holds its encoder's opening and its Metal
//! call), so the line names the outer ones first and then those inside.
//! Every timed part reads the clock twice; the line says what that costs.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Whether the parts are timed.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        // `MANGROVE_LAUNCH_WAITS=1` (mangrove-gpu's launch-path wait stats)
        // turns the parts on too: its waits are parts of this line.
        std::env::var("MANGROVE_D3D12_ENCODE_PROFILE").is_ok_and(|v| v == "1")
            || std::env::var("MANGROVE_LAUNCH_WAITS").is_ok_and(|v| !v.is_empty() && v != "0")
    })
}

/// A part of `ExecuteCommandLists`.
#[derive(Clone, Copy)]
pub(crate) enum P {
    // Around the lists.
    Residency,
    Lock,
    Clone,
    Run,
    Last,
    // Commands, by kind.
    State,
    Roots,
    Draw,
    Dispatch,
    IndirectDraws,
    IndirectDispatches,
    IndirectCpu,
    Copy,
    Clear,
    ClearUav,
    Barrier,
    Other,
    Scan,
    // Inside them.
    OpenRender,
    OpenCompute,
    OpenBlit,
    EndEncoder,
    CommandBuffer,
    Commit,
    Variant,
    Arguments,
    DrawState,
    DrawMetal,
    DispatchMetal,
    NewChunk,
    // Waits for the GPU or for another part.
    DrainWait,
    TurnWait,
    ReleaseWait,
    RunsWait,
}

const PARTS: usize = P::RunsWait as usize + 1;

const NAMES: [&str; PARTS] = [
    "residency set",
    "waiting for the encoder lock",
    "copying the lists' commands",
    "running the lists",
    "the last commit",
    "state commands",
    "root arguments",
    "draws",
    "dispatches",
    "indirect draws on the GPU",
    "indirect dispatches on the GPU",
    "indirect read on the CPU",
    "copies",
    "target clears",
    "UAV clears",
    "barriers",
    "heap translations and recorded Metal work",
    "geometry pipelines' scan",
    "render encoders opened",
    "compute encoders opened",
    "blit encoders opened",
    "encoders ended",
    "command buffers asked",
    "commits",
    "pipeline variants",
    "argument buffers",
    "a draw's commands built",
    "Metal calls of draws",
    "Metal calls of dispatches",
    "new arena chunks",
    "WAIT: lane idle for a drain (CPU read of records, clear, geometry)",
    "WAIT: the part before to commit (parallel encode turn)",
    "WAIT: a hold's release",
    "WAIT: Metal 4 runs before a command buffer",
];

static NS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static COUNT: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];

/// Times a part until dropped (nothing where [`on`] is off).
pub(crate) struct Timer(Option<(P, Instant)>);

#[inline]
pub(crate) fn time(p: P) -> Timer {
    Timer(on().then(|| (p, Instant::now())))
}

impl Timer {
    /// A timer that times nothing.
    #[inline]
    pub(crate) fn off() -> Timer {
        Timer(None)
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        if let Some((p, started)) = self.0 {
            NS[p as usize].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            COUNT[p as usize].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// What two reads of the clock cost, in ns (measured once).
fn clock_ns() -> f64 {
    static NS: OnceLock<f64> = OnceLock::new();
    *NS.get_or_init(|| {
        let started = Instant::now();
        let mut last = started;
        for _ in 0..10_000 {
            last = std::hint::black_box(Instant::now());
        }
        (last - started).as_nanos() as f64 / 10_000.0 * 2.0
    })
}

/// The line of the parts since the last, per `per` (frames or seconds), or
/// `None` where they are not timed.
pub(crate) fn report(per: f64, unit: &str) -> Option<String> {
    if !on() {
        return None;
    }
    let mut parts = Vec::new();
    let mut timed = 0;
    for (i, name) in NAMES.iter().enumerate() {
        let ns = NS[i].swap(0, Ordering::Relaxed);
        let n = COUNT[i].swap(0, Ordering::Relaxed);
        timed += n;
        if n > 0 {
            parts.push(format!(
                "{name} {:.2} ({:.0}, {:.2} us each)",
                ns as f64 / 1e6 / per,
                n as f64 / per,
                ns as f64 / 1e3 / n as f64
            ));
        }
    }
    Some(format!(
        "mangrove-d3d12: ExecuteCommandLists by part, ms per {unit} (count, us each; MANGROVE_D3D12_ENCODE_PROFILE): {}; the clock read twice costs {:.0} ns, {:.2} ms per {unit} of it",
        parts.join(", "),
        clock_ns(),
        timed as f64 * clock_ns() / 1e6 / per
    ))
}
