//! `MANGROVE_D3D12_GPU_KEEP=<ms>` (off by default; `1` takes 250 ms): our
//! queue is kept from idling while tiles are in use. A thread, started with
//! the first heap of tiles or reserved buffer, looks every half period;
//! when nothing of ours was committed for a period and nothing is in
//! flight, it commits a keeper (`crate::tiles::reserved::keep`, a copy of
//! four bytes of a scratch buffer of ours, behind everything before it).
//!
//! The freeze while direct memory loads (in GTA runs a mapping of a few
//! tiles or a host submission waited 6.7 to 40 s, residency commits of one
//! allocation seconds, and the whole Mac froze) came after the title
//! submitted nothing for a few seconds (in one run no command buffer of
//! ours for 3.4 s before the stall).
//! `tests/tiles_freeze.rs` makes it with tiles alone: 180,000 pages of
//! reserved buffers in 2 GiB windows mapped onto 4 GiB of heaps (as the
//! title's first batch of 179,597 tiles over its heaps), read on the GPU,
//! then the queue idle: about 2 s later the kernel works on them for 7 to
//! 13 s, every mapping, of any buffer, waiting meanwhile (120,000 pages:
//! 4 s; 60,000: none). Work on our queue at least once a second (a copy of
//! 16 bytes, of a reserved buffer or of a buffer of no tiles alike) kept it
//! away altogether; an empty list every 100 ms did not, nor a fill on a
//! queue of its own every 250 ms.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The period ([`every`]): `None` off.
pub(crate) fn every() -> Option<Duration> {
    static EVERY: OnceLock<Option<Duration>> = OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = std::env::var("MANGROVE_D3D12_GPU_KEEP")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|ms| if ms == 1 { 250 } else { ms })
            .filter(|&ms| ms > 0)?;
        eprintln!(
            "mangrove-d3d12: our queue is kept from idling: a copy of four bytes once nothing of ours was committed for {ms} ms (MANGROVE_D3D12_GPU_KEEP)"
        );
        Some(Duration::from_millis(ms))
    })
}

/// Keepers committed so far, and how long the longest took to go in (us).
static KEEPERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Starts the keeper thread once ([`every`]).
pub(crate) fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    let Some(every) = every() else { return };
    STARTED.get_or_init(|| {
        let spawned = std::thread::Builder::new()
            .name("mangrove-d3d12 keeper".into())
            .spawn(move || keeper(every));
        if spawned.is_err() {
            eprintln!("mangrove-d3d12: no keeper thread (MANGROVE_D3D12_GPU_KEEP)");
        }
    });
}

/// The keeper thread ([`start`]).
fn keeper(every: Duration) {
    let mut last_summary = Instant::now();
    loop {
        std::thread::sleep(every / 2);
        let f = crate::submit::flight();
        if f.in_flight == 0 && f.since_commit.is_none_or(|d| d >= every) {
            let started = Instant::now();
            if !crate::tiles::reserved::keep() {
                continue;
            }
            let took = started.elapsed();
            let n = KEEPERS[0].fetch_add(1, Ordering::Relaxed) + 1;
            KEEPERS[1].fetch_max(took.as_micros() as u64, Ordering::Relaxed);
            if took >= Duration::from_millis(100) && n <= 200 {
                eprintln!(
                    "mangrove-d3d12: keeper: putting a keeper in took {:.1} ms (the encoder lock, or the queue, held)",
                    took.as_secs_f64() * 1e3
                );
            }
        }
        if last_summary.elapsed() >= Duration::from_secs(10) {
            last_summary = Instant::now();
            let n = KEEPERS[0].load(Ordering::Relaxed);
            if n > 0 {
                let line = format!(
                    "mangrove-d3d12: keepers since the start: {n} (MANGROVE_D3D12_GPU_KEEP), the longest to go in {:.1} ms",
                    KEEPERS[1].load(Ordering::Relaxed) as f64 / 1e3
                );
                tracing::info!("{line}");
                eprintln!("{line}");
            }
        }
    }
}
