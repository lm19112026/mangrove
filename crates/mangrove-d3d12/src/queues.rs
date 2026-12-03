//! `MANGROVE_QUEUE_TIMES=1` (a diagnostic, off by default): the GPU time of
//! the work of the title's compute queue, told apart from the rest.
//!
//! The title submits to a graphics and a compute queue (Grand Theft Auto VI:
//! about ten submissions of 197 lists and seven of one list a frame). Here
//! all of it goes to one Metal queue, each encoder behind the one before
//! (`order`): the compute queue's work never runs beside the graphics
//! queue's. To know what running it beside could gain, mangrove-gpu starts
//! each host list with a marker naming the title queue its title list is
//! for ([`MARKER`], `ID3D12GraphicsCommandList::SetMarker`, `Cmd::Queue`);
//! a list's commands after a compute-queue marker go in command buffers of
//! their own (the open one is committed where that begins and ends), whose
//! GPU time is summed apart. The line ([`report`]) gives a frame's
//! compute-queue GPU time, its command buffers, dispatches and draws, and
//! the rest's GPU time.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::*;

/// The marker's metadata ("VQUE"): its data is the title queue's
/// `D3D12_COMMAND_LIST_TYPE` as four bytes.
pub const MARKER: u32 = 0x5651_5545;

/// The title's compute queue type (`D3D12_COMMAND_LIST_TYPE_COMPUTE`).
pub(crate) const COMPUTE: u8 = 2;

/// Whether the work is timed by title queue (`MANGROVE_QUEUE_TIMES=1`).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("MANGROVE_QUEUE_TIMES").is_ok_and(|v| v == "1"))
}

/// By tag (0 the rest, 1 the compute queue's): GPU nanoseconds and command
/// buffers; then dispatches and draws of the compute queue's lists.
static NS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static BUFFERS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static DRAWS: AtomicU64 = AtomicU64::new(0);
/// Since the start (tests): the compute queue's command buffers done and
/// dispatches encoded.
static TOTAL_BUFFERS: AtomicU64 = AtomicU64::new(0);
static TOTAL_DISPATCHES: AtomicU64 = AtomicU64::new(0);

/// Tests: the compute queue's command buffers done and dispatches encoded
/// so far.
pub fn totals() -> (u64, u64) {
    (TOTAL_BUFFERS.load(Relaxed), TOTAL_DISPATCHES.load(Relaxed))
}

fn index(tag: u8) -> usize {
    usize::from(tag == COMPUTE)
}

/// A command buffer of `tag` ran from `start` to `end` (GPU, ns).
pub(crate) fn ran(tag: u8, start: u64, end: u64) {
    if !on() || end <= start {
        return;
    }
    NS[index(tag)].fetch_add(end - start, Relaxed);
    BUFFERS[index(tag)].fetch_add(1, Relaxed);
    if tag == COMPUTE {
        TOTAL_BUFFERS.fetch_add(1, Relaxed);
    }
}

/// A command of a compute-queue list: counted where it is work.
pub(crate) fn counted(cmd: &Cmd) {
    match cmd {
        Cmd::Dispatch(_) => {
            DISPATCHES.fetch_add(1, Relaxed);
            TOTAL_DISPATCHES.fetch_add(1, Relaxed);
        }
        Cmd::Draw { .. } | Cmd::DrawIndexed { .. } | Cmd::DispatchMesh(_) => {
            DRAWS.fetch_add(1, Relaxed);
        }
        Cmd::Indirect { .. } => {
            DISPATCHES.fetch_add(1, Relaxed);
        }
        _ => {}
    }
}

/// The line's part, per `per`.
pub(crate) fn report(per: f64) -> String {
    if !on() {
        return String::new();
    }
    let ms = |i: usize| NS[i].swap(0, Relaxed) as f64 / per / 1e6;
    let n = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / per;
    let (compute, rest) = (ms(1), ms(0));
    format!(
        "; GPU time of the title's compute queue's lists {compute:.2} ms in {:.1} command buffers ({:.1} \
         dispatches or indirect executions, {:.1} draws), of the rest {rest:.2} ms in {:.1} (MANGROVE_QUEUE_TIMES)",
        n(&BUFFERS[1]),
        n(&DISPATCHES),
        n(&DRAWS),
        n(&BUFFERS[0])
    )
}
