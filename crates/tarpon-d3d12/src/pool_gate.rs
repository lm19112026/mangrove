//! When a released committed buffer in the pool (`recycle`,
//! `TARPON_D3D12_BUFFER_POOL=1`) is free of GPU work, by the rule
//! `residency::release` uses for a buffer given back to Metal.
//!
//! The pool's own rule was `after <= done_seq`: `after` the number of the
//! last command buffer committed at the release, `done_seq` the highest
//! number a completion thread has seen done. Two holes:
//!
//! - `done_seq` is a maximum over lanes (`lanes`): the second lane's
//!   completion thread moves it past command buffers the first lane still
//!   runs (24 to 28 in flight there while loading), so a buffer released
//!   behind that work was zeroed and handed to the next committed resource
//!   while the GPU still read it;
//! - work recorded before the release but committed after it (a batch being
//!   encoded, a list recorded and not yet executed: the epochs of
//!   `TARPON_D3D12_RELEASE_EXACT=1` / `TARPON_GPU_RELEASE_EXACT=1`) has
//!   a higher number than `after`, so it was not waited for at all.
//!
//! The gate here waits for the epochs open at the release to end (`epochs`),
//! then takes the ticket of what was sent by then (`submit::ticket`), and is
//! open once every lane is done up to that ticket (`submit::done_ticket`,
//! a minimum over lanes). Plain `std`, so the rule is tested on any host
//! (`tests/pool_gate_native.rs`).

use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;

/// Whether releases wait exactly for every lane (`TARPON_D3D12_RELEASE_GATE=1`,
/// off by default): the pool's buffers by [`Gate`], and an object let go
/// while still pending for the residency set by the ticket of the work in
/// flight, as any other (`residency::release`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_D3D12_RELEASE_GATE").is_ok_and(|v| v == "1"))
}

/// Objects let go while pending for the residency set that waited for the
/// work in flight, where they were let go at once before: views and other
/// objects made while a submission was encoded (after its residency flush)
/// that the committed work could still reach.
pub static PENDING_DEFERRED: AtomicU64 = AtomicU64::new(0);

/// Pool buffers the old rule would have zeroed, taken again or given back
/// while the gate still waited: work on another lane, or recorded before
/// the release and committed after it, could still reach them.
pub static LANE_DEFERRED: AtomicU64 = AtomicU64::new(0);

/// A gate whose ticket waits for its epoch to end.
pub const PENDING: u64 = u64::MAX;

/// What a released buffer waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gate {
    /// The epoch open at the release (`epochs::mark`), 0 for none.
    pub epoch: u64,
    /// The ticket of the work sent before it (0: none in flight), or
    /// [`PENDING`] until the epoch has ended.
    pub ticket: u64,
}

impl Gate {
    /// The gate of a buffer released now: `epoch` is `epochs::mark()` (0
    /// where nothing being recorded can reach it), `ticket` is
    /// `submit::ticket()` (`None`: nothing in flight or held).
    pub fn at_release(epoch: u64, ticket: Option<u64>) -> Gate {
        if epoch != 0 {
            Gate {
                epoch,
                ticket: PENDING,
            }
        } else {
            Gate {
                epoch: 0,
                ticket: ticket.unwrap_or(0),
            }
        }
    }

    /// Whether no GPU work can still reach the buffer: the epochs up to its
    /// own have ended (`closed`, `epochs::EPOCHS.closed()`), at which point
    /// it takes the ticket of what has been sent (`ticket_now`,
    /// `submit::ticket`), and every lane is done up to that ticket
    /// (`done_ticket`, `submit::done_ticket()`).
    pub fn open(
        &mut self,
        closed: u64,
        ticket_now: impl FnOnce() -> Option<u64>,
        done_ticket: impl FnOnce() -> u64,
    ) -> bool {
        if self.ticket == PENDING {
            if closed < self.epoch {
                return false;
            }
            self.ticket = ticket_now().unwrap_or(0);
        }
        done_ticket() >= self.ticket
    }
}

/// The pool's rule before the gate: the last command buffer committed at
/// the release (`after`) is at most the highest one seen done (`done_seq`).
pub fn old_rule(after: u64, done_seq: u64) -> bool {
    after <= done_seq
}
