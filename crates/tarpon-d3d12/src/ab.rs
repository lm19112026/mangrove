//! In-run A/B toggling of switches (`TARPON_AB=<name>[:off/on][,<name>...]`,
//! off by default). A switch read through [`Switch`] and listed in
//! `TARPON_AB` is not fixed at start: each phase has a mask with one bit per
//! listed switch (list order), and the switch is on (or at its `on` value)
//! where its bit is set. `tarpon-gpu`'s `ab` module sets the mask between
//! title frames. This DLL owns the mask (the two DLLs do not share statics)
//! and exports it.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

static MASK: AtomicU32 = AtomicU32::new(0);

/// `(name, off value, on value)` per listed switch, in list order.
fn listed() -> &'static [(String, u64, u64)] {
    static NAMES: OnceLock<Vec<(String, u64, u64)>> = OnceLock::new();
    NAMES.get_or_init(|| {
        std::env::var("TARPON_AB")
            .map(|v| {
                v.split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| match s.split_once(':') {
                        Some((n, vals)) => {
                            let (a, b) = vals.split_once('/').unwrap_or((vals, vals));
                            (n.to_string(), a.parse().unwrap_or(0), b.parse().unwrap_or(1))
                        }
                        None => (s.to_string(), 0, 1),
                    })
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// A `TARPON_*` switch that `TARPON_AB` may toggle at run time.
pub(crate) struct Switch {
    name: &'static str,
    env: OnceLock<bool>,
    at: OnceLock<Option<usize>>,
}

impl Switch {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self { name, env: OnceLock::new(), at: OnceLock::new() }
    }

    fn index(&self) -> Option<usize> {
        *self.at.get_or_init(|| listed().iter().position(|(n, _, _)| n == self.name))
    }

    /// The environment's value (`1`), or, when listed in `TARPON_AB`, off or
    /// on by the phase's mask.
    pub(crate) fn on(&self) -> bool {
        if let Some(i) = self.index() {
            return MASK.load(Ordering::Acquire) >> i & 1 == 1;
        }
        *self
            .env
            .get_or_init(|| std::env::var(self.name).is_ok_and(|v| v == "1"))
    }
}

/// Sets the phase's mask; `tarpon-gpu` calls it between title frames.
#[unsafe(no_mangle)]
pub extern "system" fn TarponAbSetPhase(mask: u32) {
    MASK.store(mask, Ordering::Release);
}

/// The mask now.
#[unsafe(no_mangle)]
pub extern "system" fn TarponAbPhase() -> u32 {
    MASK.load(Ordering::Acquire)
}

/// Writes the GPU totals so far (nanoseconds: busy, starved, latency; then
/// command buffers) to `out[0..4]`.
///
/// # Safety
/// `out` must point at four writable `u64`s.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponAbSample(out: *mut u64) {
    let t = crate::timeline::totals();
    // SAFETY: the caller's four values.
    unsafe { std::ptr::copy_nonoverlapping(t.as_ptr(), out, 4) };
}

/// A number-valued switch that `TARPON_AB` may toggle (`NAME:off/on`).
pub(crate) struct ValueSwitch {
    name: &'static str,
    at: OnceLock<Option<usize>>,
}

impl ValueSwitch {
    pub(crate) const fn new(name: &'static str) -> Self {
        Self { name, at: OnceLock::new() }
    }

    /// The listed value for the phase, or `default` where `TARPON_AB` does
    /// not name the switch.
    pub(crate) fn get(&self, default: u64) -> u64 {
        let i = *self
            .at
            .get_or_init(|| listed().iter().position(|(n, _, _)| n == self.name));
        match i {
            Some(i) => {
                let (_, off, on) = listed()[i];
                if MASK.load(Ordering::Acquire) >> i & 1 == 1 { on } else { off }
            }
            None => default,
        }
    }
}
