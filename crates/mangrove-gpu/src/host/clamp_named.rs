//! `MANGROVE_CLAMP_NAMED_BARRIERS=1` (`crate::indirect::named_barriers`):
//! where no shader of a list so far may have written a title buffer, a
//! clamp group pass recorded in it waits for nothing but the clamps before
//! it (the budget they charged): its barrier names the budget's buffer,
//! not every unordered access.

use super::*;

impl WriteHazard {
    /// Whether no command of the list so far may have written any title
    /// buffer on the GPU (no declared write, none at unknown addresses).
    pub(crate) fn none(&self) -> bool {
        !self.unknown && self.ranges.is_empty()
    }
}

impl HostList {
    /// The budget's buffer, for a group pass's barrier to name where the
    /// switch is on and no shader of the list wrote before it (`unwritten`).
    /// A packed budget's buffer is the shared slab its slot comes from.
    pub(super) fn budget_named(&self, unwritten: bool) -> Option<ID3D12Resource> {
        (crate::indirect::named_barriers() && unwritten)
            .then(|| self.budget.get().and_then(Option::as_ref))
            .flatten()
            .and_then(Budget::buffer)
    }

    /// Tests: a shader of the list writes `[start, start + len)` of a title
    /// buffer, as far as the clamps know.
    #[cfg(test)]
    pub(crate) fn note_clamp_write(&self, start: u64, len: u64) {
        self.clamps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .note_write(start, len);
    }

    /// Tests: the group passes recorded in the list behind a barrier naming
    /// the budget's buffer, and behind one of every unordered access.
    #[cfg(test)]
    pub(crate) fn group_passes_named(&self) -> [u64; 2] {
        self.clamps
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .group_named
    }
}
