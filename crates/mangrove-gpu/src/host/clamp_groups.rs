//! A host list's clamp group passes (`crate::indirect` group passes):
//! recording one, behind its own opening barrier for an execution that
//! cannot join the open one ([`HostList::clamp_group_seat`]), or seated
//! at the start of a span right after the title's barrier
//! (`MANGROVE_INDIRECT_SPAN_GATE`, [`HostList::seat_span_gate`]).

use windows::Win32::Graphics::Direct3D12::*;

use super::{
    ClampGroup, GROUP_CHUNK, GROUP_OUT, GroupChunk, HostList, WriteHazard, host,
    take_clamp_group_buffer,
};

impl HostList {
    /// Adds to the `bound` first of `sources` the buffers of `more` not
    /// among them yet (host addresses, whole words), while there is room;
    /// the list keeps those it adds. How many are bound then.
    pub(super) fn bind_sources(
        &self,
        sources: &mut [u64; crate::indirect::GROUP_SOURCES],
        mut bound: usize,
        more: Vec<ID3D12Resource>,
    ) -> usize {
        for buffer in more {
            if bound == sources.len() {
                break;
            }
            // SAFETY: a live buffer.
            let other = unsafe { buffer.GetGPUVirtualAddress() };
            if other.is_multiple_of(4) && !sources[..bound].contains(&other) {
                // Read only if a job names it; kept as the copies draws read.
                self.keep(&buffer);
                sources[bound] = other;
                bound += 1;
            }
        }
        bound
    }

    /// Records a group pass reading `sources` (made once the pass's budget
    /// and table are), with its opening barrier or, without `opening`,
    /// seated right after a title barrier ([`HostList::seat_span_gate`]),
    /// and makes it the list's open group: which pass of the list it is.
    pub(super) fn open_group(
        &self,
        opening: bool,
        sources: impl FnOnce(&Self) -> Option<[u64; crate::indirect::GROUP_SOURCES]>,
    ) -> Option<u64> {
        use crate::indirect::GROUP_TABLE;
        let budget = self.budget()?;
        let (table_gpu, table) = self.scratch(GROUP_TABLE)?;
        // SAFETY: the list's upload memory, until it is reset; no job yet.
        unsafe { table.cast::<u32>().write_volatile(0) };
        let sources = sources(self)?;
        let host = host()?;
        let mut clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
        if clamps.group_current < clamps.group_chunks.len()
            && clamps.group_used + GROUP_OUT > GROUP_CHUNK
        {
            (clamps.group_current, clamps.group_used) = (clamps.group_current + 1, 0);
        }
        if clamps.group_current == clamps.group_chunks.len() {
            let buffer = take_clamp_group_buffer(host)?;
            clamps.group_chunks.push(GroupChunk {
                buffer,
                readable: false,
            });
            clamps.group_used = 0;
        }
        let unwritten = clamps.hazard.none();
        let chunk = clamps.group_current;
        let out = &mut clamps.group_chunks[chunk];
        let before = if out.readable {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };
        let pass = (&out.buffer, before);
        let cmd7 = self.narrow_clamp_sync_list();
        // `MANGROVE_CLAMP_NAMED_BARRIERS` (`clamp_named`): its opening barrier
        // may name the budget's buffer alone.
        let named = self.budget_named(unwritten);
        let budget = (budget, named.as_ref());
        if !crate::indirect::record_group(
            &self.list, cmd7, pass, budget, table_gpu, &sources, opening,
        ) {
            return None;
        }
        // Narrow clamp sync leaves it common.
        out.readable |= cmd7.is_none();
        let base = clamps.group_used;
        clamps.group_used += GROUP_OUT;
        if opening {
            clamps.group_named[usize::from(budget.1.is_none() || cmd7.is_some())] += 1;
        }
        clamps.group_passes += 1;
        let pass = clamps.group_passes;
        // Later clamps stay out of the prelude, where they would be charged
        // before this pass's.
        clamps.hazard.note_inline();
        clamps.group = Some(ClampGroup {
            pass,
            table: table as usize,
            jobs: 0,
            sources,
            chunk,
            base,
            since: WriteHazard::default(),
            seated: !opening,
        });
        drop(clamps);
        self.note_work(true);
        Some(pass)
    }

    /// `MANGROVE_INDIRECT_SPAN_GATE` ([`crate::indirect::span_gate_enabled`]):
    /// called right after a title barrier that waits for every shader write
    /// before it has been recorded, with the records (title address ranges)
    /// of the indirect executions a group pass could take in the span it
    /// opens, up to the next title barrier. If one of them will be kept out
    /// of the prelude (an earlier command of the list wrote it, may have, or
    /// an earlier clamp of the list is not in the prelude) and the open
    /// group cannot take it (none is open, it is full, or a command since
    /// its pass wrote the record), a group pass is recorded now, without a
    /// barrier of its own: the title's is its opening barrier. Executions
    /// join it as they join any group ([`HostList::clamp_group_seat`]): only
    /// if nothing recorded after the pass wrote their records, so it reads
    /// only what was written before that barrier. It binds the sources of
    /// the open group, then the recent ones; an execution reading another
    /// gets a pass of its own as before. Whether one was recorded (it binds
    /// a compute root signature and pipeline of its own).
    ///
    /// BareMetalVI gates every indirect record of a barrier-free span in one
    /// dispatch right after the barrier that opens it (c64b5a80 by a-sheff,
    /// GPL-3.0): ours keeps the list's tracker of written ranges, and the
    /// budget is charged in recorded order as before.
    pub(crate) fn seat_span_gate(&self, ahead: &[(u64, u64)]) -> bool {
        use crate::indirect::{GROUP_JOBS, GROUP_SOURCES};
        if ahead.is_empty()
            || !crate::indirect::span_gate_enabled()
            || !crate::indirect::groups_enabled()
            || !crate::indirect::batch_clamps_enabled()
            || !crate::indirect::group_available()
        {
            return false;
        }
        let open = {
            let clamps = self.clamps.lock().unwrap_or_else(|e| e.into_inner());
            let held_out = |&(arguments, len): &(u64, u64)| {
                !crate::indirect::clamped_in_place(arguments, len, None)
                    && clamps.hazard.blocker(arguments, len, None).is_some()
            };
            let joins = |&(arguments, len): &(u64, u64)| {
                clamps.group.as_ref().is_some_and(|g| {
                    g.jobs < GROUP_JOBS && g.since.blocker(arguments, len, None).is_none()
                })
            };
            if !ahead.iter().any(|r| held_out(r) && !joins(r)) {
                return false;
            }
            clamps.group.as_ref().map(|g| g.sources)
        };
        let opened = self.open_group(false, |list| {
            // The open group's sources are the list's already.
            let mut sources = [0; GROUP_SOURCES];
            let mut bound = 0;
            for s in open.into_iter().flatten() {
                if !sources[..bound].contains(&s) {
                    sources[bound] = s;
                    bound += 1;
                }
            }
            let bound = list.bind_sources(&mut sources, bound, crate::indirect::recent_sources());
            if bound == 0 {
                return None;
            }
            let first = sources[0];
            sources[bound..].fill(first);
            Some(sources)
        });
        if opened.is_some() {
            crate::indirect::note_seated(false);
        }
        opened.is_some()
    }
}
